"""Tests for chimera3d/scene.py: rotation math (Euler / quaternion round trips near gimbal lock),
singular-safe normals, vertex normals, bounds with broken rows, float64 centres, Material.meta,
old-file loading, select('all') messages and Scene.resolution()."""
import io
import json
import math
import time
import zipfile

import numpy as np
import pytest

from chimera3d.scene import (C3DError, Camera, CameraAnim, Light, Material, Mesh, Obj, Points, Scene, Splats,
                             compose_matrix, euler_to_matrix3, look_at_matrix3, matrix3_to_euler, matrix3_to_quat,
                             normal_matrix, quat_to_matrix3, transform_normals, transform_points)


def rand_quats(n, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 0] < 0] *= -1
    return q


def icosphere(sub=2):
    t = (1 + 5 ** 0.5) / 2
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
                  [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    for _ in range(sub):
        e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        ue, inv = np.unique(e, axis=0, return_inverse=True)
        mids = V[ue[:, 0]] + V[ue[:, 1]]
        mids /= np.linalg.norm(mids, axis=1, keepdims=True)
        m = inv.reshape(-1).reshape(3, -1).T + len(V)
        V = np.concatenate([V, mids])
        a, b, c = F[:, 0], F[:, 1], F[:, 2]
        ab, bc, ca = m[:, 0], m[:, 1], m[:, 2]
        F = np.concatenate([np.stack([a, ab, ca], 1), np.stack([b, bc, ab], 1), np.stack([c, ca, bc], 1),
                            np.stack([ab, bc, ca], 1)])
    return V, F


# ----------------------------------------------------------------------------- Euler angles

def test_euler_round_trip_is_exact_near_and_at_gimbal_lock():
    rng = np.random.default_rng(1)
    cases = [(30, 89.9999, 40), (30, -89.9999, 40), (-120, 89.999999, 75), (10, 89.99995, -170),
             (45, 90, 20), (45, -90, 20), (0, 90, 0), (170, -90, -170), (12.5, 89.5, 3.0)]
    cases += [tuple(v) for v in rng.uniform(-180, 180, (200, 3))]
    cases += [(rng.uniform(-180, 180), s * (90 - 10.0 ** -rng.uniform(3, 9)), rng.uniform(-180, 180))
              for s in (1, -1) for _ in range(50)]
    for e in cases:
        m = euler_to_matrix3(e)
        e2 = matrix3_to_euler(m)
        assert np.abs(euler_to_matrix3(e2) - m).max() < 1e-12, (e, e2)
        assert -90.0 <= e2[1] <= 90.0


def test_euler_y_is_full_precision_near_90():
    # asin(-m20) loses ~half the digits next to +-90 degrees; atan2 with hypot keeps them
    for y in (89.9, 89.999, 89.99999, 89.9999999):
        e = matrix3_to_euler(euler_to_matrix3((20.0, y, -35.0)))
        assert abs(e[1] - y) < 1e-9, (y, e)
        assert abs(e[0] - 20.0) < 1e-4 and abs(e[2] + 35.0) < 1e-4    # each angle, not just the matrix


def test_euler_old_switch_error_is_gone():
    # with the old |sin y| > 0.999999 switch, y = 89.95 deg came back about 0.13 deg off in the matrix
    e = (37.0, 89.95, -61.0)
    m = euler_to_matrix3(e)
    e2 = matrix3_to_euler(m)
    assert np.allclose(e2, e, atol=1e-9)


def test_euler_at_gimbal_lock_puts_the_turn_in_x():
    m = euler_to_matrix3((50, 90, 20))           # at +90 only x - z matters
    e = matrix3_to_euler(m)
    assert e[2] == 0.0 and abs(e[1] - 90) < 1e-12 and abs(e[0] - 30) < 1e-9
    m = euler_to_matrix3((50, -90, 20))          # at -90 only x + z matters
    e = matrix3_to_euler(m)
    assert e[2] == 0.0 and abs(e[0] - 70) < 1e-9


def test_euler_matches_the_transform_module():
    from chimera3d.ops.transform import euler_xyz
    rng = np.random.default_rng(4)
    for e in rng.uniform(-180, 180, (100, 3)):
        m = euler_to_matrix3(e)
        assert np.allclose(matrix3_to_euler(m), euler_xyz(m), atol=1e-9)


def test_look_at_straight_down_and_up_round_trips():
    for eye, tgt in (((0, 0, 5), (0, 0, 0)), ((0, 0, -5), (0, 0, 0)), ((3, -2, 1), (0, 0, 0.5))):
        r = look_at_matrix3(np.array(eye, float), np.array(tgt, float))
        assert np.abs(euler_to_matrix3(matrix3_to_euler(r)) - r).max() < 1e-12


# ----------------------------------------------------------------------------- quaternions

def test_matrix3_to_quat_single_and_stack_are_identical():
    q = rand_quats(500, seed=2)
    mats = quat_to_matrix3(q)
    stack = matrix3_to_quat(mats)
    singles = np.array([matrix3_to_quat(m) for m in mats])
    assert stack.shape == (500, 4) and matrix3_to_quat(mats[0]).shape == (4,)
    assert np.array_equal(stack, singles)                       # bit for bit
    assert np.allclose(stack, q, atol=1e-12)
    assert (stack[:, 0] >= 0).all()


def test_matrix3_to_quat_every_branch():
    # trace > 0, then x, y or z largest (180 degree turns about each axis and diagonals)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1), (1, -1, 0), (1, 2, 3)]
    mats, want = [], []
    for ax in axes:
        a = np.asarray(ax, float) / np.linalg.norm(ax)
        for ang in (0.0, 0.3, 2.0, math.pi - 1e-9, math.pi):
            q = np.concatenate([[math.cos(ang / 2)], math.sin(ang / 2) * a])
            mats.append(quat_to_matrix3(q))
            want.append(q)
    mats, want = np.array(mats), np.array(want)
    got = matrix3_to_quat(mats)
    for g, w in zip(got, want):                  # q and -q are the same turn (w = 0 at 180 degrees)
        assert min(np.abs(g - w).max(), np.abs(g + w).max()) < 1e-9
    assert np.allclose(quat_to_matrix3(got), mats, atol=1e-12)
    assert np.array_equal(got, np.array([matrix3_to_quat(m) for m in mats]))


def test_io_and_points_quaternions_use_the_core():
    from chimera3d.io import convert as cv
    from chimera3d.ops import points as PT
    mats = quat_to_matrix3(rand_quats(300, seed=3))
    core = matrix3_to_quat(mats)
    assert np.array_equal(PT.mat_to_quat(mats), core)
    assert np.allclose(cv.mat_to_quat(mats), core, atol=1e-15)
    assert cv.mat_to_quat(mats[0]).shape == (4,)
    bad = np.full((3, 3), np.nan)
    assert np.allclose(cv.mat_to_quat(bad), [1, 0, 0, 0])      # files never carry NaN


# ----------------------------------------------------------------------------- normals

def test_transform_normals_regular_matrix_is_the_inverse_transpose():
    rng = np.random.default_rng(5)
    m = compose_matrix((1, 2, 3), (20, -40, 70), (2.0, 0.5, 1.5))
    n = rng.normal(size=(100, 3))
    want = n @ np.linalg.inv(m[:3, :3])                  # (inv(M)^T n^T)^T
    want /= np.linalg.norm(want, axis=1, keepdims=True)
    assert np.allclose(transform_normals(m, n), want, atol=1e-6)
    # a mirror keeps normals outward (inverse transpose, not the cofactor's flipped sign)
    mir = compose_matrix((0, 0, 0), (0, 0, 0), (-1, 1, 1))
    assert np.allclose(transform_normals(mir, [[1, 0, 0]]), [[-1, 0, 0]])


def test_transform_normals_singular_scale_flattens_onto_the_flat_side():
    V, F = icosphere(1)
    m = compose_matrix((0, 0, 0), (0, 0, 0), (1, 1, 0))         # squashed flat in z
    out = transform_normals(m, V)                               # sphere normals = positions
    has_z = np.abs(V[:, 2]) > 1e-6
    assert np.allclose(np.abs(out[has_z, 2]), 1.0, atol=1e-6)   # all across the flat side: +-Z
    assert np.all(np.sign(out[has_z, 2]) == np.sign(V[has_z, 2]))
    assert np.allclose(out[~has_z], 0.0)                        # side normals have no direction left
    # the limit of a tiny scale gives the same
    tiny = transform_normals(compose_matrix((0, 0, 0), (0, 0, 0), (1, 1, 1e-9)), V)
    assert np.allclose(tiny[has_z], out[has_z], atol=1e-6)
    # a rotated, squashed object: normals along its local flat axis, turned
    m2 = compose_matrix((0, 0, 0), (90, 0, 0), (1, 1, 0))
    o2 = transform_normals(m2, V[has_z])
    assert np.allclose(np.abs(o2[:, 1]), 1.0, atol=1e-6)


def test_transform_normals_never_raises_and_keeps_zero_and_nan_safe():
    assert np.allclose(normal_matrix(np.full((4, 4), np.nan)), np.eye(3))
    out = transform_normals(np.zeros((4, 4)), [[1, 0, 0], [0, 1, 0]])      # scale 0
    assert np.allclose(out, 0.0) and out.dtype == np.float32
    out = transform_normals(np.eye(4), [[0, 0, 0], [np.nan, 1, 0], [0, 0, 2]])
    assert np.allclose(out, [[0, 0, 0], [0, 1, 0], [0, 0, 1]])


def test_convert_normals_safe_uses_plus_z_for_lost_directions():
    from chimera3d.io import convert as cv
    m = compose_matrix((0, 0, 0), (0, 0, 0), (1, 1, 0))
    out = cv.transform_normals_safe(m, np.array([[1.0, 0, 0], [0.3, 0, 0.8], [np.nan, 0, 0]]))
    assert np.allclose(out, [[0, 0, 1], [0, 0, 1], [0, 0, 1]], atol=1e-6)


def _vertex_normals_reference(p, f):
    p = p.astype(np.float64)
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    vn = np.zeros_like(p)
    for k in range(3):
        np.add.at(vn, f[:, k], n)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    ln[ln == 0] = 1.0
    return vn / ln


def test_vertex_normals_match_the_reference_and_are_fast():
    V, F = icosphere(3)
    rng = np.random.default_rng(6)
    V = V * rng.uniform(0.8, 1.2, (len(V), 1))
    m = Mesh(positions=V, faces=F)
    vn = m.vertex_normals()
    assert vn.dtype == np.float32 and vn.shape == (len(V), 3)
    assert np.allclose(vn, _vertex_normals_reference(m.positions, m.faces), atol=1e-6)
    big = Mesh(positions=rng.normal(size=(100_000, 3)), faces=rng.integers(0, 100_000, (200_000, 3)))
    t0 = time.perf_counter()
    big.vertex_normals()
    assert time.perf_counter() - t0 < 1.0


def test_vertex_normals_nan_vertex_and_unused_vertex():
    V, F = icosphere(1)
    V = np.concatenate([V, [[5.0, 5.0, 5.0]]])                  # an unused vertex
    V[0] = np.nan
    m = Mesh(positions=V, faces=F)
    vn = m.vertex_normals()
    touches = np.isin(np.arange(len(V)), F[(F == 0).any(1)].reshape(-1))
    others = ~touches
    others[-1] = False
    assert np.isfinite(vn).all()
    assert np.allclose(np.linalg.norm(vn[others], axis=1), 1.0, atol=1e-5)
    assert np.allclose(vn[-1], 0.0)
    assert np.allclose(vn[others], V[others] / np.linalg.norm(V[others], axis=1, keepdims=True), atol=0.05)


def test_out_of_range_faces_say_run_clean():
    m = Mesh(positions=np.zeros((3, 3)), faces=[[0, 1, 5]])
    for fn in (m.vertex_normals, m.face_normals, m.surface_area, m.ensure_normals):
        with pytest.raises(C3DError, match="clean"):
            fn()
    m = Mesh(positions=np.eye(3), faces=[[0, 1, -1]])                # numpy would wrap this one silently
    with pytest.raises(C3DError, match="clean <name>"):
        m.vertex_normals()
    empty = Mesh(positions=np.zeros((0, 3)), faces=np.zeros((0, 3)))
    assert empty.vertex_normals().shape == (0, 3)


# ----------------------------------------------------------------------------- bounds / summary

def test_bounds_skip_nan_rows_and_report_float64_without_noise():
    sc = Scene()
    pos = np.array([[0, 0, 0], [1, 1, 1], [np.nan, 0, 0], [np.inf, 5, 5]], float)
    sc.add(Obj("m", "mesh", Mesh(positions=pos, faces=[[0, 1, 2]]), location=(0.3, -0.7, 0.1)))
    lo, hi = sc.bounds("m")
    assert lo.dtype == np.float64 and np.isfinite(lo).all() and np.isfinite(hi).all()
    assert lo.tolist() == [0.3, -0.7, 0.1]                       # exactly, no 0.30000001
    assert np.allclose(hi, [1.3, 0.3, 1.1])
    c = (lo + hi) / 2
    assert np.abs(c - [0.8, -0.2, 0.6]).max() < 1e-15            # float32 would be ~1e-8 off
    assert abs(float(np.float32(0.3)) - 0.3) > 1e-9              # (what the old float32 bounds carried)
    sc.add(Obj("bad", "points", Points(positions=np.full((3, 3), np.nan))))
    assert sc.bounds("bad") is None
    lo2, hi2 = sc.bounds()
    assert np.array_equal(lo2, lo) and np.array_equal(hi2, hi)
    assert sc.world_positions("m").dtype == np.float32            # unchanged
    assert sc.world_positions64("m").dtype == np.float64


def test_describe_and_summary_have_no_nan_and_survive_missing_data():
    sc = Scene()
    pos = np.array([[0, 0, 0], [2, 0, 0], [0, 0, 1], [np.nan, np.nan, np.nan]])
    sc.add(Obj("m", "mesh", Mesh(positions=pos, faces=[[0, 1, 2]])))
    sc.add(Obj("ghost", "mesh", None))
    sc.add(Obj("pts", "points", Points(positions=np.zeros((0, 3)))))
    s = sc.summary()
    assert "nan" not in s.lower()
    assert "size 2.00x0.00x1.00m" in s and "center 1,0,0.5" in s
    assert "no data" in sc.describe_object(sc.objects["ghost"])
    assert sc.stats() == {"objects": 3, "tris": 1, "verts": 4, "points": 0, "splats": 0}


# ----------------------------------------------------------------------------- material meta / files

def test_material_meta_round_trips_in_json_and_c3d(tmp_path):
    m = Material(name="leaf", texture="t", use_vertex_colors=False,
                 meta={"alpha_mode": "MASK", "alpha_cutoff": 0.3, "extras": {"author": "x", "n": [1, 2]}})
    d = m.to_json()
    assert d["meta"]["alpha_mode"] == "MASK"
    assert Material.from_json(json.loads(json.dumps(d))) == m
    assert "meta" not in Material(name="plain").to_json()          # nothing extra for plain materials
    assert Material.from_json({"name": "old"}).meta == {}
    sc = Scene()
    sc.materials["leaf"] = m
    sc.images["t"] = (b"\x89PNG fake", "image/png")
    sc.add(Obj("q", "mesh", Mesh(positions=np.eye(3), faces=[[0, 1, 2]]), materials=["leaf"]))
    p = sc.save(str(tmp_path / "s.c3d"))
    assert Scene.load(p).materials["leaf"] == m


def test_an_old_scene_file_still_loads(tmp_path):
    """A .c3d written before Material.meta / resolution existed (hand-built, version 1)."""
    path = tmp_path / "old.c3d"
    doc = {"format": "chimera3d", "version": 1, "unit": "m", "up": "Z", "fps": 24, "frame_start": 1,
           "frame_end": 48, "active_camera": "cam", "world": {"color": [0.05, 0.05, 0.06], "strength": 1.0},
           "materials": {"red": {"name": "red", "color": [1, 0, 0, 1], "metallic": 0.0, "roughness": 0.5,
                                 "emission": [0, 0, 0], "emission_strength": 0.0, "preset": "matte",
                                 "use_vertex_colors": True, "texture": None, "double_sided": True}},
           "images": {}, "meta": {},
           "objects": [{"name": "tri", "kind": "mesh", "location": [0, 0, 0], "rotation": [0, 0, 0],
                        "scale": [1, 1, 1], "materials": ["red"], "parent": None, "visible": True, "meta": {},
                        "data": {"arrays": {"positions": "arrays/0000_positions.npy",
                                            "faces": "arrays/0000_faces.npy"}, "smooth": True}},
                       {"name": "cam", "kind": "camera", "location": [0, -5, 1], "rotation": [90, 0, 0],
                        "scale": [1, 1, 1], "materials": [], "parent": None, "visible": True, "meta": {},
                        "data": {"lens_mm": 35.0, "sensor_mm": 36.0, "clip_start": 0.05, "clip_end": 100.0,
                                 "anim": {"preset": "orbit", "params": {"cuts": [10]},
                                          "arrays": {"positions": "arrays/0001_cam_positions.npy",
                                                     "rotations": "arrays/0001_cam_rotations.npy",
                                                     "lens_mm": "arrays/0001_cam_lens_mm.npy"}}}}]}

    def npy(a):
        b = io.BytesIO()
        np.save(b, a)
        return b.getvalue()
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("scene.json", json.dumps(doc))
        z.writestr("arrays/0000_positions.npy", npy(np.eye(3, dtype=np.float32)))
        z.writestr("arrays/0000_faces.npy", npy(np.array([[0, 1, 2]], np.int32)))
        z.writestr("arrays/0001_cam_positions.npy", npy(np.zeros((48, 3), np.float32)))
        z.writestr("arrays/0001_cam_rotations.npy", npy(np.tile([1, 0, 0, 0], (48, 1)).astype(np.float32)))
        z.writestr("arrays/0001_cam_lens_mm.npy", npy(np.full(48, 35, np.float32)))
    sc = Scene.load(str(path))
    assert sc.materials["red"].meta == {} and sc.objects["tri"].data.n_faces == 1
    assert sc.objects["cam"].data.anim.n_frames == 48 and sc.objects["cam"].data.anim.params["cuts"] == [10]
    assert sc.resolution() == (1920, 1080)
    assert "1 tris" in sc.summary()
    sc.save(str(tmp_path / "again.c3d"))                                    # and writes back
    assert Scene.load(str(tmp_path / "again.c3d")).materials["red"] == sc.materials["red"]


def test_select_all_on_an_empty_scene_says_what_to_do():
    sc = Scene()
    for kinds in (None, ("mesh",), ("points", "splats")):
        with pytest.raises(C3DError) as e:
            sc.select("all", kinds)
        assert str(e.value).endswith("Add or import one first")
    with pytest.raises(C3DError, match="Add or import one first$"):
        sc.get(None, ("mesh",))
    sc.add(Obj("l", "light", Light()))
    with pytest.raises(C3DError, match="no mesh in the scene. Add or import one first"):
        sc.select("all", ("mesh",))


def test_resolution_reads_meta_with_the_mixxer_default():
    sc = Scene()
    assert sc.resolution() == (1920, 1080)
    sc.meta["resolution"] = [1280, 720]
    assert sc.resolution() == (1280, 720)
    sc.meta["resolution"] = (1080.0, 1920.0)
    assert sc.resolution() == (1080, 1920) and all(type(v) is int for v in sc.resolution())
    for bad in ([0, 100], [-5, 10], "big", [1920], [np.nan, 1080], [1920.5, 1080], None, [10 ** 7, 10]):
        sc.meta["resolution"] = bad
        assert sc.resolution() == (1920, 1080), bad
    sc.meta = None                                   # damaged meta never raises
    assert Scene.resolution(sc) == (1920, 1080)


def test_docstrings_state_the_conventions():
    import chimera3d.scene as S
    assert "OBJECT space" in Points.__doc__ and "OBJECT space" in Splats.__doc__
    assert "bottom-left" in S.__doc__ and "REPLACES" in Material.__doc__
    for key in ("cuts", "hits", "beat_frames", "frame_start", "recipe", "song"):
        assert key in CameraAnim.__doc__
    assert "world-space" not in S.__doc__ and "world units" not in (Splats.__doc__ or "")


def test_transform_points_and_camera_defaults_unchanged():
    m = compose_matrix((1, 0, 0), (0, 0, 90), (2, 2, 2))
    assert np.allclose(transform_points(m, [[1, 0, 0]]), [[1, 2, 0]], atol=1e-6)
    assert Camera().fov_deg() == pytest.approx(39.5978, abs=1e-3)
    sp = Splats(positions=np.zeros((1, 3)), scales=np.ones((1, 3)), rotations=[[1, 0, 0, 0]], colors=np.ones((1, 3)),
                opacities=[1.0])
    assert sp.n_splats == 1
    anim = CameraAnim(positions=np.zeros((2, 3)), rotations=np.tile([1, 0, 0, 0], (2, 1)), lens_mm=[35, 35])
    assert anim.n_frames == 2 and anim.params == {}


# ----------------------------------------------------------------------------- review fixes

def test_resolution_reads_wxh_text_and_never_single_digits_of_it():
    sc = Scene()
    sc.meta["resolution"] = "1280x720"
    assert sc.resolution() == (1280, 720)                 # (indexing the text gave (1, 9) for '1920x1080')
    sc.meta["resolution"] = "1080 x 1920"
    assert sc.resolution() == (1080, 1920)
    sc.meta["resolution"] = np.array([800, 600])
    assert sc.resolution() == (800, 600)
    for bad in ("1920", "wide", "1920x1080x3", [True, True], [1, False], (640, 480, 3), {0: 640, 1: 480},
                np.array(5), np.array([[640, 480]])):
        sc.meta["resolution"] = bad
        assert sc.resolution() == (1920, 1080), bad


def test_a_scene_file_with_null_meta_and_world_still_works(tmp_path):
    path = tmp_path / "nulls.c3d"
    doc = {"format": "chimera3d", "version": 1, "fps": 24, "frame_start": 1, "frame_end": 10, "world": None,
           "meta": None, "materials": {}, "images": {}, "objects": []}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("scene.json", json.dumps(doc))
    sc = Scene.load(str(path))
    assert sc.meta == {} and sc.world == {} and sc.resolution() == (1920, 1080)
    from chimera3d.io import add_note, load_file
    add_note(sc, "x")                                     # io writes notes into meta: no crash
    assert load_file(str(path)).meta == {}


# ----------------------------------------------------------------------------- phase 3 fixes (fix-core)

from chimera3d import scene as S  # noqa: E402


def test_k2_parse_color_junk_is_a_clean_error():
    want = "bad color '{}'. use a name like red or gold, hex like #ff0044, or r,g,b like 255,0,68"
    for bad in ("0,5", "1,2", "1,2,3,4,5", "nan,0,0", "1,nan,2", "inf", "1e999,0,0", "-1,0,0", "256,0,0",
                "255,0,0,300", "1,,2", "#12", "#gggggg", "blurple", "", "  ", "rgb(1,2)"):
        with pytest.raises(C3DError) as e:
            S.parse_color(bad)
        assert str(e.value) == want.format(bad), bad
    for bad in ((1, 2), (1, 2, 3, 4, 5), (math.nan, 0, 0), "x", 5, None):
        with pytest.raises(C3DError):
            S.parse_color(bad if not isinstance(bad, str) else [bad])
    lin = S.parse_color("255,0,68")
    assert lin[0] == 1.0 and lin[1] == 0.0 and abs(lin[2] - S.srgb_to_linear([68 / 255])[0]) < 1e-6 and lin[3] == 1
    assert S.parse_color("1,0,0,0.5")[3] == 0.5 and abs(S.parse_color("255,0,68,128")[3] - 128 / 255) < 1e-9
    assert S.parse_color("rgb(255, 0, 68)") == S.parse_color("(255,0,68)") == lin == S.parse_color("#ff0044")
    assert S.parse_color((1.0, 0.0, 0.0)) == (1.0, 0.0, 0.0, 1.0)


def test_k3_unique_names_keep_their_digits():
    sc = Scene()
    for n in ("gray16", "gray16", "gray16", "tiny_4x4", "tiny_4x4", "rock", "rock", "rock", "cube2", "cube2"):
        sc.add(Obj(n, "empty"))
    assert list(sc.objects) == ["gray16", "gray16_2", "gray16_3", "tiny_4x4", "tiny_4x4_2", "rock", "rock2",
                                "rock3", "cube2", "cube2_2"]
    assert S.unique_name("rock_", {"rock_"}) == "rock2" and S.unique_name("a b", set()) == "a_b"
    assert S.unique_name("", {"object"}) == "object2" and sc.unique_name("tree") == "tree"


def test_k4_css_colour_names():
    css = {"darkblue": "#00008b", "lightblue": "#add8e6", "crimson": "#dc143c", "coral": "#ff7f50",
           "salmon": "#fa8072", "turquoise": "#40e0d0", "indigo": "#4b0082", "maroon": "#800000", "olive": "#808000",
           "tan": "#d2b48c", "lavender": "#e6e6fa", "royalblue": "#4169e1", "aliceblue": "#f0f8ff",
           "rebeccapurple": "#663399", "lightgoldenrodyellow": "#fafad2", "slategrey": "#708090", "mint": "#98ff98"}
    for name, hexv in css.items():
        assert S.NAMED_COLORS[name] == hexv and S.parse_color(name) == S.parse_color(hexv), name
    assert len([k for k in S.NAMED_COLORS if k in S._CSS_COLORS]) == len(S._CSS_COLORS) >= 120
    # the names Chimera3D had keep their own shades; dark grey is darker than grey (CSS's is lighter)
    assert S.NAMED_COLORS["red"] == "#e01b24" and S.NAMED_COLORS["hotpink"] == "#ff1493"
    assert S.parse_color("darkgrey")[0] < S.parse_color("grey")[0] and S.NAMED_COLORS["darkgray"] == "#404040"
    for typed in ("Dark Blue", "dark-blue", "DARK_BLUE", " darkblue "):
        assert S.parse_color(typed) == S.parse_color("#00008b"), typed


def _kinds_scene():
    sc = Scene()
    sc.add(Obj("photo", "mesh", Mesh(positions=np.eye(3), faces=[[0, 1, 2]])))
    sc.add(Obj("photo_points", "points", Points(positions=np.eye(3))))
    sc.add(Obj("photo_splats", "splats", Splats(positions=np.zeros((1, 3)), scales=np.ones((1, 3)),
                                                rotations=[[1, 0, 0, 0]], colors=np.ones((1, 3)), opacities=[1.0])))
    return sc


def test_f1_wrong_kind_errors_name_what_fits():
    sc = _kinds_scene()
    with pytest.raises(C3DError) as e:
        sc.get("photo", ("points", "splats"))
    assert str(e.value) == "'photo' is a mesh; this needs points/splats: photo_points, photo_splats"
    err = sc.kind_error(sc.objects["photo_points"], ("mesh",), "noise")
    assert str(err) == "'photo_points' is a point cloud; noise works on meshes: photo. for stray points: denoise photo_points"
    only = Scene()
    only.add(Obj("rock", "mesh", Mesh(positions=np.eye(3), faces=[[0, 1, 2]])))
    assert str(only.kind_error(only.objects["rock"], ("points", "splats"), "denoise")) == (
        "'rock' is a mesh; denoise works on points/splats and the scene has none. points from it: sample rock 50k")


def test_f4_it_this_that_pick_the_only_object():
    sc = _kinds_scene()
    assert sc.get("it", ("mesh",)).name == "photo" and sc.get("THAT", ("points",)).name == "photo_points"
    with pytest.raises(C3DError, match=r"which object is 'it'\? use its name: photo_points, photo_splats"):
        sc.get("it", ("points", "splats"))
    sc.add(Obj("it", "empty"))
    assert sc.get("it").name == "it"                                       # an object really named 'it' wins


def _c3d_file(path, doc, arrays=None, compress=zipfile.ZIP_STORED):
    def npy(a):
        b = io.BytesIO()
        np.save(b, a)
        return b.getvalue()
    with zipfile.ZipFile(path, "w", compression=compress) as z:
        z.writestr("scene.json", json.dumps(doc))
        for ref, a in (arrays or {}).items():
            z.writestr(ref, npy(a) if isinstance(a, np.ndarray) else a)
    return str(path)


def _doc(objects, **top):
    d = {"format": "chimera3d", "version": 1, "fps": 24, "frame_start": 1, "frame_end": 48, "materials": {},
         "images": {}, "objects": objects, "world": {"color": [0.1, 0.1, 0.1], "strength": 1.0}, "meta": {}}
    d.update(top)
    return d


def _mesh_obj(name="m", pos="arrays/0000_positions.npy", faces="arrays/0000_faces.npy"):
    return {"name": name, "kind": "mesh", "location": [0, 0, 0], "rotation": [0, 0, 0], "scale": [1, 1, 1],
            "materials": [], "parent": None, "visible": True, "meta": {},
            "data": {"arrays": {"positions": pos, "faces": faces}, "smooth": True}}


TRI = {"arrays/0000_positions.npy": np.eye(3, dtype=np.float32),
       "arrays/0000_faces.npy": np.array([[0, 1, 2]], np.int32)}


def test_f7_wrong_json_types_are_a_damaged_scene_not_a_later_crash(tmp_path):
    light = {"name": "L", "kind": "light", "data": {"kind": "spot", "power": "lots"}}
    cases = [(_doc([_mesh_obj()], fps="abc"), "fps is not a number"),
             (_doc([dict(_mesh_obj(), name=12345)]), "an object's name is not text"),
             (_doc([_mesh_obj(), light]), "light L power is not a number"),
             (_doc([dict(_mesh_obj(), location="here")]), "object m location is not 3 numbers"),
             (_doc([dict(_mesh_obj(), kind="blob")]), "object m has an unknown kind"),
             (_doc([_mesh_obj()], materials={"x": {"color": "red"}}), "material x colour is not 3 numbers"),
             (_doc([_mesh_obj(faces="arrays/missing.npy")]), "'arrays/missing.npy' is missing"),
             (_doc("nope"), "objects is not a list"),
             ({"format": "other"}, "scene.json is not a Chimera3D scene")]
    for i, (doc, why) in enumerate(cases):
        p = _c3d_file(tmp_path / f"bad{i}.c3d", doc, TRI)
        with pytest.raises(C3DError) as e:
            Scene.load(p)
        assert f"{p} is a damaged Chimera3D scene ({why})" in str(e.value), (why, str(e.value))
    nulls = _doc([_mesh_obj()], fps=None, frame_start=None, frame_end=None, active_camera="nobody")
    sc = Scene.load(_c3d_file(tmp_path / "nulls.c3d", nulls, TRI))           # nulls read as the defaults
    assert (sc.fps, sc.frame_start, sc.frame_end, sc.active_camera) == (24, 1, 240, None)
    cut = dict(TRI)
    cut["arrays/0000_positions.npy"] = TRI["arrays/0000_positions.npy"].tobytes()[:5]   # not a .npy at all
    with pytest.raises(C3DError, match="damaged"):
        Scene.load(_c3d_file(tmp_path / "cut.c3d", _doc([_mesh_obj()]), cut))
    b = io.BytesIO()
    np.save(b, np.zeros((1000, 3), np.float32))
    short = dict(TRI, **{"arrays/0000_positions.npy": b.getvalue()[:400]})   # a header asking for more than is there
    with pytest.raises(C3DError, match=r"object m positions is cut short"):
        Scene.load(_c3d_file(tmp_path / "short.c3d", _doc([_mesh_obj()]), short))


def test_f7_parts_that_unpack_far_beyond_the_file_are_refused_before_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "LOAD_FLOOR", 1_000_000)                 # (a 64 MB bomb would be slow to build)
    zeros = np.zeros((300_000, 3), np.float32)                      # 3.6 MB of zeros deflate to a few KB
    bomb = _c3d_file(tmp_path / "bomb.c3d", _doc([_mesh_obj()]), {**TRI, "arrays/0000_positions.npy": zeros},
                     compress=zipfile.ZIP_DEFLATED)
    reads = []
    real_read = zipfile.ZipFile.read
    monkeypatch.setattr(zipfile.ZipFile, "read", lambda self, name, pwd=None: reads.append(name) or
                        real_read(self, name, pwd))
    with pytest.raises(C3DError, match=r"bomb.c3d is a damaged Chimera3D scene \(its parts unpack to"):
        Scene.load(bomb)
    assert reads == ["scene.json"]                                  # nothing else was unpacked
    many = _doc([_mesh_obj(f"m{i}", pos="arrays/big.npy") for i in range(20)])  # one part named by 20 objects
    p = _c3d_file(tmp_path / "many.c3d", many, {**TRI, "arrays/big.npy": np.zeros((100_000, 3), np.float32)},
                  compress=zipfile.ZIP_DEFLATED)
    with pytest.raises(C3DError, match="its parts unpack to"):
        Scene.load(p)
    reads.clear()
    two = _doc([_mesh_obj("a"), _mesh_obj("b")])                    # within the limit: read once, two own arrays
    sc = Scene.load(_c3d_file(tmp_path / "two.c3d", two, TRI))
    assert reads.count("arrays/0000_positions.npy") == 1
    sc.objects["a"].data.positions[0, 0] = 9.0
    assert sc.objects["b"].data.positions[0, 0] == 1.0


def test_f7_our_own_files_still_load(tmp_path):
    sc = _kinds_scene()
    sc.add(Obj("key", "light", Light(kind="spot", power=900)))
    sc.add(Obj("cam", "camera", Camera(anim=CameraAnim(positions=np.zeros((5, 3)), rotations=np.tile([1, 0, 0, 0], (5, 1)),
                                                       lens_mm=np.full(5, 35.0), params={"cuts": [3]}))))
    sc.materials["red"] = Material(name="red", color=(1, 0, 0, 1))
    sc.objects["photo"].materials = ["red"]
    p = sc.save(str(tmp_path / "ok.c3d"))
    back = Scene.load(p)
    assert list(back.objects) == list(sc.objects) and back.active_camera == "cam"
    assert back.objects["key"].data.power == 900 and back.objects["cam"].data.anim.params == {"cuts": [3]}
    assert back.materials["red"] == sc.materials["red"]


# ---------------------------------------------------------------- the sweep: names, did-you-mean by kind

@pytest.mark.parametrize("raw,want", [("rock", "rock"), ("rock.001", "rock.001"), ("C3D_CAM_hero", "C3D_CAM_hero"),
                                      ("tiny_4x4", "tiny_4x4"), ("my rock", "my_rock"), ("../../x", "x"),
                                      ("a;b", "a_b"), ("../up", "up"), ("$(rm -rf /)", "rm_-rf"), ("..", "object"),
                                      ("-x", "x"), ("café", "café"), ("x" * 60, "x" * 48)])
def test_clean_name_keeps_clean_names_and_cleans_the_rest(raw, want):
    from chimera3d.scene import clean_name
    assert clean_name(raw) == want


def test_add_rename_and_load_clean_object_names(tmp_path):
    from chimera3d.scene import clean_name
    sc = Scene()
    a = sc.add(Obj("../../x", "mesh", Mesh(np.zeros((3, 3)), [[0, 1, 2]])))
    b = sc.add(Obj("a;b", "light", Light()))
    assert (a.name, b.name) == ("x", "a_b")
    sc.rename("x", "../y z")
    assert "y_z" in sc.objects and "x" not in sc.objects
    with pytest.raises(C3DError):
        sc.rename("y_z", "%%%")
    # a file written by older code with unclean names: the names, parents and the active camera are cleaned
    sc2 = Scene()
    sc2.objects["../cam"] = Obj("../cam", "camera", Camera())
    sc2.objects["p;q"] = Obj("p;q", "mesh", Mesh(np.zeros((3, 3)), [[0, 1, 2]]))
    sc2.objects["kid"] = Obj("kid", "mesh", Mesh(np.zeros((3, 3)), [[0, 1, 2]]), parent="p;q")
    sc2.active_camera = "../cam"
    path = str(tmp_path / "old.c3d")
    sc2.save(path)
    back = Scene.load(path)
    assert list(back.objects) == ["cam", "p_q", "kid"]
    assert back.objects["kid"].parent == "p_q" and back.active_camera == "cam"
    assert all(clean_name(n) == n for n in back.objects)


def test_a_wrong_name_suggests_objects_of_the_kinds_asked_for():
    """'downsample pointcloud 20k' said "did you mean photo?" (a mesh); the points and splats are named instead."""
    sc = _kinds_scene()
    with pytest.raises(C3DError) as e:
        sc.get("pointcloud", ("points", "splats"))
    msg = str(e.value)
    assert "points/splats here: photo_points, photo_splats" in msg and "did you mean photo?" not in msg
    with pytest.raises(C3DError) as e:
        sc.get("photo_pts", ("points", "splats"))
    assert "did you mean" in str(e.value) and "photo_points" in str(e.value).split("?")[0]

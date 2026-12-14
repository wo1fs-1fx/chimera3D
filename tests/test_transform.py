"""Tests for chimera3d/ops/transform.py (object transforms and object commands)."""
import math

import numpy as np
import pytest

from chimera3d import mesh_utils as mu
from chimera3d import run
from chimera3d.scene import Material, Mesh, Obj, Points, Scene, Splats, quat_to_matrix3


# ---------------------------------------------------------------- meshes built with numpy

def box(sx=1.0, sy=1.0, sz=1.0, center=(0.0, 0.0, 0.0)):
    """Closed box, outward winding. Vertex index = 4*ix + 2*iy + iz."""
    p = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * [sx, sy, sz] + center
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return Mesh(positions=p, faces=f)


def uv_sphere(rings=16, segs=32, r=1.0):
    th = np.linspace(0, np.pi, rings + 1)[1:-1]
    ph = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    pts = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3) * r
    pts = np.vstack([[0, 0, r], pts, [0, 0, -r]])
    n = len(pts)
    j = np.arange(segs)
    jn = (j + 1) % segs
    faces = [np.stack([np.zeros(segs, int), 1 + j, 1 + jn], 1)]
    for i in range(rings - 2):
        a, b = 1 + i * segs + j, 1 + (i + 1) * segs + j
        c, d = 1 + (i + 1) * segs + jn, 1 + i * segs + jn
        faces += [np.stack([a, b, c], 1), np.stack([a, c, d], 1)]
    faces.append(np.stack([np.full(segs, n - 1), 1 + (rings - 2) * segs + jn, 1 + (rings - 2) * segs + j], 1))
    return Mesh(positions=pts, faces=np.concatenate(faces))


def make_scene(tmp_path, objs, materials=()):
    sc = Scene()
    for m in materials:
        sc.materials[m.name] = m
    for o in objs:
        sc.add(o)
    path = str(tmp_path / "s.c3d")
    sc.save(path)
    return path


def go(path, line):
    ok, res = run(line, scene=path)
    assert ok, res[-1]["message"]
    return res[-1]["message"]


def fail(path, line):
    ok, res = run(line, scene=path)
    assert not ok
    return res[-1]["message"]


def wb(path, name):
    sc = Scene.load(path)
    lo, hi = sc.bounds(name)
    return np.asarray(lo), np.asarray(hi)


def world_pts(path, name):
    sc = Scene.load(path)
    return sc.world_positions(name).astype(np.float64)


def mesh_obj(name, mesh, **kw):
    return Obj(name=name, kind="mesh", data=mesh, **kw)


# ---------------------------------------------------------------- move

def test_move_relative_and_to(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(2, 1, 0.5))])
    msg = go(path, "move rock 0,0,1")
    assert "center 0,0,1" in msg
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, [0, 0, 1])
    go(path, "move rock --to 3,-2,0.25")
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, [3, -2, 0.25])
    go(path, "move rock 1 0 0")              # three numbers instead of x,y,z
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, [4, -2, 0.25])
    sc = Scene.load(path)
    assert np.allclose(sc.objects["rock"].data.positions, box(2, 1, 0.5).positions)  # geometry stays local


@pytest.mark.parametrize("form,delta", [("up 0.5", [0, 0, 0.5]), ("left 20cm up 1", [-0.2, 0, 1]),
                                        ("z=2", [0, 0, 2]), ("x 1 y -1", [1, -1, 0]), ("forward 1", [0, -1, 0]),
                                        ("2 up", [0, 0, 2]), ("0,0,50cm", [0, 0, 0.5])])
def test_move_directions(tmp_path, form, delta):
    path = make_scene(tmp_path, [mesh_obj("rock", box())])
    go(path, f"move rock {form}")
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, delta)


def test_move_near_misses_say_what_to_type(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box())])
    assert "move rock up 2" in fail(path, "move rock 2")
    assert "move rock up 0.5" in fail(path, "move rock up")
    assert "move rock 0,0,1" in fail(path, "move rock sideways 3")


def test_move_all_moves_group_and_needs_numbers(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("a", box(center=(-2, 0, 0))), mesh_obj("b", box(center=(2, 0, 1)))])
    go(path, "move all --to 0,0,0")
    lo, hi = wb(path, "a")
    lo2, hi2 = wb(path, "b")
    assert np.allclose(np.minimum(lo, lo2) + np.maximum(hi, hi2), 0)
    assert np.allclose((lo2 + hi2) / 2 - (lo + hi) / 2, [4, 0, 1])     # spacing kept
    assert "move a 0,0,1" in fail(path, "move a")


# ---------------------------------------------------------------- rotate

def test_rotate_z90_maps_x_to_y(tmp_path):
    m = Mesh(positions=[[1, 0, 0], [-1, 0.1, 0], [-1, -0.1, 0]], faces=[[0, 1, 2]])
    path = make_scene(tmp_path, [mesh_obj("tri", m)])
    go(path, "rotate tri z 90")
    p = world_pts(path, "tri")
    assert np.allclose(p[0], [0, 1, 0], atol=1e-6)
    sc = Scene.load(path)
    assert np.allclose(sc.objects["tri"].rotation, [0, 0, 90])


@pytest.mark.parametrize("form", ["z 90", "0,0,90", "90", "z90", "0 0 1 90", "Z 90"])
def test_rotate_forms_are_equivalent(tmp_path, form):
    path = make_scene(tmp_path, [mesh_obj("rock", box(2, 1, 0.5))])
    go(path, f"rotate rock {form}")
    lo, hi = wb(path, "rock")
    assert np.allclose(hi - lo, [1, 2, 0.5], atol=1e-6)


def test_rotate_bad_axis_says_what_to_type(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box())])
    msg = fail(path, "rotate rock sideways")
    assert "rotate rock z 90" in msg


def test_rotate_keeps_grounded_object_on_floor(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 1, 3, center=(0, 0, 1.5)))])
    msg = go(path, "rotate rock x 90")
    lo, hi = wb(path, "rock")
    assert abs(lo[2]) < 1e-6 and np.allclose(hi - lo, [1, 3, 1], atol=1e-6)
    assert "kept on the ground" in msg


def test_rotate_light_by_name(tmp_path):
    from chimera3d.scene import Light
    path = make_scene(tmp_path, [mesh_obj("rock", box()), Obj(name="sun", kind="light", data=Light(kind="sun"),
                                                             location=(1, 2, 3))])
    go(path, "rotate sun x 45")
    sc = Scene.load(path)
    assert np.allclose(sc.objects["sun"].rotation, [45, 0, 0]) and np.allclose(sc.objects["sun"].location, [1, 2, 3])


# ---------------------------------------------------------------- scale / fit

def test_scale_uniform_and_clamp(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 2, 3))])
    go(path, "scale rock 2")
    lo, hi = wb(path, "rock")
    assert np.allclose(hi - lo, [2, 4, 6]) and np.allclose((lo + hi) / 2, 0)
    msg = go(path, "scale rock 0")
    assert "clamped" in msg
    lo, hi = wb(path, "rock")
    assert np.allclose(hi - lo, [0.002, 0.004, 0.006], rtol=1e-4)
    go(path, "scale rock 50%")
    lo, hi = wb(path, "rock")
    assert np.allclose(hi - lo, [0.001, 0.002, 0.003], rtol=1e-4)


def test_scale_per_axis_on_rotated_object_uses_world_axes(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 1, 1))])
    go(path, "rotate rock z 45")
    before = world_pts(path, "rock")
    go(path, "scale rock 2,1,1")
    after = world_pts(path, "rock")
    c = (before.min(0) + before.max(0)) / 2
    expect = (before - c) * [2, 1, 1] + c
    assert np.allclose(after, expect, atol=1e-5)
    sc = Scene.load(path)
    o = sc.objects["rock"]
    assert np.allclose(o.rotation, [0, 0, 45]) or np.all(np.isfinite(o.rotation))


def test_fit_longest_and_height(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(4, 2, 1))])
    msg = go(path, "fit rock 2")
    lo, hi = wb(path, "rock")
    assert np.allclose(hi - lo, [2, 1, 0.5]) and "x0.5" in msg
    go(path, "fit rock 3 height")
    lo, hi = wb(path, "rock")
    assert np.allclose(hi - lo, [12, 6, 3])
    go(path, "fit rock 1 --axis width")
    lo, hi = wb(path, "rock")
    assert np.allclose(hi - lo, [1, 0.5, 0.25])


def test_fit_keeps_grounded_and_object_can_be_omitted(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 1, 1, center=(5, 5, 0.5)))])
    go(path, "fit 4")                         # one mesh in the scene: the name can be left out
    lo, hi = wb(path, "rock")
    assert np.allclose(hi - lo, [4, 4, 4]) and abs(lo[2]) < 1e-9
    assert np.allclose((lo + hi)[:2] / 2, [5, 5])


def test_fit_flat_axis_error(tmp_path):
    m = Mesh(positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]])
    path = make_scene(tmp_path, [mesh_obj("plane", m)])
    msg = fail(path, "fit plane 2 height")
    assert "fit plane 2" in msg


# ---------------------------------------------------------------- center / ground

def test_center_and_center_xy(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 1, 1, center=(3, 4, 5)))])
    go(path, "center rock xy")
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, [0, 0, 5])
    go(path, "center rock")
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, [0, 0, 0])


def test_ground_and_ground_all_moves_group_together(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("a", box(center=(0, 0, 3))), mesh_obj("b", box(center=(2, 0, 5)))])
    go(path, "ground a")
    lo, _ = wb(path, "a")
    assert abs(lo[2]) < 1e-9
    go(path, "move a 0,0,7")
    go(path, "ground all")
    la, _ = wb(path, "a")
    lb, _ = wb(path, "b")
    assert abs(min(la[2], lb[2])) < 1e-9
    assert np.isclose(la[2] - lb[2], 7 - 4.5)            # a's bottom was at 7, b's at 4.5: gap kept
    msg = go(path, "ground b")
    assert "already on the ground" in msg


# ---------------------------------------------------------------- upaxis / face

def test_upaxis_y_turns_y_up_tall_box_into_z_up(tmp_path):
    m = box(1, 3, 1, center=(0, 1.5, 0))            # tall along +Y (a Y-up model standing on y=0)
    m.positions[:, 0] += np.where(m.positions[:, 1] > 2.9, 0.0, 0.0)
    path = make_scene(tmp_path, [mesh_obj("statue", m)])
    go(path, "upaxis statue y")
    lo, hi = wb(path, "statue")
    assert np.allclose(hi - lo, [1, 1, 3], atol=1e-6)
    p = world_pts(path, "statue")
    top = np.asarray(m.positions)[:, 1] > 2.9        # what was the top (+Y) is now the top (+Z)
    assert np.all(p[top, 2] > p[~top, 2].max() - 1e-6)
    # glTF-style front (+Z in a Y-up model) now faces -Y
    sc = Scene.load(path)
    r = sc.world_matrix("statue")[:3, :3]
    assert np.allclose(r @ [0, 0, 1], [0, -1, 0], atol=1e-9)
    assert np.allclose(r @ [0, 1, 0], [0, 0, 1], atol=1e-9)


@pytest.mark.parametrize("axis,vec", [("x", [1, 0, 0]), ("-x", [-1, 0, 0]), ("y", [0, 1, 0]),
                                      ("z", [0, 0, 1]), ("-z", [0, 0, -1])])
def test_face_turns_front_to_minus_y(tmp_path, axis, vec):
    path = make_scene(tmp_path, [mesh_obj("car", box(1, 1, 1))])
    go(path, f"face car {axis}")
    sc = Scene.load(path)
    r = sc.world_matrix("car")[:3, :3]
    assert np.allclose(r @ vec, [0, -1, 0], atol=1e-9)


@pytest.mark.parametrize("axis,vec", [("y", [0, 1, 0]), ("-y", [0, -1, 0]), ("x", [1, 0, 0]),
                                      ("-x", [-1, 0, 0]), ("-z", [0, 0, -1])])
def test_upaxis_maps_axis_to_z(tmp_path, axis, vec):
    path = make_scene(tmp_path, [mesh_obj("m", box(1, 1, 1))])
    go(path, f"upaxis m {axis}")
    sc = Scene.load(path)
    r = sc.world_matrix("m")[:3, :3]
    assert np.allclose(r @ vec, [0, 0, 1], atol=1e-9)
    assert "already" in go(path, "upaxis m z")


# ---------------------------------------------------------------- apply

def test_apply_bakes_and_keeps_world_positions_and_normals(tmp_path):
    m = uv_sphere(8, 16)
    m.normals = m.vertex_normals()
    path = make_scene(tmp_path, [mesh_obj("ball", m)])
    go(path, "rotate ball x 30; scale ball 2,1,0.5; move ball 1,2,3")
    before = world_pts(path, "ball")
    msg = go(path, "apply ball")
    assert "baked" in msg
    sc = Scene.load(path)
    o = sc.objects["ball"]
    assert o.location == (0, 0, 0) and o.rotation == (0, 0, 0) and o.scale == (1, 1, 1)
    assert np.allclose(sc.world_positions("ball"), before, atol=1e-5)
    # baked normals agree with the geometry (outward, unit length)
    vn = o.data.vertex_normals()
    assert np.all(np.einsum("ij,ij->i", vn, o.data.normals) > 0.9)
    assert mu.signed_volume(o.data.positions, o.data.faces) > 0


def test_apply_negative_scale_keeps_outward_winding(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("ball", uv_sphere(8, 16))])
    go(path, "scale ball -1,1,1")
    go(path, "apply ball")
    sc = Scene.load(path)
    m = sc.objects["ball"].data
    assert mu.signed_volume(m.positions, m.faces) > 0


# ---------------------------------------------------------------- duplicate / delete / rename / hide / show

def test_duplicate_delete_rename_hide_show(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box())])
    assert "rock2" in go(path, "duplicate rock")
    go(path, "duplicate rock big --offset 3,0,0")
    lo, hi = wb(path, "big")
    assert np.allclose((lo + hi) / 2, [3, 0, 0])
    assert "reserved by Mixxer" in fail(path, "rename big MX_rock")
    assert "already exists" in fail(path, "rename big rock")
    go(path, "rename big boulder")
    go(path, "hide boulder")
    assert not Scene.load(path).objects["boulder"].visible
    msg = go(path, "show all")
    assert "boulder" in msg and Scene.load(path).objects["boulder"].visible
    go(path, "delete rock2")
    assert list(Scene.load(path).objects) == ["rock", "boulder"]
    go(path, "delete all")
    assert not Scene.load(path).objects


def test_derived_names_never_use_mixxer_prefixes(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("MX_rock", box())])
    go(path, "duplicate MX_rock")
    go(path, "array MX_rock 2")
    assert not [n for n in Scene.load(path).objects if n != "MX_rock" and n.upper().startswith("MX_")]


def test_duplicate_is_independent_copy(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box())])
    go(path, "duplicate rock copy")
    go(path, "scale copy 3")
    sc = Scene.load(path)
    assert sc.objects["rock"].scale == (1, 1, 1)
    assert sc.objects["copy"].scale == (3, 3, 3)


# ---------------------------------------------------------------- join / separate

def test_join_merges_materials_colors_and_transforms(tmp_path):
    a = box(center=(0, 0, 0))
    a.colors = np.tile([1, 0, 0, 1], (8, 1))
    b = box(center=(0, 0, 0))
    b.uvs = np.zeros((8, 2))
    mats = [Material(name="red", color=(1, 0, 0, 1)), Material(name="blue", color=(0, 0, 1, 1))]
    path = make_scene(tmp_path, [mesh_obj("a", a, materials=["red"]),
                                 mesh_obj("b", b, materials=["blue", "red"], location=(3, 0, 0))], mats)
    sc = Scene.load(path)
    sc.objects["b"].data.face_materials = np.array([0] * 6 + [1] * 6)
    sc.save(path)
    msg = go(path, "join a b --name pile")
    assert "pile" in msg and "2 materials" in msg
    sc = Scene.load(path)
    assert list(sc.objects) == ["pile"]
    o = sc.objects["pile"]
    m = o.data
    assert o.materials == ["red", "blue"]
    assert m.n_faces == 24 and m.n_verts == 16
    assert m.colors.shape == (16, 4) and np.allclose(m.colors[8:], 1)     # b had none: white
    assert m.uvs.shape == (16, 2)
    assert list(m.face_materials[:12]) == [0] * 12
    assert list(m.face_materials[12:]) == [1] * 6 + [0] * 6                # b's slots remapped
    lo, hi = sc.bounds("pile")
    assert np.allclose(lo, [-0.5, -0.5, -0.5]) and np.allclose(hi, [3.5, 0.5, 0.5])


def test_join_all_skips_hidden_and_reads_and(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("a", box()), mesh_obj("b", box(center=(2, 0, 0))),
                                 mesh_obj("c", box(center=(4, 0, 0)), visible=False)])
    go(path, "join all")
    sc = Scene.load(path)
    assert set(sc.objects) == {"a", "c"} and sc.objects["a"].data.n_faces == 24
    go(path, "join a and c --name both")
    assert list(Scene.load(path).objects) == ["both"]


def test_join_needs_same_kind(tmp_path):
    pts = Points(positions=np.zeros((3, 3)))
    path = make_scene(tmp_path, [mesh_obj("a", box()), Obj(name="p", kind="points", data=pts)])
    assert "one kind" in fail(path, "join a p")


def test_separate_loose_parts(tmp_path):
    a = box(center=(0, 0, 0))
    b = box(center=(5, 0, 0))
    joined = mu.concat_meshes([a, b])
    path = make_scene(tmp_path, [mesh_obj("pair", joined)])
    msg = go(path, "separate pair")
    assert "2 objects" in msg
    sc = Scene.load(path)
    assert set(sc.objects) == {"pair", "pair_2"}
    assert sc.objects["pair"].data.n_faces == 12 and sc.objects["pair_2"].data.n_faces == 12


def test_separate_merges_tiny_bits_and_caps_count(tmp_path):
    big = uv_sphere(32, 64)                                   # 3,968 tris
    bits = [box(0.01, 0.01, 0.01, center=(1.2 + 0.05 * i, 0, 0)) for i in range(3)]   # 12 tris each (< 0.1%)
    many = [box(0.3, 0.3, 0.3, center=(10 + i, 0, 0)) for i in range(205)]
    path = make_scene(tmp_path, [mesh_obj("thing", mu.concat_meshes([big] + bits + many))])
    msg = go(path, "separate thing")
    sc = Scene.load(path)
    assert len(sc.objects) == 200
    assert "merged into the nearest" in msg
    total = sum(o.data.n_faces for o in sc.objects.values())
    assert total == big.n_faces + 12 * 3 + 12 * 205


def test_separate_split_uv_seams_stay_one_piece(tmp_path):
    m = box()
    p = m.positions[m.faces].reshape(-1, 3)                  # every face has its own vertices
    soup = Mesh(positions=p, faces=np.arange(36).reshape(-1, 3))
    path = make_scene(tmp_path, [mesh_obj("cube", soup)])
    assert "one piece" in go(path, "separate cube")


# ---------------------------------------------------------------- array

def test_array_row_circle_and_join(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("post", box(0.2, 0.2, 2, center=(0, 0, 1)))])
    go(path, "array post 4 --offset 1,0,0")
    sc = Scene.load(path)
    assert [o for o in sc.objects] == ["post", "post_2", "post_3", "post_4"]
    lo, hi = sc.bounds("post_4")
    assert np.allclose((lo + hi) / 2, [3, 0, 1])
    go(path, "delete post_2; delete post_3; delete post_4")
    go(path, "array post 8 --circle 3 --join")
    sc = Scene.load(path)
    assert list(sc.objects) == ["post"] and sc.objects["post"].data.n_faces == 8 * 12
    c = sc.world_positions("post").astype(np.float64)
    r = np.linalg.norm(c[:, :2], axis=1)
    assert np.all(np.abs(r - 3) < 0.2)
    assert "clamped" in go(path, "array post 5000 --offset 50,0,0")
    assert len(Scene.load(path).objects) == 1000


# ---------------------------------------------------------------- parents, points, splats

def test_children_follow_parent_and_survive_parent_delete(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("base", box()), mesh_obj("top", box(center=(0, 0, 2)), parent="base")])
    go(path, "move base 1,0,0")
    lo, hi = wb(path, "top")
    assert np.allclose((lo + hi) / 2, [1, 0, 2])
    go(path, "rotate all z 90")                   # child is not turned twice
    lo, hi = wb(path, "top")
    assert np.allclose((lo + hi) / 2, [1, 0, 2], atol=1e-6)
    go(path, "delete base")
    lo, hi = wb(path, "top")
    assert np.allclose((lo + hi) / 2, [1, 0, 2], atol=1e-6)
    assert Scene.load(path).objects["top"].parent is None


def test_points_and_splats_apply_keep_world_shape(tmp_path):
    rng = np.random.default_rng(0)
    pts = Points(positions=rng.random((50, 3)), colors=np.ones((50, 4)))
    n = 40
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    spl = Splats(positions=rng.random((n, 3)), scales=rng.uniform(0.01, 0.1, (n, 3)), rotations=q,
                 colors=rng.random((n, 3)), opacities=np.ones(n))
    path = make_scene(tmp_path, [Obj(name="cloud", kind="points", data=pts), Obj(name="gs", kind="splats", data=spl)])
    go(path, "rotate all x 30; scale gs 2,1,0.5; move all 1,1,1")
    sc = Scene.load(path)
    w = sc.world_matrix("gs")
    a = w[:3, :3]
    g0 = sc.objects["gs"].data                     # (the shear of 'scale 2,1,0.5' is already baked in)
    r = quat_to_matrix3(g0.rotations.astype(np.float64))
    cov_before = np.einsum("ij,njk,nk,nlk,ml->nim", a, r, g0.scales.astype(np.float64) ** 2, r, a)
    pos_before = sc.world_positions("gs")
    cloud_before = sc.world_positions("cloud")
    go(path, "apply all")
    sc = Scene.load(path)
    g = sc.objects["gs"].data
    r2 = quat_to_matrix3(g.rotations.astype(np.float64))
    cov_after = np.einsum("njk,nk,nlk->njl", r2, g.scales.astype(np.float64) ** 2, r2)
    assert np.allclose(cov_after, cov_before, atol=1e-6)
    # end to end: world covariance = L S L^T with L = diag(2,1,0.5) @ Rx(30) applied to the original splats
    t = math.radians(30)
    rx = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
    lin = np.diag([2, 1, 0.5]) @ rx
    r0 = quat_to_matrix3(spl.rotations.astype(np.float64))
    cov0 = np.einsum("ij,njk,nk,nlk,ml->nim", lin, r0, spl.scales.astype(np.float64) ** 2, r0, lin)
    assert np.allclose(cov_after, cov0, atol=1e-6)
    assert np.allclose(sc.world_positions("gs"), pos_before, atol=1e-5)
    assert np.allclose(sc.world_positions("cloud"), cloud_before, atol=1e-5)


def test_messages_are_short_and_numeric(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(2, 1, 0.5))])
    for line in ["move rock 0,0,1", "rotate rock z 90", "scale rock 2", "fit rock 2", "center rock",
                 "ground rock", "upaxis rock y", "face rock x", "apply rock"]:
        msg = go(path, line)
        assert len(msg.splitlines()) <= 3 and len(msg) < 200, msg
        assert any(ch.isdigit() for ch in msg)


def test_unknown_object_lists_choices(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box()), mesh_obj("tree", box())])
    msg = fail(path, "move rokc 0,0,1")
    assert "rock" in msg


# ================================================================ review: regression tests
# (each one failed before the fix it guards)

def soup(m):
    """Every face with its own 3 vertices (flat shading / UV seams everywhere, like 'add cube')."""
    p = m.positions[m.faces].reshape(-1, 3)
    return Mesh(positions=p, faces=np.arange(len(p)).reshape(-1, 3))


def test_euler_stays_exact_next_to_gimbal_lock(tmp_path):
    from chimera3d.scene import euler_to_matrix3
    from chimera3d.ops.transform import euler_xyz
    for x, y, z in [(0, 89.95, 30), (77, 89.999, 120), (30, -89.95, 120), (10, 90, 0), (5, 45, -170)]:
        r = euler_to_matrix3((x, y, z))
        assert np.abs(euler_to_matrix3(euler_xyz(r)) - r).max() < 1e-9
    path = make_scene(tmp_path, [mesh_obj("rock", box(2, 1, 0.5))])
    msg = go(path, "rotate rock y 89.95")
    assert "89.95 deg" in msg                         # not rounded to '90'
    go(path, "rotate rock z 30")
    r = Scene.load(path).world_matrix("rock")[:3, :3]
    assert np.abs(r - euler_to_matrix3((0, 0, 30)) @ euler_to_matrix3((0, 89.95, 0))).max() < 1e-7


def test_repeated_tiny_scales_never_flatten_the_mesh(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 2, 3))])
    go(path, "scale rock 0; scale rock 0; scale rock 0; scale rock 0; scale rock 0")
    assert all(s > 0 for s in Scene.load(path).objects["rock"].scale)
    go(path, "scale rock 1000; scale rock 1000; scale rock 1000; scale rock 1000; scale rock 1000")
    sc = Scene.load(path)
    assert np.allclose(sc.objects["rock"].data.positions, box(1, 2, 3).positions)   # geometry untouched
    lo, hi = sc.bounds("rock")
    assert np.allclose(hi - lo, [1, 2, 3], rtol=1e-6)


def test_zero_scale_object_is_not_baked_flat(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 2, 3), scale=(1, 1, 0))])
    go(path, "rotate rock z 30; move rock 1,0,0")
    o = Scene.load(path).objects["rock"]
    assert np.allclose(o.data.positions, box(1, 2, 3).positions)
    assert abs(o.scale[2]) < 1e-12 and np.allclose(o.rotation, [0, 0, 30])


def test_z_mirror_reads_as_scale_and_stays_on_the_floor(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 1, 2, center=(0, 0, 1)))])
    msg = go(path, "scale rock 1,1,-1")
    o = Scene.load(path).objects["rock"]
    assert o.rotation == (0, 0, 0) and np.allclose(o.scale, [1, 1, -1])
    lo, hi = wb(path, "rock")
    assert abs(lo[2]) < 1e-9 and np.isclose(hi[2], 2) and "kept on the ground" in msg
    go(path, "apply rock")
    m = Scene.load(path).objects["rock"].data
    assert mu.signed_volume(m.positions, m.faces) > 0


@pytest.mark.parametrize("form,center", [("to 0,0,0", [0, 0, 0]), ("to origin", [0, 0, 0]), ("at 1 2 3", [1, 2, 3]),
                                         ("(0, 0, 1)", [3, 0, 1]), ("by 0,0,1", [3, 0, 1]), ("[1,0,0]", [4, 0, 0])])
def test_move_near_misses_are_read(tmp_path, form, center):
    path = make_scene(tmp_path, [mesh_obj("rock", box(center=(3, 0, 0)))])
    go(path, f"move rock {form}")
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, center)


def test_move_typo_in_the_only_objects_name(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box())])
    go(path, "move rokc 0,0,1")
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, [0, 0, 1])
    two = make_scene(tmp_path / "b", [mesh_obj("rock", box()), mesh_obj("tree", box())])
    assert "did you mean rock" in fail(two, "move rokc 0,0,1")         # two objects: the parser's own hint


def test_move_to_reports_an_exact_center(tmp_path):
    m = box(0.3, 0.7, 0.1, center=(1.95, 2.1, 1.3))                  # float32 values that are not exact
    path = make_scene(tmp_path, [mesh_obj("rock", m, location=(0.1, 0.2, 0.3))])
    assert "center 0,0,0 " in go(path, "move rock --to 0 0 0") + " "
    assert "center 0,0,0 " in go(path, "move rock 0,0,0") + " "


@pytest.mark.parametrize("form,image_of_x", [("45 z", [0.7071, 0.7071, 0]), ("90 around z", [0, 1, 0]),
                                             ("z by 90", [0, 1, 0]), ("left 90", [0, 1, 0]),
                                             ("right 90", [0, -1, 0]), ("90 degrees about the z axis", [0, 1, 0]),
                                             ("y 90 z 90", [0, 0, -1]), ("x 90 z 90", [0, 1, 0]),
                                             ("yaw 90", [0, 1, 0]), ("roll 90", [0, 0, -1])])
def test_rotate_more_forms(tmp_path, form, image_of_x):
    m = Mesh(positions=[[1, 0, 0], [-1, 0.1, 0], [-1, -0.1, 0]], faces=[[0, 1, 2]])
    path = make_scene(tmp_path, [mesh_obj("tri", m)])
    go(path, f"rotate tri {form}")
    r = Scene.load(path).world_matrix("tri")[:3, :3]
    assert np.allclose(r @ [1, 0, 0], image_of_x, atol=1e-4)


def test_rotate_sequence_order_is_as_written(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box())])
    go(path, "rotate rock x 90 z 90")
    r = Scene.load(path).world_matrix("rock")[:3, :3]
    from chimera3d.scene import euler_to_matrix3
    assert np.allclose(r, euler_to_matrix3((0, 0, 90)) @ euler_to_matrix3((90, 0, 0)), atol=1e-9)


@pytest.mark.parametrize("form,dims", [("2x", [2, 4, 6]), ("x2", [2, 4, 6]), ("double", [2, 4, 6]),
                                       ("half", [0.5, 1, 1.5]), ("200%", [2, 4, 6]), ("z 2", [1, 2, 6]),
                                       ("x=3", [3, 2, 3]), ("1 1 2", [1, 2, 6]), ("by 2", [2, 4, 6])])
def test_scale_forms(tmp_path, form, dims):
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 2, 3))])
    go(path, f"scale rock {form}")
    lo, hi = wb(path, "rock")
    assert np.allclose(hi - lo, dims)


def test_scale_bad_factor_says_what_to_type(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box())])
    msg = fail(path, "scale rock 2m")
    assert "scale rock 2" in msg and "fit rock 2" in msg


def test_duplicate_numbers_are_an_offset_not_a_name(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box())])
    go(path, "duplicate rock 2,0,0")
    sc = Scene.load(path)
    assert set(sc.objects) == {"rock", "rock2"}
    lo, hi = sc.bounds("rock2")
    assert np.allclose((lo + hi) / 2, [2, 0, 0])
    go(path, "duplicate rock up 1")
    lo, hi = Scene.load(path).bounds("rock3")
    assert np.allclose((lo + hi) / 2, [0, 0, 1])
    go(path, "duplicate rock 0 3 0")
    lo, hi = Scene.load(path).bounds("rock4")
    assert np.allclose((lo + hi) / 2, [0, 3, 0])
    assert "array rock 3" in fail(path, "duplicate rock 3")
    assert "needs a letter" in fail(path, "rename rock 5")
    assert set(Scene.load(path).objects) == {"rock", "rock2", "rock3", "rock4"}


def test_delete_several_and_never_without_a_name(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("a", box()), mesh_obj("b", box()), mesh_obj("c", box())])
    go(path, "delete a, b")
    assert list(Scene.load(path).objects) == ["c"]
    assert "missing" in fail(path, "delete")                          # the only object is not deleted by default
    assert "no object named" in fail(path, "delete c zz")
    assert list(Scene.load(path).objects) == ["c"]                     # nothing removed when one name is wrong


def test_show_all_names_what_stays_hidden(tmp_path):
    from chimera3d.scene import Light
    path = make_scene(tmp_path, [mesh_obj("a", box(), visible=False), mesh_obj("b", box(), visible=False),
                                 Obj(name="sun", kind="light", data=Light(kind="sun"), visible=False)])
    msg = go(path, "show all")
    assert "still hidden: sun" in msg and "show sun" in msg


def test_array_offset_can_be_positional(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("post", box(0.2, 0.2, 2, center=(0, 0, 1)))])
    go(path, "array post 3 2,0,0")
    lo, hi = wb(path, "post_3")
    assert np.allclose((lo + hi) / 2, [4, 0, 1])


def test_points_apply_and_join_keep_their_look(tmp_path):
    rng = np.random.default_rng(0)
    a = Points(positions=rng.random((20, 3)), point_size=0.01)
    b = Points(positions=rng.random((10, 3)), radii=np.full(10, 0.02), point_size=0.02)
    path = make_scene(tmp_path, [Obj(name="a", kind="points", data=a, scale=(2, 2, 2)),
                                 Obj(name="b", kind="points", data=b, scale=(3, 3, 3), location=(5, 0, 0))])
    go(path, "apply a")
    pa = Scene.load(path).objects["a"].data
    assert np.isclose(pa.point_size, 0.02)                             # renders the same size as before
    go(path, "join a b")
    p = Scene.load(path).objects["a"].data
    assert p.radii is not None and np.allclose(p.radii[:20], 0.02) and np.allclose(p.radii[20:], 0.06)


@pytest.mark.parametrize("rot,scl", [((20, -30, 75), (2, 2, 2)), ((0, 0, 0), (-1, 1, 1)), ((0, 30, 0), (-1, -1, 1))])
def test_splat_apply_keeps_view_dependent_colour(tmp_path, rot, scl):
    from chimera3d.ops.transform import _sh_basis, rotate_sh
    rng = np.random.default_rng(1)
    n = 12
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    sh = rng.normal(size=(n, 15, 3)).astype(np.float32)
    spl = Splats(positions=rng.random((n, 3)), scales=np.full((n, 3), 0.05), rotations=q, colors=rng.random((n, 3)),
                 opacities=np.ones(n), sh_rest=sh)
    path = make_scene(tmp_path, [Obj(name="gs", kind="splats", data=spl, rotation=rot, scale=scl)])
    a = Scene.load(path).world_matrix("gs")[:3, :3]
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d_obj = d @ np.linalg.inv(a).T                                     # the splat renderer's view direction
    d_obj /= np.linalg.norm(d_obj, axis=1, keepdims=True)
    before = np.einsum("nk,nkc->nc", _sh_basis(d_obj), sh.astype(np.float64))
    go(path, "apply gs")
    g = Scene.load(path).objects["gs"].data
    after = np.einsum("nk,nkc->nc", _sh_basis(d), g.sh_rest.astype(np.float64))
    assert np.allclose(before, after, atol=1e-4)
    from chimera3d.io.convert import rotate_sh as io_rotate_sh        # agrees with the io module's version
    from chimera3d.scene import euler_to_matrix3
    r = euler_to_matrix3((10, 20, 30))
    assert np.allclose(rotate_sh(sh, r), io_rotate_sh(sh, r), atol=1e-5)


@pytest.mark.parametrize("parts,expect", [
    (lambda: [soup(box()), soup(box(center=(0, 0, 1)))], 2),                      # stacked 'add cube' boxes
    (lambda: [box(), box(center=(0, 0, 1))], 2),                                  # shared-vertex boxes, stacked
    (lambda: [soup(box(center=(i, 0, 0))) for i in range(3)], 3),                 # a joined array of touching posts
    (lambda: [soup(box()), soup(box(center=(1, 1, 0)))], 2),                      # touching along an edge
    (lambda: [box(), box(center=(1, 1, 1))], 2),                                  # touching at a corner
    (lambda: [soup(box(center=(i, j, k))) for i in (0, 1) for j in (0, 1) for k in (0, 1)], 8),
    (lambda: [soup(uv_sphere(8, 16))], 1),                                        # seams everywhere: one piece
    (lambda: [box(), box()], 1),                                                  # coincident copies: unclear, kept together
])
def test_separate_touching_parts(tmp_path, parts, expect):
    path = make_scene(tmp_path, [mesh_obj("thing", mu.concat_meshes(parts()))])
    go(path, "separate thing")
    assert len(Scene.load(path).objects) == expect


def test_apply_all_message_counts_each_kind(tmp_path):
    pts = Points(positions=np.zeros((5, 3)))
    path = make_scene(tmp_path, [mesh_obj("rock", box(), location=(1, 0, 0)),
                                 Obj(name="p", kind="points", data=pts, location=(0, 1, 0))])
    msg = go(path, "apply all")
    assert "8 verts" in msg and "5 points" in msg


# ---------------------------------------------------------------- phase 3: decided items and review findings

def sunk_rock(sink=0.018, h=0.99):
    """A lumpy imported rock: it rests on the floor but its bottom is `sink` metres under it."""
    m = uv_sphere(16, 32)
    m.positions = m.positions * [0.78, 0.62, h / 2] + [0, 0, h / 2 - sink]
    return m


def test_numbers_typed_as_text_take_a_decimal_comma_and_units(tmp_path):
    """K16: every number typed as text goes through registry.number: 'scale cube 0,5', 'rotate cube z 22,5'."""
    path = make_scene(tmp_path, [mesh_obj("cube", box(2, 2, 2, center=(0, 0, 1)))])
    assert "x0.5" in go(path, "scale cube 0,5")
    lo, hi = wb(path, "cube")
    assert np.allclose(hi - lo, [1, 1, 1])
    assert "22.5 deg" in go(path, "rotate cube z 22,5")
    assert np.allclose(Scene.load(path).objects["cube"].rotation, [0, 0, 22.5])
    lo0, hi0 = wb(path, "cube")
    go(path, "move cube up 0,5")
    go(path, "move cube 0,5 0 1")
    go(path, "move cube left 20 cm")
    lo, hi = wb(path, "cube")
    assert np.allclose((lo + hi) / 2 - (lo0 + hi0) / 2, [0.3, 0, 1.5])
    assert "x0.5" in go(path, "scale cube 50 %")
    assert "x2" in go(path, "scale cube x2")
    msg = fail(path, "scale cube 2m")                    # a length is a size, not a factor
    assert "fit cube 2" in msg
    go(path, "rotate cube 0,0,90")                       # three numbers stay x,y,z degrees
    assert np.allclose(Scene.load(path).objects["cube"].rotation, [0, 0, 112.5])


@pytest.mark.parametrize("word,axis", [("tall", 2), ("high", 2), ("wide", 0), ("deep", 1), ("thick", 1)])
def test_fit_axis_synonyms(tmp_path, word, axis):
    """K17: 'fit rock 2 tall' is the height, 'wide' the width, 'deep'/'thick' the depth, 'long' the longest."""
    path = make_scene(tmp_path, [mesh_obj("rock", box(4, 2, 1, center=(0, 0, 0.5)))])
    msg = go(path, f"fit rock 2 {word}")
    lo, hi = wb(path, "rock")
    assert abs((hi - lo)[axis] - 2) < 1e-9 and "read" not in msg
    go(path, "fit rock 8 long")
    lo, hi = wb(path, "rock")
    assert abs((hi - lo).max() - 8) < 1e-9


def test_center_keeps_an_object_on_the_floor_unless_told(tmp_path):
    """K19: 'center rock' keeps a grounded object on the floor (x and y only) and says so; 'center rock xyz'
    still centres it fully; an object off the floor centres in x, y and z as before."""
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 1, 1, center=(3, 4, 0.5)))])
    msg = go(path, "center rock")
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, [0, 0, 0.5]) and abs(lo[2]) < 1e-9
    assert "kept on the floor" in msg and "center rock xyz" in msg
    go(path, "center rock xyz")
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, [0, 0, 0])
    path = make_scene(tmp_path, [mesh_obj("ball", box(1, 1, 1, center=(3, 4, 2)))])
    msg = go(path, "center ball")
    lo, hi = wb(path, "ball")
    assert np.allclose((lo + hi) / 2, [0, 0, 0]) and "kept on the floor" not in msg
    path = make_scene(tmp_path, [mesh_obj("rock", sunk_rock())])
    msg = go(path, "center rock auto")                   # ('auto' is the same as leaving it out)
    assert "kept on the floor" in msg and wb(path, "rock")[0][2] < 0


def test_grounded_means_within_one_percent_of_the_height(tmp_path):
    """K20: a model whose bottom is 0.8 cm under (or 3 mm over) the floor still stands on it: fit and scale
    keep it there and a turn puts it back exactly on z=0."""
    from chimera3d.ops.transform import is_grounded
    assert is_grounded((np.array([0, 0, -0.008]), np.array([1, 1, 1])))
    assert is_grounded((np.array([0, 0, 0.003]), np.array([1, 1, 1.02])))
    assert is_grounded((np.array([0, 0, 0.0029]), np.array([1, 1, 0.01])))      # 3 mm at least
    assert not is_grounded((np.array([0, 0, -0.018]), np.array([1, 1, 0.97])))
    path = make_scene(tmp_path, [mesh_obj("statue", box(0.9, 0.9, 1.8, center=(0, 0, 0.9 - 0.008)))])
    msg = go(path, "fit statue 1 height")
    lo, hi = wb(path, "statue")
    assert abs(lo[2]) < 0.008 and "kept on the ground" in msg
    go(path, "rotate statue z 45")
    assert abs(wb(path, "statue")[0][2]) < 1e-9


@pytest.mark.parametrize("line", ["fit rock 50cm width", "fit rock 2 height", "scale rock 0.5", "scale rock 2"])
def test_resizing_a_slightly_sunk_rock_keeps_it_on_the_floor(tmp_path, line):
    """review: fit/scale left a rock sunk 1.8% of its height floating (fit 50cm width: bottom 0.32) or buried
    (fit 2 height: bottom -0.53) and the line said nothing. It scales about the floor now and says where its
    bottom is."""
    path = make_scene(tmp_path, [mesh_obj("rock", sunk_rock())])
    msg = go(path, line)
    lo, hi = wb(path, "rock")
    h = hi[2] - lo[2]
    assert -0.02 * h < lo[2] <= 0 and "kept on the ground" in msg, msg
    assert np.isclose(lo[2] / h, -0.018 / 0.99, atol=1e-6)                 # the same share stays sunk
    assert "bottom z=" in msg


def test_resizing_says_when_the_bottom_goes_under_the_floor(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("ball", box(1, 1, 1, center=(0, 0, 0.7)))])     # 20 cm over the floor
    msg = go(path, "scale ball 2")
    assert wb(path, "ball")[0][2] < 0 and "under the floor" in msg and "ground ball" in msg
    path = make_scene(tmp_path, [mesh_obj("ball", box(1, 1, 1, center=(0, 0, 3)))])
    assert "floor" not in go(path, "scale ball 2")                            # far over it: nothing to say


@pytest.mark.parametrize("line,tip", [("scale rock -30%", "scale rock 0.7"), ("scale rock -0.5", "scale rock 0.5"),
                                      ("scale rock -2", "scale rock 2")])
def test_negative_scale_factor_is_refused_with_what_to_type(tmp_path, line, tip):
    """review: 'scale rock -30%' mirrored the rock through its centre (x-0.3) instead of making it smaller."""
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 1, 1, center=(0, 0, 0.5)))])
    msg = fail(path, line)
    assert tip in msg and "scale rock -1,1,1" in msg
    o = Scene.load(path).objects["rock"]
    assert o.scale == (1.0, 1.0, 1.0)
    go(path, "scale rock -1,1,1")                        # a mirror typed per axis still works
    assert Scene.load(path).objects["rock"].scale == (-1.0, 1.0, 1.0)
    assert "above 0" in fail(path, "fit rock -2")


def text_like(name="logo"):
    """Letters standing in the XZ plane, facing -Y, wider than deep (like 'text DROP')."""
    return mesh_obj(name, box(3.6, 0.2, 1.0, center=(0, 0, 0.5)))


@pytest.mark.parametrize("words", ["", " camera", " front", " auto"])
def test_face_with_no_axis_turns_its_own_front_back_to_the_camera(tmp_path, words):
    """review: 'face logo camera' / 'face logo front' / 'face logo' were errors; a model turned the logo
    flat or rotated it 11 times."""
    path = make_scene(tmp_path, [text_like()])
    go(path, "rotate logo z 90")
    msg = go(path, "face logo" + words)
    o = Scene.load(path).objects["logo"]
    assert np.allclose(o.rotation, [0, 0, 0], atol=1e-6) and "-90 about z" in msg
    assert "already faces -y" in go(path, "face logo" + words)


def test_face_follows_the_model_through_upaxis_apply_and_join(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("statue", box(0.9, 1.8, 0.9, center=(0, -0.9, 0.45)))])
    msg = go(path, "upaxis statue y")                    # lying down, made Y-up: stood up, facing -Y now
    assert "upside down now? upaxis statue -z" in msg
    assert "already faces -y" in go(path, "face statue")
    go(path, "rotate statue z 90")
    go(path, "apply statue")                             # the turn baked into the geometry: the front follows
    assert "-90 about z" in go(path, "face statue")
    go(path, "rotate statue z 180")
    sc = Scene.load(path)
    sc.add(text_like("logo"))
    sc.save(path)
    go(path, "join statue logo --name both")             # the joined model faces as the first one did
    assert "180 about z" in go(path, "face both")
    assert "already faces -y" in go(path, "face both")


def test_face_lying_flat_stands_up_and_upaxis_z_names_the_fixes(tmp_path):
    path = make_scene(tmp_path, [text_like()])
    go(path, "rotate logo x -90")                         # lying on its back: its front points up
    msg = go(path, "face logo")
    o = Scene.load(path).objects["logo"]
    assert np.allclose(o.rotation, [0, 0, 0], atol=1e-6) and "about x" in msg
    assert abs(wb(path, "logo")[0][2]) < 1e-9             # kept on the ground
    msg = go(path, "upaxis logo z")
    assert "upaxis logo -z" in msg and "upaxis logo y" in msg


def _registry_reads_one_number_as_x():
    """K18 needs the registry to read Arg(single='x') (one number v -> v,0,0); array's offset asks for it."""
    from chimera3d import registry as R
    from chimera3d.cli import load_commands
    load_commands()
    sc = Scene()
    sc.add(mesh_obj("post", box()))
    try:
        kw = R.parse(R.COMMANDS["array"], ["post", "5", "2"], sc)
    except Exception:  # noqa: BLE001
        return False
    return tuple(kw["offset"]) == (2.0, 0.0, 0.0)


def test_array_one_offset_number_is_the_x_step(tmp_path):
    """K18: 'array post 5 2' steps 2,0,0 (with a note), not 2,2,2 up and away; 2,2,2 typed stays diagonal."""
    path = make_scene(tmp_path, [mesh_obj("post", box(0.2, 0.2, 1, center=(0, 0, 0.5)))])
    msg = go(path, "array post 5 2")
    sc = Scene.load(path)
    assert "step 2,0,0" in msg and "read '2' as 2,0,0: a step along x" in msg
    assert np.allclose(sc.objects["post_5"].location, [8, 0, 0])
    assert _registry_reads_one_number_as_x()
    path = make_scene(tmp_path, [mesh_obj("post", box(0.2, 0.2, 1, center=(0, 0, 0.5)))])
    assert "step 2,2,2" in go(path, "array post 3 2,2,2")


# ---------------------------------------------------------------- the sweep

def _cone(name="statue", h=2.0, r=0.4, n=24, apex_up=True):
    """A cone whose wide base is at the bottom (apex_up) or the top: a statue on its feet or on its head."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([r * np.cos(a), r * np.sin(a), np.zeros(n)], 1)
    apex = np.array([[0.0, 0.0, h]])
    base_c = np.array([[0.0, 0.0, 0.0]])
    p = np.concatenate([ring, apex, base_c])
    f = [[i, (i + 1) % n, n] for i in range(n)] + [[(i + 1) % n, i, n + 1] for i in range(n)]
    if not apex_up:
        p = p * [1, 1, -1] + [0, 0, h]
        f = [[a_, c_, b_] for a_, b_, c_ in f]
    return mesh_obj(name, Mesh(positions=p, faces=np.array(f)))


def test_upaxis_says_upside_down_only_when_it_looks_so(tmp_path):
    """The '-z' tail came after every upaxis (also the right one), so a model that cannot see the result could not
    use it: now a clearly wider base gives no question, a clearly wider top says it looks upside down, and a shape
    that is alike at both ends keeps the question."""
    from chimera3d.ops.transform import stands_upright
    path = make_scene(tmp_path, [_cone()])
    go(path, "rotate statue x -90")                     # lying, head toward +y (a Y-up file read as Z-up)
    msg = go(path, "upaxis statue y")
    assert "upside down" not in msg and Scene.load(path).objects["statue"] is not None
    msg = go(path, "upaxis statue -z")                  # now on its head
    assert "it looks upside down (wider at the top than at the bottom): upaxis statue -z" in msg
    sc = Scene.load(path)
    assert stands_upright(sc, [sc.objects["statue"]]) is False
    path = make_scene(tmp_path, [mesh_obj("box", box(1, 1, 2, center=(0, 0, 1)))])
    go(path, "rotate box x 90")
    assert "upside down now? upaxis box -z" in go(path, "upaxis box y")       # a box: alike at both ends


def test_mesh_edits_on_points_name_the_mesh_and_denoise(tmp_path):
    pts = Obj(name="photo_points", kind="points", data=Points(positions=np.random.default_rng(0).random((50, 3))))
    path = make_scene(tmp_path, [mesh_obj("photo", box()), pts])
    for cmd in ("clean", "noise", "smooth", "normals"):
        ok, res = run(f"{cmd} photo_points", scene=path)
        assert not ok and res[-1]["message"].startswith(
            f"error: 'photo_points' is a point cloud; {cmd} works on meshes: photo. for stray points: denoise "
            f"photo_points"), res[-1]["message"]


def test_move_onto_stands_it_centred_on_top(c3d):
    ok, res = c3d("add sphere bottom 1; add sphere middle 0.7 --at 3,2,0; move middle --onto bottom")
    msg = res[-1]["message"]
    assert ok and "on top of bottom, centred (bottom z=1.00, top z=1.70, center 0,0,1.35)" in msg, msg
    ok, res = c3d("add sphere head 0.5; move head onto middle")      # said in words
    assert ok and "on top of middle" in res[-1]["message"]
    sc = c3d.load()
    lo, hi = sc.bounds(sc.objects["head"])
    assert np.allclose([lo[2], (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2], [1.7, 0, 0], atol=1e-6)
    ok, res = c3d("move head --onto middle --to 0,0,5")
    assert not ok and "give --onto alone" in res[-1]["message"]
    ok, res = c3d("move head --onto head")
    assert not ok and "can not stand on itself" in res[-1]["message"]


def test_move_says_its_height_and_when_it_sank_into_the_floor(c3d):
    ok, res = c3d("add cube leg 0.05,0.05,0.7; move leg --to 0.5,0.3,0")
    msg = res[-1]["message"]
    assert ok and "bottom z=-0.35 top z=0.35" in msg and "now 0.35m under the floor: 'ground leg'" in msg, msg
    ok, res = c3d("ground leg; move leg 0,0,0.5")
    assert ok and "bottom z=0.50 top z=1.20" in res[-1]["message"] and "under the floor" not in res[-1]["message"]

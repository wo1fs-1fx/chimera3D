"""Tests for chimera3d/ops/points.py: helpers (kNN, voxels, stratified picks, tiny triangles,
splat merging) and the commands downsample, denoise, crop, sample, pointsize, points-to-mesh,
splat-tune, to-points."""
import io
import math
import time

import numpy as np
import pytest

from chimera3d.ops import points as PT
from chimera3d.scene import Material, Mesh, Obj, Points, Scene, Splats, quat_to_matrix3, srgb_to_linear


# ----------------------------------------------------------------------------- data

def shell(n=40000, seed=0, noise=0.003):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    p = d * (1 + rng.normal(scale=noise, size=(n, 1)))
    p[:, 1] *= 1.5
    return p


def depth_cloud(w=240, h=180):
    """Perspective scan of a wall: rows farther away are much sparser (legit, not noise)."""
    u, v = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-0.75, 0.75, h))
    z = 2 + 3 * (v + 0.75) + 0.1 * np.sin(6 * u)
    return np.stack([u * z, z, v * z], -1).reshape(-1, 3)


def random_splats(n, seed=0, scale=0.01):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return Splats(rng.random((n, 3)), np.full((n, 3), scale) * rng.uniform(0.5, 1.5, (n, 3)), q,
                  rng.random((n, 3)), rng.uniform(0.0, 1.0, n))


def icosphere(sub=3):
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
    return V.astype(np.float32), F.astype(np.int32)


def save_scene(path, objs, materials=(), images=None):
    sc = Scene()
    for m in materials:
        sc.materials[m.name] = m
    if images:
        sc.images.update(images)
    for o in objs:
        sc.add(o)
    sc.save(path)
    return sc


def brute_knn(P, Q, k):
    D = np.linalg.norm(Q[:, None, :] - P[None, :, :], axis=2)
    D.sort(1)
    return D[:, 1:k + 1].mean(1), D[:, k]


# ----------------------------------------------------------------------------- helpers

def test_read_amount_units():
    assert PT.read_amount("50k") == (50000.0, "count")
    assert PT.read_amount("1.5M") == (1500000.0, "count")
    assert PT.read_amount("2m") == (2.0, "m")
    assert PT.read_amount("2cm") == (0.02, "m")
    assert PT.read_amount("5mm") == (0.005, "m")
    assert PT.read_amount("30%") == (0.3, "%")
    assert PT.read_amount("20,000") == (20000.0, "")
    assert PT.read_amount(0.25) == (0.25, "")
    with pytest.raises(PT.C3DError, match="not a number"):
        PT.read_amount("lots")
    with pytest.raises(PT.C3DError, match="unknown unit"):
        PT.read_amount("3 parsecs")


def test_knn_grid_is_exact():
    rng = np.random.default_rng(1)
    P = np.concatenate([shell(20000), rng.uniform(-3, 3, (60, 3)), np.zeros((4, 3))])   # incl. duplicates
    md, kd, pq, pn = PT.knn_grid(P, k=8)
    q = rng.choice(20000, 400, replace=False)
    ex_m, ex_k = brute_knn(P, P[q], 8)
    assert np.allclose(md[q], ex_m, rtol=1e-5, atol=1e-7)          # exact on the surface
    assert np.allclose(kd[q], ex_k, rtol=1e-5, atol=1e-7)
    iso = np.arange(20000, 20064)                                  # scattered + duplicates far inside
    ex_m, ex_k = brute_knn(P, P[iso], 8)
    assert (md[iso] <= ex_m * (1 + 1e-6)).all() and (kd[iso] <= ex_k * (1 + 1e-6)).all()   # lower bounds
    assert (md[iso] > 5 * np.median(md[:20000])).mean() > 0.9     # ... that still stand out
    # neighbour pairs are within each point's k-th distance and never self
    assert (pq != pn).all()
    d = np.linalg.norm(P[pq] - P[pn], axis=1)
    assert (d <= kd[pq] * (1 + 1e-5) + 1e-9).all()
    assert np.bincount(pq, minlength=len(P))[:20000].min() >= 8


def test_knn_small_and_degenerate():
    assert PT.knn_grid(np.zeros((1, 3)), 8)[0].tolist() == [0.0]
    md, kd, _, _ = PT.knn_grid(np.array([[0, 0, 0], [1, 0, 0], [3, 0, 0.0]]), 8)
    assert np.allclose(md, [2.0, 1.5, 2.5]) and np.allclose(kd, [3, 2, 3])
    md, _, _, _ = PT.knn_grid(np.zeros((50, 3)), 8)
    assert np.allclose(md, 0)
    est = PT.knn_mean_dist(shell(5000), k=6)
    ex, _ = brute_knn(shell(5000), shell(5000)[:300], 6)
    assert (est[:300] >= ex * (1 - 1e-6)).all()       # the Morton estimate never undershoots


def test_voxel_average_and_groups():
    P = np.array([[0.0, 0.0, 0.0], [0.01, 0.02, 0.0], [0.53, 0.53, 0.53], [0.55, 0.52, 0.56]])
    col = np.array([[1, 0, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 0, 1]], float)
    out = PT.voxel_average(P, 0.1, colors=col, normals=np.tile([0, 0, 1.0], (4, 1)), radii=np.array([1, 3, 2, 2.0]))
    assert len(out["positions"]) == 2
    i = int(np.argmin(out["positions"][:, 0]))
    assert np.allclose(out["positions"][i], [0.005, 0.01, 0.0], atol=1e-6)
    assert np.allclose(out["colors"][i], [0.5, 0, 0.5, 1])
    assert np.allclose(out["radii"][i], 2.0) and np.allclose(np.linalg.norm(out["normals"], axis=1), 1)


def test_stratified_indices_exact_and_even():
    rng = np.random.default_rng(3)
    dense = rng.random((90000, 3)) * [0.5, 1, 1]           # left half 9x denser than the right
    sparse = rng.random((10000, 3)) * [0.5, 1, 1] + [0.5, 0, 0]
    P = np.concatenate([dense, sparse])
    idx = PT.stratified_indices(P, 5000)
    assert len(idx) == 5000 and len(np.unique(idx)) == 5000
    left = (P[idx, 0] < 0.5).mean()
    assert 0.35 < left < 0.65                              # evened out, not 90/10
    assert len(PT.stratified_indices(P, 10 ** 9)) == len(P)
    assert len(PT.stratified_indices(np.zeros((100, 3)), 10)) == 10   # all duplicates


def test_points_to_triangles_face_front_ccw():
    P = np.array([[0, 0, 0], [1, 2, 3.0]])
    pos, faces, col = PT.points_to_triangles(P, np.ones((2, 4)), 0.1)
    assert pos.shape == (6, 3) and faces.tolist() == [[0, 1, 2], [3, 4, 5]] and col.shape == (6, 4)
    n = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    assert (n[:, 1] < 0).all() and np.allclose(n[:, [0, 2]], 0, atol=1e-7)     # faces -Y (the front)
    e = np.linalg.norm(pos[faces[:, 1]] - pos[faces[:, 0]], axis=1)
    assert np.allclose(e, 0.1, atol=1e-6)
    assert np.allclose(pos.reshape(2, 3, 3).mean(1), P, atol=1e-6)            # centred on the points
    pos, faces, _ = PT.points_to_triangles(P, None, 0.1, facing=np.array([[0, 0, 1.0], [1, 0, 0]]))
    n = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    assert n[0, 2] > 0 and n[1, 0] > 0


def test_mat_to_quat_roundtrip():
    rng = np.random.default_rng(5)
    q = rng.normal(size=(500, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 0] < 0] *= -1
    q2 = PT.mat_to_quat(quat_to_matrix3(q))
    assert np.allclose(q2, q, atol=1e-9)


def test_splat_merge_moments():
    # two identical axis-aligned splats side by side merge into one wider Gaussian
    sp = Splats(np.array([[-0.1, 0, 0], [0.1, 0, 0]]), np.full((2, 3), 0.05), np.tile([1, 0, 0, 0.0], (2, 1)),
                np.array([[1, 0, 0], [0, 0, 1.0]]), np.array([0.8, 0.8]))
    m = PT.splat_merge(sp, np.array([0, 0]), 1)
    assert m.n_splats == 1 and np.allclose(m.positions[0], 0, atol=1e-7)
    s = np.sort(m.scales[0])
    assert np.allclose(s, [0.05, 0.05, math.sqrt(0.05 ** 2 + 0.1 ** 2)], atol=1e-6)
    assert np.isclose(m.opacities[0], 0.8) and np.allclose(np.linalg.norm(m.rotations, axis=1), 1)
    assert np.allclose(m.colors[0], [0.5, 0, 0.5])
    # the merged Gaussian points its long axis along x
    R = quat_to_matrix3(m.rotations)[0]
    assert abs(abs(R[:, int(np.argmax(m.scales[0]))][0]) - 1) < 1e-6
    # brighter splats weigh more in the mean
    sp.opacities = np.array([0.2, 0.8])
    assert PT.splat_merge(sp, np.array([0, 0]), 1).positions[0, 0] > 0.05


# ----------------------------------------------------------------------------- outliers

def test_denoise_mask_finds_scattered_outliers_only():
    rng = np.random.default_rng(2)
    P = shell(60000)
    out = rng.uniform(-3, 3, (300, 3))
    bad, _ = PT.outlier_mask(np.concatenate([P, out]), strength=1.0)
    assert bad[60000:].mean() > 0.9
    assert bad[:60000].mean() < 0.002


def test_denoise_keeps_sparse_far_rows_of_a_depth_scan():
    P = depth_cloud()
    bad, _ = PT.outlier_mask(P, strength=1.0)
    assert bad.mean() < 0.002
    bad, _ = PT.outlier_mask(P, strength=2.0)
    assert bad.mean() < 0.01


# ----------------------------------------------------------------------------- commands

def test_downsample_voxel_count_share(c3d):
    P = shell(40000)
    col = np.concatenate([np.abs(P) / 1.5, np.ones((len(P), 1))], 1)
    save_scene(c3d.scene_path, [Obj("pts", "points", Points(P, colors=col), location=(2, 0, 0))])
    ok, res = c3d("downsample pts 0.1m")
    assert ok, res
    m = res[0]["message"]
    assert m.startswith("downsample pts: 40,000 -> ") and "voxel 10 cm" in m
    pts = c3d.load().objects["pts"].data
    assert pts.colors.shape == (pts.n_points, 4)
    # averaged points stay on the shell (local coordinates, the object is moved by 2 m)
    r = np.linalg.norm(pts.positions / [1, 1.5, 1], axis=1)
    assert np.abs(r - 1).max() < 0.1
    n1 = pts.n_points
    ok, res = c3d("downsample pts 1000")
    assert ok and c3d.load().objects["pts"].data.n_points == 1000 and f"{n1:,} -> 1,000 points" in res[0]["message"]
    ok, res = c3d("downsample pts 50%")
    assert ok and c3d.load().objects["pts"].data.n_points == 500
    ok, res = c3d("downsample pts 0.9")                    # a 0.9 m voxel on a 3 m object: a share
    assert ok and "as a share" in res[0]["message"] and c3d.load().objects["pts"].data.n_points == 450
    ok, res = c3d("downsample pts 10k")
    assert ok and "no change" in res[0]["message"]
    ok, res = c3d("downsample pts 0")
    assert not ok and "above 0" in res[-1]["message"]


def test_downsample_splats_voxel_and_count(c3d):
    save_scene(c3d.scene_path, [Obj("gs", "splats", random_splats(20000))])
    ok, res = c3d("downsample gs 0.1m")
    assert ok, res
    s = c3d.load().objects["gs"].data
    assert 500 < s.n_splats <= 1000 and np.isfinite(s.scales).all() and (s.opacities <= 1).all()
    assert np.allclose(np.linalg.norm(s.rotations, axis=1), 1, atol=1e-5)
    ok, res = c3d("downsample gs 100")
    assert ok and "larger to keep coverage" in res[0]["message"] and c3d.load().objects["gs"].data.n_splats == 100


def test_denoise_command(c3d):
    rng = np.random.default_rng(4)
    P = np.concatenate([shell(30000), rng.uniform(-3, 3, (200, 3)), [[np.nan, 0, 0]]])
    save_scene(c3d.scene_path, [Obj("scan", "points", Points(P))])
    ok, res = c3d("denoise scan")
    assert ok, res
    m = res[0]["message"]
    assert m.startswith("denoise scan: removed ") and "1 had invalid coordinates" in m
    left = c3d.load().objects["scan"].data.n_points
    assert 30000 - 60 <= left <= 30030
    ok, res = c3d("denoise scan 0.5")
    assert ok and ("no stray points" in res[0]["message"] or "removed" in res[0]["message"])
    save_scene(c3d.scene_path, [Obj("tiny", "points", Points(np.zeros((3, 3))))])
    ok, res = c3d("denoise tiny")
    assert ok and "too few" in res[0]["message"]


def test_crop_modes_world_space(c3d):
    g = np.stack(np.meshgrid(np.arange(10), np.arange(10), np.arange(10), indexing="ij"), -1).reshape(-1, 3) * 0.1
    save_scene(c3d.scene_path, [Obj("pts", "points", Points(g), location=(0, 0, 1))])   # world z 1.0 .. 1.9
    ok, res = c3d("crop pts above 1.45")
    assert ok and "removed 500 points above z=1.45" in res[0]["message"]
    ok, res = c3d("crop pts below 1.05")
    assert ok and c3d.load().objects["pts"].data.n_points == 400
    ok, res = c3d("crop pts below 1.25 --invert")             # keep only below
    assert ok and "at or above z=1.25" in res[0]["message"] and c3d.load().objects["pts"].data.n_points == 200
    save_scene(c3d.scene_path, [Obj("pts", "points", Points(g))])
    ok, res = c3d("crop pts box 0,0,0 0.45,0.45,0.45")
    assert ok and c3d.load().objects["pts"].data.n_points == 125
    save_scene(c3d.scene_path, [Obj("pts", "points", Points(g))])
    ok, res = c3d("crop pts far 10%")
    assert ok and abs(c3d.load().objects["pts"].data.n_points - 900) <= 30
    ok, res = c3d("crop pts sphere 0.45,0.45,0.45 0.3")
    assert ok and 50 < c3d.load().objects["pts"].data.n_points < 150
    ok, res = c3d("crop pts sphere 5,5,5 0.1")
    assert not ok and "would remove all" in res[-1]["message"] and "spans x" in res[-1]["message"]
    ok, res = c3d("crop pts above")
    assert not ok and "needs a height" in res[-1]["message"]


def test_crop_mesh_and_splats(c3d):
    V, F = icosphere(3)
    save_scene(c3d.scene_path, [Obj("ball", "mesh", Mesh(V, F, colors=np.ones((len(V), 4)), uvs=np.zeros((len(V), 2)))),
                                Obj("gs", "splats", random_splats(1000))])
    ok, res = c3d("crop ball above 0")
    assert ok, res
    m = c3d.load().objects["ball"].data
    assert 0.4 * len(F) < m.n_faces < 0.6 * len(F)
    assert m.faces.max() < m.n_verts and len(m.colors) == m.n_verts and len(m.uvs) == m.n_verts
    ok, res = c3d("crop gs above 50%")
    assert ok and 400 < c3d.load().objects["gs"].data.n_splats < 600


def test_sample_vertex_colours_and_surface(c3d):
    V, F = icosphere(4)
    col = np.concatenate([(V > 0).astype(np.float32), np.ones((len(V), 1))], 1)
    save_scene(c3d.scene_path, [Obj("ball", "mesh", Mesh(V, F, colors=col), location=(0, 0, 2))])
    ok, res = c3d("sample ball 5000")
    assert ok, res
    assert res[0]["message"].startswith("sample ball: 5,000 points on ") and "as ball_pts (vertex colours)" in res[0]["message"]
    sc = c3d.load()
    pts = sc.objects["ball_pts"].data
    assert pts.n_points == 5000 and pts.colors.shape == (5000, 4) and pts.normals.shape == (5000, 3)
    r = np.linalg.norm(pts.positions - [0, 0, 2], axis=1)            # world space, on the surface
    assert np.abs(r - 1).max() < 0.02
    assert ((pts.normals * (pts.positions - [0, 0, 2])).sum(1) > 0).all()
    ok, res = c3d("sample ball 100 --name dots")
    assert ok and "dots" in c3d.load().objects


def test_sample_texture_and_material(c3d):
    from PIL import Image
    img = np.zeros((8, 16, 3), np.uint8)
    img[:, :8] = (255, 0, 0)                                 # left half red, right half blue
    img[:, 8:] = (0, 0, 255)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    V = np.array([[0, 0, 0], [2, 0, 0], [2, 0, 1], [0, 0, 1.0]])
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
    F = np.array([[0, 1, 2], [0, 2, 3]])
    mats = [Material("paper", color=(1, 1, 1, 1), texture="tex"), Material("green", color=(0, 1, 0, 1))]
    save_scene(c3d.scene_path, [Obj("card", "mesh", Mesh(V, F, uvs=uv), materials=["paper"]),
                                Obj("card2", "mesh", Mesh(V, F), materials=["green"])],
               materials=mats, images={"tex": (buf.getvalue(), "image/png")})
    ok, res = c3d("sample card 2000")
    assert ok and "texture" in res[0]["message"]
    pts = c3d.load().objects["card_pts"].data
    # stay a texel away from the image edges, where REPEAT wrap (glTF/Blender default) blends
    left = (pts.positions[:, 0] > 0.15) & (pts.positions[:, 0] < 0.9)
    right = (pts.positions[:, 0] > 1.1) & (pts.positions[:, 0] < 1.85)
    assert (pts.colors[left, 0] > 0.9).all() and (pts.colors[left, 2] < 0.1).all()
    assert (pts.colors[right, 2] > 0.9).all() and (pts.colors[right, 0] < 0.1).all()
    ok, res = c3d("sample card2 500")
    assert ok and np.allclose(c3d.load().objects["card2_pts"].data.colors, [0, 1, 0, 1])


def test_pointsize_points_and_splats(c3d):
    save_scene(c3d.scene_path, [Obj("pts", "points", Points(np.zeros((5, 3)), radii=np.array([1, 2, 2, 2, 4.0]))),
                                Obj("gs", "splats", random_splats(100, scale=0.02))])
    ok, res = c3d("pointsize pts 5mm")
    assert ok and res[0]["message"] == "pointsize pts: radius 2 m -> 5 mm"
    p = c3d.load().objects["pts"].data
    assert p.point_size == pytest.approx(0.005) and np.allclose(p.radii, [0.0025, 0.005, 0.005, 0.005, 0.01])
    ok, res = c3d("pointsize gs 0.01")
    s = c3d.load().objects["gs"].data
    assert ok and np.median(s.scales.max(1)) == pytest.approx(0.01, rel=1e-5)
    ok, res = c3d("pointsize pts big")
    assert not ok and "not a number" in res[-1]["message"]


def test_points_to_mesh_mixxer_cap(c3d):
    P = shell(100000)
    col = np.tile([0.2, 0.4, 0.6, 1.0], (len(P), 1))
    save_scene(c3d.scene_path, [Obj("scan", "points", Points(P, colors=col))])
    t0 = time.perf_counter()
    ok, res = c3d("points-to-mesh scan")
    assert ok, res
    assert time.perf_counter() - t0 < 10
    sc = c3d.load()
    m = sc.objects["scan_mesh"].data
    assert m.n_faces == 21845 and m.n_verts == 65535 and m.n_verts <= 65535
    assert m.colors.shape == (65535, 4) and np.allclose(m.colors, [0.2, 0.4, 0.6, 1.0])
    n = np.cross(m.positions[m.faces[:, 1]] - m.positions[m.faces[:, 0]], m.positions[m.faces[:, 2]] - m.positions[m.faces[:, 0]])
    assert (n[:, 1] < 0).all()                                # all face the front (-Y)
    assert not sc.objects["scan"].visible and "21,845 triangles (65,535 verts) as scan_mesh" in res[0]["message"]
    # edge ~1.5x spacing of the kept points
    e = np.linalg.norm(m.positions[m.faces[:, 1]] - m.positions[m.faces[:, 0]], axis=1)
    sp = PT.point_spacing(m.positions.reshape(-1, 3, 3).mean(1))
    assert 1.2 * sp < float(np.median(e)) < 1.8 * sp


def test_points_to_mesh_small_inputs_and_options(c3d):
    save_scene(c3d.scene_path, [Obj("one", "points", Points(np.array([[0, 0, 0.0]]))),
                                Obj("dup", "points", Points(np.zeros((4, 3)))),
                                Obj("gs", "splats", random_splats(500))])
    ok, res = c3d("points-to-mesh one")
    assert ok and c3d.load().objects["one_mesh"].data.n_faces == 1
    ok, res = c3d("points-to-mesh dup --facing up --name flat")
    m = c3d.load().objects["flat"].data
    assert ok and m.n_faces == 4 and np.isfinite(m.positions).all()
    ok, res = c3d("points-to-mesh gs --max 100 --facing camera")
    assert ok and "no camera" in res[0]["message"] and c3d.load().objects["gs_mesh"].data.n_faces == 100
    ok, res = c3d("points-to-mesh gs --max 30000")
    assert ok, res


def test_splat_tune(c3d):
    sp = random_splats(1000)
    sp.opacities = np.linspace(0, 1, 1000).astype(np.float32)
    save_scene(c3d.scene_path, [Obj("gs", "splats", sp)])
    ok, res = c3d("splat-tune gs --scale 2 --opacity 0.5 --prune 0.1")
    assert ok, res
    s = c3d.load().objects["gs"].data
    assert s.n_splats == 800 and s.opacities.min() >= 0.1 and s.opacities.max() <= 0.5 + 1e-6
    assert np.allclose(np.median(s.scales), 2 * np.median(sp.scales[200:]), rtol=0.1)
    assert res[0]["message"] == "splat-tune gs: 1,000 -> 800 splats; size x2, opacity x0.5, pruned 200 below 0.1"
    ok, res = c3d("splat-tune gs --prune 20")              # 20 read as 20%
    assert ok and "prune read as 0.2" in res[0]["message"]
    ok, res = c3d("splat-tune gs --opacity 0")             # never deletes everything
    assert ok and c3d.load().objects["gs"].data.n_splats == 1


def test_to_points_from_splats_and_mesh(c3d):
    sp = random_splats(300)
    V, F = icosphere(2)
    save_scene(c3d.scene_path, [Obj("gs", "splats", sp, location=(1, 2, 3)),
                                Obj("ball", "mesh", Mesh(V, F, colors=np.full((len(V), 4), 0.5)))])
    ok, res = c3d("to-points gs")
    assert ok and res[0]["message"] == "to-points gs: 300 points from the splat centres as gs_pts; gs hidden"
    sc = c3d.load()
    p = sc.objects["gs_pts"].data
    assert tuple(sc.objects["gs_pts"].location) == (1, 2, 3)
    assert np.allclose(p.colors[:, :3], srgb_to_linear(sp.colors), atol=1e-6)    # sRGB -> linear
    assert np.allclose(p.colors[:, 3], sp.opacities, atol=1e-6)
    assert np.allclose(np.linalg.norm(p.normals, axis=1), 1, atol=1e-5) and (p.radii > 0).all()
    ok, res = c3d("to-points ball --name verts")
    assert ok and c3d.load().objects["verts"].data.n_points == len(V)


def test_commands_on_empty_and_wrong_kinds(c3d):
    save_scene(c3d.scene_path, [Obj("e", "points", Points(np.zeros((0, 3)))),
                                Obj("cube", "mesh", Mesh(*icosphere(1)))])
    for cmd in ("downsample e 10", "denoise e", "crop e above 0", "points-to-mesh e"):
        ok, res = c3d(cmd)
        assert (ok and "e" in res[0]["message"]) or "nothing to convert" in res[-1]["message"], (cmd, res)
    ok, res = c3d("downsample cube 0.1m")
    assert not ok and "points/splats" in res[-1]["message"] and "mesh" in res[-1]["message"]
    ok, res = c3d("pointsize cube 2mm")
    assert not ok and "points/splats" in res[-1]["message"]
    ok, res = c3d("crop e box")
    assert ok or "needs two corners" in res[-1]["message"]


# ----------------------------------------------------------------------------- review: adversarial cases

def _grid3(n=30, step=0.01):
    return np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3) * step


def test_denoise_keeps_clean_regular_and_voxelised_clouds():
    """A perfect grid (mesh vertices, depth pixels) or a voxel-averaged cloud has almost no
    spread in kNN distance; that must not turn every border point into an 'outlier'."""
    g3 = _grid3(30)
    x, y = np.meshgrid(np.arange(200), np.arange(150), indexing="ij")
    g2 = np.stack([x.ravel() * 0.01, np.zeros(x.size), y.ravel() * 0.01], 1)
    rng = np.random.default_rng(0)
    va = PT.voxel_average(rng.random((200000, 3)), 0.03)["positions"].astype(np.float64)
    for P in (g3, g2, va):
        for s in (0.5, 1.0):
            bad, _ = PT.outlier_mask(P, s)
            assert bad.sum() <= 0.001 * len(P), (len(P), s, int(bad.sum()))
    # ... and real outliers next to a clean grid are still found
    out = rng.uniform(-1, 3, (40, 3))
    bad, _ = PT.outlier_mask(np.concatenate([g2, out]), 1.0)
    assert bad[len(g2):].mean() > 0.9 and bad[:len(g2)].sum() == 0


def test_misspelled_object_in_one_object_scene_gets_did_you_mean(c3d):
    V, F = icosphere(2)
    save_scene(c3d.scene_path, [Obj("pts", "points", Points(shell(3000)))])
    for cmd in ("downsample ptss 1000", "pointsize pst 2mm", "decimate ptz 0.5"):
        ok, res = c3d(cmd)
        assert not ok and "did you mean pts" in res[-1]["message"], (cmd, res[-1]["message"])
    save_scene(c3d.scene_path, [Obj("rock", "mesh", Mesh(V, F))])
    for cmd in ("decimate rok 0.5", "lowpoly rokc 100", "lowpoly rok", "sample rokc 500"):
        ok, res = c3d(cmd)
        assert not ok and "did you mean rock" in res[-1]["message"], (cmd, res[-1]["message"])
    ok, res = c3d("decimate rock 0.5 0.3")
    assert not ok and "one number" in res[-1]["message"] and "decimate rock" in res[-1]["message"]


def test_units_typed_apart_and_decimal_comma(c3d):
    assert PT.read_amount("0,5") == (0.5, "")
    assert PT.read_amount("1,500,000") == (1500000.0, "")
    assert PT.read_amount("2,5cm") == (0.025, "m")
    assert PT.read_amount("30 percent") == (0.3, "%")
    assert PT.read_amount("5000tris") == (5000.0, "count")
    save_scene(c3d.scene_path, [Obj("pts", "points", Points(shell(8000)))])
    ok, res = c3d("downsample pts 50 %")
    assert ok and c3d.load().objects["pts"].data.n_points == 4000, res
    ok, res = c3d("downsample pts 2 cm")
    assert ok and "voxel 2 cm" in res[0]["message"], res
    ok, res = c3d("pointsize pts 3 mm")
    assert ok and c3d.load().objects["pts"].data.point_size == pytest.approx(0.003)
    ok, res = c3d("downsample pts to 1,000")
    assert ok and c3d.load().objects["pts"].data.n_points == 1000, res
    V, F = icosphere(3)
    save_scene(c3d.scene_path, [Obj("rock", "mesh", Mesh(V, F))])
    ok, res = c3d("decimate rock 0,5")                 # a decimal comma is a half, not 5 triangles
    assert ok and c3d.load().objects["rock"].data.n_faces == 640, res
    ok, res = c3d("decimate rock 100 tris")
    assert ok and c3d.load().objects["rock"].data.n_faces == 100, res


def test_crop_reads_axis_prefixes_and_gives_crop_examples(c3d):
    g = _grid3(10, 0.1)
    save_scene(c3d.scene_path, [Obj("pts", "points", Points(g))])
    ok, res = c3d("crop pts above z=0.45")
    assert ok and "removed 500 points above z=0.45" in res[0]["message"], res
    ok, res = c3d("crop pts sphere x=0.45 y=0.45 z=0.2 r=0.3")
    assert ok and 0 < c3d.load().objects["pts"].data.n_points < 500, res
    ok, res = c3d("crop pts above high")
    assert not ok and "crop scan above 0.5" in res[-1]["message"] and "50k" not in res[-1]["message"]
    ok, res = c3d("crop pts far 1M")                    # capital M is metres here, not a million
    assert ok and "1 m" in res[0]["message"], res


def test_counts_of_one_read_singular(c3d):
    P = np.concatenate([_grid3(10, 0.1), [[50.0, 50.0, 50.0]]])
    save_scene(c3d.scene_path, [Obj("pts", "points", Points(P))])
    ok, res = c3d("crop pts far 5")
    assert ok and "removed 1 point farther" in res[0]["message"], res


def test_downsample_voxel_is_stable_and_refuses_a_voxel_bigger_than_the_object(c3d):
    rng = np.random.default_rng(1)
    save_scene(c3d.scene_path, [Obj("pts", "points", Points(rng.random((20000, 3))))])
    ok, res = c3d("downsample pts 0.1m")
    n1 = c3d.load().objects["pts"].data.n_points
    assert ok and n1 < 1500
    ok, res = c3d("downsample pts 0.1m")                # same voxel again: nothing left to merge
    assert ok and "no change" in res[0]["message"] and c3d.load().objects["pts"].data.n_points == n1
    ok, res = c3d("downsample pts 5m")                  # bigger than the 1 m object: an error, no damage
    assert not ok and "smaller voxel" in res[-1]["message"]
    assert c3d.load().objects["pts"].data.n_points == n1
    save_scene(c3d.scene_path, [Obj("dense", "points", Points(rng.random((20000, 3))))])
    ok, res = c3d("downsample dense 0.05")              # a bare number read as metres says so
    assert ok and "read 0.05 as metres" in res[0]["message"], res
    # absurd voxels never overflow the grid (and change nothing)
    gid, ng = PT.voxel_groups(rng.random((100, 3)) + 1e6, 1e-300)
    assert ng == 100 and gid.min() >= 0


def test_crop_far_on_a_mesh_with_a_broken_vertex(c3d):
    V, F = icosphere(3)
    V = V.copy()
    V[0] = np.nan
    save_scene(c3d.scene_path, [Obj("ball", "mesh", Mesh(V, F))])
    ok, res = c3d("crop ball far 10%")
    assert ok and "nan" not in res[0]["message"] and "removed" in res[0]["message"], res


def test_pointsize_with_zero_radii_and_to_points_size_from_edges(c3d):
    V, F = icosphere(3)
    big = (V * 50).astype(np.float32)                   # a 100 m ball: 1 cm dots would vanish
    save_scene(c3d.scene_path, [Obj("pts", "points", Points(np.zeros((5, 3)), radii=np.zeros(5))),
                                Obj("ball", "mesh", Mesh(big, F))])
    ok, res = c3d("pointsize pts 4mm")
    p = c3d.load().objects["pts"].data
    assert ok and p.point_size == pytest.approx(0.004) and (p.radii is None or (p.radii > 0).all())
    ok, res = c3d("to-points ball")
    pts = c3d.load().objects["ball_pts"].data
    e = np.linalg.norm(big[F[:, 1]] - big[F[:, 0]], axis=1)
    assert ok and pts.point_size == pytest.approx(0.5 * np.median(e), rel=1e-4)


def test_splat_tune_opacity_on_points_without_colours_says_so(c3d):
    save_scene(c3d.scene_path, [Obj("pts", "points", Points(shell(500)))])
    ok, res = c3d("splat-tune pts --opacity 0.5")
    assert ok and "opacity unchanged" in res[0]["message"]


def test_mismatched_point_arrays_do_not_crash(c3d):
    pts = Points(shell(2000))
    pts.colors = np.ones((10, 4), np.float32)          # broken: wrong length
    save_scene(c3d.scene_path, [Obj("pts", "points", pts)])
    for cmd in ("downsample pts 500", "downsample pts 0.1m", "points-to-mesh pts --max 100",
                "splat-tune pts --opacity 0.5"):
        ok, res = c3d(cmd)
        assert ok, (cmd, res)


def test_knn_and_denoise_with_stacked_duplicates_and_a_dense_blob():
    """Invalid depth pixels exported at (0,0,0) stack thousands of points on one spot, and a
    tiny dense blob can sit inside a big sparse cloud: both must stay fast (not N^2) and exact."""
    rng = np.random.default_rng(5)
    P = np.concatenate([rng.random((20000, 3)), 0.5 + rng.normal(size=(6000, 3)) * 1e-4, np.zeros((20000, 3)),
                        np.repeat(rng.random((30, 3)), 5, axis=0)])
    t0 = time.perf_counter()
    md, kd, pq, pn = PT.knn_grid(P, k=8)
    assert time.perf_counter() - t0 < 5.0             # was ~10 s and ~6 GB of tie pairs
    q = np.concatenate([rng.choice(20000, 150, replace=False), 20000 + rng.choice(6000, 150, replace=False),
                        26000 + np.arange(10), 46000 + np.arange(40)])
    ex_m, ex_k = brute_knn(P, P[q], 8)
    assert np.allclose(md[q], ex_m, rtol=1e-4, atol=1e-12) and np.allclose(kd[q], ex_k, rtol=1e-4, atol=1e-12)
    assert np.bincount(pq).max() <= 8 and (pq != pn).all()
    d = np.linalg.norm(P[pq] - P[pn], axis=1)
    assert (d <= kd[pq] * (1 + 1e-5) + 1e-12).all()
    t0 = time.perf_counter()
    bad, _ = PT.outlier_mask(np.concatenate([shell(50000), np.zeros((40000, 3))]), 1.0)
    assert time.perf_counter() - t0 < 5.0 and bad.sum() < 50


def test_all_commands_change_nothing_when_one_object_fails(c3d):
    """'crop all ...' / 'downsample all ...' validate every object before changing any, so a
    failing step inside 'do' never leaves half-done objects behind."""
    rng = np.random.default_rng(3)
    save_scene(c3d.scene_path, [Obj("a", "points", Points(rng.random((500, 3)))),
                                Obj("b", "points", Points(rng.random((500, 3)) - [0, 0, 5]))])
    ok, res = c3d("move a 0,0,0; crop all below 0.5")       # half of a, but all of b: nothing is cut
    assert not ok and "crop b: that would remove all" in res[-1]["message"]
    sc = c3d.load()
    assert sc.objects["a"].data.n_points == 500 and sc.objects["b"].data.n_points == 500
    save_scene(c3d.scene_path, [Obj("big", "points", Points(rng.random((5000, 3)) * 10)),
                                Obj("small", "points", Points(rng.random((500, 3))))])
    ok, res = c3d("move big 0,0,0; downsample all 2m")
    assert not ok and "small" in res[-1]["message"]
    sc = c3d.load()
    assert sc.objects["big"].data.n_points == 5000 and sc.objects["small"].data.n_points == 500
    V, F = icosphere(2)
    flat = np.zeros_like(V)
    save_scene(c3d.scene_path, [Obj("ball", "mesh", Mesh(V, F)), Obj("dot", "mesh", Mesh(flat, F))])
    ok, res = c3d("sample all 100")
    assert ok and "dot: skipped" in res[0]["message"] and "ball_pts" in c3d.load().objects


def test_points_to_triangles_never_degenerate():
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 2.0]])
    facing = np.array([[0, 0, 0], [np.nan, 0, 0], [0, 0, 1.0]])     # on the camera / broken / up
    pos, faces, _ = PT.points_to_triangles(P, None, 0.1, facing=facing)
    n = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    assert np.isfinite(pos).all() and (np.linalg.norm(n, axis=1) > 1e-4).all()
    assert n[0, 1] < 0 and n[2, 2] > 0                              # fallback faces the front (-Y)


def test_share_words(c3d):
    assert PT.read_amount("half") == (0.5, "%")
    V, F = icosphere(3)
    save_scene(c3d.scene_path, [Obj("rock", "mesh", Mesh(V, F)), Obj("pts", "points", Points(shell(4000) * 10))])
    ok, res = c3d("decimate rock half")
    assert ok and c3d.load().objects["rock"].data.n_faces == 640, res
    ok, res = c3d("downsample pts a quarter")              # a share, never a 0.25 m voxel
    assert ok and c3d.load().objects["pts"].data.n_points == 1000, res


def test_denoise_strength_capped_where_good_points_start_to_go(c3d):
    """Strength past 3 removed 5-25% of a clean cloud; the 'for more try' hint used to double
    the strength each time and lead a model there."""
    save_scene(c3d.scene_path, [Obj("scan", "points", Points(shell(20000)))])
    ok, res = c3d("denoise scan 10")
    assert ok and "capped at 3" in res[0]["message"], res
    assert c3d.load().objects["scan"].data.n_points >= 0.97 * 20000
    ok, res = c3d("denoise scan 2")
    assert ok and "denoise scan 4" not in res[0]["message"]


def test_absurd_numbers_print_compactly(c3d):
    save_scene(c3d.scene_path, [Obj("pts", "points", Points(shell(500)))])
    for cmd in ("downsample pts 1e300", "crop pts above 1e300", "downsample pts 1e-300m"):
        ok, res = c3d(cmd)
        assert ok and len(res[0]["message"]) < 160 and "0 mm" not in res[0]["message"], (cmd, res)


# ----------------------------------------------------------------------------- review fixes

@pytest.mark.parametrize("kind", ["points", "splats"])
def test_points_to_mesh_and_the_mixxer_export_build_the_same_mesh(c3d, tmp_path, kind):
    """One implementation (io.convert.points_to_tri_mesh) behind both: same picks, triangles, colours."""
    from chimera3d.io import export_smallest, load_file
    rng = np.random.default_rng(3)
    P = shell(30000)
    if kind == "points":
        col = np.concatenate([rng.random((len(P), 3)), np.full((len(P), 1), 0.5)], 1)   # alpha < 1 too
        data = Points(P, colors=col, point_size=0.004)
    else:
        data = random_splats(30000)
    save_scene(c3d.scene_path, [Obj("scan", kind, data, location=(0.5, -1.0, 2.0), rotation=(10, 20, 30),
                                    scale=(2.0, 2.0, 2.0))])
    r = export_smallest(c3d.load(), str(tmp_path / "scan__mesh"), objects=["scan"], target="mixxer")
    ok, res = c3d("points-to-mesh scan")
    assert ok, res
    m = c3d.load().objects["scan_mesh"].data
    g = only_mesh(load_file(r["path"]))
    assert m.n_faces == g.n_faces == PT.MIXXER_MAX_POINTS and m.n_verts == 65535
    assert np.array_equal(m.faces, g.faces)
    assert np.array_equal(m.positions, g.positions)
    assert np.abs(m.colors - g.colors).max() <= 0.5 / 255 + 1e-6 and (m.colors[:, 3] == 1).all()
    n = np.cross(m.positions[m.faces[:, 1]] - m.positions[m.faces[:, 0]],
                 m.positions[m.faces[:, 2]] - m.positions[m.faces[:, 0]])
    assert (n[:, 1] < 0).all()                                   # every triangle faces the front (-Y)


def only_mesh(sc):
    objs = [o for o in sc.objects.values() if o.kind == "mesh"]
    assert len(objs) == 1
    return objs[0].data


def test_pointsize_is_a_world_radius_on_scaled_objects(c3d):
    save_scene(c3d.scene_path, [Obj("pts", "points", Points(np.zeros((5, 3)), point_size=0.01), scale=(2, 2, 2)),
                                Obj("rad", "points", Points(np.zeros((3, 3)), radii=[0.01, 0.02, 0.04]),
                                    scale=(4, 4, 4)),
                                Obj("gs", "splats", random_splats(100, scale=0.02), scale=(0.5, 0.5, 0.5))])
    ok, res = c3d("pointsize pts 5mm")
    assert ok and res[0]["message"] == "pointsize pts: radius 2 cm -> 5 mm (object scaled x2: stores 2.5 mm)"
    assert c3d.load().objects["pts"].data.point_size == pytest.approx(0.0025)     # x2 on screen = 5 mm
    ok, res = c3d("pointsize rad 4cm")
    p = c3d.load().objects["rad"].data
    assert ok and "radius 8 cm -> 4 cm" in res[0]["message"]
    assert np.allclose(np.median(p.radii) * 4, 0.04) and np.allclose(p.radii, [0.005, 0.01, 0.02])
    ok, res = c3d("pointsize gs 1cm")
    s = c3d.load().objects["gs"].data
    assert ok and np.median(s.scales.max(1)) * 0.5 == pytest.approx(0.01, rel=1e-5)
    assert res[0]["data"]["objects"]["gs"] == {"size": 0.01, "object_size": pytest.approx(0.02), "scale": pytest.approx(0.5)}


def test_crop_region_synonyms(c3d):
    P = np.stack([np.zeros(11), np.zeros(11), np.linspace(0, 1, 11)], 1)
    for word, kept in (("top", 6), ("over", 6), ("bottom", 6), ("under", 6)):
        save_scene(c3d.scene_path, [Obj("col", "points", Points(P))])
        ok, res = c3d(f"crop col {word} 0.5")
        assert ok, res
        z = c3d.load().objects["col"].data.positions[:, 2]
        assert len(z) == kept
        assert (z <= 0.5 + 1e-6).all() if word in ("top", "over") else (z >= 0.5 - 1e-6).all()


# ---------------------------------------------------------------- review fixes (core-scene-io)

def test_mesh_commands_name_a_mesh_with_broken_face_numbers(c3d):
    bad = Mesh(positions=np.random.default_rng(0).normal(size=(10, 3)), faces=[[0, 1, 2], [3, 4, 15], [5, 6, -1]])
    save_scene(c3d.scene_path, [Obj("bad", "mesh", bad)])
    for cmd in ("sample bad 100", "crop bad above 0", "to-points bad"):
        ok, res = c3d(cmd)
        assert not ok and "'bad' has faces" in res[-1]["message"] and "Run: clean bad" in res[-1]["message"], \
            (cmd, res)
        assert "internal" not in res[-1]["message"]
    ok, res = c3d("clean bad; sample bad 100")
    assert ok, res


def test_sizes_in_messages_have_no_float_noise():
    assert PT._metres(0.019999999999999997 * 0.5000000000000001) == "1 cm"     # not '10 mm'
    assert PT._metres(0.0025) == "2.5 mm" and PT._metres(2.0) == "2 m" and PT._metres(float("nan")) == "nan m"


# ----------------------------------------------------------------------------- phase 3: decided items, review

def test_amounts_read_numbers_as_registry_number_does():
    """K16: numbers typed as text read like registry.number everywhere: a decimal comma (0,5), thousands
    (20,000), 2_000, 1e3; '0,500' is a half (a thousands group never starts with 0)."""
    assert PT.read_amount("0,5") == (0.5, "")
    assert PT.read_amount("12,25") == (12.25, "")
    assert PT.read_amount("20,000") == (20000.0, "")
    assert PT.read_amount("0,500") == (0.5, "")
    assert PT.read_amount("2_000") == (2000.0, "")
    assert PT.read_amount("1e3") == (1000.0, "")
    assert PT.read_amount("0,5m") == (0.5, "m")
    assert PT.read_amount("20polygons") == (20.0, "count")
    with pytest.raises(PT.C3DError, match="not a number"):
        PT.read_amount("1,2,3")


def test_crop_values_take_a_decimal_comma_and_spaced_units(c3d):
    g = np.stack(np.meshgrid(np.arange(10), np.arange(10), np.arange(10), indexing="ij"), -1).reshape(-1, 3) * 0.1
    save_scene(c3d.scene_path, [Obj("pts", "points", Points(g))])          # z 0 .. 0.9
    ok, res = c3d("crop pts above 0,45")                    # was read as the two numbers 0 and 45: z=0
    assert ok and "above z=0.45" in res[0]["message"] and c3d.load().objects["pts"].data.n_points == 500, res
    save_scene(c3d.scene_path, [Obj("pts", "points", Points(g))])
    ok, res = c3d("crop pts above 45 cm")
    assert ok and c3d.load().objects["pts"].data.n_points == 500, res
    save_scene(c3d.scene_path, [Obj("pts", "points", Points(g))])
    ok, res = c3d("crop pts box 0,0,0 0.45,0.45,0.45")      # (comma groups of three are still corners)
    assert ok and c3d.load().objects["pts"].data.n_points == 125


@pytest.mark.parametrize("line,tip", [("--scale -30%", "--scale 0.7"), ("--scale -0.5", "--scale 0.5"),
                                      ("--opacity -20%", "--opacity 0.8"), ("--scale 0", "--scale 0.5")])
def test_splat_tune_refuses_negative_multipliers(c3d, line, tip):
    """review: 'splat-tune photo_splats --scale -30%' made the splats 100 times smaller ('scale raised to 0.01')."""
    sp = random_splats(200)
    save_scene(c3d.scene_path, [Obj("gs", "splats", sp)])
    ok, res = c3d(f"splat-tune gs {line}")
    assert not ok and f"splat-tune gs {tip}" in res[-1]["message"], res[-1]["message"]
    assert np.allclose(c3d.load().objects["gs"].data.scales, sp.scales)


# ----------------------------------------------------------------------------- the sweep

def _photo_room(w=320, h=200, wall=4.0, floor=-1.0, fov=0.6):
    """A depth grid as a photo makes it: a back wall and a floor seen at a grazing angle (its far rows by the wall
    are sparse), no noise at all."""
    u, v = np.meshgrid(np.linspace(-fov, fov, w), np.linspace(fov * h / w, -fov * h / w, h))
    u, v = u.ravel(), v.ravel()
    down = v < 0
    t = np.minimum(np.full(u.shape, wall), np.where(down, floor / np.where(down, v, -1), np.inf))
    return np.stack([u * t, t, v * t], 1)


def test_denoise_keeps_the_far_floor_of_a_photo():
    """With the spread of log spacing floored at 0.12, denoise took 5% of such a room (3.7% of the real test photo:
    a dark seam between floor and wall in the shipped points and splats); flying pixels are still found."""
    P = _photo_room()
    bad, _ = PT.outlier_mask(P, 1.0)
    assert bad.mean() < 0.002, bad.mean()
    rng = np.random.default_rng(5)
    fly = P[rng.choice(len(P), 60, replace=False)] * [1, 0.6, 1]        # pulled toward the camera: flying pixels
    bad, _ = PT.outlier_mask(np.concatenate([P, fly]), 1.0)
    assert bad[len(P):].mean() > 0.8 and bad[:len(P)].mean() < 0.003


def test_splat_tune_reads_a_bare_share_as_scale(c3d):
    from chimera3d.scene import Splats
    n = 50
    sp = Splats(positions=np.random.default_rng(0).random((n, 3)), scales=np.full((n, 3), 0.01),
                rotations=np.tile([1.0, 0, 0, 0], (n, 1)), colors=np.full((n, 3), 0.5), opacities=np.full(n, 0.9))
    save_scene(c3d.scene_path, [Obj("photo_splats", "splats", sp)])
    for word, k in (("70%", 0.7), ("1.5x", 1.5), ("x2", 2.0)):
        before = c3d.load().objects["photo_splats"].data.scales[0, 0]
        ok, res = c3d(f"splat-tune photo_splats {word}")
        assert ok and f"size x{k:g}" in res[0]["message"], res
        assert np.isclose(c3d.load().objects["photo_splats"].data.scales[0, 0], before * k, rtol=1e-5)
    ok, res = c3d("splat-tune photo_splats 70")                         # a bare number stays a question
    assert not ok and "unexpected '70'" in res[-1]["message"]

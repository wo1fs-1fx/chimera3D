"""Tests for chimera3d/simplify.py (QEM + clustering) and the decimate/lowpoly commands."""
import sys
import time
import types

import numpy as np
import pytest

from chimera3d import simplify as S
from chimera3d.scene import Mesh, Obj, Points, Scene, Splats


# ----------------------------------------------------------------------------- test meshes

def icosphere(sub=4, r=1.0):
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
    return (V * r).astype(np.float32), F.astype(np.int32)


def torus(nu, nv, R=1.0, r=0.35, bump=0.04, freq=7):
    """Closed bumpy torus with 2*nu*nv faces and an analytic distance function."""
    u = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    v = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    U, V = np.meshgrid(u, v, indexing="ij")
    rr = r + bump * np.sin(freq * U) * np.sin(freq * V)
    P = np.stack([(R + rr * np.cos(V)) * np.cos(U), (R + rr * np.cos(V)) * np.sin(U), rr * np.sin(V)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    a = i * nv + j
    b = ((i + 1) % nu) * nv + j
    c = ((i + 1) % nu) * nv + (j + 1) % nv
    d = i * nv + (j + 1) % nv
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])

    def dist(p):
        uu = np.arctan2(p[:, 1], p[:, 0])
        q = np.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2) - R
        vv = np.arctan2(p[:, 2], q)
        return np.abs(np.sqrt(q ** 2 + p[:, 2] ** 2) - (r + bump * np.sin(freq * uu) * np.sin(freq * vv)))
    return P.astype(np.float32), F.astype(np.int32), dist


def uvsphere(nu=64, nv=32):
    """UV sphere like a glTF export: a duplicated seam column (float-noise apart), per-column
    pole vertices, uvs and colours."""
    U, Vv = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
    th, ph = U * 2 * np.pi, Vv * np.pi
    P = np.stack([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), -np.cos(ph)], -1).reshape(-1, 3)
    uv = np.stack([U, Vv], -1).reshape(-1, 2)
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    a = i * (nv + 1) + j
    b = (i + 1) * (nv + 1) + j
    c = (i + 1) * (nv + 1) + j + 1
    d = i * (nv + 1) + j + 1
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    Pf = P[F]
    F = F[np.linalg.norm(np.cross(Pf[:, 1] - Pf[:, 0], Pf[:, 2] - Pf[:, 0]), axis=1) > 1e-12]
    col = np.concatenate([0.5 + 0.5 * P, np.ones((len(P), 1))], 1)
    return P.astype(np.float32), F.astype(np.int32), uv.astype(np.float32), col.astype(np.float32)


def grid(n=120, wavy=True):
    x = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    Z = (0.15 * np.sin(3 * X) * np.cos(2 * Y)) if wavy else np.zeros_like(X)
    P = np.stack([X, Y, Z], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    return P.astype(np.float32), F.astype(np.int32)


def edge_counts(F):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    return int((cnt == 1).sum()), int((cnt > 2).sum())


def welded_faces(P, F):
    _, inv = np.unique(P, axis=0, return_inverse=True)
    return inv.reshape(-1)[F]


def sample_surface(P, F, n=50000, seed=1):
    rng = np.random.default_rng(seed)
    P = P.astype(np.float64)
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    ar = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    idx = rng.choice(len(F), n, p=ar / ar.sum())
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    return (1 - r1)[:, None] * a[idx] + (r1 * (1 - r2))[:, None] * b[idx] + (r1 * r2)[:, None] * c[idx]


def outward_flips(P, F):
    P = P.astype(np.float64)
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    return int(((n * P[F].mean(1)).sum(1) <= 0).sum())


# ----------------------------------------------------------------------------- QEM core

@pytest.mark.parametrize("target", [10000, 2048, 500, 100])
def test_hits_face_target_within_2pct(target):
    P, F = icosphere(5)                       # 20,480 faces
    r = S.simplify(P, F, target)
    assert abs(len(r.faces) - target) <= 0.02 * target + 2
    assert r.info["reached"]


def test_closed_sphere_stays_closed_manifold_and_unflipped():
    P, F = icosphere(5)
    r = S.simplify(P, F, 1000)
    assert edge_counts(F) == (0, 0)
    assert edge_counts(r.faces) == (0, 0)          # no new border edges, no non-manifold edges
    assert outward_flips(r.positions, r.faces) == 0
    assert r.faces.dtype == np.int32 and r.faces.max() < len(r.positions)
    # Euler characteristic of a sphere stays 2
    e = np.unique(np.sort(np.concatenate([r.faces[:, [0, 1]], r.faces[:, [1, 2]], r.faces[:, [2, 0]]]), 1), axis=0)
    assert len(r.positions) - len(e) + len(r.faces) == 2


def test_error_small_on_sphere_and_torus():
    P, F = icosphere(6)                       # 81,920 faces
    r = S.simplify(P, F, 2000)
    d = np.abs(np.linalg.norm(sample_surface(r.positions, r.faces), axis=1) - 1.0)
    diag = float(np.linalg.norm(P.max(0) - P.min(0)))
    assert d.mean() / diag < 1e-3
    assert d.max() / diag < 5e-3                # Hausdorff (surface -> sphere)
    P, F, dist = torus(200, 125)              # 50,000 faces
    r = S.simplify(P, F, 5000)
    d = dist(sample_surface(r.positions, r.faces))
    diag = float(np.linalg.norm(P.max(0) - P.min(0)))
    assert d.mean() / diag < 3e-4
    assert d.max() / diag < 3e-3
    assert edge_counts(r.faces) == (0, 0)


def test_open_border_stays_in_place():
    P, F = grid(120)
    r = S.simplify(P, F, 1500)
    assert abs(len(r.faces) - 1500) <= 32
    e = np.sort(np.concatenate([r.faces[:, [0, 1]], r.faces[:, [1, 2]], r.faces[:, [2, 0]]]), 1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    bp = r.positions[np.unique(ue[cnt == 1])]
    dev = np.minimum(np.abs(np.abs(bp[:, 0]) - 1), np.abs(np.abs(bp[:, 1]) - 1))
    assert dev.max() < 2e-3
    for cx, cy in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:        # corners survive
        assert np.hypot(r.positions[:, 0] - cx, r.positions[:, 1] - cy).min() < 1e-3


def test_keep_edges_keeps_border_vertices_exactly():
    P, F = grid(60)
    r = S.simplify(P, F, 800, keep_edges=True)
    e = np.sort(np.concatenate([r.faces[:, [0, 1]], r.faces[:, [1, 2]], r.faces[:, [2, 0]]]), 1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    bp = r.positions[np.unique(ue[cnt == 1])]
    on_border = (np.abs(np.abs(P[:, 0]) - 1) < 1e-6) | (np.abs(np.abs(P[:, 1]) - 1) < 1e-6)
    orig = {tuple(p) for p in np.round(P[on_border], 6)}
    assert {tuple(p) for p in np.round(bp, 6)} == orig    # every border vertex kept, none moved


def test_flat_plane_stays_flat():
    P, F = grid(80, wavy=False)
    r = S.simplify(P, F, 200)
    assert abs(len(r.faces) - 200) <= 6
    assert np.abs(r.positions[:, 2]).max() < 1e-6
    n = np.cross(r.positions[r.faces[:, 1]] - r.positions[r.faces[:, 0]],
                 r.positions[r.faces[:, 2]] - r.positions[r.faces[:, 0]])
    assert (n[:, 2] > 0).all()                     # no flipped triangles in the plane


def test_uv_seams_colours_and_materials():
    P, F, uv, col = uvsphere(128, 64)
    fm = (P[F].mean(1)[:, 2] > 0).astype(np.int32)
    r = S.simplify(P, F, 1500, colors=col, uvs=uv, face_materials=fm)
    n = len(r.positions)
    assert r.colors.shape == (n, 4) and r.uvs.shape == (n, 2) and r.face_materials.shape == (len(r.faces),)
    assert np.isfinite(r.colors).all() and np.isfinite(r.uvs).all()
    assert abs(len(r.faces) - 1500) <= 32
    assert edge_counts(welded_faces(r.positions, r.faces)) == (0, 0)   # seam welded: no cracks
    span = np.ptp(r.uvs[r.faces][:, :, 0], axis=1)
    assert span.max() < 0.5                       # no face stretches across the uv seam
    assert np.abs(r.colors[:, :3] - (0.5 + 0.5 * r.positions)).max() < 0.05   # colours follow their points
    cz = r.positions[r.faces].mean(1)[:, 2]
    assert not ((r.face_materials == 1) & (cz < -0.05)).any()
    assert not ((r.face_materials == 0) & (cz > 0.05)).any()
    assert set(np.unique(r.face_materials)) <= {0, 1}
    assert outward_flips(r.positions, r.faces) == 0


@pytest.mark.parametrize("case", ["empty", "one", "nan", "zero_target", "dupes", "soup", "loose", "fin", "bad_index"])
def test_degenerate_inputs(case):
    Pi, Fi = icosphere(3)
    if case == "empty":
        r = S.simplify(np.zeros((0, 3)), np.zeros((0, 3), int), 10)
        assert len(r.faces) == 0
    elif case == "one":
        r = S.simplify(np.eye(3), [[0, 1, 2]], 0)
        assert len(r.faces) == 1                  # a lone triangle never vanishes
    elif case == "nan":
        r = S.simplify(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [np.nan, 0, 0]]), [[0, 1, 2], [0, 1, 3]], 1)
        assert len(r.faces) == 1 and np.isfinite(r.positions).all()
    elif case == "zero_target":
        r = S.simplify(Pi, Fi, 0)
        assert 2 <= len(r.faces) <= 8 and np.isfinite(r.positions).all()
    elif case == "dupes":
        r = S.simplify(Pi, np.concatenate([Fi, Fi, Fi[:, ::-1]]), 200)
        assert abs(len(r.faces) - 200) <= 6 and r.info["dropped"] == 2 * len(Fi)
    elif case == "soup":                          # unwelded triangles (STL-like) get welded
        soupP = Pi[Fi].reshape(-1, 3)
        r = S.simplify(soupP, np.arange(len(soupP)).reshape(-1, 3), 200)
        assert abs(len(r.faces) - 200) <= 6 and edge_counts(r.faces) == (0, 0)
    elif case == "loose":                         # separate triangles: nothing to collapse
        tp = np.random.default_rng(0).random((300, 3)).astype(np.float32)
        r = S.simplify(tp, np.arange(300).reshape(-1, 3), 10)
        assert len(r.faces) == 100 and not r.info["reached"]
        rc = S.simplify(tp, np.arange(300).reshape(-1, 3), 10, mode="cluster")
        assert len(rc.faces) < 100
    elif case == "fin":                           # non-manifold edge
        Pn = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], float)
        r = S.simplify(Pn, [[0, 1, 2], [1, 0, 3], [0, 1, 4]], 1)
        assert len(r.faces) >= 1
    elif case == "bad_index":
        r = S.simplify(Pi, np.concatenate([Fi, [[0, 1, 99999], [-1, 2, 3]]]), 300)
        assert r.faces.max() < len(r.positions) and abs(len(r.faces) - 300) <= 8


def test_cluster_mode_fast_and_near_target():
    P, F, dist = torus(600, 400)              # 480,000 faces
    t0 = time.perf_counter()
    r = S.simplify(P, F, 10000, mode="cluster")
    dt = time.perf_counter() - t0
    assert dt < 8.0, dt
    assert abs(len(r.faces) - 10000) <= 0.05 * 10000
    d = dist(sample_surface(r.positions, r.faces, 20000))
    assert d.mean() / float(np.linalg.norm(P.max(0) - P.min(0))) < 2e-3


def test_qem_speed_200k():
    P, F, _ = torus(400, 250)                 # 200,000 faces
    t0 = time.perf_counter()
    r = S.simplify(P, F, 20000)
    dt = time.perf_counter() - t0
    assert abs(len(r.faces) - 20000) <= 400
    assert dt < 8.0, dt                       # ~0.7 s on an M4 Pro


def test_target_from_amount():
    assert S.target_from_amount(0.3, 1000) == 300
    assert S.target_from_amount(1.0, 1000) == 1000
    assert S.target_from_amount(5000, 1000) == 1000
    assert S.target_from_amount(250, 1000) == 250
    assert S.target_from_amount(0.0, 1000) == 4
    assert S.target_from_amount(float("nan"), 1000) == 1000


def test_optional_accelerator_is_used_and_checked(monkeypatch):
    P, F, _ = torus(560, 280)                 # 313,600 faces: over the accelerator threshold
    calls = []

    def fake_simplify(points, triangles, target_reduction=0.5, agg=7):
        calls.append(target_reduction)
        keep = int(round(len(triangles) * (1 - target_reduction)))
        return points, triangles[:keep]

    monkeypatch.setitem(sys.modules, "fast_simplification", types.SimpleNamespace(simplify=fake_simplify))
    monkeypatch.delenv("C3D_NO_ACCEL", raising=False)
    r = S.simplify(P, F, 30000, colors=np.ones((len(P), 4), np.float32))
    assert calls and r.info.get("backend") == "fast_simplification"
    assert len(r.faces) == 30000 and r.colors.shape == (len(r.positions), 4)

    def broken(points, triangles, target_reduction=0.5, agg=7):
        return points, np.full((10, 3), 10 ** 9)

    monkeypatch.setitem(sys.modules, "fast_simplification", types.SimpleNamespace(simplify=broken))
    r = S.simplify(P, F, 30000)
    assert r.info.get("backend") == "numpy" and abs(len(r.faces) - 30000) <= 600
    monkeypatch.setenv("C3D_NO_ACCEL", "1")
    calls.clear()
    monkeypatch.setitem(sys.modules, "fast_simplification", types.SimpleNamespace(simplify=fake_simplify))
    r = S.simplify(P, F, 30000)
    assert not calls and r.info.get("backend") == "numpy"


# ----------------------------------------------------------------------------- commands

def _scene_with(path, **objs):
    sc = Scene()
    for name, (kind, data) in objs.items():
        sc.add(Obj(name, kind, data))
    sc.save(path)
    return sc


def test_decimate_command_ratio_percent_and_count(c3d):
    P, F = icosphere(5)
    _scene_with(c3d.scene_path, rock=("mesh", Mesh(P, F, colors=np.ones((len(P), 4)))))
    ok, res = c3d("decimate rock 0.3")
    assert ok, res
    assert res[0]["message"] == "decimate rock: 20,480 -> 6,144 tris (30%)"
    assert res[0]["data"]["objects"]["rock"] == {"before": 20480, "after": 6144}
    ok, res = c3d("decimate rock 50%")
    assert ok and "6,144 -> 3,072 tris (50%)" in res[0]["message"]
    ok, res = c3d("decimate rock 1000")
    assert ok and "-> 1,000 tris" in res[0]["message"]
    m = c3d.load().objects["rock"].data
    assert m.n_faces == 1000 and m.colors is not None and len(m.colors) == m.n_verts
    ok, res = c3d("decimate rock 5000")
    assert ok and "no change" in res[0]["message"]
    ok, res = c3d("decimate 0.5")                 # object name left out: only one mesh
    assert ok and "decimate rock: 1,000 -> 500 tris" in res[0]["message"]


def test_decimate_all_cluster_keep_edges_and_points(c3d):
    P, F = icosphere(5)
    Pg, Fg = grid(80)
    pts = np.random.default_rng(0).random((5000, 3))
    _scene_with(c3d.scene_path, a=("mesh", Mesh(P, F)), b=("mesh", Mesh(Pg, Fg)),
                pts=("points", Points(pts)))
    ok, res = c3d("decimate all 0.5")
    assert ok, res
    msg = res[0]["message"]
    assert "decimate a: 20,480 -> 10,240 tris (50%)" in msg
    assert "decimate pts: 5,000 -> 2,500 points (50%, evenly spread)" in msg
    ok, res = c3d("decimate a 2000 --mode cluster")
    assert ok and "cluster" in res[0]["message"]
    assert abs(c3d.load().objects["a"].data.n_faces - 2000) <= 100
    ok, res = c3d("decimate b 1000 --keep-edges")
    assert ok, res
    ok, res = c3d("decimate b 900 keep_edges=true")
    assert ok, res


def test_decimate_errors_name_the_fix(c3d):
    P, F = icosphere(3)
    _scene_with(c3d.scene_path, rock=("mesh", Mesh(P, F)), rock2=("mesh", Mesh(P, F)))
    ok, res = c3d("decimate rok 0.3")
    assert not ok and "did you mean rock" in res[-1]["message"]
    ok, res = c3d("decimate rock 0.3 --mode fast")
    assert not ok and "collapse" in res[-1]["message"]
    ok, res = c3d("decimate rock lots")
    assert not ok and "not a number" in res[-1]["message"]
    ok, res = c3d("decimate rock -1")             # below zero: refused with what to type (review), never 0.1%
    assert not ok and "below zero" in res[-1]["message"] and "decimate rock 0.5" in res[-1]["message"]
    assert c3d.load().objects["rock"].data.n_faces == len(F)


def test_lowpoly_budget_and_flat_shading(c3d):
    P, F = icosphere(6)                       # 81,920 faces, 2 m across
    _scene_with(c3d.scene_path, rock=("mesh", Mesh(P, F)))
    ok, res = c3d("lowpoly rock")
    assert ok, res
    m = c3d.load().objects["rock"].data
    assert not m.smooth
    expect = int(min(max(2000 * 2.0, 300), 6000))
    assert abs(m.n_faces - expect) <= 0.03 * expect
    assert "flat shading" in res[0]["message"] and "low: 2000/m" in res[0]["message"]
    ok, res = c3d("lowpoly rock 300")
    assert ok and abs(c3d.load().objects["rock"].data.n_faces - 300) <= 8
    ok, res = c3d("lowpoly rock 5000 --preset high")
    assert ok and "already under" in res[0]["message"]
    from chimera3d.ops.decimate import lowpoly_budget
    assert lowpoly_budget(0.05, "low") == 300 and lowpoly_budget(100, "high") == 40000
    assert lowpoly_budget(1.5, "mid") == 6000


def test_decimate_splats_near_miss(c3d):
    rng = np.random.default_rng(0)
    n = 4000
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    sp = Splats(rng.random((n, 3)), np.full((n, 3), 0.01), q, rng.random((n, 3)), rng.random(n))
    _scene_with(c3d.scene_path, gs=("splats", sp))
    ok, res = c3d("decimate gs 1000")
    assert ok and "4,000 -> 1,000 splats" in res[0]["message"] and "x2.00 larger" in res[0]["message"]
    s2 = c3d.load().objects["gs"].data
    assert s2.n_splats == 1000 and np.allclose(s2.scales, 0.02, atol=1e-6)


# ----------------------------------------------------------------------------- review: adversarial cases

def _patch(n=101, size=1.0):
    """Open wavy terrain patch with 1/(n-1) spacing."""
    x = np.linspace(0, size, n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    P = np.stack([X, Y, 0.05 * np.sin(6 * X) * np.cos(5 * Y)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    return P, F.astype(np.int32)


@pytest.mark.parametrize("offset", [0.0, 5e4, 1e5])
def test_border_survives_far_from_the_origin(offset):
    """A 1 m patch with 1 cm edges at 50-100 km from the origin (georeferenced scans): float32
    still resolves it, so the noise weld must not glue its open border together."""
    P, F = _patch()
    Po = (P + [offset, offset, 0]).astype(np.float32)
    pr = S._prepare(Po, F)
    assert pr.dropped == 0 and len(pr.P) == len(P)
    r = S.simplify(Po, F, 2000)
    assert abs(len(r.faces) - 2000) <= 42
    nb, nm = edge_counts(r.faces)
    assert nm == 0 and nb >= 40                       # the outline is still an outline


@pytest.mark.parametrize("frac", [0.01, 0.1, 0.5])
def test_inconsistent_winding_still_decimates(frac):
    """Flipped faces (bad exports) are still manifold: they must not lock the mesh."""
    P, F = icosphere(5)
    rng = np.random.default_rng(3)
    F2 = F.copy()
    fl = rng.random(len(F)) < frac
    F2[fl] = F2[fl][:, ::-1]
    r = S.simplify(P, F2, 1000)
    assert abs(len(r.faces) - 1000) <= 22 and r.info["reached"]
    assert edge_counts(r.faces) == (0, 0)
    d = np.abs(np.linalg.norm(sample_surface(r.positions, r.faces), axis=1) - 1.0)
    assert d.max() < 1e-2 and d.mean() < 2e-3
    pa = r.positions.astype(np.float64)
    area = 0.5 * np.linalg.norm(np.cross(pa[r.faces[:, 1]] - pa[r.faces[:, 0]], pa[r.faces[:, 2]] - pa[r.faces[:, 0]]), axis=1)
    assert area.min() > 0
    # attributes still follow their points across flipped faces
    Pu, Fu, uv, col = uvsphere(64, 32)
    Fu2 = Fu.copy()
    fl = rng.random(len(Fu)) < frac
    Fu2[fl] = Fu2[fl][:, ::-1]
    r = S.simplify(Pu, Fu2, 800, colors=col, uvs=uv)
    assert abs(len(r.faces) - 800) <= 18
    assert np.abs(r.colors[:, :3] - (0.5 + 0.5 * r.positions)).max() < 0.06
    assert np.ptp(r.uvs[r.faces][:, :, 0], axis=1).max() < 0.5


def test_keep_edges_on_flipped_flat_grid_keeps_it_flat():
    """--keep-edges must not see a crease where a flat grid merely has flipped faces."""
    P, F = grid(60, wavy=False)
    F2 = F.copy()
    F2[::7] = F2[::7][:, ::-1]
    r = S.simplify(P, F2, 600, keep_edges=True)
    assert len(r.faces) <= 0.5 * len(F) and np.abs(r.positions[:, 2]).max() < 1e-6


def test_small_parts_survive_and_cluster_never_empties():
    P1, F1 = icosphere(4, 1.0)
    P2, F2 = icosphere(4, 0.01)
    P = np.concatenate([P1, P2 + np.float32(5.0)])
    F = np.concatenate([F1, F2 + len(P1)])
    r = S.simplify(P, F, 1000)
    assert len(r.faces) == 1000
    assert (r.positions[r.faces].mean(1)[:, 0] > 4).sum() >= 4         # the 1 cm ball is still there
    for t in (1, 4, 10):
        for Pm, Fm in (icosphere(3), grid(40)):
            assert len(S.simplify(Pm, Fm, t, mode="cluster").faces) >= 1


def test_decimate_message_names_dropped_duplicate_faces(c3d):
    P, F = icosphere(3)
    _scene_with(c3d.scene_path, rock=("mesh", Mesh(P, np.concatenate([F, F]))))
    ok, res = c3d("decimate rock 0.5")
    assert ok and "dropped 1,280 duplicate or broken faces" in res[0]["message"], res
    assert c3d.load().objects["rock"].data.n_faces == 1280


def test_accelerator_never_gets_bad_indices(monkeypatch):
    P, F, _ = torus(560, 280)
    calls = []

    def fake(points, triangles, target_reduction=0.5, agg=7):
        calls.append(1)
        return points, triangles[: int(len(triangles) * (1 - target_reduction))]

    monkeypatch.setitem(sys.modules, "fast_simplification", types.SimpleNamespace(simplify=fake))
    monkeypatch.delenv("C3D_NO_ACCEL", raising=False)
    bad = np.concatenate([F, [[0, 1, 10 ** 8]]])
    r = S.simplify(P, bad, 30000)
    assert not calls and r.info["backend"] == "numpy" and r.faces.max() < len(r.positions)


def test_decimate_point_proxy_mesh_keeps_an_even_share(c3d):
    """points-to-mesh output (one separate tiny triangle per point, the Mixxer bridge) can not
    be edge-collapsed; decimate keeps an evenly spread share of the triangles instead of
    reporting 'could not remove any' and pointing at cluster mode (which melts them)."""
    from chimera3d.ops.decimate import loose_faces
    from chimera3d.ops.points import points_to_triangles
    rng = np.random.default_rng(2)
    P = np.concatenate([rng.random((9000, 3)) * [0.5, 1, 1], rng.random((1000, 3)) * [0.5, 1, 1] + [0.5, 0, 0]])
    pos, faces, col = points_to_triangles(P, np.tile([0.1, 0.2, 0.3, 1.0], (len(P), 1)), 0.01)
    _scene_with(c3d.scene_path, cloud=("mesh", Mesh(pos, faces, colors=col, smooth=False)))
    m0 = c3d.load().objects["cloud"].data
    assert loose_faces(m0).all()
    ok, res = c3d("decimate cloud 0.2")
    assert ok and "10,000 -> 2,000 tris" in res[0]["message"] and "evenly spread" in res[0]["message"], res
    m = c3d.load().objects["cloud"].data
    assert m.n_faces == 2000 and m.n_verts == 6000 and np.allclose(m.colors, [0.1, 0.2, 0.3, 1.0])
    assert loose_faces(m).all()                               # still separate triangles, same shape
    e = np.linalg.norm(m.positions[m.faces[:, 1]] - m.positions[m.faces[:, 0]], axis=1)
    assert np.allclose(e, 0.01, atol=1e-6)
    left = (m.positions[m.faces].mean(1)[:, 0] < 0.5).mean()
    assert 0.35 < left < 0.65                                 # evened out, not 90/10
    # a normal (welded) mesh is never taken for loose triangles
    Pw, Fw = icosphere(3)
    assert not loose_faces(Mesh(Pw, Fw)).any()


def test_splat_tune_prune_on_points_without_colours_says_so(c3d):
    _scene_with(c3d.scene_path, pts=("points", Points(np.random.default_rng(0).random((300, 3)))))
    ok, res = c3d("splat-tune pts --prune 0.5")
    assert ok and "no pruning (no colours" in res[0]["message"]


# ----------------------------------------------------------------------------- phase 3: decided items, review

@pytest.mark.parametrize("word", ["medium", "med", "mid", "MEDIUM"])
def test_lowpoly_preset_synonyms(c3d, word):
    """K21: --preset medium / med mean mid (a word typed as the budget too: 'lowpoly rock medium')."""
    P, F = icosphere(5)                              # 20,480 faces, 2 m across: mid = 4000/m -> 8,000
    _scene_with(c3d.scene_path, rock=("mesh", Mesh(P, F)))
    ok, res = c3d(f"lowpoly rock --preset {word}")
    assert ok and "mid: 4000/m" in res[0]["message"] and "read" not in res[0]["message"], res
    _scene_with(c3d.scene_path, rock=("mesh", Mesh(P, F)))
    ok, res = c3d(f"lowpoly rock {word}")
    assert ok and "mid: 4000/m" in res[0]["message"], res


def test_decimate_all_with_a_count_shares_it(c3d):
    """K22: 'decimate all 5000' with several meshes is 5,000 in total, shared by their triangles; --each keeps
    the old meaning; a share and a single object are unchanged."""
    P, F = icosphere(5)                              # 20,480
    P2, F2 = icosphere(4)                            # 5,120
    _scene_with(c3d.scene_path, big=("mesh", Mesh(P, F)), small=("mesh", Mesh(P2 + [3, 0, 0], F2)))
    ok, res = c3d("decimate all 5000")
    assert ok, res
    msg = res[0]["message"]
    sc = c3d.load()
    nb, ns = sc.objects["big"].data.n_faces, sc.objects["small"].data.n_faces
    assert nb == 4000 and ns == 1000 and "5,000 tris in all" in msg and "big 4,000, small 1,000" in msg
    assert "--each" in msg
    _scene_with(c3d.scene_path, big=("mesh", Mesh(P, F)), small=("mesh", Mesh(P2 + [3, 0, 0], F2)))
    ok, res = c3d("decimate all 3000 --each")
    sc = c3d.load()
    assert ok and sc.objects["big"].data.n_faces == 3000 and sc.objects["small"].data.n_faces == 3000
    assert "in all" not in res[0]["message"]
    _scene_with(c3d.scene_path, big=("mesh", Mesh(P, F)), small=("mesh", Mesh(P2 + [3, 0, 0], F2)))
    ok, res = c3d("decimate all 0.5")
    sc = c3d.load()
    assert ok and sc.objects["big"].data.n_faces == 10240 and sc.objects["small"].data.n_faces == 2560
    from chimera3d.ops.decimate import split_count
    assert split_count(5000, [20480, 5120]) == [4000, 1000] and sum(split_count(7, [3, 3, 3])) == 7
    assert split_count(10 ** 6, [5, 7]) == [5, 7]


@pytest.mark.parametrize("tris", ["auto", "default"])
def test_lowpoly_auto_is_the_preset_budget_and_recipe_lowpoly_works_without_a_count(c3d, tris):
    """review: 'recipe lowpoly <file>' failed in its documented default form: tris=auto reached lowpoly as the
    text 'auto' ('tris: 'auto' is not a number')."""
    P, F = icosphere(5)
    _scene_with(c3d.scene_path, rock=("mesh", Mesh(P, F)))
    ok, res = c3d(f"lowpoly rock {tris}")
    assert ok and "low: 2000/m" in res[0]["message"], res
    _scene_with(c3d.scene_path, rock=("mesh", Mesh(P, F)))
    ok, res = c3d("recipe lowpoly rock")
    assert ok, res[-1]["message"]
    assert "lowpoly rock: 20,480 -> 4,000 tris" in res[-1]["message"]           # 2,000 per metre x 2 m
    assert any(f.endswith("rock__lowpoly.glb") for f in res[-1]["files"])
    assert not c3d.load().objects["rock"].data.smooth


@pytest.mark.parametrize("line,tip", [("decimate rock -50%", "decimate rock 50%"),
                                      ("decimate rock -30%", "decimate rock 70%"),
                                      ("decimate rock -0.3", "decimate rock 30%"),
                                      ("decimate rock -5000", "decimate rock 5000"),
                                      ("decimate rock 0", "decimate rock 0.3"),
                                      ("lowpoly rock -2000", "lowpoly rock 2000"),
                                      ("decimate all -50%", "decimate all 50%")])
def test_negative_amounts_are_refused_with_what_to_type(c3d, line, tip):
    """review: 'decimate rock -50%' kept 0.21% of the triangles."""
    P, F = icosphere(4)
    _scene_with(c3d.scene_path, rock=("mesh", Mesh(P, F)), rock2=("mesh", Mesh(P + [3, 0, 0], F)))
    ok, res = c3d(line)
    assert not ok and tip in res[-1]["message"], res[-1]["message"]
    assert c3d.load().objects["rock"].data.n_faces == len(F)


@pytest.mark.parametrize("words", ["20k tris", "20k polys", "20000 polygons", "20,000 triangles", "20 k faces",
                                   "20000 polygon"])
def test_count_words_after_a_count(c3d, words):
    """review: '20k tris' / '20k polys' failed ('give one number'), 'polygons' was unknown."""
    P, F = icosphere(6)                              # 81,920
    _scene_with(c3d.scene_path, rock=("mesh", Mesh(P, F)))
    ok, res = c3d(f"decimate rock {words}")
    assert ok and "-> 20,000 tris" in res[0]["message"], res
    _scene_with(c3d.scene_path, rock=("mesh", Mesh(P, F)))
    ok, res = c3d("lowpoly rock 2k tris")
    assert ok and "budget 2,000" in res[0]["message"], res


def test_qem_memory_per_triangle():
    """review: decimate peaked at ~2.2 KB per input triangle (1M tris: 2.3 GB; 2M: 4.2 GB). The per-edge costs
    are computed in chunks and each pass frees the last one's arrays first: about half."""
    import tracemalloc
    P, F = icosphere(6)                              # 81,920 faces
    P = P * (1 + 0.02 * np.random.default_rng(0).random((len(P), 1)).astype(np.float32))
    tracemalloc.start()
    try:
        r = S.simplify(P, F, len(F) // 10, accelerate=False)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(r.faces) <= len(F) // 10 * 1.02 + 2
    assert peak / len(F) < 1100, f"{peak / len(F):.0f} bytes per triangle"      # (was ~1,300 traced)


def test_huge_meshes_are_clustered_before_collapse(c3d, monkeypatch):
    """Past COLLAPSE_MAX triangles edge collapse would need too much memory: grid clustering takes the mesh
    down to it first (and the line says so); --keep-edges is refused there with what to type."""
    monkeypatch.setattr(S, "COLLAPSE_MAX", 8000)
    P, F = icosphere(5)                              # 20,480 > 8,000
    r = S.simplify(P, F, 2000, accelerate=False)
    assert r.info.get("pre_cluster") and abs(len(r.faces) - 2000) <= 40
    assert outward_flips(r.positions, r.faces) < 0.01 * len(r.faces)
    _scene_with(c3d.scene_path, rock=("mesh", Mesh(P, F)))
    ok, res = c3d("decimate rock 2000")
    assert ok and "clustered to" in res[0]["message"] and "over 8,000" in res[0]["message"], res
    _scene_with(c3d.scene_path, rock=("mesh", Mesh(P, F)))
    ok, res = c3d("decimate rock 2000 --keep-edges")
    assert not ok and "--mode cluster" in res[-1]["message"]
    r = S.simplify(P, F, 15000, accelerate=False)    # a target past the limit: clustered only, near it
    assert r.info.get("pre_cluster") and 15000 <= len(r.faces) <= 15000 * 1.1


def _seam_locked_ball(tmp_path):
    """A ball whose every triangle has its own vertices and its own UVs (a generator's thousands of tiny UV
    islands, in the extreme): every edge is a texture seam, so edge collapse can not take any of it."""
    from chimera3d import run
    from chimera3d.scene import Mesh, Obj, Scene
    path = str(tmp_path / "seams.c3d")
    run("add sphere ball 1 --segments 32", scene=path)
    sc = Scene.load(path)
    m = sc.objects["ball"].data
    f = np.asarray(m.faces, np.int64)
    p = np.asarray(m.positions)[f].reshape(-1, 3).astype(np.float32)
    uv = np.random.default_rng(3).random((len(p), 2)).astype(np.float32)
    sc.objects["ball"].data = Mesh(positions=p, faces=np.arange(len(p), dtype=np.int32).reshape(-1, 3), uvs=uv)
    sc.save(path)
    return path, len(f)


def test_decimate_clusters_the_rest_when_seams_lock_it(tmp_path):
    from chimera3d import run
    from chimera3d.scene import Scene
    path, n = _seam_locked_ball(tmp_path)
    ok, res = run("decimate ball 200", scene=path)
    msg = res[-1]["message"]
    assert ok and "edge collapse stopped at" in msg and "so the rest was clustered" in msg, msg
    assert Scene.load(path).objects["ball"].data.n_faces <= 204
    path2, _ = _seam_locked_ball(tmp_path / "again" if (tmp_path / "again").mkdir() is None else tmp_path)
    ok, res = run("decimate ball 200 --mode collapse", scene=path2)          # a --mode typed out is kept to
    msg = res[-1]["message"]
    assert ok and "clustered" not in msg and ("could not remove any" in msg or "stopped above" in msg), msg
    assert Scene.load(path2).objects["ball"].data.n_faces > 204


def test_lowpoly_clusters_the_rest_when_seams_lock_it(tmp_path):
    from chimera3d import run
    from chimera3d.scene import Scene
    path, n = _seam_locked_ball(tmp_path)
    ok, res = run("lowpoly ball 150", scene=path)
    assert ok and "so the rest was clustered" in res[-1]["message"], res[-1]["message"]
    m = Scene.load(path).objects["ball"].data
    assert m.n_faces <= 153 and not m.smooth


# ----------------------------------------------------------------------------- bone influences (rig.py, R5)

import rigkit                       # noqa: E402  (tests/rigkit.py: rigged glTF files; pytest puts tests/ on the path)


def _median_edge(P, F):
    P = np.asarray(P, np.float64)
    return float(np.median(np.linalg.norm(P[F[:, 1]] - P[F[:, 0]], axis=1)))


@pytest.mark.parametrize("mode", ["collapse", "cluster"])
def test_keep_source_names_an_input_vertex_near_each_output_vertex(mode):
    P, F = icosphere(5)
    r = S.simplify(P, F, len(F) // 4, mode=mode, keep_source=True)
    assert r.source is not None and r.source.shape == (len(r.positions),)
    assert r.source.min() >= 0 and r.source.max() < len(P)
    d = np.linalg.norm(r.positions - P[r.source], axis=1)
    assert d.max() < 3 * _median_edge(P, F), d.max() / _median_edge(P, F)
    assert S.simplify(P, F, len(F) // 4, mode=mode).source is None            # (only when asked)


def test_keep_source_through_cluster_then_collapse_and_never_the_accelerator(monkeypatch):
    P, F = icosphere(5)
    monkeypatch.setattr(S, "COLLAPSE_MAX", 4000)
    monkeypatch.setattr(S, "_accelerated", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no accelerator")))
    r = S.simplify(P, F, 2000, keep_source=True)
    assert r.info.get("pre_cluster") and len(r.faces) <= 2000 * 1.02 + 2
    d = np.linalg.norm(r.positions - P[r.source], axis=1)
    assert d.max() < 6 * _median_edge(P, F)
    same = S.simplify(P, F, len(F) + 5, keep_source=True)                    # (nothing to do: each vertex itself)
    assert np.array_equal(same.source, np.arange(len(P)))


def test_decimate_keeps_a_rig_through_its_survivors(tmp_path, c3d):
    src = rigkit.rigged_glb(tmp_path / "r.glb", rings=40, seg=24)
    assert c3d(f"import {src} character")[0]
    before = c3d.load().objects["character"].data
    ok, res = c3d(f"decimate character 0.25; export {tmp_path / 'o.glb'}")
    assert ok and "; skeleton and 2 animations kept" in res[0]["message"], res[0]["message"]
    sc = c3d.load()
    o = sc.objects["character"]
    m = o.data
    assert sc.rig_of(o) is not None and m.n_faces <= 0.25 * before.n_faces + 2
    rows = {tuple(r) for r in np.hstack([before.joints, before.weights])}
    assert all(tuple(r) in rows for r in np.hstack([m.joints, m.weights]))        # (every row an original's)
    assert int(m.joints.max()) < 3 and np.allclose(m.weights.sum(axis=1), 1.0, atol=1e-6)
    doc, _ = rigkit.read(tmp_path / "o.glb")
    assert len(doc["skins"]) == 1 and len(doc["animations"]) == 2
    from chimera3d.io import load_file
    back = load_file(str(tmp_path / "o.glb"))
    assert np.abs(back.objects["body"].data.positions - sc.world_positions64(o)).max() < 1e-5   # (its file's name)
    ok, res = c3d("lowpoly character 200")
    assert ok and res[-1]["message"].endswith("; skeleton and 2 animations kept"), res[-1]["message"]


def test_survivors_never_take_the_bones_of_a_part_close_by():
    # two tubes 1 mm apart, each on its own bone: a survivor keeps its own tube's bone (the nearest vertex of the
    # other tube may be closer than one of its own after a collapse)
    n, seg = 30, 16
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    rings = []
    for x0 in (0.0, 0.201):
        for i in range(n):
            rings.append(np.stack([x0 + 0.1 * np.cos(a), 0.1 * np.sin(a), np.full(seg, i / (n - 1))], 1))
    P = np.concatenate(rings)
    F = []
    for t in range(2):
        for i in range(n - 1):
            for k in range(seg):
                p, q = t * n * seg + i * seg + k, t * n * seg + i * seg + (k + 1) % seg
                F += [[p, q, p + seg], [q, q + seg, p + seg]]
    F = np.array(F)
    tube = np.repeat([0, 1], n * seg)
    J = np.zeros((len(P), 4), np.uint16)
    J[:, 0] = tube
    m = Mesh(positions=P, faces=F, joints=J, weights=np.tile([[1.0, 0, 0, 0]], (len(P), 1)))
    out, _ = S.simplify_mesh(m, len(F) // 6)
    side = (out.positions[:, 0] > 0.1).astype(int)          # (which tube each output vertex is on)
    assert np.array_equal(out.joints[:, 0], side)


def test_a_split_seam_keeps_each_sides_bones():
    # A1: a tube of two rigid pieces whose rings at z 0.5 lie on one spot, the upper piece's on bone 1 and the lower's
    # on bone 0 (no uvs to tell them apart): welding by position gave both rings one side's bones
    n, seg = 21, 12
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    P = np.concatenate([np.stack([0.1 * np.cos(a), 0.1 * np.sin(a), np.full(seg, i / (n - 1))], 1) for i in range(n)])
    F = np.array([f for i in range(n - 1) for k in range(seg) for f in
                  ([i * seg + k, i * seg + (k + 1) % seg, (i + 1) * seg + k],
                   [i * seg + (k + 1) % seg, (i + 1) * seg + (k + 1) % seg, (i + 1) * seg + k])])
    mid = 10 * seg
    P = np.concatenate([P, P[mid:mid + seg]])                   # (the upper piece's own ring on the same spot)
    up = F.min(axis=1) >= mid
    twin = np.arange(len(P))
    twin[mid:mid + seg] = n * seg + np.arange(seg)
    F[up] = twin[F[up]]
    J = np.zeros((len(P), 4), np.uint16)
    J[np.unique(F[up]), 0] = 1
    m = Mesh(positions=P, faces=F, joints=J, weights=np.tile([[1.0, 0, 0, 0]], (len(P), 1)))
    assert len(np.unique(S.bone_groups(m.joints, m.weights))) == 2
    for mode in ("collapse", "cluster"):
        for target in (len(F) // 2, len(F) // 5):
            out, _ = S.simplify_mesh(m, target, mode=mode)
            jf = out.joints[:, 0][out.faces]
            assert out.n_faces <= target + 2 and not (jf != jf[:, :1]).any(), mode   # (no face on both pieces)
            if mode == "collapse":                       # (and each on its own side: clustering moves the points)
                zc = out.positions[out.faces][:, :, 2].mean(axis=1)
                assert (jf[:, 0] == (zc > 0.5)).all()


def test_recipe_lowpoly_keeps_the_skeleton_in_its_file(tmp_path, c3d):
    src = rigkit.rigged_glb(tmp_path / "r.glb", rings=40, seg=24)
    ok, res = c3d(f"import {src} character; recipe lowpoly character tris=300")
    assert ok, res[-1]["message"]
    out = [f for r in res for f in (r.get("files") or []) if f.endswith(".glb")][0]
    doc, _ = rigkit.read(out)
    assert len(doc["skins"]) == 1 and [a["name"] for a in doc["animations"]] == ["walk", "idle"]

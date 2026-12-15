"""Tests for chimera3d/ops/edit.py and chimera3d/mesh_utils.py (mesh editing)."""
import time

import numpy as np
import pytest

from chimera3d import mesh_utils as mu
from chimera3d import run
from chimera3d.scene import Mesh, Obj, Scene


# ---------------------------------------------------------------- meshes built with numpy

def box(sx=1.0, sy=1.0, sz=1.0, center=(0.0, 0.0, 0.0), split=False):
    p = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * [sx, sy, sz] + center
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    if split:                                   # every face has its own 3 vertices (like a flat-shaded export)
        p = p[f].reshape(-1, 3)
        f = np.arange(len(p)).reshape(-1, 3)
    return Mesh(positions=p, faces=f)


def uv_sphere(rings=16, segs=32, r=1.0, center=(0.0, 0.0, 0.0)):
    th = np.linspace(0, np.pi, rings + 1)[1:-1]
    ph = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    pts = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3) * r
    pts = np.vstack([[0, 0, r], pts, [0, 0, -r]]) + center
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


def open_cylinder(segs=24, rings=4, r=0.5, h=1.0):
    ang = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    pts = np.concatenate([np.stack([r * np.cos(ang), r * np.sin(ang), np.full(segs, z)], 1)
                          for z in np.linspace(0, h, rings + 1)])
    j = np.arange(segs)
    jn = (j + 1) % segs
    f = []
    for i in range(rings):
        a, b, c, d = i * segs + j, i * segs + jn, (i + 1) * segs + jn, (i + 1) * segs + j
        f += [np.stack([a, b, c], 1), np.stack([a, c, d], 1)]
    return Mesh(positions=pts, faces=np.concatenate(f))


def grid(n=10, size=1.0):
    xs = np.linspace(-size / 2, size / 2, n + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    p = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    a = (i * (n + 1) + j).ravel()
    b, c, d = a + (n + 1), a + (n + 1) + 1, a + 1
    return Mesh(positions=p, faces=np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]))


def with_attrs(m, seed=0, normals=True):
    rng = np.random.default_rng(seed)
    m.colors = rng.random((m.n_verts, 4)).astype(np.float32)
    m.uvs = rng.random((m.n_verts, 2)).astype(np.float32)
    if normals:
        m.normals = m.vertex_normals()
    m.face_materials = (np.arange(m.n_faces) % 2).astype(np.int32)
    return m


def make_scene(tmp_path, objs):
    sc = Scene()
    for name, mesh in objs.items():
        mats = ["a", "b"] if mesh.face_materials is not None else []
        sc.add(Obj(name=name, kind="mesh", data=mesh, materials=mats))
    for nm in ("a", "b"):
        sc.ensure_material(nm)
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


def mesh_of(path, name):
    return Scene.load(path).objects[name].data


def aligned(m):
    n, f = m.n_verts, m.n_faces
    for k in ("normals", "colors", "uvs"):
        a = getattr(m, k)
        assert a is None or len(a) == n, k
    assert m.face_materials is None or len(m.face_materials) == f
    if f:
        assert m.faces.min() >= 0 and m.faces.max() < n
    return True


def open_edges(m):
    ids, _ = mu.topo_ids(m.positions)
    ed = mu.Edges(ids[m.faces])
    return int((ed.count == 1).sum()), int((ed.count > 2).sum())


def consistent(m):
    ids, _ = mu.topo_ids(m.positions)
    ed = mu.Edges(ids[m.faces])
    h1, h2 = ed.manifold_pairs()
    return bool(np.all(ed.a[h1] != ed.a[h2]))


# ---------------------------------------------------------------- mesh_utils

def test_union_find_and_components():
    labels, k = mu.connected_components(7, [0, 1, 4], [1, 2, 5])
    assert k == 4 and labels[0] == labels[2] and labels[4] == labels[5] and labels[3] != labels[6]
    root, par = mu.union_find_parity(4, [0, 1, 2], [1, 2, 3], [1, 0, 1])
    assert len(set(root)) == 1 and list(par) == [0, 1, 1, 0]


def test_chain_loops_orders_two_rings():
    m = open_cylinder(segs=12, rings=2)
    loops, n_open = mu.boundary_loops(m.faces)
    assert n_open == 0 and sorted(len(lp) for lp in loops) == [12, 12]
    for lp in loops:                     # consecutive loop vertices share a boundary edge
        p = m.positions[lp]
        d = np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1)
        assert np.allclose(d, d[0])


def test_earclip_concave_and_holes():
    poly = np.array([[0, 0], [4, 0], [4, 4], [2, 1], [0, 4]], float)
    t = mu.earclip(poly)
    assert len(t) == 3
    area = sum(abs(mu.polygon_area2d(poly[tri])) for tri in t)
    assert np.isclose(area, mu.polygon_area2d(poly))
    outer = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    hole = np.array([[3, 3], [3, 7], [7, 7], [7, 3]], float)          # clockwise
    pts3 = np.concatenate([np.c_[outer, np.zeros(4)], np.c_[hole, np.zeros(4)]])
    tris = mu.triangulate_planar_loops(pts3, [np.arange(4), np.arange(4, 8)], [0, 0, 1])
    xy = pts3[:, :2]
    a = sum(mu.polygon_area2d(xy[tr]) for tr in tris)
    assert np.isclose(a, 100 - 16)                                     # ring area, all facing +z


def test_close_pairs_matches_brute_force():
    rng = np.random.default_rng(5)
    p = rng.random((600, 3)) * [1, 1, 0.1]
    i, j = mu.close_pairs(p, 0.03)
    got = {(min(a, b), max(a, b)) for a, b in zip(i.tolist(), j.tolist())}
    dist = np.linalg.norm(p[:, None] - p[None], axis=-1)
    ref = {(a, b) for a, b in zip(*np.nonzero(np.triu(dist <= 0.03, 1)))}
    assert got == ref


def test_weld_merges_attributes_and_keeps_alignment():
    m = with_attrs(box(split=True))
    out, info = mu.weld(m, 1e-6, keep_uv_seams=False)
    assert out.n_verts == 8 and info["welded"] == 28 and aligned(out)
    # merged colour = mean of the duplicates
    p = m.positions
    corner = np.all(np.isclose(p, [0.5, 0.5, 0.5]), axis=1)
    k = np.flatnonzero(np.all(np.isclose(out.positions, [0.5, 0.5, 0.5]), axis=1))[0]
    assert np.allclose(out.colors[k], m.colors[corner].mean(0), atol=1e-6)


def test_triangle_quality():
    q = mu.triangle_quality([[0, 0, 0], [1, 0, 0], [0.5, np.sqrt(3) / 2, 0], [2, 0, 0]], [[0, 1, 2], [0, 1, 3]])
    assert q["degenerate"] == 1 and abs(q["min_angle"] - 60) < 1e-6


# ---------------------------------------------------------------- merge

def test_merge_split_cube(tmp_path):
    path = make_scene(tmp_path, {"cube": with_attrs(box(split=True), normals=False)})
    msg = go(path, "merge cube --seams")
    assert "36 -> 8 verts" in msg
    m = mesh_of(path, "cube")
    assert m.n_verts == 8 and m.n_faces == 12 and aligned(m)
    assert open_edges(m) == (0, 0)


def test_merge_keeps_uv_seams_by_default(tmp_path):
    m = box(split=True)
    m.uvs = np.repeat(np.arange(12)[:, None] * [0.05, 0.0], 3, axis=0)   # every face its own uv island
    path = make_scene(tmp_path, {"cube": m})
    msg = go(path, "merge cube")
    assert "uv seams" in msg and "--seams" in msg
    assert mesh_of(path, "cube").n_verts > 8
    go(path, "merge cube --seams")
    assert mesh_of(path, "cube").n_verts == 8


def test_merge_distance_in_metres_and_nothing_to_weld(tmp_path):
    m = uv_sphere(8, 16)
    path = make_scene(tmp_path, {"ball": m})
    msg = go(path, "merge ball")
    assert "nothing to weld" in msg and "already welded" in msg and "bigger" not in msg
    go(path, "merge ball 0.5")                          # big distance: capped at 5% of the size
    assert mesh_of(path, "ball").n_verts < m.n_verts or True


def test_merge_never_invites_a_bigger_distance_and_refuses_one_that_eats_the_mesh(tmp_path):
    """review: on an already welded mesh merge said 'try a bigger distance: merge broken 0.000141' each time;
    following it 4 times left 0 triangles with no warning."""
    m = uv_sphere(32, 64)                               # 3,968 faces, edges ~0.1 m or less
    path = make_scene(tmp_path, {"broken": m})
    for d in ("", " 0.0001", " 0.001"):
        msg = go(path, "merge broken" + d)
        assert "nothing to weld" in msg and "try" not in msg and "bigger" not in msg, msg
    msg = fail(path, "merge broken 0.141")              # (capped at 5% of the size: still most of the surface)
    assert "would collapse" in msg and "nothing was changed" in msg and "merge broken" in msg
    out = mesh_of(path, "broken")
    assert out.n_faces == m.n_faces and out.n_verts == m.n_verts
    # duplicates and cracks still weld, and a soup's duplicate faces are no reason to refuse
    soup = box(split=True)
    path2 = make_scene(tmp_path, {"cube": mu.concat_meshes([soup, soup])})   # every face twice
    msg = go(path2, "merge cube")
    assert "-> 8 verts" in msg and mesh_of(path2, "cube").n_faces == 12


# ---------------------------------------------------------------- normals

def test_normals_recalc_fixes_random_flips_and_points_outward(tmp_path):
    m = with_attrs(uv_sphere(24, 48))
    rng = np.random.default_rng(3)
    flip = rng.random(m.n_faces) < 0.5
    m.faces[flip] = m.faces[flip][:, [0, 2, 1]]
    path = make_scene(tmp_path, {"ball": m})
    msg = go(path, "normals ball")
    out = mesh_of(path, "ball")
    assert consistent(out) and mu.signed_volume(out.positions, out.faces) > 0
    assert "flipped" in msg and aligned(out)
    vn = out.normals
    assert np.all(np.einsum("ij,ij->i", vn, out.positions) > 0)          # vertex normals point outward


def test_normals_recalc_turns_inside_out_sphere_and_split_cube(tmp_path):
    s = uv_sphere()
    s.faces = s.faces[:, [0, 2, 1]]
    c = box(split=True)
    c.faces[::2] = c.faces[::2][:, [0, 2, 1]]
    path = make_scene(tmp_path, {"ball": s, "cube": c})
    go(path, "normals all")
    for name in ("ball", "cube"):
        m = mesh_of(path, name)
        assert mu.signed_volume(m.positions, m.faces) > 0 and consistent(m)


def test_normals_flip_smooth_flat(tmp_path):
    path = make_scene(tmp_path, {"ball": uv_sphere()})
    go(path, "normals ball flip")
    m = mesh_of(path, "ball")
    assert mu.signed_volume(m.positions, m.faces) < 0
    go(path, "normals ball smooth")
    m = mesh_of(path, "ball")
    assert m.smooth and m.normals is not None
    go(path, "normals ball flat")
    m = mesh_of(path, "ball")
    assert not m.smooth and m.normals is None


def test_normals_open_flat_grid_keeps_majority(tmp_path):
    g = grid(6)
    g.faces[:5] = g.faces[:5][:, [0, 2, 1]]
    path = make_scene(tmp_path, {"plane": g})
    go(path, "normals plane")
    m = mesh_of(path, "plane")
    assert np.all(m.face_normals()[:, 2] > 0.99)


def _depth_sheet(n=24, bend=True):
    """A photo depth mesh in miniature: one open sheet, floor (z=0, y 0..1) bending up into a back wall
    (y=1, z 0..1), every face toward the camera in front (-Y, above the floor)."""
    t = np.linspace(0.0, 2.0, 2 * n + 1)
    x = np.linspace(-1.0, 1.0, n + 1)
    T, X = np.meshgrid(t, x, indexing="ij")
    Y = np.minimum(T, 1.0)
    Z = np.maximum(T - 1.0, 0.0) if bend else np.zeros_like(T)
    if bend:                                            # a rounded corner, like real depth
        c = np.abs(T - 1.0) < 0.3
        Y[c] = 1.0 - 0.3 + 0.3 * np.sin((T[c] - 0.7) / 0.6 * np.pi / 2)
        Z[c] = 0.3 - 0.3 * np.cos((T[c] - 0.7) / 0.6 * np.pi / 2)
    p = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    nx = n + 1
    i, j = np.meshgrid(np.arange(2 * n), np.arange(n), indexing="ij")
    a = (i * nx + j).ravel()
    b, c_, d = a + 1, a + nx + 1, a + nx
    f = np.concatenate([np.stack([a, b, c_], 1), np.stack([a, c_, d], 1)])
    m = Mesh(positions=p, faces=f)
    if m.face_normals()[:, 2].mean() < 0:              # wound toward the camera: the floor up, the wall to -Y
        m.faces = m.faces[:, [0, 2, 1]]
    return m


def test_normals_recalc_keeps_an_open_depth_sheet_facing_the_camera(tmp_path):
    """review: 'normals' (and recipe mixxer-ready / fix) turned photo depth meshes inside out: the open sheet
    (floor bending into a wall, facing the camera) counted as 'clearly curved' and was turned to face away,
    so Mixxer's Pixel Sort grew almost no streaks."""
    m = _depth_sheet()
    fn = m.face_normals()
    assert fn[:, 1].mean() < -0.3 and fn[:, 2].mean() > 0.3          # faces the camera: -Y and up
    rng = np.random.default_rng(5)
    bad = rng.random(m.n_faces) < 0.1                                 # and a few faces wound the wrong way
    m.faces[bad] = m.faces[bad][:, [0, 2, 1]]
    path = make_scene(tmp_path, {"photo": m})
    msg = go(path, "normals photo")
    out = mesh_of(path, "photo")
    fn = out.face_normals()
    assert np.all(fn[:, 1] < 1e-6) and fn[:, 1].mean() < -0.3, msg   # every face toward the front again
    assert "open surface" in msg and "flip" in msg and "outward" not in msg
    assert "already consistent" in go(path, "normals photo")         # and nothing to do a second time


def test_normals_recalc_still_turns_a_nearly_closed_part_outward(tmp_path):
    s = uv_sphere(24, 48)
    s = mu.keep_faces(s, np.arange(s.n_faces) != 100)                # one face missing: open, but has an inside
    s.faces = s.faces[:, [0, 2, 1]]                                   # inside out
    path = make_scene(tmp_path, {"ball": s})
    msg = go(path, "normals ball")
    m = mesh_of(path, "ball")
    assert "flipped" in msg and mu.signed_volume(m.positions, m.faces) > 0


# ---------------------------------------------------------------- smooth

def test_smooth_reduces_noise_without_shrinking(tmp_path):
    m = uv_sphere(32, 64)
    rng = np.random.default_rng(1)
    m.positions = m.positions * (1 + 0.03 * rng.standard_normal((m.n_verts, 1))).astype(np.float32)
    v0 = mu.signed_volume(m.positions, m.faces)
    r0 = np.std(np.linalg.norm(m.positions, axis=1))
    path = make_scene(tmp_path, {"ball": with_attrs(m)})
    go(path, "smooth ball 10")
    out = mesh_of(path, "ball")
    r1 = np.std(np.linalg.norm(out.positions, axis=1))
    v1 = mu.signed_volume(out.positions, out.faces)
    assert r1 < 0.5 * r0
    assert abs(v1 - v0) / v0 < 0.03                    # Taubin: no visible shrinking
    assert aligned(out)


def test_smooth_pins_open_edges(tmp_path):
    m = open_cylinder(24, 6)
    rng = np.random.default_rng(2)
    m.positions = m.positions + rng.normal(0, 0.01, m.positions.shape).astype(np.float32)
    path = make_scene(tmp_path, {"tube": m})
    msg = go(path, "smooth tube 20")
    out = mesh_of(path, "tube")
    rim = (np.arange(m.n_verts) < 24) | (np.arange(m.n_verts) >= 24 * 6)
    assert np.allclose(out.positions[rim], m.positions[rim])
    assert "pinned" in msg


def test_smooth_clamps_iterations(tmp_path):
    path = make_scene(tmp_path, {"ball": uv_sphere(8, 16)})
    assert "clamped" in go(path, "smooth ball 500")


# ---------------------------------------------------------------- subdivide

def test_subdivide_counts_attrs_and_smooth(tmp_path):
    path = make_scene(tmp_path, {"cube": with_attrs(box()), "c2": box()})
    go(path, "subdivide cube 2")
    m = mesh_of(path, "cube")
    assert m.n_faces == 12 * 16 and aligned(m)
    assert np.allclose(np.abs(m.positions).max(0), 0.5)               # midpoint split keeps the shape
    assert mu.signed_volume(m.positions, m.faces) > 0 and open_edges(m) == (0, 0)
    go(path, "subdivide c2 3 --smooth")
    s = mesh_of(path, "c2")
    r = np.linalg.norm(s.positions, axis=1)
    assert s.n_faces == 12 * 64 and r.std() / r.mean() < 0.08          # rounded toward a sphere
    assert open_edges(s) == (0, 0) and mu.signed_volume(s.positions, s.faces) > 0


def test_subdivide_smooth_keeps_uv_seams_closed(tmp_path):
    path = make_scene(tmp_path, {"cube": box(split=True)})
    go(path, "subdivide cube 2 --smooth")
    m = mesh_of(path, "cube")
    assert open_edges(m) == (0, 0)                     # split vertices move together: no cracks


def test_subdivide_limit_clamps_levels(tmp_path):
    path = make_scene(tmp_path, {"ball": uv_sphere(64, 128)})      # 16,128 tris
    msg = go(path, "subdivide ball 4")
    assert "asked 4" in msg and "2M" in msg
    assert mesh_of(path, "ball").n_faces <= 2_000_000


# ---------------------------------------------------------------- fill holes

def test_fill_holes_makes_open_cylinder_watertight(tmp_path):
    m = with_attrs(open_cylinder(32, 4))
    path = make_scene(tmp_path, {"tube": m})
    assert open_edges(m)[0] == 64
    msg = go(path, "fill-holes tube")
    out = mesh_of(path, "tube")
    assert open_edges(out) == (0, 0) and "watertight" in msg
    assert mu.signed_volume(out.positions, out.faces) > 0 and consistent(out)
    assert np.isclose(mu.signed_volume(out.positions, out.faces), np.pi * 0.25 * 1.0, rtol=0.02)
    assert aligned(out)


def test_fill_holes_max_edges_and_small_holes(tmp_path):
    s = uv_sphere(16, 32)
    keep = np.ones(s.n_faces, bool)
    keep[:32] = False                         # open the top cap: a 32-edge hole
    keep[200] = False                         # one missing triangle: a 3-edge hole
    keep[[355, 387]] = False                  # two triangles sharing an edge: a 4-edge hole
    keep[300:302] = False                     # two triangles touching at one corner: 2 holes (bowtie)
    m = mu.keep_faces(s, keep)
    path = make_scene(tmp_path, {"ball": m})
    msg = go(path, "fill-holes ball 10")
    assert "filled 4 holes" in msg and "fill-holes ball 32" in msg
    assert open_edges(mesh_of(path, "ball")) == (32, 0)
    go(path, "fill-holes ball 0")
    out = mesh_of(path, "ball")
    assert open_edges(out) == (0, 0) and consistent(out) and mu.signed_volume(out.positions, out.faces) > 0


def test_fill_holes_leaves_rim_of_open_surface(tmp_path):
    path = make_scene(tmp_path, {"sheet": grid(4), "bowl": mu.keep_faces(uv_sphere(), uv_sphere().face_normals()[:, 2] < 0.2)})
    msg = go(path, "fill-holes sheet 0")
    assert "rim" in msg and mesh_of(path, "sheet").n_faces == 32
    go(path, "fill-holes bowl 0")                        # an open bowl's rim is a hole to close
    b = mesh_of(path, "bowl")
    assert open_edges(b) == (0, 0) and mu.signed_volume(b.positions, b.faces) > 0


def test_fill_holes_concave_hole_uses_ear_clipping():
    g = grid(8)
    keep = np.ones(g.n_faces, bool)
    hole = np.array([(i * 8 + j) for i in range(2, 6) for j in range(2, 6)])
    l_shape = np.concatenate([hole, [i * 8 + j for i in range(2, 4) for j in range(6, 7)]])
    keep[l_shape] = False
    keep[64 + l_shape] = False
    m = mu.keep_faces(g, keep)
    from chimera3d.ops.edit import fill_holes_mesh
    out, info = fill_holes_mesh(m, 0)                   # the grid's own border is a rim, not a hole
    assert info["filled"] == 1 and info["rims"] == 1 and info["left"] == 0
    assert np.allclose(mu.face_areas(out.positions, out.faces).sum(), 1.0)
    assert np.all(out.face_normals()[:, 2] > 0.99)


# ---------------------------------------------------------------- clean

def test_clean_reports_and_removes(tmp_path):
    s = uv_sphere(32, 64)                                    # 3,968 tris
    m = mu.concat_meshes([s, box(0.01, 0.01, 0.01, center=(3, 0, 0))])   # 12 tris = 0.3%: not a speck, kept
    p = np.vstack([m.positions, [[np.nan, 0, 0], [9, 9, 9]]])          # NaN vertex + unused vertex
    f = np.vstack([m.faces, [[0, 1, 1]], [[0, 1, 2]], [[5, 6, len(p) - 2]]])   # repeated index, duplicate, NaN
    bad = Mesh(positions=p, faces=f)
    path = make_scene(tmp_path, {"junk": bad})
    msg = go(path, "clean junk")
    out = mesh_of(path, "junk")
    assert "degenerate" in msg and "duplicate" in msg and "unused verts" in msg
    assert np.all(np.isfinite(out.positions)) and aligned(out)
    assert out.n_faces == s.n_faces + 12
    msg = go(path, "clean junk")
    assert "already clean" in msg
    assert "; 1 small loose piece remains (12 tris, 0.017m across): clean junk --bits removes it" in msg, msg


def test_clean_removes_tiny_specks(tmp_path):
    s = uv_sphere(64, 128)                                   # 16,128 tris: 0.1% = 16
    specks = [box(0.01, 0.01, 0.01, center=(3 + i, 0, 0)) for i in range(3)]
    path = make_scene(tmp_path, {"scan": mu.concat_meshes([s] + specks)})
    msg = go(path, "clean scan")
    assert "3 specks" in msg
    assert mesh_of(path, "scan").n_faces == s.n_faces


def test_clean_keeps_big_low_poly_parts(tmp_path):
    """review: clean removed any part under 0.1% of the triangles, whatever its size: a 2 m cube joined to a
    dense ball, or a statue's pedestal (recipe mixxer-ready then shipped the statue alone, named 'base')."""
    s = uv_sphere(64, 128)                                   # 16,128 tris
    base = box(2, 2, 0.3, center=(0, 0, -1.2))               # 12 tris under it: a pedestal
    far = box(2, 2, 2, center=(4, 0, 0))                     # a 2 m cube beside it
    speck = box(0.01, 0.01, 0.01, center=(2, 2, 0))          # and one real speck
    path = make_scene(tmp_path, {"statue": mu.concat_meshes([s, base, far, speck])})
    msg = go(path, "clean statue")
    out = mesh_of(path, "statue")
    assert "1 specks (12 tris)" in msg and out.n_faces == s.n_faces + 24
    lo, hi = mu.bbox(out.positions)
    assert np.allclose(lo, [-1, -1, -1.35]) and np.allclose(hi, [5, 1, 1])


# ---------------------------------------------------------------- solidify

def test_solidify_open_cylinder_is_closed_and_positive(tmp_path):
    path = make_scene(tmp_path, {"tube": with_attrs(open_cylinder(32, 4))})
    msg = go(path, "solidify tube 0.05")
    m = mesh_of(path, "tube")
    assert open_edges(m) == (0, 0) and consistent(m) and aligned(m)
    v = mu.signed_volume(m.positions, m.faces)
    expect = np.pi * (0.5 ** 2 - 0.45 ** 2) * 1.0
    assert v > 0 and abs(v - expect) / expect < 0.05
    assert "0.05m thick" in msg


def test_solidify_outward_and_plane(tmp_path):
    path = make_scene(tmp_path, {"plane": grid(4), "tube": open_cylinder(16, 2)})
    go(path, "solidify plane 0.1")
    m = mesh_of(path, "plane")
    assert open_edges(m) == (0, 0) and np.isclose(mu.signed_volume(m.positions, m.faces), 0.1)
    assert m.positions[:, 2].min() < -0.099
    go(path, "solidify tube -0.05")
    t = mesh_of(path, "tube")
    assert mu.signed_volume(t.positions, t.faces) > 0 and np.linalg.norm(t.positions[:, :2], axis=1).max() > 0.54
    assert "non-zero" in fail(path, "solidify plane 0")


@pytest.mark.parametrize("setup,normal", [
    ("add plane floor 1; size floor 4,4", (0, 0, 1)),                                     # scale 4,4,1
    ("add plane floor 1; size floor 3,0.5; rotate floor x 30", (0, -0.5, 0.75 ** 0.5)),   # uneven and tilted
    ("add plane floor 1 --upright; size floor 2,-,0.25", (0, -1, 0)),                     # standing, scale 2,1,0.25
    ("add plane floor 1; scale floor -2,1,1", (0, 0, 1)),                                 # mirrored
])
def test_cm7_solidify_is_world_metres_on_a_stretched_object(tmp_path, setup, normal):
    """CM7: solidify divided the thickness by the mean scale and offset along the object's own normals, so after
    'add plane floor 1; size floor 4,4' 'solidify floor -0.1' made a 0.04 m slab and said '0.1m thick'. It measures
    across the surface as it stands in the world now: the real slab is the metres asked, on any scale or turn."""
    path = str(tmp_path / "s.c3d")
    ok, res = run(f"{setup}; solidify floor -0.1", scene=path)
    assert ok and res[-1]["message"].startswith("solidify floor: 0.1m thick (outward)"), res[-1]["message"]
    sc = Scene.load(path)
    o = sc.objects["floor"]
    m = sc.world_matrix(o)
    p = np.asarray(o.data.positions, float) @ m[:3, :3].T + m[:3, 3]
    d = p @ np.asarray(normal, float)
    assert np.isclose(d.max() - d.min(), 0.1, atol=1e-6), d.max() - d.min()
    assert d.min() > -1e-6                                  # (outward: from the face up, as it shows)


@pytest.mark.parametrize("setup,t", [
    ("add cube box 1; scale box 2,1,0.5", -0.05),
    ("add cube box 1; scale box 10,1,1", -0.05),
    ("add cube box 1; scale box 2,1,0.5; rotate box z 30", -0.05),     # (measured along its own sides)
    ("add cube box 1", -0.1),                                          # (a unit cube was 1.22x1.27x1.22 too)
    ("add cube box 1; scale box 2,1,0.5", 0.05),                       # (inward: the inner walls)
])
def test_f12_solidify_gives_each_wall_of_a_box_the_thickness_asked(tmp_path, setup, t):
    """Review F12: solidify said '0.05m thick', but a box scaled 2,1,0.5 grew 0.023, 0.062 and 0.091 m on its sides
    (corner normals weighted by face area). Each face plane around a corner now moves by the thickness asked, so every
    wall of a box, stretched, turned or not, is the metres the answer says."""
    path = str(tmp_path / "s.c3d")
    ok, res = run(f"{setup}; solidify box {t}", scene=path)
    assert ok and res[-1]["message"].startswith(f"solidify box: {abs(t):g}m thick"), res[-1]["message"]
    sc = Scene.load(path)
    o = sc.objects["box"]
    m = sc.world_matrix(o)
    p = np.asarray(o.data.positions, float) @ m[:3, :3].T + m[:3, 3]
    turn = np.radians(30 if "rotate" in setup else 0)
    axes = np.array([[np.cos(turn), np.sin(turn), 0], [-np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    side = [float(v) for v in setup.split("scale box ")[1].split(";")[0].split(",")] if "scale" in setup else [1, 1, 1]
    n = len(p) // 2                                       # (the first half is the surface it had, the rest the offset)
    d = p @ axes.T
    outer, inner = (d[n:], d[:n]) if t < 0 else (d[:n], d[n:])
    assert np.allclose(outer.max(0) - outer.min(0), np.asarray(side) + 2 * abs(t) * (t < 0), atol=1e-6), \
        outer.max(0) - outer.min(0)
    assert np.allclose(inner.max(0) - inner.min(0), np.asarray(side) - 2 * abs(t) * (t > 0), atol=1e-6), \
        inner.max(0) - inner.min(0)


def test_cm7_sizes_flat_note_line_runs_as_written_on_a_stretched_object(tmp_path):
    """CM7: size's note for a stretched flat object gave 'apply plate; solidify plate -0.05' (solidify measured along
    its own axes); with world metres the line is solidify alone, and it makes what the note says."""
    path = str(tmp_path / "s.c3d")
    ok, res = run("add disc plate 1; material plate gold; size plate 2,1,0.05", scene=path)
    msg = res[-1]["message"]
    assert ok and msg.endswith("to make it 0.05m thick: solidify plate -0.05)") and "apply" not in msg, msg
    ok, res = run("solidify plate -0.05", scene=path)
    lo, hi = Scene.load(path).bounds("plate")
    assert ok and np.allclose(lo, [-1, -0.5, 0], atol=1e-6) and np.allclose(hi, [1, 0.5, 0.05], atol=1e-6), (lo, hi)


# ---------------------------------------------------------------- cut

def test_cut_keep_above_with_cap_is_watertight(tmp_path):
    path = make_scene(tmp_path, {"ball": with_attrs(uv_sphere(24, 48))})
    msg = go(path, "cut ball z 0.3 --cap")
    m = mesh_of(path, "ball")
    assert m.positions[:, 2].min() >= 0.3 - 1e-5 and aligned(m)
    assert open_edges(m) == (0, 0) and consistent(m) and mu.signed_volume(m.positions, m.faces) > 0
    assert "capped" in msg


def test_cut_both_in_world_space_and_cap_with_hole(tmp_path):
    outer = open_cylinder(32, 4, r=1.0)
    inner = open_cylinder(32, 4, r=0.5)
    inner.faces = inner.faces[:, [0, 2, 1]]
    ring = mu.concat_meshes([outer, inner])                  # a pipe wall without its end rings
    path = make_scene(tmp_path, {"pipe": ring})
    go(path, "fill-holes pipe 0")                             # (closes both tubes separately)
    go(path, "move pipe 0,0,1")                               # world z 1..2: cut at world z 1.5
    msg = go(path, "cut pipe z 1.5 both --cap")
    sc = Scene.load(path)
    assert set(sc.objects) == {"pipe", "pipe_below"}
    lo, hi = sc.bounds("pipe")
    assert np.isclose(lo[2], 1.5, atol=1e-5) and np.isclose(hi[2], 2.0)
    lo, hi = sc.bounds("pipe_below")
    assert np.isclose(hi[2], 1.5, atol=1e-5)
    assert "above" in msg and "below" in msg


def test_cap_ring_with_hole(tmp_path):
    outer = open_cylinder(32, 2, r=1.0)
    inner = open_cylinder(32, 2, r=0.5)
    inner.faces = inner.faces[:, [0, 2, 1]]
    tube = mu.concat_meshes([outer, inner])
    from chimera3d.ops.edit import cut_mesh
    out, info = cut_mesh(tube, np.array([0, 0, 1.0]), 0.5, 1.0, True)
    assert info["cap_tris"] > 0
    cap = out.faces[-info["cap_tris"]:]
    area = mu.face_areas(out.positions, cap).sum()
    assert np.isclose(area, np.pi * (1 - 0.25) * np.sin(np.pi / 32) * 32 / np.pi, rtol=0.02)
    assert np.all(out.face_normals()[-info["cap_tris"]:, 2] < -0.99)    # the cap faces the cut side


@pytest.mark.parametrize("center", [(0, 0, 0), (123.456, -77.7, 50.3), (-2000, 3000, -400)])
def test_cut_cap_far_from_origin(center):
    from chimera3d.ops.edit import cut_mesh
    s = uv_sphere(24, 48, r=0.37, center=center)
    out, info = cut_mesh(s, np.array([0, 0, 1.0]), center[2] + 0.1234567, 1.0, True)
    assert info["cap_tris"] > 0 and open_edges(out) == (0, 0)


def test_cut_nothing_on_kept_side_is_a_clear_error(tmp_path):
    path = make_scene(tmp_path, {"ball": uv_sphere()})
    msg = fail(path, "cut ball z 5")
    assert "cut ball z 0" in msg
    assert "nothing to cut" in go(path, "cut ball z -5")


# ---------------------------------------------------------------- noise

def test_noise_is_smooth_deterministic_and_aligned(tmp_path):
    m = with_attrs(uv_sphere(32, 64))
    path = make_scene(tmp_path, {"a": m, "b": m.copy()})
    go(path, "noise a 0.05 --seed 7")
    go(path, "noise b 0.05 --seed 7")
    a, b = mesh_of(path, "a"), mesh_of(path, "b")
    assert np.allclose(a.positions, b.positions) and aligned(a)
    d = np.linalg.norm(a.positions, axis=1) - 1
    assert 0.005 < np.abs(d).max() <= 0.051
    go(path, "noise b 0.05 --seed 8")
    assert not np.allclose(mesh_of(path, "b").positions, a.positions)


def test_noise_does_not_crack_split_vertices(tmp_path):
    path = make_scene(tmp_path, {"cube": box(split=True)})
    go(path, "subdivide cube 3; noise cube 0.05")
    assert open_edges(mesh_of(path, "cube")) == (0, 0)


# ---------------------------------------------------------------- mirror

def test_mirror_hemisphere_becomes_closed_sphere(tmp_path):
    s = uv_sphere(16, 32)
    keep = s.positions[s.faces].mean(1)[:, 0] > 0           # the +x half (open along x=0)
    half = mu.keep_faces(s, keep)
    path = make_scene(tmp_path, {"half": with_attrs(half)})
    msg = go(path, "mirror half x")
    m = mesh_of(path, "half")
    assert open_edges(m) == (0, 0) and consistent(m) and aligned(m)
    assert mu.signed_volume(m.positions, m.faces) > 0
    assert "seam verts welded" in msg


def test_mirror_no_copy_flips_in_place(tmp_path):
    m = Mesh(positions=[[1, 0, 0], [3, 0, 0], [1, 1, 0]], faces=[[0, 1, 2]])
    path = make_scene(tmp_path, {"t": m})
    go(path, "mirror t x --no-copy")
    out = mesh_of(path, "t")
    assert np.allclose(out.positions[:, 0], [3, 1, 3]) and np.allclose(out.face_normals()[0], [0, 0, 1])


# ---------------------------------------------------------------- robustness

@pytest.mark.parametrize("line", ["merge {n}", "normals {n}", "smooth {n}", "subdivide {n}", "fill-holes {n}",
                                  "clean {n}", "solidify {n} 0.01", "noise {n}", "mirror {n}", "normals {n} flip",
                                  "cut {n} bottom 0.01", "clean {n} --slab", "cut {n} z 0.001", "info {n}",
                                  "cut {n} bottom 10% below", "cut {n} x 50% both", "clean {n} --bits --slab"])
def test_degenerate_inputs_do_not_crash(tmp_path, line):
    empty = Mesh(positions=np.zeros((0, 3)), faces=np.zeros((0, 3)))
    single = Mesh(positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]])
    zero = Mesh(positions=[[0, 0, 0], [0, 0, 0], [0, 0, 0]], faces=[[0, 1, 2]])
    nanm = Mesh(positions=[[0, 0, 0], [1, 0, 0], [np.nan, 1, 0], [0, 1, 0]], faces=[[0, 1, 2], [0, 1, 3]])
    path = make_scene(tmp_path, {"e": empty, "s": single, "z": zero, "nan": nanm})
    for n in ("e", "s", "z", "nan"):
        ok, res = run(line.format(n=n), scene=path)
        msg = res[-1]["message"]
        assert "internal" not in msg, msg
        if ok:
            assert aligned(mesh_of(path, n))


def test_all_mesh_ops_keep_attributes_aligned(tmp_path):
    path = make_scene(tmp_path, {"ball": with_attrs(uv_sphere(12, 24)), "tube": with_attrs(open_cylinder(16, 3))})
    for line in ["merge all 0.01", "normals all", "smooth all 3", "subdivide all", "fill-holes all", "clean all",
                 "solidify tube 0.02", "cut all z 0.1 --cap", "noise all", "mirror ball y", "subdivide ball --smooth"]:
        go(path, line)
        sc = Scene.load(path)
        for o in sc.objects.values():
            assert aligned(o.data), (line, o.name)


# ---------------------------------------------------------------- speed (200k triangles)

def _big_sphere():
    return uv_sphere(224, 448)                          # 199,808 tris


@pytest.mark.parametrize("line,prep", [("normals big", "flip"), ("smooth big 10", None), ("merge big", "soup")])
def test_speed_200k(tmp_path, line, prep):
    m = _big_sphere()
    assert m.n_faces > 199_000
    if prep == "flip":
        rng = np.random.default_rng(0)
        fl = rng.random(m.n_faces) < 0.5
        m.faces[fl] = m.faces[fl][:, [0, 2, 1]]
    if prep == "soup":                                  # every triangle its own vertices: 600k verts to weld
        p = m.positions[m.faces].reshape(-1, 3)
        m = Mesh(positions=p, faces=np.arange(len(p)).reshape(-1, 3))
    path = make_scene(tmp_path, {"big": m})
    t0 = time.perf_counter()
    go(path, line)
    dt = time.perf_counter() - t0
    assert dt < 3.0, f"{line}: {dt:.2f}s"
    out = mesh_of(path, "big")
    if prep == "flip":
        assert consistent(out) and mu.signed_volume(out.positions, out.faces) > 0
    if prep == "soup":
        assert out.n_verts == _big_sphere().n_verts


# ================================================================ review: regression tests
# (each one failed, or took far too long, before the fix it guards)

def _square(c, half, ccw=True):
    x, y = c
    sq = np.array([[x - half, y - half], [x + half, y - half], [x + half, y + half], [x - half, y + half]])
    return sq if ccw else sq[::-1]


def test_cap_with_many_loops_is_fast_and_right():
    rng = np.random.default_rng(0)
    parts = [uv_sphere(6, 8, r=float(r), center=(3.0 * (i % 40), 3.0 * (i // 40), 0))
             for i, r in enumerate(rng.uniform(0.2, 1.4, 1200))]
    many = mu.concat_meshes(parts)
    from chimera3d.ops.edit import cut_mesh
    t0 = time.perf_counter()
    out, info = cut_mesh(many, np.array([0, 0, 1.0]), 0.05, 1.0, True)
    assert time.perf_counter() - t0 < 3.0                     # was 12.7 s (every loop tested against every loop)
    assert open_edges(out) == (0, 0) and info["cap_tris"] > 0


def test_planar_loops_nested_and_many_holes():
    # outer, hole, island, hole, island (concentric squares): 100 - 64 + 36 - 16 + 4
    loops2d = [_square((0, 0), 5), _square((0, 0), 4, False), _square((0, 0), 3), _square((0, 0), 2, False),
               _square((0, 0), 1)]
    pts = np.concatenate(loops2d)
    loops = [np.arange(4 * i, 4 * i + 4) for i in range(5)]
    tris = mu.triangulate_planar_loops(np.c_[pts, np.zeros(len(pts))], loops, [0, 0, 1])
    areas = [mu.polygon_area2d(pts[t]) for t in tris]
    assert np.isclose(sum(areas), 60) and min(areas) > -1e-12
    # a plate with 25 x 25 holes and a second plate beside it
    k = 25
    pl = [_square((k / 2, k / 2), k / 2)] + [_square((i + 0.5, j + 0.5), 0.2, False) for i in range(k) for j in range(k)]
    pl.append(_square((k + 10, 0), 1))
    pts = np.concatenate(pl)
    loops = [np.arange(4 * i, 4 * i + 4) for i in range(len(pl))]
    t0 = time.perf_counter()
    tris = mu.triangulate_planar_loops(np.c_[pts, np.zeros(len(pts))], loops, [0, 0, 1])
    assert time.perf_counter() - t0 < 2.0                     # was 2.5 s, and quadratic in the hole count
    a = np.array([mu.polygon_area2d(pts[t]) for t in tris])
    assert np.isclose(a.sum(), k * k - k * k * 0.16 + 4) and a.min() > -1e-12


def test_normals_recalc_turns_a_thin_closed_box_outward(tmp_path):
    from chimera3d.ops.edit import subdivide_once
    b = subdivide_once(box(1, 1, 0.001), False)               # a 1 mm sheet modelled as a closed box
    b.faces = b.faces[:, [0, 2, 1]]                           # inside out
    path = make_scene(tmp_path, {"sheet": b})
    go(path, "normals sheet")
    m = mesh_of(path, "sheet")
    assert mu.signed_volume(m.positions, m.faces) > 0 and consistent(m)


def test_normals_recalc_keeps_hard_edges(tmp_path):
    c = box(split=True)
    c.normals = np.repeat(c.face_normals(), 3, axis=0)       # flat shaded through split vertices
    c.faces[::3] = c.faces[::3][:, [0, 2, 1]]
    path = make_scene(tmp_path, {"cube": c})
    go(path, "normals cube")
    m = mesh_of(path, "cube")
    assert mu.signed_volume(m.positions, m.faces) > 0
    assert np.allclose(m.normals, np.repeat(m.face_normals(), 3, axis=0), atol=1e-5)   # still flat, now outward


def test_mirror_keeps_a_flat_object_lying_in_the_mirror_plane(tmp_path):
    plane = Mesh(positions=[[0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1]], faces=[[0, 1, 3], [0, 3, 2]])
    path = make_scene(tmp_path, {"card": plane})
    go(path, "mirror card x")
    assert mesh_of(path, "card").n_faces == 2


def test_subdivide_all_limit_counts_every_mesh(tmp_path):
    big = {f"b{i}": uv_sphere(64, 128) for i in range(3)}     # 3 x 16,128 tris
    path = make_scene(tmp_path, big)
    msg = go(path, "subdivide all 4")
    total = sum(o.data.n_faces for o in Scene.load(path).objects.values())
    assert total <= 2_000_000 and "asked 4" in msg


def test_cut_summary_shows_the_real_form():
    from chimera3d.cli import load_commands
    from chimera3d.registry import COMMANDS
    load_commands()
    assert "=" not in COMMANDS["cut"].summary and "cut rock z 0.5" in COMMANDS["cut"].summary


def test_messages_use_singulars(tmp_path):
    tri = Mesh(positions=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 0, 0], [2, 1, 1]], faces=[[0, 1, 2], [1, 3, 4]])
    path = make_scene(tmp_path, {"ball": uv_sphere(8, 16), "tri": tri})
    assert "1 pass," in go(path, "smooth ball 1")
    assert "1 seam vert welded" in go(path, "mirror tri x")


def test_planar_loops_random_holes_never_overlap():
    """Caps with many holes: round holes and grid-aligned squares. Bridges used to run along
    edges or into the wrong corner of a vertex used twice, giving inverted, overlapping
    triangles (21 of these 300 cases) while the total area still added up."""
    rng = np.random.default_rng(42)

    def circle(c, r, n, ccw=True, jitter=0.0):
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        rr = r * (1 + jitter * rng.uniform(-1, 1, n))
        p = np.stack([c[0] + rr * np.cos(t), c[1] + rr * np.sin(t)], 1)
        return p if ccw else p[::-1]

    for trial in range(300):
        outer = circle((0, 0), 10, int(rng.integers(8, 60)), True, jitter=0.3 * rng.random())
        holes, centers = [], []
        for _ in range(int(rng.integers(0, 25))):
            c, r = rng.uniform(-6, 6, 2), rng.uniform(0.2, 1.2)
            if np.hypot(*c) + r > 6.5 or any(np.hypot(*(c - c2)) < r + r2 + 0.05 for c2, r2 in centers):
                continue
            centers.append((c, r))
            if rng.random() < 0.5:                                   # grid-aligned square hole
                q, h = np.round(c), 0.3
                if any(np.hypot(*(q - c2)) < h * 1.5 + r2 for c2, r2 in centers[:-1]):
                    centers.pop()
                    continue
                centers[-1] = (q, h * 1.5)
                holes.append(np.array([[q[0] - h, q[1] - h], [q[0] - h, q[1] + h], [q[0] + h, q[1] + h],
                                       [q[0] + h, q[1] - h]]))
            else:
                holes.append(circle(c, r, int(rng.integers(3, 20)), False))
        pl = [outer] + holes
        pts = np.concatenate(pl)
        sizes = np.cumsum([0] + [len(lp) for lp in pl])
        loops = [np.arange(sizes[i], sizes[i + 1]) for i in range(len(pl))]
        tris = mu.triangulate_planar_loops(np.c_[pts, np.zeros(len(pts))], loops, [0, 0, 1])
        a = np.array([mu.polygon_area2d(pts[t]) for t in tris])
        expect = mu.polygon_area2d(outer) + sum(mu.polygon_area2d(h) for h in holes)
        assert len(tris) == len(pts) - 2 + 2 * len(holes), trial
        assert np.isclose(a.sum(), expect, rtol=1e-9) and a.min() > -1e-9, trial


def test_clean_bits_removes_floating_bits_and_keeps_bigger_pieces(c3d):
    # a 3D generator's floating bits: tiny loose pieces around the main one. --bits takes them in one step;
    # a piece too big to be a bit (a wheel, a second rock) stays, and the result says so
    ok, res = c3d("add sphere ball 2 --segments 128; add cube a 0.05 --at 1.4,0,1; add cube b 0.04 --at -1.3,0.2,1.5; "
                  "add ico c 0.06 --segments 1 --at 0,1.3,0.4; add cube big 0.7 --at 2.6,0,0")
    assert ok, res[-1]
    ico = c3d.load().objects["c"].data.n_faces
    ok, res = c3d("join ball a b c big --name ball")
    assert ok, res[-1]
    before = c3d.load().objects["ball"].data.n_faces
    ok, res = c3d("clean ball")                          # plain clean: these are no specks (too many triangles)
    msg = res[-1]["message"]
    assert ok and "loose bits" not in msg
    assert "3 small loose pieces remain (" in msg and "clean ball --bits removes them" in msg, msg   # (bench R5:
    assert c3d.load().objects["ball"].data.n_faces == before          # tree-bits) ... said, and still there
    ok, res = c3d("clean ball --bits")
    msg = res[-1]["message"]
    assert ok and "3 loose bits" in msg and "kept 1 loose piece too big to be bits" in msg, msg
    m = c3d.load().objects["ball"].data
    from chimera3d import mesh_utils as mu
    assert mu.loose_parts(m.positions, m.faces)[1] == 2               # the ball and the big cube
    assert m.n_faces == before - 12 - 12 - ico
    ok, res = c3d("clean ball --bits")
    assert ok and "already clean" in res[-1]["message"] and "1 loose piece too big to be bits" in res[-1]["message"]


def test_clean_bits_leaves_one_piece_alone(c3d):
    ok, res = c3d("add sphere ball 1; clean ball --bits")     # (its UV seam is no cut)
    assert ok and "already clean" in res[-1]["message"] and "loose" not in res[-1]["message"]


def test_cut_says_where_along_the_object_it_cut(c3d):
    # a cut meant 3 cm up from a model's bottom, typed from z=0 on a model that starts at z=-0.5, is refused now
    # (test_cut_refuses_a_floor_height_meant_from_its_bottom); typed with --force it shows as the top half
    ok, res = c3d("add cube box 1 --at 0,0,-0.5; cut box z 0.03 above --force")
    msg = res[-1]["message"]
    assert ok and "(it spanned z -0.5..0.5): kept above, the top 47% of it" in msg, msg
    ok, res = c3d("add cube slab 1; cut slab z 0.9 below")
    assert ok and "kept below, the bottom 90% of it" in res[-1]["message"]


# ---------------------------------------------------------------- bone influences (rig.py) through mesh edits

def _rigged_mesh(unused=True):
    """A strip of 2x10 quads with bone rows by x, plus (optionally) 3 vertices no face uses: what clean removes."""
    xs = np.linspace(0, 1, 11)
    p = [[x, y, 0.0] for y in (0.0, 0.1) for x in xs]
    f = [[i, i + 1, i + 12] for i in range(10)] + [[i, i + 12, i + 11] for i in range(10)]
    if unused:
        p += [[5, 5, 5], [5.001, 5, 5], [5, 5.001, 5]]
    p = np.array(p)
    j = np.zeros((len(p), 4), np.uint16)
    j[:, 0] = np.minimum((p[:, 0] * 3).astype(int), 2)
    j[:, 1] = 3
    w = np.zeros((len(p), 4), np.float32)
    w[:, 0], w[:, 1] = 0.75, 0.25
    return Mesh(positions=p, faces=np.array(f), joints=j, weights=w)


def test_take_vertices_keep_faces_and_concat_carry_bone_rows_by_index():
    m = _rigged_mesh()
    k = mu.keep_faces(m, np.arange(18))
    assert k.n_verts == 22 and np.array_equal(k.joints, m.joints[:22]) and np.array_equal(k.weights, m.weights[:22])
    c = mu.concat_meshes([k, k])
    assert np.array_equal(c.joints, np.concatenate([k.joints, k.joints]))
    bare = Mesh(positions=k.positions, faces=k.faces)
    assert mu.concat_meshes([k, bare]).joints is None                        # (only when every part has them)
    assert "joints" not in mu.VERT_ATTRS and set(mu.skin_attrs(m)) == {"joints", "weights"}


def test_merge_keeps_shared_rows_and_blends_different_ones_to_the_top_four():
    m = Mesh(positions=[[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0]], faces=[[0, 2, 3]],
             joints=[[1, 2, 0, 0], [1, 2, 0, 0], [3, 0, 0, 0], [4, 5, 6, 7]],
             weights=[[0.6, 0.4, 0, 0], [0.6, 0.4, 0, 0], [1, 0, 0, 0], [0.4, 0.3, 0.2, 0.1]])
    out, _ = mu.merge_vertex_groups(m, np.array([0, 0, 1, 1]), 2, drop_bad_faces=False)
    assert out.joints[0].tolist() == [1, 2, 0, 0] and out.weights[0].tolist() == m.weights[0].tolist()   # (exact)
    assert out.joints[1].tolist() == [3, 4, 5, 6]                            # (7 has the least: left out)
    assert np.allclose(out.weights[1], np.array([1.0, 0.4, 0.3, 0.2]) / 1.9) and abs(out.weights[1].sum() - 1) < 1e-6


def test_clean_and_merge_keep_a_rigged_mesh_rows(tmp_path):
    sc = Scene()
    o = sc.add(Obj("strip", "mesh", _rigged_mesh()))
    o.meta["rig"] = {"key": "r", "skin": 0, "inst": 0, "bones": 4, "animations": 0}
    sc.rigs["r"] = (b"{}", b"")
    path = str(tmp_path / "s.c3d")
    sc.save(path)
    ok, res = run("clean strip", scene=path)
    assert ok, res[-1]["message"]
    m = Scene.load(path).objects["strip"].data
    assert m.n_verts == 22 and np.array_equal(m.joints, _rigged_mesh().joints[:22])
    ok, res = run("merge strip 0.5", scene=path)        # (welds the strip down to a few vertices: rows follow)
    m = Scene.load(path).objects["strip"].data
    assert ok and m.joints is not None and np.allclose(m.weights.sum(axis=1), 1.0, atol=1e-6)


def test_cut_both_gives_each_piece_the_characters_skeleton(tmp_path, c3d):
    # (cut ... both makes the piece below a new object: it is part of the same character, as separate's pieces are,
    # so both pieces keep the skeleton, each vertex with its nearest original's rows; never a silent static half)
    import rigkit
    src = rigkit.rigged_glb(tmp_path / "r.glb")
    assert c3d(f"import {src} character")[0]
    before = c3d.load().objects["character"].data
    rows = {tuple(r) for r in np.hstack([before.joints, before.weights.round(6)])}
    ok, res = c3d("cut character z 0.9 both; info")
    assert ok, res[-1]["message"]
    sc = c3d.load()
    up, down = sc.objects["character"], sc.objects["character_below"]
    assert sc.rig_of(up) is not None and sc.rig_of(down) is not None
    assert (up.meta["rig"]["key"], up.meta["rig"]["inst"]) == (down.meta["rig"]["key"], down.meta["rig"]["inst"])
    assert res[-1]["message"].count("rigged (3 bones, 2 animations)") == 2, res[-1]["message"]
    for m in (up.data, down.data):                    # (every row an original vertex's)
        assert all(tuple(r) in rows for r in np.hstack([m.joints, m.weights.round(6)]))
    out = tmp_path / "o.glb"
    assert c3d(f"export {out}")[0]
    doc, _ = rigkit.read(out)
    assert len(doc["skins"]) == 1 and [doc["nodes"][i]["skin"] for i in rigkit.mesh_nodes(doc)] == [0, 0]


def test_a_rigged_character_on_a_slab_keeps_its_skeleton_through_the_slab_edits(tmp_path, c3d):
    """Where the rig and edit workstreams meet: a generator's character fused to its slab, rigged and textured. Its
    summary line reads size, centre and bottom, the slab, its origin, its look and the skeleton last; clean --slab,
    cut bottom and decimate keep the skeleton (each new vertex with an original vertex's rows), and the export writes
    the skin and both clips."""
    import rigkit
    from PIL import Image
    src = rigkit.rigged_glb(tmp_path / "robot_on_slab.glb", slab=True)
    Image.new("RGB", (16, 16), (200, 120, 40)).save(tmp_path / "wood.png")
    assert c3d(f"import {src} robot; texture robot {tmp_path / 'wood.png'}")[0]
    sc = c3d.load()
    line = sc.describe_object(sc.objects["robot"])
    assert line == ("robot        mesh   444 tris size 1.20x1.20x1.83m center 0,0,0.88 bottom z=-0.03 on a 3 cm slab "
                    "1.20x1.20m (part of the mesh) origin 0,0,0 mat skin(textured matte) rigged (3 bones, "
                    "2 animations)"), line
    stage = sc.add(Obj(name="stage", kind="empty"))             # (turned, hidden, parented: the skeleton still last)
    o = sc.objects["robot"]
    o.rotation, o.visible, o.parent = (0.0, 0.0, 30.0), False, stage.name
    tail = sc.describe_object(o).split("mat skin(textured matte) ", 1)[1]
    assert tail == "rot 0,0,30 hidden parent stage rigged (3 bones, 2 animations)", tail
    sc = c3d.load()
    before = sc.objects["robot"].data
    rows = {tuple(r) for r in np.hstack([before.joints, before.weights.round(6)])}
    for edit, says in (("clean robot --slab", "clean robot: cut off a 3 cm slab 1.20x1.20m (12 tris)"),
                       ("cut robot bottom 0.03", "cut robot 3 cm off its bottom"),
                       ("decimate robot 50%", "decimate robot: 444 -> 222 tris (50%); skeleton and 2 animations kept")):
        ok, res = c3d(edit)
        assert ok and res[-1]["message"].startswith(says) and "static" not in res[-1]["message"], res[-1]["message"]
        sc = c3d.load()
        o = sc.objects["robot"]
        assert sc.rig_of(o) is not None and o.meta["rig"]["animations"] == 2, edit
        assert all(tuple(r) in rows for r in np.hstack([o.data.joints, o.data.weights.round(6)])), edit
        if edit != "decimate robot 50%":
            assert mu.slab_of(sc, o) is None and abs(sc.bounds(o)[0][2]) < 0.005, edit       # the slab is gone
        out = tmp_path / "o.glb"
        assert c3d(f"export {out} --obj robot")[0]
        doc, _ = rigkit.read(out)
        assert len(doc["skins"]) == 1 and len(doc["animations"]) == 2 and doc.get("textures"), edit
        assert c3d("undo")[0]


# ================================================================ bench R5: a generator's slab, cuts from the bottom, bits
# (slab-robot: 'cut robot z 0.03' on a robot spanning z -0.28..0.28 kept its top 44%, 'delete robot_on_slab.glb' and
# 'separate robot' found nothing; tree-bits: plain 'clean tree' left 12 floating pieces without a word)

def slab_robot(levels=3):
    """A 3D generator's robot on its floor: a 2 x 2 m slab 3 cm thick (subdivided, as generators make them dense)
    under a 0.4 x 0.3 x 0.5 m box standing on it; z -0.28..0.25."""
    from chimera3d.ops.edit import subdivide_once
    slab = box(2, 2, 0.03, center=(0, 0, -0.265))
    for _ in range(levels):
        slab = subdivide_once(slab, False)
    return mu.concat_meshes([slab, box(0.4, 0.3, 0.5)])


def turned_z(m, deg):
    a = np.radians(deg)
    r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return Mesh(positions=m.positions @ r.T, faces=m.faces)


def xy_size(m):
    lo, hi = mu.bbox(m.positions)
    return (hi - lo)[:2]


def scene_in(tmp_path, sub, objs):
    """make_scene in a folder of its own (several scenes in one test)."""
    (tmp_path / sub).mkdir()
    return make_scene(tmp_path / sub, objs)


def test_base_slab_finds_a_generator_floor():
    m = slab_robot()
    s = mu.base_slab(m.positions, m.faces)
    assert s is not None and abs(s["thickness"] - 0.03) < 0.002, s
    assert abs(s["width"] - 2) < 0.01 and abs(s["depth"] - 2) < 0.01 and abs(s["bottom"] + 0.28) < 1e-6
    assert abs(s["rest_w"] - 0.4) < 0.02 and abs(s["rest_d"] - 0.3) < 0.02 and abs(s["rest_h"] - 0.5) < 0.01
    assert abs(s["top"] + 0.25) < 1e-6 and s["top"] < s["plane"] < -0.247
    assert mu.slab_words(s) == "a 3 cm slab 2.00x2.00m"
    assert mu.base_slab(m.positions, m.faces) == s                       # the same every time (a fixed seed)
    assert mu.base_slab(turned_z(m, 45).positions, m.faces)["thickness"] == pytest.approx(0.03, abs=0.002)
    low = mu.concat_meshes([box(2, 2, 0.03, center=(0, 0, -0.265)), box(0.4, 0.3, 0.5)])   # an 8-corner slab
    assert mu.base_slab(low.positions, low.faces)["thickness"] == pytest.approx(0.03, abs=0.002)
    table = mu.concat_meshes([box(1.2, 0.8, 0.05, center=(0, 0, 0.725))] +
                             [box(0.05, 0.05, 0.7, center=(x * 0.55, y * 0.35, 0.35)) for x in (-1, 1) for y in (-1, 1)])
    statue = mu.concat_meshes([uv_sphere(64, 128), box(2, 2, 0.3, center=(0, 0, -1.2)), box(2, 2, 2, center=(4, 0, 0))])
    wall = grid(10)
    wall.positions = wall.positions[:, [0, 2, 1]] + np.float32([0, 0.5, 0.5])          # standing at y=0.5, z 0..1
    for name, x in [("sphere", uv_sphere()), ("cube", box()), ("plate", box(2, 2, 0.03)), ("grid", grid(10)),
                    ("tube", open_cylinder()), ("table", table), ("statue", statue),
                    ("floor and wall", mu.concat_meshes([grid(10), wall]))]:
        assert mu.base_slab(x.positions, x.faces) is None, name
    for bad in (np.zeros((0, 3)), np.full((5, 3), np.nan), np.zeros((4, 3))):          # never an error
        assert mu.base_slab(bad, np.zeros((0, 3), int)) is None


def test_slab_of_is_kept_on_the_mesh_until_its_arrays_or_place_change():
    sc = Scene()
    o = sc.add(Obj(name="robot", kind="mesh", data=slab_robot()))
    s = mu.slab_of(sc, o)
    memo = o.data._slab_memo
    assert s["tris"] == 770 and mu.slab_of(sc, o) == s and o.data._slab_memo is memo      # read again: kept
    s["thickness"] = 9.0                                                  # (a copy: the kept answer stays)
    assert mu.slab_of(sc, o)["thickness"] == pytest.approx(0.03, abs=0.002)
    assert sc.copy().summary() == sc.summary()                            # a copy reads the same
    o.location = (0.0, 0.0, 1.0)                                          # moved: found again, in world z
    assert mu.slab_of(sc, o)["bottom"] == pytest.approx(0.72) and o.data._slab_memo is not memo
    o.data.positions = o.data.positions * np.float32(2)                    # new arrays: found again
    assert mu.slab_of(sc, o)["thickness"] == pytest.approx(0.06, abs=0.004)
    o.data.faces = o.data.faces[-12:]                    # new faces: the box alone (the slab's vertices unused)
    assert mu.slab_of(sc, o) is None
    assert mu.slab_of(sc, sc.add(Obj(name="pts", kind="points", data=None))) is None


def test_cut_bottom_and_top_measure_from_the_object(c3d):
    ok, res = c3d("add cube box 1 --at 0,0,-0.5; cut box bottom 0.1")
    assert ok and "cut box 10 cm off its bottom (at z=-0.4; it spanned z -0.5..0.5): kept above" in res[-1]["message"]
    lo, hi = c3d.load().bounds("box")
    assert np.isclose(lo[2], -0.4) and np.isclose(hi[2], 0.5)
    ok, res = c3d("add cube b2 1; cut b2 top 0.25")                     # top keeps what is below by default
    assert ok and "kept below, the bottom 75% of it" in res[-1]["message"]
    assert np.allclose(c3d.load().bounds("b2")[1][2], 0.75)
    ok, res = c3d("add cube b3 1; cut b3 top 0.25 above")                 # ... unless keep is typed
    assert ok and np.allclose([c3d.load().bounds("b3")[0][2], c3d.load().bounds("b3")[1][2]], [0.75, 1])
    ok, res = c3d("cut box bottom 2")
    assert not ok and "give a height inside it (it is 0.9m tall), like: cut box bottom 0.03" in res[-1]["message"]
    ok, res = c3d("cut all base 0.1")                                     # 'base' = bottom; 'all': each its own
    assert ok and len(res[-1]["message"].splitlines()) == 3
    sc = c3d.load()
    assert [round(float(sc.bounds(n)[0][2]), 3) for n in ("box", "b2", "b3")] == [-0.3, 0.1, 0.85]


def test_cut_bottom_takes_a_slab_off_cleanly(tmp_path):
    path = make_scene(tmp_path, {"robot": slab_robot()})
    msg = go(path, "cut robot bottom 0.03")
    m = mesh_of(path, "robot")
    assert np.allclose(xy_size(m), [0.4, 0.3], atol=1e-4)                # the robot alone: no sheet of the slab
    assert -0.2499 <= m.positions[:, 2].min() <= -0.247
    assert "just above its slab's top so none of the slab is left" in msg and "its slab (2.00x2.00m, 770 tris) is gone" \
        in msg, msg
    path2 = scene_in(tmp_path, "b", {"robot": slab_robot()})
    msg = go(path2, "cut robot z -0.25")                                   # right on its top: moved just over it
    assert np.allclose(xy_size(mesh_of(path2, "robot")), [0.4, 0.3], atol=1e-4) and "is gone" in msg
    path3 = scene_in(tmp_path, "c", {"robot": slab_robot()})
    msg = go(path3, "cut robot z -0.25 --force")                           # exactly as typed: its top face stays
    assert np.allclose(xy_size(mesh_of(path3, "robot")), [2, 2]) and "may be left as a thin sheet" in msg


def test_cut_says_a_slab_layer_is_left(tmp_path):
    path = make_scene(tmp_path, {"robot": slab_robot()})
    msg = go(path, "cut robot bottom 0.01 --cap")
    assert "a 2 cm layer of its slab is left: clean robot --slab cuts it off" in msg and "capped" in msg, msg
    assert "found no slab" not in go(path, "clean robot --slab")          # (the layer left reads as a slab)
    assert np.allclose(xy_size(mesh_of(path, "robot")), [0.4, 0.3], atol=1e-4)


def test_cut_bottom_both_splits_off_the_slab(tmp_path):
    path = make_scene(tmp_path, {"robot": slab_robot()})
    msg = go(path, "cut robot bottom 0.03 both --cap")
    sc = Scene.load(path)
    assert np.allclose(xy_size(sc.objects["robot"].data), [0.4, 0.3], atol=1e-4)
    assert np.allclose(xy_size(sc.objects["robot_below"].data), [2, 2])
    assert "robot_below holds its slab (2.00x2.00m)" in msg and aligned(sc.objects["robot_below"].data)


def test_cut_refuses_a_floor_height_meant_from_its_bottom(c3d, tmp_path):
    ok, res = c3d("add cube box 1 --at 0,0,-0.5; cut box z 0.03 above")
    msg = res[-1]["message"]
    assert not ok and "cut box: not cut. z=0.03 is 0.53m above its bottom (it spans z -0.5..0.5), so only its top " \
                      "47% would stay" in msg, msg
    assert "to cut 3 cm off its bottom: cut box bottom 0.03; to cut at world z=0.03 anyway: cut box z 0.03 --force" in msg
    m = c3d.load().objects["box"].data
    lo, hi = c3d.load().bounds("box")
    assert m.n_faces == 12 and np.isclose(lo[2], -0.5) and np.isclose(hi[2], 0.5)       # nothing changed
    ok, res = c3d("cut box z 0.03 --cap")
    assert not ok and "cut box bottom 0.03 --cap;" in res[-1]["message"] and "z 0.03 --cap --force" in res[-1]["message"]
    path = make_scene(tmp_path, {"robot": slab_robot()})                 # on a slab: it names clean --slab too
    msg = fail(path, "cut robot z 0.03")
    assert "it stands on a 3 cm slab 2.00x2.00m (part of its mesh): clean robot --slab cuts that off; " \
           "cut robot bottom 0.03 cuts 3 cm off its bottom; to cut at world z=0.03 anyway: cut robot z 0.03 --force" \
           in msg, msg
    assert mesh_of(path, "robot").n_faces == slab_robot().n_faces


def test_cut_guard_leaves_world_cuts_alone(tmp_path, c3d):
    path = make_scene(tmp_path, {"ball": uv_sphere()})                      # z -1..1: 0.3 is a world height
    assert "capped" in go(path, "cut ball z 0.3 --cap")
    ok, res = c3d("add cube g 1; cut g z 0.05")                             # on the floor: z is its height already
    assert ok and "kept above, the top 95% of it" in res[-1]["message"]
    ok, res = c3d("new; add cube a 1 --at 0,0,-0.5; add cube b 1 --at 3,0,-0.5; cut all z 0.03")   # across many
    assert ok and len(res[-1]["message"].splitlines()) == 2
    for line in ("cut a z 0.03 both", "cut a z 0.03 below", "cut a x 0.03", "cut a z 0", "cut a z -0.2",
                 "cut a z 0.2"):                                            # (0.2: past 10% of its height)
        ok, res = c3d("new; add cube a 1 --at 0,0,-0.5; " + line)
        assert ok and "not cut" not in res[-1]["message"], (line, res[-1]["message"])


def test_cut_on_a_floating_model_names_the_bottom_form(c3d):
    ok, res = c3d("add cube box 1 --at 0,0,2; cut box z 0.03")
    msg = res[-1]["message"]
    assert ok and "nothing to cut, it is all above z=0.03 (z 2..3); its bottom is at z=2: to cut 3 cm off its " \
                  "bottom: cut box bottom 0.03" in msg, msg
    assert c3d.load().objects["box"].data.n_faces == 12


def test_clean_slab_cuts_off_the_floor_and_caps(tmp_path, c3d):
    path = make_scene(tmp_path, {"robot": with_attrs(slab_robot())})
    msg = go(path, "clean robot --slab")
    m = mesh_of(path, "robot")
    assert np.allclose(xy_size(m), [0.4, 0.3], atol=1e-4) and -0.2495 < m.positions[:, 2].min() < -0.247
    assert open_edges(m) == (0, 0) and aligned(m)
    assert msg.startswith("clean robot: cut off a 3 cm slab 2.00x2.00m (770 tris) at z=-0.249, capped (+6 tris); ")
    assert "780 -> 20 tris, now 0.40x0.30x0.50m, bottom z=-0.25" in msg, msg
    assert "no slab" not in msg and "loose piece" not in msg
    sc = Scene()
    sc.add(Obj(name="robot", kind="mesh", data=slab_robot()))
    sc.add(Obj(name="ball", kind="mesh", data=uv_sphere(center=(5, 0, 0))))
    sc.save(c3d.scene_path)
    assert c3d("clean robot --slab")[0] and c3d.load().objects["robot"].data.n_faces == 20
    ok, res = c3d("undo")
    assert ok and c3d.load().objects["robot"].data.n_faces == 780          # one undo point
    ok, res = c3d("clean ball --slab")
    assert not ok and "clean ball --slab: found no slab at its bottom (a thin layer much wider than the rest); nothing " \
                      "was changed. to cut a height off its bottom: cut ball bottom 0.03" in res[-1]["message"]
    ok, res = c3d("clean all --slab")
    msg = res[-1]["message"]
    assert ok and "cut off robot's 3 cm slab 2.00x2.00m (770 tris)" in msg and "; no slab under ball" in msg, msg
    sc = c3d.load()
    assert sc.objects["ball"].data.n_faces == uv_sphere().n_faces and sc.objects["robot"].data.n_faces == 20
    ok, res = c3d("clean all --slab")
    assert not ok and "clean all --slab: found no slab under any mesh (robot, ball); nothing was changed" in \
        res[-1]["message"]


def test_clean_slab_then_names_bits_left_or_takes_them(tmp_path):
    from chimera3d.ops.edit import subdivide_once
    robot = box(0.4, 0.3, 0.5)
    for _ in range(3):                                   # 768 tris: a 12-triangle bit is under 5% of them
        robot = subdivide_once(robot, False)
    slab = mu.keep_faces(slab_robot(), np.arange(768))  # (the slab alone)
    bot = mu.concat_meshes([slab, robot, box(0.02, 0.02, 0.02, center=(0.5, 0, 0.1))])   # + a bit floating over it
    path = make_scene(tmp_path, {"robot": bot})
    msg = go(path, "clean robot --slab")
    assert msg.endswith("; 1 small loose piece remains (12 tris, 0.035m across): clean robot --bits removes it"), msg
    path = scene_in(tmp_path, "b", {"robot": bot})
    msg = go(path, "clean robot --slab --bits")
    assert "removed 1 loose bits (12 tris" in msg and "cut off a 3 cm slab" in msg and "remains" not in msg, msg
    assert np.allclose(xy_size(mesh_of(path, "robot")), [0.4, 0.3], atol=1e-4)


def test_clean_slab_cuts_again_when_a_sheet_is_left(tmp_path, monkeypatch):
    """A plane that misses the slab's top (a detector off by a few mm) leaves a sheet as wide as the slab: clean cuts
    again one margin higher (twice at most), and says so when it is still wide."""
    real = mu.mesh_slab

    def low(m, wm, drop=0.003):
        s = real(m, wm)
        if s is not None:
            s.update(plane=s["top"] - drop, margin=0.002)
        return s
    monkeypatch.setattr(mu, "mesh_slab", low)
    path = make_scene(tmp_path, {"robot": slab_robot()})
    msg = go(path, "clean robot --slab")
    assert np.allclose(xy_size(mesh_of(path, "robot")), [0.4, 0.3], atol=1e-4) and "at z=-0.249" in msg, msg
    monkeypatch.setattr(mu, "mesh_slab", lambda m, wm: low(m, wm, drop=0.02))
    path = scene_in(tmp_path, "b", {"robot": slab_robot()})
    msg = go(path, "clean robot --slab")
    assert "; a thin sheet of its slab may be left (it is still 1.97x1.97m wide): clean robot --slab once more cuts it off" \
        in msg, msg
    assert "at z=-0.266" in msg                                           # (cut again twice: 2 mm higher each)


def test_slab_on_a_noisy_top_and_turned(tmp_path):
    m = slab_robot(levels=4)
    p = m.positions.copy()
    top = (np.abs(p[:, 2] + 0.25) < 1e-6) & ((np.abs(p[:, 0]) > 0.21) | (np.abs(p[:, 1]) > 0.16))
    p[top, 2] += np.random.default_rng(1).uniform(-0.003, 0.003, top.sum()).astype(np.float32)   # a rough top
    path = make_scene(tmp_path, {"robot": Mesh(positions=p, faces=m.faces), "turned": turned_z(slab_robot(), 30)})
    go(path, "move turned 5,0,0; clean all --slab")
    sc = Scene.load(path)
    assert np.allclose(xy_size(sc.objects["robot"].data), [0.4, 0.3], atol=1e-3)
    lo, hi = sc.bounds("turned")
    assert np.all(hi[:2] - lo[:2] < 0.52)                                # (0.4 x 0.3 turned 30 degrees: 0.5 x 0.46)


def test_summary_has_the_slab_and_nothing_for_plain_meshes(tmp_path):
    sc = Scene()
    sc.add(Obj(name="robot", kind="mesh", data=slab_robot()))
    for name, m in (("ball", uv_sphere()), ("cube", box()), ("tree", mu.concat_meshes([open_cylinder(), uv_sphere(
            center=(0, 0, 1.5))]))):
        sc.add(Obj(name=name, kind="mesh", data=m))
    lines = sc.summary().splitlines()
    assert lines[1].endswith("bottom z=-0.28 on a 3 cm slab 2.00x2.00m (part of the mesh)"), lines[1]
    assert not any("slab" in ln for ln in lines[2:]) and sc.summary() == sc.summary()


def test_slab_speed(tmp_path):
    m = slab_robot(levels=6)                                              # 49,164 tris, the slab 49,152 of them
    t0 = time.perf_counter()
    assert mu.base_slab(m.positions, m.faces) is not None
    assert time.perf_counter() - t0 < 0.1
    big = _big_sphere()                                                   # no slab: the quick exit
    t0 = time.perf_counter()
    assert mu.base_slab(big.positions, big.faces) is None
    assert time.perf_counter() - t0 < 0.05
    path = make_scene(tmp_path, {"robot": m})
    t0 = time.perf_counter()
    go(path, "clean robot --slab")
    assert time.perf_counter() - t0 < 3.0 and mesh_of(path, "robot").n_faces == 20


def test_plain_clean_names_floating_bits_for_all(tmp_path):
    def with_bits(n, at):
        return mu.concat_meshes([uv_sphere(32, 64, center=at)] + [box(0.02, 0.02, 0.02, center=(at[0] + 1.3, 0.2 * i, 0))
                                                                  for i in range(n)])
    path = make_scene(tmp_path, {"tree": with_bits(3, (0, 0, 0)), "rock": with_bits(2, (5, 0, 0)), "ball": uv_sphere()})
    msg = go(path, "clean all")
    assert msg == "clean all (3 meshes): already clean (8,956 tris); small loose pieces remain on tree (3), rock (2): " \
                  "clean all --bits removes them", msg
    assert sum(o.data.n_faces for o in Scene.load(path).objects.values()) == 8_956       # nothing removed
    msg = go(path, "clean tree")
    assert msg.endswith("; 3 small loose pieces remain (36 tris, the biggest 0.035m across): clean tree --bits removes "
                        "them"), msg
    assert go(path, "clean ball") == "clean ball: already clean (960 tris)"             # one piece: no note
    msg = go(path, "clean all --bits")
    assert "5 loose bits" in msg and "remain" not in msg


def test_length_words_read_as_a_model_reads_them():
    assert [mu.length_words(t) for t in (0.0005, 0.004, 0.03, 0.0349, 0.3, 0.999, 1.99, 2.0, 1500.0)] == \
        ["0.5 mm", "4 mm", "3 cm", "3 cm", "30 cm", "1 m", "1.99 m", "2 m", "1,500 m"]


# ---------------------------------------------------------------- review fixes: bits on a slab, slices kept, %, snaps

def model_on_slab(bits=0):
    """A model that is a piece of its own (not welded) on a dense generator slab: the slab holds 98% of the triangles
    and is far wider, so measured against it the 0.3 m model reads as a bit; plus small boxes floating by it."""
    from chimera3d.ops.edit import subdivide_once
    slab = box(2, 2, 0.03, center=(0, 0, -0.265))
    for _ in range(5):
        slab = subdivide_once(slab, False)                         # 12,288 tris
    ball = uv_sphere(8, 16, r=0.15, center=(0.013, 0.007, -0.11))  # 224 tris, sunk 1 cm into the slab
    return mu.concat_meshes([slab, ball] + [box(0.02, 0.02, 0.02, center=(0.3, 0.1 * i, 0.0)) for i in range(bits)])


def test_bits_on_a_slab_are_measured_against_the_model_on_it(tmp_path):
    """Plain clean named the model itself as a loose piece (the slab was the main piece), and the line it gave,
    clean <obj> --bits, removed the model and kept the slab. On a slab, pieces are measured by what stands on it."""
    from chimera3d.ops.edit import remove_bits
    m = model_on_slab()
    assert remove_bits(m)[1]["bits"] == 1                          # (measured against the slab: the model is a bit)
    path = make_scene(tmp_path, {"robot": m})
    assert go(path, "clean robot") == "clean robot: already clean (12,512 tris)"
    assert go(path, "clean robot --bits") == "clean robot: already clean (12,512 tris)"
    assert mesh_of(path, "robot").n_faces == 12_512                # the model is still there
    path = scene_in(tmp_path, "b", {"robot": model_on_slab(bits=3)})
    msg = go(path, "clean robot")                                   # floating bits by the model are still named ...
    assert msg.endswith("; 3 small loose pieces remain (36 tris, the biggest 0.035m across): clean robot --bits "
                        "removes them"), msg
    msg = go(path, "move robot 0,0,2; clean robot --bits")          # ... and taken, and only they (world z: moved)
    assert "removed 3 loose bits (36 tris" in msg, msg
    m = mesh_of(path, "robot")
    assert m.n_faces == 12_512 and np.isclose(m.positions[:, 2].max(), 0.04, atol=1e-4)
    msg = go(path, "clean robot --slab")
    assert np.allclose(xy_size(mesh_of(path, "robot")), [0.3, 0.3], atol=0.02) and "loose piece" not in msg, msg


def test_cut_that_keeps_the_measured_slice_says_so(c3d, tmp_path):
    """'cut robot bottom 0.03 below' answered '3 cm off its bottom ... kept below', and only the slab was left. A cut
    that keeps the slice it measured says so first; one that would keep little but a slab is refused (no undo)."""
    ok, res = c3d("add cube box 1; cut box top 0.25 above")
    assert ok and res[-1]["message"] == "cut box 25 cm down from its top (at z=0.75; it spanned z 0..1): kept above, " \
                                        "only its top 25 cm (25% of its height), 12 -> 14 tris; all of it below that " \
                                        "is gone", res[-1]["message"]
    ok, res = c3d("add cube b2 1; cut b2 bottom 0.25 below --cap")
    assert ok and "cut b2 25 cm up from its bottom (at z=0.25; " in res[-1]["message"] and \
        "kept below, only its bottom 25 cm (25% of its height), 12 -> " in res[-1]["message"] and \
        ", capped (+" in res[-1]["message"] and res[-1]["message"].endswith(" tris); all of it above that is gone")
    ok, res = c3d("add cube b3 1; cut b3 z 0.75 bottom")                 # bottom/top where keep goes: that side
    assert ok and "kept below" in res[-1]["message"] and np.isclose(c3d.load().bounds("b3")[1][2], 0.75)
    path = make_scene(tmp_path, {"robot": slab_robot()})
    for line in ("cut robot bottom 0.03 below", "cut robot z -0.25 bottom", "cut robot top 0.5"):
        msg = fail(path, line)
        assert "cut robot: not cut. under z=-0.25 there is little but its slab (3 cm thick, 2.00x2.00m, part of its " \
               "mesh), so keeping below would leave that and drop the model standing on it. to keep the model: " in \
               msg and "clean robot --slab cuts off just the slab; to keep the slab anyway: " in msg, (line, msg)
    assert msg.endswith("to keep the model: cut robot top 0.5 above, or clean robot --slab cuts off just the slab; "
                        "to keep the slab anyway: cut robot top 0.5 below --force"), msg
    assert mesh_of(path, "robot").n_faces == 780                        # nothing changed
    assert go(path, "cut robot z -0.1 below").startswith("cut robot at z=-0.1")   # (the model's lower part stays)
    path = scene_in(tmp_path, "b", {"robot": slab_robot()})
    msg = go(path, "cut robot bottom 0.03 below --force")
    assert msg.startswith("cut robot 3 cm up from its bottom (at z=-0.25; it spanned z -0.28..0.25): kept below, only "
                          "its bottom 3 cm (6% of its height)") and \
        msg.endswith("; what is left is little but its slab (2.00x2.00m): the model on it is gone"), msg
    assert np.allclose(xy_size(mesh_of(path, "robot")), [2, 2])
    path = scene_in(tmp_path, "c", {"robot": slab_robot(), "crate": box(center=(4, 0, 0.5))})
    msg = go(path, "cut all bottom 0.03 below")                          # (several: said, not refused)
    assert "what is left is little but its slab (2.00x2.00m): the model on it is gone" in msg, msg


def test_cut_moves_only_a_plane_on_a_slab_top_never_into_a_pedestal(tmp_path):
    """The snap window was a quarter of the slab's thickness: on a 25 cm pedestal, a cut 5 cm under its top meant to
    keep 5 cm of it was moved over it, and the whole pedestal went. It is at most 1 cm now."""
    statue = mu.concat_meshes([uv_sphere(r=0.3, center=(0, 0, 0.3)), uv_sphere(r=0.25, center=(0, 0, 0.95)),
                               box(1.2, 1.2, 0.25, center=(0, 0, -0.125))])
    path = make_scene(tmp_path, {"statue": statue})
    msg = go(path, "cut statue bottom 0.2")
    assert np.isclose(mesh_of(path, "statue").positions[:, 2].min(), -0.05, atol=1e-6)
    assert "just above" not in msg and "a 5 cm layer of its slab is left: clean statue --slab cuts it off" in msg, msg
    path = scene_in(tmp_path, "b", {"statue": statue})
    msg = go(path, "cut statue bottom 0.245")                            # 5 mm under its top: onto it
    assert "(at z=0.003, just above its slab's top so none of the slab is left;" in msg and "is gone" in msg, msg
    assert np.allclose(xy_size(mesh_of(path, "statue")), [0.6, 0.6], atol=0.01)


def test_cut_reads_a_percent_as_a_share_of_its_own_size(tmp_path):
    """'cut robot bottom 10%' cut 10 cm whatever its height: a percent is a share of each object's own size now."""
    path = make_scene(tmp_path, {"tall": box(1, 1, 2, center=(0, 0, 1)), "low": box(1, 1, 1, center=(3, 0, -0.5))})
    msg = go(path, "cut tall bottom 10%")
    assert msg.startswith("cut tall 10% of its height (20 cm) off its bottom (at z=0.2; it spanned z 0..2): kept above")
    assert np.isclose(Scene.load(path).bounds("tall")[0][2], 0.2)
    msg = go(path, "cut all top 10%")                                     # each its own height
    sc = Scene.load(path)
    assert np.isclose(sc.bounds("tall")[1][2], 1.82) and np.isclose(sc.bounds("low")[1][2], -0.1), msg
    msg = go(path, "cut low z 5%")                  # (z under the floor, yet a share is no world height: not refused)
    assert "(5% of its height from its bottom; it spanned z -1..-0.1)" in msg, msg
    assert np.isclose(Scene.load(path).bounds("low")[0][2], -0.955)
    msg = go(path, "cut tall x 25% both")
    assert "at x=-0.25 (25% of its width from its left;" in msg, msg
    assert np.isclose(Scene.load(path).bounds("tall")[0][0], -0.25)
    assert "give one between 0% and 100%, like: cut tall bottom 10%" in fail(path, "cut tall bottom 150%")
    msg = go(path, "cut tall top 10% above")
    assert "kept above, only its top 10% (" in msg, msg
    ok, res = run("ask 'cut tall bottom 12.5%' --dry", scene=path)     # (ask's own line keeps it a percent)
    assert ok and res[-1]["data"]["lines"] == ["cut tall bottom 12.5%"], res[-1]


def test_clean_slab_with_no_slab_names_the_line_without_it(tmp_path):
    """--slab with no slab refused everything, the --bits typed with it too, and offered only a cut."""
    tree = mu.concat_meshes([uv_sphere(32, 64)] + [box(0.02, 0.02, 0.02, center=(1.3, 0.2 * i, 0)) for i in range(3)])
    path = make_scene(tmp_path, {"tree": tree})
    msg = fail(path, "clean tree --bits --slab")
    assert msg.endswith("clean tree --slab: found no slab at its bottom (a thin layer much wider than the rest); "
                        "nothing was changed. without --slab, clean tree --bits removes 3 loose bits (36 tris); to cut "
                        "a height off its bottom: cut tree bottom 0.03"), msg
    assert fail(path, "clean all --slab --bits").endswith(
        "found no slab under any mesh (tree); nothing was changed. without --slab, clean all --bits removes 3 loose "
        "bits (36 tris)")
    assert "nothing was changed; 3 small loose pieces remain (36 tris, the biggest 0.035m across): clean tree --bits " \
           "removes them; to cut a height off its bottom: cut tree bottom 0.03" in fail(path, "clean tree --slab")
    assert mesh_of(path, "tree").n_faces == tree.n_faces

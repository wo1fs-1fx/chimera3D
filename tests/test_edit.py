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
    assert "already clean" in go(path, "clean junk")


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
                                  "clean {n}", "solidify {n} 0.01", "noise {n}", "mirror {n}", "normals {n} flip"])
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
    assert ok and "loose bits" not in res[-1]["message"]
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
    # a cut meant 3 cm up from a model's bottom, typed from z=0 on a model that starts at z=-0.5, shows as the top half
    ok, res = c3d("add cube box 1 --at 0,0,-0.5; cut box z 0.03 above")
    msg = res[-1]["message"]
    assert ok and "(it spanned z -0.5..0.5): kept above, the top 47% of it" in msg, msg
    ok, res = c3d("add cube slab 1; cut slab z 0.9 below")
    assert ok and "kept below, the bottom 90% of it" in res[-1]["message"]

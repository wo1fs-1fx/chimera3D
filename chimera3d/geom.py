"""Shape generators and 2D polygon helpers for Chimera3D (pure numpy, no registry).

Every generator returns a :class:`~chimera3d.scene.Mesh` centred on its bounding-box
centre at the origin, in metres, Z up, -Y front. Triangles wind counter-clockwise seen
from outside, so face normals point out. Each mesh carries per-vertex normals and uvs in
0..1 (the icosphere's seam column may reach u=1.05, like any spherical map).

Vertices are split where a hard edge or a uv seam needs it (a cube has 24 vertices),
so "is it closed?" is answered by :func:`open_edges`, which welds by position first.

:func:`triangulate_polygon` ear-clips a polygon with holes (holes bridged after Eberly,
with the clean-up passes mapbox/earcut uses for bad input).
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .scene import Mesh

TAU = 2.0 * math.pi

__all__ = [
    "box", "plane", "grid", "disc", "uv_sphere", "icosphere", "cylinder", "cone", "torus",
    "capsule", "pyramid", "tube", "center_bbox", "scale_mesh", "mesh_bounds", "weld_ids",
    "open_edges", "signed_volume", "polygon_area", "triangulate_polygon",
]


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ln = np.linalg.norm(v, axis=-1, keepdims=True)
    ln[ln == 0] = 1.0
    return v / ln


def mesh_bounds(mesh: Mesh) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if mesh.n_verts == 0:
        return None
    p = mesh.positions.astype(np.float64)
    return p.min(axis=0), p.max(axis=0)


def center_bbox(mesh: Mesh) -> Mesh:
    """Shift a mesh so its bounding-box centre is the origin (in place; returns it)."""
    b = mesh_bounds(mesh)
    if b is not None:
        c = (b[0] + b[1]) / 2.0
        mesh.positions = (mesh.positions.astype(np.float64) - c).astype(np.float32)
    return mesh


def scale_mesh(mesh: Mesh, s) -> Mesh:
    """Scale by a number or (sx, sy, sz) about the origin; normals follow (inverse transpose)."""
    s = np.broadcast_to(np.asarray(s, dtype=np.float64), (3,)).copy()
    s[np.abs(s) < 1e-12] = 1e-12
    mesh.positions = (mesh.positions.astype(np.float64) * s).astype(np.float32)
    if mesh.normals is not None:
        mesh.normals = _unit(mesh.normals.astype(np.float64) / s).astype(np.float32)
    if np.prod(np.sign(s)) < 0:  # mirrored: keep faces pointing out
        mesh.faces = np.ascontiguousarray(mesh.faces[:, [0, 2, 1]])
    return mesh


def _finish(pos, faces, nrm, uv, smooth=True) -> Mesh:
    m = Mesh(positions=np.asarray(pos, dtype=np.float64), faces=np.asarray(faces, dtype=np.int64),
             normals=_unit(nrm), uvs=np.asarray(uv, dtype=np.float64), smooth=smooth)
    return center_bbox(m)


# --------------------------------------------------------------------------
# surfaces of revolution (sphere, cylinder, cone, torus, capsule, tube, disc)
# --------------------------------------------------------------------------

def _revolve(strips, segments: int):
    """Revolve profiles around Z.

    strips: list of (profile, uv_mode, rmax). A profile is a (K,5) array of rows
    (r, z, nr, nz, v), listed so that the normal (nr, nz) is the profile direction turned
    90 degrees counter-clockwise in the (r, z) plane; that makes every face point outward.
    A row with r == 0 at either end becomes a pole. uv_mode 'cyl' wraps u around (seam
    column duplicated, one pole vertex per segment); 'planar' maps x,y onto 0..1 using rmax.
    Each strip gets its own vertices, so strips meet at hard edges.
    """
    S = max(3, int(segments))
    P, N, UV, F = [], [], [], []
    base = 0
    jj = np.arange(S)
    for prof, mode, rmax in strips:
        prof = np.asarray(prof, dtype=np.float64).reshape(-1, 5)
        K = len(prof)
        cyl = mode == "cyl"
        ncol = S + 1 if cyl else S
        rows = []
        count = 0
        for k in range(K):
            r, z, nr, nz, v = prof[k]
            pole = (k == 0 or k == K - 1) and abs(r) <= 1e-12
            if pole:
                ph = TAU * (jj + 0.5) / S if cyl else np.zeros(1)
                u = (jj + 0.5) / S if cyl else None
            else:
                ph = TAU * np.arange(ncol) / S
                u = np.arange(ncol) / S if cyl else None
            n = len(ph)
            c, s = np.cos(ph), np.sin(ph)
            if not pole:  # exact seam / quarter values keep extents exact
                c[np.abs(c) < 1e-15] = 0.0
                s[np.abs(s) < 1e-15] = 0.0
            P.append(np.stack([r * c, r * s, np.full(n, z)], axis=1))
            N.append(np.stack([nr * c, nr * s, np.full(n, nz)], axis=1))
            if cyl:
                UV.append(np.stack([u, np.full(n, v)], axis=1))
            else:
                rm = rmax if rmax and rmax > 0 else 1.0
                UV.append(np.stack([0.5 + 0.5 * r * c / rm, 0.5 + 0.5 * r * s / rm], axis=1))
            rows.append((base + count, n, pole))
            count += n
        for k in range(K - 1):
            s0, n0, p0 = rows[k]
            s1, n1, p1 = rows[k + 1]
            if p0 and p1:
                continue
            if p0:
                pole = s0 + (jj if n0 > 1 else 0)
                b = s1 + jj % n1
                c_ = s1 + (jj + 1) % n1
                F.append(np.stack([pole * np.ones_like(jj), b, c_], axis=1))
            elif p1:
                a = s0 + jj % n0
                d = s0 + (jj + 1) % n0
                pole = s1 + (jj if n1 > 1 else 0)
                F.append(np.stack([a, pole * np.ones_like(jj), d], axis=1))
            else:
                a = s0 + jj % n0
                d = s0 + (jj + 1) % n0
                b = s1 + jj % n1
                c_ = s1 + (jj + 1) % n1
                F.append(np.stack([a, b, c_], axis=1))
                F.append(np.stack([a, c_, d], axis=1))
        base += count
    return (np.concatenate(P), np.concatenate(F).astype(np.int64), np.concatenate(N), np.concatenate(UV))


def _cap(r: float, z: float, up: bool, rmax: float):
    """Flat disc profile at height z facing +Z (up) or -Z."""
    if up:
        return ([(0.0, z, 0.0, 1.0, 0.0), (r, z, 0.0, 1.0, 0.0)], "planar", rmax)
    return ([(r, z, 0.0, -1.0, 0.0), (0.0, z, 0.0, -1.0, 0.0)], "planar", rmax)


def uv_sphere(radius: float = 0.5, segments: int = 32, rings: int = 16) -> Mesh:
    rings = max(2, int(rings))
    th = np.linspace(0.0, math.pi, rings + 1)
    st, ct = np.sin(th), np.cos(th)
    st[0] = st[-1] = 0.0
    prof = np.stack([radius * st, radius * ct, st, ct, 1.0 - th / math.pi], axis=1)
    return _finish(*_revolve([(prof, "cyl", radius)], segments))


def cylinder(radius: float = 0.5, height: float = 1.0, segments: int = 32, caps: bool = True) -> Mesh:
    h = height / 2.0
    strips = [([(radius, h, 1.0, 0.0, 1.0), (radius, -h, 1.0, 0.0, 0.0)], "cyl", radius)]
    if caps:
        strips += [_cap(radius, h, True, radius), _cap(radius, -h, False, radius)]
    return _finish(*_revolve(strips, segments))


def cone(radius: float = 0.5, height: float = 1.0, segments: int = 32, radius_top: float = 0.0) -> Mesh:
    """Cone (radius_top 0) or frustum. Side normals are exact for the slant."""
    h = height / 2.0
    rt = max(0.0, float(radius_top))
    n = _unit(np.array([height, radius - rt]))
    strips = [([(rt, h, n[0], n[1], 1.0), (radius, -h, n[0], n[1], 0.0)], "cyl", radius),
              _cap(radius, -h, False, radius)]
    if rt > 1e-12:
        strips.append(_cap(rt, h, True, rt))
    return _finish(*_revolve(strips, segments))


def torus(major: float = 0.4, minor: float = 0.1, segments: int = 48, sides: int = 16) -> Mesh:
    sides = max(3, int(sides))
    minor = min(float(minor), 0.98 * float(major))
    th = -TAU * np.arange(sides + 1) / sides
    c, s = np.cos(th), np.sin(th)
    c[np.abs(c) < 1e-15] = 0.0
    s[np.abs(s) < 1e-15] = 0.0
    prof = np.stack([major + minor * c, minor * s, c, s, np.arange(sides + 1) / sides], axis=1)
    return _finish(*_revolve([(prof, "cyl", major + minor)], segments))


def capsule(radius: float = 0.25, height: float = 1.0, segments: int = 32, rings: int = 8) -> Mesh:
    """Pill: a cylinder with hemispherical ends; height is the total height."""
    rings = max(2, int(rings))
    height = max(float(height), 2.0 * radius)
    hc = (height - 2.0 * radius) / 2.0
    th1 = np.linspace(0.0, math.pi / 2, rings + 1)
    th2 = np.linspace(math.pi / 2, math.pi, rings + 1)
    if hc <= 1e-9:
        th2 = th2[1:]
        hc = 0.0
    th = np.concatenate([th1, th2])
    zoff = np.concatenate([np.full(len(th1), hc), np.full(len(th2), -hc)])
    st, ct = np.sin(th), np.cos(th)
    st[0] = st[-1] = 0.0
    z = zoff + radius * ct
    v = (z + height / 2.0) / height
    prof = np.stack([radius * st, z, st, ct, v], axis=1)
    return _finish(*_revolve([(prof, "cyl", radius)], segments))


def tube(outer: float = 0.5, inner: float = 0.4, height: float = 1.0, segments: int = 32) -> Mesh:
    """Pipe / ring with wall thickness (outer - inner)."""
    inner = min(max(0.0, float(inner)), 0.98 * float(outer))
    if inner <= 1e-9:
        return cylinder(outer, height, segments)
    h = height / 2.0
    strips = [
        ([(outer, h, 1.0, 0.0, 1.0), (outer, -h, 1.0, 0.0, 0.0)], "cyl", outer),
        ([(outer, -h, 0.0, -1.0, 0.0), (inner, -h, 0.0, -1.0, 0.0)], "planar", outer),
        ([(inner, -h, -1.0, 0.0, 0.0), (inner, h, -1.0, 0.0, 1.0)], "cyl", outer),
        ([(inner, h, 0.0, 1.0, 0.0), (outer, h, 0.0, 1.0, 0.0)], "planar", outer),
    ]
    return _finish(*_revolve(strips, segments))


def disc(radius: float = 0.5, segments: int = 32) -> Mesh:
    """Flat circle in the XY plane facing +Z."""
    return _finish(*_revolve([_cap(radius, 0.0, True, radius)], segments))


# --------------------------------------------------------------------------
# flat-faced shapes
# --------------------------------------------------------------------------

def box(sx: float = 1.0, sy: float = 1.0, sz: float = 1.0) -> Mesh:
    """Cuboid with 24 vertices (4 per face), each face uv-mapped 0..1, flat shaded."""
    h = np.array([sx, sy, sz], dtype=np.float64) / 2.0
    # (normal, u axis, v axis): u x v = normal, so corners listed (-u-v, +u-v, +u+v, -u+v) wind CCW
    defs = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
            ((0, 1, 0), (-1, 0, 0), (0, 0, 1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
            ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (1, 0, 0), (0, -1, 0))]
    P, N, UV, F = [], [], [], []
    for i, (n, u, v) in enumerate(defs):
        n, u, v = (np.array(a, dtype=np.float64) for a in (n, u, v))
        c = n * h
        du, dv = u * h, v * h
        du = u * np.abs(du).sum()
        dv = v * np.abs(dv).sum()
        P += [c - du - dv, c + du - dv, c + du + dv, c - du + dv]
        N += [n] * 4
        UV += [(0, 0), (1, 0), (1, 1), (0, 1)]
        F += [(4 * i, 4 * i + 1, 4 * i + 2), (4 * i, 4 * i + 2, 4 * i + 3)]
    return _finish(P, F, N, UV, smooth=False)


def plane(sx: float = 1.0, sy: float = 1.0) -> Mesh:
    """Flat rectangle in the XY plane facing +Z (2 triangles)."""
    x, y = sx / 2.0, sy / 2.0
    P = [(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0)]
    return _finish(P, [(0, 1, 2), (0, 2, 3)], [(0, 0, 1)] * 4, [(0, 0), (1, 0), (1, 1), (0, 1)])


def grid(sx: float = 1.0, sy: float = 1.0, nx: int = 10, ny: int = 10) -> Mesh:
    """Subdivided plane facing +Z with nx * ny quads."""
    nx, ny = max(1, int(nx)), max(1, int(ny))
    u = np.linspace(0.0, 1.0, nx + 1)
    v = np.linspace(0.0, 1.0, ny + 1)
    U, V = np.meshgrid(u, v)
    P = np.stack([(U - 0.5) * sx, (V - 0.5) * sy, np.zeros_like(U)], axis=-1).reshape(-1, 3)
    idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    N = np.tile([0.0, 0.0, 1.0], (len(P), 1))
    return _finish(P, F, N, np.stack([U, V], -1).reshape(-1, 2))


def pyramid(base: float = 1.0, height: float = 1.0, sides: int = 4) -> Mesh:
    """Pyramid on a regular polygon base (4 sides = square base of width `base`), flat shaded."""
    n = max(3, int(sides))
    R = (base / 2.0) / math.cos(math.pi / n)
    a0 = -math.pi / 2 + math.pi / n                 # front edge parallel to X
    ang = a0 + TAU * np.arange(n) / n
    h = height / 2.0
    ring = np.stack([R * np.cos(ang), R * np.sin(ang), np.full(n, -h)], axis=1)
    apex = np.array([0.0, 0.0, h])
    P, N, UV, F = [], [], [], []
    for k in range(n):
        p0, p1 = ring[k], ring[(k + 1) % n]
        fn = np.cross(p1 - p0, apex - p0)
        i = len(P)
        P += [p0, p1, apex]
        N += [fn] * 3
        UV += [(0, 0), (1, 0), (0.5, 1)]
        F.append((i, i + 1, i + 2))
    i0 = len(P)
    for k in range(n):
        P.append(ring[k])
        N.append((0, 0, -1))
        UV.append((0.5 + 0.5 * math.cos(ang[k]), 0.5 - 0.5 * math.sin(ang[k])))
    for k in range(1, n - 1):
        F.append((i0, i0 + k + 1, i0 + k))
    m = _finish(P, F, N, UV, smooth=False)
    b = mesh_bounds(m)
    w = float(max(b[1][0] - b[0][0], b[1][1] - b[0][1]))
    if w > 0 and abs(w - base) > 1e-9:      # odd side counts: fit the base width into `base`
        scale_mesh(m, (base / w, base / w, 1.0))
    return center_bbox(m)


def icosphere(radius: float = 0.5, subdivisions: int = 3) -> Mesh:
    """Geodesic sphere (poles on Z, like Blender). Level n has 20 * 4^n triangles."""
    lv = int(min(max(int(subdivisions), 0), 6))
    zr, rr = 1.0 / math.sqrt(5.0), 2.0 / math.sqrt(5.0)
    V = [(0.0, 0.0, 1.0)]
    V += [(rr * math.cos(TAU * k / 5), rr * math.sin(TAU * k / 5), zr) for k in range(5)]
    V += [(rr * math.cos(TAU * k / 5 + math.pi / 5), rr * math.sin(TAU * k / 5 + math.pi / 5), -zr) for k in range(5)]
    V.append((0.0, 0.0, -1.0))
    V = np.array(V, dtype=np.float64)
    F = []
    for k in range(5):
        k1 = (k + 1) % 5
        F += [(0, 1 + k, 1 + k1), (1 + k, 6 + k, 1 + k1), (1 + k1, 6 + k, 6 + k1), (11, 6 + k1, 6 + k)]
    F = np.array(F, dtype=np.int64)
    for _ in range(lv):
        E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        Es = np.sort(E, axis=1)
        uniq, inv = np.unique(Es, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        mid = _unit(V[uniq[:, 0]] + V[uniq[:, 1]])
        m = (len(V) + inv).reshape(3, -1)
        ab, bc, ca = m[0], m[1], m[2]
        a, b, c = F[:, 0], F[:, 1], F[:, 2]
        V = np.concatenate([V, mid])
        F = np.concatenate([np.stack([a, ab, ca], 1), np.stack([b, bc, ab], 1),
                            np.stack([c, ca, bc], 1), np.stack([ab, bc, ca], 1)])
    # orientation check (all outward)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = (fn * V[F].mean(axis=1)).sum(1) < 0
    F[flip] = F[flip][:, [0, 2, 1]]
    # spherical uvs, unwrapped per face (seam) and with pole corners at their face's middle
    u = (0.5 + np.arctan2(V[:, 1], V[:, 0]) / TAU) % 1.0
    v = 0.5 + np.arcsin(np.clip(V[:, 2], -1, 1)) / math.pi
    cu = u[F]
    cv = v[F]
    pole = np.abs(V[F][:, :, 2]) > 1 - 1e-9
    rows = np.arange(len(F))
    base_u = cu[rows, np.argmax(~pole, axis=1)]
    cu = base_u[:, None] + (((cu - base_u[:, None] + 0.5) % 1.0) - 0.5)
    npole = np.maximum((~pole).sum(1), 1)
    mean_np = (cu * ~pole).sum(1) / npole
    cu = np.where(pole, mean_np[:, None], cu)
    mu = cu.mean(1)
    cu = cu - (mu > 1.0)[:, None] + (mu < 0.0)[:, None]
    key = np.stack([F.reshape(-1), np.round(cu.reshape(-1) * 1e6).astype(np.int64),
                    np.round(cv.reshape(-1) * 1e6).astype(np.int64)], axis=1)
    uniq, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    vid = uniq[:, 0]
    P = V[vid] * radius
    UV = np.stack([cu.reshape(-1)[first], cv.reshape(-1)[first]], axis=1)
    return _finish(P, inv.reshape(-1, 3), V[vid], UV)


# --------------------------------------------------------------------------
# closedness / orientation checks
# --------------------------------------------------------------------------

def weld_ids(positions, tol: Optional[float] = None) -> np.ndarray:
    """One id per distinct position (positions closer than tol share an id)."""
    p = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    if len(p) == 0:
        return np.zeros(0, dtype=np.int64)
    if tol is None:
        ext = float(np.ptp(p, axis=0).max()) if len(p) > 1 else 1.0
        tol = max(ext, 1e-9) * 1e-6
    q = np.floor(p / tol + 0.5).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    return inv.reshape(-1)


def open_edges(mesh: Mesh, tol: Optional[float] = None) -> int:
    """Directed edges (after welding by position) that have no partner running the other way.
    0 means closed (watertight) and consistently wound."""
    if mesh.n_faces == 0:
        return 0
    ids = weld_ids(mesh.positions, tol)
    f = ids[mesh.faces]
    a = f.reshape(-1)
    b = f[:, [1, 2, 0]].reshape(-1)
    keep = a != b
    a, b = a[keep], b[keep]
    n = int(ids.max()) + 1
    fwd = a * n + b
    rev = b * n + a
    keys, cnt = np.unique(fwd, return_counts=True)
    rkeys, rcnt = np.unique(rev, return_counts=True)
    pos = np.searchsorted(keys, rkeys)
    pos = np.clip(pos, 0, len(keys) - 1)
    match = np.where(keys[pos] == rkeys, cnt[pos], 0)   # count of a->b for each reversed key
    # for every key k=(b->a) in rev, rcnt = how many a->b ... compare counts both ways
    return int(np.abs(rcnt - match).sum())


def signed_volume(mesh: Mesh) -> float:
    """Volume by the divergence theorem: positive when the faces point outward."""
    if mesh.n_faces == 0:
        return 0.0
    p = mesh.positions.astype(np.float64)
    f = mesh.faces
    return float(np.einsum("ij,ij->i", p[f[:, 0]], np.cross(p[f[:, 1]], p[f[:, 2]])).sum() / 6.0)


# --------------------------------------------------------------------------
# 2D polygons: area and ear-clipping triangulation with holes
# --------------------------------------------------------------------------

def polygon_area(p) -> float:
    """Signed area (positive = counter-clockwise)."""
    p = np.asarray(p, dtype=np.float64).reshape(-1, 2)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return float(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)))


def _seg_cross_any(px, py, qx, qy, ax, ay, bx, by, tol) -> np.ndarray:
    """Proper intersection of segment p-q with each segment a-b (arrays)."""
    def orient(x1, y1, x2, y2, x3, y3):
        return (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
    o1 = orient(px, py, qx, qy, ax, ay)
    o2 = orient(px, py, qx, qy, bx, by)
    o3 = orient(ax, ay, bx, by, px, py)
    o4 = orient(ax, ay, bx, by, qx, qy)
    return (((o1 > tol) & (o2 < -tol)) | ((o1 < -tol) & (o2 > tol))) & \
           (((o3 > tol) & (o4 < -tol)) | ((o3 < -tol) & (o4 > tol)))


def _locally_inside(V, prev_i, a_i, next_i, b_i) -> bool:
    """Is the direction a->b inside the polygon corner (prev, a, next) of a CCW ring?"""
    ax, ay = V[a_i]
    d1x, d1y = V[next_i][0] - ax, V[next_i][1] - ay
    d2x, d2y = V[prev_i][0] - ax, V[prev_i][1] - ay
    tx, ty = V[b_i][0] - ax, V[b_i][1] - ay
    convex = d1x * d2y - d1y * d2x >= 0          # angle next -> prev (CCW) below 180
    c1 = d1x * ty - d1y * tx                     # t left of d1
    c2 = tx * d2y - ty * d2x                     # t right of d2
    if convex:
        return c1 >= 0 and c2 >= 0
    return c1 >= 0 or c2 >= 0


def _touch_splice(V, poly: List[int], hole: List[int], tol_len: float) -> Optional[List[int]]:
    """If the hole touches the ring (shares a point with a ring vertex, or has a vertex on a ring
    edge), splice it in at that point as a pinch: ..., P, h1 .. hk, M, next(P), ... (M == P)."""
    H = V[hole]
    P = np.asarray(poly)
    A = V[P]
    B = V[np.roll(P, -1)]
    lo, hi_ = H.min(axis=0) - tol_len, H.max(axis=0) + tol_len
    vin = np.nonzero(((A >= lo) & (A <= hi_)).all(axis=1))[0]          # ring vertices near the hole
    pos = hi = None
    if len(vin):
        near = np.abs(H[:, None, :] - A[vin][None, :, :]).max(axis=2) <= tol_len
        if near.any():
            hi, k = (int(x[0]) for x in np.nonzero(near))
            pj = int(vin[k])
            cands = [i for i, t in enumerate(poly) if np.abs(V[t] - V[poly[pj]]).max() <= tol_len]
            nxt_h = hole[(hi + 1) % len(hole)]
            pos = cands[0]
            for i in cands:
                if _locally_inside(V, poly[i - 1], poly[i], poly[(i + 1) % len(poly)], nxt_h):
                    pos = i
                    break
    if pos is None:
        ein = np.nonzero((np.minimum(A, B) <= hi_).all(axis=1) & (np.maximum(A, B) >= lo).all(axis=1))[0]
        if len(ein) == 0:
            return None
        Ae, D = A[ein], (B - A)[ein]
        L2 = (D * D).sum(1)
        t = ((H[:, None, :] - Ae[None, :, :]) * D[None, :, :]).sum(2) / np.maximum(L2, 1e-300)[None, :]
        proj = Ae[None, :, :] + t[:, :, None] * D[None, :, :]
        dist = np.abs(H[:, None, :] - proj).max(axis=2)
        on = (dist <= tol_len) & (t > 0) & (t < 1) & (L2[None, :] > 0)
        if not on.any():
            return None
        hi, k = (int(x[0]) for x in np.nonzero(on))
        ej = int(ein[k])
        poly = poly[:ej + 1] + [hole[hi]] + poly[ej + 1:]       # the touch point joins the ring
        pos = ej + 1
    seq = hole[hi + 1:] + hole[:hi] + [hole[hi]]
    return poly[:pos + 1] + seq + poly[pos + 1:]


def _bridge_hole(V, poly: List[int], hole: List[int], tol: float, tol_len: float) -> List[int]:
    """Splice one hole (CW) into the outer ring (CCW) through a mutually visible vertex pair."""
    touched = _touch_splice(V, poly, hole, tol_len)
    if touched is not None:
        return touched
    H = V[hole]
    m = int(np.argmax(H[:, 0]))
    M = hole[m]
    mx, my = V[M]
    P = np.asarray(poly)
    A = V[P]
    B = V[np.roll(P, -1)]
    ay, by = A[:, 1], B[:, 1]
    up = (ay <= my) & (by >= my) & (ay < by)
    den = np.where(by != ay, by - ay, 1.0)
    xi = A[:, 0] + (my - ay) * (B[:, 0] - A[:, 0]) / den
    ok = up & (xi >= mx - tol_len)
    target = None
    if ok.any():
        cand = np.nonzero(ok)[0]
        k = int(cand[np.argmin(xi[cand])])
        ix = float(xi[k])
        ka, kb = int(P[k]), int(P[(k + 1) % len(P)])
        if abs(ix - V[ka][0]) <= tol_len and abs(my - V[ka][1]) <= tol_len:
            target = ka
        elif abs(ix - V[kb][0]) <= tol_len and abs(my - V[kb][1]) <= tol_len:
            target = kb
        else:
            target = ka if V[ka][0] > V[kb][0] else kb
            # reflex vertices inside triangle (M, I, target) would block the view: take the one
            # with the smallest angle to the ray
            tx, ty = V[target]
            prv = np.roll(P, 1)
            nxt = np.roll(P, -1)
            cr = (V[P][:, 0] - V[prv][:, 0]) * (V[nxt][:, 1] - V[P][:, 1]) - \
                 (V[P][:, 1] - V[prv][:, 1]) * (V[nxt][:, 0] - V[P][:, 0])
            refl = cr <= tol
            px, py = V[P][:, 0], V[P][:, 1]

            def orient(x1, y1, x2, y2, x3, y3):
                return (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
            d1 = orient(mx, my, ix, my, px, py)
            d2 = orient(ix, my, tx, ty, px, py)
            d3 = orient(tx, ty, mx, my, px, py)
            inside = ((d1 >= -tol) & (d2 >= -tol) & (d3 >= -tol)) | ((d1 <= tol) & (d2 <= tol) & (d3 <= tol))
            inside &= refl & ~((px == tx) & (py == ty)) & ~((px == mx) & (py == my)) & (px >= mx - tol_len)
            if inside.any():
                cand = np.nonzero(inside)[0]
                ang = np.arctan2(np.abs(py[cand] - my), px[cand] - mx)
                dist = (px[cand] - mx) ** 2 + (py[cand] - my) ** 2
                order = np.lexsort((dist, np.round(ang, 12)))
                target = int(P[cand[order[0]]])
    if target is None or not _bridge_ok(V, P, M, target, tol):
        target = _visible_vertex(V, P, M, tol)
    # pick the occurrence of target whose corner the bridge enters from inside
    occ = [i for i, t in enumerate(poly) if t == target]
    pos = occ[0]
    for i in occ:
        if _locally_inside(V, poly[i - 1], poly[i], poly[(i + 1) % len(poly)], M):
            pos = i
            break
    seq = hole[m:] + hole[:m] + [M]
    return poly[:pos + 1] + seq + [poly[pos]] + poly[pos + 1:]


def _bridge_ok(V, P, M, T, tol) -> bool:
    mx, my = V[M]
    tx, ty = V[T]
    A = V[P]
    B = V[np.roll(P, -1)]
    same = ((A[:, 0] == mx) & (A[:, 1] == my)) | ((A[:, 0] == tx) & (A[:, 1] == ty)) | \
           ((B[:, 0] == mx) & (B[:, 1] == my)) | ((B[:, 0] == tx) & (B[:, 1] == ty))
    hit = _seg_cross_any(mx, my, tx, ty, A[:, 0], A[:, 1], B[:, 0], B[:, 1], tol) & ~same
    return not hit.any()


def _visible_vertex(V, P, M, tol) -> int:
    """Fallback: nearest ring vertex whose segment to M crosses no ring edge."""
    mx, my = V[M]
    d = ((V[P] - V[M]) ** 2).sum(1)
    for k in np.argsort(d, kind="stable"):
        t = int(P[k])
        if _bridge_ok(V, P, M, t, tol):
            return t
    return int(P[int(np.argmin(d))])


def triangulate_polygon(outer, holes: Sequence = ()) -> np.ndarray:
    """Triangulate a polygon with holes by ear clipping.

    outer: (n,2) points; holes: sequence of (m,2) arrays; any orientation. Returns int32
    (t,3) triangles indexing the concatenation [outer, *holes], wound counter-clockwise.
    Collinear and repeated points are allowed: zero-area triangles are kept so every
    boundary edge stays covered (needed for watertight extrusion).
    """
    rings = [np.asarray(outer, dtype=np.float64).reshape(-1, 2)]
    rings += [np.asarray(h, dtype=np.float64).reshape(-1, 2) for h in holes]
    if len(rings[0]) < 3:
        return np.zeros((0, 3), dtype=np.int32)
    V = np.concatenate(rings)
    offs = np.cumsum([0] + [len(r) for r in rings])
    ext = float(np.ptp(V, axis=0).max()) or 1.0
    tol = 1e-12 * ext * ext
    tol_len = 1e-9 * ext
    out_idx = list(range(offs[0], offs[1]))
    if polygon_area(rings[0]) < 0:
        out_idx.reverse()
    hole_lists = []
    for i, r in enumerate(rings[1:], start=1):
        if len(r) < 3:
            continue
        ids = list(range(offs[i], offs[i + 1]))
        if polygon_area(r) > 0:
            ids.reverse()
        hole_lists.append(ids)
    hole_lists.sort(key=lambda h: -float(V[h][:, 0].max()))
    poly = out_idx
    for h in hole_lists:
        poly = _bridge_hole(V, poly, h, tol, tol_len)
    tris: List[Tuple[int, int, int]] = []
    _earclip(V, poly, tris, tol, 0)
    return np.asarray(tris, dtype=np.int32).reshape(-1, 3)


def _earclip(V, poly: List[int], out: list, tol: float, depth: int) -> None:
    L = len(poly)
    if L < 3:
        return
    idx = list(poly)
    X = V[idx, 0].copy()
    Y = V[idx, 1].copy()
    xs, ys = X.tolist(), Y.tolist()
    prv = [(k - 1) % L for k in range(L)]
    nxt = [(k + 1) % L for k in range(L)]
    alive = np.ones(L, dtype=bool)
    pr, nx_ = np.array(prv), np.array(nxt)
    convex = ((X - X[pr]) * (Y[nx_] - Y) - (Y - Y[pr]) * (X[nx_] - X)) > tol

    def cross(a, b, c):
        return (xs[b] - xs[a]) * (ys[c] - ys[b]) - (ys[b] - ys[a]) * (xs[c] - xs[b])

    def emit(a, b, c):
        t = (idx[a], idx[b], idx[c])
        if t[0] != t[1] and t[1] != t[2] and t[0] != t[2]:
            out.append(t)

    def remove(b):
        a, c = prv[b], nxt[b]
        nxt[a] = c
        prv[c] = a
        alive[b] = False
        convex[a] = cross(prv[a], a, c) > tol
        convex[c] = cross(a, c, nxt[c]) > tol

    def is_ear(b):
        if not convex[b]:
            return False
        a, c = prv[b], nxt[b]
        cand = np.flatnonzero(alive & ~convex)
        if cand.size == 0:
            return True
        ax, ay, bx, by, cx, cy = xs[a], ys[a], xs[b], ys[b], xs[c], ys[c]
        px, py = X[cand], Y[cand]
        m = (px >= min(ax, bx, cx)) & (px <= max(ax, bx, cx)) & (py >= min(ay, by, cy)) & (py <= max(ay, by, cy))
        if not m.any():
            return True
        px, py = px[m], py[m]
        same = ((px == ax) & (py == ay)) | ((px == bx) & (py == by)) | ((px == cx) & (py == cy))
        d1 = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
        d2 = (cx - bx) * (py - by) - (cy - by) * (px - bx)
        d3 = (ax - cx) * (py - cy) - (ay - cy) * (px - cx)
        inside = (d1 >= -tol) & (d2 >= -tol) & (d3 >= -tol) & ~same
        return not inside.any()

    def filter_points(start):
        """Drop repeated, collinear and spike nodes (emitting zero-area triangles)."""
        changed = False
        k = start
        n = int(alive.sum())
        steps = 0
        while steps < n and int(alive.sum()) > 3:
            steps += 1
            a, c = prv[k], nxt[k]
            if (xs[k] == xs[c] and ys[k] == ys[c]) or abs(cross(a, k, c)) <= tol:
                emit(a, k, c)
                remove(k)
                changed = True
                k = a
            else:
                k = c
        return changed

    def cure(start):
        """Fix two consecutive edges that cross (only happens with self-intersecting input)."""
        k = start
        n = int(alive.sum())
        for _ in range(n):
            if int(alive.sum()) <= 3:
                return False
            a = prv[k]
            b = nxt[nxt[k]]
            k2 = nxt[k]
            if a != b and not (xs[a] == xs[b] and ys[a] == ys[b]):
                hit = _seg_cross_any(xs[a], ys[a], xs[k], ys[k], np.array([xs[k2]]), np.array([ys[k2]]),
                                     np.array([xs[b]]), np.array([ys[b]]), tol)[0]
                if hit:
                    emit(a, k, b)
                    remove(k)
                    remove(k2)
                    return True
            k = nxt[k]
        return False

    def try_split(start):
        if depth > 48:
            return False
        ring = []
        k = start
        for _ in range(int(alive.sum())):
            ring.append(k)
            k = nxt[k]
        n = len(ring)
        if n < 4:
            return False
        rx, ry = X[ring], Y[ring]
        ex, ey = np.roll(rx, -1), np.roll(ry, -1)
        xy = _XY(xs, ys)
        for i in range(n):
            a = ring[i]
            for j in range(i + 2, n - (1 if i == 0 else 0)):
                b = ring[j]
                if xs[a] == xs[b] and ys[a] == ys[b]:
                    continue
                if not (_locally_inside(xy, prv[a], a, nxt[a], b) and _locally_inside(xy, prv[b], b, nxt[b], a)):
                    continue
                same = ((rx == xs[a]) & (ry == ys[a])) | ((rx == xs[b]) & (ry == ys[b])) | \
                       ((ex == xs[a]) & (ey == ys[a])) | ((ex == xs[b]) & (ey == ys[b]))
                if (_seg_cross_any(xs[a], ys[a], xs[b], ys[b], rx, ry, ex, ey, tol) & ~same).any():
                    continue
                mx, my = (xs[a] + xs[b]) / 2.0, (ys[a] + ys[b]) / 2.0
                crossing = ((ry > my) != (ey > my)) & \
                    (mx < (ex - rx) * (my - ry) / np.where(ey != ry, ey - ry, 1.0) + rx)
                if not (int(crossing.sum()) % 2):
                    continue
                r1 = [idx[t] for t in ring[i:j + 1]]
                r2 = [idx[t] for t in ring[j:] + ring[:i + 1]]
                _earclip(V, r1, out, tol, depth + 1)
                _earclip(V, r2, out, tol, depth + 1)
                return True
        return False

    remaining = L
    k = 0
    stall = 0
    stage = 0
    while remaining > 3:
        a, c = prv[k], nxt[k]
        if is_ear(k):
            emit(a, k, c)
            remove(k)
            remaining -= 1
            k = nxt[c]
            stall = 0
            stage = 0
            continue
        k = nxt[k]
        stall += 1
        if stall < remaining:
            continue
        stall = 0
        if stage == 0:
            stage = 1
            if filter_points(k):
                remaining = int(alive.sum())
                k = int(np.flatnonzero(alive)[0])
                continue
        if stage <= 1:
            stage = 2
            if cure(k):
                remaining = int(alive.sum())
                k = int(np.flatnonzero(alive)[0])
                continue
        if stage <= 2:
            stage = 3
            if try_split(k):
                return
        # last resort: clip anyway so we always finish
        emit(prv[k], k, nxt[k])
        remove(k)
        remaining -= 1
        k = nxt[k]
        stage = 0
    if remaining == 3:
        k = int(np.flatnonzero(alive)[0])
        emit(prv[k], k, nxt[k])


class _XY:
    """Index adapter so _locally_inside can read (x, y) lists."""
    __slots__ = ("xs", "ys")

    def __init__(self, xs, ys):
        self.xs, self.ys = xs, ys

    def __getitem__(self, i):
        return (self.xs[i], self.ys[i])

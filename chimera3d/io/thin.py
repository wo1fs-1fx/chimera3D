"""Even thinning of point clouds and the tiny-triangle builder's spacing, numpy only.

This module imports nothing but numpy (no chimera3d imports), so the Blender extension can copy it
as it is at build time: 'export --target mixxer' / 'points-to-mesh' here and the extension's Export for
Mixxer then keep exactly the same points from the same cloud.

* ``morton_codes``: 63-bit Morton codes on a 2^21 grid (a grid hash, no scipy).
* ``knn_mean_dist``: approximate mean distance to the k nearest neighbours (never below the truth).
* ``point_spacing``: typical neighbour distance (median of the 4-NN mean distance).
* ``stratified_indices``: exactly `count` indices spread evenly over the occupied space.
* ``points_to_triangles``: one equilateral triangle per point, counter-clockwise seen from a direction.
* ``tri_cloud``: the whole builder (drop NaN, thin to a cap, edge from the spacing, triangles); io/convert.py
  ``points_to_tri_mesh`` wraps it in a Mesh.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

MIXXER_MAX_POINTS = 21845          # 3 vertices each -> 65,535 vertices -> uint16 indices
FRONT = (0.0, -1.0, 0.0)           # c3d's front (-Y)


# ---- grid hash (Morton order), approximate kNN spacing, stratified subsets (no scipy) ----

def _spread3(x: np.ndarray) -> np.ndarray:
    x = x & np.uint64(0x1FFFFF)
    x = (x | (x << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
    x = (x | (x << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
    x = (x | (x << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
    x = (x | (x << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
    x = (x | (x << np.uint64(2))) & np.uint64(0x1249249249249249)
    return x


def morton_codes(P: np.ndarray, shift: Sequence[float] = (0.0, 0.0, 0.0), bits: int = 21) -> np.ndarray:
    """63-bit Morton codes of points on a 2^bits grid over their bounding cube. `shift`
    moves the grid by a fraction of the extent (different cell borders per shift)."""
    P = np.asarray(P, dtype=np.float64)
    if len(P) == 0:
        return np.zeros(0, np.uint64)
    lo = P.min(0)
    ext = float((P.max(0) - lo).max()) or 1.0
    sh = np.asarray(shift, dtype=np.float64)
    top = float((1 << bits) - 1)
    q = ((P - lo) / ext + sh) / (1.0 + float(sh.max(initial=0.0))) * top
    q = np.clip(np.nan_to_num(q, nan=0.0, posinf=top, neginf=0.0), 0, top).astype(np.uint64)
    return _spread3(q[:, 0]) | (_spread3(q[:, 1]) << np.uint64(1)) | (_spread3(q[:, 2]) << np.uint64(2))


_SHIFTS = ((0.0, 0.0, 0.0), (0.371, 0.529, 0.613), (0.687, 0.193, 0.311))


def knn_mean_dist(P: np.ndarray, k: int = 8, window: Optional[int] = None, shifts: int = 2,
                  chunk: int = 262144) -> np.ndarray:
    """Mean distance from each point to its k nearest neighbours (approximate, vectorised).

    Points are sorted along a Morton curve (a grid hash); each point's candidates are the
    `window` points before and after it. Repeating with grids shifted by odd fractions of
    the extent and keeping the smaller estimate covers neighbours split by a cell border.
    The estimate never undershoots the exact value."""
    P = np.asarray(P, dtype=np.float64)
    N = len(P)
    out = np.full(N, np.inf)
    if N < 2:
        return np.zeros(N)
    k = int(max(1, min(k, N - 1)))
    W = int(window or max(2 * k, 8))
    W = max(1, min(W, N - 1))
    for s in range(max(1, min(shifts, len(_SHIFTS)))):
        order = np.argsort(morton_codes(P, _SHIFTS[s]), kind="stable")
        Ps = P[order]
        est = np.empty(N)
        for r0 in range(0, N, chunk):
            r1 = min(N, r0 + chunk)
            D = np.full((r1 - r0, 2 * W), np.inf, dtype=np.float32)
            rows = np.arange(r0, r1)
            for j in range(1, W + 1):
                ahead = rows + j
                ok = ahead < N
                d = Ps[ahead[ok]] - Ps[rows[ok]]
                D[ok, j - 1] = np.sqrt((d * d).sum(1))
                behind = rows - j
                ok = behind >= 0
                d = Ps[behind[ok]] - Ps[rows[ok]]
                D[ok, W + j - 1] = np.sqrt((d * d).sum(1))
            part = np.partition(D, k - 1, axis=1)[:, :k] if k < 2 * W else D
            est[r0:r1] = part.astype(np.float64).mean(1)
        back = np.empty(N)
        back[order] = est
        np.minimum(out, back, out=out)
    out[~np.isfinite(out)] = 0.0
    return out


def point_spacing(P: np.ndarray) -> float:
    """Typical distance between neighbouring points (median of the 4-NN mean distance); 0 for
    fewer than 2 points or when every point sits on one spot."""
    P = np.asarray(P, dtype=np.float64)
    if len(P) < 2:
        return 0.0
    d = knn_mean_dist(P, k=4, shifts=2)
    d = d[d > 0]
    return float(np.median(d)) if len(d) else 0.0


def stratified_indices(P: np.ndarray, count: int, seed: int = 0) -> np.ndarray:
    """Exactly `count` indices spread evenly over the occupied space (sorted).

    Points are sorted along a Morton curve (a grid hash). At the coarsest grid level L with
    at least `count` occupied cells, every occupied cell of level L-1 gets an equal quota
    of its level-L sub-cells (dense and sparse parts end up equally covered, like a
    Poisson-disk thinning); one random point is taken from each chosen sub-cell."""
    P = np.asarray(P, dtype=np.float64)
    N = len(P)
    count = int(max(0, min(count, N)))
    if count >= N:
        return np.arange(N)
    if count == 0:
        return np.zeros(0, np.int64)
    rng = np.random.default_rng(seed)
    code = morton_codes(P)
    order = np.argsort(code, kind="stable")
    cs = code[order]

    def starts_at(level: int) -> np.ndarray:
        pref = cs >> np.uint64(3 * (21 - level)) if level < 21 else cs
        first = np.empty(N, bool)
        first[0] = True
        first[1:] = pref[1:] != pref[:-1]
        return np.flatnonzero(first)

    fine = coarse = None
    for level in range(0, 22):           # coarse -> fine
        st = starts_at(level)
        if len(st) >= count:
            fine = st
            break
        coarse = st
    if fine is None:                     # many duplicate points: every point is a cell
        fine = np.arange(N)
    if coarse is None:
        coarse = np.zeros(1, np.int64)
    G1 = len(coarse)
    G2 = len(fine)
    parent = np.searchsorted(coarse, fine, side="right") - 1          # coarse cell of each fine cell
    nsub = np.bincount(parent, minlength=G1)
    quota = np.full(G1, count // G1, np.int64)
    quota[rng.permutation(G1)[:count - int(quota.sum())]] += 1
    take = np.minimum(quota, nsub)
    rank = np.empty(G2, np.int64)
    rk = np.lexsort((rng.random(G2), parent))                         # random order inside each parent
    rank[rk] = np.arange(G2) - np.repeat(np.cumsum(nsub) - nsub, nsub)
    chosen = rank < take[parent]
    short = count - int(chosen.sum())
    if short > 0:                         # parents with too few sub-cells: fill evenly elsewhere
        rest = np.flatnonzero(~chosen)
        step = len(rest) / float(short)
        pick = rest[np.minimum((np.arange(short) * step + rng.random() * step).astype(np.int64), len(rest) - 1)]
        chosen[pick] = True
        short = count - int(chosen.sum())
        if short > 0:
            chosen[rng.choice(np.flatnonzero(~chosen), short, replace=False)] = True
    cells = np.flatnonzero(chosen)
    ends = np.append(fine[1:], N)
    pick = fine[cells] + (rng.random(len(cells)) * (ends[cells] - fine[cells])).astype(np.int64)
    return np.sort(order[pick])


# ---- tiny triangles (the Mixxer bridge) ----

def _facing_basis(direction) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit normal n (pointing toward the viewer), right r and up u with r x u = n."""
    n = np.asarray(direction, dtype=np.float64)
    ln = np.linalg.norm(n)
    n = np.array([0.0, -1.0, 0.0]) if not ln > 0 else n / ln
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    r = np.cross(ref, n)
    r /= np.linalg.norm(r)
    u = np.cross(n, r)
    return n, r, u


def points_to_triangles(P: np.ndarray, colors: Optional[np.ndarray], edge: float,
                        facing=FRONT) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """One equilateral triangle (side `edge`) centred on each point, counter-clockwise seen
    from `facing` (default -Y = the front, as Mixxer and Pixel Sort expect).
    `facing` may also be an (N,3) array of per-point directions."""
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    N = len(P)
    f = np.asarray(facing, dtype=np.float64)
    h = edge * math.sqrt(3.0) / 2.0
    if f.ndim == 1:
        n, r, u = _facing_basis(f)
        offs = np.stack([-0.5 * edge * r - h / 3.0 * u, 0.5 * edge * r - h / 3.0 * u, 2.0 * h / 3.0 * u])
        V = P[:, None, :] + offs[None, :, :]
    else:
        f = np.where(np.isfinite(f), f, 0.0)
        ln = np.linalg.norm(f, axis=1, keepdims=True)
        f = np.where(ln > 1e-12, f, np.array([[0.0, -1.0, 0.0]]))   # no direction (a point on the camera): front
        n = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
        ref = np.where(np.abs(n[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[0.0, 1.0, 0.0]]))
        r = np.cross(ref, n)
        r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
        u = np.cross(n, r)
        V = np.stack([P - 0.5 * edge * r - h / 3.0 * u, P + 0.5 * edge * r - h / 3.0 * u, P + 2.0 * h / 3.0 * u], 1)
    pos = V.reshape(-1, 3).astype(np.float32)
    faces = np.arange(3 * N, dtype=np.int32).reshape(-1, 3)
    col = None if colors is None else np.repeat(np.asarray(colors, np.float32), 3, axis=0)
    return pos, faces, col


def tri_cloud(positions: np.ndarray, colors: Optional[np.ndarray] = None,
              max_points: int = MIXXER_MAX_POINTS, edge: Optional[float] = None, facing=FRONT, toward=None,
              point_size: float = 0.01, seed: int = 0
              ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """World-space points -> one small equilateral triangle per point, as arrays
    (vertices (3N,3) float32, faces (N,3) int32, colours (3N,4) float32 or None, info):

    * points with NaN/inf are dropped; more than ``max_points`` (21,845 = 65,535 vertices, uint16
      indices) are thinned to exactly ``max_points`` spread evenly in space (stratified_indices);
    * edge = 1.5 x the kept points' typical spacing (point_spacing); with no spacing (one point, or
      all on one spot) the extent / sqrt(n), else 2 x ``point_size``;
    * triangles face ``facing`` (default -Y, counter-clockwise seen from the front) or, with
      ``toward`` (a world point such as a camera), each faces that point;
    * colours (N,3|4) are repeated per corner (alpha 1 when RGB); None stays None.

    info: {'points_in', 'points', 'downsampled', 'edge'}."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    finite = np.isfinite(pos).all(axis=1)
    if colors is not None:
        colors = np.asarray(colors, dtype=np.float32).reshape(len(pos), -1)
        if colors.shape[1] == 3:
            colors = np.concatenate([colors, np.ones((len(colors), 1), np.float32)], axis=1)
        colors = colors[:, :4]
    if not finite.all():
        pos = pos[finite]
        colors = None if colors is None else colors[finite]
    n0 = len(pos)
    info: Dict[str, Any] = {"points_in": n0, "points": n0, "downsampled": False}
    if n0 == 0:
        info["edge"] = 0.0
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), None, info
    cap = int(max_points) if max_points else 0
    if cap > 0 and n0 > cap:
        idx = stratified_indices(pos, cap, seed=seed)
        keep = pos[idx]
        colors = None if colors is None else colors[idx]
        info.update(points=len(keep), downsampled=True)
    else:
        keep = pos
    if edge is None or not edge > 0:
        spacing = point_spacing(keep)
        if not spacing > 0:
            ext = float(np.linalg.norm(pos.max(0) - pos.min(0)))
            spacing = ext / max(1.0, len(keep) ** 0.5) if ext > 0 else 0.0
        ps = float(point_size) if point_size is not None and math.isfinite(float(point_size)) else 0.0
        edge = 1.5 * spacing if spacing > 0 else 2.0 * (abs(ps) if ps else 0.01)
    if toward is not None:
        fdir = np.asarray(toward, dtype=np.float64).reshape(1, 3) - keep
    else:
        fdir = np.asarray(facing if facing is not None else FRONT, dtype=np.float64)
    verts, faces, cols = points_to_triangles(keep, colors, float(edge), fdir)
    info["edge"] = float(edge)
    return verts, faces, cols, info

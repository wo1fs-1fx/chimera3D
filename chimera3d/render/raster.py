"""Pure-numpy z-buffered rasterizer for the Chimera3D preview renderer.

How it stays fast with no per-pixel Python loops:

* Small work (a triangle, point or splat whose screen box is at most 32 px a side) is
  grouped by box size class (1, 2, 4 .. 32 px, width and height separately) and each group
  is evaluated as one (items x box-pixels) numpy array, in chunks of about two million
  cells. Edge functions are evaluated in coordinates local to each box (float64 set-up,
  float32 per cell), so precision does not depend on where the triangle sits on screen.
* Bigger triangles are drawn as scanline spans: for every (triangle, row) pair the covered
  x-range comes from the edge functions, so a huge triangle or a long thin sliver costs
  about its own area. Bigger points and splats are cut into 32 px tiles.
* There is never a Python loop per pixel or per triangle.
* Depth test: one int64 per pixel holds ``(float32 depth bits << 31) | id``. The bits of a
  positive float order like the float, so ``np.minimum.at`` keeps the nearest fragment and
  its id in one pass (ties go to the lower id).
* Triangles are clipped against the near plane before projection (into one or two
  triangles, each with a barycentric basis back to its source triangle), so geometry
  behind or through the camera never produces huge or flipped coordinates.
"""
from __future__ import annotations

from typing import Iterator, Optional, Tuple

import numpy as np

TILE = 32
MAX_CELLS = 1 << 21
ID_MASK = (1 << 31) - 1
EMPTY_KEY = np.iinfo(np.int64).max
_CLASSES = np.array([1, 2, 4, 8, 16, 32], dtype=np.int64)
_GRIDS: dict = {}


# --------------------------------------------------------------------------
# packed depth/id keys
# --------------------------------------------------------------------------

def new_keybuf(npix: int) -> np.ndarray:
    """An empty depth buffer of packed keys (one int64 per pixel)."""
    return np.full(int(npix), EMPTY_KEY, dtype=np.int64)


def pack_keys(depth, ids) -> np.ndarray:
    """(depth >= 0 float, id < 2**31) -> sortable int64 keys (nearer = smaller)."""
    d = np.maximum(np.asarray(depth, dtype=np.float32), np.float32(0.0))
    bits = d.view(np.int32).astype(np.int64)
    return (bits << 31) | np.asarray(ids, dtype=np.int64)


def unpack_keys(keybuf: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Packed key buffer -> (ids int64 with -1 for empty, depth float32 with inf for empty)."""
    empty = keybuf == EMPTY_KEY
    ids = np.where(empty, -1, keybuf & ID_MASK)
    depth = (keybuf >> 31).astype(np.int32).view(np.float32)
    depth = np.where(empty, np.float32(np.inf), depth)
    return ids, depth


def zbuffer_write(keybuf: np.ndarray, pix: np.ndarray, depth: np.ndarray, ids: np.ndarray) -> None:
    """Depth-test fragments into a packed key buffer (in place)."""
    if len(pix):
        np.minimum.at(keybuf, pix, pack_keys(depth, ids))


# --------------------------------------------------------------------------
# pixel boxes -> batches of same-sized work items
# --------------------------------------------------------------------------

def _grid(cw: int, ch: int):
    g = _GRIDS.get((cw, ch))
    if g is None:
        gx = np.tile(np.arange(cw, dtype=np.int64), ch)
        gy = np.repeat(np.arange(ch, dtype=np.int64), cw)
        g = (gx, gy, gx.astype(np.float32), gy.astype(np.float32))
        _GRIDS[(cw, ch)] = g
    return g


def pixel_range(lo, hi, size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Pixels whose centres (i + 0.5) lie in [lo, hi] -> integer range [a, b) clipped to
    [0, size]. Non-finite extents give an empty range."""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    fin = np.isfinite(lo) & np.isfinite(hi)
    lo = np.where(fin, lo, size + 2.0)
    hi = np.where(fin, hi, -2.0)
    a = np.ceil(np.clip(lo, -2.0, size + 2.0) - 0.5)
    b = np.floor(np.clip(hi, -2.0, size + 2.0) - 0.5) + 1.0
    return np.clip(a, 0, size).astype(np.int64), np.clip(b, 0, size).astype(np.int64)


def split_boxes(x0, y0, x1, y1, tile: int = TILE):
    """Non-empty pixel boxes [x0,x1) x [y0,y1) -> work items (item, ox, oy, w, h).

    Boxes larger than ``tile`` in either direction are cut into tiles; ``item`` says
    which input box each work item came from."""
    x0 = np.asarray(x0, dtype=np.int64)
    y0 = np.asarray(y0, dtype=np.int64)
    w = np.asarray(x1, dtype=np.int64) - x0
    h = np.asarray(y1, dtype=np.int64) - y0
    n = len(w)
    big = (w > tile) | (h > tile)
    if not big.any():
        return np.arange(n, dtype=np.int64), x0, y0, w, h
    small = np.flatnonzero(~big)
    bi = np.flatnonzero(big)
    ntx = -(-w[bi] // tile)
    nty = -(-h[bi] // tile)
    cnt = ntx * nty
    item_b = np.repeat(bi, cnt)
    first = np.repeat(np.cumsum(cnt) - cnt, cnt)
    k = np.arange(int(cnt.sum()), dtype=np.int64) - first
    ntx_r = np.repeat(ntx, cnt)
    ox_b = x0[item_b] + (k % ntx_r) * tile
    oy_b = y0[item_b] + (k // ntx_r) * tile
    w_b = np.minimum(tile, x0[item_b] + w[item_b] - ox_b)
    h_b = np.minimum(tile, y0[item_b] + h[item_b] - oy_b)
    return (np.concatenate([small, item_b]), np.concatenate([x0[small], ox_b]),
            np.concatenate([y0[small], oy_b]), np.concatenate([w[small], w_b]),
            np.concatenate([h[small], h_b]))


def iter_classes(w: np.ndarray, h: np.ndarray, max_cells: int = MAX_CELLS) -> Iterator[Tuple[np.ndarray, int, int]]:
    """Group work items (w, h <= TILE) by box size class. Yields (indices, class_w, class_h)
    in chunks of at most ``max_cells`` cells."""
    if len(w) == 0:
        return
    cx = np.searchsorted(_CLASSES, w)
    cy = np.searchsorted(_CLASSES, h)
    code = cx * 8 + cy
    order = np.argsort(code, kind="stable")
    sc = code[order]
    cuts = np.flatnonzero(sc[1:] != sc[:-1]) + 1
    starts = [0] + cuts.tolist()
    ends = cuts.tolist() + [len(sc)]
    for s, e in zip(starts, ends):
        c = int(sc[s])
        cw = int(_CLASSES[c // 8])
        ch = int(_CLASSES[c % 8])
        per = max(1, max_cells // (cw * ch))
        for k in range(s, e, per):
            yield order[k:min(e, k + per)], cw, ch


def box_cells(idx: np.ndarray, ox: np.ndarray, oy: np.ndarray, w: np.ndarray, h: np.ndarray,
              cw: int, ch: int):
    """Cell grid of one batch: (valid mask (K,n) or None, gx, gy, fx, fy)."""
    gx, gy, fx, fy = _grid(cw, ch)
    ww = w[idx]
    hh = h[idx]
    if (ww == cw).all() and (hh == ch).all():
        return None, gx, gy, fx, fy
    valid = (gx[None, :] < ww[:, None]) & (gy[None, :] < hh[:, None])
    return valid, gx, gy, fx, fy


# --------------------------------------------------------------------------
# triangles
# --------------------------------------------------------------------------

class TriSetup:
    """Screen-space triangles ready to rasterize.

    sx, sy: (T,3) pixel coordinates (x right, y down, pixel centres at i + 0.5).
    sz: (T,3) depth: view distance (> 0) with ``perspective=True`` (interpolated as 1/z,
    perspective-correct) or any positive depth with ``perspective=False`` (orthographic,
    interpolated linearly).
    """

    def __init__(self, sx, sy, sz, width: int, height: int, perspective: bool = True):
        sx = np.asarray(sx, dtype=np.float64)
        sy = np.asarray(sy, dtype=np.float64)
        sz = np.asarray(sz, dtype=np.float64)
        self.width = int(width)
        self.height = int(height)
        self.perspective = bool(perspective)
        self.n = len(sx)
        self.z = sz
        x0, x1, x2 = sx[:, 0], sx[:, 1], sx[:, 2]
        y0, y1, y2 = sy[:, 0], sy[:, 1], sy[:, 2]
        with np.errstate(all="ignore"):
            area2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            ok = np.isfinite(area2) & (np.abs(area2) > 1e-12) & np.isfinite(sz).all(axis=1)
            if self.perspective:
                ok &= (sz > 0).all(axis=1)
            inv = np.where(ok, 1.0 / np.where(ok, area2, 1.0), 0.0)
            # barycentric weights of v1 and v2 as affine functions of the pixel position
            self.a1 = (y2 - y0) * inv
            self.b1 = (x0 - x2) * inv
            self.c1 = ((x2 - x0) * y2 + (y0 - y2) * x2) * inv
            self.a2 = (y0 - y1) * inv
            self.b2 = (x1 - x0) * inv
            self.c2 = ((x0 - x1) * y0 + (y1 - y0) * x0) * inv
            q = 1.0 / np.where(ok[:, None], sz, 1.0) if self.perspective else sz
            dq1 = q[:, 1] - q[:, 0]
            dq2 = q[:, 2] - q[:, 0]
            self.aD = dq1 * self.a1 + dq2 * self.a2
            self.bD = dq1 * self.b1 + dq2 * self.b2
            self.cD = q[:, 0] + dq1 * self.c1 + dq2 * self.c2
        for name in ("a1", "b1", "c1", "a2", "b2", "c2", "aD", "bD", "cD"):
            arr = getattr(self, name)
            arr[~ok] = 0.0
        self.ok = ok
        self.front = area2 < 0  # counter-clockwise as seen by the camera (y is down on screen)
        self.bx0, self.bx1 = pixel_range(np.min(sx, axis=1), np.max(sx, axis=1), self.width)
        self.by0, self.by1 = pixel_range(np.min(sy, axis=1), np.max(sy, axis=1), self.height)

    def drawable(self) -> np.ndarray:
        return np.flatnonzero(self.ok & (self.bx1 > self.bx0) & (self.by1 > self.by0))


SPAN_CELLS = 1 << 20
SPAN_ROWS = 1 << 20


def _span_fragments(ts: TriSetup, tris: np.ndarray, eps: float):
    """Big triangles as scanline spans: for every (triangle, pixel row) the covered x-range
    comes straight from the three edge functions, so only covered pixels become cells (a
    long diagonal sliver costs its area, not its bounding box). Yields (pix, depth, tri),
    working through the triangles in groups of at most SPAN_ROWS rows."""
    csum = np.cumsum(ts.by1[tris] - ts.by0[tris])
    s = 0
    while s < len(tris):
        base = csum[s - 1] if s else 0
        e = max(int(np.searchsorted(csum, base + SPAN_ROWS, side="right")), s + 1)
        yield from _span_group(ts, tris[s:e], eps)
        s = e


def _span_group(ts: TriSetup, tris: np.ndarray, eps: float):
    h = ts.by1[tris] - ts.by0[tris]
    n_pairs = int(h.sum())
    if n_pairs == 0:
        return
    first = np.repeat(np.cumsum(h) - h, h)
    pt = np.repeat(tris, h)
    py = np.repeat(ts.by0[tris], h) + (np.arange(n_pairs, dtype=np.int64) - first)
    Y = py + 0.5
    a1, b1, c1 = ts.a1[pt], ts.b1[pt], ts.c1[pt]
    a2, b2, c2 = ts.a2[pt], ts.b2[pt], ts.c2[pt]
    xmin = np.full(n_pairs, -np.inf)
    xmax = np.full(n_pairs, np.inf)
    dead = np.zeros(n_pairs, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        for a, b, c in ((a1, b1, c1), (a2, b2, c2), (-a1 - a2, -b1 - b2, 1.0 - c1 - c2)):
            k = b * Y + c + eps                       # edge function on this row: a * x + k >= 0
            pos = a > 1e-300
            neg = a < -1e-300
            xmin = np.where(pos, np.maximum(xmin, -k / np.where(pos, a, 1.0)), xmin)
            xmax = np.where(neg, np.minimum(xmax, -k / np.where(neg, a, 1.0)), xmax)
            dead |= ~pos & ~neg & (k < 0)
    lo = np.ceil(np.clip(xmin, -2.0, ts.width + 2.0) - 0.5)
    hi = np.floor(np.clip(xmax, -2.0, ts.width + 2.0) - 0.5) + 1.0
    x0 = np.maximum(lo.astype(np.int64), ts.bx0[pt])
    x1 = np.minimum(hi.astype(np.int64), ts.bx1[pt])
    L = np.where(dead, 0, np.maximum(x1 - x0, 0))
    keep = np.flatnonzero(L)
    if len(keep) == 0:
        return
    pt, py, x0, L = pt[keep], py[keep], x0[keep], L[keep]
    csum = np.cumsum(L)
    W = ts.width
    s = 0
    while s < len(L):
        base = csum[s - 1] if s else 0
        e = int(np.searchsorted(csum, base + SPAN_CELLS, side="right"))
        e = max(e, s + 1)
        Lc = L[s:e]
        n = int(Lc.sum())
        rep = np.repeat(np.arange(s, e), Lc)
        px = x0[rep] + (np.arange(n, dtype=np.int64) - np.repeat(np.cumsum(Lc) - Lc, Lc))
        t = pt[rep]
        yy = py[rep]
        D = ts.cD[t] + ts.aD[t] * (px + 0.5) + ts.bD[t] * (yy + 0.5)
        if ts.perspective:
            ok = D > 0
            with np.errstate(divide="ignore"):
                depth = 1.0 / D
        else:
            ok = np.ones(n, dtype=bool)
            depth = D
        if not ok.all():
            px, yy, t, depth = px[ok], yy[ok], t[ok], depth[ok]
        yield yy * W + px, depth.astype(np.float32), t
        s = e


def raster_tris(ts: TriSetup, select: Optional[np.ndarray] = None, keybuf: Optional[np.ndarray] = None,
                ids: Optional[np.ndarray] = None, collect: bool = False, eps: float = 1e-5,
                far: float = np.inf, depth_limit: Optional[np.ndarray] = None):
    """Rasterize triangles (``select``: which ones; default all drawable).

    With ``keybuf``: depth-test into it, writing ``ids[t]`` (default t).
    With ``collect=True``: return every fragment as (pix, depth, tri), optionally only those
    nearer than ``depth_limit[pix]`` (for transparent passes).
    """
    sel = ts.drawable() if select is None else np.intersect1d(np.asarray(select, dtype=np.int64), ts.drawable())
    out_pix, out_depth, out_tri = [], [], []
    if len(sel) == 0:
        if collect:
            return np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.int64)
        return None

    def emit(pix, depth, tri):
        if far < np.inf or depth_limit is not None:
            keep = depth <= far
            if depth_limit is not None:
                keep &= depth < depth_limit[pix]
            pix, depth, tri = pix[keep], depth[keep], tri[keep]
        if keybuf is not None and len(pix):
            np.minimum.at(keybuf, pix, pack_keys(depth, tri if ids is None else ids[tri]))
        if collect:
            out_pix.append(pix)
            out_depth.append(depth.astype(np.float32))
            out_tri.append(tri)

    bw = ts.bx1[sel] - ts.bx0[sel]
    bh = ts.by1[sel] - ts.by0[sel]
    big = (bw > TILE) | (bh > TILE)
    if big.any():
        for frag in _span_fragments(ts, sel[big], eps):
            emit(*frag)
        sel = sel[~big]
    item, ox, oy = sel, ts.bx0[sel], ts.by0[sel]
    w, h = ts.bx1[sel] - ox, ts.by1[sel] - oy
    W = ts.width
    f32 = np.float32
    for idx, cw, ch in iter_classes(w, h):
        t = item[idx]
        oxs = ox[idx]
        oys = oy[idx]
        valid, gx, gy, fx, fy = box_cells(idx, ox, oy, w, h, cw, ch)
        bx = oxs + 0.5
        by = oys + 0.5
        a1 = ts.a1[t]
        b1 = ts.b1[t]
        a2 = ts.a2[t]
        b2 = ts.b2[t]
        aD = ts.aD[t]
        bD = ts.bD[t]
        c1 = (ts.c1[t] + a1 * bx + b1 * by).astype(f32)[:, None]
        c2 = (ts.c2[t] + a2 * bx + b2 * by).astype(f32)[:, None]
        cD = (ts.cD[t] + aD * bx + bD * by).astype(f32)[:, None]
        L1 = c1 + a1.astype(f32)[:, None] * fx + b1.astype(f32)[:, None] * fy
        L2 = c2 + a2.astype(f32)[:, None] * fx + b2.astype(f32)[:, None] * fy
        m = (L1 >= -eps) & (L2 >= -eps) & ((L1 + L2) <= 1.0 + eps)
        if valid is not None:
            m &= valid
        D = cD + aD.astype(f32)[:, None] * fx + bD.astype(f32)[:, None] * fy
        if ts.perspective:
            m &= D > 0
        r, c = np.nonzero(m)
        if len(r) == 0:
            continue
        Dm = D[r, c]
        with np.errstate(divide="ignore"):
            depth = (1.0 / Dm) if ts.perspective else Dm
        emit((oys[r] + gy[c]) * W + (oxs[r] + gx[c]), depth, t[r])
    if collect:
        if not out_pix:
            return np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.int64)
        return np.concatenate(out_pix), np.concatenate(out_depth), np.concatenate(out_tri)
    return None


def barycentrics(ts: TriSetup, tri: np.ndarray, pix: np.ndarray) -> np.ndarray:
    """Perspective-correct barycentric weights (n,3) float32 of triangles ``tri`` at the
    centres of pixels ``pix``."""
    W = ts.width
    px = (pix % W).astype(np.float64) + 0.5
    py = (pix // W).astype(np.float64) + 0.5
    l1 = ts.a1[tri] * px + ts.b1[tri] * py + ts.c1[tri]
    l2 = ts.a2[tri] * px + ts.b2[tri] * py + ts.c2[tri]
    L = np.stack([1.0 - l1 - l2, l1, l2], axis=1)
    np.clip(L, 0.0, None, out=L)
    if ts.perspective:
        L /= ts.z[tri]
    s = L.sum(axis=1, keepdims=True)
    L /= np.where(s > 0, s, 1.0)
    L[s[:, 0] <= 0] = 1.0 / 3.0
    return L.astype(np.float32)


def clip_project(P: np.ndarray, f: float, cx: float, cy: float, near: float, far: float = np.inf):
    """Near-clip camera-space triangles and project them to pixels.

    P: (T,3,3) camera-space vertices (x right, y up, camera looks down -Z).
    Returns (sx, sy, sz, src, basis, n_full): screen x/y and view depth per vertex (U,3);
    ``src`` maps each output triangle to its input triangle; the first ``n_full`` outputs are
    unclipped (identity basis); ``basis[i - n_full]`` (3x3, rows = source barycentrics of the
    clipped triangle's vertices) maps the others back to their source triangle.
    """
    P = np.asarray(P, dtype=np.float64)
    T = len(P)
    if T == 0:
        z = np.zeros((0, 3))
        return z, z, z, np.zeros(0, np.int64), None, 0
    d = -P[:, :, 2]
    fin = np.isfinite(P).all(axis=(1, 2))
    ins = (d >= near) & fin[:, None]
    cnt = ins.sum(axis=1)
    alive = fin & ~(d > far).all(axis=1)
    full = np.flatnonzero((cnt == 3) & alive)
    tris = [P[full]]
    srcs = [full]
    bases = []
    eye3 = np.eye(3)
    one = np.flatnonzero((cnt == 1) & alive)
    if len(one):
        k = np.argmax(ins[one], axis=1)
        order = (k[:, None] + np.arange(3)[None, :]) % 3      # the inside vertex first
        V = P[one[:, None], order]
        E = eye3[order]
        dv = d[one[:, None], order]
        tB = (near - dv[:, 0]) / (dv[:, 1] - dv[:, 0])
        tC = (near - dv[:, 0]) / (dv[:, 2] - dv[:, 0])
        A = V[:, 0]
        EA = E[:, 0]
        tris.append(np.stack([A, A + tB[:, None] * (V[:, 1] - A), A + tC[:, None] * (V[:, 2] - A)], axis=1))
        bases.append(np.stack([EA, EA + tB[:, None] * (E[:, 1] - EA), EA + tC[:, None] * (E[:, 2] - EA)], axis=1))
        srcs.append(one)
    two = np.flatnonzero((cnt == 2) & alive)
    if len(two):
        k = np.argmin(ins[two], axis=1)
        order = (k[:, None] + 1 + np.arange(3)[None, :]) % 3  # the outside vertex last
        V = P[two[:, None], order]
        E = eye3[order]
        dv = d[two[:, None], order]
        tBC = (near - dv[:, 1]) / (dv[:, 2] - dv[:, 1])
        tAC = (near - dv[:, 0]) / (dv[:, 2] - dv[:, 0])
        A, B, C = V[:, 0], V[:, 1], V[:, 2]
        EA, EB, EC = E[:, 0], E[:, 1], E[:, 2]
        PBC = B + tBC[:, None] * (C - B)
        PAC = A + tAC[:, None] * (C - A)
        EBC = EB + tBC[:, None] * (EC - EB)
        EAC = EA + tAC[:, None] * (EC - EA)
        tris += [np.stack([A, B, PBC], axis=1), np.stack([A, PBC, PAC], axis=1)]
        bases += [np.stack([EA, EB, EBC], axis=1), np.stack([EA, EBC, EAC], axis=1)]
        srcs += [two, two]
    Q = np.concatenate(tris, axis=0)
    src = np.concatenate(srcs).astype(np.int64)
    basis = np.concatenate(bases, axis=0).astype(np.float32) if bases else None
    dq = np.maximum(-Q[:, :, 2], near * 0.999)
    sx = cx + f * Q[:, :, 0] / dq
    sy = cy - f * Q[:, :, 1] / dq
    return sx, sy, dq, src, basis, len(full)


def source_barycentrics(b: np.ndarray, rid: np.ndarray, basis: Optional[np.ndarray], n_full: int) -> np.ndarray:
    """Barycentrics within raster triangles -> barycentrics within their source triangles."""
    if basis is None or not (rid >= n_full).any():
        return b
    b = b.copy()
    cl = np.flatnonzero(rid >= n_full)
    b[cl] = np.einsum("ni,nij->nj", b[cl], basis[rid[cl] - n_full])
    return b


# --------------------------------------------------------------------------
# transparent fragments, compositing, resampling
# --------------------------------------------------------------------------

def fragment_order(pix: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Permutation sorting fragments by pixel, then by depth (nearest first)."""
    d = np.maximum(np.asarray(depth, dtype=np.float32), np.float32(0.0)).view(np.int32).astype(np.int64)
    return np.argsort((np.asarray(pix, dtype=np.int64) << 31) | d)


def composite_sorted(pix: np.ndarray, emit: np.ndarray, trans: np.ndarray, C: np.ndarray, T: np.ndarray,
                     done: Optional[np.ndarray] = None, t_min: float = 0.0) -> None:
    """Front-to-back compositing of fragments sorted by (pixel, depth), in place.

    emit: (n,3) light the fragment adds (premultiplied by its alpha); trans: (n,) or (n,3)
    how much light from behind it lets through (1 - alpha, or a tint). C (npix,3) collects
    colour, T (npix,) or (npix,3) the transmittance so far. With ``t_min`` a pixel stops
    once its transmittance would drop below t_min (the 3DGS rule; ``done`` marks them).
    Uses segmented cumulative sums, so there is no loop over pixels.
    """
    n = len(pix)
    if n == 0:
        return
    la = np.log(np.clip(np.asarray(trans, dtype=np.float64), 1e-7, 1.0))
    first = np.empty(n, dtype=bool)
    first[0] = True
    np.not_equal(pix[1:], pix[:-1], out=first[1:])
    starts = np.flatnonzero(first)
    seg = np.cumsum(first) - 1
    cs = np.cumsum(la, axis=0)
    base = (cs - la)[starts][seg]
    incl = cs - base
    Tin = T[pix].astype(np.float64)
    Tb = Tin * np.exp(incl - la)
    ok = None
    if t_min > 0:
        Ta = Tin * np.exp(incl)
        ok = (Ta if Ta.ndim == 1 else Ta.max(axis=1)) >= t_min
    if done is not None:
        live = ~done[pix]
        ok = live if ok is None else (ok & live)
    if ok is not None:
        Tb = Tb * (ok if Tb.ndim == 1 else ok[:, None])
        la = la * (ok if la.ndim == 1 else ok[:, None])
    contrib = emit * (Tb[:, None] if Tb.ndim == 1 else Tb)
    up = pix[starts]
    C[up] += np.add.reduceat(contrib, starts, axis=0).astype(C.dtype)
    T[up] = T[up] * np.exp(np.add.reduceat(la, starts, axis=0)).astype(T.dtype)
    if done is not None and t_min > 0:
        stopped = np.add.reduceat((~ok).astype(np.int32), starts) > 0
        done[up[stopped]] = True


def downsample(a: np.ndarray, s: int) -> np.ndarray:
    """Box-filter an (H*s, W*s, ...) image down by s."""
    if s <= 1:
        return a
    H = a.shape[0] // s
    W = a.shape[1] // s
    return a.reshape(H, s, W, s, *a.shape[2:]).mean(axis=(1, 3))


def downsample_depth(depth: np.ndarray, s: int) -> np.ndarray:
    """Depth at the output resolution for compositing: the nearest sub-sample where most of
    the pixel is covered, else inf."""
    if s <= 1:
        return depth
    H = depth.shape[0] // s
    W = depth.shape[1] // s
    d = depth.reshape(H, s, W, s)
    covered = np.isfinite(d).sum(axis=(1, 3)) * 2 >= s * s
    return np.where(covered, d.min(axis=(1, 3)), np.float32(np.inf)).astype(np.float32)

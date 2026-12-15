"""Mesh simplification backends (pure numpy), used by the decimate/lowpoly commands.

* :func:`qem` - quadric error edge collapse (Garland & Heckbert 1997), vectorised.
  Every pass computes all edge costs (area-weighted face-plane quadrics plus penalty
  planes on open borders and attribute seams; the optimal point comes from a 3x3 solve,
  regularised toward the midpoint and compared with both ends and the midpoint), then
  collapses a large independent set of the cheapest edges at once. No two collapses in
  a pass touch the same face, so each one is checked on its own: no flipped normals,
  link condition (no non-manifold edges), no vanishing parts. Quadrics are summed,
  colours/uvs interpolated at the chosen point, face materials kept.
  Topology is welded by position; per-corner attributes live on "wedges", so UV and
  colour seams (and material borders) stay sharp and crack-free. Two faces wound against
  each other (bad exports) still share a plain manifold edge; each keeps its own winding.
* :func:`cluster` - grid vertex clustering (very fast, for huge reductions). The cell
  point is the quadric-optimal point clamped to its cell; a short QEM pass then lands
  on the exact target.
* :func:`simplify` - front door: arrays in, :class:`SimplifyResult` out.
* :func:`simplify_mesh` - the same for a :class:`chimera3d.scene.Mesh`; a rigged mesh's bone
  influences follow ``keep_source``: each output vertex takes the rows of the input vertex its
  surviving wedge began as (a clustered wedge: its member nearest the cell's point), never a blend.

Optional accelerators (``fast_simplification``, ``pyfqmr``) are used only when
importable, only for big meshes without uvs/materials, and only if their output passes
sanity checks; set ``C3D_NO_ACCEL=1`` to turn them off. The numpy path stands alone.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

INTERIOR, BORDER, SEAM, LOCKED = 0, 1, 2, 3
_BIG = np.int64(np.iinfo(np.int64).max)

BORDER_WEIGHT = 20.0      # penalty-plane weight for open borders and seams (x edge length^2)
_ROUNDS = 6
_POOL = 3.0
FLIP_COS = 0.25          # reject a collapse if a face normal turns by more than ~75 degrees
COLLAPSE_MAX = 3_000_000  # edge collapse takes at most this many triangles at once (~3.3 GB; bigger: clustered first)
CREASE_COS = math.cos(math.radians(40.0))  # --keep-edges: dihedral angle that counts as a hard edge


@dataclass
class SimplifyResult:
    positions: np.ndarray                  # (N,3) float32
    faces: np.ndarray                      # (F,3) int32
    colors: Optional[np.ndarray] = None    # (N,4) float32
    uvs: Optional[np.ndarray] = None       # (N,2) float32
    face_materials: Optional[np.ndarray] = None  # (F,) int32
    info: Dict[str, Any] = field(default_factory=dict)
    source: Optional[np.ndarray] = None    # (N,) keep_source: the input vertex each output vertex's wedge was


# ----------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------

def _sym10(nx, ny, nz, d, w) -> np.ndarray:
    """Planes n.x + d = 0 with weights w -> (10,M) quadric coefficients
    [aa ab ac ad bb bc bd cc cd dd] (rows contiguous)."""
    out = np.empty((10, len(d)))
    out[0] = nx * nx; out[1] = nx * ny; out[2] = nx * nz; out[3] = nx * d
    out[4] = ny * ny; out[5] = ny * nz; out[6] = ny * d
    out[7] = nz * nz; out[8] = nz * d; out[9] = d * d
    out *= w
    return out


def _scatter_add(Q: np.ndarray, idx: np.ndarray, K: np.ndarray) -> None:
    """Q[:, idx] += K with repeated indices (bincount per coefficient: fast and exact)."""
    if len(idx) == 0:
        return
    n = Q.shape[1]
    for j in range(Q.shape[0]):
        Q[j] += np.bincount(idx, weights=K[j], minlength=n)


def _qerr(Q: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Quadric error of points (x,y,z) for quadrics Q (10,M)."""
    return (x * (Q[0] * x + 2.0 * (Q[1] * y + Q[2] * z + Q[3]))
            + y * (Q[4] * y + 2.0 * (Q[5] * z + Q[6]))
            + z * (Q[7] * z + 2.0 * Q[8]) + Q[9])


def _solve_opt(Q: np.ndarray, m: np.ndarray, reg: float = 1e-3) -> np.ndarray:
    """Minimise x^T A x + 2 b.x + c + lam |x - m|^2 per column (closed-form 3x3).
    Q is (10,M), m is (3,M); returns (3,M). lam = reg * trace(A)/3 pulls rank-deficient
    directions (flat areas, straight borders) to m and leaves well-defined ones alone."""
    a00, a01, a02, a11, a12, a22 = Q[0], Q[1], Q[2], Q[4], Q[5], Q[7]
    lam = reg * (a00 + a11 + a22) / 3.0 + 1e-30
    m00 = a00 + lam; m11 = a11 + lam; m22 = a22 + lam
    r0 = lam * m[0] - Q[3]
    r1 = lam * m[1] - Q[6]
    r2 = lam * m[2] - Q[8]
    c00 = m11 * m22 - a12 * a12
    c01 = a02 * a12 - a01 * m22
    c02 = a01 * a12 - a02 * m11
    c11 = m00 * m22 - a02 * a02
    c12 = a01 * a02 - m00 * a12
    c22 = m00 * m11 - a01 * a01
    det = m00 * c00 + a01 * c01 + a02 * c02
    good = np.abs(det) > 1e-300
    inv = 1.0 / np.where(good, det, 1.0)
    p = np.empty_like(m)
    p[0] = (c00 * r0 + c01 * r1 + c02 * r2) * inv
    p[1] = (c01 * r0 + c11 * r1 + c12 * r2) * inv
    p[2] = (c02 * r0 + c12 * r1 + c22 * r2) * inv
    bad = ~good | ~(np.isfinite(p[0]) & np.isfinite(p[1]) & np.isfinite(p[2]))
    if bad.any():
        p[:, bad] = m[:, bad]
    return p


def _cross_cols(ax, ay, az, bx, by, bz):
    return ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx


def _face_normals_T(PT: np.ndarray, fp: np.ndarray):
    """Unnormalised normals (3 arrays) of faces fp (3,F) on positions PT (3,n)."""
    x0, y0, z0 = PT[0, fp[0]], PT[1, fp[0]], PT[2, fp[0]]
    ex, ey, ez = PT[0, fp[1]] - x0, PT[1, fp[1]] - y0, PT[2, fp[1]] - z0
    gx, gy, gz = PT[0, fp[2]] - x0, PT[1, fp[2]] - y0, PT[2, fp[2]] - z0
    nx, ny, nz = _cross_cols(ex, ey, ez, gx, gy, gz)
    return nx, ny, nz, x0, y0, z0


def _hash_rows_u32(bits: np.ndarray) -> np.ndarray:
    """(N,k) uint32 -> (N,) uint64 mixing hash."""
    h = np.full(len(bits), np.uint64(0xCBF29CE484222325), dtype=np.uint64)
    mul = np.uint64(0x100000001B3)
    with np.errstate(over="ignore"):
        for j in range(bits.shape[1]):
            h ^= bits[:, j].astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
            h *= mul
            h ^= h >> np.uint64(29)
    return h


def _unique_rows(a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact unique rows of a float32/uint32 array -> (first index per group, inverse)."""
    a = np.ascontiguousarray(a)
    if a.dtype == np.float32:
        a = a + np.float32(0.0)            # -0.0 -> 0.0
        bits = a.view(np.uint32)
    else:
        bits = a.astype(np.uint32)
    h = _hash_rows_u32(bits)
    _, first, inv = np.unique(h, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    if not np.array_equal(bits, bits[first[inv]]):   # hash collision (astronomically rare)
        _, first, inv = np.unique(bits, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
    return first, inv


def _border_vertices(fp: np.ndarray, n: int) -> np.ndarray:
    """Vertices on edges used by exactly one face, for an (F,3) face array."""
    a = fp.reshape(-1)
    b = fp[:, (1, 2, 0)].reshape(-1)
    ks = np.sort(np.minimum(a, b) * np.int64(n) + np.maximum(a, b))
    if len(ks) == 0:
        return np.zeros(0, np.int64)
    first = np.empty(len(ks), bool)
    first[0] = True
    first[1:] = ks[1:] != ks[:-1]
    starts = np.flatnonzero(first)
    counts = np.diff(np.append(starts, len(ks)))
    bk = ks[starts[counts == 1]]
    return np.unique(np.concatenate([bk // np.int64(n), bk % np.int64(n)]))


def _near_weld(Pb: np.ndarray, tol: float) -> np.ndarray:
    """Group points closer than ~tol: union over 8 grids shifted by half a cell (so a close
    pair always shares a cell in one of them). Returns the representative index per point."""
    B = len(Pb)
    lab = np.arange(B, dtype=np.int64)
    if B < 2 or not tol > 0:
        return lab
    base = np.floor(Pb.min(0) / tol) - 1.0
    for _ in range(4):
        before = lab.copy()
        for off in ((0, 0, 0), (0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5),
                    (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5), (0.5, 0.5, 0.5)):
            q = (np.floor(Pb / tol + np.asarray(off)) - base).astype(np.int64)
            dims = q.max(0) + 1
            if float(dims[0]) * float(dims[1]) * float(dims[2]) < 2.0 ** 62:
                _, gid = np.unique((q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2], return_inverse=True)
            else:
                _, gid = np.unique(q, axis=0, return_inverse=True)
            gid = gid.reshape(-1)
            gmin = np.full(int(gid.max()) + 1, B, dtype=np.int64)
            np.minimum.at(gmin, gid, lab)
            lab = gmin[gid]
        while True:
            nl = lab[lab]
            if np.array_equal(nl, lab):
                break
            lab = nl
        if np.array_equal(lab, before):
            break
    return lab


# ----------------------------------------------------------------------------------------
# input preparation shared by qem and cluster
# ----------------------------------------------------------------------------------------

@dataclass
class _Prep:
    P: np.ndarray            # (Np,3) float64 normalised positions (one per welded position)
    wpos: np.ndarray         # (W,) position id of each wedge
    wattr: Optional[np.ndarray]  # (W,k) float64 attributes (colours then uvs) or None
    fw: np.ndarray           # (F,3) wedge id per corner
    fm: Optional[np.ndarray]  # (F,) material per face or None
    center: np.ndarray
    scale: float
    ncol: int                # 0 or 4
    nuv: int                 # 0 or 2
    dropped: int             # faces dropped as invalid/degenerate/duplicate
    wsrc: Optional[np.ndarray] = None   # (W,) keep_source: an input vertex of each wedge (its first one)
    wpiece: Optional[np.ndarray] = None  # (W,) groups: the piece of each wedge where groups split spots, else None


def _prepare(positions, faces, colors=None, uvs=None, face_materials=None, keep_source: bool = False,
             groups=None) -> _Prep:
    """groups: an int per input vertex (a rigged mesh's bone rows, as labels: simplify_mesh); coincident vertices
    with different labels stay apart as wedges of their own, as a UV seam's do (a segmented character's head piece
    on the neck keeps its own bones)."""
    P32 = np.ascontiguousarray(np.asarray(positions, dtype=np.float32).reshape(-1, 3))
    Fc = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    n = len(P32)
    F0 = len(Fc)
    fm = None
    if face_materials is not None and len(face_materials) == F0:
        fm = np.asarray(face_materials, dtype=np.int64).reshape(-1)
    col = None
    if colors is not None and len(colors) == n:
        col = np.ascontiguousarray(np.asarray(colors, dtype=np.float32).reshape(n, -1))
    uv = None
    if uvs is not None and len(uvs) == n:
        uv = np.ascontiguousarray(np.asarray(uvs, dtype=np.float32).reshape(n, -1))

    finite = np.isfinite(P32).all(1) if n else np.zeros(0, bool)
    ok = np.ones(F0, bool)
    if F0:
        ok &= ((Fc >= 0) & (Fc < n)).all(1)
        Fs = np.where(ok[:, None], Fc, 0)
        if n:
            ok &= finite[Fs].all(1)
    Fc = Fc[ok]
    if fm is not None:
        fm = fm[ok]

    used = np.zeros(n, bool)
    used[Fc.reshape(-1)] = True
    Pv = P32[used] if n else P32
    if len(Pv):
        lo = Pv.min(0).astype(np.float64)
        hi = Pv.max(0).astype(np.float64)
    else:
        lo = np.zeros(3); hi = np.zeros(3)
    center = (lo + hi) / 2.0
    scale = float(np.linalg.norm(hi - lo)) or 1.0

    # weld identical positions (topology), keep attribute-distinct corners as wedges
    Pc = np.where(finite[:, None], P32, np.float32(0.0)) if n else P32
    if n:
        pfirst, pinv = _unique_rows(Pc)
    else:
        pfirst, pinv = np.zeros(0, np.int64), np.zeros(0, np.int64)
    # close float-noise cracks: weld open-border vertices closer than tol (e.g. the seam
    # column of a procedural UV sphere, where sin(2*pi) is not exactly 0)
    if n and len(Fc):
        npos = len(pfirst)
        bverts = _border_vertices(pinv[Fc], npos)
        if len(bverts) > 1:
            Pb = Pc[pfirst[bverts]].astype(np.float64)
            amax = float(np.abs(Pv).max()) if len(Pv) else 0.0
            ulp = float(np.spacing(np.float32(amax))) if amax > 0 else 0.0
            tol = max(1e-6 * scale, 2.0 * ulp)
            # never weld real geometry: far below the mesh's own edges (a scan far from the
            # origin has big float32 steps, yet its 1 cm border edges must stay apart)
            fpw = pinv[Fc[:: max(1, len(Fc) // 200_000)]]        # a sample is enough for a median
            Pe = Pc[pfirst].astype(np.float64)
            el = np.linalg.norm(Pe[fpw[:, (1, 2, 0)]] - Pe[fpw], axis=2).reshape(-1)
            el = el[el > 0]
            if len(el):
                tol = min(tol, 0.05 * float(np.median(el)))
            lab = _near_weld(Pb, tol)
            if (lab != np.arange(len(bverts))).any():
                remap = np.arange(npos, dtype=np.int64)
                remap[bverts] = bverts[lab]
                ids, pinv = np.unique(remap[pinv], return_inverse=True)
                pinv = pinv.reshape(-1)
                pfirst = pfirst[ids]
    attrs = [a for a in (col, uv) if a is not None]
    grp = None
    if groups is not None and n and len(groups) == n:
        grp = np.asarray(groups, dtype=np.int64).reshape(-1).astype(np.uint32)
        if not (grp != grp[pfirst][pinv]).any():
            grp = None                                   # (no spot holds two pieces' bones: nothing to keep apart)
    if attrs and n:
        A = np.concatenate(attrs, axis=1)
        A = np.where(np.isfinite(A), A, np.float32(0.0)).astype(np.float32)
        key = np.concatenate([pinv.astype(np.uint32)[:, None], (A + np.float32(0.0)).view(np.uint32)], axis=1)
        wfirst, winv = _unique_rows(key)
        if grp is not None and (grp != grp[wfirst][winv]).any():      # (bones split a wedge: two wedges there)
            wfirst, winv = _unique_rows(np.concatenate([key, grp[:, None]], axis=1))
        wpos = pinv[wfirst]
        wattr = A[wfirst].astype(np.float64)
    elif grp is not None:
        wfirst, winv = _unique_rows(np.stack([pinv.astype(np.uint32), grp], axis=1))
        wpos = pinv[wfirst]
        wattr = None
    else:
        wfirst, winv = pfirst, pinv
        wpos = np.arange(len(pfirst), dtype=np.int64)
        wattr = None
    wpiece = None
    if grp is not None:
        # the pieces those spots split the mesh into (faces joined through vertices on one spot with the same
        # bones): clustering keeps one wedge per piece in a cell, so a cell on the seam does not weld it
        sfirst, sinv = _unique_rows(np.stack([pinv.astype(np.uint32), grp], axis=1))
        sfc = sinv[Fc] if len(Fc) else np.zeros((0, 3), np.int64)
        from .mesh_utils import connected_components
        comp, _ = connected_components(len(sfirst), np.concatenate([sfc[:, 0], sfc[:, 1]]),
                                       np.concatenate([sfc[:, 1], sfc[:, 2]]))
        wpiece = comp[sinv[wfirst]]
    fw = winv[Fc] if len(Fc) else np.zeros((0, 3), np.int64)
    P = (Pc[pfirst].astype(np.float64) - center) / scale if n else np.zeros((0, 3))

    # drop faces that are degenerate after welding, and duplicate faces (same 3 positions)
    if len(fw):
        fp = wpos[fw]
        ok = (fp[:, 0] != fp[:, 1]) & (fp[:, 1] != fp[:, 2]) & (fp[:, 2] != fp[:, 0])
        fw, fp = fw[ok], fp[ok]
        if fm is not None:
            fm = fm[ok]
        if len(fp):
            s = np.sort(fp, axis=1).astype(np.uint32)
            first, _ = _unique_rows(s)
            if len(first) < len(fp):
                keep = np.zeros(len(fp), bool)
                keep[first] = True
                fw = fw[keep]
                if fm is not None:
                    fm = fm[keep]
    dropped = F0 - len(fw)
    return _Prep(P=P, wpos=np.asarray(wpos, np.int64), wattr=wattr, fw=np.asarray(fw, np.int64), fm=fm,
                 center=center, scale=scale, ncol=(col.shape[1] if col is not None else 0),
                 nuv=(uv.shape[1] if uv is not None else 0), dropped=int(dropped),
                 wsrc=np.asarray(wfirst, np.int64) if keep_source else None, wpiece=wpiece)


def _finish(pr: _Prep, P: np.ndarray, wpos: np.ndarray, wattr, fw: np.ndarray, fm,
            wsrc: Optional[np.ndarray] = None) -> SimplifyResult:
    """Compact the used wedges into output arrays (original units). wsrc: an input vertex per wedge (keep_source),
    which becomes SimplifyResult.source."""
    if len(fw) == 0:
        return SimplifyResult(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32),
                              np.zeros((0, pr.ncol), np.float32) if pr.ncol else None,
                              np.zeros((0, pr.nuv), np.float32) if pr.nuv else None,
                              np.zeros(0, np.int32) if fm is not None else None,
                              source=np.zeros(0, np.int64) if wsrc is not None else None)
    used, inv = np.unique(fw.reshape(-1), return_inverse=True)
    faces = inv.reshape(-1, 3).astype(np.int32)
    pos = (P[wpos[used]] * pr.scale + pr.center).astype(np.float32)
    col = uv = None
    if wattr is not None:
        A = wattr[used]
        if pr.ncol:
            col = A[:, :pr.ncol].astype(np.float32)
        if pr.nuv:
            uv = A[:, pr.ncol:pr.ncol + pr.nuv].astype(np.float32)
    fmo = fm.astype(np.int32) if fm is not None else None
    return SimplifyResult(pos, faces, col, uv, fmo, source=wsrc[used] if wsrc is not None else None)


# ----------------------------------------------------------------------------------------
# edge structure (faces are stored transposed: fp[k, f] = corner k of face f)
# ----------------------------------------------------------------------------------------

def _edges(fp: np.ndarray, n: int):
    """Unique undirected edges of a (3,F) triangle list.

    Half-edge h = k*F + f runs from corner k to corner k+1 of face f. Returns
    (lo, hi, count, h1, h2, he_edge): endpoints (lo < hi), number of faces on the edge,
    first and second half-edge of the edge (h2 is meaningless when count == 1), and the
    edge id of every half-edge."""
    F = fp.shape[1]
    H = 3 * F
    a = fp.reshape(-1)
    b = fp[(1, 2, 0), :].reshape(-1)
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    key = lo * np.int64(n) + hi
    hb = max(1, int(H).bit_length())
    kb = max(1, int(n) * int(n)).bit_length()
    if kb + hb <= 62:   # one plain sort gives keys and order together (3x faster than argsort)
        key <<= np.int64(hb)                 # (in place: a big mesh has millions of half-edges)
        key |= np.arange(H, dtype=np.int64)
        key.sort()
        order = key & np.int64((1 << hb) - 1)
        key >>= np.int64(hb)
        ks = key
    else:
        order = np.argsort(key)
        ks = key[order]
    key = None
    first = np.empty(H, bool)
    if H:
        first[0] = True
        np.not_equal(ks[1:], ks[:-1], out=first[1:])
    starts = np.flatnonzero(first)
    counts = np.diff(np.append(starts, H))
    eid = np.cumsum(first) - 1
    he_edge = np.empty(H, np.int64)
    he_edge[order] = eid
    h1 = order[starts]
    h2 = order[np.minimum(starts + 1, max(H - 1, 0))]
    return lo[h1], hi[h1], counts, h1, h2, he_edge


def _nxt(h: np.ndarray, F: int) -> np.ndarray:
    return np.where(h >= 2 * F, h - 2 * F, h + F)


# ----------------------------------------------------------------------------------------
# QEM edge collapse
# ----------------------------------------------------------------------------------------

def _initial_quadrics(PT, fp, fw, fm, keep_edges: bool, border_weight: float):
    """Area-weighted face-plane quadrics + penalty planes on borders/seams -> (10,n)."""
    n = PT.shape[1]
    F = fp.shape[1]
    nx, ny, nz, x0, y0, z0 = _face_normals_T(PT, fp)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz)
    s = np.where(ln > 0, 1.0 / np.where(ln > 0, ln, 1.0), 0.0)
    nx, ny, nz = nx * s, ny * s, nz * s
    d = -(nx * x0 + ny * y0 + nz * z0)
    K = _sym10(nx, ny, nz, d, 0.5 * ln)
    Q = np.zeros((10, n))
    for k in range(3):
        _scatter_add(Q, fp[k], K)
    K = d = ln = s = x0 = y0 = z0 = None        # (free them before the edge structure)

    lo, hi, cnt, h1, h2, _ = _edges(fp, n)
    fpf, fwf = fp.reshape(-1), fw.reshape(-1)
    two = cnt == 2
    feat = cnt == 1
    # the second face's normal turned to agree with the first (-1 where the two faces are
    # wound inconsistently: such an edge is still a plain manifold edge)
    sgn2 = np.ones(len(cnt))
    if two.any():
        i = np.flatnonzero(two)
        a1, a2 = h1[i], h2[i]
        g1, g2 = a1 % F, a2 % F
        opposite = fpf[a1] != fpf[a2]
        sgn2[i] = np.where(opposite, 1.0, -1.0)
        na1, na2 = _nxt(a1, F), _nxt(a2, F)
        seam = np.where(opposite, (fwf[a1] != fwf[na2]) | (fwf[na1] != fwf[a2]),
                        (fwf[a1] != fwf[a2]) | (fwf[na1] != fwf[na2]))
        if fm is not None:
            seam |= fm[g1] != fm[g2]
        if keep_edges:
            seam |= sgn2[i] * (nx[g1] * nx[g2] + ny[g1] * ny[g2] + nz[g1] * nz[g2]) < CREASE_COS
        feat[i] = seam
    sel = np.flatnonzero(feat)
    if len(sel):
        g1 = h1[sel] % F
        g2 = h2[sel] % F
        both = cnt[sel] == 2
        s2 = sgn2[sel]
        fx = nx[g1] + np.where(both, s2 * nx[g2], 0.0)
        fy = ny[g1] + np.where(both, s2 * ny[g2], 0.0)
        fz = nz[g1] + np.where(both, s2 * nz[g2], 0.0)
        ea, eb = lo[sel], hi[sel]
        ex, ey, ez = PT[0, eb] - PT[0, ea], PT[1, eb] - PT[1, ea], PT[2, eb] - PT[2, ea]
        L2 = ex * ex + ey * ey + ez * ez
        mx, my, mz = _cross_cols(ex, ey, ez, fx, fy, fz)
        lm = np.sqrt(mx * mx + my * my + mz * mz)
        ok = lm > 1e-300
        if ok.any():
            inv = 1.0 / lm[ok]
            mx, my, mz = mx[ok] * inv, my[ok] * inv, mz[ok] * inv
            ea, eb = ea[ok], eb[ok]
            dd = -(mx * PT[0, ea] + my * PT[1, ea] + mz * PT[2, ea])
            Kb = _sym10(mx, my, mz, dd, border_weight * L2[ok])
            _scatter_add(Q, ea, Kb)
            _scatter_add(Q, eb, Kb)
    return Q


def _edge_costs(Q: np.ndarray, PT: np.ndarray, u: np.ndarray, v: np.ndarray, vcls: np.ndarray,
                chunk: int = 1 << 18):
    """Collapse costs of the candidate edges u -> v (u removed, v kept), in chunks so the many
    temporaries per edge never exist for all edges at once. Returns (cost (K,), point (3,K),
    alt_u (K,), alt_v (K,)): alt_* = that end point is cheap enough to use when the best point
    would flip a face."""
    K = len(u)
    cost = np.empty(K)
    p = np.empty((3, K))
    alt_u = np.empty(K, bool)
    alt_v = np.empty(K, bool)
    for s0 in range(0, K, chunk):
        e = slice(s0, min(K, s0 + chunk))
        uu, vv = u[e], v[e]
        Qs = Q[:, uu] + Q[:, vv]
        pu, pv = PT[:, uu], PT[:, vv]
        mid = 0.5 * (pu + pv)
        pp = _solve_opt(Qs, mid)
        dv = pv - pu
        L2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]
        dm = pp - mid
        far = (dm[0] * dm[0] + dm[1] * dm[1] + dm[2] * dm[2]) > 4.0 * L2 + 1e-24
        lockv = vcls[vv] == LOCKED
        if far.any():
            pp[:, far] = mid[:, far]
        if lockv.any():
            pp[:, lockv] = pv[:, lockv]
        c = _qerr(Qs, pp[0], pp[1], pp[2])
        free = ~lockv
        c_u = _qerr(Qs, pu[0], pu[1], pu[2])
        c_v = _qerr(Qs, pv[0], pv[1], pv[2])
        for alt, ca in ((pu, c_u), (pv, c_v), (mid, _qerr(Qs, mid[0], mid[1], mid[2]))):
            better = free & (ca < c)
            if better.any():
                pp[:, better] = alt[:, better]
                c[better] = ca[better]
        np.maximum(c, 0.0, out=c)
        # if the best point flips a face, an end point may still do (always on flat areas):
        # allowed when it costs at most ~4x the best (tolerance scaled by quadric size)
        qscale = (Qs[0] + Qs[4] + Qs[7]) * L2
        tol = 4.0 * c + 1e-12 * qscale + 1e-300
        # flat areas cost 0 everywhere: prefer short edges there (as if the point moved off
        # the surface by 1e-4 of the edge) so the triangles stay even; negligible elsewhere
        c += 1e-8 * qscale
        alt_v[e] = free & (c_v <= tol)
        alt_u[e] = free & (c_u <= tol)
        cost[e] = c
        p[:, e] = pp
    return cost, p, alt_u, alt_v


def qem(pr: _Prep, target: int, keep_edges: bool = False, border_weight: float = BORDER_WEIGHT,
        pass_frac: float = 0.25, time_limit: float = 600.0):
    """Run vectorised QEM on prepared data. Returns (P, wpos, wattr, fw, fm, info)."""
    t0 = time.perf_counter()
    PT = np.ascontiguousarray(pr.P.T)            # (3,n)
    wpos = pr.wpos
    wattr = None if pr.wattr is None else pr.wattr.copy()
    fw = np.ascontiguousarray(pr.fw.T)           # (3,F)
    fm = None if pr.fm is None else pr.fm.copy()
    n = PT.shape[1]
    W = len(wpos)
    info: Dict[str, Any] = {"passes": 0, "stuck": False, "log": []}
    target = max(int(target), 1)
    if fw.shape[1] <= target or n == 0:
        return pr.P.copy(), wpos, wattr, pr.fw.copy(), fm, info
    Q = _initial_quadrics(PT, wpos[fw], fw, fm, keep_edges, border_weight)
    pool_mult = _POOL
    stall = 0
    rng = np.random.default_rng(12345)          # deterministic results run to run
    while fw.shape[1] > target:
        if time.perf_counter() - t0 > time_limit:
            info["timeout"] = True
            break
        info["passes"] += 1
        F = fw.shape[1]
        fp = wpos[fw]
        f0, f1, f2 = fp[0], fp[1], fp[2]
        fpf = fp.reshape(-1)
        fwf = fw.reshape(-1)
        lo, hi, cnt, h1, h2, he_edge = _edges(fp, n)

        # ---- classify edges: border, seam (wedge/material/hard edge), non-manifold
        bnd = cnt == 1
        two = cnt == 2
        nm = cnt > 2
        n1 = _nxt(h1, F)
        n2 = _nxt(h2, F)
        s1 = fpf[h1]
        lo_s = s1 == lo                      # half-edge h1 starts at lo?
        w_s_1, w_e_1 = fwf[h1], fwf[n1]      # wedges of face 1 at start/end of h1
        # second half-edge runs the other way (consistent winding) or the same way (one of the
        # two faces is flipped: still a manifold edge; only the wedge order differs)
        opp = fpf[h2] != s1
        w_s_2 = np.where(opp, fwf[n2], fwf[h2])   # wedges of face 2 at the same two positions
        w_e_2 = np.where(opp, fwf[h2], fwf[n2])
        w_s_2 = np.where(two, w_s_2, w_s_1)
        w_e_2 = np.where(two, w_e_2, w_e_1)
        wlo1 = np.where(lo_s, w_s_1, w_e_1); whi1 = np.where(lo_s, w_e_1, w_s_1)
        wlo2 = np.where(lo_s, w_s_2, w_e_2); whi2 = np.where(lo_s, w_e_2, w_s_2)
        two_ok = two
        seam = two_ok & ((wlo1 != wlo2) | (whi1 != whi2))
        g1 = h1 % F
        g2 = h2 % F
        if fm is not None:
            seam |= two_ok & (fm[g1] != fm[g2])
        if keep_edges and two.any():
            nx, ny, nz, _, _, _ = _face_normals_T(PT, fp)
            dot = np.where(opp, 1.0, -1.0) * (nx[g1] * nx[g2] + ny[g1] * ny[g2] + nz[g1] * nz[g2])
            la = np.sqrt((nx[g1] ** 2 + ny[g1] ** 2 + nz[g1] ** 2) * (nx[g2] ** 2 + ny[g2] ** 2 + nz[g2] ** 2))
            seam |= two_ok & (dot < CREASE_COS * la)
        nb = np.bincount(lo[bnd], minlength=n) + np.bincount(hi[bnd], minlength=n)
        ns = np.bincount(lo[seam], minlength=n) + np.bincount(hi[seam], minlength=n)
        nn = np.bincount(lo[nm], minlength=n) + np.bincount(hi[nm], minlength=n)
        deg = np.bincount(lo, minlength=n) + np.bincount(hi, minlength=n)
        vcls = np.full(n, LOCKED, np.int8)
        clean = nn == 0
        vcls[clean & (nb == 0) & (ns == 0)] = INTERIOR
        vcls[clean & (nb == 2) & (ns == 0)] = BORDER
        vcls[clean & (nb == 0) & (ns == 2)] = SEAM
        if keep_edges:
            vcls[vcls == BORDER] = LOCKED

        # ---- which way may each edge collapse (u removed -> v kept)
        cl, ch = vcls[lo], vcls[hi]
        okb = bnd & ~nm
        oks = seam & ~nm

        def allowed(cu_, cv_):
            r = (cu_ == INTERIOR) & ~nm
            r |= (cu_ == BORDER) & okb & ((cv_ == BORDER) | (cv_ == LOCKED))
            r |= (cu_ == SEAM) & oks & ((cv_ == SEAM) | (cv_ == LOCKED))
            return r

        # one wedge at u can not follow two different wedges at v
        ab = allowed(cl, ch) & ~((wlo1 == wlo2) & (whi1 != whi2))
        ba = allowed(ch, cl) & ~((whi1 == whi2) & (wlo1 != wlo2))
        if bnd.any():   # an isolated triangle must not vanish through its border edge
            bface = np.bincount(np.flatnonzero(cnt[he_edge] == 1) % F, minlength=F)
            lonely = bnd & (bface[g1] >= 3)
            ab &= ~lonely
            ba &= ~lonely
        # a closed tetrahedron (both ends of degree 3 inside) would fold flat
        tet = (deg[lo] == 3) & (deg[hi] == 3) & (cl == INTERIOR) & (ch == INTERIOR)
        ab &= ~tet
        ba &= ~tet
        cand = np.flatnonzero(ab | ba)
        if len(cand) == 0:
            info["stuck"] = True
            break
        fwd = ab[cand]
        u = np.where(fwd, lo[cand], hi[cand])
        v = np.where(fwd, hi[cand], lo[cand])
        ab = ba = cl = ch = okb = oks = nb = ns = nn = deg = tet = None      # (not needed past here: free them)
        n1 = n2 = s1 = lo_s = w_s_1 = w_e_1 = w_s_2 = w_e_2 = opp = None

        # ---- costs and target points (in chunks: the temporaries of every edge at once were the peak)
        cost, p, alt_u, alt_v = _edge_costs(Q, PT, u, v, vcls)

        # ---- pick a large independent set of cheap collapses
        need = F - target
        goal = need if need <= max(64, int(F * 0.02)) else min(need, max(64, int(F * pass_frac)))
        K = min(len(cand), max(64, int(goal * pool_mult)))
        pool = np.argpartition(cost, K - 1)[:K] if K < len(cand) else np.arange(len(cand))
        # unique priority keys in cost order (float32 bit patterns sort like non-negative
        # floats); ties broken at random so collapses that failed are not retried first
        pkey = (cost[pool].astype(np.float32).view(np.int32).astype(np.int64) << np.int64(32)) \
            | rng.permutation(len(pool)).astype(np.int64)
        cu, cv = u[pool], v[pool]
        cp = p[:, pool]
        alts = ((PT[:, cv], alt_v[pool]), (PT[:, cu], alt_u[pool]))
        ce = cand[pool]
        cf = fwd[pool]
        removes = cnt[ce]                      # faces removed by each collapse (1 or 2)
        alive = np.ones(len(pool), bool)
        blocked = np.zeros(n, bool)
        accepted: List[np.ndarray] = []
        n_acc_faces = 0
        rounds = 0
        for _round in range(_ROUNDS):
            idx = np.flatnonzero(alive & ~blocked[cu] & ~blocked[cv])
            if len(idx) == 0:
                break
            rounds += 1
            ki = pkey[idx]
            vmin = np.full(n, _BIG)
            np.minimum.at(vmin, cu[idx], ki)
            np.minimum.at(vmin, cv[idx], ki)
            fmin = np.minimum(np.minimum(vmin[f0], vmin[f1]), vmin[f2])
            vmin2 = np.full(n, _BIG)
            np.minimum.at(vmin2, f0, fmin)
            np.minimum.at(vmin2, f1, fmin)
            np.minimum.at(vmin2, f2, fmin)
            sel = idx[(vmin2[cu[idx]] == ki) & (vmin2[cv[idx]] == ki)]
            if len(sel) == 0:
                break
            ok = _validate(sel, cu, cv, cp, ce, cnt, lo, hi, fp, PT, n, alts)
            alive[sel] = False
            good = sel[ok]
            if len(good):
                accepted.append(good)
                n_acc_faces += int(removes[good].sum())
                mark = np.zeros(n, bool)
                mark[cu[good]] = True
                mark[cv[good]] = True
                tf = np.flatnonzero(mark[f0] | mark[f1] | mark[f2])
                blocked[f0[tf]] = True
                blocked[f1[tf]] = True
                blocked[f2[tf]] = True
            if n_acc_faces >= goal or len(good) < 0.02 * max(1, len(sel)):
                break
        info["log"].append((F, goal, K, rounds, n_acc_faces))
        if not accepted:
            if K >= len(cand):
                info["stuck"] = True
                break
            pool_mult *= 4.0
            stall += 1
            if stall > 6:
                info["stuck"] = True
                break
            continue
        stall = 0
        acc = np.concatenate(accepted)
        acc = acc[np.argsort(pkey[acc])]          # cheapest first
        csum = np.cumsum(removes[acc])
        if csum[-1] > need:
            cut = int(np.searchsorted(csum, need, side="right"))
            acc = acc[:max(cut, 1)]
        # wedges on both sides of each collapsing edge (u side -> v side)
        e = ce[acc]
        f = cf[acc]
        wu1 = np.where(f, wlo1[e], whi1[e]); wv1 = np.where(f, whi1[e], wlo1[e])
        wu2 = np.where(f, wlo2[e], whi2[e]); wv2 = np.where(f, whi2[e], wlo2[e])
        fw = _apply(cu[acc], cv[acc], cp[:, acc], wu1, wv1, wu2, wv2, fw, PT, Q, wattr, W)
        # drop faces that now have two equal corners
        fpn = wpos[fw]
        keep = (fpn[0] != fpn[1]) & (fpn[1] != fpn[2]) & (fpn[2] != fpn[0])
        fw = np.ascontiguousarray(fw[:, keep])
        if fm is not None:
            fm = fm[keep]
        # the next pass builds all of these again: let them go first (they were the memory peak)
        cost = p = alt_u = alt_v = u = v = cand = fwd = pool = pkey = cu = cv = cp = alts = ce = cf = None
        removes = alive = blocked = vmin = vmin2 = fmin = mark = tf = fpn = keep = None
        lo = hi = cnt = h1 = h2 = he_edge = wlo1 = whi1 = wlo2 = whi2 = seam = g1 = g2 = vcls = None
        bnd = two = nm = fp = fpf = fwf = f0 = f1 = f2 = None
    info["seconds"] = time.perf_counter() - t0
    return np.ascontiguousarray(PT.T), wpos, wattr, np.ascontiguousarray(fw.T), fm, info


def _validate(sel, cu, cv, cp, ce, cnt, lo, hi, fp, PT, n, alts=()) -> np.ndarray:
    """Check independent collapses: link condition (no non-manifold edges) and no flipped
    or degenerate faces. A collapse that flips at its chosen point is retried at the
    allowed alternative points `alts` [(positions (3,K), allowed (K,)), ...]; the point
    that passes is written back into cp."""
    S = len(sel)
    cid = np.full(n, -1, np.int64)
    cid[cu[sel]] = np.arange(S)
    cid[cv[sel]] = np.arange(S)
    # link condition: common neighbours of u and v == faces on the edge
    ok = np.ones(S, bool)
    ma, mb = cid[lo], cid[hi]
    own = (ma >= 0) & (ma == mb)
    e1m = (ma >= 0) & ~own
    e2m = (mb >= 0) & ~own
    cs = np.concatenate([ma[e1m], mb[e2m]])
    ws = np.concatenate([hi[e1m], lo[e2m]])
    if len(cs):
        key = np.sort(cs * np.int64(n) + ws)
        dup = key[1:][key[1:] == key[:-1]]
        common = np.bincount(dup // np.int64(n), minlength=S)
        ok &= common <= cnt[ce[sel]]
    # faces around each collapse that survive it (faces holding both ends disappear)
    c0, c1, c2 = cid[fp[0]], cid[fp[1]], cid[fp[2]]
    touch = np.flatnonzero((c0 >= 0) | (c1 >= 0) | (c2 >= 0))
    if len(touch) == 0:
        return ok
    c0, c1, c2 = c0[touch], c1[touch], c2[touch]
    m0, m1, m2 = c0 >= 0, c1 >= 0, c2 >= 0
    keepf = (m0.astype(np.int8) + m1 + m2) == 1
    c = np.maximum(np.maximum(c0, c1), c2)[keepf]
    mods = (m0[keepf], m1[keepf], m2[keepf])
    idx = fp[:, touch[keepf]]
    old = [PT[:, idx[j]] for j in range(3)]
    e0 = old[1] - old[0]
    e1 = old[2] - old[0]
    a0 = _cross_cols(e0[0], e0[1], e0[2], e1[0], e1[1], e1[2])
    l0 = np.sqrt(a0[0] ** 2 + a0[1] ** 2 + a0[2] ** 2)

    def flips(pos: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """bad (S,) for collapses moved to pos (3,S), checking only faces in `rows`."""
        cc = c[rows]
        newp = pos[:, cc]
        new = [np.where(mods[j][rows], newp, old[j][:, rows]) for j in range(3)]
        f0 = new[1] - new[0]
        f1 = new[2] - new[0]
        a1 = _cross_cols(f0[0], f0[1], f0[2], f1[0], f1[1], f1[2])
        l1 = np.sqrt(a1[0] ** 2 + a1[1] ** 2 + a1[2] ** 2)
        dot = a0[0][rows] * a1[0] + a0[1][rows] * a1[1] + a0[2][rows] * a1[2]
        lr = l0[rows]
        badf = (lr > 0) & ((dot <= FLIP_COS * lr * l1) | (l1 <= 1e-9 * lr))
        bad = np.zeros(S, bool)
        bad[cc[badf]] = True
        return bad

    allrows = np.arange(len(c))
    bad = flips(cp[:, sel], allrows)
    for apos, aok in alts:
        retry = ok & bad & aok[sel]
        if not retry.any():
            continue
        rows = np.flatnonzero(retry[c])
        bad2 = flips(apos[:, sel], rows)
        fixed = retry & ~bad2
        if fixed.any():
            win = sel[fixed]
            cp[:, win] = apos[:, win]
            bad[fixed] = False
    return ok & ~bad


def _apply(au, av, ap, wu1, wv1, wu2, wv2, fw, PT, Q, wattr, W):
    """Collapse the accepted edges (u -> v at point ap (3,A)). Updates PT, Q, wattr in
    place and returns the remapped wedge faces."""
    pu, pv = PT[:, au], PT[:, av]
    d = pv - pu
    L2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    dp = ap - pu
    t = np.clip((dp[0] * d[0] + dp[1] * d[1] + dp[2] * d[2]) / np.where(L2 > 0, L2, 1.0), 0.0, 1.0)[:, None]
    if wattr is not None:
        a1 = (1.0 - t) * wattr[wu1] + t * wattr[wv1]
        a2 = (1.0 - t) * wattr[wu2] + t * wattr[wv2]
        wattr[wv1] = a1
        wattr[wv2] = a2      # same wedge as wv1 unless the edge is a seam
    wmap = np.arange(W, dtype=np.int64)
    wmap[wu1] = wv1
    wmap[wu2] = wv2
    PT[:, av] = ap
    Q[:, av] += Q[:, au]
    return wmap[fw]


# ----------------------------------------------------------------------------------------
# grid vertex clustering
# ----------------------------------------------------------------------------------------

def _cluster_once(pr: _Prep, cell: float):
    """Cluster vertices on a grid of the given cell size (normalised units).
    Returns (cell id per position, number of cells, kept face indices, cell coords, origin)."""
    P = pr.P
    lo = P.min(0) if len(P) else np.zeros(3)
    q = np.floor((P - lo) / cell).astype(np.int64)
    dims = q.max(0) + 1 if len(q) else np.ones(3, np.int64)
    if float(dims[0]) * float(dims[1]) * float(dims[2]) < 2.0 ** 62:
        ckey = (q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]
        _, cinv = np.unique(ckey, return_inverse=True)
    else:
        _, cinv = np.unique(q, axis=0, return_inverse=True)
    cinv = cinv.reshape(-1)
    ncell = int(cinv.max()) + 1 if len(cinv) else 0
    fpc = cinv[pr.wpos[pr.fw]]
    ok = (fpc[:, 0] != fpc[:, 1]) & (fpc[:, 1] != fpc[:, 2]) & (fpc[:, 2] != fpc[:, 0])
    idx = np.flatnonzero(ok)
    if len(idx):
        s = np.sort(fpc[idx], axis=1).astype(np.uint32)
        first, _ = _unique_rows(s)
        idx = idx[np.sort(first)]
    return cinv, ncell, idx, q, lo


def cluster(pr: _Prep, target: int, aim: float = 1.04):
    """Grid vertex clustering to about aim*target faces (cell size found by secant steps
    on log(faces) vs log(cell)). Returns (P, wpos, wattr, fw, fm, info) like qem()."""
    t0 = time.perf_counter()
    info: Dict[str, Any] = {"evals": 0}
    P = pr.P
    n = len(P)
    fpT = np.ascontiguousarray(pr.wpos[pr.fw].T)
    PT = np.ascontiguousarray(P.T)
    nx, ny, nz, x0, y0, z0 = _face_normals_T(PT, fpT)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz)
    area = 0.5 * float(ln.sum())
    s = np.where(ln > 0, 1.0 / np.where(ln > 0, ln, 1.0), 0.0)
    nx, ny, nz = nx * s, ny * s, nz * s
    K = _sym10(nx, ny, nz, -(nx * x0 + ny * y0 + nz * z0), 0.5 * ln)
    Qv = np.zeros((10, n))
    for k in range(3):
        _scatter_add(Qv, fpT[k], K)

    want = max(4.0, aim * target)
    # faces ~ c * area / cell^2: start with c ~ 3, then secant steps in log space
    cell = math.sqrt(area * 3.0 / want) if area > 0 else 1.0 / math.sqrt(want)
    best = None
    tried: List[Tuple[float, int]] = []
    for _ in range(8):
        res = _cluster_once(pr, cell)
        info["evals"] += 1
        nf = len(res[2])
        tried.append((cell, nf))
        if best is None:
            best = (cell, nf) + res
        else:
            bnf = best[1]
            # prefer the smallest result that is still >= target; else the biggest one below
            if (nf >= target and (bnf < target or nf < bnf)) or (bnf < target and nf > bnf):
                best = (cell, nf) + res
        if target <= nf <= target * (aim + 0.08):
            break
        slope = -2.0
        if len(tried) >= 2:
            (ca, na), (cb, nb_) = tried[-2], tried[-1]
            if na > 0 and nb_ > 0 and ca != cb and na != nb_:
                slope = min(-0.5, max(-4.0, math.log(nb_ / na) / math.log(cb / ca)))
        cell = cell * (max(nf, 1) / want) ** (-1.0 / slope)
    cell, nf, cinv, ncell, idx, q, lo = best
    info["cell"] = cell * pr.scale

    # representative point per cell: quadric optimum, clamped to its cell
    Qc = np.stack([np.bincount(cinv, weights=Qv[j], minlength=ncell) for j in range(10)])
    cnt = np.maximum(np.bincount(cinv, minlength=ncell), 1).astype(np.float64)
    mean = np.stack([np.bincount(cinv, weights=PT[k], minlength=ncell) for k in range(3)]) / cnt
    rep = _solve_opt(Qc, mean, reg=1e-2)
    cq = np.zeros((ncell, 3))
    cq[cinv] = q
    cmin = (lo + cq * cell).T
    rep = np.clip(rep, cmin - 0.05 * cell, cmin + 1.05 * cell)
    bad = ~np.isfinite(rep).all(0)
    rep[:, bad] = mean[:, bad]

    # output wedges: one per (cell, uv chart bucket); attributes averaged
    fw = pr.fw[idx]
    fm = pr.fm[idx] if pr.fm is not None else None
    wcell = cinv[pr.wpos]
    if pr.wattr is not None and pr.nuv:
        uvc = pr.wattr[:, pr.ncol:pr.ncol + pr.nuv]
        fp = pr.wpos[pr.fw]
        e_uv = np.sqrt(((uvc[pr.fw[:, 1]] - uvc[pr.fw[:, 0]]) ** 2).sum(1))
        e_p = np.sqrt(((P[fp[:, 1]] - P[fp[:, 0]]) ** 2).sum(1))
        okr = e_p > 0
        uv_per = float(np.median(e_uv[okr] / e_p[okr])) if okr.any() else 1.0
        step = max(4.0 * cell * uv_per, 1e-6)
        qb = np.floor(np.where(np.isfinite(uvc), uvc, 0.0) / step).astype(np.int64)
        qb -= qb.min(0)
        span = qb.max(0) + 1
        if float(ncell) * float(span[0]) * float(span[1]) < 2.0 ** 62:
            key = (wcell * span[0] + qb[:, 0]) * span[1] + qb[:, 1]
            _, gid = np.unique(key, return_inverse=True)
        else:
            _, gid = np.unique(np.stack([wcell, qb[:, 0], qb[:, 1]], 1), axis=0, return_inverse=True)
        gid = gid.reshape(-1)
    else:
        gid = wcell
    if pr.wpiece is not None and len(gid):              # (a split seam's pieces keep a wedge each in a cell)
        _, gid = np.unique(np.stack([gid, pr.wpiece], 1), axis=0, return_inverse=True)
        gid = gid.reshape(-1)
    ng = int(gid.max()) + 1 if len(gid) else 0
    gcell = np.zeros(ng, np.int64)
    gcell[gid] = wcell
    wattr = None
    if pr.wattr is not None:
        gc = np.maximum(np.bincount(gid, minlength=ng), 1).astype(np.float64)
        wattr = np.stack([np.bincount(gid, weights=pr.wattr[:, k], minlength=ng)
                          for k in range(pr.wattr.shape[1])], 1) / gc[:, None]
    if pr.wsrc is not None and ng:
        # keep_source: each new wedge stands for the member wedge nearest its cell's point
        d2 = ((P[pr.wpos] - rep.T[gcell[gid]]) ** 2).sum(axis=1)
        o2 = np.lexsort((d2, gid))
        g_s = gid[o2]
        first = np.ones(len(o2), bool)
        first[1:] = g_s[1:] != g_s[:-1]
        gsrc = np.zeros(ng, np.int64)
        gsrc[g_s[first]] = pr.wsrc[o2[first]]
        info["wsrc"] = gsrc
    info["seconds"] = time.perf_counter() - t0
    return np.ascontiguousarray(rep.T), gcell, wattr, gid[fw], fm, info


# ----------------------------------------------------------------------------------------
# optional accelerators
# ----------------------------------------------------------------------------------------

def _accelerated(positions, faces, target: int) -> Optional[Tuple[np.ndarray, np.ndarray, str]]:
    if os.environ.get("C3D_NO_ACCEL"):
        return None
    P = np.ascontiguousarray(np.asarray(positions, dtype=np.float32).reshape(-1, 3))
    Fc = np.asarray(faces).reshape(-1, 3)
    # native code gets clean input only (a bad index there is a crash, not an exception)
    if (len(P) == 0 or len(Fc) == 0 or not np.isfinite(P).all() or int(Fc.min()) < 0
            or int(Fc.max()) >= len(P)):
        return None
    Fc = np.ascontiguousarray(Fc.astype(np.int32))
    out = None
    try:
        import fast_simplification as _fs  # type: ignore
        red = 1.0 - float(target) / max(1, len(Fc))
        r = _fs.simplify(P, Fc, target_reduction=red, agg=7)
        out = (np.asarray(r[0]), np.asarray(r[1]), "fast_simplification")
    except Exception:
        out = None
    if out is None:
        try:
            import pyfqmr  # type: ignore
            s = pyfqmr.Simplify()
            s.setMesh(P, Fc)
            s.simplify_mesh(target_count=int(target), aggressiveness=7, preserve_border=True, verbose=0)
            r = s.getMesh()
            out = (np.asarray(r[0]), np.asarray(r[1]), "pyfqmr")
        except Exception:
            out = None
    if out is None:
        return None
    pos, fc, name = out
    try:
        pos = np.asarray(pos, np.float32).reshape(-1, 3)
        fc = np.asarray(fc, np.int64).reshape(-1, 3)
    except Exception:
        return None
    if len(fc) == 0 or not np.isfinite(pos).all() or fc.min() < 0 or fc.max() >= len(pos):
        return None
    if len(fc) > 1.1 * target + 10 or len(fc) < 0.5 * target:
        return None
    return pos, fc.astype(np.int32), name


def _nearest_attr(src_pos: np.ndarray, src_attr: np.ndarray, dst_pos: np.ndarray) -> np.ndarray:
    """Attribute of the nearest source vertex (grid hash, a few rings)."""
    lo = src_pos.min(0)
    ext = float((src_pos.max(0) - lo).max()) or 1.0
    cell = ext / max(1.0, len(src_pos) ** (1.0 / 3.0))
    qs = np.floor((src_pos - lo) / cell).astype(np.int64)
    qd = np.floor((dst_pos - lo) / cell).astype(np.int64)
    dims = np.maximum(qs.max(0), qd.max(0)) + 3
    def key(q):
        return ((q[:, 0] + 1) * dims[1] + (q[:, 1] + 1)) * dims[2] + (q[:, 2] + 1)
    ks = key(qs)
    order = np.argsort(ks)
    ks_sorted = ks[order]
    best_d = np.full(len(dst_pos), np.inf)
    best_i = np.zeros(len(dst_pos), np.int64)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                kd = key(qd + np.array([dx, dy, dz]))
                a = np.searchsorted(ks_sorted, kd, "left")
                b = np.searchsorted(ks_sorted, kd, "right")
                m = b > a
                j = order[np.minimum(a, len(order) - 1)]
                dist = ((src_pos[j] - dst_pos) ** 2).sum(1)
                better = m & (dist < best_d)
                best_d[better] = dist[better]
                best_i[better] = j[better]
    return src_attr[best_i]


# ----------------------------------------------------------------------------------------
# front door
# ----------------------------------------------------------------------------------------

def target_from_amount(amount: float, n_faces: int) -> int:
    """'0.3' -> 30% of the faces, '5000' -> 5000 faces (clamped to 4..n)."""
    a = float(amount)
    if not math.isfinite(a):
        a = 1.0
    if a <= 1.0:
        t = int(round(max(a, 0.0) * n_faces))
    else:
        t = int(round(a))
    return int(min(max(t, min(4, n_faces)), n_faces))


def simplify(positions, faces, target: int, colors=None, uvs=None, face_materials=None,
             mode: str = "collapse", keep_edges: bool = False, accelerate: bool = True,
             keep_source: bool = False, groups=None) -> SimplifyResult:
    """Reduce a triangle mesh to about `target` faces.

    mode: 'collapse' (QEM edge collapse, best quality) or 'cluster' (grid clustering,
    fastest, then a short QEM pass to land on the target). keep_source: SimplifyResult.source says, for each
    output vertex, the input vertex it stands for (the one its surviving wedge began as; for a clustered wedge, its
    member nearest the cell's point): what a vertex's bone influences follow (rig.py). It turns the accelerators
    off (they keep no such mapping). groups: an int per input vertex; coincident vertices with different ones are
    kept apart (wedges of their own, as on a UV seam), so each keeps its own source (_prepare)."""
    t0 = time.perf_counter()
    faces_in = np.asarray(faces).reshape(-1, 3)
    F0 = len(faces_in)
    target = int(max(0, target))
    info: Dict[str, Any] = {"before": F0, "target": target, "mode": mode}
    if F0 == 0 or target >= F0:
        res = SimplifyResult(np.asarray(positions, np.float32).reshape(-1, 3), faces_in.astype(np.int32),
                             None if colors is None else np.asarray(colors, np.float32),
                             None if uvs is None else np.asarray(uvs, np.float32),
                             None if face_materials is None else np.asarray(face_materials, np.int32))
        if keep_source:
            res.source = np.arange(len(res.positions), dtype=np.int64)
        info.update(after=F0, reached=True, seconds=0.0, unchanged=True)
        res.info = info
        return res

    if (accelerate and not keep_source and mode == "collapse" and F0 > 300_000 and uvs is None
            and face_materials is None and not keep_edges):
        acc = _accelerated(positions, faces_in, target)
        if acc is not None:
            pos, fc, name = acc
            col = None
            if colors is not None:
                col = _nearest_attr(np.asarray(positions, np.float32), np.asarray(colors, np.float32), pos)
            res = SimplifyResult(pos, fc, col, None, None)
            info.update(after=len(fc), reached=abs(len(fc) - target) <= 0.02 * target + 2,
                        backend=name, seconds=time.perf_counter() - t0)
            res.info = info
            return res

    pr = _prepare(positions, faces_in, colors, uvs, face_materials, keep_source=keep_source, groups=groups)
    info["dropped"] = pr.dropped
    F1 = len(pr.fw)
    if F1 <= target:
        out = _finish(pr, pr.P, pr.wpos, pr.wattr, pr.fw, pr.fm, pr.wsrc)
        info.update(after=len(out.faces), reached=True, seconds=time.perf_counter() - t0)
        out.info = info
        return out
    ws = pr.wsrc                    # (keep_source: the input vertex of each wedge the current arrays index)
    if mode == "cluster":
        P, wpos, wattr, fw, fm, ci = cluster(pr, target)
        ws = ci.pop("wsrc", None)
        info["cluster"] = ci
        if len(fw) > target * 1.02:
            pr2 = _Prep(P=P, wpos=wpos, wattr=wattr, fw=fw, fm=fm, center=pr.center, scale=pr.scale,
                        ncol=pr.ncol, nuv=pr.nuv, dropped=0, wsrc=ws)
            # clustering can leave unused cells: compact before QEM
            pr2 = _compact(pr2)
            ws = pr2.wsrc
            P, wpos, wattr, fw, fm, qi = qem(pr2, target, keep_edges=keep_edges)
            info["qem"] = qi
        out = _finish(pr, P, wpos, wattr, fw, fm, ws)
    elif F1 > COLLAPSE_MAX:
        # edge collapse holds ~1 KB per triangle: past COLLAPSE_MAX, grid clustering (~0.5 KB, fast) first
        # brings the mesh down to COLLAPSE_MAX (or the target), then collapse takes it the rest of the way
        if keep_edges:
            raise ValueError(f"keep_edges works on at most {COLLAPSE_MAX:,} triangles ({F1:,} given)")
        P, wpos, wattr, fw, fm, ci = cluster(pr, max(target, COLLAPSE_MAX), aim=1.0)
        ws = ci.pop("wsrc", None)
        info["cluster"] = ci
        info["pre_cluster"] = len(fw)
        if len(fw) > target * 1.02 and len(fw) <= COLLAPSE_MAX * 1.1:     # (a target past the limit: clustered only)
            pr2 = _compact(_Prep(P=P, wpos=wpos, wattr=wattr, fw=fw, fm=fm, center=pr.center, scale=pr.scale,
                                 ncol=pr.ncol, nuv=pr.nuv, dropped=0, wsrc=ws))
            ws = pr2.wsrc
            P = wpos = wattr = fw = fm = None
            P, wpos, wattr, fw, fm, qi = qem(pr2, target)
            info.update(qi)
        out = _finish(pr, P, wpos, wattr, fw, fm, ws)
    else:
        P, wpos, wattr, fw, fm, qi = qem(pr, target, keep_edges=keep_edges)
        info.update(qi)
        out = _finish(pr, P, wpos, wattr, fw, fm, ws)
    after = len(out.faces)
    info.update(after=after, reached=after <= target * 1.02 + 2, backend="numpy",
                seconds=time.perf_counter() - t0)
    out.info = info
    return out


def _compact(pr: _Prep) -> _Prep:
    """Drop unused positions/wedges (after clustering) so arrays stay small."""
    if len(pr.fw) == 0:
        return pr
    wused, finv = np.unique(pr.fw.reshape(-1), return_inverse=True)
    fw = finv.reshape(-1, 3).astype(np.int64)
    wp = pr.wpos[wused]
    pused, pinv = np.unique(wp, return_inverse=True)
    wpos = pinv.reshape(-1).astype(np.int64)
    P = pr.P[pused]
    wattr = pr.wattr[wused] if pr.wattr is not None else None
    # remove duplicate faces (same three positions) that clustering may leave
    fp = wpos[fw]
    s = np.sort(fp, axis=1).astype(np.uint32)
    first, _ = _unique_rows(s)
    keep = np.sort(first)
    fw = fw[keep]
    fm = pr.fm[keep] if pr.fm is not None else None
    return _Prep(P=P, wpos=wpos, wattr=wattr, fw=fw, fm=fm, center=pr.center, scale=pr.scale,
                 ncol=pr.ncol, nuv=pr.nuv, dropped=0, wsrc=pr.wsrc[wused] if pr.wsrc is not None else None,
                 wpiece=pr.wpiece[wused] if pr.wpiece is not None else None)


def bone_groups(joints: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """A label per vertex for its bone rows (joints, weights): equal labels for the same influences, in any slot
    order, weights to 1e-4 (a seam's two copies of one vertex share theirs; a segmented character's head ring and
    neck ring, on different bones, do not)."""
    j = np.asarray(joints, dtype=np.int64).reshape(-1, 4)
    w = np.asarray(weights, dtype=np.float64).reshape(-1, 4)
    q = np.round(np.where(np.isfinite(w), np.clip(w, 0.0, 1.0), 0.0) * 10000).astype(np.int64)
    code = np.where(q > 0, np.clip(j, 0, 65535) * 10001 + q, 0)
    _, inv = _unique_rows(np.sort(code, axis=1).astype(np.uint32))      # (codes stay under 2**32)
    return inv


def simplify_mesh(mesh, target: int, mode: str = "collapse", keep_edges: bool = False):
    """Simplify a chimera3d.scene.Mesh -> (new Mesh, info). Normals are dropped (recomputed). A rigged mesh's
    bone influences (joints, weights) follow keep_source: each output vertex takes its source vertex's rows (a
    survivor's own, never a blend of two parts' bones); coincident vertices on different bones stay apart
    (bone_groups), so each side of a split seam keeps its own."""
    from .scene import Mesh
    skin = mesh.joints is not None and mesh.weights is not None and \
        mesh.joints.shape == (mesh.n_verts, 4) and mesh.weights.shape == (mesh.n_verts, 4)
    r = simplify(mesh.positions, mesh.faces, target, colors=mesh.colors, uvs=mesh.uvs,
                 face_materials=mesh.face_materials, mode=mode, keep_edges=keep_edges, keep_source=skin,
                 groups=bone_groups(mesh.joints, mesh.weights) if skin else None)
    if r.info.get("unchanged"):
        return mesh.copy(), r.info
    src = r.source if skin and r.source is not None and len(r.source) == len(r.positions) else None
    out = Mesh(positions=r.positions, faces=r.faces, normals=None, colors=r.colors, uvs=r.uvs,
               face_materials=r.face_materials, smooth=mesh.smooth,
               joints=mesh.joints[src] if src is not None else None,
               weights=mesh.weights[src] if src is not None else None)
    return out, r.info

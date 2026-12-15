"""Point-cloud and splat commands: downsample, denoise, crop, sample, pointsize,
points-to-mesh (the Mixxer bridge), splat-tune, to-points.

Pure helpers that need no Scene (other modules may import them):

* :func:`morton_codes` / :func:`knn_mean_dist` - grid-hash (Morton order) k-nearest
  neighbour distances, no scipy.
* :func:`voxel_groups`, :func:`voxel_average` - voxel grid averaging (colours, normals, radii).
* :func:`stratified_indices` - spatially even subset of an exact size.
* :func:`points_to_triangles` - one small triangle per point, facing a direction
  (Mixxer only loads meshes with faces; <= 21,845 points keeps <= 65,535 vertices).
* :func:`splat_merge` - moment-matched merge of the splats in each voxel.

morton_codes, knn_mean_dist, point_spacing, stratified_indices and points_to_triangles live in
io/convert.py (re-exported here): 'points-to-mesh' and 'export --target mixxer' build their
tiny-triangle meshes with the same io.convert.points_to_tri_mesh.

Conventions (scene.py): point colours LINEAR RGBA, splat colours sRGB, splat scales are
linear std devs, rotations (w,x,y,z), opacity 0..1. Radii, point_size and splat scales are in
OBJECT space: the object's mean scale |det|^(1/3) turns them into world sizes.
"""
from __future__ import annotations

import difflib
import io
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..io import convert as cv
from ..io.convert import (_SHIFTS, _facing_basis, _spread3, knn_mean_dist, morton_codes,  # noqa: F401 (re-exports)
                          point_spacing, points_to_triangles, stratified_indices)
from ..mesh_utils import skin_attrs
from ..registry import Arg, C3DError, Result, command, number
from ..scene import (Group, Mesh, Obj, Points, Scene, Splats, matrix3_to_quat, quat_to_matrix3, srgb_to_linear,
                     transform_normals, transform_points)

MIXXER_MAX_POINTS = 21845          # x3 vertices = 65,535 (uint16 indices in the Mixxer GLB)
RESERVED_PREFIXES = ("MX_", "MX ", "L_", "CAM_", "FX_", "AUDIO_CTRL")
_MAX_SAMPLE = 5_000_000


# ----------------------------------------------------------------------------------------
# number reading (accept near-misses: 50k, 1.5M, 20,000, 30%, 0.05m, 2cm, 5mm)
# ----------------------------------------------------------------------------------------

# the number itself (sign, digits with 20,000 thousands or a 0,5 decimal comma, decimal point, exponent),
# then the unit letters; the number is read by registry.number, so every command takes the same forms
_AMOUNT_RE = re.compile(r"^\s*([-+]?(?:\d[\d,_]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([a-zA-Z%°]*)\s*$")
_COUNT_UNITS = ("pts", "pt", "points", "point", "p", "splats", "splat", "tris", "tri", "triangles", "triangle",
                "faces", "face", "polys", "poly", "polygons", "polygon", "verts", "vertices", "vertex")
_UNIT_HELP = "Use e.g. 20000, 50k, 30% or 0.05m"
_SHARE_WORDS = {"half": 0.5, "quarter": 0.25, "third": 1.0 / 3.0, "tenth": 0.1}


def read_amount(tok, what: str = "amount", hint: str = _UNIT_HELP) -> Tuple[float, str]:
    """'50k' -> (50000, 'count'); '1.5M' -> (1500000, 'count'); '30%' -> (0.3, '%');
    '2cm' -> (0.02, 'm'); '0.05m' -> (0.05, 'm'); '0.3' -> (0.3, ''); '0,5' -> (0.5, '')
    (a decimal comma; '20,000' is twenty thousand, as registry.number reads them). Raises C3DError
    (with `hint`)."""
    if isinstance(tok, (int, float)) and not isinstance(tok, bool):
        return float(tok), ""
    s = str(tok).strip()
    if s.lower() in _SHARE_WORDS:                 # 'half' -> keep 50%
        return _SHARE_WORDS[s.lower()], "%"
    m = _AMOUNT_RE.match(s)
    if not m:
        raise C3DError(f"{what}: '{tok}' is not a number. {hint}")
    try:
        v = number(m.group(1), "float")
    except (ValueError, OverflowError):
        raise C3DError(f"{what}: '{tok}' is not a number. {hint}")
    if m.group(2) == "M":                      # capital M = million; small m = metres
        return v * 1e6, "count"
    unit = m.group(2).lower()
    if unit in ("", "x"):
        return v, ""
    if unit in ("%", "percent", "pct"):
        return v / 100.0, "%"
    if unit in ("k", "thousand"):
        return v * 1e3, "count"
    if unit in ("mil", "million"):
        return v * 1e6, "count"
    if unit in ("m", "meter", "meters", "metre", "metres"):
        return v, "m"
    if unit in ("cm", "centimeter", "centimeters", "centimetre", "centimetres"):
        return v / 100.0, "m"
    if unit in ("mm", "millimeter", "millimeters", "millimetre", "millimetres"):
        return v / 1000.0, "m"
    if unit in _COUNT_UNITS:
        return v, "count"
    raise C3DError(f"{what}: unknown unit '{unit}' in '{tok}'. Use m, cm, mm, %, or k (thousands)")


_FILLER = {"to", "by", "at", "keep", "of", "about", "around", "approx", "approximately", "only", "~", "=",
           "a", "an", "the", "one",
           "amount", "ratio", "share", "count", "size", "radius", "budget", "voxel"}


def _reads(tok: str, what: str) -> bool:
    try:
        read_amount(tok, what)
        return True
    except C3DError:
        return False


def amount_text(scene: Scene, raw, what: str, example: str, kinds: Optional[Sequence[str]] = None,
                hint: str = _UNIT_HELP):
    """The positional amount of a command, declared as a 'text' arg so that a misspelled
    object name in a one-object scene ('decimate sphre 0.5': the parser fills in the only
    object) arrives here as 'sphre 0.5' and gets a did-you-mean answer instead of
    "unexpected '0.5'". Accepts '2 cm', '50 %', '30 percent', 'to 5000'. Returns one token
    for read_amount (or None/number unchanged)."""
    if raw is None or isinstance(raw, (int, float)):
        return raw
    toks = [t for t in str(raw).split() if t.lower() not in _FILLER]
    if not toks:
        raise C3DError(f"{what}: missing. Example: {example}")
    i = 0
    glued: List[str] = []
    while i < len(toks):                   # '2 cm' -> '2cm', '50 %' -> '50%'
        t = toks[i]
        i += 1
        if i < len(toks) and re.fullmatch(r"[a-zA-Z%]+", toks[i]) and _reads(t + toks[i], what):
            t += toks[i]
            i += 1
        glued.append(t)
        # a count word after a number that reads alone ('20k tris', '2 k polys'): the number says it all
        while i < len(toks) and toks[i].lower() in _COUNT_UNITS and _reads(t, what):
            i += 1
    first = glued[0]
    try:
        read_amount(first, what, hint)
        first_ok = True
    except C3DError:
        first_ok = False
    if first_ok and len(glued) == 1:
        return first
    if not first_ok and scene is not None:
        low = {k.lower(): k for k in scene.objects}
        close = difflib.get_close_matches(first, list(scene.objects), n=3, cutoff=0.6)
        if len(glued) > 1 or close:        # a word where the object name goes: name the fix
            if first.lower() in low:
                raise C3DError(f"{what}: one object per command (or 'all'), then the number. "
                               f"Example: {example}")
            scene.get(first, kinds)        # raises 'no object named ... did you mean ...'
    if not first_ok:
        read_amount(first, what, hint)     # raises the not-a-number message
    raise C3DError(f"{what}: give one number, not '{raw}'. Example: {example}")


def _fmt(v: float, nd: int = 3) -> str:
    if abs(float(v)) >= 1e9:                     # absurd input: 1e+300, not 300 digits
        return f"{float(v):.3g}"
    s = f"{float(v):.{nd}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _big(v) -> str:
    """A count for messages: 20,000 (1e+300 for absurd input)."""
    v = float(v)
    return f"{int(round(v)):,}" if abs(v) < 1e12 else f"{v:.3g}"


def _metres(v: float) -> str:
    v = float(v)
    if math.isfinite(v):
        v = float(f"{v:.10g}")                  # 0.0099999999 (float noise) is 1 cm, not 10 mm
    if 0 < abs(v) < 1e-5 or abs(v) >= 1e9:
        return f"{v:.3g} m"
    if 0 < abs(v) < 0.01:
        return f"{_fmt(v * 1000, 2)} mm"
    if abs(v) < 1:
        return f"{_fmt(v * 100, 2)} cm"
    return f"{_fmt(v, 3)} m"


def _n(n: int, word: str) -> str:
    """'1 point', '2 points', '1 tri': a count and its word (singular for one)."""
    n = int(n)
    return f"{n:,} {word[:-1] if n == 1 and word.endswith('s') else word}"


def _pct(a: int, b: int) -> str:
    """Share a/b as a short percent that never rounds to a misleading 0% or 100%."""
    if b <= 0:
        return "0%"
    p = 100.0 * a / b
    if a == 0 or a == b:
        return f"{p:.0f}%"
    if p < 0.01:
        return "<0.01%"
    if p > 99.99:
        return ">99.99%"
    if p >= 99:
        return f"{p:.2f}".rstrip("0").rstrip(".") + "%"
    if p >= 10:
        return f"{p:.0f}%"
    if p >= 1:
        return f"{p:.1f}%"
    return f"{p:.2f}%"


def safe_name(base: str) -> str:
    """Never create Mixxer-reserved names (MX_, L_, CAM_, FX_, AUDIO_CTRL)."""
    b = (base or "object").strip().replace(" ", "_") or "object"
    if b.upper().startswith(tuple(p.upper() for p in RESERVED_PREFIXES)):
        b = "C3D_" + b
    return b


# ----------------------------------------------------------------------------------------
# voxel grid (the grid hash / Morton order, kNN spacing and stratified subsets are in
# io/convert.py, imported above)
# ----------------------------------------------------------------------------------------

def voxel_groups(P: np.ndarray, voxel: float) -> Tuple[np.ndarray, int]:
    """Group id (0..G-1) of each point on a grid of cell size `voxel`. The grid is anchored at
    the world origin, so running the same voxel twice changes nothing the second time and
    several objects share one grid."""
    P = np.asarray(P, dtype=np.float64)
    if len(P) == 0:
        return np.zeros(0, np.int64), 0
    lo = P.min(0)
    ext = float((P.max(0) - lo).max())
    v = float(voxel)
    if not (v > 0 and math.isfinite(v)):
        v = ext or 1.0
    v = max(v, ext * 2.0 ** -40, 1e-300)         # a near-zero voxel: every point its own cell, no overflow
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        sc = P / v
        if not (np.isfinite(sc).all() and np.abs(sc).max() < 2.0 ** 52):
            sc = (P - lo) / v                    # far from the origin: anchor the grid at the corner
    q = np.floor(np.nan_to_num(sc)).astype(np.int64)
    q -= q.min(0)
    dims = q.max(0) + 1
    if float(dims[0]) * float(dims[1]) * float(dims[2]) < 2.0 ** 62:
        key = (q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]
        _, gid = np.unique(key, return_inverse=True)
    else:
        _, gid = np.unique(q, axis=0, return_inverse=True)
    gid = gid.reshape(-1)
    return gid, int(gid.max()) + 1


def _group_mean(gid: np.ndarray, ng: int, A: np.ndarray, w: Optional[np.ndarray] = None) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    if A.ndim == 1:
        A = A[:, None]
    if w is None:
        cnt = np.maximum(np.bincount(gid, minlength=ng), 1).astype(np.float64)
        return np.stack([np.bincount(gid, weights=A[:, j], minlength=ng) for j in range(A.shape[1])], 1) / cnt[:, None]
    ws = np.bincount(gid, weights=w, minlength=ng)
    ws = np.where(ws > 0, ws, 1.0)
    return np.stack([np.bincount(gid, weights=A[:, j] * w, minlength=ng) for j in range(A.shape[1])], 1) / ws[:, None]


def voxel_average(P, voxel: float, colors=None, normals=None, radii=None) -> Dict[str, Optional[np.ndarray]]:
    """Average points (and their colours/normals/radii) per voxel."""
    gid, ng = voxel_groups(P, voxel)
    out: Dict[str, Optional[np.ndarray]] = {"positions": _group_mean(gid, ng, P).astype(np.float32)}
    out["colors"] = None if colors is None else _group_mean(gid, ng, colors).astype(np.float32)
    if normals is not None:
        nrm = _group_mean(gid, ng, normals)
        ln = np.linalg.norm(nrm, axis=1, keepdims=True)
        out["normals"] = (nrm / np.where(ln > 0, ln, 1.0)).astype(np.float32)
    else:
        out["normals"] = None
    out["radii"] = None if radii is None else _group_mean(gid, ng, radii)[:, 0].astype(np.float32)
    return out


# ----------------------------------------------------------------------------------------
# exact k-nearest neighbours on a grid hash, and outlier removal
# ----------------------------------------------------------------------------------------

_OFFS27 = np.array([(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)], np.int64)


def _dup_groups(P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact duplicate positions: (group id per point, size of each group)."""
    b = np.ascontiguousarray(P + 0.0).view(np.uint64).reshape(len(P), 3)     # -0.0 == 0.0
    with np.errstate(over="ignore"):
        h = (b[:, 0] * np.uint64(0x9E3779B97F4A7C15)) ^ (b[:, 1] * np.uint64(0xC2B2AE3D27D4EB4F)) \
            ^ (b[:, 2] * np.uint64(0x165667B19E3779F9))
    _, first, inv, cnt = np.unique(h, return_index=True, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    if not np.array_equal(b, b[first[inv]]):           # hash collision (astronomically rare)
        _, inv, cnt = np.unique(b, axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
    return inv, cnt


def _grid_pass(P, XYZ, lo, h, todo, k, budget, mode, mean_d, kth_d, pq, pn) -> np.ndarray:
    """One grid pass of knn_grid (cell size h) for the queries `todo`. A query is resolved
    when it has k neighbours within h: all of those lie in its 3x3x3 cells, so the answer
    is exact. mode 'last' (the cloud is in one view: take what exists) or 'final' (isolated:
    lower bounds) resolve everything. Writes mean_d/kth_d, appends the k nearest pairs and
    returns the unresolved queries."""
    X, Y, Z = XYZ
    kk = k + 1                                   # the point itself is its own nearest (0)
    empty = np.zeros(0, np.int64)
    N = len(P)
    cand = None
    if len(todo) < N // 4:   # few queries (a blob): grid only the points their 3x3x3 cells can hold
        qlo = P[todo].min(0) - 2.01 * h
        qhi = P[todo].max(0) + 2.01 * h
        inside = ((P >= qlo) & (P <= qhi)).all(1)
        if inside.sum() < 0.5 * N:
            cand = np.flatnonzero(inside)
    q = np.floor((P - lo) / h).astype(np.int64) + 1 if cand is None else \
        np.floor((P[cand] - lo) / h).astype(np.int64) + 1
    qq = np.floor((P[todo] - lo) / h).astype(np.int64) + 1
    dims = np.maximum(q.max(0), qq.max(0)) + 2
    key = (q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]
    order = np.argsort(key, kind="stable")
    if cand is not None:
        order = cand[order]                      # global point ids in cell order
        key = np.sort(key, kind="stable")
    else:
        key = key[order]
    ukey, ustart, ucount = np.unique(key, return_index=True, return_counts=True)
    nk = ((qq[:, None, 0] + _OFFS27[None, :, 0]) * dims[1] + (qq[:, None, 1] + _OFFS27[None, :, 1])) * dims[2] \
        + (qq[:, None, 2] + _OFFS27[None, :, 2])
    pos = np.minimum(np.searchsorted(ukey, nk), len(ukey) - 1)
    hit = ukey[pos] == nk
    cnt = np.where(hit, ucount[pos], 0)
    st = np.where(hit, ustart[pos], 0)
    per_q = cnt.sum(1)
    # process queries grouped by candidate count, so padded rows stay short
    qord = np.argsort(per_q, kind="stable")
    pc = per_q[qord]
    still = []
    i0 = 0
    nq = len(todo)
    while i0 < nq:
        # a chunk of rows with (rows x widest row) <= budget, at least one row (pc is sorted)
        i1 = min(nq, i0 + max(1, int(budget // max(1, int(pc[i0])))))
        while i1 > i0 + 1 and (i1 - i0) * int(pc[i1 - 1]) > budget:
            i1 = i0 + max(1, (i1 - i0) // 2)
        sel = qord[i0:i1]
        i0 = i1
        gi = todo[sel]
        Q = len(sel)
        cq = per_q[sel]
        width = int(cq.max())
        if width == 0:
            still.append(gi)
            continue
        fc = cnt[sel].reshape(-1)
        tot = int(fc.sum())
        base = st[sel].reshape(-1) - (np.cumsum(fc) - fc)
        pj = order[np.repeat(base, fc) + np.arange(tot)]
        ql = np.repeat(np.arange(Q), cq)
        qi = gi[ql]
        dx = X[pj] - X[qi]
        dy = Y[pj] - Y[qi]
        dz = Z[pj] - Z[qi]
        slot = np.arange(tot) - np.repeat(np.cumsum(cq) - cq, cq)
        D = np.full((Q, width), np.inf, np.float32)
        D[ql, slot] = np.sqrt(dx * dx + dy * dy + dz * dz)
        J = np.full((Q, width), -1, np.int64)
        J[ql, slot] = pj
        m = min(kk, width)
        if m < width:
            ip = np.argpartition(D, m - 1, axis=1)[:, :m]
            part = np.take_along_axis(D, ip, 1)
            jn = np.take_along_axis(J, ip, 1)
        else:
            part, jn = D, J
        enough = cq >= kk
        kd = np.where(enough, part.max(1), np.inf).astype(np.float32)
        md = np.where(enough, part.astype(np.float64).sum(1) / k, np.inf)
        done = enough & (kd <= h)
        if mode == "last":      # the whole cloud is in view: use whatever neighbours exist
            few = ~enough & (cq > 1)
            if few.any():
                fin = np.where(np.isfinite(part), part, 0.0).astype(np.float64)
                kd[few] = np.where(np.isfinite(part[few]), part[few], -1).max(1)
                md[few] = fin[few].sum(1) / np.maximum(cq[few] - 1, 1)
            done = enough | few
        elif mode == "final":   # isolated: exact within h, at least h for the rest (lower bounds)
            lb = np.minimum(part.astype(np.float64), h)
            if lb.shape[1] < kk:
                lb = np.concatenate([lb, np.full((Q, kk - lb.shape[1]), h)], 1)
            rest = ~done
            md[rest] = lb[rest].sum(1) / k
            kd[rest] = np.float32(h)
            done = np.ones(Q, bool)
        mean_d[gi[done]] = md[done]
        kth_d[gi[done]] = kd[done]
        # the (at most k) nearest neighbours of each resolved query, never itself
        rd = np.flatnonzero(done)
        if len(rd):
            qn = np.repeat(gi[rd], part.shape[1])
            jj = jn[rd].reshape(-1)
            dd = part[rd].reshape(-1)
            ok = (jj >= 0) & (jj != qn) & (dd <= np.repeat(kd[rd], part.shape[1]))
            pq.append(qn[ok])
            pn.append(jj[ok])
        if not done.all():
            still.append(gi[~done])
    return np.concatenate(still) if still else empty


_CROWDED = 64          # points in one cell (typical cells hold 1-3) that make a cell 'crowded'


def knn_grid(P: np.ndarray, k: int = 8, budget: int = 6_000_000, far_cap: float = 16.0,
             h0_mult: float = 1.2):
    """Exact k nearest neighbours (no scipy): a sorted cell list (grid hash) and the 27
    cells around each point. A point whose k-th neighbour is farther than the cell size
    (so possibly outside its 3x3x3 block) is redone on a coarser grid, so dense and sparse
    parts each get a fitting cell size; points in crowded cells (a dense blob inside a big
    sparse cloud) are first tried on finer grids. Exact duplicates beyond k+1 copies are
    left out of the search (they change nobody's distances; each has k copies at 0), so
    100k points stacked on one spot cost no 100k x 100k pairs. Points still unresolved once
    the cell is `far_cap` x the starting size are isolated: neighbours found within that size
    count exactly and the missing ones count as that size, so their values are lower bounds
    (all an outlier test needs); everything else is exact.

    Returns (mean_d, kth_d, pair_q, pair_n): mean and k-th neighbour distance per point,
    and up to k neighbour pairs (q, n) per point, all within its k-th distance."""
    P = np.ascontiguousarray(np.asarray(P, dtype=np.float64))
    N = len(P)
    mean_d = np.zeros(N)
    kth_d = np.zeros(N)
    empty = np.zeros(0, np.int64)
    if N < 2:
        return mean_d, kth_d, empty, empty
    k = int(max(1, min(k, N - 1)))
    kk = k + 1
    gid, gcnt = _dup_groups(P)
    if int(gcnt.max()) > kk:
        srt = np.argsort(gid, kind="stable")
        rank = np.empty(N, np.int64)
        rank[srt] = np.arange(N) - np.repeat(np.cumsum(gcnt) - gcnt, gcnt)
        sub = np.flatnonzero(rank < kk)
        md_s, kd_s, pq_s, pn_s = knn_grid(P[sub], k, budget, far_cap, h0_mult)
        mean_d[sub] = md_s
        kth_d[sub] = kd_s
        extra = np.flatnonzero(rank >= kk)                  # 0 and 0: k copies sit on them
        rep = np.empty(len(gcnt), np.int64)
        rep[gid[srt[np.cumsum(gcnt) - gcnt]]] = srt[np.cumsum(gcnt) - gcnt]
        return (mean_d, kth_d, np.concatenate([sub[pq_s], extra]),
                np.concatenate([sub[pn_s], rep[gid[extra]]]))
    XYZ = tuple(np.ascontiguousarray(P[:, j]) for j in range(3))
    lo = P.min(0)
    ext = float((P.max(0) - lo).max()) or 1.0
    rough_all = knn_mean_dist(P, k=k, window=k, shifts=1)    # per point, never below the truth
    rough = rough_all[rough_all > 0]
    h = h0_mult * float(np.median(rough)) if len(rough) else ext / max(2.0, N ** (1.0 / 3.0))
    h = min(max(h, ext * 1e-7), ext * 1.0001)
    h_stop = min(ext * 1.0001, h * far_cap)
    todo = np.arange(N)
    pq: List[np.ndarray] = []
    pn: List[np.ndarray] = []
    # crowded cells first, on a grid sized from their own spacing: a 0.1 mm blob of 50k
    # points in a 1 m cloud would otherwise compare every blob point with every other one
    hr = h
    for _refine in range(12):
        qc = np.floor((P[todo] - lo) / hr).astype(np.int64)
        dc = qc.max(0) + 1 if len(qc) else np.ones(3, np.int64)
        _, ci, cc = np.unique((qc[:, 0] * dc[1] + qc[:, 1]) * dc[2] + qc[:, 2], return_inverse=True,
                              return_counts=True)
        crowded = todo[cc[ci.reshape(-1)] > _CROWDED]
        if len(crowded) == 0:
            break
        rc = rough_all[crowded]
        rc = rc[rc > 0]
        hn = min(h0_mult * float(np.median(rc)) if len(rc) else hr / 4.0, hr / 2.0)
        if not hn > ext * 1e-9:
            break
        hr = hn
        left, hc = crowded, hn
        while len(left) and hc < h:              # grow like the main loop, up to its start size
            left = _grid_pass(P, XYZ, lo, hc, left, k, budget, "normal", mean_d, kth_d, pq, pn)
            hc *= 1.6
        solved = np.zeros(N, bool)
        solved[crowded] = True
        solved[left] = False
        todo = todo[~solved[todo]]
        if len(todo) == 0:
            break
    for _level in range(60):
        if len(todo) == 0:
            break
        last = h >= ext
        final = last or h >= h_stop
        todo = _grid_pass(P, XYZ, lo, h, todo, k, budget, "last" if last else ("final" if final else "normal"),
                          mean_d, kth_d, pq, pn)
        if len(todo) == 0 or final:
            break
        h = min(h * 1.6, h_stop)
    return (mean_d, kth_d, np.concatenate(pq) if pq else empty, np.concatenate(pn) if pn else empty)


_MIN_LOG_SPREAD = 0.2      # (0.12 removed 3.7% of a clean photo room: the far floor rows by the wall, seen at a
MAX_DENOISE = 3.0          # grazing angle, and object outlines; 0.2 leaves 0.3%, mostly flying pixels)


def outlier_mask(P: np.ndarray, strength: float = 1.0, k: int = 10) -> Tuple[np.ndarray, Dict[str, float]]:
    """Statistical outlier removal with exact grid-hash kNN. True = remove.

    d = mean distance to the k nearest neighbours. A point goes when
      * its d is far above the cloud's spread of d (robust z-score of log d > 2 + 2/strength),
        which catches scattered background noise, or
      * its d is more than (1 + 1/strength) x the typical (geometric mean) d of its own
        neighbours (local, so sparse-but-regular far areas of a depth scan stay), which
        catches flying pixels.
    """
    P = np.asarray(P, dtype=np.float64)
    N = len(P)
    if N < max(8, k + 2):
        return np.zeros(N, bool), {"k": k}
    s = float(strength)
    d, kd, pq, pn = knn_grid(P, k=k)
    pos = d > 0
    if not pos.any():
        return np.zeros(N, bool), {"k": k}
    ld = np.log(np.where(pos, d, d[pos].min()))
    med = float(np.median(ld))
    # robust spread of log d, floored: random clouds measure 0.14-0.2, but a regular grid
    # (mesh vertices, depth pixels) or a voxel-averaged / stratified cloud can measure ~0,
    # which made every border point look like an outlier; a photo's depth grid measures ~0.04,
    # and a floor of 0.12 there took the sparse far rows of a floor (seen at a grazing angle)
    mad = max(float(np.median(np.abs(ld - med))) * 1.4826, _MIN_LOG_SPREAD)
    z = (ld - med) / mad
    # local reference: geometric mean d of each point's neighbours (from the kNN pairs)
    cnt = np.bincount(pq, minlength=N)
    lsum = np.bincount(pq, weights=ld[pn], minlength=N)
    ref = np.where(cnt > 0, np.exp(lsum / np.maximum(cnt, 1)), d)
    ratio = d / np.maximum(ref, 1e-30)
    gmed = float(np.exp(med))
    out = (z > 2.0 + 2.0 / s) | ((ratio > 1.0 + 1.0 / s) & (d > 0.5 * gmed))
    return out, {"k": k, "median_spacing": gmed}


# ----------------------------------------------------------------------------------------
# splats (the tiny triangles of the Mixxer bridge are io.convert.points_to_tri_mesh)
# ----------------------------------------------------------------------------------------

def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """(N,3,3) rotation matrices -> (N,4) unit quaternions (w,x,y,z), w >= 0 (scene.matrix3_to_quat)."""
    return matrix3_to_quat(np.asarray(R, dtype=np.float64).reshape(-1, 3, 3))


def splat_merge(sp: Splats, gid: np.ndarray, ng: int) -> Splats:
    """Merge the splats of each group into one Gaussian with the same mean and covariance
    (moment matching); colour weighted by opacity x footprint, opacity = the group's max."""
    S = np.maximum(np.asarray(sp.scales, np.float64), 1e-9)
    op = np.clip(np.asarray(sp.opacities, np.float64), 0.0, 1.0)
    w = op * np.prod(S, axis=1) ** (2.0 / 3.0) + 1e-30
    mu = _group_mean(gid, ng, sp.positions, w)
    R = quat_to_matrix3(sp.rotations)
    R = R.reshape(-1, 3, 3)
    C = np.einsum("nij,nj,nkj->nik", R, S * S, R)
    dlt = np.asarray(sp.positions, np.float64) - mu[gid]
    C = C + dlt[:, :, None] * dlt[:, None, :]
    flat = C.reshape(-1, 9)[:, [0, 1, 2, 4, 5, 8]]
    Cm = _group_mean(gid, ng, flat, w)
    Cg = np.empty((ng, 3, 3))
    Cg[:, 0, 0], Cg[:, 0, 1], Cg[:, 0, 2] = Cm[:, 0], Cm[:, 1], Cm[:, 2]
    Cg[:, 1, 0], Cg[:, 1, 1], Cg[:, 1, 2] = Cm[:, 1], Cm[:, 3], Cm[:, 4]
    Cg[:, 2, 0], Cg[:, 2, 1], Cg[:, 2, 2] = Cm[:, 2], Cm[:, 4], Cm[:, 5]
    evals, evecs = np.linalg.eigh(Cg)
    flip = np.linalg.det(evecs) < 0
    evecs[flip, :, 2] *= -1.0
    scales = np.sqrt(np.maximum(evals, 1e-18))
    col = _group_mean(gid, ng, sp.colors, w)
    opac = np.zeros(ng)
    np.maximum.at(opac, gid, op)
    sh = None
    if sp.sh_rest is not None and len(sp.sh_rest) == len(gid):
        shr = np.asarray(sp.sh_rest, np.float64).reshape(len(gid), -1)
        sh = _group_mean(gid, ng, shr, w).reshape((ng,) + tuple(sp.sh_rest.shape[1:]))
    return Splats(positions=mu, scales=scales, rotations=mat_to_quat(evecs), colors=np.clip(col, 0, 1),
                  opacities=opac, sh_rest=sh)


def splat_subset(sp: Splats, idx: np.ndarray) -> Splats:
    return Splats(positions=sp.positions[idx], scales=sp.scales[idx], rotations=sp.rotations[idx],
                  colors=sp.colors[idx], opacities=sp.opacities[idx],
                  sh_rest=None if sp.sh_rest is None or len(sp.sh_rest) != sp.n_splats else sp.sh_rest[idx])


def _per_point(a: Optional[np.ndarray], n: int) -> Optional[np.ndarray]:
    """A per-point array, or None when it is missing or does not match the points."""
    return a if a is not None and len(a) == n else None


def points_subset(pt: Points, idx: np.ndarray) -> Points:
    n = pt.n_points
    col, nrm, rad = _per_point(pt.colors, n), _per_point(pt.normals, n), _per_point(pt.radii, n)
    return Points(positions=pt.positions[idx],
                  colors=None if col is None else col[idx],
                  normals=None if nrm is None else nrm[idx],
                  radii=None if rad is None else rad[idx], point_size=pt.point_size)


def _splat_points_colors(sp: Splats) -> np.ndarray:
    rgb = srgb_to_linear(np.clip(sp.colors, 0.0, 1.0))
    return np.concatenate([rgb, np.clip(sp.opacities, 0, 1)[:, None]], 1).astype(np.float32)


# ----------------------------------------------------------------------------------------
# scene helpers
# ----------------------------------------------------------------------------------------

def _count_of(o: Obj) -> int:
    if o.kind == "points":
        return o.data.n_points
    if o.kind == "splats":
        return o.data.n_splats
    if o.kind == "mesh":
        return o.data.n_faces
    return 0


def _unit(o: Obj) -> str:
    return {"points": "points", "splats": "splats", "mesh": "tris"}.get(o.kind, "items")


def _world_to_local(scene: Scene, o: Obj, Pw: np.ndarray) -> np.ndarray:
    M = scene.world_matrix(o)
    try:
        Mi = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        raise C3DError(f"'{o.name}' has a zero scale. Fix it first, e.g. scale {o.name} 1")
    return transform_points(Mi, Pw)


def drop_nonfinite(o: Obj) -> int:
    """Remove points/splats with NaN or infinite positions (in place). Returns how many."""
    if o.kind not in ("points", "splats") or o.data is None:
        return 0
    ok = np.isfinite(o.data.positions).all(1)
    bad = int((~ok).sum())
    if bad:
        keep = np.flatnonzero(ok)
        o.data = points_subset(o.data, keep) if o.kind == "points" else splat_subset(o.data, keep)
    return bad


def _bad_note(n: int) -> str:
    return f" (dropped {n:,} with invalid coordinates)" if n else ""


def _lines(lines: List[str], limit: int = 8) -> str:
    if len(lines) <= limit:
        return "\n".join(lines)
    return "\n".join(lines[:limit] + [f"... and {len(lines) - limit} more"])


def downsample_object(scene: Scene, o: Obj, count: Optional[int] = None, voxel: Optional[float] = None,
                      seed: int = 0) -> Dict[str, object]:
    """Downsample a points/splats object in place to `count` (stratified) or by a world-space
    voxel (average). Returns {'before', 'after', 'grow', 'invalid'}."""
    before = _count_of(o)
    bad = drop_nonfinite(o)
    n = _count_of(o)
    info: Dict[str, object] = {"before": before, "after": n, "grow": 1.0, "invalid": bad}
    if n == 0:
        return info
    if voxel is not None:
        Pw = scene.world_positions(o).astype(np.float64)
        gid, ng = voxel_groups(Pw, voxel)
        if ng >= n:
            return info
        if o.kind == "points":
            pt = o.data
            avg = voxel_average(Pw, voxel, _per_point(pt.colors, n), _per_point(pt.normals, n),
                                _per_point(pt.radii, n))
            o.data = Points(positions=_world_to_local(scene, o, avg["positions"]), colors=avg["colors"],
                            normals=avg["normals"], radii=avg["radii"], point_size=pt.point_size)
        else:
            o.data = splat_merge(o.data, gid, ng)
        info["after"] = ng
        return info
    count = int(max(1, min(int(count), n)))
    if count >= n:
        return info
    idx = stratified_indices(scene.world_positions(o), count, seed=seed)
    if o.kind == "points":
        o.data = points_subset(o.data, idx)
    else:
        grow = math.sqrt(n / float(count))
        sp = splat_subset(o.data, idx)
        sp.scales = (sp.scales * grow).astype(np.float32)
        o.data = sp
        info["grow"] = grow
    info["after"] = len(idx)
    return info


# ----------------------------------------------------------------------------------------
# commands
# ----------------------------------------------------------------------------------------

_PS = ("points", "splats")


@command("downsample", group="points", summary="fewer points: voxel size like 0.05m, or a count",
         args=[Arg("obj", "obj", "points/splats object or 'all'", kinds=_PS),
               Arg("amount", "text", "voxel size (0.05m, 2cm) or points to keep (20000, 50k, 25%)")],
         example="downsample scan 0.02m")
def downsample_cmd(scene: Scene, obj, amount):
    objs = scene.select(obj, _PS)
    amount = amount_text(scene, amount, "amount", f"downsample {objs[0].name} 0.02m (voxel) or 20000 (count)", _PS)
    val, unit = read_amount(amount, "amount")
    if not math.isfinite(val) or val <= 0:
        raise C3DError(f"amount must be above 0 (got '{amount}'). Use a voxel like 0.05m or a count like 20000")
    if unit == "m" or (unit == "" and val <= 1.0):     # refuse a too-big voxel before changing anything
        for o in objs:
            n, side = _count_of(o), _longest_side(scene, o)
            if unit == "" and n and _voxel_too_coarse(scene, o, val):
                continue                                  # read as a share below
            if n >= 64 and side > 0 and val > side / 2.0:
                raise C3DError(f"downsample {o.name}: a {_metres(val)} voxel is over half the object "
                               f"({_metres(side)} across) and would leave a few points of {n:,}. Use a smaller "
                               f"voxel like {_fmt(side / 100.0, 4)}m, or a count like {max(1, n // 4)}")
            if o.kind == "points" and n and not abs(float(np.linalg.det(scene.world_matrix(o)[:3, :3]))) > 1e-300:
                raise C3DError(f"'{o.name}' has a zero scale. Fix it first, e.g. scale {o.name} 1")
    lines, data = [], {}
    for o in objs:
        n = _count_of(o)
        word = _unit(o)
        note = ""
        voxel_mode = unit == "m" or (unit == "" and val <= 1.0)
        if unit == "%" or (unit == "" and val <= 1.0 and n and _voxel_too_coarse(scene, o, val)):
            if unit == "":
                note = f" (read {_fmt(val)} as a share; for a voxel type {_fmt(val)}m)"
            info = downsample_object(scene, o, count=max(1, int(round(min(val, 1.0) * n))))
            how, voxel_mode = "", False
        elif voxel_mode:
            if unit == "":
                note = f" (read {_fmt(val)} as metres; for a share type {_fmt(val * 100.0, 2)}%)"
            info = downsample_object(scene, o, voxel=val)
            how = f", voxel {_metres(val)}"
        else:
            info = downsample_object(scene, o, count=int(round(val)))
            how = ""
        b, a = int(info["before"]), int(info["after"])
        bad = _bad_note(int(info.get("invalid", 0)))
        if a == b:
            if voxel_mode:
                lines.append(f"downsample {o.name}: {b:,} {word}, already sparser than a {_metres(val)} voxel"
                             f" (no change)")
            else:
                lim = a if unit == "%" else val
                lines.append(f"downsample {o.name}: {b:,} {word}, already at or under {_big(lim)} (no change)")
        else:
            grow = float(info.get("grow", 1.0))
            extra = f"; splats x{grow:.2f} larger to keep coverage" if grow > 1.001 else ""
            lines.append(f"downsample {o.name}: {b:,} -> {_n(a, word)} ({_pct(a, b)}){how}{note}{extra}{bad}")
        data[o.name] = {"before": b, "after": a}
    return Result(_lines(lines), data={"objects": data},
                  changed=any(v["before"] != v["after"] for v in data.values()))


def _longest_side(scene: Scene, o: Obj) -> float:
    Pw = scene.world_positions(o)
    if Pw is None or len(Pw) == 0:
        return 0.0
    Pw = Pw[np.isfinite(Pw).all(1)]
    if len(Pw) == 0:
        return 0.0
    return float((Pw.max(0) - Pw.min(0)).max())


def _voxel_too_coarse(scene: Scene, o: Obj, voxel: float) -> bool:
    """A bare number <= 1 is a voxel size, unless it is over a quarter of the object's
    longest side (then the user surely meant a share, like 0.5 = keep half)."""
    longest = _longest_side(scene, o)
    if not longest > 0:
        return False
    return voxel > longest / 4.0         # fewer than 4 cells along the object: not a voxel size


@command("denoise", group="points", summary="remove stray points (outliers); strength 0.5-3",
         args=[Arg("obj", "obj", "points/splats object or 'all'", kinds=_PS),
               Arg("strength", "float", "higher removes more: 0.5 gentle, 1 normal, 3 the most", default=1.0)],
         example="denoise scan 1.5")
def denoise_cmd(scene: Scene, obj, strength=1.0):
    objs = scene.select(obj, _PS)
    s = float(strength) if strength is not None and math.isfinite(float(strength)) else 1.0
    note = ""
    if s > MAX_DENOISE:     # measured: past 3 it eats good points (5% at 4, 25% at 10) for little gain
        note = f" (strength capped at {MAX_DENOISE:g}: more removes good points)"
    s = min(max(s, 0.1), MAX_DENOISE)
    lines, data = [], {}
    for o in objs:
        n = _count_of(o)
        word = _unit(o)
        bad = drop_nonfinite(o)
        m = _count_of(o)
        if m < 12:
            lines.append(f"denoise {o.name}: only {_n(m, word)}, too few to judge" +
                         (f"; dropped {bad} with invalid coordinates" if bad else " (no change)"))
            data[o.name] = {"before": n, "after": m}
            continue
        out, _st = outlier_mask(o.data.positions, strength=s)
        r = int(out.sum())
        if r:
            keep = np.flatnonzero(~out)
            o.data = points_subset(o.data, keep) if o.kind == "points" else splat_subset(o.data, keep)
        gone = r + bad
        if gone:
            lines.append(f"denoise {o.name}: removed {_n(gone, 'stray ' + word)} ({_pct(gone, n)}); {n - gone:,} left"
                         + (f" ({bad:,} had invalid coordinates)" if bad else ""))
        elif s < MAX_DENOISE:
            lines.append(f"denoise {o.name}: no stray {word} at strength {_fmt(s, 2)}; "
                         f"for more try: denoise {o.name} {_fmt(min(MAX_DENOISE, s * 2), 2)}")
        else:
            lines.append(f"denoise {o.name}: no stray {word}, even at the top strength {MAX_DENOISE:g} (no change)")
        data[o.name] = {"before": n, "after": n - gone, "removed": gone}
    return Result(_lines(lines) + note, data={"objects": data, "strength": s},
                  changed=any(v["before"] != v["after"] for v in data.values()))


_CROP_HINT = "Use numbers in metres, e.g. crop scan above 0.5, crop scan far 10%, crop scan box -1,-1,0 1,1,2"


def _floats(text: str) -> List[float]:
    """Numbers of a crop region. Accepts 'z=0.5', 'z 0.5', 'r=0.3', '(0,0,1)', '50cm', '50 cm', '0,5' (a
    decimal comma: commas split numbers only in groups like 0,0,1); a capital M is metres here
    (coordinates), not millions."""
    from .transform import LENGTH, num_tokens
    words = [re.sub(r"^(?:[xyzr]|radius|height|center|centre)\s*[=:]", "", t, flags=re.I)
             for t in re.sub(r"[;()\[\]]", " ", str(text)).split()]
    out = []
    for t in num_tokens(" ".join(words), glue=LENGTH + ("%",)):
        if not t or t.lower() in ("x", "y", "z", "r", "radius", "height", "center", "centre", "at", "and", "to",
                                  "m", "metres", "meters"):
            continue
        if t.endswith("M"):
            t = t[:-1] + "m"
        out.append(read_amount(t, "values", _CROP_HINT)[0])
    return out


def _span(P: np.ndarray) -> str:
    lo, hi = P.min(0), P.max(0)
    return (f"x {_fmt(lo[0], 2)}..{_fmt(hi[0], 2)}, y {_fmt(lo[1], 2)}..{_fmt(hi[1], 2)}, "
            f"z {_fmt(lo[2], 2)}..{_fmt(hi[2], 2)}")


@command("crop", group="points", summary="cut away: above 0, below 0, far 10%, box, sphere",
         args=[Arg("obj", "obj", "points, splats or mesh object, or 'all'", kinds=("points", "splats", "mesh")),
               Arg("region", "choice", "what to cut away (box and sphere keep the inside)",
                   choices=["above", "below", "far", "box", "sphere"],
                   synonyms={"top": "above", "over": "above", "bottom": "below", "under": "below"}),
               Arg("values", "text", "above/below: z or 90%; far: metres or 10%; box: x0,y0,z0 x1,y1,z1; "
                                     "sphere: x,y,z r (or just r); far alone = 5%", default="auto"),
               Arg("invert", "bool", "keep the part that would be cut instead", default=False, flag=True)],
         example="crop scan below 0")
def crop_cmd(scene: Scene, obj, region, values="auto", invert=False):
    objs = scene.select(obj, ("points", "splats", "mesh"))
    vals_raw = "" if values is None or str(values).strip().lower() in ("auto", "") else str(values).strip()
    pct = "%" in vals_raw
    nums = _floats(vals_raw) if vals_raw else []
    # plan every object first, so an error on one ('would remove all') changes none of them
    plans = []
    for o in objs:
        n = _count_of(o)
        word = _unit(o)
        cv.check_mesh_faces(o)              # (a mesh with broken face numbers: 'Run: clean <name>')
        if o.kind == "mesh" or n == 0:
            good = np.arange(n)
        else:
            good = np.flatnonzero(np.isfinite(o.data.positions).all(1))
        bad = n - len(good) if o.kind != "mesh" else 0
        if len(good) == 0:
            plans.append((o, n, word, bad, None, None, ""))
            continue
        Pw = scene.world_positions(o).astype(np.float64)
        if o.kind == "mesh":
            f = o.data.faces
            test = Pw[f].mean(1) if len(f) else np.zeros((0, 3))
        else:
            Pw = Pw[good]
            test = Pw
        fin = np.isfinite(Pw).all(1)
        if not fin.any():
            plans.append((o, n, word, bad, None, None, ""))
            continue
        cut, desc, inv_desc = _crop_mask(region, nums, pct, test, Pw[fin] if not fin.all() else Pw)
        if invert:
            cut, desc = ~cut, inv_desc
        r = int(cut.sum())
        if r == len(cut) and r > 0:
            raise C3DError(f"crop {o.name}: that would remove all {len(cut):,} {word}. "
                           f"The object spans {_span(Pw[fin])}. Check the numbers")
        plans.append((o, n, word, bad, good, cut, desc))
    lines, data = [], {}
    for o, n, word, bad, good, cut, desc in plans:
        if cut is None:
            if bad:
                drop_nonfinite(o)
            lines.append(f"crop {o.name}: empty (no change)" if not bad else
                         f"crop {o.name}: dropped {bad:,} {word} with invalid coordinates; none left")
            data[o.name] = {"before": n, "after": _count_of(o)}
            continue
        r = int(cut.sum())
        if r or bad:
            keep = good[~cut]
            if o.kind == "points":
                o.data = points_subset(o.data, keep)
            elif o.kind == "splats":
                o.data = splat_subset(o.data, keep)
            else:
                o.data = _mesh_keep_faces(o.data, keep)
        left = _count_of(o)
        if r:
            lines.append(f"crop {o.name}: removed {_n(r, word)} {desc} ({_pct(r, n)}); {left:,} left" + _bad_note(bad))
        else:
            lines.append(f"crop {o.name}: nothing {desc} (no change)" + _bad_note(bad))
        data[o.name] = {"before": n, "after": left}
    return Result(_lines(lines), data={"objects": data},
                  changed=any(v["before"] != v["after"] for v in data.values()))


def _crop_mask(region: str, nums: List[float], pct: bool, test: np.ndarray, Pw: np.ndarray):
    """-> (cut mask over `test`, what was cut, what --invert cuts instead)."""
    lo, hi = Pw.min(0), Pw.max(0)
    center = np.median(Pw, axis=0)
    c3 = lambda v: f"{_fmt(v[0])},{_fmt(v[1])},{_fmt(v[2])}"  # noqa: E731
    if region in ("above", "below"):
        if not nums:
            raise C3DError(f"crop {region} needs a height, e.g. crop scan {region} 0 (or {region} 90%)")
        z = lo[2] + nums[0] * (hi[2] - lo[2]) if pct else nums[0]
        if region == "above":
            return test[:, 2] > z, f"above z={_fmt(z)}", f"at or below z={_fmt(z)}"
        return test[:, 2] < z, f"below z={_fmt(z)}", f"at or above z={_fmt(z)}"
    if region == "far":
        dist = np.linalg.norm(test - center, axis=1)
        if not nums:
            nums, pct = [0.05], True
        if pct:
            share = min(max(nums[0], 0.0), 0.99)
            fd = dist[np.isfinite(dist)]          # a mesh may have broken (NaN) faces
            if share <= 0 or len(fd) == 0:
                return np.zeros(len(test), bool), "far away", "near"
            thr = float(np.quantile(fd, 1.0 - share))
        else:
            thr = abs(nums[0])
        return (dist > thr, f"farther than {_metres(thr)} from the centre {c3(center)}",
                f"within {_metres(thr)} of the centre {c3(center)}")
    if region == "box":
        if len(nums) >= 6:
            a, b = np.array(nums[:3]), np.array(nums[3:6])
            bmin, bmax = np.minimum(a, b), np.maximum(a, b)
        elif len(nums) == 3:
            half = np.abs(np.array(nums)) / 2.0
            bmin, bmax = center - half, center + half
        elif len(nums) == 1:
            half = abs(nums[0]) / 2.0
            bmin, bmax = center - half, center + half
        else:
            raise C3DError("crop box needs two corners: crop scan box -1,-1,0 1,1,2 (or a size: box 2)")
        inside = ((test >= bmin) & (test <= bmax)).all(1)
        box = f"the box {c3(bmin)} to {c3(bmax)}"
        return ~inside, f"outside {box}", f"inside {box}"
    if region == "sphere":
        if len(nums) >= 4:
            c, r = np.array(nums[:3]), abs(nums[3])
        elif len(nums) == 1:
            c, r = center, abs(nums[0])
        else:
            raise C3DError("crop sphere needs a radius: crop scan sphere 2 (or sphere 0,0,1 2)")
        inside = np.linalg.norm(test - c, axis=1) <= r
        sph = f"a {_metres(r)} sphere at {c3(c)}"
        return ~inside, f"outside {sph}", f"inside {sph}"
    raise C3DError(f"crop: unknown region '{region}'. Use above, below, far, box or sphere")


def _mesh_keep_faces(m: Mesh, keep: np.ndarray) -> Mesh:
    """The faces keep (mask or indices) and the vertices they use, every vertex array by index (a rigged mesh's
    bone rows too, so crop and decimate's loose path keep each vertex on its own bones: rig.py)."""
    f = m.faces[keep]
    used, inv = np.unique(f.reshape(-1), return_inverse=True)
    sk = skin_attrs(m)
    return Mesh(positions=m.positions[used], faces=inv.reshape(-1, 3),
                normals=None if m.normals is None or len(m.normals) != m.n_verts else m.normals[used],
                colors=None if m.colors is None or len(m.colors) != m.n_verts else m.colors[used],
                uvs=None if m.uvs is None or len(m.uvs) != m.n_verts else m.uvs[used],
                face_materials=None if m.face_materials is None else m.face_materials[keep], smooth=m.smooth,
                joints=sk["joints"][used] if sk else None, weights=sk["weights"][used] if sk else None)


# ---------------------------------------------------------------------------- sample

def _texture_u8(scene: Scene, name: Optional[str]) -> Optional[np.ndarray]:
    """The image as (H,W,4) uint8 sRGB (kept as bytes: an 8k photo texture as float would
    take 1 GB per copy; only the sampled texels are converted)."""
    if not name or name not in scene.images:
        return None
    try:
        from PIL import Image
        blob = scene.images[name][0]
        im = Image.open(io.BytesIO(blob)).convert("RGBA")
        return np.asarray(im, dtype=np.uint8)
    except Exception:
        return None


_SRGB_LUT = srgb_to_linear(np.arange(256, dtype=np.float32) / 255.0)
_A_LUT = (np.arange(256, dtype=np.float32) / 255.0)


def _texels_linear(t: np.ndarray) -> np.ndarray:
    """(M,4) uint8 sRGB texels -> (M,4) float64 linear RGB + alpha."""
    return np.concatenate([_SRGB_LUT[t[:, :3]], _A_LUT[t[:, 3:4]]], axis=1).astype(np.float64)


def _sample_texture(tex: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear lookup (in linear colour), repeat wrap; uv origin bottom-left (Blender/OBJ
    convention). `tex` is (H,W,4) uint8 sRGB."""
    H, W = tex.shape[:2]
    u = np.nan_to_num(uv[:, 0].astype(np.float64))
    v = np.nan_to_num(uv[:, 1].astype(np.float64))
    fu = u - np.floor(u)
    fv = v - np.floor(v)
    fu[(u > 0) & (fu == 0)] = 1.0
    fv[(v > 0) & (fv == 0)] = 1.0
    x = fu * W - 0.5
    y = (1.0 - fv) * H - 0.5
    x0 = np.floor(x)
    y0 = np.floor(y)
    ax = (x - x0)[:, None]
    ay = (y - y0)[:, None]
    x0 = x0.astype(np.int64) % W
    y0 = y0.astype(np.int64) % H
    x1 = (x0 + 1) % W
    y1 = (y0 + 1) % H
    return (_texels_linear(tex[y0, x0]) * (1 - ax) * (1 - ay) + _texels_linear(tex[y0, x1]) * ax * (1 - ay)
            + _texels_linear(tex[y1, x0]) * (1 - ax) * ay + _texels_linear(tex[y1, x1]) * ax * ay)


def sample_mesh(scene: Scene, o: Obj, count: int, seed: int = 0):
    """Area-weighted random points on a mesh (world space) with colours and normals.
    Returns (positions, colors, normals, colour source, surface area in m2)."""
    cv.check_mesh_faces(o)                  # broken face numbers: 'Run: clean <name>', not an IndexError
    m: Mesh = o.data
    M = scene.world_matrix(o)
    Pw = transform_points(M, m.positions).astype(np.float64)
    f = m.faces
    a, b, c = Pw[f[:, 0]], Pw[f[:, 1]], Pw[f[:, 2]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    area = np.where(np.isfinite(area), area, 0.0)
    total = float(area.sum())
    if not total > 0:
        raise C3DError(f"'{o.name}' has no surface area to sample (all faces are flat or empty)")
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(area)
    fi = np.minimum(np.searchsorted(cdf, rng.random(count) * cdf[-1], side="right"), len(f) - 1)
    r1 = np.sqrt(rng.random(count))
    r2 = rng.random(count)
    w0, w1, w2 = 1 - r1, r1 * (1 - r2), r1 * r2
    W3 = np.stack([w0, w1, w2], 1)
    pos = a[fi] * w0[:, None] + b[fi] * w1[:, None] + c[fi] * w2[:, None]
    # normals: flat faces or interpolated vertex normals
    if m.smooth:
        vn = m.vertex_normals()
        nl = (vn[f[fi]] * W3[:, :, None]).sum(1)
        nrm = transform_normals(M, nl)
    else:
        nrm = cr[fi] / np.maximum(np.linalg.norm(cr[fi], axis=1, keepdims=True), 1e-20)
        nrm = nrm.astype(np.float32)
    # colours: material base colour x texture (uvs) x vertex colours
    col = np.ones((count, 4), np.float64)
    sources = []
    mats = [scene.materials.get(nm) for nm in o.materials]
    fm = m.face_materials
    slot = fm[fi] if fm is not None and len(fm) == len(f) else np.zeros(count, np.int64)
    use_vc = np.ones(count, bool)
    if any(mt is not None for mt in mats):
        base = np.array([list(mt.color) if mt is not None else [0.8, 0.8, 0.8, 1.0] for mt in mats] or
                        [[0.8, 0.8, 0.8, 1.0]], np.float64)
        slot = np.clip(slot, 0, len(base) - 1)
        col *= base[slot]
        sources.append("material")
        vc_flags = np.array([(mt.use_vertex_colors if mt is not None else True) for mt in mats] or [True])
        use_vc = vc_flags[slot]
        if m.uvs is not None and len(m.uvs) == m.n_verts:
            uvp = (m.uvs[f[fi]].astype(np.float64) * W3[:, :, None]).sum(1)
            for si, mt in enumerate(mats):
                if mt is None or not mt.texture:
                    continue
                tex = _texture_u8(scene, mt.texture)
                if tex is None:
                    continue
                sel = slot == si
                if sel.any():
                    col[sel] *= _sample_texture(tex, uvp[sel])
                    if "texture" not in sources:
                        sources.append("texture")
    if m.colors is not None and len(m.colors) == m.n_verts:
        vc = (m.colors[f[fi]].astype(np.float64) * W3[:, :, None]).sum(1)
        if vc.shape[1] == 3:
            vc = np.concatenate([vc, np.ones((count, 1))], 1)
        col[use_vc] *= vc[use_vc]
        sources.insert(0, "vertex colours")
    if not sources:
        col[:, :3] = 0.8
        sources.append("grey")
    return pos.astype(np.float32), np.clip(col, 0, None).astype(np.float32), nrm.astype(np.float32), "+".join(sources), total


@command("sample", group="points", summary="scatter points on a mesh surface (with colours)",
         args=[Arg("obj", "obj", "mesh object (or 'all')", kinds=("mesh",)),
               Arg("count", "text", "how many points, e.g. 20000 or 20k"),
               Arg("name", "str", "name for the new points object", default=None, flag=True)],
         example="sample rock 20000")
def sample_cmd(scene: Scene, obj, count, name=None):
    objs = scene.select(obj, ("mesh",))
    count = amount_text(scene, count, "count", f"sample {objs[0].name} 20000", ("mesh",),
                        "Use a number of points like 20000 or 20k")
    val, unit = read_amount(count, "count")
    if unit in ("m", "%") or not math.isfinite(val):
        raise C3DError(f"count: '{count}' should be a number of points, e.g. sample {objs[0].name} 20000")
    cnt = int(round(val))
    if cnt <= 0:
        raise C3DError(f"count must be at least 1 (got {count}). Example: sample {objs[0].name} 20000")
    clamped = cnt > _MAX_SAMPLE
    cnt = min(cnt, _MAX_SAMPLE)
    lines, data = [], {}
    for i, o in enumerate(objs):
        if o.data.n_faces == 0:
            lines.append(f"sample {o.name}: no faces to sample (skipped)")
            continue
        try:
            pos, col, nrm, src, area = sample_mesh(scene, o, cnt, seed=i)
        except C3DError as e:
            if len(objs) == 1:
                raise
            lines.append(f"sample {o.name}: skipped ({e})")
            continue
        base = name if (name and len(objs) == 1) else (f"{name}_{o.name}" if name else f"{o.name}_pts")
        spacing = math.sqrt(area / cnt)
        new = scene.add(Obj(name=safe_name(base), kind="points",
                            data=Points(positions=pos, colors=col, normals=nrm,
                                        point_size=float(max(spacing * 0.5, 1e-5)))))
        lines.append(f"sample {o.name}: {cnt:,} points on {_fmt(area, 3)} m2 as {new.name} ({src})"
                     + (f"; capped at {_MAX_SAMPLE:,}" if clamped else ""))
        data[o.name] = {"points": cnt, "object": new.name, "colors": src}
    if not data:
        raise C3DError("no mesh with faces to sample. Add or import a mesh first")
    return Result(_lines(lines), data={"objects": data})


# ---------------------------------------------------------------------------- pointsize

def mean_scale(scene: Scene, o: Obj) -> float:
    """The object's mean absolute world scale |det|^(1/3): world size = object size x this (as the
    point renderer, io bake_points and transform apply/join read radii). 1 for a flat or broken
    transform (the renderer does the same)."""
    det = float(np.linalg.det(scene.world_matrix(o)[:3, :3]))
    k = abs(det) ** (1.0 / 3.0) if math.isfinite(det) and abs(det) > 1e-300 else 1.0
    return k if math.isfinite(k) and k > 0 else 1.0


@command("pointsize", group="points", summary="set point radius in metres (0.005, 2cm, 3mm)",
         args=[Arg("obj", "obj", "points/splats object or 'all'", kinds=_PS),
               Arg("size", "text", "world radius: 0.005, 5mm or 0.5cm")],
         example="pointsize scan 3mm")
def pointsize_cmd(scene: Scene, obj, size):
    """The size typed is the WORLD radius in metres. Radii live in object space (scene.py), so a
    scaled object stores size / its mean scale; messages give world sizes."""
    objs = scene.select(obj, _PS)
    size = amount_text(scene, size, "size", f"pointsize {objs[0].name} 5mm", _PS,
                       "Use a radius like 0.005, 5mm or 0.5cm")
    v, unit = read_amount(size, "size", "Use a radius like 0.005, 5mm or 0.5cm")
    if unit not in ("", "m"):
        raise C3DError(f"size: '{size}' should be a length like 0.005, 5mm or 0.5cm")
    clamped = ""
    if math.isfinite(v) and v < 0:
        v, clamped = -v, f" (used {_metres(-v)}: a radius can not be negative)"
    if not math.isfinite(v) or v == 0:
        raise C3DError(f"size must be above 0 (got '{size}'). Example: pointsize {objs[0].name} 5mm")
    if v > 10.0:
        v, clamped = 10.0, " (clamped to 10 m)"
    lines, data = [], {}
    for o in objs:
        k = mean_scale(scene, o)
        scaled = f" (object scaled x{_fmt(k, 3)}: stores {_metres(v / k)})" if abs(k - 1.0) > 1e-6 else ""
        if o.kind == "points":
            pt: Points = o.data
            has_r = pt.radii is not None and len(pt.radii) == pt.n_points and pt.n_points > 0
            old = float(np.median(np.abs(pt.radii))) if has_r else float(pt.point_size)
            if not math.isfinite(old):
                old = 0.0
            if has_r and old > 0:
                pt.radii = np.nan_to_num(np.abs(pt.radii) * (v / k / old)).astype(np.float32)
            elif pt.radii is not None:
                pt.radii = None                  # zero/broken per-point radii: use the one size for all
            pt.point_size = float(v / k)
            lines.append(f"pointsize {o.name}: radius {_metres(old * k)} -> {_metres(v)}{scaled}{clamped}")
        else:
            sp: Splats = o.data
            if sp.n_splats == 0:
                lines.append(f"pointsize {o.name}: no splats (no change)")
                continue
            old = float(np.median(sp.scales.max(axis=1))) * k          # world size now
            f = v / old if old > 0 else 1.0
            sp.scales = (sp.scales * f).astype(np.float32)
            lines.append(f"pointsize {o.name}: splat size {_metres(old)} -> {_metres(v)} (x{f:.2f}){scaled}{clamped}")
        data[o.name] = {"size": v, "object_size": v / k, "scale": k}
    return Result(_lines(lines), data={"objects": data})


# ---------------------------------------------------------------------------- points-to-mesh

@command("points-to-mesh", group="points", summary="points -> tiny triangles (Mixxer needs faces)",
         args=[Arg("obj", "obj", "points/splats object or 'all'", kinds=_PS),
               Arg("max", "str", "most points kept (21845 = 65,535 verts for Mixxer)", default=str(MIXXER_MAX_POINTS),
                   flag=True),
               Arg("facing", "choice", "triangles face front (-Y), up (+Z) or the active camera",
                   default="front", choices=["front", "up", "camera"], flag=True),
               Arg("name", "str", "name for the new mesh", default=None, flag=True)],
         example="points-to-mesh scan", aliases=["points2mesh"])
def points_to_mesh_cmd(scene: Scene, obj, facing="front", name=None, **kw):
    objs = scene.select(obj, _PS)
    cap_in = kw.get("max", MIXXER_MAX_POINTS)
    val, unit = read_amount(cap_in if cap_in is not None else MIXXER_MAX_POINTS, "max")
    if unit in ("m", "%") or not math.isfinite(val):
        raise C3DError(f"max: '{cap_in}' should be a number of points, e.g. --max 21845")
    cap = int(round(val))
    note = ""
    if cap < 1:
        cap, note = 1, " (max raised to 1)"
    if cap > 2_000_000:
        cap, note = 2_000_000, " (max capped at 2,000,000)"
    cam = None
    if facing == "camera":
        cam = scene.objects.get(scene.active_camera) if scene.active_camera else None
        if cam is None:
            facing, note = "front", note + " (no camera: faced front)"
    lines, data = [], {}
    for o in objs:
        n = _count_of(o)
        if n == 0:
            lines.append(f"points-to-mesh {o.name}: empty (skipped)")
            continue
        # the cloud exactly as 'export --target mixxer' sees it: baked to world space (splat centres as
        # points, colours linear), opaque grey where it has no colours
        d = cv.bake_object(scene, o)
        pc = d if o.kind == "points" else cv.splats_to_points(d)
        col = _per_point(pc.colors, n)
        col = np.tile(np.asarray(cv.DEFAULT_RGBA, np.float32), (n, 1)) if col is None else col.copy()
        col[:, 3] = 1.0                          # Mixxer reads colours as opaque; so does the export
        if facing == "up":
            fdir, toward, fword = (0.0, 0.0, 1.0), None, "up (+Z)"
        elif facing == "camera" and cam is not None:
            fdir, toward, fword = cv.FRONT, scene.world_positions64(cam)[0], f"camera {cam.name}"
        else:
            fdir, toward, fword = cv.FRONT, None, "front (-Y)"
        mesh, info = cv.points_to_tri_mesh(pc.positions, col, max_points=cap, facing=fdir, toward=toward,
                                           point_size=pc.point_size)
        if info["points_in"] == 0:
            lines.append(f"points-to-mesh {o.name}: no valid coordinates (skipped)")
            continue
        edge = float(info["edge"])
        base = name if (name and len(objs) == 1) else (f"{name}_{o.name}" if name else f"{o.name}_mesh")
        new = scene.add(Obj(name=safe_name(base), kind="mesh", data=mesh, materials=list(o.materials)))
        o.visible = False
        nv, nt, kept = mesh.n_verts, mesh.n_faces, int(info["points"])
        word = "points" if o.kind == "points" else "splats"
        down = f"kept {kept:,} of {n:,} {word} (evenly spread); " if kept < n else ""
        warn = "" if nv <= 65535 else "\n  over 65,535 verts: fine for Blender, too big for Mixxer (use --max 21845)"
        lines.append(f"points-to-mesh {o.name}: {_n(nt, 'triangles')} ({nv:,} verts) as {new.name}, "
                     f"facing {fword}{note}\n  {down}triangle edge {_metres(edge)}; {o.name} hidden{warn}")
        data[o.name] = {"object": new.name, "triangles": int(nt), "verts": int(nv), "edge": edge}
    if not data:
        raise C3DError("nothing to convert: the points objects are empty")
    return Result(_lines(lines), data={"objects": data})


# ---------------------------------------------------------------------------- splats

def _not_below_zero(v: float, flag: str, line: str, bigger: str, smaller: str) -> None:
    """--scale -30% / --opacity -0.2 mean smaller / fainter, never a negative multiplier: say what to type."""
    if v > 0 or (flag == "opacity" and v == 0):
        return
    a = abs(v)
    if a == 0:
        raise C3DError(f"splat-tune: --{flag} 0 would leave nothing to see. A multiplier is above 0: "
                       f"{line} --{flag} 0.5 ({smaller}), 1.5 ({bigger})")
    tips = []
    if a < 1:
        tips.append(f"{_fmt(a * 100, 2)}% {smaller}: {line} --{flag} {_fmt(1 - a, 3)}")
    tips.append(f"x{_fmt(a, 3)}: {line} --{flag} {_fmt(a, 3)}")
    raise C3DError(f"splat-tune: --{flag} {_fmt(v, 3)} is below zero; it multiplies, so give a number above 0. "
                   + "; ".join(tips))


def _share_word(tok) -> bool:
    """A size typed alone after the object: '70%', '1.5x', 'x2' ('splat-tune photo_splats 70%' -> --scale 0.7)."""
    t = str(tok).strip().lower()
    if not (t.endswith(("%", "x")) or t.startswith("x")):
        return False
    try:
        return number(t, "float") > 0
    except (ValueError, OverflowError):
        return False


@command("splat-tune", group="points", summary="scale/fade splats and drop faint ones",
         args=[Arg("obj", "obj", "splats (or points) object or 'all'", kinds=("splats", "points")),
               Arg("scale", "float", "size multiplier (1.2 = 20% bigger)", default=1.0, flag=True,
                   accepts=_share_word),
               Arg("opacity", "float", "opacity multiplier (0.8 = fainter)", default=1.0, flag=True),
               Arg("prune", "float", "drop splats fainter than this (0-1, after --opacity)", default=0.05, flag=True)],
         example="splat-tune scan --scale 1.2 --prune 0.1")
def splat_tune_cmd(scene: Scene, obj, scale=1.0, opacity=1.0, prune=0.05):
    objs = scene.select(obj, ("splats", "points"))
    line = f"splat-tune {objs[0].name if len(objs) == 1 else (str(obj).strip() if isinstance(obj, Group) else 'all')}"
    notes: List[str] = []
    sc = float(scale) if scale is not None and math.isfinite(float(scale)) else 1.0
    _not_below_zero(sc, "scale", line, "bigger", "smaller")
    if sc > 100:
        sc = 100.0
        notes.append("scale capped at 100")
    elif sc < 0.01:
        sc = 0.01
        notes.append("scale raised to 0.01")
    op = float(opacity) if opacity is not None and math.isfinite(float(opacity)) else 1.0
    _not_below_zero(op, "opacity", line, "stronger", "fainter")
    pr = float(prune) if prune is not None and math.isfinite(float(prune)) else 0.0
    if 1.0 < pr <= 100.0:
        pr = pr / 100.0
        notes.append(f"prune read as {_fmt(pr)}")
    pr = min(max(pr, 0.0), 0.99)
    lines, data = [], {}
    for o in objs:
        n = _count_of(o)
        word = _unit(o)
        if o.kind == "splats":
            sp: Splats = o.data
            sp.scales = (sp.scales * sc).astype(np.float32)
            sp.opacities = np.clip(sp.opacities * op, 0.0, 1.0).astype(np.float32)
            keep = np.flatnonzero(sp.opacities >= pr) if pr > 0 else np.arange(n)
            if len(keep) == 0 and n:
                keep = np.argsort(-sp.opacities)[:1]
                notes.append("kept the strongest splat")
            if len(keep) < n:
                o.data = splat_subset(sp, keep)
        else:
            pt: Points = o.data
            pt.point_size = float(pt.point_size * sc)
            if pt.radii is not None:
                pt.radii = (pt.radii * sc).astype(np.float32)
            if pt.colors is not None and len(pt.colors) != n:
                pt.colors = None                     # broken colour array: drop it rather than crash
            if pt.colors is not None:
                pt.colors[:, 3] = np.clip(pt.colors[:, 3] * op, 0.0, 1.0)
                keep = np.flatnonzero(pt.colors[:, 3] >= pr) if pr > 0 else np.arange(n)
            else:
                keep = np.arange(n)
            if len(keep) == 0 and n:
                keep = np.argsort(-pt.colors[:, 3])[:1]
            if len(keep) < n:
                o.data = points_subset(pt, keep)
        a = _count_of(o)
        parts = []
        if sc != 1.0:
            parts.append(f"size x{_fmt(sc, 2)}")
        if op != 1.0:
            faded = o.kind == "splats" or o.data.colors is not None
            parts.append(f"opacity x{_fmt(op, 2)}" if faded else "opacity unchanged (no colours to fade)")
        if pr <= 0:
            parts.append("no pruning")
        elif o.kind == "points" and o.data.colors is None:
            parts.append("no pruning (no colours, so no opacity)")
        else:
            parts.append(f"pruned {n - a:,} below {_fmt(pr, 3)}")
        lines.append(f"splat-tune {o.name}: {n:,} -> {a:,} {word}; " + ", ".join(parts))
        data[o.name] = {"before": n, "after": a}
    msg = _lines(lines) + (f" ({'; '.join(dict.fromkeys(notes))})" if notes else "")
    return Result(msg, data={"objects": data, "scale": sc, "opacity": op, "prune": pr})


@command("to-points", group="points", summary="turn splats (or mesh vertices) into a point cloud",
         args=[Arg("obj", "obj", "splats or mesh object, or 'all'", kinds=("splats", "mesh")),
               Arg("name", "str", "name for the new points object", default=None, flag=True)],
         example="to-points scan")
def to_points_cmd(scene: Scene, obj, name=None):
    objs = scene.select(obj, ("splats", "mesh"))
    lines, data = [], {}
    for o in objs:
        n = len(o.data.positions)
        if n == 0:
            lines.append(f"to-points {o.name}: empty (skipped)")
            continue
        if o.kind == "splats":
            sp: Splats = o.data
            S = np.asarray(sp.scales, np.float64)
            srt = np.sort(S, axis=1)
            radii = (1.5 * 0.5 * (srt[:, 1] + srt[:, 2])).astype(np.float32)   # ~1.5 sigma of the wide axes
            R = quat_to_matrix3(sp.rotations).reshape(-1, 3, 3)
            ax = np.argmin(S, axis=1)
            nrm = np.take_along_axis(R, ax[:, None, None].repeat(3, axis=1), axis=2)[:, :, 0]
            pts = Points(positions=sp.positions.copy(), colors=_splat_points_colors(sp), normals=nrm,
                         radii=radii, point_size=float(np.median(radii)) if len(radii) else 0.01)
            what = "splat centres"
        else:
            cv.check_mesh_faces(o)
            m: Mesh = o.data
            col = m.colors.copy() if m.colors is not None and len(m.colors) == m.n_verts else None
            if col is None and o.materials and o.materials[0] in scene.materials:
                col = np.tile(np.asarray(scene.materials[o.materials[0]].color, np.float32), (n, 1))
            psize = 0.01
            if m.n_faces:                        # dots half an edge wide, like 'sample' (not a fixed 1 cm)
                P64 = m.positions.astype(np.float64)
                f = m.faces[(m.faces >= 0).all(1) & (m.faces < m.n_verts).all(1)]
                el = np.linalg.norm(P64[f[:, 1]] - P64[f[:, 0]], axis=1) if len(f) else np.zeros(0)
                el = el[np.isfinite(el) & (el > 0)]
                if len(el):
                    psize = float(0.5 * np.median(el))
            pts = Points(positions=m.positions.copy(), colors=col, normals=m.vertex_normals() if m.n_faces else None,
                         point_size=psize)
            what = "mesh vertices"
        base = name if (name and len(objs) == 1) else (f"{name}_{o.name}" if name else f"{o.name}_pts")
        new = scene.add(Obj(name=safe_name(base), kind="points", data=pts, location=tuple(o.location),
                            rotation=tuple(o.rotation), scale=tuple(o.scale), parent=o.parent))
        o.visible = False
        lines.append(f"to-points {o.name}: {n:,} points from the {what} as {new.name}; {o.name} hidden")
        data[o.name] = {"object": new.name, "points": n}
    if not data:
        raise C3DError("nothing to convert: the objects are empty")
    return Result(_lines(lines), data={"objects": data})

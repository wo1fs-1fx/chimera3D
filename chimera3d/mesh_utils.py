"""Mesh helpers for the transform and edit commands (pure numpy, vectorized).

Every function that drops or merges vertices or faces keeps a Mesh's optional
arrays aligned: per-vertex ``normals``/``colors``/``uvs`` and per-face
``face_materials``, and a rigged mesh's bone influences (``joints``/``weights``,
SKIN: by index, never interpolated; see the end of this file).

Terms used below:

* half-edge ``h = 3*f + k`` runs from ``faces[f, k]`` to ``faces[f, (k+1) % 3]``.
* topology ids (:func:`topo_ids`): vertices at the same position share one id,
  so UV or normal seams (split vertices) do not cut a surface into pieces.
  Pass ``ids`` to the topology helpers to work on the welded surface while the
  mesh itself stays split.
"""
from __future__ import annotations

import functools
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .scene import Mesh

VERT_ATTRS = ("normals", "colors", "uvs")
_HALF_SPACE = [(0, 0, 1), (0, 1, -1), (0, 1, 0), (0, 1, 1)] + [
    (1, dy, dz) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]   # 13 neighbour cells, each pair once


# ---------------------------------------------------------------- basics

def quiet(fn):
    """Run a command with numpy floating-point warnings off (NaN/inf input must not
    print numpy warnings into a model's output)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with np.errstate(all="ignore"):
            return fn(*args, **kwargs)
    return wrapper



def as_faces(faces) -> np.ndarray:
    return np.asarray(faces, dtype=np.int64).reshape(-1, 3)


def finite_mask(a) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim == 1:
        return np.isfinite(a)
    return np.isfinite(a).all(axis=1)


def bbox(positions) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """(min, max) of the finite rows, or None."""
    p = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    if len(p) == 0:
        return None
    m = finite_mask(p)
    if not m.all():
        p = p[m]
        if len(p) == 0:
            return None
    return p.min(axis=0), p.max(axis=0)


def bbox_diag(positions) -> float:
    b = bbox(positions)
    return 0.0 if b is None else float(np.linalg.norm(b[1] - b[0]))


def face_cross(positions, faces) -> np.ndarray:
    """(F,3) float64 un-normalised face normals; length = 2 * area."""
    p = np.asarray(positions, dtype=np.float64)
    f = as_faces(faces)
    if len(f) == 0:
        return np.zeros((0, 3))
    p0 = p[f[:, 0]]
    return np.cross(p[f[:, 1]] - p0, p[f[:, 2]] - p0)


def face_areas(positions, faces) -> np.ndarray:
    return 0.5 * np.linalg.norm(face_cross(positions, faces), axis=1)


def concat_ranges(starts, counts) -> np.ndarray:
    """Concatenate arange(s, s+c) for every (s, c) without a Python loop."""
    starts = np.asarray(starts, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.int64)
    total = int(counts.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    ends = np.cumsum(counts)
    return np.repeat(starts - ends + counts, counts) + np.arange(total, dtype=np.int64)


def signed_volume(positions, faces, center=None) -> float:
    """Signed volume of a closed surface (positive when faces wind outward)."""
    p = np.asarray(positions, dtype=np.float64)
    f = as_faces(faces)
    if len(f) == 0:
        return 0.0
    c = np.zeros(3) if center is None else np.asarray(center, dtype=np.float64)
    a, b, d = p[f[:, 0]] - c, p[f[:, 1]] - c, p[f[:, 2]] - c
    v = np.einsum("ij,ij->i", a, np.cross(b, d))
    return float(np.nansum(v) / 6.0)


# ---------------------------------------------------------------- grouping / topology ids

def group_rows(a) -> Tuple[np.ndarray, int]:
    """Labels for equal rows (NaN rows never match), numbered by first occurrence."""
    a = np.asarray(a)
    n = len(a)
    if n == 0:
        return np.zeros(0, dtype=np.int64), 0
    if a.ndim == 1:
        a = a[:, None]
    order = np.lexsort(a.T[::-1])            # stable: equal rows keep index order
    sa = a[order]
    new = np.ones(n, dtype=bool)
    new[1:] = np.any(sa[1:] != sa[:-1], axis=1)
    gid_sorted = np.cumsum(new) - 1
    g = int(gid_sorted[-1]) + 1
    first = order[new]                        # first original index of each group
    rank = np.empty(g, dtype=np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(g)
    labels = np.empty(n, dtype=np.int64)
    labels[order] = rank[gid_sorted]
    return labels, g


def topo_ids(positions, rel_tol: float = 1e-6) -> Tuple[np.ndarray, int]:
    """Vertices at (nearly) the same position share an id: (ids (N,), count)."""
    p = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    if len(p) == 0:
        return np.zeros(0, dtype=np.int64), 0
    diag = bbox_diag(p)
    q = rel_tol * diag
    key = np.round(p / q) if q > 0 else p
    return group_rows(key)


def first_index(labels, k) -> np.ndarray:
    """For labels in 0..k-1: the first index carrying each label."""
    labels = np.asarray(labels, dtype=np.int64)
    first = np.full(k, len(labels), dtype=np.int64)
    np.minimum.at(first, labels, np.arange(len(labels), dtype=np.int64))
    return first


# ---------------------------------------------------------------- edges

def halfedges(faces) -> Tuple[np.ndarray, np.ndarray]:
    f = as_faces(faces)
    return f.reshape(-1), f[:, [1, 2, 0]].reshape(-1)


class Edges:
    """Undirected edges of a triangle mesh, built from (topology) vertex ids.

    ``edge_of_he[h]`` is the edge of half-edge h (-1 for a zero-length one),
    ``count[e]`` how many faces use edge e (1 = boundary, 2 = manifold, 3+ = non-manifold),
    ``edges[e]`` its two vertex ids (low, high)."""

    def __init__(self, faces, n: Optional[int] = None):
        tf = as_faces(faces)
        self.n_faces = len(tf)
        a, b = halfedges(tf)
        self.a, self.b = a, b
        n = (int(tf.max()) + 1 if len(tf) else 1) if n is None else max(int(n), 1)
        h = np.flatnonzero(a != b)
        lo = np.minimum(a[h], b[h])
        hi = np.maximum(a[h], b[h])
        key = lo * n + hi
        o = np.argsort(key, kind="stable")
        self.h_sorted = h[o]
        ks = key[o]
        new = np.ones(len(ks), dtype=bool)
        new[1:] = ks[1:] != ks[:-1]
        self.starts = np.flatnonzero(new)
        self.count = np.diff(np.append(self.starts, len(ks)))
        gid = np.cumsum(new) - 1
        self.edge_of_he = np.full(len(a), -1, dtype=np.int64)
        self.edge_of_he[self.h_sorted] = gid
        h0 = self.h_sorted[self.starts]
        self.edges = np.stack([np.minimum(a[h0], b[h0]), np.maximum(a[h0], b[h0])], axis=1) \
            if len(h0) else np.zeros((0, 2), dtype=np.int64)

    @property
    def n_edges(self) -> int:
        return int(len(self.starts))

    def boundary_he(self) -> np.ndarray:
        """Half-edges of edges used by exactly one face (in the face's direction)."""
        return self.h_sorted[self.starts[self.count == 1]]

    def manifold_pairs(self) -> Tuple[np.ndarray, np.ndarray]:
        """(h1, h2): the two half-edges of every edge shared by exactly two faces."""
        s = self.starts[self.count == 2]
        return self.h_sorted[s], self.h_sorted[s + 1]

    def nonmanifold_edges(self) -> np.ndarray:
        return np.flatnonzero(self.count > 2)

    def edge_faces(self) -> Tuple[np.ndarray, np.ndarray]:
        """Edge -> faces map as CSR: faces of edge e are ``faces[offsets[e]:offsets[e+1]]``."""
        return np.append(self.starts, len(self.h_sorted)).astype(np.int64), self.h_sorted // 3

    def face_neighbours(self) -> Tuple[np.ndarray, np.ndarray]:
        """(f1, f2): pairs of faces sharing a manifold edge."""
        h1, h2 = self.manifold_pairs()
        return h1 // 3, h2 // 3


def unique_edges(faces, n: Optional[int] = None):
    """(edges (E,2), face_edge (F,3), count (E,)) for the raw face indices."""
    e = Edges(faces, n)
    return e.edges, e.edge_of_he.reshape(-1, 3), e.count


def boundary_vertices(faces, n_verts: int, ids=None) -> np.ndarray:
    """Bool mask of vertices on an open edge (or on a non-manifold edge)."""
    f = as_faces(faces)
    tf = f if ids is None else np.asarray(ids)[f]
    n = n_verts if ids is None else (int(np.max(ids)) + 1 if len(ids) else 0)
    ed = Edges(tf, n)
    mask_t = np.zeros(max(n, 1), dtype=bool)
    sel = ed.count != 2
    mask_t[ed.edges[sel].reshape(-1)] = True
    return mask_t if ids is None else mask_t[ids]


# ---------------------------------------------------------------- loops

def _match_next(ta: np.ndarray, tb: np.ndarray) -> np.ndarray:
    """Successor of each directed edge by vertex matching (k-th edge into a vertex -> k-th edge out)."""
    B = len(ta)
    idx = np.arange(B, dtype=np.int64)
    out_order = np.argsort(ta, kind="stable")
    sa = ta[out_order]
    in_order = np.argsort(tb, kind="stable")
    sb = tb[in_order]
    new = np.ones(B, dtype=bool)
    new[1:] = sb[1:] != sb[:-1]
    rank_in = idx - np.maximum.accumulate(np.where(new, idx, 0))
    pos = np.searchsorted(sa, sb, side="left") + rank_in
    ok = pos < B
    ok[ok] = sa[pos[ok]] == sb[ok]
    nxt = np.full(B, -1, dtype=np.int64)
    nxt[in_order[ok]] = out_order[pos[ok]]
    return nxt


def chain_loops(ta, tb, nxt=None) -> Tuple[np.ndarray, np.ndarray, int]:
    """Order directed edges ta[i] -> tb[i] into closed loops (vectorized pointer jumping).

    ``nxt`` may give known successors (-1 = unknown; those are matched by vertex).
    Returns (order, starts, n_open): loop j is ``order[starts[j]:starts[j+1]]`` (edge
    indices following the edge direction). Edges on open chains are left out; n_open
    counts those chains."""
    ta = np.asarray(ta, dtype=np.int64)
    tb = np.asarray(tb, dtype=np.int64)
    B = len(ta)
    if B == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(1, dtype=np.int64), 0
    idx = np.arange(B, dtype=np.int64)
    if nxt is None:
        nxt = _match_next(ta, tb)
    else:
        nxt = np.asarray(nxt, dtype=np.int64).copy()
        known = np.flatnonzero(nxt >= 0)
        if len(known):                                  # at most one predecessor per edge
            _, first = np.unique(nxt[known], return_index=True)
            drop = np.ones(len(known), dtype=bool)
            drop[first] = False
            nxt[known[drop]] = -1
        miss = nxt < 0
        if miss.any():
            alt = _match_next(ta, tb)
            claimed = np.zeros(B, dtype=bool)
            claimed[nxt[~miss]] = True
            fill = miss & (alt >= 0)
            fill[fill] = ~claimed[alt[fill]]
            cand = np.flatnonzero(fill)
            # one predecessor per edge: keep the first claim
            tgt = alt[cand]
            _, first = np.unique(tgt, return_index=True)
            nxt[cand[first]] = tgt[first]
    term = nxt < 0
    succ = np.where(term, idx, nxt)
    rounds = int(math.ceil(math.log2(B + 1))) + 1
    lab = idx.copy()
    s = succ.copy()
    for _ in range(rounds):
        lab = np.minimum(lab, lab[s])
        s = s[s]
    cyc = ~term[s]
    n_open = int(term.sum())
    if not cyc.any():
        return np.zeros(0, dtype=np.int64), np.zeros(1, dtype=np.int64), n_open
    last = cyc & (succ == lab)                # edge just before each loop's first edge
    stop = last | ~cyc
    s2 = np.where(stop, idx, succ)
    d = np.where(stop, 0, 1).astype(np.int64)
    for _ in range(rounds):
        d = d + d[s2]
        s2 = s2[s2]
    ci = np.flatnonzero(cyc)
    o = np.lexsort((-d[ci], lab[ci]))
    order = ci[o]
    labs = lab[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = labs[1:] != labs[:-1]
    starts = np.append(np.flatnonzero(first), len(order)).astype(np.int64)
    return order, starts, n_open


def _next_he(h: np.ndarray) -> np.ndarray:
    return 3 * (h // 3) + (h % 3 + 1) % 3


def boundary_successors(ed: "Edges", bh: np.ndarray, max_valence: int = 256) -> np.ndarray:
    """For each boundary half-edge (u->v), the boundary half-edge that leaves v in the same
    hole: found by turning around v through the faces between them (so two holes that
    touch at one vertex stay two loops). -1 where the walk fails (non-manifold or
    inconsistent winding)."""
    B = len(bh)
    out = np.full(B, -1, dtype=np.int64)
    if B == 0:
        return out
    n3 = len(ed.a)
    twin = np.full(n3, -1, dtype=np.int64)
    h1, h2 = ed.manifold_pairs()
    opp = ed.a[h1] == ed.b[h2]
    twin[h1[opp]] = h2[opp]
    twin[h2[opp]] = h1[opp]
    pos_in = np.full(n3, -1, dtype=np.int64)
    pos_in[bh] = np.arange(B)
    active = np.arange(B)
    e = _next_he(np.asarray(bh, dtype=np.int64))
    for _ in range(max_valence):
        cur = e[active]
        hit = pos_in[cur] >= 0
        out[active[hit]] = pos_in[cur[hit]]
        keep = ~hit
        tw = twin[cur[keep]]
        ok = tw >= 0
        active = active[keep][ok]
        if not len(active):
            break
        e[active] = _next_he(tw[ok])
    return out


def split_loops(order: np.ndarray, starts: np.ndarray, ta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """Split loops that pass the same vertex twice (holes touching at a corner, pinched
    holes) into simple loops. ta[e] is the start vertex of edge e. Loops shorter than 3
    edges are dropped and counted. Returns (order, starts, dropped)."""
    nl = len(starts) - 1
    if nl == 0:
        return order, starts, 0
    lens = np.diff(starts)
    lid = np.repeat(np.arange(nl), lens)
    v = ta[order]
    big = int(v.max()) + 1
    key = np.sort(lid * big + v)
    rep = np.unique(key[1:][key[1:] == key[:-1]] // big)
    if len(rep) == 0 and lens.min() >= 3:
        return order, starts, 0
    bad = np.zeros(nl, dtype=bool)
    bad[rep] = True
    bad |= lens < 3
    pieces: List[np.ndarray] = []
    dropped = 0
    for j in np.flatnonzero(bad):
        stack = [list(order[starts[j]:starts[j + 1]])]
        while stack:
            s = stack.pop()
            seen: Dict[int, int] = {}
            cut = None
            for i, e in enumerate(s):
                x = int(ta[e])
                if x in seen:
                    cut = (seen[x], i)
                    break
                seen[x] = i
            if cut is None:
                if len(s) >= 3:
                    pieces.append(np.asarray(s, dtype=np.int64))
                else:
                    dropped += 1
                continue
            a, b = cut
            stack.append(s[a:b])
            stack.append(s[:a] + s[b:])
    keep = np.flatnonzero(~bad)
    parts = [order[starts[j]:starts[j + 1]] for j in keep] + pieces
    if not parts:
        return np.zeros(0, dtype=np.int64), np.zeros(1, dtype=np.int64), dropped
    new_order = np.concatenate(parts).astype(np.int64)
    new_starts = np.concatenate([[0], np.cumsum([len(p) for p in parts])]).astype(np.int64)
    return new_order, new_starts, dropped


def boundary_cycles(faces, ids=None):
    """Ordered boundary loops on the (welded) surface, each a simple loop.

    Returns (ed, bh, order, starts, n_open): ``bh`` are the boundary half-edges (h = 3f+k),
    loop j is ``bh[order[starts[j]:starts[j+1]]]`` following the face winding. n_open
    counts boundary pieces that do not close (open chains, 2-edge slits)."""
    f = as_faces(faces)
    tf = f if ids is None else np.asarray(ids)[f]
    ed = Edges(tf)
    bh = ed.boundary_he()
    nxt = boundary_successors(ed, bh)
    ta = ed.a[bh]
    order, starts, n_open = chain_loops(ta, ed.b[bh], nxt)
    order, starts, dropped = split_loops(order, starts, ta)
    return ed, bh, order, starts, n_open + dropped


def boundary_loops(faces, ids=None) -> Tuple[List[np.ndarray], int]:
    """Closed boundary loops as lists of raw vertex indices (following the face winding),
    plus the number of open boundary chains that do not close."""
    f = as_faces(faces)
    ed, bh, order, starts, n_open = boundary_cycles(f, ids)
    raw_a = f.reshape(-1)[bh]
    loops = [raw_a[order[starts[j]:starts[j + 1]]] for j in range(len(starts) - 1)]
    return loops, n_open


# ---------------------------------------------------------------- components

def _compress(parent: np.ndarray) -> np.ndarray:
    while True:
        gp = parent[parent]
        if np.array_equal(gp, parent):
            return parent
        parent = gp


def union_find(n: int, u, v) -> np.ndarray:
    """Vectorized union-find: root (smallest index) of every element's component."""
    parent = np.arange(n, dtype=np.int64)
    u = np.asarray(u, dtype=np.int64).reshape(-1)
    v = np.asarray(v, dtype=np.int64).reshape(-1)
    m = u != v
    u, v = u[m], v[m]
    while len(u):
        pu, pv = parent[u], parent[v]
        m = pu != pv
        if not m.any():
            break
        u, v, pu, pv = u[m], v[m], pu[m], pv[m]
        lo, hi = np.minimum(pu, pv), np.maximum(pu, pv)
        np.minimum.at(parent, hi, lo)
        parent = _compress(parent)
    return parent


def union_find_parity(n: int, u, v, rel) -> Tuple[np.ndarray, np.ndarray]:
    """Union-find that also solves s[u] xor s[v] = rel along a spanning forest.

    Returns (root, parity): parity[x] is s[x] relative to its root (root has 0).
    Conflicting constraints (odd cycles) are ignored."""
    parent = np.arange(n, dtype=np.int64)
    par = np.zeros(n, dtype=np.int8)
    u = np.asarray(u, dtype=np.int64).reshape(-1)
    v = np.asarray(v, dtype=np.int64).reshape(-1)
    rel = np.asarray(rel, dtype=np.int8).reshape(-1)
    m = u != v
    u, v, rel = u[m], v[m], rel[m]
    while len(u):
        pu, pv = parent[u], parent[v]
        m = pu != pv
        if not m.any():
            break
        u, v, rel, pu, pv = u[m], v[m], rel[m], pu[m], pv[m]
        hp = rel ^ par[u] ^ par[v]
        lo, hi = np.minimum(pu, pv), np.maximum(pu, pv)
        o = np.lexsort((lo, hi))
        hs = hi[o]
        first = np.ones(len(o), dtype=bool)
        first[1:] = hs[1:] != hs[:-1]
        sel = o[first]
        parent[hi[sel]] = lo[sel]
        par[hi[sel]] = hp[sel]
        while True:
            gp = parent[parent]
            if np.array_equal(gp, parent):
                break
            par = par ^ par[parent]
            parent = gp
    return parent, par


def connected_components(n: int, u, v) -> Tuple[np.ndarray, int]:
    """Labels 0..k-1 (ordered by each component's smallest index) and k."""
    if n == 0:
        return np.zeros(0, dtype=np.int64), 0
    root = union_find(n, u, v)
    _, labels = np.unique(root, return_inverse=True)
    labels = labels.reshape(-1).astype(np.int64)
    return labels, int(labels.max()) + 1


def face_components(faces, ids=None) -> Tuple[np.ndarray, int]:
    """Loose parts: faces connected through shared (topology) vertices."""
    f = as_faces(faces)
    if len(f) == 0:
        return np.zeros(0, dtype=np.int64), 0
    tf = f if ids is None else np.asarray(ids)[f]
    n = int(tf.max()) + 1
    vlab, _ = connected_components(n, np.r_[tf[:, 0], tf[:, 1]], np.r_[tf[:, 1], tf[:, 2]])
    flab = vlab[tf[:, 0]]
    _, labels = np.unique(flab, return_inverse=True)
    labels = labels.reshape(-1).astype(np.int64)
    return labels, int(labels.max()) + 1


def radial_pairs(positions, ids, u: int, ed: "Edges") -> Tuple[np.ndarray, np.ndarray]:
    """Face pairs across edges used by 3+ faces (on the welded surface), found by sorting
    the faces around each edge by angle: a face whose inside lies ahead (winding) pairs with
    the next face around. Two boxes that touch then pair box-with-box. An edge that cannot be
    paired cleanly (mixed winding, a fin) joins all its faces. Returns (face_a, face_b)."""
    nm = np.flatnonzero(ed.count >= 3)
    if len(nm) == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z
    cnt = ed.count[nm]
    hh = ed.h_sorted[concat_ranges(ed.starts[nm], cnt)]
    eid = np.repeat(np.arange(len(nm), dtype=np.int64), cnt)
    lo, hi = ed.edges[nm[eid], 0], ed.edges[nm[eid], 1]
    s = np.where(ed.a[hh] == lo, 1, -1)
    face = hh // 3
    third = ed.b[3 * face + (hh % 3 + 1) % 3]                 # the face's vertex off the edge
    P = np.asarray(positions, dtype=np.float64)[first_index(ids, u)]
    d = P[hi] - P[lo]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-300)
    helper = np.where((np.abs(d[:, 0]) < 0.9)[:, None], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    e1 = np.cross(helper, d)
    e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-300)
    e2 = np.cross(d, e1)
    r = P[third] - P[lo]
    theta = np.round(np.arctan2(np.einsum("ij,ij->i", r, e2), np.einsum("ij,ij->i", r, e1)), 9)
    theta = np.where(np.isfinite(theta), theta, 0.0)
    o = np.lexsort((-s, theta, eid))                           # around each edge; at a tie, closers first
    start = np.repeat(np.cumsum(cnt) - cnt, cnt)
    rank = np.arange(len(o)) - start
    nxt = o[start + (rank + 1) % np.repeat(cnt, cnt)]
    pair = (s[o] == -1) & (s[nxt] == 1)
    clean = np.bincount(eid[o][pair], minlength=len(nm)) * 2 == cnt
    use = pair & clean[eid[o]]
    fall = ~clean[eid[o]]                                      # unclear edge: chain all its faces
    fa = np.r_[face[o][use], face[o][fall]]
    fb = np.r_[face[nxt][use], face[nxt][fall]]
    return fa, fb


def loose_parts(positions, faces) -> Tuple[np.ndarray, int]:
    """Loose parts as a modeller sees them: faces that share a vertex index, faces whose split
    vertices meet along an edge used by exactly two faces (UV or normal seams), and faces paired
    around edges used by more (see radial_pairs). Boxes that only touch, or meet at a corner,
    stay apart, which a welded-position test would glue together."""
    f = as_faces(faces)
    if len(f) == 0:
        return np.zeros(0, dtype=np.int64), 0
    n = int(f.max()) + 1
    ids, u = topo_ids(positions)
    ed = Edges(ids[f], u)
    h1, h2 = ed.manifold_pairs()
    ra, rb = radial_pairs(positions, ids, u, ed)
    va = np.r_[f[:, 0], f[:, 1], f[h1 // 3, 0], f[ra, 0]]
    vb = np.r_[f[:, 1], f[:, 2], f[h2 // 3, 0], f[rb, 0]]
    vlab, _ = connected_components(n, va, vb)
    _, labels = np.unique(vlab[f[:, 0]], return_inverse=True)
    labels = labels.reshape(-1).astype(np.int64)
    return labels, int(labels.max()) + 1


# ---------------------------------------------------------------- building meshes (attributes aligned)

def vertex_attrs(mesh: Mesh) -> Dict[str, np.ndarray]:
    """The per-vertex arrays a mesh really has (wrong-length arrays are ignored)."""
    out = {}
    for k in VERT_ATTRS:
        arr = getattr(mesh, k)
        if arr is not None and len(arr) == mesh.n_verts:
            out[k] = arr
    return out


def face_mats(mesh: Mesh) -> Optional[np.ndarray]:
    fm = mesh.face_materials
    if fm is not None and len(fm) == mesh.n_faces:
        return fm
    return None


def make_mesh(like: Mesh, positions, faces, attrs: Optional[Dict[str, np.ndarray]] = None,
              face_materials=None) -> Mesh:
    attrs = attrs or {}
    return Mesh(positions=np.asarray(positions, dtype=np.float32).reshape(-1, 3),
                faces=as_faces(faces).astype(np.int32),
                normals=attrs.get("normals"), colors=attrs.get("colors"), uvs=attrs.get("uvs"),
                face_materials=face_materials, smooth=like.smooth,
                joints=attrs.get("joints"), weights=attrs.get("weights"))     # (bone influences: SKIN, below)


def take_vertices(mesh: Mesh, vert_idx, faces_new, face_idx=None, face_materials=None) -> Mesh:
    """New mesh with vertices mesh[vert_idx] (all arrays follow) and faces_new
    (indices into vert_idx). face_idx picks face_materials from the old faces."""
    vi = np.asarray(vert_idx, dtype=np.int64)
    attrs = {k: a[vi] for k, a in vertex_attrs(mesh).items()}
    attrs.update({k: a[vi] for k, a in skin_attrs(mesh).items()})       # (bone influences go by index too)
    fm = face_materials
    if fm is None:
        old = face_mats(mesh)
        if old is not None and face_idx is not None:
            fm = old[np.asarray(face_idx)]
    return make_mesh(mesh, mesh.positions[vi], faces_new, attrs, fm)


def keep_faces(mesh: Mesh, sel) -> Mesh:
    """Mesh with only the selected faces (bool mask or indices) and the vertices they use."""
    sel = np.asarray(sel)
    fidx = np.flatnonzero(sel) if sel.dtype == bool else sel.astype(np.int64)
    f = as_faces(mesh.faces)[fidx]
    used, inv = np.unique(f.reshape(-1), return_inverse=True)
    return take_vertices(mesh, used, inv.reshape(-1, 3), face_idx=fidx)


def remove_unused_vertices(mesh: Mesh) -> Tuple[Mesh, int]:
    f = as_faces(mesh.faces)
    used = np.zeros(mesh.n_verts, dtype=bool)
    if len(f):
        used[f.reshape(-1)] = True
    removed = int(mesh.n_verts - used.sum())
    if removed == 0:
        return mesh, 0
    remap = np.cumsum(used) - 1
    keep = np.flatnonzero(used)
    return take_vertices(mesh, keep, remap[f], face_idx=np.arange(len(f))), removed


def degenerate_faces(positions, faces, rel_eps: float = 1e-10) -> np.ndarray:
    """Faces with a repeated index or (almost) no area relative to their longest edge."""
    f = as_faces(faces)
    if len(f) == 0:
        return np.zeros(0, dtype=bool)
    rep = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
    p = np.asarray(positions, dtype=np.float64)
    a, b, c = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
    cr = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    longest = np.max(np.stack([np.sum((b - a) ** 2, 1), np.sum((c - b) ** 2, 1),
                               np.sum((a - c) ** 2, 1)], 1), axis=1)
    with np.errstate(invalid="ignore"):
        flat = ~(cr > rel_eps * longest)          # NaN counts as degenerate
    return rep | flat | (longest <= 0)


def duplicate_faces(faces) -> np.ndarray:
    """True for every face whose vertex set already appeared earlier (any winding)."""
    f = as_faces(faces)
    if len(f) == 0:
        return np.zeros(0, dtype=bool)
    labels, g = group_rows(np.sort(f, axis=1))
    first = first_index(labels, g)
    dup = np.ones(len(f), dtype=bool)
    dup[first] = False
    return dup


def merge_vertex_groups(mesh: Mesh, labels, k: int, drop_bad_faces: bool = True) -> Tuple[Mesh, int]:
    """Merge vertices with equal labels (0..k-1): positions and attributes are averaged.
    Faces that collapse (repeated vertex) or repeat another face are dropped.
    Returns (mesh, faces_dropped)."""
    labels = np.asarray(labels, dtype=np.int64)
    cnt = np.bincount(labels, minlength=k).astype(np.float64)
    cnt[cnt == 0] = 1.0

    def avg(arr):
        arr = np.asarray(arr, dtype=np.float64)
        out = np.empty((k, arr.shape[1]))
        for c in range(arr.shape[1]):
            out[:, c] = np.bincount(labels, weights=arr[:, c], minlength=k)
        return out / cnt[:, None]

    pos = avg(mesh.positions)
    attrs = {}
    for name, arr in vertex_attrs(mesh).items():
        v = avg(arr)
        if name == "normals":
            ln = np.linalg.norm(v, axis=1, keepdims=True)
            v = v / np.where(ln > 0, ln, 1.0)
        attrs[name] = v
    attrs.update(merge_skin(mesh, labels, k))
    f = labels[as_faces(mesh.faces)]
    fm = face_mats(mesh)
    keep = np.ones(len(f), dtype=bool)
    if drop_bad_faces and len(f):
        keep = ~((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2]))
        dup = np.zeros(len(f), dtype=bool)
        dup[keep] = duplicate_faces(f[keep])
        keep &= ~dup
    dropped = int(len(f) - keep.sum())
    out = make_mesh(mesh, pos, f[keep], attrs, None if fm is None else fm[keep])
    return out, dropped


def close_pairs(p, distance: float, extra=None, extra_tol: float = 1e-4,
                max_pairs: int = 40_000_000) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Index pairs (i, j) of points closer than distance (grid hashing, 14 neighbour cells).
    With ``extra`` (e.g. uvs) a pair must also match there within extra_tol.
    Returns None when the search would need more than max_pairs candidate checks."""
    p = np.asarray(p, dtype=np.float64)
    n = len(p)
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    if n < 2:
        return empty
    fin = np.flatnonzero(finite_mask(p))
    if len(fin) < 2:
        return empty
    q = p[fin]
    lo = q.min(axis=0)
    span = q.max(axis=0) - lo
    d = float(distance)
    d = max(d, float(span.max()) / 1.5e6, 1e-30)
    cell = np.floor((q - lo) / d).astype(np.int64) + 1
    dims = cell.max(axis=0) + 2
    key = (cell[:, 0] * dims[1] + cell[:, 1]) * dims[2] + cell[:, 2]
    order = np.argsort(key, kind="stable")
    skey = key[order]
    sq = q[order]
    sidx = fin[order]
    sx = None if extra is None else np.asarray(extra, dtype=np.float64)[sidx]
    m = len(skey)
    pos_ = np.arange(m, dtype=np.int64)
    gend = np.searchsorted(skey, skey, side="right")
    ranges = [(pos_ + 1, gend)]                         # same cell, later points only
    for dx, dy, dz in _HALF_SPACE:
        nk = skey + (dx * dims[1] + dy) * dims[2] + dz
        ranges.append((np.searchsorted(skey, nk, side="left"), np.searchsorted(skey, nk, side="right")))
    total = sum(int(np.maximum(e - s, 0).sum()) for s, e in ranges)
    if total > max_pairs:
        return None
    d2 = float(distance) ** 2
    out_i, out_j = [], []
    chunk = 2_000_000                                   # candidate pairs expanded at a time (memory bound)
    for s, e in ranges:
        cnt = np.maximum(e - s, 0)
        if not cnt.any():
            continue
        csum = np.cumsum(cnt)
        cuts = np.searchsorted(csum, np.arange(chunk, int(csum[-1]) + chunk, chunk), side="left") + 1
        a0 = 0
        for a1 in np.unique(np.minimum(np.append(cuts, m), m)):
            a1 = int(a1)
            if a1 <= a0:
                continue
            c = cnt[a0:a1]
            if c.any():
                src = np.repeat(pos_[a0:a1], c)
                dst = concat_ranges(s[a0:a1], c)
                diff = sq[src] - sq[dst]
                ok = np.einsum("ij,ij->i", diff, diff) <= d2
                if sx is not None:
                    ok &= np.all(np.abs(sx[src] - sx[dst]) <= extra_tol, axis=1)
                if ok.any():
                    out_i.append(sidx[src[ok]])
                    out_j.append(sidx[dst[ok]])
            a0 = a1
    if not out_i:
        return empty
    return np.concatenate(out_i), np.concatenate(out_j)


def weld(mesh: Mesh, distance: float, keep_uv_seams: bool = True) -> Tuple[Mesh, Dict[str, int]]:
    """Merge vertices closer than distance (0 = exact duplicates only).

    Attributes are averaged per merged group, collapsed/duplicate faces dropped.
    keep_uv_seams: vertices whose uvs differ are never merged (textures stay right).
    Info: welded (vertices removed), faces_dropped, seam_kept, approx (grid fallback), area_lost (share
    of the surface area in faces that collapsed: duplicates and faces with no area do not count)."""
    n = mesh.n_verts
    info = {"welded": 0, "faces_dropped": 0, "seam_kept": 0, "approx": 0, "area_lost": 0.0}
    if n == 0:
        return mesh, info
    p = mesh.positions.astype(np.float64)
    uv = mesh.uvs if (keep_uv_seams and mesh.uvs is not None and len(mesh.uvs) == n) else None
    if distance <= 0:
        key = p if uv is None else np.concatenate([p, uv.astype(np.float64)], axis=1)
        labels, k = group_rows(key)
        if uv is not None:
            _, kp = group_rows(p)
            info["seam_kept"] = int(k - kp)
    else:
        pairs = close_pairs(p, distance, extra=uv)
        if pairs is None:                     # too many candidates: snap to a grid instead
            info["approx"] = 1
            q = np.floor(p / distance)
            key = q if uv is None else np.concatenate([q, np.round(uv / 1e-4)], axis=1)
            labels, k = group_rows(key)
        else:
            labels, k = connected_components(n, pairs[0], pairs[1])
            if uv is not None:
                pp = close_pairs(p, distance)
                if pp is not None:
                    _, kp = connected_components(n, pp[0], pp[1])
                    info["seam_kept"] = int(k - kp)
    if k == n:
        return mesh, info
    out, dropped = merge_vertex_groups(mesh, labels, k)
    info["welded"] = int(n - k)
    info["faces_dropped"] = dropped
    if dropped:
        f = as_faces(mesh.faces)
        lf = np.asarray(labels, dtype=np.int64)[f]
        gone = (lf[:, 0] == lf[:, 1]) | (lf[:, 1] == lf[:, 2]) | (lf[:, 0] == lf[:, 2])
        if gone.any():
            area = face_areas(p, f)
            area = np.where(np.isfinite(area), area, 0.0)
            total = float(area.sum())
            info["area_lost"] = float(area[gone].sum()) / total if total > 0 else 0.0
    return out, info


def concat_meshes(meshes: Sequence[Mesh], face_materials: Optional[Sequence[Optional[np.ndarray]]] = None) -> Mesh:
    """One mesh from many. Missing arrays are filled (white colours, zero uvs,
    computed normals, material slot 0) so everything stays aligned."""
    meshes = list(meshes)
    if not meshes:
        return Mesh(positions=np.zeros((0, 3)), faces=np.zeros((0, 3)))
    fms = list(face_materials) if face_materials is not None else [face_mats(m) for m in meshes]
    pos, faces, off = [], [], 0
    for m in meshes:
        pos.append(np.asarray(m.positions, dtype=np.float32).reshape(-1, 3))
        faces.append(as_faces(m.faces) + off)
        off += m.n_verts
    attrs: Dict[str, np.ndarray] = {}
    for name in VERT_ATTRS:
        have = [vertex_attrs(m).get(name) for m in meshes]
        if all(h is None for h in have):
            continue
        parts = []
        for m, h in zip(meshes, have):
            if h is not None:
                parts.append(np.asarray(h, dtype=np.float32))
            elif name == "colors":
                parts.append(np.ones((m.n_verts, 4), dtype=np.float32))
            elif name == "uvs":
                parts.append(np.zeros((m.n_verts, 2), dtype=np.float32))
            else:
                parts.append(vertex_normals(m.positions, m.faces))
        attrs[name] = np.concatenate(parts, axis=0)
    attrs.update(concat_skin(meshes))
    fm = None
    if any(x is not None for x in fms):
        fm = np.concatenate([np.asarray(x, dtype=np.int32) if x is not None else np.zeros(m.n_faces, dtype=np.int32)
                             for m, x in zip(meshes, fms)])
    return make_mesh(meshes[0], np.concatenate(pos, axis=0), np.concatenate(faces, axis=0), attrs, fm)


# ---------------------------------------------------------------- normals

def vertex_normals(positions, faces, ids=None) -> np.ndarray:
    """Area-weighted vertex normals (float32). With ids, split vertices share normals."""
    p = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    f = as_faces(faces)
    n = len(p)
    if n == 0 or len(f) == 0:
        return np.zeros((n, 3), dtype=np.float32)
    fc = face_cross(p, f)
    fc[~finite_mask(fc)] = 0.0
    if ids is None:
        tf, u = f, n
    else:
        ids = np.asarray(ids, dtype=np.int64)
        tf, u = ids[f], int(ids.max()) + 1
    flat = tf.reshape(-1)
    vn = np.empty((u, 3))
    for c in range(3):
        vn[:, c] = np.bincount(flat, weights=np.repeat(fc[:, c], 3), minlength=u)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    vn /= np.where(ln > 0, ln, 1.0)
    if ids is not None:
        vn = vn[ids]
    return vn.astype(np.float32)


def refresh_normals(mesh: Mesh, old_normals=None, force: bool = False) -> None:
    """Recompute stored normals after the shape changed (only if the mesh keeps normals,
    or force). Split vertices whose old normals matched (uv seams) stay smooth; splits
    with different old normals (hard edges) stay hard."""
    if mesh.normals is None and not force:
        return
    if mesh.n_verts == 0:
        mesh.normals = None
        return
    ids, u = topo_ids(mesh.positions)
    welded = vertex_normals(mesh.positions, mesh.faces, ids)
    out = welded
    if old_normals is not None and len(old_normals) == mesh.n_verts and u < mesh.n_verts:
        old = np.asarray(old_normals, dtype=np.float64)
        old = np.nan_to_num(old)
        gm = np.empty((u, 3))
        for c in range(3):
            gm[:, c] = np.bincount(ids, weights=old[:, c], minlength=u)
        ln = np.linalg.norm(gm, axis=1, keepdims=True)
        gm /= np.where(ln > 0, ln, 1.0)
        agree = np.einsum("ij,ij->i", old, gm[ids]) > 0.95
        if not agree.all():
            raw = vertex_normals(mesh.positions, mesh.faces)
            out = np.where(agree[:, None], welded, raw).astype(np.float32)
    mesh.normals = out


# ---------------------------------------------------------------- quality

def triangle_quality(positions, faces) -> Dict[str, float]:
    """Summary numbers: min angle (degrees), worst aspect ratio, degenerate count, area."""
    p = np.asarray(positions, dtype=np.float64)
    f = as_faces(faces)
    if len(f) == 0:
        return {"faces": 0, "degenerate": 0, "min_angle": 0.0, "worst_aspect": 0.0, "area": 0.0}
    a, b, c = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
    la = np.linalg.norm(c - b, axis=1)
    lb = np.linalg.norm(a - c, axis=1)
    lc = np.linalg.norm(b - a, axis=1)
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    deg = degenerate_faces(p, f)
    good = ~deg & np.isfinite(area)
    out = {"faces": int(len(f)), "degenerate": int(deg.sum()), "area": float(np.nansum(area))}
    if good.any():
        la, lb, lc, ar = la[good], lb[good], lc[good], area[good]

        def ang(x, y, z):
            cos = (y * y + z * z - x * x) / np.maximum(2 * y * z, 1e-300)
            return np.degrees(np.arccos(np.clip(cos, -1, 1)))
        mins = np.minimum(np.minimum(ang(la, lb, lc), ang(lb, lc, la)), ang(lc, la, lb))
        longest = np.maximum(np.maximum(la, lb), lc)
        aspect = longest ** 2 / np.maximum(2 * ar, 1e-300)   # 1.15 for an equilateral triangle
        out["min_angle"] = float(mins.min())
        out["worst_aspect"] = float(aspect.max())
    else:
        out["min_angle"] = 0.0
        out["worst_aspect"] = float("inf")
    return out


# ---------------------------------------------------------------- 2D polygons

def plane_basis(normal) -> Tuple[np.ndarray, np.ndarray]:
    """Unit u, v with u x v = normal (so counter-clockwise in (u, v) faces along normal)."""
    nrm = np.asarray(normal, dtype=np.float64)
    ln = np.linalg.norm(nrm)
    nrm = np.array([0.0, 0.0, 1.0]) if ln < 1e-300 else nrm / ln
    helper = np.array([1.0, 0.0, 0.0]) if abs(nrm[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(helper, nrm)
    u /= np.linalg.norm(u)
    v = np.cross(nrm, u)
    return u, v


def newell_normal(pts) -> np.ndarray:
    """Polygon normal (length = 2 * area) by Newell's method; follows the point order."""
    p = np.asarray(pts, dtype=np.float64)
    q = np.roll(p, -1, axis=0)
    return np.array([np.sum((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2])),
                     np.sum((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0])),
                     np.sum((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1]))])


def polygon_area2d(xy) -> float:
    """Signed area (positive = counter-clockwise)."""
    p = np.asarray(xy, dtype=np.float64)
    if len(p) < 3:
        return 0.0
    q = np.roll(p, -1, axis=0)
    return float(0.5 * np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]))


def point_in_polygon(pt, xy) -> bool:
    """Even-odd test of one point against a polygon (n,2)."""
    p = np.asarray(xy, dtype=np.float64)
    x, y = float(pt[0]), float(pt[1])
    x1, y1 = p[:, 0], p[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    cond = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
    return bool(np.count_nonzero(cond & (x < xint)) % 2)


def earclip(xy) -> np.ndarray:
    """Triangulate a simple counter-clockwise polygon (n,2) -> (n-2, 3) local indices.

    Ear clipping (vectorized ear test). Repeated points (hole bridges) are allowed.
    When no clean ear exists (self-overlapping input) it clips the most convex corner,
    so it always returns n-2 triangles."""
    p = np.asarray(xy, dtype=np.float64)
    n = len(p)
    if n < 3:
        return np.zeros((0, 3), dtype=np.int64)
    if n == 3:
        return np.array([[0, 1, 2]], dtype=np.int64)
    x, y = p[:, 0], p[:, 1]
    span = max(float(np.ptp(x)), float(np.ptp(y)), 1e-300)
    eps = 1e-12 * span * span
    prv = np.roll(np.arange(n), 1)
    nxt = np.roll(np.arange(n), -1)
    alive = np.ones(n, dtype=bool)

    def cross_at(i):
        a, c = prv[i], nxt[i]
        return (x[i] - x[a]) * (y[c] - y[i]) - (y[i] - y[a]) * (x[c] - x[i])

    cr = (x - x[prv]) * (y[nxt] - y) - (y - y[prv]) * (x[nxt] - x)
    reflex = cr <= eps
    tris = []
    remaining = n
    i = 0
    while remaining > 3:
        # convex corners in polygon order from i (live indices keep the polygon order); reflex ones
        # are skipped in numpy, not one Python step each (hole corners are all reflex)
        conv = np.flatnonzero(alive & ~reflex)
        cand = np.flatnonzero(reflex & alive)
        px, py = x[cand], y[cand]
        pick = -1
        if len(conv):
            s = int(np.searchsorted(conv, i))
            for j in np.concatenate([conv[s:], conv[:s]]).tolist():
                if not len(cand):
                    pick = j
                    break
                a, c = prv[j], nxt[j]
                same = ((px == x[a]) & (py == y[a])) | ((px == x[j]) & (py == y[j])) | ((px == x[c]) & (py == y[c]))
                d1 = (x[j] - x[a]) * (py - y[a]) - (y[j] - y[a]) * (px - x[a])
                d2 = (x[c] - x[j]) * (py - y[j]) - (y[c] - y[j]) * (px - x[j])
                d3 = (x[a] - x[c]) * (py - y[c]) - (y[a] - y[c]) * (px - x[c])
                if not ((d1 >= -eps) & (d2 >= -eps) & (d3 >= -eps) & ~same).any():
                    pick = j
                    break
        if pick < 0 and len(conv) and len(cand):
            # collinear corners (zero-width hole bridges along grid-aligned holes) touch many ears
            # without being inside them: take the first ear with nothing strictly inside
            tol = 1e-9 * span * span
            for j in np.concatenate([conv[s:], conv[:s]]).tolist():
                a, c = prv[j], nxt[j]
                d1 = (x[j] - x[a]) * (py - y[a]) - (y[j] - y[a]) * (px - x[a])
                d2 = (x[c] - x[j]) * (py - y[j]) - (y[c] - y[j]) * (px - x[j])
                d3 = (x[a] - x[c]) * (py - y[c]) - (y[a] - y[c]) * (px - x[c])
                if not ((d1 > tol) & (d2 > tol) & (d3 > tol)).any():
                    pick = j
                    break
        if pick < 0:
            # no ear at all (self-overlapping input or rounding): clip the most convex corner
            live = np.flatnonzero(alive)
            pa, pc = prv[live], nxt[live]
            vals = (x[live] - x[pa]) * (y[pc] - y[live]) - (y[live] - y[pa]) * (x[pc] - x[live])
            pick = int(live[int(np.argmax(vals))])
        a, c = int(prv[pick]), int(nxt[pick])
        tris.append((a, pick, c))
        alive[pick] = False
        nxt[a] = c
        prv[c] = a
        remaining -= 1
        reflex[a] = cross_at(a) <= eps
        reflex[c] = cross_at(c) <= eps
        i = c
    i = int(np.flatnonzero(alive)[0])
    tris.append((int(prv[i]), i, int(nxt[i])))
    return np.asarray(tris, dtype=np.int64)


def _segments_cross(p0, p1, a, b) -> np.ndarray:
    """Proper crossings of segment p0-p1 with segments a[i]-b[i]."""
    def orient(px, py, qx, qy, rx, ry):
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)
    o1 = orient(p0[0], p0[1], p1[0], p1[1], a[:, 0], a[:, 1])
    o2 = orient(p0[0], p0[1], p1[0], p1[1], b[:, 0], b[:, 1])
    o3 = orient(a[:, 0], a[:, 1], b[:, 0], b[:, 1], p0[0], p0[1])
    o4 = orient(a[:, 0], a[:, 1], b[:, 0], b[:, 1], p1[0], p1[1])
    return (o1 * o2 < 0) & (o3 * o4 < 0)


def _leaves_inside(u, v, w, d) -> bool:
    """Does direction d from corner v (polygon ... u, v, w ..., inside on the left) point inside?"""
    def cr(a, b):
        return float(a[0] * b[1] - a[1] * b[0])
    r_in, r_out = u - v, w - v
    if cr(v - u, w - v) > 0:                                     # convex corner
        return cr(r_out, d) > 0 and cr(d, r_in) > 0
    return cr(r_in, d) < 0 or cr(d, r_out) < 0                   # reflex (or straight) corner


def bridge_holes(xy, outer: Sequence[int], holes: Sequence[Sequence[int]]) -> List[int]:
    """Join hole polygons (clockwise) into an outer polygon (counter-clockwise) with
    zero-width bridges, giving one polygon (vertex indices into xy) for :func:`earclip`."""
    pts = np.asarray(xy, dtype=np.float64)
    poly = [int(v) for v in outer]
    hs = [[int(v) for v in h] for h in holes if len(h) >= 3]
    hs.sort(key=lambda h: -float(pts[h, 0].max()))
    if hs:   # segments of the holes not bridged yet: a suffix of these arrays (no per-hole rebuild)
        hseg_a = np.concatenate([np.asarray(h, dtype=np.int64) for h in hs])
        hseg_b = np.concatenate([np.roll(np.asarray(h, dtype=np.int64), -1) for h in hs])
        hstart = np.cumsum([0] + [len(h) for h in hs])
    for hi, hole in enumerate(hs):
        hxy = pts[hole]
        m = int(np.argmax(hxy[:, 0]))
        mv = hole[m]
        mp = pts[mv]
        P = np.asarray(poly, dtype=np.int64)
        sa = np.concatenate([P, hseg_a[hstart[hi]:]])
        sb = np.concatenate([np.roll(P, -1), hseg_b[hstart[hi]:]])
        A, Bp = pts[sa], pts[sb]
        dist = np.linalg.norm(pts[P] - mp, axis=1)
        choice = int(np.argmin(dist))
        npp, nh = len(P), len(hole)
        span2 = float(np.ptp(A, axis=0).max()) ** 2 + 1e-300
        for ci in np.argsort(dist, kind="stable")[:256].tolist():
            vp = pts[P[ci]]
            d = mp - vp
            if not (d.any() and _leaves_inside(pts[P[ci - 1]], vp, pts[P[(ci + 1) % npp]], d)
                    and _leaves_inside(pts[hole[m - 1]], mp, pts[hole[(m + 1) % nh]], -d)):
                continue                 # it would leave a corner on the wrong side (a vertex used twice by
                                         # earlier bridges has two corners, only one faces this hole)
            touch = (np.all(A == vp, axis=1) | np.all(Bp == vp, axis=1) |
                     np.all(A == mp, axis=1) | np.all(Bp == mp, axis=1))
            if np.any(_segments_cross(mp, vp, A, Bp) & ~touch):
                continue
            rel = A - vp                 # a vertex lying on the bridge (grid-aligned holes) blocks it too
            t = rel @ d
            on = ((np.abs(d[0] * rel[:, 1] - d[1] * rel[:, 0]) <= 1e-12 * span2) & (t > 0) & (t < d @ d)
                  & ~np.all(A == vp, axis=1) & ~np.all(A == mp, axis=1))
            if on.any():
                continue
            choice = int(ci)
            break
        rot = hole[m:] + hole[:m]
        poly = poly[:choice + 1] + rot + [mv, poly[choice]] + poly[choice + 1:]
    return poly


def loop_nesting(xy, loops: Sequence[np.ndarray], areas) -> Tuple[np.ndarray, np.ndarray]:
    """For closed 2D loops that do not cross: depth (how many loops surround each one) and
    parent (the smallest loop around it, -1 = none). Only loops whose bounding box holds
    a loop's probe point are tested exactly, so thousands of side-by-side loops stay fast."""
    nl = len(loops)
    depth = np.zeros(nl, dtype=np.int64)
    parent = np.full(nl, -1, dtype=np.int64)
    if nl < 2:
        return depth, parent
    aa = np.abs(np.asarray(areas, dtype=np.float64))
    lo = np.array([xy[lp].min(axis=0) for lp in loops])
    hi = np.array([xy[lp].max(axis=0) for lp in loops])
    probes = np.empty((nl, 2))
    for i, lp in enumerate(loops):
        pr = xy[lp].mean(axis=0) if aa[i] > 0 else xy[lp[0]]
        probes[i] = pr if point_in_polygon(pr, xy[lp]) else xy[lp[0]]
    best = np.full(nl, np.inf)
    step = max(1, 4_000_000 // nl)
    for s in range(0, nl, step):
        e = min(nl, s + step)
        px, py = probes[s:e, 0:1], probes[s:e, 1:2]
        cand = ((aa[None, :] > aa[s:e, None]) & (lo[None, :, 0] <= px) & (hi[None, :, 0] >= px)
                & (lo[None, :, 1] <= py) & (hi[None, :, 1] >= py))
        for i, j in zip(*np.nonzero(cand)):
            i, j = int(i) + s, int(j)
            if point_in_polygon(probes[i], xy[loops[j]]):
                depth[i] += 1
                if aa[j] < best[i]:
                    best[i], parent[i] = aa[j], j
    return depth, parent


def triangulate_planar_loops(points3d, loops: Sequence[np.ndarray], normal) -> np.ndarray:
    """Triangulate closed loops lying in one plane (outer boundaries and holes, any
    nesting). Triangles face along ``normal``. Returns (T,3) indices into points3d."""
    pts = np.asarray(points3d, dtype=np.float64)
    u, v = plane_basis(normal)
    xy = np.stack([pts @ u, pts @ v], axis=1)
    loops = [np.asarray(lp, dtype=np.int64) for lp in loops if len(lp) >= 3]
    if not loops:
        return np.zeros((0, 3), dtype=np.int64)
    areas = [polygon_area2d(xy[lp]) for lp in loops]
    depth, parent = loop_nesting(xy, loops, areas)
    holes_of: Dict[int, List[int]] = {}
    for hj in range(len(loops)):
        p = int(parent[hj])
        if depth[hj] % 2 == 1 and p >= 0 and depth[p] == depth[hj] - 1:
            holes_of.setdefault(p, []).append(hj)     # a hole belongs to the smallest outer around it
    tris = []
    outers = [i for i in range(len(loops)) if depth[i] % 2 == 0]
    for oi in outers:
        outer = loops[oi] if areas[oi] > 0 else loops[oi][::-1]
        holes = [list(loops[hj] if areas[hj] < 0 else loops[hj][::-1]) for hj in holes_of.get(oi, [])]
        poly = bridge_holes(xy, list(outer), holes) if holes else [int(x) for x in outer]
        poly = np.asarray(poly, dtype=np.int64)
        t = earclip(xy[poly])
        if len(t):
            tris.append(poly[t])
    if not tris:
        return np.zeros((0, 3), dtype=np.int64)
    return np.concatenate(tris, axis=0)


# ---------------------------------------------------------------- bone influences (chimera3d/rig.py)

# A rigged mesh's per-vertex bone influences: joints (N,4) uint16 and weights (N,4) float32. They go by index
# (take_vertices, concat_meshes, mesh_transformed) and never into VERT_ATTRS, whose arrays edits interpolate: a
# new vertex gets them from the nearest old one (rig.after) or loses the skeleton, with a note.
SKIN = ("joints", "weights")


def skin_attrs(mesh: Mesh) -> Dict[str, np.ndarray]:
    """The bone influences a mesh really has (both, one row of 4 per vertex), else {}."""
    j, w = getattr(mesh, "joints", None), getattr(mesh, "weights", None)
    if j is None or w is None or j.shape != (mesh.n_verts, 4) or w.shape != (mesh.n_verts, 4):
        return {}
    return {"joints": j, "weights": w}


def concat_skin(meshes: Sequence[Mesh]) -> Dict[str, np.ndarray]:
    """concat_meshes' bone influences: only when every part has them (rows as they are)."""
    have = [skin_attrs(m) for m in meshes]
    if not have or not all(have):
        return {}
    return {k: np.concatenate([h[k] for h in have], axis=0) for k in SKIN}


def merge_skin(mesh: Mesh, labels, k: int) -> Dict[str, np.ndarray]:
    """merge_vertex_groups' bone influences for k groups of vertices: a group whose vertices share one row keeps it
    exactly; any other gets the 4 joints with the most weight summed over its vertices, scaled to sum to 1."""
    sk = skin_attrs(mesh)
    if not sk or k <= 0:
        return {}
    labels = np.asarray(labels, dtype=np.int64)
    j, w = sk["joints"].astype(np.int64), sk["weights"].astype(np.float64)
    first = np.full(k, -1, dtype=np.int64)
    first[labels[::-1]] = np.arange(len(labels))[::-1]
    present = first >= 0
    lead = np.where(present, first, 0)[labels]
    same = (j == j[lead]).all(axis=1) & (w == w[lead]).all(axis=1)
    mixed = np.bincount(labels[~same], minlength=k) > 0
    out_j = np.zeros((k, 4), dtype=np.int64)
    out_w = np.zeros((k, 4), dtype=np.float64)
    out_w[:, 0] = 1.0
    out_j[present] = j[first[present]]
    out_w[present] = w[first[present]]
    rows = np.flatnonzero(mixed[labels])
    if len(rows):
        g = np.repeat(labels[rows], 4)
        jj, ww = j[rows].reshape(-1), w[rows].reshape(-1)
        nz = ww > 0
        span = int(jj.max()) + 1 if len(jj) else 1
        key, inv = np.unique(g[nz] * span + jj[nz], return_inverse=True)
        tot = np.bincount(inv.reshape(-1), weights=ww[nz])
        grp, jnt = key // span, key % span
        order = np.lexsort((-tot, grp))
        grp, jnt, tot = grp[order], jnt[order], tot[order]
        start = np.ones(len(grp), dtype=bool)
        start[1:] = grp[1:] != grp[:-1]
        rank = np.arange(len(grp)) - np.maximum.accumulate(np.where(start, np.arange(len(grp)), 0))
        top = rank < 4
        gm = np.flatnonzero(mixed)
        out_j[gm] = 0
        out_w[gm] = 0.0
        out_j[grp[top], rank[top]] = jnt[top]
        out_w[grp[top], rank[top]] = tot[top]
        s = out_w[gm].sum(axis=1)
        empty = ~(s > 0)
        out_w[gm[empty]] = (1.0, 0.0, 0.0, 0.0)
        s[empty] = 1.0
        out_w[gm] /= s[:, None]
    return {"joints": out_j.astype(np.uint16), "weights": out_w.astype(np.float32)}


# ---------------------------------------------------------------- base slabs (the floor a 3D generator leaves)

SLAB_THIN = 0.2          # a base slab is at most 20% of the height ...
SLAB_NARROW = 0.25       # ... what stands on it covers at most 25% of its cells ...
SLAB_FILL = 0.45         # ... and it fills at least 45% of the footprint box (a plate, a disc or a square turned
#                          45 degrees do; feet and legs do not)
SLAB_GRID = 32           # footprint cells along x and along y
SLAB_ZBINS = 256         # height bins
SLAB_SAMPLES = 20_000    # points spread over the faces (a low-poly slab is more than its 8 corners)


def surface_samples(points, faces, n: int = SLAB_SAMPLES, seed: int = 0) -> np.ndarray:
    """n points spread over the faces by area, (n,3) float64; (0,3) when the faces have no area. The seed is
    fixed, so a mesh gives the same points every time (the scene summary reads them, and the agent compares
    two summaries to spot a step that changed nothing). Faces with an index out of range or a NaN corner are
    skipped."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    f = as_faces(faces)
    if len(f) == 0 or len(p) == 0 or n <= 0:
        return np.zeros((0, 3))
    ok = ((f >= 0) & (f < len(p))).all(axis=1)
    if not ok.all():
        f = f[ok]
        if len(f) == 0:
            return np.zeros((0, 3))
    area = np.linalg.norm(face_cross(p, f), axis=1)
    area = np.where(np.isfinite(area), area, 0.0)
    cdf = np.cumsum(area)
    total = float(cdf[-1])
    if not (total > 0 and math.isfinite(total)):
        return np.zeros((0, 3))
    rng = np.random.default_rng(seed)
    fi = f[np.minimum(np.searchsorted(cdf, rng.random(n) * total, side="right"), len(f) - 1)]
    s = np.sqrt(rng.random(n))[:, None]
    r = rng.random(n)[:, None]
    return p[fi[:, 0]] * (1.0 - s) + p[fi[:, 1]] * (s * (1.0 - r)) + p[fi[:, 2]] * (s * r)


def base_slab(points, faces=None) -> Optional[Dict[str, float]]:
    """The base slab under a model, from its world points (z up), or None: a thin layer at its very bottom, much
    wider than what stands on it (the floor a 3D generator puts under a model; a pedestal or a round base reads
    the same). With faces, only the vertices they use are read, and points spread over the faces too.

    On an occupancy grid (SLAB_GRID x SLAB_GRID cells over the footprint, SLAB_ZBINS height bins): the lowest
    bin, in the bottom SLAB_THIN of the height, at and under which the points fill at least SLAB_FILL of the
    cells while everything over it covers at most SLAB_NARROW of what they fill. A flat sheet (no thickness, like
    a photo mesh's floor) is no slab. A shape whose upper 80% spreads over most of its footprint (nearly every
    shape without a slab) returns at once.

    Returns world metres: bottom, top (its top surface beside what stands on it), thickness, width and depth (its
    x/y size), margin (covers a rough top), plane (top + margin: a cut there leaves none of it), and rest_w,
    rest_d (the x/y size of what stands on it by area, 1st to 99th percentile, so a stray bit does not widen it)
    and rest_h (from the plane to the top)."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    keep = finite_mask(p)
    if faces is not None:                           # (vertices no face uses are junk: clean removes them)
        f = as_faces(faces)
        used = np.zeros(len(p), dtype=bool)
        used[f[((f >= 0) & (f < len(p))).all(axis=1)].reshape(-1)] = True
        keep &= used
    q = p if keep.all() else p[keep]
    if len(q) < 4:
        return None
    lo, hi = q.min(axis=0), q.max(axis=0)
    h = float(hi[2] - lo[2])
    w = hi[:2] - lo[:2]
    if not (math.isfinite(h) and h > 0 and np.isfinite(w).all() and w[0] > 0 and w[1] > 0):
        return None
    up = q[q[:, 2] > lo[2] + SLAB_THIN * h, :2]
    uw = up.max(axis=0) - up.min(axis=0)
    if uw[0] * uw[1] > 0.6 * w[0] * w[1]:              # the upper part is about as wide: no slab (the quick exit)
        return None
    nv = len(q)                                     # q[:nv]: the vertices, then points spread over the faces
    smp = surface_samples(p, faces) if faces is not None else np.zeros((0, 3))
    smp = smp[finite_mask(smp)]
    if len(smp):
        q = np.concatenate([q, smp])
    zb = np.clip(((q[:, 2] - lo[2]) * (SLAB_ZBINS / h)).astype(np.int64), 0, SLAB_ZBINS - 1)
    cxy = np.clip(((q[:, :2] - lo[:2]) * (SLAB_GRID / w)).astype(np.int64), 0, SLAB_GRID - 1)
    cell = cxy[:, 0] * SLAB_GRID + cxy[:, 1]
    occ = np.zeros((SLAB_ZBINS, SLAB_GRID * SLAB_GRID), dtype=bool)
    occ[zb, cell] = True
    above = np.logical_or.accumulate(occ[::-1], axis=0)[::-1]       # anything at or over each bin, per cell
    below = np.logical_or.accumulate(occ, axis=0)
    n_above, n_below = above.sum(axis=1), below.sum(axis=1)
    nb = int(SLAB_THIN * SLAB_ZBINS)
    ok = ((n_below[:nb] >= SLAB_FILL * SLAB_GRID ** 2) & (n_above[1:nb + 1] > 0)
          & (n_above[1:nb + 1] <= SLAB_NARROW * n_below[:nb]))
    if not ok.any():
        return None
    b = int(np.argmax(ok))
    slab = (zb <= b) & ~above[b + 1][cell]          # its points beside the cells of what stands on it
    if not slab.any():
        return None
    sc, sz = cell[slab], q[slab, 2]
    o = np.argsort(sc, kind="stable")
    tops = np.maximum.reduceat(sz[o], np.flatnonzero(np.r_[True, sc[o][1:] != sc[o][:-1]]))   # its top, per cell
    vz = q[:nv][slab[:nv], 2]                       # (a point on a face is never above its corners: exact)
    top = float(vz.max()) if len(vz) else float(tops.max())
    thick = top - float(lo[2])
    if not thick >= max(0.005 * h, 5e-4):
        return None
    near = tops[tops >= top - 0.3 * thick]          # (its side walls, and a cell no point on its top fell in, stay out)
    rough = float(near.std()) if len(near) > 1 else 0.0          # a rough or uneven top
    margin = max(0.002 * h, 2.0 * rough, 2e-4)
    plane = top + margin
    pts = smp if len(smp) else q                    # (by area: a dense part's many vertices do not weigh more)
    rest = pts[pts[:, 2] > plane + margin]
    if not len(rest):
        rest = q[q[:, 2] > plane + margin]
        if not len(rest):
            return None
    rlo, rhi = np.percentile(rest[:, :2], [1, 99], axis=0)
    sxy = q[slab, :2]
    size = sxy.max(axis=0) - sxy.min(axis=0)
    return {"bottom": float(lo[2]), "top": top, "thickness": thick, "width": float(size[0]),
            "depth": float(size[1]), "margin": margin, "plane": plane, "rest_w": float(rhi[0] - rlo[0]),
            "rest_d": float(rhi[1] - rlo[1]), "rest_h": float(hi[2]) - plane}


def slab_of(scene, o) -> Optional[Dict[str, float]]:
    """mesh_slab of an object (None for anything but a mesh with faces)."""
    m = getattr(o, "data", None)
    if getattr(o, "kind", None) != "mesh" or m is None or not len(m.faces):
        return None
    return mesh_slab(m, scene.world_matrix(o))


def mesh_slab(m: Mesh, world_matrix) -> Optional[Dict[str, float]]:
    """base_slab of a mesh placed by world_matrix, plus 'tris' (its faces at or under the slab's plane), or None.
    Kept on the Mesh (m._slab_memo) with the very positions and faces arrays it was found from and the matrix's
    bytes: ops give a mesh new arrays and never write into them, so while those are the same objects the answer is
    too, and the scene summary (read after every agent step) pays for it once. Returns a copy."""
    wm = np.asarray(world_matrix, dtype=np.float64)
    key = wm.tobytes()
    memo = getattr(m, "_slab_memo", None)
    if not (memo and memo[0] is m.positions and memo[1] is m.faces and memo[2] == key):
        memo = (m.positions, m.faces, key, _mesh_slab(m.positions, m.faces, wm))
        m._slab_memo = memo
    return None if memo[3] is None else dict(memo[3])


def _mesh_slab(positions, faces, wm: np.ndarray) -> Optional[Dict[str, float]]:
    if not len(faces):
        return None
    with np.errstate(all="ignore"):
        p = np.asarray(positions, dtype=np.float64).reshape(-1, 3) @ wm[:3, :3].T + wm[:3, 3]
        s = base_slab(p, faces)
        if s is None:
            return None
        f = as_faces(faces)
        f = f[((f >= 0) & (f < len(p))).all(axis=1)]
        s["tris"] = int((p[f, 2] <= s["plane"]).all(axis=1).sum())
    return s


def length_words(t: float) -> str:
    """A length the way a model reads it best: under 1 cm in mm ('4 mm'), under 1 m in whole cm ('3 cm'), else
    metres ('1.2 m')."""
    t = float(t)
    if abs(t) < 0.01:
        return f"{t * 1000:.2g} mm"
    cm = round(t * 100)
    if abs(cm) < 100:
        return f"{cm} cm"
    return f"{round(t, 2):.3g} m" if abs(t) < 1000 else f"{t:,.0f} m"       # (0.999 -> '1 m')


def slab_words(s: Dict[str, float]) -> str:
    """'a 3 cm slab 1.99x1.99m' (thickness, then its x/y size)."""
    return f"a {length_words(s['thickness'])} slab {s['width']:.2f}x{s['depth']:.2f}m"

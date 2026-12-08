"""Fonts, glyph outlines and 3D text meshes (fontTools + numpy).

Per glyph: draw it with a fontTools pen that flattens quadratic and cubic curves
adaptively -> clean the polylines -> merge them with the nonzero winding rule (fonts
such as Inter draw many letters as overlapping strokes, so a nesting test alone gives
wrong holes) -> group the boundary loops into outlines with holes -> ear-clip the caps
-> extrude (front cap, back cap, side walls, optional 45-degree chamfer). All of that
happens in font units and is cached per glyph. Layout adds advances, GPOS/kern
kerning and letter spacing, then scales so the cap height equals the requested size.

Text stands upright in the XZ plane facing -Y (readable from a front camera), is
extruded toward +Y, and has its lowest point at z=0.
"""
from __future__ import annotations

import json
import logging
import math
import os
import sys
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geom import polygon_area, triangulate_polygon
from .scene import C3DError, Mesh

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")
BUILTIN = {"regular": "Inter-Regular.ttf", "bold": "Inter-Bold.ttf", "black": "Inter-Black.ttf"}
FONT_SYNONYMS = {
    "regular": "regular", "normal": "regular", "book": "regular", "plain": "regular", "roman": "regular",
    "light": "regular", "thin": "regular", "inter": "regular", "text": "regular", "default": "bold",
    "bold": "bold", "semibold": "bold", "medium": "bold", "demibold": "bold", "strong": "bold",
    "black": "black", "heavy": "black", "extrabold": "black", "ultrabold": "black", "ultra": "black",
    "fat": "black", "thick": "black",
}
FONT_EXTS = (".ttf", ".otf", ".ttc", ".otc", ".woff", ".woff2")
FLATTEN_TOL = 0.0025       # curve flattening tolerance, fraction of the cap height
SMOOTH_ANGLE = 40.0        # side-wall corners sharper than this get a hard edge
MAX_CHARS = 400

# fontTools logs harmless warnings for some system fonts ("'created' timestamp seems very
# low", "extra bytes in post.stringData"); they would end up in model-facing output.
_FT_LOG = logging.getLogger("fontTools")
if _FT_LOG.level == logging.NOTSET:
    _FT_LOG.setLevel(logging.ERROR)


def _norm(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


# --------------------------------------------------------------------------
# finding fonts
# --------------------------------------------------------------------------

def _font_dirs() -> List[str]:
    home = os.path.expanduser("~")
    if sys.platform == "darwin":
        return ["/System/Library/Fonts", "/Library/Fonts", os.path.join(home, "Library", "Fonts")]
    if os.name == "nt":
        windir = os.environ.get("WINDIR", r"C:\Windows")
        local = os.environ.get("LOCALAPPDATA", "")
        return [os.path.join(windir, "Fonts"), os.path.join(local, "Microsoft", "Windows", "Fonts")]
    return ["/usr/share/fonts", "/usr/local/share/fonts", os.path.join(home, ".fonts"),
            os.path.join(home, ".local", "share", "fonts")]


def _font_files(limit: int = 6000) -> List[str]:
    out, seen = [], set()
    for d in _font_dirs():
        if not d or not os.path.isdir(d):
            continue
        for root, _dirs, files in os.walk(d):
            for f in sorted(files):
                if f.lower().endswith(FONT_EXTS) and not f.startswith("._"):
                    p = os.path.join(root, f)
                    if p not in seen:
                        seen.add(p)
                        out.append(p)
            if len(out) >= limit:
                return out
    return out


def _index_path() -> Optional[str]:
    try:
        from .config import cache_dir
        return os.path.join(cache_dir(), "font_index.json")
    except Exception:
        return None


def _font_index(files: List[str]) -> List[dict]:
    """Name-table index of system fonts (family, style, full name per face), cached on disk."""
    stamp = {f: int(os.path.getmtime(f)) for f in files if os.path.exists(f)}
    ipath = _index_path()
    if ipath and os.path.exists(ipath):
        try:
            with open(ipath, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
            if doc.get("stamp") == stamp:
                return doc.get("entries", [])
        except (OSError, ValueError):
            pass
    from fontTools.ttLib import TTCollection, TTFont
    entries = []
    for f in files:
        try:
            if f.lower().endswith((".ttc", ".otc")):
                faces = TTCollection(f, lazy=True).fonts
            else:
                faces = [TTFont(f, lazy=True)]
            for i, tt in enumerate(faces):
                nm = tt["name"]
                fam = nm.getDebugName(16) or nm.getDebugName(1) or ""
                sty = nm.getDebugName(17) or nm.getDebugName(2) or ""
                full = nm.getDebugName(4) or f"{fam} {sty}"
                entries.append({"path": f, "n": i, "family": fam, "style": sty, "full": full})
        except Exception:
            continue
    if ipath:
        try:
            with open(ipath, "w", encoding="utf-8") as fh:
                json.dump({"stamp": stamp, "entries": entries}, fh)
        except OSError:
            pass
    return entries


def _style_rank(style: str) -> int:
    """Which face of a family a bare family name means: regular first, never the thinnest."""
    s = _norm(style)
    pref = ("regular", "book", "roman", "normal", "", "medium")
    if s in pref:
        return pref.index(s)
    if len(s) == 2 and s[0] == "w" and s[1].isdigit():       # Japanese weights W0-W9 (W3 = body text)
        return 10 + abs(int(s[1]) - 3)
    odd = ("italic", "oblique", "thin", "hairline", "light", "condensed", "narrow", "compressed")
    return 30 + sum(10 for w in odd if w in s)


def find_system_font(name: str) -> Optional[Tuple[str, int, str]]:
    """Find an installed font by file name or by its family / full name. -> (path, face, label)."""
    key = _norm(name)
    if not key:
        return None
    files = _font_files()
    stems = [(_norm(os.path.splitext(os.path.basename(f))[0]), f) for f in files]
    for s, f in stems:
        if s == key:
            return f, 0, os.path.splitext(os.path.basename(f))[0]
    entries = _font_index(files)
    for e in entries:
        if _norm(e["full"]) == key or _norm(e["family"] + e["style"]) == key:
            return e["path"], int(e["n"]), e["full"]
    fam = [e for e in entries if _norm(e["family"]) == key]
    if fam:
        fam.sort(key=lambda e: (_style_rank(e["style"]), len(e["full"])))
        return fam[0]["path"], int(fam[0]["n"]), fam[0]["full"]
    pref_files = sorted((len(s), f) for s, f in stems if s.startswith(key))
    if pref_files:
        f = pref_files[0][1]
        return f, 0, os.path.splitext(os.path.basename(f))[0]
    pref_e = sorted((len(e["full"]), i) for i, e in enumerate(entries) if _norm(e["full"]).startswith(key))
    if pref_e:
        e = entries[pref_e[0][1]]
        return e["path"], int(e["n"]), e["full"]
    return None


def resolve_font(spec: Optional[str]) -> Tuple[str, int, str, str]:
    """'bold' | 'regular' | 'black' | a font file | a system font name -> (path, face, label, note).
    Unknown fonts fall back to Inter Bold with a note instead of failing."""
    raw = (spec or "bold").strip().strip("'\"")
    key = _norm(raw)
    key2 = key[5:] if key.startswith("inter") and len(key) > 5 else key
    if key2 in FONT_SYNONYMS:
        w = FONT_SYNONYMS[key2]
        return os.path.join(FONT_DIR, BUILTIN[w]), 0, f"Inter {w.title()}", ""
    path = os.path.abspath(os.path.expanduser(raw))
    if os.path.isfile(path):
        return path, 0, os.path.basename(path), ""
    looks_like_file = raw.lower().endswith(FONT_EXTS) or "/" in raw or "\\" in raw
    hit = None if looks_like_file else find_system_font(raw)
    if hit:
        return hit[0], hit[1], hit[2], ""
    bold = os.path.join(FONT_DIR, BUILTIN["bold"])
    what = "font file" if looks_like_file else "font"
    shown = os.path.basename(raw) if looks_like_file else raw
    return bold, 0, "Inter Bold", f"{what} '{shown}' not found, used Inter Bold"


# --------------------------------------------------------------------------
# outlines: pen, cleaning, nonzero union, regions
# --------------------------------------------------------------------------

try:
    from fontTools.pens.basePen import BasePen
except Exception:  # pragma: no cover - fontTools missing
    BasePen = object  # type: ignore


class FlattenPen(BasePen):  # type: ignore[misc,valid-type]
    """Collects closed polylines; curves are split into as many straight pieces as the
    tolerance needs (bound from the control polygon's second differences)."""

    def __init__(self, glyphset, tol: float):
        super().__init__(glyphset)
        self.tol = max(float(tol), 1e-9)
        self.loops: List[np.ndarray] = []
        self._cur: List[Tuple[float, float]] = []

    def _flush(self):
        if len(self._cur) >= 3:
            self.loops.append(np.asarray(self._cur, dtype=np.float64))
        self._cur = []

    def _moveTo(self, pt):
        self._flush()
        self._cur = [(float(pt[0]), float(pt[1]))]

    def _lineTo(self, pt):
        self._cur.append((float(pt[0]), float(pt[1])))

    def _qCurveToOne(self, p1, p2):
        p0 = np.asarray(self._cur[-1] if self._cur else self._getCurrentPoint(), dtype=np.float64)
        p1 = np.asarray(p1, dtype=np.float64)
        p2 = np.asarray(p2, dtype=np.float64)
        dd = float(np.hypot(*(p0 - 2 * p1 + p2)))
        n = int(min(64, max(1, math.ceil(math.sqrt(dd / (4.0 * self.tol))))))
        t = (np.arange(1, n + 1) / n)[:, None]
        pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t * t * p2
        self._cur.extend(map(tuple, pts.tolist()))

    def _curveToOne(self, p1, p2, p3):
        p0 = np.asarray(self._cur[-1] if self._cur else self._getCurrentPoint(), dtype=np.float64)
        p1, p2, p3 = (np.asarray(p, dtype=np.float64) for p in (p1, p2, p3))
        dd = max(float(np.hypot(*(p0 - 2 * p1 + p2))), float(np.hypot(*(p1 - 2 * p2 + p3))))
        n = int(min(64, max(1, math.ceil(math.sqrt(3.0 * dd / (4.0 * self.tol))))))
        t = (np.arange(1, n + 1) / n)[:, None]
        mt = 1 - t
        pts = mt ** 3 * p0 + 3 * mt * mt * t * p1 + 3 * mt * t * t * p2 + t ** 3 * p3
        self._cur.extend(map(tuple, pts.tolist()))

    def _closePath(self):
        self._flush()

    def _endPath(self):
        self._flush()


def clean_loop(p, eps: float) -> Optional[np.ndarray]:
    """Remove repeated points, collinear points and spikes from a closed polyline."""
    p = np.asarray(p, dtype=np.float64).reshape(-1, 2)
    for _ in range(64):
        if len(p) < 3:
            return None
        nxt = np.roll(p, -1, axis=0)
        same = np.hypot(*(nxt - p).T) <= eps
        if same.any():
            p = p[~same]
            continue
        prv = np.roll(p, 1, axis=0)
        d1, d2 = p - prv, nxt - p
        cr = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        base = np.hypot(*(nxt - prv).T)
        dist = np.abs(cr) / np.maximum(base, 1e-30)
        dot = (d1 * d2).sum(1)
        drop = (dist <= eps) | ((dot < 0) & (np.abs(cr) <= eps * np.maximum(np.hypot(*d1.T), np.hypot(*d2.T))))
        if not drop.any():
            break
        drop &= ~np.roll(drop, 1)          # never two neighbours in one pass
        p = p[~drop]
    if len(p) < 3 or abs(polygon_area(p)) <= eps * eps:
        return None
    return p


def _winding(px, py, A, B) -> np.ndarray:
    """Winding numbers of points (px, py) for the closed edge soup A->B (chunked)."""
    out = np.zeros(len(px), dtype=np.int64)
    ax, ay, bx, by = A[:, 0][None], A[:, 1][None], B[:, 0][None], B[:, 1][None]
    step = max(1, 2_000_000 // max(1, len(A)))
    for s in range(0, len(px), step):
        x = px[s:s + step, None]
        y = py[s:s + step, None]
        side = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
        up = (ay <= y) & (by > y) & (side > 0)
        dn = (ay > y) & (by <= y) & (side < 0)
        out[s:s + step] = up.sum(1) - dn.sum(1)
    return out


def _pairs_bbox(A, B, eps):
    """Index pairs (i<j) of edges whose bounding boxes overlap."""
    lo = np.minimum(A, B) - eps
    hi = np.maximum(A, B) + eps
    E = len(A)
    I, J = [], []
    step = max(1, 4_000_000 // max(1, E))
    for s in range(0, E, step):
        e = min(E, s + step)
        ov = (lo[s:e, None, 0] <= hi[None, :, 0]) & (hi[s:e, None, 0] >= lo[None, :, 0]) & \
             (lo[s:e, None, 1] <= hi[None, :, 1]) & (hi[s:e, None, 1] >= lo[None, :, 1])
        ii, jj = np.nonzero(ov)
        ii = ii + s
        k = jj > ii
        I.append(ii[k])
        J.append(jj[k])
    return np.concatenate(I), np.concatenate(J)


def nonzero_union(loops: Sequence[np.ndarray], eps: float) -> Optional[List[np.ndarray]]:
    """Boundary of the region where the loops' winding number is nonzero (the fill rule
    TrueType and CFF use). Handles overlapping and self-intersecting contours. Returns loops
    with the filled side on the left (outer boundaries CCW, holes CW), or None if the
    boundary could not be traced (caller falls back to the raw contours)."""
    loops = [np.asarray(l, dtype=np.float64) for l in loops if l is not None and len(l) >= 3]
    if not loops:
        return []
    A = np.concatenate(loops)
    B = np.concatenate([np.roll(l, -1, axis=0) for l in loops])
    E = len(A)
    D = B - A
    Ln = np.hypot(D[:, 0], D[:, 1])
    # ---- 1. split edges where they cross / touch / overlap ---------------------------------
    si, sj = _pairs_bbox(A, B, eps)
    sp_e, sp_t, sp_p = [], [], []
    if len(si):
        di, dj = D[si], D[sj]
        r = A[sj] - A[si]
        den = di[:, 0] * dj[:, 1] - di[:, 1] * dj[:, 0]
        Li, Lj = Ln[si], Ln[sj]
        ti_tol, tj_tol = eps / Li, eps / Lj
        nonpar = np.abs(den) > 1e-12 * Li * Lj
        dsafe = np.where(nonpar, den, 1.0)
        t = (r[:, 0] * dj[:, 1] - r[:, 1] * dj[:, 0]) / dsafe
        u = (r[:, 0] * di[:, 1] - r[:, 1] * di[:, 0]) / dsafe
        hit = nonpar & (t >= -ti_tol) & (t <= 1 + ti_tol) & (u >= -tj_tol) & (u <= 1 + tj_tol)
        if hit.any():
            h = np.nonzero(hit)[0]
            th, uh = t[h], u[h]
            X = A[si[h]] + th[:, None] * di[h]
            # snap to existing endpoints so shared points stay identical
            for cond, src in ((np.abs(uh - 1) <= tj_tol[h], B[sj[h]]), (np.abs(uh) <= tj_tol[h], A[sj[h]]),
                              (np.abs(th - 1) <= ti_tol[h], B[si[h]]), (np.abs(th) <= ti_tol[h], A[si[h]])):
                X[cond] = src[cond]
            ki = (th > ti_tol[h]) & (th < 1 - ti_tol[h])
            kj = (uh > tj_tol[h]) & (uh < 1 - tj_tol[h])
            sp_e += [si[h][ki], sj[h][kj]]
            sp_t += [th[ki], uh[kj]]
            sp_p += [X[ki], X[kj]]
        # collinear overlaps: split each edge at the other's endpoints
        col = ~nonpar & (np.abs(r[:, 0] * di[:, 1] - r[:, 1] * di[:, 0]) <= eps * Li)
        if col.any():
            c = np.nonzero(col)[0]
            ei, ej = si[c], sj[c]
            for e_on, e_from in ((ei, ej), (ej, ei)):
                for pts in (A[e_from], B[e_from]):
                    tt = ((pts - A[e_on]) * D[e_on]).sum(1) / (Ln[e_on] ** 2)
                    tol_t = eps / Ln[e_on]
                    k = (tt > tol_t) & (tt < 1 - tol_t)
                    sp_e.append(e_on[k])
                    sp_t.append(tt[k])
                    sp_p.append(pts[k])
    if sp_e:
        se = np.concatenate([np.arange(E), np.arange(E)] + sp_e)
        st = np.concatenate([np.zeros(E), np.ones(E)] + sp_t)
        sp = np.concatenate([A, B] + sp_p)
    else:
        se = np.concatenate([np.arange(E), np.arange(E)])
        st = np.concatenate([np.zeros(E), np.ones(E)])
        sp = np.concatenate([A, B])
    order = np.lexsort((st, se))
    se, sp = se[order], sp[order]
    same = se[:-1] == se[1:]
    pa, pb = sp[:-1][same], sp[1:][same]
    # ---- 2. weld points, unique undirected segments -----------------------------------------
    allp = np.concatenate([pa, pb])
    q = np.floor(allp / eps + 0.5).astype(np.int64)
    uq, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    VV = allp[first]
    n = len(pa)
    ia, ib = inv[:n], inv[n:]
    keep = ia != ib
    ia, ib = ia[keep], ib[keep]
    if len(ia) == 0:
        return []
    lo, hi = np.minimum(ia, ib), np.maximum(ia, ib)
    _, ui = np.unique(lo * len(VV) + hi, return_index=True)
    ia, ib = ia[ui], ib[ui]
    # ---- 3. keep segments with filled on exactly one side, filled side on the left ----------
    d = VV[ib] - VV[ia]
    dl = np.hypot(d[:, 0], d[:, 1])
    nl = np.stack([-d[:, 1], d[:, 0]], axis=1) / np.maximum(dl, 1e-300)[:, None]
    mid = (VV[ia] + VV[ib]) / 2.0
    delta = np.minimum(eps * 50.0, 0.1 * dl)[:, None]
    smp = np.concatenate([mid + delta * nl, mid - delta * nl])
    w = _winding(smp[:, 0], smp[:, 1], A, B)
    S = len(ia)
    wl, wr = w[:S] != 0, w[S:] != 0
    bnd = wl != wr
    sa = np.where(wl, ia, ib)[bnd]
    sb = np.where(wl, ib, ia)[bnd]
    if len(sa) == 0:
        return []
    # ---- 4. link into loops (at a junction take the sharpest clockwise turn) ---------------
    outgoing: Dict[int, List[int]] = {}
    for s_, v in enumerate(sa.tolist()):
        outgoing.setdefault(v, []).append(s_)
    used = np.zeros(len(sa), dtype=bool)
    sa_l, sb_l = sa.tolist(), sb.tolist()
    VX, VY = VV[:, 0].tolist(), VV[:, 1].tolist()
    result: List[np.ndarray] = []
    for s0 in range(len(sa_l)):
        if used[s0]:
            continue
        used[s0] = True
        start = sa_l[s0]
        loop = [start]
        cur = s0
        for _ in range(len(sa_l) + 1):
            v = sb_l[cur]
            cands = [t_ for t_ in outgoing.get(v, ()) if not used[t_]]
            if v == start:
                cands.append(s0)
            if not cands:
                return None
            if len(cands) == 1:
                nxt = cands[0]
            else:
                u0 = sa_l[cur]
                ref = math.atan2(VY[u0] - VY[v], VX[u0] - VX[v])
                best, nxt = 10.0, cands[0]
                for t_ in cands:
                    w_ = sb_l[t_]
                    ang = (ref - math.atan2(VY[w_] - VY[v], VX[w_] - VX[v])) % (2 * math.pi)
                    if ang <= 1e-12:
                        ang = 2 * math.pi
                    if ang < best:
                        best, nxt = ang, t_
            if nxt == s0:
                break
            used[nxt] = True
            loop.append(v)
            cur = nxt
        else:
            return None
        pts = clean_loop(VV[loop], eps)
        if pts is not None:
            result.append(pts)
    return result


def _point_in(px: float, py: float, loop: np.ndarray) -> bool:
    x, y = loop[:, 0], loop[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    c = ((y > py) != (y2 > py)) & (px < (x2 - x) * (py - y) / np.where(y2 != y, y2 - y, 1.0) + x)
    return bool(int(c.sum()) % 2)


def group_regions(loops: Sequence[np.ndarray], eps: float) -> List[List[np.ndarray]]:
    """[outer CCW, hole CW, ...] per filled outline. Holes go to the smallest outer holding them."""
    areas = [polygon_area(l) for l in loops]
    outers = [i for i, a in enumerate(areas) if a > 0]
    regions = {i: [loops[i]] for i in outers}
    for i, a in enumerate(areas):
        if a >= 0:
            continue
        h = loops[i]
        d = h[1] - h[0]
        ln = math.hypot(d[0], d[1]) or 1.0
        dl = min(eps * 50.0, 0.1 * ln)
        px = (h[0][0] + h[1][0]) / 2 - d[1] / ln * dl
        py = (h[0][1] + h[1][1]) / 2 + d[0] / ln * dl
        best = None
        for o in outers:
            if (best is None or areas[o] < areas[best]) and _point_in(px, py, loops[o]):
                best = o
        if best is not None:
            regions[best].append(h)
    return [regions[i] for i in sorted(outers, key=lambda k: -areas[k])]


def _depth_parity_loops(loops: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Fallback when the union fails: orient by nesting depth (even = outer, odd = hole)."""
    out = []
    for i, l in enumerate(loops):
        depth = sum(1 for j, o in enumerate(loops) if j != i and _point_in(l[0][0], l[0][1], o))
        a = polygon_area(l)
        want_ccw = depth % 2 == 0
        out.append(l if (a > 0) == want_ccw else l[::-1].copy())
    return out


# --------------------------------------------------------------------------
# bevel insets and extrusion
# --------------------------------------------------------------------------

def _edge_normals(Q: np.ndarray) -> np.ndarray:
    d = np.roll(Q, -1, axis=0) - Q
    ln = np.hypot(d[:, 0], d[:, 1])
    ln[ln == 0] = 1.0
    d /= ln[:, None]
    return np.stack([d[:, 1], -d[:, 0]], axis=1)       # outward = right of travel (filled is left)


def _inset(Q: np.ndarray, b: float, limit: float = 3.0) -> np.ndarray:
    """Move a loop toward its filled side by b (miter offset, miter length capped)."""
    n_out = _edge_normals(Q)
    nl = -n_out
    npv = np.roll(nl, 1, axis=0)
    den = 1.0 + (npv * nl).sum(1)
    m = np.where(den[:, None] > 1e-6, (npv + nl) / np.maximum(den, 1e-6)[:, None], nl)
    ml = np.hypot(m[:, 0], m[:, 1])
    m *= np.minimum(1.0, limit / np.maximum(ml, 1e-12))[:, None]
    return Q + b * m


def _segments_cross(P1, P2, Q1, Q2, skip_adjacent: bool, tol: float) -> bool:
    """Any proper crossing between segment sets P1->P2 and Q1->Q2 (bbox-pruned, vectorized)."""
    A = np.concatenate([P1, Q1])
    B = np.concatenate([P2, Q2])
    nP = len(P1)
    si, sj = _pairs_bbox(A, B, 0.0)
    if skip_adjacent:
        k = (si < nP) & (sj < nP)
        n = nP
        adj = (np.abs(si - sj) == 1) | ((si == 0) & (sj == n - 1))
        k &= ~adj
    else:
        k = (si < nP) & (sj >= nP)
    si, sj = si[k], sj[k]
    if len(si) == 0:
        return False

    def orient(a, b, c):
        return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    a1, a2, b1, b2 = A[si], B[si], A[sj], B[sj]
    o1, o2 = orient(a1, a2, b1), orient(a1, a2, b2)
    o3, o4 = orient(b1, b2, a1), orient(b1, b2, a2)
    hit = (((o1 > tol) & (o2 < -tol)) | ((o1 < -tol) & (o2 > tol))) & \
          (((o3 > tol) & (o4 < -tol)) | ((o3 < -tol) & (o4 > tol)))
    return bool(hit.any())


def _chunks(n_rows: int, n_cols: int, budget: int = 1_000_000):
    """Row ranges so that rows x cols stays under budget (keeps pairwise arrays small)."""
    step = max(1, budget // max(1, n_cols))
    for s in range(0, n_rows, step):
        yield s, min(n_rows, s + step)


def _points_in(P: np.ndarray, loop: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon for many points (vectorized, chunked)."""
    x, y = loop[:, 0][None, :], loop[:, 1][None, :]
    x2, y2 = np.roll(loop[:, 0], -1)[None, :], np.roll(loop[:, 1], -1)[None, :]
    dy = np.where(y2 != y, y2 - y, 1.0)
    out = np.zeros(len(P), dtype=bool)
    for a, b in _chunks(len(P), len(loop)):
        px, py = P[a:b, 0][:, None], P[a:b, 1][:, None]
        c = ((y > py) != (y2 > py)) & (px < (x2 - x) * (py - y) / dy + x)
        out[a:b] = (c.sum(axis=1) % 2) == 1
    return out


def _vertex_edge_gap(P: np.ndarray, loop: np.ndarray) -> np.ndarray:
    """For each point, its distance to the nearest edge of loop. -> (len(P),)"""
    A = loop
    D = np.roll(loop, -1, axis=0) - A
    L2 = np.maximum((D * D).sum(1), 1e-300)
    out = np.empty(len(P))
    for a, b in _chunks(len(P), len(loop)):
        Q = P[a:b]
        t = np.clip(((Q[:, None, :] - A[None]) * D[None]).sum(2) / L2[None], 0.0, 1.0)
        proj = A[None] + t[:, :, None] * D[None]
        out[a:b] = np.sqrt(((Q[:, None, :] - proj) ** 2).sum(2)).min(axis=1)
    return out


def _loops_clash(caps: List[np.ndarray], i: int, j: int, tol: float, gap: float = 0.0) -> bool:
    """Do two cap loops of one outline overlap or come closer than gap? (loop 0 is the outer)"""
    Ci, Cj = caps[i], caps[j]
    if _segments_cross(Ci, np.roll(Ci, -1, axis=0), Cj, np.roll(Cj, -1, axis=0), False, tol):
        return True
    if gap > 0 and (_vertex_edge_gap(Cj, Ci).min() < gap or _vertex_edge_gap(Ci, Cj).min() < gap):
        return True                                     # touching: the material between them is gone
    if i == 0:
        return bool((~_points_in(Cj, Ci)).any())        # a hole must stay inside the outer
    return bool(_points_in(Cj, Ci).any() or _points_in(Ci, Cj).any())


def split_touching(region: List[np.ndarray], eps: float) -> List[np.ndarray]:
    """Insert into each loop the vertices of other loops that lie on its edges (touch points),
    so walls and caps are split at the same places (keeps the extrusion watertight)."""
    if len(region) < 2:
        return region
    out = []
    for i, L in enumerate(region):
        others = np.concatenate([r for k, r in enumerate(region) if k != i])
        A = L
        D = np.roll(L, -1, axis=0) - A
        L2 = np.maximum((D * D).sum(1), 1e-300)
        tt = (eps / np.sqrt(L2))[None]
        ins: Dict[int, list] = {}
        for a, b in _chunks(len(others), len(L)):
            Q = others[a:b]
            t = ((Q[:, None, :] - A[None]) * D[None]).sum(2) / L2[None]
            proj = A[None] + t[:, :, None] * D[None]
            dist = np.abs(Q[:, None, :] - proj).max(axis=2)
            hit = (dist <= eps) & (t > tt) & (t < 1 - tt)
            for p_, e_ in zip(*(x.tolist() for x in np.nonzero(hit))):
                ins.setdefault(e_, []).append((float(t[p_, e_]), Q[p_]))
        if not ins:
            out.append(L)
            continue
        pts = []
        for e_ in range(len(L)):
            pts.append(L[e_])
            for _t, q in sorted(ins.get(e_, []), key=lambda z: z[0]):
                if np.abs(q - pts[-1]).max() > eps:
                    pts.append(q)
        out.append(np.asarray(pts))
    return out


def caps_valid(caps: List[np.ndarray], T: np.ndarray) -> bool:
    """The cap triangulation covers exactly the outline: no flipped triangles, exact area."""
    if len(T) == 0:
        return False
    V = np.concatenate(caps)
    a = V[T]
    ta = 0.5 * ((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) -
                (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0]))
    want = polygon_area(caps[0]) + sum(polygon_area(h) for h in caps[1:])
    if want <= 0:
        return False
    return bool((ta >= -1e-9 * want).all() and abs(ta.sum() - want) <= 1e-6 * want)


def _inset_ok(Q: np.ndarray, I: np.ndarray, tol: float) -> bool:
    d0 = np.roll(Q, -1, axis=0) - Q
    d1 = np.roll(I, -1, axis=0) - I
    if ((d0 * d1).sum(1) <= 0).any():
        return False                    # an edge collapsed or flipped: stroke thinner than the bevel
    if polygon_area(I) * polygon_area(Q) <= 0:
        return False
    return not _segments_cross(I, np.roll(I, -1, axis=0), I[:0], I[:0], True, tol)


def bevel_insets(region: List[np.ndarray], b: float, tol: float):
    """Per-loop cap outline and bevel size. A loop whose inset would self-intersect (or hit
    another loop of the outline) tries half the bevel, then none."""
    caps, bev = [], []
    for Q in region:
        got = None
        for bb in (b, b / 2.0):
            if bb <= 0:
                break
            I = _inset(Q, bb)
            if _inset_ok(Q, I, tol):
                got = (I, bb)
                break
        if got is None:
            caps.append(Q)
            bev.append(0.0)
        else:
            caps.append(got[0])
            bev.append(got[1])
    for _ in range(4):                  # loops of one outline must not run into each other
        bad = set()
        for i in range(len(caps)):
            for j in range(i + 1, len(caps)):
                if (bev[i] > 0 or bev[j] > 0) and _loops_clash(caps, i, j, tol, 0.1 * max(bev[i], bev[j])):
                    bad.update(k for k in (i, j) if bev[k] > 0)
        if not bad:
            break
        for k in bad:
            nb = bev[k] / 2.0 if bev[k] > b / 8.0 else 0.0
            I = _inset(region[k], nb) if nb > 0 else region[k]
            if nb > 0 and not _inset_ok(region[k], I, tol):
                nb, I = 0.0, region[k]
            caps[k], bev[k] = I, nb
    return caps, bev


def _wall_columns(Q: np.ndarray, smooth_cos: float):
    """Columns for one loop's side walls: corners sharper than the smoothing angle get two
    columns (hard edge), others one (smooth). Returns (col_vertex, col_normal2d, e_start, e_end)."""
    n = len(Q)
    N = _edge_normals(Q)
    Np = np.roll(N, 1, axis=0)
    smooth = (Np * N).sum(1) > smooth_cos
    ncol = np.where(smooth, 1, 2)
    start = np.concatenate([[0], np.cumsum(ncol)[:-1]])
    in_col = start
    out_col = start + (~smooth).astype(np.int64)
    C = int(ncol.sum())
    col_v = np.repeat(np.arange(n), ncol)
    avg = Np + N
    al = np.hypot(avg[:, 0], avg[:, 1])
    avg = np.where(al[:, None] > 1e-9, avg / np.maximum(al, 1e-12)[:, None], N)
    col_n = np.empty((C, 2))
    col_n[in_col] = np.where(smooth[:, None], avg, Np)
    col_n[out_col] = np.where(smooth[:, None], avg, N)
    return col_v, col_n, out_col, np.roll(in_col, -1)


def extrude_region(region: List[np.ndarray], caps: List[np.ndarray], bev: List[float], depth: float,
                   smooth_cos: float, T: Optional[np.ndarray] = None):
    """Solid for one outline (font units). Returns positions (x, y=depth axis, z), normals, faces.
    Front cap at y=0 faces -Y, back cap at y=depth faces +Y."""
    P, N, F = [], [], []
    count = 0

    def add(pos, nrm, faces):
        nonlocal count
        P.append(pos)
        N.append(nrm)
        F.append(faces + count)
        count += len(pos)

    cap2d = np.concatenate(caps)
    if T is None:
        T = triangulate_polygon(caps[0], caps[1:])
    T = np.asarray(T, dtype=np.int64)
    nv = len(cap2d)
    zeros = np.zeros(nv)
    add(np.stack([cap2d[:, 0], zeros, cap2d[:, 1]], 1), np.tile([0.0, -1.0, 0.0], (nv, 1)), T)
    if depth <= 0:
        return np.concatenate(P), np.concatenate(N), np.concatenate(F)
    add(np.stack([cap2d[:, 0], np.full(nv, depth), cap2d[:, 1]], 1), np.tile([0.0, 1.0, 0.0], (nv, 1)),
        T[:, [0, 2, 1]])
    for Q, I, b in zip(region, caps, bev):
        col_v, col_n, es, ee = _wall_columns(Q, smooth_cos)
        C = len(col_v)
        if b > 0:
            strips = [(I, 0.0, Q, b, -1.0), (Q, b, Q, depth - b, 0.0), (Q, depth - b, I, depth, 1.0)]
        else:
            strips = [(Q, 0.0, Q, depth, 0.0)]
        for R0, y0, R1, y1, ny in strips:
            p0 = R0[col_v]
            p1 = R1[col_v]
            pos = np.concatenate([np.stack([p0[:, 0], np.full(C, y0), p0[:, 1]], 1),
                                  np.stack([p1[:, 0], np.full(C, y1), p1[:, 1]], 1)])
            nrm = np.stack([col_n[:, 0], np.full(C, ny), col_n[:, 1]], 1)
            nrm = nrm / np.linalg.norm(nrm, axis=1, keepdims=True)
            nrm = np.concatenate([nrm, nrm])
            fi, fj, bi, bj = es, ee, es + C, ee + C
            faces = np.concatenate([np.stack([fi, bj, fj], 1), np.stack([fi, bi, bj], 1)])
            add(pos, nrm, faces)
    return np.concatenate(P), np.concatenate(N), np.concatenate(F)


# --------------------------------------------------------------------------
# fonts: metrics, kerning, glyph cache
# --------------------------------------------------------------------------

class _Kerner:
    """Pair kerning from GPOS 'kern' lookups (PairPos format 1 and 2, extensions) or 'kern'."""

    def __init__(self, tt):
        self.lookups: List[list] = []
        self.legacy: Dict[Tuple[str, str], int] = {}
        self.cache: Dict[Tuple[str, str], float] = {}
        try:
            self._read_gpos(tt)
        except Exception:
            self.lookups = []
        if not self.lookups and "kern" in tt:
            try:
                for st in tt["kern"].kernTables:
                    if getattr(st, "kernTable", None):
                        self.legacy.update(st.kernTable)
            except Exception:
                self.legacy = {}

    def _read_gpos(self, tt):
        if "GPOS" not in tt:
            return
        g = tt["GPOS"].table
        if not g.FeatureList or not g.LookupList:
            return
        idx = set()
        for fr in g.FeatureList.FeatureRecord:
            if fr.FeatureTag == "kern":
                idx.update(fr.Feature.LookupListIndex)
        for li in sorted(idx):
            lk = g.LookupList.Lookup[li]
            subs = []
            for st in lk.SubTable:
                typ = lk.LookupType
                if typ == 9:
                    typ = st.ExtensionLookupType
                    st = st.ExtSubTable
                if typ != 2:
                    continue
                cov = st.Coverage.glyphs
                if st.Format == 1:
                    pairs = {}
                    for g1, ps in zip(cov, st.PairSet):
                        d = {}
                        for rec in ps.PairValueRecord:
                            v = getattr(rec, "Value1", None)
                            xa = getattr(v, "XAdvance", 0) if v is not None else 0
                            d[rec.SecondGlyph] = xa or 0
                        pairs[g1] = d
                    subs.append(("f1", pairs))
                elif st.Format == 2:
                    cd1 = st.ClassDef1.classDefs if st.ClassDef1 else {}
                    cd2 = st.ClassDef2.classDefs if st.ClassDef2 else {}
                    mat = []
                    for c1 in st.Class1Record:
                        row = []
                        for c2 in c1.Class2Record:
                            v = getattr(c2, "Value1", None)
                            row.append((getattr(v, "XAdvance", 0) or 0) if v is not None else 0)
                        mat.append(row)
                    subs.append(("f2", (set(cov), cd1, cd2, mat)))
            if subs:
                self.lookups.append(subs)

    def __call__(self, left: str, right: str) -> float:
        key = (left, right)
        if key in self.cache:
            return self.cache[key]
        total = 0.0
        for subs in self.lookups:
            for kind, data in subs:
                if kind == "f1":
                    d = data.get(left)
                    if d is not None and right in d:
                        total += d[right]
                        break
                else:
                    cov, cd1, cd2, mat = data
                    if left in cov:
                        c1, c2 = cd1.get(left, 0), cd2.get(right, 0)
                        if c1 < len(mat) and c2 < len(mat[c1]):
                            total += mat[c1][c2]
                        break
        if not self.lookups and self.legacy:
            total += self.legacy.get(key, 0)
        self.cache[key] = float(total)
        return float(total)


class FontData:
    """A loaded font plus per-glyph caches (outlines and extruded solids, in font units)."""

    def __init__(self, path: str, number: int = 0, label: str = ""):
        from fontTools.ttLib import TTFont
        try:
            self.tt = TTFont(path, fontNumber=number, lazy=None)
            self.glyphset = self.tt.getGlyphSet()
            self.cmap = self.tt.getBestCmap() or {}
        except Exception as e:
            raise C3DError(f"cannot read font {os.path.basename(path)} ({type(e).__name__}). "
                           "Use --font bold, regular or black")
        self.path, self.number = path, number
        self.label = label or os.path.basename(path)
        self.upm = float(self.tt["head"].unitsPerEm or 1000)
        os2 = self.tt["OS/2"] if "OS/2" in self.tt else None
        cap = float(getattr(os2, "sCapHeight", 0) or 0) if os2 is not None else 0.0
        if cap <= 0:
            cap = self._ink_top("H") or 0.7 * self.upm
        self.cap = cap
        hh = self.tt["hhea"] if "hhea" in self.tt else None
        asc = float(getattr(hh, "ascent", 0) or 0) if hh is not None else 0.0
        desc = float(getattr(hh, "descent", 0) or 0) if hh is not None else 0.0
        gap = float(getattr(hh, "lineGap", 0) or 0) if hh is not None else 0.0
        self.line_height = (asc - desc + gap) if asc - desc > 0 else 1.2 * self.upm
        self.hmtx = self.tt["hmtx"].metrics if "hmtx" in self.tt else {}
        self.kern = _Kerner(self.tt)
        self.eps = self.upm * 2e-7
        self.tol = FLATTEN_TOL * self.cap
        self._regions: Dict[str, list] = {}
        self._solids: Dict[tuple, tuple] = {}

    def _ink_top(self, ch: str) -> float:
        gn = self.cmap.get(ord(ch))
        if not gn:
            return 0.0
        pen = FlattenPen(self.glyphset, self.upm * 0.002)
        self.glyphset[gn].draw(pen)
        return max((float(l[:, 1].max()) for l in pen.loops), default=0.0)

    def glyph(self, ch: str) -> Optional[str]:
        return self.cmap.get(ord(ch))

    def advance(self, gn: str) -> float:
        m = self.hmtx.get(gn)
        if m is not None:
            return float(m[0])
        try:
            return float(self.glyphset[gn].width)
        except Exception:
            return 0.5 * self.upm

    def regions(self, gn: str) -> List[List[np.ndarray]]:
        """Filled outlines of a glyph: [[outer CCW, hole CW, ...], ...] (font units)."""
        if gn in self._regions:
            return self._regions[gn]
        pen = FlattenPen(self.glyphset, self.tol)
        try:
            self.glyphset[gn].draw(pen)
        except Exception:
            pen.loops = []
        raw = [c for c in (clean_loop(l, self.eps) for l in pen.loops) if c is not None]
        loops = nonzero_union(raw, self.eps) if raw else []
        if loops is None:
            loops = _depth_parity_loops(raw)
        regs = [split_touching(r, self.eps * 10.0) for r in group_regions(loops, self.eps)]
        self._regions[gn] = regs
        return regs

    def bounds(self, gn: str) -> Optional[Tuple[float, float, float, float]]:
        regs = self.regions(gn)
        if not regs:
            return None
        allp = np.concatenate([l for r in regs for l in r])
        return float(allp[:, 0].min()), float(allp[:, 1].min()), float(allp[:, 0].max()), float(allp[:, 1].max())

    def solid(self, gn: str, depth_u: float, bevel_u: float):
        """(positions, normals, faces, n_bevel_reduced) for one glyph, font units."""
        key = (gn, round(depth_u, 3), round(bevel_u, 3))
        if key in self._solids:
            return self._solids[key]
        regs = self.regions(gn)
        P, N, F, reduced = [], [], [], 0
        count = 0
        smooth_cos = math.cos(math.radians(SMOOTH_ANGLE))
        tol = 1e-12 * self.upm * self.upm
        for reg in regs:
            tries = [bevel_u, bevel_u / 2.0, bevel_u / 4.0, 0.0] if (bevel_u > 0 and depth_u > 0) else [0.0]
            for bb in tries:
                if bb > 0:
                    caps, bev = bevel_insets(reg, bb, tol)
                else:
                    caps, bev = list(reg), [0.0] * len(reg)
                T = triangulate_polygon(caps[0], caps[1:])
                if bb == 0 or caps_valid(caps, T):
                    break
            if bevel_u > 0 and depth_u > 0:
                reduced += sum(1 for b in bev if b < bevel_u - 1e-9)
            p, n, f = extrude_region(reg, caps, bev, depth_u, smooth_cos, T)
            P.append(p)
            N.append(n)
            F.append(f + count)
            count += len(p)
        if P:
            out = (np.concatenate(P), np.concatenate(N), np.concatenate(F), reduced)
        else:
            out = (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), 0)
        if len(self._solids) > 4000:
            self._solids.clear()
        self._solids[key] = out
        return out


_FONTS: Dict[Tuple[str, int], FontData] = {}


def load_font(spec: Optional[str] = "bold") -> Tuple[FontData, str]:
    """-> (FontData, note). The note is '' or says which font was used instead."""
    try:
        import fontTools  # noqa: F401
    except ImportError:
        raise C3DError("3D text needs the fontTools package: pip install fonttools brotli")
    path, number, label, note = resolve_font(spec)
    key = (path, number)
    if key not in _FONTS:
        try:
            _FONTS[key] = FontData(path, number, label)
        except C3DError:
            if path.startswith(FONT_DIR):
                raise
            bold = os.path.join(FONT_DIR, BUILTIN["bold"])
            shown = os.path.basename(str(spec)) if ("/" in str(spec) or "\\" in str(spec)) else spec
            note = f"could not read font '{shown}', used Inter Bold"
            key = (bold, 0)
            if key not in _FONTS:
                _FONTS[key] = FontData(bold, 0, "Inter Bold")
    return _FONTS[key], note


# --------------------------------------------------------------------------
# layout
# --------------------------------------------------------------------------

def split_lines(text: str) -> List[str]:
    """Lines split on '|', a real newline or a typed backslash-n."""
    t = unicodedata.normalize("NFC", str(text))
    t = t.replace("\r\n", "\n").replace("\\n", "\n").replace("|", "\n").replace("\t", "    ")
    lines = [ln.strip() for ln in t.split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return lines


def build_text(words: str, font: FontData, size: float = 1.0, depth: float = 0.2, bevel: float = 0.0,
               align: str = "center", spacing: float = 0.0):
    """Lay out and extrude text. Returns (Mesh, info). The mesh is in metres with the anchor
    at the origin: x=0 is the centre / left / right edge (per align), the front face is y=0,
    the lowest point is z=0. Letters face -Y and are extruded toward +Y."""
    lines = split_lines(words)
    if not lines or not any(ln.strip() for ln in lines):
        raise C3DError("text needs some words. example: text HELLO")
    scale = float(size) / font.cap
    depth_u = max(0.0, float(depth)) / scale
    bevel_u = max(0.0, float(bevel)) / scale
    space_u = float(spacing) * font.cap
    skipped: List[str] = []
    swapped: List[str] = []
    placed = []                    # (glyph, x, baseline_y, line)
    n_chars = 0
    for li, line in enumerate(lines):
        x = 0.0
        prev = None
        for ch in line:
            if n_chars >= MAX_CHARS:
                break
            n_chars += 1
            gn = font.glyph(ch)
            if gn is None and ch.isspace():
                gn = font.glyph(" ")
                if gn is None:
                    x += 0.25 * font.upm
                    continue
            if gn is None:
                base = unicodedata.normalize("NFKD", ch)
                base = "".join(c for c in base if not unicodedata.combining(c))
                gn = font.glyph(base[0]) if base else None
                if gn is not None:
                    swapped.append(ch)
            if gn is None:
                skipped.append(ch)
                continue
            if prev is not None:
                x += font.kern(prev, gn) + space_u
            placed.append((gn, x, -li * font.line_height, li))
            x += font.advance(gn)
            prev = gn
    # per-line ink extents -> alignment shift
    line_lo = [math.inf] * len(lines)
    line_hi = [-math.inf] * len(lines)
    for gn, x, _y, li in placed:
        b = font.bounds(gn)
        if b is not None:
            line_lo[li] = min(line_lo[li], x + b[0])
            line_hi[li] = max(line_hi[li], x + b[2])
    shift = []
    for li in range(len(lines)):
        lo, hi = line_lo[li], line_hi[li]
        if not math.isfinite(lo):
            shift.append(0.0)
        elif align == "left":
            shift.append(-lo)
        elif align == "right":
            shift.append(-hi)
        else:
            shift.append(-(lo + hi) / 2.0)
    P, N, F = [], [], []
    count = 0
    reduced = 0
    glyphs = 0
    for gn, x, y, li in placed:
        p, n, f, red = font.solid(gn, depth_u, bevel_u)
        if len(p) == 0:
            continue
        glyphs += 1
        reduced += red
        P.append(p + np.array([x + shift[li], 0.0, y]))
        N.append(n)
        F.append(f + count)
        count += len(p)
    if not P:
        missing = "".join(dict.fromkeys(skipped))[:20]
        hint = f" (not in the font: {missing})" if missing else ""
        raise C3DError(f"nothing to draw{hint}. Use letters, digits or punctuation, or another --font")
    pos = np.concatenate(P) * scale
    nrm = np.concatenate(N)
    faces = np.concatenate(F)
    pos[:, 2] -= pos[:, 2].min()
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    ext = np.maximum(hi - lo, 1e-9)
    uv = np.stack([(pos[:, 0] - lo[0]) / ext[0], (pos[:, 2] - lo[2]) / ext[2]], axis=1)
    mesh = Mesh(positions=pos, faces=faces, normals=nrm, uvs=uv, smooth=True)
    info = {"lines": len(lines), "glyphs": glyphs, "chars": n_chars, "skipped": "".join(dict.fromkeys(skipped)),
            "swapped": "".join(dict.fromkeys(swapped)), "bevel_reduced": reduced,
            "width": float(hi[0] - lo[0]), "height": float(hi[2] - lo[2]), "depth": float(hi[1] - lo[1]),
            "truncated": n_chars >= MAX_CHARS and sum(len(ln) for ln in lines) > MAX_CHARS,
            "font": font.label}
    return mesh, info


def glyph_hole_count(font: FontData, ch: str) -> int:
    """Number of holes (counters) in a character's filled outlines, e.g. O 1, B 2, 8 2."""
    gn = font.glyph(ch)
    if gn is None:
        return 0
    return sum(len(r) - 1 for r in font.regions(gn))

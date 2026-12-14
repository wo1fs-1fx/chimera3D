"""Mesh editing commands (they change Mesh data in local space).

merge normals smooth subdivide fill-holes clean solidify cut noise mirror

Per-vertex colours, uvs and normals and per-face materials stay aligned
whenever vertices merge or faces drop. Distances given in metres are world
sizes; they are turned into the object's local units with its scale.
Topology is read on the welded surface (vertices at the same spot count as
one), so UV seams are neither holes nor cracks.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .. import mesh_utils as mu
from ..registry import Arg, C3DError, Result, command
from ..scene import Mesh, Obj, Scene
from .transform import is_all, num, resolve, safe_name, vec, world_bounds, world_scale

MESH_ARG = Arg("obj", "obj", "mesh name, or all", kinds=("mesh",))
MAX_TRIS = 2_000_000
MERGE_MAX_COLLAPSE = 0.5      # merge refuses a distance that would collapse more than half the surface
OPEN_CLOSED = 0.1             # normals: an open part whose holes are under ~10% of its area counts as closed
SPECK_TRIS = 0.001            # clean: a speck has under 0.1% of the triangles ...
SPECK_SIZE = 0.01             # ... and is under 1% of the mesh's size (bounding-box diagonal)


def meshes(scene: Scene, obj, verb: str) -> List[Obj]:
    return resolve(scene, obj, allow=("mesh",), all_kinds=("mesh",), verb=verb)


def _who(objs: List[Obj], obj) -> str:
    if is_all(obj) and len(objs) != 1:
        return f"all ({len(objs)} meshes)"
    return objs[0].name


def _tris(n: int) -> str:
    return f"{n:,} tri" + ("" if n == 1 else "s")


# ============================================================== merge

@command("merge", group="mesh", summary="weld vertices closer than distance (auto)",
         args=[MESH_ARG, Arg("distance", "float", "metres; 0 = exact duplicates only; left out = auto (tiny)", default=None),
               Arg("seams", "bool", "also weld across UV seams (textures may smear)", default=False, flag=True)],
         example="merge rock", aliases=["weld"])
@mu.quiet
def merge_cmd(scene: Scene, obj, distance=None, seams=False):
    objs = meshes(scene, obj, "merge")
    before = after = dropped = seam_kept = 0
    used_d: List[float] = []
    notes = []
    approx = False
    done = []
    for o in objs:
        m = o.data
        if m.n_verts == 0:
            continue
        diag = mu.bbox_diag(m.positions)
        s = world_scale(scene, o)
        if distance is None:
            d = 1e-5 * diag             # duplicates and float-level cracks only
        else:
            d = float(distance) / s if math.isfinite(float(distance)) else 0.0
            if d < 0:
                d = 0.0
                notes.append("negative distance -> 0")
            if diag > 0 and d > 0.05 * diag:
                d = 0.05 * diag
                notes.append("capped at 5% of the size")
        new, info = mu.weld(m, d, keep_uv_seams=not seams)
        nf, gone = m.n_faces, int(info["faces_dropped"])
        lost = float(info.get("area_lost", 0.0))
        if nf and gone and (lost > MERGE_MAX_COLLAPSE or (new.n_faces == 0 and lost > 0)):
            # welding is for duplicates and cracks: at this distance it would eat the model itself
            raise C3DError(f"merge {o.name}: welding within {num(d * s)}m would collapse {gone:,} of {nf:,} triangles "
                           f"({100.0 * lost:.0f}% of the surface), so nothing was changed: the distance is as big "
                           f"as its edges. leave it out to weld duplicates only: merge {o.name}")
        before += m.n_verts
        after += new.n_verts
        dropped += gone
        seam_kept += info["seam_kept"]
        approx = approx or bool(info["approx"])
        used_d.append(d * s)
        done.append((o, m, new))
    for o, m, new in done:                    # (every object checked before any changes)
        if new is not m:
            mu.refresh_normals(new, new.normals)
            o.data = new
    who = _who(objs, obj)
    dtxt = num(max(used_d)) if used_d else "0"
    if before == 0:
        return Result(f"merge {who}: no vertices", changed=False)
    welded = before - after
    if welded == 0 and seam_kept and not seams:
        msg = (f"merge {who}: nothing welded; {seam_kept:,} verts within {dtxt}m sit on uv seams (kept so the "
               f"texture stays right; add --seams to weld them)")
        if notes:
            msg += " (" + "; ".join(sorted(set(notes))) + ")"
        return Result(msg, data={"verts": before, "welded": 0, "seam_kept": seam_kept}, changed=False)
    if welded == 0:
        # (no 'try a bigger distance': past the duplicates a bigger distance only collapses real triangles)
        msg = f"merge {who}: nothing to weld, no two vertices within {dtxt}m ({before:,} verts)"
        if distance is None:
            msg += "; it is already welded"
        if notes:
            msg += " (" + "; ".join(sorted(set(notes))) + ")"
        return Result(msg, data={"verts": before, "welded": 0}, changed=False)
    msg = f"merge {who}: {before:,} -> {after:,} verts ({welded:,} welded within {dtxt}m)"
    extra = []
    if dropped:
        extra.append(f"{dropped:,} collapsed faces removed")
    if seam_kept and not seams:
        extra.append(f"{seam_kept:,} uv-seam verts kept (--seams welds them)")
    if approx:
        extra.append("grid approximation")
    extra += sorted(set(notes))
    if extra:
        msg += "; " + "; ".join(extra)
    return Result(msg, data={"verts_before": before, "verts_after": after, "welded": welded,
                             "faces_dropped": dropped, "distance": float(dtxt)})


# ============================================================== normals

def orient_faces(positions, faces) -> Tuple[np.ndarray, Dict[str, int]]:
    """Consistent winding over each connected surface (edge adjacency on the welded
    surface), then outward per part: by signed volume for closed parts (and open ones whose
    holes are small: their faces nearly cancel out, |sum of face areas as vectors| under
    OPEN_CLOSED of the area) when clearly curved, else by keeping the winding most of the
    part's area already has. An open sheet (a photo depth mesh: floor and walls facing the
    camera, a plane, a bowl) has no outside to find: its own facing is kept.
    Info: flipped (faces), parts, turned_out (parts turned by volume), open_kept (open parts
    that kept the winding they had)."""
    f = mu.as_faces(faces)
    nf = len(f)
    info = {"flipped": 0, "parts": 0, "turned_out": 0, "open_kept": 0}
    if nf == 0:
        return f, info
    p = np.asarray(positions, dtype=np.float64)
    ids, u = mu.topo_ids(p)
    ed = mu.Edges(ids[f], u)
    h1, h2 = ed.manifold_pairs()
    same = (ed.a[h1] == ed.a[h2]).astype(np.int8)        # same direction = inconsistent pair
    root, par = mu.union_find_parity(nf, h1 // 3, h2 // 3, same)
    flip = par.astype(bool)
    _, comp = np.unique(root, return_inverse=True)
    comp = comp.reshape(-1)
    k = int(comp.max()) + 1
    g = f.copy()
    g[flip] = g[flip][:, [0, 2, 1]]
    fc = mu.face_cross(p, g)
    fc[~mu.finite_mask(fc)] = 0.0
    area2 = np.linalg.norm(fc, axis=1)
    cen = p[g].mean(axis=1)
    cen[~mu.finite_mask(cen)] = 0.0
    a_k = np.bincount(comp, weights=area2, minlength=k)
    safe = np.where(a_k > 0, a_k, 1.0)
    c_k = np.stack([np.bincount(comp, weights=cen[:, c] * area2, minlength=k) for c in range(3)], 1) / safe[:, None]
    vol = np.bincount(comp, weights=np.einsum("ij,ij->i", cen - c_k[comp], fc), minlength=k) / 6.0
    area = a_k / 2.0
    # a closed part's volume sign is right however thin it is (a 1 mm sheet modelled as a box);
    # an open part needs a clearly curved shape before its 'volume' means anything
    eoh = ed.edge_of_he                                 # (an edge used by 1 or 3+ faces leaves the part open)
    cnt_he = ed.count[np.maximum(eoh, 0)] if len(ed.count) else np.zeros(len(eoh), dtype=np.int64)
    open_face = ((eoh < 0) | (cnt_he != 2)).reshape(-1, 3).any(axis=1)
    is_open = np.bincount(comp, weights=open_face, minlength=k) > 0
    # how open: the face vectors of a closed surface cancel out; a sheet's add up (an L of floor and wall
    # seen by a camera: ~0.7). Only a nearly closed part has an outside to turn toward.
    vsum = np.stack([np.bincount(comp, weights=fc[:, c], minlength=k) for c in range(3)], 1)
    openness = np.linalg.norm(vsum, axis=1) / safe
    many = np.bincount(comp, minlength=k) >= 8          # (two faces folded onto each other also cancel out)
    closed_ish = ~is_open | ((openness < OPEN_CLOSED) & many)
    clear = closed_ish & (np.abs(vol) > np.where(is_open, 0.002, 1e-9) * area * np.sqrt(np.maximum(area, 0.0)))
    turn = clear & (vol < 0)
    # ambiguous (open or flat) parts: keep the winding most of their area already had
    flipped_area = np.bincount(comp, weights=area2 * flip, minlength=k)
    keep_majority = ~clear & (flipped_area > a_k / 2.0)
    invert = turn | keep_majority
    final = flip ^ invert[comp]
    out = f.copy()
    out[final] = out[final][:, [0, 2, 1]]
    info["flipped"] = int(final.sum())
    info["parts"] = k
    info["turned_out"] = int(turn.sum())
    info["open_kept"] = int((is_open & ~clear & (a_k > 0)).sum())
    return out, info


@command("normals", group="mesh", summary="fix normals: recalc, flip, smooth or flat",
         args=[MESH_ARG, Arg("mode", "choice", "recalc = consistent and outward", default="recalc",
                             choices=["recalc", "flip", "smooth", "flat"])],
         example="normals rock", aliases=["recalc-normals"])
@mu.quiet
def normals_cmd(scene: Scene, obj, mode="recalc"):
    objs = meshes(scene, obj, "normals")
    who = _who(objs, obj)
    total_f = flipped = parts = turned = open_kept = 0
    had_normals = False
    for o in objs:
        m = o.data
        if m.n_faces == 0:
            continue
        total_f += m.n_faces
        had_normals = had_normals or m.normals is not None
        if mode == "recalc":
            g, info = orient_faces(m.positions, m.faces)
            m.faces = g.astype(np.int32)
            flipped += info["flipped"]
            parts += info["parts"]
            turned += info["turned_out"]
            open_kept += info["open_kept"]
            if m.normals is not None:          # stored normals follow; none stay none (computed on demand)
                mu.refresh_normals(m, m.normals)   # (old normals only tell hard edges from smooth ones)
        elif mode == "flip":
            m.faces = np.ascontiguousarray(m.faces[:, [0, 2, 1]])
            if m.normals is not None and len(m.normals) == m.n_verts:
                m.normals = -m.normals
        elif mode == "smooth":
            m.smooth = True
            ids, _ = mu.topo_ids(m.positions)
            m.normals = mu.vertex_normals(m.positions, m.faces, ids)
        else:
            m.smooth = False
            m.normals = None
    if total_f == 0:
        return Result(f"normals {who}: no triangles", changed=False)
    if mode == "recalc":
        ps = f"{parts:,} part{'s' if parts != 1 else ''}"
        way = "consistent" if open_kept else "consistent and outward"
        if flipped == 0:
            msg = f"normals {who}: already {way} ({_tris(total_f)}, {ps})"
        else:
            msg = f"normals {who}: recalc flipped {flipped:,} of {total_f:,} faces; {way} now ({ps})"
        if open_kept == parts:
            n0 = objs[0].name if len(objs) == 1 else "all"
            msg += f". an open surface has no inside: it keeps the side it faces (to turn it: normals {n0} flip)"
        elif open_kept:
            msg += (f". {open_kept:,} open surface{'s' if open_kept != 1 else ''} (no inside) "
                    f"{'keep the side they face' if open_kept != 1 else 'keeps the side it faces'}")
        return Result(msg, data={"flipped": flipped, "faces": total_f, "parts": parts, "open_kept": open_kept},
                      changed=bool(flipped or had_normals))
    words = {"flip": "flipped (inside out)", "smooth": "smooth shading", "flat": "flat shading"}
    return Result(f"normals {who}: {words[mode]} ({_tris(total_f)})", data={"faces": total_f})


# ============================================================== smooth (Taubin)

def taubin(positions, faces, iterations: int, lam: float = 0.6307, mu_: float = -0.6732) -> Tuple[np.ndarray, int]:
    """Taubin lambda/mu smoothing (Taubin 1995 values, pass band 0.1) on the welded surface;
    open and non-manifold edges stay put.
    Returns (new positions, pinned vertex count)."""
    p = np.asarray(positions, dtype=np.float64)
    f = mu.as_faces(faces)
    ids, u = mu.topo_ids(p)
    ed = mu.Edges(ids[f], u)
    e = ed.edges
    if len(e) == 0:
        return p.copy(), 0
    a, b = e[:, 0], e[:, 1]
    P = p[mu.first_index(ids, u)].copy()
    deg = (np.bincount(a, minlength=u) + np.bincount(b, minlength=u)).astype(np.float64)
    pinned = np.zeros(u, dtype=bool)
    pinned[e[ed.count != 2].reshape(-1)] = True
    free = ~pinned & (deg > 0) & mu.finite_mask(P)
    # neighbours with NaN would poison the average: drop those edges
    good = mu.finite_mask(P)
    ok = good[a] & good[b]
    a, b = a[ok], b[ok]
    deg = (np.bincount(a, minlength=u) + np.bincount(b, minlength=u)).astype(np.float64)
    free &= deg > 0
    inv = 1.0 / np.where(deg > 0, deg, 1.0)
    fi = np.flatnonzero(free)
    for _ in range(int(iterations)):
        for w in (lam, mu_):
            for c in range(3):
                col = P[:, c]
                nsum = np.bincount(a, weights=col[b], minlength=u) + np.bincount(b, weights=col[a], minlength=u)
                lap = nsum * inv - col
                col[fi] += w * lap[fi]
    return P[ids], int(pinned[ids].sum())


@command("smooth", group="mesh", summary="smooth the surface without shrinking it",
         args=[MESH_ARG, Arg("iterations", "int", "passes, more = smoother (1-100)", default=10)],
         example="smooth rock 10", aliases=["relax"])
@mu.quiet
def smooth_cmd(scene: Scene, obj, iterations=10):
    objs = meshes(scene, obj, "smooth")
    it = int(iterations)
    note = None
    if it < 1 or it > 100:
        it = min(max(it, 1), 100)
        note = "iterations clamped to 1..100"
    moved, verts, pinned, diag_sum = 0.0, 0, 0, 0.0
    for o in objs:
        m = o.data
        if m.n_faces == 0:
            continue
        old = m.positions.astype(np.float64)
        newp, pin = taubin(old, m.faces, it)
        d = np.linalg.norm(newp - old, axis=1)
        moved += float(np.nansum(d))
        verts += m.n_verts
        pinned += pin
        diag_sum += mu.bbox_diag(old) * m.n_verts
        old_n = m.normals
        m.positions = newp.astype(np.float32)
        mu.refresh_normals(m, old_n)
    who = _who(objs, obj)
    if verts == 0:
        return Result(f"smooth {who}: no triangles", changed=False)
    avg = moved / verts
    rel = 100.0 * moved / diag_sum if diag_sum > 0 else 0.0
    msg = f"smooth {who}: {it} pass{'es' if it != 1 else ''}, verts moved {num(rel)}% of the size on average ({num(avg)}m)"
    extra = [x for x in (f"{pinned:,} edge verts pinned" if pinned else None, note) if x]
    if extra:
        msg += "; " + "; ".join(extra)
    return Result(msg, data={"iterations": it, "avg_move": avg, "pinned": pinned})


# ============================================================== subdivide

def _loop_beta(n: np.ndarray) -> np.ndarray:
    n = np.maximum(n, 1.0)
    return (5.0 / 8.0 - (3.0 / 8.0 + 0.25 * np.cos(2 * np.pi / n)) ** 2) / n


def _loop_positions(pos: np.ndarray, faces: np.ndarray, fe_raw: np.ndarray, n_raw_edges: int,
                    raw_edges: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Loop subdivision positions computed on the welded surface; returns (even (N,3), odd (E,3))."""
    ids, u = mu.topo_ids(pos)
    tf = ids[faces]
    ted = mu.Edges(tf, u)
    tfe = ted.edge_of_he.reshape(-1, 3)
    P = pos[mu.first_index(ids, u)]
    te = ted.edges
    ne = len(te)
    a, b = te[:, 0], te[:, 1]
    crease = ted.count != 2
    deg = (np.bincount(a, minlength=u) + np.bincount(b, minlength=u)).astype(np.float64)
    ca, cb = a[crease], b[crease]
    bdeg = np.bincount(ca, minlength=u) + np.bincount(cb, minlength=u)
    nsum = np.empty((u, 3))
    bsum = np.empty((u, 3))
    for c in range(3):
        nsum[:, c] = np.bincount(a, weights=P[b, c], minlength=u) + np.bincount(b, weights=P[a, c], minlength=u)
        bsum[:, c] = np.bincount(ca, weights=P[cb, c], minlength=u) + np.bincount(cb, weights=P[ca, c], minlength=u)
    beta = _loop_beta(deg)[:, None]
    interior = (1.0 - deg[:, None] * beta) * P + beta * nsum
    boundary = 0.75 * P + 0.125 * bsum
    even = np.where((bdeg == 0)[:, None], interior, np.where((bdeg == 2)[:, None], boundary, P))
    even[deg == 0] = P[deg == 0]
    opp = np.zeros((ne, 3))
    for k in range(3):
        e = tfe[:, k]
        ok = e >= 0
        ov = tf[ok, (k + 2) % 3]
        for c in range(3):
            opp[:, c] += np.bincount(e[ok], weights=P[ov, c], minlength=ne)
    mid = 0.5 * (P[a] + P[b])
    odd_t = np.where(crease[:, None], mid, 0.375 * (P[a] + P[b]) + 0.125 * opp)
    tmap = np.full(n_raw_edges, -1, dtype=np.int64)
    tmap[fe_raw.reshape(-1)] = tfe.reshape(-1)
    odd = 0.5 * (pos[raw_edges[:, 0]] + pos[raw_edges[:, 1]])
    has = tmap >= 0
    odd[has] = odd_t[tmap[has]]
    return even[ids], odd


def subdivide_once(m: Mesh, smooth: bool) -> Mesh:
    f = mu.as_faces(m.faces)
    rep = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
    if rep.any():
        m = mu.keep_faces(m, ~rep)
        f = mu.as_faces(m.faces)
    n = m.n_verts
    ed = mu.Edges(f, n)
    fe = ed.edge_of_he.reshape(-1, 3)
    ea, eb = ed.edges[:, 0], ed.edges[:, 1]
    pos = m.positions.astype(np.float64)
    if smooth:
        even, odd = _loop_positions(pos, f, fe, ed.n_edges, ed.edges)
    else:
        even, odd = pos, 0.5 * (pos[ea] + pos[eb])
    attrs = {}
    for name, arr in mu.vertex_attrs(m).items():
        arr = arr.astype(np.float64)
        mid = 0.5 * (arr[ea] + arr[eb])
        if name == "normals":
            ln = np.linalg.norm(mid, axis=1, keepdims=True)
            mid = mid / np.where(ln > 0, ln, 1.0)
        attrs[name] = np.concatenate([arr, mid])
    m01, m12, m20 = n + fe[:, 0], n + fe[:, 1], n + fe[:, 2]
    v0, v1, v2 = f[:, 0], f[:, 1], f[:, 2]
    faces = np.concatenate([np.stack([v0, m01, m20], 1), np.stack([v1, m12, m01], 1),
                            np.stack([v2, m20, m12], 1), np.stack([m01, m12, m20], 1)])
    fm = mu.face_mats(m)
    out = mu.make_mesh(m, np.concatenate([even, odd]), faces, attrs, None if fm is None else np.tile(fm, 4))
    if smooth and out.normals is not None:
        mu.refresh_normals(out, out.normals)
    return out


@command("subdivide", group="mesh", summary="split each triangle in 4 (--smooth rounds it off)",
         args=[MESH_ARG, Arg("levels", "int", "how many times (1-4)", default=1),
               Arg("smooth", "bool", "Loop subdivision: round the shape", default=False, flag=True)],
         example="subdivide rock 2 --smooth", aliases=["subdiv"])
@mu.quiet
def subdivide_cmd(scene: Scene, obj, levels=1, smooth=False):
    objs = meshes(scene, obj, "subdivide")
    req = int(levels)
    want = min(max(req, 1), 4)
    tot_b = tot_a = 0
    did = 0
    total = sum(o.data.n_faces for o in objs)          # the limit is for everything this makes together
    lv = want
    while lv > 0 and total * 4 ** lv > MAX_TRIS:
        lv -= 1
    if lv == 0 and total:
        who0 = objs[0].name if len(objs) == 1 else f"all ({len(objs)} meshes)"
        raise C3DError(f"subdivide {who0}: {total:,} tris x4 = {total * 4:,} is over the {MAX_TRIS // 1_000_000}M limit. "
                       f"Decimate first, like: decimate {objs[0].name} 0.25")
    capped = lv < want
    for o in objs:
        m = o.data
        nf = m.n_faces
        if nf == 0:
            continue
        for _ in range(lv):
            m = subdivide_once(m, smooth)
        o.data = m
        tot_b += nf
        tot_a += m.n_faces
        did = max(did, lv)
    who = _who(objs, obj)
    if tot_b == 0:
        return Result(f"subdivide {who}: no triangles", changed=False)
    msg = f"subdivide {who}: {did} level{'s' if did != 1 else ''}{' smooth' if smooth else ''}, {tot_b:,} -> {tot_a:,} tris"
    why = [w for w in ("4 is the most" if req > 4 else None,
                       f"more would pass {MAX_TRIS // 1_000_000}M tris" if capped else None) if w]
    if why:
        msg += f" (asked {req}: {'; '.join(why)})"
    elif req < 1:
        msg += f" (asked {req}: did 1)"
    return Result(msg, data={"before": tot_b, "after": tot_a, "levels": did})


# ============================================================== fill holes

def fill_holes_mesh(m: Mesh, max_edges: int) -> Tuple[Mesh, Dict[str, int]]:
    """Close boundary loops up to max_edges edges (0 = any). A loop whose patch would face
    against the faces around it is the rim of an open surface (a plane's edge), not a
    hole: it is left open and counted in 'rims'."""
    info = {"filled": 0, "left": 0, "open": 0, "new_tris": 0, "biggest_left": 0, "rims": 0}
    f = mu.as_faces(m.faces)
    if len(f) == 0:
        return m, info
    pos = m.positions.astype(np.float64)
    ids, u = mu.topo_ids(pos)
    ed, bh, order, starts, n_open = mu.boundary_cycles(f, ids)
    info["open"] = n_open
    nl = len(starts) - 1
    if nl == 0:
        return m, info
    lengths = np.diff(starts)
    raw_a = f.reshape(-1)[bh][order]
    raw_b = f[:, [1, 2, 0]].reshape(-1)[bh][order]
    adj = (bh // 3)[order]
    loop_id = np.repeat(np.arange(nl), lengths)
    pa, pb = pos[raw_a], pos[raw_b]
    nw = np.stack([(pa[:, 1] - pb[:, 1]) * (pa[:, 2] + pb[:, 2]),
                   (pa[:, 2] - pb[:, 2]) * (pa[:, 0] + pb[:, 0]),
                   (pa[:, 0] - pb[:, 0]) * (pa[:, 1] + pb[:, 1])], 1)
    nfill = -np.stack([np.bincount(loop_id, weights=nw[:, c], minlength=nl) for c in range(3)], 1)
    # rim test: does the patch face the same way as the faces along its edge?
    fc = mu.face_cross(pos, f[adj])
    fnu = fc / np.maximum(np.linalg.norm(fc, axis=1, keepdims=True), 1e-300)
    nfu = nfill / np.maximum(np.linalg.norm(nfill, axis=1, keepdims=True), 1e-300)
    elen = np.linalg.norm(pb - pa, axis=1)
    agree = np.bincount(loop_id, weights=elen * np.einsum("ij,ij->i", fnu, nfu[loop_id]), minlength=nl)
    agree /= np.maximum(np.bincount(loop_id, weights=elen, minlength=nl), 1e-300)
    rim = agree < -0.5
    small = np.ones(nl, dtype=bool) if max_edges <= 0 else lengths <= max_edges
    fill = small & ~rim
    info["rims"] = int(rim.sum())
    info["left"] = int((~small & ~rim).sum())
    info["biggest_left"] = int(lengths[~small & ~rim].max()) if (~small & ~rim).any() else 0
    info["filled"] = int(fill.sum())
    if not fill.any():
        return m, info
    cen = np.stack([np.bincount(loop_id, weights=pa[:, c], minlength=nl) for c in range(3)], 1) / lengths[:, None]
    tri_n = np.cross(pa - pb, cen[loop_id] - pb)
    ok = np.einsum("ij,ij->i", tri_n, nfill[loop_id]) > 0
    star = np.bincount(loop_id, weights=(~ok).astype(np.float64), minlength=nl) == 0
    fm_old = mu.face_mats(m)
    new_faces: List[np.ndarray] = []
    new_fm: List[np.ndarray] = []
    # 1) triangles: one face each
    tri = fill & (lengths == 3)
    if tri.any():
        s = starts[:-1][tri]
        new_faces.append(np.stack([raw_a[s], raw_a[s + 2], raw_a[s + 1]], 1))
        new_fm.append(adj[s])
    # 2) bigger star-shaped holes: fan around a new centre vertex
    fan = fill & star & (lengths > 6)
    n0 = m.n_verts
    new_pos = np.zeros((0, 3))
    new_attrs: Dict[str, np.ndarray] = {}
    if fan.any():
        fl = np.flatnonzero(fan)
        cid = np.full(nl, -1, dtype=np.int64)
        cid[fl] = n0 + np.arange(len(fl))
        sel = fan[loop_id]
        new_faces.append(np.stack([raw_b[sel], raw_a[sel], cid[loop_id[sel]]], 1))
        new_fm.append(adj[sel])
        new_pos = cen[fl]
        for name, arr in mu.vertex_attrs(m).items():
            arr = arr.astype(np.float64)
            v = np.stack([np.bincount(loop_id, weights=arr[raw_a, c], minlength=nl)
                          for c in range(arr.shape[1])], 1)[fl] / lengths[fl, None]
            if name == "normals":
                v = nfill[fl] / np.maximum(np.linalg.norm(nfill[fl], axis=1, keepdims=True), 1e-300)
            new_attrs[name] = v
    # 3) everything else: ear clipping in the hole's own plane
    for j in np.flatnonzero(fill & ~tri & ~fan):
        s0, s1 = starts[j], starts[j + 1]
        loop = raw_a[s0:s1][::-1]                        # fill winding = reversed boundary
        u_, v_ = mu.plane_basis(nfill[j])
        lp = pos[loop]
        xy = np.stack([lp @ u_, lp @ v_], 1)
        t = mu.earclip(xy)
        new_faces.append(loop[t])
        new_fm.append(np.full(len(t), adj[s0], dtype=np.int64))
    faces_add = np.concatenate(new_faces) if new_faces else np.zeros((0, 3), dtype=np.int64)
    info["new_tris"] = int(len(faces_add))
    attrs = {}
    for name, arr in mu.vertex_attrs(m).items():
        extra = new_attrs.get(name, np.zeros((len(new_pos), arr.shape[1])))
        attrs[name] = np.concatenate([arr.astype(np.float64), extra])
    fm = None
    if fm_old is not None:
        fm = np.concatenate([fm_old, fm_old[np.concatenate(new_fm)] if new_fm else np.zeros(0, np.int32)])
    out = mu.make_mesh(m, np.concatenate([pos, new_pos]), np.concatenate([f, faces_add]), attrs, fm)
    mu.refresh_normals(out, out.normals)
    return out, info


@command("fill-holes", group="mesh", summary="close holes up to max_edges edges (0 = any size)",
         args=[MESH_ARG, Arg("max_edges", "int", "biggest hole to fill, counted in edges; 0 = any", default=100)],
         example="fill-holes rock", aliases=["fillholes", "close-holes"])
@mu.quiet
def fill_holes_cmd(scene: Scene, obj, max_edges=100):
    objs = meshes(scene, obj, "fill-holes")
    me = int(max_edges)
    if me < 0:
        me = 0
    tot = {"filled": 0, "left": 0, "open": 0, "new_tris": 0, "biggest_left": 0, "rims": 0}
    for o in objs:
        if o.data.n_faces == 0:
            continue
        new, info = fill_holes_mesh(o.data, me)
        for k in ("filled", "left", "open", "new_tris", "rims"):
            tot[k] += info[k]
        tot["biggest_left"] = max(tot["biggest_left"], info["biggest_left"])
        if info["filled"]:
            o.data = new
    who = _who(objs, obj)
    rims = tot["rims"]
    rim_txt = (f"{rims:,} open rim{'s' if rims != 1 else ''} left: the edge of an open surface, not a hole"
               if rims else "")
    if tot["filled"] == 0 and tot["left"] == 0:
        msg = f"fill-holes {who}: no holes"
        if rims:
            msg += f" ({rim_txt})"
        elif tot["open"]:
            msg += f"; {tot['open']:,} open edge chains can't close (try: merge {objs[0].name}, then fill-holes again)"
        else:
            msg += " (watertight)"
        return Result(msg, data=tot, changed=False)
    msg = f"fill-holes {who}: filled {tot['filled']:,} hole{'s' if tot['filled'] != 1 else ''} (+{tot['new_tris']:,} tris)"
    if tot["left"]:
        msg += (f"; {tot['left']:,} bigger hole{'s' if tot['left'] != 1 else ''} left (up to {tot['biggest_left']:,} edges:"
                f" fill-holes {objs[0].name} {tot['biggest_left']})")
    elif rims:
        msg += f"; {rim_txt}"
    elif tot["open"]:
        msg += f"; {tot['open']:,} open edge chains can't close"
    else:
        msg += "; watertight"
    return Result(msg, data=tot, changed=tot["filled"] > 0)


# ============================================================== clean

def _part_diagonals(positions, faces, lab: np.ndarray, parts: np.ndarray) -> np.ndarray:
    """Bounding-box diagonal of each of these connected parts (lab: the part of each face); only the
    faces of those parts are read, so a few small parts of a big mesh cost little."""
    sel = np.isin(lab, parts)
    order = np.argsort(lab[sel], kind="stable")
    ls = lab[sel][order]
    p = np.asarray(positions, dtype=np.float64)[faces[sel][order]]        # (S,3,3)
    starts = np.searchsorted(ls, parts)
    plo = np.minimum.reduceat(p.min(axis=1), starts, axis=0)
    phi = np.maximum.reduceat(p.max(axis=1), starts, axis=0)
    return np.linalg.norm(phi - plo, axis=1)


def clean_mesh(m: Mesh) -> Tuple[Mesh, Dict[str, int]]:
    st = {"bad": 0, "degenerate": 0, "duplicate": 0, "specks": 0, "speck_tris": 0, "verts_removed": 0,
          "nan_verts": 0, "fixed_values": 0}
    n, f = m.n_verts, mu.as_faces(m.faces)
    nf = len(f)
    badv = ~mu.finite_mask(m.positions)
    st["nan_verts"] = int(badv.sum())
    keep = np.ones(nf, dtype=bool)
    oob = ((f < 0) | (f >= n)).any(axis=1) if nf else np.zeros(0, dtype=bool)
    fk = np.where(oob[:, None], 0, f) if nf else f
    nanf = badv[fk].any(axis=1) & ~oob if (nf and n) else np.zeros(nf, dtype=bool)
    keep &= ~oob & ~nanf
    st["bad"] = int(oob.sum() + nanf.sum())
    idx = np.flatnonzero(keep)
    deg = mu.degenerate_faces(m.positions, f[idx])
    keep[idx[deg]] = False
    st["degenerate"] = int(deg.sum())
    idx = np.flatnonzero(keep)
    dup = mu.duplicate_faces(f[idx])
    keep[idx[dup]] = False
    st["duplicate"] = int(dup.sum())
    idx = np.flatnonzero(keep)
    if len(idx) > 1:
        ids, _ = mu.topo_ids(m.positions)
        lab, k = mu.face_components(f[idx], ids)
        if k > 1:
            sizes = np.bincount(lab, minlength=k)
            small = sizes < SPECK_TRIS * len(idx)
            if small.any():
                # few triangles is not enough: a speck is also tiny next to the whole (a 2 m cube or a
                # pedestal joined to a dense statue has few triangles and stays)
                cand = np.flatnonzero(small)
                used = np.zeros(n, dtype=bool)
                used[f[idx]] = True
                whole = mu.bbox_diag(m.positions[used])
                small[cand] = _part_diagonals(m.positions, f[idx], lab, cand) < SPECK_SIZE * whole
            if small.any() and not small.all() and sizes[small].sum() <= 0.05 * len(idx):
                rm = small[lab]
                keep[idx[rm]] = False
                st["specks"] = int(small.sum())
                st["speck_tris"] = int(rm.sum())
    out = mu.keep_faces(m, keep) if not keep.all() else m
    if out is m:
        out, _ = mu.remove_unused_vertices(m)
        if out is m:
            out = m.copy()
    st["verts_removed"] = int(n - out.n_verts)
    fixed = 0
    if out.colors is not None:
        bad = ~np.isfinite(out.colors)
        fixed += int(bad.any(axis=1).sum())
        out.colors[bad] = 1.0
    if out.uvs is not None:
        bad = ~np.isfinite(out.uvs)
        fixed += int(bad.any(axis=1).sum())
        out.uvs[bad] = 0.0
    if out.normals is not None and len(out.normals) == out.n_verts:
        bad = ~mu.finite_mask(out.normals)
        if bad.any():
            fixed += int(bad.sum())
            out.normals = mu.vertex_normals(out.positions, out.faces, mu.topo_ids(out.positions)[0])
    st["fixed_values"] = fixed
    return out, st


BITS_TRIS = 0.05             # clean --bits: a loose bit has under 5% of the triangles ...
BITS_SIZE = 0.2              # ... and is under 20% of the main piece's size (bounding-box diagonal)


def remove_bits(m: Mesh) -> Tuple[Mesh, Dict[str, float]]:
    """Loose pieces much smaller than the main piece (the floating bits 3D generators leave): under
    BITS_TRIS of the triangles and BITS_SIZE of the main piece's size. Pieces are found as separate finds them
    (a UV seam is no cut; parts that only touch are two). Bigger loose pieces (a wheel, a second rock) stay."""
    st = {"bits": 0, "bit_tris": 0, "bit_size": 0.0, "kept_parts": 0}
    f = mu.as_faces(m.faces)
    if len(f) < 2:
        return m, st
    lab, k = mu.loose_parts(m.positions, f)        # as separate finds them: touching parts are two
    lab = np.asarray(lab, dtype=np.int64)
    if k <= 1:
        return m, st
    sizes = np.bincount(lab, minlength=k)
    main = int(np.argmax(sizes))
    parts = np.arange(k)
    diag = _part_diagonals(m.positions, f, lab, parts)
    bit = (sizes < BITS_TRIS * len(f)) & (diag < BITS_SIZE * diag[main])
    bit[main] = False
    if not bit.any():
        st["kept_parts"] = int(k - 1)
        return m, st
    st["bits"] = int(bit.sum())
    st["bit_tris"] = int(sizes[bit].sum())
    st["bit_size"] = float(diag[bit].max())
    st["kept_parts"] = int(k - 1 - bit.sum())
    out = mu.keep_faces(m, ~bit[lab])
    out, _ = mu.remove_unused_vertices(out)
    return out, st


@command("clean", group="mesh", summary="remove bad faces, NaNs, specks; --bits: floating bits too",
         args=[MESH_ARG, Arg("bits", "bool", "also remove loose bits much smaller than the main piece "
                                             "(floating bits a 3D generator left)", default=False, flag=True)],
         example="clean rock", aliases=["cleanup"])
@mu.quiet
def clean_cmd(scene: Scene, obj, bits=False):
    objs = meshes(scene, obj, "clean")
    tot: Dict[str, int] = {}
    fb = fa = 0
    bt = {"bits": 0, "bit_tris": 0, "bit_size": 0.0, "kept_parts": 0}
    for o in objs:
        new, st = clean_mesh(o.data)
        if bits:
            new, sb = remove_bits(new)
            for k2 in ("bits", "bit_tris", "kept_parts"):
                bt[k2] += sb[k2]
            bt["bit_size"] = max(bt["bit_size"], sb["bit_size"])
        fb += o.data.n_faces
        fa += new.n_faces
        for k, v in st.items():
            tot[k] = tot.get(k, 0) + v
        if fb != fa or st["verts_removed"] or st["fixed_values"]:
            o.data = new
    who = _who(objs, obj)
    parts = []
    if tot.get("degenerate"):
        parts.append(f"{tot['degenerate']:,} degenerate")
    if tot.get("duplicate"):
        parts.append(f"{tot['duplicate']:,} duplicate")
    if tot.get("bad"):
        parts.append(f"{tot['bad']:,} broken (NaN/bad index)")
    bits = []
    if parts:
        bits.append(" + ".join(parts) + " faces")
    if tot.get("specks"):
        bits.append(f"{tot['specks']:,} specks ({tot['speck_tris']:,} tris)")
    if tot.get("verts_removed"):
        bits.append(f"{tot['verts_removed']:,} unused verts")
    if tot.get("fixed_values"):
        bits.append(f"fixed {tot['fixed_values']:,} NaN colours/uvs/normals")
    if bt["bits"]:
        bits.append(f"{bt['bits']:,} loose bits ({bt['bit_tris']:,} tris, the biggest {bt['bit_size']:.2g}m across)")
    kept = ""
    if bits and bt["kept_parts"]:
        kept = (f"; kept {bt['kept_parts']:,} loose piece{'s' if bt['kept_parts'] != 1 else ''} too big to be "
                f"bits (separate {who} lists them)")
    if not bits:
        msg = f"clean {who}: already clean ({_tris(fb)})"
        if bt["kept_parts"]:
            msg += (f"; {bt['kept_parts']:,} loose piece{'s' if bt['kept_parts'] != 1 else ''} too big to be bits "
                    f"(separate {who} lists them)")
        return Result(msg, data=dict(tot, **bt), changed=False)
    msg = f"clean {who}: removed " + ", ".join(bits) + f"; {fb:,} -> {fa:,} tris" + kept
    return Result(msg, data=dict(tot, tris_before=fb, tris_after=fa, **bt))


# ============================================================== solidify

def solidify_mesh(m: Mesh, t: float) -> Tuple[Mesh, int]:
    """Shell of thickness |t| (local units): t > 0 grows inward (outer surface stays),
    t < 0 outward. Rim faces close open edges. Returns (mesh, rim edges)."""
    f = mu.as_faces(m.faces)
    n = m.n_verts
    pos = m.positions.astype(np.float64)
    ids, u = mu.topo_ids(pos)
    vn = mu.vertex_normals(pos, f, ids).astype(np.float64)
    fc = mu.face_cross(pos, f)
    fn = fc / np.maximum(np.linalg.norm(fc, axis=1, keepdims=True), 1e-300)
    corner_dot = np.einsum("fkc,fc->fk", vn[f], fn)
    tv = ids[f].reshape(-1)
    s = np.bincount(tv, weights=corner_dot.reshape(-1), minlength=u)
    c = np.bincount(tv, minlength=u)
    mean_dot = np.where(c > 0, s / np.maximum(c, 1), 1.0)
    factor = 1.0 / np.clip(mean_dot, 0.5, 1.0)          # even thickness at corners, at most 2x
    offset = pos - t * vn * factor[ids][:, None]
    ed = mu.Edges(ids[f], u)
    bh = ed.boundary_he()
    a = f.reshape(-1)[bh]
    b = f[:, [1, 2, 0]].reshape(-1)[bh]
    if t > 0:
        outer, inner = f, f[:, [0, 2, 1]] + n
        rim = np.concatenate([np.stack([b, a, a + n], 1), np.stack([b, a + n, b + n], 1)])
    else:
        outer, inner = f[:, [0, 2, 1]], f + n
        rim = np.concatenate([np.stack([a, b, b + n], 1), np.stack([a, b + n, a + n], 1)])
    attrs = {}
    for name, arr in mu.vertex_attrs(m).items():
        arr = arr.astype(np.float64)
        attrs[name] = np.concatenate([arr, -arr if name == "normals" else arr])
    fm = mu.face_mats(m)
    if fm is not None:
        adj = fm[bh // 3]
        fm = np.concatenate([fm, fm, adj, adj])
    out = mu.make_mesh(m, np.concatenate([pos, offset]), np.concatenate([outer, inner, rim]), attrs, fm)
    if out.normals is not None:
        out.normals = None
        mu.refresh_normals(out, None, force=True)
    return out, int(len(bh))


@command("solidify", group="mesh", summary="give a surface thickness in metres (grows inward)",
         args=[MESH_ARG, Arg("thickness", "float", "wall thickness in metres (negative grows outward)")],
         example="solidify cloth 0.02", aliases=["thicken"])
@mu.quiet
def solidify_cmd(scene: Scene, obj, thickness):
    objs = meshes(scene, obj, "solidify")
    t_w = float(thickness)
    if not math.isfinite(t_w) or t_w == 0:
        raise C3DError(f"solidify: thickness must be a non-zero number of metres, like: solidify {objs[0].name} 0.02")
    notes = []
    fb = fa = rims = 0
    used = t_w
    for o in objs:
        m = o.data
        if m.n_faces == 0:
            continue
        s = world_scale(scene, o)
        diag = mu.bbox_diag(m.positions)
        t = t_w / s
        if diag > 0 and abs(t) > 0.25 * diag:
            t = math.copysign(0.25 * diag, t)
            used = t * s
            notes.append("capped at 25% of the size")
        new, rim = solidify_mesh(m, t)
        fb += m.n_faces
        fa += new.n_faces
        rims += rim
        o.data = new
    who = _who(objs, obj)
    if fb == 0:
        return Result(f"solidify {who}: no triangles", changed=False)
    way = "inward" if t_w > 0 else "outward"
    msg = f"solidify {who}: {num(abs(used))}m thick ({way}), {fb:,} -> {fa:,} tris"
    msg += f", {rims:,} open edges closed with a rim" if rims else ", closed shell (hollow inside)"
    if notes:
        msg += " (" + "; ".join(sorted(set(notes))) + ")"
    return Result(msg, data={"thickness": abs(used), "before": fb, "after": fa})


# ============================================================== cut

def cut_mesh(m: Mesh, nrm: np.ndarray, d: float, keep_sign: float, cap: bool) -> Tuple[Mesh, Dict[str, int]]:
    """Keep the side where keep_sign * (nrm . p - d) >= 0 (local space). Cut edges get new
    shared vertices (attributes interpolated); --cap closes the opening with flat faces."""
    info = {"cut_edges": 0, "cap_tris": 0}
    f = mu.as_faces(m.faces)
    pos = m.positions.astype(np.float64)
    n = m.n_verts
    nl = float(np.linalg.norm(nrm))
    s = (pos @ nrm - d) * keep_sign / max(nl, 1e-300)
    s = np.where(np.isfinite(s), s, -np.inf)
    diag = mu.bbox_diag(pos)
    eps = max(1e-9 * diag, 1e-12)
    pv, nv = s > eps, s < -eps
    inside = ~nv
    if len(f) == 0:
        return m, info
    npos, nneg = pv[f].sum(1), nv[f].sum(1)
    on_all = (~pv[f] & ~nv[f]).all(1)
    whole = (nneg == 0) & ~(on_all & (keep_sign < 0))
    mixed = (npos > 0) & (nneg > 0)
    ed = mu.Edges(f, n)
    fe = ed.edge_of_he.reshape(-1, 3)
    ea, eb = ed.edges[:, 0], ed.edges[:, 1]
    crossing = (pv[ea] & nv[eb]) | (nv[ea] & pv[eb])
    ce = np.flatnonzero(crossing)
    info["cut_edges"] = int(len(ce))
    new_id = np.full(ed.n_edges, -1, dtype=np.int64)
    new_id[ce] = n + np.arange(len(ce))
    sa, sb = s[ea[ce]], s[eb[ce]]
    tpar = sa / (sa - sb)
    newp = pos[ea[ce]] + tpar[:, None] * (pos[eb[ce]] - pos[ea[ce]])
    attrs = {}
    for name, arr in mu.vertex_attrs(m).items():
        arr = arr.astype(np.float64)
        v = arr[ea[ce]] + tpar[:, None] * (arr[eb[ce]] - arr[ea[ce]])
        if name == "normals":
            v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-300)
        attrs[name] = np.concatenate([arr, v])
    allpos = np.concatenate([pos, newp])
    mf = np.flatnonzero(mixed)
    slots = np.full((len(mf), 6), -1, dtype=np.int64)
    for k in range(3):
        vk = f[mf, k]
        slots[:, 2 * k] = np.where(inside[vk], vk, -1)
        slots[:, 2 * k + 1] = new_id[fe[mf, k]]
    o = np.argsort(slots < 0, axis=1, kind="stable")
    poly = np.take_along_axis(slots, o, axis=1)
    cnt = (poly >= 0).sum(1)
    t1 = cnt >= 3
    t2 = cnt == 4
    clipped = np.concatenate([poly[t1][:, [0, 1, 2]], poly[t2][:, [0, 2, 3]]])
    src = np.concatenate([mf[t1], mf[t2]])
    faces = np.concatenate([f[whole], clipped])
    fsrc = np.concatenate([np.flatnonzero(whole), src])
    fm_old = mu.face_mats(m)
    fm = None if fm_old is None else fm_old[fsrc]
    out = mu.make_mesh(m, allpos, faces, attrs, fm)
    out, _ = mu.remove_unused_vertices(out)
    if cap and out.n_faces:
        out, info["cap_tris"] = _cap(out, nrm, d, keep_sign, eps)
    return out, info


def _cap(m: Mesh, nrm: np.ndarray, d: float, keep_sign: float, eps: float) -> Tuple[Mesh, int]:
    pos = m.positions.astype(np.float64)
    nl = float(np.linalg.norm(nrm))
    s = (pos @ nrm - d) / max(nl, 1e-300)
    ids, _ = mu.topo_ids(pos)
    loops, _ = mu.boundary_loops(m.faces, ids)
    fin = mu.finite_mask(pos)
    big = float(np.abs(pos[fin]).max()) if fin.any() else 0.0
    tol = 1e-6 * max(big, mu.bbox_diag(pos)) + eps        # float32 rounding of stored cut points
    on = np.abs(s) <= tol
    loops = [lp for lp in loops if len(lp) >= 3 and on[lp].all()]
    if not loops:
        return m, 0
    cap_n = -keep_sign * nrm / max(nl, 1e-300)
    used = np.unique(np.concatenate(loops))
    remap = np.full(m.n_verts, -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    tris = mu.triangulate_planar_loops(pos[used], [remap[lp] for lp in loops], cap_n)
    if len(tris) == 0:
        return m, 0
    n0 = m.n_verts
    attrs = {}
    for name, arr in mu.vertex_attrs(m).items():
        extra = arr[used].astype(np.float64)
        if name == "normals":
            extra = np.tile(cap_n, (len(used), 1))
        attrs[name] = np.concatenate([arr.astype(np.float64), extra])
    fm = mu.face_mats(m)
    if fm is not None:
        # the cap takes the material of the face next to its first edge
        fl = mu.as_faces(m.faces)
        first = loops[0][0]
        owner = np.flatnonzero((fl == first).any(1))
        fm = np.concatenate([fm, np.full(len(tris), fm[owner[0]] if len(owner) else 0, dtype=np.int32)])
    out = mu.make_mesh(m, np.concatenate([pos, pos[used]]), np.concatenate([mu.as_faces(m.faces), tris + n0]),
                       attrs, fm)
    return out, int(len(tris))


@command("cut", group="mesh", summary="cut with a plane: cut rock z 0.5 keeps above",
         args=[MESH_ARG, Arg("axis", "choice", "plane across this world axis", choices=["x", "y", "z"]),
               Arg("value", "float", "where the plane is, world metres (z 0 = the floor)"),
               Arg("keep", "choice", "side to keep (above = bigger values); both = 2 objects",
                   default="above", choices=["above", "below", "both"]),
               Arg("cap", "bool", "close the opening with a flat face", default=False, flag=True)],
         example="cut rock z 0 --cap", aliases=["bisect", "slice"])
@mu.quiet
def cut_cmd(scene: Scene, obj, axis, value, keep="above", cap=False):
    objs = meshes(scene, obj, "cut")
    val = float(value)
    if not math.isfinite(val):
        raise C3DError("cut: value must be a number of metres, like: cut rock z 0")
    k = "xyz".index(axis)
    nw = np.zeros(3)
    nw[k] = 1.0
    lines = []
    made = []
    any_change = False
    for o in objs:
        m = o.data
        if m.n_faces == 0:
            continue
        b = world_bounds(scene, [o])
        lo, hi = float(b[0][k]), float(b[1][k])
        w = scene.world_matrix(o)
        nrm = w[:3, :3].T @ nw
        d = val - float(nw @ w[:3, 3])
        span = f"{axis} {num(lo)}..{num(hi)}"
        if val <= lo or val >= hi:
            side = "above" if val <= lo else "below"
            if keep == "both" or keep == side:
                lines.append(f"cut {o.name}: nothing to cut, it is all {side} {axis}={num(val)} ({span})")
                continue
            if len(objs) > 1:
                lines.append(f"cut {o.name}: skipped, nothing {keep} {axis}={num(val)} ({span})")
                continue
            raise C3DError(f"cut {o.name}: nothing is {keep} {axis}={num(val)} (it spans {span}). "
                           f"Pick a value inside, like: cut {o.name} {axis} {num((lo + hi) / 2)}")
        fb = m.n_faces
        if keep in ("above", "both"):
            up, info = cut_mesh(m, nrm, d, 1.0, cap)
        if keep in ("below", "both"):
            down, info_d = cut_mesh(m, nrm, d, -1.0, cap)
        if keep == "both":
            o.data = up
            new = Obj(name=safe_name(f"{o.name}_below"), kind="mesh", data=down, location=tuple(o.location),
                       rotation=tuple(o.rotation), scale=tuple(o.scale), materials=list(o.materials),
                       parent=o.parent, visible=o.visible)
            if isinstance(o.meta, dict) and "front" in o.meta:       # (where the model faces: see face)
                new.meta["front"] = list(o.meta["front"])
            nm = scene.add(new).name
            made.append(nm)
            line = f"cut {o.name} at {axis}={num(val)}: {o.name} {_tris(up.n_faces)} above, {nm} {_tris(down.n_faces)} below"
            capped = info["cap_tris"] + info_d["cap_tris"]
        else:
            res, inf = (up, info) if keep == "above" else (down, info_d)
            o.data = res
            kept = (hi - val) if keep == "above" else (val - lo)
            share = int(round(100 * kept / max(hi - lo, 1e-12)))
            # (where it was cut along the object, not only the triangles left: a slab under a model holds most
            # of its triangles, so a right cut can remove 90% of them, and a cut a model meant 3 cm up from the
            # floor but typed from z=0 on a model that starts at z=-0.28 shows here as 'the top 44%')
            part = {"above": {"z": "top", "y": "back", "x": "right"}, "below": {"z": "bottom", "y": "front",
                                                                               "x": "left"}}[keep][axis]
            line = (f"cut {o.name} at {axis}={num(val)} (it spanned {span}): kept {keep}, the {part} {share}% of it, "
                    f"{fb:,} -> {res.n_faces:,} tris")
            capped = inf["cap_tris"]
        if cap:
            line += f", capped (+{capped:,} tris)" if capped else ", nothing to cap (the cut edge is not closed)"
        lines.append(line)
        any_change = True
    if not lines:
        return Result(f"cut {_who(objs, obj)}: no triangles", changed=False)
    return Result("\n".join(lines), data={"new_objects": made}, changed=any_change)


# ============================================================== noise

_K1 = np.uint64(0x9E3779B97F4A7C15)
_K2 = np.uint64(0xC2B2AE3D27D4EB4F)
_K3 = np.uint64(0x165667B19E3779F9)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_MASK = 0xFFFFFFFFFFFFFFFF


def _hash3(ix, iy, iz, seed: int) -> np.ndarray:
    """Integer lattice -> pseudo-random values in [-1, 1) (splitmix64 finaliser)."""
    with np.errstate(over="ignore"):
        x = (ix.astype(np.uint64) * _K1) ^ (iy.astype(np.uint64) * _K2) ^ (iz.astype(np.uint64) * _K3)
        x ^= np.uint64((int(seed) * 0x27D4EB2F165667C5 + 0x632BE59BD9B4E019) & _MASK)
        x ^= x >> np.uint64(30)
        x *= _M1
        x ^= x >> np.uint64(27)
        x *= _M2
        x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)).astype(np.float64) * (2.0 / 9007199254740992.0) - 1.0


def value_noise(p, seed: int = 0) -> np.ndarray:
    """Smooth 3D value noise (quintic-faded trilinear lattice), (N,3) -> (N,) in [-1, 1]."""
    p = np.asarray(p, dtype=np.float64)
    fl = np.floor(p)
    i = fl.astype(np.int64)
    t = p - fl
    w = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    out = np.zeros(len(p))
    for dx in (0, 1):
        wx = w[:, 0] if dx else 1.0 - w[:, 0]
        for dy in (0, 1):
            wy = w[:, 1] if dy else 1.0 - w[:, 1]
            for dz in (0, 1):
                wz = w[:, 2] if dz else 1.0 - w[:, 2]
                out += wx * wy * wz * _hash3(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return out


def fbm(p, seed: int = 0, octaves: int = 3) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    total = np.zeros(len(p))
    amp, norm = 1.0, 0.0
    for o in range(octaves):
        total += amp * value_noise(p * (2.0 ** o) + 17.13 * o, seed + 1013 * o)
        norm += amp
        amp *= 0.5
    return total / norm


@command("noise", group="mesh", summary="bumpy surface: push verts along normals by noise",
         args=[MESH_ARG, Arg("strength", "float", "bump height in metres (default 1% of the size)", default=None),
               Arg("scale", "float", "bump width in metres (default 15% of the size)", default=None, flag=True),
               Arg("seed", "int", "random seed (same seed = same bumps)", default=0, flag=True)],
         example="noise rock 0.02", aliases=["displace"])
@mu.quiet
def noise_cmd(scene: Scene, obj, strength=None, scale=None, seed=0):
    objs = meshes(scene, obj, "noise")
    notes = []
    verts = 0
    s_used = w_used = 0.0
    fine = False
    for o in objs:
        m = o.data
        if m.n_faces == 0:
            continue
        sc = world_scale(scene, o)
        pos = m.positions.astype(np.float64)
        diag = mu.bbox_diag(pos)
        if diag <= 0:
            continue
        st = 0.01 * diag if strength is None else float(strength) / sc
        wd = 0.15 * diag if scale is None else float(scale) / sc
        if not math.isfinite(st) or not math.isfinite(wd):
            raise C3DError("noise: strength and --scale must be numbers of metres, like: noise rock 0.02 --scale 0.3")
        if abs(st) > 0.25 * diag:
            st = math.copysign(0.25 * diag, st)
            notes.append("strength capped at 25% of the size")
        if wd < diag / 2000 or wd <= 0:
            wd = diag / 2000
            notes.append("scale raised to 0.05% of the size")
        ids, _ = mu.topo_ids(pos)
        vn = mu.vertex_normals(pos, m.faces, ids).astype(np.float64)
        fin = mu.finite_mask(pos)
        val = np.zeros(len(pos))
        val[fin] = fbm(pos[fin] / wd, int(seed))
        old_n = m.normals
        m.positions = (pos + vn * (st * val)[:, None]).astype(np.float32)
        mu.refresh_normals(m, old_n)
        verts += m.n_verts
        s_used, w_used = st * sc, wd * sc
        e = mu.Edges(m.faces, m.n_verts).edges
        if len(e):
            el = float(np.median(np.linalg.norm(pos[e[:, 0]] - pos[e[:, 1]], axis=1)))
            fine = fine or el > wd / 2
    who = _who(objs, obj)
    if verts == 0:
        return Result(f"noise {who}: no triangles", changed=False)
    msg = f"noise {who}: bumps {num(abs(s_used))}m high, {num(w_used)}m wide (seed {int(seed)}); {verts:,} verts moved"
    if fine:
        msg += f". few verts for this bump size: subdivide {objs[0].name} 2 first for finer bumps"
    if notes:
        msg += " (" + "; ".join(sorted(set(notes))) + ")"
    return Result(msg, data={"strength": abs(s_used), "scale": w_used, "seed": int(seed), "verts": verts})


# ============================================================== mirror

def mirror_mesh(m: Mesh, k: int, merge: bool) -> Tuple[Mesh, int]:
    """Mirrored copy across local axis k = 0 joined to the mesh. Returns (mesh, seam verts welded)."""
    n = m.n_verts
    pos = m.positions.astype(np.float64)
    mp = pos.copy()
    mp[:, k] = -mp[:, k]
    copy_m = mu.make_mesh(m, mp, mu.as_faces(m.faces)[:, [0, 2, 1]],
                          {name: (arr * np.where(np.arange(arr.shape[1]) == k, -1.0, 1.0) if name == "normals" else arr)
                           for name, arr in mu.vertex_attrs(m).items()},
                          mu.face_mats(m))
    out = mu.concat_meshes([m, copy_m])
    if not merge:
        return out, 0
    diag = mu.bbox_diag(pos)
    tol = max(1e-5 * diag, 1e-9)
    on = np.flatnonzero(np.abs(pos[:, k]) <= tol)
    if len(on) == 0:
        return out, 0
    p2 = out.positions.astype(np.float64)
    p2[on, k] = 0.0
    p2[on + n, k] = 0.0
    out.positions = p2.astype(np.float32)
    labels = np.arange(2 * n)
    labels[on + n] = on
    _, lab = np.unique(labels, return_inverse=True)
    lab = lab.reshape(-1)
    merged, _ = mu.merge_vertex_groups(out, lab, int(lab.max()) + 1)
    # faces lying in the mirror plane end up inside the joined shape: drop them
    fl = mu.as_faces(merged.faces)
    inplane = (np.abs(merged.positions[:, k].astype(np.float64)) <= tol)[fl].all(1) if len(fl) else np.zeros(0, bool)
    if inplane.any() and not inplane.all():          # (all in the plane: a flat object mirrored onto itself)
        merged = mu.keep_faces(merged, ~inplane)
    if merged.normals is not None:
        mu.refresh_normals(merged, merged.normals)
    return merged, int(len(on))


@command("mirror", group="mesh", summary="mirror copy across the object's origin",
         args=[MESH_ARG, Arg("axis", "choice", "local axis to mirror along", default="x", choices=["x", "y", "z"]),
               Arg("merge", "bool", "weld the seam where the halves meet; merge=false keeps it open", default=True, flag=True),
               Arg("no-copy", "bool", "just flip it in place, no copy", default=False, flag=True)],
         example="mirror half x", aliases=["symmetrize"])
@mu.quiet
def mirror_cmd(scene: Scene, obj, axis="x", merge=True, **kw):
    no_copy = bool(kw.get("no-copy", kw.get("no_copy", False)))
    objs = meshes(scene, obj, "mirror")
    k = "xyz".index(axis)
    lines = []
    for o in objs:
        m = o.data
        if m.n_verts == 0:
            continue
        if no_copy:
            pos = m.positions.astype(np.float64)
            b = mu.bbox(pos)
            c = 0.0 if b is None else float((b[0][k] + b[1][k]) / 2)
            pos[:, k] = 2 * c - pos[:, k]
            m.positions = pos.astype(np.float32)
            m.faces = np.ascontiguousarray(m.faces[:, [0, 2, 1]])
            if m.normals is not None and len(m.normals) == m.n_verts:
                m.normals[:, k] = -m.normals[:, k]
            lines.append(f"mirror {o.name}: flipped along {axis} in place ({_tris(m.n_faces)})")
            continue
        fb = m.n_faces
        new, seam = mirror_mesh(m, k, bool(merge))
        o.data = new
        line = f"mirror {o.name}: copy joined across {axis}=0 (object origin), {fb:,} -> {new.n_faces:,} tris"
        if merge:
            line += (f", {seam:,} seam vert{'s' if seam != 1 else ''} welded" if seam
                     else ", no seam (the halves do not touch)")
        lines.append(line)
    if not lines:
        return Result(f"mirror {_who(objs, obj)}: no vertices", changed=False)
    if len(lines) > 3:
        lines = lines[:2] + [f"... and {len(lines) - 2} more meshes"]
    return Result("\n".join(lines))

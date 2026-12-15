"""decimate and lowpoly: fewer triangles.

Backends live in chimera3d/simplify.py (QEM edge collapse, grid clustering). On a points or
splats object, decimate keeps an evenly spread share of the points instead (accepting the
near-miss rather than failing). A rigged mesh keeps its skeleton (its vertices keep their
sources' bone rows: simplify keep_source), and the answer says so.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from .. import rig
from .. import simplify as S
from ..registry import Arg, C3DError, Result, command
from ..scene import Mesh, Obj, Scene
from .transform import all_word
from .points import (_big, _lines, _mesh_keep_faces, _n, _pct, amount_text, downsample_object, read_amount,
                     stratified_indices)

# room-3d reduce_polys.py budgets: (triangles per metre of the longest side, min, max)
PRESETS = {"low": (2000, 300, 6000), "mid": (4000, 500, 12000), "high": (10000, 1500, 40000)}
_PRESET_WORDS = {"medium": "mid", "med": "mid", "middle": "mid"}      # other words for the presets


_SHARE_HINT = "Use a share like 0.3 or 30%, or a triangle count like 5000 or 5k"
AUTO_WORDS = ("auto", "default", "")


def _below_zero(tok, val: float, unit: str, what: str, line: str) -> C3DError:
    """'-50%' / '-0.3' / '-5000' / '0': a share or count to keep is above zero; say what to type
    (line: the command and object, like 'decimate rock')."""
    a = abs(float(val))
    if a == 0 or not math.isfinite(a):
        return C3DError(f"{what}: '{tok}' keeps nothing. Keep a share like 0.3 (30%) or a count like 5000: "
                        f"{line} 0.3")
    if (unit == "%" or unit == "") and a < 1.0:
        keep = f"{line} {_fmt_pct(a)}"
        cut = f"{line} {_fmt_pct(1.0 - a)}"
        tips = [f"to keep {_fmt_pct(a)}: {keep}"]
        if cut != keep:
            tips.insert(0, f"to cut {_fmt_pct(a)} away: {cut}")
        return C3DError(f"{what}: '{tok}' is below zero; give the share to keep. " + "; ".join(tips))
    if unit == "count" or (unit == "" and a > 1.0):
        return C3DError(f"{what}: '{tok}' is below zero; give how many triangles to keep, like: "
                        f"{line} {int(round(a))}")
    return C3DError(f"{what}: '{tok}' is below zero. Keep a share like 0.5 (half) or a count like 5000: {line} 0.5")


def _fmt_pct(share: float) -> str:
    p = round(100.0 * share, 2)
    return f"{p:g}%"


def read_share_or_count(tok, what: str = "amount", line: str = "decimate rock") -> Tuple[float, bool]:
    """'0.3' / '30%' -> (0.3, True) a share; '5000' / '5k' / '20,000' -> (5000, False) a count.
    Zero or below is refused with what to type ('-50%' is not 'keep half'; line is the command and
    object for the example, like 'decimate rock')."""
    val, unit = read_amount(tok, what, _SHARE_HINT)
    if unit == "m":
        raise C3DError(f"{what}: '{tok}' looks like a length. Use a share like 0.3 or 30%, "
                       f"or a triangle count like 5000 or 5k")
    if not math.isfinite(val):
        raise C3DError(f"{what}: '{tok}' is not a number. {_SHARE_HINT}")
    if val <= 0:
        raise _below_zero(tok, val, unit, what, line)
    if unit == "%":
        return min(val, 1.0), True
    if unit == "count":
        return max(val, 1.0), False
    return (val, True) if val <= 1.0 else (val, False)


def _amount_target(amount, n: int, what: str = "amount") -> int:
    """Target triangle count for n triangles, clamped to 4..n."""
    val, share = read_share_or_count(amount, what)
    t = int(round(val * n)) if share else int(round(val))
    return int(min(max(t, min(4, n)), n))


def loose_faces(m: Mesh) -> np.ndarray:
    """True for each triangle that shares no edge with another one (after welding positions):
    points-to-mesh output, unwelded soups of separate triangles."""
    f = np.asarray(m.faces, np.int64)
    if len(f) == 0 or m.n_verts == 0:
        return np.zeros(len(f), bool)
    first, inv = S._unique_rows(np.ascontiguousarray(m.positions, np.float32))
    fp = inv[np.clip(f, 0, m.n_verts - 1)]
    n = np.int64(max(1, len(first)))
    a = fp.reshape(-1)
    b = fp[:, (1, 2, 0)].reshape(-1)
    _, ei, ec = np.unique(np.minimum(a, b) * n + np.maximum(a, b), return_inverse=True, return_counts=True)
    return (ec[ei.reshape(-1)] == 1).reshape(-1, 3).all(1)


def _decimate_mesh(o: Obj, target: int, mode: str, keep_edges: bool, fallback: bool = False) -> Dict[str, object]:
    """fallback: when edge collapse stops above the target (texture seams, borders or non-manifold parts lock
    the rest: a generated model's many small UV islands stop it well short), cluster the rest down to it."""
    m = o.data
    before = m.n_faces
    if keep_edges and mode != "cluster" and before > S.COLLAPSE_MAX and before > target:
        raise C3DError(f"decimate {o.name}: --keep-edges works on up to {S.COLLAPSE_MAX:,} triangles and it has "
                       f"{before:,}. First: decimate {o.name} {S.COLLAPSE_MAX} --mode cluster, then: "
                       f"decimate {o.name} {target} --keep-edges")
    # (welded meshes have ~0.5 verts per face; only near-unshared indices can be loose triangles)
    if before > target and m.n_verts >= 2.5 * before and loose_faces(m).mean() > 0.9:
        # tiny separate triangles (a point cloud as faces, e.g. for Mixxer): edge collapse and
        # clustering would melt them into a blob, so keep an evenly spread share instead
        cen = m.positions[np.clip(m.faces, 0, max(0, m.n_verts - 1))].astype(np.float64).mean(1)
        cen = np.where(np.isfinite(cen), cen, 0.0)
        o.data = _mesh_keep_faces(m, stratified_indices(cen, target))
        return {"before": before, "after": o.data.n_faces, "loose": True}
    new, info = S.simplify_mesh(m, target, mode=mode, keep_edges=keep_edges)
    if not info.get("unchanged"):
        o.data = new
    info = dict(info)
    info["before"] = before
    info["after"] = o.data.n_faces
    stuck = info["after"] > target * 1.02 + 2 and not (info.get("pre_cluster") and target >= S.COLLAPSE_MAX)
    if fallback and stuck and mode == "collapse" and not keep_edges and info["after"] > 4:
        # measured on a raw room-3d rock (150k tris, locked at 8,838): collapse then cluster kept the texture
        # about as well as clustering from the start, with a better shape; welding the seams first smeared it
        new2, info2 = S.simplify_mesh(o.data, target, mode="cluster")
        if not info2.get("unchanged") and new2.n_faces < info["after"]:
            info["fallback_from"] = info["after"]
            o.data = new2
            info["after"] = o.data.n_faces
    return info


def _mesh_line(o: Obj, info: Dict[str, object], target: int, mode: str) -> str:
    b, a = int(info["before"]), int(info["after"])
    drop = int(info.get("dropped", 0) or 0)
    dnote = f" (dropped {drop:,} duplicate or broken faces)" if drop else ""
    if info.get("unchanged") or a == b:
        if b <= target:
            return f"decimate {o.name}: {b:,} tris, already at or under {target:,} (no change)"
        return (f"decimate {o.name}: {b:,} tris, could not remove any (locked, non-manifold or loose "
                f"triangles). Try: decimate {o.name} {target} --mode cluster")
    tag = ", cluster" if mode == "cluster" else ""
    if info.get("loose"):
        tag = ", separate triangles: kept an evenly spread share"
    elif info.get("pre_cluster"):
        tag = f", over {S.COLLAPSE_MAX:,}: clustered to {int(info['pre_cluster']):,} first"
    line = f"decimate {o.name}: {b:,} -> {a:,} tris ({_pct(a, b)}{tag}){dnote}"
    if info.get("fallback_from"):
        ff = int(info["fallback_from"])
        return (line + f": edge collapse stopped at {ff:,} (texture seams or borders lock the rest), so the rest "
                       f"was clustered, a little coarser (--mode collapse keeps it at {ff:,})")
    if a > target * 1.02 + 2 and not (info.get("pre_cluster") and target >= S.COLLAPSE_MAX):
        line += (f". stopped above {target:,}: the rest is locked (borders, seams or non-manifold parts)."
                 f" For more: decimate {o.name} {target} --mode cluster")
    return line


def _count_now(o: Obj) -> int:
    d = o.data
    return d.n_faces if o.kind == "mesh" else (d.n_points if o.kind == "points" else d.n_splats)


def split_count(count: int, sizes: List[int]) -> List[int]:
    """A count for several objects together, shared by their sizes (largest remainders, so the
    shares add up to the count exactly); each share is at most that object's size."""
    total = sum(sizes)
    if total <= 0:
        return [0 for _ in sizes]
    if count >= total:
        return list(sizes)
    raw = [count * s / total for s in sizes]
    out = [int(math.floor(r)) for r in raw]
    left = count - sum(out)
    for i in sorted(range(len(sizes)), key=lambda j: (out[j] - raw[j], -sizes[j]))[:max(0, left)]:
        out[i] += 1
    return [min(max(v, 1 if s else 0), s) for v, s in zip(out, sizes)]


@command("decimate", group="mesh", summary="reduce triangles: 0.3, 30% or a count like 5000",
         args=[Arg("obj", "obj", "object name or 'all'", kinds=("mesh", "points", "splats")),
               Arg("amount", "text", "keep this share (0.3 or 30%) or this many triangles (5000, 5k); a count "
                                     "with 'all' is for all of them together"),
               Arg("mode", "choice", "collapse = best shape, cluster = fastest for huge cuts",
                   default="collapse", choices=["collapse", "cluster"], flag=True),
               Arg("keep-edges", "bool", "keep open borders and hard edges exactly", default=False, flag=True),
               Arg("each", "bool", "with a count and several objects: that count for each one", default=False,
                   flag=True)],
         example="decimate rock 0.3", aliases=["simplify"])
def decimate_cmd(scene: Scene, obj, amount, mode="collapse", each=False, given=frozenset(), **kw):
    keep_edges = bool(kw.get("keep-edges", kw.get("keep_edges", False)))
    fallback = "mode" not in given           # a --mode typed out is kept to; the default reaches its target
    objs = scene.select(obj, ("mesh", "points", "splats"))
    who = objs[0].name if len(objs) == 1 else all_word(obj)
    amount = amount_text(scene, amount, "amount", f"decimate {who} 0.3",
                         ("mesh", "points", "splats"), _SHARE_HINT)
    val, share = read_share_or_count(amount, "amount", f"decimate {who}")   # checked before touching anything
    # a count for several objects of a kind is their total, shared by size ('decimate all 5000': 5,000 in
    # all, as words.py and the Heads read it); --each gives every object that count
    targets: Dict[str, int] = {}
    shared: List[str] = []
    if not share and not each and len(objs) > 1:
        for kind in ("mesh", "points", "splats"):
            group = [o for o in objs if o.kind == kind and _count_now(o) > 0]
            if len(group) < 2:
                continue
            parts = split_count(int(round(val)), [_count_now(o) for o in group])
            for o, t in zip(group, parts):
                targets[o.name] = max(t, min(4, _count_now(o))) if kind == "mesh" else max(t, 1)
            unit = {"mesh": "tris", "points": "points", "splats": "splats"}[kind]
            each_txt = ", ".join(f"{o.name} {targets[o.name]:,}" for o in group[:6]) + (
                "..." if len(group) > 6 else "")
            shared.append(f"{int(round(val)):,} {unit} in all, shared by size: {each_txt}; "
                          f"--each gives every one {int(round(val)):,}")
    lines: List[str] = []
    data: Dict[str, Dict[str, int]] = {}
    tb = ta = 0
    word_all = set()
    for o in objs:
        if o.kind == "mesh":
            n = o.data.n_faces
            if n == 0:
                lines.append(f"decimate {o.name}: no triangles (no change)")
                data[o.name] = {"before": 0, "after": 0}
                continue
            target = targets.get(o.name) or _amount_target(amount, n)
            info = _decimate_mesh(o, target, mode, keep_edges, fallback=fallback)
            b, a = int(info["before"]), int(info["after"])
            lines.append(_mesh_line(o, info, target, mode) + (rig.kept_tail(scene, o) if a != b else ""))
            word_all.add("tris")
        else:
            n = o.data.n_points if o.kind == "points" else o.data.n_splats
            word = "points" if o.kind == "points" else "splats"
            if n == 0:
                lines.append(f"decimate {o.name}: no {word} (no change)")
                continue
            target = targets.get(o.name) or _amount_target(amount, n)
            info = downsample_object(scene, o, count=target)
            b, a = int(info["before"]), int(info["after"])
            if a == b:
                lines.append(f"decimate {o.name}: {b:,} {word}, already at or under {target:,} (no change)")
            else:
                grow = float(info.get("grow", 1.0))
                extra = f"; splats x{grow:.2f} larger to keep coverage" if grow > 1.001 else ""
                lines.append(f"decimate {o.name}: {b:,} -> {_n(a, word)} ({_pct(a, b)}, evenly spread){extra}")
            word_all.add(word)
        data[o.name] = {"before": b, "after": a}
        tb += b
        ta += a
    if len(objs) > 1 and len(word_all) == 1:
        lines.append(f"total: {tb:,} -> {ta:,} {next(iter(word_all))} ({_pct(ta, tb)})")
    msg = _lines(lines, limit=9)
    if shared:
        msg += "\n(" + "; ".join(shared) + ")"
    changed = any(v["before"] != v["after"] for v in data.values())
    return Result(msg, data={"objects": data, "before": tb, "after": ta, "shared": bool(shared)}, changed=changed)


def lowpoly_budget(longest_side_m: float, preset: str = "low") -> int:
    per_m, lo, hi = PRESETS.get(preset, PRESETS["low"])
    if not math.isfinite(longest_side_m) or longest_side_m <= 0:
        return lo
    return int(min(max(per_m * longest_side_m, lo), hi))


@command("lowpoly", group="mesh", summary="low-poly look: decimate to a budget + flat shading",
         args=[Arg("obj", "obj", "mesh name or 'all'", kinds=("mesh",)),
               Arg("tris", "text", "triangle budget like 2000 or 2k; left out (or auto) = from size and preset",
                   default=None),
               Arg("preset", "choice", "budget per metre of the longest side: low 2000, mid 4000, high 10000",
                   default="low", choices=["low", "mid", "high"], flag=True, synonyms=_PRESET_WORDS)],
         example="lowpoly rock --preset mid")
def lowpoly_cmd(scene: Scene, obj, tris=None, preset="low"):
    objs = scene.select(obj, ("mesh",))
    who = objs[0].name if len(objs) == 1 else all_word(obj)
    word = str(tris).strip().lower() if tris is not None else None
    if word in AUTO_WORDS:
        tris = None                        # 'auto' is the budget from size and preset (recipe lowpoly's tris=auto)
    elif word in PRESETS or word in _PRESET_WORDS:
        tris, preset = None, _PRESET_WORDS.get(word, word)      # 'lowpoly rock high' = --preset high
    tris = amount_text(scene, tris, "tris", f"lowpoly {who} 2000", ("mesh",), _SHARE_HINT)
    if tris is not None:
        read_share_or_count(tris, "tris", f"lowpoly {who}")
    lines: List[str] = []
    data: Dict[str, Dict[str, int]] = {}
    for o in objs:
        m = o.data
        n = m.n_faces
        if n == 0:
            lines.append(f"lowpoly {o.name}: no triangles (no change)")
            continue
        b = scene.bounds(o)
        side = float((b[1] - b[0]).max()) if b is not None else 0.0
        if tris is None:
            budget = lowpoly_budget(side, preset)
            per_m = PRESETS[preset][0]
            why = f"{preset}: {per_m}/m x {side:.2f} m"
        else:
            val, share = read_share_or_count(tris, "tris")
            budget = max(4, int(round(val * n)) if share else int(min(round(val), 2 ** 62)))
            why = f"budget {_big(budget)}"
        info = {}
        if budget < n:
            info = _decimate_mesh(o, budget, "collapse", False, fallback=True)
            a = int(info["after"])
        else:
            a = n
        o.data.smooth = False
        if a < n:
            line = f"lowpoly {o.name}: {n:,} -> {a:,} tris ({_pct(a, n)}), flat shading ({why})"
            if info.get("fallback_from"):
                line += (f"; edge collapse stopped at {int(info['fallback_from']):,} (texture seams or borders), "
                         f"so the rest was clustered")
            elif a > budget * 1.02 + 2:
                line += f". stopped above {budget:,} (locked parts); try: decimate {o.name} {budget} --mode cluster"
            line += rig.kept_tail(scene, o)
        elif budget < n:
            line = (f"lowpoly {o.name}: {n:,} tris, could not reduce (loose, locked or non-manifold parts); "
                    f"flat shading on. Try: decimate {o.name} {budget} --mode cluster")
        else:
            line = f"lowpoly {o.name}: {n:,} tris, already under {_big(budget)}; flat shading on"
        lines.append(line)
        data[o.name] = {"before": n, "after": a, "budget": budget}
    return Result(_lines(lines, limit=9), data={"objects": data})

"""Rig commands: a rigged mesh's bones and skin weights, by hand (its kept skeleton: chimera3d/rig.py; the edits:
chimera3d/rig_edit.py). The Studio's Rig section runs them; they are not offered to the agent's models.

    bones ranger                         the skeleton: its bones, their parents, how much of the mesh each moves
    bone ranger upperarm_l turn y 40     swing a bone (and the ones after it) about its joint, fitting the skeleton
                                         into the mesh (an A-pose's arms: then weights auto and straighten)
    bone ranger hand_l move -0.03,0,0    move a joint's pivot (the mesh stays: it turns about the new place)
    weights ranger auto upperarm_l       weights from the bones, for a bone and the ones after it (or 'all')
    weights ranger paint hand_l --mode add --path "x,y,z x,y,z" --radius 0.03 --strength 0.5
    weights ranger smooth hand_l         even them out round a bone (or everywhere)
    weights ranger give index_01_l --to hand_l --children     a mitten hand: its fingers' weights to the hand
    weights ranger mirror --to right     the left side's weights copied onto the right
    straighten ranger                    bind the mesh in the rest pose (the T-pose) the fitted bones bend it into

Every bone command takes --mirror: the same on the other side's bone (hand_l and hand_r, Hand.L and Hand.R,
LeftHand and RightHand), mirrored across the skeleton's middle. Points and moves are in the object's own space, the
mesh as it is bound (the Studio's Bones and Weights views). unrig (ops/transform.py) makes a rigged mesh static.
"""
from __future__ import annotations

import math
import re
from typing import List, Optional

import numpy as np

from .. import rig_edit as RE
from ..registry import Arg, C3DError, Result, command
from ..scene import Obj, Scene

RIG_OBJ = Arg("obj", "obj", "the rigged mesh", kinds=("mesh",))
AXES = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1), "+x": (1, 0, 0), "+y": (0, 1, 0), "+z": (0, 0, 1),
        "-x": (-1, 0, 0), "-y": (0, -1, 0), "-z": (0, 0, -1)}


def rigged(scene: Scene, name: str) -> Obj:
    """The mesh of that name with a kept skeleton the rig tools can edit; C3DError saying why not."""
    o = scene.get(name, ("mesh",))
    if scene.rig_of(o) is None:
        why = ""
        meta = o.meta.get("rig") if isinstance(o.meta, dict) else None
        if isinstance(meta, dict):
            dropped = meta.get("dropped")
            if isinstance(dropped, str) and dropped:
                why = f" ({dropped} dropped it: undo brings it back)"
            else:
                why = " (its file had one, which was not kept: open the file again)"
        raise C3DError(f"{o.name} has no skeleton{why}. Bones and weights come with a rigged .glb (a character)")
    RE.skeleton(scene, o)                          # (one the rig tools cannot edit says so here)
    return o


def _vec(text, what: str) -> np.ndarray:
    t = str(text).strip().lower()
    if t in AXES:
        return np.array(AXES[t], dtype=np.float64)
    parts = [p for p in re.split(r"[,\s]+", t) if p]
    try:
        v = np.array([float(p) for p in parts], dtype=np.float64)
    except ValueError:
        v = np.zeros(0)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise C3DError(f"{what}: give x, y, z or three numbers like 0,1,0 (got '{text}')")
    return v


def _names(sk: RE.Skeleton, idx) -> str:
    names = [sk.joint_names[i] for i in idx]
    return ", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")


def _fmt(v) -> str:
    return ",".join(f"{x:.4g}" for x in v)


# =============================================================================================== bones

@command("bones", group="rig", summary="list a rigged mesh's bones, or show one: bones ranger hand_l",
         args=[RIG_OBJ, Arg("bone", "str", "a bone's name", default=None)], mutates=False,
         example="bones ranger")
def bones_cmd(scene: Scene, obj, bone=None):
    o = rigged(scene, obj)
    m, sk = o.data, RE.skeleton(scene, o)
    d = RE.dense(m.joints, m.weights, sk.n_joints)
    moves = (d > 0.05).sum(axis=0)
    heads = RE.bind_heads(sk)
    fitted = set(RE.fitted_joints(sk))
    names = sk.joint_names
    if bone is not None:
        j = sk.find(bone)
        pj = sk.parent_joint(j)
        kids = [k for k in range(sk.n_joints) if sk.parent_joint(k) == j]
        mj = int(RE.mirror_joints(sk)[j])
        lines = [f"{names[j]} on {o.name}: joint at {_fmt(heads[j])} (object space, bind pose)",
                 f"parent {names[pj] if pj is not None else '(none: the top)'}; children "
                 f"{', '.join(names[k] for k in kids) or '(none)'}",
                 f"moves {int(moves[j]):,} of {m.n_verts:,} vertices (weight over 0.05); "
                 f"strongest on {int((d.argmax(axis=1) == j).sum()):,}"]
        if mj != j:
            lines.append(f"the other side: {names[mj]}")
        if j in fitted:
            lines.append("fitted into the mesh since it was bound (straighten binds it where it is)")
        return Result("\n".join(lines), data={"bone": names[j], "head": heads[j].tolist(),
                                              "parent": names[pj] if pj is not None else None,
                                              "children": [names[k] for k in kids], "vertices": int(moves[j])})
    depth = [0] * sk.n_joints
    for j in range(sk.n_joints):
        p = sk.parent_joint(j)
        depth[j] = depth[p] + 1 if p is not None else 0
    lines = [f"{o.name}: {sk.n_joints} bones, {len(sk.clips)} animation{'s' if len(sk.clips) != 1 else ''}"
             + (f" ({', '.join(c.name for c in sk.clips[:6])}{' ...' if len(sk.clips) > 6 else ''})"
                if sk.clips else "")]
    if fitted:
        lines.append(f"fitted into the mesh: {_names(sk, sorted(fitted))} (straighten binds them where they are)")
    rows = []
    for j in range(sk.n_joints):
        rows.append(f"{'  ' * min(depth[j], 8)}{names[j]}" + (f" ({int(moves[j]):,})" if moves[j] else ""))
    shown = rows if len(rows) <= 80 else rows[:80] + [f"... {len(rows) - 80} more"]
    lines += shown
    lines.append("(numbers: vertices each bone moves. 'bones <obj> <bone>' shows one)")
    return Result("\n".join(lines), data={"bones": names, "clips": [c.name for c in sk.clips],
                                          "fitted": [names[i] for i in sorted(fitted)]})


@command("bone", group="rig", summary="fit a bone: bone ranger upperarm_l turn y 40",
         args=[RIG_OBJ, Arg("bone", "str", "the bone's name"),
               Arg("how", "choice", "turn: swing it and the bones after it about its joint (fits the skeleton into "
                                    "the mesh); move: move its joint, the pivot (the mesh stays)",
                   choices=["turn", "move"], synonyms={"rotate": "turn", "swing": "turn", "aim": "turn",
                                                       "shift": "move", "slide": "move"}),
               Arg("amount", "str", "turn: the axis (x, y, z or 0,1,0); move: how far, x,y,z in metres"),
               Arg("degrees", "float", "turn: how far, in degrees", default=None),
               Arg("mirror", "bool", "the same on the other side's bone", default=False, flag=True),
               Arg("alone", "bool", "move: the bones after it stay where they are", default=False, flag=True)],
         example="bone ranger upperarm_l turn y 40 --mirror")
def bone_cmd(scene: Scene, obj, bone, how, amount, degrees=None, mirror=False, alone=False):
    o = rigged(scene, obj)
    sk = RE.skeleton(scene, o)
    j = sk.find(bone)
    if how == "turn":
        axis = _vec(amount, "turn axis")
        if degrees is None or not math.isfinite(float(degrees)):
            raise C3DError(f"how far? bone {o.name} {sk.joint_names[j]} turn {amount} 30 (degrees)")
        done = RE.turn(scene, o, j, axis, float(degrees), mirror=bool(mirror))
        what = f"turned {_names(sk, done)} by {float(degrees):g} degrees about {amount}"
        follow = len(sk.subtree_joints(j)) - 1
        if follow:
            what += f" (and the {follow} bone{'s' if follow != 1 else ''} after {'each' if len(done) > 1 else 'it'})"
        tip = ("in the bind pose: the rest pose (T-pose), which is what shows and exports, now bends the mesh to it; "
               "straighten binds it there")
    else:
        d = _vec(amount, "move")
        if np.linalg.norm(d) > 10:
            raise C3DError("that moves the joint over 10 metres: give metres, like -0.03,0,0 (3 cm)")
        done = RE.move(scene, o, j, d, children=not alone, mirror=bool(mirror))
        what = f"moved {_names(sk, done)}'s joint by {_fmt(d)} m" + (" (mirrored on the other side)"
                                                                      if len(done) > 1 else "")
        tip = ("the mesh stays and turns about the new place" + ("; the bones after it stayed put" if alone else
                                                                  "; the bones after it moved with it"))
    if mirror and len(done) == 1:
        tip += f"; {sk.joint_names[j]} has no other side, so it alone changed"
    return Result(f"bone {o.name}: {what}. {tip}", data={"bones": [sk.joint_names[i] for i in done], "how": how})


@command("straighten", group="rig", summary="bend a rigged mesh into its rest pose (A-pose to T-pose)",
         args=[RIG_OBJ], example="straighten ranger")
def straighten_cmd(scene: Scene, obj):
    o = rigged(scene, obj)
    sk = RE.skeleton(scene, o)
    fitted, moved = RE.straighten(scene, o)
    if not fitted:
        return Result(f"straighten {o.name}: it is already in its rest pose (no bone was fitted since it was bound)",
                      changed=False)
    return Result(f"straighten {o.name}: bent into the rest pose and bound there ({_names(sk, fitted)} had been "
                  f"fitted; the mesh as bound moved {moved:.3g} m at most)",
                  data={"moved": moved, "bones": [sk.joint_names[i] for i in fitted]})


# =============================================================================================== weights

def _path(text: str) -> np.ndarray:
    pts = []
    for tok in re.split(r"[;\s]+", str(text).strip()):
        if not tok:
            continue
        v = [p for p in tok.split(",") if p != ""]
        try:
            xyz = [float(x) for x in v]
        except ValueError:
            xyz = []
        if len(xyz) != 3 or not all(math.isfinite(x) for x in xyz):
            raise C3DError(f"--path: points like \"0.7,0,1.4 0.72,0,1.41\" (x,y,z, a space between them); got '{tok}'")
        pts.append(xyz)
    if not pts:
        raise C3DError("--path: where to paint, points like \"0.7,0,1.4 0.72,0,1.41\" (x,y,z in object space)")
    if len(pts) > 20000:
        raise C3DError("--path: at most 20,000 points")
    return np.array(pts, dtype=np.float64)


def _bones(sk: RE.Skeleton, text: Optional[str], children: bool) -> Optional[List[int]]:
    if text is None or str(text).strip().lower() in ("all", "*", "everything", ""):
        return None
    out: List[int] = []
    for t in re.split(r"[,\s]+", str(text).strip()):
        if t:
            j = sk.find(t)
            out += sk.subtree_joints(j) if children else [j]
    return list(dict.fromkeys(out))


@command("weights", group="rig", summary="skin weights: auto, paint, smooth, give, mirror, clean",
         args=[RIG_OBJ,
               Arg("how", "choice", "auto: from where the bones are; paint: a brush stroke (--path); smooth; give: "
                                    "a bone's weights to another (--to); mirror: one side onto the other (--to "
                                    "right|left); clean: drop tiny weights",
                   choices=["auto", "paint", "smooth", "give", "mirror", "clean"],
                   synonyms={"brush": "paint", "draw": "paint", "even": "smooth", "blur": "smooth",
                             "move": "give", "transfer": "give", "heat": "auto", "automatic": "auto"}),
               Arg("bone", "str", "the bone (auto and smooth: and the bones after it with --children; 'all' for "
                                  "every bone)", default=None),
               Arg("mode", "choice", "paint: add (toward 1), subtract (toward 0), set (toward --value) or smooth",
                   default="add", choices=["add", "subtract", "set", "smooth"], flag=True,
                   synonyms={"sub": "subtract", "remove": "subtract", "minus": "subtract"}),
               Arg("path", "str", "paint: the stroke, points x,y,z in object space with spaces between", default=None,
                   flag=True, show="points"),
               Arg("radius", "float", "paint: the brush radius in metres", default=0.03, flag=True),
               Arg("strength", "float", "paint and smooth: 0-1", default=0.5, flag=True),
               Arg("value", "float", "paint --mode set: the weight to set (0-1)", default=1.0, flag=True),
               Arg("to", "str", "give: the bone that takes them; mirror: the side that gets the copy (right or left)",
                   default=None, flag=True, show="name"),
               Arg("children", "bool", "the bone and the bones after it", default=True, flag=True),
               Arg("times", "int", "smooth: passes", default=3, flag=True),
               Arg("below", "float", "clean: drop weights under this", default=0.01, flag=True),
               Arg("mirror", "bool", "paint: on the other side's bone too", default=False, flag=True)],
         example="weights ranger auto upperarm_l --mirror")
def weights_cmd(scene: Scene, obj, how, bone=None, mode="add", path=None, radius=0.03, strength=0.5, value=1.0,
                to=None, children=True, times=3, below=0.01, mirror=False):
    o = rigged(scene, obj)
    m = o.data
    sk = RE.skeleton(scene, o)
    if how in ("paint", "auto", "smooth", "mirror"):
        pos, nrm, _ = RE.bind_pose(scene, o)              # (weights live on the mesh as it is bound)
    if how == "paint":
        if bone is None:
            raise C3DError(f"which bone? weights {o.name} paint hand_l --path \"x,y,z x,y,z\"")
        j = sk.find(bone)
        pts = _path(path) if path is not None else None
        if pts is None:
            raise C3DError(f"where? weights {o.name} paint {sk.joint_names[j]} --path \"x,y,z x,y,z\" "
                           f"(points on the mesh, object space)")
        jo, wo, changed = RE.paint(pos, m.faces, m.joints, m.weights, sk, j, mode, pts, float(radius),
                                   float(strength), float(value), mirror=bool(mirror))
        RE.set_weights(scene, o, jo, wo)
        side = ""
        if mirror:
            mj = int(RE.mirror_joints(sk)[j])
            side = f" and {sk.joint_names[mj]}" if mj != j else " (both sides)"
        return Result(f"weights {o.name}: painted {sk.joint_names[j]}{side} ({mode}, radius {float(radius):g} m, "
                      f"strength {float(strength):g}): {changed:,} vertices changed",
                      data={"changed": changed}, changed=changed > 0)
    if how == "auto":
        if mirror and bone is not None:
            j = sk.find(bone)
            mj = int(RE.mirror_joints(sk)[j])
            if mj != j:
                bone = f"{sk.joint_names[j]},{sk.joint_names[mj]}"
        chosen = _bones(sk, bone, bool(children))
        jo, wo, info = RE.auto_weights(pos, m.faces, nrm, m.joints, m.weights, sk, bones=chosen)
        RE.set_weights(scene, o, jo, wo)
        where = "everywhere" if chosen is None else f"round {_names(sk, chosen)}"
        tail = f"; {info['unseen']:,} vertices saw no bone and took their neighbours'" if info["unseen"] else ""
        return Result(f"weights {o.name}: worked out from the bones {where}: {info['changed']:,} vertices "
                      f"changed{tail}", data=info)
    if how == "smooth":
        chosen = _bones(sk, bone, bool(children))
        jo, wo, changed = RE.smooth_weights(pos, m.faces, m.joints, m.weights, sk, chosen,
                                            times=int(times), strength=float(strength))
        RE.set_weights(scene, o, jo, wo)
        where = "everywhere" if chosen is None else f"round {_names(sk, chosen)}"
        return Result(f"weights {o.name}: smoothed {where}, {int(times)} pass{'es' if int(times) != 1 else ''}: "
                      f"{changed:,} vertices changed", data={"changed": changed}, changed=changed > 0)
    if how == "give":
        if bone is None or to is None:
            raise C3DError(f"weights {o.name} give <bone> --to <bone>: like weights {o.name} give index_01_l "
                           f"--to hand_l (a mitten hand)")
        jt = sk.find(to)
        src = _bones(sk, bone, bool(children)) or []
        src = [b for b in src if b != jt]
        jo, wo, changed = RE.give_weights(m.joints, m.weights, sk, src, jt)
        if mirror:
            mt = int(RE.mirror_joints(sk)[jt])
            msrc = [int(RE.mirror_joints(sk)[b]) for b in src]
            jo2, wo2, ch2 = RE.give_weights(jo, wo, sk, [b for b in msrc if b != mt], mt)
            if mt != jt:
                jo, wo, changed = jo2, wo2, changed + ch2
        RE.set_weights(scene, o, jo, wo)
        return Result(f"weights {o.name}: gave {_names(sk, src)}'s weights to {sk.joint_names[jt]}"
                      + (" (and the same on the other side)" if mirror else "") + f": {changed:,} vertices",
                      data={"changed": changed}, changed=changed > 0)
    if how == "mirror":
        side = (to or "").strip().lower()
        if side not in ("right", "left", "r", "l"):
            raise C3DError(f"which side gets the copy? weights {o.name} mirror --to right (the left side's weights "
                           f"copied onto the right) or --to left")
        side = "right" if side in ("right", "r") else "left"
        jo, wo, changed = RE.mirror_weights(pos, m.joints, m.weights, sk, side)
        RE.set_weights(scene, o, jo, wo)
        other = "left" if side == "right" else "right"
        return Result(f"weights {o.name}: the {other} side's weights copied onto the {side}, bones swapped: "
                      f"{changed:,} vertices", data={"changed": changed}, changed=changed > 0)
    # clean
    d = RE.dense(m.joints, m.weights, sk.n_joints)
    tiny = int(((d > 0) & (d < float(below))).sum())
    jo, wo = RE.sparse(d, floor=float(below))
    RE.set_weights(scene, o, jo, wo)
    return Result(f"weights {o.name}: dropped {tiny:,} weights under {float(below):g}, each vertex's four strongest "
                  f"kept and evened to add up to 1", data={"dropped": tiny}, changed=tiny > 0)

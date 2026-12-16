"""Editing a kept skeleton by hand: its bones and skin weights (the bones, bone, weights and straighten commands in
ops/rig_ops.py, and the Studio's Rig section). chimera3d/rig.py keeps the skeleton and says how every other command
and every export treats it; this module works on the same data and leaves it in the same form.

What rig.py keeps (its docstring has the whole of it): per vertex ``Mesh.joints`` and ``Mesh.weights`` (four bones
each, indices into the mesh's skin's joints), the skeleton as a glTF fragment in ``Scene.rigs[key]`` (the nodes with
their rest pose, the skins' inverse bind matrices, the animations), and ``meta['rig']['root']``, rig space (the file's
glTF world in its rest pose) to the object's local space. A mesh's vertices are always its rest pose's skin.

The Rig tools see it in the object's own space, as the rig editor did (``Skeleton``, made by ``skeleton(scene, o)``):
the skeleton's nodes (parents first) with their rest pose, the mesh's skin's joints, each joint's bind frame (where
the mesh was bound to it: ``root @ inverse(inverse bind matrix)``) and the animations. The mesh as it is bound
(``bind_pose``) is its rest pose's skin undone (rig.inverse_skin); in a skeleton whose bind pose is its rest pose (any
Blender export, and every skeleton after straighten) the two are one and the same.

What the edits change:

* fitting the skeleton into the mesh (``turn``: a bone and the ones after it swing about its joint) changes the bind
  pose only: the skins' inverse bind matrices. The skeleton keeps its rest pose, so the animations stay right, and the
  mesh as bound stays where it is; its rest pose (its vertices, what is shown, exported and saved) bends to the bones,
  which straighten makes the bind pose too.
* moving a joint (``move``) moves the pivot: the joint's place in the skeleton (its node's translation and its
  animations' translation keys, in its parent's frame) and its bind frame move together, so the mesh stays and turns
  about the new place.
* weights: painted with a brush (``paint``), smoothed, given to another bone, mirrored, worked out from the bones
  (``auto_weights``: bone heat, after Baran and Popovic 2007, with a voxel solid for what a bone can see) or cleaned.
  A skeleton bound in its rest pose shows no change in the mesh; one with fitted bones shows it in the rest pose.
* straighten: every inverse bind matrix becomes its joint's rest pose's, so the mesh as bound is the mesh as shown.

A skeleton edit applies to the whole copy of the skeleton (rig.py's (key, inst): every mesh of the character); its
fragment is written again, compact, under the same key, or under a new one for this copy when another copy (a
duplicate) shares it. Every mesh of the copy is skinned again from its bind pose (``_reskin``). Edits are made in
the edited mesh's object space and carried into rig space through its root.
"""
from __future__ import annotations

import copy
import functools
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import rig as RG
from .scene import C3DError, Mesh, Obj, Scene, normal_matrix

PATHS = ("translation", "rotation", "scale")
PATH_SIZE = (3, 4, 3)
INTERPS = ("LINEAR", "STEP", "CUBICSPLINE")
INFLUENCES = 4                      # bones a vertex keeps (glTF's JOINTS_0, all three.js uses)
LEAF_WORDS = ("leaf", "_end", ".end", "end_", "nub", "tip")     # end markers: never given weight by the heat
SAME = 1e-9                         # a vertex whose blended bone matrix moved less than this stays where it is


# =============================================================================================== data

@dataclass
class Clip:
    """One animation: channels (C,6) int64 rows (node, path 0 t/1 r/2 s, interpolation 0 LINEAR/1 STEP/2
    CUBICSPLINE, first time, key count, first value), with every channel's key times in ``times`` and its values in
    ``values`` (CUBICSPLINE: in-tangent, value, out-tangent for each key, as glTF stores them)."""
    name: str
    channels: np.ndarray
    times: np.ndarray
    values: np.ndarray

    def __post_init__(self):
        self.channels = np.ascontiguousarray(np.asarray(self.channels, dtype=np.int64).reshape(-1, 6))
        self.times = np.ascontiguousarray(np.asarray(self.times, dtype=np.float32).reshape(-1))
        self.values = np.ascontiguousarray(np.asarray(self.values, dtype=np.float32).reshape(-1))

    @property
    def start(self) -> float:
        return float(self.times.min()) if len(self.times) else 0.0

    @property
    def end(self) -> float:
        return float(self.times.max()) if len(self.times) else 0.0

    @property
    def duration(self) -> float:
        return max(self.end - min(self.start, 0.0), 0.0)

    def keys(self, c: int) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """(times, values (K, comps or 3*comps), path, interpolation) of channel c."""
        node, path, interp, t0, nt, v0 = (int(x) for x in self.channels[c])
        comps = PATH_SIZE[path] * (3 if interp == 2 else 1)
        return (self.times[t0:t0 + nt], self.values[v0:v0 + nt * comps].reshape(nt, comps), path, interp)


@dataclass
class Skeleton:
    """A kept skeleton as the Rig tools see it, in one mesh's object space (``skeleton``): nodes parents first,
    ``parents[k]`` (-1: a top node), ``rest[k]`` each node's own transform as the file has it (translation, rotation
    quaternion x,y,z,w and scale, in glTF's axes: a node's own transform does not care), ``joints`` the mesh's skin's
    joints as node indices, ``bind`` (J,4,4) each joint's bind frame in object space, ``top`` the top nodes' parent
    space (rig space) to object space (the root), ``clips`` the animations. ``blob[k]``: node k's index in the kept
    fragment (rig.py)."""
    nodes: List[str]
    parents: np.ndarray                  # (K,) int32, -1 for a top node; always before its children
    rest: np.ndarray                     # (K,10) float64: translation, rotation (x,y,z,w), scale
    joints: np.ndarray                   # (J,) int32: the skin's joints as node indices
    bind: np.ndarray                     # (J,4,4) float64, object space
    top: np.ndarray                      # (4,4) float64: rig space -> object space
    clips: List[Clip] = field(default_factory=list)
    blob: List[int] = field(default_factory=list)

    def __post_init__(self):
        self.nodes = [str(n) for n in self.nodes]
        self.parents = np.ascontiguousarray(np.asarray(self.parents, dtype=np.int32).reshape(-1))
        self.rest = np.ascontiguousarray(np.asarray(self.rest, dtype=np.float64).reshape(-1, 10))
        self.joints = np.ascontiguousarray(np.asarray(self.joints, dtype=np.int32).reshape(-1))
        self.bind = np.ascontiguousarray(np.asarray(self.bind, dtype=np.float64).reshape(-1, 4, 4))
        self.top = np.ascontiguousarray(np.asarray(self.top, dtype=np.float64).reshape(4, 4))
        if not self.blob:
            self.blob = list(range(len(self.nodes)))

    # ---- shape
    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_joints(self) -> int:
        return int(len(self.joints))

    @property
    def joint_names(self) -> List[str]:
        return [self.nodes[int(k)] for k in self.joints]

    def copy(self) -> "Skeleton":
        return copy.deepcopy(self)

    def check(self) -> None:
        """C3DError when the arrays do not fit together (a damaged scene or file)."""
        k, j = self.n_nodes, self.n_joints
        ok = (len(self.parents) == k and self.rest.shape == (k, 10) and self.bind.shape == (j, 4, 4) and j > 0
              and np.isfinite(self.rest).all() and np.isfinite(self.bind).all() and np.isfinite(self.top).all())
        if ok and k:
            p = self.parents.astype(np.int64)
            ok = bool(((p >= -1) & (p < np.arange(k))).all())
        if ok and j:
            ok = bool((self.joints >= 0).all() and (self.joints < k).all()) and len(set(self.joints.tolist())) == j
        if ok:
            for c in self.clips:
                ch = c.channels
                if len(ch) and not ((ch[:, 0] >= 0).all() and (ch[:, 0] < k).all() and (ch[:, 1] >= 0).all()
                                    and (ch[:, 1] <= 2).all() and (ch[:, 2] >= 0).all() and (ch[:, 2] <= 2).all()
                                    and (ch[:, 3] >= 0).all() and (ch[:, 4] >= 1).all()
                                    and (ch[:, 3] + ch[:, 4] <= len(c.times)).all() and (ch[:, 5] >= 0).all()):
                    ok = False
                    break
                for r in range(len(ch)):
                    comps = PATH_SIZE[int(ch[r, 1])] * (3 if int(ch[r, 2]) == 2 else 1)
                    if int(ch[r, 5]) + int(ch[r, 4]) * comps > len(c.values):
                        ok = False
                        break
                if not ok:
                    break
        if not ok:
            raise C3DError("a skeleton whose parts do not fit together")

    # ---- names
    def joint_of_node(self) -> Dict[int, int]:
        return {int(n): i for i, n in enumerate(self.joints)}

    def find(self, name: str) -> int:
        """A joint by name (case and _/- don't matter, nor a 'mixamorig:'-style prefix); C3DError naming the close
        ones otherwise."""
        names = self.joint_names
        if name in names:
            return names.index(name)

        def key(s: str) -> str:
            s = str(s).strip().lower().replace("-", "_")
            return s.split(":")[-1]
        want = key(name)
        hits = [i for i, n in enumerate(names) if key(n) == want]
        if len(hits) == 1:
            return hits[0]
        import difflib
        close = difflib.get_close_matches(want, [key(n) for n in names], n=4, cutoff=0.6)
        hint = f" (close: {', '.join(names[[key(n) for n in names].index(c)] for c in close)})" if close else ""
        raise C3DError(f"no bone '{name}' in this skeleton{hint}. 'bones <object>' lists them")

    def children(self) -> List[List[int]]:
        out: List[List[int]] = [[] for _ in range(self.n_nodes)]
        for k, p in enumerate(self.parents):
            if p >= 0:
                out[int(p)].append(k)
        return out

    def subtree_nodes(self, node: int) -> List[int]:
        """Node and every node under it."""
        kids = self.children()
        out, stack = [], [int(node)]
        while stack:
            n = stack.pop()
            out.append(n)
            stack.extend(kids[n])
        return out

    def subtree_joints(self, j: int) -> List[int]:
        """Joint j and every joint under it (joint indices)."""
        jon = self.joint_of_node()
        return [jon[n] for n in self.subtree_nodes(int(self.joints[j])) if n in jon]

    def parent_joint(self, j: int) -> Optional[int]:
        """The nearest joint above joint j (None for the top one)."""
        jon = self.joint_of_node()
        p = int(self.parents[int(self.joints[j])])
        while p >= 0:
            if p in jon:
                return jon[p]
            p = int(self.parents[p])
        return None


# =============================================================================================== math

def quat_mats(q: np.ndarray) -> np.ndarray:
    """(...,4) quaternions x,y,z,w (normalised here) -> (...,3,3)."""
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(n > 1e-12, q / np.where(n > 1e-12, n, 1.0), np.array([0.0, 0.0, 0.0, 1.0]))
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3))
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - z * w)
    m[..., 0, 2] = 2 * (x * z + y * w)
    m[..., 1, 0] = 2 * (x * y + z * w)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - x * w)
    m[..., 2, 0] = 2 * (x * z - y * w)
    m[..., 2, 1] = 2 * (y * z + x * w)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def mat_quat(m: np.ndarray) -> np.ndarray:
    """(3,3) rotation -> quaternion x,y,z,w (w >= 0)."""
    m = np.asarray(m, dtype=np.float64)
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-12)) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-12)) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-12)) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    q /= max(np.linalg.norm(q), 1e-12)
    return -q if q[3] < 0 else q


def trs_mats(trs: np.ndarray) -> np.ndarray:
    """(K,10) translation, rotation x,y,z,w, scale -> (K,4,4) = T @ R @ S."""
    trs = np.asarray(trs, dtype=np.float64).reshape(-1, 10)
    out = np.zeros((len(trs), 4, 4))
    out[:, :3, :3] = quat_mats(trs[:, 3:7]) * trs[:, None, 7:10]
    out[:, :3, 3] = trs[:, 0:3]
    out[:, 3, 3] = 1.0
    return out


def decompose(m: np.ndarray) -> Optional[np.ndarray]:
    """A 4x4 as translation, rotation, scale (10 floats), or None when it shears (no TRS can hold it)."""
    m = np.asarray(m, dtype=np.float64)
    lin = m[:3, :3]
    s = np.linalg.norm(lin, axis=0)
    if not (s > 1e-12).all():
        return None
    r = lin / s
    if np.linalg.det(r) < 0:
        s[0] = -s[0]
        r[:, 0] = -r[:, 0]
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-6):
        return None
    return np.concatenate([m[:3, 3], mat_quat(r), s])


def rotation_about(axis: Sequence[float], degrees: float, point: Sequence[float]) -> np.ndarray:
    """4x4 turning by degrees about a line through point (right hand rule about axis)."""
    a = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(a)
    if not n > 1e-12 or not math.isfinite(degrees):
        raise C3DError("the turn needs an axis like x, y, z or 0,1,0 and a number of degrees")
    a = a / n
    t = math.radians(degrees)
    c, s = math.cos(t), math.sin(t)
    x, y, z = a
    r = np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                  [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                  [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])
    p = np.asarray(point, dtype=np.float64)
    out = np.eye(4)
    out[:3, :3] = r
    out[:3, 3] = p - r @ p
    return out


def slerp(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
    else:
        th = math.acos(min(d, 1.0))
        q = (math.sin((1 - a) * th) * q0 + math.sin(a * th) * q1) / math.sin(th)
    return q / max(np.linalg.norm(q), 1e-12)


def sample(clip: Clip, c: int, t: float) -> np.ndarray:
    """Channel c of clip at time t (held before the first key and after the last)."""
    times, vals, path, interp = clip.keys(c)
    n = PATH_SIZE[path]
    if len(times) == 0:
        return np.zeros(n)
    if interp == 2:                                   # CUBICSPLINE: in-tangent, value, out-tangent
        v = vals[:, n:2 * n].astype(np.float64)
    else:
        v = vals.astype(np.float64)
    if t <= times[0] or len(times) == 1:
        out = v[0]
    elif t >= times[-1]:
        out = v[-1]
    else:
        i = int(np.searchsorted(times, t, side="right")) - 1
        i = min(max(i, 0), len(times) - 2)
        t0, t1 = float(times[i]), float(times[i + 1])
        a = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        if interp == 1:
            out = v[i]
        elif interp == 2:
            dt = t1 - t0
            p0, p1 = v[i], v[i + 1]
            m0 = vals[i, 2 * n:3 * n].astype(np.float64) * dt
            m1 = vals[i + 1, 0:n].astype(np.float64) * dt
            a2, a3 = a * a, a * a * a
            out = (2 * a3 - 3 * a2 + 1) * p0 + (a3 - 2 * a2 + a) * m0 + (-2 * a3 + 3 * a2) * p1 + (a3 - a2) * m1
        elif path == 1:
            out = slerp(v[i], v[i + 1], a)
        else:
            out = v[i] + a * (v[i + 1] - v[i])
    if path == 1:
        out = out / max(np.linalg.norm(out), 1e-12)
    return np.asarray(out, dtype=np.float64)


def pose_trs(sk: Skeleton, clip: Optional[Clip] = None, t: float = 0.0) -> np.ndarray:
    """(K,10) each node's transform: the rest pose, with the clip's channels at time t in their place."""
    trs = sk.rest.copy()
    if clip is not None:
        for c in range(len(clip.channels)):
            node, path = int(clip.channels[c, 0]), int(clip.channels[c, 1])
            off = (0, 3, 7)[path]
            trs[node, off:off + PATH_SIZE[path]] = sample(clip, c, t)
    return trs


def node_worlds(sk: Skeleton, trs: Optional[np.ndarray] = None) -> np.ndarray:
    """(K,4,4) each node's frame in object space for a pose (default the rest pose)."""
    loc = trs_mats(sk.rest if trs is None else trs)
    out = np.empty_like(loc)
    for k, p in enumerate(sk.parents):
        out[k] = (out[p] if p >= 0 else sk.top) @ loc[k]
    return out


def skin_mats(sk: Skeleton, worlds: np.ndarray) -> np.ndarray:
    """(J,4,4): how each joint moves what is bound to it, for node frames `worlds`."""
    return worlds[sk.joints] @ np.linalg.inv(sk.bind)


def skin(positions: np.ndarray, joints: np.ndarray, weights: np.ndarray, mats: np.ndarray,
         normals: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Linear blend skinning: positions (and normals) moved by the weighted joint matrices."""
    p = np.asarray(positions, dtype=np.float64)
    j = np.asarray(joints, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    blend = np.einsum("nk,nkij->nij", w, mats[j])            # (N,4,4)
    out = np.einsum("nij,nj->ni", blend[:, :3, :3], p) + blend[:, :3, 3]
    nrm = None
    if normals is not None and len(normals) == len(p):
        nrm = np.einsum("nij,nj->ni", blend[:, :3, :3], np.asarray(normals, dtype=np.float64))
        ln = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = np.where(ln > 1e-12, nrm / np.where(ln > 1e-12, ln, 1.0), np.array([0.0, 0.0, 1.0]))
    return out, nrm


def bind_heads(sk: Skeleton) -> np.ndarray:
    """(J,3) where each joint sits in the bind pose (object space)."""
    return sk.bind[:, :3, 3].copy()


def fitted_joints(sk: Skeleton, tol: float = 1e-4) -> List[int]:
    """Joints whose bind frame is not their rest frame (fitted into the mesh since it was bound, or bound so in its
    file: straighten binds them where they are)."""
    w = node_worlds(sk)[sk.joints]
    diff = np.abs(w - sk.bind).reshape(len(w), -1).max(axis=1)
    scale = max(1.0, float(np.abs(sk.bind[:, :3, 3]).max()) if sk.n_joints else 1.0)
    return [int(i) for i in np.flatnonzero(diff > tol * scale)]


def segments(sk: Skeleton) -> Tuple[np.ndarray, np.ndarray]:
    """(heads (J,3), tails (J,3)) of each bone in the bind pose: from its joint to the middle of the joints right
    under it; a joint with none points on the way its parent pointed, half as far."""
    heads = bind_heads(sk)
    kids = sk.children()
    jon = sk.joint_of_node()
    tails = heads.copy()
    for j in range(sk.n_joints):
        stack = list(kids[int(sk.joints[j])])
        under = []
        while stack:                       # the first joints under it (past any nodes that are not joints)
            n = stack.pop()
            if n in jon:
                under.append(jon[n])
            else:
                stack.extend(kids[n])
        if under:
            tails[j] = heads[under].mean(axis=0)
        else:
            pj = sk.parent_joint(j)
            if pj is not None:
                tails[j] = heads[j] + 0.5 * (heads[j] - heads[pj])
            else:
                tails[j] = heads[j] + np.array([0.0, 0.0, 0.05])
    return heads, tails


def is_leaf_name(name: str) -> bool:
    n = name.lower()
    return any(w in n for w in LEAF_WORDS)


# =============================================================================================== mirror

_SIDE_RULES = [
    (re.compile(r"^(.*[_.\-])([lL])$"), {"l": "r", "L": "R"}),                     # hand_l, Hand.L
    (re.compile(r"^(.*[_.\-])([rR])$"), {"r": "l", "R": "L"}),
    (re.compile(r"^(.*[_.\-])([lL])([_.\-].*)$"), {"l": "r", "L": "R"}),           # hand_l_end, x_L_y
    (re.compile(r"^(.*[_.\-])([rR])([_.\-].*)$"), {"r": "l", "R": "L"}),
    (re.compile(r"^([lL])([_.\-].*)$"), {"l": "r", "L": "R"}),                     # L_hand
    (re.compile(r"^([rR])([_.\-].*)$"), {"r": "l", "R": "L"}),
    (re.compile(r"^(.*?)(Left|LEFT|left)(.*)$"), {"Left": "Right", "LEFT": "RIGHT", "left": "right"}),
    (re.compile(r"^(.*?)(Right|RIGHT|right)(.*)$"), {"Right": "Left", "RIGHT": "LEFT", "right": "left"}),
]


def mirror_name(name: str) -> Optional[str]:
    """The other side's name: hand_l -> hand_r, index_04_leaf_l -> index_04_leaf_r, Hand.L -> Hand.R,
    mixamorig:LeftArm -> mixamorig:RightArm, L_thigh -> R_thigh; None for a bone in the middle."""
    for rx, swap in _SIDE_RULES:
        m = rx.match(name)
        if not m:
            continue
        g = list(m.groups())
        for i, part in enumerate(g):
            if part in swap:
                g[i] = swap[part]
                return "".join(g)
    return None


def mirror_joints(sk: Skeleton) -> np.ndarray:
    """(J,) each joint's other-side joint (itself for one in the middle, or without a partner)."""
    names = sk.joint_names
    at = {n: i for i, n in enumerate(names)}
    out = np.arange(len(names))
    for i, n in enumerate(names):
        m = mirror_name(n)
        if m is not None and m in at:
            out[i] = at[m]
    return out


def mirror_x(sk: Skeleton) -> float:
    """The skeleton's middle (object-space x): halfway between left and right joints in the bind pose."""
    mj = mirror_joints(sk)
    heads = bind_heads(sk)
    pairs = [i for i in range(sk.n_joints) if mj[i] != i]
    if pairs:
        return float(np.median([(heads[i, 0] + heads[mj[i], 0]) / 2 for i in pairs]))
    return float(heads[0, 0]) if sk.n_joints else 0.0


def mirror_axis(axis: np.ndarray) -> np.ndarray:
    """A turn's axis on the other side of the x = const mirror (an axial vector: (x, -y, -z))."""
    a = np.asarray(axis, dtype=np.float64)
    return np.array([a[0], -a[1], -a[2]])


def mirror_move(d: np.ndarray) -> np.ndarray:
    """A joint's move on the other side of the x = const mirror: (-x, y, z)."""
    v = np.asarray(d, dtype=np.float64)
    return np.array([-v[0], v[1], v[2]])


# =============================================================================================== weights

def dense(joints: np.ndarray, weights: np.ndarray, n_joints: int) -> np.ndarray:
    """(N, n_joints) float64 weights from the four-per-vertex arrays."""
    j = np.asarray(joints, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    n = len(j)
    out = np.zeros((n, n_joints))
    if n:
        np.add.at(out, (np.repeat(np.arange(n), j.shape[1]), np.clip(j, 0, n_joints - 1).reshape(-1)),
                  w.reshape(-1))
    return out


def sparse(d: np.ndarray, keep: int = INFLUENCES, floor: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Each row's `keep` strongest bones, scaled to add up to 1: (joints uint16 (N,keep), weights float32). A row with
    nothing left keeps its strongest bone. Weights at or below floor are dropped first."""
    d = np.asarray(d, dtype=np.float64)
    n, jn = d.shape
    d = np.where(np.isfinite(d) & (d > floor), d, 0.0)
    k = min(keep, jn)
    idx = np.argsort(-d, axis=1, kind="stable")[:, :k]
    w = np.take_along_axis(d, idx, axis=1)
    tot = w.sum(axis=1, keepdims=True)
    w = np.where(tot > 0, w / np.where(tot > 0, tot, 1.0), np.eye(1, k).repeat(n, axis=0))
    if k < keep:
        idx = np.concatenate([idx, np.zeros((n, keep - k), dtype=idx.dtype)], axis=1)
        w = np.concatenate([w, np.zeros((n, keep - k))], axis=1)
    w = np.where(w > 0, w, 0.0)
    idx = np.where(w > 0, idx, 0)
    order = np.argsort(-w, axis=1, kind="stable")
    return (np.take_along_axis(idx, order, axis=1).astype(np.uint16),
            np.take_along_axis(w, order, axis=1).astype(np.float32))


def neighbours(positions: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """The welded surface (seams joined): (ids (N,), count, indptr, indices) with each welded vertex's neighbours."""
    from . import mesh_utils as mu
    ids, k = mu.topo_ids(positions)
    f = ids[np.asarray(faces, dtype=np.int64)]
    a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    b = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    keep = a != b
    a, b = a[keep], b[keep]
    pairs = np.unique(np.stack([np.concatenate([a, b]), np.concatenate([b, a])], 1), axis=0)
    indptr = np.zeros(k + 1, dtype=np.int64)
    np.add.at(indptr, pairs[:, 0] + 1, 1)
    np.cumsum(indptr, out=indptr)
    return ids, k, indptr, pairs[:, 1]


def _welded_mean(rows: np.ndarray, ids: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros((k, rows.shape[1]))
    np.add.at(out, ids, rows)
    cnt = np.bincount(ids, minlength=k).astype(np.float64)
    return out / np.maximum(cnt, 1.0)[:, None]


def _neighbour_mean(vals: np.ndarray, indptr: np.ndarray, indices: np.ndarray) -> np.ndarray:
    k = len(indptr) - 1
    deg = np.diff(indptr)
    out = np.zeros_like(vals)
    if len(indices):
        rows = np.repeat(np.arange(k), deg)
        np.add.at(out, rows, vals[indices])
    return np.where(deg[:, None] > 0, out / np.maximum(deg, 1)[:, None], vals)


def falloff(dist: np.ndarray, radius: float) -> np.ndarray:
    """Smooth brush falloff: 1 at the centre, 0 at the radius (3t^2 - 2t^3)."""
    t = np.clip(1.0 - np.asarray(dist, dtype=np.float64) / max(radius, 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def stroke_points(path: np.ndarray, radius: float, most: int = 4000) -> np.ndarray:
    """A painted path as the brush's dabs: points along it a quarter of the radius apart."""
    p = np.asarray(path, dtype=np.float64).reshape(-1, 3)
    if len(p) < 2:
        return p
    step = max(radius * 0.25, 1e-6)
    out = [p[0]]
    for a, b in zip(p[:-1], p[1:]):
        seg = b - a
        ln = float(np.linalg.norm(seg))
        n = int(ln // step)
        for i in range(1, n + 1):
            out.append(a + seg * (i * step / ln))
        if n == 0 or ln - n * step > 1e-9:
            out.append(b)
    out = np.array(out)
    if len(out) > most:
        out = out[np.linspace(0, len(out) - 1, most).round().astype(np.int64)]
    return out


def set_bone_weight(d: np.ndarray, rows: np.ndarray, b: int, new: np.ndarray, parent: Optional[int]) -> None:
    """Rows of dense weights where bone b's weight becomes `new`: the other bones share the rest as they shared it;
    with no other bone there, it goes to the parent bone (or b keeps it all)."""
    old = d[rows, b]
    others = d[rows].sum(axis=1) - old
    left = 1.0 - new
    d[rows, b] = new
    has = others > 1e-9
    if has.any():
        r = rows[has]
        scale = left[has] / others[has]
        keepb = d[r, b].copy()
        d[r] *= scale[:, None]
        d[r, b] = keepb
    none = ~has & (left > 1e-9)
    if none.any():
        r = rows[none]
        if parent is not None and parent != b:
            d[r, parent] += left[none]
        else:
            d[r, b] = 1.0


def paint(positions: np.ndarray, faces: np.ndarray, joints: np.ndarray, weights: np.ndarray, sk: Skeleton, j: int,
          mode: str, path: np.ndarray, radius: float, strength: float, value: float = 1.0,
          mirror: bool = False) -> Tuple[np.ndarray, np.ndarray, int]:
    """One brush stroke on bone j's weights (positions: the mesh as bound, object space). mode: add (toward 1),
    subtract (toward 0), set (toward value) or smooth (each vertex's weights toward its neighbours'). -> (joints,
    weights, vertices changed)."""
    if mode not in ("add", "subtract", "set", "smooth"):
        raise C3DError("brush mode: add, subtract, set or smooth")
    if not (radius > 0) or not math.isfinite(radius):
        raise C3DError("the brush radius must be above zero, like 0.03 (3 cm)")
    strength = float(min(max(strength, 0.0), 1.0))
    value = float(min(max(value, 0.0), 1.0))
    pos = np.asarray(positions, dtype=np.float64)
    d = dense(joints, weights, sk.n_joints)
    before = d.copy()
    dabs = stroke_points(path, radius)
    jobs = [(j, dabs)]
    if mirror:
        mj = int(mirror_joints(sk)[j])
        mx = mirror_x(sk)
        md = dabs.copy()
        md[:, 0] = 2 * mx - md[:, 0]
        if mj != j:
            jobs.append((mj, md))
        else:                                   # a middle bone: both halves of it
            jobs.append((j, md))
    avg = None
    if mode == "smooth":                      # each vertex's neighbours' weights as the stroke starts: dabs pull to them
        ids, k, indptr, indices = neighbours(pos, faces)
        avg = _neighbour_mean(_welded_mean(d, ids, k), indptr, indices)[ids]
    grid = _Grid(pos, max(radius, 1e-6))
    for b, pts in jobs:
        parent = sk.parent_joint(b)
        for p in pts:
            rows = grid.within(p, radius)
            if not len(rows):
                continue
            f = falloff(np.linalg.norm(pos[rows] - p, axis=1), radius) * strength
            live = f > 1e-6
            rows, f = rows[live], f[live]
            if not len(rows):
                continue
            if mode == "smooth":
                d[rows] = d[rows] * (1 - f[:, None]) + avg[rows] * f[:, None]
                continue
            w = d[rows, b]
            if mode == "add":
                new = w + f * (1.0 - w)
            elif mode == "subtract":
                new = w - f * w
            else:
                new = w + f * (value - w)
            set_bone_weight(d, rows, b, np.clip(new, 0.0, 1.0), parent)
    changed = int((np.abs(d - before).max(axis=1) > 1e-6).sum())
    jo, wo = sparse(d)
    return jo, wo, changed


def smooth_weights(positions: np.ndarray, faces: np.ndarray, joints: np.ndarray, weights: np.ndarray, sk: Skeleton,
                   bones: Optional[Sequence[int]], times: int = 3,
                   strength: float = 0.5) -> Tuple[np.ndarray, np.ndarray, int]:
    """Weights evened out over the surface, `times` passes (only where the given bones have weight, when given)."""
    d = dense(joints, weights, sk.n_joints)
    before = d.copy()
    ids, k, indptr, indices = neighbours(positions, faces)
    if bones:
        sel = d[:, list(bones)].sum(axis=1) > 1e-6
        # and one ring round it, so the edge of a bone's area blends too
        wsel = np.zeros(k, dtype=bool)
        wsel[ids[sel]] = True
        grow = wsel.copy()
        rows = np.repeat(np.arange(k), np.diff(indptr))
        grow[rows[wsel[indices]]] = True
        sel = grow[ids]
    else:
        sel = np.ones(len(d), dtype=bool)
    s = float(min(max(strength, 0.0), 1.0))
    for _ in range(max(1, min(int(times), 100))):
        welded = _welded_mean(d, ids, k)
        avg = _neighbour_mean(welded, indptr, indices)[ids]
        d[sel] = d[sel] * (1 - s) + avg[sel] * s
    changed = int((np.abs(d - before).max(axis=1) > 1e-6).sum())
    jo, wo = sparse(d)
    return jo, wo, changed


def give_weights(joints: np.ndarray, weights: np.ndarray, sk: Skeleton, from_bones: Sequence[int],
                 to_bone: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """Everything the from_bones move, moved by to_bone instead."""
    d = dense(joints, weights, sk.n_joints)
    fb = [b for b in from_bones if b != to_bone]
    if not fb:
        return np.asarray(joints), np.asarray(weights), 0
    moved = d[:, fb].sum(axis=1)
    changed = int((moved > 1e-6).sum())
    d[:, to_bone] += moved
    d[:, fb] = 0.0
    jo, wo = sparse(d)
    return jo, wo, changed


def mirror_weights(positions: np.ndarray, joints: np.ndarray, weights: np.ndarray, sk: Skeleton,
                   to_side: str) -> Tuple[np.ndarray, np.ndarray, int]:
    """One side's weights copied onto the other side, bones swapped: to_side 'right' copies the left side's (+x, the
    character's own left in Chimera3D's front view) onto the right (-x), 'left' the other way."""
    pos = np.asarray(positions, dtype=np.float64)
    mx = mirror_x(sk)
    side = np.sign(pos[:, 0] - mx)
    span = float(np.ptp(pos[:, 0])) if len(pos) else 0.0
    eps = 0.002 * span
    want = -1 if to_side == "right" else 1
    targets = np.flatnonzero(side * want > 0) if eps == 0 else np.flatnonzero((pos[:, 0] - mx) * want > eps)
    if not len(targets):
        return np.asarray(joints), np.asarray(weights), 0
    src_rows = np.flatnonzero((pos[:, 0] - mx) * want < -eps)
    if not len(src_rows):
        return np.asarray(joints), np.asarray(weights), 0
    q = pos[targets].copy()
    q[:, 0] = 2 * mx - q[:, 0]
    near, _ = nearest(pos[src_rows], q)
    src = src_rows[near]
    mj = mirror_joints(sk)
    jo = np.asarray(joints).copy()
    wo = np.asarray(weights).copy()
    jo[targets] = mj[np.asarray(joints)[src].astype(np.int64)].astype(np.uint16)
    wo[targets] = np.asarray(weights)[src]
    return jo, wo, int(len(targets))


# =============================================================================================== nearest points

class _Grid:
    """Points bucketed in cubes of a given size, for 'which points are within r of here' (r <= the cube size)."""

    def __init__(self, pts: np.ndarray, cell: float):
        self.p = np.asarray(pts, dtype=np.float64)
        self.h = float(cell)
        self.lo = self.p.min(axis=0) if len(self.p) else np.zeros(3)
        c = np.floor((self.p - self.lo) / self.h).astype(np.int64)
        self.dims = c.max(axis=0) + 1 if len(c) else np.ones(3, np.int64)
        key = (c[:, 0] * self.dims[1] + c[:, 1]) * self.dims[2] + c[:, 2]
        self.order = np.argsort(key, kind="stable")
        self.keys = key[self.order]

    def within(self, q: np.ndarray, r: float) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        lo = np.floor((q - r - self.lo) / self.h).astype(np.int64)
        hi = np.floor((q + r - self.lo) / self.h).astype(np.int64)
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, self.dims - 1)
        if (hi < lo).any():
            return np.zeros(0, np.int64)
        out = []
        for x in range(lo[0], hi[0] + 1):
            for y in range(lo[1], hi[1] + 1):
                k0 = (x * self.dims[1] + y) * self.dims[2]
                a = np.searchsorted(self.keys, k0 + lo[2], side="left")
                b = np.searchsorted(self.keys, k0 + hi[2], side="right")
                if b > a:
                    out.append(self.order[a:b])
        if not out:
            return np.zeros(0, np.int64)
        idx = np.concatenate(out)
        d2 = ((self.p[idx] - q) ** 2).sum(axis=1)
        return idx[d2 <= r * r]


def nearest(src: np.ndarray, query: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """For each query point, the index of the nearest source point and the distance (exact)."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 3)
    query = np.asarray(query, dtype=np.float64).reshape(-1, 3)
    if not len(src):
        raise C3DError("no vertices to take weights from")
    n = len(src)
    ext = np.ptp(src, axis=0) if n > 1 else np.ones(3)
    vol = float(np.prod(np.maximum(ext, 1e-6 * max(float(ext.max()), 1e-9))))
    h = max((vol / max(n, 1)) ** (1.0 / 3.0) * 2.0, 1e-9)
    lo = src.min(axis=0)
    c = np.floor((src - lo) / h).astype(np.int64)
    dims = c.max(axis=0) + 3
    key = ((c[:, 0] + 1) * dims[1] + (c[:, 1] + 1)) * dims[2] + (c[:, 2] + 1)
    order = np.argsort(key, kind="stable")
    keys = key[order]
    best = np.full(len(query), -1, dtype=np.int64)
    bestd = np.full(len(query), np.inf)
    qc = np.floor((query - lo) / h).astype(np.int64) + 1
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                cc = qc + np.array([dx, dy, dz])
                ok = (cc >= 0).all(axis=1) & (cc < dims).all(axis=1)
                kq = (cc[:, 0] * dims[1] + cc[:, 1]) * dims[2] + cc[:, 2]
                a = np.searchsorted(keys, kq, side="left")
                b = np.searchsorted(keys, kq, side="right")
                cnt = np.where(ok, b - a, 0)
                if not cnt.any():
                    continue
                qi = np.repeat(np.arange(len(query)), cnt)
                start = np.repeat(a, cnt)
                within = np.arange(len(qi)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                si = order[start + within]
                dd = np.sqrt(((src[si] - query[qi]) ** 2).sum(axis=1))
                o = np.lexsort((dd, qi))
                qi, si, dd = qi[o], si[o], dd[o]
                first = np.ones(len(qi), dtype=bool)
                first[1:] = qi[1:] != qi[:-1]
                qi, si, dd = qi[first], si[first], dd[first]
                better = dd < bestd[qi]
                best[qi[better]] = si[better]
                bestd[qi[better]] = dd[better]
    left = np.flatnonzero(~(bestd <= h))         # not sure from the 27 cells: every source point
    for s in range(0, len(left), 512):
        part = left[s:s + 512]
        dd = np.sqrt(((query[part, None, :] - src[None, :, :]) ** 2).sum(axis=2))
        i = dd.argmin(axis=1)
        best[part] = i
        bestd[part] = dd[np.arange(len(part)), i]
    return best, bestd


# =============================================================================================== bone heat

def solid(positions: np.ndarray, faces: np.ndarray, cells: int = 200) -> Tuple[np.ndarray, np.ndarray, float]:
    """A voxel grid of what is inside the mesh: (inside (nx,ny,nz) bool, the grid's corner, the cell size). Each cell
    is inside when rays along at least two of the three axes cross the surface an odd number of times before it
    (so a small hole in the surface does not empty a column)."""
    p = np.asarray(positions, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    lo, hi = p.min(axis=0), p.max(axis=0)
    h = float(max(hi - lo)) / max(cells, 8)
    h = max(h, 1e-6)
    lo = lo - 2 * h
    dims = np.ceil((hi - lo) / h).astype(np.int64) + 3
    votes = np.zeros(tuple(dims), dtype=np.int8)
    tri = p[f]                                              # (F,3,3)
    for ax in range(3):
        u, v = [a for a in range(3) if a != ax]
        tu, tv, tw = tri[:, :, u], tri[:, :, v], tri[:, :, ax]
        # columns are cell centres in (u, v)
        cu0 = np.ceil((tu.min(axis=1) - lo[u]) / h - 0.5).astype(np.int64)
        cu1 = np.floor((tu.max(axis=1) - lo[u]) / h - 0.5).astype(np.int64)
        cv0 = np.ceil((tv.min(axis=1) - lo[v]) / h - 0.5).astype(np.int64)
        cv1 = np.floor((tv.max(axis=1) - lo[v]) / h - 0.5).astype(np.int64)
        nu = np.maximum(cu1 - cu0 + 1, 0)
        nv = np.maximum(cv1 - cv0 + 1, 0)
        cnt = nu * nv
        big = cnt > 4096                                    # a huge triangle (a floor): at most 4096 columns of it
        cnt = np.where(big, 0, cnt)
        if not cnt.any():
            continue
        ti = np.repeat(np.arange(len(f)), cnt)
        k = np.arange(len(ti)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        iu = cu0[ti] + k // np.maximum(nv[ti], 1)
        iv = cv0[ti] + k % np.maximum(nv[ti], 1)
        pu = lo[u] + (iu + 0.5) * h
        pv = lo[v] + (iv + 0.5) * h
        a_u, a_v = tu[ti, 0], tv[ti, 0]
        b_u, b_v = tu[ti, 1], tv[ti, 1]
        c_u, c_v = tu[ti, 2], tv[ti, 2]
        den = (b_v - c_v) * (a_u - c_u) + (c_u - b_u) * (a_v - c_v)
        good = np.abs(den) > 1e-18
        den = np.where(good, den, 1.0)
        l1 = ((b_v - c_v) * (pu - c_u) + (c_u - b_u) * (pv - c_v)) / den
        l2 = ((c_v - a_v) * (pu - c_u) + (a_u - c_u) * (pv - c_v)) / den
        l3 = 1.0 - l1 - l2
        inside = good & (l1 >= 0) & (l2 >= 0) & (l3 > 0)
        if not inside.any():
            continue
        depth = l1 * tw[ti, 0] + l2 * tw[ti, 1] + l3 * tw[ti, 2]
        iu, iv, depth = iu[inside], iv[inside], depth[inside]
        kz = np.ceil((depth - lo[ax]) / h - 0.5).astype(np.int64)    # the first cell centre past the crossing
        ok = (iu >= 0) & (iu < dims[u]) & (iv >= 0) & (iv < dims[v]) & (kz >= 0) & (kz < dims[ax])
        cross = np.zeros(tuple(dims), dtype=np.int32)
        idx = [None, None, None]
        idx[u], idx[v], idx[ax] = iu[ok], iv[ok], kz[ok]
        np.add.at(cross, tuple(idx), 1)
        par = (np.cumsum(cross, axis=ax) & 1).astype(np.int8)
        votes += par
    return votes >= 2, lo, h


def _seg_dist(p: np.ndarray, heads: np.ndarray, tails: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(N,B) distances from points to bone segments, and (N,B,3) the closest points on them."""
    ab = tails - heads                                      # (B,3)
    l2 = np.maximum((ab * ab).sum(axis=1), 1e-18)
    t = np.clip(np.einsum("nbk,bk->nb", p[:, None, :] - heads[None], ab) / l2, 0.0, 1.0)
    c = heads[None] + t[..., None] * ab[None]
    d = np.linalg.norm(p[:, None, :] - c, axis=2)
    return d, c


def _inside(occ: np.ndarray, lo: np.ndarray, h: float, p: np.ndarray) -> np.ndarray:
    c = np.floor((np.asarray(p) - lo) / h).astype(np.int64)
    dims = np.array(occ.shape)
    ok = (c >= 0).all(axis=1) & (c < dims).all(axis=1)
    c = np.clip(c, 0, dims - 1)
    return occ[c[:, 0], c[:, 1], c[:, 2]] & ok


def _visible(occ: np.ndarray, lo: np.ndarray, h: float, a: np.ndarray, b: np.ndarray, steps: int = 24) -> np.ndarray:
    """Can each a (on the surface) see its b (on a bone)? Not when the straight path between them, once it has left
    the solid, goes into it again: it passed through another part of the mesh (an arm hanging by the body, seen from
    the body). Leaving and staying out is fine: a skeleton's forearm sees the line between its two bones. The last
    tenth of the path (round the bone) does not count, nor does a path shorter than two cells."""
    t = np.linspace(0.0, 0.9, steps)
    pts = a[:, None, :] + t[None, :, None] * (b - a)[:, None, :]
    c = np.floor((pts - lo) / h).astype(np.int64)
    dims = np.array(occ.shape)
    ok = (c >= 0).all(axis=2) & (c < dims).all(axis=2)
    c = np.clip(c, 0, dims - 1)
    inside = occ[c[..., 0], c[..., 1], c[..., 2]] & ok
    been_out = np.cumsum(~inside, axis=1) > 0
    back_in = inside[:, 1:] & inside[:, :-1] & been_out[:, :-1]       # two cells in a row inside, after being out
    blocked = back_in.any(axis=1)
    short = np.linalg.norm(b - a, axis=1) < 2 * h
    return ~blocked | short


def auto_weights(positions: np.ndarray, faces: np.ndarray, normals: Optional[np.ndarray], joints: np.ndarray,
                 weights: np.ndarray, sk: Skeleton, bones: Optional[Sequence[int]] = None,
                 deform: Optional[Sequence[int]] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Weights worked out from where the bones are (bone heat; positions: the mesh as bound). bones: only these
    bones' part of the mesh changes (where they or the new weights give them weight, blending into the old weights at
    its edge); None: all of it. deform: the bones that may take weight (default: those that have some now, and
    `bones`, minus end markers)."""
    pos = np.asarray(positions, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    jn = sk.n_joints
    old = dense(joints, weights, jn)
    names = sk.joint_names
    if deform is None:
        # the bones that move the mesh now and the bones after them (an A-pose's hands may have none of their own
        # yet), not the ones above them all (a 'root' on the floor moves the whole character) or end markers
        has = old.sum(axis=0) > 1e-6
        for b in np.flatnonzero(has):
            has[sk.subtree_joints(int(b))] = True
        if bones:
            has[list(bones)] = True
        deform = [b for b in range(jn) if has[b] and not is_leaf_name(names[b])]
    deform = list(dict.fromkeys(int(b) for b in deform))
    if not deform:
        raise C3DError("no bones to give weight to")
    from . import mesh_utils as mu
    ids, k = mu.topo_ids(pos)
    wpos = np.zeros((k, 3))
    np.add.at(wpos, ids, pos)
    wpos /= np.maximum(np.bincount(ids, minlength=k), 1)[:, None]
    wf = ids[f]
    wf = wf[(wf[:, 0] != wf[:, 1]) & (wf[:, 1] != wf[:, 2]) & (wf[:, 0] != wf[:, 2])]
    # cotangent stiffness and vertex areas on the welded surface
    a, b, c = wpos[wf[:, 0]], wpos[wf[:, 1]], wpos[wf[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)

    def cot(u, v):
        cr = np.linalg.norm(np.cross(u, v), axis=1)
        return (u * v).sum(axis=1) / np.maximum(cr, 1e-12)
    ca = cot(b - a, c - a)                                  # angle at a: edge b-c
    cb = cot(a - b, c - b)                                  # at b: edge a-c
    cc = cot(a - c, b - c)                                  # at c: edge a-b
    ei = np.concatenate([wf[:, 1], wf[:, 0], wf[:, 0]])
    ej = np.concatenate([wf[:, 2], wf[:, 2], wf[:, 1]])
    ew = 0.5 * np.concatenate([ca, cb, cc])
    ew = np.clip(ew, 1e-3, 1e3)                             # obtuse corners: kept positive, so the system stays SPD
    lo_ = np.minimum(ei, ej)
    hi_ = np.maximum(ei, ej)
    key = lo_ * k + hi_
    uk, inv = np.unique(key, return_inverse=True)
    w_e = np.bincount(inv, weights=ew)
    e_i, e_j = uk // k, uk % k
    mass = np.zeros(k)
    for col in range(3):
        np.add.at(mass, wf[:, col], area / 3.0)
    mass = np.maximum(mass, 1e-12)
    # the nearest bone each vertex can see
    heads, tails = segments(sk)
    dh, dt = heads[deform], tails[deform]
    occ, glo, gh = solid(pos, f)
    if normals is not None and len(normals) == len(pos):
        wn = np.zeros((k, 3))
        np.add.at(wn, ids, np.asarray(normals, dtype=np.float64))
    else:
        wn = np.zeros((k, 3))
        fn = np.cross(b - a, c - a)
        for col in range(3):
            np.add.at(wn, wf[:, col], fn)
    wn /= np.maximum(np.linalg.norm(wn, axis=1, keepdims=True), 1e-12)
    start = wpos - wn * gh * 1.5                            # just under the surface
    flipped = ~_inside(occ, glo, gh, start) & _inside(occ, glo, gh, wpos + wn * gh * 1.5)
    start[flipped] = (wpos + wn * gh * 1.5)[flipped]        # (faces wound the other way: their normals point in)
    nb = len(deform)
    cand = min(nb, 8)
    near = np.full(k, -1, dtype=np.int64)
    dist = np.full(k, np.inf)
    for s in range(0, k, 4096):
        sl = slice(s, min(s + 4096, k))
        d, cp = _seg_dist(wpos[sl], dh, dt)
        order = np.argsort(d, axis=1)[:, :cand]
        rows = np.arange(order.shape[0])
        for r in range(cand):
            bi = order[:, r]
            todo = near[sl] < 0
            if not todo.any():
                break
            vis = _visible(occ, glo, gh, start[sl][todo], cp[rows[todo], bi[todo]])
            idx = np.flatnonzero(todo)[vis]
            near[s + idx] = bi[idx]
            dist[s + idx] = d[idx, bi[idx]]
    seen = near >= 0
    # Blender gives a vertex to every bone about as near as the nearest one it can see
    p = np.zeros((k, nb))
    p[np.flatnonzero(seen), near[seen]] = 1.0
    hcoef = np.where(seen, 1.0 / np.maximum(dist, gh * 0.5) ** 2, 0.0)
    diag_h = mass * hcoef
    used = np.flatnonzero(p.sum(axis=0) > 0)
    if not len(used):
        raise C3DError("no bone is inside the mesh: fit the bones into it first")
    if bones:
        # only the chosen bones' part of the mesh changes: solve for the bones that are nearest to some vertex there
        # (and a few rings round it), not for every bone of the body (each bone's heat is a system of its own)
        dpos = {int(b): i for i, b in enumerate(deform)}
        mine = [dpos[b] for b in bones if b in dpos]
        region = np.isin(near, mine) | (old[:, list(bones)].sum(axis=1) > 0.02)[_first_of(ids, k)]
        nptr, nind = _adjacency(wf, k)
        grow = region.copy()
        nrows = np.repeat(np.arange(k), np.diff(nptr))
        for _ in range(4):
            grow[nrows[grow[nind]]] = True
        near_there = np.unique(near[grow & seen])
        used = np.intersect1d(used, np.union1d(near_there, mine))
    rhs = diag_h[:, None] * p[:, used]
    x = _cg_solve(e_i, e_j, w_e, diag_h, rhs, x0=p[:, used])
    x = np.clip(x, 0.0, 1.0)
    full = np.zeros((k, jn))
    full[:, np.asarray(deform)[used]] = x
    full = np.where(full >= 0.01, full, 0.0)
    if bones:                                    # outside the solved bones' reach nothing new is known: the old ones
        outside = full.sum(axis=1) <= 1e-9
        full[outside] = old[_first_of(ids, k)][outside]
    tot = full.sum(axis=1, keepdims=True)
    lonely = tot[:, 0] <= 1e-9                              # nothing reached it: its nearest bone outright
    if lonely.any():
        d, _ = _seg_dist(wpos[lonely], dh[used], dt[used])
        full[np.flatnonzero(lonely), np.asarray(deform)[used][d.argmin(axis=1)]] = 1.0
        tot = full.sum(axis=1, keepdims=True)
    full /= np.maximum(tot, 1e-12)
    new = full[ids]                                         # back on the split vertices
    info = {"bones": [names[b] for b in np.asarray(deform)[used]], "unseen": int((~seen).sum()), "welded": int(k)}
    if bones:
        chosen = list(bones)
        own_new = new[:, chosen].sum(axis=1)
        own_old = old[:, chosen].sum(axis=1)
        alpha = np.clip((np.maximum(own_new, own_old) - 0.02) / 0.2, 0.0, 1.0)
        # smooth the edge of the area over the surface, so new and old weights meet without a step
        ids_, kk, indptr, indices = neighbours(pos, f)
        wa = _welded_mean(alpha[:, None], ids_, kk)
        for _ in range(3):
            wa = np.maximum(wa, _neighbour_mean(wa, indptr, indices) * 0.999)
        alpha = np.clip(wa[ids_, 0], 0.0, 1.0)
        mixed = alpha[:, None] * new + (1 - alpha[:, None]) * old
        jo, wo = sparse(mixed, floor=1e-4)
    else:
        jo, wo = sparse(new, floor=1e-4)
    info["changed"] = int((np.abs(dense(jo, wo, jn) - old).max(axis=1) > 1e-3).sum())
    return jo, wo, info


def _first_of(ids: np.ndarray, k: int) -> np.ndarray:
    """For each welded vertex, one of the split vertices it stands for."""
    first = np.zeros(k, dtype=np.int64)
    first[ids[::-1]] = np.arange(len(ids))[::-1]
    return first


def _adjacency(wf: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    a = np.concatenate([wf[:, 0], wf[:, 1], wf[:, 2]])
    b = np.concatenate([wf[:, 1], wf[:, 2], wf[:, 0]])
    pairs = np.unique(np.stack([np.concatenate([a, b]), np.concatenate([b, a])], 1), axis=0)
    indptr = np.zeros(k + 1, dtype=np.int64)
    np.add.at(indptr, pairs[:, 0] + 1, 1)
    np.cumsum(indptr, out=indptr)
    return indptr, pairs[:, 1]


def _cg_solve(e_i: np.ndarray, e_j: np.ndarray, w: np.ndarray, diag_h: np.ndarray, rhs: np.ndarray,
              x0: np.ndarray, iters: int = 600, tol: float = 1e-4) -> np.ndarray:
    """Solve (L + diag(diag_h)) X = rhs, L the weighted graph Laplacian, all columns at once (conjugate gradient with
    a Jacobi preconditioner). float32 products, float64 sums."""
    k = len(diag_h)
    deg = np.bincount(e_i, weights=w, minlength=k) + np.bincount(e_j, weights=w, minlength=k)
    diag = deg + diag_h
    inv_d = 1.0 / np.maximum(diag, 1e-18)
    rows = np.concatenate([e_i, e_j])
    cols = np.concatenate([e_j, e_i])
    ww = np.concatenate([w, w])
    o = np.argsort(rows, kind="stable")
    rows, cols, ww = rows[o], cols[o], ww[o].astype(np.float32)[:, None]
    starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]]) if len(rows) else np.zeros(0, np.int64)
    urows = rows[starts] if len(rows) else np.zeros(0, np.int64)

    def mul(x):
        y = diag[:, None] * x
        if len(rows):
            prod = ww * x.astype(np.float32)[cols]
            y[urows] -= np.add.reduceat(prod, starts, axis=0)
        return y

    x = np.array(x0, dtype=np.float64)
    r = rhs - mul(x)
    z = inv_d[:, None] * r
    p = z.copy()
    rz = (r * z).sum(axis=0)
    bnorm = np.maximum(np.linalg.norm(rhs, axis=0), 1e-30)
    for _ in range(iters):
        ap = mul(p)
        pap = (p * ap).sum(axis=0)
        alpha = np.where(np.abs(pap) > 1e-300, rz / np.where(np.abs(pap) > 1e-300, pap, 1.0), 0.0)
        x += alpha * p
        r -= alpha * ap
        if (np.linalg.norm(r, axis=0) / bnorm).max() < tol:
            break
        z = inv_d[:, None] * r
        rz_new = (r * z).sum(axis=0)
        beta = np.where(np.abs(rz) > 1e-300, rz_new / np.where(np.abs(rz) > 1e-300, rz, 1.0), 0.0)
        p = z + beta * p
        rz = rz_new
    return x


# =============================================================================================== the kept skeleton

def _int(v: Any) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else 0


def _node_trs(node: Dict[str, Any]) -> Optional[np.ndarray]:
    """A blob node's own transform as 10 floats (translation, rotation x,y,z,w, scale), or None for a matrix that
    shears (no TRS holds it)."""
    if "matrix" in node:
        return decompose(RG.node_matrix(node))
    t = node.get("translation", [0.0, 0.0, 0.0])
    r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    s = node.get("scale", [1.0, 1.0, 1.0])
    return np.array([*t[:3], *r[:4], *s[:3]], dtype=np.float64)


def _order(rg: RG.Rig) -> List[int]:
    """The fragment's nodes, parents before children (depth first from its roots, in its own order)."""
    out: List[int] = []
    stack = list(reversed(rg.roots))
    while stack:
        n = stack.pop()
        out.append(n)
        stack.extend(reversed(rg.nodes[n].get("children", [])))
    return out


def _clips(rg: RG.Rig, at: Dict[int, int]) -> List[Clip]:
    """The fragment's animations as Clips (each channel's keys copied out, nodes in the Skeleton's order)."""
    out = []
    for ai, an in enumerate(rg.animations):
        rows, times, values, t_off, v_off = [], [], [], 0, 0
        for ch in an["channels"]:
            tg = ch["target"]
            n, path = tg["node"], tg["path"]
            if n not in at or path not in PATHS:
                continue
            smp = an["samplers"][ch["sampler"]]
            interp = INTERPS.index(smp.get("interpolation", "LINEAR"))
            tin = rg.array(smp["input"]).reshape(-1)
            pi = PATHS.index(path)
            comps = PATH_SIZE[pi] * (3 if interp == 2 else 1)
            vals = rg.array(smp["output"]).reshape(-1)
            if not len(tin) or len(vals) < len(tin) * comps:
                continue
            vals = vals[:len(tin) * comps]
            rows.append([at[n], pi, interp, t_off, len(tin), v_off])
            times.append(tin)
            values.append(vals)
            t_off += len(tin)
            v_off += len(vals)
        name = an.get("name") if isinstance(an.get("name"), str) and an.get("name") else f"animation {ai + 1}"
        out.append(Clip(name=name, channels=np.array(rows, dtype=np.int64).reshape(-1, 6),
                        times=np.concatenate(times) if times else np.zeros(0),
                        values=np.concatenate(values) if values else np.zeros(0)))
    return out


@functools.lru_cache(maxsize=16)
def _skeleton_of(js: bytes, binary: bytes, s: int, root_key: bytes) -> Optional[Skeleton]:
    """The Skeleton of skin s of a kept fragment, in the space root (16 float64 bytes) takes rig space to; None when
    a node's matrix shears or the parts do not fit (cached: the bytes never change; treat it as read-only)."""
    rg = RG.read(js, binary)
    if rg is None or not 0 <= s < len(rg.skins):
        return None
    root = np.frombuffer(root_key, dtype=np.float64).reshape(4, 4)
    order = _order(rg)
    at = {n: k for k, n in enumerate(order)}
    parent_of: Dict[int, int] = {}
    for n, nd in enumerate(rg.nodes):
        for c in nd.get("children", []):
            parent_of[c] = n
    rest = np.zeros((len(order), 10))
    for k, n in enumerate(order):
        trs = _node_trs(rg.nodes[n])
        if trs is None:
            return None
        rest[k] = trs
    parents = [at[parent_of[n]] if n in parent_of else -1 for n in order]
    joints = [at[j] for j in rg.joints(s)]
    try:
        bind = root[None] @ np.linalg.inv(rg.ibm(s))
    except np.linalg.LinAlgError:
        return None
    names = [str(rg.nodes[n].get("name") or f"node{n}") for n in order]
    sk = Skeleton(nodes=names, parents=parents, rest=rest, joints=joints, bind=bind, top=root,
                  clips=_clips(rg, at), blob=order)
    try:
        sk.check()
    except C3DError:
        return None
    return sk


def _kept(scene: Scene, o: Obj) -> Tuple[Dict[str, Any], RG.Rig, int, np.ndarray]:
    """(meta['rig'], its fragment, its skin, its root) of a mesh whose skeleton is kept; C3DError otherwise."""
    r = scene.rig_of(o)
    if r is None:
        raise C3DError(f"{o.name} has no skeleton")
    rg = RG.rig_in(scene, o)
    s = _int(r.get("skin"))
    if rg is None or s >= len(rg.skins) or len(rg.skins[s]["joints"]) != _int(r.get("bones")):
        raise C3DError(f"{o.name}'s skeleton could not be read back from the scene")
    return r, rg, s, RG.root_of(r)


def skeleton(scene: Scene, o: Obj) -> Skeleton:
    """o's kept skeleton as the Rig tools see it (object space, its skin's joints); C3DError when it has none or it
    cannot be edited (a node whose matrix shears). Shared: never change the one this returns."""
    r, rg, s, root = _kept(scene, o)
    js, binary = scene.rigs[r["key"]]
    sk = _skeleton_of(bytes(js), bytes(binary), s, np.ascontiguousarray(root, dtype=np.float64).tobytes())
    if sk is None:
        raise C3DError(f"{o.name}'s skeleton has a joint whose transform shears, which the rig tools cannot edit")
    return sk


def blob_print(scene: Scene, o: Obj) -> Optional[str]:
    """A short hash of o's kept skeleton (its fragment, skin and root), for a fingerprint of what the Studio draws;
    None when it has none."""
    r = scene.rig_of(o)
    if r is None:
        return None
    import hashlib
    js, binary = scene.rigs[r["key"]]
    h = hashlib.blake2b(digest_size=8)
    h.update(bytes(js))
    h.update(bytes(binary))
    h.update(f"|{_int(r.get('skin'))}|".encode())
    h.update(np.ascontiguousarray(RG.root_of(r), dtype=np.float64).tobytes())
    return h.hexdigest()


def _to_rig(root: np.ndarray, p: np.ndarray) -> np.ndarray:
    inv = np.linalg.inv(root)
    return np.asarray(p, dtype=np.float64) @ inv[:3, :3].T + inv[:3, 3]


def _from_rig(root: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.asarray(p, dtype=np.float64) @ root[:3, :3].T + root[:3, 3]


def _unit(v: np.ndarray) -> np.ndarray:
    ln = np.linalg.norm(v, axis=1, keepdims=True)
    return np.where(ln > 1e-12, v / np.where(ln > 1e-12, ln, 1.0), np.array([0.0, 0.0, 1.0]))


def _moved(blend: np.ndarray) -> np.ndarray:
    """Vertices whose blended bone matrix (N,3,4, rig space) is not the identity: their bind pose is not their rest
    pose. (A file's inverse bind matrices are float32: a skeleton bound in its rest pose comes within about 6e-7 of
    it; every character on Chimera's shelf did, Dec 15 2026. A bone turned by a tenth of a degree is 1.7e-3 off.)"""
    eye = np.zeros((1, 3, 4))
    eye[0, :3, :3] = np.eye(3)
    scale = max(1.0, float(np.abs(blend[:, :, 3]).max()) if len(blend) else 1.0)
    return np.abs(blend - eye).reshape(len(blend), -1).max(axis=1) > 1e-5 * scale


def bind_pose(scene: Scene, o: Obj) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """o as it is bound (object space): (positions float64, normals or None, which vertices differ from its rest pose,
    its vertices). Its rest pose's skin undone (rig.inverse_skin; a vertex whose bones have no size stays where it
    is); where the bind pose is the rest pose, its own vertices."""
    m = o.data
    r, rg, s, root = _kept(scene, o)
    mats = rg.skin_mats(s)
    p = np.asarray(m.positions, dtype=np.float64)
    nrm = None if m.normals is None or len(m.normals) != m.n_verts else np.asarray(m.normals, dtype=np.float64)
    moved = _moved(RG.blend(m.joints, m.weights, mats))
    idx = np.flatnonzero(moved)
    if not len(idx):
        return p.copy(), None if nrm is None else nrm.copy(), moved
    x = _to_rig(root, p[idx])
    v, _, sing = RG.inverse_skin(x, m.joints[idx], m.weights[idx], mats)
    out = p.copy()
    ok = ~sing
    out[idx[ok]] = _from_rig(root, v[ok])
    nout = None
    if nrm is not None:
        nout = nrm.copy()
        nx = _unit(nrm[idx] @ normal_matrix(np.linalg.inv(root)).T)
        nb = RG.blend(m.joints[idx], m.weights[idx], RG.normal_mats(mats))[:, :, :3]
        with np.errstate(all="ignore"):
            det = np.linalg.det(nb) if len(nb) else np.zeros(0)
            good = ok & np.isfinite(det) & (np.abs(det) > 1e-12)
        if good.any():
            nv = np.linalg.solve(nb[good], nx[good][..., None])[..., 0]
            nout[idx[good]] = _unit(_unit(nv) @ normal_matrix(root).T)
    return out, nout, moved


def _reskin(m: Mesh, root: np.ndarray, j0: np.ndarray, w0: np.ndarray, s0: np.ndarray, j1: np.ndarray,
            w1: np.ndarray, s1: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """m's vertices (its rest pose's skin with bones j0/w0 and skin matrices s0, rig space) as the rest pose's skin
    with j1/w1 and s1, its bind pose kept: (positions float32, normals or None). A vertex whose blended matrix did
    not change, or was and stays the identity (bound in its rest pose, within float32's noise: _moved), keeps its
    very bytes; one whose bones have no size stays where it is."""
    p = np.asarray(m.positions)
    b0 = RG.blend(j0, w0, s0)
    b1 = RG.blend(j1, w1, s1)
    scale = max(1.0, float(np.abs(b0).max()) if len(b0) else 1.0)
    idx = np.flatnonzero((np.abs(b1 - b0).reshape(len(b0), -1).max(axis=1) > SAME * scale)
                         & (_moved(b0) | _moved(b1)))
    nrm = m.normals if m.normals is not None and len(m.normals) == m.n_verts else None
    if not len(idx):
        return p.copy(), None if nrm is None else nrm.copy()
    x = _to_rig(root, p[idx].astype(np.float64))
    v, _, sing = RG.inverse_skin(x, j0[idx], w0[idx], s0)
    ok = ~sing
    y = np.einsum("nij,nj->ni", b1[idx, :, :3], v) + b1[idx, :, 3]
    out = p.astype(np.float32).copy()
    out[idx[ok]] = _from_rig(root, y[ok]).astype(np.float32)
    nout = None
    if nrm is not None:
        nout = np.asarray(nrm, dtype=np.float32).copy()
        nx = _unit(np.asarray(nrm[idx], dtype=np.float64) @ normal_matrix(np.linalg.inv(root)).T)
        n0 = RG.blend(j0[idx], w0[idx], RG.normal_mats(s0))[:, :, :3]
        n1 = RG.blend(j1[idx], w1[idx], RG.normal_mats(s1))[:, :, :3]
        with np.errstate(all="ignore"):
            det = np.linalg.det(n0) if len(n0) else np.zeros(0)
            good = ok & np.isfinite(det) & (np.abs(det) > 1e-12)
        if good.any():
            nv = np.linalg.solve(n0[good], nx[good][..., None])[..., 0]
            ny = np.einsum("nij,nj->ni", n1[good], _unit(nv))
            nout[idx[good]] = _unit(_unit(ny) @ normal_matrix(root).T).astype(np.float32)
    return out, nout


# =============================================================================================== writing it back

class _Blob:
    """A kept fragment (rig.py) being changed: its JSON as plain data, its accessors' values read from the fragment
    or given here, written back compact (only what skins and animations still use)."""

    def __init__(self, rg: RG.Rig):
        self.rg = rg
        self.doc = json.loads(json.dumps(rg.doc))
        self.given: Dict[int, np.ndarray] = {}

    def array(self, ai: int) -> np.ndarray:
        if ai in self.given:
            return self.given[ai]
        return self.rg.array(ai)

    def add(self, arr: np.ndarray, typ: str) -> int:
        a = np.ascontiguousarray(np.asarray(arr, dtype=np.float32).reshape(-1, RG.NCOMP[typ]))
        self.doc["accessors"].append({"offset": 0, "count": int(len(a)), "type": typ})
        ai = len(self.doc["accessors"]) - 1
        self.given[ai] = a
        return ai

    def ibm(self, s: int) -> np.ndarray:
        """(K,4,4) skin s's inverse bind matrices (row major)."""
        return self.array(self.doc["skins"][s]["ibm"]).astype(np.float64).reshape(-1, 4, 4).transpose(0, 2, 1)

    def set_ibm(self, s: int, mats: np.ndarray) -> None:
        self.doc["skins"][s]["ibm"] = self.add(np.asarray(mats).transpose(0, 2, 1).reshape(-1, 16), "MAT4")

    def move_bind(self, motion: Dict[int, np.ndarray]) -> None:
        """Each joint node's bind frame (in every skin) moved by its 4x4 (rig space): B' = M @ B."""
        for s, sk in enumerate(self.doc["skins"]):
            hit = [(i, motion[n]) for i, n in enumerate(sk["joints"]) if n in motion]
            if not hit:
                continue
            ibm = self.ibm(s)
            for i, m in hit:
                ibm[i] = ibm[i] @ np.linalg.inv(m)
            self.set_ibm(s, ibm)

    def translate(self, n: int, local: np.ndarray) -> None:
        """Node n's own translation, and every animation's translation keys of it, moved by local (its parent's
        frame)."""
        local = np.asarray(local, dtype=np.float64).reshape(3)
        nd = self.doc["nodes"][n]
        if "matrix" in nd:
            mx = [float(x) for x in nd["matrix"]]
            for k in range(3):
                mx[12 + k] += float(local[k])
            nd["matrix"] = mx
        else:
            t = nd.get("translation", [0.0, 0.0, 0.0])
            nd["translation"] = [float(t[k]) + float(local[k]) for k in range(3)]
        for an in self.doc["animations"]:
            for ch in an["channels"]:
                tg = ch["target"]
                if tg["node"] != n or tg["path"] != "translation":
                    continue
                si = ch["sampler"]
                smp = an["samplers"][si]
                vals = self.array(smp["output"]).astype(np.float64).reshape(-1, 3).copy()
                if smp.get("interpolation", "LINEAR") == "CUBICSPLINE":
                    vals[1::3] += local                # (in-tangent, value, out-tangent: only the values)
                else:
                    vals += local
                out = self.add(vals, "VEC3")
                if sum(1 for c in an["channels"] if c["sampler"] == si) > 1:     # (shared: this channel's own copy)
                    an["samplers"].append(dict(smp, output=out))
                    ch["sampler"] = len(an["samplers"]) - 1
                else:
                    smp["output"] = out

    def build(self) -> Tuple[bytes, bytes]:
        """The fragment's (JSON, binary): every accessor a skin or an animation uses, in that order."""
        doc = json.loads(json.dumps(self.doc))
        accs, parts, size, new = [], [], 0, {}

        def keep(ai: int) -> int:
            nonlocal size
            if ai in new:
                return new[ai]
            a = self.array(ai)
            raw = np.ascontiguousarray(a, dtype=np.float32).tobytes()
            entry = {"offset": size, "count": int(len(a)), "type": self.doc["accessors"][ai]["type"]}
            old = self.doc["accessors"][ai]
            if ai not in self.given:
                for k in ("min", "max"):
                    if k in old:
                        entry[k] = old[k]
            elif entry["type"] == "SCALAR" and len(a):
                entry["min"], entry["max"] = [float(a.min())], [float(a.max())]
            parts.append(raw)
            size += len(raw)
            accs.append(entry)
            new[ai] = len(accs) - 1
            return new[ai]

        for sk in doc["skins"]:
            sk["ibm"] = keep(sk["ibm"])
        for an in doc["animations"]:
            for smp in an["samplers"]:
                smp["input"] = keep(smp["input"])
                smp["output"] = keep(smp["output"])
        doc["accessors"] = accs
        js = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return js, b"".join(parts)


def group(scene: Scene, o: Obj) -> List[Obj]:
    """Every mesh of o's copy of its skeleton (rig.py's (key, inst)), o first."""
    r = scene.rig_of(o)
    if r is None:
        return []
    want = (r["key"], _int(r.get("inst")))
    out = [o]
    for x in scene.objects.values():
        rx = scene.rig_of(x)
        if x is not o and rx is not None and (rx["key"], _int(rx.get("inst"))) == want:
            out.append(x)
    return out


def _free_key(scene: Scene, key: str) -> str:
    base = re.sub(r"\d+$", "", key) or "rig"
    k = 2
    while f"{base}{k}" in scene.rigs:
        k += 1
    return f"{base}{k}"


def _install(scene: Scene, o: Obj, blob: _Blob, reskin: bool = True) -> List[Obj]:
    """Writes the changed fragment for o's copy of its skeleton: under its key when no other copy uses it, else under
    a new one for this copy. reskin: every mesh of the copy is skinned again from its bind pose (the skeleton's bind
    or rest pose changed; its mesh as bound stays). -> the meshes of the copy."""
    r, old, _, _ = _kept(scene, o)
    key, inst = r["key"], _int(r.get("inst"))
    js, binary = blob.build()
    new = RG.read(js, binary)
    if new is None:
        raise C3DError(f"{o.name}'s skeleton could not be written back")
    members = group(scene, o)
    done = []
    for x in members:
        rx = scene.rig_of(x)
        s = _int(rx.get("skin"))
        if reskin:
            pos, nrm = _reskin(x.data, RG.root_of(rx), x.data.joints, x.data.weights, old.skin_mats(s), x.data.joints,
                               x.data.weights, new.skin_mats(s))
            done.append((x, pos, nrm))
    users = [x for x in scene.objects.values() if isinstance(x.meta, dict) and isinstance(x.meta.get("rig"), dict)
             and x.meta["rig"].get("key") == key]
    if all(any(x is y for y in members) for x in users):
        scene.rigs[key] = (js, binary)
    else:                                       # (a duplicate shares it: this copy gets its own fragment)
        nk = _free_key(scene, key)
        scene.rigs[nk] = (js, binary)
        for x in members:
            x.meta["rig"] = dict(x.meta["rig"], key=nk, inst=inst)
    for x, pos, nrm in done:
        x.data.positions = pos
        if nrm is not None:
            x.data.normals = nrm
    return members


def set_weights(scene: Scene, o: Obj, joints: np.ndarray, weights: np.ndarray) -> None:
    """o's bones per vertex become joints/weights (indices into its skin's joints, four a vertex, rows adding up to
    1). Its bind pose stays: where it is not its rest pose (fitted bones), its vertices follow the new weights."""
    m = o.data
    r, rg, s, root = _kept(scene, o)
    j1 = np.ascontiguousarray(np.asarray(joints).astype(np.uint16).reshape(-1, 4))
    w1 = np.ascontiguousarray(np.asarray(weights, dtype=np.float32).reshape(-1, 4))
    if len(j1) != m.n_verts or len(w1) != m.n_verts:
        raise C3DError(f"weights for {len(j1)} vertices, but {o.name} has {m.n_verts}")
    if len(j1) and int(j1.max()) >= len(rg.skins[s]["joints"]):
        raise C3DError(f"a weight on a bone {o.name}'s skin does not have")
    mats = rg.skin_mats(s)
    pos, nrm = _reskin(m, root, m.joints, m.weights, mats, j1, w1, mats)
    m.positions = pos
    if nrm is not None:
        m.normals = nrm
    m.joints, m.weights = j1, w1


def _other_side(sk: Skeleton, j: int) -> Optional[int]:
    mj = int(mirror_joints(sk)[j])
    return mj if mj != j else None


def turn(scene: Scene, o: Obj, j: int, axis: Sequence[float], degrees: float, mirror: bool = False) -> List[int]:
    """Swing joint j (o's skin) and every joint under it about joint j, axis in o's object space: the bind pose only
    (fitting the skeleton into the mesh), in every skin of o's copy of the skeleton. mirror: the other side's joint
    the same, mirrored. -> the joints turned."""
    sk = skeleton(scene, o)
    r, rg, s, root = _kept(scene, o)
    inv = np.linalg.inv(root)
    axis = np.asarray(axis, dtype=np.float64)
    jobs = [(j, axis)]
    mj = _other_side(sk, j) if mirror else None
    if mj is not None:
        jobs.append((mj, mirror_axis(axis)))
    motion: Dict[int, np.ndarray] = {}
    for jj, ax in jobs:
        node = sk.blob[int(sk.joints[jj])]
        head = sk.bind[jj] @ np.array([0.0, 0.0, 0.0, 1.0])            # (where it is after the turns before it)
        before = motion.get(node)
        if before is not None:
            head = root @ before @ inv @ head
        m_rig = inv @ rotation_about(ax, degrees, head[:3]) @ root
        for k in sk.subtree_nodes(int(sk.joints[jj])):
            n = sk.blob[k]
            motion[n] = m_rig @ motion.get(n, np.eye(4))
    blob = _Blob(rg)
    blob.move_bind(motion)
    _install(scene, o, blob)
    return [jj for jj, _ in jobs]


def move(scene: Scene, o: Obj, j: int, d: Sequence[float], children: bool = True,
         mirror: bool = False) -> List[int]:
    """Move joint j's pivot by d (o's object space): its place in the skeleton (its node's translation and its
    animations' keys, in its parent's frame) and its bind frame, so the mesh as bound stays and turns about the new
    place. children=False: the joints under it stay where they are. -> the joints moved."""
    sk = skeleton(scene, o)
    r, rg, s, root = _kept(scene, o)
    root3 = root[:3, :3]
    jobs = [(j, np.asarray(d, dtype=np.float64))]
    mj = _other_side(sk, j) if mirror else None
    if mj is not None:
        jobs.append((mj, mirror_move(d)))
    blob = _Blob(rg)
    jon = sk.joint_of_node()
    kids = sk.children()
    worlds = None
    for jj, dd in jobs:
        k = int(sk.joints[jj])
        node = sk.blob[k]
        p = int(sk.parents[k])
        try:
            d_rig = np.linalg.solve(root3, dd)
        except np.linalg.LinAlgError:
            raise C3DError(f"{o.name} has no size, so its joints cannot move") from None
        if p in jon:
            frame = np.linalg.inv(blob.ibm(s)[jon[p]])                 # (the parent's bind frame, rig space)
        elif p >= 0:
            if worlds is None:
                worlds = rg.world()
            frame = worlds[sk.blob[p]]
        else:
            frame = np.eye(4)
        try:
            local = np.linalg.solve(frame[:3, :3], d_rig)
        except np.linalg.LinAlgError:
            raise C3DError(f"the bone above {sk.nodes[k]} has no size, so its joint cannot move") from None
        blob.translate(node, local)
        shift = np.eye(4)
        shift[:3, 3] = d_rig
        if children:
            blob.move_bind({sk.blob[x]: shift for x in sk.subtree_nodes(k)})
        else:
            own = np.linalg.inv(blob.ibm(s)[jj])                       # (its bind frame, rig space)
            try:
                back = np.linalg.solve(own[:3, :3], d_rig)
            except np.linalg.LinAlgError:
                raise C3DError(f"{sk.nodes[k]} has no size, so its children cannot stay put") from None
            blob.move_bind({node: shift})
            for c in kids[k]:
                blob.translate(sk.blob[c], -back)
    _install(scene, o, blob)
    return [jj for jj, _ in jobs]


def straighten(scene: Scene, o: Obj) -> Tuple[List[int], float]:
    """Bind o's copy of the skeleton in its rest pose: every skin's inverse bind matrices become the rest pose's, so
    the mesh as bound is the mesh as shown (its vertices stay as they are). -> (the joints that had been fitted, how
    far the mesh as bound moved at most)."""
    sk = skeleton(scene, o)
    fitted = fitted_joints(sk)
    if not fitted:
        return [], 0.0
    moved = 0.0
    for x in group(scene, o):
        bp, _, _ = bind_pose(scene, x)
        if len(bp):
            moved = max(moved, float(np.linalg.norm(bp - np.asarray(x.data.positions, dtype=np.float64),
                                                    axis=1).max()))
    r, rg, s, root = _kept(scene, o)
    worlds = rg.world()
    blob = _Blob(rg)
    for si, skin_ in enumerate(blob.doc["skins"]):
        try:
            blob.set_ibm(si, np.linalg.inv(worlds[skin_["joints"]]))
        except np.linalg.LinAlgError:
            raise C3DError(f"{o.name}'s skeleton has a joint of no size, so it cannot be bound there") from None
    _install(scene, o, blob, reskin=False)
    return fitted, moved


def studio_summary(scene: Scene, o: Obj) -> Optional[Dict[str, Any]]:
    """What the Studio's Rig section lists (small): bones (names, parents as joint numbers, mirror partners),
    animations, the bones fitted since the mesh was bound, the end markers. None when o has no kept skeleton (or one
    the rig tools cannot edit)."""
    try:
        sk = skeleton(scene, o)
    except C3DError:
        return None
    parents = []
    for j in range(sk.n_joints):
        p = sk.parent_joint(j)
        parents.append(-1 if p is None else int(p))
    return {"bones": sk.joint_names, "parents": parents, "mirror": [int(x) for x in mirror_joints(sk)],
            "clips": [{"name": c.name, "start": c.start, "end": c.end} for c in sk.clips],
            "fitted": [sk.joint_names[i] for i in fitted_joints(sk)],
            "leaves": [i for i, n in enumerate(sk.joint_names) if is_leaf_name(n)]}

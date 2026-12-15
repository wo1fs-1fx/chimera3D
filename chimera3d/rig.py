"""Skinned meshes ("rigs"): what Chimera3D keeps of a glTF skeleton, how edits treat it, and how exports write it back.

What is kept
------------
A mesh imported from a skinned glTF keeps, per vertex, its four bone influences: ``Mesh.joints`` (N,4) uint16, indices
into its skin's joints, and ``Mesh.weights`` (N,4) float32, rows summing to 1. The skeleton is kept as the file had it,
in ``Scene.rigs[key] = (JSON bytes, binary bytes)``: a glTF fragment (BLOB_VERSION) with the skeleton's nodes (the
skins' joints, their ancestors up to the scene root and their descendants; names and TRS verbatim), the skins with
their inverse bind matrices, and the animations' joint channels (every sampler's keys as float32 in the binary).
The object points at it with ``Obj.meta['rig'] = {'key', 'skin', 'inst', 'bones', 'animations', 'lost'}`` and, when it
is not the plain axis change G2C4, 'root' (16 floats, row major):

* key: the rig in Scene.rigs; skin: which of its skins this mesh uses; inst: which copy of the skeleton (a duplicate
  gets its own, so two characters walk apart); bones: joints in that skin; animations: clips in the rig; lost: the
  file's animations that also moved what Chimera3D does not keep (morph targets, props);
* root maps rig space to the object's local space. Rig space is the source file's glTF world space with every node at
  its own TRS (the rest pose): an imported mesh's vertices are root @ (that rest pose's skinned positions).

``Scene.rig_of(o)`` says whether o's rig is kept (its key is in Scene.rigs and its joints and weights fit its vertices
and skin); everything else asks it, so a damaged or hand-edited scene reads as static, never as an error. A static
mesh from a rigged file keeps ``meta['rig'] = {'bones', 'animations'}`` (+ 'dropped': the command that dropped it).

Edits
-----
move, rotate, scale, fit, ground, center, face and upaxis change only the object's TRS, which the skeleton's root
carries on export. apply (and a shear set_local bakes) moves the vertices and folds the same matrix into 'root'
(baked). The rows go by index wherever vertices are kept or copied: mesh_utils (take_vertices: clean, separate;
concat_meshes when every part has them; merge_vertex_groups keeps identical rows and gives mixed groups their 4
biggest summed weights), points._mesh_keep_faces (crop, decimate's loose triangles), cut (a cut point takes the rows
of its end on the kept side, a cap vertex its rim vertex's) and transform's mesh_transformed; the simplifier gives
each output vertex the rows of the original vertex its surviving wedge was (decimate, lowpoly), and keeps vertices on
one spot with other bones apart (simplify.bone_groups). Every command that changes the scene runs between before()
and after() (cli.Session.run_line): a mesh whose kept rig no longer fits its vertices keeps the rows of the old
vertices an edit left as they were in front of its new ones (subdivide, fill-holes, solidify) and gives every other
vertex the rows of the nearest original vertex (in world space; of the one on that spot whose faces lie nearest its
own where several sit there on different bones: a segmented character's split seam, _by_faces, whose two rings the
reader leaves a float step or so apart, still one spot: _spots), when at least TRANSFER_SHARE of its vertices lie
within TRANSFER_REACH of its bounding diagonal of one (subdivide --smooth and a thin solidify keep a rig; mirror's
copy keeps it only where the copy lies on the mesh, as a symmetric mesh mirrored onto itself, so mirroring half a
model drops it); else its rig is dropped, with a note. A command that skews a rigged mesh (an uneven scale after a
turn, its own or a parent's), which no skeleton root can hold, makes it static too, with a note (scale --local
stretches along its own axes and keeps it). cut ... both and separate give their new pieces the character's
skeleton. unrig drops one on purpose; join keeps one for a skeleton copy's own parts when their skins fit in one
(joinable: FBX2glTF's one skin per mesh with only its joints does); array --join never.

Export
------
.glb and .gltf (targets blender and web): plan() groups kept meshes by (key, inst). The group's root
R = C2G4 @ W @ root of its first mesh (W: its world matrix) goes on the skeleton's own single root node when it has one
that is no joint and is not animated (Blender's 'Armature', or the node an earlier export added), else on a new root
node; the skeleton's nodes, inverse bind matrices and clips are written as they were (one glTF animation per clip, all
copies of a skeleton in it, after the cameras' move); each mesh goes back to the bind pose (inverse_skin) at the scene
root with no transform. So every viewer that skins (Blender, three.js, Godot, Chimera3D's own reader) shows the
scene's rest pose, and the clips play under R. An R that is no TRS (a skew the check did not see: a scene edited by
hand), or a rig that cannot be read back: that group is written static, with a note; .obj, .ply, .stl and Mixxer
files are static, with a note. Normals follow one rule, here and in the glTF reader: the blend of the joints' normal
matrices (normal_mats: inverse transposes, as the glTF Sample Viewer and Blender shade them), so a round trip gives
them back, an uneven resize (R's scale) included; three.js applies the joint matrices as they are and shades such a
resize off (docs/ARCHITECTURE.md, Rigs).

Limits: morph targets (shape keys, and their clips' weights channels) are not kept; a mesh, camera or light hung on a
bone comes in as its own static object, posed at rest; only JOINTS_0/WEIGHTS_0 (4 influences) are read; a character
of several meshes comes in as several objects that share one skeleton (move them together: all, or join them when
joinable); a join with a static prop drops the skeleton. The import says what it did not keep, and the Studio asks
before it writes over a file that has any of these (gltf.rig_summary: 'morphs', 'props').
"""
from __future__ import annotations

import functools
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .scene import Mesh, Obj, Scene, matrix3_to_quat, normal_matrix

BLOB_VERSION = 1
G2C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)      # glTF Y-up -> c3d Z-up (io.convert)
G2C4 = np.eye(4)
G2C4[:3, :3] = G2C
C2G4 = np.eye(4)
C2G4[:3, :3] = G2C.T
PATHS = ("translation", "rotation", "scale")
NCOMP = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}
TRANSFER_SHARE = 0.99        # after an edit, rows come from the nearest original vertex only when this share ...
TRANSFER_REACH = 0.05        # ... of the new vertices lies within this share of the bounding diagonal of one
SINGULAR = 1e-9              # a blended bone matrix this flat (|det| relative to its size) cannot be undone
SPOT = 1e-6                  # original vertices this close (share of the bounding diagonal) sit on one spot (_spots)
TRS_TOL = 1e-6


# ---------------------------------------------------------------- the kept skeleton

class Rig:
    """A kept skeleton read back from its Scene.rigs bytes (read()); read-only. doc: the blob's JSON (nodes, roots,
    skins [{joints, ibm, skeleton?, name?}], animations [{name?, samplers [{input, output, interpolation}],
    channels [{sampler, target {node, path}}]}], accessors [{offset, count, type, min?, max?}], source, lost)."""

    def __init__(self, doc: Dict[str, Any], binary: bytes):
        self.doc, self.bin = doc, binary
        self.nodes: List[Dict[str, Any]] = doc["nodes"]
        self.roots: List[int] = doc["roots"]
        self.skins: List[Dict[str, Any]] = doc["skins"]
        self.animations: List[Dict[str, Any]] = doc["animations"]
        self.accessors: List[Dict[str, Any]] = doc["accessors"]
        self._world: Optional[np.ndarray] = None

    def array(self, ai: int) -> np.ndarray:
        """Accessor ai's values: float32 (count, components)."""
        a = self.accessors[ai]
        nc = NCOMP[a["type"]]
        return np.frombuffer(self.bin, np.float32, int(a["count"]) * nc, int(a["offset"])).reshape(-1, nc)

    def data(self, ai: int) -> bytes:
        a = self.accessors[ai]
        n = int(a["count"]) * NCOMP[a["type"]] * 4
        return self.bin[int(a["offset"]):int(a["offset"]) + n]

    def world(self) -> np.ndarray:
        """(nodes, 4, 4) world matrices of the rest pose, in rig space."""
        if self._world is None:
            w = np.zeros((len(self.nodes), 4, 4))
            stack = [(r, np.eye(4)) for r in self.roots]
            while stack:
                i, pw = stack.pop()
                w[i] = pw @ node_matrix(self.nodes[i])
                stack.extend((c, w[i]) for c in self.nodes[i].get("children", []))
            self._world = w
        return self._world

    def joints(self, s: int) -> List[int]:
        return list(self.skins[s]["joints"])

    def ibm(self, s: int) -> np.ndarray:
        """(K, 4, 4) inverse bind matrices of skin s (glTF stores them column-major)."""
        return self.array(self.skins[s]["ibm"]).astype(np.float64).reshape(-1, 4, 4).transpose(0, 2, 1)

    def skin_mats(self, s: int) -> np.ndarray:
        """(K, 4, 4) joint world @ inverse bind matrix of skin s: what a vertex of the bind pose goes through."""
        return self.world()[self.joints(s)] @ self.ibm(s)

    def joint_set(self) -> set:
        return {j for sk in self.skins for j in sk["joints"]}

    def animated(self) -> set:
        return {c["target"]["node"] for an in self.animations for c in an["channels"]}

    def foldable_root(self) -> Optional[int]:
        """The skeleton's own single root node when an export may put the object's transform on it: no joint, not
        animated (Blender's 'Armature', Mixamo's 0.01 'Armature', the node an earlier export added). Else None."""
        if len(self.roots) != 1:
            return None
        r = self.roots[0]
        return None if r in self.joint_set() or r in self.animated() else r

    def bone_names(self, skins: Sequence[int]) -> Optional[frozenset]:
        """The joint names of these skins, or None when one is unnamed (as gltf.rig_summary reads them)."""
        out = set()
        for s in skins:
            for j in self.skins[s]["joints"]:
                nm = self.nodes[j].get("name")
                if not isinstance(nm, str) or not nm:
                    return None
                out.add(nm)
        return frozenset(out)

    def clip_names(self) -> Optional[frozenset]:
        out = set()
        for an in self.animations:
            nm = an.get("name")
            if not isinstance(nm, str) or not nm:
                return None
            out.add(nm)
        return frozenset(out)


def node_matrix(node: Dict[str, Any]) -> np.ndarray:
    """A glTF node's local 4x4 (matrix, or translation @ rotation @ scale)."""
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4)
    t = node.get("translation", [0, 0, 0])
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    s = node.get("scale", [1, 1, 1])
    q = np.array([w, x, y, z], dtype=np.float64)
    q = q / (np.linalg.norm(q) or 1.0)
    w, x, y, z = q
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m[:3, :3] = r * np.asarray(s, dtype=np.float64)[None, :]
    m[:3, 3] = t
    return m


def _index(v: Any, n: int) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and 0 <= v < n


def _numbers(v: Any, n: int) -> bool:
    return isinstance(v, list) and len(v) == n and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                       and math.isfinite(x) for x in v)


def _named(x: Dict[str, Any]) -> bool:
    """A blob item's name, when it has one, is text (a hand-edited list or number would be written as it is)."""
    return "name" not in x or isinstance(x["name"], str)


def _valid(d: Any, nbin: int) -> bool:
    """A blob's JSON that the writer can use as it is: every index in range, every accessor inside the binary, the
    nodes one forest under its roots, every name text."""
    if not isinstance(d, dict) or d.get("version") != BLOB_VERSION:
        return False
    nodes, roots, skins, anims, accs = (d.get(k) for k in ("nodes", "roots", "skins", "animations", "accessors"))
    if not all(isinstance(x, list) for x in (nodes, roots, skins, anims, accs)) or not nodes or not roots:
        return False
    nn, na = len(nodes), len(accs)
    for a in accs:
        if not (isinstance(a, dict) and isinstance(a.get("type"), str) and a["type"] in NCOMP
                and isinstance(a.get("count"), int) and isinstance(a.get("offset"), int)
                and a["count"] >= 0 and a["offset"] >= 0 and a["offset"] % 4 == 0
                and a["offset"] + a["count"] * NCOMP[a["type"]] * 4 <= nbin):
            return False
    parent: Dict[int, int] = {}
    for i, nd in enumerate(nodes):
        if not isinstance(nd, dict) or not _named(nd):
            return False
        if "matrix" in nd and not _numbers(nd["matrix"], 16):
            return False
        for k, n in (("translation", 3), ("rotation", 4), ("scale", 3)):
            if k in nd and not _numbers(nd[k], n):
                return False
        kids = nd.get("children", [])
        if not isinstance(kids, list) or not all(_index(c, nn) and c not in parent and c != i for c in kids):
            return False
        for c in kids:
            parent[c] = i
    if not all(_index(r, nn) and r not in parent for r in roots) or len(set(roots)) != len(roots):
        return False
    seen, stack = set(), list(roots)                 # every node once, under a root (no loops)
    while stack:
        i = stack.pop()
        if i in seen:
            return False
        seen.add(i)
        stack.extend(nodes[i].get("children", []))
    if len(seen) != nn:
        return False
    for sk in skins:
        if not (isinstance(sk, dict) and _named(sk) and isinstance(sk.get("joints"), list) and sk["joints"]
                and all(_index(j, nn) for j in sk["joints"]) and _index(sk.get("ibm"), na)
                and accs[sk["ibm"]]["type"] == "MAT4" and accs[sk["ibm"]]["count"] == len(sk["joints"])
                and ("skeleton" not in sk or _index(sk["skeleton"], nn))):
            return False
    for an in anims:
        if not (isinstance(an, dict) and _named(an) and isinstance(an.get("samplers"), list)
                and isinstance(an.get("channels"), list)):
            return False
        for s in an["samplers"]:
            if not (isinstance(s, dict) and _index(s.get("input"), na) and _index(s.get("output"), na)
                    and s.get("interpolation", "LINEAR") in ("LINEAR", "STEP", "CUBICSPLINE")
                    and accs[s["input"]]["type"] == "SCALAR"):
                return False
        for c in an["channels"]:
            tg = c.get("target") if isinstance(c, dict) else None
            if not (isinstance(tg, dict) and _index(c.get("sampler"), len(an["samplers"]))
                    and _index(tg.get("node"), nn) and tg.get("path") in PATHS):
                return False
    return True


@functools.lru_cache(maxsize=8)
def read(js: bytes, binary: bytes) -> Optional[Rig]:
    """The Rig in a Scene.rigs entry, or None when its parts do not read back as one (a damaged scene). Cached: the
    bytes never change (a scene's copies share them)."""
    try:
        doc = json.loads(bytes(js).decode("utf-8"))
        if not _valid(doc, len(binary)):
            return None
    except (UnicodeDecodeError, ValueError, RecursionError, TypeError, KeyError, IndexError, AttributeError,
            OverflowError):                          # (a hand-edited blob no check foresaw: damaged, never an error)
        return None
    return Rig(doc, bytes(binary))


def rig_in(scene: Scene, o: Obj) -> Optional[Rig]:
    """The Rig an object's kept skeleton is (None when it has none, or it cannot be read)."""
    r = scene.rig_of(o)
    if r is None:
        return None
    js, binary = scene.rigs[r["key"]]
    return read(js, binary)


def root_of(rig: Dict[str, Any]) -> np.ndarray:
    """meta['rig']['root']: rig space -> the object's local space (G2C4 when it is not set, or not 16 numbers)."""
    r = rig.get("root") if isinstance(rig, dict) else None
    if isinstance(r, (list, tuple)) and len(r) == 16:
        try:
            m = np.asarray(r, dtype=np.float64).reshape(4, 4)
        except (TypeError, ValueError):
            return G2C4.copy()
        if np.isfinite(m).all():
            return m
    return G2C4.copy()


# ---------------------------------------------------------------- math

def trs_of(m: np.ndarray, tol: float = TRS_TOL) -> Optional[Tuple[List[float], List[float], List[float]]]:
    """A 4x4 as glTF translation, rotation (x, y, z, w) and scale (a mirror is a negative scale), or None when a
    node's TRS cannot hold it: a shear, a zero scale, NaN."""
    m = np.asarray(m, dtype=np.float64)
    if m.shape != (4, 4) or not np.isfinite(m).all() or np.abs(m[3] - (0, 0, 0, 1)).max() > tol:
        return None
    a = m[:3, :3]
    s = np.linalg.norm(a, axis=0)
    if not (s > 1e-12).all():
        return None
    r = a / s
    if np.linalg.det(r) < 0:
        k = int(np.argmin(np.diag(r)))
        r[:, k] = -r[:, k]
        s[k] = -s[k]
    if np.abs(r.T @ r - np.eye(3)).max() > tol:
        return None
    q = np.asarray(matrix3_to_quat(r), dtype=np.float64).reshape(4)
    q = q / (np.linalg.norm(q) or 1.0)
    if q[0] < 0:
        q = -q
    return ([float(x) + 0.0 for x in m[:3, 3]], [float(q[1]), float(q[2]), float(q[3]), float(q[0])],
            [float(x) for x in s])


def blend(joints: np.ndarray, weights: np.ndarray, mats: np.ndarray) -> np.ndarray:
    """(N, 3, 4): each vertex's weighted sum of its joints' skin matrices (linear blend skinning)."""
    j = np.clip(np.asarray(joints, dtype=np.int64), 0, len(mats) - 1)
    w = np.asarray(weights, dtype=np.float64)
    out = np.zeros((len(j), 3, 4))
    for k in range(j.shape[1]):
        nz = np.flatnonzero(w[:, k] > 0)
        if len(nz):
            out[nz] += w[nz, k, None, None] * mats[j[nz, k], :3, :]
    return out


def inverse_skin(x: np.ndarray, joints: np.ndarray, weights: np.ndarray,
                 mats: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bind-pose positions v with blend(v) = x (rig space, the rest pose): -> (v, the blended 3x3s, singular), where
    singular marks vertices whose blended bones have (almost) no size: those stay where they are (v = x)."""
    b = blend(joints, weights, mats)
    lin, t = b[:, :, :3], b[:, :, 3]
    size = np.linalg.norm(lin.reshape(len(lin), -1), axis=1) / math.sqrt(3.0)
    with np.errstate(all="ignore"):
        det = np.linalg.det(lin) if len(lin) else np.zeros(0)
        sing = ~(np.abs(det) > SINGULAR * size ** 3) | ~np.isfinite(det)
    if sing.any():
        lin = lin.copy()
        t = t.copy()
        lin[sing] = np.eye(3)
        t[sing] = 0.0
    x = np.asarray(x, dtype=np.float64)
    v = np.linalg.solve(lin, (x - t)[..., None])[..., 0] if len(x) else np.zeros((0, 3))
    return v, lin, sing


def pack(joints: np.ndarray, weights: np.ndarray, n_joints: int) -> Tuple[np.ndarray, np.ndarray]:
    """JOINTS_0 and WEIGHTS_0 as glTF wants them: no joint twice with a weight, weight-less slots on joint 0, rows
    that sum to 1 in float32 (the largest entry takes the rounding); uint8 joints for up to 256 joints, else uint16."""
    j = np.clip(np.asarray(joints, dtype=np.int64), 0, max(int(n_joints) - 1, 0))
    w = np.asarray(weights, dtype=np.float64).copy()
    w[~(np.isfinite(w) & (w > 0))] = 0.0
    for a in range(4):
        for b in range(a + 1, 4):
            dup = (j[:, a] == j[:, b]) & (w[:, b] > 0)
            if dup.any():
                w[dup, a] += w[dup, b]
                w[dup, b] = 0.0
    s = w.sum(axis=1)
    bad = ~(s > 0)
    if bad.any():
        w[bad] = (1.0, 0.0, 0.0, 0.0)
        s[bad] = 1.0
    w /= s[:, None]
    j[w == 0] = 0
    w32 = w.astype(np.float32)
    rows = np.arange(len(w32))
    big = np.argmax(w32, axis=1)
    w32[rows, big] = 0.0
    w32[rows, big] = np.float32(1.0) - w32.sum(axis=1, dtype=np.float32)
    return j.astype(np.uint8 if n_joints <= 256 else np.uint16), w32


def _unit(v: np.ndarray, fallback=(0.0, 1.0, 0.0)) -> np.ndarray:
    ln = np.linalg.norm(v, axis=1, keepdims=True)
    return np.where(ln > 1e-12, v / np.where(ln > 1e-12, ln, 1.0), np.asarray(fallback, dtype=np.float64))


# ---------------------------------------------------------------- export

@dataclass
class Group:
    """Meshes that share one copy of a skeleton (key, inst), in scene order; rig: the skeleton (None when it cannot
    be read); R: rig space -> glTF world (the skeleton root's transform); why: '' (written with its skeleton),
    'damaged' or 'skew' (written static)."""
    key: str
    inst: int
    objs: List[Obj]
    rig: Optional[Rig] = None
    R: Optional[np.ndarray] = None
    why: str = ""
    skins: List[int] = field(default_factory=list)


def plan(scene: Scene, objs: Sequence[Obj]) -> List[Group]:
    """The kept rigs among objs (Scene.rig_of), grouped by (key, inst) in scene order, and whether each can be written
    with its skeleton."""
    order = {id(o): i for i, o in enumerate(scene.objects.values())}
    found: Dict[Tuple[str, int], List[Obj]] = {}
    for o in sorted(objs, key=lambda x: order.get(id(x), len(order))):
        r = scene.rig_of(o)
        if r is not None:
            found.setdefault((r["key"], _int(r.get("inst"))), []).append(o)
    out = []
    for (key, inst), members in found.items():
        g = Group(key=key, inst=inst, objs=members)
        js, binary = scene.rigs[key]
        g.rig = read(js, binary)
        g.skins = sorted({_int(scene.rig_of(o).get("skin")) for o in members})
        if g.rig is None or any(s >= len(g.rig.skins) for s in g.skins) or any(
                len(g.rig.skins[_int(scene.rig_of(o).get("skin"))]["joints"]) != _int(scene.rig_of(o).get("bones"))
                for o in members):
            g.why = "damaged"
        else:
            lead = members[0]
            g.R = C2G4 @ scene.world_matrix(lead) @ root_of(scene.rig_of(lead))
            if trs_of(g.R) is None:
                g.why = "skew"
        out.append(g)
    return out


def _int(v: Any) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else 0


def normal_mats(mats: np.ndarray) -> np.ndarray:
    """(K, 4, 4) skin matrices -> (K, 4, 4) holding each one's normal matrix (the inverse transpose of its 3x3,
    scene.normal_matrix): how a skinned normal follows its joints here (the glTF reader, bind_mesh), as the Khronos
    glTF Sample Viewer and Blender shade one."""
    out = np.zeros((len(mats), 4, 4))
    for k, mk in enumerate(np.asarray(mats, dtype=np.float64)):
        out[k, :3, :3] = normal_matrix(mk)
    return out


def bind_mesh(scene: Scene, o: Obj, rg: Rig, R: np.ndarray, skin: int) -> Tuple[Mesh, int]:
    """o as its skeleton's bind pose (glTF axes, for a writer that turns c3d axes into glTF ones: positions and
    normals come back out of G2C as glTF rig space): its vertices skinned back (inverse_skin) from where the scene
    shows them, its normals so that the blend of its joints' normal matrices (normal_mats, the inverse transposes:
    the glTF reader's rule) turns them back into the scene's (R's own scale too: R's inverse transpose takes nx back
    to the world normal), its faces turned when its transform mirrors it. -> (mesh, vertices whose bones have no
    size)."""
    m = o.data
    w = scene.world_matrix(o)
    x_of = np.linalg.inv(R) @ C2G4 @ w                     # o's local space -> rig space
    p = np.asarray(m.positions, dtype=np.float64)
    x = p @ x_of[:3, :3].T + x_of[:3, 3]
    mats = rg.skin_mats(skin)
    v, lin, sing = inverse_skin(x, m.joints, m.weights, mats)
    nrm = None
    if m.normals is not None and len(m.normals) == m.n_verts:
        nx = _unit(np.nan_to_num(np.asarray(m.normals, dtype=np.float64)) @ normal_matrix(x_of).T)
        nb = blend(m.joints, m.weights, normal_mats(mats))[:, :, :3]     # (= lin where the bones only turn)
        size = np.linalg.norm(nb.reshape(len(nb), -1), axis=1) / math.sqrt(3.0)
        with np.errstate(all="ignore"):
            det = np.linalg.det(nb) if len(nb) else np.zeros(0)
            ok = ~sing & (np.abs(det) > SINGULAR * size ** 3) & np.isfinite(det)
        nv = nx.copy()
        if ok.any():
            nv[ok] = np.linalg.solve(nb[ok], nx[ok][..., None])[..., 0]
        nrm = _unit(nv) @ G2C.T
    faces = m.faces[:, [0, 2, 1]] if np.linalg.det(w[:3, :3]) < 0 else m.faces
    out = Mesh(positions=v @ G2C.T, faces=faces, normals=nrm, colors=m.colors, uvs=m.uvs,
               face_materials=m.face_materials, smooth=m.smooth)
    return out, int(sing.sum())


def static_note(g: Group) -> str:
    """Why a group was written without its skeleton."""
    who = g.objs[0].name if len(g.objs) == 1 else ", ".join(o.name for o in g.objs[:3])
    if g.why == "skew":
        return (f"{who} is skewed (an uneven scale after a turn, its own or a parent's), which a skeleton's root "
                f"cannot hold: written as a static mesh (undo that scale to keep the skeleton: fit cannot take a skew "
                f"out)")
    return f"{who}: its skeleton could not be read back from the scene: written as a static mesh"


def written_summary(scene: Scene, objs: Optional[Sequence[Obj]] = None) -> Optional[Dict[str, Any]]:
    """What a .glb export of these objects (default: every mesh, hidden ones too) writes of skeletons, as
    gltf.rig_summary(names=True) reads that file back: {'bones': the biggest skin, 'animations': clips, 'names':
    (bone names, clip names; None for unnamed ones)}, or None when it writes none."""
    pool = [o for o in scene.objects.values() if o.kind == "mesh"] if objs is None else list(objs)
    groups = [g for g in plan(scene, pool) if not g.why]
    if not groups:
        return None
    bones, bnames, cnames, clips, rigs = 0, set(), set(), 0, {}
    named_b = named_c = True
    for g in groups:
        for s in g.skins:
            bones = max(bones, len(g.rig.skins[s]["joints"]))
        nb = g.rig.bone_names(g.skins)
        if nb is None:
            named_b = False
        else:
            bnames |= nb
        rigs.setdefault(g.key, g.rig)
    for rg in rigs.values():
        nc = rg.clip_names()
        if nc is None:
            named_c = False
        else:
            cnames |= nc
    clips = len(clip_sets([(k, rg, ai) for k, rg in rigs.items() for ai in range(len(rg.animations))]))
    return {"bones": bones, "animations": clips,
            "names": (frozenset(bnames) if named_b else None, frozenset(cnames) if named_c else None)}


def clip_sets(clips: Sequence[Tuple[str, Rig, int]]) -> List[List[Tuple[str, Rig, int]]]:
    """The kept clips (key, rig, clip) an export writes, as it writes them: one glTF animation each, except that the
    copies of one animation the reader split over several skeletons (a file whose animation moves several copies of
    a character: each copy its own rig) go back into one: clips of other rigs with the same name and the same keys."""
    out: List[List[Tuple[str, Rig, int]]] = []
    seen: Dict[Any, List[int]] = {}
    for key, rg, ai in clips:
        an = rg.animations[ai]
        nm = an.get("name") if isinstance(an.get("name"), str) else None
        sig = (nm, tuple((rg.data(s["input"]), rg.data(s["output"]), s.get("interpolation", "LINEAR"))
                         for s in an["samplers"]))
        for gi in seen.get(sig, []):
            if all(k != key for k, _, _ in out[gi]):           # (never two clips of one rig: those stay two)
                out[gi].append((key, rg, ai))
                break
        else:
            seen.setdefault(sig, []).append(len(out))
            out.append([(key, rg, ai)])
    return out


# ---------------------------------------------------------------- what edits do

def counts_words(nb: int, na: int) -> str:
    """'65 bones and 20 animations' (a count of 0 is left out)."""
    b = f"{nb} bone{'s' if nb != 1 else ''}" if nb else ""
    a = f"{na} animation{'s' if na != 1 else ''}" if na else ""
    return " and ".join(x for x in (b, a) if x)


def static_meta(rig: Dict[str, Any], dropped: Optional[str] = None) -> Dict[str, Any]:
    """meta['rig'] of a mesh whose skeleton is gone: its counts (and the command that dropped it)."""
    out = {"bones": rig.get("bones", 0), "animations": rig.get("animations", 0)}
    if dropped:
        out["dropped"] = dropped
    return out


def make_static(o: Obj, dropped: str) -> Optional[Dict[str, Any]]:
    """Drop o's skeleton (its meta['rig'] keeps the counts and who dropped it; joints and weights go). -> the rig it
    had (None when it had no kept one)."""
    rig = o.meta.get("rig") if isinstance(o.meta, dict) else None
    if not isinstance(rig, dict) or "key" not in rig:
        return None
    o.meta["rig"] = static_meta(rig, dropped)
    if o.kind == "mesh" and o.data is not None:
        o.data.joints = o.data.weights = None
    return rig


def baked(o: Obj, m: np.ndarray) -> None:
    """o's vertices just went through the 4x4 m (apply, a baked shear): its skeleton's root goes with them, so the
    skeleton stays where it was."""
    rig = o.meta.get("rig") if isinstance(o.meta, dict) else None
    if isinstance(rig, dict) and isinstance(rig.get("key"), str):
        rig["root"] = [float(x) for x in (np.asarray(m, dtype=np.float64) @ root_of(rig)).reshape(-1)]


def fresh_instances(scene: Scene, objs: Sequence[Obj]) -> None:
    """Copies just made (duplicate, array): each copy of a skeleton gets its own (inst), so the copies are separate
    characters on export; copies made of one copy (several meshes of one character) share theirs."""
    groups: Dict[Tuple[str, int], List[Obj]] = {}
    for o in objs:
        rig = o.meta.get("rig") if isinstance(o.meta, dict) else None
        if isinstance(rig, dict) and isinstance(rig.get("key"), str):
            groups.setdefault((rig["key"], _int(rig.get("inst"))), []).append(o)
    for (key, _), members in groups.items():
        top = max((_int(x.meta["rig"].get("inst")) for x in scene.objects.values()
                   if isinstance(x.meta, dict) and isinstance(x.meta.get("rig"), dict)
                   and x.meta["rig"].get("key") == key), default=0)
        for o in members:
            o.meta["rig"] = dict(o.meta["rig"], inst=top + 1)


def copy_to(src: Obj, dst: Obj) -> None:
    """A piece cut from src (separate) is part of the same character: it shares src's skeleton."""
    rig = src.meta.get("rig") if isinstance(src.meta, dict) else None
    if isinstance(rig, dict):
        dst.meta["rig"] = json.loads(json.dumps(rig))


def kept_tail(scene: Scene, o: Obj) -> str:
    """'; skeleton and 20 animations kept' for a command's line, when o's skeleton is kept."""
    r = scene.rig_of(o)
    if r is None:
        return ""
    na = _int(r.get("animations"))
    return f"; skeleton{f' and {na} animation' + ('s' if na != 1 else '') if na else ''} kept"


def _skin_map(rg: Rig, s: int, big: int) -> Optional[np.ndarray]:
    """Skin s's joints as indices into skin big's, when big holds each of them with the same inverse bind matrix
    (a mesh's rows then move it the same on either skin), else None."""
    where: Dict[int, int] = {}
    for i, j in enumerate(rg.joints(big)):
        where.setdefault(j, i)
    if any(j not in where for j in rg.joints(s)):
        return None
    m = np.array([where[j] for j in rg.joints(s)], dtype=np.int64)
    a, b = rg.ibm(s), rg.ibm(big)[m]
    if len(a) and not np.abs(a - b).max() <= 1e-6 * max(1.0, float(np.abs(b).max())):
        return None
    return m


def _join_fit(scene: Scene, objs: Sequence[Obj]) -> Tuple[Optional[Tuple[int, List[Optional[np.ndarray]]]],
                                                           Optional[Obj], str]:
    """Can a join of objs keep their skeleton? -> ((the skin the joined mesh uses, each part's joint map into it,
    None for its rows as they are), None, '') when they are all meshes of one skeleton copy whose skins fit in one of
    theirs (it holds every other's joints with the same inverse bind matrices: FBX2glTF and Assimp write one skin per
    mesh with only the joints it uses); else (None, the part that does not fit, why): 'other' (static, or of another
    skeleton or copy), 'skin' (on a skin of the same skeleton that the biggest one cannot hold), 'damaged' (its
    skeleton cannot be read back), 'none' (no part has a kept skeleton)."""
    rigs = [scene.rig_of(o) for o in objs]
    if not any(rigs):
        return None, None, "none"
    first = next(r for r in rigs if r)
    for o, r in zip(objs, rigs):
        if not r or (r["key"], _int(r.get("inst"))) != (first["key"], _int(first.get("inst"))):
            return None, o, "other"
    rg = rig_in(scene, objs[0])
    skins = [_int(r.get("skin")) for r in rigs]
    if rg is None or any(s >= len(rg.skins) for s in skins):
        return None, None, "damaged"
    used = sorted(set(skins), key=lambda s: (-len(rg.skins[s]["joints"]), s))     # (the biggest first)
    for big in used:
        maps = {s: _skin_map(rg, s, big) for s in used}
        if all(m is not None for m in maps.values()):
            return (big, [None if s == big else maps[s] for s in skins]), None, ""
    return None, next(o for o, s in zip(objs, skins) if _skin_map(rg, s, used[0]) is None), "skin"


def joinable(scene: Scene, objs: Sequence[Obj]) -> bool:
    """Would join keep the skeleton of these meshes (all parts of one skeleton copy whose skins fit in one)? A note
    that suggests join for rig mates asks this first."""
    return _join_fit(scene, objs)[0] is not None


def join_plan(scene: Scene, objs: Sequence[Obj], mats: Sequence[np.ndarray]) -> Optional[Dict[str, Any]]:
    """What join does with skeletons: None when none of objs has a kept one; {'keep': meta, 'remap': [(vertices,
    joint map or None) per part]} when they are all the meshes of one skeleton copy whose skins fit in one (_join_fit):
    the joined mesh keeps it, on that skin; else {'drop': static meta, 'tail': what the answer says}."""
    rigs = [scene.rig_of(o) for o in objs]
    if not any(rigs):
        return None
    first = next(r for r in rigs if r)
    fit, bad, why = _join_fit(scene, objs)
    if fit is not None:
        big, maps = fit
        order = {id(o): i for i, o in enumerate(scene.objects.values())}
        lead = min(range(len(objs)), key=lambda i: order.get(id(objs[i]), 0))
        meta = json.loads(json.dumps(rigs[lead]))
        meta["skin"] = big
        meta["bones"] = len(rig_in(scene, objs[0]).skins[big]["joints"])
        meta["root"] = [float(x) for x in (np.asarray(mats[lead]) @ root_of(rigs[lead])).reshape(-1)]
        return {"keep": meta, "remap": [(o.data.n_verts, m) for o, m in zip(objs, maps)]}
    owner = next(o for o, r in zip(objs, rigs) if r)
    if why == "other":
        why = f"{bad.name} has no place on {owner.name}'s skeleton (join only {owner.name}'s own parts to keep it)"
    elif why == "skin":
        if bad is owner:
            owner = next(o for o in objs if o is not bad)
        why = (f"{bad.name} uses another skin of {owner.name}'s skeleton, which join cannot merge (keep them apart to "
               f"keep it: fit, move and scale them with all)")
    else:
        why = "its skeleton could not be read back from the scene"
    # (the counts of the first part's skeleton copy, from its biggest skin among the parts: the hat's own skin of 1
    # bone typed first still drops a skeleton of 3)
    same = [r for r in rigs if r and (r["key"], _int(r.get("inst"))) == (first["key"], _int(first.get("inst")))]
    most = max(same, key=lambda r: _int(r.get("bones")))
    return {"drop": {"bones": _int(most.get("bones")), "animations": _int(most.get("animations")), "dropped": "join"},
            "tail": f"; a static mesh: {why}"}


def join_apply(new: Obj, plan_: Optional[Dict[str, Any]]) -> str:
    """Gives the joined object what join_plan decided (its parts' rows, in their order, moved onto the kept skin).
    -> the answer's tail ('' when it keeps its skeleton)."""
    if not plan_:
        return ""
    remap = plan_.get("remap") or []
    if "keep" in plan_ and new.data is not None and new.data.joints is not None and \
            (not remap or sum(n for n, _ in remap) == new.data.n_verts):
        if any(m is not None for _, m in remap):
            j = np.asarray(new.data.joints, dtype=np.int64).copy()
            off = 0
            for n, m in remap:
                if m is not None:
                    j[off:off + n] = m[np.clip(j[off:off + n], 0, len(m) - 1)]
                off += n
            new.data.joints = np.ascontiguousarray(j.astype(np.uint16))
        new.meta["rig"] = plan_["keep"]
        return ""
    new.meta["rig"] = plan_.get("drop") or static_meta(plan_.get("keep", {}), "join")
    if new.data is not None:
        new.data.joints = new.data.weights = None
    return plan_.get("tail", "")


def mirror_in_place(scene: Scene, o: Obj, k: int, axis: str) -> str:
    """mirror --no-copy on a rigged mesh: flips it along its local axis k about its box's middle (as the plain flip
    does) by its transform (a mirror is a negative scale, which a skeleton's root holds), so the vertices keep their
    bones; its children stay where they are. -> the answer's line."""
    from .ops.transform import children, set_local, set_world
    m = o.data
    p = np.asarray(m.positions, dtype=np.float64)[:, k]
    p = p[np.isfinite(p)]
    c = float((p.min() + p.max()) / 2) if len(p) else 0.0
    flip = np.eye(4)
    flip[k, k] = -1.0
    flip[k, 3] = 2.0 * c
    kids = [(ch, scene.world_matrix(ch)) for ch in children(scene, o)]
    set_local(scene, o, o.local_matrix() @ flip)
    for ch, w in kids:
        set_world(scene, ch, w)
    return (f"mirror {o.name}: flipped along {axis} in place ({m.n_faces:,} tris) by its transform, so its "
            f"skeleton and animations are kept")


# ---------------------------------------------------------------- the check around every command

@dataclass
class Tracked:
    """A kept rig as it was before a command: its object, vertices (object space), faces, rows and world matrix,
    whether its skeleton's root was skewed already (no TRS holds it: plan's 'skew'), and whether its own axes were its
    skeleton's (no turn applied into its vertices: _axis_aligned)."""
    obj: Obj
    positions: np.ndarray
    joints: np.ndarray
    weights: np.ndarray
    world: np.ndarray
    key: str
    inst: int
    skin: int
    faces: Optional[np.ndarray] = None
    skewed: bool = False
    aligned: bool = True


def before(scene: Scene) -> List[Tracked]:
    """The kept rigs before a command (references: nothing is copied)."""
    out = []
    for o in scene.objects.values():
        r = scene.rig_of(o)
        if r is not None:
            m = o.data
            w, root = scene.world_matrix(o), root_of(r)
            out.append(Tracked(o, m.positions, m.joints, m.weights, w, r["key"], _int(r.get("inst")),
                               _int(r.get("skin")), m.faces, trs_of(C2G4 @ w @ root) is None, _axis_aligned(root)))
    return out


def after(scene: Scene, tracked: Sequence[Tracked], command: str) -> Tuple[List[str], bool]:
    """After a command: every mesh that still says it has a kept skeleton but whose rows no longer fit its vertices
    takes the rows of the nearest original vertex (transfer), or, when its vertices moved too far for that, becomes
    static; so does one the command skewed (_skewed). -> (notes for the answer, whether anything changed). Never
    fails the command it follows: should anything go wrong here, meshes whose rows no longer fit become static."""
    if not tracked:
        return [], False
    try:
        with np.errstate(all="ignore"):
            notes, touched = _after(scene, tracked, command)
            skewed = _skewed(scene, tracked, command)
            if skewed:
                notes.append(_skew_note(skewed, command, tracked))
            return notes, touched or bool(skewed)
    except Exception:  # noqa: BLE001 - the command worked; a skeleton that no longer fits is dropped instead
        gone = []
        for o in scene.objects.values():
            rig = o.meta.get("rig") if isinstance(o.meta, dict) else None
            if isinstance(rig, dict) and isinstance(rig.get("key"), str) and scene.rig_of(o) is None:
                make_static(o, command)
                gone.append(o.name)
        one = len(gone) == 1
        return ([f"{command}: {', '.join(gone[:3])}{f' +{len(gone) - 3} more' if len(gone) > 3 else ''} "
                 f"{'is' if one else 'are'} static now ({'its' if one else 'their'} skeleton no longer fits "
                 f"{'it' if one else 'them'})"] if gone else [], bool(gone))


def _after(scene: Scene, tracked: Sequence[Tracked], command: str) -> Tuple[List[str], bool]:
    mine = {id(t.obj): t for t in tracked}
    dropped: List[Tuple[Obj, Dict[str, Any]]] = []
    touched = False
    for o in list(scene.objects.values()):
        rig = o.meta.get("rig") if isinstance(o.meta, dict) else None
        if not (isinstance(rig, dict) and isinstance(rig.get("key"), str)) or scene.rig_of(o) is not None:
            continue
        if id(o) in mine:
            src = [mine[id(o)]]
        else:
            want = (rig["key"], _int(rig.get("inst")), _int(rig.get("skin")))
            src = [t for t in tracked if (t.key, t.inst, t.skin) == want]
            if not src:
                continue                                # (it was not a kept rig before this command either)
        touched = True
        own = src[0] if len(src) == 1 and src[0].obj is o else None
        if own is not None and o.kind == "mesh" and o.data is not None and o.data.n_verts == len(own.positions) \
                and own.faces is not None and np.array_equal(o.data.faces, own.faces):
            rows = (own.joints, own.weights)        # (the same vertices, moved or recoloured: rows by index)
        else:
            rows = transfer(scene, o, src) if src and o.kind == "mesh" and o.data is not None else None
        if rows is not None:
            o.data.joints, o.data.weights = rows
            if scene.rig_of(o) is not None:
                continue
        dropped.append((o, make_static(o, command) or rig))
    if not dropped:
        return [], touched
    one = len(dropped) == 1
    several = len({(r.get("key"), _int(r.get("inst"))) for _, r in dropped}) > 1
    head = (f"{command} changed {_names(dropped)} too much to keep {'its' if one else 'their'} "
            f"skeleton{'s' if several else ''}")
    return [_drop_note(head, dropped)], touched


def _names(dropped: Sequence[Tuple[Obj, Dict[str, Any]]]) -> str:
    return ", ".join(o.name for o, _ in dropped[:3]) + (f" +{len(dropped) - 3} more" if len(dropped) > 3 else "")


def _drop_note(head: str, dropped: Sequence[Tuple[Obj, Dict[str, Any]]], tail: str = "") -> str:
    """'<head>: a static mesh now (its skeleton of 3 bones and 2 animations are gone; undo brings them back<tail>)':
    what the check says about meshes a command left static (dropped: (mesh, the rig it had))."""
    one = len(dropped) == 1
    rigs = {(r.get("key"), _int(r.get("inst"))) for _, r in dropped}
    nb, na = _int(dropped[0][1].get("bones")), _int(dropped[0][1].get("animations"))
    if len(rigs) == 1:
        what = f"{'its' if one else 'their'} skeleton" + (f" of {counts_words(nb, 0)}" if nb else "") + \
            (f" and {counts_words(0, na)}" if na else "")
    else:
        na = max(_int(r.get("animations")) for _, r in dropped)
        what = "their skeletons" + (" and animations" if na else "")
    return (f"{head}: {'a static mesh' if one else 'static meshes'} now ({what} {'are' if na else 'is'} gone; undo "
            f"brings {'them' if na else 'it'} back{tail})")


def _skewed(scene: Scene, tracked: Sequence[Tracked], command: str) -> List[Tuple[Obj, Dict[str, Any]]]:
    """Kept rigs this command skewed (an uneven scale after a turn, the mesh's own or a parent's: plan's 'skew', which
    no skeleton root can hold): the first mesh of each such skeleton copy becomes static (a next one, if any, then
    carries the skeleton), so nothing says it keeps a skeleton an export cannot write. A rig that was skewed before
    the command (a scene edited by hand) is left to the export, which says so. -> [(mesh, the rig it had)]."""
    was = {id(t.obj): t.skewed for t in tracked}
    keys = {t.key for t in tracked if t.skewed}
    out: List[Tuple[Obj, Dict[str, Any]]] = []
    for _ in range(len(scene.objects)):
        leads: Dict[Tuple[str, int], Obj] = {}           # (each copy's first mesh in scene order, as plan() takes it)
        for o in scene.objects.values():
            r = scene.rig_of(o)
            if r is not None:
                leads.setdefault((r["key"], _int(r.get("inst"))), o)
        bad = [o for (key, _), o in leads.items() if not was.get(id(o), key in keys)
               and trs_of(C2G4 @ scene.world_matrix(o) @ root_of(scene.rig_of(o))) is None]
        if not bad:
            break
        out += [(o, make_static(o, command)) for o in bad]
    return out


def _skew_note(skewed: Sequence[Tuple[Obj, Dict[str, Any]]], command: str, tracked: Sequence[Tracked]) -> str:
    one = len(skewed) == 1
    head = f"{command} skewed {_names(skewed)} (an uneven scale after a turn), which a skeleton cannot follow"
    o, rig = skewed[0]
    back = "them" if _int(rig.get("animations")) else "it"
    # (scale --local keeps a skeleton when the mesh's own axes were its skeleton's: no parent's scale in between, and
    # no turn applied into its vertices before this command)
    aligned = next((t.aligned for t in tracked if t.obj is o), _axis_aligned(root_of(rig)))
    tail = (f"; scale {o.name} x,y,z --local stretches it along its own axes and keeps {back}"
            if command == "scale" and one and not o.parent and aligned else "")
    return _drop_note(head, skewed, tail)


def _axis_aligned(m: np.ndarray) -> bool:
    """Does a 4x4 only swap, flip and scale the axes (no turn in between)? An object's scale along its own axes then
    keeps its skeleton's root a TRS."""
    a = np.asarray(m, dtype=np.float64)[:3, :3]
    n = np.linalg.norm(a, axis=0)
    return bool((n > 1e-12).all() and (np.abs(a / np.where(n > 1e-12, n, 1.0)).max(axis=0) > 1 - 1e-6).all())


def transfer(scene: Scene, o: Obj, src: Sequence[Tracked]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Rows for o's vertices from its mesh before the command (src). An edit that only added vertices after the old
    ones, which it left as they were (subdivide, fill-holes, solidify: the old vertices a prefix), keeps theirs by
    index. Every other vertex takes the rows of the nearest original vertex (world space); where several original
    vertices share that spot on different bones (the split seam of a segmented character: a head piece's ring on
    the neck's, which the reader leaves a float step or so apart: _spots), of the one whose own faces lie nearest the
    vertex's new faces (_by_faces), so each piece keeps its bones. None when fewer than TRANSFER_SHARE of them lie
    within TRANSFER_REACH of the bounding diagonal of an original vertex (the mesh moved, grew or was copied too far
    for its bones)."""
    m = o.data
    n = m.n_verts
    if not n:
        return np.zeros((0, 4), np.uint16), np.zeros((0, 4), np.float32)
    pre = 0
    if len(src) == 1 and src[0].obj is o and len(src[0].positions) <= n and \
            np.array_equal(np.asarray(m.positions[:len(src[0].positions)]), np.asarray(src[0].positions),
                           equal_nan=True):
        pre = len(src[0].positions)
    if pre == n:
        return np.ascontiguousarray(src[0].joints), np.ascontiguousarray(src[0].weights)
    sp = np.concatenate([np.asarray(t.positions, dtype=np.float64) @ t.world[:3, :3].T + t.world[:3, 3] for t in src])
    sj = np.concatenate([t.joints for t in src])
    sw = np.concatenate([t.weights for t in src])
    offs = np.cumsum([0] + [len(t.positions) for t in src])
    parts = [np.asarray(t.faces, dtype=np.int64).reshape(-1, 3) + off
             for t, off in zip(src, offs) if t.faces is not None]
    sf = np.concatenate(parts) if parts else np.zeros((0, 3), np.int64)
    w = scene.world_matrix(o)
    dp = np.asarray(m.positions, dtype=np.float64) @ w[:3, :3].T + w[:3, 3]
    ok = np.isfinite(sp).all(axis=1)
    if not ok.any():
        return None
    keep = np.flatnonzero(ok)
    sp, sj, sw = sp[ok], sj[ok], sw[ok]
    renum = np.full(len(ok), -1, np.int64)
    renum[keep] = np.arange(len(keep))
    sf = renum[sf[((sf >= 0) & (sf < len(ok))).all(axis=1)]]
    sf = sf[(sf >= 0).all(axis=1)]
    diag = float(np.linalg.norm(sp.max(axis=0) - sp.min(axis=0)))
    reach = TRANSFER_REACH * diag if diag > 0 else 1e-9
    rest = n - pre                                      # (the vertices that need the nearest one: past the prefix)
    idx = nearest(sp, dp[pre:], reach, need=1.0 - (1.0 - TRANSFER_SHARE) * n / rest)
    if idx is None:
        return None
    idx = _by_faces(sp, sj, sw, sf, idx, dp, np.asarray(m.faces, dtype=np.int64).reshape(-1, 3), pre)
    if pre:
        return (np.ascontiguousarray(np.concatenate([src[0].joints, sj[idx]]).astype(np.uint16)),
                np.ascontiguousarray(np.concatenate([src[0].weights, sw[idx]]).astype(np.float32)))
    return np.ascontiguousarray(sj[idx]), np.ascontiguousarray(sw[idx])


def _by_faces(sp: np.ndarray, sj: np.ndarray, sw: np.ndarray, sf: np.ndarray, idx: np.ndarray, dp: np.ndarray,
              df: np.ndarray, first: int, chunk: int = 2048) -> np.ndarray:
    """nearest()'s pick idx (an original vertex for each new vertex first + i) where other original vertices sit on
    the same spot (_spots) with other bone rows (a split seam: the head piece's ring on the neck's): the one of them
    whose own original faces (sf) lie nearest the centres of the new vertex's new faces (df), so a vertex of the
    head piece takes the head piece's rows. sp, dp: original and new positions (world)."""
    from .simplify import bone_groups
    if not len(idx) or not len(sp):
        return idx
    ginv, gcnt = _spots(sp, sf)
    lab = bone_groups(sj, sw)
    lo = np.full(len(gcnt), np.iinfo(np.int64).max)
    hi = np.full(len(gcnt), -1)
    np.minimum.at(lo, ginv, lab)
    np.maximum.at(hi, ginv, lab)
    amb = np.flatnonzero((lo != hi)[ginv[idx]])        # (new vertices whose nearest spot holds other bones too)
    if not len(amb):
        return idx
    df = df[((df >= 0) & (df < len(dp))).all(axis=1)]
    order = np.argsort(ginv, kind="stable")
    gptr = np.concatenate([[0], np.cumsum(gcnt)])
    optr, olist = _faces_of(len(sp), sf)
    nptr, nlist = _faces_of(len(dp), df)
    cen = dp[df].mean(axis=1) if len(df) else np.zeros((0, 3))
    out = idx.copy()
    for c0 in range(0, len(amb), chunk):
        a = amb[c0:c0 + chunk]
        pa, ps = _expand(gptr, order, ginv[idx[a]])        # (pairs: a new vertex, an original vertex on its spot)
        ta, tf = _expand(optr, olist, ps)                  # (+ each original face of that original vertex)
        qa, qf = _expand(nptr, nlist, first + a[pa[ta]])   # (+ each new face of the new vertex)
        if not len(qa):
            continue
        tri = sp[sf[tf[qa]]]
        d = _point_triangle(cen[qf], tri[:, 0], tri[:, 1], tri[:, 2])
        best = np.full(len(pa), np.inf)
        np.minimum.at(best, ta[qa], np.where(np.isfinite(d), d, np.inf))
        moved = (ps != idx[a[pa]]).astype(np.int64)        # (a tie keeps nearest()'s pick)
        o = np.lexsort((moved, best, pa))
        head = np.ones(len(o), bool)
        head[1:] = pa[o][1:] != pa[o][:-1]
        win = o[head]
        found = np.isfinite(best[win])
        out[a[pa[win[found]]]] = ps[win[found]]
    return out


def _spots(sp: np.ndarray, sf: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The spots of the original vertices sp (world; sf their faces): (a spot id per vertex, each spot's count).
    Vertices share a spot when they are closer than SPOT of the bounding diagonal or a few float32 steps, never a
    twentieth of the median edge (real geometry stays apart): the glTF reader skins the two rings of a split seam,
    one spot in the file, each by its own joint, so they come in a step apart. A near-weld (simplify._near_weld),
    so a pair astride a grid line still shares its spot."""
    from .simplify import _near_weld
    diag = float(np.linalg.norm(sp.max(axis=0) - sp.min(axis=0)))
    tol = max(SPOT * diag, 4.0 * float(np.spacing(np.float32(np.abs(sp).max()))))
    if len(sf):
        e = sp[sf[:: max(1, len(sf) // 100_000)]]      # (a sample is enough for a median)
        el = np.linalg.norm(e[:, (1, 2, 0)] - e, axis=2).reshape(-1)
        el = el[el > 0]
        if len(el):
            tol = min(tol, 0.05 * float(np.median(el)))
    if not 0 < tol < np.inf:                            # (a mesh too big for float64: exact spots)
        _, ginv, gcnt = np.unique(sp, axis=0, return_inverse=True, return_counts=True)
    else:
        _, ginv, gcnt = np.unique(_near_weld(sp, tol), return_inverse=True, return_counts=True)
    return ginv.reshape(-1), gcnt


def _faces_of(n: int, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Each vertex's faces: (ptr (n + 1), face ids), vertex v's are ids[ptr[v]:ptr[v + 1]]."""
    flat = faces.reshape(-1)
    order = np.argsort(flat, kind="stable")
    ptr = np.concatenate([[0], np.cumsum(np.bincount(flat, minlength=n))])
    return ptr, order // 3


def _expand(ptr: np.ndarray, items: np.ndarray, ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Every entry items[ptr[i]:ptr[i + 1]] of each i in ids: (which of ids it came from, the entry)."""
    ids = np.asarray(ids, dtype=np.int64)
    cnt = ptr[ids + 1] - ptr[ids]
    own = np.repeat(np.arange(len(ids)), cnt)
    pos = np.repeat(ptr[ids] - (np.cumsum(cnt) - cnt), cnt) + np.arange(int(cnt.sum()))
    return own, items[pos]


def _point_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Distance from each point p to the triangle (a, b, c) of its row (a flat one: to its edges)."""
    with np.errstate(all="ignore"):
        ab, ac, ap = b - a, c - a, p - a
        nrm = np.cross(ab, ac)
        nn = (nrm * nrm).sum(axis=1)
        d00, d01, d11 = (ab * ab).sum(axis=1), (ab * ac).sum(axis=1), (ac * ac).sum(axis=1)
        d20, d21 = (ap * ab).sum(axis=1), (ap * ac).sum(axis=1)
        den = d00 * d11 - d01 * d01
        v = (d11 * d20 - d01 * d21) / den
        w = (d00 * d21 - d01 * d20) / den
        inside = (nn > 0) & (den > 0) & (v >= 0) & (w >= 0) & (v + w <= 1)
        plane = np.abs((ap * nrm).sum(axis=1)) / np.sqrt(np.where(nn > 0, nn, 1.0))

        def seg(q, s, e):
            se = e - s
            t = np.clip(((q - s) * se).sum(axis=1) / np.where((se * se).sum(axis=1) > 0, (se * se).sum(axis=1), 1.0),
                        0.0, 1.0)
            return np.linalg.norm(q - s - t[:, None] * se, axis=1)

        edge = np.minimum(np.minimum(seg(p, a, b), seg(p, b, c)), seg(p, c, a))
        return np.where(inside, plane, edge)


def _spacing(p: np.ndarray) -> float:
    """About twice the distance between neighbouring vertices of a surface of len(p) vertices in this box."""
    d = p.max(axis=0) - p.min(axis=0)
    area = 2.0 * float(d[0] * d[1] + d[1] * d[2] + d[0] * d[2])
    return 2.0 * math.sqrt(area / max(len(p), 1)) if area > 0 else float(d.max()) or 1e-9


def _grid_nearest(src: np.ndarray, dst: np.ndarray, cell: float,
                  batch: int = 2_000_000) -> Tuple[np.ndarray, np.ndarray]:
    """For each dst point the nearest src point among the 27 grid cells (size cell) around it: (index, squared
    distance; inf with none there). Exact for every point whose nearest src point lies within cell. Candidates are
    compared about `batch` at a time (memory stays bounded however crowded a cell is)."""
    fin = np.isfinite(dst).all(axis=1)
    dd = np.where(fin[:, None], dst, src[0])
    lo = np.minimum(src.min(axis=0), dd.min(axis=0)) - cell
    ext = float((np.maximum(src.max(axis=0), dd.max(axis=0)) - lo).max())
    cell = max(cell, ext / 2.0e5, 1e-12)               # (at most 200,000 cells a side: keys fit in 64 bits)
    qs = np.floor((src - lo) / cell).astype(np.int64)
    qd = np.floor((dd - lo) / cell).astype(np.int64)
    dims = np.maximum(qs.max(axis=0), qd.max(axis=0)) + 3

    def key(q):
        return ((q[:, 0] + 1) * dims[1] + (q[:, 1] + 1)) * dims[2] + (q[:, 2] + 1)

    ks = key(qs)
    order = np.argsort(ks, kind="stable")
    ks = ks[order]
    best_i = np.zeros(len(dst), np.int64)
    best_d = np.full(len(dst), np.inf)
    for off in ((a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)):
        kd = key(qd + np.asarray(off))
        a0 = np.searchsorted(ks, kd, "left")
        cnt = np.searchsorted(ks, kd, "right") - a0
        rows_all = np.flatnonzero(cnt)
        if not len(rows_all):
            continue
        csum = np.cumsum(cnt[rows_all])
        start = 0
        while start < len(rows_all):
            done = int(csum[start - 1]) if start else 0
            stop = max(start + 1, int(np.searchsorted(csum, done + batch, "right")))
            r = rows_all[start:stop]
            c = cnt[r]
            run = np.cumsum(c) - c                         # where each row's candidates start
            cand = order[np.repeat(a0[r] - run, c) + np.arange(int(c.sum()))]
            d2 = ((src[cand] - dd[np.repeat(r, c)]) ** 2).sum(axis=1)
            low = np.minimum.reduceat(d2, run)
            hit = np.flatnonzero(d2 <= np.repeat(low, c))
            first = hit[np.searchsorted(hit, run)]         # each row's first candidate at its least distance
            better = low < best_d[r]
            best_d[r[better]] = low[better]
            best_i[r[better]] = cand[first[better]]
            start = stop
    best_d[~fin] = np.inf
    return best_i, best_d


def nearest(src: np.ndarray, dst: np.ndarray, reach: float, need: float = 0.0) -> Optional[np.ndarray]:
    """Index of the nearest src point for each dst point, or None when fewer than `need` of the dst points have a src
    point within reach (the rest are searched exactly only when that holds)."""
    cell = min(_spacing(src), reach)
    idx, d2 = _grid_nearest(src, dst, cell)
    miss = d2 > cell * cell
    if miss.any() and cell < reach:
        i2, e2 = _grid_nearest(src, dst[miss], reach)
        better = e2 < d2[miss]
        m_idx = np.flatnonzero(miss)
        idx[m_idx[better]] = i2[better]
        d2[m_idx[better]] = e2[better]
    far = ~(d2 <= reach * reach)
    if len(dst) and (1.0 - far.mean()) < need:
        return None
    fin = np.isfinite(dst).all(axis=1)
    for i in np.flatnonzero(far & fin):                 # (few: at most 1 - need of them)
        idx[i] = int(np.argmin(((src - dst[i]) ** 2).sum(axis=1)))
    return idx


def info_line(scene: Scene, o: Obj) -> Optional[str]:
    """info <obj>'s skeleton line: '  skeleton: 65 bones, 20 animations: Idle, Walk, Run +17'."""
    r = scene.rig_of(o)
    if r is None:
        return None
    rg = rig_in(scene, o)
    nb, na = _int(r.get("bones")), _int(r.get("animations"))
    line = f"  skeleton: {counts_words(nb, na).replace(' and ', ', ')}"
    if rg is not None and rg.animations:
        names = [str(an.get("name") or f"#{i}") for i, an in enumerate(rg.animations)]
        line += ": " + ", ".join(names[:3]) + (f" +{len(names) - 3}" if len(names) > 3 else "")
    lost = _int(r.get("lost"))
    if lost:
        line += f" ({lost} of the file's animations also moved morph targets or other parts, not kept)"
    return line


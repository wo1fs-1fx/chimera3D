"""Rigged glTF files for tests, and oracles that pose and skin them (shared by test_io, test_transform, test_decimate,
test_edit, test_scene and test_studio; pytest puts this folder on sys.path, as it does for conftest.py).

rigged_glb() writes a small skinned character: a cylinder 1.8 m tall (glTF Y-up) of rings x seg vertices on a chain
of 3 bones (hips, spine, head), weighted by height, with up to two clips ('walk': hips translation + spine rotation,
'idle': head rotation); prop_glb() hangs a sword on its head, shape_keys_glb() gives it shape keys no clip moves, and
rewrite() changes any .glb's JSON. pose() gives a doc's node world matrices at a time of one of its animations (LINEAR
and STEP), skinned() a skinned mesh node's vertices for such a pose (glTF space): the reference both for what the
reader shows (the rest pose) and for what a written file plays.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from chimera3d.io import gltf as G

G2C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)      # glTF -> c3d axes


def quat_axis(axis, deg: float) -> List[float]:
    """glTF quaternion (x, y, z, w) of a turn of deg degrees about axis."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    h = math.radians(deg) / 2
    return [float(a[0] * math.sin(h)), float(a[1] * math.sin(h)), float(a[2] * math.sin(h)), float(math.cos(h))]


def trs(t=(0, 0, 0), r=(0, 0, 0, 1), s=(1, 1, 1)) -> np.ndarray:
    return G._trs_matrix({"translation": list(t), "rotation": list(r), "scale": list(s)})


class Doc:
    """A glTF document under construction (one buffer)."""

    def __init__(self):
        self.blob = bytearray()
        self.doc: Dict[str, Any] = {"asset": {"version": "2.0"}, "bufferViews": [], "accessors": [], "scene": 0}

    def acc(self, a, ct: int, typ: str, minmax: bool = False, normalized: bool = False) -> int:
        a = np.ascontiguousarray(a)
        self.blob.extend(b"\0" * (-len(self.blob) % 4))
        self.doc["bufferViews"].append({"buffer": 0, "byteOffset": len(self.blob), "byteLength": a.nbytes})
        self.blob.extend(a.tobytes())
        d: Dict[str, Any] = {"bufferView": len(self.doc["bufferViews"]) - 1, "componentType": ct, "type": typ,
                             "count": len(a)}
        if minmax:
            d["min"] = [float(x) for x in a.reshape(len(a), -1).min(0)]
            d["max"] = [float(x) for x in a.reshape(len(a), -1).max(0)]
        if normalized:
            d["normalized"] = True
        self.doc["accessors"].append(d)
        return len(self.doc["accessors"]) - 1

    def glb(self) -> bytes:
        self.blob.extend(b"\0" * (-len(self.blob) % 4))
        self.doc["buffers"] = [{"byteLength": len(self.blob)}]
        return G.glb_bytes(self.doc, bytes(self.blob))


def rigged_glb(path, bent: bool = False, hat: bool = False, top: str = "armature", joints_u16: bool = False,
               weights_u8: bool = False, morph: bool = False, clips: int = 2,
               bones: Sequence[str] = ("hips", "spine", "head"), rings: int = 19, seg: int = 12,
               step: bool = False, slab: bool = False, hat_skin: Optional[float] = None) -> Path:
    """A rigged character .glb (see the module docstring).

    bent: a Mixamo-like file: the 'Armature' turned -90 about x and scaled 0.01 (joints in centimetres), and the
    joints' own TRS not the bind pose (the spine turned 20 degrees): the rest pose the reader shows is bent.
    hat: a second mesh 'hat' on the same skin, on the head only; hat_skin (with hat): on a skin of its own instead,
    joints [head] (one skin per mesh with only the joints it uses, as FBX2glTF writes), whose inverse bind matrix is
    the body skin's head's moved hat_skin metres up (0: the same one). top: 'armature' (the joints under an 'Armature'
    node), 'hips' (the hips joint is the scene root and is animated) or 'flat' (every joint a scene root, as some
    exporters write). joints_u16 / weights_u8: JOINTS_0 as unsigned short, WEIGHTS_0 as normalized unsigned byte.
    morph: the body has a morph target, 'walk' also moves its weight, and a third clip 'smile' moves only it.
    clips: 0, 1 ('walk') or 2 ('walk', 'idle'). step: the clips' samplers are STEP. slab: the body stands on a
    1.2 m square slab 3 cm thick, part of its mesh and on the hips bone (a 3D generator's floor; not with bent)."""
    path = Path(path)
    d = Doc()
    cm = bent and top == "armature"                  # (joints in centimetres under the turned 0.01 'Armature')
    unit = 100.0 if cm else 1.0

    def up(v):
        return (0.0, 0.0, v * unit) if cm else (0.0, v, 0.0)

    bind_local = [(up(0.9), (0, 0, 0, 1)), (up(0.3), (0, 0, 0, 1)), (up(0.4), (0, 0, 0, 1))]
    arm: Dict[str, Any] = {"name": "Armature"}
    arm_m = np.eye(4)
    if bent:
        arm = {"name": "Armature", "rotation": quat_axis((1, 0, 0), -90), "scale": [0.01, 0.01, 0.01]}
        arm_m = trs(r=arm["rotation"], s=arm["scale"])
    if top != "armature":
        arm_m = np.eye(4)
    jw_bind, m = [], arm_m.copy()
    for i, (t, r) in enumerate(bind_local):
        m = (m @ trs(t, r)) if top != "flat" else trs(np.sum([b[0] for b in bind_local[:i + 1]], axis=0), r)
        jw_bind.append(m.copy())
    ib = np.stack([np.linalg.inv(x) for x in jw_bind]).astype(np.float32)
    P, J, W = [], [], []
    for i in range(rings):
        y = 1.8 * i / (rings - 1)
        for k in range(seg):
            a = 2 * math.pi * k / seg
            P.append([0.2 * math.cos(a), y, 0.2 * math.sin(a)])
            wh = max(0.0, min(1.0, (1.2 - y) / 0.2))
            wsp = max(0.0, 1.0 - abs(y - 1.3) / 0.25)
            whd = max(0.0, min(1.0, (y - 1.45) / 0.15))
            w = np.array([wh, wsp, whd, 0.0]) + 1e-9
            W.append(w / w.sum())
            J.append([0, 1, 2, 0])
    F = []
    for i in range(rings - 1):
        for k in range(seg):
            a, b = i * seg + k, i * seg + (k + 1) % seg
            F += [[a, b, a + seg], [b, b + seg, a + seg]]
    if slab:                                        # (a box: x, z -0.6..0.6, y -0.03..0; outward faces, glTF Y-up)
        n0 = len(P)
        P += [[x, y, z] for x in (-0.6, 0.6) for y in (-0.03, 0.0) for z in (-0.6, 0.6)]
        W += [np.array([1.0, 0.0, 0.0, 0.0])] * 8
        J += [[0, 1, 2, 0]] * 8
        F += [[n0 + a, n0 + b, n0 + c] for a, b, c in            # (vertex 4*ix + 2*iy + iz, as test_transform.box)
              ((0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
               (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3))]
    P = np.array(P, np.float32)
    F = np.array(F, np.uint16)
    W = np.array(W, np.float32)
    J = np.array(J, np.uint16 if joints_u16 else np.uint8)
    jct = 5123 if joints_u16 else 5121
    if weights_u8:
        wq = np.round(W * 255).astype(np.int64)
        wq[:, 0] += 255 - wq.sum(1)
        wacc = d.acc(wq.astype(np.uint8), 5121, "VEC4", normalized=True)
    else:
        wacc = d.acc(W, 5126, "VEC4")
    attrs = {"POSITION": d.acc(P, 5126, "VEC3", minmax=True), "JOINTS_0": d.acc(J, jct, "VEC4"), "WEIGHTS_0": wacc}
    prim: Dict[str, Any] = {"attributes": attrs, "indices": d.acc(F.reshape(-1), 5123, "SCALAR"), "material": 0}
    if morph:
        prim["targets"] = [{"POSITION": d.acc(np.tile(np.array([[0.0, 0.0, 0.05]], np.float32), (len(P), 1)),
                                              5126, "VEC3", minmax=True)}]
    d.doc["materials"] = [{"name": "skin", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.5, 0.4, 1],
                                                                     "metallicFactor": 0.0}}]
    d.doc["meshes"] = [{"name": "body", "primitives": [prim]}]
    names = list(bones)
    nodes: List[Dict[str, Any]] = []
    if top == "armature":
        nodes.append(dict(arm, children=[1]))
        jn = [1, 2, 3]
        nodes += [{"name": names[0], "translation": list(bind_local[0][0]), "children": [2]},
                  {"name": names[1], "translation": list(bind_local[1][0]), "children": [3]},
                  {"name": names[2], "translation": list(bind_local[2][0])}]
    elif top == "hips":
        jn = [0, 1, 2]
        nodes += [{"name": names[0], "translation": list(bind_local[0][0]), "children": [1]},
                  {"name": names[1], "translation": list(bind_local[1][0]), "children": [2]},
                  {"name": names[2], "translation": list(bind_local[2][0])}]
    else:
        jn = [0, 1, 2]
        cum = np.cumsum([b[0] for b in bind_local], axis=0)
        nodes += [{"name": names[i], "translation": [float(x) for x in cum[i]]} for i in range(3)]
    if bent:
        nodes[jn[1]]["rotation"] = quat_axis((1, 0, 0), 20)        # rest pose != bind pose
    body = len(nodes)
    nodes.append({"name": "body", "mesh": 0, "skin": 0})
    roots = [0, body] if top != "flat" else [0, 1, 2, body]
    d.doc["skins"] = [{"name": "rig", "joints": jn,
                       "inverseBindMatrices": d.acc(np.ascontiguousarray(ib.transpose(0, 2, 1)).reshape(-1, 16),
                                                    5126, "MAT4")}]
    if top == "armature":
        d.doc["skins"][0]["skeleton"] = jn[0]
    if hat:                                         # (a small pyramid on the head: 5 vertices, 6 triangles)
        hp = np.array([[-0.1, 1.8, -0.1], [0.1, 1.8, -0.1], [0.1, 1.8, 0.1], [-0.1, 1.8, 0.1], [0.0, 2.0, 0.0]],
                      np.float32)
        hf = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [0, 2, 1], [0, 3, 2]], np.uint16)
        ha = {"POSITION": d.acc(hp, 5126, "VEC3", minmax=True),
              "JOINTS_0": d.acc(np.tile(np.array([[2, 0, 0, 0]], np.uint8), (5, 1)), 5121, "VEC4"),
              "WEIGHTS_0": d.acc(np.tile(np.array([[1, 0, 0, 0]], np.float32), (5, 1)), 5126, "VEC4")}
        d.doc["meshes"].append({"name": "hat", "primitives": [{"attributes": ha, "material": 0,
                                                                "indices": d.acc(hf.reshape(-1), 5123, "SCALAR")}]})
        nodes.append({"name": "hat", "mesh": 1, "skin": 0})
        roots.append(len(nodes) - 1)
        if hat_skin is not None:
            hib = ib[2:3].astype(np.float64) @ trs((0, -hat_skin * unit, 0) if not cm else (0, 0, -hat_skin * unit))
            d.doc["skins"].append({"name": "hatskin", "joints": [jn[2]], "inverseBindMatrices": d.acc(
                np.ascontiguousarray(hib.astype(np.float32).transpose(0, 2, 1)).reshape(-1, 16), 5126, "MAT4")})
            ha["JOINTS_0"] = d.acc(np.zeros((5, 4), np.uint8), 5121, "VEC4")
            nodes[-1]["skin"] = 1
    d.doc["nodes"] = nodes
    d.doc["scenes"] = [{"nodes": roots}]
    interp = "STEP" if step else "LINEAR"
    anims = []
    if clips:
        t = d.acc(np.array([0.0, 0.5, 1.0], np.float32), 5126, "SCALAR", minmax=True)
        h0 = np.asarray(nodes[jn[0]]["translation"], np.float32)
        ht = np.array([h0, h0 + np.array([0.1 * unit, 0, 0], np.float32), h0], np.float32)
        sr = np.array([quat_axis((1, 0, 0), a) for a in (0, 30, 0)], np.float32)
        if bent:
            sr = np.array([quat_axis((1, 0, 0), a) for a in (20, 50, 20)], np.float32)
        walk = {"name": "walk", "samplers": [{"input": t, "output": d.acc(ht, 5126, "VEC3"), "interpolation": interp},
                                             {"input": t, "output": d.acc(sr, 5126, "VEC4"), "interpolation": interp}],
                "channels": [{"sampler": 0, "target": {"node": jn[0], "path": "translation"}},
                             {"sampler": 1, "target": {"node": jn[1], "path": "rotation"}}]}
        if morph:
            walk["samplers"].append({"input": t, "output": d.acc(np.array([0, 1, 0], np.float32), 5126, "SCALAR")})
            walk["channels"].append({"sampler": 2, "target": {"node": body, "path": "weights"}})
        anims.append(walk)
    if clips >= 2:
        hr = np.array([quat_axis((0, 1, 0), a) for a in (0, 45, 0)], np.float32)
        anims.append({"name": "idle", "samplers": [{"input": t, "output": d.acc(hr, 5126, "VEC4"),
                                                    "interpolation": interp}],
                      "channels": [{"sampler": 0, "target": {"node": jn[2], "path": "rotation"}}]})
    if morph:
        t2 = d.acc(np.array([0.0, 1.0], np.float32), 5126, "SCALAR", minmax=True)
        anims.append({"name": "smile", "samplers": [{"input": t2, "output": d.acc(np.array([0, 1], np.float32),
                                                                                   5126, "SCALAR")}],
                      "channels": [{"sampler": 0, "target": {"node": body, "path": "weights"}}]})
    if anims:
        d.doc["animations"] = anims
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(d.glb())
    return path


def rewrite(src, dst, fn) -> Path:
    """A copy of a .glb whose JSON fn(doc, add) changes (add(array) -> a new bufferView holding that data)."""
    src, dst = Path(src), Path(dst)
    doc, binc = G.load_doc(src.read_bytes(), str(src))
    blob = bytearray(binc or b"")

    def add(a) -> int:
        a = np.ascontiguousarray(a)
        blob.extend(b"\0" * (-len(blob) % 4))
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes})
        blob.extend(a.tobytes())
        return len(doc["bufferViews"]) - 1

    fn(doc, add)
    blob.extend(b"\0" * (-len(blob) % 4))
    doc["buffers"] = [{"byteLength": len(blob)}]
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(G.glb_bytes(doc, bytes(blob)))
    return dst


def prop_glb(path, **kw) -> Path:
    """rigged_glb(**kw) with a 'sword' (a mesh 'blade') hung on the head bone: what the reader keeps only as a still
    object of its own, at rest."""
    path = Path(path)
    src = rigged_glb(path.with_name(path.stem + "_src.glb"), **kw)

    def sword(doc, add):
        prim = doc["meshes"][0]["primitives"][0]
        part = {"attributes": {"POSITION": prim["attributes"]["POSITION"]}, "indices": prim["indices"]}
        doc["meshes"].append({"name": "blade", "primitives": [part]})
        doc["nodes"].append({"name": "sword", "mesh": len(doc["meshes"]) - 1, "translation": [0.3, 0, 0],
                             "scale": [0.2, 0.2, 0.2]})
        head = next(i for i, n in enumerate(doc["nodes"]) if n.get("name") == "head")
        doc["nodes"][head]["children"] = doc["nodes"][head].get("children", []) + [len(doc["nodes"]) - 1]

    out = rewrite(src, path, sword)
    src.unlink()
    return out


def shape_keys_glb(path, **kw) -> Path:
    """rigged_glb(morph=True, **kw) whose clips move only bones: shape keys (morph targets) no animation moves, which
    the reader does not keep (only the base shape)."""
    path = Path(path)
    src = rigged_glb(path.with_name(path.stem + "_src.glb"), morph=True, **kw)

    def bones_only(doc, add):
        doc["animations"] = [{**a, "channels": [c for c in a["channels"] if c["target"]["path"] != "weights"]}
                             for a in doc["animations"] if a["name"] != "smile"]

    out = rewrite(src, path, bones_only)
    src.unlink()
    return out


def segmented_glb(path, uvs: bool = False, ring: Union[int, Sequence[int]] = 15) -> Path:
    """rigged_glb's character made of rigid pieces (a robot) that meet at split seams: its ring at y = 1.8 * ring / 18
    (15: 1.5 m) is two rings on one spot, the piece below's and the piece above's. One seam: the head piece (every
    vertex above it and its own copy of the ring) 100% on 'head', the body (the rest) 100% on 'spine'; two (ring a
    pair): the pieces from the bottom up 100% on 'hips', 'spine' and 'head'. uvs: each piece is its own UV island.
    -> the file; a seam's lower ring is vertices 12 * ring .. 12 * ring + 11, its upper one 12 at the end (the
    seams' in their order). The reader skins each ring by its own bone, so most seams come in a float step apart."""
    path = Path(path)
    src = rigged_glb(path.with_name(path.stem + "_src.glb"))
    seg, rings = 12, 19
    seams = sorted({int(r) for r in ([ring] if isinstance(ring, (int, np.integer)) else ring)})
    assert 1 <= len(seams) <= 2 and all(0 < r < rings - 1 for r in seams), seams
    a = 2 * np.pi * np.arange(seg) / seg
    P = np.concatenate([np.stack([0.2 * np.cos(a), np.full(seg, 1.8 * i / (rings - 1)), 0.2 * np.sin(a)], 1)
                        for i in range(rings)]).astype(np.float32)
    F = np.array([f for i in range(rings - 1) for k in range(seg) for f in
                  ([i * seg + k, i * seg + (k + 1) % seg, (i + 1) * seg + k],
                   [i * seg + (k + 1) % seg, (i + 1) * seg + (k + 1) % seg, (i + 1) * seg + k])], np.int64)
    n = len(P)
    on = np.searchsorted(np.asarray(seams) * seg, F.min(axis=1), side="right")    # (each face's piece)
    piece = np.searchsorted(np.asarray(seams), np.arange(n) // seg)    # (each vertex's: a seam's ring, the one below)
    for s, r in enumerate(seams):
        ids = np.arange(r * seg, (r + 1) * seg)
        twin = np.arange(len(P))
        twin[ids] = len(P) + np.arange(seg)
        P = np.concatenate([P, P[ids]])
        piece = np.concatenate([piece, np.full(seg, s + 1)])
        up = on == s + 1                               # (the piece above's faces: on the ring and above it)
        F[up] = twin[F[up]]
    J = np.zeros((len(P), 4), np.uint8)
    J[:, 0] = piece + 2 - len(seams)
    Wt = np.tile(np.array([[1, 0, 0, 0]], np.float32), (len(P), 1))
    width = 1.0 / (len(seams) + 1)
    UV = np.stack([(a[np.arange(len(P)) % seg] / (2 * np.pi)) * (0.9 * width) + piece * width, P[:, 1] / 1.8],
                  1).astype(np.float32)

    def put(doc, add):
        def acc(arr, ct, typ, mm=False):
            d = {"bufferView": add(arr), "componentType": ct, "type": typ, "count": len(arr)}
            if mm:
                d["min"], d["max"] = [float(x) for x in arr.min(0)], [float(x) for x in arr.max(0)]
            doc["accessors"].append(d)
            return len(doc["accessors"]) - 1

        prim = doc["meshes"][0]["primitives"][0]
        prim["attributes"] = {"POSITION": acc(P, 5126, "VEC3", True), "JOINTS_0": acc(J, 5121, "VEC4"),
                              "WEIGHTS_0": acc(Wt, 5126, "VEC4")}
        if uvs:
            prim["attributes"]["TEXCOORD_0"] = acc(UV, 5126, "VEC2")
        prim["indices"] = acc(F.astype(np.uint16).reshape(-1), 5123, "SCALAR")

    out = rewrite(src, path, put)
    src.unlink()
    return out


def big_glb(path, nbones: int = 65, clips: int = 20, keys: int = 40, rings: int = 401, seg: int = 50) -> Path:
    """A bigger rigged character for the speed guard: rings x seg x 2 triangles (40,000), a chain of nbones bones
    with uvs, and clips clips that each key every bone's translation, rotation and scale (keys keys)."""
    path = Path(path)
    d = Doc()
    stp = 1.7 / (nbones - 1)
    nodes: List[Dict[str, Any]] = [{"name": "Armature", "children": [1]}]
    for b in range(nbones):
        nd: Dict[str, Any] = {"name": f"bone{b:02d}", "translation": [0, 0.1 if b == 0 else stp, 0]}
        if b + 1 < nbones:
            nd["children"] = [b + 2]
        nodes.append(nd)
    joints = list(range(1, nbones + 1))
    jy = 0.1 + stp * np.arange(nbones)
    ib = np.tile(np.eye(4), (nbones, 1, 1))
    ib[:, 1, 3] = -jy
    ibm = d.acc(np.ascontiguousarray(ib.transpose(0, 2, 1)).reshape(-1, 16).astype(np.float32), 5126, "MAT4")
    ys = np.linspace(0, 1.83, rings)
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    P = np.stack([0.2 * np.tile(np.cos(a), rings), np.repeat(ys, seg), 0.2 * np.tile(np.sin(a), rings)],
                 1).astype(np.float32)
    f = (P[:, 1] - 0.1) / stp
    j0 = np.clip(np.floor(f), 0, nbones - 1).astype(np.int64)
    j1 = np.clip(j0 + 1, 0, nbones - 1)
    t = np.clip(f - j0, 0, 1)
    J = np.stack([j0, j1, np.zeros_like(j0), np.zeros_like(j0)], 1).astype(np.uint8)
    W = np.stack([1 - t, t, np.zeros_like(t), np.zeros_like(t)], 1).astype(np.float32)
    i = np.arange(rings - 1)[:, None] * seg
    k = np.arange(seg)[None, :]
    a0 = (i + k).reshape(-1)
    b0 = (i + (k + 1) % seg).reshape(-1)
    F = np.concatenate([np.stack([a0, b0, a0 + seg], 1), np.stack([b0, b0 + seg, a0 + seg], 1)]).astype(np.uint16)
    uv = np.stack([np.tile(np.arange(seg) / seg, rings), np.repeat(ys / 1.83, seg)], 1).astype(np.float32)
    prim = {"attributes": {"POSITION": d.acc(P, 5126, "VEC3", True), "TEXCOORD_0": d.acc(uv, 5126, "VEC2"),
                           "JOINTS_0": d.acc(J, 5121, "VEC4"), "WEIGHTS_0": d.acc(W, 5126, "VEC4")},
            "indices": d.acc(F.reshape(-1), 5123, "SCALAR"), "material": 0}
    d.doc["materials"] = [{"name": "skin", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.5, 0.4, 1],
                                                                     "metallicFactor": 0.0}}]
    d.doc["meshes"] = [{"name": "body", "primitives": [prim]}]
    nodes.append({"name": "body", "mesh": 0, "skin": 0})
    d.doc["nodes"] = nodes
    d.doc["scenes"] = [{"nodes": [0, len(nodes) - 1]}]
    d.doc["skins"] = [{"joints": joints, "inverseBindMatrices": ibm, "skeleton": 1}]
    rng = np.random.default_rng(1)
    anims = []
    for c in range(clips):
        tin = d.acc(np.linspace(0, 1.6, keys).astype(np.float32), 5126, "SCALAR", True)
        smp, ch = [], []
        for b in range(nbones):
            q = np.array([quat_axis((1, 0, 0), float(x))
                          for x in 10 * np.sin(np.linspace(0, 6.28, keys) + rng.random())], np.float32)
            smp.append({"input": tin, "output": d.acc(q, 5126, "VEC4")})
            ch.append({"sampler": len(smp) - 1, "target": {"node": joints[b], "path": "rotation"}})
            tr = np.tile(np.array(nodes[joints[b]]["translation"], np.float32), (keys, 1))
            smp.append({"input": tin, "output": d.acc(tr, 5126, "VEC3")})
            ch.append({"sampler": len(smp) - 1, "target": {"node": joints[b], "path": "translation"}})
            smp.append({"input": tin, "output": d.acc(np.ones((keys, 3), np.float32), 5126, "VEC3")})
            ch.append({"sampler": len(smp) - 1, "target": {"node": joints[b], "path": "scale"}})
        anims.append({"name": f"clip{c:02d}", "samplers": smp, "channels": ch})
    d.doc["animations"] = anims
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(d.glb())
    return path


def read(path):
    """(doc, a reader that decodes its accessors) of a .glb or .gltf on disk."""
    data = Path(path).read_bytes()
    doc, binc = G.load_doc(data, str(path))
    return doc, G._Reader(doc, binc, str(Path(path).parent), str(path), len(data))


def mesh_nodes(doc) -> List[int]:
    """The skinned mesh nodes of a doc, in node order."""
    return [i for i, n in enumerate(doc.get("nodes", [])) if "mesh" in n and "skin" in n]


def pose(doc, rd, anim: Optional[int] = None, t: float = 0.0) -> Dict[int, np.ndarray]:
    """Every node's world matrix (glTF space) at time t of animation anim (None: the rest pose). LINEAR (rotations
    lerped then normalized, which is what slerp gives at these angles to the tolerances tests use) and STEP."""
    nodes = doc["nodes"]
    tr = {i: [list(n.get("translation", [0, 0, 0])), list(n.get("rotation", [0, 0, 0, 1])),
              list(n.get("scale", [1, 1, 1]))] for i, n in enumerate(nodes)}
    mats = {i: (np.asarray(n["matrix"], float).reshape(4, 4).T if "matrix" in n else None) for i, n in enumerate(nodes)}
    if anim is not None:
        an = doc["animations"][anim]
        for ch in an["channels"]:
            path = ch["target"].get("path")
            if path not in ("translation", "rotation", "scale"):
                continue
            smp = an["samplers"][ch["sampler"]]
            ti = np.asarray(rd.accessor(smp["input"]), float).reshape(-1)
            vo = np.asarray(rd.accessor(smp["output"]), float).reshape(len(ti), -1)
            if smp.get("interpolation") == "STEP":
                val = list(vo[max(0, int(np.searchsorted(ti, t, side="right")) - 1)])
            else:
                val = [float(np.interp(t, ti, vo[:, c])) for c in range(vo.shape[1])]
            k = ("translation", "rotation", "scale").index(path)
            if k == 1:
                q = np.asarray(val)
                val = list(q / np.linalg.norm(q))
            tr[ch["target"]["node"]][k] = val
    kids = {c for n in nodes for c in n.get("children", [])}
    world: Dict[int, np.ndarray] = {}

    def walk(i, pw):
        loc = mats[i] if mats[i] is not None else trs(*tr[i])
        world[i] = pw @ loc
        for c in nodes[i].get("children", []):
            walk(c, world[i])

    for i in range(len(nodes)):
        if i not in kids:
            walk(i, np.eye(4))
    return world


def skinned(doc, rd, mesh_node: int, world: Dict[int, np.ndarray]) -> np.ndarray:
    """A skinned mesh node's vertices (its first primitive's, glTF space) for a pose (pose())."""
    nd = doc["nodes"][mesh_node]
    skin = doc["skins"][nd["skin"]]
    if "inverseBindMatrices" in skin:
        ibm = np.asarray(rd.accessor(skin["inverseBindMatrices"]), float).reshape(-1, 4, 4).transpose(0, 2, 1)
    else:
        ibm = np.tile(np.eye(4), (len(skin["joints"]), 1, 1))
    m = np.stack([world[j] for j in skin["joints"]]) @ ibm
    prim = doc["meshes"][nd["mesh"]]["primitives"][0]
    p = np.asarray(rd.accessor(prim["attributes"]["POSITION"]), float)
    j = rd.accessor(prim["attributes"]["JOINTS_0"], normalize=False).astype(np.int64)
    w = np.asarray(rd.accessor(prim["attributes"]["WEIGHTS_0"]), float)
    w = w / w.sum(1, keepdims=True)
    b = np.einsum("nk,nkij->nij", w, m[j])
    return np.einsum("nij,nj->ni", b[:, :3, :3], p) + b[:, :3, 3]


def to_c3d(p: np.ndarray) -> np.ndarray:
    """glTF-space points in c3d axes."""
    return np.asarray(p, float) @ G2C.T

"""glTF 2.0 (.glb / .gltf) read and write, pure numpy.

Axes: glTF is Y-up: (X, Y, Z) -> c3d (X, -Z, Y) and back.  Cameras and lights look down their
local -Z in both conventions; with this axis change their world rotation is simply
``R_c3d = GLTF_TO_C3D @ R_gltf`` (Blender's importer does the same with its 90 degree "camera
correction").

Read: every component type incl. normalized ints (KHR_mesh_quantization), byteStride, sparse
accessors, TRIANGLES/STRIP/FAN/POINTS (lines skipped with a note), several primitives -> one object
with face_materials (primitives that share vertex data share vertices; one of our primitives
written without COLOR_0 joins the coloured ones, another file's keeps its own white vertices),
materials (+ KHR_materials_emissive_strength, unlit, specular-glossiness),
embedded/external/data-URI textures, node hierarchy (matrix or TRS) baked into the geometry,
linear-blend skinning in the rest pose (each vertex keeps its 4 bone influences, and the skeleton, skins and
joint clips are kept as the file has them: rig_blobs, chimera3d/rig.py), perspective cameras (lens mm on a
36 mm sensor), camera animation, KHR_lights_punctual (Blender's own unit conversions: W = cd * 4pi / 683,
sun W/m2 = lux / 683), KHR_gaussian_splatting POINTS -> splats.  Draco / meshopt input needs Blender to decode.
A node's own name is kept in obj.meta['name_in_file'] (first object built from it; io.load_file drops it where
the scene's name is the same; the C3D_ prefix of our older files and the Mixxer profile is dropped, never in a
file marked as below), and textures keep their file's bytes (PNG, JPEG, WebP).

Write: one node per object (geometry baked to world, identity TRS; a mesh whose skeleton is kept goes in its
bind pose at the scene root, skinned to its skeleton's nodes under a root that carries its transform, with
JOINTS_0/WEIGHTS_0, the skins' inverse bind matrices and its clips after the cameras' move: rig_groups), node
and mesh named after the object, or after the name it had in its file (cv.export_names; asset.extras.c3d.names
'as-is' tells our reader the names are as they are; the Mixxer profile's one node is C3D_<slug>, unmarked),
POSITION
with min/max, optional NORMAL, COLOR_0 (normalized VEC4: UNSIGNED_SHORT on surfaces whose colours 8 bits
of linear light would band, as in photos, and always for the mixxer profile, else UNSIGNED_BYTE) on every
primitive whose material shows vertex colours (viewers multiply COLOR_0 into the base colour, so a
material with use_vertex_colors=False, e.g. a photo texture, gets a primitive without it), TEXCOORD_0,
uint16/uint32 indices, PBR materials (Material.meta keeps alphaMode MASK/alphaCutoff, BLEND and the
material's own extras), embedded textures with their own bytes (PNG and JPEG as they are, WebP through
EXT_texture_webp, then required; any other type as PNG: _Writer.texture), POINTS for point clouds (per-point
radii in a _RADIUS attribute) and splat centres, cameras + animation (LINEAR, keys at frame / fps; cuts get a
hold key just before them; every camera's move in ONE glTF animation, as Blender's importer plays only the first, with
each camera's preset and params in extras.c3d.cameras), KHR_lights_punctual.
Every bufferView starts on 4 bytes; the JSON chunk is padded with spaces, BIN with zeros.

Files a .gltf names (buffers, images) are read only from inside its folder tree (local_ref), and a
buffer never past its byteLength; an accessor with no data behind it may cost at most 8x the file.
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .. import __version__
from ..scene import (C3DError, Camera, CameraAnim, Light, Material, Mesh, Obj, Points, Scene, Splats,
                     linear_to_srgb, matrix3_to_euler, normal_matrix, srgb_to_linear)
from ..scene import _jsonable as _scene_jsonable
from . import convert as cv

FLOAT, UBYTE, USHORT, UINT = 5126, 5121, 5123, 5125
COMPONENT = {5120: "i1", 5121: "u1", 5122: "i2", 5123: "u2", 5125: "u4", 5126: "f4"}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
NORM_DIV = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
WATTS_TO_LUMENS = 683.0
DEFAULT_ASPECT = 16.0 / 9.0
C4_TO_C3D = np.eye(4)
C4_TO_C3D[:3, :3] = cv.GLTF_TO_C3D
COMPRESSION_EXTS = ("KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_meshopt_compression")
GS = "KHR_gaussian_splatting"
RADIUS = "_RADIUS"                     # per-point radii of a point cloud (an application attribute)
MAX_ZERO_ACCESSOR_BYTES = 1 << 30      # an accessor with no bufferView is zeros: never allocate more than this,
MIN_ZERO_ACCESSOR_BYTES = 1 << 20      # nor more than 8x the file's data (at least 1 MiB): a sparse base matches
ZERO_ACCESSOR_PER_BYTE = 8             # data elsewhere in the file, so a 448-byte file cannot need 4M vertices
MAX_ANIM_FRAMES = 200_000              # ~2.3 hours at 24 fps; longer camera animations are cut
MAX_FILE_NAME = 256                    # a node name longer than this is not kept to be written back
NAMES_AS_IS = "as-is"                  # asset.extras.c3d.names of the files we write now: no C3D_ prefix to drop


def scene_aspect(scene: Scene) -> float:
    """Render aspect (width / height): scene.resolution() (meta['resolution'] = [w, h], default
    1920x1080, Mixxer's). Older keys ('render' {resolution}, width/height) count when it is unset."""
    m = scene.meta if isinstance(scene.meta, dict) else {}
    if "resolution" not in m:
        rd = m.get("render") if isinstance(m.get("render"), dict) else {}
        for key in ("resolution", "render_resolution"):
            r = m.get(key) or rd.get(key)
            if isinstance(r, (list, tuple)) and len(r) >= 2 and _fin(r[1]) > 0:
                a = _fin(r[0]) / _fin(r[1])
                if 0.05 < a < 20:
                    return a
        w, h = m.get("width") or rd.get("width"), m.get("height") or rd.get("height")
        if w and h:
            a = _fin(w) / max(_fin(h), 1e-9)
            if 0.05 < a < 20:
                return a
    w, h = scene.resolution() if hasattr(scene, "resolution") else (1920, 1080)
    a = float(w) / float(h)
    return a if 0.05 < a < 20 else DEFAULT_ASPECT


def lens_from_yfov(yfov: float, aspect: Optional[float], sensor: float = 36.0) -> float:
    a = float(aspect) if aspect and aspect > 0 else DEFAULT_ASPECT
    t = math.tan(max(min(float(yfov), 3.1), 1e-4) / 2.0)
    return (sensor / 2.0) / (max(a, 1.0) * t)


def yfov_from_lens(lens: float, aspect: float, sensor: float = 36.0) -> float:
    return 2.0 * math.atan((sensor / 2.0) / (max(float(lens), 1e-3) * max(aspect, 1.0)))


# ==========================================================================
# reading
# ==========================================================================

def parse_glb(data: bytes, path: str) -> Tuple[dict, Optional[bytes]]:
    base = os.path.basename(path)
    if len(data) < 20:
        raise C3DError(f"{base} is not a valid GLB (file too short). Re-export it")
    magic, ver, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise C3DError(f"{base} is not a valid GLB (bad header). Re-export it, or try the .gltf")
    if ver != 2:
        raise C3DError(f"{base} is glTF version {ver}; only glTF 2.0 is supported. Re-export it from Blender")
    length = min(length, len(data))
    off, doc, binc = 12, None, None
    while off + 8 <= length:
        clen, ctype = struct.unpack_from("<II", data, off)
        off += 8
        chunk = data[off:off + clen]
        if len(chunk) < clen:
            raise C3DError(f"{base} is truncated (a GLB chunk is cut off). Re-export it")
        if ctype == 0x4E4F534A and doc is None:
            try:
                doc = json.loads(chunk.decode("utf-8").rstrip(" \x00\t\r\n"))
            except (UnicodeDecodeError, ValueError):
                raise C3DError(f"{base}: the GLB's JSON is damaged. Re-export it")
        elif ctype == 0x004E4942 and binc is None:
            binc = chunk
        off += clen
    if doc is None:
        raise C3DError(f"{base} is not a valid GLB (no JSON chunk). Re-export it")
    return doc, binc


def load_doc(data: bytes, path: str) -> Tuple[dict, Optional[bytes]]:
    if data[:4] == b"glTF":
        return parse_glb(data, path)
    try:
        doc = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError):
        raise C3DError(f"{os.path.basename(path)} is neither a GLB nor glTF JSON. Re-export it as .glb")
    if not isinstance(doc, dict) or "asset" not in doc:
        raise C3DError(f"{os.path.basename(path)} is JSON but not glTF (no 'asset'). Re-export it as .glb")
    return doc, None


def _index(v: Any) -> Optional[int]:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _imported_nodes(doc: dict) -> List[int]:
    """The nodes the reader builds (world_matrices): those reachable from the scene it reads, in its order."""
    nodes = doc.get("nodes") if isinstance(doc.get("nodes"), list) else []
    scenes = doc.get("scenes") if isinstance(doc.get("scenes"), list) else []
    si = _index(doc.get("scene", 0))
    if scenes and si is not None and 0 <= si < len(scenes) and isinstance(scenes[si], dict):
        roots = scenes[si].get("nodes") or []
    else:
        kids = {c for n in nodes if isinstance(n, dict) and isinstance(n.get("children"), list)
                for c in n["children"] if _index(c) is not None}
        roots = [i for i in range(len(nodes)) if i not in kids]
    order: List[int] = []
    done = set()
    stack = [r for r in reversed(roots) if _index(r) is not None] if isinstance(roots, list) else []
    while stack:
        ni = stack.pop()
        if ni in done or not (0 <= ni < len(nodes)) or not isinstance(nodes[ni], dict):
            continue
        done.add(ni)
        order.append(ni)
        kids = nodes[ni].get("children")
        if isinstance(kids, list):
            stack.extend(c for c in reversed(kids) if _index(c) is not None)
    return order


def lost_animations(doc: Any, keep: Optional[set] = None) -> int:
    """How many of a glTF's animations Chimera3D does not keep whole. It keeps camera moves as camera_anims reads
    them (for each imported camera, the first track of its translation, rotation and yfov) and, with keep (the nodes
    of the skeletons it keeps: _skeleton_nodes), the translation, rotation and scale channels on those nodes; so an
    animation counts when one of its channels is anything else (morph weights, an object, a later take of a camera,
    and without keep a skeleton's joints)."""
    return len(_animation_kinds(doc, keep)[1])


def _animation_kinds(doc: Any, keep: Optional[set]) -> Tuple[set, set]:
    """(animations with a channel on a kept skeleton (keep), animations with a channel nothing keeps)."""
    anims = doc.get("animations") if isinstance(doc, dict) else None
    if not isinstance(anims, list):
        return set(), set()
    nodes = doc.get("nodes") if isinstance(doc.get("nodes"), list) else []
    n_cams = len(doc["cameras"]) if isinstance(doc.get("cameras"), list) else 0
    cams = [ni for ni in _imported_nodes(doc)
            if _index(nodes[ni].get("camera")) is not None and 0 <= nodes[ni]["camera"] < n_cams]
    cam_index = {nodes[ni]["camera"]: ni for ni in cams}
    kept = set()                                    # (animation, channel) pairs the reader keeps
    for ni in cams:
        got = set()
        for ai, an in enumerate(anims):
            chans = an.get("channels") if isinstance(an, dict) else None
            for ci, ch in enumerate(chans if isinstance(chans, list) else []):
                tg = ch.get("target") if isinstance(ch, dict) else None
                if not isinstance(tg, dict):
                    continue
                ext = tg.get("extensions")
                ptr = ext.get("KHR_animation_pointer") if isinstance(ext, dict) else None
                p = str(ptr.get("pointer", "")) if isinstance(ptr, dict) else ""
                parts = p.split("/")
                is_fov = (tg.get("path") == "pointer" and p.endswith("/perspective/yfov") and len(parts) >= 3
                          and parts[2].isdigit() and cam_index.get(int(parts[2])) == ni)
                if _index(tg.get("node")) != ni and not is_fov:
                    continue
                key = "yfov" if is_fov else tg.get("path")
                if key not in ("translation", "rotation", "scale", "yfov") or key in got:
                    continue
                got.add(key)
                if key != "scale":                  # (read, but a camera move has no scale)
                    kept.add((ai, ci))
    rig, lost = set(), set()
    for ai, an in enumerate(anims):
        if not (isinstance(an, dict) and isinstance(an.get("channels"), list)):
            continue
        for ci, ch in enumerate(an["channels"]):
            tg = ch.get("target") if isinstance(ch, dict) else None
            if keep and isinstance(tg, dict) and _index(tg.get("node")) in keep and \
                    tg.get("path") in ("translation", "rotation", "scale"):
                rig.add(ai)
            elif (ai, ci) not in kept:
                lost.add(ai)
    return rig, lost


def _skeleton_nodes(doc: Any, skin_ids) -> set:
    """The nodes the reader keeps for these skins (rig_blobs, from the JSON alone): their joints, the joints'
    ancestors up to the scene root and their descendants, among the nodes it builds."""
    nodes = doc.get("nodes") if isinstance(doc, dict) and isinstance(doc.get("nodes"), list) else []
    skins = doc.get("skins") if isinstance(doc, dict) and isinstance(doc.get("skins"), list) else []
    built = _imported_nodes(doc)
    inside = set(built)
    parent: Dict[int, int] = {}
    kids: Dict[int, List[int]] = {}
    for ni in built:
        ch = nodes[ni].get("children")
        for c in ch if isinstance(ch, list) else []:
            if _index(c) is not None and c in inside and c not in parent and c != ni:
                parent[c] = ni
                kids.setdefault(ni, []).append(c)
    keep: set = set()
    joints = [j for s in skin_ids if _index(s) is not None and 0 <= s < len(skins) and isinstance(skins[s], dict)
              and isinstance(skins[s].get("joints"), list) for j in skins[s]["joints"]
              if _index(j) is not None and j in inside]
    for j in joints:
        n: Optional[int] = j
        while n is not None and n not in keep:
            keep.add(n)
            n = parent.get(n)
    stack = list(joints)
    while stack:
        for c in kids.get(stack.pop(), []):
            if c not in keep:
                keep.add(c)
                stack.append(c)
    jset = set(joints)
    for ni in reversed(built):                      # (a leaf that only held a mesh, camera or light is not kept)
        nd = nodes[ni]
        ext = nd.get("extensions") if isinstance(nd.get("extensions"), dict) else {}
        if ni in keep and ni not in jset and ("mesh" in nd or "camera" in nd or "KHR_lights_punctual" in ext) \
                and not any(c in keep for c in kids.get(ni, [])):
            keep.discard(ni)
    return keep


def rig_summary(doc: Any, names: bool = False) -> Optional[Dict[str, Any]]:
    """A glTF's skeleton as the reader reports it, or None when the file has no skins: {'bones': the biggest skin
    an imported mesh uses (the import note's number), else the biggest skin in the file; 'animations': its
    animations that move the skeleton or anything else Chimera3D does not keep (all but the camera moves it keeps);
    'lost' (only when > 0): those that move something it does not keep (lost_animations, with the skeletons of the
    skins an imported mesh uses kept); 'morphs' (only when > 0): its imported meshes with morph targets (shape keys),
    which the reader does not keep; 'props' and 'prop_names' (only when there are some): how many meshes, cameras and
    lights hang on that skeleton (_riders), which come in still, at rest, and the first 3 names}. names=True adds
    'names': (the skeleton's bone names, the names of those animations; None when one is unnamed): the Studio asks
    before writing over a file only when the written file lacks some of them, or the file has what Chimera3D does
    not keep ('lost', 'morphs', 'props')."""
    skins = doc.get("skins") if isinstance(doc, dict) else None
    if not isinstance(skins, list) or not skins:
        return None
    nodes = doc.get("nodes") if isinstance(doc.get("nodes"), list) else []
    used = {_index(nodes[ni].get("skin")) for ni in _imported_nodes(doc) if "mesh" in nodes[ni]} - {None}
    used = {s for s in used if 0 <= s < len(skins)}
    pick_ids = sorted(used) or list(range(len(skins)))
    picked = [skins[i] for i in pick_ids]
    bones = max((len(s["joints"]) for s in picked if isinstance(s, dict) and isinstance(s.get("joints"), list)),
                default=0)
    moved, _ = _animation_kinds(doc, _skeleton_nodes(doc, pick_ids))
    _, lost = _animation_kinds(doc, _skeleton_nodes(doc, used))
    out: Dict[str, Any] = {"bones": bones, "animations": len(moved | lost)}
    if lost:
        out["lost"] = len(lost)
    morphs = _morph_meshes(doc)
    if morphs:
        out["morphs"] = morphs
    riders = _riders(doc, sorted(used))
    if riders:
        out["props"] = len(riders)
        out["prop_names"] = [_rider_name(doc, ni) for ni in riders[:3]]
    if names:
        bnames: Optional[set] = set()
        for s in picked:
            for j in s.get("joints", []) if isinstance(s, dict) and isinstance(s.get("joints"), list) else []:
                nm = nodes[j].get("name") if _index(j) is not None and 0 <= j < len(nodes) and \
                    isinstance(nodes[j], dict) else None         # (a joint out of range: a damaged skin, unnamed)
                if not isinstance(nm, str) or not nm:
                    bnames = None
                    break
                bnames.add(nm)
            if bnames is None:
                break
        anims = doc.get("animations") if isinstance(doc.get("animations"), list) else []
        cnames: Optional[set] = set()
        for ai in sorted(moved | lost):
            nm = anims[ai].get("name")
            if not isinstance(nm, str) or not nm:
                cnames = None
                break
            cnames.add(nm)
        out["names"] = (None if bnames is None else frozenset(bnames), None if cnames is None else frozenset(cnames))
    return out


def _morph_meshes(doc: Any) -> int:
    """How many of the meshes the reader builds have morph targets (shape keys), which it does not keep."""
    nodes = doc.get("nodes") if isinstance(doc, dict) and isinstance(doc.get("nodes"), list) else []
    meshes = doc.get("meshes") if isinstance(doc, dict) and isinstance(doc.get("meshes"), list) else []
    found = set()
    for ni in _imported_nodes(doc) if isinstance(doc, dict) else []:
        mi = _index(nodes[ni].get("mesh"))
        if mi is not None and 0 <= mi < len(meshes) and isinstance(meshes[mi], dict) and \
                isinstance(meshes[mi].get("primitives"), list) and \
                any(isinstance(p, dict) and isinstance(p.get("targets"), list) and p["targets"]
                    for p in meshes[mi]["primitives"]):
            found.add(mi)
    return len(found)


def _riders(doc: Any, skin_ids) -> List[int]:
    """What a rigged file hangs on these skins' skeleton that the reader keeps only as objects of their own, still,
    at rest (a sword in a hand, a camera on a head): the nodes it builds that hold a mesh (not a skinned one), a
    camera or a light and are a joint of those skins, or a node of their skeleton that an animation moves, or hang
    under one. In the reader's order."""
    nodes = doc.get("nodes") if isinstance(doc, dict) and isinstance(doc.get("nodes"), list) else []
    skins = doc.get("skins") if isinstance(doc, dict) and isinstance(doc.get("skins"), list) else []
    built = _imported_nodes(doc) if isinstance(doc, dict) else []
    inside = set(built)
    parent: Dict[int, int] = {}
    for ni in built:
        ch = nodes[ni].get("children")
        for c in ch if isinstance(ch, list) else []:
            if _index(c) is not None and c in inside and c not in parent and c != ni:
                parent[c] = ni
    ids = [s for s in skin_ids if _index(s) is not None and 0 <= s < len(skins) and isinstance(skins[s], dict)
           and isinstance(skins[s].get("joints"), list)]
    moving = {j for s in ids for j in skins[s]["joints"] if _index(j) is not None and j in inside}
    if not moving:
        return []
    keep = _skeleton_nodes(doc, ids)
    anims = doc.get("animations") if isinstance(doc.get("animations"), list) else []
    for an in anims:
        for ch in an.get("channels") if isinstance(an, dict) and isinstance(an.get("channels"), list) else []:
            tg = ch.get("target") if isinstance(ch, dict) else None
            if isinstance(tg, dict) and tg.get("path") in ("translation", "rotation", "scale") and \
                    _index(tg.get("node")) in keep:
                moving.add(tg["node"])
    out = []
    for ni in built:
        nd = nodes[ni]
        ext = nd.get("extensions") if isinstance(nd.get("extensions"), dict) else {}
        if not (("mesh" in nd and "skin" not in nd) or "camera" in nd or "KHR_lights_punctual" in ext):
            continue
        n: Optional[int] = ni
        seen = set()
        while n is not None and n not in seen:
            if n in moving:
                out.append(ni)
                break
            seen.add(n)
            n = parent.get(n)
    return out


def _rider_name(doc: Any, ni: int) -> str:
    """A rider's name as the import shows it: its node's name, else its mesh's, else what it is (one line, at most 60
    characters: a file's names go into notes and the Studio's questions)."""
    nd = doc["nodes"][ni]
    meshes = doc.get("meshes") if isinstance(doc.get("meshes"), list) else []
    mi = _index(nd.get("mesh"))
    for nm in (nd.get("name"), meshes[mi].get("name") if mi is not None and 0 <= mi < len(meshes)
               and isinstance(meshes[mi], dict) else None):
        nm = " ".join(nm.split()) if isinstance(nm, str) else ""
        if nm:
            return nm if len(nm) <= 60 else nm[:59] + "\u2026"
    return "a mesh" if "mesh" in nd else "a camera" if "camera" in nd else "a light"


def _rig_note(bones: List[int], na: int, lost: int) -> str:
    """The import note of the skeletons a file kept (bones: each one's; na: the file's animations they keep, which
    copies of a skeleton share; lost: animations that also move what is not kept)."""
    n, lo, hi = len(bones), min(bones), max(bones)
    if n == 1:
        sk = f"its skeleton ({hi} bone{'s' if hi != 1 else ''})"
    else:
        sk = f"its {n} skeletons ({hi} bone{'s' if hi != 1 else ''} each)" if lo == hi else \
            f"its {n} skeletons ({lo} to {hi} bones)"
    what = f"{sk} and {na} animation{'s' if na != 1 else ''} are kept" if na else \
        f"{sk} {'is' if n == 1 else 'are'} kept"
    return (f"rigged: {what}, in {'its' if n == 1 else 'their'} rest pose (.glb exports write "
            f"{'them' if na or n > 1 else 'it'}; unrig makes {'it' if n == 1 else 'a mesh'} static)"
            + (f"; {lost} animation{'s' if lost != 1 else ''} move{'s' if lost == 1 else ''} morph targets or "
               f"other parts, which are not kept" if lost else ""))


def compression_used(doc: dict) -> Optional[str]:
    req = set(doc.get("extensionsRequired") or [])
    used = set(doc.get("extensionsUsed") or [])
    for ext in COMPRESSION_EXTS:
        if ext in req:
            return ext
    if "KHR_draco_mesh_compression" in used:
        for m in doc.get("meshes", []):
            for p in m.get("primitives", []):
                ext = p.get("extensions") or {}
                if "KHR_draco_mesh_compression" in ext and "POSITION" in p.get("attributes", {}):
                    acc = doc["accessors"][p["attributes"]["POSITION"]]
                    if "bufferView" not in acc:           # no uncompressed fallback
                        return "KHR_draco_mesh_compression"
    return None


MAX_EXTRAS_BYTES = 4096        # material extras kept in Material.meta (small user data only)


def _small_json(x, limit: int = MAX_EXTRAS_BYTES):
    """x when it is plain JSON of at most `limit` bytes, else None."""
    try:
        s = json.dumps(x, allow_nan=False)
    except (TypeError, ValueError):
        return None
    return x if len(s) <= limit else None


def material_meta(m: dict, c3: dict) -> Dict[str, Any]:
    """Material.meta from a glTF material: our own meta (extras.c3d.meta), the alpha mode when the
    colour's alpha cannot say it ('MASK' + 'alpha_cutoff', or 'BLEND' at alpha 1, i.e. the
    texture's alpha cuts or fades), and the file's own small material extras ('extras')."""
    meta: Dict[str, Any] = {}
    own = c3.get("meta") if isinstance(c3, dict) else None
    if isinstance(own, dict) and _small_json(own) is not None:
        meta.update(own)
    for k in ("alpha_mode", "alpha_cutoff"):
        meta.pop(k, None)
    mode = str(m.get("alphaMode", "OPAQUE") or "OPAQUE").upper()
    col = (m.get("pbrMetallicRoughness") or {}).get("baseColorFactor", [1, 1, 1, 1])
    a = _fin(col[3], 1.0) if isinstance(col, (list, tuple)) and len(col) > 3 else 1.0
    if mode == "MASK":
        meta["alpha_mode"] = "MASK"
        meta["alpha_cutoff"] = min(max(_fin(m.get("alphaCutoff", 0.5), 0.5), 0.0), 1.0)
    elif mode == "BLEND" and a >= 0.999:
        meta["alpha_mode"] = "BLEND"
    ex = m.get("extras")
    if isinstance(ex, dict):
        user = {k: v for k, v in ex.items() if k != "c3d"}
        if user and _small_json(user) is not None:
            meta["extras"] = user
    return meta


def _trs_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        m = np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
        return m
    m = np.eye(4)
    t = node.get("translation", [0, 0, 0])
    r = node.get("rotation", [0, 0, 0, 1])
    s = node.get("scale", [1, 1, 1])
    rot = cv.quat_to_mats(np.array([[r[3], r[0], r[1], r[2]]], dtype=np.float64))[0]
    m[:3, :3] = rot * np.asarray(s, dtype=np.float64)[None, :]
    m[:3, 3] = t
    return m


_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*:")


def local_ref(base_dir: str, uri: str, url: bool = True) -> Tuple[Optional[str], str]:
    """A file a glTF/OBJ refers to, kept inside the model's folder tree: glTF URIs are relative by the
    spec, and a model sent from another computer must never read this computer's other files into an
    export.  An absolute path, a drive letter or a scheme (file:, http:) only finds a file of that name
    beside the model; '..' may not climb out of the folder (links are followed, then checked).
    url=False: a plain file name (OBJ/MTL), not %-encoded.
    -> (path or None, '' | 'outside' (it pointed out of the folder) | 'missing')."""
    ref = (urllib.parse.unquote(str(uri)) if url else str(uri)).replace("\\", "/").strip()
    if not ref:
        return None, "missing"
    root = os.path.realpath(base_dir or ".")
    outside = bool(_SCHEME_RE.match(ref)) or ref.startswith("/") or os.path.isabs(ref)
    cands = [] if outside else [os.path.join(root, ref)]
    cands.append(os.path.join(root, os.path.basename(ref.rstrip("/"))))
    for c in cands:
        real = os.path.realpath(c)
        inside = real == root or real.startswith(root.rstrip(os.sep) + os.sep)
        if not inside:
            outside = True
            continue
        if os.path.isfile(real):
            return real, ""
    return None, "outside" if outside else "missing"


def _influences(j: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """A skinned vertex group's bone influences as a mesh keeps them: the first 4 joints (uint16) and their weights
    (float32), negative or broken weights counted as 0 and each row scaled to sum to 1 (a row with none: all on its
    first joint)."""
    j = np.asarray(j, dtype=np.int64)[:, :4]
    w = np.asarray(w, dtype=np.float64)[:, :4].copy()
    w[~(np.isfinite(w) & (w > 0))] = 0.0
    s = w.sum(axis=1)
    bad = ~(s > 0)
    w[bad] = (1.0, 0.0, 0.0, 0.0)
    s[bad] = 1.0
    return j.astype(np.uint16), (w / s[:, None]).astype(np.float32)


class _Reader:
    def __init__(self, doc: dict, binc: Optional[bytes], base_dir: str, path: str, file_bytes: int = 0):
        self.doc, self.bin, self.base_dir, self.path = doc, binc, base_dir, path
        self.base = os.path.basename(path)
        self.file_bytes = int(file_bytes or (len(binc) if binc else 0))
        self.notes: List[str] = []
        self._buffers: Dict[int, bytes] = {}
        self._acc: Dict[Tuple[int, bool], np.ndarray] = {}
        self._mat: Dict[int, str] = {}
        self._img: Dict[int, Optional[str]] = {}
        self._mean: Dict[Tuple[int, bool], Optional[np.ndarray]] = {}
        self.sc = Scene()
        self._named: set = set()                      # nodes whose first object took the node's name (name_in_file)

    def note(self, s: str) -> None:
        if s not in self.notes:
            self.notes.append(s)

    # ---- raw data
    def buffer(self, i: int) -> bytes:
        if i in self._buffers:
            return self._buffers[i]
        try:
            b = self.doc["buffers"][i]
        except (KeyError, IndexError):
            raise C3DError(f"{self.base}: missing buffer {i}. Re-export the file")
        uri = b.get("uri")
        if uri is None:
            if self.bin is None:
                raise C3DError(f"{self.base}: buffer {i} has no data (no BIN chunk). Re-export it as .glb")
            data = self.bin
        elif uri.startswith("data:"):
            try:
                data = base64.b64decode(uri.split(",", 1)[1])
            except Exception:
                raise C3DError(f"{self.base}: embedded buffer {i} is damaged. Re-export it")
        else:
            fp, why = local_ref(self.base_dir, uri)
            if fp is None and why == "outside":
                raise C3DError(f"{self.base}: buffer {i} points outside the model's folder ({uri}). glTF reads files "
                               f"beside it only: copy {os.path.basename(urllib.parse.unquote(uri))} next to it, "
                               f"or export a single .glb")
            if fp is None:
                raise C3DError(f"{self.base} needs {urllib.parse.unquote(uri)} next to it (not found). "
                               f"Copy it there, or export a single .glb")
            want = _fin(b.get("byteLength", 0), 0)
            with open(fp, "rb") as fh:                 # never more than the buffer says it holds
                data = fh.read(int(min(want, os.path.getsize(fp)))) if want > 0 else fh.read()
        if len(data) < int(b.get("byteLength", 0)):
            raise C3DError(f"{self.base}: buffer {i} is truncated ({len(data):,} of {b.get('byteLength'):,} bytes)")
        self._buffers[i] = data
        return data

    def data_bytes(self) -> int:
        """Bytes of real data: the file itself plus the external buffers read so far."""
        return self.file_bytes + sum(len(b) for k, b in self._buffers.items() if b is not self.bin)

    def view(self, vi: int) -> Tuple[bytes, int, int, Optional[int]]:
        bv = self.doc["bufferViews"][vi]
        return (self.buffer(bv.get("buffer", 0)), int(bv.get("byteOffset", 0)), int(bv["byteLength"]),
                bv.get("byteStride"))

    def _read(self, vi: Optional[int], off: int, count: int, ct: int, nc: int) -> np.ndarray:
        dt = np.dtype("<" + COMPONENT[ct])
        if count < 0 or off < 0:
            raise C3DError(f"{self.base} is damaged (an accessor has a negative count or offset). Re-export it")
        if vi is None:
            # zeros (a sparse base, or data an extension would supply): nothing in the file backs the
            # count, so it may cost at most a few times the file's own data (never GBs from a tiny file)
            budget = max(MIN_ZERO_ACCESSOR_BYTES, ZERO_ACCESSOR_PER_BYTE * self.data_bytes())
            if count * nc * dt.itemsize > min(budget, MAX_ZERO_ACCESSOR_BYTES):
                raise C3DError(f"{self.base} is damaged (an accessor asks for {count:,} values with no data "
                               f"behind them). Re-export it")
            return np.zeros((count, nc), dt)
        buf, voff, vlen, stride = self.view(vi)
        if voff < 0 or vlen < 0:
            raise C3DError(f"{self.base} is damaged (a bufferView has a negative offset or length). Re-export it")
        elem = dt.itemsize * nc
        stride = int(stride) if stride else elem
        if stride < elem:
            raise C3DError(f"{self.base} is damaged (byteStride {stride} is smaller than one element). Re-export it")
        start = voff + off
        end = start + (stride * (count - 1) + elem if count else 0)
        if end > voff + vlen or end > len(buf):
            raise C3DError(f"{self.base} is truncated or damaged (an accessor runs past its data). Re-export it")
        if count == 0:
            return np.zeros((0, nc), dt)
        if stride == elem:
            return np.frombuffer(buf, dt, count * nc, start).reshape(count, nc).copy()
        return np.array(np.ndarray((count, nc), dt, buf, start, (stride, dt.itemsize)))

    def accessor(self, ai: int, normalize: bool = True) -> np.ndarray:
        key = (ai, normalize)
        if key in self._acc:
            return self._acc[key]
        try:
            acc = self.doc["accessors"][ai]
            ct, typ, count = int(acc["componentType"]), acc["type"], int(acc["count"])
            nc = NCOMP[typ]
            if ct not in COMPONENT:
                raise KeyError
        except (KeyError, IndexError, TypeError):
            raise C3DError(f"{self.base}: accessor {ai} is damaged. Re-export the file")
        arr = self._read(acc.get("bufferView"), int(acc.get("byteOffset", 0)), count, ct, nc)
        sp = acc.get("sparse")
        if sp and int(sp.get("count", 0)) > 0:
            k = int(sp["count"])
            ix = self._read(sp["indices"]["bufferView"], int(sp["indices"].get("byteOffset", 0)), k,
                            int(sp["indices"]["componentType"]), 1).reshape(-1).astype(np.int64)
            vals = self._read(sp["values"]["bufferView"], int(sp["values"].get("byteOffset", 0)), k, ct, nc)
            if len(ix) and (ix.min() < 0 or ix.max() >= count):
                raise C3DError(f"{self.base}: sparse accessor {ai} points outside its data")
            arr = np.array(arr)
            arr[ix] = vals
        if normalize and acc.get("normalized") and ct in NORM_DIV:
            arr = np.maximum(arr.astype(np.float64) / NORM_DIV[ct], -1.0)
        out = arr.reshape(count) if nc == 1 else arr
        self._acc[key] = out
        return out

    # ---- images / materials
    def _texture_source(self, tex_index: Optional[int]) -> Optional[int]:
        if tex_index is None:
            return None
        try:
            tex = self.doc["textures"][int(tex_index)]
        except (KeyError, IndexError, TypeError, ValueError):
            return None
        ext = tex.get("extensions") or {}
        src = tex.get("source")
        for e in ("EXT_texture_webp", "KHR_texture_basisu", "MSFT_texture_dds"):
            if src is None and e in ext:
                src = ext[e].get("source")
        return src

    def _image_blob(self, src: int, quiet: bool = False) -> Optional[bytes]:
        img = self.doc["images"][src]
        if "bufferView" in img:
            buf, off, ln, _ = self.view(img["bufferView"])
            return bytes(buf[off:off + ln])
        if "uri" in img:
            uri = img["uri"]
            if uri.startswith("data:"):
                return base64.b64decode(uri.split(",", 1)[1])
            fp, why = local_ref(self.base_dir, uri)
            if fp is not None:
                with open(fp, "rb") as fh:
                    return fh.read()
            if not quiet and why == "outside":
                self.note(f"texture {urllib.parse.unquote(uri)} is outside the model's folder (skipped): "
                          f"copy textures beside the .gltf")
            elif not quiet:
                self.note(f"texture {urllib.parse.unquote(uri)} not found (skipped)")
        return None

    def texture_mean(self, tex_index: Optional[int], srgb: bool = False) -> Optional[np.ndarray]:
        """Average RGBA (0..1, linear when srgb=True) of a texture; None when it cannot be decoded."""
        src = self._texture_source(tex_index)
        if src is None:
            return None
        key = (src, srgb)
        if key not in self._mean:
            mean = None
            try:
                blob = self._image_blob(src, quiet=True)
                img = cv.decode_image(blob, 2048) if blob else None      # (a mean: a reduced read will do)
                if img is not None and img.size:
                    step = max(1, int(math.sqrt(img.shape[0] * img.shape[1] / 262144.0)))
                    px = img[::step, ::step].reshape(-1, 4).astype(np.float32) / 255.0
                    if srgb:
                        px[:, :3] = srgb_to_linear(px[:, :3])
                    mean = px.mean(axis=0).astype(np.float64)
            except (KeyError, IndexError, TypeError, ValueError, C3DError):
                mean = None
            self._mean[key] = mean
        return self._mean[key]

    def image_key(self, tex_index: Optional[int]) -> Optional[str]:
        src = self._texture_source(tex_index)
        if src is None:
            return None
        if src in self._img:
            return self._img[src]
        key = None
        try:
            img = self.doc["images"][src]
            blob = self._image_blob(src)
            if blob is not None:
                from .obj import _sniff_mime
                mime = _sniff_mime(blob)
                if mime is None:
                    from .obj import _to_png
                    conv = _to_png(blob)
                    if conv is None:
                        self.note("a texture in an unsupported format (e.g. KTX2) was skipped")
                    blob, mime = conv, "image/png"
                if blob is not None:
                    nm = img.get("name") or (os.path.splitext(os.path.basename(img.get("uri", "")))[0]
                                             if img.get("uri", "").find("data:") != 0 else "") or f"texture{src}"
                    base_key = cv.safe_name(nm, "texture")
                    k, j = base_key, 2
                    while k in self.sc.images and self.sc.images[k] != (blob, mime):
                        k = f"{base_key}{j}"
                        j += 1
                    self.sc.images[k] = (blob, mime)
                    key = k
        except (KeyError, IndexError, TypeError, ValueError):
            self.note("a damaged texture was skipped")
        self._img[src] = key
        return key

    def ignores_vertex_colors(self, mi: Optional[int]) -> bool:
        """True when glTF material mi is one of ours that ignores vertex colours (extras.c3d
        use_vertex_colors false): its primitives were written without COLOR_0 on purpose."""
        if mi is None:
            return False
        try:
            m = self.doc["materials"][int(mi)]
        except (KeyError, IndexError, TypeError, ValueError):
            return False
        ex = m.get("extras") if isinstance(m, dict) else None
        c3 = ex.get("c3d") if isinstance(ex, dict) else None
        return isinstance(c3, dict) and c3.get("use_vertex_colors") is False

    def material(self, mi: Optional[int], has_colors: bool) -> str:
        if mi is None:
            nm = "default"
            if nm not in self.sc.materials:
                col = (1.0, 1.0, 1.0, 1.0) if has_colors else (0.8, 0.8, 0.8, 1.0)
                self.sc.materials[nm] = Material(name=nm, color=col)
            return nm
        if mi in self._mat:
            return self._mat[mi]
        try:
            m = self.doc["materials"][mi]
        except (KeyError, IndexError, TypeError):
            return self.material(None, has_colors)
        ext = m.get("extensions") or {}
        pbr = m.get("pbrMetallicRoughness") or {}
        sg = ext.get("KHR_materials_pbrSpecularGlossiness")
        if sg and not pbr:
            col = sg.get("diffuseFactor", [1, 1, 1, 1])
            metal, rough = 0.0, 1.0 - float(sg.get("glossinessFactor", 1.0))
            tex = self.image_key((sg.get("diffuseTexture") or {}).get("index"))
        else:
            col = pbr.get("baseColorFactor", [1, 1, 1, 1])
            metal = float(pbr.get("metallicFactor", 1.0))
            rough = float(pbr.get("roughnessFactor", 1.0))
            tex = self.image_key((pbr.get("baseColorTexture") or {}).get("index"))
            if (pbr.get("baseColorTexture") or {}).get("extensions", {}).get("KHR_texture_transform"):
                self.note("texture transforms (KHR_texture_transform) ignored")
            # metallic (B) and roughness (G) usually live in a texture with factors 1: use its average,
            # or every such model would come in as polished metal
            mr = (pbr.get("metallicRoughnessTexture") or {}).get("index")
            if mr is not None:
                mean = self.texture_mean(mr)
                if mean is not None:
                    rough, metal = rough * float(mean[1]), metal * float(mean[2])
                    self.note("metallic/roughness/emission textures averaged into single values")
        em = [float(x) for x in m.get("emissiveFactor", [0, 0, 0])]
        et = (m.get("emissiveTexture") or {}).get("index")
        if et is not None and max(em) > 0:
            mean = self.texture_mean(et, srgb=True)       # glow only where the texture is bright, on average
            if mean is not None:
                em = [e * float(c) for e, c in zip(em, mean[:3])]
                self.note("metallic/roughness/emission textures averaged into single values")
        strength = float((ext.get("KHR_materials_emissive_strength") or {}).get("emissiveStrength", 1.0))
        glow = max(em) > 1e-4
        c3 = ((m.get("extras") or {}).get("c3d") or {}) if isinstance(m.get("extras"), dict) else {}
        if c3.get("preset"):
            preset = str(c3["preset"])
        elif "KHR_materials_unlit" in ext:
            preset = "unlit"
        elif glow:
            preset = "emissive"
        elif "KHR_materials_transmission" in ext or (m.get("alphaMode") == "BLEND" and float(col[3]) < 0.5):
            preset = "glass"
        elif metal >= 0.5:
            preset = "chrome" if rough < 0.15 else "metal"
        elif rough < 0.35:
            preset = "glossy"
        else:
            preset = "matte"
        alpha = float(col[3]) if len(col) > 3 else 1.0
        mode = str(m.get("alphaMode", "OPAQUE") or "OPAQUE").upper()
        if mode == "OPAQUE":
            alpha = 1.0
        nm = self.sc.unique_material_name(cv.safe_name(m.get("name") or f"material{mi}", "material"))
        self.sc.materials[nm] = Material(
            name=nm, color=(float(col[0]), float(col[1]), float(col[2]), alpha),
            metallic=min(max(metal, 0.0), 1.0), roughness=min(max(rough, 0.0), 1.0),
            emission=tuple(em) if glow else (0.0, 0.0, 0.0), emission_strength=strength if glow else 0.0,
            preset=preset, use_vertex_colors=bool(c3.get("use_vertex_colors", True)), texture=tex,
            double_sided=bool(m.get("doubleSided", False)), meta=material_meta(m, c3))
        self._mat[mi] = nm
        return nm

    # ---- scene graph
    def world_matrices(self) -> Tuple[Dict[int, np.ndarray], List[int], Dict[int, Optional[int]]]:
        nodes = self.doc.get("nodes", [])
        scenes = self.doc.get("scenes") or []
        si = self.doc.get("scene", 0)
        if scenes and 0 <= si < len(scenes):
            roots = list(scenes[si].get("nodes", []))
        else:
            kids = {c for n in nodes for c in n.get("children", [])}
            roots = [i for i in range(len(nodes)) if i not in kids]
        world: Dict[int, np.ndarray] = {}
        parent: Dict[int, Optional[int]] = {}
        order: List[int] = []
        stack = [(r, np.eye(4), None) for r in reversed(roots)]
        while stack:
            ni, pw, par = stack.pop()
            if ni in world or not (0 <= ni < len(nodes)):
                continue
            w = pw @ _trs_matrix(nodes[ni])
            world[ni] = w
            parent[ni] = par
            order.append(ni)
            for c in reversed(nodes[ni].get("children", [])):
                stack.append((c, w, ni))
        return world, order, parent

    # ---- meshes
    def _skin_matrices(self, node: dict, world: Dict[int, np.ndarray]) -> Optional[np.ndarray]:
        si = node.get("skin")
        if si is None:
            return None
        try:
            skin = self.doc["skins"][si]
            joints = skin["joints"]
            if "inverseBindMatrices" in skin:
                ib = self.accessor(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
            else:
                ib = np.tile(np.eye(4), (len(joints), 1, 1))
            jw = np.stack([world.get(j, np.eye(4)) for j in joints])
            return jw @ ib
        except (KeyError, IndexError, ValueError):
            self.note("a damaged skin was ignored")
            return None

    @staticmethod
    def _normal_mats(skin: np.ndarray) -> np.ndarray:
        """(K, 3, 3): each joint's normal matrix (the inverse transpose of its skin matrix's 3x3; scene.normal_matrix:
        a joint of no size folds normals onto its flat side), for skinning normals (rig.normal_mats)."""
        return np.stack([normal_matrix(mk) for mk in skin]) if len(skin) else np.zeros((0, 3, 3))

    def mesh_parts(self, mi: int):
        """-> (triangle groups [(attrs dict, faces, material index)], point prims, gaussian prims)"""
        mesh = self.doc["meshes"][mi]
        tri, pts, gs = [], [], []
        for p in mesh.get("primitives", []):
            attrs = p.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            mode = int(p.get("mode", 4))
            if mode in (1, 2, 3):
                self.note("line primitives skipped")
                continue
            n = len(self.accessor(attrs["POSITION"]))          # validated against its buffer (not the raw count)
            idx = self.accessor(p["indices"], normalize=False).astype(np.int64).reshape(-1) if "indices" in p \
                else np.arange(n, dtype=np.int64)
            if mode == 0:
                ok = (idx >= 0) & (idx < n)
                if not ok.all():
                    self.note(f"{int((~ok).sum()):,} point indices out of range (skipped)")
                    idx = idx[ok]
                if GS in (p.get("extensions") or {}):
                    gs.append((p, idx))
                else:
                    pts.append((p, idx))
                continue
            if mode == 4:
                k = len(idx) // 3
                faces = idx[:3 * k].reshape(k, 3)
            elif mode == 5:
                if len(idx) < 3:
                    continue
                i = np.arange(len(idx) - 2)
                odd = (i % 2).astype(bool)
                faces = np.stack([idx[i], np.where(odd, idx[i + 2], idx[i + 1]),
                                  np.where(odd, idx[i + 1], idx[i + 2])], 1)
            elif mode == 6:
                if len(idx) < 3:
                    continue
                i = np.arange(1, len(idx) - 1)
                faces = np.stack([np.full(len(i), idx[0]), idx[i], idx[i + 1]], 1)
            else:
                self.note(f"unknown primitive mode {mode} skipped")
                continue
            faces, _ = cv.clean_faces(faces, n)
            tri.append((attrs, faces, p.get("material"), p))
        return tri, pts, gs

    def _attr(self, attrs: dict, key: str) -> Optional[np.ndarray]:
        if key not in attrs:
            return None
        return np.asarray(self.accessor(attrs[key]), dtype=np.float64)

    def build_mesh(self, mi: int, wm: np.ndarray, skin: Optional[np.ndarray], name: str) -> List[Obj]:
        tri, pts, gs = self.mesh_parts(mi)
        objs: List[Obj] = []
        m3 = C4_TO_C3D @ wm
        flip = np.linalg.det(m3[:3, :3]) < 0
        if tri:
            # primitives that share their vertex data share vertices.  A primitive without COLOR_0
            # whose material ignores vertex colours (our writer leaves COLOR_0 off those: extras
            # c3d use_vertex_colors false) joins the group of the same vertices with colours, so a
            # mesh is not split along its material borders.  Any other primitive without COLOR_0
            # keeps its own vertices: glTF draws it without vertex colours (white), and merged it
            # would take the other primitive's colours.
            groups: List[Dict[str, Any]] = []
            for attrs, faces, mat, p in tri:
                base = tuple(sorted((k, v) for k, v in attrs.items()
                                    if k in ("POSITION", "NORMAL", "TEXCOORD_0", "JOINTS_0", "WEIGHTS_0")))
                col = attrs.get("COLOR_0")
                free = col is None and self.ignores_vertex_colors(mat)
                g = None
                for c in groups:
                    if c["base"] != base:
                        continue
                    if (col is None and (free or c["color"] is None)) or \
                            (col is not None and (c["color"] == col or (c["color"] is None and c["free"]))):
                        g = c
                        break
                if g is None:
                    g = {"base": base, "color": col, "attrs": attrs, "items": [], "free": free}
                    groups.append(g)
                else:
                    if col is not None and g["color"] is None:
                        g["color"], g["attrs"] = col, attrs
                    if col is None and not free:
                        g["free"] = False          # holds a white primitive now: coloured ones stay apart
                g["items"].append((attrs, faces, mat))
            any_mat = any(mat is not None for _, _, mat, _ in tri)
            any_col = any("COLOR_0" in a for a, _, _, _ in tri)
            any_uv = any("TEXCOORD_0" in a for a, _, _, _ in tri)
            all_n = all("NORMAL" in a for a, _, _, _ in tri)
            P, F, C, U, N, FM = [], [], [], [], [], []
            SK: List[Optional[Tuple[np.ndarray, np.ndarray]]] = []      # each group's bone influences (rig.py)
            slots: List[str] = []
            slot_of: Dict[Any, int] = {}
            off = 0
            for grp in groups:
                attrs, items = grp["attrs"], grp["items"]
                pos = self._attr(attrs, "POSITION")[:, :3]
                n = len(pos)
                nrm = self._attr(attrs, "NORMAL")
                SK.append(None)
                if skin is not None and "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                    j = self.accessor(attrs["JOINTS_0"], normalize=False).astype(np.int64)
                    w = self._attr(attrs, "WEIGHTS_0")
                    ws = w.sum(axis=1, keepdims=True)
                    w = np.where(ws > 0, w / np.where(ws > 0, ws, 1), np.array([1.0, 0, 0, 0]))
                    j = np.clip(j, 0, len(skin) - 1)
                    SK[-1] = _influences(j, w)
                    p_acc = np.zeros_like(pos)
                    n_acc = None if nrm is None else np.zeros((n, 3))
                    # (normals by the blend of the joints' normal matrices, as the glTF Sample Viewer and Blender
                    # shade them, and as rig.bind_mesh writes them: an uneven scale on a skeleton reads back right)
                    nmats = None if nrm is None else self._normal_mats(skin)
                    for k in range(j.shape[1]):              # linear blend skinning, one influence at a time
                        if not (w[:, k] > 0).any():
                            continue
                        mk = skin[j[:, k]]
                        p_acc += w[:, k:k + 1] * (np.einsum("nij,nj->ni", mk[:, :3, :3], pos) + mk[:, :3, 3])
                        if n_acc is not None:
                            n_acc += w[:, k:k + 1] * np.einsum("nij,nj->ni", nmats[j[:, k]], nrm[:, :3])
                    pos, nrm = p_acc, n_acc
                    lm = C4_TO_C3D
                else:
                    lm = m3
                P.append(pos @ lm[:3, :3].T + lm[:3, 3])
                if all_n:
                    nn = np.nan_to_num(nrm[:, :3]) @ normal_matrix(lm).T
                    ln = np.linalg.norm(nn, axis=1, keepdims=True)
                    N.append(np.where(ln > 1e-12, nn / np.where(ln > 1e-12, ln, 1), np.array([0, 0, 1.0])))
                if any_col:
                    c = self._attr(attrs, "COLOR_0")
                    if c is None:
                        c = np.ones((n, 4))
                    elif c.shape[1] == 3:
                        c = np.concatenate([c, np.ones((n, 1))], axis=1)
                    C.append(np.clip(c, 0, None))
                if any_uv:
                    uv = self._attr(attrs, "TEXCOORD_0")
                    U.append(np.stack([uv[:, 0], 1.0 - uv[:, 1]], 1) if uv is not None else np.zeros((n, 2)))
                for _, faces, mat in items:
                    if len(faces) == 0:
                        continue
                    f = faces + off
                    if flip and skin is None:
                        f = f[:, [0, 2, 1]]
                    F.append(f)
                    if any_mat:
                        mk = mat if mat is not None else "_none"
                        if mk not in slot_of:
                            slot_of[mk] = len(slots)
                            slots.append(self.material(mat if mat is not None else None, "COLOR_0" in attrs))
                        FM.append(np.full(len(f), slot_of[mk], np.int32))
                off += n
            if F:
                faces = np.concatenate(F)
                used = np.unique(faces)
                positions = np.concatenate(P)
                if len(used) < len(positions):                 # drop vertices no triangle uses
                    remap = np.full(len(positions), -1, np.int64)
                    remap[used] = np.arange(len(used))
                    faces = remap[faces]
                    sel = used
                else:
                    sel = slice(None)
                # (a skinned mesh keeps its influences when every part has them: rig_blobs keeps its skeleton)
                whole = skin is not None and all(x is not None for x in SK)
                mesh = Mesh(positions=positions[sel], faces=faces,
                            normals=np.concatenate(N)[sel] if all_n else None,
                            colors=np.concatenate(C)[sel] if any_col else None,
                            uvs=np.concatenate(U)[sel] if any_uv else None,
                            face_materials=np.concatenate(FM) if any_mat and len(slots) > 1 else None,
                            smooth=all_n, joints=np.concatenate([x[0] for x in SK])[sel] if whole else None,
                            weights=np.concatenate([x[1] for x in SK])[sel] if whole else None)
                objs.append(Obj(name=name, kind="mesh", data=mesh, materials=slots if any_mat else []))
        if pts:
            P, C, NP, RR = [], [], [], []
            any_col = any("COLOR_0" in p.get("attributes", {}) for p, _ in pts)
            all_pn = all("NORMAL" in p.get("attributes", {}) for p, _ in pts)
            all_r = all(RADIUS in p.get("attributes", {}) for p, _ in pts)
            kr = abs(np.linalg.det(m3[:3, :3])) ** (1.0 / 3.0)      # the node's scale grows the radii
            for p, idx in pts:
                attrs = p["attributes"]
                pos = self._attr(attrs, "POSITION")[:, :3][idx]
                P.append(pos @ m3[:3, :3].T + m3[:3, 3])
                if all_pn:
                    nn = np.nan_to_num(self._attr(attrs, "NORMAL")[:, :3][idx]) @ normal_matrix(m3).T
                    ln = np.linalg.norm(nn, axis=1, keepdims=True)
                    NP.append(np.where(ln > 1e-12, nn / np.where(ln > 1e-12, ln, 1), np.array([0, 0, 1.0])))
                if any_col:
                    c = self._attr(attrs, "COLOR_0")
                    c = np.ones((len(pos), 4)) if c is None else c[idx]
                    if c.shape[1] == 3:
                        c = np.concatenate([c, np.ones((len(c), 1))], axis=1)
                    C.append(c)
                if all_r:
                    RR.append(np.abs(np.nan_to_num(self._attr(attrs, RADIUS).reshape(-1)))[idx] * kr)
            extras = self.doc["meshes"][mi].get("extras") or {}
            ps = _fin(((extras.get("c3d") or {}) if isinstance(extras, dict) else {}).get("point_size", 0.01), 0.01) * kr
            radii = np.concatenate(RR).astype(np.float32) if all_r else None
            if radii is not None and len(radii) and not (ps > 0):
                ps = float(np.median(radii))
            pc = Points(positions=np.concatenate(P), colors=np.concatenate(C) if any_col else None,
                        normals=np.concatenate(NP) if all_pn else None, radii=radii, point_size=ps)
            objs.append(Obj(name=name + "_points" if objs else name, kind="points", data=pc))
        for p, idx in gs:
            s = self._gaussians(p, idx)
            if s is not None:
                s = cv.bake_splats(s, m3)
                objs.append(Obj(name=name + "_splats" if objs else name, kind="splats", data=s))
        return objs

    def _gaussians(self, p: dict, idx: np.ndarray) -> Optional[Splats]:
        a = p["attributes"]
        ext = p["extensions"][GS] or {}
        try:
            pos = self._attr(a, "POSITION")[:, :3][idx]
            rot = self._attr(a, f"{GS}:ROTATION")[idx]              # x, y, z, w
            sc = self._attr(a, f"{GS}:SCALE")[idx]
            op = self._attr(a, f"{GS}:OPACITY")
            op = op.reshape(-1)[idx] if op is not None else np.ones(len(pos))
            dc = self._attr(a, f"{GS}:SH_DEGREE_0_COEF_0")
        except (TypeError, IndexError):
            self.note("a damaged gaussian-splat primitive was skipped")
            return None
        if dc is not None:
            col = 0.5 + cv.SH_C0 * dc[idx][:, :3]
            if ext.get("colorSpace", "srgb_rec709_display") == "lin_rec709_display":
                col = linear_to_srgb(np.clip(col, 0, None))
        elif "COLOR_0" in a:
            col = linear_to_srgb(self._attr(a, "COLOR_0")[idx][:, :3])
        else:
            col = np.full((len(pos), 3), 0.8)
        rest = []
        for l, cnt in ((1, 3), (2, 5), (3, 7)):
            names = [f"{GS}:SH_DEGREE_{l}_COEF_{i}" for i in range(cnt)]
            if all(nm in a for nm in names):
                rest += [self._attr(a, nm)[idx][:, :3] for nm in names]
            else:
                break
        sh = np.stack(rest, axis=1) if rest else None
        q = cv.quat_normalize(np.stack([rot[:, 3], rot[:, 0], rot[:, 1], rot[:, 2]], 1))
        return Splats(positions=pos, scales=np.abs(sc[:, :3]), rotations=q, colors=np.clip(col, 0, 1),
                      opacities=np.clip(op, 0, 1), sh_rest=sh)

    # ---- cameras / lights
    def _pose(self, wm: np.ndarray) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        m = C4_TO_C3D @ wm
        r, _ = cv.rotation_part(m[:3, :3])
        return tuple(float(x) for x in m[:3, 3]), tuple(float(x) for x in matrix3_to_euler(r))

    def build_camera(self, ci: int, wm: np.ndarray, name: str) -> Optional[Obj]:
        try:
            c = self.doc["cameras"][ci]
        except (KeyError, IndexError, TypeError):
            return None
        c3 = ((c.get("extras") or {}).get("c3d") or {}) if isinstance(c.get("extras"), dict) else {}
        if c.get("type") == "orthographic":
            self.note("orthographic camera imported as a 50mm perspective camera")
            cam = Camera(lens_mm=50.0, clip_start=float(c.get("orthographic", {}).get("znear", 0.05)),
                         clip_end=float(c.get("orthographic", {}).get("zfar", 500.0)))
        else:
            pp = c.get("perspective") or {}
            lens = float(c3["lens_mm"]) if "lens_mm" in c3 else lens_from_yfov(float(pp.get("yfov", 0.8)),
                                                                               pp.get("aspectRatio"))
            cam = Camera(lens_mm=round(lens, 4), sensor_mm=float(c3.get("sensor_mm", 36.0)),
                         clip_start=float(pp.get("znear", 0.05)), clip_end=float(pp.get("zfar") or 1000.0))
        loc, rot = self._pose(wm)
        return Obj(name=name, kind="camera", data=cam, location=loc, rotation=rot)

    def build_light(self, li: int, wm: np.ndarray, name: str) -> Optional[Obj]:
        try:
            lt = self.doc["extensions"]["KHR_lights_punctual"]["lights"][li]
        except (KeyError, IndexError, TypeError):
            return None
        c3 = ((lt.get("extras") or {}).get("c3d") or {}) if isinstance(lt.get("extras"), dict) else {}
        typ = lt.get("type", "point")
        inten = float(lt.get("intensity", 1.0))
        col = tuple(float(x) for x in lt.get("color", [1, 1, 1]))
        if typ == "directional":
            light = Light(kind="sun", color=col, power=inten / WATTS_TO_LUMENS)
        elif typ == "spot":
            sp = lt.get("spot") or {}
            outer = float(sp.get("outerConeAngle", math.pi / 4))
            inner = float(sp.get("innerConeAngle", 0.0))
            light = Light(kind="spot", color=col, power=inten * 4 * math.pi / WATTS_TO_LUMENS,
                          spot_angle=math.degrees(2 * outer),
                          spot_blend=min(max(1.0 - inner / outer, 0.0), 1.0) if outer > 0 else 0.15)
        else:
            light = Light(kind="point", color=col, power=inten * 4 * math.pi / WATTS_TO_LUMENS)
        if c3:
            light = Light(kind=str(c3.get("kind", light.kind)), color=col, power=float(c3.get("power", light.power)),
                          spot_angle=float(c3.get("spot_angle", light.spot_angle)),
                          spot_blend=float(c3.get("spot_blend", light.spot_blend)),
                          size=float(c3.get("size", light.size)))
        loc, rot = self._pose(wm)
        return Obj(name=name, kind="light", data=light, location=loc, rotation=rot)

    # ---- animation
    def c3d_timing(self) -> Optional[Tuple[int, int]]:
        """(fps, frame_start) that Chimera3D stored with its camera animations, if any."""
        for an in self.doc.get("animations") or []:
            ex = an.get("extras") if isinstance(an, dict) else None
            c3 = ex.get("c3d") if isinstance(ex, dict) else None
            if not isinstance(c3, dict):
                continue
            try:
                fps, f0 = float(c3.get("fps", 0)), int(c3.get("frame_start", 1))
            except (TypeError, ValueError, OverflowError):
                continue
            if 1.0 <= fps <= 1000.0 and abs(fps - round(fps)) < 1e-6 and abs(f0) < 10 ** 7:
                return int(round(fps)), f0
        return None

    def camera_anims(self, cam_nodes: Dict[int, Obj], world: Dict[int, np.ndarray], parent: Dict[int, Optional[int]]):
        anims = self.doc.get("animations") or []
        if not anims or not cam_nodes:
            return
        timing = self.c3d_timing()          # our own files: same fps and first frame as the scene that wrote them
        if timing:
            self.sc.fps, self.sc.frame_start = timing
        fps = float(self.sc.fps)
        cam_index = {int(self.doc["nodes"][ni]["camera"]): ni for ni in cam_nodes}
        for ni, obj in cam_nodes.items():
            tracks: Dict[str, Tuple[np.ndarray, np.ndarray, str]] = {}
            extras = {}
            for an in anims:
                for ch in an.get("channels", []):
                    tg = ch.get("target", {})
                    path = tg.get("path")
                    ptr = str(((tg.get("extensions") or {}).get("KHR_animation_pointer") or {}).get("pointer", ""))
                    parts = ptr.split("/")
                    is_fov = (path == "pointer" and ptr.endswith("/perspective/yfov") and len(parts) >= 3
                              and parts[2].isdigit() and cam_index.get(int(parts[2])) == ni)
                    if tg.get("node") != ni and not is_fov:
                        continue
                    key = "yfov" if is_fov else path
                    if key not in ("translation", "rotation", "scale", "yfov") or key in tracks:
                        continue
                    try:
                        smp = an["samplers"][ch["sampler"]]
                        t = np.asarray(self.accessor(smp["input"]), dtype=np.float64).reshape(-1)
                        v = np.asarray(self.accessor(smp["output"]), dtype=np.float64)
                        interp = smp.get("interpolation", "LINEAR")
                        v = v.reshape(len(t) * (3 if interp == "CUBICSPLINE" else 1), -1)
                        if interp == "CUBICSPLINE":
                            v = v[1::3]
                            self.note("cubic camera keys read as linear")
                        tracks[key] = (t, v, interp)
                        if isinstance(an.get("extras"), dict) and isinstance(an["extras"].get("c3d"), dict):
                            extras = _camera_extras(an["extras"]["c3d"], ni)
                    except (KeyError, IndexError, ValueError):
                        self.note("a damaged animation channel was skipped")
            if not any(k in tracks for k in ("translation", "rotation", "yfov")):
                continue
            ends = [float(np.nanmax(tr[0])) for tr in tracks.values() if len(tr[0])]
            t_max = max([e for e in ends if math.isfinite(e)] or [0.0])
            f0 = self.sc.frame_start
            f1 = max(f0, int(math.ceil(min(t_max, 1e9) * fps - 1e-6)))
            if f1 - f0 + 1 > MAX_ANIM_FRAMES:
                self.note(f"camera animation cut to {MAX_ANIM_FRAMES:,} frames")
                f1 = f0 + MAX_ANIM_FRAMES - 1
            frames = np.arange(f0, f1 + 1)
            ts = frames / fps
            node = self.doc["nodes"][ni]
            base = _trs_matrix(node)
            if "matrix" in node:
                bt = base[:3, 3]
                br, bs = cv.rotation_part(base[:3, :3])
                bq = cv.mat_to_quat(br)
                bsc = np.linalg.norm(base[:3, :3], axis=0)
            else:
                bt = np.asarray(node.get("translation", [0, 0, 0]), dtype=np.float64)
                r = node.get("rotation", [0, 0, 0, 1])
                bq = np.array([r[3], r[0], r[1], r[2]], dtype=np.float64)
                bsc = np.asarray(node.get("scale", [1, 1, 1]), dtype=np.float64)
            T = np.tile(bt, (len(ts), 1))
            Q = np.tile(bq, (len(ts), 1))
            if "translation" in tracks:
                t, v, interp = tracks["translation"]
                T = _sample_lin(t, v[:, :3], ts, interp)
            if "rotation" in tracks:
                t, v, interp = tracks["rotation"]
                Q = _sample_quat(t, np.stack([v[:, 3], v[:, 0], v[:, 1], v[:, 2]], 1), ts, interp)
            pw = world.get(parent.get(ni), np.eye(4)) if parent.get(ni) is not None else np.eye(4)
            R = cv.quat_to_mats(Q) * bsc[None, None, :]
            M = np.tile(np.eye(4), (len(ts), 1, 1))
            M[:, :3, :3] = R
            M[:, :3, 3] = T
            M = C4_TO_C3D[None] @ pw[None] @ M
            rots = cv.rotation_parts(M[:, :3, :3])
            quats = cv.quat_continuous(cv.mat_to_quat(rots))
            lens = np.full(len(ts), obj.data.lens_mm, dtype=np.float64)
            if "yfov" in tracks:
                t, v, interp = tracks["yfov"]
                yf = _sample_lin(t, v[:, :1], ts, interp)[:, 0]
                cam = self.doc["cameras"][int(node["camera"])]
                asp = (cam.get("perspective") or {}).get("aspectRatio")
                lens = np.array([lens_from_yfov(y, asp, obj.data.sensor_mm) for y in yf])
            obj.data.anim = CameraAnim(positions=M[:, :3, 3], rotations=quats, lens_mm=lens,
                                       preset=str(extras.get("preset", "")) if isinstance(extras, dict) else "",
                                       params=dict(extras.get("params", {})) if isinstance(extras, dict) else {})
            obj.location = tuple(float(x) for x in M[0, :3, 3])
            obj.rotation = tuple(float(x) for x in matrix3_to_euler(rots[0]))
            self.anim_end = max(self.anim_end, f1)

    # ---- skeletons (chimera3d/rig.py)
    def rig_blobs(self, skinned: List[Tuple[int, Obj]], world: Dict[int, np.ndarray],
                  parent: Dict[int, Optional[int]]) -> None:
        """Keeps the skeletons of the skinned meshes this file gave (the ones that kept their influences): for each
        skin, its joints, their ancestors up to the scene root and their descendants (end bones, sockets); skins
        that meet under one scene root are one skeleton. Each goes into Scene.rigs as rig.py's glTF fragment: the
        nodes as the file has them (names verbatim; a node that only held a mesh, camera or light and has no kept
        child is left out), the skins with their inverse bind matrices, and every animation's translation, rotation
        and scale channels on those nodes (keys as float32; an animation with none is left out). Each mesh gets
        meta['rig'] {key, skin, inst 0, bones, animations, lost}; a skinned mesh it cannot keep stays static."""
        from .. import rig as RG
        nodes = self.doc.get("nodes", [])
        skins = self.doc.get("skins") or []
        partial = [o for _, o in skinned if o.kind == "mesh" and (o.data is None or o.data.joints is None)]
        static: List[Obj] = []
        by_skin: Dict[int, List[Obj]] = {}
        for ni, o in skinned:
            if o.kind == "mesh" and o.data is not None and o.data.joints is not None:
                by_skin.setdefault(int(nodes[ni]["skin"]), []).append(o)
        keep_of: Dict[int, set] = {}
        tops: Dict[int, set] = {}
        for s in list(by_skin):
            joints = skins[s].get("joints") if isinstance(skins[s], dict) else None
            if not isinstance(joints, list) or not joints or not all(isinstance(j, int) and j in world for j in joints):
                static += by_skin.pop(s)                    # (joints outside the scene the file shows: not kept)
                continue
            keep_of[s] = _skeleton_nodes(self.doc, [s])
            tops[s] = {n for n in keep_of[s] if parent.get(n) is None}
        groups: List[List[int]] = []                        # skins under one scene root: one skeleton
        for s in keep_of:
            hit = [g for g in groups if any(tops[s] & tops[t] for t in g)]
            merged = [s] + [t for g in hit for t in g]
            groups = [g for g in groups if g not in hit] + [sorted(merged)]
        keeps = [_skeleton_nodes(self.doc, g) for g in groups]
        lost = lost_animations(self.doc, set().union(*keeps) if keeps else set())
        stem = os.path.splitext(self.base)[0]
        kept_bones: List[int] = []                          # each kept skeleton's bones (its biggest skin)
        kept_clips: set = set()                             # the file's animations they keep (copies share them)
        kept_skins: List[int] = []
        for group, keep in zip(groups, keeps):
            blob, binary, srcs = self._rig_blob(group, keep, stem)
            rg = RG.read(blob, binary) if blob is not None else None
            key = None
            if rg is not None:
                base = cv.safe_name(stem, "rig")
                key, k = base, 2
                while key in self.sc.rigs:
                    key = f"{base}{k}"
                    k += 1
                self.sc.rigs[key] = (blob, binary)
            n_clips = len(rg.animations) if rg is not None else 0
            for pos, s in enumerate(group):
                for o in by_skin[s]:
                    if key is None:
                        static.append(o)
                        continue
                    o.meta["rig"] = {"key": key, "skin": pos, "inst": 0, "bones": len(skins[s]["joints"]),
                                     "animations": n_clips, "lost": lost}
            if key:
                kept_bones.append(max(len(skins[s]["joints"]) for s in group))
                kept_clips |= set(srcs)
                kept_skins += group
        for o in static:
            if o.kind == "mesh" and o.data is not None:
                o.data.joints = o.data.weights = None
        n_an = lost_animations(self.doc)                     # (all but camera moves: what a static mesh lost)
        for why, objs in (("its skin misses JOINTS_0/WEIGHTS_0 on some parts", partial),
                          ("its skeleton could not be read", static)):
            if objs:
                nb = max((int(o.meta["rig"].get("bones", 0)) for o in objs if isinstance(o.meta.get("rig"), dict)),
                         default=0)
                self.note(f"rigged, but {why}: a static mesh in its rest pose (its skeleton "
                          f"({nb} bone{'s' if nb != 1 else ''})"
                          + (f" and {n_an} animation{'s' if n_an != 1 else ''}" if n_an else "")
                          + f" {'are' if n_an else 'is'} not kept)")
        if kept_bones:
            self.note(_rig_note(kept_bones, len(kept_clips), lost))
        props = _riders(self.doc, kept_skins)
        if props:                                           # (each comes in as an object of its own, at rest)
            shown = [_rider_name(self.doc, n) for n in props[:3]]
            shown += [f"{len(props) - 3} more"] if len(props) > 3 else []
            shown = shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " and " + shown[-1]
            one = len(props) == 1
            self.note(f"{shown} {'hangs' if one else 'hang'} on its bones: {'it comes' if one else 'they come'} in on "
                      f"{'its' if one else 'their'} own, at rest (the skeleton's animations do not move "
                      f"{'it' if one else 'them'})")

    def _rig_blob(self, group: List[int], keep: set, stem: str) -> Tuple[Optional[bytes], bytes, List[int]]:
        """rig_blobs' fragment for one skeleton: (JSON bytes or None when it cannot be made, binary, the file's
        animations it keeps, by index)."""
        nodes = self.doc.get("nodes", [])
        skins = self.doc.get("skins") or []
        order = [i for i in _imported_nodes(self.doc) if i in keep]
        idx = {i: k for k, i in enumerate(order)}
        parts: List[bytes] = []
        accs: List[Dict[str, Any]] = []
        size = [0]
        made: Dict[Any, int] = {}

        def put(key: Any, arr: np.ndarray, typ: str, minmax: bool = False) -> int:
            if key in made:
                return made[key]
            a = np.ascontiguousarray(np.asarray(arr, dtype=np.float32).reshape(-1))
            entry: Dict[str, Any] = {"offset": size[0], "count": int(a.size // NCOMP[typ]), "type": typ}
            if minmax and a.size:
                entry["min"], entry["max"] = [float(a.min())], [float(a.max())]
            parts.append(a.tobytes())
            size[0] += a.nbytes
            accs.append(entry)
            made[key] = len(accs) - 1
            return made[key]

        out_nodes = []
        for i in order:
            nd = nodes[i]
            item: Dict[str, Any] = {}
            if isinstance(nd.get("name"), str):
                item["name"] = nd["name"]
            for k, n in (("matrix", 16), ("translation", 3), ("rotation", 4), ("scale", 3)):
                v = nd.get(k)
                if isinstance(v, list) and len(v) == n and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                                and math.isfinite(x) for x in v):
                    item[k] = [float(x) for x in v]
            if isinstance(nd.get("extras"), dict) and _small_json(nd["extras"]) is not None:
                item["extras"] = nd["extras"]
            ch = nd.get("children") if isinstance(nd.get("children"), list) else []
            ch = [idx[c] for c in ch if c in idx and c != i]
            if ch:
                item["children"] = ch
            out_nodes.append(item)
        has_parent = {c for it in out_nodes for c in it.get("children", [])}
        roots = [k for k in range(len(order)) if k not in has_parent]
        out_skins = []
        for s in group:
            sk = skins[s]
            joints = sk["joints"]
            if "inverseBindMatrices" in sk:
                try:
                    ib = np.asarray(self.accessor(sk["inverseBindMatrices"]), dtype=np.float64).reshape(-1, 16)
                except (C3DError, KeyError, IndexError, TypeError, ValueError):
                    return None, b"", []
            else:
                ib = np.tile(np.eye(4).reshape(1, 16), (len(joints), 1))
            if len(ib) != len(joints) or not np.isfinite(ib).all():
                return None, b"", []
            item = {"joints": [idx[j] for j in joints], "ibm": put(("ibm", s), ib, "MAT4")}
            if isinstance(sk.get("skeleton"), int) and sk["skeleton"] in idx:
                item["skeleton"] = idx[sk["skeleton"]]
            if isinstance(sk.get("name"), str):
                item["name"] = sk["name"]
            out_skins.append(item)
        clips, srcs = [], []
        anims = self.doc.get("animations") if isinstance(self.doc.get("animations"), list) else []
        for ai, an in enumerate(anims):
            if not isinstance(an, dict) or not isinstance(an.get("channels"), list):
                continue
            samplers = an.get("samplers") if isinstance(an.get("samplers"), list) else []
            out_s: List[Dict[str, Any]] = []
            s_of: Dict[Tuple[int, int], int] = {}
            out_c = []
            for ch in an["channels"]:
                tg = ch.get("target") if isinstance(ch, dict) else None
                if not isinstance(tg, dict) or tg.get("node") not in idx or \
                        tg.get("path") not in ("translation", "rotation", "scale"):
                    continue
                si = ch.get("sampler")
                nc = 4 if tg["path"] == "rotation" else 3
                if (si, nc) not in s_of:
                    try:
                        smp = samplers[si]
                        interp = smp.get("interpolation", "LINEAR")
                        tin = np.asarray(self.accessor(smp["input"]), dtype=np.float64).reshape(-1)
                        tout = np.asarray(self.accessor(smp["output"]), dtype=np.float64).reshape(-1)
                    except (C3DError, KeyError, IndexError, TypeError, ValueError, AttributeError):
                        self.note("a damaged animation channel was skipped")
                        continue
                    want = len(tin) * nc * (3 if interp == "CUBICSPLINE" else 1)
                    if interp not in ("LINEAR", "STEP", "CUBICSPLINE") or not len(tin) or tout.size != want or \
                            not (np.isfinite(tin).all() and np.isfinite(tout).all()):
                        self.note("a damaged animation channel was skipped")
                        continue
                    s_of[(si, nc)] = len(out_s)
                    out_s.append({"input": put(("in", smp["input"]), tin, "SCALAR", minmax=True),
                                  "output": put(("out", smp["output"], nc), tout, "VEC4" if nc == 4 else "VEC3"),
                                  "interpolation": interp})
                out_c.append({"sampler": s_of[(si, nc)], "target": {"node": idx[tg["node"]], "path": tg["path"]}})
            if out_c:
                clip: Dict[str, Any] = {"samplers": out_s, "channels": out_c}
                if isinstance(an.get("name"), str) and an["name"]:
                    clip["name"] = an["name"]
                clips.append(clip)
                srcs.append(ai)
        blob = {"version": 1, "source": self.base, "nodes": out_nodes, "roots": roots, "skins": out_skins,
                "animations": clips, "accessors": accs}
        try:
            js = json.dumps(blob, separators=(",", ":"), allow_nan=False).encode("utf-8")
        except (TypeError, ValueError):
            return None, b"", []
        return js, b"".join(parts), srcs
    # ---- names from the file
    def file_name(self, raw: Any) -> Optional[str]:
        """A node's own name as the writer gives it back; None for no name (or one over MAX_FILE_NAME characters).
        Chimera3D's older files (and the Mixxer profile's one node) put 'C3D_' before every node name: it is dropped
        again, except before a name Mixxer reserves, which our names never were after it ('C3D_CAM_hero' is a
        camera's own name). The files we write now say their names are as they are (asset.extras.c3d.names,
        NAMES_AS_IS): there a C3D_ belongs to the name (another tool's C3D_cat stays C3D_cat on every save)."""
        if not isinstance(raw, str) or not raw.strip() or len(raw) > MAX_FILE_NAME:
            return None
        asset = self.doc.get("asset") if isinstance(self.doc.get("asset"), dict) else {}
        c3 = asset["extras"].get("c3d") if isinstance(asset.get("extras"), dict) else None
        as_is = isinstance(c3, dict) and c3.get("names") == NAMES_AS_IS
        ours = str(asset.get("generator") or "").startswith("Chimera3D") and not as_is
        if ours and raw.startswith("C3D_") and len(raw) > 4 and not cv.is_reserved(raw[4:]):
            raw = raw[4:]
        return raw

    def _keep_file_name(self, o: Obj, ni: int) -> None:
        """The first object built from node ni keeps the node's own name in o.meta['name_in_file'] (io.load_file drops
        it where the scene's name is the same): written back by cv.export_names, so a game finds its parts by the
        names they had ('Wheel FL', not Wheel_FL; 'asset' after crate.glb opened as crate)."""
        if ni in self._named:
            return
        self._named.add(ni)
        raw = self.file_name(self.doc["nodes"][ni].get("name"))
        if raw is not None:
            o.meta["name_in_file"] = raw

    # ---- everything
    def build(self, name: Optional[str]) -> Scene:
        world, order, parent = self.world_matrices()
        nodes = self.doc.get("nodes", [])
        stem = os.path.splitext(self.base)[0]
        cam_nodes: Dict[int, Obj] = {}
        skinned_nodes = 0
        skinned: List[Tuple[int, Obj]] = []          # (node, object) of every skinned mesh: rig_blobs below
        for ni in order:
            node = nodes[ni]
            nname = node.get("name") or ""
            wm = world[ni]
            if "mesh" in node:
                try:
                    mesh_def = self.doc["meshes"][node["mesh"]]
                except (KeyError, IndexError, TypeError):
                    self.note("a node points to a missing mesh")
                    continue
                oname = cv.safe_name(nname or mesh_def.get("name") or stem, "mesh")
                skin = self._skin_matrices(node, world)
                skinned_nodes += skin is not None
                for o in self.build_mesh(node["mesh"], wm, skin, oname):
                    if skin is not None:
                        # what this file had (a static mesh keeps these counts: info and the agent's scene summary say
                        # the skeleton is gone; rig_blobs gives a mesh whose skeleton it keeps the rest)
                        o.meta["rig"] = {"bones": int(len(skin)), "animations": lost_animations(self.doc)}
                        skinned.append((ni, o))
                    self._keep_file_name(o, ni)
                    self.sc.add(o)
                if "EXT_mesh_gpu_instancing" in (node.get("extensions") or {}):
                    self.note("GPU instances (EXT_mesh_gpu_instancing) imported once")
            if "camera" in node:
                o = self.build_camera(int(node["camera"]), wm, cv.safe_name(nname or "camera", "camera"))
                if o is not None:
                    self._keep_file_name(o, ni)
                    self.sc.add(o)
                    cam_nodes[ni] = o
            lp = (node.get("extensions") or {}).get("KHR_lights_punctual")
            if lp is not None and "light" in lp:
                o = self.build_light(int(lp["light"]), wm, cv.safe_name(nname or "light", "light"))
                if o is not None:
                    self._keep_file_name(o, ni)
                    self.sc.add(o)
        self.anim_end = 0
        self.camera_anims(cam_nodes, world, parent)
        if self.anim_end:
            self.sc.frame_end = max(self.anim_end, self.sc.frame_start)
        if any(len(m.get("primitives", [])) and any("targets" in p for p in m["primitives"])
               for m in self.doc.get("meshes", [])):
            self.note("morph targets ignored (base shape kept)")
        if skinned_nodes:
            self.rig_blobs(skinned, world, parent)
        elif self.doc.get("animations") and not any(o.kind == "camera" and o.data.anim is not None
                                                    for o in self.sc.objects.values()):
            self.note("object animations ignored (first frame kept)")
        if self.notes:
            self.sc.meta["io_notes"] = list(self.notes)
        return self.sc


def _camera_extras(c3: dict, ni: int) -> dict:
    """Our preset/params of the camera at node ni from an animation's extras.c3d: the 'cameras' list of a
    shared animation (several moves in one), else the animation's own (one camera per animation)."""
    for cam in c3.get("cameras") or []:
        if isinstance(cam, dict) and cam.get("node") == ni:
            return cam
    return c3


def _sample_lin(t: np.ndarray, v: np.ndarray, ts: np.ndarray, interp: str) -> np.ndarray:
    if len(t) == 1:
        return np.tile(v[0], (len(ts), 1))
    if interp == "STEP":
        i = np.clip(np.searchsorted(t, ts, side="right") - 1, 0, len(t) - 1)
        return v[i]
    return np.stack([np.interp(ts, t, v[:, k]) for k in range(v.shape[1])], 1)


def _sample_quat(t: np.ndarray, q: np.ndarray, ts: np.ndarray, interp: str) -> np.ndarray:
    q = cv.quat_normalize(q)
    if len(t) == 1:
        return np.tile(q[0], (len(ts), 1))
    i = np.clip(np.searchsorted(t, ts, side="right") - 1, 0, len(t) - 2)
    if interp == "STEP":
        j = np.clip(np.searchsorted(t, ts, side="right") - 1, 0, len(t) - 1)
        return q[j]
    span = np.maximum(t[i + 1] - t[i], 1e-12)
    w = np.clip((ts - t[i]) / span, 0.0, 1.0)
    return cv.slerp(q[i], q[i + 1], w)


def read_gltf(path: str, name: Optional[str] = None, allow_blender: bool = True, **_) -> Scene:
    with open(path, "rb") as fh:
        data = fh.read()
    if not data:
        raise C3DError(f"{os.path.basename(path)} is empty")
    doc, binc = load_doc(data, path)
    comp = compression_used(doc)
    if comp:
        from .. import config
        bp = config.blender_path()
        base = os.path.basename(path)
        what = "Draco" if "draco" in comp else "meshopt"
        if not allow_blender or not bp:
            raise C3DError(f"{base} is {what}-compressed ({comp}); pure Python cannot decode it. "
                           f"Re-export it without compression, or set \"blender\" in chimera3d.json "
                           f"so Chimera3D can decode it with Blender")
        t0 = time.time()
        plain = blender_reexport(path, bp)
        doc, binc = load_doc(plain, path)
        if compression_used(doc):
            raise C3DError(f"{base}: Blender could not remove the {what} compression. Re-export it plain")
        r = _Reader(doc, binc, os.path.dirname(os.path.abspath(path)), path, file_bytes=len(plain))
        r.note(f"{what} decoded with Blender ({time.time() - t0:.1f}s)")
        return r.build(name)
    r = _Reader(doc, binc, os.path.dirname(os.path.abspath(path)), path, file_bytes=len(data))
    return r.build(name)


# ==========================================================================
# writing
# ==========================================================================

class _Builder:
    def __init__(self):
        self.bin = bytearray()
        self.doc: Dict[str, Any] = {"asset": {"version": "2.0", "generator": f"Chimera3D {__version__}"},
                                    "scene": 0, "scenes": [{"nodes": []}], "nodes": []}
        self.used: List[str] = []
        self.required: List[str] = []

    def use(self, ext: str, required: bool = False) -> None:
        """An extension the file uses; required=True also lists it in extensionsRequired (the file cannot be read
        without it, e.g. a WebP texture with no fallback image)."""
        if ext not in self.used:
            self.used.append(ext)
        if required and ext not in self.required:
            self.required.append(ext)

    def _list(self, key: str) -> list:
        return self.doc.setdefault(key, [])

    def view(self, blob: bytes, target: Optional[int] = None) -> int:
        self.bin += b"\x00" * ((-len(self.bin)) % 4)
        v: Dict[str, Any] = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(blob)}
        if target:
            v["target"] = target
        self.bin += blob
        views = self._list("bufferViews")
        views.append(v)
        return len(views) - 1

    def accessor(self, arr: np.ndarray, ct: int, typ: str, normalized: bool = False, minmax: bool = False,
                 target: Optional[int] = None) -> int:
        dt = np.dtype("<" + COMPONENT[ct])
        a = np.ascontiguousarray(np.asarray(arr).astype(dt, copy=False))
        nc = NCOMP[typ]
        a2 = a.reshape(len(a), nc) if nc > 1 else a.reshape(-1, 1)
        vi = self.view(a.tobytes(), target)
        acc: Dict[str, Any] = {"bufferView": vi, "componentType": ct, "count": int(len(a2)), "type": typ}
        if normalized:
            acc["normalized"] = True
        if minmax and len(a2):
            if ct == FLOAT:
                acc["min"] = [float(x) for x in a2.min(axis=0)]
                acc["max"] = [float(x) for x in a2.max(axis=0)]
            else:
                acc["min"] = [int(x) for x in a2.min(axis=0)]
                acc["max"] = [int(x) for x in a2.max(axis=0)]
        accs = self._list("accessors")
        accs.append(acc)
        return len(accs) - 1

    def add(self, key: str, item: dict) -> int:
        lst = self._list(key)
        lst.append(item)
        return len(lst) - 1

    def finish(self) -> Tuple[dict, bytes]:
        self.bin += b"\x00" * ((-len(self.bin)) % 4)
        if self.bin:
            self.doc["buffers"] = [{"byteLength": len(self.bin)}]
        if self.used:
            self.doc["extensionsUsed"] = list(self.used)
        if self.required:
            self.doc["extensionsRequired"] = list(self.required)
        return self.doc, bytes(self.bin)


def _fin(x, default: float = 0.0) -> float:
    """A finite float (NaN/inf/garbage -> default): glTF JSON must never contain NaN."""
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return v if math.isfinite(v) else float(default)


def _lens(x, default: float = 50.0) -> float:
    v = _fin(x, default)
    return v if v > 0 else float(default)


def _json_safe(x):
    if isinstance(x, float):
        return x if math.isfinite(x) else 0.0
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x


def _dumps(doc: dict, **kw) -> str:
    """Strict JSON (browsers and three.js reject NaN/Infinity tokens)."""
    try:
        return json.dumps(doc, allow_nan=False, **kw)
    except ValueError:
        return json.dumps(_json_safe(doc), allow_nan=False, **kw)


def glb_bytes(doc: dict, binc: bytes) -> bytes:
    js = _dumps(doc, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    js += b" " * ((-len(js)) % 4)
    binc = binc + b"\x00" * ((-len(binc)) % 4)
    total = 12 + 8 + len(js) + (8 + len(binc) if binc else 0)
    out = [struct.pack("<4sII", b"glTF", 2, total), struct.pack("<II", len(js), 0x4E4F534A), js]
    if binc:
        out += [struct.pack("<II", len(binc), 0x004E4942), binc]
    return b"".join(out)


def gltf_json_bytes(doc: dict, binc: bytes) -> bytes:
    d = dict(doc)
    if binc:
        d["buffers"] = [{"byteLength": len(binc),
                         "uri": "data:application/octet-stream;base64," + base64.b64encode(binc).decode("ascii")}]
    return _dumps(d, indent=1).encode("utf-8")


def _clean(a: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def _u8(c: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.nan_to_num(c) * 255.0), 0, 255).astype(np.uint8)


def u8_bands(c: np.ndarray, limit: float = 0.5) -> bool:
    """Would 8-bit COLOR_0 (glTF colours are LINEAR) visibly band these colours?  8 bits of linear
    light keep only a few levels in the darks (sRGB 0, 13, 22, 28 below 40): True when the mean error
    in sRGB is over `limit`/255, as for photo colours.  Blender keeps 8-bit sRGB, so normalized
    16-bit COLOR_0 lands within 0.5/255 of the colour."""
    c = np.asarray(c, dtype=np.float64).reshape(len(c), -1)[:, :3]
    if not c.size:
        return False
    c = c[::max(1, len(c) // 200000)]                       # (a sample is enough to decide)
    lin = np.clip(np.nan_to_num(c), 0.0, 1.0).astype(np.float32)
    err = np.abs(linear_to_srgb(np.round(lin * 255.0) / 255.0) - linear_to_srgb(lin))
    return float(err.mean()) * 255.0 > limit


class _Writer:
    def __init__(self, scene: Scene, target: str = "blender", normals: Optional[bool] = None,
                 colors: str = "auto", khr_splats: bool = False, profile: Optional[str] = None):
        self.sc, self.target, self.normals, self.colors = scene, target, normals, colors
        self.khr_splats, self.profile = khr_splats, profile
        self.b = _Builder()
        self._mat: Dict[str, int] = {}
        self._tex: Dict[str, Optional[int]] = {}             # (None: left out, noted once)
        self._anim: Optional[Dict[str, Any]] = None          # the one glTF animation all camera moves share
        self._rig_clips: Dict[Tuple[str, int], Tuple[Any, List[int]]] = {}   # (rig, clip) -> (rig, copies' 1st nodes)
        self._rig_accs: Dict[Tuple[str, int], int] = {}      # (rig, its accessor) -> the file's accessor
        self.names: Dict[str, str] = {}                      # object -> node name (build_gltf: cv.export_names)
        self.info: Dict[str, Any] = {"verts": 0, "tris": 0, "points": 0, "splats": 0, "cameras": 0,
                                     "lights": 0, "objects": 0, "notes": []}

    def node(self, item: dict) -> int:
        ni = self.b.add("nodes", item)
        self.b.doc["scenes"][0]["nodes"].append(ni)
        return ni

    def _obj_name(self, o: Obj) -> str:
        """The name o's node (and its mesh, camera or light) gets: build_gltf's names map (the name it had in its
        file, cv.export_names), else its own name (cv.export_name). A skinned mesh's node is named so too, and a
        skeleton root this writer adds takes that name + '_rig'."""
        return self.names.get(o.name) or cv.export_name(o.name)

    # ---- skeletons (chimera3d/rig.py)
    def rig_groups(self, items: List[Tuple[Obj, Mesh]]) -> set:
        """Writes the meshes whose skeleton is kept (rig.plan), each copy of a skeleton with its nodes, skins and
        meshes (their clips wait for flush_rigs). -> ids of the objects written so; the rest take the static path
        (a group that cannot keep its skeleton too, with a note)."""
        from .. import rig as RG
        done: set = set()
        for grp in RG.plan(self.sc, [o for o, _ in items]):
            if grp.why:
                self.info.setdefault("rig_notes", []).append(RG.static_note(grp))
                continue
            self._write_rig(grp, RG)
            done.update(id(o) for o in grp.objs)
        return done

    def _write_rig(self, grp: Any, RG: Any) -> None:
        rg, R = grp.rig, grp.R
        nodes = self.b.doc["nodes"]
        base = len(nodes)
        for nd in rg.nodes:                           # the skeleton as its file had it (names verbatim)
            item = {k: v for k, v in nd.items()
                    if k in ("name", "matrix", "translation", "rotation", "scale", "extras")}
            if nd.get("children"):
                item["children"] = [base + c for c in nd["children"]]
            self.b.add("nodes", item)
        fold = rg.foldable_root()
        put = RG.trs_of(R @ RG.node_matrix(rg.nodes[fold])) if fold is not None else None
        if put is not None:                           # the transform on the skeleton's own root ('Armature')
            node = nodes[base + fold]
            node.pop("matrix", None)
            node["translation"], node["rotation"], node["scale"] = put
            self.b.doc["scenes"][0]["nodes"].append(base + fold)
        elif np.allclose(R, np.eye(4), atol=1e-12):
            self.b.doc["scenes"][0]["nodes"].extend(base + r for r in rg.roots)
        else:
            t, q, s = RG.trs_of(R)
            self.node({"name": self._obj_name(grp.objs[0]) + "_rig", "translation": t, "rotation": q, "scale": s,
                       "children": [base + r for r in rg.roots]})
        skin_of = {}
        for s in grp.skins:
            sk = rg.skins[s]
            item = {"joints": [base + j for j in sk["joints"]], "inverseBindMatrices": self._rig_acc(grp.key, rg,
                                                                                                    sk["ibm"])}
            if "skeleton" in sk:
                item["skeleton"] = base + sk["skeleton"]
            if sk.get("name"):
                item["name"] = sk["name"]
            skin_of[s] = self.b.add("skins", item)
        flat = 0
        for o in grp.objs:
            s = int(self.sc.rig_of(o).get("skin", 0))
            tmp, n_flat = RG.bind_mesh(self.sc, o, rg, R, s)
            flat += n_flat
            n_meshes = len(self.b.doc.get("meshes", []))
            self.mesh_node(o, tmp, name=self._obj_name(o))
            if len(self.b.doc.get("meshes", [])) == n_meshes:
                continue
            j, w = RG.pack(o.data.joints, o.data.weights, len(rg.skins[s]["joints"]))
            ja = self.b.accessor(j, UBYTE if j.dtype == np.uint8 else USHORT, "VEC4", target=ARRAY_BUFFER)
            wa = self.b.accessor(w, FLOAT, "VEC4", target=ARRAY_BUFFER)
            for p in self.b.doc["meshes"][-1]["primitives"]:
                p["attributes"]["JOINTS_0"], p["attributes"]["WEIGHTS_0"] = ja, wa
            nodes[-1]["skin"] = skin_of[s]
        if flat:
            self.info.setdefault("rig_notes", []).append(
                f"{flat:,} vertices of {grp.objs[0].name} sit on bones of no size: written where they stand")
        for ai in range(len(rg.animations)):
            self._rig_clips.setdefault((grp.key, ai), (rg, []))[1].append(base)
        self.info["skeletons"] = self.info.get("skeletons", 0) + 1
        self.info["bones"] = max([self.info.get("bones", 0)] + [len(rg.skins[s]["joints"]) for s in grp.skins])
        self.info.setdefault("skeleton_bones", []).append(max(len(rg.skins[s]["joints"]) for s in grp.skins))

    def _rig_acc(self, key: str, rg: Any, ai: int) -> int:
        """A kept skeleton's accessor in this file (written once: its copies and clips share it)."""
        if (key, ai) not in self._rig_accs:
            a = rg.accessors[ai]
            acc: Dict[str, Any] = {"bufferView": self.b.view(rg.data(ai)), "componentType": FLOAT,
                                   "count": int(a["count"]), "type": a["type"]}
            if a["type"] == "SCALAR" and a["count"]:          # (an animation's times: glTF wants their range)
                v = rg.array(ai)
                acc["min"], acc["max"] = [float(v.min())], [float(v.max())]
            self._rig_accs[(key, ai)] = self.b.add("accessors", acc)
        return self._rig_accs[(key, ai)]

    def flush_rigs(self) -> None:
        """The kept skeletons' clips, after the cameras' move (Blender plays only a file's first animation): one glTF
        animation per clip, moving every copy of its skeleton (and the copies of that clip in other rigs the reader
        split one animation into: rig.clip_sets)."""
        from .. import rig as RG
        sets = RG.clip_sets([(key, rg, ai) for (key, ai), (rg, _) in self._rig_clips.items()])
        for members in sets:
            key, rg, ai = members[0]
            an = rg.animations[ai]
            item: Dict[str, Any] = {
                "samplers": [{"input": self._rig_acc(key, rg, s["input"]),
                              "output": self._rig_acc(key, rg, s["output"]),
                              "interpolation": s.get("interpolation", "LINEAR")} for s in an["samplers"]],
                "channels": [{"sampler": c["sampler"], "target": {"node": b + c["target"]["node"],
                                                                  "path": c["target"]["path"]}}
                             for k, r, i in members for b in self._rig_clips[(k, i)][1]
                             for c in r.animations[i]["channels"]]}
            if an.get("name"):
                item["name"] = an["name"]
            self.b.add("animations", item)
        self.info["clips"] = self.info.get("clips", 0) + len(sets)
        self._rig_clips = {}

    # ---- materials
    def texture(self, key: str) -> Optional[int]:
        """The glTF texture of scene image `key`, written with its own bytes (Scene.images are never edited in place,
        so they are the file's own): PNG and JPEG as core images, WebP through EXT_texture_webp (required: no
        fallback image is written). The bytes decide the type, not the mime the scene says. Any other type (GIF, BMP
        from an OBJ or a .c3d) is written as PNG, and an image nothing can read is left out, each with a note (once:
        an image several materials share is one texture). None when it is left out."""
        if key in self._tex:
            return self._tex[key]
        from .obj import _sniff_mime, _to_png
        blob = self.sc.images[key][0]
        mime = _sniff_mime(blob)
        if mime is None:
            blob = _to_png(blob)
            if blob is None:
                self.info["notes"].append(f"texture {key} could not be read: left out")
                self._tex[key] = None
                return None
            mime = "image/png"
            self.info["notes"].append(f"texture {key} written as PNG")
        vi = self.b.view(blob)
        ii = self.b.add("images", {"bufferView": vi, "mimeType": mime, "name": cv.safe_name(key, "texture")})
        if "samplers" not in self.b.doc:
            self.b.add("samplers", {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})
        if mime == "image/webp":
            ti = self.b.add("textures", {"sampler": 0, "extensions": {"EXT_texture_webp": {"source": ii}}})
            self.b.use("EXT_texture_webp", required=True)
        else:
            ti = self.b.add("textures", {"source": ii, "sampler": 0})
        self._tex[key] = ti
        self.info["textures"] = sum(1 for t in self._tex.values() if t is not None)
        return ti

    def material(self, name: str) -> int:
        if name in self._mat:
            return self._mat[name]
        mat = self.sc.materials.get(name) or Material(name=name)
        rgba = (list(mat.color) + [1.0] * 4)[:4]
        col = [min(max(_fin(x, d), 0.0), 1.0) for x, d in zip(rgba, (0.8, 0.8, 0.8, 1.0))]
        pbr: Dict[str, Any] = {"baseColorFactor": col,
                               "metallicFactor": min(max(_fin(mat.metallic, 0.0), 0.0), 1.0),
                               "roughnessFactor": min(max(_fin(mat.roughness, 0.5), 0.0), 1.0)}
        if mat.texture and mat.texture in self.sc.images:
            ti = self.texture(mat.texture)
            if ti is not None:
                pbr["baseColorTexture"] = {"index": ti}
        m: Dict[str, Any] = {"name": cv.safe_name(name, "material"), "pbrMetallicRoughness": pbr,
                             "doubleSided": bool(mat.double_sided)}
        ext: Dict[str, Any] = {}
        em = np.clip(_clean(np.asarray(mat.emission, dtype=np.float64).reshape(-1)[:3]), 0, None) * \
            max(_fin(mat.emission_strength, 0.0), 0.0)
        em = np.where(np.isfinite(em), em, 0.0)
        mx = float(em.max()) if em.size else 0.0
        if mx > 0:
            if mx <= 1.0:
                m["emissiveFactor"] = [float(x) for x in em]
            else:
                m["emissiveFactor"] = [float(x) for x in em / mx]
                ext["KHR_materials_emissive_strength"] = {"emissiveStrength": mx}
        meta = mat.meta if isinstance(getattr(mat, "meta", None), dict) else {}
        mode = str(meta.get("alpha_mode") or "").upper()
        if mode == "MASK":                    # the texture's alpha cuts (kept from the file it came from)
            m["alphaMode"] = "MASK"
            m["alphaCutoff"] = min(max(_fin(meta.get("alpha_cutoff", 0.5), 0.5), 0.0), 1.0)
        elif col[3] < 0.999 or mode == "BLEND":
            m["alphaMode"] = "BLEND"
        if mat.preset == "unlit":
            ext["KHR_materials_unlit"] = {}
        elif mat.preset == "glass":
            ext["KHR_materials_transmission"] = {"transmissionFactor": 1.0}
        for e in ext:
            self.b.use(e)
        if ext:
            m["extensions"] = ext
        c3: Dict[str, Any] = {"preset": mat.preset, "use_vertex_colors": bool(mat.use_vertex_colors)}
        own = {k: v for k, v in meta.items() if k not in ("alpha_mode", "alpha_cutoff", "extras")}
        own = _small_json(_scene_jsonable(own)) if own else None
        if own:
            c3["meta"] = own
        extras: Dict[str, Any] = {}
        user = meta.get("extras")
        if isinstance(user, dict):
            user = _small_json(_scene_jsonable(user))
            if isinstance(user, dict):
                extras.update({k: v for k, v in user.items() if k != "c3d"})
        extras["c3d"] = c3
        m["extras"] = extras
        mi = self.b.add("materials", m)
        self._mat[name] = mi
        return mi

    def wants_vertex_colors(self, o: Obj, slot: int) -> bool:
        """Does the primitive of material slot `slot` carry COLOR_0?  Not when its material ignores
        vertex colours (use_vertex_colors=False: its texture or colour replaces them): every viewer
        multiplies COLOR_0 into the base colour, so a photo mesh would come out too dark.  The mixxer
        profile always keeps them (its colours are baked, it has no texture)."""
        if self.profile == "mixxer" or not o.materials:
            return True
        mat = self.sc.materials.get(o.materials[min(max(int(slot), 0), len(o.materials) - 1)])
        return mat is None or bool(getattr(mat, "use_vertex_colors", True))

    # ---- geometry
    def _colors(self, c: np.ndarray, attrs: dict, surface: bool = True) -> None:
        """COLOR_0 for a primitive.  'auto': 16-bit for colours that 8 bits of linear light would band (photo
        colours: Blender and Mixxer keep 8-bit sRGB, so 16-bit lands within 0.5/255), surfaces and point
        clouds alike (splat-gen ships points as GLB and Chimera Splat imports them: a night photo's points
        kept 8-9 levels a channel at 8 bits; three.js reads normalized ushort too), else 8-bit."""
        c = np.asarray(c, dtype=np.float64)
        if c.shape[1] == 3:
            c = np.concatenate([c, np.ones((len(c), 1))], axis=1)
        enc = self.colors
        if enc not in ("float", "unorm16", "unorm8"):          # 'auto'
            enc = "unorm16" if u8_bands(c) else "unorm8"
        self.info["colors"] = enc
        if enc == "float":
            attrs["COLOR_0"] = self.b.accessor(np.clip(_clean(c), 0, None).astype(np.float32), FLOAT, "VEC4",
                                               target=ARRAY_BUFFER)
        elif enc == "unorm16":
            attrs["COLOR_0"] = self.b.accessor(np.clip(np.round(np.clip(_clean(c), 0, 1) * 65535), 0, 65535)
                                               .astype(np.uint16), USHORT, "VEC4", normalized=True, target=ARRAY_BUFFER)
        else:
            attrs["COLOR_0"] = self.b.accessor(_u8(np.clip(c, 0, 1)), UBYTE, "VEC4", normalized=True,
                                               target=ARRAY_BUFFER)

    def mesh_node(self, o: Obj, m: Mesh, name: Optional[str] = None, force_material: Optional[int] = None) -> None:
        if m.n_verts == 0:
            self.info["notes"].append(f"{o.name} is empty (skipped)")
            return
        pos = (_clean(m.positions) @ cv.C3D_TO_GLTF.T).astype(np.float32)
        attrs: Dict[str, int] = {"POSITION": self.b.accessor(pos, FLOAT, "VEC3", minmax=True, target=ARRAY_BUFFER)}
        want_n = (m.smooth if self.normals is None else bool(self.normals)) and m.n_faces > 0 \
            and self.profile != "mixxer"
        if want_n:
            nrm = m.normals if m.normals is not None and len(m.normals) == m.n_verts else m.vertex_normals()
            nrm = _clean(nrm) @ cv.C3D_TO_GLTF.T
            ln = np.linalg.norm(nrm, axis=1, keepdims=True)
            nrm = np.where(ln > 1e-9, nrm / np.where(ln > 1e-9, ln, 1.0), np.array([0.0, 1.0, 0.0]))
            attrs["NORMAL"] = self.b.accessor(nrm.astype(np.float32), FLOAT, "VEC3", target=ARRAY_BUFFER)
        has_col = m.colors is not None and len(m.colors) == m.n_verts
        nmats = len(o.materials)
        if m.n_faces:
            fm = m.face_materials if m.face_materials is not None and len(m.face_materials) == m.n_faces \
                else np.zeros(m.n_faces, np.int32)
            slots = np.clip(fm, 0, max(nmats - 1, 0)) if nmats else np.zeros(m.n_faces, np.int32)
            used_slots = [int(s) for s in np.unique(slots)] if nmats else [0]
            vc = {s: force_material is not None or self.wants_vertex_colors(o, s) for s in used_slots}
        else:
            slots, used_slots, vc = None, [], {}
        col_attrs = dict(attrs)          # the same accessors plus COLOR_0, for primitives that use it
        if has_col and (m.n_faces == 0 or any(vc.values())):
            self._colors(m.colors, col_attrs, surface=m.n_faces > 0)
        if m.uvs is not None and len(m.uvs) == m.n_verts and self.profile != "mixxer":
            uv = _clean(m.uvs)
            ti = self.b.accessor(np.stack([uv[:, 0], 1.0 - uv[:, 1]], 1).astype(np.float32),
                                 FLOAT, "VEC2", target=ARRAY_BUFFER)
            attrs["TEXCOORD_0"] = col_attrs["TEXCOORD_0"] = ti
        prims: List[dict] = []
        if m.n_faces == 0:
            prims.append({"attributes": col_attrs, "mode": 0})
            self.info["points"] += m.n_verts
        else:
            ct = USHORT if m.n_verts <= 65535 else UINT
            for s in used_slots:
                f = m.faces[slots == s] if nmats else m.faces
                idx = self.b.accessor(f.reshape(-1).astype(np.uint16 if ct == USHORT else np.uint32), ct,
                                      "SCALAR", target=ELEMENT_ARRAY_BUFFER)
                p: Dict[str, Any] = {"attributes": col_attrs if vc.get(s, True) else dict(attrs),
                                     "indices": idx, "mode": 4}
                if has_col and not vc.get(s, True):
                    self.info["vc_dropped"] = self.info.get("vc_dropped", 0) + 1
                if force_material is not None:
                    p["material"] = force_material
                elif nmats:
                    p["material"] = self.material(o.materials[int(s)])
                prims.append(p)
            self.info["tris"] += m.n_faces
            self.info["index_type"] = "uint16" if ct == USHORT else "uint32"
            self.info["meshes"] = self.info.get("meshes", 0) + 1
        self.info["verts"] += m.n_verts
        nm = name or self._obj_name(o)
        mi = self.b.add("meshes", {"name": nm, "primitives": prims})
        self.node({"name": nm, "mesh": mi})
        self.info["objects"] += 1

    def points_node(self, o: Obj, p: Points) -> None:
        if p.n_points == 0:
            return
        pos = (_clean(p.positions) @ cv.C3D_TO_GLTF.T).astype(np.float32)
        attrs = {"POSITION": self.b.accessor(pos, FLOAT, "VEC3", minmax=True, target=ARRAY_BUFFER)}
        want_n = self.target != "web" if self.normals is None else bool(self.normals)
        if want_n and p.normals is not None and len(p.normals) == p.n_points:
            nrm = _clean(p.normals) @ cv.C3D_TO_GLTF.T
            ln = np.linalg.norm(nrm, axis=1, keepdims=True)
            nrm = np.where(ln > 1e-9, nrm / np.where(ln > 1e-9, ln, 1.0), np.array([0.0, 1.0, 0.0]))
            attrs["NORMAL"] = self.b.accessor(nrm.astype(np.float32), FLOAT, "VEC3", target=ARRAY_BUFFER)
        if p.colors is not None and len(p.colors) == p.n_points:
            self._colors(p.colors, attrs, surface=False)
        if p.radii is not None and len(p.radii) == p.n_points:
            # per-point radii (world: the points are baked) in an application attribute (glTF: '_' prefix)
            from .ply import point_radii
            attrs[RADIUS] = self.b.accessor(point_radii(p), FLOAT, "SCALAR", target=ARRAY_BUFFER)
        nm = self._obj_name(o)
        mi = self.b.add("meshes", {"name": nm, "primitives": [{"attributes": attrs, "mode": 0}],
                                   "extras": {"c3d": {"kind": "points", "point_size": _fin(p.point_size, 0.01)}}})
        self.node({"name": nm, "mesh": mi})
        self.info["points"] += p.n_points
        self.info["objects"] += 1

    def splats_node(self, o: Obj, s: Splats) -> None:
        if s.n_splats == 0:
            return
        pts = cv.splats_to_points(s, alpha_from_opacity=True)
        pos = (_clean(s.positions) @ cv.C3D_TO_GLTF.T).astype(np.float32)
        attrs: Dict[str, int] = {"POSITION": self.b.accessor(pos, FLOAT, "VEC3", minmax=True, target=ARRAY_BUFFER)}
        self._colors(pts.colors, attrs, surface=False)
        prim: Dict[str, Any] = {"attributes": attrs, "mode": 0}
        if self.khr_splats:
            g = cv.rotate_splats(s, cv.C3D_TO_GLTF)
            q = cv.quat_normalize(g.rotations)
            attrs[f"{GS}:ROTATION"] = self.b.accessor(np.stack([q[:, 1], q[:, 2], q[:, 3], q[:, 0]], 1)
                                                      .astype(np.float32), FLOAT, "VEC4", target=ARRAY_BUFFER)
            attrs[f"{GS}:SCALE"] = self.b.accessor(np.abs(g.scales).astype(np.float32), FLOAT, "VEC3",
                                                   target=ARRAY_BUFFER)
            attrs[f"{GS}:OPACITY"] = self.b.accessor(np.clip(g.opacities, 0, 1).astype(np.float32), FLOAT,
                                                     "SCALAR", target=ARRAY_BUFFER)
            attrs[f"{GS}:SH_DEGREE_0_COEF_0"] = self.b.accessor(
                ((np.clip(g.colors, 0, 1) - 0.5) / cv.SH_C0).astype(np.float32), FLOAT, "VEC3", target=ARRAY_BUFFER)
            if g.sh_rest is not None and g.sh_rest.ndim == 3 and g.sh_rest.shape[1] in (3, 8, 15):
                k0 = 0
                for l, cnt in ((1, 3), (2, 5), (3, 7)):
                    if k0 + cnt > g.sh_rest.shape[1]:
                        break
                    for i in range(cnt):
                        attrs[f"{GS}:SH_DEGREE_{l}_COEF_{i}"] = self.b.accessor(
                            g.sh_rest[:, k0 + i, :].astype(np.float32), FLOAT, "VEC3", target=ARRAY_BUFFER)
                    k0 += cnt
            prim["extensions"] = {GS: {"kernel": "ellipse", "colorSpace": "srgb_rec709_display"}}
            self.b.use(GS)
        nm = self._obj_name(o)
        mi = self.b.add("meshes", {"name": nm, "primitives": [prim], "extras": {"c3d": {"kind": "splats"}}})
        self.node({"name": nm, "mesh": mi})
        self.info["splats"] += s.n_splats
        self.info["objects"] += 1

    # ---- cameras / lights / animation
    def _pose(self, o: Obj) -> Tuple[List[float], List[float]]:
        m = self.sc.world_matrix(o)
        if not np.isfinite(m).all():          # NaN location/rotation: write a valid node, not NaN JSON
            m = np.where(np.isfinite(m), m, np.eye(4))
        r, _ = cv.rotation_part(m[:3, :3])
        rg = cv.C3D_TO_GLTF @ r
        q = cv.mat_to_quat(rg)
        t = cv.C3D_TO_GLTF @ m[:3, 3]
        return [float(x) for x in t], [float(q[1]), float(q[2]), float(q[3]), float(q[0])]

    def camera_node(self, o: Obj, aspect: float) -> None:
        c: Camera = o.data
        t, q = self._pose(o)
        lens, sensor = _lens(c.lens_mm), _lens(c.sensor_mm, 36.0)
        znear = max(_fin(c.clip_start, 0.05), 1e-4)
        zfar = max(_fin(c.clip_end, 500.0), znear + 1e-3)
        cam = {"type": "perspective", "name": self._obj_name(o),
               "perspective": {"yfov": yfov_from_lens(lens, aspect, sensor), "aspectRatio": aspect,
                               "znear": znear, "zfar": zfar},
               "extras": {"c3d": {"lens_mm": lens, "sensor_mm": sensor}}}
        ci = self.b.add("cameras", cam)
        ni = self.node({"name": self._obj_name(o), "camera": ci, "translation": t, "rotation": q})
        self.info["cameras"] += 1
        if c.anim is not None and c.anim.n_frames > 0:
            self.camera_anim(o, ni, ci, aspect)

    def camera_anim(self, o: Obj, ni: int, ci: int, aspect: float) -> None:
        a: CameraAnim = o.data.anim
        n = a.n_frames
        fps = float(self.sc.fps or 24)
        f0 = int(self.sc.frame_start)
        frames = f0 + np.arange(n, dtype=np.float64)
        # CameraAnim is world space (scene.py); camera nodes are written as root nodes
        R = cv.quat_to_mats(a.rotations)
        Rg = cv.C3D_TO_GLTF[None] @ R
        Pg = _clean(a.positions) @ cv.C3D_TO_GLTF.T
        Q = cv.mat_to_quat(Rg)
        lens = np.asarray(a.lens_mm, dtype=np.float64).reshape(-1)
        if len(lens) != n:
            lens = np.resize(lens if len(lens) else np.array([o.data.lens_mm], np.float64), n)
        lens = np.where(np.isfinite(lens) & (lens > 0), lens, _lens(o.data.lens_mm))
        sensor = _lens(o.data.sensor_mm, 36.0)
        times = frames / fps
        # cuts (scene frame numbers): no blending across a cut.  Two keys just before the cut frame c:
        # the old pose held until c - 0.25 - eps, the new pose from c - 0.25.  With motion blur
        # (shutter 0.5, centred: frame F samples F +- 0.25, as Mixxer renders) no frame mixes two set-ups.
        cuts = cv.anim_cut_indices(a, f0)           # anim frame indices (params frame_start aware)
        if cuts:
            sw = np.array([times[k] - 0.25 / fps for k in cuts])
            eps = 0.02 / fps
            ins_t = np.concatenate([sw - eps, sw])
            src = np.array([k - 1 for k in cuts] + cuts)
            order = np.argsort(np.concatenate([times, ins_t]), kind="stable")
            times = np.concatenate([times, ins_t])[order]
            Pg = np.concatenate([Pg, Pg[src]])[order]
            Q = np.concatenate([Q, Q[src]])[order]
            lens = np.concatenate([lens, lens[src]])[order]
        Q = cv.quat_continuous(Q)
        tin = self.b.accessor(times.astype(np.float32), FLOAT, "SCALAR", minmax=True)
        tout = self.b.accessor(Pg.astype(np.float32), FLOAT, "VEC3")
        rout = self.b.accessor(np.stack([Q[:, 1], Q[:, 2], Q[:, 3], Q[:, 0]], 1).astype(np.float32), FLOAT, "VEC4")
        # every camera's channels go in ONE glTF animation: Blender's importer plays only the first
        # animation of a file (the others become muted NLA tracks), so a second moving camera stood still
        an = self._anim
        if an is None:
            an = self._anim = {"name": self._obj_name(o), "samplers": [], "channels": [],
                               "extras": {"c3d": {"fps": fps, "frame_start": f0, "cameras": []}}}
            self.b.add("animations", an)
        else:
            an["name"] = "cameras"
        samplers, channels = an["samplers"], an["channels"]
        s0 = len(samplers)
        samplers += [{"input": tin, "output": tout, "interpolation": "LINEAR"},
                     {"input": tin, "output": rout, "interpolation": "LINEAR"}]
        channels += [{"sampler": s0, "target": {"node": ni, "path": "translation"}},
                     {"sampler": s0 + 1, "target": {"node": ni, "path": "rotation"}}]
        if float(lens.max() - lens.min()) > 1e-3 and self.target == "blender":
            yf = np.array([yfov_from_lens(x, aspect, sensor) for x in lens], dtype=np.float32)
            fout = self.b.accessor(yf, FLOAT, "SCALAR")
            samplers.append({"input": tin, "output": fout, "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers) - 1, "target": {"path": "pointer", "extensions": {
                "KHR_animation_pointer": {"pointer": f"/cameras/{ci}/perspective/yfov"}}}})
            self.b.use("KHR_animation_pointer")
        elif float(lens.max() - lens.min()) > 1e-3:
            self.info["notes"].append("lens animation kept only for --target blender")
        c3 = an["extras"]["c3d"]
        mine = {"preset": a.preset, "params": json.loads(json.dumps(a.params, default=_jsonable))}
        if not c3["cameras"]:
            c3.update(mine)                    # (one camera: the file reads as it always did)
        c3["cameras"].append(dict(node=ni, name=self._obj_name(o), **mine))
        self.info["anim_keys"] = self.info.get("anim_keys", 0) + int(len(times))

    def light_node(self, o: Obj) -> None:
        lt: Light = o.data
        col = [min(max(_fin(x, 1.0), 0.0), 1.0) for x in (list(lt.color) + [1.0] * 3)[:3]]
        item: Dict[str, Any] = {"name": self._obj_name(o), "color": col}
        p = max(_fin(lt.power, 0.0), 0.0)
        angle, blend_in = _fin(lt.spot_angle, 45.0), _fin(lt.spot_blend, 0.15)
        if lt.kind == "sun":
            item.update(type="directional", intensity=p * WATTS_TO_LUMENS)
        elif lt.kind == "spot":
            outer = min(max(math.radians(angle) / 2.0, 1e-3), math.pi / 2)
            blend = min(max(blend_in, 1e-3), 1.0)
            item.update(type="spot", intensity=p / (4 * math.pi) * WATTS_TO_LUMENS,
                        spot={"innerConeAngle": outer * (1.0 - blend), "outerConeAngle": outer})
        elif lt.kind == "area":
            # a Lambertian emitter of power P has on-axis intensity P/pi: a hemisphere spot with the same peak
            item.update(type="spot", intensity=p / math.pi * WATTS_TO_LUMENS,
                        spot={"innerConeAngle": 0.0, "outerConeAngle": math.pi / 2})
        else:
            item.update(type="point", intensity=p / (4 * math.pi) * WATTS_TO_LUMENS)
        item["extras"] = {"c3d": {"kind": lt.kind, "power": p, "size": max(_fin(lt.size, 0.25), 0.0),
                                  "spot_angle": angle, "spot_blend": blend_in}}
        lights = self.b.doc.setdefault("extensions", {}).setdefault("KHR_lights_punctual", {"lights": []})["lights"]
        lights.append(item)
        self.b.use("KHR_lights_punctual")
        t, q = self._pose(o)
        self.node({"name": self._obj_name(o), "translation": t, "rotation": q,
                   "extensions": {"KHR_lights_punctual": {"light": len(lights) - 1}}})
        self.info["lights"] += 1


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return str(x)


def build_gltf(scene: Scene, objs: List[Obj], target: str = "blender", normals: Optional[bool] = None,
               colors: str = "auto", khr_splats: bool = False, profile: Optional[str] = None,
               mixxer_name: Optional[str] = None) -> Tuple[dict, bytes, Dict]:
    w = _Writer(scene, target=target, normals=normals, colors=colors, khr_splats=khr_splats, profile=profile)
    g = cv.gather(scene, objs)
    if not any(g[k] for k in ("mesh", "points", "splats", "camera", "light")):
        raise C3DError("nothing to write: no mesh, points, splats, camera or light selected")
    if profile == "mixxer":
        nm = cv.node_name(mixxer_name or "model")
        mi = w.b.add("materials", {"name": nm, "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                                         "metallicFactor": 0.0, "roughnessFactor": 1.0},
                                   "doubleSided": True})
        for o, m in g["mesh"]:
            w.mesh_node(o, m, name=nm, force_material=mi)
    else:
        w.names = _node_names(g)
        w.b.doc["asset"]["extras"] = {"c3d": {"names": NAMES_AS_IS}}    # (read back as they are: _Reader.file_name)
        rigged = w.rig_groups(g["mesh"])              # (meshes with a kept skeleton: written with it, rig.py)
        for o, m in g["mesh"]:
            if id(o) not in rigged:
                w.mesh_node(o, m)
        for o, p in g["points"]:
            w.points_node(o, p)
        for o, s in g["splats"]:
            w.splats_node(o, s)
        aspect = scene_aspect(scene)
        cams = sorted(g["camera"], key=lambda o: o.name != scene.active_camera)
        for o in cams:
            w.camera_node(o, aspect)
        for o in g["light"]:
            w.light_node(o)
        w.flush_rigs()
    doc, binc = w.b.finish()
    renamed = _renamed(w)
    if renamed:
        w.info["names"] = renamed
    return doc, binc, w.info


def _node_names(g: Dict[str, list]) -> Dict[str, str]:
    """cv.export_names for the objects one file gets (cv.gather's groups: (obj, data) pairs, cameras, lights)."""
    return cv.export_names([x[0] if isinstance(x, tuple) else x
                            for k in ("mesh", "points", "splats", "camera", "light") for x in g[k]])


def _renamed(w: _Writer) -> Dict[str, str]:
    """{object: its node's name} for the written nodes not called what their object is (a name from its file, or
    'c3d_' before a name Mixxer reserves): info['names'], export's data['names']."""
    written = {n.get("name") for n in w.b.doc.get("nodes", [])
               if isinstance(n, dict) and isinstance(n.get("name"), str)}       # (a hand-edited list: never a name)
    return {k: v for k, v in w.names.items() if v != k and v in written}


def write_glb(scene: Scene, objs: List[Obj], stem: str, target: str = "blender", normals: Optional[bool] = None,
              colors: str = "auto", khr_splats: bool = False, profile: Optional[str] = None,
              mixxer_name: Optional[str] = None, as_gltf: bool = False, **_) -> Tuple[Dict[str, bytes], Dict]:
    doc, binc, info = build_gltf(scene, objs, target=target, normals=normals, colors=colors,
                                 khr_splats=khr_splats, profile=profile, mixxer_name=mixxer_name)
    if as_gltf:
        return {stem + ".gltf": gltf_json_bytes(doc, binc)}, info
    return {stem + ".glb": glb_bytes(doc, binc)}, info


# ==========================================================================
# headless Blender (Draco decode / encode)
# ==========================================================================

_BLENDER_SCRIPT = r'''
import sys, bpy
argv = sys.argv[sys.argv.index("--") + 1:]
src, dst, mode, want_n, want_uv = argv[0], argv[1], argv[2], argv[3] == "1", argv[4] == "1"
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
kw = dict(filepath=dst, export_format="GLB", export_yup=True, export_apply=True, export_cameras=True,
          export_lights=True, export_extras=True, use_mesh_vertices=True, export_vertex_color="ACTIVE",
          export_animations=True)
if mode == "draco":
    kw.update(export_draco_mesh_compression_enable=True, export_draco_mesh_compression_level=6,
              export_normals=want_n, export_texcoords=want_uv)
else:
    # normals only when some face is smooth: flat normals would split every vertex per face
    import numpy as np
    smooth = False
    for ob in bpy.data.objects:
        if ob.type != "MESH" or not len(ob.data.polygons):
            continue
        a = ob.data.attributes.get("sharp_face")
        if a is None:
            smooth = True
            break
        v = np.zeros(len(a.data), dtype=bool)
        a.data.foreach_get("value", v)
        if not v.all():
            smooth = True
            break
    kw.update(export_draco_mesh_compression_enable=False, export_normals=smooth)
bpy.ops.export_scene.gltf(**kw)
'''


def _temp_parent() -> Optional[str]:
    """The data folder's scratch/ for temp folders (config.temp_parent), else the system temp folder."""
    try:
        from .. import config
        return config.temp_parent()
    except Exception:  # noqa: BLE001 - a temp folder anywhere beats no export
        return None


def run_blender(src: str, dst: str, mode: str, blender: str, timeout: float = 120.0,
                want_normals: bool = True, want_uvs: bool = True) -> Tuple[bool, str]:
    tmp = tempfile.mkdtemp(prefix="c3d_blender_", dir=_temp_parent())
    try:
        script = os.path.join(tmp, "c3d_gltf.py")
        with open(script, "w", encoding="utf-8") as fh:
            fh.write(_BLENDER_SCRIPT)
        env = dict(os.environ)
        env["BLENDER_USER_RESOURCES"] = os.path.join(tmp, "user")
        env["TMPDIR"] = os.path.join(tmp, "tmp")         # Blender's own session folder goes with ours
        os.makedirs(env["TMPDIR"], exist_ok=True)
        cmd = [blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python", script, "--",
               src, dst, mode, "1" if want_normals else "0", "1" if want_uvs else "0"]
        try:
            pr = subprocess.run(cmd, capture_output=True, timeout=timeout, env=env)
        except subprocess.TimeoutExpired:
            return False, f"Blender took longer than {timeout:.0f}s"
        except OSError as e:
            return False, f"could not start Blender: {e}"
        if pr.returncode != 0 or not os.path.isfile(dst):
            tail = (pr.stderr or pr.stdout or b"").decode("utf-8", "replace").strip().splitlines()[-1:]
            return False, "Blender failed" + (f": {tail[0][:160]}" if tail else "")
        return True, ""
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def blender_reexport(path: str, blender: str, timeout: float = 120.0) -> bytes:
    tmp = tempfile.mkdtemp(prefix="c3d_decode_", dir=_temp_parent())
    try:
        dst = os.path.join(tmp, "plain.glb")
        ok, why = run_blender(os.path.abspath(path), dst, "plain", blender, timeout)
        if not ok:
            raise C3DError(f"could not decode {os.path.basename(path)} with Blender ({why}). "
                           f"Re-export it without compression")
        with open(dst, "rb") as fh:
            return fh.read()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def draco_glb(glb: bytes, blender: str, timeout: float = 120.0, want_normals: bool = False,
              want_uvs: bool = True) -> Optional[bytes]:
    """Re-encode a GLB with Draco through headless Blender. None on any failure (silent fallback)."""
    tmp = tempfile.mkdtemp(prefix="c3d_draco_", dir=_temp_parent())
    try:
        src, dst = os.path.join(tmp, "plain.glb"), os.path.join(tmp, "draco.glb")
        with open(src, "wb") as fh:
            fh.write(glb)
        ok, _ = run_blender(src, dst, "draco", blender, timeout, want_normals, want_uvs)
        if not ok:
            return None
        with open(dst, "rb") as fh:
            out = fh.read()
        try:
            doc, _ = parse_glb(out, dst)
        except C3DError:
            return None
        return out if "KHR_draco_mesh_compression" in (doc.get("extensionsUsed") or []) else None
    except OSError:
        return None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

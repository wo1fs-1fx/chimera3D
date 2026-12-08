"""Mixxer-ready export helpers (numpy + standard library only; no bpy).

Mixxer's "Your Object" loader keeps only meshes with faces (docs/research/mixxer-ingest.md), so:

* points_to_triangles: a point cloud (or splat centres) as one small triangle per point, facing -Y, at most
  21,845 points so the mesh stays at or under 65,535 vertices (uint16 indices). It is thin.tri_cloud, the
  builder of Chimera3D's 'export --target mixxer' and 'points-to-mesh' (chimera3d/io/thin.py, copied in by
  build_extension.py): the same cloud keeps exactly the same points (stratified_indices: exactly the cap, spread
  evenly in space) and gets the same triangles (edge 1.5 x the kept points' spacing).
* place_on_floor: x/y centred, lowest point at z = 0 (the profile's placement).
* glb_summary: what a GLB holds (for checks and reports). Blender's glTF exporter writes COLOR_0 as normalized
  unsigned short, which Export for Mixxer keeps: the profile's 16-bit colours (8 bits of linear light band dark
  colours), as in Chimera3D's own Mixxer GLB.
* slugify / safe_name / node_name: file, object and node names ([a-z0-9_-] for files, never a name Mixxer
  reserves).
"""
from __future__ import annotations

import json
import os
import re
import struct
from typing import Dict, Optional, Tuple

import numpy as np

from . import thin

MAX_POINTS = thin.MIXXER_MAX_POINTS  # 21,845: 3 vertices each -> 65,535 vertices -> uint16 indices
RESERVED = ("MX_", "MX ", "L_", "CAM_", "FX_", "AUDIO_CTRL")   # Mixxer reuses datablocks with these names
SOFT_LIMIT = 8 * 1024 * 1024       # profile aim
HARD_LIMIT = 31 * 1024 * 1024      # Chimera carries 32 MB a file

GLB_MAGIC = 0x46546C67             # "glTF"
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
UBYTE, USHORT, FLOAT = 5121, 5123, 5126
COLOR_TYPE = USHORT                # the profile's COLOR_0: normalized unsigned short (16-bit linear)


# --------------------------------------------------------------------------------------------- names
def slugify(name: Optional[str], fallback: str = "c3d") -> str:
    """[a-z0-9_-]{1,48}; a leading 'c3d_' (our own object prefix) is dropped."""
    s = (name or "").strip()
    if s.lower().startswith("c3d_") and len(s) > 4:
        s = s[4:]
    s = s.lower()
    s = re.sub(r"\.\d{3}$", "", s)                            # Blender's '.001' duplicates
    s = re.sub(r"[^a-z0-9_\-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_-")
    return (s or fallback)[:48]


def safe_name(name: Optional[str], fallback: str = "photo") -> str:
    """Letters (any script), digits, '_' and '-' (keeps case), never starting with a prefix Mixxer reserves.
    Object names only: file names go through slugify."""
    s = re.sub(r"[^\w\-]+", "_", (name or "").strip())
    s = re.sub(r"_+", "_", s).strip("_-")[:48] or fallback
    if s.upper().startswith(tuple(r.replace(" ", "_").upper() for r in RESERVED)):
        s = "c3d_" + s
    return s


def node_name(slug: str) -> str:
    return "C3D_" + slugify(slug)


# --------------------------------------------------------------------------------------------- points
def points_to_triangles(positions, colors=None, max_points: int = MAX_POINTS, edge: Optional[float] = None,
                        point_size: float = 0.01):
    """One small equilateral triangle per point, upright in the XZ plane and counter-clockwise seen from the front
    (-Y): thin.tri_cloud, the builder of Chimera3D's 'export --target mixxer'. NaN/inf points are dropped; more
    than max_points are thinned to exactly max_points spread evenly in space (thin.stratified_indices, the same
    indices Chimera3D keeps); edge = 1.5 x the kept points' spacing unless given (point_size only matters when
    the points have no spacing: one point, or all on one spot).
    -> (verts (3n, 3) float32, faces (n, 3) int32, colours (3n, 4) float32 or None,
        info {'points_in', 'points', 'downsampled', 'edge'})."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    cols = None if colors is None else np.asarray(colors, dtype=np.float32).reshape(len(pos), -1)
    return thin.tri_cloud(pos, cols, max_points=int(max_points), edge=edge, point_size=point_size)


def place_on_floor(positions) -> np.ndarray:
    """x/y centred on the bounding box, lowest point at z = 0 (the profile's placement)."""
    p = np.asarray(positions, dtype=np.float64)
    if len(p) == 0:
        return p.astype(np.float32)
    lo, hi = p.min(axis=0), p.max(axis=0)
    off = np.array([-(lo[0] + hi[0]) / 2.0, -(lo[1] + hi[1]) / 2.0, -lo[2]])
    return (p + off).astype(np.float32)


# --------------------------------------------------------------------------------------------- GLB
def read_glb(path: str) -> Tuple[dict, bytes]:
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) < 20:
        raise ValueError(f"{os.path.basename(path)} is not a GLB file")
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC or version != 2:
        raise ValueError(f"{os.path.basename(path)} is not a glTF 2.0 binary")
    off, doc, binary = 12, None, b""
    while off + 8 <= min(length, len(data)):
        clen, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == CHUNK_JSON:
            doc = json.loads(chunk.decode("utf-8"))
        elif ctype == CHUNK_BIN and not binary:
            binary = bytes(chunk)
        off += 8 + clen
    if doc is None:
        raise ValueError(f"{os.path.basename(path)} has no JSON chunk")
    return doc, binary


def write_glb(path: str, doc: dict, binary: bytes) -> int:
    js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    js += b" " * ((4 - len(js) % 4) % 4)
    binary = bytes(binary) + b"\x00" * ((4 - len(binary) % 4) % 4)
    total = 12 + 8 + len(js) + (8 + len(binary) if binary else 0)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<III", GLB_MAGIC, 2, total))
        fh.write(struct.pack("<II", len(js), CHUNK_JSON) + js)
        if binary:
            fh.write(struct.pack("<II", len(binary), CHUNK_BIN) + binary)
    os.replace(tmp, path)
    return total


_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_CSIZE = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
_CDTYPE = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}


def _accessor_array(doc: dict, binary: bytes, ai: int) -> np.ndarray:
    acc = doc["accessors"][ai]
    bv = doc["bufferViews"][acc["bufferView"]]
    nc = _NCOMP[acc["type"]]
    cs = _CSIZE[acc["componentType"]]
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride") or nc * cs
    count = acc["count"]
    raw = np.frombuffer(binary, np.uint8, count=(count - 1) * stride + nc * cs if count else 0, offset=start)
    if count == 0:
        return np.zeros((0, nc), _CDTYPE[acc["componentType"]])
    rows = np.lib.stride_tricks.as_strided(raw, shape=(count, nc * cs), strides=(stride, 1))
    return np.ascontiguousarray(rows).view(_CDTYPE[acc["componentType"]]).reshape(count, nc)


def glb_summary(path: str) -> Dict:
    """Nodes, meshes, primitive modes, attribute types, index type and extensions of a GLB."""
    doc, binary = read_glb(path)
    acc = doc.get("accessors", [])
    prims = []
    for mesh in doc.get("meshes", []):
        for p in mesh.get("primitives", []):
            attrs = {}
            for name, ai in p.get("attributes", {}).items():
                a = acc[ai]
                attrs[name] = {"type": a.get("type"), "componentType": a.get("componentType"),
                               "normalized": bool(a.get("normalized", False)), "count": a.get("count")}
            idx = acc[p["indices"]] if "indices" in p else None
            prims.append({"mesh": mesh.get("name"), "mode": p.get("mode", 4), "attributes": attrs,
                          "indices": None if idx is None else {"componentType": idx.get("componentType"),
                                                               "count": idx.get("count")},
                          "extensions": sorted(p.get("extensions", {}))})
    nodes = [{"name": n.get("name"), "mesh": n.get("mesh"),
              "trs": any(k in n for k in ("translation", "rotation", "scale", "matrix"))}
             for n in doc.get("nodes", [])]
    return {"nodes": nodes, "primitives": prims, "extensionsUsed": doc.get("extensionsUsed", []),
            "extensionsRequired": doc.get("extensionsRequired", []), "materials": len(doc.get("materials", [])),
            "bytes": os.path.getsize(path), "generator": doc.get("asset", {}).get("generator", "")}

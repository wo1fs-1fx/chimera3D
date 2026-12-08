"""STL: read ASCII or binary (duplicate corners welded), write binary.

STL has no units, colours, uvs or materials.  Coordinates are taken as Z-up meters as-is (files
from CAD/printing are often millimetres: the importer adds a size note so the model can 'fit' it).
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..scene import C3DError, Mesh, Obj, Scene
from . import convert as cv

STL_DTYPE = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])
# the word 'vertex' (any case, a word of its own) and the three words after it
_VERTEX_RE = re.compile(rb"(?:^|(?<=\s))[vV][eE][rR][tT][eE][xX]\s+(\S+)\s+(\S+)\s+(\S+)")


def weld(corners: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(M,3) corner positions -> unique positions and (M,) index of each corner (exact match)."""
    c = np.ascontiguousarray(np.asarray(corners, dtype=np.float32) + np.float32(0.0))   # -0.0 -> 0.0
    if len(c) == 0:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.int64)
    key = c.view(np.dtype((np.void, 12))).reshape(-1)
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    return c[first], inv.reshape(-1)


def _is_binary(data: bytes) -> bool:
    if len(data) < 84:
        return False
    n = int(np.frombuffer(data, "<u4", 1, 80)[0])
    if 84 + 50 * n == len(data):
        return True
    # some exporters pad binary files (or start the 80-byte header with 'solid'): binary when the
    # triangles fit and the start does not read as ASCII STL
    return n > 0 and 84 + 50 * n <= len(data) and not _looks_ascii(data)


def _looks_ascii(data: bytes) -> bool:
    head = data.lstrip()[:5].lower() == b"solid"
    text = data[:4096].lower()
    return head and (b"facet" in text or b"endsolid" in text) and b"\x00" not in data[:84]


def read_stl(path: str, name: Optional[str] = None, **_) -> Scene:
    with open(path, "rb") as fh:
        data = fh.read()
    base = os.path.basename(path)
    if not data:
        raise C3DError(f"{base} is empty")
    notes: List[str] = []
    if _is_binary(data):
        n = int(np.frombuffer(data, "<u4", 1, 80)[0])
        rec = np.frombuffer(data, STL_DTYPE, n, 84)
        corners = rec["v"].reshape(-1, 3)
        if 84 + 50 * n < len(data):
            notes.append(f"ignored {len(data) - 84 - 50 * n:,} extra bytes after the triangles")
    elif data.lstrip()[:5].lower() == b"solid":
        # only the three words after each 'vertex' are read (a regex over the bytes): memory follows the
        # number of vertices, never the longest word in the file (a 4,000-character solid name)
        found = _VERTEX_RE.findall(data)                    # 'VERTEX' and 'vertex' both occur
        if not found:
            raise C3DError(f"{base} is an ASCII STL with no 'vertex' lines")
        width = max(len(t) for trip in found for t in trip)
        if width > 64:
            raise C3DError(f"{base}: bad number after 'vertex'. Re-export the STL")
        try:
            corners = np.array(found, dtype=f"S{width}").astype(np.float64)
        except ValueError:
            raise C3DError(f"{base}: bad number after 'vertex'. Re-export the STL")
        corners = corners[: (len(corners) // 3) * 3]
    else:
        n = int(np.frombuffer(data, "<u4", 1, 80)[0]) if len(data) >= 84 else 0
        if len(data) >= 84 and 84 + 50 * n > len(data) and n > 0:
            raise C3DError(f"{base} is a truncated binary STL ({n:,} triangles announced, "
                           f"{(len(data) - 84) // 50:,} present). Re-export it")
        raise C3DError(f"{base} is not an STL file (neither 'solid ...' text nor binary)")
    finite = np.isfinite(corners).all(axis=1).reshape(-1, 3).all(axis=1)
    if not finite.all():
        notes.append(f"dropped {int((~finite).sum()):,} triangles with NaN/inf")
        corners = corners.reshape(-1, 3, 3)[finite].reshape(-1, 3)
    verts, inv = weld(corners)
    faces, ok = cv.clean_faces(inv.reshape(-1, 3), len(verts))
    if (~ok).sum():
        notes.append(f"dropped {int((~ok).sum()):,} degenerate triangles")
    sc = Scene()
    mesh = Mesh(positions=verts, faces=faces, smooth=False)
    sc.add(Obj(name=cv.safe_name(name or os.path.splitext(base)[0], "stl"), kind="mesh", data=mesh))
    if notes:
        sc.meta["io_notes"] = notes
    return sc


def stl_bytes(mesh: Mesh, header: bytes = b"Chimera3D binary STL, meters, Z up") -> bytes:
    f = mesh.faces
    rec = np.zeros(len(f), dtype=STL_DTYPE)
    if len(f):
        rec["n"] = mesh.face_normals()
        rec["v"] = np.nan_to_num(mesh.positions)[f]
    return header[:80].ljust(80, b" ") + np.uint32(len(f)).tobytes() + rec.tobytes()


def write_stl(scene: Scene, objs: List[Obj], stem: str, **_) -> Tuple[Dict[str, bytes], Dict]:
    g = cv.gather(scene, objs)
    if not g["mesh"]:
        other = [o.name for o, _ in g["points"] + g["splats"]]
        verb = "is" if len(other) == 1 else "are"
        hint = f" ({', '.join(other[:3])} {verb} points/splats: use .ply)" if other else ""
        raise C3DError(f"a .stl holds only meshes{hint}")
    mesh = cv.merge_meshes([(m, None) for _, m in g["mesh"]])
    info = {"kind": "mesh", "verts": mesh.n_verts, "tris": mesh.n_faces}
    if g["points"] or g["splats"]:
        info["note"] = "points/splats skipped (stl holds meshes only)"
    return {stem + ".stl": stl_bytes(mesh)}, info

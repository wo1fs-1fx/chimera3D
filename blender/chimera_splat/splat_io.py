"""Splat and point-cloud file readers (numpy + standard library only; no bpy, so tests run outside Blender).

They mirror Chimera3D's own readers (chimera3d/io/ply.py, splat.py, convert.py):

* 3DGS PLY (INRIA layout): x y z, f_dc_0..2 (or red green blue), opacity (logit), scale_0..2 (log sigma;
  2DGS files without scale_2 get a thin third axis), rot_0..3 (w x y z). Frame: the usual 3DGS camera frame
  (OpenCV: x right, y down, z forward), unless the header has a 'frame=z-up' comment (Chimera3D and splatgen
  write 'frame=...'). OpenCV is read as (x, y, z) -> (x, z, -y).
* .splat (antimatter15): 32 bytes per splat, OpenCV frame unless told otherwise.
* .spz (Niantic) versions 1-3 (gzip): RUB frame, read as (x, y, z) -> (x, -z, y). Version 4 (zstd) is refused. The
  gzip stream is unpacked in steps (the 16-byte header first, then at most what its splat count needs), so a small
  damaged or hostile file cannot fill the memory (as chimera3d/io/splat.py reads it).
* Point PLY: x y z + colours (uchar = sRGB, as Blender's PLY import reads them) and an optional radius.
* Points in a .glb / .gltf (glTF POINTS, what splat-gen's Head and 'c3d export ... web' write): POSITION,
  COLOR_0 (linear) and Chimera3D's _RADIUS, node transforms applied, Y-up turned Z-up.

Splat results are Z-up metres (front -Y): positions, linear sigmas, unit quaternions (w, x, y, z), sRGB colours
0..1 and opacities 0..1. Point colours are LINEAR RGBA (Blender attribute colours).
"""
from __future__ import annotations

import json
import math
import os
import struct
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

SH_C0 = 0.28209479177387814
SPZ_MAGIC = 0x5053474E                      # "NGSP"
SPZ_COLOR_SCALE = 0.15
QUAD_SIGMAS = 6.0                           # a splat quad spans +-3 sigma (Gaussian alpha e^-4.5 at the edge)

CV_TO_C3D = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])    # (x, y, z) -> (x, z, -y)
RUB_TO_C3D = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])   # (x, y, z) -> (x, -z, y)

PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
             "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
             "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}
SPLAT_DTYPE = np.dtype([("p", "<f4", (3,)), ("s", "<f4", (3,)), ("c", "u1", (4,)), ("r", "u1", (4,))])


class ReadError(Exception):
    """A short message for the person (what is wrong with the file and what to do)."""


@dataclass
class SplatArrays:
    positions: np.ndarray            # (N, 3) float32, Z-up
    scales: np.ndarray               # (N, 3) float32 linear sigmas
    rotations: np.ndarray            # (N, 4) float32 unit quaternions (w, x, y, z)
    colors: np.ndarray               # (N, 3) float32 sRGB 0..1
    opacities: np.ndarray            # (N,) float32 0..1
    frame: str = "zup"               # the frame the file was read as
    notes: List[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return int(len(self.positions))


@dataclass
class PointArrays:
    positions: np.ndarray            # (N, 3) float32
    colors: Optional[np.ndarray]     # (N, 4) float32 LINEAR RGBA, or None
    radii: Optional[np.ndarray]      # (N,) float32, or None (no radius in the file)
    notes: List[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return int(len(self.positions))


# --------------------------------------------------------------------------------------------- colour + math
def srgb_to_linear(c) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float32), 0.0, None)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(c) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float32), 0.0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055).astype(np.float32)


def quat_normalize(q) -> np.ndarray:
    """(N, 4) -> unit quaternions; zero, NaN or infinite rows become the identity (1, 0, 0, 0)."""
    q = np.asarray(q, dtype=np.float64).reshape(-1, 4)
    n = np.linalg.norm(q, axis=1)
    bad = ~np.isfinite(n) | (n < 1e-12)
    out = q / np.where(bad, 1.0, n)[:, None]
    out[bad] = (1.0, 0.0, 0.0, 0.0)
    return out


def quat_to_mat(q) -> np.ndarray:
    """(N, 4) (w, x, y, z) -> (N, 3, 3) rotation matrices (columns = the splat's local axes)."""
    q = quat_normalize(q)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def mat_to_quat(R) -> np.ndarray:
    """(N, 3, 3) rotations -> (N, 4) unit quaternions (w, x, y, z) with w >= 0 (branch-free per case)."""
    R = np.asarray(R, dtype=np.float64).reshape(-1, 3, 3)
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    q = np.empty((len(R), 4))
    tr = m00 + m11 + m22
    c0 = tr > 0
    c1 = ~c0 & (m00 >= m11) & (m00 >= m22)
    c2 = ~c0 & ~c1 & (m11 >= m22)
    c3 = ~(c0 | c1 | c2)
    s = np.sqrt(np.maximum(tr[c0] + 1.0, 1e-12)) * 2
    q[c0] = np.stack([0.25 * s, (m21 - m12)[c0] / s, (m02 - m20)[c0] / s, (m10 - m01)[c0] / s], -1)
    s = np.sqrt(np.maximum(1.0 + m00[c1] - m11[c1] - m22[c1], 1e-12)) * 2
    q[c1] = np.stack([(m21 - m12)[c1] / s, 0.25 * s, (m01 + m10)[c1] / s, (m02 + m20)[c1] / s], -1)
    s = np.sqrt(np.maximum(1.0 + m11[c2] - m00[c2] - m22[c2], 1e-12)) * 2
    q[c2] = np.stack([(m02 - m20)[c2] / s, (m01 + m10)[c2] / s, 0.25 * s, (m12 + m21)[c2] / s], -1)
    s = np.sqrt(np.maximum(1.0 + m22[c3] - m00[c3] - m11[c3], 1e-12)) * 2
    q[c3] = np.stack([(m10 - m01)[c3] / s, (m02 + m20)[c3] / s, (m12 + m21)[c3] / s, 0.25 * s], -1)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    q[q[:, 0] < 0] *= -1.0
    return q


def frame_matrix(frame: str) -> np.ndarray:
    f = (frame or "opencv").strip().lower()
    if f in ("zup", "z-up", "blender", "c3d", "asis", "as-is", "none"):
        return np.eye(3)
    if f in ("opencv", "cv", "colmap", "rdf"):
        return CV_TO_C3D
    if f in ("rub", "gltf", "yup", "y-up", "opengl"):
        return RUB_TO_C3D
    raise ReadError(f"unknown frame '{frame}'. use auto, opencv or zup")


def rotate_frame(positions, rotations, M) -> Tuple[np.ndarray, np.ndarray]:
    """Positions and orientations into another frame by the fixed rotation M (column vectors)."""
    M = np.asarray(M, dtype=np.float64)
    pos = np.asarray(positions, dtype=np.float64) @ M.T
    if len(pos) == 0:
        return pos.astype(np.float32), np.asarray(rotations, np.float32).reshape(-1, 4)
    rot = mat_to_quat(M[None] @ quat_to_mat(rotations))
    return pos.astype(np.float32), rot.astype(np.float32)


def quad_frame(scales, rotations) -> Tuple[np.ndarray, np.ndarray]:
    """The same Gaussians with each splat's axes ordered by size: local X and Y = the two largest sigmas
    (the flat quad Blender draws), local Z = the smallest. A Gaussian is symmetric, so a column permutation
    plus a sign flip (to keep a proper rotation) describes the same splat."""
    s = np.abs(np.asarray(scales, dtype=np.float64)).reshape(-1, 3)
    if len(s) == 0:
        return s.astype(np.float32), np.asarray(rotations, np.float32).reshape(-1, 4)
    order = np.argsort(-s, axis=1, kind="stable")
    R = np.take_along_axis(quat_to_mat(rotations), order[:, None, :], axis=2)
    flip = np.linalg.det(R) < 0
    R[flip, :, 2] *= -1.0
    return np.take_along_axis(s, order, axis=1).astype(np.float32), mat_to_quat(R).astype(np.float32)


def sigmoid(x) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)))


# --------------------------------------------------------------------------------------------- PLY
def parse_ply_header(data: bytes, name: str = "file.ply"):
    """-> (format, elements [{'name', 'count', 'props': [(type, name) | ('list', ct, it, name)]}], comments,
    byte offset of the body)."""
    if not data.startswith(b"ply"):
        raise ReadError(f"{name} is not a PLY file (no 'ply' header)")
    end = data.find(b"end_header")
    if end < 0:
        raise ReadError(f"{name} is not a PLY file (no end_header)")
    nl = data.find(b"\n", end)
    body = (nl + 1) if nl >= 0 else len(data)
    fmt, elements, comments = None, [], []
    for raw in data[:end].decode("ascii", "replace").splitlines()[1:]:
        t = raw.strip().split()
        if not t:
            continue
        if t[0] == "format" and len(t) > 1:
            fmt = t[1]
        elif t[0] in ("comment", "obj_info"):
            comments.append(raw.strip()[len(t[0]):].strip())
        elif t[0] == "element" and len(t) >= 3:
            try:
                count = int(t[2])
            except ValueError:
                count = -1
            if count < 0:
                raise ReadError(f"{name} is damaged (element {t[1]} has the count '{t[2]}'). export it again")
            elements.append({"name": t[1], "count": count, "props": []})
        elif t[0] == "property" and elements:
            if len(t) >= 5 and t[1] == "list":
                elements[-1]["props"].append(("list", t[2], t[3], t[4]))
            elif len(t) >= 3:
                elements[-1]["props"].append((t[1], t[2]))
    if fmt not in ("binary_little_endian", "binary_big_endian", "ascii"):
        raise ReadError(f"{name}: unknown PLY format '{fmt}'")
    return fmt, elements, comments, body


def _np_type(ply_type: str, endian: str, name: str) -> str:
    t = PLY_TYPES.get(ply_type)
    if t is None:
        raise ReadError(f"{name}: unknown PLY property type '{ply_type}'")
    return t if t.endswith("1") else endian + t


def _row_dtype(props, endian: str, name: str) -> np.dtype:
    """The binary row of an element; ReadError for a damaged header (a property named twice)."""
    names = [p[1] for p in props]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ReadError(f"{name} is damaged (the property '{twice[0]}' is listed twice). export it again")
    return np.dtype([(p[1], _np_type(p[0], endian, name)) for p in props])


def read_ply_vertices(path: str) -> Tuple[Dict[str, np.ndarray], Dict[str, str], List[str], Dict[str, int]]:
    """The vertex element of any PLY (ascii or binary) -> ({property: array}, {property: ply type},
    comments, {element: count})."""
    with open(path, "rb") as fh:
        data = fh.read()
    base = os.path.basename(path)
    fmt, elements, comments, off = parse_ply_header(data, base)
    counts = {e["name"]: e["count"] for e in elements}
    vi = next((i for i, e in enumerate(elements) if e["name"] in ("vertex", "vertices")), None)
    if vi is None:
        raise ReadError(f"{base} has no vertex element")
    vel = elements[vi]
    if any(p[0] == "list" for p in vel["props"]):
        raise ReadError(f"{base}: list properties on vertices are not supported")
    types = {p[1]: p[0] for p in vel["props"]}
    if fmt == "ascii":
        lines = data[off:].decode("ascii", "replace").splitlines()
        skip = sum(e["count"] for e in elements[:vi])
        rows = [ln for ln in lines[skip:skip + vel["count"]]]
        if len(rows) < vel["count"]:
            raise ReadError(f"{base} is truncated ({len(rows):,} of {vel['count']:,} vertices)")
        try:
            vals = np.array(" ".join(rows).split(), dtype=np.float64)
            vals = vals.reshape(vel["count"], len(vel["props"]))
        except ValueError:
            raise ReadError(f"{base}: could not read the ascii vertex rows")
        return {p[1]: vals[:, i] for i, p in enumerate(vel["props"])}, types, comments, counts
    endian = "<" if fmt == "binary_little_endian" else ">"
    for e in elements[:vi]:
        if any(p[0] == "list" for p in e["props"]):
            raise ReadError(f"{base}: an element with lists comes before the vertices; this reader needs the "
                            "vertices first")
        dt = _row_dtype(e["props"], endian, base)
        off += dt.itemsize * e["count"]
    dt = _row_dtype(vel["props"], endian, base)
    need = off + dt.itemsize * vel["count"]
    if len(data) < need:
        raise ReadError(f"{base} is truncated ({len(data):,} of {need:,} bytes)")
    arr = np.frombuffer(data, dtype=dt, count=vel["count"], offset=off)
    return {nm: arr[nm] for nm in dt.names}, types, comments, counts


def frame_from_comments(comments: List[str]) -> Optional[str]:
    """'frame=opencv ...' / 'frame=z-up ...' header comments (Chimera3D, splatgen) -> 'opencv' | 'zup' | None."""
    for c in comments:
        low = c.lower().replace(" ", "")
        if "frame=" in low:
            val = low.split("frame=", 1)[1]
            if val.startswith(("opencv", "cv", "colmap", "rdf")):
                return "opencv"
            if val.startswith(("z-up", "zup", "blender", "c3d")):
                return "zup"
    return None


def is_3dgs(names) -> bool:
    names = set(names)
    return {"opacity", "scale_0", "rot_0"} <= names and ("f_dc_0" in names or "red" in names)


def _channel(a, ply_type: str) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    top = {"char": 127.0, "int8": 127.0, "uchar": 255.0, "uint8": 255.0, "short": 32767.0, "int16": 32767.0,
           "ushort": 65535.0, "uint16": 65535.0}.get(ply_type)
    if top is None and ply_type in ("int", "int32", "uint", "uint32"):
        top = 255.0 if (a.size == 0 or a.max() <= 255) else 65535.0
    return np.clip(a / top if top else a, 0.0, 1.0)


def _vec(v, names) -> Optional[np.ndarray]:
    if all(n in v for n in names):
        return np.stack([np.asarray(v[n], dtype=np.float64) for n in names], axis=1)
    return None


def _rgb_names(v) -> Optional[Tuple[str, str, str]]:
    for names in (("red", "green", "blue"), ("r", "g", "b"), ("diffuse_red", "diffuse_green", "diffuse_blue")):
        if all(n in v for n in names):
            return names
    return None


def _need(v, names, base: str, what: str) -> np.ndarray:
    """_vec(v, names), or ReadError naming what is missing (a file with half a property set)."""
    a = _vec(v, names)
    if a is None:
        raise ReadError(f"{base}: {what}. export it again")
    return a


def splats_from_vertices(v: Dict[str, np.ndarray], types: Dict[str, str], frame: str,
                         name: str = "file.ply") -> SplatArrays:
    xyz = _need(v, ("x", "y", "z"), name, "the x y z vertex properties are missing")
    n = len(xyz)
    if all(f"f_dc_{i}" in v for i in range(3)):
        cols = np.clip(0.5 + SH_C0 * _vec(v, ("f_dc_0", "f_dc_1", "f_dc_2")), 0.0, 1.0)
    else:
        names = _rgb_names(v)
        if names is None:
            raise ReadError(f"{name}: a colour is missing (needs f_dc_0..2, or red, green and blue). export it again")
        cols = np.stack([_channel(v[c], types.get(c, "uchar")) for c in names], 1)
    opac = sigmoid(_need(v, ("opacity",), name, "the opacity property is missing")[:, 0])
    if "scale_2" in v:
        logs = _need(v, ("scale_0", "scale_1", "scale_2"), name, "a scale is missing (needs scale_0..2)")
    else:                                                        # 2DGS surfel: a thin third axis
        s01 = _need(v, ("scale_0", "scale_1"), name, "a scale is missing (needs scale_0..2, or scale_0 and "
                                                     "scale_1 for 2D splats)")
        logs = np.concatenate([s01, s01.min(axis=1, keepdims=True) - 4.6], axis=1)
    scales = np.exp(np.clip(np.nan_to_num(logs, nan=-10.0), -30.0, 30.0))
    if any(f"rot_{i}" in v for i in (1, 2, 3)):
        q = _need(v, ("rot_0", "rot_1", "rot_2", "rot_3"), name, "a rotation is missing (needs rot_0..3)")
    else:                                                        # rot_0 alone: no rotation
        q = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    rot = quat_normalize(q)
    pos, rot = rotate_frame(np.nan_to_num(xyz), rot, frame_matrix(frame))
    notes = []
    rest = [k for k in v if k.startswith("f_rest_")]
    if rest:
        deg = {9: 1, 24: 2, 45: 3}.get(len(rest), 0)
        notes.append(f"view-dependent colour (SH degree {deg or '?'}) not shown; base colour used")
    return SplatArrays(positions=pos, scales=scales.astype(np.float32), rotations=rot,
                       colors=cols.astype(np.float32), opacities=opac.astype(np.float32),
                       frame="zup" if np.allclose(frame_matrix(frame), np.eye(3)) else "opencv", notes=notes)


def read_splat_ply(path: str, frame: str = "auto") -> SplatArrays:
    v, types, comments, counts = read_ply_vertices(path)
    base = os.path.basename(path)
    if not is_3dgs(v.keys()):
        raise ReadError(f"{base} is not a Gaussian-splat PLY (needs opacity, scale_0.., rot_0..). "
                        "for plain points use Import Point Cloud")
    notes = []
    fr = (frame or "auto").lower()
    if fr == "auto":
        found = frame_from_comments(comments)
        fr = found or "opencv"
        if not found:
            notes.append("axes read as OpenCV (y down, z forward); if it looks upside down, import again with "
                         "Frame: Z-up")
    s = splats_from_vertices(v, types, fr, base)
    s.notes = notes + s.notes
    return s


def read_points_ply(path: str) -> PointArrays:
    """Vertices of any PLY as points: colours become LINEAR RGBA (uchar = sRGB; 3DGS files: 0.5 + C0 * f_dc),
    'radius' kept. Faces are ignored (and noted)."""
    v, types, comments, counts = read_ply_vertices(path)
    base = os.path.basename(path)
    xyz = _vec(v, ("x", "y", "z"))
    if xyz is None:
        raise ReadError(f"{base} has no x y z vertex properties")
    n = len(xyz)
    notes = []
    cols = None
    names = _rgb_names(v)
    if all(f"f_dc_{i}" in v for i in range(3)):
        rgb = np.clip(0.5 + SH_C0 * _vec(v, ("f_dc_0", "f_dc_1", "f_dc_2")), 0.0, 1.0)
        cols = np.concatenate([srgb_to_linear(rgb), np.ones((n, 1), np.float32)], axis=1)
        notes.append("Gaussian-splat file read as points (centres); Import Splats shows the splats")
    elif names is not None:
        rgb = np.stack([_channel(v[c], types.get(c, "uchar")) for c in names], 1)
        a = _channel(v["alpha"], types.get("alpha", "uchar"))[:, None] if "alpha" in v else np.ones((n, 1))
        cols = np.concatenate([srgb_to_linear(rgb), a.astype(np.float32)], axis=1)
    elif any(c in v for c in ("f_dc_0", "red", "green", "blue", "r", "g", "b")):
        notes.append("colour incomplete (needs f_dc_0..2, or red, green and blue): grey points")
    radii = None
    if "radius" in v:
        radii = np.abs(np.nan_to_num(np.asarray(v["radius"], dtype=np.float32)))
    face_count = counts.get("face", 0)
    if face_count:
        notes.append(f"{face_count:,} faces ignored (points only)")
    ok = np.isfinite(xyz).all(axis=1)
    if not ok.all():
        notes.append(f"{int((~ok).sum()):,} points without finite coordinates dropped")
        xyz = xyz[ok]
        cols = None if cols is None else cols[ok]
        radii = None if radii is None else radii[ok]
    return PointArrays(positions=xyz.astype(np.float32), colors=None if cols is None else cols.astype(np.float32),
                       radii=radii, notes=notes)


# --------------------------------------------------------------------------------------------- .splat / .spz
def read_dot_splat(path: str, frame: str = "auto") -> SplatArrays:
    with open(path, "rb") as fh:
        data = fh.read()
    base = os.path.basename(path)
    if not data:
        raise ReadError(f"{base} is empty")
    if len(data) % 32:
        raise ReadError(f"{base} is not a .splat file (size {len(data):,} is not a multiple of 32 bytes)")
    rec = np.frombuffer(data, SPLAT_DTYPE)
    rot = quat_normalize((rec["r"].astype(np.float64) - 128.0) / 128.0)
    fr = "opencv" if (frame or "auto").lower() == "auto" else frame
    pos, rot = rotate_frame(np.nan_to_num(rec["p"].astype(np.float64)), rot, frame_matrix(fr))
    notes = [] if (frame or "auto").lower() != "auto" else \
        ["axes read as OpenCV (y down, z forward); if it looks upside down, import again with Frame: Z-up"]
    return SplatArrays(positions=pos, scales=np.abs(rec["s"]).astype(np.float32), rotations=rot,
                       colors=(rec["c"][:, :3] / 255.0).astype(np.float32),
                       opacities=(rec["c"][:, 3] / 255.0).astype(np.float32),
                       frame="zup" if np.allclose(frame_matrix(fr), np.eye(3)) else "opencv", notes=notes)


def _unpack_smallest_three(comp: np.ndarray) -> np.ndarray:
    """uint32 -> (N, 4) quaternions in SPZ order (x, y, z, w)."""
    comp = comp.astype(np.uint64)
    n = len(comp)
    il = (comp >> np.uint64(30)).astype(np.int64)
    q = np.zeros((n, 4))
    sq = np.zeros(n)
    c = comp.copy()
    for i in (3, 2, 1, 0):
        sel = il != i
        mag = (c & np.uint64(511)).astype(np.float64) / 511.0 * math.sqrt(0.5)
        neg = ((c >> np.uint64(9)) & np.uint64(1)).astype(bool)
        val = np.where(neg, -mag, mag)
        q[:, i] = np.where(sel, val, 0.0)
        sq += np.where(sel, val * val, 0.0)
        c = np.where(sel, c >> np.uint64(10), c)
    q[np.arange(n), il] = np.sqrt(np.maximum(1.0 - sq, 0.0))
    return q


SPZ_HEADER = struct.Struct("<IIIBBBB")
SPZ_SLACK = 1 << 20            # bytes a stream may carry past its splats (extensions); more is damage
SPZ_MAX_RATIO = 64             # real splats compress 1.5-4x; a header that needs a far bigger expansion lies


def spz_size(ver: int, n: int, shd: int) -> int:
    """Bytes of an uncompressed SPZ: the 16-byte header and n splats of this version and SH degree."""
    k = (shd + 1) ** 2 - 1
    return 16 + n * ((6 if ver == 1 else 9) + 1 + 3 + 3 + (4 if ver >= 3 else 3) + 3 * k)


def spz_payload(data: bytes, base: str) -> bytes:
    """The uncompressed SPZ, read in steps so a damaged or hostile stream cannot use more memory than its splats
    need: the 16-byte header first, then at most what the header's splat count asks for (plus a little room);
    a header that claims far more than the file can hold, a stream that runs on past its splats, or one that
    stops before its end marker is a ReadError. (chimera3d/io/splat.py _spz_payload, ported.)"""
    if data[:4] == b"NGSP":
        raise ReadError(f"{base} is SPZ version 4 (zstd), which this add-on cannot read yet. convert it to SPZ "
                        "version 3 or a .ply first (splat-transform --spz-version 3)")
    if data[:2] != b"\x1f\x8b":
        raise ReadError(f"{base} is not an .spz file (no gzip header)")
    broken = ReadError(f"{base} is a damaged .spz (broken gzip stream). export it again")
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)          # the gzip wrapper
    try:
        head = d.decompress(data, 16)
        while len(head) < 16 and not d.eof:
            more = d.decompress(d.unconsumed_tail, 16 - len(head))
            if not more:
                break
            head += more
        if len(head) < 16:
            if d.eof:
                return head                              # (read_spz says the header is too short)
            raise broken
        magic, ver, n, shd = SPZ_HEADER.unpack_from(head, 0)[:4]
        if magic != SPZ_MAGIC or ver not in (1, 2, 3) or shd > 3:
            return head                                  # (read_spz names what is wrong)
        need = spz_size(ver, n, shd)
        if need > max(SPZ_MAX_RATIO * len(data), 1 << 24):
            raise ReadError(f"{base} is damaged: its header claims {n:,} splats ({need:,} bytes), far more than a "
                            f"{len(data):,}-byte file can hold. export it again")
        parts, got = [head], len(head)
        limit = need + SPZ_SLACK
        while not d.eof:
            room = limit - got
            chunk = d.decompress(d.unconsumed_tail, min(room, 1 << 24) if room > 0 else 1)
            if chunk and room <= 0:
                raise ReadError(f"{base} is damaged: it holds more data than its {n:,} splats need. export it again")
            if not chunk and not d.eof:                  # the input ran out before the stream's end marker
                raise broken
            parts.append(chunk)
            got += len(chunk)
    except zlib.error:
        raise broken from None
    return b"".join(parts)


def read_spz(path: str) -> SplatArrays:
    with open(path, "rb") as fh:
        data = fh.read()
    base = os.path.basename(path)
    raw = spz_payload(data, base)
    if len(raw) < 16:
        raise ReadError(f"{base} is not an .spz file (header too short)")
    magic, ver, n, shd, fb, flags, _r = SPZ_HEADER.unpack_from(raw, 0)
    if magic != SPZ_MAGIC:
        raise ReadError(f"{base} is not an .spz file (bad magic)")
    if ver not in (1, 2, 3):
        raise ReadError(f"{base} is SPZ version {ver}; this add-on reads versions 1 to 3")
    if shd > 3:
        raise ReadError(f"{base} has SH degree {shd}; this add-on reads degree 0 to 3")
    k = (shd + 1) ** 2 - 1
    pos_bytes = 6 if ver == 1 else 9
    rot_bytes = 4 if ver >= 3 else 3
    need = spz_size(ver, n, shd)
    if len(raw) < need:
        raise ReadError(f"{base} is truncated ({len(raw):,} of {need:,} bytes). export it again")
    o = 16
    if ver == 1:
        xyz = np.frombuffer(raw, "<f2", n * 3, o).reshape(n, 3).astype(np.float64)
    else:
        b = np.frombuffer(raw, np.uint8, n * 9, o).reshape(n, 3, 3).astype(np.int64)
        val = b[:, :, 0] | (b[:, :, 1] << 8) | (b[:, :, 2] << 16)
        val = np.where(val & 0x800000, val - (1 << 24), val)
        xyz = val / float(1 << fb)
    o += n * pos_bytes
    alpha = np.frombuffer(raw, np.uint8, n, o) / 255.0
    o += n
    f_dc = (np.frombuffer(raw, np.uint8, n * 3, o).reshape(n, 3) / 255.0 - 0.5) / SPZ_COLOR_SCALE
    o += n * 3
    logs = np.frombuffer(raw, np.uint8, n * 3, o).reshape(n, 3) / 16.0 - 10.0
    o += n * 3
    if ver >= 3:
        qx = _unpack_smallest_three(np.frombuffer(raw, "<u4", n, o))
    else:
        xyz_q = np.frombuffer(raw, np.uint8, n * 3, o).reshape(n, 3) / 127.5 - 1.0
        w = np.sqrt(np.maximum(0.0, 1.0 - (xyz_q ** 2).sum(axis=1)))
        qx = np.concatenate([xyz_q, w[:, None]], axis=1)
    rot = quat_normalize(np.stack([qx[:, 3], qx[:, 0], qx[:, 1], qx[:, 2]], axis=1))
    pos, rot = rotate_frame(xyz, rot, RUB_TO_C3D)
    notes = []
    if k:
        notes.append(f"view-dependent colour (SH degree {shd}) not shown; base colour used")
    if flags & 1:
        notes.append("antialiased-splat flag ignored")
    return SplatArrays(positions=pos, scales=np.exp(logs).astype(np.float32), rotations=rot,
                       colors=np.clip(0.5 + SH_C0 * f_dc, 0.0, 1.0).astype(np.float32),
                       opacities=alpha.astype(np.float32), frame="rub", notes=notes)


SPLAT_EXTS = (".ply", ".splat", ".spz")


def read_splats(path: str, frame: str = "auto") -> SplatArrays:
    """Any supported splat file -> SplatArrays (Z-up). frame: auto | opencv | zup (PLY and .splat only)."""
    if not os.path.isfile(path):
        raise ReadError(f"no file at {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext == ".ply":
        s = read_splat_ply(path, frame)
    elif ext == ".splat":
        s = read_dot_splat(path, frame)
    elif ext == ".spz":
        s = read_spz(path)
    else:
        raise ReadError(f"{os.path.basename(path)}: choose a .ply, .splat or .spz file")
    if s.n == 0:
        raise ReadError(f"{os.path.basename(path)} has no splats")
    return s


# --------------------------------------------------------------------------------------------- glTF points
GLTF_COMPONENT = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
GLTF_NORM = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}       # normalized integers -> 0..1 / -1..1
GLTF_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
GLTF_COMPRESSION = ("KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_meshopt_compression")
GLTF_RADIUS = "_RADIUS"            # Chimera3D's per-point radius (an application attribute, world metres)
GLTF_TO_ZUP = RUB_TO_C3D           # glTF is Y-up: (x, y, z) -> (x, -z, y), as Blender's glTF importer turns it
GLTF_MAX_POINTS = 50_000_000       # nodes may instance one mesh many times: never more points than this
GLTF_ZERO_BYTES = 1 << 24          # an accessor with no data behind it may hold at most max(this, 4 x the file)


def _gltf_container(data: bytes, base: str):
    """(JSON document, BIN chunk or None) of a .glb, or of a .gltf (JSON) file."""
    if data[:4] == b"glTF":
        if len(data) < 20:
            raise ReadError(f"{base} is not a valid GLB (the file is too short). export it again")
        _magic, ver, length = struct.unpack_from("<4sII", data, 0)
        if ver != 2:
            raise ReadError(f"{base} is glTF version {ver}; this add-on reads glTF 2.0")
        length = min(length, len(data))
        off, doc, binc = 12, None, None
        while off + 8 <= length:
            clen, ctype = struct.unpack_from("<II", data, off)
            off += 8
            if off + clen > len(data):
                raise ReadError(f"{base} is truncated (a GLB chunk is cut off). export it again")
            if ctype == 0x4E4F534A and doc is None:
                try:
                    doc = json.loads(data[off:off + clen].decode("utf-8").rstrip(" \x00\t\r\n"))
                except (UnicodeDecodeError, ValueError, RecursionError):
                    raise ReadError(f"{base}: the GLB's JSON is damaged. export it again") from None
            elif ctype == 0x004E4942 and binc is None:
                binc = data[off:off + clen]
            off += clen
        if doc is None:
            raise ReadError(f"{base} is not a valid GLB (no JSON chunk). export it again")
    else:
        try:
            doc = json.loads(data.decode("utf-8-sig"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            raise ReadError(f"{base} is neither a GLB nor glTF JSON. export it as .glb") from None
        binc = None
    if not isinstance(doc, dict) or not isinstance(doc.get("asset"), dict):
        raise ReadError(f"{base} is not glTF (no 'asset'). export it as .glb")
    return doc, binc


def _local_file(folder: str, uri: str) -> Tuple[Optional[str], str]:
    """A file a .gltf names, kept inside its folder (glTF URIs are relative; a file sent from another computer must
    never read this computer's other files): an absolute path or a scheme only finds a file of that name beside
    the .gltf, and '..' may not climb out. -> (path or None, '' | 'outside' | 'missing'). As Chimera3D's reader."""
    import re
    import urllib.parse
    ref = urllib.parse.unquote(str(uri)).replace("\\", "/").strip()
    if not ref:
        return None, "missing"
    root = os.path.realpath(folder or ".")
    outside = bool(re.match(r"^[A-Za-z][A-Za-z0-9+.\-]*:", ref)) or ref.startswith("/") or os.path.isabs(ref)
    cands = ([] if outside else [os.path.join(root, ref)]) + [os.path.join(root, os.path.basename(ref.rstrip("/")))]
    for c in cands:
        real = os.path.realpath(c)
        if not (real == root or real.startswith(root.rstrip(os.sep) + os.sep)):
            outside = True
            continue
        if os.path.isfile(real):
            return real, ""
    return None, "outside" if outside else "missing"


class _GltfPoints:
    """Accessors of one glTF document, every check made before anything big is allocated."""

    def __init__(self, doc: dict, binc: Optional[bytes], path: str, file_bytes: int):
        self.doc, self.bin, self.path = doc, binc, path
        self.base = os.path.basename(path)
        self.file_bytes = file_bytes
        self.buffers: Dict[int, bytes] = {}

    def damaged(self, why: str) -> ReadError:
        return ReadError(f"{self.base} is damaged ({why}). export it again")

    def item(self, key: str, i) -> dict:
        lst = self.doc.get(key)
        if not isinstance(lst, list) or not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(lst) \
                or not isinstance(lst[i], dict):
            raise self.damaged(f"{key} {i!r} is missing")
        return lst[i]

    def buffer(self, i) -> bytes:
        b = self.item("buffers", i)                    # (checks i first: an int that names a buffer)
        if i in self.buffers:
            return self.buffers[i]
        uri = b.get("uri")
        want = b.get("byteLength", 0)
        want = int(want) if isinstance(want, (int, float)) and want > 0 else 0
        if uri is None:
            if self.bin is None:
                raise self.damaged(f"buffer {i} has no data")
            data = self.bin
        elif not isinstance(uri, str):
            raise self.damaged(f"buffer {i} has a bad uri")
        elif uri.startswith("data:"):
            import base64
            import binascii
            try:
                data = base64.b64decode(uri.split(",", 1)[1])
            except (IndexError, ValueError, binascii.Error):
                raise self.damaged(f"embedded buffer {i} cannot be decoded") from None
        else:
            fp, why = _local_file(os.path.dirname(os.path.abspath(self.path)), uri)
            if fp is None and why == "outside":
                raise ReadError(f"{self.base}: buffer {i} points outside its folder ({uri}). a .gltf reads files "
                                "beside it only: copy the file next to it, or export a single .glb")
            if fp is None:
                raise ReadError(f"{self.base} needs {uri} next to it (not found). copy it there, or export a "
                                "single .glb")
            with open(fp, "rb") as fh:                 # never more than the buffer says it holds
                data = fh.read(min(want, os.path.getsize(fp))) if want else fh.read()
        if len(data) < want:
            raise ReadError(f"{self.base} is truncated (buffer {i}: {len(data):,} of {want:,} bytes). export it again")
        self.buffers[i] = data
        return data

    def _raw(self, view, offset: int, count: int, dt: np.dtype, nc: int) -> np.ndarray:
        """count rows of nc values of type dt from a bufferView (or zeros without one) -> (count, nc)."""
        elem = dt.itemsize * nc
        if view is None:
            extra = sum(len(b) for b in self.buffers.values() if b is not self.bin)
            if count * elem > max(GLTF_ZERO_BYTES, 4 * (self.file_bytes + extra)):
                raise self.damaged(f"an accessor asks for {count:,} values with no data behind them")
            return np.zeros((count, nc), dt)
        bv = self.item("bufferViews", view)
        buf = self.buffer(bv.get("buffer", 0))
        try:
            voff, vlen = int(bv.get("byteOffset", 0)), int(bv["byteLength"])
            stride = int(bv.get("byteStride") or elem)
        except (KeyError, TypeError, ValueError):
            raise self.damaged(f"bufferView {view} is incomplete") from None
        if voff < 0 or vlen < 0 or offset < 0 or stride < elem or voff + vlen > len(buf):
            raise self.damaged(f"bufferView {view} does not fit its buffer")
        start = voff + offset
        end = start + (stride * (count - 1) + elem if count else 0)
        if end > voff + vlen:
            raise self.damaged(f"an accessor runs past the end of bufferView {view}")
        if count == 0:
            return np.zeros((0, nc), dt)
        if stride == elem:
            return np.frombuffer(buf, dt, count * nc, start).reshape(count, nc)
        raw = np.frombuffer(buf, np.uint8, end - start, start)
        rows = np.lib.stride_tricks.as_strided(raw, shape=(count, elem), strides=(stride, 1))
        return np.ascontiguousarray(rows).view(dt).reshape(count, nc)

    def accessor(self, ai) -> np.ndarray:
        """An accessor as float64 (count, components): normalized integers as 0..1 (or -1..1), sparse values in."""
        acc = self.item("accessors", ai)
        ct, typ, count = acc.get("componentType"), acc.get("type"), acc.get("count")
        if not (isinstance(ct, int) and ct in GLTF_COMPONENT and isinstance(typ, str) and typ in GLTF_NCOMP and
                isinstance(count, int) and not isinstance(count, bool) and count >= 0):
            raise self.damaged(f"accessor {ai} has an unknown type or count")
        dt, nc = np.dtype(GLTF_COMPONENT[ct]), GLTF_NCOMP[typ]
        off = acc.get("byteOffset", 0)
        a = self._raw(acc.get("bufferView"), int(off) if isinstance(off, int) else -1, count, dt, nc)
        with np.errstate(invalid="ignore", over="ignore"):
            a = a.astype(np.float64)
        sp = acc.get("sparse")
        if isinstance(sp, dict):
            try:
                k = int(sp["count"])
                ii, vv = sp["indices"], sp["values"]
                it = ii["componentType"]
                if it not in (5121, 5123, 5125) or k < 0 or k > count:
                    raise ValueError
                idx = self._raw(ii["bufferView"], int(ii.get("byteOffset", 0)), k, np.dtype(GLTF_COMPONENT[it]),
                                1).reshape(-1).astype(np.int64)
                val = self._raw(vv["bufferView"], int(vv.get("byteOffset", 0)), k, dt, nc).astype(np.float64)
            except (KeyError, TypeError, ValueError):
                raise self.damaged(f"accessor {ai} has a broken sparse part") from None
            if len(idx) and (idx.min() < 0 or idx.max() >= count):
                raise self.damaged(f"accessor {ai} has sparse indices out of range")
            a[idx] = val                                   # (a is astype's own copy)
        if acc.get("normalized") and ct in GLTF_NORM:
            a = np.maximum(a / GLTF_NORM[ct], -1.0)
        return a


def _node_matrix(node: dict) -> np.ndarray:
    """A glTF node's local matrix (4x4, column vectors): 'matrix' (column-major) or translation, rotation
    (x, y, z, w) and scale."""
    if "matrix" in node:
        m = np.asarray(node["matrix"], dtype=np.float64)
        if m.shape != (16,):
            raise ValueError("matrix")
        return m.reshape(4, 4).T
    t = np.asarray(node.get("translation", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(3)
    x, y, z, w = np.asarray(node.get("rotation", (0.0, 0.0, 0.0, 1.0)), dtype=np.float64).reshape(4)
    sc = np.asarray(node.get("scale", (1.0, 1.0, 1.0)), dtype=np.float64).reshape(3)
    r = quat_to_mat([[w, x, y, z]])[0]
    m = np.eye(4)
    m[:3, :3] = r * sc[None, :]
    m[:3, 3] = t
    return m


def read_points_gltf(path: str) -> PointArrays:
    """The points of a .glb / .gltf: every primitive's vertices (POINTS primitives are what Chimera3D and splat-gen
    write; the vertices of triangles and lines count too, noted), each node's transform applied, Y-up turned
    Z-up (front -Y) as Blender's glTF importer does. Colours: COLOR_0 (linear, float or normalized bytes or
    shorts) times the material's base colour, as glTF viewers show them; radius: Chimera3D's _RADIUS attribute,
    else the point size Chimera3D keeps in the mesh's extras, times the node's scale. Draco / meshopt
    compressed points are refused (Blender's glTF import reads those as meshes)."""
    with open(path, "rb") as fh:
        data = fh.read()
    base = os.path.basename(path)
    doc, binc = _gltf_container(data, base)
    req = doc.get("extensionsRequired")
    comp = [e for e in GLTF_COMPRESSION if isinstance(req, list) and e in req]
    if comp:
        raise ReadError(f"{base} is compressed ({comp[0]}), which Import Point Cloud cannot read. export the points "
                        "without compression, or use File > Import > glTF 2.0 (a mesh of vertices)")
    g = _GltfPoints(doc, binc, path, len(data))
    nodes = doc.get("nodes") if isinstance(doc.get("nodes"), list) else []
    scenes = doc.get("scenes") if isinstance(doc.get("scenes"), list) else []
    si = doc.get("scene", 0)
    if scenes and isinstance(si, int) and 0 <= si < len(scenes) and isinstance(scenes[si], dict):
        roots = scenes[si].get("nodes", [])
    else:
        kids = {c for nd in nodes if isinstance(nd, dict) and isinstance(nd.get("children"), list)
                for c in nd["children"] if isinstance(c, int)}
        roots = [i for i in range(len(nodes)) if i not in kids]
    P, C, RAD = [], [], []
    has_col = has_rad = False
    other, total, seen = 0, 0, set()
    stack = [(i, np.eye(4)) for i in reversed(roots if isinstance(roots, list) else [])]
    while stack:
        ni, parent = stack.pop()
        if not isinstance(ni, int) or isinstance(ni, bool) or not 0 <= ni < len(nodes) or ni in seen:
            continue                                   # (a node is in the tree once; a loop is not followed)
        seen.add(ni)
        node = nodes[ni] if isinstance(nodes[ni], dict) else {}
        try:
            M = parent @ _node_matrix(node)
        except (TypeError, ValueError):
            raise g.damaged(f"node {ni} has a bad transform") from None
        if not np.isfinite(M).all():
            raise g.damaged(f"node {ni} has a transform that is not finite")
        kids = node.get("children")
        for c in reversed(kids if isinstance(kids, list) else []):
            stack.append((c, M))
        if "mesh" not in node:
            continue
        mesh = g.item("meshes", node["mesh"])
        extras = mesh.get("extras") if isinstance(mesh.get("extras"), dict) else {}
        c3d = extras.get("c3d") if isinstance(extras.get("c3d"), dict) else {}
        try:
            mesh_size = float(c3d.get("point_size", 0.0) or 0.0)
        except (TypeError, ValueError):
            mesh_size = 0.0
        kr = abs(float(np.linalg.det(M[:3, :3]))) ** (1.0 / 3.0)
        prims = mesh.get("primitives")
        for prim in prims if isinstance(prims, list) else []:
            attrs = prim.get("attributes") if isinstance(prim, dict) else None
            if not isinstance(attrs, dict) or "POSITION" not in attrs:
                continue
            ext = prim.get("extensions") if isinstance(prim.get("extensions"), dict) else {}
            pacc = g.item("accessors", attrs["POSITION"])
            if any(e in ext for e in GLTF_COMPRESSION) and "bufferView" not in pacc:
                raise ReadError(f"{base} is compressed (Draco), which Import Point Cloud cannot read. export the "
                                "points without compression, or use File > Import > glTF 2.0 (a mesh of vertices)")
            pos = g.accessor(attrs["POSITION"])
            if pos.shape[1] < 3:
                raise g.damaged("POSITION is not 3D")
            pos = pos[:, :3]
            mode = prim.get("mode", 4)
            sel = None
            if mode == 0 and "indices" in prim:            # POINTS drawn through indices
                sel = g.accessor(prim["indices"]).reshape(-1).astype(np.int64)
                sel = sel[(sel >= 0) & (sel < len(pos))]
            elif mode != 0:
                other += 1
            n = len(pos) if sel is None else len(sel)
            total += n
            if total > GLTF_MAX_POINTS:
                raise ReadError(f"{base} has more than {GLTF_MAX_POINTS:,} points (with its node copies). "
                                "thin it first (c3d downsample)")
            take = (lambda a: a) if sel is None else (lambda a: a[sel])
            P.append(take(pos) @ M[:3, :3].T + M[:3, 3])
            col = None
            if "COLOR_0" in attrs:
                col = np.clip(np.nan_to_num(g.accessor(attrs["COLOR_0"])), 0.0, 1.0)
                if col.shape[0] != len(pos) or col.shape[1] not in (3, 4):
                    raise g.damaged("COLOR_0 does not match POSITION")
                col = take(col)
                if col.shape[1] == 3:
                    col = np.concatenate([col, np.ones((len(col), 1))], axis=1)
            mat = prim.get("material")
            if isinstance(mat, int) and not isinstance(mat, bool):
                pbr = g.item("materials", mat).get("pbrMetallicRoughness")
                f = pbr.get("baseColorFactor") if isinstance(pbr, dict) else None
                try:
                    f = np.clip(np.asarray(f, dtype=np.float64).reshape(4), 0.0, 1.0) if f is not None else None
                except (TypeError, ValueError):
                    f = None
                if f is not None:
                    col = (np.ones((n, 4)) if col is None else col) * f[None, :]
            if col is not None:
                has_col = True
            C.append(col)
            rad = None
            if GLTF_RADIUS in attrs:
                r = g.accessor(attrs[GLTF_RADIUS])
                if r.shape[0] == len(pos):
                    rad = take(np.abs(np.nan_to_num(r[:, 0]))) * kr
            if rad is None and mesh_size > 0 and math.isfinite(mesh_size):
                rad = np.full(n, mesh_size * kr)
            if rad is not None:
                has_rad = True
            RAD.append(rad)
    if not P:
        raise ReadError(f"{base} has no points (no mesh with positions in its scene)")
    pos = np.concatenate(P) @ GLTF_TO_ZUP.T
    cols = None
    if has_col:
        cols = np.concatenate([c if c is not None else np.ones((len(p), 4)) for c, p in zip(C, P)])
    radii = None
    if has_rad:
        known = np.concatenate([r for r in RAD if r is not None])
        fill = float(np.median(known)) if len(known) else 0.01
        radii = np.concatenate([r if r is not None else np.full(len(p), fill) for r, p in zip(RAD, P)])
    notes = []
    if other:
        notes.append(f"vertices of {other:,} mesh or line primitive{'s' if other != 1 else ''} read as points")
    ok = np.isfinite(pos).all(axis=1)
    if not ok.all():
        notes.append(f"{int((~ok).sum()):,} points without finite coordinates dropped")
        pos = pos[ok]
        cols = None if cols is None else cols[ok]
        radii = None if radii is None else radii[ok]
    return PointArrays(positions=pos.astype(np.float32), colors=None if cols is None else cols.astype(np.float32),
                       radii=None if radii is None else radii.astype(np.float32), notes=notes)


POINT_EXTS = (".ply", ".glb", ".gltf")


def read_points(path: str) -> PointArrays:
    """A point cloud file -> PointArrays (Z-up, linear colours): .ply (read_points_ply) or .glb / .gltf
    (read_points_gltf; what splat-gen and 'c3d export ... web' write). The first bytes decide when they disagree
    with the name."""
    if not os.path.isfile(path):
        raise ReadError(f"no file at {path}")
    with open(path, "rb") as fh:
        head = fh.read(4)
    ext = os.path.splitext(path)[1].lower()
    if head == b"glTF" or (ext in (".glb", ".gltf") and not head.startswith(b"ply")):
        return read_points_gltf(path)
    if head[:3] == b"ply" or ext == ".ply":
        return read_points_ply(path)
    raise ReadError(f"{os.path.basename(path)}: choose a .ply, .glb or .gltf point cloud")


def spread_radius(positions, count: Optional[int] = None) -> float:
    """A point radius for clouds without one: about half the spacing of n points spread over the bounding
    box's visible surface."""
    p = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    n = int(count or len(p))
    if n < 2:
        return 0.01
    d = np.sort(p.max(axis=0) - p.min(axis=0))[::-1]
    area = d[0] * d[1] + d[0] * d[2] + d[1] * d[2]
    if not (math.isfinite(area) and area > 0):
        return 0.01
    return float(max(0.5 * math.sqrt(area / n), 1e-6))


def splat_quad_attributes(s: SplatArrays) -> Dict[str, np.ndarray]:
    """Arrays for the Blender splat object: positions, 'Col' (linear RGBA), 'opacity', 'scale' (quad size = 6
    sigma per axis, smallest axis last), 'rot' (w, x, y, z)."""
    sc, rot = quad_frame(s.scales, s.rotations)
    lin = srgb_to_linear(np.clip(s.colors, 0.0, 1.0))
    col = np.concatenate([lin, np.ones((s.n, 1), np.float32)], axis=1)
    return {"positions": np.ascontiguousarray(s.positions, np.float32),
            "Col": np.ascontiguousarray(col, np.float32),
            "opacity": np.ascontiguousarray(np.clip(s.opacities, 0.0, 1.0), np.float32),
            "scale": np.ascontiguousarray(sc * QUAD_SIGMAS, np.float32),
            "rot": np.ascontiguousarray(rot, np.float32)}


def back_to_front(positions, eye) -> np.ndarray:
    """Index order farthest-first from eye (the static draw order for blended splats)."""
    p = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    d = ((p - np.asarray(eye, dtype=np.float64)[None]) ** 2).sum(axis=1)
    return np.argsort(-d, kind="stable")


def front_eye(positions) -> np.ndarray:
    """A viewpoint in front of the points (-Y, the Z-up front), three bounding-box sizes from their centre:
    the eye for a stored splat order when the scene has no camera."""
    p = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    ok = np.isfinite(p).all(axis=1)
    if not ok.any():
        return np.array([0.0, -10.0, 0.0])
    lo, hi = p[ok].min(axis=0), p[ok].max(axis=0)
    ext = float(np.max(hi - lo)) or 1.0
    c = (lo + hi) / 2.0
    return np.array([c[0], lo[1] - 3.0 * ext, c[2]])

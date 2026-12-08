"""Minimal standalone writers and readers (numpy + standard library only).

Inputs are in the Chimera3D / Blender frame (Z up, metres, front -Y), as produced by build.py:

* write_points_ply  x y z float + red green blue uchar (sRGB). Blender's PLY importer reads it as is.
* write_mesh_ply    the same vertices + 'list uchar uint vertex_indices' triangles (Mixxer takes PLY with faces).
* write_splat_ply   standard 3DGS PLY, SH degree 0 (x y z nx ny nz f_dc_0..2 opacity scale_0..2 rot_0..3,
                    float32, log scales, logit opacity, quaternion w x y z). frame='opencv' (default: the usual
                    3DGS camera frame x right, y down, z forward, what SuperSplat and Blender 5.3's native splat
                    import expect) or 'z-up' (as is). A 'frame=opencv' / 'frame=z-up' header comment names it;
                    Chimera3D's PLY reader honours that comment.
* write_spz         Niantic SPZ v3 (one gzip stream, ~6 bytes per splat), converted to SPZ's RUB frame.
* png_bytes / write_png   8-bit gray / gray+alpha / RGB / RGBA PNG (Paeth filter, zlib).

All writers return the number of bytes written. Readers (read_ply, read_spz, read_png_size) are small,
for tests and hosts.
"""
from __future__ import annotations

import gzip
import math
import os
import struct
import zlib
from typing import Any, Dict, Optional

import numpy as np

from .geometry import CV_TO_C3D, SH_C0, linear_to_srgb, quat_wxyz_to_rotmat, rotmat_to_quat_wxyz
from .models import ensure_dir, tidy_sidecar

C3D_TO_RUB = CV_TO_C3D            # (x, y, z)_c3d -> (x, z, -y) = right, up, back
C3D_TO_CV = CV_TO_C3D.T            # (x, y, z)_c3d -> (x, -z, y)
SPZ_MAGIC = 0x5053474E             # "NGSP"


def _f32(a, cols=None) -> np.ndarray:
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    return a.reshape(-1, cols) if cols else a.reshape(-1)


def colors_u8(colors, n: int, linear: bool = True) -> np.ndarray:
    """(N, 3|4) float colours (linear or sRGB 0..1) or uint8 -> (N, 3) uint8 sRGB. None -> mid grey."""
    if colors is None:
        return np.full((n, 3), 180, np.uint8)
    c = np.asarray(colors)
    if n == 0:
        return np.zeros((0, 3), np.uint8)
    if c.dtype == np.uint8:
        return np.ascontiguousarray(c.reshape(n, -1)[:, :3])
    c = np.nan_to_num(np.asarray(c, np.float32).reshape(n, -1)[:, :3], nan=0.0, posinf=1.0, neginf=0.0)
    if linear:
        c = linear_to_srgb(c)
    return np.clip(np.round(c * 255.0), 0, 255).astype(np.uint8)


def _write(path: str, header: str, *blobs: bytes) -> int:
    d = os.path.dirname(os.path.abspath(path))
    ensure_dir(d)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(header.encode("ascii"))
        for b in blobs:
            fh.write(b)
    os.replace(tmp, path)
    tidy_sidecar(path)
    return os.path.getsize(path)


# --------------------------------------------------------------------------------------------- PLY
def write_points_ply(path: str, positions, colors=None, linear: bool = True,
                     comment: str = "Chimera3D splatgen points; frame z-up (Z up, front -Y); colours sRGB") -> int:
    p = _f32(positions, 3)
    n = len(p)
    rec = np.zeros(n, dtype=[("p", "<f4", (3,)), ("c", "u1", (3,))])
    rec["p"] = p
    rec["c"] = colors_u8(colors, n, linear)
    hdr = ("ply\nformat binary_little_endian 1.0\n" + (f"comment {comment}\n" if comment else "") +
           f"element vertex {n}\nproperty float x\nproperty float y\nproperty float z\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    return _write(path, hdr, rec.tobytes())


def write_mesh_ply(path: str, positions, faces, colors=None, linear: bool = True,
                   comment: str = "Chimera3D splatgen depth mesh; frame z-up (Z up, front -Y); colours sRGB") -> int:
    p = _f32(positions, 3)
    f = np.ascontiguousarray(np.asarray(faces, dtype=np.int64).reshape(-1, 3))
    n = len(p)
    if len(f) and (f.min() < 0 or f.max() >= n):
        raise ValueError("face index out of range")
    v = np.zeros(n, dtype=[("p", "<f4", (3,)), ("c", "u1", (3,))])
    v["p"] = p
    v["c"] = colors_u8(colors, n, linear)
    fc = np.zeros(len(f), dtype=[("n", "u1"), ("i", "<u4", (3,))])
    fc["n"] = 3
    fc["i"] = f.astype(np.uint32)
    hdr = ("ply\nformat binary_little_endian 1.0\n" + (f"comment {comment}\n" if comment else "") +
           f"element vertex {n}\nproperty float x\nproperty float y\nproperty float z\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\n"
           f"element face {len(f)}\nproperty list uchar uint vertex_indices\nend_header\n")
    return _write(path, hdr, v.tobytes(), fc.tobytes())


SPLAT_PROPS = ("x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
               "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")


def splat_fields(positions, scales, rotations, colors, opacities, normals=None, frame: str = "opencv") -> np.ndarray:
    """(N, 17) float32 rows in SPLAT_PROPS order with 3DGS activations undone (log scale, logit opacity,
    SH DC from sRGB colour)."""
    p = _f32(positions, 3).astype(np.float64)
    n = len(p)
    q = _f32(rotations, 4).astype(np.float64)
    nrm = np.zeros((n, 3)) if normals is None else _f32(normals, 3).astype(np.float64)
    if frame == "opencv":
        p = p @ C3D_TO_CV.T
        nrm = nrm @ C3D_TO_CV.T
        if n:
            q = rotmat_to_quat_wxyz(C3D_TO_CV[None] @ quat_wxyz_to_rotmat(q)).astype(np.float64)
    elif frame not in ("z-up", "zup", "blender", "c3d"):
        raise ValueError(f"frame must be z-up or opencv, not {frame}")
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    s = np.log(np.maximum(_f32(scales, 3).astype(np.float64), 1e-12))
    op = np.clip(_f32(opacities).astype(np.float64), 1e-6, 1 - 1e-6)
    logit = np.log(op / (1 - op))
    f_dc = (_f32(colors, 3).astype(np.float64) - 0.5) / SH_C0
    return np.concatenate([p, nrm, f_dc, logit[:, None], s, q], axis=1).astype("<f4")


def write_splat_ply(path: str, positions, scales, rotations, colors, opacities, normals=None,
                    frame: str = "opencv", comment: Optional[str] = None) -> int:
    rows = np.ascontiguousarray(splat_fields(positions, scales, rotations, colors, opacities, normals, frame))
    fr = "opencv (x right, y down, z forward)" if frame == "opencv" else "z-up (Z up, front -Y)"
    comment = comment or f"Chimera3D splatgen 3DGS SH0; frame={fr}"
    hdr = ("ply\nformat binary_little_endian 1.0\n" + f"comment {comment}\n" + f"element vertex {len(rows)}\n" +
           "".join(f"property float {nm}\n" for nm in SPLAT_PROPS) + "end_header\n")
    return _write(path, hdr, rows.tobytes())


_PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "<i2", "int16": "<i2",
              "ushort": "<u2", "uint16": "<u2", "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
              "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8"}


def read_ply(path: str) -> Dict[str, Any]:
    """Binary little-endian PLY -> {'comments', 'vertex': structured array, 'faces': (F, 3) or None}.
    Faces must be triangles (as written here)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    end = raw.find(b"end_header\n")
    if not raw.startswith(b"ply") or end < 0:
        raise ValueError(f"{path} is not a PLY file")
    lines = raw[:end].decode("ascii", "replace").splitlines()
    if "format binary_little_endian 1.0" not in lines:
        raise ValueError("only binary_little_endian PLY is supported here")
    elements, comments = [], []
    for ln in lines[1:]:
        t = ln.split()
        if not t:
            continue
        if t[0] == "comment":
            comments.append(ln[8:])
        elif t[0] == "element":
            elements.append({"name": t[1], "count": int(t[2]), "props": []})
        elif t[0] == "property":
            elements[-1]["props"].append(t[1:])
    off = end + len(b"end_header\n")
    out: Dict[str, Any] = {"comments": comments, "vertex": None, "faces": None}
    for el in elements:
        if any(p[0] == "list" for p in el["props"]):
            ct, it = _PLY_TYPES[el["props"][0][1]], _PLY_TYPES[el["props"][0][2]]
            dt = np.dtype([("n", ct), ("i", it, (3,))])
            arr = np.frombuffer(raw, dt, el["count"], off)
            if el["count"] and not (arr["n"] == 3).all():
                raise ValueError("only triangle faces are supported here")
            out["faces"] = arr["i"].astype(np.int64)
        else:
            dt = np.dtype([(p[1], _PLY_TYPES[p[0]]) for p in el["props"]])
            arr = np.frombuffer(raw, dt, el["count"], off)
            out[el["name"]] = arr
        off += arr.nbytes
    return out


# --------------------------------------------------------------------------------------------- SPZ
def write_spz(path: str, positions, scales, rotations, colors, opacities, fractional_bits: int = 12,
              level: int = 6) -> int:
    """Niantic SPZ v3 (legacy gzip stream; read by SPZ >= v3 readers: Blender 5.3, Spark, SuperSplat,
    splat-transform). Layout: 16-byte header <IIIBBBB> then positions (3 x int24), alphas, colours,
    log-scales, smallest-three rotations, all gzipped. SPZ's frame is RUB, converted from Z-up here.
    Positions are 24-bit fixed point: 12 fractional bits cover +-2048 m; bigger scenes get fewer fractional
    bits (stored in the header, so every reader decodes them), never an error."""
    xyz = _f32(positions, 3).astype(np.float64) @ C3D_TO_RUB.T
    n = len(xyz)
    if n and not np.isfinite(xyz).all():
        raise ValueError("splat positions contain NaN or infinity")
    q = _f32(rotations, 4).astype(np.float64)
    if n:
        q = rotmat_to_quat_wxyz(C3D_TO_RUB[None] @ quat_wxyz_to_rotmat(q)).astype(np.float64)
    qx = np.stack([q[:, 1], q[:, 2], q[:, 3], q[:, 0]], 1) if n else np.zeros((0, 4))   # SPZ order x, y, z, w
    big = float(np.abs(xyz).max(initial=0.0))
    fractional_bits = int(min(max(int(fractional_bits), 0), 23))
    while fractional_bits > 0 and big * float(1 << fractional_bits) >= (1 << 23) - 1:
        fractional_bits -= 1
    fixed = np.round(xyz * float(1 << fractional_bits)).astype(np.int64)
    if np.abs(fixed).max(initial=0) >= (1 << 23):
        raise ValueError(f"positions exceed +-{1 << 23} units, more than SPZ can store; scale the scene down")
    pos = np.empty((n, 3, 3), np.uint8)
    for b in range(3):
        pos[:, :, b] = (fixed >> (8 * b)) & 0xFF
    alpha = np.clip(np.round(np.clip(_f32(opacities).astype(np.float64), 0, 1) * 255.0), 0, 255).astype(np.uint8)
    f_dc = (_f32(colors, 3).astype(np.float64) - 0.5) / SH_C0
    color = np.clip(np.round(f_dc * (0.15 * 255.0) + 127.5), 0, 255).astype(np.uint8)
    log_s = np.log(np.maximum(_f32(scales, 3).astype(np.float64), 1e-12))
    scale = np.clip(np.round((log_s + 10.0) * 16.0), 0, 255).astype(np.uint8)
    qx /= np.maximum(np.linalg.norm(qx, axis=1, keepdims=True), 1e-12)
    il = np.argmax(np.abs(qx), axis=1) if n else np.zeros(0, np.int64)
    neg = qx[np.arange(n), il] < 0
    comp = il.astype(np.uint64)
    for i in range(4):
        sel = il != i
        negbit = ((qx[:, i] < 0) ^ neg).astype(np.uint64)
        mag = np.minimum(511.0 * np.abs(qx[:, i]) / math.sqrt(0.5) + 0.5, 511.0).astype(np.uint64)
        comp = np.where(sel, (comp << np.uint64(10)) | (negbit << np.uint64(9)) | mag, comp)
    rot = np.stack([(comp >> np.uint64(8 * b)) & np.uint64(0xFF) for b in range(4)], 1).astype(np.uint8)
    header = struct.pack("<IIIBBBB", SPZ_MAGIC, 3, n, 0, fractional_bits, 0, 0)
    raw = header + pos.tobytes() + alpha.tobytes() + color.tobytes() + scale.tobytes() + rot.tobytes()
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(gzip.compress(raw, compresslevel=level, mtime=0))
    os.replace(tmp, path)
    tidy_sidecar(path)
    return os.path.getsize(path)


def read_spz(path: str) -> Dict[str, np.ndarray]:
    """Reader for SPZ v2/v3 gzip files with SH degree 0. Returns Chimera3D-frame positions, linear scales,
    (w, x, y, z) rotations, sRGB colours and opacities."""
    with gzip.open(path, "rb") as fh:
        raw = fh.read()
    magic, ver, n, shd, fb, _flags, _ = struct.unpack_from("<IIIBBBB", raw, 0)
    if magic != SPZ_MAGIC or ver not in (2, 3) or shd != 0:
        raise ValueError("not an SPZ v2/v3 file with SH degree 0")
    o = 16
    pos = np.frombuffer(raw, np.uint8, n * 9, o).reshape(n, 3, 3).astype(np.int64)
    o += n * 9
    v = pos[:, :, 0] | (pos[:, :, 1] << 8) | (pos[:, :, 2] << 16)
    v = np.where(v & 0x800000, v - (1 << 24), v)
    xyz = v / float(1 << fb)
    alpha = np.frombuffer(raw, np.uint8, n, o) / 255.0
    o += n
    f_dc = (np.frombuffer(raw, np.uint8, n * 3, o).reshape(n, 3) / 255.0 - 0.5) / 0.15
    o += n * 3
    log_s = np.frombuffer(raw, np.uint8, n * 3, o).reshape(n, 3) / 16.0 - 10.0
    o += n * 3
    if ver == 2:
        xyz3 = np.frombuffer(raw, np.uint8, n * 3, o).reshape(n, 3) / 127.5 - 1.0
        w = np.sqrt(np.maximum(1.0 - (xyz3 ** 2).sum(1), 0.0))
        q = np.concatenate([xyz3, w[:, None]], 1)
    else:
        comp = np.frombuffer(raw, "<u4", n, o).astype(np.uint64)
        il = (comp >> np.uint64(30)).astype(np.int64)
        q = np.zeros((n, 4))
        c = comp.copy()
        sq = np.zeros(n)
        for i in (3, 2, 1, 0):
            sel = il != i
            mag = (c & np.uint64(511)).astype(np.float64) / 511.0 * math.sqrt(0.5)
            negbit = ((c >> np.uint64(9)) & np.uint64(1)).astype(bool)
            val = np.where(negbit, -mag, mag)
            q[:, i] = np.where(sel, val, 0.0)
            sq += np.where(sel, val * val, 0.0)
            c = np.where(sel, c >> np.uint64(10), c)
        q[np.arange(n), il] = np.sqrt(np.maximum(1.0 - sq, 0.0))
    wxyz = np.stack([q[:, 3], q[:, 0], q[:, 1], q[:, 2]], 1)
    if n:
        wxyz = rotmat_to_quat_wxyz(C3D_TO_RUB.T[None] @ quat_wxyz_to_rotmat(wxyz))
    return {"positions": (xyz @ C3D_TO_RUB).astype(np.float32), "scales": np.exp(log_s).astype(np.float32),
            "rotations": np.asarray(wxyz, np.float32), "colors": (0.5 + SH_C0 * f_dc).astype(np.float32),
            "opacities": alpha.astype(np.float32)}


# --------------------------------------------------------------------------------------------- PNG
def png_bytes(img, level: int = 6) -> bytes:
    """(H, W[, C]) uint8 (or float 0..1) -> PNG bytes. C: 1 gray, 2 gray+alpha, 3 RGB, 4 RGBA."""
    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = np.clip(np.round(np.nan_to_num(a.astype(np.float32)) * 255.0), 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = a[..., None]
    h, w, c = a.shape
    if c not in (1, 2, 3, 4) or h < 1 or w < 1:
        raise ValueError(f"cannot write a PNG from shape {a.shape}")
    x = a.reshape(h, w * c).astype(np.int16)
    left = np.zeros_like(x)
    left[:, c:] = x[:, :-c]
    up = np.zeros_like(x)
    up[1:] = x[:-1]
    ul = np.zeros_like(x)
    ul[1:, c:] = x[:-1, :-c]
    p = left + up - ul
    pa, pb, pc = np.abs(p - left), np.abs(p - up), np.abs(p - ul)
    pred = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, ul))
    filt = ((x - pred) & 0xFF).astype(np.uint8)
    raw = np.concatenate([np.full((h, 1), 4, np.uint8), filt], axis=1).tobytes()   # filter 4 = Paeth

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ctype = {1: 0, 2: 4, 3: 2, 4: 6}[c]
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raw, level)) + chunk(b"IEND", b""))


def write_png(path: str, img, level: int = 6) -> int:
    data = png_bytes(img, level)
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)
    tidy_sidecar(path)
    return len(data)


def read_png_size(data_or_path) -> tuple:
    """(width, height, channels) from PNG bytes or a path (IHDR only)."""
    if isinstance(data_or_path, (bytes, bytearray)):
        head = bytes(data_or_path[:33])
    else:
        with open(data_or_path, "rb") as fh:
            head = fh.read(33)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    w, h, _bits, ctype = struct.unpack(">IIBB", head[16:26])
    return w, h, {0: 1, 4: 2, 2: 3, 6: 4}.get(ctype, 0)

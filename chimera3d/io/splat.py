"""Gaussian-splat files: antimatter15 ``.splat`` and Niantic ``.spz``.

``.splat`` (32 bytes per splat, little endian, no header): position 3 x float32, linear scale
3 x float32, RGBA uint8 (colour = 0.5 + C0 * f_dc, alpha = opacity), quaternion uint8
(w, x, y, z) * 128 + 128.  Written largest-first like antimatter15's convert.py.  It is a straight
repack of a 3DGS PLY, so it follows the same frame rule: OpenCV by default, ``frame='zup'`` = as-is.

``.spz`` (Niantic, MIT): gzip of a 16-byte header ``<IIIBBBB`` (magic 'NGSP', version, count,
SH degree, fractional bits, flags, reserved) then positions (24-bit fixed point; v1: float16),
alphas, colours, scales, rotations (v3: "smallest three" in 4 bytes; v1/v2: x,y,z bytes) and SH.
Its canonical frame is RUB (= glTF): (x, y, z) -> c3d (x, -z, y).  We write v3 (readable by
Blender 5.3, Spark, SuperSplat, splat-transform).  v4 (zstd streams) is not read.
"""
from __future__ import annotations

import gzip
import math
import os
import struct
import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..scene import C3DError, Obj, Scene, Splats
from . import convert as cv

SPLAT_DTYPE = np.dtype([("p", "<f4", (3,)), ("s", "<f4", (3,)), ("c", "u1", (4,)), ("r", "u1", (4,))])
SPZ_MAGIC = 0x5053474E
COLOR_SCALE = 0.15


# --------------------------------------------------------------------------
# .splat
# --------------------------------------------------------------------------

def read_splat(path: str, name: Optional[str] = None, frame: str = "auto", **_) -> Scene:
    with open(path, "rb") as fh:
        data = fh.read()
    base = os.path.basename(path)
    if len(data) == 0:
        raise C3DError(f"{base} is empty")
    if len(data) % 32:
        raise C3DError(f"{base} is not a .splat file (size {len(data):,} is not a multiple of 32 bytes)")
    rec = np.frombuffer(data, SPLAT_DTYPE)
    q = (rec["r"].astype(np.float64) - 128.0) / 128.0
    s = Splats(positions=rec["p"], scales=np.abs(rec["s"]), rotations=cv.quat_normalize(q),
               colors=rec["c"][:, :3] / 255.0, opacities=rec["c"][:, 3] / 255.0)
    fr = "opencv" if (frame or "auto") == "auto" else frame
    m = cv.frame_matrix(fr, to_c3d=True)
    if not np.allclose(m, np.eye(3)):
        s = cv.rotate_splats(s, m)
    sc = Scene()
    sc.add(Obj(name=cv.safe_name(name or os.path.splitext(base)[0], "splats"), kind="splats", data=s))
    sc.meta["io_frame"] = fr
    if (frame or "auto") == "auto":
        sc.meta["io_notes"] = [".splat axes read as OpenCV (y down, z forward); if it looks wrong, "
                               "load it again with --frame zup"]
    return sc


def splat_bytes(s: Splats, frame: str = "opencv") -> bytes:
    fr = "opencv" if (frame or "auto") == "auto" else frame
    m = cv.frame_matrix(fr, to_c3d=False)
    if not np.allclose(m, np.eye(3)):
        s = cv.rotate_splats(s, m)
    n = s.n_splats
    sc = np.abs(s.scales.astype(np.float64))
    op = np.clip(s.opacities.astype(np.float64), 0, 1)
    order = np.argsort(-(np.prod(sc, axis=1) * op), kind="stable")
    rec = np.zeros(n, dtype=SPLAT_DTYPE)
    rec["p"] = np.nan_to_num(s.positions[order])
    rec["s"] = sc[order]
    rgba = np.concatenate([np.clip(s.colors[order], 0, 1), op[order, None]], axis=1)
    rec["c"] = np.clip(np.round(np.nan_to_num(rgba) * 255.0), 0, 255).astype(np.uint8)
    q = cv.quat_normalize(s.rotations[order]) if n else np.zeros((0, 4))
    rec["r"] = np.clip(np.round(q * 128.0 + 128.0), 0, 255).astype(np.uint8)
    return rec.tobytes()


# --------------------------------------------------------------------------
# .spz
# --------------------------------------------------------------------------

SPZ_HEADER = struct.Struct("<IIIBBBB")
SPZ_SLACK = 1 << 20            # bytes a stream may carry past its splats (extensions); more is damage
SPZ_MAX_RATIO = 64             # real splats compress 1.5-4x; a header that needs a far bigger expansion lies


def spz_size(ver: int, n: int, shd: int) -> int:
    """Bytes of an uncompressed SPZ: the 16-byte header and n splats of this version and SH degree."""
    k = (shd + 1) ** 2 - 1
    return 16 + n * ((6 if ver == 1 else 9) + 1 + 3 + 3 + (4 if ver >= 3 else 3) + 3 * k)


def _spz_payload(data: bytes, base: str) -> bytes:
    """The uncompressed SPZ, read in steps so a damaged or hostile stream cannot use more memory than
    its splats need: the 16-byte header first, then at most what the header's splat count asks for
    (plus a little room); a stream that runs on past that is damaged."""
    if data[:4] == b"NGSP":
        raise C3DError(f"{base} is SPZ v4 (zstd), which Chimera3D cannot read yet. "
                       f"Convert it to SPZ v3 or a .ply (e.g. splat-transform --spz-version 3)")
    if data[:2] != b"\x1f\x8b":
        raise C3DError(f"{base} is not an .spz file (no gzip header)")
    broken = C3DError(f"{base} is a damaged .spz (gzip stream broken). Re-export it")
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)          # gzip wrapper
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
            raise C3DError(f"{base} is damaged: its header claims {n:,} splats ({need:,} bytes), far more than "
                           f"a {len(data):,}-byte file can hold. Re-export it")
        parts, got = [head], len(head)
        limit = need + SPZ_SLACK
        while not d.eof:
            room = limit - got
            chunk = d.decompress(d.unconsumed_tail, min(room, 1 << 24) if room > 0 else 1)
            if chunk and room <= 0:
                raise C3DError(f"{base} is damaged: it holds more data than its {n:,} splats need. Re-export it")
            if not chunk and not d.eof:          # the input ran out before the stream's end marker
                raise broken
            parts.append(chunk)
            got += len(chunk)
    except zlib.error:
        raise broken from None
    return b"".join(parts)


def _unpack_smallest_three(comp: np.ndarray) -> np.ndarray:
    """uint32 -> (N,4) quaternion in SPZ order (x, y, z, w)."""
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


def _pack_smallest_three(qx: np.ndarray) -> np.ndarray:
    """(N,4) unit quaternions in SPZ order (x, y, z, w) -> uint32."""
    n = len(qx)
    il = np.argmax(np.abs(qx), axis=1)
    neg = qx[np.arange(n), il] < 0
    comp = il.astype(np.uint64)
    for i in range(4):
        sel = il != i
        negbit = ((qx[:, i] < 0) ^ neg).astype(np.uint64)
        mag = np.minimum(np.floor(511.0 * np.abs(qx[:, i]) / math.sqrt(0.5) + 0.5), 511).astype(np.uint64)
        comp = np.where(sel, (comp << np.uint64(10)) | (negbit << np.uint64(9)) | mag, comp)
    return comp.astype(np.uint32)


def read_spz(path: str, name: Optional[str] = None, **_) -> Scene:
    with open(path, "rb") as fh:
        data = fh.read()
    base = os.path.basename(path)
    raw = _spz_payload(data, base)
    if len(raw) < 16:
        raise C3DError(f"{base} is not an .spz file (header too short)")
    magic, ver, n, shd, fb, flags, _r = struct.unpack_from("<IIIBBBB", raw, 0)
    if magic != SPZ_MAGIC:
        raise C3DError(f"{base} is not an .spz file (bad magic)")
    if ver not in (1, 2, 3):
        raise C3DError(f"{base} is SPZ version {ver}; Chimera3D reads versions 1-3")
    if shd > 3:
        raise C3DError(f"{base} has SH degree {shd}; Chimera3D reads degree 0-3")
    k = (shd + 1) ** 2 - 1
    pos_bytes = 6 if ver == 1 else 9
    rot_bytes = 4 if ver >= 3 else 3
    need = spz_size(ver, n, shd)
    if len(raw) < need:
        raise C3DError(f"{base} is truncated ({len(raw):,} of {need:,} bytes). Re-export it")
    o = 16
    if ver == 1:
        xyz = np.frombuffer(raw, "<f2", n * 3, o).reshape(n, 3).astype(np.float64)
    else:
        b = np.frombuffer(raw, np.uint8, n * 9, o).reshape(n, 3, 3).astype(np.int64)
        v = b[:, :, 0] | (b[:, :, 1] << 8) | (b[:, :, 2] << 16)
        v = np.where(v & 0x800000, v - (1 << 24), v)
        xyz = v / float(1 << fb)
    o += n * pos_bytes
    alpha = np.frombuffer(raw, np.uint8, n, o) / 255.0
    o += n
    f_dc = (np.frombuffer(raw, np.uint8, n * 3, o).reshape(n, 3) / 255.0 - 0.5) / COLOR_SCALE
    o += n * 3
    logs = np.frombuffer(raw, np.uint8, n * 3, o).reshape(n, 3) / 16.0 - 10.0
    o += n * 3
    if ver >= 3:
        qx = _unpack_smallest_three(np.frombuffer(raw, "<u4", n, o))
    else:
        xyz_q = np.frombuffer(raw, np.uint8, n * 3, o).reshape(n, 3) / 127.5 - 1.0
        w = np.sqrt(np.maximum(0.0, 1.0 - (xyz_q ** 2).sum(axis=1)))
        qx = np.concatenate([xyz_q, w[:, None]], axis=1)
    o += n * rot_bytes
    sh = None
    if k:
        sh = ((np.frombuffer(raw, np.uint8, n * k * 3, o).reshape(n, k, 3).astype(np.float32) - 128.0) / 128.0)
    rot = cv.quat_normalize(np.stack([qx[:, 3], qx[:, 0], qx[:, 1], qx[:, 2]], axis=1))
    s = Splats(positions=xyz, scales=np.exp(logs), rotations=rot,
               colors=np.clip(0.5 + cv.SH_C0 * f_dc, 0, 1), opacities=alpha, sh_rest=sh)
    s = cv.rotate_splats(s, cv.RUB_TO_C3D)
    sc = Scene()
    sc.add(Obj(name=cv.safe_name(name or os.path.splitext(base)[0], "splats"), kind="splats", data=s))
    if flags & 1:
        sc.meta.setdefault("io_notes", []).append("antialiased splats (mip filter) flag ignored")
    return sc


def spz_bytes(s: Splats, compresslevel: int = 6) -> bytes:
    """SPZ v3 (gzip). Positions use up to 12 fractional bits (fewer for scenes wider than +-2 km).
    gzip level 6 (as splatgen's write_spz): level 9 takes about 10x as long on splats with SH bands
    (58 s against 5 s for a million) for a file about 3% smaller."""
    s = cv.rotate_splats(s, cv.C3D_TO_RUB)
    n = s.n_splats
    xyz = np.nan_to_num(s.positions.astype(np.float64))
    amax = float(np.abs(xyz).max()) if n else 0.0
    fb = 12
    while fb > 0 and amax * (1 << fb) >= (1 << 23) - 1:
        fb -= 1
    if amax * (1 << fb) >= (1 << 23) - 1:
        raise C3DError("splat positions are too far from the origin for .spz (over 8,000 km). center them first")
    fixed = np.round(xyz * float(1 << fb)).astype(np.int64)
    pos = np.empty((n, 3, 3), np.uint8)
    for b in range(3):
        pos[:, :, b] = (fixed >> (8 * b)) & 0xFF
    alpha = np.clip(np.round(np.clip(s.opacities.astype(np.float64), 0, 1) * 255.0), 0, 255).astype(np.uint8)
    f_dc = (np.clip(s.colors.astype(np.float64), 0, 1) - 0.5) / cv.SH_C0
    color = np.clip(np.round(f_dc * (COLOR_SCALE * 255.0) + 127.5), 0, 255).astype(np.uint8)
    logs = np.log(np.maximum(np.abs(s.scales.astype(np.float64)), 1e-30))
    scale = np.clip(np.round((logs + 10.0) * 16.0), 0, 255).astype(np.uint8)
    q = cv.quat_normalize(s.rotations) if n else np.zeros((0, 4))
    qx = np.stack([q[:, 1], q[:, 2], q[:, 3], q[:, 0]], axis=1)
    rot = _pack_smallest_three(qx).astype("<u4")
    shd, sh_b = 0, b""
    if s.sh_rest is not None and s.sh_rest.ndim == 3 and s.sh_rest.shape[0] == n:
        k = s.sh_rest.shape[1]
        shd = {3: 1, 8: 2, 15: 3}.get(k, 0)
        if shd:
            v = np.round(np.nan_to_num(s.sh_rest.astype(np.float64)) * 128.0) + 128.0
            bucket = np.full(k, 16.0)          # 4 bits for degree 2-3 coefficients
            bucket[:3] = 8.0                   # 5 bits for degree 1
            v = np.floor((v + bucket[None, :, None] / 2) / bucket[None, :, None]) * bucket[None, :, None]
            sh_b = np.clip(v, 0, 255).astype(np.uint8).tobytes()
    header = struct.pack("<IIIBBBB", SPZ_MAGIC, 3, n, shd, fb, 0, 0)
    raw = header + pos.tobytes() + alpha.tobytes() + color.tobytes() + scale.tobytes() + rot.tobytes() + sh_b
    return gzip.compress(raw, compresslevel=compresslevel, mtime=0)


# --------------------------------------------------------------------------
# writers used by save_file
# --------------------------------------------------------------------------

def _gather_splats(scene: Scene, objs: List[Obj], fmt: str) -> Tuple[Splats, Dict]:
    g = cv.gather(scene, objs)
    if g["mesh"]:
        raise C3DError(f"a .{fmt} file holds only splats, not meshes. use .glb or .ply for "
                       f"{', '.join(o.name for o, _ in g['mesh'][:3])}")
    items = [d for _, d in g["splats"]] + [cv.points_to_splats(d) for _, d in g["points"]]
    if not items:
        raise C3DError(f"nothing to write: a .{fmt} file needs splats (or points)")
    info = {"kind": "splats"}
    if g["points"]:
        info["note"] = "points written as round splats"
    s = cv.merge_splats(items)
    info["splats"] = s.n_splats
    return s, info


def write_splat(scene: Scene, objs: List[Obj], stem: str, frame: str = "opencv", **_):
    s, info = _gather_splats(scene, objs, "splat")
    fr = "opencv" if (frame or "auto") == "auto" else frame
    info["frame"] = "zup" if np.allclose(cv.frame_matrix(fr), np.eye(3)) else "opencv"
    if s.sh_rest is not None and s.sh_rest.size:
        info["note"] = ".splat keeps base colours only (view-dependent SH dropped); .spz or .ply keep it"
    return {stem + ".splat": splat_bytes(s, fr)}, info


def write_spz(scene: Scene, objs: List[Obj], stem: str, **_):
    s, info = _gather_splats(scene, objs, "spz")
    return {stem + ".spz": spz_bytes(s)}, info

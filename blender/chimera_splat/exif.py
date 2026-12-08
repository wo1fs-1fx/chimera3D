"""EXIF orientation and 35 mm focal length of JPEG, PNG and WebP photos (standard library + numpy; no bpy).

Blender's image loader ignores EXIF, so a phone photo taken upright arrives on its side. Chimera3D reads photos
with Pillow (ImageOps.exif_transpose), so the add-on applies the same orientation to Blender's pixels, and
passes the lens (FocalLengthIn35mmFilm) on as a field-of-view hint, as splatgen.image_io.fov_from_exif does.
TIFF is left alone (its orientation tag is handled differently by different readers).
"""
from __future__ import annotations

import math
import os
import struct
import zlib
from typing import Optional

import numpy as np

FULL_FRAME_DIAG_MM = 43.2666            # the same constant as splatgen.image_io
TAG_ORIENTATION = 0x0112
TAG_EXIF_IFD = 0x8769
TAG_FOCAL_35MM = 0xA405
_TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}
_MAX_SEGMENTS = 4096


def _ifd(tiff: bytes, off: int, e: str) -> dict:
    """Entries of one IFD -> {tag: first value} (SHORT / LONG values only; others are skipped)."""
    out = {}
    if off < 8 or off + 2 > len(tiff):
        return out
    n = struct.unpack_from(e + "H", tiff, off)[0]
    for i in range(min(n, 512)):
        p = off + 2 + 12 * i
        if p + 12 > len(tiff):
            break
        tag, typ, count = struct.unpack_from(e + "HHI", tiff, p)
        if count < 1 or typ not in _TYPE_SIZE:
            continue
        if _TYPE_SIZE[typ] * count <= 4:
            vp = p + 8
        else:
            vp = struct.unpack_from(e + "I", tiff, p + 8)[0]
            if vp + _TYPE_SIZE[typ] > len(tiff):
                continue
        if typ == 3:
            out[tag] = struct.unpack_from(e + "H", tiff, vp)[0]
        elif typ in (4, 9):
            out[tag] = struct.unpack_from(e + ("I" if typ == 4 else "i"), tiff, vp)[0]
        elif typ in (5, 10):
            num, den = struct.unpack_from(e + ("II" if typ == 5 else "ii"), tiff, vp)
            out[tag] = num / den if den else 0.0
        elif typ in (1, 7):
            out[tag] = tiff[vp]
    return out


def parse_tiff(tiff: bytes) -> dict:
    """TIFF-structured EXIF data (as in a JPEG APP1 after 'Exif\\0\\0') -> {'orientation', 'focal_35mm'}."""
    info = {"orientation": 1, "focal_35mm": None}
    if tiff[:6] == b"Exif\x00\x00":
        tiff = tiff[6:]
    if len(tiff) < 8 or tiff[:2] not in (b"II", b"MM"):
        return info
    e = "<" if tiff[:2] == b"II" else ">"
    if struct.unpack_from(e + "H", tiff, 2)[0] != 42:
        return info
    try:
        ifd0 = _ifd(tiff, struct.unpack_from(e + "I", tiff, 4)[0], e)
        o = int(ifd0.get(TAG_ORIENTATION, 1))
        info["orientation"] = o if 1 <= o <= 8 else 1
        f35 = ifd0.get(TAG_FOCAL_35MM)
        if TAG_EXIF_IFD in ifd0:
            f35 = _ifd(tiff, int(ifd0[TAG_EXIF_IFD]), e).get(TAG_FOCAL_35MM) or f35
        if f35:
            info["focal_35mm"] = float(f35)
    except (struct.error, IndexError, ValueError):
        pass
    return info


def _jpeg_exif(fh) -> Optional[bytes]:
    fh.seek(2)
    for _ in range(_MAX_SEGMENTS):
        head = fh.read(2)
        if len(head) < 2 or head[0] != 0xFF:
            return None
        marker = head[1]
        if marker == 0xFF:                           # fill byte
            fh.seek(-1, os.SEEK_CUR)
            continue
        if marker in (0x01, 0xD8) or 0xD0 <= marker <= 0xD7:
            continue
        if marker in (0xD9, 0xDA):                   # end of image / start of scan: no EXIF before the pixels
            return None
        raw = fh.read(2)
        if len(raw) < 2:
            return None
        size = struct.unpack(">H", raw)[0] - 2
        if size < 0:
            return None
        if marker == 0xE1:
            data = fh.read(size)
            if data.startswith(b"Exif\x00\x00"):
                return data[6:]
        else:
            fh.seek(size, os.SEEK_CUR)
    return None


def _png_exif(fh) -> Optional[bytes]:
    fh.seek(8)
    for _ in range(_MAX_SEGMENTS):
        head = fh.read(8)
        if len(head) < 8:
            return None
        size, kind = struct.unpack(">I4s", head)
        if kind == b"eXIf":
            return fh.read(size)
        if kind == b"IEND":
            return None
        fh.seek(size + 4, os.SEEK_CUR)
    return None


def _webp_exif(fh) -> Optional[bytes]:
    fh.seek(12)
    for _ in range(_MAX_SEGMENTS):
        head = fh.read(8)
        if len(head) < 8:
            return None
        kind, size = struct.unpack("<4sI", head)
        if kind == b"EXIF":
            return fh.read(size)
        fh.seek(size + (size & 1), os.SEEK_CUR)
    return None


def read_photo_exif(source) -> dict:
    """{'orientation': 1..8, 'focal_35mm': float or None} of a JPEG, PNG or WebP file (a path, bytes or a binary
    file object). Anything else, or a file without EXIF, -> orientation 1, focal_35mm None."""
    import io
    info = {"orientation": 1, "focal_35mm": None}
    try:
        if isinstance(source, (bytes, bytearray, memoryview)):
            fh, close = io.BytesIO(bytes(source)), True
        elif hasattr(source, "read"):
            fh, close = source, False
        else:
            fh, close = open(source, "rb"), True
    except OSError:
        return info
    try:
        sig = fh.read(12)
        if sig[:2] == b"\xff\xd8":
            tiff = _jpeg_exif(fh)
        elif sig[:8] == b"\x89PNG\r\n\x1a\n":
            tiff = _png_exif(fh)
        elif sig[:4] == b"RIFF" and sig[8:12] == b"WEBP":
            tiff = _webp_exif(fh)
        else:
            tiff = None
        return parse_tiff(tiff) if tiff else info
    except (OSError, struct.error, ValueError):
        return info
    finally:
        if close:
            fh.close()


def apply_orientation(a, orientation: int) -> np.ndarray:
    """An (H, W, ...) image, row 0 = top, turned upright for its EXIF orientation (what Pillow's
    ImageOps.exif_transpose does)."""
    a = np.asarray(a)
    o = int(orientation or 1)
    if o == 2:
        return a[:, ::-1]
    if o == 3:
        return a[::-1, ::-1]
    if o == 4:
        return a[::-1]
    if o == 5:
        return np.swapaxes(a, 0, 1)
    if o == 6:
        return np.rot90(a, -1)
    if o == 7:
        return np.swapaxes(a, 0, 1)[::-1, ::-1]
    if o == 8:
        return np.rot90(a, 1)
    return a


def fov_x_from_35mm(focal_35mm, width: int, height: int) -> Optional[float]:
    """Horizontal field of view (degrees) of an upright width x height photo from its 35 mm equivalent focal
    length (splatgen.image_io.fov_from_exif), or None when the value is implausible."""
    try:
        f35 = float(focal_35mm)
    except (TypeError, ValueError):
        return None
    if not (8.0 <= f35 <= 1200.0) or width < 1 or height < 1:
        return None
    half_diag = math.atan(FULL_FRAME_DIAG_MM / 2.0 / f35)
    return math.degrees(2.0 * math.atan(math.tan(half_diag) * width / math.hypot(width, height)))


def exif_focal_35mm(focal_35mm) -> bytes:
    """Minimal TIFF-structured EXIF (big-endian) holding only FocalLengthIn35mmFilm in the Exif IFD."""
    f = max(1, min(65535, int(round(float(focal_35mm)))))
    ifd0 = struct.pack(">H", 1) + struct.pack(">HHII", TAG_EXIF_IFD, 4, 1, 26) + struct.pack(">I", 0)
    sub = struct.pack(">H", 1) + struct.pack(">HHI", TAG_FOCAL_35MM, 3, 1) + struct.pack(">HH", f, 0) + \
        struct.pack(">I", 0)
    return b"MM\x00\x2a" + struct.pack(">I", 8) + ifd0 + sub


def png_with_exif(png: bytes, tiff: bytes) -> bytes:
    """PNG bytes with an eXIf chunk inserted right after IHDR."""
    if png[:8] != b"\x89PNG\r\n\x1a\n" or png[12:16] != b"IHDR":
        raise ValueError("not a PNG")
    end = 8 + 8 + struct.unpack(">I", png[8:12])[0] + 4
    chunk = struct.pack(">I", len(tiff)) + b"eXIf" + tiff + \
        struct.pack(">I", zlib.crc32(b"eXIf" + tiff) & 0xFFFFFFFF)
    return png[:end] + chunk + png[end:]

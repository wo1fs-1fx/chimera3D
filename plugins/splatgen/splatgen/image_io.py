"""Image files <-> numpy arrays with Pillow.

The only module in this package that imports Pillow. Hosts without Pillow (Blender) load pictures their own
way and pass arrays to the core: (H, W, 3|4), sRGB, row 0 = top (Blender's Image.pixels are bottom-up:
flip them with ``a[::-1]``).
"""
from __future__ import annotations

import difflib
import math
import os
from typing import Any, Dict, Tuple

import numpy as np

from .models import SplatgenError, ensure_dir, tidy_sidecar

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".tga")
FULL_FRAME_DIAG_MM = 43.2666


def _pil():
    try:
        from PIL import Image, ImageOps  # noqa: PLC0415
    except ImportError:
        raise SplatgenError("Pillow is not installed here: pass the picture as an array instead")
    return Image, ImageOps


def find_image(path: str) -> str:
    """Absolute path of an existing image, or an error that suggests near misses in the same folder."""
    p = os.path.abspath(os.path.expanduser(str(path)))
    if os.path.isfile(p):
        return p
    if os.path.isdir(p):
        raise SplatgenError(f"'{path}' is a folder. give an image file (.jpg, .png or .webp)")
    folder = os.path.dirname(p)
    hint = ""
    try:
        names = [n for n in os.listdir(folder) if n.lower().endswith(IMAGE_EXTS) and not n.startswith("._")]
    except OSError:
        names = []
    base = os.path.basename(p)
    stem = os.path.splitext(base)[0].lower()
    same_stem = [n for n in names if os.path.splitext(n)[0].lower() == stem]
    close = same_stem or difflib.get_close_matches(base, names, n=2, cutoff=0.6)
    if close:
        hint = f" did you mean {' or '.join(close)}?"
    raise SplatgenError(f"no image at '{path}'.{hint} give a .jpg, .png or .webp file")


def fov_from_exif(im, width: int, height: int):
    """Horizontal field of view (degrees) from EXIF FocalLengthIn35mmFilm, or None."""
    try:
        exif = im.getexif()
        f35 = exif.get_ifd(0x8769).get(0xA405) or exif.get(0xA405)
        f35 = float(f35)
    except Exception:  # noqa: BLE001 - EXIF is often malformed
        return None
    if not (8.0 <= f35 <= 1200.0) or width < 1 or height < 1:
        return None
    half_diag = math.atan(FULL_FRAME_DIAG_MM / 2.0 / f35)
    t = math.tan(half_diag) * width / math.hypot(width, height)
    return math.degrees(2.0 * math.atan(t))


def load_image(path: str, max_side: int = 2048) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Read a picture -> ((H, W, 4) uint8 sRGB RGBA, info). EXIF orientation is applied; the long side is
    reduced to max_side (0 = keep). info: path, format, original_size, size, fov_x (EXIF, or None),
    has_alpha."""
    Image, ImageOps = _pil()
    p = find_image(path)
    try:
        im = Image.open(p)
        fmt = im.format or ""
        orig = im.size
        if max_side and fmt == "JPEG" and max(orig) > 2 * max_side:
            im.draft("RGB", (max_side, max_side))            # fast DCT-domain shrink while decoding
        im.load()
    except Exception as e:  # noqa: BLE001 - Pillow raises several types for bad files
        ext = os.path.splitext(p)[1].lower()
        first = (str(e).strip().splitlines() or [type(e).__name__])[0][:120]
        why = "HEIC is not supported" if ext in (".heic", ".heif") else first
        raise SplatgenError(f"cannot read {os.path.basename(p)} ({why}). use a .jpg, .png or .webp picture")
    try:
        im = ImageOps.exif_transpose(im)
    except Exception:  # noqa: BLE001
        pass
    fov = fov_from_exif(im, *im.size)
    mode = im.mode
    if mode in ("I;16", "I;16B", "I;16L", "I"):
        a = np.asarray(im, dtype=np.float64)
        top = 65535.0 if a.size and a.max() > 255 else 255.0
        im = Image.fromarray(np.clip(a / top * 255.0 + 0.5, 0, 255).astype(np.uint8), "L")
    elif mode == "F":
        a = np.nan_to_num(np.asarray(im, dtype=np.float64))
        top = max(float(a.max()), 1e-12) if a.size else 1.0
        im = Image.fromarray(np.clip(a / top * 255.0 + 0.5, 0, 255).astype(np.uint8), "L")
    elif mode == "P" and "transparency" in im.info:
        im = im.convert("RGBA")
    elif mode == "CMYK":
        im = im.convert("RGB")
    rgba = im.convert("RGBA")
    if max_side and max(rgba.size) > max_side:
        s = max_side / float(max(rgba.size))
        size = (max(1, int(round(rgba.size[0] * s))), max(1, int(round(rgba.size[1] * s))))
        rgba = rgba.resize(size, Image.Resampling.LANCZOS, reducing_gap=3.0)
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    info = {"path": p, "format": fmt, "original_size": orig, "size": rgba.size, "fov_x": fov,
            "has_alpha": bool((arr[..., 3] < 255).any())}
    return arr, info


def save_image(path: str, img, quality: int = 92) -> int:
    """Write an (H, W[, C]) uint8 or float 0..1 array; format from the extension (.png keeps alpha)."""
    Image, _ = _pil()
    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = np.clip(np.round(np.nan_to_num(a.astype(np.float32)) * 255.0), 0, 255).astype(np.uint8)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    im = Image.fromarray(a)
    ext = os.path.splitext(path)[1].lower()
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    if ext in (".jpg", ".jpeg"):
        im.convert("RGB").save(path, quality=quality)
    elif ext == ".webp":
        im.save(path, quality=quality)
    else:
        im.save(path)
    tidy_sidecar(path)
    return os.path.getsize(path)

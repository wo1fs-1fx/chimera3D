"""Chimera3D scene model.

Plain numpy arrays inside small dataclasses. Conventions (same as Blender, so
files drop straight into Mixxer/Blender):

* Units are meters, Z is up, right-handed, -Y is "front" (Blender's front view
  looks along +Y, so a camera at -Y looking toward +Y sees an object's front).
* Rotations are Euler XYZ in DEGREES (Blender's default order: X, then Y, then Z).
* Meshes are triangles only: ``faces`` is (F, 3) int32.
* Vertex/point colors are LINEAR float RGBA in 0..1. User-facing hex colors are
  sRGB and are converted with :func:`srgb_to_linear`.
* Gaussian-splat colors are the exception: they are sRGB 0..1 (splats blend in
  display space, as 3DGS does). Splat scales are linear std devs (not log),
  rotations are unit quaternions (w, x, y, z), opacity is 0..1 (not a logit).
* Geometry is stored in OBJECT space: positions, normals, point radii /
  point_size and splat scales / rotations. The object's transform (and its
  parents') moves, rotates and scales all of them; the renderer, io bake and
  transform apply/join read them that way. A point radius grows with the
  object's mean scale |det|^(1/3).
* UVs: origin bottom-left, v up (Blender and OBJ). glTF's top-left v is flipped
  at the file boundary (io/gltf.py), never in memory.
* Colour sources of a mesh: material colour x vertex colours x texture. A
  material with ``use_vertex_colors=False`` ignores the vertex colours (its
  texture, or its colour, REPLACES them); with True and both present they
  multiply. Exporters write files that look the same in other viewers.
* ``Scene.meta`` keys: 'resolution' = [w, h] ints, the render size (default
  [1920, 1080], Mixxer's; read it with :meth:`Scene.resolution`); 'io_notes'
  (transient, left by io.load_file for the file commands); 'io_frame' (the axes a
  3DGS .ply/.splat was read with, informational).
* ``Scene.images``: key -> (encoded bytes, mime), never edited in place: exporters
  write those bytes as they are (a file's WebP stays WebP), and anything that
  changes pixels stores a new entry.
* ``Obj.meta['name_in_file']``: the name an object had in its file, kept where the
  scene calls it something else: a glTF node's own name ('Wheel FL' as Wheel_FL;
  'asset' opened as crate), or a name an import found taken (rock as rock2). Written
  glTFs give it back (io.convert.export_names), ``rename`` drops it, copies
  (duplicate, array) do not get it, and :meth:`Scene.get` finds the object by it
  last (:meth:`Scene.file_names`).
* ``Obj.meta`` 'file' (set by import and open, not for .c3d scenes): the name of the file the
  object came from, so a command given that file name says which object it is (Scene.get,
  Scene.from_file); 'shape' (set by add): {'kind': the shape, 'axis': the local direction its
  hole, face or tip points}, turned with the geometry wherever a matrix is baked into it (apply, a
  shear, mirror: transform.carry_axes), gone after join (a model then). Saved in the .c3d, never
  written to exported files.

A scene is saved as one ``.c3d`` file: a zip holding ``scene.json`` plus raw
``.npy`` arrays and images, and the skeletons rigged meshes keep (``Scene.rigs``,
``Mesh.joints``/``weights``: chimera3d/rig.py). One file per scene keeps it cheap to copy
between computers and friendly to exFAT drives.
"""
from __future__ import annotations

import copy
import difflib
import fnmatch
import io
import json
import math
import os
import re
import stat
import tempfile
import zipfile
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

FORMAT = "chimera3d"
FORMAT_VERSION = 1
DEFAULT_RESOLUTION = (1920, 1080)          # Mixxer renders 1920x1080 (scene.meta['resolution'] overrides)


class C3DError(Exception):
    """An error with a short, model-friendly message (no traceback shown)."""


def keep_mode(fd: int, path: str) -> None:
    """A new file (fd, made by mkstemp: 0600) that is about to replace path gets the permissions path has, when path
    is a regular file of this user's (anyone else's, a link, and a new file keep 0600): copy_mode."""
    if os.name == "nt" or not hasattr(os, "fchmod"):
        return
    try:
        st = os.lstat(path)
    except OSError:
        return
    copy_mode(fd, st)


def copy_mode(fd: int, st: os.stat_result) -> None:
    """fd (a new file of this user's) gets the permissions of the file st describes, when that is a regular file of
    this user's; otherwise it keeps what it has (mkstemp: 0600). Set on the open file, never by name (a name in a
    shared folder can be swapped for a link meanwhile); setuid, setgid and sticky never come along. The group comes
    along too when this user may give it (a member of it); when not, the group gets no more than others get, so the
    bits never go to the folder's group, which a new file takes. Not on Windows, where the mode is only a read-only
    flag (a read-only file could then be neither replaced nor removed)."""
    if os.name == "nt" or not hasattr(os, "fchmod"):
        return
    if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
        return
    m = stat.S_IMODE(st.st_mode) & 0o777
    try:
        if os.fstat(fd).st_gid != st.st_gid:
            os.fchown(fd, -1, st.st_gid)
    except OSError:
        m = (m & 0o707) | ((m & 0o007) << 3)
    try:
        os.fchmod(fd, m)
    except OSError:
        pass                                     # (a drive without Unix modes)


# --------------------------------------------------------------------------
# colors
# --------------------------------------------------------------------------

NAMED_COLORS = {
    "white": "#ffffff", "black": "#000000", "gray": "#808080", "grey": "#808080",
    "silver": "#c0c0c0", "red": "#e01b24", "darkred": "#8b0000", "orange": "#ff7800",
    "yellow": "#f6d32d", "gold": "#d4af37", "lime": "#7cfc00", "green": "#2ec27e",
    "darkgreen": "#006400", "teal": "#008080", "cyan": "#00e5ff", "blue": "#1c71d8",
    "navy": "#000080", "purple": "#9141ac", "violet": "#8f00ff", "magenta": "#ff00ff",
    "pink": "#ff6eb4", "hotpink": "#ff1493", "brown": "#865e3c", "beige": "#f5f5dc",
    "chrome": "#e8e8e8", "neonpink": "#ff10f0", "neongreen": "#39ff14",
    "neonblue": "#1f51ff", "neonpurple": "#bc13fe", "skyblue": "#87ceeb",
}
# Every CSS colour name (sRGB hex, as written by CSS) that the list above does not already have: the names
# above keep their own shades. One change from CSS: CSS's darkgray/darkgrey (#a9a9a9) is LIGHTER than its
# gray (#808080); here dark grey is darker than grey (#404040, what the word reader (words.py) uses).
_CSS_COLORS = {
    "aliceblue": "#f0f8ff", "antiquewhite": "#faebd7", "aqua": "#00ffff", "aquamarine": "#7fffd4",
    "azure": "#f0ffff", "bisque": "#ffe4c4", "blanchedalmond": "#ffebcd", "blueviolet": "#8a2be2",
    "burlywood": "#deb887", "cadetblue": "#5f9ea0", "chartreuse": "#7fff00", "chocolate": "#d2691e",
    "coral": "#ff7f50", "cornflowerblue": "#6495ed", "cornsilk": "#fff8dc", "crimson": "#dc143c",
    "darkblue": "#00008b", "darkcyan": "#008b8b", "darkgoldenrod": "#b8860b", "darkgray": "#404040",
    "darkgrey": "#404040", "darkkhaki": "#bdb76b", "darkmagenta": "#8b008b", "darkolivegreen": "#556b2f",
    "darkorange": "#ff8c00", "darkorchid": "#9932cc", "darksalmon": "#e9967a", "darkseagreen": "#8fbc8f",
    "darkslateblue": "#483d8b", "darkslategray": "#2f4f4f", "darkslategrey": "#2f4f4f",
    "darkturquoise": "#00ced1", "darkviolet": "#9400d3", "deeppink": "#ff1493", "deepskyblue": "#00bfff",
    "dimgray": "#696969", "dimgrey": "#696969", "dodgerblue": "#1e90ff", "firebrick": "#b22222",
    "floralwhite": "#fffaf0", "forestgreen": "#228b22", "fuchsia": "#ff00ff", "gainsboro": "#dcdcdc",
    "ghostwhite": "#f8f8ff", "goldenrod": "#daa520", "greenyellow": "#adff2f", "honeydew": "#f0fff0",
    "indianred": "#cd5c5c", "indigo": "#4b0082", "ivory": "#fffff0", "khaki": "#f0e68c",
    "lavender": "#e6e6fa", "lavenderblush": "#fff0f5", "lawngreen": "#7cfc00", "lemonchiffon": "#fffacd",
    "lightblue": "#add8e6", "lightcoral": "#f08080", "lightcyan": "#e0ffff",
    "lightgoldenrodyellow": "#fafad2", "lightgray": "#d3d3d3", "lightgreen": "#90ee90",
    "lightgrey": "#d3d3d3", "lightpink": "#ffb6c1", "lightsalmon": "#ffa07a", "lightseagreen": "#20b2aa",
    "lightskyblue": "#87cefa", "lightslategray": "#778899", "lightslategrey": "#778899",
    "lightsteelblue": "#b0c4de", "lightyellow": "#ffffe0", "limegreen": "#32cd32", "linen": "#faf0e6",
    "maroon": "#800000", "mediumaquamarine": "#66cdaa", "mediumblue": "#0000cd", "mediumorchid": "#ba55d3",
    "mediumpurple": "#9370db", "mediumseagreen": "#3cb371", "mediumslateblue": "#7b68ee",
    "mediumspringgreen": "#00fa9a", "mediumturquoise": "#48d1cc", "mediumvioletred": "#c71585",
    "midnightblue": "#191970", "mintcream": "#f5fffa", "mistyrose": "#ffe4e1", "moccasin": "#ffe4b5",
    "navajowhite": "#ffdead", "oldlace": "#fdf5e6", "olive": "#808000", "olivedrab": "#6b8e23",
    "orangered": "#ff4500", "orchid": "#da70d6", "palegoldenrod": "#eee8aa", "palegreen": "#98fb98",
    "paleturquoise": "#afeeee", "palevioletred": "#db7093", "papayawhip": "#ffefd5", "peachpuff": "#ffdab9",
    "peru": "#cd853f", "plum": "#dda0dd", "powderblue": "#b0e0e6", "rebeccapurple": "#663399",
    "rosybrown": "#bc8f8f", "royalblue": "#4169e1", "saddlebrown": "#8b4513", "salmon": "#fa8072",
    "sandybrown": "#f4a460", "seagreen": "#2e8b57", "seashell": "#fff5ee", "sienna": "#a0522d",
    "slateblue": "#6a5acd", "slategray": "#708090", "slategrey": "#708090", "snow": "#fffafa",
    "springgreen": "#00ff7f", "steelblue": "#4682b4", "tan": "#d2b48c", "thistle": "#d8bfd8",
    "tomato": "#ff6347", "turquoise": "#40e0d0", "wheat": "#f5deb3", "whitesmoke": "#f5f5f5",
    "yellowgreen": "#9acd32",
}
# Colour words models use that are not CSS names (the agent's and the word reader's extra names).
_MORE_COLORS = {
    "mint": "#98ff98", "peach": "#ffe5b4", "rose": "#ff007f", "scarlet": "#ff2400", "emerald": "#50c878",
    "amber": "#ffbf00", "bronze": "#cd7f32", "copper": "#b87333", "cream": "#fffdd0", "charcoal": "#36454f",
    "sand": "#c2b280", "mustard": "#ffdb58", "darkpurple": "#301934", "darkyellow": "#9b870c",
    "lightpurple": "#cbc3e3", "babyblue": "#89cff0", "darkpink": "#aa336a", "lightorange": "#ffd580",
    "neonyellow": "#ffff33", "neonorange": "#ff5f1f", "neonred": "#ff3131", "electricblue": "#7df9ff",
    "warmwhite": "#fdf4dc", "offwhite": "#faf9f6", "lilac": "#c8a2c8", "ruby": "#e0115f", "burgundy": "#800020",
    "lemon": "#fff44f", "rust": "#b7410e", "jade": "#00a86b", "cobalt": "#0047ab", "sapphire": "#0f52ba",
    "goldenyellow": "#ffdf00",
}
for _k, _v in list(_CSS_COLORS.items()) + list(_MORE_COLORS.items()):
    NAMED_COLORS.setdefault(_k, _v)
del _k, _v

COLOR_HINT = "use a name like red or gold, hex like #ff0044, or r,g,b like 255,0,68"


def color_key(value: Any) -> str:
    """The NAMED_COLORS key a colour name is written as: lower case, no spaces, '-' or '_' ('Dark Blue',
    'dark-blue' -> 'darkblue')."""
    return re.sub(r"[\s_-]+", "", str(value).strip().lower())


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float32), 0.0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055).astype(np.float32)


def bad_color(value: Any) -> C3DError:
    """The error for something that is not a colour (one wording everywhere)."""
    return C3DError(f"bad color '{value}'. {COLOR_HINT}")


def parse_color(value: Union[str, Iterable[float]], alpha: float = 1.0) -> Tuple[float, float, float, float]:
    """A colour  ->  LINEAR rgba tuple. Text: a name ('red', 'darkblue', 'dark blue', 'dark-blue': NAMED_COLORS),
    hex ('#ff0044', 'ff0044', '#f04', '#ff004480'), or r,g,b[,a] ('255,0,68' 0-255, '1,0,0.3' 0-1 when no part
    is above 1; an alpha above 1 is 0-255; 'rgb(255,0,68)' and '(255,0,68)' too). Else (r,g,b[,a]) numbers,
    sRGB 0..1. Anything else (a wrong number of parts, nan/inf, a negative part or one above 255, junk) is a
    C3DError saying what to type, never an IndexError or a silently cut colour."""
    if isinstance(value, str):
        s = value.strip().lower()
        key = color_key(s)
        if key in NAMED_COLORS:
            s = NAMED_COLORS[key]
        s = s.replace(" ", "")
        m = re.fullmatch(r"rgba?\((.*)\)", s)
        if m:
            s = m.group(1)
        s = s.strip("()[]{}")
        if s.startswith("#"):
            s = s[1:]
        if "," in s or ";" in s:
            parts = re.split(r"[,;]", s)
            if len(parts) not in (3, 4):
                raise bad_color(value)
            try:
                nums = [float(p) for p in parts]
            except ValueError:
                raise bad_color(value) from None
            if not all(math.isfinite(v) and v >= 0.0 for v in nums):
                raise bad_color(value)
            rgb = nums[:3]
            a = nums[3] if len(nums) == 4 else float(alpha)
            if max(rgb) > 1.0:                       # 0-255
                if max(rgb) > 255.0:
                    raise bad_color(value)
                rgb = [v / 255.0 for v in rgb]
            if len(nums) == 4 and a > 1.0:
                if a > 255.0:
                    raise bad_color(value)
                a /= 255.0
            lin = srgb_to_linear(rgb)
            return (float(lin[0]), float(lin[1]), float(lin[2]), float(a))
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        if len(s) not in (6, 8) or any(ch not in "0123456789abcdef" for ch in s):
            raise bad_color(value)
        rgb = [int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
        a = int(s[6:8], 16) / 255.0 if len(s) == 8 else alpha
        lin = srgb_to_linear(rgb)
        return (float(lin[0]), float(lin[1]), float(lin[2]), float(a))
    try:
        vals = [float(v) for v in value]
    except (TypeError, ValueError):
        raise bad_color(value) from None
    if len(vals) not in (3, 4) or not all(math.isfinite(v) for v in vals):
        raise bad_color(value)
    if len(vals) == 3:
        vals.append(float(alpha))
    lin = srgb_to_linear(vals[:3])
    return (float(lin[0]), float(lin[1]), float(lin[2]), float(vals[3]))


def color_to_hex(linear_rgba) -> str:
    s = linear_to_srgb(np.asarray(linear_rgba[:3], dtype=np.float32))
    return "#" + "".join(f"{int(round(float(v) * 255)):02x}" for v in np.clip(s, 0, 1))


# --------------------------------------------------------------------------
# math
# --------------------------------------------------------------------------

def euler_to_matrix3(rot_deg) -> np.ndarray:
    """Blender XYZ Euler (degrees) -> 3x3 rotation matrix (R = Rz @ Ry @ Rx)."""
    x, y, z = (math.radians(float(a)) for a in rot_deg)
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


GIMBAL_EPS = 1e-12


def matrix3_to_euler(m) -> Tuple[float, float, float]:
    """Inverse of euler_to_matrix3 (degrees, XYZ order), exact up to rounding at every angle.

    y = atan2(-m20, hypot(m00, m10)) (no asin: full precision near +-90). z comes from the first
    column and x from the matrix with z taken out (Rz(-z) @ m = Ry @ Rx, whose middle row is
    (0, cos x, -sin x)), so x stays consistent with z even a hair from gimbal lock. Only when
    cos(y) < 1e-12 (gimbal lock: x and z turn about the same axis) z is 0 and x takes the turn."""
    m = np.asarray(m, dtype=np.float64)
    cy = math.hypot(m[0, 0], m[1, 0])
    y = math.atan2(-m[2, 0], cy)
    if cy > GIMBAL_EPS:
        z = math.atan2(m[1, 0], m[0, 0])
        cz, sz = math.cos(z), math.sin(z)
        x = math.atan2(sz * m[0, 2] - cz * m[1, 2], cz * m[1, 1] - sz * m[0, 1])
    else:  # gimbal lock
        x = math.atan2(-m[1, 2], m[1, 1])
        z = 0.0
    return (math.degrees(x), math.degrees(y), math.degrees(z))


def compose_matrix(location, rotation_deg, scale) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = euler_to_matrix3(rotation_deg) * np.asarray(scale, dtype=np.float64)[None, :]
    m[:3, 3] = np.asarray(location, dtype=np.float64)
    return m


def transform_points(m4, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    return (pts @ m4[:3, :3].T + m4[:3, 3]).astype(np.float32)


def normal_matrix(m4) -> np.ndarray:
    """3x3 matrix that carries normals through the linear part of m4 (apply as n @ result.T,
    then normalize): the inverse transpose, or for a singular (flattened) map its cofactor
    matrix times sign(det) - the inverse transpose's limit up to scale - so a flattened object's
    normals point across its flat side. NaN/inf in m4 -> identity."""
    lin = np.asarray(m4, dtype=np.float64)[:3, :3]
    if not np.isfinite(lin).all():
        return np.eye(3)
    det = float(np.linalg.det(lin))
    scale = float(np.abs(lin).max())
    if scale > 0 and math.isfinite(det) and abs(det) > 1e-12 * scale ** 3:
        try:
            nm = np.linalg.inv(lin).T
            if np.isfinite(nm).all():
                return nm
        except np.linalg.LinAlgError:
            pass
    a0, a1, a2 = lin[:, 0], lin[:, 1], lin[:, 2]
    cof = np.stack([np.cross(a1, a2), np.cross(a2, a0), np.cross(a0, a1)], axis=1)   # = det * inv(lin).T
    return -cof if det < 0 else cof


def transform_normals(m4, nrm) -> np.ndarray:
    """Normals through m4 (inverse transpose), unit length, float32. Singular-safe: a zero scale
    flattens the normals onto the flat side (see normal_matrix) instead of raising; NaN normals
    count as zero, and zero normals stay zero."""
    nm = normal_matrix(m4)
    v = np.asarray(nrm, dtype=np.float64).reshape(-1, 3)
    out = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) @ nm.T
    ln = np.linalg.norm(out, axis=1, keepdims=True)
    ln[~(ln > 0)] = 1.0
    return (out / ln).astype(np.float32)


def quat_to_matrix3(q) -> np.ndarray:
    """(w,x,y,z) unit quaternion(s) -> 3x3 rotation matrix/matrices. Works on (4,) or (N,4)."""
    q = np.asarray(q, dtype=np.float64)
    single = q.ndim == 1
    q = np.atleast_2d(q)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    m = np.empty((len(q), 3, 3))
    m[:, 0, 0] = 1 - 2 * (y * y + z * z); m[:, 0, 1] = 2 * (x * y - z * w); m[:, 0, 2] = 2 * (x * z + y * w)
    m[:, 1, 0] = 2 * (x * y + z * w); m[:, 1, 1] = 1 - 2 * (x * x + z * z); m[:, 1, 2] = 2 * (y * z - x * w)
    m[:, 2, 0] = 2 * (x * z - y * w); m[:, 2, 1] = 2 * (y * z + x * w); m[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return m[0] if single else m


def matrix3_to_quat(m) -> np.ndarray:
    """3x3 rotation matrix/matrices -> unit (w,x,y,z) with w >= 0. (3,3) -> (4,), (N,3,3) -> (N,4).
    Vectorised; each row is computed exactly as a single matrix would be (same branch, same
    operations), so one matrix alone and inside a stack give identical results. Branches: w from
    the trace when it is positive, else the largest of x, y, z from the diagonal."""
    m = np.asarray(m, dtype=np.float64)
    single = m.ndim == 2
    m = m.reshape(-1, 3, 3)
    n = len(m)
    q = np.empty((n, 4))
    m00, m11, m22 = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
    m01, m02, m10, m12, m20, m21 = m[:, 0, 1], m[:, 0, 2], m[:, 1, 0], m[:, 1, 2], m[:, 2, 0], m[:, 2, 1]
    tr = m00 + m11 + m22
    c0 = tr > 0
    c1 = ~c0 & (m00 > m11) & (m00 > m22)
    c2 = ~c0 & ~c1 & (m11 > m22)
    c3 = ~(c0 | c1 | c2)
    with np.errstate(invalid="ignore", divide="ignore"):
        if c0.any():
            s = np.sqrt(tr[c0] + 1.0) * 2
            q[c0] = np.stack([0.25 * s, (m21[c0] - m12[c0]) / s, (m02[c0] - m20[c0]) / s,
                              (m10[c0] - m01[c0]) / s], 1)
        if c1.any():
            s = np.sqrt(np.maximum(1.0 + m00[c1] - m11[c1] - m22[c1], 1e-30)) * 2
            q[c1] = np.stack([(m21[c1] - m12[c1]) / s, 0.25 * s, (m01[c1] + m10[c1]) / s,
                              (m02[c1] + m20[c1]) / s], 1)
        if c2.any():
            s = np.sqrt(np.maximum(1.0 + m11[c2] - m00[c2] - m22[c2], 1e-30)) * 2
            q[c2] = np.stack([(m02[c2] - m20[c2]) / s, (m01[c2] + m10[c2]) / s, 0.25 * s,
                              (m12[c2] + m21[c2]) / s], 1)
        if c3.any():
            s = np.sqrt(np.maximum(1.0 + m22[c3] - m00[c3] - m11[c3], 1e-30)) * 2
            q[c3] = np.stack([(m10[c3] - m01[c3]) / s, (m02[c3] + m20[c3]) / s,
                              (m12[c3] + m21[c3]) / s, 0.25 * s], 1)
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    q[q[:, 0] < 0] *= -1
    return q[0] if single else q


def look_at_matrix3(eye, target, up=(0.0, 0.0, 1.0), roll_deg: float = 0.0) -> np.ndarray:
    """Rotation for a Blender-style camera (looks down its local -Z, local +Y is up)."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    fwd = target - eye
    n = np.linalg.norm(fwd)
    fwd = np.array([0.0, 1.0, 0.0]) if n < 1e-9 else fwd / n
    upv = np.asarray(up, dtype=np.float64)
    if abs(float(np.dot(fwd, upv))) > 0.999:
        upv = np.array([0.0, 1.0, 0.0]) if abs(fwd[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, upv)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    if roll_deg:
        r = math.radians(roll_deg)
        right, cam_up = right * math.cos(r) + cam_up * math.sin(r), cam_up * math.cos(r) - right * math.sin(r)
    # columns: local X (right), local Y (up), local Z (backward = -fwd)
    return np.stack([right, cam_up, -fwd], axis=1)


# --------------------------------------------------------------------------
# data blocks
# --------------------------------------------------------------------------

def _f32(a, cols=None):
    if a is None:
        return None
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    if cols is not None:
        a = a.reshape(-1, cols)
    return a


@dataclass
class Material:
    """A surface. What it draws, per vertex: color x vertex colours x texture, where

    * texture (a key into Scene.images, sampled with the mesh's uvs) multiplies the colour;
    * use_vertex_colors=True with vertex colours present multiplies them in too (both a texture
      and vertex colours: all three multiply);
    * use_vertex_colors=False ignores the vertex colours: the texture (or, without one, the
      colour) REPLACES them. Exporters then leave the vertex colours out of the file so viewers
      that always multiply them (three.js, Blender's glTF importer) show the same thing.

    meta: small JSON-safe extras that ride along in .c3d and glTF files (io/gltf.py keeps
    'alpha_mode' 'MASK'/'BLEND', 'alpha_cutoff' and the file's own material 'extras' there)."""
    name: str
    color: Tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0)  # linear RGBA
    metallic: float = 0.0
    roughness: float = 0.5
    emission: Tuple[float, float, float] = (0.0, 0.0, 0.0)            # linear RGB
    emission_strength: float = 0.0
    preset: str = "matte"         # matte|glossy|metal|chrome|glass|emissive|neon|toon|unlit
    use_vertex_colors: bool = True  # multiply by the mesh's vertex colours; False = ignore them (see above)
    texture: Optional[str] = None   # key into Scene.images (base color map, uses mesh uvs)
    double_sided: bool = True
    meta: Dict[str, Any] = field(default_factory=dict)              # small extras (see the class docstring)

    def to_json(self) -> dict:
        d = {"name": self.name, "color": list(self.color), "metallic": self.metallic,
             "roughness": self.roughness, "emission": list(self.emission),
             "emission_strength": self.emission_strength, "preset": self.preset,
             "use_vertex_colors": self.use_vertex_colors, "texture": self.texture,
             "double_sided": self.double_sided}
        if self.meta:
            d["meta"] = _jsonable(self.meta)
        return d

    @staticmethod
    def from_json(d: dict) -> "Material":
        meta = d.get("meta")
        return Material(name=d["name"], color=tuple(d.get("color", (0.8, 0.8, 0.8, 1.0))),
                        metallic=d.get("metallic", 0.0), roughness=d.get("roughness", 0.5),
                        emission=tuple(d.get("emission", (0, 0, 0))),
                        emission_strength=d.get("emission_strength", 0.0),
                        preset=d.get("preset", "matte"), use_vertex_colors=d.get("use_vertex_colors", True),
                        texture=d.get("texture"), double_sided=d.get("double_sided", True),
                        meta=dict(meta) if isinstance(meta, dict) else {})


def _bad_faces_error(n_verts: int) -> C3DError:
    hi = f"0-{n_verts - 1:,}" if n_verts else "none: it has no vertices"
    return C3DError(f"a mesh has faces that use vertex numbers outside its vertices ({hi}). "
                    f"Run: clean <name> (or import the file again)")


@dataclass
class Mesh:
    positions: np.ndarray                       # (N,3) float32, object space
    faces: np.ndarray                           # (F,3) int32, triangles
    normals: Optional[np.ndarray] = None        # (N,3) per-vertex, None = compute on demand
    colors: Optional[np.ndarray] = None         # (N,4) linear RGBA
    uvs: Optional[np.ndarray] = None            # (N,2) origin bottom-left, v up (Blender/OBJ); glTF's top-left
    #                                             v is flipped at the file boundary
    face_materials: Optional[np.ndarray] = None  # (F,) int32 index into Obj.materials
    smooth: bool = True                         # smooth (True) or flat shading
    joints: Optional[np.ndarray] = None         # (N,4) uint16 bone influences: indices into its skin's joints, and
    weights: Optional[np.ndarray] = None        # (N,4) float32 their weights (rows sum to 1); chimera3d/rig.py

    ARRAYS = ("positions", "faces", "normals", "colors", "uvs", "face_materials", "joints", "weights")

    def __post_init__(self):
        self.positions = _f32(self.positions, 3)
        self.faces = np.ascontiguousarray(np.asarray(self.faces, dtype=np.int32).reshape(-1, 3))
        self.normals = _f32(self.normals, 3)
        self.colors = _f32(self.colors, 4)
        self.uvs = _f32(self.uvs, 2)
        if self.face_materials is not None:
            self.face_materials = np.ascontiguousarray(np.asarray(self.face_materials, dtype=np.int32).reshape(-1))
        if self.joints is not None:
            self.joints = np.ascontiguousarray(np.asarray(self.joints).astype(np.uint16, copy=False).reshape(-1, 4))
        self.weights = _f32(self.weights, 4)

    @property
    def n_verts(self) -> int:
        return int(len(self.positions))

    @property
    def n_faces(self) -> int:
        return int(len(self.faces))

    def _checked_faces(self) -> np.ndarray:
        """faces, after checking every index points at a vertex (C3DError otherwise: numpy would
        silently wrap negative indices or crash on big ones)."""
        f = self.faces
        if len(f) and (int(f.min()) < 0 or int(f.max()) >= self.n_verts):
            raise _bad_faces_error(self.n_verts)
        return f

    def face_normals(self) -> np.ndarray:
        f = self._checked_faces()
        p = self.positions.astype(np.float64)
        n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        ln[ln == 0] = 1.0
        return (n / ln).astype(np.float32)

    def vertex_normals(self) -> np.ndarray:
        """Area-weighted vertex normals (always recomputed), float32. Faces with a NaN/inf corner
        add nothing; a vertex no face uses gets (0, 0, 0). Face indices out of range raise
        C3DError (run 'clean')."""
        n = self.n_verts
        f = self._checked_faces()
        if n == 0 or len(f) == 0:
            return np.zeros((n, 3), dtype=np.float32)
        p = self.positions.astype(np.float64)
        with np.errstate(invalid="ignore", over="ignore"):
            fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])   # length = 2 x area
        fn[~np.isfinite(fn).all(axis=1)] = 0.0
        big = float(np.abs(fn).max())
        if big > 1e150 or 0.0 < big < 1e-150:          # keep the sums finite (relative weights unchanged)
            fn /= big
        flat = f.reshape(-1)
        vn = np.empty((n, 3))
        for c in range(3):                              # bincount: ~10x faster than np.add.at
            vn[:, c] = np.bincount(flat, weights=np.repeat(fn[:, c], 3), minlength=n)
        ln = np.linalg.norm(vn, axis=1, keepdims=True)
        return (vn / np.where(ln > 0, ln, 1.0)).astype(np.float32)

    def ensure_normals(self) -> np.ndarray:
        if self.normals is None or len(self.normals) != self.n_verts:
            self.normals = self.vertex_normals()
        return self.normals

    def surface_area(self) -> float:
        f = self._checked_faces()
        p = self.positions.astype(np.float64)
        return float(0.5 * np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1).sum())

    def copy(self) -> "Mesh":
        return copy.deepcopy(self)


@dataclass
class Points:
    """A colored point cloud. Positions, normals, radii and point_size are in OBJECT space: the
    object's transform moves and rotates them, and scales the radii by its mean scale
    |det|^(1/3) (as the renderer, io bake_points and transform apply/join do)."""
    positions: np.ndarray                    # (N,3) float32
    colors: Optional[np.ndarray] = None      # (N,4) linear RGBA
    normals: Optional[np.ndarray] = None     # (N,3)
    radii: Optional[np.ndarray] = None       # (N,) radius in object units; None = use point_size
    point_size: float = 0.01                 # default radius in object units (meters at scale 1)

    ARRAYS = ("positions", "colors", "normals", "radii")

    def __post_init__(self):
        self.positions = _f32(self.positions, 3)
        self.colors = _f32(self.colors, 4)
        self.normals = _f32(self.normals, 3)
        if self.radii is not None:
            self.radii = np.ascontiguousarray(np.asarray(self.radii, dtype=np.float32).reshape(-1))

    @property
    def n_points(self) -> int:
        return int(len(self.positions))

    def copy(self) -> "Points":
        return copy.deepcopy(self)


@dataclass
class Splats:
    """3D Gaussian splats (SH degree 0 unless sh_rest is set). Positions, scales and rotations are
    in OBJECT space: the object's transform moves, rotates and scales them (io bake_splats turns
    them into world space when writing files)."""
    positions: np.ndarray                    # (N,3) float32
    scales: np.ndarray                       # (N,3) linear std devs in object units (not log)
    rotations: np.ndarray                    # (N,4) unit quaternion w,x,y,z (object space)
    colors: np.ndarray                       # (N,3) sRGB 0..1 (SH DC as color)
    opacities: np.ndarray                    # (N,) 0..1
    sh_rest: Optional[np.ndarray] = None     # (N,K,3) higher-order SH, optional

    ARRAYS = ("positions", "scales", "rotations", "colors", "opacities", "sh_rest")

    def __post_init__(self):
        self.positions = _f32(self.positions, 3)
        self.scales = _f32(self.scales, 3)
        self.rotations = _f32(self.rotations, 4)
        self.colors = _f32(self.colors, 3)
        self.opacities = np.ascontiguousarray(np.asarray(self.opacities, dtype=np.float32).reshape(-1))
        if self.sh_rest is not None:
            self.sh_rest = np.ascontiguousarray(np.asarray(self.sh_rest, dtype=np.float32))

    @property
    def n_splats(self) -> int:
        return int(len(self.positions))

    def copy(self) -> "Splats":
        return copy.deepcopy(self)


@dataclass
class Light:
    kind: str = "point"                      # sun|point|spot|area
    color: Tuple[float, float, float] = (1.0, 1.0, 1.0)  # linear RGB
    power: float = 500.0                     # W (point/spot/area); W/m^2 strength for sun (Blender units)
    spot_angle: float = 45.0                 # degrees (full cone)
    spot_blend: float = 0.15
    size: float = 0.25                       # area light size / soft radius (m)

    def to_json(self) -> dict:
        return {"kind": self.kind, "color": list(self.color), "power": self.power,
                "spot_angle": self.spot_angle, "spot_blend": self.spot_blend, "size": self.size}

    @staticmethod
    def from_json(d: dict) -> "Light":
        return Light(kind=d.get("kind", "point"), color=tuple(d.get("color", (1, 1, 1))),
                     power=d.get("power", 500.0), spot_angle=d.get("spot_angle", 45.0),
                     spot_blend=d.get("spot_blend", 0.15), size=d.get("size", 0.25))


@dataclass
class CameraAnim:
    """Baked per-frame camera motion (world space). Frame i is scene.frame_start + i.

    ``params`` says how the move was made (JSON-safe, every key optional; cameras/presets.py bake()
    writes them, ops/camera.py adds 'song'). Frame numbers in it are SCENE frames, and
    params['frame_start'] is the scene frame of anim frame 0 (io.merge_into and the fps re-timing
    keep frame_start, frames, cuts, hits and beat_frames in step when they trim, pad or re-time):

    =========================  ==============================================================
    preset, code, name         the move: key ('slingshot'), Mixxer code ('M240-3'), display name
    family, motion             cuts|orbit|still|crazy|fisheye|eduard|basic; fast|medium|calm
    fps, frame_start,          timing of the baked frames: fps, first and last scene frame,
    frame_end, frames,         frame count (= n_frames) and length in seconds
    seconds
    bpm, offset_s, bars        tempo, time of bar 1's downbeat (s after the move's first frame
                               as baked), whole bars covered
    energy, mirror, seed,      the cammove options used (lens_punch: zoom punches on the beats,
    lens_punch                 off by default)
    target, subject            what the camera moves round: its label, and the subject box
                               {base, heading_deg, size, label}
    cuts                       [int] scene frames where a new shot starts. Writers switch 0.25
                               frame before each cut (old pose held to c - 0.25, new pose from
                               there), as Mixxer keys its section cameras, so with motion blur
                               (shutter 0.5, centred) no frame mixes two shots
    hits                       [[frame, kind]] where the camera hits the beat (float scene
                               frames; kind 'cut', 'snap', 'whip', 'roll' or 'kick')
    beat_frames                [float] scene frames of the song's beats during the move
    fisheye                    None, or {type, lens, fov} for Blender's real fisheye (Cycles)
    info                       how the planner built it: {pattern, move, kind, shots, blocks}
    notes                      [str] what was adjusted (shown to the user)
    recipe                     everything needed to rebuild the move exactly
                               (cameras.presets.make_track); never edited after the bake
    song                       path of the .wav the tempo came from (cammove --song)
    =========================  ==============================================================
    """
    positions: np.ndarray                    # (T,3)
    rotations: np.ndarray                    # (T,4) quaternion w,x,y,z (Blender camera convention)
    lens_mm: np.ndarray                      # (T,)
    preset: str = ""
    params: Dict[str, Any] = field(default_factory=dict)  # how it was made (see the class docstring)

    ARRAYS = ("positions", "rotations", "lens_mm")

    def __post_init__(self):
        self.positions = _f32(self.positions, 3)
        self.rotations = _f32(self.rotations, 4)
        self.lens_mm = np.ascontiguousarray(np.asarray(self.lens_mm, dtype=np.float32).reshape(-1))

    @property
    def n_frames(self) -> int:
        return int(len(self.positions))


@dataclass
class Camera:
    lens_mm: float = 50.0
    sensor_mm: float = 36.0
    clip_start: float = 0.05
    clip_end: float = 500.0
    anim: Optional[CameraAnim] = None

    def fov_deg(self, lens_mm: Optional[float] = None) -> float:
        return math.degrees(2 * math.atan(self.sensor_mm / (2 * (lens_mm or self.lens_mm))))

    def to_json(self) -> dict:
        return {"lens_mm": self.lens_mm, "sensor_mm": self.sensor_mm,
                "clip_start": self.clip_start, "clip_end": self.clip_end}


KINDS = ("mesh", "points", "splats", "light", "camera", "empty")
GEOMETRY_KINDS = ("mesh", "points", "splats")
MODEL_EXTS = (".glb", ".gltf", ".obj", ".ply", ".stl", ".splat", ".spz", ".c3d", ".fbx", ".usd", ".usdz", ".blend")
DataBlock = Union[Mesh, Points, Splats, Light, Camera, None]
PRONOUNS = ("it", "this", "that")          # 'color it red': the only object that fits (when none has the name)
A_KIND = {"mesh": "a mesh", "points": "a point cloud", "splats": "a splat object", "light": "a light",
          "camera": "a camera", "empty": "an empty"}
KIND_WORDS = {"mesh": "meshes", "points": "points", "splats": "splats", "light": "lights", "camera": "cameras",
              "empty": "empties"}


def a_kind(kind: str) -> str:
    """'points' -> 'a point cloud' (for messages)."""
    return A_KIND.get(kind, f"a {kind}")


class Group(str):
    """Several objects typed in one object slot, a word Scene.pick reads whole: a list (post1,post2; or typed with
    spaces, 'and', '+', '&' or ';'), a range (post1..post6) or a wildcard (post*). The parser hands it so to a command
    whose object slot takes 'all' (registry), written as it runs in one word (group_word: 'post1 and post2' ->
    post1,post2), and the command reads it as 'all' over those objects only (transform.is_all) and names it so where
    an answer would say 'all' ('size post1..post6: 6 objects, each 0.1x0.1x1m'), so a line the answer offers runs as
    written. It is the word itself to every other use."""


_GROUP_RE = re.compile(r"[,*?+&;\s]|\.\.")
_LISTED_RE = re.compile(r"[,*?+&;]|\.\.|(?<!\S)(?:and|with)(?!\S)", re.I)    # (more than words typed apart by spaces)


def group_parts(word: Any) -> List[str]:
    """The pieces of a list, range or wildcard as Scene.pick reads them ('a,b c' -> a, b, c; 'and', 'with' and 'the'
    left out; 'a .. c' is the range a..c)."""
    w = re.sub(r"\s*\.\.\s*", "..", str(word or "").strip())
    return [t for t in re.split(r"[,\s+&;]+", w) if t and t.lower() not in ("and", "with", "the")]


def group_word(word: Any) -> str:
    """A list, range or wildcard written as it runs in one word: its pieces joined by commas ('post1 and post2',
    'post1, post2', 'the post1 & the post2' -> post1,post2; post1..post6 and post* stay as they are)."""
    return ",".join(group_parts(word))


def origin_part(scene: "Scene", o: "Obj", b) -> List[str]:
    """describe_object's 'origin x,y,z' for geometry whose origin (its own 0,0,0 in the world: an import's grip or
    base, world 0,0,0 after join or apply) is more than 1% of its longest side (1 mm at least) from the centre of
    its box b: rotate turns about it when it lies on the box. [] otherwise (a shape's origin is its centre). One
    world_matrix call (the summary runs for every object: nothing that looks at other objects)."""
    try:
        org = scene.world_matrix(o)[:3, 3]
        lo, hi = np.asarray(b[0], dtype=np.float64), np.asarray(b[1], dtype=np.float64)
        tol = max(0.001, 0.01 * float((hi - lo).max()))
        if not (np.all(np.isfinite(org)) and float(np.linalg.norm(org - (lo + hi) / 2)) > tol):
            return []
    except Exception:  # noqa: BLE001 - a summary never fails on a broken object
        return []
    return ["origin " + ",".join(fmt_num(x, 2) for x in org)]


@dataclass
class Obj:
    name: str
    kind: str                                # one of KINDS
    data: DataBlock = None
    location: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # Euler XYZ degrees
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    materials: List[str] = field(default_factory=list)      # material names (slots)
    parent: Optional[str] = None
    visible: bool = True
    meta: Dict[str, Any] = field(default_factory=dict)       # e.g. {"text": {...}} to allow re-editing

    def local_matrix(self) -> np.ndarray:
        return compose_matrix(self.location, self.rotation, self.scale)

    def rig_counts(self) -> Optional[Tuple[int, int]]:
        """(bones, animations) when this came from a rigged file (meta['rig'], set by the glTF reader: a skeleton the
        scene keeps (Scene.rig_of), or one that was left behind on import or dropped since), else None. A count that is
        not a whole number from 0 to 999,999,999 (a hand-edited scene: text, a list, true, -2, 2.5, inf) reads as 0,
        never an error in a later command; wording leaves a 0 out (its skeleton, without a number; no animations)."""
        rig = self.meta.get("rig") if isinstance(self.meta, dict) else None
        if not isinstance(rig, dict):
            return None

        def count(v: Any) -> int:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return 0
            if isinstance(v, float) and not v.is_integer():          # (inf and nan are not whole either)
                return 0
            return int(v) if 0 <= v < 1_000_000_000 else 0

        return count(rig.get("bones")), count(rig.get("animations"))

    @property
    def mesh(self) -> Mesh:
        if self.kind != "mesh":
            raise C3DError(f"'{self.name}' is a {self.kind}, not a mesh")
        return self.data  # type: ignore[return-value]


@dataclass
class Scene:
    objects: Dict[str, Obj] = field(default_factory=dict)          # ordered by insertion
    materials: Dict[str, Material] = field(default_factory=dict)
    images: Dict[str, Tuple[bytes, str]] = field(default_factory=dict)  # name -> (bytes, mime)
    world: Dict[str, Any] = field(default_factory=lambda: {"color": [0.05, 0.05, 0.06], "strength": 1.0})
    fps: int = 24                      # Mixxer and Blender render at 24 fps
    frame_start: int = 1
    frame_end: int = 240
    active_camera: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)             # 'resolution' [w, h]: see resolution()
    rigs: Dict[str, Tuple[bytes, bytes]] = field(default_factory=dict)  # key -> (JSON, binary): kept skeletons (rig.py)

    # ---------------- settings ----------------
    def resolution(self) -> Tuple[int, int]:
        """Render size (width, height) in pixels: meta['resolution'] = [w, h] when it holds two
        positive whole numbers (a 'WxH' text like '1280x720' is read too), else (1920, 1080)
        (Mixxer's). Read-only."""
        r = self.meta.get("resolution") if isinstance(self.meta, dict) else None
        if isinstance(r, str):                         # '1920x1080' (never r[0], r[1] = '1', '9')
            parts = r.lower().replace("*", "x").replace("×", "x").split("x")
            r = parts if len(parts) == 2 else None
        elif isinstance(r, np.ndarray):
            r = r.tolist() if r.ndim == 1 else None
        if not isinstance(r, (list, tuple)) or len(r) != 2 or any(isinstance(v, (bool, np.bool_)) for v in r):
            return DEFAULT_RESOLUTION
        try:
            w, h = float(r[0]), float(r[1])
        except (TypeError, ValueError, OverflowError):
            return DEFAULT_RESOLUTION
        if not (math.isfinite(w) and math.isfinite(h)) or w != int(w) or h != int(h):
            return DEFAULT_RESOLUTION
        if not (1 <= w <= 65536 and 1 <= h <= 65536):
            return DEFAULT_RESOLUTION
        return int(w), int(h)

    # ---------------- naming / lookup ----------------
    def unique_name(self, base: str) -> str:
        """base, or a free name made from it (see the module function unique_name)."""
        return unique_name(base, self.objects)

    def unique_material_name(self, base: str) -> str:
        base = base or "mat"
        if base not in self.materials:
            return base
        i = 2
        while f"{base}{i}" in self.materials:
            i += 1
        return f"{base}{i}"

    def get(self, name: Optional[str], kinds: Optional[Iterable[str]] = None) -> Obj:
        """Find one object by name (case-insensitive). With no name, or 'it' / 'this' / 'that' (when no object
        has that name), picks the only object of the wanted kinds. Errors list the choices so a model can
        retry; an object of another kind names the ones that fit (kind_error)."""
        kinds = tuple(kinds) if kinds else None
        pool = [o for o in self.objects.values() if kinds is None or o.kind in kinds]
        if name and str(name).strip().lower() in PRONOUNS and str(name).strip().lower() not in \
                {k.lower() for k in self.objects}:
            if len(pool) == 1:
                return pool[0]
            if pool:
                raise C3DError(f"which object is '{name}'? use its name: {', '.join(o.name for o in pool[:12])}")
            name = None
        if not name:
            if len(pool) == 1:
                return pool[0]
            what = "/".join(kinds) if kinds else "object"
            if not pool:
                raise C3DError(f"no {what} in the scene. Add or import one first")
            raise C3DError(f"which {what}? choose one of: {', '.join(o.name for o in pool)}")
        if name in self.objects:
            o = self.objects[name]
        else:
            low = {k.lower(): k for k in self.objects}
            if name.lower() in low:
                o = self.objects[low[name.lower()]]
            elif self.by_file_name(name) is not None:     # (last: the name it had in its file, 'asset' for crate)
                o = self.by_file_name(name)
            else:
                # a near name of the kinds wanted first ('downsample pointcloud' -> the points, not the mesh
                # 'photo'); when none is near and only some objects fit, the ones that fit are named
                fit = [x.name for x in pool] if kinds else []
                close = difflib.get_close_matches(name, fit, n=3, cutoff=0.5) if fit else []
                if not close and (not fit or len(fit) == len(self.objects)):
                    close = difflib.get_close_matches(name, list(self.objects), n=3, cutoff=0.5)
                hint = f" did you mean {' or '.join(close)}?" if close else ""
                if not close and fit and len(fit) < len(self.objects):
                    want = "/".join(KIND_WORDS.get(k, k) for k in kinds)
                    hint = f" {want} here: {', '.join(fit[:10])}" + (" ..." if len(fit) > 10 else "") + "."
                came = self.from_file(name)          # 'robot_on_slab.glb': the file robot came from
                if came:
                    raise C3DError(f"no object named '{name}': that is the file {', '.join(o.name for o in came[:6])}"
                                   f" came from. objects: {', '.join(self.objects)}")
                if not self.objects:                 # (an add before it failed, or nothing was made yet)
                    raise C3DError(f"no object named '{name}': the scene is empty. add, text or import something "
                                   f"first")
                raise C3DError(f"no object named '{name}'.{hint} objects: {', '.join(self.objects) or '(none)'}")
        if kinds and o.kind not in kinds:
            raise self.kind_error(o, kinds)
        return o

    def file_names(self) -> Dict[str, "Obj"]:
        """{name from a file, lower case: object} for each name in the file an object came from (meta['name_in_file'],
        kept where the scene calls it something else) that only one object has: words that name it in command lines
        (by_file_name; the parser, and export's file slot, count them as object names)."""
        hits: Dict[str, List[Obj]] = {}
        for o in self.objects.values():
            f = o.meta.get("name_in_file") if isinstance(o.meta, dict) else None
            if isinstance(f, str) and f:
                hits.setdefault(f.lower(), []).append(o)
        return {k: v[0] for k, v in hits.items() if len(v) == 1}

    def by_file_name(self, name: Any) -> Optional["Obj"]:
        """The one object whose name in the file it came from is `name`, in any case; None when none or several are.
        get() tries it last, after the objects' own names, so a line that calls a part what its file calls it ('scale
        asset 2' after crate.glb opened as crate) still finds it."""
        return self.file_names().get(str(name).lower())

    def kind_error(self, o: Obj, kinds: Iterable[str], verb: str = "") -> C3DError:
        """The error for an object of a kind a command cannot use: what it is, what fits and which objects here
        are that, and for points given to a mesh command the command for stray points:
        "'pts' is a point cloud; noise works on meshes: rock. for stray points: denoise pts",
        "'photo' is a mesh; this needs points/splats: photo_points, photo_splats"."""
        kinds = tuple(kinds)
        fit = [x.name for x in self.objects.values() if x.kind in kinds and x is not o]
        want = "/".join(KIND_WORDS.get(k, k) for k in kinds)
        msg = f"'{o.name}' is {a_kind(o.kind)}; {verb + ' works on' if verb else 'this needs'} {want}"
        if fit:
            msg += ": " + ", ".join(fit[:10]) + (f" (+{len(fit) - 10} more)" if len(fit) > 10 else "")
        else:
            msg += " and the scene has none"
        if o.kind in ("points", "splats") and "mesh" in kinds and not {"points", "splats"} & set(kinds):
            msg += f". for stray points: denoise {o.name}"
        elif o.kind == "mesh" and "mesh" not in kinds and {"points", "splats"} & set(kinds) and not fit:
            msg += f". points from it: sample {o.name} 50k"
        return C3DError(msg)

    def select(self, name: Optional[str], kinds: Optional[Iterable[str]] = None) -> List[Obj]:
        """Like get(), but 'all' (or '*') returns every matching object, and a list, range or wildcard (is_group)
        the ones it names (group)."""
        kinds = tuple(kinds) if kinds else None
        if name in ("all", "*", "everything"):
            pool = [o for o in self.objects.values() if kinds is None or o.kind in kinds]
            if not pool:
                raise C3DError(f"no {'/'.join(kinds) if kinds else 'objects'} in the scene. Add or import one first")
            return pool
        if self.is_group(name) and self.names_any(name):    # (one that names nothing: get's error, as any word)
            return self.group(name, kinds)
        return [self.get(name, kinds)]

    def is_group(self, word: Any) -> bool:
        """word names several objects the way pick reads them, in an object slot: a Group, or text with a list (a,b;
        a and b; a+b), a range (a..c) or a wildcard (a*) in it that is no object's own name (in any case, or a name
        from its file). Words typed apart by spaces alone are a list only when each is an object's name ('post1
        post2'): 'the box' and 'red box' are one name, which get() says is none ('did you mean box?')."""
        if isinstance(word, Group):
            return True
        w = str(word or "").strip() if isinstance(word, str) else ""
        if not w or w.lower() in ("all", "*", "everything") or not _GROUP_RE.search(w) or \
                not any(ch.isalpha() or ch in "*?" for ch in w):
            return False
        low = {k.lower() for k in self.objects}
        if w.lower() in low or self.by_file_name(w) is not None:
            return False
        if not _LISTED_RE.search(w):
            known = low | set(self.file_names())
            return all(t.lower() in known for t in w.split())
        return True

    def names_any(self, word: Any) -> bool:
        """Some piece of a list, range or wildcard names an object here: a name (or a name from its file), an end
        of a range, or a wildcard's match. A group that names nothing gets get()'s error for the whole word, as any
        word that names nothing does."""
        low = {k.lower() for k in self.objects} | set(self.file_names())
        for t in group_parts(word):
            tl = t.lower()
            if tl in low or tl in ("all", "*", "everything"):
                return True
            if ".." in t.strip(".") and any(e.lower() in low for e in t.split("..", 1)):
                return True
            if ("*" in t or "?" in t) and any(fnmatch.fnmatchcase(k.lower(), tl) for k in self.objects):
                return True
        return False

    def group(self, word: Any, kinds: Optional[Iterable[str]] = None, named: Any = "same",
              verb: str = "") -> List[Obj]:
        """The objects a list, range or wildcard names in an object slot, as 'all' takes them: what pick reads, those
        a range or a wildcard sweeps in only of kinds (as 'all' takes every object of those kinds), a name typed
        whole as that name alone (named: the kinds it may be, None for any; 'same' = kinds: another kind is
        kind_error's error). A piece that names nothing gets pick's error for that piece; callers send a group that
        names nothing (names_any) to their own lookup, so it gets the error any word naming nothing gets."""
        kinds = tuple(kinds) if kinds else None
        ok_named = kinds if named == "same" else (tuple(named) if named else None)
        w = str(word or "").strip()
        if not self.names_any(w):
            self.get(w, kinds)                       # (raises: "no object named 'post1..post6'. did you mean ...")
        whole = {t.lower() for t in group_parts(w)}
        files = self.file_names()
        out: List[Obj] = []
        for o in self.pick(w):
            if o.name.lower() in whole or any(files.get(t) is o for t in whole):
                if ok_named and o.kind not in ok_named:
                    raise self.kind_error(o, ok_named, verb)
                out.append(o)
            elif kinds is None or o.kind in kinds:
                out.append(o)
        if not out:
            want = "/".join(KIND_WORDS.get(k, k) for k in kinds) if kinds else "objects"
            fit = [o.name for o in self.objects.values() if kinds is None or o.kind in kinds]
            raise C3DError(f"{w} names no {want}" + (f". {want} here: {', '.join(fit[:10])}" if fit else
                                                     f", and the scene has none"))
        return out

    def from_file(self, word: Optional[str]) -> List[Obj]:
        """The objects that came from the file a word names (meta['file'], set by import and open): the word or
        its stem is that file's name or stem, any case ('robot_on_slab.glb', 'robot_on_slab' -> robot); a word
        that is an object's own name names no file. A model's extension is left off ('door.001' keeps its dot)."""
        w = str(word or "").strip().lower()
        if not w or w in {k.lower() for k in self.objects}:
            return []

        def stem(s: str) -> str:
            base, ext = os.path.splitext(s)
            return base if ext in MODEL_EXTS and base else s
        out = []
        for o in self.objects.values():
            f = o.meta.get("file") if isinstance(o.meta, dict) else None
            if isinstance(f, str) and f.strip() and (w == f.strip().lower() or stem(w) == stem(f.strip().lower())):
                out.append(o)
        return out

    def pick(self, text: Optional[str], kinds: Optional[Iterable[str]] = None,
             skipped: Optional[List[Tuple[str, str]]] = None) -> List[Obj]:
        """The objects a word names, for commands that take several: a name ('crate'; a whole name always wins),
        a list ('crate,crate_2', 'rock and tree', 'a+b'), a range in scene order ('crate..crate_5'), a wildcard
        ('crate*', any case) or 'all'. A range whose ends are one series of copies (series_stem: array's
        post..post_6, rock..rock5) takes only that series, so a rail added between a post and its copies is never
        swept in; other ends ('a..c') take everything between. Duplicates are left out, the order kept. A name
        that is no object is get()'s error; a wildcard that matches nothing says so. skipped (a list) gets
        (name, range) for each object a range passed over as no part of its series (range_note says it)."""
        kinds = tuple(kinds) if kinds else None
        word = str(text or "").strip()
        if word.lower() in {k.lower() for k in self.objects}:
            return [self.get(word, kinds)]
        toks = group_parts(word)
        if not toks:
            return [self.get(None, kinds)]
        out: List[Obj] = []
        passed: List[Tuple[str, str]] = []

        def keep(objs: Iterable[Obj]) -> None:
            for o in objs:
                if not any(o is x for x in out):
                    out.append(o)
        names = list(self.objects)
        low = {k.lower() for k in names}
        for t in toks:
            tl = t.lower()
            if tl in low:
                keep([self.get(t, kinds)])
            elif tl in ("all", "*", "everything"):
                keep(self.select("all", kinds))
            elif ".." in t.strip(".") and not tl.startswith(".") and not tl.endswith("."):    # crate..crate_5
                a, b = t.split("..", 1)                  # (its ends by name; the kinds wanted from those between)
                oa, ob = self.get(a), self.get(b)
                i, j = names.index(oa.name), names.index(ob.name)
                stem = series_stem(oa.name, ob.name)
                for n in names[min(i, j):max(i, j) + 1]:
                    if kinds is not None and self.objects[n].kind not in kinds:
                        continue
                    if stem is not None and not in_series(n, stem):
                        passed.append((n, t))
                        continue
                    keep([self.objects[n]])
            elif "*" in t or "?" in t:
                hits = [o for o in self.objects.values() if (kinds is None or o.kind in kinds)
                        and fnmatch.fnmatchcase(o.name.lower(), tl)]
                if not hits:
                    raise C3DError(f"no object matches '{t}'. objects: {', '.join(names) or '(none)'}")
                keep(hits)
            else:
                keep([self.get(t, kinds)])
        if skipped is not None:                      # (one named another way is taken, not passed over)
            taken = {o.name for o in out}
            skipped.extend(p for p in passed if p[0] not in taken and p not in skipped)
        return out

    def add(self, obj: Obj) -> Obj:
        if obj.kind not in KINDS:
            raise C3DError(f"unknown object kind '{obj.kind}'")
        obj.name = self.unique_name(obj.name)
        self.objects[obj.name] = obj
        if obj.kind == "camera" and self.active_camera is None:
            self.active_camera = obj.name
        return obj

    def remove(self, name: str) -> None:
        o = self.get(name)
        del self.objects[o.name]
        for other in self.objects.values():
            if other.parent == o.name:
                other.parent = None
        if self.active_camera == o.name:
            cams = [c.name for c in self.objects.values() if c.kind == "camera"]
            self.active_camera = cams[0] if cams else None

    def rename(self, old: str, new: str) -> Obj:
        o = self.get(old)
        if not str(new or "").strip():
            raise C3DError("new name is empty")
        new = clean_name(new, "")                 # ('a;b' -> 'a_b': a name commands can type)
        if not new:
            raise C3DError("new name has no letters or digits. use letters, digits, _ . -, like: rename rock boulder")
        if new in self.objects and new != o.name:
            raise C3DError(f"an object named '{new}' already exists")
        items = list(self.objects.items())
        self.objects = {(new if k == o.name else k): v for k, v in items}
        for other in self.objects.values():
            if other.parent == o.name:
                other.parent = new
        if self.active_camera == o.name:
            self.active_camera = new
        o.name = new
        return o

    def ensure_material(self, name: str, **kw) -> Material:
        if name not in self.materials:
            self.materials[name] = Material(name=name, **kw)
        return self.materials[name]

    def texture_of(self, m: Optional[Material]) -> Optional[str]:
        """The key of the image texture a material shows (its base-colour map), or None: no texture, or a key
        that names no image in this scene (it shows nothing)."""
        key = getattr(m, "texture", None) if m is not None else None
        return key if isinstance(key, str) and key in self.images else None

    def look_words(self, m: Material) -> str:
        """A material in a few words for the scene summary: '#e01b24 glossy'. An image texture covers the
        colour: 'textured glossy', or 'textured glossy, tinted #e01b24' when the colour (not white) multiplies
        it. Reads no picture: the summary runs after every agent step."""
        hx = color_to_hex(m.color)
        if not self.texture_of(m):
            return f"{hx} {m.preset}"
        return f"textured {m.preset}" + ("" if hx == "#ffffff" else f", tinted {hx}")

    def material_text(self, m: Material, size: bool = False) -> str:
        """A material's look and colour for answers and info: 'glossy #e01b24'. With an image texture:
        'glossy, texture checker tinted #e01b24,' (no 'tinted' when the colour is white; the comma at the end
        keeps the numbers that follow apart). size=True adds the picture's size, read from its header
        ('texture checker 64x64'), when it can be read."""
        hx = color_to_hex(m.color)
        key = self.texture_of(m)
        if not key:
            return f"{m.preset} {hx}"
        wh = ""
        if size:
            try:
                from PIL import Image
                with Image.open(io.BytesIO(self.images[key][0])) as im:
                    wh = f" {int(im.size[0])}x{int(im.size[1])}"
            except Exception:  # noqa: BLE001 - no Pillow, or bytes it cannot read: the size is left out
                wh = ""
        return f"{m.preset}, texture {key}{wh}" + ("" if hx == "#ffffff" else f" tinted {hx}") + ","

    # ---------------- transforms / bounds ----------------
    def world_matrix(self, obj: Union[str, Obj]) -> np.ndarray:
        o = self.objects[obj] if isinstance(obj, str) else obj
        m = o.local_matrix()
        seen = {o.name}
        while o.parent and o.parent in self.objects and o.parent not in seen:
            o = self.objects[o.parent]
            seen.add(o.name)
            m = o.local_matrix() @ m
        return m

    def world_positions(self, obj: Union[str, Obj]) -> Optional[np.ndarray]:
        """World-space positions (float32): geometry vertices/points/centres, or the location of a
        light, camera or empty. None for geometry without data."""
        o = self.objects[obj] if isinstance(obj, str) else obj
        if o.kind in GEOMETRY_KINDS and o.data is not None and len(o.data.positions):
            return transform_points(self.world_matrix(o), o.data.positions)
        if o.kind in ("light", "camera", "empty"):
            return transform_points(self.world_matrix(o), np.zeros((1, 3)))
        return None

    def world_positions64(self, obj: Union[str, Obj]) -> Optional[np.ndarray]:
        """world_positions in float64: the transform is not rounded to float32, so an object at
        x=0.3 reports 0.3, not 0.30000001."""
        o = self.objects[obj] if isinstance(obj, str) else obj
        if o.kind in GEOMETRY_KINDS and o.data is not None and len(o.data.positions):
            m = self.world_matrix(o)
            return np.asarray(o.data.positions, dtype=np.float64) @ m[:3, :3].T + m[:3, 3]
        if o.kind in ("light", "camera", "empty"):
            return self.world_matrix(o)[:3, 3][None, :].copy()
        return None

    def bounds(self, obj: Union[str, Obj, None] = None, geometry_only: bool = True):
        """World-space (min, max) float64 of one object, or of all visible geometry when obj is
        None. Rows with NaN/inf are skipped (one broken vertex does not make the bounds NaN);
        None when nothing finite is left."""
        if obj is not None:
            objs = [self.objects[obj] if isinstance(obj, str) else obj]
        else:
            objs = [o for o in self.objects.values()
                    if o.visible and (not geometry_only or o.kind in GEOMETRY_KINDS)]
        lo = hi = None
        for o in objs:
            p = self.world_positions64(o)
            if p is None or not len(p):
                continue
            with np.errstate(invalid="ignore"):
                ok = np.isfinite(p).all(axis=1)
            if not ok.all():
                p = p[ok]
                if not len(p):
                    continue
            a, b = p.min(axis=0), p.max(axis=0)
            lo = a if lo is None else np.minimum(lo, a)
            hi = b if hi is None else np.maximum(hi, b)
        if lo is None:
            return None
        return lo.astype(np.float64), hi.astype(np.float64)

    # ---------------- stats / summary ----------------
    def stats(self) -> Dict[str, int]:
        s = {"objects": len(self.objects), "tris": 0, "verts": 0, "points": 0, "splats": 0}
        for o in self.objects.values():
            if o.data is None:
                continue
            if o.kind == "mesh":
                s["tris"] += o.data.n_faces
                s["verts"] += o.data.n_verts
            elif o.kind == "points":
                s["points"] += o.data.n_points
            elif o.kind == "splats":
                s["splats"] += o.data.n_splats
        return s

    def describe_object(self, o: Obj) -> str:
        def v3(v, nd=2):
            return ",".join(fmt_num(x, nd) for x in v)
        parts = [f"{o.name:<12}", f"{o.kind:<6}"]
        if o.kind in GEOMETRY_KINDS:
            if o.data is None:
                parts.append("no data")
            elif o.kind == "mesh":
                parts.append(f"{o.data.n_faces:,} tris")
            elif o.kind == "points":
                parts.append(f"{o.data.n_points:,} points")
            else:
                parts.append(f"{o.data.n_splats:,} splats")
            b = self.bounds(o)
            if b is not None:
                d = b[1] - b[0]
                parts.append(f"size {d[0]:.2f}x{d[1]:.2f}x{d[2]:.2f}m")
                c = (b[0] + b[1]) / 2
                parts.append(f"center {v3(c)} bottom z={b[0][2] + 0.0:.2f}")
                parts += self._slab_note(o)
                parts += origin_part(self, o, b)
            if o.materials:
                m = self.materials.get(o.materials[0])
                if m:              # (a later slot's picture covers its colour too: 'mat glass(..), body textured')
                    more = [n for n in dict.fromkeys(o.materials[1:]) if n != o.materials[0] and
                            self.texture_of(self.materials.get(n))]
                    parts.append(f"mat {m.name}({self.look_words(m)})" + (
                        f", {', '.join(more[:3])}{', ...' if len(more) > 3 else ''} textured" if more else ""))
            elif o.kind == "mesh" and o.data is not None and o.data.colors is not None:
                parts.append("vertex colors")
        elif o.kind == "light" and o.data is not None:
            parts.append(f"{o.data.kind} power {o.data.power:g} color {color_to_hex(o.data.color)} at {v3(o.location)}")
        elif o.kind == "camera" and o.data is not None:
            parts.append(f"{o.data.lens_mm:g}mm at {v3(o.location)}")
            if o.data.anim is not None:
                parts.append(f"anim {o.data.anim.preset or 'custom'} {o.data.anim.n_frames} frames")
            if self.active_camera == o.name:
                parts.append("(active)")
        if tuple(o.rotation) != (0.0, 0.0, 0.0):
            parts.append(f"rot {v3(o.rotation, 1)}")
        if tuple(o.scale) != (1.0, 1.0, 1.0):
            parts.append(f"scale {v3(o.scale, 3)}")
        if not o.visible:
            parts.append("hidden")
        if o.parent:
            parts.append(f"parent {o.parent}")
        rig = self._rig_words(o)
        if rig:
            parts.append(rig)
        return " ".join(parts)

    def _rig_words(self, o: Obj) -> str:
        """describe_object's skeleton part: 'rigged (65 bones, 20 animations)' (kept: rig_of; one word and its
        brackets, so no word before it reads as part of it, as 'hidden skeleton' would), '(static: unrig dropped its
        skeleton of 65 bones and 20 animations)', '(static: its skeleton of 65 bones and 20 animations were not kept
        on import)', or '' for an object from no rigged file."""
        counts = o.rig_counts()
        if counts is None:
            return ""
        nb, an = counts
        bones = f"{nb} bone{'s' if nb != 1 else ''}" if nb else ""
        anims = f"{an} animation{'s' if an != 1 else ''}" if an else ""
        if self.rig_of(o) is not None:
            return "rigged" + (f" ({', '.join(x for x in (bones, anims) if x)})" if bones or anims else "")
        rig = o.meta["rig"]
        what = "its skeleton" + (f" of {bones}" if bones else "") + (f" and {anims}" if anims else "")
        dropped = rig.get("dropped")
        if isinstance(dropped, str) and dropped:
            return f"(static: {dropped} dropped {what})"
        if "key" in rig:                          # (a skeleton this scene no longer holds: a damaged or edited file)
            return f"(static: {what} {'were' if an else 'was'} lost)"
        # came from a rigged file whose skeleton could not be kept on import
        return f"(static: {what} {'were' if an else 'was'} not kept on import)"

    def rig_of(self, o: Obj) -> Optional[Dict[str, Any]]:
        """o's kept skeleton (rig.py): its meta['rig'] when o is a mesh whose rig's key names one this scene holds
        (Scene.rigs) and whose joints and weights fit its vertices and skin (one row of 4 per vertex, every joint
        below the skin's bones); else None, so a damaged or hand-edited scene reads as a static mesh, never an error."""
        rig = o.meta.get("rig") if isinstance(o.meta, dict) else None
        if not isinstance(rig, dict) or o.kind != "mesh" or not isinstance(o.data, Mesh):
            return None
        key = rig.get("key")
        if not isinstance(key, str) or key not in self.rigs:
            return None
        m = o.data
        n = m.n_verts
        if n == 0 or m.joints is None or m.weights is None or m.joints.shape != (n, 4) or m.weights.shape != (n, 4):
            return None
        bones = rig.get("bones")
        if not (isinstance(bones, int) and not isinstance(bones, bool) and 1 <= bones <= 65536):
            return None
        for k in ("skin", "inst"):
            v = rig.get(k, 0)
            if not (isinstance(v, int) and not isinstance(v, bool) and v >= 0):
                return None
        if int(m.joints.max()) >= bones:
            return None
        return rig

    def _slab_note(self, o: Obj) -> List[str]:
        """['on a 3 cm slab 1.99x1.99m (part of the mesh)'] for a mesh standing on a base slab (the floor a 3D
        generator leaves: mesh_utils.slab_of, kept on the Mesh, so a summary pays for it once), else []. A fact
        only, no command: a pedestal can be part of the design (info and the errors name clean <obj> --slab)."""
        if o.kind != "mesh" or o.data is None:
            return []
        from . import mesh_utils as mu                  # (mesh_utils imports this module)
        s = mu.slab_of(self, o)
        return [f"on {mu.slab_words(s)} (part of the mesh)"] if s else []

    def summary(self, max_objects: int = 25) -> str:
        s = self.stats()
        head = f"{s['objects']} objects | {s['tris']:,} tris"
        if s["points"]:
            head += f" | {s['points']:,} points"
        if s["splats"]:
            head += f" | {s['splats']:,} splats"
        head += f" | Z-up meters | {self.fps}fps frames {self.frame_start}-{self.frame_end}"
        lines = [head]
        objs = list(self.objects.values())
        for o in objs[:max_objects]:
            lines.append("  " + self.describe_object(o))
        if len(objs) > max_objects:
            lines.append(f"  ... and {len(objs) - max_objects} more (use 'list')")
        if not objs:
            lines.append("  (empty scene: add, text or import something)")
        return "\n".join(lines)

    def copy(self) -> "Scene":
        return copy.deepcopy(self)

    # ---------------- save / load ----------------
    def save(self, path: str) -> str:
        path = os.path.abspath(path)
        d = os.path.dirname(path) or "."
        os.makedirs(d, exist_ok=True)
        arrays: Dict[str, np.ndarray] = {}
        objs_json = []
        for i, o in enumerate(self.objects.values()):
            oj = {"name": o.name, "kind": o.kind, "location": [float(x) for x in o.location],
                  "rotation": [float(x) for x in o.rotation], "scale": [float(x) for x in o.scale],
                  "materials": list(o.materials), "parent": o.parent, "visible": bool(o.visible),
                  "meta": _jsonable(o.meta)}
            data = None
            if o.kind in GEOMETRY_KINDS and o.data is not None:
                data = {"arrays": {}}
                if o.kind == "mesh":
                    data["smooth"] = bool(o.data.smooth)
                if o.kind == "points":
                    data["point_size"] = float(o.data.point_size)
                for key in type(o.data).ARRAYS:
                    arr = getattr(o.data, key)
                    if arr is not None:
                        ref = f"arrays/{i:04d}_{key}.npy"
                        arrays[ref] = arr
                        data["arrays"][key] = ref
            elif o.kind == "light" and o.data is not None:
                data = o.data.to_json()
            elif o.kind == "camera" and o.data is not None:
                data = o.data.to_json()
                if o.data.anim is not None:
                    a = o.data.anim
                    data["anim"] = {"preset": a.preset, "params": _jsonable(a.params), "arrays": {}}
                    for key in CameraAnim.ARRAYS:
                        ref = f"arrays/{i:04d}_cam_{key}.npy"
                        arrays[ref] = getattr(a, key)
                        data["anim"]["arrays"][key] = ref
            oj["data"] = data
            objs_json.append(oj)
        imgs = {}
        for j, (name, (blob, mime)) in enumerate(self.images.items()):
            ext = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}.get(mime, "bin")
            imgs[name] = {"file": f"images/{j:03d}.{ext}", "mime": mime}
        rigs = self._rig_parts()
        doc = {"format": FORMAT, "version": FORMAT_VERSION, "unit": "m", "up": "Z",
               "fps": self.fps, "frame_start": self.frame_start, "frame_end": self.frame_end,
               "active_camera": self.active_camera, "world": _jsonable(self.world),
               "materials": {k: m.to_json() for k, m in self.materials.items()},
               "images": imgs, "objects": objs_json, "meta": _jsonable(self.meta)}
        if rigs:
            doc["rigs"] = {k: {"json": js, "bin": bn} for k, (js, bn, _, _) in rigs.items()}
        fd, tmp = tempfile.mkstemp(prefix=".c3d_", suffix=".tmp", dir=d)
        try:
            with os.fdopen(fd, "w+b") as fh:     # (written through the new file itself, never by its name)
                with zipfile.ZipFile(fh, "w", compression=zipfile.ZIP_STORED) as z:
                    z.writestr("scene.json", json.dumps(doc, indent=1))
                    for ref, arr in arrays.items():
                        buf = io.BytesIO()
                        np.save(buf, np.ascontiguousarray(arr), allow_pickle=False)
                        z.writestr(ref, buf.getvalue())
                    for name, (blob, mime) in self.images.items():
                        z.writestr(imgs[name]["file"], blob)
                    for js, bn, jdata, bdata in rigs.values():     # (a rig's JSON is mostly keys: deflated)
                        z.writestr(js, jdata, compress_type=zipfile.ZIP_DEFLATED)
                        z.writestr(bn, bdata)
                keep_mode(fh.fileno(), path)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        return path

    def _rig_parts(self) -> Dict[str, Tuple[str, str, bytes, bytes]]:
        """The rigs save writes: only those an object's meta['rig'] still names (unrig, delete and join leave the
        others behind). key -> (JSON part, binary part, JSON bytes, binary bytes)."""
        used = {o.meta["rig"]["key"] for o in self.objects.values() if isinstance(o.meta, dict)
                and isinstance(o.meta.get("rig"), dict) and isinstance(o.meta["rig"].get("key"), str)}
        out = {}
        for k, (js, bn) in self.rigs.items():
            if k in used:
                i = len(out)
                out[k] = (f"rigs/{i:03d}.json", f"rigs/{i:03d}.bin", bytes(js), bytes(bn))
        return out

    @staticmethod
    def load(path: str) -> "Scene":
        """Read a .c3d file. A file that is not one, or one whose parts are broken (JSON of the wrong types,
        missing or cut-short arrays, parts that unpack to far more than the file holds), is a C3DError
        '... is a damaged Chimera3D scene (why)'; nothing is read before its size is checked."""
        if not os.path.exists(path):
            raise C3DError(f"scene file not found: {path}")
        try:
            z = zipfile.ZipFile(path, "r")
        except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, ValueError):
            raise C3DError(f"{path} is not a Chimera3D scene (.c3d)") from None
        with z:
            try:
                return _load_zip(z, path)
            except _Damaged as e:
                raise C3DError(f"{path} is a damaged Chimera3D scene ({e}). use a backup, or import its "
                               f"files again") from None
            except C3DError:
                raise
            except MemoryError:
                raise C3DError(f"{path} is too big to load in memory") from None
            except (zipfile.BadZipFile, KeyError, ValueError, TypeError, IndexError, AttributeError,
                    NotImplementedError, EOFError, zlib.error, UnicodeDecodeError, OverflowError,
                    RecursionError, RuntimeError) as e:
                raise C3DError(f"{path} is a damaged Chimera3D scene ({type(e).__name__}: "
                               f"{str(e)[:80]}). use a backup, or import its files again") from None


# --------------------------------------------------------------------------
# reading a .c3d file safely
# --------------------------------------------------------------------------
# Our own files are stored, not deflated (only a rig's JSON is), so their parts unpack to about the file's size. A
# file whose parts would unpack to much more (a 'zip bomb': 300 MB of zeros in a 292 KB file), or that names one
# big part from many objects, is refused before anything is unpacked. Each part is unpacked once.

LOAD_FLOOR = 64 * 2 ** 20       # a .c3d may always unpack to this much ...
LOAD_RATIO = 100                # ... or to this many times its size on disk
JSON_MAX = 64 * 2 ** 20         # scene.json itself
MAX_LOAD_FRAME = 1_048_574      # Blender's frame range (either side of 0)


class _Damaged(Exception):
    """Why a .c3d file is damaged (Scene.load turns it into a C3DError)."""


def _need(ok: bool, why: str) -> None:
    if not ok:
        raise _Damaged(why)


def _jnum(v: Any, what: str, lo: float = -math.inf, hi: float = math.inf) -> float:
    _need(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v), f"{what} is not a number")
    _need(lo <= v <= hi, f"{what} {v:g} is out of range")
    return float(v)


def _jint(v: Any, what: str, lo: int, hi: int) -> int:
    f = _jnum(v, what, lo, hi)
    _need(f == int(f), f"{what} is not a whole number")
    return int(f)


def _jvec(v: Any, what: str, n: int = 3, n_max: Optional[int] = None) -> Tuple[float, ...]:
    _need(isinstance(v, (list, tuple)) and n <= len(v) <= (n_max or n), f"{what} is not {n} numbers")
    return tuple(_jnum(x, what) for x in v)


def _jname(v: Any, what: str) -> str:
    _need(isinstance(v, str) and v.strip() != "", f"{what} is not text")
    return v


def _jdict(v: Any, what: str) -> Dict[str, Any]:
    """A JSON object; null (a hand-edited file) reads as {}."""
    if v is None:
        return {}
    _need(isinstance(v, dict), f"{what} is not a JSON object")
    return v


def _jbool(v: Any, what: str) -> bool:
    _need(isinstance(v, bool) or v in (0, 1), f"{what} is not true or false")
    return bool(v)


def _npy(data: bytes, what: str) -> np.ndarray:
    """A .npy array from bytes, after checking its header asks for no more data than the bytes hold."""
    f = io.BytesIO(data)
    fmt = np.lib.format
    version = fmt.read_magic(f)
    if version == (1, 0):
        shape, _, dtype = fmt.read_array_header_1_0(f)
    else:
        shape, _, dtype = fmt.read_array_header_2_0(f)
    _need(not dtype.hasobject, f"{what} holds Python objects")
    count = 1
    for n in shape:
        count *= int(n)
    _need(count * dtype.itemsize <= len(data) - f.tell(), f"{what} is cut short")
    return np.load(io.BytesIO(data), allow_pickle=False)


def _array_refs(dj: Dict[str, Any], what: str, allowed: Sequence[str]) -> Dict[str, str]:
    refs = _jdict(dj.get("arrays"), f"{what} arrays")
    for key, ref in refs.items():
        _need(key in allowed, f"{what} has an unknown array '{key}'")
        _need(isinstance(ref, str), f"{what} array '{key}' is not a file name")
    return refs


def _g(d: Dict[str, Any], key: str, default: Any) -> Any:
    """d[key], or the default when it is missing or null (a hand-edited file)."""
    v = d.get(key)
    return default if v is None else v


def _load_zip(z: zipfile.ZipFile, path: str) -> "Scene":
    infos = {i.filename: i for i in z.infolist()}
    _need("scene.json" in infos, "no scene.json inside")
    size = max(os.path.getsize(path), 1)
    limit = max(LOAD_FLOOR, LOAD_RATIO * size)
    _need(infos["scene.json"].file_size <= min(JSON_MAX, limit), "its scene.json is far too big")
    doc = json.loads(z.read("scene.json"))
    _need(isinstance(doc, dict) and doc.get("format") == FORMAT, "scene.json is not a Chimera3D scene")

    objs_j = doc.get("objects") or []
    mats_j = _jdict(doc.get("materials"), "materials")
    imgs_j = _jdict(doc.get("images"), "images")
    rigs_j = _jdict(doc.get("rigs"), "rigs")
    _need(isinstance(objs_j, list), "objects is not a list")

    # every part the scene names (an object naming a part twice counts twice), checked before any is read
    refs: List[str] = []
    for oj in objs_j:
        _need(isinstance(oj, dict), "an object is not a JSON object")
        dj = oj.get("data")
        if isinstance(dj, dict):
            refs += [r for r in _jdict(dj.get("arrays"), "arrays").values() if isinstance(r, str)]
            aj = dj.get("anim")
            if isinstance(aj, dict):
                refs += [r for r in _jdict(aj.get("arrays"), "camera arrays").values() if isinstance(r, str)]
    for info in imgs_j.values():
        if isinstance(info, dict) and isinstance(info.get("file"), str):
            refs.append(info["file"])
    for k, info in rigs_j.items():
        _need(isinstance(info, dict) and isinstance(info.get("json"), str) and isinstance(info.get("bin"), str),
              f"rig {k} has no files")
        refs += [info["json"], info["bin"]]
    for r in refs:
        _need(r in infos, f"'{r}' is missing")
    total = infos["scene.json"].file_size + sum(infos[r].file_size for r in refs)
    _need(total <= limit, f"its parts unpack to {total / 1e6:,.0f} MB from a {size / 1e6:,.1f} MB file")

    cache: Dict[str, bytes] = {}

    def part(ref: str) -> bytes:
        if ref not in cache:
            cache[ref] = z.read(ref)
        return cache[ref]

    def arr(ref: str, what: str) -> np.ndarray:
        return _npy(part(ref), what)

    world = _jdict(doc.get("world"), "world")
    if "color" in world:
        world["color"] = list(_jvec(world["color"], "the world colour", 3, 4))
    if "strength" in world:
        world["strength"] = _jnum(world["strength"], "the world strength", 0)
    sc = Scene(fps=_jint(_g(doc, "fps", 24), "fps", 1, 1000),
               frame_start=_jint(_g(doc, "frame_start", 1), "frame_start", -MAX_LOAD_FRAME, MAX_LOAD_FRAME),
               frame_end=_jint(_g(doc, "frame_end", 240), "frame_end", -MAX_LOAD_FRAME, MAX_LOAD_FRAME),
               world=world, meta=doc["meta"] if isinstance(doc.get("meta"), dict) else {})

    for k, v in mats_j.items():
        mj = _jdict(v, f"material {k}")
        color = _jvec(_g(mj, "color", (0.8, 0.8, 0.8, 1.0)), f"material {k} colour", 3, 4)
        tex = mj.get("texture")
        _need(tex is None or isinstance(tex, str), f"material {k} texture is not a name")
        preset = _g(mj, "preset", "matte")
        _need(isinstance(preset, str), f"material {k} preset is not a word")
        meta = mj.get("meta")
        sc.materials[k] = Material(
            name=k, color=color + ((1.0,) if len(color) == 3 else ()),
            metallic=_jnum(_g(mj, "metallic", 0.0), f"material {k} metallic"),
            roughness=_jnum(_g(mj, "roughness", 0.5), f"material {k} roughness"),
            emission=_jvec(_g(mj, "emission", (0, 0, 0)), f"material {k} emission"),
            emission_strength=_jnum(_g(mj, "emission_strength", 0.0), f"material {k} glow"),
            preset=preset, use_vertex_colors=_jbool(_g(mj, "use_vertex_colors", True), f"material {k} setting"),
            texture=tex, double_sided=_jbool(_g(mj, "double_sided", True), f"material {k} setting"),
            meta=dict(meta) if isinstance(meta, dict) else {})

    for name, info in imgs_j.items():
        _need(isinstance(info, dict) and isinstance(info.get("file"), str), f"image {name} has no file")
        mime = info.get("mime", "image/png")
        _need(isinstance(mime, str), f"image {name} has no type")
        sc.images[name] = (part(info["file"]), mime)
    for k, info in rigs_j.items():                 # (read as they are: rig.read checks them when they are used)
        sc.rigs[k] = (part(info["json"]), part(info["bin"]))

    # a name given at load (unclean, reserved, or a repeat) is never one another object in the file has, and parents
    # and the active camera follow the object they named (the first one with that stored name)
    taken = {oj.get("name") for oj in objs_j if isinstance(oj, dict) and isinstance(oj.get("name"), str)}
    got: Dict[str, str] = {}                      # a stored name -> the name its first object got
    for oj in objs_j:
        name = _jname(oj.get("name"), "an object's name")
        kind = oj.get("kind")
        _need(kind in KINDS, f"object {name} has an unknown kind")
        what = f"object {name}"
        dj = oj.get("data")
        data: DataBlock = None
        if kind in GEOMETRY_KINDS and dj:
            dj = _jdict(dj, what)
            cls = {"mesh": Mesh, "points": Points, "splats": Splats}[kind]
            kw = {k: arr(ref, f"{what} {k}") for k, ref in _array_refs(dj, what, cls.ARRAYS).items()}
            if kind == "mesh":
                data = Mesh(smooth=_jbool(_g(dj, "smooth", True), f"{what} smooth"), **kw)
            elif kind == "points":
                data = Points(point_size=_jnum(_g(dj, "point_size", 0.01), f"{what} point size", 0), **kw)
            else:
                data = Splats(**kw)
        elif kind == "light":
            dj = _jdict(dj, what)
            lk = _g(dj, "kind", "point")
            _need(lk in ("sun", "point", "spot", "area"), f"light {name} has an unknown type")
            data = Light(kind=lk, color=_jvec(_g(dj, "color", (1, 1, 1)), f"light {name} colour", 3, 4)[:3],
                         power=_jnum(_g(dj, "power", 500.0), f"light {name} power"),
                         spot_angle=_jnum(_g(dj, "spot_angle", 45.0), f"light {name} spot angle"),
                         spot_blend=_jnum(_g(dj, "spot_blend", 0.15), f"light {name} spot blend"),
                         size=_jnum(_g(dj, "size", 0.25), f"light {name} size"))
        elif kind == "camera":
            dj = _jdict(dj, what)
            anim = None
            aj = dj.get("anim")
            if aj:
                aj = _jdict(aj, f"camera {name} move")
                preset = _g(aj, "preset", "")
                _need(isinstance(preset, str), f"camera {name} move has no preset name")
                kw = {k: arr(ref, f"camera {name} {k}") for k, ref in
                      _array_refs(aj, f"camera {name} move", CameraAnim.ARRAYS).items()}
                anim = CameraAnim(preset=preset, params=_jdict(aj.get("params"), f"camera {name} params"), **kw)
            data = Camera(lens_mm=_jnum(_g(dj, "lens_mm", 50.0), f"camera {name} lens", 0.01),
                          sensor_mm=_jnum(_g(dj, "sensor_mm", 36.0), f"camera {name} sensor", 0.01),
                          clip_start=_jnum(_g(dj, "clip_start", 0.05), f"camera {name} clip start", 0),
                          clip_end=_jnum(_g(dj, "clip_end", 500.0), f"camera {name} clip end", 0), anim=anim)
        mats = oj.get("materials") or []
        _need(isinstance(mats, list) and all(isinstance(m, str) for m in mats), f"{what} materials are not names")
        parent = oj.get("parent")
        _need(parent is None or isinstance(parent, str), f"{what} parent is not a name")
        meta = oj.get("meta")
        o = Obj(name=name, kind=kind, data=data, location=_jvec(_g(oj, "location", (0, 0, 0)), f"{what} location"),
                rotation=_jvec(_g(oj, "rotation", (0, 0, 0)), f"{what} rotation"),
                scale=_jvec(_g(oj, "scale", (1, 1, 1)), f"{what} scale"), materials=list(mats), parent=parent,
                visible=_jbool(_g(oj, "visible", True), f"{what} visible"),
                meta=meta if isinstance(meta, dict) else {})
        stored = o.name
        if not _typeable(stored) or stored.lower() in RESERVED_NAMES or stored in sc.objects:
            # ('../../x', 'a;b': a name commands can type; 'all': a name commands read as every object; two objects
            # with one name: the second gets a free one)
            o.name = unique_name(stored, taken)
        taken.add(o.name)
        got.setdefault(stored, o.name)
        sc.objects[o.name] = o
    for o in sc.objects.values():
        if o.parent is not None:
            o.parent = got.get(o.parent, o.parent)
    cam = doc.get("active_camera")
    _need(cam is None or isinstance(cam, str), "active_camera is not a name")
    if cam is not None:
        cam = got.get(cam, cam)
    if cam is not None and not (cam in sc.objects and sc.objects[cam].kind == "camera"):
        cam = next((o.name for o in sc.objects.values() if o.kind == "camera"), None)   # (it names no camera)
    sc.active_camera = cam
    return sc


_NAME_OK = re.compile(r"[\w.\-]{1,48}")
_NAME_CHARS = re.compile(r"[\w.\-]+")


def _typeable(name: str) -> bool:
    """A name commands can type, of any length (Scene.add keeps a 48-character base and adds 2, 3 ... to it)."""
    return bool(_NAME_CHARS.fullmatch(name)) and not name.startswith("-") and bool(name.strip("."))
_NAME_BAD = re.compile(r"[^\w.\-]+")


def clean_name(name: Any, fallback: str = "object") -> str:
    """An object name commands can type: letters (any script), digits, '_', '.' and '-'. A clean name is kept as
    it is ('C3D_CAM_hero', 'rock.001', 'tiny_4x4'); anything else has each run of other characters made one '_',
    '_', '.' and '-' stripped from its ends and is cut to 48 characters ('../../x' -> 'x', 'a;b' -> 'a_b',
    'my rock' -> 'my_rock')."""
    s = str(name if name is not None else "").strip()
    if _NAME_OK.fullmatch(s) and not s.startswith("-") and s.strip("."):
        return s
    s = _NAME_BAD.sub("_", s.replace(" ", "_"))
    s = re.sub(r"_+", "_", s).strip("_.-")[:48].strip("_.-")
    return s or fallback


# words commands read as 'every object' (all, everything) or skip between names (delete a and b): never a name
RESERVED_NAMES = ("all", "everything", "and", "with")


def unique_name(base: str, taken) -> str:
    """base (cleaned: clean_name) when no name in `taken` has it (and it is no RESERVED_NAMES word), else a free
    name made from it:

    * a base ending in a digit keeps all of it and gets _2, _3 ...: 'gray16' -> 'gray16_2' (never 'gray2'),
      'tiny_4x4' -> 'tiny_4x4_2', 'cube2' -> 'cube2_2' (its digits may be part of the name);
    * any other base gets 2, 3 ...: 'rock' -> 'rock2', 'rock3' (a trailing '_' or '.' is dropped first).

    (Scene.unique_name uses this; so can anything that predicts the names a scene will give.)"""
    base = clean_name(base or "object")
    if base not in taken and base.lower() not in RESERVED_NAMES:
        return base
    if base[-1].isdigit():
        i = 2
        while f"{base}_{i}" in taken:
            i += 1
        return f"{base}_{i}"
    stem = base.rstrip("_.") or base
    i = 2
    while f"{stem}{i}" in taken:
        i += 1
    return f"{stem}{i}"


_COPY_NUMBER_RE = re.compile(r"[_.\-]?\d+$")


def _name_stems(name: str) -> Tuple[str, ...]:
    """A name in lower case and, when it ends in a copy number, the name without it: 'post_6' -> ('post_6', 'post'),
    'rock3' -> ('rock3', 'rock'), 'crate.002' -> ('crate.002', 'crate'), 'post' -> ('post',)."""
    low = str(name).lower()
    m = _COPY_NUMBER_RE.search(low)
    return (low, low[:m.start()]) if m is not None and m.start() > 0 else (low,)


def series_stem(a: str, b: str) -> Optional[str]:
    """The name two ends of a range share as one series of copies (Scene.pick): array's 'post'..'post_6', add's
    'rock'..'rock5', 'crate_2'..'crate_5', 'cube2'..'cube2_4' (unique_name keeps a digit) -> 'post', 'rock',
    'crate', 'cube2'; None when the ends are no series ('wall_a'..'roof')."""
    common = set(_name_stems(a)) & set(_name_stems(b))
    return max(common, key=len) if common else None


def in_series(name: str, stem: str) -> bool:
    """name is the series' own name or it with a copy number ('post', 'post_3', 'rock5', 'crate.002')."""
    return str(stem).lower() in _name_stems(name)


def range_note(skipped: Sequence[Tuple[str, str]], verb: str = "left out") -> str:
    """Scene.pick's skipped [(name, range)] in words: 'left out rail: not one of post..post_6' ('kept' for delete);
    '' when there are none."""
    by: Dict[str, List[str]] = {}
    for n, t in skipped:
        by.setdefault(t, []).append(n)
    return "; ".join(f"{verb} {', '.join(ns[:6])}" + (f" (+{len(ns) - 6} more)" if len(ns) > 6 else "")
                     + f": not one of {t}" for t, ns in by.items())


def fmt_num(x, nd: int = 2) -> str:
    """2.50 -> '2.5', 3.0 -> '3', -0.0 -> '0' (compact numbers for model-facing text)."""
    s = f"{float(x):.{nd}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _jsonable(x):
    """Make meta dicts JSON-safe (numpy scalars/arrays -> python)."""
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x

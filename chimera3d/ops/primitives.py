"""add <shape>: primitives that stand on the floor.

Geometry comes from chimera3d/geom.py (centred meshes with normals and uvs). The object
origin is the shape's centre (like Blender), and the object is placed so its bottom sits
at --at (default: on the floor at the origin).
"""
from __future__ import annotations

import difflib
import math
import re
from typing import List, Optional, Tuple

import numpy as np

from .. import geom
from ..registry import UNIT_WORDS, Arg, C3DError, Result, command, number
from ..scene import Obj, Scene, color_to_hex, fmt_num, parse_color
from .material import apply_color, color_word, object_name

SHAPES = ["cube", "sphere", "ico", "cylinder", "cone", "torus", "plane", "grid", "capsule", "pyramid",
          "tube", "disc"]
SYNONYMS = {
    "box": "cube", "block": "cube", "cuboid": "cube", "brick": "cube", "ball": "sphere", "uvsphere": "sphere",
    "globe": "sphere", "orb": "sphere", "icosphere": "ico", "geosphere": "ico", "icosahedron": "ico",
    "cyl": "cylinder", "column": "cylinder", "pillar": "cylinder", "can": "cylinder", "rod": "cylinder",
    "donut": "torus", "doughnut": "torus", "ring": "torus", "floor": "plane", "ground": "plane",
    "square": "plane", "quad": "plane", "rectangle": "plane", "pill": "capsule", "pipe": "tube",
    "circle": "disc", "disk": "disc", "tetrahedron": "pyramid", "spike": "cone",
}
NOT_SHAPES = {"text": "text HELLO", "words": "text HELLO", "letters": "text HELLO", "light": "light point",
              "lamp": "light point", "sun": "light sun", "camera": "camera", "cam": "camera"}
FLAT = ("plane", "grid", "disc")
ROUND = ("sphere", "ico", "cylinder", "cone", "torus", "capsule", "tube", "disc")
SEG_DEFAULT = {"sphere": 32, "cylinder": 32, "cone": 32, "torus": 48, "capsule": 32, "tube": 32, "disc": 32}


def _resolve_shape(s: str) -> Tuple[str, str]:
    k = "".join(ch for ch in str(s).strip().lower() if ch.isalnum())
    if k in SHAPES:
        return k, ""
    if k.endswith("s") and k[:-1] in SHAPES:
        return k[:-1], ""
    if k in SYNONYMS:
        return SYNONYMS[k], ""
    if k in NOT_SHAPES:
        raise C3DError(f"'{s}' is not a shape. For that use: {NOT_SHAPES[k]}")
    close = difflib.get_close_matches(k, SHAPES + list(SYNONYMS), n=1, cutoff=0.75)
    if close:
        sh = SYNONYMS.get(close[0], close[0])
        return sh, f"read '{s}' as {sh}"
    raise C3DError(f"unknown shape '{s}'. Shapes: {' '.join(SHAPES)}. example: add sphere ball")


LENGTH_UNITS = ("", "mm", "cm", "m", "km", "%")
_NUM_HEAD = re.compile(r"^[-+]?[\d.,_]*(?:e[-+]?\d+)?")


def _is_unit(word) -> bool:
    """A length unit typed on its own: m, cm, mm, metres, centimeters, %."""
    return UNIT_WORDS.get(str(word or "").strip().lower(), None) in LENGTH_UNITS[1:]


def _length(tok) -> float:
    """A length in metres: 2, 0.5m, 25cm, 5mm, 1km, 50% (= 0.5), long unit words too (registry.number reads
    them). ValueError for anything else, including other units (2s, 90deg are not lengths)."""
    v = number(tok, "float")
    if not isinstance(tok, (int, float)):
        unit = _NUM_HEAD.sub("", str(tok).strip().lower(), count=1).strip()
        if UNIT_WORDS.get(unit, None) not in LENGTH_UNITS and unit:
            raise ValueError(tok)
    return v


def _num(tok: str, what: str) -> float:
    """One size number in metres: 2, 0.5m, 25cm, 5mm, 50%."""
    try:
        return _length(tok)
    except (ValueError, OverflowError):
        raise C3DError(f"{what}: '{tok}' is not a number. Use 2, 25cm or x,y,z like 2,1,0.5")


def _parse_size(v) -> Tuple[float, Optional[Tuple[float, ...]]]:
    """'2' -> (2, None); '2,1,0.5' or '2x1x0.5' -> (max, (2, 1, 0.5)); '2,1' -> (2, (2, 1))."""
    if isinstance(v, (int, float)):
        return float(v), None
    s = str(v).strip().lower()
    m = re.fullmatch(r"([-+]?\d+),(\d+)\s*([a-z%]*)", s)
    if m and (int(m.group(1)) == 0 or int(m.group(2)) == 0):    # '0,5': a decimal comma (no size is 0 wide)
        return _num(f"{m.group(1)}.{m.group(2)}{m.group(3)}", "size"), None
    for ch in "x*;/ ":
        s = s.replace(ch, ",")
    parts = [p for p in s.split(",") if p]
    vals = [_num(p, "size") for p in parts]
    if len(vals) == 1:
        return vals[0], None
    if len(vals) in (2, 3):
        return max(abs(x) for x in vals), tuple(vals)
    raise C3DError("size: give one number like 2, or x,y,z like 2,1,0.5")


def _clamp(v: float, lo: float, hi: float) -> float:
    v = abs(float(v))
    return float(min(max(v, lo), hi))


def _dim(e: float) -> str:
    """Compact size text that stays readable for tiny and huge shapes."""
    e = float(e)
    if e == 0 or e >= 0.1:
        return fmt_num(e, 2 if e < 100 else 1)
    return f"{e:.3g}"


def _ico_level(seg: Optional[int]) -> int:
    if seg is None:
        return 3
    if seg <= 6:
        return int(max(0, seg))
    return int(min(6, max(1, round(math.log2(seg) - 2.16))))


def build_shape(shape: str, s: float = 1.0, radius: Optional[float] = None, height: Optional[float] = None,
                segments: Optional[int] = None, thickness: Optional[float] = None,
                dims: Optional[Tuple[float, ...]] = None) -> Tuple[object, List[str]]:
    """Centred mesh for a shape (metres). Returns (Mesh, notes)."""
    notes: List[str] = []
    seg = segments
    if shape in ROUND:
        want = seg if seg is not None else SEG_DEFAULT.get(shape, 32)
        seg = int(min(max(want, 3), 256))
        if seg != want and shape != "ico":
            notes.append(f"segments clamped to {seg}")
    if shape == "cube":
        w = 2.0 * radius if radius else s
        m = geom.box(w, w, height or w)
    elif shape == "sphere":
        R = radius or s / 2.0
        m = geom.uv_sphere(R, seg, max(2, seg // 2))
    elif shape == "ico":
        lv = _ico_level(segments)
        if segments is not None and not 0 <= segments <= 6:      # 0-6 is the level; more is segments around
            notes.append(f"read --segments {segments} as ico detail {lv} of 0-6")
        m = geom.icosphere(radius or s / 2.0, lv)
    elif shape == "cylinder":
        m = geom.cylinder(radius or s / 2.0, height or s, seg)
    elif shape == "cone":
        m = geom.cone(radius or s / 2.0, height or s, seg)
    elif shape == "torus":
        if radius:
            major = radius
            minor = thickness / 2.0 if thickness else 0.25 * radius
            top = 0.98 * major
        else:                               # the ring keeps the asked outer size s
            minor = thickness / 2.0 if thickness else 0.1 * s
            top = (s / 2.0) * 0.98 / 1.98   # largest tube with minor <= 0.98 * major, major + minor = s/2
        if minor > top:
            notes.append(f"ring thicker than its hole, thickness reduced to {_dim(2.0 * top)}m")
            minor = top
        if not radius:
            major = s / 2.0 - minor
        m = geom.torus(major, minor, seg, max(3, seg // 3))
    elif shape == "plane":
        w = 2.0 * radius if radius else s
        m = geom.plane(w, w)
    elif shape == "grid":
        w = 2.0 * radius if radius else s
        cuts = int(min(max(segments if segments is not None else 10, 1), 512))
        if segments is not None and cuts != segments:
            notes.append(f"cuts clamped to {cuts}")
        m = geom.grid(w, w, cuts, cuts)
    elif shape == "capsule":
        R = radius or s / 4.0
        H = height or s
        if H < 2 * R:
            notes.append("height below 2x radius, made a sphere")
        m = geom.capsule(R, H, seg, max(2, seg // 4))
    elif shape == "pyramid":
        sides = int(min(max(segments if segments is not None else 4, 3), 64))
        if segments is not None and sides != segments:
            notes.append(f"sides clamped to {sides}")
        base = 2.0 * radius if radius else s
        m = geom.pyramid(base, height or s, sides)
    elif shape == "tube":
        Ro = radius or s / 2.0
        wall = thickness if thickness else 0.2 * Ro
        if wall >= Ro:
            notes.append("wall thicker than the radius, made it solid")
        elif wall < 0.02 * Ro:
            notes.append(f"wall raised to {_dim(0.02 * Ro)}m, 2% of the radius")
        m = geom.tube(Ro, max(Ro - wall, 0.0), height or s, seg)
    elif shape == "disc":
        m = geom.disc(radius or s / 2.0, seg)
    else:  # pragma: no cover - guarded by _resolve_shape
        raise C3DError(f"unknown shape '{shape}'")
    if height and shape in FLAT:
        notes.append(f"{shape} is flat, --height ignored")
    if height and shape in ("sphere", "ico"):
        b = geom.mesh_bounds(m)
        geom.scale_mesh(m, (1.0, 1.0, height / max(b[1][2] - b[0][2], 1e-12)))
    if dims is not None:
        b = geom.mesh_bounds(m)
        ext = b[1] - b[0]
        want = list(dims)
        if len(want) == 2:
            want = [want[0], want[0], want[1]] if shape not in FLAT else [want[0], want[1], 0.0]
        f = [want[i] / ext[i] if ext[i] > 1e-12 else 1.0 for i in range(3)]
        geom.scale_mesh(m, f)
    return geom.center_bbox(m), notes


class _DefSize(float):
    """The size default (1 m); a distinct type so a typed size is told apart from it."""

    def __str__(self):
        return fmt_num(self, 3)


SIZE = _DefSize(1.0)
AUTO_WORDS = ("auto", "default", "none", "")


def _is_size(tok) -> bool:
    """A size like 2, 0.5m, 50% or 2x1x0.5 (starts like a number; names such as x1 are not sizes)."""
    t = str(tok or "").strip()
    if tok is None or isinstance(tok, _DefSize) or not t or t[0] not in "0123456789.-+" or \
            not any(ch.isdigit() for ch in t):
        return False
    try:
        _parse_size(tok)
        return True
    except C3DError:
        return False


def _is_color_word(tok) -> bool:
    """A colour name (red, gold...), #hex, or bare hex with a digit and a letter (ff0044, which a shell
    leaves alone); a word like 'bed' and a number like 123 do not count here."""
    return color_word(tok)


def _opt_num(v, what: str, notes: List[str]) -> Optional[float]:
    """Optional number option: 'auto' (or left out) -> None; 0.5, 50%, 2m, 25cm, 5mm -> float (metres)."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        f = float(v)
    else:
        s = str(v).strip().lower()
        if s in AUTO_WORDS:
            return None
        try:
            f = _length(s)
        except (ValueError, OverflowError):
            try:
                f = float(s)                        # nan / inf: said in a note, then auto
            except ValueError:
                f = 0.0
            if math.isfinite(f):
                raise C3DError(f"--{what}: '{v}' is not a number. Use a number like 0.5 or 25cm, or auto")
    if not math.isfinite(f):
        notes.append(f"--{what} was not a number, used auto")
        return None
    return f


RADIUS_SHAPES = ("sphere", "ico", "cylinder", "cone", "capsule", "disc")


@command("add", group="shape", summary="add a shape standing on the floor: add cube box",
         args=[Arg("shape", "str", "cube sphere ico cylinder cone torus plane grid capsule pyramid tube disc"),
               Arg("name", "str", "object name; the shape's name if left out", default=None),
               Arg("size", "str", "size in m (width / diameter) like 2 or 25cm, or x,y,z like 2,1,0.5",
                   default=SIZE),
               Arg("radius", "str", "radius in m (round shapes; torus: ring radius)", default="auto", flag=True),
               Arg("height", "str", "height in m", default="auto", flag=True),
               Arg("segments", "str", "roundness: segments around (32). pyramid: sides, grid: cuts, ico: 1-6",
                   default="auto", flag=True),
               Arg("thickness", "str", "tube wall / torus tube thickness in m", default="auto", flag=True),
               Arg("at", "vec3", "where the bottom centre goes", default=(0.0, 0.0, 0.0), flag=True),
               Arg("color", "color", "colour like red or ff0044 (hex)", default=None, flag=True),
               Arg("onto", "str", "stand it on top of this object, centred on it", default=None, flag=True,
                   show="[--onto obj]")],
         example="add sphere ball 0.5 --at 1,0,0 --color red", aliases=["create", "spawn", "primitive"])
def add_cmd(scene: Scene, shape, name=None, size=SIZE, radius="auto", height="auto", segments="auto",
            thickness="auto", at=(0.0, 0.0, 0.0), color=None, onto=None):
    notes: List[str] = []
    base_obj = None
    if onto is not None:
        base_obj = scene.get(str(onto), ("mesh", "points", "splats"))
        bb = scene.bounds(base_obj)
        if bb is None:
            raise C3DError(f"add: {base_obj.name} has no geometry to stand on")
        if np.any(np.abs(np.asarray(at, dtype=np.float64)) > 1e-9):
            notes.append("--onto places it, so --at was left out")
        at = ((bb[0][0] + bb[1][0]) / 2, (bb[0][1] + bb[1][1]) / 2, bb[1][2])
    size_typed = not isinstance(size, _DefSize)
    try:
        shp, note = _resolve_shape(shape)
    except C3DError:
        # 'add red cube [name]': a colour where the shape goes
        if not (name is not None and _is_color_word(shape)):
            raise
        try:
            shp, note = _resolve_shape(name)
        except C3DError:
            raise C3DError(f"unknown shape '{shape}'. Shapes: {' '.join(SHAPES)}. example: add sphere ball")
        if color is None:
            color = shape
        name, size, size_typed = (size, SIZE, False) if size_typed else (None, size, False)
    if note:
        notes.append(note)
    if name is not None and size_typed and _is_unit(size) and _is_size(f"{name}{str(size).strip()}"):
        name, size = None, f"{name}{str(size).strip()}"       # 'add cube 50 cm': the number and its unit
    # after the shape: [name] [size]; near-misses such as 'add cube 2', 'add cube 2 box',
    # 'add cube box red' and 'add cube 2 3' (2 wide, 3 tall) are read too
    if name is not None and _is_size(name):
        if not size_typed:
            name, size = None, name
        elif _is_size(size):
            name, size = None, f"{name},{size}"
        elif _is_color_word(size) and color is None:
            name, size, color = None, name, size
        else:
            name, size = str(size), name
    elif name is not None and size_typed and not _is_size(size):
        if _is_color_word(size) and color is None:
            size, color = SIZE, size
        elif _is_color_word(name) and color is None:
            name, size, color = str(size), SIZE, name
        else:
            raise C3DError(f"size: '{size}' is not a number or a colour. example: add {shp} ball 2 --color red")
    s, dims = _parse_size(size)
    s_in = abs(s) if math.isfinite(s) else 1.0
    s = _clamp(s_in, 0.001, 10000.0)
    if dims is not None:
        dims = tuple(_clamp(d, 0.001, 10000.0) for d in dims)
    if s_in < 0.001 or (dims is not None and min(abs(float(d)) for d in _parse_size(size)[1]) < 0.001):
        notes.append("size raised to the 0.001m minimum")
    elif s_in > 10000.0:
        notes.append("size cut to the 10000m maximum")

    def opt(v, what, lo=1e-4, hi=10000.0):
        f = _opt_num(v, what, notes)
        if f is None:
            return None
        if f == 0:
            notes.append(f"--{what} 0 is not a size, used auto")
            return None
        return _clamp(f, lo, hi)
    R, H, T = opt(radius, "radius"), opt(height, "height"), opt(thickness, "thickness")
    sg = _opt_num(segments, "segments", notes)
    seg = None if sg is None else int(round(max(-1e6, min(sg, 1e6))))
    mesh, n2 = build_shape(shp, s, R, H, seg, T, dims)
    notes += n2
    b = geom.mesh_bounds(mesh)
    ext = b[1] - b[0]
    at = np.asarray(at, dtype=np.float64)
    if not np.all(np.isfinite(at)):
        raise C3DError("--at needs 3 numbers like 1,0,0")
    loc = at + np.array([0.0, 0.0, -b[0][2]])
    base, name_note = object_name(name, shp)
    if name_note:
        notes.append(name_note)
    o = scene.add(Obj(name=base, kind="mesh", data=mesh, location=tuple(float(x) for x in loc)))
    if color is not None:
        apply_color(scene, o, color)
    dims_txt = "x".join(_dim(e) for e in ext)
    parts = [f"added {shp} '{o.name}' {dims_txt}m"]
    if shp in RADIUS_SHAPES:
        # size is a width: a radius said in the request shows up here as half of it
        parts[0] += f" (radius {_dim(ext[0] / 2)})"
    if seg is not None or shp in ROUND or shp == "grid":
        parts.append(f"{mesh.n_faces:,} tris")
    where = f"bottom at z={fmt_num(at[2], 2)}"
    if base_obj is not None:
        where += f" (on top of {base_obj.name}, centred)"
    elif abs(at[0]) > 1e-9 or abs(at[1]) > 1e-9:
        where += f" (x={fmt_num(at[0], 2)} y={fmt_num(at[1], 2)})"
    parts.append(where)
    if color is not None:
        parts.append(color_to_hex(parse_color(color)))
    msg = ", ".join(parts)
    if notes:
        msg += f" ({'; '.join(notes)})"
    return Result(msg, data={"name": o.name, "shape": shp, "size": [float(e) for e in ext],
                             "tris": mesh.n_faces, "location": [float(x) for x in loc]})

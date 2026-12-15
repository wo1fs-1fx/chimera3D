"""add <shape>: primitives that stand on the floor.

Geometry comes from chimera3d/geom.py (centred meshes with normals and uvs). The object
origin is the shape's centre (like Blender), and the object is placed so its bottom sits
at --at (default: on the floor at the origin), or on top of --onto <obj> (onto_base: also
'all' for on top of everything, on the tallest thing; 'floor' for the floor; a list, range or
wildcard, 'post..post_6' or 'leg*', for on top of all of them together, centred over them).
--side front (back, left, right, bottom) puts it on that face of the --onto object instead,
turned so its tip, hole or face points out (transform.stand_on, as move --onto --side): a
snowman's nose; a face word typed after --onto's object is --side ('--onto head front', 'the
front', 'front side': the registry hands it to --side's accepts), one typed before --onto is a
name (with a size) or a question. Object names typed after it without commas get the list line.
An error's line to type keeps what else was typed (_typed_options: --radius, --upright, x= ...),
and its --onto only when that reads (onto_shown: a typo gives the name nearest it).

Sizes: one number (2), two (width and height: 'add cube post 0.1 1'; a torus: across and its
tube; a plane: width and depth) or three x,y,z ('1.2,0.8,0.05', '1.2 0.8 0.05', '--size 4 4 0.1');
a length unit typed once after the last number counts for each ('120 80 5cm', '120x80x5cm': cm
each, said in a note, as size reads them).
The hidden flags models carry over from Blender read too: two or more of x= y= z= with no size
are its size, a lone one (or any with a size) is where its bottom goes, always said in a note;
width, depth and length set those sides, each said (a cylinder's, cone's, capsule's or tube's depth
and length are its height, as Blender's depth, and so they are next to a --radius; a side --radius or
--height sets keeps that). --upright stands a torus, disc or plane up, facing the front (-y), baked
into the mesh; sizes typed for it are as it stands (--height, z or a third number is how tall, y its
thickness). o.meta['shape'] = {'kind': shape, 'axis': [x, y, z], 'at': [x, y, z]} keeps the local direction its
hole, face or tip points (+z, or -y when stood up) and where add put it (apply has nothing to bake there).
"""
from __future__ import annotations

import difflib
import math
import re
import shlex
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import geom
from ..registry import UNIT_WORDS, Arg, C3DError, Result, command, number
from ..scene import GEOMETRY_KINDS, Obj, Scene, color_to_hex, fmt_num, parse_color, range_note
from . import transform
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


def _size_text(v) -> Tuple[str, str]:
    """A size as typed -> (its numbers joined by commas, the length unit typed once after the last number that was
    put on each bare one, or ''): '2x1x0.5', '2 1 0.5' -> ('2,1,0.5', ''); '120 80 5cm', '120x80x5cm' ->
    ('120cm,80cm,5cm', 'cm'), as size reads them (transform._unit_once). A decimal comma ('0,5m') stays."""
    s = str(v).strip().lower().strip("()[]{}").strip()
    for ch in "x*;/ ":
        s = s.replace(ch, ",")
    s = ",".join(p for p in s.split(",") if p)
    spread = transform._unit_once(s)
    if spread == s:
        return s, ""
    return spread, _NUM_HEAD.sub("", s.rsplit(",", 1)[-1], count=1).strip()


def _parse_size(v) -> Tuple[float, Optional[Tuple[float, ...]]]:
    """'2' -> (2, None); '2,1,0.5', '2x1x0.5', '2 1 0.5' or '[2,1,0.5]' -> (max, (2, 1, 0.5)); '2,1' -> (2, (2, 1));
    a length unit typed once after the last number counts for each ('120 80 5cm' -> 1.2, 0.8, 0.05: _size_text)."""
    if isinstance(v, (int, float)):
        return float(v), None
    s = str(v).strip().lower().strip("()[]{}").strip()
    m = re.fullmatch(r"([-+]?\d+),(\d+)\s*([a-z%]*)", s)
    if m and (int(m.group(1)) == 0 or int(m.group(2)) == 0):    # '0,5': a decimal comma (no size is 0 wide)
        return _num(f"{m.group(1)}.{m.group(2)}{m.group(3)}", "size"), None
    parts = [p for p in _size_text(s)[0].split(",") if p]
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
    """A size like 2, 0.5m, 50%, 2x1x0.5 or [2,1,0.5] (starts like a number; names such as x1 are not sizes)."""
    t = str(tok or "").strip().strip("()[]{}")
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
STAND_UP = ("torus", "disc", "plane", "grid")        # lie flat; --upright stands them up facing the front
AXIAL = ("cylinder", "cone", "capsule", "tube")      # round, standing on their axis: Blender's depth is the height
AXES = ("x", "y", "z")
ONTO_ALL = ("all", "*", "everything", "scene")       # --onto all: on top of everything there is
ONTO_FLOOR = ("floor", "ground")                     # --onto floor, when no object has that name: the floor
# Two sizes: what each number is, said when they differ (a plane, grid or disc takes width and depth, no note).
TWO_SIZES = {"cube": "{a} wide and deep, {b} tall", "pyramid": "{a} wide and deep, {b} tall",
             "cylinder": "{a} across, {b} tall", "cone": "{a} across, {b} tall", "capsule": "{a} across, {b} tall",
             "tube": "{a} across, {b} tall", "sphere": "{a} across, {b} tall: stretched; one size keeps it round",
             "ico": "{a} across, {b} tall: stretched; one size keeps it round",
             "torus": "{a} across, a tube {b} thick"}
_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])   # +90 about x: up (+z) turns to the front


@dataclass
class Onto:
    """What '--onto <word>' stands a part on (onto_base)."""
    obj: Optional[Obj]                                  # the object (for all: the tallest), or None (floor, a group)
    bounds: Optional[Tuple[np.ndarray, np.ndarray]]     # its world box (lo, hi); None for the floor
    label: str                                          # 'box', 'the floor', 'post..post_6 (6 objects, x 0..2.5)'
    note: str = ""                                      # for the answer ('box is the tallest', 'nothing to ...')
    objs: Tuple[Obj, ...] = ()                          # a group (a list, range or wildcard): its objects
    word: str = ""                                      # a group: the word that named it ('post..post_6')

    def top(self, at=(0.0, 0.0, 0.0)) -> Tuple[float, float, float]:
        """Where a part's bottom centre goes: the middle of the base's top, or the floor under at's x,y."""
        if self.bounds is None:
            return float(at[0]), float(at[1]), 0.0
        lo, hi = self.bounds
        return float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), float(hi[2])

    @property
    def name(self) -> str:
        """The base in a word: 'box', 'the floor', 'post..post_6'."""
        return self.word or self.label


def onto_word(scene: Scene, word) -> str:
    """--onto as typed, without an article before the object ('the floor', 'the table': floor, table), unless an
    object has the whole name."""
    w = str(word or "").strip()
    if w.lower() in {k.lower() for k in scene.objects}:
        return w
    bare = re.sub(r"^(?:the|a|an|my)\s+", "", w, flags=re.I).strip()
    return bare or w


def several(word) -> bool:
    """A word that names several objects the way Scene.pick reads them: a list (a,b; a and b), a range (a..c) or a
    wildcard (a*, a?); never a point (1,2,0)."""
    w = str(word or "").strip()
    return bool(re.search(r"[,*?+&;\s]|\.\.", w)) and any(ch.isalpha() or ch in "*?" for ch in w)


def names_objects(scene: Scene, word) -> bool:
    """word is nothing but objects: each of its words an object's name ('post_6', 'post_5 post_6'), or a list, range
    or wildcard Scene.pick reads whole ('post_2..post_6'): what was typed after --onto's object as a list without
    commas ('--onto post post_6')."""
    w = str(word or "").strip()
    low = {k.lower() for k in scene.objects}
    if not w or all(p.lower() in low for p in w.replace(",", " ").split()):
        return bool(w)
    if not several(w):
        return False
    try:
        return bool(scene.pick(w, GEOMETRY_KINDS))
    except C3DError:
        return False


def onto_shown(scene: Scene, word, skip: Sequence[Obj] = ()) -> Optional[str]:
    """The --onto typed, for a line an error gives, when it reads: an object's name, a list, range or wildcard
    Scene.pick reads whole, floor or all (without 'the'); else the object whose name is nearest it, as scene.get
    would suggest ('tabel' -> table). Never one of skip (what moves, which can not stand on itself); None when
    nothing fits."""
    w = onto_word(scene, word)
    low = w.lower()
    away = {o.name for o in skip}
    names = {k.lower(): k for k in scene.objects if k not in away}
    hit = scene.by_file_name(w) if low not in names else None      # (a name from its file: 'asset')
    if low in names or (hit is not None and hit.name not in away):
        return names.get(low) or hit.name
    if low in ONTO_FLOOR + ONTO_ALL and low not in {k.lower() for k in scene.objects}:
        return w
    if several(w):
        try:
            if any(o.name not in away for o in scene.pick(w, GEOMETRY_KINDS)):
                return w
        except C3DError:
            pass
    near = difflib.get_close_matches(low, list(names), n=1, cutoff=0.5)
    return names[near[0]] if near else None


def onto_base(scene: Scene, word, exclude: Sequence[Obj] = (), verb: str = "add") -> Onto:
    """The base '--onto <word>' names (add --onto; move --onto can share it). An object with that name always
    wins (else scene.get's error); an article before it is no part of it ('the table'). 'all', '*', 'everything'
    or 'scene': on top of everything, so on the tallest visible thing (exclude: what is being placed; of equal ones
    the nearest the middle of everything), never in the air over a gap between things; the floor when there is
    nothing to stand on yet. 'floor' or 'ground' (or 'the floor'): the floor, z=0. A list, range or wildcard
    (Scene.pick: 'a,b', 'post..post_6', 'leg*'): on top of all of them together (_group)."""
    w = onto_word(scene, word)
    low = w.lower()
    named = {k.lower() for k in scene.objects}
    if low not in named and several(w) and not (low in ONTO_ALL or low in ONTO_FLOOR):
        return _group(scene, w, exclude, verb)
    if low in ONTO_ALL and low not in named:
        skip = {id(o) for o in exclude}
        boxes = []
        for o in scene.objects.values():
            if not o.visible or o.kind not in GEOMETRY_KINDS or id(o) in skip:
                continue
            b = scene.bounds(o)
            if b is not None:
                boxes.append((o, b))
        if not boxes:
            return Onto(None, None, "the floor", "nothing to stand on yet: it stands on the floor")
        return _tallest(boxes)
    if low in ONTO_FLOOR and low not in named:
        return Onto(None, None, "the floor", f"no object named {w}: it stands on the floor, z=0")
    o = scene.get(w, GEOMETRY_KINDS)
    b = scene.bounds(o)
    if b is None:
        raise C3DError(f"{verb}: {o.name} has no geometry to stand on")
    return Onto(o, b, o.name)


def _tallest(boxes) -> Onto:
    """--onto all: the tallest of [(obj, (lo, hi))]; of equal ones, the one nearest the middle of them all (on
    top of everything, and never over the gap between two things)."""
    lo = np.min([b[0] for _o, b in boxes], axis=0)
    hi = np.max([b[1] for _o, b in boxes], axis=0)
    mid = (lo[:2] + hi[:2]) / 2
    top = [(o, b) for o, b in boxes if b[1][2] >= hi[2] - 1e-6]
    o, b = min(top, key=lambda ob: float(np.linalg.norm((ob[1][0][:2] + ob[1][1][:2]) / 2 - mid)))
    note = "" if len(boxes) == 1 else f"{o.name} is {'the' if len(top) == 1 else 'one of the'} tallest"
    return Onto(o, b, o.name, note)


def _group(scene: Scene, w: str, exclude: Sequence[Obj], verb: str) -> Onto:
    """--onto a list, range or wildcard (Scene.pick: its errors say a name that is none): one base, their boxes
    together, so a part stands on top of all of them, centred over them (a rail on a row of posts, a table top on
    its legs). What moves (exclude) is never part of it; one object left is that object."""
    passed: List[Tuple[str, str]] = []
    picked = scene.pick(w, GEOMETRY_KINDS, skipped=passed)
    skip = {id(o) for o in exclude}
    boxes = [(o, b) for o in picked if id(o) not in skip for b in [scene.bounds(o)] if b is not None]
    note = range_note(passed)
    if not boxes:
        if picked and all(id(o) in skip for o in picked):
            raise C3DError(f"{verb}: {w} names only what it moves, which can not stand on itself. name other "
                           f"objects to stand it on")
        raise C3DError(f"{verb}: {w} has no geometry to stand on")
    if len(boxes) == 1:
        return Onto(boxes[0][0], boxes[0][1], boxes[0][0].name, note)
    lo = np.min([b[0] for _o, b in boxes], axis=0)
    hi = np.max([b[1] for _o, b in boxes], axis=0)
    spread = [k for k in (0, 1) if float(hi[k] - lo[k]) > max(float(b[1][k] - b[0][k]) for _o, b in boxes) + 1e-6]
    if not spread:                                      # (all in one place: the longer level side)
        spread = [0 if float(hi[0] - lo[0]) >= float(hi[1] - lo[1]) else 1]
    where = ", ".join(f"{'xy'[k]} {transform.num(lo[k])}..{transform.num(hi[k])}" for k in spread)
    return Onto(None, (lo, hi), f"{w} ({len(boxes)} objects, {where})", note,
                objs=tuple(o for o, _b in boxes), word=w)


def on_group(scene: Scene, objs: Sequence[Obj], under: Onto) -> Dict[str, object]:
    """move --onto a group (_group): objs (and their children, transform.transform_objects) moved so their bottom
    centre sits on the middle of the group's top -> {'delta': [x, y, z], 'bounds': (lo, hi) after}."""
    b = transform.world_bounds(scene, objs)
    if b is None:
        raise C3DError(f"move: {objs[0].name} has no geometry to stand on {under.name}")
    lo, hi = under.bounds
    delta = np.array([(lo[0] + hi[0]) / 2 - (b[0][0] + b[1][0]) / 2, (lo[1] + hi[1]) / 2 - (b[0][1] + b[1][1]) / 2,
                      hi[2] - b[0][2]], dtype=np.float64)
    transform.transform_objects(scene, objs, transform.mat_t(delta))
    return {"delta": [float(x) for x in delta], "bounds": transform.world_bounds(scene, objs)}


def one_of(under: Onto, verb: str, face: str, line: str) -> C3DError:
    """--side (not top) with a group: a face is one object's, so the error gives the line with one of them."""
    return C3DError(f"{verb}: --side {face} needs one object to go on, and {under.name} is {len(under.objs)}. on "
                    f"{under.objs[0].name}'s {face}: {line}")


def _typed_lengths(shp: str, name, **typed) -> Dict[str, Tuple[str, float]]:
    """The hidden size words typed (x=1.2, --width 0.8): {name: (as typed, metres)}; each takes one number."""
    out: Dict[str, Tuple[str, float]] = {}
    for k, v in typed.items():
        if v is None:
            continue
        try:
            out[k] = (str(v).strip(), _length(v))
        except (ValueError, OverflowError):
            raise C3DError(f"--{k} takes one number in metres, like --{k} 1.2, not '{str(v).strip()}'. all three "
                           f"sides at once: add {shp} {name or 'top'} 1.2,0.8,0.05") from None
    return out


def _xyz_size(shp: str, xyz: Dict[str, Tuple[str, float]], H: Optional[float],
              notes: List[str], up: bool = False) -> Tuple[float, float, Optional[float]]:
    """Two or three of x, y, z typed with no size: its size along those axes (--height is z when z is not
    typed). A missing side is like its thinner side; a round shape's x or y is like the other one, a flat
    shape's z is 0, a torus given no z keeps its usual tube. Stood up (up) with z typed, z is the side it
    stands on and y its thickness. -> (x, y, z) in metres of the shape as built, lying (z None: the usual tube)."""
    v = {k: xyz[k][1] for k in AXES if k in xyz}
    if "z" not in v and H is not None:
        v["z"] = H
    elif H is not None:
        notes.append(f"--height {_dim(H)} left out: z={xyz['z'][0]} is its height")
    lab = {k: k for k in AXES}                        # (each side as built -> as typed)
    if up and "z" in v:
        v = {{"y": "z", "z": "y"}.get(k, k): w for k, w in v.items()}
        lab = {"x": "x", "y": "z", "z": "y"}
    if shp in FLAT:
        v.setdefault("x", v.get("y"))
        v.setdefault("y", v.get("x"))
        v.setdefault("z", 0.0)
    for k in AXES:
        if v.get(k) is not None or (k == "z" and shp == "torus"):
            continue
        other = "y" if k == "x" else "x"
        if k != "z" and shp in ROUND and v.get(other) is not None:
            v[k] = v[other]
            notes.append(f"{lab[k]} not given: {_dim(v[k])}, like {lab[other]} (round)")
        else:
            v[k] = min(x for x in v.values() if x is not None)
            notes.append(f"{lab[k]} not given: {_dim(v[k])}, like its thinner side")
    return v["x"], v["y"], v.get("z")


def _flat_slot(up: bool) -> int:
    """Which of three sizes typed for a flat shape is its flat side: z lying, y stood up (typed as it stands)."""
    return 1 if up else 2


ZERO_HOW = {"other": "{}'s 0 side is taken as the other", "sides": "{}'s sides are the numbers above 0"}


def zero_sides(face: Sequence[Optional[float]], t: Optional[float], keep: bool):
    """add's and size's one reading of a flat shape's sides with a 0 where a side goes (a line, never wanted): face, its
    two sides as typed (None: kept, '-'), and t, the number typed for its flat side (None: none). One 0 side: a t at
    least a quarter of the other side is that side ('3,0,2' lying: 3x2; '4,4,0 --upright': 4 wide, 4 tall), else the 0
    side is the other one and t stays a thickness, which add's slab note and size's slab line say ('4,0,0' and
    '4,0,0.1': 4x4). Both 0: add takes t as both ('0,0,4': 4x4); size (keep) keeps the sides it has, as '-,-,t' does
    ('size floor 0,0,0.1' on a floor plane: its 4x4, and the slab line). -> (the two sides, t, 'other' or 'sides' for
    the note: ZERO_HOW; None when both are kept), or None when no side is 0 or nothing says what it is."""
    zero = [i for i in (0, 1) if face[i] is not None and abs(float(face[i])) <= 1e-9]
    if not zero:
        return None
    if len(zero) == 1:
        o = face[1 - zero[0]]
        if o is None or float(o) <= 0:
            return None                                 # ('-,0': size's own error says what to type)
        out = list(face)
        if t is not None and float(t) > 1e-9 and float(t) >= float(o) / 4.0:
            out[zero[0]] = float(t)                     # (a side typed in the flat side's place)
            return out, 0.0, "sides"
        out[zero[0]] = float(o)
        return out, t, "other"
    if t is None or float(t) <= 1e-9:
        return None                                     # (all 0: as typed)
    if keep:
        return [None, None], t, None
    return [float(t), float(t)], 0.0, "sides"


def flat_sides(shp: str, dims: Sequence[float], up: bool, typed: str) -> Tuple[Tuple[float, ...], Optional[str]]:
    """A plane's, grid's or disc's sizes as typed (two, or three x,y,z: lying, z its flat side; stood up, y) with a
    0 where a side goes, read by zero_sides ('4,0,0' and '4 0' are 4x4, '3,0,2' lying 3x2, '4,0,0.1' 4x4 with the slab
    note for its 0.1, '0,0,4' 4x4). -> (the sizes, the note saying how they were read, or None when no side was 0).
    All 0: as typed (the 0.001 m minimum says so)."""
    d = [float(v) for v in dims]
    face = [0, 1] if len(d) == 2 else [0, 2 if up else 1]
    flat = None if len(d) == 2 else _flat_slot(up)
    got = zero_sides([d[face[0]], d[face[1]]], None if flat is None else d[flat], keep=False)
    if got is None:
        return tuple(d), None
    (d[face[0]], d[face[1]]), t, how = got
    if flat is not None:
        d[flat] = float(t or 0.0)
    a, b = (abs(d[i]) for i in face)
    return tuple(d), f"read '{' '.join(typed.split())}' as {_dim(a)}x{_dim(b)}: {ZERO_HOW[how].format('a ' + shp)}"


def _two_sizes(shp: str, dims: Tuple[float, ...], txt: str, T: Optional[float], notes: List[str]):
    """Two sizes typed: a torus takes across and its tube (a typed --thickness wins), a plane, grid or disc
    width and depth, the rest width and height; said in a note when they differ. -> (s, dims, T) to build."""
    a, b = float(dims[0]), float(dims[1])
    if shp == "torus":
        if T is not None:
            notes.append(f"read '{txt}' as {_dim(a)} across ({_dim(b)} left out: --thickness sets its tube)")
        else:
            notes.append(f"read '{txt}' as " + TWO_SIZES["torus"].format(a=_dim(a), b=_dim(b)))
            T = b
        return a, None, T
    if shp in TWO_SIZES and abs(a - b) > 1e-9:
        notes.append(f"read '{txt}' as " + TWO_SIZES[shp].format(a=_dim(a), b=_dim(b)))
    return max(a, b), dims, T


def _side_sizes(shp: str, sides: Dict[str, Tuple[str, float]], taken: Dict[str, str], notes: List[str],
                up: bool = False) -> Dict[str, float]:
    """--width / --depth / --length typed -> {axis: metres} of the shape as built, lying: length is x, width x
    (y next to a length), depth y; depth and length are z when x and y are set (by the others, or --radius:
    Blender's radius and depth), and on a cylinder, cone, capsule or tube they are its height, z, as in
    Blender (unless --height is typed). A side another option sets keeps it (taken: {axis: '--radius 0.05'});
    a round shape given one of x and y keeps it round. Each read is said."""
    want: Dict[str, float] = {}
    by = dict(taken)
    read: List[str] = []
    left: List[str] = []
    for k in ("length", "width", "depth"):
        if k not in sides:
            continue
        typed = f"--{k} {sides[k][0]}"
        if (shp in AXIAL and k != "width" and "z" not in taken) or (k != "width" and "x" in by and "y" in by):
            ax = "z"
        elif k == "depth":
            ax = "y"
        else:
            ax = "y" if k == "width" and "x" in by else "x"
        if ax in by:
            left.append(f"{typed} left out: {by[ax]} sets it")
        elif ax == "z" and shp in FLAT:
            left.append(f"a {shp} is flat: {typed} left out")
        else:
            want[ax], by[ax] = _clamp(sides[k][1], 0.001, 10000.0), typed
            if want[ax] != abs(sides[k][1]):
                left.append("size raised to the 0.001m minimum" if want[ax] == 0.001 else "size cut to the 10000m "
                                                                                       "maximum")
            world = {"y": "z", "z": "y"}.get(ax, ax) if up else ax
            read.append(f"{typed} as " + ("across" if shp in ROUND and ax != "z" else
                                          "its height (z)" if world == "z" else world))
    if shp in ROUND and ("x" in want) != ("y" in want):
        want["x"] = want["y"] = want.get("x", want.get("y"))
    notes += (["read " + ", ".join(read)] if read else []) + left
    return want


def _taken(shp: str, R, H, T, radius, height, thickness, up_h: bool, xyz: str) -> Dict[str, str]:
    """The sides of the shape as built that another option sets, so a --width / --depth / --length on them is
    left out: {axis: what sets it ('--radius 0.05')}. up_h: a flat shape stood up, whose --height is its y."""
    taken: Dict[str, str] = {}
    if xyz:                                          # x=, y=, z= read as its size
        return {k: xyz for k in AXES}
    if R is not None:
        taken["x"] = taken["y"] = f"--radius {str(radius).strip()}"
    if H is not None:
        taken["y" if up_h else "z"] = f"--height {str(height).strip()}"
    if T is not None and shp == "torus":
        th = str(thickness).strip()
        taken["z"] = "the size" if th.lower() in AUTO_WORDS else f"--thickness {th}"
    return taken


def _fit_sides(m, want: Dict[str, float]) -> None:
    """Scale the built mesh so the sides named in want get those sizes (the others stay)."""
    b = geom.mesh_bounds(m)
    ext = b[1] - b[0]
    f = [want[k] / ext[i] if k in want and ext[i] > 1e-12 else 1.0 for i, k in enumerate(AXES)]
    geom.center_bbox(geom.scale_mesh(m, f))


def _stand_up(m):
    """Turn a flat-lying mesh +90 degrees about x, baked into it: its face (a torus: its hole) looks at the
    front, -y, its depth becomes its height. A rotation, so the faces keep pointing out."""
    m.positions = (m.positions.astype(np.float64) @ _UP.T).astype(np.float32)
    if m.normals is not None:
        m.normals = (m.normals.astype(np.float64) @ _UP.T).astype(np.float32)
    return geom.center_bbox(m)


def _face(word) -> bool:
    """A face word (transform.side_word): --side's Arg.accepts, so a face typed after --onto's object (the registry
    offers it there first, 'the front' too) or with no slot left is --side ('add cone --onto head front', 'add cone
    nose 0.1 --onto head front', as move reads 'move nose --onto head front')."""
    return transform.side_word(word) is not None


def _typed_options(radius="auto", height="auto", segments="auto", thickness="auto", upright=False, x=None, y=None,
                   z=None, width=None, depth=None, length=None) -> List[str]:
    """add's options as typed, for a line an error offers (B2: a line that dropped --radius made a 1 m part):
    ['--radius 0.05', '--height 0.15', '--upright', 'x=0.1' ...]; nothing for one left at auto."""
    out = [f"--{k} {shlex.quote(str(v).strip())}" for k, v in (("radius", radius), ("height", height),
                                                                 ("segments", segments), ("thickness", thickness))
           if v is not None and str(v).strip().lower() not in AUTO_WORDS]
    if upright:
        out.append("--upright")
    return out + [f"{k}={shlex.quote(str(v).strip())}" for k, v in (("x", x), ("y", y), ("z", z), ("width", width),
                                                                    ("depth", depth), ("length", length))
                  if v is not None]


@command("add", group="shape", summary="add a shape on the floor: add cube top 1.2,0.8,0.05 (x,y,z)",
         args=[Arg("shape", "str", "cube sphere ico cylinder cone torus plane grid capsule pyramid tube disc"),
               Arg("name", "str", "object name; the shape's name if left out", default=None),
               Arg("size", "str", "size in m: 2 (width / diameter), two numbers = width and height (0.1 1), "
                   "or x,y,z like 1.2,0.8,0.05", default=SIZE, numbers=3),
               Arg("radius", "str", "radius in m (round shapes; torus: ring radius)", default="auto", flag=True),
               Arg("height", "str", "height in m", default="auto", flag=True),
               Arg("segments", "str", "roundness: segments around (32). pyramid: sides, grid: cuts, ico: 1-6",
                   default="auto", flag=True),
               Arg("thickness", "str", "tube wall / torus tube thickness in m", default="auto", flag=True),
               Arg("upright", "bool", "stand a torus, disc or plane up, facing the front (-y)", default=False,
                   flag=True),
               Arg("at", "vec3", "where the bottom centre goes", default=(0.0, 0.0, 0.0), flag=True),
               Arg("color", "color", "colour like red or ff0044 (hex)", default=None, flag=True, accepts=color_word),
               Arg("onto", "str", "stand it on top of this object, centred (a list a,b / a..c / a*: on them all; "
                                  "all: the tallest; floor: the floor)", default=None, flag=True, show="obj",
                   many=True),
               Arg("side", "str", "which face of --onto it goes on, pointing out of it: top, front, back, left, "
                                  "right, bottom (or -y, y, -x, x, z, -z)", default=None, flag=True,
                   show="top|front|back|left|right|bottom", accepts=_face),
               # words models bring from Blender: read, never listed (see the module docstring)
               Arg("x", "str", "size along x (two or more of x, y, z), or where its bottom goes", default=None,
                   flag=True, hidden=True),
               Arg("y", "str", "size along y (two or more of x, y, z), or where its bottom goes", default=None,
                   flag=True, hidden=True),
               Arg("z", "str", "size along z (two or more of x, y, z), or where its bottom goes", default=None,
                   flag=True, hidden=True),
               Arg("width", "str", "size along x (y next to --length)", default=None, flag=True, hidden=True),
               Arg("depth", "str", "size along y (a cylinder's, cone's, capsule's or tube's height)", default=None,
                   flag=True, hidden=True),
               Arg("length", "str", "size along x (a cylinder's, cone's, capsule's or tube's height)", default=None,
                   flag=True, hidden=True)],
         example="add sphere ball 0.5 --at 1,0,0 --color red", aliases=["create", "spawn", "primitive"])
def add_cmd(scene: Scene, shape, name=None, size=SIZE, radius="auto", height="auto", segments="auto",
            thickness="auto", upright=False, at=(0.0, 0.0, 0.0), color=None, onto=None, side=None, x=None, y=None,
            z=None, width=None, depth=None, length=None):
    notes: List[str] = []
    opts = _typed_options(radius, height, segments, thickness, upright, x, y, z, width, depth, length)  # (for lines)
    face = _add_side(scene, side, onto, shape, name, size, color, at, opts)    # (--side: checked before anything)
    under = None                                # what --onto stands it on
    if onto is not None:
        under = onto_base(scene, onto)
        if face not in (None, "top") and under.objs:                # (a list: a face is one object's)
            raise one_of(under, "add", face, _side_line(shape, name, size, color, under.objs[0].name, face, opts))
        if face not in (None, "top") and under.obj is None:         # (--onto floor, or all with nothing there)
            part, which = _onto_for_line(scene, name, at)
            if part == "<obj>" and not which:
                raise C3DError(f"add: --side {face} needs an object to go on, and the scene has none yet: add that "
                               f"first")
            raise C3DError(f"add: the floor has only a top: --side {face} needs an object to go on{which}, like: "
                           f"{_side_line(shape, name, size, color, part, face, opts)}")
        if under.bounds is not None and np.any(np.abs(np.asarray(at, dtype=np.float64)) > 1e-9):
            notes.append("--onto places it, so --at was left out")
        if under.note:
            notes.append(under.note)
        at = under.top(at)
    on_side = face not in (None, "top")          # (on a side or hung under: transform.stand_on places it)
    others = any(o.visible and o.kind in GEOMETRY_KINDS for o in scene.objects.values())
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
    if size_typed and str(size).strip().lower() == "upright":         # 'add torus ring upright': the option
        upright, size, size_typed = True, SIZE, False
    if name is not None and str(name).strip().lower() == "upright" and shp in STAND_UP:   # 'add torus upright 0.3'
        upright, name = True, None                                     # (a cube or post may be named upright)
    if name is not None and size_typed and _is_unit(size) and _is_size(f"{name}{str(size).strip()}"):
        name, size = None, f"{name}{str(size).strip()}"       # 'add cube 50 cm': the number and its unit
    # after the shape: [name] [size]; near-misses such as 'add cube 2', 'add cube 2 box',
    # 'add cube box red' and 'add cube 2 3' (2 wide, 3 tall) are read too
    if name is not None and _is_size(name):
        if not size_typed:
            name, size, size_typed = None, name, True
        elif _is_size(size):
            name, size = None, f"{name} {size}"                 # (as typed: '0 5' is two sizes, not 0,5)
        elif _is_color_word(size) and color is None:
            name, size, color = None, name, size
        else:
            name, size = str(size), name
    elif name is not None and size_typed and not _is_size(size):
        if _is_color_word(size) and color is None:          # (a colour, not a size: the size notes still come)
            size, color, size_typed = SIZE, size, False
        elif _is_color_word(name) and color is None:
            name, size, color, size_typed = str(size), SIZE, name, False
        elif face is None and under is not None and under.obj is not None and transform.side_word(size):
            # 'add cone nose front --onto head' (a face typed before --onto; after it the registry gives it to --side):
            # the line with --side, and what else was typed
            line = _side_line(shape, name, SIZE, color, under.obj.name, transform.side_word(size), opts)
            raise C3DError(f"size: '{size}' is not a number or a colour. on that face of {under.obj.name}: {line}")
        elif face is None and under is not None and under.objs and transform.side_word(size):
            f = transform.side_word(size)               # (a list: on top of them all, or a face of one of them)
            if f == "top":
                raise C3DError(f"size: '{size}' is not a number or a colour. on top of {under.name}: "
                               f"{_add_line(shape, name, SIZE, color, under.name, None, opts)}")
            raise one_of(under, "add", f, _side_line(shape, name, SIZE, color, under.objs[0].name, f, opts))
        elif under is not None and (under.obj is not None or under.objs) and names_objects(scene, size):
            # 'add cube rail --onto post post_6': a list typed apart (with commas it stands on all of them)
            both = f"{onto_word(scene, onto)},{','.join(str(size).replace(',', ' ').split())}"
            raise C3DError(f"add: a list takes commas: {_add_line(shape, name, SIZE, color, both, face, opts)}")
        else:
            raise C3DError(f"size: '{size}' is not a number or a colour. example: add {shp} ball 2 --color red")
    sized_any = size_typed or any(str(v).strip().lower() not in AUTO_WORDS for v in (radius, height, thickness)) \
        or any(v is not None for v in (x, y, z, width, depth, length))      # (a size by --radius or x= too)
    lone = transform.side_word(name) if name is not None and face is None and under is not None and \
        under.obj is not None and not sized_any else None
    if lone not in (None, "top"):               # 'add cone front --onto head' (typed before --onto): which is meant?
        raise C3DError(f"add: is '{name}' a face of {under.obj.name} or a name? on that face: "
                       f"{_side_line(shp, None, SIZE, color, under.obj.name, lone, opts)}; a part named {name}: "
                       f"{_add_line(shp, name, '1', color, under.obj.name, opts=opts)}")
    s, dims = _parse_size(size)
    unit = _size_text(size)[1] if size_typed and not isinstance(size, (int, float)) else ""
    if unit and UNIT_WORDS.get(unit.lower()) != "m":    # '120 80 5cm': cm each, as size reads it (said, as '1.2 0.8
        notes.append(f"read '{' '.join(str(size).split())}' as {unit} each")      # 5cm' is cm each too)
    sides = dims                                        # (the sides that take a size: a flat shape's flat side none)
    if dims is not None and shp in FLAT:
        dims, flat_note = flat_sides(shp, dims, bool(upright) and shp in STAND_UP, str(size).strip())
        s = max(abs(float(d)) for d in dims)
        if flat_note:
            notes.append(flat_note)
        sides = dims if len(dims) == 2 else [d for i, d in enumerate(dims) if i != _flat_slot(bool(upright))]
    s_in = abs(s) if math.isfinite(s) else 1.0
    s = _clamp(s_in, 0.001, 10000.0)
    if dims is not None:
        dims = tuple(_clamp(d, 0.001, 10000.0) for d in dims)
    if s_in < 0.001 or (sides is not None and min(abs(float(d)) for d in sides) < 0.001):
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
    stood = bool(upright) and shp in STAND_UP
    s, dims, H, T, place, flat, sized = _read_sizes(shp, s, dims, size, size_typed, R, H, T, x, y, z,
                                                    width, depth, length, notes, up=stood, name=name)
    up_h = stood and shp in FLAT and H is not None and dims is None     # a wall's --height: the side it stands on
    xyz = " ".join(f"{k}={str(v).strip()}" for k, v in (("x", x), ("y", y), ("z", z)) if v is not None)
    want = _side_sizes(shp, _typed_lengths(shp, name, width=width, depth=depth, length=length),
                       _taken(shp, R, H, T, radius, height, thickness, up_h, xyz if place is None else ""),
                       notes, up=stood)
    if up_h:
        want["y"], H = H, None
    if "z" in want and shp == "torus":
        T = want.pop("z")                                             # (its tube)
    elif "z" in want and H is None:
        H = want.pop("z")                                             # (built that tall: a capsule's ends stay round)
    if want and shp in ("sphere", "ico", "torus", "disc") and set(want) == {"x", "y"} and want["x"] == want["y"]:
        s, dims, want = _clamp(want["x"], 0.001, 10000.0), None, {}      # a ball's width is its size
    mesh, n2 = build_shape(shp, s, R, H, seg, T, dims)
    notes += n2
    if want:
        _fit_sides(mesh, want)
    if stood:
        _stand_up(mesh)
    elif upright:
        notes.append(f"a {shp} stands upright already")
    b = geom.mesh_bounds(mesh)
    ext = b[1] - b[0]
    at = np.array(at, dtype=np.float64)
    if place:                                   # a lone x=, y= or z=: where its bottom goes
        typed = " ".join(f"{k}={t}" for k, (t, _v) in place.items())
        if under is not None:
            notes.append(f"--onto places it, so {typed} was left out")
        else:
            for k, (_t, v) in place.items():
                at[AXES.index(k)] = v
            notes.append(f"read {typed} as --at {','.join(fmt_num(v, 3) for v in at)}: where its bottom goes")
    if not np.all(np.isfinite(at)):
        raise C3DError("--at needs 3 numbers like 1,0,0")
    loc = at + np.array([0.0, 0.0, -b[0][2]])
    base, name_note = object_name(name, shp)
    if name_note:
        notes.append(name_note)
    shape_meta = {"kind": shp, "axis": [0.0, -1.0, 0.0] if stood else [0.0, 0.0, 1.0]}   # its hole, face or tip
    o = scene.add(Obj(name=base, kind="mesh", data=mesh, location=tuple(float(v) for v in loc),
                      meta={"shape": shape_meta}))
    if color is not None:
        apply_color(scene, o, color)
    placed = None
    if on_side and under is not None and under.obj is not None:    # on a face of it, pointing out (or hung under)
        placed = transform.stand_on(scene, [o], under.obj, face)
    if isinstance(o.meta.get("shape"), dict):   # (where add put it: apply has nothing to bake there; kept in add's
        o.meta["shape"]["at"] = [float(v) for v in o.location]     # record, so info's meta line reads as before)
    if flat is not None:                        # (the slab line replaces it: no second floor beside it)
        fx, fy, fz, gone = flat
        notes.append(f"a {shp} is flat: its {gone} {_dim(fy if gone == 'thickness' else fz)} was left out; for a "
                     f"slab: delete {o.name}; add cube {o.name} {_dim(fx)},{_dim(fy)},{_dim(fz)}")
    if not sized:                               # (on a side: only the 1 m default; 'wider than' is about a top)
        notes += _part_size_notes(ext, None if placed is not None else under, others)
    shown = ext                                 # x by y by z as it stands: turned by --side, the turned box
    if placed is not None and placed["turned"] is not None:     # (rounded: a plane turned up is 0 thick, not 3e-17)
        shown = np.round(np.asarray(placed["bounds"][1] - placed["bounds"][0], dtype=np.float64), 9) + 0.0
    dims_txt = "x".join(_dim(e) for e in shown)
    parts = [f"added {shp} '{o.name}' {dims_txt}m"]
    if shp in RADIUS_SHAPES:
        # size is a width: a radius said in the request shows up here as half of it
        parts[0] += f" (radius {_dim(ext[0] / 2)})"
    if stood:
        parts[0] += " standing up (" + ("hole " if shp == "torus" else "") + "facing the front)"
    if seg is not None or shp in ROUND or shp == "grid":
        parts.append(f"{mesh.n_faces:,} tris")
    if placed is not None:                      # 'on the front (-y) of head, centred, turned 90 about x so ...'
        where = transform.side_text(placed, under.obj)
    else:
        where = f"bottom at z={fmt_num(at[2], 2)}"
        if under is not None and under.bounds is not None:
            where += f" (on top of {under.label}, centred)"
        elif abs(at[0]) > 1e-9 or abs(at[1]) > 1e-9:
            where += f" (x={fmt_num(at[0], 2)} y={fmt_num(at[1], 2)})"
        if abs(at[2]) > 1e-9:                   # raised (or sunk): where its top is, for the next part
            where += f", top at z={fmt_num(at[2] + ext[2], 2)}"
    parts.append(where)
    if color is not None:
        parts.append(color_to_hex(parse_color(color)))
    msg = ", ".join(parts)
    if notes:
        msg += f" ({'; '.join(notes)})"
    data = {"name": o.name, "shape": shp, "size": [float(e) for e in shown], "tris": mesh.n_faces,
            "location": [float(v) for v in o.location], "upright": stood}
    if placed is not None:
        data.update(onto=under.obj.name, side=placed["side"], turned=placed["turned"])
    return Result(msg, data=data)


def _example_base(scene: Scene, name=None, at=None) -> Tuple[Optional[str], List[str]]:
    """The object an example line puts a new part on when the line named none (--side with no --onto, or on the
    floor) -> (its name, or None when no guess is sure; the visible parts, in the order they were added). Sure: the
    only part; the part nearest --at when --at was typed; what the last part added sticks out of, hangs under or
    sits on when that part is small next to it (after a nose on a head, an eye goes on the head too). Never a part
    of the new part's own name."""
    new = str(name or "").strip().lower()
    parts = [o for o in scene.objects.values() if o.visible and o.kind in GEOMETRY_KINDS and o.name.lower() != new]
    names = [o.name for o in parts]
    if len(parts) <= 1:
        return (names[0] if names else None), names
    p = np.asarray(at if at is not None else (0.0, 0.0, 0.0), dtype=np.float64)
    if p.shape == (3,) and np.all(np.isfinite(p)) and np.any(np.abs(p) > 1e-9):     # --at typed: the part nearest it
        near = [(float(np.linalg.norm(p - np.clip(p, b[0], b[1]))), o.name) for o in parts
                for b in [scene.bounds(o)] if b is not None]
        if near:
            return min(near)[1], names
    held = transform.held_by(scene, parts[-1])
    if held is not None and held[0].name.lower() != new:
        b, hb = scene.bounds(parts[-1]), scene.bounds(held[0])
        if b is not None and hb is not None and float(np.max(b[1] - b[0])) <= 0.5 * float(np.sort(hb[1] - hb[0])[1]):
            return held[0].name, names
    return None, names


def _onto_for_line(scene: Scene, name=None, at=None) -> Tuple[str, str]:
    """What an example line puts after --onto when none was typed, and the words that say which objects there are
    when the guess is not sure: ('head', '') or ('<obj>', ' (one of body, head)'; the last 6 parts added)."""
    base, names = _example_base(scene, name, at)
    if base is not None or not names:
        return base or "<obj>", ""
    return "<obj>", f" (one of {', '.join(names[-6:])}{f' +{len(names) - 6} more' if len(names) > 6 else ''})"


def _add_line(shape, name, size, color, base: Optional[str] = None, face: Optional[str] = None,
              opts: Sequence[str] = (), at=None) -> str:
    """The add line as typed (sizes typed apart as one value: 0.05,0.05,0.15; the options typed, _typed_options),
    with --onto base and --side face when given (else --at when it was typed): what to type instead. '<obj>' stays
    as it is (a place to put a name)."""
    words = ["add", shlex.quote(str(shape))] + ([shlex.quote(str(name))] if name is not None else [])
    if not isinstance(size, _DefSize):
        words.append(shlex.quote(",".join(str(size).split())))
    words += list(opts)
    if color is not None:
        words.append(f"--color {shlex.quote(str(color))}")
    p = np.asarray(at if at is not None else (0.0, 0.0, 0.0), dtype=np.float64)
    if base is None and p.shape == (3,) and np.all(np.isfinite(p)) and np.any(np.abs(p) > 1e-9):
        words.append(f"--at {','.join(fmt_num(v, 3) for v in p)}")       # (--onto places it: no --at with it)
    if base is not None:
        words.append(f"--onto {base if base == '<obj>' else shlex.quote(str(base))}")
    if face is not None:
        words.append(f"--side {face}")
    return " ".join(words)


def _side_line(shape, name, size, color, base: str, face: str, opts: Sequence[str] = ()) -> str:
    """The add line as typed, with --onto base --side face: what to type when --side came without an object."""
    return _add_line(shape, name, size, color, base, face, opts)


def _add_side(scene: Scene, side, onto, shape, name, size, color, at=None, opts: Sequence[str] = ()) -> Optional[str]:
    """add --side as typed -> the face (transform.side_word), or None when not given. A size typed as --side ('add
    cube box --side 2'), a word that is no face, or a side with no --onto, is an error with the line to type, which
    keeps what else was typed (opts: --radius ...; nothing is added)."""
    if side is None:
        return None
    face = transform.side_word(side)
    # (the --onto typed when it reads, else the name nearest it: a line never repeats a typo, 'tabel')
    shown = onto_shown(scene, onto) if onto is not None else None
    if face is None and _is_size(side):                             # (a slip for --size)
        base = shown if shown is not None else (_onto_for_line(scene, name, at)[0] if onto is not None else None)
        line = _add_line(shape, name, str(side).strip(), color, base, None, opts, at)
        raise C3DError(f"add: --side is the face of --onto it goes on (front, back, left, right, top, bottom); a size "
                       f"goes after the name: {line}")
    have = {k.lower() for k in scene.objects}
    if shown is not None and not (shown.lower() in ONTO_FLOOR and shown.lower() not in have):
        part, which = shown, ""                                     # (never the floor, which has only a top)
        if several(shown) and shown.lower() not in have:
            try:                                                    # (a list: a face is one object's)
                part = scene.pick(shown, GEOMETRY_KINDS)[0].name
            except (C3DError, IndexError):
                pass
    else:
        part, which = _onto_for_line(scene, name, at)
    if face is None:
        raise C3DError(f"add: --side takes top, front, back, left, right or bottom (or -y, y, -x, x, z, -z), not "
                       f"'{str(side).strip()}', like: {_side_line(shape, name, size, color, part, 'front', opts)}"
                       f"{which}")
    if onto is None:
        if part == "<obj>" and not which:
            raise C3DError(f"add: --side {face} needs --onto, the object it goes on, and the scene has none yet: add "
                           f"that first")
        raise C3DError(f"add: --side needs --onto, the object it goes on{which}: "
                       f"{_side_line(shape, name, size, color, part, face, opts)}")
    return face


def _read_sizes(shp, s, dims, size, size_typed, R, H, T, x, y, z, width, depth, length, notes, up=False,
                name=None):
    """add's sizes after its own: two or three of x= y= z= with no size (and no radius, every value above 0;
    a flat shape's z=0 counts, stood up its y=0) are its size, else they are where its bottom goes; two sizes are
    read per shape (_two_sizes); a flat shape given a height says so. Stood up (up), three sizes, and x, y, z
    with z typed, are as it stands: z its height, y its thickness. -> (s, dims as built, H, T, place {axis:
    (typed, metres)}, None when x, y, z are its size, flat (x, y, z as typed, 'height' or 'thickness': the side
    left out) or None, sized: anything about its size was typed)."""
    xyz = _typed_lengths(shp, name, x=x, y=y, z=z)
    sized = size_typed or any(v is not None for v in (R, H, T, width, depth, length))
    stand = up and ("z" in xyz or H is not None)            # (z is how tall it stands)
    thin = "y" if stand else "z"                            # (a flat shape's side with no size)
    as_size = len(xyz) >= 2 and not size_typed and R is None and \
        all(v > 0 or (k == thin and v == 0 and shp in FLAT) for k, (_t, v) in xyz.items())
    flat = None
    if as_size:
        notes.append(f"read {' '.join(f'{k}={t}' for k, (t, _v) in xyz.items())} as its size")
        X, Y, Z = _xyz_size(shp, xyz, H, notes, up)
        H = None
        tube = Z                                            # (None: a torus keeps its usual tube)
        if Z is None:
            Z = T if T is not None else 0.2 * max(X, Y)
        if min([X, Y] + ([] if shp in FLAT else [Z])) < 0.001:
            notes.append("size raised to the 0.001m minimum")
        dims = tuple(_clamp(d, 0.001, 10000.0) for d in (X, Y, Z))
        s = max(dims)
        if shp in FLAT and Z > 0.001:
            flat = (dims[0], Z, dims[1], "thickness") if stand else (dims[0], dims[1], Z, "height")
        if shp == "torus" and abs(dims[0] - dims[1]) < 1e-9:          # round: across, and its tube
            s, dims, T = dims[0], None, T if T is not None or tube is None else dims[2]
        return s, dims, H, T, None, flat, True
    if dims is not None and len(dims) == 2:
        s, dims, T = _two_sizes(shp, dims, str(size).strip(), T, notes)
    elif dims is not None and len(dims) == 3:
        if up:                                              # typed as it stands: built x, z (its height), y
            dims = (dims[0], dims[2], dims[1])
        if shp in FLAT and dims[2] > 0.001:
            flat = (dims[0], dims[2], dims[1], "thickness") if up else (dims[0], dims[1], dims[2], "height")
        if shp == "torus" and abs(dims[0] - dims[1]) < 1e-9:          # round: across, and a round tube
            if T is not None:
                notes.append(f"{_dim(dims[2])} left out: --thickness sets its tube")
            s, dims, T = dims[0], None, T if T is not None else dims[2]
    return s, dims, H, T, xyz, flat, sized


def _part_size_notes(ext, under: Optional[Onto], others: bool) -> List[str]:
    """No size typed: a part wider than the top it stands on says both widths; else, next to other things, its
    1 m default is said ('add cone nose' beside a 0.5 m head)."""
    if under is not None and under.bounds is not None:
        lo, hi = under.bounds
        side = float(min(hi[0] - lo[0], hi[1] - lo[1]))
        wide = float(max(ext[0], ext[1]))
        if wide > side + 1e-6:
            return [f"wider than {under.name} under it: {_dim(wide)} m on {_dim(side)} m"]
    return ["no size given: 1 m"] if others else []

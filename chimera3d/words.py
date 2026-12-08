"""Plain words -> Chimera3D command lines, by fixed rules (no AI, same words -> same lines).

    from chimera3d import words
    req = words.parse("half the triangles, 2 m tall, red, export for mixxer", objects=[("rock", "mesh", False)])
    view = words.View(objects=[("rock", "mesh", False)])
    for it in req.intents:
        print([ln.text for ln in words.lines_for(it, view)])
    # decimate rock 0.5 / fit rock 2 height / color rock red / export rock mixxer

The `ask` command (chimera3d/ops/ask.py) runs this: `c3d ask "half the triangles, 2 m tall, red"`.
The Chimera Heads (heads/) call `ask` too, so the rules live here, in one place, with tests
(tests/test_words.py).

How it reads a request:
  1. Quoted words and words after "says"/"text" are kept exactly (3D text). File names (rock.glb,
     cat.jpg) are kept whole.
  2. The rest is cut into clauses at commas, "and", "then", ";" and full stops.
  3. Each clause goes through a fixed list of rules (photo, camera keys, export, file sizes, text, shapes,
     light rigs, single lights, camera moves, colours, looks, decimate, move, mesh and point edits, repairs,
     which way it faces, turns, sizes, centre/floor, render, views, info). A rule takes the words it used,
     so two rules never read the same word. A clause that names nothing ('2 m tall', 'make them smaller')
     is about the object the clause before it named.
  4. The result is a list of Intents in run order: inputs (photo, open) first, then edits in the
     order they were asked (lights and camera moves after the other edits), then exports and renders.
     A size in KB/MB ('under 8 MB') is the shrink recipe instead of the exports; words about the file's
     size never scale the model.
  `lines_for(intent, view)` turns one Intent into canonical command lines for the scene as it is at
  that moment (object names, what "it" means, the export folder).

Canonical lines use the plain documented syntax (`decimate rock 0.5`, `fit rock 2 height`,
`rotate rock z 90`, `export rock mixxer`), whatever shortcuts the command parser also accepts.
Fixed readings of ambiguous words: 'twice as wide' scales the width only ('twice as big' all three; 'keep
the proportions' makes it even); 'upside down' turns 180 about the axis the model faces along, and 'the
right way up' then faces it to the camera; 'face the camera' is the face command (the core reads which way
its own front points now). Standard library + chimera3d.scene (the camera move names and the face
command's reading of a front are read from chimera3d when they are there).
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .scene import NAMED_COLORS, fmt_num

GEOMETRY = ("mesh", "points", "splats")
RESERVED = ("MX_", "MX ", "L_", "CAM_", "FX_", "AUDIO_CTRL")
SHAPES = ("cube", "sphere", "ico", "cylinder", "cone", "torus", "plane", "grid", "capsule", "pyramid", "tube", "disc")
FORMATS = ("glb", "gltf", "obj", "ply", "stl", "spz", "splat")
TARGETS = ("blender", "mixxer", "web")
PHOTO_KINDS = ("mesh", "points", "splats")
LIGHT_RIGS = ("studio", "soft", "rim", "club", "neon", "sunset", "dark")
MATERIAL_PRESETS = ("matte", "glossy", "plastic", "metal", "chrome", "gold", "glass", "emissive", "neon", "toon",
                    "unlit")

# ----------------------------------------------------------------------------------------------
# word tables
# ----------------------------------------------------------------------------------------------

# colour words: every name the core's parse_color knows (scene.NAMED_COLORS: Chimera3D's own shades, all CSS
# names and a few more), found in the words written with or without spaces and hyphens ('light sea green',
# 'hot-pink', 'Dark Slate Gray'); the colour argument gets the joined name ('lightseagreen'), as typed in a command
COLOR_WORDS: Dict[str, str] = {k: k for k in NAMED_COLORS}
# words that ask for a material look -> material preset
MATERIAL_WORDS = {
    "matte": "matte", "matt": "matte", "glossy": "glossy", "shiny": "glossy", "gloss": "glossy",
    "polished": "glossy", "plastic": "plastic", "metal": "metal", "metallic": "metal", "steel": "metal",
    "chrome": "chrome", "chromed": "chrome", "mirror finish": "chrome", "mirror-like": "chrome",
    "golden": "gold", "glass": "glass", "transparent": "glass", "see-through": "glass", "emissive": "emissive",
    "glowing": "emissive", "glow": "emissive", "neon": "neon", "toon": "toon", "cartoon": "toon",
    "cel-shaded": "toon", "unlit": "unlit", "shadeless": "unlit",
}
SHAPE_WORDS = {
    "cube": "cube", "box": "cube", "block": "cube", "sphere": "sphere", "ball": "sphere", "globe": "sphere",
    "icosphere": "ico", "ico sphere": "ico", "cylinder": "cylinder", "column": "cylinder", "cone": "cone",
    "torus": "torus", "donut": "torus", "doughnut": "torus", "ring": "torus", "plane": "plane", "floor": "plane",
    "grid": "grid", "capsule": "capsule", "pill": "capsule", "pyramid": "pyramid", "tube": "tube", "pipe": "tube",
    "disc": "disc", "disk": "disc",
}
UNITS = {"m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0, "cm": 0.01, "centimeter": 0.01,
         "centimeters": 0.01, "centimetre": 0.01, "centimetres": 0.01, "mm": 0.001, "millimeter": 0.001,
         "millimeters": 0.001, "millimetre": 0.001, "millimetres": 0.001, "km": 1000.0, "ft": 0.3048,
         "foot": 0.3048, "feet": 0.3048, "inch": 0.0254, "inches": 0.0254, '"': 0.0254}
WORD_NUMBERS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
                "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
FRACTIONS = {"half": 0.5, "a half": 0.5, "one half": 0.5, "a third": 1 / 3, "one third": 1 / 3, "third": 1 / 3,
             "a quarter": 0.25, "one quarter": 0.25, "quarter": 0.25, "a fifth": 0.2, "a tenth": 0.1,
             "one tenth": 0.1, "two thirds": 2 / 3, "three quarters": 0.75}
DIRECTIONS = {"up": (0, 0, 1), "upward": (0, 0, 1), "upwards": (0, 0, 1), "down": (0, 0, -1),
              "downward": (0, 0, -1), "downwards": (0, 0, -1), "left": (-1, 0, 0), "right": (1, 0, 0),
              "forward": (0, -1, 0), "forwards": (0, -1, 0), "back": (0, 1, 0), "backward": (0, 1, 0),
              "backwards": (0, 1, 0), "away": (0, 1, 0), "closer": (0, -1, 0)}
# words about the size of the file, not of the model: 'the file is too big', 'make the glb smaller',
# 'shrink the file', 'a lighter download'
_FILEW = r"(?:files?|glb|gltf|obj|ply|stl|spz|downloads?|uploads?|file ?size|size on disk)"
FILE_SIZE_WORDS = (r"\b" + _FILEW + r"\b(?:\s+\w+){0,3}?\s+(?:(?:way |much )?too (?:big|large|heavy)|smaller|"
                   r"lighter|small|tiny|compress\w*)\b|\b(?:smaller|lighter|tiny|compress(?:ed)?|shrink|reduce|cut|"
                   r"lower|minimi[sz]e|decrease)\s+(?:the\s+|its\s+|my\s+|this\s+|that\s+)?" + _FILEW + r"\b")
# one light: the words for its kind -> (light kind, name)
LIGHT_NOUNS = (r"(spot[\s-]?lights?|spot[\s-]?lamps?|sun[\s-]?lights?|suns?|area[\s-]?lights?|soft[\s-]?box(?:es)?|"
               r"panel[\s-]?lights?|point[\s-]?lights?|lamps?|light[\s-]?bulbs?|bulbs?|key[\s-]?lights?|fill[\s-]?lights?|"
               r"rim[\s-]?lights?|back[\s-]?lights?|lights?)")
LIGHT_KIND = {"spotlight": ("spot", None), "spotlamp": ("spot", None), "sunlight": ("sun", None), "sun": ("sun", None),
              "arealight": ("area", None), "softbox": ("area", None), "softboxe": ("area", None),
              "panellight": ("area", None), "pointlight": ("point", None), "lamp": ("point", None),
              "lightbulb": ("point", None), "bulb": ("point", None), "keylight": ("area", "key"),
              "filllight": ("area", "fill"), "rimlight": ("spot", "rim"), "backlight": ("spot", "rim"),
              "light": ("point", None)}
# camera move words that are also everyday words: they name a move only next to 'camera'
RISKY_PRESET_WORDS = {"spin", "roll", "zoom", "pan", "cuts", "cut", "snap", "tick", "punch", "skim", "reveal", "slide",
                      "float", "idle", "truck", "crane", "dolly", "whip", "spiral", "barrel", "handheld", "turntable",
                      "descend", "outro", "weave", "seesaw", "yoyo", "pendulum", "orbit"}
LATE = 5000      # lights and camera moves run after the request's other edits (they frame the scene as it ends)
MOOD_RIGS = {"moody": "dark", "gloomy": "dark", "spooky": "dark", "noir": "dark"}   # 'moody lighting': lights dark


def _preset_names() -> Dict[str, str]:
    """Camera move names (keys and aliases) -> preset key, from chimera3d/cameras/presets.py."""
    try:
        from .cameras.presets import ALIASES, BY_KEY   # noqa: PLC0415
    except Exception:
        return {}
    names = {k: k for k in BY_KEY}
    names.update({a: k for a, k in ALIASES.items() if a not in ("cuts", "orbit-360")})
    return names


# words that say nothing on their own: a clause made only of these is not "not understood"
FILLER = set("""a an the it its it's this that these those them they he she i me my mine you your we our us
please pls can could would should will shall may might must do does did done make made making get got give
gave want wanted wants need needs like just also then and or but so to too of for with from into onto in on at
by as is are was were be been being have has had now here there some any bit little very really quite more
less much many lot lots thing things one model object objects mesh file stuff ok okay thanks thank yes go let
lets let's all both whole entire again still same way how what which while keep kept same than such 3d one's
nice good great cool new version result final finished chimera chimera3d""".split())
QUESTION_START = ("what", "how", "why", "which", "who", "is ", "are ", "does", "do ", "can ", "could ", "should ")
VERBS = (r"\b(?:move|shift|raise|lift|lower|push|slide|put|place|rotate|turn|spin|tilt|flip|scale|resize|fit|make|face|"
         r"paint|colou?r|decimate|reduce|simplify|add|export|save|convert|send|cent(?:er|re)|ground|stand|smooth|"
         r"subdivide|mirror|fill|delete|remove|hide|show|give|set|join|copy|duplicate|render|stretch|keep)\b")

# words for the points or splats themselves (their size), not the cloud they make
ELEMENT_WORDS = r"\b(?:the |these |those |its |their )(?:points|dots|splats|particles|gaussians|blobs|specks)\b"
# 'keep the proportions': a size word scales evenly
EVEN_WORDS = (r"\b(?:keep(?:ing)? (?:the |its |their )?(?:proportions?|aspect(?: ratio)?|shape)|evenly|uniformly|"
              r"proportionally|in proportion|all over)\b")
# ops whose target is not the clause's object (they make something new, or act on the whole scene)
NO_TARGET = ("text", "add", "world", "lights", "render", "turntable", "photo", "views", "camera", "camexport")

# ops about the whole scene: a clause that names nothing keeps them on everything
SCENE_OPS = ("export", "shrink", "info", "light", "cammove", "lights", "join")

# a number never starts right after a digit or a dot: a search through a long run of digits stays linear
NUM = r"(?<![\d.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|(?<![\d.])\.\d+"
_SNUM = r"-?(?:" + NUM + r")"
_COUNT_SUFFIX = r"(k|thousand|m|mil|million)?"
_UNIT_RE = (r"(m|cm|mm|km|ft|feet|foot|inch(?:es)?|\"|met(?:er|re)s?|centimet(?:er|re)s?|"
            r"millimet(?:er|re)s?)")
_BIGGER = "bigger|larger|taller|wider|longer|higher"
_COUNT_NOUNS = r"(?:points?|dots?|splats?|particles?|tris|triangles?|polys?|polygons?|faces?|verts?|vertices)"
POLY = r"(?:tris|triangles?|polys?|polygons?|faces?|poly ?count|polycount|triangle count|tri count)"
PH_OPEN, PH_CLOSE = "⟪", "⟫"     # placeholders for kept text, file names
_PH = PH_OPEN + r"([tfq])(\d+)" + PH_CLOSE
_FILE_ENDS = tuple("." + e for e in FORMATS + ("png", "jpg", "jpeg", "webp", "c3d", "gif"))
# one word that is a file name; folders end in '/', so the repeats can't overlap (no backtracking blow-up)
_FILE_NAME = re.compile(r"(?:~|\.{1,2})?/?(?:[\w.@+-]+/)*[\w@+-][\w.@+-]*\.(?:%s|png|jpe?g|webp|c3d|gif)"
                        % "|".join(FORMATS), re.I)
# the words of 3D text
_CAPS_WORD = re.compile(r"[A-Z0-9][A-Z0-9!?&'.\-]*")           # WRAITH, DJ, I'M, 2026
_TEXT_STOP = re.compile(r"[,;]|\.(?=\s|$)|\b(?:in|with|and|then|at|on|as|made|using|for|please|that is|which|"
                        r"but|plus)\b")
_SIZE_START = re.compile(r"(?:%s)\s*(?:%s|degrees?|degs?|%%|percent|x|times|k|tris|triangles?|polys?|polygons?)"
                         r"(?![A-Za-z])" % (NUM, _UNIT_RE))


_STAND_IN = set("""name names logo logos title text word words letter letters band artist dj brand company song
track album label crew group stage my our your his her their the a an""".split())


def _stand_in(text: str) -> bool:
    """Words that only describe the text ('my name', 'artist name', 'DJ Name', 'my band logo'): no one can
    make them into letters without being told what they say."""
    words = re.findall(r"[A-Za-z0-9']+", text.lower())
    return not words or words[0] in ("my", "our", "your", "his", "her", "their") or all(w in _STAND_IN for w in words)


def _text_of(body: str) -> str:
    """The words of 3D text at the start of body (what follows 'says', 'text', 'letters' ...):
    a run of ALL-CAPS words when lower-case words follow it ('WRAITH in gold', 'I LOVE EDM 2 m tall'),
    else the words up to the first stop word, comma or size ('Hello World in gold', 'DJ Wraith, 2 m
    wide', 'hello in red'). '' when nothing fits."""
    toks = [(m.start(), m.group(0)) for m in re.finditer(r"\S+", body)]
    run_end = None
    for i, (a, t) in enumerate(toks):
        core = t.rstrip(".,;:")
        if not core or not _CAPS_WORD.fullmatch(core) or (i and _SIZE_START.match(body, a)):
            break
        run_end = a + len(core)
        if core != t:                                   # 'WRAITH,' ends the run
            break
    if run_end is not None and re.search(r"[A-Z]", body[:run_end]):
        rest = body[run_end:].lstrip(" \t")
        if not re.match(r"[A-Z][a-z]", rest):           # 'DJ Wraith' is one mixed-case title
            return body[:run_end]
    stop = _TEXT_STOP.search(body)
    end = stop.start() if stop else len(body)
    for a, t in toks[1:]:
        if a >= end:
            break
        if _SIZE_START.match(body, a):
            end = a
            break
    return body[:end].rstrip(" \t.,;:")


# ----------------------------------------------------------------------------------------------
# results
# ----------------------------------------------------------------------------------------------

@dataclass
class Intent:
    """One thing the words ask for. op is a command family; args hold the values read from the words.
    target: an object name, 'all', a kind ('mesh', 'points', 'splats', 'text') or None = what the
    request is about ("it"). stage orders the run: 0 inputs, 1 edits (as asked), 2 exports, 3 renders."""
    op: str
    args: Dict[str, Any] = field(default_factory=dict)
    target: Optional[str] = None
    clause: str = ""
    stage: int = 1
    order: int = 0


@dataclass
class Request:
    words: str
    intents: List[Intent] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    unknown: List[str] = field(default_factory=list)     # clauses no rule understood
    question: bool = False                                # the words ask a question

    def has(self, op: str) -> bool:
        return any(i.op == op for i in self.intents)


@dataclass
class Line:
    text: str
    creates: bool = False          # adds objects to the scene (what "it" means changes)
    replaces: bool = False         # replaces the whole scene (open)
    post: Optional[str] = None     # a step ask does after the line ("photo_png")
    predicted: List[Tuple[str, str]] = field(default_factory=list)   # (name, kind) it should create


@dataclass
class View:
    """What lines_for needs to know about the scene: objects as (name, kind, is_text), the export
    folder (None = the out folder), the base file name for exports, and what "it" means now."""
    objects: List[Tuple[str, str, bool]] = field(default_factory=list)
    out: Optional[str] = None
    base: str = ""
    focus: Optional[List[str]] = None
    tris: Dict[str, int] = field(default_factory=dict)     # triangles per mesh, when known
    fronts: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)   # where each model faces (world)
    dims: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)     # world size x, y, z

    @classmethod
    def of_scene(cls, scene, out: Optional[str] = None, base: str = "", focus=None) -> "View":
        objs = [(o.name, o.kind, bool(o.kind == "mesh" and isinstance(o.meta, dict) and "text" in o.meta))
                for o in scene.objects.values()]
        tris = {o.name: int(o.data.n_faces) for o in scene.objects.values() if o.kind == "mesh" and o.data is not None}
        fronts, dims = {}, {}
        try:
            from .ops.transform import world_front   # noqa: PLC0415  (the face command's own reading)
        except Exception:                             # (words.py also works without the commands loaded)
            world_front = None
        for o in scene.objects.values():
            if o.kind not in GEOMETRY:
                continue
            try:
                if world_front is not None:
                    fronts[o.name] = tuple(float(v) for v in world_front(scene, o))
                b = scene.bounds(o)
                if b is not None:
                    dims[o.name] = tuple(float(b[1][i] - b[0][i]) for i in range(3))
            except Exception:
                continue
        return cls(objects=objs, out=out, base=base, focus=list(focus) if focus else None, tris=tris,
                   fronts=fronts, dims=dims)

    def names(self, kinds: Optional[Sequence[str]] = None) -> List[str]:
        return [n for n, k, _ in self.objects if kinds is None or k in kinds]

    def kind_of(self, name: str) -> Optional[str]:
        for n, k, _ in self.objects:
            if n == name:
                return k
        return None

    def unique(self, base: str) -> str:
        """Scene.unique_name's rule (scene.unique_name: a base ending in a digit gets _2, others 2)."""
        base = (base or "object").strip().replace(" ", "_") or "object"
        try:
            from .scene import unique_name   # noqa: PLC0415
            return unique_name(base, {n for n, _, _ in self.objects})
        except ImportError:
            pass
        taken = {n for n, _, _ in self.objects}
        if base not in taken:
            return base
        stem = base.rstrip("0123456789").rstrip("_.") or base
        i = 2
        while f"{stem}{i}" in taken:
            i += 1
        return f"{stem}{i}"

    def front(self, name: str) -> Tuple[float, float, float]:
        return self.fronts.get(name, (0.0, -1.0, 0.0))

    def size_of(self, names: Sequence[str]) -> Optional[Tuple[float, float, float]]:
        """The world size of these objects together (each one's size, the largest per axis), or None."""
        got = [self.dims[n] for n in names if n in self.dims]
        if not got:
            return None
        return tuple(max(d[i] for d in got) for i in range(3))


# ----------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------

def num(s: str) -> float:
    return float(str(s).replace(",", ""))


def fmt(x: float, nd: int = 4) -> str:
    return fmt_num(x, nd)


def quote(s: str) -> str:
    """A token for a command line: as is when plain, else in double quotes."""
    s = str(s)
    if s and re.fullmatch(r"[A-Za-z0-9_\-./,#%:+=@]+", s):
        return s
    return '"' + s.replace("\\", "/").replace('"', "'") + '"'


def slug(text: str, fallback: str = "model") -> str:
    """Object/file-safe name: letters, digits, _ and - (the photo command's rule)."""
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", str(text or "").strip()).strip("_-")[:48] or fallback
    if s.upper().startswith(tuple(r.upper() for r in RESERVED)):
        s = "c3d_" + s
    return s


def text_slug(words: str) -> str:
    """The name the text command gives a new text object (text3d's rule, copied as a fallback)."""
    try:
        from .ops.text3d import _slug as real   # noqa: PLC0415
        return real(words)
    except Exception:
        s = "".join(ch if ch.isalnum() else "_" for ch in str(words).lower().replace("|", " "))
        s = re.sub(r"_+", "_", s).strip("_")
        if len(s) > 16:
            cut = s.rfind("_", 0, 17)
            s = s[:cut] if cut >= 4 else s[:16].strip("_")
        return s if s and s[0].isalpha() else ("text_" + s if s else "text")


def _words_to_digits(s: str) -> str:
    """'two metres' -> '2 metres', 'forty five degrees' -> '45 degrees', 'a hundred' -> '100'."""
    tens = "|".join(k for k, v in WORD_NUMBERS.items() if v >= 20)
    ones = "|".join(k for k, v in WORD_NUMBERS.items() if 1 <= v <= 9)
    s = re.sub(r"\b(%s)[\s-](%s)\b" % (tens, ones), lambda m: str(WORD_NUMBERS[m.group(1)] + WORD_NUMBERS[m.group(2)]), s)
    s = re.sub(r"\b(?:a|one) hundred\b", "100", s)
    s = re.sub(r"\b(?:a|one) thousand\b", "1000", s)
    s = re.sub(r"\b(%s)\b(?=\s*(?:%s|%s|degrees?|times|x\b|%%|percent|k\b|thousand))"
               % ("|".join(WORD_NUMBERS), _UNIT_RE, _COUNT_NOUNS),
               lambda m: str(WORD_NUMBERS[m.group(1)]), s)
    return s


def _count(n: str, suffix: Optional[str]) -> float:
    v = num(n)
    suf = (suffix or "").lower()
    if suf in ("k", "thousand"):
        v *= 1000
    elif suf in ("m", "mil", "million"):
        v *= 1_000_000
    return v


def _length(n: str, unit: str) -> float:
    return num(n) * UNITS.get(unit.lower().rstrip("."), UNITS.get(unit.lower(), 1.0))


class _Span:
    """A found stretch of a clause, shaped like a re match for _Clause.take (start, end, span, group)."""

    def __init__(self, a: int, b: int, text: str):
        self.a, self.b, self.text = a, b, text

    def start(self, group: int = 0) -> int:
        return self.a

    def end(self, group: int = 0) -> int:
        return self.b

    def span(self, group: int = 0) -> Tuple[int, int]:
        return self.a, self.b

    def group(self, group: int = 0) -> str:
        return self.text


_COLOR_TOKEN = re.compile(r"#[0-9a-f]{6}(?![0-9a-z])|#[0-9a-f]{3}(?![0-9a-z])|[a-z]+")


def _colours_in(low: str, skip: Iterable[str] = ()) -> List[Tuple[str, _Span]]:
    """(colour, span) for each colour in lower-case text: #hex, or one to three words that together are a
    name in COLOR_WORDS ('dark slate gray', 'hot-pink'), the longest reading first. Words in skip (object
    names) are not colours."""
    skip = set(skip)
    toks = [(m.start(), m.end(), m.group(0)) for m in _COLOR_TOKEN.finditer(low)]
    out: List[Tuple[str, _Span]] = []
    i = 0
    while i < len(toks):
        a, b, t = toks[i]
        if t.startswith("#"):
            out.append((t, _Span(a, b, t)))
            i += 1
            continue
        for n in (3, 2, 1):
            seg = toks[i:i + n]
            if len(seg) < n or any(s[2].startswith("#") for s in seg):
                continue
            if any(not re.fullmatch(r"[ \t-]+", low[seg[j][1]:seg[j + 1][0]]) for j in range(n - 1)):
                continue
            key = "".join(s[2] for s in seg)
            if key in COLOR_WORDS and low[a:seg[-1][1]] not in skip:
                out.append((COLOR_WORDS[key], _Span(a, seg[-1][1], low[a:seg[-1][1]])))
                i += n
                break
        else:
            i += 1
    return out


def filter_options(opts: Dict[str, Any], words: str) -> Dict[str, Any]:
    """Keep a model-filled option only when the words ask for it (small models fill options nobody
    asked for). With no words, the options are a caller's own: all are kept."""
    if not isinstance(opts, dict):
        return {}
    if not (words or "").strip():
        return dict(opts)
    out = {}
    for k, v in opts.items():
        if k == "op":                                # the edit itself: the words must ask for that kind of edit
            pat = OP_SAYS.get(str(v).lower())
        else:
            pat = SAYS.get(k)
        if (pat is None and k != "op") or (pat is not None and re.search(pat, words, re.I)):
            out[k] = v
    return out


_COLOR_SAYS = r"#[0-9a-f]{3}|colou?r|paint|\b(?:" + "|".join(
    re.escape(w).replace(r"\ ", r"[\s-]?") for w in sorted(COLOR_WORDS, key=len, reverse=True)) + r")\b"
_SHAPE_SAYS = r"\b(?:" + "|".join(sorted(SHAPE_WORDS, key=len, reverse=True)) + r")(?:e?s)?\b"
_TEXT_SAYS = r"[\"“”]|\btext|\btitle|\blogo|\bwords?\b|\bname\b|\bletter|\bsays?\b|\bsaying\b|\bspell|\bcaption"
SAYS = {
    "triangles": r"\d", "percent": r"\d|half|quarter|third|percent|%", "size_m": r"\d",
    "degrees": r"\d|quarter|half|upside|turn", "axis": r"\b[xyz]\b|axis|vertical|horizontal|upside|sideways",
    "color": _COLOR_SAYS, "text": _TEXT_SAYS,
    "shape": _SHAPE_SAYS, "format": r"\b(?:glb|gltf|obj|ply|stl|spz|splat)\b|smallest|\bfiles?\b|format|convert|"
                                    r"export|mix+er|blender|\bweb\b|three\.?js",
    "output": r"point|dot|particle|splat|gauss|mesh|surface|mix+er|object|all|both|every|visual|depth|relief",
    "points": r"\d", "depth": r"deep|depth|flat|shallow|relief|real",
    "remove_background": r"background|backdrop|subject|cut ?out|isolat|alone|whole|sky",
}
# the words that ask for each edit a Head's 'op' option names (a small model filled op=shape for
# 'what is a polygon?' and op=decimate for 'is this model too big?' on 2026-12-06)
OP_SAYS = {
    "decimate": r"decimat|reduc|simplif|optimi[sz]|triang|\btris?\b|poly|\bfaces?\b|lighter|fewer|lod\b",
    "resize": r"\d|\bsize|big|small|large|tall|wide|long|high|scale|\bfit\b|grow|shrink|half|double|twice",
    "rotate": r"rotat|\bturn|spin|degree|flip|upside|tilt|twist|\broll|sideways|angle",
    "recolor": _COLOR_SAYS,
    "center": r"cent(?:er|re)|middle|origin|floor|ground",
    "text": _TEXT_SAYS,
    "shape": _SHAPE_SAYS + r"|\bshape|primitive",
    "convert": r"convert|export|\b(?:glb|gltf|obj|ply|stl|spz)\b|format|\bfile|\bsave|blender|mix+er|\bweb\b",
}


# ----------------------------------------------------------------------------------------------
# clause
# ----------------------------------------------------------------------------------------------

class _Clause:
    def __init__(self, orig: str, index: int):
        self.orig = orig
        self.low = _words_to_digits(orig.lower())
        self.index = index
        self.hits = 0

    def find(self, pat: str, flags: int = 0):
        return re.search(pat, self.low, flags)

    def finditer(self, pat: str):
        return list(re.finditer(pat, self.low))

    def has(self, pat: str) -> bool:
        return re.search(pat, self.low) is not None

    def take(self, m, group: int = 0) -> None:
        if m is None:
            return
        a, b = m.span(group)
        if a < 0:
            return
        self.low = self.low[:a] + " " * (b - a) + self.low[b:]
        self.hits += 1

    def take_all(self, pat: str) -> int:
        n = 0
        for m in reversed(self.finditer(pat)):
            self.take(m)
            n += 1
        return n

    def leftover(self) -> List[str]:
        words = re.findall(r"[a-z0-9#][a-z0-9#'.%-]*", re.sub(_PH, " ", re.sub(r"'s\b", " ", self.low)))
        return [w.strip(".'") for w in words if w.strip(".'") and w.strip(".'") not in FILLER]


# ----------------------------------------------------------------------------------------------
# the parser
# ----------------------------------------------------------------------------------------------

def parse(words: str, objects: Iterable[Tuple[str, str, bool]] = (), image: Optional[str] = None,
          options: Optional[Dict[str, Any]] = None, literal_ok: Optional[Callable[[str], Any]] = None,
          raw_ok: bool = True, base: str = "") -> Request:
    """Read a request. objects: the scene's (name, kind, is_text) so names in the words are found.
    image: a photo to turn into 3D (the photo command). options: a Chimera Head's options (filtered with
    filter_options first when they were filled by a model). literal_ok(line): the canonical line (or True)
    when a clause is already a valid command line, so it runs as written; None/False otherwise.
    raw_ok: words that start with 'c3d ' are command lines run as written (False in a Head: they are read
    like other words, so they never write outside the run's folder). base: the name of the file the scene
    was opened from (a Head's attachment): that file named in the words is not opened again."""
    return _Parser(words or "", list(objects), image, options or {}, literal_ok, raw_ok, base).run()


class _Parser:
    def __init__(self, words: str, objects, image, options, literal_ok, raw_ok=True, base=""):
        self.raw = words
        self.objects = objects
        self.image = image
        self.options = options
        self.literal_ok = literal_ok
        self.raw_ok = raw_ok
        self.base = base or ""
        self.req = Request(words=words)
        self.kept: List[str] = []            # placeholders: kept text, quotes, file names
        self.kinds: List[str] = []
        self.order = 0
        self.photo: Dict[str, Any] = {}
        self.export: Dict[str, Any] = {"targets": [], "formats": [], "asked": False, "draco": False,
                                       "hint": None}
        self.text: Optional[str] = None
        self.text_taken = False              # a literal command line used the kept 3D text
        self.cap: Optional[str] = None       # a file-size cap ('8', '500kb'): the shrink recipe
        self.file_talk = False               # the words are about the file's size, not the model's
        self.last_target: Optional[str] = None
        self.render_path: Optional[str] = None   # a picture file to write ('render it to shot.png')

    # ------------------------------------------------------------------ plumbing
    def add(self, op: str, cl: Optional[_Clause], target=None, stage: int = 1, **args) -> Intent:
        self.order += 1
        it = Intent(op=op, args=args, target=target, clause=cl.orig if cl else "", stage=stage, order=self.order)
        self.req.intents.append(it)
        return it

    def names_of(self, kinds: Sequence[str]) -> List[str]:
        return [n for n, k, _ in self.objects if k in kinds]

    def note(self, text: str) -> None:
        if text not in self.req.notes:
            self.req.notes.append(text)

    def restore(self, s: str) -> str:
        return re.sub(_PH, lambda m: self.kept[int(m.group(2))], s)

    def keep(self, value: str, kind: str) -> str:
        self.kept.append(value)
        self.kinds.append(kind)
        return f" {PH_OPEN}{kind}{len(self.kept) - 1}{PH_CLOSE} "

    # ------------------------------------------------------------------ main
    def run(self) -> Request:
        text = self.clean(self.raw)
        stripped = text.strip()
        if re.match(r"(?i)^(?:\./)?c3d\s+", stripped):
            if self.raw_ok:                             # a program's own command lines: run as written
                body = re.sub(r"(?i)^(?:\./)?c3d\s+", "", stripped)
                for ln in _split_script(body):
                    self.add("raw", None, line=ln)
                return self.req
            # in a Head the lines are read like any words: a line that writes no file of its own runs as
            # written (literal_ok), the rest goes through the word rules (files land in the run's folder)
            text = re.sub(r"(?i)(^|[;\n])\s*(?:\./)?c3d\s+", r"\1 ", text).strip()
            stripped = text
        low = stripped.lower()
        self.req.question = stripped.endswith("?") or low.startswith(QUESTION_START)
        self.size_cap(_words_to_digits(low))
        self.cam_request = bool(re.search(r"\b(?:camera|cam|cammove)\b", low)) and bool(
            re.search(r"\b(?:moves?|movement|motion|animation|animated|animate|shot|fly(?:ing)?|flight|cammove|orbit|"
                      r"bpm|bars?)\b", low))
        text = self.protect(text)
        clauses = [_Clause(c, i) for i, c in enumerate(self.split(text))]
        prev_op = None
        for cl in clauses:
            self.prev_op = prev_op
            before = len(self.req.intents)
            if self.literal(cl):
                prev_op = None
                continue
            self.clause(cl)
            new = self.req.intents[before:]
            if not new and cl.hits == 0 and prev_op in ("rotate", "scale", "fit", "move") and \
                    cl.has(r"\d|\b[xyz]\b|\b(?:left|right|up|down|forwards?|back(?:wards?)?|clockwise|"
                           r"counter[\s-]?clockwise)\b"):
                self.carry(cl, prev_op)                 # 'rotate 90 on z and 45 on x': the verb carries over
                new = self.req.intents[before:]
            if new:
                prev_op = new[-1].op
            left = cl.leftover()
            if left and not new and cl.hits == 0:
                self.req.unknown.append(self.restore(cl.orig).strip())
            elif left and (new or cl.hits):
                rest = [w for w in left if not re.fullmatch(r"[\d.,%#-]+", w)]
                if rest:
                    self.note("did not use: " + " ".join(rest[:8]))
        if self.text is not None and not self.req.has("text") and not self.text_taken:
            self.add("text", None, words=self.text, stage=1)
        self.apply_options()
        self.finish()
        return self.req

    def size_cap(self, low: str) -> None:
        """Words about the file's size ('smaller than 8 MB', 'the glb is too big', 'under 500kb'): a size in
        KB/MB/GB is a cap for the shrink recipe; file words with smaller/too big/compress never scale the model
        ('make it a bit smaller and export the glb' still does)."""
        sizes = [m for m in re.finditer(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(kb|kib|mb|mib|gb|gib|megabytes?|megs?|"
                                        r"kilobytes?|gigabytes?)\b", low)]
        self.file_talk = bool(sizes) or bool(re.search(FILE_SIZE_WORDS, low))
        for m in sizes:
            before = low[:m.start()]
            if re.search(r"\b(?:is|it's|its|was|weighs|currently|now|has|already)\s*(?:about|around|nearly|almost|"
                         r"over|like|already)?\s*$", before) or (
                    re.search(r"\bof\s*$", before) and not re.search(r"\b(?:limit|cap|max(?:imum)?|budget|size)\s+"
                                                                      r"of\s*$", before)):
                continue                                # the size it has now, not the one asked for
            n, unit = m.group(1), m.group(2)
            unit = {"kib": "kb", "kilobyte": "kb", "kilobytes": "kb", "mib": "mb", "megabyte": "mb",
                    "megabytes": "mb", "meg": "mb", "megs": "mb", "gib": "gb", "gigabyte": "gb",
                    "gigabytes": "gb"}.get(unit, unit)
            self.cap = n if unit == "mb" else n + unit
            break

    def clean(self, s: str) -> str:
        for a, b in (("“", '"'), ("”", '"'), ("„", '"'), ("‘", "'"), ("’", "'"),
                     ("«", '"'), ("»", '"'), ("`", "'"), ("\xa0", " "), ("×", "x"),
                     (PH_OPEN, "<"), (PH_CLOSE, ">")):              # the placeholder marks are ours alone
            s = s.replace(a, b)
        s = s.replace("°", " degrees ")
        s = re.sub(r"(?i)\bdrum\s*(?:and|&|n|'n'|'n)\s*bass\b", "dnb", s)    # one genre, not two clauses
        return re.sub(r"[ \t]+", " ", s).strip()

    def protect(self, s: str) -> str:
        """Keep quoted text, file names and the words after 'says' in placeholders."""
        def q(m):
            body = m.group(1) if m.group(1) is not None else m.group(2)
            if re.search(r"\.(%s|png|jpe?g|webp|c3d|gif)$" % "|".join(FORMATS), body.strip(), re.I):
                return self.keep(body.strip(), "f")
            return self.keep(body, "q")
        s = re.sub(r"\"([^\"]{1,200})\"|(?<![A-Za-z0-9])'([^']{1,120})'(?![A-Za-z0-9])", q, s)
        s = re.sub(r"\S+", self._file_token, s)
        # the words of 3D text: quoted, or after says/saying/reads/spells, or a capital word after
        # text/letters/title ('3D letters WRAITH', 'the word DROP'), or capitals before 'in 3D'
        trig = r"(?:says?|saying|reads?|reading|spells?|spelling|with the words?|that read|that say)"
        qs = [i for i, k in enumerate(self.kinds) if k == "q"]
        bare = re.sub(_PH, " ", s)
        geo = [n for n, k, _ in self.objects if k in GEOMETRY]
        if qs and (re.search(r"(?i)\b(?:text|letters|lettering|title|logo|word|words|name|caption|sign|%s)\b" % trig,
                             bare) or not bare.strip() or
                   # nothing to edit and no file or shape named: '"WRAITH" in gold' is 3D text
                   (not geo and not self.image and "f" not in self.kinds and
                    not re.search(r"(?i)\b(?:%s)e?s?\b" % "|".join(SHAPE_WORDS), bare))):
            i = qs[0]
            self.text = self.kept[i]
            self.kinds[i] = "t"
            s = s.replace(f"{PH_OPEN}q{i}{PH_CLOSE}", f"{PH_OPEN}t{i}{PH_CLOSE}")
            return s
        caps = r"[A-Z0-9][A-Z0-9!?&'.\-]*(?:\s+[A-Z0-9!?&][A-Z0-9!?&'.\-]*)*"
        two = re.search(r"\b(" + caps + r")\s+(?i:on top|on the (?:first|top) line|at the top)\s*,?\s*(?i:and\s+)?"
                        r"(?i:with\s+)?(" + caps + r")\s+(?i:underneath|below|beneath|under(?:neath)? it|at the bottom|"
                        r"on the (?:second|next|bottom) line)\b|"
                        r"\b(" + caps + r")\s+(?i:above|over)\s+(" + caps + r")\b", s)
        if two and len((two.group(1) or two.group(3)).strip()) >= 2:
            # 'NIGHT on top and SHIFT underneath': two lines of 3D text ('|' starts a line)
            words = f"{(two.group(1) or two.group(3)).strip()}|{(two.group(2) or two.group(4)).strip()}"
            self.text = words
            return s[:two.start()] + self.keep(words, "t") + s[two.end():]
        m = re.search(r"(?i)\b%s\s*:?\s+(.+)$" % trig, s)
        if m is None:
            # a capital letter or a digit must follow (case-sensitive): 'make the letters red' and
            # 'rotate the text 90 degrees' are about a text object, not new text
            m = re.search(r"\b(?:(?i:3d)\s+)?(?i:text|letters|lettering|title|logo|caption|words?|name|write)\s*:?\s+"
                          r"(?:(?i:of|for|to|into|as)\s+)?(?=[A-Z0-9])(.+)$", s)
            if m and _SIZE_START.match(m.group(1)):
                m = None
        if m is None:
            m = re.search(r"(?<![\w%s])([A-Z0-9][A-Z0-9!?&'.\-]*(?:\s+[A-Z0-9!?&][A-Z0-9!?&'.\-]*)*)\s+(?i:in|as)\s+"
                          r"(?i:3d|three[\s-]d)\b" % PH_CLOSE, s)
            if m and (len(m.group(1)) < 2 or not re.search(r"[A-Z]", m.group(1))):
                m = None
        if m:
            words = _text_of(m.group(1))
            if words and not re.fullmatch(r"\s*" + _PH + r"\s*", words):
                self.text = words
                start = m.start(1)
                s = s[:start] + self.keep(words, "t") + s[start + len(words):]
        return s

    def _file_token(self, m) -> str:
        """One word of the request: a file name (rock.glb, ~/models/cat.jpg) goes into a placeholder.
        Matched word by word with an anchored pattern: a scan of the whole string with a nested
        repeat took exponential time on a long word without a file ending (40 digits: minutes)."""
        tok = m.group(0)
        a = len(tok) - len(tok.lstrip("([{<'\""))
        core = tok[a:].rstrip(".,;:!?)]}>'\"")
        if core and core.lower().endswith(_FILE_ENDS) and _FILE_NAME.fullmatch(core):
            return tok[:a] + self.keep(core, "f") + tok[a + len(core):]
        return tok

    def split(self, s: str) -> List[str]:
        out, buf, i = [], [], 0
        low = s.lower()
        n = len(s)
        while i < n:
            ch = s[i]
            if ch in ";\n":
                out.append("".join(buf)); buf = []; i += 1; continue
            if ch == ",":
                prev = s[:i].rstrip()[-1:] if s[:i].rstrip() else ""
                nxt = s[i + 1:].lstrip()[:1]
                if not (prev.isdigit() and (nxt.isdigit() or nxt == "-")):
                    out.append("".join(buf)); buf = []; i += 1; continue
            if ch == "." and (i + 1 == n or s[i + 1] in " \t") and not (i > 0 and s[i - 1].isdigit()
                                                                          and i + 1 < n and s[i + 1].isdigit()):
                out.append("".join(buf)); buf = []; i += 1; continue
            m = re.match(r"\s(?:and then|and also|then|also|plus|and|&)\s", low[i:i + 12]) if ch in " \t" else None
            if m:
                out.append("".join(buf)); buf = []; i += m.end() - 1; continue
            buf.append(ch)
            i += 1
        out.append("".join(buf))
        return [c.strip() for c in out if c.strip()]

    def literal(self, cl: _Clause) -> bool:
        if self.literal_ok is None:
            return False
        line = self.restore(cl.orig).strip()
        if not line or "?" in line:
            return False
        try:
            got = self.literal_ok(line)
        except Exception:
            return False
        if got:
            self.add("raw", cl, line=got if isinstance(got, str) else line)
            if PH_OPEN + "t" in cl.orig:
                self.text_taken = True                 # 'recipe logo HI': the line has the words, no text of its own
            return True
        return False

    # ------------------------------------------------------------------ one clause
    def clause(self, cl: _Clause) -> None:
        if self.req.question and not cl.has(r"\b(make|turn|convert|export|give|add|decimate|rotate|resize|"
                                            r"scale|colou?r|paint)\b"):
            self.info(cl)
            return
        self.files_in(cl)
        if getattr(self, "prev_op", None) in ("move", "rotate") and not cl.has(VERBS):
            cl.low = ("move " if self.prev_op == "move" else "rotate ") + cl.low
            cl.orig = ("move " if self.prev_op == "move" else "rotate ") + cl.orig
        target = self.mention(cl)
        if target is None:
            target = getattr(cl, "file_target", None)      # 'broken.stl' when broken is in the scene already
        inherit = None
        if target is not None:
            self.last_target = target
            self.last_elements = bool(re.search(ELEMENT_WORDS, cl.orig.lower()))
        elif self.last_target and cl.has(r"\b(?:it|them|they|its|their|these|those)\b"):
            target = self.last_target                      # 'the splats look too big; make them 30% smaller'
            cl.elements = getattr(self, "last_elements", False)
        elif self.last_target:
            inherit = self.last_target                     # 'make the rock red, 2 m tall': still the rock
        cl.target = target
        if target is not None and not hasattr(cl, "elements"):
            cl.elements = bool(re.search(ELEMENT_WORDS, cl.orig.lower())) and target in ("points", "splats")
        if self.image:
            self.photo_words(cl)
        self.camera_words(cl)          # 'export the camera move for blender' is camexport, not a model export
        self.export_words(cl)
        if self.file_talk:
            self.file_words(cl)
        if self.cam_request:                           # 'barrel roll camera, 140 bpm, 8 bars': the move's tempo
            cl.take_all(r"(?<![\w.])(?:" + NUM + r")\s*(?:bpm|beats per minute|bars?)\b|\bbpm\s*(?:of|=|:)?\s*(?:"
                        + NUM + r")")
        if cl.has(EVEN_WORDS) and re.search(r"\b(?:twice|double|triple|half|halve|wider|taller|longer|deeper|"
                                            r"thicker|narrower|shorter|thinner|flatter|times|wide|tall|long)\b",
                                            self.raw.lower()):
            cl.take_all(EVEN_WORDS)                        # 'twice as wide, keep the proportions': read in stretch
            cl.take_all(r"\b(?:but|and|while|keep(?:ing)?)\b")
        for rule in (self.text_words, self.shape, self.lights, self.light_one, self.camera_moves, self.world,
                     self.gradient, self.material, self.color, self.decimate, self.points_ops, self.move,
                     self.mesh_ops, self.rotate, self.size, self.center_ground, self.render, self.info):
            before = len(self.req.intents)
            rule(cl)
            for it in self.req.intents[before:]:
                if it.target is None and target is not None and it.op not in NO_TARGET:
                    it.target = target
                elif it.target is None and inherit is not None and it.op not in NO_TARGET + SCENE_OPS:
                    it.target = inherit

    def carry(self, cl: _Clause, op: str) -> None:
        """'rotate 90 on z and 45 on x': a clause without a verb keeps the previous one."""
        if op == "rotate":
            cl.low = "rotate " + cl.low
            self.rotate(cl)
        elif op in ("scale", "fit"):
            self.size(cl)
        elif op == "move":
            cl.low = "move " + cl.low
            self.move(cl)

    def files_in(self, cl: _Clause) -> None:
        for m in reversed(cl.finditer(PH_OPEN + r"f(\d+)" + PH_CLOSE)):
            path = self.kept[int(m.group(1))]
            ext = os.path.splitext(path)[1].lower().lstrip(".")
            before = cl.low[:m.start()].rstrip(" \t([{<'\"")      # 'save as (out/rock.obj)'
            if ext == "gif":
                self.render_path = path                  # only ever written: 'a turntable as spin.gif'
                cl.take(m)
            elif ext in ("png", "jpg", "jpeg", "webp"):
                if re.search(r"\b(?:render(?:ed)?|views?|sheet|screenshot|snapshot|preview|save|save (?:it )?as|write|"
                             r"export(?:ed)?|as|to|into)$", before):
                    self.render_path = path              # a picture to write ('render it to shot.png'), not a photo
                elif self.image is None:
                    self.image = path
                cl.take(m)
            elif ext in FORMATS + ("c3d", "gltf"):
                if before.endswith(("export", "save", "save as", "write", "as", "to", "into")):
                    self.export["asked"] = True
                    self.export.setdefault("paths", []).append(path)
                else:
                    have = self.in_scene(path)
                    if have:                             # open already: the words are about it, not a second copy
                        cl.file_target = have
                    else:
                        op = "import" if cl.has(r"\b(import|add|append|merge in|bring in)\b") else "open"
                        self.add(op, cl, stage=0, path=path)
                cl.take(m)
        # 'open rock', 'import the chair': a model named without its ending (the file commands find rock.glb)
        m = cl.find(r"\b(open|load|import|append)\s+(?:the\s+|my\s+)?(?:file\s+|model\s+)?([a-z0-9_][\w-]*[a-z0-9_])\b"
                    r"(?!\s*(?:" + PH_OPEN + r"|\.\w))")
        if m and m.group(2) not in FILLER and m.group(2) not in SHAPE_WORDS and not _colours_in(m.group(2)) and \
                not re.fullmatch(r"\d+", m.group(2)) and not self.in_scene(m.group(2)):
            word = self.restore(cl.orig)[m.start(2):m.end(2)] if len(cl.orig) == len(cl.low) else m.group(2)
            self.add("import" if m.group(1) in ("import", "append") else "open", cl, stage=0, path=word)
            cl.take(m)
        cl.take_all(r"\b(open|load|import|append|imported|loaded|opened)\b")

    def in_scene(self, path: str) -> Optional[str]:
        """The object a model file named in the words already is: its name (or the scene's name, the file a
        Head opened: then the only model or 'all'), without a Head's kind suffix (cat__mesh.glb -> cat)."""
        stem = os.path.splitext(os.path.basename(str(path).replace("\\", "/")))[0]
        forms = {slug(stem).lower(), re.sub(r"__(?:mesh|points|splats?|photo|fixed)$", "", slug(stem).lower())}
        for n, k, _ in self.objects:
            if k in GEOMETRY and n.lower() in forms:
                return n
        geo = [n for n, k, _ in self.objects if k in GEOMETRY]
        if geo and self.base and slug(self.base).lower() in forms:
            return geo[0] if len(geo) == 1 else "all"
        return None

    def mention(self, cl: _Clause) -> Optional[str]:
        """An object named in the clause (or a kind: the points, the text; or everything)."""
        names = sorted((n for n, _, _ in self.objects if len(n) > 1 and n.lower() not in FILLER), key=len,
                       reverse=True)
        for n in names:
            for form in {n.lower(), n.lower().replace("_", " ")}:
                m = cl.find(r"(?<![\w-])%s(?![\w-])" % re.escape(form))
                before = cl.low[:m.start()] if m else ""
                if m and form in SHAPE_WORDS and re.search(
                        r"\b(?:an?|another|new|second|third|one more)\s+(?:(?:new|another|second|third|more|small|"
                        r"big|little|large|tiny|red|blue|green)\s+)?$", before) and re.search(
                        r"\b(?:add|make|create|put|place|build|spawn|insert|another|new|second|third)\b", before):
                    continue                    # 'add a cube' with an object called cube: a new cube (shape)
                if m:
                    cl.take(m)
                    cl.take(cl.find(r"\bthe\s+(?=\s*$)"))
                    return n
        m = cl.find(r"\b(everything|all of (?:it|them)|all (?:the )?objects|every object|both of them|both|"
                    r"the whole (?:scene|thing)|(?<!is )(?<!are )(?<!it's )(?<!was )all)\b")
        if m and not cl.has(r"\ball (?:three|kinds|types|holes|the holes|sides|angles|four sides)\b"):
            cl.take(m)
            return "all"
        if self.image:
            return None
        for kind, pat in (("points", r"\bthe (?:points|point cloud|dots|particles)\b"),
                          ("splats", r"\bthe (?:splats|gaussians)\b"),
                          ("text", r"\bthe (?:text|letters|lettering|title|logo|word)\b"),
                          ("mesh", r"\bthe (?:mesh|surface)\b")):
            m = cl.find(pat)
            if m:
                if kind == "text" and cl.has(r"\bthe (?:text|letters|lettering|title|logo|word)\s*" + PH_OPEN):
                    continue
                cl.take(m)
                return kind
        return None

    # ------------------------------------------------------------------ rules
    def photo_words(self, cl: _Clause) -> None:
        p = self.photo
        kinds = p.setdefault("kinds", [])
        self.clause_kinds = []
        for kind, pat in (("points", r"\bpoint[\s-]?clouds?\b|\bpointclouds?\b|\bdots\b|\bparticles?\b|\bpoints\b"),
                          ("splats", r"\bgaussian(?:\s+splat(?:s|ting)?)?s?\b|\b3dgs\b|\bg?splats?\b|\bsplatting\b"),
                          ("mesh", r"\bdepth[\s-]?mesh\b|\bmesh(?:es)?\b|\bsurface\b|\b2\.5d\b|\byour object\b|\brelief\b"),
                          ("all", r"\ball (?:three|of them|kinds|types)\b|\beverything\b|\bevery kind\b|\bboth\b|"
                                  r"\ball\b")):
            for m in reversed(cl.finditer(pat)):
                if kind == "points" and re.match(r"\s*(?:" + _COUNT_SUFFIX + ")", cl.low[m.end():]) and \
                        re.search(r"\d\s*(?:k|thousand|m|million)?\s*$", cl.low[:m.start()]):
                    continue                                    # '50k points' is a count, read below
                if kind not in kinds:
                    kinds.append(kind)
                if kind not in self.clause_kinds:
                    self.clause_kinds.append(kind)
                cl.take(m)
        m = cl.find(r"\b(?:mix+er|visuali[sz]ers?|visuals?|vj|music|edm|song|track|beat)\b")
        if m:
            p["mixxer"] = True
            self.export["hint"] = "mixxer"
            cl.take_all(r"\b(?:mix+er|visuali[sz]ers?|visuals?|vj|music|edm|song|track|beat|loop)\b")
            cl.take_all(r"\bfor (?:my|the|a)?\s*(?=\s)")
        m = cl.find(r"\bdepth[\s-]?maps?\b|\bdepth (?:picture|image)\b|\bdepthmap\b")
        if m:
            p["depthmap"] = True
            cl.take(m)
        m = cl.find(r"(" + NUM + r")\s*" + _COUNT_SUFFIX + r"\s*(?:points?|dots|splats?|particles?)\b")
        if m:
            p["points"] = int(_count(m.group(1), m.group(2)))
            cl.take(m)
        if cl.has(r"\b(?:fewer|less) (?:points|dots|splats)\b|\b(?:draft|quick|quickly|fast|rough|low detail)\b"):
            p["detail"] = "draft"
            cl.take_all(r"\b(?:fewer|less) (?:points|dots|splats)\b|\b(?:draft|quick|quickly|fast|rough|low detail)\b"
                        r"(?:\s+(?:quality|mode|version))?")
        if cl.has(r"\b(?:more (?:points|dots|splats|detail)|dense|denser|high(?:er)? detail|detailed|fine|sharp|"
                  r"best quality|high quality)\b"):
            p["detail"] = "high"
            cl.take_all(r"\b(?:more (?:points|dots|splats|detail)|dense|denser|high(?:er)? detail|detailed|fine|sharp|"
                        r"best quality|high quality)\b")
        m = cl.find(r"\b(?:real|true|measured|actual|metric) (?:depth|scale|size)\b|\bdepth (?:as measured|real)\b")
        if m:
            p["depth"] = "real"
            cl.take(m)
        m = cl.find(r"\bdepth\s*(?:of|to|=|x)?\s*(" + NUM + r")\b")
        if m:
            p["depth"] = num(m.group(1))
            cl.take(m)
        m = cl.find(r"\b(?:flatter|shallower|less (?:deep|depth|relief)|not so deep|flat|shallow)\b")
        if m and "depth" not in p:
            p["depth"] = 0.5
            cl.take(m)
        m = cl.find(r"\b(?:deeper|more (?:depth|relief)|extra deep|very deep|deep)\b")
        if m and "depth" not in p:
            p["depth"] = 2.0
            cl.take(m)
        m = cl.find(r"\b(?:keep|with|including|include|leave)\s+(?:the\s+)?(?:background|backdrop|sky)\b|"
                    r"\bwhole (?:picture|photo|image|scene)\b|\bfull scene\b")
        if m:
            p["keep_background"] = True
            cl.take(m)
        m = cl.find(r"\b(?:remove|without|no|drop|cut(?: out)?|lose|delete)\s+(?:the\s+)?(?:background|backdrop|sky)\b|"
                    r"\b(?:just|only) the (?:subject|object|person|thing)\b|\bcut[\s-]?out\b|\bisolate\b")
        if m:
            p["keep_background"] = False
            cl.take(m)
        m = cl.find(r"\b(moge|da2|da3|depth anything (?:v?2|v?3))\b")
        if m:
            w = m.group(1)
            p["model"] = "moge" if w == "moge" else ("da2" if "2" in w else "da3")
            cl.take(m)
        m = cl.find(r"(" + NUM + r")\s*" + _UNIT_RE + r"\b(?!\s*" + _COUNT_NOUNS + r")\s*(?:(wide|across|tall|high|"
                    r"deep|long|big)\b)?")
        if m and not cl.has(r"\b(?:move|raise|lift|lower|up|down|left|right|solidify|thick|noise)\b"):
            size = _length(m.group(1), m.group(2))
            dim = {"wide": "width", "across": "longest", "tall": "height", "high": "height", "deep": "depth",
                   "long": "longest", "big": "longest"}.get(m.group(3) or "", "longest")
            if dim == "longest":
                p["size"] = size
            else:
                self.add("fit", cl, size=size, axis=dim)
            cl.take(m)
        cl.take_all(r"\b(?:turn|convert|transform|make|change)\b(?:\s+(?:it|this|that|these|the))?(?:\s+(?:photo|"
                    r"picture|image|pic|render|painting)s?)?\s+(?:into|to|in)\b|\b(?:photo|picture|image|pic|"
                    r"painting)s?\b(?!(?:'s)?\s+(?:view|camera|angle))|(?:(?<=this )|(?<=that )|(?<=the )|(?<=my )|(?<=a ))"
                    r"render\b|"
                    r"(?<!render )(?<!render it )\bfrom\b(?!\s+the\s+(?:photo|camera)|\s+(?:all|every)\b)|\b3d\b")

    def export_words(self, cl: _Clause) -> None:
        e = self.export
        hit = False
        m = cl.find(r"\b(?:for|to|in|into|with)?\s*(?:the\s+)?(?:mix+er(?:'s)?|your object)\b(?:[\s-]+(?:app|look|scene|"
                    r"ready|safe|friendly))?")
        if m:
            e["targets"].append("mixxer")
            cl.take(m)
            hit = True
        m = cl.find(r"\b(?:for|to|in|into)?\s*blender\b")
        if m:
            e["targets"].append("blender")
            cl.take(m)
            hit = True
        m = cl.find(r"\b(?:for|to|in|on)?\s*(?:the\s+)?(?:web|chat|browser|three\.?js|website|web viewer)\b")
        if m:
            e["targets"].append("web")
            cl.take(m)
            hit = True
        named = [k for k in getattr(self, "clause_kinds", []) if k in PHOTO_KINDS] if self.image else []
        for m in reversed(cl.finditer(r"(?:\bas\s+(?:an?\s+)?|\bin(?:to)?\s+|\bto\s+(?:an?\s+)?|\.)?\b(glb|gltf|obj|ply|"
                                      r"stl|spz)\b(?:\s+(?:files?|format|model))?")):
            if len(named) == 1:                      # 'splats as spz': this kind only
                e.setdefault("kind_formats", {})[named[0]] = m.group(1)
            else:
                e["formats"].insert(0, m.group(1))
            cl.take(m)
            hit = True
        m = cl.find(r"\b(?:\.splat|splat file|antimatter splat)\b")
        if m:
            e["formats"].append("splat")
            cl.take(m)
            hit = True
        m = cl.find(r"\b(?:smallest|smaller files?|small(?:est)? (?:files?|size)|lightest|lighter files?|"
                    r"as small as (?:it can be|possible)|tiny files?|compress(?:ed)?)\b|"
                    r"\bfiles?\b(?:\s+\w+){0,2}?\s+(?:smaller|lighter|small)\b|"
                    r"\b(?:reduce|cut|shrink|lower|decrease|minimi[sz]e)\s+(?:the\s+|its\s+)?file\s*sizes?\b")
        if m:
            e["formats"].append("smallest")
            cl.take(m)
            hit = True
        if cl.find(r"\bdraco\b"):
            e["draco"] = True
            cl.take_all(r"\b(?:with\s+)?draco\b(?:\s+compression)?")
            hit = True
        m = cl.find(r"\b(?:export|save|output|send|download|deliver|ship)(?:\s+(?:it|this|that|them))?\b"
                    r"(?:\s+(?:as|to|for|in|into))?|\bconvert(?:\s+(?:it|this|that))?(?:\s+(?:to|into))?\b|"
                    r"\bgive (?:it )?(?:back )?(?:to me )?(?:as|in)\b")
        picture = cl.has(r"\b(?:screenshot|snapshot|render|preview|picture|image|thumbnail|views?|sheet|turntable|gif)\b")
        if m and not hit and picture and (self.render_path or not cl.has(r"\b(?:model|mesh|file|object)\b")):
            m = None                                   # 'save a screenshot to shot.png': the picture, not the model
        if m and (hit or cl.has(r"\b(?:export|save|output|download)\b") or
                  (not self.image and cl.has(r"\bconvert\b"))):
            cl.take(m)
            hit = True
        if hit:
            cl.take_all(r"\b(?:files?|format|type|version|copy)\b")
        if not self.image and cl.has(r"\b(?:visuali[sz]ers?|visuals?|vj|music video|edm|song|track)\b"):
            if e["hint"] is None:
                e["hint"] = "mixxer"
            cl.take_all(r"\b(?:for|in)\s+(?:my|the|a|an)?\s*(?:edm\s+|music\s+)?(?:visuali[sz]ers?|visuals?|vj(?: loop)?|"
                        r"music video|song|track|set)\b|\b(?:visuali[sz]ers?|visuals?|vj|edm|song|track|dnb|techno|"
                        r"trance|dubstep|hardstyle)\b")
        if hit:
            e["asked"] = True
        m = cl.find(r"\b(?:with|including|include|keep(?:ing)?|plus)\s+(?:the\s+|its\s+|my\s+|all\s+(?:the\s+)?)?"
                    r"(?:lights?|lighting|camera(?:\s+(?:moves?|animation))?|cameras)\b")
        if m and (hit or e["asked"]):
            e["with_scene"] = True                     # 'export it for blender with the lights'
            cl.take(m)

    def text_words(self, cl: _Clause) -> None:
        m = cl.find(PH_OPEN + r"t(\d+)" + PH_CLOSE)
        if not m:
            if cl.has(r"\b(?:3d\s+)?(?:text|letters|lettering|title|logo)\b") and self.text is None and \
                    not cl.has(r"\bthe (?:text|letters|lettering|title|logo)\b") and not any(t for _, _, t in self.objects):
                self.note('3D text needs its words: text "WRAITH" (quotes keep them exact)')
                cl.take_all(r"\b(?:3d\s+)?(?:text|letters|lettering|title|logo)\b")
            return
        words = self.kept[int(m.group(1))]
        cl.take(m)
        args: Dict[str, Any] = {"words": words}
        texts = [n for n, _, t in self.objects if t]
        if len(texts) == 1 and re.search(r"(?i)\b(?:the|its)\s+(?:3d\s+)?(?:text|letters|lettering|title|logo|words?|"
                                         r"name|caption)\b|\b(?:change|set|replace|switch|update|edit)\b|"
                                         r"\b(?:make it|should|to) say\b", cl.orig):
            args["edit"] = texts[0]                    # 'change the text to NIGHT': the text that is there
        cl.take_all(r"\b(?:3d|extruded|solid)?\s*(?:text|letters|lettering|title|logo|word|words|name|caption|sign)\b"
                    r"|\b(?:that\s+)?(?:says?|saying|reads?|reading|spells?|spelling)\b|\bwith the words?\b|\bof\b|"
                    r"\b(?:change|set|replace|switch|update|edit|write|in 3d|as 3d)\b")
        c = self.colour_in(cl, keep=True)
        if c and c != "chrome":                        # 'in chrome letters' is the chrome look (material), not grey
            self.colour_in(cl)
            args["color"] = c
        m = cl.find(r"(" + NUM + r")\s*" + _UNIT_RE + r"\s*(?:tall|high|letters|cap(?:ital)? height)?\b(?!\s*(?:wide|"
                    r"long|across|deep|thick))")
        if m:
            args["size"] = _length(m.group(1), m.group(2))
            cl.take(m)
        m = cl.find(r"(" + NUM + r")\s*" + _UNIT_RE + r"\s*(?:deep|thick)\b")
        if m:
            args["depth"] = _length(m.group(1), m.group(2))
            cl.take(m)
        if cl.has(r"\bflat\b"):
            args["depth"] = 0.0
            cl.take_all(r"\bflat\b")
        m = cl.find(r"\b(bold|black|regular|thin|light)\s+(?:font|letters|text|type)\b|\bfont\s+(bold|black|regular)\b")
        if m:
            f = m.group(1) or m.group(2)
            args["font"] = {"thin": "regular", "light": "regular"}.get(f, f)
            cl.take(m)
        if cl.has(r"\bbevel(?:led|ed)?\b|\brounded edges\b"):
            args["bevel"] = 0.02
            cl.take_all(r"\bbevel(?:led|ed)?\b(?:\s+edges)?|\brounded edges\b")
        m = cl.find(r"(" + NUM + r")\s*" + _UNIT_RE + r"\s*(wide|long|across)\b")
        self.add("text", cl, stage=1, **args)
        if m:
            self.add("fit", cl, size=_length(m.group(1), m.group(2)),
                     axis="width" if m.group(3) == "wide" else "longest")
            cl.take(m)
        self.text = words

    def shape(self, cl: _Clause) -> None:
        pat = r"\b(" + "|".join(sorted((re.escape(k) for k in SHAPE_WORDS), key=len, reverse=True)) + r")e?s?\b"
        m = cl.find(pat)
        if not m:
            return
        word = m.group(1)
        before = cl.low[:m.start()]
        if word in ("floor", "plane", "ring") and not re.search(r"\b(?:add|make|create|put|place|build|need|want)\b",
                                                                before):
            return
        if re.search(r"\bthe\s+(?:\w+\s+)?$", before) and not re.search(r"\b(?:add|create|make)\b", before):
            return
        if not re.search(r"\b(?:add|make|create|put|place|build|give|new|another|an?|one|\d+)\b", before):
            return
        shape = SHAPE_WORDS[word]
        cl.take(m)
        cl.take_all(r"\b(?:add|create|build|place|another|new|second|third|one more)\b")
        args: Dict[str, Any] = {"shape": shape}
        m = cl.find(r"\b(?:called|named|name it|with the name)\s+[\"']?([A-Za-z][\w.-]{0,47})[\"']?")
        if m and m.group(1).lower() not in FILLER:     # 'a cube called box': add cube box
            args["name"] = m.group(1)
            cl.take(m)
        c = self.colour_in(cl)
        if c:
            args["color"] = c
        m = cl.find(r"(" + NUM + r")\s*" + _UNIT_RE + r"\s*(?:wide|across|big|tall|high|long|in size|diameter)?\b")
        if m:
            args["size"] = _length(m.group(1), m.group(2))
            cl.take(m)
        m = cl.find(r"\bat\s+(" + _SNUM + r")\s*,\s*(" + _SNUM + r")\s*,\s*(" + _SNUM + r")")
        if m:
            args["at"] = tuple(num(m.group(i)) for i in (1, 2, 3))
            cl.take(m)
        self.add("add", cl, **args)

    def lights(self, cl: _Clause) -> None:
        rigs = "|".join(LIGHT_RIGS + tuple(MOOD_RIGS))
        m = cl.find(r"\b(" + rigs + r")\s+(?:lights|lighting|light rig|rig|light setup)\b|"
                    r"(?<!\ba )(?<!\ban )(?<!\bone )\b(" + rigs + r")\s+light\b(?![\s-]+(?:blue|"
                    r"green|grey|gray|pink|yellow))|"
                    # 'make the lighting dark (and moody)': the rig word after the lights
                    r"\b(?:lights|lighting|light setup|light rig)\s+(?:is\s+|are\s+|to\s+|look\s+|feel\s+)?"
                    r"(?:more\s+|very\s+|really\s+|a bit\s+)?(" + rigs + r")\b")
        if m and m.group(2) and re.search(r"\b(?:a|an|one|single)\s+(?:\w+\s+)?$", cl.low[:m.start()]):
            m = None                                    # 'a blue rim light': one light, not the rim rig
        if m is None and re.search(r"\blight(?:s|ing)\b", self.raw.lower()) and \
                re.fullmatch(r"\s*(?:(?:and|but|also|more|very|really|a bit|quite|so)\s+)*(" + "|".join(MOOD_RIGS) +
                             r")\s*", cl.low):
            m = cl.find(r"\b(" + "|".join(MOOD_RIGS) + r")\b")     # '... dark and moody': the mood word alone
            word = m.group(1)
        elif m:
            word = m.group(1) or m.group(2) or m.group(3)
        if m:
            preset = MOOD_RIGS.get(word, word)
            cl.take(m)
            cl.take_all(r"\b(?:add|put|give|set up|use|with|some|on|make|and|more|very|really|a bit)\b")
            if not any(i.op == "lights" and i.args.get("preset") == preset for i in self.req.intents):
                self.add("lights", cl, preset=preset)
            return
        m = cl.find(r"\b(?:lights? off|no lights|remove (?:the|all)? ?lights|turn off (?:the )?lights)\b")
        if m:
            self.add("lights", cl, preset="off")
            cl.take(m)
            cl.take_all(r"\b(?:turn|switch|put|the|all)\b")
            return
        # 'add lights', 'some lighting': a rig (no single light named)
        m = cl.find(r"\b(?:add|put|give|set up|use|with|need|want)\s+(?:it\s+)?(?:some\s+|more\s+|good\s+|nice\s+|"
                    r"proper\s+)?(?:lights|lighting)\b")
        if m and not self.colours(cl):
            self.add("lights", cl, preset="studio")
            cl.take(m)

    def light_one(self, cl: _Clause) -> None:
        """One light: 'add a red spotlight shining down on the logo' -> light spot --color red --aim logo."""
        found = None
        for m in cl.finditer(r"\b(?:(two|three|four|[234])\s+)?" + LIGHT_NOUNS + r"\b"):
            word = m.group(2)
            nxt = re.match(r"[ \t-]+([a-z]+)", cl.low[m.end():])
            if word == "light" and nxt and ("light" + nxt.group(1)) in COLOR_WORDS:
                continue                                    # 'light blue' is a colour
            kind_said = word not in ("light", "lights")
            before = cl.low[:m.start()]
            if not kind_said and not m.group(1) and not re.search(
                    r"\b(?:add|put|place|create|set up|with|plus|new|another|an?|one|single|some|extra|more)\s+"
                    r"(?:[\w#-]+\s+){0,2}$", before):
                continue                                    # 'make it light' is no lamp
            if re.search(r"\bthe\s+(?:\w+\s+)?$", before) and not re.search(r"\b(?:add|put|place|create)\b", before):
                continue                                    # 'make the lights red': lights that are there
            found = m
            break
        if found is None:
            return
        word = found.group(2)
        n = {"two": 2, "three": 3, "four": 4}.get(found.group(1) or "", int(found.group(1)) if
                                                  (found.group(1) or "").isdigit() else 1)
        key = re.sub(r"[\s-]+", "", word)
        kind, name = LIGHT_KIND.get(key.rstrip("s") if key.rstrip("s") in LIGHT_KIND else key, ("point", None))
        cl.take(found)
        args: Dict[str, Any] = {"kind": kind}
        if name:
            args["name"] = name
        m = cl.find(r"\b(warm|cool|cold|daylight|(\d{4,5})\s?k)\b")
        c = self.colour_in(cl)
        if c:
            args["color"] = c
        elif m:
            args["color"] = {"cold": "cool"}.get(m.group(1), m.group(1).replace(" ", ""))
            cl.take(m)
        m = cl.find(r"\b(?:from|on|at|to|in)\s+(?:the\s+)?(?:(front|back)[\s-]+)?(left|right)(?:[\s-]+side)?\b|"
                    r"\b(?:from|on|at|to)\s+(?:the\s+)?(front|back|behind|above|below|top|overhead)\b|"
                    r"\b(left|right)[\s-]+side\b|\b(behind|above|overhead|from below|underneath)\b")
        if m:                                           # 'a warm key light from the left': --side left
            if m.group(2):
                side = f"{m.group(1)}-{m.group(2)}" if m.group(1) else m.group(2)
            else:
                w = (m.group(3) or m.group(4) or m.group(5) or "").replace("from ", "")
                side = {"behind": "back", "top": "above", "overhead": "above", "underneath": "below"}.get(w, w)
            args["side"] = side
            cl.take(m)
        m = cl.find(r"(" + NUM + r")\s*(kw|w|watts?)\b")
        if m:
            args["power"] = (m.group(1).replace(",", "") + ("kw" if m.group(2) == "kw" else ""))
            cl.take(m)
        elif cl.has(r"\b(?:bright(?:er)?|strong(?:er)?|powerful)\b"):
            args["power"] = "200%"
            cl.take_all(r"\b(?:bright(?:er)?|strong(?:er)?|powerful)\b")
        elif cl.has(r"\b(?:dim(?:mer)?|faint|weak|subtle)\b"):
            args["power"] = "50%"
            cl.take_all(r"\b(?:dim(?:mer)?|faint|weak|subtle)\b")
        cl.take_all(r"\b(?:add|put|place|create|give|set up|with|new|another|single|extra|shining(?: down)?|"
                    r"pointing|pointed|aimed|aiming|lighting|lights up|light(?: it)?(?: up)?|on|onto|at|down)\b")
        for _ in range(max(1, min(n, 4))):
            it = self.add("light", cl, **args)
            it.order += LATE                                # lights go where the scene is once it is made

    def camera_moves(self, cl: _Clause) -> None:
        """'a slingshot camera move at 128 bpm for 8 bars' -> cammove slingshot --bpm 128 --bars 8;
        'add a camera' -> camera."""
        cam = cl.has(r"\b(?:camera|cam|cammove)\b")
        moving = cl.has(r"\b(?:moves?|movement|motion|animation|animated|animate|shot|fly(?:ing)?|flight|cammove)\b")
        preset, m = None, None
        names = _preset_names()
        if names and (cam or moving):
            pat = r"\b(" + "|".join(re.escape(k).replace(r"\-", r"[\s-]?") for k in
                                     sorted(names, key=len, reverse=True)) + r")\b"
            for mm in cl.finditer(pat):
                word = re.sub(r"[\s-]+", "-", mm.group(1))
                if word in RISKY_PRESET_WORDS and not cam:
                    continue                                # 'spin it', 'roll' alone are no camera move
                preset, m = names.get(word) or names.get(mm.group(1)), mm
                break
        if preset is None and cam and cl.has(r"\bcuts?\b|\bcutting\b"):     # 'camera cuts on every beat'
            preset = names.get("beat-cuts", "half-bar-cuts") if names else "half-bar-cuts"
            m = cl.find(r"\b(?:cuts?|cutting)\b(?:\s+(?:on|to|with)\s+(?:every|each|the)\s+(?:beat|bar|kick)s?)?")
        if preset is None and cam and moving:
            fast = cl.has(r"\b(?:fast|high[\s-]?(?:motion|energy)|crazy|wild|intense|hype|aggressive|dynamic|energetic|"
                          r"busy|quick)\b")
            preset = "slingshot" if fast else "orbit"
            cl.take_all(r"\b(?:fast|high[\s-]?(?:motion|energy)|crazy|wild|intense|hype|aggressive|dynamic|"
                        r"energetic|busy|quick)\b")
        if preset is None:
            m = cl.find(r"\b(?:add|put|place|create|set up|new|another)\s+(?:a\s+|an\s+|the\s+|one\s+)?(?:\w+\s+)?camera\b")
            if m:
                cl.take(m)
                it = self.add("camera", cl)
                it.order += LATE
            return
        if m is not None:
            cl.take(m)
        args: Dict[str, Any] = {"preset": preset}
        args.update(self.tempo(cl))
        cl.take_all(r"\b(?:add|put|give|make|create|with|camera|cam|cammove|moves?|movement|motion|animation|animated|"
                    r"animate|shot|fly(?:ing)?|flight|around|round|of|at|for|on|beat[\s-]?synced|synced|to the beat)\b")
        it = self.add("cammove", cl, **args)
        it.order += LATE

    def tempo(self, cl: _Clause) -> Dict[str, Any]:
        """bpm, bars or seconds from the clause, else from the whole request (one tempo per request)."""
        out: Dict[str, Any] = {}
        for text, take in ((cl.low, True), (_words_to_digits(self.raw.lower()), False)):
            for key, pat in (("bpm", r"(" + NUM + r")\s*(?:bpm|beats per minute)\b|\bbpm\s*(?:of|=|:)?\s*(" + NUM + r")"),
                             ("bars", r"(" + NUM + r")\s*-?\s*bars?\b"),
                             ("seconds", r"(" + NUM + r")\s*-?\s*(?:s|secs?|seconds?)\b"),
                             ("minutes", r"(" + NUM + r")\s*-?\s*(?:mins?|minutes?)\b")):
                if key in out or (key == "minutes" and "seconds" in out):
                    continue
                m = re.search(pat, text)
                if m:
                    out[key] = num(m.group(1) or m.group(2))
                    if take:
                        cl.take(m)
        if "minutes" in out:                            # 'a 2-minute camera move': seconds
            out["seconds"] = out.get("seconds") or out["minutes"] * 60.0
            out.pop("minutes")
        if "bars" in out and "seconds" in out:
            out.pop("seconds")
        return out

    def camera_words(self, cl: _Clause) -> None:
        """'export the camera move for blender', 'the camera keys as json': the camera's keys (camexport)."""
        m = cl.find(r"\bcam-?export\b|\b(?:camera|cam)(?:'s)?\s+(?:animation|anim|move(?:ment)?s?|motion|keys|keyframes|"
                    r"path|json|data)\b|\bcamera\s+(?:as|to)\s+(?:a\s+)?json\b")
        if m is None and getattr(cl, "target", None) in self.names_of(("camera",)):
            # the camera's own name was read already ('the camera animation' with an object called Camera)
            m = cl.find(r"\b(?:'s\s+)?(?:animation|anim|move(?:ment)?s?|motion|keys|keyframes|path|json)\b")
        if not m:
            return
        verb = cl.find(r"\b(?:export|save|send|give|write|ship|output|download|deliver|get)\b(?:\s+(?:me|it|them))?")
        if not (verb or cl.has(r"\bcam-?export\b|\bjson\b")):
            return
        cl.take(m)
        if verb:
            cl.take(verb)
        cl.take_all(r"\b(?:the|for|to|in|into|as|so|i|can|could|use|it|json|file|blender|camera|keys|a)\b")
        self.add("camexport", cl, stage=2)

    def file_words(self, cl: _Clause) -> None:
        """The words of a file-size request, so they are never read as a smaller model: a cap ('under 8 MB')
        goes to the shrink recipe, the rest asks for the smallest file."""
        n = cl.take_all(r"\b(?:(?:smaller|lighter|less|no (?:more|bigger|larger)) than|under|below|at most|max(?:imum)?|"
                        r"within|up to|limit(?:ed)? to|cap(?:ped)? (?:at|to)|fit (?:in|into|under))?\s*(?<![\w.])\d+"
                        r"(?:\.\d+)?\s*(?:kb|kib|mb|mib|gb|gib|megabytes?|megs?|kilobytes?|gigabytes?)\b")
        n += cl.take_all(FILE_SIZE_WORDS)
        physical = cl.has(r"\d\s*(?:%|x\b|times|m\b|cm|mm|metres?|meters?|ft|feet)|\b(?:scale|tall|wide|high|long|"
                          r"deep|thick|half the size|proportions?|triangles?|tris|polys?|polygons?|points|splats)\b")
        if n or self.cap or not physical:               # 'the file is too big, make it smaller': the file
            n += cl.take_all(r"\b(?:(?:way |much )?too (?:big|large|heavy)|smaller|lighter|tiny|shrink|"
                             r"compress(?:ed|ion)?)\b")
        if n:
            n += cl.take_all(r"\b(?:keep|get|make|size|it|is|the|file|files|small|than)\b")
        if n:
            self.export["asked"] = True
            if not self.cap and "smallest" not in self.export["formats"]:
                self.export["formats"].append("smallest")

    def world(self, cl: _Clause) -> None:
        if not cl.has(r"\b(?:background|backdrop|world|sky|bg)\b"):
            return
        c = self.colour_in(cl)
        if c:
            self.add("world", cl, color=c)
            cl.take_all(r"\b(?:on|with|in)?\s*(?:an?|the)?\s*(?:background|backdrop|world|sky|bg)\b")

    def gradient(self, cl: _Clause) -> None:
        if not cl.has(r"\b(?:gradient|fade|fading|ombre|ramp|from)\b"):
            return
        cols = self.colours(cl)
        if len(cols) < 2:
            return
        (c1, m1), (c2, m2) = cols[0], cols[1]
        axis = "z"
        if cl.has(r"\bleft to right|right to left|side to side|horizontal(?:ly)?\b"):
            axis = "x"
            if cl.has(r"\bright to left\b"):
                c1, c2 = c2, c1
        elif cl.has(r"\bfront to back|back to front\b"):
            axis = "y"
            if cl.has(r"\bback to front\b"):
                c1, c2 = c2, c1
        elif cl.has(r"\btop to bottom\b") or re.search(r"\b(?:top|above)\b", cl.low[:m2.start()]) and \
                not re.search(r"\bbottom\b", cl.low[:m2.start()]):
            c1, c2 = c2, c1
        args = {"c1": c1, "c2": c2, "axis": axis}
        if cl.has(r"\bradial(?:ly)?\b|\bfrom the cent(?:er|re)\b|\boutwards?\b"):
            args["mode"] = "radial"
        for m in sorted([m1, m2], key=lambda x: -x.start()):
            cl.take(m)
        cl.take_all(r"\b(?:gradient|fade|fading|ombre|ramp|from|to|into|left to right|right to left|side to side|"
                    r"horizontal(?:ly)?|front to back|back to front|top to bottom|bottom to top|at the (?:top|bottom)|"
                    r"radial(?:ly)?|outwards?|from the cent(?:er|re))\b")
        self.add("gradient", cl, **args)

    def material(self, cl: _Clause) -> None:
        pat = r"\b(" + "|".join(sorted((re.escape(k) for k in MATERIAL_WORDS), key=len, reverse=True)) + r")\b"
        found = [m for m in cl.finditer(pat)
                 if not (m.group(1) == "glow" and cl.has(r"\bglow(?:ing)? (?:in the dark|stick)\b"))]
        if not found:
            return
        # 'shiny chrome', 'glossy gold', 'polished metal': the look named (shiny only says it is not matte)
        named = [m for m in found if MATERIAL_WORDS[m.group(1)] != "glossy"]
        m = named[0] if named else found[0]
        preset = MATERIAL_WORDS[m.group(1)]
        for x in found:
            if x is not m and (MATERIAL_WORDS[x.group(1)] == "glossy" or MATERIAL_WORDS[x.group(1)] == preset):
                cl.take(x)
        cl.take(m)
        c = self.colour_in(cl, keep=True)
        if c == "gold" and preset in ("metal", "glossy"):
            preset, c = "gold", None
            self.colour_in(cl)
        elif c:
            self.colour_in(cl)
        args = {"preset": preset}
        if c:
            args["color"] = c
        cl.take_all(r"\b(?:look|finish|material|surface|like|made of|out of)\b")
        self.add("material", cl, **args)

    def color(self, cl: _Clause) -> None:
        c = self.colour_in(cl)
        if not c:
            return
        cl.take_all(r"\b(?:colou?r(?:ed)?|recolou?r|paint(?:ed)?|tint|turn|change)\b(?:\s+it)?(?:\s+to)?")
        self.add("color", cl, color=c)

    def decimate(self, cl: _Clause) -> None:
        verb = r"\b(?:decimate|reduce|simplify|optimi[sz]e|lighten|cut down|cut|lower|drop|trim|shrink)\b"
        has_poly = cl.has(r"\b" + POLY + r"\b")
        has_verb = cl.has(verb)
        lowpoly = cl.find(r"\blow[\s-]?poly(?:gon)?\b")
        pts = cl.find(r"(" + NUM + r")\s*" + _COUNT_SUFFIX + r"\s*(?:points?|dots|splats?)\b")
        if pts and not self.image and (has_verb or cl.has(r"\b(?:downsample|thin|keep|only|fewer|less)\b")):
            self.add("downsample", cl, amount=str(int(_count(pts.group(1), pts.group(2)))))
            cl.take(pts)
            cl.take_all(verb + r"|\b(?:downsample|thin(?: it)? out|keep|only|to|fewer|less)\b")
            return
        if lowpoly:
            m = cl.find(r"(" + NUM + r")\s*" + _COUNT_SUFFIX + r"\s*(?:" + POLY + r")?")
            args = {}
            if m and _count(m.group(1), m.group(2)) >= 4:
                args["tris"] = int(_count(m.group(1), m.group(2)))
                cl.take(m)
            cl.take(lowpoly)
            cl.take_all(r"\b(?:look|style|version)\b|" + POLY)
            self.add("lowpoly", cl, **args)
            return
        if not (has_poly or has_verb or cl.has(r"\b(?:fewer|less)\s+(?:" + POLY + r")|\blighter\b")):
            return
        if not has_poly and has_verb and not cl.has(r"\b(?:decimate|simplify|optimi[sz]e|lighten|reduce)\b"):
            return            # 'lower it 2 m', 'cut it at z 0' are not about triangles
        if not has_poly and not cl.has(r"\bdecimate\b") and (
                cl.has(r"\b(?:size|scale|dimensions?|tall|taller|wide|wider|height|width|bigger|smaller)\b") or
                re.search(r"\bfiles?\b", cl.orig.lower()) or self.file_talk):
            return            # 'reduce the size by 30%' is a scale; 'reduce the file size' the smallest export
        amount: Optional[str] = None
        m = cl.find(r"(" + NUM + r")\s*" + _COUNT_SUFFIX + r"\s*" + POLY + r"\b")
        if m:
            amount = str(int(round(_count(m.group(1), m.group(2)))))
            cl.take(m)
        if amount is None:
            m = cl.find(r"\b(?:poly ?count|triangle count|tri count|budget)\s*(?:of|to|=|:)?\s*(" + NUM + r")\s*"
                        + _COUNT_SUFFIX)
            if m:
                amount = str(int(round(_count(m.group(1), m.group(2)))))
                cl.take(m)
        if amount is None:
            m = cl.find(r"\b(?:by|down by)\s+(" + NUM + r")\s*(?:%|percent|per cent)|(" + NUM +
                        r")\s*(?:%|percent|per cent)\s+(?:fewer|less|smaller|lighter)")
            if m:
                p = num(m.group(1) or m.group(2))
                amount = fmt(max(0.0001, 1 - p / 100.0))
                cl.take(m)
        if amount is None:
            m = cl.find(r"(" + NUM + r")\s*(?:x|times)\s+(?:fewer|less|lighter|smaller)")
            if m and num(m.group(1)) > 0:
                amount = fmt(1.0 / num(m.group(1)))
                cl.take(m)
        if amount is None:
            m = cl.find(r"(" + NUM + r")\s*(?:%|percent|per cent)")
            if m:
                amount = fmt(num(m.group(1)) / 100.0)
                cl.take(m)
        if amount is None:
            fr = "|".join(sorted((re.escape(k) for k in FRACTIONS), key=len, reverse=True))
            m = cl.find(r"\b(" + fr + r")\b")
            if m:
                amount = fmt(FRACTIONS[m.group(1)])
                cl.take(m)
        if amount is None:
            m = cl.find(r"\b(?:to|down to|at|=)\s*(" + NUM + r")\s*" + _COUNT_SUFFIX + r"(?![\w.])")
            if m is None and has_verb:
                m = cl.find(r"(?<![\w.])(" + NUM + r")\s*" + _COUNT_SUFFIX + r"(?![\w.])")
            if m:
                v = _count(m.group(1), m.group(2))
                if 0 < v <= 1:
                    amount = fmt(v)
                elif v > 1:
                    amount = str(int(round(v)))
                cl.take(m)
        if amount is None:
            if not (has_verb or cl.has(r"\b(?:fewer|less)\b|\blighter\b")):
                return
            amount = "0.5"
        extra: Dict[str, Any] = {"poly": True} if has_poly else {}
        each = cl.find(r"\b(?:each|every|per)\s+(?:object|model|mesh|one|part|piece|item|thing)s?\b|\beach\b|"
                       r"\bapiece\b")
        if each:                                       # '5000 triangles per object': that count for each (K32)
            if re.fullmatch(r"\d+", amount):         # (a share is each object's own anyway)
                extra["each"] = True
            cl.take(each)
        cl.take_all(verb + r"|\b(?:fewer|less|lighter|triangles?|tris|polys?|polygons?|faces?|poly ?count|"
                    r"to|by|keep|only|of)\b")
        self.add("decimate", cl, amount=amount, **extra)

    def points_ops(self, cl: _Clause) -> None:
        said = cl.orig.lower()
        pointy = re.search(r"\b(?:points?|dots?|splats?|particles?|point cloud|gaussians)\b", said) and not self.image
        if pointy:
            m = cl.find(r"(" + NUM + r")\s*" + _UNIT_RE + r"\b(?!\s*(?:tall|high|wide|long|deep|across|big))")
            if m and _length(m.group(1), m.group(2)) < 0.1 and not cl.has(r"\b(?:move|raise|lift|lower|up|down|left|"
                                                                           r"right|crop|voxel|downsample)\b"):
                self.add("pointsize", cl, size=_length(m.group(1), m.group(2)))
                cl.take(m)
                cl.take_all(r"\b(?:size|big|bigger|smaller|radius|make|set|points?|dots?|splats?)\b")
                return
            m = cl.find(r"(" + NUM + r")\s*(?:%|percent)")
            if m and cl.has(r"\b(?:keep|only|reduce|fewer|less|thin|downsample|cut|decimate|drop|lose)\b"):
                p = num(m.group(1))
                if cl.has(r"\b(?:by|fewer|less|drop|lose|cut)\b") and not cl.has(r"\b(?:keep|only)\b"):
                    p = 100.0 - p
                self.add("downsample", cl, amount=fmt(max(0.01, min(100.0, p))) + "%")
                cl.take(m)
                cl.take_all(r"\b(?:keep|only|reduce|fewer|less|thin|downsample|cut|decimate|drop|lose|by|of)\b")
                return
            m = cl.find(r"\bclean(?:\s+(?:it\s+|them\s+)?up)?\b|\btidy(?: up)?\b")
            if m:
                cl.take(m)
                self.add("denoise", cl)
                return
        m = cl.find(r"\bdenoise\b|\b(?:remove|delete|drop|get rid of|clean out|kill)\s+(?:the |any |all (?:the )?|those |"
                    r"these )?(?:(?:stray|outlier|floating|loose|noisy|noise|lonely|flying|random|isolated|bad|extra|"
                    r"scattered|lost)\s+){1,3}(?:points|dots|bits|specks|splats|particles)\b|"
                    r"\bclean(?: up)? (?:the )?(?:points|point cloud|splats)\b|\boutliers\b|"
                    r"\b(?:stray|floating|flying) (?:\w+ )?(?:points|dots|bits|specks|splats|particles)\b|\bfloaters\b")
        if m:
            cl.take(m)
            args = {}
            if cl.has(r"\b(?:gently|a bit|lightly)\b"):
                args["strength"] = 0.5
            elif cl.has(r"\b(?:hard|strongly|aggressive(?:ly)?|a lot)\b"):
                args["strength"] = 2.0
            self.add("denoise", cl, **args)
            return
        m = cl.find(r"\b(?:point|dot|splat)\s*size\s*(?:of|to|=)?\s*(" + NUM + r")\s*" + _UNIT_RE + r"\b|(" + NUM +
                    r")\s*" + _UNIT_RE + r"\s+(?:points|dots)\b")
        if m:
            n, u = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
            self.add("pointsize", cl, size=_length(n, u))
            cl.take(m)
            return
        said = cl.orig.lower()
        m = cl.find(r"\bpoints?[\s-]to[\s-]mesh\b|\btiny triangles\b")
        if m is None and re.search(r"\b(?:points|dots|point cloud|splats)\b", said):
            m = cl.find(r"\b(?:turn|make|convert)\b.*?\b(?:into|to)\s+(?:a\s+)?(?:mesh|triangles|faces|surface)\b")
        if m:
            cl.take(m)
            self.add("points-to-mesh", cl)
            return
        m = cl.find(r"\bto[\s-]points\b")
        if m is None and re.search(r"\b(?:splats|mesh|gaussians)\b", said):
            m = cl.find(r"\b(?:turn|make|convert)\b.*?\b(?:into|to)\s+(?:a\s+)?(?:point cloud|points|dots)\b")
        if m:
            cl.take(m)
            self.add("to-points", cl)
            return
        m = cl.find(r"\bdownsample\b|\bthin(?: it| them)? out\b")
        if m:
            cl.take(m)
            amount = None
            mm = cl.find(r"(" + NUM + r")\s*" + _UNIT_RE + r"\b")
            if mm:
                amount = fmt(_length(mm.group(1), mm.group(2))) + "m"
            else:
                mm = cl.find(r"(" + NUM + r")\s*(?:%|percent)")
                if mm:
                    amount = fmt(num(mm.group(1))) + "%"
                else:
                    mm = cl.find(r"(" + NUM + r")\s*" + _COUNT_SUFFIX + r"\b")
                    if mm:
                        amount = str(int(_count(mm.group(1), mm.group(2))))
            if mm:
                cl.take(mm)
            self.add("downsample", cl, amount=amount or "50%")

    def move(self, cl: _Clause) -> None:
        verbs = r"\b(?:move|shift|raise|lift|lower|push|slide|nudge|put|place|translate|drop)\b"
        if not cl.has(verbs):
            return
        m = cl.find(r"\b(?:to|at)\s*\(?(" + _SNUM + r")\s*,\s*(" + _SNUM + r")\s*,\s*(" + _SNUM + r")\)?")
        if m:
            self.add("move", cl, to=tuple(num(m.group(i)) for i in (1, 2, 3)))
            cl.take(m)
            cl.take_all(verbs)
            return
        m = cl.find(r"(?:\bby\s*)?\(?(" + _SNUM + r")\s*,\s*(" + _SNUM + r")\s*,\s*(" + _SNUM + r")\)?")
        if m:
            self.add("move", cl, offset=tuple(num(m.group(i)) for i in (1, 2, 3)))
            cl.take(m)
            cl.take_all(verbs)
            return
        vec = [0.0, 0.0, 0.0]
        found = False
        dirs = "|".join(sorted(DIRECTIONS, key=len, reverse=True))
        for mm in reversed(cl.finditer(r"(?:(" + NUM + r")\s*" + _UNIT_RE + r"\s+(?:to the\s+)?(" + dirs + r")\b)|"
                                       r"(?:\b(" + dirs + r")\s+(?:by\s+)?(" + NUM + r")\s*" + _UNIT_RE + r"\b)")):
            if mm.group(1):
                d, n, u = mm.group(3), mm.group(1), mm.group(2)
            else:
                d, n, u = mm.group(4), mm.group(5), mm.group(6)
            v = _length(n, u)
            for i in range(3):
                vec[i] += DIRECTIONS[d][i] * v
            found = True
            cl.take(mm)
        if not found:
            mm = cl.find(r"\b(raise|lift|lower|drop)\b(?:\s+it)?\s+(?:by\s+)?(" + NUM + r")\s*" + _UNIT_RE)
            if mm:
                v = _length(mm.group(2), mm.group(3))
                vec[2] += v if mm.group(1) in ("raise", "lift") else -v
                found = True
                cl.take(mm)
        if found:
            self.add("move", cl, offset=tuple(vec))
            cl.take_all(verbs)

    def mesh_ops(self, cl: _Clause) -> None:
        m = cl.find(r"\b(?:flip|invert|reverse)(?:\s+the)?\s+normals\b|\b(?:turn|make|flip)\s+(?:it\s+|them\s+)?"
                    r"inside[\s-]out\b")
        if m:
            cl.take(m); self.add("normals", cl, mode="flip"); return
        m = cl.find(r"\b(?:recalc(?:ulate)?|fix|correct|repair)(?:\s+the)?\s+normals\b|\binside[\s-]out\b|"
                    r"\bnormals? (?:are |is |point |points )?(?:inverted|flipped|backwards|reversed|wrong|inwards?)\b")
        if m:                                           # 'it is inside out': normals made consistent and outward
            cl.take(m); self.add("normals", cl, mode="recalc"); return
        m = cl.find(r"\b(?:repair|mend|heal)(?:ed)?\b|\bfix(?:ed)?\b(?!\s+(?:the\s+|its\s+|it'?s\s+)?(?:up\b|"
                    r"[+-]?[xyz][\s-]?up|axis|orientation|rotation|facing|front|direction|normals?|scale|size|colou?r|"
                    r"position|height|width|material|texture|text|name|camera|lights?|holes?))|\b(?:is|it's|are|looks|"
                    r"seems|got)\s+(?:all\s+|really\s+|totally\s+)?(?:broken|corrupt(?:ed)?|messed up|damaged|"
                    r"glitch(?:y|ed))\b|\bbroken (?:mesh|model|geometry|file|object|stl|obj|glb)\b|\bbroken\b")
        if m:
            strong = not re.match(r"fix", m.group(0)) or bool(getattr(cl, "file_target", None)) or \
                cl.has(r"\bfix\s+(?:the\s+)?(?:broken\s+|bad\s+)?(?:mesh|model|geometry|file|object)\b") or \
                PH_OPEN + "f" in cl.orig or bool(re.search(r"\bbroken\b", self.raw.lower()))
            cl.take(m)
            cl.take_all(r"\b(?:the|mesh|model|geometry|file|object|it|this|that|everything|thing)\b")
            self.add("fix", cl, weak=not strong)
            return
        m = cl.find(r"\bflat[\s-]shad(?:ing|ed)\b|\bshade(?:d)? flat\b|\bfaceted\b")
        if m:
            cl.take(m); self.add("normals", cl, mode="flat"); return
        m = cl.find(r"\bsmooth[\s-]shad(?:ing|ed)\b|\bshade(?:d)? smooth\b")
        if m:
            cl.take(m); self.add("normals", cl, mode="smooth"); return
        m = cl.find(r"\bsubdivi(?:de|sion|ded)\b|\bmore (?:detail|triangles|polygons|polys|resolution)\b|"
                    r"\bhigher (?:res|resolution|poly)\b")
        if m:
            cl.take(m)
            args: Dict[str, Any] = {}
            mm = cl.find(r"(\d)\s*(?:times|levels?|x)\b|\b(once|twice|thrice)\b")
            if mm:
                n = int(mm.group(1)) if mm.group(1) else {"once": 1, "twice": 2, "thrice": 3}[mm.group(2)]
                args["levels"] = max(1, min(4, n))
                cl.take(mm)
            if cl.has(r"\b(?:smooth(?:ly)?|round(?:ed)?|soft(?:er)?)\b"):
                args["smooth"] = True
                cl.take_all(r"\b(?:smooth(?:ly)?|round(?:ed)?|soft(?:er)?)\b")
            self.add("subdivide", cl, **args)
            return
        m = cl.find(r"\bsmooth(?:en|er)?\b(?:\s+(?:it|the surface|out))?")
        if m and not cl.has(r"\bsmooth (?:gradient|fade)\b"):
            cl.take(m)
            args = {}
            mm = cl.find(r"(\d+)\s*(?:times|passes|iterations)\b|\b(once|twice|thrice)\b")
            if mm:
                n = int(mm.group(1)) if mm.group(1) else {"once": 1, "twice": 2, "thrice": 3}[mm.group(2)]
                args["iterations"] = max(1, min(100, n))
                cl.take(mm)
            elif cl.has(r"\b(?:a lot|very|really|strongly)\b"):
                args["iterations"] = 30
            elif cl.has(r"\b(?:a bit|slightly|a little|lightly|gently)\b"):
                args["iterations"] = 3
            self.add("smooth", cl, **args)
            return
        m = cl.find(r"\b(?:fill|close|patch|plug|seal)(?:\s+(?:in|up))?\s+(?:the\s+|a\s+|any\s+|its\s+|that\s+|this\s+|"
                    r"all\s+(?:the\s+)?|both\s+)?(?:\w+\s+)?holes?\b|\bwatertight\b|\b(?:has|have|with|got)\s+"
                    r"(?:a\s+|an?\s+\w+\s+|some\s+|two\s+|\d+\s+|big\s+|small\s+)?holes?\b|\bholes? in (?:it|the \w+)\b")
        if m:
            cl.take(m); self.add("fill-holes", cl); return
        m = cl.find(r"\bmerge (?:by distance|vertices|verts|doubles|duplicates|points)\b|\bweld\b|\bremove doubles\b")
        if m:
            cl.take(m); self.add("merge", cl); return
        m = cl.find(r"\b(?:join|combine)\b|\bmerge (?:them|everything|all|the objects)\b|\binto (?:one|1) (?:object|mesh)\b")
        if m:
            cl.take(m); self.add("join", cl, target="all"); return
        m = cl.find(r"\bseparate\b|\bsplit (?:it )?(?:into|in) (?:parts|pieces)\b|\bloose parts\b")
        if m:
            cl.take(m); self.add("separate", cl); return
        m = cl.find(r"\bclean(?:\s+(?:it\s+)?up)?\b|\btidy(?: up)?\b|\b(?:fix|repair) (?:the )?(?:mesh|geometry)\b|"
                    r"\bremove (?:bad|broken|degenerate) faces\b")
        if m:
            cl.take(m); self.add("clean", cl); return
        m = cl.find(r"\bflip(?:\s+it)?\s+(horizontally|vertically|left to right|upside down)\b")
        if m and m.group(1) != "upside down":
            cl.take(m)
            self.add("mirror", cl, axis="z" if m.group(1) == "vertically" else "x", copy=False)
            return
        m = cl.find(r"\bmirror(?:ed)?\b(?:\s+(?:it|a copy))?")
        if m:
            cl.take(m)
            axis = "x"
            mm = cl.find(r"\b(?:on|along|across|over|in|around)?\s*(?:the\s+)?\b([xyz])\b(?:[\s-]?axis)?")
            if mm:
                axis = mm.group(1)
                cl.take(mm)
            self.add("mirror", cl, axis=axis, copy=not cl.has(r"\b(?:in place|no copy|without (?:a )?copy)\b"))
            cl.take_all(r"\b(?:in place|no copy|without (?:a )?copy)\b")
            return
        m = cl.find(r"\b(?:solidify|thicken|wall thickness)\b|\bgive (?:it )?(?:a )?thickness\b|\bmake (?:it )?thicker\b")
        if m:
            cl.take(m)
            mm = cl.find(r"(" + NUM + r")\s*" + _UNIT_RE + r"\b")
            t = _length(mm.group(1), mm.group(2)) if mm else 0.02
            if mm:
                cl.take(mm)
            cl.take_all(r"\b(?:thick|walls?|of)\b")
            self.add("solidify", cl, thickness=t)
            return
        m = cl.find(r"\bnoise\b|\bbumpy\b|\bbumps\b|\brough(?:en)? (?:it|the surface)\b|\bdisplace\b|\bjitter\b")
        if m:
            cl.take(m)
            cl.take_all(r"\b(?:add|give it|put)\b")
            args = {}
            mm = cl.find(r"(" + NUM + r")\s*" + _UNIT_RE + r"\b")
            if mm:
                args["strength"] = _length(mm.group(1), mm.group(2))
                cl.take(mm)
            self.add("noise", cl, **args)
            return
        m = cl.find(r"\b(?:duplicate|copy|clone)\b")
        if m:
            cl.take(m)
            args = {}
            mm = cl.find(r"(" + NUM + r")\s*" + _UNIT_RE + r"\s+(?:to the\s+)?(" + "|".join(DIRECTIONS) + r")\b")
            if mm:
                v = _length(mm.group(1), mm.group(2))
                args["offset"] = tuple(DIRECTIONS[mm.group(3)][i] * v for i in range(3))
                cl.take(mm)
            self.add("duplicate", cl, **args)
            return
        m = cl.find(r"\brename\b\s*(?:it\s+)?(?:to|as)?\s*([a-z0-9_][a-z0-9_-]*)\s*$")
        if m:
            new = self.restore(cl.orig)[m.start(1):m.end(1)] if len(cl.orig) == len(cl.low) else m.group(1)
            cl.take(m)
            self.add("rename", cl, name=new)
            return
        m = cl.find(r"\b(?:delete|remove|get rid of|erase)\b")
        if m and self.mention_target_word(cl):
            cl.take(m)
            self.add("delete", cl)
            return
        m = cl.find(r"\b(?:unhide|show)\b")
        if m and self.mention_target_word(cl) and not cl.has(r"\b(?:sides|angles|views?|preview|render)\b"):
            cl.take(m); self.add("show", cl); return
        m = cl.find(r"\bhide\b")
        if m and self.mention_target_word(cl):
            cl.take(m); self.add("hide", cl); return

    def mention_target_word(self, cl: _Clause) -> bool:
        """delete/hide/show only act on a named object (never on 'it' by surprise)."""
        names = [n.lower() for n, _, _ in self.objects]
        o = cl.orig.lower()
        return any(re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(n), o) for n in names) or \
            bool(re.search(r"\b(?:everything|all)\b", o))

    def rotate(self, cl: _Clause) -> None:
        if self.facing(cl):
            return
        m = cl.find(r"\b(?:its|it's|it is|was|is)?\s*([+-]?[xyz])[\s-]up\b")
        if m:
            cl.take(m)
            cl.take_all(r"\b(?:fix|correct|the|up|axis|model|file|made|exported|from)\b")
            self.add("upaxis", cl, axis=m.group(1).replace("+", ""))
            return
        # lying on its face (front down) is a file made Z-up read as Y-up: its head points to -y, so -y stands it up
        # facing the camera; on its back (or just 'upright') is the usual Y-up file: y. One upaxis per model.
        face_down = re.search(r"\b(?:(?:lying|lies|lay|laid|fell|fallen|landed|came in|is)\s+)?on (?:its|his|her|"
                              r"their|the) (?:face|front|belly|stomach|nose)\b|\bface[\s-]?down\b",
                              self.raw.lower())
        m = cl.find(r"\b(?:stand(?:s)? (?:it )?up(?:right)?|upright|lying (?:down|on its back|flat)|lies (?:down|flat)|"
                    r"on its back)\b")
        if m is None and face_down and cl.has(r"\bon (?:its|his|her|their|the) (?:face|front|belly|stomach|nose)\b|"
                                               r"\bface[\s-]?down\b"):
            m = cl.find(r"\b(?:(?:lying|lies|lay|laid|fell|fallen|landed|came in|is)\s+)?on (?:its|his|her|their|the) "
                        r"(?:face|front|belly|stomach|nose)\b|\bface[\s-]?down\b")
        if m and not cl.has(r"\b(?:floor|ground)\b"):
            cl.take(m)
            cl.take_all(r"\b(?:came in|lying|lies|fell|fallen|landed|on (?:its|his|her|their|the) (?:face|front|belly|"
                        r"stomach|nose)|face[\s-]?down)\b")
            if face_down:
                self.add("upaxis", cl, axis="-y")
                self.note("upaxis -y: lying on its face, a file made Z-up stands up facing the camera; if it stands "
                          "on its head now: upaxis -z")
            else:
                self.add("upaxis", cl, axis="y")
                self.note("upaxis y assumes the file was made Y-up (the usual case); if it stands on its head now: "
                          "upaxis -z")
            return
        dir_words = {"right": "x", "left": "-x", "back": "y", "away": "y", "front": "-y", "camera": "-y", "up": "z",
                     "down": "-z"}
        m = cl.find(r"\b(?:faces|facing|front (?:is|points|faces|looks)|looks)\s+(?:to(?:wards?)?\s+|at\s+|along\s+)?"
                    r"(?:the\s+)?([+-]?\s?[xyz])\b|\b(?:faces|facing|front (?:is|points|faces|looks))\s+"
                    r"(?:to(?:wards?)?\s+(?:the\s+)?)?(right|left|back|away|up|down)\b")
        if m:
            ax = (m.group(1) or dir_words[m.group(2)]).replace(" ", "").replace("+", "")
            cl.take(m)
            cl.take_all(r"\b(?:now|currently|but|should|face|the camera|front|it)\b")
            self.add("face", cl, axis=ax)
            return
        verb = cl.find(r"\b(?:rotate|rotated|rotating|turn|turned|spin|spun|tilt|tilted|twist|roll|flip|flipped)\b|"
                       r"\b(?:put|lay|place|set)\b(?=.*\b(?:on its side|sideways)\b)")
        if verb is None:
            return
        if cl.has(r"\b(?:turn|turned|flip)\b") and not cl.has(r"\b(?:rotate|spin|tilt|twist|roll)\b"):
            if cl.has(r"\binto\b|\bturn (?:it |this )?(?:to|into) (?:a|an)\b") or self.colour_in(cl, keep=True):
                return
        deg = None
        m = cl.find(r"(" + _SNUM + r")\s*(?:degrees?|degs?|deg)\b")
        if m:
            deg = num(m.group(1))
            cl.take(m)
        if deg is None:
            m = cl.find(r"\b(quarter|half|full|three[\s-]quarters?)(?:\s+a)?\s+(?:a\s+)?turn\b")
            if m:
                deg = {"quarter": 90.0, "half": 180.0, "full": 360.0}.get(m.group(1), 270.0)
                cl.take(m)
        axis = None
        m = cl.find(r"\b([xyz])[\s-]?axis\b|\b(?:around|about|on|along|over|in)\s+(?:the\s+)?([xyz])\b(?:[\s-]?axis\b)?|"
                    r"\b(vertical(?:ly)?|horizontal(?:ly)?)(?:\s+axis)?\b")
        if m:
            if m.group(1) or m.group(2):
                axis = m.group(1) or m.group(2)
            else:
                axis = "z" if m.group(3).startswith("vertical") else "x"
            cl.take(m)
        if deg is None:
            m = cl.find(r"(?<![\w.])(" + _SNUM + r")(?![\w.%])")
            if m and abs(num(m.group(1))) <= 720:
                deg = num(m.group(1))
                cl.take(m)
        if axis is None:
            m = cl.find(r"(?<![\w-])([xyz])(?![\w-])")
            if m:
                axis = m.group(1)
                cl.take(m)
        side = None
        m = cl.find(r"\bon its side\b|\bsideways\b")
        if m:
            side = True
            cl.take(m)
            axis = axis or "y"
            deg = 90.0 if deg is None else deg
        m = cl.find(r"\b(counter[\s-]?clockwise|anti[\s-]?clockwise|ccw|clockwise|cw)\b")
        sign = 1.0
        if m:
            if m.group(1) in ("clockwise", "cw"):
                sign = -1.0
            cl.take(m)
        m = cl.find(r"\b(?:to the\s+)?(left|right)\b")
        if m and axis in (None, "z"):
            sign = 1.0 if m.group(1) == "left" else -1.0
            cl.take(m)
        if cl.has(r"\baround\b") and deg is None and axis is None and not side:
            deg = 180.0
        if deg is None and axis is None and sign == 1.0 and not cl.has(r"\b(?:rotate|spin|tilt|twist|roll)\b"):
            return
        cl.take(verb)
        cl.take_all(r"\b(?:rotate|turn|spin|tilt|twist|roll|flip|it|by|around|about|degrees?)\b")
        self.add("rotate", cl, axis=axis or "z", degrees=sign * (90.0 if deg is None else deg))

    def facing(self, cl: _Clause) -> bool:
        """Which way the model faces or stands: 'it is upside down', 'the right way up', 'make it face the
        camera', 'it faces backwards', 'it is turned sideways', 'make it face left'. True when one was read."""
        verbs = r"\b(?:turn|turned|flip|flipped|rotate|put|set|make|get|have|bring|it|back|again|so|that|should|now)\b"
        m = cl.find(r"\b(?:the\s+)?(?:right|correct|proper|normal)\s+(?:way|side)\s+(?:up|round|around)\b|"
                    r"\bright[\s-]side[\s-]up\b|\b(?:back\s+)?upright\s+again\b|\bback\s+upright\b")
        if m:
            cl.take(m)
            cl.take_all(verbs)
            self.add("flip", cl, fix=True)
            return True
        m = cl.find(r"\bupside[\s-]down\b")
        if m:
            fix = re.search(r"\b(?:is|it's|are|was|were|looks?|seems?|got|ended up|came out|comes? in|imported|"
                            r"opened|loaded|shows?|appears?|still)\b[\w\s]*$", cl.low[:m.start()]) is not None
            cl.take(m)
            cl.take_all(verbs)
            self.add("flip", cl, fix=fix)
            return True
        m = cl.find(r"\b(?:fac(?:e|es|ing)|look(?:s|ing)?\s+(?:at|to(?:wards?)?)|point(?:s|ing|ed)?\s+(?:at|to(?:wards?)?)|"
                    r"turn(?:ed)?\s+(?:it\s+|them\s+)?(?:back\s+)?(?:to(?:wards?)?|round to|around to)|toward(?:s)?)\s+"
                    r"(?:the\s+)?(?:camera|cam|front|viewer|audience|screen|me|us|forwards?|viewers)\b")
        if m:                                           # its own front back to -Y (the core reads which way it faces)
            cl.take(m)
            cl.take_all(verbs + r"|\b(?:the|face|camera|again)\b")
            self.add("face", cl, axis="auto")
            return True
        m = cl.find(r"\b(?:fac(?:es|ing)|looks?|looking|points?|pointing|turned)\s+(?:the\s+)?(?:backwards?|the wrong way|"
                    r"wrong way|away(?:\s+from\s+(?:the\s+)?(?:camera|viewer|me|us))?|the other way|to the back)\b|"
                    r"\b(?:is|it's|are|was)\s+(?:facing\s+)?backwards?\b|\bthe wrong way round\b")
        if m and not re.search(r"\b(?:make|have|get|let)\s+(?:it\s+|them\s+)?$", cl.low[:m.start()]):
            cl.take(m)                                  # its front points +Y now: turn it round
            cl.take_all(verbs)
            self.add("face", cl, axis="y")
            return True
        m = cl.find(r"\b(?:is|it's|are|was|looks|seems|got|ended up)\s+(?:turned\s+|rotated\s+|facing\s+)?sideways\b|"
                    r"\b(?:turned|rotated|facing|faces)\s+sideways\b|\bside[\s-]on\b|\bedge[\s-]on\b")
        if m:                                           # turned edge-on: its own front back to the camera
            cl.take(m)
            cl.take_all(verbs)
            self.add("face", cl, axis="auto")
            return True
        m = cl.find(r"\b(?:make|have|get|let|turn|rotate|spin)\s+(?:it\s+|them\s+)?(?:to\s+)?(?:face|look|point)\s+"
                    r"(?:to(?:wards?)?\s+)?(?:the\s+)?(left|right|back(?:wards?)?|away|front)\b")
        if m:                                           # 'make it face left': its front to that side
            d = {"left": (-1.0, 0.0), "right": (1.0, 0.0), "front": (0.0, -1.0)}.get(m.group(1), (0.0, 1.0))
            cl.take(m)
            cl.take_all(verbs)
            if m.group(1) == "front":
                self.add("face", cl, axis="auto")
            else:
                self.add("aim", cl, dir=d)
            return True
        return False

    def size(self, cl: _Clause) -> None:
        dims = {"tall": "height", "high": "height", "height": "height", "wide": "width", "width": "width",
                "across": "longest", "deep": "depth", "depth": "depth", "thick": "depth", "long": "longest",
                "length": "longest", "big": "longest", "large": "longest", "longest": "longest", "size": "longest"}
        dimw = "|".join(dims)
        # the letters of 3D text made in this request: '3D letters, 5 cm thick' is the extrusion, not a fit
        m = cl.find(r"(" + NUM + r")\s*" + _UNIT_RE + r"\s*(?:thick|deep|in depth)\b|\b(?:thickness|depth|extrusion)\s*"
                    r"(?:of|to|=|:|is)?\s*(" + NUM + r")\s*" + _UNIT_RE + r"\b")
        text = self.made_text(cl)
        if m and text is not None:
            n, u = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
            text.args["depth"] = _length(n, u)
            cl.take(m)
            cl.take_all(r"\b(?:make|it|them|the|letters|text|so|that|its|is|are|with|and)\b")
            return
        m = cl.find(r"(" + NUM + r")\s*" + _UNIT_RE + r"\s*(?:in\s+)?(" + dimw + r")\b")
        if m is None:
            m2 = cl.find(r"\b(" + dimw + r")\s*(?:side)?\s*(?:of|to|=|:|is|at)?\s*(" + NUM + r")\s*" + _UNIT_RE + r"\b")
            if m2:
                self.add("fit", cl, size=_length(m2.group(2), m2.group(3)), axis=dims[m2.group(1)])
                cl.take(m2)
                cl.take_all(r"\b(?:make|resize|scale|fit|it|to|so|that|its|is)\b")
                return
        if m:
            self.add("fit", cl, size=_length(m.group(1), m.group(2)), axis=dims[m.group(3)])
            cl.take(m)
            cl.take_all(r"\b(?:make|resize|scale|fit|it|to|so|that|its|is)\b")
            return
        # stretch along one axis
        m = cl.find(r"\b(?:stretch|squash|squeeze|scale)\b.*?\b(?:along|on|in)\s+(?:the\s+)?([xyz])\b(?:[\s-]?axis)?"
                    r"(?:\s+by)?\s+(" + NUM + r")\s*(%|x|times)?")
        if m:
            f = num(m.group(2)) / (100.0 if m.group(3) == "%" else 1.0)
            v = [1.0, 1.0, 1.0]
            v["xyz".index(m.group(1))] = f
            self.add("scale", cl, factor=tuple(v))
            cl.take(m)
            return
        m = cl.find(r"(" + NUM + r")\s*" + _UNIT_RE + r"\b(?!\s*" + _COUNT_NOUNS + r")")
        if m and not cl.has(r"\b(?:move|raise|lift|lower|solidify|thick|noise|point size|offset)\b"):
            self.add("fit", cl, size=_length(m.group(1), m.group(2)), axis="longest")
            cl.take(m)
            cl.take_all(r"\b(?:make|resize|scale|fit|it|to|so|that|its|is|in size|size|big|long)\b")
            return
        if self.stretch(cl):
            return
        f = None
        bigger = r"(?:bigger|larger)"
        m = cl.find(r"\b(?:twice|double|2x|two times)\s+(?:as\s+)?(?:big|large|the size|" + bigger +
                    r"|as big)\b|\bdouble (?:it|the size|its size)\b|\bdouble\b")
        if m:
            f = 2.0
        if f is None:
            m = cl.find(r"\b(?:triple|three times)\s*(?:as big|the size|bigger|larger|it)?\b")
            if m:
                f = 3.0
        if f is None:
            m = cl.find(r"\bhalf\s+(?:as\s+)?(?:big|large|the size|its size|size)\b|"
                        r"\bhalve (?:it|the size)\b|\bhalf (?:as big)\b")
            if m:
                f = 0.5
        if f is None:
            m = cl.find(r"(" + NUM + r")\s*(?:x|times)\s+(" + bigger + r"|as big|as large|smaller)\b")
            if m:
                f = 1.0 / max(num(m.group(1)), 1e-9) if m.group(2) == "smaller" else num(m.group(1))
        if f is None:
            m = cl.find(r"(" + NUM + r")\s*(?:%|percent)\s+(" + bigger + r"|smaller)\b")
            if m:
                p = num(m.group(1)) / 100.0
                f = max(0.01, 1 - p) if m.group(2) == "smaller" else 1 + p
        if f is None:
            # grow/shrink by a share: 'grow it by 20%' is 1.2, 'shrink it by 20%' 0.8, 'scale it down by 2' 0.5;
            # to a share: 'shrink it to 50%' 0.5, 'shrink the chair to 75% of its size' 0.75 (any word for
            # the object); scale/resize by a share is that share: 'scale it by 150%'
            m = cl.find(r"\b(scale|resize|size|grow|enlarge|increase|expand|shrink|reduce|decrease|lower)\b"
                        r"(?:\s+(?:it|its|them|this|that)(?:\s+size)?|\s+(?:the|my|your|this|that|its|their)\s+[a-z][\w-]*"
                        r"(?:\s+size)?)?(?:\s+(up|down))?\s*(by|to)?\s*(" + NUM
                        + r"|half|a half|a third|a quarter)\s*(%|percent|x|times)?(?![\w.])")
            if m and (m.group(1) not in ("reduce", "decrease", "lower") or cl.has(r"\bsize\b|\bscale\b")):
                verb, way, rel, unit = m.group(1), m.group(2), m.group(3), m.group(5)
                n = FRACTIONS[m.group(4)] if m.group(4) in FRACTIONS else num(m.group(4))
                down = verb in ("shrink", "reduce", "decrease", "lower") or way == "down"
                up = verb in ("grow", "enlarge", "increase", "expand") or way == "up"
                if unit in ("%", "percent"):
                    p = n / 100.0
                    f = (max(0.01, 1 - p) if down else 1 + p) if rel == "by" and (down or up) else p
                elif m.group(4) in FRACTIONS:
                    f = (n if rel == "to" else max(0.01, 1 - n)) if down else (n if rel == "to" else 1 + n)
                else:
                    f = 1.0 / max(n, 1e-9) if down and n > 1 else n
                cl.take_all(r"\bof (?:its|the|their) (?:current |original |full |whole )?size\b")
        if f is None:
            m = cl.find(r"\b(?:a (?:bit|little) |slightly )?(smaller|tinier|bigger|larger)\b|"
                        r"\b(shrink|grow|enlarge)(?:\s+it)?(?:\s+(?:a bit|a little|slightly))?\b")
            if m and not re.search(r"\bfiles?\b", cl.orig.lower()) and not self.file_talk and \
                    not cl.has(r"\b(?:move|raise|lift|lower|push|shift|slide|put|place)\b"):   # 'raise it higher'
                word = m.group(1) or m.group(2)
                small = word in ("smaller", "tinier", "shrink")
                bit = bool(re.search(r"\b(?:a bit|a little|slightly)\b", m.group(0)))
                f = (0.8 if bit else 0.5) if small else (1.25 if bit else 1.5)
        if f is None:
            return
        cl.take(m)
        cl.take_all(r"\b(?:make|scale|resize|it|to|by|a bit|a little|as|the size|its size|size|up|down|shrink|grow|"
                    r"enlarge|increase|decrease|expand)\b")
        it = self.add("scale", cl, factor=f)
        if getattr(cl, "elements", False):              # 'the splats look too big; make them smaller': each splat
            it.args["elements"] = True

    def stretch(self, cl: _Clause) -> bool:
        """A share of one size: 'twice as wide', '2x wider', '50% taller', 'double the width', 'a bit wider' ->
        scale along that axis only (x wide, y deep, z tall; long: the longer of x and y). 'keep the proportions'
        (or evenly) scales all three. True when one was read."""
        grow = {"wider": "width", "broader": "width", "taller": "height", "higher": "height", "longer": "length",
                "deeper": "depth", "thicker": "depth"}
        cut = {"narrower": "width", "shorter": "height", "flatter": "height", "thinner": "depth",
               "shallower": "depth"}
        base = {"wide": "width", "broad": "width", "width": "width", "tall": "height", "high": "height",
                "height": "height", "long": "length", "length": "length", "deep": "depth", "depth": "depth",
                "thick": "depth", "thickness": "depth"}
        times = r"(twice|double|2x|two times|triple|three times|half|(?:" + NUM + r")\s*(?:x|times))"
        f, dim, m = None, None, None
        m = cl.find(r"\b" + times + r"\s+(?:as\s+)?(wide|broad|tall|high|long|deep|thick)\b|\b(double|triple|halve|half)\s+"
                    r"(?:the\s+|its\s+|their\s+)?(width|height|length|depth|thickness)\b")
        if m:
            word = (m.group(1) or m.group(3)).strip()
            dim = base[m.group(2) or m.group(4)]
            nm = re.match(r"(" + NUM + r")", word)
            f = {"twice": 2.0, "double": 2.0, "2x": 2.0, "two times": 2.0, "triple": 3.0, "three times": 3.0,
                 "half": 0.5, "halve": 0.5}.get(word, num(nm.group(1)) if nm else None)
        if f is None:
            m = cl.find(r"(" + NUM + r")\s*(x|times|%|percent)\s+(" + "|".join(list(grow) + list(cut)) + r")\b")
            if m:
                n, word = num(m.group(1)), m.group(3)
                dim = grow.get(word) or cut[word]
                if m.group(2) in ("%", "percent"):
                    f = 1 + n / 100.0 if word in grow else max(0.01, 1 - n / 100.0)
                else:
                    f = n if word in grow else 1.0 / max(n, 1e-9)
        if f is None:
            m = cl.find(r"\b(?:(a (?:bit|little)|slightly|much|a lot)\s+)?(" + "|".join(list(grow) + list(cut)) + r")\b")
            if m and not cl.has(r"\b(?:move|raise|lift|lower|push|shift|slide|put|place)\b"):    # 'raise it higher'
                word, bit = m.group(2), m.group(1) in ("a bit", "a little", "slightly")
                dim = grow.get(word) or cut[word]
                f = (1.25 if bit else 1.5) if word in grow else (0.8 if bit else 0.67)
        if f is None or m is None:
            return False
        cl.take(m)
        even = bool(re.search(EVEN_WORDS, self.raw.lower()))
        cl.take_all(r"\b(?:make|scale|resize|stretch|squash|squeeze|it|to|by|as|but|keep(?:ing)?|its|the|their|"
                    r"proportions?|aspect(?: ratio)?|shape|evenly|uniformly|proportionally|in proportion|all over|"
                    r"height|width|depth|length|same)\b")
        if even:
            self.add("scale", cl, factor=f)
        else:
            self.add("stretch", cl, dim=dim, factor=f)
        return True

    def made_text(self, cl: _Clause) -> Optional[Intent]:
        """The 3D text this request makes, when the clause is about it (no other object named)."""
        texts = [i for i in self.req.intents if i.op == "text" and not i.args.get("edit")]
        if not texts:
            return None
        t = getattr(cl, "target", None)
        if t not in (None, "text") and t != texts[-1].target:
            return None
        return texts[-1]

    def center_ground(self, cl: _Clause) -> None:
        cen = cl.find(r"\bcent(?:er|re)(?:ed|d)?\b(?:\s+it)?|\b(?:to|at|on) the (?:origin|middle)\b|\bin the middle\b")
        gnd = cl.find(r"\b(?:on|onto|to|at)\s+(?:the\s+)?(?:floor|ground)\b|\bground(?:ed)?\s+it\b|\bfloor it\b|"
                      r"\bbottom (?:at|on) (?:z\s*=?\s*)?(?:0|zero)\b|\b(?:on|to) z\s*=?\s*0\b|\bground\b|\bfloor\b")
        if cen:
            cl.take(cen)
            if gnd:
                cl.take(gnd)
                self.add("center", cl, axes="xy")
                self.add("ground", cl)
            else:
                self.add("center", cl)
        elif gnd:
            cl.take(gnd)
            self.add("ground", cl)
        else:
            return
        cl.take_all(r"\b(?:put|stand|set|sit|place|drop|it|on|the|of|move|bring)\b")

    def render(self, cl: _Clause) -> None:
        path = self.render_path
        m = cl.find(r"\bturntable\b|\bspin(?:ning)? (?:preview|animation|gif|video)\b|\b360 (?:preview|spin|gif)\b")
        if m:
            cl.take(m)
            cl.take_all(r"\b(?:gif|animation|video|loop|make|a|an|of)\b")
            args = {"path": path} if path else {}
            if getattr(cl, "target", None) and cl.target in self.names_of(GEOMETRY):
                args["obj"] = cl.target                 # 'a spinning GIF of the logo': spin round the logo
            self.add("turntable", cl, stage=3, **args)
            return
        m = cl.find(r"\bviews?[\s-]sheet\b|\bcontact[\s-]sheet\b|\b(?:2x2|four|4)\s+views\b|\bviews\b|\bfrom all (?:four )?"
                    r"sides\b|\bfrom (?:every|all) (?:side|angle)s?\b")
        if m:
            cl.take(m)
            cl.take_all(r"\b(?:show|give|make|me|it|a|sheet|of)\b")
            self.add("views", cl, stage=3, **({"path": path} if path else {}))
            return
        m = cl.find(r"\brender\b|\bpreview(?: (?:picture|image|png|render|shot))?\b|\bpicture of (?:it|the result)\b|"
                    r"\bscreenshot\b|\bsnapshot\b|\bthumbnail\b")
        if m:
            cl.take(m)
            args: Dict[str, Any] = {}
            mm = cl.find(r"\b(front|back|left|right|top|three[\s-]quarters?)\s*(?:view|side)?\b|\b(?:from\s+)?(?:the\s+)?"
                         r"(photo|picture|camera)(?:'s)?\s*(?:view|angle|camera)\b|\bfrom\s+(?:the\s+)?(camera|photo)\b")
            if mm:
                w = mm.group(1) or mm.group(2) or mm.group(3)
                args["view"] = "three-quarter" if w.startswith("three") else ("photo" if w == "picture" else w)
                cl.take(mm)
            mm = cl.find(r"\b(\d{2,5})\s*[x*]\s*(\d{2,5})(?:\s*(?:px|pixels?))?\b|\b(\d{2,5})\s*(?:px|pixels?)\b")
            if mm:                                      # 'a square 1080x1080 preview': render --size 1080
                args["size"] = max(int(mm.group(1) or 0), int(mm.group(2) or 0), int(mm.group(3) or 0))
                cl.take(mm)
                cl.take_all(r"\b(?:square|of the scene|the scene|scene|size|sized|at|in)\b")
            if path:
                args["path"] = path
            cl.take_all(r"\b(?:preview|picture|image|shot|png|a|an|of it|from|make|give me|take|save|write)\b")
            self.add("render", cl, stage=3, **args)

    def info(self, cl: _Clause) -> None:
        m = cl.find(r"\binfo\b|\bhow many\b|\bhow (?:big|tall|large|wide|heavy)\b|\bwhat(?:'s| is) (?:the |its )?"
                    r"(?:size|polycount|poly count|triangle count|scale)\b|\bdescribe\b|\bstats\b|\bstatistics\b|"
                    r"\bdetails\b|\bwhat(?:'s| is) in (?:the|this) scene\b|\blist\b")
        if m:
            cl.take(m)
            cl.take_all(r"\b(?:triangles?|tris|polys?|polygons?|faces?|points|vertices|verts|objects|it|have|has|does|"
                        r"there|are|is)\b")
            self.add("info", cl)

    # ------------------------------------------------------------------ colours
    def colours(self, cl: _Clause) -> List[Tuple[str, Any]]:
        """The colours in the clause, in order: #hex, or a colour name of one to three words joined by spaces
        or hyphens ('light sea green' -> lightseagreen), the longest reading first."""
        return _colours_in(cl.low, {n.lower() for n, _, _ in self.objects})

    def colour_in(self, cl: _Clause, keep: bool = False) -> Optional[str]:
        cols = self.colours(cl)
        if not cols:
            return None
        c, m = cols[0]
        if not keep:
            cl.take(m)
            cl.take_all(r"\bin\s+(?=\s*$)")
        return c

    # ------------------------------------------------------------------ after the clauses
    def apply_options(self) -> None:
        """A Chimera Head's options fill what the words left open (the words win)."""
        o = self.options or {}
        if not o:
            return
        edits = [i for i in self.req.intents if i.op not in ("export", "info")]
        op = str(o.get("op") or "")
        if not edits and op and not self.req.question:       # a question asks for no edit
            self.from_op(op, o)
        fmt_opt = str(o.get("format") or "").lower()
        if fmt_opt and not self.export["formats"] and not self.export["targets"]:
            if fmt_opt == "mixxer":
                self.export["targets"].append("mixxer")
            elif fmt_opt in FORMATS + ("smallest",):
                self.export["formats"].append(fmt_opt)
        p = self.photo
        out = str(o.get("output") or "").lower()
        if out in ("mesh", "points", "splats", "all") and not p.get("kinds") and not p.get("mixxer"):
            p["kinds"] = [out]                         # 'a visual for my song' already chose the Mixxer mesh
        if o.get("points") and "points" not in p:
            try:
                p["points"] = int(float(o["points"]))
            except (TypeError, ValueError):
                pass
        if o.get("depth") not in (None, "") and "depth" not in p:
            try:
                p["depth"] = float(o["depth"])
            except (TypeError, ValueError):
                if str(o["depth"]).lower() == "real":
                    p["depth"] = "real"
        if "remove_background" in o and "keep_background" not in p and isinstance(o["remove_background"], bool):
            p["keep_background"] = not o["remove_background"]
        if o.get("size_m") and "size" not in p and self.image:
            try:
                p["size"] = float(o["size_m"])
            except (TypeError, ValueError):
                pass

    def from_op(self, op: str, o: Dict[str, Any]) -> None:
        def f(key, default=None):
            try:
                v = o.get(key)
                return default if v in (None, "") else float(v)
            except (TypeError, ValueError):
                return default
        if op == "decimate":
            if f("triangles"):
                amount = str(int(f("triangles")))
            elif f("percent"):
                amount = fmt(max(0.01, min(100.0, f("percent"))) / 100.0)
            else:
                amount = "0.5"
            self.add("decimate", None, amount=amount)
        elif op == "resize" and f("size_m"):
            self.add("fit", None, size=f("size_m"), axis="longest")
        elif op == "rotate":
            ax = str(o.get("axis") or "z").lower()
            self.add("rotate", None, axis=ax if ax in ("x", "y", "z") else "z", degrees=f("degrees", 90.0))
        elif op == "recolor" and o.get("color"):
            c = str(o["color"]).strip().lower()
            c = COLOR_WORDS.get(re.sub(r"[\s_-]+", "", c), c)
            self.add("color", None, color=c)
        elif op == "center":
            self.add("center", None, axes="xy")
            self.add("ground", None)
        elif op == "text" and str(o.get("text") or "").strip():
            t = str(o["text"]).strip()
            if _stand_in(t):           # a small model filled 'my name', 'artist name', 'my band logo' (2026-12-06)
                self.note('3D text needs its words: text "WRAITH" (quotes keep them exact)')
            else:
                self.add("text", None, words=t)
        elif op == "shape":
            sh = SHAPE_WORDS.get(str(o.get("shape") or "cube").lower(), "cube")
            args: Dict[str, Any] = {"shape": sh}
            if f("size_m"):
                args["size"] = f("size_m")
            self.add("add", None, **args)
        elif op == "convert":
            self.export["asked"] = True

    def finish(self) -> None:
        e = self.export
        want = None
        if self.image:
            p = self.photo
            kinds = [k for k in p.get("kinds", []) if k in PHOTO_KINDS + ("all",)]
            if p.get("mixxer") and "mesh" not in kinds and "all" not in kinds:
                kinds.append("mesh")                   # Mixxer needs faces: the depth mesh
            if "all" in kinds or len(set(kinds)) > 1:
                make = "all"
                want = [k for k in PHOTO_KINDS if k in kinds] if "all" not in kinds else list(PHOTO_KINDS)
            elif kinds:
                make = kinds[0]
                want = [make]
            else:
                make, want = "all", list(PHOTO_KINDS)
            args = {"image": self.image, "make": make, "want": want}
            for k in ("points", "depth", "detail", "model", "size", "keep_background"):
                if k in p:
                    args[k] = p[k]
            self.order += 1
            self.req.intents.insert(0, Intent(op="photo", args=args, stage=0, order=0, clause="(photo)"))
            if p.get("depthmap"):
                self.add("depthmap", None, stage=3, image=self.image)
            want = args["want"]
            e["asked"] = True                          # a photo run always gives its files back
        # a camera move or lights 'for my track' change nothing a Mixxer file holds (the mesh only): the hint makes
        # no export then (a Head delivers the scene's own GLB, camera included)
        edits = [i for i in self.req.intents if i.op not in ("info", "cammove", "camera", "camexport", "camclear",
                                                              "light", "lights", "world")]
        if e.get("hint") == "mixxer" and not e["targets"] and (edits or e["asked"] or self.image):
            e["targets"].append("mixxer")              # a song, a visual, a VJ loop: the file is for Mixxer
            e["asked"] = True
        mats = [i for i in self.req.intents if i.op == "material"]
        for a, b in zip(mats, mats[1:]):               # 'neon pink and glowing': neon already glows
            if a.args.get("preset") == "neon" and b.args.get("preset") == "emissive" and not b.args.get("color"):
                self.req.intents.remove(b)
        self.tidy_fixes()
        if self.cap:                                   # 'under 8 MB': the shrink recipe exports until it fits
            t = next(iter(e["targets"]), None) or ("mixxer" if e.get("hint") == "mixxer" else None)
            it = self.add("shrink", None, stage=2, mb=self.cap, dest=t)
            if want:
                it.args["want"] = list(want)
        elif e["asked"] or e["targets"] or e["formats"] or e.get("paths") or e.get("kind_formats"):
            self.add_exports(want)
            if self.file_talk:
                self.note('the smallest file this model makes; for a size limit say one, like "under 5 MB"')
        made = [i.op for i in self.req.intents if i.op in ("light", "lights", "camera", "cammove")]
        if made and (self.cap or e["targets"]) and set(e["targets"]) <= {"mixxer"} and (
                e["targets"] or e.get("hint") == "mixxer"):
            self.note("a Mixxer file holds the mesh only (Mixxer has its own lights and camera moves): ask for "
                      "blender to keep the lights and camera")
        self.req.intents.sort(key=lambda i: (i.stage, i.order))

    def tidy_fixes(self) -> None:
        """'repair it' does clean, weld, fill holes and normals: the same steps asked one by one go; a bare 'fix
        it' next to other edits ('fix it: it is upside down') is about those. A flip or a face said twice
        ('it is upside down; turn it the right way up') is one turn."""
        ints = self.req.intents
        fixes = [i for i in ints if i.op == "fix"]
        if fixes and all(i.args.get("weak") for i in fixes) and any(
                i.op not in ("fix", "export", "info", "open", "import", "photo") for i in ints):
            for i in fixes:
                ints.remove(i)
            fixes = []
        for f in fixes:
            for i in list(ints):
                if i.op in ("clean", "merge", "fill-holes") or (i.op == "normals" and i.args.get("mode") == "recalc"):
                    if i.target == f.target or i.target is None or f.target is None:
                        ints.remove(i)
        for f in fixes[1:]:
            if any(g is not f and g.op == "fix" and g.target == f.target for g in ints[:ints.index(f)]):
                ints.remove(f)
        seen: Dict[Tuple[str, Any], Intent] = {}
        for i in list(ints):
            if i.op in ("flip", "face", "aim", "upaxis"):
                key = ({"face": "turn", "aim": "turn"}.get(i.op, i.op), i.target)
                if key in seen:
                    first = seen[key]
                    if i.op == "flip":
                        first.args["fix"] = first.args.get("fix") or i.args.get("fix")
                    ints.remove(i)
                else:
                    seen[key] = i
        for f in ints:                                  # 'upside down and facing backwards': the face says which way
            if f.op == "flip" and any(g.op in ("face", "aim") and g.target == f.target for g in ints):
                f.args["no_face"] = True

    def add_exports(self, want=None) -> None:
        e = self.export
        targets = list(dict.fromkeys(e["targets"])) or [None]
        formats = list(dict.fromkeys(e["formats"])) or [None]
        if "smallest" in formats and len(formats) > 1:   # 'the smallest glb': a GLB
            formats.remove("smallest")
        paths = e.get("paths") or []
        extra = {"photo": True, "want": list(want), "kind_formats": dict(e.get("kind_formats") or {})} if want else {}
        if _makes_scene(self.req) or e.get("with_scene"):
            extra["with_scene"] = True
        n = 0
        for t in targets:
            for f in formats:
                args = dict({"dest": t, "format": f, "draco": e["draco"]}, **extra)
                if n < len(paths):
                    args["path"] = paths[n]
                self.add("export", None, stage=2, **args)
                n += 1
        for p in paths[n:]:
            self.add("export", None, stage=2, dest=None, format=None, draco=e["draco"], path=p, **extra)


def _split_script(text: str) -> List[str]:
    """'a; b\nc' -> lines, keeping quoted parts whole (like the command line's own splitter)."""
    out, buf, q = [], [], None
    for ch in text:
        if q:
            buf.append(ch)
            if ch == q:
                q = None
        elif ch in "'\"":
            q = ch
            buf.append(ch)
        elif ch in ";\n":
            out.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    out.append("".join(buf))
    return [s.strip() for s in out if s.strip() and not s.strip().startswith("#")]


def default_export(req: Request) -> Intent:
    """The export a run with an output folder ends with when the words asked for none."""
    args = {"dest": None, "format": None, "draco": False, "default": True}
    if _makes_scene(req):
        args["with_scene"] = True
    return Intent(op="export", args=args, stage=2, order=10_000)


def _makes_scene(req: Request) -> bool:
    """The request adds lights, a camera or a camera move: the file it gives back should hold them too."""
    return any(i.op in ("light", "lights", "camera", "cammove") and i.args.get("preset") != "off" for i in req.intents)


# ----------------------------------------------------------------------------------------------
# intents -> command lines
# ----------------------------------------------------------------------------------------------

def resolve(target: Optional[str], view: View, kinds: Sequence[str] = GEOMETRY) -> List[str]:
    """Object names an intent acts on: ['all'], [name], or several names (one line each)."""
    geo = view.names(kinds)
    if target == "all":
        return ["all"] if geo else []
    if target in ("points", "splats", "mesh"):
        pool = view.names((target,))
        return pool if len(pool) <= 1 or len(pool) < len(geo) else ["all"]
    if target == "text":
        pool = [n for n, k, t in view.objects if t]
        return pool[:1] if pool else []
    if target and target in view.names():
        return [target]
    if target:
        return [target]                 # an unknown name: the command says which names exist
    focus = [n for n in (view.focus or []) if n in view.names()]
    if focus:
        fk = [n for n in focus if view.kind_of(n) in kinds]
        if not fk:
            return []
        if len(fk) > 1 and set(fk) == set(geo):
            return ["all"]
        return fk
    if len(geo) == 1:
        return geo
    if len(geo) > 1:
        return ["all"]
    return []


def _base(view: View, names: Sequence[str]) -> str:
    if view.base and view.base.lower() not in ("scene", ""):
        return slug(view.base)
    if len(names) == 1 and names[0] != "all":
        return slug(names[0])
    return "scene"


def lines_for(it: Intent, view: View) -> List[Line]:
    """Canonical command lines for one intent on the scene as `view` describes it."""
    a = it.args
    op = it.op
    if op == "raw":
        return [Line(a["line"], creates=True)]
    if op == "photo":
        return _photo_lines(it, view)
    if op in ("open", "import"):
        verb = "open" if (op == "open" and not view.names()) else "import"
        return [Line(f"{verb} {quote(a['path'])}", creates=True, replaces=verb == "open")]
    if op == "text":
        parts = ["text", quote(a["words"].replace('"', "'"))]
        for k in ("size", "depth", "bevel"):
            if k in a:
                parts += [f"--{k}", fmt(a[k])]
        if "font" in a:
            parts += ["--font", a["font"]]
        if "color" in a:
            parts += ["--color", quote(a["color"])]
        edit = a.get("edit")
        if edit and any(n == edit and t for n, _, t in view.objects):
            return [Line(" ".join(parts[:2] + ["--name", edit] + parts[2:]))]     # new words for that text
        name = view.unique(text_slug(a["words"]))
        return [Line(" ".join(parts), creates=True, predicted=[(name, "mesh")])]
    if op == "add":
        parts = ["add", a["shape"]] + ([quote(a["name"])] if a.get("name") else [])
        if "size" in a:
            parts += ["--size", fmt(a["size"])]
        if "at" in a:
            parts += ["--at", ",".join(fmt(v) for v in a["at"])]
        if "color" in a:
            parts += ["--color", quote(a["color"])]
        return [Line(" ".join(parts), creates=True, predicted=[(view.unique(a.get("name") or a["shape"]), "mesh")])]
    if op == "lights":
        return [Line(f"lights {a['preset']}")]
    if op == "world":
        return [Line(f"world {quote(a['color'])}")]
    if op == "info":
        names = resolve(it.target, view, GEOMETRY + ("light", "camera"))
        return [Line("info" + (f" {names[0]}" if it.target and names and names[0] != "all" else ""))]
    if op in ("render", "turntable"):
        parts = [op]
        path = a.get("path")
        if view.out:              # a Head: the picture goes into the run's folder, whatever folder the words name
            name = os.path.basename(str(path)) if path else _base(view, view.names(GEOMETRY)) + (
                "_preview.png" if op == "render" else "_turntable.gif")
            parts.append(quote(os.path.join(view.out, name)))
        elif path:
            parts.append(quote(path))
        elif a.get("obj") and a["obj"] in view.names(GEOMETRY):     # 'turntable logo': spin round the logo
            parts.append(quote(a["obj"]))
        if a.get("view"):
            parts += ["--view", a["view"]]
        if a.get("size"):
            parts += ["--size", str(int(a["size"]))]
        return [Line(" ".join(parts))]
    if op == "depthmap":
        parts = ["depthmap", quote(a["image"])]
        if view.out:
            parts.append(quote(os.path.join(view.out, _base(view, []) + "__depth.png")))
        return [Line(" ".join(parts))]
    if op == "export":
        return _export_lines(it, view)
    if op == "join":
        return [Line("join all")] if len(view.names(GEOMETRY)) > 1 else []
    if op in ("light", "camera", "cammove", "camexport", "views", "shrink"):
        return _scene_lines(it, view)
    if op in ("fix", "flip", "aim", "stretch"):
        return _turn_lines(it, view)
    kinds = {"decimate": GEOMETRY, "downsample": ("points", "splats"), "denoise": ("points", "splats"),
             "pointsize": ("points", "splats"), "points-to-mesh": ("points", "splats"),
             "to-points": ("splats", "mesh"), "lowpoly": ("mesh",), "color": GEOMETRY, "gradient": GEOMETRY,
             "material": ("mesh",), "smooth": ("mesh",), "subdivide": ("mesh",), "fill-holes": ("mesh",),
             "clean": ("mesh",), "merge": ("mesh",), "mirror": ("mesh",), "solidify": ("mesh",),
             "normals": ("mesh",), "noise": ("mesh",), "separate": ("mesh",)}.get(op, GEOMETRY)
    if op == "decimate" and a.get("poly") and view.names(("mesh",)) and it.target not in ("points", "splats"):
        kinds = ("mesh",)     # '20k triangles' after a photo is the mesh's, not the points' or the splats'
    names = resolve(it.target, view, kinds)
    if not names:
        what = "/".join(kinds) if kinds != GEOMETRY else "object"
        raise WordsError(f"no {what} in the scene for {op}. open a file or add one first")
    meshes = view.names(("mesh",))
    if op == "decimate" and kinds == ("mesh",) and names == ["all"] and len(meshes) < len(view.names(GEOMETRY)):
        names = meshes                     # 'decimate all' would thin the points and splats too
        if re.fullmatch(r"\d+", str(a.get("amount", ""))) and not a.get("each"):
            total = sum(view.tris.get(n, 0) for n in meshes)
            if total > 0:                  # a count for all the meshes together: the same share of each
                a = dict(a, amount=fmt(min(1.0, max(int(a["amount"]) / total, 0.0001))))
    # ('decimate all 5000' is 5,000 in all: the decimate command shares a count out by size)
    if op == "scale" and a.get("elements") and names and all(
            (view.kind_of(n) in ("points", "splats")) if n != "all" else
            all(k in ("points", "splats") for k in map(view.kind_of, view.names(GEOMETRY))) for n in names):
        # 'the splats look too big; make them smaller': each splat (point), not the cloud they make
        return [Line(f"splat-tune {n} --scale {fmt(a['factor'])} --prune 0") for n in names]
    return [Line(_one(op, n, a)) for n in names]


def _scene_lines(it: Intent, view: View) -> List[Line]:
    """Lights, cameras, camera moves, the views sheet and the shrink recipe."""
    a = it.args
    op = it.op
    geo = view.names(GEOMETRY)
    one = resolve(it.target, view, GEOMETRY) if it.target not in (None, "all") else []
    if op == "light":
        name = a.get("name")
        parts = ["light", a["kind"]] + ([name] if name else [])
        if a.get("power"):
            parts += ["--power", str(a["power"])]
        if a.get("color"):
            parts += ["--color", quote(a["color"])]
        if a.get("side"):
            parts += ["--side", a["side"]]
        if len(one) == 1 and one[0] != "all":
            parts += ["--aim", one[0]]
        made = name if name and name in view.names(("light",)) else view.unique(name or a["kind"])
        return [Line(" ".join(parts), creates=True, predicted=[(made, "light")])]
    if op == "camera":
        return [Line("camera", creates=True, predicted=[] if view.names(("camera",)) else [("Camera", "camera")])]
    if op == "cammove":
        parts = ["cammove", a["preset"]]
        for k in ("bpm", "bars", "seconds"):
            if a.get(k):
                parts += [f"--{k}", fmt(float(a[k]))]
        if len(one) == 1 and one[0] != "all":
            parts += ["--target", one[0]]
        pred = [] if view.names(("camera",)) else [("Camera", "camera")]
        return [Line(" ".join(parts), creates=bool(pred), predicted=pred)]
    if op == "camexport":
        parts = ["camexport"]
        if view.out:
            parts.append(quote(os.path.join(view.out, _base(view, geo) + "__camera.json")))
        return [Line(" ".join(parts))]
    if op == "views":
        if not geo:
            raise WordsError("nothing to show: open a file or make something first")
        parts = ["views"]
        path = a.get("path")
        if view.out:
            parts.append(quote(os.path.join(view.out, os.path.basename(path) if path else
                                            _base(view, geo) + "_views.png")))
        elif path:
            parts.append(quote(path))
        return [Line(" ".join(parts))]
    if op == "shrink":
        names = resolve(it.target, view, GEOMETRY)
        if not names:
            raise WordsError("nothing to make smaller: open a file or make something first")
        dest = a.get("dest") or ("web" if view.out else "blender")
        if a.get("want"):
            pool = geo if names == ["all"] else names
            names = [n for n in pool if view.kind_of(n) in a["want"]] or names
        if dest == "mixxer" and len(names) > 1:
            meshes = [n for n in (geo if names == ["all"] else names) if view.kind_of(n) == "mesh"]
            names = meshes[:1] if len(meshes) == 1 else (["all"] if meshes else names[:1])
        out = f" out={quote(view.out)}" if view.out else ""
        if view.out and " " in view.out:
            out = " " + quote("out=" + view.out)
        return [Line(f"recipe shrink {n} mb={a['mb']} target={dest}{out}") for n in names]
    raise WordsError(f"no command for '{op}'")


def _turn_lines(it: Intent, view: View) -> List[Line]:
    """The repair steps, a flip upright, a turn to face a side, and a stretch along one axis."""
    a = it.args
    op = it.op
    names = resolve(it.target, view, ("mesh",) if op == "fix" else GEOMETRY)
    if op == "fix" and not names and resolve(it.target, view, ("points", "splats")):
        # 'repair the point cloud': points have no faces to mend, their repair is the stray points
        return [Line(f"denoise {n}") for n in resolve(it.target, view, ("points", "splats"))]
    if not names:
        what = "mesh" if op == "fix" else "object"
        raise WordsError(f"no {what} in the scene for {op}. open a file or add one first")
    out: List[Line] = []
    for n in names:
        front = view.front(n) if n != "all" else view.front(view.names(GEOMETRY)[0]) if view.names(GEOMETRY) else \
            (0.0, -1.0, 0.0)
        if op == "fix":            # the fix recipe's steps: clean, weld, fill holes, normals out
            out += [Line(f"clean {n}"), Line(f"merge {n}"), Line(f"fill-holes {n}"), Line(f"normals {n} recalc")]
        elif op == "flip":         # upside down about the axis it faces along, so it keeps facing that way
            axis = "y" if abs(front[1]) >= max(abs(front[0]), abs(front[2])) else "x"
            out.append(Line(f"rotate {n} {axis} 180"))
            if a.get("fix") and not a.get("no_face") and front[1] > -0.99:
                out.append(Line(f"face {n}"))      # 'the right way up' also means facing the camera again
        elif op == "aim":          # 'make it face left': turn about z from where its front points now
            ang = math.degrees(math.atan2(a["dir"][1], a["dir"][0]) - math.atan2(front[1], front[0]))
            ang = (ang + 180.0) % 360.0 - 180.0
            if ang <= -180.0 + 1e-6:
                ang = 180.0
            if abs(ang) >= 0.5:
                out.append(Line(f"rotate {n} z {fmt(ang, 2)}"))
        elif op == "stretch":
            size = view.size_of(view.names(GEOMETRY) if n == "all" else [n])
            dim = a["dim"]
            if dim == "length":
                dim = "depth" if size and size[1] > size[0] else "width"
            v = [1.0, 1.0, 1.0]
            v[{"width": 0, "depth": 1, "height": 2}[dim]] = float(a["factor"])
            out.append(Line(f"scale {n} " + ",".join(fmt(x) for x in v)))
    return out


class WordsError(Exception):
    """A request that can't become a command line (the message says what to do)."""


def _one(op: str, obj: str, a: Dict[str, Any]) -> str:
    if op == "decimate":                   # (--each: a count for each object, not for all of them together)
        return f"decimate {obj} {a['amount']}" + (" --each" if a.get("each") and obj == "all" else "")
    if op == "lowpoly":
        return f"lowpoly {obj}" + (f" {a['tris']}" if a.get("tris") else "")
    if op == "downsample":
        return f"downsample {obj} {a['amount']}"
    if op == "fit":
        ax = a.get("axis") or "longest"
        return f"fit {obj} {fmt(a['size'])}" + ("" if ax == "longest" else f" {ax}")
    if op == "scale":
        f = a["factor"]
        return f"scale {obj} " + (",".join(fmt(v) for v in f) if isinstance(f, (tuple, list)) else fmt(f))
    if op == "rotate":
        return f"rotate {obj} {a['axis']} {fmt(a['degrees'], 2)}"
    if op == "face":
        return f"face {obj}" + ("" if a.get("axis", "auto") == "auto" else f" {a['axis']}")
    if op == "upaxis":
        return f"upaxis {obj} {a['axis']}"
    if op == "color":
        return f"color {obj} {quote(a['color'])}"
    if op == "material":
        return f"material {obj} {a['preset']}" + (f" {quote(a['color'])}" if a.get("color") else "")
    if op == "gradient":
        s = f"gradient {obj} {quote(a['c1'])} {quote(a['c2'])}"
        if a.get("axis", "z") != "z":
            s += f" --axis {a['axis']}"
        if a.get("mode"):
            s += f" --mode {a['mode']}"
        return s
    if op == "center":
        return f"center {obj}" + ("" if a.get("axes", "xyz") == "xyz" else f" {a['axes']}")
    if op == "ground":
        return f"ground {obj}"
    if op == "move":
        if "to" in a:
            return f"move {obj} --to " + ",".join(fmt(v) for v in a["to"])
        return f"move {obj} " + ",".join(fmt(v) for v in a["offset"])
    if op == "smooth":
        return f"smooth {obj}" + (f" {a['iterations']}" if a.get("iterations") else "")
    if op == "subdivide":
        return f"subdivide {obj}" + (f" {a['levels']}" if a.get("levels") else "") + (" --smooth" if a.get("smooth") else "")
    if op == "mirror":
        return f"mirror {obj} {a.get('axis', 'x')}" + ("" if a.get("copy", True) else " --no-copy")
    if op == "solidify":
        return f"solidify {obj} {fmt(a['thickness'])}"
    if op == "normals":
        return f"normals {obj} {a['mode']}"
    if op == "noise":
        return f"noise {obj}" + (f" {fmt(a['strength'])}" if a.get("strength") else "")
    if op == "denoise":
        return f"denoise {obj}" + (f" {fmt(a['strength'])}" if a.get("strength") else "")
    if op == "pointsize":
        return f"pointsize {obj} {fmt(a['size'])}"
    if op == "duplicate":
        return f"duplicate {obj}" + (" --offset " + ",".join(fmt(v) for v in a["offset"]) if a.get("offset") else "")
    if op == "rename":
        return f"rename {obj} {a['name']}"
    if op in ("fill-holes", "clean", "merge", "separate", "points-to-mesh", "to-points", "delete", "hide", "show"):
        return f"{op} {obj}"
    raise WordsError(f"no command for '{op}'")


def _photo_lines(it: Intent, view: View) -> List[Line]:
    a = it.args
    base = slug(view.base) if view.base and view.base.lower() != "scene" else \
        slug(os.path.splitext(os.path.basename(a["image"]))[0], "photo")
    name = view.unique(base)
    parts = ["photo", quote(a["image"]), a["make"], "--name", name]
    if a.get("points"):
        parts += ["--points", str(int(a["points"]))]
    if "depth" in a:
        parts += ["--depth", a["depth"] if a["depth"] == "real" else fmt(float(a["depth"]))]
    if a.get("detail") and a["detail"] != "normal":
        parts += ["--detail", a["detail"]]
    if a.get("model"):
        parts += ["--model", a["model"]]
    if a.get("size"):
        parts += ["--size", fmt(float(a["size"]))]
    if a.get("keep_background"):
        parts.append("--keep-background")
    if a["make"] == "all":
        pred = [(name, "mesh"), (view.unique(name + "_points"), "points"), (view.unique(name + "_splats"), "splats")]
    else:
        pred = [(name, a["make"])]
    return [Line(" ".join(parts), creates=True, predicted=pred)]


EXT = {"glb": ".glb", "gltf": ".gltf", "obj": ".obj", "ply": ".ply", "stl": ".stl", "spz": ".spz", "splat": ".splat"}
KIND_FORMATS = {"mesh": ("glb", "gltf", "obj", "ply", "stl", "smallest"), "points": ("glb", "gltf", "ply", "smallest"),
                "splats": ("ply", "spz", "splat", "glb", "smallest")}


def _export_lines(it: Intent, view: View) -> List[Line]:
    a = it.args
    target = a.get("dest")
    fmt_ = a.get("format")
    draco = " --draco" if a.get("draco") else ""
    focus = resolve(it.target, view, GEOMETRY)
    if not focus:
        raise WordsError("nothing to export: open a file or make something first")
    if focus == ["all"]:
        objs = view.names(GEOMETRY)
    else:
        objs = focus
    if a.get("want"):
        objs = [n for n in objs if view.kind_of(n) in a["want"]] or objs
    kinds = {view.kind_of(n) for n in objs}
    path = a.get("path")
    if path and view.out and not os.path.dirname(path) and not os.path.isabs(path):
        path = os.path.join(view.out, path)
    whole = a.get("with_scene") and target != "mixxer" and view.names(("light", "camera")) and \
        set(objs) == set(view.names(GEOMETRY)) and not a.get("photo")
    if path:
        t = f" {target}" if target else ""
        sel = "" if focus == ["all"] or len(objs) == len(view.names(GEOMETRY)) else f" --obj {objs[0]}"
        return [Line(f"export {quote(path)}{t}{sel}{draco}", post="photo_png" if target == "mixxer" else None)]
    if whole:                  # lights and a camera move made by the request travel in the file (GLB lights)
        if view.out is None:
            return [_short_export("all", None, target, fmt_, draco)]
        return [_out_export(view, "all", "mesh", _base(view, objs), target, fmt_, draco)]
    per_kind = len(kinds) > 1 and len(objs) > 1 and (bool(a.get("photo")) or target != "mixxer")
    if view.out is None:
        # canonical short forms: export rock mixxer / export rock --format obj / export all
        if per_kind and len(objs) <= 4:
            out = []
            for n in objs:
                k = view.kind_of(n)
                t = target if k == "mesh" or target != "mixxer" else None
                out.append(_short_export(n, k, t, fmt_ if (k != "mesh" or t != "mixxer") else None, draco))
            return out
        what = "all" if (focus == ["all"] or len(objs) > 1) else objs[0]
        return [_short_export(what, None if what == "all" else view.kind_of(what), target, fmt_, draco)]
    base = _base(view, objs)
    if per_kind:
        out = []
        for n in objs:
            k = view.kind_of(n)
            if k == "mesh":
                t = "mixxer" if target in (None, "mixxer") else target
            else:
                t = None if target == "mixxer" else target
            f = (a.get("kind_formats") or {}).get(k, fmt_)
            if f not in KIND_FORMATS[k]:
                f = None
            if k == "mesh" and t == "mixxer" and f not in ("ply", "obj"):
                f = None
            out.append(_out_export(view, n, k, base + {"mesh": "__mesh", "points": "__points", "splats": "__splat"}[k],
                                   t, f, draco, photo_flow=True))
        return out
    sel = objs[0] if len(objs) == 1 else "all"
    k = view.kind_of(sel) if sel != "all" else (kinds.pop() if len(kinds) == 1 else "mesh")
    if a.get("photo"):                         # photo runs name every file by kind: <name>__splat.ply ...
        if k == "mesh" and target is None:
            target = "mixxer"
        fmt_ = (a.get("kind_formats") or {}).get(k, fmt_)
        if fmt_ not in KIND_FORMATS.get(k, ()):
            fmt_ = None
        stem = base + ("__mesh" if target == "mixxer" else {"mesh": "__mesh", "points": "__points",
                                                            "splats": "__splat"}.get(k, ""))
    else:
        stem = base + ("__mesh" if target == "mixxer" else "")
    return [_out_export(view, sel, k, stem, target, fmt_, draco, photo_flow=bool(a.get("photo")))]


def _short_export(obj: str, kind: Optional[str], target, fmt_, draco) -> Line:
    s = f"export {obj}"
    if target:
        s += f" {target}"
    if fmt_ and fmt_ != "smallest":
        s += f" --format {fmt_}"
    return Line(s + draco, post="photo_png" if target == "mixxer" else None)


def _out_export(view: View, obj: str, kind: Optional[str], stem: str, target, fmt_, draco,
                photo_flow: bool = False) -> Line:
    if fmt_ is None:
        if target == "mixxer":
            fmt_ = "glb"
        elif kind == "splats":
            fmt_ = "spz"         # about 8x smaller than the 3DGS PLY, and what photo-to-mixxer ships; 'as ply' for PLY
        else:
            fmt_ = "glb"
        if kind == "points" and target is None and fmt_ == "glb":
            target = "web"
    if kind == "splats" and fmt_ in ("glb", "gltf", "obj", "stl") and photo_flow:
        fmt_ = "spz"
    ext = "" if fmt_ == "smallest" else EXT[fmt_]
    path = os.path.join(view.out, stem + ext)
    s = f"export {quote(path)}"
    if target:
        s += f" {target}"
    if obj != "all":
        s += f" --obj {obj}"
    return Line(s + draco, post="photo_png" if target == "mixxer" else None)

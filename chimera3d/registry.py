"""Command registry: one spec per command drives the CLI parser, the help text,
the cheat sheet and the tool schemas, so they can never drift apart.

Writing a command (every op module does this)::

    from chimera3d.registry import command, Arg, Result

    @command("decimate", group="mesh", summary="reduce triangles (ratio 0-1 or a face count)",
             args=[Arg("obj", "obj", "object name or 'all'"),
                   Arg("amount", "float", "ratio 0-1 (0.3 keeps 30%) or a triangle count like 5000")],
             example="decimate rock 0.3")
    def decimate(scene, obj, amount):
        ...
        return Result(f"decimate {o.name}: {before:,} -> {after:,} tris")

Rules for small models: positional args first, short names, defaults for
everything optional, one-line summaries (<= 60 chars), errors that say what
to type instead.

Arg options beyond name/type/help/default/choices/flag/kinds:

* ``show``: the label of the value in usage, never the option itself (``show="WxH"`` -> ``[--res WxH]``; a
  whole option there reads twice, and command() warns). Without it a flag whose default is None or
  REQUIRED shows a type hint (N, x,y,z, color, file, name, text, a|b|c), a bool flag shows
  ``[--name]`` (``[--no-name]`` when it is on by default), and any other flag shows its default value.
* ``synonyms``: {word: choice} for a choice arg (``{"middle": "center"}``); tool schemas list
  only the real choices.
* ``single``: vec3 given one number: "repeat" (2 -> 2,2,2, the default), "x" (2 -> 2,0,0, with a note:
  a step along x, like array's offset) or "error".
* ``unit``: "mm" for a float measured in millimetres (a lens): length units typed with the
  number ('5cm') are converted to that unit instead of metres.
* ``accepts``: for a flag, a test ``f(word) -> bool`` for a bare word that is plainly its value
  ('settings 1080p' -> --res 1080p); used for words no positional takes, and first for words typed after a
  value that names objects (up to three together: 'add cone --onto head front' / 'the front' -> --side, never
  the name slot). An article typed as its value goes when the word after it is plainly one ('--side the front').
* ``modifiers``: for a choice positional, words that only qualify a choice: next to an exact choice of
  the arg they are dropped with a note ('material ball shiny chrome' and '... chrome shiny' -> chrome);
  alone they are read as usual (a synonym, 'material ball shiny' -> glossy).
* ``numbers``: for a str (or text) arg the command reads itself, like add's size, or an obj arg that also takes
  a point (camera's --aim): up to this many numbers typed apart become one value, joined by single spaces
  ('add cube post 0.1 1' -> '0.1 1', '--size 4 4 0.1', 'size=4 4 0.1', '--aim 0 0 0.3'). One x / by / *
  between two numbers is skipped ('1.2 x 0.8'), brackets and a trailing comma are dropped ('(1.2, 0.8,
  0.05)'), a length unit after two or more numbers goes on each ('120 80 5 cm' -> '120cm 80cm 5cm'); a number
  with a comma inside ('0,5', a decimal) is never joined to another.
* ``hidden``: a flag that is read like any other (--x 1, --x=1, x=1) but never listed: usage, help, tool
  schemas and the cheat sheet leave it out, and a bare word naming it never sets it ('1.2 x 0.8', an object
  named x). For the words models carry over from other tools (add's x, y, z, width, depth, length).
* ``many``: for a flag that names objects and takes several (export's --obj, add's and move's --onto): a word
  naming objects after a trailing comma joins it as a list ('--onto leg, leg_2' -> 'leg,leg_2'), and for an obj
  flag so do the object names typed right after it ('--obj crate lantern' -> 'crate,lantern'); Scene.pick reads it.
  Object names left over right after such a value get "a list takes commas: <the line>" in the error.
* ``word_to``: for a bool flag, the arg a word typed right after it (or as its =value) goes to when the word is
  plainly a value of that arg and that arg is not set, with a note: text's --glow takes a colour ('--glow hotpink',
  '--glow=hot pink' -> --color hotpink); a word in capitals is display text, never taken.

A flag that names objects (an obj flag, or one with ``many``) drops an article typed as its value: '--onto the
table' -> table (unless an object is called 'the').

Type ``rest`` (a wrapper's pass-through, like recipe's values): the last positional; it takes every
token after the positionals before it exactly as typed (--flags and key=value are not read as the
wrapper's options), and the command gets them as one str quoted so that split_line(value) gives
the same tokens back (a quoted value stays one token). Tool schemas give it type string.

A free-text arg (type ``text``) arrives as a TextWords: the words joined by spaces (a plain str to every
other use) whose ``.parts`` are the tokens as typed ('text "BASS DROP" gold' -> parts ('BASS DROP', 'gold')).
A float typed as a percent ('10%') arrives as a Percent: the same float (0.1) to every other use, so a command
that reads a percent its own way can tell it apart ('cut rock bottom 10%': a tenth of its height).

A command function receives the parsed args by name. Missing args get the Arg's default
object itself (modules may compare it by identity); so do optional args typed as 'auto' or
'default' (not free text, and not a name an object in the scene has) and optional number /
x,y,z / colour args typed as their own usage label ('--at x,y,z', '--scale N'). Add a
``session`` parameter to get the cli Session, and a ``given`` parameter to get
frozenset(names of the args the user typed). A default that only stands for 'not given'
(a str default on a vec3 arg, or one equal to the type hint, 'obj' or 'file.*') is left out
of help and tool schemas, as None is. parse_ex() describes what the parser accepts.
"""
from __future__ import annotations

import difflib
import inspect
import math
import os
import re
import shlex
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from .scene import MODEL_EXTS, NAMED_COLORS, C3DError, Group, Scene, color_key, group_parts, group_word, parse_color

REQUIRED = object()

ARG_TYPES = ("obj", "str", "text", "float", "int", "vec3", "color", "choice", "path", "bool", "rest")

AUTO_WORDS = ("auto", "default")            # typed for an optional arg: its default
ALL_WORDS = ("all", "*", "everything")
PRONOUNS = ("it", "this", "that")           # in an object slot: the only object that fits
OBJ_LIST_ARGS = ("obj", "names", "objs", "objects")   # a text arg with these names holds object names
ARTICLES = ("the", "a", "an", "my")         # before an object, shape or name: dropped ('delete the rock')
TRUE_WORDS = ("1", "true", "yes", "on", "y")
FALSE_WORDS = ("0", "false", "no", "off", "n")
FLAG_WORDS = ("true", "false", "yes", "no", "on", "off", "1", "0")   # taken by a bool flag right before them

REGISTRY_WARNINGS: List[str] = []           # duplicate names etc. ('doctor' prints them; tests assert none)


def _key(s: str) -> str:
    return str(s).strip().lower().replace("-", "_")


@dataclass
class Arg:
    name: str
    type: str                     # one of ARG_TYPES
    help: str
    default: Any = REQUIRED       # REQUIRED = must be given
    choices: Optional[Sequence[str]] = None
    flag: bool = False            # True = only settable as --name/name=value (never positional)
    kinds: Optional[Sequence[str]] = None  # for type 'obj': allowed object kinds
    show: str = ""                # usage label, e.g. 'WxH' -> [--res WxH]
    synonyms: Optional[Dict[str, str]] = None  # choice args: other word -> the choice it means
    single: str = "repeat"        # vec3 given one number: 'repeat' (v,v,v), 'x' (v,0,0) or 'error'
    unit: str = ""                # float lengths: '' = metres, 'mm' = millimetres
    accepts: Optional[Callable[[str], bool]] = None   # flags: a bare word that is plainly this flag's value
    modifiers: Optional[Sequence[str]] = None   # choice args: words that only qualify a choice ('shiny chrome')
    numbers: int = 0              # str args: up to this many numbers typed apart are one value ('0.1 1')
    hidden: bool = False          # flags: read, never listed (usage, help, tool schemas, cheat sheet)
    many: bool = False            # object flags: names typed after the value join it as a list ('--obj a b')
    word_to: str = ""             # bool flags: the arg a word typed right after it goes to ('--glow hotpink')

    @property
    def required(self) -> bool:
        return self.default is REQUIRED

    def usage(self) -> str:
        if self.flag:
            if self.type == "bool":                # a bool that is on by default shows how to turn it off
                return f"[--no-{self.name}]" if self.default is True else f"[--{self.name}]"
            return f"[--{self.name} {self._flag_label()}]"
        label = self.show or self.name
        if not self.show:
            if self.type == "choice" and self.choices and len(self.choices) <= 8:
                label = "|".join(self.choices)
            if self.type == "vec3":
                label = f"{self.name}:x,y,z"
        return f"<{label}>" if self.required else f"[{label}]"

    def type_hint(self) -> str:
        """What to type for this arg when there is no default to show."""
        if self.type in ("int", "float"):
            return "N"
        if self.type == "choice" and self.choices and len(self.choices) <= 8:
            return "|".join(self.choices)
        return {"vec3": "x,y,z", "color": "color", "path": "file", "obj": "name", "str": "text",
                "text": "text", "rest": "words"}.get(self.type, self.name)

    def _flag_label(self) -> str:
        if self.show:
            return self.show
        if self.default is REQUIRED or self.default is None:
            return self.type_hint()
        return self._default_str()

    def _default_str(self) -> str:
        if self.default is REQUIRED or self.default is None:
            return self.name
        if isinstance(self.default, (tuple, list)):
            return ",".join(f"{v:g}" if isinstance(v, (int, float)) else str(v) for v in self.default)
        return str(self.default)


class TextWords(str):
    """A free-text value: the words joined by spaces, as a plain str shows them; .parts keeps the tokens as
    typed, so a command can tell 'text "BASS DROP" gold' (two tokens) from 'text BASS DROP gold' (three).
    str(value) gives a plain str (without .parts)."""
    parts: Tuple[str, ...] = ()

    def __new__(cls, text: str, parts: Sequence[str] = ()):
        s = super().__new__(cls, text)
        s.parts = tuple(str(p) for p in parts)
        return s


@dataclass
class Result:
    message: str
    data: Dict[str, Any] = field(default_factory=dict)
    files: List[str] = field(default_factory=list)   # files written (exports, renders)
    changed: Optional[bool] = None                   # override Command.mutates for this call


@dataclass
class Command:
    name: str
    group: str
    summary: str
    args: List[Arg]
    fn: Callable[..., Any]
    mutates: bool = True          # saves the scene afterwards (and makes an undo point)
    needs_scene: bool = True      # False for help/recipes listing etc.
    example: str = ""
    aliases: List[str] = field(default_factory=list)
    plugin: str = ""
    _wants: Optional[Tuple[bool, bool]] = field(default=None, repr=False, compare=False)
    # the command's own error for a needed positional left out: missing(arg name, kwargs so far, given) -> the
    # message, or None for the parser's ('rotate rock --about 0 0 0': give the turn too, with the point kept)
    missing: Optional[Callable[[str, Dict[str, Any], Any], Optional[str]]] = field(default=None, repr=False,
                                                                                   compare=False)
    # the command's own words after 'unknown option --<key>' (after OPTION_HINTS, before a close name): unknown(key as
    # typed, the line's tokens, scene) -> what to type instead, or None for the parser's ('size ball --thickness 0.1':
    # its size now and the one side)
    unknown: Optional[Callable[[str, Sequence[str], Any], Optional[str]]] = field(default=None, repr=False,
                                                                                  compare=False)
    # object_hint may offer 'for all of them: <cmd> all ...' for an unknown object word; False where 'all' would give
    # every object the same absolute value (size: the same sides)
    all_hint: bool = True

    def usage(self) -> str:
        return " ".join([self.name] + [a.usage() for a in self.args if not a.hidden])

    def help(self) -> str:
        lines = [f"{self.usage()}", f"  {self.summary}"]
        for a in self.args:
            if a.hidden:
                continue
            d = "" if a.required or a.default is None or _placeholder(a) else f" (default {a._default_str()})"
            ch = f"; one of: {', '.join(a.choices)}" if a.type == "choice" and a.choices else ""
            lines.append(f"  {a.name}: {a.help}{ch}{d}")
        if self.example:
            lines.append(f"  example: {self.example}")
        return "\n".join(lines)

    def wants(self) -> Tuple[bool, bool]:
        """(takes session, takes given): read once from the function's signature (follows functools.wraps)."""
        if self._wants is None:
            try:
                params = inspect.signature(self.fn).parameters
                named = {n for n, p in params.items()
                         if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)}
            except (TypeError, ValueError):
                code = getattr(self.fn, "__code__", None)
                named = set(code.co_varnames[:code.co_argcount + code.co_kwonlyargcount]) if code else set()
            arg_names = {a.name for a in self.args}
            self._wants = ("session" in named and "session" not in arg_names,
                           "given" in named and "given" not in arg_names)
        return self._wants


COMMANDS: Dict[str, Command] = {}
ALIASES: Dict[str, str] = {}
GROUP_ORDER = ["file", "shape", "text", "edit", "mesh", "rig", "color", "light", "camera",
               "points", "render", "photo", "recipe", "help"]


def _where(fn) -> str:
    mod = getattr(fn, "__module__", "") or "?"
    return mod.replace("chimera3d.", "")


def command(name: str, group: str, summary: str, args: Optional[List[Arg]] = None, mutates: bool = True,
            needs_scene: bool = True, example: str = "", aliases: Optional[List[str]] = None, plugin: str = "",
            missing: Optional[Callable[[str, Dict[str, Any], Any], Optional[str]]] = None,
            unknown: Optional[Callable[[str, Sequence[str], Any], Optional[str]]] = None, all_hint: bool = True):
    if len(summary) > 70:
        raise ValueError(f"summary for '{name}' is too long for small models ({len(summary)} > 70)")

    def deco(fn):
        cmd = Command(name=name, group=group, summary=summary, args=list(args or []), fn=fn, mutates=mutates,
                      needs_scene=needs_scene, example=example, aliases=list(aliases or []), plugin=plugin,
                      missing=missing, unknown=unknown, all_hint=all_hint)
        if name in COMMANDS or name in ALIASES:
            first = COMMANDS.get(name) or COMMANDS.get(ALIASES.get(name, ""))
            what = "command" if name in COMMANDS else f"an alias of {ALIASES[name]}"
            REGISTRY_WARNINGS.append(f"command '{name}' ({_where(fn)}) is already {what} "
                                     f"({_where(first.fn) if first else '?'}): kept the first")
            return fn
        for j, a in enumerate(cmd.args):
            for word, target in (a.synonyms or {}).items():
                if target not in (a.choices or []):
                    REGISTRY_WARNINGS.append(f"{name} --{a.name}: synonym '{word}' -> '{target}' is not a choice")
            if a.type == "rest" and (a.flag or any(not b.flag for b in cmd.args[j + 1:])):
                REGISTRY_WARNINGS.append(f"{name} {a.name}: a 'rest' arg must be the last positional (not a flag)")
            if a.single not in ("repeat", "x", "error"):
                REGISTRY_WARNINGS.append(f"{name} {a.name}: single='{a.single}' is not repeat, x or error")
            if a.show.strip().startswith(("[", "<", "-")):
                REGISTRY_WARNINGS.append(f"{name} {a.name}: show='{a.show}' is a whole option, which usage shows "
                                         f"twice: give only the value's label (show='WxH' -> [--res WxH])")
            if a.hidden and not a.flag:
                REGISTRY_WARNINGS.append(f"{name} {a.name}: hidden needs flag=True (a positional is always shown)")
            if a.numbers and a.type not in ("str", "text", "obj"):
                REGISTRY_WARNINGS.append(f"{name} {a.name}: numbers is for a str or text arg the command reads "
                                         f"itself, or an obj arg that takes a point too (not {a.type})")
            if a.many and (not a.flag or a.type not in ("obj", "str")):
                REGISTRY_WARNINGS.append(f"{name} {a.name}: many is for a flag that names objects (obj or str)")
            if a.word_to and (a.type != "bool" or not a.flag or a.word_to == a.name
                              or not any(b.name == a.word_to for b in cmd.args)):
                REGISTRY_WARNINGS.append(f"{name} {a.name}: word_to is for a bool flag and names another of its args "
                                         f"(not '{a.word_to}')")
        COMMANDS[name] = cmd
        kept = []
        for al in cmd.aliases:
            if al in COMMANDS or al in ALIASES:
                owner = al if al in COMMANDS else ALIASES[al]
                REGISTRY_WARNINGS.append(f"alias '{al}' of {name} is already used by {owner}: kept {owner}")
                continue
            ALIASES[al] = name
            kept.append(al)
        cmd.aliases = kept
        return fn
    return deco


def lookup(name: str) -> Optional[Command]:
    """The command with this exact name or alias ('_' = '-', any case), or None."""
    key = str(name).strip().lower().replace("_", "-")
    if key in COMMANDS:
        return COMMANDS[key]
    if key in ALIASES:
        return COMMANDS[ALIASES[key]]
    return None


# Verbs models type that are no command or alias. VERB_SYNONYMS mean exactly that command and run it when a
# session asks (with a note "read 'turn' as 'rotate'"); VERB_HINTS are close but not the same, so the error
# gives the line to type instead (lift: move rock 0,0,1).
VERB_SYNONYMS: Dict[str, str] = {
    "turn": "rotate", "copy": "duplicate", "clone": "duplicate", "reduce": "decimate", "optimize": "decimate",
    "optimise": "decimate", "erase": "delete", "enlarge": "scale", "grow": "scale", "split": "separate",
    "tint": "color", "colorize": "color", "colourize": "color", "recolour": "color", "screenshot": "render",
}
VERB_HINTS: Dict[str, str] = {
    "shrink": "scale", "smaller": "scale", "bigger": "scale", "larger": "scale", "downscale": "scale",
    "upscale": "scale", "lift": "up", "raise": "up", "elevate": "up", "lower": "down", "sink": "down",
    "place": "to", "put": "to", "position": "to", "shift": "by", "push": "by", "nudge": "by", "drag": "by",
    "offset": "by", "flip": "flip", "invert": "flip", "repair": "fix", "fix": "fix", "heal": "fix", "mend": "fix",
    "height": "fit", "tall": "fit", "make": "add", "build": "add", "smoothen": "smooth",
    "soften": "smooth", "drop": "ground", "floor": "ground", "land": "ground", "upright": "upright",
    "stand": "upright", "gif": "turntable",
}


def _verb_line(word: str, rest: Sequence[str]) -> Optional[str]:
    """What to type for a VERB_HINTS word, from the rest of the line as typed: 'lift rock 1' -> 'move rock 0,0,1'."""
    kind = VERB_HINTS.get(word)
    if kind is None:
        return None
    words = [str(t) for t in rest if not str(t).startswith("-")]
    nums = []
    for t in words:
        try:
            nums.append(number(t))
        except (ValueError, OverflowError):
            pass
    obj = next((t for t in words if t.lower() not in ARTICLES and not _BARE_NUM_RE.match(t)
                and not _looks_like(Arg("v", "float", ""), t)), "")
    o = f" {obj}" if obj else ""
    n = nums[0] if nums else None
    if kind == "scale":
        f = n if n and n > 0 else (0.5 if word in ("shrink", "smaller", "downscale") else 2)
        if word in ("shrink", "smaller", "downscale") and f > 1:
            f = 1 / f                                 # 'shrink rock 2': half the size
        return f"scale{o} {_g(round(f, 4))} (0.5 = half, 2 = double)"
    if kind in ("up", "down"):
        d = abs(n) if n else 1
        return f"move{o} 0,0,{_g(d if kind == 'up' else -d)} (z is up, metres)"
    if kind == "to":
        return f"move{o} --to x,y,z (a place in metres; z is up)"
    if kind == "by":
        return f"move{o} x,y,z (by metres; z is up)"
    if kind == "flip":
        x = obj or "<obj>"
        return f"normals {x} flip (inside out), mirror {x} x (mirror image) or rotate {x} y 180 (upside down)"
    if kind == "fix":
        return f"recipe fix {obj or '<obj or file>'} (clean, weld, fill holes, normals, then export it)"
    if kind == "fit":
        return f"fit{o} {_g(n) if n else 'N'} (its size in metres; add height to set the height)"
    if kind == "add":
        shape = next((t for t in words if t.lower() not in ARTICLES), "cube")
        return f"add {shape} (shapes: cube sphere cylinder cone torus plane ...), or text <words>"
    if kind == "upright":
        x = obj or "<obj>"
        return f"upaxis {x} y (it was made Y-up), then ground {x}"
    return f"{kind}{o}"


def find_command(name: str, rest: Optional[Sequence[str]] = None, notes: Optional[List[str]] = None) -> Command:
    """The command a typed word names: its name or an alias ('_' = '-', any case). With a notes list (a session
    running a line) a VERB_SYNONYMS word runs its command and adds "read 'turn' as 'rotate'". Unknown words
    raise a C3DError with the line to type for a VERB_HINTS word (rest = the words after it), else the
    nearest names."""
    cmd = lookup(name)
    if cmd is not None:
        return cmd
    key = name.strip().lower().replace("_", "-")
    syn = VERB_SYNONYMS.get(key)
    if syn is not None and syn in COMMANDS:
        if notes is not None:
            notes.append(f"read '{name}' as '{syn}'")
            return COMMANDS[syn]
        raise C3DError(f"unknown command '{name}'. did you mean: {syn}? run 'help {syn}'")
    line = _verb_line(key, rest or ())
    if line is not None:
        raise C3DError(f"unknown command '{name}'. use: {line}")
    close = difflib.get_close_matches(key, list(COMMANDS) + list(ALIASES), n=3, cutoff=0.6)
    close = [ALIASES.get(c, c) for c in close]
    hint = f" did you mean: {', '.join(dict.fromkeys(close))}?" if close else ""
    raise C3DError(f"unknown command '{name}'.{hint} run 'help' for the list")


# --------------------------------------------------------------------------
# numbers
# --------------------------------------------------------------------------
# float: 5mm 50cm 2m 1km (-> metres), 30%, 90deg / 90 degrees / 90°, 2x or x2, 1.5s, 128bpm, 512px,
#        20,000 (thousands), 0,5 or 12,25 (decimal comma)
# int:   50k, 1.5m (millions), 20,000, 512px, 3x
# never: nan, inf or anything that is not finite

_NUM_RE = re.compile(r"^([-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:e[-+]?\d+)?)\s*(\S*)$")
_THOUSANDS_RE = re.compile(r"^[-+]?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?$")
_DEC_COMMA_RE = re.compile(r"^[-+]?(?:\d+,\d{1,2}|0,\d+)$")
_LENGTHS = {"mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0}
UNIT_WORDS: Dict[str, str] = {
    "mm": "mm", "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "cm": "cm", "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm",
    "m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "km": "km", "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "%": "%", "percent": "%", "pct": "%",
    "deg": "deg", "degs": "deg", "degree": "deg", "degrees": "deg", "°": "deg",
    "s": "s", "sec": "s", "secs": "s", "second": "s", "seconds": "s",
    "bpm": "bpm", "px": "px", "pixel": "px", "pixels": "px", "fps": "fps", "x": "x", "times": "x",
    "k": "k",
}
FLOAT_HINT = "use a number like 2, 0.5, 30%, 5cm"
INT_HINT = "use a whole number like 2, 24 or 50k"


def number(tok: Any, kind: str = "float", unit: str = "") -> float:
    """Read one number typed by a model; raises ValueError when it is not one (or not finite).
    kind 'float' (lengths -> metres, or millimetres with unit='mm') or 'int' (k / m multipliers)."""
    if isinstance(tok, bool):
        raise ValueError(tok)
    if isinstance(tok, (int, float)):
        v = float(tok)
        if not math.isfinite(v):
            raise ValueError(tok)
        return v
    t = str(tok).strip().lower().replace("×", "x").replace("º", "°")
    t = re.sub(r"(?<=\d)_(?=\d)", "", t)
    times = t.startswith("x") and len(t) > 1          # 'x2' = two times
    if times:
        t = t[1:]
    m = _NUM_RE.match(t)
    if not m:
        raise ValueError(tok)
    num, suffix = m.group(1), m.group(2)
    if times and suffix:
        raise ValueError(tok)
    if "," in num:
        if _THOUSANDS_RE.match(num):
            num = num.replace(",", "")
        elif kind == "float" and _DEC_COMMA_RE.match(num):
            num = num.replace(",", ".")
        else:
            raise ValueError(tok)
    v = float(num)
    u = UNIT_WORDS.get(suffix) if suffix else ""
    if u is None:
        raise ValueError(tok)
    if kind == "int":
        if u == "k":
            v *= 1e3
        elif u == "m":
            v *= 1e6
        elif u not in ("", "x", "px", "fps", "bpm"):
            raise ValueError(tok)
    else:
        if u in _LENGTHS:
            v = v * _LENGTHS[u] / _LENGTHS.get(unit or "m", 1.0)
        elif u == "%":
            v /= 100.0
        elif u not in ("", "x", "deg", "s", "bpm", "px", "fps"):
            raise ValueError(tok)
    if not math.isfinite(v):
        raise ValueError(tok)
    return v


def length_word(tok: Any) -> bool:
    """A number typed with a length unit ('3m', '50cm', '2metres'): an Arg.accepts test for a size flag
    ('photo cat.png 3m' -> --size 3m)."""
    m = _NUM_RE.match(str(tok).strip().lower())
    return bool(m) and UNIT_WORDS.get(m.group(2)) in _LENGTHS


def _num(tok: str, what: str) -> float:
    """A float or a C3DError naming the arg (kept for modules written against the first registry)."""
    try:
        return number(tok, "float")
    except (ValueError, OverflowError):
        raise C3DError(f"{what}: '{tok}' is not a number. {FLOAT_HINT}")


class Percent(float):
    """A float arg typed as a percent ('10%', '10 percent' -> Percent(0.1)): the same number as ever (already a
    share) to every command, and one that reads a percent its own way can tell it apart ('cut rock bottom 10%' is
    a tenth of its height, not 10 cm)."""


def _typed_percent(tok: Any) -> bool:
    """tok is a number typed with a percent sign or word ('10%', '10pct'), read as number() reads it."""
    m = _NUM_RE.match(re.sub(r"(?<=\d)_(?=\d)", "", str(tok).strip().lower()))
    return bool(m) and UNIT_WORDS.get(m.group(2)) == "%"


def _to_float(arg: Arg, value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            raise C3DError(f"{arg.name}: '{value}' is not a number. {FLOAT_HINT}")
        return value
    try:
        v = number(value, "float", arg.unit)
    except (ValueError, OverflowError):
        raise C3DError(f"{arg.name}: '{value}' is not a number. {FLOAT_HINT}")
    return Percent(v) if _typed_percent(value) else v


def _to_int(arg: Arg, value: Any) -> int:
    try:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not math.isfinite(float(value)):
                raise ValueError(value)
            return int(value)
        return int(round(number(value, "int")))
    except (ValueError, OverflowError):
        raise C3DError(f"{arg.name}: '{value}' is not a number. {INT_HINT}")


def _to_vec3(arg: Arg, value: Any) -> Tuple[float, float, float]:
    if isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        s = str(value).strip().strip("()[]{}")
        parts = [p for p in re.split(r"[,;\s]+", s) if p]
    vals = []
    for p in parts:
        try:
            vals.append(number(p, "float", arg.unit))
        except (ValueError, OverflowError, TypeError):
            raise C3DError(f"{arg.name}: '{p}' is not a number. use 3 numbers like 0,0,1")
    if len(vals) == 1:
        if arg.single == "error":
            raise C3DError(f"{arg.name}: give 3 numbers x,y,z like {_g(vals[0])},0,0 (got '{value}')")
        vals = [vals[0], 0.0, 0.0] if arg.single == "x" else vals * 3
    if len(vals) != 3:
        raise C3DError(f"{arg.name}: need 3 numbers like 0,0,1 (got '{value}')")
    return tuple(vals)


def _numberish(tok: Any) -> bool:
    """A number as a float or a count reads it: '10%', '0.5', '2m', '5000', '5k'."""
    for kind in ("float", "int"):
        try:
            number(tok, kind)
            return True
        except (ValueError, OverflowError):
            pass
    return False


def _one_number(value: Any) -> bool:
    """A vec3 value typed as one number ('2', '2m'), not three."""
    if isinstance(value, (list, tuple)):
        return len(value) == 1
    return len([p for p in re.split(r"[,;\s]+", str(value).strip().strip("()[]{}")) if p]) == 1


def _g(x: float) -> str:
    return f"{x:g}"


def _color_word(tok: Any) -> bool:
    """A colour typed on purpose: a name ('dark blue' and 'dark-blue' too), #hex, r,g,b, or bare hex with a
    digit in it ('bed' is a word)."""
    s = str(tok).strip().lower()
    if color_key(s) in NAMED_COLORS:
        return True
    bare = s.lstrip("#")
    if not s.startswith("#") and "," not in s and not any(ch.isdigit() for ch in bare):
        return False
    try:
        parse_color(s)
    except C3DError:
        return False
    return True


def _exact_choice(arg: Arg, tok: Any) -> Optional[str]:
    """The choice a word names exactly (any case, '-' = '_') or by a synonym, else None."""
    k = _key(tok)
    for c in arg.choices or []:
        if _key(c) == k:
            return c
    for word, target in (arg.synonyms or {}).items():
        if _key(word) == k:
            return target
    return None


def _modifier(arg: Arg, tok: Any) -> bool:
    """tok is one of the arg's modifiers: a word that only qualifies a choice ('shiny' next to 'chrome')."""
    return bool(arg.modifiers) and _key(tok) in {_key(m) for m in arg.modifiers}


def _choice(arg: Arg, value: Any, notes: Optional[List[str]], fuzzy: bool = True) -> str:
    c = _exact_choice(arg, value)
    if c is not None:
        return c
    if fuzzy:
        pool = {str(ch).lower(): ch for ch in arg.choices or []}
        for word, target in (arg.synonyms or {}).items():
            pool.setdefault(str(word).lower(), target)
        close = difflib.get_close_matches(str(value).strip().lower(), list(pool), n=1, cutoff=0.5)
        if close:
            c = pool[close[0]]
            if notes is not None:
                notes.append(f"read '{value}' as '{c}'")
            return c
    raise C3DError(f"{arg.name}: '{value}' is not one of {', '.join(arg.choices or [])}")


def _convert(arg: Arg, value: Any, scene: Optional[Scene], notes: Optional[List[str]]) -> Any:
    if value is None:
        return None
    t = arg.type
    if t in ("str", "text", "path", "obj"):
        return str(value)
    if t == "float":
        return _to_float(arg, value)
    if t == "int":
        return _to_int(arg, value)
    if t == "bool":
        if isinstance(value, bool):
            return value
        s = str(value).strip().lower()
        if s in TRUE_WORDS:
            return True
        if s in FALSE_WORDS:
            return False
        raise C3DError(f"{arg.name}: use true or false, not '{value}'")
    if t == "vec3":
        v = _to_vec3(arg, value)
        if arg.single == "x" and notes is not None and v[1] == 0 and v[2] == 0 and _one_number(value):
            notes.append(f"read '{value}' as {_g(v[0])},0,0: a step along x")
        return v
    if t == "color":
        parse_color(value)          # validate now: "bad color '...'. use a name like red or gold, ..."
        return value
    if t == "choice":
        return _choice(arg, value, notes)
    if t == "rest":                 # tokens -> one str that split_line() turns back into the same tokens
        return value if isinstance(value, str) else shlex.join(str(v) for v in value)
    raise C3DError(f"internal: unknown arg type {t}")


def convert(arg: Arg, value: Any, scene: Optional[Scene]) -> Any:
    return _convert(arg, value, scene, None)


def _looks_like(arg: Arg, tok: str) -> bool:
    try:
        if arg.type in ("float", "int"):
            number(tok, arg.type, arg.unit)
            return True
        if arg.type in ("vec3", "color", "choice", "bool"):
            convert(arg, tok, None)
            return True
    except (C3DError, ValueError, OverflowError):
        return False
    return arg.type in ("str", "text", "path")


def _fits_exactly(arg: Arg, tok: str) -> bool:
    """tok is plainly a value of this arg: a number, 3 numbers, a colour, an exact choice or a true/false word.
    (str, text, path and obj args take any word, so they never fit 'exactly'.)"""
    t = arg.type
    try:
        if t in ("float", "int"):
            number(tok, t, arg.unit)
            return True
        if t == "vec3":
            _to_vec3(arg, tok)
            return True
    except (C3DError, ValueError, OverflowError):
        return False
    if t == "color":
        return _color_word(tok)
    if t == "choice":
        return _exact_choice(arg, tok) is not None
    if t == "bool":
        return str(tok).strip().lower() in TRUE_WORDS + FALSE_WORDS
    return False


def _is_auto(arg: Arg, tok: Any, names: Sequence[str] = ()) -> bool:
    """'auto' / 'default' typed for an optional arg -> use its default object. Not for free text (the words
    are the value), a choice that has the word as a real choice, or an object or name arg when an object
    in the scene has that name (names: the scene's object names, lower case)."""
    if arg.required or not isinstance(tok, str):
        return False
    s = tok.strip().lower()
    if s not in AUTO_WORDS:
        # its usage label typed back ('--at x,y,z', '--fps N', '--color color'): not a value either
        echo = s.strip("<>[]()")
        return arg.type in ("int", "float", "vec3", "color") and bool(echo) and \
            echo in {arg.type_hint().lower(), arg.show.lower()} - {""}
    if arg.type in ("text", "rest"):
        return False
    if arg.type in ("str", "path", "obj") and tok.strip().lower() in names:
        return False
    return not (arg.type == "choice" and _exact_choice(arg, tok) is not None)


def _placeholder(arg: Arg) -> bool:
    """A default that only stands in for 'not given' and shows what to type ('x,y,z' for a point, 'obj',
    'file.wav'): help and tool schemas leave '(default ...)' off for it, as for None."""
    d = arg.default
    if arg.required or d is None or not isinstance(d, str):
        return False
    s = str(d).strip().lower()
    if arg.type == "vec3":                       # a real vec3 default is three numbers
        return True
    return s in (arg.type_hint().lower(), arg.type, arg.name.lower()) or (arg.type == "path" and s.startswith("file."))


_BARE_NUM_RE = re.compile(r"^[-+]?(?:\d[\d,_]*\.?\d*|\.\d+)(?:e[-+]?\d+)?$")


def _with_unit(arg: Arg, raw: Any, word: Any) -> Optional[str]:
    """'2' + 'm' -> '2m' when a bare number and a unit word typed apart read as one value of this arg
    (float, int, or a str the command reads itself, like add's sizes); never the k / m multipliers of
    whole numbers ('3 m' copies is not 3 million) and never a lone x (an axis)."""
    if arg.type not in ("float", "int", "str") or not isinstance(raw, str) or not _BARE_NUM_RE.match(raw.strip()):
        return None
    w = str(word).strip().lower().replace("º", "°")
    u = UNIT_WORDS.get(w)
    if u is None or u in ("x", "k") or (arg.type == "int" and u == "m"):   # (a lone x is an axis)
        return None
    joined = raw.strip() + w
    try:
        number(joined, "float" if arg.type == "str" else arg.type, arg.unit)
    except (ValueError, OverflowError):
        return None
    return joined


# --------------------------------------------------------------------------
# parsing a command line
# --------------------------------------------------------------------------

# An unknown option -> the options it most likely means, tried in order against the command's own
# ('render --res' -> --size, 'photo --width' -> --size, 'settings --resolution' -> --res).
OPTION_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "res": ("size",), "resolution": ("res", "size"), "width": ("size",), "height": ("size",),
    "dimensions": ("res", "size"), "dims": ("res", "size"), "px": ("size",), "pixels": ("size",),
    "framerate": ("fps",), "frame_rate": ("fps",), "rate": ("fps",), "length": ("seconds", "bars", "end"),
    "duration": ("seconds", "end"), "time": ("seconds",), "secs": ("seconds",), "sec": ("seconds",),
    "colour": ("color",), "col": ("color",), "tempo": ("bpm",), "beats": ("bpm",),
    "position": ("at", "to"), "pos": ("at", "to"), "location": ("at", "to"), "loc": ("at", "to"),
    "look": ("aim",), "lookat": ("aim",), "look_at": ("aim",), "intensity": ("power", "strength"),
    "brightness": ("power", "strength"), "energy": ("power",), "quality": ("detail", "samples"),
    "output": ("out", "file"), "type": ("format", "kind"), "count": ("points", "frames", "max"),
    "thickness": ("depth",), "thick": ("depth",), "extrude": ("depth",), "extrusion": ("depth",),
    "base": ("slab",), "platform": ("slab",), "pedestal": ("slab",), "plinth": ("slab",), "floor": ("slab",),
}

# Option names that mean one option outright, whatever the command: read as it, with a note ("read --look-at as
# --aim"), when exactly one of the targets is an arg of the command (never a hidden one), the key is no arg of
# its own, the target is not typed in the line too, and the value converts for it (a bare key=value only when
# the value plainly is one: 'text to=be' keeps its words). Otherwise the hint stays ("did you mean --at?").
# A curated subset of OPTION_SYNONYMS (plus to, target, aim_at, point_at, pivot, around, and the glow words: text
# --neon, --emissive -> --glow): never width, height, res, px or pixels for a size (pixels in render and photo,
# metres in add, text and fit), never length (bars or seconds) or beats.
OPTION_READS: Dict[str, Tuple[str, ...]] = {
    "colour": ("color",), "col": ("color",),
    "look": ("aim",), "lookat": ("aim",), "look_at": ("aim",), "aim_at": ("aim",), "point_at": ("aim",),
    "target": ("aim",), "to": ("at",),
    "position": ("at", "to"), "pos": ("at", "to"), "location": ("at", "to"), "loc": ("at", "to"),
    "framerate": ("fps",), "frame_rate": ("fps",), "rate": ("fps",), "tempo": ("bpm",),
    "thickness": ("depth",), "thick": ("depth",), "extrude": ("depth",), "extrusion": ("depth",),
    "intensity": ("power", "strength"), "brightness": ("power", "strength"), "energy": ("power",),
    "type": ("format", "kind"), "output": ("out", "file"), "resolution": ("res",),
    "dims": ("size", "res"), "dimensions": ("size", "res"),
    "duration": ("seconds",), "time": ("seconds",), "secs": ("seconds",), "sec": ("seconds",),
    "count": ("points", "frames"), "pivot": ("about",), "around": ("about",),
    "neon": ("glow",), "glowing": ("glow",), "glows": ("glow",), "emissive": ("glow",), "emission": ("glow",),
    "luminous": ("glow",),
}


def _read_target(by_key: Dict[str, "Arg"], key: str) -> Optional["Arg"]:
    """The arg an OPTION_READS key stands for among a command's args (by _key): exactly one of its targets is one
    (a hidden arg is never a target), and the key is no arg (nor --no-<bool>) of its own; else None."""
    k = _key(key)
    if k in by_key or (k.startswith("no_") and k[3:] in by_key and by_key[k[3:]].type == "bool"):
        return None
    hits = [by_key[t] for t in OPTION_READS.get(k, ()) if t in by_key and not by_key[t].hidden]
    return hits[0] if len(hits) == 1 else None


_NUM_JOINERS = ("x", "by", "*", "×")      # '1.2 x 0.8': one of these between two numbers is skipped


def _plain_num(tok: Any) -> Optional[str]:
    """tok as a plain number that may be joined to others typed apart ('0.1', '25cm', '(1.2,', '0.05)'), with
    brackets and one trailing comma dropped; None for anything else, a number with a comma inside too ('0,5'
    is a decimal, '1,000' a thousand) and an option."""
    s = str(tok).strip()
    if s.startswith("--"):
        return None
    s = s.strip("()[]{}")
    if s.endswith(","):
        s = s[:-1].strip("()[]{}")
    if not s or "," in s:
        return None
    return s if (_BARE_NUM_RE.match(s) or length_word(s)) else None


def _gather_numbers(first: Any, after: Sequence[Any], n: int) -> Tuple[Optional[str], int]:
    """Up to n numbers typed apart, from first on (an Arg.numbers value): '0.1' + ['1', 'box'] -> ('0.1 1', 1);
    one x / by / * between two numbers is skipped, and a length unit after two or more bare numbers goes on each
    ('120 80 5 cm' -> '120cm 80cm 5cm'). -> (the value joined by spaces, tokens of after used), or (None, 0)
    when first is no plain number or no second number follows."""
    p = _plain_num(first)
    if p is None or n < 2:
        return None, 0
    got, used = [p], 0
    while len(got) < n and used < len(after):
        q = _plain_num(after[used])
        if q is not None:
            got.append(q)
            used += 1
            continue
        if str(after[used]).strip().lower() in _NUM_JOINERS and used + 1 < len(after) \
                and _plain_num(after[used + 1]) is not None:
            got.append(_plain_num(after[used + 1]))
            used += 2
            continue
        break
    if len(got) < 2:
        return None, 0
    if used < len(after):
        u = UNIT_WORDS.get(str(after[used]).strip().lower())
        if u in _LENGTHS and all(_BARE_NUM_RE.match(g) for g in got):
            got = [g + u for g in got]
            used += 1
    return " ".join(got), used


# An unknown option with no counterpart: what to type instead, per (command, option).
OPTION_HINTS: Dict[Tuple[str, str], str] = {
    ("text", "lines"): "put | where a new line starts, like: text \"NIGHT|SHIFT\"",
    ("text", "line"): "put | where a new line starts, like: text \"NIGHT|SHIFT\"",
    ("text", "newline"): "put | where a new line starts, like: text \"NIGHT|SHIFT\"",
    ("text", "rows"): "put | where a new line starts, like: text \"NIGHT|SHIFT\"",
}

_SECONDS_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(s|sec|secs|second|seconds|min|mins|minute|minutes)$")


def _seconds(tok: Any) -> Optional[float]:
    """'30s', '30 sec', '1.5min', '2:15' -> seconds; None for anything else."""
    t = str(tok).strip().lower()
    m = _SECONDS_RE.match(t)
    if m:
        return float(m.group(1)) * (60.0 if m.group(2).startswith("min") else 1.0)
    m = re.fullmatch(r"(\d+):([0-5]\d)", t)
    return float(int(m.group(1)) * 60 + int(m.group(2))) if m else None


def _accepts(arg: Arg, tok: Any) -> bool:
    """arg.accepts(tok), False when it says no or fails."""
    try:
        return bool(arg.accepts(str(tok)))
    except Exception:  # noqa: BLE001 - a test written in a command module must never break parsing
        return False


def _takes_all(a: Optional[Arg]) -> bool:
    """An object arg whose help says it takes 'all' (every object)."""
    return a is not None and a.type == "obj" and "all" in (a.help or "").lower().replace("'", " ").split()


def _no_object(cmd: "Command", tok: str, scene: Scene, kinds, value: bool = False,
               tokens: Sequence[str] = (), takes_all: bool = False) -> C3DError:
    """The error for an object word that names no object. value=True: the word is a value for a later
    arg, so the object was left out: show the line with the object put first (and with 'all' first when
    the arg takes it and several objects fit: 'decimate all 10%')."""
    objs = list(scene.objects.values())
    if not objs:
        return C3DError(f"{cmd.name}: no object named '{tok}'; the scene is empty. add, text or import "
                        f"something first. usage: {cmd.usage()}")
    names = [o.name for o in objs if not kinds or o.kind in kinds]
    if not names:                                # nothing of the kind this command works on
        have = ", ".join(f"{o.name} ({o.kind})" for o in objs[:10]) + (f" (+{len(objs) - 10} more)"
                                                                     if len(objs) > 10 else "")
        return C3DError(f"{cmd.name} works on {'/'.join(kinds)} and the scene has none: {have}. "
                        f"usage: {cmd.usage()}")
    shown = ", ".join(names[:10]) + (f" (+{len(names) - 10} more)" if len(names) > 10 else "")
    if value:
        # the line again with the object first: an object (or 'all') the line names elsewhere, else the first
        # one; object-like words in the wrong place ('Camra' for a command that cannot use a camera) are left out
        fit_low = {n.lower(): n for n in names}
        all_low = list({o.name.lower() for o in objs})
        first, rest = None, []
        for t in tokens:
            tl = str(t).strip().lower()
            if t != tok:
                near = difflib.get_close_matches(tl, list(fit_low), n=1, cutoff=0.75)
                if first is None and (tl in fit_low or near or tl in ALL_WORDS):
                    first = fit_low.get(tl) or (fit_low[near[0]] if near else t)
                    continue
                if tl in fit_low or difflib.get_close_matches(tl, all_low, n=1, cutoff=0.75):
                    continue
            rest.append(t)
        line = " ".join([cmd.name, first or names[0]] + [shlex.quote(t) for t in rest])
        if first is None and takes_all and len(names) > 1:          # 'decimate 10%' with rock and statue
            every = " ".join([cmd.name, "all"] + [shlex.quote(t) for t in rest])
            return C3DError(f"{cmd.name}: which object? '{tok}' is not one. objects: {shown}. put one first, "
                            f"or all for every object, like: {every} (or {line})")
        return C3DError(f"{cmd.name}: which object? '{tok}' is not one. objects: {shown}. put it first, "
                        f"like: {line}")
    low = {n.lower(): n for n in scene.objects}
    close = [low[c] for c in difflib.get_close_matches(str(tok).lower(), list(low), n=3, cutoff=0.6)]
    hint = f" did you mean {' or '.join(close)}?" if close else ""
    came = scene.from_file(tok)                  # 'robot_on_slab.glb': the file robot came from
    if came:
        return C3DError(f"{cmd.name}: no object named '{tok}': that is the file "
                        f"{', '.join(o.name for o in came[:6])} came from. objects: {shown}. usage: {cmd.usage()}")
    return C3DError(f"{cmd.name}: no object named '{tok}'.{hint} objects: {shown}. usage: {cmd.usage()}")


def _objects_named(scene: Scene, value: Any) -> Set[str]:
    """The scene objects a typed value names, lower case: an object's name ('head'), or a list, range or wildcard
    every part of which names objects ('post..post_6', 'leg*', 'a,b', 'a and b' or 'a b' in one word: Scene.is_group,
    Scene.pick); empty for anything else (a number, a point, 'all', a word that names nothing, 'the box')."""
    if not isinstance(value, str) or not value.strip():
        return set()
    w = value.strip()
    low = {n.lower() for n in scene.objects}
    if w.lower() in low:
        return {w.lower()}
    if not scene.is_group(w) or any(p.strip().lower() in ALL_WORDS for p in group_parts(w)):
        return set()
    try:
        return {o.name.lower() for o in scene.pick(w)}
    except C3DError:
        return set()


def _named_elsewhere(cmd: "Command", a: "Arg", kwargs: Dict[str, Any], names: Sequence[str],
                     scene: Scene) -> Set[str]:
    """The objects (lower case) another typed value of the line names, out of names: 'move --onto head' names head,
    which can be no part of what the line moves."""
    out: Set[str] = set()
    for b in cmd.args:
        if b is not a and b.name in kwargs:
            out |= _objects_named(scene, kwargs[b.name])
    return out & {n.lower() for n in names}


def _missing_object(cmd: "Command", a: "Arg", kwargs: Dict[str, Any], given, scene: Scene) -> C3DError:
    """The error for a needed object left out when the scene does not settle it (none fits, or several): it says
    the scene is empty, what the command works on, or names the objects with the line to type, the first one put
    in ('array --count 6 --offset 0.5,0,0' -> like: array post 6 0.5,0,0, and 'or all' when the arg takes it).
    When another typed value names objects ('move --onto head --side front'), the line puts in the last other
    object (the part added last: the nose), or <obj>, and offers no 'all', which would take the head too."""
    head = f"{cmd.name}: missing <{a.name}> ({a.help})"
    tail = f"usage: {cmd.usage()}" + (f"  example: {cmd.example}" if cmd.example else "")
    objs = list(scene.objects.values())
    if not objs:
        return C3DError(f"{head}, and the scene is empty: add, text or import something first. {tail}")
    names = [o.name for o in objs if not a.kinds or o.kind in a.kinds]
    if not names:
        have = ", ".join(f"{o.name} ({o.kind})" for o in objs[:10]) + (f" (+{len(objs) - 10} more)"
                                                                     if len(objs) > 10 else "")
        return C3DError(f"{head}. {cmd.name} works on {'/'.join(a.kinds)} and the scene has none: {have}. {tail}")
    shown = ", ".join(names[:10]) + (f" (+{len(names) - 10} more)" if len(names) > 10 else "")
    typed = {k: v for k, v in kwargs.items() if k in given}
    named = _named_elsewhere(cmd, a, typed, names, scene)
    if named:                                     # (never the object --onto or --aim names: none moves onto itself)
        rest = [n for n in names if n.lower() not in named]
        like = _filled_line(cmd, a, kwargs, given, fill=rest[-1] if rest else f"<{a.name}>")
        return C3DError(f"{head}. objects: {shown}. like: {like}. {tail}")
    like = _filled_line(cmd, a, kwargs, given, fill=names[0])
    every = f" (or all: {_filled_line(cmd, a, kwargs, given, fill='all')})" if _takes_all(a) else ""
    return C3DError(f"{head}. objects: {shown}. like: {like}{every}. {tail}")


def _file_name_shared(scene: Scene, name: str, kinds) -> Optional[str]:
    """For a word that is the name several objects had in their files ('asset' in crate.glb and lantern.glb): which
    they are, to say which is meant -> "'asset' is what crate.glb and lantern.glb call their parts: say which:
    crate, lantern"; None when fewer than two objects had that name."""
    low = str(name).strip().lower()
    shared = [o for o in scene.objects.values() if isinstance(o.meta, dict) and (not kinds or o.kind in kinds)
              and str(o.meta.get("name_in_file") or "").strip().lower() == low]
    if len(shared) < 2:
        return None
    files = list(dict.fromkeys(str(o.meta.get("file")) for o in shared if o.meta.get("file")))
    who = " and ".join(files[:4]) if files else f"{len(shared)} files"
    return f"'{name}' is what {who} call their parts: say which: {', '.join(o.name for o in shared[:10])}"


_CAMERA_WORD = re.compile(r"(?:(?:the|my|main|front|new)[_ -]?)?(?:cam|camera)s?[_-]?\d*")
_LIGHT_WORD = re.compile(r"(?:(?:the|my|main|key|fill|rim|back|top|warm|cool|soft|point|area|spot|sun)[_ -]?)?"
                         r"(?P<w>light|lamp|spotlight|sunlight|spot|sun)s?[_-]?\d*")


_ROLE_LIGHTS = ("key", "fill", "rim")             # a light's role, as light names it: a light word next to a light


def _rig_word(name: str, scene: Optional[Scene] = None) -> Optional[str]:
    """'camera' or 'light' when a word names one plainly (camera, cam, Camera1; light, lamp, sun, spot, key_light,
    warm_light; key, fill or rim when the scene has a light: the light command's own names), else None."""
    w = str(name or "").strip().lower()
    if _CAMERA_WORD.fullmatch(w):
        return "camera"
    if _LIGHT_WORD.fullmatch(w) or (w in _ROLE_LIGHTS and scene is not None and
                                    any(o.kind == "light" for o in scene.objects.values())):
        return "light"
    return None


def _mesh_meant(scene: Scene, name: str, message: str) -> bool:
    """The word may name a part, not a light or a camera: a part's name holds it (camera_body, lamp_post for lamps) or
    it holds a part's name (suns: sun), or the error's 'did you mean' names a part close to it (never one that only
    shares a few letters: ball for fill)."""
    w = str(name or "").strip().lower()
    stem = w[:-1] if w.endswith("s") and len(w) > 3 else w
    geo = {o.name.lower() for o in scene.objects.values() if o.kind in ("mesh", "points", "splats")}
    m = re.search(r"did you mean ([^?]+)\?", str(message))
    said = {s.strip().lower() for s in re.split(r",|\bor\b", m.group(1))} if m else set()
    return bool(stem) and any(stem in g or (len(g) >= 3 and g in w) or (
        g in said and difflib.SequenceMatcher(None, w, g).ratio() >= 0.75) for g in geo)


def _camera_or_light_hint(cmd: "Command", tokens: Sequence[str], kwargs: Dict[str, Any], scene: Scene,
                          name: str, message: str = "") -> Optional[str]:
    """A camera or light word that names no object ('move camera -4,0,0', 'move light 0,0,2', 'rotate cam z 90'): never
    'all' (the meshes), but the camera or light there is ('the camera is Camera', and for move and rotate, which take
    one, the line as typed with its name: 'move Camera -4,0,0'), or, for move and rotate, the line that adds one, at
    the point a move gives ('camera --at -4,0,0 --aim ball', 'light point light --at 0,0,2 --aim ball': named by the
    word, so the next line finds it). '' when it is such a word with nothing to offer, or when it may name a part
    (_mesh_meant: 'move lamp ...' next to a lamp_post; the error's own words say which) or stands it on one (--onto);
    None for other words."""
    what = _rig_word(name, scene)
    toks = [str(t) for t in tokens]
    if what is None or not any(x.type == "obj" and not x.flag and kwargs.get(x.name) == name for x in cmd.args):
        return None                                      # (the object the line acts on, never an --aim or --obj)
    if _mesh_meant(scene, name, message) or kwargs.get("onto") is not None:
        return ""
    have = [o for o in scene.objects.values() if o.kind == what]
    if have:
        i = toks.index(name) if name in toks else -1
        line = " ".join([cmd.name] + [shlex.quote(have[0].name) if j == i else shlex.quote(t)
                                      for j, t in enumerate(toks)])
        names = [o.name for o in have[:6]]
        who = (f"the {what} is {names[0]}" if len(names) == 1 else
               f"the {what}s are {', '.join(names[:-1])} and {names[-1]}")
        return f"{who}: {line}" if i >= 0 and cmd.name in ("move", "rotate") else who
    if cmd.name not in ("move", "rotate"):
        return ""
    at = None
    if cmd.name == "move" and kwargs.get("onto") is None:
        from .ops.transform import parse_offset, parse_point, split_target
        try:
            if kwargs.get("to") is not None:
                at = [float(v) for v in kwargs["to"]]
            elif kwargs.get("offset") is not None and str(kwargs["offset"]).strip():
                rest, target = split_target(kwargs["offset"])
                at = [float(v) for v in (parse_point(target, name) if target is not None else
                                         parse_offset(rest, name))]
        except (C3DError, ValueError, TypeError):
            at = None
        if at is not None and not all(math.isfinite(v) for v in at):
            at = None
    subjects = [o for o in scene.objects.values() if o.visible and o.kind in ("mesh", "points", "splats")
                and scene.bounds(o) is not None]
    solid = [o for o in subjects if float(min(scene.bounds(o)[1] - scene.bounds(o)[0])) > 1e-6]
    aim = solid or subjects                              # (a ball on a floor plane: the ball)
    words = ([] if at is None else ["--at", ",".join(f"{v + 0.0:.6g}" for v in at)]) + \
        (["--aim", shlex.quote(aim[0].name)] if len(aim) == 1 else [])
    if what == "camera":
        line = " ".join(["camera"] + words)
    else:
        w = str(name).strip().lower()
        kind = "sun" if "sun" in w else "spot" if "spot" in w else "area" if w.startswith("area") else "point"
        line = " ".join(["light", kind] + ([] if w == kind else [shlex.quote(str(name).strip())]) + words)
    return f"no {what} yet; to add one{' there' if at is not None else ''}: {line}"


def object_hint(cmd: "Command", tokens: Sequence[str], kwargs: Dict[str, Any], scene: Optional[Scene],
                message: str) -> Optional[str]:
    """The line with 'all' for a command's "no object named 'chair'" error (Scene.get) when that word was typed
    in an object slot that takes 'all', several objects fit and nothing is close to it: an imported file that
    came in as parts ('scale chair 75%' with seat, back, leg1..) -> "for all of them: scale all 75%". Never when
    another object value of the line names one of them ('move asset --onto crate': all would stand crate on
    itself). A word that is the name several parts had in their files says so first, with their names."""
    m = re.match(r"no object named '([^']*)'", str(message))
    if m is None or scene is None:
        return None
    rig = _camera_or_light_hint(cmd, tokens, kwargs, scene, m.group(1), message)    # ('move camera ...': never all)
    if rig is not None or "like:" in message or "did you mean" in message or " here: " in message:
        return rig or None
    name = m.group(1)
    a = next((x for x in cmd.args if x.type == "obj" and not x.flag and kwargs.get(x.name) == name), None)
    toks = [str(t) for t in tokens]
    if a is None or name not in toks:
        return None
    say = _file_name_shared(scene, name, a.kinds)
    fits = [o for o in scene.objects.values() if not a.kinds or o.kind in a.kinds]
    if not _takes_all(a) or len(fits) < 2 or not cmd.all_hint:      # (size all 2: every object the same sides)
        return say
    came = {id(o) for o in scene.from_file(name)}     # a file's name: all of them only when all came from it
    if came and any(id(o) not in came for o in fits):
        return say
    if _named_elsewhere(cmd, a, {b.name: kwargs.get(b.name) for b in cmd.args if b.type == "obj" or b.many},
                        [o.name for o in fits], scene):
        return say
    i = toks.index(name)
    line = "for all of them: " + " ".join([cmd.name] + ["all" if j == i else shlex.quote(t)
                                                        for j, t in enumerate(toks)])
    return f"{say}; {line}" if say else line


def _object_words(scene: Optional[Scene]) -> Set[str]:
    """The words that name an object in a line, lower case: its name, and a name from its file that only it has
    (Scene.file_names: 'scale asset 2' after crate.glb opened as crate)."""
    if scene is None:
        return set()
    return {n.lower() for n in scene.objects} | set(scene.file_names())


def _near_object(tok: str, scene: Scene) -> bool:
    """tok is meant as an object: close to an object's name, or the name of the file objects came from
    ('robot_on_slab.glb': never a value for the slot after it, even when one object fits)."""
    low = [n.lower() for n in scene.objects]
    return bool(difflib.get_close_matches(str(tok).lower(), low, n=1, cutoff=0.6)) or bool(scene.from_file(tok))


def _filled_line(cmd: "Command", missing: "Arg", kwargs: Dict[str, Any], given, fill: Optional[str] = None) -> str:
    """The line a call missing one positional meant, from what it did type: 'add --name top --size
    1.2,0.8,0.05' -> 'add cube top 1.2,0.8,0.05' (a model that wrote every value as a flag sends the same
    call again when only the usage comes back). The missing value is the arg's first choice, else its
    help's first word when the help is a list of the values it takes. Empty when there is no such value, or
    nothing else was typed. With fill (an object name for a missing object), the line is always made, with
    <name> for any other needed positional not typed ('color' -> 'color ball <color>')."""
    others = [x for x in given if x != missing.name]
    every = fill is not None
    if fill is None:
        if not others or missing.type == "obj":
            return ""
        words = str(missing.help or "").split()
        if missing.choices:
            fill = str(list(missing.choices)[0])
        elif len(words) >= 6 and all(w.isalpha() and w.islower() for w in words):  # a list of the values it takes
            fill = words[0]
        else:
            return ""                              # (no value to put in: the usage says the rest)

    def text(v, a: Optional[Arg] = None) -> str:
        if isinstance(v, (tuple, list)):
            return ",".join(f"{float(x):g}" if isinstance(x, (int, float)) else str(x) for x in v)
        if isinstance(v, Percent):                   # typed as a percent: back as one ('cut table bottom 10%')
            return f"{float(v) * 100:g}%"
        if isinstance(v, float):
            return f"{v:g}"
        t = str(v)
        if a is not None and a.numbers and len(t.split()) > 1 and not _DEC_COMMA_RE.match(",".join(t.split())):
            t = ",".join(t.split())                  # numbers typed apart: shown as one value ('0.1 1' -> 0.1,1)
        return shlex.quote(t) if (" " in t or not t) else t

    out = [cmd.name]
    for a in [x for x in cmd.args if not x.flag]:
        if a.name == missing.name:
            out.append(fill)
        elif a.name in given:
            out.append(text(kwargs.get(a.name), a))
        elif a.name not in given and (any(b.name in given for b in cmd.args[cmd.args.index(a) + 1:] if not b.flag)
                                      or (every and a.required)):
            out.append(f"<{a.name}>")
    for a in [x for x in cmd.args if x.flag and x.name in given]:
        v = kwargs.get(a.name)
        out.append(f"--{a.name}" if a.type == "bool" and v is True else f"--{a.name} {text(v, a)}")
    return " ".join(out)


def _word_of_another(cmd: "Command", a: "Arg", other: "Arg", tok: str, kwargs: Dict[str, Any], given,
                     err: Exception) -> str:
    """The error for another arg's own word typed in choice slot a ('cut rock bottom 0.5 x': x is an axis, not a
    side to keep): whose word it is (and what that arg already says), and the line with a's first choice."""
    have = f", given as {kwargs[other.name]}" if other.name in given and other.name in kwargs else ""
    like = _filled_line(cmd, a, kwargs, given)
    return f"{err} ('{tok}' is a word for {other.name}{have})" + (f". like: {like}" if like else "")


def parse_ex(cmd: Command, tokens: List[str], scene: Optional[Scene]
             ) -> Tuple[Dict[str, Any], FrozenSet[str], List[str]]:
    """Tokens -> (kwargs, given, notes).

    kwargs: every arg by name (missing ones get the Arg's default object itself).
    given: names of the args the user typed (positionally or by keyword; an object filled in
    because the scene has only one does not count, nor does 'auto').
    notes: 'read X as Y' for words matched by similarity (fuzzy choices).

    Accepts positionals in order, --name value, --name=value and name=value. A bool flag takes a
    true/false word right after it; --no-name sets a bool to false. A vec3 takes 'x,y,z' or three
    numbers. An 'obj' positional may be skipped when the scene has exactly one fitting object, and
    'it' / 'this' / 'that' there mean that object; 'the' / 'a' / 'an' / 'my' before an object, shape,
    name or choice word are dropped ('delete the rock', 'add a cube'). 'auto'/'default' typed for an
    optional arg gives its default. Lenient only where a strict reading fails: a word naming a bool
    flag sets it ('subdivide rock 2 smooth'), a value that only fits a later positional, a choice
    flag or a flag's `accepts` test goes there ('cut rock 0.5 z', 'export ball glb' -> --format glb,
    'settings 1080p' -> --res), '2 m' / '90 degrees' join their number; when the whole line still
    fails, words that together name a colour ('dark grey'), a value next to its option's name
    ('turntable 36 frames', '30fps'), a size typed apart ('1920 x 1080'), a connector word before a
    plain value ('export box to mixxer', 'gradient logo from orange to yellow') and object words where
    export's file and target go ('export crate lantern', 'export rock rock_mixxer mixxer' -> --obj) are read
    once more.
    A 'rest' arg takes the tokens after the positionals before it as typed (see the module doc).
    An OPTION_READS name is read as its option with a note ('camera --look-at ball' -> --aim ball; one that
    filled a positional the line also types as a word is left out when the values agree, else it gets its
    hint: _typed_twice); an Arg.numbers value takes numbers typed apart ('add cube post 0.1 1'); a hidden flag
    is read, never shown. A needed object left out names the objects and the line to type ('like: array post
    6 ...')."""
    tokens = [str(t) for t in tokens]
    into: List[str] = []                         # (OPTION_READS keys that filled a positional arg)
    try:
        return _groups_marked(cmd, _parse_once(cmd, tokens, scene, into), scene)
    except C3DError as first:
        got = _typed_twice(cmd, tokens, scene, into) if into else None    # 'light point key --type point'
        if got is not None:
            return _groups_marked(cmd, got, scene)
        alt = _reworded(cmd, tokens, scene)
        if alt is None:
            raise
        try:
            return _groups_marked(cmd, _parse_once(cmd, alt, scene), scene)
        except C3DError:
            raise first from None


def _groups_marked(cmd: Command, got: Tuple[Dict[str, Any], FrozenSet[str], List[str]], scene: Optional[Scene]
                   ) -> Tuple[Dict[str, Any], FrozenSet[str], List[str]]:
    """An object slot that takes 'all' given a list, range or wildcard whose every piece names objects ('post1..post6',
    'post*', 'post1,post2', 'post1 and post2' from a tool call: Scene.pick reads it whole, and no object has that name)
    gets it as a scene.Group, written as it runs in one word (scene.group_word: 'post1 and post2' -> post1,post2): the
    command reads it as 'all' over those objects, and its answer names them so. A group with a piece that names
    nothing stays as typed (the command's lookup says which piece)."""
    kwargs = got[0]
    if scene is not None:
        for a in cmd.args:
            v = kwargs.get(a.name)
            if a.type == "obj" and not a.flag and _takes_all(a) and isinstance(v, str) and \
                    not isinstance(v, Group) and scene.is_group(v) and _objects_named(scene, v):
                own = {n.lower(): n for n in scene.objects}       # (a name in any case: as the scene has it)
                w = ",".join(own.get(p.lower(), p) for p in group_parts(v))     # ('color post1, white': post1 alone)
                kwargs[a.name] = own[w.lower()] if w.lower() in own else Group(group_word(w))
    return got


_WHOLE_RE = re.compile(r"^\d{1,6}$")
_GLUED_NAME_RE = re.compile(r"^([-+]?(?:\d[\d,_]*\.?\d*|\.\d+))([a-z][a-z_-]*)$")
_KEY_PREFIX_RE = re.compile(r"^((?:--)?[A-Za-z_][A-Za-z0-9_-]*=)(.*)$")


def _joined_colors(tokens: List[str]) -> List[str]:
    """Words that only together name a colour become one: 'dark grey' -> 'darkgrey', 'light sea green' ->
    'lightseagreen', 'color=light blue' -> 'color=lightblue' (words, not options or numbers)."""
    out: List[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        m = _KEY_PREFIX_RE.match(t)
        head, first = (m.group(1), m.group(2)) if m else ("", t)
        done = False
        for n in (3, 2):
            words = [first] + list(tokens[i + 1:i + n])
            if len(words) == n and all(w.isalpha() for w in words) and color_key("".join(words)) in NAMED_COLORS:
                out.append(head + color_key("".join(words)))
                i += n
                done = True
                break
        if not done:
            out.append(t)
            i += 1
    return out


# Words between an object and its value that name no slot: dropped by the second reading when the next word
# plainly fits ('export box to mixxer', 'export box as glb', 'gradient logo from orange to yellow').
CONNECTORS = ("for", "to", "as", "into", "from", "and", "in", "with")


def _plain_value(cmd: Command, tok: str) -> bool:
    """tok plainly fits one of the command's args: an exact choice or synonym of a choice arg, or a colour
    word when the command has a colour arg (light's --color is a str)."""
    for a in cmd.args:
        if a.type == "choice" and _exact_choice(a, tok) is not None:
            return True
        if (a.type == "color" or "color" in a.name) and _color_word(tok):
            return True
    return False


def _positional_at(cmd: Command, tokens: List[str]) -> List[int]:
    """Indexes of the tokens that are not options or option values (--k v, --k=v, k=v, a bool's yes/no)."""
    by_key = {_key(a.name): a for a in cmd.args}
    out: List[int] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t.startswith("--") and len(t) > 2:
            body = t[2:]
            a = by_key.get(_key(body.split("=", 1)[0])) or _read_target(by_key, body.split("=", 1)[0])
            nxt = tokens[i + 1] if i + 1 < len(tokens) else None
            if "=" not in body and a is not None and nxt is not None and (
                    a.type != "bool" or nxt.strip().lower() in FLAG_WORDS):
                i += 2                                   # the option and its value
                continue
            i += 1
            continue
        if "=" in t and not t.startswith("=") and (_key(t.split("=", 1)[0]) in by_key
                                                    or _read_target(by_key, t.split("=", 1)[0]) is not None):
            i += 1
            continue
        out.append(i)
        i += 1
    return out


def _bool_words_last(cmd: Command, tokens: List[str], names_low: Set[str]) -> List[str]:
    """A positional word naming one of the command's (shown) bool flags, not an object and not typed as an
    option too, goes to the end as that flag: 'add torus ring upright 0.3' -> 'add torus ring 0.3 --upright'
    (in the middle it took the size's slot; at the end nothing after it can be read as its yes/no)."""
    flags = {_key(a.name): a for a in cmd.args if a.flag and a.type == "bool" and not a.hidden}
    typed = {_key(t[2:].split("=", 1)[0]) for t in tokens if t.startswith("--")}
    moved = [j for j in _positional_at(cmd, tokens) if _key(tokens[j]) in flags and _key(tokens[j]) not in typed
             and tokens[j].strip().lower() not in names_low] if flags else []
    if not moved:
        return tokens
    return [t for j, t in enumerate(tokens) if j not in moved] + [f"--{flags[_key(tokens[j])].name}" for j in moved]


def _file_like(tok: Any) -> bool:
    """tok is plainly a file name: it has a folder in it or a model file's extension ('crate_lantern.glb')."""
    t = str(tok).strip()
    return "/" in t or "\\" in t or os.path.splitext(t)[1].lower() in MODEL_EXTS


def _objects_to_flag(cmd: Command, tokens: List[str], scene: Optional[Scene]) -> Optional[Tuple[List[str], str]]:
    """Object words typed where export's file and target go, moved to --obj as one list (after what a typed --obj
    gave): 'export crate lantern' -> --obj crate,lantern (lantern stands where the target goes; crate goes with it);
    'export out.glb crate lantern', 'export out.glb crate..crate_5' -> out.glb --obj ...; 'export out.glb lantern
    --obj crate' -> --obj crate,lantern; 'export crate out.glb' (a file name after it) and 'export rock rock_mixxer
    mixxer' (more words than slots) -> --obj crate, --obj rock. A word names objects when it is an object's name or
    a list, range or wildcard every part of which names objects (Scene.pick). For a command with an object flag
    named obj and no object positional. -> (the tokens, the --obj value they give), or None when that is not it."""
    if scene is None or any(a.type == "rest" for a in cmd.args):
        return None
    flag = next((a for a in cmd.args if a.name == "obj"), None)
    if flag is None or not flag.flag or flag.type != "obj" or any(a.type == "obj" for a in cmd.args if not a.flag):
        return None
    names_low = _object_words(scene)

    def objects(t: str) -> bool:
        return t.strip().lower() in names_low or bool(_objects_named(scene, t))

    def joiner(toks: List[str], j: int, drop: Sequence[str]) -> bool:      # 'the rock', 'crate and lantern'
        w = toks[j].strip().lower()
        return w in drop and w not in names_low and j + 1 < len(toks) and objects(toks[j + 1]) and \
            (w in ARTICLES or (j > 0 and objects(toks[j - 1])))
    for drop in (ARTICLES, ("and", "with", "&", "+")):       # (no word of its own: dropped, articles first)
        tokens = [t for j, t in enumerate(tokens) if not joiner(tokens, j, drop)]
    pos = _positional_at(cmd, tokens)
    objw = [j for j in pos if objects(tokens[j])]
    if not objw:
        return None
    later = any(j != pos[0] for j in objw)                    # where the target goes, or after it
    filed = len(pos) == 2 and pos[0] in objw and _file_like(tokens[pos[1]])
    if not (later or filed or len(pos) > sum(1 for a in cmd.args if not a.flag)):
        return None
    words = ",".join(tokens[j].strip().strip(",") for j in objw)
    rest = [t for j, t in enumerate(tokens) if j not in objw]
    for k, t in enumerate(rest):                              # --obj typed too: they join its value
        body = t[2:] if t.startswith("--") else t
        key, eq, val = body.partition("=")
        if _key(key) != "obj" or not (eq or t.startswith("--")):
            continue
        if eq:
            rest[k] = f"{t.rstrip(',')},{words}" if val.strip(" ,") else f"{t.rstrip(',')}{words}"
            return rest, f"{val.strip(' ,')},{words}" if val.strip(" ,") else words
        v = k + 1
        if v >= len(rest) or rest[v].startswith("--"):
            return None
        joined = f"{rest[v].strip().rstrip(',')},{words}"
        rest[v] = joined
        return rest, joined
    return rest + ["--obj", words], words


def _reworded(cmd: Command, tokens: List[str], scene: Optional[Scene] = None) -> Optional[List[str]]:
    """The second reading of a line that failed (None when nothing would change):
    'dark grey' -> 'darkgrey' (words that together name a colour, for a command with a colour arg),
    '36 frames' / '30 fps' -> --frames 36 / --fps 30 (a value, then the name of the option it plainly
    fits), '30fps' / '8bars' -> --fps 30 / --bars 8, '1920 x 1080' -> 1920x1080, and for an option shown
    as WxH, '--res 1920 1080' -> --res 1920x1080; a CONNECTORS word right before a word that plainly fits
    a choice or colour is dropped ('export box to mixxer', 'gradient logo from orange to yellow': not a
    word that is an option's name, a choice or an object); words naming objects typed where export's file and
    target go join --obj as one list when one stands where the target goes, a file name follows it, or more
    words were typed than there are slots ('export crate lantern', 'export out.glb crate lantern' -> --obj
    crate,lantern; 'export rock rock_mixxer mixxer' -> --obj rock: _objects_to_flag). For a command with an
    Arg.numbers positional, 'A x B [x C]' (any numbers) -> AxBxC ('add cube 1.2 x 0.8
    x 0.05', where 1.2 lands in the name slot); a word naming a bool flag goes last as that flag ('add torus
    ring upright 0.3' -> ... 0.3 --upright). Never for a command with a 'rest' arg (its words pass through
    as typed)."""
    if any(a.type == "rest" for a in cmd.args):
        return None
    typed = list(tokens)
    by_key = {_key(a.name): a for a in cmd.args}
    sizes = any(a.show.lower() == "wxh" for a in cmd.args)   # (only where a WxH size is asked for)
    numbers = any(a.numbers > 1 and not a.flag for a in cmd.args)
    if any(a.type == "color" or "color" in a.name for a in cmd.args):     # (light's --color is a str)
        tokens = _joined_colors(tokens)
    names_low = _object_words(scene)
    kept: List[str] = []
    for j, t in enumerate(tokens):                           # 'export box to mixxer' -> 'export box mixxer'
        low = t.strip().lower()
        prev = by_key.get(_key(tokens[j - 1][2:])) if j and tokens[j - 1].startswith("--") else None
        if low in CONNECTORS and j + 1 < len(tokens) and _key(low) not in by_key and low not in names_low \
                and not (prev is not None and prev.type != "bool" and "=" not in tokens[j - 1]) \
                and not any(a.type == "choice" and _exact_choice(a, low) is not None for a in cmd.args) \
                and _plain_value(cmd, tokens[j + 1]):
            continue
        kept.append(t)
    tokens = _bool_words_last(cmd, kept, names_low)
    moved = _objects_to_flag(cmd, tokens, scene)     # 'export crate lantern', 'export rock rock_mixxer mixxer'
    if moved is not None:
        tokens = moved[0]
    toks: List[str] = []
    i = 0
    while i < len(tokens):                                   # '1920 x 1080' -> '1920x1080'
        if sizes and i + 2 < len(tokens) and _WHOLE_RE.match(tokens[i]) and _WHOLE_RE.match(tokens[i + 2]) \
                and tokens[i + 1].strip().lower() in ("x", "by", "×", "*"):
            toks.append(f"{tokens[i]}x{tokens[i + 2]}")
            i += 3
            continue
        if numbers and i + 2 < len(tokens) and _plain_num(tokens[i]) and _plain_num(tokens[i + 2]) \
                and tokens[i + 1].strip().lower() in _NUM_JOINERS:     # '1.2 x 0.8 x 0.05' -> '1.2x0.8x0.05'
            run, j = [_plain_num(tokens[i]), _plain_num(tokens[i + 2])], i + 3
            if j + 1 < len(tokens) and tokens[j].strip().lower() in _NUM_JOINERS and _plain_num(tokens[j + 1]):
                run.append(_plain_num(tokens[j + 1]))
                j += 2
            toks.append("x".join(run))
            i = j
            continue
        toks.append(tokens[i])
        i += 1
    out: List[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        if t.startswith("--") and len(t) > 2:               # an option: it and its value stay as typed
            body = t[2:]
            a = by_key.get(_key(body.split("=", 1)[0])) or _read_target(by_key, body.split("=", 1)[0])
            out.append(t)
            i += 1
            if "=" in body or a is None or a.type == "bool" or nxt is None:
                continue
            if a.show.lower() == "wxh" and _WHOLE_RE.match(nxt) and i + 1 < len(toks) and _WHOLE_RE.match(toks[i + 1]):
                out.append(f"{nxt}x{toks[i + 1]}")         # '--res 1920 1080'
                i += 2
                continue
            n = 1
            if a.type == "vec3" and "," not in nxt:         # '--at 1 2 3': three values
                while n < 3 and i + n < len(toks) and _looks_like(Arg("v", "float", ""), toks[i + n]):
                    n += 1
            out += toks[i:i + n]
            i += n
            continue
        b = by_key.get(_key(nxt)) if nxt is not None and not nxt.startswith("--") else None
        if b is not None and not b.hidden and b.type not in ("bool", "text") and _fits_exactly(b, t):   # '36 frames'
            out += [f"--{b.name}", t]
            i += 2
            continue
        m = _GLUED_NAME_RE.match(t.strip().lower())
        b = by_key.get(_key(m.group(2))) if m else None
        if b is not None and not b.hidden and b.type in ("int", "float") and _fits_exactly(b, m.group(1)):  # '30fps'
            out += [f"--{b.name}", m.group(1)]
            i += 1
            continue
        out.append(t)
        i += 1
    return out if out != typed else None


def _unknown_option(cmd: Command, key: str, tokens: Sequence[str] = (), scene: Optional[Scene] = None) -> C3DError:
    """'unknown option --<key>', with what to type instead: a per-command hint, the command's own words
    (Command.unknown, given the line's tokens and the scene), the option it may stand for (OPTION_SYNONYMS /
    OPTION_READS) or a close name; a hidden option is never offered."""
    k = _key(key)
    if (cmd.name, k) in OPTION_HINTS:                 # 'text --lines 2': '|' starts a line
        return C3DError(f"{cmd.name}: unknown option --{key}. {OPTION_HINTS[(cmd.name, k)]}")
    own = None
    if cmd.unknown is not None:
        try:
            own = cmd.unknown(key, [str(t) for t in tokens], scene)
        except Exception:  # noqa: BLE001 - a hook written in a command module must never break the parser's error
            own = None
    if own:                                           # 'size ball --thickness 0.1': its size now, and the one side
        return C3DError(f"{cmd.name}: unknown option --{key}. {own}")
    shown = {_key(b.name): b for b in cmd.args if not b.hidden}
    near = [shown[c].name for c in OPTION_SYNONYMS.get(k, ()) + OPTION_READS.get(k, ()) if c in shown and c != k]
    if not near:
        near = [shown[c].name for c in difflib.get_close_matches(k, list(shown), n=1, cutoff=0.5)]
    hint = f" did you mean --{near[0]}?" if near else ""
    return C3DError(f"{cmd.name}: unknown option --{key}.{hint} usage: {cmd.usage()}")


def _typed_twice(cmd: Command, tokens: List[str], scene: Optional[Scene], into: List[str]
                 ) -> Optional[Tuple[Dict[str, Any], FrozenSet[str], List[str]]]:
    """A line that failed after an OPTION_READS key filled a positional arg ('light point key --type point': --type
    took the kind, so 'point' and 'key' had no slot): read again with those keys left out. The same value typed
    as the word too is that value; another one gives the key's own hint ('unknown option --type. did you mean
    --kind?'). None when the line fails without them as well."""
    skip: Dict[str, Any] = {_key(k): None for k in into}
    try:
        got = _parse_once(cmd, tokens, scene, skip=skip)
    except C3DError:
        return None
    kwargs, given, _notes = got
    for key in into:
        hit = skip.get(_key(key))
        if hit is None:
            continue
        b, val = hit
        try:
            same = b.name in given and str(_convert(b, val, scene, [])).strip().lower() == \
                str(kwargs.get(b.name)).strip().lower()
        except (C3DError, ValueError, TypeError):
            same = False
        if not same:
            raise _unknown_option(cmd, key, tokens, scene)
    return got


def _parse_once(cmd: Command, tokens: List[str], scene: Optional[Scene], into: Optional[List[str]] = None,
                skip: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], FrozenSet[str], List[str]]:
    """One strict-then-lenient reading of the tokens (see parse_ex). into: OPTION_READS keys read into a
    positional arg are added to it; skip: such keys are left out, their (arg, value) kept in it (_typed_twice)."""
    by_key = {_key(a.name): a for a in cmd.args}
    by_word = {k: a for k, a in by_key.items() if not a.hidden}     # args a bare word may name ('smooth')
    kwargs: Dict[str, Any] = {}
    given: Set[str] = set()
    notes: List[str] = []
    ptoks: List[Tuple[int, str]] = []          # (index in tokens, token) of the positionals
    nums: Dict[int, Tuple[Arg, str]] = {}      # token index -> (numeric arg, bare number) read from it
    names_low = _object_words(scene)
    rest_arg = next((a for a in cmd.args if a.type == "rest" and not a.flag), None)
    before_rest = [a for a in cmd.args[:cmd.args.index(rest_arg)] if not a.flag] if rest_arg else []
    own_flags = {_key(a.name) for a in cmd.args if a.flag}

    def unknown(key: str) -> C3DError:
        return _unknown_option(cmd, key, tokens, scene)

    def read_as(key: str) -> Optional[Arg]:
        """The arg an OPTION_READS key is read as in this line (_read_target), unless that arg is set already or
        typed as itself anywhere in the line ('--at A --to B' gives one place twice: not read)."""
        b = _read_target(by_key, key)
        if b is None or b.name in kwargs:
            return None
        own = _key(b.name)
        for t in tokens:
            body = t[2:] if t.startswith("--") else (t if "=" in t else "")
            if body and _key(body.split("=", 1)[0]) == own:
                return None
        return b

    def plainly(b: Arg, val: str) -> bool:
        """A bare key=value is read as b only when the value plainly is one (else the word stays a word: 'text
        to=be'): an object, all or a point x,y,z for an object arg (camera aims at one), any word for a name,
        text or file, else an exact fit."""
        v = str(val).strip()
        if not v:
            return False
        if b.type == "obj":
            return v.lower() in names_low or v.lower() in ALL_WORDS or _fits_exactly(Arg("p", "vec3", ""), v)
        return b.type in ("str", "text", "path") or _fits_exactly(b, v)

    def put(a: Arg, val: Any, idx: Optional[int] = None, shown: str = "") -> None:
        if _is_auto(a, val, names_low):
            kwargs[a.name] = a.default
            given.discard(a.name)
            return
        try:
            kwargs[a.name] = _convert(a, val, scene, notes)
        except C3DError:
            secs = _seconds(val) if a.type in ("int", "float") and a.name != "seconds" else None
            if secs is not None and "seconds" in by_key:      # 'cammove x --bars 30s'
                raise C3DError(f"{a.name}: '{val}' is a length in seconds. use --seconds {_g(secs)} "
                               f"(usage: {cmd.usage()})") from None
            other = [f for f in cmd.args if f is not a and f.flag and f.type == "choice" and f.name not in kwargs
                     and isinstance(val, str) and _exact_choice(f, val) is not None] if a.flag else []
            if len(other) == 1:                               # 'light ... --at left': the --side word
                b = other[0]
                kwargs[b.name] = _exact_choice(b, val)
                given.add(b.name)
                notes.append(f"read '{shown or '--' + a.name} {val}' as --{b.name} {kwargs[b.name]}")
                return
            raise
        given.add(a.name)
        if idx is not None and a.type in ("float", "int", "str") and isinstance(val, str) \
                and _BARE_NUM_RE.match(val.strip()):
            nums[idx] = (a, val)

    def own_option(tok: str) -> bool:
        """tok sets one of a wrapper's own flags (--dry, dry=yes): it is read before its 'rest' arg starts."""
        body = tok[2:] if tok.startswith("--") else (tok if "=" in tok else "")
        k = _key(body.split("=", 1)[0]) if body else ""
        return bool(k) and (k in own_flags or (k.startswith("no_") and k[3:] in own_flags))

    def free(j: int) -> bool:
        """tokens[j] is a plain word: no option, no key=value."""
        return j < len(tokens) and not tokens[j].startswith("--") and not ("=" in tokens[j]
                                                                            and not tokens[j].startswith("="))

    def object_value(a: Arg, val: str, i: int) -> Tuple[str, int]:
        """The value of a flag that names objects (tokens[i] is its last token): an article before the object is
        dropped ('--onto the table'). One that takes several (Arg.many) joins what follows a trailing comma when it
        names objects ('--onto leg, leg_2'; a range or wildcard too), and an obj flag also the object names typed
        right after it ('--obj crate lantern' -> crate,lantern; never for --onto, where 'move hat --onto middle
        top' means its top face in a snowman of bottom, middle and top). -> (the value, index of its last token)."""
        if val.strip().lower() in ARTICLES and val.strip().lower() not in names_low and free(i + 1):
            val, i = tokens[i + 1], i + 1
        if not a.many:
            return val, i
        parts = [val]
        while free(i + 1):
            nxt = tokens[i + 1].strip()
            names = nxt.rstrip(",").lower() in names_low
            listed = names or any(s in nxt for s in ("*", "?", ".."))
            if not ((parts[-1].rstrip().endswith(",") and listed) or (a.type == "obj" and names)):
                break
            parts.append(nxt)
            i += 1
        if len(parts) > 1:
            val = ",".join(p.strip().strip(",") for p in parts if p.strip().strip(","))
        return val, i

    def typed_option(b: Arg) -> bool:
        """b is typed as an option somewhere in the line (--color red, color=red)."""
        own = _key(b.name)
        for t in tokens:
            body = t[2:] if t.startswith("--") else (t if "=" in t and not t.startswith("=") else "")
            if body and _key(body.split("=", 1)[0]) == own:
                return True
        return False

    def word_after(a: Arg, val: Any, i: int, shown: str = "") -> Tuple[Any, int]:
        """Arg.word_to: the words right after a bool flag (or its =value) that plainly are a value of the arg it
        names, when that arg is not set: set there, with a note ('--glow hotpink', '--glow hot pink',
        '--glow=hotpink' -> --color hotpink); words in capitals are display text. -> (the flag's value, the index
        of its last token)."""
        b = by_key.get(_key(a.word_to))
        if b is None or b.name in kwargs or typed_option(b):
            return val, i

        def fits(words: Sequence[str]) -> Optional[str]:
            words = [str(w).strip() for w in words if str(w).strip()]
            if not words or any(w.isupper() for w in words) or (len(words) == 1 and words[0].lower() in FLAG_WORDS):
                return None
            if len(words) == 1:
                return words[0] if _fits_exactly(b, words[0]) else None
            if (b.type == "color" or "color" in b.name) and all(w.isalpha() for w in words):
                k = color_key("".join(words))           # ('hot pink': one colour)
                return k if k in NAMED_COLORS else None
            return None

        def take(got: str, typed: str) -> None:
            kwargs[b.name] = _convert(b, got, scene, notes)
            given.add(b.name)
            notes.append(f"read '{typed}' after {shown or '--' + a.name} as --{b.name} {got}")

        if isinstance(val, str):                      # '--glow=hotpink'
            got = fits(val.split())
            if got is None:
                return val, i
            take(got, val.strip())
            return True, i
        if val is not True:
            return val, i
        for n in (3, 2, 1):                           # '--glow hot pink'
            words = tokens[i + 1:i + 1 + n]
            if len(words) == n and all(free(j) for j in range(i + 1, i + 1 + n)):
                got = fits(words)
                if got is not None:
                    take(got, " ".join(words))
                    return True, i + n
        return val, i

    # ---- options (--k v, --k=v, k=v) and the positional tokens
    objects_end: Optional[int] = None            # the last token of a value that names objects (--onto head)
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if rest_arg is not None and len(ptoks) >= sum(1 for a in before_rest if a.name not in kwargs) \
                and not own_option(tok):
            put(rest_arg, list(tokens[i:]))           # the rest, as typed (options included)
            break
        key = None
        val: Any = None
        read: Optional[Arg] = None                    # the arg an OPTION_READS key is read as ('--look-at': aim)
        lab = ""                                      # (that key as typed, for the note)
        if tok.startswith("--") and len(tok) > 2:
            body = tok[2:]
            if "=" in body:
                key, val = body.split("=", 1)
                if _key(key) not in by_key:
                    read, lab = read_as(key), f"--{key}"
                    if read is None:
                        raise unknown(key)
            else:
                key = body
                a = by_key.get(_key(key))
                if a is None:
                    neg = by_key.get(_key(key)[3:]) if _key(key).startswith("no_") else None
                    if neg is not None and neg.type == "bool":        # --no-merge
                        kwargs[neg.name] = False
                        given.add(neg.name)
                        i += 1
                        continue
                    a = read = read_as(key)
                    lab = f"--{key}"
                    if a is None:
                        raise unknown(key)
                nxt = tokens[i + 1] if i + 1 < len(tokens) else None
                if a.type == "bool":
                    if nxt is not None and nxt.strip().lower() in FLAG_WORDS:   # --transparent yes
                        val = nxt
                        i += 1
                    else:
                        val = True
                elif a.type == "vec3" and len(tokens[i + 1:i + 4]) == 3 and all(
                        _looks_like(Arg("v", "float", ""), t) for t in tokens[i + 1:i + 4]) and "," not in tokens[i + 1]:
                    val = list(tokens[i + 1:i + 4])               # (each read alone: 0,5 is a decimal)
                    i += 3
                elif nxt is not None:
                    val = nxt
                    i += 1
                else:
                    raise C3DError(f"--{key} needs a value. usage: {cmd.usage()}")
        elif "=" in tok and not tok.startswith("=") and _key(tok.split("=", 1)[0]) in by_key:
            key, val = tok.split("=", 1)
        elif "=" in tok and not tok.startswith("=") and read_as(tok.split("=", 1)[0]) is not None \
                and plainly(read_as(tok.split("=", 1)[0]), tok.split("=", 1)[1]):     # 'look_at=ball'
            key, val = tok.split("=", 1)
            read, lab = read_as(key), key
        if key is not None:
            a = read or by_key.get(_key(key))
            if a is None:
                raise unknown(key)
            if (a.type == "obj" or a.many) and isinstance(val, str):    # '--onto the table', '--obj crate lantern'
                val, i = object_value(a, val, i)
            if a.accepts is not None and isinstance(val, str) and val.strip().lower() in ARTICLES + ("its",) \
                    and not _accepts(a, val) and free(i + 1) and _accepts(a, tokens[i + 1]):
                val, i = tokens[i + 1], i + 1             # '--side the front': front
            if a.accepts is not None and isinstance(val, str) and free(i + 1) and \
                    tokens[i + 1].strip().lower() in ("side", "face") and _accepts(a, f"{val} {tokens[i + 1]}"):
                val, i = f"{val} {tokens[i + 1]}", i + 1  # '--side front side', '--side front face': front
            if a.type == "bool" and a.word_to:            # '--glow hotpink': the colour
                val, i = word_after(a, val, i, lab)
            if a.numbers > 1 and isinstance(val, str):    # '--size 4 4 0.1', 'size=4 4 0.1'
                run: List[str] = []
                for t in tokens[i + 1:]:
                    if t.startswith("--") or ("=" in t and not t.startswith("=")):
                        break
                    run.append(t)
                got, used = _gather_numbers(val, run, a.numbers)
                if got is not None:
                    val, i = got, i + used
            if i + 1 < len(tokens):                       # '--size 50 cm'
                joined = _with_unit(a, val, tokens[i + 1])
                if joined is not None:
                    val = joined
                    i += 1
            if a.flag and (a.type == "obj" or a.many):    # (words after it may be another flag's: to_flag)
                objects_end = i if objects_end is None else max(objects_end, i)
            if read is None:
                put(a, val)
            elif skip is not None and not a.flag and _key(key) in skip:     # (read again: left out, kept)
                skip[_key(key)] = (a, val)
            else:
                try:
                    put(a, val, shown=lab)
                except C3DError:                          # a value it does not take: not read after all
                    raise unknown(key) from None
                if a.name in kwargs:                      # (not when put gave the word to another flag)
                    notes.append(f"read {lab} as --{a.name}")
                    if into is not None and not a.flag:   # (a positional: the line may type it as a word too)
                        into.append(key)
        else:
            ptoks.append((i, tok))
        i += 1

    # ---- positionals
    pos_args = [a for a in cmd.args if not a.flag and a.name not in kwargs]
    filled: Set[str] = set()
    obj_miss: List[Tuple[Arg, str]] = []
    near: Set[str] = set()                     # choice positionals read as a near word (a note), not typed exactly

    def unfilled(after: Optional[Arg] = None) -> Optional[Arg]:
        start = 0 if after is None else pos_args.index(after) + 1
        for b in pos_args[start:]:
            if b.name not in filled:
                return b
        return None

    def fail(msg: str) -> C3DError:
        if obj_miss and scene is not None:
            a, t = obj_miss[0]
            after = pos_args[pos_args.index(a) + 1:]
            # a value for a later arg: it fits one exactly, or it is a number and a later arg is read by the
            # command itself ('decimate 10%', 'scale 75%': amounts typed as text)
            value = not _near_object(t, scene) and (any(_fits_exactly(b, t) for b in after) or (
                _numberish(t) and any(b.type in ("text", "str") for b in after)))
            return _no_object(cmd, t, scene, a.kinds, value=value, tokens=tokens, takes_all=_takes_all(a))
        return C3DError(msg)

    def assign(a: Arg, tok: str, idx: int) -> None:
        filled.add(a.name)
        put(a, tok, idx)

    def choice_flag(tok: str) -> Optional[Arg]:
        hits = [f for f in cmd.args if f.flag and f.type == "choice" and f.name not in kwargs
                and _exact_choice(f, tok) is not None]
        return hits[0] if len(hits) == 1 else None

    def article_before(a: Arg, nxt: str) -> bool:
        """'the'/'a' in slot a is only a word before its value: the next word is an object (obj slot), an exact
        choice of the slot, or the word for a needed name or file (not a number: 'add cube a 1' names it 'a')."""
        if a.type == "obj":                   # (or a list, range or wildcard of objects: 'color the post1, post2 red')
            return nxt.lower() in names_low or nxt.lower() in ALL_WORDS or (
                _takes_all(a) and scene is not None and bool(_objects_named(scene, nxt)))
        if a.type == "choice":
            return _exact_choice(a, nxt) is not None
        if a.type in ("str", "path"):         # (or an object's name: 'export the box for mixxer')
            return (a.required and not _looks_like(Arg("v", "float", ""), nxt)) or nxt.lower() in names_low
        return False

    def accepts_flag(tok: str) -> Optional[Arg]:
        """The one flag not set yet whose `accepts` test says tok is plainly its value ('1080p' -> --res)."""
        hits = [f for f in cmd.args if f.flag and f.accepts is not None and f.name not in kwargs
                and _accepts(f, tok)]
        return hits[0] if len(hits) == 1 else None

    def option_word(pi: int) -> bool:
        """ptoks[pi] plainly sets an option: it names a bool ('smooth', 'no-merge'), names an arg whose
        value follows ('size 2'), or is an exact choice of one choice option ('radial')."""
        tok = ptoks[pi][1]
        k = _key(tok)
        b = by_word.get(k)
        if b is None and k.startswith("no_"):
            b = by_word.get(k[3:])
            if b is None or b.type != "bool":
                b = None
        if b is not None and b.name not in kwargs:
            if b.type == "bool":
                return True
            if pi + 1 < len(ptoks) and _fits_exactly(b, ptoks[pi + 1][1]):
                return True
        return choice_flag(tok) is not None

    def bool_word(tok: str) -> bool:
        """tok names a bool option not set yet ('keep-edges' -> on, 'no-merge' -> off): set it."""
        k = _key(tok)
        b, value = by_word.get(k), True
        if b is None and k.startswith("no_"):
            b, value = by_word.get(k[3:]), False
        if b is None or b.type != "bool" or b.name in kwargs:
            return False
        kwargs[b.name] = value
        given.add(b.name)
        return True

    def set_bool(b: Arg, value: bool, pi: int, cur: Optional[Arg]) -> int:
        """A bool set by a word ('smooth'); a true/false word right after it sets it instead
        ('smooth yes'), unless that word is a value of the next positional."""
        kwargs[b.name] = value
        given.add(b.name)
        filled.add(b.name)
        if pi + 1 < len(ptoks):
            w = ptoks[pi + 1][1].strip().lower()
            nxt = cur if cur is not None and cur.name not in filled else None
            if w in ("true", "false", "yes", "no", "on", "off") and not (nxt is not None and _fits_exactly(nxt, w)):
                kwargs[b.name] = (w in TRUE_WORDS) == value
                return 2
        return 1

    def route(pi: int, cur: Optional[Arg], to_flags: bool = True) -> int:
        """A token that does not fit where it stands: find where it does. -> tokens used (0 = none)."""
        idx, tok = ptoks[pi]
        b = by_word.get(_key(tok))
        if b is not None and b.type == "bool" and b.name not in kwargs:           # 'subdivide rock 2 smooth'
            return set_bool(b, True, pi, cur)
        neg = by_word.get(_key(tok)[3:]) if b is None and _key(tok).startswith("no_") else None
        if neg is not None and neg.type == "bool" and neg.name not in kwargs:     # 'mirror rock x no-merge'
            return set_bool(neg, False, pi, cur)
        if b is not None and b.type != "bool" and b.name not in kwargs and b.name not in filled \
                and pi + 1 < len(ptoks):                                          # 'settings fps 30'
            nidx, ntok = ptoks[pi + 1]
            loose = b.type in ("str", "text", "path", "obj") and not ntok.startswith("--")
            if loose or _fits_exactly(b, ntok):
                filled.add(b.name)
                put(b, ntok, nidx)
                return 2
        if cur is not None:                                                       # 'cut rock 0.5 z'
            for later in pos_args[pos_args.index(cur) + 1:]:
                if later.name not in filled and _fits_exactly(later, tok):
                    assign(later, tok, idx)
                    return 1
        hit = (choice_flag(tok) or accepts_flag(tok)) if to_flags else None
        if hit is not None:                                       # 'export ball mixxer glb', 'settings 1080p'
            put(hit, tok)
            return 1
        if (idx - 1) in nums:                                                     # 'fit rock 2 m'
            na, raw = nums[idx - 1]
            joined = _with_unit(na, raw, tok)
            if joined is not None:
                kwargs[na.name] = _convert(na, joined, scene, None)
                del nums[idx - 1]
                return 1
        for b2 in pos_args:          # 'photo cat.png point cloud': a second word naming the same choice
            if b2.type == "choice" and b2.name in filled and b2.name in kwargs \
                    and _exact_choice(b2, tok) is not None and _exact_choice(b2, tok) == kwargs[b2.name]:
                return 1
            if b2.type == "choice" and b2.name in filled and b2.name in kwargs and _modifier(b2, tok) \
                    and kwargs[b2.name] is not None and b2.name not in near:     # 'material ball chrome shiny'
                notes.append(f"read '{kwargs[b2.name]} {tok}' as {kwargs[b2.name]}")    # (only a choice typed as one:
                return 1                                                     # 'car' read as glass + paint is no look)
        return 0

    def glue_fits(a: Arg, tok: str) -> bool:
        """'z=0.5' where z is a choice of a and 0.5 fits the positional after a."""
        if "=" not in tok or a.type != "choice":
            return False
        left, right = tok.split("=", 1)
        nxt = unfilled(after=a)
        return bool(right) and nxt is not None and _exact_choice(a, left) is not None and _fits_exactly(nxt, right)

    def glued(pi: int, a: Arg) -> int:
        """'cut rock z=0.5': a choice of this arg glued to the next positional's value."""
        idx, tok = ptoks[pi]
        if not glue_fits(a, tok):
            return 0
        left, right = tok.split("=", 1)
        nxt = unfilled(after=a)
        assign(a, left, idx)
        assign(nxt, right, idx)
        return 1

    def listed_apart(pi: int) -> str:
        """For a word left over: object names typed after the value of a flag that takes a list (Arg.many) without
        commas ('add cube rail 2.6 --onto post post_6') -> "a list takes commas: <the line with post,post_6>. "."""
        idx = ptoks[pi][0]
        run = []
        for j in range(pi, len(ptoks)):
            if ptoks[j][0] != idx + (j - pi) or not (ptoks[j][1].lower() in names_low or (
                    scene is not None and _objects_named(scene, ptoks[j][1]))):     # (a range too: post_2..post_6)
                break
            run.append(ptoks[j][1])
        if not run or idx < 1:
            return ""
        before = tokens[idx - 1]
        flag = next((b for b in cmd.args if b.many and b.flag and (
            (idx >= 2 and _key(tokens[idx - 2]) == _key(f"--{b.name}") and not before.startswith("--"))
            or ("=" in before and _key(before.split("=", 1)[0].lstrip("-")) == _key(b.name)))), None)
        if flag is None:
            return ""
        line = [cmd.name] + [shlex.quote(t) for t in tokens[:idx - 1]] + \
            [shlex.quote(",".join([before] + run))] + [shlex.quote(t) for t in tokens[idx + len(run):]]
        return f"a list takes commas: {' '.join(line)}. "

    def to_flag(pi: int) -> int:
        """Words typed after a value that names objects (add's --onto head): up to three typed together that one flag
        not set yet plainly takes (its accepts test: --side's 'front', 'the front', 'front side'; --color's 'dark
        blue') go to it, never to a slot before it: 'add cone --onto head front' -> --side front, as move reads 'move
        nose --onto head front'; a face word typed before --onto stays a name. -> tokens used (0 = none)."""
        for n in (3, 2, 1):
            run = ptoks[pi:pi + n]
            if len(run) == n and all(run[j][0] == run[0][0] + j for j in range(n)):
                hit = accepts_flag(" ".join(t for _, t in run))
                if hit is not None:
                    put(hit, " ".join(t for _, t in run))
                    return n
        return 0

    pi = 0
    while pi < len(ptoks):
        idx, tok = ptoks[pi]
        if objects_end is not None and idx > objects_end:     # 'add cone --onto head front': --side front
            used = to_flag(pi)
            if used:
                pi += used
                continue
        a = unfilled()
        if a is None:                                                             # more words than positionals
            used = route(pi, None)
            if used:
                pi += used
                continue
            extra = " ".join(t for _, t in ptoks[pi:])
            raise fail(f"{cmd.name}: unexpected '{extra}'. " + listed_apart(pi) + f"usage: {cmd.usage()}")
        if tok.strip().lower() in ARTICLES and pi + 1 < len(ptoks) and tok.strip().lower() not in names_low \
                and _exact_choice(a, tok) is None and choice_flag(tok) is None \
                and article_before(a, ptoks[pi + 1][1]):          # 'color the rock red', 'add a cube'
            del ptoks[pi]
            continue
        if a.type == "obj" and scene is not None and _takes_all(a) and tok.rstrip().endswith(","):
            # 'color post1, post2 white': a list typed with a space after each comma is one list, as --onto reads
            # it ('--onto leg, leg_2'): the words right after a trailing comma that name objects join it
            j = pi
            while j + 1 < len(ptoks) and ptoks[j + 1][0] == ptoks[j][0] + 1 and ptoks[j][1].rstrip().endswith(","):
                nxt = ptoks[j + 1][1].strip()
                if not (nxt.rstrip(",").lower() in names_low or any(s in nxt for s in ("*", "?", ".."))):
                    break
                j += 1
            if j > pi:
                tok = ",".join(t.strip().strip(",") for _, t in ptoks[pi:j + 1] if t.strip().strip(","))
                ptoks[pi:j + 1] = [(idx, tok)]
        if a.type == "obj" and scene is not None:
            low = tok.lower()
            if low in PRONOUNS and low not in names_low:          # 'color it red': the one object that fits
                fitting = [o for o in scene.objects.values() if not a.kinds or o.kind in a.kinds]
                if len(fitting) == 1:
                    kwargs[a.name] = fitting[0].name              # (not 'given', as when it is left out)
                    filled.add(a.name)
                    pi += 1
                    continue
                if not fitting:
                    raise _no_object(cmd, tok, scene, a.kinds)
                line = " ".join([cmd.name] + [fitting[0].name if j == idx else shlex.quote(t)
                                              for j, t in enumerate(tokens)])
                shown = ", ".join(o.name for o in fitting[:10]) + (" ..." if len(fitting) > 10 else "")
                raise C3DError(f"{cmd.name}: '{tok}' is not an object name. say which object: {shown}. "
                               f"like: {line}")
            if low not in names_low and low not in ALL_WORDS and not (_takes_all(a) and _objects_named(scene, tok)):
                # (a list, range or wildcard of objects in a slot that takes 'all' is objects too: parse_ex hands
                # it over as a Group)
                fitting = [o for o in scene.objects.values() if not a.kinds or o.kind in a.kinds]
                nxt = unfilled(after=a)
                rest_pos = [b for b in pos_args[pos_args.index(a) + 1:] if b.name not in filled]
                if any(_fits_exactly(b, tok) for b in rest_pos):
                    fit_low = {o.name.lower() for o in fitting}  # 'color red cube', 'cut 50% x rock': object later
                    later = next((j for j in range(pi + 1, len(ptoks)) if ptoks[j][1].lower() in fit_low or (
                        ptoks[j][1].lower() in ALL_WORDS and not any(_fits_exactly(b, ptoks[j][1]) for b in rest_pos))),
                        None)
                    if later is not None:
                        ptoks.insert(pi, ptoks.pop(later))
                        continue
                if len(fitting) == 1 and option_word(pi):        # 'subdivide smooth', 'merge seams'
                    kwargs[a.name] = fitting[0].name              # the only object; not 'given'
                    filled.add(a.name)
                    pi += route(pi, None)                         # (the word sets its option right away)
                    continue
                if len(fitting) == 1 and nxt is not None and nxt.type != "obj":
                    fits = _looks_like(nxt, tok)
                    strong = _fits_exactly(nxt, tok) or glue_fits(nxt, tok)
                    if not fits and not strong:   # a value for a later positional ('cut 0.5 z')
                        strong = any(_fits_exactly(b, tok) for b in pos_args[pos_args.index(nxt) + 1:]
                                     if b.name not in filled)
                    # a word that only loosely fits (a str takes anything, a choice matches at 0.5) is a wrong
                    # object name when a later word fits that slot exactly: 'material text gold' (gold is the look)
                    later = any(_fits_exactly(nxt, t) for _, t in ptoks[pi + 1:])
                    if strong or (fits and not later and not _near_object(tok, scene)):   # (a near miss: a typo)
                        kwargs[a.name] = fitting[0].name          # the only object; not 'given'
                        filled.add(a.name)
                        continue
                obj_miss.append((a, tok))
        if a.type == "vec3" and "," not in tok and pi + 2 < len(ptoks) and all(
                _looks_like(Arg("v", "float", ""), t) for _, t in ptoks[pi:pi + 3]):
            filled.add(a.name)
            put(a, [t for _, t in ptoks[pi:pi + 3]])
            pi += 3
            continue
        if a.type == "rest":  # (normally taken by the first pass) every word left, as typed
            put(a, [t for _, t in ptoks[pi:]])
            filled.add(a.name)
            pi = len(ptoks)
            continue
        if a.type == "text":  # free text swallows the rest of the positionals
            rest = [t for _, t in ptoks[pi:]]
            if a.name in OBJ_LIST_ARGS and scene is not None:    # object names: 'delete the rock', 'delete it'
                rest = [t for t in rest if t.lower() not in ARTICLES or t.lower() in names_low] or rest
                if len(rest) == 1 and rest[0].lower() in PRONOUNS and rest[0].lower() not in names_low:
                    fitting = [o for o in scene.objects.values() if not a.kinds or o.kind in a.kinds]
                    if len(fitting) != 1:
                        shown = ", ".join(o.name for o in fitting[:10]) or "(none)"
                        raise C3DError(f"{cmd.name}: '{rest[0]}' is not an object name. say which object: "
                                       f"{shown}. like: {cmd.name} {fitting[0].name if fitting else '<name>'}")
                    rest = [fitting[0].name]
            if any(b.type == "obj" for b in cmd.args[:cmd.args.index(a)] if not b.flag):
                # a value typed after an object ('decimate rock 0.5 keep-edges'): a word at either end
                # that names a bool option sets it (prose texts like ask's words are left alone)
                while rest and bool_word(rest[-1]):
                    rest.pop()
                while rest and bool_word(rest[0]):
                    rest.pop(0)
            pi = len(ptoks)
            if rest:
                filled.add(a.name)
                kwargs[a.name] = TextWords(" ".join(rest), rest)     # (.parts: the tokens as typed)
                given.add(a.name)
            continue
        if _is_auto(a, tok, names_low):
            filled.add(a.name)
            kwargs[a.name] = a.default
            pi += 1
            continue
        if a.type == "choice":
            if pi + 1 < len(ptoks) and ptoks[pi + 1][0] == idx + 1:          # two words typed together naming one
                pair = next((w for w in (f"{tok} {ptoks[pi + 1][1]}", f"{tok}-{ptoks[pi + 1][1]}")   # choice:
                             if _exact_choice(a, w) is not None), None)       # 'car paint', 'clear coat' (glossy)
                if pair is not None:
                    assign(a, pair, idx)
                    pi += 2
                    continue
            if _modifier(a, tok) and pi + 1 < len(ptoks) and not _modifier(a, ptoks[pi + 1][1]) \
                    and _exact_choice(a, ptoks[pi + 1][1]) is not None:     # 'shiny chrome': chrome
                notes.append(f"read '{tok} {ptoks[pi + 1][1]}' as {_exact_choice(a, ptoks[pi + 1][1])}")
                del ptoks[pi]
                continue
            if _exact_choice(a, tok) is not None:
                assign(a, tok, idx)
                pi += 1
                continue
            used = glued(pi, a) or route(pi, a)  # 'export ball glb' -> --format glb, 'photo cat.png da3' -> --model
            if used:
                pi += used
                continue
            later = next((j for j in range(pi + 1, len(ptoks)) if _exact_choice(a, ptoks[j][1]) is not None), None)
            if later is not None:    # 'light key spot': this slot's word comes later; it goes first
                ptoks.insert(pi, ptoks.pop(later))
                continue
            other = next((b for b in cmd.args if b is not a and _exact_choice(b, tok) is not None), None)
            # a near word of this choice is never another arg's own word ('cut rock bottom 0.5 x' is no keep), an
            # object's name, a list, range or wildcard of objects, a file name or the name of a file objects came
            # from ('export x.glb --obj crate lantern' wrote the crate alone, for 'blender'; 'web.glb' is no 'web')
            one = tok.strip().lower() in names_low
            named = one or (scene is not None and bool(_objects_named(scene, tok)))
            near_ok = other is None and not named and not _file_like(tok) and \
                not (scene is not None and scene.from_file(tok))
            try:
                val = _choice(a, tok, notes, fuzzy=near_ok)
            except C3DError as e:
                if other is not None:
                    raise fail(_word_of_another(cmd, a, other, tok, kwargs, given, e))
                # objects where export's target goes: the second reading takes them as --obj (_objects_to_flag); if
                # it fails too, the line with every object word in --obj when that line reads, else where they go
                moved = _objects_to_flag(cmd, tokens, scene) if named else None
                if moved is None:
                    raise fail(str(e))
                try:
                    _parse_once(cmd, moved[0], scene)
                    say = " ".join([cmd.name] + [shlex.quote(t) for t in moved[0]])
                except C3DError:
                    say = f"objects go after --obj, like --obj {shlex.quote(moved[1])}"
                raise fail(f"{e}. '{tok}' {'is an object' if one else 'names objects'}: {say}")
            filled.add(a.name)
            kwargs[a.name] = val
            given.add(a.name)
            near.add(a.name)
            pi += 1
            continue
        if a.numbers > 1:                    # 'add cube post 0.1 1': numbers typed apart, one value
            apart = []
            for j in range(pi + 1, len(ptoks)):
                if ptoks[j][0] != ptoks[j - 1][0] + 1:      # (only words typed right after it)
                    break
                apart.append(ptoks[j][1])
            got, used = _gather_numbers(tok, apart, a.numbers)
            if got is not None:
                filled.add(a.name)
                put(a, got)
                pi += 1 + used
                continue
        try:
            assign(a, tok, idx)
        except C3DError as e:
            filled.discard(a.name)
            used = route(pi, a)
            if used:
                pi += used
                continue
            raise fail(str(e))
        pi += 1

    for a in cmd.args:
        if a.name not in kwargs:
            if a.required:
                if a.type == "obj" and scene is not None:
                    fitting = [o for o in scene.objects.values() if not a.kinds or o.kind in a.kinds]
                    if len(fitting) == 1:
                        kwargs[a.name] = fitting[0].name
                        continue
                    if not obj_miss:         # none fits, or several: say so, with the line to type
                        raise _missing_object(cmd, a, kwargs, given, scene)
                own = cmd.missing(a.name, kwargs, frozenset(given)) if cmd.missing is not None else None
                if own:                      # (the command's own words: rotate's 'give the turn too')
                    raise fail(own)
                like = _filled_line(cmd, a, kwargs, given)
                raise fail(f"{cmd.name}: missing <{a.name}> ({a.help}). "
                           + (f"like: {like}. " if like else "") + f"usage: {cmd.usage()}"
                           + (f"  example: {cmd.example}" if cmd.example else ""))
            kwargs[a.name] = a.default
    return kwargs, frozenset(given), notes


def parse(cmd: Command, tokens: List[str], scene: Optional[Scene]) -> Dict[str, Any]:
    """Tokens -> kwargs (see parse_ex, which also returns the typed names and notes)."""
    return parse_ex(cmd, tokens, scene)[0]


def _apostrophe(text: str, i: int) -> bool:
    """text[i] is an apostrophe inside a word (LET'S, o'clock): a letter, not a quote."""
    return text[i] in "'’" and 0 < i < len(text) - 1 and text[i - 1].isalnum() and text[i + 1].isalnum()


def _escape_apostrophes(line: str) -> str:
    """Outside quotes, an apostrophe inside a word ('text LET'S GO') is escaped so shlex keeps it as a letter."""
    out, quote, i = [], None, 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and quote != "'" and i + 1 < len(line):     # an escape: keep it and the next character
            out.append(line[i:i + 2])
            i += 2
            continue
        if quote:
            if ch == quote:
                quote = None
        elif ch == "'" and _apostrophe(line, i):
            out.append("\\'")
            i += 1
            continue
        elif ch in ("'", '"'):
            quote = ch
        out.append(ch)
        i += 1
    return "".join(out)


def split_line(line: str) -> List[str]:
    try:
        return shlex.split(_escape_apostrophes(line), comments=False, posix=True)
    except ValueError as e:
        raise C3DError(f"could not read the command ({e}). Check your quotes")


def split_script(text: str) -> List[str]:
    """Split 'cmd1; cmd2\ncmd3' into lines, respecting quotes (an apostrophe inside a word is not one),
    skipping blanks and # comments."""
    out, buf, quote = [], [], None
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and quote != "'" and i + 1 < len(text) and text[i + 1] != "\n":   # an escaped character
            buf.append(text[i:i + 2])
            i += 2
            continue
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
        elif ch == "'" and _apostrophe(text, i):
            buf.append(ch)
        elif ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch in (";", "\n"):
            out.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    out.append("".join(buf))
    lines = []
    for ln in out:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        for pre in ("c3d ", "./c3d ", "$ c3d ", "$ ./c3d "):          # a line copied with its prompt
            if s.startswith(pre):
                s = s[len(pre):].strip()
                break
        if s:
            lines.append(s)
    return lines


# --------------------------------------------------------------------------
# tool schemas / cheat sheet
# --------------------------------------------------------------------------

def _json_type(a: Arg) -> Dict[str, Any]:
    if a.type in ("float",):
        return {"type": "number"}
    if a.type == "int":
        return {"type": "integer"}
    if a.type == "bool":
        return {"type": "boolean"}
    if a.type == "vec3":
        return {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
    if a.type == "choice":
        return {"type": "string", "enum": list(a.choices or [])}
    return {"type": "string"}


def tool_schema(cmd: Command) -> Dict[str, Any]:
    props, req = {}, []
    for a in cmd.args:
        if a.hidden:                                     # (read when typed, never offered)
            continue
        p = _json_type(a)
        desc = a.help
        if not a.required and a.default is not None and not _placeholder(a):
            desc += f" (default {a._default_str()})"
        p["description"] = desc
        props[a.name] = p
        if a.required:
            req.append(a.name)
    return {"type": "function", "function": {
        "name": "c3d_" + cmd.name.replace("-", "_"),
        "description": cmd.summary + (f". Example: {cmd.example}" if cmd.example else ""),
        "parameters": {"type": "object", "properties": props, "required": req}}}


def ordered_commands() -> List[Command]:
    order = {g: i for i, g in enumerate(GROUP_ORDER)}
    return sorted(COMMANDS.values(), key=lambda c: (order.get(c.group, 99), c.name))


def sheet_line(c: Command, max_width: int = 100) -> str:
    """' name <pos> [pos] .. - summary': positional args only ('..' = more options, see 'help <name>'),
    never cut inside a word: an over-long line first shows trailing optional positionals as '..', then
    loses the summary's example (after its last ': '), then summary words from the end."""
    pos = [a for a in c.args if not a.flag]
    more = any(a.flag and not a.hidden for a in c.args)

    def build(n_pos: int, summary: str) -> str:
        head = " " + " ".join([c.name] + [a.usage() for a in pos[:n_pos]])
        if n_pos < len(pos) or more:
            head += " .."
        return f"{head} - {summary}" if summary else head

    n = len(pos)
    line = build(n, c.summary)
    while len(line) > max_width and n > 0 and not pos[n - 1].required:   # trailing optional positionals -> '..'
        n -= 1
        line = build(n, c.summary)
    if len(line) <= max_width:
        return line
    summary = c.summary
    if ": " in summary:                                  # drop the example after the colon
        summary = summary.rsplit(": ", 1)[0]
    words = summary.split()
    while len(words) > 1 and len(build(n, " ".join(words))) > max_width:
        words.pop()
    return build(n, " ".join(words).rstrip(",:;"))


def cheat_sheet(max_width: int = 100, leave_out: Sequence[str] = ()) -> str:
    """The whole command surface in about 5,000 characters: one line per command (the [help] group, which is
    about the setup rather than the scene, folded into one wrapped line). leave_out: groups not listed (the agent
    leaves out the commands people drive by hand: agent.HAND_GROUPS)."""
    lines = ["c3d <command> ... | Z-up, metres | 'all' = every object"]
    group = None
    setup = []
    for c in ordered_commands():
        if c.group in leave_out:
            continue
        if c.group == "help":
            setup.append(" ".join([c.name] + [a.usage() for a in c.args if not a.flag])
                         + (" .." if any(a.flag and not a.hidden for a in c.args) else ""))
            continue
        if c.group != group:
            group = c.group
            lines.append(f"[{group}]")
        lines.append(sheet_line(c, max_width))
    line = "[help]"
    for i, item in enumerate(setup):                     # wrapped, never cut
        piece = (" " if i == 0 else ", ") + item
        if i and len(line) + len(piece) > max_width - 1:
            lines.append(line + ",")
            line, piece = "", " " + item
        line += piece
    if setup:
        lines.append(line)
    lines.append("<x> needed, [x] optional, .. more options: help <command>. Chain: do \"cmd1; cmd2\"")
    return "\n".join(lines)

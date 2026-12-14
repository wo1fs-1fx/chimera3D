"""Chimera3D's own small-model agent loop: an Ollama model calls Chimera3D commands as native tools.

    c3d agent "cut the rock to 5000 triangles and export it for mixxer"
    c3d agent "make a neon logo that says DROP" --model qwen3.5:2b --steps 8

How it talks to the model (docs/research/chimera-agents.md; every choice below was measured with
tools/eval_agent.py, see docs/agent-eval.md):

* Ollama /api/chat with native tools, think false, temperature 0, num_ctx 8192, stream false, a short
  keep_alive and a reply cap (num_predict).
* At most 16 tools made from the command registry, chosen once per run, so every turn sends the same
  bytes: the core verbs with their everyday arguments, up to three commands the request's words point
  at (in the places of core verbs it has no words for), 'c3d' (any other command line) and 'recipe'.
  Ollama drops a call to a tool that does not exist, so a command the model reaches for by name should
  be a tool. Tool texts carry no examples with numbers: small models copy them.
* The system prompt: short rules, the cheat sheet, the commands that fit the request (face words point at
  face; a picture with points, splats or Mixxer at the photo recipe), the upaxis line for a model the
  request says lies on its face (-y) or back (y), the scene as it is now ('info') and the model and image
  files in the working folder.
* Each tool result is the command's short message (facts with numbers), or 'error: ...' with what to
  type instead, then a reminder of the request and the steps done. Argument words a model invents are
  mapped where that is plain ('triangles' -> amount, 'z': 90 -> axis z, 'rotation': [0, 0, 90] -> rotate
  0,0,90, color1+color2 -> gradient, a fit to the request's own number on the request's axis: '2 metres
  tall' -> fit ... 2 height); colour names go through as typed (scene.NAMED_COLORS has every CSS name).
  Facts about the floor, a size other than the one the request names, a camera move calmer or faster
  than the request asks, and a Mixxer file the request names that is not written yet come back with the
  command that fixes them, and a step that puts the scene back as it was before an earlier step says so.
  'upaxis X y' on a model lying on its face runs as -y, and 'upaxis X z' right after a result that says it
  looks upside down as -z.
* Second chances, once each: an empty reply (a call Ollama dropped) and a plan with no call get a hint;
  calls written as text (JSON, <tool_call>, a command block) are run; a recipe without its file uses the
  one file the request names; a recipe that would resize an object this run already sized keeps its size;
  an answer before the Mixxer file the request names gets a reminder; an answer that names a line a result
  offered but no step ran is asked about, and the line runs when the next answer names it again.
* Guards against going round in circles: a fit or scale when the request asks for no size change, and a
  'normals flip' that would turn a closed mesh inside out when the request does not say flip, are not run;
  the third change by one command to one object gets a note, and a fourth is not run (upaxis: a second, but
  for -z, the upside-down fix, which the refusal names).
* It stops when the model answers, after --steps commands, on the same error twice, or when the model
  twice repeats a call that changed nothing on the same scene (a call whose change was undone since may run
  again) or keeps calling what the guards refuse. undo, models with anything but list (fetch downloads),
  ask, tools and agent are refused, also inside a recipe. The commands run in one session: the scene is
  saved once, at the end, by the caller. The answer is printed without hint text the model copied.

Python: run_agent(request, session, model=..., client=...) -> AgentRun (a scripted client makes the tests
independent of Ollama; tools/eval_agent.py scores real models).
"""
from __future__ import annotations

import difflib
import hashlib
import http.client
import json
import math
import os
import re
import shlex
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import registry as R
from .registry import C3DError, Result
from .scene import NAMED_COLORS, color_key

DEFAULT_MODEL = "hydra:1.0"
DEFAULT_HOST = "http://localhost:11434"
DEFAULT_STEPS = 12
NUM_CTX = 8192
NUM_PREDICT = 512
KEEP_ALIVE = "2m"
MAX_TOOLS = 16
RESULT_MAX = 700               # characters of one tool result sent back (help and lists: LONG_RESULT_MAX)
LONG_RESULT_MAX = 2000
LONG_RESULT_CMDS = {"help", "campresets", "recipes", "recipe", "formats", "list", "info", "models"}
NOT_HERE = {"agent": "the agent cannot start another agent",
            "ask": "ask is a words parser for Chimera Heads; call the commands themselves",
            "tools": "tools prints JSON schemas; you already have the tools"}
FILE_EXTS = (".glb", ".gltf", ".obj", ".ply", ".stl", ".splat", ".spz", ".c3d", ".png", ".jpg", ".jpeg",
             ".webp", ".wav")

# The core verbs offered as tools of their own, with the arguments a request usually needs (every other
# argument still works through the c3d tool). Order = the order the model sees them.
TOOL_SPECS: List[Tuple[str, Sequence[str]]] = [
    ("import", ("file", "name")),
    ("decimate", ("obj", "amount")),
    ("fit", ("obj", "size", "axis")),
    ("scale", ("obj", "factor")),
    ("rotate", ("obj", "axis", "degrees")),
    ("upaxis", ("obj", "axis")),
    ("color", ("obj", "color")),
    ("material", ("obj", "preset", "color")),
    ("text", ("words", "size", "depth", "color", "name")),
    ("lights", ("preset",)),
    ("cammove", ("preset", "bpm", "bars", "seconds", "target")),
    ("export", ("obj", "target", "file")),
    ("world", ("color", "strength")),
    ("photo", ("image", "as", "detail", "size", "points")),
]

# Clearer words for a few arguments (the registry's help is written for people reading 'help').
ARG_HELP = {
    ("*", "obj"): "object name from the scene, or all",
    ("decimate", "amount"): "the number of triangles to keep, as the request says (or a share: 0.5 keeps half)",
    ("fit", "size"): "the size in metres",
    ("scale", "factor"): "2 doubles, 0.5 halves",
    ("rotate", "axis"): "z turns it around the vertical axis (Z is up); x and y tip it over",
    ("rotate", "degrees"): "angle in degrees",
    ("upaxis", "axis"): "the axis that points up in the model now (y for a Y-up model)",
    ("material", "preset"): "the look",
    ("material", "color"): "colour name or #hex (left out: keeps the colour)",
    ("text", "words"): "the words; '|' starts a new line",
    ("text", "size"): "letter height in metres (default 1)",
    ("text", "depth"): "thickness in metres (default 0.2)",
    ("text", "name"): "object name (default: from the words)",
    ("cammove", "preset"): "the move's name: orbit, push-in, crane-up, flyby or idle are calm moves; slingshot, "
                           "half-bar-cuts, barrel-roll, spiral-dive or orbit-whip are fast ones (high motion, for a "
                           "drop). all names: campresets",
    ("cammove", "bars"): "length in bars of 4 beats (default 8)",
    ("cammove", "seconds"): "length in seconds instead of bars, like 10",
    ("cammove", "target"): "object to move round (default all)",
    ("export", "target"): "who opens it: blender, mixxer or web (default blender)",
    ("export", "format"): "file type, only when the request names one (left out: the best for the target)",
    ("export", "file"): "leave it out unless the request names a file or a file type (like scan.ply); the "
                        "default name and type are right for the target",
    ("photo", "as"): "what to make (default mesh)",
    ("photo", "points"): "how many points or splats, like 50000",
    ("import", "name"): "name for the new object",
    ("world", "color"): "background colour, like navy or #101018",
}
# Colour names: scene.NAMED_COLORS is the one list (Chimera3D's own shades, every CSS name and the extra words
# models use; dark grey #404040 is darker than grey, unlike CSS). The parser reads every name in it, with spaces,
# '-' or '_' ('dark grey', 'Dark-Blue'), so tool calls pass colour names on as typed. CSS_COLORS is that list.
CSS_COLORS = NAMED_COLORS


def css_color(value: Any) -> Optional[str]:
    """'dark blue', 'Dark-Blue' -> '#00008b': a colour name's sRGB hex from scene.NAMED_COLORS; None for
    anything that is not a name there (hex, numbers, unknown words)."""
    return NAMED_COLORS.get(color_key(value or "")) if str(value or "").strip() else None


# Tool descriptions where the command's summary reads differently to a model than to a person.
TOOL_DESC = {
    "fit": "scale evenly so a size (longest side, height, width or depth) becomes N metres",
    "rotate": "turn around the world x, y or z axis by degrees; z is the vertical axis",
    "upaxis": "stand up a model made with another up axis: upaxis statue y (was Y-up)",
    "world": "set the background colour (and the light it gives)",
}
# A choice arg's tool enum is its Arg's choices (the registry's schema: material presets, light rigs, export
# targets ...). Here only args that take more than a choice, shown to models as one: rotate's axis also reads
# x,y,z degrees, which models then send instead of an axis.
ARG_ENUMS = {
    ("rotate", "axis"): ["x", "y", "z"],
}

# Words small models use for arguments -> the real names ('*' = every tool).
ARG_ALIASES: Dict[str, Dict[str, str]] = {
    "*": {"object": "obj", "object_name": "obj", "objects": "obj", "model": "obj", "mesh": "obj", "target_object": "obj",
          "colour": "color", "path": "file", "filename": "file", "file_name": "file", "filepath": "file"},
    "decimate": {"triangles": "amount", "tris": "amount", "count": "amount", "faces": "amount", "target": "amount",
                 "ratio": "amount", "polygons": "amount", "polys": "amount", "percent": "amount", "value": "amount",
                 "target_triangles": "amount", "triangle_count": "amount", "keep": "amount"},
    "fit": {"meters": "size", "metres": "size", "length": "size", "value": "size", "dimension": "size",
            "size_m": "size", "target_size": "size"},
    "scale": {"amount": "factor", "ratio": "factor", "value": "factor", "scale": "factor", "times": "factor"},
    "rotate": {"angle": "degrees", "deg": "degrees", "rotation": "degrees", "amount": "degrees", "value": "degrees"},
    "upaxis": {"up": "axis", "up_axis": "axis", "from": "axis"},
    "material": {"style": "preset", "type": "preset", "look": "preset", "material": "preset", "name": "preset"},
    "text": {"text": "words", "content": "words", "string": "words", "word": "words", "label": "words",
             "message": "words", "height": "size", "thickness": "depth"},
    "lights": {"rig": "preset", "style": "preset", "type": "preset", "name": "preset", "lights": "preset",
               "preset_name": "preset"},
    "cammove": {"move": "preset", "name": "preset", "style": "preset", "type": "preset", "camera_move": "preset",
                "tempo": "bpm", "duration": "seconds", "length": "seconds", "time": "seconds", "obj": "target",
                "object": "target"},
    "export": {"for": "target", "destination": "target", "app": "target", "to": "target", "program": "target",
               "name": "file", "type": "format", "file_type": "format", "extension": "format"},
    "photo": {"file": "image", "photo": "image", "picture": "image", "mode": "as", "type": "as", "output": "as",
              "kind": "as", "make": "as", "quality": "detail", "count": "points", "splats": "points"},
    "import": {"as": "name", "object_name": "name"},
    "world": {"background": "color", "colour": "color", "value": "color", "brightness": "strength"},
    "color": {"value": "color", "rgb": "color", "hex": "color"},
}

RULES = """You are the Chimera3D helper. You change a 3D scene by calling tools.
Rules:
- Z is up, sizes are in metres, the front faces -Y. 'all' means every object.
- Use the object names in the scene below. A result tells you the name of anything new.
- Do only what the request asks, with its numbers. Do not export, render or add what it does not ask for.
- Call one tool for each step the request needs. If a result starts with 'error', fix that call as it says.
- Commands without a tool of their own (center, ground, world, gradient, array, sample, render and the
  rest of the list below) go through the c3d tool as one line, like: center rock xy
- When the request is done, stop calling tools and answer in one short sentence."""

EMPTY_HINT = ("Your last reply called a tool that does not exist, so nothing ran. The tools are: {tools}. "
              "For a command without a tool of its own, call the c3d tool with the whole command line, like "
              "command: merge rock{hints}")
# Added after each successful result: small models keep calling tools after the last step unless reminded.
# '{request}' is the request (measured in tools/eval_agent.py; docs/agent-eval.md).
DONE_HINT = ("Done so far: {done}. Request: {request} If all of it is done, answer now in one sentence; call a "
             "tool only for a part not done yet.")
PLAN_HINT = "Do it now: call the tool for the first step. Nothing has changed yet."
# Ollama's answer when it cannot read the model's reply (qwen3.5:2b once wrote a tool call that ended early:
# "XML syntax error on line 14: unexpected EOF"); connection errors do not match.
BROKEN_HINT = ("Your last reply could not be read: its tool call was cut off or broken. Call one tool, with short "
               "arguments, or answer in one sentence if the request is done.")
_BROKEN_RE = re.compile(r"syntax error|unexpected eof|unexpected end|failed to parse|cannot unmarshal|"
                        r"invalid character|unterminated", re.I)
_PLAN_RE = re.compile(r"\b(I will|I'll|I am going to|I'm going to|Let me|Let's|We will|First,? I|Next,? I|"
                      r"Step 1|To do this)\b", re.I)
REPEAT_HINT = ("not run: you already ran this and the scene has not changed since ({first}). If the request "
               "needs nothing more, answer now in one sentence.")


# --------------------------------------------------------------------------
# tools
# --------------------------------------------------------------------------

def _tool_name(cmd_name: str) -> str:
    return cmd_name.replace("-", "_")


def _arg_schema(cmd: R.Command, a: R.Arg) -> Dict[str, Any]:
    full = R.tool_schema(cmd)["function"]["parameters"]["properties"][a.name]
    p = {k: v for k, v in full.items() if k != "description"}
    enum = ARG_ENUMS.get((cmd.name, a.name))
    if enum:
        p = {"type": "string", "enum": list(enum)}
    desc = ARG_HELP.get((cmd.name, a.name))
    if desc is None and a.type == "obj":
        desc = ARG_HELP[("*", "obj")]
    p["description"] = desc or full.get("description") or a.help
    return p


def recipe_tool(recipes: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from .ops import recipes as RC
    allr = recipes if recipes is not None else RC.load_recipes()
    lines = []
    for r in sorted(allr.values(), key=lambda x: x.name):
        req = " ".join(f"<{p.name}>" for p in r.params if p.required)
        opts = [f"{p.name}={'|'.join(p.choices)}" if p.choices else p.name for p in r.params
                if not p.required and p.name not in ("out", "name", "draco")]    # (draco: an expert option)
        lines.append(f"{r.name} {req}".strip() + (f" [{' '.join(opts)}]" if opts else "") + f": {r.summary}")
    desc = "Run a pre-made job of several commands in one call. " + "; ".join(lines)
    return {"type": "function", "function": {
        "name": "recipe", "description": desc,
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string", "enum": sorted(allr), "description": "the recipe"},
            "input": {"type": "string", "description": "the file, photo, object or words it works on "
                                                     "(empty for preview and showcase)"},
            "options": {"type": "string", "description": "key=value options from its list, like: style=neon "
                                                         "color=cyan, or mb=1, or tris=1000"}},
            "required": ["name", "input"]}}}


FREQUENT = ("center", "ground", "move", "world", "gradient", "array", "sample", "render", "views", "merge",
            "normals", "fill-holes", "light", "camera", "info")


def c3d_tool(tool_cmds: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    tools = set(tool_cmds if tool_cmds is not None else [n for n, _ in TOOL_SPECS]) | set(NOT_HERE) | \
        {"undo", "recipe", "recipes"}
    names = [n for n in FREQUENT if n in R.COMMANDS and n not in tools] + \
        [c.name for c in R.ordered_commands() if c.name not in tools and c.name not in FREQUENT
         and c.group != "help"]
    return {"type": "function", "function": {
        "name": "c3d",
        "description": "Run one Chimera3D command line, for every command without a tool of its own: "
                       + ", ".join(names) + ". Example: {\"command\": \"center rock xy\"}",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "the command line, like: ground rock"}},
            "required": ["command"]}}}


# Words that show a request needs a core verb (a verb with none of its words may give its place to a command
# the request points at). Dropped first: the first in DROP_ORDER.
CORE_WORDS: Dict[str, Tuple[str, ...]] = {
    "import": ("import", "load", "open", ".glb", ".obj", ".ply", ".stl", ".gltf", ".spz", ".splat", "file"),
    "decimate": ("triangle", "tris", "decimate", "reduce", "polygon", "poly", "simplif", "lighter", "faces"),
    "fit": ("metre", "meter", " m ", "m tall", "m long", "m wide", "tall", "long", "wide", "size", "high"),
    "scale": ("half", "double", "bigger", "smaller", "times", "scale", "size", "twice"),
    "rotate": ("turn", "rotat", "degree", "spin", "upside", "tilt"),
    "upaxis": ("y-up", "z-up", "upright", "lies", "lying", "up axis", "on its back", "on its side"),
    "color": ("paint", "colour", "color", "red", "blue", "green", "yellow", "orange", "purple", "pink", "white",
              "black", "grey", "gray", "cyan", "magenta"),
    "material": ("material", "metal", "chrome", "gold", "glass", "neon", "glossy", "matte", "shiny", "plastic"),
    "text": ("text", "word", "logo", "letter", "says", "write", "title", "name"),
    "lights": ("light", "rig", "club", "studio", "sunset", "lit"),
    "cammove": ("camera", "orbit", "bpm", "bar", "beat", "fly", "dolly"),
    "export": ("export", "mixxer", "blender", "file", "save", "glb", "ply", "obj", "web", "send"),
    "world": ("background", "sky", "world", "backdrop"),
    "photo": ("photo", "picture", "image", ".png", ".jpg", ".jpeg", ".webp", "depth", "splat", "point"),
}
DROP_ORDER = ("photo", "world", "upaxis", "text", "cammove", "lights", "material", "import", "rotate", "color",
              "scale", "fit", "decimate", "export")
MAX_SWAPS = 3


def tool_specs(request: str = "") -> List[Tuple[str, Optional[Sequence[str]]]]:
    """The commands offered as tools for one request (at most MAX_TOOLS - 2): the core verbs, with up to three
    commands the request points at (request_hints) in the places of core verbs it has no words for.
    (command name, arguments to show; None = the command's own choice)."""
    specs: List[Tuple[str, Optional[Sequence[str]]]] = [(n, k) for n, k in TOOL_SPECS if n in R.COMMANDS]
    if not request:
        return specs[:MAX_TOOLS - 2]
    low = " " + str(request).lower() + " "
    wanted = [h for h in request_hints(request) if h in R.COMMANDS][:MAX_SWAPS]
    free = [n for n in DROP_ORDER if not any(w in low for w in CORE_WORDS.get(n, ()))]
    for h in wanted:
        if not free:
            break
        gone = free.pop(0)
        specs = [(n, k) for n, k in specs if n != gone] + [(h, None)]
    return specs[:MAX_TOOLS - 2]


def _shown_args(cmd: R.Command, keep: Optional[Sequence[str]]) -> List[R.Arg]:
    if keep is not None:
        return [a for a in cmd.args if a.name in keep]
    pos = [a for a in cmd.args if not a.flag]
    flags = [a for a in cmd.args if a.flag and a.type != "bool"]
    return (pos + flags)[:5]


def build_tools(request: str = "") -> List[Dict[str, Any]]:
    """The tool definitions for one run (at most 16): verbs + c3d + recipe. Built once per run, so every turn
    sends the same bytes; the same request gives the same bytes."""
    out: List[Dict[str, Any]] = []
    specs = tool_specs(request)
    for name, keep in specs:
        cmd = R.COMMANDS[name]
        args = _shown_args(cmd, keep)
        props = {a.name: _arg_schema(cmd, a) for a in args}
        req = [a.name for a in args if a.required and not (a.type == "obj")]
        desc = TOOL_DESC.get(cmd.name, cmd.summary)    # (no example: its numbers end up in the calls)
        out.append({"type": "function", "function": {
            "name": _tool_name(cmd.name), "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}})
    out.append(c3d_tool([n for n, _ in specs]))
    if "recipe" in R.COMMANDS:
        out.append(recipe_tool())
    return out[:MAX_TOOLS]


def tool_commands() -> Dict[str, str]:
    """tool name -> command name, for the core verbs."""
    return {_tool_name(n): n for n, _ in TOOL_SPECS if n in R.COMMANDS}


# --------------------------------------------------------------------------
# a tool call -> a command line
# --------------------------------------------------------------------------

def _num_text(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        if math.isfinite(v) and v == int(v) and abs(v) < 1e15:
            return str(int(v))
        return repr(v)
    return str(v)


def _value_text(a: Optional[R.Arg], v: Any) -> str:
    if isinstance(v, dict):                                   # {"x": 1, "y": 2, "z": 3}; a missing axis is 0
        low = {str(k).strip().lower(): x for k, x in v.items()}
        if any(k in low for k in ("x", "y", "z")):
            v = [low.get(k, 0) for k in ("x", "y", "z")]
        else:
            v = list(v.values())
    if isinstance(v, (list, tuple)):
        return ",".join(_num_text(x) for x in v)
    return _num_text(v)


def _args_dict(raw: Any) -> Tuple[Dict[str, Any], List[str]]:
    """Arguments as a model sent them (a dict, a JSON text, or something else) -> dict, notes."""
    if isinstance(raw, dict):
        return dict(raw), []
    if raw is None or raw == "":
        return {}, []
    if isinstance(raw, str):
        try:
            d = json.loads(raw)
            if isinstance(d, dict):
                return d, []
        except (ValueError, RecursionError):           # (RecursionError: JSON nested too deep)
            pass
        return {"_text": raw}, []
    return {}, [f"ignored arguments {str(raw)[:40]!r} (give a JSON object)"]


def _canon(cmd: R.Command, args: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Map a model's argument words onto the command's args: aliases, case, '-' = '_', 'z': 90 -> axis z +
    degrees 90 (a choice word used as the key of a number), near-misses by spelling; the rest is reported."""
    by = {a.name.lower().replace("-", "_"): a for a in cmd.args}
    al = dict(ARG_ALIASES.get("*", {}))
    al.update(ARG_ALIASES.get(cmd.name, {}))
    out: Dict[str, Any] = {}
    notes: List[str] = []
    pending: List[Tuple[str, Any]] = []
    for k, v in args.items():
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        key = str(k).strip().lower().replace("-", "_").lstrip("_")
        if key in by and by[key].name not in out:
            out[by[key].name] = v
            continue
        tgt = (al.get(key) or "").replace("-", "_")
        if tgt in by and by[tgt].name not in out:
            out[by[tgt].name] = v
            continue
        pending.append((key, v))
    for key, v in pending:
        # 'z': 90 -> axis z, degrees 90 ('height': 2 -> axis height, size 2)
        ch = [a for a in cmd.args if a.type == "choice" and a.name not in out and R._exact_choice(a, key)]
        if not ch and cmd.name == "rotate" and key in ("x", "y", "z") and "axis" not in out:
            ch = [next(a for a in cmd.args if a.name == "axis")]
        if ch:
            num = [a for a in cmd.args if a.type in ("float", "int", "str") and a.name not in out
                   and a is not ch[0] and a.name not in ("obj", "name", "file", "words")]
            if num and R._looks_like(R.Arg("v", "float", ""), _value_text(None, v)):
                out[ch[0].name] = R._exact_choice(ch[0], key) if ch[0].type == "choice" else key
                out[num[0].name] = v
                continue
        close = difflib.get_close_matches(key, [n for n, a in by.items() if a.name not in out], n=1, cutoff=0.75)
        if close:
            out[by[close[0]].name] = v
            notes.append(f"read '{key}' as '{by[close[0]].name}'")
            continue
        notes.append(f"ignored '{key}' ({cmd.name} takes: {', '.join(a.name for a in cmd.args)})")
    return out, notes


def _reroute(cmd: R.Command, args: Dict[str, Any]) -> Optional[R.Command]:
    """Another command whose argument names are exactly the keys given, when this one's are not (a model that
    sent color1 and color2 to 'color' meant 'gradient'). Its required arguments must all be there."""
    keys = {str(k).strip().lower().replace("-", "_") for k, v in args.items() if v not in (None, "")}
    mine = {a.name.lower().replace("-", "_") for a in cmd.args}
    al = set(ARG_ALIASES.get("*", {})) | set(ARG_ALIASES.get(cmd.name, {}))
    if not keys or keys <= (mine | al):
        return None
    best = None
    for c in R.ordered_commands():
        if c is cmd or c.name in NOT_HERE or c.group == "help":
            continue
        names = {a.name.lower().replace("-", "_") for a in c.args}
        req = {a.name.lower().replace("-", "_") for a in c.args if a.required and a.type != "obj"}
        if keys <= names and req <= keys and keys - mine:
            if best is None or (c.group == cmd.group and best.group != cmd.group):
                best = c
    return best


def _rotate_lines(args: Dict[str, Any]) -> Optional[List[str]]:
    """rotate given a turn per axis instead of one axis and its degrees ({'rotation': [0, 0, 90]}, {'x': 90,
    'z': 45}) -> ['rotate <obj> x,y,z'], which the command reads as XYZ Euler degrees (= world turns about x,
    then y, then z). None when the call names its axis or has no such turns."""
    al = dict(ARG_ALIASES.get("*", {}))
    al.update(ARG_ALIASES.get("rotate", {}))
    keys = {}
    for k, v in args.items():
        key = str(k).strip().lower().replace("-", "_").lstrip("_")
        keys[al.get(key, key)] = v
    if keys.get("axis") not in (None, ""):
        return None
    vec = keys.get("degrees")
    if isinstance(vec, dict):
        low = {str(k).strip().lower(): x for k, x in vec.items()}
        vec = [low.get(a, 0) for a in "xyz"] if any(a in low for a in "xyz") else None
    elif not isinstance(vec, (list, tuple)):
        per = {a: keys[a] for a in "xyz" if a in keys}
        vec = [per.get(a, 0) for a in "xyz"] if len(per) >= 2 else None    # (one axis: _canon reads 'z': 90)
    if vec is None or len(vec) != 3:
        return None
    try:
        nums = [float(R.number(x)) for x in vec]
    except (ValueError, OverflowError, TypeError):
        return None
    if not any(nums):
        return None
    obj = keys.get("obj")
    head = "rotate" + (f" {shlex.quote(_value_text(None, obj))}" if obj not in (None, "") else "")
    return [f"{head} {','.join(_num_text(n) for n in nums)}"]


def recipe_flags(line: str) -> str:
    """'recipe logo DROP --style neon' -> 'recipe logo DROP style=neon': the parser would read --style as an
    option of the recipe command itself, so a recipe's own options go as key=value."""
    try:
        toks = R.split_line(line)
    except C3DError:
        return line
    if len(toks) < 3 or toks[0].lower() != "recipe" or not any(t.startswith("--") for t in toks[2:]):
        return line
    out = toks[:2]
    i = 2
    while i < len(toks):
        t = toks[i]
        if t.startswith("--") and len(t) > 2 and "=" not in t and i + 1 < len(toks) and not toks[i + 1].startswith("--"):
            out.append(f"{t[2:]}={toks[i + 1]}")
            i += 2
            continue
        out.append(t[2:] if t.startswith("--") and "=" in t else t)
        i += 1
    return " ".join(shlex.quote(t) for t in out)


def call_to_lines(name: str, raw_args: Any) -> Tuple[List[str], List[str]]:
    """One tool call -> the command lines to run and notes for the result. Raises C3DError for a call that
    cannot become a command (an unknown tool, a missing command line)."""
    args, notes = _args_dict(raw_args)
    tname = str(name or "").strip()
    low = tname.lower()
    for pre in ("functions.", "function.", "tools.", "tool."):     # 'functions.decimate' (OpenAI style)
        if low.startswith(pre) and len(low) > len(pre):
            tname, low = tname[len(pre):], low[len(pre):]
            break
    if low in ("c3d", "run", "command", "c3d_command", "cmd", "shell"):
        text = args.get("command") or args.get("cmd") or args.get("line") or args.get("commands") or \
            args.get("_text") or next((v for v in args.values() if isinstance(v, (str, list))), "")
        if isinstance(text, (list, tuple)):                       # several command lines
            text = "\n".join(str(x) for x in text if x is not None)
        text = str(text).strip().strip("`").strip()
        if text.lower().startswith(("do ", "batch ")):
            text = text.split(" ", 1)[1].strip().strip("\"'")
        lines = [recipe_flags(ln) for ln in R.split_script(text)]
        if not lines:
            raise C3DError("the c3d tool needs a command line, like: {\"command\": \"merge rock\"}")
        return lines, notes
    if low == "recipe":
        rname = str(args.pop("name", "") or args.pop("recipe", "") or "").strip()
        parts = [f"recipe {shlex.quote(rname)}" if rname else "recipe"]
        inp = args.pop("input", None)
        if inp is None:
            inp = next((args.pop(k) for k in ("file", "image", "text", "words", "object", "obj", "photo")
                        if k in args and args[k] not in (None, "")), None)
        if isinstance(inp, (list, tuple)):
            inp = " ".join(str(x) for x in inp)
        if inp not in (None, ""):
            parts.append(shlex.quote(str(inp)))
        extra = args.pop("options", None)
        if extra is None:
            extra = args.pop("args", None)
        if extra is None:
            extra = args.pop("values", None) or args.pop("_text", None)
        if isinstance(extra, dict):
            args.update(extra)
            extra = None
        if isinstance(extra, (list, tuple)):
            extra = " ".join(shlex.quote(str(x)) for x in extra)
        if extra:
            parts.append(str(extra))
        for k, v in args.items():                     # recipe params given as arguments of their own
            if v is None or str(v).strip() == "":
                continue
            parts.append(shlex.quote(f"{k}={_value_text(None, v)}"))
        return [recipe_flags(" ".join(parts))], notes
    cmd_name = tool_commands().get(low) or low.replace("_", "-")
    if low.startswith("c3d_"):
        cmd_name = low[4:].replace("_", "-")
    cmd = R.lookup(cmd_name)
    if cmd is None:
        tools = ", ".join(list(tool_commands()) + ["c3d", "recipe"])
        raise C3DError(f"there is no tool called '{tname}'. the tools are: {tools}. for any other command "
                       f"use c3d, like: {{\"command\": \"{cmd_name} ...\"}}")
    if "_text" in args and len(args) == 1:          # a whole line given as the arguments
        return [f"{cmd.name} {args['_text']}"], notes
    if cmd.name == "rotate":
        turns = _rotate_lines(args)
        if turns:                                   # {'rotation': [0, 0, 90]} or {'x': 90, 'z': 45}
            return turns, notes
    other = _reroute(cmd, args)
    if other is not None:                           # 'color' with color1 and color2 is a gradient
        notes.append(f"read as {other.name} (its arguments)")
        cmd = other
    kw, more = _canon(cmd, args)
    notes += more
    toks: List[str] = [cmd.name]
    positional = True
    for a in cmd.args:
        if a.name not in kw:
            if not a.flag:
                positional = False
            continue
        v = kw[a.name]
        if a.type == "bool":
            b = v if isinstance(v, bool) else str(v).strip().lower() in R.TRUE_WORDS
            toks.append(f"--{a.name}" if b else f"--no-{a.name}")
            continue
        text = _value_text(a, v)
        if positional and not a.flag:
            toks.append(shlex.quote(text))
        else:
            positional = False if not a.flag else positional
            toks += [f"--{a.name}", shlex.quote(text)]
    return [" ".join(toks)], notes


# --------------------------------------------------------------------------
# the prompt
# --------------------------------------------------------------------------

def _files_here(session) -> List[str]:
    seen: Dict[str, None] = {}
    dirs = [os.getcwd()]
    sp = getattr(session, "scene_path", None)
    if sp:
        dirs.insert(0, os.path.dirname(sp))
    for d in dict.fromkeys(dirs):
        try:
            for f in sorted(os.listdir(d)):
                if f.startswith((".", "_")) or not f.lower().endswith(FILE_EXTS):
                    continue
                if sp and os.path.join(d, f) == sp:
                    continue
                seen.setdefault(f, None)
        except OSError:
            continue
    return list(seen)[:12]


# Words in a request -> commands without a tool of their own that do it (the system prompt names them).
HINT_WORDS: Dict[str, Tuple[str, ...]] = {
    "middle": ("center", "ground"), "centre": ("center",), "center": ("center",), "centered": ("center",),
    "floor": ("ground", "center"), "ground": ("ground",), "stand": ("ground",),
    "row": ("array",), "copies": ("array", "duplicate"), "copy": ("duplicate",), "array": ("array",),
    "duplicate": ("duplicate",), "scatter": ("sample",), "sprinkle": ("sample",),
    "render": ("render",), "picture": ("render", "views"), "preview": ("views", "render"), "snapshot": ("render",),
    "views": ("views",), "turntable": ("turntable",), "spin": ("turntable",), "gif": ("turntable", "animate"),
    "gradient": ("gradient",), "fade": ("gradient",), "ramp": ("gradient",),
    "lowpoly": ("lowpoly",), "low-poly": ("lowpoly",), "faceted": ("lowpoly",), "polygonal": ("lowpoly",),
    "hole": ("fill-holes",), "holes": ("fill-holes",), "normals": ("normals",), "inward": ("normals",),
    "inside-out": ("normals",), "broken": ("clean", "fill-holes", "normals"), "repair": ("clean", "fill-holes"),
    "fix": ("clean", "fill-holes", "normals"), "weld": ("merge",), "smooth": ("smooth",), "smoother": ("smooth",),
    "subdivide": ("subdivide",), "bumpy": ("noise",), "spotlight": ("light",), "lamp": ("light",),
    "lift": ("move",), "raise": ("move",), "higher": ("move",), "mirror": ("mirror",), "symmetric": ("mirror",),
    "slice": ("cut",), "delete": ("delete",), "remove": ("delete",), "rename": ("rename",), "join": ("join",),
    "combine": ("join",), "texture": ("texture",), "fps": ("settings",), "resolution": ("settings",),
    "thickness": ("solidify",), "animation": ("animate",), "clean": ("clean",), "hide": ("hide",),
    "upside": ("rotate",), "sunlight": ("light",), "face": ("face",), "facing": ("face",),
    "sideways": ("face",), "backwards": ("face",),
}
# How a model lies -> the line that stands it up (said in the system prompt: on a statue lying on its face both
# models ran 'upaxis statue y', which stood it on its head). A file made Z-up and read Y-up lies on its face with
# its head toward -y; one made Y-up and read Z-up lies on its back with its head toward +y.
_FACE_DOWN_RE = re.compile(r"\b(?:on (?:its|his|her|their|the) (?:face|front|belly|stomach|nose)|face[- ]?down|"
                           r"facing (?:down|the floor|the ground))\b", re.I)
_FACE_UP_RE = re.compile(r"\b(?:on (?:its|his|her|their|the) back|face[- ]?up|facing (?:up|the sky|the ceiling))\b",
                         re.I)
# Stray points: these words point at denoise when the request is about points ('the rock is floating' is not).
_STRAY_RE = re.compile(r"\b(stray|floating|float|outliers?|noisy|noise|flyaways?|floaters?|speckles?|specks?|"
                       r"loose)\b", re.I)
_POINTS_RE = re.compile(r"\b(points?|point[- ]cloud|cloud|splats?|scan)\b", re.I)
# 'a light', 'key light', 'warm light' ...: one light (the light command), not a rig (lights); 'light blue' is a
# colour. The rig words are the lights tool's own.
_ONE_LIGHT_RE = re.compile(r"\b(?:a|an|one|single|key|fill|rim|back|warm|cool|cold|soft|hard|point|area|spot|"
                           r"sun|bright|dim|small|big|coloured|colored|blue|red|green|orange|purple|pink|white|"
                           r"yellow|second|another|extra|new)\s+light\b(?!s)(?:\s+([a-z]+))?", re.I)


def _one_light(request: str) -> bool:
    for m in _ONE_LIGHT_RE.finditer(str(request)):
        after = (m.group(1) or "").lower()
        if after and color_key("light" + after) in NAMED_COLORS:      # 'a light blue box': a colour
            continue
        if after in ("rig", "rigs", "setup", "preset", "show"):        # 'a light rig': the lights tool
            continue
        return True
    return False


def request_hints(request: str, limit: int = 4) -> List[str]:
    """Commands without a tool of their own that a request's words point at (by name, alias or HINT_WORDS),
    most mentioned first. One light ('a warm key light') points at light; stray or floating points at
    denoise, and then 'remove' is no delete."""
    tools = {n for n, _ in TOOL_SPECS} | set(NOT_HERE) | {"undo", "recipe", "recipes"}
    low = str(request).lower()
    words = re.findall(r"[a-z][a-z-]+", _FACE_UP_RE.sub(" ", _FACE_DOWN_RE.sub(" ", low)))   # (lying: upaxis)
    score: Dict[str, int] = {}
    if _one_light(request) and "light" in R.COMMANDS:
        score["light"] = 2
    if _STRAY_RE.search(low) and _POINTS_RE.search(low) and "denoise" in R.COMMANDS:
        score["denoise"] = 2
    elif _STRAY_RE.search(low) and _BITS_RE.search(low) and "clean" in R.COMMANDS:
        score["clean"] = 2                      # floating bits on a mesh: clean --bits (a request note says so)
    for w in words:
        for cand in (w, w[:-1] if len(w) > 3 and w.endswith("s") else w):
            hits = list(HINT_WORDS.get(cand, ()))
            for h in hits:
                if h in R.COMMANDS and h not in tools:
                    score[h] = score.get(h, 0) + 1
            if hits:
                break
    if ("denoise" in score or "clean" in score) and "delete" in score and \
            (_STRAY_RE.search(low) and not re.search(r"\b(delete|erase)\b", low)):
        del score["delete"]                     # 'remove the stray points / floating bits': not delete
    ranked = sorted(score, key=lambda k: -score[k])
    return ranked[:limit]


_PICTURE_RE = re.compile(r"\S+\.(?:png|jpe?g|webp)\b", re.I)
_MIXXER_RE = re.compile(r"\bmixx?er\b", re.I)


def recipe_hints(request: str, recipes: Optional[Dict[str, Any]] = None) -> List[str]:
    """Recipes whose name the request says word for word ('Get statue.glb ready for Mixxer' -> mixxer-ready):
    names of two words or more ('to' left out), each word in the request (or with an s); and for a picture
    the request names, the photo recipe its words ask for ('Turn cat.png into a point cloud for Mixxer' ->
    photo-points, '... splats' -> photo-splats, '... for Mixxer' -> photo-to-mixxer)."""
    low = str(request).lower()
    words = set(re.findall(r"[a-z0-9]+", low))
    if recipes is None:
        from .ops import recipes as RC
        try:
            recipes = RC.load_recipes()
        except Exception:  # noqa: BLE001 - the recipes are optional here
            return []
    out = []
    for name in sorted(recipes):
        parts = [w for w in re.split(r"[-_\s]+", name.lower()) if w and w != "to"]
        if len(parts) >= 2 and all(p in words or p + "s" in words for p in parts):
            out.append(name)
    if _PICTURE_RE.search(low) and not out:
        if re.search(r"\bpoint[- ]?clouds?\b|\bpoints\b", low):
            out.append("photo-points")
        elif re.search(r"\bsplats?\b|\bgaussians?\b", low):
            out.append("photo-splats")
        elif _MIXXER_RE.search(low):
            out.append("photo-to-mixxer")
        out = [n for n in out if n in recipes]
    return out


_RADIUS_RE = re.compile(r"\bradi(?:us|i|uses)\b", re.I)
_STACK_RE = re.compile(r"\b(?:on top of|rests? on|resting on|stacked|stack(?:ed|s)? on|sits? on|sitting on|"
                       r"placed on|on the one below|one on top of (?:another|the other)|on top)\b", re.I)
_RIG_RE = re.compile(r"\b(?:rig|rigs|rigged|rigging|skeletons?|bones?|armatures?|skinned|skinning|"
                     r"animations?|animated)\b", re.I)
_BITS_RE = re.compile(r"\b(?:bits?|pieces?|debris|fragments?|chunks?|blobs?|specks?|floaters?)\b", re.I)


def request_notes(request: str, session=None) -> List[str]:
    """Short notes for what a request's words are about where models went wrong (measured on 5 local models,
    13 multi-step jobs): a radius given as add's size (a width), stacking worked out by hand, floating bits
    on a mesh, and a skeleton that the import already left behind."""
    out: List[str] = []
    req = str(request)
    sc = getattr(session, "scene", None)
    objs = list(sc.objects.values()) if sc is not None else []
    if _RADIUS_RE.search(req):
        out.append("add takes a size, which is a width (a diameter). For a radius use --radius: "
                   "add sphere ball --radius 0.3 makes a ball 0.6 m across.")
    if _STACK_RE.search(req):
        out.append("To stand an object on top of another, centred on it: add <shape> <name> --onto <other>, or "
                   "move <obj> --onto <other>. (move --to x,y,z puts the object's centre at the point.)")
    if _STRAY_RE.search(req) and _BITS_RE.search(req) and not _POINTS_RE.search(req) and \
            any(o.kind == "mesh" for o in objs):
        out.append("Floating bits on a mesh: clean <obj> --bits removes the loose pieces much smaller than the "
                   "main one, in one step.")
    rigged = [o for o in objs if isinstance(o.meta, dict) and isinstance(o.meta.get("rig"), dict)]
    if rigged and _RIG_RE.search(req):
        o = rigged[0]
        an = int(o.meta["rig"].get("animations") or 0)
        nb = int(o.meta["rig"].get("bones") or 0)
        gone = f"its skeleton ({nb} bone{'s' if nb != 1 else ''})" + (f" and {an} animation{'s' if an != 1 else ''}"
                                                                        if an else "")
        out.append(f"{o.name} came from a rigged file, and Chimera3D keeps meshes only: {gone} "
                   f"{'were' if an else 'was'} not kept when "
                   f"it was imported, so it is already a static mesh and there is nothing to remove. If the request "
                   f"asks to keep them, do the rest and say in your answer that Chimera3D cannot keep a skeleton "
                   f"or animations.")
    return out


def pose_hints(request: str, obj: str = "<obj>") -> List[str]:
    """Lines for a model said to lie on its face or back: the upaxis that stands it up (see _FACE_DOWN_RE)."""
    out = []
    if _FACE_DOWN_RE.search(str(request)):
        out.append(f"lying on its face (front down): upaxis {obj} -y stands it up facing the camera "
                   f"(upaxis {obj} y would stand it on its head)")
    if _FACE_UP_RE.search(str(request)):
        out.append(f"lying on its back (front up): upaxis {obj} y stands it up")
    return out


def system_prompt(session, request: str = "") -> str:
    from .ops import recipes as RC
    sc = session.scene
    lines = [RULES, "", "Commands (for the c3d tool):", R.cheat_sheet()]
    rec: Dict[str, Any] = {}
    try:
        rec = RC.load_recipes()
        if rec:
            lines += ["", "Recipes (recipe tool): " + ", ".join(sorted(rec))]
    except Exception:  # noqa: BLE001 - the recipes are optional here
        pass
    hints = request_hints(request) if request else []
    notes = request_notes(request, session) if request else []
    if any("rigged file" in n for n in notes):
        hints = [h for h in hints if h != "animate"]        # (a model's own animations, not a preview to render)
    if hints:
        tools = {n for n, _ in tool_specs(request)}
        lines += ["", "For this request these commands may help:"] + \
            [R.sheet_line(R.COMMANDS[h]).strip() + ("" if h in tools else " (through the c3d tool)") for h in hints]
    named = recipe_hints(request, rec) if request and rec else []
    if named:
        lines += ["", "The request names a recipe (recipe tool):"] + \
            [" ".join([r.name] + [f"<{p.name}>" for p in r.params if p.required]) + f" - {r.summary}"
             for r in (rec[n] for n in named)]
    if notes:
        lines += ["", "Notes for this request:"] + [f"- {n}" for n in notes]
    geo = [o.name for o in sc.objects.values() if o.kind in ("mesh", "points", "splats")]
    poses = pose_hints(request, geo[0] if len(geo) == 1 else "<obj>") if request else []
    if poses:
        lines += ["", "How to stand it up:"] + poses
    lines += ["", "Scene now:", sc.summary(max_objects=15)]
    files = _files_here(session)
    if files:
        lines.append("Files here: " + ", ".join(files))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Ollama
# --------------------------------------------------------------------------

def ollama_url(host: Optional[str] = None) -> str:
    """An Ollama address as a URL: 'fx2.local' -> http://fx2.local:11434 (Ollama's port when none is given),
    '0.0.0.0:11434' (a server's listen address, as in $OLLAMA_HOST) -> http://0.0.0.0:11434."""
    h = str(host or DEFAULT_HOST).strip().rstrip("/")
    if not re.match(r"^https?://", h, re.I):
        h = "http://" + h
    m = re.match(r"^(http://)(\[[^\]]+\]|[^/:]+)(:\d+)?(/.*)?$", h, re.I)
    if m and not m.group(3):                      # (https without a port stays on 443: a proxy)
        h = f"{m.group(1)}{m.group(2)}:11434{m.group(4) or ''}"
    return h


def default_host() -> str:
    """$OLLAMA_HOST when set (as Ollama's own command line reads it), else localhost:11434."""
    return ollama_url(os.environ.get("OLLAMA_HOST") or DEFAULT_HOST)


class Ollama:
    """A tiny /api/chat client (stdlib only)."""

    def __init__(self, host: str = DEFAULT_HOST, timeout: float = 300.0):
        self.host = ollama_url(host)
        self.timeout = timeout
        self.think_ok = True

    def _post(self, path: str, body: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        req = urllib.request.Request(self.host + path, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            return json.loads(r.read().decode("utf-8") or "{}")

    def models(self) -> List[str]:
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=10) as r:
                d = json.loads(r.read().decode("utf-8") or "{}")
        except (urllib.error.URLError, OSError, ValueError, RecursionError, http.client.HTTPException) as e:
            raise C3DError(f"cannot reach Ollama at {self.host} ({getattr(e, 'reason', None) or type(e).__name__}). "
                           f"start it (ollama serve) or give --host http://<computer>:11434") from None
        models = d.get("models") if isinstance(d, dict) else None
        return [str(m.get("name")) for m in models or [] if isinstance(m, dict) and m.get("name")]

    def chat(self, body: Dict[str, Any]) -> Dict[str, Any]:
        body = dict(body)
        if not self.think_ok:
            body.pop("think", None)
        for _ in range(2):
            try:
                return self._post("/api/chat", body)
            except urllib.error.HTTPError as e:
                try:
                    msg = json.loads(e.read().decode("utf-8") or "{}").get("error", "")
                except (ValueError, OSError, AttributeError, RecursionError, http.client.HTTPException):
                    msg = str(e)
                if "think" in msg.lower() and "think" in body:          # a model without thinking
                    body.pop("think", None)
                    self.think_ok = False
                    continue
                if "not found" in msg.lower():
                    raise C3DError(f"Ollama has no model '{body.get('model')}'. pull it (ollama pull "
                                   f"{body.get('model')}) or pick another with --model") from None
                if "does not support tools" in msg.lower():
                    raise C3DError(f"{body.get('model')} cannot call tools. use --model hydra:1.0 or "
                                   f"qwen3.5:2b") from None
                raise C3DError(f"Ollama said: {msg or e}") from None
            except (urllib.error.URLError, OSError) as e:
                if isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError):
                    raise C3DError(f"Ollama at {self.host} did not answer in {self.timeout:.0f}s (a model still "
                                   f"loading, or a busy computer). try again, or a smaller --model") from None
                raise C3DError(f"cannot reach Ollama at {self.host} ({getattr(e, 'reason', e)}). start it "
                               f"(ollama serve) or give --host") from None
            except http.client.HTTPException as e:     # IncompleteRead, BadStatusLine, LineTooLong ...
                raise C3DError(f"Ollama's reply was cut off or broken ({type(e).__name__}). try again") from None
            except (ValueError, RecursionError):         # (not JSON, or JSON nested too deep to read)
                raise C3DError("Ollama sent a reply that is not JSON") from None
        raise C3DError("Ollama refused the request twice")

    def unload(self, model: str) -> None:
        try:
            self._post("/api/chat", {"model": model, "messages": [], "keep_alive": 0}, timeout=30)
        except (urllib.error.URLError, OSError, ValueError, RecursionError, http.client.HTTPException):
            pass


# --------------------------------------------------------------------------
# the loop
# --------------------------------------------------------------------------

@dataclass
class Step:
    tool: str
    args: Any
    line: str
    ok: bool
    message: str
    files: List[str] = field(default_factory=list)
    seconds: float = 0.0
    via_text: bool = False


@dataclass
class AgentRun:
    request: str
    model: str
    steps: List[Step] = field(default_factory=list)
    answer: str = ""
    stop: str = ""
    turns: int = 0
    seconds: float = 0.0
    prompt_tokens: int = 0              # the largest prompt the model read (Ollama's prompt_eval_count)
    out_tokens: int = 0
    tools_bytes: int = 0
    system_chars: int = 0
    changed: bool = False

    @property
    def files(self) -> List[str]:
        out: List[str] = []
        for s in self.steps:
            for f in s.files:
                if f not in out:
                    out.append(f)
        return out

    def transcript(self) -> str:
        lines = [f"agent {self.model}: {self.request}"]
        for i, s in enumerate(self.steps, 1):
            first = (s.message.splitlines() or [""])[0]
            mark = "" if s.ok else "error: "
            if not s.ok and first.startswith("error: "):
                mark = ""
            tag = " (from text)" if s.via_text else ""
            lines.append(f"{i:>2}. {s.line or s.tool}{tag} -> {mark}{_cut(first, 150)}")
        if self.answer:
            lines.append(f"answer: {_cut(self.answer, 300)}")
        lines.append(f"stopped: {self.stop} | {len(self.steps)} steps, {self.turns} turns, {self.seconds:.1f}s, "
                     f"prompt {self.prompt_tokens:,} tokens")
        return "\n".join(lines)


def _cut(s: str, n: int) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n - 3].rstrip() + "..."


def _count(v: Any) -> int:
    """A token count from a reply (0 for anything that is not a whole number)."""
    try:
        return max(0, int(v or 0))
    except (TypeError, ValueError, OverflowError):
        return 0


def _tool_calls(raw: Any) -> List[Dict[str, Any]]:
    """A reply's tool_calls as a list of {'function': {'name', 'arguments'}} (a single call or calls in another
    shape are read; anything else is left out)."""
    items = [raw] if isinstance(raw, dict) else list(raw) if isinstance(raw, (list, tuple)) else []
    out = []
    for c in items:
        if not isinstance(c, dict):
            continue
        fn = c.get("function") if isinstance(c.get("function"), dict) else \
            {"name": c.get("name"), "arguments": c.get("arguments", c.get("parameters"))} if c.get("name") else None
        if fn is not None:
            out.append(dict(c, function=fn))
    return out


def _result_text(line: str, res: Optional[Result], err: Optional[str], notes: List[str]) -> str:
    """What the model reads back: the facts or the error, short."""
    if err is not None:
        text = f"error: {err}"
        if notes:
            text += f"\n(note: {'; '.join(notes)})"
        return text
    msg = res.message if res is not None else "ok"
    cmd = (line.split() or [""])[0].lower()
    cap = LONG_RESULT_MAX if cmd in LONG_RESULT_CMDS else RESULT_MAX
    if len(msg) > cap:
        msg = msg[:cap].rsplit("\n", 1)[0] + "\n(cut short)"
    parts = [msg]
    if res is not None and res.files:
        parts.append("files: " + ", ".join(os.path.basename(f) for f in res.files[:6]))
    if notes:
        parts.append(f"(note: {'; '.join(notes)})")
    return "\n".join(parts)


_FENCE_RE = re.compile(r"```([a-zA-Z0-9_-]*)[ \t]*\n(.*?)```", re.S)
_FENCE_LANGS = ("", "c3d", "sh", "bash", "shell", "zsh", "console", "text", "txt", "plaintext")
_TOOLCALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def calls_from_text(content: str) -> List[Dict[str, Any]]:
    """Tool calls a model wrote as text instead of calling: <tool_call>{...}</tool_call>, a JSON object with
    name and arguments, or command lines in a fenced code block. Prose is never run."""
    text = str(content or "")
    calls: List[Dict[str, Any]] = []
    for m in _TOOLCALL_RE.finditer(text):
        try:
            d = json.loads(m.group(1))
        except (ValueError, RecursionError):             # (RecursionError: JSON nested too deep)
            continue
        if isinstance(d, dict) and d.get("name"):
            calls.append({"function": {"name": d["name"], "arguments": d.get("arguments") or d.get("parameters")
                                       or {}}})
    if calls:
        return calls
    s = text.strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, re.S)
    if m:
        s = m.group(1).strip()
    if s[:1] in "{[" and s[-1:] in "}]":
        try:
            d = json.loads(s)
        except (ValueError, RecursionError):
            d = None
        for item in (d if isinstance(d, list) else [d]):
            c = _json_call(item)
            if c is not None:
                calls.append(c)
        if calls:
            return calls
    for m in _FENCE_RE.finditer(text):
        if m.group(1).lower() not in _FENCE_LANGS:            # python and the like are code, not commands
            continue
        lines = [ln for ln in R.split_script(m.group(2))]
        safe = _safe_split(lines)                   # (every line must read as a command; prose is never run)
        if lines and len(safe) == len(lines) and all(R.lookup((R.split_line(ln) or [""])[0]) is not None
                                                     for ln in safe):
            calls += [{"function": {"name": "c3d", "arguments": {"command": ln}}} for ln in lines]
    return calls


def _json_call(d: Any) -> Optional[Dict[str, Any]]:
    """{"name": tool or command, "arguments": {...}}, {"command": "a line"} or {"tool": name, ...} -> a call."""
    if not isinstance(d, dict):
        return None
    name = d.get("name") or d.get("tool") or d.get("function")
    args = d.get("arguments", d.get("parameters", d.get("args")))
    if isinstance(name, str) and name and (isinstance(args, dict) or args is None):
        if args is None:
            args = {k: v for k, v in d.items() if k not in ("name", "tool", "function")}
        return {"function": {"name": name, "arguments": args}}
    if isinstance(d.get("command"), str) and d["command"].strip():
        return {"function": {"name": "c3d", "arguments": {"command": d["command"]}}}
    return None


def _safe_split(lines: List[str]) -> List[str]:
    out = []
    for ln in lines:
        try:
            R.split_line(ln)
            out.append(ln)
        except C3DError:
            return []
    return out


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
MODEL_EXTS = (".glb", ".gltf", ".obj", ".ply", ".stl", ".splat", ".spz")
REQUEST_FILES: List[str] = []            # file names the current request mentions that exist (set by run_agent)


def files_in(request: str, session) -> List[str]:
    """File names in a request that exist in the working folder or the scene's folder."""
    out = []
    dirs = [os.getcwd()] + ([os.path.dirname(session.scene_path)] if getattr(session, "scene_path", None) else [])
    for w in re.findall(r"[\w./~-]+\.[A-Za-z0-9]{2,5}\b", str(request)):
        w = w.strip(".,;:")
        if any(os.path.isfile(os.path.join(d, os.path.expanduser(w))) for d in dirs) or os.path.isfile(
                os.path.expanduser(w)):
            out.append(w)
    return list(dict.fromkeys(out))


FLOOR_WORDS = ("floor", "ground", "stand", "standing", "upright", "middle", "center", "centre")


def _bottoms(session) -> Dict[str, Tuple[float, float, float]]:
    """name -> (bottom z, centre x, centre y) of every visible geometry object."""
    out: Dict[str, Tuple[float, float, float]] = {}
    try:
        sc = session.scene
        for o in sc.objects.values():
            if o.kind in ("mesh", "points", "splats") and o.visible:
                b = sc.bounds(o)
                if b is not None:
                    out[o.name] = (float(b[0][2]), float((b[0][0] + b[1][0]) / 2), float((b[0][1] + b[1][1]) / 2))
    except Exception:  # noqa: BLE001 - facts only
        pass
    return out


def floor_notes(before: Dict[str, Tuple[float, float, float]], after: Dict[str, Tuple[float, float, float]],
                request: str) -> List[str]:
    """Facts about the floor after a step: an object it pushed below the floor, or (when the request talks about
    the floor) one it left above it, with the command that fixes it."""
    floor = any(w in request.lower() for w in FLOOR_WORDS)
    notes = []
    for name, (z, cx, cy) in after.items():
        old = before.get(name)
        if old is not None and max(abs(old[0] - z), abs(old[1] - cx), abs(old[2] - cy)) < 1e-6:
            continue                                # this step did not move it
        if z < -0.01:
            notes.append(f"{name}'s bottom is now {-z:.2f} m below the floor (z=0); to stand it on the floor: "
                         f"ground {name}")
        elif z > 0.01 and floor:
            notes.append(f"{name} is not on the floor yet: it floats {z:.2f} m above it. ground {name} puts it "
                         f"on the floor")
    return notes[:2]


def _fingerprint(session) -> str:
    """A digest of the scene now: the summary, materials, world and settings, and every object's transform,
    flags and geometry bytes (face winding and shading count: 'normals flip' changes it). Tells a call that
    changed nothing from one that did."""
    try:
        sc = session.scene
        h = hashlib.sha1()
        mats = sorted((k, tuple(round(float(x), 5) for x in m.color), m.preset, round(float(m.metallic), 4),
                       round(float(m.emission_strength), 4), m.texture) for k, m in sc.materials.items())
        h.update("|".join([sc.summary(max_objects=500), json.dumps(sc.world, sort_keys=True, default=str),
                           str(mats), json.dumps(sc.meta, sort_keys=True, default=str), str(sc.fps),
                           str(sc.frame_start), str(sc.frame_end), str(sc.active_camera)]).encode("utf-8", "replace"))
        for o in sc.objects.values():
            h.update(repr((o.name, o.kind, tuple(o.location), tuple(o.rotation), tuple(o.scale), tuple(o.materials),
                           o.parent, o.visible)).encode())
            d = o.data
            if d is None:
                continue
            for key in getattr(type(d), "ARRAYS", ()):
                arr = getattr(d, key, None)
                if arr is not None:
                    h.update(key.encode())
                    h.update(np_bytes(arr))
            for attr in ("smooth", "point_size", "lens_mm", "kind", "power", "color", "size", "spot_angle"):
                if hasattr(d, attr):
                    h.update(repr((attr, getattr(d, attr))).encode())
            anim = getattr(d, "anim", None)
            if anim is not None:
                h.update(repr((anim.preset, anim.n_frames, sorted((anim.params or {}).keys()))).encode())
                h.update(np_bytes(anim.positions))
        return h.hexdigest()
    except Exception:  # noqa: BLE001 - only a guard: when in doubt, nothing is a repeat
        return str(time.time())


def np_bytes(arr) -> bytes:
    import numpy as np
    a = np.ascontiguousarray(arr)
    return a.tobytes() if a.size <= 4_000_000 else a[:: max(1, a.shape[0] // 1_000_000)].tobytes()


def _norm_line(line: str) -> str:
    try:
        return " ".join(R.split_line(line)).lower()
    except C3DError:
        return line.strip().lower()


# --------------------------------------------------------------------------
# guards: what may run inside the agent, and what a step changed
# --------------------------------------------------------------------------

def _parsed(line: str, scene=None) -> Optional[Tuple[R.Command, Dict[str, Any]]]:
    """(command, its arguments) as the session reads the line; None when it would not read (the session then
    says why)."""
    try:
        toks = R.split_line(line)
        if not toks:
            return None
        cmd = R.find_command(toks[0], toks[1:], [])
        kw = R.parse_ex(cmd, toks[1:], scene if cmd.needs_scene else None)[0]
    except Exception:  # noqa: BLE001 - a guard only: the session gives the real error
        return None
    return cmd, kw


def refused(line: str) -> Optional[str]:
    """Why a command line may not run inside the agent, or None: agent, ask and tools (NOT_HERE), undo, and models
    with anything but list (fetch downloads a depth model, however it is typed: 'models download da3', 'models
    action=fetch', '--action=fetch', a typo). The command is found the way the session finds it. The steps of a
    recipe the agent runs obey it too (Runner.run asks the session's agent_guard)."""
    try:
        toks = R.split_line(line)
    except C3DError:
        return None
    if not toks:
        return None
    try:
        cmd = R.find_command(toks[0], toks[1:], [])
    except C3DError:
        return None
    if cmd.name in NOT_HERE:
        return f"{cmd.name}: not here ({NOT_HERE[cmd.name]})"
    if cmd.name == "undo":
        return "undo: not inside the agent. say what to change instead (the scene is saved only at the end)"
    if cmd.name == "models":
        try:
            action = R.parse_ex(cmd, toks[1:], None)[0].get("action")
        except Exception:  # noqa: BLE001 - not plainly 'list': refused
            action = None
        if action != "list":
            return ("models fetch: not inside the agent (it downloads a depth model; only 'models list' runs here). "
                    "say in your answer that the person can run: c3d models fetch da3")
    return None


SIZE_CMDS = ("fit", "scale")
_SIZE_RE = re.compile(
    r"\d\s*(?:mm|cm|m|km|in|inch|inches|ft|feet|foot|%|x)\b|\bx\s*\d|"
    r"\b(?:met(?:re|er)s?|(?:milli|centi)met(?:re|er)s?|tall(?:er)?|short(?:er)?|high(?:er)?|height|wide|wider|"
    r"width|narrow(?:er)?|long(?:er)?|length|deep(?:er)?|depth|thick(?:er)?|thin(?:ner)?|sized?|sizes|resized?|"
    r"big(?:ger|gest)?|small(?:er|est)?|large[rs]?|largest|tiny|huge|giant|half|halved?|double[ds]?|twice|times|"
    r"scaled?|scales|scaling|shrink|shrunk|grow|enlarged?|fit|fits|stretch(?:ed)?|squash(?:ed)?|flatten(?:ed)?|"
    r"proportions?|dimensions?)\b", re.I)
_FLIP_RE = re.compile(r"\b(flip|flipped|flipping|invert|inverted|inside[- ]out|reverse|reversed)\b", re.I)
# Commands that make something new (counted as edits of one object they are not) or change nothing.
CREATES = {"add", "text", "duplicate", "array", "light", "camera", "sample", "import", "open", "new", "photo",
           "depthmap", "to-points", "points-to-mesh", "separate", "join", "recipe", "rename", "hide", "show"}
MAX_EDITS = 3                   # changes by one command to one object in one request; one more is not run
# Commands that fix something once: upaxis turns an object again from where it is each time (qwen3.5:2b ran
# 'upaxis statue y' / 'upaxis statue z' by turns and left a statue it had stood up lying again). 'upaxis <obj>
# -z' (upside down: the fix upaxis itself offers after a turn) keeps the usual limit.
EDIT_LIMITS = {"upaxis": 1}


def edit_limit(line: str, session, ekey: Optional[Tuple[str, str]]) -> int:
    """How many changes ekey's command may make to its object in one request (see EDIT_LIMITS)."""
    if ekey is None:
        return 0
    if ekey[0] == "upaxis":
        got = _parsed(line, session.scene)
        if got is not None and str(got[1].get("axis") or "").strip().lower() == "-z":
            return MAX_EDITS
    return EDIT_LIMITS.get(ekey[0], MAX_EDITS)


def asks_for_size(request: str) -> bool:
    """The request names a size or a size change ('2 m tall', '50 cm', 'half as big', 'bigger', 'resize')."""
    return bool(_SIZE_RE.search(str(request)))


def _closed_and_outward(sc, o) -> bool:
    """A mesh with no open edge (vertices at one place counted as one, as 'normals' sees it) whose faces point
    outward (positive signed volume)."""
    import numpy as np
    from . import mesh_utils as mu
    try:
        if o.kind != "mesh" or o.data is None or not o.data.n_faces:
            return False
        f = np.asarray(o.data.faces, dtype=np.int64)
        ids, _ = mu.topo_ids(o.data.positions)
        count = mu.unique_edges(np.asarray(ids, dtype=np.int64)[f])[2]
        if not len(count) or bool((np.asarray(count) != 2).any()):
            return False
        return mu.signed_volume(sc.world_positions64(o), f) > 0
    except Exception:  # noqa: BLE001 - a guard only
        return False


def gate(line: str, session, request: str) -> Optional[str]:
    """'not run: ...' for a call that would undo the request's own result, else None: a fit or scale when the
    request asks for no size change (qwen3.5:2b resized an upright statue with fit after fit), and a 'normals
    flip' that would turn a closed, outward mesh inside out when the request does not say flip (it cycled
    recalc / flip / smooth / flat)."""
    got = _parsed(line, session.scene)
    if got is None:
        return None
    cmd, kw = got
    if cmd.name in SIZE_CMDS and not asks_for_size(request):
        return (f"not run: the request asks for no size change, and {cmd.name} changes the size. Do only what the "
                f"request asks; if it is done, answer now in one sentence.")
    if cmd.name == "normals" and str(kw.get("mode") or "").lower() == "flip" and not _FLIP_RE.search(request):
        sc = session.scene
        try:
            targets = sc.select(str(kw.get("obj")), ("mesh",))
        except Exception:  # noqa: BLE001
            targets = []
        closed = [o.name for o in targets if _closed_and_outward(sc, o)]
        if closed:
            return (f"not run: {', '.join(closed[:3])} is closed and its faces point outward, as they should; flip "
                    f"would turn it inside out. If the request is done, answer now in one sentence.")
    return None


def edit_key(line: str, session) -> Optional[Tuple[str, str]]:
    """(command, object) for a call that changes one object in place (rotate, fit, normals, denoise ...), or
    (command, '') for one without an object (lights, world, cammove); None for calls that make something new."""
    got = _parsed(line, session.scene)
    if got is None:
        return None
    cmd, kw = got
    if not cmd.mutates or cmd.name in CREATES:
        return None
    arg = next((a.name for a in cmd.args if a.type == "obj"), None)
    return cmd.name, (str(kw.get(arg) or "").lower() if arg else "")


def keep_size(line: str, session, sized: Dict[str, str]) -> Optional[Tuple[str, str]]:
    """A recipe with size and file params (mixxer-ready) on an object an earlier step of this run resized (fit,
    scale): the same recipe with size= that object's longest side now, so the recipe's own fit keeps the size
    ('fit rock 2 height', then 'recipe mixxer-ready size=2' left a wide rock 1.02 m tall). -> (line, note)."""
    if not sized:
        return None
    try:
        toks = R.split_line(line)
    except C3DError:
        return None
    if len(toks) < 2 or toks[0].lower() != "recipe":
        return None
    from .ops import recipes as RC
    from .scene import GEOMETRY_KINDS
    try:
        rec = RC.get_recipe(toks[1])
        if rec.param("size") is None or rec.param("file") is None:
            return None
        params, _ = RC.bind(rec, shlex.join(toks[2:]), found=RC.findable(session))
    except C3DError:
        return None
    sc = session.scene
    geo = [o for o in sc.objects.values() if o.kind in GEOMETRY_KINDS]
    v = str(params.get("file") or "").strip()
    if not v:
        objs = geo if len(geo) == 1 else []
    elif v.lower() in RC.ALL_WORDS:
        objs = geo
    else:
        objs = [o for o in geo if o.name.lower() == v.lower()]
    if len(objs) != 1:
        return None
    o = objs[0]
    why = sized.get(o.name.lower()) or sized.get("*")
    b = sc.bounds(o) if why else None
    if b is None:
        return None
    longest = float((b[1] - b[0]).max())
    if not (math.isfinite(longest) and longest > 0):
        return None
    size = f"{longest:.4g}"
    parts = ["recipe", shlex.quote(rec.name)]
    for p in rec.params:
        val = str(params.get(p.name, "") or "")
        if p.name == "size":
            val = size
        elif p.name == "file":
            val = v or o.name
        elif val == str(p.default or ""):
            continue
        parts.append(shlex.quote(f"{p.name}={val}"))
    return " ".join(parts), (f"kept {o.name}'s size from '{_cut(why, 60)}': size={size} ({rec.name} sets the "
                             f"longest side to size)")


_SPEC_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(mm|cm|m|met(?:re|er)s?|(?:centi|milli)met(?:re|er)s?)\s+"
                      r"(tall|high|wide|long|deep)\b", re.I)
_SPEC_AXIS = {"tall": "height", "high": "height", "wide": "width", "long": "longest", "deep": "depth"}


def _size_spec(request: str) -> Optional[Tuple[float, str]]:
    """(metres, word) of the one size a request names ('2 metres tall' -> (2.0, 'tall')); None for none or
    several, or a letter height ('letters 0.5 m tall' is no object's size)."""
    specs = _SPEC_RE.findall(str(request))
    if len(specs) != 1 or re.search(r"\b(letters?|text|words?)\b", str(request), re.I):
        return None
    num, unit, word = specs[0]
    u = unit.lower()
    try:
        value = float(num.replace(",", ".")) * (0.001 if u.startswith(("mm", "milli")) else
                                                0.01 if u.startswith(("cm", "centi")) else 1.0)
    except ValueError:
        return None
    return (value, word.lower()) if value > 0 else None


def fit_axis(line: str, session, request: str) -> Optional[Tuple[str, str]]:
    """A fit to the request's own number on another axis than the request's word ('2 metres tall', and qwen3.5:2b
    ran 'fit slab 2 longest': a wide slab came out 0.5 m tall) -> (the fit on the request's axis, note)."""
    spec = _size_spec(request)
    if spec is None:
        return None
    got = _parsed(line, session.scene)
    if got is None or got[0].name != "fit":
        return None
    kw = got[1]
    try:
        size = float(R.number(str(kw.get("size")), "float"))
    except (ValueError, OverflowError, TypeError):
        return None
    value, word = spec
    want = _SPEC_AXIS[word]
    axis = str(kw.get("axis") or "longest").lower()
    if abs(size - value) > 0.01 * value or axis == want or (want == "longest" and axis in ("x", "y", "z")):
        return None
    obj = str(kw.get("obj") or "")
    return (f"fit {shlex.quote(obj)} {size:g} {want}" if obj else f"fit {size:g} {want}",
            f"read as {want}: the request says {value:g} m {word}")


def upaxis_flip(line: str, session, steps: Sequence["Step"]) -> Optional[Tuple[str, str]]:
    """'upaxis X z' (a no-op: z is up already) right after this run's upaxis on X said it looks upside down ->
    'upaxis X -z', the turn that result offered (qwen3.5:2b sent 'upaxis statue z'). -> (line, note) or None."""
    got = _parsed(line, session.scene)
    if got is None or got[0].name != "upaxis" or str(got[1].get("axis") or "").lower() != "z":
        return None
    obj = str(got[1].get("obj") or "")
    last = next((x for x in reversed(list(steps)) if _ran(x)), None)
    if last is None or not last.line.lower().startswith("upaxis") or "looks upside down" not in last.message:
        return None
    lp = _parsed(last.line, session.scene)
    if lp is None or str(lp[1].get("obj") or "").lower() != obj.lower():
        return None
    return (f"upaxis {shlex.quote(obj)} -z" if obj else "upaxis -z",
            "read as -z: the last upaxis said it looks upside down (z alone changes nothing)")


def upaxis_pose(line: str, session, request: str) -> Optional[Tuple[str, str]]:
    """'upaxis X y' when the request says the model lies on its face (a file made Z-up and read Y-up: its head points
    to -y) -> 'upaxis X -y'; '-y' when it lies on its back -> 'y'. Both models ran 'upaxis statue y' on 'came in
    lying on its face', which stood the statue on its head. -> (line, note) or None."""
    down, up = bool(_FACE_DOWN_RE.search(str(request))), bool(_FACE_UP_RE.search(str(request)))
    if down == up:
        return None
    got = _parsed(line, session.scene)
    if got is None or got[0].name != "upaxis":
        return None
    kw = got[1]
    axis, want = str(kw.get("axis") or "").lower(), ("-y" if down else "y")
    if axis not in ("y", "-y") or axis == want:
        return None
    obj = str(kw.get("obj") or "")
    return ((f"upaxis {shlex.quote(obj)} {want}" if obj else f"upaxis {want}"),
            f"read as {want}: the request says it lies on its {'face' if down else 'back'}")


# A command line written in an answer: the agent checks it ran (hydra:1.0 answered 'upaxis statue -z (now z-up,
# upright). Done.' after a result offered that line, without calling it)
_LINE_IN_TEXT_RE = re.compile(r"\b(?:upaxis|face|rotate|ground|center|fit|scale|export|denoise|normals|decimate|move|"
                              r"recipe)\s+[\w.-]+(?:\s+[-\w.,%]+)?(?:\s+[-\w.,%]+)?", re.I)
CLAIM_HINT = ("Your answer names '{line}', which has not run. If it is needed, call it now; else answer again "
              "without it.")


def unrun_claim(answer: str, steps: Sequence["Step"]) -> Optional[str]:
    """A command line the answer names that a result of this run offered (after ': ', 'use ', 'try ' or '(') but no
    step ran, else None."""
    ran = [_norm_line(x.line) for x in steps if _ran(x)]
    said = "\n".join(x.message for x in steps).lower()
    for m in _LINE_IN_TEXT_RE.finditer(str(answer or "")):
        words = m.group(0).strip().rstrip(".,").split()
        least = 2 if words[0].lower() in ("ground", "face", "center") else 3
        for n in range(len(words), least - 1, -1):  # the longest form a result offers ('upaxis statue -z')
            cand = " ".join(words[:n])
            low = cand.lower()
            if any(r == _norm_line(cand) or r.startswith(_norm_line(cand) + " ") for r in ran):
                break                               # (it ran)
            if re.search(r"(?:: |\buse |\btry |\brun |\()" + re.escape(low) + r"(?![\w-])", said):
                return cand
    return None


def size_notes(session, request: str, target: str) -> List[str]:
    """After a fit or scale: a fact when the object's size is not the one size the request names ('2 metres tall'
    but qwen3.5:2b ran 'fit slab 2 longest': the slab came out 0.5 m tall), with the command that sets it."""
    from .scene import GEOMETRY_KINDS
    spec = _size_spec(request)
    if spec is None:
        return []
    value, word = spec
    try:
        sc = session.scene
        geo = [o for o in sc.objects.values() if o.kind in GEOMETRY_KINDS and o.visible]
        objs = geo if target in ("", "all") else [o for o in geo if o.name.lower() == target]
        if len(objs) != 1 or value <= 0:
            return []
        o = objs[0]
        b = sc.bounds(o)
        d = b[1] - b[0]
    except Exception:  # noqa: BLE001 - facts only
        return []
    axis = _SPEC_AXIS[word.lower()]
    got = float({"height": d[2], "width": d[0], "depth": d[1], "longest": d.max()}[axis])
    if abs(got - value) <= 0.02 * value:
        return []
    return [f"{o.name} is {got:.2f} m {word.lower()} now (size {d[0]:.2f}x{d[1]:.2f}x{d[2]:.2f} m), and the request "
            f"asks for {value:g} m {word.lower()}: fit {o.name} {value:g} {axis}"]


_FAST_RE = re.compile(r"\b(fast|faster|quick|energetic|energy|crazy|intense|wild|aggressive|hype|frantic|rapid|"
                      r"dynamic|punchy|hectic|insane|high[- ]motion|whip)\b", re.I)
_CALM_RE = re.compile(r"\b(slow|slower|calm|gentle|chill|relaxed|ambient|subtle|steady|lazy|peaceful|dreamy)\b", re.I)
FAST_MOVES = "slingshot, half-bar-cuts, barrel-roll, spiral-dive, orbit-whip"
CALM_MOVES = "orbit, push-in, crane-up, flyby, idle"


def motion_notes(session, request: str) -> List[str]:
    """After a camera move: a fact when it is calmer or faster than the request asks ('a fast camera move' got
    orbit, a calm one, from both models), with the moves that fit."""
    fast, calm = bool(_FAST_RE.search(request)), bool(_CALM_RE.search(request))
    if fast == calm:
        return []
    try:
        sc = session.scene
        cams = [o for o in sc.objects.values() if o.kind == "camera" and o.data is not None
                and getattr(o.data, "anim", None) is not None]
        cam = sc.objects.get(sc.active_camera) if sc.active_camera in sc.objects else None
        if cam is None or getattr(cam.data, "anim", None) is None:
            cam = cams[-1] if cams else None
        p = (cam.data.anim.params or {}) if cam is not None else {}
    except Exception:  # noqa: BLE001 - facts only
        return []
    motion, name = str(p.get("motion") or ""), str(p.get("preset") or "this move")
    if fast and motion == "calm":
        return [f"{name} is a calm move, and the request asks for a fast one. fast moves: {FAST_MOVES} "
                f"(cammove <move> with the same --bpm and --bars)"]
    if calm and motion == "fast":
        return [f"{name} is a fast move, and the request asks for a calm one. calm moves: {CALM_MOVES}"]
    return []


MIXXER_HINT = ("Not done yet: the request asks for a file for Mixxer and none was written. {line} If no file is "
               "wanted, answer again in one sentence.")


def wrote_mixxer(steps: Sequence["Step"]) -> bool:
    """A step of this run wrote a Mixxer file (<name>__mesh.glb: export ... mixxer, or a recipe that does)."""
    return any(x.ok and any(str(f).endswith("__mesh.glb") for f in (x.files or [])) for x in steps)


def mixxer_line(session, steps: Sequence["Step"]) -> Optional[str]:
    """The export line for the Mixxer file a request asks for: the object the last steps made or changed (or the
    only one), as 'export <obj> mixxer'; None when the scene has nothing to export."""
    try:
        sc = session.scene
        geo = [o.name for o in sc.objects.values() if o.kind in ("mesh", "points", "splats") and o.visible]
    except Exception:  # noqa: BLE001 - a hint only
        return None
    if not geo:
        return None
    name = geo[0] if len(geo) == 1 else None
    if name is None:
        for x in reversed(list(steps)):
            if not x.ok:
                continue
            hit = [g for g in geo if re.search(r"(?<![\w.-])%s(?![\w.-])" % re.escape(g), x.message.split("\n")[0])]
            if hit:
                name = hit[-1]
                break
    return f"export {shlex.quote(name or 'all')} mixxer (writes {cv_slug(name or 'scene')}__mesh.glb)"


def cv_slug(name: str) -> str:
    from .io.convert import slugify
    return slugify(name)


def mixxer_notes(session, request: str, steps: Sequence["Step"]) -> List[str]:
    """After a change: a fact when the request asks for Mixxer and no Mixxer file is written yet, with the line
    that writes it ('Turn cat.png into a point cloud for Mixxer': both models made the points and stopped)."""
    if not _MIXXER_RE.search(str(request)) or wrote_mixxer(steps) or recipe_hints(request):
        return []                           # (a recipe the request names writes it: the prompt says so)
    line = mixxer_line(session, steps)
    return [f"no Mixxer file yet, and the request asks for Mixxer: {line}"] if line else []


def _hint_re(hint: str) -> Optional["re.Pattern[str]"]:
    parts = [p.strip() for p in re.split(r"\{[a-z_]+\}", str(hint or "")) if p.strip()]
    return re.compile(r"\s*" + r".*?".join(re.escape(p) for p in parts), re.S | re.I) if parts else None


def clean_answer(text: str) -> str:
    """The model's answer without hint text it copied from a result ('Done so far: ... call a tool only for a
    part not done yet.'), whole or cut short."""
    s = str(text or "")
    for hint in (DONE_HINT, REPEAT_HINT):
        rx = _hint_re(hint)
        if rx is not None:
            s = rx.sub("", s)
        head = re.split(r"\{[a-z_]+\}", str(hint or ""))[0].strip().rstrip(":;,. ")
        if len(head) >= 8:                            # a copy cut short ('... Done so far.'): from its first words
            s = re.sub(r"(?:^|(?<=[.!?])|(?<=[.!?]\s))\s*" + re.escape(head) + r"\b.*$", "", s, flags=re.S)
    tail = str(DONE_HINT or "").rsplit("}", 1)[-1].strip()
    if len(tail) >= 20:
        s = s.replace(tail, "")
    return s.strip()


def _ran(s: "Step") -> bool:
    """A step that ran and changed or reported something (not a repeat or a call a guard did not run)."""
    return s.ok and not s.message.startswith(("(repeat", "(not run"))


def run_agent(request: str, session, model: str = DEFAULT_MODEL, steps: int = DEFAULT_STEPS,
              host: str = DEFAULT_HOST, client: Any = None, log: Optional[Callable[[str], None]] = None,
              keep_alive: str = KEEP_ALIVE, num_ctx: int = NUM_CTX, num_predict: int = NUM_PREDICT,
              check_model: bool = True) -> AgentRun:
    """Let a model do the request with tool calls in this session. The caller saves the session."""
    request = " ".join(str(request or "").split())
    if not request:
        raise C3DError("agent needs a request. example: agent \"cut the rock to 5000 triangles\"")
    steps = int(steps)
    if not 1 <= steps <= 50:
        raise C3DError("steps must be 1-50, like --steps 12")
    client = client or Ollama(host)
    if check_model and hasattr(client, "models"):
        have = client.models()
        if have and model not in have and f"{model}:latest" not in have:
            raise C3DError(f"Ollama has no model '{model}'. models here: {', '.join(have[:8])}. pick one with "
                           f"--model, or pull it: ollama pull {model}")
    REQUEST_FILES[:] = files_in(request, session)
    tools = build_tools(request)                             # once: every turn sends the same bytes
    tool_names = ", ".join(t["function"]["name"] for t in tools)
    system = system_prompt(session, request)
    run = AgentRun(request=request, model=model, tools_bytes=len(json.dumps(tools)), system_chars=len(system))
    old_guard = session.__dict__.get("agent_guard") if hasattr(session, "__dict__") else None
    try:
        session.agent_guard = refused                        # (recipe steps obey it too)
    except AttributeError:
        pass
    try:
        _loop(run, request, session, model, steps, client, tools, tool_names, system, log, keep_alive, num_ctx,
              num_predict)
    finally:
        try:
            if old_guard is None:
                session.__dict__.pop("agent_guard", None)
            else:
                session.agent_guard = old_guard
        except AttributeError:
            pass
    return run


def _loop(run: AgentRun, request: str, session, model: str, steps: int, client: Any, tools: List[Dict[str, Any]],
          tool_names: str, system: str, log: Optional[Callable[[str], None]], keep_alive: str, num_ctx: int,
          num_predict: int) -> None:
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": request}]
    options = {"temperature": 0, "num_ctx": int(num_ctx), "num_predict": int(num_predict)}
    errors: Dict[str, int] = {}
    ran_at: Dict[str, Tuple[str, str, str]] = {}  # line -> (scene digest before it ran, after it, first result line)
    before: List[Tuple[str, str]] = []            # (scene digest before, line) of every step that changed the scene
    edits: Dict[Tuple[str, str], List[str]] = {}  # (command, object) -> the lines that changed it in this request
    sized: Dict[str, str] = {}                    # object (lower case; '*' = all) -> the fit / scale line that sized it
    repeats = 0                                   # repeats and calls a guard did not run
    nudges = 0
    broken = 0                                   # replies Ollama could not read (one more chance)
    plans = 0
    mixxer_nudges = 0                            # answers given before the Mixxer file the request names
    claims = 0                                   # answers naming a line that did not run
    claimed = ""                                 # the line the first such answer named
    t0 = time.time()
    say = log or (lambda s: None)
    stop = ""

    def remember_error(err: str) -> None:
        nonlocal stop
        errors[err] = errors.get(err, 0) + 1
        if errors[err] >= 2 and not stop:
            stop = "the same error twice"

    while not stop:
        if len(run.steps) >= steps:
            stop = f"step limit ({steps})"
            break
        body = {"model": model, "messages": messages, "tools": tools, "stream": False, "think": False,
                "keep_alive": keep_alive, "options": options}
        try:
            reply = client.chat(body)
        except C3DError as e:
            if broken < 1 and _BROKEN_RE.search(str(e)):
                # Ollama could not read the model's reply (a tool call cut off or with broken syntax): once,
                # say so and ask again (the new message changes what the model writes)
                broken += 1
                say(f"    (the reply could not be read: {_cut(str(e), 80)}; asking again)")
                messages.append({"role": "user", "content": BROKEN_HINT})
                continue
            if not run.steps:
                raise
            stop = f"model error: {e}"
            break
        run.turns += 1
        reply = reply if isinstance(reply, dict) else {}
        run.prompt_tokens = max(run.prompt_tokens, _count(reply.get("prompt_eval_count")))   # (cached included)
        run.out_tokens += _count(reply.get("eval_count"))
        msg = reply.get("message") if isinstance(reply.get("message"), dict) else {}
        content = msg.get("content")
        content = (content if isinstance(content, str) else "" if content is None else _json_text(content)).strip()
        calls = _tool_calls(msg.get("tool_calls"))
        via_text = False
        if not calls and content:
            calls = calls_from_text(content)
            via_text = bool(calls)
        if not calls:
            if not content and _count(reply.get("eval_count")) > 0 and nudges < 2:
                # it wrote something, but no tool call survived: Ollama drops calls to tools that do not exist
                nudges += 1
                say("    (no tool call could be read: asking again)")
                messages.append({"role": "assistant", "content": ""})
                hint_cmds = request_hints(request)
                messages.append({"role": "user", "content": EMPTY_HINT.format(
                    tools=tool_names, hints=(f". For this request see {', '.join(hint_cmds)} in the command list"
                                             if hint_cmds else ""))})
                continue
            if content and plans < 1 and _PLAN_RE.search(content[:300]) and \
                    not any(_ran(x) for x in run.steps[-1:]):
                plans += 1                                  # a plan, not an answer: once, ask for the call
                say("    (a plan, no call: asking for the first step)")
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": PLAN_HINT if not run.steps else
                                 "Do it now: call the tool for the next step."})
                continue
            claim = unrun_claim(content, run.steps) if claims < 2 else None
            if claim is not None and claims == 0:   # an answer naming a line no step ran: once, say so
                claims += 1
                claimed = claim
                say(f"    (the answer names '{claim}', which did not run: asking)")
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": CLAIM_HINT.format(line=claim)})
                continue
            if claim is not None and claim == claimed:
                # named again after the question (hydra:1.0 answered 'upaxis statue -z' twice): the line a result
                # offered runs as if the model had written it as a call, so the transcript holds what it says
                claims += 1
                say(f"    (the answer names '{claim}' again: running it)")
                calls, via_text = [{"function": {"name": "c3d", "arguments": {"command": claim}}}], True
            elif mixxer_nudges < 1 and _MIXXER_RE.search(request) and any(_ran(x) for x in run.steps) \
                    and not wrote_mixxer(run.steps) and mixxer_line(session, run.steps):
                mixxer_nudges += 1                  # the Mixxer file the request names is missing: once, say so
                say("    (no Mixxer file yet: asking for it)")
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": MIXXER_HINT.format(
                    line=f"Call: {mixxer_line(session, run.steps)}.")})
                continue
            else:
                run.answer = clean_answer(content)
                stop = "answered" if run.answer else "answered (empty reply)"
                break
        messages.append({"role": "assistant", "content": content} if via_text else
                        {"role": "assistant", "content": content, "tool_calls": calls})
        text_results: List[str] = []
        for call in calls:
            fn = call.get("function") or {}
            tname = str(fn.get("name") or "")
            raw = fn.get("arguments")
            outs: List[str] = []
            if stop:
                outs.append("not run: the agent stopped")
            elif len(run.steps) >= steps:
                stop = f"step limit ({steps})"
                outs.append("not run: the step limit is reached. answer with what is done.")
            else:
                try:
                    lines, notes = call_to_lines(tname, raw)
                except (C3DError, RecursionError, ValueError, TypeError) as e:
                    lines, notes = [], []
                    err = str(e) if isinstance(e, C3DError) else \
                        f"this call could not be read ({type(e).__name__}). call one tool with short arguments"
                    run.steps.append(Step(tool=tname, args=raw, line=tname, ok=False, message=f"error: {err}",
                                          via_text=via_text))
                    say(f"{len(run.steps):>2}. {tname} -> error: {_cut(err, 150)}")
                    outs.append(f"error: {err}")
                    remember_error(err)
                for line in lines:
                    if stop or len(run.steps) >= steps:
                        stop = stop or f"step limit ({steps})"
                        outs.append(f"{line}: not run (stopped)")
                        break
                    line_notes = list(notes)
                    for fixer in (lambda ln: fit_axis(ln, session, request), lambda ln: keep_size(ln, session, sized),
                                  lambda ln: upaxis_pose(ln, session, request),
                                  lambda ln: upaxis_flip(ln, session, run.steps)):
                        fix = fixer(line)                   # the request's own axis; the size this run set; -y
                        if fix is not None:
                            line, why = fix
                            line_notes.append(why)
                    key = _norm_line(line)
                    fp = _fingerprint(session)
                    prev = ran_at.get(key)
                    if prev is not None and prev[0] == fp and prev[1] == fp:
                        # the same call again on the same scene, and last time it changed nothing (an export,
                        # a check): pointless. (A call whose change was undone since may run again.)
                        repeats += 1
                        text = REPEAT_HINT.format(first=_cut(prev[2], 120))
                        run.steps.append(Step(tname, raw, line, True, f"(repeat, not run) {prev[2]}",
                                              via_text=via_text))
                        say(f"{len(run.steps):>2}. {line} -> (repeat, not run)")
                        outs.append(text if len(lines) == 1 else f"{line}: {text}")
                        if repeats >= 2:
                            stop = "repeating itself"
                        continue
                    ekey = edit_key(line, session)
                    no = gate(line, session, request)
                    if no is None and ekey is not None and len(edits.get(ekey, [])) >= edit_limit(line, session, ekey):
                        done_lines = "; ".join(edits[ekey])
                        times = "once" if len(edits[ekey]) == 1 else f"{len(edits[ekey])} times"
                        end = "Answer now with what is done."
                        if ekey[0] == "upaxis":         # the fix the limit still allows (upside down: -z)
                            end = (f"If it stands on its head now: upaxis {ekey[1] or '<obj>'} -z (that one runs); "
                                   f"else answer now with what is done.")
                        no = (f"not run: {ekey[0]} already changed {ekey[1] or 'the scene'} {times} in this request "
                              f"({_cut(done_lines, 160)}), and it would change it again from where it is now. "
                              f"{end}")
                    if no is not None:                      # a call that would undo the request's own result
                        repeats += 1
                        run.steps.append(Step(tname, raw, line, True, "(not run) " + no.split(": ", 1)[-1],
                                              via_text=via_text))
                        say(f"{len(run.steps):>2}. {line} -> (not run) {_cut(no.split(': ', 1)[-1], 110)}")
                        outs.append(no if len(lines) == 1 else f"{line}: {no}")
                        if repeats >= 2:
                            stop = "repeating itself"
                        continue
                    lows = _bottoms(session)
                    step, result, err = _run_line(session, line, line_notes, tname, raw, via_text)
                    fp2 = fp
                    if err is None:
                        fp2 = _fingerprint(session)
                        undone = next((ln for f, ln in before if f == fp2), None) if fp2 != fp else None
                        if undone is not None:                  # the scene is back as it was before an earlier step
                            result += f"\nnote: this put the scene back to how it was before '{_cut(undone, 80)}'"
                        facts = floor_notes(lows, _bottoms(session), request)
                        if ekey is not None and ekey[0] == "cammove":
                            facts += motion_notes(session, request)
                        if ekey is not None and ekey[0] in SIZE_CMDS and fp2 != fp:
                            facts += size_notes(session, request, ekey[1])
                        if fp2 != fp:                   # (the Mixxer file the request names, while missing)
                            facts += mixxer_notes(session, request, run.steps + [step])
                        if fp2 != fp and ekey is not None:
                            edits.setdefault(ekey, []).append(line)
                            if ekey[0] in SIZE_CMDS:
                                sized[ekey[1] if ekey[1] not in ("", "all") else "*"] = line
                            if len(edits[ekey]) == MAX_EDITS:
                                facts.append(f"{ekey[0]} has now changed {ekey[1] or 'the scene'} {MAX_EDITS} times in "
                                             f"this request; another {ekey[0]} on it will not run. If the request "
                                             f"is done, answer now")
                        for fact in facts:
                            result += f"\nnote: {fact}"
                    if err is None and DONE_HINT:
                        done = "; ".join(x.line for x in run.steps if _ran(x)) + \
                            ("; " if any(_ran(x) for x in run.steps) else "") + line
                        result += "\n" + DONE_HINT.format(request=request, done=done)
                    run.steps.append(step)
                    say(f"{len(run.steps):>2}. {line} -> {_cut((step.message.splitlines() or [''])[0], 150)}")
                    outs.append(result if len(lines) == 1 else f"{line}: {result}")
                    if err is not None:
                        remember_error(err)
                    else:
                        ran_at[key] = (fp, fp2, (step.message.splitlines() or [""])[0])
                        if fp2 != fp:
                            before.append((fp, line))
            result = "\n".join(outs) or "ok"
            if via_text:
                text_results.append(result)
            else:
                messages.append({"role": "tool", "tool_name": tname, "content": result})
        if via_text and text_results:
            messages.append({"role": "user", "content": "Results:\n" + "\n".join(text_results) +
                             "\nCall the tool for the next step, or answer in one sentence if all is done."})
        if not stop and run.prompt_tokens > num_ctx - 300:
            stop = "the conversation filled the model's context"
    run.stop = stop
    run.seconds = time.time() - t0


def _json_text(v: Any) -> str:
    try:
        return json.dumps(v)
    except (ValueError, TypeError, RecursionError):
        return str(type(v).__name__)


def _recipe_with_request_file(toks: List[str], err: str) -> Optional[Tuple[str, str]]:
    """A recipe that failed for want of its file or photo (missing, not found, or a value that is no file),
    when the request names exactly one existing file of that kind: (the line again with that file and the
    call's own key=value options, the file)."""
    if len(toks) < 2 or toks[0].lower() != "recipe" or not REQUEST_FILES:
        return None
    try:
        from .ops.recipes import get_recipe
        rec = get_recipe(toks[1])
    except C3DError:
        return None
    need = next((p for p in rec.params if p.required and p.name in ("image", "file")), None)
    if need is None:
        return None
    exts = IMAGE_EXTS if need.name == "image" else MODEL_EXTS
    got = [f for f in REQUEST_FILES if f.lower().endswith(exts)]
    if len(got) != 1 or got[0] in toks[2:]:
        return None
    keys = {p.name for p in rec.params} - {need.name}
    opts = [t for t in toks[2:] if "=" in t and t.split("=", 1)[0].lower().lstrip("-") in keys]
    line = " ".join(["recipe", shlex.quote(rec.name), shlex.quote(got[0])] + [shlex.quote(t) for t in opts])
    return line, got[0]


def _run_line(session, line: str, notes: List[str], tname: str, raw: Any, via_text: bool):
    """Run one command line in the session -> (Step, text for the model, error text or None)."""
    t = time.time()
    try:
        toks = R.split_line(line)
    except C3DError as e:
        err = str(e)
        return Step(tname, raw, line, False, f"error: {err}", via_text=via_text), _result_text(line, None, err,
                                                                                               notes), err
    head = toks[0].lower() if toks else ""
    err = refused(line)                             # agent, ask, tools, undo, models fetch (any spelling)
    if err is not None:
        return Step(tname, raw, line, False, f"error: {err}", via_text=via_text), _result_text(line, None, err,
                                                                                               notes), err
    try:
        res = session.run_line(line)
    except C3DError as e:
        err = str(e)
        retry = _recipe_with_request_file(toks, err)
        if retry is not None:                       # the one file the request names: use it, say so
            return _run_line(session, retry[0], notes + [f"used {retry[1]} from the request"], tname, raw, via_text)
        return (Step(tname, raw, line, False, f"error: {err}", seconds=time.time() - t, via_text=via_text),
                _result_text(line, None, err, notes), err)
    except Exception as e:  # noqa: BLE001 - a bug in a command: one line for the model, the trace in the log
        try:
            from .cli import _log_trace
            _log_trace(line)
        except Exception:  # noqa: BLE001
            pass
        err = f"{type(e).__name__}: {e} (internal error in {head})"
        return (Step(tname, raw, line, False, f"error: {err}", seconds=time.time() - t, via_text=via_text),
                _result_text(line, None, err, notes), err)
    step = Step(tname, raw, line, True, res.message, files=list(res.files or []), seconds=time.time() - t,
                via_text=via_text)
    return step, _result_text(line, res, None, notes), None

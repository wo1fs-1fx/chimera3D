"""Chimera3D's own small-model agent loop: an Ollama model calls Chimera3D commands as native tools.

    c3d agent "cut the rock to 5000 triangles and export it for mixxer"
    c3d agent "make a neon logo that says DROP" --model qwen3.5:2b --steps 8

How it talks to the model (docs/research/chimera-agents.md; every choice below was measured with
tools/eval_agent.py, see docs/agent-eval.md):

* Ollama /api/chat with native tools, think false, temperature 0, num_ctx 8192, stream false, a short
  keep_alive and a reply cap (num_predict).
* At most 16 tools made from the command registry, chosen once per run, so every turn sends the same
  bytes: the core verbs with their everyday arguments, add and move for a build or for stacking, a camera or a
  light the request places (camera with its aim and lens, light with its aim) in the place of cammove or lights
  unless the request has their own words (read whole: a camera move, bpm, orbit, 'pan the camera', 'move the camera
  around the car', never a frying pan; a rig, club, studio lighting), up
  to three commands the request's words point at (each in the place of a core verb it has no words for),
  'c3d' (any other command line) and 'recipe'. Ollama drops a call to a tool that does not exist, so a
  command the model reaches for by name should be a tool. A few arguments show only when the request's
  words ask for them (rotate's pivot, text's glow for text it makes, keep-texture, add's upright for a shape it stands
  up: a torus, disc, plane or grid and the words add reads as them, add's radius, --side). Tool texts carry no
  examples with numbers: small models copy them.
* The system prompt: short rules, the cheat sheet, the commands that fit the request (face words point at
  face, unless the request gives the turn or only says where the front is: '(the front faces -Y)'; a picture with
  points, splats or Mixxer at the photo recipe), notes
  for what the request's words and the scene are about (each one only when they are: a file the request
  names, a radius, stacking or a part on another's side, a part on top of several (a rail, a plank, a shelf or a
  top on the posts, crates, brackets or legs: --onto a group; never a camera, a light or a part hung between them),
  a top's upper surface above the floor, a size 'N times as tall as', glowing (never one it says no to, read as ask
  reads it; a look that glows said no to: the matte look, and no glow), a pivot, a ring stood up, a texture
  kept under a colour, a rig (join for meshes of one skeleton only when join keeps it), a base slab, a size the
  request names to reach for an object the scene has (the one its clause names, never as a place, or 'it': the
  request's subject; never a size that says how things are: 'the 1 m tall crate'), as it is now: 'character is 1.83 m
  tall now; the request asks 1.8 m: fit character 1.8 height', for one lying down its height once the upaxis stands
  it up: 'upaxis figure y; fit figure 1.8 height'), the upaxis line for a
  model the request says lies on its face (-y) or back (y), the scene as it is now ('info') and the model and image
  files in the working folder.
* Each tool result is the command's short message (facts with numbers), or 'error: ...' with what to
  type instead; a step that changed nothing the scene shows ('apply leg-1' on a fresh part) keeps the first line of the
  command's own words and says so, and the reply's last such step names what the request still lacks once the whole
  reply ran, with its lines. The newest result that ran ends with a reminder of the request and the steps
  done (taken out of the older one, so it is in the conversation once). Argument words a model invents are
  mapped where that is plain ('triangles' -> amount, 'z': 90 -> axis z, 'rotation': [0, 0, 90] -> rotate
  0,0,90, color1+color2 -> gradient, size's 'tall' -> --height and 'thickness' -> its thinnest side, a fit to the
  request's own number on the request's axis: '2 metres tall' -> fit ... 2 height; a move by x,y,z whose numbers are
  the point a fact offered for that part, or its own centre, -> move ... --to x,y,z); colour names go through as
  typed (scene.NAMED_COLORS has every CSS name).
  Facts about the floor (a part pushed deeper below it; never for a part that rests on or touches another,
  and a part hung under another gets the moves that raise both; in a build only for a part the request
  stands on the floor), a size other than the one the request names (with one object in the scene, or the
  size said next to its name; a box add made gets only its sides set, a ball keeps its proportions), a camera
  move calmer or faster than the request asks, a glow the request asks for, a part the request lays on top of
  several others once they stand ('add cube rail 2.6,0.1,0.1 --onto post..post_6': their real names and span; the
  part made under another name is moved, one on top of all of them is done; once per reply, after all of its
  lines; never a line the edit limit refuses: a part placed three times gets the offset move), and a Mixxer file
  the request names that is not written yet come back with the command that fixes them, and a
  step that puts the scene back as it was before an earlier step says so. In a build, parts a reply made or changed
  that are off the size or colour the request names for their kind (posts 'each 0.1 m square and 1 m tall', legs
  'from the floor up to the top', a rail along the posts, spheres 'with radii ...', 'three white spheres') get one
  fact after the whole reply ran, with one line for the group ('size post1..post6 0.1,0.1,1', 'color
  snowman_bottom..snowman_top white'; a sphere its radius), and no size note of another part's size; parts told by
  their shape are the ones the run made (a crate the scene had is no box of 'a blue box on the crate'); a rail with
  no length given is right from the first post's centre to the last's up to their span ('runs from the first post to
  the last', never a number the request does not give); a slab whose top is at the floor is the floor itself. Once at
  their sizes, parts not where the request puts them get the moves (placed_off): a top whose upper surface is not at
  the height given ('move table-top --to 0,0,0.725', over the legs' middle once all stand), legs not under its corners
  once all stand ('move leg-1 --to 0.575,0.375,0.35'), spheres stacked bottom up that do not rest each on the one
  below ('move middle --onto bottom; move top --onto middle'), and once they do, a part the request sets on the side
  of one ('move nose --onto top --side front'), posts out of the row the request gives them ('in a row along x, 0.5 m
  apart': the rail's line waits for them); at an answer, fewer legs or posts than counted get the adds for the places
  left. A group's line counts toward each of its objects' edit limit, and its own 'ground <group>' covers each of them
  in the floor facts. A face
  given under another key
  ('direction': 'front') is --side, and 'the floor' is floor. 'upaxis X y' on a model lying on its face runs as
  -y, 'upaxis X z' right after a result that says it looks upside down as -z, 'scale X 1.5' for '1.5 times as
  tall as the 1.86 m characters' as the fit to 2.79 m, 'center X xyz' on an object the request puts on the
  floor as xy, and a recipe given a file for its out folder (out=x.glb) runs without it, with a note naming the
  export that writes the file (nothing is exported after a recipe by itself).
* An empty reply is no answer: once a run, one that is no lost call (Ollama counted nothing, or after the two hints
  below) hears what the request still lacks with its lines, or a short nudge; a second ends the run. A reply of
  nothing but whole command lines runs as calls (in text mode or not); the same add line again while what it made
  is still in its place is not run (a repeat).
* Second chances, once each: an empty reply (a call Ollama dropped) gets a hint, and a second one turns the
  rest of the run into command lines in a c3d block (no tools sent; lines may use names the lines before
  them make, and a reply that runs nothing is asked for the block once more); a plan with no call gets a
  hint; an answer that says a part is not done yet ('Camera not added yet', "hasn't been added yet", 'still needs',
  'Next, I will add', 'TODO'; never words a negation makes none: 'There are no remaining steps', 'Remaining: none')
  hears what the request still lacks with its lines, or a nudge to do it or answer with what is done; calls written
  as text (JSON,
  <tool_call>, a command block) are run; a recipe without its file uses
  the one file the request names; a recipe that would resize an object this run already sized keeps its
  size; an answer that says the scene has what it plainly lacks (a part under the floor the request puts on it,
  a size the request names for an object the scene has, a camera, a light, or one not where the request puts it:
  above a part, N m in front of it, looking at it, a metal or glass look, a glow, a colour, a rail not yet on top of
  the posts it names; never a light's or a view's words, a gradient or one word of a shade: 'dark green' is not
  green) hears what, with the lines to type ('light spot main --at 0,0,2.6 --aim product' re-places that light: only
  one this run made or set, of the colour and kind the request gives it when it made one; else the line adds one;
  asked once, a next answer that still names what still lacks has the loop run those lines itself and say so, as for
  a file: 'Also done for the request: camera --at 0,-4,0.3 --aim product.', Step.auto, once each; never --force, a
  delete or a line the edit limit refuses; what no ask was about yet is asked about first, once each;
  of several parts of the kind named, any one will do); an answer before a file
  the request names is written (read from the steps' files, never their words), or with a file out of date or
  still holding the skeleton a request for a static mesh drops, hears which, and a second such answer has the
  loop write it itself and say so (the copies the run made of the objects it names, a whole build but the
  parts the file's own words name, the model's own export again for a file out of date while its objects are
  there; never over a file the run reads, nor a mesh that keeps that skeleton); an answer before the Mixxer
  file the request names gets a reminder; an answer that names a line a result offered but no step ran is asked
  about (the whole line, read without markdown bold or italics), and the line runs when the next answer names it
  again (never one with --force).
* Guards against going round in circles: a fit, scale or size when the request asks for no size change (a size
  it keeps is none: 'keep its size', 'keep its shape and size', 'its size should stay the same'), a
  'normals flip' that would turn a closed mesh inside out when the request does not say flip, 'center X z'
  on an object standing on the floor the request puts it on, a face after a rotate that turned the object
  about z by the request's own angle (an upaxis: about x or y), and in a build a fit, scale or size that takes a part
  off a side the request names for it (with the line it means: 'fit table-top 0.75 height' for the top's upper
  surface -> move table-top --to 0.6,0.4,0.725, or its size line; each such line once uncounted, and sent again the
  line it offers runs in its place; a group resized as one, each of its parts: 'scale post1..post6 10' -> size
  post1..post6 0.1,0.1,1) are not run; the
  third change by one command to
  one object gets a note, and a fourth is not run (fit, scale and size share one count per object, and their refusal
  names the size line that sets it outright, the fit's side set and the other two kept; size itself may
  change it three times more; a move by an offset and one that places it (--to, --onto, or in words: 'move rail
  onto post..post_6') count apart, and the refusal names
  the placement a result offered on the face the request names; upaxis: a second, but for -z, the upside-down
  fix, which the refusal names).
* It stops when the model answers, after --steps commands, on the same error twice (once per command, while the
  request still lacks what a line does, the second names it with its lines instead; a camera's or a light's first
  error gives the request's line for it), when the model
  twice repeats a call that changed nothing on the same scene (a call whose change was undone since may run
  again) or keeps calling what the guards refuse, once the result has named what the request still lacks with its
  lines (then the loop writes a file the request names that is still missing, as after a second answer; at any
  other stop the transcript gives the line that writes it, and the lines that write again one that holds the
  skeleton a static mesh drops; what the scene still lacks, with its line, is the run's lacks), or when the
  conversation fills the model's window: before each turn the loop counts the prompt (prompt_tokens: a word, a
  digit or a mark a token, calibrated on real runs), cuts the oldest results to their first clause when it nears
  num_ctx, and stops only when even that does not fit. A step that changed nothing counts toward no stop. A repeated
  export says which file the request names, or that the file it wrote holds that skeleton. undo, models with
  anything but list (fetch
  downloads), ask, tools and agent are refused, also inside a recipe. The commands run in one session: the scene
  is saved once, at the end, by the caller. The answer is printed without hint text the model copied.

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
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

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
# Groups of commands people drive by hand, never offered to the models: the Rig section's bones and weights (bone,
# bones, weights, straighten: chimera3d/ops/rig_ops.py), which need the mesh in view. Left out of the agent's sheet,
# its c3d tool's list and reroutes, so its prompts are what they were without them; typed in the c3d tool, they run.
HAND_GROUPS = ("rig",)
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
    ("rotate", ("obj", "axis", "degrees", "about")),
    ("upaxis", ("obj", "axis")),
    ("color", ("obj", "color", "keep-texture")),
    ("material", ("obj", "preset", "color", "keep-texture")),
    ("text", ("words", "size", "depth", "color", "glow", "name")),
    ("lights", ("preset",)),
    ("cammove", ("preset", "bpm", "bars", "seconds", "target")),
    ("export", ("obj", "target", "file")),
    ("world", ("color", "strength")),
    ("photo", ("image", "as", "detail", "size", "points")),
]
# Commands swapped in for a request show these arguments (any other: its first five). add and move are the
# build tools: hydra:1.0 called them by name on the table and the lantern, and Ollama dropped the calls.
SWAP_ARGS: Dict[str, Sequence[str]] = {
    "add": ("shape", "name", "size", "radius", "at", "color", "onto", "side", "upright"),
    "move": ("obj", "offset", "to", "onto", "side"),
    "light": ("kind", "name", "power", "color", "at", "aim"),          # (its aim: the stage's light above the sphere)
}

# Clearer words for a few arguments (the registry's help is written for people reading 'help').
ARG_HELP = {
    ("*", "obj"): "object name from the scene, or all",
    ("decimate", "amount"): "the number of triangles to keep, as the request says (or a share: 0.5 keeps half)",
    ("fit", "size"): "the size in metres",
    ("scale", "factor"): "2 doubles, 0.5 halves",
    ("rotate", "axis"): "z turns it around the vertical axis (Z is up); x and y tip it over",
    ("rotate", "degrees"): "angle in degrees",
    ("rotate", "about"): "the point it turns around: origin (its own origin, often a model's grip or base), center "
                         "(its middle) or x,y,z; left out: its origin when that lies on it, else its middle",
    ("upaxis", "axis"): "the axis that points up in the model now (y for a Y-up model)",
    ("material", "preset"): "the look",
    ("material", "color"): "the colour's name, as the request says it (left out: keeps the colour)",
    # (no hex examples: qwen3.5:2b typed '--color ff0044', the example, on every part of the snowman, white and
    # orange alike, and spent steps painting them again)
    ("color", "color"): "the colour's name, as the request says it",
    ("add", "color"): "the colour's name, as the request says it",
    ("text", "color"): "the colour's name, as the request says it",
    ("light", "color"): "the light's colour, as the request says it: warm, cool, white or a colour's name",
    ("material", "keep-texture"): "true keeps its image texture under the colour (tinted); left out, a colour "
                                  "replaces the texture",
    ("color", "keep-texture"): "true keeps its image texture under the colour (tinted); left out, a colour "
                               "replaces the texture",
    ("text", "words"): "the words; '|' starts a new line",
    ("text", "size"): "letter height in metres (default 1)",
    ("text", "depth"): "thickness in metres (default 0.2)",
    ("text", "name"): "object name (default: from the words)",
    ("text", "glow"): "true makes the letters glow in their colour",
    ("add", "size"): "size in metres: one number (its width), two (width and height) or three (width,depth,height)",
    ("add", "radius"): "radius in metres, as the request gives it (a ball is twice it across); leave size out then",
    ("add", "at"): "where its bottom centre goes: x,y,z in metres",
    ("add", "onto"): "an object to stand it on, centred on its top (or on the side given); a list a,b, a range "
                     "first..last or a wildcard leg* stands it on top of all of them together",
    ("add", "side"): "with onto: the face it goes on, pointing out of it: top, front, back, left, right or bottom",
    ("add", "upright"): "true stands a torus, disc or plane up, facing the front",
    ("move", "offset"): "how far to move it from where it is: x,y,z in metres (z is up); a point to put it at "
                        "goes in to",
    ("move", "to"): "put its centre at this point x,y,z",
    ("move", "onto"): "an object to stand it on, centred on its top (or on the side given); a list a,b, a range "
                      "first..last or a wildcard leg* stands it on top of all of them together",
    ("move", "side"): "with onto: the face it goes on, pointing out of it: top, front, back, left, right or bottom",
    ("cammove", "preset"): "the move's name: orbit, push-in, crane-up, flyby or idle are calm moves; slingshot, "
                           "half-bar-cuts, barrel-roll, spiral-dive or orbit-whip are fast ones (high motion, for a "
                           "drop). all names: campresets",
    ("cammove", "bars"): "length in bars of 4 beats (default 8)",
    ("cammove", "seconds"): "length in seconds instead of bars, like 10",
    ("cammove", "target"): "object to move round (default all)",
    ("light", "power"): "brightness in watts (a sun: its strength); left out: right for the scene",
    ("camera", "aim"): "the object it looks at (or x,y,z); left out: everything",
    ("camera", "lens"): "focal length in mm; left out: a normal lens",
    ("export", "target"): "who opens it: blender, mixxer or web (default blender)",
    ("export", "format"): "file type, only when the request names one (left out: the best for the target)",
    ("export", "file"): "leave it out unless the request names a file or a file type (like scan.ply); the "
                        "default name and type are right for the target",
    ("photo", "as"): "what to make (default mesh)",
    ("photo", "points"): "how many points or splats, like 50000",
    ("import", "name"): "name for the new object",
    ("world", "color"): "the background colour's name, as the request says it",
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
    "add": "add a shape standing on the floor, its size in metres (a box: width,depth,height)",
    "move": "move an object: by an offset, its centre to a point, or onto another object (its top or a side)",
}
# A choice arg's tool enum is its Arg's choices (the registry's schema: material presets, light rigs, export
# targets ...). Here only args that take more than a choice, shown to models as one: rotate's axis also reads
# x,y,z degrees, which models then send instead of an axis.
ARG_ENUMS = {
    ("rotate", "axis"): ["x", "y", "z"],
}
# Args a tool lists as required although the command reads them another way too: size's sides (its hidden one-side
# flags, 'height': 0.2 or 'radius': 0.5, still run through _canon), so small models give the sides.
TOOL_REQUIRED = {("size", "dims")}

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
    "rotate": {"angle": "degrees", "deg": "degrees", "rotation": "degrees", "amount": "degrees", "value": "degrees",
               "pivot": "about", "around": "about", "pivot_point": "about", "center_point": "about"},
    "upaxis": {"up": "axis", "up_axis": "axis", "from": "axis"},
    "material": {"style": "preset", "type": "preset", "look": "preset", "material": "preset", "name": "preset"},
    "text": {"text": "words", "content": "words", "string": "words", "word": "words", "label": "words",
             "message": "words", "height": "size", "thickness": "depth", "glowing": "glow", "glows": "glow",
             "emissive": "glow", "emission": "glow", "neon": "glow", "luminous": "glow"},
    "add": {"type": "shape", "kind": "shape", "primitive": "shape", "shape_type": "shape", "object_type": "shape",
            "object_name": "name", "label": "name", "dimensions": "size", "dims": "size", "scale": "size",
            "extent": "size", "size_m": "size", "position": "at", "location": "at", "pos": "at", "where": "at",
            "on": "onto", "on_top_of": "onto", "parent": "onto", "base": "onto", "stand_on": "onto",
            "face": "side", "standing": "upright", "stand_up": "upright", "vertical": "upright"},
    "move": {"by": "offset", "delta": "offset", "amount": "offset", "distance": "offset", "translation": "offset",
             "translate": "offset", "move_by": "offset", "vector": "offset", "shift": "offset",
             "position": "to", "location": "to", "pos": "to", "destination": "to", "point": "to",
             "target_position": "to", "on": "onto", "on_top_of": "onto", "target": "onto", "base": "onto",
             "parent": "onto", "stand_on": "onto", "face": "side"},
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
    # size's one-side words as its own (hidden) side flags; 'thickness' / 'thick': _THICK_KEYS
    "size": {"tall": "height", "high": "height", "wide": "width", "deep": "depth", "long": "length"},
}
# Keys that set an object's thinnest side (size's side flags are x, y and z): with the scene, the side it is thinnest
# along ({'obj': 'rail', 'thickness': 0.05} -> 'size rail --z 0.05'); without, passed on as --thickness, so size's own
# answer comes back.
_THICK_KEYS = ("thickness", "thick")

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
# After a second reply whose calls were lost: the rest of the run sends no tools and reads command lines (hydra:1.0
# sent add/move calls Ollama dropped, then answered empty; with this it wrote the block and it ran).
TEXT_HINT = ("Your tool calls could not be read, so nothing ran. Write the command lines instead, one per line, in a "
             "```c3d block, like:\n```c3d\nground rock\n```")
TEXT_TAIL = "\nWrite the next command lines in a ```c3d block, or answer in one sentence if all is done."
# Once, in that mode, for a reply that ran nothing: lines that did not all read, or words before any line ran.
TEXT_AGAIN = ("Nothing ran. Write the command lines, one per line, in a ```c3d block with no other words, like:\n"
              "```c3d\nground rock\n```")
CALL_TAIL = "\nCall the tool for the next step, or answer in one sentence if all is done."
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
# A plan in a reply with no call ('I will ...', 'Let me ...'): before a step ran, or after one that did not run.
_PLAN_RE = re.compile(r"\b(I will|I'll|I am going to|I'm going to|Let me|Let's|We will|First,? I|Next,? I|Step 1|"
                      r"To do this)\b", re.I)
# Words that say a part is not done yet, read on their own after steps ran (says_undone; hydra:1.0's stage answer 'Add a
# camera 4 m in front of the sphere ... (Camera not added yet.)' was taken): 'not added yet', "hasn't been placed yet",
# "I haven't added the camera yet", 'not yet added', 'not done', 'still needs', 'I will add' (also in 'Next, I will add
# ...'), 'TODO', 'remaining: ...', 'remains to be added'. (fin: 'not done' and the like, which a could-not or 'not done
# anything' makes no part left to do: _undone_said)
_NOT_WORD = r"(?:\bnot|n't)"
_DONE_WORDS = r"(?:added|made|placed|created|built|exported|written|done)"
_UNDONE_RE = re.compile(
    _NOT_WORD + r"\s+(?:(?:yet|been|being)\s+)*(?:[a-z]+\s+)?" + _DONE_WORDS + r"\b(?:\s+[a-z]+){0,4}?\s+yet\b|" +
    _NOT_WORD + r"\s+yet\s+" + _DONE_WORDS + r"\b|(?P<fin>" + _NOT_WORD + r"\s+(?:yet\s+)?(?:done|finished|complete|"
    r"completed)\b)|\bstill\s+(?:needs?|has\s+to|have\s+to|to\s+(?:be\s+)?[a-z]+|missing|lacks?)\b|"
    r"\b(?:I|we)\s*(?:will|'ll|am\s+going\s+to|'m\s+going\s+to|are\s+going\s+to|'re\s+going\s+to)\s+(?:now\s+|next\s+|"
    r"then\s+|also\s+)?(?:add|make|place|put|create|build|export|position|paint|colou?r)\b|\bTO-?DO\b|"
    r"\bremaining\s*(?::|steps?\b|tasks?\b|work\b|to\s+(?:do|add|be)\b)|\b(?:steps?|tasks?|work)\s+(?:is\s+|are\s+)?"
    r"remaining\b|\bremains?\s+to\s+be\s+" + _DONE_WORDS + r"\b", re.I)
# a negation among the three words before such words in their clause: none left ('There are no remaining steps',
# 'nothing still needs to be done', 'No work is remaining', 'nothing is still missing'); or right after them
# ('Remaining: none', 'I will add nothing else')
_UNDONE_NO_RE = re.compile(r"\b(?:no|nothing|none|never|without|zero|neither|nor|not\s+any)\b", re.I)
_UNDONE_NONE_RE = re.compile(r"\s*:?\s*(?:none|nothing|no\b|n/?a\b|zero\b|0(?!\.?\d))", re.I)
# Once a run, for an answer that says a part is not done yet when lacking() names nothing (else its lines).
UNDONE_HINT = "Your answer says a part is not done yet. Do it now, or answer again with what is done."
# Once a run, for an empty reply (RT1: qwen3.5:2b's table and snowman ended on one, the build half done) when lacking()
# with the request's words names nothing (else its lines): an empty reply is no answer.
BLANK_HINT = "Your reply was empty. Call the tool for the next step, or answer in one sentence if all is done."
REPEAT_HINT = ("not run: you already ran this and the scene has not changed since ({first}). If the request "
               "needs nothing more, answer now in one sentence.")
# A repeated export while a file the request names is still missing (hydra:1.0 sent 'export ranger_static.glb mixxer
# --obj character' twice: it writes ranger_static__mesh.glb, Mixxer's name).
REPEAT_FILE_HINT = ("not run: you already ran this and the scene has not changed since ({first}). Not done yet: "
                    "{what}. Call: {lines}.")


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
         and c.group != "help" and c.group not in HAND_GROUPS]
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
    "material": ("material", "metal", "chrome", "gold", "glass", "neon", "glossy", "matte", "shiny", "plastic", "glow",
                 "emissive"),
    "text": ("text", "word", "logo", "letter", "says", "write", "title", "name"),
    "export": ("export", "mixxer", "blender", "file", "save", "glb", "ply", "obj", "web", "send"),
    "world": ("background", "sky", "world", "backdrop"),
    "photo": ("photo", "picture", "image", ".png", ".jpg", ".jpeg", ".webp", "depth", "splat", "point"),
}
# lights (a rig that replaces every light) and cammove (a beat-synced camera move) keep their place for their own words
# only, as whole words (CORE_RE): 'camera' and 'light' kept them for the stage's one camera and one light (RS1:
# hydra:1.0 placed no camera), and 'lit' was in 'split', 'little' and 'quality'.
DROP_ORDER = ("photo", "world", "upaxis", "text", "cammove", "lights", "material", "import", "rotate", "color",
              "scale", "fit", "decimate", "export")
MAX_SWAPS = 3
# A camera or a light the request places takes the place of the core verb that does that job another way, when the
# request has no words of that verb (_places): camera for cammove, light (with its aim) for lights.
PLACED = {"camera": "cammove", "light": "lights"}


def _core_words(name: str, request: str) -> bool:
    """The request has words of this core verb (CORE_RE for lights and cammove, else CORE_WORDS)."""
    rx = CORE_RE.get(name)
    if rx is not None:
        return bool(rx.search(str(request)))
    low = " " + str(request).lower() + " "
    return any(w in low for w in CORE_WORDS.get(name, ()))


def _places(cmd: str, request: str, hints: Sequence[str]) -> bool:
    """The request places one camera ('a camera 4 m in front of the sphere ... looking at it', 'add a camera':
    camera_asked; or puts one somewhere: _asked_place) or one light (its words point at light: request_hints)."""
    if cmd == "camera":
        return camera_asked(request) or _asked_place(request, "camera") is not None
    return cmd in hints


def tool_specs(request: str = "", scene=None) -> List[Tuple[str, Optional[Sequence[str]]]]:
    """The commands offered as tools for one request (at most MAX_TOOLS - 2): the core verbs, with commands in the
    places of core verbs the request has no words for: a camera or a light it places in the place of cammove or lights
    (PLACED), add and move for a build or for stacking (build_commands, first), and up to MAX_SWAPS the request points
    at (request_hints: the fence keeps array).
    (command name, arguments to show; None = the command's own choice)."""
    specs: List[Tuple[str, Optional[Sequence[str]]]] = [(n, k) for n, k in TOOL_SPECS if n in R.COMMANDS]
    if not request:
        return specs[:MAX_TOOLS - 2]
    have = {n for n, _ in specs}
    every = [h for h in request_hints(request, scene=scene) if h in R.COMMANDS]
    free = [n for n in DROP_ORDER if not _core_words(n, request)]
    for cmd, verb in PLACED.items():
        if cmd in R.COMMANDS and cmd not in have and verb in free and _places(cmd, request, every):
            free.remove(verb)
            specs = [(n, k) for n, k in specs if n != verb] + [(cmd, SWAP_ARGS.get(cmd))]
            have.add(cmd)
    hints = every[:MAX_SWAPS]
    wanted = list(dict.fromkeys(h for h in build_commands(request, scene) + hints if h not in have))
    for h in wanted:
        if not free:
            break
        gone = free.pop(0)
        specs = [(n, k) for n, k in specs if n != gone] + [(h, SWAP_ARGS.get(h))]
    return specs[:MAX_TOOLS - 2]


def _word_arg(cmd: str, arg: str, request: str) -> bool:
    """An argument WORD_ARGS keeps for requests whose words ask for it; every other one is always shown."""
    want = WORD_ARGS.get((cmd, arg))
    return want is None or bool(request and want(str(request)))


def _shown_args(cmd: R.Command, keep: Optional[Sequence[str]], request: str = "") -> List[R.Arg]:
    """The args a tool shows: those in keep (or the first five positionals and value flags); never a hidden one
    (read when typed: add's x/y/z), nor a WORD_ARGS one the request's words do not ask for."""
    if keep is not None:
        return [a for a in cmd.args if a.name in keep and not a.hidden and _word_arg(cmd.name, a.name, request)]
    pos = [a for a in cmd.args if not a.flag]
    flags = [a for a in cmd.args if a.flag and a.type != "bool" and not a.hidden]
    return (pos + flags)[:5]


def build_tools(request: str = "", scene=None) -> List[Dict[str, Any]]:
    """The tool definitions for one run (at most 16): verbs + c3d + recipe. Built once per run, so every turn
    sends the same bytes; the same request and scene give the same bytes (the scene: an empty one makes a build
    request's add and move tools)."""
    out: List[Dict[str, Any]] = []
    specs = tool_specs(request, scene)
    for name, keep in specs:
        cmd = R.COMMANDS[name]
        args = _shown_args(cmd, keep, request)
        props = {a.name: _arg_schema(cmd, a) for a in args}
        req = [a.name for a in args if (a.required or (cmd.name, a.name) in TOOL_REQUIRED) and not (a.type == "obj")]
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


def _key_of(k: Any) -> str:
    return str(k).strip().lower().replace("-", "_").lstrip("_")


def _truthy(v: Any) -> bool:
    """A model's yes/no value: a bool, a number other than 0, or any word but a no word ('false', 'no', 'off')."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v != 0
    return str(v).strip().lower() not in R.FALSE_WORDS


def _texture_off_keys(cmd: R.Command, args: Dict[str, Any]) -> List[Tuple[str, bool]]:
    """material / color keys that say to take the texture off ('remove_texture', 'no_texture': ops.material's
    NO_TEXTURE_OPTIONS) -> [(key, value)]. Spelled like keep-texture, they must never become it (F4)."""
    if cmd.name not in ("material", "color") or not any(a.name == "keep-texture" for a in cmd.args):
        return []
    try:
        from .ops.material import NO_TEXTURE_OPTIONS
    except ImportError:                                  # (an older core: no such words)
        return []
    return [(_key_of(k), _truthy(v)) for k, v in args.items()
            if _key_of(k) in NO_TEXTURE_OPTIONS and v is not None and str(v).strip() != ""]


def _negated(key: str, by: Dict[str, R.Arg], out: Dict[str, Any]) -> Tuple[Optional[R.Arg], bool]:
    """(the yes/no arg a key turns off, True) for 'no_force', 'not_upright', 'unsmooth', 'nosmooth', 'keep_texture_off',
    'remove_edges' (keep-edges); (None, True) for a key that says no ('no_', 'not_', 'without_', '_off' ...) to
    nothing this command has; (None, False) for any other key. A near-miss by spelling read 'no_force' as --force."""
    bools = {n: a for n, a in by.items() if a.type == "bool" and a.name not in out}
    forms = [(re.fullmatch(r"(?:no|not|non|dont|do_not|without|disable|disabled|skip|never)_(.+)", key), True),
             (re.fullmatch(r"(.+?)_?off", key), True),
             (re.fullmatch(r"(?:no|non|un)([a-z].+)", key), False)]
    drop = re.fullmatch(r"(?:remove|drop|delete|strip)_(.+)", key)     # (only a keep- arg: 'remove_edges')
    if drop:
        forms.append((re.fullmatch(r"(.+)", "keep_" + drop.group(1)), False))
    said = False
    for m, sure in forms:
        if m is None:
            continue
        said = said or sure
        rest = m.group(1).strip("_")
        near = [n for n in bools if rest.startswith("keep") or not n.startswith("keep_")]
        hit = rest if rest in near else next(iter(difflib.get_close_matches(rest, near, n=1, cutoff=0.75)), None)
        if hit is not None:
            return bools[hit], True
    return None, said


def _canon(cmd: R.Command, args: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Map a model's argument words onto the command's args: aliases, case, '-' = '_', 'z': 90 -> axis z +
    degrees 90 (a choice word used as the key of a number), the option names the parser reads as another
    (registry.OPTION_READS: 'look_at' -> aim), a key that says no to a yes/no arg as that arg off ('no_force',
    'unsmooth', 'keep_texture_off': _negated), near-misses by spelling (never a keep- arg for a key that does
    not start with keep: 'remove_texture' is no --keep-texture; never a yes/no arg for a key that says no); the rest
    is reported. material / color: a key that takes the texture off is what a colour does already (true), or asks to
    keep it (false)."""
    by = {a.name.lower().replace("-", "_"): a for a in cmd.args}
    al = dict(ARG_ALIASES.get("*", {}))
    al.update(ARG_ALIASES.get(cmd.name, {}))
    out: Dict[str, Any] = {}
    notes: List[str] = []
    pending: List[Tuple[str, Any]] = []
    off = dict(_texture_off_keys(cmd, args))
    for key, on in off.items():
        if on:
            notes.append(f"left out '{key}': a colour takes the texture off already")
        else:
            out["keep-texture"] = True                  # 'remove_texture': false (keep it)
    for k, v in args.items():
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        key = _key_of(k)
        if key in off:
            continue
        if key in by and by[key].name not in out:
            out[by[key].name] = v
            continue
        tgt = (al.get(key) or "").replace("-", "_")
        if tgt in by and by[tgt].name not in out:
            out[by[tgt].name] = v
            continue
        pending.append((key, v))
    read = getattr(R, "_read_target", None)
    for key, v in pending:
        neg, says_no = _negated(key, by, out)
        if neg is not None:                             # 'no_force': true -> --no-force (never --force)
            on = not _truthy(v)
            out[neg.name] = on
            notes.append(f"read '{key}' as {'--' if on else '--no-'}{neg.name}")
            continue
        t = read(by, key) if read is not None else None
        if t is not None and t.name not in out:          # 'look_at' -> aim, 'position' -> at (as the parser reads)
            out[t.name] = v
            notes.append(f"read '{key}' as '{t.name}'")
            continue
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
        near = [n for n, a in by.items() if a.name not in out and (key.startswith("keep") or
                                                                     not a.name.startswith("keep-"))
                and not (says_no and a.type == "bool")]
        close = difflib.get_close_matches(key, near, n=1, cutoff=0.75)
        if close:
            out[by[close[0]].name] = v
            notes.append(f"read '{key}' as '{by[close[0]].name}'")
            continue
        notes.append(f"ignored '{key}' ({cmd.name} takes: {', '.join(a.name for a in cmd.args if not a.hidden)})")
    return out, notes


def _reroute(cmd: R.Command, args: Dict[str, Any]) -> Optional[R.Command]:
    """Another command whose argument names are exactly the keys given, when this one's are not (a model that
    sent color1 and color2 to 'color' meant 'gradient'). Its required arguments must all be there."""
    keys = {str(k).strip().lower().replace("-", "_") for k, v in args.items() if v not in (None, "")}
    mine = {a.name.lower().replace("-", "_") for a in cmd.args}
    al = set(ARG_ALIASES.get("*", {})) | set(ARG_ALIASES.get(cmd.name, {})) | \
        (set(_THICK_KEYS) if cmd.name == "size" else set())        # (size's 'thickness': its own, see call_to_lines)
    if not keys or keys <= (mine | al):
        return None
    best = None
    for c in R.ordered_commands():
        if c is cmd or c.name in NOT_HERE or c.group == "help" or c.group in HAND_GROUPS:
            continue
        names = {a.name.lower().replace("-", "_") for a in c.args if not a.hidden}     # (x/y/z: never to add)
        req = {a.name.lower().replace("-", "_") for a in c.args if a.required and a.type != "obj"}
        if keys <= names and req <= keys and keys - mine:
            if best is None or (c.group == cmd.group and best.group != cmd.group):
                best = c
    return best


def _rotate_lines(args: Dict[str, Any]) -> Optional[List[str]]:
    """rotate given a turn per axis instead of one axis and its degrees ({'rotation': [0, 0, 90]}, {'x': 90,
    'z': 45}) -> ['rotate <obj> x,y,z'], which the command reads as XYZ Euler degrees (= world turns about x,
    then y, then z), with --about when the call names the point ('about', 'pivot', 'around'). None when the call
    names its axis or has no such turns."""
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
    about = keys.get("about")
    tail = f" --about {shlex.quote(_value_text(None, about))}" if about not in (None, "") else ""
    return [f"{head} {','.join(_num_text(n) for n in nums)}{tail}"]


def _numbers(v: Any) -> bool:
    """A value that is only numbers ([0, 0, 0.7], {'x': 1}, '1,0,0.7', 2): a point or an offset, never a name."""
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return True
    parts = [p for p in re.split(r"[,\s()\[\]]+", _value_text(None, v)) if p]
    try:
        return bool(parts) and all(math.isfinite(float(p)) for p in parts)
    except ValueError:
        return False


def _move_args(args: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """A move call as Blender-style keys ({'obj': 'top', 'z': 0.7}, {'x': 0, 'y': 0, 'z': 0.7}) -> the offset x,y,z
    (a missing axis is 0); 'target' with numbers is a point (to), else an object (onto). -> (args, notes)."""
    out = dict(args)
    keys = {_key_of(k): k for k in out}
    al = {**ARG_ALIASES.get("*", {}), **ARG_ALIASES.get("move", {})}
    notes: List[str] = []
    axes = [a for a in ("x", "y", "z") if a in keys and _numbers(out[keys[a]])]
    if axes and not any(al.get(k, k) in ("offset", "to") for k in keys if k not in ("x", "y", "z")):
        vec = [out.pop(keys[a]) if a in axes else 0 for a in ("x", "y", "z")]
        out["offset"] = vec
        notes.append(f"read {', '.join(axes)} as the offset {_value_text(None, vec)}")
    if "target" in keys and _numbers(out[keys["target"]]) and "to" not in keys:
        out["to"] = out.pop(keys["target"])            # (a point: the object's centre goes there)
    return out, notes


# Keys a model gives the face of another part under, for add and move with onto ('direction': 'front', 'position':
# 'the front'): moved to side when the value reads as a face (transform.side_word); with numbers they stay a point.
_SIDE_KEYS = ("side", "face", "position", "location", "where", "direction", "facing", "on_side")


def _face_word(v: Any) -> Optional[str]:
    """'the front', 'Front side', 'the -Y face' -> the face transform.side_word reads, else None (numbers, names)."""
    if not isinstance(v, str) or _numbers(v):
        return None
    w = re.sub(r"^(?:(?:on|at|to)\s+)?(?:(?:the|a|an|its)\s+)?|\s+(?:side|face)$", "", v.strip().lower())
    try:
        from .ops.transform import side_word
    except ImportError:                                  # (an older core: no --side)
        return None
    return side_word(w)


def _side_args(name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """add / move with onto: 'the floor' -> floor ('the table' -> table), and a face given under another key or in
    other words ('direction': 'front', 'position': 'the front', 'side': 'front side') -> side; the drop was silent
    (the nose went on top) or an error ('front' is not a number). -> (args, notes)."""
    al = {**ARG_ALIASES.get("*", {}), **ARG_ALIASES.get(name, {})}
    keys = {_key_of(k): k for k in args}
    onto = next((k for kk, k in keys.items() if kk == "onto" or (al.get(kk) == "onto" and not _numbers(args[k]))),
                None)
    if onto is None or not isinstance(args[onto], str):
        return args, []
    out = dict(args)
    notes: List[str] = []
    bare = re.sub(r"^(?:the|a|an)\s+", "", out[onto].strip(), flags=re.I)
    if bare and bare != out[onto].strip():
        out[onto] = bare
    owner = re.fullmatch(r"(.+?)'s\s+(.+)", out[onto])          # ("head's front": onto head, side front)
    if owner and _face_word(owner.group(2)) and not any(_key_of(x) in ("side", "face") for x in out):
        out[onto], out["side"] = owner.group(1), _face_word(owner.group(2))
    for kk in _SIDE_KEYS:
        k = keys.get(kk)
        if k is None or k not in out:
            continue
        face = _face_word(out[k])
        if face is None:
            continue
        del out[k]
        if kk in ("side", "face"):
            out["side"] = face
        elif "side" in out:                         # (the side is given already: the same face again)
            notes.append(f"left out '{kk}' ({face}: the side is given)")
        else:
            out["side"] = face
            notes.append(f"read '{kk}' as --side {face}")
    return out, notes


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


def _thin_side(scene, obj: Any) -> Optional[str]:
    """'x', 'y' or 'z': the world side an object is thinnest along (its box), else None (no scene, no such object)."""
    if scene is None or obj in (None, "") or not isinstance(obj, str):
        return None
    try:
        b = scene.bounds(scene.get(obj))
    except Exception:  # noqa: BLE001 - 'all', several, no such object: as typed
        return None
    if b is None:
        return None
    d = [float(v) for v in (b[1] - b[0])]
    return "xyz"[d.index(min(d))]


def call_to_lines(name: str, raw_args: Any, scene=None) -> Tuple[List[str], List[str]]:
    """One tool call -> the command lines to run and notes for the result. Raises C3DError for a call that
    cannot become a command (an unknown tool, a missing command line). scene: the scene the line runs on (size's
    'thickness': the side the object is thinnest along)."""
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
    if cmd.name in ("add", "move"):                 # with onto: 'the floor' -> floor, 'direction': 'front' -> side
        args, more = _side_args(cmd.name, args)
        notes += more
    if cmd.name == "move":                          # {'obj': 'top', 'z': 0.7}: an offset; 'target': [0, 0, 1]: a point
        args, more = _move_args(args)
        notes += more
    other = _reroute(cmd, args)
    if other is not None:                           # 'color' with color1 and color2 is a gradient
        notes.append(f"read as {other.name} (its arguments)")
        cmd = other
    thick: List[Tuple[str, Any]] = []
    if cmd.name == "size":                          # 'thickness': the side the object is thinnest along
        keys = {_key_of(k): k for k in args}
        thick = [(kk, args.pop(keys[kk])) for kk in _THICK_KEYS if kk in keys and args.get(keys[kk]) not in (None, "")]
    kw, more = _canon(cmd, args)
    notes += more
    extra: List[str] = []
    if thick:
        key, v = thick[0]
        side = _thin_side(scene, kw.get("obj"))
        by = {a.name for a in cmd.args}
        if side is not None and side in by and side not in kw:
            kw[side] = v
            notes.append(f"read '{key}' as {side}: {kw.get('obj')}'s thinnest side")
        else:                                       # (size's own answer says what it takes)
            extra = [f"--{key}", shlex.quote(_value_text(None, v))]
    if cmd.name == "text" and "glow" in kw and not isinstance(kw["glow"], bool):
        g = kw["glow"]                              # 'glow': 'hotpink' -> --glow, and the colour when none is given
        word = str(g).strip().lower()
        kw["glow"] = _truthy(g)
        if word not in R.TRUE_WORDS + R.FALSE_WORDS and not isinstance(g, (int, float)) and "color" not in kw and \
                (css_color(g) or re.fullmatch(r"#?[0-9a-f]{3}(?:[0-9a-f]{3})?", word)):
            kw["color"] = g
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
    lines = [" ".join(toks + extra)]
    off = [k for k, on in _texture_off_keys(cmd, args) if on]
    if off and cmd.name == "material" and "color" not in kw and kw.get("obj") not in (None, ""):
        # a look alone keeps the texture ('material car glossy'): the key asked for it off
        lines.append(f"texture {shlex.quote(_value_text(None, kw['obj']))} none")
        notes = [n for n in notes if not n.startswith(f"left out '{off[0]}'")] + \
            [f"read '{off[0]}' as: texture {_value_text(None, kw['obj'])} none (a look alone keeps the texture)"]
    return lines, notes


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
    "static": ("unrig",), "unrigged": ("unrig",), "unrig": ("unrig",), "unskin": ("unrig",),
    "slab": ("clean",), "base": ("clean",), "platform": ("clean",), "plinth": ("clean",), "pedestal": ("clean",),
    "dimensions": ("size",),
}
# Words that point at clean (--slab) only in a scene whose mesh stands on a slab, as 'static' points at unrig only
# with a rigged mesh: 'a static camera', 'a stage platform', 'a base 0.5 m tall' are builds (request_hints).
SLAB_WORDS = ("slab", "base", "platform", "plinth", "pedestal")
# How a model lies -> the line that stands it up (said in the system prompt: on a statue lying on its face both
# models ran 'upaxis statue y', which stood it on its head). A file made Z-up and read Y-up lies on its face with
# its head toward -y; one made Y-up and read Z-up lies on its back with its head toward +y.
_FACE_DOWN_RE = re.compile(r"\b(?:on (?:its|his|her|their|the) (?:face|front|belly|stomach|nose)|face[- ]?down|"
                           r"facing (?:down|the floor|the ground))\b", re.I)
_FACE_UP_RE = re.compile(r"\b(?:on (?:its|his|her|their|the) back|face[- ]?up|facing (?:up|the sky|the ceiling))\b",
                         re.I)
# Which way the front is, said in brackets ('a nose ... out of the front of the top sphere (the front faces -Y)'): a
# convention, no facing to change (the snowman's face hint got 'face snowman_nose y' and 'face <sphere> auto' calls).
_FRONT_IS_RE = re.compile(r"\(\s*(?:the\s+)?front\s+(?:faces?|is|points?)\s+(?:to(?:wards?)?\s+)?(?:the\s+)?"
                          r"[+-]?[xyz]\s*\)", re.I)
# Stray points: these words point at denoise when the request is about points ('the rock is floating' is not).
_STRAY_RE = re.compile(r"\b(stray|floating|float|outliers?|noisy|noise|flyaways?|floaters?|speckles?|specks?|"
                       r"loose)\b", re.I)
_POINTS_RE = re.compile(r"\b(points?|point[- ]cloud|cloud|splats?|scan)\b", re.I)
# 'a light', 'key light', 'warm light' ...: one light (the light command), not a rig (lights); 'light blue', 'a light
# brown', 'a light wood colour' are colours. The rig words are the lights tool's own.
_ONE_LIGHT_RE = re.compile(r"\b(?:a|an|one|single|key|fill|rim|back|warm|cool|cold|soft|hard|point|area|spot|"
                           r"sun|bright|dim|small|big|coloured|colored|blue|red|green|orange|purple|pink|white|"
                           r"yellow|second|another|extra|new)\s+light\b(?!s)(?:\s+([a-z]+))?", re.I)
# words after 'light' that make it a shade ('a light wood colour', 'a light shade of blue'), as a colour name does
_SHADE_NOUNS = ("wood", "wooden", "oak", "pine", "birch", "maple", "walnut", "stone", "sand", "cream", "beige",
                "shade", "shades", "tint", "tints", "tone", "tones", "hue", "hues", "colour", "colours", "color",
                "colors", "coloured", "colored", "finish", "paint", "pastel")


def _one_light(request: str) -> bool:
    for m in _ONE_LIGHT_RE.finditer(str(request)):
        after = (m.group(1) or "").lower()
        if after and (color_key("light" + after) in NAMED_COLORS or after in NAMED_COLORS or after in _SHADE_NOUNS):
            continue                                                    # ('a light blue box', 'a light wood colour')
        if after in ("rig", "rigs", "setup", "preset", "show"):        # 'a light rig': the lights tool
            continue
        return True
    return False


def request_hints(request: str, limit: int = 4, scene=None) -> List[str]:
    """Commands without a tool of their own that a request's words point at (by name, alias or HINT_WORDS),
    most mentioned first. One light ('a warm key light') points at light; stray or floating points at
    denoise, and then 'remove' is no delete; stacking or a part on another's side at move. A ring stood up
    ('its hole facing the front') points at neither fill-holes nor face (add --upright, a request note), nor does a
    request that gives the turn ('faces the wrong way: turn it 180 degrees': rotate), and with a scene whose mesh
    stands on a base slab, 'remove the slab' is no delete (clean --slab, a note)."""
    tools = {n for n, _ in TOOL_SPECS} | set(NOT_HERE) | {"undo", "recipe", "recipes"}
    low = str(request).lower()
    words = re.findall(r"[a-z][a-z-]+", _FACE_UP_RE.sub(" ", _FACE_DOWN_RE.sub(" ", _FRONT_IS_RE.sub(" ", low))))
    # (lying: upaxis; '(the front faces -Y)' says which way is the front: no facing to change)
    score: Dict[str, int] = {}
    if _one_light(request) and "light" in R.COMMANDS:
        score["light"] = 2
    if _STRAY_RE.search(low) and _POINTS_RE.search(low) and "denoise" in R.COMMANDS:
        score["denoise"] = 2
    elif _STRAY_RE.search(low) and _BITS_RE.search(low) and "clean" in R.COMMANDS:
        score["clean"] = 2                      # floating bits on a mesh: clean --bits (a request note says so)
    if (_STACK_RE.search(low) or side_words(request)) and "move" in R.COMMANDS:
        score["move"] = 2                       # move --onto (--side): the request notes say how
    gated = set()                               # ('a static camera', 'a stage platform': no rig, no slab to point at)
    if scene is not None:
        if not any(o.rig_counts() is not None for o in scene.objects.values()):
            gated.add("static")
        if any(w.rstrip("s") in SLAB_WORDS for w in words) and not _slab_meshes(scene):
            gated |= set(SLAB_WORDS)
    for w in words:
        for cand in (w, w[:-1] if len(w) > 3 and w.endswith("s") else w):
            hits = [] if cand in gated else list(HINT_WORDS.get(cand, ()))
            for h in hits:
                if h in R.COMMANDS and h not in tools:
                    score[h] = score.get(h, 0) + 1
            if hits:
                break
    literal_delete = re.search(r"\b(delete|erase)\b", low)
    if ("denoise" in score or "clean" in score) and "delete" in score and \
            (_STRAY_RE.search(low) and not literal_delete):
        del score["delete"]                     # 'remove the stray points / floating bits': not delete
    if ring_upright(request):
        for h in ("fill-holes", "face"):       # 'its hole facing the front' is add --upright
            score.pop(h, None)
    if turn_given(request):
        score.pop("face", None)                 # ('faces the wrong way: turn it 180 degrees': the turn is given)
    if "delete" in score and not literal_delete and _SLAB_RE.search(low) and _slab_meshes(scene):
        del score["delete"]                     # 'remove the slab': part of the mesh (clean --slab)
    if "animate" in score and scene is not None and (_RIG_RE.search(low) or _STATIC_RE.search(low)) and \
            any(o.rig_counts() is not None for o in scene.objects.values()):
        del score["animate"]                    # (a rigged model's own animations, not a preview to render)
    ranked = sorted(score, key=lambda k: -score[k])
    return ranked[:limit]


_SHAPES = (r"box(?:es)?|cubes?|spheres?|balls?|cylinders?|cones?|torus|tori|rings?|donuts?|planes?|capsules?|"
           r"pyramids?|tubes?|pipes?|discs?|disks?|blocks?|columns?|posts?|legs?|rails?|boards?|panels?|shapes?")
_SHAPE_RE = re.compile(r"\b(?:" + _SHAPES + r")\b", re.I)
_BUILD_RE = re.compile(r"\b(?:build|make|create|add|construct|assemble)\b", re.I)
# 'add a red sphere', 'build three boxes' (never 'make a row of posts': copies, array)
_ADD_SHAPE_RE = re.compile(r"\b(?:add|build|create|make|place|put)\s+(?:a|an|one|two|three|four|five|six|some|\d+)\s+"
                           r"(?:(?!of\b)[a-z-]+\s+){0,3}?(?:" + _SHAPES + r")\b", re.I)
_TEXT_JOB_RE = re.compile(r"\b(?:text|says|saying|words?|letters?|logo|title|caption|sign)\b", re.I)
_INPUT_RE = re.compile(r"\b(?:import|load|open|photo|picture|image|scan)\b", re.I)
_LIGHT_CAM_RE = re.compile(r"\b(?:lights?|lighting|lamps?|sun|cameras?|camera move)\b", re.I)
_FILE_WORD_RE = re.compile(r"[\w./~-]+\.(?:glb|gltf|obj|ply|stl|spz|splat|fbx|png|jpe?g|webp)\b", re.I)


def builds(request: str, scene=None) -> bool:
    """A build from shapes: 'add a red sphere ...' (a scene or not), or, in a scene with no visible geometry, a
    build word (build, make, create, add) that is not a text job or a lights or camera job (their words with no
    shape) or an input job (import, a photo, a model or picture file other than the one the request asks to
    write)."""
    r = str(request)
    if _ADD_SHAPE_RE.search(r):
        return True
    if scene is None or any(o.kind in ("mesh", "points", "splats") and o.visible for o in scene.objects.values()):
        return False
    if not _BUILD_RE.search(r) or ((_TEXT_JOB_RE.search(r) or _LIGHT_CAM_RE.search(r)) and not _SHAPE_RE.search(r)):
        return False
    outs = {f.lower() for f in asked_files(r)}
    return not (_INPUT_RE.search(r) or any(os.path.basename(f).lower() not in outs for f in _FILE_WORD_RE.findall(r)))


def build_commands(request: str, scene=None) -> List[str]:
    """The build tools a request gets (tool_specs swaps them in first): add and move for a build (hydra:1.0
    misused add for its moves when only add was offered), move alone for stacking or a part on another's side."""
    out = ["add"] if builds(request, scene) else []
    if out or _STACK_RE.search(str(request)) or side_words(request):
        out.append("move")
    return [c for c in out if c in R.COMMANDS]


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
# A part put on another's front, back or side ('an orange cone for a nose sticking out of the front of the top sphere',
# 'a sign on the front of the wall'): move --onto <other> --side front. Placing words only: never 'a camera 4 m in
# front of the sphere', a pose ('lying on its nose', 'lies on its back': upaxis) or a turn ('turn it so the front of
# the car faces the camera', 'so its nose points the other way'): see side_words.
_SIDE_RE = re.compile(r"\b(?:on|onto|to|out of)\s+(?:the|its|his|her|their)\s+(?:front|back|(?:left |right )?side)"
                      r"\s+of\b|"
                      r"\b(?:stick(?:s|ing)?|pok(?:e|es|ing)|jut(?:s|ting)?)\s+out\b|"
                      r"\b(?:a|an|one)\s+(?:[a-z-]+\s+){0,2}?(?:nose|beak|snout)s?\b", re.I)
_POSE_RE = re.compile(r"\b(?:lying|lies|lie|lay|laid|fell|fallen|falls|tipped|toppled|rests?|resting)\s+on\s+"
                      r"(?:its|his|her|their|the)\s+(?:side|back|front|face|nose|belly|stomach)\b", re.I)
_TURNING_RE = re.compile(r"\b(?:turn\w*|rotat\w*|spin\w*|fac(?:e|es|ed|ing)|point(?:s|ed|ing)?|aim\w*|"
                         r"look(?:s|ed|ing)?)\b", re.I)
_RIG_RE = re.compile(r"\b(?:rig|rigs|rigged|rigging|skeletons?|bones?|armatures?|skinned|skinning|"
                     r"animations?|animated)\b", re.I)
_STATIC_RE = re.compile(r"\b(?:static|unrig\w*|unskin\w*|no (?:skeleton|rig|bones|armature|animations?)|without "
                        r"(?:its |the |a |any )?(?:skeleton|rig|bones|armature|animations?)|(?:remove|drop|strip|"
                        r"delete) (?:its |the |all )?(?:skeleton|rig|bones|armature|animations?))\b", re.I)
_BITS_RE = re.compile(r"\b(?:bits?|pieces?|debris|fragments?|chunks?|blobs?|specks?|floaters?)\b", re.I)
# Words for the point a turn goes around: rotate's --about shows on the tool, and with a turn word the note says it.
_PIVOT_RE = re.compile(r"\b(?:origin|pivot\w*|grip|hinge|in place)\b|\b(?:about|around)\s+(?:its|the)\s+(?:own\s+)?"
                       r"(?:cent(?:re|er)|middle|base|bottom|handle|grip|corner|end)\b", re.I)
_ORIGIN_RE = re.compile(r"\b(?:origin|pivot\w*)\b", re.I)
_TURN_RE = re.compile(r"\b(?:turn\w*|rotat\w*|spin\w*|yaw\w*|degrees?)\b", re.I)
# Glowing ('in a glowing hot pink material'; never 'glow in the dark' paint, nor a light that glows: see glow_words):
# text --glow, material neon.
_GLOW_RE = re.compile(r"\b(?:glow(?:s|ing|y)?|emissive|luminous|fluorescent)\b(?!\s+in the dark)", re.I)
_LIGHT_NOUN = r"(?:lights?|lamps?|lighting|bulbs?|suns?|spotlights?|sunlight)"
# A ring made and stood up ('Make a gold ring ... standing upright ... with its hole facing the front'): add torus
# --upright (see ring_upright; never 'stand it up on its wheels').
_TORUS_RE = re.compile(r"\b(?:torus|tori|rings?|donuts?|doughnuts?|hoops?)\b", re.I)
# The shapes add's --upright stands up (primitives.STAND_UP: a torus, disc, plane or grid, and the words add reads as
# them: ring, circle, rectangle ...; a box or a post stands already): its argument shows only for a request that names
# one ('standing on the floor' alone is a fence's posts; floor and ground are no shape there). A square only as the
# thing made ('a 1 m square standing upright'), never a side's size ('each 0.1 m square').
_SQUARE_RE = re.compile(r"\b(?:a|an|one|the)\s+(?:\d+(?:\.\d+)?\s*(?:m|cm|mm|metres?|meters?)\s+)?squares?\b"
                        r"(?=\s*(?:[,.;:!?)]|$)|\s+(?:standing|stood|stands?|upright|that|which|with|facing|of|in|on|at|"
                        r"for|like|and|to|as|or|made)\b)", re.I)
_STAND_UP_SHAPE: List[Any] = []


def _stand_up_shape(request: str) -> bool:
    """The request names a shape add's --upright stands up (see _SQUARE_RE)."""
    if not _STAND_UP_SHAPE:
        try:
            from .ops.primitives import STAND_UP, SYNONYMS
        except Exception:  # noqa: BLE001 - the four shapes
            STAND_UP, SYNONYMS = ("torus", "disc", "plane", "grid"), {}
        words = (set(STAND_UP) | {k for k, v in SYNONYMS.items() if v in STAND_UP} | {"tori", "hoop"}) - \
            {"floor", "ground", "square"}
        _STAND_UP_SHAPE.append(re.compile(r"\b(?:%s)(?:e?s)?\b" % "|".join(sorted(map(re.escape, words))), re.I))
    return bool(_STAND_UP_SHAPE[0].search(str(request)) or _SQUARE_RE.search(str(request)))


# Text the request makes, for text's glow argument ('glowing letters', 'a glowing label', 'neon type that reads OPEN',
# 'the number 42 in glowing green'); never a glow for a mesh ('make the crate glow pink').
_TEXT_WORDS_RE = re.compile(r"\b(?:text|says|saying|words?|letters?|lettering|logo|title|caption|sign|label|name|type|"
                            r"reads?|reading|spell(?:s|ed|ing)?|numbers?|writ\w*|wrote)\b", re.I)
_UPRIGHT_RE = re.compile(r"\b(?:upright|standing|stand(?:s|ing)?\s+(?:it\s+)?up|hole\s+(?:is\s+)?facing|"
                         r"facing the front)\b", re.I)
# A base slab a 3D generator left (part of the mesh: clean <obj> --slab), when the scene has one.
_SLAB_RE = re.compile(r"\b(?:slabs?|bases?|baseplates?|platforms?|plinths?|pedestals?)\b", re.I)


def _keeps_texture(request: str) -> bool:
    """The request keeps an image texture under a colour, read as ask reads it (words.keeps_texture)."""
    from . import words as W
    return W.keeps_texture(str(request))


# A glow the request says no to, read as ask reads it (words.glow_off_says: 'no glow', 'turn off the glow', "it
# shouldn't glow", 'Nothing should glow', 'neon pink but not glowing', 'non-glowing'; a glow word right after such words
# is in it too: 'switch off the neon glow'; never "don't forget to make it glow", 'not only ... but glow': words reads
# them as asked for), and as the agent read it before: 'no-glow' and 'turned off' right before it, 'non-' before a glow
# word words does not read ('non-fluorescent'), 'the glow off' after it, a not in its clause.
_NO_GLOW_RE = re.compile(r"(?:\b(?:no|without|zero)\s*-?\s*|\b(?:stop|stopp\w*|remov\w*|kill|drop|lose|"
                         r"turn(?:s|ed|ing)?\s+off|switch(?:es|ed|ing)?\s+off|take\s+off)\s+)"
                         r"(?:(?:the|its|any|all|a)\s+)?$", re.I)
_NON_RE = re.compile(r"\bnon\s*-?\s*$", re.I)
_NOT_RE = re.compile(r"\b(?:\w+n't|dont|doesnt|shouldnt|wont|cannot|not|never)\b(?!\s+(?:forget|only|just)\b)", re.I)
_CLAUSE_RE = re.compile(r"[,;.:!?()\n]|\b(?:and|then|but|so|while|though|although|however|yet|plus|also)\b", re.I)


def _said_no(text: str, m: "re.Match[str]") -> bool:
    """The glow word at m is said not to be there: in (or right after) words that ask for no glow as ask reads them
    (words.glow_off_says); or as the agent read it (_NO_GLOW_RE, 'non-' before a glow word words does not read, _NOT_RE
    in its clause, or 'off' after it)."""
    from . import words as W
    low = text.lower()
    for a, b in (W.glow_off_says(low) if len(low) == len(text) else ()):     # (spans index the text as typed)
        if a <= m.start() < b or (b <= m.start() and not low[b:m.start()].strip()):
            return True
    head = text[:m.start()]
    clause = head[max((x.end() for x in _CLAUSE_RE.finditer(head)), default=0):]
    known = re.fullmatch(getattr(W, "_GLOW", r"(?!)"), m.group(0).lower())     # (words reads its 'non-' itself)
    return bool(_NO_GLOW_RE.search(clause) or (not known and _NON_RE.search(clause)) or _NOT_RE.search(clause) or
                re.match(r"\s+off\b", text[m.end():], re.I))


def glow_words(request: str) -> bool:
    """The request asks for something to glow (_GLOW_RE), not for a light that glows: 'a soft glowing lamp', 'a
    light that glows' and 'lamps glowing' light the scene (the light command); 'glowing light blue letters' glow.
    Never a glow it says no to ('in pink, no glow', 'make it not glow', 'turn off the glow', 'Nothing should glow':
    _said_no), nor 'glow in the dark' (paint), nor a look that glows in a request that says no to the glow ('the logo
    fluorescent green but not glowing', 'an emissive pink look but not glowing': the matte look, glow_off_note)."""
    text = str(request)
    look = _glow_look(text) is not None
    for m in _GLOW_RE.finditer(text):
        if _said_no(text, m) or (look and _GLOW_LOOK_RE.fullmatch(m.group(0))):
            continue
        after = re.match(r"\s+(?:[a-z-]+\s+){0,2}?" + _LIGHT_NOUN + r"\b(?:\s+([a-z]+))?", text[m.end():], re.I)
        if after and not (after.group(1) and color_key("light" + after.group(1)) in NAMED_COLORS):
            continue                                    # ('a soft glowing lamp', never 'glowing light blue')
        if re.search(_LIGHT_NOUN + r"\s+(?:that\s+|which\s+)?(?:[a-z]+\s+)?$", text[max(0, m.start() - 30):m.start()],
                     re.I):
            continue                                    # ('a light that glows', 'the lamps glowing')
        return True
    return False


# A look that glows ('neon pink', 'fluorescent green'), named in a request that says no to a glow ('Make the crate neon
# pink but not glowing'): ask writes the look without the glow, 'material crate matte pink', and the look word asks for
# no glow (glow_words).
_GLOW_LOOK_RE = re.compile(r"\b(?:neon|emissive|luminous|fluorescent)\b", re.I)


def _glow_look(text: str) -> Optional["re.Match[str]"]:
    """The first look that glows in a request that says no to a glow (and not to that look: 'glow, not neon'), else
    None."""
    look = _GLOW_LOOK_RE.search(text)
    if look is None or _said_no(text, look) or not any(_said_no(text, m) for m in _GLOW_RE.finditer(text)):
        return None
    return look


def glow_off_note(request: str, scene=None) -> Optional[str]:
    """'Not glowing: material crate matte pink ...' for a request that names a look that glows and says no to the glow
    (_said_no), with the colour named next to the look and the object the request names (else <obj>); else None."""
    text = str(request)
    look = _glow_look(text)
    if look is None:
        return None
    words = re.findall(r"[a-z][a-z-]*", text[look.end():look.end() + 30].lower())[:2]
    before = re.findall(r"[a-z][a-z-]*", text[max(0, look.start() - 30):look.start()].lower())[-2:]
    colour = next((c for c in (" ".join(words), words[0] if words else "", " ".join(before),
                               before[-1] if before else "") if c and color_key(c) in NAMED_COLORS), "")
    names = _named_objects(text, scene) if scene is not None else []
    obj = names[0] if len(names) == 1 else "<obj>"
    return (f"Not glowing: {look.group(0).lower()} glows, so use the matte look: material {obj} matte"
            + (f" {colour}" if colour else "") + ".")


def ring_upright(request: str) -> bool:
    """The request makes a ring and stands it up ('Make a gold ring: a torus ... standing upright ... with its hole
    facing the front'): add torus --upright. Never a model stood up on its wheels."""
    r = str(request)
    return bool(_TORUS_RE.search(r) and _UPRIGHT_RE.search(r) and _BUILD_RE.search(r))


def _unposed(request: str) -> str:
    """The request without its notes in brackets ('(the front faces -Y)') and its poses ('lying on its nose', 'lies
    on its side'). (_SIDE_RE needs 'front of', so 'on its back' alone is never a side; 'a sign on the front of the
    wall' is one.)"""
    return _POSE_RE.sub(" ", re.sub(r"\([^)]*\)", " ", str(request)))


def side_words(request: str) -> bool:
    """The request puts a part on another's front, back or side (_SIDE_RE: placing words), in a clause with no
    turning word: 'a nose sticking out of the front of the top sphere (the front faces -Y)' is one; 'lying on its
    nose', 'turn it so the front of the car faces the camera' and 'so its nose points the other way' are not."""
    for clause in re.split(r"[,;:.!?]|\b(?:and|so|then|but|while)\b", _unposed(request)):
        if _SIDE_RE.search(clause) and not _TURNING_RE.search(clause):
            return True
    return False


def _side_words(request: str) -> bool:
    """A part on another's side, or hung under it: move's (and add's) --side."""
    return side_words(request) or bool(re.search(r"\b(?:sides?|under(?:neath)?|beneath|hang\w*)\b",
                                                 _unposed(request), re.I))


# Arguments a tool shows only when the request's words ask for them, so every other request sends the bytes it did:
# rotate's pivot ('turn it about the origin'), text's glow ('glowing letters': text it makes), keep-texture ('keep its
# texture'), add's upright ('a torus standing upright with its hole facing the front': only for a shape it stands up,
# never the fence's posts 'standing on the floor'), its radius ('with radii 0.5 m, 0.35 m and 0.25 m': a radius given
# as add's size made a ball half as big) and --side ('a nose sticking out of the front').
WORD_ARGS: Dict[Tuple[str, str], Callable[[str], bool]] = {
    ("rotate", "about"): lambda r: bool(_PIVOT_RE.search(r)),
    ("text", "glow"): lambda r: bool(glow_words(r) and _TEXT_WORDS_RE.search(r)),
    ("material", "keep-texture"): _keeps_texture,
    ("color", "keep-texture"): _keeps_texture,
    ("add", "upright"): lambda r: bool(_UPRIGHT_RE.search(r) and _stand_up_shape(r)),
    ("add", "radius"): lambda r: bool(_RADIUS_RE.search(r)),
    ("add", "side"): _side_words,
    ("move", "side"): _side_words,
}


def _slab_meshes(scene) -> List[Tuple[Any, Dict[str, float]]]:
    """(object, mesh_utils.slab_of) of each visible mesh that stands on a base slab (memoized on the mesh)."""
    if scene is None:
        return []
    from . import mesh_utils as mu
    out = []
    for o in scene.objects.values():
        if o.kind == "mesh" and o.visible:
            try:
                s = mu.slab_of(scene, o)
            except Exception:  # noqa: BLE001 - a note only
                s = None
            if s:
                out.append((o, s))
    return out


def _counts(nb: int, na: int) -> str:
    """'65 bones, 20 animations' (a count of 0 left out)."""
    return ", ".join(x for x in (f"{nb} bone{'s' if nb != 1 else ''}" if nb else "",
                                 f"{na} animation{'s' if na != 1 else ''}" if na else "") if x)


def _joinable(scene, names: Sequence[str]) -> bool:
    """join would keep these meshes' skeleton (rig.joinable: one skeleton copy whose skins fit in one); False when it
    would drop it, or when that cannot be told."""
    try:
        from .rig import joinable
        return bool(joinable(scene, [scene.objects[n] for n in names]))
    except Exception:  # noqa: BLE001 - a note only: never suggest a join that may drop the rig
        return False


def rig_notes(request: str, scene) -> List[str]:
    """Notes for a request about a rig ('keeping its skeleton', 'one static mesh with no skeleton'): a kept rig
    (Scene.rig_of) goes through the transforms and decimate and into a .glb, and unrig makes it static; meshes that
    share one skeleton move together (join them first only when join keeps it: rig.joinable); a mesh that is static
    already has nothing to remove."""
    req = str(request)
    if scene is None or not (_RIG_RE.search(req) or _STATIC_RE.search(req)):
        return []
    objs = list(scene.objects.values())
    kept = [o for o in objs if scene.rig_of(o) is not None]
    static = [o for o in objs if o.rig_counts() is not None and scene.rig_of(o) is None]
    out = []
    if kept:
        o = kept[0]
        c = _counts(*o.rig_counts())
        head = f"{o.name} is rigged" + (f" ({c})" if c else "")
        if _STATIC_RE.search(req):
            out.append(f"{head}. To make it one static mesh with no skeleton or animations: unrig {o.name} (then fit, "
                       f"decimate and export as usual).")
        else:
            out.append(f"{head}: move, rotate, scale, fit, ground, center and decimate keep its skeleton and "
                       f"animations, and export to a .glb writes them. Do the job as asked.")
        groups: Dict[Tuple[Any, Any], List[str]] = {}
        for x in kept:
            rig = scene.rig_of(x) or {}
            groups.setdefault((rig.get("key"), rig.get("inst", 0)), []).append(x.name)
        mates = next((g for g in groups.values() if len(g) > 1), None)
        if mates:                                   # (join them only when join keeps the skeleton)
            out.append(f"{', '.join(mates[:-1])} and {mates[-1]} share one skeleton: fit, scale or move them "
                       f"together ({'all, or join them first' if _joinable(scene, mates) else 'all'}).")
    if static:
        o = static[0]
        nb, na = o.rig_counts()
        what = "skeleton" + (f" ({nb} bone{'s' if nb != 1 else ''})" if nb else "") + \
            (f" and {na} animation{'s' if na != 1 else ''}" if na else "")
        them = "them" if na else "it"
        dropped = o.meta["rig"].get("dropped") if isinstance(o.meta.get("rig"), dict) else None
        if isinstance(dropped, str) and dropped:
            out.append(f"{o.name} is static now: {dropped} dropped its {what}. If the request asks to keep {them}, "
                       f"do the rest and say in your answer that undo brings {them} back.")
        else:
            out.append(f"{o.name} came from a rigged file whose {what} Chimera3D could not keep, so it is a static "
                       f"mesh and there is nothing to remove. If the request asks to keep {them}, do the rest and say "
                       f"so in your answer.")
    return out


def _texture_note(request: str, scene, geo: Sequence[Any]) -> List[str]:
    """A colour replaces an image texture: for a request that keeps a textured mesh's texture (words.keeps_texture,
    as ask reads it) and names a colour or a look, the line that keeps it under the colour; for one that takes the
    texture off and names neither (a look alone keeps it), the line that takes it off."""
    tex = [o for o in geo if o.kind == "mesh" and any(scene.texture_of(scene.materials.get(n)) for n in o.materials)]
    if not tex:
        return []
    from . import words as W
    keeps = W.keeps_texture(str(request))
    off = not keeps and any(w == "off" for w, *_ in W.texture_says(str(request).lower()))
    if not (keeps or off):
        return []
    low = str(request).lower()
    ws = re.findall(r"[a-z]+", low)
    pairs = [f"{a} {b}" for a, b in zip(ws, ws[1:])]
    colour = bool(re.search(r"#[0-9a-f]{3}(?:[0-9a-f]{3})?\b", low)) or \
        any(color_key(w) in NAMED_COLORS for w in ws + pairs)
    look = any(w in W.MATERIAL_WORDS for w in ws + pairs)
    o = tex[0].name
    if off:
        return [] if colour or look else [f"To take {o}'s image texture off: texture {o} none."]
    if not (colour or look):
        return []
    return [f"A colour replaces a texture. To keep {o}'s texture under a new colour: material {o} <look> <colour> "
            f"--keep-texture."]


# 'a top ... 0.05 m thick, whose upper surface is 0.75 m above the floor' (RM6: hydra:1.0 typed --at 0,0,0.75, so the
# upper surface came out at 0.8 m, and put the legs at the top's corners, half a leg outside them).
_SURFACE_RE = re.compile(r"\b(?:upper|top)\s+(?:surface|face|side)\b[^.;]{0,30}?(\d+(?:\.\d+)?)\s*(?:m|metres?|meters?)"
                         r"\s+(?:above|over|off|from)\s+the\s+(?:floor|ground)\b", re.I)
_M = r"(\d+(?:\.\d+)?)\s*(?:m|metres?|meters?)"


def surface_note(request: str, session=None) -> Optional[str]:
    """For 'whose upper surface is H m above the floor': add's --at is a part's bottom centre, so a top T thick goes
    --at 0,0,H-T and the parts from the floor up to it are H-T tall; with the top's length and depth and the legs'
    width, the four corner points (half the top less half a leg); where the legs stand already, H-T tall, the line
    that puts the top on them (several_line: '--onto leg1..leg4'). The top's sizes are its own words where they say
    them (_top_sizes: never the legs' '0.7 m long' said before it). None for any other request."""
    req = str(request)
    m = _SURFACE_RE.search(req)
    if not m:
        return None
    h = float(m.group(1))
    top = _top_sizes(req)                           # (its own: 'a top 1.2 m long, 0.8 m deep and 0.05 m thick')
    t = re.search(_M + r"\s+thick\b", req, re.I)
    thick = top[1][2] if top is not None else float(t.group(1)) if t else None
    if thick is None or not 0 < thick < h:
        return (f"add's --at is a part's bottom centre: a top whose upper surface is {h:g} m above the floor has its "
                f"bottom at {h:g} m less its thickness.")
    low = round(h - thick, 4)
    out = (f"add's --at is a part's bottom centre: the {thick:g} m thick {top[0] if top else 'top'} goes --at "
           f"0,0,{low:g} (its upper surface at {h:g} m), and parts from the floor up to it are {low:g} m tall")
    ln, dp = re.search(_M + r"\s+long\b", req, re.I), re.search(_M + r"\s+(?:deep|wide)\b", req, re.I)
    sides = top[1][:2] if top is not None else (float(ln.group(1)), float(dp.group(1))) if ln and dp else None
    leg = re.search(r"\blegs?\b[^.;]{0,25}?" + _M + r"\s+square|" + _M + r"\s+square\s+legs?\b", req, re.I)
    if sides and leg:
        w = float(leg.group(1) or leg.group(2))
        x, y = round(sides[0] / 2 - w / 2, 4), round(sides[1] / 2 - w / 2, 4)
        if x > 0 and y > 0:                         # (half the top less half a leg: under its corners)
            out += f"; corner legs go --at {x:g},{y:g},0 / {-x:g},{y:g},0 / {x:g},{-y:g},0 / {-x:g},{-y:g},0"
    on = several_line(req, session) if session is not None else None
    if on is not None:                              # (the legs stand there already, as tall as the numbers say)
        out += f"; on the legs there: {on[1]}"
    return out + "."


# ---------------------------------------------------------------- a part on top of several (RM7)
# 'one rail, 0.1 m square, running along the tops of the posts', 'a shelf resting on two brackets', 'a plank across the
# two crates', 'a top on four legs': one part on top of a row or a set of others, which add and move --onto take as a
# group ('--onto post..post_6': on top of all of them, centred over them). hydra:1.0 made the fence's posts with array,
# then a 0.1 m cube for the rail, never sized or placed, and answered that it ran along the tops. The words before the
# placing words name the part: one of _SPAN_PARTS (a rail, a plank, a shelf, a top: never a camera, a light, a banner,
# a verb or an adverb, 'Fly the camera over the crates', 'Spread the light evenly over the boxes'); the holders are a
# word below; a plain 'on' needs their number ('on two brackets', 'on all the posts': never 'a cushion on the stools',
# one on each maybe); 'linking', 'joining' and 'connecting' need 'the tops of' or a placing verb (a pipe connecting two
# boxes runs between them); never a part said to hang, or to go between or under them (a banner across two poles).
_HOLDERS = (r"posts|legs|pillars|columns|brackets|supports|blocks|crates|boxes|barrels|poles|stands|trestles|piers|"
            r"stools|walls|bricks|cubes|stakes|uprights|pedestals")
_ON_SEVERAL_RE = re.compile(r"\b(?P<how>along|across|over|onto|on(?:\s+top\s+of)?|atop|spanning|bridging|joining|"
                            r"linking|connecting)\s+(?:the\s+)?(?P<tops>tops?\s+of\s+)?(?:(?P<q>the|all|both|its|their|"
                            r"two|three|four|five|six|seven|eight|nine|ten|\d+)\s+)?(?:[a-z-]+\s+)?"
                            r"(?P<h>" + _HOLDERS + r")\b", re.I)
_COUNTS = {"two": 2, "both": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
           "ten": 10}
# words between a part's noun and the placing words ('one rail, 0.1 m square, running along'): never the part
_PART_SKIP = {"m", "cm", "mm", "metre", "metres", "meter", "meters", "square", "wide", "thick", "long", "tall", "high",
              "deep", "round", "run", "runs", "running", "lie", "lies", "lying", "lay", "laid", "rest", "rests",
              "resting", "sit", "sits", "sitting", "stand", "stands", "standing", "go", "goes", "going", "span",
              "spans", "placed", "put", "set", "that", "which", "is", "are", "must", "should", "will", "to", "and",
              "one", "a", "an", "the", "of", "with", "its", "each", "about", "single", "flat", "straight", "horizontal",
              "it", "so"}
# the parts that lie along, across or on top of several others (one word, as the request names it)
_SPAN_PARTS = frozenset((
    "rail", "railing", "handrail", "guardrail", "banister", "beam", "crossbeam", "girder", "joist", "lintel", "rafter",
    "plank", "board", "shelf", "top", "tabletop", "worktop", "countertop", "benchtop", "seat", "deck", "bar",
    "crossbar", "slab", "panel", "plate", "sheet", "roof", "pipe", "rod", "pole", "log", "walkway", "platform",
    "bridge", "counter", "ledge", "mantel", "sill", "slat", "tube"))
# a part that hangs, or goes between or under its holders ('Hang a banner across the two poles', 'a chain linking the
# two posts, hanging between them'; never 'between the first post and the last'), in the part's own words: from the
# 'and' before it to the 'and' after its holders ('a rail along the posts and a gate between the posts': the rail)
_HUNG_RE = re.compile(r"\b(?:hang(?:s|ing)?|hung|suspended)\b|\b(?:between|under(?:neath)?|beneath|below)\s+(?:them\b|"
                      r"(?:the\s+)?(?:two|both|all)\b|the\s+(?:" + _HOLDERS + r")\b)", re.I)
_LAY_RE = re.compile(r"\b(?:lay(?:s|ing)?|laid|put(?:s|ting)?|rest(?:s|ing)?|plac(?:e|es|ed|ing)|run(?:s|ning)?|ran|"
                     r"span(?:s|ning)?|sit(?:s|ting)?|set(?:s|ting)?)\b", re.I)
_UNIT = r"(?:m|cm|mm|metres?|meters?)"
# how many holders the request makes: a word number, or a whole number that is no measurement ('six 1.2 m tall posts':
# six, never the 2 of 1.2; '6 posts'), with measurements and up to three words between it and the noun (never another
# number, nor 'of': 'two rows of six posts' is six)
_COUNT_RE = (r"\b(%(n)s|(?<![\d.])\d+(?![.\d])(?!\s*" + _UNIT + r"\b))\s+(?:(?:\d+(?:\.\d+)?\s*" + _UNIT +
             r"|(?!(?:%(n)s|of|or|and)\b)[a-z-]+)\s+){0,3}?%(h)s\b")


def _count_of(request: str, noun: str) -> Optional[int]:
    """How many of noun (a plural) the request makes (_COUNT_RE), None when it says no number or fewer than two."""
    n = re.search(_COUNT_RE % {"n": "|".join(_COUNTS), "h": re.escape(noun)}, str(request), re.I)
    count = (_COUNTS.get(n.group(1).lower()) or int(n.group(1))) if n else None
    return count if count and count >= 2 else None


# The part a request gives an upper surface and its sizes: the noun right before them ('a top 1.2 m long', 'a seat 0.4
# m long'), its long, deep (or wide) and thick read from its own words (up to the legs or the sentence's end: never the
# legs' '0.05 m wide' said before it).
_TOP_WORD_RE = re.compile(r"\b(?:a|an|the|one|its)\s+(?:[a-z-]+\s+){0,2}?(?P<w>[a-z-]+)\s+(?=\d+(?:\.\d+)?\s*"
                          r"(?:m|metres?|meters?)\s+(?:long|wide|deep|thick)\b)", re.I)


def _top_sizes(request: str) -> Optional[Tuple[str, Tuple[float, float, float]]]:
    """(the part's word, (long, deep, thick)) for the part a request gives its sizes before the legs or after them
    ('a top 1.2 m long (along x), 0.8 m deep (along y) and 0.05 m thick', 'four legs, each 0.05 m wide, and a top 1.2 m
    long, 0.8 m deep and 0.05 m thick'), else None."""
    req = str(request)
    for w in _TOP_WORD_RE.finditer(req):
        word = w.group("w").lower()
        if _singular(word) == "leg" or word in _COUNTS or word.endswith("s") and not word.endswith("ss"):
            continue
        rest = req[w.start("w"):]
        stop = re.search(r"\blegs?\b|[;!?]|\.(?=\s|$)", rest, re.I)
        clause = rest[:stop.start()] if stop else rest
        ln = re.search(_M + r"\s+long\b", clause, re.I)
        dp = re.search(_M + r"\s+deep\b", clause, re.I) or re.search(_M + r"\s+wide\b", clause, re.I)
        t = re.search(_M + r"\s+thick\b", clause, re.I)
        if ln and dp and t:
            return word, (float(ln.group(1)), float(dp.group(1)), float(t.group(1)))
    return None


class Several(NamedTuple):
    """A part the request puts on top of several others (on_several): its word and theirs (one, and as typed), how
    many they are (None: not said), and the part's size: cross (depth, height) for one that runs their length (a rail;
    length: the one the request gives it, else their span), or box (x, y, z) for one of its own size (a table's top,
    whose holders' top is at top_z); held: each holder's own sides x, y, z as the request gives them (None: a side not
    said; _held_size)."""
    part: str
    holder: str
    holders: str
    count: Optional[int]
    cross: Optional[Tuple[float, float]] = None
    box: Optional[Tuple[float, float, float]] = None
    top_z: Optional[float] = None
    length: Optional[float] = None
    held: Optional[Tuple[Optional[float], Optional[float], Optional[float]]] = None


def _singular(word: str) -> str:
    w = word.lower()
    return w[:-2] if w.endswith(("xes", "ches", "shes")) else w[:-1] if w.endswith("s") and not w.endswith("ss") else w


def _held_size(request: str, holders: str, part: str, top_z: Optional[float] = None
               ) -> Optional[Tuple[Optional[float], Optional[float], Optional[float]]]:
    """Each holder's sides (x, y, z) in their own words, from where the request counts them ('six posts, each 0.1 m
    square and 1 m tall, standing ...' -> 0.1, 0.1, 1) to the part's word, however it is brought in ('and one rail',
    'and the rail, 0.05 m square', 'then lay the rail': never the part's own size), or the sentence's end; 'from the
    floor up to the top' is the holders' top (top_z: 'four legs, each 0.05 m square, going from the floor up to the top'
    -> 0.05, 0.05, 0.7), so 'to the top' never ends them. Their wide and deep before their square ('1 m tall and 0.2 m
    wide' -> 0.2, -, 1). None when it gives none."""
    req = str(request)
    n = re.search(_COUNT_RE % {"n": "|".join(_COUNTS), "h": re.escape(holders)}, req, re.I)
    if n is None:
        return None
    rest = req[n.end():]                            # (up to the rail, never 'up to the top')
    stop = re.search(r"[;!?]|\.(?=\s|$)|(?<!\bto\sthe\s)(?<!\breach\sthe\s)(?<!\breaches\sthe\s)"
                     r"(?<!\breaching\sthe\s)\b%ss?\b" % re.escape(part), rest, re.I)
    words = rest[:stop.start()] if stop else rest
    sq = re.search(_M + r"\s+square\b", words, re.I)
    wd = re.search(_M + r"\s+(?:wide|across)\b", words, re.I)
    dp = re.search(_M + r"\s+deep\b", words, re.I)
    hi = re.search(_M + r"\s+(?:tall|high)\b", words, re.I)
    x = float(wd.group(1)) if wd else float(sq.group(1)) if sq else None
    y = float(dp.group(1)) if dp else float(sq.group(1)) if sq else None
    z = float(hi.group(1)) if hi else top_z if top_z is not None and re.search(
        r"\b(?:up\s+)?to\s+the\s+top\b|\breach(?:es|ing)?\s+the\s+top\b", words, re.I) else None
    return (x, y, z) if (x, y, z) != (None, None, None) else None


def on_several(request: str) -> Optional[Several]:
    """The part a request lays on top of several others ('one rail, 0.1 m square, running along the tops of the posts'
    -> rail on post, six of them, 0.1 x 0.1 across; 'a top ... whose upper surface is 0.75 m above the floor, and four
    legs' -> top on leg, four, 1.2 x 0.8 x 0.05 with the legs' top at 0.7; 'a seat ...': the seat), else None."""
    req = str(request)
    for m in _ON_SEVERAL_RE.finditer(req):
        holders = m.group("h").lower()
        how = m.group("how").lower()
        if how in ("on", "onto") and not m.group("tops") and \
                str(m.group("q") or "").lower() not in tuple(_COUNTS) + ("all",) and \
                not str(m.group("q") or "").isdigit():
            continue                                # ('a cushion on the stools': one on each, maybe; 'on two brackets')
        head = req[:m.start()]
        cut = max((x.end() for x in re.finditer(r"[;:!?]|\.(?=\s)", head)), default=0)
        words = [(w.group(0).lower(), w.end()) for w in re.finditer(r"[a-z][a-z-]*", head[cut:], re.I)]
        part = next(((w, cut + e) for i, (w, e) in reversed(list(enumerate(words))) if w not in _PART_SKIP and
                     not (i and words[i - 1][0] == "of")), None)          # ('a plank of wood': the plank)
        if part is None or part[0] not in _SPAN_PARTS or _singular(part[0]) == _singular(holders):
            continue                                # (no one part: 'put the lanterns on the crates', 'fly the camera')
        end = re.search(r"[;!?]|\.(?=\s|$)|\band\b", req[m.end():])
        start = max([cut] + [x.end() for x in re.finditer(r"\band\b", req[:part[1] - len(part[0])])])
        if _HUNG_RE.search(req[start:m.end() + (end.start() if end else len(req))]):
            continue                                # (its words hang it, or put it between or under them)
        if how in ("linking", "joining", "connecting") and not m.group("tops") and \
                not _LAY_RE.search(req[cut:m.start()]):
            continue                                # (a pipe connecting two boxes: between them)
        sent = req[part[1]:m.start()]              # (the part's own size: 'one rail, 0.1 m square, running along')
        sq = re.search(_M + r"\s+square\b", sent, re.I)
        hi = re.search(_M + r"\s+(?:thick|high|tall)\b", sent, re.I)
        wd = re.search(_M + r"\s+(?:wide|deep)\b", sent, re.I)
        ln = re.search(_M + r"\s+long\b", sent, re.I)
        cross = (float(sq.group(1)),) * 2 if sq else (float(wd.group(1)), float(hi.group(1))) if hi and wd else None
        return Several(part[0], _singular(holders), holders, _count_of(req, holders), cross,
                       length=float(ln.group(1)) if ln else None, held=_held_size(req, holders, part[0]))
    m = _SURFACE_RE.search(req)
    top = _top_sizes(req) if m and re.search(r"\blegs\b", req, re.I) else None
    if m and top is not None and 0 < top[1][2] < float(m.group(1)):
        top_z = round(float(m.group(1)) - top[1][2], 4)
        return Several(top[0], "leg", "legs", _count_of(req, "legs"), box=top[1], top_z=top_z,
                       held=_held_size(req, "legs", top[0], top_z))
    return None


def _group_word(sc, objs: Sequence[Any]) -> Optional[str]:
    """The word --onto reads as exactly these objects (Scene.pick): a range first..last in scene order ('post..post_6',
    'leg1..leg4'), else a wildcard on their common start ('post*'), else a list ('a,b'); None when none reads so."""
    from .scene import GEOMETRY_KINDS
    want = {o.name for o in objs}
    order = [n for n in sc.objects if n in want]
    stem = os.path.commonprefix([n.lower() for n in order])
    for w in ([f"{order[0]}..{order[-1]}"] if len(order) > 1 else []) + ([stem + "*"] if stem else []) + \
            [",".join(order)]:
        try:
            if {o.name for o in sc.pick(w, GEOMETRY_KINDS)} == want:
                return w
        except Exception:  # noqa: BLE001 - a word that does not read: the next one
            continue
    return None


def _over_all(b, boxes) -> bool:
    """The box b lies over every one of boxes (x and y overlap each): it rests on them all."""
    return all(float(b[0][j]) <= float(x[1][j]) + 1e-3 and float(x[0][j]) <= float(b[1][j]) + 1e-3
               for x in boxes for j in (0, 1))


def several_line(request: str, session, made: Sequence[str] = (),
                 edits: Optional[Dict[Tuple[str, str], List[str]]] = None) -> Optional[Tuple[str, str]]:
    """(what is not done, the line that does it) for a part the request lays on top of several others (on_several),
    once they stand in the scene (as many as the request says; with no number, not after a step that made one of them:
    made), when the part is not on top of them yet: 'add cube rail 2.6,0.1,0.1 --onto post..post_6' (its length their
    span, its other sides the request's), or, made already, 'move rail --onto post..post_6' (with 'size rail ...; '
    first when it does not span them). The part is the object named as it, else one of its own size under another name
    ('railing', 'tabletop': the line moves that one); a mesh of another name on the holders' tops over all of them is
    it, done ('add cube board ... --onto leg1..leg4'). A table's top: only where the legs' top is where the request puts
    it (its upper surface less its thickness), so the line keeps the request's numbers; never while the holders are not
    at the size the request gives them (Several.held: built_wrong says theirs first), and 'size ...; ' first too for a
    part thicker than its cross ('fit rail 2.6 longest' made a 2.6 m cube). With the run's edits, never a line the edit
    limit refuses: a part placed three times gets the offset move that puts it on them ('move rail 0,0,0.15'), if that
    may still run. Else None."""
    spec = on_several(request)
    sc = getattr(session, "scene", None)
    if spec is None or sc is None:
        return None
    try:
        from .ops.transform import num, world_bounds
        geo = [o for o in sc.objects.values() if o.kind == "mesh" and o.visible and o.data is not None]
        holders = [o for o in geo if _named_part(o.name, {spec.holder, spec.holder + "s"}) and
                   not _named_part(o.name, {spec.part})]
        parts = [o for o in geo if _named_part(o.name, {spec.part}) and o not in holders]
        if len(holders) < max(2, spec.count or 0) or len(parts) > 1 or \
                (spec.count is None and any(o.name in made for o in holders)):
            return None
        boxes = [world_bounds(sc, [o]) for o in holders]
        if any(b is None for b in boxes):
            return None
        lo = [min(float(b[0][k]) for b in boxes) for k in range(3)]
        hi = [max(float(b[1][k]) for b in boxes) for k in range(3)]
        mids = [[float(b[0][k] + b[1][k]) / 2 for b in boxes] for k in range(2)]
        k = 0 if hi[0] - lo[0] >= hi[1] - lo[1] else 1          # (the way they run)
        word = _group_word(sc, holders)
        if word is None or (spec.top_z is not None and abs(hi[2] - spec.top_z) > 0.005):
            return None                             # (the legs' top elsewhere: --onto would put the top elsewhere)
        if spec.held is not None and any(w is not None and abs(float(b[1][j] - b[0][j]) - w) > _tol(w)
                                         for b in boxes for j, w in enumerate(spec.held)):
            return None                             # (the posts not at their own size yet: built_wrong says theirs)
        row = _row_of(request) if spec.held is not None and all(w is not None for w in spec.held) else None
        if row is not None and spec.count and _row_off(
                PartSpec(spec.part, spec.part, holders=spec.holder, count=spec.count),
                PartSpec(spec.holder, spec.holders, box=spec.held), row, sc, geo, False) is not None:
            return None                             # (the posts not in their row yet: placed_off says where first)
        reach = max(mids[k]) - min(mids[k]) - 0.01  # (a part shorter than this does not reach the first and the last)
        if not parts:                               # (named another way: 'railing', 'tabletop', 'board')
            others = [(o, world_bounds(sc, [o])) for o in geo if o not in holders]
            others = [(o, b) for o, b in others if b is not None]
            if any(abs(float(b[0][2]) - hi[2]) <= 0.01 and _over_all(b, boxes) for _, b in others):
                return None                         # (something of another name is on top of all of them)
            sides = lambda b: sorted(float(v) for v in b[1] - b[0])      # noqa: E731
            sized = [o for o, b in others if (
                all(abs(x - y) <= 0.01 for x, y in zip(sides(b), sorted(spec.box))) if spec.box is not None else
                spec.cross is not None and all(abs(x - y) <= 0.01 for x, y in zip(sides(b)[:2], sorted(spec.cross)))
                and sides(b)[2] >= (spec.length - 0.01 if spec.length else reach))]
            if len(sized) > 1:
                return None                         # (which one: not ours to guess)
            parts = sized
        span = round(hi[k] - lo[k], 4)
        spread = [j for j in (0, 1) if hi[j] - lo[j] > max(float(b[1][j] - b[0][j]) for b in boxes) + 1e-6] or [k]
        where = ", ".join(f"{'xy'[j]} {num(lo[j])}..{num(hi[j])}" for j in spread)      # (as add and move say it)
        what = (f"the {spec.part} goes on top of {word} ({len(holders)} objects, {where}"
                + (f", {num(span)} m long" if spec.box is None else "") + ")")
        if not parts:
            if spec.box is not None:
                return what, f"add cube {spec.part} {','.join(_num_text(round(v, 4)) for v in spec.box)} --onto {word}"
            if spec.cross is None:
                return None                         # (no size to give it: the line would not be whole)
            d, h = spec.cross
            ln = spec.length or span
            sides3 = (ln, d, h) if k == 0 else (d, ln, h)
            return what, f"add cube {spec.part} {','.join(_num_text(round(v, 4)) for v in sides3)} --onto {word}"
        o = parts[0]
        b = world_bounds(sc, [o])
        if b is None:
            return None
        on = abs(float(b[0][2]) - hi[2]) <= 0.01
        if spec.box is not None:                    # (a top of its own size: on them is its height)
            if on:
                return None
            size = ""
        else:
            cross = sorted(float(b[1][j] - b[0][j]) for j in (1 - k, 2))     # (its sides across the run: 0.1 x 0.1)
            thin = spec.cross is None or all(abs(x - y) <= _tol(y) for x, y in zip(cross, sorted(spec.cross)))
            if on and _over_all(b, boxes) and thin:
                return None
            size = ""
            if (spec.length is None and float(b[1][k] - b[0][k]) < reach) or not thin:
                d, h = spec.cross or (float(min(b[1][0] - b[0][0], b[1][1] - b[0][1])), float(b[1][2] - b[0][2]))
                ln = spec.length or span            # (too short, the other way, or too thick: its length first)
                sides3 = (ln, d, h) if k == 0 else (d, ln, h)
                size = f"size {o.name} {','.join(_num_text(round(v, 4)) for v in sides3)}"
        line = f"move {o.name} --onto {word}"
        if edits is not None:                       # (a line the edit limit would refuse is no line to offer)
            if size and _refused_by_limit(size, session, edits):
                return None
            if _refused_by_limit(line, session, edits):
                if size:
                    return None                     # (where the size leaves it is the size's to say)
                off = ",".join(_num_text(round(v, 4)) for v in (
                    (lo[0] + hi[0] - float(b[0][0] + b[1][0])) / 2, (lo[1] + hi[1] - float(b[0][1] + b[1][1])) / 2,
                    hi[2] - float(b[0][2])))
                line = f"move {o.name} {off}"       # (the offset that puts it there: offsets count apart)
                if _refused_by_limit(line, session, edits):
                    return None
        return what, (f"{size}; {line}" if size else line)
    except Exception:  # noqa: BLE001 - a hint only
        return None


def _refused_by_limit(line: str, session, edits: Dict[Tuple[str, str], List[str]]) -> bool:
    """The loop's edit limit would not run this line now (edit_count against edit_limit, as the loop checks it: for a
    group, each of its objects too)."""
    ekey = edit_key(line, session)
    return ekey is not None and _limit_key(line, session, ekey, edits) is not None


def _member_keys(session, ekey: Optional[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """For a change to a group of objects ('size post1..post6 0.1,0.1,1', 'move post* 0,0,1': groups run in an object
    slot as 'all' does): the key of each of its objects, so a line on one of them later counts the group's change too
    and the group's line counts theirs; [] for one object or 'all'."""
    if ekey is None or not ekey[1] or ekey[1] in ("all", "*", "everything"):
        return []
    try:
        from .scene import GEOMETRY_KINDS
        sc = session.scene
        if not sc.is_group(ekey[1]):
            return []
        return [(ekey[0], o.name) for o in sc.select(ekey[1], GEOMETRY_KINDS)]
    except Exception:  # noqa: BLE001 - a guard only: the word's own key
        return []


def _limit_key(line: str, session, ekey: Tuple[str, str], edits: Dict[Tuple[str, str], List[str]]
               ) -> Optional[Tuple[str, str]]:
    """The key whose changes reach the edit limit for this line: its own, or for a group one of its objects'; None."""
    for k in [ekey] + _member_keys(session, ekey):
        if edits.get(k) and edit_count(line, k, edits) >= edit_limit(line, session, k):
            return k
    return None


# ---------------------------------------------------------------- parts built at another size or colour (RS2, RS3)
# qwen3.5:2b made the fence's posts 0.1 m cubes ('add cube post1 0.1') and its rail a 2.6 m cube ('fit rail 2.6
# longest'), the snowman's spheres red for 'three white spheres', the table's legs 0.75 m tall for 'from the floor up to
# the top' (0.7 m), and ran 'fit table-top 0.75 height' for the top's upper surface (18 x 12 x 0.75 m). What a build
# names for a kind of part, from the readers there are: on_several's part and its holders with their own sizes (the rail
# and the posts, the top and the legs), spheres with their radii, and a colour said right before a part's word as
# _look_lacks reads colours ('three white spheres', 'an orange cone').
_RADII_RE = re.compile(r"\bradi(?:us|i|uses)\s+(?:of\s+)?((?:\d+(?:\.\d+)?\s*(?:mm|cm|m|metres?|meters?)?"
                       r"(?:\s*,\s*and\s+|\s*,\s*|\s+and\s+)?)+)", re.I)
_RANK_WORDS = {"bottom": 0, "base": 0, "lower": 0, "lowest": 0, "middle": 1, "mid": 1, "top": -1, "head": -1,
               "upper": -1, "highest": -1}


class PartSpec(NamedTuple):
    """A kind of part a build request names the size or colour of (parts_named): its word (one, and as said), add's
    shape when its parts are told by their shape (spheres, a cone), else they are told by a word of their names (post1,
    leg-1, table-top, rail); its sides x, y, z (None: a side not said); for a part laid along holders their word, its
    cross (depth, height) and length (None: their span); the sizes across of several made bottom up (spheres with their
    radii); a colour name; the height of its upper surface over the floor (a table's top). (count: how many holders
    the request makes.)"""
    word: str
    said: str
    shape: Optional[str] = None
    box: Optional[Tuple[Optional[float], Optional[float], Optional[float]]] = None
    holders: Optional[str] = None
    count: Optional[int] = None
    cross: Optional[Tuple[float, float]] = None
    length: Optional[float] = None
    across: Tuple[float, ...] = ()
    colour: Optional[str] = None
    surface: Optional[float] = None


def _radii(request: str) -> List[Tuple[str, Tuple[float, ...]]]:
    """(the spheres' word as said, their sizes across bottom up) for radii a request gives spheres ('three white spheres
    ..., with radii 0.5 m, 0.35 m and 0.25 m from the bottom up' -> spheres, (1, 0.7, 0.5); 'a red sphere with a radius
    of 0.3 m' -> sphere, (0.6,)): the last part word before them in their sentence, never one named as a place
    ('stacked on the floor')."""
    req = str(request)
    out = []
    for m in _RADII_RE.finditer(req):
        nums = [_metres(a, b or "m") for a, b in re.findall(r"(\d+(?:\.\d+)?)\s*(mm|cm|m|metres?|meters?)?",
                                                             m.group(1))]
        head = req[:m.start()]
        cut = max((x.end() for x in re.finditer(r"[;!?]|\.(?=\s)", head)), default=0)
        clause = head[cut:]
        word = next((w.group(0) for w in reversed(list(re.finditer(r"[a-z]+", clause.lower())))
                     if (_PART_KINDS.get(w.group(0)) or _PART_KINDS.get(_singular(w.group(0)))) and
                     not _PLACE_BEFORE_RE.search(clause[max(0, w.start() - 20):w.start()])), None)
        if word is None or (_PART_KINDS.get(word) or _PART_KINDS.get(_singular(word))) != "sphere" or not nums:
            continue
        sizes = tuple(round(2 * v, 4) for v in nums)
        if re.match(r"[\s,]*(?:from\s+)?(?:the\s+)?top\s+(?:down|to\s+(?:the\s+)?bottom)\b", req[m.end():], re.I):
            sizes = sizes[::-1]
        out.append((word, sizes))
    return out


def parts_named(request: str) -> List[PartSpec]:
    """The kinds of part a build request names sizes or colours for (PartSpec): on_several's part (a rail's cross, a
    top's box and upper surface) and its holders (their own sides: Several.held), spheres with their radii (_radii), and
    one colour per shape said right before its word (_colour_words; never two colours for one shape, nor a gradient)."""
    req = str(request)
    out: List[PartSpec] = []
    spec = on_several(req)
    if spec is not None:
        m = _SURFACE_RE.search(req)
        if spec.box is not None or spec.cross is not None:
            out.append(PartSpec(spec.part, spec.part, box=spec.box, holders=spec.holder, count=spec.count,
                                cross=spec.cross if spec.box is None else None, length=spec.length,
                                surface=float(m.group(1)) if m and spec.box is not None else None))
        if spec.held is not None:
            out.append(PartSpec(spec.holder, spec.holders, box=spec.held))
    shapes: Dict[str, PartSpec] = {}
    for word, sizes in _radii(req):
        shapes.setdefault("sphere", PartSpec(_singular(word), word, shape="sphere", across=sizes))
    said: Dict[str, List[Tuple[str, str]]] = {}
    if not _GRADIENT_RE.search(req):
        for key, _w, _start, end in _colour_words(req):
            for w in re.findall(r"[a-z]+", req.lower()[end:end + 30])[:2]:
                shape = _PART_KINDS.get(w) or _PART_KINDS.get(_singular(w))
                if shape:
                    said.setdefault(shape, []).append((key, w))
                    break
    for shape, hits in said.items():
        keys = {k for k, _ in hits}
        if len(keys) == 1:                          # (never 'a red box and a blue box': which is which)
            sp = shapes.get(shape) or PartSpec(_singular(hits[0][1]), hits[0][1], shape=shape)
            shapes[shape] = sp._replace(colour=keys.pop())
    return out + list(shapes.values())


def _parts_of(spec: PartSpec, specs: Sequence[PartSpec], geo: Sequence[Any], made: Optional[set] = None) -> List[Any]:
    """The scene's parts of a kind: by add's shape (an ico ball is a sphere), of those this run made (made: their names,
    _run_made; None: every one: a crate the scene had is no box of 'Put a blue box on the crate'), else by a word of
    their names (post1, leg-1, table-top), never one that names another kind of the request too."""
    if spec.shape:
        same = {"sphere": ("sphere", "ico"), "plane": ("plane", "grid")}.get(spec.shape, (spec.shape,))
        return [o for o in geo if _kind_of(o) in same and (made is None or o.name in made)]
    others = {s.word for s in specs if s is not spec and not s.shape}
    return [o for o in geo if _named_part(o.name, {spec.word, spec.said}) and not _named_part(o.name, others)]


def _run_made(steps: Sequence["Step"]) -> set:
    """The names of the visible geometry the run's steps made (Step.made of the steps that ran)."""
    return {n for s in steps if _ran(s) for n in s.made}


def _tol(v: float) -> float:
    """How far a side may be off the size the request names (1 cm, or 3% of it)."""
    return max(0.01, 0.03 * abs(float(v)))


def _ranks(parts: Sequence[Any], across: Sequence[float]) -> Tuple[Optional[Dict[str, int]], bool]:
    """(each sphere's place from the bottom up, told by name): by the word of its name (bottom, base, middle, top, head
    ...) when every one has one, else the order they were made; None for more spheres than sizes."""
    n = len(across)
    if not parts or len(parts) > n:
        return None, False
    by_name = {}
    for o in parts:
        hit = [r for w, r in _RANK_WORDS.items() if w in re.findall(r"[a-z]+", o.name.lower()) and (r != 1 or n == 3)]
        if len(hit) == 1:
            by_name[o.name] = hit[0] % n
    if len(by_name) == len(parts) and len(set(by_name.values())) == len(parts):
        return by_name, True
    return {o.name: i for i, o in enumerate(parts)}, False


def _named_sides(spec: PartSpec, o, sc, geo: Sequence[Any], specs: Sequence[PartSpec], made: Optional[set] = None
                 ) -> Optional[List[Optional[float]]]:
    """The sides x, y, z the request names for part o of this kind, the scene as it is (None: a side not said; None: no
    size): its box; a part laid along its holders, its length along their row (their span when as many stand as the
    request counts, or the length it gives: _laid_run) and its cross; a sphere's size across for its place (_ranks, of
    the spheres this run made: made)."""
    if spec.box is not None:
        return list(spec.box)
    if spec.across:
        ranks, _ = _ranks(_parts_of(spec, specs, geo, made), spec.across)
        if ranks is None or o.name not in ranks:
            return None
        a = spec.across[ranks[o.name]]
        return [a, a, a]
    if spec.cross is None:
        return None
    k, run, _ = _laid_run(spec, o, sc, geo)
    d, h = spec.cross
    return [run, d, h] if k == 0 else [d, run, h]


def _laid_run(spec: PartSpec, o, sc, geo: Sequence[Any]) -> Tuple[int, Optional[float], Optional[float]]:
    """For part o laid along its holders (spec.cross): (the axis it runs along, the run the request names: the length
    it gives, else the holders' span once as many stand as it counts; reach: with no length given, the shortest run that
    still reaches the first and the last of them, centre to centre less 1 cm, as several_line reads it: a rail 'from
    the first post to the last' is any run from reach up to their span). None while not known."""
    from .ops.transform import world_bounds
    b = world_bounds(sc, [o])
    holders = [x for x in geo if _named_part(x.name, {spec.holders or "", (spec.holders or "") + "s"}) and
               not _named_part(x.name, {spec.word})]
    boxes = [bb for bb in (world_bounds(sc, [x]) for x in holders) if bb is not None]
    run, reach = spec.length, None
    if len(boxes) >= 2:                             # (the way they run, and their span once they all stand)
        lo = [min(float(bb[0][j]) for bb in boxes) for j in range(2)]
        hi = [max(float(bb[1][j]) for bb in boxes) for j in range(2)]
        k = 0 if hi[0] - lo[0] >= hi[1] - lo[1] else 1
        if run is None and len(boxes) >= (spec.count or 2):
            run = round(hi[k] - lo[k], 4)
            mids = [float(bb[0][k] + bb[1][k]) / 2 for bb in boxes]
            reach = max(mids) - min(mids) - 0.01
    else:
        k = 0 if b is None or float(b[1][0] - b[0][0]) >= float(b[1][1] - b[0][1]) else 1
    return k, run, reach


def _sides_off(d: Sequence[float], want: Sequence[Optional[float]], reach: Optional[Tuple[int, float]] = None
               ) -> List[int]:
    """The sides of d (x, y, z) off the ones the request names (want; None: not said): more than _tol off, or for the
    run of a part laid along its holders with no length given (reach: its axis and the shortest run that reaches them,
    _laid_run) shorter than that or longer than their span (want)."""
    out = []
    for i, w in enumerate(want):
        if w is None:
            continue
        if reach is not None and i == reach[0]:
            if not reach[1] <= d[i] <= w + _tol(w):
                out.append(i)
        elif abs(d[i] - w) > _tol(w):
            out.append(i)
    return out


def _reach_of(spec: PartSpec, o, sc, geo: Sequence[Any]) -> Optional[Tuple[int, float]]:
    """(the run's axis, the shortest run that reaches the holders) for a part laid along them with no length given
    once they all stand (_laid_run), else None."""
    if spec.cross is None or spec.length is not None:
        return None
    k, _, reach = _laid_run(spec, o, sc, geo)
    return None if reach is None else (k, reach)


def _sides_text(sides: Sequence[Optional[float]]) -> str:
    """'0.1x0.1x1' (a side not said: '-')."""
    from .ops.transform import num
    return "x".join("-" if v is None else num(v) for v in sides)


def _request_says(spec: PartSpec, want: Sequence[Optional[float]], rank: Optional[int] = None) -> str:
    """What the request names for a part: "the request's posts are 0.1x0.1x1 m", "the request's rail is 0.1 m square"
    (its length not known yet; with none given, once its holders stand: "... and runs from the first post to the
    last", never their span as a number it does not give), "the request's bottom sphere has radius 0.5 m" (rank: its
    place from the bottom)."""
    be = "are" if spec.said.endswith("s") else "is"
    if spec.across:
        n = len(spec.across)
        where = [""] if n == 1 else ["bottom ", "top "] if n == 2 else ["bottom ", "middle ", "top "] if n == 3 else \
            [f"number {i + 1} " for i in range(n)]
        return f"the request's {where[rank or 0]}{spec.word} has radius {float(want[0]) / 2:g} m"
    if spec.cross is not None and (None in want or spec.length is None):
        d, h = spec.cross
        return f"the request's {spec.said} {be} " + (f"{d:g} m square" if d == h else f"{d:g}x{h:g} m across") + \
            ("" if None in want else f" and {_runs(spec)}")
    return f"the request's {spec.said} {be} {_sides_text(want)} m"


def _runs(spec: PartSpec) -> str:
    """'runs from the first post to the last': the run of a part laid along its holders when the request gives it no
    length."""
    return f"run{'' if spec.said.endswith('s') else 's'} from the first {spec.holders} to the last"


def _size_cmd_line(names: Sequence[str], sides: Sequence[Optional[float]], word: Optional[str] = None) -> str:
    """'size post1 0.1,0.1,1', for several parts one line for the group (word: 'post1..post6', 'all'), else a line each;
    '-' keeps a side the request does not say."""
    tail = ",".join("-" if v is None else _num_text(round(float(v), 4)) for v in sides)
    return f"size {word} {tail}" if word else "; ".join(f"size {n} {tail}" for n in names)


def _group_of(sc, names: Sequence[str], geo: Sequence[Any]) -> Optional[str]:
    """The one word for these parts in a line: the name of one, else the word --onto reads as exactly them (_group_word:
    'post1..post6', 'post*', 'a,b'), which size, fit, scale, color, material, move, ground and delete read as 'all' of
    them (never 'all' itself: a line read later, once other parts are made, would take those too); None when none
    reads so."""
    if len(names) == 1:
        return names[0]
    return _group_word(sc, [sc.objects[n] for n in names])


def _sides_after(cmd: str, kw: Dict[str, Any], sc, o, d: Sequence[float]) -> Optional[List[float]]:
    """The world sides a fit, scale or size line would give one object (d: its sides now); None when that is not plain
    (a scale along a turned object's own axes, size's other forms)."""
    from .ops import transform as T
    try:
        if cmd == "fit":
            axis = str(kw.get("axis") or "longest").lower()
            i = list(d).index(max(d)) if axis == "longest" else {"width": 0, "x": 0, "depth": 1, "y": 1,
                                                                   "height": 2, "z": 2}[axis]
            v = float(R.number(str(kw.get("size")), "float"))
            return [x * v / d[i] for x in d] if d[i] > 1e-9 and v > 0 else None
        if cmd == "scale":
            if kw.get("local") and any(abs(float(r)) > 1e-6 for r in o.rotation):
                return None
            f, _ = T.parse_factor_ex(str(kw.get("factor")))
            return [x * abs(float(v)) for x, v in zip(d, f)]
        flags = [f"{k} {kw[k]}" for k in ("x", "y", "z", "width", "depth", "height", "radius", "diameter")
                 if kw.get(k) not in (None, "")]
        text = " ".join(flags + ([str(kw["dims"])] if kw.get("dims") not in (None, "") else []))
        if not text:
            return None
        if T.has_side_word(text):
            text = T._side_word_text(sc, o, text)
        form, vals = T.parse_dims(text, o.name)
        if form in ("xyz", "axes") and len(vals) >= 3 and all(v is None or v > 0 for v in vals[:3]):
            return [float(v) if v is not None else float(d[i]) for i, v in enumerate(vals[:3])]
        if form == "longest" and vals and vals[0] and max(d) > 1e-9:
            return [x * float(vals[0]) / max(d) for x in d]
    except Exception:  # noqa: BLE001 - a guard only: the command says what it reads
        return None
    return None


def named_size_gate(line: str, session, request: str, made: Optional[set] = None) -> Optional[str]:
    """'not run: ...' for a fit, scale or size on one part of a kind the request names the size of (parts_named), in a
    build, that would take a side it has as named off it (RS2: qwen3.5:2b's 'fit table-top 0.75 height' made the 1.2 x
    0.8 x 0.05 m top 18 x 12 x 0.75 m), with the line the request means: its named sides, when it does not have them all
    yet ('fit post1 1 height' on a 0.1 m cube: size post1 0.1,0.1,1; 'fit rail 2.6 longest' on a 0.1 m cube: size rail
    2.6,0.1,0.1; a sphere: size <it> radius r), else, when the line's number is the height the request gives its upper
    surface, the move that puts it there (onto its holders standing there: several_line; else move <part> --to x,y,z,
    its centre over theirs). A line that takes no side it has as named off it runs (a part not at them yet may be on its
    way: 'scale rail 10,1,1'; a rail with no length given may run anywhere from the first post's centre to the last's
    up to their span: _sides_off), and a sphere's only when its place from the bottom is told by its name (or it is
    one). Parts told by their shape are the ones this run made (made, _run_made; None: every one)."""
    got = _parsed(line, session.scene)
    if got is None or got[0].name not in SIZE_CMDS:
        return None
    specs = parts_named(request)
    word = str(got[1].get("obj") or "")
    if not specs or not word or word.lower() in ("all", "*", "everything"):
        return None
    from .ops.transform import world_bounds
    sc = session.scene
    try:
        if sc.is_group(word):
            return _group_size_gate(got[0].name, got[1], word, session, request, specs, made)
        o = sc.get(word)
        geo = [x for x in sc.objects.values() if x.kind == "mesh" and x.visible and x.data is not None]
        spec = next((s for s in specs if any(x is o for x in _parts_of(s, specs, geo, made))), None)
        if spec is not None and spec.across and len(spec.across) > 1 and \
                not _ranks(_parts_of(spec, specs, geo, made), spec.across)[1]:
            return None                             # (which sphere is which, told by the order made: never refused)
        want = _named_sides(spec, o, sc, geo, specs, made) if spec is not None else None
        b = world_bounds(sc, [o])
        if want is None or b is None:
            return None
        d = [float(v) for v in (b[1] - b[0])]
        new = _sides_after(got[0].name, got[1], sc, o, d)
        reach = _reach_of(spec, o, sc, geo)
        if new is None or not set(_sides_off(new, want, reach)) - set(_sides_off(d, want, reach)):
            return None
        full = [w if w is not None else new[i] for i, w in enumerate(want)]
        rank = _ranks(_parts_of(spec, specs, geo, made), spec.across)[0] if spec.across else None
        head = (f"not run: {got[0].name} would make {o.name} {_sides_text([round(v, 3) for v in new])} m, and "
                f"{_request_says(spec, want, (rank or {}).get(o.name))}")
        if _sides_off(d, full, reach):
            return f"{head}: " + (f"size {o.name} radius {full[0] / 2:g}" if spec.across else
                                  _size_cmd_line([o.name], full))
        nums = [float(x) for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", " ".join(str(v) for v in got[1].values()))]
        if spec.surface is not None and any(abs(v - spec.surface) <= _tol(spec.surface) for v in nums + new):
            return (f"{head}, as {o.name} is now. Its upper surface {spec.surface:g} m above the floor: "
                    f"{_surface_move(spec, o, sc, geo, request, session, d)}")
        return f"{head}, as {o.name} is now."
    except Exception:  # noqa: BLE001 - a guard only: when in doubt, it runs
        return None


def _group_size_gate(cmd: str, kw: Dict[str, Any], word: str, session, request: str, specs: Sequence[PartSpec],
                     made: Optional[set] = None) -> Optional[str]:
    """named_size_gate for a group ('scale post1..post6 10': fit and scale resize a group as one, size sets each part):
    'not run: ...' with the line for the group at the sides the request names, when the line would take a side one of
    its parts has as named off it; None when it takes none (or the group is no one kind of part the request sizes)."""
    from .ops.transform import world_bounds
    from .scene import GEOMETRY_KINDS
    sc = session.scene
    objs = sc.select(word, GEOMETRY_KINDS)
    geo = [x for x in sc.objects.values() if x.kind == "mesh" and x.visible and x.data is not None]
    kinds = {next((s.word for s in specs if any(x is o for x in _parts_of(s, specs, geo, made))), None) for o in objs}
    spec = next((s for s in specs if s.word in kinds), None)
    if spec is None or len(kinds) != 1 or spec.across or spec.cross is not None:
        return None                                 # (several kinds, or a kind told by its place or its holders)
    gb = world_bounds(sc, objs)
    if gb is None:
        return None
    gd = [float(v) for v in (gb[1] - gb[0])]
    group_new = _sides_after(cmd, kw, sc, objs[0], gd) if cmd in ("fit", "scale") else None
    broke, full = [], None
    for o in objs:
        want = _named_sides(spec, o, sc, geo, specs, made)
        b = world_bounds(sc, [o])
        if want is None or b is None:
            return None
        d = [float(v) for v in (b[1] - b[0])]
        if cmd in ("fit", "scale"):                 # (as one: each part by the group's ratio)
            if group_new is None:
                return None
            new = [d[j] * group_new[j] / gd[j] if gd[j] > 1e-9 else d[j] for j in range(3)]
        else:
            new = _sides_after(cmd, kw, sc, o, d)
            if new is None:
                return None
        if set(_sides_off(new, want)) - set(_sides_off(d, want)):
            broke.append(o.name)
            full = [w if w is not None else new[i] for i, w in enumerate(want)]
    if not broke:
        return None
    return (f"not run: {cmd} would take {_who(sc, broke)} off the size the request gives its {spec.said} "
            f"({_sides_text(full)} m): {_size_cmd_line([o.name for o in objs], full, word)}")


def _surface_move(spec: PartSpec, o, sc, geo: Sequence[Any], request: str, session, d: Sequence[float]) -> str:
    """The move that puts a part's upper surface where the request says (spec.surface): onto its holders where they
    stand right (several_line's line), else its centre over theirs (or where it is) at that height less half of its
    thickness: 'move table-top --to 0.6,0.4,0.725'."""
    from .ops.transform import world_bounds
    on = several_line(request, session)
    if on is not None and re.fullmatch(r"move %s --onto \S+" % re.escape(o.name), on[1]):
        return on[1]
    holders = [x for x in geo if _named_part(x.name, {spec.holders or "", (spec.holders or "") + "s"}) and
               not _named_part(x.name, {spec.word})]
    boxes = [bb for bb in (world_bounds(sc, [x]) for x in holders) if bb is not None]
    if len(boxes) < max(2, spec.count or 0):
        boxes = [world_bounds(sc, [o])]
    mid = [(min(float(bb[0][j]) for bb in boxes) + max(float(bb[1][j]) for bb in boxes)) / 2 for j in (0, 1)]
    thick = spec.box[2] if spec.box is not None and spec.box[2] else d[2]
    at = ",".join(_num_text(round(v, 4)) for v in (mid[0], mid[1], float(spec.surface) - thick / 2))
    return f"move {o.name} --to {at}"


def _off_sides(d: Sequence[float], want: Sequence[Optional[float]], spec: PartSpec, off: Sequence[int],
               run_k: Optional[int] = None, free: bool = False) -> Tuple[str, str]:
    """(the sides a part has, what the request names) for those that are off (off: _sides_off): ('0.75 m tall', 'are
    0.7 m tall'); for a part laid along its holders (run_k: the axis it runs along) ('0.1 m long', 'is 2.6 m long')
    with the length the request gives, or with none given (free) ('1 m long', 'runs from the first post to the last'):
    never a number it does not give; all three: ('0.1x0.1x0.1 m', 'are 0.1x0.1x1 m')."""
    from .ops.transform import num
    be = "are" if spec.said.endswith("s") else "is"
    runs = free and run_k in off
    if len(off) == 3:
        now = f"{_sides_text([round(v, 3) for v in d])} m"
        if not runs:
            return now, f"{be} {_sides_text(want)} m"
        dd, hh = spec.cross
        return now, f"{be} " + (f"{dd:g} m square" if dd == hh else f"{dd:g}x{hh:g} m across") + f" and {_runs(spec)}"
    words = ["wide", "deep", "tall"]
    if run_k is not None:
        words[run_k] = "long"
    sized = " and ".join(f"{num(want[i])} m {words[i]}" for i in off if not (runs and i == run_k))
    return (" and ".join(f"{num(d[i])} m {words[i]}" for i in off),
            " and ".join(x for x in (f"{be} {sized}" if sized else "", _runs(spec) if runs else "") if x))


def _sized_part(specs: Sequence[PartSpec], session, name: str, made: Optional[set] = None) -> bool:
    """The object is a part of a kind the build request names a size for (parts_named: a box, a run along holders or
    radii), whose size built_wrong says (made: _parts_of)."""
    try:
        geo = [o for o in session.scene.objects.values() if o.kind == "mesh" and o.visible and o.data is not None]
        return any((s.box is not None or s.cross is not None or bool(s.across)) and
                   any(o.name == name for o in _parts_of(s, specs, geo, made)) for s in specs)
    except Exception:  # noqa: BLE001 - facts only: as before
        return False


def _part_looks(session) -> Dict[str, Tuple[Any, Any]]:
    """Each visible mesh -> its world sides and the colours it shows (the loop tells the parts a reply made, resized or
    painted by them: built_wrong)."""
    from .ops.transform import world_bounds
    out: Dict[str, Tuple[Any, Any]] = {}
    try:
        sc = session.scene
        for o in sc.objects.values():
            if o.kind == "mesh" and o.visible and o.data is not None:
                b = world_bounds(sc, [o])
                out[o.name] = (None if b is None else tuple(round(float(v), 4) for v in (b[1] - b[0])),
                               tuple(_srgb_of(sc, o)))
    except Exception:  # noqa: BLE001 - facts only
        return {}
    return out


def _who(sc, names: Sequence[str]) -> str:
    """Parts named in a fact: 'post1', 'leg-1 and leg-2', 'post1..post6' (more: the range or list that reads as
    them)."""
    if len(names) <= 2:
        return _and(names)
    return _group_word(sc, [sc.objects[n] for n in names]) or _and(names)


def _across(sc, o) -> float:
    """A part's longest side (a sphere's size across)."""
    from .ops.transform import world_bounds
    b = world_bounds(sc, [o])
    return float((b[1] - b[0]).max()) if b is not None else 0.0


def built_wrong(request: str, session, touched: Sequence[str], specs: Optional[Sequence[PartSpec]] = None,
                skip: Sequence[str] = (), answer: Optional[str] = None, made: Optional[set] = None
                ) -> List[Tuple[str, str]]:
    """(what is off, the line that sets it) for each kind of part a reply made or changed (touched) whose size or colour
    is not the one the request names for its kind (parts_named; RS3: qwen3.5:2b made the fence's posts 0.1 m cubes, the
    snowman's spheres red for 'three white spheres'): the parts of that kind that are off, one line for the group ('size
    post1..post6 0.1,0.1,1', 'color snowman_bottom..snowman_top white'), a line each for spheres of their own
    radii ('size snowman_bottom radius 0.5'; spheres made in another order, of the sizes asked, are not off); the
    holders first (posts off their size are said when the rail on them is made, and the rail's own once they are
    right); at most two. A rail with no length given is off only when it does not reach from the first post to the
    last or runs past their span (_sides_off). Never a kind the request gives no size or colour, a part told by its
    shape this run did not make (made, _run_made: the crate 'a blue box on the crate' names), nor a part in skip (the
    rail several_line places now); with an answer (lacking), only kinds it names, or the thing the build makes ('The
    fence is built')."""
    from .ops.transform import world_bounds
    specs = parts_named(request) if specs is None else specs
    sc = getattr(session, "scene", None)
    if not specs or sc is None or not touched:
        return []
    out: List[Tuple[str, str]] = []
    try:
        geo = [o for o in sc.objects.values() if o.kind == "mesh" and o.visible and o.data is not None]
        held = [s for s in specs if any(x.holders == s.word for x in specs)]      # (the posts before the rail on them)
        held_off = set()
        for spec in held + [s for s in specs if s not in held]:
            if spec.holders in held_off:
                continue                            # (the rail once its posts are right: they come first)
            if answer is not None and not re.search(r"\b(?:%s)(?:s|es)?\b" % "|".join(
                    re.escape(w) for w in [spec.word, spec.said, build_subject(request) or spec.word]), answer, re.I):
                continue
            parts = [o for o in _parts_of(spec, specs, geo, made) if o.name not in skip]
            riders = [o.name for x in specs if x.holders == spec.word for o in _parts_of(x, specs, geo, made)]
            if not any(o.name in touched for o in parts) and not any(n in touched for n in riders):
                continue
            be = "are" if spec.said.endswith("s") else "is"
            off: List[Tuple[Any, List[float], List[Optional[float]], str]] = []
            for o in parts:
                want = _named_sides(spec, o, sc, geo, specs, made)
                b = world_bounds(sc, [o])
                if want is None or b is None or (spec.cross is not None and None in want):
                    continue                        # (a rail before its posts stand: which way it runs, and how far)
                d = [float(v) for v in (b[1] - b[0])]
                reach = _reach_of(spec, o, sc, geo)
                bad = _sides_off(d, want, reach)
                if bad:
                    run_k = _laid_run(spec, o, sc, geo)[0] if spec.cross is not None else None
                    off.append((o, d, want, _off_sides(d, want, spec, bad, run_k, reach is not None)))
            if off and spec.across:                 # (spheres: each its own radius, by its place from the bottom)
                every = _parts_of(spec, specs, geo, made)
                ranks, named = _ranks(every, spec.across)
                rest = list(spec.across)
                fits = True
                for h in (_across(sc, o) for o in every):
                    r = next((r for r in rest if abs(h - r) <= _tol(r)), None)
                    if r is None:
                        fits = False
                        break
                    rest.remove(r)
                if ranks is not None and (named or not fits):
                    out.append(("; ".join(f"{o.name} is {_num_text(round(max(d), 2))} m across now; "
                                          f"{_request_says(spec, w, ranks[o.name])}" for o, d, w, _ in off),
                                "; ".join(f"size {o.name} radius {w[0] / 2:g}" for o, _, w, _ in off)))
            elif off:
                held_off.add(spec.word)
                same = all(_sides_text(w) == _sides_text(off[0][2]) for _, _, w, _ in off)
                names = [o.name for o, _, _, _ in off]
                word = _group_of(sc, names, geo) if same else None
                texts = {t for _, _, _, t in off}
                now, asked = texts.pop() if len(texts) == 1 else ("", "")
                what = f"{_who(sc, names)} {'is' if len(names) == 1 else 'are'} {now} now" if now else \
                    f"{_who(sc, names)} have other sizes now"
                out.append((f"{what}; the request's {spec.said} {asked}" if asked else
                            f"{what}; {_request_says(spec, off[0][2])}",
                            _size_cmd_line(names, off[0][2], word) if same else
                            "; ".join(_size_cmd_line([o.name], w) for o, _, w, _ in off)))
            if spec.colour and len(out) < 2:
                want_c = [int(NAMED_COLORS[spec.colour][j:j + 2], 16) / 255 for j in (1, 3, 5)]
                wrong = [o.name for o in parts if (lambda shown: bool(shown) and None not in shown and not any(
                    math.dist(c, want_c) <= 0.5 for c in shown))(_srgb_of(sc, o))]
                if wrong:
                    word = _group_of(sc, wrong, geo)
                    who = _who(sc, wrong)
                    out.append((f"the request's {spec.said} {be} {spec.colour}, and {who} "
                                f"{'is' if len(wrong) == 1 else 'are'} not",
                                f"color {word} {spec.colour}" if word else
                                "; ".join(f"color {n} {spec.colour}" for n in wrong)))
            if len(out) >= 2:
                break
    except Exception:  # noqa: BLE001 - facts only
        return out[:2]
    return out[:2]


# ---------------------------------------------------------------- build parts not where the request puts them (RT3-4)
# qwen3.5:2b on snapshot 7: its table's top stayed on the floor ('add cube table-top 1.2,0.8,0.05') and its legs stood
# at 0,0 / 1.2,0 / 1.2,0.8 / 0,0.8, none under a corner of the top at 0,0; its snowman's three spheres stood side by
# side on the floor, never stacked. The request note gave each place; no fact said a part was not there.

def _top_spec(specs: Sequence[PartSpec]) -> Optional[PartSpec]:
    """The part the request gives an upper surface over the floor and its own sides (a table's top on its legs)."""
    return next((s for s in specs if s.surface is not None and s.box is not None and s.holders), None)


def _legs_of(spec: PartSpec, specs: Sequence[PartSpec], geo: Sequence[Any]) -> List[Any]:
    """The holders of a part with an upper surface (its legs), told by a word of their names, never one named as it."""
    words = {spec.holders or "", (spec.holders or "") + "s"} - {""}
    return [x for x in geo if _named_part(x.name, words) and not _named_part(x.name, {spec.word})]


def _top_target(spec: PartSpec, top, sc, legs: Sequence[Any]) -> Optional[List[float]]:
    """Where the centre of a part with an upper surface goes: over the middle of its holders once as many stand as the
    request counts (at least two), else where it is, at the height of that surface less half its thickness
    (_surface_move's point)."""
    from .ops.transform import world_bounds
    boxes = [bb for bb in (world_bounds(sc, [x]) for x in legs) if bb is not None]
    if len(boxes) < max(2, spec.count or 0):
        boxes = [world_bounds(sc, [top])] if top is not None else []
    if not boxes or any(bb is None for bb in boxes):
        return None
    mid = [(min(float(bb[0][j]) for bb in boxes) + max(float(bb[1][j]) for bb in boxes)) / 2 for j in (0, 1)]
    return [mid[0], mid[1], float(spec.surface) - float(spec.box[2]) / 2]


def _corners(spec: PartSpec, w: float, mid: Sequence[float]) -> Optional[List[List[float]]]:
    """The points x, y under the corners of a part with an upper surface (its sides spec.box) around mid where legs w
    wide have their centres: half its sides less half a leg in from them; None for a leg as wide as the part."""
    dx, dy = float(spec.box[0]) / 2 - w / 2, float(spec.box[1]) / 2 - w / 2
    if dx <= 0 or dy <= 0:
        return None
    return [[mid[0] + sx * dx, mid[1] + sy * dy] for sy in (1, -1) for sx in (1, -1)]


def _leg_moves(sc, legs: Sequence[Any], corners: Sequence[Sequence[float]], tol: float = 0.015
               ) -> List[Tuple[str, List[float]]]:
    """(leg, its centre to be) for each leg not under the corner it is nearest to, or not standing on the floor (S11:
    hydra:1.0 added the legs '--at <corner> --onto top', and --onto stood them on the top), the legs taken together
    (each corner once, the least way in all): the corner, at half the leg's height. Nothing for more legs than
    corners."""
    import itertools
    from .ops.transform import world_bounds
    boxes = [world_bounds(sc, [x]) for x in legs]
    if not legs or len(legs) > len(corners) or any(b is None for b in boxes):
        return []
    mids = [[float(b[0][j] + b[1][j]) / 2 for j in range(3)] for b in boxes]
    best = min(itertools.permutations(range(len(corners)), len(legs)),
               key=lambda p: sum(math.dist(m[:2], corners[i]) for m, i in zip(mids, p)))
    return [(o.name, [corners[i][0], corners[i][1], float(b[1][2] - b[0][2]) / 2])
            for o, b, m, i in zip(legs, boxes, mids, best)
            if math.dist(m[:2], corners[i]) > tol or abs(float(b[0][2])) > 0.01]


def _stack_order(spec: PartSpec, sc, geo: Sequence[Any], specs: Sequence[PartSpec], made: Optional[set] = None
                 ) -> Optional[List[Any]]:
    """The spheres a request stacks bottom up, bottom first (by the words of their names, else by their sizes: the
    biggest at the bottom, as the radii go), once all are made at their sizes; else None."""
    parts = _parts_of(spec, specs, geo, made)
    if len(parts) != len(spec.across) or len(parts) < 2:
        return None
    ranks, named = _ranks(parts, spec.across)
    sizes = {o.name: _across(sc, o) for o in parts}
    order = sorted(parts, key=lambda o: ranks[o.name]) if ranks is not None and named else \
        sorted(parts, key=lambda o: -sizes[o.name])
    if any(abs(sizes[o.name] - a) > _tol(a) for o, a in zip(order, spec.across)):
        return None
    return order


def _stack_off(spec: PartSpec, sc, geo: Sequence[Any], specs: Sequence[PartSpec], made: Optional[set] = None
               ) -> Optional[Tuple[str, str]]:
    """For spheres the request stacks bottom up (radii 'from the bottom up', each on the one below) once all are made at
    their sizes (built_wrong says sizes first): (what is off, the lines that stack them) from the lowest that is not
    on the floor (above it) or on the one below up ('move middle --onto bottom; move top --onto middle'); else None.
    (A nose the request puts on the top one is _side_off's, once the stack stands.)"""
    from .ops.transform import held_by, world_bounds
    order = _stack_order(spec, sc, geo, specs, made)
    if order is None:
        return None                                 # (not all made, or a size off: built_wrong's fact first)
    first = None
    for i, o in enumerate(order):
        b = world_bounds(sc, [o])
        if b is None:
            return None
        if i == 0:
            if float(b[0][2]) > 0.02:               # (above the floor; under it is the floor facts' to say)
                first = 0
                break
            continue
        got = held_by(sc, o)
        if got is None or got[0] is not order[i - 1] or got[1] != "on":
            first = i
            break
    if first is None:
        return None
    lines = ([f"ground {order[0].name}"] if first == 0 else []) + \
        [f"move {order[i].name} --onto {order[i - 1].name}" for i in range(max(first, 1), len(order))]
    what = (f"{order[0].name} is not on the floor" if first == 0 else
            f"{order[first].name} is not on {order[first - 1].name}")
    return f"the request stacks the {spec.said} bottom up, and {what}", "; ".join(lines)


_ON_SIDE_RE = re.compile(r"\b(?:on|onto|to|out\s+of)\s+(?:the|its|his|her|their)\s+(front|back|left|right)(?:\s+side)?"
                         r"\s+of\s+(?:the|its|his|her|their)\s+([a-z][a-z-]*(?:\s+[a-z][a-z-]*)?)", re.I)


def _side_off(request: str, sc, geo: Sequence[Any], specs: Sequence[PartSpec], made: Optional[set] = None,
              answer: Optional[str] = None) -> Optional[Tuple[str, str, List[str]]]:
    """For a part the request sets on another's front, back or side ('an orange cone for a nose sticking out of the
    front of the top sphere'): when no part of its shape or its word (cone, nose) this run made is on that side of that
    part (transform.held_by), (what is off, 'move <it> --onto <that part> --side front', [it, that part]) for the one
    made last; the part is told by its word in the scene's names, or, for 'the top sphere', by its place in the stack
    the request builds bottom up; with an answer (lacking), only when it names the part, its shape or what the build
    makes; else None."""
    from .ops.transform import held_by
    for clause in re.split(r"[;:!?]|\.(?=\s|$)", _unposed(request)):
        m = _ON_SIDE_RE.search(clause)
        if not m or _TURNING_RE.search(clause):
            continue
        side, where = m.group(1).lower(), m.group(2).lower().split()
        head = [w.lower() for w in re.findall(r"[a-z]+", clause[:m.start()], re.I)]
        word = next((w for w in reversed(head) if w in _PART_KINDS), None)
        shape = _PART_KINDS.get(word or "")
        role = next((head[i + 2] for i in range(len(head) - 2) if head[i] == "for" and head[i + 1] in ("a", "an")),
                    None)                           # ('a cone for a nose')
        if answer is not None and not re.search(r"\b(?:%s)(?:s|es)?\b" % "|".join(
                re.escape(w) for w in [word, role, build_subject(request)] if w), answer, re.I):
            return None
        mine = [o for o in geo if made is None or o.name in made]
        cands = [o for o in mine if (shape and _kind_of(o) == shape) or (role and _named_part(o.name, {role}))]
        target = None
        noun = _singular(where[-1])
        rank = next((_RANK_WORDS[w] for w in where[:-1] if w in _RANK_WORDS), None)
        sph = next((x for x in specs if x.shape == "sphere" and len(x.across) > 1), None)
        if rank is not None and sph is not None and _PART_KINDS.get(noun) == "sphere":
            order = _stack_order(sph, sc, geo, specs, made)
            target = order[rank] if order is not None else None
        if target is None:
            hits = [o for o in geo if _named_part(o.name, {noun, " ".join(where)})]
            target = hits[0] if len(hits) == 1 else None
        cands = [o for o in cands if o is not target]
        if target is None or not cands:
            return None
        if any((lambda got: got is not None and got[0] is target and got[1] == side)(held_by(sc, o)) for o in cands):
            return None
        o = cands[-1]
        return (f"{o.name} is not on the {side} of {target.name}", f"move {o.name} --onto {target.name} --side {side}",
                [o.name, target.name])
    return None


_ROW_RE = re.compile(r"\bin\s+a\s+(?:row|line)\s+(?:along|on)\s+(?:the\s+)?([xy])(?:[\s-]*axis)?\b", re.I)
_APART_RE = re.compile(_M + r"\s+apart\b", re.I)


def _row_of(request: str) -> Optional[Tuple[int, float]]:
    """(the axis, the step) of holders the request stands in a row ('in a row along x, 0.5 m apart centre to centre':
    (0, 0.5)); None when it says no axis or no step."""
    m, d = _ROW_RE.search(str(request)), _APART_RE.search(str(request))
    return (0 if m.group(1).lower() == "x" else 1, float(d.group(1))) if m and d and float(d.group(1)) > 0 else None


def _row_off(spec: PartSpec, held: PartSpec, row: Tuple[int, float], sc, geo: Sequence[Any], final: bool
             ) -> Optional[Tuple[str, str]]:
    """For holders the request stands in a row a step apart (the fence's posts) at their sizes: (what is off, the moves
    to their places in the row from the first one, in their order along it, and, at an answer (final), an add for
    each place left when fewer stand than the request counts); with all of them there, only the moves; else None."""
    from .ops.transform import world_bounds
    posts = [x for x in geo if _named_part(x.name, {spec.holders or "", (spec.holders or "") + "s"}) and
             not _named_part(x.name, {spec.word})]
    boxes = [world_bounds(sc, [x]) for x in posts]
    if not posts or len(posts) > (spec.count or 0) or any(b is None for b in boxes) or any(
            _sides_off([float(v) for v in (b[1] - b[0])], list(held.box)) for b in boxes):
        return None
    if len(posts) < (spec.count or 0) and not final:
        return None                                 # (more on their way: said at the answer)
    k, step = row
    mids = [[float(b[0][j] + b[1][j]) / 2 for j in range(3)] for b in boxes]
    order = sorted(range(len(posts)), key=lambda i: (round(mids[i][k], 3), posts[i].name))
    first = mids[order[0]]
    places = [[first[0] + (i * step if k == 0 else 0.0), first[1] + (i * step if k == 1 else 0.0)]
              for i in range(spec.count or 0)]
    lines = [f"move {posts[j].name} --to {','.join(_num_text(round(v, 4)) for v in (*places[i], mids[j][2]))}"
             for i, j in enumerate(order) if math.dist(mids[j][:2], places[i]) > 0.015]
    num = ",".join(_num_text(round(float(v), 4)) for v in held.box)
    lines += [f"add cube {spec.holders} {num} --at {_num_text(round(x, 4))},{_num_text(round(y, 4))},0"
              for x, y in places[len(posts):]]
    if not lines:
        return None
    who = _who(sc, [x.name for x in posts])
    if len(posts) < (spec.count or 0):
        return (f"the request has {spec.count} {spec.holders}s in a row along {'xy'[k]}, {step:g} m apart, and the scene "
                f"has {len(posts)} ({who})", "; ".join(lines))
    return f"{who} are not in a row along {'xy'[k]}, {step:g} m apart", "; ".join(lines)


_MIDDLE_RE = re.compile(r"\b(?:rest(?:s|ing)?|sit(?:s|ting)?|stand(?:s|ing)?|placed|set)\s+(?:on|in)\s+the\s+"
                        r"(?:middle|centre|center)\s+of\s+(it|(?:the|a)\s+[a-z][a-z-]*(?:\s+[a-z][a-z-]*)?)", re.I)


def _middle_off(request: str, sc, geo: Sequence[Any], made: Optional[set] = None, answer: Optional[str] = None
                ) -> Optional[Tuple[str, str, List[str]]]:
    """For a part the request rests on the middle of another ('a red sphere ... resting on the middle of it', it: the
    floor plane said before; S11: qwen3.5:2b put the sphere 2 m off the plane's middle): when the one part of its kind
    this run made has its centre off the other's, or floats above its top, (what is off, 'move <it> --onto <the
    other>', [it, the other]); with an answer (lacking), only when it names the part or the other; else None."""
    from .ops.transform import world_bounds
    req = str(request)
    for m in _MIDDLE_RE.finditer(req):
        clause_start = max([0] + [x.end() for x in re.finditer(r"[,;:]|\.(?=\s)", req[:m.start()])])
        head = [w.lower() for w in re.findall(r"[a-z]+", req[clause_start:m.start()], re.I)]
        word = next((w for w in reversed(head) if w in _PART_KINDS), None)
        if word is None:
            continue
        if m.group(1).lower() == "it":                  # (the part said before this one's clause)
            before = [w.lower() for w in re.findall(r"[a-z]+", req[:clause_start], re.I)]
            base_word = next((w for w in reversed(before) if w in _PART_KINDS and _PART_KINDS[w] != _PART_KINDS[word]),
                             None)
        else:
            base_word = m.group(1).lower().split()[-1]
        if not base_word:
            continue
        if answer is not None and not re.search(r"\b(?:%s)(?:s|es)?\b" % "|".join(
                re.escape(w) for w in (word, base_word)), answer, re.I):
            return None
        shape = _PART_KINDS[word]
        parts = [o for o in geo if _kind_of(o) == shape and (made is None or o.name in made)] or \
            [o for o in geo if _named_part(o.name, {word})]
        bases = [o for o in geo if o not in parts and (_named_part(o.name, {base_word}) or (
            _PART_KINDS.get(base_word) and _kind_of(o) == _PART_KINDS.get(base_word)))]
        if len(parts) != 1 or len(bases) != 1:
            return None
        o, base = parts[0], bases[0]
        b, bb = world_bounds(sc, [o]), world_bounds(sc, [base])
        if b is None or bb is None:
            return None
        mid = [float(b[0][j] + b[1][j]) / 2 for j in (0, 1)]
        bmid = [float(bb[0][j] + bb[1][j]) / 2 for j in (0, 1)]
        if math.dist(mid, bmid) <= 0.02 and float(b[0][2]) - float(bb[1][2]) <= 0.01:
            return None                                 # (centred; sunk under it is the floor facts' to say)
        return (f"{o.name} is not on the middle of {base.name}", f"move {o.name} --onto {base.name}",
                [o.name, base.name])
    return None


def placed_off(request: str, session, touched: Sequence[str], specs: Optional[Sequence[PartSpec]] = None,
               answer: Optional[str] = None, made: Optional[set] = None,
               edits: Optional[Dict[Tuple[str, str], List[str]]] = None, skip: str = "", final: bool = False
               ) -> List[Tuple[str, str]]:
    """(what is off, the lines that put it where the request puts it) for build parts a reply made, moved or resized
    (touched) that are not there (RT3, RT4): a part given an upper surface over the floor (a table's top) whose centre
    is not over the middle of its legs at that height less half its thickness (_surface_move: onto the legs where they
    stand right); its legs not under its corners (_corners, each leg to the nearest one, its height kept: 'move leg-1
    --to 0.575,0.375,0.35'); spheres the request stacks bottom up that do not rest each on the one below (_stack_off).
    Only parts at the sizes the request names (built_wrong says those first: never a move a size line undoes); with an
    answer (lacking), only kinds it names or what the build makes; never a part the line several_line offers now
    places (skip: it says the top on the legs), nor a line the edit limit refuses (with the run's edits); at most
    two. final (lacking: an answer, not a step): fewer legs than the request counts under a top at its sides (R5
    qwen3:4b's table had one) get the moves of those there to the nearest corners and an add for each corner left
    ('add cube leg 0.05,0.05,0.7 --at 0.575,0.375,0': add names each anew)."""
    from .ops.transform import world_bounds
    specs = parts_named(request) if specs is None else specs
    sc = getattr(session, "scene", None)
    out: List[Tuple[str, str]] = []
    if not specs or sc is None or not touched:
        return out
    subject = build_subject(request)

    def said(spec: PartSpec, *more: str) -> bool:
        return answer is None or bool(re.search(r"\b(?:%s)(?:s|es)?\b" % "|".join(
            re.escape(w) for w in [spec.word, spec.said, subject or spec.word, *more] if w), answer, re.I))
    try:
        geo = [o for o in sc.objects.values() if o.kind == "mesh" and o.visible and o.data is not None]
        spec = _top_spec(specs)
        if spec is not None and said(spec, spec.holders or "", (spec.holders or "") + "s"):
            tops = _parts_of(spec, specs, geo, made)
            legs = _legs_of(spec, specs, geo)
            top = tops[0] if tops else None         # (the first, when a model made two: R5 qwen3:4b's top2)
            if any(o.name in touched for o in tops + legs):
                held = next((s for s in specs if s.word == spec.holders and s.box is not None), None)
                level = None                        # (the top at its sides, and at its height or not)
                if top is not None:
                    b = world_bounds(sc, [top])
                    d = [float(v) for v in (b[1] - b[0])] if b is not None else None
                    if d is not None and not _sides_off(d, list(spec.box)):
                        z = float(b[0][2] + b[1][2]) / 2
                        level = abs(z - (float(spec.surface) - float(spec.box[2]) / 2)) <= 0.01
                        if not level:
                            out.append((f"{top.name}'s upper surface is at {_num_text(round(float(b[1][2]), 3))} m, "
                                        f"not {spec.surface:g} m",
                                        _surface_move(spec, top, sc, geo, request, session, d)))
                boxes = [world_bounds(sc, [x]) for x in legs]
                full = held is not None and all(held.box) and spec.count is not None
                if final and top is not None and level is not None and full and len(legs) < spec.count and \
                        all(bb is not None for bb in boxes) and not any(
                        _sides_off([float(v) for v in (bb[1] - bb[0])], list(held.box)) for bb in boxes):
                    # (fewer legs than counted, at an answer: those there to the corners, an add for each left)
                    w, h = float(held.box[0]), float(held.box[2])
                    corners = _corners(spec, w, _top_target(spec, top, sc, []))
                    if corners is not None and len(corners) == spec.count:
                        moves = _leg_moves(sc, legs, corners) if legs else []
                        mids = [[float(bb[0][j] + bb[1][j]) / 2 for j in range(2)] for bb in boxes]
                        taken = [min(range(len(corners)), key=lambda i: math.dist(corners[i], m)) for m in mids]
                        for n, at in moves:
                            taken[[x.name for x in legs].index(n)] = min(
                                range(len(corners)), key=lambda i: math.dist(corners[i], at[:2]))
                        free = [c for i, c in enumerate(corners) if i not in taken]
                        num = ",".join(_num_text(round(v, 4)) for v in (w, w, h))
                        lines = [f"move {n} --to {','.join(_num_text(round(v, 4)) for v in at)}" for n, at in moves] + \
                            [f"add cube {spec.holders} {num} --at {_num_text(round(c[0], 4))},"
                             f"{_num_text(round(c[1], 4))},0" for c in free[:spec.count - len(legs)]]
                        if lines:
                            out.append((f"the request's {spec.said} stands on {spec.count} {spec.holders}s, and the "
                                        f"scene has {len(legs) or 'none'}" +
                                        (f" ({_who(sc, [x.name for x in legs])})" if legs else ""), "; ".join(lines)))
                if len(legs) >= max(2, spec.count or 0) and all(bb is not None for bb in boxes) and not any(
                        held is not None and _sides_off([float(v) for v in (bb[1] - bb[0])], list(held.box))
                        for bb in boxes):           # (all the legs stand, at their sizes: never a move a size undoes)
                    w = held.box[0] if held is not None and held.box[0] else \
                        min(float(min(bb[1][0] - bb[0][0], bb[1][1] - bb[0][1])) for bb in boxes)
                    mid = _top_target(spec, top, sc, []) if level else _top_target(spec, None, sc, legs)
                    corners = _corners(spec, w, mid) if mid is not None else None
                    moves = _leg_moves(sc, legs, corners) if corners is not None else []
                    if moves:                       # (under the top where it stands at its height, else where it
                        # goes: over the middle of the legs, as _surface_move puts it)
                        out.append((f"{_who(sc, [n for n, _ in moves])} {'is' if len(moves) == 1 else 'are'} not "
                                    f"under the corners of the {spec.said}",
                                    "; ".join(f"move {n} --to {','.join(_num_text(round(v, 4)) for v in at)}"
                                              for n, at in moves)))
        lay = next((x for x in specs if x.cross is not None and x.holders and x.count), None)
        row = _row_of(request) if lay is not None else None
        held = next((x for x in specs if lay is not None and x.word == lay.holders and x.box is not None and all(x.box)),
                    None)
        if row is not None and held is not None and len(out) < 2 and \
                said(lay, lay.holders or "", (lay.holders or "") + "s") and \
                any(_named_part(n, {lay.holders or "", (lay.holders or "") + "s"}) for n in touched):
            got = _row_off(lay, held, row, sc, geo, final)  # (the fence's posts: in their row, as many as counted)
            if got is not None:
                out.append(got)
        if len(out) < 2:                            # (a part resting on the middle of another: the stage's sphere)
            got = _middle_off(request, sc, geo, made, answer)
            if got is not None and set(got[2]) & set(touched):
                out.append(got[:2])
        stacked = True                              # (no stack off: a part on another's side is said after it)
        for spec in specs:
            if spec.shape == "sphere" and len(spec.across) > 1 and _STACK_RE.search(request) and said(spec) and \
                    len(out) < 2:
                parts = _parts_of(spec, specs, geo, made)
                got = _stack_off(spec, sc, geo, specs, made)
                stacked = stacked and got is None and _stack_order(spec, sc, geo, specs, made) is not None
                if got is not None and any(o.name in touched for o in parts):
                    out.append(got)
        if stacked and len(out) < 2 and side_words(request):
            got = _side_off(request, sc, geo, specs, made, answer)
            if got is not None and set(got[2]) & set(touched):
                out.append(got[:2])
    except Exception:  # noqa: BLE001 - facts only
        out = out[:2]
    keys = _lack_keys(skip) if skip else set()
    return [x for x in out if not (_lack_keys(x[1]) & keys) and not (edits is not None and any(
        _refused_by_limit(ln.strip(), session, edits) for ln in x[1].split(";") if ln.strip()))][:2]


def request_notes(request: str, session=None) -> List[str]:
    """Short notes for what a request's words are about where models went wrong (measured on 5 local models,
    13 multi-step jobs, then the 20 jobs of bench R5), each only when the words (and the scene) are about it: a
    radius given as add's size (a width), stacking worked out by hand, a part on another's side, floating bits on
    a mesh, a ring stood up, a turn about the origin, glowing, a size 'N times as tall as' another, a texture kept
    under a colour, a base slab that is part of a mesh, a rig, and the files the request asks to write."""
    out: List[str] = []
    req = str(request)
    sc = getattr(session, "scene", None)
    objs = list(sc.objects.values()) if sc is not None else []
    geo = [o for o in objs if o.kind in ("mesh", "points", "splats") and o.visible]
    if _RADIUS_RE.search(req):                      # (the add tool's radius only in a run that has the add tool)
        tool = sc is not None and "add" in {n for n, _ in tool_specs(req, sc)}
        out.append("add takes a size, which is a width (a diameter): a ball of radius 0.3 is size 0.6 (add sphere ball "
                   "0.6), or give the radius itself (" + ("the add tool's radius, or " if tool else "") +
                   "--radius 0.3 in a line).")
    if _STACK_RE.search(req):
        out.append("To stand an object on top of another, centred on it: add <shape> <name> --onto <other>, or "
                   "move <obj> --onto <other>. (move --to x,y,z puts the object's centre at the point.)")
    if side_words(req):
        out.append("To put a part on another's front, back or side, pointing out of it: move <obj> --onto <other> "
                   "--side front (add takes --onto and --side too).")
    surface = surface_note(req, session)
    if surface:
        out.append(surface)
    several = on_several(req)
    if several is not None and several.box is None:     # (a rail on the posts; a table's top: the note above)
        now = several_line(req, session) if session is not None else None
        out.append(f"To put the {several.part} on top of all the {several.holders} at once: --onto takes a range "
                   f"first..last, a list a,b or a wildcard {several.holder}*, and centres it over them"
                   + (f"; here: {now[1]}" if now else "") + ".")
    if _STRAY_RE.search(req) and _BITS_RE.search(req) and not _POINTS_RE.search(req) and \
            any(o.kind == "mesh" for o in objs):
        out.append("Floating bits on a mesh: clean <obj> --bits removes the loose pieces much smaller than the "
                   "main one, in one step.")
    if ring_upright(req):
        out.append("A torus lies flat with its hole facing up. add torus ring 0.3 --upright stands it up with its "
                   "hole facing the front (-y).")
    if _ORIGIN_RE.search(req) and _TURN_RE.search(req):
        out.append("rotate turns one object about its own origin when that lies on it; --about origin, --about "
                   "center or --about x,y,z names the point (rotate <obj> z 180 --about origin)")
    if glow_words(req):
        out.append("Glowing: text <words> --glow makes glowing letters; for any other mesh: material <obj> neon "
                   "<colour>.")
    no_glow = glow_off_note(req, sc)                # ('neon pink but not glowing': the matte look, as ask writes it)
    if no_glow:
        out.append(no_glow)
    spec = _size_spec_ex(req)
    if spec is not None and spec.how:
        name = next((o.name for o in geo if _spec_for(spec, req, sc, o.name)), "<obj>")
        out.append(f"{spec.times:g} times as {spec.word} as {spec.ref:g} m is {spec.value:g} m {spec.word}: fit "
                   f"{name} {spec.value:g} {_SPEC_AXIS[spec.word]} (scale {name} {spec.times:g} would make it "
                   f"{spec.times:g} times its own size)")
    if sc is not None:
        out += _texture_note(req, sc, geo)
        if _SLAB_RE.search(req):
            from . import mesh_utils as mu
            slabs = _slab_meshes(sc)
            if len(slabs) == 1:
                o, s = slabs[0]
                out.append(f"{o.name} stands on {mu.slab_words(s)} that is part of its mesh, not an object: clean "
                           f"{o.name} --slab cuts it off")
            elif slabs:
                names = [o.name for o, _ in slabs]
                out.append(f"the slabs under {', '.join(names[:-1])} and {names[-1]} are part of their meshes, not "
                           f"objects: clean all --slab cuts them off")
        out += rig_notes(req, sc)
        size = size_note(req, session)             # (after unrig: the size the request names, as the object is now)
        if size:
            out.append(size)
    files = asked_files(req)
    if files and session is not None:
        lines = "; ".join(file_line(_typed_path(req, f), req, session) for f in files)
        out.append(f"The request names the file{'s' if len(files) > 1 else ''} to write: {', '.join(files)}. As the "
                   f"last step: {lines}")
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
    lines = [RULES, "", "Commands (for the c3d tool):", R.cheat_sheet(leave_out=HAND_GROUPS)]
    rec: Dict[str, Any] = {}
    try:
        rec = RC.load_recipes()
        if rec:
            lines += ["", "Recipes (recipe tool): " + ", ".join(sorted(rec))]
    except Exception:  # noqa: BLE001 - the recipes are optional here
        pass
    hints = request_hints(request, scene=sc) if request else []
    notes = request_notes(request, session) if request else []
    if any("rigged" in n for n in notes):
        hints = [h for h in hints if h != "animate"]        # (a model's own animations, not a preview to render)
    if hints:
        tools = {n for n, _ in tool_specs(request, sc)}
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
    auto: bool = False                  # run by the loop itself (the file the request names, or what the scene
    #                                     still lacks after the ask: RT2), not by the model
    changed: bool = False               # it changed the scene (its digest)
    made: List[str] = field(default_factory=list)     # the visible geometry objects it made (array, separate ...)
    idle: bool = False                  # it ran and nothing the scene shows changed (_seen: 'apply' on a fresh part)
    lit: List[str] = field(default_factory=list)      # the lights and cameras it made or changed (_lit_state)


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
    missing: List[str] = field(default_factory=list)    # files the request names that the run did not write
    rigged: List[str] = field(default_factory=list)     # ... that it wrote with the skeleton a static mesh drops
    writes: Dict[str, str] = field(default_factory=dict)    # each of them -> the lines that write it (again)
    lacks: List[str] = field(default_factory=list)      # what the request names that the scene lacks at the end, with
    #                                                     the line that does it (lacking: a size, a light above ...)
    shortened: int = 0                  # old results cut to their first clause to stay inside the model's window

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
            tag = " (run for the request)" if s.auto else " (from text)" if s.via_text else ""
            lines.append(f"{i:>2}. {s.line or s.tool}{tag} -> {mark}{_cut(first, 150)}")
        if self.answer:
            lines.append(f"answer: {_cut(self.answer, 300)}")
        if self.missing:
            fix = [self.writes[n] for n in self.missing if self.writes.get(n)]
            lines.append(f"not written: {', '.join(self.missing)} (the request names "
                         f"{'it' if len(self.missing) == 1 else 'them'})" + (f": {'; '.join(fix)}" if fix else ""))
        if self.rigged:
            fix = [self.writes[n] for n in self.rigged if self.writes.get(n)]
            lines.append(f"still rigged: {', '.join(self.rigged)} (written with the skeleton, and the request asks for "
                         f"a static mesh)" + (f": {'; '.join(fix)}" if fix else ""))
        if self.lacks:
            lines.append(f"not done: {'; '.join(self.lacks)}")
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


def calls_from_text(content: str, loose: bool = False, scene=None) -> List[Dict[str, Any]]:
    """Tool calls a model wrote as text instead of calling: <tool_call>{...}</tool_call>, a JSON object with
    name and arguments, or command lines in a fenced code block. Prose is never run. loose (the loop's text mode,
    where the model was asked for command lines): a reply with no block whose every line reads as a whole command
    line (in the scene) runs as one."""
    calls = _calls_from_text(content)
    if calls or not loose:
        return calls
    lines = [ln for ln in R.split_script(str(content or "")) if ln.strip()]
    if not lines or len(lines) > DEFAULT_STEPS or len(_safe_split(lines)) != len(lines):
        return []
    made: set = set()                       # (names an earlier line makes: 'add cube top ...', then 'move top ...')
    for ln in lines:
        if not _whole_line(ln, scene, made):
            return []
        made |= _made_words(ln)
    return [{"function": {"name": "c3d", "arguments": {"command": ln}}} for ln in lines]


def _line_like(content: str) -> bool:
    """Some line of a reply starts with a command's name in lower case ('add cube top ...'), as a command line
    would ('Add a red sphere.' and 'The table is built.' do not)."""
    for ln in str(content or "").splitlines():
        first = (ln.strip().strip("`").split() or [""])[0]
        if first and first == first.lower() and R.lookup(first) is not None:
            return True
    return False


def _made_words(line: str) -> set:
    """The words of a line that makes something (add, text, duplicate, array, import ...: CREATES), lower case: the
    names it may give ('add cube top 1.2,0.8,0.05' -> cube, top; 'array post 6' -> post, and post_2 ... after it)."""
    if _cmd_name(line) not in CREATES:
        return set()
    try:
        toks = R.split_line(line)
    except C3DError:
        return set()
    return {t.lower() for t in toks[1:] if re.match(r"[A-Za-z_]", t)}


def _whole_line(line: str, scene, made: Sequence[str] = ()) -> bool:
    """A line that reads as a whole command as typed (a lower-case command word, every object it names in the
    scene, made by an earlier line of the same reply (made, with its copies: post_2, cube2), the floor, all or a
    list or pattern of those): 'move lantern --onto crate', never the answer 'Move complete.'."""
    first = (line.split() or [""])[0]
    got = _parsed(line, scene) if first == first.lower() else None
    if got is None:
        return False
    if scene is None:
        return True
    have = {n.lower() for n in scene.objects} | {"all", "*", "everything", "floor", "ground"} | set(made)

    def known(word: str) -> bool:
        w = word.lower()
        return w in have or "*" in w or "?" in w or ".." in w.strip(".") or _obj_name(scene, word).lower() in have \
            or any(re.fullmatch(re.escape(m) + r"_?\d+", w) for m in made)
    return all(known(p) for a in got[0].args if a.type == "obj" and got[1].get(a.name) not in (None, "")
               for p in re.split(r"[,+&;\s]+", str(got[1][a.name])) if p and p.lower() not in ("and", "with"))


def _calls_from_text(content: str) -> List[Dict[str, Any]]:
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


# 'standing on the floor', 'from the floor up', 'at z=0': in a build, the parts named just before these stand on it
# (never 'above the floor': a height over it).
_FLOOR_AT_RE = re.compile(r"\b(?:on|onto|from|to|at|touch(?:es|ing)?|reach(?:es|ing)?)\s+the\s+(?:floor|ground)\b|"
                          r"\bz\s*=\s*0(?![.\d])", re.I)


def floor_parts(request: str) -> set:
    """The words (and their singulars) of the parts a build request stands on the floor: the 12 words before each
    'on the floor', 'from the floor' or 'at z=0' in its sentence ('six posts, each 0.1 m square and 1 m tall,
    standing on the floor' -> posts, post; 'four legs, each 0.05 m square, going from the floor' -> legs, leg; never
    the table's top '0.75 m above the floor', nor a rail 'along the tops of the posts')."""
    text = str(request)
    out: set = set()
    for m in _FLOOR_AT_RE.finditer(text):
        head = text[:m.start()]
        cut = max((x.end() for x in re.finditer(r"[;!?]|\.(?=\s)", head)), default=0)
        for w in re.findall(r"[a-z][a-z-]*", head[cut:].lower())[-12:]:
            out |= {w, w[:-1] if w.endswith("s") and len(w) > 3 else w,
                    w[:-2] if w.endswith("es") and len(w) > 4 else w}
    return out


def _named_part(name: str, words: set) -> bool:
    """A scene name ('leg1', 'post1_2', 'table_top') is one of the parts these words name (a word of 3+ letters)."""
    return any(w in words for w in re.findall(r"[a-z]{3,}", str(name).lower()))


def _grounded_groups(session, said: Optional[str]) -> set:
    """The objects of the groups an answer's own 'ground <group>' line names ("'ground post1..post6' stands it on the
    floor", 'ground post* puts it on the floor', 'ground post1,post2'; never with --force): floor_notes says nothing
    more of them."""
    out: set = set()
    for m in re.finditer(r"\bground\s+'?([^\s']+)'?(?!\s+--force)", said or ""):
        w = m.group(1).rstrip(".,;:)")
        try:
            sc = session.scene
            if sc.is_group(w):
                from .scene import GEOMETRY_KINDS
                out |= {o.name for o in sc.select(w, GEOMETRY_KINDS)}
        except Exception:  # noqa: BLE001 - facts only
            continue
    return out


def floor_notes(before: Dict[str, Tuple[float, float, float]], after: Dict[str, Tuple[float, float, float]],
                request: str, session=None, said: str = "", build: bool = False, skip: Sequence[str] = ()) -> List[str]:
    """Facts about the floor after a step: an object it pushed below the floor (deeper than it was, or any depth when
    the request talks about the floor: a rifle turned about its grip keeps its old depth), or (when the request talks
    about the floor) one it left above it, with the command that fixes it. Never for a part another part holds or
    touches (transform.held_by and boxes that meet: a snowman's middle on its bottom, a nose on or in a head, a rail
    on the posts: qwen3:4b and gemma grounded them when told to); a part hung under another below the floor gets the
    two moves that raise both (ground would push it up into what holds it). In a build (build), only for a part the
    request stands on the floor (floor_parts: never a table top raised before its legs exist) and never with
    stacking words (some parts stand on others); never for skip (the pieces of one model a separate made). Never
    'ground --force', and never twice: not when the step's own answer (said) already names 'ground <obj>' (its
    'ground <obj> --force' for a resized part held where it is does not count: a part hung under another still gets
    the two moves, unless the answer gives them itself: 'to raise both: move <holder> ...')."""
    floor = any(w in request.lower() for w in FLOOR_WORDS)
    parts = floor_parts(request) if build else None
    lifted = build and bool(_STACK_RE.search(request))
    notes = []
    grouped = _grounded_groups(session, said)       # (the answer's own 'ground post1..post6' names each post)
    for name, (z, cx, cy) in after.items():
        if name in skip:
            continue
        old = before.get(name)
        if old is not None and max(abs(old[0] - z), abs(old[1] - cx), abs(old[2] - cy)) < 1e-6:
            continue                                # this step did not move it
        if name in grouped or re.search(r"\bground %s(?![\w.-])(?!'?\s+--force)" % re.escape(name), said or ""):
            continue                                # (the command's answer says it already; never its 'ground lamp
            #                                         --force' for a part held where it is: the facts below say more)
        if z < -0.01:
            if old is not None and z >= old[0] - 0.005 and not floor:
                continue                            # (no deeper than it was, and the request says nothing of the floor)
            hold = _holder(session, name)
            if hold is None:
                if _floor_itself(session, name):
                    continue                        # (a slab topped at the floor: the floor itself, never grounded)
                notes.append(f"{name}'s bottom is now {-z:.2f} m below the floor (z=0); to stand it on the floor: "
                             f"ground {name}")
            elif hold[1] == "under":                # (ground would push it up into what it hangs from)
                if re.search(r"to raise both: move %s\b" % re.escape(hold[0]), said or ""):
                    continue                        # (the command's own answer gives the two moves: never twice)
                up = _num_text(round(-z, 3))
                notes.append(f"{name} hangs under {hold[0]}, {-z:.2f} m below the floor (z=0); to raise both: move "
                             f"{hold[0]} 0,0,{up}; move {name} --onto {hold[0]} --side bottom")
        elif z > 0.01 and floor and not lifted and (parts is None or _named_part(name, parts)) and \
                not _held(session, name):
            notes.append(f"{name} is not on the floor yet: it floats {z:.2f} m above it. ground {name} puts it "
                         f"on the floor")
    return notes[:2]


def _floor_itself(session, name: str) -> bool:
    """A part whose top is at the floor (z=0, within 1 cm) that is a wide, flat slab (less tall than a quarter of its
    narrower side) or has parts resting on its top: the floor itself, as transform reads a plane or slab topped at the
    floor (F2: size's slab line 'delete floor; add cube floor 4,4,0.1 --at 0,0,-0.1' under a ball, and 'ground floor'
    then raised it 0.1 m into the ball). Never a part to stand on the floor."""
    try:
        from .ops.transform import world_bounds
        sc = session.scene
        o = sc.objects[name]
        b = world_bounds(sc, [o])
        if b is None or abs(float(b[1][2])) > 0.01:
            return False
        d = [float(v) for v in (b[1] - b[0])]
        if d[2] < 0.25 * min(d[0], d[1]):
            return True
        for x in sc.objects.values():               # (a part resting on its top: its bottom there, over it)
            if x is o or not x.visible or x.kind not in ("mesh", "points", "splats"):
                continue
            xb = world_bounds(sc, [x])
            if xb is not None and abs(float(xb[0][2]) - float(b[1][2])) <= 0.01 and \
                    all(min(float(xb[1][j]), float(b[1][j])) - max(float(xb[0][j]), float(b[0][j])) > 1e-6
                        for j in (0, 1)):
                return True
        return False
    except Exception:  # noqa: BLE001 - facts only: as before
        return False


def _holder(session, name: str) -> Optional[Tuple[str, str]]:
    """(the part that holds this one, how: 'on', a side or 'under') by transform.held_by, else None."""
    try:
        from .ops.transform import held_by
        sc = session.scene
        got = held_by(sc, sc.objects[name])
    except Exception:  # noqa: BLE001 - facts only (no session, an older core)
        return None
    return None if got is None else (got[0].name, str(got[1]))


def _held(session, name: str) -> bool:
    """Another visible part holds it (it rests on it, sits on its side or hangs under it: transform.held_by) or
    their boxes meet (a nose stuck into a head, a top on legs as tall as it is high): one bounds computation per
    other object, so only for an object the floor facts would name."""
    try:
        from .ops.transform import held_by, world_bounds
        sc = session.scene
        o = sc.objects[name]
        if held_by(sc, o) is not None:
            return True
        b = world_bounds(sc, [o])
        for x in sc.objects.values():
            if x is o or not x.visible or x.kind not in ("mesh", "points", "splats"):
                continue
            xb = world_bounds(sc, [x])
            if b is not None and xb is not None and all(b[0][k] <= xb[1][k] + 1e-3 and xb[0][k] <= b[1][k] + 1e-3
                                                        for k in range(3)):
                return True
        return False
    except Exception:  # noqa: BLE001 - facts only (no session, an older core): as before
        return False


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


def _seen(session) -> str:
    """A digest of what the scene shows: as _fingerprint, but each object's world-space vertices (to 0.01 mm), its
    world-space normals and its world matrix in place of its own vertices, normals and transform, so a step that only
    moves a transform into the vertices ('apply table-top' on a fresh part: 'transforms baked into 24 verts') changes
    nothing here."""
    import numpy as np
    try:
        sc = session.scene
        h = hashlib.sha1()
        mats = sorted((k, tuple(round(float(x), 5) for x in m.color), m.preset, round(float(m.metallic), 4),
                       round(float(m.emission_strength), 4), m.texture) for k, m in sc.materials.items())
        h.update("|".join([json.dumps(sc.world, sort_keys=True, default=str), str(mats),
                           json.dumps(sc.meta, sort_keys=True, default=str), str(sc.fps), str(sc.frame_start),
                           str(sc.frame_end), str(sc.active_camera)]).encode("utf-8", "replace"))
        for o in sc.objects.values():
            rig = (o.rig_counts(), sc.rig_of(o) is not None) if hasattr(sc, "rig_of") else None
            h.update(repr((o.name, o.kind, tuple(o.materials), o.visible, rig)).encode())
            d = o.data
            if d is None:
                continue
            if getattr(d, "positions", None) is not None and o.kind in ("mesh", "points", "splats"):
                h.update(np_bytes(np.round(sc.world_positions64(o) * 1e5).astype(np.int64)))
                nrm = getattr(d, "normals", None)
                if nrm is not None and len(nrm):            # (world-space: smooth or flat shading shows)
                    m3 = np.asarray(sc.world_matrix(o), dtype=float)[:3, :3]
                    if abs(np.linalg.det(m3)) > 1e-12:
                        w = np.asarray(nrm, dtype=float) @ np.linalg.inv(m3)
                        w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12)
                        h.update(np_bytes(np.round(w * 1e3).astype(np.int64)))
            else:
                h.update(np_bytes(np.round(np.asarray(sc.world_matrix(o), dtype=float) * 1e5).astype(np.int64)))
            for key in getattr(type(d), "ARRAYS", ()):
                arr = getattr(d, key, None) if key not in ("positions", "normals") else None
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
    except Exception:  # noqa: BLE001 - only a guard: when in doubt, the step changed something
        return str(time.time())


def _lit_state(session) -> Dict[str, str]:
    """Each light and camera -> what it is (its kind, place, turn and settings), to tell the ones a step made or changed
    (Step.lit: lacking re-places only a light this run made or set, never one the scene had)."""
    import numpy as np
    out: Dict[str, str] = {}
    try:
        sc = session.scene
        for o in sc.objects.values():
            if o.kind not in ("light", "camera"):
                continue
            d = o.data
            attrs = [repr(getattr(d, a, None)) for a in ("kind", "color", "power", "lens_mm", "spot_angle", "size")]
            m = np.round(np.asarray(sc.world_matrix(o), dtype=float) * 1e5).astype(np.int64).tolist()
            out[o.name] = repr((o.kind, o.visible, m, attrs))
    except Exception:  # noqa: BLE001 - a guard only: none told
        return {}
    return out


# ---------------------------------------------------------------- the prompt's size (RR5)
# Tokens a prompt takes, counted the way small models' tokenizers cut it: one per word, one per digit and one per
# other mark, plus PER_MESSAGE for each message's template. Calibrated on the 24 recorded runs (hydra:1.0, qwen3.5:2b;
# Ollama's prompt_eval_count at the last turn, their messages rebuilt by replaying them): qwen3.5:2b's real counts come
# 2-6% under it, and its three builds that filled the window (clipped at 7,898-8,190) within 1%; hydra:1.0's about 20%
# under. Characters / 4 said 6.6K for a 12-step build that really took over 9K.
_TOKEN_RE = re.compile(r"[A-Za-z]+|\d|[^\sA-Za-z\d]")
PER_MESSAGE = 4
CONTEXT_MARGIN = 300            # tokens kept free under num_ctx (the loop shortens old results, then stops, past it)


def text_tokens(text: str) -> int:
    """The tokens a text takes (see _TOKEN_RE)."""
    return len(_TOKEN_RE.findall(str(text or "")))


def _message_tokens(m: Dict[str, Any]) -> int:
    n = PER_MESSAGE + text_tokens(m.get("content") or "")
    if m.get("tool_calls"):
        n += text_tokens(json.dumps(m["tool_calls"]))
    return n


def prompt_tokens(messages: Sequence[Dict[str, Any]], tools: Optional[Sequence[Dict[str, Any]]] = None) -> int:
    """The tokens a request to the model takes: its messages and its tools (text_tokens, PER_MESSAGE each)."""
    return sum(_message_tokens(m) for m in messages) + (text_tokens(json.dumps(list(tools))) if tools else 0)


def first_clause(text: str) -> str:
    """A result cut to its first clause ("added cube 'leg-1' 0.05x0.05x0.75m, bottom at z=0" -> "added cube 'leg-1'
    0.05x0.05x0.75m ..."): its first line up to ', ', '; ', ' (' or a sentence's end."""
    s = str(text or "").strip()
    first = s.split("\n", 1)[0]
    cut = re.search(r", |; | \(|\.(?:\s|$)", first)
    head = (first[:cut.start()] if cut else first).rstrip(" .,;:")
    return head + (" ..." if head != s else "")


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


SIZE_CMDS = ("fit", "scale", "size")
SIZE_KEY = "size"           # fit, scale and size count together per object: edit_key gives ('size', obj) for each
_SIZE_RE = re.compile(
    r"\d\s*(?:mm|cm|m|km|in|inch|inches|ft|feet|foot|%|x)\b|\bx\s*\d|"
    r"\b(?:met(?:re|er)s?|(?:milli|centi)met(?:re|er)s?|tall(?:er)?|short(?:er)?|high(?:er)?|height|wide|wider|"
    r"width|narrow(?:er)?|long(?:er)?|length|deep(?:er)?|depth|thick(?:er)?|thin(?:ner)?|sized?|sizes|resized?|"
    r"big(?:ger|gest)?|small(?:er|est)?|large[rs]?|largest|tiny|huge|giant|"
    r"half(?![\s-]+(?:of\s+)?(?:a\s+)?(?:turn|rotation|revolution|circle|spin|twist)s?\b|\s*-?\s*way\s+(?:a)?round\b|"
    r"\s+(?:a)?round\b)|halved?|double[ds]?|twice|times|"
    r"scaled?|scales|scaling|shrink|shrunk|grow|enlarged?|fit|fits|stretch(?:ed)?|squash(?:ed)?|flatten(?:ed)?|"
    r"proportions?|dimensions?)\b", re.I)
# A size the request keeps ('keep its size', 'keep its shape and size', "keep the rifle's size", 'keeping its position
# and size', 'without changing its shape or size', 'the same size', 'its size should stay the same', 'the size must not
# change', 'leave its size as is', "don't resize it", "don't change size", "don't make it bigger or smaller", 'keep it
# to scale', 'keep its height'): no size request (RR7: qwen3.5:2b ran 'fit rifle 0.24 longest' on 'turn it ... keep
# its size'). Never 'the same size as the crate' (a size to reach).
_SIZE_NOUNS = r"size|sizes|scale|dimensions?|proportions?|height|width|length|depth"
_SIZE_NOUN = r"(?:" + _SIZE_NOUNS + r")"
_KEPT_WORDS = r"(?:" + _SIZE_NOUNS + r"|shape|look|form|colou?rs?|textures?|materials?|position|location|place|" \
              r"rotation|orientation|turn|pose|origin|pivot)"
_KEPT_LIST = r"(?:" + _KEPT_WORDS + r"\s*(?:,|and|or|&|,\s*and|,\s*or)\s*(?:(?:its|the|their)\s+)?){0,3}"
_OWNER = r"(?:(?:its|the|their|his|her|this|that|same|original|current|own|overall|exact)\s+){0,3}(?:[\w-]+'s\s+)?"
_NOT = r"(?:don'?t|do\s+not|does\s+not|doesn'?t|never|without|no)"
_KEPT_SIZE_RE = re.compile(
    r"\b(?:keep|keeps|keeping|kept|preserv(?:e|es|ed|ing)|maintain(?:s|ed|ing)?|retain(?:s|ed|ing)?)\s+"
    r"(?:(?:it|them)\s+(?:at\s+)?)?" + _OWNER + _KEPT_LIST + _SIZE_NOUN + r"\b|"
    r"\bkeep(?:s|ing)?\s+(?:it|them)\s+(?:to|at|in)\s+scale\b|"
    r"\b(?:stay(?:s|ed|ing)?|remain(?:s|ed|ing)?)\s+(?:at\s+)?(?:the\s+)?same\s+(?:size|scale|dimensions|proportions|"
    r"height|width|length)\b(?!\s+as\s+(?!(?:before|now|it\s+(?:is|was))\b))|"
    r"\b(?:the\s+)?same\s+(?:size|scale|dimensions|proportions|height|width|length)\s+as\s+(?:before|now|it\s+(?:is|was))"
    r"\b|"
    r"\b(?:size|scale|dimensions|proportions|height)\s+(?:(?:is|are|stays?|remains?|should|must|will|shall|needs?\s+to|"
    r"has\s+to|can)\s+)?(?:(?:stay|remain|be|keep)\s+)?(?:unchanged|the\s+same|as\s+(?:it\s+)?is|as\s+it\s+was|kept|"
    r"untouched|not\s+change|never\s+change|not\s+be\s+changed)\b|"
    r"\bleav(?:e|es|ing)\s+" + _OWNER + r"(?:size|scale|dimensions|proportions|height)\s+(?:as\s+(?:it\s+)?(?:is|was)|"
    r"alone|unchanged|untouched|be)\b|"
    r"\b" + _NOT + r"\s+(?:resiz\w*|rescal\w*|scal(?:e|ing)\b)(?:\s+(?:it|them))?|"
    r"\b" + _NOT + r"\s+(?:chang\w*|alter\w*|touch\w*)\s+(?:(?:its|the|their)\s+)?(?:[\w-]+'s\s+)?" + _KEPT_LIST +
    _SIZE_NOUN + r"\b|"
    r"\b(?:don'?t|do\s+not|never)\s+make\s+(?:it|them)\s+(?:any\s+)?(?:bigger|smaller|larger|taller|shorter)"
    r"(?:\s+or\s+(?:bigger|smaller|larger|taller|shorter))?\b", re.I)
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
    """The request names a size or a size change ('2 m tall', '50 cm', 'half as big', 'bigger', 'resize'), besides a
    size it keeps ('keep its size', 'keep its shape and size': _KEPT_SIZE_RE) and a half turn: 'make it 2 m tall and
    keep its proportions' asks for one, 'turn it half a turn ... keep its size' none."""
    return bool(_SIZE_RE.search(_KEPT_SIZE_RE.sub(" ", str(request))))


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


def _cmd_name(line: str) -> str:
    """The command a line runs ('dims rail 2' -> size), or its first word lower-cased."""
    try:
        toks = R.split_line(line)
    except C3DError:
        toks = line.split()
    if not toks:
        return ""
    cmd = R.lookup(toks[0])
    return cmd.name if cmd is not None else toks[0].lower()


def edit_count(line: str, ekey: Optional[Tuple[str, str]], edits: Dict[Tuple[str, str], List[str]]) -> int:
    """The changes that count against the limit for this line: every line in ekey's list (fit, scale and size share
    one per object), but for a size line only the size lines: size sets each side outright, the way out the fit and
    scale refusal names, and it may change the object three times of its own. A move that puts the object in one
    place (--to, --onto: _placing) and a move by an offset count apart, the same way: the placement move's own inside
    note offers is the way out of three offset moves."""
    done = edits.get(ekey, []) if ekey is not None else []
    if ekey is not None and ekey[0] == SIZE_KEY and _cmd_name(line) == "size":
        return sum(1 for x in done if _cmd_name(x) == "size")
    if ekey is not None and ekey[0] == "move":
        return sum(1 for x in done if _placing(x) == _placing(line))
    return len(done)


# A move's place said in words, which move reads as --onto or --to ('move rail onto post..post_6', 'move lid on top of
# box', 'move nose onto the front of head', 'move rock to 0,0,0'): never an offset ('up 0.5', '0,0,1').
_PLACE_WORDS_RE = re.compile(r"^\s*(?:onto|on\s+top\s+of|on\s+to|on|to|at|--to)\s+\S|^\s*(?:the\s+)?origin\s*$", re.I)


def _placing(line: str) -> bool:
    """A move that puts its object in one place outright (--to x,y,z, or --onto another object or a group, with or
    without --side, or the same in words: _PLACE_WORDS_RE): it never adds to where the object is."""
    got = _parsed(line)
    if got is None or got[0].name != "move":
        return False
    off = got[1].get("offset")
    return any(got[1].get(k) not in (None, "") for k in ("to", "onto")) or \
        (isinstance(off, str) and bool(_PLACE_WORDS_RE.match(off)))


# The face a request puts a part on ('a nose sticking out of the front of the top sphere' -> front; never 'from the
# bottom up').
_SIDE_FACE_RE = re.compile(r"\b(?:on|onto|to|out of)\s+(?:the|its|his|her|their)\s+(front|back|left|right|top|bottom)"
                           r"(?:\s+side)?\s+of\b", re.I)


def _offered_move(who: str, said: Sequence[str], request: str = "") -> Optional[str]:
    """The placement line for this object a result of this run offered ('to put it on head's front instead: move nose
    --onto head --side front'), else None: the last one on the face the request puts it on (_SIDE_FACE_RE: front),
    else, when the request puts it on a side (side_words), the last one with --side, else the last one (a later
    offer may rest it on top: the snowman's nose belongs on the front)."""
    # (--onto one object, or a list, range or wildcard: 'a list takes commas: move rail --onto post,post_6')
    pat = re.compile(r"\bmove %s --(?:onto [\w.*?-]*[\w*?](?:,[\w.*?-]*[\w*?])*(?: --side [a-z+-]+)?|"
                     r"to -?[\d.]+,-?[\d.]+,-?[\d.]+)(?![\w.,*?-])" % re.escape(who))
    hits = [m.group(0) for text in said for m in pat.finditer(str(text))]
    if not hits:
        return None
    req = _unposed(request)
    face = next((m.group(1).lower() for clause in re.split(r"[,;:.!?]|\b(?:and|so|then|but|while)\b", req)
                 if not _TURNING_RE.search(clause) for m in _SIDE_FACE_RE.finditer(clause)), None)
    for want in ((f"--side {face}",) if face else ()) + (("--side",) if side_words(request) else ()):
        got = [h for h in hits if h.endswith(want) or f"{want} " in h]
        if got:
            return got[-1]
    return hits[-1]


def _and(words: Sequence[str], last: str = "and") -> str:
    words = list(words)
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} {last} {words[-1]}"


BOX_SHAPES = ("cube", "plane", "grid")
# 'keeping its proportions', 'evenly': a size change that keeps the other sides in step (a fit), a box too.
_EVEN_RE = re.compile(r"\b(?:keep(?:s|ing)?\s+(?:the\s+|its\s+|their\s+)?(?:proportions?|aspect(?:\s+ratio)?)|evenly|"
                      r"uniformly|proportionally|in proportion)\b", re.I)


def _boxy(o) -> bool:
    """A box add made (cube, plane, grid: meta['shape']): its sides may be set one at a time ('size floor 4,4,0.1').
    A ball, a ring, a cone, text or an imported model keeps its proportions (a fit): 'size ball 0.6,1,1' is an egg."""
    sh = o.meta.get("shape") if o is not None and isinstance(getattr(o, "meta", None), dict) else None
    kind = sh.get("kind") if isinstance(sh, dict) else sh
    return str(kind or "").lower() in BOX_SHAPES


def _size_want(line: str, session) -> Optional[Any]:
    """The world box sides (x, y, z metres) a refused fit or scale line asks for on its one object, or None (an uneven
    scale along its own axes (--local), several objects, a line that does not read): what the scale would give, and
    for a fit on a box (_boxy) only the side it names set, the other two kept ('fit rail 2.5 longest' on a 1x0.1x0.1 m
    rail: 2.5,0.1,0.1; a fit scales all three, which made gemma's floor 4x40x1 m); on any other shape what the fit
    gives (a ball stays round)."""
    import numpy as np
    from .ops import transform as T
    got = _parsed(line, session.scene)
    if got is None or got[0].name not in ("fit", "scale"):
        return None
    cmd, kw = got
    try:
        d = T.size_of(session.scene, str(kw.get("obj") or ""))
        if d is None:
            return None
        if cmd.name == "scale":
            f, _ = T.parse_factor_ex(str(kw.get("factor")))
            if kw.get("local") and not np.allclose(f, f[0]):
                return None
            return d * np.abs(f)
        axis = str(kw.get("axis") or "longest").lower()
        i = int(np.argmax(d)) if axis == "longest" else {"width": 0, "x": 0, "depth": 1, "y": 1, "height": 2,
                                                         "z": 2}[axis]
        size = float(R.number(str(kw.get("size")), "float"))
        if not (d[i] > 1e-12 and size > 0):
            return None
        want = np.array(d, dtype=float)
        if not _boxy(session.scene.get(str(kw.get("obj") or ""))):
            return want * (size / d[i])
        want[i] = size
        return want
    except Exception:  # noqa: BLE001 - a hint only
        return None


def size_way(session, name: str, line: Optional[str] = None, tools: Sequence[str] = ()) -> Optional[str]:
    """The size line that sets an object's sides outright, for the fit / scale guard (ops.transform.size_sentence):
    with the line refused, the sides it would have given ('To set its size outright: size rail 2.5,0.1,0.1 (it is
    1x0.1x0.1m now)'); without, its size now to change. '; through the c3d tool' in the brackets when size is no
    tool this run. None when there is no size command or no such object."""
    if "size" not in R.COMMANDS or not name or name.lower() in ("all", "*", "everything"):
        return None
    from .ops import transform as T
    try:
        s = T.size_sentence(session.scene, name, _size_want(line, session) if line else None)
    except Exception:  # noqa: BLE001 - a hint only
        return None
    if not s:
        return None
    return s[:-1] + "; through the c3d tool)" if "size" not in tools and s.endswith(")") else s


def _size_cmds(done: Sequence[str]) -> List[str]:
    """The commands among fit, scale and size that made these changes, in that order ('fit and scale')."""
    used = {_cmd_name(x) for x in done}
    return [c for c in SIZE_CMDS if c in used] or sorted(used)


def _sizes(done: Sequence[str]) -> int:
    """How many of these lines are size lines (size has a count of its own: the way out the fit/scale refusal names)."""
    return sum(1 for x in done if _cmd_name(x) == "size")


def limit_text(ekey: Tuple[str, str], done: Sequence[str], line: str, session, tools: Sequence[str] = (),
               said: Sequence[str] = (), request: str = "") -> str:
    """The refusal of a change past the edit limit. For fit, scale and size on one object (one count): the
    commands that changed it (and that they share one count, when this line's command is not among them) and,
    while size's own count allows it, the size line that sets it outright (README 6: the fence's rail stayed 1 m long
    when the fourth 'scale rail 2.5,1,1' was refused with no way out). For a fourth move by an offset: the placement
    that still runs (the one a result offered on the face the request names, said: this run's results), as size is
    for fit and scale."""
    who = ekey[1] or "the scene"
    if ekey[0] == "move":
        place = _placing(line)
        done = [x for x in done if _placing(x) == place]
    times = "once" if len(done) == 1 else f"{len(done)} times"
    what = ekey[0]
    end = "Answer now with what is done."
    again = "it would change it again from where it is now"
    if ekey[0] == "move" and not place:         # (an offset adds to where it is; a placement puts it in one place)
        offer = _offered_move(ekey[1], said, request)
        end = (f"{offer} still runs (it puts {who} in one place); else answer now with what is done." if offer else
               "A move --to a point or --onto another object still runs; else answer now with what is done.")
    elif ekey[0] == "move":
        what, again = "move --to or --onto", "a fourth would move it again"
    elif ekey[0] == "upaxis":                   # the fix the limit still allows (upside down: -z)
        end = (f"If it stands on its head now: upaxis {ekey[1] or '<obj>'} -z (that one runs); "
               f"else answer now with what is done.")
    elif ekey[0] == SIZE_KEY:
        cmds, me = _size_cmds(done), _cmd_name(line)
        what = _and(cmds)
        if me not in cmds:                      # ('fit rock 2 height' after three scales: one count)
            share = [c for c in SIZE_CMDS if c in set(cmds) | {me}]
            again = f"{_and(share)} share one count: this {me} would change it again from where it is now"
        way = size_way(session, ekey[1], line, tools) if me != "size" and _sizes(done) < MAX_EDITS else None
        if way:
            end = f"{way}. Else answer now with what is done."
    return (f"not run: {what} already changed {who} {times} in this request ({_cut('; '.join(done), 160)}), and "
            f"{again}. {end}")


def third_change_text(ekey: Tuple[str, str], done: Sequence[str], session, tools: Sequence[str] = (),
                      said: Sequence[str] = (), request: str = "") -> str:
    """The note after the third change by one command (fit, scale and size: together) to one object. fit and scale
    share the count, so both are named; size too once its own three are used. move: offset moves and placements
    count apart, and after the third offset move the placement that still runs is named (the one a result offered)."""
    who = ekey[1] or "the scene"
    if ekey[0] == "move" and done and not _placing(done[-1]):
        offer = _offered_move(ekey[1], said, request)
        return (f"move has now moved {who} by an offset {MAX_EDITS} times in this request; another move by an offset "
                f"on it will not run. " + (f"{offer} still runs (it puts it in one place). " if offer else
                                           "A move --to a point or --onto another object still runs. ") +
                "If the request is done, answer now")
    if ekey[0] == "move":
        return (f"move has now put {who} in place {MAX_EDITS} times in this request; another move --to or --onto on it "
                f"will not run. If the request is done, answer now")
    if ekey[0] != SIZE_KEY:
        return (f"{ekey[0]} has now changed {who} {MAX_EDITS} times in this request; another {ekey[0]} on it will "
                f"not run. If the request is done, answer now")
    cmds = _size_cmds(done)
    sizes = _sizes(done)
    blocked = ["fit", "scale"]
    if sizes >= MAX_EDITS:
        blocked = ["size"] + blocked
    way = size_way(session, ekey[1], None, tools) if sizes < MAX_EDITS else None
    return (f"{_and(cmds)} {'has' if len(cmds) == 1 else 'have'} now changed {who} {MAX_EDITS} times in this "
            f"request; another {_and(blocked, 'or')} on it will not run. " + (f"{way}. " if way else "") +
            "If the request is done, answer now")


def gate(line: str, session, request: str) -> Optional[str]:
    """'not run: ...' for a call that would undo the request's own result, else None: a fit, scale or size when
    the request asks for no size change (qwen3.5:2b resized an upright statue with fit after fit), a 'normals
    flip' that would turn a closed, outward mesh inside out when the request does not say flip (it cycled
    recalc / flip / smooth / flat), and 'center X z' on an object that stands on the floor the request puts it on
    (its middle at z=0 sinks half of it). (In a build, named_size_gate: one that takes a part off its named size.)"""
    got = _parsed(line, session.scene)
    if got is None:
        return None
    cmd, kw = got
    if cmd.name in SIZE_CMDS and not asks_for_size(request):
        return (f"not run: the request asks for no size change, and {cmd.name} changes the size. Do only what the "
                f"request asks; if it is done, answer now in one sentence.")
    if cmd.name == "center":
        on = _center_on_floor(line, session, request)
        if on is not None and on[1] == "z":     # (the middle at z=0: half of it under the floor)
            return (f"not run: {on[0].name} stands on the floor, as the request asks, and center {on[0].name} z would "
                    f"put its middle at z=0, half of it under the floor. If the request is done, answer now in one "
                    f"sentence.")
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


# The turn a request gives ('turn it half a turn (180 degrees)', 'a quarter turn', 'rotate it 90 degrees').
_DEGREES_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:degrees?|deg\b|°)|\b(half|quarter)[- ](?:a\s+)?turn\b|"
                         r"\b(half|quarter) of a turn\b", re.I)
# A model the request says lies or is to be stood up: upaxis is its fix ('The statue fell over. Stand it up').
_STAND_UP_RE = re.compile(r"\bstand(?:s|ing)?\s+(?:\w+\s+){0,3}?up(?:right)?\b|\b(?:upright|fell|fallen|tipped|"
                          r"toppled|knocked over|falls over|lying|lies|lay|laid)\b", re.I)


def turn_angles(request: str) -> List[float]:
    """The angles a request turns by, in degrees ('half a turn (180 degrees)' -> [180]); [] when it names none."""
    out: List[float] = []
    for m in _DEGREES_RE.finditer(str(request)):
        word = (m.group(2) or m.group(3) or "").lower()
        a = float(m.group(1)) if m.group(1) else 180.0 if word == "half" else 90.0
        if a % 360 and a not in out:
            out.append(a)
    return out


# 'faces the wrong way', 'points the other way': which way it faces now, not a facing to make ('face the camera').
_WRONG_WAY_RE = re.compile(r"\b(?:fac(?:e|es|ed|ing)|point(?:s|ed|ing)?|look(?:s|ed|ing)?|aim(?:s|ed|ing)?)\s+"
                           r"(?:the\s+)?(?:wrong|other|opposite)\s+(?:way|direction)\b", re.I)
_FACE_TO_RE = re.compile(r"\bfac(?:e|es|ing)\s+(?:to(?:wards?)?\s+)?(?:the\s+)?(?:camera|viewer|front|back|left|right|"
                         r"forwards?|[+-]?[xyz]\b)", re.I)
_LEVEL_AXIS_RE = re.compile(r"\b(?:about|around|along|on|over)\s+(?:the\s+|its\s+)?(?:[xy]|horizontal)(?:[- ]?axis)?\b|"
                            r"\b[xy][- ]axis\b", re.I)


def turn_given(request: str) -> bool:
    """The request gives the turn that sets which way a model faces, so face (which turns it its own way about z) is
    no command it points at: 'The rifle faces the wrong way: turn it half a turn (180 degrees) about the vertical
    axis'. A wrong facing, an angle, no facing to make ('make it face the camera') and no turn about a level axis."""
    r = str(request)
    return bool(turn_angles(r) and _WRONG_WAY_RE.search(r) and not _FACE_TO_RE.search(r) and
                not _LEVEL_AXIS_RE.search(r))


def _rotate_turns(kw: Dict[str, Any]) -> Dict[str, float]:
    """A rotate's turns per axis from its parsed words: 'z 180' -> {'z': 180}, '0,0,180' -> {'z': 180} (a turn of 0
    left out), '180' -> {'z': 180} (a bare angle turns about z)."""
    text = f"{kw.get('axis') or ''} {kw.get('degrees') if kw.get('degrees') is not None else ''}".lower()
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]
    vec = re.search(r"(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)", text)
    if vec:
        return {a: float(v) for a, v in zip("xyz", vec.groups()) if float(v) % 360}
    axis = (re.findall(r"\b[xyz]\b", text) or ["z"])[0]
    return {axis: nums[0]} if len(nums) == 1 else {}


def turned_already(line: str, session, request: str, steps: Sequence["Step"]) -> Optional[str]:
    """'not run: ...' for a turn that would undo the one a rotate of this run made by the angle the request gives: face
    (it turns about z) after such a turn about z (hydra:1.0 ran 'rotate rifle z 180 --about origin', right, then
    'face rifle auto', since the request says it 'faces the wrong way', which turned it back), and upaxis (it turns
    about x or y: never undoes a turn about z) after such a turn about x or y, unless the request says the model lies
    or is to be stood up ('it fell over: stand it up')."""
    angles = turn_angles(request)
    cmd = _cmd_name(line)
    req = str(request)
    if not angles or cmd not in ("face", "upaxis") or (cmd == "upaxis" and (
            any(w in req.lower() for w in CORE_WORDS["upaxis"]) or _STAND_UP_RE.search(req) or _POSE_RE.search(req))):
        return None
    got = _parsed(line, session.scene)
    if got is None:
        return None
    who = _obj_name(session.scene, got[1].get("obj"))
    axes = ("x", "y") if cmd == "upaxis" else ("z",)
    for s in reversed(list(steps)):
        if not (_ran(s) and s.changed and _cmd_name(s.line) == "rotate"):
            continue
        rp = _parsed(s.line, session.scene)
        if rp is None or _obj_name(session.scene, rp[1].get("obj")) != who:
            continue
        turns = {a: abs(d) % 360 for a, d in _rotate_turns(rp[1]).items() if a in axes}
        hit = next((a for a in angles if any(abs(d - a % 360) < 1e-6 for d in turns.values())), None)
        if hit is not None:
            return (f"not run: '{s.line}' turned {who} {hit:g} degrees already, as the request asks, and {cmd} would "
                    f"turn it again. If the request is done, answer now in one sentence.")
    return None


def edit_key(line: str, session) -> Optional[Tuple[str, str]]:
    """(command, object) for a call that changes one object in place (rotate, fit, normals, denoise ...), or
    (command, '') for one without an object (lights, world, cammove); None for calls that make something new.
    fit, scale and size share one key, (SIZE_KEY, object). The object is its name in the scene, however the line
    calls it ('Rock', or 'asset' for the crate its file called that: Scene.get), so one object has one key."""
    got = _parsed(line, session.scene)
    if got is None:
        return None
    cmd, kw = got
    if not cmd.mutates or cmd.name in CREATES:
        return None
    arg = next((a.name for a in cmd.args if a.type == "obj"), None)
    return (SIZE_KEY if cmd.name in SIZE_CMDS else cmd.name), (_obj_name(session.scene, kw.get(arg)) if arg else "")


def _obj_name(scene, word: Any) -> str:
    """The scene name of the object a word names (any case, or its file's name for it), else the word lower-cased
    ('all' stays 'all')."""
    w = str(word or "").strip()
    if not w or w.lower() in ("all", "*", "everything"):
        return w.lower()
    try:
        return scene.get(w).name
    except Exception:  # noqa: BLE001 - a guard only
        return w.lower()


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
_LEN_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(mm|cm|m|met(?:re|er)s?|(?:centi|milli)met(?:re|er)s?)\b", re.I)
# '1.5 times as tall as', 'twice as high as', 'half as tall as', '2 times taller than' (wagon-scale: both 4B models
# read '1.5 times as tall as the 1.86 m characters' as 'scale wagon 1.5')
_TIMES_RE = re.compile(r"\b(?P<n>\d+(?:[.,]\d+)?|twice|half|two|three|four|five|six|ten)\s*(?:times|x)?\s+as\s+"
                       r"(?P<adj>tall|high|wide|long|deep)\s+as\b|"
                       r"\b(?P<n2>\d+(?:[.,]\d+)?|two|three|four|five|six|ten)\s*(?:times|x)\s+"
                       r"(?P<adj2>tall|high|wid|long|deep)er\s+than\b", re.I)
_TIMES_WORDS = {"twice": 2.0, "half": 0.5, "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0, "six": 6.0,
                "ten": 10.0}
# Words before a multiplier, in its sentence, that make it the size to reach ('the wagon should be 1.5 times as tall
# as them', 'make the gate three times as high as the door'); without them it only says how things are ('The tree
# is twice as tall as the 2 m house; make the house red.').
_TARGET_RE = re.compile(r"\b(?:should|must|needs?\s+to|has\s+to|have\s+to|to)\s+be\b|\b(?:make|makes|making|scale|"
                        r"scaled|scaling|resize|resized|set|grow|shrink|enlarge|stretch)\b|"
                        r"\bso\s+(?:that\s+)?(?:it|they)\s+(?:is|are|stands?)\b|\bbecomes?\b", re.I)


def _target_clause(text: str, at: int) -> bool:
    """The words of its sentence before position at set a size to reach (_TARGET_RE)."""
    head = text[:at]
    cut = max((m.end() for m in re.finditer(r"[;!?]|\.(?=\s)", head)), default=0)
    return bool(_TARGET_RE.search(head[cut:]))


class SizeSpec(NamedTuple):
    """The one size a request asks for: value metres, word (tall, high, wide, long, deep), and for a size worked out
    from another ('1.5 times as tall as the 1.86 m characters'): how ('1.5 x 1.86 m'), times (1.5) and ref (1.86);
    at: where its words start in the request."""
    value: float
    word: str
    how: str = ""
    times: float = 1.0
    ref: float = 0.0
    at: int = 0


def _metres(num: str, unit: str) -> float:
    u = unit.lower()
    return float(num.replace(",", ".")) * (0.001 if u.startswith(("mm", "milli")) else
                                           0.01 if u.startswith(("cm", "centi")) else 1.0)


def _plain_spec(specs: Sequence[Any], text: str = "") -> Optional[SizeSpec]:
    """The request's one plain size ('2 metres tall'), or None for none or several; of several, the one size to reach
    when the others only say how things are ('... a character about 1.83 m tall. Make it 1.6 m tall': 1.6)."""
    if len(specs) > 1 and text:
        specs = [s for s in specs if _target_clause(text, s.start())]
    if len(specs) != 1:
        return None
    m = specs[0]
    try:
        v = _metres(m.group(1), m.group(2))
    except ValueError:
        return None
    return SizeSpec(v, m.group(3).lower(), "", 1.0, v, m.start()) if v > 0 else None


def _size_spec_ex(request: str) -> Optional[SizeSpec]:
    """The one size a request names ('2 metres tall' -> 2.0 tall), or works out: 'N times as ADJ as' / 'N times
    ADJer than' / 'twice' / 'half' after words that set a size to reach (_target_clause: 'the wagon should be', 'make
    it'; 'the tree is twice as tall as the house' sets none) times a length right after it ('the 1.86 m characters')
    or the request's one other size of that dimension ('the characters are 1.86 m tall and the wagon should be 1.5
    times as tall as them' -> 2.79 tall); a multiplier with no length to work from leaves the one plain size ('Make
    the post 2 m tall and the rail twice as long as the post' -> 2 tall). None for none, several (another target
    size, two multiplier phrases), or a letter height ('letters 0.5 m tall' is no object's size)."""
    text = str(request)
    if re.search(r"\b(letters?|text|words?)\b", text, re.I):
        return None
    specs = list(_SPEC_RE.finditer(text))
    times = [t for t in _TIMES_RE.finditer(text) if _target_clause(text, t.start())]
    try:
        if not times:
            return _plain_spec(specs, text)
        if len(times) > 1:
            return None
        t = times[0]
        word = (t.group("n") or t.group("n2")).lower()
        n = _TIMES_WORDS.get(word) or float(word.replace(",", "."))
        adj = (t.group("adj") or t.group("adj2")).lower()
        adj = "wide" if adj == "wid" else adj
        ref = _LEN_RE.search(text, t.end(), t.end() + 40)
        if ref is not None:
            own = next((s for s in specs if s.start() == ref.start()), None)
            if own is not None and _SPEC_AXIS[own.group(3).lower()] != _SPEC_AXIS[adj]:
                return None                         # ('... as tall as them and 3 m long': another target size)
            m_val, used = _metres(ref.group(1), ref.group(2)), ref.span()
        else:
            same = [s for s in specs if _SPEC_AXIS[s.group(3).lower()] == _SPEC_AXIS[adj]]
            if len(same) != 1:
                return _plain_spec(specs, text)     # (no length to work from: the one plain size, as before)
            m_val, used = _metres(same[0].group(1), same[0].group(2)), same[0].span()
        if any(not (s.start() < used[1] and used[0] < s.end()) for s in specs):
            return None                             # another target size named too
    except ValueError:
        return None
    if not (n > 0 and m_val > 0):
        return None
    return SizeSpec(round(n * m_val, 4), adj, f"{n:g} x {m_val:g} m", n, m_val, t.start())


def _size_spec(request: str) -> Optional[Tuple[float, str]]:
    """(metres, word) of the one size a request names or works out (_size_spec_ex)."""
    spec = _size_spec_ex(request)
    return None if spec is None else (spec.value, spec.word)


def _spec_for(spec: SizeSpec, request: str, scene, name: str) -> bool:
    """A size the request names belongs to this object: the scene's one visible geometry object, or its name (or
    plural) within 40 characters before the size words ('six posts, each 0.1 m square and 1 m tall' is the posts'
    height, never the rail's: qwen3.8 got 'fit rail 1 height' three times while shaping the fence's rail), never named
    there as a place ('standing on the floor (z=0), 1.8 m tall' is no floor's height)."""
    geo = [o for o in scene.objects.values() if o.kind in ("mesh", "points", "splats") and o.visible]
    if len(geo) == 1 and (not name or name.lower() in ("all", geo[0].name.lower())):
        return True
    if not name or name.lower() == "all":
        return False
    text = str(request)
    start = max(0, spec.at - 40)
    return any(not _PLACE_BEFORE_RE.search(text[max(0, start + m.start() - 20):start + m.start()])
               for m in re.finditer(r"(?<![\w.-])%ss?(?![\w-])" % re.escape(name), text[start:spec.at], re.I))


def fit_axis(line: str, session, request: str) -> Optional[Tuple[str, str]]:
    """A fit to the request's own number on another axis than the request's word ('2 metres tall', and qwen3.5:2b
    ran 'fit slab 2 longest': a wide slab came out 0.5 m tall) -> (the fit on the request's axis, note). Only for
    the object the size belongs to (_spec_for)."""
    spec = _size_spec_ex(request)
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
    value, word = spec.value, spec.word
    want = _SPEC_AXIS[word]
    axis = str(kw.get("axis") or "longest").lower()
    if abs(size - value) > 0.01 * value or axis == want or (want == "longest" and axis in ("x", "y", "z")):
        return None
    obj = str(kw.get("obj") or "")
    if not _spec_for(spec, request, session.scene, _obj_name(session.scene, obj)):
        return None
    return (f"fit {shlex.quote(obj)} {size:g} {want}" if obj else f"fit {size:g} {want}",
            f"read as {want}: the request says {value:g} m {word}")


def times_scale(line: str, session, request: str) -> Optional[Tuple[str, str]]:
    """'scale wagon 1.5' (one even factor) on the scene's one visible geometry object, when the factor is the
    request's multiplier ('1.5 times as tall as the 1.86 m characters') -> the fit to the size that works out
    ('fit wagon 2.79 height'), note. A second such scale reads as the same fit, so it never compounds."""
    spec = _size_spec_ex(request)
    if spec is None or not spec.how:
        return None
    got = _parsed(line, session.scene)
    if got is None or got[0].name != "scale" or got[1].get("local"):
        return None
    from .ops.transform import parse_factor_ex
    try:
        f, single = parse_factor_ex(str(got[1].get("factor")))
    except (C3DError, ValueError, TypeError):
        return None
    if not single or abs(abs(float(f[0])) - spec.times) > 1e-6:
        return None
    sc = session.scene
    geo = [o for o in sc.objects.values() if o.kind in ("mesh", "points", "splats") and o.visible]
    if len(geo) != 1 or _obj_name(sc, got[1].get("obj")) not in ("", "all", geo[0].name):
        return None
    o = geo[0]
    return (f"fit {shlex.quote(o.name)} {spec.value:g} {_SPEC_AXIS[spec.word]}",
            f"read as fit: the request asks for {spec.how} = {spec.value:g} m {spec.word}, not {spec.times:g} times "
            f"its own size")


_ON_FLOOR_RE = re.compile(r"\b(?:floor|ground)\b|\bz\s*=\s*0\b|\bstand(?:s|ing)?\b", re.I)


def _center_on_floor(line: str, session, request: str) -> Optional[Tuple[Any, str]]:
    """(the object, the axes typed) for 'center X <axes with z>' on one object that stands on the floor, when the
    request puts it there; else None."""
    if not _ON_FLOOR_RE.search(str(request)) or _cmd_name(line) != "center":
        return None
    try:
        toks = R.split_line(line)
    except C3DError:
        return None
    typed = " ".join(t.lower() for t in toks[1:])
    if not re.search(r"(?:^|[\s=])(?:xyz|xz|yz|z)(?:\s|$)", typed):
        return None
    got = _parsed(line, session.scene)
    axes = str(got[1].get("axes") or "").lower() if got is not None else ""
    if axes not in ("xyz", "xz", "yz", "z"):
        return None
    from .ops.transform import is_grounded, world_bounds
    from .scene import GEOMETRY_KINDS
    sc = session.scene
    word = str(got[1].get("obj") or "")
    try:                                            # (a group: each of its objects on the floor: 'center post* z')
        objs = sc.select(word, GEOMETRY_KINDS) if sc.is_group(word) else [sc.get(word)]
        boxes = [world_bounds(sc, [o]) for o in objs]
    except Exception:  # noqa: BLE001 - 'all', no such object: as typed
        return None
    if not objs or any(b is None or not is_grounded(b) for b in boxes):
        return None
    return (objs[0] if len(objs) == 1 else _Named(word), axes)


class _Named(NamedTuple):
    """A group word where an object's name is read (_center_on_floor: 'center post* xy')."""
    name: str


_OFFERED_TO_RE = re.compile(r"\bmove\s+'?([^\s']+)'?\s+--to\s+(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)")


def offset_point(line: str, session, said: str) -> Optional[Tuple[str, str]]:
    """'move X a,b,c' (an offset) whose numbers are a point (S9: qwen3.5:2b typed 'move table-top 0,0,0.725' three times
    after the fact offered 'move table-top --to 0,0,0.725', and the top went up to 2.2 m; and 'move snowman_nose
    0,-0.38,1.95' after the result said 'center 0,-0.38,1.95', which pushed the nose off the head): the last point a
    fact or an ask of this run offered for X (said: what the loop told the model), or X's centre as it is -> (the line
    with --to, a note). Never a direction ('up 0.5') or a move with --to or --onto."""
    got = _parsed(line, session.scene)
    if got is None or got[0].name != "move":
        return None
    kw = got[1]
    if kw.get("to") is not None or kw.get("onto") or not kw.get("offset"):
        return None
    nums = re.findall(r"-?\d+(?:\.\d+)?", str(kw["offset"]))
    if len(nums) != 3 or re.search(r"[a-z]", str(kw["offset"]), re.I):
        return None
    v = [float(x) for x in nums]
    if all(abs(x) < 1e-9 for x in v):
        return None
    from .ops.transform import world_bounds
    sc = session.scene
    try:
        o = sc.get(str(kw.get("obj") or ""))
        b = world_bounds(sc, [o])
    except Exception:  # noqa: BLE001 - 'all', a group, no such object: as typed
        return None
    if b is None:
        return None
    to = ",".join(_num_text(x) for x in v)
    offered = [m for m in _OFFERED_TO_RE.finditer(said or "") if m.group(1).lower() == o.name.lower()]
    if offered and all(abs(float(offered[-1].group(i + 2)) - v[i]) < 1e-6 for i in range(3)):
        return f"move {shlex.quote(o.name)} --to {to}", f"read as --to {to}: the point offered for {o.name}"
    c = [float(b[0][j] + b[1][j]) / 2 for j in range(3)]
    if sum(abs(x) > 1e-9 for x in v) >= 2 and all(abs(c[j] - v[j]) <= 0.01 for j in range(3)):
        # (two numbers at least: 'move box 0,0,0.5' raises a 1 m box at the origin by half its height, as typed)
        return (f"move {shlex.quote(o.name)} --to {to}",
                f"read as --to {to}: {o.name}'s centre is there already (a move by x,y,z adds them to where it is)")
    return None


def _offered_line(no: Optional[str]) -> Optional[str]:
    """The line a refusal offers in the place of the one refused: the text after its last ': ' when that is a size,
    fit, scale or move line ('...: size post1..post6 0.1,0.1,1', '... above the floor: move table-top --to
    0.6,0.4,0.725'); None for one that offers none ('..., as leg-2 is now.')."""
    if not no or ": " not in no:
        return None
    tail = no.rsplit(": ", 1)[1].strip().rstrip(".")
    if " would " in tail or tail.endswith(" now") or not re.match(r"(?:size|move|fit|scale)\s+\S", tail):
        return None
    return tail


def gate_again(line: str, session, request: str, made: Optional[set], refused: set,
               edits: Dict[Tuple[str, str], List[str]], parts: set = frozenset()) -> Optional[Tuple[str, str]]:
    """A line named_size_gate refused earlier in the run, sent again, or another resize of a part it refused one of
    (parts; S10: qwen3.5:2b sent 'scale post1..post6 10' four times after its refusal offered 'size post1..post6
    0.1,0.1,1', and the fence stopped on the repeats; S12: 'scale leg-1 0.7', then 'scale leg-1 1.4') -> (the line the
    refusal offers, a note), when it offers one that may run (never --force, nor one the edit limit refuses)."""
    if _norm_line(line) not in refused:
        got = _parsed(line, session.scene)
        if got is None or got[0].name not in SIZE_CMDS or str(got[1].get("obj") or "").lower() not in parts:
            return None
    fix = _offered_line(named_size_gate(line, session, request, made))
    if fix is None or _forced(fix) or _refused_by_limit(fix, session, edits):
        return None
    return fix, f"read as {fix}: sent again after its refusal, so the line it offered, the request's size"


def center_floor(line: str, session, request: str) -> Optional[Tuple[str, str]]:
    """'center X xyz' (or xz, yz) on an object that stands on the floor, when the request puts it there (hydra:1.0
    ran 'ground rock' then 'center rock xyz', which sank half of it) -> 'center X xy' (x, y): the part of the line
    that keeps it on the floor, and a note. ('center X z' moves nothing sideways: gate says why it does not run.)"""
    got = _center_on_floor(line, session, request)
    if got is None or got[1] == "z":
        return None
    o, axes = got
    return f"center {shlex.quote(o.name)} {axes.replace('z', '')}", \
        f"read as {axes.replace('z', '')}: the request puts it on the floor"


# recipe out=<file>: a recipe's out is a folder ('out=crate_low.glb' made a folder of that name). The forms models
# type for the file a recipe should write; file=/name= and a bare name only when it is the file the request names.
_OUT_KEYS = ("out", "output", "out_file", "outfile", "output_file", "save", "save_as", "saveas", "export",
             "export_as", "export_file", "dest", "destination", "to", "as")
_ONE_FILE_PY = ("logo",)                     # .py recipes that write one model file into their out folder
# a model file name: what export writes, or a format it cannot write (file_ops.NO_WRITE: crate_low.fbx is written as
# crate_low.glb, by export and by a recipe given out=crate_low.fbx)
_MODEL_NAME_RE = re.compile(r"[^\s=]+\.(?:glb|gltf|obj|ply|stl|spz|splat|fbx|usd|usda|usdc|usdz|abc|blend|dae|3ds|x3d|"
                            r"wrl|3mf|max|ma|mb|c4d|lwo|dxf)$", re.I)


def _one_model_file(rec) -> bool:
    """A recipe with an out folder that writes one model file there (a .c3d with one 'export {out}/...' line that is
    no Mixxer file, or logo)."""
    if rec.param("out") is None:
        return False
    if rec.kind == "py":
        return rec.name in _ONE_FILE_PY
    ex = [ln.strip() for ln in str(rec.body or "").splitlines() if ln.strip().lower().startswith(("export ", "write "))]
    return len(ex) == 1 and len(ex[0].split()) > 1 and ex[0].split()[1].startswith("{out}/") and \
        " mixxer" not in ex[0].lower()


def recipe_out(line: str, session, request: str) -> Optional[Tuple[str, str]]:
    """A recipe that writes one model file, given a file to write (out=crate_low.glb, output=, or file= / a bare
    name that is the file the request names) -> (line, note): out=<file> where recipes take a file there
    (OUT_FILE_EXTS); else the recipe without it (its out is a folder: out=crate_low.glb made a folder of that name),
    and the note names the export that writes the file. Nothing is exported here: the recipe may fail, work on
    another object than the file holds, or come before the rest of the job; the files the request names are
    checked when the model answers (asked_files)."""
    if _cmd_name(line) != "recipe":
        return None
    from .ops import recipes as RC
    try:
        toks = R.split_line(line)
        rec = RC.get_recipe(toks[1]) if len(toks) > 1 else None
    except C3DError:
        return None
    if rec is None or not _one_model_file(rec):
        return None
    sc = session.scene
    low = {f.lower() for f in asked_files(request)}
    names = R._object_words(sc) if hasattr(R, "_object_words") else {n.lower() for n in sc.objects}
    found = RC.findable(session)
    keep: List[str] = []
    typed: List[str] = []
    for t in toks[2:]:
        key, eq, val = t.partition("=")
        if not eq:
            key, val = "", t
        base = os.path.basename(os.path.expanduser(val)).lower()
        if _MODEL_NAME_RE.match(val) and base not in names and not found(val) and \
                ((eq and _key_of(key) in _OUT_KEYS) or base in low):
            typed.append(t)
            continue
        keep.append(t)
    if not typed:
        return None
    name = typed[-1].partition("=")[2] if "=" in typed[-1] else typed[-1]
    head = " ".join(["recipe", shlex.quote(rec.name)] + [shlex.quote(t) for t in keep])
    if getattr(RC, "OUT_FILE_EXTS", None):                     # (recipes that write out=<file> themselves)
        return f"{head} {shlex.quote('out=' + name)}", f"read as out={name}: the file the call names"
    return head, (f"left out {typed[-1]}: a recipe's out is a folder and it writes its own file name. To write "
                  f"{os.path.basename(name)}: export {shlex.quote(name)} once the job is done")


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
# upright). Done.' after a result offered that line, without calling it). The line with its options ('move nose
# --onto top_sphere --side front', 'rotate rock z 90 --about 1,0,0'); a ',' or '.' after a word ends it.
_LINE_IN_TEXT_RE = re.compile(r"\b(?:upaxis|face|rotate|ground|center|fit|scale|size|export|denoise|normals|decimate|"
                              r"move|recipe|clean|cut)\s+[\w.*-]*[\w*](?:\s+[-\w.,%*]*[\w%*]){0,6}", re.I)
CLAIM_HINT = ("Your answer names '{line}', which has not run. If it is needed, call it now; else answer again "
              "without it.")
# Markdown italics around words ('I ran *upaxis statue -z*.', '*Done: upaxis statue -z*'): a '*' that opens after a
# space and one that closes before one; never a wildcard's '*' ('move rail --onto post*', '--onto leg*,post'). Bold
# ('**...**') goes first: a wildcard is never doubled.
_EMPHASIS_RE = re.compile(r"(?<![\w*])\*(?=[^\s*])([^*\n]*?[^\s*])\*(?![\w*])")


def unrun_claim(answer: str, steps: Sequence["Step"]) -> Optional[str]:
    """A command line the answer names that a result of this run offered (after ': ', 'use ', 'try ' or '(') but no
    step ran, else None: the longest such form, never one cut before or inside one of its options ('move nose --onto
    top_sphere' of '... --side front', '... --side' with no side) nor one that does not read. A shorter form of a line
    that ran is that line ('I used move nose --onto top_sphere' after '... --side front' ran: no claim)."""
    ran = [_norm_line(x.line) for x in steps if _ran(x)]
    said = "\n".join(x.message for x in steps).lower()
    text = _EMPHASIS_RE.sub(r"\1", str(answer or "").replace("**", ""))     # (markdown: never part of the line)
    for m in _LINE_IN_TEXT_RE.finditer(text):
        words = m.group(0).split()
        then = (text[m.end():].split() or [""])[0]
        least = 2 if words[0].lower() in ("ground", "face", "center") else 3
        for n in range(len(words), least - 1, -1):  # the longest form a result offers ('upaxis statue -z')
            cand = " ".join(words[:n])
            if (words[n] if n < len(words) else then).startswith("--") or _parsed(cand) is None:
                continue                            # (cut before one of its options, or no whole line)
            low = cand.lower()
            if any(r == _norm_line(cand) or r.startswith(_norm_line(cand) + " ") for r in ran):
                break                               # (it ran)
            if re.search(r"(?:: |\buse |\btry |\brun |\()" + re.escape(low) + r"(?![\w*-]|[,.]\w|\.\.)", said):
                # (the whole line offered: never the head of '--onto post,post_6', 'post..post_6' or 'post*')
                return cand
    return None


def _forced(line: str) -> bool:
    """A line with --force: it runs past a refusal (cut's guard, ground's), so the loop never runs it for a model."""
    return any(t.lower() == "--force" or t.lower().startswith("--force=") for t in str(line).split())


def _straight(text: str) -> str:
    """Curly apostrophes (U+2019, U+2018) as straight ones: 'I\u2019ll add' is 'I'll add'."""
    return str(text).replace("\u2019", "'").replace("\u2018", "'")


def says_undone(answer: str) -> bool:
    """The answer says a part is not done yet (_UNDONE_RE: 'Camera not added yet', "the camera hasn't been added yet",
    'the light still needs to be warm', 'Next, I will add the camera', 'TODO: the light'), in a sentence that is no
    question or offer ('If you want, I will add a floor.') and words no negation makes none (_undone_said: 'There are no
    remaining steps', 'Remaining: none'); hint text it copied left out (clean_answer)."""
    for s in re.split(r"(?<=[.!?;\n])\s+", _straight(clean_answer(answer))):
        if "?" in s or re.search(r"\b(?:if|would you|let me know|can also|could also)\b", s, re.I):
            continue
        if any(_undone_said(s, m) for m in _UNDONE_RE.finditer(s)):
            return True
    return False


def _undone_said(s: str, m: "re.Match[str]") -> bool:
    """The undone words at m say a part is left to do: no negation among the three words before them in their clause
    ('There are no remaining steps', 'nothing is still missing') or right after them ('Remaining: none', 'I will add
    nothing else'), no could-not ('I could not complete it', "I can't finish it": a failure said, as an answer), and no
    'not done anything'."""
    head = s[:m.start()]
    clause = head[max((x.end() for x in _CLAUSE_RE.finditer(head)), default=0):]
    if _UNDONE_NO_RE.search(" ".join(clause.split()[-3:])) or _UNDONE_NONE_RE.match(s, m.end()):
        return False
    if re.match(r"not|n't", m.group(0), re.I) and re.search(r"\b(?:could|can|ca|couldn)\s*$", head, re.I):
        return False
    return not (m.group("fin") and re.match(r"\s+(?:anything|any\s+more|anymore|else|more)\b", s[m.end():], re.I))


SIZE_TOL = 0.01        # a size the request names is met within 1% (the bench checks 1.8 m tall within 0.03 m)

# A size the request names as one to reach for an object the scene has (_size_subject: size_lack, size_note). Its
# clause sets a size (_target_clause, or 'turn it into ...': rig-static's 'Turn it into one static mesh ..., 1.8 m
# tall'); it is no size that only says how things are: in brackets ('(the crate is 1 m tall)'), after is or are
# ('the crate, which is 1 m tall'; 'so it is 2 m tall' sets one), or before its noun ('the 1 m tall crate', 'a 2 m
# tall box': _ATTRIB_RE).
_INTO_RE = re.compile(r"\bturn(?:s|ed|ing)?\s+(?:it|them|(?:the\s+)?[\w-]+)\s+into\b", re.I)
_HEDGE = r"(?:about|around|roughly|approximately|exactly|nearly|almost|just|over|under|at\s+least|at\s+most)"
_ATTRIB_RE = re.compile(r"\b(?:a|an|the|this|that|these|those|its|their|his|her|our|my|your|each|every|another|one|"
                        r"two|three|four|five|six|seven|eight|nine|ten)\s+(?:" + _HEDGE + r"\s+)?$", re.I)
_STATED_RE = re.compile(r"(?:\b(?:is|are|was|were|being)|'s)\s+(?:" + _HEDGE + r"\s+)?$", re.I)
_SO_IS_RE = re.compile(r"\b(?:so|sure|ensure)\s+(?:that\s+)?(?:it|they|(?:the\s+)?[\w-]+)\s+(?:is|are)\s+(?:" + _HEDGE +
                       r"\s+)?$", re.I)
_OBJECT_TAG_RE = re.compile(r"\(\s*object\s+([^\s()]+)\s*\)", re.I)
_PRONOUN_RE = re.compile(r"(?<![\w'-])(?:it|them|they)(?![\w'-])", re.I)


def _request_subject(request: str, scene, geo: Sequence[Any]) -> Optional[str]:
    """The object a request's 'it' is: the one it tags ('The character (object character) ...'), else the one object
    it names (never as a place: 'put it on the floor'), else the scene's one visible geometry object; else None."""
    names = {o.name for o in geo}
    tag = _OBJECT_TAG_RE.search(str(request))
    if tag is not None:
        name = _obj_name(scene, tag.group(1))
        return name if name in names else None
    named = [n for n in _named_objects(request, scene) if n in names]
    if named:
        return named[0] if len(named) == 1 else None
    return geo[0].name if len(geo) == 1 else None


def _size_subject(request: str, scene, spec: "SizeSpec") -> Optional[str]:
    """The object the request's size is to reach (size_lack, size_note; RR1): a size in words that set one, never in
    brackets, after is / are, or before its noun (see _INTO_RE); its object the last one the clause names before the
    size words, never as a place ('standing on the floor (z=0), 1.8 m tall' is no floor's height), or for 'it' the
    request's subject (_request_subject: 'Turn it into ...' in 'The character (object character) ...'). None when that
    is not plain ('them', no object named)."""
    text = str(request)
    head = text[:spec.at]
    cut = max((m.end() for m in re.finditer(r"[;!?]|\.(?=\s)", head)), default=0)
    clause = head[cut:]
    if not (_target_clause(text, spec.at) or _INTO_RE.search(clause)) or head.count("(") > head.count(")") or \
            _ATTRIB_RE.search(head) or (_STATED_RE.search(head) and not _SO_IS_RE.search(head)):
        return None
    geo = [o for o in scene.objects.values() if o.kind in ("mesh", "points", "splats") and o.visible]
    if not geo:
        return None
    hits: List[Tuple[int, str]] = []
    for w in (R._object_words(scene) if hasattr(R, "_object_words") else {n.lower() for n in scene.objects}):
        for m in re.finditer(r"(?<![\w.-])%s(?:s|es)?(?![\w-])" % re.escape(w), clause, re.I):
            if _PLACE_BEFORE_RE.search(clause[max(0, m.start() - 20):m.start()]):
                continue                            # (a place: 'on the floor')
            try:
                o = scene.get(w)
            except C3DError:
                continue
            if o in geo:
                hits.append((m.start(), o.name))
    hits += [(m.start(), m.group(0).lower()) for m in _PRONOUN_RE.finditer(clause)]
    if not hits:
        return None
    _, last = max(hits)
    if last == "it":
        return _request_subject(text, scene, geo)
    return None if last in ("them", "they") else last


class SizeGap(NamedTuple):
    """An object whose size is not the one size the request names (size_gap): its name, the side's size now, all
    three sides, the request's size and word, how it was worked out, and the line that sets it."""
    obj: str
    got: float
    dims: Tuple[float, float, float]
    value: float
    word: str
    how: str
    fix: str


def size_gap(session, request: str, target: str = "", fit_ok: bool = True, size_ok: bool = True,
             tools: Sequence[str] = (), plain: bool = False, pick: bool = False) -> Optional[SizeGap]:
    """The object the request's one size belongs to (_spec_for: the scene's one object, or the one named next to the
    size words; target: that one only) when that side is more than SIZE_TOL off the size the request names or works
    out, with the line that sets it: for a box add made (_boxy; not when the request keeps its proportions) the size
    line with only the request's side set, for any other shape the fit, or once fit and scale have used their count
    on it (fit_ok False) the size line the fit would give (' (through the c3d tool)' when size is no tool this run,
    unless plain: a line to type as it is); None when no line that runs sets it (size's own count used). With pick,
    the object the size is to reach (_size_subject; a target given: that one, already picked so)."""
    from .scene import GEOMETRY_KINDS
    spec = _size_spec_ex(request)
    if spec is None:
        return None
    value, word = spec.value, spec.word.lower()
    try:
        sc = session.scene
        geo = [o for o in sc.objects.values() if o.kind in GEOMETRY_KINDS and o.visible]
        if pick:                                    # (the one the size words are to reach)
            name = target if target not in ("", "all") else _size_subject(request, sc, spec)
            objs = [o for o in geo if name and o.name == name]
        else:
            objs = geo if target in ("", "all") else [o for o in geo if o.name.lower() == str(target).lower()]
        if len(objs) != 1 or value <= 0 or not (pick or _spec_for(spec, request, sc, objs[0].name)):
            return None
        o = objs[0]
        b = sc.bounds(o)
        d = b[1] - b[0]
    except Exception:  # noqa: BLE001 - facts only
        return None
    axis = _SPEC_AXIS[word]
    i = {"height": 2, "width": 0, "depth": 1}.get(axis, int(d.argmax()))
    got = float(d[i])
    if abs(got - value) <= SIZE_TOL * value:
        return None
    fix = f"fit {o.name} {value:g} {axis}"
    boxy = _boxy(o) and "size" in R.COMMANDS and not _EVEN_RE.search(str(request))
    if boxy or not fit_ok:                          # (a box's other sides kept; a fit that would not run: the size
        if not size_ok or "size" not in R.COMMANDS:  # line that does)
            return None
        from .ops.transform import size_line
        want = [float(x) for x in d]
        if boxy:
            want[i] = value
            sq = re.search(r"(\d+(?:[.,]\d+)?)\s*(mm|cm|m|met(?:re|er)s?)\s+square\b",
                           str(request)[max(0, spec.at - 40):spec.at], re.I)
            if sq:                                  # ('each 0.1 m square and 1 m tall': the other two sides too)
                want = [value if k == i else _metres(sq.group(1), sq.group(2)) for k in range(3)]
        else:                                       # (what the fit gives: a ball stays round)
            want = [x * value / got for x in want] if got > 1e-12 else want
        fix = size_line(o.name, want) + ("" if plain or "size" in tools else " (through the c3d tool)")
    return SizeGap(o.name, got, (float(d[0]), float(d[1]), float(d[2])), value, word, spec.how, fix)


def size_notes(session, request: str, target: str, fit_ok: bool = True, size_ok: bool = True,
               tools: Sequence[str] = ()) -> List[str]:
    """After a fit, scale or size: a fact when the object's size is not the one size the request names or works
    out ('2 metres tall' but qwen3.5:2b ran 'fit slab 2 longest': the slab came out 0.5 m tall; '1.5 times as tall
    as the 1.86 m characters': 2.79 m, never 1.86), with the command that sets it (size_gap: for a box add made the
    size line with only the request's side set, gemma's 0.4x4x0.1 m floor: size floor 4,4,0.1, its fit made 4x40x1 m;
    for any other shape the fit; or the size line once fit and scale have used their count on it), or nothing when no
    line that runs keeps it right. Only for the object the size belongs to."""
    gap = size_gap(session, request, target or "", fit_ok, size_ok, tools)
    if gap is None:
        return []
    d = gap.dims
    how = f" ({gap.how})" if gap.how else ""
    return [f"{gap.obj} is {gap.got:.2f} m {gap.word} now (size {d[0]:.2f}x{d[1]:.2f}x{d[2]:.2f} m), and the request "
            f"asks for {gap.value:g} m {gap.word}{how}: {gap.fix}"]


def _stood_up(name: str, steps: Sequence["Step"], scene) -> bool:
    """A step of this run turned this object up (upaxis, or a rotate about x or y) and changed the scene."""
    for s in steps:
        cmd = _cmd_name(s.line)
        if not (s.ok and s.changed and cmd in ("upaxis", "rotate")):
            continue
        got = _parsed(s.line, scene)
        if got is None or _obj_name(scene, got[1].get("obj")) not in (name, "all", ""):
            continue
        if cmd == "upaxis" or any(a in ("x", "y") for a in _rotate_turns(got[1])):
            return True
    return False


def _stands_up(request: str) -> bool:
    """The request has an object stood up first ('it lies on its back here. Stand it upright', 'it fell over'): its
    height is the one it has once it stands."""
    r = str(request)
    return bool(_FACE_DOWN_RE.search(r) or _FACE_UP_RE.search(r) or _STAND_UP_RE.search(r) or _POSE_RE.search(r)
                or re.search(r"\b[yz]-up\b", r, re.I))


# A request that makes something new ('Make a fence: six posts ...', 'Make a small product stage: a square floor plane 4
# m wide ...', 'Add a red sphere 1 m tall', 'Add a 2 m tall pedestal under the statue', 'Put a 2 m tall box next to
# the crate'): its sizes are the new parts', never an object the scene has.
_MAKES_NEW_RE = re.compile(r"\b(?:(?:build|make|create|construct|assemble|add)\s+(?:me\s+|us\s+)?(?:a|an|one|two|three|"
                           r"four|five|six|seven|eight|nine|ten|some|several|another|\d+)|(?:put|place|stack)\s+"
                           r"(?:a|an|another))\s+[a-z\d]", re.I)


def size_lack(request: str, session, steps: Sequence["Step"] = (), build: Optional[bool] = None,
              edits: Optional[Dict[Tuple[str, str], List[str]]] = None, tools: Sequence[str] = ()
              ) -> Optional[Tuple[str, str]]:
    """(what is not done, the line that does it) for a size the request names for an object in the scene that it does
    not have yet (RR1: rig-static's character stayed 1.83 m tall for '1.8 m tall'): 'character is 1.83 m tall now; the
    request asks 1.8 m', 'fit character 1.8 height' (size_gap, with the run's edits: never a line the edit limit
    refuses). Only a size to reach for the object the request's words give it to (_size_subject: never a size that
    says how things are, 'the 1 m tall crate', nor a place's: 'standing on the floor (z=0), 1.8 m tall'). Never in a
    build (the size of a part being built: the table's legs; build, or words that make something new: _MAKES_NEW_RE),
    for a size the request keeps (with its keep words, a size not in words that set one: 'The crate (2 m tall) should
    be red; keep its size'), nor for an object the request has stood up first until a step of this run stood it up
    (its height lying down is no height). Else None."""
    sc = getattr(session, "scene", None)
    if sc is None or (builds(request, sc) if build is None else build) or _MAKES_NEW_RE.search(str(request)):
        return None
    spec = _size_spec_ex(request)
    if spec is not None and _KEPT_SIZE_RE.search(str(request)) and not _target_clause(str(request), spec.at):
        return None                                 # ('The crate (2 m tall) should be red; keep its size': a size kept)
    gap = size_gap(session, request, tools=tools, plain=True, pick=True)
    if gap is None:
        return None
    if edits is not None:                           # (the counts fit, scale and size have left on it)
        done = edits.get((SIZE_KEY, gap.obj), [])
        fit_ok, size_ok = len(done) < MAX_EDITS, _sizes(done) < MAX_EDITS
        if not (fit_ok and size_ok):
            gap = size_gap(session, request, gap.obj, fit_ok, size_ok, tools, plain=True, pick=True)
            if gap is None:
                return None
    if _stands_up(request) and not _stood_up(gap.obj, steps, sc):
        return None
    how = f" ({gap.how})" if gap.how else ""
    return f"{gap.obj} is {gap.got:.2f} m {gap.word} now; the request asks {gap.value:g} m{how}", gap.fix


def size_note(request: str, session) -> Optional[str]:
    """The request note for a size the request names for an object in the scene (size_lack): 'character is 1.83 m tall
    now; the request asks 1.8 m: fit character 1.8 height'. For an object it stands up first, the height it has once
    the pose's upaxis stands it up (its y side), with that line first, joined with '; ' as every note's lines (the c3d
    tool runs them one by one): 'figure lies down now; standing it is 1.99 m tall and the request asks 1.8 m: upaxis
    figure y; fit figure 1.8 height'. None for a size worked out from another ('1.5 times as tall as': its own note says
    it)."""
    sc = getattr(session, "scene", None)
    spec = _size_spec_ex(request)
    if sc is None or spec is None or spec.how or builds(request, sc):
        return None
    if not _stands_up(request):
        got = size_lack(request, session, build=False)
        return f"{got[0]}: {got[1]}" if got else None
    down, up = bool(_FACE_DOWN_RE.search(str(request))), bool(_FACE_UP_RE.search(str(request)))
    if down == up or _SPEC_AXIS[spec.word] != "height" or _MAKES_NEW_RE.search(str(request)):
        return None                                 # (which side it stands on is not said)
    name = _size_subject(request, sc, spec)
    if name is None or name not in _named_objects(request, sc, places=True):
        return None                                 # (one the request names: 'lies down now' is its claim about it)
    o = sc.objects[name]
    try:
        b = sc.bounds(o)
        tall = float(b[1][1] - b[0][1])             # (upaxis y or -y: its y side becomes its height)
    except Exception:  # noqa: BLE001 - a note only
        return None
    if abs(tall - spec.value) <= SIZE_TOL * spec.value:
        return None
    return (f"{o.name} lies down now; standing it is {tall:.2f} m tall and the request asks {spec.value:g} m: upaxis "
            f"{o.name} {'-y' if down else 'y'}; fit {o.name} {spec.value:g} height")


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


def glow_notes(session, request: str, line: str) -> List[str]:
    """After a text, material or color step: a fact when the request asks for a glow and no visible mesh glows yet
    (no material with an emission), with the line that makes it glow: text --name X --glow for the newest text
    object, else material X neon (it keeps the colour) for the object the step changed. hydra:1.0 and qwen3:4b made
    'glowing' letters with no glow and said they glowed."""
    cmd = _cmd_name(line)
    if cmd not in ("text", "material", "color") or not glow_words(request):
        return []
    try:
        sc = session.scene
        meshes = [o for o in sc.objects.values() if o.kind == "mesh" and o.visible]
        if not meshes or any(float(getattr(sc.materials.get(n), "emission_strength", 0) or 0) > 0
                             for o in meshes for n in o.materials):
            return []
        texts = [o for o in meshes if isinstance(o.meta, dict) and o.meta.get("text")]
        if cmd == "text" and texts:
            o = texts[-1]
            fix = f"text --name {o.name} --glow (or material {o.name} neon)"
        else:
            got = _parsed(line, sc)
            name = _obj_name(sc, got[1].get("obj")) if got is not None else ""
            fix = f"material {name if name and name != 'all' else '<obj>'} neon"
    except Exception:  # noqa: BLE001 - facts only
        return []
    return [f"the request asks for a glow and nothing glows yet: {fix}"]


# ---------------------------------------------------------------- what an answer says the scene has (RM4, RM5)
# hydra:1.0 answered 'a camera 4 m in front of the sphere' with no camera in the scene, 'a shiny gold metal material'
# on a ring that had none, and 'a red sphere resting on its center' with the sphere 0.30 m under the floor; both
# answers were taken. Once, before an answer is taken, these get one ask with the lines to type (as a missing file).
_CAMERA_RE = re.compile(r"\bcameras?\b", re.I)
# a camera to make ('a camera 4 m in front of the sphere', 'add a static camera'; never 'so it faces the camera', nor
# a camera word that describes a view: 'from a low camera angle'): see camera_asked
_NEW_CAMERA_RE = re.compile(r"\b(?:a|an|one|new|second|another|add)\s+(?:[a-z-]+\s+){0,2}?cameras?\b", re.I)
_CAMERA_VIEW_RE = re.compile(r"[\s-]*(?:angles?|views?|shots?|perspectives?|positions?|heights?|lens(?:es)?|distance|"
                             r"framing|placement|work|settings?|zoom|focus|tilt|pan|roll)\b", re.I)
_CAMERA_PLACED_RE = re.compile(r"\s+(?:\d|at\b|in front\b|behind\b|above\b|below\b|over\b|beside\b|next to\b|near\b|"
                               r"looking\b|aimed\b|aiming\b|pointed\b|pointing\b|facing\b|that\b|which\b|"
                               r"to (?:look|film|frame|watch|see|view|show)\b)", re.I)
_CAMERA_MADE_RE = re.compile(r"\b(?:add(?:s|ed|ing)?|plac(?:e|es|ed|ing)|put(?:s|ting)?|set(?:s|ting)?\s+up|"
                             r"position(?:s|ed|ing)?|creat(?:e|es|ed|ing)|mak(?:e|es|ing)|includ(?:e|es|ed|ing)|"
                             r"with|need(?:s|ed)?)\b[^.;:!?]*$", re.I)


def camera_asked(request: str) -> bool:
    """The request asks for a camera object: 'a camera 4 m in front of the sphere', 'add a camera', 'make a stage with
    a camera'; never a camera word that describes a view ('Render the box from a low camera angle')."""
    req = str(request)
    for m in _NEW_CAMERA_RE.finditer(req):
        rest = req[m.end():]
        if _CAMERA_VIEW_RE.match(rest):
            continue
        if m.group(0).lower().startswith("add") or _CAMERA_PLACED_RE.match(rest) or \
                _CAMERA_MADE_RE.search(req[max(0, m.start() - 60):m.start()]):
            return True
    return False


# words before a colour or look that describe what is there ('the red car', 'from red', 'is red'), not what to make
_DESCRIBED_RE = re.compile(r"\b(?:the|its|their|this|that|these|those|from|is|was|are|were|not|instead of)\s+$", re.I)
_NOT_A_PART_RE = re.compile(r"^\s+(?:[a-z-]+\s+)?(?:" + _LIGHT_NOUN + r"|background|sky|world|backdrop)\b", re.I)
_NOT_A_PART_BEFORE_RE = re.compile(r"\b(?:" + _LIGHT_NOUN + r"|background|sky|world|backdrop)\b(?:\s+[a-z-]+){0,2}\s+$",
                                   re.I)
# a look word that is a light's or the hour's ('golden hour', 'a golden glow', 'golden tones'), not a material's
_LOOK_NOT_A_PART_RE = re.compile(r"^\s+(?:hours?|glow\w*|tones?|tint\w*|hues?|haze|rays?|sunlight|sunset|sunrise)\b",
                                 re.I)
# words that make the colour after them a shade of its own ('dark pink', 'pale blue', 'deep red', 'navy blue',
# 'reddish brown': a colour name or an -ish word before it too): the colour alone is not what the request asks for
_SHADE_WORDS = ("dark", "darker", "light", "lighter", "pale", "paler", "deep", "deeper", "dull", "muted", "dusty",
                "faded", "medium", "mid", "baby", "royal", "pastel", "dim", "dirty", "burnt", "off", "very")
# a gradient ('a gradient from blue at the bottom to pink at the top'): two colours on one part, never one colour
_GRADIENT_RE = re.compile(r"\b(?:gradients?|ombre|fad(?:e|es|ed|ing))\b|\bfrom\s+[a-z#][\w-]*(?:\s+[a-z][\w-]*)?\s+"
                          r"(?:at|on)\s+the\s+(?:bottom|top|base|tip|left|right|front|back|start|end)\b", re.I)
# a camera move (cammove's words, CORE_RE): 'a slow orbiting camera move', '128 bpm for 8 bars', 'fly the camera over',
# 'animate the camera', 'move the camera around the car', 'pan the camera', 'a camera pan'; never a part called a bar
# ('a metal bar') or a pan ('4 m in front of the frying pan'), nor a camera moved somewhere ('move the camera closer')
_CAMMOVE_RE = re.compile(r"\b(?:camera\s+(?:moves?|movements?|motion|path|shots?|animations?|pan(?:s|ned|ning)?)|"
                         r"animat\w*\s+(?:the\s+|a\s+)?camera|mov(?:e|es|ing)\s+(?:the\s+|a\s+)?camera\s+(?:a?round|"
                         r"along|through|past|across|in\s+a\s+circle)|moving\s+camera|orbit\w*|bpm|tempo|"
                         r"\d+[\s-]*bars?|bars|beats?|fly\w*|dolly\w*|pan(?:s|ned|ning)?\s+(?:the\s+|a\s+)?camera|"
                         r"pan(?:ning)?\s+shots?|push[\s-]?in|crane[\s-]?up|slingshot|barrel[\s-]?roll|"
                         r"spiral[\s-]?dive)\b", re.I)
# a light rig (lights' words, CORE_RE): 'club lights', 'the sunset light rig', 'studio lighting', 'turn off the lights';
# never one light ('a warm-coloured light above the sphere': the light command), nor a rigged model's rig
_RIG_WORDS_RE = re.compile(r"\b(?:light(?:ing)?\s+(?:rigs?|setups?|presets?)|rigs?\s+of\s+lights|club|disco|party|"
                           r"studio|sunset|lighting|lights|lit|three[\s-]point|3[\s-]point)\b", re.I)
CORE_RE = {"lights": _RIG_WORDS_RE, "cammove": _CAMMOVE_RE}
_LIGHT_SAID_RE = re.compile(r"\b(?:lights?|spot\s*-?\s*lights?|spotlights?|lighting|lit|sunlight)\b", re.I)
# looks plainly seen on a material: a metal (metallic), glass (see-through)
_METAL_LOOKS = {"gold": "gold", "golden": "gold", "brass": "gold", "chrome": "chrome", "chromed": "chrome",
                "silver": "chrome", "metal": "metal", "metallic": "metal", "steel": "metal",
                "iron": "metal", "copper": "metal", "bronze": "metal", "aluminium": "metal", "aluminum": "metal"}
_GLASS_LOOKS = {"glass": "glass", "glassy": "glass", "transparent": "glass", "see-through": "glass",
                "translucent": "glass", "crystal": "glass"}
# a part word right after a colour or look ('a red sphere', 'a gold ring') -> the kind add gave it (meta['shape'])
_PART_KINDS = {"sphere": "sphere", "ball": "sphere", "cube": "cube", "box": "cube", "block": "cube", "cone": "cone",
               "cylinder": "cylinder", "pole": "cylinder", "torus": "torus", "ring": "torus", "donut": "torus",
               "plane": "plane", "floor": "plane", "capsule": "capsule", "pyramid": "pyramid", "tube": "tube",
               "pipe": "tube", "disc": "disc", "disk": "disc", "text": "text", "letters": "text", "letter": "text",
               "words": "text", "logo": "text", "sign": "text"}


def _kind_of(o) -> str:
    """'sphere', 'cube' ... (meta['shape']), 'text' for text, else ''."""
    meta = o.meta if isinstance(getattr(o, "meta", None), dict) else {}
    if meta.get("text"):
        return "text"
    sh = meta.get("shape")
    return str((sh.get("kind") if isinstance(sh, dict) else sh) or "").lower()


def _part_for(request: str, at: int, scene, meshes: Sequence[Any], start: Optional[int] = None) -> Optional[str]:
    """The mesh the words at request[at:] (or just before start) are about: the one of the part kind named there ('red
    sphere', 'paint the sphere red' -> the one sphere), else the one mesh the request names, else the scene's one mesh;
    None when that is not plain, or when the kind named is not made yet and every mesh is one add made (R5 qwen3:4b's
    snowman: 'an orange cone' with only the bottom sphere made gave 'color body orange'), unless one mesh is named by
    the part's word ('a red ball' made as 'add cube ball 1': the ball)."""
    low = str(request).lower()
    words = re.findall(r"[a-z]+", low[at:at + 40])[:3]
    if start is not None:
        words += re.findall(r"[a-z]+", low[max(0, start - 30):start])[-3:][::-1]
    for w in words:
        kind = _PART_KINDS.get(w) or _PART_KINDS.get(w.rstrip("s"))
        if kind:
            same = {"sphere": ("sphere", "ico"), "plane": ("plane", "grid")}.get(kind, (kind,))
            hits = [o.name for o in meshes if _kind_of(o) in same]
            if len(hits) == 1:
                return hits[0]
            if not hits and all(_kind_of(o) for o in meshes):
                own = [o.name for o in meshes if _named_part(o.name, {w, _singular(w)})]
                return own[0] if len(own) == 1 else None    # (that part is not made yet: never another one)
            break
    named = [n for n in _named_objects(request, scene, places=True) if any(o.name == n for o in meshes)]
    if len(named) == 1:
        return named[0]
    return meshes[0].name if len(meshes) == 1 else None


def _srgb_of(scene, o) -> List[Optional[Tuple[float, float, float]]]:
    """The sRGB colours an object shows (each material's colour, its glow colour too; None for an image texture or
    vertex colours it shows: a gradient is no one colour)."""
    from .scene import linear_to_srgb
    out: List[Optional[Tuple[float, float, float]]] = []
    vcol = o.kind == "mesh" and getattr(o.data, "colors", None) is not None
    for n in (o.materials or [None]):
        m = scene.materials.get(n) if n else None
        if m is None:
            out.append(None if vcol else (0.906, 0.906, 0.906))     # (no material: the default grey)
            continue
        if scene.texture_of(m) or (vcol and m.use_vertex_colors):
            out.append(None)
            continue
        out.append(tuple(float(x) for x in linear_to_srgb(m.color[:3])))
        if float(m.emission_strength or 0) > 0:
            out.append(tuple(float(x) for x in linear_to_srgb(m.emission[:3])))
    return out


def _camera_line(request: str, scene, meshes: Sequence[Any], lift: Optional[Dict[str, float]] = None) -> str:
    """The camera line for 'a camera 4 m in front of the sphere ... looking at it': --at that point, aimed at it (lift:
    how far the lines before it raise the part; of two parts of the kind named, the first: _place_parts)."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:m|metres?|meters?)\s+in front of\s+(?:the\s+)?", str(request), re.I)
    parts = _place_parts(request, m.end(), scene, meshes) if m else []
    target = parts[0] if parts else _part_for(request, m.end(), scene, meshes) if m else \
        (meshes[0].name if len(meshes) == 1 else None)
    if target is None:
        return "camera"
    if m is None:
        return f"camera --aim {target}"
    lo, hi = scene.bounds(scene.objects[target])
    c = (lo + hi) / 2
    up = (lift or {}).get(target, 0.0)
    at = ",".join(_num_text(round(float(v), 3)) for v in (c[0], c[1] - float(m.group(1)), c[2] + up))
    return f"camera --at {at} --aim {target}"


def _free_name(scene, base: str) -> str:
    """base, or base2, base3 ... : a name no object in the scene has (a light line that adds, never one that re-places
    a light the scene had: 'lights studio' made key, fill and rim)."""
    names = {n.lower() for n in scene.objects}
    if base.lower() not in names:
        return base
    return next(f"{base}{i}" for i in range(2, 1000) if f"{base}{i}".lower() not in names)


def _light_line(request: str, scene, meshes: Sequence[Any], target: Optional[str] = None) -> str:
    """The light line for 'a warm-coloured light above the sphere': its kind, warm or cool, aimed at the part (target,
    else the one the light's place names: _place_parts), and --at a point 2 m over its top for a light the request puts
    above or over it (_asked_place); its name one no object has (key, else key2 ...)."""
    req = str(request)
    kind = "spot" if re.search(r"\bspot\s*-?\s*lights?\b|\bspotlights?\b", req, re.I) else \
        "sun" if re.search(r"\bsun(?:light)?\b", req, re.I) else \
        "area" if re.search(r"\barea\s+lights?\b", req, re.I) else "point"
    colour = "warm" if re.search(r"\bwarm", req, re.I) else "cool" if re.search(r"\b(?:cool|cold)\b", req, re.I) \
        else None
    place = _asked_place(req, "light")
    if target is None and place is not None:
        parts = _place_parts(req, place.at, scene, meshes)
        target = parts[0] if parts else None
    if target is None:
        near = re.search(r"\blights?\b[^.;]*?\b(?:above|over|on|at)\s+(?:the\s+)?", req, re.I)
        target = _part_for(req, near.end(), scene, meshes) if near else None
    at = _above_point(scene, target, place.dist or 2.0) if target and place and place.how == "above" else None
    return f"light {kind} {_free_name(scene, 'key')}" + (f" --color {colour}" if colour else "") + \
        (f" --at {at}" if at else "") + (f" --aim {target}" if target else "")


# Where the request puts a light or a camera ('a warm-coloured light above the sphere', 'a camera 4 m in front of the
# sphere ... looking at it'): RR3, hydra put its spot at 0,0,0 inside the 0.6 m sphere and qwen3.5:2b beside it, and
# both answered that it was above. The light or camera word (never a shade: 'a light blue box above the floor'), up to
# four words, then its place and the part's words.
_PLACE_NOUN = {"light": r"(?:lights?|lamps?|spot\s*-?\s*lights?|spotlights?|suns?|sunlight)",
               "camera": r"(?:cameras?)"}
_PLACE_RE = r"\b%s\b(?P<mid>(?:\s+[\w-]+){0,4}?)\s+(?:(?P<n>\d+(?:\.\d+)?)\s*(?:m|metres?|meters?)\s+)?" \
            r"(?P<how>above|over|on top of|in front of|behind)\s+(?:the\s+|its\s+)?"
_LOOKING_RE = re.compile(r"\b(?:look(?:s|ing)?|aim(?:s|ed|ing)?|point(?:s|ed|ing)?|fac(?:es|ing)|watch(?:es|ing)?|"
                         r"film(?:s|ing)?)\s+(?:at|toward|towards|down at)\b", re.I)


class Place(NamedTuple):
    """Where the request puts a light or a camera (_asked_place): how ('above' for above, over or on top of; 'front',
    'behind'), the metres given or None, where the part's words start, and the light or camera word's span."""
    how: str
    dist: Optional[float]
    at: int
    noun: Tuple[int, int]


def _asked_place(request: str, noun: str) -> Optional[Place]:
    """Where the request puts the first light or camera it places (Place), else None."""
    req = str(request)
    for m in re.finditer(_PLACE_RE % _PLACE_NOUN[noun], req, re.I):
        after = re.match(r"\s+([a-z]+)", req[m.start("mid"):], re.I)
        word = after.group(1).lower() if after and m.group("mid").strip() else ""
        if noun == "light" and word and (color_key("light" + word) in NAMED_COLORS or word in NAMED_COLORS or
                                         word in _SHADE_NOUNS):
            continue                                # ('a light blue box above the floor': a colour)
        how = m.group("how").lower()
        how = "above" if how in ("above", "over", "on top of") else "front" if how == "in front of" else "behind"
        if noun == "light" and how != "above":
            continue
        return Place(how, (float(m.group("n")) if m.group("n") else None), m.end(), (m.start(), m.start("mid")))
    return None


def _above_point(scene, target: str, up: float = 2.0) -> Optional[str]:
    """'x,y,z': the point up metres over the middle of the part's top."""
    try:
        lo, hi = scene.bounds(scene.objects[target])
    except Exception:  # noqa: BLE001 - a hint only
        return None
    return ",".join(_num_text(round(float(v), 3)) for v in ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2] + up))


def _place_parts(request: str, at: int, scene, meshes: Sequence[Any]) -> List[str]:
    """The meshes the words at request[at:] name as the place of a light or camera ('above the sphere', 'in front of
    the product'): an object named there, else every mesh of the part kind named there (a model that made the sphere
    twice: both; never another kind's: R5 qwen3:4b's two balls were judged against the floor), else for 'it' the
    request's subject; [] when the words name a part the scene does not have, or nothing plain."""
    low = str(request).lower()
    have = {o.name for o in meshes}
    words = re.findall(r"[a-z][\w-]*", low[at:at + 40])[:3]
    try:
        objwords = R._object_words(scene)
    except Exception:  # noqa: BLE001 - the names alone
        objwords = {n.lower() for n in scene.objects}
    for w in words:
        if w in objwords:
            try:
                name = scene.get(w).name
            except C3DError:
                name = ""
            if name in have:
                return [name]
        kind = _PART_KINDS.get(w) or _PART_KINDS.get(w.rstrip("s"))
        if kind:                                    # (an ico ball is a sphere, a grid a plane)
            same = {"sphere": ("sphere", "ico"), "plane": ("plane", "grid")}.get(kind, (kind,))
            return [o.name for o in meshes if _kind_of(o) in same]
    if words and words[0] in ("it", "them"):
        subj = _request_subject(request, scene, meshes)
        return [subj] if subj else []
    return []


def _light_words(request: str, place: Place) -> Tuple[Optional[str], Optional[str]]:
    """(colour, kind) the request gives the light it places, from its words between their article and the light word
    and the word itself: 'a warm-coloured light' -> ('warm', None), 'a red spotlight' -> ('red', 'spot'); None for
    none said."""
    req = str(request)
    head = req[max(0, place.noun[0] - 40):place.noun[0]]
    arts = list(re.finditer(r"\b(?:a|an|one|the|some|its)\b", head, re.I))
    words = (head[arts[-1].end():] if arts else "") + " " + req[place.noun[0]:place.noun[1]]
    low = words.lower()
    kind = "spot" if re.search(r"\bspot(?:\s*-?\s*lights?|lights?)?\b", low) else \
        "sun" if re.search(r"\bsun(?:light)?\b", low) else "area" if re.search(r"\barea\b", low) else \
        "point" if re.search(r"\bpoint\b", low) else None
    colour = "warm" if re.search(r"\bwarm", low) else "cool" if re.search(r"\b(?:cool|cold)\b", low) else \
        next((w for w in re.findall(r"[a-z]+", low) if w in NAMED_COLORS and w not in _SHADE_WORDS), None)
    return colour, kind


def _light_is(o, colour: Optional[str], kind: Optional[str]) -> bool:
    """The light has the colour and kind the request gives it (_light_words): warm is red over 1.4 x blue, as the bench
    checks; cool more blue than red (light's own 'cool' is 7500K, #ebecff); a named colour within 0.5 of it (sRGB)."""
    from .scene import linear_to_srgb
    try:
        c = [float(x) for x in o.data.color[:3]]
    except Exception:  # noqa: BLE001 - no colour: white
        c = [1.0, 1.0, 1.0]
    if kind and str(getattr(o.data, "kind", "")).lower() != kind:
        return False
    if colour == "warm":
        return c[0] > 1.4 * c[2]
    if colour == "cool":
        return c[2] > c[0]
    if colour in NAMED_COLORS:
        want = [int(NAMED_COLORS[colour][j:j + 2], 16) / 255 for j in (1, 3, 5)]
        return math.dist([float(x) for x in linear_to_srgb(c)], want) <= 0.5
    return True


def _light_named(request: str, place: Place, scene) -> Optional[Any]:
    """The light the request's light words name when they say which one: 'the key light', 'the lamp' (the, its, this,
    that, with a light the scene has by that name); None for a new one ('a key light') or none named."""
    req = str(request)
    head = req[max(0, place.noun[0] - 40):place.noun[0]]
    arts = list(re.finditer(r"\b(?:a|an|one|some|another|the|its|this|that)\b", head, re.I))
    if not arts or arts[-1].group(0).lower() in ("a", "an", "one", "some", "another"):
        return None
    lights = {o.name.lower(): o for o in scene.objects.values() if o.kind == "light" and o.data is not None}
    hits = {lights[w.lower()].name for w in re.findall(r"[\w-]+", head[arts[-1].end():] + " " +
                                                         req[place.noun[0]:place.noun[1]]) if w.lower() in lights}
    return scene.objects[hits.pop()] if len(hits) == 1 else None


def _run_touched(steps: Sequence["Step"], scene, kind: str) -> List[Any]:
    """The lights (or cameras) this run's steps made or changed (Step.lit), the last one first."""
    order: List[str] = []
    for s in steps:
        for n in (getattr(s, "lit", None) or []) if s.ok else []:
            if n in order:
                order.remove(n)
            order.append(n)
    return [scene.objects[n] for n in reversed(order) if n in scene.objects and scene.objects[n].kind == kind]


def _placed_lacks(req: str, sc, meshes: Sequence[Any], steps: Sequence["Step"], noun: str) -> List[Tuple[str, str]]:
    """lacking's light or camera the request puts somewhere (_asked_place) that is not there: a light above or over a
    part (higher than its top and over it) with the colour and kind the request gives it, and a camera above, N m in
    front of (-y) or behind it, looking at it when the request says so; of several parts of the kind named, any one
    will do (_place_parts). Nothing when one is there (the light the request names: 'the key light', else any light or
    camera of the scene). Else the line that puts that one there, or the one this run made or set, aimed at the part
    (the last it set of the colour and kind asked, else the last: 'light spot main --at 0,0,2.6 --aim product'
    re-places light main and aims it, a move would keep its old turn; with --color when it has another colour); when
    this run made or set none, the line that adds one (a light the scene had is never re-placed unless named)."""
    import numpy as np
    place = _asked_place(req, noun)
    parts = _place_parts(req, place.at, sc, meshes) if place is not None else []
    if not parts or (place.how != "above" and place.dist is None):
        return []
    boxes = {t: tuple(np.asarray(v, dtype=float) for v in sc.bounds(sc.objects[t])) for t in parts}
    have = [o for o in sc.objects.values() if o.kind == noun and o.data is not None]

    def pos(o) -> Any:
        return np.asarray(sc.world_matrix(o)[:3, 3], dtype=float)

    def where(t: str) -> Tuple[float, float, float]:
        lo, hi = boxes[t]
        c = (lo + hi) / 2
        if place.how == "above":
            return c[0], c[1], hi[2] + (place.dist or 2.0)
        return c[0], c[1] - place.dist if place.how == "front" else c[1] + place.dist, c[2]

    def placed(o, t: str) -> bool:                # (at the place: above the part's top and over it, or N m off)
        lo, hi = boxes[t]
        p = pos(o)
        if place.how == "above":
            return bool(p[2] > hi[2] and all(lo[j] - 0.01 <= p[j] <= hi[j] + 0.01 for j in (0, 1)))
        w = where(t)
        return bool(abs(p[0] - w[0]) <= 0.3 and abs(p[1] - w[1]) <= 0.3)

    def looks(o, t: str) -> bool:                 # (a camera the request has look at the part: within 10 degrees)
        if noun != "camera" or not _LOOKING_RE.search(req):
            return True
        m = sc.world_matrix(o)
        fwd, to = -np.asarray(m[:3, 2], dtype=float), (boxes[t][0] + boxes[t][1]) / 2 - pos(o)
        return float(np.dot(fwd, to) / max(1e-9, np.linalg.norm(fwd) * np.linalg.norm(to))) >= math.cos(
            math.radians(10))

    def there(o, t: str) -> bool:
        return placed(o, t) and looks(o, t)

    colour, kind = _light_words(req, place) if noun == "light" else (None, None)
    named = _light_named(req, place, sc) if noun == "light" else None
    if any(there(o, t) and (noun != "light" or _light_is(o, colour, kind)) for o in ([named] if named else have)
           for t in parts):
        return []                                   # (the one the request names, else any of the scene's, is there)
    t = parts[0]
    at = ",".join(_num_text(round(float(v), 3)) for v in where(t))
    side = {"above": "above", "front": "in front of", "behind": "behind"}[place.how]
    far = f"{place.dist:g} m " if place.how != "above" and place.dist else ""
    mine = [named] if named is not None else _run_touched(steps, sc, noun)
    if not mine:                                    # (none of this run's: one more, never one the scene had)
        if noun == "light":
            said = " ".join(w for w in (colour, kind) if w)
            return [(f"no {said + ' ' if said else ''}light is above {t}", _light_line(req, sc, meshes, t))]
        return [(f"no camera is {far}{side} {t}", f"camera --at {at} --aim {t}")]
    if noun == "light":
        o = next((x for x in mine if _light_is(x, colour, kind)), mine[0])
    else:
        o = next((x for x in mine if x.name == sc.active_camera), mine[0])
    p = ",".join(_num_text(round(float(v), 2)) for v in pos(o))
    if not any(placed(o, x) for x in parts):
        top = _num_text(round(float(boxes[t][1][2]), 2))
        what = f"{o.name} is not {far}{side} {t} ({o.name} at {p}" + (f"; {t}'s top at z={top})" if place.how == "above"
                                                                       else ")")
    elif noun == "camera":
        what = f"{o.name} is not looking at {t}"
    else:
        what = f"{o.name} is not {colour}" if colour and not _light_is(o, colour, None) else \
            f"{o.name} is a {o.data.kind} light, not a {kind} light"
    if noun == "camera":
        return [(what, f"camera {shlex.quote(o.name)} --at {at} --aim {t}")]
    recolour = f" --color {colour}" if colour and not _light_is(o, colour, None) else ""
    return [(what, f"light {kind or o.data.kind} {shlex.quote(o.name)}{recolour} --at {at} --aim {t}")]


def lacking(request: str, answer: str, session, moved: Sequence[str] = (),
            edits: Optional[Dict[Tuple[str, str], List[str]]] = None, steps: Sequence["Step"] = (),
            build: Optional[bool] = None, tools: Sequence[str] = (), made: Optional[set] = None
            ) -> List[Tuple[str, str]]:
    """What the scene plainly lacks of what the request names -> [(what, the line that does it)]: a part this run
    moved or made that is under the floor, when the request puts parts on the floor or on others (held parts aside;
    one hung under another gets the moves that raise both); a size the request names for an object in the scene that
    it does not have (size_lack: never in a build, build; with the run's edits and steps); and, when the answer says it
    too, a camera or a light the scene has none of, or one not where the request puts it (above a part, N m in front
    of it, looking at it: _placed_lacks), a part the request lays on top of several others that is not there yet
    (several_line, with the run's edits: never a line the edit limit refuses), in a build parts off the size or colour
    the request names for their kind (built_wrong; made: what this run made, else what its steps made), a metal or
    glass look or a glow no visible mesh has, or a colour no visible mesh comes near (an image texture: not plain).
    Only items with a line to type."""
    req, ans = str(request), str(answer or "")
    if made is None and steps:
        made = _run_made(steps)
    try:
        sc = session.scene
        meshes = [o for o in sc.objects.values() if o.kind == "mesh" and o.visible and o.data is not None]
        out: List[Tuple[str, str]] = []
        lift: Dict[str, float] = {}
        if re.search(r"\b(?:floor|ground)\b|\bz\s*=\s*0(?![.\d])", req, re.I) or _STACK_RE.search(req):
            bots = _bottoms(session)
            for name in dict.fromkeys(moved):
                z = bots.get(name, (0.0,))[0]
                if z >= -0.01:
                    continue
                hold = _holder(session, name)
                if hold is None:
                    if _floor_itself(session, name):
                        continue                    # (a slab topped at the floor: the floor itself)
                    lift[name] = -z
                    out.append((f"{name}'s bottom is {-z:.2f} m under the floor (z=0)", f"ground {name}"))
                elif hold[1] == "under":
                    out.append((f"{name} hangs under {hold[0]}, {-z:.2f} m under the floor (z=0)",
                                f"move {hold[0]} 0,0,{_num_text(round(-z, 3))}; move {name} --onto {hold[0]} --side "
                                f"bottom"))
        size = size_lack(req, session, steps, build, edits, tools)
        if size is not None:                        # (the size the request names, RR1)
            out.append(size)
        if camera_asked(req) and not _CAMMOVE_RE.search(req) and _CAMERA_RE.search(ans):
            if not any(o.kind == "camera" for o in sc.objects.values()):
                out.append(("the scene has no camera", _camera_line(req, sc, meshes, lift)))
            elif meshes:                            # (one there, not where the request puts it: RR3)
                out += _placed_lacks(req, sc, meshes, steps, "camera")
        if (_one_light(req) or re.search(r"\bspot\s*-?\s*lights?\b|\bspotlights?\b", req, re.I)) and \
                _LIGHT_SAID_RE.search(ans):
            if not any(o.kind == "light" for o in sc.objects.values()):
                out.append(("the scene has no light", _light_line(req, sc, meshes)))
            elif meshes:
                out += _placed_lacks(req, sc, meshes, steps, "light")
        spec = on_several(req)
        on = several_line(req, session, edits=edits) if spec is not None else None
        said = [spec.part] + [w for w in [build_subject(req)] if w] if spec is not None else []
        if on is not None and re.search(r"\b(?:%s)(?:s|es)?\b" % "|".join(map(re.escape, said)), ans, re.I):
            out.append(on)                          # (the rail, or the fence, the answer says is there)
        parts: List[Tuple[str, str]] = []
        if meshes and (builds(req, sc) if build is None else build):     # (parts off the size or colour named, RS3)
            placed = re.findall(r"\b(?:move|size)\s+(\S+)|\badd\s+\S+\s+(\S+)", on[1]) if on is not None else []
            parts = built_wrong(req, session, [o.name for o in meshes], skip=[a or b for a, b in placed], answer=ans,
                                made=made)
            parts += placed_off(req, session, [o.name for o in meshes], answer=ans, made=made, edits=edits,
                                skip=on[1] if on is not None else "", final=True)   # (where the request puts them)
        out += parts
        if meshes:                                  # (a colour built_wrong asks for already: once)
            painted = {ln.split()[-1] for _, line in parts for ln in line.split("; ") if ln.startswith("color ")}
            out += [x for x in _look_lacks(req, ans, sc, meshes) if not (x[1].startswith("color ") and
                                                                         x[1].split()[-1] in painted)]
        return out
    except Exception:  # noqa: BLE001 - a check only
        return []


def _look_lacks(req: str, ans: str, sc, meshes: Sequence[Any]) -> List[Tuple[str, str]]:
    """lacking's looks and colours: the first metal or glass look, glow, and colour the request and the answer name
    that no visible mesh has. Never a look or colour a light, the background or the hour has ('a golden light', 'golden
    hour lighting', 'a navy background'), what is there ('the red car'), a colour of a gradient, nor one word of a
    shade ('dark green' is checked as dark green, never as green; 'dark pink', 'navy blue': not as pink, blue)."""
    out: List[Tuple[str, str]] = []
    mats = [sc.materials.get(n) for o in meshes for n in o.materials]
    mats = [m for m in mats if m is not None]
    low = req.lower()
    for m in re.finditer(r"[a-z]+(?:-[a-z]+)?", low):
        w = m.group(0)
        preset = _METAL_LOOKS.get(w) or _GLASS_LOOKS.get(w)
        if not preset or not re.search(r"\b%s\b" % re.escape(w), ans, re.I) or _DESCRIBED_RE.search(low[:m.start()]) \
                or _NOT_A_PART_RE.match(low[m.end():]) or _LOOK_NOT_A_PART_RE.match(low[m.end():]) or \
                _NOT_A_PART_BEFORE_RE.search(low[max(0, m.start() - 40):m.start()]):
            continue                                # (what is there; a light's look: 'a golden light', 'golden hour')
        has = any(float(x.metallic) >= 0.5 for x in mats) if preset in ("gold", "chrome", "metal") else \
            any(x.preset == "glass" or float(x.color[3]) < 0.95 for x in mats)
        target = None if has else _part_for(req, m.end(), sc, meshes, m.start())
        if target:
            out.append((f"no object is {w}", f"material {target} {preset}"))
        break
    if glow_words(req) and re.search(r"\b(?:glow\w*|neon|emissive|luminous)\b", ans, re.I) and \
            not any(float(x.emission_strength or 0) > 0 for x in mats):
        texts = [o.name for o in meshes if _kind_of(o) == "text"]
        target = texts[-1] if texts else _part_for(req, 0, sc, meshes)
        if target:
            out.append(("nothing glows", f"text --name {target} --glow" if texts else f"material {target} neon"))
    if _GRADIENT_RE.search(req):
        return out                                  # (two colours on one part: no one colour to check)
    seen = set()
    for key, said, start, end in _colour_words(req):
        if key in seen or not re.search(r"\b%s\b" % re.escape(said).replace(r"\ ", r"[\s-]?"), ans, re.I):
            continue
        seen.add(key)
        want = [int(NAMED_COLORS[key][j:j + 2], 16) / 255 for j in (1, 3, 5)]
        shown = [c for o in meshes for c in _srgb_of(sc, o)]
        if any(c is None for c in shown) or any(math.dist(c, want) <= 0.5 for c in shown):
            continue
        target = _part_for(req, end, sc, meshes, start)
        if target:
            out.append((f"no object is {said}", f"color {target} {key}"))
        break
    return out


def _colour_words(req: str) -> List[Tuple[str, str, int, int]]:
    """The colour names a request says, as _look_lacks reads them: (key, as said, start, end), never one word of a shade
    ('dark green' is dark green; 'dark pink', 'navy blue', 'reddish brown': not pink, blue, brown), a look ('gold'),
    what is there ('the red car', 'from red') or a light's, the background's or the sky's ('a red light')."""
    low = str(req).lower()
    looks = set(_METAL_LOOKS) | set(_GLASS_LOOKS) | {"light", "dark", "neon", "glow"}
    ws = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[a-z]+", low)]

    def joined(a: int, b: int) -> bool:             # words a and b are one name ('dark green', 'dark-green')
        return 0 <= a and b < len(ws) and not low[ws[a][2]:ws[b][1]].strip(" -")
    out = []
    pair_end = -1                                   # the second word of the last colour pair: not a colour alone
    for i, (w, start, end) in enumerate(ws):
        if i == pair_end:
            continue
        pair = w + ws[i + 1][0] if joined(i, i + 1) else ""
        key, said, end = (pair, f"{w} {ws[i + 1][0]}", ws[i + 1][2]) if pair in NAMED_COLORS else (w, w, end)
        if key == pair:
            pair_end = i + 1
        before = ws[i - 1][0] if joined(i - 1, i) else ""
        if before in _SHADE_WORDS or before in NAMED_COLORS or before.endswith("ish"):
            continue                                # (a shade of it: 'dark pink', 'navy blue', 'reddish brown')
        if key in looks or key not in NAMED_COLORS or _DESCRIBED_RE.search(low[:start]) or \
                _NOT_A_PART_RE.match(low[end:]) or _NOT_A_PART_BEFORE_RE.search(low[max(0, start - 40):start]):
            continue                                # (what is there: 'the red car'; a light's or the sky's colour)
        out.append((key, said, start, end))
    return out


# ---------------------------------------------------------------- the files a request names (README 4)
# 11 of the 55 runs bench R5 failed ended without the file the request names ('Exporting as stairs_fixed.glb is
# the next step, but that is not requested here'). What was written is read from the steps' files (Result.files),
# never from their words: a default export reads 'exported crate: glb 503.8 KB', no target named.
_OUT_VERB_RE = re.compile(r"\b(?:export(?:ed|ing|s)?|sav(?:e|ed|es|ing)|writ(?:e|es|ing|ten)|wrote|output|"
                          r"convert(?:ed|ing|s)?)\b", re.I)
_ASKED_RE = re.compile(r"(?:~|\.{1,2})?/?(?:[\w.-]+/)*[\w-][\w.-]*\.(?:glb|gltf|obj|ply|stl|spz|splat|fbx|usdz|usda|"
                       r"usdc|usd|abc|blend|dae|3ds|x3d|wrl|3mf)", re.I)
_FILE_PREV = ("as", "to", "into", "named", "called", "file")
# Verbs that read a file or work on what is there, at the start of a clause: a file name they govern is an input
# ('Load the file statue.obj', 'Import the model named rock.glb', 'Apply the texture to crate.glb'), never a file to
# write. (Not at a clause start they are often nouns: 'export it with its texture as x.glb'.)
_IN_VERB_RE = re.compile(
    r"^(?:(?:import|load|open|read|fix|repair|clean|edit|get|grab|bring|start|turn|put|paint|colou?r|add|build|cut|"
    r"join|smooth|drop|cent(?:er|re)|ground|stand|fit|set)(?:s|es|ed|ing)?|"
    r"(?:chang|decimat|reduc|scal|resiz|rotat|mov|plac|mak|creat|merg|textur|remov|delet|giv|duplicat|tak|us)"
    r"(?:e|es|ed|ing)|(?:appl|modif|simplif|cop)(?:y|ies|ied|ying)|took|got|made|built|brought|gave)$", re.I)
_CLAUSE_WORDS = ("and", "then", "to", "please", "also", "first", "next", "now", "or")
_WEB_RE = re.compile(r"\b(?:web|browser|website|three\.?js)\b", re.I)
# Commands whose change no model file holds: a file written before them is still the one asked for.
FILE_NEUTRAL = {"camera", "light", "lights", "cammove", "camclear", "camexport", "world", "settings", "animate"}
FILE_HINT = "Not done yet: {what}. Call: {lines}."


def _sentences(text: str) -> List[str]:
    return [s for s in re.split(r"[;!?\n]|\.(?=\s|$)", str(text)) if s.strip()]


def _governed(toks: Sequence[str], raw: Sequence[str], i: int, took: set) -> bool:
    """The name at toks[i] (after as, to, into, named, called or file) is one to write: going back, an output word
    (export, save ...) or a name taken already ('as a.glb and the tree as b.ply') comes before a verb that starts a
    clause and reads or works on a file ('Load the file statue.obj', 'Import the model named rock.glb', 'Apply the
    texture to crate.glb')."""
    for j in range(i - 2, -1, -1):
        if j in took or _OUT_VERB_RE.fullmatch(toks[j]):
            return True
        start = j == 0 or raw[j - 1].endswith((",", ":", ";", "(")) or toks[j - 1].lower() in _CLAUSE_WORDS
        if start and _IN_VERB_RE.match(toks[j]):
            return False
    return False


def _file_words(request: str) -> Tuple[List[Tuple[str, str]], List[str]]:
    """([(base name, name as typed)] of the files a request asks to write, [the other model file names it types:
    the files it reads]). See asked_files."""
    out: List[Tuple[str, str]] = []
    reads: List[str] = []
    for sent in _sentences(request):
        raw = sent.split()
        toks = [t.strip("\"'`()[]{},:;.!?") for t in raw]
        names = [i for i, w in enumerate(toks) if w and _ASKED_RE.fullmatch(w)]
        took = set()                                # (indexes of names taken: 'as a.glb and b.glb', 'a.glb, b.glb')
        if _OUT_VERB_RE.search(sent):
            for i in names:
                prev = toks[i - 1].lower() if i else ""
                if prev in _FILE_PREV:
                    ok = _governed(toks, raw, i, took)
                elif i - 1 in took or (prev in ("and", "or", "&", "plus") and i - 2 in took):
                    ok = True
                elif _OUT_VERB_RE.fullmatch(prev):  # 'Export rock.glb': the file to write, unless another name
                    later = [j for j in names if j > i and toks[j - 1].lower() in ("as", "to", "into")]
                    ok = not later and not os.path.isfile(os.path.expanduser(toks[i]))   # (... as rock.ply), or
                else:                                                                     # one that is there
                    ok = False
                if ok:
                    took.add(i)
        for i in names:
            if i in took:
                base = os.path.basename(os.path.expanduser(toks[i]))
                if base and base.lower() not in {b.lower() for b, _ in out}:
                    out.append((base, toks[i]))
            else:
                reads.append(toks[i])
    return out, reads


def asked_files(request: str) -> List[str]:
    """The files a request asks to write, as base names: in a sentence with an output word (export, save, write,
    output, convert), a model file name right after as, to, into, named, called or file that an output word governs
    ('export it as stairs_fixed.glb', 'Convert rock.obj to rock.glb' -> rock.glb, 'save it to a file named x.glb'),
    or right after the output word when no other name follows ('Export rock.glb'; never 'Export scan.ply to
    scan.glb' -> scan.ply). Never an input: 'Import boulder.glb', 'Load the file statue.obj', 'Import the model
    named rock.glb', 'Is rock_game.glb written yet?'."""
    return [b for b, _ in _file_words(request)[0]]


def _typed_path(request: str, name: str) -> str:
    """The file as the request typed it where it asks to write it ('~/Desktop/rock.glb' for rock.glb; never the
    path of a file it reads with the same name: 'Import ~/Downloads/rock.glb ... export it as rock.glb' -> rock.glb),
    else the name."""
    return next((typed for b, typed in _file_words(request)[0] if b.lower() == str(name).lower()), name)


def _export_path(name: str) -> str:
    """The path 'export <name>' writes (a bare name goes to the out folder, as export puts it)."""
    from . import config
    f = os.path.expanduser(str(name))
    return os.path.abspath(f if os.path.dirname(f) else os.path.join(config.out_dir(), f))


def _reads_it(name: str, request: str, session) -> Optional[str]:
    """Why 'export <name>' would write over a file the run reads, or None: one the request names to read (found as
    import finds it: 'the request reads that file'), or a file there that a scene object came from (meta['file']:
    'rock came from that file')."""
    path = _export_path(name)
    stem, ext = os.path.splitext(path)
    paths = {os.path.normcase(path)}
    try:
        from .ops.file_ops import NO_WRITE, find_input
    except ImportError:
        return None
    if ext.lstrip(".").lower() in NO_WRITE:                   # (car.fbx is written as car.glb)
        paths.add(os.path.normcase(stem + ".glb"))
    for typed in _file_words(request)[1]:
        try:
            if os.path.normcase(os.path.abspath(find_input(typed, session))) in paths:
                return "the request reads that file"
        except Exception:  # noqa: BLE001 - a file it cannot find is no file it reads
            continue
    sc = getattr(session, "scene", None)
    for o in (sc.objects.values() if sc is not None else ()):
        came = o.meta.get("file") if isinstance(o.meta, dict) else None
        if came and any(os.path.isfile(p) and os.path.basename(p).lower() == str(came).lower() for p in paths):
            return f"{o.name} came from that file"
    return None


def _wrote(name: str, path: str, request: str) -> bool:
    """A written file is the one asked for (base names, any case), with export's own names: a format it cannot
    write swapped (car.fbx -> car.glb), the parts of a Blender export (<stem>__points.ply, <stem>__splats) and,
    when the request says Mixxer, Mixxer's <stem>__mesh.glb."""
    a, b = name.lower(), os.path.basename(str(path)).lower()
    if a == b:
        return True
    stem, ext = os.path.splitext(a)
    bstem, bext = os.path.splitext(b)
    try:
        from .ops.file_ops import NO_WRITE
    except ImportError:
        NO_WRITE = set()
    if ext.lstrip(".") in NO_WRITE and bstem == stem:
        return True
    if (bstem == stem + "__points" and bext == ext) or bstem == stem + "__splats":
        return True
    return bool(_MIXXER_RE.search(str(request))) and b == stem + "__mesh.glb"


def missing_files(asked: Sequence[str], steps: Sequence["Step"], request: str) -> List[Tuple[str, Optional[str]]]:
    """The asked files not written by an ok step -> (name, None), or written before a later step changed the scene
    -> (name, that line): a file written early lacks what came after."""
    out: List[Tuple[str, Optional[str]]] = []
    for name in asked:
        last = max((i for i, s in enumerate(steps) if s.ok and any(_wrote(name, f, request) for f in s.files)),
                   default=None)
        if last is None:
            out.append((name, None))
            continue
        later = next((s.line for s in steps[last + 1:] if s.changed and _cmd_name(s.line) not in FILE_NEUTRAL), None)
        if later:
            out.append((name, later))
    return out


def rigged_files(asked: Sequence[str], steps: Sequence["Step"], request: str,
                 session) -> List[Tuple[str, str, List[str]]]:
    """For a request for a static mesh: the asked .glb / .gltf files whose last writing step (no Mixxer file, no change
    after it) wrote a mesh that still has its skeleton -> (name, the export line that writes it again: that step's own
    when it is an export, the rigged objects). rig-static's R5 lines (decimate, fit, export) write a skinned file now
    that a rig is kept on import."""
    if not _STATIC_RE.search(str(request)) or getattr(session, "scene", None) is None:
        return []
    out = []
    for name in asked:
        if not str(name).lower().endswith((".glb", ".gltf")):
            continue
        last = max((i for i, s in enumerate(steps) if s.ok and any(_wrote(name, f, request) for f in s.files)),
                   default=None)
        if last is None or any(x.changed and _cmd_name(x.line) not in FILE_NEUTRAL for x in steps[last + 1:]):
            continue                                # (not written, or out of date: missing_files says so)
        s = steps[last]
        got = _parsed(s.line, session.scene)
        if any(str(f).lower().endswith("__mesh.glb") for f in s.files) or \
                (got is not None and str(got[1].get("target") or "").lower() == "mixxer"):
            continue                                # (a Mixxer file holds no skin)
        objs = _still_rigged(s.line, request, session)
        if objs:
            again = s.line if _cmd_name(s.line) == "export" else \
                file_line(_typed_path(request, name), request, session, steps=steps)   # (never the recipe again)
            out.append((name, again, objs))
    return out


def _writer(name: str, steps: Sequence["Step"], request: str) -> Optional[str]:
    """The export line of the last step that wrote this file (None when a recipe or nothing wrote it): for a file out
    of date, the same line again writes the objects the model chose (a row of five crates stays five)."""
    for s in reversed(list(steps)):
        if s.ok and any(_wrote(name, f, request) for f in s.files):
            return s.line if _cmd_name(s.line) == "export" else None
    return None


COPIERS = ("array", "duplicate", "separate", "mirror")


def _copies(names: Sequence[str], steps: Sequence["Step"], scene) -> List[str]:
    """The objects this run's array, duplicate, separate or mirror steps made from these objects (or from their
    copies): the row of crates 'array crate 5' made, the pieces 'separate robot' made. Never an object that was there
    before the run (a 'rock2' of its own)."""
    have = list(names)
    for s in steps:
        if not (s.ok and s.made) or _cmd_name(s.line) not in COPIERS:
            continue
        got = _parsed(s.line, scene)
        if got is not None and _obj_name(scene, got[1].get("obj")) in have:
            have += [n for n in s.made if n not in have]
    return have[len(names):]


_PLACE_BEFORE_RE = re.compile(r"\b(?:on|onto|on top of|above|below|under|underneath|beneath|beside|next to|off|"
                              r"from|in|inside|into)\s+(?:the\s+|a\s+|an\s+|its\s+)?$", re.I)


def _named_objects(text: str, scene, places: bool = False) -> List[str]:
    """The visible geometry objects a text names (their scene names, in the order the text names them): an object's
    name or its file's name for it (registry._object_words), never one named only as a place ('put it on the
    floor', 'under the shelf') unless places."""
    words = R._object_words(scene) if hasattr(R, "_object_words") else {n.lower() for n in scene.objects}
    text = str(text)
    hits = []
    for w in words:
        at = [m.start() for m in re.finditer(r"(?<![\w.-])%s(?![\w-])" % re.escape(w), text, re.I)
              if places or not _PLACE_BEFORE_RE.search(text[max(0, m.start() - 20):m.start()])]
        if not at:
            continue
        try:
            o = scene.get(w)
        except C3DError:
            continue
        if o.kind in ("mesh", "points", "splats") and o.visible:
            hits.append((at[0], o.name))
    return list(dict.fromkeys(n for _, n in sorted(hits)))


def _where_typed(name: str, request: str) -> Optional[Tuple[str, int]]:
    """(its sentence, where in it) the request types this file to write: the name typed whole (never inside another
    path: rock.glb in '~/Downloads/rock.glb') after as, to, into, named, called, file or an output word, else where
    it is first typed whole; None when it is not typed."""
    pat = re.compile(r"(?<![\w./~-])" + re.escape(str(name)) + r"(?![\w-])", re.I)
    first = None
    for s in _sentences(request):
        for m in pat.finditer(s):
            prev = (re.findall(r"[\w-]+", s[:m.start()]) or [""])[-1].lower()
            if prev in _FILE_PREV or _OUT_VERB_RE.fullmatch(prev):
                return s, m.start()
            first = first or (s, m.start())
    return first


# The thing a build makes ('Build a simple table from boxes: ...' -> table, 'Make a snowman: ...' -> snowman): the
# words after the build verb up to a preposition or a new clause, their last word. None for a list of things ('Make a
# red ball and a blue box').
_MAKES_RE = re.compile(r"\b(?:build|make|create|construct|assemble)\s+(?:(?:me|us)\s+)?(?:(?:a|an|one|the|some)\s+)?"
                       r"([^.:;,()!?]*)", re.I)
_NOUN_END = {"from", "with", "out", "of", "using", "that", "which", "who", "whose", "where", "on", "in", "at", "for",
             "next", "to", "made", "called", "named", "standing", "resting", "lying", "sitting", "by", "under", "above",
             "below", "beside", "near", "into", "onto", "inside", "about", "as", "like"}
_LIST_START = {"a", "an", "one", "two", "three", "four", "five", "six", "some", "several", "another", "the", "other"}


def build_subject(request: str) -> Optional[str]:
    """The thing a build request makes, as one word (see _MAKES_RE), else None."""
    m = _MAKES_RE.search(str(request))
    words = re.findall(r"[a-z0-9][a-z0-9_-]*", m.group(1).lower()) if m else []
    head: List[str] = []
    for i, w in enumerate(words):
        if w in ("and", "or", "plus"):
            if i + 1 < len(words) and words[i + 1] in _LIST_START:
                return None                         # (a list of things made: no one thing)
            break
        if w in _NOUN_END:
            break
        head.append(w)
    return head[-1] if head else None


def file_line(name: str, request: str, session, objs: Optional[Sequence[str]] = None,
              steps: Sequence["Step"] = (), whole: bool = False) -> str:
    """The export line for a file the request names: its target (mixxer when the request says Mixxer and not
    Blender, web for the web) and --obj with the objects named next to the file, else in the request ('both',
    'together', 'them': every one it names), with the copies this run's steps made of them (_copies: 'export the row
    as crate_row.glb' after 'array crate 5'), else none (everything visible, as for 'all'). whole: a build from an empty
    scene, whose file holds all of it but the parts the file's own clause names ('Export the ball as ball.glb and the
    box as box.glb', 'Export just the nose as nose.glb'; never the rest of the request, which names the parts it
    builds), and never a part that carries the build's own name (build_subject: the top called 'table' in 'Build a
    table ... Export the table as table.glb'). --obj only when that is not every visible object anyway."""
    sc = session.scene
    geo = [o.name for o in sc.objects.values() if o.kind in ("mesh", "points", "splats") and o.visible]
    req = str(request)
    sent, clause = req, req
    at = _where_typed(name, req) or _where_typed(os.path.basename(name), req)
    if at is not None:
        s, i = at
        prev = max((m.end() for m in _ASKED_RE.finditer(s) if m.end() <= i), default=0)
        sent, clause = s, s[prev:i]
    target = ""
    if _MIXXER_RE.search(sent) or (_MIXXER_RE.search(req) and not re.search(r"\bblender\b", req, re.I)):
        target = " mixxer"
    elif _WEB_RE.search(sent):
        target = " web"
    if objs:
        names = list(objs)
    elif re.search(r"\b(?:all|everything|whole scene)\b", clause, re.I):
        names = []
    elif whole:                                     # (from the clause's output verb: 'and export it as robot.glb')
        verb = [m.start() for m in _OUT_VERB_RE.finditer(clause)]
        built = build_subject(req)
        names = [n for n in _named_objects(clause[verb[-1]:] if verb else clause, sc)
                 if built is None or n.lower() not in (built, built[:-1] if built.endswith("s") else built)]
    elif re.search(r"\b(?:both|together|them)\b", clause, re.I):       # (the things the request names, places too)
        names = _named_objects(req, sc, places=True)
    else:
        names = _named_objects(clause, sc) or _named_objects(req, sc)
    names = [n for n in names if n in geo]
    names += [n for n in _copies(names, steps, sc) if n in geo]
    part = f" --obj {shlex.quote(','.join(names))}" if names and set(names) != set(geo) else ""
    return f"export {shlex.quote(name)}{target}{part}"


def _still_rigged(line: str, request: str, session) -> List[str]:
    """The objects an export line writes that still have their skeleton (Scene.rig_of), when the request asks for a
    static mesh ('one static mesh with no skeleton or animations': unrig first)."""
    sc = getattr(session, "scene", None)
    if sc is None or not _STATIC_RE.search(str(request)) or not hasattr(sc, "rig_of"):
        return []
    got = _parsed(line, sc)
    try:
        objs = sc.pick(str((got[1].get("obj") if got is not None else None) or "all"))
    except Exception:  # noqa: BLE001 - a hint only
        return []
    return [o.name for o in objs if o.visible and sc.rig_of(o) is not None]


def _reads_here(line: str, session) -> bool:
    """An export line still reads in the scene as it is now: every object its --obj names is there (a join, delete or
    rename since may have taken one away: 'export robot.glb --obj body,head' after 'join body head --name robot')."""
    sc = getattr(session, "scene", None)
    got = _parsed(line, sc)
    if sc is None or got is None:
        return False
    try:
        return bool(sc.pick(str(got[1].get("obj") or "all")))
    except Exception:  # noqa: BLE001 - a name that is gone
        return False


def _file_lines(missing: Sequence[Tuple[str, Optional[str]]], request: str, session, steps: Sequence["Step"],
                whole: bool = False) -> List[str]:
    """The export line for each missing file: for one written before a later change, the model's own export line
    again (_writer: never a narrower --obj worked out anew) while it still reads (_reads_here); else file_line."""
    out = []
    for n, ln in missing:
        own = _writer(n, steps, request) if ln else None
        out.append(own if own and _reads_here(own, session) else
                   file_line(_typed_path(request, n), request, session, steps=steps, whole=whole))
    return out


def _skeleton(objs: Sequence[str], session) -> str:
    """"character's skeleton (3 bones, 2 animations)"."""
    try:
        c = _counts(*session.scene.objects[objs[0]].rig_counts())
    except Exception:  # noqa: BLE001 - words only
        c = ""
    return f"{_and(objs)}'s skeleton" + (f" ({c})" if c else "")


def _file_ask(missing: Sequence[Tuple[str, Optional[str]]], request: str, session, steps: Sequence["Step"],
              rigged: Sequence[Tuple[str, str, List[str]]] = (), whole: bool = False) -> Tuple[str, str]:
    """(what is not done, the lines that do it) for file_hint."""
    names = [n for n, _ in missing]
    fresh = [n for n, ln in missing if not ln]
    parts = []
    if fresh:
        parts.append(f"the request asks for {_and(fresh)}, and {'it is' if len(fresh) == 1 else 'they are'} not "
                     f"written yet")
        wrote = [os.path.basename(f) for s in steps if s.ok for f in s.files if str(f).lower().endswith(MODEL_EXTS)]
        wrote = [w for w in dict.fromkeys(wrote) if w.lower() not in {n.lower() for n in names}][:2]
        if wrote:
            parts[-1] += f" (this run wrote {_and(wrote)})"
    for n, ln in missing:
        if ln:
            parts.append(f"the request asks for {n}, and it was written before '{_cut(ln, 60)}' changed the scene")
    lines = _file_lines(missing, request, session, steps, whole)
    unrig = list(dict.fromkeys(o for ln in lines for o in _still_rigged(ln, request, session)))
    if unrig:
        parts.append(f"{_and(unrig)} still {'has its' if len(unrig) == 1 else 'have their'} skeleton, and the "
                     f"request asks for a static mesh")
    for n, ln, objs in rigged:                      # (written, but with the skeleton the request drops)
        parts.append(f"{n} was written with {_skeleton(objs, session)}, and the request asks for a static mesh")
        unrig += [o for o in objs if o not in unrig]
        lines.append(ln)
    return "; ".join(parts), "; ".join([f"unrig {shlex.quote(o)}" for o in unrig] + lines)


def file_hint(missing: Sequence[Tuple[str, Optional[str]]], request: str, session, steps: Sequence["Step"],
              rigged: Sequence[Tuple[str, str, List[str]]] = (), whole: bool = False) -> str:
    """'Not done yet: the request asks for stairs_fixed.glb, and it is not written yet. Call: export
    stairs_fixed.glb.' (with the model files this run wrote under other names, the step after which a file written
    early is out of date, or a skeleton the request asks to drop: 'Call: unrig character; export ...'; rigged: files
    written with that skeleton, rigged_files)."""
    what, lines = _file_ask(missing, request, session, steps, rigged, whole)
    return FILE_HINT.format(what=what, lines=lines)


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
            first = x.message.split("\n")[0]
            # the object the answer is about, at its head ('move rail: on top of post* (6 objects ...)', "added cube
            # 'rail' ..."), else the names in it: never one inside a group ('post*', 'post,post_6', 'post..post_6')
            head = re.match(r"(?:added \w+ '([^']+)'|[a-z][\w-]* ([^\s:']+)[\s:])", first)
            hit = [g for g in geo if head and g in head.groups()] or \
                [g for g in geo if re.search(r"(?<![\w.*,-])%s(?![\w.*-]|,[\w*])" % re.escape(g), first)]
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
    tools = build_tools(request, session.scene)              # once: every turn sends the same bytes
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


def _added_again(line: str, key: str, steps: Sequence["Step"], session) -> Optional[str]:
    """For an add line (or text, duplicate: a line that makes a part) that ran before in this run, as typed (key: its
    normal form), while the parts it made then are still in the scene where they were made: their names ('cube'),
    else None."""
    if _cmd_name(line) not in ("add", "text", "duplicate"):
        return None
    sc = getattr(session, "scene", None)
    got = _parsed(line, sc) if sc is not None else None
    if got is None:
        return None
    at = re.findall(r"-?\d+(?:\.\d+)?", str(got[1].get("at") or ""))
    spot = [float(x) for x in at] if len(at) == 3 else [0.0, 0.0, 0.0] if not got[1].get("onto") else None
    bots = _bottoms(session)
    for st in reversed(steps):
        if _ran(st) and st.made and _norm_line(st.line) == key:
            there = [n for n in st.made if n in bots]
            if not there or len(there) != len(st.made):
                return None
            if spot is not None and _cmd_name(line) == "add" and any(
                    math.dist((bots[n][1], bots[n][2], bots[n][0]), spot) > 0.01 for n in there):
                return None                     # (moved since: a new one there is no copy in its place)
            return _and([f"'{n}'" for n in there])
    return None


def _may_idle(line: str, session) -> bool:
    """A line whose step may change nothing the scene shows: a command that changes an object in place (apply, move,
    ground, color ...), never one that makes something (add, array, light ...), reports or writes a file."""
    got = _parsed(line, session.scene)
    return got is not None and got[0].mutates and got[0].name not in CREATES


def _lack_items(request: str, session, moved: Sequence[str], edits: Dict[Tuple[str, str], List[str]],
                steps: Sequence["Step"], build: bool, tools: Sequence[str]) -> List[Tuple[str, str]]:
    """What the request names that the scene still lacks (lacking, with the request as the answer), at most two."""
    return lacking(request, request, session, list(moved), edits, steps, build, tools)[:2]


# The end of a step's result when nothing the scene shows changed (AG7: qwen3.5:2b's 'apply leg-1' on fresh parts, four
# turns): after the first line of the command's own words (they say why, and the line that goes on: 'face statue x',
# 'ground head --force'); the reply's last such result then names what the request still lacks, once the whole reply
# ran.
IDLE_NOTE = "\nnothing in the scene changed"


def _lacks_added(text: str, request: str, session, moved: Sequence[str], edits: Dict[Tuple[str, str], List[str]],
                 steps: Sequence["Step"], build: bool, tools: Sequence[str],
                 files: Optional[Tuple[Any, Any, bool, str]] = None) -> Tuple[str, bool]:
    """A repeat or a refusal that would stop the run, while the request still lacks what a line does (a size, a light
    above the part ...): (the text with 'Not done yet: ... Call: ...', True), so the run goes on once more; for a
    repeated export (files: its missing and rigged files, whole, its first result), one ask with the lacking lines
    first and the file's after them. Else (text, False)."""
    lacks = _lack_items(request, session, moved, edits, steps, build, tools)
    if not lacks:
        return text, False
    what, lines = "; ".join(w for w, _ in lacks), "; ".join(ln for _, ln in lacks)
    if files is not None and (files[0] or files[1]):
        fwhat, fix = _file_ask(files[0], request, session, steps, files[1], whole=files[2])
        return REPEAT_FILE_HINT.format(first=_cut(files[3], 120), what=f"{what}; {fwhat}",
                                       lines=f"{lines}; {fix}"), True
    return f"{text} {FILE_HINT.format(what=what, lines=lines)}", True


def _move_hint(messages: List[Dict[str, Any]], hint_at: Optional[Tuple[int, str]], at: int,
               tail: str) -> Tuple[int, str]:
    """The reminder now on message at: taken out of the older result that held it (RR5: every result kept its 'Done so
    far: ... Request: ...', about 1K tokens of repeats by turn 9). Earlier messages stay as they were (Ollama reuses its
    cache for an unchanged start)."""
    if hint_at is not None and hint_at[0] != at and 0 <= hint_at[0] < len(messages):
        m = messages[hint_at[0]]
        m["content"] = str(m.get("content") or "").replace(hint_at[1], "", 1)
    return at, tail


def _shorten(messages: List[Dict[str, Any]], before: int, est: int, budget: float, run: "AgentRun") -> int:
    """Cut the oldest results (tool results and text-mode 'Results:' before the newest reply, at before) to their first
    clause, oldest first, until the prompt's estimate fits the budget -> the estimate after."""
    for i, m in enumerate(messages[:before]):
        if est <= budget:
            break
        content = str(m.get("content") or "")
        if not (m.get("role") == "tool" or (m.get("role") == "user" and content.startswith("Results:\n"))):
            continue
        short = ("Results: " + first_clause(content[len("Results:\n"):])) if m.get("role") == "user" else \
            first_clause(content)
        if len(short) >= len(content):
            continue
        was = _message_tokens(m)
        m["content"] = short
        est -= was - _message_tokens(m)
        run.shortened += 1
    return est


def _loop(run: AgentRun, request: str, session, model: str, steps: int, client: Any, tools: List[Dict[str, Any]],
          tool_names: str, system: str, log: Optional[Callable[[str], None]], keep_alive: str, num_ctx: int,
          num_predict: int) -> None:
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": request}]
    options = {"temperature": 0, "num_ctx": int(num_ctx), "num_predict": int(num_predict)}
    tool_cmds = {str(t["function"]["name"]).replace("_", "-") for t in tools}
    asked = asked_files(request)                  # the files the request asks to write
    build = builds(request, session.scene)        # a build from shapes (the floor facts name fewer parts)
    whole = build and not _bottoms(session)       # a build from an empty scene: its file holds all of it (no --obj)
    errors: Dict[str, int] = {}
    ran_at: Dict[str, Tuple[str, str, str]] = {}  # line -> (scene digest before it ran, after it, first result line)
    before: List[Tuple[str, str]] = []            # (scene digest before, line) of every step that changed the scene
    edits: Dict[Tuple[str, str], List[str]] = {}  # (command, object) -> the lines that changed it in this request
    sized: Dict[str, str] = {}                    # object (lower case; '*' = all) -> the fit / scale line that sized it
    separated: set = set()                        # the pieces a separate made and what it split (no floor facts)
    moved: Dict[str, None] = {}                   # the objects this run's steps moved or made (in order)
    lacks_asked = False                           # an answer was asked about what the scene lacks (once)
    undone_asked = False                          # an answer that said a part is not done yet was asked about (once)
    lacks_keys: set = set()                       # what the asks about what the scene lacks were about (_lack_keys)
    ran_keys: set = set()                         # ... and what the loop ran itself after them (once each, RT2)
    done_for: List[str] = []                      # ... and what the answer adds about it
    blanks = 0                                    # empty replies asked about (once: an empty reply is no answer, RT1)
    repeats = 0                                   # repeats and calls a guard did not run
    nudges = 0                                    # replies whose tool calls were lost (the second: text mode)
    text_mode = False                             # no tools sent: the model writes command lines in a c3d block
    text_at = 0                                   # the steps run before text mode began
    text_asks = 0                                 # text-mode replies that ran nothing and were asked again (once)
    broken = 0                                   # replies Ollama could not read (one more chance)
    plans = 0
    mixxer_nudges = 0                            # answers given before the Mixxer file the request names
    file_nudges = 0                              # answers given before a file the request names (the second: written)
    glow_said = False
    mixxer_said = ""                             # the last fact about the Mixxer file the request names
    several_said = ""                            # the line of the last fact about a part on top of several (RM7)
    specs = parts_named(request) if build else []    # the sizes and colours a build names for its kinds of part (RS3)
    parts_said: set = set()                      # ... the facts about parts off them, said (never twice)
    sized_no: set = set()                        # lines named_size_gate refused (a second time: a repeat)
    sized_parts: set = set()                     # ... and the parts they would have resized (lower case)
    idle_said = ""                               # the last ask an idle step gave (never the same one again)
    claims = 0                                   # answers naming a line that did not run
    claimed = ""                                 # the line the first such answer named
    repeat_lacked = False                        # a repeat that would stop the run named what it still lacks (once)
    error_lacked: set = set()                    # ... and an error that would (once per command)
    error_hinted: set = set()                    # a camera's or a light's first error gave the request's line (once)
    hint_at: Optional[Tuple[int, str]] = None    # (message, its text) of the one result that holds the reminder
    reply_at = len(messages)                     # the newest reply's first message (older results may be shortened)
    tools_tokens = text_tokens(json.dumps(tools))
    sent_est = 0                                 # the counted size of the last prompt sent ...
    ratio = 1.0                                  # ... and how far over it Ollama's own count came (a denser model)
    t0 = time.time()
    say = log or (lambda s: None)
    stop = ""

    def remember_error(err: str, line: str = "") -> Optional[str]:
        """Count an error: the second of the same stops the run, unless (once a run) the request still lacks what a
        line does (S9: qwen3.5:2b typed 'camera camera --at 2,-4' twice, and the stage ended with no camera and no
        light) -> then what to add to its result ('Not done yet: ... Call: ...'), and the run goes on."""
        nonlocal stop
        errors[err] = errors.get(err, 0) + 1
        cmd = _cmd_name(line) if line else ""
        if errors[err] == 1 and cmd in ("camera", "light") and cmd not in error_hinted:
            # (a camera or a light that did not read, S10: 'light spot warm_light --at 0,2.6': the request's own
            # line for it at once, when the scene lacks it)
            mine = [x for x in _lack_items(request, session, moved, edits, run.steps, build, tool_cmds)
                    if x[1].split()[0] == cmd]
            if mine:
                error_hinted.add(cmd)
                lacks_keys.update(k for _, ln in mine for k in _lack_keys(ln))
                return FILE_HINT.format(what=mine[0][0], lines=mine[0][1])
        if errors[err] >= 2 and not stop:
            if cmd not in error_lacked:
                text, named = _lacks_added("", request, session, moved, edits, run.steps, build, tool_cmds)
                if named:
                    error_lacked.add(cmd)
                    errors[err] = 1                 # (the same error once more stops it)
                    return text.strip()
            stop = "the same error twice"
        return None

    def said_so_far() -> str:
        """What the loop told the model so far: its asks and the results with their facts (never the request)."""
        return "\n".join(str(m.get("content") or "") for m in messages[2:] if m.get("role") in ("user", "tool"))

    def run_for_request(line: str) -> Optional[str]:
        """Run a line the loop offered for the request (RT2) as its own step (auto), with the books a step keeps:
        what it made and moved, the lights and cameras it set, its edit -> its error, or None."""
        lows, lit = _bottoms(session), _lit_state(session)
        ekey = edit_key(line, session)
        fp = _fingerprint(session)
        step, _, err = _run_line(session, line, [], "c3d", {"command": line}, False)
        step.auto = True
        run.steps.append(step)
        say(f"{len(run.steps):>2}. {line} -> {_cut((step.message.splitlines() or [''])[0], 150)} (run for the "
            f"request)")
        if err is None:
            highs = _bottoms(session)
            step.made = [n for n in highs if n not in lows]
            step.lit = [n for n, v in _lit_state(session).items() if lit.get(n) != v]
            moved.update((n, None) for n, v in highs.items() if lows.get(n) != v)
            step.changed = _fingerprint(session) != fp
            if ekey is not None and step.changed:
                for k in [ekey] + _member_keys(session, ekey):
                    edits.setdefault(k, []).append(line)
        return err

    while not stop:
        if len(run.steps) >= steps:
            stop = f"step limit ({steps})"
            break
        est = prompt_tokens(messages) + (0 if text_mode else tools_tokens)
        limit = (num_ctx - CONTEXT_MARGIN) / ratio
        if run.turns and est > limit:
            # near the model's window (RR5: qwen3.5:2b's builds filled it by turn 9): the oldest results are cut to
            # their first clause, oldest first, until it fits; the run stops only when even that does not fit
            est = _shorten(messages, reply_at, est, limit, run)
            if est > limit:
                stop = "the conversation filled the model's context"
                break
            say(f"    (old results shortened to fit the window: {run.shortened})")
        sent_est = est
        body = {"model": model, "messages": messages, "tools": tools, "stream": False, "think": False,
                "keep_alive": keep_alive, "options": options}
        if text_mode:
            body.pop("tools")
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
        if sent_est:                                 # (a model whose words take more tokens than counted)
            ratio = min(1.5, max(1.0, _count(reply.get("prompt_eval_count")) / sent_est))
        run.out_tokens += _count(reply.get("eval_count"))
        msg = reply.get("message") if isinstance(reply.get("message"), dict) else {}
        content = msg.get("content")
        content = (content if isinstance(content, str) else "" if content is None else _json_text(content)).strip()
        calls = _tool_calls(msg.get("tool_calls"))
        via_text = False
        if not calls and content:
            # (a reply of nothing but whole command lines runs, in text mode or not: S11, hydra:1.0's snowman answered
            # 'move top --onto middle --side top', the line the stack's fact had just offered; prose never runs)
            calls = calls_from_text(content, loose=True, scene=session.scene)
            via_text = bool(calls)
        if not calls:
            if not content and _count(reply.get("eval_count")) > 0 and nudges < 2:
                # it wrote something, but no tool call survived: Ollama drops calls to tools that do not exist.
                # Once, the hint; the second time, the rest of the run is command lines (no tools sent)
                nudges += 1
                messages.append({"role": "assistant", "content": ""})
                if nudges == 1:
                    say("    (no tool call could be read: asking again)")
                    hint_cmds = request_hints(request, scene=session.scene)
                    messages.append({"role": "user", "content": EMPTY_HINT.format(
                        tools=tool_names, hints=(f". For this request see {', '.join(hint_cmds)} in the command list"
                                                 if hint_cmds else ""))})
                else:
                    text_mode, text_at = True, len(run.steps)
                    say("    (tool calls keep getting lost: asking for command lines)")
                    messages.append({"role": "user", "content": TEXT_HINT})
                continue
            if text_mode and text_asks < 1 and content and (
                    not any(_ran(x) for x in run.steps[text_at:]) or _line_like(content)):
                # command lines that did not all read (a name, a word of prose among them), or words before any line
                # ran: once, ask for the block again rather than take it as the answer
                text_asks += 1
                say("    (no command line could run: asking for the block again)")
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": TEXT_AGAIN})
                continue
            if content and plans < 1 and _PLAN_RE.search(_straight(content[:300])) and \
                    not any(_ran(x) for x in run.steps[-1:]):
                plans += 1                                  # a plan, not an answer: once, ask for the call
                say("    (a plan, no call: asking for the first step)")
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": PLAN_HINT if not run.steps else
                                 "Do it now: call the tool for the next step."})
                continue
            claim = unrun_claim(content, run.steps) if claims < 2 else None
            fresh: List[str] = []                   # (what the loop ran for the request in this turn: RT2)
            more: List[Tuple[str, str]] = []        # (what lacks that no ask was about yet: asked once each)
            if lacks_asked and content and len(run.steps) < steps and \
                    not (claim is not None and (claims == 0 or (claim == claimed and not _forced(claim)))):
                # asked what the scene lacks and answered again with it still named and still lacking (RT2,
                # hydra:1.0's stage: 'Add a camera at (0,-4,0.3) looking at the product (0,0,0). Use the c3d tool for
                # this.'): the loop runs those lines itself, as it writes a file the request names, and the answer
                # says so. Only lacking()'s lines for what an ask was about, once each, never --force, a delete or a
                # line the edit limit refuses; what lacks that no ask was about yet (R5 qwen3:4b's table: the three
                # legs left once the one there was at its size) is asked about first; what the answer no longer names
                # stays in run.lacks
                items = lacking(request, content, session, list(moved), edits, run.steps, build, tool_cmds)
                todo = [x for x in items if _lack_keys(x[1]) & lacks_keys and not _lack_keys(x[1]) <= ran_keys]
                if todo:
                    ran_keys |= {k for _, ln in todo for k in _lack_keys(ln)}
                    fresh = _run_lacking(todo, lacks_keys, session, edits, run, steps, say, run_for_request)
                    done_for += fresh
                    if fresh:
                        undone_asked = True         # (done for it: never asked again that a part is not done)
                        items = lacking(request, content, session, list(moved), edits, run.steps, build, tool_cmds)
                more = [x for x in items if not _lack_keys(x[1]) & lacks_keys] if len(run.steps) < steps else []
            told = " ".join(fresh) + " " if fresh else ""
            worked = asked and any(_ran(x) for x in run.steps)
            missing = missing_files(asked, run.steps, request) if worked else []
            rigged = rigged_files(asked, run.steps, request, session) if worked else []
            lacks = lacking(request, content, session, list(moved), edits, run.steps, build, tool_cmds) if \
                not lacks_asked and \
                any(_ran(x) for x in run.steps) else []
            if claim is not None and claims == 0:   # an answer naming a line no step ran: once, say so
                claims += 1
                claimed = claim
                say(f"    (the answer names '{claim}', which did not run: asking)")
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": CLAIM_HINT.format(line=claim)})
                continue
            if claim is not None and claim == claimed and not _forced(claim):
                # named again after the question (hydra:1.0 answered 'upaxis statue -z' twice): the line a result
                # offered runs as if the model had written it as a call, so the transcript holds what it says (a line
                # with --force never: it goes past a refusal, so it was only asked about)
                claims += 1
                say(f"    (the answer names '{claim}' again: running it)")
                calls, via_text = [{"function": {"name": "c3d", "arguments": {"command": claim}}}], True
            elif lacks:
                lacks_asked = True                  # what the request names and the scene plainly lacks: once
                undone_asked = undone_asked or says_undone(content)     # (one saying so: the same ask, not twice)
                lacks_keys |= {k for _, ln in lacks for k in _lack_keys(ln)}
                say(f"    (the scene lacks {_and([w for w, _ in lacks])}: asking)")
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": FILE_HINT.format(
                    what="; ".join(w for w, _ in lacks), lines="; ".join(ln for _, ln in lacks))})
                continue
            elif more:
                # what the scene lacks that no ask was about yet: once each (then, named again, the loop runs it)
                lacks_keys |= {k for _, ln in more for k in _lack_keys(ln)}
                say(f"    (the scene lacks {_and([w for w, _ in more])}: asking)")
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": told + FILE_HINT.format(
                    what="; ".join(w for w, _ in more), lines="; ".join(ln for _, ln in more))})
                continue
            elif not undone_asked and any(_ran(x) for x in run.steps) and says_undone(content):
                # an answer that says a part is not done yet (RS1, hydra:1.0: '(Camera not added yet.)' after the
                # camera ask): once a run, what the request still lacks with its lines, else a nudge to do it or answer
                # with what is done
                undone_asked = True
                items = lacking(request, content, session, list(moved), edits, run.steps, build, tool_cmds)
                lacks_keys |= {k for _, ln in items for k in _lack_keys(ln)}
                say("    (the answer says a part is not done: asking)")
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": FILE_HINT.format(
                    what="; ".join(w for w, _ in items), lines="; ".join(ln for _, ln in items)) if items else
                    UNDONE_HINT})
                continue
            elif (missing or rigged) and file_nudges == 0:
                file_nudges += 1                    # a file the request names is not written (or out of date, or
                say(f"    (no {_and([n for n, _ in missing] + [n for n, *_ in rigged])} yet: asking for it)")
                messages.append({"role": "assistant", "content": content})     # holds the skeleton it drops): once
                messages.append({"role": "user", "content": told + file_hint(missing, request, session, run.steps,
                                                                             rigged, whole)})
                continue
            elif (missing or rigged) and file_nudges == 1 and len(run.steps) < steps:
                # asked once and answered again without it: the loop writes it (the request's own words name it),
                # and the answer says so
                file_nudges += 1
                run.answer = " ".join(x for x in [clean_answer(content)] + done_for + _write_asked(
                    missing, request, session, run, steps, say, rigged, whole) if x)
                stop = "answered"
                break
            elif mixxer_nudges < 1 and _MIXXER_RE.search(request) and any(_ran(x) for x in run.steps) \
                    and not wrote_mixxer(run.steps) and mixxer_line(session, run.steps):
                mixxer_nudges += 1                  # the Mixxer file the request names is missing: once, say so
                say("    (no Mixxer file yet: asking for it)")
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": told + MIXXER_HINT.format(
                    line=f"Call: {mixxer_line(session, run.steps)}.")})
                continue
            elif not content and blanks < 1 and len(run.steps) < steps:
                # an empty reply is no answer (RT1: qwen3.5:2b's table and snowman ended on one, the build half done):
                # once, what the request still lacks with its lines (the request's words as the answer, as an idle
                # step reads it), else a nudge to go on or answer
                blanks += 1
                items = _lack_items(request, session, moved, edits, run.steps, build, tool_cmds) if \
                    any(_ran(x) for x in run.steps) else []
                lacks_keys |= {k for _, ln in items for k in _lack_keys(ln)}
                say("    (an empty reply: asking again)")
                messages.append({"role": "assistant", "content": ""})
                messages.append({"role": "user", "content": FILE_HINT.format(
                    what="; ".join(w for w, _ in items), lines="; ".join(ln for _, ln in items)) if items else
                    BLANK_HINT})
                continue
            else:
                run.answer = " ".join(x for x in [clean_answer(content)] + done_for if x)
                stop = "answered" if run.answer else "answered (empty reply)"
                break
        messages.append({"role": "assistant", "content": content} if via_text else
                        {"role": "assistant", "content": content, "tool_calls": calls})
        text_results: List[str] = []
        # (each call's tool name, its result lines and its number of lines; the places (call, result) of the reply's
        # last change and of its last result that ran; what the reply's lines made)
        replies: List[Tuple[str, List[str], int]] = []
        changed_last: Optional[Tuple[int, int]] = None
        ok_last: Optional[Tuple[int, int]] = None
        idle_last: Optional[Tuple[int, int]] = None
        made_in_reply: List[str] = []
        looks = _part_looks(session) if specs else {}     # (each part's size and colours before the reply)
        places = _bottoms(session) if specs else {}       # (... and where each stands: placed_off)
        for call in calls:
            fn = call.get("function") or {}
            tname = str(fn.get("name") or "")
            raw = fn.get("arguments")
            outs: List[str] = []
            items: List[Tuple[str, List[str]]] = []
            if stop:
                outs.append("not run: the agent stopped")
            elif len(run.steps) >= steps:
                stop = f"step limit ({steps})"
                outs.append("not run: the step limit is reached. answer with what is done.")
            else:
                try:
                    lines, notes = call_to_lines(tname, raw, session.scene)
                except (C3DError, RecursionError, ValueError, TypeError) as e:
                    lines, notes = [], []
                    err = str(e) if isinstance(e, C3DError) else \
                        f"this call could not be read ({type(e).__name__}). call one tool with short arguments"
                    run.steps.append(Step(tool=tname, args=raw, line=tname, ok=False, message=f"error: {err}",
                                          via_text=via_text))
                    say(f"{len(run.steps):>2}. {tname} -> error: {_cut(err, 150)}")
                    outs.append(f"error: {err}")
                    err_more = remember_error(err, tname)
                    if err_more:
                        outs[-1] += f" {err_more}"
                for ln in lines:                    # a recipe given a file for out=: without it, or out=<file>
                    split = recipe_out(ln, session, request)
                    items.append((ln, []) if split is None else (split[0], [split[1]]))
                for line, extra in items:
                    if stop or len(run.steps) >= steps:
                        stop = stop or f"step limit ({steps})"
                        outs.append(f"{line}: not run (stopped)")
                        break
                    line_notes = list(notes) + extra
                    for fixer in (lambda ln: gate_again(ln, session, request, _run_made(run.steps), sized_no, edits,
                                                        sized_parts) if build else None,
                                  lambda ln: times_scale(ln, session, request), lambda ln: fit_axis(ln, session, request),
                                  lambda ln: keep_size(ln, session, sized),
                                  lambda ln: upaxis_pose(ln, session, request),
                                  lambda ln: upaxis_flip(ln, session, run.steps),
                                  lambda ln: center_floor(ln, session, request),
                                  lambda ln: offset_point(ln, session, said_so_far())):
                        fix = fixer(line)                   # the request's own size and axis; the size this run
                        if fix is not None:                 # set; -y; xy on the floor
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
                        # (an export of another file: the one the request names; or one that wrote the skeleton a
                        # request for a static mesh drops: unrig first)
                        exp = asked and _cmd_name(line) == "export"
                        miss = missing_files(asked, run.steps, request) if exp else []
                        rig = rigged_files(asked, run.steps, request, session) if exp else []
                        if miss or rig:
                            what, fix = _file_ask(miss, request, session, run.steps, rig, whole=whole)
                            text = REPEAT_FILE_HINT.format(first=_cut(prev[2], 120), what=what, lines=fix)
                        run.steps.append(Step(tname, raw, line, True, f"(repeat, not run) {prev[2]}",
                                              via_text=via_text))
                        say(f"{len(run.steps):>2}. {line} -> (repeat, not run)")
                        named = False
                        if repeats >= 2 and not repeat_lacked:      # (never a stop while it lacks what it can do)
                            text, named = _lacks_added(text, request, session, moved, edits, run.steps, build,
                                                       tool_cmds, (miss, rig, whole, prev[2]))
                            repeat_lacked = named
                        outs.append(text if len(items) == 1 else f"{line}: {text}")
                        if repeats >= 2 and not named:
                            stop = "repeating itself"
                        continue
                    again = _added_again(line, key, run.steps, session) if prev is not None else None
                    if again is not None:
                        # the same add line again while what it made is still there (S11: qwen3.5:2b's 'add cube --size
                        # 4 --at 0,0,0 --color black' ten times, ten 4 m cubes in one place, the stage's camera and
                        # light never made): a copy in the same place is no new part; counts as a repeat
                        repeats += 1
                        text = f"not run: this line ran already and made {again}, which is still there: the same " \
                               f"again puts a copy in the same place. For more of them, give each its place (--at) or " \
                               f"use array; if the request needs nothing more, answer now in one sentence."
                        run.steps.append(Step(tname, raw, line, True, f"(repeat, not run) made {again} already",
                                              via_text=via_text))
                        say(f"{len(run.steps):>2}. {line} -> (repeat, not run: made {again} already)")
                        named = False
                        if repeats >= 2 and not repeat_lacked:      # (never a stop while it lacks what it can do)
                            text, named = _lacks_added(text, request, session, moved, edits, run.steps, build,
                                                       tool_cmds)
                            repeat_lacked = named
                        outs.append(text if len(items) == 1 else f"{line}: {text}")
                        if repeats >= 2 and not named:
                            stop = "repeating itself"
                        continue
                    ekey = edit_key(line, session)
                    no = gate(line, session, request) or turned_already(line, session, request, run.steps)
                    counted = True
                    if no is None and build:        # (a part taken off the size the request names for it, RS2: with
                        no = named_size_gate(line, session, request, _run_made(run.steps))     # the line it means;
                        counted = no is not None and key in sized_no    # each line once uncounted, as a model
                        #                                                 shaping a rail by steps meets it)
                        if no is not None:
                            sized_no.add(key)
                            got_obj = _parsed(line, session.scene)
                            if got_obj is not None and got_obj[1].get("obj"):
                                sized_parts.add(str(got_obj[1]["obj"]).lower())
                            if _offered_line(no) is None:   # (nothing to type instead, S10: 'scale leg-2 0.7' on a
                                # leg at its size, four times: what the request still lacks, as after an idle step)
                                lacks_now = _lack_items(request, session, moved, edits, run.steps, build, tool_cmds)
                                ask = FILE_HINT.format(what="; ".join(w for w, _ in lacks_now),
                                                       lines="; ".join(ln for _, ln in lacks_now))
                                if lacks_now and ask != idle_said:
                                    idle_said = ask
                                    lacks_keys |= {k for _, ln in lacks_now for k in _lack_keys(ln)}
                                    no = f"{no} {ask}"
                    hit = _limit_key(line, session, ekey, edits) if no is None and ekey is not None else None
                    if hit is not None:             # (for a group: one of its objects at the limit too)
                        no = limit_text(hit, edits[hit], line, session, tool_cmds, [x.message for x in run.steps],
                                        request)
                        counted = True
                    if no is not None:                      # a call that would undo the request's own result
                        repeats += 1 if counted else 0
                        run.steps.append(Step(tname, raw, line, True, "(not run) " + no.split(": ", 1)[-1],
                                              via_text=via_text))
                        say(f"{len(run.steps):>2}. {line} -> (not run) {_cut(no.split(': ', 1)[-1], 110)}")
                        named = False
                        if counted and repeats >= 2 and not repeat_lacked:      # (never a stop while it lacks what
                            no, named = _lacks_added(no, request, session, moved, edits, run.steps, build,
                                                     tool_cmds)                 # it can do)
                            repeat_lacked = named
                        outs.append(no if len(items) == 1 else f"{line}: {no}")
                        if counted and repeats >= 2 and not named:
                            stop = "repeating itself"
                        continue
                    lows = _bottoms(session)
                    lit = _lit_state(session)
                    seen = _seen(session) if _may_idle(line, session) else None
                    step, result, err = _run_line(session, line, line_notes, tname, raw, via_text)
                    fp2 = fp if err is not None else _fingerprint(session)
                    if err is None:                 # (the lights and cameras it made or set: lacking's own)
                        step.lit = [n for n, v in _lit_state(session).items() if lit.get(n) != v]
                    if err is None and seen is not None and not step.files and (fp2 == fp or _seen(session) == seen):
                        # it ran and nothing the scene shows changed (qwen3.5:2b's 'apply leg-1' on fresh parts, four
                        # turns): the first line of its own words and that it changed nothing (what the request still
                        # lacks: once the reply ran); no fact, no count
                        step.idle = True
                        result = (step.message.splitlines() or [""])[0][:RESULT_MAX] + \
                            (f"\n(note: {'; '.join(line_notes)})" if line_notes else "") + IDLE_NOTE
                    elif err is None:
                        step.changed = fp2 != fp
                        undone = next((ln for f, ln in before if f == fp2), None) if fp2 != fp else None
                        if undone is not None:                  # the scene is back as it was before an earlier step
                            result += f"\nnote: this put the scene back to how it was before '{_cut(undone, 80)}'"
                        highs = _bottoms(session)
                        step.made = [n for n in highs if n not in lows]
                        moved.update((n, None) for n, v in highs.items() if lows.get(n) != v)
                        # (the pieces of one model a separate made: no floor facts; 'one piece already' made none)
                        if _cmd_name(line) == "separate" and step.made:
                            got = _parsed(line, session.scene)
                            separated.update(step.made + ([_obj_name(session.scene, got[1].get("obj"))] if got else []))
                        facts = floor_notes(lows, highs, request, session, step.message, build, separated)
                        if ekey is not None and ekey[0] == "cammove":
                            facts += motion_notes(session, request)
                        if ekey is not None and ekey[0] == SIZE_KEY and fp2 != fp and \
                                not _sized_part(specs, session, ekey[1], _run_made(run.steps + [step])):
                            # (a part whose size the request names for its kind: built_wrong says it, never the
                            # request's one size read as its own: the stage's '4 m wide' floor for the sphere)
                            done = edits.get(ekey, []) + [line]      # (with this line: what may still run on it)
                            facts += size_notes(session, request, ekey[1], fit_ok=len(done) < MAX_EDITS,
                                                size_ok=_sizes(done) < MAX_EDITS, tools=tool_cmds)
                        if fp2 != fp:                   # (the Mixxer file the request names, while missing: again only
                            mix = mixxer_notes(session, request, run.steps + [step])    # when its line changes)
                            facts += [n for n in mix if n != mixxer_said]
                            mixxer_said = mix[0] if mix else mixxer_said
                        if fp2 != fp and not glow_said:     # (once: the glow the request asks for, while missing)
                            glow = glow_notes(session, request, line)
                            glow_said = bool(glow)
                            facts += glow
                        if fp2 != fp and ekey is not None:
                            count = edit_count(line, ekey, edits) + 1       # (with this line)
                            edits.setdefault(ekey, []).append(line)
                            for mk in _member_keys(session, ekey):      # (a group's line: each of its objects')
                                edits.setdefault(mk, []).append(line)
                                if ekey[0] == SIZE_KEY:
                                    sized[mk[1].lower()] = line
                            if ekey[0] == SIZE_KEY:
                                sized[ekey[1].lower() if ekey[1] not in ("", "all") else "*"] = line
                            if (count if ekey[0] == "move" else len(edits[ekey])) == MAX_EDITS:
                                facts.append(third_change_text(ekey, edits[ekey], session, tool_cmds,
                                                               [x.message for x in run.steps] + [step.message],
                                                               request))
                        for fact in facts:
                            result += f"\nnote: {fact}"
                    run.steps.append(step)
                    say(f"{len(run.steps):>2}. {line} -> {_cut((step.message.splitlines() or [''])[0], 150)}")
                    outs.append(result if len(items) == 1 else f"{line}: {result}")
                    if step.idle:
                        idle_last = (len(replies), len(outs) - 1)
                    if err is not None:
                        err_more = remember_error(err, line)
                        if err_more:
                            outs[-1] += f"\n{err_more}"
                    else:
                        ok_last = (len(replies), len(outs) - 1)
                        ran_at[key] = (fp, fp2, (step.message.splitlines() or [""])[0])
                        if fp2 != fp and not step.idle:
                            before.append((fp, line))
                            changed_last = (len(replies), len(outs) - 1)
                            made_in_reply += step.made
            replies.append((tname, outs, len(items)))
        if changed_last is not None:    # (a part on top of several, once they stand: its line once per reply, after
            # all of its calls and lines ran, under the last that changed the scene: never a line a later line of the
            # same reply runs; again only when the line changes)
            on = several_line(request, session, made_in_reply, edits)
            if on is not None and on[1] != several_said:
                several_said = on[1]
                c, i = changed_last
                replies[c][1][i] += f"\nnote: {on[0]}: {on[1]}"
            if specs:                   # (parts the reply made or changed that are off the size or colour the request
                # names for their kind: after all of its calls ran, so never a part a later call of the reply finished)
                now = _part_looks(session)
                touched = [n for n, v in now.items() if looks.get(n) != v]
                placed = re.findall(r"\b(?:move|size)\s+(\S+)|\badd\s+\S+\s+(\S+)", on[1]) if on is not None else []
                c, i = changed_last
                for what, ln in built_wrong(request, session, touched, specs, [a or b for a, b in placed],
                                            made=_run_made(run.steps)):
                    if (what, ln) not in parts_said:
                        parts_said.add((what, ln))
                        replies[c][1][i] += f"\nnote: {what}: {ln}"
                # (parts the reply made, moved or resized that are not where the request puts them: a table's top
                # under its upper surface, legs off its corners, spheres not stacked; RT3, RT4)
                touched += [n for n, v in _bottoms(session).items() if places.get(n) != v and n not in touched]
                for what, ln in placed_off(request, session, touched, specs, made=_run_made(run.steps), edits=edits,
                                           skip=on[1] if on is not None else ""):
                    if (what, ln) not in parts_said:
                        parts_said.add((what, ln))
                        replies[c][1][i] += f"\nnote: {what}: {ln}"
        if idle_last is not None:       # (a step that changed nothing: what the request still lacks, with its lines,
            # once the whole reply ran: never what a later call of the same reply did; under the reply's last such step;
            # never the same ask as the last idle step's: qwen3.5:2b's four applies in a row)
            lacks = _lack_items(request, session, moved, edits, run.steps, build, tool_cmds)
            ask = FILE_HINT.format(what="; ".join(w for w, _ in lacks), lines="; ".join(ln for _, ln in lacks))
            if lacks and ask != idle_said:
                idle_said = ask
                c, i = idle_last
                replies[c][1][i] += ". " + ask
        tail = ""
        if ok_last is not None and DONE_HINT:   # the reminder: once, after the reply's last result that ran (RR5)
            done = "; ".join(x.line for x in run.steps if _ran(x) and not x.idle)
            tail = "\n" + DONE_HINT.format(request=request, done=done or "nothing yet")
            c, i = ok_last
            replies[c][1][i] += tail
        reply_at = len(messages)
        for c, (tname, outs, _) in enumerate(replies):
            result = "\n".join(outs) or "ok"
            if via_text:
                text_results.append(result)
            else:
                messages.append({"role": "tool", "tool_name": tname, "content": result})
                if tail and ok_last is not None and c == ok_last[0]:
                    hint_at = _move_hint(messages, hint_at, len(messages) - 1, tail)
        if via_text and text_results:
            messages.append({"role": "user", "content": "Results:\n" + "\n".join(text_results) +
                             (TEXT_TAIL if text_mode else CALL_TAIL)})
            if tail:
                hint_at = _move_hint(messages, hint_at, len(messages) - 1, tail)
    if stop == "repeating itself" and asked and any(_ran(x) for x in run.steps):
        # stopped going round in circles with a file the request names missing (hydra:1.0 sent its Mixxer export
        # twice and never answered): the loop writes it, as after a second answer (never over a file the run reads)
        miss = missing_files(asked, run.steps, request)
        if miss:
            _write_asked(miss, request, session, run, steps, say, whole=whole)
    run.stop = stop
    miss = missing_files(asked, run.steps, request)
    run.missing = [n for n, _ in miss]
    try:                                          # (what the request names that the scene lacks: the transcript says)
        run.lacks = [f"{w}: {ln}" for w, ln in lacking(request, request, session, list(moved), edits, run.steps, build,
                                                         tool_cmds, _run_made(run.steps))]
    except Exception:  # noqa: BLE001 - words for the transcript only
        run.lacks = []
    try:                                          # (the lines that write them, for the transcript)
        lines = _file_lines(miss, request, session, run.steps, whole) if miss else []
        run.writes = {n: "; ".join([f"unrig {shlex.quote(o)}" for o in _still_rigged(ln, request, session)] + [ln])
                      for (n, _), ln in zip(miss, lines)}
    except Exception:  # noqa: BLE001 - words for the transcript only
        run.writes = {}
    # a file written with the skeleton a request for a static mesh drops, and the lines that write it again: at a stop
    # that is no answer (repeats, the step limit) nothing else says so
    try:
        rig = rigged_files(asked, run.steps, request, session) if asked else []
        run.rigged = [n for n, _, _ in rig]
        run.writes.update({n: "; ".join([f"unrig {shlex.quote(o)}" for o in objs] + [ln]) for n, ln, objs in rig})
    except Exception:  # noqa: BLE001 - words for the transcript only
        run.rigged = []
    run.seconds = time.time() - t0


_LACK_KINDS = {"size": "size", "fit": "size", "scale": "size", "move": "place", "ground": "place", "add": "place",
               "center": "place", "color": "look", "material": "look", "gradient": "look", "text": "look"}


def _lack_keys(line: str) -> set:
    """What a line lacking() gives is about, known again once the scene has changed (RT2): for each of its lines,
    (camera or light, '') or (size, place or look, the object it changes): the rail asked about with 'add cube rail ...
    --onto post..post_6' is the rail of 'move rail --onto post..post_6'."""
    out = set()
    for x in str(line).split(";"):
        toks = x.split()
        if not toks:
            continue
        cmd = toks[0].lower()
        if cmd in ("camera", "light"):
            out.add((cmd, ""))
            continue
        obj = next((t for t in (toks[2:] if cmd == "add" else toks[1:]) if not t.startswith("--")), "")
        out.add((_LACK_KINDS.get(cmd, cmd), obj.lower()))
    return out


def _run_lacking(items: Sequence[Tuple[str, str]], keys: set, session, edits: Dict[Tuple[str, str], List[str]],
                 run: AgentRun, steps: int, say: Callable[[str], None],
                 run_line: Callable[[str], Optional[str]]) -> List[str]:
    """The loop's own run of what an answer after the ask about what the scene lacks still names (RT2): the lines of
    lacking()'s items (items) that an ask was about (keys, _lack_keys), each line in order as a step of its own (auto),
    within the step limit; never an item with --force, a delete or a line the edit limit refuses -> what the answer
    adds ('Also done for the request: camera --at 0,-4,0.3 --aim product.', or 'Not done: ...' with the error)."""
    out: List[str] = []
    for what, line in items:
        subs = [x.strip() for x in str(line).split(";") if x.strip()]
        if not subs or not (_lack_keys(line) & keys) or any(
                _forced(x) or _cmd_name(x) == "delete" or _refused_by_limit(x, session, edits) for x in subs):
            continue
        ran: List[str] = []
        for x in subs:
            if len(run.steps) >= steps:
                out.append(f"Not done: {what} (the step limit).")
                break
            say(f"    (still lacking: {_cut(what, 80)}: running {x})")
            err = run_line(x)
            if err is not None:
                out.append(f"Not done: {what} ({x}: {_cut(err, 120)}).")
                break
            ran.append(x)
        else:
            out.append(f"Also done for the request: {'; '.join(ran)}.")
    return out


def _write_asked(missing: Sequence[Tuple[str, Optional[str]]], request: str, session, run: AgentRun, steps: int,
                 say: Callable[[str], None], rigged_out: Sequence[Tuple[str, str, List[str]]] = (),
                 whole: bool = False) -> List[str]:
    """The loop's own export of each file the request names that is still missing (_file_lines: the model's own
    export again for a file out of date, else file_line: its target and the objects named next to it, else
    everything), within the step limit -> what the answer adds about it. Never over a file the run reads (the
    request's input, or the file an object came from), and never a mesh that still has the skeleton a request for a
    static mesh drops (that file would be the wrong one); a file written with that skeleton (rigged_out) is said."""
    out = []
    for (name, _), line in zip(missing, _file_lines(missing, request, session, run.steps, whole)):
        if len(run.steps) >= steps:
            out.append(f"Not written: {name} (the step limit).")
            continue
        typed = _typed_path(request, name)
        rigged = _still_rigged(line, request, session)
        reads = _reads_it(typed, request, session)
        why = (f"{reads}, and the agent never writes over it" if reads
               else f"{_and(rigged)} still {'has its' if len(rigged) == 1 else 'have their'} skeleton, and the request "
                    f"asks for a static mesh: unrig {rigged[0]}, then {line}" if rigged else "")
        if why:
            say(f"    (still no {name}: not written, {why})")
            out.append(f"Not written: {name} ({why}).")
            continue
        say(f"    (still no {name}: running {line})")
        step, _, err = _run_line(session, line, [], "c3d", {"command": line}, False)
        step.auto = True
        run.steps.append(step)
        say(f"{len(run.steps):>2}. {line} -> {_cut((step.message.splitlines() or [''])[0], 150)}")
        out.append(f"Also written: {name}, the file the request names ({line})." if err is None else
                   f"Not written: {name} ({line}: {_cut(err, 120)}).")
    for name, line, objs in rigged_out:
        say(f"    ({name} holds {objs[0]}'s skeleton: said, not written again)")
        out.append(f"{name} was written with {_skeleton(objs, session)}, and the request asks for a static mesh: "
                   f"unrig {objs[0]}, then {line}.")
    return out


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

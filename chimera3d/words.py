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
  3. Each clause goes through a fixed list of rules (photo, camera keys, export, file sizes, a part's place on
     another object, text, a base slab described, shapes (and a ring stood up), light rigs, single lights, camera
     moves, textures, skeletons, a height cut off or a base slab, glow taken off, colours, looks, decimate, a height
     above the floor or a part (a place, never a size: ground and move up), move, mesh and point edits, repairs,
     which way it faces, turns, sizes, centre/floor, render, views, info). A rule
     takes the words it used, so two rules never read the same word. A clause that names nothing ('2 m tall', 'make
     them smaller') is about the object the clause before it named.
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
its own front points now); a colour replaces an image texture, so 'keep its texture' (or 'don't lose the texture')
gives the colour lines of the object it was said about --keep-texture, and 'remove the texture' (or 'I don't want to
keep the texture') is 'texture <obj> none', never a delete; 'texture detail' and 'no texture compression' are about
something else and leave the texture alone. keeps_texture(words) says whether words keep it. 'make it a static
mesh', 'no skeleton', 'remove the rig', 'without its bones' and 'drop the animations and the skeleton' are 'unrig
<obj>' (the meshes that keep a skeleton when no object is named, or the object one piece of the words names: 'drop the
animations and the skeleton of the hero' is the hero's alone; never a delete, never a light rig or 'the rig lights',
'make the X static' only for a model, and animations alone are no unrig). 'about the origin' (or 'around its grip at
the origin', 'around its pivot') is rotate --about origin, 'about its centre' --about center, 'around the centre of the
scene' --about 0,0,0, 'around the centre of the table' --about table, and a pivot named with no angle after a turn of
the same object is where that turn goes ('turn it half a turn ..., so turn it about the origin': one turn). A part put
on another object's side with a placing word ('put a cone on the front of the head', 'a nose sticking out of the front
of the head', 'put the nose on top of the head', 'add an orange cone and put it on the front of the head': the new
cone) is add or move --onto <object> --side <side>; 'on the front of X' is then no pose. 'To the left of the table'
(beside it) and 'from the top of the table' are no such place. 'Its grip is at the origin' alone is a fact (no move);
'move it so its centre is at the origin' asks for one. Of 'keep it under 5000 triangles with its textures' only 'keep'
and the texture are the keep (the rest is the decimate); a picture's size ('no textures over 1024 px', "reduce the
crate's textures to 512 px") takes no texture off and is no model size, but a texture taken off that names its size
("remove the crate's 4k textures") comes off. 'In place' is --about center, 'about the point 1,2,0' --about 1,2,0
('around 1,0,0' with no axis named is the x axis); after a turn a clause with no verb is one more turn only when it
turns on its own (', red' is a colour). Sides named together ('2 m wide, 1 m deep and 0.5 m tall', '2 by 1 by 0.5 m')
are one size line ('2,5 m' is 2.5 m). 'Cut off the bottom 3 cm' (and 'and the top 5 cm' after it) is cut <obj> bottom
0.03 and 'remove the slab' clean <obj> --slab (only on a mesh that stands on one; words that describe the slab are no
edit). A delete never takes what the words keep ('so only the rock is left', 'everything except the rock'). A torus or
disc 'standing upright' is add ... --upright. 'No glow' takes the glow off (text --no-glow, or a matte look; 'neon pink
but not glowing' is matte pink). Objects named one after another for one edit ('make the crate and the barrel red',
'scale the crate and the barrel by 2') each get it, a line each; each keeps an amount said for it ('scale the crate by
2 and the barrel by 3') and one named after an edit gets it too ('... and the barrel'); a verb alone waits for the
objects after it only while their words make no edit of another kind ('hide the crate, the barrel blue' is two).
'Both' is two objects (with three or more: a note, no line; before an axis or 'of its': none); a clause whose object
is not in the scene ('and the barrel blue', 'then make the barrel blue' with no barrel) is left out with a note. A
clause with no verb that only adds what a turn left open (its direction, axis, pivot or angle) is that turn ('turn it
half a turn, clockwise', 'around the origin, 45 degrees': one rotate). 'Light' before a shade noun ('a light wood
floor', 'a light shade of blue') is a colour word, never a lamp; before a colour, a lamp only after add, put or place.
Standard library + chimera3d.scene (the camera move names and the face command's reading of a front are read from
chimera3d when they are there).
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import shlex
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
    "polished": "glossy", "car paint": "glossy", "car-paint": "glossy", "clearcoat": "glossy", "clear coat": "glossy",
    "plastic": "plastic", "metal": "metal", "metallic": "metal", "steel": "metal",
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
# a part put on another object's side ('put a cone on the front of the head', 'a nose sticking out of the front of the
# head', 'put the nose on top of the head'): add or move --onto <object> --side <side>, only with a placing word ('the
# front of the head is red' places nothing). A pointed part named by what it is gets a cone.
PART_SHAPES = {"nose": "cone", "beak": "cone", "horn": "cone", "spike": "cone"}
SIDES = {"front": "front", "back": "back", "rear": "back", "left": "left", "right": "right", "top": "top",
         "bottom": "bottom", "underside": "bottom"}
_SHAPE_ALT = "|".join(sorted((re.escape(k) for k in SHAPE_WORDS), key=len, reverse=True))     # (longest first)
# shapes that lie flat when added (a torus's hole faces up): 'standing upright', 'on its edge' or 'its hole facing the
# front' is add ... --upright (primitives.STAND_UP); one that is there already turns its hole to the front: face <obj> z
STAND_UP_SHAPES = ("torus", "disc", "plane", "grid")
UPRIGHT_WORDS = (r"\b(?:standing\s+(?:up(?:right)?|vertical(?:ly)?|on\s+(?:its|their)\s+edges?)|stand(?:s|ing)?\s+"
                 r"(?:it\s+|them\s+)?up(?:right)?|upright|(?:up\s+)?on\s+(?:its|their)\s+edges?|vertical(?:ly)?)\b"
                 r"(?!\s+axis)")
HOLE_FACING = (r"\b(?:with\s+)?(?:its|the|their)\s+holes?\s+(?:is\s+|are\s+)?(?:fac(?:es|e|ing)|point(?:s|ing)?|"
               r"look(?:s|ing)?|turned|towards?|to)\s+(?:to(?:wards?)?\s+|at\s+)?(?:the\s+)?(?:front|forwards?|"
               r"camera|cam|viewer|audience|us|me|-y)\b")
# a base slab a model stands on (what clean --slab cuts off): words that name one, and words that take it off. Named
# with none of those, the words describe it ('which put it on a big flat floor slab about 3 cm thick'): no edit
_SLAB_NOUN = r"(?:(?:base|floor|ground)[\s-]+)?slabs?|(?:base|floor|ground)[\s-]?plates?|plinths?|pedestals?"
SLAB_NOUN = r"\b(?:" + _SLAB_NOUN + r")\b"
SLAB_OFF = (r"\b(?:remov\w*|delet\w*|get(?:ting)? rid|drop\w*|strip\w*|los(?:e|es|ing)|ditch\w*|discard\w*|cut\w*|"
            r"chop\w*|slic\w*|saw\w*|trim\w*|shav\w*|tak(?:e|es|ing)\s+(?:it\s+|them\s+|the\s+\w+\s+)?(?:off|away)|"
            r"break\w*|without|minus|clean\w*|separat\w*|split\w*|detach\w*|isolat\w*|"
            r"no\s+(?:more\s+)?(?:base\s+|floor\s+)?slabs?)\b")
PLACE_WORDS = (r"\b(?:put|puts|putting|place[sd]?|placing|stick(?:s|ing)?|stuck|attach(?:es|ed|ing)?|mount(?:s|ed|"
               r"ing)?|glue[sd]?|gluing|pin(?:s|ned)?|add(?:s|ed|ing)?|hang(?:s|ing)?|hung|set|move[sd]?|moving|"
               r"poke[sd]?|poking|jut(?:s|ting)?|protrud(?:e|es|ing)|com(?:e|es|ing) out)\b")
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
# words after 'light' that make it a shade, as a colour name does: 'a light wood colour', 'a light shade of blue', 'a
# light finish' are colours (or looks), never a lamp
SHADE_NOUNS = ("wood", "wooden", "oak", "pine", "birch", "maple", "walnut", "stone", "sand", "cream", "beige", "shade",
               "shades", "tint", "tints", "tone", "tones", "hue", "hues", "colour", "colours", "color", "colors",
               "coloured", "colored", "finish", "paint", "pastel")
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
LIST_SEPS = (",", "and", "&", "plus")   # what may come between objects listed for one edit ('the crate and the barrel')
_BOTH_NOUNS = r"(?:objects|models|meshes|things|ones|items|shapes|pieces)"   # 'both objects': the two, as 'both'
# the verbs a list of objects may wait on ('clean the crate and the barrel'): VERBS and the mesh fixes' own
LIST_VERBS = VERBS[:-3] + r"|clean|fix|repair|tidy|weld|cut|trim|solidify|thicken|unhide|erase)\b"
# words that look like a verb and are none: 'in place', 'half a turn', 'around its centre' (where a turn goes)
_NO_VERB = (r"\bin[\s-]?place\b|\b(?:quarter|half|full|three[\s-]quarters?)(?:\s+a)?\s+(?:a\s+)?turn\b|"
            r"\b(?:about|around|round)\s+(?:(?:the|its|it's|their|own)\s+)*cent(?:er|re)\b")
# words that only a turn says: after a move, a clause with these and no distance is a turn ('move it up 1 m, then half
# a turn'), never a move
_TURN_ONLY = (r"\d\s*(?:degrees?|degs?|deg)\b|\b(?:quarter|half|full|three[\s-]quarters?)(?:\s+a)?\s+(?:a\s+)?turn\b|"
              r"\b(?:counter[\s-]?clockwise|anti[\s-]?clockwise|clockwise|ccw|cw)\b")


def _has_verb(low: str) -> bool:
    """A verb of its own in a clause ('in place' and 'half a turn' are none)."""
    return re.search(VERBS, re.sub(_NO_VERB, " ", low)) is not None

# words that turn on their own, so a clause with no verb after a turn is one more ('rotate it 90 on z, 45 on x', ', in
# place', ', clockwise'): an angle, an axis, a pivot, a turn's direction
_OWN_TURN = (r"\d\s*(?:degrees?|degs?|deg)\b|\b(?:quarter|half|full|three[\s-]quarters?)(?:\s+a)?\s+(?:a\s+)?turn\b|"
             r"\b[xyz][\s-]?axis\b|\b(?:about|around|round|along|on|over|in)\s+(?:the\s+)?[xyz]\b|"
             r"\b(?:vertical|horizontal)(?:ly)?\b|\bin[\s-]?place\b|"
             r"\b(?:about|around|round|through)\s+(?:(?:the|its|it's|their|own)\s+)*(?:origin|cent(?:er|re)|middle|"
             r"pivot|world|zero|point|axis)\b|\b(?:about|around|round)\s+(?:itself\b|\(?\s*-?\d[\d.]*\s*,)|"
             r"\b(?:counter[\s-]?clockwise|anti[\s-]?clockwise|clockwise|ccw|cw)\b|\bon\s+its\s+side\b|\bsideways\b")

# words for the points or splats themselves (their size), not the cloud they make
ELEMENT_WORDS = r"\b(?:the |these |those |its |their )(?:points|dots|splats|particles|gaussians|blobs|specks)\b"
# words for an object's own surface, size or look: 'make the crate red and the edges smooth' is still about the crate
# (another noun there names another object: 'and the barrel blue' with no barrel is left out, never the crate's)
ASPECTS = (r"(?:edges?|corners?|faces?|surfaces?|shading|normals?|polygons?|polys?|triangles?|tris|vertices|verts?|"
           r"geometry|mesh(?:es)?|models?|objects?|shapes?|size|scale|colou?rs?|finish|paint(?:work)?|coat(?:ing)?|"
           r"looks?|materials?|textures?|"
           r"details?|resolution|outlines?|silhouette|proportions?|rotation|angle|position|height|width|length|depth|"
           r"thickness|holes?|seams?|whole|rest|other|opposite|scene|result|output)")
# a part or side of it that says where it goes or which way it faces ('the bottom on the floor', 'the feet on the
# ground', 'the front facing the camera'): still about it for a place or a turn (a colour on a part is no edit of it)
PLACE_PARTS = (r"(?:bottom|base|underside|top|front|back|rear|sides?|left|right|feet|foot|legs?|wheels?|head|face|"
               r"nose|grip|handle|ends?|tip)")
PLACE_OPS = ("move", "ground", "center", "rotate", "face", "aim", "flip", "upaxis", "lift")
# the verbs of a height above the floor ('put', 'lift', 'elevate', 'sit', 'hover'): lift takes them with its words
_LIFT_VERBS = (r"\b(?:put|puts|putting|place[sd]?|placing|move[sd]?|moving|lift(?:s|ed)?|raise[sd]?|elevate[sd]?|set|"
               r"hang(?:s|ing)?|hung|float(?:s|ing)?|hover(?:s|ing)?|position(?:ed)?|bring|stays?|sits?|rests?|drop)\b")
# the edits a height above the floor (lift) runs after: they change a part's size or turn it about its centre, or set
# its height themselves, so the place the height sets comes last
LIFT_AFTER = ("size", "fit", "scale", "stretch", "rotate", "upaxis", "face", "flip", "aim", "fix", "mirror", "center",
              "ground")
# words that may come before a verb's 'the <noun>' ('please now paint the barrel blue'); any other word there makes the
# noun no subject ('make it look like the barrel', 'put it on the floor')
_LEAD_WORDS = {"please", "pls", "kindly", "now", "also", "then", "just", "and", "so", "can", "could", "would", "will",
               "you", "i", "we", "want", "need", "let", "lets", "let's", "go", "ahead", "finally", "next", "have",
               "get"}
# words a clause may start with that are no object ('make the crate red and another 45', '... and pure white')
_NOT_NOUNS = {"another", "again", "once", "twice", "thrice", "more", "less", "further", "extra", "additional",
              "then", "now", "next", "after", "later", "finally", "lastly", "first", "second", "super", "pure",
              "bright", "deep", "dark", "pale", "light", "soft", "hot", "neon", "vivid", "rich", "warm", "cool", "cold",
              "kinda", "sorta", "kind", "sort", "even", "way", "much", "lot", "half", "double", "triple", "exactly",
              "about", "around", "roughly", "only", "just", "nearly", "almost", "plus", "minus", "same", "similar",
              "matching", "instead", "rather", "maybe", "perhaps", "slightly", "totally", "fully", "nice", "good"}
# 'keep the proportions': a size word scales evenly
EVEN_WORDS = (r"\b(?:keep(?:ing)? (?:the |its |their )?(?:proportions?|aspect(?: ratio)?|shape)|evenly|uniformly|"
              r"proportionally|in proportion|all over)\b")
# image textures. Taking one off ('remove the texture', 'take the texture off', 'no textures') is 'texture <obj>
# none', never a delete. 'keep its texture' ('make the crate red but keep its texture', '..., keeping its size and
# its texture') gives that object's colour lines --keep-texture: the colour tints it. A 'not' in front turns either
# around ('don't lose the texture' keeps it, 'I don't want to keep the texture' takes it off: _negation), and
# 'texture' that only names another thing ('texture detail', 'no texture compression', 'the texture seams') is
# neither. The patterns read no 'not': texture_says() and keeps_texture() do.
_TEX = r"(?:image\s+|picture\s+|photo\s+)?textures?"
_TEX_DET = r"(?:(?:the|its|their|all|any|this|that|these|those)\s+)?(?:[\w'-]+\s+){0,2}?"
_OFF_VERBS = (r"remov(?:e|ing)|delet(?:e|ing)|drop(?:ping)?|strip(?:ping)?|clear(?:ing)?|los(?:e|ing)|eras(?:e|ing)|"
              r"ditch(?:ing)?|discard(?:ing)?|get(?:ting)? rid of|tak(?:e|ing) off|turn(?:ing)? off|switch(?:ing)? off|"
              r"disabl(?:e|ing)|hid(?:e|ing)")
TEXTURE_OFF = (r"\b(?P<verb>" + _OFF_VERBS + r")(?:\s+(?:off|away|out))?\s+" + _TEX_DET + _TEX + r"\b|"
               r"\b(?:tak(?:e|ing)|turn(?:ing)?|switch(?:ing)?)\s+" + _TEX_DET + _TEX + r"\s+off\b|"
               r"\b(?P<no>no|without(?:\s+(?:the|its|their|any|a))?)\s+" + _TEX + r"\b|"
               r"\buntextured\b|\btexture-?(?:free|less)\b|\btextures?\s+(?:off|removed|gone)\b")
# verbs that change a texture: with a 'not' in front they keep it ('don't touch the texture')
TEXTURE_CHANGE = (r"\b(?:touch(?:ing)?|chang(?:e|ing)|alter(?:ing)?|modify(?:ing)?|replac(?:e|ing)|mess(?:ing)? with|"
                  r"ruin(?:ing)?|affect(?:ing)?|paint(?:ing)? over|cover(?:ing)?)\s+" + _TEX_DET + _TEX + r"\b")
# 'keep ... texture' with no word between that does something else to it ('keep its shape and replace its texture');
# preserve, retain and maintain say the same. 'keep it textured' and 'it stays textured' keep it too; 'leave the
# texture' (never 'leave the texture off'); 'tint the texture red' (the colour over it, never a bare 'tint it red')
_KEEP_STOP = (_OFF_VERBS + r"|take|taking|replac(?:e|ing)|chang(?:e|ing)|swap(?:ping)?|switch(?:ing)?|mak(?:e|ing)|"
              r"paint(?:ing)?|us(?:e|ing)|put(?:ting)?|add(?:ing)?|apply(?:ing)?|giv(?:e|ing)|set(?:ting)?|"
              r"turn(?:ing)?|updat(?:e|ing)|redo(?:ing)?|new|without|no|not|never|but|except|instead|rather|or")
_KEEP_VERB = r"(?:keep(?:s|ing)?|preserv(?:e|es|ing)|retain(?:s|ing)?|maintain(?:s|ing)?)"
KEEP_TEXTURE = (r"\b" + _KEEP_VERB + r"\b(?:(?!\b(?:" + _KEEP_STOP + r")\b)[^,;.:!?()])*?\b" + _TEX + r"\b|"
                r"\b(?:with|leave|leaving)\s+(?:its|the|their)\s+" + _TEX + r"\s+(?:on|intact|alone|as it is|as is|"
                r"unchanged|untouched)\b|"
                r"\b(?:leave|leaves|leaving)\s+(?:its|the|their|that|this)\s+(?:[a-z][\w'-]*\s+){0,2}?" + _TEX +
                r"\b(?!\s+(?:off|out|behind|away)\b)|"
                r"\btint(?:s|ed|ing)?\s+(?:its|the|their|that|this)\s+" + _TEX + r"\b|"
                r"\bkeep(?:s|ing)?\s+(?:(?:it|them|everything|all|both|(?:the|its|their|this|that)(?:\s+[\w-]+)?)\s+)?"
                r"textured\b|\b(?:stays?|staying|remains?|remaining|still|left)\s+textured\b|"
                r"\btextures?\s+(?:(?:should|must|has to|have to|needs? to|will|can)\s+)?(?:stays?|remains?|be kept|"
                r"kept|intact|unchanged|untouched)\b|"
                r"\btextures?\s+(?:\w+n't|(?:should|must|can|will|is|are|does|do)\s+(?:not|never))\s+(?:be\s+)?"
                r"(?:removed|lost|changed|touched|dropped|stripped|deleted|replaced|go|gone|change)\b")
# the texture a 'keep' names, at the end of its words ('keep it under 5000 triangles with its textures': 'with its
# textures'): texture_words takes 'keep' and these only, so the words between are read by the other rules. A colour
# right after a 'the' names the texture ('keep the red texture'); a number never does.
_KEEP_NP = (r"(?:\b(?:with|and|plus)\s+)?(?:\b(?:all|both|each|every\s+one)\s+(?:of\s+)?)?"
            r"(?:\b(?:the|its|their|all|any|this|that|these|those|his|her|my|our|your)\s+"
            r"(?:(?!(?:with|and|or|but|plus|to|of|in|on|at|by)\b)[a-z][\w'-]*\s+){0,2}?)?" + _TEX + r"\s*$")
# words between 'keep' and its texture that change nothing ('keep its size and its texture'): taken with it
_KEEP_SAME = (r"(?:\s|\b(?:it|its|it's|the|their|them|this|that|these|those|all|both|same|and|as|is|was|original|"
              r"current|existing|own|size|sizes|scale|shape|proportions?|aspect(?: ratio)?|position|place|location|"
              r"dimensions?|"
              r"height|width|depth|length|look|looks|colou?rs?|materials?|finish|uvs?|name|origin|pivot|rotation|"
              r"orientation|everything|else|also|too)\b)*")
# a texture's size ('no textures over 1024 px', 'drop the textures to 1024', "reduce the crate's textures to 512 px",
# 'the textures of the crate to 1024', '2k textures', 'texture size 1024', 'make the texture smaller'): ask cannot
# change an image's size, and its number is no model size, triangle count or scale. The words, with the verb that leads
# them, go to the clauses no rule understood. A number is a picture's size with a picture's unit (1024 px, 2k, 1080p,
# 1024x1024) or with no other word after it ('over 1024', 'to 512 please'): 'remove the texture of the 2 crates' and
# 'in 2 places' count things. Taking a texture off that names its size ("remove the crate's 4k textures", 'remove the
# textures over 1024 px') still takes it off: the size only says which (texture_says).
_TEX_SIZE_REL = (r"(?:over|under|above|below|beyond|past|to|at|in|of|by|than|up to|down to|down by|max(?:imum)?|"
                 r"exceeding|at most|no more than|(?:no\s+)?(?:larger|bigger|smaller|higher|greater|more|less)\s+than)")
# the relations that give the size to make ('drop the textures to 1024'); the others say which textures ('over 1024 px')
_TEX_SIZE_TO = r"(?:to|down to|at|by|down by|up to|max(?:imum)?|at most|no more than)"
_PIC_UNIT = r"(?:\s*(?:k|px|pixels?|p)\b|\s*x\s*\d+(?:\s*(?:px|pixels?))?\b)"
_PIC_END = (r"(?=\s*(?:$|[,;:!?)]|\.(?!\d)|(?:please|pls|and|or|but|so|then|too|also|for|on|in|at|with|max(?:imum)?|"
            r"each|tops|is|are|now|if|when|because|since|as|by|from|square|wide|resolution|res|size)\b))")
_TEX_SIZE_NUM = (r"(?:(?:a|the|max(?:imum)?|most|least)\s+)?(?:\d[\d.,]*|(?:one|two|four|eight)\s?k\b|half|a\s+half|"
                 r"a\s+third|a\s+quarter)(?!\s*(?:kb|kib|mb|mib|gb|gib|megabytes?|kilobytes?|gigabytes?|megs?)\b)"
                 r"(?:" + _PIC_UNIT + r"|\s*(?:%|percent\b)|" + _PIC_END + r")")
_TEX_SIZE_LEAD = (r"(?:resiz|reduc|downscal|downsiz|downsampl|shrink|scal|lower|cap|limit|compress|bring|cut|drop|halv|"
                  r"decreas|lessen|minimi[sz])\w*")
TEXTURE_SIZE = (r"(?:\b" + _TEX_SIZE_LEAD + r"\s+(?:down\s+)?)?(?:\b(?:no|any|all|without)\s+)?"
                r"(?:\b(?:the|its|their)\s+)?(?:[\w-]*'s\s+)?\b" + _TEX + r"(?:\s+(?:resolution|res|size|sizes|maps?|"
                r"images?))?(?:\s+of\s+(?:(?:the|its|their|this|that)\s+)?(?:[a-z][\w-]*\s+)?)?\s+(?:down\s+)?" +
                _TEX_SIZE_REL + r"\s+" + _TEX_SIZE_NUM + r"|"
                r"(?<![\w.])(?:\d+\s*(?:k|px|pixels?|x\s*\d+(?:\s*px)?)|(?:one|two|four|eight)\s?k)\s+" + _TEX + r"\b|"
                r"\b" + _TEX + r"\s+(?:resolution|res|size)\s*(?:of|=|:|is|at)?\s*" + _TEX_SIZE_NUM + r"|"
                r"\b" + _TEX + r"(?:\s+(?:resolution|res|size))?\s+(?:(?:a\s+(?:bit|little)|much|way)\s+)?(?:smaller|"
                r"bigger|larger|lower|higher)\b")
# the verb that leads a texture's size a few words back ('reduce all of the crate's textures to 512 px'): taken with it
_TEX_SIZE_BACK = (r"\b(?:" + _TEX_SIZE_LEAD + r"|make|set|get)\s+(?:down\s+)?(?:(?:the|its|their|all|any|both|of|this|"
                  r"that|these|those|my|your)\s+|[\w-]*'s\s+|\s)*$")
# what may follow 'texture' when it is the thing taken off ('remove the texture from it', 'no textures at all');
# any other word means 'texture' names that ('texture detail', 'texture compression', 'texture seams')
_TEX_THEN = re.compile(r"(?:from|off|on|of|at|by|and|or|nor|but|then|too|also|please|for|in|into|out|over|as|with|so|"
                       r"to|that|which|it|its|it's|this|the|a|an|my|your|their|them|is|are|was|were|be|now|first|"
                       r"again|away|altogether|anymore|whatsoever|either|yet|still|here|there|everywhere|before|"
                       r"after|because|since|if|when|while|instead|maps?|images?|files?|\w+ly)")
_NEGATION = re.compile(r"\b(?:\w+n't|dont|cant|wont|didnt|doesnt|shouldnt|mustnt|cannot|not(?!\s+(?:only|just)\b)|"
                       r"never|no longer|no need|without|neither|nor|"
                       r"nothing(?!\s+(?:but|except|else\s+but|other\s+than|apart\s+from)\b))\b")
_CLAUSE_BREAK = re.compile(r"[,;.:!?()\n&]|\b(?:and|then|also|plus|but|yet|so|while|though|although|however)\b")


def _both_note(names: Sequence[str]) -> str:
    """The note for 'both' said with three or more objects in the scene: which two is not sure, so no line."""
    shown = ", ".join(names[:6]) + (" ..." if len(names) > 6 else "")
    return f"'both' is two objects, and the scene has {len(names)}: {shown}. say which two"


# a 'not' that turns 'forget' (or 'fail to') around asks for what follows: "don't forget to make it glow"
_NOT_FORGET = re.compile(r"\s+(?:to\s+)?(?:forget(?:ting)?|fail(?:ing)?\s+to|neglect(?:ing)?\s+to)\b")


def _negation(low: str, at: int) -> Optional[int]:
    """Where the 'not' before the words at low[at] starts: a not, never, without or ..n't between the start of
    their clause (a comma, but, and, then, ...) and them ('make it red but don't remove the texture', 'I don't want
    to keep the texture', 'without losing its texture'). None when they are said plainly, or the not is said of
    forgetting them ("don't forget to make it glow", 'do not forget the texture', 'never fail to': they are asked
    for)."""
    before = low[:at]
    cut = max((m.end() for m in _CLAUSE_BREAK.finditer(before)), default=0)
    for m in _NEGATION.finditer(before, cut):
        if not _NOT_FORGET.match(before, m.end()):
            return m.start()
    return None


def _compared(cl, m) -> bool:
    """A comparative said as a comparison, with no verb ('much wider than the robot', '50% bigger than the table'): it
    describes something (the slab under a model), it asks for no new size."""
    return bool(re.match(r"\s+than\b", cl.low[m.end():])) and not cl.has(VERBS)


def _picture_size(rest: str):
    """The picture's size right after a texture word, rest being the words after it (' over 1024 px', ' to 1024', ' in
    8k', ' resolution to 512', ' of the crate to 1024': the object it is on may come between), as a match whose group
    'rel' is the relation word; None when no size follows ('from the crate', ' of the 2 crates', ' in 2 places')."""
    return re.match(r"(?:\s+(?:resolution|res|size|sizes|maps?|images?))?(?:\s+of\s+(?:(?:the|its|their|this|that)\s+)?"
                    r"[a-z][\w'-]*)?\s+(?:down\s+)?(?P<rel>" + _TEX_SIZE_REL + r")\s+" + _TEX_SIZE_NUM, rest)


def _ends_at_texture(rest: str) -> bool:
    """Does the thing named end at the texture word, rest being what follows it ('from the crate', ', just red',
    'at all')? Not in 'texture detail', 'texture compression' or "the texture's seams": they name something else; nor
    in 'no textures over 1024 px' or 'drop the textures to 1024': a size for the picture, not the texture taken off."""
    if re.match(r"'s?\b", rest):
        return False
    w = re.match(r"\s+([a-z0-9][\w'-]*)", rest)
    if w is None:
        return True
    if _picture_size(rest):
        return False
    return bool(_TEX_THEN.fullmatch(w.group(1)))


def texture_says(low: str, full: Optional[str] = None) -> List[Tuple[str, int, int, bool]]:
    """What lower-case words say about an image texture, as (what, start, end, several):
    'off' take it off ('remove the texture', 'no textures', 'I don't want to keep the texture'),
    'keep' keep it ('keep its texture', 'don't lose the texture', 'the texture stays'),
    'verb' a delete word whose 'texture' names something else ('remove the texture seams': no delete either).
    start..end covers the 'not' too. several: the words name more than one texture ('their textures').
    full: the same text before other rules took words from it (the word after 'texture' as typed)."""
    out: List[Tuple[str, int, int, bool]] = []
    full = full if full is not None and len(full) == len(low) else low

    def put(what: str, a: int, b: int, neg: Optional[int] = None) -> None:
        a = a if neg is None else min(a, neg)
        out.append((what, a, b, bool(re.search(r"\b(?:their|all|both|every|these|those)\b|textures\b", low[a:b]))))
    for m in re.finditer(TEXTURE_OFF, low):
        neg = None if m.group("no") else _negation(low, m.start())
        # 'remove the textures over 1024 px': those come off (the size says which); 'drop the textures to 1024' is a
        # size to make and 'no textures over 1024 px' a cap (_ends_at_texture): neither takes the texture off
        size = _picture_size(full[m.end():]) if m.group("verb") else None
        if size is not None and not re.fullmatch(_TEX_SIZE_TO, re.sub(r"\s+", " ", size.group("rel"))):
            whole = True
        else:
            whole = (m.group("verb") is None and m.group("no") is None) or _ends_at_texture(full[m.end():])
        if neg is not None:
            put("keep", m.start(), m.end(), neg)
        elif whole:
            put("off", m.start(), m.end())
        elif m.group("verb") and re.fullmatch(r"remove|delete|erase|get rid of|hide", m.group("verb")):
            put("verb", m.start("verb"), m.end("verb"))         # (the delete and hide rules would read it alone)
    for m in re.finditer(KEEP_TEXTURE, low):
        # a 'not' in front turns every keep around ("it shouldn't stay textured", "I don't want to keep the texture");
        # the words that say their own 'not' ('the texture shouldn't be removed') read only one before them
        said = m.group(0)
        neg = _negation(low, m.start())
        if neg is not None and re.search(r"\b(?:if|whether|matter|mind|care)\b", low[neg:m.start()]):
            neg = None                                  # ("I don't mind if the texture stays": kept)
        if said.startswith("tint") and neg is not None:
            continue                                    # ("don't tint the texture": no keep, nothing taken off)
        put("off" if neg is not None else "keep", m.start(), m.end(), neg)
    for m in re.finditer(TEXTURE_CHANGE, low):
        neg = _negation(low, m.start())
        if neg is not None:
            put("keep", m.start(), m.end(), neg)
    return out


def keeps_texture(words: str) -> bool:
    """Do the words ask to keep an image texture under a new colour ('make it red but keep its texture', 'don't
    lose the texture')? ('I don't want to keep the texture' does not.) The agent's notes read this."""
    return any(w == "keep" for w, *_ in texture_says(words.lower()))


def _keep_clauses(text: str, parts: Sequence[str]) -> Dict[int, bool]:
    """The clauses (indexes into parts: text cut by _Parser.split) a 'keep its texture' in the whole request
    touches -> whether it names several. Read over the whole text: 'keeping its size and its texture' is cut in
    two at 'and'."""
    low = "".join(c.lower() if len(c.lower()) == 1 else c for c in re.sub(_PH, lambda m: " " * len(m.group(0)), text))
    spans, pos = [], 0
    for p in parts:                                  # (each clause is a piece of the text, in order)
        a = text.find(p, pos)
        a = pos if a < 0 else a
        spans.append((a, a + len(p)))
        pos = a + len(p)
    out: Dict[int, bool] = {}
    for what, a, b, several in texture_says(low):
        if what == "keep":
            for i, (s, e) in enumerate(spans):
                if s < b and a < e:
                    out[i] = out.get(i, False) or several
    return out


# glow taken off: 'no glow', 'turn off the glow', 'stop the glow', 'without the neon', 'the glow off', and a 'not' in
# front ('make it not glow', "it shouldn't glow", "don't make it glow"): letters lose it (text --no-glow), a mesh gets a
# look that does not glow (matte). Never 'glow in the dark' (paint), never 'make it glow'.
_GLOW = r"(?:glow(?:s|ing|y)?|emissive|emission|luminous|neon)(?!\s+(?:in the dark|sticks?)\b)"
_GLOWS = _GLOW + r"(?:\s+" + _GLOW + r")?"            # (one glow, said in one or two words: 'the neon glow')
GLOW_OFF = (r"\b(?:no|without|zero)\s+(?:more\s+|the\s+|any\s+|its\s+|their\s+)?" + _GLOWS + r"\b|"
            r"\bnon[-\s]?" + _GLOWS + r"\b|"
            r"\b(?:turn(?:ing)?|switch(?:ing)?|shut(?:ting)?|tak(?:e|ing))\s+(?:off|out)\s+(?:the\s+|its\s+|their\s+)?"
            + _GLOWS + r"\b|"
            r"\b(?:turn(?:ing)?|switch(?:ing)?|shut(?:ting)?|tak(?:e|ing))\s+(?:the\s+|its\s+|their\s+)?" + _GLOWS +
            r"\s+(?:off|out)\b|"
            r"\b(?:remov(?:e|ing)|delet(?:e|ing)|drop(?:ping)?|stop(?:ping|s)?|kill(?:ing)?|disabl(?:e|ing)|"
            r"los(?:e|ing)|get(?:ting)? rid of|ditch(?:ing)?|strip(?:ping)?|clear(?:ing)?)\s+"
            r"(?:(?:the|its|their|it|them|all(?:\s+the)?)\s+)?(?:from\s+)?" + _GLOWS + r"\b|"
            r"\b(?:the\s+|its\s+)?" + _GLOWS + r"\s+(?:off|gone|removed)\b")


def glow_off_says(low: str) -> List[Tuple[int, int]]:
    """Where lower-case words ask for no glow (GLOW_OFF, or a glow word with a 'not' in front: "it shouldn't glow",
    'make it red, not glowing'), as (start, end), the 'not' included."""
    out = [(m.start(), m.end()) for m in re.finditer(GLOW_OFF, low)]
    for m in re.finditer(r"\b" + _GLOWS + r"\b", low):
        if any(a <= m.start() < b for a, b in out):
            continue
        neg = _negation(low, m.start())
        if neg is not None:
            out.append((neg, m.end()))
    return sorted(out)


def glow_off(words: str) -> bool:
    """Do the words ask for no glow ('no glow', 'turn off the glow', "don't make it glow")? The agent's glow note
    reads this: 'Make 3D text HELLO in pink, no glow' asks for no --glow."""
    return bool(glow_off_says(str(words).lower()))


# a rigged model made static: 'make it a static mesh', 'no skeleton', 'remove the rig', 'without its bones', 'drop the
# animations and the skeleton' -> unrig <obj> (the skeleton and its animations go: Chimera3D keeps no clip without its
# skeleton, so animations alone, 'no animations', are no unrig). Never a light rig ('remove the rig lights', "the rig's
# lights"), words with a 'not' in front ("don't remove the rig"), or a word that is an object's name (a model called
# skeleton is deleted, not unrigged). 'make the X static' only for a model: it, them, a mesh's name or a model word
# (character, model, mesh, figure, statue ...): 'make the lighting / shot / sky / animation static' is no unrig.
_RIG_NOUN = (r"(?:skeletons?|(?<!light )(?<!lighting )(?<!camera )(?:rigs?|rigging)(?![\w'-]*\s+(?:lights?|lighting|"
             r"lamps?)\b)|armatures?|bones|skinning)")
_ANIM_NOUN = r"(?:animations?|anims?|animation clips?|clips)"
_RIG_DET = r"(?:(?:the|its|it's|their|his|her|any|all(?:\s+(?:the|its|their))?)\s+)?(?:[\w-]*'s\s+)?"   # (the hero's)
_RIG_ONE = r"(?:" + _RIG_NOUN + r"|" + _ANIM_NOUN + r")\b"
_RIG_LIST = _RIG_DET + _RIG_ONE + r"(?:\s*,?\s*(?:and|or|nor|&|plus|,)\s*" + _RIG_DET + _RIG_ONE + r")*"
_RIG_VERB = (r"\b(?:remov(?:e|ing)|delet(?:e|ing)|drop(?:ping)?|strip(?:ping)?|discard(?:ing)?|los(?:e|ing)|"
             r"ditch(?:ing)?|get(?:ting)? rid of|tak(?:e|ing) (?:off|out|away)|throw(?:ing)? away|clear(?:ing)?|"
             r"eras(?:e|ing))")
_RIG_OFF = _RIG_VERB + r"\s+" + _RIG_LIST
_MODEL_NOUNS = {"character", "characters", "model", "models", "mesh", "meshes", "figure", "figures", "statue",
                "statues", "prop", "props", "object", "objects", "avatar", "avatars", "creature", "creatures"}
UNRIG_WORDS = (_RIG_OFF + r"|\b(?:no|without|minus|sans|free of)\s+" + _RIG_LIST + r"|"
               r"\b(?:un-?rig(?:ged)?|de-?rig(?:ged)?|unskin(?:ned)?)\b|"
               r"\bstatic\s+(?:mesh(?:es)?|models?|objects?|props?|versions?|cop(?:y|ies)|characters?|figures?|"
               r"statues?|poses?)\b|\b(?:make|turn|set)\s+(?:it|them|the\s+(?P<what>[\w-]+))\s+(?:into\s+)?static\b")


def rig_says(low: str, objects: Iterable[str] = (), meshes: Optional[Iterable[str]] = None) -> List[Tuple[int, int]]:
    """Where lower-case words ask for a rigged model made static (UNRIG_WORDS), as (start, end): a skeleton, rig,
    armature, bones or skinning taken off (animations alone are not: 'no animations'), a static mesh, unrig. Not
    after a 'not' ("don't remove the rig", 'without dropping the skeleton'), and not when the word names an object
    in objects. 'make the X static': X is a model word or one of meshes (default: objects)."""
    names = {str(n).lower() for n in objects}
    models = _MODEL_NOUNS | ({str(n).lower() for n in meshes} if meshes is not None else names)
    out: List[Tuple[int, int]] = []
    for m in re.finditer(UNRIG_WORDS, low):
        said = m.group(0)
        if m.group("what") and m.group("what") not in models:
            continue                                  # ('make the lighting static': no model made static)
        nouns = re.findall(r"\b(?:skeleton|rig|rigging|armature|bones|skinning)s?\b", said)
        static = re.search(r"\bstatic\b|\bun-?rig|\bde-?rig|\bunskin", said)
        if not static and not [n for n in nouns if n not in names and n.rstrip("s") not in names]:
            continue                                  # (the clips alone, or an object called skeleton)
        if not re.match(r"(?:no|without|minus|sans|free of)\b", said) and _negation(low, m.start()) is not None:
            continue
        out.append((m.start(), m.end()))
    return out


def _rig_clauses(text: str, parts: Sequence[str], objects: Iterable[str] = (),
                 meshes: Optional[Iterable[str]] = None) -> Dict[int, int]:
    """The clauses (indexes into parts) an unrig reading in the whole request touches -> which reading (its place
    in the words): 'drop the animations and the skeleton of the hero' is one reading cut in two at 'and' (as
    _keep_clauses reads 'keep its texture'), so both pieces are about the hero."""
    low = "".join(c.lower() if len(c.lower()) == 1 else c for c in re.sub(_PH, lambda m: " " * len(m.group(0)), text))
    spans, pos = [], 0
    for p in parts:
        a = text.find(p, pos)
        a = pos if a < 0 else a
        spans.append((a, a + len(p)))
        pos = a + len(p)
    said = rig_says(low, objects, meshes)
    out: Dict[int, int] = {}
    for i, (s, e) in enumerate(spans):
        hit = next((k for k, (a, b) in enumerate(said) if s < b and a < e), None)
        if hit is not None:
            out[i] = hit
    return out


# the side a size word names, for one size line of several sides (tidy_sizes): x wide, y deep, z tall; a length is
# the longer level side (the size command finds it). 'thick', 'across', 'big' and the like name no one side.
_SIDE_WORDS = {"wide": "x", "width": "x", "deep": "y", "depth": "y", "tall": "z", "high": "z", "height": "z",
               "long": "length", "length": "length"}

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
# a distance with its way ('2 m to the left', 'up by 50 cm'): a move, never a size
_DIRS = "|".join(sorted(DIRECTIONS, key=len, reverse=True))
_DISTANCE = (r"(?:" + NUM + r")\s*" + _UNIT_RE + r"\s+(?:to\s+the\s+)?(?:" + _DIRS + r")\b|\b(?:" + _DIRS +
             r")\s+(?:by\s+)?(?:" + NUM + r")\s*" + _UNIT_RE + r"\b")
# what may follow 'over' (or 'above', 'under' ...) after a length that is still a size: '2 m over its longest side',
# '1.5 m over its longest dimension', '3 m over all' (anything else after them is a place: '1 m above the table')
_SIZE_AFTER = (r"(?:(?:its|the|their|his|her)\s+)?(?:own\s+)?(?:(?:longest|largest|biggest|widest|tallest|greatest|"
               r"shortest|smallest|longer|full|whole|entire|total|overall|main|major|long)\s+)?(?:sides?|dimensions?|"
               r"edges?|axis|axes|length|width|height|depth|extent|size|diagonal|span|direction)\b|all\b")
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
# sizes as a list: '2 by 1 by 0.5 m', '2x1x0.5 m', '2,1,0.5' (groups: number, unit, separator, number, unit, ...)
_LIST_NUM = r"(\d+(?:\.\d+)?|\.\d+)\s*((?:" + _UNIT_RE[1:] + r")?"
_LIST_SEP = r"\s*(x|\*|by|,)\s*"
SIZE_LIST = r"(?<![\w.,#-])" + _LIST_NUM + _LIST_SEP + _LIST_NUM + r"(?:" + _LIST_SEP + _LIST_NUM + r")?(?![\w.%])"


def _list_sizes(m) -> Tuple[List[float], List[str], bool]:
    """A SIZE_LIST match -> (the sizes in metres: a unit after the last counts for each, one left out takes the next
    one typed), its separators, whether any unit was typed."""
    vals = [g for g in (m.group(1), m.group(4), m.group(7)) if g is not None]
    units = [m.group(i) for i in (2, 5, 8)][:len(vals)]
    seps = [s for s in (m.group(3), m.group(6)) if s is not None]
    filled = [next((u for u in units[i:] if u), None) or next((u for u in reversed(units[:i]) if u), None) or "m"
              for i in range(len(vals))]
    return [_length(v, u) for v, u in zip(vals, filled)], seps, any(units)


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
    rigged: List[str] = field(default_factory=list)       # meshes that keep a skeleton (unrig makes them static)
    slabs: List[str] = field(default_factory=list)        # meshes that stand on a base slab (clean --slab cuts it off)
    glowing: List[str] = field(default_factory=list)      # meshes with a glowing look (emissive, neon, text --glow)
    spans: Dict[str, Tuple[float, float]] = field(default_factory=dict)      # world bottom and top z of each part
    holds: Optional[Callable[[str], bool]] = field(default=None, repr=False, compare=False)   # held() (of_scene)

    @classmethod
    def of_scene(cls, scene, out: Optional[str] = None, base: str = "", focus=None) -> "View":
        objs = [(o.name, o.kind, bool(o.kind == "mesh" and isinstance(o.meta, dict) and "text" in o.meta))
                for o in scene.objects.values()]
        tris = {o.name: int(o.data.n_faces) for o in scene.objects.values() if o.kind == "mesh" and o.data is not None}
        rig_of = getattr(scene, "rig_of", None)
        rigged = [o.name for o in scene.objects.values() if o.kind == "mesh" and callable(rig_of) and
                  rig_of(o) is not None]
        slabs = []
        try:
            from . import mesh_utils as mu   # noqa: PLC0415  (kept on the mesh: the agent's summary reads it too)
            slabs = [o.name for o in scene.objects.values() if o.kind == "mesh" and o.visible and mu.slab_of(scene, o)]
        except Exception:                             # (words.py also works without the commands loaded)
            slabs = []
        mats = getattr(scene, "materials", {}) or {}
        glowing = [o.name for o in scene.objects.values() if o.kind == "mesh" and any(
            m is not None and (getattr(m, "preset", None) in ("emissive", "neon") or (
                float(getattr(m, "emission_strength", 0) or 0) > 0 and getattr(m, "preset", None) != "unlit"))
            for m in (mats.get(n) for n in getattr(o, "materials", []) or []))]
        fronts, dims, spans = {}, {}, {}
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
                    spans[o.name] = (float(b[0][2]), float(b[1][2]))
            except Exception:
                continue
        def holds(name: str) -> bool:
            from .ops.transform import held_by   # noqa: PLC0415  (asked for one part, when a line needs it)
            o = scene.objects.get(name)
            return o is not None and held_by(scene, o) is not None
        return cls(objects=objs, out=out, base=base, focus=list(focus) if focus else None, tris=tris,
                   fronts=fronts, dims=dims, rigged=rigged, slabs=slabs, glowing=glowing, spans=spans, holds=holds)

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

    def held(self, name: str) -> bool:
        """Another part holds this one (it rests on it, sits on its side or hangs under it: transform.held_by), so
        ground leaves it where it is; False when that is not known."""
        try:
            return bool(self.holds(name)) if self.holds is not None else False
        except Exception:                             # (words.py also works without the commands loaded)
            return False

    def height(self, names: Sequence[str]) -> Optional[float]:
        """How tall these parts are together (lowest bottom to highest top), or None when one is not known."""
        got = [self.spans.get(n) for n in names]
        if not got or any(g is None for g in got):
            return None
        return max(g[1] for g in got) - min(g[0] for g in got)

    def floors(self) -> List[str]:
        """The parts that are the floor itself, never a thing put above it: one called floor or ground (floor,
        ground_plane, floor_slab; never floor_lamp), or a flat plane or slab half a metre across or more whose top is
        at z=0 (transform reads one as the floor: it holds nothing on it, ground puts a part on it; never a coin or a
        sticker on the floor)."""
        out = []
        for n in self.names(GEOMETRY):
            words = {w for w in re.split(r"[\W_\d]+", n.lower()) if w}
            s, d = self.spans.get(n), self.dims.get(n)
            flat = s is not None and d is not None and abs(s[1]) <= max(0.003, 0.01 * (s[1] - s[0])) and \
                s[1] - s[0] <= 0.25 * min(d[0], d[1]) and min(d[0], d[1]) >= 0.5
            if flat or (words & {"floor", "ground"} and words <= {"floor", "ground", "plane", "slab", "base", "tile",
                                                                 "tiles", "mat", "surface", "level", "mesh"}):
                out.append(n)
        return out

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


# words that end a noun said for a part ('the rock sits ...', 'the banner hangs across ...', 'the rock until its bottom
# is ...'): verbs and prepositions after it (absent_noun names the part alone)
_NOUN_ENDS = set("""is are was were be been being am sit sits sitting sat rest rests resting stand stands standing stood
hang hangs hanging hung float floats floating hover hovers hovering stay stays staying lie lies lying lay lays go goes
going get gets end ends ending should must will would could can may might need needs has have had looks look appears
seems remains remain rise rises rising raised lifted placed positioned mounted suspended moved put set kept held holds
hold comes come starts begins touches touching reaches reaching spans spanning runs running crosses crossing extends
extending until till unless so while when where which that who whose across along over above under underneath beneath
below between from to at on in into onto of off up down with without by about around near next beside behind through
against for as than if before after and or but then high tall wide exactly just""".split())


# words for a part that name none ('a part's bottom', 'each piece'): never a part the scene lacks
_ANY_PART = {"part", "parts", "piece", "pieces", "item", "items", "element", "elements", "component", "components"}


def _noun_words(words: Sequence[str]) -> List[str]:
    """The noun of the words a clause starts with: up to a verb, a preposition or a direction ('rock sit', 'banner hangs
    across', 'rock up' -> rock), a possessive's owner ("rock's" -> rock), with no place part or aspect said after it
    ('shelf top', 'shelf base' -> shelf)."""
    out: List[str] = []
    for w in words:
        if w.endswith("'s"):
            out.append(w[:-2])
            break
        if w in _NOUN_ENDS or w in DIRECTIONS or re.fullmatch(VERBS, w):
            break
        out.append(w)
    while out and (re.fullmatch(PLACE_PARTS, out[-1]) or re.fullmatch(ASPECTS, out[-1])) and len(out) > 1:
        out.pop()
    return out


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
        # a decimal comma before a length or an angle ('2,5 m tall' is 2.5 m, '22,5 degrees' 22.5; '1,250 m' stays
        # 1250 m, '2,1,0.5 m' a list)
        self.low = re.sub(r"(?<![\d.,])(\d+),(\d{1,2})(?![\d.,])(?=\s*(?:" + _UNIT_RE + r"|degrees?|degs?)(?![\w\"]))",
                          r"\1.\2", _words_to_digits(orig.lower()))
        self.full = self.low                 # (low before any rule took words: what followed a word as typed)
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
          raw_ok: bool = True, base: str = "", slabs: Optional[Iterable[str]] = None) -> Request:
    """Read a request. objects: the scene's (name, kind, is_text) so names in the words are found.
    image: a photo to turn into 3D (the photo command). options: a Chimera Head's options (filtered with
    filter_options first when they were filled by a model). literal_ok(line): the canonical line (or True)
    when a clause is already a valid command line, so it runs as written; None/False otherwise.
    raw_ok: words that start with 'c3d ' are command lines run as written (False in a Head: they are read
    like other words, so they never write outside the run's folder). base: the name of the file the scene
    was opened from (a Head's attachment): that file named in the words is not opened again. slabs: the meshes
    that stand on a base slab (View.slabs): 'remove the slab' is clean <obj> --slab only for those."""
    return _Parser(words or "", list(objects), image, options or {}, literal_ok, raw_ok, base,
                   list(slabs) if slabs is not None else []).run()


class _Parser:
    def __init__(self, words: str, objects, image, options, literal_ok, raw_ok=True, base="", slabs=()):
        self.raw = words
        self.objects = objects
        self.slabs = list(slabs)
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
        self.prev_absent: Optional[str] = None    # the last clause's subject that names nothing here (absent_noun)
        self.render_path: Optional[str] = None   # a picture file to write ('render it to shot.png')
        self.keep_at: Dict[int, bool] = {}   # clauses a 'keep its texture' touches -> it names several
        self.keep_for: List[Optional[str]] = []   # the objects to keep a texture on (None: every one)
        self.unrig_at: Dict[int, int] = {}    # clauses an unrig reading touches -> which reading ('drop the
        #                                       animations and the skeleton of the hero': one reading, two clauses)
        self.unrig_of: Dict[int, int] = {}    # id(an unrig intent) -> its reading (finish(): one object for it)
        self.used_nouns: set = set()          # nouns clauses were about that name no object ('the car', said twice)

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
        parts = self.split(text)
        self.keep_at = _keep_clauses(text, parts)
        self.unrig_at = _rig_clauses(text, parts, [n for n, _, _ in self.objects],
                                     [n for n, k, _ in self.objects if k == "mesh"])
        self.kept_objs = self.kept_objects(text.lower())     # ('remove the tree and the bush so only the rock is left')
        clauses = [_Clause(c, i) for i, c in enumerate(parts)]
        prev_op = None
        listed: List[str] = []         # objects named one after another, nothing said for them yet ('make the crate
        listed_verb = ""               # and the barrel red': the crate, until 'the barrel red'), the words before the
        listed_left: List[str] = []    # first ('make', 'scale') and their words no rule used (said if none takes them)
        self.last_list: List[str] = []    # the objects the last such list named ('then rotate them': each of them)
        named_only: List[str] = []     # an object said alone after an edit, in a new sentence ('... The barrel.')
        plan: Dict[int, Tuple[str, Any]] = {}   # what a clause takes from the one with an edit before it: its edits
        #                                         ('and the barrel'), its verb ('and the barrel by 3') or a join's list

        def list_dropped(last: bool = False) -> None:
            """A list that got no edit: its words in a note (at the end, an object said alone when no word was)."""
            if listed and (listed_left or (last and named_only)):
                self.note("did not use: " + " ".join((listed_left or named_only)[:8]))

        for k, cl in enumerate(clauses):
            self.prev_op = prev_op
            before = len(self.req.intents)
            if self.literal(cl):
                prev_op = None
                list_dropped()
                listed, listed_left, named_only = [], [], []
                continue
            # a list goes on in a clause after ',' or 'and' that starts with another object ('the barrel red', 'the
            # barrel stand on the floor'); one that names no object takes the list as 'them' ('the crate and the
            # barrel, make them red'); a new sentence ends it
            if listed and self.sep_of(k) not in LIST_SEPS:
                list_dropped()
                listed, listed_left, named_only = [], [], []
            only_name = self.bare(cl)                   # (before a verb is carried in front of it)
            how = plan.pop(k, None)
            head = self.head_object(cl) if listed else None
            if head is not None and listed_verb and not _has_verb(cl.low):
                cl.low = listed_verb + " " + cl.low     # ('scale the crate and the barrel by 2': scale the barrel too)
                cl.orig = listed_verb + " " + cl.orig
            elif how is not None and how[0] == "verb":
                cl.low = how[1] + " " + cl.low          # ('scale the crate by 2 and the barrel by 3': scale the barrel)
                cl.orig = how[1] + " " + cl.orig
            elif listed and len(listed) > 1:
                self.last_list = list(listed)
            self.clause(cl)
            new = self.req.intents[before:]
            if not new and cl.hits == 0 and prev_op in ("rotate", "scale", "fit", "move") and \
                    cl.has(r"\d|\b[xyz]\b|\b(?:left|right|up|down|forwards?|back(?:wards?)?|clockwise|"
                           r"counter[\s-]?clockwise)\b"):
                self.carry(cl, prev_op)                 # 'rotate 90 on z and 45 on x': the verb carries over
                new = self.req.intents[before:]
                for it in new:                          # (the clause's object as clause() read it: never all of them)
                    if it.target is None and it.op not in NO_TARGET:
                        it.target = getattr(cl, "target", None) or getattr(cl, "inherit", None)
            if how is not None and how[0] == "edits" and not new and getattr(cl, "target", None) in self.names_of(
                    GEOMETRY):
                cl.assigned = self.copy_to(how[1], cl)  # ('scale the crate by 2 and the barrel': the barrel too)
                new = self.req.intents[before:]
            elif how is not None and how[0] == "join" and not new and getattr(cl, "target", None) in self.names_of(
                    GEOMETRY):
                how[1].args["names"].append(cl.target)  # ('join the crate and the barrel': those two)
                cl.joined = how[1]
                cl.hits += 1
            nxt = clauses[k + 1] if k + 1 < len(clauses) else None
            nhead = self.head_object(nxt) if nxt is not None else None
            mine = [it for it in new if any(it is x for x in getattr(cl, "assigned", []))]
            if new and nhead is not None and nhead != getattr(cl, "target", None) and len(mine) == len(new) and \
                    self.sep_of(k + 1) in LIST_SEPS and self.verb_only(cl) and (
                        self.bare(nxt) or not _has_verb(nxt.low) and self.alone_fits(nxt, new)):
                self.drop(new)                          # ('rotate the crate and the barrel 45 degrees': a verb alone
                new = mine = []                         # is no edit yet, the list's end says what; 'hide the crate,
                #                                         the barrel blue' is two edits: the next one's own is no turn)
            missing = getattr(cl, "missing", None)
            if missing is not None:
                names = self.names_of(GEOMETRY) or [n for n, _, _ in self.objects]
                self.note(("" if listed else f"left out '{self.restore(cl.full).strip()}': ") + f"no {missing} in the "
                          f"scene (objects: {', '.join(names[:6])}{' ...' if len(names) > 6 else ''})")
                if not listed:                          # (the edits it took from the object named before it go)
                    self.drop(getattr(cl, "assigned", []) + getattr(cl, "defaulted", []))
                    new = self.req.intents[before:]
            if listed and new and ((head is not None and head == getattr(cl, "target", None)) or missing is not None):
                # 'make the crate and the barrel red': each object listed gets the edits of the clause that ends the
                # list, in the order named (one missing from the scene is only named in a note: 'the ball red')
                names = list(dict.fromkeys(listed + ([head] if head is not None else [])))
                self.spread(getattr(cl, "assigned", []), names)
                self.last_list = names
                listed, listed_left, named_only = [], [], []
            elif not new and not getattr(cl, "joined", None) and self.list_item(cl):
                if not listed:
                    listed_verb = self.words_before(cl)
                listed.append(cl.target)
                listed_left += [w for w in cl.leftover() if w not in listed_left]     # (the verb carried: once)
                named_only += [cl.target] if only_name and prev_op and self.sep_of(k) not in LIST_SEPS else []
                continue
            elif listed:
                list_dropped()
                listed, listed_left, named_only = [], [], []
            if getattr(cl, "also", None) and new:       # ('then rotate them 90 degrees': the crate and the barrel)
                self.spread(getattr(cl, "assigned", []), cl.also)
            if nxt is not None and nhead is not None and nhead != getattr(cl, "target", None):
                self.plan_next(cl, nxt, new, mine, k + 1, plan)
            if new:
                prev_op = new[-1].op
            left = cl.leftover()
            if left and not new and cl.hits == 0:
                self.req.unknown.append(self.restore(cl.orig).strip())
            elif left and (new or cl.hits):
                rest = [w for w in left if not re.fullmatch(r"[\d.,%#-]+", w) and
                        w not in (getattr(cl, "missing", None) or "").split()]
                if rest:
                    self.note("did not use: " + " ".join(rest[:8]))
        list_dropped(last=True)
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
        """The clauses, cut at ; , . and 'and', 'then', 'also', 'plus', '&'. self.seps: what came before each one
        (None, ';', ',', '.', or the word): a list of objects goes on only after ',', 'and', '&' or 'plus'."""
        out, buf, i = [], [], 0
        seps, sep = [], None
        low = s.lower()
        n = len(s)

        def cut(word: str) -> None:
            nonlocal buf, sep
            out.append("".join(buf))
            seps.append(sep)
            buf, sep = [], word
        while i < n:
            ch = s[i]
            if ch in ";\n":
                cut(";"); i += 1; continue
            if ch == ",":
                prev = s[:i].rstrip()[-1:] if s[:i].rstrip() else ""
                nxt = s[i + 1:].lstrip()[:1]
                if not (prev.isdigit() and (nxt.isdigit() or nxt == "-")):
                    cut(","); i += 1; continue
            if ch == "." and (i + 1 == n or s[i + 1] in " \t") and not (i > 0 and s[i - 1].isdigit()
                                                                          and i + 1 < n and s[i + 1].isdigit()):
                cut("."); i += 1; continue
            m = re.match(r"\s(?:and then|and also|then|also|plus|and|&)\s", low[i:i + 12]) if ch in " \t" else None
            if m:
                cut(m.group(0).strip()); i += m.end() - 1; continue
            buf.append(ch)
            i += 1
        cut("")
        kept = [(c.strip(), p) for c, p in zip(out, seps) if c.strip()]
        self.seps = [p for _, p in kept]
        return [c for c, _ in kept]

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
        e = self.export                                    # (what this clause adds to the export: export_slot)
        cl.export_mark = (len(e.get("paths") or []), list(e["targets"]), list(e["formats"]))
        self.files_in(cl)
        # a clause with no verb after a move or a turn carries it ('rotate it 90 on z, 45 on x', ', in place'); a turn
        # only into words that turn ('rotate it 180 degrees, red' and ', 2 m tall' are a colour and a size, never more
        # turns; a bare number left over still carries it in run())
        if getattr(self, "prev_op", None) in ("move", "rotate") and not _has_verb(cl.low) and not texture_says(cl.low):
            # (', then 2 m to the left' after a turn: a distance with its way is a move, never a fit to 2 m; ', then
            # half a turn' after a move: a turn)
            verb = "rotate" if cl.has(_TURN_ONLY) and not cl.has(_DISTANCE) else \
                "move" if self.prev_op == "move" or (not cl.has(_OWN_TURN) and cl.has(_DISTANCE)) else \
                "rotate" if cl.has(_OWN_TURN) else None
            if verb is not None:
                cl.low = verb + " " + cl.low
                cl.orig = verb + " " + cl.orig
                cl.carried = verb
        self.place_side(cl)                                # 'on the front of the head': read before its object
        self.pivot_of(cl)                                  # 'around the centre of the table': the same
        self.height_of(cl)                                 # '1 m above the floor', '... above the table': the same
        target = self.mention(cl)
        if target is None:
            target = getattr(cl, "file_target", None)      # 'broken.stl' when broken is in the scene already
        cl.named = target is not None                      # (named here, not 'it': a list item names its object)
        inherit = None
        unsure = getattr(cl, "unsure", None)               # ('make both red' with three objects: which two?)
        if unsure is not None:
            target = None
        elif target is not None:
            self.last_target = target
            self.last_elements = bool(re.search(ELEMENT_WORDS, cl.orig.lower()))
            if not getattr(cl, "also", None):
                self.last_list = []                        # (one object named: a list before it is done)
        elif self.last_target and cl.has(r"\b(?:it|them|they|its|their|these|those)\b"):
            target = self.last_target                      # 'the splats look too big; make them 30% smaller'
            cl.elements = getattr(self, "last_elements", False)
            pair = getattr(self, "last_list", [])
            if len(pair) > 1 and target in pair and cl.has(r"\b(?:them|they|their|these|those)\b"):
                cl.also = list(pair)                       # ('make the crate and the barrel red, then rotate them')
        elif self.last_target:
            inherit = self.last_target                     # 'make the rock red, 2 m tall': still the rock
            pair = getattr(self, "last_list", [])
            if len(pair) > 1 and inherit in pair:
                cl.also = list(pair)                       # ('make the crate and the barrel red, 2 m tall': both)
        cl.target, cl.inherit = target, inherit
        beside = getattr(cl, "beside", None)
        if beside is not None:                             # 'move the lamp to the left of the table': no place read
            who = target if target in self.names_of(GEOMETRY) else "<obj>"
            self.note(f"did not use '{beside[0]}': beside {beside[1]}, give a point (move {who} to x,y,z); on its "
                      f"{beside[2]} face: move {who} --onto {beside[1]} --side {beside[2]}")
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
        cl.start = len(self.req.intents)                  # (size_list leaves a shape this clause makes its own size)
        cl.assigned = []                                   # (the edits that took the clause's object: a list spreads)
        cl.defaulted = []                                  # (and those left to the run's own object: no name said)
        for rule in (self.text_words, self.slab_said, self.shape, self.stand_up, self.lights, self.light_one,
                     self.camera_moves,
                     self.world,
                     self.texture_words, self.unrig_words, self.cut_words, self.glow_off_words,
                     self.gradient, self.material, self.color, self.decimate, self.points_ops, self.lift,
                     self.move, self.mesh_ops, self.rotate, self.size, self.center_ground, self.render, self.info):
            before = len(self.req.intents)
            rule(cl)
            for it in self.req.intents[before:]:
                if it.target is None and target is not None and it.op not in NO_TARGET:
                    it.target = target
                    cl.assigned.append(it)
                elif it.target is None and inherit is not None and it.op not in NO_TARGET + SCENE_OPS:
                    it.target = inherit
                    cl.assigned.append(it)
                elif it.target is None and unsure is not None and it.op not in NO_TARGET + SCENE_OPS:
                    cl.assigned.append(it)
                elif it.target is None and it.op not in NO_TARGET + SCENE_OPS:
                    cl.defaulted.append(it)                # (on 'it' as the run finds it: the focus or the one)
        if unsure is not None and cl.assigned:             # 'make both red' with three objects: no line, a note
            self.drop(cl.assigned)
            cl.assigned = []
            self.note(_both_note(unsure))
        said = self.subject_of(cl) if target is None and unsure is None else []
        if said and (cl.assigned or cl.defaulted) and (inherit is not None or self.after_edits(cl)):
            # 'make the crate red and the barrel blue' (or 'make it red and the barrel blue', 'make the crate red, then
            # make the barrel blue') with no barrel: the clause is the barrel's, never the crate's (run() leaves it
            # out, or gives it to the objects listed before it: 'make the crate and the barrel red'); a word for the
            # object's own surface or look is still about it ('and the edges smooth'), and so is a part that says
            # where it goes ('the feet on the ground'), or a noun said for it before ('make the car red, the car
            # shiny'); with no object named before, a shape word may be it ('make it red and the cube shiny')
            words, after = said
            if not any(re.fullmatch(ASPECTS, w) for w in words + [after]) and not (
                    any(re.fullmatch(PLACE_PARTS, w) for w in words) and
                    all(it.op in PLACE_OPS for it in cl.assigned + cl.defaulted)) and \
                    not set(words) & (self.used_nouns | set(re.split(r"[\W_]+", self.base.lower()))) and (
                        inherit is not None or not set(words) & (set(SHAPE_WORDS) - {"floor"})):
                cl.missing = " ".join(words)
        elif inherit is not None and cl.assigned and not _has_verb(cl.full) and all(
                it.op == getattr(self, "prev_op", None) for it in cl.assigned):
            # 'make the crate red and barrel blue' with no barrel: a word no rule read, where the object was before
            w = re.match(r"\s*([a-z][a-z-]{2,})\b", cl.full)
            if w and cl.low[w.start(1):w.end(1)] == w.group(1) and cl.leftover() == [w.group(1)] and not (
                    w.group(1) in FILLER or w.group(1) in _NOT_NOUNS or w.group(1).endswith(("ly", "er", "est")) or
                    re.fullmatch(ASPECTS + "|" + PLACE_PARTS, w.group(1)) or w.group(1) in SHAPE_WORDS):
                cl.missing = w.group(1)
        self.prev_absent = self.absent_noun(cl) if target is None and inherit is None and unsure is None else None
        if said and getattr(cl, "missing", None) is None:
            self.used_nouns.update(said[0])                # ('make the car red, the car shiny': one car)

    def subject_of(self, cl: _Clause) -> Optional[Tuple[List[str], str]]:
        """The noun a clause starts with ('the barrel blue', 'make the barrel blue', 'please paint the arms blue' ->
        ['barrel'] ...): up to three words after its 'the' that no rule read (or 'floor' and 'ground', which put it on
        the floor only after on/to), and the word after them; None when it starts otherwise ('make it look like the
        barrel', 'put it on the floor')."""
        off = max(0, len(cl.low) - len(cl.full))           # (a verb carried in front of it)
        m = re.match(r"\s*((?:[a-z']+\s+){0,3}?)(?:the|this|that|my|our|your)\s+", cl.full)
        if m is None or not all(re.fullmatch(LIST_VERBS, w) or w in _LEAD_WORDS for w in m.group(1).split()):
            return None
        said: List[str] = []                               # (the words after it no rule took: 'the upper half blue')
        after = ""                                         # (and the word after those: 'the stone texture removed')
        for t in re.finditer(r"\S+", cl.full[m.end():]):
            a, b = m.end() + t.start(), m.end() + t.end()
            w = t.group(0)
            taken = cl.low[off + a:off + b] != cl.full[a:b]
            if not said and taken and w in ("floor", "ground"):
                said.append(w)                             # ('and the floor grey': the floor's, never a ground)
                continue
            if len(said) == 3 or not re.fullmatch(r"[a-z][\w-]*", w) or w in FILLER or taken:
                after = w
                break
            said.append(w)
        return (said, after) if said else None

    def after_edits(self, cl: _Clause) -> bool:
        """An earlier clause of this request edited an object ('make it red'; never only the background, the lights
        or the camera: 'the background navy, the car blue' is the car's first word), and none makes or brings in an
        object (one named here may be what it makes: 'add a cube and make the box red', 'open car.glb, the car red')."""
        prior = self.req.intents[:getattr(cl, "start", 0)]
        return any(i.op not in NO_TARGET + SCENE_OPS for i in prior) and not self.image and not any(
            i.op in ("add", "text", "open", "import", "photo", "duplicate", "raw", "separate") for i in prior)

    def drop(self, its: Sequence[Intent]) -> None:
        """Take these intents out of the request (by identity: two alike stay apart)."""
        ids = {id(i) for i in its}
        self.req.intents[:] = [i for i in self.req.intents if id(i) not in ids]

    def sep_of(self, k: int) -> Optional[str]:
        """What came before clause k (split: None, ';', ',', '.' or the word)."""
        seps = getattr(self, "seps", [])
        return seps[k] if 0 <= k < len(seps) else None

    def head_object(self, cl: _Clause) -> Optional[str]:
        """The object a clause starts with and the only one it names ('the barrel red', 'barrel blue' -> barrel), or
        None ('the box red like the ball' names two: no list goes on in it)."""
        names = [n for n, _, _ in self.objects if len(n) > 1 and n.lower() not in FILLER]
        said = [n for n in names if any(re.search(r"(?<![\w-])%s(?![\w'-])" % re.escape(f), cl.low)
                                        for f in {n.lower(), n.lower().replace("_", " ")})]
        for n in sorted(said, key=len, reverse=True):
            for form in {n.lower(), n.lower().replace("_", " ")}:
                if re.match(r"\s*(?:(?:the|my|our|this|that)\s+)?%s(?![\w'-])" % re.escape(form), cl.low):
                    return n if all(m == n or m.lower() in n.lower() for m in said) else None
        return None

    def list_item(self, cl: _Clause) -> bool:
        """The clause names one object and asks nothing yet: 'make the crate', 'scale the crate', 'the barrel' (a list
        cut at 'and' or a comma: what to do comes in a later clause)."""
        return getattr(cl, "target", None) in {n for n, _, _ in self.objects} and getattr(cl, "named", False) and \
            getattr(cl, "unsure", None) is None and not getattr(cl, "also", None) and \
            all(re.fullmatch(LIST_VERBS, w) for w in cl.leftover())

    def verb_only(self, cl: _Clause) -> bool:
        """The clause is a verb and the object it names, nothing more ('rotate the crate', 'smooth the crate'; never
        with an amount of its own: 'scale the crate by 2')."""
        t = getattr(cl, "target", None)
        if t not in {n for n, _, _ in self.objects}:
            return False
        low = cl.orig.lower()
        for form in (t.lower(), t.lower().replace("_", " ")):
            low = re.sub(r"(?<![\w-])%s(?![\w'-])" % re.escape(form), " ", low)
        if re.search(r"\d", re.sub(_PH, " ", low)):
            return False
        rest = [w for w in re.findall(r"[a-z][\w'-]*", low) if w not in FILLER]
        return bool(rest) and all(re.fullmatch(LIST_VERBS, w) for w in rest)

    def bare(self, cl: _Clause) -> bool:
        """The clause, not run yet, is an object's name and nothing more ('the barrel', 'and the barrel too')."""
        t = self.head_object(cl)
        if t is None:
            return False
        low = cl.low
        for form in (t.lower(), t.lower().replace("_", " ")):
            low = re.sub(r"(?<![\w-])%s(?![\w'-])" % re.escape(form), " ", low)
        return all(w in ("the", "my", "our", "this", "that", "too", "also", "as", "well", "please")
                   for w in re.findall(r"[^\s!?.,;:]+", low))

    def alone_fits(self, nxt: _Clause, new: Sequence[Intent]) -> bool:
        """The clause after one that made new, read on its own (a trial on a copy of the parser: nothing here
        changes), makes no edit, or only edits of the same kind: 'the barrel 45 degrees' after a turn is the turn's
        angle; 'the barrel blue' is an edit of its own."""
        trial = copy.deepcopy(self, {id(self.literal_ok): self.literal_ok, id(self.objects): self.objects})
        trial.prev_op = new[-1].op if new else None
        n = len(trial.req.intents)
        trial.clause(_Clause(nxt.orig, nxt.index))
        return {i.op for i in trial.req.intents[n:]} <= {i.op for i in new}

    def plan_next(self, cl: _Clause, nxt: _Clause, new: Sequence[Intent], mine: Sequence[Intent], k: int,
                  plan: Dict[int, Tuple[str, Any]]) -> None:
        """What clause k, which starts with another object (nxt), takes from cl when cl made an edit: 'and the barrel'
        (or '; the barrel too') its edits; 'and the barrel by 3' its verb, when the words alone make no other edit
        ('scale the crate by 2 and the barrel by 3'); a join's list the object ('join the crate and the barrel')."""
        joins = [i for i in new if i.op == "join" and "names" in i.args] + (
            [cl.joined] if getattr(cl, "joined", None) is not None else [])
        too = re.search(r"\b(?:too|also|as well)\b", nxt.low) is not None
        if self.sep_of(k) not in LIST_SEPS + ("and also", "also", "then", "and then") and not too:
            return                                     # (a new sentence: 'make it red. The barrel.' is no 'too')
        if joins and self.bare(nxt):
            plan[k] = ("join", joins[-1])
        elif not mine or len(mine) != len(new) or getattr(cl, "target", None) not in self.names_of(GEOMETRY):
            return
        elif self.bare(nxt):
            plan[k] = ("edits", list(mine))
        elif not too and not _has_verb(nxt.low):
            verb = self.words_before(cl)
            if _has_verb(verb) and self.alone_fits(nxt, new):
                plan[k] = ("verb", verb)

    def copy_to(self, its: Sequence[Intent], cl: _Clause) -> List[Intent]:
        """A copy of each edit for the object cl names ('make the crate red and the barrel': the barrel red too)."""
        out = []
        for it in its:
            if it.op in NO_TARGET + SCENE_OPS + ("delete",):
                continue
            self.order += 1
            out.append(Intent(op=it.op, args=copy.deepcopy(it.args), target=cl.target, clause=cl.orig,
                              stage=it.stage, order=self.order))
            self.req.intents.append(out[-1])
        cl.hits += len(out)
        cl.take_all(r"\b(?:too|also|as well)\b")
        return out

    def words_before(self, cl: _Clause) -> str:
        """The words before the object a list item names ('please paint the crate' -> 'please paint'), as said."""
        low = cl.orig.lower()
        for form in (cl.target.lower(), cl.target.lower().replace("_", " ")):
            m = re.search(r"(?<![\w-])%s(?![\w'-])" % re.escape(form), low)
            if m:
                return re.sub(r"\b(?:the|my|our|this|that|both)\s*$", "", low[:m.start()]).strip()
        return ""

    def spread(self, its: Sequence[Intent], names: Sequence[str]) -> None:
        """Each object in names gets the edits its (made for one of them by a clause), in the order named: a copy
        for each other one, before or after it in the run."""
        for it in its:
            k = next((i for i, x in enumerate(self.req.intents) if x is it), None)
            if k is None:
                continue
            p = names.index(it.target) if it.target in names else len(names)
            copies = []
            for j, n in enumerate(names):
                if j != p and n != it.target:
                    copies.append((j, Intent(op=it.op, args=copy.deepcopy(it.args), target=n, clause=it.clause,
                                             stage=it.stage, order=it.order + (j - p) / (len(names) + 1))))
            self.req.intents[k:k + 1] = [c for j, c in copies if j < p] + [it] + [c for j, c in copies if j > p]

    def carry(self, cl: _Clause, op: str) -> None:
        """'rotate 90 on z and 45 on x': a clause without a verb keeps the previous one."""
        if op == "rotate":
            cl.low = "rotate " + cl.low
            cl.carried = "rotate"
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
        m = next((x for x in cl.finditer(r"\b(everything|all of (?:it|them)|all (?:the )?objects|every object|both of "
                                         r"them|both|the whole (?:scene|thing)|(?<!is )(?<!are )(?<!it's )(?<!was )"
                                         r"(?<!at )all)\b")
                  if not (x.group(1) == "both" and re.match(r"\s+(?:(?:the\s+)?[xyz](?:[\s-]?ax[ie]s)?\b|of\s+(?:its|"
                                                            r"his|her|their)\b)", cl.low[x.end():]))), None)
        # (not 'both' about axes or its own parts: 'on both x and y', 'both of its sides')
        tex = re.match(r"\s+(of\s+)?(?:(?:the|its|their|his|her|my|your|our)\s+)?(?:[a-z][\w'-]*\s+)?" + _TEX + r"\b",
                       cl.low[m.end():]) if m and m.group(1) in ("all", "both") else None
        if tex and (tex.group(1) or re.search(r"\b(?:with|and|plus|keep(?:s|ing)?|preserv\w*|retain\w*|maintain\w*)"
                                              r"\s+$", cl.low[:m.start()])):
            m = None                               # ('keep it 2 m tall with all of its textures': the keep's words)
        if m and not cl.has(r"\ball (?:three|kinds|types|holes|the holes|sides|angles|four sides)\b"):
            cl.take(m)
            nxt = re.match(r"\s+([a-z]+)", cl.low[m.end():])
            ones = re.match(r"\s+(?:of\s+the\s+)?" + _BOTH_NOUNS + r"\b", cl.low[m.end():]) \
                if m.group(1) == "both" else None
            if ones:                                   # ('delete both objects', 'remove both models': the two)
                cl.take(_Span(m.end(), m.end() + ones.end(), ones.group(0)))
            if m.group(1).startswith("both") and (ones or not (nxt and nxt.group(1).endswith("s") and nxt.group(1)
                                                               not in FILLER)):  # ('fill both holes': all, as before)
                # 'make both red', 'remove both of them': the two a list named last, or the scene's two objects; with
                # three or more 'both' names none for sure (no line: clause() and delete_words say which there are)
                pair = getattr(self, "last_list", [])
                geo = self.names_of(GEOMETRY)
                if len(pair) == 2:
                    cl.also = list(pair)
                    return pair[-1]
                if len(geo) > 2:
                    cl.unsure = geo
                    return None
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
            for said in re.finditer(r"\b(?:with|including|include|keep(?:ing)?|plus)\s+(?:the\s+|its\s+|my\s+|all\s+"
                                    r"(?:the\s+)?)?(lights?|lighting|cameras?)(?:\s+(?:and|&|plus)\s+(?:the\s+|its\s+|"
                                    r"my\s+|all\s+(?:the\s+)?)?(lights?|lighting|cameras?))?\b", self.raw.lower()):
                e.setdefault("with_kinds", set()).update("camera" if w.startswith("camera") else "light"
                                                         for w in said.groups() if w)   # (what a named export adds)
        self.export_slot(cl, hit)

    def export_slot(self, cl: _Clause, hit: bool) -> None:
        """What this clause adds to the export (export_mark: the paths, targets and formats it added) and the objects
        it names for it (export_names), kept per clause so each export line writes its own objects (add_exports)."""
        e = self.export
        mark = getattr(cl, "export_mark", None)
        if mark is None:
            return
        paths = list(range(mark[0], len(e.get("paths") or [])))
        targets = [t for t in e["targets"] if t not in mark[1]]
        formats = [f for f in e["formats"] if f not in mark[2]]
        if hit or paths or targets or formats:
            names, every = self.export_names(cl, bool(paths or targets or formats))
        elif e.get("slot_at") == cl.index - 1:          # ('export the crate, the key light and the camera': the
            names, every = self.export_names(cl, False, alone=True)       # list goes on in a clause of its own)
            if not names and not every:
                return
        else:
            return
        if names:                                       # (used: never 'did not use: only', or 'crate' when the
            cl.take_all(r"\b(?:only|just)\b")           # clause's object was read as the camera it names too)
            for n in names:
                cl.take_all(r"(?<![\w-])" + re.escape(n.lower()).replace("_", "[_ ]") +
                            r"(?:\s+(?:model|mesh|object|part|prop|light|lamp|camera))?(?![\w-])")
        e.setdefault("slots", []).append({"paths": paths, "targets": targets, "formats": formats, "names": names,
                                          "all": every})
        e["slot_at"] = cl.index

    # ('export it', 'export everything', 'export all of it', 'save the whole scene': every object, as export all)
    _EXPORT_ALL = (r"(?:it|them|this|that|these|those|everything|all(?:\s+of\s+(?:it|them))?|every\s+(?:object|part|"
                   r"thing)|the\s+(?:whole\s+|entire\s+|full\s+)?(?:scene|model|lot|thing|project|set))\b")

    def export_names(self, cl: _Clause, element: bool, alone: bool = False) -> Tuple[List[str], bool]:
        """The objects a clause's export names right after its verb (export, output, write, save), one or a list, before
        its file, its target or the clause's end ('export the crate', 'save the barrel as barrel.obj', 'export crate
        and barrel as props.glb' in two clauses; a light or a camera by its name or as 'the lights', 'the camera':
        'export the crate with the camera'); with no verb, at the clause's start when it adds a file, a target or a
        format (element: 'the barrel for blender'), or as the whole clause (alone: 'the camera' after an export's
        list). Never what a send, a download or 'save the barrel's color' says. -> (the names, every: it says every
        object: 'export it', 'everything as all.glb')."""
        def alt(names: Sequence[str]) -> str:
            return "|".join(re.escape(n.lower()).replace("_", "[_ ]") for n in sorted(names, key=len, reverse=True))
        geo = [n for n, k, _ in self.objects if k in GEOMETRY and len(n) > 1 and n.lower() not in FILLER]
        rig = [n for n, k, _ in self.objects if k in ("light", "camera") and len(n) > 1 and n.lower() not in FILLER]
        kinds = ([r"(?P<g>" + alt(geo) + r")(?:\s+(?:model|mesh|object|part|prop))?"] if geo else []) + \
            ([r"(?P<r>" + alt(rig) + r")(?:\s+(?:light|lamp|camera))?"] if rig else []) + \
            [r"(?P<k>cameras?|lights?|lighting|lamps?)"]
        one = r"(?:(?:the|my|this|that|our|its)\s+)?(?:" + "|".join(kinds) + r")(?![\w-]|\.\w|'\s*s\b)"
        plain = re.sub(r"\(\?P<\w+>", "(?:", one)       # (crate.glb is a file; the barrel's colour no part)
        many = plain + r"(?:\s*(?:,\s*(?:and\s+)?|\band\b|&|\bplus\b|\bwith\b|\bincluding\b|\balong\s+with\b)\s*" + \
            plain + r")*"
        end = r"(?:\s+only)?(?=\s*(?:$|[,;.!?]|\b(?:as|for|to|in|into|with|using|then|and|please)\b|" + \
            re.escape(PH_OPEN) + r"))"
        said = r"(?:(?P<all>" + self._EXPORT_ALL + r")|(?:(?:only|just)\s+)?(?P<names>" + many + r")" + end + r")"
        text = cl.orig.lower()
        lead = r"\s*(?:(?:and|plus|also|with|then|please|now)\s+)*"
        verb = r"\b(?:export|output|write|save)(?:\s+out)?\s+"
        if alone:
            m = re.fullmatch(lead + r"(?P<all>(?!))?(?P<names>" + many + r")\s*[.!?]?\s*", text)
        else:
            m = re.search(verb + said, text)
            if m is None and element:
                m = re.match(lead + said, text)
        if m is None:
            # a thing the scene has no part for ('export the box and the crate' with the box still to be added, 'the
            # red crate'): every object, as before, never the parts named beside it alone ("save the barrel's color"
            # names no thing to export: no word with 's)
            thing = r"(?:the|my|this|that|our|its|a|an|some)\s+[a-z][\w-]*\b(?!')"
            said_thing = re.fullmatch(lead + thing + r"(?:\s+[a-z][\w-]*)?\s*[.!?]?\s*", text) if alone else \
                re.search(verb + thing, text) or (re.match(lead + thing, text) if element else None)
            return [], bool(said_thing)
        if m.group("all"):
            return [], True
        by = {n.lower().replace("_", " "): n for n in geo + rig}
        names: List[str] = []
        for x in re.finditer(one, m.group("names")):
            got = x.groupdict()
            if got.get("g") or got.get("r"):
                names.append(by[(got.get("g") or got.get("r")).replace("_", " ")])
            else:                                        # ('the camera', 'the lights': each one the scene has)
                kind = "camera" if got["k"].startswith("camera") else "light"
                names += [n for n, k, _ in self.objects if k == kind]
        return list(dict.fromkeys(names)), False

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
        place = getattr(cl, "place", None)
        part = None
        if not m and place is not None:                # 'a nose sticking out of the front of the head': a cone
            m = cl.find(r"\b(" + "|".join(PART_SHAPES) + r")s?\b")    # ('two horns on top of the head': a horn)
            if not m or m.group(1) in {n.lower() for n, _, _ in self.objects}:
                return                                 # (a nose that is there already: the move rule's)
            part = m.group(1)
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
        shape = PART_SHAPES[part] if part else SHAPE_WORDS[word]
        cl.take(m)
        cl.take_all(r"\b(?:add|create|build|place|another|new|second|third|one more)\b")
        args: Dict[str, Any] = {"shape": shape}
        if part:
            args["name"] = part
        m = cl.find(r"\b(?:called|named|name it|with the name)\s+[\"']?([A-Za-z][\w.-]{0,47})[\"']?")
        if m and m.group(1).lower() not in FILLER:     # 'a cube called box': add cube box
            args["name"] = m.group(1)
            cl.take(m)
        elif place is not None and not part:           # 'an orange cone for a nose ...': the cone is the nose
            m = cl.find(r"\b(?:for|as)\s+(?:an?|the|its)\s+(" + "|".join(PART_SHAPES) + r")\b")
            if m and m.group(1) not in {n.lower() for n, _, _ in self.objects}:
                args["name"] = m.group(1)
                cl.take(m)
        if place is not None:                          # --onto the object, on that side, pointing out of it
            args["onto"], args["side"] = place
            cl.place = None
            cl.take_all(PLACE_WORDS + r"|\b(?:sticking|poking|coming|jutting)\s+out\b")
        c = self.colour_in(cl)
        if c:
            args["color"] = c
        m = cl.find(SIZE_LIST) if shape != "grid" else None          # ('a cube 2 by 1 by 0.5 m': --size 2,1,0.5)
        if m and not re.search(r"\b(?:at|to)\s*\(?\s*$", cl.low[:m.start()]):
            sizes, seps, units = _list_sizes(m)
            if units or any(s != "," for s in seps):
                args["size"] = tuple(sizes)
                cl.take(m)
        m = cl.find(r"(" + NUM + r")\s*" + _UNIT_RE + r"\s*(?:wide|across|big|tall|high|long|in size|diameter)?\b")
        if m and "size" not in args:
            args["size"] = _length(m.group(1), m.group(2))
            cl.take(m)
        m = cl.find(r"\bat\s+(" + _SNUM + r")\s*,\s*(" + _SNUM + r")\s*,\s*(" + _SNUM + r")")
        if m and "onto" not in args:
            args["at"] = tuple(num(m.group(i)) for i in (1, 2, 3))
            cl.take(m)
        if shape in STAND_UP_SHAPES and (cl.has(UPRIGHT_WORDS) or cl.has(HOLE_FACING)):
            args["upright"] = True                     # 'a torus standing upright with its hole facing the front'
            cl.take_all(UPRIGHT_WORDS + "|" + HOLE_FACING)
        self.add("add", cl, **args)

    def stand_up(self, cl: _Clause) -> None:
        """'a gold torus 0.3 m across, standing upright with its hole facing the front': the words after the torus
        stand the new one up (add --upright), never a turn after it; 'make the ring stand up with its hole facing the
        front' on a ring that is there turns its hole to the front (face <obj> z when it lies flat)."""
        upright, hole = cl.find(UPRIGHT_WORDS), cl.find(HOLE_FACING)
        if upright is None and hole is None:
            return
        last = self.req.intents[-1] if self.req.intents else None
        if getattr(cl, "target", None) is None and last is not None and last.op == "add" and \
                last.args.get("shape") in STAND_UP_SHAPES and self.about_the_shape(cl):
            last.args["upright"] = True
            cl.take_all(UPRIGHT_WORDS + "|" + HOLE_FACING)
            cl.take_all(r"\b(?:and|it|them|make|with|so|that|turn(?:ed)?|rotate[ds]?|set|put|place[ds]?|flip(?:ped)?|"
                        r"have|get|stand(?:s|ing)?|stood|be|is|should|now)\b")
            return
        if hole is not None and not (last is not None and last.op == "add" and getattr(cl, "target", None) is None):
            cl.take_all(UPRIGHT_WORDS + "|" + HOLE_FACING)        # (a ring that is there: its hole to the front)
            cl.take_all(r"\b(?:make|turn|rotate|set|put|get|stand|so|that|the)\b")
            self.add("face", cl, axis="auto", hole=True)

    def about_the_shape(self, cl: _Clause) -> bool:
        """Is a clause with an upright word about the shape the clause before it made ('add a torus, make it stand
        upright', 'standing on its edge in gold')? Not when it names something else: 'a light shining vertically down
        on it', 'a sun pointing vertically down', 'a vertical pole', 'a camera looking at it vertically' (the words
        are those rules')."""
        rest = re.sub(UPRIGHT_WORDS + "|" + HOLE_FACING, " ", cl.low)
        for _, sp in reversed(_colours_in(rest, {n.lower() for n, _, _ in self.objects})):
            rest = rest[:sp.start()] + " " * (sp.end() - sp.start()) + rest[sp.end():]
        ok = FILLER | set(MATERIAL_WORDS) | set(UNITS) | {
            "turn", "turned", "rotate", "rotated", "set", "put", "place", "placed", "flip", "flipped", "have", "stand",
            "stands", "standing", "stood", "up", "on", "edge", "edges", "hole", "holes", "be", "tall", "wide", "high",
            "across", "big", "size", "diameter", "around", "round", "about", "too", "instead", "please",
            # (where it stands: 'standing upright on the floor with its hole facing the front (-Y)')
            "floor", "ground", "middle", "centre", "center", "origin", "x", "y", "z", "front", "back", "left", "right",
            "facing", "faces", "forward", "forwards", "towards", "toward"}
        return not [w for w in re.findall(r"[a-z]+", rest) if w not in ok]

    def place_side(self, cl: _Clause) -> None:
        """Where a part goes on another object: 'put a cone on the front of the head', 'a nose sticking out of the
        front of the head', 'put the nose on top of the head' -> cl.place = (that object, side), for the shape rule
        (add ... --onto --side) or the move rule (move ... --onto --side). Only with a placing word (put, stick,
        attach, add, move ...) and something to place (a shape, a part like a nose, another object, or it); the
        words are taken here, so the object they name is the place, not the clause's object, and 'on the front of'
        is no pose. 'to the left of the table' (beside it) and 'from the top of the table' (where it comes from) are
        no place: with another object named they are taken too (cl.beside: clause() notes what to type)."""
        names = sorted({n for n, k, _ in self.objects if k in GEOMETRY and len(n) > 1}, key=len, reverse=True)
        if not names or not cl.has(PLACE_WORDS):
            return
        forms = {f: n for n in names for f in (n.lower(), n.lower().replace("_", " "))}
        alt = "|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True))
        # 'the top sphere': the object called top, the shape word only says what it is (no new sphere)
        noun = r"(?:\s+(?:" + _SHAPE_ALT + r"|one|part|piece|object|model|mesh|shape)(?:e?s)?)?(?![\w-])"
        of = r"(?:\s+(?:side|face|end))?\s+of\s+(?:the\s+|its\s+|this\s+|that\s+)?"

        def side_of(lead: str):
            return cl.find(lead + r"\s+(?:the\s+|its\s+)?(?P<side>" + "|".join(SIDES) + r")" + of + r"(?P<obj>" + alt +
                           r")" + noun)
        # on that side ('on the front of the head'), sticking out of it ('a nose sticking out of the front of the
        # head'), on top ('on top of', 'to the top of'), hung from it ('hang a lamp from the bottom of the shelf'), or
        # 'to the front of' for a part (a nose) or with an attaching word (attach, stick, glue). 'to/at the left of the
        # table' is beside it (no place this reads: the move command says where), 'from the top of the table' where
        # it comes from
        top = cl.find(r"\b(?:on\s*top|(?:on|onto|on to|to|at)\s+the\s+top)\s+of\s+(?:the\s+|its\s+)?(?P<obj>" + alt +
                      r")" + noun)
        if top is None:                                # 'move the nose onto the head': on top of it; "onto the head's
            sides = "|".join(SIDES)                    # front", 'onto the head at the front': on that side
            top = cl.find(r"\b(?:onto|on to)\s+(?:the\s+|its\s+)?(?P<obj>" + alt + r")" + noun + r"(?:'s\s+(?P<side>" +
                          sides + r")(?:\s+(?:side|face|end))?\b|\s*,?\s+(?:at|on|to)\s+(?:the\s+|its\s+)?(?P<side2>" +
                          sides + r")(?:\s+(?:side|face|end))?\b)?")
            if top is None:                            # ("put the nose on the head's left side")
                top = cl.find(r"\b(?:on|upon)\s+(?:the\s+)?(?P<obj>" + alt + r")'s\s+(?P<side>" + sides +
                              r")(?:\s+(?:side|face|end))?\b")
        on = side_of(r"\b(?:on|onto|on to)")
        out = side_of(r"\b(?:stick(?:s|ing)?|stuck|pok(?:e|es|ed|ing)|com(?:e|es|ing)|jut(?:s|ting)?|protrud(?:e|es|"
                      r"ing))\s+out\s+(?:of|from)")
        to = side_of(r"\b(?:to|at)")
        src = side_of(r"\b(?:away\s+)?(?:from|off(?:\s+of)?)")
        parts = r"\b(?:" + "|".join(PART_SHAPES) + r")s?\b"

        def rest_of(x) -> str:
            return cl.low[:x.start()] + " " + cl.low[x.end():]

        def others_in(x) -> List[str]:
            obj = forms[x.group("obj")]
            return [f for f, n in forms.items() if n != obj and re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(f),
                                                                           rest_of(x))]
        m = top or on or out
        if m is None and src is not None and src.group(0).startswith("from") and re.search(
                r"\b(?:hang(?:s|ing)?|hung|dangl(?:e|es|ing)|suspend(?:s|ed|ing)?)\b", cl.low[:src.start()]):
            m = src                                    # 'hang a sphere from the bottom of the table'
        if m is None and to is not None and (re.search(
                r"\b(?:attach(?:es|ed|ing)?|stick(?:s|ing)?|stuck|glue[sd]?|gluing|pin(?:s|ned)?|mount(?:s|ed|ing)?|"
                r"fasten(?:s|ed|ing)?|weld(?:s|ed|ing)?|bolt(?:s|ed|ing)?|tape[sd]?)\b", cl.low[:to.start()]) or
                re.search(parts, rest_of(to))):
            m = to                                     # 'add a nose to the front of the head', 'glue it to the back'
        # no place (beside it, where it comes from): with another object named those words go, so the clause is about
        # that one: 'move the lamp from the top of the table to the floor' grounds the lamp, off the table (came_from),
        # and for 'to the left of the table' clause() notes what to type (beside)
        for x in (src, to):
            if x is not None and x is not m and others_in(x) and (m is None or x.end() <= m.start() or
                                                                   x.start() >= m.end()):
                cl.take(x)
                if x is to:
                    cl.beside = (" ".join(x.group(0).split()), forms[x.group("obj")], SIDES[x.group("side")])
                else:
                    cl.came_from = forms[x.group("obj")]
        if m is None:
            return
        obj = forms[m.group("obj")]
        rest = rest_of(m)
        others = others_in(m)
        shapes = r"\b(?:" + _SHAPE_ALT + "|" + "|".join(PART_SHAPES) + r")e?s?\b"
        kind = re.search(r"\bthe (?:text|letters|lettering|title|logo|word)\b", rest) and \
            any(t and n != obj for n, _, t in self.objects)
        if not (others or kind or re.search(shapes, rest) or re.search(r"\b(?:it|them)\b", rest)):
            return                                     # ('put a red material on the front of the box': no part)
        side = m.groupdict().get("side") or m.groupdict().get("side2")
        cl.place = (obj, SIDES[side] if side else "top")
        cl.take(m)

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
        found = self.light_word(cl)
        if found is None:
            return
        word = found.group(2)
        n = {"two": 2, "three": 3, "four": 4}.get(found.group(1) or "", int(found.group(1)) if
                                                  (found.group(1) or "").isdigit() else 1)
        key = re.sub(r"[\s-]+", "", word)
        kind, name = LIGHT_KIND.get(key.rstrip("s") if key.rstrip("s") in LIGHT_KIND else key, ("point", None))
        cl.take(found)
        self.light_args(cl, kind, name, n)

    @staticmethod
    def light_word(cl: _Clause):
        """The words for one new light as light_one reads them ('a lamp', 'two spotlights', 'a soft box'), as a match
        (group 1 the count, group 2 the light's word), or None: never 'light blue' or 'a light wood finish' (a
        colour), 'make it light' (no lamp) or 'make the lights red' (lights that are there)."""
        for m in cl.finditer(r"\b(?:(two|three|four|[234])\s+)?" + LIGHT_NOUNS + r"\b"):
            word = m.group(2)
            nxt = re.match(r"[ \t-]+([a-z]+)", cl.low[m.end():])
            before = cl.low[:m.start()]
            if word == "light" and nxt and (("light" + nxt.group(1)) in COLOR_WORDS or nxt.group(1) in SHADE_NOUNS):
                continue                                    # 'light blue', 'a light wood finish', 'a light shade of'
            col = next((s for _, s in _colours_in(cl.low[m.end():]) if not cl.low[m.end():m.end() + s.start()].strip(
                " \t-")), None) if word == "light" and nxt else None
            if col is not None:                             # 'light' and a colour ('a light red ...'): a lamp only
                then = re.match(r"[ \t-]+([a-z]+)", cl.low[m.end() + col.end():])     # after add, put or place
                if (then and (then.group(1) in SHADE_NOUNS or re.fullmatch(LIGHT_NOUNS, then.group(1)))) or \
                        not re.search(r"\b(?:add|put|place|create|set up|hang|mount)\b", before):
                    continue                                # ('give it a light red colour', 'make it a light red')
            kind_said = word not in ("light", "lights")
            if not kind_said and not m.group(1) and not re.search(
                    r"\b(?:add|put|place|create|set up|with|plus|new|another|an?|one|single|some|extra|more)\s+"
                    r"(?:[\w#-]+\s+){0,2}$", before):
                continue                                    # 'make it light' is no lamp
            if re.search(r"\bthe\s+(?:\w+\s+)?$", before) and not re.search(r"\b(?:add|put|place|create)\b", before):
                continue                                    # 'make the lights red': lights that are there
            return m
        return None

    def light_args(self, cl: _Clause, kind: str, name: Optional[str], n: int) -> None:
        """light_one's light (n of them): its colour, side and power from the clause."""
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
            fl = re.match(r"\s+(?:the\s+|its\s+)?(?:floor|ground)\b", cl.low[m.end():]) if side == "above" else None
            if fl:                                      # ('a lamp 2 m above the floor': no part goes on the floor)
                cl.take(_Span(m.end() + fl.start(), m.end() + fl.end(), fl.group(0)))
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

    def texture_words(self, cl: _Clause) -> None:
        """'remove the texture', 'take the texture off', 'no textures': texture <obj> none (taken before the
        delete rule sees 'remove'; 'remove the texture seams' is neither: no take-off, no delete). 'keep its
        texture' (also read over the whole request in run(): 'keeping its size and its texture' is cut at 'and') is
        taken here, so it is no clause nobody understood, and kept for this clause's object (every object for
        'their textures'): finish() gives those colour lines --keep-texture. Of 'keep it under 5000 triangles with its
        textures' only 'keep' and 'with its textures' are taken: the words between are an edit the later rules read.
        A texture's size ('no textures over 1024 px', "reduce the crate's textures to 512 px") is no edit ask can make:
        its words and the verb that leads them go to the clauses no rule understood, so no rule reads their number as a
        size, a scale or a triangle count, nor the verb as a decimate or a scale. A texture taken off that names its
        size ("remove the crate's 4k textures") still comes off: the size only says which."""
        full = cl.low[:max(0, len(cl.low) - len(cl.full))] + cl.full      # (a carried 'move ' in front of both)
        says = texture_says(cl.low, full)                  # (read before a size takes its words)
        offs = [(a, b) for w, a, b, _ in says if w == "off"]
        for m in cl.finditer(TEXTURE_SIZE):                # (taking puts spaces in: the places stay)
            if any(m.start() < b and a < m.end() for a, b in offs):
                continue
            a = m.start()
            back = re.search(_TEX_SIZE_BACK, cl.low[:a])
            if back is not None:
                a = back.start()
            said = cl.orig[a:m.end()] if len(cl.orig) == len(cl.low) else cl.low[a:m.end()]
            self.req.unknown.append(self.restore(re.sub(r"\s+", " ", said)).strip())
            cl.take(_Span(a, m.end(), cl.low[a:m.end()]))
        for what, a, b, _ in says:
            seg = cl.low[a:b]
            k = re.match(_KEEP_VERB + r"\b", seg) if what == "keep" else None
            t = re.search(_KEEP_NP, seg) if k else None
            if k and t and t.start() > k.end() and not re.fullmatch(_KEEP_SAME, seg[k.end():t.start()]):
                cl.take(_Span(a, a + k.end(), seg[:k.end()]))     # ('keep it 2 m tall with its texture': the size
                cl.take(_Span(a + t.start(), b, seg[t.start():]))     # is the size rule's)
            else:
                cl.take(_Span(a, b, seg))
        if any(w == "off" for w, *_ in says):
            self.add("texture", cl, image="none")
            return
        if cl.index in self.keep_at or any(w == "keep" for w, *_ in says):
            several = self.keep_at.get(cl.index, False) or any(s for w, _, _, s in says if w == "keep")
            self.keep_for.append(None if several else cl.target if cl.target is not None else self.last_target)
            if re.fullmatch(r"\s*(?:(?:and|also|its|the|their)\s+)*" + _TEX + r"\s*", cl.low):
                cl.take_all(r"\S+")                         # '... keeping its size and its texture': 'its texture'
            cl.take(cl.find(r"\b" + _KEEP_VERB + r"\b" + _KEEP_SAME + r"$"))     # ('keeping its size': no change)

    def unrig_words(self, cl: _Clause) -> None:
        """'make it a static mesh', 'no skeleton', 'remove the rig', 'without its bones': unrig <obj> (its skeleton and
        animations go). Read over the whole request (run(): 'drop the animations and the skeleton' is cut at 'and'),
        taken before the delete rule sees 'remove' (a rig removed is no object deleted); one unrig an object (the
        pieces of one reading cut at 'and' are about the object one of them names: finish())."""
        if cl.index not in self.unrig_at:
            return
        cl.take_all(r"\b(?:turn|convert|change|bak(?:e|es|ed|ing))\b(?=[^,;]*\bstatic\b)|"
                    r"\b(?:into|to)\b(?=\s+(?:an?\s+|one\s+)?static\b)")
        for a, b in rig_says(cl.low, [n for n, _, _ in self.objects], [n for n, k, _ in self.objects if k == "mesh"]):
            cl.take(_Span(a, b, cl.low[a:b]))
        # ('drop the animations' and the skeleton; 'remove the hero's skeleton': no delete rule may read 'remove')
        cl.take_all(_RIG_VERB + r"\b|\b(?:" + _RIG_NOUN + r"|" + _ANIM_NOUN + r")\b")
        it = self.add("unrig", cl)
        self.unrig_of[id(it)] = self.unrig_at[cl.index]

    def cut_words(self, cl: _Clause) -> None:
        """A height cut off the model's bottom or top: 'cut off the bottom 3 cm', 'remove the top 10%', 'trim 3 cm
        from the bottom' -> cut <obj> bottom 0.03 (never a fit to 3 cm: the size rule would read the length). A base
        slab that is part of the mesh: 'remove the slab', 'cut the base off', 'without the base plate' -> clean <obj>
        --slab, only for a mesh that stands on one (self.slabs) and when no object has that name (then it is a
        delete); 'so only the robot is left' says what stays, never a delete of the robot."""
        amt = r"(" + NUM + r")\s*(?:" + _UNIT_RE + r"|(%|\s*percent\b))"
        verb = (r"\b(?:cut(?:ting)?|chop(?:ping)?|slic(?:e|ing)|trim(?:ming)?|shav(?:e|ing)|lop(?:ping)?|"
                r"remov(?:e|ing)|tak(?:e|ing)|saw(?:ing)?)(?:\s+(?:off|away))?\s+")
        m = cl.find(verb + r"(?:the\s+|its\s+)(bottom|top)(?:most)?\s+" + amt + r"(?:\s+(?:off|away))?")
        side = n = u = pct = None
        if m:
            side, n, u, pct = m.group(1), m.group(2), m.group(3), m.group(4)
        else:
            m = cl.find(verb + amt + r"\s+(?:off|from|of)\s+(?:the\s+|its\s+)(bottom|top)\b")
            if m:
                n, u, pct, side = m.group(1), m.group(2), m.group(3), m.group(4)
        if m is None and not cl.has(VERBS) and any(i.op == "cut" or (i.op == "clean" and i.args.get("slab"))
                                                  for i in self.req.intents):
            # a second height after 'and' or 'then' has no verb of its own: 'remove the bottom 3 cm and the top 5 cm',
            # 'cut 3 cm off the bottom and 5 cm off the top', 'remove the slab and the bottom 1 cm'
            m = cl.find(r"(?:\b(?:the|its)\s+)?\b(bottom|top)(?:most)?\s+" + amt +
                        r"(?!\s*(?:wide|tall|high|deep|long|thick|across|big)\b)(?:\s+(?:off|away))?")
            if m:
                side, n, u, pct = m.group(1), m.group(2), m.group(3), m.group(4)
            else:
                m = cl.find(amt + r"\s+(?:off|from|of)\s+(?:the\s+|its\s+)(bottom|top)\b")
                if m:
                    n, u, pct, side = m.group(1), m.group(2), m.group(3), m.group(4)
        if m:
            value = fmt(num(n)) + "%" if pct else fmt(_length(n, u))
            cl.take(m)
            cl.take_all(r"\b(?:off|of|it|from|the)\b")
            self.add("cut", cl, side=side, value=value)
            return
        noun = (r"(?P<noun>(?:base|floor|ground)\s+slab|slab|base\s*plate|floor\s+plate|ground\s+plate|plinth|pedestal|"
                r"platform|base)s?(?!\s+(?:colou?rs?|coat|layer|mesh|textures?|materials?|maps?|shape|model)\b)")
        adj = (r"(?:(?:thin|thick|flat|square|round|big|large|huge|wide|extra|ugly|generated|grey|gray|white|black)"
               r"\s+){0,3}")
        m = cl.find(r"\b(?:remov(?:e|ing)|delet(?:e|ing)|get(?:ting)? rid of|drop(?:ping)?|strip(?:ping)?|"
                    r"los(?:e|ing)|ditch(?:ing)?|discard(?:ing)?|(?:cut(?:ting)?|chop(?:ping)?|slic(?:e|ing)|"
                    r"saw(?:ing)?|tak(?:e|ing))\s+(?:off|away))\s+(?:the\s+|its\s+|that\s+|this\s+)?" + adj +
                    noun + r"\b(?:\s+(?:off|away))?|"
                    r"\b(?:cut(?:ting)?|chop(?:ping)?|saw(?:ing)?|tak(?:e|ing)|break(?:ing)?)\s+(?:the\s+|its\s+)?" +
                    adj + noun.replace("P<noun>", "P<noun2>") + r"\s+(?:off|away)\b|"
                    r"\bwithout\s+(?:the\s+|its\s+|a\s+)?" + adj + r"(?P<noun3>(?:base|floor|ground)\s+slab|slab|"
                    r"base\s*plate|floor\s+plate|plinth|pedestal)\b")
        if m is None:
            return
        word = (m.group("noun") or m.group("noun2") or m.group("noun3")).split()[-1]
        if {word, word + "s", word.replace(" ", "")} & {n.lower() for n, _, _ in self.objects}:
            return                                     # (an object called base: the delete rule's)
        who = getattr(cl, "target", None)
        cl.take(m)
        cl.take_all(r"\b(?:so\s+(?:that\s+)?|leaving\s+)?only\s+(?:the\s+|its\s+)?(?:[\w-]+\s+)?(?:is|are|stays?|"
                    r"remains?|left)(?:\s+(?:left|behind|there|over))?\b|\b(?:under|below|beneath)\s+(?:it|them)\b|"
                    r"\bfrom\s+(?:it|them|the\s+bottom)\b")
        if not self.slabs or (who is not None and who not in self.slabs and who != "all"):
            # no base slab there (no clean line that would fail): said, and the words taken, so the delete rule never
            # reads 'remove the slab from the box' as a delete of the box
            on = who if who not in (None, "all") else ", ".join(self.names_of(("mesh",))[:3]) or "the model"
            self.note(f"no base slab found on {on}: nothing to cut off")
            cl.take_all(r"\bfrom\b")
            return
        self.add("clean", cl, slab=True)

    def slab_said(self, cl: _Clause) -> None:
        """Words that describe the base slab a model stands on ('which put it on a big flat floor slab about 3 cm thick
        at the very bottom', 'it stands on a slab about 3 cm thick'): no edit, so never a plane for 'floor' or a fit to
        '3 cm thick'. Taking it off is cut_words' ('remove the slab': clean <obj> --slab); words that would change the
        slab itself ('make the slab red') are an edit ask cannot make: not understood."""
        m = cl.find(SLAB_NOUN)
        if m is None or cl.has(SLAB_OFF):
            return
        word = re.split(r"[\s-]+", m.group(0))[-1]
        if {word, word.rstrip("s"), word + "s"} & {n.lower() for n, _, _ in self.objects}:
            return                                     # (an object called slab: the other rules')
        # where something stands ('on a big flat floor slab about 3 cm thick at the very bottom'): those words only, so
        # 'add a cube on a pedestal' still adds the cube
        size = r"(?:" + NUM + r")\s*" + _UNIT_RE + r"(?:\s+(?:thick|tall|high|deep|wide|across|in\s+size))?"
        p = cl.find(r"\b(?:on|onto|upon|atop|with|under(?:neath)?|beneath|below|from|off|of)\s+(?:(?:a|an|the|its|this|"
                    r"that|one|some)\s+)?(?:" + size + r"\s+|[a-z][\w-]*\s+){0,4}?(?:" + _SLAB_NOUN + r")\b"
                    r"(?:\s*,?\s+(?:(?:about|around|roughly|approximately|some|nearly|almost|only|just)\s+)?" + size +
                    r")?(?:\s+(?:at|on)\s+(?:the\s+)?(?:very\s+)?(?:bottom|base))?")
        if p is not None:
            cl.take(p)
            return
        if cl.has(r"\b(?:make|paint|colou?r|scale|resize|rotate|turn|move|shift|add|give|change|stretch|fit|export|"
                  r"save|smooth|thicken|widen|shrink|grow)\b"):
            self.req.unknown.append(self.restore(cl.orig).strip())   # ('make the slab red': no edit ask can make)
        cl.take_all(r"\S+")                                         # ('there is a 3 cm slab under the robot')

    def glow_off_words(self, cl: _Clause) -> None:
        """'no glow', 'turn off the glow', "it shouldn't glow": the glow comes off (glowoff: text --no-glow for
        letters, material <obj> matte for a mesh), never 'material <obj> emissive' (taken before the look rule)."""
        said = glow_off_says(cl.low)
        if not said:
            return
        for a, b in said:
            cl.take(_Span(a, b, cl.low[a:b]))
        self.add("glowoff", cl)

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
        cols = self.colours(cl)
        shade = re.search(r"\b(light|dark)\s+(?:shade|tint|tone|hue)\s+of\s+(?:the\s+)?$",
                          cl.low[:cols[0][1].start()]) if cols else None
        c = self.colour_in(cl)
        if not c:
            return
        if shade and (shade.group(1) + c) in COLOR_WORDS:   # 'a light shade of blue': lightblue (a name the core knows)
            c = COLOR_WORDS[shade.group(1) + c]
            cl.take(shade)
        cl.take_all(r"\b(?:colou?r(?:ed)?|recolou?r|paint(?:ed)?|tint|turn|change)\b(?:\s+it)?(?:\s+to)?")
        self.add("color", cl, color=c)

    def decimate(self, cl: _Clause) -> None:
        verb = r"\b(?:decimate|reduce|simplify|optimi[sz]e|lighten|cut down|cut|lower|drop|trim|shrink)\b"
        # ('the rifle faces the wrong way: turn it half a turn' is no polygon count: 'faces' is the verb there; 'bring
        # the faces down to 5k' and 'faces up to 3000' count faces: a 'the' in front, or 'to <number>' after it)
        has_poly = bool(re.search(r"\b" + POLY + r"\b", re.sub(
            r"(?<!\bthe )(?<!\bits )(?<!\btheir )(?<!\bof )(?<!\bmany )(?<!\bfewer )(?<!\bless )(?<!\bmore )"
            r"\bfaces\s+(?=(?:the\s+|to\s+|towards?\s+)?(?:wrong|right|other|camera|front|back|forwards?|backwards?|"
            r"away|left|(?:up|down)(?!\s+to\s+(?:about\s+|around\s+)?(?:" + NUM + r"))|viewer|[+-]?\s?[xyz]\b))", " ",
            cl.low)))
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
                    r"to|by|keep|only|of|under|below|at most|max(?:imum)?|no more than)\b")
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
        place = getattr(cl, "place", None)
        if place is not None:                          # 'put the nose on the front of the head': --onto --side
            who = getattr(cl, "target", None)
            geo = [n for n, k, _ in self.objects if k in GEOMETRY and n != place[0]]
            texts = [n for n, _, t in self.objects if t and n != place[0]]
            said_it = re.search(r"\b(?:it|them)\b", cl.low) is not None
            last = next((i for i in reversed(self.req.intents) if i.op == "add"), None)
            if who is None and said_it and last is not None and not last.args.get("onto"):
                # 'add an orange cone and put it on the front of the head': it is the new cone, made there (no object
                # named since: 'it' would be that one)
                last.args["onto"], last.args["side"] = place
                last.args.pop("at", None)
                cl.place = None
                cl.take_all(PLACE_WORDS + r"|\b(?:sticking|poking|coming|jutting)\s+out\b|\b(?:it|them)\b")
                return
            if who == "text" and len(texts) == 1:     # 'put the text on the front of the wall'
                who = texts[0]
            if who is None and len(geo) == 1 and said_it and not re.search(
                    r"\b(?:" + _SHAPE_ALT + "|" + "|".join(PART_SHAPES) + r")e?s?\b", cl.low):
                who = geo[0]                           # 'put it on top of the crate': the only other object (never
            if who in {n for n, _, _ in self.objects} and who != place[0]:     # for 'two horns': no horn is there)
                self.add("move", cl, target=who, onto=place[0], side=place[1])
                cl.place = None
                cl.take_all(PLACE_WORDS + r"|\b(?:sticking|poking|coming|jutting)\s+out\b|\bit\b")
            return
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
            cl.take(m)
            if getattr(cl, "unsure", None) is not None:
                self.note(_both_note(cl.unsure))      # ('join both' with three objects: which two?)
                return
            it = self.add("join", cl, target="all")
            if getattr(cl, "also", None):             # ('make the crate and the barrel red, then join them')
                it.args["names"] = list(cl.also)
            elif getattr(cl, "target", None) in self.names_of(GEOMETRY):  # 'join the crate with the barrel': those
                forms = {f: n for n in self.names_of(GEOMETRY) if len(n) > 1 for f in (n.lower(), n.lower().replace(
                    "_", " "))}                       # (and the objects the clauses after it name: run())
                hits = sorted(((x, n) for f, n in forms.items()
                               for x in re.finditer(r"(?<![\w-])%s(?![\w'-])" % re.escape(f), cl.full)),
                              key=lambda h: (h[0].start(), h[1]))
                it.args["names"] = list(dict.fromkeys([n for _, n in hits] + [cl.target]))   # (in the order said)
                for x, _ in hits:
                    if cl.low[x.start():x.end()] == x.group(0):
                        cl.take(x)
            return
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
        carried = m is None and getattr(self, "prev_op", None) == "delete" and not cl.has(VERBS)
        others = getattr(self, "kept_objs", None) and re.search(r"\b(?:the\s+rest|(?:all\s+)?the\s+others|all\s+others|"
                                                               r"every(?:thing|\s+other)\b)", cl.orig.lower())
        if (m is not None or carried) and (self.mention_target_word(cl) or others):
            self.delete_words(cl, m)               # ('keep the rock, remove the rest': the tree and the bush)
            return
        if m is None and not cl.has(VERBS) and getattr(self, "kept_objs", None) and re.search(
                r"\b(?:delete|remove|get rid of|erase)\b", self.raw.lower()):
            off = max(0, len(cl.low) - len(cl.full))
            full = cl.low[:off] + cl.full          # (as said: mention took the name)
            said = [x for p in getattr(self, "kept_pats", []) for x in re.finditer(p, full)]
            if said and not [w for w in re.findall(r"[a-z][\w'-]*", re.sub(
                    "|".join(getattr(self, "kept_pats", [])), " ", cl.full)) if w not in FILLER]:
                for x in said:                     # ('only the rock should stay, delete the others': what stays)
                    cl.take(x)
                return
        m = cl.find(r"\b(?:unhide|show)\b")
        if m and self.mention_target_word(cl) and not cl.has(r"\b(?:sides|angles|views?|preview|render)\b"):
            cl.take(m); self.add("show", cl); return
        m = cl.find(r"\bhide\b")
        if m and self.mention_target_word(cl):
            cl.take(m); self.add("hide", cl); return

    def delete_words(self, cl: _Clause, verb) -> None:
        """The objects a delete names, in the order said: 'remove the bush', 'delete the rock and the tree' (after 'and'
        with no verb of its own: 'remove the tree and the bush', verb None), 'remove everything' (delete all). Never one
        the words keep anywhere in the request (kept_objects: 'so only the rock and the tree are left', 'but keep the
        rock'); 'remove everything except the rock' deletes every other object. Not after a 'not' ("don't remove the
        rock"), and never an object named after the delete's own ('remove the lamp from the table': the lamp)."""
        neg = _negation(cl.low, verb.start()) if verb is not None else None
        if neg is not None:
            cl.take(_Span(neg, verb.end(), cl.low[neg:verb.end()]))     # ("don't remove the rock": it stays)
            return
        forms = {f: n for n, _, _ in self.objects if len(n) > 1 and n.lower() not in FILLER
                 for f in (n.lower(), n.lower().replace("_", " "))}
        off = max(0, len(cl.low) - len(cl.full))
        full = cl.low[:off] + cl.full                      # (the clause as said: mention took its first name)
        start = verb.end() if verb is not None else off
        named: List[Tuple[str, int, int]] = []             # (object, start, end of its words)
        if forms:
            alt = "|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True))
            one = re.compile(r"\s*(?:,\s*(?:and\s+)?|\band\b\s*|&\s*|\bplus\s+|\bas well as\s+)?"
                             r"(?:(?:the|that|this|those|these|its|my|our|both|all\s+(?:of\s+)?the)\s+)?"
                             r"(?:(?!(?:from|off|on|of|in|into|onto|under|at|to|with|by|it|them|so|only|just|but|"
                             r"except)\b)[a-z]+\s+){0,2}?(" + alt + r")(?!['\w-])")
            pos = start
            while True:
                mm = one.match(full, pos)
                if mm is None:
                    break
                named.append((forms[mm.group(1)], mm.start() + len(mm.group(0)) - len(mm.group(0).lstrip()), mm.end()))
                pos = mm.end()
        # what stays, said here (also the pieces of one cut at 'and': 'so only the rock' | 'the tree are left')
        said = [(m.start(), m.end()) for p in getattr(self, "kept_pats", []) + getattr(self, "kept_edges", [])
                for m in re.finditer(p, full)]
        every = re.search(r"\b(?:everything(?:\s+else)?|every\s+(?:other\s+)?(?:object|thing|one)|all\s+(?:the\s+)?"
                          r"(?:other\s+)?objects|(?:all\s+)?the\s+others|all\s+others|the\s+rest|the\s+whole\s+scene|"
                          r"all)\b(?!\s+of\s+it\b)", full[start:]) if verb is not None else None
        if verb is None:                               # (no verb of its own: only names and what stays, 'the bush so
            rest = list(full)                          # only the rock is left'; 'the tree is fine' is no delete)
            for a, b in [(a, b) for _, a, b in named] + said:
                rest[a:b] = " " * (b - a)
            if [w for w in re.findall(r"[a-z][\w'-]*", "".join(rest)[off:]) if w not in FILLER]:
                return
        kept = set(getattr(self, "kept_objs", set()))
        gone = [n for n, _, _ in named]
        if every is not None and not gone:
            if re.search(r"\b(?:else|others?|other|rest)\b", every.group(0)):
                # 'make the rock red and delete everything else': the others than those the request names elsewhere
                low = self.raw.lower()
                kept |= {n for f, n in forms.items() if len(re.findall(r"(?<![\w-])%s(?!['\w-])" % re.escape(f), low)) >
                         len(re.findall(r"(?<![\w-])%s(?!['\w-])" % re.escape(f), full))}
                gone = [n for n, _, _ in self.objects if n not in kept] if kept else []
            else:
                gone = [n for n, _, _ in self.objects if n not in kept] if kept else ["all"]
        both = re.search(r"\b(?:both(?:\s+of\s+(?:them|these|those)|\s+(?:of\s+the\s+)?" + _BOTH_NOUNS +
                         r")?|them\s+both)\b(?!\s+[a-z]+s\b)", full[start:]) \
            if verb is not None and every is None and not gone else None
        if both is not None:                           # 'remove both of them': the two (mention: a list's or the
            unsure = getattr(cl, "unsure", None)       # scene's), each by name; with three or more, which two?
            if unsure is not None:
                cl.take(verb)
                cl.take(_Span(start + both.start(), start + both.end(), both.group(0)))
                self.note(_both_note(unsure))
                return
            gone = list(getattr(cl, "also", None) or self.names_of(GEOMETRY))
            every = both
        gone = [n for n in dict.fromkeys(gone) if n not in kept]
        if not gone and verb is not None:
            return                                     # ('remove the slab so only the box is left': nothing named goes)
        if verb is not None:
            cl.take(verb)
        for a, b in [(a, b) for _, a, b in named] + said:
            cl.take(_Span(a, b, full[a:b]))
        if every is not None:
            cl.take(_Span(start + every.start(), start + every.end(), every.group(0)))
        for n in gone:
            self.add("delete", cl, target=n)

    def kept_objects(self, low: str) -> set:
        """The objects the words say stay, read over the whole request (a delete is cut at 'and'): 'so only the rock
        and the tree are left', 'leaving only the rock', 'everything except the rock', 'but keep the rock', 'not the
        tree', 'the rock stays'. Keeps the patterns in self.kept_pats, so delete_words takes those words too."""
        forms = {f: n for n, _, _ in self.objects if len(n) > 1 and n.lower() not in FILLER
                 for f in (n.lower(), n.lower().replace("_", " "))}
        self.kept_pats: List[str] = []
        self.kept_edges: List[str] = []
        if not forms:
            return set()
        alt = "|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True))
        one = r"(?:(?:the|its|my|our|that|this|both)\s+)?(?:" + alt + r")(?!['\w-])"
        lst = one + r"(?:\s*(?:,\s*(?:and\s+)?|\band\s+|&\s*|\bplus\s+)" + one + r")*"
        self.kept_pats = [
            r"\b(?:so\s+(?:that\s+)?|leaving\s+|until\s+)?(?:only|just)\s+(" + lst + r")\s+(?:is|are|stays?|remains?|"
            r"survives?|left)(?:\s+(?:left|behind|there|over|standing))?\b",
            r"\b(?:leav(?:e|es|ing)|keep(?:s|ing)?)\s+(?:only|just)\s+(" + lst + r")",
            r"\b(?:except|excepting|apart from|other than|besides|aside from|save for|but(?:\s+not)?)\s+(?:for\s+)?(" +
            lst + r")",
            r"\b(?:(?:but|and)\s+)?(?:keep(?:s|ing)?|leav(?:e|es|ing)|spar(?:e|es|ing))\s+(" + lst + r")",
            r"(?<![\w-])(?:(?:only|just)\s+)?(" + lst + r")\s+(?:stays?|remains?|(?:should|must|can|will)\s+(?:stay|"
            r"remain)|(?:is|are)\s+(?:kept|staying))\b",
            r"\bnot\s+(" + lst + r")"]
        # the two pieces of one cut at 'and' ('so only the rock' | 'the tree are left'): delete_words takes them
        self.kept_edges = [r"\b(?:so\s+(?:that\s+)?|leaving\s+|until\s+)?(?:only|just)\s+(?:" + lst + r")\s*$",
                           r"^\s*(?:" + lst + r")\s+(?:is|are|stays?|remains?|survives?|left)(?:\s+(?:left|behind|"
                           r"there|over|standing))?\b"]
        kept = set()
        for p in self.kept_pats:
            for m in re.finditer(p, low):
                kept.update(forms[f] for f in re.findall(r"(?<![\w-])(" + alt + r")(?!['\w-])", m.group(1)))
        return kept

    def mention_target_word(self, cl: _Clause) -> bool:
        """delete/hide/show only act on a named object (never on 'it' by surprise), all or both."""
        names = [n.lower() for n, _, _ in self.objects]
        o = cl.orig.lower()
        return any(re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(n), o) for n in names) or \
            bool(re.search(r"\b(?:everything|all|both)\b", o))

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
        # ('a cone on the front of the head' is a place on another object, never a pose: no 'of' after it)
        face_down = re.search(r"\b(?:(?:lying|lies|lay|laid|fell|fallen|landed|came in|is)\s+)?on (?:its|his|her|"
                              r"their|the) (?:face|front|belly|stomach|nose)\b(?!\s+of\b)|\bface[\s-]?down\b",
                              self.raw.lower())
        m = cl.find(r"\b(?:stand(?:s)? (?:it )?up(?:right)?|upright|lying (?:down|on its back|flat)|lies (?:down|flat)|"
                    r"on its back)\b")
        if m is None and face_down and cl.has(r"\bon (?:its|his|her|their|the) (?:face|front|belly|stomach|nose)\b"
                                               r"(?!\s+of\b)|\bface[\s-]?down\b"):
            m = cl.find(r"\b(?:(?:lying|lies|lay|laid|fell|fallen|landed|came in|is)\s+)?on (?:its|his|her|their|the) "
                        r"(?:face|front|belly|stomach|nose)\b(?!\s+of\b)|\bface[\s-]?down\b")
        if m and not cl.has(r"\b(?:floor|ground)\b"):
            cl.take(m)
            cl.take_all(r"\b(?:came in|lying|lies|fell|fallen|landed|on (?:its|his|her|their|the) (?:face|front|belly|"
                        r"stomach|nose)(?!\s+of\b)|face[\s-]?down)\b")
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
        back = 1.0
        m = cl.find(r"\b(?:about|around|round|along)\s+(?:the\s+)?(?:axis\s+|vector\s+|direction\s+)?\(?\s*(" + _SNUM +
                    r")\s*,\s*(" + _SNUM + r")\s*,\s*(" + _SNUM + r")\s*\)?(?!\s*m\b)") if axis is None else None
        if m:                                          # 'around 1,0,0' with no axis named: the x axis, not a point
            v = [num(m.group(i)) for i in (1, 2, 3)]
            nz = [i for i in range(3) if abs(v[i]) > 1e-12]
            if len(nz) == 1 and abs(abs(v[nz[0]]) - 1.0) < 1e-9:
                axis, back = "xyz"[nz[0]], (1.0 if v[nz[0]] > 0 else -1.0)
                cl.take(m)
        pivot = self.pivot(cl)                         # 'about the origin': rotate --about origin
        if pivot is not None:
            cl.take(pivot[0])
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
        sign, way = 1.0, False                         # (way: a direction was said; left is the plain +1 too)
        if m:
            if m.group(1) in ("clockwise", "cw"):
                sign = -1.0
            way = True
            cl.take(m)
        m = cl.find(r"\b(?:to the\s+)?(left|right)\b")
        if m and axis in (None, "z"):
            sign = 1.0 if m.group(1) == "left" else -1.0
            way = True
            cl.take(m)
        other = getattr(cl, "target", None) is None and cl.has(
            r"\b(?:rotate[ds]?|rotating|turn(?:s|ed|ing)?|spin(?:s|ning)?|spun|tilt(?:s|ed)?|twist|roll|flip)\s+"
            r"(?:the\s+|my\s+|that\s+|this\s+|your\s+)?(?:cam(?:era)?s?|lights?|lamps?|suns?|spot[\s-]?lights?|"
            r"views?|viewport|background|screen)\b")       # ('turn the camera to the left', 'rotate the camera 90')
        switch = deg is None and axis is None and pivot is None and not side and cl.has(
            r"\bturn(?:s|ed|ing)?\s+(?:it\s+|them\s+)?(?:on|off|up|down)\b|\boff\b")   # ('turn off the light ...')
        if other or switch:
            return                                     # (no turn of the model)
        around = pivot is not None and pivot[0].group(0).startswith(("around", "round"))   # 'turn it around its grip'
        bare = pivot is not None and deg is None and axis is None and not side and not way  # (no angle: finish())
        said_deg = deg                                 # (an angle 'around' fills in is none said: one after it merges)
        if (cl.has(r"\baround\b") or around) and deg is None and axis is None and not side:
            deg = 180.0
        if deg is None and axis is None and not way and pivot is None and \
                not cl.has(r"\b(?:rotate|spin|tilt|twist|roll)\b"):
            return
        cl.take(verb)
        cl.take_all(r"\b(?:rotate|turn|spin|tilt|twist|roll|flip|it|by|around|about|degrees?)\b")
        args: Dict[str, Any] = {"about": pivot[1]} if pivot is not None else {}
        if bare:
            args["bare"] = True
        # what this turn says (finish(): a clause with no verb that only adds what the turn before it left open, its
        # direction, axis, pivot or angle, belongs to that turn: 'turn it half a turn, clockwise' is one turn)
        args["said"] = {"deg": said_deg, "dflt": 90.0 if deg is None else deg, "axis": axis,
                        "way": sign if way else None, "back": back,
                        "about": pivot[1] if pivot is not None else None,
                        "carried": getattr(cl, "carried", None) == "rotate"}
        who = None
        if getattr(cl, "about_obj", None) is not None and getattr(cl, "target", None) is None:
            rest = [n for n in self.names_of(GEOMETRY) if n != pivot[1]]
            who = rest[0] if len(rest) == 1 else None  # 'rotate it around the centre of the table': the other one
        self.add("rotate", cl, target=who, axis=axis or "z", degrees=back * sign * (90.0 if deg is None else deg),
                 **args)

    def pivot(self, cl: _Clause):
        """The point a turn goes around, when the words name one -> (the words, rotate's --about) or None: 'about the
        origin', 'around its pivot' and 'around its grip at the origin' -> origin (its own: the grip or base of an
        imported prop); 'about its centre' and 'in place' -> center (the middle of its box); 'about the world origin',
        'about zero' and 'around the centre of the scene' -> 0,0,0; 'about the point 1,2,0' -> 1,2,0; 'around the
        centre of the table' -> table (pivot_of: that object's centre). Never an axis ('around the x axis' is read
        before this); never its base or grip alone (where the turn goes then is rotate's own choice)."""
        if getattr(cl, "about_obj", None) is not None:
            return cl.about_obj
        m = cl.find(r"\b(?:about|around|round|through)\s+(?:the\s+)?(?:point\s+)?(?:at\s+)?\(?\s*(" + _SNUM +
                    r")\s*,\s*(" + _SNUM + r")\s*,\s*(" + _SNUM + r")\s*\)?(?:\s*m\b)?")
        if m:                                          # 'about the point 1,2,0': that world point
            return m, ",".join(fmt(num(m.group(i))) for i in (1, 2, 3))
        art = r"(?:(?:the|its|it's|their|his|her)\s+)?(?:own\s+)?"
        m = cl.find(r"\b(?:about|around|round)\s+(?:the\s+)?(?:world|scene)(?:'s)?\s+(?:origin|cent(?:er|re)|middle|"
                    r"zero)\b|\b(?:about|around|round)\s+(?:the\s+)?(?:origin|cent(?:er|re)|middle|zero)(?:\s+point)?"
                    r"\s+of\s+(?:the\s+)?(?:world|scene)\b|\b(?:about|around|round)\s+(?:the\s+)?(?:world(?:'s)?\s+)?"
                    r"zero\b|\b(?:about|around|round)\s+the\s+world\b(?!['\w-])")
        if m:                                          # (the world's origin or the scene's centre: never its own)
            return m, "0,0,0"
        m = cl.find(r"\bin[\s-]?place\b|\b(?:about|around|round)\s+itself\b")
        if m:                                          # 'turn it 90 degrees in place': about the centre of its box
            return m, "center"
        m = cl.find(r"\b(?:about|around|round)\s+" + art + r"(?:origin|pivot)(?:\s+point)?\b(?!\s+of\b)|"
                    r"\b(?:about|around|round)\s+(?:(?:the|its|their|his|her)\s+)?(?:[a-z-]+\s+){0,2}?(?:at|on|"
                    r"through)\s+(?:the\s+)?origin\b|\bthrough\s+(?:the\s+|its\s+)?origin\b")
        if m:
            return m, "origin"
        m = cl.find(r"\b(?:about|around|round)\s+" + art + r"(?:cent(?:er|re)|middle)(?:\s+point)?"
                    r"(?:\s+of\s+(?:(?:its|the)\s+(?:bounding\s+)?box|mass|gravity))?\b(?!\s+of\b)")
        if m:                                          # ('the centre of something else' is not its own)
            return m, "center"
        return None

    def pivot_of(self, cl: _Clause) -> None:
        """'rotate the lamp around the centre of the table': the turn goes around another object's centre (rotate
        --about table); read before the clause's object, so the table is the point and the lamp what turns."""
        if not cl.has(r"\b(?:rotate[ds]?|rotating|turn(?:s|ed|ing)?|spin(?:s|ning)?|spun|orbit(?:s|ing)?|swing|"
                      r"twist|roll)\b"):
            return
        forms = {f: n for n, k, _ in self.objects if k in GEOMETRY and len(n) > 1
                 for f in (n.lower(), n.lower().replace("_", " "))}
        if not forms:
            return
        alt = "|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True))
        m = cl.find(r"\b(?:about|around|round)\s+(?:the\s+)?(?:cent(?:er|re)|middle)(?:\s+point)?\s+of\s+"
                    r"(?:the\s+)?(?P<obj>" + alt + r")(?![\w-])")
        if m:
            cl.about_obj = (_Span(m.start(), m.end(), m.group(0)), forms[m.group("obj")])
            cl.take(m)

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
                    r"(?:to(?:wards?)?\s+)?(?:the\s+)?(left|right|back(?:wards?)?|away|front)\b|"
                    r"\b(?:turn|rotate|spin|point)\s+(?:its|the)\s+front\s+(?:to(?:wards?)?\s+|at\s+)?(?:the\s+)?"
                    r"(left|right|back(?:wards?)?|away)\b")
        if m:                                           # 'make it face left', 'turn its front to the left': that side
            way = m.group(1) or m.group(2)
            d = {"left": (-1.0, 0.0), "right": (1.0, 0.0), "front": (0.0, -1.0)}.get(way, (0.0, 1.0))
            cl.take(m)
            cl.take_all(verbs)
            if way == "front":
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
        if self.size_list(cl):
            return
        # a side named with its size ('2 m wide', 'height 50 cm'): a fit of that side; sides named one after another
        # ('2m wide 1m deep', '2 m wide, 1 m deep and 0.5 m tall') are one size line (tidy_sizes): fit after fit
        # scales in proportion, so only the last side would hold
        one = r"(" + NUM + r")\s*" + _UNIT_RE + r"\s*(?:in\s+)?(" + dimw + r")\b"
        two = r"\b(" + dimw + r")\s*(?:side)?\s*(?:of|to|=|:|is|at)?\s*(" + NUM + r")\s*" + _UNIT_RE + r"\b"
        m, form = cl.find(one), 1
        if m is None:
            m, form = cl.find(two), 2
        if m is not None:
            sep = r"\s*(?:,|\band\b|&|\bby\b|\bx\b|\bplus\b)?\s*"
            while m is not None:
                n, u, word = (m.group(1), m.group(2), m.group(3)) if form == 1 else (m.group(2), m.group(3),
                                                                                       m.group(1))
                self.add("fit", cl, size=_length(n, u), axis=dims[word], word=word)
                cl.take(m)
                nxt = re.compile(sep + "(?:" + one + ")").match(cl.low, m.end())
                m, form = (nxt, 1) if nxt else (re.compile(sep + "(?:" + two + ")").match(cl.low, m.end()), 2)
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
        if m and re.match(r"\s+(?:high\s+|up\s+|down\s+)?(?:above|over|below|beneath|under(?:neath)?|off|up\s+from|"
                          r"clear\s+of)\s+(?![\d.])(?!" + _SIZE_AFTER + r")|\s+from\s+(?:the\s+)?(?:floor|ground)\b",
                          cl.full[m.end() - max(0, len(cl.low) - len(cl.full)):]):
            m = None                                   # ('1 m above the table': a place, never a size; '2 m over its
            #                                            longest side' is one)
        if m and (re.search(r"\b(?:top|bottom)(?:most)?\s*$", cl.low[:m.start()]) or re.match(
                r"\s+(?:off|from|of)\s+(?:the\s+|its\s+)?(?:top|bottom)\b(?!\s+(?:up|down)\b)", cl.low[m.end():]) or
                re.match(r"\s+(?:to\s+the\s+)?(?:" + _DIRS + r")\b", cl.low[m.end():])):
            m = None                                   # ('the top 5 cm', '5 cm off the top': a height cut; '2 m up': a
            #                                            way to move, never a fit)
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
                    not cl.has(r"\b(?:move|raise|lift|lower|push|shift|slide|put|place)\b") and \
                    not _compared(cl, m):                  # ('raise it higher'; 'much bigger than the robot')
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

    def size_list(self, cl: _Clause) -> bool:
        """Sizes as a list: '2 by 1 by 0.5 m', '2x1x0.5 m', 'resize it to 2 x 1 x 0.5 m', 'size it 2,1,0.5' -> size
        <obj> 2,1,0.5 (width, depth, height); two ('2 by 1 m') -> size <obj> 2,1 (the size command reads two: width
        and height, or a flat object's two sides). A unit after the last counts for each. 'scale it 2,1,0.5' (no unit)
        scales by those. Never one number ('scale it 2x'), a picture's size ('a 1080x1080 render') or a grid's count.
        True when one was read."""
        m = cl.find(SIZE_LIST)
        if m is None or any(i.op in ("add", "text", "photo") for i in self.req.intents[getattr(cl, "start", 0):]) or \
                re.search(r"\b(?:render\w*|preview|picture|image|screenshot|snapshot|thumbnail|png|jpe?g|resolution|"
                          r"res|px|pixels?|views?|gif|video|textures?|grid|array|rows?|columns?|copies|times|percent|"
                          r"degrees?|add|create|new|bpm|bars?|move|position|put|place|shift|rotate|turn|spin|points?|"
                          r"splats?|light\w*|camera)\b|%", cl.full):
            return False                               # (a new shape's own size is the shape rule's)
        before = cl.low[:m.start()]
        sized = cl.has(r"\b(?:size[ds]?|resiz\w*|dimensions?|measur\w*|make|made|scale\s+(?:it\s+|them\s+)?to)\b")
        if re.search(r"\bat\s*\(?\s*$", before) or (re.search(r"\bto\s*\(?\s*$", before) and not sized):
            return False                               # ('at 1,2,0': a place)
        sizes, seps, units = _list_sizes(m)
        if len(sizes) == 2 and all(s == "," for s in seps) and re.match(r"\s*(?:in\s+)?(?:tall|high|wide|deep|long|"
                                                                         r"thick|across|height|width|depth|length)\b",
                                                                         cl.low[m.end():]):
            return False                               # ('make it 2, 1 m tall': one side named, the fit's)
        if cl.has(r"\bscale\b") and not cl.has(r"\bscale\s+(?:it\s+|them\s+)?to\b") and not units:
            if len(sizes) != 3:
                return False
            cl.take(m)                                 # 'scale it 2,1,0.5': by those
            cl.take_all(r"\b(?:scale|it|by|them)\b")
            self.add("scale", cl, factor=tuple(sizes))
            return True
        if all(s == "," for s in seps) and not units and not sized:
            return False                               # (three numbers alone may be a place)
        cl.take(m)
        cl.take_all(r"\b(?:make|resize|size|scale|set|fit|it|them|to|so|that|its|is|dimensions?|measuring|big|"
                    r"in size)\b")
        self.add("size", cl, values=sizes)
        return True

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
            if m and _compared(cl, m):
                m = None                               # ('50% wider than the robot' says what it is, asks no edit)
            if m:
                n, word = num(m.group(1)), m.group(3)
                dim = grow.get(word) or cut[word]
                if m.group(2) in ("%", "percent"):
                    f = 1 + n / 100.0 if word in grow else max(0.01, 1 - n / 100.0)
                else:
                    f = n if word in grow else 1.0 / max(n, 1e-9)
        if f is None:
            m = cl.find(r"\b(?:(a (?:bit|little)|slightly|much|a lot)\s+)?(" + "|".join(list(grow) + list(cut)) + r")\b")
            if m and _compared(cl, m):
                m = None                               # ('much wider than the robot': a slab described, no stretch)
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

    def height_of(self, cl: _Clause) -> None:
        """A height over the floor or over a part, which is a place, never a size: '1 m above the floor', '30 cm off
        the ground', 'with its bottom at 1 m', 'the rock bottom at z=1', 'its base is 50 cm above the floor', 'at a
        height of 2 m', '2 m above the table' (a part here), or its top's ('with its top at 1 m', 'whose upper surface
        is 0.75 m above the floor': said_of_top) -> cl.height = (metres, the part or None for the floor, the top's
        words or None), its words taken before the clause's object is read (a part called floor, or the table, is the
        place, never what moves). Not about a light or a camera (they have no bottom: the light and camera rules read
        them: 'a lamp 2 m above the product' is a light over it, never the product moved), nor about a cut ('cut the
        rock 1 m above the floor': where a cut goes, never a place: its height words are taken, with no line), nor a
        height of 0 (the floor itself: center_ground). Also 'at height 1 m', 'at 1 m height' and 'the bottom of the
        rock at 1 m' (the part's words stay the clause's object)."""
        cl.height = None
        forms = {f: n for n, k, _ in self.objects if k in GEOMETRY and len(n) > 1 and n.lower() not in FILLER
                 for f in (n.lower(), n.lower().replace("_", " "))}
        alt = "|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True))
        if self.lit_said(cl, alt):
            return
        cut = any(not re.search(r"\b(?:without|not|don'?t|never|no)\s+(?:\w+\s+)?$", cl.low[:m.start()])
                  for m in cl.finditer(r"\b(?:cut(?:s|ting)?|slic(?:e[sd]?|ing)|chop(?:s|ped|ping)?|trim(?:s|med|"
                                       r"ming)?|crop(?:s|ped|ping)?|saw|lop|shave|clip|remov(?:e[sd]?|ing)|"
                                       r"delet(?:e[sd]?|ing))\b"))   # ('without removing its texture': no cut)
        floor = r"(?:the\s+|its\s+)?(?:floor|ground)\b"
        up = r"(?:above|over|off(?:\s+of)?|up\s+(?:off|from)|from|clear\s+of)"
        tail = r"(?:\s+(?:high\s+|up\s+)?" + up + r"\s+" + floor + r")?"
        length = r"(" + NUM + r")\s*" + _UNIT_RE
        ends = (r"(?P<end>bottom|base|underside|lowest\s+point|top|upper\s+surface|top\s+surface|highest\s+point)")
        says = r"(?:(?:is|sits|rests|stays|should\s+be|must\s+be|ends\s+up|now|then)\s+)*"
        value = (r"(?P<to>(?:at|to|on)\s+(?:a\s+height\s+of\s+)?|=\s*)?(?P<z>z\s*=?\s*)?(?P<n>" + NUM + r")\s*(?P<u>" +
                 _UNIT_RE + r")?" + tail)

        def placed(m) -> bool:                 # ('the bottom 3 cm' is a height cut, never a place)
            return bool((m.group("u") or m.group("z")) and (m.group("to") or m.group("z") or
                                                            m.group(0).rstrip().endswith(("floor", "ground"))))
        got, top, part = None, None, None
        # its bottom (or top) at a height: 'with its bottom at 1 m', 'the bottom at z=1', 'its base is 50 cm above the
        # floor', 'its top at 1 m' (the words from 'bottom' on: the part named before it stays the clause's object)
        for m in cl.finditer(r"\b" + ends + r"\s+" + says + value):
            before = cl.low[:m.start()]
            owner = re.search(r"\b(?:its|the|their|his|her|whose)\s+$", before) or (
                alt and re.search(r"(?<![\w-])(?:" + alt + r")(?:'s)?\s+$", before))
            if owner and placed(m):
                got = (m, m.group("n"), m.group("u") or "m")
                if m.group("end").split()[0] in ("top", "upper", "highest"):
                    top = _Span(m.start(), m.end(), m.group(0))
                break
        if got is None:
            # 'put the bottom of the rock at 1 m', 'set the top of the shelf to 2 m': all its words but the part's
            for m in cl.finditer(r"\b(?:the|its|their)\s+" + ends + r"\s+of\s+(?:the\s+|its\s+|this\s+|that\s+|my\s+)?"
                                 r"(?P<part>[a-z][\w'-]*(?:\s+[a-z][\w'-]*){0,2}?)\s+" + says + value):
                if placed(m):
                    got = (m, m.group("n"), m.group("u") or "m")
                    part = m.span("part")
                    if m.group("end").split()[0] in ("top", "upper", "highest"):
                        top = _Span(m.start(), m.end(), m.group(0))
                    break
        if got is None:
            m = cl.find(length + r"\s+(?:high\s+|up\s+)?" + up + r"\s+" + floor +
                        r"|\bat\s+(?:a\s+)?height\s+(?:of\s+)?" + length + r"|\bat\s+(?:a\s+)?" + length +
                        r"\s+(?:of\s+)?height\b")
            if m is not None:
                got = (m, m.group(1) or m.group(3) or m.group(5), m.group(2) or m.group(4) or m.group(6))
                top = self.said_of_top(cl.low[:m.start()], alt)  # ('whose upper surface is 0.75 m above the floor')
        if got is not None:
            m, n, u = got
            h = _length(n, u)
            if h > 0:
                if not cut:                    # (a cut's height: its words taken, with no line)
                    cl.height = (h, None, top)
                    cl.height_said = True
                if part is not None:           # (the part's own words stay: mention reads them)
                    cl.take(_Span(m.start(), part[0], ""))
                    cl.take(_Span(part[1], m.end(), ""))
                else:
                    cl.take(m)
                if top is not None and top.start() < m.start():
                    cl.take(top)
            return
        if not forms:
            return
        m = cl.find(length + r"\s+(?:high\s+|up\s+)?(?:above|over)\s+(?:the\s+|its\s+)?(?P<obj>" + alt +
                    r")(?![\w-])")
        if m is not None and _length(m.group(1), m.group(2)) > 0:
            top = self.said_of_top(cl.low[:m.start()], alt)
            if not cut:
                cl.height = (_length(m.group(1), m.group(2)), forms[m.group("obj")], top)
                cl.height_said = True
            cl.take(m)
            if top is not None:
                cl.take(top)

    def lit_said(self, cl: _Clause, alt: str) -> bool:
        """The clause is about a light or a camera, which height_of leaves to the light and camera rules: a light's or
        a camera's name here, the words light, sun or camera, or a new light as light_one reads one ('a lamp', 'the
        bulb' after put or place, 'a soft box'); never such a word in a part's name here ('the lamp post' for
        lamp_post, a mesh called lamp)."""
        lit = [n.lower() for n, k, _ in self.objects if k in ("light", "camera")]
        if any(re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(f), cl.low) for n in lit
               for f in {n, n.replace("_", " ")}):
            return True
        parts = [x.span() for x in re.finditer(r"(?<![\w-])(?:" + alt + r")(?![\w-])", cl.low)] if alt else []

        def free(a: int, b: int) -> bool:
            return not any(p0 <= a and b <= p1 for p0, p1 in parts)

        def shade(x) -> bool:                  # ('the light blue box', 'a light wood shelf': a colour, no lamp)
            nxt = re.match(r"[ \t-]+([a-z]+)", cl.low[x.end():]) if x.group(0) == "light" else None
            return nxt is not None and (("light" + nxt.group(1)) in COLOR_WORDS or nxt.group(1) in SHADE_NOUNS)
        if any(free(*x.span()) and not shade(x)
               for x in cl.finditer(r"\b(?:lights?|spot\s?lights?|sun|cameras?|cam)\b")):
            return True
        m = self.light_word(cl)
        return m is not None and free(*m.span(2))

    @staticmethod
    def said_of_top(before: str, alt: str) -> Optional[_Span]:
        """The words before a height that say it is the top's ('whose upper surface is 0.75 m above the floor', 'with
        its top 1 m above the floor', "the rock's top should be 1 m above the floor") -> their span (lift puts the top
        there, never the bottom), else None. Only right after its, the, whose, their or a part's name: 'on top' is no
        such word, nor a part whose name ends in top ('the table top' for table_top)."""
        own = r"(?:" + alt + r")(?:'s)?\s+" if alt else ""
        lead = r"(?:(?:its|the|whose|their)\s+" + (r"(?:" + own + r")?|" + own if own else "") + r")"
        m = re.search(r"(?<![\w'-])" + lead + r"(top|upper|uppermost|highest)(?:\s+(?:surface|side|face|edge|point))?"
                      r"(?:\s+(?:is|sits|stays|should\s+be|must\s+be|ends\s+up|now|then|at|to|of\s+it))*\s*$",
                      before)
        return None if m is None else _Span(m.start(1), m.end(), before[m.start(1):m.end()])

    def lift(self, cl: _Clause) -> None:
        """The height height_of read: ground the part, then up by it (lift: ground <obj>, move <obj> 0,0,h; over a
        part: move <obj> --onto <part>, then up). The clause's part, the one before it ('it'), or a new shape this
        clause makes; when its words name a part the scene does not have ('put the rock 1 m above the floor' with no
        rock, or 'move the rock up, the bottom at 1 m'), no edit: cl.missing says so, as for any clause about a part
        that is not there."""
        got = getattr(cl, "height", None)
        if got is None:
            return
        cl.height = None
        h, onto, top = got
        made = any(i.op in ("add", "text") for i in self.req.intents[getattr(cl, "start", 0):])
        if getattr(cl, "target", None) is None and getattr(cl, "inherit", None) is None and not made:
            gone = self.absent_noun(cl) or self.prev_absent
            if gone:
                cl.missing = gone
                cl.take_all(_LIFT_VERBS + r"|\b(?:keep|have|get)\b")
                return
        if onto is not None and getattr(cl, "target", None) == onto:
            return                                     # (a part over itself: no place)
        args: Dict[str, Any] = {"height": h}
        if onto is not None:
            args["onto"] = onto
        if top is not None:                            # (its top at that height: up by the height less its own)
            args["top"] = True
        self.add("lift", cl, **args)
        cl.take_all(_LIFT_VERBS)

    def absent_noun(self, cl: _Clause) -> Optional[str]:
        """The noun a clause is about ('put the rock ...', 'move the rock up', 'the banner hangs across ...') when it
        plainly names a part the scene does not have: its words up to a verb or a preposition ('the rock sit', 'the
        rock until', 'the banner hangs across' -> rock, banner), a possessive's owner ("the rock's bottom" -> rock),
        never a part or side of it said after ('the shelf top' -> shelf). In a clause that gives a height (height_of)
        also after any verb or 'a' ('elevate the rock 1 m above the floor', 'put a shelf 1 m above the floor') and
        through 'the bottom of the shelf'. None when that noun is an object's name or part of one ('snowman' for
        snowman_bottom), a word for the model itself, a part of it, a shape (a 'ball' may be the sphere) or the
        request's file, or a noun said before for an object."""
        said = self.subject_of(cl)
        words: List[str] = list(said[0]) if said else []
        if not said:                                   # ('hang the lamp 2 m above the floor': verbs of a place too)
            m = re.match(r"\s*(?:hang|hangs|float|floats|hover|hovers|suspend|mount|position|hold|have)\s+(?:the|this|"
                         r"that|my|our|your|an?)\s+([a-z][\w-]*)", cl.full)      # ('hang a banner across the poles')
            off = max(0, len(cl.low) - len(cl.full))
            if m is not None and cl.low[off + m.start(1):off + m.end(1)] == m.group(1) and m.group(1) not in FILLER:
                words = [m.group(1)]
        if (not words or all(re.fullmatch(PLACE_PARTS, w) for w in words)) and getattr(cl, "height_said", False):
            words = self.height_subject(cl)            # ('elevate the rock ...', "the rock's bottom", 'a shelf')
        words = _noun_words(words)
        if not words:
            return None
        parts = {p for n, _, _ in self.objects for p in re.split(r"[\W_\d]+", n.lower()) if p}
        base = set(re.split(r"[\W_]+", self.base.lower()))
        if any(re.fullmatch(ASPECTS, w) or re.fullmatch(PLACE_PARTS, w) or w in parts or w in SHAPE_WORDS or
               w in _NOT_NOUNS or w in _ANY_PART for w in words) or set(words) & (self.used_nouns | base):
            return None
        return " ".join(words)

    @staticmethod
    def height_subject(cl: _Clause) -> List[str]:
        """For a clause that gives a height: the words no rule took after a the, this, that, my, our, your, a or an,
        whatever verb comes before it ('elevate the rock 1 m above the floor', 'put a shelf 1 m above the floor'),
        through a place part ('the bottom of the shelf at 1 m' -> shelf) and up to a possessive's owner ("the rock's
        bottom" -> rock); [] when there is none ('put it 1 m above the ground': its words are the height's)."""
        off = max(0, len(cl.low) - len(cl.full))           # (a verb carried in front of it)
        for art in re.finditer(r"\b(?:the|this|that|my|our|your|an?)\s+", cl.full):
            toks = [(t.group(0), cl.low[off + art.end() + t.start():off + art.end() + t.end()] != t.group(0))
                    for t in re.finditer(r"[a-z][\w'-]*|\S+", cl.full[art.end():])]
            if len(toks) > 2 and re.fullmatch(PLACE_PARTS, toks[0][0]) and toks[1][0] == "of":
                toks = toks[2:]                            # ('the bottom of the shelf')
                if toks and toks[0][0] in ("the", "this", "that", "my", "our", "your", "its"):
                    toks = toks[1:]
            out: List[str] = []
            for w, taken in toks[:3]:
                if taken:
                    break
                if w.endswith("'s"):                       # ("the rock's bottom": the rock)
                    out.append(w[:-2])
                    break
                if not re.fullmatch(r"[a-z][\w-]*", w) or w in FILLER:
                    break
                out.append(w)
            if out:
                return out
        return []

    def center_ground(self, cl: _Clause) -> None:
        m = cl.find(r"\bits\s+[a-z-]+\s+(?:is|sits|stays|lies|rests|remains)\s+(?:already\s+|right\s+|exactly\s+)?"
                    r"(?:at|on)\s+the\s+origin\b")
        if m and not re.search(r"\b(?:cent(?:er|re)(?:ed|d|s|ing)?|mov(?:e|es|ed|ing)|put(?:s|ting)?|plac(?:e|es|ed|"
                               r"ing)|position|set|bring|shift|translate|snap|make|ensure|get)\b", cl.low[:m.start()]):
            cl.take(m)                                 # 'its grip is at the origin': where it turns (a fact), no move
            return                                     # ('move it so its centre is at the origin' asks for one)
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
            cl.take(gnd)                               # ('from the top of the table to the floor': off it, --force)
            self.add("ground", cl, **({"force": True} if getattr(cl, "came_from", None) else {}))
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
        # 'make it matte, no glow': matte glows not; 'make 3d text HELLO in pink, no glow': the new letters glow not;
        # 'make it neon pink but not glowing': the look keeps its colour and glows not (matte pink), whichever way round
        makes = any(i.op == "add" or (i.op == "text" and not i.args.get("edit")) for i in self.req.intents)
        for g in [i for i in self.req.intents if i.op == "glowoff"]:
            lit = [i for i in self.req.intents if i.op == "material" and i.args.get("preset") in ("emissive", "neon")
                   and i.target == g.target]
            for i in lit:
                i.args["preset"] = "matte"
            glows = any(i.op == "material" and i.args.get("preset") in ("emissive", "neon") for i in self.req.intents)
            if lit or any(i.op == "material" and i.args.get("preset") not in ("emissive", "neon") and
                          i.target == g.target for i in self.req.intents) or (g.target is None and makes and not glows):
                self.req.intents.remove(g)
            elif glows:
                g.args["others_glow"] = True           # (another object is made to glow: the note names this one)
        self.tidy_textures()
        self.tidy_fixes()
        self.tidy_sizes()
        # 'drop the animations and the skeleton of the hero' is one reading cut at 'and': the piece that names no
        # object is about the hero too (never 'unrig all' beside it); 'no skeleton, no rig': one unrig an object
        unrigs = [i for i in self.req.intents if i.op == "unrig"]
        named = {self.unrig_of.get(id(i)) for i in unrigs if i.target is not None}
        seen = set()
        for i in unrigs:
            if i.target in seen or (i.target is None and self.unrig_of.get(id(i)) in named):
                self.req.intents.remove(i)
                continue
            seen.add(i.target)
        # an unrig runs before the other edits ('make it 2 m tall, 5k triangles, one static mesh': join, decimate, fit
        # and the rest see a static mesh), after the lines that make what it is about
        for u in [i for i in self.req.intents if i.op == "unrig"]:
            seq = sorted(self.req.intents, key=lambda i: (i.stage, i.order))       # (the run order: sorted below)
            k = j = seq.index(u)
            while j > 0 and seq[j - 1].stage == u.stage and seq[j - 1].op not in ("add", "text", "raw", "duplicate",
                                                                                   "unrig"):
                j -= 1
            if j < k:
                u.order = seq[j].order - 0.5
        # 'turn it half a turn ..., so turn it about the origin': a pivot named with no angle after a turn of the same
        # object says where that turn goes around (a face turns about its origin when that lies on it); no second turn
        for i in [i for i in self.req.intents if i.op == "rotate" and i.args.get("bare")]:
            k = self.req.intents.index(i)
            prev = [j for j in self.req.intents[:k]
                    if j.op in ("rotate", "face", "flip", "aim") and j.target == i.target]
            if prev:
                if prev[-1].op == "rotate":
                    prev[-1].args.setdefault("about", i.args["about"])
                    if prev[-1].args.get("said"):
                        prev[-1].args["said"]["about"] = prev[-1].args["about"]
                self.drop([i])
        # 'turn it half a turn, clockwise', 'rotate it 90 degrees, around the x axis': a clause with no verb that adds
        # only what the turn before it left open (its direction, axis, pivot or angle) is that turn, not a second one;
        # one that says again what the turn said is its own ('rotate 90 on z and 45 on x', '90 degrees, then 45')
        for i in [i for i in self.req.intents if i.op == "rotate" and (i.args.get("said") or {}).get("carried")]:
            k = next(n for n, x in enumerate(self.req.intents) if x is i)
            prev = [j for j in self.req.intents[:k]
                    if j.op in ("rotate", "face", "flip", "aim") and j.target == i.target]
            if not prev or prev[-1].op != "rotate" or not prev[-1].args.get("said"):
                continue
            a, b = prev[-1].args["said"], i.args["said"]
            if any(a[x] is not None and b[x] is not None for x in ("deg", "axis", "way", "about")):
                continue
            said = {x: a[x] if a[x] is not None else b[x] for x in ("deg", "axis", "way", "about")}
            said["back"] = a["back"] if a["axis"] is not None else b["back"]
            said["carried"], said["dflt"] = a["carried"], a["dflt"]       # ('turn it around ...': half a turn)
            prev[-1].args.update(said=said, axis=said["axis"] or "z", degrees=said["back"] * (said["way"] or 1.0) * (
                said["dflt"] if said["deg"] is None else said["deg"]))
            if said["about"] is not None:
                prev[-1].args["about"] = said["about"]
            self.drop([i])
        for i in self.req.intents:
            if i.op == "rotate":
                i.args.pop("said", None)
        # a height above the floor is where a part ends up: it runs after the request's size changes and turns (a fit,
        # scale or turn keeps the centre, so it would move the bottom the height set), planned on the size they leave
        # ('make the crate 0.5 m tall with its top at 2 m': fit, then ground and up by 1.5)
        for i in [i for i in self.req.intents if i.op == "lift"]:
            later = [j.order for j in self.req.intents
                     if j.op in LIFT_AFTER and j.stage == i.stage and j.order > i.order]
            if later:
                i.order = max(later) + 0.5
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

    def tidy_textures(self) -> None:
        """'keep its texture': the colour lines of the object it was said about keep it (--keep-texture: the
        colour tints it), and every colour line when it named no object or several ('keep their textures'); a look
        alone keeps a texture by itself. 'no textures' beside a colour for the same object: the colour line takes
        the texture off already."""
        ints = self.req.intents

        def replaces(i: Intent) -> bool:                 # (a look alone keeps the texture; gold and chrome do not)
            return i.op in ("color", "gradient") or (i.op == "material" and (
                bool(i.args.get("color")) or i.args.get("preset") in ("gold", "chrome")))
        for i in ints:
            if i.op in ("material", "color") and replaces(i) and any(
                    k is None or i.target in (None, "all", k) for k in self.keep_for):
                i.args["keep_texture"] = True
            elif i.op == "raw" and self.keep_for:        # 'material crate glossy red, keep the texture': the line as
                obj = _raw_colour_line(i.args["line"])   # typed, given --keep-texture
                if obj is not None and any(k is None or obj in ("all", k) for k in self.keep_for):
                    i.args["line"] += " --keep-texture"
        for t in [i for i in ints if i.op == "texture" and i.args.get("image") == "none"]:
            if any(replaces(i) and not i.args.get("keep_texture") and i.target == t.target for i in ints):
                ints.remove(t)

    def tidy_sizes(self) -> None:
        """Sides named one after another for the same object ('2 m wide, 1 m deep and 0.5 m tall', '2 m long and 30 cm
        wide'): one size line that sets them together, the sides not named kept (size box 2,-,0.5). A fit alone scales
        in proportion, so fit after fit kept only the last side. A colour or a look between them changes no size;
        anything else does (a turn: which side is wide changes), and a side named twice is two sizes."""
        ints = self.req.intents
        runs: List[List[Intent]] = []
        cur: List[Intent] = []
        for it in ints:
            side = _SIDE_WORDS.get(it.args.get("word")) if it.op == "fit" else None
            if side is not None:
                if cur and (it.target != cur[0].target or it.stage != cur[0].stage or
                            side in {_SIDE_WORDS[f.args["word"]] for f in cur}):
                    runs.append(cur)
                    cur = []
                cur.append(it)
            elif it.op not in ("color", "material", "gradient", "texture", "world", "light", "lights", "camera",
                               "cammove", "info"):
                if cur:
                    runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        for run in runs:
            sides = [_SIDE_WORDS[f.args["word"]] for f in run]
            if len(run) < 2 or {"length", "x", "y"} <= set(sides):
                continue                               # (a length with a width and a depth: no side left for it)
            first = run[0]
            first.op, first.args = "size", {"sides": {s: f.args["size"] for s, f in zip(sides, run)}}
            for f in run[1:]:
                ints.remove(f)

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
                if (i.op in ("clean", "merge", "fill-holes") and not i.args.get("slab")) or (
                        i.op == "normals" and i.args.get("mode") == "recalc"):        # (a slab is no repair step)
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
            if e.get("with_kinds") and not _makes_scene(self.req):
                extra["with_kinds"] = sorted(e["with_kinds"])     # ('with the lights': a named export adds those)
        made = []
        n = 0
        for t in targets:
            for f in formats:
                args = dict({"dest": t, "format": f, "draco": e["draco"]}, **extra)
                if n < len(paths):
                    args["path"] = paths[n]
                made.append((self.add("export", None, stage=2, **args), n if n < len(paths) else None, t, f))
                n += 1
        for i, p in enumerate(paths[n:], n):
            made.append((self.add("export", None, stage=2, dest=None, format=None, draco=e["draco"], path=p,
                                  **extra), i, None, None))
        if not want:                                     # ('export the crate and the barrel': those, not all)
            self.export_objects(made)

    def export_objects(self, made) -> None:
        """Each export line's objects: the ones named in the clause that gave it its file, target or format (slots from
        export_slot; a clause that names objects and adds none of these goes with the next one that does, else the
        last: 'export the crate and the barrel as props.glb'). None (every object) when a clause says it or everything,
        when its things came from different clauses, or when the names are every object. made: [(the intent, its path's
        index or None, its target, its format)]."""
        slots: List[Dict[str, Any]] = []
        names: List[str] = []
        every = False
        for s in self.export.get("slots") or []:         # (a clause with names only goes with the next one)
            names, every = names + s["names"], every or s["all"]
            if s["paths"] or s["targets"] or s["formats"]:
                slots.append(dict(s, names=names, all=every))
                names, every = [], False
        if names or every:
            if slots:
                slots[-1] = dict(slots[-1], names=slots[-1]["names"] + names, all=slots[-1]["all"] or every)
            else:
                slots.append({"paths": [], "targets": [], "formats": [], "names": names, "all": every})
        geo = set(self.names_of(GEOMETRY))
        for it, p, t, f in made:
            src = {i for i, s in enumerate(slots) if (p is not None and p in s["paths"]) or
                   (t is not None and t in s["targets"]) or (f is not None and f in s["formats"])}
            if not src and len(made) == 1 and len(slots) == 1:
                src = {0}                                # ('export the crate and the barrel': one line, one list)
            if len(src) != 1:
                continue
            s = slots[src.pop()]
            objs = list(dict.fromkeys(s["names"]))
            parts = [n for n in objs if n in geo]        # (a light or a camera alone: every object, as before)
            if parts and not s["all"] and set(parts) != geo:
                it.args["objs"] = objs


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


def _raw_colour_line(line: str) -> Optional[str]:
    """The object of a command line that puts a colour on it (color, or material with a colour, gold or chrome) and
    keeps no texture yet: a typed line a 'keep its texture' is about. None for any other line."""
    try:
        toks = shlex.split(str(line))
    except ValueError:
        toks = str(line).split()
    if len(toks) < 3 or any(t.lower() in ("--keep-texture", "--keep_texture", "keep-texture") for t in toks):
        return None
    cmd, rest = toks[0].lower(), [t.lower() for t in toks[2:]]
    if cmd in ("color", "colour", "paint", "recolor"):
        return toks[1]
    if cmd in ("material", "mat", "look", "shader") and ("--color" in rest or any(
            t in ("gold", "chrome") or t.replace(" ", "") in COLOR_WORDS or
            re.fullmatch(r"#?[0-9a-f]{6}|#[0-9a-f]{3}", t) for t in rest if not t.startswith("--"))):
        return toks[1]
    return None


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
        if a.get("onto"):                  # on that object's side, pointing out of it (top: the default)
            parts += ["--onto", quote(a["onto"])]
            if a.get("side") not in (None, "top"):
                parts += ["--side", a["side"]]
        if "size" in a:                    # (a list: width, depth, height)
            s = a["size"]
            parts += ["--size", ",".join(fmt(v) for v in s) if isinstance(s, (tuple, list)) else fmt(s)]
        if "at" in a:
            parts += ["--at", ",".join(fmt(v) for v in a["at"])]
        if a.get("upright"):               # (a torus or disc stood up, its hole facing the front)
            parts.append("--upright")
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
        names = [n for n in dict.fromkeys(a.get("names") or []) if n in view.names(GEOMETRY)]
        if len(names) > 1:                 # ('join the crate and the barrel': those two, never all)
            return [Line("join " + quote(",".join(names)))]
        return [Line("join all")] if len(view.names(GEOMETRY)) > 1 else []
    if op in ("light", "camera", "cammove", "camexport", "views", "shrink"):
        return _scene_lines(it, view)
    if op == "lift":                       # a height over the floor or a part: a place, never a size
        return _lift_lines(it, view)
    if op in ("fix", "flip", "aim", "stretch"):
        return _turn_lines(it, view)
    if op == "size" and len(a.get("values") or ()) == 2:
        # 'make the table 2 by 1 m': its two long sides, the thin one kept (a sign standing up: width and height), or
        # its footprint with the height kept when no side is thin (never the size command's 'a width and a height')
        names = resolve(it.target, view, GEOMETRY)
        if not names:
            raise WordsError("no object in the scene for size. open a file or add one first")
        out = []
        for n in names:
            d = view.size_of(view.names(GEOMETRY) if n == "all" else [n])
            keep = 2
            if d is not None:
                order = sorted(range(3), key=lambda i: d[i])
                keep = order[0] if d[order[0]] < 0.25 * d[order[1]] else 2
            two = iter(a["values"])
            out.append(Line(f"size {n} " + ",".join("-" if i == keep else fmt(next(two)) for i in range(3))))
        return out
    if op == "glowoff":                    # 'no glow': letters lose it (text --no-glow keeps their colour), a mesh
        names = resolve(it.target, view, ("mesh",))           # gets a look that does not glow
        if names == ["all"]:
            names = view.names(("mesh",))
        texts = {n for n, _, t in view.objects if t}
        # only meshes that glow, or one made in this request; never a light or a camera (no look: glow_off_note)
        return [Line(f"text --name {n} --no-glow" if n in texts else f"material {n} matte") for n in names
                if n in view.glowing or (view.kind_of(n) == "mesh" and n not in view.tris)]
    if op == "face" and a.get("hole"):     # 'its hole facing the front': a ring lying flat turns its hole (+z) there
        names = resolve(it.target, view, GEOMETRY)
        if not names:
            raise WordsError("no object in the scene for face. open a file or add one first")
        out = []
        for n in names:
            d = view.size_of(view.names(GEOMETRY) if n == "all" else [n])
            out.append(Line(f"face {n} z" if d is not None and d[2] < 0.5 * min(d[0], d[1]) else f"face {n}"))
        return out
    kinds = {"decimate": GEOMETRY, "downsample": ("points", "splats"), "denoise": ("points", "splats"),
             "pointsize": ("points", "splats"), "points-to-mesh": ("points", "splats"),
             "to-points": ("splats", "mesh"), "lowpoly": ("mesh",), "color": GEOMETRY, "gradient": GEOMETRY,
             "material": ("mesh",), "smooth": ("mesh",), "subdivide": ("mesh",), "fill-holes": ("mesh",),
             "clean": ("mesh",), "merge": ("mesh",), "mirror": ("mesh",), "solidify": ("mesh",),
             "normals": ("mesh",), "noise": ("mesh",), "separate": ("mesh",), "texture": ("mesh",),
             "unrig": ("mesh",), "cut": ("mesh",)}.get(op, GEOMETRY)
    if op == "decimate" and a.get("poly") and view.names(("mesh",)) and it.target not in ("points", "splats"):
        kinds = ("mesh",)     # '20k triangles' after a photo is the mesh's, not the points' or the splats'
    names = resolve(it.target, view, kinds)
    rigged = [n for n in view.rigged if n in view.names(("mesh",))] if op == "unrig" else []
    if rigged and it.target is None:       # 'make it a static mesh': the meshes with a skeleton (unrig all: those)
        names = rigged if len(rigged) == 1 else ["all"]
    elif op == "unrig" and it.target is None and names and all(n in view.tris for n in names if n != "all"):
        return []                          # (no mesh keeps a skeleton: static already, nothing to unrig)
    if op == "clean" and a.get("slab") and it.target is None and view.slabs:
        names = [n for n in view.slabs if n in view.names(("mesh",))] or names     # (the meshes on a slab)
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


def _lift_lines(it: Intent, view: View) -> List[Line]:
    """'put the rock 1 m above the floor': its bottom on the floor, then up by the height (ground rock; move rock
    0,0,1; ground --force for a part another holds: ground alone leaves it on that part); over a part ('2 m above the
    table'): stood on its top, then up (move rock --onto table; move rock 0,0,2). Its top there ('whose upper surface
    is 0.75 m above the floor'): up by the height less its own (View.height; no line when that is not known). When
    'all' is meant, everything but the floor itself (View.floors: a floor plane is never lifted with the rest) and the
    part it goes over, as one list."""
    a = it.args
    onto = a.get("onto")
    names = resolve(it.target, view, GEOMETRY)
    floors = set(view.floors()) if names == ["all"] or (it.target is None and len(names) > 1) else set()
    if names == ["all"]:                   # (never the floor itself, nor the part it goes over: one list of the rest)
        geo = view.names(GEOMETRY)
        rest = [n for n in geo if n != onto and n not in floors]
        if not rest and floors and onto is None:
            raise WordsError(f"only the floor is here ({', '.join(n for n in geo if n in floors)}): add or open what "
                             f"goes above it first")
        if onto is not None or len(rest) < len(geo):
            names = [",".join(rest)] if rest else []
    elif floors:                           # ('put them 1 m above the floor' after 'add a floor plane and a ball')
        names = [n for n in names if n not in floors] or names
    names = [n for n in names if n != onto]
    if not names:
        raise WordsError("no object in the scene to put there. open a file or add one first")
    out = []
    for n in names:
        up = float(a["height"])
        if a.get("top"):                   # (its top there: up by the height less its own)
            tall = view.height(view.names(GEOMETRY) if n == "all" else n.split(","))
            if tall is None:
                raise WordsError(f"no height known for {n} yet: say its bottom's height, like: put the {n} with its "
                                 f"bottom at 1 m")
            up -= tall
        if onto is not None:
            out.append(Line(f"move {quote(n)} --onto {quote(onto)}"))
        else:
            out.append(Line(f"ground {quote(n)}" + (" --force" if n != "all" and view.held(n) else "")))
        if abs(up) > 1e-9:
            out.append(Line(f"move {quote(n)} 0,0,{fmt(up)}"))
    return out


def glow_off_note(it: Intent, view: View) -> str:
    """What ask says for a glow taken off that gives no line: a light or a camera has no look to glow ('turn off the
    glow of the lamp': its power dims it), an object that does not glow has none to lose; 'nothing here glows' only
    when nothing does and the request makes nothing glow."""
    names = resolve(it.target, view, ("mesh",)) if it.target not in (None, "all") else []
    for n in names:
        kind = view.kind_of(n)
        if kind in ("light", "camera"):
            return f"{n} is a {kind}, not a glowing mesh: no glow to turn off"
    names = [n for n in names if n != "all"]
    if names and (view.glowing or it.args.get("others_glow")):
        return f"{', '.join(names[:3])} {'does' if len(names) == 1 else 'do'} not glow: no glow to turn off"
    return "nothing glows yet: no glow to turn off" if it.args.get("others_glow") else \
        "nothing here glows: no glow to turn off"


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
    if op == "size":                       # sides named (- keeps a side), or a list: 2,1,0.5
        if a.get("values"):
            return f"size {obj} " + ",".join(fmt(v) for v in a["values"])
        s = a["sides"]
        if "length" in s:                  # (the size command finds which level side is the long one)
            return f"size {obj} length {fmt(s['length'])}" + "".join(
                f" {w} {fmt(s[k])}" for k, w in (("x", "width"), ("y", "depth"), ("z", "height")) if k in s)
        return f"size {obj} " + ",".join(fmt(s[k]) if k in s else "-" for k in ("x", "y", "z"))
    if op == "scale":
        f = a["factor"]
        return f"scale {obj} " + (",".join(fmt(v) for v in f) if isinstance(f, (tuple, list)) else fmt(f))
    if op == "rotate":                     # (--about: the point named, 'about the origin')
        return f"rotate {obj} {a['axis']} {fmt(a['degrees'], 2)}" + (f" --about {quote(a['about'])}" if a.get("about")
                                                                    else "")
    if op == "face":
        return f"face {obj}" + ("" if a.get("axis", "auto") == "auto" else f" {a['axis']}")
    if op == "upaxis":
        return f"upaxis {obj} {a['axis']}"
    keep = " --keep-texture" if a.get("keep_texture") else ""      # ('keep its texture': the colour tints it)
    if op == "color":
        return f"color {obj} {quote(a['color'])}{keep}"
    if op == "material":
        return f"material {obj} {a['preset']}" + (f" {quote(a['color'])}" if a.get("color") else "") + keep
    if op == "texture":
        return f"texture {obj} {quote(a.get('image') or 'none')}"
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
        return f"ground {obj}" + (" --force" if a.get("force") else "")
    if op == "move":
        if a.get("onto"):
            return f"move {obj} --onto {quote(a['onto'])}" + (f" --side {a['side']}" if a.get("side") not in
                                                               (None, "top") else "")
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
    if op == "cut":                        # ('cut off the bottom 3 cm': metres in from its bottom, or a share: 10%)
        return f"cut {obj} {a['side']} {a['value']}"
    if op == "clean" and a.get("slab"):
        return f"clean {obj} --slab"
    if op in ("fill-holes", "clean", "merge", "separate", "points-to-mesh", "to-points", "delete", "hide", "show",
              "unrig"):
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
    named = [n for n in (a.get("objs") or []) if n in view.names(GEOMETRY)]
    if named and set(named) != set(view.names(GEOMETRY)):
        focus = named                          # ('export the crate and the barrel': those two, one line for both)
    if not focus:
        raise WordsError("nothing to export: open a file or make something first")
    if focus == ["all"]:
        objs = view.names(GEOMETRY)
    else:
        objs = focus
    several = None                             # (export's own list: crate,barrel; with the lights asked: crate,key)
    if focus is named:
        scene_too = [] if target == "mixxer" else \
            [n for n in (a.get("objs") or []) if n in view.names(("light", "camera"))] + \
            (view.names(tuple(a.get("with_kinds") or ("light", "camera"))) if a.get("with_scene") else [])
        scene_too = [n for n in dict.fromkeys(scene_too) if n not in named]
        if len(named) + len(scene_too) > 1:
            several = ",".join(list(named) + scene_too)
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
        sel = "" if focus == ["all"] or len(objs) == len(view.names(GEOMETRY)) else f" --obj {several or objs[0]}"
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
        what = several or ("all" if (focus == ["all"] or len(objs) > 1) else objs[0])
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
    sel = several or (objs[0] if len(objs) == 1 else "all")
    k = view.kind_of(sel) if sel != "all" and not several else (kinds.pop() if len(kinds) == 1 else "mesh")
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

"""Colour, materials, gradients, textures and the world background.

Commands: color, material, gradient, texture, world.
Helpers other ops use: safe_name(), object_name(), own_material(), slot_materials(), apply_color(),
apply_preset(), GEOM_KINDS. Multi-material meshes keep their slots: colour, look and texture go to every slot.

Rules kept here: vertex colours are LINEAR float RGBA, splat colours are sRGB, user hex
colours are sRGB. Material and image names never start with Mixxer's reserved prefixes.
A colour replaces an image texture, and the answer says so: color, material with a colour, the looks
with a colour of their own (chrome, gold) and gradient. --keep-texture (color, material) keeps it, tinted
by the colour; a look alone keeps it; 'texture <obj> none' takes it off and leaves the colour.
'--no-texture' and its kin typed on color or material are answered that a colour takes it off already
(registry OPTION_HINTS, filled here): a near-miss reading would offer --keep-texture, the opposite. A bare
'--texture' (none or keep: the hint never sees the value) is answered both ways.
"""
from __future__ import annotations

import io
import os
import shlex
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..registry import OPTION_HINTS, Arg, C3DError, Result, command
from ..scene import (NAMED_COLORS, Material, Obj, Scene, color_to_hex, fmt_num, linear_to_srgb, parse_color,
                     srgb_to_linear)

RESERVED_PREFIXES = ("MX_", "MX ", "L_", "CAM_", "FX_", "AUDIO_CTRL")
GEOM_KINDS = ("mesh", "points", "splats")
ALL_WORDS = ("all", "*", "everything")


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------

def safe_name(name: Optional[str], fallback: str) -> str:
    """Spaces -> '_', reserved Mixxer prefixes (MX_, L_, CAM_, FX_, AUDIO_CTRL) stripped."""
    s = (name or "").strip()
    changed = True
    while changed and s:
        changed = False
        for p in RESERVED_PREFIXES:
            if s.startswith(p) or s.startswith(p.replace(" ", "_")):
                s = s[len(p):].lstrip(" _")
                changed = True
    s = s.replace(" ", "_")
    return s or fallback


def object_name(name: Optional[str], fallback: str) -> Tuple[str, str]:
    """Name for a new object -> (name, note). Reserved Mixxer prefixes are stripped, and the
    words that mean every object ('all', 'everything', '*') are not used as names."""
    raw = (name or "").strip().replace(" ", "_")
    if not raw:
        return fallback, ""
    s = safe_name(name, fallback)
    if s.lower() in ALL_WORDS:
        return fallback, f"'{raw}' means every object, so it got a default name"
    if s != raw:
        return s, "names starting MX_, L_, CAM_, FX_ are reserved for Mixxer; renamed"
    return s, ""


def color_word(tok) -> bool:
    """A colour typed on purpose where a name or size could go: a colour name (red, hotpink), #hex, or bare
    hex with a digit and a letter in it (ff0044: what a shell passes on, as '#' starts a comment there).
    Words like 'bed' and numbers like 123 do not count."""
    s = str(tok or "").strip().lower()
    key = "".join(ch for ch in s if ch not in " -_")          # 'dark-blue' is the name darkblue
    bare = len(s) in (3, 6, 8) and all(ch in "0123456789abcdef" for ch in s) and \
        any(ch.isdigit() for ch in s) and any(ch.isalpha() for ch in s)
    if not (s in NAMED_COLORS or key in NAMED_COLORS or (s.startswith("#") and len(s) > 1) or bare):
        return False
    try:
        return all(np.isfinite(parse_color(s)))
    except (C3DError, ValueError, IndexError, TypeError):
        return False


def reserved(name: Optional[str]) -> bool:
    s = (name or "").strip()
    return any(s.startswith(p) or s.startswith(p.replace(" ", "_")) for p in RESERVED_PREFIXES)


def _users(scene: Scene, mat_name: str) -> int:
    return sum(1 for o in scene.objects.values() if mat_name in o.materials)


def private_slot(scene: Scene, obj: Obj, i: int) -> Optional[Material]:
    """Material in slot i, copied first if other objects share it (copy-on-write)."""
    name = obj.materials[i]
    m = scene.materials.get(name)
    if m is None:
        return None
    if _users(scene, name) == 1 and not reserved(name):
        return m
    new = scene.unique_material_name(safe_name(f"{obj.name}_mat", "mat"))
    c = Material.from_json(m.to_json())
    c.name = new
    scene.materials[new] = c
    obj.materials[i] = new
    return c


def own_material(scene: Scene, obj: Obj, single: bool = True) -> Material:
    """The object's first material, made private to it (copied if other objects share it).
    single=True collapses multi-material objects to that one material."""
    if single and len(obj.materials) > 1:
        obj.materials = obj.materials[:1]
        if obj.kind == "mesh" and obj.data is not None:
            obj.data.face_materials = None
    m = private_slot(scene, obj, 0) if obj.materials else None
    if m is not None:
        return m
    name = scene.unique_material_name(safe_name(f"{obj.name}_mat", "mat"))
    m = Material(name=name)
    scene.materials[name] = m
    if obj.materials:
        obj.materials[0] = name
    else:
        obj.materials = [name]
    return m


def slot_materials(scene: Scene, obj: Obj) -> List[Material]:
    """Every material slot of obj, each made private to it (copied when shared). An object with
    no slot gets one. Multi-material meshes keep their slots and face_materials."""
    if not obj.materials:
        return [own_material(scene, obj)]
    out = []
    for i in range(len(obj.materials)):
        m = private_slot(scene, obj, i)
        if m is None:                       # the slot names a material that does not exist
            name = scene.unique_material_name(safe_name(f"{obj.name}_mat", "mat"))
            m = Material(name=name)
            scene.materials[name] = m
            obj.materials[i] = name
        out.append(m)
    return out


def explicit_alpha(color) -> bool:
    """Does a colour spec carry its own alpha (#rrggbbaa, r,g,b,a)? Plain colours keep a
    material's transparency."""
    if isinstance(color, str):
        s = color.strip().lower().replace(" ", "")
        if s in NAMED_COLORS:
            return False
        if "," in s:
            return len([p for p in s.split(",") if p]) == 4
        return len(s.lstrip("#")) == 8
    try:
        return len(list(color)) == 4
    except TypeError:
        return False


TEX_META = "c3d_texture_images"   # scene.meta key: images the texture command added


def prune_images(scene: Scene) -> int:
    """Drop images the texture command added that no material uses any more."""
    mine = list(scene.meta.get(TEX_META, []))
    used = {m.texture for m in scene.materials.values() if m.texture}
    gone = [k for k in mine if k not in used and k in scene.images]
    for k in gone:
        del scene.images[k]
    scene.meta[TEX_META] = [k for k in mine if k in scene.images]
    if not scene.meta[TEX_META]:
        scene.meta.pop(TEX_META, None)
    return len(gone)


def _rgba(color) -> Tuple[float, float, float, float]:
    return tuple(float(v) for v in parse_color(color))  # type: ignore[return-value]


def _hex(rgba) -> str:
    return color_to_hex(rgba)


def _targets(scene: Scene, obj: Optional[str], kinds=GEOM_KINDS, allow_lights: bool = False,
             retry: str = "") -> List[Obj]:
    """The objects a colour command works on ('all' = every object of the kinds; a list, range or wildcard: those
    objects, as 'all' takes them, a light typed by name too where a light may be: Scene.group). retry: the command
    line with '{obj}' where the object goes; a name that names no object, in a scene with one object of the
    kinds, gets '. like: <the line with that object>' after the error."""
    if obj in ALL_WORDS:
        return scene.select("all", kinds)
    if scene.is_group(obj) and scene.names_any(obj):    # (one that names nothing: the lookup below, as any word)
        return scene.group(obj, kinds, named=(tuple(kinds) + ("light",)) if allow_lights else kinds)
    try:
        o = scene.get(obj, (tuple(kinds) + ("light",)) if allow_lights else kinds) if obj else \
            scene.get(None, kinds)
    except C3DError as e:
        pool = [x.name for x in scene.objects.values() if x.kind in tuple(kinds)]
        unknown = bool(obj) and str(obj).lower() not in {k.lower() for k in scene.objects}
        if retry and unknown and len(pool) == 1:
            raise C3DError(f"{e}. like: {retry.replace('{obj}', shlex.quote(pool[0]))}") from None
        raise
    return [o]


def apply_color(scene: Scene, o: Obj, color, keep_texture: bool = False) -> str:
    """Paint one object a single colour. Returns a short note ('' if nothing to say): 'texture removed' (the
    colour replaces an image texture), 'texture kept' (keep_texture: the colour tints it), 'vertex colors off'."""
    rgba = _rgba(color)
    keep_alpha = not explicit_alpha(color)
    notes = []
    if o.kind == "mesh":
        had_vc = o.data is not None and o.data.colors is not None
        tex_gone = tex_kept = vc_off = False
        cleared = False
        for m in slot_materials(scene, o):    # every slot: multi-material meshes keep their parts
            a = float(m.color[3]) if keep_alpha else rgba[3]
            m.color = (rgba[0], rgba[1], rgba[2], a)
            if m.preset in ("emissive", "neon", "unlit"):
                m.emission = rgba[:3]
            if m.texture and keep_texture:
                tex_kept = tex_kept or scene.texture_of(m) is not None
            elif m.texture:
                tex_gone = tex_gone or scene.texture_of(m) is not None    # (a key naming no image showed nothing)
                m.texture = None
                cleared = True
            if had_vc and m.use_vertex_colors:
                vc_off = True
            m.use_vertex_colors = False
        if cleared:
            prune_images(scene)
        if tex_gone:
            notes.append("texture removed")
        if tex_kept:
            notes.append("texture kept")
        if vc_off:
            notes.append("vertex colors off")
    elif o.kind == "points":
        o.data.colors = np.tile(np.asarray(rgba, dtype=np.float32), (o.data.n_points, 1))
    elif o.kind == "splats":
        srgb = linear_to_srgb(np.asarray(rgba[:3], dtype=np.float32))
        o.data.colors = np.tile(srgb, (o.data.n_splats, 1)).astype(np.float32)
    elif o.kind == "light":
        o.data.color = rgba[:3]
    else:
        raise C3DError(f"'{o.name}' is a {o.kind} and has no colour. Pick a mesh, points or light")
    return ", ".join(notes)


# --------------------------------------------------------------------------
# color
# --------------------------------------------------------------------------

def _counted(by_note: Dict[str, List[str]], one: bool) -> List[str]:
    """Notes per object ({'texture removed': [names]}) -> the answer's notes. On several objects each says on how
    many ('texture removed on 2'). A removed texture says how it would have stayed under the colour (with
    --keep-texture), a kept one what the colour does to it."""
    out = []
    for n, who in by_note.items():
        on, it = ("", "it") if one else (f" on {len(who)}", "them")
        if n == "texture removed":
            out.append(f"texture removed{on}; --keep-texture keeps {it}, tinted")
        elif n == "texture kept":
            out.append(f"texture kept{on}: the colour tints {it}")
        else:
            out.append(n + on)
    return out


# 'no texture' typed as an option (--no-texture, --remove-texture): the near-miss reading of an unknown option
# would offer --keep-texture, the opposite. A colour (and gold, chrome) takes the texture off already.
NO_TEXTURE_OPTIONS = tuple(p + s for p in ("no_", "no", "remove_", "drop_", "delete_", "strip_", "clear_", "without_",
                                          "lose_", "reset_") for s in ("texture", "textures")) + (
    "untextured", "texture_off", "textures_off", "no_tex", "notex")
OPTION_HINTS.update({("color", k): "a colour takes the image texture off already: type the line without it"
                     for k in NO_TEXTURE_OPTIONS})
OPTION_HINTS.update({("material", k): "a colour, gold or chrome takes the image texture off already: type the line "
                     "without it (a look alone keeps it: texture <obj> none takes it off)" for k in NO_TEXTURE_OPTIONS})
# '--texture none' and '--texture keep' alike: the hint never sees the value, so it says both ways
TEXTURE_OPTIONS = ("texture", "textures", "tex", "image", "images", "map", "maps", "texture_map", "image_texture")
OPTION_HINTS.update({("color", k): "a colour takes the image texture off already: type the line without it; to keep "
                     "it under the colour, tinted: --keep-texture" for k in TEXTURE_OPTIONS})
OPTION_HINTS.update({("material", k): "a colour, gold or chrome takes the image texture off already: type the line "
                     "without it (a look alone keeps it: texture <obj> none takes it off); to keep it under the colour, "
                     "tinted: --keep-texture" for k in TEXTURE_OPTIONS})


@command("color", group="color", summary="paint an object one colour: color cube red",
         args=[Arg("obj", "obj", "object or light name, or all (objects)", kinds=GEOM_KINDS),
               Arg("color", "color", "a name like red, or hex like ff0044"),
               Arg("keep-texture", "bool", "keep its image texture: the colour tints it (else it goes)",
                   default=False, flag=True)],
         example="color cube ff0044", aliases=["colour", "paint", "recolor"])
def color_cmd(scene: Scene, obj, color, **kw):
    keep = bool(kw.get("keep-texture", kw.get("keep_texture", False)))
    objs = _targets(scene, obj, allow_lights=True, retry=f"color {{obj}} {shlex.quote(str(color))}" +
                    (" --keep-texture" if keep else ""))
    hx = _hex(_rgba(color))
    by_note: Dict[str, List[str]] = {}
    for o in objs:
        for n in apply_color(scene, o, color, keep_texture=keep).split(", "):
            if n:
                by_note.setdefault(n, []).append(o.name)
    notes = _counted(by_note, len(objs) == 1)
    if len(objs) == 1:
        o = objs[0]
        if o.kind == "mesh":
            what = (f"material {o.materials[0]}" if len(o.materials) == 1 else
                    f"{len(o.materials)} materials" if o.materials else "")
        elif o.kind == "points":
            what = f"{o.data.n_points:,} points"
        elif o.kind == "splats":
            what = f"{o.data.n_splats:,} splats"
        else:
            what = f"{o.data.kind} light"
        extra = ", ".join(x for x in [what, "; ".join(notes)] if x)
        msg = f"color {o.name}: {hx}" + (f" ({extra})" if extra else "")
    else:
        msg = f"color {len(objs)} objects: {hx}" + (f" ({'; '.join(notes)})" if notes else "")
    return Result(msg, data={"objects": [o.name for o in objs], "hex": hx})


# --------------------------------------------------------------------------
# material presets
# --------------------------------------------------------------------------

GOLD_LINEAR = (1.0, 0.766, 0.336)
PRESETS = {
    #            metallic, roughness, glow, alpha, fixed colour (linear), default colour
    "matte":    (0.0, 0.90, 0.0, 1.0, None, None),
    "glossy":   (0.0, 0.15, 0.0, 1.0, None, None),
    "plastic":  (0.0, 0.40, 0.0, 1.0, None, None),
    "metal":    (1.0, 0.35, 0.0, 1.0, None, None),
    "chrome":   (1.0, 0.05, 0.0, 1.0, parse_color("#e8e8e8")[:3], None),
    "gold":     (1.0, 0.22, 0.0, 1.0, GOLD_LINEAR, None),
    "glass":    (0.0, 0.05, 0.0, 0.3, None, None),
    "emissive": (0.0, 0.50, 4.0, 1.0, None, "#ffffff"),
    "neon":     (0.0, 0.30, 10.0, 1.0, None, "#ff10f0"),
    "toon":     (0.0, 1.00, 0.0, 1.0, None, None),
    "unlit":    (0.0, 1.00, 1.0, 1.0, None, None),
}
PRESET_NAMES = list(PRESETS)


def apply_preset(scene: Scene, o: Obj, preset: str, color=None, keep_texture: bool = False) -> str:
    """Set a material look on every material slot of a mesh (each slot keeps its own colour
    unless a colour is given). A colour, or a look with a colour of its own (chrome, gold), replaces
    an image texture, as color does ('texture removed'), unless keep_texture (the colour tints it
    then); a look alone keeps the texture. Returns a note."""
    metallic, rough, glow, alpha, fixed, default = PRESETS[preset]
    existed = [n in scene.materials for n in o.materials]
    mats = slot_materials(scene, o)
    if len(existed) != len(mats):
        existed = [False] * len(mats)
    notes = []
    cleared = False
    for m, had in zip(mats, existed):
        if color is not None:
            rgba = _rgba(color)
            user_alpha = rgba[3] < 0.999
            rgb = rgba[:3]
        elif fixed is not None:
            rgb, user_alpha, rgba = tuple(fixed), False, (*fixed, 1.0)
        elif had:
            rgba = tuple(m.color)
            rgb, user_alpha = rgba[:3], False
        elif default is not None:
            rgba = _rgba(default)
            rgb, user_alpha = rgba[:3], False
        else:
            rgb, user_alpha, rgba = (0.8, 0.8, 0.8), False, (0.8, 0.8, 0.8, 1.0)
        a = float(rgba[3]) if user_alpha else alpha
        m.color = (float(rgb[0]), float(rgb[1]), float(rgb[2]), a)
        m.metallic, m.roughness, m.preset = metallic, rough, preset
        if glow > 0:
            m.emission, m.emission_strength = (float(rgb[0]), float(rgb[1]), float(rgb[2])), glow
        else:
            m.emission, m.emission_strength = (0.0, 0.0, 0.0), 0.0
        if color is not None or fixed is not None:
            if m.texture and not keep_texture:          # (the colour replaces the picture, as color does)
                if scene.texture_of(m):
                    notes.append("texture removed")
                m.texture = None
                cleared = True
            if o.data is not None and getattr(o.data, "colors", None) is not None and m.use_vertex_colors:
                notes.append("vertex colors off")
            m.use_vertex_colors = False
        if glow > 0 and preset != "unlit" and scene.texture_of(m):    # (unlit shows the picture as it is)
            notes.append(f"it glows {color_to_hex(m.color)} all over the texture")
    if cleared:
        prune_images(scene)
    return ", ".join(dict.fromkeys(notes))


# Other words for the looks: the material command's 'preset' choice reads them silently (the tool schemas
# list only the looks). Finishes and the materials people name (wood, stone, copper...), so the registry's
# loose closest-word match (a note, cutoff 0.5) does not pick a look for them: 'wood' would be read as toon.
PRESET_SYNONYMS = {
    "shiny": "glossy", "gloss": "glossy", "polished": "glossy", "lacquer": "glossy", "wet": "glossy",
    "lacquered": "glossy", "varnished": "glossy", "glazed": "glossy", "enamel": "glossy", "ceramic": "glossy",
    "porcelain": "glossy", "pearl": "glossy", "marble": "glossy", "silk": "glossy",
    "car-paint": "glossy", "carpaint": "glossy", "car paint": "glossy", "clearcoat": "glossy", "clear-coat": "glossy",
    "automotive": "glossy",
    "wood": "matte", "wooden": "matte", "stone": "matte", "paper": "matte", "fabric": "matte", "cloth": "matte",
    "velvet": "matte", "leather": "plastic", "fire": "emissive",
    "mirror": "chrome", "silver": "chrome", "reflective": "chrome", "chromed": "chrome", "mirrored": "chrome",
    "steel": "metal", "iron": "metal", "aluminium": "metal", "aluminum": "metal", "metallic": "metal",
    "brushed": "metal", "copper": "metal", "bronze": "metal", "titanium": "metal",
    "golden": "gold", "brass": "gold",
    "transparent": "glass", "clear": "glass", "crystal": "glass", "ice": "glass", "see-through": "glass",
    "glassy": "glass", "frosted": "glass", "translucent": "glass", "water": "glass", "diamond": "glass",
    "glow": "emissive", "glowing": "emissive", "emission": "emissive", "emit": "emissive", "light": "emissive",
    "lamp": "emissive", "luminous": "emissive", "led": "emissive",
    "fluorescent": "neon", "laser": "neon",
    "flat": "matte", "diffuse": "matte", "rough": "matte", "clay": "matte", "default": "matte", "basic": "matte",
    "mat": "matte", "matt": "matte", "dull": "matte", "plain": "matte", "normal": "matte", "standard": "matte",
    "none": "matte",
    "cartoon": "toon", "cel": "toon", "anime": "toon", "comic": "toon", "cel-shaded": "toon", "celshaded": "toon",
    "cartoony": "toon",
    "rubber": "plastic", "toy": "plastic", "vinyl": "plastic", "satin": "plastic", "semi-gloss": "plastic",
    "shadeless": "unlit", "flatcolor": "unlit", "flat-color": "unlit", "nolight": "unlit", "no-light": "unlit",
}


# Finish words that only qualify a look named next to them: 'shiny chrome' and 'chrome shiny' are chrome, 'polished
# gold' is gold (alone, 'shiny' is still glossy; 'shiny red' is glossy red). 'paint' too: 'matte paint' is matte and
# 'glossy red paint' glossy red ('car paint', 'car-paint' and 'clearcoat' are synonyms of glossy; 'paint' alone is no
# look of its own: wall paint is matte).
FINISH_WORDS = ("shiny", "glossy", "gloss", "polished", "metallic", "reflective", "brushed", "mirrored", "paint")


def _resolve_preset(word: str) -> Optional[str]:
    """A look from its name, a synonym (any case, '-' = '_') or a near-miss; None when it is none of these.
    (The command line arrives already read by the registry; this serves direct calls.)"""
    import difflib
    k = str(word).strip().lower()
    if k in PRESETS:
        return k
    syn = {w.replace("-", "_"): t for w, t in PRESET_SYNONYMS.items()}
    if k.replace("-", "_") in syn:
        return syn[k.replace("-", "_")]
    close = difflib.get_close_matches(k, PRESET_NAMES + list(PRESET_SYNONYMS), n=1, cutoff=0.7)
    if close:
        return PRESET_SYNONYMS.get(close[0], close[0])
    return None


def _is_color(word) -> bool:
    try:
        parse_color(word)
        return True
    except Exception:
        return False


def _kept_look(scene: Scene, o: Obj) -> Optional[str]:
    """The look an object has now (its first material's preset), or None."""
    cur = scene.materials.get(o.materials[0]) if o.materials else None
    return cur.preset if cur is not None and cur.preset in PRESETS else None


# The look is a choice (tool schemas list the looks) but optional: 'material ball red' (a colour alone, which the
# parser moves to the colour slot) keeps each object's look and sets its colour, as it always did.
@command("material", group="color", summary="set a look: matte glossy metal chrome gold glass neon..",
         args=[Arg("obj", "obj", "mesh name or 'all'", kinds=("mesh",)),
               Arg("preset", "choice", "the look (left out: keeps the look, sets the colour)", default=None,
                   choices=PRESET_NAMES, synonyms=PRESET_SYNONYMS, modifiers=FINISH_WORDS),
               Arg("color", "color", "colour like red or ff0044 (left out: keeps the colour)", default=None),
               Arg("keep-texture", "bool", "keep its image texture: the colour tints it instead", default=False,
                   flag=True)],
         example="material ring gold", aliases=["mat", "look", "shader"])
def material_cmd(scene: Scene, obj, preset=None, color=None, **kw):
    keep = bool(kw.get("keep-texture", kw.get("keep_texture", False)))
    notes = []
    look = None
    if preset is not None and str(preset).strip():
        look = _resolve_preset(preset)
        if look is None and color is not None and _is_color(preset) and _resolve_preset(color):
            look, color = _resolve_preset(color), preset                # (direct calls) 'material ball red glossy'
        elif look is None and color is None and _is_color(preset):
            color = preset                                              # (direct calls) a colour in the look's place
        elif look is None:
            raise C3DError(f"unknown look '{preset}'. Use one of: {', '.join(PRESET_NAMES)}. "
                           f"example: material ball glossy red")
        elif look != str(preset).strip().lower():
            notes.append(f"read '{preset}' as {look}")
    if look is None and color is None:
        raise C3DError(f"material needs a look ({', '.join(PRESET_NAMES)}) or a colour. "
                       f"example: material ball glossy red")
    if color is not None and not _is_color(color):
        raise C3DError(f"bad color '{color}'. Use a name like red, gold, cyan or hex like ff0044")
    retry = "material {obj}" + (f" {look}" if look else "") + (f" {shlex.quote(str(color))}" if color else "") + (
        " --keep-texture" if keep else "")
    objs = _targets(scene, obj, kinds=("mesh",), retry=retry)
    kept = []
    by_note: Dict[str, List[str]] = {}
    for o in objs:
        lk = look
        if lk is None:                       # a colour alone: every object keeps its own look
            had = _kept_look(scene, o)
            kept.append(had)
            lk = had or "matte"
        for n in apply_preset(scene, o, lk, color, keep_texture=keep).split(", "):
            if n:
                by_note.setdefault(n, []).append(o.name)
    notes += _counted(by_note, len(objs) == 1)
    if look is None:
        if len(kept) == 1:
            notes.insert(0, f"no look given, kept the {kept[0]} look" if kept[0] else "no look given, used matte")
        else:
            notes.insert(0, "no look given, each object kept its look")
    m = scene.materials[objs[0].materials[0]]
    # a texture still on a slot (or object) the answer does not describe: say so ('texture kept on body: the colour
    # tints it'); the slot described names its own texture (material_text)
    tints = color is not None or (look is not None and PRESETS[look][4] is not None)
    if len(objs) == 1:
        more = [n for n in dict.fromkeys(objs[0].materials[1:]) if n != objs[0].materials[0] and
                scene.texture_of(scene.materials.get(n))]
        if more:
            notes.append(f"texture kept on {', '.join(more[:3])}{', ...' if len(more) > 3 else ''}" +
                         (": the colour tints it" if tints else ""))
    else:
        has = [o for o in objs if any(scene.texture_of(scene.materials.get(n)) for n in o.materials)]
        if any(scene.texture_of(scene.materials.get(n)) for o in objs for n in o.materials
               if o is not objs[0] or n != objs[0].materials[0]):
            notes.append(f"texture kept on {len(has)}" + (": the colour tints them" if tints else ""))
    # (a texture still on says so: 'glossy, texture poster tinted #e01b24, metal 0 ...')
    desc = f"{scene.material_text(m)} metal {fmt_num(m.metallic)} rough {fmt_num(m.roughness)}"
    if m.emission_strength:
        desc += f" glow {fmt_num(m.emission_strength)}"
    if m.color[3] < 0.999:
        desc += f" alpha {fmt_num(m.color[3])}"
    if len(objs) == 1 and len(objs[0].materials) > 1:
        desc += f" on all {len(objs[0].materials)} materials"
    who = objs[0].name if len(objs) == 1 else f"{len(objs)} objects"
    extra = f" ({'; '.join(dict.fromkeys(notes))})" if notes else ""
    return Result(f"material {who}: {desc}{extra}",
                  data={"objects": [o.name for o in objs], "preset": look or m.preset, "metallic": m.metallic,
                        "roughness": m.roughness, "emission_strength": m.emission_strength})


# --------------------------------------------------------------------------
# gradient
# --------------------------------------------------------------------------

def _ramp(t: np.ndarray, c1, c2) -> np.ndarray:
    """Interpolate in sRGB (even-looking ramp), return LINEAR RGBA (N,4)."""
    s1 = linear_to_srgb(np.asarray(c1[:3], dtype=np.float32)).astype(np.float64)
    s2 = linear_to_srgb(np.asarray(c2[:3], dtype=np.float64)).astype(np.float64)
    t = np.clip(np.nan_to_num(t, nan=0.0), 0.0, 1.0)[:, None]
    s = s1 + (s2 - s1) * t
    lin = srgb_to_linear(s.astype(np.float32)).astype(np.float64)
    out = np.empty((len(t), 4), dtype=np.float32)
    out[:, :3] = lin
    out[:, 3] = (c1[3] + (c2[3] - c1[3]) * t[:, 0])
    # exact end colours (no sRGB round trip error)
    out[t[:, 0] <= 0.0, :] = np.asarray(c1, dtype=np.float32)
    out[t[:, 0] >= 1.0, :] = np.asarray(c2, dtype=np.float32)
    return out


@command("gradient", group="color", summary="colour ramp across an object: gradient cube red blue",
         args=[Arg("obj", "obj", "object name or 'all'", kinds=GEOM_KINDS),
               Arg("color1", "color", "start colour (bottom, or centre for radial)"),
               Arg("color2", "color", "end colour (top, or edge for radial)"),
               Arg("axis", "choice", "direction of the ramp", default="z", choices=["x", "y", "z", "-x", "-y", "-z"],
                   flag=True),
               Arg("mode", "choice", "linear or radial (around the axis)", default="linear",
                   choices=["linear", "radial"], flag=True)],
         example="gradient cube ff0080 00e5ff --axis z", aliases=["ramp"])
def gradient_cmd(scene: Scene, obj, color1, color2, axis="z", mode="linear"):
    retry = f"gradient {{obj}} {shlex.quote(str(color1))} {shlex.quote(str(color2))}" + \
        (f" --axis {axis}" if axis != "z" else "") + (f" --mode {mode}" if mode != "linear" else "")
    objs = _targets(scene, obj, retry=retry)
    c1, c2 = _rgba(color1), _rgba(color2)
    sign = -1.0 if axis.startswith("-") else 1.0
    k = "xyz".index(axis[-1])
    notes = []
    verts = 0
    for o in objs:
        W = scene.world_positions(o)
        if W is None or len(W) == 0:
            continue
        W = W.astype(np.float64)
        fin = np.isfinite(W).all(axis=1)          # NaN / inf points get the start colour
        if not fin.all():
            nb = int((~fin).sum())
            notes.append(f"{nb:,} broken point{'s' if nb != 1 else ''} in {o.name} got the start colour")
            if not fin.any():
                W = np.zeros_like(W)
                fin[:] = True
        lo, hi = W[fin].min(axis=0), W[fin].max(axis=0)
        ext = hi - lo
        kk = k
        if mode == "linear" and ext[k] <= 1e-9 * max(1.0, float(ext.max())):
            kk = int(np.argmax(ext))
            if ext[kk] > 0:
                notes.append(f"{o.name} is flat along {axis[-1]}, used {'xyz'[kk]}")
        if mode == "linear":
            c = W[:, kk] * (sign if kk == k else 1.0)
            cmin, cmax = c[fin].min(), c[fin].max()
            t = (c - cmin) / (cmax - cmin) if cmax > cmin else np.zeros(len(c))
        else:
            ctr = (lo + hi) / 2.0
            other = [i for i in range(3) if i != k]
            r = np.hypot(W[:, other[0]] - ctr[other[0]], W[:, other[1]] - ctr[other[1]])
            rmax = float(r[fin].max())
            t = r / rmax if rmax > 0 else np.zeros(len(r))
        t = np.where(fin, t, 0.0)
        cols = _ramp(t, c1, c2)
        if len(np.unique(np.round(t, 3))) < 3 and mode == "radial":
            notes.append(f"{o.name} has few vertices: subdivide it for a smoother ramp")
        if o.kind == "mesh":
            o.data.colors = cols
            for i in range(len(o.materials)):
                mm = private_slot(scene, o, i)
                if mm is None:
                    continue
                if tuple(round(x, 4) for x in mm.color[:3]) != (1.0, 1.0, 1.0):
                    notes.append("material colour set to white so the ramp shows")
                mm.color = (1.0, 1.0, 1.0, mm.color[3])
                mm.use_vertex_colors = True
                if mm.texture:                    # (the ramp's vertex colours replace the picture)
                    if scene.texture_of(mm):
                        notes.append("texture removed")
                    mm.texture = None
                    prune_images(scene)
        elif o.kind == "points":
            o.data.colors = cols
        elif o.kind == "splats":
            o.data.colors = linear_to_srgb(cols[:, :3]).astype(np.float32)
        verts += len(W)
    who = objs[0].name if len(objs) == 1 else f"{len(objs)} objects"
    ends = "centre -> edge" if mode == "radial" else f"along {axis}"
    extra = f" ({'; '.join(dict.fromkeys(notes))})" if notes else ""
    return Result(f"gradient {who}: {_hex(c1)} -> {_hex(c2)} {ends}, {verts:,} verts{extra}",
                  data={"objects": [o.name for o in objs], "from": _hex(c1), "to": _hex(c2), "axis": axis,
                        "mode": mode})


# --------------------------------------------------------------------------
# texture
# --------------------------------------------------------------------------

MAX_TEX = 2048


def _load_image(path: str):
    """-> (bytes, mime, (w, h), note). PNG/JPEG kept as they are; others re-encoded."""
    p = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(p):
        raise C3DError(f"image not found: {path}. Give the path to a .png or .jpg file")
    try:
        from PIL import Image
    except ImportError:
        raise C3DError("texture needs the Pillow package: pip install pillow")
    try:
        im = Image.open(p)
        im.load()
    except Exception:
        raise C3DError(f"cannot read {os.path.basename(p)} as an image. Use a .png or .jpg file")
    fmt = (im.format or "").upper()
    notes = []
    try:
        orient = int(im.getexif().get(0x0112, 1) or 1)
    except Exception:
        orient = 1
    if orient != 1:                     # phone photos: store the pixels the way the photo is shown
        from PIL import ImageOps
        im = ImageOps.exif_transpose(im)
        notes.append("turned upright like the photo")
    w, h = im.size
    resized = max(w, h) > MAX_TEX
    if resized:
        im.thumbnail((MAX_TEX, MAX_TEX))
        notes.append(f"downscaled from {w}x{h}")
    note = ", ".join(notes)
    if fmt in ("PNG", "JPEG") and not resized and orient == 1:
        with open(p, "rb") as fh:
            blob = fh.read()
        return blob, "image/png" if fmt == "PNG" else "image/jpeg", im.size, note
    alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
    buf = io.BytesIO()
    if alpha:
        im.convert("RGBA").save(buf, format="PNG", optimize=True)
        mime = "image/png"
    else:
        im.convert("RGB").save(buf, format="JPEG", quality=92)
        mime = "image/jpeg"
    return buf.getvalue(), mime, im.size, note


def _span(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (a - lo) / (hi - lo) if hi - lo > 1e-12 else np.full(len(a), 0.5)


def project_uvs(scene: Scene, o: Obj, mode: str) -> int:
    """Write projected uvs (0..1) into o's mesh. 'box' splits vertices between faces that
    face different ways. Returns the vertex count after."""
    me = o.data
    W = scene.world_positions(o).astype(np.float64)
    lo, hi = W.min(axis=0), W.max(axis=0)
    x, y, z = W[:, 0], W[:, 1], W[:, 2]
    if mode == "front":
        me.uvs = np.stack([_span(x, lo[0], hi[0]), _span(z, lo[2], hi[2])], 1).astype(np.float32)
        return me.n_verts
    if mode == "top":
        me.uvs = np.stack([_span(x, lo[0], hi[0]), _span(y, lo[1], hi[1])], 1).astype(np.float32)
        return me.n_verts
    # box: one of six projections per face, chosen by the face's world normal
    f = me.faces
    if len(f) == 0:
        me.uvs = np.zeros((me.n_verts, 2), dtype=np.float32)
        return me.n_verts
    fn = np.cross(W[f[:, 1]] - W[f[:, 0]], W[f[:, 2]] - W[f[:, 0]])
    ax = np.argmax(np.abs(fn), axis=1)
    sg = fn[np.arange(len(f)), ax] < 0
    grp = ax * 2 + sg                     # 0:+x 1:-x 2:+y 3:-y 4:+z 5:-z
    key = (f * 6 + grp[:, None]).reshape(-1)
    uniq, inv = np.unique(key, return_inverse=True)
    inv = inv.reshape(-1)
    vid = uniq // 6
    g = uniq % 6
    px, py, pz = x[vid], y[vid], z[vid]
    ux, uy, uz = _span(px, lo[0], hi[0]), _span(py, lo[1], hi[1]), _span(pz, lo[2], hi[2])
    u = np.select([g == 0, g == 1, g == 2, g == 3, g == 4, g == 5], [uy, 1 - uy, 1 - ux, ux, ux, ux])
    v = np.select([g <= 3, g == 4, g == 5], [uz, uy, 1 - uy])
    for attr in ("positions", "normals", "colors"):
        arr = getattr(me, attr)
        if arr is not None and len(arr) == me.n_verts:
            setattr(me, attr, np.ascontiguousarray(arr[vid]))
    me.faces = inv.reshape(-1, 3).astype(np.int32)
    me.uvs = np.stack([u, v], 1).astype(np.float32)
    return me.n_verts


TEXTURE_OFF_WORDS = ("none", "off", "remove", "no", "nothing", "clear")    # texture <obj> none: take it off


def _take_off(scene: Scene, objs: List[Obj]) -> Result:
    """texture <obj> none: the image texture comes off every slot (the colour stays, so the answer says what
    shows now). A material other objects share is copied first, so they keep theirs."""
    took: Dict[str, List[str]] = {}
    for o in objs:
        for i in range(len(o.materials)):
            key = scene.texture_of(scene.materials.get(o.materials[i]))
            if key is None:                                  # (no picture, or a key naming none: it shows nothing)
                continue
            private_slot(scene, o, i).texture = None
            took.setdefault(o.name, [])
            if key not in took[o.name]:
                took[o.name].append(key)
    prune_images(scene)
    data = {"objects": [o.name for o in objs], "removed": took}
    if len(objs) == 1:
        o = objs[0]
        if not took:
            return Result(f"texture {o.name}: it has no texture (nothing to take off)", data=data)
        hexes = list(dict.fromkeys(_hex(scene.materials[n].color) for n in o.materials if n in scene.materials))
        shows = f"its colour {hexes[0]}" if len(hexes) == 1 else "the colours of its materials"
        return Result(f"texture {o.name}: took off {', '.join(took[o.name])}; it shows {shows} now", data=data)
    n = sum(len(v) for v in took.values())
    if not n:
        return Result(f"texture {len(objs)} meshes: none of them has a texture (nothing to take off)", data=data)
    return Result(f"texture {len(objs)} meshes: took off {n} texture{'s' if n != 1 else ''}", data=data)


@command("texture", group="color", summary="put an image on a mesh: texture box poster.png",
         args=[Arg("obj", "obj", "mesh name or 'all'", kinds=("mesh",)),
               Arg("image", "path", "image file (.png .jpg .webp), or none to take it off"),
               Arg("project", "choice", "front (as the camera sees it), box (6 sides), top, or uv (keep the "
                   "mesh's own uvs)", default="front", choices=["front", "box", "top", "uv"], flag=True)],
         example="texture box poster.png --project box", aliases=["tex"])
def texture_cmd(scene: Scene, obj, image, project="front", session=None):
    targets = _targets(scene, obj, kinds=("mesh",), retry=f"texture {{obj}} {shlex.quote(str(image))}" +
                       (f" --project {project}" if project != "front" else ""))
    if str(image).strip().lower() in TEXTURE_OFF_WORDS:          # 'texture car none': take it off
        return _take_off(scene, targets)
    objs = [o for o in targets if o.data is not None and o.data.n_verts > 0]
    if not objs:
        raise C3DError(f"'{targets[0].name}' has no vertices to put an image on" if len(targets) == 1
                       else "the meshes have no vertices to put an image on")
    from .file_ops import find_input, used_note           # 'texture rock kitty' -> kitty.png (K12)
    try:
        path = find_input(image, session, kind="picture")
    except C3DError as e:                                  # (a folder, or no such picture: say what was tried)
        msg = str(e)
        if msg.startswith("file not found: "):
            msg = "image not found: " + msg[len("file not found: "):].replace(
                "give the full path", "Give the path to a .png or .jpg file", 1)
        raise C3DError(msg) from None
    blob, mime, size, note = _load_image(path)
    notes = [note] if note else []
    used = used_note(image, path)
    if used:
        notes.insert(0, used)
    image = path
    key = None
    for k, (b, _m) in scene.images.items():
        if b == blob:
            key = k
            break
    if key is None:
        base = safe_name(os.path.splitext(os.path.basename(image))[0], "image")
        key, i = base, 2
        while key in scene.images:
            key, i = f"{base}{i}", i + 1
        scene.images[key] = (blob, mime)
        scene.meta[TEX_META] = list(scene.meta.get(TEX_META, [])) + [key]
    modes = []
    split = ""
    for o in objs:
        mode = project
        if mode == "uv" and (o.data.uvs is None or len(o.data.uvs) != o.data.n_verts):
            mode = "box"
            notes.append("no uvs, used box")
        modes.append(mode)
        before = o.data.n_verts
        if mode != "uv":
            project_uvs(scene, o, mode)
        if len(objs) == 1 and o.data.n_verts != before:
            split = f", {before:,} -> {o.data.n_verts:,} verts"
        for m in slot_materials(scene, o):   # every slot: multi-material meshes keep their parts
            m.texture = key
            m.color = (1.0, 1.0, 1.0, m.color[3])
            if o.data.colors is not None and m.use_vertex_colors:
                notes.append("vertex colors off")
            m.use_vertex_colors = False
    prune_images(scene)
    mode = modes[0] if len(set(modes)) == 1 else project
    extra = f", {', '.join(dict.fromkeys(notes))}" if notes else ""
    who = objs[0].name if len(objs) == 1 else f"{len(objs)} meshes"
    return Result(f"texture {who}: {os.path.basename(image)} {size[0]}x{size[1]} ({mode} projection{split}{extra})",
                  data={"object": objs[0].name, "objects": [o.name for o in objs], "image": key, "project": mode,
                        "size": list(size)})


# --------------------------------------------------------------------------
# world
# --------------------------------------------------------------------------

@command("world", group="color", summary="background colour and its light: world 0b0b12",
         args=[Arg("color", "color", "background colour, like navy or 0b0b12 (hex)"),
               Arg("strength", "float", "brightness 0-100: 1 = normal, 0 = black (no world light)", default=1,
                   flag=True)],
         example="world 0b0b12 --strength 0.5", aliases=["background", "bg", "sky"])
def world_cmd(scene: Scene, color, strength=1.0):
    rgba = _rgba(color)
    raw = float(strength)
    s = float(np.clip(raw, 0.0, 100.0)) if np.isfinite(raw) else 1.0
    w = dict(scene.world or {})
    w["color"] = [float(rgba[0]), float(rgba[1]), float(rgba[2])]
    w["strength"] = s
    scene.world = w
    clamp = "" if s == raw else (" (clamped)" if np.isfinite(raw) else " (not a number, used 1)")
    return Result(f"world: {_hex(rgba)}, strength {fmt_num(s)}{clamp}",
                  data={"color": _hex(rgba), "strength": s})

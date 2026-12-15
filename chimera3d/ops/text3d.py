"""text: extruded 3D letters standing on the floor (geometry in chimera3d/text.py).

Letters stand upright in the XZ plane facing -Y (readable from a front camera), are
extruded toward +Y, have their lowest point at z=0 and are centred on x (or start / end
at x=0 with --align left / right). --size is the cap height in metres.

obj.meta['text'] keeps the words and settings. Running `text NEW WORDS --name <that object>`
rebuilds it in place: settings you do not type again are kept, and the object stays where
it was (even after move / rotate / scale).

--color paints the letters; --glow gives them the neon look (they glow in their colour: the one
typed, the one they have, or neon's pink), --no-glow on glowing letters makes them matte. The
glow lives in the material, not in meta['text'], so a rebuild keeps it. A colour typed right after
--glow (or as its value: --glow=hotpink) is the colour, never a word (the registry's Arg.word_to);
--neon, --emissive, --emission and --glowing read as --glow (registry.OPTION_READS).
"""
from __future__ import annotations

import unicodedata
from typing import Optional

import numpy as np

from .. import geom
from ..registry import UNIT_WORDS, Arg, C3DError, Result, command, number
from ..scene import Obj, Scene, color_to_hex, fmt_num, parse_color
from ..text import build_text, load_font, split_lines
from .material import apply_color, apply_preset, object_name


class _DefFloat(float):
    """A default that remembers it was not typed (so edits keep earlier settings)."""

    def __str__(self):
        return fmt_num(self, 3)


class _DefStr(str):
    pass


class _DefVec(tuple):
    pass


SIZE, DEPTH, BEVEL, SPACING = _DefFloat(1.0), _DefFloat(0.2), _DefFloat(0.0), _DefFloat(0.0)
FONT, ALIGN = _DefStr("bold"), _DefStr("center")
AT = _DefVec((0.0, 0.0, 0.0))
_DEFAULTS = {"size": 1.0, "depth": 0.2, "bevel": 0.0, "spacing": 0.0, "font": "bold", "align": "center"}


APOSTROPHES = "'’‘ʼ`´"                  # dropped from names: LET'S GO -> lets_go (not let_s_go)


def _slug(words: str) -> str:
    s = "".join(ch for ch in " ".join(split_lines(words)) if ch not in APOSTROPHES)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    s = "".join(ch if ch.isalnum() else "_" for ch in s)
    while "__" in s:
        s = s.replace("__", "_")
    s = s.strip("_")
    if len(s) > 16:                       # cut at a word boundary when there is one
        cut = s.rfind("_", 0, 17)
        s = s[:cut] if cut >= 4 else s[:16].strip("_")
    return s if s and s[0].isalpha() else ("text_" + s if s else "text")


def _find_text_obj(scene: Scene, name: Optional[str]) -> Optional[Obj]:
    if not name:
        return None
    o = scene.objects.get(name)
    if o is None:
        low = {k.lower(): k for k in scene.objects}
        o = scene.objects.get(low.get(name.lower(), ""), None)
    if o is not None and o.kind == "mesh" and isinstance(o.meta.get("text"), dict):
        return o
    return None


def _clamp(v, lo, hi, default):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(v):
        return default
    return float(min(max(v, lo), hi))


def _amount(v, what: str, lo: float, hi: float, default: float, notes: list) -> float:
    """A length option: the sign is dropped, out-of-range values are clamped with a note."""
    try:
        f = abs(float(v))
    except (TypeError, ValueError):
        f = float("nan")
    if not np.isfinite(f):
        notes.append(f"--{what} was not a number, used {fmt_num(default, 3)}")
        return default
    if f < lo:
        notes.append(f"{what} raised to the {fmt_num(lo, 3)}m minimum")
    elif f > hi:
        notes.append(f"{what} cut to the {fmt_num(hi, 3)}m maximum")
    return float(min(max(f, lo), hi))


# 'text Chimera 20cm thick': words that end in a length with its unit and a lower-case word for what it measures
# set that option (display text in capitals, such as '10M DEEP', stays words; so does a number without a unit).
SIZE_WORDS = {"thick": "depth", "deep": "depth", "tall": "size", "high": "size"}


def _trailing_size(words: str):
    """'Chimera 20cm thick' -> ('Chimera', 'depth', 0.2, '20cm thick'); '... 5 mm deep' too; None otherwise."""
    toks = words.split()
    if len(toks) < 3 or toks[-1] not in SIZE_WORDS:
        return None
    for n in (1, 2):                              # '20cm thick' or '20 cm thick'
        if len(toks) < n + 2:
            break
        val = "".join(toks[-1 - n:-1])
        if UNIT_WORDS.get(val.lstrip("0123456789.,+-")) not in ("mm", "cm", "m"):
            continue
        try:
            v = number(val, "float")
        except (ValueError, OverflowError):
            continue
        return words.rsplit(None, n + 1)[0], SIZE_WORDS[toks[-1]], v, " ".join(toks[-1 - n:])
    return None


GLOW_WORDS = ("glow", "glowing", "neon")          # after quoted words, in lower case: --glow ('GLOW' is a word)


def _after_quoted(parts, color_free: bool, size_free: bool, glow_free: bool = False):
    """'text "BASS DROP" gold', 'text "LET'S GO" red 10cm': words typed as one quoted token (it holds a space),
    then words that are plainly options: a colour (--color), a length with its unit (--size, the letter
    height) and, with glow_free, a lower-case glow word (--glow: 'text "BASS DROP" glowing pink').
    -> (the words, {'color': .., 'size': .., 'glow': True, 'said': {option: (word, value or None)}}), or None
    when any word after the quoted ones is something else (they are all letters then), or nothing follows."""
    from ..registry import _color_word, length_word
    if len(parts) < 2 or " " not in str(parts[0]).strip():
        return None
    got = {"said": {}}
    for w in parts[1:]:
        t = str(w).strip()
        if color_free and "color" not in got and not t.isupper() and _color_word(t):
            got["color"] = t
            got["said"]["color"] = (t, t)
        elif size_free and "size" not in got and length_word(t):
            v = number(t, "float")
            got["size"] = v
            got["said"]["size"] = (t, fmt_num(v, 3))
        elif glow_free and "glow" not in got and t in GLOW_WORDS:
            got["glow"] = True
            got["said"]["glow"] = (t, None)
        else:
            return None
    return str(parts[0]), got


def _glows(scene: Scene, o: Obj) -> bool:
    """Do the letters glow: an emissive or neon look on their first material (--glow gives neon)?"""
    m = scene.materials.get(o.materials[0]) if o.materials else None
    return m is not None and m.preset in ("emissive", "neon") and float(m.emission_strength) > 0


def _dim(e: float) -> str:
    """Compact size text that stays readable for tiny shapes (0.004 instead of 0)."""
    e = float(e)
    if e == 0 or e >= 0.1:
        return fmt_num(e, 2 if e < 100 else 1)
    return f"{e:.3g}"


@command("text", group="text", summary="3D letters standing on the floor: text HELLO",
         args=[Arg("words", "text", "the words; '|' starts a new line. Left out with --name of a text object: "
                   "keeps its words", default=None),
               Arg("name", "str", "object name; an existing text object's name edits it", default=None, flag=True),
               Arg("size", "float", "cap height in m (height of a capital letter)", default=SIZE, flag=True),
               Arg("depth", "float", "thickness front to back in m (0 = flat)", default=DEPTH, flag=True),
               Arg("font", "str", "bold, regular, black, a .ttf/.otf file or a system font name", default=FONT,
                   flag=True),
               Arg("bevel", "float", "chamfered edge size in m (0 = sharp)", default=BEVEL, flag=True),
               Arg("align", "choice", "line alignment", default=ALIGN, choices=["center", "left", "right"], flag=True,
                   synonyms={"middle": "center", "centre": "center", "mid": "center"}),
               Arg("spacing", "float", "extra letter spacing; 0.1 = 10% of the size wider", default=SPACING,
                   flag=True),
               Arg("color", "color", "colour like white or ffcc00 (hex)", default=None, flag=True),
               Arg("glow", "bool", "the letters glow in their colour (the neon look)", default=False, flag=True,
                   word_to="color"),                  # ('--glow hotpink': the colour, read as --color hotpink)
               Arg("at", "vec3", "where the bottom centre goes (left/right end with --align)", default=AT,
                   flag=True)],
         example='text "HELLO|WORLD" --size 0.5 --depth 0.1 --color gold', aliases=["text3d", "letters"])
def text_cmd(scene: Scene, words=None, name=None, size=SIZE, depth=DEPTH, font=FONT, bevel=BEVEL, align=ALIGN,
             spacing=SPACING, color=None, glow=False, at=AT, given=frozenset()):
    existing = _find_text_obj(scene, name)
    prev = dict(existing.meta.get("text", {})) if existing is not None else {}
    parts = tuple(getattr(words, "parts", ()) or ())        # the tokens as typed (registry.TextWords)
    words = str(words or "")
    quoted = _after_quoted(parts, color is None, isinstance(size, _DefFloat), not ("glow" in given and not glow))
    taken_notes = []
    if quoted is not None:                                  # 'text "BASS DROP" gold': the colour is no letter
        words, got = quoted
        if "color" in got:
            color = got["color"]
        if "size" in got:
            size = got["size"]
        glow = glow or bool(got.get("glow"))
        taken_notes.append("read " + ", ".join(f"'{w}' as --{k}" + ("" if v is None else f" {v}")
                                               for k, (w, v) in got["said"].items()))
    if not words.strip() and existing is not None:      # 'text --name title --size 2': keep the words
        words = str(prev.get("words") or "")
    if not words.strip():
        if name and name.lower() in {k.lower() for k in scene.objects}:
            raise C3DError(f"'{name}' is not a text object, so it needs words. example: text HELLO --name {name}")
        raise C3DError("text needs some words. example: text HELLO")
    vals = {"size": size, "depth": depth, "font": font, "bevel": bevel, "align": align, "spacing": spacing}
    typed = {k: not isinstance(v, (_DefFloat, _DefStr)) for k, v in vals.items()}
    notes = list(taken_notes)
    trail = _trailing_size(words)
    if trail is not None and not typed[trail[1]]:         # 'text Chimera 20cm thick'
        words, k, v, said = trail
        vals[k], typed[k] = v, True
        notes.append(f"read '{said}' as --{k} {fmt_num(v, 3)}")

    def pick(k):
        return vals[k] if typed[k] else prev.get(k, _DEFAULTS[k])
    sz = _amount(pick("size"), "size", 0.001, 1000.0, 1.0, notes)
    dp = _amount(pick("depth"), "depth", 0.0, 100.0, 0.2, notes)
    bv_in = _amount(pick("bevel"), "bevel", 0.0, 100.0, 0.0, notes)
    bv = min(bv_in, 0.45 * dp, 0.12 * sz)
    if bv < bv_in - 1e-12:
        notes.append("no bevel on flat text: depth is 0" if dp <= 0 else
                     f"bevel limited to {fmt_num(bv, 3)}m (max 45% of depth, 12% of size)")
    sp = _clamp(pick("spacing"), -0.5, 5.0, 0.0)
    al = str(pick("align"))
    if al not in ("center", "left", "right"):
        al = "center"
    font_spec = str(pick("font"))
    fd, fnote = load_font(font_spec)
    if fnote:
        notes.append(fnote)
    mesh, info = build_text(words, fd, sz, dp, bv, al, sp)
    if info["skipped"]:
        notes.append(f"skipped {info['skipped'][:12]} (not in {fd.label})")
    if info["swapped"]:
        notes.append(f"drew {info['swapped'][:12]} without accents")
    if info["bevel_reduced"]:
        notes.append(f"bevel reduced on {info['bevel_reduced']} thin outline(s)")
    if info["truncated"]:
        notes.append("kept the first 400 characters")
    b = geom.mesh_bounds(mesh)
    ctr = (b[0] + b[1]) / 2.0
    mesh.positions = (mesh.positions.astype(np.float64) - ctr).astype(np.float32)
    anchor_local = -ctr                   # the anchor point (bottom centre / left / right, front) in local coords
    params = {"words": words, "size": sz, "depth": dp, "bevel": bv, "font": font_spec, "font_label": fd.label,
              "align": al, "spacing": sp, "lines": info["lines"], "anchor": [float(x) for x in anchor_local],
              "tris": mesh.n_faces, "verts": mesh.n_verts}
    at_typed = not isinstance(at, _DefVec)
    if at_typed:
        at_v = np.asarray(at, dtype=np.float64)
        if not np.all(np.isfinite(at_v)):
            raise C3DError("--at needs 3 numbers like 0,0,0")
    if existing is not None:
        o = existing
        M = o.local_matrix()
        if at_typed:
            anchor_world = at_v
        else:
            # the old anchor from the mesh as it is now (still right after transforms were baked in)
            ob = geom.mesh_bounds(o.data) if o.data is not None else None
            if ob is None:
                old = np.asarray(prev.get("anchor", [0.0, 0.0, 0.0]), dtype=np.float64)
            else:
                old_al = prev.get("align", "center")
                ax = {"left": ob[0][0], "right": ob[1][0]}.get(old_al, (ob[0][0] + ob[1][0]) / 2.0)
                old = np.array([ax, ob[0][1], ob[0][2]], dtype=np.float64)
            anchor_world = M[:3, :3] @ old + M[:3, 3]
        loc = anchor_world - M[:3, :3] @ anchor_local
        if o.data is not None and getattr(o.data, "colors", None) is not None:
            notes.append("old vertex colours cleared: run gradient again")
        old = o.data if o.kind == "mesh" else None
        if old is not None and "tris" in prev and (old.n_faces, old.n_verts) != (prev.get("tris"), prev.get("verts")):
            notes.append("earlier mesh edits such as decimate or noise were replaced")
        o.data = mesh
        o.location = tuple(float(x) for x in loc)
        o.meta["text"] = params
        sc = [float(x) for x in o.scale]
        if max(abs(x - 1.0) for x in sc) > 1e-6:
            notes.append(f"object scale {fmt_num(sc[0], 3)} also applies" if max(sc) - min(sc) < 1e-6 else
                         f"object scale {','.join(fmt_num(x, 3) for x in sc)} also applies")
        verb = "updated"
    else:
        base, name_note = object_name(name, _slug(words))
        if name_note:
            notes.append(name_note)
        elif name and base in scene.objects:
            notes.append(f"'{scene.objects[base].name}' is a {scene.objects[base].kind}, not text: made a new object")
        anchor_world = at_v if at_typed else np.zeros(3)
        loc = anchor_world + ctr
        o = scene.add(Obj(name=base, kind="mesh", data=mesh, location=tuple(float(x) for x in loc),
                          meta={"text": params}))
        verb = "added"
    if glow or ("glow" in given and _glows(scene, o)):    # --glow: the neon look; --no-glow on glowing letters: matte
        n = apply_preset(scene, o, "neon" if glow else "matte", color)   # (no colour: the one they have, or neon's)
        if n:
            notes.append(n)
        if not glow:
            notes.append("glow off: matte")
    elif color is not None:
        n = apply_color(scene, o, color)
        if n:
            notes.append(n)
    glowing = _glows(scene, o)
    shown = words.strip().replace("\n", "|")
    shown = shown if len(shown) <= 24 else shown[:22] + ".."
    lines = f"{info['lines']} lines, " if info["lines"] > 1 else ""
    dims = f"{_dim(info['width'])}x{_dim(info['depth'])}x{_dim(info['height'])}m"
    where = f"bottom at z={fmt_num(float(anchor_world[2]), 2)}"
    if abs(anchor_world[0]) > 1e-9 or abs(anchor_world[1]) > 1e-9:
        end = {"left": "left end", "right": "right end"}.get(al, "centre")
        where += f" ({end} at x={fmt_num(float(anchor_world[0]), 2)} y={fmt_num(float(anchor_world[1]), 2)})"
    col = ""                                       # right after the words: a reply cut short still says the colour
    if color is not None or (glow and glowing):    # (glowing: 'in glowing hotpink (#ff1493)', 'in glowing #ff10f0')
        lit = "glowing " if glowing else ""
        hx = color_to_hex(parse_color(color) if color is not None else scene.materials[o.materials[0]].color)
        named = color.strip().lower() if isinstance(color, str) else ""
        col = f" in {lit}{named} ({hx})" if named and not named.startswith("#") and named != hx else f" in {lit}{hx}"
    msg = (f"{verb} text '{o.name}' \"{shown}\"{col}: {dims}, {lines}{info['glyphs']} letters, {mesh.n_faces:,} tris, "
           f"{where}")
    if font_spec.lower() not in ("bold", "") and not fnote:
        msg += f", {fd.label}"
    if notes:
        msg += f" ({'; '.join(notes)})"
    return Result(msg, data={"name": o.name, "width": info["width"], "height": info["height"],
                             "depth": info["depth"], "lines": info["lines"], "tris": mesh.n_faces,
                             "font": fd.label, "glow": glowing})

"""Lights: one at a time (light) or a preset rig (lights).

Lights point down their local -Z axis (Blender convention), aimed with
scene.look_at_matrix3 and stored as Euler XYZ degrees. Without --at a light is placed
relative to the scene bounds (first light = key: front-right, above). Default power
follows Blender's defaults (sun 3, point 500 W, spot 800 W, area 300 W) for a 1 m
object and scales with distance squared, so big and small scenes look the same.
A rig (lights) stacks several lights, so each rig has an overall level (RIG_LEVEL) measured
so a white matte floor under studio or soft lands near 0.8 after AgX Medium High Contrast
(c3d renderer and Blender EEVEE agree within ~0.05).
Light colours take colour names and hex, light words (warm, cool, daylight, candle...) and
temperatures like 3200k (black body, linear RGB).
"""
from __future__ import annotations

import math
import shlex
from typing import List, Optional, Tuple

import numpy as np

from ..registry import Arg, C3DError, Result, command, number
from ..scene import Light, Obj, Scene, fmt_num, look_at_matrix3, matrix3_to_euler, parse_color, color_to_hex
from .material import color_word, object_name

KINDS = ["sun", "point", "spot", "area"]
DEFAULT_POWER = {"sun": 3.0, "point": 500.0, "spot": 800.0, "area": 300.0}
R_REF = math.sqrt(3.0) / 2.0          # half-diagonal of a 1 m cube: the size the defaults suit
D_REF = 3.0 * R_REF                   # default light distance for that cube
MAX_POWER = 1e7

# where successive auto-placed lights go: (role, azimuth deg from front toward +X/right, elevation, dist, power x)
AUTO_ROLES = [("key", 45.0, 35.0, 1.0, 1.0), ("fill", -60.0, 15.0, 1.1, 0.5),
              ("rim", 160.0, 45.0, 1.0, 1.0), ("top", 0.0, 80.0, 1.0, 0.6)]
ROLE_WORDS = {"key": "key", "main": "key", "keylight": "key", "fill": "fill", "filllight": "fill",
              "rim": "rim", "back": "rim", "backlight": "rim", "rimlight": "rim", "top": "top",
              "overhead": "top", "toplight": "top"}


def pick_role(scene: Scene, name: Optional[str]):
    """Placement for a new auto-placed light: the role its name says (key, fill, rim/back, top),
    else the first role no light holds yet, else the roles again turned 25 degrees."""
    lights = [o for o in scene.objects.values() if o.kind == "light"]
    want = ROLE_WORDS.get("".join(ch for ch in (name or "").lower() if ch.isalnum()))
    if want:
        r = next(r for r in AUTO_ROLES if r[0] == want)
        return r[0], r[1], r[2], r[3], r[4]
    taken = {o.meta.get("role") for o in lights}
    for r in AUTO_ROLES:
        if r[0] not in taken:
            return r
    n = len(lights)
    r = AUTO_ROLES[n % len(AUTO_ROLES)]
    return r[0], r[1] + 25.0 * (n // len(AUTO_ROLES)), r[2], r[3], r[4]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def scene_frame(scene: Scene) -> Tuple[np.ndarray, float]:
    """(centre, radius) of the visible geometry; a 1 m cube standing on the floor if empty."""
    b = scene.bounds()
    if b is None:
        lo, hi = np.array([-0.5, -0.5, 0.0]), np.array([0.5, 0.5, 1.0])
    else:
        lo, hi = np.asarray(b[0], dtype=np.float64), np.asarray(b[1], dtype=np.float64)
    c = (lo + hi) / 2.0
    r = max(0.5 * float(np.linalg.norm(hi - lo)), 0.05)
    return c, r


def direction(az_deg: float, el_deg: float) -> np.ndarray:
    """Unit vector from the subject toward the light. az 0 = front (-Y), 90 = right (+X),
    180 = back; el = degrees above the horizon."""
    az, el = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])


def aim_euler(pos, target) -> Tuple[float, float, float]:
    """Euler XYZ (deg) that points local -Z from pos to target."""
    e = matrix3_to_euler(look_at_matrix3(pos, target))
    return tuple(0.0 if abs(a) < 1e-9 else float(a) for a in e)  # type: ignore[return-value]


def _nice(x: float) -> float:
    if x <= 0:
        return 0.0
    d = 2 - int(math.floor(math.log10(x)))
    return float(round(x, max(d, 0) if x < 1000 else d))


def auto_power(kind: str, dist: float, factor: float = 1.0) -> float:
    if kind == "sun":
        return _nice(DEFAULT_POWER["sun"] * factor)
    return _nice(min(MAX_POWER, DEFAULT_POWER[kind] * factor * max(dist, 0.05) ** 2 / D_REF ** 2))


def where_words(pos, target) -> str:
    d = np.asarray(pos, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    h = math.hypot(d[0], d[1])
    el = math.degrees(math.atan2(d[2], h)) if (h > 1e-9 or abs(d[2]) > 1e-9) else 0.0
    if h < 1e-6:
        side = ""
    else:
        az = math.degrees(math.atan2(d[0], -d[1]))
        names = ["front", "front-right", "right", "back-right", "back", "back-left", "left", "front-left"]
        side = names[int(((az + 22.5) % 360) // 45)]
    vert = "above" if el > 20 else ("below" if el < -20 else "level")
    if not side:
        return "straight " + vert
    return f"{side} {vert}"


def _v3(v, nd: int = 2) -> str:
    return ",".join(fmt_num(x, nd) for x in v)


def _resolve_aim(scene: Scene, aim, fallback) -> Tuple[np.ndarray, str, object]:
    """aim: None | object name | 'x,y,z' -> (point, words, meta value)."""
    if aim is None or str(aim).strip().lower() in ("", "scene", "center", "centre", "auto"):
        return np.asarray(fallback, dtype=np.float64), _v3(fallback), "scene"
    s = str(aim).strip()
    parts = s.strip("()[]{}").replace(",", " ").replace(";", " ").split()
    nums = []
    for x in parts:
        try:
            nums.append(number(x, "float"))          # 2, 2m, 50cm, 5mm
        except (ValueError, OverflowError):
            break
    if len(nums) == len(parts) == 3 and all(math.isfinite(v) for v in nums):
        p = np.array(nums)
        return p, _v3(p), [float(x) for x in p]
    if len(nums) == len(parts) and s not in scene.objects:
        raise C3DError(f"--aim: give an object name or 3 numbers x,y,z like 0,0,1 (got '{s}')")
    o = scene.get(s)
    b = scene.bounds(o, geometry_only=False)
    p = (b[0] + b[1]) / 2.0 if b is not None else np.asarray(o.location, dtype=np.float64)
    return p, f"'{o.name}' ({_v3(p)})", o.name


def _stored_aim(scene: Scene, o: Obj, fallback) -> Tuple[np.ndarray, str]:
    a = o.meta.get("aim", "scene")
    if isinstance(a, (list, tuple)) and len(a) == 3:
        return np.asarray(a, dtype=np.float64), _v3(a)
    if isinstance(a, str) and a != "scene" and a in scene.objects:
        b = scene.bounds(scene.objects[a], geometry_only=False)
        if b is not None:
            p = (b[0] + b[1]) / 2.0
            return p, f"'{a}' ({_v3(p)})"
    return np.asarray(fallback, dtype=np.float64), _v3(fallback)


def _clamp_power(p) -> float:
    p = float(np.nan_to_num(float(p), nan=0.0))
    return float(min(abs(p), MAX_POWER))


AUTO_WORDS = ("auto", "default", "none", "")


def parse_power(v) -> Tuple[Optional[float], bool]:
    """'auto' -> (None, False); 1000, '1000w', '2kw' -> (watts, False); '50%' -> (0.5, True),
    a fraction of the default (new light) or of the current power (edit)."""
    if v is None:
        return None, False
    if isinstance(v, (int, float)):
        f = float(v)
        return (f if math.isfinite(f) else None), False
    s = str(v).strip().lower().replace(" ", "")
    if s in AUTO_WORDS:
        return None, False
    rel, mult = s.endswith("%"), 1.0
    if rel:
        s = s[:-1]
    elif s.endswith("kw"):
        s, mult = s[:-2], 1000.0
    elif s.endswith("w"):
        s = s[:-1]
    try:
        f = float(s) * mult
    except ValueError:
        raise C3DError(f"power: '{v}' is not a number. Use watts like 1000, 2kw, 50% (of the default) or auto")
    if not math.isfinite(f):
        return None, False
    return (abs(f) / 100.0 if rel else f), rel


def _opt_float(v, what: str) -> Optional[float]:
    """Optional number option: 'auto' (or left out) -> None; 0.5, 50cm, 5mm (metres), 45deg, 45° -> float;
    nan / inf -> None; other words say what to type."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        f = float(v)
    else:
        s = str(v).strip().lower()
        if s in AUTO_WORDS:
            return None
        try:
            f = number(s, "float")
        except (ValueError, OverflowError):
            try:
                f = float(s)                        # nan / inf: auto, as before
            except ValueError:
                f = 0.0
            if math.isfinite(f):
                raise C3DError(f"{what}: '{v}' is not a number. Use a number like 0.5, 50cm or 45, or auto")
    return f if math.isfinite(f) else None


# light colours by temperature: words a person uses for light, and kelvin like 3200k
TEMP_WORDS = {"candle": 1900, "candlelight": 1900, "fire": 1900, "firelight": 1900, "sunset": 2500,
              "sunrise": 2500, "golden": 2700, "incandescent": 2700, "bulb": 2700, "warm": 3000,
              "warmwhite": 3000, "tungsten": 3200, "halogen": 3200, "neutral": 4500, "neutralwhite": 4500,
              "daylight": 5600, "day": 5600, "sunlight": 5600, "noon": 5600, "flash": 5600, "overcast": 6500,
              "cool": 7500, "coolwhite": 7500, "cold": 8500, "moonlight": 8500, "moon": 8500, "shade": 9000}


def kelvin_rgb(k: float) -> Tuple[float, float, float]:
    """Black-body colour of temperature k (linear Rec.709 RGB, brightest channel 1).
    Planckian locus by Kim et al. (2002), CIE xy -> XYZ -> linear sRGB."""
    t = float(min(max(k, 1667.0), 25000.0))
    if t <= 4000.0:
        x = -0.2661239e9 / t ** 3 - 0.2343589e6 / t ** 2 + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / t ** 3 + 2.1070379e6 / t ** 2 + 0.2226347e3 / t + 0.240390
    if t <= 2222.0:
        y = -1.1063814 * x ** 3 - 1.34811020 * x ** 2 + 2.18555832 * x - 0.20219683
    elif t <= 4000.0:
        y = -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x ** 3 - 5.87338670 * x ** 2 + 3.75112997 * x - 0.37001483
    X, Y, Z = x / y, 1.0, (1.0 - x - y) / y
    rgb = np.array([3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z,
                    -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z,
                    0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z])
    rgb = np.clip(rgb, 0.0, None)
    rgb /= max(float(rgb.max()), 1e-12)
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]))


TEMP_NAME_WORDS = ("warm", "warmwhite", "cool", "coolwhite", "neutral", "daylight", "tungsten", "candle",
                   "candlelight")


def _is_temperature(word) -> bool:
    """A light temperature typed where the name goes: 3200k, 5600K, warm, cool, daylight..."""
    s = str(word or "").strip().lower()
    if s in TEMP_NAME_WORDS:
        return True
    if len(s) > 1 and s.endswith("k"):
        try:
            return 500.0 <= float(s[:-1]) <= 40000.0
        except ValueError:
            return False
    return False


def light_rgb(spec) -> Tuple[Tuple[float, float, float], str]:
    """A light colour -> (linear rgb, label). Takes colours (red, #ffd0a0, 1,0.8,0.6), light words
    (warm, cool, daylight, candle, tungsten...) and temperatures like 3200k."""
    s = "".join(ch for ch in str(spec).strip().lower() if ch.isalnum() or ch == ".")
    k = TEMP_WORDS.get(s)
    if k is None and len(s) > 1 and s.endswith("k"):
        try:
            k = float(s[:-1])
        except ValueError:
            k = None
    if k is not None and math.isfinite(k) and k > 0:
        k = float(min(max(k, 1000.0), 25000.0))
        return kelvin_rgb(k), f"{int(round(k))}K"
    try:
        return _rgb(spec), ""
    except C3DError:
        raise C3DError(f"bad light colour '{spec}'. Use a colour (white, orange, ffd0a0), warm, cool, "
                       "daylight, candle, or a temperature like 3200k")


def _rgb(color) -> Tuple[float, float, float]:
    c = parse_color(color)
    return (float(c[0]), float(c[1]), float(c[2]))


def _power_words(kind: str, p: float) -> str:
    return f"strength {fmt_num(p)}" if kind == "sun" else f"{fmt_num(p, 1)}W"


def make_light(scene: Scene, name: str, kind: str, pos, target, power: float, color=(1.0, 1.0, 1.0),
               size: Optional[float] = None, angle: Optional[float] = None, aim_meta="scene") -> Obj:
    """Create and add a light aimed at target. Returns the object (name may be uniquified)."""
    _c, r = scene_frame(scene)
    pos = np.asarray(pos, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    dist = float(np.linalg.norm(pos - target))
    L = Light(kind=kind, color=tuple(float(x) for x in color), power=float(power))
    if size is None:
        size = max(0.25, round(r, 2)) if kind == "area" else round(0.25 * max(r / R_REF, 0.2), 3)
    L.size = float(size)
    if kind == "spot":
        L.spot_angle = float(angle) if angle is not None else float(
            np.clip(math.degrees(2.0 * math.atan(1.25 * r / max(dist, 1e-6))), 15.0, 120.0))
    o = Obj(name=name, kind="light", data=L, location=tuple(float(x) for x in pos),
            rotation=aim_euler(pos, target), meta={"aim": aim_meta, "aim_at": [float(x) for x in target]})
    return scene.add(o)


GEOMETRY = ("mesh", "points", "splats")


def box_around(scene: Scene, p) -> Optional[Tuple[Obj, np.ndarray, np.ndarray]]:
    """The visible part whose world box holds point p (its faces too: a light at a ball's lowest point, 0,0,0, is in
    it), the smallest if several -> (it, lo, hi): a light or a camera put inside a mesh. Never a flat part (a floor
    plane's box has no thickness) and never for a point outside every box."""
    p = np.asarray(p, dtype=np.float64)
    best = None
    for o in scene.objects.values():
        if not o.visible or o.kind not in GEOMETRY:
            continue
        b = scene.bounds(o)
        if b is None:
            continue
        lo, hi = np.asarray(b[0], dtype=np.float64), np.asarray(b[1], dtype=np.float64)
        ext = hi - lo
        eps = 1e-9 * max(1.0, float(ext.max()))
        if float(ext.min()) <= 1e-6 * max(1.0, float(ext.max())) or \
                not (np.all(p >= lo - eps) and np.all(p <= hi + eps)):
            continue
        vol = float(np.prod(ext))
        if best is None or vol < best[0]:
            best = (vol, o, lo, hi)
    return None if best is None else best[1:]


def z_span(lo, hi) -> str:
    """'z 0..0.6': the heights a box spans, for a note."""
    return f"z {fmt_num(float(lo[2]), 2)}..{fmt_num(float(hi[2]), 2)}"


def _aim_distance(scene: Scene, o: Obj) -> Optional[float]:
    """How far a light is from where a command last aimed it (meta['aim_at']; else, from older files, stored_target),
    or None when nothing is stored."""
    pos = np.asarray(scene.world_matrix(o)[:3, 3], dtype=np.float64)
    a = o.meta.get("aim_at") if isinstance(o.meta, dict) else None
    try:
        target = np.asarray(a, dtype=np.float64) if isinstance(a, (list, tuple)) and len(a) == 3 else None
    except (TypeError, ValueError):
        target = None
    if target is None or not np.all(np.isfinite(target)):
        got = stored_target(scene, o)
        if got is None:
            return None
        target = got[0]
    return float(np.linalg.norm(pos - target))


def auto_share(scene: Scene, o: Obj) -> Optional[float]:
    """The share of auto_power a light has when light picked its power on its own (no --power typed) for how far it
    is from where it was aimed: 1, or its role's (an auto-placed fill gets half) -> that share, so a line that
    re-places it gives it the power for there (repower). None for a power that was typed, a rig's (lights) and a sun
    (its strength has no distance)."""
    if o.kind != "light" or o.data is None or o.data.kind not in DEFAULT_POWER or o.data.kind == "sun":
        return None
    d = _aim_distance(scene, o)
    if d is None or not math.isfinite(d):
        return None
    role = o.meta.get("role") if isinstance(o.meta, dict) else None
    power = float(o.data.power)
    for f in [1.0] + [r[4] for r in AUTO_ROLES if r[0] == role and r[4] != 1.0]:
        auto = auto_power(o.data.kind, d, f)
        if abs(power - auto) <= 1e-6 * max(1.0, auto):
            return f
    return None


def repower(scene: Scene, o: Obj, share: Optional[float]) -> Optional[str]:
    """After a light whose power light picked on its own (share: auto_share before the change) was re-placed or
    re-aimed: the power for how far it is from its target now (a light added there gets it) -> its words ('627W'),
    None when that is the power it has (or share is None: a power typed stays)."""
    if share is None or o.kind != "light" or o.data is None or o.data.kind == "sun":
        return None
    d = _aim_distance(scene, o)
    if d is None or not math.isfinite(d):
        return None
    new = auto_power(o.data.kind, d, share)
    if abs(new - float(o.data.power)) <= 1e-6 * max(1.0, new):
        return None
    o.data.power = new
    return _power_words(o.data.kind, new)


def inside_note(scene: Scene, o: Obj) -> Optional[str]:
    """A light (not a sun: it has no place, only a way) whose point is inside a part's box: 'main is inside product
    (z 0..0.6): it lights it from inside. above it: light spot main --at 0,0,2.6 --aim product' (2 m over its top,
    aimed at it: the line re-places the light, and one whose power light picked gets the power for there: repower).
    None when it is outside every box."""
    if o.kind != "light" or o.data is None or o.data.kind == "sun":
        return None
    hit = box_around(scene, scene.world_matrix(o)[:3, 3])
    if hit is None:
        return None
    x, lo, hi = hit
    at = np.array([(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, float(hi[2]) + 2.0])
    line = f"light {o.data.kind} {shlex.quote(o.name)} --at {_v3(at)} --aim {shlex.quote(x.name)}"
    return f"{o.name} is inside {x.name} ({z_span(lo, hi)}): it lights it from inside. above it: {line}"


def stored_target(scene: Scene, o: Obj) -> Optional[Tuple[np.ndarray, str]]:
    """Where a light or a camera was aimed (meta['aim']: an object, whose centre may have moved since, a point, or
    'scene', a light's scene centre) -> (the point, words: "'product' (0,0,0.3)"), else None."""
    a = o.meta.get("aim") if isinstance(o.meta, dict) else None
    if isinstance(a, (list, tuple)) and len(a) == 3:
        try:
            p = np.asarray(a, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        return (p, _v3(p)) if np.all(np.isfinite(p)) else None
    if isinstance(a, str) and a in scene.objects and a != o.name:
        if o.kind == "camera":
            from .camera import _aim_point                  # (a camera aims at a part's middle, low)
            p = _aim_point(scene, a)
        else:
            b = scene.bounds(scene.objects[a], geometry_only=False)
            if b is None:
                return None
            p = (b[0] + b[1]) / 2.0
        return np.asarray(p, dtype=np.float64), f"'{a}' ({_v3(p)})"
    if a == "scene" and o.kind == "light":
        p = scene_frame(scene)[0]
        return p, _v3(p)
    return None


def aimed_at(scene: Scene, o: Obj, target, tol_deg: float = 2.0) -> bool:
    """A light or camera points at target (its own -z, the way both look, within tol_deg)."""
    m = scene.world_matrix(o)
    d = np.asarray(target, dtype=np.float64) - m[:3, 3]
    f = m[:3, :3] @ np.array([0.0, 0.0, -1.0])
    n = float(np.linalg.norm(d)) * float(np.linalg.norm(f))
    return n > 1e-12 and float(np.dot(d, f)) / n >= math.cos(math.radians(tol_deg))


def aim_before(scene: Scene, o: Obj) -> Optional[Tuple[np.ndarray, str]]:
    """Before a light or a still camera moves: what it was aimed at, when it points there now -> (the point to aim at
    after the move: the object's centre now, or the point; words). It points where a command last aimed it
    (meta['aim_at']; else, from older files, stored_target). None when nothing is stored, it was turned away since
    (it keeps its turn), it is a camera with a camera move, or a parented one."""
    if o.kind not in ("light", "camera") or o.parent or o.data is None or \
            (o.kind == "camera" and getattr(o.data, "anim", None) is not None):
        return None
    got = stored_target(scene, o)
    a = o.meta.get("aim_at") if isinstance(o.meta, dict) else None
    try:
        last = np.asarray(a, dtype=np.float64) if isinstance(a, (list, tuple)) and len(a) == 3 else None
    except (TypeError, ValueError):
        last = None
    if last is not None and np.all(np.isfinite(last)):
        if not aimed_at(scene, o, last):
            return None
        named = isinstance(o.meta.get("aim"), str) and o.meta.get("aim") in scene.objects
        return got if got is not None and named else (last, _v3(last))
    return got if got is not None and aimed_at(scene, o, got[0]) else None


def reaim(scene: Scene, o: Obj, target) -> bool:
    """After a move: turn a light or a camera to look at target again from where it is now (False when it sits on
    it)."""
    pos = np.asarray(scene.world_matrix(o)[:3, 3], dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if float(np.linalg.norm(target - pos)) < 1e-6:
        return False
    if o.kind == "camera":
        from .camera import _place
        _place(scene, o, pos, target)
    else:
        o.rotation = aim_euler(pos, target)
    o.meta["aim_at"] = [float(v) for v in target]
    return True


# --------------------------------------------------------------------------
# light
# --------------------------------------------------------------------------

class _Default(str):
    """A default value that remembers it was not typed (so editing a light keeps its settings)."""


WHITE, SCENE_AIM, AT_AUTO = _Default("white"), _Default("scene"), _Default("x,y,z")

# --side: where around the scene a new light goes (azimuth from the front toward +x/right, elevation; None =
# the role's own), at the distance the role uses: 'light spot key --side left', 'light area key warm left'
SIDES = {"front": (0.0, None), "front-right": (45.0, None), "right": (90.0, None), "back-right": (135.0, None),
         "back": (180.0, None), "back-left": (-135.0, None), "left": (-90.0, None), "front-left": (-45.0, None),
         "above": (None, 80.0), "below": (None, -35.0)}
SIDE_WORDS = {"behind": "back", "rear": "back", "top": "above", "overhead": "above", "over": "above",
              "up": "above", "under": "below", "underneath": "below", "beneath": "below", "low": "below",
              "right-front": "front-right", "left-front": "front-left", "right-back": "back-right",
              "left-back": "back-left", "frontleft": "front-left", "frontright": "front-right",
              "backleft": "back-left", "backright": "back-right"}


def _side(word) -> Optional[str]:
    """A side word ('left', 'behind', 'overhead') -> a SIDES key, else None."""
    w = str(word or "").strip().lower().replace("_", "-")
    return w if w in SIDES else SIDE_WORDS.get(w)


def _light_color_word(tok) -> bool:
    """A colour or light word typed alone after a light's name ('light spot key red', '... warm'): --color."""
    return color_word(tok) or _is_temperature(tok)


@command("light", group="light", summary="add or edit a light aimed at the scene: light spot key",
         args=[Arg("kind", "choice", "light type", choices=KINDS),
               Arg("name", "str", "light name; an existing light's name edits that light", default=None),
               Arg("power", "str", "watts like 1000 or 2kw (sun: strength), 50% = half the default. "
                   "auto = Blender default scaled to the scene", default="auto", flag=True),
               Arg("color", "str", "colour like orange or ffd0a0 (hex), warm, cool, daylight, or 3200k",
                   default=WHITE, flag=True, accepts=_light_color_word),
               Arg("at", "vec3", "position x,y,z; left out: placed around the scene (first light front-right "
                   "above)", default=AT_AUTO, flag=True),
               Arg("aim", "str", "object name or x,y,z to point at", default=SCENE_AIM, flag=True),
               Arg("size", "str", "soft radius / area light width in m", default="auto", flag=True),
               Arg("angle", "str", "spot cone angle in degrees (5-170)", default="auto", flag=True),
               Arg("side", "choice", "where around the scene instead of --at: left, right, front, back, above ...",
                   default=None, choices=list(SIDES), flag=True, synonyms=SIDE_WORDS)],
         example="light spot key --power 1000 --color warm", aliases=["lamp"])
def light_cmd(scene: Scene, kind, name=None, power="auto", color=WHITE, at=AT_AUTO, aim=SCENE_AIM, size="auto",
              angle="auto", side=None):
    ctr, r = scene_frame(scene)
    notes: List[str] = []
    taken0 = {k.lower() for k in scene.objects}
    if name and side is None and _side(name) and str(name).lower() not in taken0 and \
            "".join(ch for ch in str(name).lower() if ch.isalnum()) not in ROLE_WORDS:   # 'light sun left'
        side, name = _side(name), None             # (a role's name stays a name: 'light spot back' is the rim)
        notes.append(f"took '{side}' as --side")
    pw_val, pw_rel = parse_power(power)
    sz_val = _opt_float(size, "size")
    ang_val = _opt_float(angle, "angle")
    at_given = not isinstance(at, str)
    if at_given and not np.all(np.isfinite(np.asarray(at, dtype=np.float64))):
        raise C3DError("--at needs 3 numbers like 2,-2,3")
    color_given = color is not None and not isinstance(color, _Default) and \
        str(color).strip().lower() not in ("auto", "default", "")
    rgb, clabel = light_rgb(color) if color_given else ((1.0, 1.0, 1.0), "")
    aim = None if aim is None or isinstance(aim, _Default) else aim
    taken = {k.lower() for k in scene.objects}
    if name and not color_given and _is_temperature(name) and \
            str(name).lower() not in taken:    # 'light area 3200k' / 'light spot warm'
        rgb, clabel = light_rgb(name)
        notes.append(f"took '{name}' as --color")
        color_given, name = True, None
    if name and pw_val is None and any(ch.isdigit() for ch in str(name)):
        try:                                   # 'light point 1000' / '2kw': a number where the name goes
            v, rel = parse_power(name)
        except C3DError:
            v, rel = None, False
        if v is not None:
            pw_val, pw_rel, name = v, rel, None
            notes.append("took the number as --power")
    if name and not color_given and color_word(name) and \
            str(name).lower() not in taken:    # 'light spot red': a colour, not a white light named red
        rgb, clabel = light_rgb(name)
        notes.append(f"took '{name}' as --color")
        color_given, name = True, None
    if pw_val is not None and not pw_rel and abs(pw_val) > MAX_POWER:
        notes.append(f"power cut to the {MAX_POWER:,.0f}W maximum")
    existing = None
    if name:
        low = {k.lower(): k for k in scene.objects}
        hit = scene.objects.get(name) or (scene.objects.get(low[name.lower()]) if name.lower() in low else None)
        if hit is not None and hit.kind == "light":
            existing = hit
        elif hit is not None:
            notes.append(f"'{hit.name}' is a {hit.kind}, so the light got its own name")
            name = f"{name}_light"
    if side is not None and at_given:
        notes.append("--at given: --side left out")
        side = None
    if existing is not None:
        if side is not None:                   # the same distance from what it aims at, on that side
            tgt, _ = _stored_aim(scene, existing, ctr) if aim is None else _resolve_aim(scene, aim, ctr)[:2]
            dist0 = float(np.linalg.norm(np.asarray(existing.location, dtype=np.float64) - tgt)) or 3.0 * r
            d = np.asarray(existing.location, dtype=np.float64) - tgt
            az0 = math.degrees(math.atan2(d[0], -d[1])) if math.hypot(d[0], d[1]) > 1e-9 else 45.0
            el0 = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
            sa, se = SIDES[side]
            at, at_given = tgt + dist0 * direction(az0 if sa is None else sa, el0 if se is None else se), True
        return _edit_light(scene, existing, kind, pw_val, pw_rel, rgb if color_given else None, clabel,
                           at if at_given else None, aim, sz_val, ang_val, ctr, notes)

    # ---- new light ----
    target, tdesc, meta = _resolve_aim(scene, aim, ctr)
    role, az, el, dfac, pfac = pick_role(scene, name)
    if at_given:
        pos = np.asarray(at, dtype=np.float64)
        pfac = 1.0
        role = None
    else:
        if side is not None:                   # 'light area key --side left': the role's distance, that side
            sa, se = SIDES[side]               # (at most 45 degrees up, so it is plainly on that side)
            az, el = (az if sa is None else sa), (min(el, 45.0) if se is None else se)
        if kind == "sun" and side is None:
            el = min(80.0, el + 15.0)
        pos = target + 3.0 * r * dfac * direction(az, el)
    dist = float(np.linalg.norm(pos - target))
    if dist < 1e-6:
        raise C3DError("the light sits on the point it aims at. Give --at somewhere else or --aim another object")
    if pw_val is None:
        pw = auto_power(kind, dist, pfac)
    elif pw_rel:
        pw = _nice(min(MAX_POWER, auto_power(kind, dist, pfac) * pw_val))
    else:
        pw = _clamp_power(pw_val)
    sz = max(0.0, sz_val) if sz_val is not None else None
    ang = float(np.clip(ang_val, 5.0, 170.0)) if ang_val is not None else None
    nm, name_note = object_name(name, kind)
    if name_note:
        notes.append(name_note)
    o = make_light(scene, nm, kind, pos, target, pw, rgb, sz, ang, meta)
    if role:
        o.meta["role"] = role
    place = "" if at_given else f" ({where_words(pos, target)})"
    if kind == "sun":
        msg = f"added sun '{o.name}' strength {fmt_num(pw)} from {where_words(pos, target)}, aimed at {tdesc}"
    else:
        msg = f"added {kind} light '{o.name}' {_power_words(kind, pw)} at {_v3(pos)}{place}, aimed at {tdesc}"
    if kind == "spot":
        msg += f", cone {fmt_num(o.data.spot_angle, 0)} deg"
    if color_given:
        msg += f", {clabel + ' ' if clabel else ''}{color_to_hex(rgb)}"
    if notes:
        msg += f" ({'; '.join(notes)})"
    inside = inside_note(scene, o)
    if inside:
        msg += f". {inside}"
    return Result(msg, data={"name": o.name, "kind": kind, "power": pw, "location": [float(x) for x in pos],
                             "target": [float(x) for x in target], "role": role})


def _edit_light(scene, o, kind, pw_val, pw_rel, rgb, clabel, at, aim, size, angle, ctr, notes):
    """Change only what was typed. Everything is checked before the light is touched. A light re-placed or re-aimed
    whose power light picked on its own gets the power for how far it is now ('627W for its new distance': repower);
    a power typed stays."""
    L = o.data
    changes: List[str] = []
    kind_changed = kind != L.kind
    share = auto_share(scene, o)                # (before anything moves: was its power light's own?)
    pos = np.asarray(at if at is not None else o.location, dtype=np.float64)
    if aim is not None:
        target, tdesc, meta = _resolve_aim(scene, aim, ctr)
    else:
        target, tdesc = _stored_aim(scene, o, ctr)
        meta = None
    dist = float(np.linalg.norm(pos - target))
    reaim = aim is not None or at is not None
    if reaim and dist < 1e-6:
        raise C3DError("the light sits on the point it aims at. Give --at somewhere else or --aim another object")
    # ---- apply ----
    if kind_changed:
        changes.append(f"{L.kind} -> {kind}")
        L.kind = kind
    if at is not None:
        o.location = tuple(float(x) for x in pos)
        changes.append(f"at {_v3(o.location)}")
    if meta is not None:
        o.meta["aim"] = meta
    if reaim:
        o.rotation = aim_euler(pos, target)
        o.meta["aim_at"] = [float(x) for x in target]
        changes.append(f"aimed at {tdesc}")
    if pw_val is not None:
        L.power = _nice(min(MAX_POWER, L.power * pw_val)) if pw_rel else _clamp_power(pw_val)
        changes.append(_power_words(L.kind, L.power))
    elif kind_changed:                  # 500 W means nothing to a sun: re-default for the new kind
        L.power = auto_power(L.kind, dist)
        changes.append(_power_words(L.kind, L.power))
    elif reaim:                         # (light's own power, picked for where it was: the one for here now)
        now = repower(scene, o, share)
        if now:
            changes.append(f"{now} for its new distance")
    if rgb is not None:
        L.color = tuple(float(x) for x in rgb)
        changes.append(f"{clabel + ' ' if clabel else ''}{color_to_hex(L.color)}")
    if size is not None:
        L.size = max(0.0, float(size))
        changes.append(f"size {fmt_num(L.size)}")
    if angle is not None:
        L.spot_angle = float(np.clip(float(angle), 5.0, 170.0))
        changes.append(f"cone {fmt_num(L.spot_angle, 0)} deg")
    if not changes:
        return Result(f"light '{o.name}' unchanged: {L.kind} {_power_words(L.kind, L.power)} at {_v3(o.location)}. "
                      f"Give --power, --color, --at or --aim to change it", changed=False,
                      data={"name": o.name})
    extra = f" ({'; '.join(notes)})" if notes else ""
    inside = inside_note(scene, o) if at is not None else None      # (re-placed: said where it went)
    if inside:
        extra += f". {inside}"
    return Result(f"light '{o.name}': {', '.join(changes)}{extra}",
                  data={"name": o.name, "kind": L.kind, "power": L.power,
                        "location": [float(x) for x in o.location]})


# --------------------------------------------------------------------------
# lights (preset rigs)
# --------------------------------------------------------------------------

# (name, kind, azimuth, elevation, distance x, power x kind default, colour, spot angle, size x radius)
RIGS = {
    "studio": [("key", "area", 40, 35, 1.0, 1.4, "#fff1e0", None, 1.0),
               ("fill", "area", -55, 15, 1.2, 0.5, "#e6eeff", None, 1.4),
               ("rim", "spot", 165, 40, 1.0, 1.0, "#ffffff", None, None)],
    "soft": [("top", "area", 0, 80, 1.0, 1.6, "#ffffff", None, 2.0),
             ("front", "area", 0, 20, 1.2, 0.8, "#fffaf2", None, 2.0),
             ("side", "area", -90, 10, 1.2, 0.4, "#eef3ff", None, 1.5)],
    "rim": [("rim_left", "spot", -140, 30, 1.0, 1.5, "#cfe0ff", None, None),
            ("rim_right", "spot", 140, 30, 1.0, 1.5, "#ffffff", None, None),
            ("fill", "point", 0, 10, 1.3, 0.15, "#ffffff", None, None)],
    "club": [("spot_magenta", "spot", -55, 35, 1.0, 1.6, "#ff00cc", 30, None),
             ("spot_cyan", "spot", 55, 35, 1.0, 1.6, "#00e5ff", 30, None),
             ("spot_purple", "spot", 180, 55, 1.0, 1.8, "#8a2be2", 35, None),
             ("spot_blue", "spot", 0, 70, 1.1, 1.0, "#1f51ff", 40, None),
             ("fill", "point", 20, 5, 1.4, 0.1, "#ff66cc", None, None)],
    "neon": [("neon_pink", "area", -80, 10, 0.7, 1.4, "#ff10f0", None, 0.6),
             ("neon_blue", "area", 80, 10, 0.7, 1.4, "#1f51ff", None, 0.6),
             ("neon_rim", "spot", 180, 40, 1.0, 1.2, "#bc13fe", 40, None)],
    "sunset": [("sun", "sun", -150, 8, 1.0, 0.9, "#ff8c42", None, None),
               ("sky", "area", 30, 45, 1.3, 0.5, "#7d8fe8", None, 2.0),
               ("bounce", "point", 10, 5, 1.2, 0.15, "#ffb37a", None, None)],
    "dark": [("key", "spot", 20, 65, 1.0, 0.6, "#fff4e8", 30, None),
             ("rim", "point", 180, 20, 1.0, 0.2, "#3355ff", None, None)],
    "off": [],
}
# Overall level of each rig: every light's automatic power x this. Calibrated with the c3d renderer
# (AgX Medium High Contrast, exposure 0, which matches Blender Cycles/EEVEE): a white matte floor 6 m
# wide with a grey 1 m cube on it, seen from the front, lands at about 0.8 under studio and soft
# (they used to blow it out to 1.0), about 0.7 under rim and sunset, darker under the coloured and
# moody rigs so their colours stay saturated. Mid-grey objects then render mid-grey (~0.45-0.5).
# The light irradiance at the scene centre does not depend on the scene size (power ~ distance^2).
RIG_LEVEL = {"studio": 0.15, "soft": 0.10, "rim": 0.15, "club": 0.08, "neon": 0.2, "sunset": 0.7, "dark": 0.1}
RIG_WORLD = {"club": ("#020205", 1.0), "neon": ("#030308", 1.0), "dark": ("#000000", 1.0),
             "sunset": ("#2a1e3a", 0.6)}
RIG_WORDS = {"studio": "3-point key/fill/rim", "soft": "big soft boxes", "rim": "back rim lights",
             "club": "coloured spots", "neon": "pink/blue side glow", "sunset": "low warm sun + sky",
             "dark": "one moody top spot"}


@command("lights", group="light", summary="replace all lights with a preset rig: lights club",
         args=[Arg("preset", "choice", "the rig (off removes every light)", choices=list(RIGS),
                   synonyms={"party": "club", "disco": "club"})],
         example="lights studio", aliases=["lighting"])
def lights_cmd(scene: Scene, preset):
    old = [o.name for o in scene.objects.values() if o.kind == "light"]
    for n in old:
        scene.remove(n)
    if preset == "off":
        return Result(f"lights off: removed {len(old)} light{'s' if len(old) != 1 else ''}",
                      data={"removed": old, "added": []})
    ctr, r = scene_frame(scene)
    made = []
    for nm, kind, az, el, dfac, pfac, hexc, ang, sfac in RIGS[preset]:
        pos = ctr + 3.0 * r * dfac * direction(az, el)
        dist = float(np.linalg.norm(pos - ctr))
        pw = auto_power(kind, dist, pfac * RIG_LEVEL.get(preset, 1.0))
        size = max(0.25, round(r * sfac, 2)) if sfac else None
        o = make_light(scene, nm, kind, pos, ctr, pw, _rgb(hexc), size, ang, "scene")
        o.meta["role"] = nm
        made.append(o.name)
    msg = f"lights {preset}: {len(made)} lights, {RIG_WORDS[preset]} ({', '.join(made)})"
    if old:
        msg += f", removed {len(old)} old"
    if preset in RIG_WORLD:
        hx, s = RIG_WORLD[preset]
        c = parse_color(hx)
        w = dict(scene.world or {})
        w["color"] = [float(c[0]), float(c[1]), float(c[2])]
        w["strength"] = float(s)
        scene.world = w
        msg += f"\nworld set to {hx} for contrast (change with: world <color>)"
    return Result(msg, data={"removed": old, "added": made, "preset": preset})

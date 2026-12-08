"""Materials, lights, shadows and tone mapping for the Chimera3D preview renderer.

Light units follow Blender (Cycles), so scene values look the way they would there:

* sun: strength S is irradiance in W/m^2; a white matte surface facing it has radiance S/pi
* point and spot: power P in W, intensity P/(4 pi) W/sr, inverse-square falloff; the spot
  cone uses Blender's smoothstep blend
* area: power P in W, one-sided Lambert emitter, on-axis irradiance P/(pi d^2)
* the world colour times its strength lights every surface evenly (an ambient term)

(Checked against Cycles in Blender 5.2.2: sun, point, spot and area radiance on a white
matte plane match these formulas.)

With no lights in the scene a studio rig is used instead: key (casts the shadow), fill and
rim lights plus a sky/ground ambient, placed relative to the camera (or fixed in the world
for camera animations).

Surfaces: Lambert diffuse; normalized Blinn-Phong specular (exponent from roughness^2) with
Schlick Fresnel; a gradient-sky reflection weighted by Karis' analytic environment BRDF;
emission added. Toon = banded diffuse, unlit = flat colour, glass = Fresnel rim and
highlights over a tinted see-through body (composited in a sorted pass).

Tone mapping follows Blender 5.2's AgX view with the "Medium High Contrast" look (Mixxer's
grade): the look's log-space contrast 1.2 about middle grey in Blender's AgX Log space, then
image formation in E-Gamut with Troy Sobotka's sigmoid (slope 2.4, toe/shoulder powers 1.5)
over -10..+6.5 stops, power 2.4, and the sRGB display encoding. Measured against Blender
5.2.2: greys within 1/255, typical colours within about 0.01.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from ..scene import Scene, linear_to_srgb, look_at_matrix3, srgb_to_linear
from .raster import TriSetup, clip_project, new_keybuf, raster_tris, unpack_keys

INV_PI = 1.0 / math.pi
MODE_STD, MODE_TOON, MODE_UNLIT, MODE_GLASS = 0, 1, 2, 3
_PRESET_MODE = {"toon": MODE_TOON, "cel": MODE_TOON, "unlit": MODE_UNLIT, "shadeless": MODE_UNLIT,
                "flat": MODE_UNLIT, "glass": MODE_GLASS}


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 and math.isfinite(n) else np.array([0.0, 0.0, 1.0])


def normalize_rows(v: np.ndarray, fallback: Optional[np.ndarray] = None) -> np.ndarray:
    n = np.sqrt(np.einsum("ij,ij->i", v, v))
    bad = ~(n > 1e-12)
    out = v / np.where(bad, 1.0, n)[:, None]
    if bad.any() and fallback is not None:
        out[bad] = fallback[bad]
    return out


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if b.ndim == 1:
        return a @ b
    return np.einsum("ij,ij->i", a, b)


def smoothstep01(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# --------------------------------------------------------------------------
# AgX (Blender) with the Medium High Contrast look
# --------------------------------------------------------------------------

# Look ("AgX - Medium High Contrast"): GradingPrimary contrast 1.2, log style, pivot at
# middle grey, applied in Blender's "AgX Log" space (Rec.2020 + this inset matrix).
_M709_TO_2020 = np.array([[0.627403895934699, 0.329283038377884, 0.0433130656874169],
                          [0.0690972893582743, 0.919540395075459, 0.0113623155662670],
                          [0.0163914388751680, 0.0880133078772257, 0.895595253247606]])
_AGX_LOG_INSET = np.array([[0.856627153315983, 0.0951212405381588, 0.0482516061458583],
                           [0.137318972929847, 0.761241990602591, 0.101439036467562],
                           [0.11189821299995, 0.0767994186031903, 0.811302368396859]])
_LOOK_IN = (_AGX_LOG_INSET @ _M709_TO_2020).astype(np.float32)
_LOOK_OUT = np.linalg.inv(_AGX_LOG_INSET @ _M709_TO_2020)
# Base image formation (Blender 5.2 "AgX Base sRGB"): FilmLight E-Gamut, per-channel sigmoid
# over -10..+6.5 stops around 0.18, power 2.4. The inset/outset matrices below were fitted to
# Blender 5.2.2's output for in-gamut Rec.709 colours from 2^-8 to 2^4 (encoded RMS error
# 0.003, 99th percentile 0.02).
_XYZ_TO_EGAMUT = np.array([[1.5250528, -0.3159135, -0.1226583],
                           [-0.5091526, 1.3333274, 0.1382844],
                           [0.0957153, 0.0508974, 0.7879558]])
_709_TO_XYZ = np.array([[0.4123908, 0.3575843, 0.1804808],
                        [0.2126390, 0.7151687, 0.0721923],
                        [0.0193308, 0.1191948, 0.9505322]])
_709_TO_E = _XYZ_TO_EGAMUT @ _709_TO_XYZ
_AGX_IN = np.array([[1.085501, -0.011494, -0.074007],
                    [0.076443, 0.951048, -0.027491],
                    [0.046631, 0.018289, 0.935080]])
_AGX_OUT = np.array([[0.877277, 0.017912, 0.104811],
                     [-0.042936, 0.896882, 0.146054],
                     [-0.044387, -0.034649, 1.079035]])
_M_IN = (_AGX_IN @ _709_TO_E @ _LOOK_OUT).astype(np.float32)     # look space -> formation space
_M_OUT = (np.linalg.inv(_709_TO_E) @ _AGX_OUT).astype(np.float32)  # formation -> display-linear Rec.709
_LOG2_MID = math.log2(0.18)
_LOG2_MIN = -12.47393          # log2(0.18) - 10 stops
_LOG2_RANGE = 16.5             # -10 .. +6.5 stops


def agx_sigmoid(x):
    """Blender AgX tone curve: log-encoded x (0..1) -> display-encoded y (0..1)."""
    x = np.asarray(x, dtype=np.float64)
    xp, yp, m, p = 10.0 / 16.5, 0.18 ** (1.0 / 2.4), 2.4, 1.5

    def scale(u, v):
        return m * u / ((m * u / v) ** p - 1.0) ** (1.0 / p)

    s_hi = scale(1.0 - xp, 1.0 - yp)
    s_lo = scale(xp, yp)
    t = m * (x - xp)
    hi = t >= 0
    z = np.where(hi, t / s_hi, -t / s_lo)
    h = z / (1.0 + z ** p) ** (1.0 / p)
    return np.where(hi, yp + s_hi * h, yp - s_lo * h)


_LUT_N = 4096
_LUT_Y = np.clip(agx_sigmoid(np.linspace(0.0, 1.0, _LUT_N + 1)), 0.0, 1.0) ** 2.4
_LUT_Y = np.append(_LUT_Y, _LUT_Y[-1]).astype(np.float32)   # pad so i0 + 1 is always valid
LOOK_CONTRAST = 1.2


def _lut(x: np.ndarray) -> np.ndarray:
    """Linear interpolation in the uniform AgX curve table (x in 0..1)."""
    xi = np.clip(x, 0.0, 1.0) * np.float32(_LUT_N)
    i0 = xi.astype(np.int32)
    f = xi - i0
    y0 = _LUT_Y[i0]
    return y0 + (_LUT_Y[i0 + 1] - y0) * f


def tonemap(lin, exposure: float = 0.0, contrast: float = LOOK_CONTRAST) -> np.ndarray:
    """Scene-linear Rec.709 RGB (..., 3) -> display sRGB 0..1, like Blender's AgX view with
    the "Medium High Contrast" look (contrast=1.0 gives AgX Base)."""
    a = np.asarray(lin, dtype=np.float32)
    shape = a.shape
    v = np.nan_to_num(a.reshape(-1, 3), nan=0.0, posinf=65504.0, neginf=0.0)
    if exposure:
        v = v * np.float32(2.0 ** exposure)
    u = np.maximum(v @ _LOOK_IN.T, 2.0 ** _LOG2_MIN)
    if contrast != 1.0:  # log-space contrast about middle grey
        u = np.exp2((np.log2(u) - _LOG2_MID) * np.float32(contrast) + _LOG2_MID).astype(np.float32)
    w = u @ _M_IN.T
    x = (np.log2(np.maximum(w, np.float32(1e-10))) - np.float32(_LOG2_MIN)) * np.float32(1.0 / _LOG2_RANGE)
    y = _lut(x.astype(np.float32))
    out = np.clip(y @ _M_OUT.T, 0.0, 1.0)
    return linear_to_srgb(out).reshape(shape)


_LUT_XGRID = np.linspace(0.0, 1.0, _LUT_N + 1)
_M_OUT_INV = np.linalg.inv(_M_OUT.astype(np.float64)).astype(np.float32)
_M_IN_INV = np.linalg.inv(_M_IN.astype(np.float64)).astype(np.float32)
_LOOK_IN_INV = np.linalg.inv(_LOOK_IN.astype(np.float64)).astype(np.float32)


def inverse_tonemap(disp, contrast: float = LOOK_CONTRAST) -> np.ndarray:
    """Display sRGB -> the scene-linear colour that ``tonemap`` shows that way (exact for
    greys and colours AgX can produce; others land on the nearest it can). Used to put
    display-referred pixels (points, unlit surfaces) behind glass, which composites in
    linear light."""
    d = np.asarray(disp, dtype=np.float32).reshape(-1, 3)
    lin_d = srgb_to_linear(np.clip(d, 0.0, 1.0))
    y = np.clip(lin_d @ _M_OUT_INV.T, 0.0, 1.0)
    x = np.interp(y.ravel(), _LUT_Y[:-1], _LUT_XGRID).reshape(y.shape)
    w = np.exp2(x * _LOG2_RANGE + _LOG2_MIN).astype(np.float32)
    u = np.maximum(w @ _M_IN_INV.T, 2.0 ** _LOG2_MIN)
    if contrast != 1.0:
        u = np.exp2((np.log2(u) - _LOG2_MID) / np.float32(contrast) + _LOG2_MID).astype(np.float32)
    lin = np.maximum(u @ _LOOK_IN_INV.T, 0.0)
    return lin.reshape(np.shape(disp)).astype(np.float32)


def srgb_display(lin) -> np.ndarray:
    """Linear colour shown as-is (unlit surfaces, points): clip and sRGB-encode, no tone curve."""
    return linear_to_srgb(np.clip(np.asarray(lin, dtype=np.float32), 0.0, 1.0))


# --------------------------------------------------------------------------
# materials and textures
# --------------------------------------------------------------------------

def _floats(v, n, default):
    try:
        vals = [float(x) for x in list(v)[:n]]
    except (TypeError, ValueError):
        return list(default)
    vals += list(default[len(vals):])
    return [d if not math.isfinite(x) else x for x, d in zip(vals, default)]


def _num(v, default: float) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


class MaterialTable:
    """Scene materials flattened into arrays (one row per material) for vectorized shading."""

    MAX_TEX = 1024

    def __init__(self, scene: Scene):
        self.scene = scene
        self._rows: List[dict] = []
        self._by_name: Dict[str, int] = {}
        self.textures: List[np.ndarray] = []
        self._tex_by_name: Dict[str, int] = {}
        self.grey = self._add(None)
        self.white_vc = self._add(None, color=(1.0, 1.0, 1.0, 1.0))
        self._arrays = None

    def _texture(self, name) -> int:
        if not name:
            return -1
        if name in self._tex_by_name:
            return self._tex_by_name[name]
        idx = -1
        entry = self.scene.images.get(name)
        if entry is not None:
            try:
                from ..io.convert import decode_image     # (a big picture is box-reduced while it is read:
                u8 = decode_image(entry[0], 2 * self.MAX_TEX)   # a 6000 px one was in memory four times)
                if u8 is None:
                    raise ValueError(name)
                if max(u8.shape[:2]) > self.MAX_TEX:
                    from PIL import Image
                    im = Image.fromarray(np.ascontiguousarray(u8), "RGBA")
                    im.thumbnail((self.MAX_TEX, self.MAX_TEX))
                    u8 = np.asarray(im)
                a = u8.astype(np.float32) / 255.0
                a[..., :3] = srgb_to_linear(a[..., :3])
                self.textures.append(a)
                idx = len(self.textures) - 1
            except Exception:
                idx = -1
        self._tex_by_name[name] = idx
        return idx

    def _add(self, mat, color=None) -> int:
        if mat is None:
            col = list(color or (0.8, 0.8, 0.8, 1.0))
            row = dict(base=col, metal=0.0, rough=0.5, emis=[0.0, 0.0, 0.0], mode=MODE_STD, vc=True,
                       tex=-1, double=True)
        else:
            col = _floats(getattr(mat, "color", None), 4, (0.8, 0.8, 0.8, 1.0))
            col = [max(0.0, c) for c in col[:3]] + [min(1.0, max(0.0, col[3]))]
            preset = str(getattr(mat, "preset", "") or "").lower()
            metal = min(1.0, max(0.0, _num(getattr(mat, "metallic", 0.0), 0.0)))
            rough = min(1.0, max(0.0, _num(getattr(mat, "roughness", 0.5), 0.5)))
            emis = [max(0.0, e) for e in _floats(getattr(mat, "emission", None), 3, (0.0, 0.0, 0.0))]
            strength = max(0.0, _num(getattr(mat, "emission_strength", 0.0), 0.0))
            at_defaults = metal == 0.0 and rough == 0.5
            if preset == "chrome" and at_defaults:
                metal, rough = 1.0, 0.05
            elif preset == "metal" and at_defaults:
                metal, rough = 1.0, 0.3
            elif preset == "glossy" and at_defaults:
                rough = 0.15
            if preset in ("emissive", "neon", "glow") and strength <= 0 and max(emis) <= 0:
                emis, strength = col[:3], (4.0 if preset == "neon" else 2.0)
            elif strength > 0 and max(emis) <= 0 and preset in ("emissive", "neon", "glow"):
                emis = col[:3]
            row = dict(base=col, metal=metal, rough=rough, emis=[e * strength for e in emis],
                       mode=_PRESET_MODE.get(preset, MODE_STD), vc=bool(getattr(mat, "use_vertex_colors", True)),
                       tex=self._texture(getattr(mat, "texture", None)),
                       double=bool(getattr(mat, "double_sided", True)))
        self._rows.append(row)
        self._arrays = None
        return len(self._rows) - 1

    def index(self, name: str) -> Optional[int]:
        if name in self._by_name:
            return self._by_name[name]
        mat = self.scene.materials.get(name)
        if mat is None:
            return None
        i = self._add(mat)
        self._by_name[name] = i
        return i

    def slots(self, obj, has_vc: bool) -> np.ndarray:
        """Table rows for each material slot of an object (at least one)."""
        default = self.white_vc if has_vc else self.grey
        rows = []
        for name in (obj.materials or []):
            i = self.index(name)
            rows.append(default if i is None else i)
        return np.array(rows or [default], dtype=np.int64)

    def first_color(self, obj, fallback=(0.8, 0.8, 0.8)) -> np.ndarray:
        s = self.slots(obj, False)
        if obj.materials:
            return np.array(self._rows[int(s[0])]["base"][:3], dtype=np.float32)
        return np.array(fallback, dtype=np.float32)

    def arrays(self) -> dict:
        if self._arrays is None:
            r = self._rows
            base = np.array([x["base"] for x in r], dtype=np.float32)
            mode = np.array([x["mode"] for x in r], dtype=np.int64)
            self._arrays = dict(
                base=base, metal=np.array([x["metal"] for x in r], dtype=np.float32),
                rough=np.array([x["rough"] for x in r], dtype=np.float32),
                emis=np.array([x["emis"] for x in r], dtype=np.float32), mode=mode,
                vc=np.array([x["vc"] for x in r], dtype=bool), tex=np.array([x["tex"] for x in r], dtype=np.int64),
                double=np.array([x["double"] for x in r], dtype=bool),
                transparent=(mode == MODE_GLASS) | (base[:, 3] < 0.999))
        return self._arrays


def sample_texture(tex: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear, repeating texture lookup. Blender UV convention: v = 0 is the bottom row."""
    h, w = tex.shape[:2]
    uv = np.nan_to_num(np.asarray(uv, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    u = uv[:, 0] - np.floor(uv[:, 0])
    v = uv[:, 1] - np.floor(uv[:, 1])
    x = u * w - 0.5
    y = (1.0 - v) * h - 0.5
    x0f = np.floor(x)
    y0f = np.floor(y)
    fx = (x - x0f).astype(np.float32)[:, None]
    fy = (y - y0f).astype(np.float32)[:, None]
    x0 = x0f.astype(np.int64) % w
    y0 = y0f.astype(np.int64) % h
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h
    return ((tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx) * (1 - fy)
            + (tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx) * fy)


# --------------------------------------------------------------------------
# lights
# --------------------------------------------------------------------------

@dataclass
class RigLight:
    kind: str                       # sun | point | spot | area
    color: np.ndarray               # (3,) linear RGB x power (W) or strength (W/m^2)
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    direction: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    # sun: unit vector toward the light; spot/area: unit emission axis
    cos_half: float = -1.0
    inv_spread: float = 1e6
    radius: float = 0.0
    name: str = ""


@dataclass
class Lighting:
    lights: List[RigLight]
    ambient_sky: np.ndarray
    ambient_ground: np.ndarray
    env_zenith: np.ndarray
    env_horizon: np.ndarray
    env_ground: np.ndarray
    key: int = -1                   # index of the light with the shadow map (-1 = none)
    source: str = "scene"           # 'scene' lights or the 'studio' rig
    world_fixed: bool = True


_STUDIO_ZENITH = np.array([0.95, 0.97, 1.0], dtype=np.float32)
_STUDIO_HORIZON = np.array([0.52, 0.52, 0.53], dtype=np.float32)
_STUDIO_GROUND = np.array([0.09, 0.085, 0.08], dtype=np.float32)


def world_color(scene: Scene) -> np.ndarray:
    w = scene.world if isinstance(scene.world, dict) else {}
    col = np.array(_floats(w.get("color", (0.05, 0.05, 0.06)), 3, (0.05, 0.05, 0.06)), dtype=np.float32)
    strength = _num(w.get("strength", 1.0), 1.0)
    return np.clip(col, 0.0, None) * np.float32(max(0.0, strength))


def incidence(light: RigLight, P: np.ndarray):
    """Direction to the light (unit, (3,) or (M,3)) and irradiance factor (scalar or (M,))
    for surface points P; multiply by light.color and the cosine."""
    if light.kind == "sun":
        return light.direction.astype(np.float32), np.float32(1.0)
    v = (light.position[None, :] - P).astype(np.float32)
    d2 = np.einsum("ij,ij->i", v, v)
    d = np.sqrt(d2)
    L = v / np.maximum(d, 1e-9)[:, None]
    r2 = max(light.radius * light.radius, 1e-6)
    d2e = np.maximum(d2, r2)
    if light.kind == "area":
        cos_l = np.maximum(-(L @ light.direction.astype(np.float32)), 0.0)
        return L, (cos_l / (math.pi * d2e)).astype(np.float32)
    E = (1.0 / (4.0 * math.pi)) / d2e
    if light.kind == "spot":
        c = -(L @ light.direction.astype(np.float32))
        E = E * smoothstep01((c - light.cos_half) * light.inv_spread)
    return L, E.astype(np.float32)


def _irradiance_at(light: RigLight, p: np.ndarray) -> float:
    L, E = incidence(light, p[None, :])
    lum = float(np.dot(light.color, [0.2126, 0.7152, 0.0722]))
    return lum * float(np.asarray(E).reshape(-1)[0])


def scene_lighting(scene: Scene, center: np.ndarray) -> Optional[Lighting]:
    """Lights from the scene (None when it has none that shine)."""
    lights: List[RigLight] = []
    for o in scene.objects.values():
        if o.kind != "light" or not o.visible or o.data is None:
            continue
        d = o.data
        power = _num(getattr(d, "power", 0.0), 0.0)
        col = np.clip(np.array(_floats(getattr(d, "color", (1, 1, 1)), 3, (1.0, 1.0, 1.0))), 0.0, None)
        if power <= 0 or col.max() <= 0:
            continue
        m = scene.world_matrix(o)
        z = _unit(m[:3, :3] @ np.array([0.0, 0.0, 1.0]))
        kind = str(getattr(d, "kind", "point") or "point").lower()
        if kind not in ("sun", "point", "spot", "area"):
            kind = "point"
        size = max(0.0, _num(getattr(d, "size", 0.25), 0.25))
        lt = RigLight(kind=kind, color=(col * power).astype(np.float32), position=m[:3, 3].astype(np.float64),
                      direction=(z if kind == "sun" else -z).astype(np.float32),
                      radius=size if kind == "area" else size * 0.5, name=o.name)
        if kind == "spot":
            half = math.radians(min(179.0, max(0.5, _num(getattr(d, "spot_angle", 45.0), 45.0)))) / 2.0
            lt.cos_half = math.cos(half)
            spread = (1.0 - lt.cos_half) * min(1.0, max(0.0, _num(getattr(d, "spot_blend", 0.15), 0.15)))
            lt.inv_spread = 1.0 / spread if spread > 1e-6 else 1e6
        lights.append(lt)
    if not lights:
        return None
    world = world_color(scene)
    scores = [_irradiance_at(lt, np.asarray(center, dtype=np.float64)) for lt in lights]
    key = int(np.argmax(scores)) if max(scores) > 0 else -1
    return Lighting(lights=lights, ambient_sky=world.copy(), ambient_ground=world.copy(),
                    env_zenith=_STUDIO_ZENITH * 0.45 + world, env_horizon=_STUDIO_HORIZON * 0.45 + world,
                    env_ground=_STUDIO_GROUND * 0.45 + world, key=key, source="scene", world_fixed=True)


def studio_lighting(rotation: np.ndarray, scene: Optional[Scene] = None, world_fixed: bool = False) -> Lighting:
    """Key (shadowed), fill and rim suns placed relative to a camera rotation, plus ambient."""
    R = np.asarray(rotation, dtype=np.float64)
    right, up, back = R[:, 0], R[:, 1], R[:, 2]
    key = _unit(-0.55 * right + 0.62 * up + 0.56 * back)
    fill = _unit(0.78 * right + 0.12 * up + 0.62 * back)
    rim = _unit(0.22 * right + 0.52 * up - 0.82 * back)
    world = world_color(scene) if scene is not None else np.zeros(3, dtype=np.float32)
    lights = [RigLight("sun", np.array([1.0, 0.98, 0.95], dtype=np.float32) * 2.6, direction=key.astype(np.float32), name="key"),
              RigLight("sun", np.array([0.9, 0.95, 1.0], dtype=np.float32) * 0.55, direction=fill.astype(np.float32), name="fill"),
              RigLight("sun", np.array([1.0, 1.0, 1.0], dtype=np.float32) * 1.6, direction=rim.astype(np.float32), name="rim")]
    return Lighting(lights=lights, ambient_sky=np.array([0.09, 0.094, 0.1], dtype=np.float32) + world,
                    ambient_ground=np.array([0.04, 0.036, 0.032], dtype=np.float32) + world,
                    env_zenith=_STUDIO_ZENITH + world, env_horizon=_STUDIO_HORIZON + world,
                    env_ground=_STUDIO_GROUND + world, key=0, source="studio", world_fixed=world_fixed)


# --------------------------------------------------------------------------
# shadow map (key light, PCF)
# --------------------------------------------------------------------------

_POISSON = np.array([(-0.94201624, -0.39906216), (0.94558609, -0.76890725), (-0.094184101, -0.92938870),
                     (0.34495938, 0.29387760), (-0.91588581, 0.45771432), (-0.81544232, -0.87912464),
                     (-0.38277543, 0.27676845), (0.97484398, 0.75648379), (0.44323325, -0.97511554),
                     (0.53742981, -0.47373420), (-0.26496911, -0.41893023), (0.79197514, 0.19090188),
                     (-0.24188840, 0.99706507), (-0.81409955, 0.91437590), (0.19984126, 0.78641367),
                     (0.14383161, -0.14100790)], dtype=np.float32)


class ShadowMap:
    """Depth map of the opaque triangles seen from the key light; ``visibility`` filters
    16 Poisson-disc taps (PCF) for soft edges, with a normal-offset bias against acne."""

    def __init__(self, light: RigLight, center, radius: float, tris: np.ndarray, res: int = 1024):
        self.valid = False
        self.res = int(res)
        center = np.asarray(center, dtype=np.float64)
        radius = max(float(radius), 1e-6)
        if tris is None or len(tris) == 0:
            return
        res = self.res
        if light.kind == "sun":
            back = _unit(light.direction)
            up = np.array([0.0, 0.0, 1.0]) if abs(back[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
            self.eye = center + back * radius * 1.5
            self.R = look_at_matrix3(self.eye, center, up)
            self.ortho = True
            self.half = radius * 1.02
            cam = (tris - self.eye) @ self.R
            sx = (cam[..., 0] / self.half + 1.0) * res / 2.0
            sy = (1.0 - cam[..., 1] / self.half) * res / 2.0
            ts = TriSetup(sx, sy, -cam[..., 2], res, res, perspective=False)
            self.texel = 2.0 * self.half / res
        else:
            self.eye = np.asarray(light.position, dtype=np.float64)
            dist = float(np.linalg.norm(self.eye - center))
            if not math.isfinite(dist) or dist < radius * 1.05:
                return  # light inside the scene: no single shadow map covers it
            up = np.array([0.0, 0.0, 1.0])
            fwd = (center - self.eye) / dist
            if abs(fwd[2]) > 0.95:
                up = np.array([0.0, 1.0, 0.0])
            self.R = look_at_matrix3(self.eye, center, up)
            self.ortho = False
            half_angle = min(math.asin(min(radius / dist, 0.999)) * 1.04, math.radians(85))
            self.tanh = math.tan(half_angle)
            self.f = res / 2.0 / self.tanh
            near = max(dist - radius * 1.1, dist * 1e-3)
            cam = (tris - self.eye) @ self.R
            sx, sy, sz, _src, _b, _n = clip_project(cam, self.f, res / 2.0, res / 2.0, near)
            ts = TriSetup(sx, sy, sz, res, res, perspective=True)
        kb = new_keybuf(res * res)
        raster_tris(ts, keybuf=kb, eps=1e-5)
        _, depth = unpack_keys(kb)
        self.depth = depth.reshape(res, res)
        self.pcf = 2.0 * res / 1024.0 + 1.0
        self.valid = True

    def visibility(self, P: np.ndarray, Ng: np.ndarray, Ldir: np.ndarray) -> np.ndarray:
        if not self.valid:
            return np.ones(len(P), dtype=np.float32)
        P = np.asarray(P, dtype=np.float64)
        side = np.sign(_dot(Ng, Ldir))
        side[side == 0] = 1.0
        q = (P - self.eye) @ self.R
        depth = -q[:, 2]
        if self.ortho:
            texel = np.full(len(P), self.texel)
        else:
            texel = np.maximum(depth, 1e-9) * 2.0 * self.tanh / self.res
        Pb = P + Ng.astype(np.float64) * (side * texel * 1.5)[:, None]
        q = (Pb - self.eye) @ self.R
        depth = -q[:, 2]
        res = self.res
        if self.ortho:
            sx = (q[:, 0] / self.half + 1.0) * res / 2.0
            sy = (1.0 - q[:, 1] / self.half) * res / 2.0
        else:
            dd = np.maximum(depth, 1e-9)
            sx = res / 2.0 + self.f * q[:, 0] / dd
            sy = res / 2.0 - self.f * q[:, 1] / dd
        ref = (depth - texel).astype(np.float32)
        vis = np.zeros(len(P), dtype=np.float32)
        sx = sx.astype(np.float32)
        sy = sy.astype(np.float32)
        for ox, oy in _POISSON * np.float32(self.pcf):
            ix = np.floor(sx + ox).astype(np.int64)
            iy = np.floor(sy + oy).astype(np.int64)
            inside = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res)
            dm = self.depth[np.clip(iy, 0, res - 1), np.clip(ix, 0, res - 1)]
            vis += np.where(inside, ref <= dm, True)
        vis *= np.float32(1.0 / len(_POISSON))
        if not self.ortho:
            vis[depth <= 0] = 1.0
        return vis


# --------------------------------------------------------------------------
# shading
# --------------------------------------------------------------------------

def _env_sharp(z: np.ndarray, lt: Lighting) -> np.ndarray:
    """Studio sky by direction height z (-1..1): dark floor, mid horizon, bright top.
    Continuous at the horizon."""
    z = np.clip(z, -1.0, 1.0)
    sky = lt.env_horizon + (lt.env_zenith - lt.env_horizon) * np.sqrt(np.clip(z, 0.0, 1.0))
    floor = lt.env_horizon + (lt.env_ground - lt.env_horizon) * smoothstep01(-z * 3.0)
    return np.where(z >= 0, sky, floor)


def sky_env(z: np.ndarray, rough: np.ndarray, lt: Lighting) -> np.ndarray:
    """The gradient sky seen along reflected directions with z component ``z``; rougher
    surfaces see a blurrier sky (three taps across the horizon, then toward the average)."""
    z = np.asarray(z, dtype=np.float32)[:, None]
    r = np.clip(np.asarray(rough, dtype=np.float32), 0.0, 1.0)[:, None]
    w = 0.04 + 0.8 * r * r
    env = 0.5 * _env_sharp(z, lt) + 0.25 * _env_sharp(z - w, lt) + 0.25 * _env_sharp(z + w, lt)
    avg = (0.35 * lt.env_zenith + 0.4 * lt.env_horizon + 0.25 * lt.env_ground)
    k = 0.6 * r ** 1.5
    return env * (1.0 - k) + avg * k


def env_brdf(F0: np.ndarray, rough: np.ndarray, NdotV: np.ndarray) -> np.ndarray:
    """Karis' analytic approximation of the split-sum environment BRDF."""
    r = np.asarray(rough, dtype=np.float32)
    r0 = 1.0 - r
    r1 = 0.0425 - 0.0275 * r
    r2 = 1.04 - 0.572 * r
    r3 = -0.04 + 0.022 * r
    a004 = np.minimum(r0 * r0, np.exp2(-9.28 * NdotV)) * r0 + r1
    A = -1.04 * a004 + r2
    B = 1.04 * a004 + r3
    return F0 * A[:, None] + B[:, None]


_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def _toon_band(q: np.ndarray) -> np.ndarray:
    """Light level (1 = facing the strongest light) -> three flat tones."""
    return np.where(q > 0.5, 1.0, np.where(q > 0.12, 0.5, 0.15)).astype(np.float32)


ShadowFn = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def shade_surface(P, N, Ng, V, albedo, metal, rough, emis, toon, lt: Lighting,
                  shadow: Optional[ShadowFn] = None) -> np.ndarray:
    """Scene-linear radiance (M,3) of opaque surface points."""
    M = len(P)
    out = np.zeros((M, 3), dtype=np.float32)
    if M == 0:
        return out
    N = N.astype(np.float32)
    V = V.astype(np.float32)
    NdotV = np.clip(_dot(N, V), 1e-4, 1.0).astype(np.float32)
    metal = metal.astype(np.float32)
    rough = rough.astype(np.float32)
    diff = albedo * (1.0 - metal)[:, None]
    F0 = 0.04 * (1.0 - metal)[:, None] + albedo * metal[:, None]
    a = np.clip(rough, 0.03, 1.0) ** 2
    n_exp = np.clip(2.0 / (a * a) - 2.0, 1.0, 4096.0).astype(np.float32)
    norm = ((n_exp + 8.0) / (8.0 * math.pi)).astype(np.float32)
    any_toon = bool(toon.any())
    if any_toon:
        tix = np.flatnonzero(toon)
        lit_sum = np.zeros((len(tix), 3), dtype=np.float32)
        ref = np.zeros((len(tix), 3), dtype=np.float32)
    for i, lgt in enumerate(lt.lights):
        L, E = incidence(lgt, P)
        NdotL = _dot(N, L).astype(np.float32)
        w = np.maximum(NdotL, 0.0)
        if i == lt.key and shadow is not None:
            lit = np.flatnonzero(w > 0)
            if len(lit):
                w[lit] *= shadow(P[lit], Ng[lit], L if L.ndim == 1 else L[lit])
        H = normalize_rows(L[None, :] + V if L.ndim == 1 else L + V)
        NdotH = np.clip(_dot(N, H), 0.0, 1.0)
        VdotH = np.clip(_dot(V, H), 0.0, 1.0)
        F = F0 + (1.0 - F0) * ((1.0 - VdotH) ** 5)[:, None]
        spec_d = norm * NdotH ** n_exp
        Ec = (E if np.ndim(E) == 0 else E[:, None]) * lgt.color[None, :]
        wd = w
        if any_toon:
            spec_d = np.where(toon, (spec_d > norm * 0.5) * 0.6, spec_d)
            Et = np.broadcast_to(Ec, (M, 3))[tix]
            lit_sum += Et * w[tix, None]
            ref = np.maximum(ref, Et)
            wd = np.where(toon, 0.0, w)  # toon diffuse is added banded after the loop
        spec = F * (spec_d * w)[:, None]
        out += (diff * (wd * INV_PI)[:, None] + spec) * Ec
    if any_toon:
        level = (lit_sum @ _LUMA) / np.maximum(ref @ _LUMA, 1e-12)
        out[tix] += diff[tix] * INV_PI * ref * _toon_band(level)[:, None]
    hemi_t = (0.5 + 0.5 * N[:, 2])[:, None]
    out += diff * (lt.ambient_ground + (lt.ambient_sky - lt.ambient_ground) * hemi_t)
    R = 2.0 * NdotV[:, None] * N - V
    env = sky_env(R[:, 2], rough, lt) * env_brdf(F0, rough, NdotV)
    if any_toon:
        env = np.where(toon[:, None], env * 0.3, env)
    out += env
    out += emis
    return out


def shade_glass(P, N, Ng, V, albedo, rough, emis, lt: Lighting):
    """Glass seen through: (light it adds (M,3), transmittance tint (M,3)), both scene-linear."""
    M = len(P)
    N = N.astype(np.float32)
    V = V.astype(np.float32)
    rough = rough.astype(np.float32)
    NdotV = np.clip(_dot(N, V), 1e-4, 1.0)
    F = 0.04 + 0.96 * (1.0 - NdotV) ** 5
    R = 2.0 * NdotV[:, None] * N - V
    add = sky_env(R[:, 2], rough * 0.5, lt) * F[:, None]
    a = np.clip(rough, 0.03, 1.0) ** 2
    n_exp = np.clip(2.0 / (a * a) - 2.0, 1.0, 4096.0)
    norm = (n_exp + 8.0) / (8.0 * math.pi)
    frost = np.zeros((M, 3), dtype=np.float32)
    for lgt in lt.lights:
        L, E = incidence(lgt, P)
        NdotL = np.maximum(_dot(N, L), 0.0)
        H = normalize_rows(L[None, :] + V if L.ndim == 1 else L + V)
        NdotH = np.clip(_dot(N, H), 0.0, 1.0)
        Ec = (E if np.ndim(E) == 0 else E[:, None]) * lgt.color[None, :]
        add += ((0.04 + 0.96 * (1.0 - NdotV) ** 5) * norm * NdotH ** n_exp * NdotL)[:, None] * Ec
        frost += (NdotL * INV_PI)[:, None] * Ec
    hemi_t = (0.5 + 0.5 * N[:, 2])[:, None]
    frost += lt.ambient_ground + (lt.ambient_sky - lt.ambient_ground) * hemi_t
    add += frost * albedo * (0.015 + 0.5 * rough)[:, None]
    add += emis
    body = (0.9 - 0.45 * rough)[:, None] * (0.08 + 0.92 * np.clip(albedo, 0.0, 1.0))
    trans = (1.0 - F)[:, None] * body
    return add.astype(np.float32), np.clip(trans, 0.0, 1.0).astype(np.float32)

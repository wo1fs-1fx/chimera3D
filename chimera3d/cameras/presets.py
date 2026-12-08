"""Camera moves for Chimera3D: the catalogue an agent picks from (62 moves by short name or Mixxer code: every one of
Mixxer's 52 BPM, cameras-only and Eduard moves plus 10 basic ones; the main list that campresets shows has 41, 'more'
the rest), bake() that turns a move into a CameraAnim on the scene's frames, and export_keys() that writes Blender
keys the way Mixxer keys its section cameras.

Where the motion comes from (GPL-3.0-or-later, see beatloop.py / eduard.py):
  * 'bpm' moves: Mixxer's BPM cameras (beatloop.py, verbatim): every snap, whip, cut and lunge on a beat.
  * 'eduard' moves: Eduard_ov's moves (eduard.py, verbatim), cut into shots on his timing (6-8 beats a shot).
  * 'basic' moves: small pure functions here (Mixxer's idle rig orbit and its kinetic moves: orbit, push in, pull
    out, crane up, crane down, truck, fly-by, dolly zoom, reveal low).

The subject frame (Mixxer's): x out of the subject's front, y to its left, z up, origin on the floor under its
middle. Chimera3D's front is -Y, the side a camera at -Y looking +Y sees, so subject +x = world -Y, subject +y
(its left, the viewer's right) = world +X, z = Z (a turn by heading -90 deg about Z). That holds for a target too,
whatever its rotation: Chimera3D turns a model's front to -Y with `face` (a rotation kept on the object), and the
files it exports for Mixxer and Blender carry the world geometry, where Mixxer takes -Y as the front. The box is the
target's (or every visible object's) world extent, framed with Mixxer's subject-scale rule (half its diagonal
1.6-3.6 m: framed as reviewed; smaller or bigger: the whole move scaled with it). Cameras are Blender's: they look
down local -Z with +Y up; quaternions are w,x,y,z.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import difflib
import numpy as np

from ..scene import C3DError, CameraAnim, Scene, fmt_num
from . import beatloop as BL
from . import eduard as ED
from . import mixxer_helpers as MH
from .timing import BeatClock

RECIPE_VERSION = 1
FISHEYE_FALLBACK_MM = 15.0         # Mixxer's MF presets are panoramic fisheyes; a perspective renderer gets 15 mm
MAX_SECONDS = 1800.0               # 30 minutes
MAX_FRAMES = 216_000               # 30 minutes at 120 fps
BLOCK_BARS, BLOCK_LIMIT = 32, 64   # moves longer than BLOCK_LIMIT bars are built in blocks (Mixxer's camera blocks)
ENERGY_MAX = 1.5
SENSOR_MM = 36.0                   # sensor width, fitted horizontally (Mixxer's shot cameras)
ASPECT = 16.0 / 9.0

# ------------------------------------------------------------------------------------------------ the catalogue
FAMILIES = ("cuts", "orbit", "still", "crazy", "fisheye", "eduard", "basic")
MOTIONS = ("fast", "medium", "calm")


@dataclass(frozen=True)
class Preset:
    key: str                     # what an agent types: 'slingshot'
    code: str                    # Mixxer's code (MB15, ED6) or ours (K1..K8)
    name: str
    family: str                  # one of FAMILIES
    motion: str                  # fast | medium | calm
    bpm: Tuple[int, int]         # the tempo range it was reviewed good in
    desc: str                    # one short line
    engine: str                  # 'bpm' | 'eduard' | 'basic'
    listed: bool = True          # in the ~40-line list (unlisted ones still work by key or code)
    section: str = ""            # eduard: the section kind his move plays in (drop, build, verse, intro, outro)

    @property
    def high_motion(self) -> bool:
        return self.motion == "fast"

    @property
    def fisheye(self) -> bool:
        return self.engine == "bpm" and bool(BL.needs_cycles(self.code))

    def line(self, key_w: int = 14, code_w: int = 7) -> str:
        """One row of campresets; key_w/code_w: the column widths (a longer key or code still gets a space)."""
        rng = f"{self.bpm[0]}-{self.bpm[1]}"
        key_w, code_w = max(key_w, len(self.key) + 1), max(code_w, len(self.code) + 1)
        return f"{self.key:<{key_w}}{self.code:<{code_w}}{self.family:<8}{self.motion:<7}{rng:<8} {self.desc}"


def table(items: List["Preset"], title: str) -> List[str]:
    """campresets' rows under a header, the columns as wide as the longest key and code shown."""
    kw = max([14] + [len(p.key) + 1 for p in items])
    cw = max([7] + [len(p.code) + 1 for p in items])
    head = f"{'key':<{kw}}{'code':<{cw}}{'family':<8}{'motion':<7}{'bpm':<8} what ({len(items)}, {title})"
    return [head] + [p.line(kw, cw) for p in items]


def _p(key, code, name, family, motion, bpm, desc, engine="bpm", listed=True, section=""):
    return Preset(key, code, name, family, motion, tuple(bpm), desc, engine, listed, section)


ANY = (60, 200)
PRESETS: List[Preset] = [
    # ---- whip cuts on the beat (Mixxer's best-of music shots and beat shots)
    _p("half-bar-cuts", "M240-3", "Half-Bar Cuts", "cuts", "fast", ANY, "a whip cut every beat through 14 views"),
    _p("pingpong-cuts", "M240-9", "Ping-Pong Cuts", "cuts", "fast", (60, 149),
       "whip cut every beat, each the other way"),
    _p("seesaw", "MB8", "Ping-Pong See-Saw", "cuts", "fast", ANY, "cuts every beat: high whipping on, low back"),
    _p("123-cut", "MB7", "1, 2, 3, Cut", "cuts", "fast", (60, 104), "kicks on beats 1-3, holds, jump cut on 4"),
    _p("slow-cuts", "M60-3", "Beat Cuts, Slow", "cuts", "calm", ANY, "a whip cut about every second, 6 views"),
    _p("long-cuts", "M60-2", "Long Cuts", "cuts", "calm", ANY, "a whip cut every bar: floor and high Dutch"),
    # ---- orbits on the beat
    _p("whip-orbit", "M240-4", "Whip Orbit", "orbit", "medium", ANY, "laps that whip past each beat, slow between"),
    _p("snap-orbit", "MB2", "Snap Orbit, Low and High", "orbit", "medium", ANY, "snaps round each beat, cranes on 1"),
    _p("weave", "MB3", "Whip Orbit, Weave", "orbit", "medium", ANY, "whip orbit weaving close-high, wide-low"),
    _p("low-close", "C15-10", "Low and Close Loop", "orbit", "medium", ANY, "low and close round it, snap each beat"),
    # ---- calm: still between beats
    _p("float", "MB9", "Handheld Float", "still", "calm", ANY, "long-lens handheld bob each beat, nod on 1"),
    _p("tick-orbit", "MB10", "Tick Orbit", "still", "calm", ANY, "ticks a few degrees each beat, back and forth"),
    _p("tick-circle", "MB21", "Tick Orbit, Full Circle", "still", "calm", ANY,
       "ticks round each beat, a circle per 8 bars"),
    # ---- crazy: slingshots, rolls, dives
    _p("slingshot", "MB15", "Slingshot", "crazy", "fast", ANY, "winds back, whips 3/4 round each bar, banking"),
    _p("barrel-roll", "MB16b", "Barrel Roll, Every Beat", "crazy", "fast", ANY,
       "lunges each beat, a full roll per 2 bars"),
    _p("spiral-dive", "MB17", "Spiral Dive", "crazy", "fast", ANY, "spirals down to the floor and up per 4 bars"),
    _p("yoyo", "MB18", "Yo-Yo Blast", "crazy", "fast", (105, 200), "blasts out and up on 1, back in on 4"),
    _p("sky-drop", "MB19", "Sky Drop", "crazy", "fast", ANY, "a lap per bar or two: skims low, climbs, drops"),
    _p("pendulum", "MB20", "Pendulum, Wild", "crazy", "fast", ANY, "throws itself across the front every beat"),
    # ---- fisheye series (a 15 mm perspective lens here; Blender: Cycles fisheye)
    _p("top-spin", "MF4", "Top-Down Spin", "fisheye", "medium", ANY, "straight down over it, a turn step each beat"),
    _p("jump-drop", "MF6", "Fisheye Drop", "fisheye", "fast", ANY, "close laps, jumps up and drops on the 4s"),
    _p("ollie", "MF8", "Fisheye Ollie", "fisheye", "fast", ANY, "low skate orbit, jumps over it on beat 4"),
    _p("crane-snaps", "MF14", "Fisheye Crane Snaps", "fisheye", "fast", ANY, "snaps each beat, cranes up/down on 4"),
    # ---- Eduard_ov's moves, cut into shots of 6-8 beats
    _p("drop-punch", "ED2", "Drop Punch", "eduard", "fast", ANY, "rushes in on the downbeat, then a slow push",
       "eduard", section="drop"),
    _p("orbit-whip", "ED6", "Orbit Whip", "eduard", "fast", ANY, "whips round at 150 deg/s, settles to a drift",
       "eduard", section="drop"),
    _p("rush-in", "ED3", "Rush In", "eduard", "fast", ANY, "fast straight dolly in from 4x its size out",
       "eduard", section="drop"),
    _p("ground-skim", "ED7", "Ground Skim", "eduard", "fast", ANY, "just off the floor, a pass across the front",
       "eduard", section="drop"),
    _p("fly-past", "ED9", "Fly Past", "eduard", "fast", ANY, "a straight pass at mid height, catching it",
       "eduard", section="drop"),
    _p("spiral-in", "ED10", "Spiral In", "eduard", "fast", ANY, "orbits in while the push speeds up (a build)",
       "eduard", section="build"),
    _p("orbit-sway", "ED5", "Orbit Sway", "eduard", "calm", ANY, "slow orbit, tilt swaying over two bars",
       "eduard", section="verse"),
    _p("rise-reveal", "ED11", "Rise Reveal", "eduard", "medium", ANY, "cranes up from the floor to 2/3 height",
       "eduard", section="intro"),
    _p("pull-away", "ED14", "Pull Away", "eduard", "calm", ANY, "pulls back and rises (an outro)",
       "eduard", section="outro"),
    # ---- basic moves (no beat hits; idle laps on bar lines)
    _p("idle", "K1", "Idle Orbit", "basic", "calm", (40, 240), "steady 360 orbit every few bars, slow sway", "basic"),
    _p("orbit", "K2", "Orbit", "basic", "calm", (40, 240), "a smooth arc round the front", "basic"),
    _p("push-in", "K3", "Push In", "basic", "calm", (40, 240), "slow push in, landing softly", "basic"),
    _p("pull-out", "K4", "Pull Out", "basic", "calm", (40, 240), "pulls back out, landing softly", "basic"),
    _p("crane-up", "K5", "Crane Up", "basic", "calm", (40, 240), "rises from low to high, turning a little", "basic"),
    _p("crane-down", "K9", "Crane Down", "basic", "calm", (40, 240), "comes down from high to low, settling softly",
       "basic"),
    _p("truck", "K6", "Truck", "basic", "calm", (40, 240), "slides sideways across the front", "basic"),
    _p("flyby", "K7", "Fly-By", "basic", "calm", (40, 240), "passes across the front, tracking it", "basic"),
    _p("dolly-zoom", "K8", "Dolly Zoom", "basic", "calm", (40, 240), "lens 24 to 70 mm while backing off", "basic"),
    # ---- not in the list, but they work by key or code
    _p("low-close-wide", "MB6", "Low and Close Loop, Excavator", "orbit", "medium", (60, 149),
       "C15-10 a little higher and wider", listed=False),
    _p("seesaw-half", "MB8h", "Ping-Pong See-Saw, Half Time", "cuts", "fast", ANY, "MB8, every 2nd beat when fast",
       listed=False),
    _p("skate-orbit", "MF1", "Fisheye Skate Orbit", "fisheye", "medium", ANY, "low close fisheye orbit, lunging",
       listed=False),
    _p("fisheye-cuts", "MF2", "Fisheye Cuts", "fisheye", "fast", ANY, "whip cuts between close fisheye views",
       listed=False),
    _p("fisheye-seesaw", "MF3", "Fisheye See-Saw", "fisheye", "fast", ANY, "fisheye ping-pong cuts", listed=False),
    _p("floor-sweep", "MF5", "Floor Sweep", "fisheye", "medium", ANY, "off the floor, swinging side to side",
       listed=False),
    _p("fisheye-roll", "MF7b", "Fisheye Barrel Roll, Every Beat", "fisheye", "fast", ANY, "MB16b with a fisheye",
       listed=False),
    _p("fisheye-low-close", "MF9", "Fisheye Low and Close", "fisheye", "medium", ANY, "C15-10 with a fisheye",
       listed=False),
    _p("fisheye-spiral", "MF10", "Fisheye Spiral Dive", "fisheye", "fast", ANY, "MB17 with a fisheye", listed=False),
    _p("fisheye-slingshot", "MF11", "Fisheye Slingshot", "fisheye", "fast", ANY, "MB15 with a fisheye", listed=False),
    _p("fisheye-yoyo", "MF12", "Fisheye Yo-Yo", "fisheye", "fast", ANY, "MB18 with a fisheye", listed=False),
    _p("fisheye-tick", "MF13", "Fisheye Tick Circle", "fisheye", "calm", ANY, "MB21 with a fisheye", listed=False),
    _p("halo-cuts", "M240-37", "Halo Pendulum Cuts", "cuts", "fast", ANY, "ping-pong cuts, tilting each way",
       listed=False),
    _p("halo-chase", "M120-19", "Halo Chase", "orbit", "medium", ANY, "snap orbit at 1.2 m", listed=False),
    _p("tubes-cuts", "M120-18", "Tubes From Above", "cuts", "fast", ANY, "whip cuts through 14 views", listed=False),
    _p("worm-push", "ED1", "Worm Push", "eduard", "medium", ANY, "low and close on 15 mm, pushing in", "eduard",
       listed=False, section="build"),
    _p("pull-out-ed", "ED4", "Pull Out (Eduard)", "eduard", "medium", ANY, "dollies back out of a close-up", "eduard",
       listed=False, section="drop"),
    _p("underbelly", "ED8", "Underbelly", "eduard", "fast", ANY, "on the floor at its edge, looking up, spinning",
       "eduard", listed=False, section="drop"),
    _p("detail-drift", "ED12", "Detail Drift", "eduard", "calm", ANY, "close on one side on 28 mm, drifting",
       "eduard", listed=False, section="verse"),
    _p("dutch-hold", "ED13", "Dutch Hold", "eduard", "calm", ANY, "held at an 18 degree tilt, breathing", "eduard",
       listed=False, section="drop"),
    _p("reveal-low", "K10", "Reveal Low", "basic", "calm", (40, 240), "rises off the floor to a 3/4 hero view",
       "basic", listed=False),
]
BY_KEY = {p.key: p for p in PRESETS}
BY_CODE = {p.code.lower(): p for p in PRESETS}
ALIASES = {"turntable": "idle", "idle-orbit": "idle", "spin": "idle", "fly-by": "flyby", "dolly": "push-in",
           "dolly-in": "push-in", "dolly-out": "pull-out", "zoom": "dolly-zoom", "vertigo": "dolly-zoom",
           "crane": "crane-up", "pingpong": "pingpong-cuts", "ping-pong": "pingpong-cuts", "barrel": "barrel-roll",
           "roll": "barrel-roll", "spiral": "spiral-dive", "yo-yo": "yoyo", "cuts": "half-bar-cuts",
           "beat-cuts": "half-bar-cuts", "whip": "whip-orbit", "snap": "snap-orbit", "1-2-3-cut": "123-cut",
           "one-two-three-cut": "123-cut", "handheld": "float", "tick": "tick-orbit", "punch": "drop-punch",
           "skim": "ground-skim", "flypast": "fly-past", "reveal": "rise-reveal", "outro": "pull-away",
           "orbit-360": "idle", "slide": "truck", "pan": "truck", "top-down": "top-spin", "fisheye-drop": "jump-drop",
           "descend": "crane-down", "boom-down": "crane-down", "jib-down": "crane-down", "low-reveal": "reveal-low"}

# the moves an agent can ask for by speed, family or tempo; 'more' and 'every' reach the moves left out of the main list
SCOPES = ("more", "every")
FILTERS = ("fast", "medium", "calm", "all") + FAMILIES + SCOPES
FILTER_WORDS = {"slow": "calm", "chill": "calm", "relaxed": "calm", "gentle": "calm", "soft": "calm",
                "quiet": "calm", "smooth": "calm", "high": "fast", "high-motion": "fast", "busy": "fast",
                "energetic": "fast", "intense": "fast", "hype": "fast", "quick": "fast", "mid": "medium",
                "normal": "medium", "moderate": "medium", "wild": "crazy", "everything": "every", "full": "every",
                "complete": "every", "whole": "every", "entire": "every", "others": "more", "other": "more",
                "rest": "more", "hidden": "more", "unlisted": "more", "extra": "more", "extras": "more",
                "list": "all", "any": "all", "cut": "cuts", "orbits": "orbit", "simple": "basic",
                "kinetic": "basic", "fish-eye": "fisheye", "fish": "fisheye", "edward": "eduard"}


def _group_of(t: str) -> Optional[str]:
    """A filter word (a speed, a family or a synonym) for normalized text, else None."""
    if t in FILTERS:
        return t
    if t in FILTER_WORDS:
        return FILTER_WORDS[t]
    return None


def _norm_text(s: str) -> str:
    s = str(s or "").strip().lower()
    if s.startswith("bpm:"):
        s = s[4:]
    s = re.sub(r"[\s_,]+", "-", s)
    return re.sub(r"-+", "-", s).strip("-")


def find_preset(text: str) -> Tuple[Preset, str]:
    """A preset by key, code, name or alias; a close misspelling is read as the nearest (with a note).
    -> (preset, note or '')."""
    t = _norm_text(text)
    if not t:
        raise C3DError("which camera move? e.g. cammove slingshot. List them: campresets")
    if t in BY_KEY:
        return BY_KEY[t], ""
    if t in BY_CODE:
        return BY_CODE[t], ""
    if t in ALIASES:
        return BY_KEY[ALIASES[t]], ""
    names = {_norm_text(p.name): p for p in PRESETS}
    if t in names:
        return names[t], ""
    group = _group_of(t) or next(iter(difflib.get_close_matches(t, FILTERS, n=1, cutoff=0.8)), None)
    if group:                                         # 'fisheye', 'fast', 'crazzy': a group of moves, not one
        items = list_presets(group)[0]
        if group != "all":
            items = sorted(items, key=lambda p: p.engine != "bpm")
        picks = ", ".join(p.key for p in items[:4])
        raise C3DError(f"'{text}' is a group of camera moves, not one. Pick one, e.g. {picks} "
                       f"(campresets {group} lists them)")
    pool = list(BY_KEY) + list(ALIASES) + list(names)
    close = difflib.get_close_matches(t, pool, n=3, cutoff=0.6)

    def resolve(c):
        return BY_KEY.get(c) or (BY_KEY[ALIASES[c]] if c in ALIASES else names[c])
    if close:
        best = resolve(close[0])
        ratio = difflib.SequenceMatcher(None, t, close[0]).ratio()
        others = {resolve(c).key for c in close[1:]} - {best.key}
        if ratio >= 0.8 and not others or ratio >= 0.88:
            return best, f"read '{text}' as {best.key}"
        hint = ", ".join(dict.fromkeys([best.key] + sorted(others)))
        raise C3DError(f"no camera move '{text}'. did you mean {hint}? List them: campresets")
    raise C3DError(f"no camera move '{text}'. Try slingshot, half-bar-cuts, whip-orbit or idle. "
                   f"List them: campresets")


def _read_filter(w: str):
    """Normalized filter text -> ('bpm', tempo) | ('group', a FILTERS word) | ('preset', Preset) | None.
    A filter word wins over a move's alias ('cuts' is the family)."""
    try:
        bpm = float(w.replace("bpm", "").strip("-"))  # '128', '128bpm', '128 bpm', 'bpm 128'
    except ValueError:
        bpm = None
    if bpm is not None:
        return ("bpm", bpm) if bpm > 0 else None
    g = _group_of(w)
    if g:
        return "group", g
    if w in BY_KEY or w in BY_CODE or w in ALIASES:
        return "preset", find_preset(w)[0]
    return None


def list_presets(which: Optional[str] = "all", every: bool = False) -> Tuple[List[Preset], str]:
    """The presets for a filter. 'all' (the default), a speed (fast, medium, calm) and a bpm (the ones good at that
    tempo) give the main list's moves (about 40 in all, short enough for small models); a family (cuts, orbit, still,
    crazy, fisheye, eduard, basic) gives every move in it, the main list's first. 'more' gives the moves left out of
    the main list, 'every' all of them, alone or with a filter ('fast more', 'every 128'); every=True adds 'every'
    unless the text names a scope. A move's key or code gives that move. -> (presets, title)."""
    w = _norm_text(which or "all") or "all"
    f, scope = _read_filter(w), None
    if f is None:                                     # 'fast more', 'more fast', '128 bpm every'
        parts = w.split("-")
        for other, end in (("-".join(parts[1:]), parts[0]), ("-".join(parts[:-1]), parts[-1])):
            sc = _group_of(end)
            if other and sc in SCOPES:
                f2 = _read_filter(other)
                if f2 is not None and f2[0] != "preset":
                    f, scope = f2, sc
                    break
    if f is None:
        close = difflib.get_close_matches(w, FILTERS, n=1, cutoff=0.6)
        if not close:
            raise C3DError(f"campresets: '{which}' is not a filter. Use fast, medium, calm, all, a family "
                           f"({', '.join(FAMILIES)}), a bpm like 128, more (the moves not in the main list) or "
                           f"every")
        f = ("group", close[0])
    kind, v = f
    if kind == "preset":
        return [v], v.name
    if kind == "group" and v in SCOPES:
        scope = scope or v
        v = "all"
    if scope is None and every:
        scope = "every"
    main = [p for p in PRESETS if p.listed]
    rest = [p for p in PRESETS if not p.listed]
    if scope == "more":
        pool = rest
    elif scope == "every" or (kind == "group" and v in FAMILIES):
        pool = main + rest                            # (a family is short: all of it)
    else:
        pool = main
    tag = {None: "", "more": ", not in the main list", "every": ", every move"}[scope]
    if kind == "bpm":
        return [p for p in pool if p.bpm[0] <= v <= p.bpm[1]], f"good at {fmt_num(v, 1)} bpm{tag}"
    if v == "all":
        return pool, {None: "all", "more": "more: not in the main list", "every": "every move"}[scope]
    if v in MOTIONS:
        return [p for p in pool if p.motion == v], v + tag
    return [p for p in pool if p.family == v], v + tag


def turned_down(p: Preset, bpm: float) -> bool:
    return not (p.bpm[0] - 1e-9 <= bpm <= p.bpm[1] + 1e-9)


# ------------------------------------------------------------------------------------------------ the subject box
@dataclass
class SubjectBox:
    base: Tuple[float, float, float]      # world: the middle of its footprint at its lowest point
    heading: float                        # radians from +X to its front (-pi/2: facing -Y, Chimera3D's front)
    size: Tuple[float, float, float]      # length along its front, width, height (m)
    label: str = "the scene"
    note: str = ""

    @property
    def axes(self):
        c, s = math.cos(self.heading), math.sin(self.heading)
        return np.array([c, s, 0.0]), np.array([-s, c, 0.0])

    def centre(self) -> np.ndarray:
        return np.asarray(self.base, dtype=np.float64) + np.array([0.0, 0.0, 0.5 * self.size[2]])

    def corners(self) -> np.ndarray:
        F, L = self.axes
        lx, wy, hz = self.size
        b = np.asarray(self.base, dtype=np.float64)
        out = [b + F * x + L * y + np.array([0.0, 0.0, z]) for x in (-lx / 2, lx / 2) for y in (-wy / 2, wy / 2)
               for z in (0.0, hz)]
        return np.array(out)

    def to_json(self) -> Dict[str, Any]:
        return {"base": [float(v) for v in self.base], "heading_deg": math.degrees(self.heading),
                "size": [float(v) for v in self.size], "label": self.label}

    @staticmethod
    def from_json(d: Dict[str, Any]) -> "SubjectBox":
        return SubjectBox(tuple(float(v) for v in d["base"]), math.radians(float(d["heading_deg"])),
                          tuple(float(v) for v in d["size"]), d.get("label", "the scene"))


FRONT_HEADING = -math.pi / 2.0     # the subject's front (its +x) is the world's -Y, for the scene and for any target


def measure_subject(scene: Scene, target: Optional[str] = None) -> SubjectBox:
    """The box a camera move circles: the target's (or every visible object's) world extent; its front is the world's
    -Y whatever the target's rotation (`face` turns a model's front there by rotating it, so a rotation is no hint of
    where its front is). Stray points of point clouds and splats (0.5 % each side) are left out. Non-finite points
    are ignored."""
    heading = FRONT_HEADING
    if target and str(target).lower() not in ("all", "*", "everything", "scene"):
        objs = [scene.get(target)]
        label = objs[0].name
    else:
        objs = [o for o in scene.objects.values() if o.visible and o.kind in ("mesh", "points", "splats")]
        label = "the scene"
    c, s = math.cos(heading), math.sin(heading)
    F, L = np.array([c, s]), np.array([-s, c])
    ext = None
    for o in objs:
        p = scene.world_positions(o)
        if p is None or not len(p):
            continue
        p = np.asarray(p, dtype=np.float64)
        p = p[np.isfinite(p).all(axis=1)]
        if not len(p):
            continue
        xs, ys, zs = p[:, :2] @ F, p[:, :2] @ L, p[:, 2]
        if o.kind in ("points", "splats") and len(p) > 1000:
            q = (0.5, 99.5)
            e = (*np.percentile(xs, q), *np.percentile(ys, q), *np.percentile(zs, q))
        else:
            e = (xs.min(), xs.max(), ys.min(), ys.max(), zs.min(), zs.max())
        e = np.asarray(e, dtype=np.float64)
        ext = e if ext is None else np.array([min(ext[0], e[0]), max(ext[1], e[1]), min(ext[2], e[2]),
                                              max(ext[3], e[3]), min(ext[4], e[4]), max(ext[5], e[5])])
    note = ""
    if ext is None:
        note = f"{label} has no points: framed a 1 m box at the origin" if objs else \
            "empty scene: framed a 1 m box at the origin"
        return SubjectBox((0.0, 0.0, 0.0), heading, (1.0, 1.0, 1.0), label, note)
    x0, x1, y0, y1, z0, z1 = (float(v) for v in ext)
    size = np.array([x1 - x0, y1 - y0, z1 - z0])
    mid = F * 0.5 * (x0 + x1) + L * 0.5 * (y0 + y1)
    big = float(size.max())
    if big < 1e-6:                                    # (a point: the aim height, 0.45 of the box, lands on it)
        note = f"{label} has no size: framed a 1 m box round it"
        return SubjectBox((float(mid[0]), float(mid[1]), z0 - 0.45), heading, (1.0, 1.0, 1.0), label, note)
    size = np.maximum(size, 0.02 * big)               # a flat or thin subject still gets a box to circle
    return SubjectBox((float(mid[0]), float(mid[1]), z0), heading, tuple(float(v) for v in size), label, note)


def _normalized(size) -> Tuple[Tuple[float, float, float], float]:
    """Mixxer's subject-scale rule as an exact similarity: a box whose half-diagonal R is outside 1.6-3.6 m is
    built at the nearest end of that range (where Mixxer's scale is 1) and the move is scaled by k = R / that.
    -> (normalized size, k)."""
    Lx, Wy, Hz = (max(float(v), 1e-6) for v in size)
    R = 0.5 * math.sqrt(Lx * Lx + Wy * Wy + Hz * Hz)
    Rc = min(3.6, max(1.6, R))
    k = R / Rc
    return (Lx / k, Wy / k, Hz / k), k


def _eduard_size(size):
    """Eduard frames from his footprint radius R (half its diagonal) and height H, which suits machines and
    visualizers. A tall thin subject (a pole, a statue) gets its footprint widened so R is at least half its height;
    otherwise his close moves would sit inside a frame showing a sliver of it. Machine-like boxes are unchanged."""
    Lx, Wy, Hz = (float(v) for v in size)
    R = 0.5 * math.hypot(Lx, Wy)
    if R >= 0.5 * Hz or R <= 0:
        return (Lx, Wy, Hz) if R > 0 else (0.5 * Hz, 0.5 * Hz, Hz)
    f = 0.5 * Hz / R
    return (Lx * f, Wy * f, Hz)


def _subject(size_n) -> "BL.Subject":
    return BL.Subject(tuple(size_n), scale=1.0)


# ------------------------------------------------------------------------------------------------ quaternions
def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)


def mat_to_quat(m: np.ndarray) -> np.ndarray:
    """(N,3,3) rotation matrices -> (N,4) unit quaternions w,x,y,z with w >= 0 (Shepperd: the best-conditioned of
    the four ways, picked per row)."""
    m = np.asarray(m, dtype=np.float64).reshape(-1, 3, 3)
    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    t = np.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], axis=1)
    k = np.argmax(t, axis=1)
    s = 2.0 * np.sqrt(np.maximum(t[np.arange(len(m)), k], 1e-300))
    q = np.empty((len(m), 4))
    c0, c1, c2, c3 = k == 0, k == 1, k == 2, k == 3
    q[c0] = np.stack([0.25 * s[c0], (m21 - m12)[c0] / s[c0], (m02 - m20)[c0] / s[c0], (m10 - m01)[c0] / s[c0]], 1)
    q[c1] = np.stack([(m21 - m12)[c1] / s[c1], 0.25 * s[c1], (m01 + m10)[c1] / s[c1], (m02 + m20)[c1] / s[c1]], 1)
    q[c2] = np.stack([(m02 - m20)[c2] / s[c2], (m01 + m10)[c2] / s[c2], 0.25 * s[c2], (m12 + m21)[c2] / s[c2]], 1)
    q[c3] = np.stack([(m10 - m01)[c3] / s[c3], (m02 + m20)[c3] / s[c3], (m12 + m21)[c3] / s[c3], 0.25 * s[c3]], 1)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-300)
    q[q[:, 0] < 0] *= -1.0
    return q


def view_quats(look, roll_deg, prev_up=None) -> Tuple[np.ndarray, np.ndarray]:
    """Mixxer's view_quat for many keys at once: a camera looking along `look` with a level horizon, turned `roll`
    degrees about its view (+roll turns the camera's up toward its right). Looking almost straight down a key keeps
    the up of the key before it (no spin); straight down on the first key, up points to the front (+x). Matches
    mixxer_helpers.view_quat to 1e-12. -> ((N,4) w,x,y,z with w >= 0, (N,3) the level ups)."""
    look = np.asarray(look, dtype=np.float64).reshape(-1, 3)
    roll = np.broadcast_to(np.asarray(roll_deg, dtype=np.float64), (len(look),))
    nrm = np.linalg.norm(look, axis=1)
    d = np.where(nrm[:, None] > 1e-12, look / np.maximum(nrm, 1e-300)[:, None], np.array([1.0, 0.0, 0.0]))
    up0 = np.stack([-d[:, 0] * d[:, 2], -d[:, 1] * d[:, 2], 1.0 - d[:, 2] * d[:, 2]], axis=1)   # Z without its d part
    nu = np.linalg.norm(up0, axis=1)
    up0n = up0 / np.maximum(nu, 1e-300)[:, None]
    weak = np.nonzero(nu < 0.25)[0]
    if len(weak):
        x_axis = np.array([1.0, 0.0, 0.0])
        prev = None if prev_up is None else np.asarray(prev_up, dtype=np.float64)
        for i in weak:                                # (looking nearly straight down: carry the last key's up)
            pu = up0n[i - 1] if i > 0 else prev
            u = up0[i]
            if pu is not None:
                u = pu - d[i] * float(np.dot(pu, d[i]))
            if np.linalg.norm(u) < 1e-6:
                u = x_axis - d[i] * d[i, 0]
            up0n[i] = u / np.linalg.norm(u)
    right0 = np.cross(d, up0n)
    th = np.radians(roll)[:, None]
    up = up0n * np.cos(th) + right0 * np.sin(th)
    up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-300)
    r = np.cross(d, up)
    r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-300)
    m = np.stack([r, up, -d], axis=2)                 # columns: right, up, back (the camera looks down its -Z)
    return mat_to_quat(m), up0n


def continuous(q: np.ndarray) -> np.ndarray:
    """Flip signs so each quaternion is on the same side as the one before (no spins through 360 when keyed)."""
    q = np.array(q, dtype=np.float64, copy=True)
    if len(q) < 2:
        return q
    dots = np.einsum("ij,ij->i", q[1:], q[:-1])
    sign = np.concatenate([[1.0], np.cumprod(np.where(dots < 0.0, -1.0, 1.0))])
    return q * sign[:, None]


def quat_to_forward_up(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Camera forward (its -Z) and up (its +Y) in the world for (N,4) quaternions."""
    q = np.asarray(q, dtype=np.float64).reshape(-1, 4)
    w, x, y, z = q.T
    fwd = -np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=1)
    up = np.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], axis=1)
    return fwd, up


# ------------------------------------------------------------------------------------------------ basic moves
def _ease(kind: str, u: np.ndarray) -> np.ndarray:
    u = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    if kind == "linear":
        return u
    if kind == "smooth":
        return u * u * (3.0 - 2.0 * u)
    if kind == "hard_s":                             # flat ends, 3x the average speed in the middle
        p = 3.0
        return np.where(u < 0.5, 0.5 * (2.0 * u) ** p, 1.0 - 0.5 * (2.0 - 2.0 * u) ** p)
    if kind == "landing":                            # leaves briskly, lands softly
        return 1.0 - (1.0 - u) ** 2.2
    if kind == "glide":                              # Mixxer's Glide: leaves at 1.6x the average speed, lands at 0.18x
        return u * (1.6 + u * (-0.38 - 0.22 * u))
    return u


def _polar(az_deg, dist, z):
    a = np.radians(az_deg)
    return np.stack([dist * np.cos(a), dist * np.sin(a), np.broadcast_to(z, np.shape(a))], axis=-1)


def _bars_per_lap(bar_s: float, target_s: float) -> int:
    opts = (1, 2, 4, 8, 16, 32)
    return min(opts, key=lambda o: (abs(math.log2(o * bar_s / target_s)), -o))


@dataclass
class MoveContext:
    """What a basic move knows: the subject (normalized box: d0 frames it in 80 % of a 24 mm frame from any side, h0
    and aim are Mixxer's standard height and aim point), the move's length and the song's bars."""
    d0: float
    h0: float
    size: Tuple[float, float, float]
    aim: np.ndarray
    T: float
    bar_s: float
    bpb: int
    speed: float                      # 2^(energy - 1): energy 1 as designed, 0 half as fast, 1.5 1.4x

    def hold(self, n, lens):
        return np.tile(self.aim, (n, 1)), np.zeros(n), np.full(n, float(lens))


def move_idle(t, beats, c: MoveContext):
    """Mixxer's orbit rig: a whole lap every few bars on the bar lines, the slow sideways and up-down sway, no punch."""
    n, lens = len(t), 32.0
    dist = c.d0 * 1.05 * lens / 24.0
    az = 20.0 + 360.0 * (beats / float(c.bpb)) / _bars_per_lap(c.bar_s, 20.0 / c.speed)
    dr = 0.03 * dist
    pos = _polar(az, dist, c.h0 + 0.12 * c.d0 + 0.25 * dr * np.sin(2 * np.pi * beats / 24.0))
    side = np.stack([-np.sin(np.radians(az)), np.cos(np.radians(az)), np.zeros(n)], axis=1)
    aim, roll, ln = c.hold(n, lens)
    return pos + side * (dr * np.sin(2 * np.pi * beats / 16.0))[:, None], aim, roll, ln


def move_orbit(t, beats, c: MoveContext):
    """An arc round the front three-quarter at a steady speed (15 deg/s at energy 1, 30 to 360 deg in all)."""
    lens = 28.0
    span = min(360.0, max(30.0, 15.0 * c.speed * c.T))
    az = 25.0 - span / 2.0 + span * _ease("linear", t / c.T)
    return (_polar(az, c.d0 * 1.05 * lens / 24.0, c.h0 + 0.15 * c.d0),) + c.hold(len(t), lens)


def _push(t, c: MoveContext, a, b, turn):
    lens = 35.0
    p = _ease("landing", t / c.T)
    dist = c.d0 * lens / 24.0 * a * (b / a) ** p       # an equal ratio per step: a dolly that feels even
    return (_polar(20.0 + turn * p, dist, c.h0 + 0.08 * dist),) + c.hold(len(t), lens)


def move_push_in(t, beats, c: MoveContext):
    """From 1.15 to 0.62 of the framing distance, leaving briskly and landing softly, turning 8 degrees."""
    return _push(t, c, 1.15, 0.62, 8.0)


def move_pull_out(t, beats, c: MoveContext):
    """From 0.68 to 1.15 of the framing distance, landing softly."""
    return _push(t, c, 0.68, 1.15, -6.0)


def move_crane_up(t, beats, c: MoveContext):
    """From a tenth of its height to twice its height (a hard S), turning 15 degrees."""
    lens = 28.0
    u = t / c.T
    z = (0.1 + 2.0 * _ease("hard_s", u)) * c.size[2]
    return (_polar(15.0 + 15.0 * u, c.d0 * 1.1 * lens / 24.0, z),) + c.hold(len(t), lens)


def move_crane_down(t, beats, c: MoveContext):
    """Crane-up the other way: from twice its height down to a tenth of it, turning the same 15 degrees (Mixxer's
    crane_down: it leaves briskly and settles, its Glide timing)."""
    lens = 28.0
    u = t / c.T
    z = (2.1 - 2.0 * _ease("glide", u)) * c.size[2]
    return (_polar(15.0 + 15.0 * u, c.d0 * 1.1 * lens / 24.0, z),) + c.hold(len(t), lens)


def move_reveal_low(t, beats, c: MoveContext):
    """Mixxer's reveal_low: from just off the floor up to the orbit's height, turning 25 degrees round to the front
    three-quarter view, both landing softly."""
    lens = 35.0
    p = _ease("landing", t / c.T)
    z0, z1 = 0.05 * c.size[2], c.h0 + 0.15 * c.d0
    return (_polar(10.0 + 25.0 * p, c.d0 * 1.05 * lens / 24.0, z0 + (z1 - z0) * p),) + c.hold(len(t), lens)


def move_truck(t, beats, c: MoveContext):
    """Slides sideways in front of it (a hard S), the aim following two thirds of the way."""
    n, lens = len(t), 35.0
    dist = c.d0 * lens / 24.0
    S = max(0.45 * max(c.size[0], c.size[1]), 0.25 * dist)
    y = -S + 2.0 * S * _ease("hard_s", t / c.T)
    aim, roll, ln = c.hold(n, lens)
    aim[:, 1] = y * (0.3 / 0.45)
    return np.stack([np.full(n, dist), y, np.full(n, c.h0 + 0.05 * dist)], axis=1), aim, roll, ln


def move_flyby(t, beats, c: MoveContext):
    """Passes across the front at a steady speed from its right to its left, turning to keep it in the middle."""
    n, lens = len(t), 24.0
    D = 0.85 * c.d0
    Y = 0.6 * max(c.size[0], c.size[1]) + 0.9 * D
    y = -Y + 2.0 * Y * t / c.T
    return (np.stack([np.full(n, D), y, np.full(n, 0.9 * c.h0 + 0.1 * c.size[2])], axis=1),) + c.hold(n, lens)


def move_dolly_zoom(t, beats, c: MoveContext):
    """The lens goes 24 -> 70 mm (a hard S) while the camera backs off to keep the subject the same size."""
    n = len(t)
    lens = 24.0 + (70.0 - 24.0) * _ease("hard_s", t / c.T)
    aim, roll, _ln = c.hold(n, 24.0)
    return _polar(np.full(n, 20.0), c.d0 * lens / 24.0, np.full(n, c.h0)), aim, roll, lens


BASIC_MOVES = {"idle": move_idle, "orbit": move_orbit, "push-in": move_push_in, "pull-out": move_pull_out,
               "crane-up": move_crane_up, "crane-down": move_crane_down, "truck": move_truck, "flyby": move_flyby,
               "dolly-zoom": move_dolly_zoom, "reveal-low": move_reveal_low}


def basic_move(key: str, t: np.ndarray, T: float, subj, beat_pos: np.ndarray, bar_s: float, energy: float = 1.0,
               bpb: int = 4):
    """A basic move in the subject frame (x its front, y its left, z up, floor centre 0). t: seconds into the move
    (array), T: its length, subj: beatloop.Subject, beat_pos: beats since the first bar line (array), bar_s: a bar's
    seconds. -> (pos (N,3), aim point (N,3), roll deg (N,), lens mm (N,))."""
    if key not in BASIC_MOVES:
        raise C3DError(f"internal: no basic move {key}")
    c = MoveContext(d0=float(subj.d0), h0=float(subj.h0), size=tuple(subj.size),
                    aim=np.asarray(subj.T0, dtype=np.float64), T=max(float(T), 1e-6), bar_s=float(bar_s),
                    bpb=max(1, int(bpb)), speed=2.0 ** (max(0.0, min(ENERGY_MAX, float(energy))) - 1.0))
    t = np.asarray(t, dtype=np.float64)
    return BASIC_MOVES[key](t, np.asarray(beat_pos, dtype=np.float64), c)


# ------------------------------------------------------------------------------------------------ tracks
class _Seg:
    """One piece of a track: plan frame 1 on scene frame f0, n frames, fn(plan frames) -> (pos, look, roll, lens)."""
    __slots__ = ("f0", "n", "fn", "cuts", "hits")

    def __init__(self, f0, n, fn, cuts=(), hits=()):
        self.f0, self.n, self.fn = int(f0), int(n), fn
        self.cuts = list(cuts)
        self.hits = list(hits)


def _plan_fn(plan):
    def fn(pf):
        rows = [plan.state(float(f)) for f in np.asarray(pf, dtype=np.float64)]
        pos = np.array([r[0] for r in rows], dtype=np.float64).reshape(-1, 3)
        look = np.array([r[1] for r in rows], dtype=np.float64).reshape(-1, 3)
        roll = np.array([r[2] for r in rows], dtype=np.float64)
        lens = np.array([r[3] for r in rows], dtype=np.float64)
        return pos, look, roll, lens
    return fn


class Track:
    """A camera move on scene frames, in the normalized subject frame: segments (Mixxer plans, Eduard shots or a
    basic move) back to back, the cut frames, the hits, and how to bring it into the world."""

    def __init__(self, segs: List[_Seg], cuts: List[int], hits: List[Tuple[float, str]], info: Dict[str, Any]):
        self.segs = sorted(segs, key=lambda s: s.f0)
        self.cuts = sorted(set(int(c) for c in cuts))
        self.hits = sorted(set((round(float(h), 3), str(k)) for h, k in hits))
        self.info = info
        self._f0 = np.array([s.f0 for s in self.segs], dtype=np.float64)

    def sample(self, F) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        F = np.asarray(F, dtype=np.float64).reshape(-1)
        idx = np.clip(np.searchsorted(self._f0, np.floor(F + 1e-9), side="right") - 1, 0, len(self.segs) - 1)
        pos = np.zeros((len(F), 3))
        look = np.zeros((len(F), 3))
        roll = np.zeros(len(F))
        lens = np.zeros(len(F))
        for i in np.unique(idx):
            m = idx == i
            sg = self.segs[int(i)]
            p, lk, r, ln = sg.fn(F[m] - sg.f0 + 1.0)
            pos[m], look[m], roll[m], lens[m] = p, lk, r, ln
        return pos, look, roll, lens


def _pattern_takes(code: str, name: str) -> bool:
    import inspect
    rc = BL.RECIPES.get(code) or BL.CAMERAS_ONLY.get(code) or {}
    fn = BL.PATTERNS.get(rc.get("pattern", ""))
    return fn is not None and name in inspect.signature(fn).parameters


def _build_plan(code, grid, subj, fps, energy, origin, frames, over, notes, key=""):
    """beatloop.build, with Mixxer's fallback when cuts come under three frames apart (very quick beats or a low
    fps): calmer (every second beat), then calmer again."""
    e = energy
    for attempt in range(3):
        try:
            return BL.build(code, grid, subj, fps=float(fps), energy=e, origin=origin, frames=frames, **over)
        except ValueError:
            if attempt == 2:
                if fps < 24:
                    raise C3DError(f"{key or code}: cuts would come under 3 frames apart at {fmt_num(fps)} fps. Use a "
                                   f"scene of 24 fps or more, or a move without cuts like whip-orbit")
                raise C3DError(f"{key or code}: the beats are too close together for cuts (under 3 frames apart at "
                               f"{fmt_num(fps)} fps). Use a move without cuts like whip-orbit, or a steady --bpm")
            e = max(0.0, e - 0.5) if e > 0.25 else 0.0
            msg = f"cuts too close at this tempo and fps: energy {fmt_num(e)} (cuts on fewer beats)"
            if msg not in notes:
                notes.append(msg)
    raise AssertionError


def _visible_range(clock: BeatClock, fps: float, N: int):
    """The bar lines a move is planned between: the one at or before the first frame and the one at or after the
    last key (half a frame past the last frame)."""
    P0 = clock.bar_at_or_before(0.5 / fps)
    P1 = clock.bar_at_or_after(max((N - 0.5) / fps, P0 + 1e-3))
    if P1 <= P0 + 1e-6:
        P1 = clock.bars_after(P0, 1)
    return P0, P1


def _boundary_cut(prev: _Seg, nxt: _Seg, d0: float) -> bool:
    """Is the join between two segments a cut (the camera jumps) or seamless (Mixxer's loops tile)?"""
    a = prev.fn(np.array([prev.n + 1.0]))
    b = nxt.fn(np.array([1.0]))
    dp = float(np.linalg.norm(a[0][0] - b[0][0]))
    la, lb = a[1][0], b[1][0]
    cosang = float(np.dot(la, lb) / max(np.linalg.norm(la) * np.linalg.norm(lb), 1e-12))
    return dp > 0.02 * d0 or cosang < math.cos(math.radians(3.0)) or abs(a[3][0] - b[3][0]) > 1.0


def make_track(recipe: Dict[str, Any]) -> Tuple[Track, Any, float, List[str]]:
    """The track for a recipe (what bake() stores in anim.params['recipe']). -> (track, subject, k, notes)."""
    p, _ = find_preset(recipe["preset"])
    fps = float(recipe["fps"])
    fs = int(recipe["frame_start"])
    N = int(recipe["frames"])
    energy = float(recipe["energy"])
    seed = int(recipe.get("seed", 0))
    clock = BeatClock.from_json(recipe["clock"])
    box = SubjectBox.from_json(recipe["subject"])
    size_n, k = _normalized(box.size)
    subj = _subject(size_n)
    notes: List[str] = []
    P0, P1 = _visible_range(clock, fps, N)
    segs: List[_Seg] = []
    cuts: List[int] = []
    hits: List[Tuple[float, str]] = []
    info: Dict[str, Any] = {}
    if p.engine == "bpm":
        bl = list(clock.bar_lines(P0, P1))
        if len(bl) < 2:
            bl = [P0, P1]
        nb = len(bl) - 1
        edges = [0] if nb <= BLOCK_LIMIT else list(range(0, nb, BLOCK_BARS))
        if nb > BLOCK_LIMIT and nb - edges[-1] < 8:
            edges.pop()
        edges.append(nb)
        over = {}
        if seed and _pattern_takes(p.code, "seed"):
            over["seed"] = int(seed)
        for a, b in zip(edges[:-1], edges[1:]):
            Pa, Pb = bl[a], bl[b]
            times, downs = clock.beats_between(Pa, Pb)
            grid = MH.make_grid(times, downs, clock.bpb)
            F0b = fs + int(round(Pa * fps))
            frames = max(1, fs + int(round(Pb * fps)) - F0b)
            plan = _build_plan(p.code, grid, subj, fps, energy, (F0b - fs) / fps, frames, over, notes, p.key)
            seg = _Seg(F0b, frames, _plan_fn(plan), [F0b + c - 1 for c in plan.cuts])
            for h, kind in plan.hits:
                h = float(h) - plan.n if float(h) > plan.n + 0.5 else float(h)
                seg.hits.append((F0b + h - 1.0, kind))
            if segs and _boundary_cut(segs[-1], seg, subj.d0):
                cuts.append(F0b)
            segs.append(seg)
            cuts += seg.cuts
            hits += seg.hits
            info.setdefault("steps", []).extend(plan.info.get("steps") or [])
            info["pattern"] = plan.info.get("pattern")
        info["blocks"] = len(segs)
    elif p.engine == "eduard":
        size_ed = _eduard_size(size_n)
        times, _downs = clock.beats_between(P0, P1)
        nbt = len(times) - 1
        kind = p.section or "verse"
        seq = ED.build_beats(nbt) if kind == "build" else ED.fill(ED.SHOT_BEATS.get(kind, ED.SHOT_BEATS["verse"]),
                                                                  nbt)
        span = max(times[-1] - times[0], 1e-3)
        b = 0
        for j, L in enumerate(seq):
            ta, tb = times[b], times[min(nbt, b + L)]
            F0b = fs + int(round(ta * fps))
            frames = max(1, fs + int(round(tb * fps)) - F0b)
            ctx = dict(kind=kind, pos_in=b / float(max(nbt, 1)), span=span, bar=clock.bar_seconds,
                       seed=int(seed) * 7919 + j * 104729, dir=1 if j % 2 == 0 else -1)
            plan = ED.plan(p.code, size_ed, fps, frames, energy, ctx)
            if j:
                cuts.append(F0b)
                hits.append((float(F0b), "cut"))
            segs.append(_Seg(F0b, frames, _plan_fn(plan)))
            b += L
        info.update(pattern="eduard", move=ED.BY_CODE[p.code]["move"], kind=kind, shots=len(seq))
    else:
        T = N / fps
        bar_s = clock.bar_seconds

        def fn(pf, _key=p.key, _T=T):
            t = (np.asarray(pf, dtype=np.float64) - 1.0) / fps
            bp = clock.beats_since(t, P0)              # beats since the bar line at or before the first frame
            pos, aim, roll, lens = basic_move(_key, t, _T, subj, bp, bar_s, energy, clock.bpb)
            return pos, aim - pos, roll, lens
        segs.append(_Seg(fs, N, fn))
        info.update(pattern="basic", move=p.key)
    fe = fs + N - 1
    cuts = [c for c in cuts if fs < c <= fe]
    hits = [(round(h, 3), kd) for h, kd in hits if fs - 0.5 <= h <= fe + 0.5]
    return Track(segs, cuts, hits, info), subj, k, notes


def _punch(F: np.ndarray, beat_frames: np.ndarray, amount: np.ndarray, decay: float = 3.0) -> np.ndarray:
    """Lens punch on the beats (Machine Shot kit's beatcore.pulse): up over a frame to the beat, then gone with
    `decay` frames. -> the factor's excess (0 = no punch)."""
    if not len(beat_frames):
        return np.zeros(len(F))
    i = np.searchsorted(beat_frames, F + 1e-9, side="right") - 1
    dec = np.where(i >= 0, amount[np.clip(i, 0, None)] * np.exp(-(F - beat_frames[np.clip(i, 0, None)]) / decay), 0.0)
    j = np.clip(i + 1, 0, len(beat_frames) - 1)
    uu = F - (beat_frames[j] - 1.0)
    att = np.where((i + 1 < len(beat_frames)) & (uu >= 0.0) & (uu < 1.0), amount[j] * uu * uu * (3 - 2 * uu), 0.0)
    return np.maximum(dec, att)


def evaluate(track: Track, recipe: Dict[str, Any], F, k: float, prev_up=None):
    """World cameras at scene frames F (fractional OK) for a track. -> (positions (N,3), continuous quaternions
    (N,4), lens mm (N,), last level up)."""
    F = np.asarray(F, dtype=np.float64).reshape(-1)
    pos, look, roll, lens = track.sample(F)
    bad = ~(np.isfinite(pos).all(1) & np.isfinite(look).all(1) & np.isfinite(roll) & np.isfinite(lens))
    if bad.any():                                     # (never seen; a safety net: hold the nearest good frame)
        good = np.nonzero(~bad)[0]
        if not len(good):
            raise C3DError("the camera move came out empty (no finite frames). Try another preset")
        src = good[np.clip(np.searchsorted(good, np.arange(len(F))), 0, len(good) - 1)]
        pos, look, roll, lens = pos[src], look[src], roll[src], lens[src]
    zero = np.linalg.norm(look, axis=1) < 1e-12
    if zero.any():
        look[zero] = np.array([-1.0, 0.0, 0.0])
    pos = pos * k
    look = look * k
    if recipe.get("mirror"):
        pos[:, 1] *= -1.0
        look[:, 1] *= -1.0
        roll = -roll
    ql, up = view_quats(look, roll, prev_up)
    box = SubjectBox.from_json(recipe["subject"])
    c, s = math.cos(box.heading), math.sin(box.heading)
    b = np.asarray(box.base, dtype=np.float64)
    wpos = np.stack([b[0] + c * pos[:, 0] - s * pos[:, 1], b[1] + s * pos[:, 0] + c * pos[:, 1], b[2] + pos[:, 2]], 1)
    qh = np.array([math.cos(box.heading / 2.0), 0.0, 0.0, math.sin(box.heading / 2.0)])
    q = continuous(qmul(np.broadcast_to(qh, ql.shape), ql))
    if recipe.get("fisheye"):
        lens = np.full(len(F), FISHEYE_FALLBACK_MM)
    if recipe.get("lens_punch"):
        bf = np.asarray(recipe.get("punch_beats", []), dtype=np.float64)
        amt = np.asarray(recipe.get("punch_amount", []), dtype=np.float64)
        lens = lens * (1.0 + _punch(F, bf, amt))
    lens = np.clip(lens, 1.0, 2000.0)
    return wpos, q, lens, (up[-1] if len(up) else None)


# ------------------------------------------------------------------------------------------------ bake
def bake(scene: Scene, preset: str, target: Optional[str] = None, bpm: float = 120, bars: int = 8,
         seconds: Optional[float] = None, energy: float = 1.0, mirror: bool = False, seed: int = 0,
         offset_s: float = 0.0, beats=None, lens_punch: bool = False) -> CameraAnim:
    """Bake a camera move onto the scene's frames (from scene.frame_start, at scene.fps; song time 0 is that frame).

    preset: key, code or name (see campresets). target: the object it circles (None or 'all': everything visible).
    bpm / offset_s: the tempo and the time of bar 1's downbeat (s), or beats: a beat-time list or Mixxer's analysis
    'beats' dict. bars: whole bars after the first downbeat (plus the pickup before it); seconds overrides bars.
    energy 0..1.5: calmer or busier (never the tempo). mirror: the move the other way round. seed: Eduard's shots
    and the handheld float. lens_punch: zoom punches on the beats (off by default: no zoom pumps).
    -> CameraAnim at scene.fps; anim.params has 'cuts' (scene frames), 'hits', 'notes' and the 'recipe'."""
    p, note = find_preset(preset)
    notes = [note] if note else []
    fps = max(1, int(round(float(scene.fps))))
    fs = int(scene.frame_start)
    e = float(energy) if energy is not None else 1.0
    if not math.isfinite(e):
        e = 1.0
    if not 0.0 <= e <= ENERGY_MAX:
        notes.append(f"energy {fmt_num(e)} -> {fmt_num(min(ENERGY_MAX, max(0.0, e)))} (0-1.5)")
        e = min(ENERGY_MAX, max(0.0, e))
    b = float(bpm) if bpm is not None and math.isfinite(float(bpm)) else 120.0
    if not 30.0 <= b <= 300.0:
        notes.append(f"bpm {fmt_num(b)} -> {fmt_num(min(300.0, max(30.0, b)))} (30-300)")
        b = min(300.0, max(30.0, b))
    off = float(offset_s) if offset_s is not None and math.isfinite(float(offset_s)) else 0.0
    clock = BeatClock.from_json(BeatClock.from_any(beats, b, off).to_json())   # (exactly what the recipe keeps)
    if not clock.steady_grid and not 30.0 <= clock.bpm <= 300.0:
        notes.append(f"the beat list's beats are {fmt_num(60.0 / clock.bpm, 3)}s apart ({fmt_num(clock.bpm)} bpm): "
                     f"check it")
    box = measure_subject(scene, target)
    if box.note:
        notes.append(box.note)
    first = clock.bar_at_or_after(-0.5 / fps)
    if seconds is not None and not math.isfinite(float(seconds)):
        notes.append("seconds is not a number: used bars")
        seconds = None
    if seconds is not None:
        T = float(seconds)
        if not 1.0 / fps <= T <= MAX_SECONDS:
            T = min(MAX_SECONDS, max(1.0 / fps, T))
            notes.append(f"seconds -> {fmt_num(T)}")
    else:
        nb = int(bars) if bars is not None else 8
        if not 1 <= nb <= 1024:
            notes.append(f"bars {nb} -> {min(1024, max(1, nb))}")
            nb = min(1024, max(1, nb))
        T = clock.bars_after(first, nb)
        if T > MAX_SECONDS:
            T = MAX_SECONDS
            notes.append(f"capped at {int(MAX_SECONDS)}s")
    N = max(1, int(round(T * fps)))
    if N > MAX_FRAMES:                                # (a very high fps: keep the bake and the export bounded)
        N = MAX_FRAMES
        notes.append(f"capped at {MAX_FRAMES:,} frames ({fmt_num(N / fps)}s at {fps} fps)")
    fe = fs + N - 1
    recipe: Dict[str, Any] = {"version": RECIPE_VERSION, "preset": p.key, "fps": fps, "frame_start": fs, "frames": N,
                              "energy": e, "seed": int(seed or 0), "mirror": bool(mirror),
                              "lens_punch": bool(lens_punch), "clock": clock.to_json(), "subject": box.to_json(),
                              "fisheye": bool(p.fisheye)}
    if lens_punch:
        bt = clock.beat_times(0.0, (N + 1) / fps)
        dn = clock.downbeat_times(0.0, (N + 1) / fps)
        recipe["punch_beats"] = [round(fs + t * fps, 4) for t in bt]
        recipe["punch_amount"] = [0.16 if np.min(np.abs(dn - t)) < 1e-6 else 0.08 for t in bt] if len(dn) else \
            [0.08] * len(bt)
    track, subj, k, tnotes = make_track(recipe)
    notes += tnotes
    F = fs + np.arange(N, dtype=np.float64)
    wpos, q, lens, _up = evaluate(track, recipe, F, k)
    bars_in = max(0, len(clock.bar_lines(first, N / fps + 0.5 / fps)) - 1)
    beat_frames = [round(fs + t * fps, 3) for t in clock.beat_times(0.0, (N - 0.5) / fps)]
    params: Dict[str, Any] = {
        "preset": p.key, "code": p.code, "name": p.name, "family": p.family, "motion": p.motion,
        "bpm": round(clock.bpm, 3), "offset_s": round(clock.offset, 4), "bars": bars_in,
        "seconds": round(N / fps, 4), "fps": fps, "frame_start": fs, "frame_end": fe, "frames": N,
        "energy": e, "mirror": bool(mirror), "seed": int(seed or 0), "lens_punch": bool(lens_punch),
        "target": box.label, "subject": box.to_json(), "cuts": [int(c) for c in track.cuts],
        "hits": [[float(h), kd] for h, kd in track.hits], "beat_frames": beat_frames,
        "fisheye": dict(type="FISHEYE_EQUISOLID", lens=14.6, fov=180.0) if p.fisheye else None,
        "info": {kk: v for kk, v in track.info.items() if kk in ("pattern", "move", "kind", "shots", "blocks")},
        "notes": notes, "recipe": recipe}
    if p.engine == "bpm" and turned_down(p, clock.bpm):
        notes.append(f"{p.key} was reviewed good at {p.bpm[0]}-{p.bpm[1]} bpm; it still works here")
    return CameraAnim(positions=wpos, rotations=q, lens_mm=lens, preset=p.key, params=params)


# ------------------------------------------------------------------------------------------------ Blender keys
def _static_key(scene: Scene, cam) -> Dict[str, Any]:
    from ..scene import matrix3_to_quat
    m = scene.world_matrix(cam)
    r = m[:3, :3] / np.maximum(np.linalg.norm(m[:3, :3], axis=0, keepdims=True), 1e-12)
    q = matrix3_to_quat(r)
    return {"frame": float(scene.frame_start), "location": [round(float(v), 6) for v in m[:3, 3]],
            "rotation_quaternion": [round(float(v), 7) for v in q], "lens": round(float(cam.data.lens_mm), 4),
            "interpolation": "CONSTANT"}


def _clean_frames(anim: CameraAnim, lens_default: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An anim's frames ready to key: unit, sign-continuous quaternions; a frame with a non-finite value or a zero
    quaternion holds the nearest good frame; a bad lens is the camera's. -> (positions, quaternions, lens) float64."""
    pos = np.asarray(anim.positions, dtype=np.float64).reshape(-1, 3)
    q = np.asarray(anim.rotations, dtype=np.float64).reshape(-1, 4)
    lens = np.asarray(anim.lens_mm, dtype=np.float64).reshape(-1)
    n = len(pos)
    if len(q) != n or len(lens) != n:
        raise C3DError(f"the camera move's arrays differ in length ({n}, {len(q)}, {len(lens)}). Run cammove again, "
                       f"or camclear")
    qn = np.linalg.norm(q, axis=1)
    good = np.isfinite(pos).all(1) & np.isfinite(q).all(1) & np.isfinite(qn) & (qn > 1e-9)
    if not good.any():
        raise C3DError("the camera move has no usable frames. Run cammove again, or camclear")
    if not good.all():
        gi = np.nonzero(good)[0]
        j = np.clip(np.searchsorted(gi, np.arange(n)), 0, len(gi) - 1)
        prev = gi[np.clip(j - 1, 0, len(gi) - 1)]
        src = np.where(np.abs(gi[j] - np.arange(n)) <= np.abs(prev - np.arange(n)), gi[j], prev)
        pos, q, qn = pos[src], q[src], qn[src]
    q = continuous(q / qn[:, None])
    lens_default = lens_default if math.isfinite(lens_default) and lens_default > 0 else 35.0
    lens = np.where(np.isfinite(lens) & (lens > 0), lens, lens_default)
    return pos, q, lens


def export_keys(scene: Scene, cam) -> Dict[str, Any]:
    """Blender keyframes for a camera, as Mixxer keys its section cameras: a key every half frame (Linear) from a
    quarter frame before the first frame to half a frame after the last, and before each cut the old shot's last key
    Constant plus one key a quarter frame later on the new shot, so with motion blur (shutter 0.5, centred) no frame
    shows two shots. Quaternions are continuous. A move baked by cammove is rebuilt exactly from its recipe; any other
    animation is keyed frame by frame; a still camera gets one key."""
    fps = int(round(float(scene.fps)))
    anim = cam.data.anim
    out: Dict[str, Any] = {"camera": cam.name, "fps": fps, "frame_start": int(scene.frame_start),
                           "frame_end": int(scene.frame_end), "sensor_width": float(cam.data.sensor_mm),
                           "sensor_fit": "HORIZONTAL", "clip_start": float(cam.data.clip_start),
                           "clip_end": float(cam.data.clip_end), "rotation_mode": "QUATERNION",
                           "motion_blur": {"shutter": 0.5, "position": "CENTER"}, "preset": None, "code": None,
                           "fisheye": None, "cuts": [], "markers": [], "source": "still", "keys": []}
    if anim is None or anim.n_frames == 0:
        out["keys"] = [_static_key(scene, cam)]
        out["frame_end"] = int(scene.frame_start)
        return out
    pr = anim.params or {}
    shift = int(scene.frame_start) - int(pr.get("frame_start", scene.frame_start))
    N = anim.n_frames
    if shift and N == int(pr.get("frames", N)) - shift:
        shift = 0                                     # (an import trimmed or padded it: its frames kept their numbers)
    fs = int(scene.frame_start)
    fe = fs + N - 1
    out.update(frame_start=fs, frame_end=fe, preset=pr.get("preset") or anim.preset or None, code=pr.get("code"),
               fisheye=pr.get("fisheye"), bpm=pr.get("bpm"), offset_s=pr.get("offset_s"), name=pr.get("name"),
               fps=int(pr.get("fps", fps)))                 # (the fps the move was baked at)
    cuts = sorted(int(c) + shift for c in pr.get("cuts", []) if fs < int(c) + shift <= fe)
    recipe = pr.get("recipe")
    keys: List[Dict[str, Any]] = []
    rebuilt = False
    if recipe and int(recipe.get("version", 0)) == RECIPE_VERSION and int(recipe.get("frames", -1)) == N:
        try:
            track, _subj, k, _n = make_track(recipe)
            rfs = int(recipe["frame_start"])
            chk = np.unique(np.linspace(0, N - 1, min(N, 48)).round().astype(int))
            wpos, _q, _l, _u = evaluate(track, recipe, rfs + chk.astype(np.float64), k)
            scale = 1.0 + float(np.abs(anim.positions).max())
            if float(np.abs(wpos - anim.positions[chk]).max()) <= 1e-4 * scale:
                rcuts = [c for c in track.cuts]
                kt = MH.key_times(rcuts, 1, rfs, rfs + N - 1)
                Fe = np.array([pf for _t, pf, _c in kt], dtype=np.float64)
                wpos, q, lens, _u = evaluate(track, recipe, Fe, k)
                for (t, _pf, c), p_, q_, l_ in zip(kt, wpos, q, lens):
                    keys.append({"frame": round(t + shift, 4), "location": [round(float(v), 6) for v in p_],
                                 "rotation_quaternion": [round(float(v), 7) for v in q_], "lens": round(float(l_), 4),
                                 "interpolation": "CONSTANT" if c else "LINEAR"})
                cuts = [c + shift for c in rcuts]
                rebuilt = True
        except (C3DError, KeyError, TypeError, ValueError, IndexError, AttributeError):
            keys, rebuilt = [], False                 # (a recipe that no longer reads: keyed frame by frame)
    if not rebuilt:                                   # frame by frame, cuts as Mixxer's rule allows at whole frames
        P_, q, L_ = _clean_frames(anim, float(cam.data.lens_mm))
        cutset = set(cuts)
        for i in range(N):
            F = fs + i
            const = (F + 1) in cutset or i == N - 1
            keys.append({"frame": float(F), "location": [round(float(v), 6) for v in P_[i]],
                         "rotation_quaternion": [round(float(v), 7) for v in q[i]],
                         "lens": round(float(L_[i]), 4), "interpolation": "CONSTANT" if const else "LINEAR"})
            if (F + 1) in cutset and i + 1 < N:
                keys.append({"frame": F + 0.75, "location": [round(float(v), 6) for v in P_[i + 1]],
                             "rotation_quaternion": [round(float(v), 7) for v in q[i + 1]],
                             "lens": round(float(L_[i + 1]), 4), "interpolation": "LINEAR"})
    out["keys"] = keys
    out["cuts"] = cuts
    out["markers"] = [{"frame": int(c), "name": f"cut {i + 1}"} for i, c in enumerate(cuts)]
    out["source"] = "recipe" if rebuilt else "frames"
    far = max([1.0] + [abs(float(v)) for k in keys for v in k["location"]])
    out["clip_end"] = float(max(out["clip_end"], 3.0 * far))
    return out


# ------------------------------------------------------------------------------------------------ still framing
def fit_distance(corners: np.ndarray, aim: np.ndarray, direction: np.ndarray, lens: float, fill: float = 0.8,
                 aspect: float = ASPECT) -> float:
    """The nearest distance from `aim` along `direction` (unit, aim -> camera) at which every corner fits in `fill`
    of a 36 mm-wide frame at `lens`. Scale-free (bisection in log distance)."""
    corners = np.asarray(corners, dtype=np.float64)
    aim = np.asarray(aim, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    d = d / max(np.linalg.norm(d), 1e-12)
    fwd = -d
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    tx = fill * (SENSOR_MM / 2.0) / max(lens, 1e-3)
    ty = tx / aspect
    size = max(float(np.ptp(corners, axis=0).max()), 1e-3)

    def fits(D):
        v = corners - (aim + D * d)
        z = v @ fwd
        if np.any(z <= 1e-4 * D):
            return False
        return bool(np.all(np.abs(v @ right) <= tx * z) and np.all(np.abs(v @ up) <= ty * z))
    lo, hi = math.log(1e-3 * size), math.log(1e4 * size)
    if fits(math.exp(lo)):
        return math.exp(lo)
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if fits(math.exp(mid)):
            hi = mid
        else:
            lo = mid
    return math.exp(hi)


def default_view(scene: Scene, target: Optional[str] = None, lens: float = 35.0, az_deg: float = 35.0,
                 el_deg: float = 20.0, fill: float = 0.8) -> Tuple[np.ndarray, np.ndarray, SubjectBox]:
    """A still camera in front of the target, to its right (from the viewer) and above it, the target filling about
    80 % of a 16:9 frame. -> (eye, aim point, box)."""
    box = measure_subject(scene, target)
    F, L = box.axes
    aim = np.asarray(box.base, dtype=np.float64) + np.array([0.0, 0.0, 0.45 * box.size[2]])
    a, e = math.radians(az_deg), math.radians(el_deg)
    direction = math.cos(e) * (math.cos(a) * F + math.sin(a) * L) + np.array([0.0, 0.0, math.sin(e)])
    D = fit_distance(box.corners(), aim, direction, lens, fill)
    return aim + D * direction, aim, box

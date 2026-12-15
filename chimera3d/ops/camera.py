"""Camera commands.

    camera [name] [--at x,y,z] [--aim obj|x,y,z] [--lens 35]   add or edit a still camera (default: front-right,
                                                           above); --aim takes an object or a point (0,0,0.3 or
                                                           0 0 0.3)
    cammove <preset> [--target all] [--bpm 120] [--bars 8] [--seconds auto] [--energy 1] [--mirror] [--seed 0]
            [--song file.wav] [--punch] [--offset 0] [--camera active]
            (near misses are read with a note: 'cammove slingshot rock 128 8', 'cammove half bar cuts')
    campresets [fast|medium|calm|all|<family>|<bpm>|more|every]   ('fast more': the fast ones not in the main list)
    camexport [file.json] [--camera active]                Blender keyframe JSON (blender_apply.py applies it)
    camclear [name]

The subject's front is the world's -Y for every move and framing (Chimera3D's front; `face` turns a model there).

The moves come from Mixxer (GPL-3.0-or-later): see chimera3d/cameras/.
"""
from __future__ import annotations

import difflib
import json
import math
import os
import re
import shlex
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .. import __version__, config
from ..cameras import presets as P
from ..cameras import timing as TM
from ..io import convert as cv
from ..registry import Arg, C3DError, Result, command, number
from ..scene import Camera, Obj, Scene, fmt_num, look_at_matrix3, matrix3_to_euler, quat_to_matrix3

RESERVED = ("MX_", "MX ", "L_", "CAM_", "FX_", "AUDIO_CTRL")       # Mixxer reuses datablocks with these names
BLENDER_APPLY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cameras",
                             "blender_apply.py")
ALL_WORDS = ("all", "*", "everything", "scene")                    # 'aim at everything' (unless an object has the name)


class _Shown(str):
    """A default that only shows how to write the value in the usage line ('x,y,z'); the command reads it as
    'not given'."""


class _Default(int):
    """A number default the command can tell apart from the same number typed in (by identity)."""


AT_UNSET, AIM_UNSET, TARGET_UNSET = _Shown("x,y,z"), _Shown("obj"), _Shown("all")
SONG_UNSET, SECONDS_UNSET, CAMERA_UNSET = _Shown("file.wav"), _Shown("auto"), _Shown("active")
LENS_DEFAULT, BPM_DEFAULT, BARS_DEFAULT, OFFSET_DEFAULT = _Default(35), _Default(120), _Default(8), _Default(0)


def _unset(v, shown, scene: Optional[Scene] = None, label: str = "") -> bool:
    """Not given: the default itself, nothing, or its usage text typed back ('obj', 'x,y,z', label: 'obj|x,y,z')
    when no object has that name."""
    if v is None or v is shown:
        return True
    if isinstance(v, str) and v.strip().lower() in (str(shown), label, "", "none", "auto"):
        return scene is None or _find(scene, v.strip()) is None
    return False


_LENGTH = re.compile(r"^([0-9]*\.?[0-9]+)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes)?$")


def _length_s(text: str) -> Optional[float]:
    """'12', '12s', '1.5m', '2 min', '1:30' or '0:01:30' -> seconds, or None when it is not a length."""
    t = str(text).strip().lower()
    if ":" in t:
        x = 0.0
        for part in t.split(":"):
            try:
                x = x * 60.0 + float(part)
            except ValueError:
                return None
        return x
    m = _LENGTH.match(t)
    if not m:
        return None
    return float(m.group(1)) * (60.0 if (m.group(2) or "s").startswith("m") else 1.0)


def _seconds(v) -> Optional[float]:
    """--seconds: a number ('12', '12s', '1.5m' as minutes, '1:30') or auto."""
    if _unset(v, SECONDS_UNSET):
        return None
    x = _length_s(str(v))
    if x is None:
        raise C3DError(f"--seconds: '{v}' is not a length. Use a number like 12 or 1:30, or leave it out")
    if not math.isfinite(x) or x <= 0:
        raise C3DError(f"--seconds: '{v}' must be above 0, like 12")
    return x


def _safe_name(name: str) -> str:
    """A new camera's name, cleaned the way imports clean names (letters, digits, _ . and -: no '/', '..' paths or
    ';'), at most 48 characters, never a name Mixxer owns (those get C3D_ in front)."""
    s = re.sub(r"[^A-Za-z0-9_.\-]+", "_", str(name or "").strip())
    s = re.sub(r"_+", "_", s).strip("_.-")[:48].rstrip("_.-") or "Camera"
    return "C3D_" + s if s.startswith(RESERVED) else s


def _v3(v, nd=2) -> str:
    return ",".join(fmt_num(x, nd) for x in v)


def _find(scene: Scene, name: str) -> Optional[Obj]:
    if name in scene.objects:
        return scene.objects[name]
    low = {k.lower(): k for k in scene.objects}
    return scene.objects[low[name.lower()]] if name.lower() in low else None


def _find_named(scene: Scene, name: str) -> Optional[Obj]:
    """The object called name, else the one called what a new camera of that name is called ('my cam': my_cam)."""
    o = _find(scene, name)
    if o is None and _safe_name(name) != name:
        o = _find(scene, _safe_name(name))
    return o


def _get_camera(scene: Scene, name: str) -> Obj:
    """The camera called name (or its cleaned name); else scene.get's error, which lists the cameras."""
    o = _find_named(scene, str(name))
    return o if o is not None and o.kind == "camera" else scene.get(str(name), ["camera"])


def _active_camera(scene: Scene) -> Optional[Obj]:
    if scene.active_camera and scene.active_camera in scene.objects \
            and scene.objects[scene.active_camera].kind == "camera":
        return scene.objects[scene.active_camera]
    cams = [o for o in scene.objects.values() if o.kind == "camera"]
    return cams[0] if cams else None


def _aim_point(scene: Scene, name: Optional[str]) -> np.ndarray:
    box = P.measure_subject(scene, name)
    return np.asarray(box.base, dtype=np.float64) + np.array([0.0, 0.0, 0.45 * box.size[2]])


def _clamp_lens(lens: float, notes: List[str]) -> float:
    L = float(lens)
    if not math.isfinite(L):
        L = 35.0
    if not 4.0 <= L <= 400.0:
        notes.append(f"lens {fmt_num(L)} -> {fmt_num(min(400.0, max(4.0, L)))}mm (4-400)")
        L = min(400.0, max(4.0, L))
    return L


def _orthonormal(m3: np.ndarray) -> np.ndarray:
    u, _s, vt = np.linalg.svd(np.asarray(m3, dtype=np.float64))
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def _set_pose(scene: Scene, cam: Obj, eye, R) -> None:
    """Put the camera at world position `eye` with world rotation `R` (3x3), through its parent when it has one
    (location and rotation are the parent's local ones)."""
    eye = np.asarray(eye, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    par = scene.objects.get(cam.parent) if cam.parent else None
    if par is not None and par is not cam:
        Pm = scene.world_matrix(par)
        try:
            Pi = np.linalg.inv(Pm)
        except np.linalg.LinAlgError:
            Pi = None
        if Pi is not None and np.isfinite(Pi).all():
            eye = Pi[:3, :3] @ eye + Pi[:3, 3]
            R = _orthonormal(Pi[:3, :3] @ R)
    cam.location = tuple(float(v) for v in eye)
    cam.rotation = tuple(float(v) for v in matrix3_to_euler(R))


def _place(scene: Scene, cam: Obj, eye, aim) -> None:
    eye = np.asarray(eye, dtype=np.float64)
    _set_pose(scene, cam, eye, look_at_matrix3(eye, aim))


def _new_camera(scene: Scene, name: Optional[str], lens: float) -> Obj:
    cam = Obj(name=_safe_name(name or "Camera"), kind="camera", data=Camera(lens_mm=float(lens)))
    return scene.add(cam)


def _all_word(scene: Scene, text) -> bool:
    """'all', '*', 'everything' or 'scene' meaning every object (unless an object has that name)."""
    t = str(text or "").strip()
    return t.lower() in ALL_WORDS and _find(scene, t) is None


def _point(scene: Scene, text) -> Optional[np.ndarray]:
    """--aim given as a point x,y,z ('0,0,0.3', '[0, 0, 0.3]'), when no object has that name: its 3 numbers."""
    t = str(text or "").strip()
    if _find(scene, t) is not None:
        return None
    parts = [p for p in re.split(r"[,;\s]+", t.strip("()[]{}")) if p]
    if len(parts) != 3:
        return None
    try:
        v = np.array([number(p, "float") for p in parts], dtype=np.float64)
    except (ValueError, OverflowError):
        return None
    return v if np.isfinite(v).all() else None


def _off_point(eye: np.ndarray) -> str:
    return _v3(eye + np.array([0.0, -5.0, 1.0]))


def inside_note(scene: Scene, cam: Obj) -> Optional[str]:
    """A camera whose point is inside a part's box: 'Camera is inside product (z 0..0.6). to frame it from outside:
    camera --at 0.97,-1.38,0.82 --aim product' (the view a camera aimed at it gets; the line names the camera unless
    it is the one renders use, which 'camera' edits, and then keeps the render camera as it is: --keep-active). None
    when it is outside every box."""
    from .light import box_around, z_span
    hit = box_around(scene, scene.world_matrix(cam)[:3, 3])
    if hit is None or cam.data is None:
        return None
    x, lo, hi = hit
    eye, _aim, _box = P.default_view(scene, x.name, cam.data.lens_mm)
    active = _active_camera(scene) is cam
    return (f"{cam.name} is inside {x.name} ({z_span(lo, hi)}). to frame it from outside: camera"
            f"{'' if active else ' ' + shlex.quote(cam.name)} --at {_v3(eye)} --aim {shlex.quote(x.name)}"
            f"{'' if active else ' --keep-active'}")


# ------------------------------------------------------------------------------------------------ camera
@command("camera", group="camera", summary="add or edit a camera (default: front-right, above)",
         args=[Arg("name", "str", "camera to add or edit (an object's name: aim at it)", default=None),
               Arg("at", "vec3", "camera position in metres, or leave out to frame it", default=AT_UNSET,
                   flag=True),
               Arg("aim", "obj", "object to point at, all, or a point x,y,z; leave out for everything",
                   default=AIM_UNSET, flag=True, show="obj|x,y,z", numbers=3),     # ('--aim 0 0 0.3': a point)
               Arg("lens", "float", "focal length mm: 18 wide, 35 normal, 85 tele", default=LENS_DEFAULT, flag=True,
                   unit="mm"),
               Arg("keep-active", "bool", "change it without making it the camera renders use", default=False,
                   flag=True)],
         example="camera --aim rock --lens 50", aliases=["cam"])
def camera_cmd(scene: Scene, name=None, at=AT_UNSET, aim=AIM_UNSET, lens=LENS_DEFAULT, **kw):
    keep_active = bool(kw.get("keep-active", kw.get("keep_active", False)))
    notes: List[str] = []
    aim_given = not _unset(aim, AIM_UNSET, scene, "obj|x,y,z")
    aim_name = None                                   # (None with aim_given: aim at everything)
    spot = _point(scene, aim) if aim_given else None  # --aim 0,0,0.3 (or 0 0 0.3): a point, not an object
    if aim_given and spot is None and not _all_word(scene, aim):
        aim_name = scene.get(str(aim).strip()).name
    cam: Optional[Obj] = None
    name = str(name).strip() or None if name is not None else None
    if name and _all_word(scene, name):               # 'camera all': the active camera, framing everything
        name = None
    if name:
        o = _find_named(scene, name)                  # ('camera my cam' twice: the same my_cam)
        if o is not None and o.kind == "camera":
            cam = o
        elif o is not None:                           # 'camera rock': a camera aimed at rock
            if not aim_given:
                aim_name, aim_given = o.name, True
            name = None
    if cam is None and not name:
        cam = _active_camera(scene)
    created = cam is None
    had_camera, was_active = _active_camera(scene) is not None or any(
        o.kind == "camera" for o in scene.objects.values()), scene.active_camera
    at_given = not _unset(at, AT_UNSET)
    eye = aim_pt = None
    if at_given:                                      # (checked before anything in the scene changes)
        eye = np.asarray(at, dtype=np.float64)
        if not np.isfinite(eye).all():
            raise C3DError("camera: --at needs 3 numbers like 0,-6,2")
        aim_pt = spot if spot is not None else _aim_point(scene, aim_name)
        if float(np.linalg.norm(aim_pt - eye)) < 1e-6:
            raise C3DError(f"camera: --at {_v3(eye)} is the point it would aim at. Give another --at, like "
                           f"{_off_point(eye)}")
    elif aim_given and not created:
        eye = np.asarray(scene.world_matrix(cam)[:3, 3], dtype=np.float64)
        aim_pt = spot if spot is not None else _aim_point(scene, aim_name)
        if float(np.linalg.norm(aim_pt - eye)) < 1e-6:
            raise C3DError(f"camera: {cam.name} sits on the point it would aim at. Move it first: camera --at "
                           f"{_off_point(eye)}")
    lens_given = lens is not LENS_DEFAULT
    L = _clamp_lens(lens, notes)
    if created:
        cam = _new_camera(scene, name, L)
        if name and cam.name != name.replace(" ", "_"):
            if cam.name.startswith("C3D_") and not name.startswith("C3D_"):
                notes.append(f"named {cam.name}: Mixxer owns names starting MX_, L_, CAM_ or FX_")
            else:
                notes.append(f"named {cam.name}: a name keeps letters, digits, _ . and -")
    elif lens_given:
        cam.data.lens_mm = L
    if at_given or (aim_given and not created):
        _place(scene, cam, eye, aim_pt)
    elif created or not lens_given:
        eye, aim_pt, box = P.default_view(scene, aim_name, cam.data.lens_mm)
        if spot is not None and float(np.linalg.norm(spot - eye)) > 1e-6:
            aim_pt = spot                             # (framed as usual, turned to the point)
        _place(scene, cam, eye, aim_pt)
        if box.note:
            notes.append(box.note)
    else:
        eye = np.asarray(scene.world_matrix(cam)[:3, 3], dtype=np.float64)
        aim_pt = None
    if aim_pt is not None:                            # (what it looks at, so a move keeps it aimed: move_cmd)
        cam.meta["aim"] = aim_name if aim_name is not None and spot is None else [float(v) for v in aim_pt]
        cam.meta["aim_at"] = [float(v) for v in aim_pt]
    if not keep_active:                               # (--keep-active: the camera renders use stays as it was)
        scene.active_camera = cam.name
    elif created and had_camera:                      # (adding it made it the render camera when none was set)
        scene.active_camera = was_active
    what = "added" if created else "set"
    msg = f"camera {cam.name} {what}: at {_v3(eye)}, {fmt_num(cam.data.lens_mm, 1)}mm"
    if aim_pt is not None:
        dist = float(np.linalg.norm(np.asarray(aim_pt) - eye))
        what_at = _v3(spot) if spot is not None and aim_pt is spot else aim_name or "the scene"
        msg += f", aiming at {what_at} ({fmt_num(dist)} m away)"
    if cam.data.anim is not None:
        notes.append(f"it still has the {cam.data.anim.preset or 'camera'} move; camclear removes it")
    inside = inside_note(scene, cam)
    if inside:
        notes.append(inside)
    lines = [msg] + (["  " + "; ".join(notes)] if notes else [])
    return Result("\n".join(lines), data={"camera": cam.name, "location": [float(v) for v in eye],
                                          "lens": float(cam.data.lens_mm), "created": created})


# ------------------------------------------------------------------------------------------------ cammove
def _list_frames(frames, k=6) -> str:
    frames = [int(f) for f in frames]
    if len(frames) <= k:
        return " ".join(str(f) for f in frames)
    return " ".join(str(f) for f in frames[:k - 1]) + f" ... {frames[-1]}"


_NUM_UNIT = re.compile(r"^([0-9]*\.?[0-9]+)(bpm|bars?|s|sec|secs|seconds?|m|min|mins|minutes?)?$")
_UNIT_WORDS = {"bpm": "bpm", "bar": "bars", "bars": "bars", "s": "s", "sec": "s", "secs": "s", "second": "s",
               "seconds": "s", "m": "min", "min": "min", "mins": "min", "minute": "min", "minutes": "min"}
_FILLER = {"at", "for", "with", "on", "round", "around", "about", "of", "the", "a", "an", "and", "to", "over", "in",
           "move", "camera", "cam", "please", "target"}


def _names_a_move(text: str) -> bool:
    t = P._norm_text(text)
    return bool(t) and (t in P.BY_KEY or t in P.BY_CODE or t in P.ALIASES
                        or t in {P._norm_text(p.name) for p in P.PRESETS})


def _read_move_words(scene: Scene, text: str) -> Tuple[str, Dict[str, Any]]:
    """What a small model may type after 'cammove': the move's name (in words too: half bar cuts), with an object to
    move round, a tempo and a length mixed in: 'slingshot rock 128 8', 'rock slingshot', 'idle 8 bars at 128 bpm'.
    A bare number of 40 or more is a tempo, under 40 a count of bars; a camera's name is the camera to move.
    -> (the move's words, {'target', 'camera', 'bpm', 'bars', 'seconds'} read from the others)."""
    text = str(text or "").strip()
    words = [w.strip(",;") for w in text.split() if w.strip(",;")]
    found: Dict[str, Any] = {}
    if len(words) <= 1 or _names_a_move(text):
        return text, found
    span = None                                       # the longest run of words that names a move exactly
    for n in range(len(words), 0, -1):
        for i in range(0, len(words) - n + 1):
            if _names_a_move(" ".join(words[i:i + n])):
                span = (i, i + n)
                break
        if span:
            break

    def put(key, value, word):
        if key in found and found[key] != value:
            what = {"bpm": "tempos", "bars": "lengths", "seconds": "lengths", "target": "objects",
                    "camera": "cameras"}[key]
            raise C3DError(f"cammove: two {what} in '{text}' ({found[key]} and {word}). Give one, e.g. "
                           f"cammove slingshot --target rock --bpm 128 --bars 8")
        found[key] = value

    move: List[str] = []
    i = 0
    while i < len(words):
        if span and span[0] <= i < span[1]:
            move.append(words[i])
            i += 1
            continue
        w = words[i]
        lw = w.lower()
        nxt = words[i + 1].lower() if i + 1 < len(words) and not (span and span[0] == i + 1) else ""
        o = _find(scene, w)
        m = _NUM_UNIT.match(lw)
        if o is not None and o.kind == "camera":
            put("camera", o.name, w)
        elif o is not None or lw in ALL_WORDS:
            put("target", o.name if o is not None else "all", w)
        elif ":" in lw and _length_s(lw) is not None:
            put("seconds", _length_s(lw), w)
        elif m:
            v, unit = float(m.group(1)), _UNIT_WORDS.get(m.group(2) or "")
            if unit is None and nxt in _UNIT_WORDS:
                unit = _UNIT_WORDS[nxt]
                i += 1
            if unit is None:
                unit = "bpm" if v >= 40 or "bars" in found else "bars"
            if unit == "bpm":
                put("bpm", v, w)
            elif unit == "bars":
                put("bars", max(1, int(round(v))), w)
            else:
                put("seconds", v * (60.0 if unit == "min" else 1.0), w)
        elif lw not in _FILLER:
            if span:                                  # the move is named already: an object name with a typo?
                names = [o.name for o in scene.objects.values()]
                close = difflib.get_close_matches(w, names, n=1, cutoff=0.5)
                hint = f" did you mean {close[0]}?" if close else ""
                raise C3DError(f"cammove: '{w}' is not an object, a tempo or a length.{hint} objects: "
                               f"{', '.join(names) or '(none)'}. e.g. cammove {' '.join(words[span[0]:span[1]])} "
                               f"--target {close[0] if close else 'all'} --bpm 128")
            move.append(w)
        i += 1
    if not move:
        raise C3DError(f"cammove: which move? '{text}' names none. e.g. cammove slingshot --bpm 128. "
                       f"List them: campresets")
    return " ".join(move), found


@command("cammove", group="camera", summary="bake a beat-synced camera move (see campresets)",
         args=[Arg("preset", "text", "move name or code, e.g. slingshot, half-bar-cuts, idle, MB15"),
               Arg("target", "obj", "object to move round, or all", default=TARGET_UNSET,
                   flag=True),
               Arg("bpm", "float", "song tempo", default=BPM_DEFAULT, flag=True),
               Arg("bars", "int", "length in bars of 4 beats (with --song: the whole song)", default=BARS_DEFAULT,
                   flag=True),
               Arg("seconds", "str", "length in seconds instead of bars, e.g. 12 or 1:30", default=SECONDS_UNSET,
                   flag=True),
               Arg("energy", "float", "0 calm, 1 as made, 1.5 busier (never the tempo)", default=1, flag=True),
               Arg("mirror", "bool", "left and right swapped: orbits turn the other way", default=False,
                   flag=True),
               Arg("seed", "int", "another take of eduard moves and of float", default=0, flag=True),
               Arg("song", "path", "a .wav file to take tempo and downbeat from", default=SONG_UNSET, flag=True),
               Arg("punch", "bool", "zoom punches on the beats (off: no pumps)", default=False, flag=True),
               Arg("offset", "float", "time of bar 1's first beat (s)", default=OFFSET_DEFAULT, flag=True),
               Arg("camera", "str", "camera to move, or leave out for the active one", default=CAMERA_UNSET,
                   flag=True)],
         example="cammove slingshot --bpm 128 --bars 8", aliases=["camanim", "cam-move"])
def cammove_cmd(scene: Scene, preset, target=TARGET_UNSET, bpm=BPM_DEFAULT, bars=BARS_DEFAULT,
                seconds=SECONDS_UNSET, energy=1, mirror=False, seed=0, song=SONG_UNSET, punch=False,
                offset=OFFSET_DEFAULT,
                camera=CAMERA_UNSET):
    preset, words = _read_move_words(scene, preset)
    p, _note = P.find_preset(preset)
    read_as: List[str] = []
    tgt = None if _unset(target, TARGET_UNSET, scene) else str(target)
    if "target" in words:
        if tgt is not None and tgt.lower() != words["target"].lower():
            raise C3DError(f"cammove: two objects to move round ({words['target']} and --target {tgt}). Give one")
        tgt = words["target"]
        read_as.append(f"--target {tgt}")
    if tgt is not None and tgt.lower() in ALL_WORDS and _find(scene, tgt) is None:
        tgt = None
    if tgt is not None:
        tgt = scene.get(tgt).name
    bpm_typed, bars_typed = bpm is not BPM_DEFAULT, bars is not BARS_DEFAULT
    for key, typed, flag in (("bpm", bpm_typed, bpm), ("bars", bars_typed, bars)):
        if key in words:
            if typed and float(flag) != float(words[key]):
                raise C3DError(f"cammove: two {'tempos' if key == 'bpm' else 'lengths'} ({fmt_num(words[key])} and "
                               f"--{key} {fmt_num(flag)}). Give one")
            read_as.append(f"--{key} {fmt_num(words[key])}")
    if "bpm" in words:
        bpm, bpm_typed = float(words["bpm"]), True
    if "bars" in words:
        bars, bars_typed = int(words["bars"]), True
    secs = _seconds(seconds)
    if "seconds" in words:
        if secs is not None and abs(secs - float(words["seconds"])) > 1e-9:
            raise C3DError(f"cammove: two lengths ({fmt_num(words['seconds'])}s and --seconds {seconds}). Give one")
        secs = float(words["seconds"])
        read_as.append(f"--seconds {fmt_num(secs)}")
    bpm_v, off_v = float(bpm), float(offset or 0.0)
    song_line = ""
    if not _unset(song, SONG_UNSET):
        path = os.path.expanduser(str(song))
        if not path.lower().endswith((".wav", ".wave")):
            raise C3DError(f"--song reads .wav files only, not {os.path.basename(path)}. Convert it first "
                           f"(e.g. ffmpeg -i song.mp3 song.wav) or give --bpm")
        est = TM.estimate_bpm(path, bpm=float(bpm) if bpm_typed else None)
        bpm_v = float(est["bpm"])
        if offset is OFFSET_DEFAULT:
            off_v = float(est["offset"])
        if secs is None and not bars_typed:
            secs = float(est["duration"])
        song_line = (f"song {os.path.basename(path)}: {fmt_num(bpm_v, 2)} bpm, bar 1 at {fmt_num(off_v, 3)}s, "
                     f"{fmt_num(est['duration'], 1)}s")
        if not bpm_typed and est.get("alt_bpm"):
            song_line += f" (feels twice as {'fast' if est['alt_bpm'] > bpm_v else 'slow'}? add --bpm " \
                         f"{fmt_num(est['alt_bpm'], 2)})"
        if est.get("strength", 9) < 2.0:
            song_line += " (weak beat: check it or give --bpm)"
    if "camera" in words:                             # ('cammove slingshot Camera2': the camera to move)
        if not _unset(camera, CAMERA_UNSET, scene) and str(camera).lower() != words["camera"].lower():
            raise C3DError(f"cammove: two cameras ({words['camera']} and --camera {camera}). Give one")
        camera = words["camera"]
        read_as.append(f"--camera {camera}")
    if _unset(camera, CAMERA_UNSET, scene):
        cam = _active_camera(scene)
    else:
        cam = _find_named(scene, str(camera))
        if cam is not None and cam.kind != "camera":
            raise C3DError(f"'{cam.name}' is a {cam.kind}, not a camera. Leave out --camera to use the active one")
    if cam is not None and tgt == cam.name:
        other = next((o.name for o in scene.objects.values() if o.kind in ("mesh", "points", "splats")), "all")
        raise C3DError(f"cammove: {cam.name} is the camera that moves; it cannot circle itself. Give an object, "
                       f"e.g. --target {other}")
    anim = P.bake(scene, preset, target=tgt, bpm=bpm_v, bars=int(bars), seconds=secs, energy=float(energy),
                  mirror=bool(mirror), seed=int(seed), offset_s=off_v, beats=None, lens_punch=bool(punch))
    if read_as:
        anim.params["notes"].insert(0, f"read as: cammove {p.key} {' '.join(read_as)}")
    created = cam is None                             # (made after the bake, so a failed bake leaves no camera)
    if created:
        cam = _new_camera(scene, None if _unset(camera, CAMERA_UNSET, scene) else str(camera), 35.0)
    if song_line:
        anim.params["song"] = os.path.abspath(os.path.expanduser(str(song)))
    cam.data.anim = anim
    _set_pose(scene, cam, anim.positions[0], quat_to_matrix3(anim.rotations[0].astype(np.float64)))
    cam.data.lens_mm = float(anim.lens_mm[0])
    scene.active_camera = cam.name
    pr = anim.params
    scene.frame_end = int(pr["frame_end"])
    cuts = pr["cuts"]
    length = f"{fmt_num(pr['seconds'], 2)}s"
    if pr["bars"]:
        length += f", {pr['bars']} bar{'' if pr['bars'] == 1 else 's'}"
    length += f" at {fmt_num(pr['bpm'], 2)} bpm"
    msg = (f"cammove {p.key} ({p.code}) on {cam.name}{' (new)' if created else ''}: frames {pr['frame_start']}-"
           f"{pr['frame_end']} ({length}), {len(cuts)} cuts, round {pr['target']}")
    lines = [msg]
    extra = []
    if cuts:
        extra.append(f"cuts at {_list_frames(cuts)}")
    if p.fisheye:
        extra.append(f"fisheye move: {fmt_num(P.FISHEYE_FALLBACK_MM)}mm lens here (Blender Cycles: real fisheye)")
    if pr["mirror"]:
        extra.append("mirrored")
    if pr["lens_punch"]:
        extra.append("zoom punch on the beats")
    if extra:
        lines.append("  " + "; ".join(extra))
    if song_line:
        lines.append("  " + song_line)
    if pr["notes"]:
        lines.append("  note: " + "; ".join(pr["notes"]))
    return Result("\n".join(lines), data={"camera": cam.name, "preset": p.key, "code": p.code,
                                          "frames": anim.n_frames, "frame_start": pr["frame_start"],
                                          "frame_end": pr["frame_end"], "cuts": list(cuts), "bpm": pr["bpm"],
                                          "bars": pr["bars"], "seconds": pr["seconds"], "notes": list(pr["notes"])})


# ------------------------------------------------------------------------------------------------ campresets
@command("campresets", group="camera", summary="list camera moves: fast, calm, a family, more or every",
         args=[Arg("kind", "text", "fast, medium, calm, all (the main list), a family (cuts orbit still crazy fisheye "
                                  "eduard basic), a bpm like 128, more (the moves left out of the main list) or every",
                   default="all")],
         mutates=False, needs_scene=False, example="campresets fast", aliases=["campreset", "cammoves"])
def campresets_cmd(kind="all"):
    items, title = P.list_presets(kind)
    if not items:
        return Result(f"no camera moves for '{kind}'. Try campresets all", data={"presets": []})
    lines = P.table(items, title)
    lines.append("use: cammove <key> --bpm 128 --bars 8 (fast = high motion; fisheye = 15 mm lens here)")
    shown = {p.key for p in items}
    left = [p for p in P.list_presets(kind, every=True)[0] if p.key not in shown]
    if left:                                          # (the main list keeps small models' context short)
        typed = " ".join(str(kind or "").split())
        base = P._norm_text(typed)
        more = "campresets more" if not base or P._group_of(base) == "all" else f"campresets {typed} more"
        lines.append(f"{len(left)} more not in this list: {more}" +
                     (f" (all {len(P.PRESETS)}: campresets every)" if more == "campresets more" else ""))
    return Result("\n".join(lines), data={"presets": [p.key for p in items], "more": [p.key for p in left]})


# ------------------------------------------------------------------------------------------------ camexport
@command("camexport", group="camera", summary="write the camera's keys as JSON for Blender",
         args=[Arg("file", "path", "output .json, or leave out for the data folder's out/", default=None),
               Arg("camera", "str", "camera to export, or leave out for the active one", default=CAMERA_UNSET,
                   flag=True)],
         mutates=False, example="camexport cam.json", aliases=["cam-export"])
def camexport_cmd(scene: Scene, file=None, camera=CAMERA_UNSET, session=None):
    if file and _unset(camera, CAMERA_UNSET, scene) and not os.path.splitext(str(file))[1] \
            and "/" not in str(file) and os.sep not in str(file):
        o = _find_named(scene, str(file))             # 'camexport Camera': the camera's name, not a file name
        if o is not None and o.kind == "camera":
            camera, file = o.name, None
    if _unset(camera, CAMERA_UNSET, scene):
        cam = _active_camera(scene)
        if cam is None:
            raise C3DError("no camera to export. Add one: camera, or bake a move: cammove idle")
    else:
        cam = _get_camera(scene, str(camera))
    data = {"format": "chimera3d-camera", "version": 1, "generator": f"Chimera3D {__version__} camexport"}
    data.update(P.export_keys(scene, cam))
    stem = "scene"
    if session is not None and getattr(session, "scene_path", None):
        stem = os.path.splitext(os.path.basename(session.scene_path))[0] or "scene"
    default_name = f"{cv.slugify(stem, 'scene')}_{cv.slugify(cam.name, 'camera')}.cam.json"   # (never a path)
    if not file:
        path = os.path.join(config.out_dir(), default_name)
    else:
        path = os.path.abspath(os.path.expanduser(str(file)))
        if os.path.isdir(path) or str(file).endswith(("/", os.sep)):
            path = os.path.join(path, default_name)
        elif not path.lower().endswith(".json"):
            path += ".json"
    try:                                              # (Blender's side refuses NaN: say so here instead)
        text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    except ValueError:
        raise C3DError(f"camexport: {cam.name} has a value that is not a number (NaN or infinity). Place it again "
                       f"(camera {cam.name} --at 0,-6,2) or bake its move again (cammove idle)") from None
    tmp = path + ".tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except OSError as e:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise C3DError(f"cannot write {path}: {e.strerror}. Give another path: camexport ~/cam.json")
    keys = data["keys"]
    what = data.get("preset") or "still"
    nc = len(data["cuts"])
    msg = (f"camexport {cam.name}: {len(keys)} key{'' if len(keys) == 1 else 's'}, frames {data['frame_start']}-"
           f"{data['frame_end']}, {nc} cut{'' if nc == 1 else 's'} ({what}, {data['fps']}fps)")
    hint = f"  Blender: blender -b your.blend --python {shlex.quote(BLENDER_APPLY)} -- {shlex.quote(path)}"
    return Result(msg + "\n" + hint, data={"path": path, "keys": len(keys), "cuts": list(data["cuts"]),
                                           "source": data["source"]}, files=[path])


# ------------------------------------------------------------------------------------------------ camclear
@command("camclear", group="camera", summary="remove the camera move (the camera stays)",
         args=[Arg("name", "str", "camera or all; leave out for the active one", default=None)],
         example="camclear", aliases=["cam-clear"])
def camclear_cmd(scene: Scene, name=None):
    if name and str(name).lower() in ("all", "*", "everything"):
        cams = [o for o in scene.objects.values() if o.kind == "camera"]
    elif name:
        cams = [_get_camera(scene, str(name))]
    else:
        c = _active_camera(scene)
        cams = [c] if c is not None else []
    if not cams:
        return Result("no camera in the scene: nothing to clear", changed=False)
    done = []
    for c in cams:
        if c.data.anim is not None:
            done.append(f"{c.name} ({c.data.anim.preset or 'move'}, {c.data.anim.n_frames} frames)")
            c.data.anim = None
    if not done:
        return Result(f"{', '.join(c.name for c in cams)}: no move to clear", changed=False)
    return Result("camclear: removed the move from " + ", ".join(done) + "; the camera keeps its first pose",
                  data={"cleared": [c.name for c in cams]})

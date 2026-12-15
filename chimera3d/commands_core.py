"""Built-in commands that every build has: help, tools, info, list, new, settings, undo, doctor."""
from __future__ import annotations

import math
import platform
import re

from . import __version__
from .registry import (COMMANDS, REGISTRY_WARNINGS, Arg, C3DError, Result, cheat_sheet, command, find_command,
                       lookup, number, ordered_commands, tool_schema)
from .scene import Scene


@command("help", group="help", summary="list commands, or explain one: help decimate",
         args=[Arg("topic", "text", "a command name, or a group like mesh", default=None)],
         mutates=False, needs_scene=False, example="help decimate", aliases=["?", "commands"])
def help_cmd(topic=None):
    if not topic or not str(topic).strip():
        return Result(cheat_sheet())
    words = str(topic).strip().lower().replace("--", "").split()
    groups = {c.group for c in COMMANDS.values()}
    t = "-".join(words)                       # 'help fill holes' -> fill-holes
    if lookup(t) is None and t not in groups:
        t = words[0]                          # 'help add cube', 'help camera move' -> the first word
    cmd = lookup(t)
    if cmd is not None:                       # a command (or alias) wins over a group of the same name
        text = cmd.help()
        if t in groups:
            others = [c.name for c in ordered_commands() if c.group == t and c is not cmd]
            if others:
                text += f"\nmore in [{t}]: {', '.join(others)}"
        return Result(text)
    if t in groups:
        return Result("\n".join(c.help() for c in ordered_commands() if c.group == t))
    notes: list = []
    text = find_command(t, notes=notes).help()           # ('help turn': rotate, as 'turn' runs it)
    return Result(text + (f"\n({'; '.join(notes)})" if notes else ""))


@command("tools", group="help", summary="tool schemas (JSON) for function-calling models",
         args=[Arg("group", "str", "only this group (e.g. mesh)", default=None)],
         mutates=False, needs_scene=False, example="tools mesh")
def tools_cmd(group=None):
    """The schemas as a JSON array (the message); with the global --json they are in data.schemas too."""
    import json as _json
    groups = {c.group for c in COMMANDS.values()} - {"help"}
    if group and group not in groups:
        raise C3DError(f"tools: no group '{group}'. groups: {', '.join(sorted(groups))}")
    cmds = [c for c in ordered_commands() if c.group not in ("help",) and (not group or c.group == group)]
    schemas = [tool_schema(c) for c in cmds]
    return Result(_json.dumps(schemas, indent=1), data={"count": len(cmds), "schemas": schemas})


@command("info", group="file", summary="show the scene: objects, sizes, materials",
         args=[Arg("obj", "str", "one object for more detail", default=None)],
         mutates=False, example="info", aliases=["status", "scene"])
def info_cmd(scene: Scene, obj=None):
    if obj and str(obj).strip().lower() in ("all", "*", "everything", "scene") and \
            str(obj).strip().lower() not in {n.lower() for n in scene.objects}:
        obj = None                            # 'info all': the whole scene
    if obj:
        o = scene.get(obj)
        lines = [scene.describe_object(o)]
        b = scene.bounds(o)
        if b is not None:
            lines.append(f"  bounds min {b[0][0]:.3f},{b[0][1]:.3f},{b[0][2]:.3f}  max {b[1][0]:.3f},{b[1][1]:.3f},{b[1][2]:.3f}")
        if o.kind == "mesh":
            m = o.data
            extra = [f"{m.n_verts:,} verts", "smooth" if m.smooth else "flat"]
            if m.colors is not None:
                extra.append("vertex colors")
            if m.uvs is not None:
                extra.append("uvs")
            lines.append("  " + ", ".join(extra))
            from . import rig
            line = rig.info_line(scene, o)                    # (a kept skeleton: its bones and clips)
            if line:
                lines.append(line)
            lines += _slab_info(scene, o)
        for name in o.materials:
            mt = scene.materials.get(name)
            if mt:                            # (an image texture covers the colour: 'matte, texture poster 60x40,')
                lines.append(f"  material {mt.name}: {scene.material_text(mt, size=True)} metal {mt.metallic:g} "
                             f"rough {mt.roughness:g}" + (f" glow {mt.emission_strength:g}" if mt.emission_strength else ""))
        keys = meta_keys(o)
        if keys:
            lines.append(f"  meta: {', '.join(keys)}")
        return Result("\n".join(lines))
    return Result(scene.summary(), data=scene.stats())


def meta_keys(o) -> list:
    """The meta keys info names for an object, sorted: every key but the commands' own bookkeeping, which says
    nothing to a reader: 'aim_at' (where a command last aimed a light or a camera, so a move keeps it aimed) and a
    camera's 'aim' (what the camera command aimed it at, for the same). A light's 'aim' stays, as it always read."""
    hidden = {"aim_at"} | ({"aim"} if o.kind == "camera" else set())
    return [k for k in sorted(o.meta or {}) if k not in hidden]


def _slab_info(scene: Scene, o) -> list:
    """info <obj>'s line for a mesh on a base slab (mesh_utils.slab_of), with the command that cuts it off (asked
    about this object: the scene line gives the fact only), else []."""
    from . import mesh_utils as mu
    s = mu.slab_of(scene, o)
    if not s:
        return []
    return [f"  slab: {mu.length_words(s['thickness'])} thick, {s['width']:.2f}x{s['depth']:.2f}m, {s['tris']:,} tris, "
            f"under {s['rest_w']:.2f}x{s['rest_d']:.2f}x{s['rest_h']:.2f}m of model: clean {o.name} --slab cuts it off"]


@command("list", group="file", summary="list every object name and type",
         mutates=False, aliases=["ls", "objects"])
def list_cmd(scene: Scene):
    if not scene.objects:
        return Result("(empty scene)")
    return Result("\n".join(f"{o.name} ({o.kind})" for o in scene.objects.values()),
                  data={"objects": [o.name for o in scene.objects.values()]})


@command("new", group="file", summary="start an empty scene (old one kept for undo)",
         args=[Arg("fps", "int", "frames per second", default=24, flag=True)], aliases=["clear", "reset"])
def new_cmd(scene: Scene, session=None, fps=24):
    f = int(fps)
    if not 1 <= f <= MAX_FPS:
        raise C3DError(f"fps must be 1-{MAX_FPS}, like 24 or 30")
    sc = Scene(fps=f)
    session.replace_scene(sc, note=False)      # (this result says it already)
    return Result("new empty scene (undo brings the old one back)" + (f", {f} fps" if f != 24 else ""))


# --------------------------------------------------------------------------
# settings: fps, frame range, resolution
# --------------------------------------------------------------------------

DEFAULT_RES = (1920, 1080)                     # Mixxer renders 1920x1080 at 24 fps
RES_WORDS = {"480p": (854, 480), "720p": (1280, 720), "hd": (1280, 720), "1080p": (1920, 1080),
             "fullhd": (1920, 1080), "fhd": (1920, 1080), "1440p": (2560, 1440), "2k": (2560, 1440),
             "qhd": (2560, 1440), "2160p": (3840, 2160), "4k": (3840, 2160), "uhd": (3840, 2160),
             "square": (1080, 1080), "vertical": (1080, 1920), "portrait": (1080, 1920)}
RES_HINT = "use 1920x1080, 1080p, 720p, 4k or square"
MAX_FPS = 240
MAX_FRAME = 1_048_574                          # Blender's last frame


def scene_resolution(scene: Scene):
    """(w, h) ints: Scene.resolution(), the reading the renderer and the exporters use (meta['resolution']
    [w, h] or a 'WxH' text, else 1920x1080 when it is missing or broken)."""
    return tuple(scene.resolution())


def parse_resolution(text) -> tuple:
    """'1920x1080', '1920*1080', '1080p', '720p', '4k', 'square', 'vertical', '16:9' -> (w, h)."""
    s = str(text).strip().lower().replace(" ", "").replace("×", "x").replace("*", "x")
    if s in RES_WORDS:
        return RES_WORDS[s]
    m = re.fullmatch(r"(\d{2,4})(p?)", s)                         # '900p', or a usual height alone: 16:9
    if m and int(m.group(1)) >= 16 and (m.group(2) or int(m.group(1)) in (480, 720, 1080, 1440, 2160)):
        h = int(m.group(1))
        return 2 * round(h * 16 / 9 / 2), h
    m = re.fullmatch(r"(\d+)x(\d+)", s)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.fullmatch(r"(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)", s)        # an aspect ratio: 1080 tall (wide when portrait)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        if a > 0 and b > 0:
            if a >= b:
                return 2 * round(1080 * a / b / 2), 1080
            return 1080, 2 * round(1080 * b / a / 2)
    raise C3DError(f"res: '{text}' is not a resolution. {RES_HINT}")


# a:b words read as a resolution when typed alone ('settings 16:9'); any other a:b is a length ('settings 3:30'
# is 3 minutes 30 seconds, --end). --res 5:7 typed as an option still takes any ratio.
COMMON_ASPECTS = {(1, 1), (4, 3), (16, 9), (16, 10), (21, 9), (2, 1), (3, 2), (5, 4), (32, 9), (3, 1), (4, 1)}


def common_aspect(tok) -> bool:
    """'16:9', '9:16', '4:3', '32:18', '2.35:1', '1:1.85': an aspect ratio people use (not '3:30' or '2:15')."""
    m = re.fullmatch(r"(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)", str(tok).strip().lower())
    if not m:
        return False
    a, b = m.group(1), m.group(2)
    if "." in a or "." in b:                   # cinema ratios: 2.35:1, 1.85:1
        return (b == "1" or a == "1") and float(a) > 0 and float(b) > 0
    a, b = int(a), int(b)
    if a == 0 or b == 0:
        return False
    g = math.gcd(a, b)
    a, b = a // g, b // g
    return (a, b) in COMMON_ASPECTS or (b, a) in COMMON_ASPECTS


def res_word(tok) -> bool:
    """A bare word that is plainly a resolution ('1080p', '4k', '1920x1080', 'square', '16:9'): 'settings 1080p'
    reads it as --res. A bare number is not one ('settings 30' stays a question), nor is an a:b that is no
    usual aspect ratio ('settings 3:30' is a song length: end_word)."""
    t = str(tok).strip().lower()
    if not t or t.replace(",", "").replace(".", "").isdigit():
        return False
    if ":" in t and not common_aspect(t):
        return False
    try:
        w, h = parse_resolution(t)
    except C3DError:
        return False
    return 16 <= w <= 16384 and 16 <= h <= 16384


_LENGTH_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes)$")


def end_word(tok) -> bool:
    """A bare word that is plainly a length for --end: 'settings 3:30', 'settings 2:15', 'settings 30s',
    'settings 1.5min' (not a usual aspect ratio such as 16:9, which is --res)."""
    t = str(tok).strip().lower()
    if _LENGTH_RE.match(t):
        return True
    m = re.fullmatch(r"(\d+):(\d\d)(?::(\d\d))?", t)
    return bool(m) and not common_aspect(t) and all(int(p) <= 59 for p in m.groups()[1:] if p)


def end_frame(text, start: int, fps: int) -> int:
    """--end: a frame number (240, 1,440), or a length from the start: '30s', '1.5min' (or 1.5m: minutes
    here, never a million frames), '2:15'."""
    t = str(text).strip().lower()
    secs = None
    m = _LENGTH_RE.match(t)
    if m:
        secs = float(m.group(1)) * (60.0 if m.group(2).startswith("m") else 1.0)
    elif re.fullmatch(r"\d+:\d{1,2}(?::\d{1,2})?", t):
        parts = t.split(":")
        if any(int(p) > 59 for p in parts[1:]):
            raise C3DError(f"end: '{text}' is not a time. use minutes:seconds like 2:15, or a length like 30s")
        secs = 0.0
        for part in parts:
            secs = secs * 60.0 + float(part)
    if secs is not None:
        if secs <= 0:
            raise C3DError(f"end: '{text}' is no length. use a frame like 240 or a length like 30s")
        return int(start) + max(1, int(round(secs * fps))) - 1
    try:
        return int(round(number(t, "int")))
    except (ValueError, OverflowError):
        raise C3DError(f"end: '{text}' is not a frame or a length. use a frame like 240 or a length like 30s")


def _ratio(w: int, h: int) -> str:
    g = math.gcd(w, h)
    a, b = w // g, h // g
    return f"{a}:{b}" if max(a, b) <= 32 else f"{w / h:.2f}:1"


def _moves(scene: Scene):
    return [o for o in scene.objects.values()
            if o.kind == "camera" and o.data is not None and getattr(o.data, "anim", None) is not None]


def _baked_fps(cam, scene_fps: int) -> int:
    """The fps a camera move was baked at (its params), else the scene's."""
    pr = cam.data.anim.params if isinstance(cam.data.anim.params, dict) else {}
    try:
        v = float(pr.get("fps", scene_fps))
        return int(round(v)) if math.isfinite(v) and v > 0 else int(scene_fps)
    except (TypeError, ValueError):
        return int(scene_fps)


MAX_ASPECT = 20.0                              # wider or taller than 20:1 is a typo (exports keep 1:20 - 20:1)


@command("settings", group="file", summary="show or set fps, frame range and resolution",
         args=[Arg("fps", "int", "frames per second (Mixxer renders 24)", default=None, flag=True),
               Arg("start", "int", "first frame", default=None, flag=True),
               Arg("end", "str", "last frame, or a length from the start like 30s or 2:15", default=None,
                   flag=True, show="N", accepts=end_word),
               Arg("res", "str", "resolution: 1920x1080, 1080p, 720p, 4k or square", default=None, flag=True,
                   show="WxH", accepts=res_word)],
         example="settings --fps 30 --res 1080p", aliases=["timeline"])
def settings_cmd(scene: Scene, fps=None, start=None, end=None, res=None):
    """Show or change fps, the frame range and the render size. A bare size word or an fps typed alone work
    too ('settings 1080p', 'settings 4k', 'settings 30fps', 'settings 30 fps'). When the first frame moves,
    camera moves keep their frames (frame i is still scene frame start + i) and their params' frame numbers
    (cuts, hits, beat_frames, frame_start/end) move with them, so they stay scene frames."""
    w, h = scene_resolution(scene)
    changes = []
    if fps is not None:
        f = int(fps)
        if not 1 <= f <= MAX_FPS:
            raise C3DError(f"fps must be 1-{MAX_FPS}, like 24 or 30")
        if f != int(scene.fps):
            for cam in _moves(scene):
                baked = _baked_fps(cam, int(scene.fps))
                if baked != f:
                    raise C3DError(f"camera {cam.name} has a move baked at {baked} fps. run 'camclear {cam.name}', "
                                   f"change fps, then cammove again")
            changes.append(f"fps {scene.fps} -> {f}")
            scene.fps = f
    s0, e0 = int(scene.frame_start), int(scene.frame_end)
    s = s0 if start is None else int(start)
    e = e0 if end is None else end_frame(end, s, int(scene.fps))
    for what, v in (("start", s), ("end", e)):
        if not 0 <= v <= MAX_FRAME:
            raise C3DError(f"{what} frame must be 0-{MAX_FRAME:,}, like 1 or 240")
    if e < s:
        hint = f"settings --start {s} --end {s + max(e0 - s0, 1)}" if start is not None else f"settings --end {s + 1}"
        raise C3DError(f"end frame {e} is before start frame {s}. example: {hint}")
    if (s, e) != (s0, e0):
        changes.append(f"frames {s0}-{e0} -> {s}-{e}")
        scene.frame_start, scene.frame_end = s, e
        if s != s0:                                # moves play from the first frame: their params follow
            from .io.convert import renumber_camera_params
            for cam in _moves(scene):
                renumber_camera_params(cam.data.anim, s, int(scene.fps))
    wrote = False
    if res is not None:
        nw, nh = parse_resolution(res)
        if not (16 <= nw <= 16384 and 16 <= nh <= 16384):
            raise C3DError(f"res: {nw}x{nh} is out of range (16-16384 each). {RES_HINT}")
        if max(nw / nh, nh / nw) > MAX_ASPECT:
            raise C3DError(f"res: {nw}x{nh} is wider or taller than {MAX_ASPECT:g}:1. {RES_HINT}")
        if (nw, nh) != (w, h) or list(scene.meta.get("resolution") or []) != [nw, nh]:
            if (nw, nh) != (w, h):
                changes.append(f"resolution {w}x{h} -> {nw}x{nh}")
            scene.meta["resolution"] = [int(nw), int(nh)]
            w, h, wrote = nw, nh, True
    n = int(scene.frame_end) - int(scene.frame_start) + 1
    secs = n / max(int(scene.fps), 1)
    now = (f"{scene.fps} fps, frames {scene.frame_start}-{scene.frame_end} ({n:,} frames, {secs:.4g}s), "
           f"{w}x{h} ({_ratio(w, h)})")
    lines = [("settings: " + "; ".join(changes) + f"\nnow: {now}") if changes else f"settings: {now}"]
    if changes:
        for cam in _moves(scene):          # a move plays from the scene's first frame (render, export)
            fs = int(scene.frame_start)
            fe = fs + cam.data.anim.n_frames - 1
            if fe < int(scene.frame_end):
                lines.append(f"note: {cam.name}'s move covers frames {fs}-{fe}; to fill {fs}-{scene.frame_end}: "
                             f"cammove again")
            elif fe > int(scene.frame_end):
                lines.append(f"note: {cam.name}'s move covers frames {fs}-{fe}, past the last frame "
                             f"({scene.frame_end})")
    if any(c.startswith("resolution") for c in changes):
        lines.append("note: camera renders and exports take this shape; preview pictures are render --size N "
                     "pixels on the long side")
    data = {"fps": int(scene.fps), "frame_start": int(scene.frame_start), "frame_end": int(scene.frame_end),
            "resolution": [int(w), int(h)]}
    return Result("\n".join(lines), data=data, changed=bool(changes) or wrote)


@command("undo", group="file", summary="go back one step (up to 3)", mutates=False)
def undo_cmd(scene: Scene, session=None):
    from .cli import pop_undo
    if session.dirty:
        raise C3DError("undo must be its own command (not inside do/run after other changes)")
    if not pop_undo(session.scene_path):
        raise C3DError("nothing to undo")
    session._scene = None
    return Result("undone. now: " + session.scene.summary().splitlines()[0])


@command("version", group="help", summary="show the Chimera3D version", mutates=False, needs_scene=False)
def version_cmd():
    return Result(f"Chimera3D {__version__}")


def _mb(n: int) -> str:
    return f"{n / 1e6:.0f} MB" if n >= 10e6 else f"{n / 1e6:.1f} MB"


@command("doctor", group="help", summary="check setup: python packages, data folder, models",
         args=[Arg("tidy", "bool", "delete the macOS '._' files in the data folder", default=False, flag=True)],
         mutates=False, needs_scene=False, example="doctor --tidy")
def doctor_cmd(tidy=False, session=None):
    import os

    from . import config
    from .cli import LOAD_ERRORS
    lines = [f"Chimera3D {__version__} | python {platform.python_version()} | {platform.system()} {platform.machine()}"]
    for mod in ("numpy", "PIL", "onnxruntime", "fontTools", "brotli"):
        try:
            m = __import__(mod)
            lines.append(f"  ok   {mod} {getattr(m, '__version__', '')}")
        except Exception:
            lines.append(f"  --   {mod} not installed" + (" (needed for photo->3D)" if mod == "onnxruntime" else ""))
    problem = config.data_dir_problem()
    data_dir = None if problem else config.data_dir()
    lines.append(f"  data folder: {data_dir}" if data_dir else f"  !! {problem}")
    try:
        lines.append(f"  models: {config.models_dir()}")
        models = config.installed_models()
        lines.append(f"  depth models: {', '.join(models) if models else 'none yet. get one with: models fetch da3'}")
    except OSError:                                # (the models live in the data folder that is not there)
        models = []
        lines.append("  depth models: not known (they are in the data folder, which is not there)")
    bp = config.blender_path()
    lines.append(f"  blender: {bp or 'not found (optional)'}")
    lines.append(f"  commands: {len(COMMANDS)}")
    data = {"load_errors": list(LOAD_ERRORS), "warnings": list(REGISTRY_WARNINGS), "models": models,
            "data_dir": data_dir, "data_dir_problem": problem}
    if session is not None:                        # the scene and its undo copies: where, and how big
        try:
            sp = session.scene_path
            size = os.path.getsize(sp) if os.path.isfile(sp) else 0
            undo = sum(os.path.getsize(p) for p in session.undo_paths() if os.path.isfile(p))
            lines.append(f"  scene: {sp} ({_mb(size)}, undo copies {_mb(undo)})" if os.path.isfile(sp)
                         else f"  scene: {sp} (none yet)")
            data.update(scene=sp, scene_bytes=size, undo_bytes=undo)
        except (C3DError, OSError) as e:
            lines.append(f"  scene: {e}")
    try:
        if data_dir is None:
            pass
        elif tidy:
            n, freed = config.remove_sidecars()
            lines.append(f"  removed {n} macOS '._' file{'' if n == 1 else 's'} from the data folder ({_mb(freed)} freed)")
            data.update(sidecars_removed=n, bytes_freed=freed)
        else:
            found = config.sidecars()
            n = len(found)
            if n:
                size = sum(config.disk_bytes(p) for p in found)
                lines.append(f"  macOS '._' files in the data folder: {n} ({_mb(size)}). remove them: doctor --tidy")
            else:
                lines.append("  macOS '._' files in the data folder: none")
            data["sidecars"] = n
    except OSError as e:
        lines.append(f"  could not scan the data folder: {e.strerror or e}")
    for e in LOAD_ERRORS:
        lines.append(f"  !! {e}")
    for w in REGISTRY_WARNINGS:
        lines.append(f"  !! {w}")
    return Result("\n".join(lines), data=data)

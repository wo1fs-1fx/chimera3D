"""Render commands: render, views, turntable, animate.

All use the pure-numpy preview renderer in chimera3d/render (no GPU, no Blender). Results
are files in the renders folder by default, with one short line of facts about the image
(how much of the frame the scene fills, cut-off edges, darkness) so a model can check its
work without looking.

Near misses are read rather than rejected: a view, number, object name, 'all' or a
true/false word in the file slot means what it says ('render top', 'render 1024',
'render rock' frames the rock, 'render --transparent yes'), and a bare file name goes in
the renders folder (as 'save' and 'export' put bare names in the out folder).

'render --view photo' and 'views --photo' look through the camera a photo was taken with
(objects made by 'photo') and say how much of the picture the result covers and how far
its colours are off. Animations (turntable, animate) render at most ANIM_PIXELS output
pixels in all (fewer frames, with a note), and any file over what Chimera carries
(32 MB a file) gets the same note exports give.
"""
from __future__ import annotations

import math
import os
import re
import time
from typing import Optional, Tuple

from ..registry import Arg, C3DError, Result, command
from ..scene import Scene

VIEW_CHOICES = ["three-quarter", "front", "back", "left", "right", "top", "camera", "photo"]
VIEW_HELP = "camera angle: three-quarter, front, back, left, right, top, camera, or photo (as the photo saw it)"
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp")
ANIM_EXT = (".gif", ".webp")
ALL_WORDS = ("all", "*", "everything", "whole")
TRUE_WORDS = ("true", "yes", "on", "1", "y")
FALSE_WORDS = ("false", "no", "off", "0", "n")
TRANSPARENT_WORDS = ("transparent", "transparency", "alpha", "nobg", "no-bg", "no-background")
PHOTO_WORDS = ("photo", "photo-view", "photo-camera", "photocam")
GEOM = ("mesh", "points", "splats")


def _render():
    from .. import render as r
    return r


def _clamp(v, lo, hi, name, notes):
    try:
        x = int(round(float(v)))
    except (TypeError, ValueError, OverflowError):
        raise C3DError(f"{name} must be a number like {lo if lo > 1 else hi // 2}")
    if x < lo or x > hi:
        y = max(lo, min(hi, x))
        notes.append(f"{name} {x} -> {y} (allowed {lo}-{hi})")
        return y
    return x


def _stem(session) -> str:
    p = getattr(session, "scene_path", None) or "scene.c3d"
    s = os.path.splitext(os.path.basename(p))[0] or "scene"
    return _safe(s)


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s)) or "x"


def _out_path(file: Optional[str], default_name: str, exts: Tuple[str, ...], notes) -> str:
    from ..config import renders_dir
    if not file:
        return os.path.join(renders_dir(), default_name + exts[0])
    path = os.path.expanduser(str(file))
    if path.endswith(("/", os.sep)) or os.path.isdir(path):
        return os.path.abspath(os.path.join(path, default_name + exts[0]))
    if not os.path.dirname(path):  # a bare name goes in the renders folder, like save/export
        path = os.path.join(renders_dir(), path)
    root, ext = os.path.splitext(path)
    low = ext.lower()
    if low in exts:
        return os.path.abspath(path)
    if re.fullmatch(r"\.[a-z0-9]{1,5}", low or "") and re.search(r"[a-z]", low):
        notes.append(f"{low[1:]} is not supported here; wrote {exts[0][1:]}")
        return os.path.abspath(root + exts[0])
    return os.path.abspath(path + exts[0])


def _write(fn, path, payload, **kwargs) -> str:
    """fn(payload, path, **kwargs) (save_image / save_animation); a folder that cannot be
    written is a plain error, not a traceback."""
    try:
        return fn(payload, path, **kwargs)
    except OSError as e:
        raise C3DError(f"cannot write {path} ({e.strerror or type(e).__name__}). "
                       "give another file name, or leave it out for the renders folder")


try:   # the limit 'export' notes (Chimera carries 32 MB a file)
    from .file_ops import CHIMERA_FILE_LIMIT
except Exception:   # pragma: no cover  (file_ops broken or renamed: the same number)
    CHIMERA_FILE_LIMIT = 30 * 1024 * 1024


def _mb(n: int) -> str:
    return f"{n / (1024 * 1024):.1f} MB"


def _size_note(path: str, smaller: str) -> str:
    """The export note for a written file over what Chimera carries; '' when it fits."""
    try:
        n = os.path.getsize(path)
    except OSError:
        return ""
    if n <= CHIMERA_FILE_LIMIT:
        return ""
    return f"note: {os.path.basename(path)} is {_mb(n)}, over what Chimera carries (32 MB a file). {smaller}"


def _anim_smaller(path: str, fewer: str, size: int) -> str:
    """What to type for a smaller animation: ``fewer`` frames, half the size, or WebP."""
    tip = f"make it smaller: {fewer} or --size {max(32, size // 2)}"
    if not path.lower().endswith(".webp"):
        tip += f", or write {os.path.splitext(os.path.basename(path))[0]}.webp (WebP is far smaller)"
    return tip


def _is_number(s) -> bool:
    try:
        return math.isfinite(float(str(s)))
    except ValueError:
        return False


_SIZE_WORD_RE = re.compile(r"^(\d{2,5})\s*(?:px|pixels?)?(?:\s*[x×*]\s*(\d{2,5})\s*(?:px|pixels?)?)?$")


def _size_word(tok) -> Optional[int]:
    """A picture size typed in the file slot: '1080x1080', '1920x1080' (the long side), '1080px', '720p'
    -> pixels; None for anything else (a bare number is handled by each command)."""
    t = str(tok).strip().lower()
    if _is_number(t):
        return None
    m = _SIZE_WORD_RE.match(t)
    if m and (m.group(2) or re.search(r"px|pixel", t)):
        return max(int(m.group(1)), int(m.group(2) or 0))
    if re.fullmatch(r"\d{3,4}p|4k|2k|hd|fhd|uhd|qhd", t):
        from ..commands_core import parse_resolution
        try:
            return max(parse_resolution(t))
        except C3DError:
            return None
    return None


def _plain(tok: str) -> bool:
    """A bare word: no folder and no file extension."""
    t = str(tok).strip()
    return bool(t) and "/" not in t and os.sep not in t and not os.path.splitext(t)[1]


def _scene_object(scene: Scene, tok: str):
    """The object a bare word names (exact, then case-insensitive), or None."""
    t = str(tok).strip()
    if t in scene.objects:
        return scene.objects[t]
    low = {k.lower(): k for k in scene.objects}
    k = low.get(t.lower())
    return scene.objects[k] if k else None


def _target(r, o, notes):
    """Framing sphere for one object named in the file slot (None = frame the whole scene)."""
    if o.kind not in GEOM:
        notes.append(f"'{o.name}' is a {o.kind}; showed the whole scene")
        return None
    if not o.visible:
        notes.append(f"'{o.name}' is hidden ('show {o.name}' brings it back); showed the whole scene")
        return None
    sph = r.object_sphere([o.name])
    if sph[2]:
        notes.append(f"'{o.name}' has nothing to draw; showed the whole scene")
        return None
    return sph


EMPTY = "the scene is empty or all hidden: nothing to show (add, import or show an object)"


def _faceless(scene: Scene) -> list:
    """Visible meshes with vertices but no faces (they draw nothing, as in Blender)."""
    return [o.name for o in scene.objects.values()
            if o.kind == "mesh" and o.visible and o.data is not None and o.data.n_verts and not o.data.n_faces]


def _facts(info: dict, scene: Scene, camera_view: bool) -> list:
    """Short, checkable facts about a rendered image (and nothing speculative)."""
    out = []
    if info.get("empty"):
        return out
    faceless = _faceless(scene)
    if faceless:
        names = ", ".join(faceless[:3]) + (f" and {len(faceless) - 3} more" if len(faceless) > 3 else "")
        out.append(f"{names}: vertices but no faces, so nothing is drawn ('to-points {faceless[0]}' "
                   "shows them as points)")
    cov = float(info.get("coverage", 0.0))
    if cov < 0.002 and not (faceless and not info.get("tris") and not info.get("points") and not info.get("splats")):
        out.append("almost nothing visible: check hidden objects, object size or where the camera looks")
    cut = info.get("cut_off") or {}
    if camera_view and cut:
        items = [f"{name} ({', '.join(edges)})" for name, edges in list(cut.items())[:3]]
        more = f" and {len(cut) - 3} more" if len(cut) > 3 else ""
        out.append("cut off at the frame edge: " + ", ".join(items) + more)
    if cov >= 0.002 and info.get("brightness", 1.0) < 0.12:
        if info.get("lights") == "scene":
            out.append("very dark: add a light or raise its power")
        else:  # the studio rig is bright: the surfaces themselves are dark
            out.append("very dark: the colours are near black")
    if info.get("splat_budget_hit"):
        out.append("too many large splats: some far ones were skipped")
    if info.get("point_budget_hit"):
        out.append("points are huge on screen: some far ones were skipped (smaller: pointsize <obj> 0.01)")
    return out


def _content(r, scene: Optional[Scene] = None) -> str:
    if r.empty:
        return EMPTY
    parts = []
    if r.meshes.n_faces:
        parts.append(f"{r.meshes.n_faces:,} tris")
    if r.points.n:
        parts.append(f"{r.points.n:,} points")
    if r.splats.n:
        parts.append(f"{r.splats.n:,} splats")
    if not parts and scene is not None and _faceless(scene):
        return "0 tris"
    return ", ".join(parts) or EMPTY


@command("render", group="render", summary="render a preview image (PNG) of the scene",
         args=[Arg("file", "path", "file .png/.jpg/.webp (bare name: renders folder), or an object to frame",
                   default=None),
               Arg("view", "str", VIEW_HELP, default="three-quarter", flag=True),
               Arg("size", "int", "image size in pixels (long side)", default=512, flag=True),
               Arg("frame", "int", "scene frame for the camera view; omit for the first", default=None, flag=True),
               Arg("transparent", "bool", "transparent background", default=False, flag=True),
               Arg("samples", "int", "anti-aliasing 1-4 (2 = 2x2 per pixel)", default=2, flag=True)],
         mutates=False, example="render --view front --size 768", aliases=["preview", "snapshot"])
def render_cmd(scene: Scene, file=None, view="three-quarter", size=512, frame=None, transparent=False,
               samples=2, session=None):
    R = _render()
    from ..render.views import ALIASES, VIEWS
    notes = []
    target = None   # an object named in the file slot: frame the view on it
    if file:  # near misses: 'render front', 'render 3/4', 'render 1024', 'render rock', 'render all'
        f = str(file).strip()
        low = f.lower()
        plain = _plain(f)
        exact = scene.objects.get(f)
        if exact is not None and exact.kind == "camera":   # 'render Camera': through that camera
            target, file = exact, None
        elif low == "photo" and _scene_object(scene, f) is not None:   # an object named 'photo' (photo.png)
            target, file = _scene_object(scene, f), None
            notes.append("framed the object 'photo' (the photo's own camera: render --view photo)")
        elif low in VIEWS:
            view, file = low, None
        elif plain and low in ALL_WORDS:
            file = None
        elif plain and transparent and low in TRUE_WORDS + FALSE_WORDS:  # '--transparent yes'
            transparent, file = low in TRUE_WORDS, None
        elif plain and low in TRANSPARENT_WORDS:
            transparent, file = True, None
        elif plain and _scene_object(scene, f) is not None:   # objects before view aliases ('hero')
            target, file = _scene_object(scene, f), None
        elif low in ALIASES:                                  # '3/4', '34', 'iso', 'side'
            view, file = ALIASES[low], None
        elif plain and _is_number(f):
            size, file = f, None
        elif plain and _size_word(f) is not None:            # 'render 1080x1080', 'render 1080px'
            size, file = _size_word(f), None
            notes.append(f"read '{f}' as --size {size} (the long side)")
        elif plain and not any(ch.isdigit() for ch in f) and R.view_name(f) not in (None, "photo"):
            view, file = R.view_name(f), None   # typos: 'frnt'; not 'shot1', and 'photos' stays a file name
    through = None   # a camera named in the file slot (not necessarily the active one)
    if target is not None and target.kind == "camera":  # 'render cam2': through that camera
        view, through, target = "camera", target.name, None
    vname = R.view_name(view)
    if vname is None:
        notes.append(f"unknown view '{view}'; showed three-quarter (views: {', '.join(VIEW_CHOICES)})")
        vname = "three-quarter"
    size = _clamp(size, 16, 4096, "size", notes)
    samples = _clamp(samples, 1, 4, "samples", notes)
    if frame is not None and vname == "photo":
        notes.append("--frame is for --view camera; ignored it")
        frame = None
    elif frame is not None and vname != "camera":
        from ..render.views import active_camera
        if active_camera(scene) is not None:
            vname = "camera"
            notes.append("--frame uses the scene camera; showed --view camera")
        else:
            notes.append("--frame needs a camera (add one with 'camera'); ignored it")
    if vname == "photo":
        R.photo_object(scene, target.name if target is not None else None)   # no photo object: a plain error
    t0 = time.time()
    rend = R.Renderer(scene)
    restore_cam = scene.active_camera
    sphere = None
    if through is not None:
        scene.active_camera = through   # restored right after the view is made
    elif target is not None and vname == "camera":
        notes.append(f"the camera view shows what the camera sees; '{target.name}' not framed")
        target = None
    elif target is not None and vname != "photo":
        sphere = _target(rend, target, notes)
        if sphere is None:
            target = None
    try:
        if vname == "photo":   # the camera the photo was taken with (the named object's, else the first)
            v, w, h = R.photo_view(scene, size, target.name if target is not None else None, sphere=rend.sphere)
        else:
            v, w, h = rend.view(vname, size, frame, sphere)
    finally:
        scene.active_camera = restore_cam
    rgba, info = rend.render(v, w, h, samples=samples, transparent=bool(transparent),
                             rig="world" if v.name == "camera" else "camera", keep_alpha=v.name == "photo")
    check = None
    if v.name == "photo":
        pic = R.photo_picture(scene, scene.objects[v.meta["object"]])
        check = R.photo_check(rgba, info.pop("alpha"), pic) if pic is not None else None
    if v.name == "camera":
        default = (f"{_stem(session)}_camera" + (f"_{_safe(through)}" if through and through != restore_cam else "")
                   + (f"_f{int(v.frame):04d}" if frame is not None else ""))
    elif target is not None:
        default = f"{_stem(session)}_{_safe(target.name)}_{v.name}"
    else:
        default = f"{_stem(session)}_{v.name}"
    path = _out_path(file, default, IMAGE_EXT, notes)
    _write(R.save_image, path, rgba)
    secs = time.time() - t0
    if v.name == "camera":
        label = f"camera {v.meta.get('camera', '')} frame {v.frame}".strip()
    elif v.name == "photo":
        label = f"photo of {v.meta['object']}"
    else:
        label = v.name + (f" of {target.name}" if target is not None else "")
    head = f"render {label} {w}x{h} in {secs:.2f}s: {_content(rend, scene)}"
    if not info.get("empty"):
        head += f"; fills {round(100 * info['coverage'])}% of frame"
        if info.get("lights") == "studio" and rend.meshes.n_faces:
            head += " (studio lights)"
    if info.get("samples", samples) < samples:
        notes.append(f"samples {samples} -> {info['samples']} at this size (memory)")
    big = _size_note(path, f"make it smaller: --size {max(16, size // 2)} or a .jpg")
    extra = ([v.note] if v.note else []) + ([R.photo_check_line(check)] if check else []) \
        + _facts(info, scene, v.name == "camera") + notes + ([big] if big else [])
    msg = head + ("\n" + "; ".join(extra) if extra else "")
    data = {"path": path, "view": v.name, "width": w, "height": h, "seconds": round(secs, 2),
            "coverage": info["coverage"], "edges": info["edges"], "brightness": info["brightness"],
            "frame": v.frame, "lights": info["lights"],
            "object": (v.meta["object"] if v.name == "photo" else (target.name if target is not None else None))}
    if v.name == "photo":
        data["photo"] = check
    return Result(msg, data=data, files=[path])


@command("views", group="render", summary="2x2 sheet: front, right, top, three-quarter",
         args=[Arg("file", "path", "file .png/.jpg/.webp (bare name: renders folder), or an object to frame",
                   default=None),
               Arg("size", "int", "sheet size in pixels (the height with --photo)", default=768, flag=True),
               Arg("photo", "bool", "add the photo's own view and the picture (objects made by 'photo')",
                   default=False, flag=True)],
         mutates=False, example="views --size 1024", aliases=["contact", "sheet"])
def views_cmd(scene: Scene, file=None, size=768, photo=False, session=None):
    R = _render()
    notes = []
    target = None
    if file and _plain(file):
        f = str(file).strip()
        if _is_number(f):
            size, file = f, None
        elif _size_word(f) is not None:                     # 'views 1024x1024'
            size, file = _size_word(f), None
            notes.append(f"read '{f}' as --size {size}")
        elif f.lower() in ALL_WORDS:
            file = None
        elif _scene_object(scene, f) is not None:
            target, file = _scene_object(scene, f), None
        elif f.lower() in PHOTO_WORDS:   # 'views photo': the sheet with the photo view
            photo, file = True, None
        elif f.lower() in VIEW_CHOICES or (not any(ch.isdigit() for ch in f)
                                           and R.view_name(f) not in (None, "photo")):
            notes.append(f"views always shows front, right, top and three-quarter (one view: render --view "
                         f"{R.view_name(f)})")
            file = None
    size = _clamp(size, 64, 4096, "size", notes)
    src = None   # whose photo camera: the framed object's when it came from a photo, else the first
    if photo:    # no object made from a photo: a plain error before any work
        from ..render.views import has_photo
        if target is not None and has_photo(target):
            src = target.name
        R.photo_object(scene, src)
    t0 = time.time()
    rend = R.Renderer(scene)
    sphere = _target(rend, target, notes) if target is not None else None
    if sphere is None:
        target = None
    check = None
    if photo:
        sheet, info = R.photo_sheet(scene, size=size, renderer=rend, sphere=sphere, name=src)
        check = info.get("photo")
        if info.get("note"):
            notes.insert(0, info["note"])
        if check:
            notes.insert(0, R.photo_check_line(check))
        tiles = (f"front, right, top / three-quarter, photo of {info['object']}, "
                 + ("picture" if check else "no picture stored"))
    else:
        sheet, info = R.contact_sheet(scene, size=size, renderer=rend, sphere=sphere)
        tiles = "front, right / top, three-quarter"
    base = f"{_stem(session)}_{_safe(target.name)}" if target is not None else _stem(session)
    path = _out_path(file, base + ("_photo_views" if photo else "_views"), IMAGE_EXT, notes)
    _write(R.save_image, path, sheet)
    secs = time.time() - t0
    n, wide = sheet.shape[0], sheet.shape[1]
    of = f" of {target.name}" if target is not None else ""
    head = f"views{of} {wide}x{n} ({tiles}) in {secs:.2f}s: {_content(rend, scene)}"
    if not rend.empty:
        head += f"; fills {round(100 * info['coverage'])}% of each view"
    big = _size_note(path, f"make it smaller: --size {max(64, size // 2)} or a .jpg")
    if big:
        notes.append(big)
    msg = head + ("\n" + "; ".join(notes) if notes else "")
    data = {"path": path, "size": n, "seconds": round(secs, 2), "coverage": info["coverage"],
            "object": target.name if target is not None else None}
    if photo:
        data.update(width=wide, photo=check, photo_object=info["object"])
    return Result(msg, data=data, files=[path])


@command("turntable", group="render", summary="spinning preview animation (GIF or WebP)",
         args=[Arg("file", "path", "file .gif/.webp (bare name: renders folder), or an object to spin round",
                   default=None),
               Arg("frames", "int", "frames in one full turn", default=24, flag=True),
               Arg("size", "int", "image size in pixels", default=384, flag=True)],
         mutates=False, example="turntable spin.gif --frames 36", aliases=["spin", "orbit"])
def turntable_cmd(scene: Scene, file=None, frames=24, size=384, session=None):
    R = _render()
    notes = []
    target = None
    if file and _plain(file):
        f = str(file).strip()
        if _is_number(f):
            frames, file = f, None
            notes.append(f"took {frames} as --frames")
        elif _size_word(f) is not None:                     # 'turntable 512px'
            size, file = _size_word(f), None
            notes.append(f"read '{f}' as --size {size}")
        elif f.lower() in ALL_WORDS:
            file = None
        elif _scene_object(scene, f) is not None:
            target, file = _scene_object(scene, f), None
    frames = _clamp(frames, 2, 360, "frames", notes)
    size = _clamp(size, 32, 1024, "size", notes)
    cap = max(2, R.ANIM_PIXELS // (size * size))
    if frames > cap:   # 360 frames at 1024 px ran 11 minutes and wrote an 85 MB GIF
        notes.append(f"frames {frames} -> {cap} at {size} px (at most {R.ANIM_PIXELS // 1_000_000}M pixels in all; "
                     f"a smaller --size keeps more frames)")
        frames = cap
    t0 = time.time()
    rend = R.Renderer(scene)
    sphere = _target(rend, target, notes) if target is not None else None
    if sphere is None:
        target = None
    name = f"{_stem(session)}_{_safe(target.name)}_turntable" if target is not None else f"{_stem(session)}_turntable"
    path = _out_path(file, name, ANIM_EXT, notes)
    imgs, info = R.turntable_frames(scene, frames=frames, size=size, renderer=rend, sphere=sphere)
    _write(R.save_animation, path, imgs, duration_ms=100)
    del imgs
    secs = time.time() - t0
    kind = "WebP" if path.lower().endswith(".webp") else "GIF"
    of = f" of {target.name}" if target is not None else ""
    head = (f"turntable{of} {frames} frames {size}x{size} in {secs:.1f}s ({kind}, one turn = "
            f"{frames * 0.1:.1f}s): {_content(rend, scene)}")
    big = _size_note(path, _anim_smaller(path, f"--frames {max(2, frames // 2)}", size))
    if big:
        notes.append(big)
    msg = head + ("\n" + "; ".join(notes) if notes else "")
    return Result(msg, data={"path": path, "frames": frames, "size": size, "seconds": round(secs, 2),
                             "bytes": os.path.getsize(path) if os.path.exists(path) else 0,
                             "object": target.name if target is not None else None}, files=[path])


@command("animate", group="render", summary="preview the camera animation (GIF or WebP)",
         args=[Arg("file", "path", "file .gif/.webp (bare name: renders folder)", default=None),
               Arg("every", "int", "render every Nth frame", default=2, flag=True),
               Arg("size", "int", "image size in pixels (long side)", default=384, flag=True)],
         mutates=False, example="animate --every 4", aliases=["playblast"])
def animate_cmd(scene: Scene, file=None, every=2, size=384, session=None):
    R = _render()
    from ..render.views import active_camera, camera_frames
    notes = []
    restore_cam = scene.active_camera
    if file and _plain(file):
        f = str(file).strip()
        o = _scene_object(scene, f)
        if _is_number(f):
            every, file = f, None
            notes.append(f"took {every} as --every")
        elif _size_word(f) is not None:                     # 'animate 512px'
            size, file = _size_word(f), None
            notes.append(f"read '{f}' as --size {size}")
        elif f.lower() in ALL_WORDS:
            file = None
        elif o is not None and o.kind == "camera":   # 'animate cam2': that camera's move
            scene.active_camera, file = o.name, None
        elif o is not None:
            notes.append(f"animate shows the camera's move; '{o.name}' is not a camera")
            file = None
    try:
        cam = active_camera(scene)
        if cam is None:
            raise C3DError("no camera in the scene. add one with 'camera' and give it motion with 'cammove', "
                           "or use 'turntable' to spin around the scene")
        first, count = camera_frames(scene)
        if count == 0:
            raise C3DError(f"camera '{cam.name}' has no animation. give it motion with 'cammove' "
                           "(see 'campresets'), or use 'turntable' to spin around the scene")
        every = _clamp(every, 1, 100, "every", notes)
        size = _clamp(size, 32, 1024, "size", notes)
        path = _out_path(file, f"{_stem(session)}_animate", ANIM_EXT, notes)
        t0 = time.time()
        rend = R.Renderer(scene)
        from ..render.views import camera_aspect, image_size
        fw, fh = image_size(size, camera_aspect(scene))
        most = max(2, min(150, R.ANIM_PIXELS // (fw * fh)))
        imgs, nums, info = R.camera_animation_frames(scene, every=every, size=size, renderer=rend, max_frames=most)
    finally:
        scene.active_camera = restore_cam
    if info.get("raised"):
        why = f"under {most} frames" + (f" at {fw}x{fh} (at most {R.ANIM_PIXELS // 1_000_000}M pixels in all)"
                                        if most < 150 else "")
        notes.append(f"every {every} -> {info['every']} to stay {why}")
    fps = max(1, int(scene.fps or 24))
    dur = 1000.0 * info["every"] / fps
    n_imgs = len(imgs)
    _write(R.save_animation, path, imgs, duration_ms=dur)
    del imgs
    secs = time.time() - t0
    kind = "WebP" if path.lower().endswith(".webp") else "GIF"
    head = (f"animate camera {cam.name}: frames {nums[0]}-{first + count - 1} every {info['every']} "
            f"({n_imgs} images) {info['width']}x{info['height']} in {secs:.1f}s "
            f"({kind} at {fps / info['every']:.1f} fps, real time)")
    big = _size_note(path, _anim_smaller(path, f"--every {info['every'] * 2}", size))
    if big:
        notes.append(big)
    msg = head + ("\n" + "; ".join(notes) if notes else "")
    return Result(msg, data={"path": path, "frames": n_imgs, "first": nums[0], "every": info["every"],
                             "seconds": round(secs, 2), "bytes": os.path.getsize(path) if os.path.exists(path) else 0},
                  files=[path])

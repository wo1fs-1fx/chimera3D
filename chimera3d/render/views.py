"""Views for the preview renderer.

Blender camera convention: a camera looks down its local -Z with local +Y up; its
rotation matrix has columns (right, up, back). The lens is in mm on a 36 mm sensor that
spans the image WIDTH (Blender's HORIZONTAL sensor fit), as on Mixxer's cameras and on
the camera 'camexport' + blender_apply.py key in Blender, and as the camera moves are
planned: a portrait frame keeps the horizontal field of view and shows more above and
below. Camera renders take their shape from Scene.resolution() (default 1920x1080).

Named views orbit the scene's bounding sphere, which is fitted to a 50 mm lens with a
small margin, so every named view (and every turntable frame) shows the whole scene at
the same scale:

    front          camera at -Y looking +Y (Blender's Front view)
    back           camera at +Y looking -Y
    right          camera at +X looking -X
    left           camera at -X looking +X
    top            camera at +Z looking down, +Y up
    three-quarter  front-right, 25 degrees above (the default)
    camera         the scene's active camera (its baked animation at a frame, if any)
    photo          the camera the photo was taken with, for an object made by 'photo':
                   obj.meta['photo'] 'camera' (where it stood, in the object's own space)
                   looking +Y ('look'/'up' when a command stored them), 'fov' (horizontal,
                   vertical degrees); it moves, turns and scales with the object, so a
                   good result looks like the picture
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from ..scene import C3DError, Scene, look_at_matrix3, quat_to_matrix3

VIEWS = ("three-quarter", "front", "back", "left", "right", "top", "camera", "photo")
NAMED = {  # name -> (azimuth deg from front toward right, elevation deg)
    "front": (0.0, 0.0),
    "back": (180.0, 0.0),
    "right": (90.0, 0.0),
    "left": (-90.0, 0.0),
    "top": (0.0, 90.0),
    "three-quarter": (45.0, 25.0),
}
ALIASES = {
    "3/4": "three-quarter", "34": "three-quarter", "3q": "three-quarter", "quarter": "three-quarter",
    "threequarter": "three-quarter", "three_quarter": "three-quarter", "three quarter": "three-quarter",
    "persp": "three-quarter", "perspective": "three-quarter", "iso": "three-quarter",
    "isometric": "three-quarter", "default": "three-quarter", "hero": "three-quarter",
    "side": "right", "profile": "right", "rear": "back", "behind": "back", "above": "top",
    "overhead": "top", "plan": "top", "cam": "camera", "active": "camera", "scene": "camera",
    "shot": "camera", "frontal": "front", "photo-camera": "photo", "photo camera": "photo",
    "photocam": "photo", "photo-view": "photo", "photo view": "photo",
}
DEFAULT_LENS = 50.0
SENSOR = 36.0
MARGIN = 1.08
GEOM = ("mesh", "points", "splats")


def view_name(name: Optional[str]) -> Optional[str]:
    """Normalise a view name (aliases and near misses); None if it is not a view."""
    if name is None:
        return None
    s = str(name).strip().lower().replace("_", "-")
    if s in VIEWS:
        return s
    if s in ALIASES:
        return ALIASES[s]
    s2 = s.replace("-", " ")
    if s2 in ALIASES:
        return ALIASES[s2]
    import difflib
    close = difflib.get_close_matches(s, list(VIEWS) + list(ALIASES), n=1, cutoff=0.75)
    if close:
        return ALIASES.get(close[0], close[0])
    return None


@dataclass
class View:
    name: str
    position: np.ndarray                 # (3,) world
    rotation: np.ndarray                 # (3,3) columns: right, up, back (camera looks down -Z)
    lens_mm: float = DEFAULT_LENS
    sensor_mm: float = SENSOR
    clip_start: float = 0.01
    clip_end: float = 1e6
    frame: Optional[int] = None
    note: str = ""
    meta: dict = field(default_factory=dict)

    def focal_px(self, width: int, height: int) -> float:
        """Focal length in pixels. The sensor spans the image width (Blender's HORIZONTAL
        sensor fit, Mixxer's and blender_apply's), so the horizontal field of view is the
        lens's at any image shape: a portrait frame shows more above and below."""
        return float(self.lens_mm) / float(self.sensor_mm) * float(width)

    def to_camera(self, pts: np.ndarray) -> np.ndarray:
        """World points (N,3) -> camera space (x right, y up, z back; visible points have z < 0)."""
        return (np.asarray(pts, dtype=np.float64) - self.position) @ self.rotation

    @property
    def forward(self) -> np.ndarray:
        return -self.rotation[:, 2]


# --------------------------------------------------------------------------
# framing
# --------------------------------------------------------------------------

def _visible_geometry(scene: Scene, only=None):
    for o in scene.objects.values():
        if only is not None and o.name not in only:
            continue
        if o.visible and o.kind in ("mesh", "points", "splats") and o.data is not None \
                and len(getattr(o.data, "positions", ())):
            yield o


def _uniform_scale(m4: np.ndarray) -> float:
    det = abs(float(np.linalg.det(m4[:3, :3])))
    return det ** (1.0 / 3.0) if det > 0 and math.isfinite(det) else 1.0


def bounding_sphere(scene: Scene, only=None) -> Tuple[np.ndarray, float, bool]:
    """(centre, radius, empty) of everything visible (or of the objects named in ``only``):
    mesh vertices, point discs and the 3-sigma extent of splats. An empty scene gives a unit
    sphere at the origin."""
    pts, ext = [], []
    for o in _visible_geometry(scene, only):
        m = scene.world_matrix(o)
        p = np.asarray(o.data.positions, dtype=np.float64) @ m[:3, :3].T + m[:3, 3]
        good = np.isfinite(p).all(axis=1)
        if not good.all():
            p = p[good]
        if not len(p):
            continue
        s = _uniform_scale(m)
        if o.kind == "points":
            r = o.data.radii
            if r is not None and len(r) == len(good):
                e = np.abs(np.asarray(r, dtype=np.float64))[good] * s
            else:
                e = np.full(len(p), abs(float(o.data.point_size)) * s)
        elif o.kind == "splats":
            sc = np.asarray(o.data.scales, dtype=np.float64)
            if len(sc) == len(good):
                e = 3.0 * np.abs(sc[good]).max(axis=1) * s   # 3 sigma: where a splat fades out
            else:
                e = np.zeros(len(p))
        else:
            e = np.zeros(len(p))
        e = np.nan_to_num(e, nan=0.0, posinf=0.0)
        pts.append(p)
        ext.append(e)
    if not pts:
        return np.zeros(3), 1.0, True
    P = np.concatenate(pts)
    E = np.concatenate(ext)
    lo = P.min(axis=0)
    hi = P.max(axis=0)
    c = (lo + hi) / 2.0
    dist = np.linalg.norm(P - c, axis=1)
    # every centre counts; the extents (point discs, splat blobs) only up to their 99th
    # percentile, so a few huge background splats cannot shrink the whole scene
    r = float(max(dist.max(), np.percentile(dist + E, 99) if len(P) > 100 else (dist + E).max()))
    if not math.isfinite(r) or r <= 0:
        r = max(float(np.max(hi - lo)) / 2.0, 0.0)
    if r <= 1e-6:
        r = 0.5 if r <= 0 else max(r, 1e-3)
    return c, r, False


def framing_distance(radius: float, width: int, height: int, lens: float = DEFAULT_LENS,
                     sensor: float = SENSOR, margin: float = MARGIN) -> float:
    """Camera distance at which a sphere of ``radius`` fits the image with a margin (the
    sensor spans the width, as in View.focal_px; the shorter side decides)."""
    f = lens / sensor * width
    half = math.atan(min(width, height) / 2.0 / f)
    return radius * margin / math.sin(half)


def orbit_view(center, radius: float, azimuth: float, elevation: float, width: int, height: int,
               name: str = "orbit", lens: float = DEFAULT_LENS, scene_sphere=None) -> View:
    """A camera on the framing sphere: azimuth 0 = front (-Y), 90 = right (+X); elevation up.
    ``scene_sphere`` (centre, radius): everything that must stay inside the far plane when the
    view frames only part of the scene."""
    center = np.asarray(center, dtype=np.float64)
    az = math.radians(azimuth)
    el = math.radians(max(-90.0, min(90.0, elevation)))
    d = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
    dist = framing_distance(radius, width, height, lens)
    eye = center + d * dist
    if abs(elevation) > 89.0:
        # straight down/up: keep +Y up on screen (Blender's top view), rotated with the azimuth
        up = np.array([-math.sin(az), math.cos(az), 0.0])
    else:
        up = np.array([0.0, 0.0, 1.0])
    R = look_at_matrix3(eye, center, up)
    near = max((dist - radius) * 0.5, dist * 1e-4, 1e-6)
    far = dist + radius * 2.0 + 1.0
    if scene_sphere is not None:
        sc_c, sc_r = np.asarray(scene_sphere[0], dtype=np.float64), float(scene_sphere[1])
        reach = float(np.linalg.norm(eye - sc_c)) + sc_r * 1.01 + 1.0
        if math.isfinite(reach):
            far = max(far, reach)
    return View(name=name, position=eye, rotation=R, lens_mm=lens, sensor_mm=SENSOR,
                clip_start=near, clip_end=far, meta={"azimuth": azimuth, "elevation": elevation})


def named_view(scene: Scene, name: str, width: int, height: int, sphere=None, scene_sphere=None) -> View:
    """An orbit view by name ('camera' and 'photo' are not orbits: three-quarter here)."""
    name = view_name(name) or "three-quarter"
    if name not in NAMED:
        name = "three-quarter"
    c, r, _ = sphere if sphere is not None else bounding_sphere(scene)
    az, el = NAMED[name]
    return orbit_view(c, r, az, el, width, height, name=name, scene_sphere=scene_sphere)


# --------------------------------------------------------------------------
# the scene camera
# --------------------------------------------------------------------------

def _orthonormal(m3: np.ndarray) -> np.ndarray:
    try:
        u, _, vt = np.linalg.svd(np.asarray(m3, dtype=np.float64))
    except np.linalg.LinAlgError:
        return np.eye(3)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def active_camera(scene: Scene):
    """The active camera object, or the first camera, or None."""
    if scene.active_camera and scene.active_camera in scene.objects \
            and scene.objects[scene.active_camera].kind == "camera":
        return scene.objects[scene.active_camera]
    for o in scene.objects.values():
        if o.kind == "camera":
            return o
    return None


def camera_frames(scene: Scene) -> Tuple[int, int]:
    """(first, count) of the frames the active camera's animation covers (count 0 = none)."""
    o = active_camera(scene)
    anim = getattr(o.data, "anim", None) if o is not None else None
    if anim is None or anim.n_frames == 0:
        return scene.frame_start, 0
    n = anim.n_frames
    span = scene.frame_end - scene.frame_start + 1
    if span >= 1:
        n = min(n, span)
    return scene.frame_start, n


def camera_view(scene: Scene, frame: Optional[int] = None) -> Optional[View]:
    """The scene's active camera at ``frame`` (its CameraAnim when present), or None."""
    o = active_camera(scene)
    if o is None:
        return None
    cam = o.data
    lens = float(getattr(cam, "lens_mm", DEFAULT_LENS) or DEFAULT_LENS)
    sensor = float(getattr(cam, "sensor_mm", SENSOR) or SENSOR)
    clip_start = float(getattr(cam, "clip_start", 0.05) or 0.05)
    clip_end = float(getattr(cam, "clip_end", 500.0) or 500.0)
    m = scene.world_matrix(o)
    pos = m[:3, 3].astype(np.float64)
    R = _orthonormal(m[:3, :3])
    fr = scene.frame_start if frame is None else int(frame)
    note = ""
    anim = getattr(cam, "anim", None)
    if anim is not None and anim.n_frames > 0:
        n = anim.n_frames
        i = fr - scene.frame_start
        if i < 0 or i >= n:
            note = f"frame {fr} is outside the camera animation ({scene.frame_start}-{scene.frame_start + n - 1}); used the nearest"
        i = max(0, min(n - 1, i))
        p = np.asarray(anim.positions[i], dtype=np.float64)
        q = np.asarray(anim.rotations[i], dtype=np.float64)
        if np.isfinite(p).all():
            pos = p
        if np.isfinite(q).all() and np.linalg.norm(q) > 1e-9:
            R = quat_to_matrix3(q)
        if i < len(anim.lens_mm) and math.isfinite(float(anim.lens_mm[i])) and float(anim.lens_mm[i]) > 0:
            lens = float(anim.lens_mm[i])
    if not math.isfinite(lens) or lens <= 0:
        lens = DEFAULT_LENS
    if not math.isfinite(sensor) or sensor <= 0:
        sensor = SENSOR
    clip_start = clip_start if math.isfinite(clip_start) and clip_start > 0 else 0.05
    clip_end = clip_end if math.isfinite(clip_end) and clip_end > clip_start else 1e6
    return View(name="camera", position=pos, rotation=R, lens_mm=lens, sensor_mm=sensor,
                clip_start=clip_start, clip_end=clip_end, frame=fr, note=note,
                meta={"camera": o.name})


def camera_aspect(scene: Scene) -> float:
    """Width/height for camera renders: Scene.resolution() (meta['resolution'] [w, h] or 'WxH';
    else 1920x1080, Mixxer's), the shape Blender renders that camera at."""
    try:
        w, h = scene.resolution()
        a = float(w) / float(h)
        if a > 0 and math.isfinite(a):
            return a
    except (AttributeError, TypeError, ValueError, ZeroDivisionError):
        pass
    return 16.0 / 9.0


def image_size(size: int, aspect: float) -> Tuple[int, int]:
    """Long side = size."""
    size = int(size)
    if aspect >= 1.0:
        return size, max(2, int(round(size / aspect)))
    return max(2, int(round(size * aspect))), size


# --------------------------------------------------------------------------
# the photo camera (objects made by 'photo')
# --------------------------------------------------------------------------

NO_PHOTO = ("no object in the scene came from a photo, so there is no photo view. make one with "
            "'photo <image>' (or 'recipe photo-to-mixxer <image>'), or use --view front")


def _photo_meta(o) -> Optional[dict]:
    """obj.meta['photo'] when it holds a usable camera (3 finite numbers) and a horizontal fov."""
    ph = o.meta.get("photo") if isinstance(getattr(o, "meta", None), dict) else None
    if not isinstance(ph, dict):
        return None
    try:
        cam = np.asarray(ph.get("camera"), dtype=np.float64).reshape(-1)
        fov = np.asarray(ph.get("fov"), dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if cam.shape != (3,) or not np.isfinite(cam).all() or not len(fov) or not (0.5 < fov[0] < 179.0):
        return None
    return ph


def has_photo(o) -> bool:
    """True when an object was made by 'photo' (it has a usable photo camera)."""
    return _photo_meta(o) is not None


def _photo_axes(ph: dict) -> np.ndarray:
    """The photo camera's axes in its object's own space, columns (right, up, back): looking
    along meta 'look' (default +Y) with 'up' (default +Z) up. ('look'/'up' let a command that
    bakes a turn into the geometry keep the camera; 'photo' itself writes neither.)"""
    def unit(v, default):
        try:
            a = np.asarray(v, dtype=np.float64).reshape(3)
        except (TypeError, ValueError):
            return np.asarray(default, dtype=np.float64)
        n = float(np.linalg.norm(a))
        return a / n if np.isfinite(a).all() and n > 1e-9 else np.asarray(default, dtype=np.float64)
    f = unit(ph.get("look"), (0.0, 1.0, 0.0))
    up = unit(ph.get("up"), (0.0, 0.0, 1.0))
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6:                     # up along the look: any upright frame
        r = np.cross(f, (0.0, 0.0, 1.0)) if abs(f[2]) < 0.9 else np.cross(f, (0.0, 1.0, 0.0))
    r /= np.linalg.norm(r)
    return np.column_stack([r, np.cross(r, f), -f])


def photo_object(scene: Scene, name: Optional[str] = None):
    """The object whose photo camera the photo view uses: ``name`` (it must come from a photo),
    else the first visible object made by 'photo' (else the first hidden one). C3DError when
    there is none."""
    if name is not None:
        o = scene.objects.get(name)
        if o is None or _photo_meta(o) is None:
            made = [x.name for x in scene.objects.values() if x.kind in GEOM and _photo_meta(x) is not None]
            tip = f"photo view of {made[0]}: render {made[0]} --view photo" if made else NO_PHOTO.split(". ", 1)[1]
            raise C3DError(f"'{name}' was not made from a photo, so it has no photo view. {tip}")
        return o
    found = [o for o in scene.objects.values() if o.kind in GEOM and _photo_meta(o) is not None]
    if not found:
        raise C3DError(NO_PHOTO)
    return next((o for o in found if o.visible), found[0])


def photo_view(scene: Scene, size: int, name: Optional[str] = None, sphere=None) -> Tuple[View, int, int]:
    """-> (View, width, height): the photo's own camera (see the module notes), the image in
    the photo's shape with its long side ``size``. ``sphere`` (centre, radius): the scene, for
    the clip planes."""
    o = photo_object(scene, name)
    ph = _photo_meta(o)
    fov = np.asarray(ph.get("fov"), dtype=np.float64).reshape(-1)
    tx = math.tan(math.radians(float(fov[0])) / 2.0)
    ty = math.tan(math.radians(float(fov[1])) / 2.0) if len(fov) > 1 and 0.5 < fov[1] < 179.0 else tx * 0.75
    m = scene.world_matrix(o)
    pos = m[:3, :3] @ np.asarray(ph["camera"], dtype=np.float64).reshape(3) + m[:3, 3]
    R = _orthonormal(m[:3, :3] @ _photo_axes(ph))
    sph = sphere if sphere is not None else bounding_sphere(scene)
    c, r = np.asarray(sph[0], dtype=np.float64), float(sph[1])
    dist = float(np.linalg.norm(pos - c))
    near = max((dist - r) * 0.5, r * 1e-4, 1e-6) if math.isfinite(dist) else 1e-3
    far = dist + 2.0 * r + 1.0 if math.isfinite(dist) else 1e6
    w, h = image_size(size, tx / ty)
    v = View(name="photo", position=pos, rotation=R, lens_mm=SENSOR / 2.0 / tx, sensor_mm=SENSOR,
             clip_start=near, clip_end=far, meta={"object": o.name, "fov": [float(x) for x in fov[:2]]})
    if not o.visible:
        v.note = f"'{o.name}' is hidden ('show {o.name}' brings it back)"
    return v, w, h


def resolve_view(scene: Scene, name: str, size: int, frame: Optional[int] = None, sphere=None,
                 scene_sphere=None):
    """-> (View, width, height). 'camera' falls back to three-quarter when there is no camera;
    'photo' raises C3DError when no object came from a photo. ``sphere`` frames named views on
    it; ``scene_sphere`` keeps the rest inside the far plane."""
    name = view_name(name) or "three-quarter"
    if name == "photo":
        return photo_view(scene, size, sphere=scene_sphere if scene_sphere is not None else sphere)
    if name == "camera":
        v = camera_view(scene, frame)
        if v is not None:
            w, h = image_size(size, camera_aspect(scene))
            return v, w, h
        v = named_view(scene, "three-quarter", size, size, sphere, scene_sphere)
        v.note = "no camera in the scene; showed three-quarter"
        return v, size, size
    return named_view(scene, name, size, size, sphere, scene_sphere), size, size


def unknown_view_error(name: str) -> C3DError:
    return C3DError(f"unknown view '{name}'. use one of: {', '.join(VIEWS)}")

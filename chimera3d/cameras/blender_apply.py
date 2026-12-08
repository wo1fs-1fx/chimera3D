"""Apply a Chimera3D camera move (the JSON from `c3d camexport`) to a Blender 5.2 scene, the way Mixxer keys its
section cameras: plain keys on a plain camera (no constraints, no drivers), rotation as quaternions, Linear keys
every half frame and, before each cut, the old shot's last key Constant plus a key a quarter frame later on the new
shot, so with motion blur (shutter 0.5, centred) no frame mixes two shots.

    blender -b file.blend --python blender_apply.py -- cam.json [--camera NAME] [--out out.blend] [--no-save]
        keys the camera (NAME, else the JSON's camera, made if missing) and saves the .blend (in place, or --out)
    import blender_apply; blender_apply.apply("cam.json", camera_object)      (inside Blender)

Blender 5.2: Action.fcurves is gone, so the keys go through the action's slot and channelbag
(bpy_extras.anim_utils.action_ensure_channelbag_for_slot). Needs nothing but Blender itself (no Chimera3D import).
A fisheye move (Mixxer's MF presets) becomes a panoramic Fisheye Equisolid camera when the scene renders in Cycles;
in EEVEE it stays a wide perspective lens (the JSON's 15 mm).
load() checks the whole file before apply() makes or keys anything: a bad file changes nothing in the scene.
"""
import json
import math
import os
import sys

try:
    import bpy  # noqa: F401
except ImportError:                                    # (imported outside Blender: only the helpers below work)
    bpy = None

RESERVED = ("MX_", "MX ", "L_", "CAM_", "FX_", "AUDIO_CTRL")      # names Mixxer reuses: never create them
INTERP = {"CONSTANT": 0, "LINEAR": 1}                             # Keyframe.interpolation enum order in 5.2
MARK = "C3D "                                                     # our timeline markers start with this
MAXFRAME = 1048574                                                # Blender's frame limit (either sign)
MAX_FPS = 32767                                                   # RenderSettings.fps' top
FAR = 1e9                                                         # metres: beyond this a value is broken, not far


def _not_export(path):
    return ValueError("%s is not a Chimera3D camera export (make one with: c3d camexport)" % path)


def _broken(path, what):
    return ValueError("%s: %s (make it again with: c3d camexport)" % (path, what))


def _shown(v):
    """A value for an error message, cut short."""
    r = repr(v)
    return r if len(r) <= 40 else r[:37] + "..."


def _num(v, lo=-FAR, hi=FAR):
    """v as a float in lo..hi, else None (true/false, text, NaN, infinities and huge numbers are not numbers here)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        x = float(v)
    except OverflowError:                             # (an int too big for a float)
        return None
    return x if math.isfinite(x) and lo <= x <= hi else None


def _vec(v, n):
    """A list of n numbers (each within FAR), else None."""
    if not isinstance(v, (list, tuple)) or len(v) != n:
        return None
    out = [_num(x) for x in v]
    return None if any(x is None for x in out) else out


def _opt(d, key, path, what, lo, hi, default=None, where=""):
    """An optional number entry: missing or null -> default; there but not a number in lo..hi -> ValueError."""
    v = d.get(key)
    if v is None:
        return default
    x = _num(v, lo, hi)
    if x is None:
        raise _broken(path, "%s%s is %s, not %s" % (where, key, _shown(v), what))
    return x


def check(d, path="the camera JSON"):
    """Check a parsed camexport dict through and through (every key, marker, cut and frame number, the camera and
    the scene values apply() sets), so nothing can fail half way through keying. path names the file in errors.
    -> a copy with the values apply() uses: numbers as floats or ints, keys sorted by frame, optional entries filled
    in (None where apply() picks the value). Raises ValueError."""
    if not isinstance(d, dict) or d.get("format") != "chimera3d-camera" or not isinstance(d.get("keys"), list):
        raise _not_export(path)
    if not d["keys"]:
        raise _broken(path, "it has no camera keys")
    keys = []
    for i, k in enumerate(d["keys"]):
        n = i + 1
        if not isinstance(k, dict):
            raise _broken(path, "key %d is not an object" % n)
        f = _num(k.get("frame"), -MAXFRAME, MAXFRAME)
        if f is None:
            raise _broken(path, "key %d has no frame number (%d to %d)" % (n, -MAXFRAME, MAXFRAME))
        loc = _vec(k.get("location"), 3)
        if loc is None:
            raise _broken(path, "key %d has no location (3 numbers)" % n)
        q = _vec(k.get("rotation_quaternion"), 4)
        if q is None or sum(c * c for c in q) < 1e-12:
            raise _broken(path, "key %d has no rotation_quaternion (4 numbers, not all 0)" % n)
        lens = _opt(k, "lens", path, "a focal length in mm above 0", 1e-6, 1e6, 35.0, where="key %d's " % n)
        it = k.get("interpolation")
        it = it.upper() if isinstance(it, str) else "LINEAR"
        keys.append({"frame": f, "location": loc, "rotation_quaternion": q, "lens": lens,
                     "interpolation": it if it in INTERP else "LINEAR"})
    keys.sort(key=lambda k: k["frame"])
    out = dict(d)
    out["keys"] = keys
    cam = d.get("camera")
    if cam is not None and not isinstance(cam, str):
        raise _broken(path, "camera is %s, not a name" % _shown(cam))
    out["camera"] = (cam.strip() or None) if cam is not None else None
    fps = _opt(d, "fps", path, "frames per second (1 to %d)" % MAX_FPS, 1.0, MAX_FPS)
    out["fps"] = None if fps is None else int(round(fps))
    for key in ("frame_start", "frame_end"):
        v = _opt(d, key, path, "a frame number (%d to %d)" % (-MAXFRAME, MAXFRAME), -MAXFRAME, MAXFRAME)
        out[key] = None if v is None else int(round(v))
    if out["frame_start"] is not None and out["frame_end"] is not None and out["frame_end"] < out["frame_start"]:
        raise _broken(path, "frame_end %d is before frame_start %d" % (out["frame_end"], out["frame_start"]))
    out["sensor_width"] = _opt(d, "sensor_width", path, "a sensor width in mm above 0", 1e-6, 1e6, 36.0)
    out["clip_start"] = _opt(d, "clip_start", path, "a distance above 0", 1e-9, FAR, 0.05)
    out["clip_end"] = _opt(d, "clip_end", path, "a distance above 0", 1e-9, FAR, 1000.0)
    fe = d.get("fisheye")
    if not fe:                                        # (missing, null, false or {}: no fisheye, as before)
        out["fisheye"] = None
    elif isinstance(fe, dict):
        out["fisheye"] = {"lens": _opt(fe, "lens", path, "a focal length in mm above 0", 1e-6, 1e6, 14.6,
                                       where="fisheye "),
                          "fov": _opt(fe, "fov", path, "an angle in degrees above 0", 1e-6, 3600.0, 180.0,
                                      where="fisheye ")}
    else:
        raise _broken(path, "fisheye is %s, not an object like {\"lens\": 14.6, \"fov\": 180}" % _shown(fe))
    cuts = d.get("cuts")
    if cuts is None:
        cuts = []
    if not isinstance(cuts, list) or any(_num(c, -MAXFRAME, MAXFRAME) is None for c in cuts):
        raise _broken(path, "cuts is not a list of frame numbers")
    out["cuts"] = [int(round(c)) for c in cuts]
    marks = d.get("markers")
    if marks is None:
        marks = []
    if not isinstance(marks, list):
        raise _broken(path, "markers is not a list")
    out["markers"] = []
    for i, m in enumerate(marks):
        f = _num(m.get("frame"), -MAXFRAME, MAXFRAME) if isinstance(m, dict) else None
        if f is None:
            raise _broken(path, "marker %d has no frame number (%d to %d)" % (i + 1, -MAXFRAME, MAXFRAME))
        name = m.get("name")
        name = str(name) if isinstance(name, (str, int, float)) and not isinstance(name, bool) else "cut"
        out["markers"].append({"name": name.strip()[:60] or "cut", "frame": int(round(f))})
    out["preset"] = d["preset"] if isinstance(d.get("preset"), str) and d["preset"] else None
    return out


def load(json_path):
    """The camexport JSON, read and checked through before anything in Blender changes (check()): a JSON object with
    format 'chimera3d-camera' and its keys. Raises ValueError ('<file> is not a Chimera3D camera export (make one
    with: c3d camexport)', or what is wrong in it) or OSError (the file cannot be read). -> check()'s dict."""
    with open(json_path, "rb") as fh:
        head = fh.read(64).lstrip(b"\xef\xbb\xbf \t\r\n")
        if not head.startswith(b"{"):                 # (not a JSON object: a list, a picture, a .blend...)
            raise _not_export(json_path)
        fh.seek(0)
        raw = fh.read()
    try:
        d = json.loads(raw.decode("utf-8-sig"))
    except (ValueError, RecursionError):            # (not UTF-8, not JSON, or nested past Python's limit)
        raise _not_export(json_path) from None
    return check(d, json_path)


def safe_name(name):
    name = (name or "Camera").strip() or "Camera"
    return "C3D_" + name if name.startswith(RESERVED) else name


def _fcurves(idb, action_name):
    """The F-curves of idb's action through its slot's channelbag (Blender 5 layered actions)."""
    from bpy_extras.anim_utils import action_ensure_channelbag_for_slot
    ad = idb.animation_data or idb.animation_data_create()
    act = ad.action
    if act is None:
        act = bpy.data.actions.new(action_name)
        ad.action = act
    if ad.action_slot is None:
        slot = act.slots.new(id_type=idb.id_type, name=idb.name)
        ad.action_slot = slot
    return action_ensure_channelbag_for_slot(act, ad.action_slot).fcurves


def _key(fcs, path, index, frames, values, interp):
    import numpy as np
    fc = fcs.find(path, index=index)
    if fc is not None:
        fcs.remove(fc)
    fc = fcs.new(path, index=index)
    n = len(frames)
    fc.keyframe_points.add(n)
    co = np.empty(2 * n, dtype=np.float32)
    co[0::2] = frames
    co[1::2] = values
    fc.keyframe_points.foreach_set("co", co)
    fc.keyframe_points.foreach_set("interpolation", np.asarray(interp, dtype=np.int32))
    fc.update()
    return fc


def continuous(quats):
    """Flip signs so each quaternion is on the same side as the one before (no spins through 360)."""
    out = [list(map(float, quats[0]))]
    for q in quats[1:]:
        q = list(map(float, q))
        if sum(a * b for a, b in zip(q, out[-1])) < 0.0:
            q = [-v for v in q]
        out.append(q)
    return out


def ensure_camera(name, scene):
    """The camera object called `name` (made, and linked to the scene, when missing)."""
    name = safe_name(name)
    o = bpy.data.objects.get(name)
    if o is not None and o.type == "CAMERA":
        return o
    if o is not None:                                 # (a non-camera has that name: ours gets another)
        name = name + "_cam"
        o = bpy.data.objects.get(name)
        if o is not None and o.type == "CAMERA":
            return o
    cd = bpy.data.cameras.new(name)
    o = bpy.data.objects.new(name, cd)
    scene.collection.objects.link(o)
    return o


def apply(json_path, camera_object=None, scene=None, set_scene=True):
    """Key a camera from a camexport JSON. camera_object: the camera to key (None: the JSON's camera, made when
    missing). set_scene: also the scene's fps, frame range (grown to cover the move, never shrunk), active camera,
    motion blur (shutter 0.5, centred) and cut markers. The whole file is checked first (load()): a bad file raises
    ValueError before any camera is made or keyed. -> {'camera', 'keys', 'cuts', 'frame_start', 'frame_end'}"""
    if bpy is None:
        raise RuntimeError("blender_apply.apply runs inside Blender")
    d = load(json_path)                               # (every check: nothing below can fail on the file's values)
    scene = scene or bpy.context.scene
    if camera_object is not None and camera_object.type != "CAMERA":
        raise ValueError("%s is a %s, not a camera" % (camera_object.name, camera_object.type))
    keys = d["keys"]                                  # (sorted by frame, numbers checked)
    t = [k["frame"] for k in keys]
    loc = [k["location"] for k in keys]
    quat = continuous([k["rotation_quaternion"] for k in keys])
    lens = [k["lens"] for k in keys]
    interp = [INTERP[k["interpolation"]] for k in keys]
    far = max(max(abs(v) for p in loc for v in p), 1.0)
    cuts = d["cuts"]
    fps = d["fps"]
    f0 = d["frame_start"] if d["frame_start"] is not None else int(math.floor(t[0]))
    f1 = d["frame_end"] if d["frame_end"] is not None else int(math.ceil(t[-1]))

    cam = camera_object or ensure_camera(d["camera"] or "Camera", scene)
    cd = cam.data
    cd.type = "PERSP"
    cd.lens_unit = "MILLIMETERS"
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = d["sensor_width"]
    cd.clip_start = d["clip_start"]
    cd.clip_end = max(d["clip_end"], 3.0 * far)
    fe = d["fisheye"]
    if fe and scene.render.engine == "CYCLES":
        cd.type = "PANO"
        try:
            cd.panorama_type = "FISHEYE_EQUISOLID"
            cd.fisheye_lens = fe["lens"]
            cd.fisheye_fov = math.radians(fe["fov"])
        except (AttributeError, TypeError) as e:     # (an older or newer API: keep the perspective fallback)
            print("blender_apply: fisheye camera not set (%s); using a perspective lens" % e)
            cd.type = "PERSP"

    cam.rotation_mode = "QUATERNION"
    cam.location = loc[0]
    cam.rotation_quaternion = quat[0]
    cd.lens = lens[0]
    fcs = _fcurves(cam, cam.name + "_C3D")
    for i in range(3):
        _key(fcs, "location", i, t, [p[i] for p in loc], interp)
    for i in range(4):
        _key(fcs, "rotation_quaternion", i, t, [q[i] for q in quat], interp)
    _key(_fcurves(cd, cd.name + "_C3D"), "lens", 0, t, lens, interp)

    if set_scene:
        if fps is not None and (scene.render.fps != fps or scene.render.fps_base != 1.0):
            print("blender_apply: scene fps %g -> %d (the camera was made at %d fps; its cuts sit on those frames)"
                  % (scene.render.fps / scene.render.fps_base, fps, fps))
            scene.render.fps = fps
            scene.render.fps_base = 1.0
        scene.frame_start = min(scene.frame_start, f0)
        scene.frame_end = max(scene.frame_end, f1)
        scene.camera = cam
        r = scene.render
        r.use_motion_blur = True
        r.motion_blur_shutter = 0.5
        try:
            r.motion_blur_position = "CENTER"
        except (AttributeError, TypeError):
            pass
        for m in [m for m in scene.timeline_markers if m.name.startswith(MARK)]:
            scene.timeline_markers.remove(m)
        for m in d["markers"]:
            scene.timeline_markers.new(MARK + m["name"], frame=m["frame"])
        bound = [m for m in scene.timeline_markers if getattr(m, "camera", None) is not None and m.camera != cam]
        if bound:                                     # (markers bound to cameras pick the camera while it plays)
            print("blender_apply: note: %d timeline marker(s) switch to other cameras (%s); while they do, %s does "
                  "not render. Bind one to %s or remove them" % (len(bound), ", ".join(sorted({m.camera.name for m in
                                                                                                 bound})), cam.name,
                                                                cam.name))
    return {"camera": cam.name, "keys": len(keys), "cuts": len(cuts), "frame_start": f0, "frame_end": f1,
            "preset": d["preset"]}


def _args(argv):
    a = {"json": None, "camera": None, "out": None, "save": True}
    i = 0
    while i < len(argv):
        x = argv[i]
        if x == "--camera" and i + 1 < len(argv):
            a["camera"] = argv[i + 1]
            i += 2
            continue
        if x == "--out" and i + 1 < len(argv):
            a["out"] = argv[i + 1]
            i += 2
            continue
        if x == "--no-save":
            a["save"] = False
        elif a["json"] is None and not x.startswith("--"):
            a["json"] = x
        else:
            raise SystemExit("blender_apply: unknown argument %r. Use: -- cam.json [--camera NAME] [--out x.blend] "
                             "[--no-save]" % x)
        i += 1
    if not a["json"]:
        raise SystemExit("blender_apply: give the camexport JSON: blender -b file.blend --python blender_apply.py "
                         "-- cam.json")
    return a


def main(argv=None):
    if bpy is None:
        raise SystemExit("run this inside Blender: blender -b file.blend --python blender_apply.py -- cam.json")
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = _args(argv)
    try:                                              # (a clear one-line error rather than a traceback)
        load(a["json"])
    except (OSError, ValueError) as e:
        raise SystemExit("blender_apply: %s" % (e.strerror + ": " + str(e.filename) if isinstance(e, OSError)
                                                and e.strerror else e))
    scene = bpy.context.scene
    cam = None
    if a["camera"]:                                   # (a Mixxer-owned name gets C3D_ in front; a non-camera with
        cam = ensure_camera(a["camera"], scene)       #  the name gets its own camera next to it)
        if cam.name != a["camera"]:
            print("blender_apply: keyed %s (not %s: %s)" % (cam.name, a["camera"],
                                                             "Mixxer owns that name" if safe_name(a["camera"]) !=
                                                             a["camera"] else "that is not a camera"))
    res = apply(a["json"], cam, scene)
    print("blender_apply: keyed %s with %d keys (%s), frames %d-%d, %d cuts" % (
        res["camera"], res["keys"], res["preset"] or "camera", res["frame_start"], res["frame_end"], res["cuts"]))
    if not a["save"]:
        return res
    out = a["out"] or bpy.data.filepath
    if not out:
        print("blender_apply: nothing saved (no .blend open): add --out file.blend")
        return res
    prefs = bpy.context.preferences.filepaths
    old = prefs.save_version
    prefs.save_version = 0                            # (no .blend1 next to it)
    try:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), check_existing=False)
    finally:
        prefs.save_version = old
    print("blender_apply: saved %s" % os.path.abspath(out))
    return res


if __name__ == "__main__":
    main()

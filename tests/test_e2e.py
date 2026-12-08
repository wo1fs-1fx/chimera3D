"""End to end: the user's pipeline across Chimera computers (docs/PIPELINE.md), on one Mac.

Each "computer" has its own CHIMERA3D_DATA folder and only the shipped files pass between them:

  B  photo -> 3D     the splat-gen Head through Chimera 1.1.0's sandboxed runner (chimera --plugin-test, a fresh
                     --data-dir every run): the Mixxer pair, points, and all four files
  C  refine          the mesh-tweaks Head (options.commands and plain words), c3d ask, recipe photo-to-mixxer,
                     recipe mixxer-ready (and, opt-in, c3d agent on hydra:1.0)
  A  main computer   Mixxer from its read-only clone in a throwaway HOME + BLENDER_USER_RESOURCES: a synthetic
                     128 BPM song analysed by Mixxer's own code, Memory Scan, Your Object + Your Picture, and the
                     shipped <slug>__load_in_mixxer.py; Blender 5.2.2 with the built Chimera Splat zip: splats
                     (the Head's SPZ and the recipe's SPZ), points, a c3d camera move through Apply Camera JSON
                     (the keyed camera checked against the JSON's keys), a small Cycles CPU frame

Everything is written under /Volumes/Extreme SSD/Chimera3D_SSD/scratch/phase3/e2e-test/run_<time>_<pid> (removed at
the end with its macOS '._' files; C3D_E2E_KEEP=1 keeps it) or tmp_path. Nothing is downloaded; Chimera is only
run as `chimera --data-dir <fresh> --plugin-test <head>`; Blender only headless with --factory-startup.
Opt-in: C3D_E2E_EEVEE=1 renders one 480x270 EEVEE frame in Mixxer (EEVEE fills a shader cache on the local
disk); C3D_E2E_AGENT=1 runs the refine with `c3d agent` on hydra:1.0 (Ollama at localhost:11434).

    .venv/bin/python -m pytest tests/test_e2e.py -q -p no:cacheprovider          (about 28 s; 40 s with both opt-ins)

The four problems the first end-to-end run found (fit sinking a mesh standing above the floor, mixxer-ready
turning a photo mesh inside out, the agent's refit to the longest side, the Head's points GLB in Blender) were
fixed in phase 3; their tests are plain tests now (the agent one stays opt-in). The re-check after phase 3 found
two more, fixed in the sweep: test_denoise_keeps_a_photos_far_floor, test_points_glb_keeps_dark_colours.
"""
import base64
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import urllib.request

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SSD = "/Volumes/Extreme SSD/Chimera3D_SSD"
ASSETS = os.path.join(SSD, "test_assets")
PHOTO = os.path.join(ASSETS, "test_photo.png")          # a room: wall, floor, Suzanne on a pedestal ...
FIGURE = os.path.join(ASSETS, "sky_figure.png")         # an upright figure, a tree, sky
MODELS = os.path.join(SSD, "models")
SCRATCH = os.path.join(SSD, "scratch", "phase3")
MIXXER = os.path.join(SSD, "refs", "Mixxer")            # read-only clone


def _ext_version():
    with open(os.path.join(ROOT, "blender", "chimera_splat", "blender_manifest.toml"), encoding="utf-8") as fh:
        return next(ln.split("=", 1)[1].strip().strip('"') for ln in fh if ln.startswith("version"))


ZIP = os.path.join(SSD, "dist", "blender", "chimera_splat-%s-macos_arm64.zip" % _ext_version())
CHIMERA = "/Applications/Chimera.app/Contents/MacOS/chimera"
HEADS = os.path.join(ROOT, "heads")
PY = sys.executable
DEPTH_MODELS = ("da3-small/onnx/model.onnx", "da2-small/onnx/model.onnx", "moge2-vits/model.onnx")
MAX_FILE, MAX_RUN = 30 << 20, 60 << 20
EDM = "turn this into a 3D visual for my EDM song"
POINTS = "make a point cloud of this"
REFINE = "make it 2 metres tall, cut the triangles in half, export the smallest file for mixxer"

pytestmark = pytest.mark.slow


def _blender():
    try:
        from chimera3d import config
        b = config.blender_path()
    except Exception:  # noqa: BLE001
        b = None
    b = b or "/Applications/Blender.app/Contents/MacOS/Blender"
    return b if os.path.isfile(b) else None


HAVE_SSD = os.path.isdir(os.path.join(SSD, "scratch")) and os.path.isfile(PHOTO) and os.path.isfile(FIGURE)
HAVE_MODELS = HAVE_SSD and any(os.path.isfile(os.path.join(MODELS, m)) for m in DEPTH_MODELS)
HAVE_CHIMERA = os.path.isfile(CHIMERA) and sys.platform == "darwin"
HAVE_BLENDER = _blender() is not None
HAVE_MIXXER = os.path.isfile(os.path.join(MIXXER, "src", "mixxer", "__init__.py")) and \
    os.path.isfile(os.path.join(MIXXER, "agent", "mixxer_kit.py"))
HAVE_ZIP = os.path.isfile(ZIP)
needs_photo3d = pytest.mark.skipif(not HAVE_MODELS, reason="needs the Chimera3D SSD (test photos, a depth model)")
needs_chimera = pytest.mark.skipif(not (HAVE_MODELS and HAVE_CHIMERA), reason="needs Chimera 1.1.0 and the SSD")
needs_mixxer = pytest.mark.skipif(not (HAVE_MODELS and HAVE_BLENDER and HAVE_MIXXER),
                                  reason="needs Blender 5.2, the Mixxer clone on the SSD and a depth model")
needs_ext = pytest.mark.skipif(not (HAVE_MODELS and HAVE_BLENDER and HAVE_ZIP),
                               reason="needs Blender 5.2 and the built chimera_splat macOS zip on the SSD")


# ------------------------------------------------------------------------------------------------ files
def _appledouble(p):
    try:
        with open(p, "rb") as fh:
            return fh.read(4) == b"\x00\x05\x16\x07"
    except OSError:
        return False


def _tidy(folder):
    """Remove the macOS '._' companions (real AppleDouble files only) under a folder of ours."""
    for d, _dirs, files in os.walk(folder):
        for n in files:
            p = os.path.join(d, n)
            if n.startswith("._") and _appledouble(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def _remove(path, tries=4):
    for _ in range(tries):
        shutil.rmtree(path, ignore_errors=True)
        if not os.path.exists(path):
            return
        time.sleep(0.5)


def _sidecar_gone(path):
    p = os.path.join(os.path.dirname(path), "._" + os.path.basename(path))
    if _appledouble(p):
        os.remove(p)


def _files(folder):
    return sorted(n for n in os.listdir(folder) if not n.startswith(".")) if os.path.isdir(folder) else []


@pytest.fixture(scope="module")
def run_dir():
    if not HAVE_SSD:
        pytest.skip("needs the Chimera3D SSD")
    parent = os.path.join(SCRATCH, "e2e-test")
    made_parent = not os.path.isdir(parent)
    os.makedirs(parent, exist_ok=True)
    d = os.path.join(parent, "run_%s_%d" % (time.strftime("%H%M%S"), os.getpid()))
    os.makedirs(d)
    yield d
    if os.environ.get("C3D_E2E_KEEP") == "1":
        _tidy(d)
        return
    _remove(d)
    _sidecar_gone(d)
    if made_parent and not [n for n in os.listdir(parent) if not (n.startswith("._") and
                                                                  _appledouble(os.path.join(parent, n)))]:
        _remove(parent)
        _sidecar_gone(parent)


# ------------------------------------------------------------------------------------------------ GLB reading
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_glb(path):
    b = open(path, "rb").read()
    magic, _ver, length = struct.unpack_from("<III", b, 0)
    assert magic == 0x46546C67 and length == len(b), path
    off, js, binc = 12, None, b""
    while off < len(b):
        clen, ctype = struct.unpack_from("<II", b, off)
        chunk = b[off + 8: off + 8 + clen]
        if ctype == 0x4E4F534A:
            js = json.loads(chunk.decode("utf-8"))
        elif ctype == 0x004E4942:
            binc = chunk
        off += 8 + clen
    return js, binc


def accessor(js, binc, i):
    a = js["accessors"][i]
    bv = js["bufferViews"][a["bufferView"]]
    n = NC[a["type"]]
    start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    return a, np.frombuffer(binc, CT[a["componentType"]], count=a["count"] * n, offset=start).reshape(a["count"], n)


def glb_report(path):
    """What the Mixxer profile asks (docs/ARCHITECTURE.md), in Chimera3D's Z-up frame."""
    js, binc = read_glb(path)
    prims = [p for m in js.get("meshes", []) for p in m["primitives"]]
    p = prims[0]
    pa, pos = accessor(js, binc, p["attributes"]["POSITION"])
    P = np.stack([pos[:, 0], -pos[:, 2], pos[:, 1]], 1).astype(np.float64)       # glTF Y-up -> Z-up
    r = {"bytes": os.path.getsize(path), "nodes": [n.get("name", "") for n in js.get("nodes", [])],
         "primitives": len(prims), "mode": p.get("mode", 4), "attributes": sorted(p["attributes"]),
         "position_type": pa["componentType"], "vertices": int(pa["count"]),
         "required": js.get("extensionsRequired", []), "min": P.min(0), "max": P.max(0)}
    if "COLOR_0" in p["attributes"]:
        ca, col = accessor(js, binc, p["attributes"]["COLOR_0"])
        r["color"] = (ca["componentType"], bool(ca.get("normalized")), ca["type"])
        r["rgb"] = col[:, :3].astype(np.float64) / {5121: 255.0, 5123: 65535.0}.get(ca["componentType"], 1.0)
    r["P"] = P
    if "indices" in p:
        ia, idx = accessor(js, binc, p["indices"])
        r["index_type"] = ia["componentType"]
        f = idx.reshape(-1, 3).astype(np.int64)
        r["triangles"] = len(f)
        n = np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]])
        r["facing"] = n.sum(0) / max(float(np.linalg.norm(n, axis=1).sum()), 1e-12)
    return r


def assert_mixxer_profile(r, grounded=True, facing=True):
    assert len(r["nodes"]) == 1 and r["nodes"][0].startswith("C3D_"), r["nodes"]
    assert r["primitives"] == 1 and r["mode"] == 4
    assert r["position_type"] == 5126
    assert r["color"] == (5123, True, "VEC4")            # normalized ushort (8-bit linear banded dark photos)
    assert r["index_type"] == 5123 and r["vertices"] <= 65535
    assert "NORMAL" not in r["attributes"] and not r["required"]
    assert r["bytes"] <= MAX_FILE
    if facing:
        assert r["facing"][1] < 0, "front faces -Y: %s" % r["facing"]
    if grounded:
        assert abs(r["min"][2]) < 0.01, "bottom on the floor: z=%.4f" % r["min"][2]


# ------------------------------------------------------------------------------------------------ running things
def run_head(head, root, label, words="", file=None, options=None):
    """One Head run through Chimera's sandboxed runner, always a fresh --data-dir. -> (result, folder of files)."""
    run = os.path.join(root, label)
    data, out = os.path.join(run, "chimera-data"), os.path.join(run, "files")
    os.makedirs(data)
    req = {"request": words, "return": "files"}
    if file:
        with open(file, "rb") as fh:
            req["image"] = {"name": os.path.basename(file), "data_base64": base64.b64encode(fh.read()).decode()}
    if options is not None:
        req["options"] = options
    p = subprocess.run([CHIMERA, "--data-dir", data, "--plugin-test", os.path.join(HEADS, head), "--plugin-out", out],
                       input=json.dumps(req).encode(), capture_output=True, timeout=900)
    so = p.stdout.decode("utf-8", "replace")
    assert "{" in so, (so[-2000:], p.stderr.decode("utf-8", "replace")[-2000:])
    res = json.loads(so[so.index("{"):])
    res["exit"] = p.returncode
    _remove(data)
    return res, out


def c3d(script, data, scene, timeout=600):
    """`python -m chimera3d do <script>` on one 'computer' (its own CHIMERA3D_DATA)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CHIMERA3D_", "C3D_"))}
    env.update(CHIMERA3D_DATA=data, C3D_SCENE=scene, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=ROOT)
    if os.path.isdir(MODELS):
        env["CHIMERA3D_MODELS"] = MODELS
    p = subprocess.run([PY, "-B", "-m", "chimera3d", "do", script, "--json"], capture_output=True, text=True,
                       timeout=timeout, env=env, cwd=ROOT)
    line = [ln for ln in p.stdout.splitlines() if ln.strip().startswith("{")]
    assert line, p.stdout[-3000:] + p.stderr[-3000:]
    return json.loads(line[-1])


def written(res, suffix=""):
    out = []
    for s in res.get("results", []):
        for f in s.get("files") or []:
            if f.endswith(suffix) and f not in out:
                out.append(f)
        for sub in (s.get("data") or {}).get("steps") or []:
            for f in (sub.get("files") or []) if isinstance(sub, dict) else []:   # (a recipe's steps are lines)
                if f.endswith(suffix) and f not in out:
                    out.append(f)
    return out


def blender(script, args, user, extra_env=None, timeout=900):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CHIMERA3D_", "BLENDER_"))}
    env.update(BLENDER_USER_RESOURCES=user, PYTHONDONTWRITEBYTECODE="1")
    env.update(extra_env or {})
    return subprocess.run([_blender(), "-b", "--factory-startup", "--python-exit-code", "1", "--python", script,
                           "--"] + args, capture_output=True, text=True, timeout=timeout, env=env)


def write_song(path, seconds=16.0, bpm=128.0, sr=44100):
    """A synthetic 128 BPM loop: kick on every beat, clap on 2 and 4, off-beat hats, bass and pad after 8 s."""
    n = int(seconds * sr)
    t = np.arange(n) / sr
    beat = 60.0 / bpm
    rng = np.random.default_rng(128)
    mix = np.zeros(n)
    kt = np.arange(int(0.35 * sr)) / sr
    kick = np.sin(2 * np.pi * (45 * kt + 75 * 0.04 * (1 - np.exp(-kt / 0.04)))) * np.exp(-kt / 0.12)
    clap = rng.normal(size=int(0.2 * sr)) * np.exp(-np.arange(int(0.2 * sr)) / sr / 0.05)
    hat = np.diff(rng.normal(size=int(0.05 * sr) + 1)) * np.exp(-np.arange(int(0.05 * sr)) / sr / 0.012)
    for b in range(int(seconds / beat) + 1):
        s = int(b * beat * sr)
        if s >= n:
            break
        for snd, gain, at, on in ((kick, 0.9, s, True), (clap, 0.25, s, b % 2 == 1),
                                  (hat, 0.18, int((b + 0.5) * beat * sr), b * beat >= 8.0 - 4 * beat)):
            if on and at < n:
                e = min(n, at + len(snd))
                mix[at:e] += gain * snd[:e - at]
    roots = np.array([55.0, 43.65, 65.41, 49.0])
    f = roots[(t / (4 * beat)).astype(int) % 4]
    bass = np.tanh(2.5 * np.sin(2 * np.pi * np.cumsum(f) / sr)) * (1.0 - 0.8 * np.exp(-((t % beat) / 0.08)))
    mix += np.where(t >= 8.0, 0.35 * bass, 0.0)
    mix += 0.08 * sum(np.sin(2 * np.pi * fr * t) for fr in (220.0, 261.63, 329.63)) / 3.0 * np.where(t >= 8.0, 1, 0.5)
    mix /= np.abs(mix).max() / 0.89
    pcm = (np.repeat(mix[:, None], 2, 1) * 32767).astype("<i2").tobytes()
    with open(path, "wb") as fh:
        fh.write(b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE")
        fh.write(b"fmt " + struct.pack("<IHHIIHH", 16, 1, 2, sr, sr * 4, 4, 16))
        fh.write(b"data" + struct.pack("<I", len(pcm)) + pcm)


# ------------------------------------------------------------------------------------------------ inside Blender
MIXXER_INSIDE = r'''
import sys
sys.dont_write_bytecode = True                 # never a __pycache__ in the Mixxer clone
import json, os, time, traceback
import bpy
A = json.load(open(sys.argv[sys.argv.index("--") + 1]))
R = {"ok": False}
try:
    sys.path.insert(0, A["src"])
    from mixxer.engine import analyze
    if not os.path.isfile(os.path.join(A["song_dir"], "analysis.json")):
        analyze.run([{"path": A["wav"], "role": "MIX"}], A["song_dir"], fps=24,
                    song_name=os.path.splitext(os.path.basename(A["wav"]))[0])
    info = json.load(open(os.path.join(A["song_dir"], "analysis.json")))
    R["bpm"] = float((info.get("beats") or {}).get("bpm") or 0)
    import mixxer
    mixxer.register()
    sys.path.insert(0, A["agent"])
    import mixxer_kit as mk
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    R["open"] = mk.open_song_folder(A["song_dir"])
    if A["mode"] == "kit":
        R["put_on"] = mk.put_on("CC_MEMORYSCAN")
        R["model"] = mk._op(bpy.ops.mixxer.load_model, "EXEC_DEFAULT", filepath=A["mesh"])
        R["picture"] = mk._op(bpy.ops.mixxer.load_picture, "EXEC_DEFAULT", filepath=A["photo"])
    else:
        g = {"__name__": "__main__", "__file__": A["loader"]}
        exec(compile(open(A["loader"]).read(), A["loader"], "exec"), g)
        R["loader"] = g.get("result")
    obs = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("MX Model")]
    if obs:
        me = obs[0].data
        import numpy as np
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        R["object"] = {"name": obs[0].name, "faces": len(me.polygons), "colours": [a.name for a in me.color_attributes],
                       "min": co.min(0).tolist(), "max": co.max(0).tolist()}
    wired = []
    for o in bpy.data.objects:
        for m in o.modifiers:
            if m.type == "NODES" and m.node_group:
                for it in m.node_group.interface.items_tree:
                    if getattr(it, "item_type", "") == "SOCKET" and it.in_out == "INPUT" and \
                            it.name in ("Your Object", "Your Picture"):
                        v = getattr(m.properties.inputs, it.identifier).value
                        wired.append([o.name, it.name, v.name if v is not None else None])
    R["wired"] = wired
    R["visualizers"] = [v["name"] for v in mk.visualizers()]
    sc = bpy.context.scene
    R["render"] = {"engine": sc.render.engine, "size": [sc.render.resolution_x, sc.render.resolution_y],
                   "fps": sc.render.fps, "look": sc.view_settings.look, "camera": sc.camera.name if sc.camera else None}
    if A.get("render"):
        R["shot"] = mk.shot(A["render"], percent=25, frame=sc.frame_start + 6 * sc.render.fps)
    R["ok"] = True
except Exception:
    R["error"] = traceback.format_exc()
json.dump(R, open(A["result"], "w"), default=str)
'''

BLENDER_INSIDE = r'''
import sys
sys.dont_write_bytecode = True
import json, math, os, traceback
import addon_utils, bpy
import numpy as np
from mathutils import Quaternion, Vector
A = json.load(open(sys.argv[sys.argv.index("--") + 1]))
R = {"ok": False}


def op(fn, **kw):
    try:
        return sorted(fn(**kw))
    except Exception as e:
        return ["ERROR: %s" % str(e).strip()[:300]]


def shown(objs):
    for o in bpy.context.scene.objects:
        if o.type not in ("CAMERA", "LIGHT"):
            o.hide_render = o not in objs


def render(name):
    sc = bpy.context.scene
    path = os.path.join(A["out"], name + ".png")
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path, check_existing=False)
    px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    px = px.reshape(-1, 4)[:, :3]
    fg = np.abs(px - px[0]).sum(1) > 0.06
    R.setdefault("renders", {})[name] = {"path": path, "covered": float(fg.mean()),
                                         "saturation": float((px[fg].max(1) - px[fg].min(1)).mean()) if fg.any() else 0.0}


try:
    R["enabled"] = addon_utils.enable("bl_ext.user_default.chimera_splat", default_set=True) is not None
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    sc = bpy.context.scene
    R["import_splats"] = op(bpy.ops.chimera_splat.import_splats, filepath=A["splat_head"])
    splats = [o for o in sc.objects if o.name.startswith("C3D_")]
    R["import_points"] = op(bpy.ops.chimera_splat.import_points, filepath=A["points_ply"])
    points = [o for o in sc.objects if o.type == "POINTCLOUD"]
    R["splat_attrs"] = sorted(a.name for a in splats[0].data.attributes) if splats else []
    R["splat_modifiers"] = [m.name for m in splats[0].modifiers] if splats else []
    R["point_attrs"] = sorted(a.name for a in points[0].data.attributes) if points else []
    before = set(sc.objects)
    R["import_points_glb"] = op(bpy.ops.chimera_splat.import_points, filepath=A["points_glb"])
    new = [o for o in sc.objects if o not in before]
    R["points_glb_objects"] = [[o.type, sorted(a.name for a in o.data.attributes)] for o in new]
    for o in new:
        bpy.data.objects.remove(o)
    before = set(sc.objects)                     # the recipe's splats: SPZ, its default since phase 3
    R["import_spz"] = op(bpy.ops.chimera_splat.import_splats, filepath=A["splat_spz"])
    new = [o for o in sc.objects if o not in before]
    R["spz_objects"] = [[o.type, len(o.data.vertices) if o.type == "MESH" else 0,
                         sorted(a.name for a in o.data.attributes), [m.name for m in o.modifiers]] for o in new]
    for o in new:
        bpy.data.objects.remove(o)
    R["apply_camera"] = op(bpy.ops.chimera_splat.apply_camera, filepath=A["cam_json"])
    cam = sc.camera
    ad = cam.animation_data if cam else None
    R["camera"] = {"name": cam.name if cam else None, "keyed": bool(ad and ad.action),
                   "frames": [sc.frame_start, sc.frame_end], "fps": sc.render.fps}
    if cam:                                      # the keyed camera against the JSON's own keys, whole frames
        far, turn = 0.0, 0.0
        for k in json.load(open(A["cam_json"]))["keys"]:
            if float(k["frame"]).is_integer():
                sc.frame_set(int(k["frame"]))
                far = max(far, (cam.matrix_world.translation - Vector(k["location"])).length)
                dot = abs(cam.matrix_world.to_quaternion().dot(Quaternion(k["rotation_quaternion"])))
                turn = max(turn, math.degrees(2.0 * math.acos(min(1.0, dot))))
        R["camera"]["vs_json"] = [far, turn]
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 16
    sc.cycles.use_denoising = False
    sc.cycles.transparent_max_bounces = 64
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 480, 270, 100
    sc.render.use_motion_blur = False
    sc.view_settings.view_transform = "Standard"
    sc.frame_set(int(A["frame"]))
    R["camera"]["at"] = list(cam.matrix_world.translation) if cam else None
    if splats:
        shown(splats)
        render("splats_f%03d" % A["frame"])
    if points:
        shown(points)
        render("points_f%03d" % A["frame"])
    R["ok"] = True
except Exception:
    R["error"] = traceback.format_exc()
json.dump(R, open(A["result"], "w"), default=str)
'''


# ------------------------------------------------------------------------------------------------ computer B
@pytest.fixture(scope="module")
def computer_b(run_dir):
    """The splat-gen Head on both pictures (through Chimera when it is here, else the same `ask --image` line the
    Head runs, in Chimera3D's own Python). -> {label: (result, files folder)}"""
    if not HAVE_MODELS:
        pytest.skip("needs a depth model on the SSD")
    root = os.path.join(run_dir, "B")
    os.makedirs(root)
    out = {}
    jobs = (("room_edm", PHOTO, EDM), ("room_points", PHOTO, POINTS), ("figure_all", FIGURE, ""))
    for label, pic, words in jobs:
        t0 = time.time()
        if HAVE_CHIMERA:
            res, files = run_head("splat-gen", root, label, words, pic)
        else:
            files = os.path.join(root, label, "files")
            os.makedirs(files)
            res = c3d('ask "%s" --image "%s" --out "%s"' % (words, pic, files), os.path.join(root, label, "data"),
                      os.path.join(root, label, "s.c3d"))
            for f in written(res):
                if os.path.dirname(f) != files and os.path.isfile(f):
                    shutil.copy(f, files)
            res["exit"] = 0 if res.get("ok") else 1
        res["wall_s"] = round(time.time() - t0, 2)
        out[label] = (res, files)
    return out


@needs_chimera
def test_b_photo_head_gives_the_mixxer_pair(computer_b):
    res, files = computer_b["room_edm"]
    assert res["exit"] == 0 and res["ok"], res
    assert _files(files) == ["test_photo__mesh.glb", "test_photo__photo.png"], _files(files)
    total = sum(os.path.getsize(os.path.join(files, n)) for n in _files(files))
    assert total <= MAX_RUN
    r = glb_report(os.path.join(files, "test_photo__mesh.glb"))
    assert_mixxer_profile(r)
    assert r["triangles"] > 50000 and abs(r["max"][0] - r["min"][0] - 2.0) < 0.02       # longest side 2 m
    from PIL import Image
    im = Image.open(os.path.join(files, "test_photo__photo.png"))
    assert max(im.size) <= 2048 and im.mode == "RGBA"


@needs_chimera
def test_b_photo_head_point_cloud_words(computer_b):
    res, files = computer_b["room_points"]
    assert res["exit"] == 0 and res["ok"], res
    assert _files(files) == ["test_photo__points.glb"]
    assert "For Mixxer, ask for the mesh" in res["summary"]
    r = glb_report(os.path.join(files, "test_photo__points.glb"))
    assert r["mode"] == 0 and r["vertices"] > 100000 and r["bytes"] <= MAX_FILE
    assert abs(r["min"][2]) < 0.01 and r["max"][2] > 0.5                                  # standing on the floor


@needs_photo3d
def test_b_figure_all_four_files_upright(computer_b):
    res, files = computer_b["figure_all"]
    assert res["exit"] == 0, res
    names = _files(files)
    assert names == ["sky_figure__mesh.glb", "sky_figure__photo.png", "sky_figure__points.glb",
                     "sky_figure__splat.spz"], names                 # (SPZ since the sweep: about 8x smaller)
    assert all(os.path.getsize(os.path.join(files, n)) <= MAX_FILE for n in names)
    assert sum(os.path.getsize(os.path.join(files, n)) for n in names) <= MAX_RUN
    r = glb_report(os.path.join(files, "sky_figure__mesh.glb"))
    assert_mixxer_profile(r)
    rgb, z = r["rgb"], r["P"][:, 2]
    red = (rgb[:, 0] > 1.5 * rgb[:, 1]) & (rgb[:, 0] > 1.5 * rgb[:, 2]) & (rgb[:, 0] > 0.08)       # the jacket
    blue = (rgb[:, 2] > 1.4 * rgb[:, 0]) & (rgb[:, 2] > 1.1 * rgb[:, 1]) & (rgb[:, 2] > 0.05)      # the trousers
    assert red.sum() > 200 and blue.sum() > 200
    assert z[red].mean() > z[blue].mean() + 0.05, "the jacket stands above the trousers (upright)"
    from chimera3d.io import load_file
    sp = next(o for o in load_file(os.path.join(files, "sky_figure__splat.spz")).objects.values()
              if o.kind == "splats")
    assert sp.data.n_splats > 50000


# ------------------------------------------------------------------------------------------------ computer C
@pytest.fixture(scope="module")
def shipped_mesh(computer_b, run_dir):
    """What B ships to C: the Mixxer pair only (a copy in C's inbox)."""
    _res, files = computer_b["room_edm"]
    inbox = os.path.join(run_dir, "C", "inbox")
    os.makedirs(inbox)
    for n in _files(files):
        shutil.copy(os.path.join(files, n), inbox)
    return os.path.join(inbox, "test_photo__mesh.glb")


@pytest.fixture(scope="module")
def computer_c(shipped_mesh, run_dir):
    root = os.path.join(run_dir, "C")
    out = {}
    if HAVE_CHIMERA:
        out["head_commands"] = run_head("mesh-tweaks", root, "head_commands", "", shipped_mesh,
                                        {"commands": ["fit all 2 height", "decimate all 0.5"], "format": "mixxer"})
        out["head_words"] = run_head("mesh-tweaks", root, "head_words", REFINE, shipped_mesh)
    d = os.path.join(root, "ask")
    out["ask"] = c3d('import "%s"; ask "%s"' % (shipped_mesh, REFINE), os.path.join(d, "data"),
                     os.path.join(d, "s.c3d"))
    d = os.path.join(root, "mixxer_ready")
    out["mixxer_ready"] = c3d('recipe mixxer-ready "%s"' % shipped_mesh, os.path.join(d, "data"),
                              os.path.join(d, "s.c3d"))
    d = os.path.join(root, "photo_to_mixxer")
    out["photo_to_mixxer"] = c3d('recipe photo-to-mixxer "%s"' % PHOTO, os.path.join(d, "data"),
                                 os.path.join(d, "s.c3d"))
    return out


@needs_chimera
def test_c_mesh_tweaks_commands_and_words_agree(computer_c):
    (rc, fc), (rw, fw) = computer_c["head_commands"], computer_c["head_words"]
    assert rc["exit"] == 0 and rw["exit"] == 0, (rc, rw)
    assert _files(fc) == _files(fw) == ["test_photo__mesh.glb"]
    a, b = (open(os.path.join(f, "test_photo__mesh.glb"), "rb").read() for f in (fc, fw))
    assert a == b                                                   # options.commands and the words: one result
    r = glb_report(os.path.join(fw, "test_photo__mesh.glb"))
    assert_mixxer_profile(r, grounded=False)
    assert abs((r["max"][2] - r["min"][2]) - 2.0) < 0.01            # 2 metres tall
    assert 61000 <= r["triangles"] <= 62500                          # 123,830 -> half


@needs_photo3d
def test_c_ask_runs_the_same_three_commands(computer_c):
    res = computer_c["ask"]
    assert res["ok"], res
    lines = [s.get("command", "") for s in (res["results"][-1].get("data") or {}).get("steps", [])]
    msgs = " | ".join(s.get("message", "") for s in res["results"])
    assert "fit" in msgs and "decimate" in msgs and "exported test_photo for mixxer" in msgs, msgs
    glb = [f for f in written(res, "__mesh.glb")]
    assert glb, (lines, msgs)
    r = glb_report(glb[0])
    assert_mixxer_profile(r, grounded=False)
    assert abs((r["max"][2] - r["min"][2]) - 2.0) < 0.01 and 61000 <= r["triangles"] <= 62500
    if HAVE_CHIMERA:
        _rw, fw = computer_c["head_words"]
        assert open(glb[0], "rb").read() == open(os.path.join(fw, "test_photo__mesh.glb"), "rb").read()


@needs_photo3d
def test_c_recipe_mixxer_ready_on_the_shipped_mesh(computer_c):
    res = computer_c["mixxer_ready"]
    assert res["ok"], res
    glb = written(res, "__mesh.glb")
    assert glb
    r = glb_report(glb[0])
    assert r["vertices"] <= 60000 and abs(float((r["max"] - r["min"]).max()) - 2.0) < 0.01
    assert abs(r["min"][2]) < 1e-3                                  # grounded
    assert_mixxer_profile(r, facing=False)                          # (the facing: its own test below)


@needs_photo3d
def test_c_recipe_photo_to_mixxer_ship_folder(computer_c):
    res = computer_c["photo_to_mixxer"]
    assert res["ok"], res
    files = written(res)
    names = sorted(os.path.basename(f) for f in files)
    for want in ("test_photo__mesh.glb", "test_photo__photo.png", "test_photo__points.ply", "test_photo__splat.spz",
                 "test_photo__load_in_mixxer.py", "test_photo__preview.png"):
        assert want in names, names
    folder = os.path.dirname([f for f in files if f.endswith("__mesh.glb")][0])
    assert sum(os.path.getsize(os.path.join(folder, n)) for n in _files(folder)) <= MAX_RUN
    assert_mixxer_profile(glb_report(os.path.join(folder, "test_photo__mesh.glb")))


@needs_photo3d
def test_c_fit_keeps_the_photo_mesh_on_the_floor(computer_b, run_dir):
    """K20 (fixed in phase 3): fit sank a mesh that stood 3 mm above the floor (splat-gen's 'all' output); the Head's
    Mixxer file then started 0.49 m under it."""
    _res, files = computer_b["figure_all"]                          # the 'all' mesh: bottom at z = +0.003
    d = os.path.join(run_dir, "C", "fit_floor")
    res = c3d('import "%s"; fit sky_figure 2 height; export sky_figure mixxer' %
              os.path.join(files, "sky_figure__mesh.glb"), os.path.join(d, "data"), os.path.join(d, "s.c3d"))
    r = glb_report(written(res, "__mesh.glb")[0])
    assert abs(r["min"][2]) < 0.01, "bottom z=%.3f" % r["min"][2]


@needs_photo3d
def test_c_mixxer_ready_keeps_a_photo_mesh_facing_the_front(computer_c):
    """Fixed in phase 3: recipe mixxer-ready (normals recalc) turned an open photo depth mesh inside out (faces +Y),
    so Mixxer's Pixel Sort grew (almost) no streaks; an open surface now keeps the side it faces."""
    r = glb_report(written(computer_c["mixxer_ready"], "__mesh.glb")[0])
    assert r["facing"][1] < 0, "mean face normal %s" % np.round(r["facing"], 3)


def _ollama_has(model):
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as fh:
            return any(m.get("name") == model for m in json.load(fh).get("models", []))
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(os.environ.get("C3D_E2E_AGENT") != "1", reason="opt-in: C3D_E2E_AGENT=1 (Ollama, hydra:1.0)")
@needs_photo3d
def test_c_agent_refine_on_hydra(shipped_mesh, run_dir):
    """Fixed in phase 3: hydra:1.0 ended 'export the smallest file for mixxer' with recipe mixxer-ready, whose
    size=2 refit the longest side (the mesh came out 1.02 m tall); the agent now runs the recipe with the size
    the run already set."""
    if not _ollama_has("hydra:1.0"):
        pytest.skip("Ollama with hydra:1.0 is not running at localhost:11434")
    d = os.path.join(run_dir, "C", "agent")
    res = c3d('import "%s"; agent "%s" --model hydra:1.0' % (shipped_mesh, REFINE), os.path.join(d, "data"),
              os.path.join(d, "s.c3d"), timeout=900)
    glb = written(res, "__mesh.glb")
    assert glb, res
    r = glb_report(glb[0])
    assert abs((r["max"][2] - r["min"][2]) - 2.0) < 0.02 and r["facing"][1] < 0


# ------------------------------------------------------------------------------------------------ computer A
@pytest.fixture(scope="module")
def computer_a(computer_b, computer_c, run_dir):
    """A's inbox: B's Mixxer pair and points, B's splats (figure), C's photo-to-mixxer folder (with its loader)."""
    inbox = os.path.join(run_dir, "A", "inbox")
    os.makedirs(inbox)
    for label in ("room_edm", "room_points", "figure_all"):
        _res, files = computer_b[label]
        for n in _files(files):
            shutil.copy(os.path.join(files, n), inbox)
    src = os.path.dirname(written(computer_c["photo_to_mixxer"], "__mesh.glb")[0])
    p2m = os.path.join(inbox, "p2m")
    shutil.copytree(src, p2m, ignore=shutil.ignore_patterns("._*"))
    return {"inbox": inbox, "p2m": p2m, "p2m_src": src}


@pytest.fixture(scope="module")
def mixxer_runs(computer_a, run_dir):
    if not (HAVE_BLENDER and HAVE_MIXXER):
        pytest.skip("needs Blender 5.2 and the Mixxer clone")
    root = os.path.join(run_dir, "A", "mixxer")
    home, user, song = (os.path.join(root, n) for n in ("home", "user", "song"))
    for d in (home, user):
        os.makedirs(d)
    wav = os.path.join(root, "e2e drop 128bpm.wav")
    write_song(wav)
    script = os.path.join(root, "mixxer_inside.py")
    with open(script, "w") as fh:
        fh.write(MIXXER_INSIDE)
    env = {"HOME": home, "MIXXER_HOME": MIXXER, "MX_BUNDLED_RUNTIME": ""}
    out = {}
    eevee = os.environ.get("C3D_E2E_EEVEE") == "1"
    hidden = computer_a["p2m_src"] + ".away"      # C's folder away: the loader must find the files beside itself
    for mode in ("kit", "loader"):
        args = {"src": os.path.join(MIXXER, "src"), "agent": os.path.join(MIXXER, "agent"), "wav": wav,
                "song_dir": song, "mode": mode, "mesh": os.path.join(computer_a["inbox"], "test_photo__mesh.glb"),
                "photo": os.path.join(computer_a["inbox"], "test_photo__photo.png"),
                "loader": os.path.join(computer_a["p2m"], "test_photo__load_in_mixxer.py"),
                "render": os.path.join(root, "memory_scan_480x270.png") if (eevee and mode == "kit") else "",
                "result": os.path.join(root, "result_%s.json" % mode)}
        aj = os.path.join(root, "args_%s.json" % mode)
        with open(aj, "w") as fh:
            json.dump(args, fh)
        if mode == "loader":
            os.rename(computer_a["p2m_src"], hidden)
        try:
            p = blender(script, [aj], user, env)
        finally:
            if mode == "loader":
                os.rename(hidden, computer_a["p2m_src"])
        assert os.path.isfile(args["result"]), p.stdout[-3000:] + p.stderr[-3000:]
        out[mode] = json.load(open(args["result"]))
    return out


@needs_mixxer
def test_a_mixxer_memory_scan_takes_the_object_and_the_picture(mixxer_runs):
    r = mixxer_runs["kit"]
    assert r["ok"], r.get("error")
    assert abs(r["bpm"] - 128.0) < 1.5 and r["open"]["opened"]
    assert r["put_on"]["put_on"] and r["put_on"]["key"] == "CC_MEMORYSCAN"
    assert r["model"] == ["FINISHED"] and r["picture"] == ["FINISHED"]
    assert r["object"]["faces"] > 50000 and r["object"]["colours"]
    assert r["object"]["min"][2] > -0.01 and r["object"]["max"][2] > 0.9            # upright, Z up, on the floor
    wired = {w[1]: w[2] for w in r["wired"]}
    assert wired.get("Your Object", "").startswith("MX Model") and wired.get("Your Picture") == "test_photo__photo.png"
    assert r["render"]["engine"] == "BLENDER_EEVEE" and r["render"]["fps"] == 24
    assert r["render"]["size"] == [1920, 1080] and "Medium High Contrast" in r["render"]["look"]
    if r.get("shot"):
        assert r["shot"]["picture"] and r["shot"]["size"] == [480, 270]


@needs_mixxer
def test_a_shipped_loader_runs_in_mixxer_from_beside_its_files(mixxer_runs):
    r = mixxer_runs["loader"]
    assert r["ok"], r.get("error")
    lr = r["loader"]
    assert "error" not in lr, lr
    assert lr["preset"] == "Memory Scan" and lr["model"] == ["FINISHED"] and lr["picture"] == ["FINISHED"]
    assert lr["picture_packed"] is True
    assert r["object"]["faces"] > 50000


@pytest.fixture(scope="module")
def blender_run(computer_a, run_dir):
    if not (HAVE_BLENDER and HAVE_ZIP):
        pytest.skip("needs Blender 5.2 and the built zip")
    root = os.path.join(run_dir, "A", "blender")
    user, out = os.path.join(root, "user"), os.path.join(root, "renders")
    os.makedirs(user)
    os.makedirs(out)
    z = os.path.join(root, os.path.basename(ZIP))
    shutil.copyfile(ZIP, z)                                  # (a rebuild may replace the dist zip meanwhile)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CHIMERA3D_", "BLENDER_"))}
    env["BLENDER_USER_RESOURCES"] = user
    p = subprocess.run([_blender(), "--factory-startup", "--command", "extension", "install-file", "-r",
                        "user_default", "--enable", z], capture_output=True, text=True, timeout=600, env=env)
    assert p.returncode == 0 and "Installed" in p.stdout + p.stderr, p.stdout[-2000:] + p.stderr[-2000:]
    inbox = computer_a["inbox"]
    cam = os.path.join(root, "cam_orbit.json")
    res = c3d('import "%s"; camera; cammove orbit --bpm 128 --bars 4; camexport "%s"' %
              (os.path.join(inbox, "sky_figure__splat.spz"), cam), os.path.join(root, "c3d"),
              os.path.join(root, "cam.c3d"))
    assert res["ok"] and os.path.isfile(cam), res
    script = os.path.join(root, "blender_inside.py")
    with open(script, "w") as fh:
        fh.write(BLENDER_INSIDE)
    args = {"splat_head": os.path.join(inbox, "sky_figure__splat.spz"),
            "splat_spz": os.path.join(computer_a["p2m"], "test_photo__splat.spz"),
            "points_ply": os.path.join(computer_a["p2m"], "test_photo__points.ply"),
            "points_glb": os.path.join(inbox, "test_photo__points.glb"), "cam_json": cam, "frame": 90,
            "out": out, "result": os.path.join(root, "result.json")}
    aj = os.path.join(root, "args.json")
    with open(aj, "w") as fh:
        json.dump(args, fh)
    p = blender(script, [aj], user)
    assert os.path.isfile(args["result"]), p.stdout[-3000:] + p.stderr[-3000:]
    return json.load(open(args["result"]))


@needs_ext
def test_a_blender_splats_points_and_a_c3d_camera_move(blender_run):
    r = blender_run
    assert r["ok"], r.get("error")
    assert r["enabled"] and r["import_splats"] == ["FINISHED"] and r["import_points"] == ["FINISHED"]
    assert {"Col", "opacity", "scale", "rot"} <= set(r["splat_attrs"]) and "C3D_Splats" in r["splat_modifiers"]
    assert {"Col", "radius"} <= set(r["point_attrs"])
    assert r["apply_camera"] == ["FINISHED"] and r["camera"]["keyed"] and r["camera"]["fps"] == 24
    assert r["camera"]["frames"][0] <= 1 and r["camera"]["frames"][1] >= 180
    assert r["camera"]["at"][1] < -1.0                                  # mid-orbit, still in front (-Y)
    far, turn = r["camera"]["vs_json"]
    assert far < 1e-3 and turn < 0.1, r["camera"]                       # Blender's camera = c3d's keys (m, degrees)
    for name, shot in r["renders"].items():
        assert os.path.isfile(shot["path"]), name
        assert shot["covered"] > 0.03, (name, shot)                     # the subject is in the frame
        assert shot["saturation"] > 0.04, (name, shot)                  # in the photo's colours, not grey


@needs_ext
def test_a_head_points_glb_imports_into_blender_with_colours(blender_run):
    """Fixed in phase 3: splat-gen's __points.glb could not reach Blender with its colours (Import Point Cloud
    read .ply only; the glTF import gave a vertex-only mesh or white points)."""
    r = blender_run
    assert r["import_points_glb"] == ["FINISHED"], r["import_points_glb"]
    assert any(t == "POINTCLOUD" and "Col" in attrs for t, attrs in r["points_glb_objects"])


@needs_ext
def test_a_recipe_spz_splats_import_into_blender(blender_run):
    """recipe photo-to-mixxer ships its splats as __splat.spz (phase 3); Chimera Splat's Import Splats reads it."""
    r = blender_run
    assert r["import_spz"] == ["FINISHED"], r["import_spz"]
    (kind, count, attrs, mods), = r["spz_objects"]
    assert kind == "MESH" and count > 150000 and {"Col", "opacity", "scale", "rot"} <= set(attrs), r["spz_objects"]
    assert "C3D_Splats" in mods


# ------------------------------------------------------------------------------------------------ found by the re-check
@needs_photo3d
def test_denoise_keeps_a_photos_far_floor(computer_b, run_dir):
    """recipe photo-to-mixxer, photo-points and photo-splats run `denoise` on the photo's points and splats. The room
    is a clean render (no scattered noise): the local flying-pixel rule alone removes 42 of 199,654 points; the
    global rule took 7,290 more (the floor rows by the wall, object outlines) while its spread was floored at 0.12,
    and about 600 at 0.2 (the sweep)."""
    _res, files = computer_b["room_points"]                         # the Head's points: not denoised
    d = os.path.join(run_dir, "C", "denoise")
    res = c3d('import "%s" pts; denoise pts' % os.path.join(files, "test_photo__points.glb"),
              os.path.join(d, "data"), os.path.join(d, "s.c3d"))
    assert res["ok"], res
    st = res["results"][-1]["data"]["objects"]["pts"]
    assert st["removed"] <= 0.01 * st["before"], st


@needs_photo3d
def test_points_glb_keeps_dark_colours(run_dir):
    """splat-gen's points file is `export ... web` (GLB POINTS), which Chimera Splat now imports into Blender. The
    Mixxer mesh went to 16-bit COLOR_0 in phase 3 because 8 bits of linear light band dark photos; points followed in
    the sweep (16-bit whenever 8 bits would band the colours)."""
    from PIL import Image
    from chimera3d.io import load_file
    d = os.path.join(run_dir, "C", "night")
    os.makedirs(d)
    night = os.path.join(d, "night_room.png")                      # the room at night: sRGB x 0.22 (0..53)
    Image.fromarray(np.round(np.asarray(Image.open(PHOTO).convert("RGB"), np.float64) * 0.22).astype(np.uint8)
                    ).save(night)
    glb, ply = os.path.join(d, "night__points.glb"), os.path.join(d, "night__points.ply")
    res = c3d('photo "%s" points --name night; export "%s" web --obj night; export "%s" --obj night' %
              (night, glb, ply), os.path.join(d, "data"), os.path.join(d, "s.c3d"))
    assert res["ok"] and os.path.isfile(glb) and os.path.isfile(ply), res

    def levels(path):
        c = np.clip(next(o for o in load_file(path).objects.values() if o.kind == "points").data.colors[:, :3], 0, 1)
        s = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)   # linear -> sRGB
        return [len(np.unique(np.round(s[:, i] * 255))) for i in range(3)]

    in_glb, in_ply = levels(glb), levels(ply)
    assert all(g >= 0.75 * p for g, p in zip(in_glb, in_ply)), (in_glb, in_ply)

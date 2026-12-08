"""Tests for the Chimera Heads in heads/ (mesh-tweaks, splat-gen): run.py is run the way Chimera runs it
(its own Python 3 with -E -s, JSON on stdin, the output folder in argv[1]), outside Chimera's sandbox.
The sandboxed runs (chimera --plugin-test) are in heads/README.md."""
import base64
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys

import pytest

from chimera3d import run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEADS = os.path.join(ROOT, "heads")
MESH = os.path.join(HEADS, "mesh-tweaks", "run.py")
SPLAT = os.path.join(HEADS, "splat-gen", "run.py")
PHOTO = "/Volumes/Extreme SSD/Chimera3D_SSD/test_assets/test_photo.png"
CHIMERA_PY = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else sys.executable


def _load(name, path):
    """Imports a file without leaving __pycache__ in heads/."""
    keep = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.dont_write_bytecode = keep


def _kit():
    return _load("c3d_headkit_t", os.path.join(HEADS, "c3d_headkit.py"))


KIT = _kit()


def head(script, req, tmp_path, env=None, raw=None):
    """Runs a Head like Chimera does. Returns (exit code, result JSON, progress events, output folder)."""
    out = tmp_path / "out"
    cache = tmp_path / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    e = {k: v for k, v in os.environ.items() if not k.startswith(("CHIMERA3D_DATA", "C3D_"))}
    e.update({"CHIMERA_CACHE": str(cache), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"})
    e.update(env or {})
    p = subprocess.run([CHIMERA_PY, "-E", "-s", script, str(out)], input=raw if raw is not None else
                       json.dumps(req).encode(), capture_output=True, env=e, timeout=600)
    lines = [ln for ln in p.stdout.decode().splitlines() if ln.strip().startswith("{")]
    result = json.loads(lines[-1]) if lines else None
    events = []
    for ln in p.stderr.decode().splitlines():
        try:
            events.append(json.loads(ln))
        except ValueError:
            pass
    return p.returncode, result, events, out


def attach(path, name=None):
    with open(path, "rb") as fh:
        return {"name": name or os.path.basename(path), "data_base64": base64.b64encode(fh.read()).decode()}


@pytest.fixture
def rock_glb(tmp_path):
    path = str(tmp_path / "rock.glb")
    ok, res = run(f"add sphere rock 1 --segments 64; noise rock 0.02; export {shlex.quote(path)}",
                  scene=str(tmp_path / "mk.c3d"))
    assert ok, res[-1]["message"]
    return path


def tris(path):
    from chimera3d import io as c3dio
    sc = c3dio.load_file(path)
    return sum(o.data.n_faces for o in sc.objects.values() if o.kind == "mesh")


# ---------------------------------------------------------------------------------------------- manifests

@pytest.mark.parametrize("hid", ["mesh-tweaks", "splat-gen"])
def test_manifest_follows_chimera_rules(hid):
    import re
    with open(os.path.join(HEADS, hid, "plugin.json")) as fh:
        m = json.load(fh)
    assert m["id"] == hid and re.fullmatch(r"[a-z0-9][a-z0-9-]{1,47}", m["id"])
    assert m["entry"] == "run.py" and m["interpreter"] == "python3" and "network" not in m
    assert all(not n.startswith("CHIMERA_") and re.fullmatch(r"[A-Z_][A-Z0-9_]{0,63}", n) for n in m["env"])
    assert 30 <= m["timeout_s"] <= 7200
    for k, v in m["options"]["properties"].items():
        assert v["type"] in ("boolean", "number", "integer", "string", "array") and len(v["description"]) <= 120
    # routing hygiene: words that would pull song/visual requests (or any 'chimera'/'3d' request) to us
    routed = (m["name"] + " " + m["id"] + " " + " ".join(m["tags"]) + " " + " ".join(m["task_kinds"])).lower()
    assert "chimera" not in routed and "3d " not in routed + " " and "song" not in routed
    assert "chimera" not in (m["summary"] + m["when_to_use"]).lower()
    if hid == "mesh-tweaks":                    # an OBJ export writes its texture as PNG, JPEG or WebP
        assert {"image/png", "image/jpeg", "image/webp", "text/plain"} <= set(m["produces"])
        # it can hand out models named from model-folders.txt (~/Downloads): kept to the owner's own computers
        # until they tick it in Settings > Heads, as Chimera's own file-reading Heads are
        assert m["lend"] is False
    if hid == "splat-gen":
        assert "remove_background" in m["options"]["properties"]
        assert m.get("lend", True) is True and "mixxer" in m["tags"]      # reads only the picture it is sent
        assert not set(m["task_kinds"]) & {"mesh-generation", "image-to-3d", "mesh-gen", "mesh", "3d", "3d-generation",
                                           "image-to-mesh"}


def test_routing_keeps_song_requests_away():
    rank = _load("rank_heads_t", os.path.join(HEADS, "tools", "rank_heads.py"))
    ours = rank.load([os.path.join(HEADS, h, "plugin.json") for h in ("mesh-tweaks", "splat-gen")])
    for q in ("I want a visual for my EDM song with a Chimera", "I want a 3d visual for my edm song with a Chimera",
              "make a visual for my song", "a music visualizer for Wraith", "make a 3d model of a dragon"):
        assert rank.candidates(ours, q, "") == [], q
    top = rank.candidates(ours, "make 3d text that says WRAITH", "")
    assert top and top[0][1] == "mesh-tweaks" and top[0][2] >= 0.5
    top = rank.candidates(ours, "decimate it to 20k triangles", "model/gltf-binary")
    assert top and top[0][1] == "mesh-tweaks"
    top = rank.candidates(ours, "turn this photo into a point cloud", "image/png")
    assert top and top[0][1] == "splat-gen" and top[0][2] >= 0.75
    assert rank.candidates(ours, "make a 3d model of this", "image/png") == []
    # in a pool, a better-rated Head within 0.2 of the best match goes first: a 3D model Head scores 0.50 here
    top = rank.candidates(ours, "make a mesh of this for mixxer", "image/png")
    assert top and top[0][1] == "splat-gen" and top[0][2] >= 0.75
    assert rank.candidates(ours, "draw a red sphere on a table", "") == []
    album = rank.candidates(ours, "make an album cover with the text WRAITH in chrome letters", "")
    assert all(r[2] < 0.42 for r in album), album                       # behind the picture Heads' 0.42


# ---------------------------------------------------------------------------------------------- probe

@pytest.mark.parametrize("script,caps", [(MESH, "mesh-editing"), (SPLAT, "point-cloud")])
def test_probe(script, caps):
    p = subprocess.run([CHIMERA_PY, "-E", "-s", script, "--probe"], capture_output=True, timeout=120)
    assert p.returncode == 0
    pr = json.loads(p.stdout.decode().strip().splitlines()[-1])
    if script == SPLAT and not KIT.has_depth_model(KIT.models_dir(ROOT)):
        assert pr["have"] is False and "depth model" in pr["missing"][0]
        return
    assert pr["have"] is True and caps in pr["caps"] and pr["missing"] == []
    reads = pr["sandbox"]["read"]
    assert ROOT in reads and os.path.join(ROOT, ".venv") in reads
    real = os.path.realpath(os.path.join(ROOT, ".venv", "bin", "python"))
    assert any(real.startswith(r + os.sep) for r in reads)          # the venv's real base Python
    assert all(os.path.isabs(r) and r not in ("/", "/Users", "/Volumes") for r in reads)


def test_probe_without_chimera3d(tmp_path):
    d = tmp_path / "plugins" / "mesh-tweaks"
    d.mkdir(parents=True)
    shutil.copy(MESH, d / "run.py")
    env = dict(os.environ, HOME=str(tmp_path))
    env.pop("CHIMERA3D_HOME", None)
    p = subprocess.run([CHIMERA_PY, "-E", "-s", str(d / "run.py"), "--probe"], capture_output=True, env=env,
                       timeout=60)
    pr = json.loads(p.stdout.decode().strip().splitlines()[-1])
    assert pr["have"] is False and "isn't on this computer" in pr["missing"][0]
    p = subprocess.run([CHIMERA_PY, "-E", "-s", str(d / "run.py"), str(tmp_path / "o")], input=b'{"request": "x"}',
                       capture_output=True, env=env, timeout=60)
    assert p.returncode == 3 and json.loads(p.stdout.decode())["retryable"] is True


def test_installed_copy_finds_chimera3d_through_the_home_file(tmp_path):
    d = tmp_path / "plugins" / "mesh-tweaks"
    d.mkdir(parents=True)
    shutil.copy(MESH, d / "run.py")
    (d / "chimera3d_home.txt").write_text(ROOT + "\n")
    env = dict(os.environ, HOME=str(tmp_path))
    p = subprocess.run([CHIMERA_PY, "-E", "-s", str(d / "run.py"), "--probe"], capture_output=True, env=env,
                       timeout=60)
    assert json.loads(p.stdout.decode().strip().splitlines()[-1])["have"] is True


# ---------------------------------------------------------------------------------------------- mesh-tweaks

def test_words_only_3d_text(tmp_path):
    code, res, events, out = head(MESH, {"request": 'make 3d text that says "WRAITH" in gold, 2 metres wide',
                                         "return": "files"}, tmp_path)
    assert code == 0 and res["ok"], res
    assert [f["path"] for f in res["files"]] == ["wraith.glb"]
    assert os.path.isfile(out / "wraith.glb") and not os.path.exists(out / ".work")
    assert res["summary"].startswith("mesh-tweaks: added text 'wraith'") and len(res["summary"]) <= 400
    assert "in gold (#d4af37)" in res["summary"], res["summary"]          # the colour survives the 72-char cut
    assert events and all(e["event"] == "progress" and 0 <= e["fraction"] <= 1 for e in events)
    assert any("fit wraith 2 width" in e["message"] for e in events)


def test_glb_in_with_an_edit(tmp_path, rock_glb):
    before = tris(rock_glb)
    req = {"request": "decimate it to 2000 triangles, 2 metres tall, red, export for mixxer",
           "image": attach(rock_glb), "return": "files"}
    code, res, events, out = head(MESH, req, tmp_path)
    assert code == 0 and res["ok"], res
    assert [f["path"] for f in res["files"]] == ["rock__mesh.glb"]
    after = tris(str(out / "rock__mesh.glb"))
    assert before > 3000 and after <= 2000
    from chimera3d import io as c3dio
    sc = c3dio.load_file(str(out / "rock__mesh.glb"))
    b = sc.bounds()
    assert b[1][2] - b[0][2] == pytest.approx(2.0, rel=0.01)
    assert "decimate rock" in res["summary"]


def test_options_commands_and_format_smallest(tmp_path, rock_glb):
    req = {"request": "", "image": attach(rock_glb),
           "options": {"commands": ["decimate rock 0.3", "ground rock"], "format": "smallest"}}
    code, res, events, out = head(MESH, req, tmp_path)
    assert code == 0 and res["ok"], res
    names = [f["path"] for f in res["files"]]
    assert len(names) == 1 and names[0].startswith("rock.")
    assert names[0].endswith((".glb", ".ply"))


def test_model_filled_options_are_checked_against_the_words(tmp_path, rock_glb):
    # a small model filled triangles and color that the words never asked for: only op stays
    req = {"request": "make it lighter", "image": attach(rock_glb),
           "options": {"op": "decimate", "triangles": 100, "color": "red"}}
    code, res, events, out = head(MESH, req, tmp_path)
    assert code == 0 and res["ok"], res
    assert "decimate rock" in res["summary"] and "#e01b24" not in res["summary"]
    assert tris(str(out / res["files"][0]["path"])) > 1000


def test_convert_to_obj_returns_obj_and_mtl(tmp_path, rock_glb):
    code, res, events, out = head(MESH, {"request": "make it red and convert it to obj", "image": attach(rock_glb)},
                                  tmp_path)
    assert code == 0 and res["ok"], res
    names = sorted(f["path"] for f in res["files"])
    assert names == ["rock.mtl", "rock.obj"]
    assert "Kd " in (out / "rock.mtl").read_text()


def test_no_edit_in_the_words(tmp_path, rock_glb):
    code, res, events, out = head(MESH, {"request": "what is a polygon?", "image": attach(rock_glb)}, tmp_path)
    assert code == 2 and res["ok"] is False and res["retryable"] is False
    assert "question" in res["error"]


def test_edit_words_without_a_file(tmp_path):
    code, res, events, out = head(MESH, {"request": "decimate it to 5000 triangles"}, tmp_path)
    assert code == 2 and res["retryable"] is False
    assert "needs a 3D file (GLB, OBJ, PLY or STL)" in res["error"] and "3D text" in res["error"]
    assert "a Head that makes 3D models" in res["error"]              # 'make a low poly tree' if the gate lets it by


@pytest.mark.parametrize("req,raw,why", [
    (None, b"not json", "wasn't JSON"),
    ({"request": "decimate", "image": {"name": "x.glb", "data_base64": base64.b64encode(b"hello").decode()}}, None,
     "Send a GLB"),
    ({"request": "decimate", "image": {"name": "p.png", "data_base64": base64.b64encode(
        b"\x89PNG\r\n\x1a\n" + b"0" * 64).decode()}}, None, "splat-gen"),
    ({"request": ""}, None, "Say what to do"),
])
def test_bad_input(tmp_path, req, raw, why):
    code, res, events, out = head(MESH, req, tmp_path, raw=raw)
    assert code == 2 and res["ok"] is False and res["retryable"] is False
    assert why in res["error"]
    assert not (out / ".work").exists()                  # the work folder goes on failures too


def test_too_big_files_are_refused(tmp_path):
    kit = _kit()
    kit.MAX_FILE = 1000
    big = tmp_path / "w" / "big.glb"
    big.parent.mkdir()
    big.write_bytes(b"x" * 5000)
    out = tmp_path / "o"
    out.mkdir()
    files, total, err = kit.collect([{"files": [str(big)]}], [str(tmp_path / "w")], str(out), (".glb",))
    assert files == [] and "more than Chimera carries" in err
    kit.MAX_FILE, kit.MAX_ALL = 10000, 6000
    small = tmp_path / "w" / "a.glb"
    small.write_bytes(b"x" * 4000)
    files, total, err = kit.collect([{"files": [str(small), str(big)]}], [str(tmp_path / "w")], str(out), (".glb",))
    assert [f["path"] for f in files] == ["a.glb"] and "64 MB" in err
    outside = tmp_path / "elsewhere.glb"
    outside.write_bytes(b"x")
    files, total, err = kit.collect([{"files": [str(outside)]}], [str(tmp_path / "w")], str(out), (".glb",))
    assert files == [] and err is None


def test_script_quoting_survives_odd_words():
    from chimera3d.registry import split_line, split_script
    words = 'text that says "it\'s; DROP" and $HOME `x` \\ ok'
    script = "ask %s --out %s --opts %s" % (KIT.dq(words), KIT.dq("/a b/c"), KIT.jq({"text": "it's \"x\""}))
    lines = split_script(script)
    assert len(lines) == 1
    toks = split_line(lines[0])
    assert toks[0] == "ask" and toks[2:4] == ["--out", "/a b/c"]
    assert toks[1].replace("”", '"') == words.replace("\\", "/")
    assert json.loads(toks[5]) == {"text": "it's \"x\""}


def test_sniffing():
    assert KIT.model_ext("a.bin", b"glTF\x02\x00\x00\x00") == ".glb"
    assert KIT.model_ext("", b"ply\nformat ascii 1.0\n") == ".ply"
    assert KIT.model_ext("", b"solid cube\nfacet") == ".stl"
    assert KIT.model_ext("", b"# hi\nv 0 0 0\nv 1 0 0\n") == ".obj"
    assert KIT.model_ext("x.glb", b"\x89PNG\r\n\x1a\n") == ""
    assert KIT.picture_ext(b"\xff\xd8\xff\xe0") == ".jpg"
    assert KIT.picture_ext(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == ".webp"
    assert KIT.safe_stem("My Photo (1).PNG", "x") == "My_Photo_1" and KIT.safe_stem("MX_a.png", "x") == "c3d_MX_a"


# ---------------------------------------------------------------------------------------------- splat-gen

def test_splat_gen_needs_a_picture(tmp_path, rock_glb):
    code, res, events, out = head(SPLAT, {"request": "a point cloud"}, tmp_path)
    assert code == 2 and "Attach the photo" in res["error"]
    code, res, events, out = head(SPLAT, {"request": "points", "image": attach(rock_glb)}, tmp_path)
    assert code == 2 and "PNG, JPEG or WebP" in res["error"]


def test_splat_gen_without_depth_models_tries_elsewhere(tmp_path):
    from PIL import Image
    img = tmp_path / "cat.png"
    Image.new("RGB", (32, 24), (90, 120, 200)).save(img)
    empty = tmp_path / "no_models"
    empty.mkdir()
    code, res, events, out = head(SPLAT, {"request": "points", "image": attach(str(img))}, tmp_path,
                                  env={"CHIMERA3D_MODELS": str(empty)})
    assert code == 3 and res["retryable"] is True and "depth model" in res["error"]


needs_models = pytest.mark.skipif(not (KIT.has_depth_model(KIT.models_dir(ROOT)) and os.path.isfile(PHOTO)),
                                  reason="depth models or the test photo (on the SSD) are not here")


@needs_models
def test_splat_gen_photo_to_mixxer_mesh_photo_and_splats(tmp_path):
    code, res, events, out = head(SPLAT, {"request": "", "image": attach(PHOTO), "return": "files"}, tmp_path)
    assert code == 0 and res["ok"], res
    names = sorted(f["path"] for f in res["files"])
    assert names == ["test_photo__mesh.glb", "test_photo__photo.png", "test_photo__points.glb",
                     "test_photo__splat.spz"]                    # (SPZ: about 8x smaller than the 3DGS PLY)
    sizes = {n: os.path.getsize(out / n) for n in names}
    assert all(s <= 30 << 20 for s in sizes.values()) and sum(sizes.values()) <= 60 << 20
    with open(out / "test_photo__mesh.glb", "rb") as fh:
        blob = fh.read()
    n = int.from_bytes(blob[12:16], "little")
    doc = json.loads(blob[20:20 + n])
    prim = doc["meshes"][0]["primitives"][0]
    assert prim.get("mode", 4) == 4 and "COLOR_0" in prim["attributes"] and "NORMAL" not in prim["attributes"]
    assert "extensionsRequired" not in doc and doc["nodes"][0]["name"].startswith("C3D_")
    assert doc["accessors"][prim["attributes"]["POSITION"]]["count"] <= 65535
    from PIL import Image
    im = Image.open(out / "test_photo__photo.png")
    assert im.mode == "RGBA" and max(im.size) <= 2048
    from chimera3d.io import load_file
    sp = next(o for o in load_file(str(out / "test_photo__splat.spz")).objects.values() if o.kind == "splats")
    assert sp.data.n_splats > 100000 and sizes["test_photo__splat.spz"] < sizes["test_photo__points.glb"]
    assert "splat-gen: photo test_photo" in res["summary"]


@needs_models
def test_splat_gen_drops_transparent_pixels(tmp_path):
    from PIL import Image
    from chimera3d import io as c3dio

    def aspect(path):
        sc = c3dio.load_file(path)
        o = [o for o in sc.objects.values() if o.kind in ("points", "mesh")][0]
        p = o.data.positions
        ext = p.max(axis=0) - p.min(axis=0)
        return float(ext[0] / ext[2])           # width / height (Z up)

    im = Image.open(PHOTO).convert("RGBA")
    w, h = im.size
    px = im.load()
    for y in range(h):
        for x in range(w // 2):                 # the left half is cut away, as Chimera's remove_background does
            r, g, b, _ = px[x, y]
            px[x, y] = (r, g, b, 0)
    cut = tmp_path / "cut.png"
    im.save(cut)
    full_dir, cut_dir = tmp_path / "full", tmp_path / "half"
    full_dir.mkdir()
    cut_dir.mkdir()
    code, res, _, out = head(SPLAT, {"request": "a point cloud", "image": attach(PHOTO)}, full_dir)
    assert code == 0, res
    full = aspect(str(out / "test_photo__points.glb"))
    req = {"request": "a point cloud", "image": attach(str(cut)), "options": {"remove_background": True}}
    code, res, _, out = head(SPLAT, req, cut_dir)
    assert code == 0 and res["ok"], res
    assert [f["path"] for f in res["files"]] == ["cut__points.glb"]
    assert aspect(str(out / "cut__points.glb")) < 0.75 * full


# ---------------------------------------------------------------------------------------------- progress and Stop

def test_beat_sends_progress_when_chimera3d_is_quiet(capsys):
    import time
    kit = _kit()
    kit._last[0] = time.time() - 9                       # nothing said for 9 s
    beat = kit.Beat("Working", 10)
    beat.start()
    time.sleep(2.6)
    beat.stop()
    err = capsys.readouterr().err.strip().splitlines()
    ev = [json.loads(x) for x in err if x.startswith("{")]
    assert ev and ev[0]["event"] == "progress" and ev[0]["message"].startswith("Working...")


def test_stop_ends_the_chimera3d_child(tmp_path):
    import signal
    import time
    fake = tmp_path / "fakepython"
    pidfile = tmp_path / "child.pid"
    fake.write_text("#!/bin/sh\necho $$ > %s\nexec sleep 60\n" % shlex.quote(str(pidfile)))
    fake.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CHIMERA3D_DATA", "C3D_"))}
    env.update(CHIMERA_CACHE=str(tmp_path / "cache"), CHIMERA3D_PYTHON=str(fake))
    p = subprocess.Popen([CHIMERA_PY, "-E", "-s", MESH, str(tmp_path / "out")], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    p.stdin.write(b'{"request": "make 3d text that says HI"}')
    p.stdin.close()
    for _ in range(100):
        if pidfile.exists() and pidfile.read_text().strip():
            break
        time.sleep(0.05)
    child = int(pidfile.read_text())
    p.send_signal(signal.SIGTERM)                       # Chimera's Stop
    assert p.wait(timeout=10) == 1
    time.sleep(0.3)
    try:
        os.kill(child, 0)
        gone = False
    except ProcessLookupError:
        gone = True
    if not gone:                                         # a zombie still answers kill 0: check its state
        st = subprocess.run(["ps", "-o", "stat=", "-p", str(child)], capture_output=True, text=True).stdout.strip()
        gone = st == "" or st.startswith("Z")
    assert gone


# ---------------------------------------------------------------------------------------------- review fixes

def test_question_with_a_model_filled_op_makes_nothing(tmp_path, rock_glb):
    # qwen3.5:2b filled op=decimate for this request with Chimera's options prompt (2026-12-06)
    req = {"request": "is this model too big?", "image": attach(rock_glb), "options": {"op": "decimate"}}
    code, res, events, out = head(MESH, req, tmp_path)
    assert code == 2 and res["retryable"] is False and "question" in res["error"]
    assert not out.exists() or os.listdir(out) == []
    code, res, events, out = head(MESH, {"request": "what is a polygon?", "options": {"op": "shape"}}, tmp_path)
    assert code == 2 and "question" in res["error"]


def test_mixed_case_text_from_words(tmp_path):
    code, res, events, out = head(MESH, {"request": "make 3d text that says Hello World in red"}, tmp_path)
    assert code == 0 and res["ok"], res
    assert [f["path"] for f in res["files"]] == ["hello_world.glb"]
    assert "Hello World" in res["summary"]


def test_commands_as_one_string(tmp_path, rock_glb):
    req = {"request": "", "image": attach(rock_glb), "options": {"commands": "decimate rock 0.3; ground rock"}}
    code, res, events, out = head(MESH, req, tmp_path)
    assert code == 0 and res["ok"], res
    assert "decimate rock" in res["summary"] and [f["path"] for f in res["files"]] == ["rock.glb"]


def test_a_heads_kind_suffix_is_not_doubled():
    assert KIT.safe_stem("cat__mesh.glb", "x") == "cat" and KIT.safe_stem("cat__splat.ply", "x") == "cat"
    assert KIT.safe_stem("my__mesh__points.glb", "x") == "my__mesh" and KIT.safe_stem("__mesh.glb", "x") == "mesh"


def test_sidecars_in_a_cache_on_exfat_are_removed(tmp_path):
    kit = _kit()
    cache = tmp_path / "cache"
    (cache / "data").mkdir(parents=True)
    (cache / "last-job.log").write_text("log")
    (cache / "._last-job.log").write_bytes(b"\x00\x05\x16\x07" + b"\x00" * 60)      # AppleDouble
    (cache / "._data").write_bytes(b"\x00\x05\x16\x07" + b"\x00" * 60)
    (cache / "._notes.txt").write_bytes(b"not appledouble")                         # someone's own file
    kit.tidy_sidecars(str(cache))
    assert sorted(os.listdir(cache)) == ["._notes.txt", "data", "last-job.log"]


def test_summary_names_only_the_kinds_that_come_back():
    # 'points and splats' runs photo ... all: the mesh is made but not returned, so the summary leaves it out
    steps = [{"message": "ask ran 3 commands:", "data": {"steps": [
        {"message": "photo city: added city (mesh 9 verts, 12 tris), city_points (5 points), city_splats (4 splats)"},
        {"message": "exported city_points for web: glb 1 KB"}]}}]
    assert KIT._first_lines(steps, ["city__points.glb", "city__splat.ply"]) == ["photo city: 5 points; 4 splats"]
    assert KIT._first_lines(steps, ["city__mesh.glb", "city__photo.png"]) == ["photo city: mesh 9 verts, 12 tris"]


def test_prune_keeps_what_another_run_is_writing(tmp_path):
    # Chimera runs steps side by side: one run's clean-up must not delete the other run's fresh files
    import time
    kit = _kit()
    out = tmp_path / "cache" / "data" / "out"
    out.mkdir(parents=True)
    mine, theirs, stale = out / "mine.glb", out / "theirs.glb", out / "old.glb"
    for p in (mine, theirs, stale):
        p.write_bytes(b"x")
    hours_ago = time.time() - 3 * 3600
    os.utime(stale, (hours_ago, hours_ago))
    kit.prune(str(tmp_path / "cache"), own=[str(mine)])
    assert sorted(os.listdir(out)) == ["theirs.glb"]


# ---------------------------------------------------------------------------------------------- phase 3 fixes

def _glb_doc(path):
    import struct
    blob = open(path, "rb").read()
    return json.loads(blob[20:20 + struct.unpack("<I", blob[12:16])[0]])


def test_a_cut_reply_keeps_its_dots():
    assert KIT._period("6 letters...") == "6 letters..." and KIT._period("done") == "done."
    assert KIT._period("done.") == "done."
    assert KIT._period(KIT._cut("one two three. four five six seven eight nine", 20)) == "one two three..."
    assert KIT._cut("coloured spots...; cammove slingshot (MB15) on Camera", 30) == "coloured spots..."
    steps = [{"data": {"unknown": ["part %d of a long request with many words in it" % i for i in range(9)]}}]
    said = KIT.not_done(steps)
    assert said.startswith(" Not done (not understood): part 0") and said.endswith("..."), said


def test_probe_says_which_folder_is_missing(tmp_path):
    d = tmp_path / "plugins" / "splat-gen"
    d.mkdir(parents=True)
    shutil.copy(SPLAT, d / "run.py")
    (d / "chimera3d_home.txt").write_text(ROOT + "\n")
    cache = tmp_path / "plugin-cache"
    cache.mkdir()
    env = dict(os.environ, HOME=str(tmp_path))

    def probe():
        p = subprocess.run([CHIMERA_PY, "-E", "-s", str(d / "run.py"), "--probe"], capture_output=True, env=env,
                           timeout=60)
        return json.loads(p.stdout.decode().strip().splitlines()[-1])

    os.symlink("/Volumes/No Such Drive c3d test/cache/splat-gen", cache / "splat-gen")    # the drive is unplugged
    pr = probe()
    assert pr["have"] is False
    assert any("(is the drive /Volumes/No Such Drive c3d test plugged in?)" in m for m in pr["missing"]), pr
    os.remove(cache / "splat-gen")
    os.symlink(str(tmp_path / "deleted" / "splat-gen"), cache / "splat-gen")     # the folder was deleted
    pr = probe()
    assert pr["have"] is False and not os.path.exists(tmp_path / "deleted")
    assert any("make it again with %s --cache-on" % os.path.join(ROOT, "heads", "install.sh") in m
               for m in pr["missing"]), pr


def test_the_boot_volume_link_is_no_unplugged_drive():
    if os.path.islink("/Volumes/Macintosh HD") and os.path.isdir("/Volumes/Macintosh HD"):
        assert KIT._drive_hint("/Volumes/Macintosh HD/Users") == ""
    if sys.platform == "darwin":
        assert KIT._drive_hint("/Volumes/No Such Drive c3d test/x") == \
            " (is the drive /Volumes/No Such Drive c3d test plugged in?)"
    assert KIT._drive_hint(os.path.join(ROOT, "heads")) == ""


def test_probe_names_the_models_folder_that_was_asked_for(tmp_path, monkeypatch):
    home = tmp_path / "c3d"
    home.mkdir()
    (home / "chimera3d.json").write_text(json.dumps({"data_dir": "/Volumes/No Such Drive c3d test/data"}))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CHIMERA3D_MODELS", "/Volumes/No Such Drive c3d test/models")
    said = " | ".join(KIT.probe({"id": "splat-gen", "needs_models": True}, str(home))["missing"])
    assert ("the depth models folder /Volumes/No Such Drive c3d test/models isn't there (is the drive "
            "/Volumes/No Such Drive c3d test plugged in?)") in said, said
    assert "Chimera3D_data" not in said
    monkeypatch.delenv("CHIMERA3D_MODELS")
    said = " | ".join(KIT.probe({"id": "splat-gen", "needs_models": True}, str(home))["missing"])
    assert "the depth models folder /Volumes/No Such Drive c3d test/data/models isn't there" in said, said


def test_reply_says_what_was_not_done(tmp_path):
    # the camera move had no word rule and the summary claimed a full success (mesh-tweaks README promises notes)
    code, res, events, out = head(MESH, {"request": "make a red sphere and dance a jig"}, tmp_path)
    assert code == 0 and res["ok"], res
    assert "Not done (not understood): dance a jig." in res["summary"]
    steps = [{"data": {"unknown": ["add a slingshot camera move"],
                       "notes": ["did not use: mb", "skipped (not understood): add a slingshot camera move",
                                 "files go into the out folder: x.glb"]}}]
    said = KIT.not_done(steps)
    assert "Not done (not understood): add a slingshot camera move." in said
    assert "Words not used: mb." in said and "Note: files go into the out folder: x.glb." in said


def test_lights_and_camera_moves_come_back_in_the_glb(tmp_path):
    req = {"request": "make 3d text that says WRAITH in gold, with club lights and a slingshot camera move at 174 bpm"}
    code, res, events, out = head(MESH, req, tmp_path)
    assert code == 0 and res["ok"], res
    assert [f["path"] for f in res["files"]] == ["wraith.glb"]
    doc = _glb_doc(str(out / "wraith.glb"))
    assert "KHR_lights_punctual" in doc.get("extensionsUsed", []) and doc.get("animations")
    assert "lights club" in res["summary"] and "cammove slingshot" in res["summary"]
    code, res, events, out = head(MESH, {"request": "3d text WRAITH with club lights, export for mixxer"},
                                  tmp_path / "mx")
    assert code == 0 and [f["path"] for f in res["files"]] == ["wraith__mesh.glb"]
    assert "Mixxer file holds the mesh only" in res["summary"]


def test_a_size_in_mb_shrinks_the_file_not_the_model(tmp_path, rock_glb):
    before = os.path.getsize(rock_glb)
    req = {"request": "make it smaller than 40 KB for mixxer", "image": attach(rock_glb)}
    code, res, events, out = head(MESH, req, tmp_path)
    assert code == 0 and res["ok"], res
    assert [f["path"] for f in res["files"]] == ["rock__mesh.glb"]
    assert os.path.getsize(out / "rock__mesh.glb") <= 40 * 1024 < before
    from chimera3d import io as c3dio
    b = c3dio.load_file(str(out / "rock__mesh.glb")).bounds()
    assert b[1][2] - b[0][2] == pytest.approx(1.0, rel=0.05)          # still 1 m: no scale
    assert "recipe shrink rock done: " in res["summary"] and "under 40.0 KB for mixxer" in res["summary"]


def test_words_in_a_head_never_write_outside_the_run(tmp_path, rock_glb):
    away = tmp_path / "elsewhere"
    for words in ("views %s/escaped_views.png" % away, "c3d camera cam; camexport %s/escaped_cam.json" % away):
        code, res, events, out = head(MESH, {"request": words, "image": attach(rock_glb)}, tmp_path / "r")
        assert code == 0 and res["ok"], res
        assert not away.exists(), words
        names = [f["path"] for f in res["files"]]
        assert ("escaped_views.png" in names) or ("rock__camera.json" in names), names
        shutil.rmtree(tmp_path / "r", ignore_errors=True)
    code, res, events, out = head(MESH, {"request": "c3d models fetch da3", "image": attach(rock_glb)}, tmp_path)
    assert code == 2 and "no 3D edit found" in res["error"]                      # nothing ran, nothing fetched
    assert not any(e["message"].startswith("models") for e in events)


def _installed_copy(tmp_path, folders):
    d = tmp_path / "plugins" / "mesh-tweaks"
    d.mkdir(parents=True)
    shutil.copy(MESH, d / "run.py")
    (d / "chimera3d_home.txt").write_text(ROOT + "\n")
    (d / "model-folders.txt").write_text("# test\n" + "\n".join(str(f) for f in folders) + "\n")
    return str(d / "run.py")


def test_a_model_named_from_the_model_folders(tmp_path, rock_glb):
    # a chat can attach only pictures: a model named in the words is read from model-folders.txt's folders
    lib = tmp_path / "lib" / "sub"
    lib.mkdir(parents=True)
    shutil.copy(rock_glb, lib / "test_photo__mesh.glb")
    script = _installed_copy(tmp_path, [tmp_path / "lib"])
    p = subprocess.run([CHIMERA_PY, "-E", "-s", script, "--probe"], capture_output=True, timeout=120)
    pr = json.loads(p.stdout.decode().strip().splitlines()[-1])
    assert str(tmp_path / "lib") in pr["sandbox"]["read"]
    req = {"request": "decimate test_photo__mesh to 2000 triangles and export for mixxer"}
    code, res, events, out = head(script, req, tmp_path / "run")
    assert code == 0 and res["ok"], res
    assert [f["path"] for f in res["files"]] == ["test_photo__mesh.glb"]
    assert tris(str(out / "test_photo__mesh.glb")) <= 2000
    assert "Used test_photo__mesh.glb from" in res["summary"]
    code, res, events, out = head(script, {"request": "make rock2 red"}, tmp_path / "run2")
    assert code == 2 and "test_photo__mesh.glb" in res["error"] and "model-folders.txt" in res["error"]
    code, res, events, out = head(script, {"request": "a red sphere"}, tmp_path / "run3")
    assert code == 0 and [f["path"] for f in res["files"]] == ["sphere.glb"]       # words alone still make shapes
    assert KIT.model_folders({"model_folders": True}, ROOT, here=str(tmp_path / "plugins" / "mesh-tweaks")) == \
        [str(tmp_path / "lib")]
    assert KIT.model_folders({}, ROOT) == []                                       # splat-gen reads none


def test_sizes_count_in_1024s_like_chimera():
    # Chimera's chat (attach.go humanBytes) and c3d count 1024 bytes a KB: 1,769,828 B is 1.7 MB, not 1.8
    assert KIT.nice_size(1769828) == "1.7 MB" and KIT.nice_size(188000) == "184 KB"
    assert KIT.nice_size(2 << 20) == "2 MB" and KIT.nice_size(900) == "900 bytes"


def test_readme_try_it_command_is_valid_json_in_bash(tmp_path):
    import re as _re
    text = open(os.path.join(HEADS, "mesh-tweaks", "README.md")).read()
    line = next(ln for ln in text.splitlines() if ln.strip().startswith("printf"))
    cmd = _re.sub(r"\s*\|\s*\\?\s*$", "", line.strip())                          # the part before the pipe
    for shell in ("/bin/bash", "/bin/sh"):
        out = subprocess.run([shell, "-c", cmd], capture_output=True, timeout=30).stdout.decode()
        assert json.loads(out)["request"] == 'make 3d text that says "WRAITH" in gold', shell


@needs_models
def test_splat_gen_edm_words_on_the_test_photo(tmp_path):
    req = {"request": "I want a visual for my EDM song with a Chimera", "image": attach(PHOTO)}
    code, res, events, out = head(SPLAT, req, tmp_path)
    assert code == 0 and res["ok"], res
    assert sorted(f["path"] for f in res["files"]) == ["test_photo__mesh.glb", "test_photo__photo.png"]
    assert "Words not used" not in res["summary"] and "Not done" not in res["summary"]

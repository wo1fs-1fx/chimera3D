"""The shared part of the Chimera3D Heads (mesh-tweaks, splat-gen): Chimera's run contract around
`python -m chimera3d do "<lines>" --scene <work>/<name>.c3d --json`, which runs in Chimera3D's own Python.

Each Head's run.py finds the Chimera3D folder, puts <folder>/heads on sys.path, imports this file and
calls main(SPEC, folder). So an installed Head always runs the code of the Chimera3D it calls.

Chimera's contract (chimera/heads/README.md, chimera/app/plugins.go):
  --probe   prints {"have", "caps", "missing", "sandbox": {"read": [absolute folders]}} and exits 0
  run       stdin:  {"request": words, "image": {"name", "data_base64"} (absent: words only),
                     "options": {...} (absent when a program sends none), "return": "files"}
                    ("image" is Chimera's name for the one attached file, of any type)
            argv[1] or CHIMERA_OUT: the folder for the results
            stderr: {"event": "progress", "fraction": 0..1, "message": "..."} lines, at least every 20 s
            stdout: last line {"ok": true, "summary", "files": [{"path"}]} or {"ok": false, "error", "retryable"}
            exit:   0 done, 1 failed, 2 bad input (never retried), 3 can't run on this computer (retried elsewhere)

Chimera runs run.py with its own Python 3 (/usr/bin/python3 3.9 on a Mac without Homebrew) and -E -s, in a
sandbox: no network, writes only in the run folder, CHIMERA_CACHE and the temp folders, /Users and
/Volumes readable only where the probe's sandbox.read says. So this file is standard library only and
3.9-compatible, and inside the sandbox Chimera3D gets CHIMERA3D_DATA=<CHIMERA_CACHE>/data (never the SSD)
and CHIMERA3D_MODELS=<the depth models folder> (read-only).

options.commands (a list of Chimera3D command lines) is for programs that call a Head directly (a
run_plugin step, chimera --plugin-test): Chimera's chat never fills it. "{input}" in them is the attached
file, "{out}" the folder whose files come back.
"""
import base64
import collections
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

MAX_FILE = 30 << 20          # Chimera carries 32 MB a file...
MAX_ALL = 60 << 20           # ...and 64 MB a step
PICTURES = ((b"\x89PNG", ".png"), (b"\xff\xd8\xff", ".jpg"), (b"RIFF", ".webp"))
MODEL_EXTS = (".glb", ".gltf", ".obj", ".ply", ".stl", ".spz", ".splat")
DEPTH_MODELS = ("da3-small/onnx/model.onnx", "da2-small/onnx/model.onnx", "moge2-vits/model.onnx")
TOO_BROAD = ("/", "/Users", "/Volumes", "/home", "/root", "/private", "/System", "/Library")

_said = threading.Lock()
_last = [time.time()]
_child = [None]


# ----------------------------------------------------------------------------------------------
# output
# ----------------------------------------------------------------------------------------------

def progress(fraction, message):
    with _said:
        sys.stderr.write(json.dumps({"event": "progress", "fraction": round(max(0.0, min(1.0, fraction)), 4),
                                     "message": str(message)[:200]}) + "\n")
        sys.stderr.flush()
        _last[0] = time.time()


def finish(result, code):
    sys.stdout.write(json.dumps(result) + "\n")
    sys.stdout.flush()
    return code


def fail(error, code, retryable=False):
    return {"ok": False, "error": error, "retryable": bool(retryable)}, code


# ----------------------------------------------------------------------------------------------
# finding Chimera3D's Python and the depth models
# ----------------------------------------------------------------------------------------------

def find_python(home):
    for p in (os.environ.get("CHIMERA3D_PYTHON"),
              os.path.join(home, ".venv", "bin", "python"),
              os.path.join(home, ".venv", "Scripts", "python.exe")):
        if p and os.path.isfile(p):
            return p
    return ""


def link_dirs(path):
    """The folders a chain of symlinks passes through and the real Python install it ends in: a venv's
    python links to its base Python, which the sandbox must also let it read."""
    dirs, p = [], os.path.abspath(path)
    for _ in range(16):
        dirs.append(os.path.dirname(p))
        if not os.path.islink(p):
            break
        t = os.readlink(p)
        p = os.path.normpath(t if os.path.isabs(t) else os.path.join(os.path.dirname(p), t))
    real = os.path.realpath(path)
    dirs.append(os.path.dirname(os.path.dirname(real)))          # e.g. .../Python.framework/Versions/3.12
    venv = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    try:
        with open(os.path.join(venv, "pyvenv.cfg")) as fh:
            for line in fh:
                k, _, v = line.partition("=")
                if k.strip() == "home" and v.strip():
                    dirs += [v.strip(), os.path.realpath(v.strip())]
    except OSError:
        pass
    return dirs


def configured_models(home):
    """<data_dir>/models from Chimera3D's chimera3d.json ("" when it names none)."""
    try:
        with open(os.path.join(home, "chimera3d.json")) as fh:
            d = json.load(fh).get("data_dir")
        return os.path.join(os.path.expanduser(d), "models") if d else ""
    except (OSError, ValueError, AttributeError, TypeError):
        return ""


def models_dir(home):
    """CHIMERA3D_MODELS, else <data_dir>/models from Chimera3D's chimera3d.json, else ~/Chimera3D_data/models."""
    cands = [os.environ.get("CHIMERA3D_MODELS"), configured_models(home),
             os.path.join(os.path.expanduser("~"), "Chimera3D_data", "models")]
    for d in cands:
        if d and os.path.isdir(d):
            return os.path.abspath(d)
    return ""


def _drive_root(path):
    """The mount point of the drive a path is on: /Volumes/<name> (macOS), /media/<user>/<name>,
    /run/media/<user>/<name> or /mnt/<name> (Linux), the drive letter (Windows); '' for other paths. The same rule
    as chimera3d/config.py drive_root, which a Head can't import."""
    p = os.path.abspath(os.path.expanduser(path))
    if os.name == "nt":
        drive = os.path.splitdrive(p)[0]
        return drive + "\\" if drive else ""
    parts = p.split(os.sep)
    if len(parts) > 2 and parts[1] == "Volumes" and sys.platform == "darwin":
        return os.sep.join(parts[:3])
    if len(parts) > 3 and parts[1] == "media":
        return os.sep.join(parts[:4])
    if len(parts) > 4 and parts[1] == "run" and parts[2] == "media":
        return os.sep.join(parts[:5])
    if len(parts) > 2 and parts[1] == "mnt":
        return os.sep.join(parts[:3])
    return ""


def _drive_missing(path):
    """The drive's mount point when the drive a path is on isn't connected, else '' (chimera3d/config.py
    drive_missing: /Volumes/Macintosh HD is a link to /; a leftover folder in /Volumes that is no mount counts as
    not connected)."""
    root = _drive_root(path)
    if not root:
        return ""
    if os.name == "nt" or os.path.islink(root):
        return "" if os.path.isdir(root) else root
    if not os.path.isdir(root) or (sys.platform == "darwin" and not os.path.ismount(root)):
        return root
    return ""


def _drive_hint(path):
    """' (is the drive X plugged in?)' when path is on a drive that isn't connected, else ''. A folder missing
    from a drive that is plugged in was deleted or moved: the caller says how to make it again."""
    gone = _drive_missing(path)
    return " (is the drive %s plugged in?)" % gone if gone else ""


def has_depth_model(models):
    return bool(models) and any(os.path.isfile(os.path.join(models, f)) for f in DEPTH_MODELS)


def own_cache(spec):
    """<data>/plugin-cache/<id> when this Head is installed in <data>/plugins/<id> (the probe gets no
    CHIMERA_CACHE)."""
    here = os.path.dirname(os.path.abspath(sys.argv[0] or "."))
    plugins = os.path.dirname(here)
    if os.path.basename(plugins) != "plugins":
        return ""
    return os.path.join(os.path.dirname(plugins), "plugin-cache", spec["id"])


MODEL_FOLDERS_FILE = "model-folders.txt"
DEFAULT_MODEL_FOLDERS = ["{data}/out", "~/Downloads"]
MAX_NAMED = 200 << 20         # a model named from a folder is read whole: at most 200 MB
SCAN_MAX = 5000               # files looked at in one folder (5 levels deep)
NAME_FILLER = set("""the and for with that this from into make made give your mine some like then also just low poly
please export blender mixxer triangles tris polys faces points splats metres meters tall wide long high deep
decimate scale rotate colour color paint smaller bigger half double file files model models mesh object scene
glb gltf obj ply stl spz splat""".split())


def head_dir():
    return os.path.dirname(os.path.abspath(sys.argv[0] or "."))


def data_dir(home):
    """Chimera3D's data folder from its chimera3d.json, else ~/Chimera3D_data."""
    try:
        with open(os.path.join(home, "chimera3d.json")) as fh:
            d = json.load(fh).get("data_dir")
        if d:
            return os.path.abspath(os.path.expanduser(d))
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    return os.path.join(os.path.expanduser("~"), "Chimera3D_data")


def model_folders(spec, home, check=True, here=None):
    """The folders a chat may name a model from (a chat attaches only pictures): model-folders.txt beside
    run.py, one folder a line ({data} = Chimera3D's data folder, ~ = home); without the file, Chimera3D's
    out folder and Downloads. Only these are opened to the sandbox, read-only."""
    if not spec.get("model_folders"):
        return []
    try:
        with open(os.path.join(here or head_dir(), MODEL_FOLDERS_FILE), encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError:
        lines = list(DEFAULT_MODEL_FOLDERS)
    out = []
    for ln in lines:
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        d = os.path.abspath(os.path.expanduser(ln.replace("{data}", data_dir(home))))
        if d not in out and d.rstrip("/") not in TOO_BROAD and \
                os.path.realpath(d) != os.path.realpath(os.path.expanduser("~")) and (not check or os.path.isdir(d)):
            out.append(d)
    return out


def _model_files(folder, depth=5):
    """Model files under folder (5 levels deep, at most SCAN_MAX entries), hidden ones left out."""
    found, seen = [], 0
    top = folder.rstrip(os.sep).count(os.sep)
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".")] if root.count(os.sep) - top < depth else []
        for f in files:
            seen += 1
            if not f.startswith(".") and f.lower().endswith(MODEL_EXTS):
                found.append(os.path.join(root, f))
        if seen > SCAN_MAX:
            break
    return found


def name_words(words):
    """The words that may name a model file: rock.glb, test_photo__mesh, my-car, rock (3+ letters, not an
    everyday word of a request)."""
    out = []
    for m in re.finditer(r"[\w.@+-]+", words or ""):
        t = m.group(0).strip(".-")
        low = t.lower()
        if len(t) < 3 or low in NAME_FILLER or re.fullmatch(r"[\d.,]+[a-z%]{0,3}", low) or low in out:
            continue
        out.append(t)
    return out


def find_named_model(words, folders):
    """The model file the words name, from the folders, one folder at a time (macOS may ask the person before a
    Head reads Downloads): (path, the word that named it), or (None, [file names seen])."""
    want = name_words(words)
    if not want:
        return None, []
    seen = []
    for folder in folders:
        files = _model_files(folder)
        seen += files
        for tok in want:                                # a full name first (rock.glb), then a stem (rock)
            low = tok.lower()
            hits = [f for f in files if os.path.basename(f).lower() == low] or \
                [f for f in files if os.path.splitext(os.path.basename(f))[0].lower() == low]
            if hits:
                return max(hits, key=lambda f: os.path.getmtime(f)), tok
    return None, [os.path.basename(f) for f in seen]


def probe(spec, home):
    missing, reads = [], [home, os.path.realpath(home)]
    py = find_python(home)
    if not py:
        missing.append("Chimera3D in %s has no Python of its own (.venv): make it with python3 -m venv .venv and "
                       "install numpy, Pillow%s (or set CHIMERA3D_PYTHON)" % (
                           home, ", onnxruntime" if spec.get("needs_models") else ""))
    else:
        mods = "numpy, PIL" + (", onnxruntime" if spec.get("needs_models") else "")
        try:
            env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
            ok = subprocess.run([py, "-c", "import " + mods], capture_output=True, timeout=60,
                                env=env).returncode == 0
        except Exception:
            ok = False
        if not ok:
            missing.append("%s can't import %s: install them into Chimera3D's .venv" % (py, mods))
        reads += [os.path.dirname(os.path.dirname(os.path.abspath(py)))] + link_dirs(py)
    models = models_dir(home)
    if models:
        reads.append(models)
    reads += model_folders(spec, home)               # named models (model-folders.txt), read-only
    if spec.get("needs_models") and not has_depth_model(models):
        want = os.environ.get("CHIMERA3D_MODELS") or configured_models(home)     # the folder that was asked for
        if want and not os.path.isdir(want):
            missing.append("the depth models folder %s isn't there%s" % (want, _drive_hint(want) or (
                ": run %s/c3d models fetch da3 once (105 MB), or set CHIMERA3D_MODELS" % home)))
        else:
            missing.append("no depth model in %s: run %s/c3d models fetch da3 once (105 MB), or set CHIMERA3D_MODELS"
                           % (models or "~/Chimera3D_data/models", home))
    cache = own_cache(spec)
    if cache and os.path.islink(cache) and not os.path.isdir(cache):
        target = os.path.join(os.path.dirname(cache), os.readlink(cache))
        hint = _drive_hint(target) or (": make it again with %s --cache-on \"%s\" (it keeps the link)" % (
            os.path.join(home, "heads", "install.sh"), os.path.dirname(target)))
        missing.append("this Head's cache links to %s, which isn't there%s" % (target, hint))
    keep = []
    for r in reads:
        if r and os.path.isabs(r) and os.path.isdir(r) and r.rstrip("/") not in TOO_BROAD and \
                os.path.realpath(r) != os.path.realpath(os.path.expanduser("~")) and r not in keep:
            keep.append(r)
    caps = list(spec.get("caps") or []) if not missing else []
    if not missing and spec.get("needs_models") and has_depth_model(models):
        caps.append("depth-model")
    return {"have": not missing, "caps": caps, "missing": missing, "sandbox": {"read": keep}}


# ----------------------------------------------------------------------------------------------
# the attached file
# ----------------------------------------------------------------------------------------------

def safe_stem(name, fallback):
    """A file-safe name for the results: 'My Photo (1).png' -> My_Photo_1. A Head's own kind suffix is
    dropped, so splat-gen's cat__mesh.glb edited here comes back as cat__mesh.glb, not cat__mesh__mesh.glb."""
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(os.path.basename(name or ""))[0]).strip("_-")
    s = re.sub(r"__(?:mesh|points|splats?|photo)$", "", s)[:48].strip("_-")
    if s.upper().startswith(("MX_", "L_", "CAM_", "FX_", "AUDIO_CTRL")):
        s = "c3d_" + s
    return s or fallback


def picture_ext(data):
    for sig, ext in PICTURES:
        if data.startswith(sig) and (ext != ".webp" or data[8:12] == b"WEBP"):
            return ext
    return ""


def model_ext(name, data):
    """The model's extension from its first bytes (the name decides only where bytes can't: OBJ, .splat).
    "" when it isn't a model."""
    if picture_ext(data):
        return ""
    head = data[:4096]
    if head[:4] == b"glTF":
        return ".glb"
    if head[:4] == b"ply\n" or head[:5] == b"ply\r\n":
        return ".ply"
    if head[:2] == b"\x1f\x8b":
        return ".spz"
    if head.lstrip()[:1] == b"{" and b'"asset"' in head:
        return ".gltf"
    if head.lstrip()[:6] == b"solid ":
        return ".stl"
    if len(data) > 84 and len(data) == 84 + 50 * int.from_bytes(data[80:84], "little"):
        return ".stl"
    if re.search(rb"(?m)^v\s+-?[\d.]", head):
        return ".obj"
    ext = os.path.splitext(name or "")[1].lower()
    if ext == ".obj" and re.search(rb"(?m)^(?:#|o |g |mtllib |v )", head):
        return ".obj"
    if ext == ".splat" and len(data) % 32 == 0 and len(data) >= 32:
        return ".splat"
    return ""


def attachment(req):
    att = req.get("image") or req.get("file") or req.get("model") or {}
    return att if isinstance(att, dict) and att.get("data_base64") else None


# ----------------------------------------------------------------------------------------------
# running Chimera3D
# ----------------------------------------------------------------------------------------------

def dq(s):
    """Double-quoted for a c3d script: straight double quotes inside become curly ones (ask reads them
    back as quotes), so ';' inside never splits the line."""
    return '"' + str(s).replace("\\", "/").replace('"', "”").replace("\n", " ; ") + '"'


def jq(obj):
    """JSON in single quotes for a c3d script (single quotes inside are \\u0027)."""
    return "'" + json.dumps(obj).replace("'", "\\u0027") + "'"


class Beat(threading.Thread):
    """A progress line whenever Chimera3D has been quiet for a while (Chimera wants one every 20 s)."""

    def __init__(self, what, typical):
        threading.Thread.__init__(self, daemon=True)
        self.what, self.typical, self.t0 = what, max(1.0, typical), time.time()
        self.stop_ = threading.Event()
        self.fraction = 0.1

    def run(self):
        while not self.stop_.wait(2.0):
            if time.time() - _last[0] >= 8.0:
                el = time.time() - self.t0
                self.fraction = max(self.fraction, 0.1 + 0.8 * min(1.0, el / self.typical))
                progress(self.fraction, "%s... %ds" % (self.what, el))

    def stop(self):
        self.stop_.set()


def run_c3d(py, home, script, scene, work, cache, models, what, typical):
    """Runs `python -m chimera3d do <script> --scene <scene> --json` and returns (answer, code, log)."""
    env = dict(os.environ)
    env.update(PYTHONPATH=home, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               CHIMERA3D_DATA=os.path.join(cache, "data"), C3D_PROGRESS="1")
    if models:
        env["CHIMERA3D_MODELS"] = models
    cmd = [py, "-m", "chimera3d", "do", script, "--scene", scene, "--json"]
    log = collections.deque(maxlen=400)
    beat = Beat(what, typical)
    beat.start()
    proc = subprocess.Popen(cmd, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    _child[0] = proc

    def read_err():
        for raw in iter(proc.stderr.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            if line.startswith("c3d-progress "):
                try:
                    ev = json.loads(line[13:])
                    beat.fraction = max(beat.fraction, 0.1 + 0.8 * float(ev.get("fraction", 0)))
                    progress(beat.fraction, ev.get("message", ""))
                    continue
                except (ValueError, TypeError):
                    pass
            log.append(line[:2000])
    t = threading.Thread(target=read_err, daemon=True)
    t.start()
    out = proc.stdout.read().decode("utf-8", "replace")
    code = proc.wait()
    t.join(5)
    beat.stop()
    _child[0] = None
    try:
        with open(os.path.join(cache, "last-job.log"), "w") as fh:
            fh.write("$ %s\n--- stdout\n%s\n--- stderr\n%s\n" % (" ".join(cmd), out[-200000:], "\n".join(log)))
    except OSError:
        pass
    ans = None
    for ln in reversed(out.splitlines()):
        if ln.strip().startswith("{"):
            try:
                ans = json.loads(ln)
                break
            except ValueError:
                continue
    return ans, code, "\n".join(log)


def collect(steps, roots, out_dir, allowed):
    """Copies the files the steps wrote (inside one of the roots: the run's work folder or the Head's
    cache) into Chimera's output folder. Returns (files, total bytes, error or None)."""
    files, total, seen = [], 0, set()
    paths = []
    for s in steps:
        for p in s.get("files") or []:
            p = str(p)
            if p not in paths:
                paths.append(p)
        for sub in (s.get("data") or {}).get("steps") or []:
            for p in sub.get("files") or []:
                if str(p) not in paths:
                    paths.append(str(p))
    roots = [os.path.realpath(r) + os.sep for r in roots]
    for p in paths:
        rp = os.path.realpath(p)
        if not os.path.isfile(rp) or not rp.lower().endswith(allowed) or not rp.startswith(tuple(roots)):
            continue
        name = os.path.basename(rp)
        if name in seen:
            continue
        size = os.path.getsize(rp)
        if size > MAX_FILE:
            return files, total, "%s came out %.1f MB, more than Chimera carries (32 MB a file)" % (
                name, size / 1048576.0)
        if total + size > MAX_ALL:
            return files, total, "the files come to more than Chimera carries in one reply (64 MB)"
        shutil.copyfile(rp, os.path.join(out_dir, name))
        _own.append(rp)                                 # copied: the cache's copy goes after the run
        files.append({"path": name})
        seen.add(name)
        total += size
    return files, total, None


STALE_S = 2 * 3600            # longer than any run may take (timeout_s is at most 1800)
_own = []                      # files this run wrote into the Head's cache


def prune(cache, own=None):
    """Chimera3D's out/renders/scratch folders inside the Head's cache hold what a run writes there: this
    run's own files go now, anything older than two hours (a run that was stopped) goes too. Chimera may run
    this Head twice at once, so the other run's fresh files stay."""
    for p in own if own is not None else _own:
        try:
            os.remove(p)
        except OSError:
            pass
    old = time.time() - STALE_S
    for sub in ("out", "renders", "scratch"):
        d = os.path.join(cache, "data", sub)
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for n in names:
            p = os.path.join(d, n)
            try:
                if os.lstat(p).st_mtime >= old:
                    continue
                if os.path.isdir(p) and not os.path.islink(p):
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    os.remove(p)
            except OSError:
                pass


def tidy_sidecars(cache):
    """A cache linked to an exFAT drive gets a macOS '._name' file (1 MB there) beside each file and folder
    written: remove the ones beside what this Head keeps at the top of its cache."""
    for d in (cache, os.path.join(cache, "data")):
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for n in names:
            p = os.path.join(d, n)
            if not n.startswith("._") or n[2:] not in names or os.path.islink(p) or not os.path.isfile(p):
                continue
            try:
                with open(p, "rb") as fh:
                    if fh.read(4) == b"\x00\x05\x16\x07":       # AppleDouble
                        os.remove(p)
            except OSError:
                pass


def _first_lines(steps, names=None):
    """What each command said, first lines only, without the parts the file list says anyway. names: the
    files that come back; a photo's line then leaves out the kinds made but not returned (the photo
    command makes all three when two are asked for). A recipe says its 'done:' line."""
    said = []
    for s in steps:
        sub = (s.get("data") or {}).get("steps")
        msgs = [x.get("message", "") for x in sub] if sub else [s.get("message", "")]
        for m in msgs:
            lines = str(m).strip().splitlines()
            first = lines[0] if lines else ""
            done = [x.strip() for x in lines if x.strip().startswith("done: ")]
            if first.startswith("recipe ") and done:   # 'recipe shrink rock: 3 steps' -> 'done: 462 KB (was 1.3 MB)...'
                first = "%s %s" % (first.split(":")[0], done[-1])
            if not first or first.startswith(("ask ran", "ask would", "opened ", "imported ", "exported ")):
                continue
            if first.startswith("photo "):     # 'photo cat: added cat (mesh 9 verts), cat_points (5 points)'
                first = re.sub(r"added [\w-]+ \(([^)]*)\)", r"\1", first)
                first = re.sub(r", [\w-]+ \(([^)]*)\)", r"; \1", first)
                head, sep, kinds = first.partition(": ")
                if names and sep:
                    back = " ".join(names)
                    keep = [k for k in kinds.split("; ") if not (
                        (k.startswith("mesh") and "__mesh" not in back) or
                        (k.endswith("points") and "__points" not in back) or
                        (k.endswith("splats") and "__splat" not in back))]
                    first = head + sep + "; ".join(keep) if keep else head
            first = re.sub(r";\s*add --draco[^;]*", "", first)
            said.append(first)
    return said


def nice_size(n):
    """A size as Chimera's chat prints it (attach.go humanBytes): 1024 bytes a KB, 1024 KB a MB, KB under 1 MB."""
    for unit, shift in (("GB", 30), ("MB", 20)):
        if n >= 1 << shift:
            t = "%.1f" % (n / float(1 << shift))
            return (t[:-2] if t.endswith(".0") else t) + " " + unit
    if n >= 1 << 10:
        return "%d KB" % ((n + 512) >> 10)
    return "%d bytes" % n


def _cut(text, n):
    """text cut at a word to at most n characters ('...' when cut), never inside a '(...)' left open."""
    text = str(text)
    if len(text) <= n:
        return text
    cut = text[:n - 3].rsplit(" ", 1)[0]
    if cut.count("(") > cut.count(")"):
        cut = cut[:cut.rfind("(")].rstrip(" ,;")
    tail = max(cut.rfind(", "), cut.rfind("; "))
    if tail > 0 and (len(cut) - tail < 14 or re.search(r"\b(?:and|or|with|of|to|in|at|for|the|a)$", cut)):
        cut = cut[:tail]                           # '..., 0' (of '0 cuts'), '...; consistent and': the last whole part
    return cut.rstrip(" ,;:.") + "..."              # exactly three dots, even after a cut item


def not_done(steps):
    """What ask could not do or did not use (data.unknown, data.notes), for the reply: the parts of a request
    that were skipped must be said, not dropped ('add a slingshot camera move' with no camera rule)."""
    unknown, unused, notes = [], [], []
    for s in steps:
        d = s.get("data") or {}
        for u in d.get("unknown") or []:
            if str(u).strip() and str(u).strip() not in unknown:
                unknown.append(str(u).strip())
        for n in d.get("notes") or []:
            n = str(n).strip()
            if n.startswith("did not use: "):
                unused += [w for w in n[13:].split() if w not in unused]
            elif n and not n.startswith("skipped (not understood)") and n not in notes:
                notes.append(n)
    out = ""
    if unknown:
        out += " Not done (not understood): %s" % _period(_cut("; ".join(unknown), 160))
    if unused:
        out += " Words not used: %s" % _period(_cut(" ".join(unused), 80))
    if notes:
        out += " Note: %s" % _period(_cut("; ".join(notes), 200))
    return out


def _period(text):
    """text ending in one '.', but a cut keeps its '...' (the reply must show that something was left out)."""
    text = str(text)
    return text if text.endswith("...") else text.rstrip(".") + "."


def summary(spec, steps, files, out_dir, seconds):
    said = "; ".join(_cut(x, 100 if x.startswith("recipe ") else 72)
                     for x in _first_lines(steps, [f["path"] for f in files]))
    said = _cut(said, 300)
    stem = os.path.commonprefix([f["path"] for f in files]) if len(files) > 1 else ""
    stem = stem[:stem.rfind("__")] if "__" in stem else ""
    sizes = ", ".join("%s %s" % (f["path"] if i == 0 or not stem else f["path"][len(stem):],
                                 nice_size(os.path.getsize(os.path.join(out_dir, f["path"]))))
                      for i, f in enumerate(files[:5]))
    more = " +%d more" % (len(files) - 5) if len(files) > 5 else ""
    tip = ""
    if spec.get("kind") == "photo" and not any(f["path"].endswith("__mesh.glb") for f in files):
        tip = " For Mixxer, ask for the mesh."          # Mixxer's Your Object needs faces, not points
    return "%s: %s Files: %s%s (%ds).%s%s" % (spec["id"], _period(said or "done"), sizes, more, round(seconds), tip,
                                              not_done(steps))


# ----------------------------------------------------------------------------------------------
# one run
# ----------------------------------------------------------------------------------------------

def run(spec, home, req, out_dir):
    """One run: (result, exit code). The work folder never stays in Chimera's output folder."""
    try:
        return _run(spec, home, req, out_dir)
    finally:
        shutil.rmtree(os.path.join(out_dir, ".work"), ignore_errors=True)
        cache = os.environ.get("CHIMERA_CACHE")
        if cache:
            prune(cache)
            tidy_sidecars(cache)


def _chat_words(msg):
    """Chimera3D's error as a chat reply: without the command-line parts ('ask: ', 'Or type a command')."""
    return re.sub(r"^(?:error: )?ask: ", "", str(msg).strip()).replace(" Or type a command (help)", "")


def _run(spec, home, req, out_dir, named=None):
    """named: (bytes, file name, folder) of a model the words named from the model folders (a second try)."""
    t0 = time.time()
    words = re.sub(r"^\s*-+", "", str(req.get("request") or "")).strip()
    options = req.get("options") if isinstance(req.get("options"), dict) else {}
    py = find_python(home)
    if not py:
        return fail("%s can't run on this computer: %s" % (spec["id"], "; ".join(probe(spec, home)["missing"])), 3,
                    True)
    models = models_dir(home)
    if spec.get("needs_models") and not has_depth_model(models):
        return fail("%s can't run on this computer: no depth model (run c3d models fetch da3 on it once)."
                    % spec["id"], 3, True)
    work = os.path.join(out_dir, ".work")
    files_dir = os.path.join(work, "files")
    cache = os.environ.get("CHIMERA_CACHE") or os.path.join(work, "cache")
    for d in (work, files_dir, cache):
        os.makedirs(d, exist_ok=True)

    att = attachment(req) if named is None else {"name": named[1]}
    src, base = None, spec["fallback_name"]
    if att is not None:
        if named is not None:
            data = named[0]
        else:
            try:
                data = base64.b64decode(att["data_base64"], validate=False)
            except Exception:
                return fail("The attached file didn't arrive in one piece. Send it again.", 2)
        if not data:
            return fail("The attached file is empty. Send it again.", 2)
        if spec["kind"] == "photo":
            ext = picture_ext(data)
            if not ext:
                return fail(spec["wrong_input"], 2)
        else:
            if picture_ext(data):
                return fail(spec["wrong_input"], 2)
            ext = model_ext(att.get("name"), data)
            if not ext:
                return fail(spec["wrong_input"], 2)
        base = safe_stem(att.get("name"), spec["fallback_name"])
        src = os.path.join(work, base + ext)
        with open(src, "wb") as fh:
            fh.write(data)
    elif spec["kind"] == "photo":
        return fail(spec["no_input"], 2)

    commands = options.get("commands")
    if isinstance(commands, str):                      # one string of lines is fine too
        commands = [commands]
    commands = commands if isinstance(commands, list) else None
    lines = []
    if commands:
        cmds = [str(c).replace("{input}", dq(src) if src else "").replace("{out}", dq(files_dir))
                for c in commands if str(c).strip()]
        if src and spec["kind"] == "edit" and not any("{input}" in str(c) for c in commands):
            lines.append("open " + dq(src))
        opts = dict(options)
        opts["commands"] = cmds
        lines.append("ask --out %s --opts %s" % (dq(files_dir), jq(opts)))
    else:
        if src and spec["kind"] == "edit":
            lines.append("open " + dq(src))
        if not words and not src and not options:
            return fail(spec["no_words"], 2)
        ask = "ask"
        if words:
            ask += " " + dq(words)
        ask += " --out " + dq(files_dir)
        if src and spec["kind"] == "photo":
            ask += " --image " + dq(src)
        if options:
            ask += " --opts " + jq(options)
        lines.append(ask)
    script = "; ".join(lines)
    progress(0.05, "%s: %s" % (spec["name"], (words or spec.get("idle_words", "working"))[:150]))
    scene = os.path.join(work, (base if src else "scene") + ".c3d")    # ask names files after the scene
    ans, code, log = run_c3d(py, home, script, scene, work, cache, models, spec["working"], spec["typical_s"])
    if not isinstance(ans, dict):
        tail = " ".join((log or "").strip().splitlines()[-3:])[:400]
        return fail("Chimera3D stopped (exit %d) without an answer: %s" % (code, tail or "no output"), 1)
    steps = ans.get("results") or []
    if not ans.get("ok"):
        bad = next((s for s in steps if not s.get("ok")), {})
        msg = str(bad.get("message") or "it failed").replace("error: ", "", 1)
        if "(internal;" in msg:
            return fail("Chimera3D hit a bug on `%s`: %s" % (str(bad.get("command", "?"))[:80], msg[:300]), 1)
        wants = src is None and re.search(r"no (?:object|mesh|points|splats|mesh/points/splats)\b.* in the scene|"
                                          r"nothing to (?:export|make smaller|show)|no objects?\b|file not found|"
                                          r"is no object and no file", msg)
        if wants and named is None and not commands and spec.get("model_folders"):
            folders = model_folders(spec, home)
            path, tok = find_named_model(words, folders)
            if path and os.path.getsize(path) <= MAX_NAMED:
                with open(path, "rb") as fh:
                    blob = fh.read()
                said = re.sub(r"(?i)(?<![\w.@+-])%s(?![\w@+-])" % re.escape(tok), "it", words, count=1)
                shutil.rmtree(files_dir, ignore_errors=True)
                os.makedirs(files_dir, exist_ok=True)
                progress(0.1, "using %s from %s" % (os.path.basename(path), os.path.dirname(path)))
                return _run(spec, home, dict(req, request=said), out_dir,
                            named=(blob, os.path.basename(path), os.path.dirname(path)))
            if path:
                return fail("%s is %.0f MB: more than this Head reads (200 MB). Make it smaller first." % (
                    os.path.basename(path), os.path.getsize(path) / 1048576.0), 2)
            if folders:
                some = sorted(set(tok))[:6]
                hint = (" Or name a model in %s (model-folders.txt beside this Head)%s." % (
                    ", ".join(folders), ", like: " + ", ".join(some) if some else ""))
                return fail(spec["needs_file"] + hint, 2)
        if wants:
            return fail(spec["needs_file"], 2)
        if "is a question, not a 3D edit" in msg:
            return fail("That is a question, not a 3D edit, so %s made nothing. %s" % (spec["id"], spec["no_words"]), 2)
        return fail("Chimera3D couldn't do it: %s" % _chat_words(msg)[:600], 2)
    files, total, err = collect(steps, [work, cache], out_dir, spec["out_exts"])
    if err:
        return fail(err + ": " + spec["too_big"], 2)
    if not files:
        return fail("Chimera3D finished but wrote no file. %s" % spec["no_file"], 1)
    text = summary(spec, steps, files, out_dir, time.time() - t0)
    if named is not None:
        text += " Used %s from %s." % (named[1], named[2])
    progress(1.0, "Done")
    return {"ok": True, "summary": text, "files": files}, 0


def _stop(*_):
    p = _child[0]
    if p is not None:
        try:
            p.terminate()
        except OSError:
            pass
    os._exit(1)


def main(spec, home):
    if sys.argv[1:2] == ["--probe"]:
        print(json.dumps(probe(spec, home)))
        return 0
    signal.signal(signal.SIGTERM, _stop)          # Chimera's Stop: the whole process group gets it
    out_dir = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CHIMERA_OUT", "."))
    os.makedirs(out_dir, exist_ok=True)
    try:
        req = json.loads(sys.stdin.read() or "{}")
    except Exception as e:
        return finish({"ok": False, "error": "The input wasn't JSON (%s)." % e, "retryable": False}, 2)
    if not isinstance(req, dict):
        return finish({"ok": False, "error": "The input must be a JSON object.", "retryable": False}, 2)
    try:
        result, code = run(spec, home, req, out_dir)
    except Exception as e:
        result, code = {"ok": False, "error": "%s: %s" % (type(e).__name__, e), "retryable": False}, 1
    return finish(result, code)

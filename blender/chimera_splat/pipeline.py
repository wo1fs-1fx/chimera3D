"""Photo -> depth -> mesh / points / splats, run off Blender's main thread (no bpy in this module).

Two runners produce the same PhotoResult:

* "blender": the vendored splatgen package with the onnxruntime wheel bundled in the platform build.
* "external": another Python that has onnxruntime (for example Chimera3D's .venv) runs
  ``python -m splatgen photo ...`` on a copy of the vendored package; the files it writes (mesh / points /
  3DGS PLY in the Z-up frame, the cut-out photo PNG and the __c3d.json sidecar) are read back here. Mesh UVs
  are recovered by projecting through the photo camera (every model reports a centred principal point) and
  point radii from the grid neighbours, the way splatgen computes them: radius POINT_RADIUS x the surface
  footprint of a cell, with the depth jumps (silhouettes) found again on the depth before splatgen's relief
  squeeze, so no footprint spans a silhouette.

Both runners make point radii with splatgen.build.POINT_RADIUS (0.75 x the point spacing: no pinholes).
CoreML (opt-in, macOS): in this Blender, macOS keeps CoreML's compile cache in ~/Library/Caches (Blender's
own CFFIXED_USER_HOME is never changed); an external run gets CFFIXED_USER_HOME = a folder of its own under
the models folder, removed when the run ends.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import exif, splat_io
from . import splatgen as sg

PHOTO_MAX_SIDE = 2048
ENV_FAKE = "CHIMERA3D_FAKE_DEPTH"
CLI_NAME = "c3d"
CLI_TIMEOUT = 1800.0


class PipelineError(Exception):
    """Short message for the person: what failed and what to do."""


class Cancelled(Exception):
    pass


# --------------------------------------------------------------------------------------------- job
class Job:
    """A worker thread with progress and a cancel flag. The thread never touches bpy: it gets numpy arrays
    and returns plain data; Blender objects are made on the main thread afterwards."""

    def __init__(self, fn, *args, name: str = "job"):
        self.fn, self.args, self.name = fn, args, name
        self.result = None
        self.error: Optional[BaseException] = None
        self.stage = "starting"
        self.fraction = 0.0
        self.detail = ""
        self.started = time.time()
        self.finished = 0.0                         # time.time() when the work ended (0 while it runs)
        self.cancel_event = threading.Event()
        self.done_event = threading.Event()
        self.proc: Optional[subprocess.Popen] = None
        self.thread = threading.Thread(target=self._run, name=f"chimera_splat_{name}", daemon=True)

    def start(self) -> "Job":
        self.thread.start()
        return self

    def run_here(self) -> "Job":
        """Run in the calling thread (background mode and scripts that wait)."""
        self._run()
        return self

    def _run(self):
        try:
            self.result = self.fn(self, *self.args)
        except BaseException as e:  # noqa: BLE001 - reported on the main thread
            self.error = e
        finally:
            self.finished = time.time()
            self.done_event.set()

    @property
    def done(self) -> bool:
        return self.done_event.is_set()

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def cancel(self):
        self.cancel_event.set()
        p = self.proc
        if p is not None and p.poll() is None:
            try:
                p.terminate()
            except OSError:
                pass

    def check(self):
        if self.cancel_event.is_set():
            raise Cancelled()

    def set(self, stage: str, fraction: float, detail: str = ""):
        self.check()
        self.stage, self.fraction, self.detail = stage, float(fraction), detail

    def elapsed(self) -> float:
        return time.time() - self.started


# --------------------------------------------------------------------------------------------- options + result
@dataclass
class PhotoOptions:
    outputs: Tuple[str, ...] = ("mesh", "points", "splats")
    model: str = "auto"
    detail: str = "normal"
    size: float = 2.0
    depth: object = 1.0                 # a number (1 auto, 0.5 flatter, 2 deeper) or "real"
    keep_background: bool = False
    models_dir: str = ""
    provider: str = "cpu"
    cache_dir: Optional[str] = None
    runner: str = "blender"             # blender | external
    python: str = ""                    # the external Python
    image_path: str = ""                # the photo's file (for the record)
    tmp_root: Optional[str] = None      # where the external runner writes (default: the system temp)
    fov_x: Optional[float] = None       # horizontal field of view hint (degrees) from the photo's EXIF lens
    focal_35mm: Optional[float] = None  # that lens (35 mm equivalent), handed to the external runner as EXIF
    orientation: int = 1                # the EXIF orientation that was applied to the pixels (for the record)


@dataclass
class PhotoResult:
    mesh: Optional[Dict[str, np.ndarray]]       # positions, faces, colors (linear RGBA), uvs
    points: Optional[Dict[str, np.ndarray]]     # positions, colors (linear RGBA), radii
    splats: Optional[Dict[str, np.ndarray]]     # positions, scales (sigmas), rotations (w,x,y,z), colors (sRGB), opacities
    photo: Optional[np.ndarray]                 # (H, W, 4) uint8 cut-out photo, or None when photo_path is set
    photo_path: str
    camera: np.ndarray                          # where the photo camera sits (looks along +Y)
    fov: Tuple[float, float]                    # degrees (x, y)
    model: str
    size: np.ndarray
    removed: float
    relief: Dict[str, float]
    seconds: Dict[str, float]
    runner: str
    notes: List[str] = field(default_factory=list)
    tmp_dir: str = ""

    def cleanup(self):
        if self.tmp_dir and os.path.isdir(self.tmp_dir):
            shutil.rmtree(self.tmp_dir, ignore_errors=True)
        self.tmp_dir = ""


def onnxruntime_status() -> Tuple[bool, str]:
    """(available, version or reason) without importing onnxruntime (cheap; safe in draw code)."""
    import importlib.util
    try:
        spec = importlib.util.find_spec("onnxruntime")
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        return False, "not installed"
    try:
        from importlib import metadata
        return True, metadata.version("onnxruntime")
    except Exception:  # noqa: BLE001
        return True, "installed"


def check_onnxruntime() -> str:
    """Import onnxruntime once (main thread) -> version; PipelineError with what to do when it fails."""
    try:
        import onnxruntime as ort  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001 - ImportError, or a broken native library
        raise PipelineError(missing_runtime_message(str(e).splitlines()[0][:120] if str(e) else ""))
    return getattr(ort, "__version__", "?")


def missing_runtime_message(why: str = "") -> str:
    plat = {"darwin": "macos-arm64", "win32": "windows-x64"}.get(sys.platform, "linux-x64")
    extra = f" ({why})" if why else ""
    return (f"onnxruntime is not available in this Blender{extra}. install the Chimera Splat build for your "
            f"platform (chimera_splat-*-{plat.replace('-', '_')}.zip bundles it), or set Chimera3D's Python in "
            "the add-on preferences (External Python) to run the depth model there")


# --------------------------------------------------------------------------------------------- in Blender
def _reduce(rgba) -> np.ndarray:
    raw = np.asarray(rgba)
    if raw.ndim in (2, 3) and max(raw.shape[:2]) > PHOTO_MAX_SIDE:
        raw = sg.geometry.reduce_image(raw, PHOTO_MAX_SIDE)
    return raw


def _from_generated(gen, runner: str) -> PhotoResult:
    m, p, s = gen.mesh, gen.points, gen.splats
    mesh = None if m is None or not len(m.faces) else \
        {"positions": m.positions, "faces": m.faces, "colors": m.colors, "uvs": m.uvs}
    pts = None if p is None or not p.n else {"positions": p.positions, "colors": p.colors, "radii": p.radii}
    spl = None if s is None or not s.n else \
        {"positions": s.positions, "scales": s.scales, "rotations": s.rotations, "colors": s.colors,
         "opacities": s.opacities}
    return PhotoResult(mesh=mesh, points=pts, splats=spl, photo=gen.photo, photo_path="",
                       camera=np.asarray(gen.camera, np.float64), fov=tuple(float(v) for v in gen.fov),
                       model=str(gen.depth.model), size=np.asarray(gen.size, np.float64),
                       removed=float(gen.removed), relief=dict(gen.relief), seconds=dict(gen.seconds), runner=runner)


def run_in_blender(job: Job, rgba, o: PhotoOptions) -> PhotoResult:
    raw = _reduce(rgba)
    job.set("depth", 0.1, f"depth model ({o.model})")
    t0 = time.time()
    try:
        # (CoreML prints file-system noise to the process's stdout while it compiles: hidden)
        with sg.depth.quiet_stdout(o.provider == "coreml" and sys.platform == "darwin"):
            res = sg.estimate(raw, model=o.model, detail=o.detail, models_dir=o.models_dir or None,
                              provider=o.provider, fov_x=o.fov_x, cache_dir=o.cache_dir)
        job.set("build", 0.7, "building geometry")
        gen = sg.generate(raw, list(o.outputs), model=o.model, detail=o.detail, size=o.size, depth=o.depth,
                          keep_background=o.keep_background, models_dir=o.models_dir or None, provider=o.provider,
                          fov_x=o.fov_x, result=res, point_radius=sg.build.POINT_RADIUS)
    except sg.SplatgenError as e:
        raise PipelineError(str(e))
    job.check()
    out = _from_generated(gen, "blender")
    out.seconds["total"] = round(time.time() - t0, 3)
    return out


# --------------------------------------------------------------------------------------------- external Python
def external_python_problem(python: str) -> str:
    """'' when the path looks like a runnable Python, else what is wrong (for the panel and errors)."""
    p = (python or "").strip()
    if not p:
        return "no external Python set (add-on preferences)"
    p = os.path.abspath(os.path.expanduser(p))
    if os.path.isdir(p):
        for cand in (os.path.join(p, ".venv", "bin", "python"), os.path.join(p, "bin", "python"),
                     os.path.join(p, ".venv", "Scripts", "python.exe"), os.path.join(p, "python.exe")):
            if os.path.isfile(cand):
                return ""
        return f"{p} is a folder without a Python inside; choose the python file (e.g. Chimera3D/.venv/bin/python)"
    if not os.path.isfile(p):
        return f"no file at {p}"
    if not os.access(p, os.X_OK) and not p.lower().endswith(".exe"):
        return f"{p} is not executable"
    return ""


def resolve_python(python: str) -> str:
    p = os.path.abspath(os.path.expanduser((python or "").strip()))
    if os.path.isdir(p):
        for cand in (os.path.join(p, ".venv", "bin", "python"), os.path.join(p, "bin", "python"),
                     os.path.join(p, ".venv", "Scripts", "python.exe"), os.path.join(p, "python.exe")):
            if os.path.isfile(cand):
                return cand
    return p


def _clean_env(pythonpath: str) -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONEXECUTABLE", "PYTHONSAFEPATH",
                        "__PYVENV_LAUNCHER__", "VIRTUAL_ENV")}
    env["PYTHONPATH"] = pythonpath
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _cli_error(stderr: str, stdout: str, code: int) -> str:
    lines = [ln.strip() for ln in (stderr or "").splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.lower().startswith("error:"):
            msg = ln[6:].strip()
            if "onnxruntime is not installed" in msg:
                return "the external Python has no onnxruntime: install it there (pip install onnxruntime)"
            if "Pillow is not installed" in msg:
                return "the external Python has no Pillow: install it there (pip install pillow)"
            return msg.replace("python -m splatgen fetch", "Fetch model")
    for ln in reversed(lines):
        if "No module named" in ln:
            return f"the external Python cannot run splatgen ({ln.split(':')[-1].strip()}): use Chimera3D's own " \
                   ".venv/bin/python"
    tail = lines[-1] if lines else ((stdout or "").strip().splitlines() or ["no output"])[-1]
    return f"external splatgen failed (exit {code}): {tail[:200]}"


COREML_HOME = ".chimera_splat_coreml"       # in the models folder: CFFIXED_USER_HOME of external CoreML runs


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, ValueError):
        return False
    return True


def _remove_folder(path: str) -> None:
    shutil.rmtree(path, ignore_errors=True)
    sg.models.tidy_sidecar(path)                       # (exFAT: the folder's '._' companion)


def coreml_home(o: PhotoOptions, fallback: str) -> str:
    """A new, empty folder for one external CoreML run's CFFIXED_USER_HOME. macOS puts CoreML's compile cache in
    <home>/Library/Caches/<app>/com.apple.e5rt.e5bundlecache (50-80 MB a process, never used again), so without
    this every external run would leave that much in ~/Library/Caches on the system disk. The folder is
    <models folder>/.chimera_splat_coreml/<Blender pid>_<random> (the data drive on the main Mac), else the same
    under the CoreML cache folder, else inside `fallback` (the run's own temp folder); remove_coreml_home() takes
    it away when the run ends, and folders left by a Blender that has ended go before a new one is made."""
    for base in (o.models_dir, o.cache_dir):
        if not base or not os.path.isdir(base):
            continue
        root = os.path.join(base, COREML_HOME)
        try:
            sg.models.ensure_dir(root)
            for name in os.listdir(root):
                pid = name.split("_", 1)[0]
                if not name.startswith(".") and pid.isdigit() and int(pid) != os.getpid() and not _alive(int(pid)):
                    _remove_folder(os.path.join(root, name))
            home = tempfile.mkdtemp(prefix=f"{os.getpid()}_", dir=root)
        except OSError:
            continue
        sg.models.tidy_sidecar(home)
        return home
    home = os.path.join(fallback, "coreml_home")
    os.makedirs(home, exist_ok=True)
    return home


def remove_coreml_home(home: str) -> None:
    """Remove a run's CFFIXED_USER_HOME, and its parent .chimera_splat_coreml when no other run uses it."""
    if not home:
        return
    _remove_folder(home)
    root = os.path.dirname(home)
    if os.path.basename(root) == COREML_HOME:
        try:
            if not [f for f in os.listdir(root) if not f.startswith("._")]:
                for f in os.listdir(root):                 # (exFAT companions of folders already gone)
                    os.remove(os.path.join(root, f))
                os.rmdir(root)
                sg.models.tidy_sidecar(root)
        except OSError:
            pass


def run_external(job: Job, rgba, o: PhotoOptions) -> PhotoResult:
    problem = external_python_problem(o.python)
    if problem:
        raise PipelineError(problem)
    python = resolve_python(o.python)
    tmp = tempfile.mkdtemp(prefix="chimera_splat_", dir=o.tmp_root or None)
    keep = False
    home = ""
    try:
        pydir = os.path.join(tmp, "pkgs")
        os.makedirs(pydir)
        shutil.copytree(os.path.dirname(sg.__file__), os.path.join(pydir, "splatgen"),
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "._*"))
        src = os.path.join(tmp, "photo.png")              # the pixels Blender decoded, as the in-Blender runner
        img = np.asarray(_reduce(rgba))                    # sees them (same orientation, same colours)
        if img.dtype != np.uint8:
            img = np.clip(np.round(np.nan_to_num(img.astype(np.float32)) * 255.0), 0, 255).astype(np.uint8)
        data = sg.formats.png_bytes(img, 1)
        if o.focal_35mm:                                   # the lens for the CLI's EXIF field-of-view hint
            data = exif.png_with_exif(data, exif.exif_focal_35mm(o.focal_35mm))
        with open(src, "wb") as fh:
            fh.write(data)
        out = os.path.join(tmp, "out")
        cmd = [python, "-m", "splatgen", "photo", src, "--out", out, "--as", ",".join(o.outputs),
               "--model", o.model, "--detail", o.detail, "--size", repr(float(o.size)),
               "--depth", str(o.depth), "--frame", "z-up", "--name", CLI_NAME]
        if o.models_dir:
            cmd += ["--models", o.models_dir]
        if o.keep_background:
            cmd.append("--keep-background")
        if o.provider == "coreml":
            cmd += ["--ep", "coreml"]
        env = _clean_env(pydir)
        if o.provider == "coreml" and sys.platform == "darwin" and not env.get("CFFIXED_USER_HOME"):
            home = coreml_home(o, tmp)                     # CoreML's compile cache: not in ~/Library/Caches
            env["CFFIXED_USER_HOME"] = home
        job.set("depth", 0.1, f"external splatgen ({os.path.basename(python)})")
        t0 = time.time()
        with open(os.path.join(tmp, "stdout.txt"), "w+", encoding="utf-8") as fo, \
                open(os.path.join(tmp, "stderr.txt"), "w+", encoding="utf-8") as fe:
            try:
                job.proc = subprocess.Popen(cmd, stdout=fo, stderr=fe, env=env, cwd=tmp)
            except OSError as e:
                raise PipelineError(f"could not start {python} ({e.strerror or e}). check External Python")
            while job.proc.poll() is None:
                if job.cancelled:
                    job.cancel()
                    try:
                        job.proc.wait(5)
                    except subprocess.TimeoutExpired:
                        job.proc.kill()
                    raise Cancelled()
                if time.time() - t0 > CLI_TIMEOUT:
                    job.proc.kill()
                    raise PipelineError(f"external splatgen took over {CLI_TIMEOUT / 60:.0f} minutes and was stopped")
                job.fraction = min(0.1 + 0.6 * (time.time() - t0) / 20.0, 0.7)
                time.sleep(0.1)
            code = job.proc.returncode
            fo.seek(0)
            fe.seek(0)
            stdout, stderr = fo.read(), fe.read()
        if job.cancelled:                                  # stopped by Esc while the process was ending
            raise Cancelled()
        if code != 0:
            raise PipelineError(_cli_error(stderr, stdout, code))
        job.set("build", 0.8, "reading the results")
        res = read_cli_outputs(out, CLI_NAME, o.outputs)
        res.seconds["total"] = round(time.time() - t0, 3)
        job.check()                                        # (Esc while reading: nobody will clean up after us)
        res.tmp_dir = tmp
        keep = True
        return res
    finally:
        job.proc = None
        remove_coreml_home(home)
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)


def _ply_rgb_linear(v) -> np.ndarray:
    rgb = np.stack([np.asarray(v[c], np.float32) for c in ("red", "green", "blue")], axis=1) / 255.0
    lin = splat_io.srgb_to_linear(rgb)
    return np.concatenate([lin, np.ones((len(lin), 1), np.float32)], axis=1).astype(np.float32)


def project_to_photo(positions, camera, fov_deg, size_wh) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Photo pixel coordinates (u right, v down, from the top-left corner) of Z-up points seen by the photo
    camera at `camera` looking along +Y, plus the depth along +Y. -> (u, v, depth)."""
    W, H = float(size_wh[0]), float(size_wh[1])
    fx = 0.5 * W / math.tan(math.radians(float(fov_deg[0])) / 2.0)
    fy = 0.5 * H / math.tan(math.radians(float(fov_deg[1])) / 2.0)
    c = np.asarray(positions, np.float64) - np.asarray(camera, np.float64)[None]
    z = np.maximum(c[:, 1], 1e-12)
    return fx * c[:, 0] / z + W / 2.0, H / 2.0 - fy * c[:, 2] / z, c[:, 1]


def uvs_from_camera(positions, camera, fov_deg, size_wh) -> np.ndarray:
    u, v, _ = project_to_photo(positions, camera, fov_deg, size_wh)
    return np.stack([u / float(size_wh[0]), 1.0 - v / float(size_wh[1])], axis=1).astype(np.float32)


def _lattice_step(coord) -> float:
    """Grid step (photo pixels) from the cell-centre coordinates of points on a regular grid. A grid cell is at
    least one photo pixel, so coordinates less than a quarter pixel apart are one column (float32 noise: rounding
    them to a fixed number of decimals split a column in two now and then, and those tiny steps pulled the mean
    step, so the grid's focal length, 20% off); the step is the span between neighbouring columns over the number
    of steps it covers (columns without a kept point included)."""
    c = np.sort(np.asarray(coord, np.float64).ravel())
    c = c[np.isfinite(c)]
    if len(c) < 2:
        return 0.0
    starts = np.concatenate([[0], np.flatnonzero(np.diff(c) > 0.25) + 1])
    if len(starts) < 2:
        return 0.0
    centres = np.add.reduceat(c, starts) / np.diff(np.append(starts, len(c)))
    gaps = np.diff(centres)
    unit = float(gaps.min())                                   # neighbouring columns (any real grid has some)
    k = np.maximum(np.round(gaps / unit), 1.0)
    return float(gaps.sum() / k.sum())


def measured_depth(depth, relief: Optional[dict], scale: float = 1.0) -> Optional[np.ndarray]:
    """The depth splatgen found its silhouettes on, from the depth after its relief squeeze, both in the output's
    units: the inverse of splatgen.geometry.compress_depth with z0 = scale x relief['z0'], k = relief['squeeze']
    and m = relief['depth'] (the __c3d.json sidecar; real depth: k = m = 1, unchanged). Log-depth steps, which
    is what splatgen.geometry.link_cuts compares, do not change with the final scale. None when the squeeze
    cannot be undone (a flat card, depth 0)."""
    d = np.asarray(depth, np.float64)
    if not isinstance(relief, dict):
        return d
    try:
        real = bool(relief.get("real", False))
        z0 = float(relief.get("z0", 0.0)) * float(scale)
        k = 1.0 if real else float(relief.get("squeeze", 1.0))
        m = 1.0 if real else float(relief.get("depth", 1.0))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(k) and math.isfinite(m)):
        return None
    if abs(k - 1.0) < 1e-9 and abs(m - 1.0) < 1e-9:
        return d
    if not (math.isfinite(z0) and z0 > 0) or m <= 1e-9 or k <= 1e-9:
        return None
    z = d.copy()
    if abs(m - 1.0) > 1e-9:
        z = z0 + (z - z0) / m
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if k < 1.0 - 1e-9:
            u0 = 1.0 / z0
            u = u0 + (1.0 / np.maximum(z, 1e-30) - u0) / k
            z = np.where(u > 0, 1.0 / np.maximum(u, 1e-30), 1e30)      # (past the squeeze's horizon: very far)
        elif k > 1.0 + 1e-9:
            z = z0 + (z - z0) / k
    return np.clip(np.nan_to_num(z, nan=0.0, posinf=1e30), 0.0, 1e30)


def radii_from_grid(positions, camera, fov_deg, size_wh, relief: Optional[dict] = None, scale: float = 1.0,
                    radius: Optional[float] = None) -> Optional[np.ndarray]:
    """Point radii the way splatgen.build.make_points makes them: `radius` (default splatgen.build.POINT_RADIUS)
    x sqrt of the surface footprint of one grid cell, clamped to 1..4 x the frontal footprint, with the cells
    recovered from the photo projection. Like make_points, the footprint's tangents never reach across a depth
    jump (a silhouette): the jumps are found again with splatgen.geometry.link_cuts on the depth before the
    relief squeeze (measured_depth, from the sidecar's relief and scale), and the links between kept cells
    without a jump (geometry.links_ok) go to geometry.tangents. None when the points do not sit on one regular
    grid."""
    P = np.asarray(positions, np.float64)
    n = len(P)
    if n < 4:
        return None
    u, v, depth = project_to_photo(P, camera, fov_deg, size_wh)
    sx, sy = _lattice_step(u), _lattice_step(v)
    if not (sx > 0 and sy > 0):
        return None
    col = np.round(u / sx - 0.5).astype(np.int64)
    row = np.round(v / sy - 0.5).astype(np.int64)
    col -= col.min()
    row -= row.min()
    gw, gh = int(col.max()) + 1, int(row.max()) + 1
    if gw * gh > 50 * n + 1000:
        return None
    cell = row * gw + col
    if len(np.unique(cell)) != n:                              # two points in one cell: not this grid
        return None
    c = P - np.asarray(camera, np.float64)[None]
    grid = np.zeros((gh, gw, 3), np.float32)
    keep = np.zeros((gh, gw), bool)
    grid[row, col] = np.stack([c[:, 0], -c[:, 2], c[:, 1]], axis=1)    # OpenCV axes: x right, y down, z fwd
    keep[row, col] = True
    W, H = float(size_wh[0]), float(size_wh[1])
    fxg = 0.5 * W / math.tan(math.radians(float(fov_deg[0])) / 2.0) / sx
    fyg = 0.5 * H / math.tan(math.radians(float(fov_deg[1])) / 2.0) / sy
    z = measured_depth(depth, relief, scale)
    if z is not None:                                          # the silhouettes, as splatgen.build.make_grid finds them
        zg = np.zeros((gh, gw), np.float32)
        zg[row, col] = z
        tau = float(sg.build.EDGE_SLOPE) / max(min(fxg, fyg), 1e-9)
        cut_h, cut_v = sg.geometry.link_cuts(zg, keep, tau)
    else:
        cut_h = cut_v = None
    link_h, link_v = sg.geometry.links_ok(keep, cut_h, cut_v)
    tu, tv = sg.geometry.tangents(grid, keep, fxg, fyg, link_h, link_v)
    area = np.linalg.norm(np.cross(tu[row, col], tv[row, col]), axis=1)
    frontal = depth / math.sqrt(fxg * fyg)
    k = float(sg.build.POINT_RADIUS if radius is None else radius)
    return (k * np.sqrt(np.clip(area, frontal ** 2, 16.0 * frontal ** 2))).astype(np.float32)


def read_cli_outputs(folder: str, name: str, outputs) -> PhotoResult:
    """The files `python -m splatgen photo ... --frame z-up --name <name>` wrote -> PhotoResult."""
    jp = os.path.join(folder, f"{name}__c3d.json")
    try:
        with open(jp, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
    except (OSError, ValueError) as e:
        raise PipelineError(f"external splatgen wrote no readable sidecar ({e}). update Chimera3D")
    cam = np.asarray(meta["camera"]["location"], np.float64)
    fov = (float(meta["camera"]["fov_x_deg"]), float(meta["camera"]["fov_y_deg"]))
    wh = tuple(int(v) for v in meta.get("photo_size", (0, 0)))
    notes = []
    mesh = pts = spl = None
    mp = os.path.join(folder, f"{name}__mesh.ply")
    if "mesh" in outputs and os.path.isfile(mp):
        d = sg.formats.read_ply(mp)
        v = d["vertex"]
        pos = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
        faces = np.asarray(d["faces"], np.int64).reshape(-1, 3).astype(np.int32)
        mesh = {"positions": pos, "faces": faces, "colors": _ply_rgb_linear(v),
                "uvs": uvs_from_camera(pos, cam, fov, wh)}
    pp = os.path.join(folder, f"{name}__points.ply")
    if "points" in outputs and os.path.isfile(pp):
        v = sg.formats.read_ply(pp)["vertex"]
        pos = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
        relief = meta.get("relief") if isinstance(meta.get("relief"), dict) else None
        try:
            scale = float(meta.get("scale", 1.0))
        except (TypeError, ValueError):
            scale = 1.0
        radii = radii_from_grid(pos, cam, fov, wh, relief, scale if math.isfinite(scale) and scale > 0 else 1.0)
        if radii is None:
            _, _, depth = project_to_photo(pos, cam, fov, wh)
            fx = 0.5 * wh[0] / math.tan(math.radians(fov[0]) / 2.0)
            step = math.sqrt(wh[0] * wh[1] / max(len(pos), 1))
            radii = (sg.build.POINT_RADIUS * np.maximum(depth, 1e-9) * step / fx).astype(np.float32)
            notes.append("point sizes estimated")
        pts = {"positions": pos, "colors": _ply_rgb_linear(v), "radii": radii}
    sp = os.path.join(folder, f"{name}__splat.ply")
    if "splats" in outputs and os.path.isfile(sp):
        s = splat_io.read_splat_ply(sp, "auto")
        spl = {"positions": s.positions, "scales": s.scales, "rotations": s.rotations, "colors": s.colors,
               "opacities": s.opacities}
    photo_path = os.path.join(folder, f"{name}__photo.png")
    bb = meta.get("bbox") or [[0, 0, 0], [0, 0, 0]]
    size = np.asarray(bb[1], np.float64) - np.asarray(bb[0], np.float64)
    return PhotoResult(mesh=mesh, points=pts, splats=spl, photo=None,
                       photo_path=photo_path if os.path.isfile(photo_path) else "", camera=cam, fov=fov,
                       model=str(meta.get("model", "")), size=size, removed=float(meta.get("removed_background", 0)),
                       relief=dict(meta.get("relief") or {}), seconds=dict(meta.get("seconds") or {}),
                       runner="external", notes=notes)


def run_photo(job: Job, rgba, o: PhotoOptions) -> PhotoResult:
    if o.runner == "external":
        return run_external(job, rgba, o)
    return run_in_blender(job, rgba, o)


# --------------------------------------------------------------------------------------------- fetch
class _Stop(Exception):
    pass


def run_fetch(job: Job, key: str, folder: str) -> dict:
    """splatgen.models.fetch in the worker thread; progress goes to the job; Esc stops it (the part file
    stays, so the next Fetch resumes)."""
    def progress(done, total, label):
        if job.cancelled:
            raise _Stop()
        job.fraction = done / float(max(total, 1))
        job.detail = f"{label}: {done / 1e6:.1f}/{total / 1e6:.1f} MB"

    job.set("fetch", 0.0, f"fetching {key}")
    try:
        return sg.models.fetch(key, folder, progress=progress)
    except _Stop:
        raise Cancelled()
    except sg.SplatgenError as e:
        raise PipelineError(str(e))

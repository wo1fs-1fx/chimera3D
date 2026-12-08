"""Monocular depth for one image, normalised to one result type.

Models (see models.py): DA3-Small (default: depth + intrinsics + confidence), DA2-Small (fallback: relative
disparity, camera guessed), MoGe-2 ViT-S (quality: point map + normals + sky mask). onnxruntime is imported
only when a model actually runs. A host or a test can inject its own backend instead:

    estimate(image, backend=fn)          # fn(rgb (H, W, 3) float sRGB 0..1) -> DepthResult | dict | ndarray
    depth.BACKEND_OVERRIDE = fn          # the same for every call (tests, other hosts)
    env CHIMERA3D_FAKE_DEPTH=sphere|plane  # built-in synthetic depth, for trying the pipeline without weights

Every result is a DepthResult at the image's own resolution, in the OpenCV camera frame
(x right, y down, z forward), with intrinsics in pixels of that resolution.
"""
from __future__ import annotations

import contextlib
import math
import os
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from . import geometry as G
from . import models as M
from .models import ModelMissing, SplatgenError

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
DETAILS = ("draft", "normal", "high")
DEFAULT_FOV_X = 55.0       # DA2 has no camera: ~35 mm equivalent (research section 4.2)
# DA2's disparity has an unknown shift, so its far/near ratio is a guess. Measured against ground truth and
# MoGe (docs/photo-validation.md): pictures with sky are deep (far/near 8-165), pictures without sky are
# shallow (rooms 3.0, a person at a wall 1.4, food from above 1.5). The old fixed 1:8 made flat pictures deep.
DA2_NEAR, DA2_FAR = 1.0, 8.0          # with sky (outdoors)
DA2_FAR_NO_SKY = 2.0                  # without sky: rooms, people, objects, flat pictures
DA2_SKY_MIN = 0.01                    # sky must cover >= 1% of the picture to count
DA3_CONF_MIN = 1.05        # DA3's own base confidence threshold (its GLB export)
SKY_RATIO = 0.005          # DA2 disparity below 0.5% of its 99th percentile = sky (DA2 gives sky exactly 0;
                           # a far wall indoors sat at 3.7%, so the old 5% cut out whole walls)
FAR_RATIO = 0.05           # depth backends without a sky mask: 20x farther than the near part = sky
ENV_FAKE = "CHIMERA3D_FAKE_DEPTH"
ENV_EP = "CHIMERA3D_DEPTH_EP"
MAX_SESSIONS = 2

BACKEND_OVERRIDE: Optional[Callable[[np.ndarray], Any]] = None


@dataclass
class DepthResult:
    depth: np.ndarray                         # (H, W) float32 z along the optical axis; > 0 where valid
    fx: float
    fy: float
    cx: float
    cy: float
    valid: np.ndarray                         # (H, W) bool
    confidence: Optional[np.ndarray] = None   # (H, W) float32, higher = more reliable
    normals: Optional[np.ndarray] = None      # (H, W, 3) unit, OpenCV frame, facing the camera
    sky: Optional[np.ndarray] = None          # (H, W) bool: sky / far background the model is unsure of
    model: str = ""
    metric: bool = False                      # True when the model predicts scale-consistent depth + camera
    net_size: Tuple[int, int] = (0, 0)        # network input (w, h); (0, 0) for injected backends
    seconds: float = 0.0
    info: Dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> Tuple[int, int]:
        return tuple(self.depth.shape)  # type: ignore[return-value]

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    def fov(self) -> Tuple[float, float]:
        h, w = self.depth.shape
        return G.fov_deg(self.fx, self.fy, w, h)

    def resized(self, w: int, h: int) -> "DepthResult":
        """The same result at another resolution (depth from valid pixels only, K scaled)."""
        H, W = self.depth.shape
        if (W, H) == (w, h):
            return self
        sx, sy = w / float(W), h / float(H)
        d, cov = G.masked_resize(self.depth, self.valid, (w, h))
        valid = (cov >= 0.5) & (d > 0)
        conf = None if self.confidence is None else G.resize(self.confidence, (w, h))
        nrm = None
        if self.normals is not None:
            nrm = G.resize(self.normals, (w, h))
            nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-12)
        sky = None if self.sky is None else G.resize_mask(self.sky, (w, h))
        fx, fy, cx, cy = G.scale_intrinsics((self.fx, self.fy, self.cx, self.cy), sx, sy)
        return replace(self, depth=d, valid=valid, confidence=conf, normals=nrm, sky=sky, fx=fx, fy=fy, cx=cx, cy=cy)


# --------------------------------------------------------------------------------------------- helpers
def net_size(w: int, h: int, long_side: int) -> Tuple[int, int]:
    """Network input (w, h): longest side -> long_side, each side to the nearest multiple of 14, ties up
    (Depth Anything 3 'upper_bound_resize')."""
    s = float(long_side) / max(w, h)

    def m14(x):
        return max(14, int(math.floor(x / 14.0 + 0.5)) * 14)
    return m14(w * s), m14(h * s)


def disparity_to_depth(disp, near: float = DA2_NEAR, far: float = DA2_FAR, ref=None,
                       p_lo: float = 1.0, p_hi: float = 99.0) -> np.ndarray:
    """Affine-invariant disparity (larger = nearer) -> plausible depth: normalise by the 1st/99th
    percentiles of the reference pixels, then interpolate in inverse depth between 1/far and 1/near."""
    d = np.asarray(disp, dtype=np.float32)
    fin = np.isfinite(d)
    sel = d[fin & (np.asarray(ref, dtype=bool) if ref is not None else fin)]
    if sel.size == 0:
        sel = d[fin]
    if sel.size == 0:
        return np.full(d.shape, far, np.float32)
    lo, hi = np.percentile(sel, [p_lo, p_hi])
    dn = np.clip((np.where(fin, d, lo) - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    return (1.0 / (dn * (1.0 / near - 1.0 / far) + 1.0 / far)).astype(np.float32)


def _to_net(rgb, w, h, normalize=True) -> np.ndarray:
    x = np.clip(G.resize(rgb, (w, h), "auto-cubic"), 0.0, 1.0)     # exact area: covers the whole photo
    if normalize:
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def _finite_K(K, w, h, fov_x):
    try:
        K = np.asarray(K, dtype=np.float64).reshape(-1, 3, 3)[0]
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        if all(math.isfinite(v) for v in (fx, fy, cx, cy)) and fx > 0 and fy > 0:
            return fx, fy, cx, cy
    except (ValueError, TypeError, IndexError):
        pass
    return G.intrinsics_from_fov(w, h, fov_x or DEFAULT_FOV_X)


def da2_far(sky) -> float:
    """Far/near ratio for relative disparity: DA2_FAR when the picture has sky, else DA2_FAR_NO_SKY."""
    try:
        share = float(np.asarray(sky, dtype=bool).mean()) if sky is not None else 0.0
    except (TypeError, ValueError):
        share = 0.0
    return DA2_FAR if share >= DA2_SKY_MIN else DA2_FAR_NO_SKY


def _sky_from_disparity(disp, valid, ratio: float = SKY_RATIO) -> np.ndarray:
    """Disparity below ratio x its 99th percentile (sky / infinity), in regions that reach the image border
    (a dark patch inside the subject that the model calls far is kept)."""
    v = np.asarray(valid, dtype=bool)
    if v.sum() < 8:
        return np.zeros(disp.shape, bool)
    p99 = float(np.percentile(disp[v], 99))
    if not p99 > 0:
        return np.zeros(disp.shape, bool)
    return G.border_connected(v & (disp < ratio * p99))


def _da3_sky(depth, conf, valid) -> np.ndarray:
    """Low confidence AND farther than the middle of the inverse-depth range AND connected to the image
    border (tested on real photos: removes sky and blurred backdrops; the border rule keeps low-confidence
    patches inside the subject, e.g. a zebra's chest, which the first two tests alone cut out).
    DA3-Small has no sky head: it rates sky and far terrain (hills, dunes, a far lake) both at confidence
    1.00 and gives sky no consistent depth, so far terrain goes with the sky (MoGe and DA2 keep it)."""
    sky = G.far_sky(depth, valid, FAR_RATIO)
    if conf is None or valid.sum() < 8:
        return sky
    inv = np.where(valid, 1.0 / np.where(valid, depth, 1.0), 0.0)
    lo, hi = np.percentile(inv[valid], [2, 98])
    dn = (inv - lo) / max(float(hi - lo), 1e-9)
    return sky | G.border_connected(valid & (conf < DA3_CONF_MIN) & (dn < 0.5))


# --------------------------------------------------------------------------------------------- onnxruntime
_SESSIONS: "OrderedDict[tuple, Any]" = OrderedDict()
_LOCK = threading.Lock()


def _first_line(e: BaseException, n: int) -> str:
    return ((str(e).strip().splitlines() or [type(e).__name__])[0])[:n]


def _ort():
    try:
        import onnxruntime as ort  # noqa: PLC0415 - lazy on purpose (heavy, optional for hosts)
    except ImportError:
        raise SplatgenError("onnxruntime is not installed, so depth models cannot run. "
                            "install it (pip install onnxruntime) or pass a depth backend")
    return ort


def fs_type(path: str) -> str:
    """Filesystem of the volume that holds path on Apple-silicon macOS ('apfs', 'hfs', 'exfat', 'msdos',
    'smbfs', ...); '' anywhere else or when unknown."""
    if sys.platform != "darwin":
        return ""
    try:
        import ctypes  # noqa: PLC0415
        import ctypes.util  # noqa: PLC0415
        import platform  # noqa: PLC0415
        if platform.machine() != "arm64":                    # the struct below is the arm64 (64-bit inode) one
            return ""

        class _StatFS(ctypes.Structure):
            _fields_ = [("f_bsize", ctypes.c_uint32), ("f_iosize", ctypes.c_int32), ("f_blocks", ctypes.c_uint64),
                        ("f_bfree", ctypes.c_uint64), ("f_bavail", ctypes.c_uint64), ("f_files", ctypes.c_uint64),
                        ("f_ffree", ctypes.c_uint64), ("f_fsid", ctypes.c_int32 * 2), ("f_owner", ctypes.c_uint32),
                        ("f_type", ctypes.c_uint32), ("f_flags", ctypes.c_uint32), ("f_fssubtype", ctypes.c_uint32),
                        ("f_fstypename", ctypes.c_char * 16), ("f_mntonname", ctypes.c_char * 1024),
                        ("f_mntfromname", ctypes.c_char * 1024), ("f_flags_ext", ctypes.c_uint32),
                        ("f_reserved", ctypes.c_uint32 * 7)]
        p = os.path.abspath(path)
        while not os.path.exists(p) and os.path.dirname(p) != p:
            p = os.path.dirname(p)
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.dylib", use_errno=True)
        buf = _StatFS()
        if libc.statfs(os.fsencode(p), ctypes.byref(buf)) != 0:
            return ""
        return buf.f_fstypename.decode("ascii", "replace").strip("\x00").lower()
    except Exception:  # noqa: BLE001 - best effort
        return ""


def coreml_cache_ok(path: str) -> bool:
    """ORT's CoreML model cache needs a volume with native extended attributes. On exFAT / FAT / SMB (the
    project SSD is exFAT) macOS adds '._' files, ORT's copy of the compiled model fails ('File exists') and the
    half-written cache breaks every later run, so CoreML then compiles in a temporary folder instead."""
    return fs_type(path) in ("", "apfs", "hfs")


PROVIDER_USED: Dict[str, str] = {}          # model path -> 'cpu', 'coreml' or 'cpu (coreml failed: ...)'


@contextlib.contextmanager
def quiet_stdout(on: bool = True):
    """Hide the process's stdout (file descriptor 1) for the duration. macOS CoreML prints 'getattrlist failed with
    error = 22 @ FileUpdateIdentifier' to fd 1, without a newline, for every cache file on an exFAT volume (the
    project SSD), which glued itself onto the command's result line. Python-level stdout is flushed first."""
    if not on:
        yield
        return
    try:
        sys.stdout.flush()
    except (AttributeError, OSError, ValueError):
        pass
    saved = null = -1
    try:
        saved = os.dup(1)
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 1)
    except OSError:                          # cannot redirect here: run with stdout as it is
        if saved >= 0:
            os.dup2(saved, 1)
            os.close(saved)
        saved = -1
    finally:
        if null >= 0:
            os.close(null)
    if saved < 0:
        yield
        return
    try:
        yield
    finally:
        try:
            _c_flush()                       # the C library buffers that text: send it to /dev/null first
            os.dup2(saved, 1)
        finally:
            os.close(saved)


def _c_flush() -> None:
    try:
        import ctypes  # noqa: PLC0415
        ctypes.CDLL(None).fflush(None)
    except Exception:  # noqa: BLE001 - best effort (no C library handle on this platform)
        pass


def get_session(path: str, dims: Optional[Dict[str, int]] = None, provider: str = "cpu",
                cache_dir: Optional[str] = None, key: str = "", threads: int = 0):
    """Cached onnxruntime session (LRU, MAX_SESSIONS). Symbolic input dims are fixed to the real input
    size (one session per size): lets ORT fold shape ops, and CoreML needs static shapes. CoreML is opt-in;
    when it cannot compile the graph the session runs on the CPU (PROVIDER_USED says so)."""
    dims = dict(dims or {})
    ck = (os.path.abspath(path), os.path.getmtime(path), tuple(sorted(dims.items())), provider, threads)
    with _LOCK:
        s = _SESSIONS.get(ck)
        if s is not None:
            _SESSIONS.move_to_end(ck)
            return s
    ort = _ort()
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    if threads:
        so.intra_op_num_threads = int(threads)
    for name, v in dims.items():
        so.add_free_dimension_override_by_name(name, int(v))
    providers: list = ["CPUExecutionProvider"]
    used = "cpu"
    if provider == "coreml" and "CoreMLExecutionProvider" in ort.get_available_providers():
        opts = {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL",
                "RequireStaticInputShapes": "1" if dims else "0"}
        if cache_dir and coreml_cache_ok(cache_dir):     # one folder per model: ORT never invalidates it
            sub = os.path.join(cache_dir, key or os.path.splitext(os.path.basename(path))[0])
            M.ensure_dir(sub)
            opts["ModelCacheDirectory"] = sub
        providers = [("CoreMLExecutionProvider", opts), "CPUExecutionProvider"]
        used = "coreml"
    try:
        sess = ort.InferenceSession(path, so, providers=providers)
    except Exception as e:  # noqa: BLE001 - ORT raises its own exception types
        sess = None
        if used == "coreml":                             # CoreML could not compile it: the CPU can
            try:
                sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
                used = f"cpu (coreml failed: {_first_line(e, 80)})"
            except Exception:  # noqa: BLE001
                sess = None
        if sess is None:
            hint = f" type: {M.fetch_hint(key)}" if key else ""
            raise SplatgenError(f"could not load {os.path.basename(path)} ({_first_line(e, 160)}). "
                                f"if the file is damaged, delete it and fetch it again.{hint}")
    PROVIDER_USED[os.path.abspath(path)] = used
    with _LOCK:
        _SESSIONS[ck] = sess
        while len(_SESSIONS) > MAX_SESSIONS:
            _SESSIONS.popitem(last=False)
    return sess


def clear_sessions() -> None:
    with _LOCK:
        _SESSIONS.clear()


def _run(sess, feeds: Dict[str, np.ndarray], key: str):
    try:
        names = [o.name for o in sess.get_outputs()]
        outs = sess.run(None, feeds)
    except SplatgenError:
        raise
    except Exception as e:  # noqa: BLE001
        raise SplatgenError(f"depth model {key} failed: {_first_line(e, 200)}")
    return dict(zip(names, outs)), outs


def _input_names(sess, default):
    try:
        return [i.name for i in sess.get_inputs()]
    except Exception:  # noqa: BLE001
        return list(default)


# --------------------------------------------------------------------------------------------- models
def _da3(rgb, spec, path, detail, provider, cache_dir, fov_x) -> DepthResult:
    H, W = rgb.shape[:2]
    w, h = net_size(W, H, spec.net_long_side.get(detail, 504))
    sess = get_session(path, {"batch_size": 1, "num_images": 1, "height": h, "width": w}, provider,
                       cache_dir, spec.key)
    name = _input_names(sess, spec.inputs)[0]
    named, outs = _run(sess, {name: _to_net(rgb, w, h)[None]}, spec.key)
    depth = np.asarray(named.get("predicted_depth", outs[0]), np.float32)
    depth = depth.reshape(depth.shape[-2:])
    dh, dw = depth.shape
    conf = named.get("confidence")
    if conf is not None:
        conf = np.asarray(conf, np.float32)
        conf = conf.reshape(conf.shape[-2:]) if conf.size == depth.size else None
    fx, fy, cx, cy = _finite_K(named.get("intrinsics"), w, h, fov_x)
    fx, fy, cx, cy = G.scale_intrinsics((fx, fy, cx, cy), dw / float(w), dh / float(h))
    valid = np.isfinite(depth) & (depth > 0)
    if conf is not None:
        conf = np.nan_to_num(conf, nan=0.0)
    res = DepthResult(depth=np.where(valid, depth, 0.0).astype(np.float32), fx=fx, fy=fy, cx=cx, cy=cy,
                      valid=valid, confidence=conf, sky=_da3_sky(depth, conf, valid), model=spec.key,
                      metric=True, net_size=(w, h))
    return res.resized(W, H)


def _da2(rgb, spec, path, detail, provider, cache_dir, fov_x) -> DepthResult:
    H, W = rgb.shape[:2]
    w, h = net_size(W, H, spec.net_long_side.get(detail, 518))
    sess = get_session(path, {"batch_size": 1, "height": h, "width": w}, provider, cache_dir, spec.key)
    name = _input_names(sess, spec.inputs)[0]
    named, outs = _run(sess, {name: _to_net(rgb, w, h)}, spec.key)
    disp = np.asarray(named.get("predicted_depth", outs[0]), np.float32)
    disp = disp.reshape(disp.shape[-2:])
    dh, dw = disp.shape
    valid = np.isfinite(disp)
    sky = _sky_from_disparity(disp, valid)
    far = da2_far(sky)
    depth = disparity_to_depth(disp, DA2_NEAR, far, ref=valid & ~sky)
    fx, fy, cx, cy = G.intrinsics_from_fov(dw, dh, fov_x or DEFAULT_FOV_X)
    res = DepthResult(depth=depth, fx=fx, fy=fy, cx=cx, cy=cy, valid=valid, sky=sky, model=spec.key,
                      metric=False, net_size=(w, h), info={"fov_x": fov_x or DEFAULT_FOV_X, "far_near": far})
    return res.resized(W, H)


def normalized_view_plane_uv(w: int, h: int) -> np.ndarray:
    """MoGe utils: uv spanning +-(w/diag, h/diag) at pixel centres."""
    a = w / float(h)
    sx, sy = a / math.sqrt(1 + a * a), 1 / math.sqrt(1 + a * a)
    u = np.linspace(-sx * (w - 1) / w, sx * (w - 1) / w, w, dtype=np.float64)
    v = np.linspace(-sy * (h - 1) / h, sy * (h - 1) / h, h, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)
    return np.stack([uu, vv], -1)


def recover_focal_shift(points, mask=None, focal=None, lr_size: int = 64, iters: int = 30) -> Tuple[float, float]:
    """numpy port (no scipy) of MoGe recover_focal_shift: min over shift of
    || focal * xy / (z + shift) - uv ||^2, focal solved in closed form per shift.
    Returns (focal relative to the half diagonal, shift)."""
    h, w, _ = points.shape
    uv = normalized_view_plane_uv(w, h)
    ys = (np.arange(lr_size) * h / lr_size).astype(int)
    xs = (np.arange(lr_size) * w / lr_size).astype(int)
    p = points[ys][:, xs].reshape(-1, 3).astype(np.float64)
    q = uv[ys][:, xs].reshape(-1, 2)
    m = np.isfinite(p).all(-1)
    if mask is not None:
        m &= np.asarray(mask, dtype=bool)[ys][:, xs].reshape(-1)
    p, q = p[m], q[m]
    if len(p) < 2:
        return (float(focal) if focal is not None else 1.0), 0.0
    xy, z = p[:, :2], p[:, 2]

    def resid(s):
        proj = xy / np.maximum(z + s, 1e-9)[:, None]
        f = focal if focal is not None else (proj * q).sum() / max(float((proj * proj).sum()), 1e-12)
        return (f * proj - q).ravel(), f

    zmin, zrng = float(z.min()), max(float(z.max() - z.min()), 1e-6)
    s_feas = -zmin + 1e-3 * zrng
    cands = [s_feas + zrng * t for t in (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)]
    if zmin > 0:
        cands.append(0.0)
    s = min(cands, key=lambda c: float((resid(c)[0] ** 2).sum()))
    lam = 1e-3
    r, f = resid(s)
    cost = float((r * r).sum())
    for _ in range(iters):
        eps = 1e-4 * max(1.0, abs(s))
        J = (resid(s + eps)[0] - resid(s - eps)[0]) / (2 * eps)
        g, hs = float((J * r).sum()), float((J * J).sum())
        step = -g / (hs * (1 + lam) + 1e-12)
        s_new = s + step
        if zmin + s_new <= 1e-6:
            s_new = s + 0.5 * (1e-6 - zmin - s)
        r_new, f_new = resid(s_new)
        c_new = float((r_new * r_new).sum())
        if c_new < cost:
            s, r, f, cost, lam = s_new, r_new, f_new, c_new, lam * 0.3
            if abs(step) < 1e-7 * max(1.0, abs(s)):
                break
        else:
            lam *= 10
    return float(f), float(s)


def moge_postprocess(points, mask_prob, metric_scale, fov_x_deg=None):
    """MoGe-2 raw outputs (affine point map HxWx3, mask HxW sigmoid, scale) -> depth, (fx, fy, cx, cy) in
    pixels, point map (force projection), valid mask."""
    h, w, _ = points.shape
    a = w / float(h)
    mask = np.asarray(mask_prob) > 0.5
    if fov_x_deg is None:
        focal, shift = recover_focal_shift(points, mask)
    else:
        focal = a / math.sqrt(1 + a * a) / math.tan(math.radians(fov_x_deg) / 2)
        _, shift = recover_focal_shift(points, mask, focal=focal)
    fx = focal / 2 * math.sqrt(1 + a * a) / a * w
    fy = focal / 2 * math.sqrt(1 + a * a) * h
    depth = points[..., 2] + shift
    mask = mask & np.isfinite(depth) & (depth > 0)
    depth = np.where(mask, depth * float(metric_scale), 0.0).astype(np.float32)
    K = (float(fx), float(fy), 0.5 * w, 0.5 * h)
    return depth, K, G.unproject(depth, *K), mask


def _moge(rgb, spec, path, detail, provider, cache_dir, fov_x) -> DepthResult:
    H, W = rgb.shape[:2]
    tokens = int(spec.tokens.get(detail, 1800))
    s = min(1.0, math.sqrt(tokens * 196.0 / (W * H)))       # about MoGe's internal size, never upscale
    w, h = max(56, int(round(W * s))), max(56, int(round(H * s)))
    sess = get_session(path, {"batch_size": 1, "height": h, "width": w}, provider, cache_dir, spec.key)
    names = _input_names(sess, spec.inputs)
    feeds = {names[0]: _to_net(rgb, w, h, normalize=False)}
    if len(names) > 1:
        feeds[names[1]] = np.array(tokens, dtype=np.int64)
    named, outs = _run(sess, feeds, spec.key)
    pts = np.asarray(named.get("points", outs[0]), np.float32).reshape(h, w, 3)
    nrm = np.asarray(named.get("normal", outs[1]), np.float32).reshape(h, w, 3)
    msk = np.asarray(named.get("mask", outs[2]), np.float32).reshape(h, w)
    scl = float(np.asarray(named.get("scale", outs[3])).reshape(-1)[0])
    if not (math.isfinite(scl) and scl > 0):
        scl = 1.0
    depth, K, P, valid = moge_postprocess(pts, msk, scl, fov_x)
    res = DepthResult(depth=depth, fx=K[0], fy=K[1], cx=K[2], cy=K[3], valid=valid,
                      normals=G.orient_normals(nrm, P), sky=~(msk > 0.5), model=spec.key, metric=True,
                      net_size=(w, h), info={"tokens": tokens, "scale": scl})
    return res.resized(W, H)


_RUNNERS = {"da3": _da3, "da2": _da2, "moge": _moge}


# --------------------------------------------------------------------------------------------- synthetic
def synthetic_depth(image, kind: str = "sphere", fov_x: float = DEFAULT_FOV_X) -> DepthResult:
    """Analytic depth for tests and for trying a host without weights: 'sphere' = a ball (radius 0.5,
    centre 2 m away) in front of a wall at 3 m; 'plane' = a wall at 2 m."""
    a = np.asarray(image)
    H, W = a.shape[:2]
    fx, fy, cx, cy = G.intrinsics_from_fov(W, H, fov_x)
    if kind == "plane":
        depth = np.full((H, W), 2.0, np.float32)
    else:
        rx = ((np.arange(W) + 0.5 - cx) / fx)[None, :]
        ry = ((np.arange(H) + 0.5 - cy) / fy)[:, None]
        zc, r, wall = 2.0, 0.5, 3.0
        aa = rx * rx + ry * ry + 1.0
        disc = zc * zc - aa * (zc * zc - r * r)
        t = (zc - np.sqrt(np.maximum(disc, 0.0))) / aa
        depth = np.where(disc > 0, np.minimum(t, wall), wall).astype(np.float32)
    return DepthResult(depth=depth, fx=fx, fy=fy, cx=cx, cy=cy, valid=np.ones((H, W), bool),
                       model=f"synthetic-{kind}", metric=True)


def _env_fake() -> Optional[Callable]:
    v = os.environ.get(ENV_FAKE, "").strip().lower()
    if v in ("", "0", "no", "off", "false"):
        return None
    kind = "plane" if v == "plane" else "sphere"

    def fake(rgb):
        return synthetic_depth(rgb, kind)
    fake.__name__ = f"synthetic-{kind}"
    return fake


def normalise(raw, W: int, H: int, fov_x: Optional[float] = None, name: str = "custom") -> DepthResult:
    """Whatever a backend returned -> DepthResult at (W, H). Accepts a DepthResult, an ndarray of depth,
    or a dict with 'depth' or 'disparity' plus optional 'K' (3x3) or 'fx','fy','cx','cy' or 'fov_x'
    (in pixels of the returned map), 'valid', 'confidence', 'normals', 'sky', 'model'."""
    if isinstance(raw, DepthResult):
        res = raw
    else:
        if raw is None:
            d = {}
        elif isinstance(raw, dict):
            d = dict(raw)
        else:                                                # an ndarray or anything array-like: depth
            try:
                d = {"depth": np.asarray(raw, dtype=np.float32)}
            except (TypeError, ValueError):
                raise SplatgenError(f"the depth backend returned a {type(raw).__name__}; need an HxW depth "
                                    "array, a dict with 'depth' or 'disparity', or a DepthResult")
        if d.get("depth") is None and d.get("disparity") is None:
            raise SplatgenError("the depth backend returned no 'depth' or 'disparity'")
        if d.get("depth") is not None:
            depth = np.asarray(d["depth"], np.float32)
            depth = depth.reshape(depth.shape[-2:]) if depth.ndim > 2 else depth
            valid = np.isfinite(depth) & (depth > 0)
            sky = None
        else:
            disp = np.asarray(d["disparity"], np.float32)
            disp = disp.reshape(disp.shape[-2:]) if disp.ndim > 2 else disp
            valid = np.isfinite(disp)
            sky = _sky_from_disparity(disp, valid)
            depth = disparity_to_depth(disp, DA2_NEAR, da2_far(sky), ref=valid & ~sky)
        h, w = depth.shape
        if d.get("K") is not None:
            fx, fy, cx, cy = _finite_K(d["K"], w, h, fov_x)
        elif d.get("fx") is not None:
            fx = float(d["fx"])
            fy = float(d["fy"]) if d.get("fy") is not None else fx
            cx = float(d["cx"]) if d.get("cx") is not None else w / 2.0
            cy = float(d["cy"]) if d.get("cy") is not None else h / 2.0
        else:
            fx, fy, cx, cy = G.intrinsics_from_fov(w, h, d.get("fov_x") or fov_x or DEFAULT_FOV_X)
        if d.get("valid") is not None:
            valid &= np.asarray(d["valid"], bool).reshape(h, w)
        conf = None if d.get("confidence") is None else np.asarray(d["confidence"], np.float32).reshape(h, w)
        nrm = None if d.get("normals") is None else np.asarray(d["normals"], np.float32).reshape(h, w, 3)
        if d.get("sky") is not None:
            sky = np.asarray(d["sky"], bool).reshape(h, w)
        res = DepthResult(depth=depth, fx=fx, fy=fy, cx=cx, cy=cy, valid=valid, confidence=conf, normals=nrm,
                          sky=sky, model=str(d.get("model") or name), metric=bool(d.get("metric", False)))
    depth = np.asarray(res.depth, np.float32)
    if depth.ndim != 2 or depth.size == 0:
        raise SplatgenError(f"the depth backend returned a {depth.shape} array; need an HxW depth map")
    valid = np.asarray(res.valid, bool) & np.isfinite(depth) & (depth > 0)
    k = (res.fx, res.fy, res.cx, res.cy)
    try:
        ok = all(math.isfinite(float(v)) for v in k) and float(res.fx) > 0 and float(res.fy) > 0
    except (TypeError, ValueError):
        ok = False
    if not ok:                                               # unusable camera (0, NaN, None): assume a lens
        k = G.intrinsics_from_fov(depth.shape[1], depth.shape[0], fov_x or DEFAULT_FOV_X)
    res = replace(res, depth=np.where(valid, depth, 0.0).astype(np.float32), valid=valid,
                  fx=float(k[0]), fy=float(k[1]), cx=float(k[2]), cy=float(k[3]))
    if res.normals is not None:
        res = replace(res, normals=G.orient_normals(res.normals, G.unproject(res.depth, res.fx, res.fy, res.cx, res.cy)))
    return res.resized(W, H)


# --------------------------------------------------------------------------------------------- entry
def choose_model(model: Optional[str] = "auto", models_dir: Optional[str] = None) -> str:
    """'auto' -> the first installed of da3, da2, moge; a name -> that model (ModelMissing if absent)."""
    folder = M.resolve_dir(models_dir)
    if model is None or str(model).strip().lower() in ("", "auto", "default", "best"):
        key = M.first_installed(folder)
        if key is None:
            spec = M.MODELS[M.DEFAULT]
            raise ModelMissing(f"no depth model installed yet. type: {M.fetch_hint(M.DEFAULT)} "
                               f"({spec.size / 1e6:.0f} MB, once; {spec.licence})", key=M.DEFAULT, folder=folder)
        return key
    key = M.resolve_key(model)
    M.model_path(key, folder)
    return key


def estimate(image, model: Optional[str] = "auto", detail: str = "normal", backend: Optional[Callable] = None,
             models_dir: Optional[str] = None, provider: Optional[str] = None, fov_x: Optional[float] = None,
             cache_dir: Optional[str] = None) -> DepthResult:
    """Depth for one image (H, W, 3|4; sRGB uint8 or float 0..1; row 0 = top) at that image's resolution.

    model: auto|da3|da2|moge (or a registry key); detail: draft|normal|high (network input size);
    provider: cpu (default) or coreml (env CHIMERA3D_DEPTH_EP); fov_x: horizontal field of view hint in
    degrees for models without a camera (DA2), e.g. from EXIF; backend: injected depth function."""
    rgba = G.as_rgba01(image)
    rgb = rgba[..., :3]
    H, W = rgb.shape[:2]
    if min(H, W) < 4:
        raise SplatgenError(f"the image is too small ({W}x{H} px). use a photo at least 32 px wide")
    detail = detail if detail in DETAILS else "normal"
    t0 = time.time()
    fn = backend or BACKEND_OVERRIDE or _env_fake()
    if fn is not None:
        res = normalise(fn(rgb), W, H, fov_x, name=getattr(fn, "__name__", "custom"))
    else:
        key = choose_model(model, models_dir)
        spec = M.MODELS[key]
        path = M.model_path(key, models_dir)
        prov = (provider or os.environ.get(ENV_EP) or "cpu").strip().lower()
        with quiet_stdout(prov == "coreml" and sys.platform == "darwin"):
            res = _RUNNERS[spec.kind](rgb, spec, path, detail, prov, cache_dir, fov_x)
        res.info["provider"] = PROVIDER_USED.get(os.path.abspath(path), prov)
    res.seconds = time.time() - t0
    if not res.valid.any():
        raise SplatgenError("the depth model returned no usable depth for this image")
    return res


# --------------------------------------------------------------------------------------------- preview
_RAMP = np.array([[0.00, 0.02, 0.02, 0.06], [0.15, 0.17, 0.06, 0.38], [0.35, 0.47, 0.11, 0.51],
                  [0.55, 0.78, 0.21, 0.38], [0.75, 0.97, 0.50, 0.16], [1.00, 0.99, 0.95, 0.60]], np.float32)


def preview_rgb(res: DepthResult) -> np.ndarray:
    """Coloured depth picture (H, W, 3) uint8: near = bright yellow, far = dark purple, invalid = black.
    Uses inverse depth between its 2nd and 98th percentiles, so near detail is visible."""
    v = res.valid & (res.depth > 0)
    out = np.zeros(res.depth.shape + (3,), np.uint8)
    if not v.any():
        return out
    inv = np.where(v, 1.0 / np.where(v, res.depth, 1.0), 0.0)
    lo, hi = np.percentile(inv[v], [2, 98])
    t = np.clip((inv - lo) / max(float(hi - lo), 1e-9), 0.0, 1.0)
    for c in range(3):
        out[..., c] = np.round(np.interp(t, _RAMP[:, 0], _RAMP[:, c + 1]) * 255).astype(np.uint8)
    out[~v] = 0
    return out

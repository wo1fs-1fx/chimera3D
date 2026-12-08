"""Pure-numpy geometry for single-image depth (no Pillow, no scipy).

Resampling, colour conversion, unprojection, normals, depth edges, background masks, frame conversion,
depth-relief compression and fitting.

Frames:
* camera space is OpenCV: x right, y down, z forward; pixel (u, v) has its centre at (u + 0.5, v + 0.5).
* Chimera3D / Blender space: metres, Z up, the photo camera at the origin looking along +Y, image right = +X,
  image up = +Z. So ``c3d = (x, z, -y)`` (``CV_TO_C3D``, a proper rotation: triangle winding is kept).

Images are (H, W, C) arrays with row 0 at the TOP, sRGB-encoded (uint8, uint16 or float 0..1).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

from .models import SplatgenError

CV_TO_C3D = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
SH_C0 = 0.28209479177387814


# --------------------------------------------------------------------------------------------- colour
def srgb_to_linear(c) -> np.ndarray:
    a = np.asarray(c)
    if a.dtype == np.uint8:                                  # 256-entry table: one gather
        return _SRGB_LUT[a]
    c = np.clip(a.astype(np.float32, copy=False), 0.0, None)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


_SRGB_LUT = srgb_to_linear(np.arange(256, dtype=np.float32) / 255.0)


def linear_to_srgb(c) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float32), 0.0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055).astype(np.float32)


def as_rgba01(image, int_max: Optional[float] = None) -> np.ndarray:
    """Any image array -> (H, W, 4) float32 sRGB 0..1 (alpha 1 when absent). NaN -> 0.
    Writes straight into the output (one full-size buffer, no float copies of the input).
    int_max: full-scale value for integer types other than uint8/uint16 (default: 65535 when the
    image holds values above 255, else 255)."""
    a = np.asarray(image)
    if a.dtype == np.float32 and a.ndim == 3 and a.shape[2] == 4 and a.size and np.isfinite(a).all() \
            and float(a.min()) >= 0.0 and float(a.max()) <= 1.0:
        return a                                             # already in this form: no copy
    if a.ndim == 2:
        a = a[..., None]
    if a.ndim != 3 or a.shape[2] not in (1, 2, 3, 4) or a.shape[0] < 1 or a.shape[1] < 1:
        raise SplatgenError(f"image must be an HxW, HxWx3 or HxWx4 array, not shape {tuple(a.shape)}")
    c = a.shape[2]
    out = np.empty(a.shape[:2] + (4,), np.float32)
    out[..., :3] = a[..., :1] if c in (1, 2) else a[..., :3]     # cast while copying (no temporary)
    out[..., 3] = a[..., -1] if c in (2, 4) else 0.0              # no alpha: set to 1 below
    if a.dtype == np.bool_:
        top = 1.0
    elif a.dtype == np.uint8:
        top = 255.0
    elif a.dtype == np.uint16:
        top = 65535.0
    elif np.issubdtype(a.dtype, np.integer):
        top = float(int_max) if int_max else (65535.0 if (a.size and float(a.max()) > 255.0) else 255.0)
    else:
        top = 0.0                                            # floats: already 0..1
        np.nan_to_num(out, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
    if top and top != 1.0:
        out *= np.float32(1.0 / top)
    if c not in (2, 4):
        out[..., 3] = 1.0
    np.clip(out, 0.0, 1.0, out=out)
    return out


# --------------------------------------------------------------------------------------------- resampling
_AREA_CHUNK = 1 << 22          # elements per float64 work block in _area_axis (~32 MB)


def _area_block(x: np.ndarray, n_out: int) -> np.ndarray:
    """Area resampling of axis 0 of x (any dtype) to n_out -> float32."""
    n_in = x.shape[0]
    if n_in % n_out == 0:                                    # integer factor: a plain block mean
        f = n_in // n_out
        return np.asarray(x, dtype=np.float32).reshape((n_out, f) + x.shape[1:]).mean(axis=1, dtype=np.float32)
    x = np.asarray(x, dtype=np.float64)
    cs = np.empty((n_in + 1,) + x.shape[1:], np.float64)
    cs[0] = 0.0
    np.cumsum(x, axis=0, out=cs[1:])
    step = n_in / float(n_out)
    edges = np.arange(n_out + 1, dtype=np.float64) * step
    i0 = np.floor(edges).astype(np.int64)
    fr = edges - i0
    ic = np.minimum(i0, n_in - 1)
    fr = np.where(i0 >= n_in, 1.0, fr).reshape((-1,) + (1,) * (x.ndim - 1))
    s = cs[ic] + fr * x[ic]
    return ((s[1:] - s[:-1]) / step).astype(np.float32)


def _area_axis(a: np.ndarray, n_out: int, axis: int) -> np.ndarray:
    """Exact box (area) resampling along one axis via cumulative sums (cv2.INTER_AREA semantics).
    Large arrays are processed in slices along another axis, so the float64 work buffers stay small
    (a 48 MP photo no longer needs gigabytes); the result is the same."""
    a = np.asarray(a)
    n_in = a.shape[axis]
    if n_out == n_in:
        return a.astype(np.float32, copy=False)
    x = np.moveaxis(a, axis, 0)                              # a view
    if x.ndim == 1 or x.size <= _AREA_CHUNK:
        return np.moveaxis(_area_block(x, n_out), 0, axis)
    out = np.empty((n_out,) + x.shape[1:], np.float32)
    per = n_in * max(1, int(np.prod(x.shape[2:], dtype=np.int64)))
    band = max(1, _AREA_CHUNK // per)
    for j in range(0, x.shape[1], band):
        out[:, j:j + band] = _area_block(x[:, j:j + band], n_out)
    return np.moveaxis(out, 0, axis)


def _cubic(x, a=-0.5):
    x = np.abs(x)
    return np.where(x <= 1, ((a + 2) * x - (a + 3)) * x * x + 1,
                    np.where(x < 2, (((x - 5) * x + 8) * x - 4) * a, 0.0))


def _axis_matrix(n_in: int, n_out: int, kind: str) -> np.ndarray:
    """(n_out, n_in) resampling weights, pixel-centre aligned, clamp-to-edge, antialiased when shrinking."""
    scale = n_in / float(n_out)
    centres = (np.arange(n_out, dtype=np.float64) + 0.5) * scale
    m = np.zeros((n_out, n_in), np.float64)
    rows = np.arange(n_out)
    if kind == "nearest":
        m[rows, np.clip(np.floor(centres).astype(np.int64), 0, n_in - 1)] = 1.0
        return m.astype(np.float32)
    support = 1.0 if kind == "linear" else 2.0
    aa = max(scale, 1.0)
    half = support * aa
    j0 = np.floor(centres - half).astype(np.int64)
    taps = int(math.ceil(2 * half)) + 2
    idx = j0[:, None] + np.arange(taps)[None, :]
    x = (idx + 0.5 - centres[:, None]) / aa
    w = np.maximum(1.0 - np.abs(x), 0.0) if kind == "linear" else _cubic(x)
    np.add.at(m, (np.repeat(rows, taps), np.clip(idx, 0, n_in - 1).ravel()), w.ravel())
    m /= np.maximum(m.sum(axis=1, keepdims=True), 1e-12)
    return m.astype(np.float32)


def _apply_axis(a: np.ndarray, mat: np.ndarray, axis: int) -> np.ndarray:
    if axis == 0:
        return np.tensordot(mat, a, axes=(1, 0)).astype(np.float32, copy=False)
    out = np.tensordot(a, mat, axes=(1, 1))          # (H, C..., n_out)
    return np.moveaxis(out, -1, 1).astype(np.float32, copy=False)


def resize(a, size_wh: Tuple[int, int], kind: str = "auto") -> np.ndarray:
    """Resample an (H, W) or (H, W, C) array to (w, h). float32 out.

    kind: 'auto' (area when shrinking, linear when growing), 'auto-cubic' (area / cubic), 'area',
    'linear', 'cubic', 'nearest'. Pixel-centre aligned, so K scales exactly by (w/W, h/H)."""
    a = np.asarray(a)
    w, h = int(size_wh[0]), int(size_wh[1])
    if w < 1 or h < 1:
        raise SplatgenError(f"resize target must be at least 1x1, not {w}x{h}")
    out = a if a.dtype.kind in "fiub" else a.astype(np.float32)   # area converts per slice: no full copy
    if out.dtype == np.bool_:
        out = out.view(np.uint8)
    for axis, n_out in ((0, h), (1, w)):
        n_in = out.shape[axis]
        if n_in == n_out:
            continue
        k = kind
        if kind in ("auto", "auto-cubic"):
            k = "area" if n_out < n_in else ("cubic" if kind == "auto-cubic" else "linear")
        if k == "area" and n_out < n_in:
            out = _area_axis(out, n_out, axis)
        else:
            out = _apply_axis(out, _axis_matrix(n_in, n_out, "linear" if k == "area" else k), axis)
    return np.ascontiguousarray(out, dtype=np.float32)


def reduce_image(image, max_side: int = 2048) -> np.ndarray:
    """A picture larger than max_side on its long side -> (h, w, 4) float32 sRGB 0..1 RGBA at most max_side,
    by exact area averaging with premultiplied alpha (transparent pixels do not darken the edges, like
    Pillow's RGBA resize). Works in column bands, so memory stays small for huge inputs. Smaller pictures
    are returned unchanged."""
    a = np.asarray(image)
    if a.ndim not in (2, 3) or not max_side or max(a.shape[:2]) <= int(max_side):
        return a
    H, W = a.shape[:2]
    s = float(max_side) / max(H, W)
    w, h = max(1, min(int(max_side), int(round(W * s)))), max(1, min(int(max_side), int(round(H * s))))
    int_max = None
    if np.issubdtype(a.dtype, np.integer) and a.dtype not in (np.uint8, np.uint16):
        int_max = 65535.0 if (a.size and float(a.max()) > 255.0) else 255.0   # one scale for every band
    tall = np.empty((h, W, 4), np.float32)
    band = max(1, _AREA_CHUNK // max(H * 4, 1))
    for j in range(0, W, band):
        c = as_rgba01(a[:, j:j + band], int_max)
        if np.may_share_memory(c, a):                        # as_rgba01 may return a view: never edit the input
            c = c.copy()
        c[..., :3] *= c[..., 3:4]                            # premultiply
        tall[:, j:j + band] = _area_axis(c, h, 0)
    out = resize(tall, (w, h), "area")
    al = out[..., 3:4]
    out[..., :3] = np.where(al > 1e-6, out[..., :3] / np.maximum(al, 1e-6), 0.0)
    return np.clip(out, 0.0, 1.0)


def block_mean(a, f: int) -> np.ndarray:
    """Mean over f x f blocks (edge-padded to a multiple of f): an exact area reduction by an integer
    factor. Output pixel i covers input pixels [i f, (i + 1) f), so intrinsics scale by 1/f."""
    a = np.asarray(a, dtype=np.float32)
    f = int(f)
    if f <= 1:
        return a
    H, W = a.shape[:2]
    ph, pw = (-H) % f, (-W) % f
    if ph or pw:
        a = np.pad(a, ((0, ph), (0, pw)) + ((0, 0),) * (a.ndim - 2), mode="edge")
    h, w = a.shape[0] // f, a.shape[1] // f
    return a.reshape((h, f, w, f) + a.shape[2:]).mean(axis=(1, 3), dtype=np.float32)


def resize_mask(m, size_wh, thresh: float = 0.5) -> np.ndarray:
    """Boolean mask -> boolean mask at another size (cell is True when >= thresh of it is True)."""
    m = np.asarray(m, dtype=bool)
    if (m.shape[1], m.shape[0]) == tuple(int(s) for s in size_wh):
        return m.copy()
    return resize(m.astype(np.float32), size_wh, "auto") >= thresh


def masked_resize(values, mask, size_wh) -> Tuple[np.ndarray, np.ndarray]:
    """Area-average only the pixels where mask is True. Returns (resized values, coverage 0..1)."""
    mask = np.asarray(mask, dtype=bool)
    v = np.asarray(values, dtype=np.float32)
    m = mask.astype(np.float32)
    mm = m if v.ndim == 2 else m[..., None]
    num = resize(np.where(mm > 0, v, 0.0), size_wh, "auto")
    cov = resize(m, size_wh, "auto")
    den = cov if v.ndim == 2 else cov[..., None]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)
    return out.astype(np.float32), cov


# --------------------------------------------------------------------------------------------- camera
def intrinsics_from_fov(w: int, h: int, fov_x_deg: float = 55.0) -> Tuple[float, float, float, float]:
    fov = min(max(float(fov_x_deg), 5.0), 170.0)
    fx = 0.5 * w / math.tan(math.radians(fov) / 2.0)
    return fx, fx, w / 2.0, h / 2.0


def fov_deg(fx: float, fy: float, w: int, h: int) -> Tuple[float, float]:
    return (math.degrees(2 * math.atan(w / 2.0 / max(fx, 1e-9))), math.degrees(2 * math.atan(h / 2.0 / max(fy, 1e-9))))


def scale_intrinsics(K: Sequence[float], sx: float, sy: float) -> Tuple[float, float, float, float]:
    fx, fy, cx, cy = K
    return fx * sx, fy * sy, cx * sx, cy * sy


def unproject(depth, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """depth (H, W) z along the optical axis -> (H, W, 3) OpenCV points."""
    z = np.asarray(depth, dtype=np.float32)
    h, w = z.shape
    x = ((np.arange(w, dtype=np.float32) + 0.5 - cx) / fx)[None, :] * z
    y = ((np.arange(h, dtype=np.float32) + 0.5 - cy) / fy)[:, None] * z
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def _shift_max(a, fill, op):
    p = np.pad(a, 1, mode="constant", constant_values=fill)
    r = op(op(p[:, :-2], p[:, 1:-1]), p[:, 2:])
    return op(op(r[:-2], r[1:-1]), r[2:])


def depth_edges(depth, rtol: float = 0.04, valid=None) -> np.ndarray:
    """Pixels at depth discontinuities: (max3x3 - min3x3) / depth > rtol over valid pixels
    (utils3d depth_map_edge; MoGe uses rtol 0.04). Invalid pixels are never edges."""
    d = np.asarray(depth, dtype=np.float32)
    ok = np.isfinite(d) & (d > 0)
    if valid is not None:
        ok &= np.asarray(valid, dtype=bool)
    if d.size == 0:
        return np.zeros(d.shape, bool)
    mx = _shift_max(np.where(ok, d, -np.inf), -np.inf, np.maximum)
    mn = _shift_max(np.where(ok, d, np.inf), np.inf, np.minimum)
    with np.errstate(invalid="ignore", over="ignore"):
        e = (mx - mn) > float(rtol) * d
    return e & ok


# --------------------------------------------------------------------------------------------- silhouettes
def link_cuts(depth, keep, tau: float, flank: float = 2.0, hard: float = 4.0) -> Tuple[np.ndarray, np.ndarray]:
    """Depth jumps between 4-neighbours: |log(z_a / z_b)| > tau where both pixels are kept, and (flank > 0)
    either more than flank x the smaller of the steps two links further on either side or more than
    hard x tau and a local peak. Returns (cut_h (h, w-1): pixel (r, c) vs (r, c+1), cut_v (h-1, w): (r, c) vs (r+1, c)).
    With tau = slope / f (f: focal length in pixels of this grid) a link is cut when the surface it would make
    is steeper than `slope` (tan of its angle to the image plane), at any grid resolution. The flank test
    keeps smooth grazing surfaces (a floor far away: every step is large, and so are its neighbours) while a
    silhouette, even one the network blurred over a few pixels, stands out from the steps around it; a step
    over hard x tau (~89 deg) that is also the largest of its neighbours is a silhouette even between two steep
    surfaces (a ball's rim against a floor), while far ground, whose steps grow smoothly, is not."""
    z = np.asarray(depth, dtype=np.float32)
    k = np.asarray(keep, dtype=bool) & np.isfinite(z) & (z > 0)
    lz = np.log(np.where(k, z, 1.0))
    t = float(tau)
    out = []
    for axis in (1, 0):
        both = (k[:, :-1] & k[:, 1:]) if axis == 1 else (k[:-1] & k[1:])
        step = np.where(both, np.abs(np.diff(lz, axis=axis)), 0.0).astype(np.float32)
        cut = both & (step > t)
        if flank > 0 and cut.any():
            pad = [(0, 0), (0, 0)]
            pad[axis] = (2, 2)
            n = step.shape[axis]
            # outside the picture and next to removed pixels (sky, a cut-out's transparent part): unknown, so the
            # other flank decides (far ground meeting the sky is not cut just because the sky has no steps)
            sp = np.pad(np.where(both, step, np.inf), pad, constant_values=np.inf)
            lo = np.take(sp, np.arange(0, n), axis=axis)     # the step two links before
            hi = np.take(sp, np.arange(4, n + 4), axis=axis)  # and two links after
            sp = np.pad(step, pad)                           # for the peak test: nothing outside
            prev = np.take(sp, np.arange(1, n + 1), axis=axis)
            nxt = np.take(sp, np.arange(3, n + 3), axis=axis)
            peak = (step >= 1.5 * prev) & (step >= 1.5 * nxt)   # clearly the largest step around: a far
            # floor's steps only grow and a noisy ramp (ground into hills) has many near-equal ones: no peak
            cut &= (step > float(flank) * np.minimum(lo, hi)) | ((step > float(hard) * t) & peak)
        out.append(cut)
    return out[0], out[1]


def links_ok(keep, cut_h=None, cut_v=None) -> Tuple[np.ndarray, np.ndarray]:
    """Neighbour links that join one surface: both pixels kept and no depth jump between them."""
    k = np.asarray(keep, dtype=bool)
    lh, lv = k[:, :-1] & k[:, 1:], k[:-1] & k[1:]
    if cut_h is not None:
        lh = lh & ~np.asarray(cut_h, dtype=bool)
    if cut_v is not None:
        lv = lv & ~np.asarray(cut_v, dtype=bool)
    return lh, lv


def window_extremes(depth, keep, radius: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Min and max of the kept depths in a (2 radius + 1)^2 window (inf / -inf where none is kept)."""
    z = np.asarray(depth, dtype=np.float32)
    k = np.asarray(keep, dtype=bool) & np.isfinite(z) & (z > 0)
    mn = np.where(k, z, np.inf).astype(np.float32)
    mx = np.where(k, z, -np.inf).astype(np.float32)
    for _ in range(max(int(radius), 1)):
        mn = _shift_max(mn, np.inf, np.minimum)
        mx = _shift_max(mx, -np.inf, np.maximum)
    return mn, mx


def snap_flying(depth, keep, cut_h, cut_v, radius: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """'Flying pixels': the smooth ramp a depth network draws across a silhouette leaves pixels with a jump to a
    nearer AND a jump to a farther neighbour, floating between foreground and background. Each one moves to
    the near or the far side of its window, whichever is closer in log depth, so the silhouette stays sharp
    and nothing hangs in the air between the two. Returns (depth, flying mask)."""
    z = np.asarray(depth, dtype=np.float32)
    k = np.asarray(keep, dtype=bool) & np.isfinite(z) & (z > 0)
    ch, cv = np.asarray(cut_h, dtype=bool), np.asarray(cut_v, dtype=bool)
    nearer = np.zeros(z.shape, bool)                      # has a jump to a nearer neighbour
    farther = np.zeros(z.shape, bool)
    zl, zr = z[:, :-1], z[:, 1:]
    nearer[:, 1:] |= ch & (zl < zr)
    farther[:, 1:] |= ch & (zl > zr)
    nearer[:, :-1] |= ch & (zr < zl)
    farther[:, :-1] |= ch & (zr > zl)
    zu, zd = z[:-1], z[1:]
    nearer[1:] |= cv & (zu < zd)
    farther[1:] |= cv & (zu > zd)
    nearer[:-1] |= cv & (zd < zu)
    farther[:-1] |= cv & (zd > zu)
    fly = k & nearer & farther
    if not fly.any():
        return z.copy(), fly
    mn, mx = window_extremes(z, k & ~fly, radius)          # the two sides, from pixels that are not flying
    ok = fly & np.isfinite(mn) & np.isfinite(mx) & (mx > mn)
    lz = np.log(np.where(k, z, 1.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        lmn, lmx = np.log(np.where(ok, mn, 1.0)), np.log(np.where(ok, mx, 1.0))
    out = z.copy()
    near_side = (lz - lmn) <= (lmx - lz)
    out[ok & near_side] = mn[ok & near_side]
    out[ok & ~near_side] = mx[ok & ~near_side]
    return out, fly


def grow(mask, radius: int = 1) -> np.ndarray:
    """A bool mask grown by `radius` cells (8-neighbour dilation, no wrap at the borders)."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0 or not m.any():
        return m.copy()
    out = m.view(np.uint8)
    for _ in range(max(int(radius), 0)):
        out = _shift_max(out, 0, np.maximum)
    return out.astype(bool)


def far_side(depth, keep, radius: int = 1) -> np.ndarray:
    """The farthest kept depth around each pixel: where an 'edge skirt' puts a foreground silhouette vertex, so
    the background continues under the silhouette instead of leaving a gap (seen from the photo camera)."""
    _, mx = window_extremes(depth, keep, radius)
    z = np.asarray(depth, dtype=np.float32)
    return np.where(np.isfinite(mx), np.maximum(mx, z), z).astype(np.float32)


def _neighbour_ok(m, link_h=None, link_v=None):
    """Per pixel: may it use its up / left / down / right neighbour (kept, and the link not cut)?"""
    h, w = m.shape
    if link_h is None:
        link_h = m[:, :-1] & m[:, 1:]
    if link_v is None:
        link_v = m[:-1] & m[1:]
    lh = np.asarray(link_h, dtype=bool) & m[:, :-1] & m[:, 1:]
    lv = np.asarray(link_v, dtype=bool) & m[:-1] & m[1:]
    up, left, down, right = (np.zeros((h, w), bool) for _ in range(4))
    up[1:], down[:-1] = lv, lv
    left[:, 1:], right[:, :-1] = lh, lh
    return up, left, down, right


def normals_from_points(P, valid=None, link_h=None, link_v=None) -> np.ndarray:
    """Unit normals of an (H, W, 3) OpenCV point map, averaged from the 4 neighbour cross products
    (utils3d point_map_to_normal_map), oriented toward the camera. link_h / link_v (from links_ok) leave out
    neighbours across a depth jump. Pixels without a valid neighbour pair get the camera-facing normal -P/|P|."""
    P = np.asarray(P, dtype=np.float32)
    h, w, _ = P.shape
    m = np.ones((h, w), bool) if valid is None else np.asarray(valid, dtype=bool)
    m = m & np.isfinite(P).all(-1)
    Pz = np.where(m[..., None], P, 0.0).astype(np.float32)
    pad = np.zeros((h + 2, w + 2, 3), np.float32)
    pad[1:-1, 1:-1] = Pz
    c = pad[1:-1, 1:-1]
    up, left = pad[:-2, 1:-1] - c, pad[1:-1, :-2] - c
    down, right = pad[2:, 1:-1] - c, pad[1:-1, 2:] - c
    mu, ml, md, mr = _neighbour_ok(m, link_h, link_v)
    n = np.zeros((h, w, 3), np.float32)
    for a, b, ok in ((up, left, mu & ml), (left, down, ml & md), (down, right, md & mr), (right, up, mr & mu)):
        cr = np.cross(a, b)
        ln = np.linalg.norm(cr, axis=-1, keepdims=True)
        n += np.where((ok & m)[..., None] & (ln > 0), cr / np.maximum(ln, 1e-30), 0.0)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    ray = np.where(np.isfinite(P), P, 0.0)
    rl = np.linalg.norm(ray, axis=-1, keepdims=True)
    toward_cam = np.where(rl > 0, -ray / np.maximum(rl, 1e-30), np.array([0.0, 0.0, -1.0], np.float32))
    n = np.where(ln > 1e-12, n / np.maximum(ln, 1e-30), toward_cam)
    flip = (n * ray).sum(-1) > 0
    n[flip] *= -1.0
    return n.astype(np.float32)


def orient_normals(normals, P) -> np.ndarray:
    """Normalise predicted normals and flip them toward the camera (n . P < 0)."""
    n = np.nan_to_num(np.asarray(normals, dtype=np.float32))
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    P = np.asarray(P, dtype=np.float32)
    rl = np.linalg.norm(P, axis=-1, keepdims=True)
    fallback = np.where(rl > 0, -P / np.maximum(rl, 1e-30), np.array([0.0, 0.0, -1.0], np.float32))
    n = np.where(ln > 1e-6, n / np.maximum(ln, 1e-30), fallback)
    n[(n * P).sum(-1) > 0] *= -1.0
    return n.astype(np.float32)


def tangents(P, keep, fx: float, fy: float, link_h=None, link_v=None) -> Tuple[np.ndarray, np.ndarray]:
    """Footprint of one pixel step along image x (tu) and y (tv) on the surface: central differences
    between kept neighbours, one-sided at borders, next to dropped pixels and across depth jumps (link_h /
    link_v from links_ok), and a frontal pixel (z/fx, z/fy) where a pixel has no usable neighbour on that axis."""
    P = np.asarray(P, dtype=np.float32)
    k = np.asarray(keep, dtype=bool)
    h, w, _ = P.shape
    n_up, n_left, n_down, n_right = _neighbour_ok(k, link_h, link_v)

    def axis_diff(axis):
        lo = np.zeros_like(P)
        hi = np.zeros_like(P)
        if axis == 1:
            lo_ok, hi_ok = n_left, n_right
            lo[:, 1:], hi[:, :-1] = P[:, :-1], P[:, 1:]
        else:
            lo_ok, hi_ok = n_up, n_down
            lo[1:], hi[:-1] = P[:-1], P[1:]
        both = (lo_ok & hi_ok)[..., None]
        t = np.where(both, (hi - lo) * 0.5,
                     np.where(hi_ok[..., None], hi - P, np.where(lo_ok[..., None], P - lo, 0.0)))
        return t.astype(np.float32), (lo_ok | hi_ok)

    tu, ok_u = axis_diff(1)
    tv, ok_v = axis_diff(0)
    z = P[..., 2]
    tu[~ok_u] = 0.0
    tv[~ok_v] = 0.0
    tu[..., 0] = np.where(ok_u, tu[..., 0], z / fx)
    tv[..., 1] = np.where(ok_v, tv[..., 1], z / fy)
    return tu, tv


# --------------------------------------------------------------------------------------------- masks
def components(mask) -> np.ndarray:
    """8-connected components of a bool mask: (h, w) int64 labels (the smallest pixel index of each
    component), -1 outside. Vectorised union-find: min-hooking along edges + pointer jumping."""
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    idx = np.arange(h * w, dtype=np.int64).reshape(h, w)
    pairs = [(m[:, :-1] & m[:, 1:], idx[:, :-1], idx[:, 1:]), (m[:-1] & m[1:], idx[:-1], idx[1:]),
             (m[:-1, :-1] & m[1:, 1:], idx[:-1, :-1], idx[1:, 1:]), (m[:-1, 1:] & m[1:, :-1], idx[:-1, 1:], idx[1:, :-1])]
    a = np.concatenate([p[1][p[0]] for p in pairs])
    b = np.concatenate([p[2][p[0]] for p in pairs])
    parent = np.arange(h * w, dtype=np.int64)
    for _ in range(10_000):
        pa, pb = parent[a], parent[b]
        diff = pa != pb
        if not diff.any():
            break
        a, b, pa, pb = a[diff], b[diff], pa[diff], pb[diff]
        np.minimum.at(parent, np.maximum(pa, pb), np.minimum(pa, pb))
        while True:
            pp = parent[parent]
            if np.array_equal(pp, parent):
                break
            parent = pp
    return np.where(m.ravel(), parent, -1).reshape(h, w)


def border_connected(mask) -> np.ndarray:
    """The parts of a bool mask that touch the image border (8-connected). Background (sky, a backdrop)
    reaches the border; a low-confidence patch inside the subject does not."""
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2 or not m.any():
        return np.zeros(m.shape, bool)
    lab = components(m)
    edge = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    edge = np.unique(edge[edge >= 0])
    if not edge.size:
        return np.zeros(m.shape, bool)
    return m & np.isin(lab, edge)


def drop_islands(mask, min_frac: float = 0.005, min_px: int = 4) -> np.ndarray:
    """mask without the components smaller than max(min_px, min_frac x the mask's pixel count)
    (stray specks and slivers that would float in space and inflate the bounding box)."""
    m = np.asarray(mask, dtype=bool)
    n = int(m.sum())
    if n == 0 or (min_frac <= 0 and min_px <= 1):
        return m.copy()
    lab = components(m)
    roots, inv, counts = np.unique(lab[m], return_inverse=True, return_counts=True)
    small = counts < max(int(min_px), int(math.ceil(min_frac * n)))
    if not small.any():
        return m.copy()
    out = m.copy()
    out[m] = ~small[inv.ravel()]
    if not out.any():                       # never remove everything: keep the largest component
        out[m] = inv.ravel() == int(np.argmax(counts))
    return out


def far_sky(depth, valid, ratio: float = 0.05) -> np.ndarray:
    """Generic sky test for backends without one: inverse depth below `ratio` x its 99th percentile,
    i.e. more than 1/ratio (20x) farther than the near part of the picture."""
    d = np.asarray(depth, dtype=np.float32)
    v = np.asarray(valid, dtype=bool) & np.isfinite(d) & (d > 0)
    if v.sum() < 8:
        return np.zeros(d.shape, bool)
    inv = np.where(v, 1.0 / np.where(v, d, 1.0), 0.0)
    thr = ratio * float(np.percentile(inv[v], 99))
    return v & (inv < thr)


def background_mask(alpha=None, sky=None, remove_sky: bool = True) -> Optional[np.ndarray]:
    """Pixels to drop: transparent (alpha < 0.5) and, when remove_sky, the sky/background hint."""
    out = None
    if alpha is not None:
        out = np.asarray(alpha, dtype=np.float32) < 0.5
    if remove_sky and sky is not None:
        s = np.asarray(sky, dtype=bool)
        out = s.copy() if out is None else (out | s)
    return out


def fill_backdrop(depth, holes, real, factor: float = 1.2) -> Tuple[np.ndarray, float]:
    """Put hole pixels (invalid depth) on a backdrop at `factor` x the far (99th percentile) real depth."""
    d = np.asarray(depth, dtype=np.float32).copy()
    r = np.asarray(real, dtype=bool) & np.isfinite(d) & (d > 0)
    far = float(np.percentile(d[r], 99)) * factor if r.any() else 1.0
    d[np.asarray(holes, dtype=bool) | ~np.isfinite(d) | (d <= 0)] = far
    return d, far


# --------------------------------------------------------------------------------------------- frames
def cv_to_c3d(p) -> np.ndarray:
    """OpenCV camera points (..., 3) -> Chimera3D/Blender (x, z, -y)."""
    p = np.asarray(p)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1).astype(np.float32)


def rotmat_to_quat_wxyz(R) -> np.ndarray:
    """(N, 3, 3) rotations (columns = local axes) -> (N, 4) unit quaternions (w, x, y, z), w >= 0."""
    R = np.asarray(R, dtype=np.float64).reshape(-1, 3, 3)
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    q = np.empty((R.shape[0], 4), np.float64)
    tr = m00 + m11 + m22
    c0 = tr > 0
    c1 = (~c0) & (m00 >= m11) & (m00 >= m22)
    c2 = (~c0) & (~c1) & (m11 >= m22)
    c3 = ~(c0 | c1 | c2)
    s = np.sqrt(np.maximum(tr[c0] + 1.0, 1e-12)) * 2
    q[c0] = np.stack([0.25 * s, (m21 - m12)[c0] / s, (m02 - m20)[c0] / s, (m10 - m01)[c0] / s], -1)
    s = np.sqrt(np.maximum(1.0 + m00[c1] - m11[c1] - m22[c1], 1e-12)) * 2
    q[c1] = np.stack([(m21 - m12)[c1] / s, 0.25 * s, (m01 + m10)[c1] / s, (m02 + m20)[c1] / s], -1)
    s = np.sqrt(np.maximum(1.0 + m11[c2] - m00[c2] - m22[c2], 1e-12)) * 2
    q[c2] = np.stack([(m02 - m20)[c2] / s, (m01 + m10)[c2] / s, 0.25 * s, (m12 + m21)[c2] / s], -1)
    s = np.sqrt(np.maximum(1.0 + m22[c3] - m00[c3] - m11[c3], 1e-12)) * 2
    q[c3] = np.stack([(m10 - m01)[c3] / s, (m02 + m20)[c3] / s, (m12 + m21)[c3] / s, 0.25 * s], -1)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    q[q[:, 0] < 0] *= -1
    return q.astype(np.float32)


def quat_wxyz_to_rotmat(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(-1, 4)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def rotate_quats(q, M) -> np.ndarray:
    """Apply a fixed rotation matrix M to every orientation: R' = M @ R."""
    return rotmat_to_quat_wxyz(np.asarray(M, np.float64)[None] @ quat_wxyz_to_rotmat(q))


# --------------------------------------------------------------------------------------------- relief + fit
def compress_depth(z, z0: float, k: float, m: float = 1.0) -> np.ndarray:
    """Move points along their camera rays, so the photo seen from the camera does not change.

    k <= 1: projective squeeze 1/z' = 1/z0 + k (1/z - 1/z0). Planes stay planes (floors and walls stay
    flat), relief near z0 is kept almost fully and far depth shrinks most (infinity lands at z0 / (1 - k)).
    k > 1: linear z' = z0 + (z - z0) k (deeper than measured). Then m scales the relief behind z0 linearly,
    z'' = z0 + (z' - z0) m: 0.5 halves it in camera space (points also move in x and z along their rays, so after
    the fit to a size the result is about two thirds as deep), 0 = a flat card."""
    z = np.asarray(z, dtype=np.float32)
    k, m, z0 = float(k), float(m), float(z0)
    if abs(k - 1.0) < 1e-9 and abs(m - 1.0) < 1e-9:
        return z
    out = z.astype(np.float64)
    if k < 1.0 - 1e-9:
        u0 = 1.0 / z0
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            u = u0 + max(k, 0.0) * (1.0 / np.maximum(out, 1e-30) - u0)
            out = np.where(u > 0, 1.0 / np.maximum(u, 1e-300), z0 / max(1.0 - max(k, 0.0), 1e-9))
    elif k > 1.0 + 1e-9:
        out = z0 + (out - z0) * k
    if abs(m - 1.0) > 1e-9:
        out = z0 + (out - z0) * max(m, 0.0)
    return np.maximum(out, 0.05 * z0).astype(np.float32)


def _extents(rx, ry, zk, z0, k, m=1.0):
    zz = compress_depth(zk, z0, k, m).astype(np.float64)
    x, zup = rx * zz, -ry * zz
    return float(zz.max() - zz.min()), float(x.max() - x.min()), float(zup.max() - zup.min())


def relief_share(z, keep, z0: float, k: float, m: float = 1.0, max_samples: int = 60000) -> float:
    """Depth extent after compress_depth / before it, over the kept pixels (1 = depth as measured)."""
    z = np.asarray(z, dtype=np.float32)
    v = z[np.asarray(keep, dtype=bool) & np.isfinite(z) & (z > 0)]
    if v.size < 2:
        return 1.0
    if v.size > max_samples:
        v = v[np.linspace(0, v.size - 1, max_samples).astype(np.int64)]
    before = float(v.max() - v.min())
    if before <= 0:
        return 1.0
    c = compress_depth(v, z0, k, m)
    return float(c.max() - c.min()) / before


def solve_relief(z, keep, fx: float, fy: float, cx: float, cy: float, ratio: float = 1.0,
                 max_samples: int = 60000) -> Tuple[float, float]:
    """Largest projective squeeze k <= 1 (compress_depth) so that the depth extent (Chimera3D Y) is at most
    ratio x min(width, height) of the kept geometry, z0 = the 1st percentile of kept depth. Returns (z0, k)."""
    z = np.asarray(z, dtype=np.float32)
    keep = np.asarray(keep, dtype=bool) & np.isfinite(z) & (z > 0)
    vs, us = np.nonzero(keep)
    if len(us) == 0:
        return 1.0, 1.0
    if len(us) > max_samples:
        sel = np.linspace(0, len(us) - 1, max_samples).astype(np.int64)
        vs, us = vs[sel], us[sel]
    zk = z[vs, us].astype(np.float64)
    rx = (us + 0.5 - cx) / fx
    ry = (vs + 0.5 - cy) / fy
    z0 = float(np.percentile(zk, 1)) if len(zk) > 1 else float(zk[0])

    def excess(k):
        d, wd, hd = _extents(rx, ry, zk, z0, k)
        return d - ratio * min(wd, hd)

    if excess(1.0) <= 0:
        return z0, 1.0
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if excess(mid) <= 0:
            lo = mid
        else:
            hi = mid
    return z0, lo


def fit_transform(lo, hi, size: float = 2.0) -> Tuple[float, np.ndarray]:
    """Similarity that centres x/y on the bbox centre, puts the bottom at z = 0 and scales the longest
    side to `size`. Returns (scale, offset): p' = p * scale + offset."""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    ext = float(np.max(hi - lo)) if lo.size else 0.0
    s = float(size) / ext if (math.isfinite(ext) and ext > 1e-30) else 1.0
    c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    return s, -c * s

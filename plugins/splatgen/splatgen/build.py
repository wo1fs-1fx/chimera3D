"""Photo + depth -> point cloud, Gaussian surfel splats, depth mesh, and the photo cut out with alpha.

Pipeline (``generate``): depth once -> background mask (alpha < 0.5, sky / blurred backdrop) -> one working
grid per output (area-averaged colour in linear light, depth from valid pixels only) -> silhouettes: a step
between neighbours steeper than EDGE_SLOPE that stands out from the steps around it is a jump; 'flying' pixels
between a nearer and a farther jump snap to one side; the mesh turns triangles across a jump into edge skirts
(pushed back to the far side) instead of rubber sheets, points and splats keep both sides (docs/
photo-validation.md) -> depth relief squeezed along camera rays, projectively (planes stay flat, near relief is
kept, far depth shrinks most) until depth <= min(width, height); the photo seen from the camera is unchanged ->
geometry in the Chimera3D frame -> one shared similarity: x/y centred, bottom at z = 0, longest side = size.
Mesh, points and splats from one call line up exactly.

Colours: points and mesh vertex colours are LINEAR RGBA; splat colours are sRGB (3DGS convention).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, Optional, Tuple, Union

import numpy as np

from . import depth as D
from . import geometry as G
from .models import SplatgenError

DETAIL = {
    "draft": {"points": 60_000, "splats": 60_000, "mesh": 20_000},
    "normal": {"points": 200_000, "splats": 200_000, "mesh": 65_535},
    "high": {"points": 500_000, "splats": 250_000, "mesh": 65_535},
}
OUTPUTS = ("mesh", "points", "splats")
MAX_SPLATS = 250_000          # keeps a 3DGS PLY under ~17 MB (Chimera carries 32 MB a file)
MIXXER_MAX_VERTS = 65_535     # uint16 indices in Mixxer's GLB profile
EDGE_RTOL = 0.04              # MoGe / utils3d depth_map_edge default; scales EDGE_SLOPE (0.04 -> 10)
EDGE_SLOPE = 15.0             # a neighbour step steeper than this (tan, ~86 deg to the image plane) is a silhouette
EDGES = ("skirt", "drop")     # skirt: silhouettes kept, background continues under them; drop: the old edge cut
MIN_ISLAND = 0.005            # drop disconnected bits < 0.5% of the kept pixels (slivers left by background removal)
MIN_ISLAND_KEEP = 0.001       # with the background kept, only specks go
SPLAT_K = 0.7071              # 1/sqrt(2): WonderWorld surfel scale factor
SPLAT_THICKNESS = 0.1
SPLAT_OPACITY = 0.95
MESH_MAX_STRETCH = 8.0        # triangles longer than 8 pixel footprints next to a silhouette are sheets too
SHEET_RADIUS = 2              # ... within this many grid cells of a cut link (elsewhere: smooth steep ground)
PHOTO_MAX_SIDE = 2048
POINT_RADIUS = 0.75           # point radius / point spacing: round dots cover the grid seen from the photo camera
                              # (a square grid needs >= 1/sqrt(2) = 0.707); 0.6 left a grid of pinholes
POINT_RADIUS_LEGACY = 0.6     # generate()'s default until the Blender extension's external runner, which recomputes
                              # radii with 0.6 (chimera_splat/pipeline.py radii_from_grid), uses POINT_RADIUS too:
                              # its two runners must give the same radii. The c3d photo command passes POINT_RADIUS.


class NothingLeft(SplatgenError):
    pass


@dataclass
class Prepared:
    """Inputs for the builders at a working resolution (at most ~2x the finest grid), with coverage
    weights instead of hard masks so that every grid is one exact area average of the full image."""
    color: np.ndarray            # (h, w, 3) float32 linear (average over opaque pixels)
    depth: np.ndarray            # (h, w) float32 z, average over valid pixels (holes on a backdrop when kept)
    vcov: np.ndarray             # (h, w) float32 share of valid-depth pixels
    dropf: np.ndarray            # (h, w) float32 share of removed background (alpha < 0.5, sky)
    acov: np.ndarray             # (h, w) float32 share of opaque pixels (alpha >= 0.5)
    K: Tuple[float, float, float, float]
    normals: Optional[np.ndarray]
    result: D.DepthResult        # at the full image resolution
    drop: np.ndarray             # (H, W) bool at the full image resolution (for the photo's alpha)
    net_px: float                # working pixels per network pixel
    edge_rtol: float
    has_alpha: bool
    min_island: float = MIN_ISLAND
    px: int = 1                  # image pixels per working pixel (the photo's last < px rows/cols are cut)
    image_size: Tuple[int, int] = (0, 0)   # (W, H) of the photo
    edges: str = "skirt"         # skirt (default) or drop: see make_grid

    @property
    def shape(self) -> Tuple[int, int]:
        return tuple(self.depth.shape)  # type: ignore[return-value]


@dataclass
class Grid:
    w: int
    h: int
    K: Tuple[float, float, float, float]
    depth: np.ndarray            # (h, w) z as measured, flying silhouette pixels snapped to a side
    keep: np.ndarray             # (h, w) bool: valid, not background (edges='drop': not a depth edge either)
    color: np.ndarray            # (h, w, 3) linear
    normals: Optional[np.ndarray]
    step: float                  # image pixels per grid pixel
    cut_h: Optional[np.ndarray] = None   # (h, w-1) depth jump between (r, c) and (r, c+1)
    cut_v: Optional[np.ndarray] = None   # (h-1, w) depth jump between (r, c) and (r+1, c)
    back: Optional[np.ndarray] = None    # (h, w) far-side depth (where edge skirts go)
    tau: float = 0.0                     # log-depth step that counts as a jump at this grid

    def links(self) -> Tuple[np.ndarray, np.ndarray]:
        """Neighbour links on one surface (both kept, no jump), for tangents and normals."""
        return G.links_ok(self.keep, self.cut_h, self.cut_v)


@dataclass
class MeshData:
    positions: np.ndarray        # (N, 3) float32
    faces: np.ndarray            # (F, 3) int32, front faces toward the photo camera (-Y)
    colors: np.ndarray           # (N, 4) float32 linear RGBA
    uvs: np.ndarray              # (N, 2) float32 into the photo, origin bottom-left (Blender/OBJ)
    grid: Tuple[int, int] = (0, 0)

    @property
    def n(self) -> int:
        return int(len(self.positions))


@dataclass
class PointData:
    positions: np.ndarray        # (N, 3) float32
    colors: np.ndarray           # (N, 4) float32 linear RGBA
    radii: np.ndarray            # (N,) float32 world radius (make_points' radius x the point spacing)
    normals: Optional[np.ndarray] = None
    grid: Tuple[int, int] = (0, 0)

    @property
    def n(self) -> int:
        return int(len(self.positions))


@dataclass
class SplatData:
    positions: np.ndarray        # (N, 3) float32
    scales: np.ndarray           # (N, 3) float32 linear sigmas (tangent u, tangent v, normal)
    rotations: np.ndarray        # (N, 4) float32 unit quaternions (w, x, y, z); local z = surface normal
    colors: np.ndarray           # (N, 3) float32 sRGB 0..1
    opacities: np.ndarray        # (N,) float32 0..1
    normals: Optional[np.ndarray] = None
    grid: Tuple[int, int] = (0, 0)

    @property
    def n(self) -> int:
        return int(len(self.positions))


@dataclass
class Generated:
    mesh: Optional[MeshData]
    points: Optional[PointData]
    splats: Optional[SplatData]
    photo: np.ndarray            # (H, W, 4) uint8 sRGB; alpha 0 where the background was removed
    depth: D.DepthResult
    scale: float                 # camera-space units -> metres
    offset: np.ndarray           # final = camera-space (Chimera3D axes) * scale + offset
    camera: np.ndarray           # where the photo camera sits in the final frame (looks along +Y)
    fov: Tuple[float, float]     # degrees (x, y)
    relief: Dict[str, float]
    removed: float               # share of pixels removed as background
    bbox: Tuple[np.ndarray, np.ndarray]
    seconds: Dict[str, float] = field(default_factory=dict)

    @property
    def size(self) -> np.ndarray:
        return self.bbox[1] - self.bbox[0]


# --------------------------------------------------------------------------------------------- preparation
def prepare(image, result: D.DepthResult, keep_background: bool = False, edge_rtol: float = EDGE_RTOL,
            work_px: Optional[int] = None, min_island: float = MIN_ISLAND, edges: str = "skirt") -> Prepared:
    """Masks at the full resolution, then everything area-reduced once to at most work_px pixels.
    edges: 'skirt' (default) keeps both sides of a silhouette and lets the background continue under it;
    'drop' removes depth-edge pixels (the old behaviour: thin gaps around silhouettes)."""
    raw = np.asarray(image)
    if raw.dtype == np.uint8 and raw.ndim == 3 and raw.shape[2] in (3, 4):   # no float copy of the photo
        rgb_in = raw[..., :3]
        alpha8 = raw[..., 3] if raw.shape[2] == 4 else None
        opaque = alpha8 >= 128 if alpha8 is not None else np.ones(raw.shape[:2], bool)
        has_alpha = bool(alpha8 is not None and (alpha8 < 255).any())
    else:
        img = G.as_rgba01(raw)
        rgb_in = img[..., :3]
        opaque = img[..., 3] >= 0.5
        has_alpha = bool((img[..., 3] < 0.999).any())
    H, W = raw.shape[:2]
    if result.shape != (H, W):
        result = result.resized(W, H)
    depth = np.asarray(result.depth, np.float32)
    valid = np.asarray(result.valid, bool) & np.isfinite(depth) & (depth > 0)
    if keep_background:                                      # every pixel is geometry, and counts for colour
        depth, _ = G.fill_backdrop(depth, ~valid, valid)
        valid = np.ones((H, W), bool)
        drop = np.zeros((H, W), bool)
        opaque = valid
        has_alpha = False
    else:
        sky = result.sky if result.sky is not None else G.far_sky(depth, valid)
        drop = ~opaque | np.asarray(sky, bool)               # MoGe's sky is also invalid depth: the photo's
                                                             # alpha and the 'removed' share count it too
    color = G.srgb_to_linear(rgb_in)
    normals = result.normals
    f = int(round(math.sqrt(W * H / float(work_px)))) if work_px and W * H > work_px else 1
    vcov, dropf, acov = valid.astype(np.float32), drop.astype(np.float32), opaque.astype(np.float32)
    depth = np.where(valid, depth, 0.0).astype(np.float32)
    if f > 1:                       # one exact f x f block mean; the last < f rows/cols are cut, K scales by 1/f
        hc, wc = (H // f) * f, (W // f) * f
        depth, vcov, dropf, acov, color = depth[:hc, :wc], vcov[:hc, :wc], dropf[:hc, :wc], acov[:hc, :wc], \
            color[:hc, :wc]
        normals = None if normals is None else normals[:hc, :wc]
        num = G.block_mean(depth * vcov, f)
        vcov = G.block_mean(vcov, f)
        depth = np.where(vcov > 1e-6, num / np.maximum(vcov, 1e-6), 0.0).astype(np.float32)
        dropf = G.block_mean(dropf, f)
        if has_alpha:
            num = G.block_mean(color * acov[..., None], f)
            acov = G.block_mean(acov, f)
            color = np.where(acov[..., None] > 1e-6, num / np.maximum(acov, 1e-6)[..., None], 0.0)
        else:
            color = G.block_mean(color, f)
            acov = np.ones(depth.shape, np.float32)
        if normals is not None:
            normals = G.block_mean(normals, f)
            normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
    K = (result.fx / f, result.fy / f, result.cx / f, result.cy / f)
    net_w = result.net_size[0] if result.net_size else 0
    net_px = W / (float(net_w) * f) if net_w else 1.0 / f          # working pixels per network pixel
    return Prepared(color=color, depth=depth, vcov=vcov, dropf=dropf, acov=acov, K=K, normals=normals,
                    result=result, drop=drop, net_px=max(net_px, 1e-6), edge_rtol=float(edge_rtol),
                    has_alpha=has_alpha, min_island=float(min_island), px=f, image_size=(W, H),
                    edges=edges if edges in EDGES else "skirt")


def grid_size(W: int, H: int, target: int) -> Tuple[int, int]:
    """Largest (w, h) with the image aspect and w * h <= target (never above the image size)."""
    target = max(int(target), 1)
    step = max(1.0, math.sqrt(W * H / float(target)))
    gw, gh = max(1, min(W, int(W / step))), max(1, min(H, int(H / step)))
    while gw * gh > target and max(gw, gh) > 1:
        if gw >= gh:
            gw -= 1
        else:
            gh -= 1
    return gw, gh


def _weighted(values, weights, size_wh):
    """Area average of values weighted by coverage weights -> (average, resampled weights)."""
    w = G.resize(weights, size_wh, "area")
    ww = w if np.ndim(values) == 2 else w[..., None]
    num = G.resize(values * (weights if np.ndim(values) == 2 else weights[..., None]), size_wh, "area")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(ww > 1e-6, num / np.maximum(ww, 1e-6), 0.0)
    return out.astype(np.float32), w


def stride_size(prep: Prepared, stride: float) -> Tuple[int, int]:
    """Grid (w, h) with one sample every `stride` photo pixels (>= 1; never finer than the working grid)."""
    W0, H0 = prep.image_size if prep.image_size[0] else (prep.depth.shape[1], prep.depth.shape[0])
    st = max(float(stride), 1.0)
    return max(1, int(round(W0 / st))), max(1, int(round(H0 / st)))


def make_grid(prep: Prepared, target: Optional[int] = None, size_wh: Optional[Tuple[int, int]] = None,
              stride: Optional[float] = None) -> Grid:
    H, W = prep.depth.shape
    if size_wh is None and stride:
        size_wh = stride_size(prep, stride)
    gw, gh = size_wh if size_wh is not None else grid_size(W, H, target or W * H)
    gw, gh = max(1, min(int(gw), W)), max(1, min(int(gh), H))
    if (gw, gh) == (W, H):
        z, cov, dropf, color, nrm = prep.depth, prep.vcov, prep.dropf, prep.color, prep.normals
    else:
        z, cov = _weighted(prep.depth, prep.vcov, (gw, gh))
        dropf = G.resize(prep.dropf, (gw, gh), "area")
        color = _weighted(prep.color, prep.acov, (gw, gh))[0] if prep.has_alpha else \
            G.resize(prep.color, (gw, gh), "area")
        nrm = None
        if prep.normals is not None:
            nrm = G.resize(prep.normals, (gw, gh), "area")
            nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-12)
    valid = (cov >= 0.5) & (z > 0)
    K = G.scale_intrinsics(prep.K, gw / float(W), gh / float(H))
    step = W / float(gw)
    if prep.edges == "drop":                                  # the old rule: both sides of an edge removed
        rtol = prep.edge_rtol * min(max(step / prep.net_px, 1.0), 6.0)
        keep = valid & (dropf < 0.5) & ~G.depth_edges(z, rtol, valid)
        if prep.min_island > 0:
            keep = G.drop_islands(keep, prep.min_island)
        return Grid(w=gw, h=gh, K=K, depth=z, keep=keep, color=color, normals=nrm, step=step)
    keep = valid & (dropf < 0.5)
    if prep.min_island > 0:
        keep = G.drop_islands(keep, prep.min_island)
    # silhouettes: a step between neighbours steeper than EDGE_SLOPE (scaled by edge_rtol) at this grid's focal
    slope = EDGE_SLOPE * float(prep.edge_rtol) / EDGE_RTOL
    tau = slope / max(min(K[0], K[1]), 1e-9)
    ch, cv = G.link_cuts(z, keep, tau)
    if ch.any() or cv.any():
        z, fly = G.snap_flying(z, keep, ch, cv)
        if fly.any():
            ch, cv = G.link_cuts(z, keep, tau)
    back = G.far_side(z, keep, 1)
    return Grid(w=gw, h=gh, K=K, depth=z, keep=keep, color=color, normals=nrm, step=step, cut_h=ch, cut_v=cv,
                back=back, tau=float(tau))


def _relief(relief) -> Tuple[float, float, float]:
    """(z0, k) or (z0, k, m) -> (z0, k, m): projective squeeze k, then linear relief multiplier m."""
    r = tuple(float(v) for v in relief)
    return (r[0], r[1], r[2] if len(r) > 2 else 1.0)


def _points(g: Grid, relief, depth: Optional[np.ndarray] = None) -> np.ndarray:
    z0, k, m = _relief(relief)
    return G.unproject(G.compress_depth(g.depth if depth is None else depth, z0, k, m), *g.K)


# --------------------------------------------------------------------------------------------- outputs
def clean_point_radius(value) -> float:
    """A point radius factor (radius / point spacing): a positive finite number, else POINT_RADIUS."""
    try:
        r = float(value)
    except (TypeError, ValueError):
        return POINT_RADIUS
    return r if (math.isfinite(r) and r > 0) else POINT_RADIUS


def make_points(prep: Prepared, target: int = 200_000, relief: Tuple[float, float] = (1.0, 1.0),
                with_normals: bool = False, size_wh: Optional[Tuple[int, int]] = None,
                stride: Optional[float] = None, radius: float = POINT_RADIUS) -> PointData:
    """One point per kept grid cell: about `target` cells, or one every `stride` photo pixels.
    Radius = `radius` x the point spacing on the surface (sqrt of one cell's footprint, clamped to 1..4 x the
    frontal footprint): POINT_RADIUS (0.75) covers the photo from its camera with round dots, no pinholes.
    Camera space, Chimera3D axes."""
    g = make_grid(prep, target, size_wh, stride)
    P = _points(g, relief)
    idx = np.flatnonzero(g.keep)
    fx, fy = g.K[0], g.K[1]
    lh, lv = g.links()
    tu, tv = G.tangents(P, g.keep, fx, fy, lh, lv)
    Pk = P.reshape(-1, 3)[idx]
    area = np.linalg.norm(np.cross(tu.reshape(-1, 3)[idx], tv.reshape(-1, 3)[idx]), axis=1)
    frontal = Pk[:, 2] / math.sqrt(fx * fy)
    radii = clean_point_radius(radius) * np.sqrt(np.clip(area, frontal ** 2, 16.0 * frontal ** 2))
    col = np.concatenate([g.color.reshape(-1, 3)[idx], np.ones((len(idx), 1), np.float32)], axis=1)
    nrm = None
    if with_normals:
        nrm = G.cv_to_c3d(G.normals_from_points(P, g.keep, lh, lv).reshape(-1, 3)[idx])
    return PointData(positions=G.cv_to_c3d(Pk), colors=col.astype(np.float32), radii=radii.astype(np.float32),
                     normals=nrm, grid=(g.w, g.h))


def make_splats(prep: Prepared, target: int = 200_000, relief: Tuple[float, float] = (1.0, 1.0),
                k: float = SPLAT_K, thickness: float = SPLAT_THICKNESS, opacity: float = SPLAT_OPACITY,
                max_aniso: float = 4.0, size_wh: Optional[Tuple[int, int]] = None,
                stride: Optional[float] = None) -> SplatData:
    """One Gaussian surfel per kept grid cell (WonderWorld FLAGS-style init, no optimisation):
    rotation = local frame [tangent u, tangent v, normal]; tangent sigmas = k x pixel footprint on the
    surface, clamped to [1/max_aniso, max_aniso] x the frontal footprint; normal sigma = thickness x the
    smaller tangent sigma; opacity 0.95; sRGB colour. Camera space, Chimera3D axes."""
    if size_wh is None and stride:
        size_wh = stride_size(prep, stride)
        if size_wh[0] * size_wh[1] > MAX_SPLATS:                 # the cap wins over a fine stride
            size_wh = None
    g = make_grid(prep, min(int(target), MAX_SPLATS) if size_wh is None else None, size_wh)
    P = _points(g, relief)
    lh, lv = g.links()
    z0, kk, mm = _relief(relief)
    if g.normals is not None and abs(kk - 1.0) < 1e-6 and abs(mm - 1.0) < 1e-6:
        n = G.orient_normals(g.normals, P)                    # predicted normals (MoGe), geometry unchanged
    else:
        n = G.normals_from_points(P, g.keep, lh, lv)
    idx = np.flatnonzero(g.keep)
    fx, fy = g.K[0], g.K[1]
    tu, tv = G.tangents(P, g.keep, fx, fy, lh, lv)
    Pk = P.reshape(-1, 3)[idx].astype(np.float64)
    nk = n.reshape(-1, 3)[idx].astype(np.float64)
    tuk = tu.reshape(-1, 3)[idx].astype(np.float64)
    tvk = tv.reshape(-1, 3)[idx].astype(np.float64)
    e1 = tuk - (tuk * nk).sum(1, keepdims=True) * nk
    for axis in (0, 1):                                       # degenerate: camera x (then y) on the plane
        bad = np.linalg.norm(e1, axis=1) < 1e-9 * np.maximum(Pk[:, 2], 1e-9)
        if not bad.any():
            break
        ax = np.zeros(3)
        ax[axis] = 1.0
        e1[bad] = ax - nk[bad, axis:axis + 1] * nk[bad]
    e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-30)
    e2 = np.cross(nk, e1)
    fr_x, fr_y = Pk[:, 2] / fx, Pk[:, 2] / fy
    s1 = k * np.clip(np.abs((tuk * e1).sum(1)), fr_x / max_aniso, fr_x * max_aniso)
    s2 = k * np.clip(np.abs((tvk * e2).sum(1)), fr_y / max_aniso, fr_y * max_aniso)
    s3 = thickness * np.minimum(s1, s2)
    R = G.CV_TO_C3D[None] @ np.stack([e1, e2, nk], axis=2)    # columns: local axes in Chimera3D space
    srgb = np.clip(G.linear_to_srgb(g.color.reshape(-1, 3)[idx]), 0.0, 1.0)
    return SplatData(positions=G.cv_to_c3d(Pk), scales=np.stack([s1, s2, s3], 1).astype(np.float32),
                     rotations=G.rotmat_to_quat_wxyz(R), colors=srgb.astype(np.float32),
                     opacities=np.full(len(idx), opacity, np.float32), normals=G.cv_to_c3d(nk),
                     grid=(g.w, g.h))


def make_depth_mesh(prep: Prepared, max_verts: int = MIXXER_MAX_VERTS, relief=(1.0, 1.0),
                    max_stretch: float = MESH_MAX_STRETCH, size_wh: Optional[Tuple[int, int]] = None,
                    stride: Optional[float] = None, skirts: bool = True) -> MeshData:
    """Triangles over the grid of kept cells, at most max_verts vertices (a stride in photo pixels is used
    when it stays under the cap). A quad with 4 kept corners gives 2 triangles, with 3 kept corners 1.
    Triangles across a silhouette (a depth jump on one of their edges; next to one, also a steep diagonal or
    longer than max_stretch pixel footprints) would be rubber sheets: they become 'edge skirts' instead, their
    near corners pushed back to
    the far-side depth, so the background continues under the silhouette (no gap from the photo camera, no
    sheet from the side). skirts=False (or edges='drop') removes them. Front faces look at the photo camera
    (-Y). Camera space, Chimera3D axes."""
    budget = max(int(max_verts), 4)
    if size_wh is None and stride:
        size_wh = stride_size(prep, stride)
        if size_wh[0] * size_wh[1] > budget:                     # the vertex cap wins over a fine stride
            size_wh = None
    target, fit_t, over_t = budget, 0, None
    g, best = None, None
    for _ in range(10):          # skirt vertices count: shrink until it fits, then search back up toward the budget
        g = make_grid(prep, target if size_wh is None else None, size_wh)
        mesh = _grid_mesh(prep, g, relief, max_stretch, skirts)
        cells = g.w * g.h
        if mesh.n <= budget:
            if best is None or mesh.n > best.n:
                best = mesh
            if over_t is None or mesh.n >= 0.95 * budget:       # fits at once (the usual case), or close enough
                return best
            fit_t = max(fit_t, cells)
        else:
            over_t = cells if over_t is None else min(over_t, cells)
        size_wh = None
        if best is None:                                         # a smaller grid has fewer skirts too
            target = max(4, int(min(target, cells) * budget / float(mesh.n) * 0.98))
        else:                                                    # one shrink overshot (skirts vary with the grid)
            if over_t - fit_t <= max(16, over_t // 200):
                break
            target = (fit_t + over_t) // 2
    return best if best is not None else _grid_mesh(prep, g, relief, max_stretch, False)


def _empty_mesh(g: Grid) -> MeshData:
    return MeshData(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), np.zeros((0, 4), np.float32),
                    np.zeros((0, 2), np.float32), (g.w, g.h))


def _grid_mesh(prep: Prepared, g: Grid, relief, max_stretch: float, skirts: bool) -> MeshData:
    kp = g.keep
    if g.w < 2 or g.h < 2:
        return _empty_mesh(g)
    n_grid = g.w * g.h
    ids = np.arange(n_grid, dtype=np.int64).reshape(g.h, g.w)
    a, b, c, d = ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]
    ka, kb, kc, kd = kp[:-1, :-1], kp[1:, :-1], kp[1:, 1:], kp[:-1, 1:]
    hh, ww = g.h - 1, g.w - 1
    no = np.zeros((hh, ww), bool)
    near = np.ones((hh, ww), bool)                               # where a long / steep triangle counts as a sheet
    if g.cut_h is not None:                                      # quad edges: ab left, dc right, ad top, bc bottom
        c_ab, c_dc = g.cut_v[:, :-1], g.cut_v[:, 1:]
        c_ad, c_bc = g.cut_h[:-1, :], g.cut_h[1:, :]
        # a rubber sheet bridges a silhouette, and silhouettes are cut links: the diagonal and stretch tests (which
        # cannot tell a jump from a smooth steep surface) act only within SHEET_RADIUS cells of a cut link. Far
        # ground and water seen at a grazing angle keep their triangles instead of becoming a staircase of skirts.
        near = G.grow(c_ab | c_dc | c_ad | c_bc, SHEET_RADIUS)
        lz = np.log(np.where(kp, np.maximum(g.depth, 1e-30), 1.0))
        dt = g.tau * math.sqrt(2.0)
        c_ac = (np.abs(lz[1:, 1:] - lz[:-1, :-1]) > dt) & near
        c_bd = (np.abs(lz[:-1, 1:] - lz[1:, :-1]) > dt) & near
    else:
        c_ab = c_dc = c_ad = c_bc = c_ac = c_bd = no
    tris, cuts, nears = [], [], []
    for m, tri, cut in ((ka & kb & kc, (a, b, c), c_ab | c_bc | c_ac),              # full quad: 2 triangles
                        (ka & kc & kd, (a, c, d), c_ac | c_dc | c_ad),
                        (ka & kb & kd & ~kc, (a, b, d), c_ab | c_bd | c_ad),          # 3 corners: 1 triangle
                        (kb & kc & kd & ~ka, (b, c, d), c_bc | c_dc | c_bd)):
        if m.any():
            tris.append(np.stack([t[m] for t in tri], axis=1))
            cuts.append(cut[m])
            nears.append(near[m])
    if not tris:
        return _empty_mesh(g)
    faces = np.concatenate(tris, 0)
    cut = np.concatenate(cuts, 0)
    raw = G.unproject(g.depth, *g.K).reshape(-1, 3)
    if max_stretch:
        v0, v1, v2 = raw[faces[:, 0]], raw[faces[:, 1]], raw[faces[:, 2]]
        longest = np.maximum(np.maximum(np.linalg.norm(v1 - v0, axis=1), np.linalg.norm(v2 - v1, axis=1)),
                             np.linalg.norm(v0 - v2, axis=1))
        zmin = np.minimum(np.minimum(v0[:, 2], v1[:, 2]), v2[:, 2])
        foot = zmin / min(g.K[0], g.K[1])
        cut |= (longest > max_stretch * math.sqrt(2.0) * foot) & np.concatenate(nears, 0)
    keep_f = faces[~cut]
    zflat = g.depth.reshape(-1)
    extra_src = np.zeros(0, np.int64)                           # skirt vertices: grid cell and depth
    extra_z = np.zeros(0, np.float32)
    skirt_f = np.zeros((0, 3), np.int64)
    if skirts and cut.any():
        sf = faces[cut]
        zc = zflat[sf]                                            # corner depths of the cut triangles
        far = np.argmax(zc, axis=1)
        far_id = sf[np.arange(len(sf)), far]
        zf = zc[np.arange(len(sf)), far][:, None]
        near = np.log(np.maximum(zf, 1e-30) / np.maximum(zc, 1e-30)) > max(g.tau, 1e-6)
        # a near corner moves back along its ray to the depth of this triangle's far corner; triangles that
        # share the near corner and the far corner share the copy
        pairs = np.stack([np.where(near, sf, -1), np.broadcast_to(far_id[:, None], sf.shape)], -1)[near]
        uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
        extra_src = uniq[:, 0]
        extra_z = zflat[uniq[:, 1]]
        skirt_f = sf.copy()
        skirt_f[near] = n_grid + inv.reshape(-1)
    all_f = np.concatenate([keep_f, skirt_f], 0)
    if not len(all_f):
        return _empty_mesh(g)
    n_all = n_grid + len(extra_src)
    used = np.unique(all_f)
    remap = np.full(n_all, -1, np.int64)
    remap[used] = np.arange(len(used))
    P = _points(g, relief).reshape(-1, 3)
    src = np.concatenate([np.arange(n_grid, dtype=np.int64), extra_src])
    if len(extra_src):
        rows_e, cols_e = np.divmod(extra_src, g.w)
        z0, kk, mm = _relief(relief)
        ze = G.compress_depth(extra_z, z0, kk, mm).astype(np.float64)
        fx, fy, cx, cy = g.K
        Pe = np.stack([(cols_e + 0.5 - cx) / fx * ze, (rows_e + 0.5 - cy) / fy * ze, ze], 1).astype(np.float32)
        P = np.concatenate([P, Pe], 0)
    src = src[used]                                             # skirt copies share their grid cell
    rows, cols = np.divmod(src, g.w)
    hw, ww_ = prep.depth.shape                                   # grid cell centre -> photo pixel -> uv
    W0, H0 = prep.image_size if prep.image_size[0] else (ww_, hw)
    ux = (cols + 0.5) * (ww_ / float(g.w)) * prep.px / W0
    vy = (rows + 0.5) * (hw / float(g.h)) * prep.px / H0
    uv = np.stack([ux, 1.0 - vy], axis=1)
    col = np.concatenate([g.color.reshape(-1, 3)[src], np.ones((len(used), 1), np.float32)], axis=1)
    return MeshData(positions=G.cv_to_c3d(P[used]), faces=remap[all_f].astype(np.int32),
                    colors=col.astype(np.float32), uvs=uv.astype(np.float32), grid=(g.w, g.h))


def make_photo(image, drop=None, max_side: int = PHOTO_MAX_SIDE, opaque: bool = False) -> np.ndarray:
    """The photo as (H, W, 4) uint8 sRGB with alpha 0 where the background was removed (Mixxer cuts
    'Your Picture' pixels with alpha < 0.5), at most max_side pixels on the long side. opaque=True
    (background kept) makes every pixel visible, like the 3D."""
    img = G.as_rgba01(image).copy()
    if opaque:
        img[..., 3] = 1.0
    elif drop is not None:
        img[..., 3] = np.where(np.asarray(drop, bool), 0.0, img[..., 3])
    H, W = img.shape[:2]
    if max(H, W) > max_side:
        s = max_side / float(max(H, W))
        img = G.resize(img, (max(1, int(round(W * s))), max(1, int(round(H * s)))), "area")
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


def place(data, scale: float, offset) -> None:
    """Apply the final similarity in place (positions, splat scales, point radii)."""
    if data is None:
        return
    off = np.asarray(offset, np.float32)
    data.positions = (data.positions * np.float32(scale) + off).astype(np.float32)
    if isinstance(data, SplatData):
        data.scales = (data.scales * np.float32(scale)).astype(np.float32)
    if isinstance(data, PointData):
        data.radii = (data.radii * np.float32(scale)).astype(np.float32)


REAL_WORDS = ("real", "true", "full", "measured", "metric", "actual", "as-is", "asis", "keep", "uncompressed",
              "natural")              # not 'none'/'off': they could as well mean flat, so they get the error


def relief_setting(depth) -> Tuple[float, bool]:
    """--depth value -> (multiplier of the automatic relief, real). Numbers: 1 = auto (depth <= width and
    height), 0.5 flatter, 2 deeper, 0 flat; '50%' and '2x' work too. Words: auto, flat, flatter (0.5), deeper
    (2), real (= the depth as the model measured it, no compression). Non-finite numbers -> 1; clamped to 0..5."""
    if isinstance(depth, str):
        s = depth.strip().lower()
        if s in REAL_WORDS:
            return 1.0, True
        if s in ("", "auto", "default", "normal"):
            return 1.0, False
        if s in ("flat", "card", "zero"):
            return 0.0, False
        if s in ("deep", "deeper", "more"):
            return 2.0, False
        if s in ("flatter", "shallow", "shallower", "less"):
            return 0.5, False
        t = s.rstrip("x").strip()
        try:
            v = float(t[:-1]) / 100.0 if t.endswith("%") else float(t)
        except ValueError:
            raise SplatgenError(f"depth '{depth}' is not understood. use a number (1 auto, 0.5 flatter, 2 deeper) "
                                "or real")
    else:
        try:
            v = float(depth) if depth is not None else 1.0
        except (TypeError, ValueError):
            v = 1.0
    if not math.isfinite(v):
        v = 1.0
    return min(max(v, 0.0), 5.0), False


def depth_unit(res: D.DepthResult) -> float:
    """1, or the power of two nearest the median valid depth when that lies outside 1e-4..1e4 (a backend in
    odd units). Dividing by a power of two is exact; it keeps float32 norms and cross products far from
    overflow (depth 1e12 made point radii infinite and emptied the mesh)."""
    try:
        d = np.asarray(res.depth, np.float32)
        v = d[np.asarray(res.valid, bool) & np.isfinite(d) & (d > 0)]
        med = float(np.median(v)) if v.size else 1.0
    except (TypeError, ValueError):
        return 1.0
    if not (math.isfinite(med) and med > 0) or 1e-4 <= med <= 1e4:
        return 1.0
    return float(2.0 ** round(math.log2(med)))


def clean_size(size, default: float = 2.0) -> float:
    """Longest side in metres: non-numbers, NaN, inf, zero and negatives -> default."""
    try:
        s = float(size)
    except (TypeError, ValueError):
        return default
    return s if (math.isfinite(s) and s > 0) else default


def parse_outputs(outputs: Union[str, Iterable[str], None]) -> Tuple[str, ...]:
    if outputs is None:
        return ("mesh",)
    items = [outputs] if isinstance(outputs, str) else list(outputs)
    out = []
    for it in items:
        for part in str(it).replace(",", " ").split():
            p = part.strip().lower()
            if p in ("all", "everything", "both"):
                return OUTPUTS
            p = {"point": "points", "cloud": "points", "pointcloud": "points", "splat": "splats",
                 "gaussians": "splats", "gaussian": "splats", "3dgs": "splats", "surface": "mesh"}.get(p, p)
            if p not in OUTPUTS:
                raise SplatgenError(f"unknown output '{part}'. choose mesh, points, splats or all")
            if p not in out:
                out.append(p)
    return tuple(out) or ("mesh",)


# --------------------------------------------------------------------------------------------- pipeline
def generate(image, outputs="mesh", model: Optional[str] = "auto", detail: str = "normal", size: float = 2.0,
             depth: Union[float, str] = 1.0, keep_background: bool = False, backend=None,
             models_dir: Optional[str] = None,
             provider: Optional[str] = None, fov_x: Optional[float] = None, cache_dir: Optional[str] = None,
             max_mesh_verts: Optional[int] = None, points: Optional[int] = None, splats: Optional[int] = None,
             edge_rtol: float = EDGE_RTOL, min_island: Optional[float] = None,
             result: Optional[D.DepthResult] = None, max_side: int = PHOTO_MAX_SIDE,
             edges: str = "skirt", point_radius: float = POINT_RADIUS_LEGACY) -> Generated:
    """One photo -> the requested outputs, sharing one depth estimate and one final transform.

    image: (H, W, 3|4) sRGB uint8 or float 0..1, row 0 = top (alpha < 0.5 = removed).
    outputs: 'mesh' | 'points' | 'splats' | 'all' (or a list). detail: draft | normal | high.
    size: longest side in metres. depth: relief multiplier (1 = auto: depth <= width and height, squeezed
    projectively so planes stay flat and near relief is kept; 0.5 flatter, 2 deeper: the relief behind the
    nearest parts is scaled along the camera rays, so after the fit to `size` 0.5 gives about two thirds of the
    automatic depth and 2 about 1.4x; 0 a flat card) or 'real' (the measured depth, not compressed).
    keep_background: keep sky / backdrop instead of removing it.
    edges: 'skirt' (silhouettes kept, background continued under them) or 'drop' (old: edge pixels removed).
    point_radius: point radius / point spacing (POINT_RADIUS = 0.75 covers the photo without pinholes; the
    default stays POINT_RADIUS_LEGACY = 0.6 for the Blender extension's runners, see POINT_RADIUS_LEGACY).
    Pictures larger than max_side (2048) on the long side are area-reduced first (every output is capped well
    below that; keeps memory small for 48 MP arrays)."""
    t0 = time.time()
    outs = parse_outputs(outputs)
    detail = detail if detail in DETAIL else "normal"
    size = clean_size(size)
    mult, real = relief_setting(depth)
    raw = np.asarray(image)
    if max_side and raw.ndim in (2, 3) and max(raw.shape[:2]) > int(max_side):
        raw = G.reduce_image(raw, int(max_side))
    img = G.as_rgba01(raw)
    res = result if result is not None else D.estimate(img, model, detail, backend, models_dir, provider, fov_x,
                                                       cache_dir)
    t1 = time.time()
    lim = DETAIL[detail]
    n_mesh = max(4, int(max_mesh_verts or lim["mesh"]))
    n_pts = max(1, int(points or lim["points"]))
    n_spl = max(1, min(int(splats or lim["splats"]), MAX_SPLATS))
    need = [40_000] + [n for o, n in (("mesh", n_mesh), ("points", n_pts), ("splats", n_spl)) if o in outs]
    if min_island is None:
        min_island = MIN_ISLAND_KEEP if keep_background else MIN_ISLAND
    unit = depth_unit(res)                     # the pipeline is scale-free until the fit: keep float32 sane
    work = res if unit == 1.0 else replace(res, depth=(np.asarray(res.depth, np.float32) / np.float32(unit)))
    prep = prepare(raw if raw.dtype == np.uint8 else img, work, keep_background, edge_rtol, work_px=4 * max(need),
                   min_island=min_island, edges=edges)
    ref = make_grid(prep, 40_000)
    if not ref.keep.any():
        if prep.drop.mean() > 0.5:
            raise NothingLeft("nothing left after removing the background (transparent or sky pixels). "
                              "try keeping the background")
        raise NothingLeft("no usable depth left in this image (all edges or invalid). try another photo")
    z0, k_auto = G.solve_relief(ref.depth, ref.keep, *ref.K, ratio=1.0)
    relief = (z0, 1.0, 1.0) if real else (z0, k_auto, mult)
    share = 1.0 if real else G.relief_share(ref.depth, ref.keep, *relief)
    mesh = make_depth_mesh(prep, n_mesh, relief) if "mesh" in outs else None
    pts = make_points(prep, n_pts, relief, radius=point_radius) if "points" in outs else None
    spl = make_splats(prep, n_spl, relief) if "splats" in outs else None
    pos = [x.positions for x in (mesh, pts, spl) if x is not None and len(x.positions)]
    if not pos:
        raise NothingLeft("no geometry left (only scattered pixels survived). try detail high or keeping "
                          "the background")
    lo = np.min([p.min(axis=0) for p in pos], axis=0)
    hi = np.max([p.max(axis=0) for p in pos], axis=0)
    s, off = G.fit_transform(lo, hi, size)
    for x in (mesh, pts, spl):
        place(x, s, off)
    photo = make_photo(img, prep.drop, opaque=keep_background)
    t2 = time.time()
    return Generated(mesh=mesh, points=pts, splats=spl, photo=photo, depth=res, scale=s / unit,
                     offset=np.asarray(off, np.float64), camera=np.asarray(off, np.float64),
                     fov=res.fov(), relief={"z0": float(z0) * unit, "auto": float(k_auto), "k": float(share),
                                            "near": 1.0 if real else float(k_auto * mult), "depth": float(mult),
                                            "real": bool(real), "squeeze": float(relief[1])},
                     removed=float(prep.drop.mean()), bbox=(lo * s + off, hi * s + off),
                     seconds={"depth": round(res.seconds or (t1 - t0), 3), "build": round(t2 - t1, 3),
                              "total": round(t2 - t0, 3)})


def sidecar(gen: Generated, slug: str = "", files: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """A small JSON-able description of a Generated result (camera, counts, frames, files)."""
    r = gen.depth
    return {"c3d_asset": 1, "slug": slug, "units": "m", "up": "Z", "front": "-Y",
            "camera": {"location": [round(float(v), 5) for v in gen.camera], "looks": "+Y",
                       "fov_x_deg": round(gen.fov[0], 3), "fov_y_deg": round(gen.fov[1], 3)},
            "model": r.model, "metric": bool(r.metric), "net_size": list(r.net_size),
            "photo_size": [int(r.depth.shape[1]), int(r.depth.shape[0])],
            "relief": gen.relief, "scale": gen.scale, "removed_background": round(gen.removed, 4),
            "bbox": [[round(float(v), 5) for v in gen.bbox[0]], [round(float(v), 5) for v in gen.bbox[1]]],
            "counts": {"mesh_verts": gen.mesh.n if gen.mesh else 0,
                       "mesh_faces": int(len(gen.mesh.faces)) if gen.mesh else 0,
                       "points": gen.points.n if gen.points else 0, "splats": gen.splats.n if gen.splats else 0},
            "colors": {"mesh": "linear vertex RGBA", "points": "linear RGBA", "splats": "sRGB"},
            "seconds": gen.seconds, "files": dict(files or {})}

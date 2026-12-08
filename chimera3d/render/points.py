"""Point clouds for the preview renderer: flat, unlit discs (like Mixxer's shadeless scan
dots) sized from each point's world radius (``radii`` or ``point_size``) at its depth, and
depth-tested in the same packed z-buffer as the meshes. Colours are shown as they are
(linear -> sRGB, no tone curve), so a photo-derived cloud looks like the photo.

Points smaller than ~1.5 px across take the single pixel they fall in; bigger ones are
drawn as discs through the same size-class batches as triangles.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..scene import Scene
from .raster import box_cells, iter_classes, pixel_range, split_boxes, zbuffer_write

DEFAULT_COLOR = (0.8, 0.8, 0.8)
MAX_CELLS = 300_000_000   # disc box cells per frame (a few seconds); nearest discs are kept


class PointSet:
    """Every visible point object in world space: pos (N,3) float64, col (N,3) linear,
    rad (N,) world radius."""

    def __init__(self, scene: Scene, materials=None):
        pos, col, rad, which = [], [], [], []
        self.names = []
        for o in scene.objects.values():
            if o.kind != "points" or not o.visible or o.data is None:
                continue
            d = o.data
            p = np.asarray(d.positions, dtype=np.float64).reshape(-1, 3)
            n = len(p)
            if n == 0:
                continue
            m = scene.world_matrix(o)
            p = p @ m[:3, :3].T + m[:3, 3]
            det = abs(float(np.linalg.det(m[:3, :3])))
            s = det ** (1.0 / 3.0) if det > 0 and np.isfinite(det) else 1.0
            if d.colors is not None and len(d.colors) == n:
                c = np.asarray(d.colors, dtype=np.float32)[:, :3]
            else:
                base = materials.first_color(o, DEFAULT_COLOR) if materials is not None else DEFAULT_COLOR
                c = np.tile(np.asarray(base, dtype=np.float32)[None, :3], (n, 1))
            if d.radii is not None and len(d.radii) == n:
                r = np.abs(np.asarray(d.radii, dtype=np.float32)) * np.float32(s)
            else:
                r = np.full(n, abs(float(d.point_size or 0.0)) * s, dtype=np.float32)
            good = np.isfinite(p).all(axis=1)
            if not good.all():
                p, c, r = p[good], c[good], r[good]
            pos.append(p)
            which.append(np.full(len(p), len(self.names), dtype=np.int64))
            self.names.append(o.name)
            col.append(np.nan_to_num(c, nan=0.0))
            rad.append(np.nan_to_num(r, nan=0.0, posinf=0.0))
        if pos:
            self.pos = np.concatenate(pos)
            self.col = np.concatenate(col).astype(np.float32)
            self.rad = np.concatenate(rad).astype(np.float32)
            self.obj = np.concatenate(which)
        else:
            self.pos = np.zeros((0, 3))
            self.col = np.zeros((0, 3), dtype=np.float32)
            self.rad = np.zeros(0, dtype=np.float32)
            self.obj = np.zeros(0, dtype=np.int64)

    @property
    def n(self) -> int:
        return int(len(self.pos))


def raster_points(ps: PointSet, view, width: int, height: int, f: float, keybuf: np.ndarray,
                  id_offset: int, near: Optional[float] = None, far: Optional[float] = None,
                  info: Optional[dict] = None) -> int:
    """Depth-test the points into ``keybuf`` with ids ``id_offset + i``. Returns how many
    points landed on screen. Discs whose boxes add up to more than MAX_CELLS (points made
    huge, or a camera inside a cloud) are drawn nearest first up to that budget, so the
    frame cannot take minutes; ``info['budget_hit']`` then says some far ones were skipped
    (they are mostly hidden behind the near ones)."""
    if ps.n == 0:
        return 0
    near = view.clip_start if near is None else near
    far = view.clip_end if far is None else far
    cam = view.to_camera(ps.pos)
    d = -cam[:, 2]
    with np.errstate(invalid="ignore"):
        ok = (d > near) & (d < far)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return 0
    dd = d[idx]
    sx = width / 2.0 + f * cam[idx, 0] / dd
    sy = height / 2.0 - f * cam[idx, 1] / dd
    r = ps.rad[idx].astype(np.float64) * f / dd
    on = (sx + r >= 0) & (sx - r <= width) & (sy + r >= 0) & (sy - r <= height)
    idx, dd, sx, sy, r = idx[on], dd[on], sx[on], sy[on], r[on]
    if len(idx) == 0:
        return 0
    drawn = 0
    tiny = r < 0.75
    if tiny.any():
        t = np.flatnonzero(tiny)
        ix = np.floor(sx[t]).astype(np.int64)
        iy = np.floor(sy[t]).astype(np.int64)
        inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        t = t[inside]
        zbuffer_write(keybuf, iy[inside] * width + ix[inside], dd[t], id_offset + idx[t])
        drawn += len(t)
    big = np.flatnonzero(~tiny)
    if len(big):
        x0, x1 = pixel_range(sx[big] - r[big], sx[big] + r[big], width)
        y0, y1 = pixel_range(sy[big] - r[big], sy[big] + r[big], height)
        ne = (x1 > x0) & (y1 > y0)
        big, x0, x1, y0, y1 = big[ne], x0[ne], x1[ne], y0[ne], y1[ne]
        cells = (x1 - x0) * (y1 - y0)
        if len(big) and int(cells.sum()) > MAX_CELLS:
            near_first = np.argsort(dd[big], kind="stable")
            n_keep = max(1, int(np.searchsorted(np.cumsum(cells[near_first]), MAX_CELLS, side="right")))
            keep = np.sort(near_first[:n_keep])
            big, x0, x1, y0, y1 = big[keep], x0[keep], x1[keep], y0[keep], y1[keep]
            if info is not None:
                info["budget_hit"] = True
        drawn += len(big)
        if len(big):
            item, ox, oy, w, h = split_boxes(x0, y0, x1, y1)
            item = big[item]
            for k, cw, ch in iter_classes(w, h):
                p = item[k]
                valid, gx, gy, fx, fy = box_cells(k, ox, oy, w, h, cw, ch)
                dx = (ox[k] + 0.5 - sx[p]).astype(np.float32)[:, None] + fx
                dy = (oy[k] + 0.5 - sy[p]).astype(np.float32)[:, None] + fy
                m = dx * dx + dy * dy <= (r[p] * r[p]).astype(np.float32)[:, None]
                if valid is not None:
                    m &= valid
                rr, cc = np.nonzero(m)
                if len(rr) == 0:
                    continue
                pix = (oy[k][rr] + gy[cc]) * width + (ox[k][rr] + gx[cc])
                zbuffer_write(keybuf, pix, dd[p][rr], id_offset + idx[p][rr])
    return drawn

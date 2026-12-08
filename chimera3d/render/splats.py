"""3D Gaussian splatting preview (EWA splatting as in 3DGS), pure numpy.

* Covariance: Sigma = R S S^T R^T, times the object's world transform A
  (Sigma_world = A Sigma A^T), stored as the factor G = A R S.
* Projection: Sigma2D = J W Sigma W^T J^T + 0.3 I, with J the Jacobian of the perspective
  projection at the splat centre (its x/z, y/z clamped to 1.3x the field of view, as 3DGS
  does) and the 0.3 px low-pass in output pixels.
* Each splat covers a 3-sigma screen box (smaller for faint splats: only where
  opacity * exp(-r^2/2) can reach 1/255). Gaussians are evaluated per pixel in batches of
  same-sized boxes; alpha = min(0.99, opacity * exp(-d^T Sigma2D^-1 d / 2)), dropped < 1/255.
* Fragments are sorted by (pixel, depth) and composited front to back with segmented
  cumulative transmittance; a pixel stops once its transmittance would fall below 1e-4.
  Splats are processed nearest-first in chunks of about CHUNK_CELLS box cells (which
  bounds a frame's memory), so pixels that are already opaque skip later chunks, and a
  splat whose whole box is opaque already (a summed-area table of the stopped pixels) is
  skipped before its Gaussian is evaluated. Each fragment is one int64 key (pixel, splat
  within the chunk, alpha in the low bits, at least 16 bits of it), so a plain value sort
  orders them: about three times faster than an argsort and half the memory.
* Colours are sRGB (3DGS blends in display space): splats composite over the tone-mapped
  meshes and points, and only where they are nearer than them. Spherical harmonics
  (degree 1-3, the 3DGS layout) are evaluated per splat for the view direction.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from ..scene import Scene, quat_to_matrix3
from .raster import box_cells, composite_sorted, iter_classes, pixel_range, split_boxes

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792,
         0.5462742152960396)
SH_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
         -0.4570457994644658, 1.445305721320277, -0.5900435899266435)
ALPHA_MIN = 1.0 / 255.0
T_MIN = 1e-4
CHUNK_CELLS = 250_000         # box cells per depth chunk: bounds a frame's memory (~150 bytes a fragment);
                              # small chunks are also faster (pixels that turn opaque skip later chunks)
MAX_CELLS = 400_000_000
ALPHA_BITS = 24               # alpha's share of a fragment key (float32 precision); 16 at least
SKIP_COVERED = True           # skip a splat whose whole box is opaque already (exact: it adds nothing)


def key_bits(npix: int, nsplats: int) -> Tuple[int, int]:
    """(splat bits, alpha bits) of a fragment key (pixel, splat in its chunk, alpha) for a
    frame of ``npix`` pixels and a chunk of ``nsplats`` splats; alpha bits 0 = no room (the
    fragments are then argsorted)."""
    p = max(1, int(npix - 1).bit_length())
    s = max(1, int(nsplats - 1).bit_length())
    a = min(ALPHA_BITS, 63 - p - s)
    return s, (a if a >= 16 else 0)


def sh_color(base: np.ndarray, sh: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """base (N,3) = 0.5 + C0 * f_dc (sRGB); sh (N,K,3) higher bands; dirs (N,3) unit view
    directions (centre - camera) in the splat's own frame. Returns sRGB colours (N,3)."""
    K = sh.shape[1]
    x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
    c = base.astype(np.float32).copy()
    if K >= 3:
        c += SH_C1 * (-y * sh[:, 0] + z * sh[:, 1] - x * sh[:, 2])
    if K >= 8:
        xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
        c += (SH_C2[0] * xy * sh[:, 3] + SH_C2[1] * yz * sh[:, 4] + SH_C2[2] * (2 * zz - xx - yy) * sh[:, 5]
              + SH_C2[3] * xz * sh[:, 6] + SH_C2[4] * (xx - yy) * sh[:, 7])
        if K >= 15:
            c += (SH_C3[0] * y * (3 * xx - yy) * sh[:, 8] + SH_C3[1] * xy * z * sh[:, 9]
                  + SH_C3[2] * y * (4 * zz - xx - yy) * sh[:, 10] + SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 11]
                  + SH_C3[4] * x * (4 * zz - xx - yy) * sh[:, 12] + SH_C3[5] * z * (xx - yy) * sh[:, 13]
                  + SH_C3[6] * x * (xx - 3 * yy) * sh[:, 14])
    return np.clip(c, 0.0, 1.0)


class SplatSet:
    """Every visible splat object in world space."""

    def __init__(self, scene: Scene):
        pos, G, col, opa = [], [], [], []
        self.sh_groups: List[Tuple[int, int, np.ndarray, np.ndarray]] = []  # (start, end, sh, A^-1)
        n0 = 0
        for o in scene.objects.values():
            if o.kind != "splats" or not o.visible or o.data is None:
                continue
            d = o.data
            p = np.asarray(d.positions, dtype=np.float64).reshape(-1, 3)
            n = len(p)
            if n == 0:
                continue
            try:
                sc = np.abs(np.asarray(d.scales, dtype=np.float64).reshape(n, 3))
                q = np.asarray(d.rotations, dtype=np.float64).reshape(n, 4)
                c = np.asarray(d.colors, dtype=np.float32).reshape(n, 3)
                a = np.asarray(d.opacities, dtype=np.float32).reshape(n)
            except ValueError:
                continue  # inconsistent arrays: skip the object rather than fail the render
            m = scene.world_matrix(o)
            A = m[:3, :3]
            pw = p @ A.T + m[:3, 3]
            Rq = quat_to_matrix3(q).reshape(n, 3, 3)
            g = np.einsum("ij,njk->nik", A, Rq * sc[:, None, :])
            good = (np.isfinite(pw).all(axis=1) & np.isfinite(g).all(axis=(1, 2)) & np.isfinite(a)
                    & (a >= ALPHA_MIN))
            if not good.all():
                keep = np.flatnonzero(good)
                pw, g, c, a = pw[keep], g[keep], c[keep], a[keep]
            else:
                keep = None
            k = len(pw)
            if k == 0:
                continue
            sh = d.sh_rest
            if sh is not None:
                sh = np.asarray(sh, dtype=np.float32)
                if sh.ndim == 3 and sh.shape[0] == n and sh.shape[2] == 3 and sh.shape[1] >= 3:
                    sh = sh if keep is None else sh[keep]
                    try:
                        Ainv = np.linalg.inv(A)
                    except np.linalg.LinAlgError:
                        Ainv = np.eye(3)
                    self.sh_groups.append((n0, n0 + k, np.nan_to_num(sh), Ainv))
            pos.append(pw)
            G.append(g.astype(np.float32))
            col.append(np.clip(np.nan_to_num(c, nan=0.5), 0.0, 1.0))
            opa.append(np.clip(a, 0.0, 1.0))
            n0 += k
        if pos:
            self.pos = np.concatenate(pos)
            self.G = np.concatenate(G)
            self.col = np.concatenate(col).astype(np.float32)
            self.opa = np.concatenate(opa).astype(np.float32)
        else:
            self.pos = np.zeros((0, 3))
            self.G = np.zeros((0, 3, 3), dtype=np.float32)
            self.col = np.zeros((0, 3), dtype=np.float32)
            self.opa = np.zeros(0, dtype=np.float32)

    @property
    def n(self) -> int:
        return int(len(self.pos))

    def colors_for(self, eye: np.ndarray) -> np.ndarray:
        if not self.sh_groups:
            return self.col
        col = self.col.copy()
        for s, e, sh, Ainv in self.sh_groups:
            dirs = (self.pos[s:e] - eye) @ Ainv.T
            nrm = np.linalg.norm(dirs, axis=1, keepdims=True)
            dirs = (dirs / np.maximum(nrm, 1e-12)).astype(np.float32)
            col[s:e] = sh_color(self.col[s:e], sh, dirs)
        return col


def _screen(ss: SplatSet, view, W: int, H: int, f: float):
    """The splats that reach the image, nearest first, in screen space: None, or a dict of
    per-splat arrays (row in ``ss``, centre u/v, depth, conic, opacity, pixel box). Its
    big temporaries (Jacobians, 3x3 factors) are freed on return, before any fragment."""
    eye = np.asarray(view.position, dtype=np.float64)
    Rc = np.asarray(view.rotation, dtype=np.float64)
    t = (ss.pos - eye) @ Rc
    d = -t[:, 2]
    near = max(float(view.clip_start), 1e-6)
    with np.errstate(invalid="ignore"):
        ok = (d > near) & (d < float(view.clip_end))
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return None
    d = d[idx]
    tx = t[idx, 0] / d
    ty = t[idx, 1] / d
    lim_x = 1.3 * (W / 2.0) / f
    lim_y = 1.3 * (H / 2.0) / f
    txc = np.clip(tx, -lim_x, lim_x)
    tyc = np.clip(ty, -lim_y, lim_y)
    # rows of J @ W (screen Jacobian with respect to world position)
    j00 = f / d
    j02 = f * txc / d
    j11 = -f / d
    j12 = -f * tyc / d
    K0 = j00[:, None] * Rc[:, 0][None, :] + j02[:, None] * Rc[:, 2][None, :]
    K1 = j11[:, None] * Rc[:, 1][None, :] + j12[:, None] * Rc[:, 2][None, :]
    G = ss.G[idx].astype(np.float64)
    JG0 = np.einsum("nj,njk->nk", K0, G)
    JG1 = np.einsum("nj,njk->nk", K1, G)
    a = np.einsum("nk,nk->n", JG0, JG0) + 0.3
    b = np.einsum("nk,nk->n", JG0, JG1)
    c = np.einsum("nk,nk->n", JG1, JG1) + 0.3
    det = a * c - b * b
    opa = ss.opa[idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        kk = np.sqrt(np.maximum(2.0 * np.log(np.maximum(opa.astype(np.float64), 1e-12) * 255.0), 0.0))
    kk = np.minimum(kk, 3.0)
    u = W / 2.0 + f * tx
    v = H / 2.0 - f * ty
    hx = kk * np.sqrt(np.maximum(a, 0.0))
    hy = kk * np.sqrt(np.maximum(c, 0.0))
    x0, x1 = pixel_range(u - hx, u + hx, W)
    y0, y1 = pixel_range(v - hy, v + hy, H)
    good = (det > 0) & np.isfinite(det) & (x1 > x0) & (y1 > y0) & (kk > 0)
    sel = np.flatnonzero(good)
    if len(sel) == 0:
        return None
    # nearest first
    sel = sel[np.argsort(d[sel], kind="stable")]
    inv_det = 1.0 / det[sel]
    return {"idx": idx[sel], "u": u[sel], "v": v[sel], "d": d[sel].astype(np.float32),
            "cA": (c[sel] * inv_det).astype(np.float32), "cB": (-b[sel] * inv_det).astype(np.float32),
            "cC": (a[sel] * inv_det).astype(np.float32), "o": opa[sel],
            "x0": x0[sel], "x1": x1[sel], "y0": y0[sel], "y1": y1[sel]}


def render_splats(ss: SplatSet, view, width: int, height: int, f: float, rgb: np.ndarray, alpha: np.ndarray,
                  depth_limit: Optional[np.ndarray] = None):
    """Composite the splats over ``rgb`` (H,W,3 display colours premultiplied by alpha) and
    ``alpha`` (H,W). ``depth_limit`` (H,W): view depth of the nearest opaque surface.
    Returns (rgb, alpha, info)."""
    info = {"splats_drawn": 0, "budget_hit": False, "skipped_covered": 0}
    if ss.n == 0:
        return rgb, alpha, info
    W, H = int(width), int(height)
    sp_ = _screen(ss, view, W, H, f)
    if sp_ is None:
        return rgb, alpha, info
    bx0, bx1, by0, by1 = sp_["x0"], sp_["x1"], sp_["y0"], sp_["y1"]
    cells = (bx1 - bx0) * (by1 - by0)
    csum = np.cumsum(cells)
    n_sel = len(cells)
    if csum[-1] > MAX_CELLS:
        n_sel = int(np.searchsorted(csum, MAX_CELLS)) + 1
        csum = csum[:n_sel]
        info["budget_hit"] = True
    info["splats_drawn"] = int(n_sel)
    cA, cB, cC = sp_["cA"][:n_sel], sp_["cB"][:n_sel], sp_["cC"][:n_sel]
    us, vs, ds, os_ = sp_["u"][:n_sel], sp_["v"][:n_sel], sp_["d"][:n_sel], sp_["o"][:n_sel]
    bx0, bx1, by0, by1 = bx0[:n_sel], bx1[:n_sel], by0[:n_sel], by1[:n_sel]
    col = ss.colors_for(np.asarray(view.position, dtype=np.float64))[sp_["idx"][:n_sel]]
    del sp_, cells
    npix = W * H
    C = np.zeros((npix, 3), dtype=np.float32)
    T = np.ones(npix, dtype=np.float32)
    done = np.zeros(npix, dtype=bool)
    dl = None if depth_limit is None else np.asarray(depth_limit, dtype=np.float32).reshape(-1)
    # chunks of splats in depth order, each about CHUNK_CELLS box cells
    bounds = [0]
    target = CHUNK_CELLS
    while bounds[-1] < n_sel:
        nxt = int(np.searchsorted(csum, target, side="right"))
        nxt = max(nxt, bounds[-1] + 1)
        bounds.append(min(nxt, n_sel))
        target = csum[bounds[-1] - 1] + CHUNK_CELLS
    sat, counted = None, 0      # summed-area table of the stopped (opaque) pixels, and how many it holds
    skipped = 0
    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        rng = np.arange(s0, s1)
        n_done = int(np.count_nonzero(done)) if SKIP_COVERED else 0
        if n_done:
            # a splat whose whole box is opaque already adds nothing: skip it before its Gaussian is
            # evaluated (a table a little out of date only skips fewer)
            if sat is None or n_done - counted > npix // 100:
                sat = np.zeros((H + 1, W + 1), dtype=np.int32)
                np.cumsum(np.cumsum(done.reshape(H, W), axis=0, dtype=np.int32), axis=1, out=sat[1:, 1:])
                counted = n_done
            xa, xb, ya, yb = bx0[rng], bx1[rng], by0[rng], by1[rng]
            live = (sat[yb, xb] - sat[ya, xb] - sat[yb, xa] + sat[ya, xa]) < (xb - xa) * (yb - ya)
            if not live.all():
                skipped += int(len(rng) - np.count_nonzero(live))
                rng = rng[live]
                if not len(rng):
                    continue
        item, ox, oy, w, h = split_boxes(bx0[rng], by0[rng], bx1[rng], by1[rng])
        item = rng[item]
        sb, ab = key_bits(npix, s1 - s0)
        qa = float((1 << ab) - 1)
        parts = []
        for k, cw, ch in iter_classes(w, h):
            sp = item[k]
            valid, gx, gy, fx, fy = box_cells(k, ox, oy, w, h, cw, ch)
            dx = (ox[k] + 0.5 - us[sp]).astype(np.float32)[:, None] + fx
            dy = (oy[k] + 0.5 - vs[sp]).astype(np.float32)[:, None] + fy
            power = -0.5 * (cA[sp][:, None] * dx * dx + cC[sp][:, None] * dy * dy) - cB[sp][:, None] * dx * dy
            al = np.minimum(np.float32(0.99), os_[sp][:, None] * np.exp(power))
            m = (al >= ALPHA_MIN) & (power <= 0)
            if valid is not None:
                m &= valid
            rr, cc = np.nonzero(m)
            if len(rr) == 0:
                continue
            pix = (oy[k][rr] + gy[cc]) * W + (ox[k][rr] + gx[cc])
            spr = sp[rr]
            keep = ~done[pix]
            if dl is not None:
                keep &= ds[spr] < dl[pix]
            if not keep.all():
                pix, spr, rr, cc = pix[keep], spr[keep], rr[keep], cc[keep]
            a = al[rr, cc]
            if ab:   # one sortable key: pixel, then splat (depth order), then alpha
                q = (a.astype(np.float64) * qa + 0.5).astype(np.int64)
                parts.append((pix << (sb + ab)) | ((spr - s0) << ab) | q)
            else:
                parts.append((pix, spr, a))
        if not parts:
            continue
        if ab:
            key = np.sort(np.concatenate(parts))
            del parts
            pix = key >> (sb + ab)
            spr = ((key >> ab) & ((1 << sb) - 1)) + s0
            al = ((key & ((1 << ab) - 1)).astype(np.float64) / qa).astype(np.float32)
            del key
        else:
            pix = np.concatenate([p[0] for p in parts])
            spr = np.concatenate([p[1] for p in parts])
            al = np.concatenate([p[2] for p in parts])
            del parts
            order = np.argsort((pix << 32) | spr)
            pix, spr, al = pix[order], spr[order], al[order]
        emit = col[spr] * al[:, None]
        composite_sorted(pix, emit, 1.0 - al, C, T, done=done, t_min=T_MIN)
    info["skipped_covered"] = skipped
    rgb2 = C.reshape(H, W, 3) + T.reshape(H, W, 1) * rgb
    alpha2 = (1.0 - T.reshape(H, W)) + T.reshape(H, W) * alpha
    return rgb2.astype(np.float32), alpha2.astype(np.float32), info

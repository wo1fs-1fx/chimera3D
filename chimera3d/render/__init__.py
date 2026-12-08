"""Chimera3D preview renderer: pure numpy, no GPU, no Blender.

Meshes (materials, vertex colours, textures, lights, a soft key-light shadow), points
(unlit discs) and Gaussian splats (EWA, sorted alpha blending) in one image, tone mapped
like Blender's AgX "Medium High Contrast" (Mixxer's look). Good enough for agents and
vision models to check their work, and for quick previews.

    from chimera3d.render import render_image, save_image
    rgba, info = render_image(scene, view="front", size=512)
    save_image(rgba, "front.png")

Pipeline per frame (all at ``samples`` x the size, then box-filtered down):
1. opaque triangles: near-clip, project, z-buffer (packed depth/id keys)
2. points: discs into the same z-buffer
3. deferred shading of the visible surface (perspective-correct barycentrics), AgX
4. transparent triangles (glass, alpha < 1): all fragments in front of the opaque depth,
   shaded, sorted and composited front to back
5. resolve to the output size; Gaussian splats composited at output size, behind nearer
   opaque surfaces; then the world colour (or a transparent background)

Sheets, turntables and camera animations render their frames on threads (numpy releases
the GIL in its loops): the first frame alone, measuring its memory, then as many at once
as the cores and a quarter of the computer's memory (at most 3 GB) allow
(``frame_threads``; $C3D_RENDER_THREADS overrides, 1 = one at a time). Frames do not
depend on each other, so the images are the same either way.
"""
from __future__ import annotations

import functools
import math
import os
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..scene import Scene
from . import raster as _r
from .points import PointSet, raster_points
from .shading import (MODE_GLASS, MODE_TOON, MODE_UNLIT, Lighting, MaterialTable, ShadowMap, _dot,
                      inverse_tonemap, normalize_rows, sample_texture, scene_lighting, shade_glass,
                      shade_surface, srgb_display, studio_lighting, tonemap, world_color)
from .splats import SplatSet, render_splats
from .views import (NAMED, VIEWS, View, bounding_sphere, camera_frames, camera_view, named_view,
                    orbit_view, photo_object, photo_view, resolve_view, view_name)

__all__ = ["Renderer", "render_image", "save_image", "contact_sheet", "photo_sheet", "turntable_frames",
           "camera_animation_frames", "save_animation", "render_many", "frame_threads", "photo_view",
           "photo_picture", "photo_check", "VIEWS", "View", "view_name", "tonemap"]

SHADE_CHUNK = 1 << 18         # pixels shaded at once: as fast as 1M and half a 1024 px frame's memory
MAX_SS_PIXELS = 4096 * 4096   # supersampled buffer cap: big images get fewer samples
SHEET_VIEWS = ("front", "right", "top", "three-quarter")
MAX_THREADS = 8               # frames rendered at once (sheets, turntables, animations)
FRAME_MEMORY_SHARE = 0.25     # share of the computer's memory the frames rendered at once may use ...
FRAME_MEMORY_MAX = 3 << 30    # ... and at most this much (bytes)
ANIM_PIXELS = 48_000_000      # output pixels in one animation (frames x width x height): ~45 frames at
                              # 1024 px, 325 at 384 px; keeps a turntable or animate to about a minute


def physical_memory() -> int:
    """The computer's memory in bytes (0 when unknown)."""
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError, TypeError):
        return 0


def frame_threads(n: int, frame_bytes: int = 0) -> int:
    """How many of ``n`` frames to render at once: at most MAX_THREADS and the cores less one,
    and only as many as fit in FRAME_MEMORY_SHARE of the memory (at most FRAME_MEMORY_MAX) at
    ``frame_bytes`` each. $C3D_RENDER_THREADS sets it (1 = one at a time)."""
    n = max(1, int(n))
    env = os.environ.get("C3D_RENDER_THREADS", "").strip()
    if env:
        try:
            return max(1, min(int(env), n, 64))
        except ValueError:
            pass
    k = min(n, MAX_THREADS, max(1, (os.cpu_count() or 1) - 1))
    mem = physical_memory()
    if frame_bytes > 0:
        budget = min(int(mem * FRAME_MEMORY_SHARE), FRAME_MEMORY_MAX) if mem > 0 else FRAME_MEMORY_MAX // 2
        k = min(k, max(1, budget // int(frame_bytes)))
    return max(1, k)


def _measured(fn: Callable):
    """fn() -> (its result, the peak bytes it allocated; 0 when tracemalloc is already in use)."""
    import tracemalloc
    if tracemalloc.is_tracing():
        return fn(), 0
    tracemalloc.start()
    try:
        out = fn()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return out, int(peak)


def render_many(r: "Renderer", jobs: Sequence[Tuple[View, int, int]], samples: int = 2, rig: str = "camera",
                transparent: bool = False, threads: Optional[int] = None,
                keep_alpha: bool = False) -> List[Tuple[np.ndarray, dict]]:
    """Render [(view, width, height)] -> [(rgba, info)] in the same order: the first alone (its
    memory measured), the rest on ``threads`` threads (default: frame_threads)."""
    jobs = list(jobs)
    if not jobs:
        return []

    def one(job):
        v, w, h = job
        return r.render(v, w, h, samples=samples, transparent=transparent, rig=rig, keep_alpha=keep_alpha)

    if threads is None and len(jobs) > 1:
        first, peak = _measured(lambda: one(jobs[0]))
        threads = frame_threads(len(jobs) - 1, peak if peak > 0 else 512 << 20)
    else:
        first = one(jobs[0])
    out = [first]
    rest = jobs[1:]
    if not rest:
        return out
    k = max(1, min(int(threads or 1), len(rest)))
    if k == 1:
        return out + [one(j) for j in rest]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=k, thread_name_prefix="c3d-render") as ex:
        out += list(ex.map(one, rest))
    return out


def _quiet(fn):
    """Run without numpy floating-point warnings: bad input (inf/NaN vertices, zero-area
    faces) is handled explicitly, and stray warnings would only print noise on stderr."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with np.errstate(all="ignore"):
            return fn(*args, **kwargs)
    return wrapper


def shadow_resolution(width: int, height: int, scene_radius: float = 0.0, focal_px: float = 0.0,
                      view_depth: float = 0.0) -> int:
    """Shadow-map size (512, 1024 or 2048) for a supersampled frame. With the output focal
    length and the view's typical depth: big enough that a map texel (the map spans the whole
    scene) covers about 1.5 output pixels there, so close-ups of one object in a big scene keep
    crisp shadows. Without them: by frame size. Small maps matter because turntables and
    sheets build one per frame."""
    m = max(int(width), int(height))
    need = 2048 if m > 1400 else (1024 if m > 800 else 512)
    if scene_radius > 0 and focal_px > 0 and view_depth > 0 and math.isfinite(view_depth):
        need = 2.0 * scene_radius * focal_px / (1.5 * view_depth)
    for res in (512, 1024):
        if need <= res:
            return res
    return 2048


def _object_boxes(names: Sequence[str], pos: np.ndarray, idx: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """World boxes of objects whose rows in ``pos`` are contiguous and in order (``idx`` =
    object index per row), ignoring non-finite rows. One pass, however many objects."""
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if not len(names) or not len(pos):
        return out
    counts = np.bincount(idx, minlength=len(names))
    nz = np.flatnonzero(counts > 0)
    starts = (np.cumsum(counts) - counts)[nz]
    fin = np.isfinite(pos).all(axis=1)[:, None]
    lo = np.minimum.reduceat(np.where(fin, pos, np.inf), starts, axis=0)
    hi = np.maximum.reduceat(np.where(fin, pos, -np.inf), starts, axis=0)
    for j, i in enumerate(nz):
        if np.isfinite(lo[j]).all():
            out[names[int(i)]] = (lo[j], hi[j])
    return out


def _vertex_normals(p: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals from valid faces only; NaN-safe (zero where undefined)."""
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    n[~np.isfinite(n).all(axis=1)] = 0.0
    idx = f.ravel()
    vn = np.zeros((len(p), 3))
    for c in range(3):
        vn[:, c] = np.bincount(idx, weights=np.repeat(n[:, c], 3), minlength=len(p))
    return vn


class MeshSet:
    """Every visible mesh, concatenated in world space."""

    def __init__(self, scene: Scene, mt: MaterialTable):
        objs = [o for o in scene.objects.values()
                if o.kind == "mesh" and o.visible and o.data is not None and o.data.n_verts and o.data.n_faces]
        any_col = any(o.data.colors is not None and len(o.data.colors) == o.data.n_verts for o in objs)
        any_uv = any(o.data.uvs is not None and len(o.data.uvs) == o.data.n_verts for o in objs)
        P, Nn, Cc, UV, Fc, Fm, Fs, Fo, Vo = [], [], [], [], [], [], [], [], []
        self.names: List[str] = []
        off = 0
        for o in objs:
            m = o.data
            nv = m.n_verts
            f = np.asarray(m.faces, dtype=np.int64).reshape(-1, 3)
            good = (f >= 0).all(axis=1) & (f < nv).all(axis=1)
            M = scene.world_matrix(o)
            A = M[:3, :3]
            p_obj = np.asarray(m.positions, dtype=np.float64).reshape(-1, 3)
            p = p_obj @ A.T + M[:3, 3]
            n = m.normals
            if n is None or len(n) != nv or not np.isfinite(n).all():
                n = _vertex_normals(p_obj, f[good])
            if np.linalg.det(A) < 0:  # mirrored: keep the winding (and face normals) outward
                f = f[:, [0, 2, 1]]
            try:
                nm = np.linalg.inv(A).T
            except np.linalg.LinAlgError:
                nm = np.eye(3)
            n = np.asarray(n, dtype=np.float64) @ nm.T
            ln = np.linalg.norm(n, axis=1, keepdims=True)
            n = (n / np.where(ln > 1e-12, ln, 1.0)).astype(np.float32)
            has_vc = m.colors is not None and len(m.colors) == nv
            slots = mt.slots(o, has_vc)
            fmi = m.face_materials
            if fmi is not None and len(fmi) == len(f) and len(slots) > 1:
                fmat = slots[np.clip(np.asarray(fmi, dtype=np.int64), 0, len(slots) - 1)]
            else:
                fmat = np.full(len(f), slots[0], dtype=np.int64)
            if not good.all():
                f, fmat = f[good], fmat[good]
            P.append(p)
            Nn.append(n)
            if any_col:
                Cc.append(np.asarray(m.colors, dtype=np.float32).reshape(nv, 4) if has_vc
                          else np.ones((nv, 4), dtype=np.float32))
            if any_uv:
                ok_uv = m.uvs is not None and len(m.uvs) == nv
                UV.append(np.asarray(m.uvs, dtype=np.float32).reshape(nv, 2) if ok_uv
                          else np.zeros((nv, 2), dtype=np.float32))
            Fc.append(f + off)
            Fm.append(fmat)
            Fs.append(np.full(len(f), bool(m.smooth)))
            Fo.append(np.full(len(f), len(self.names), dtype=np.int64))
            Vo.append(np.full(nv, len(self.names), dtype=np.int64))
            self.names.append(o.name)
            off += nv
        if Fc:
            self.pos = np.concatenate(P)
            self.nrm = np.concatenate(Nn)
            self.col = np.nan_to_num(np.concatenate(Cc)) if any_col else None
            self.uv = np.concatenate(UV) if any_uv else None
            self.faces = np.concatenate(Fc)
            self.fmat = np.concatenate(Fm)
            self.fsmooth = np.concatenate(Fs)
            self.fobj = np.concatenate(Fo)
            self.vobj = np.concatenate(Vo)
        else:
            self.pos = np.zeros((0, 3))
            self.nrm = np.zeros((0, 3), dtype=np.float32)
            self.col = None
            self.uv = None
            self.faces = np.zeros((0, 3), dtype=np.int64)
            self.fmat = np.zeros(0, dtype=np.int64)
            self.fsmooth = np.zeros(0, dtype=bool)
            self.fobj = np.zeros(0, dtype=np.int64)
            self.vobj = np.zeros(0, dtype=np.int64)
        if len(self.faces):
            p0, p1, p2 = (self.pos[self.faces[:, k]] for k in range(3))
            fn = np.cross(p1 - p0, p2 - p0)
            ln = np.linalg.norm(fn, axis=1, keepdims=True)
            ok = (ln[:, 0] > 0) & np.isfinite(ln[:, 0])
            fn = np.where(ok[:, None], fn / np.where(ok, ln[:, 0], 1.0)[:, None], np.array([0.0, 0.0, 1.0]))
            self.fnrm = fn.astype(np.float32)
        else:
            self.fnrm = np.zeros((0, 3), dtype=np.float32)
        self.n_objects = len(objs)
        self._shadow_tris = None

    @property
    def n_faces(self) -> int:
        return int(len(self.faces))

    def split(self, transparent: np.ndarray):
        tr = transparent[self.fmat] if len(self.fmat) else np.zeros(0, dtype=bool)
        self.opaque_faces = np.flatnonzero(~tr)
        self.transparent_faces = np.flatnonzero(tr)

    def shadow_tris(self) -> np.ndarray:
        if self._shadow_tris is None:
            self._shadow_tris = self.pos[self.faces[self.opaque_faces]]
        return self._shadow_tris


class Renderer:
    """Prepares a scene once (world-space geometry, materials, lights); renders any number
    of views of it."""

    @_quiet
    def __init__(self, scene: Scene):
        t0 = time.time()
        self.scene = scene
        self.mt = MaterialTable(scene)
        self.meshes = MeshSet(scene, self.mt)
        self.points = PointSet(scene, self.mt)
        self.splats = SplatSet(scene)
        self.mat = self.mt.arrays()
        self.meshes.split(self.mat["transparent"])
        self.center, self.radius, self.empty = bounding_sphere(scene)
        self.scene_lights = scene_lighting(scene, self.center)
        self.world = world_color(scene)
        self._shadows: Dict[tuple, Optional[ShadowMap]] = {}
        self._lock = threading.Lock()      # frames render on threads: guards the shadow-map cache
        self._boxes: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for names, pos, idx in ((self.meshes.names, self.meshes.pos, self.meshes.vobj),
                                (self.points.names, self.points.pos, self.points.obj)):
            self._boxes.update(_object_boxes(names, pos, idx))
        self.setup_seconds = time.time() - t0

    def _backdrop(self, name: str, eye: np.ndarray) -> bool:
        """Ground planes, walls and rooms around the camera: expected to run off the frame."""
        box = self._boxes.get(name)
        if box is None:
            return True
        lo, hi = box
        size = hi - lo
        if size.min() < 0.02 * max(size.max(), 1e-9):
            return True
        pad = 0.01 * size.max()
        return bool(((eye >= lo - pad) & (eye <= hi + pad)).all())

    def _cut_off(self, ids2d: np.ndarray, n_raster: int, src, eye, s: int) -> Dict[str, List[str]]:
        """Objects (not backdrops) touching each frame edge, from the id buffer."""
        out: Dict[str, List[str]] = {}
        ms, ps = self.meshes, self.points
        for edge, line in (("left", ids2d[:, 0]), ("right", ids2d[:, -1]), ("top", ids2d[0]), ("bottom", ids2d[-1])):
            names = []
            m = line[(line >= 0) & (line < n_raster)]
            if len(m):
                o, cnt = np.unique(ms.fobj[src[m]], return_counts=True)
                names += [ms.names[i] for i, c in zip(o, cnt) if c >= s]
            q = line[line >= n_raster]
            if len(q):
                o, cnt = np.unique(ps.obj[q - n_raster], return_counts=True)
                names += [ps.names[i] for i, c in zip(o, cnt) if c >= s]
            for nm in names:
                if not self._backdrop(nm, eye):
                    out.setdefault(nm, []).append(edge)
        return out

    @property
    def sphere(self):
        return self.center, self.radius, self.empty

    @_quiet
    def object_sphere(self, names: Sequence[str]):
        """Framing sphere (centre, radius, empty) of some objects only (to frame one object)."""
        return bounding_sphere(self.scene, set(names))

    @_quiet
    def view(self, name: str, size: int, frame: Optional[int] = None, sphere=None) -> Tuple[View, int, int]:
        """A named view (framed on ``sphere`` when given, else the whole scene) or 'camera'."""
        if sphere is None:
            return resolve_view(self.scene, name, size, frame, self.sphere)
        return resolve_view(self.scene, name, size, frame, sphere, scene_sphere=(self.center, self.radius))

    def lighting(self, view: View, rig: str = "camera") -> Lighting:
        if self.scene_lights is not None:
            return self.scene_lights
        if rig == "world":
            ref = named_view(self.scene, "three-quarter", 64, 64, self.sphere)
            return studio_lighting(ref.rotation, self.scene, world_fixed=True)
        return studio_lighting(view.rotation, self.scene)

    def _shadow_map(self, lt: Lighting, res: int) -> Optional[ShadowMap]:
        if lt.key < 0 or not len(self.meshes.opaque_faces):
            return None
        L = lt.lights[lt.key]
        key = (L.kind, tuple(np.round(L.direction, 6)), tuple(np.round(L.position, 6)), res)
        with self._lock:
            if key in self._shadows:
                return self._shadows[key]
            tris = self.meshes.shadow_tris()
        sm = ShadowMap(L, self.center, self.radius, tris, res)
        sm = sm if sm.valid else None
        if lt.world_fixed:
            with self._lock:
                if len(self._shadows) > 4:
                    self._shadows.clear()
                self._shadows[key] = sm
        return sm

    # ---------------- surfaces ----------------
    def _surface(self, tri: np.ndarray, b: np.ndarray, eye: np.ndarray):
        ms, mat = self.meshes, self.mat
        fv = ms.faces[tri]
        P = np.einsum("nk,nkj->nj", b.astype(np.float64), ms.pos[fv])
        Ng = ms.fnrm[tri]
        Ns = np.einsum("nk,nkj->nj", b, ms.nrm[fv])
        N = np.where(ms.fsmooth[tri][:, None], Ns, Ng)
        N = normalize_rows(N.astype(np.float32), Ng)
        V = normalize_rows((eye - P).astype(np.float32), N)
        flip = _dot(Ng, V) < 0          # back side seen: shade it as a front (double-sided)
        Ng = np.where(flip[:, None], -Ng, Ng)
        N = np.where(flip[:, None], -N, N)
        inv = _dot(N, Ng) < 0           # vertex normals that point inward
        N = np.where(inv[:, None], -N, N)
        m = ms.fmat[tri]
        base = mat["base"][m]
        alb = base[:, :3].copy()
        a = base[:, 3].copy()
        if ms.col is not None:
            use = mat["vc"][m]
            if use.any():
                vc = np.einsum("nk,nkj->nj", b, ms.col[fv])
                alb = np.where(use[:, None], alb * np.clip(vc[:, :3], 0.0, None), alb)
                a = np.where(use, a * np.clip(vc[:, 3], 0.0, 1.0), a)
        tex = mat["tex"][m]
        if ms.uv is not None and (tex >= 0).any():
            uv = np.einsum("nk,nkj->nj", b, ms.uv[fv])
            for t in np.unique(tex[tex >= 0]):
                k = np.flatnonzero(tex == t)
                smp = sample_texture(self.mt.textures[int(t)], uv[k])
                alb[k] *= smp[:, :3]
                a[k] *= smp[:, 3]
        return P, N, Ng, V, m, alb.astype(np.float32), a.astype(np.float32)

    def _shade_opaque(self, tri, b, eye, lt, shadow_fn):
        """-> (display colours, scene-linear colours, unlit mask) of opaque surface points."""
        P, N, Ng, V, m, alb, _a = self._surface(tri, b, eye)
        mat = self.mat
        mode = mat["mode"][m]
        emis = mat["emis"][m]
        lin = shade_surface(P, N, Ng, V, alb, mat["metal"][m], mat["rough"][m], emis, mode == MODE_TOON,
                            lt, shadow_fn)
        disp = tonemap(lin)
        unlit = mode == MODE_UNLIT
        if unlit.any():
            # unlit (glTF KHR_materials_unlit, Blender's unlit import) shows base colour x vertex
            # colours x texture as it is; emission is not added on top (the 'material ... unlit'
            # command stores the colour as emission too, which would double it)
            disp[unlit] = srgb_display(alb[unlit])
        return disp, lin, unlit

    def _transparent(self, cam, eye, W, H, f, near, far, depth, rgb, alpha, lin_buf, dref, lt,
                     shadow_fn, transparent_bg):
        """Glass and alpha < 1 surfaces in front of the opaque layer: every fragment is shaded,
        sorted by depth and composited front to back in linear light over what lies behind,
        then tone mapped. Updates rgb/alpha (display) in place; returns the triangles drawn."""
        ms, mat = self.meshes, self.mat
        tf = ms.transparent_faces
        sx, sy, sz, src_l, basis, n_full = _r.clip_project(cam[ms.faces[tf]], f, W / 2.0, H / 2.0, near, far)
        if not len(src_l):
            return 0
        src = tf[src_l]
        ts = _r.TriSetup(sx, sy, sz, W, H)
        single = ~mat["double"][ms.fmat[src]]
        if single.any():
            ts.ok &= ~(single & ~ts.front)
        pix, dep, rid = _r.raster_tris(ts, collect=True, eps=0.0, far=far, depth_limit=depth)
        if not len(pix):
            return 0
        npix = W * H
        order = _r.fragment_order(pix, dep)
        del dep
        C = np.zeros((npix, 3), dtype=np.float32)
        T = np.ones((npix, 3), dtype=np.float32)
        # shade and composite in chunks of the (pixel, depth) order: transmittance carries over
        # from one chunk to the next, so memory stays bounded however many layers overlap
        for c0 in range(0, len(order), SHADE_CHUNK):
            k = order[c0:c0 + SHADE_CHUNK]
            pk, rk = pix[k], rid[k]
            b = _r.barycentrics(ts, rk, pk)
            b = _r.source_barycentrics(b, rk, basis, n_full)
            P, N, Ng, V, m, alb, a = self._surface(src[rk], b, eye)
            mode = mat["mode"][m]
            emis = mat["emis"][m]
            rough = mat["rough"][m]
            e = np.zeros((len(m), 3), dtype=np.float32)
            tr = np.ones((len(m), 3), dtype=np.float32)
            g = np.flatnonzero(mode == MODE_GLASS)
            if len(g):
                e[g], tr[g] = shade_glass(P[g], N[g], Ng[g], V[g], alb[g], rough[g], emis[g], lt)
            o = np.flatnonzero(mode != MODE_GLASS)
            if len(o):
                lin = shade_surface(P[o], N[o], Ng[o], V[o], alb[o], mat["metal"][m][o], rough[o], emis[o],
                                    mode[o] == MODE_TOON, lt, shadow_fn)
                un = mode[o] == MODE_UNLIT
                if un.any():  # flat colour: the linear value tone mapping turns back into it
                    lin[un] = inverse_tonemap(srgb_display(alb[o][un]))
                e[o] = lin * a[o][:, None]
                tr[o] = (1.0 - a[o])[:, None]
            _r.composite_sorted(pk, e, tr, C, T)
        del order
        touched = np.zeros(npix, dtype=bool)
        touched[pix] = True
        p = np.flatnonzero(touched)
        seen = np.zeros(len(src), dtype=bool)
        seen[rid] = True
        del pix, rid, touched
        a0 = alpha[p]
        base = np.zeros((len(p), 3), dtype=np.float32)
        cov = a0 > 0
        if cov.any():
            pc = p[cov]
            bl = lin_buf[pc].copy()
            dr = dref[pc]
            if dr.any():
                bl[dr] = inverse_tonemap(rgb[pc[dr]])
            base[cov] = bl
        if transparent_bg:
            a_new = 1.0 - T[p].mean(axis=1) * (1.0 - a0)
            out = C[p] + T[p] * base
            rgb[p] = tonemap(out / np.maximum(a_new, 1e-4)[:, None])
            alpha[p] = a_new
        else:
            base[~cov] = self.world
            rgb[p] = tonemap(C[p] + T[p] * base)
            alpha[p] = 1.0
        return int(len(np.unique(src[seen])))

    # ---------------- one frame ----------------
    @_quiet
    def render(self, view: View, width: int, height: int, samples: int = 2, transparent: bool = False,
               rig: str = "camera", keep_alpha: bool = False) -> Tuple[np.ndarray, dict]:
        """Render one view -> (RGBA uint8 (height, width, 4), info). ``keep_alpha``: info['alpha']
        is the scene's coverage (float32 (height, width), 0-1) even on an opaque background."""
        t0 = time.time()
        width = int(max(1, width))
        height = int(max(1, height))
        s = int(max(1, min(4, samples)))
        while s > 1 and (width * s) * (height * s) > MAX_SS_PIXELS:
            s -= 1
        W, H = width * s, height * s
        npix = W * H
        f = view.focal_px(width, height) * s
        near = max(float(view.clip_start), 1e-6)
        far = float(view.clip_end) if math.isfinite(float(view.clip_end)) else np.inf
        eye = np.asarray(view.position, dtype=np.float64)
        ms = self.meshes
        lt = self.lighting(view, rig)
        keybuf = _r.new_keybuf(npix)
        n_raster, ts, src, basis, n_full, cam = 0, None, None, None, 0, None
        if ms.n_faces:
            cam = (ms.pos - eye) @ view.rotation
            opq = ms.opaque_faces
            if len(opq):
                sx, sy, sz, src_l, basis, n_full = _r.clip_project(cam[ms.faces[opq]], f, W / 2.0, H / 2.0, near, far)
                src = opq[src_l]
                ts = _r.TriSetup(sx, sy, sz, W, H)
                single = ~self.mat["double"][ms.fmat[src]]
                if single.any():
                    ts.ok &= ~(single & ~ts.front)
                _r.raster_tris(ts, keybuf=keybuf, far=far)
                n_raster = len(src)
        pinfo = {"budget_hit": False}
        pts_drawn = raster_points(self.points, view, W, H, f, keybuf, n_raster, near, far, info=pinfo) \
            if self.points.n else 0
        ids, depth = _r.unpack_keys(keybuf)
        del keybuf
        cut_off = self._cut_off(ids.reshape(H, W), n_raster, src, eye, s) if (n_raster or pts_drawn) else {}
        rgb = np.zeros((npix, 3), dtype=np.float32)
        alpha = np.zeros(npix, dtype=np.float32)
        has_glass = bool(ms.n_faces and len(ms.transparent_faces))
        lin_buf = np.zeros((npix, 3), dtype=np.float32) if has_glass else None
        dref = np.zeros(npix, dtype=bool) if has_glass else None  # display-referred pixels
        mesh_pix = np.flatnonzero((ids >= 0) & (ids < n_raster))
        shadow_fn = None
        tris_seen = 0
        if len(mesh_pix) or has_glass:
            vd = float(np.median(depth[mesh_pix[::max(1, len(mesh_pix) // 4096)]])) if len(mesh_pix) else 0.0
            sm = self._shadow_map(lt, shadow_resolution(W, H, self.radius, f / s, vd))
            shadow_fn = sm.visibility if sm is not None else None
        if len(mesh_pix):
            for c0 in range(0, len(mesh_pix), SHADE_CHUNK):
                pix = mesh_pix[c0:c0 + SHADE_CHUNK]
                rid = ids[pix]
                b = _r.barycentrics(ts, rid, pix)
                b = _r.source_barycentrics(b, rid, basis, n_full)
                disp, lin, unlit = self._shade_opaque(src[rid], b, eye, lt, shadow_fn)
                rgb[pix] = disp
                if has_glass:
                    lin_buf[pix] = lin
                    dref[pix[unlit]] = True
            alpha[mesh_pix] = 1.0
            tris_seen = int(len(np.unique(src[ids[mesh_pix]])))
        if pts_drawn:
            pp = np.flatnonzero(ids >= n_raster)
            rgb[pp] = srgb_display(self.points.col[ids[pp] - n_raster])
            alpha[pp] = 1.0
            if has_glass:
                dref[pp] = True
        n_glass = 0
        if has_glass:
            n_glass = self._transparent(cam, eye, W, H, f, near, far, depth, rgb, alpha, lin_buf, dref, lt,
                                        shadow_fn, bool(transparent))
            del lin_buf, dref
        rgb_pm = rgb * alpha[:, None]
        rgb_pm = _r.downsample(rgb_pm.reshape(H, W, 3), s).astype(np.float32)
        alpha = _r.downsample(alpha.reshape(H, W), s).astype(np.float32)
        sinfo = {"splats_drawn": 0, "budget_hit": False}
        if self.splats.n:
            dl = _r.downsample_depth(depth.reshape(H, W), s)
            rgb_pm, alpha, sinfo = render_splats(self.splats, view, width, height, f / s, rgb_pm, alpha, dl)
        alpha = np.clip(alpha, 0.0, 1.0)
        if transparent:
            out = np.where(alpha[..., None] > 1e-6, rgb_pm / np.maximum(alpha, 1e-6)[..., None], 0.0)
            a_out = alpha
        else:
            bg = tonemap(self.world[None, :])[0]
            out = rgb_pm + bg[None, None, :] * (1.0 - alpha)[..., None]
            a_out = np.ones_like(alpha)
        rgba = np.empty((height, width, 4), dtype=np.uint8)
        rgba[..., :3] = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
        rgba[..., 3] = np.clip(a_out * 255.0 + 0.5, 0, 255).astype(np.uint8)
        cov = alpha > 0.5
        coverage = float(alpha.mean())
        edges = []
        if cov.any():
            for name, line in (("top", cov[0, :]), ("bottom", cov[-1, :]), ("left", cov[:, 0]), ("right", cov[:, -1])):
                if line.mean() > 0.02:
                    edges.append(name)
        lum = out @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        brightness = float(lum[cov].mean()) if cov.any() else 0.0
        info = {"view": view.name, "width": width, "height": height, "samples": s,
                "seconds": round(time.time() - t0, 3), "coverage": round(coverage, 4), "edges": edges,
                "cut_off": cut_off,
                "brightness": round(brightness, 3), "tris": int(ms.n_faces), "tris_seen": tris_seen,
                "glass_tris": n_glass, "points": int(pts_drawn), "splats": int(sinfo["splats_drawn"]),
                "splat_budget_hit": bool(sinfo["budget_hit"]), "point_budget_hit": bool(pinfo["budget_hit"]),
                "lights": lt.source,
                "empty": bool(self.empty), "note": view.note, "frame": view.frame}
        if keep_alpha:
            info["alpha"] = alpha
        return rgba, info


# --------------------------------------------------------------------------
# convenience API
# --------------------------------------------------------------------------

def render_image(scene: Scene, view: str = "three-quarter", size: int = 512, samples: int = 2,
                 transparent: bool = False, frame: Optional[int] = None,
                 renderer: Optional[Renderer] = None, sphere=None) -> Tuple[np.ndarray, dict]:
    """Render one named view (or 'camera') -> (RGBA uint8 array, info dict). ``sphere``
    (centre, radius, empty), e.g. ``Renderer.object_sphere(['rock'])``, frames named views
    on it instead of the whole scene."""
    r = renderer or Renderer(scene)
    v, w, h = r.view(view, size, frame, sphere)
    rig = "world" if v.name == "camera" else "camera"
    return r.render(v, w, h, samples=samples, transparent=transparent, rig=rig)


def save_image(rgba: np.ndarray, path: str) -> str:
    """Write PNG (RGB when fully opaque, else RGBA), JPEG or WebP by extension."""
    from PIL import Image
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    ext = os.path.splitext(path)[1].lower()
    img = Image.fromarray(np.ascontiguousarray(rgba), "RGBA")
    opaque = bool((rgba[..., 3] == 255).all())
    if ext in (".jpg", ".jpeg"):
        img.convert("RGB").save(path, quality=92)
    elif ext == ".webp":
        (img.convert("RGB") if opaque else img).save(path, quality=90)
    else:
        (img.convert("RGB") if opaque else img).save(path)
    return path


def _font(px: int):
    from PIL import ImageFont
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ("Inter-Bold.ttf", "Inter-Regular.ttf"):
        p = os.path.join(here, "assets", "fonts", name)
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, px)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=px)
    except TypeError:
        return ImageFont.load_default()


def label_image(rgba: np.ndarray, text: str) -> np.ndarray:
    """Small label in the top-left corner (white on a dark box)."""
    from PIL import Image, ImageDraw
    img = Image.fromarray(rgba, "RGBA")
    h = rgba.shape[0]
    px = max(10, int(round(h / 22)))
    font = _font(px)
    draw = ImageDraw.Draw(img, "RGBA")
    pad = max(2, px // 4)
    try:
        x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
    except AttributeError:
        x0, y0, x1, y1 = 0, 0, px * len(text) // 2, px
    draw.rectangle([pad, pad, pad + (x1 - x0) + 2 * pad, pad + (y1 - y0) + 2 * pad], fill=(0, 0, 0, 150))
    draw.text((2 * pad - x0, 2 * pad - y0), text, fill=(255, 255, 255, 255), font=font)
    return np.asarray(img).copy()


def contact_sheet(scene: Scene, size: int = 768, samples: int = 2, renderer: Optional[Renderer] = None,
                  views: Sequence[str] = SHEET_VIEWS, labels: bool = True, sphere=None) -> Tuple[np.ndarray, dict]:
    """2x2 sheet of front, right, top and three-quarter views (each size/2), labelled.
    ``sphere`` frames every tile on it (one object) instead of the whole scene."""
    r = renderer or Renderer(scene)
    tile = max(16, int(size) // 2)
    sheet = np.zeros((tile * 2, tile * 2, 4), dtype=np.uint8)
    infos = []
    whole = None if sphere is None else (r.center, r.radius)
    names = list(views[:4])
    jobs = [(named_view(scene, name, tile, tile, r.sphere if sphere is None else sphere, whole), tile, tile)
            for name in names]
    for i, (name, (img, info)) in enumerate(zip(names, render_many(r, jobs, samples=samples, rig="camera"))):
        if labels:
            img = label_image(img, name)
        y, x = divmod(i, 2)
        sheet[y * tile:(y + 1) * tile, x * tile:(x + 1) * tile] = img
        infos.append(info)
    line = np.array([40, 40, 44, 255], dtype=np.uint8)
    sheet[tile - 1:tile + 1, :] = line
    sheet[:, tile - 1:tile + 1] = line
    return sheet, {"tiles": infos, "tile": tile, "coverage": round(float(np.mean([i["coverage"] for i in infos])), 4)}


# --------------------------------------------------------------------------
# the photo view: does a photo result still look like its picture?
# --------------------------------------------------------------------------

PHOTO_SHEET = ("front", "right", "top", "three-quarter", "photo", "picture")
BAR = (40, 40, 44)            # letterbox bars and sheet lines


def photo_picture(scene: Scene, obj) -> Optional[np.ndarray]:
    """The picture an object was made from as RGBA uint8 (a removed background is transparent):
    the image stored with its photo mesh (meta['photo']['image']), else one stored with another
    object made from the same photo file. None when the scene holds none."""
    ph = obj.meta.get("photo") if isinstance(getattr(obj, "meta", None), dict) else None
    if not isinstance(ph, dict):
        return None
    keys = [ph.get("image")]
    src = ph.get("source")
    if src:
        for o in scene.objects.values():
            p = o.meta.get("photo") if isinstance(o.meta, dict) else None
            if isinstance(p, dict) and p.get("image") and p.get("source") == src:
                keys.append(p.get("image"))
    for k in keys:
        entry = scene.images.get(k) if isinstance(k, str) else None
        if not entry:
            continue
        try:
            import io
            from PIL import Image
            im = Image.open(io.BytesIO(entry[0]))
            im.load()
            return np.asarray(im.convert("RGBA")).copy()
        except Exception:
            continue
    return None


def _resized(rgba: np.ndarray, w: int, h: int) -> np.ndarray:
    from PIL import Image
    box = getattr(getattr(Image, "Resampling", Image), "BOX", 4)
    return np.asarray(Image.fromarray(np.ascontiguousarray(rgba), "RGBA").resize((int(w), int(h)), box))


def _inner(m: np.ndarray) -> np.ndarray:
    """A mask without its one-pixel rim (anti-aliased edges); the mask itself when that leaves nothing."""
    out = m.copy()
    out[1:] &= m[:-1]
    out[:-1] &= m[1:]
    out[:, 1:] &= m[:, :-1]
    out[:, :-1] &= m[:, 1:]
    return out if out.any() else m


def photo_check(rgba: np.ndarray, alpha: np.ndarray, picture: np.ndarray) -> dict:
    """How well a photo-view render reproduces its picture: 'covered' = share of the picture's
    kept pixels the render covers; 'colour' = mean RGB difference (0-1) where both show
    something. One-pixel rims (anti-aliasing, rounding of the picture's size) do not count.
    A good photo result: covered near 1, colour near 0."""
    h, w = alpha.shape[:2]
    pic = _resized(picture, w, h).astype(np.float32) / 255.0
    kept = _inner(pic[..., 3] > 0.5)
    cov = np.asarray(alpha) > 0.5
    both = kept & cov
    covered = float(both.sum()) / max(int(kept.sum()), 1)
    both = both & _inner(cov)
    colour = float(np.abs(rgba[..., :3].astype(np.float32) / 255.0 - pic[..., :3])[both].mean()) if both.any() else 1.0
    return {"covered": round(covered, 4), "colour": round(colour, 4), "kept_pixels": int(kept.sum())}


def photo_check_line(check: Optional[dict]) -> str:
    if not check:
        return ""
    return (f"photo check: covers {round(100 * check['covered'])}% of the picture, colours "
            f"{round(100 * check['colour'])}% off")


def _fit_tile(img: np.ndarray, tile: int) -> np.ndarray:
    """An image (any shape) letterboxed into a tile x tile square."""
    h, w = img.shape[:2]
    k = tile / float(max(h, w))
    nw, nh = max(1, int(round(w * k))), max(1, int(round(h * k)))
    small = img if (nw, nh) == (w, h) else _resized(img, nw, nh)
    out = np.empty((tile, tile, 4), dtype=np.uint8)
    out[..., :3] = BAR
    out[..., 3] = 255
    y0, x0 = (tile - nh) // 2, (tile - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    return out


def photo_sheet(scene: Scene, size: int = 768, samples: int = 2, renderer: Optional[Renderer] = None,
                sphere=None, name: Optional[str] = None, labels: bool = True) -> Tuple[np.ndarray, dict]:
    """3x2 sheet (tiles size/2): front, right, top / three-quarter, photo (seen from the photo's
    own camera) and picture (the photo itself, when the scene stores it), labelled, plus
    info['photo'] (photo_check). ``name``: the object whose photo camera to use (default the
    first made by 'photo'); C3DError when no object came from a photo."""
    r = renderer or Renderer(scene)
    tile = max(16, int(size) // 2)
    pv, p_w, p_h = photo_view(scene, tile, name, sphere=(r.center, r.radius))
    whole = None if sphere is None else (r.center, r.radius)
    jobs = [(named_view(scene, n, tile, tile, r.sphere if sphere is None else sphere, whole), tile, tile)
            for n in SHEET_VIEWS] + [(pv, p_w, p_h)]
    done = render_many(r, jobs, samples=samples, rig="camera", keep_alpha=True)
    src = scene.objects[pv.meta["object"]]
    pic = photo_picture(scene, src)
    check = photo_check(done[-1][0], done[-1][1]["alpha"], pic) if pic is not None else None
    bg = np.round(tonemap(r.world[None, :])[0] * 255.0)
    tiles = [img for img, _ in done[:4]] + [_fit_tile(done[-1][0], tile)]
    if pic is not None:
        a = pic[..., 3:4].astype(np.float32) / 255.0
        flat = np.empty_like(pic)
        flat[..., :3] = np.clip(pic[..., :3] * a + bg * (1.0 - a) + 0.5, 0, 255).astype(np.uint8)
        flat[..., 3] = 255
        tiles.append(_fit_tile(flat, tile))
    else:
        blank = np.empty((tile, tile, 4), dtype=np.uint8)
        blank[..., :3] = BAR
        blank[..., 3] = 255
        tiles.append(blank)
    names = list(PHOTO_SHEET[:5]) + ["picture" if pic is not None else "no picture stored"]
    sheet = np.zeros((tile * 2, tile * 3, 4), dtype=np.uint8)
    for i, (img, label) in enumerate(zip(tiles, names)):
        if labels:
            img = label_image(img, label)
        y, x = divmod(i, 3)
        sheet[y * tile:(y + 1) * tile, x * tile:(x + 1) * tile] = img
    line = np.array(BAR + (255,), dtype=np.uint8)
    sheet[tile - 1:tile + 1, :] = line
    sheet[:, tile - 1:tile + 1] = line
    sheet[:, 2 * tile - 1:2 * tile + 1] = line
    infos = [info for _, info in done]
    for i in infos:
        i.pop("alpha", None)
    return sheet, {"tiles": infos, "tile": tile, "object": src.name, "photo": check,
                   "coverage": round(float(np.mean([i["coverage"] for i in infos[:4]])), 4),
                   "photo_coverage": infos[-1]["coverage"], "note": pv.note}


def turntable_frames(scene: Scene, frames: int = 24, size: int = 384, samples: int = 2,
                     renderer: Optional[Renderer] = None, elevation: Optional[float] = None,
                     sphere=None) -> Tuple[List[np.ndarray], dict]:
    """A full orbit starting at the three-quarter view; the object turns counter-clockwise
    (seen from above) under fixed studio lights, like a real turntable. ``sphere`` orbits
    that (one object) instead of the whole scene."""
    r = renderer or Renderer(scene)
    az0, el0 = NAMED["three-quarter"]
    el = el0 if elevation is None else float(elevation)
    c, rad = (r.center, r.radius) if sphere is None else (sphere[0], sphere[1])
    whole = None if sphere is None else (r.center, r.radius)
    n = int(frames)
    jobs = [(orbit_view(c, rad, az0 - 360.0 * k / n, el, size, size, name="turntable", scene_sphere=whole),
             size, size) for k in range(n)]
    done = render_many(r, jobs, samples=samples, rig="camera")
    out = [img for img, _ in done]
    infos = [info for _, info in done]
    return out, {"frames": n, "coverage": round(float(np.mean([i["coverage"] for i in infos])), 4) if infos else 0.0}


def camera_animation_frames(scene: Scene, every: int = 2, size: int = 384, samples: int = 2,
                            renderer: Optional[Renderer] = None, max_frames: int = 150):
    """Frames of the active camera's animation, every ``every`` scene frames.
    Returns (images, scene frame numbers, info); info['every'] may be raised to keep under
    ``max_frames``."""
    r = renderer or Renderer(scene)
    first, count = camera_frames(scene)
    every = max(1, int(every))
    if count == 0:
        return [], [], {"every": every, "count": 0}
    raised = False
    while (count + every - 1) // every > max_frames:
        every += 1
        raised = True
    nums = [first + i for i in range(0, count, every)]
    jobs = [r.view("camera", size, fr) for fr in nums]
    out = [img for img, _ in render_many(r, jobs, samples=samples, rig="world")]
    w, h = (jobs[-1][1], jobs[-1][2]) if jobs else (None, None)
    return out, nums, {"every": every, "raised": raised, "count": count, "width": w, "height": h}


def save_animation(frames: Sequence[np.ndarray], path: str, duration_ms: float) -> str:
    """Animated GIF (shared palette, dithered) or WebP, looping forever."""
    from PIL import Image
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    ext = os.path.splitext(path)[1].lower()
    imgs = [Image.fromarray(np.ascontiguousarray(f[..., :3]), "RGB") for f in frames]
    if not imgs:
        raise ValueError("no frames")
    dur = int(max(20, round(duration_ms)))
    if ext == ".webp":
        imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=dur, loop=0, quality=80, method=4)
        return path
    step = max(1, len(frames) // 8)
    sample = [f[::2, ::2, :3] for f in list(frames)[::step][:8]]
    pal = Image.fromarray(np.ascontiguousarray(np.concatenate(sample, axis=0)), "RGB").quantize(
        colors=255, method=Image.Quantize.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.Dither.FLOYDSTEINBERG) for im in imgs]
    q[0].save(path, save_all=True, append_images=q[1:], duration=dur, loop=0, optimize=False, disposal=1)
    return path

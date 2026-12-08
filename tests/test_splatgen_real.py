"""splatgen with the real depth models on Blender renders with exact depth (docs/photo-validation.md).

Skipped unless the weights and the test renders are on this machine:
  models  $SPLATGEN_TEST_MODELS or /Volumes/Extreme SSD/Chimera3D_SSD/models (da3-small, da2-small, moge2-vits)
  renders $SPLATGEN_TEST_ASSETS or /Volumes/Extreme SSD/Chimera3D_SSD/test_assets
          test_photo.png (room: wall, floor, objects; no sky) and sky_figure.png (figure, tree, hills, sky),
          each with <name>_depth.npy (planar depth in metres, 0 = sky) and <name>_meta.json (fx, fy, cx, cy).
Thresholds have a margin over the values measured on 2026-12-06 (the doc's tables).
"""
import json
import math
import os
import sys
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUG = os.path.join(ROOT, "plugins", "splatgen")
if PLUG not in sys.path:
    sys.path.insert(0, PLUG)

from splatgen import build as B  # noqa: E402
from splatgen import depth as D  # noqa: E402
from splatgen import geometry as G  # noqa: E402
from splatgen import image_io  # noqa: E402
from splatgen import models as M  # noqa: E402

MODELS = os.environ.get("SPLATGEN_TEST_MODELS") or "/Volumes/Extreme SSD/Chimera3D_SSD/models"
ASSETS = os.environ.get("SPLATGEN_TEST_ASSETS") or "/Volumes/Extreme SSD/Chimera3D_SSD/test_assets"
KEYS = {"da3": "da3-small", "da2": "da2-small", "moge": "moge2-vits"}


def _have(short):
    return os.path.isdir(MODELS) and M.installed(KEYS[short], MODELS)


def _asset(name):
    p = os.path.join(ASSETS, f"{name}.png")
    if not (os.path.isfile(p) and os.path.isfile(os.path.join(ASSETS, f"{name}_depth.npy"))):
        pytest.skip(f"no {name} render in {ASSETS}")
    img, _ = image_io.load_image(p)
    gt = np.load(os.path.join(ASSETS, f"{name}_depth.npy")).astype(np.float64)
    meta = json.load(open(os.path.join(ASSETS, f"{name}_meta.json")))
    return p, img, gt, meta


def needs(short):
    return pytest.mark.skipif(not _have(short), reason=f"{short} weights not installed in {MODELS}")


@pytest.fixture(autouse=True)
def _real_depth(monkeypatch):
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", None)
    monkeypatch.delenv(D.ENV_FAKE, raising=False)
    monkeypatch.delenv(D.ENV_EP, raising=False)


_CACHE = {}


def estimate(short, name, detail="normal"):
    """One estimate per (model, picture, detail) for the whole module."""
    k = (short, name, detail)
    if k not in _CACHE:
        _, img, _, _ = _asset(name)
        _CACHE[k] = D.estimate(img, model=short, detail=detail, models_dir=MODELS)
    return _CACHE[k]


def scores(res, gt):
    m = res.valid & (gt > 0) & (res.depth > 0)
    p, g = res.depth[m].astype(np.float64), gt[m]
    p = p * np.median(g) / np.median(p)                       # median scaling
    absrel = float(np.mean(np.abs(p - g) / g))
    d1 = float(np.mean(np.maximum(p / g, g / p) < 1.25))
    A = np.stack([1.0 / res.depth[m], np.ones(m.sum())], 1)   # scale + shift in inverse depth (relative models)
    (a, b), *_ = np.linalg.lstsq(A, 1.0 / g, rcond=None)
    inv = np.maximum(a / res.depth[m] + b, 1e-6)
    absrel_inv = float(np.mean(np.abs(1.0 / inv - g) / g))
    return absrel, d1, absrel_inv


# --------------------------------------------------------------------------------------------- depth accuracy
# measured (normal detail): AbsRel / delta1 after median scaling: da3 0.085 / 0.880, da2 0.165 / 0.628 (shape
# 0.031 after scale+shift in inverse depth), moge 0.045 / 0.997; fov: da3 51.7, moge 57.1 (true 54.4)
@pytest.mark.parametrize("short, max_absrel, min_d1, max_fov_err", [("da3", 0.15, 0.75, 6.0),
                                                                    ("da2", 0.25, 0.5, 99.0),
                                                                    ("moge", 0.08, 0.95, 6.0)])
def test_depth_matches_the_ground_truth_room(short, max_absrel, min_d1, max_fov_err):
    if not _have(short):
        pytest.skip(f"{short} weights not installed")
    _, img, gt, meta = _asset("test_photo")
    res = estimate(short, "test_photo")
    assert res.depth.shape == gt.shape and res.valid.mean() > 0.99
    absrel, d1, absrel_inv = scores(res, gt)
    assert absrel < max_absrel and d1 > min_d1
    assert absrel_inv < 0.06                                  # the relative structure is right for all three
    true_fov = math.degrees(2 * math.atan(gt.shape[1] / 2 / meta["fx"]))
    assert abs(res.fov()[0] - true_fov) < max_fov_err
    near = gt < np.percentile(gt, 10)                         # the floor at the bottom is nearer than the wall
    far = gt > np.percentile(gt, 90)
    assert np.median(res.depth[near]) < np.median(res.depth[far])


@pytest.mark.parametrize("short", ["da3", "da2", "moge"])
def test_a_room_has_no_sky(short):
    """DA2's old rule (disparity < 5% of its 99th percentile) removed the far wall of this room as sky (48%)."""
    if not _have(short):
        pytest.skip(f"{short} weights not installed")
    res = estimate(short, "test_photo")
    sky = (res.sky if res.sky is not None else np.zeros(res.depth.shape, bool)) | ~res.valid
    assert sky.mean() < 0.01


@pytest.mark.parametrize("short, min_iou", [("da2", 0.95), ("moge", 0.95)])
def test_sky_masks_match_the_true_sky(short, min_iou):
    if not _have(short):
        pytest.skip(f"{short} weights not installed")
    _, img, gt, _ = _asset("sky_figure")
    res = estimate(short, "sky_figure")
    pred = (res.sky if res.sky is not None else np.zeros(gt.shape, bool)) | ~res.valid
    true = gt <= 0
    iou = (pred & true).sum() / max((pred | true).sum(), 1)
    assert iou > min_iou


@needs("da3")
def test_da3_removes_the_sky_and_far_backdrop_but_keeps_the_subject():
    """DA3-Small has no sky head: it rates sky and far hills both at confidence 1.0, so both go; the figure,
    the tree and the near ground stay."""
    _, img, gt, _ = _asset("sky_figure")
    res = estimate("da3", "sky_figure")
    pred = (res.sky if res.sky is not None else np.zeros(gt.shape, bool)) | ~res.valid
    assert pred[gt <= 0].mean() > 0.95                        # the sky is gone
    near = (gt > 0) & (gt < 15)
    assert pred[near].mean() < 0.05                           # the figure, the rock, the tree and the ground stay


@needs("da2")
def test_da2_far_near_follows_the_sky():
    """DA2 guesses far/near: 2 without sky (the room is 3.0, the old fixed 8 made flat pictures deep), 8 with."""
    room, sky = estimate("da2", "test_photo"), estimate("da2", "sky_figure")
    assert room.info.get("far_near") == D.DA2_FAR_NO_SKY and sky.info.get("far_near") == D.DA2_FAR


# --------------------------------------------------------------------------------------------- 3D results
def _camera_coverage(gen, obj, kept_alpha):
    """Share of the kept photo pixels the object covers, rendered from the photo camera."""
    from chimera3d.render import Renderer
    from chimera3d.render.views import View
    from chimera3d.scene import Mesh, Obj, Scene, Splats
    sc = Scene()
    if obj == "mesh":
        m = gen.mesh
        sc.add(Obj(name="m", kind="mesh", data=Mesh(positions=m.positions, faces=m.faces, colors=m.colors)))
    else:
        s = gen.splats
        sc.add(Obj(name="s", kind="splats", data=Splats(positions=s.positions, scales=s.scales,
                                                          rotations=s.rotations, colors=s.colors,
                                                          opacities=s.opacities)))
    H, W = kept_alpha.shape
    R = np.stack([np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, -1.0, 0])], axis=1)
    lens = 18.0 / math.tan(math.radians(gen.fov[0]) / 2)
    v = View(name="photo", position=np.asarray(gen.camera, float), rotation=R, lens_mm=lens, clip_start=1e-3,
             clip_end=1e5)
    img, _ = Renderer(sc).render(v, W, H, samples=1, transparent=True)
    keep = kept_alpha > 127
    return float(((img[..., 3] > 127) & keep).sum() / max(keep.sum(), 1))


@pytest.mark.parametrize("short", ["da3", "da2", "moge"])
def test_photo_to_3d_looks_like_the_photo_and_has_no_rubber_sheets(short):
    if not _have(short):
        pytest.skip(f"{short} weights not installed")
    _, img, gt, _ = _asset("test_photo")
    res = estimate(short, "test_photo")
    gen = B.generate(img, "all", result=res)
    m = gen.mesh
    assert 50_000 < m.n <= 65_535 and len(m.faces) > 100_000
    rel = (m.positions - gen.camera) / gen.scale
    zz = rel[:, 1][m.faces]
    assert (zz.max(1) / zz.min(1)).max() < 1.15               # nothing stretched between objects and the wall
    small = np.asarray(gen.photo)[::2, ::2, 3]                # kept pixels at half size
    assert _camera_coverage(gen, "mesh", small) > 0.98        # no outlines: the old edge cut gave 0.95
    assert _camera_coverage(gen, "splats", small) > 0.99
    lo, hi = gen.bbox
    ext = hi - lo
    assert ext.max() == pytest.approx(2.0, rel=1e-3) and lo[2] == pytest.approx(0.0, abs=1e-4)
    assert ext[1] <= min(ext[0], ext[2]) * 1.02               # Mixxer: no deeper than wide and high
    assert gen.camera[1] < lo[1]
    top = rel[:, 2] > np.percentile(rel[:, 2], 90)            # the photo's top rows are up (+Z) ...
    assert np.median(rel[top, 1]) > np.median(rel[:, 1])      # ... and far (the wall): nearer = smaller Y
    fn = np.cross(m.positions[m.faces[:, 1]] - m.positions[m.faces[:, 0]],
                  m.positions[m.faces[:, 2]] - m.positions[m.faces[:, 0]])
    assert (fn[:, 1] < 0).mean() > 0.95                        # front faces toward -Y


@needs("moge")
def test_a_floating_ring_survives():
    """MoGe: the torus in front of the wall was deleted as a 1.3% 'island' once its rim pixels were cut."""
    _, img, gt, _ = _asset("test_photo")
    res = estimate("moge", "test_photo")
    gen = B.generate(img, "mesh", result=res, depth="real")
    rel = (gen.mesh.positions - gen.camera) / gen.scale
    u = res.fx * rel[:, 0] / rel[:, 1] + res.cx
    v = res.fy * -rel[:, 2] / rel[:, 1] + res.cy
    ring = (u > 140) & (u < 250) & (v > 160) & (v < 280)       # the torus' box in the 768 x 512 render
    wall = np.median(rel[ring, 1])
    assert ((rel[ring, 1] < 0.85 * wall)).sum() > 300           # torus vertices well in front of the wall


@needs("da3")
def test_cpu_speed_and_session_reuse():
    _, img, _, _ = _asset("test_photo")
    D.estimate(img, model="da3", models_dir=MODELS)
    t = time.time()
    res = D.estimate(img, model="da3", models_dir=MODELS)
    assert time.time() - t < 3.0 and res.info.get("provider") == "cpu"   # 0.09 s on an M4 Pro


@needs("da3")
def test_photo_command_exports_for_mixxer_and_blender(c3d, tmp_path, monkeypatch):
    from chimera3d.io import load_file
    monkeypatch.setenv("CHIMERA3D_MODELS", MODELS)
    p, _, _, _ = _asset("test_photo")
    ok, res = c3d(f'photo "{p}" all --name room')
    assert ok, res
    d = res[0]["data"]
    assert d["mesh_verts"] <= 65_535 and d["point_count"] > 100_000 and d["splat_count"] > 100_000
    ok, res = c3d(f'export "{tmp_path / "room__mesh.glb"}" mixxer --obj room')
    assert ok, res
    glb = tmp_path / "room__mesh.glb"
    assert glb.stat().st_size < 30e6
    sc = load_file(str(glb))
    meshes = [o for o in sc.objects.values() if o.kind == "mesh"]
    assert len(meshes) == 1 and 0 < meshes[0].data.n_verts <= 65_535 and meshes[0].data.n_faces > 100_000
    for fmt in ("ply", "spz"):
        ok, res = c3d(f'export "{tmp_path / ("room_splats." + fmt)}" blender --obj room_splats --format {fmt}')
        assert ok, res
        assert (tmp_path / f"room_splats.{fmt}").stat().st_size < 30e6

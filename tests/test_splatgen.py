"""splatgen: photo -> depth -> points / splats / depth mesh (plugins/splatgen).

Everything here runs without model weights: depth comes from injected analytic backends or fake
onnxruntime sessions, and downloads are mocked. One smoke test runs the real models when they are installed.
"""
import gzip
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import urllib.error
import urllib.request

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUG = os.path.join(ROOT, "plugins", "splatgen")
if PLUG not in sys.path:
    sys.path.insert(0, PLUG)

import splatgen  # noqa: E402
from splatgen import build as B  # noqa: E402
from splatgen import depth as D  # noqa: E402
from splatgen import formats as F  # noqa: E402
from splatgen import geometry as G  # noqa: E402
from splatgen import models as M  # noqa: E402


# --------------------------------------------------------------------------------------------- helpers
def photo(h=72, w=96, alpha=None):
    """Deterministic colourful uint8 RGB(A) picture."""
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([(xx * 255 // max(w - 1, 1)), (yy * 255 // max(h - 1, 1)), ((xx + yy) % 64) * 4], -1)
    img = img.astype(np.uint8)
    if alpha is not None:
        img = np.concatenate([img, np.asarray(alpha, np.uint8)[..., None]], -1)
    return img


def fixed_backend(depth_fn, fov=60.0):
    """Backend whose depth is depth_fn(h, w, fx, fy, cx, cy) -> (h, w) for a pinhole of the given fov."""
    def fn(rgb):
        h, w = rgb.shape[:2]
        fx, fy, cx, cy = G.intrinsics_from_fov(w, h, fov)
        return {"depth": depth_fn(h, w, fx, fy, cx, cy), "fx": fx, "fy": fy, "cx": cx, "cy": cy}
    return fn


def plane(z=2.0, fov=60.0):
    return fixed_backend(lambda h, w, *k: np.full((h, w), z, np.float32), fov)


def tilted_plane(n_cv=(0.3, -0.5, -1.0), through=2.0, fov=60.0):
    n = np.asarray(n_cv, float) / np.linalg.norm(n_cv)
    c = n[2] * through                                     # plane n.X = c through (0, 0, through)

    def d(h, w, fx, fy, cx, cy):
        rx = ((np.arange(w) + 0.5 - cx) / fx)[None, :]
        ry = ((np.arange(h) + 0.5 - cy) / fy)[:, None]
        return (c / (n[0] * rx + n[1] * ry + n[2])).astype(np.float32)
    return fixed_backend(d, fov), n


def step(z1=1.0, z2=2.0, fov=60.0):
    def d(h, w, *k):
        z = np.full((h, w), z1, np.float32)
        z[:, w // 2:] = z2
        return z
    return fixed_backend(d, fov)


def sphere(rgb):
    return D.synthetic_depth(rgb, "sphere")


def write_png(path, arr):
    from PIL import Image
    Image.fromarray(np.asarray(arr, np.uint8)).save(path)
    return str(path)


@pytest.fixture
def no_models(tmp_path, monkeypatch):
    """Guarantee 'no weights installed' and no fake depth, whatever this machine has."""
    d = tmp_path / "nomodels"
    d.mkdir()
    monkeypatch.setenv("CHIMERA3D_MODELS", str(d))
    monkeypatch.delenv(D.ENV_FAKE, raising=False)
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", None)
    return str(d)


# --------------------------------------------------------------------------------------------- geometry
def test_plane_unprojects_to_plane_of_right_size():
    w, h, z, fov = 160, 120, 2.0, 60.0
    fx, fy, cx, cy = G.intrinsics_from_fov(w, h, fov)
    P = G.unproject(np.full((h, w), z), fx, fy, cx, cy)
    assert np.allclose(P[..., 2], z)
    half = z * math.tan(math.radians(fov / 2))               # half width of the view at depth z
    assert P[..., 0].max() - P[..., 0].min() == pytest.approx(2 * half * (w - 1) / w, rel=1e-5)
    assert P[..., 1].max() - P[..., 1].min() == pytest.approx(2 * half * (h / w) * (h - 1) / h, rel=1e-5)
    assert P[0, 0, 0] < 0 and P[0, 0, 1] < 0                 # OpenCV: top-left is -x, -y

    # through the pipeline: flat, centred, bottom at 0, longest side = size, camera size*z/width in front
    gen = B.generate(photo(h, w), "points", backend=plane(z, fov), size=3.0, keep_background=True)
    p = gen.points.positions
    ext = p.max(0) - p.min(0)
    assert ext.max() == pytest.approx(3.0, rel=1e-5)
    assert ext[1] < 1e-4                                     # a plane facing the camera has no depth
    assert p[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert (p[:, 0].max() + p[:, 0].min()) / 2 == pytest.approx(0.0, abs=1e-6)
    assert ext[0] / ext[2] == pytest.approx(w / h, rel=0.03)
    assert gen.camera[1] == pytest.approx(p[:, 1].mean() - z * gen.scale, rel=1e-4)
    assert gen.fov[0] == pytest.approx(fov, abs=1e-3)


def test_edge_removal_kills_triangles_across_a_depth_step():
    img = photo(64, 96)
    res = D.estimate(img, backend=step(1.0, 2.0))

    def cross(mesh, cam_y, scale):
        z = (mesh.positions[:, 1] - cam_y) / scale if scale else mesh.positions[:, 1]
        f = mesh.faces
        zz = z[f]
        return int(((zz.max(1) / zz.min(1)) > 1.3).sum()), z

    # the edge test alone (stretch test off): none with the default tolerance, many when it is disabled
    on = B.make_depth_mesh(B.prepare(img, res, True, edge_rtol=0.04), max_stretch=0)
    off = B.make_depth_mesh(B.prepare(img, res, True, edge_rtol=1e9, min_island=0), max_stretch=0)
    n_on, z_on = cross(on, 0.0, 0.0)
    n_off, _ = cross(off, 0.0, 0.0)
    assert n_off > 0 and n_on == 0
    assert (np.abs(z_on - 1.0) < 1e-3).any() and (np.abs(z_on - 2.0) < 1e-3).any()   # both sides kept

    gen = B.generate(img, "mesh", backend=step(1.0, 2.0), keep_background=True)
    n, z = cross(gen.mesh, gen.camera[1], gen.scale / 1.0)
    assert n == 0 and len(gen.mesh.faces) > 1000


def test_splat_normals_align_with_the_surface():
    backend, n_cv = tilted_plane((0.3, -0.5, -1.0), 2.0)
    img = photo(60, 80)
    prep = B.prepare(img, D.estimate(img, backend=backend), keep_background=True)
    spl = B.make_splats(prep, 10_000)
    R = G.quat_wxyz_to_rotmat(spl.rotations)
    n_c3d = G.CV_TO_C3D @ n_cv
    assert np.allclose(np.linalg.det(R), 1.0, atol=1e-4)
    assert np.allclose(np.einsum("nij,nik->njk", R, R), np.eye(3), atol=1e-4)
    cosang = np.abs(R[:, :, 2] @ n_c3d)                      # local z = surface normal
    assert np.degrees(np.arccos(np.clip(cosang.min(), -1, 1))) < 0.5
    assert np.allclose(spl.normals @ n_c3d, 1.0, atol=1e-3)  # the normal faces the camera (front -Y)
    assert (spl.normals[:, 1] < 0).all()
    s = spl.scales
    assert np.allclose(s[:, 2], 0.1 * np.minimum(s[:, 0], s[:, 1]), rtol=1e-5)


def test_splat_scales_positive_and_clamped():
    img = photo(80, 100)
    gen = B.generate(img, "splats", backend=sphere, keep_background=True, size=2.0)
    s = gen.splats
    assert s.n > 1000 and np.isfinite(s.scales).all() and (s.scales > 0).all()
    gw, gh = s.grid
    fx_grid = gen.depth.fx * gw / img.shape[1]
    frontal = (s.positions[:, 1] - gen.camera[1]) / fx_grid  # one grid pixel at that depth, in metres
    for c in (0, 1):
        r = s.scales[:, c] / (B.SPLAT_K * frontal)
        assert r.min() >= 0.25 - 1e-3 and r.max() <= 4.0 + 1e-3
    assert (s.scales[:, 0] / (B.SPLAT_K * frontal)).max() > 1.2   # slanted sphere sides are wider than 1 px
    assert np.allclose(np.linalg.norm(s.rotations, axis=1), 1.0, atol=1e-5)
    assert (s.rotations[:, 0] >= 0).all()
    assert np.allclose(s.opacities, 0.95)


def test_frame_convention_top_is_up_right_is_x_far_is_plus_y():
    h, w = 60, 80
    img = np.zeros((h, w, 3), np.uint8)
    img[: h // 2, :, 0] = 255                                # red = top half
    img[:, w // 2:, 1] = 255                                 # green = right half

    def ramp(h, w, *k):                                      # farther toward the right
        return np.tile(np.linspace(1.5, 2.5, w, dtype=np.float32), (h, 1))
    gen = B.generate(img, "points", backend=fixed_backend(ramp), keep_background=True)
    p, c = gen.points.positions, gen.points.colors
    top, right = c[:, 0] > 0.5, c[:, 1] > 0.5
    assert p[top, 2].min() > p[~top, 2].max() - 1e-6        # image top -> +Z
    assert p[right, 0].min() > p[~right, 0].max() - 1e-6    # image right -> +X
    assert p[right, 1].mean() > p[~right, 1].mean()           # farther -> +Y
    assert gen.camera[1] < p[:, 1].min()                     # the camera looks along +Y at the front (-Y side)
    m = B.generate(img, "mesh", backend=fixed_backend(ramp), keep_background=True).mesh
    fn = np.cross(m.positions[m.faces[:, 1]] - m.positions[m.faces[:, 0]],
                  m.positions[m.faces[:, 2]] - m.positions[m.faces[:, 0]])
    assert (fn[:, 1] < 0).mean() > 0.99                       # front faces toward -Y (Mixxer, Pixel Sort)


def test_depth_mesh_vertex_cap():
    img = photo(300, 400)
    gen = B.generate(img, "mesh", backend=plane(2.0), keep_background=True)
    assert gen.mesh.n <= 65_535 and gen.mesh.n > 50_000
    assert len(gen.mesh.faces) > 90_000
    gen = B.generate(img, "mesh", backend=plane(2.0), keep_background=True, max_mesh_verts=5000)
    assert 2500 < gen.mesh.n <= 5000
    for W, H, cap in ((1000, 3, 65_535), (7, 9000, 100), (640, 480, 65_535), (2048, 1536, 65_535)):
        gw, gh = B.grid_size(W, H, cap)
        assert gw * gh <= cap and gw >= 1 and gh >= 1
    prep = B.prepare(img, D.estimate(img, backend=plane(2.0)), keep_background=True)
    assert B.make_points(prep, stride=2).grid == (200, 150) and B.make_points(prep, stride=2).n == 30_000
    assert B.make_depth_mesh(prep, stride=1).n <= 65_535             # the vertex cap wins over a fine stride
    assert B.make_splats(prep, stride=4).grid == (100, 75)
    gen = B.generate(img, "mesh", backend=plane(2.0), detail="draft", keep_background=True)
    assert gen.mesh.n <= B.DETAIL["draft"]["mesh"]
    uv = gen.mesh.uvs
    assert uv.min() > 0 and uv.max() < 1


def test_mesh_uvs_match_the_photo_camera():
    """UVs = where each vertex projects into the photo, also when big photos are block-reduced first."""
    img = photo(751, 1001)                                   # odd size: the working grid cuts a remainder
    be = tilted_plane((0.2, -0.3, -1.0), 2.0)[0]
    gen = B.generate(img, "mesh", backend=be, keep_background=True, depth=0.6)
    m, res = gen.mesh, gen.depth
    rel = (m.positions - gen.camera) / gen.scale             # Chimera3D axes: x right, y forward, z up
    u = res.fx * rel[:, 0] / rel[:, 1] + res.cx
    v = res.fy * -rel[:, 2] / rel[:, 1] + res.cy
    assert np.abs(m.uvs[:, 0] - u / 1001).max() < 1e-4
    assert np.abs(m.uvs[:, 1] - (1 - v / 751)).max() < 1e-4
    assert m.n > 50_000


def test_colour_spaces(tmp_path):
    img = np.full((40, 50, 3), 128, np.uint8)
    gen = B.generate(img, "all", backend=plane(2.0), keep_background=True)
    lin = float(G.srgb_to_linear(np.float32(128 / 255)))
    assert lin == pytest.approx(0.2158605, abs=1e-5)
    assert np.allclose(gen.points.colors[:, :3], lin, atol=1e-4)      # points: linear RGBA
    assert np.allclose(gen.points.colors[:, 3], 1.0)
    assert np.allclose(gen.mesh.colors[:, :3], lin, atol=1e-4)        # mesh vertex colours: linear
    assert np.allclose(gen.splats.colors, 128 / 255, atol=1e-3)       # splats: sRGB
    pp = tmp_path / "p.ply"
    F.write_points_ply(str(pp), gen.points.positions, gen.points.colors)
    v = F.read_ply(str(pp))["vertex"]
    assert (v["red"] == 128).all() and (v["blue"] == 128).all()         # PLY: sRGB bytes
    sp = tmp_path / "s.ply"
    s = gen.splats
    F.write_splat_ply(str(sp), s.positions, s.scales, s.rotations, s.colors, s.opacities, s.normals)
    v = F.read_ply(str(sp))["vertex"]
    assert np.allclose(v["f_dc_0"], (128 / 255 - 0.5) / G.SH_C0, atol=1e-3)
    assert np.allclose(1 / (1 + np.exp(-v["opacity"])), 0.95, atol=1e-5)
    assert np.allclose(np.exp(v["scale_0"]), s.scales[:, 0], rtol=1e-5)
    # a gradient's area average is taken in linear light
    two = np.zeros((2, 2, 3), np.uint8)
    two[0] = 255
    assert G.resize(G.srgb_to_linear(two), (1, 1), "area")[0, 0, 0] == pytest.approx(0.5)


# --------------------------------------------------------------------------------------------- relief + masks
def test_depth_relief_is_capped_and_scales():
    def deep(h, w, *k):                                      # telephoto: a card at 1 m before a wall at 30 m
        z = np.full((h, w), 30.0, np.float32)
        z[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = 1.0
        return z
    img = photo(64, 64)
    be = fixed_backend(deep, 30.0)
    g1 = B.generate(img, "points", backend=be, keep_background=True)
    sz = g1.size
    assert sz[1] <= min(sz[0], sz[2]) * 1.02                 # Mixxer: depth extent <= width and height
    assert g1.relief["auto"] < 1.0
    g_half = B.generate(img, "points", backend=be, keep_background=True, depth=0.5)
    d1, dh = g1.size[1] / g1.scale, g_half.size[1] / g_half.scale
    assert dh / d1 == pytest.approx(0.5, rel=0.03)
    flat = B.generate(img, "points", backend=be, keep_background=True, depth=0)
    assert flat.size[1] < 1e-3
    # the photo seen from the camera does not change: rays are kept
    a, b = g1.points.positions - g1.camera, g_half.points.positions - g_half.camera
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    assert np.allclose(a, b, atol=1e-4)


def test_background_alpha_and_sky_masks():
    h, w = 64, 96
    alpha = np.full((h, w), 255, np.uint8)
    alpha[:, : w // 3] = 0                                   # left third transparent (a cut-out)
    img = photo(h, w, alpha)
    cut = B.generate(img, "points", backend=plane(2.0))
    keep = B.generate(img, "points", backend=plane(2.0), keep_background=True)
    assert cut.points.n < 0.75 * keep.points.n
    assert cut.removed == pytest.approx(1 / 3, abs=0.02)
    assert (cut.photo[:, : w // 3 - 1, 3] == 0).all() and (cut.photo[:, w // 3 + 1:, 3] == 255).all()
    assert (keep.photo[..., 3] == 255).all()

    # DA2-style disparity: near-zero disparity (sky) at the top is dropped, unless the background is kept
    disp = np.tile(np.linspace(0.0, 6.0, h, dtype=np.float32)[:, None], (1, w))
    disp[: h // 4] = 0.0

    def da2(rgb):
        return {"disparity": disp}
    sky = B.generate(photo(h, w), "points", backend=da2)
    full = B.generate(photo(h, w), "points", backend=da2, keep_background=True)
    assert sky.removed >= 0.24 and full.removed == 0
    assert full.points.n > sky.points.n
    zz = D.estimate(photo(h, w), backend=da2).depth
    assert zz.min() == pytest.approx(D.DA2_NEAR, rel=0.05) and zz.max() == pytest.approx(D.DA2_FAR, rel=0.01)

    # all transparent -> nothing left, with a hint
    with pytest.raises(B.NothingLeft, match="background"):
        B.generate(photo(32, 32, np.zeros((32, 32))), "points", backend=plane(2.0))


def test_islands_and_degenerate_inputs():
    m = np.zeros((20, 20), bool)
    m[2:12, 2:12] = True                                     # 100 px subject
    m[17, 17] = m[18, 18] = True                             # a 2-px diagonal speck (8-connected)
    lab = G.components(m)
    assert len(np.unique(lab[m])) == 2
    out = G.drop_islands(m, 0.05)
    assert out[2:12, 2:12].all() and not out[17, 17] and not out[18, 18]
    assert G.drop_islands(np.eye(5, dtype=bool) & False).sum() == 0
    one = np.zeros((5, 5), bool)
    one[2, 2] = True
    assert G.drop_islands(one, 0.5, 4).sum() == 1           # never removes everything

    n = G.normals_from_points(np.array([[[0.0, 0.0, 2.0]]], np.float32))
    assert np.allclose(n, [[[0, 0, -1]]])                    # a single point faces the camera
    nan = np.full((8, 8), np.nan, np.float32)
    assert not G.depth_edges(nan).any()
    with pytest.raises(splatgen.SplatgenError, match="no usable depth"):
        D.estimate(photo(16, 16), backend=lambda rgb: nan[: rgb.shape[0], : rgb.shape[1]])
    with pytest.raises(splatgen.SplatgenError, match="no usable depth"):
        D.estimate(photo(16, 16), backend=lambda rgb: np.zeros(rgb.shape[:2]))
    with pytest.raises(splatgen.SplatgenError, match="too small"):
        D.estimate(np.zeros((3, 3, 3), np.uint8), backend=plane())
    with pytest.raises(splatgen.SplatgenError, match="image must be"):
        G.as_rgba01(np.zeros((4, 4, 5)))
    tiny = B.generate(photo(4, 4), "all", backend=plane(2.0), keep_background=True)
    assert tiny.points.n == 16 and len(tiny.mesh.faces) == 18 and np.isfinite(tiny.splats.scales).all()
    # a single opaque pixel: one point, finite placement, an empty mesh (no faces)
    a = np.zeros((16, 16), np.uint8)
    a[8, 8] = 255
    single = B.generate(photo(16, 16, a), "all", backend=plane(2.0))
    assert single.points.n == 1 and np.isfinite(single.points.positions).all()
    assert len(single.mesh.faces) == 0 and single.mesh.n == 0
    # NaN holes inside a valid map are dropped, the rest survives
    def holes(h, w, *k):
        z = np.full((h, w), 2.0, np.float32)
        z[10:20, 10:20] = np.nan
        return z
    g = B.generate(photo(40, 40), "points", backend=fixed_backend(holes), keep_background=False)
    assert np.isfinite(g.points.positions).all() and g.points.n < 1600


def test_resize_and_conversions():
    a = np.full((37, 53, 3), 0.25, np.float32)
    for kind in ("area", "linear", "cubic", "auto", "auto-cubic", "nearest"):
        for size in ((20, 11), (70, 90), (53, 37)):
            r = G.resize(a, size, kind)
            assert r.shape == (size[1], size[0], 3) and np.allclose(r, 0.25, atol=1e-6)
    ramp = np.tile(np.arange(10, dtype=np.float32), (4, 1))
    up = G.resize(ramp, (20, 4), "linear")
    assert np.allclose(up[0, 1:-1], (np.arange(1, 19) + 0.5) / 2 - 0.5, atol=1e-5)   # pixel-centre aligned
    down = G.resize(np.arange(12, dtype=np.float32)[None, :], (4, 1), "area")
    assert np.allclose(down, [[1, 4, 7, 10]])
    frac = G.resize(np.arange(5, dtype=np.float32)[None, :], (2, 1), "area")
    assert np.allclose(frac, [[(0 + 1 + 0.5 * 2) / 2.5, (0.5 * 2 + 3 + 4) / 2.5]])
    assert G.block_mean(np.arange(9, dtype=np.float32).reshape(3, 3), 2).shape == (2, 2)
    assert np.allclose(G.linear_to_srgb(G.srgb_to_linear(np.linspace(0, 1, 11))), np.linspace(0, 1, 11), atol=1e-5)
    assert np.allclose(G.srgb_to_linear(np.arange(256, dtype=np.uint8)),
                       G.srgb_to_linear(np.arange(256, dtype=np.float32) / 255), atol=1e-7)
    rgba = G.as_rgba01(np.array([[[10, 200]]], np.uint8))  # gray + alpha
    assert rgba.shape == (1, 1, 4) and rgba[0, 0, 3] == pytest.approx(200 / 255)
    assert D.net_size(1024, 768, 504) == (504, 378) and D.net_size(1920, 1080, 504) == (504, 280)
    assert D.net_size(1024, 768, 518) == (518, 392) and D.net_size(10, 600, 504) == (14, 504)


# --------------------------------------------------------------------------------------------- model drivers
class _IO:
    def __init__(self, name):
        self.name = name


class FakeSession:
    def __init__(self, inputs, outputs, fn):
        self.inputs, self.outputs, self.fn, self.feeds = inputs, outputs, fn, None

    def get_inputs(self):
        return [_IO(n) for n in self.inputs]

    def get_outputs(self):
        return [_IO(n) for n in self.outputs]

    def run(self, names, feeds):
        self.feeds = feeds
        return self.fn(feeds)


@pytest.fixture
def fake_models(monkeypatch):
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", None)
    monkeypatch.delenv(D.ENV_FAKE, raising=False)
    monkeypatch.setattr(M, "installed", lambda key, folder=None: True)
    monkeypatch.setattr(M, "model_path", lambda key, models_dir=None, default=None: f"/fake/{key}.onnx")
    calls = []

    def use(session):
        def get(path, dims=None, provider="cpu", cache_dir=None, key="", threads=0):
            calls.append({"path": path, "dims": dict(dims or {}), "provider": provider})
            return session
        monkeypatch.setattr(D, "get_session", get)
        return calls
    return use


def test_da3_driver_normalises_output(fake_models):
    def run(feeds):
        x = feeds["pixel_values"]
        assert x.shape[:3] == (1, 1, 3) and x.dtype == np.float32
        h, w = x.shape[-2:]
        assert abs(float(x.mean())) < 3                       # ImageNet-normalised
        yy = np.mgrid[0:h, 0:w][0]
        depth = (1.0 + yy / h).astype(np.float32)[None, None]
        conf = np.full((1, 1, h, w), 2.0, np.float32)
        K = np.array([[[[400.0, 0, w / 2], [0, 410.0, h / 2], [0, 0, 1]]]], np.float32)
        return [depth, conf, np.zeros((1, 1, 3, 4), np.float32), K]
    calls = fake_models(FakeSession(["pixel_values"], ["predicted_depth", "confidence", "extrinsics", "intrinsics"], run))
    img = photo(300, 400)
    res = D.estimate(img, model="da3")
    assert calls[0]["dims"] == {"batch_size": 1, "num_images": 1, "height": 378, "width": 504}
    assert res.depth.shape == (300, 400) and res.valid.all() and res.metric
    assert res.fx == pytest.approx(400.0 * 400 / 504) and res.fy == pytest.approx(410.0 * 300 / 378)
    assert res.cx == pytest.approx(200.0) and res.cy == pytest.approx(150.0)
    assert res.depth[0].mean() < res.depth[-1].mean() and not res.sky.any()
    assert res.model == "da3-small" and res.net_size == (504, 378)
    assert D.estimate(img, model="da3", detail="draft") is not None
    assert calls[-1]["dims"]["width"] == 336


def test_da2_driver_disparity_sky_and_camera(fake_models):
    def run(feeds):
        x = feeds["pixel_values"]
        assert x.ndim == 4
        h, w = x.shape[-2:]
        d = np.tile(np.linspace(0.5, 5.0, h, dtype=np.float32)[:, None], (1, w))
        d[: h // 5] = 0.0                                    # sky: zero disparity
        return [d[None]]
    fake_models(FakeSession(["pixel_values"], ["predicted_depth"], run))
    res = D.estimate(photo(120, 160), model="da2")
    assert res.sky[:10].all() and not res.sky[-10:].any()
    assert res.fx == pytest.approx(0.5 * 160 / math.tan(math.radians(55 / 2)), rel=1e-6)
    ok = res.valid & ~res.sky
    assert res.depth[ok].min() == pytest.approx(1.0, rel=0.03) and res.depth[ok].max() <= 8.0 + 1e-4
    hinted = D.estimate(photo(120, 160), model="da2", fov_x=40.0)
    assert hinted.fov()[0] == pytest.approx(40.0, abs=1e-3)


def test_moge_driver_recovers_focal_shift_and_normals(fake_models):
    f_true, shift, scale = None, 0.7, 1.3

    def run(feeds):
        x = feeds["image"]
        assert float(x.min()) >= 0 and float(x.max()) <= 1     # MoGe: RGB 0..1, not normalised
        assert feeds["num_tokens"].dtype == np.int64 and feeds["num_tokens"].shape == ()
        h, w = x.shape[-2:]
        fx = 0.5 * w / math.tan(math.radians(30))
        z = D.synthetic_depth(np.zeros((h, w, 3)), "sphere", fov_x=60).depth
        P = G.unproject(z, fx, fx, w / 2, h / 2)
        pts = P.copy()
        pts[..., 2] -= shift                                  # MoGe's affine point map: z needs a shift
        nrm = G.normals_from_points(P)
        run.truth = (fx, z, nrm)
        return [pts[None] / scale, -nrm[None], np.ones((1, h, w), np.float32), np.array([scale], np.float32)]
    fake_models(FakeSession(["image", "num_tokens"], ["points", "normal", "mask", "scale"], run))
    res = D.estimate(photo(120, 160), model="moge")
    fx, z, nrm = run.truth
    assert res.fx == pytest.approx(fx, rel=1e-3)
    assert np.allclose(res.depth, z, rtol=1e-3)
    assert (np.einsum("hwc,hwc->hw", res.normals, nrm) > 0.99).mean() > 0.95   # flipped to face the camera
    assert res.sky is not None and not res.sky.any()


def test_missing_model_names_the_fetch_command(no_models):
    with pytest.raises(M.ModelMissing, match="fetch da3"):
        D.estimate(photo(), model="auto", models_dir=no_models)
    with pytest.raises(M.ModelMissing, match="moge2-vits"):
        D.estimate(photo(), model="moge", models_dir=no_models)
    with pytest.raises(M.SplatgenError, match="choose da3, da2 or moge"):
        M.resolve_key("midas-large")
    assert M.resolve_key("Depth-Anything-V2") == "da2-small" and M.resolve_key("moge2") == "moge2-vits"
    assert M.resolve_key("da3small") == "da3-small"
    # a partial download is reported as incomplete
    p = os.path.join(no_models, "da2-small", "onnx", "model.onnx")
    os.makedirs(os.path.dirname(p))
    open(p, "wb").write(b"x" * 10)
    with pytest.raises(M.ModelMissing, match="incomplete"):
        M.model_path("da2", no_models)


# --------------------------------------------------------------------------------------------- fetch
class FakeResp:
    def __init__(self, data, status=200):
        self._b, self.status, self.code = io.BytesIO(data), status, status

    def read(self, n=-1):
        return self._b.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def tiny_model(monkeypatch):
    blob_a, blob_b = os.urandom(3000), os.urandom(5000)
    spec = M.ModelSpec(key="tiny-test", short="tiny", role="test", title="tiny", licence="MIT", repo="x/tiny",
                       revision="abc123", kind="da2",
                       files=(M.ModelFile("onnx/model.onnx", len(blob_a), hashlib.sha256(blob_a).hexdigest()),
                              M.ModelFile("onnx/model.onnx_data", len(blob_b), hashlib.sha256(blob_b).hexdigest())),
                       predicts="test", inputs=("x",), outputs=("y",), free_dims=())
    monkeypatch.setitem(M.MODELS, "tiny-test", spec)
    return spec, {"onnx/model.onnx": blob_a, "onnx/model.onnx_data": blob_b}


def test_fetch_verifies_sha256_and_resumes(tmp_path, monkeypatch, tiny_model):
    spec, blobs = tiny_model
    seen = []

    def urlopen(req, timeout=None):
        url = req.full_url
        assert url.startswith("https://huggingface.co/x/tiny/resolve/abc123/")
        seen.append((url, req.get_header("Range")))
        data = blobs[url.split("/abc123/")[1]]
        rng = req.get_header("Range")
        if rng:
            start = int(rng.split("=")[1].rstrip("-"))
            return FakeResp(data[start:], 206)
        return FakeResp(data)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    dest = str(tmp_path / "models")
    got = []
    r = M.fetch("tiny-test", dest, progress=lambda d, t, n: got.append((d, t)))
    assert r["downloaded"] == 2 and r["skipped"] == 0 and r["bytes"] == 8000
    for f in spec.files:
        p = os.path.join(dest, "tiny-test", *f.path.split("/"))
        assert open(p, "rb").read() == blobs[f.path] and not os.path.exists(p + ".part")
    assert got and got[-1] == (8000, 8000)
    assert M.installed("tiny-test", dest)
    # second call: verified on disk, no network
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    assert M.fetch("tiny-test", dest)["skipped"] == 2
    # resume a partial file with a Range request
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    p = os.path.join(dest, "tiny-test", "onnx", "model.onnx_data")
    os.remove(p)
    open(p + ".part", "wb").write(blobs["onnx/model.onnx_data"][:1234])
    seen.clear()
    r = M.fetch("tiny-test", dest)
    assert r["downloaded"] == 1 and seen == [(seen[0][0], "bytes=1234-")]
    assert open(p, "rb").read() == blobs["onnx/model.onnx_data"]
    # corrupted download: rejected, nothing left behind
    os.remove(p)

    def bad(req, timeout=None):
        return FakeResp(b"\0" * spec.files[1].size)
    monkeypatch.setattr(urllib.request, "urlopen", bad)
    with pytest.raises(M.FetchError, match="checksum mismatch"):
        M.fetch("tiny-test", dest)
    assert not os.path.exists(p) and not os.path.exists(p + ".part")
    # short download: reported, part kept for resuming
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: FakeResp(b"\0" * 100))
    with pytest.raises(M.FetchError, match="stopped at 100"):
        M.fetch("tiny-test", dest)
    assert os.path.getsize(p + ".part") == 100


def test_fetch_without_network_is_friendly(tmp_path, monkeypatch, tiny_model):
    def offline(req, timeout=None):
        raise urllib.error.URLError("nodename nor servname provided, or not known")
    monkeypatch.setattr(urllib.request, "urlopen", offline)
    dest = str(tmp_path / "m")
    with pytest.raises(M.FetchError) as ei:
        M.fetch("tiny-test", dest)
    msg = str(ei.value)
    assert msg.startswith("no network") and "huggingface.co" in msg and "fetch tiny" in msg
    assert os.path.join(dest, "tiny-test") in msg
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: (_ for _ in ()).throw(urllib.error.HTTPError(req.full_url, 404, "nf", {}, None)))
    with pytest.raises(M.FetchError, match="HTTP 404"):
        M.fetch("tiny-test", dest)


# --------------------------------------------------------------------------------------------- formats
def test_formats_round_trip(tmp_path):
    gen = B.generate(photo(48, 64), "all", backend=sphere, keep_background=True)
    m, p, s = gen.mesh, gen.points, gen.splats
    mp = str(tmp_path / "m.ply")
    F.write_mesh_ply(mp, m.positions, m.faces, m.colors)
    r = F.read_ply(mp)
    assert np.array_equal(r["faces"], m.faces) and len(r["vertex"]) == m.n
    assert np.allclose(np.stack([r["vertex"][k] for k in "xyz"], 1), m.positions)
    sp = str(tmp_path / "s.ply")
    F.write_splat_ply(sp, s.positions, s.scales, s.rotations, s.colors, s.opacities, s.normals, frame="z-up")
    r = F.read_ply(sp)
    assert list(r["vertex"].dtype.names) == list(F.SPLAT_PROPS)
    assert any("frame=z-up" in c for c in r["comments"])
    assert np.allclose(np.stack([r["vertex"][k] for k in "xyz"], 1), s.positions)
    cv = str(tmp_path / "cv.ply")
    F.write_splat_ply(cv, s.positions, s.scales, s.rotations, s.colors, s.opacities, s.normals)  # default: opencv
    assert any("frame=opencv" in c for c in F.read_ply(cv)["comments"])
    v = F.read_ply(cv)["vertex"]
    assert np.allclose(np.stack([v["x"], v["y"], v["z"]], 1), s.positions @ F.C3D_TO_CV.T, atol=1e-6)
    q = np.stack([v[f"rot_{i}"] for i in range(4)], 1)
    Rc = G.quat_wxyz_to_rotmat(q)
    assert np.allclose(Rc[:, :, 2], (G.quat_wxyz_to_rotmat(s.rotations)[:, :, 2]) @ F.C3D_TO_CV.T, atol=1e-5)
    assert (Rc[:, 2, 2] < 0).mean() > 0.95                    # OpenCV: normals face the camera (-z)
    zp = str(tmp_path / "s.spz")
    n = F.write_spz(zp, s.positions, s.scales, s.rotations, s.colors, s.opacities)
    assert n < 12 * s.n and gzip.open(zp).read(4) == b"NGSP"
    back = F.read_spz(zp)
    assert np.abs(back["positions"] - s.positions).max() <= 0.5 / 4096 + 1e-6
    assert np.abs(np.log(back["scales"]) - np.log(s.scales)).max() <= 1 / 32 + 1e-4
    assert np.abs(back["opacities"] - s.opacities).max() <= 1 / 255
    assert np.abs(back["colors"] - s.colors).max() < 0.02
    assert np.abs(np.sum(back["rotations"] * s.rotations, 1)).min() > 0.999
    from PIL import Image
    for arr in (gen.photo, gen.photo[..., :3], gen.photo[..., 0], gen.photo[..., [0, 3]]):
        data = F.png_bytes(arr)
        assert np.array_equal(np.asarray(Image.open(io.BytesIO(data))), arr)
        assert F.read_png_size(data)[:2] == (arr.shape[1], arr.shape[0])


def test_chimera3d_reads_our_files_back(tmp_path):
    """The standalone writers and Chimera3D's own importers agree on frames and colours."""
    io = pytest.importorskip("chimera3d.io")
    gen = B.generate(photo(48, 64), "all", backend=sphere, keep_background=True)
    s, m = gen.splats, gen.mesh
    for frame in ("opencv", "z-up"):
        p = str(tmp_path / f"s_{frame}.ply")
        F.write_splat_ply(p, s.positions, s.scales, s.rotations, s.colors, s.opacities, s.normals, frame=frame)
        got = next(iter(io.load_file(p).objects.values())).data
        assert np.allclose(got.positions, s.positions, atol=1e-5)
        assert np.abs(np.sum(got.rotations * s.rotations, 1)).min() > 0.9999
        assert np.allclose(got.scales, s.scales, rtol=1e-4) and np.allclose(got.colors, s.colors, atol=1e-4)
    p = str(tmp_path / "s.spz")
    F.write_spz(p, s.positions, s.scales, s.rotations, s.colors, s.opacities)
    got = next(iter(io.load_file(p).objects.values())).data
    assert np.abs(got.positions - s.positions).max() < 1e-3
    p = str(tmp_path / "m.ply")
    F.write_mesh_ply(p, m.positions, m.faces, m.colors)
    got = next(iter(io.load_file(p).objects.values())).data
    assert got.n_faces == len(m.faces) and np.allclose(got.positions, m.positions, atol=1e-6)
    assert np.allclose(got.colors[:, :3], m.colors[:, :3], atol=0.01)       # sRGB bytes -> linear again


# --------------------------------------------------------------------------------------------- commands
def test_photo_command_end_to_end(c3d, tmp_path, monkeypatch):
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", sphere)
    img = write_png(tmp_path / "ball.png", photo(96, 128))
    ok, res = c3d(f'photo "{img}" all --size 2')
    assert ok, res
    msg = res[0]["message"]
    assert msg.startswith("photo ball: added ball (mesh") and "ball_points" in msg and "ball_splats" in msg
    assert "size 2.00x" in msg and "bottom z=0" in msg and "total" in msg and len(msg.splitlines()) == 2
    sc = c3d.load()
    mesh, pts, spl = sc.objects["ball"], sc.objects["ball_points"], sc.objects["ball_splats"]
    assert mesh.kind == "mesh" and pts.kind == "points" and spl.kind == "splats"
    md = mesh.data
    assert md.colors.shape == (md.n_verts, 4) and md.uvs.shape == (md.n_verts, 2) and md.n_faces > 1000
    mat = sc.materials[mesh.materials[0]]
    assert mat.texture in sc.images and not mat.use_vertex_colors and mat.preset == "unlit"
    blob, mime = sc.images[mat.texture]
    assert mime == "image/png" and blob[:8] == b"\x89PNG\r\n\x1a\n"
    lo, hi = sc.bounds()
    ext = hi - lo
    assert ext.max() == pytest.approx(2.0, rel=1e-4) and lo[2] == pytest.approx(0.0, abs=1e-5)
    assert ext[1] <= min(ext[0], ext[2]) * 1.02
    assert abs(lo[0] + hi[0]) < 1e-4 and abs(lo[1] + hi[1]) < 1e-4
    assert np.allclose(np.linalg.norm(spl.data.rotations, axis=1), 1, atol=1e-5)
    assert spl.data.colors.max() <= 1.0 and pts.data.radii.min() > 0
    cam = mesh.meta["photo"]["camera"]
    assert cam[1] < lo[1]                                     # the photo camera sits in front (-Y)
    assert res[0]["data"]["mesh_verts"] == md.n_verts and res[0]["data"]["point_count"] == pts.data.n_points

    ok, res = c3d(f'photo "{img}" --as point --name MX_rock --depth 0.5 --detail draft')
    assert ok, res
    names = list(c3d.load().objects)
    assert names[-1] == "c3d_MX_rock" and c3d.load().objects["c3d_MX_rock"].kind == "points"


def test_photo_command_errors_are_short_and_actionable(c3d, tmp_path, no_models, monkeypatch):
    img = write_png(tmp_path / "cat.png", photo())
    ok, res = c3d(f'photo "{img}"')
    assert not ok and "models fetch da3" in res[-1]["message"] and "Traceback" not in res[-1]["message"]
    ok, res = c3d(f'photo "{tmp_path / "cta.png"}"')
    assert not ok and "did you mean cat.png" in res[-1]["message"]
    bad = tmp_path / "notes.png"
    bad.write_bytes(b"not a picture")
    ok, res = c3d(f'photo "{bad}"')
    assert not ok and "cannot read notes.png" in res[-1]["message"]
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", sphere)
    empty = write_png(tmp_path / "empty.png", photo(32, 32, np.zeros((32, 32))))
    ok, res = c3d(f'photo "{empty}"')
    assert not ok and "--keep-background" in res[-1]["message"]
    ok, res = c3d(f'photo "{empty}" --keep-background --size -3')   # clamp, don't reject
    assert ok, res
    spaced = write_png(tmp_path / "my empty.png", photo(32, 32, np.zeros((32, 32))))
    ok, res = c3d(f'photo "{spaced}"')                             # the tip must be typeable as is
    assert not ok and 'try: photo "my empty.png" --keep-background' in res[-1]["message"]


def test_models_and_depthmap_commands(c3d, tmp_path, no_models, monkeypatch):
    ok, res = c3d("models")
    assert ok
    msg = res[0]["message"]
    assert "da3-small" in msg and "da2-small" in msg and "moge2-vits" in msg and "Apache-2.0" in msg
    assert "missing" in msg and "105 MB" in msg and "models fetch da3" in msg
    ok, res = c3d("models fetch nonsense")
    assert not ok and "unknown model" in res[-1]["message"]

    def offline(req, timeout=None):
        raise urllib.error.URLError("no route to host")
    monkeypatch.setattr(urllib.request, "urlopen", offline)
    ok, res = c3d("models fetch da2")
    assert not ok and res[-1]["message"].startswith("error: no network")
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", sphere)
    img = write_png(tmp_path / "ball.png", photo(60, 80))
    out = tmp_path / "depth.png"
    ok, res = c3d(f'depthmap "{img}" "{out}"')
    assert ok, res
    assert res[0]["files"] == [str(out)] and F.read_png_size(str(out)) == (80, 60, 3)
    assert "far/near" in res[0]["message"]
    ok, res = c3d(f'depthmap "{img}"')                       # default: the renders folder
    assert ok and os.path.basename(res[0]["files"][0]) == "ball_depth.png"


def test_standalone_cli(tmp_path, monkeypatch, capsys):
    from splatgen import __main__ as cli
    monkeypatch.setenv(D.ENV_FAKE, "sphere")
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", None)
    img = write_png(tmp_path / "ball.png", photo(64, 80))
    out = tmp_path / "out"
    assert cli.main([img, "--out", str(out), "--as", "all", "--frame", "opencv"]) == 0
    names = sorted(os.listdir(out))
    assert names == sorted(["ball__mesh.ply", "ball__points.ply", "ball__splat.ply", "ball__splat.spz",
                            "ball__photo.png", "ball__depth.png", "ball__c3d.json"])
    meta = json.load(open(out / "ball__c3d.json"))
    assert meta["frames"]["splats"] == "opencv" and meta["counts"]["splats"] > 0 and meta["up"] == "Z"
    assert F.read_ply(str(out / "ball__mesh.ply"))["faces"].shape[1] == 3
    assert cli.main(["models", "--models", str(tmp_path / "none")]) == 0
    assert "fetch da3" in capsys.readouterr().out
    assert cli.main([str(tmp_path / "missing.png"), "--out", str(out)]) == 1


def test_core_imports_only_numpy():
    code = ("import sys, json; sys.path.insert(0, %r)\n"
            "import splatgen, splatgen.build, splatgen.depth, splatgen.formats, splatgen.geometry, "
            "splatgen.models, splatgen.__main__\n"
            "print(json.dumps(sorted(m for m in sys.modules if m.split('.')[0] in "
            "('chimera3d', 'PIL', 'onnxruntime'))))" % PLUG)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(PLUG))
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == []


REAL = os.environ.get("SPLATGEN_TEST_MODELS") or "/Volumes/Extreme SSD/Chimera3D_SSD/models"


@pytest.mark.skipif(not (os.path.isdir(REAL) and M.installed("da3-small", REAL)), reason="no real weights here")
def test_real_models_smoke():
    img = (photo(240, 320).astype(np.float32) * 0.8).astype(np.uint8)
    for key in ("da3-small", "da2-small", "moge2-vits"):
        if not M.installed(key, REAL):
            continue
        res = D.estimate(img, model=key, detail="draft", models_dir=REAL)
        assert res.depth.shape == (240, 320) and res.valid.mean() > 0.5 and res.fx > 0
        gen = B.generate(img, "all", result=res)
        assert gen.mesh.n > 0 and gen.splats.n > 0 and np.isfinite(gen.splats.scales).all()


# --------------------------------------------------------------------------------------------- review: regressions
def test_da3_background_rule_keeps_low_confidence_patches_inside_the_subject(fake_models):
    """DA3 rates parts of a subject low-confidence and far (a zebra's chest in a real photo): only regions that
    reach the image border count as background, so the subject gets no holes."""
    h, w = 60, 80
    depth = np.full((h, w), 1.0, np.float32)
    conf = np.full((h, w), 2.0, np.float32)
    depth[:15], conf[:15] = 6.0, 1.0                              # sky band: touches the border
    depth[30:40, 30:45], conf[30:40, 30:45] = 5.0, 1.0            # far-looking, unsure patch inside the subject
    sky = D._da3_sky(depth, conf, np.ones((h, w), bool))
    assert sky[:15].all() and not sky[15:].any()
    disp = np.full((h, w), 5.0, np.float32)                       # DA2-style: the same for zero disparity
    disp[:10] = 0.0
    disp[30:40, 30:45] = 0.0
    s2 = D._sky_from_disparity(disp, np.ones((h, w), bool))
    assert s2[:10].all() and not s2[10:].any()

    def run(feeds):                                               # end to end through the DA3 driver
        x = feeds["pixel_values"]
        hh, ww = x.shape[-2:]
        d = np.full((hh, ww), 1.0, np.float32)
        c = np.full((hh, ww), 2.0, np.float32)
        d[: hh // 4], c[: hh // 4] = 6.0, 1.0
        r0, c0 = hh // 2, ww // 3
        d[r0: r0 + hh // 6, c0: c0 + ww // 5], c[r0: r0 + hh // 6, c0: c0 + ww // 5] = 5.0, 1.0
        K = np.array([[[[300.0, 0, ww / 2], [0, 300.0, hh / 2], [0, 0, 1]]]], np.float32)
        return [d[None, None], c[None, None], np.zeros((1, 1, 3, 4), np.float32), K]
    fake_models(FakeSession(["pixel_values"], ["predicted_depth", "confidence", "extrinsics", "intrinsics"], run))
    res = D.estimate(photo(120, 160), model="da3")
    assert res.sky[:25].all() and not res.sky[63:78, 57:82].any()


def test_area_resampling_is_chunked_exactly(monkeypatch):
    rng = np.random.default_rng(7)
    a = rng.random((1003, 60, 3)).astype(np.float32)
    whole = G.resize(a, (60, 257), "area")
    monkeypatch.setattr(G, "_AREA_CHUNK", 1 << 12)                # force many slices
    assert np.array_equal(G.resize(a, (60, 257), "area"), whole)
    u8 = rng.integers(0, 256, (301, 203, 3), dtype=np.uint8)      # integer input: same as float input
    assert np.allclose(G.resize(u8, (101, 77), "area"), G.resize(u8.astype(np.float32), (101, 77), "area"))


def _rgba01_reference(a):
    """The original as_rgba01 (straightforward float copies), to check the leaner one against."""
    a = np.asarray(a)
    a = a[..., None] if a.ndim == 2 else a
    if a.dtype == np.uint8:
        f = a.astype(np.float32) / 255.0
    elif a.dtype == np.uint16:
        f = a.astype(np.float32) / 65535.0
    elif a.dtype == np.bool_:
        f = a.astype(np.float32)
    elif np.issubdtype(a.dtype, np.integer):
        f = a.astype(np.float32)
        f /= 65535.0 if float(f.max()) > 255.0 else 255.0
    else:
        f = np.nan_to_num(a.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    f = np.clip(f, 0.0, 1.0)
    out = np.ones(f.shape[:2] + (4,), np.float32)
    out[..., :3] = f[..., :1] if f.shape[2] in (1, 2) else f[..., :3]
    if f.shape[2] in (2, 4):
        out[..., 3] = f[..., -1]
    return out


def test_as_rgba01_every_dtype_and_channel_count():
    rng = np.random.default_rng(4)
    cases = [rng.integers(0, 256, (5, 6, c)).astype(np.uint8) for c in (1, 2, 3, 4)]
    cases += [rng.integers(0, 256, (5, 6)).astype(np.uint8), rng.integers(0, 65536, (5, 6, 3)).astype(np.uint16),
              rng.random((5, 6, 3)) > 0.5, rng.integers(0, 4000, (5, 6, 4)).astype(np.int32),
              rng.integers(0, 200, (5, 6, 3)).astype(np.int64), rng.random((5, 6, 2)) * 1.5 - 0.2,
              np.array([[[np.nan, np.inf, -np.inf, 0.5]]], np.float64), rng.random((5, 6, 4)).astype(np.float32)]
    for a in cases:
        got = G.as_rgba01(a)
        assert got.dtype == np.float32 and got.shape == a.shape[:2] + (4,)
        assert np.allclose(got, _rgba01_reference(a), atol=1e-6), a.dtype


def test_huge_array_input_is_reduced_with_bounded_memory():
    """Hosts (the Blender extension) pass full-size arrays: a 2600x3400 picture used to peak at ~55x its own
    size in float64 copies (48 MP: ~10 GB). Now it is area-reduced to 2048 first, premultiplied."""
    import tracemalloc
    big = np.random.default_rng(1).integers(0, 256, (2600, 3400, 3), dtype=np.uint8)
    tracemalloc.start()
    try:
        g = B.generate(big, "all", backend=sphere, keep_background=True)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 20 * big.nbytes, f"peak {peak / 1e6:.0f} MB"
    assert g.photo.shape[:2] == (1566, 2048) and g.mesh.n > 50_000 and g.points.n > 150_000
    m, res = g.mesh, g.depth                                  # uvs still follow the photo camera
    rel = (m.positions - g.camera) / g.scale
    u = res.fx * rel[:, 0] / rel[:, 1] + res.cx
    v = res.fy * -rel[:, 2] / rel[:, 1] + res.cy
    H, W = res.depth.shape
    assert np.abs(m.uvs[:, 0] - u / W).max() < 1e-4 and np.abs(m.uvs[:, 1] - (1 - v / H)).max() < 1e-4
    # premultiplied: transparent (black) pixels do not darken a red cut-out; the caller's array is untouched
    red = np.zeros((3001, 1000, 4), np.float32)
    red[..., 0] = 1.0
    red[..., 3] = (np.indices((3001, 1000)).sum(0) % 3 == 0)
    keep = red.copy()
    small = G.reduce_image(red, 1024)
    assert small.shape == (1024, 341, 4) and np.array_equal(red, keep)
    vis = small[..., 3] > 0.01
    assert np.allclose(small[vis, :3], [1, 0, 0], atol=1e-5) and small[..., 3].mean() == pytest.approx(1 / 3, abs=0.01)
    assert G.reduce_image(photo(30, 40), 1024).dtype == np.uint8          # small pictures pass unchanged


def floor_and_wall(cam_h=1.6, wall=20.0, fov=30.0):
    """A camera 1.6 m above a floor, looking level at a wall 20 m away (OpenCV: y down = toward the floor)."""
    def d(h, w, fx, fy, cx, cy):
        ry = ((np.arange(h) + 0.5 - cy) / fy)[:, None] * np.ones((1, w))
        t = np.where(ry > 1e-6, cam_h / np.maximum(ry, 1e-6), np.inf)
        return np.minimum(t, wall).astype(np.float32)
    return fixed_backend(d, fov)


def test_depth_real_keeps_true_geometry_and_auto_squeezes_it():
    img = photo(120, 160)
    real = B.generate(img, "points", backend=floor_and_wall(), keep_background=True, depth="real")
    auto = B.generate(img, "points", backend=floor_and_wall(), keep_background=True)
    assert real.relief["k"] == 1.0 and real.relief["real"] and auto.relief["k"] < 0.9 and not auto.relief["real"]
    rel = (real.points.positions - real.camera) / real.scale   # metres, camera at 0, Chimera3D axes
    floor = np.abs(rel[:, 2] + 1.6) < 2e-3                    # a level floor 1.6 m below the camera
    wall = np.abs(rel[:, 1] - 20.0) < 2e-3                    # an upright wall 20 m ahead
    assert (floor | wall).mean() > 0.98 and floor.sum() > 1000 and wall.sum() > 1000
    rel = (auto.points.positions - auto.camera) / auto.scale
    assert ((np.abs(rel[:, 2] + 1.6) < 2e-3) | (np.abs(rel[:, 1] - 20.0) < 2e-3)).mean() < 0.6  # squeezed: bent
    assert auto.size[1] <= min(auto.size[0], auto.size[2]) * 1.02 < real.size[1] / real.size.max() * auto.size.max()


def test_generate_cleans_size_and_depth_values():
    img = photo(40, 50)
    for bad in (float("nan"), float("inf"), -2, 0, "big", None):
        g = B.generate(img, "points", backend=plane(2.0), keep_background=True, size=bad)
        assert np.isfinite(g.points.positions).all() and g.size.max() == pytest.approx(2.0, rel=1e-5)
    assert B.relief_setting("real") == (1.0, True) and B.relief_setting(" Real ") == (1.0, True)
    assert B.relief_setting("50%") == (0.5, False) and B.relief_setting("2x") == (2.0, False)
    assert B.relief_setting(float("nan")) == (1.0, False) and B.relief_setting(99) == (5.0, False)
    assert B.relief_setting("flat") == (0.0, False) and B.relief_setting("deeper") == (2.0, False)
    assert B.relief_setting(-1) == (0.0, False) and B.relief_setting(None) == (1.0, False)
    with pytest.raises(splatgen.SplatgenError, match="real"):
        B.relief_setting("bananas")
    ref = B.generate(img, "all", backend=plane(2.0), keep_background=True)
    for z in (1e-20, 1e18):                                       # absurd units: same result, no float32 overflow
        g = B.generate(img, "all", backend=plane(z), keep_background=True)
        assert len(g.mesh.faces) == len(ref.mesh.faces) and np.isfinite(g.points.radii).all()
        assert np.allclose(g.points.positions, ref.points.positions, atol=1e-5)
        assert np.median((g.points.positions - g.camera)[:, 1]) / g.scale == pytest.approx(z, rel=1e-4)


def test_backend_results_are_sanitised():
    img = photo(40, 50)
    outs = ({"depth": np.full((40, 50), 2.0), "fx": 0.0}, {"depth": np.full((40, 50), 2.0), "fx": float("nan")},
            {"depth": np.full((40, 50), 2.0), "fx": 30.0, "fy": None, "cx": None},
            np.full((40, 50), 2.0).tolist(), D.DepthResult(depth=np.full((40, 50), 2.0, np.float32), fx=-1.0,
                                                          fy=40.0, cx=25.0, cy=20.0, valid=np.ones((40, 50), bool)))
    for out in outs:
        res = D.estimate(img, backend=lambda rgb, o=out: o)
        assert all(math.isfinite(v) for v in (res.fx, res.fy, res.cx, res.cy)) and res.fx > 0 and res.fy > 0
        g = B.generate(img, "all", result=res, keep_background=True)
        assert np.isfinite(g.points.positions).all() and np.isfinite(g.splats.scales).all() and len(g.mesh.faces)
    with pytest.raises(splatgen.SplatgenError, match="HxW depth"):
        D.estimate(img, backend=lambda rgb: object())


def test_writers_handle_empty_nan_and_far_positions(tmp_path):
    import warnings
    p = str(tmp_path / "e.ply")
    F.write_points_ply(p, np.zeros((0, 3)), np.zeros((0, 4)))
    assert len(F.read_ply(p)["vertex"]) == 0
    F.write_mesh_ply(str(tmp_path / "m.ply"), np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 4)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                             # NaN colours: no cast warnings, black
        F.write_points_ply(p, np.zeros((2, 3)), [[np.nan, 0.5, 9.0, 1], [0, 0, 0, 1]])
    v = F.read_ply(p)["vertex"]
    assert list(v["red"]) == [0, 0] and v["blue"][0] == 255
    rng = np.random.default_rng(2)                                 # SPZ: a 10 km scene stores fewer
    n = 64                                                         # fractional bits instead of failing
    pos = rng.uniform(-5000, 5000, (n, 3)).astype(np.float32)
    q = rng.normal(size=(n, 4)).astype(np.float32)
    z = str(tmp_path / "far.spz")
    F.write_spz(z, pos, np.full((n, 3), 0.5, np.float32), q, np.full((n, 3), 0.5, np.float32), np.full(n, 0.9, np.float32))
    back = F.read_spz(z)
    assert np.abs(back["positions"] - pos).max() < 1e-3
    with pytest.raises(ValueError, match="NaN"):
        F.write_spz(z, np.full((1, 3), np.nan), np.ones((1, 3)), [[1, 0, 0, 0]], np.ones((1, 3)), np.ones(1))


class BrokenResp(FakeResp):
    """Sends fail_after bytes, then raises exc (a dropped connection, a TLS error)."""

    def __init__(self, data, fail_after, exc):
        super().__init__(data)
        self.fail_after, self.exc, self.sent = fail_after, exc, 0

    def read(self, n=-1):
        if self.sent >= self.fail_after:
            raise self.exc
        want = self.fail_after - self.sent if n is None or n < 0 else min(n, self.fail_after - self.sent)
        b = super().read(want)
        self.sent += len(b)
        return b


def test_fetch_interrupted_download_keeps_the_part_and_says_resume(tmp_path, monkeypatch, tiny_model):
    import http.client
    import ssl
    spec, blobs = tiny_model
    for i, exc in enumerate((http.client.IncompleteRead(b"x"), ssl.SSLError("EOF occurred in violation"),
                             ConnectionResetError(54, "Connection reset by peer"), TimeoutError("timed out"))):
        dest = str(tmp_path / f"m{i}")
        failed = set()

        def urlopen(req, timeout=None, exc=exc, failed=failed):
            path = req.full_url.split("/abc123/")[1]
            rng = req.get_header("Range")
            start = int(rng.split("=")[1].rstrip("-")) if rng else 0
            if path == "onnx/model.onnx" and path not in failed:
                failed.add(path)
                return BrokenResp(blobs[path][start:], 1000, exc)
            return FakeResp(blobs[path][start:], 206 if rng else 200)
        monkeypatch.setattr(urllib.request, "urlopen", urlopen)
        with pytest.raises(M.FetchError, match="interrupted after 0.0 MB.*type again to resume"):
            M.fetch("tiny-test", dest)
        assert os.path.getsize(os.path.join(dest, "tiny-test", "onnx", "model.onnx.part")) == 1000
        r = M.fetch("tiny-test", dest)                            # resumes (Range) and verifies sha256
        assert r["downloaded"] == 2 and M.installed("tiny-test", dest)


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs a non-root user")
def test_fetch_into_a_folder_you_cannot_write(tmp_path, monkeypatch, tiny_model):
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    ro = tmp_path / "ro"
    ro.mkdir()
    os.chmod(ro, 0o500)
    try:
        with pytest.raises(M.FetchError, match="cannot write to .*CHIMERA3D_MODELS"):
            M.fetch("tiny-test", str(ro))
    finally:
        os.chmod(ro, 0o700)


def test_photo_points_count_and_kind_inference(c3d, tmp_path, monkeypatch):
    """'points=50000' (the Chimera Head's form) used to be read as the kind 'points' with the default count."""
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", sphere)
    img = write_png(tmp_path / "ball.png", photo(96, 128))
    ok, res = c3d(f'photo "{img}" points=3000')
    assert ok, res
    d = res[0]["data"]
    assert d.get("points") == "ball" and 1500 < d["point_count"] <= 3000 and "mesh" not in d
    ok, res = c3d(f'photo "{img}" all --points 2k')
    d = res[0]["data"]
    assert ok and 500 < d["mesh_verts"] <= 2000 and 500 < d["point_count"] <= 2000 and d["splat_count"] <= 2000
    ok, res = c3d(f'photo "{img}" mesh points=1,500')             # an explicit kind wins; the count caps the mesh
    d = res[0]["data"]
    assert ok and "points" not in d and 500 < d["mesh_verts"] <= 1500
    ok, res = c3d(f'photo "{img}" --points lots')
    assert not ok and "use a number like 50000" in res[-1]["message"]
    ok, res = c3d(f'photo "{img}" --points 0 --name zero')       # 0 / auto = by detail
    assert ok and res[0]["data"]["mesh_verts"] > 5000


def test_photo_depth_real_and_the_squeeze_note(c3d, tmp_path, monkeypatch):
    def deep(rgb):                                                # a card 1 m away in front of a wall 30 m away
        h, w = rgb.shape[:2]
        z = np.full((h, w), 30.0, np.float32)
        z[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = 1.0
        fx, fy, cx, cy = G.intrinsics_from_fov(w, h, 30.0)
        return {"depth": z, "fx": fx, "fy": fy, "cx": cx, "cy": cy}
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", deep)
    img = write_png(tmp_path / "card.png", photo(64, 64))
    ok, res = c3d(f'photo "{img}" points --keep-background')
    msg = res[0]["message"]
    assert ok and "depth squeezed to" in msg.splitlines()[2] and "--depth real" in msg and len(msg.splitlines()) == 3
    sq = res[0]["data"]["size"]
    ok, res = c3d(f'photo "{img}" points --keep-background --depth real')
    assert ok and "squeezed" not in res[0]["message"] and res[0]["data"]["relief_kept"] == 1.0
    real = res[0]["data"]["size"]
    assert sq[1] <= min(sq[0], sq[2]) * 1.02 and real[1] > 1.5 * min(real[0], real[2])
    assert c3d.load().objects["card2"].meta["photo"]["depth"] == "real"
    ok, res = c3d(f'photo "{img}" points --depth 50%')            # an explicit relief: no note
    assert ok and "squeezed" not in res[0]["message"]
    ok, res = c3d(f'photo "{img}" --depth bananas')
    assert not ok and "real" in res[-1]["message"] and "Traceback" not in res[-1]["message"]


def test_depthmap_of_a_cutout_and_object_names(c3d, tmp_path, monkeypatch):
    from PIL import Image
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", sphere)
    a = np.full((60, 80), 255, np.uint8)
    a[:, :20] = 0
    img = write_png(tmp_path / "cut.png", photo(60, 80, a))
    out = tmp_path / "d.png"
    ok, res = c3d(f'depthmap "{img}" "{out}"')
    assert ok, res
    px = np.asarray(Image.open(out))
    assert (px[:, :20] == 0).all() and px[:, 25:].any()           # transparent = no depth = black
    empty = write_png(tmp_path / "empty.png", photo(20, 20, np.zeros((20, 20))))
    ok, res = c3d(f'depthmap "{empty}"')
    assert not ok and "transparent" in res[-1]["message"]
    ok, res = c3d(f'photo "{img}" --name "my.cat v2"')            # Mixxer slugs: no dots or spaces
    assert ok and "my_cat_v2" in c3d.load().objects


def test_standalone_cli_one_line_errors_and_big_scenes(tmp_path, monkeypatch, capsys):
    from splatgen import __main__ as cli
    monkeypatch.setenv(D.ENV_FAKE, "sphere")
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", None)
    img = write_png(tmp_path / "ball.png", photo(48, 64))
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        ro = tmp_path / "ro"
        ro.mkdir()
        os.chmod(ro, 0o500)
        try:
            assert cli.main([img, "--out", str(ro / "x"), "--as", "points"]) == 1
        finally:
            os.chmod(ro, 0o700)
        err = capsys.readouterr().err
        assert err.startswith("error:") and "Traceback" not in err and "--out" in err
    out = tmp_path / "big"
    assert cli.main([img, "--out", str(out), "--as", "all", "--size", "5000"]) == 0
    back = F.read_spz(str(out / "ball__splat.spz"))
    assert np.ptp(back["positions"], axis=0).max() == pytest.approx(5000, rel=0.01)
    assert cli.main([img, "--out", str(tmp_path / "n"), "--as", "points", "--size", "nan", "--depth", "real"]) == 0
    meta = json.load(open(tmp_path / "n" / "ball__c3d.json"))
    assert all(math.isfinite(v) for v in meta["bbox"][0] + meta["bbox"][1]) and meta["relief"]["real"]


def test_new_folders_leave_no_sidecars(tmp_path, monkeypatch):
    """exFAT on macOS writes a '._<folder>' file for every folder created (models fetch, writers): remove
    those for folders we create, and nothing else."""
    real_makedirs = os.makedirs

    def exfat_makedirs(path, exist_ok=False):
        new = []
        p = os.path.abspath(path)
        while not os.path.isdir(p):
            new.append(p)
            p = os.path.dirname(p)
        real_makedirs(path, exist_ok=exist_ok)
        for d in new:
            open(os.path.join(os.path.dirname(d), "._" + os.path.basename(d)), "wb").close()
    monkeypatch.setattr(os, "makedirs", exfat_makedirs)
    monkeypatch.setattr(sys, "platform", "darwin")
    w = tmp_path / "w"
    (w / "old").mkdir(parents=True)
    (w / "._old").write_bytes(b"theirs")                         # a sidecar we did not make stays
    F.write_png(str(w / "old" / "a" / "b" / "x.png"), np.zeros((2, 2, 3), np.uint8))
    assert sorted(os.listdir(w)) == ["._old", "old"]
    assert os.listdir(w / "old") == ["a"] and os.listdir(w / "old" / "a") == ["b"]
    M.ensure_dir(str(w / "new" / "deep"))
    assert sorted(os.listdir(w)) == ["._old", "new", "old"] and os.listdir(w / "new") == ["deep"]


def test_session_setup_cpu_default_and_coreml_static_shapes(tmp_path, monkeypatch):
    """CPU by default; CoreML only when asked, with every symbolic dim fixed (static shapes), its compile
    cache in one folder per model, and the CPU provider as fallback. Sessions are cached per size (LRU 2)."""
    import types
    made = []

    class SO:
        def __init__(self):
            self.dims = {}

        def add_free_dimension_override_by_name(self, name, v):
            self.dims[name] = v

    def session(path, so, providers):
        made.append({"path": path, "dims": dict(so.dims), "providers": providers})
        return object()
    fake = types.SimpleNamespace(SessionOptions=SO, GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL=99),
                                 get_available_providers=lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
                                 InferenceSession=session)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    D.clear_sessions()
    model = tmp_path / "m.onnx"
    model.write_bytes(b"x")
    dims = {"batch_size": 1, "num_images": 1, "height": 336, "width": 504}
    s1 = D.get_session(str(model), dims)
    assert D.get_session(str(model), dims) is s1 and len(made) == 1            # cached
    assert made[0]["providers"] == ["CPUExecutionProvider"] and made[0]["dims"] == dims
    D.get_session(str(model), dims, provider="coreml", cache_dir=str(tmp_path / "cm"), key="da3-small")
    name, opts = made[1]["providers"][0]
    assert name == "CoreMLExecutionProvider" and made[1]["providers"][1] == "CPUExecutionProvider"
    assert opts["RequireStaticInputShapes"] == "1" and opts["ModelFormat"] == "MLProgram"
    assert opts["ModelCacheDirectory"] == str(tmp_path / "cm" / "da3-small") and os.path.isdir(opts["ModelCacheDirectory"])
    D.get_session(str(model), {**dims, "width": 490})                          # a third size: LRU keeps 2
    assert len(D._SESSIONS) == D.MAX_SESSIONS
    D.clear_sessions()


# --------------------------------------------------------------------------------------------- photo-real tuning
def card_on_wall(near=1.0, far=3.0, blur=0, fov=60.0):
    """A card (middle third of the picture) at `near` in front of a wall at `far`; blur = pixels of linear
    ramp a depth network would draw across the silhouette (in log depth)."""
    def d(h, w, *k):
        z = np.full((h, w), far, np.float32)
        z[h // 3: 2 * h // 3, w // 3: 2 * w // 3] = near
        if blur:
            lz = np.log(z)
            for _ in range(blur):                                # box-blur in log depth: a ramp of ~blur px
                lz = (np.roll(lz, 1, 1) + lz + np.roll(lz, -1, 1)) / 3.0
                lz = (np.roll(lz, 1, 0) + lz + np.roll(lz, -1, 0)) / 3.0
            z = np.exp(lz).astype(np.float32)
        return z
    return fixed_backend(d, fov)


def _camera_view(gen, m):
    """Mesh vertices -> photo pixel coordinates and camera depth (metres of the model)."""
    rel = (m.positions - gen.camera) / gen.scale
    r = gen.depth
    return r.fx * rel[:, 0] / rel[:, 1] + r.cx, r.fy * -rel[:, 2] / rel[:, 1] + r.cy, rel[:, 1]


def _covered(gen, m, w, h):
    """Share of photo pixels covered by the mesh seen from the photo camera (point-in-triangle per pixel)."""
    u, v, _ = _camera_view(gen, m)
    tri = np.stack([u[m.faces], v[m.faces]], -1)                 # (F, 3, 2)
    hit = np.zeros((h, w), bool)
    ys, xs = np.mgrid[0:h, 0:w]
    P = np.stack([xs + 0.5, ys + 0.5], -1).reshape(-1, 2)
    lo = np.floor(tri.min(1)).astype(int)
    hi = np.ceil(tri.max(1)).astype(int)
    for (x0, y0), (x1, y1), t in zip(lo, hi, tri):               # small pictures only
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x0 >= x1 or y0 >= y1:
            continue
        sub = np.stack(np.meshgrid(np.arange(x0, x1) + 0.63, np.arange(y0, y1) + 0.71), -1).reshape(-1, 2)
        a, b, c = t                                              # off-centre samples: no exact ties on shared edges
        d1 = (sub[:, 0] - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (sub[:, 1] - b[1])
        d2 = (sub[:, 0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (sub[:, 1] - c[1])
        d3 = (sub[:, 0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (sub[:, 1] - a[1])
        inside = ~(((d1 < 0) | (d2 < 0) | (d3 < 0)) & ((d1 > 0) | (d2 > 0) | (d3 > 0)))
        q = sub[inside].astype(int)
        hit[q[:, 1], q[:, 0]] = True
    return hit[1:-1, 1:-1].mean()                               # the outer ring sits between pixel centres


def test_edge_skirts_close_the_silhouette_gap_without_rubber_sheets():
    """Old rule: depth-edge pixels on both sides were removed -> a gap (dark outline) around every silhouette.
    Skirts: both sides stay, the triangles across the jump move back to the wall: no gap, no sheet."""
    img = photo(60, 90)
    res = D.estimate(img, backend=card_on_wall(1.0, 3.0))
    skirt = B.generate(img, "mesh", result=res, keep_background=True, depth="real")
    drop = B.generate(img, "mesh", result=res, keep_background=True, depth="real", edges="drop")
    cov_s, cov_d = _covered(skirt, skirt.mesh, 90, 60), _covered(drop, drop.mesh, 90, 60)
    assert cov_s > 0.995 and cov_d < 0.96                         # the old outline gap is gone
    for g in (skirt, drop):
        zz = _camera_view(g, g.mesh)[2][g.mesh.faces]
        assert (zz.max(1) / zz.min(1)).max() < 1.05               # no triangle spans card and wall
    _, _, z = _camera_view(skirt, skirt.mesh)
    assert (np.abs(z - 1.0) < 1e-3).sum() > 100 and (np.abs(z - 3.0) < 1e-3).sum() > 1000
    assert skirt.mesh.n > len(np.unique(skirt.mesh.uvs, axis=0))  # skirt copies share their photo pixel
    # the card keeps its full size (the old rule shaved its rim off)
    card = np.abs(z - 1.0) < 1e-3
    u = _camera_view(skirt, skirt.mesh)[0][card]
    assert u.min() < 30.6 and u.max() > 59.4                     # columns 30..59: pixel centres 30.5..59.5


def test_flying_pixels_snap_to_a_side_and_grazing_floors_stay_smooth():
    img = photo(60, 90)
    res = D.estimate(img, backend=card_on_wall(1.0, 3.0, blur=2))
    gen = B.generate(img, "points", result=res, keep_background=True, depth="real")
    z = ((gen.points.positions - gen.camera) / gen.scale)[:, 1]
    between = (z > 1.15) & (z < 2.6)                              # floating between card and wall
    assert between.mean() < 0.01
    zz = res.depth
    assert ((zz > 1.15) & (zz < 2.6)).mean() > 0.03               # the blurred input had plenty of them
    lz = np.log(np.full((5, 9), 2.0, np.float32))
    lz[:, 4:] = np.log(4.0)
    ch, cv = G.link_cuts(np.exp(lz), np.ones((5, 9), bool), 0.05)
    assert ch[:, 3].all() and ch.sum() == 5 and not cv.any()
    ramp = np.exp(np.linspace(np.log(2.0), np.log(40.0), 30, dtype=np.float32))[:, None] * np.ones((1, 5))
    ch, cv = G.link_cuts(ramp, np.ones(ramp.shape, bool), 0.05)  # a receding floor: every step is large ...
    assert not cv.any()                                           # ... and none stands out: no cut


def test_relief_squeeze_keeps_planes_flat_and_the_photo_unchanged():
    be, n = tilted_plane((0.4, -0.6, -1.0), 3.0, 50.0)
    img = photo(60, 80)
    res = D.estimate(img, backend=be)
    prep = B.prepare(img, res, keep_background=True)
    g = B.make_grid(prep, 4800)
    P = G.unproject(G.compress_depth(g.depth, 2.0, 0.3), *g.K).reshape(-1, 3).astype(np.float64)
    c = P.mean(0)
    _, sv, _ = np.linalg.svd(P - c, full_matrices=False)
    assert sv[2] / sv[0] < 1e-4                                   # still a plane after the squeeze
    z = np.array([1.0, 2.0, 4.0, 100.0, 1e6], np.float32)
    zc = G.compress_depth(z, 1.0, 0.5)
    assert zc[0] == pytest.approx(1.0) and np.all(np.diff(zc) > 0) and zc[-1] < 2.0 + 1e-3   # far -> z0/(1-k)
    assert np.allclose(G.compress_depth(z, 1.0, 0.5, 0.5) - 1.0, (zc - 1.0) * 0.5, rtol=1e-5)
    assert np.allclose(G.compress_depth(z, 1.0, 2.0), 1.0 + (z - 1.0) * 2.0, rtol=1e-5)     # deeper: linear
    gen = B.generate(img, "points", backend=card_on_wall(1.0, 30.0, fov=30.0), keep_background=True)
    assert 0.0 < gen.relief["k"] < gen.relief["near"] <= 1.0      # near parts keep more relief than far ones


def test_da2_sky_rule_keeps_far_walls_and_picks_far_near_by_sky():
    h, w = 60, 80
    wall = np.tile(np.linspace(0.25, 6.8, h, dtype=np.float32)[:, None], (1, w))   # a room: far wall at 3.7%
    res = D.estimate(photo(h, w), backend=lambda rgb: {"disparity": wall})
    assert not res.sky.any()
    ok = res.valid
    assert res.depth[ok].max() / res.depth[ok].min() == pytest.approx(D.DA2_FAR_NO_SKY, rel=0.05)
    sky = wall.copy()
    sky[:10] = 0.0                                               # DA2 gives sky exactly 0
    res = D.estimate(photo(h, w), backend=lambda rgb: {"disparity": sky})
    assert res.sky[:10].all() and not res.sky[10:].any()
    kept = res.valid & ~res.sky
    assert res.depth[kept].max() / res.depth[kept].min() == pytest.approx(D.DA2_FAR, rel=0.05)
    assert D.da2_far(np.zeros((4, 4), bool)) == D.DA2_FAR_NO_SKY and D.da2_far(None) == D.DA2_FAR_NO_SKY


def test_floating_objects_in_front_of_a_wall_are_kept():
    """A ring floating in front of a wall (1.3% of the picture) used to become an 'island' once its edge
    pixels were removed, and the 2% island rule deleted it."""
    def ring(h, w, *k):
        z = np.full((h, w), 3.0, np.float32)
        yy, xx = np.mgrid[0:h, 0:w]
        r = np.hypot(yy - h / 2, xx - w / 3)
        z[(r > 5) & (r < 9)] = 1.2
        return z
    img = photo(90, 120)
    gen = B.generate(img, "mesh", backend=fixed_backend(ring), keep_background=True, depth="real")
    z = _camera_view(gen, gen.mesh)[2]
    assert (np.abs(z - 1.2) < 1e-3).sum() > 50


def test_skirt_meshes_stay_within_the_vertex_budget():
    def checker(h, w, *k):                                       # silhouettes everywhere
        yy, xx = np.mgrid[0:h, 0:w]
        return np.where(((yy // 6) + (xx // 6)) % 2 == 0, 1.0, 2.5).astype(np.float32)
    img = photo(240, 320)
    for cap in (65_535, 5_000):
        gen = B.generate(img, "mesh", backend=fixed_backend(checker), keep_background=True, max_mesh_verts=cap)
        # one shrink step used to overshoot to 2,028 vertices for the 5,000 cap (the grid then matched the checker
        # period and had no silhouettes left): the search goes back up toward the budget
        assert 0.9 * cap < gen.mesh.n <= cap and len(gen.mesh.faces) > 0.5 * cap


def test_coreml_cache_only_on_volumes_with_extended_attributes(tmp_path, monkeypatch):
    """On exFAT (the project SSD) ORT's CoreML cache copy fails on macOS '._' files and leaves a broken cache:
    no cache there. A CoreML session that cannot be built runs on the CPU instead of failing."""
    import types
    made = []

    class SO:
        def __init__(self):
            self.dims = {}

        def add_free_dimension_override_by_name(self, name, v):
            self.dims[name] = v

    def session(path, so, providers):
        made.append(providers)
        if fail[0] and providers[0] != "CPUExecutionProvider":
            raise RuntimeError("filesystem error: in copy_file: File exists")
        return types.SimpleNamespace(get_providers=lambda: providers)
    fail = [False]
    fake = types.SimpleNamespace(SessionOptions=SO, GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL=99),
                                 get_available_providers=lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
                                 InferenceSession=session)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    D.clear_sessions()
    model = tmp_path / "m.onnx"
    model.write_bytes(b"x")
    monkeypatch.setattr(D, "fs_type", lambda p: "exfat")
    D.get_session(str(model), {"height": 14, "width": 14}, provider="coreml", cache_dir=str(tmp_path / "cm"))
    assert "ModelCacheDirectory" not in made[-1][0][1] and not (tmp_path / "cm").exists()
    monkeypatch.setattr(D, "fs_type", lambda p: "apfs")
    D.get_session(str(model), {"height": 28, "width": 14}, provider="coreml", cache_dir=str(tmp_path / "cm"))
    assert "ModelCacheDirectory" in made[-1][0][1]
    fail[0] = True
    D.get_session(str(model), {"height": 42, "width": 14}, provider="coreml", cache_dir=str(tmp_path / "cm"))
    assert made[-1] == ["CPUExecutionProvider"] and D.PROVIDER_USED[str(model)].startswith("cpu (coreml failed")
    D.clear_sessions()
    assert D.fs_type(str(tmp_path)) in ("", "apfs", "hfs")        # the real call works here (or says unknown)


def test_photo_words_small_models_use(c3d, tmp_path, monkeypatch):
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", sphere)
    img = write_png(tmp_path / "ball.png", photo(64, 80))
    ok, res = c3d(f'photo "{img}" cloud --detail fast')
    assert ok and res[0]["data"].get("points") == "ball" and "mesh" not in res[0]["data"]
    ok, res = c3d(f'photo "{img}" gaussians --name g')
    assert ok and res[0]["data"].get("splats") == "g"
    ok, res = c3d("models ls")
    assert ok and "depth models in" in res[0]["message"]


# --------------------------------------------------------------------------------------------- review fixes
def floor_backend(h_cam=1.5, fov=60.0):
    """A camera h_cam above an endless floor, looking at the horizon (image centre); sky (no depth) above it."""
    def fn(rgb):
        h, w = rgb.shape[:2]
        fx, fy, cx, cy = G.intrinsics_from_fov(w, h, fov)
        ry = (np.arange(h) + 0.5 - cy) / fy                       # OpenCV y (down) of each row's rays
        z = np.where(ry > 1e-6, h_cam / np.maximum(ry, 1e-9), 0.0)
        z = np.repeat(z[:, None], w, 1).astype(np.float32)
        return {"depth": z, "fx": fx, "fy": fy, "cx": cx, "cy": cy, "sky": z <= 0}
    return fn


def test_a_far_floor_stays_a_floor_not_a_staircase():
    """Review: the mesh's stretch and diagonal tests have no flank test, so a smooth floor seen at a grazing angle
    was cut everywhere beyond ~20 m and every cut triangle became a vertical skirt: a staircase of risers (dark
    stripes from the side; MoGe landscapes had 5-9% of their faces turned into risers). Those two tests now act
    only next to a real silhouette (a cut link)."""
    img = photo(192, 288)
    gen = B.generate(img, "mesh", backend=floor_backend(), depth="real")
    m = gen.mesh
    P = (m.positions.astype(np.float64) - gen.camera) / gen.scale
    a, b, c = P[m.faces[:, 0]], P[m.faces[:, 1]], P[m.faces[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    riser = n[:, 1] < -0.9                                        # faces turned to face the camera: skirts
    far = P[m.faces][:, :, 1].max(1)
    band = (far > 8) & (far < 30)
    assert band.sum() > 5000 and riser[band].mean() < 0.02        # was 11% (risers in every far row)
    assert riser.mean() < 0.08                                     # was 17%; what is left hugs the horizon
    assert np.percentile(np.abs(P[:, 2] + 1.5), 90) < 1e-3         # the floor is still the plane z = -1.5
    # a silhouette still gets its skirt: a card standing on the same floor
    def card_on_floor(rgb):
        d = floor_backend()(rgb)
        z = d["depth"]
        h, w = z.shape
        z[h // 2 - 20:h // 2 + 30, w // 3:w // 2] = 4.0
        return d
    gen = B.generate(img, "mesh", backend=card_on_floor, depth="real")
    zz = _camera_view(gen, gen.mesh)[2][gen.mesh.faces]
    assert (zz.max(1) / zz.min(1)).max() < 1.25                   # no sheet from the card down to the floor
    assert (np.abs(_camera_view(gen, gen.mesh)[2] - 4.0) < 1e-3).sum() > 200


def test_link_flanks_next_to_removed_pixels_are_unknown():
    """Review: a step next to removed pixels (sky) used to see a zero step there, so every steep link near the
    horizon was cut. Removed pixels count as unknown now, like the picture border: the other flank decides."""
    ramp = np.exp(np.linspace(np.log(2.0), np.log(40.0), 30, dtype=np.float32))[:, None] * np.ones((1, 5), np.float32)
    keep = np.ones(ramp.shape, bool)
    keep[27:] = False                                             # the far rows are sky
    ch, cv = G.link_cuts(ramp, keep, 0.05)
    assert not cv.any() and not ch.any()                          # was: the links of rows 24-26 cut
    jump = np.full((30, 5), 2.0, np.float32)
    jump[15:] = 6.0                                               # a real silhouette right next to the sky
    keep = np.ones(jump.shape, bool)
    keep[17:] = False
    ch, cv = G.link_cuts(jump, keep, 0.05)
    assert cv[14].all() and cv.sum() == 5


def test_coreml_noise_on_stdout_is_hidden(capfd):
    """Review: macOS CoreML printed 'getattrlist failed ...' (no newline) to fd 1 for every cache file on the exFAT
    SSD, which glued itself onto the command's result line."""
    if sys.platform == "win32":
        pytest.skip("no C library handle for printf here")
    import ctypes
    libc = ctypes.CDLL(None)
    print("before")
    with D.quiet_stdout():
        libc.printf(b"getattrlist failed with error = 22 @ FileUpdateIdentifier")   # buffered C stdio
        os.write(1, b"raw noise")
    print("photo cat: added cat")
    assert capfd.readouterr().out == "before\nphoto cat: added cat\n"
    with D.quiet_stdout(False):
        print("shown")
    assert capfd.readouterr().out == "shown\n"


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple's CoreML cache is a macOS matter")
def test_coreml_cache_goes_to_the_data_folder(c3d, monkeypatch):
    """Review: with CHIMERA3D_DEPTH_EP=coreml macOS kept ~80 MB a model in ~/Library/Caches (the system disk).
    The photo commands point CFFIXED_USER_HOME at the data folder's cache first (CoreFoundation reads it when
    CoreML first runs; checked on this Mac: nothing new under ~/Library/Caches)."""
    from chimera3d import config
    from chimera3d import registry as R
    assert c3d("models ls")[0]                                    # plugins loaded
    g = R.find_command("photo").fn.__globals__
    sg = g["_core"]()
    monkeypatch.setenv("CFFIXED_USER_HOME", "x")
    monkeypatch.delenv("CFFIXED_USER_HOME")                      # restored to 'unset' after the test
    monkeypatch.delenv(D.ENV_EP, raising=False)
    g["_coreml_cache_home"](sg)
    assert "CFFIXED_USER_HOME" not in os.environ                  # CPU (default): nothing to do
    monkeypatch.setenv(D.ENV_EP, "coreml")
    base = os.path.join(config.cache_dir(), "coreml", "home")
    done = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    stale = os.path.join(base, done.stdout.strip())               # left by a process that has ended
    os.makedirs(os.path.join(stale, "Library", "Caches"))
    os.makedirs(os.path.join(base, "keep_me"))
    g["_coreml_cache_home"](sg)
    home = os.environ["CFFIXED_USER_HOME"]
    assert home == os.path.join(base, str(os.getpid())) and os.path.isdir(home)
    assert not os.path.exists(stale) and os.path.isdir(os.path.join(base, "keep_me"))   # never reused: removed
    g["_remove_tree"](sg, home)                                   # what runs at exit
    assert not os.path.exists(home)
    monkeypatch.setenv("CFFIXED_USER_HOME", "/somewhere/else")
    g["_coreml_cache_home"](sg)
    assert os.environ["CFFIXED_USER_HOME"] == "/somewhere/else"   # the user's own setting wins


def test_detail_words_ultra_means_high(c3d, tmp_path, monkeypatch):
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", sphere)
    img = write_png(tmp_path / "ball.png", photo(64, 80))
    ok, res = c3d(f'photo "{img}" points --detail ultra')
    assert ok and res[0]["data"]["detail"] == "high"


# --------------------------------------------------------------------------------------------- phase 3 fixes
FIRST_LINE = r"photo [\w-]+: added [\w-]+ \((?:mesh [\d,]+ verts, [\d,]+ tris|[\d,]+ points|[\d,]+ splats)\)" \
             r"(?:, [\w-]+ \((?:[\d,]+ points|[\d,]+ splats)\))*"


def test_photo_points_and_splats_carry_the_photo(c3d, tmp_path, monkeypatch):
    """K14: photo points and splats get the meta['photo'] the mesh gets (image, camera, fov, kind), so a Mixxer
    export of them writes <slug>__photo.png too. One picture per run, shared; the first line (the Heads parse it)
    keeps its form."""
    import re
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", sphere)
    img = write_png(tmp_path / "ball.png", photo(64, 80))
    out = tmp_path / "out"
    out.mkdir()
    for kind, name in (("points", "ball"), ("splats", "sp")):
        ok, res = c3d(f'photo "{img}" {kind} --detail draft --name {name}')
        assert ok, res
        first = res[0]["message"].splitlines()[0]
        assert re.fullmatch(FIRST_LINE, first) and first.startswith(f"photo {name}: added {name} (")
        sc = c3d.load()
        o = sc.objects[name]
        ph = o.meta["photo"]
        assert o.kind == kind and ph["kind"] == kind and res[0]["data"]["image"] == ph["image"]
        assert ph["image"] in sc.images and os.path.samefile(ph["source"], img)
        blob, mime = sc.images[ph["image"]]
        assert mime == "image/png" and F.read_png_size(blob) == (80, 64, 4)
        assert len(ph["camera"]) == 3 and ph["camera"][1] < -0.5 and len(ph["fov"]) == 2 and ph["camera_looks"] == "+Y"
        ok, res = c3d(f'export "{out}" mixxer --obj {name}')
        assert ok, res
        names = sorted(os.path.basename(f) for f in res[0]["files"])
        assert names == [f"{name}__mesh.glb", f"{name}__photo.png"], names
        assert f"+ {name}__photo.png" in res[0]["message"]
    n_images = len(c3d.load().images)
    ok, res = c3d(f'photo "{img}" all --detail draft --name trio')
    assert ok and re.fullmatch(FIRST_LINE, res[0]["message"].splitlines()[0]), res
    sc = c3d.load()
    objs = [sc.objects[n] for n in ("trio", "trio_points", "trio_splats")]
    assert [o.meta["photo"]["kind"] for o in objs] == ["mesh", "points", "splats"]
    assert len({o.meta["photo"]["image"] for o in objs}) == 1 and len(sc.images) == n_images + 1
    assert sc.materials[objs[0].materials[0]].texture == objs[0].meta["photo"]["image"]
    assert all(o.meta["photo"]["camera"] == objs[0].meta["photo"]["camera"] and
               o.meta["photo"]["fov"] == objs[0].meta["photo"]["fov"] for o in objs)


def flat_wall(rgb):
    """A wall 2 m in front of the camera (square pixels, 60 deg)."""
    h, w = rgb.shape[:2]
    fx, fy, cx, cy = G.intrinsics_from_fov(w, h, 60.0)
    return {"depth": np.full((h, w), 2.0, np.float32), "fx": fx, "fy": fy, "cx": cx, "cy": cy}


def test_point_radius_covers_the_grid():
    """Round dots on a square grid cover it from the photo camera when radius >= spacing / sqrt(2)."""
    img = photo(48, 64)
    prep = B.prepare(img, D.estimate(img, backend=flat_wall), True)

    def ratio(p):
        xs = np.unique(np.round(p.positions[:, 0].astype(np.float64), 7))
        return float(np.median(p.radii)) / float(np.median(np.diff(xs)))
    assert B.POINT_RADIUS >= 1 / math.sqrt(2)
    assert ratio(B.make_points(prep)) == pytest.approx(B.POINT_RADIUS, rel=0.01)
    assert ratio(B.make_points(prep, radius=0.6)) == pytest.approx(0.6, rel=0.01)
    for bad in (float("nan"), -1, 0, "big", None):
        assert ratio(B.make_points(prep, radius=bad)) == pytest.approx(B.POINT_RADIUS, rel=0.01)
    # generate() keeps 0.6 by default until the Blender extension's external runner (radii_from_grid) uses
    # POINT_RADIUS too; the c3d photo command passes POINT_RADIUS
    g = B.generate(img, "points", backend=flat_wall, keep_background=True)
    assert ratio(g.points) == pytest.approx(B.POINT_RADIUS_LEGACY, rel=0.01)
    g = B.generate(img, "points", backend=flat_wall, keep_background=True, point_radius=B.POINT_RADIUS)
    assert ratio(g.points) == pytest.approx(B.POINT_RADIUS, rel=0.01)


def test_photo_points_cover_the_photo_from_its_camera(c3d, tmp_path, monkeypatch):
    """Review (phase 3): radii were 0.6 x the point spacing; round dots on a square grid need 0.707, so seen from
    the photo camera the cloud showed a grid of pinholes (the room photo: mean error 4.30/255, p90 28.3; Blender's
    Cycles the same). With POINT_RADIUS 0.75: 0.96/255. Here: a wall, rendered by c3d from the photo camera at
    1.4x and 4x the point grid (0.6 left a quarter of the pixels darker)."""
    from PIL import Image
    from chimera3d.scene import Camera, Obj
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", flat_wall)
    yy, xx = np.mgrid[0:64, 0:80]
    smooth = np.stack([60 + xx * 150 // 79, 60 + yy * 150 // 63, np.full_like(xx, 140)], -1).astype(np.uint8)
    img = write_png(tmp_path / "wall.png", smooth)
    ok, res = c3d(f'photo "{img}" points --keep-background --detail draft --name wall')
    assert ok and res[0]["data"]["point_count"] == 80 * 64, res
    sc = c3d.load()
    ph = sc.objects["wall"].meta["photo"]
    sc.add(Obj(name="pc", kind="camera", data=Camera(lens_mm=18 / math.tan(math.radians(ph["fov"][0]) / 2)),
               location=tuple(ph["camera"]), rotation=(90.0, 0.0, 0.0)))
    sc.active_camera = "pc"
    sc.meta["resolution"] = [80, 64]
    sc.world = {"color": [0, 0, 0], "strength": 1.0}
    sc.save(c3d.scene_path)
    for width in (112, 320):
        out = str(tmp_path / f"wall_{width}.png")
        ok, res = c3d(f'render "{out}" --view camera --size {width}')
        assert ok, res
        a = np.asarray(Image.open(out).convert("RGB")).astype(np.int64)
        ref = np.asarray(Image.fromarray(smooth).resize((a.shape[1], a.shape[0]), Image.BILINEAR)).astype(np.int64)
        m = width // 40                                          # (the picture's own border aside)
        dark = a[m:-m, m:-m].sum(2) < 0.9 * ref[m:-m, m:-m].sum(2)
        assert dark.mean() < 0.001, (width, dark.mean())


def test_photo_says_when_a_limit_cut_the_count(c3d, tmp_path, monkeypatch):
    """Review (phase 3): '--points 500000 splats' made 249,696 splats without a word (MAX_SPLATS). Now the third
    line says so; the same for the Mixxer vertex limit of a mesh alone, 1,000,000 points and the least count.
    A photo with fewer pixels than a limit is what limits the count there: no note."""
    from chimera3d import registry as R
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", sphere)
    monkeypatch.setattr(B, "MAX_SPLATS", 2000)                   # (read when the command runs)
    img = write_png(tmp_path / "ball.png", photo(96, 128))     # 12,288 pixels: more than the caps below
    ok, res = c3d(f'photo "{img}" splats --points 5000 --keep-background')
    assert ok, res
    lines = res[0]["message"].splitlines()
    assert lines[0].startswith("photo ball: added ball (") and lines[0].endswith(" splats)") and len(lines) == 3
    assert "splats capped at 2,000 (keeps the PLY under ~17 MB for Chimera)" in lines[2]
    assert res[0]["data"]["splat_count"] <= 2000 and res[0]["data"]["capped"]
    ok, res = c3d(f'photo "{img}" splats --points 1500 --keep-background --name under')
    assert ok and "capped" not in res[0]["message"] and "capped" not in res[0]["data"]
    small = write_png(tmp_path / "small.png", photo(30, 40))   # 1,200 pixels < 2,000: the photo limits
    ok, res = c3d(f'photo "{small}" splats --points 5000 --keep-background')
    assert ok and "capped" not in res[0]["message"] and res[0]["data"]["splat_count"] <= 1200
    monkeypatch.setattr(B, "MIXXER_MAX_VERTS", 1000)
    ok, res = c3d(f'photo "{img}" mesh --points 3000 --keep-background --name m')
    assert ok and "mesh capped at 1,000 vertices (Mixxer's limit)" in res[0]["message"].splitlines()[2]
    assert res[0]["data"]["mesh_verts"] <= 1000
    ok, res = c3d(f'photo "{img}" all --points 3000 --keep-background --name a')   # the mesh is 'at most' here
    msg = res[0]["message"]
    assert ok and "splats capped at 2,000" in msg and "mesh capped" not in msg and "points capped" not in msg
    assert c3d("models ls")[0]                                   # (plugins loaded)
    monkeypatch.setitem(R.find_command("photo").fn.__globals__, "MAX_COUNT", 5000)
    ok, res = c3d(f'photo "{img}" points --points 8000 --keep-background --name p')
    assert ok and "points capped at 5,000" in res[0]["message"] and res[0]["data"]["point_count"] <= 5000
    ok, res = c3d(f'photo "{img}" points --points 20 --keep-background --name few')
    assert ok and "count raised to 100 (the least)" in res[0]["message"] and res[0]["data"]["point_count"] <= 100


def test_photo_size_and_depth_do_what_the_readme_says(c3d, tmp_path, monkeypatch):
    """Review (phase 3): the README said '--size ... not a number -> 2' (a word is a parser error; only
    splatgen.generate() falls back to 2) and '--depth 0.5 ... half as deep' (it scales the relief along the camera
    rays; after the fit to --size the room photo kept 66%)."""
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", sphere)
    img = write_png(tmp_path / "ball.png", photo(48, 64))
    ok, res = c3d(f'photo "{img}" --size abc')
    assert not ok and "not a number" in res[-1]["message"]
    for value, longest in (("0", 2.0), ("-1", 2.0), ("50cm", 0.5), ("5000", 1000.0)):
        ok, res = c3d(f'photo "{img}" points --size {value} --detail draft')
        assert ok and max(res[0]["data"]["size"]) == pytest.approx(longest, rel=1e-3), (value, res)
    deep = {}
    for value in ("1", "0.5", "2"):
        ok, res = c3d(f'photo "{img}" points --depth {value} --detail draft')
        deep[value] = res[0]["data"]["size"][1]
    assert deep["0.5"] < deep["1"] < deep["2"]                  # flatter, deeper
    assert 0.5 < deep["0.5"] / deep["1"] < 0.95                  # ... but not exactly half (the fit rescales)
    text = open(os.path.join(PLUG, "README.md"), encoding="utf-8").read()
    assert "half as deep" not in text and "not a number -> 2" not in text
    assert "a word like `abc` is" in text and "at most 1000" in text and "not scaled by" in text


def test_two_word_kind_names_in_one_value(c3d, tmp_path, monkeypatch):
    """'point cloud', 'gaussian splats' quoted (or as a tool call's value) name the kind exactly (no 'read as')."""
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", sphere)
    img = write_png(tmp_path / "ball.png", photo(48, 64))
    for words, kind in (('"point cloud"', "points"), ("'Gaussian Splats'", "splats"), ('"gaussian splatting"', "splats"),
                        ('"point clouds"', "points"), ("'depth mesh'", "mesh")):
        ok, res = c3d(f'photo "{img}" {words} --detail draft')
        assert ok and kind in res[0]["data"] and "read '" not in res[0]["message"], (words, res)


def test_two_word_kind_names_unquoted(c3d, tmp_path, monkeypatch):
    """The registry absorbs a second word naming the same choice ('point cloud', 'gaussian splats')."""
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", sphere)
    img = write_png(tmp_path / "ball.png", photo(48, 64))
    ok, res = c3d(f'photo "{img}" point cloud --detail draft')
    assert ok and "points" in res[0]["data"], res
    ok, res = c3d(f'photo "{img}" gaussian splats --detail draft --name g')
    assert ok and res[0]["data"].get("splats") == "g", res


# ---------------------------------------------------------------- the sweep

def test_photo_and_depthmap_complete_a_picture_name(c3d, tmp_path, monkeypatch):
    """K12: 'photo kitty points' with kitty.png beside it said "no image at 'kitty'. did you mean kitty.png?"; now
    the name is completed (file_ops.find_input) and the result says which file was used."""
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", sphere)
    monkeypatch.chdir(tmp_path)
    write_png(tmp_path / "kitty.png", photo(48, 64))
    ok, res = c3d("photo kitty points --detail draft")
    assert ok and "used kitty.png for 'kitty'" in res[0]["message"] and res[0]["data"]["points"] == "kitty", res
    ok, res = c3d(f'depthmap kitty "{tmp_path / "d.png"}" --detail draft')
    assert ok and "used kitty.png for 'kitty'" in res[0]["message"] and os.path.isfile(tmp_path / "d.png"), res
    ok, res = c3d("photo kity points --detail draft")           # a near miss: the image reader's own words
    assert not ok and "did you mean kitty.png" in res[-1]["message"]


def test_photo_reads_a_size_typed_alone(c3d, tmp_path, monkeypatch):
    """'photo cat.png 3m' said "as: '3m' is not one of mesh, points, splats, all"; a length word is --size."""
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", sphere)
    img = write_png(tmp_path / "ball.png", photo(48, 64))
    ok, res = c3d(f'photo "{img}" 3m --detail draft')
    assert ok and abs(max(res[0]["data"]["size"]) - 3.0) < 1e-6, res

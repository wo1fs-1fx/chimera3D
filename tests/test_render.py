"""Tests for the pure-numpy preview renderer (chimera3d/render) and its commands."""
import io
import math
import os

import numpy as np
import pytest

from chimera3d.scene import (Camera, CameraAnim, Light, Material, Mesh, Obj, Points, Scene, Splats,
                             look_at_matrix3, matrix3_to_quat)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def cube_mesh(size=2.0, colors=None):
    h = size / 2.0
    v, f = [], []
    faces = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
             ((0, 1, 0), (-1, 0, 0), (0, 0, 1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
             ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (1, 0, 0), (0, -1, 0))]
    for n, a, b in faces:
        n, a, b = np.array(n, float), np.array(a, float), np.array(b, float)
        base = len(v)
        for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            v.append(n * h + a * h * sa + b * h * sb)
        f += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    m = Mesh(np.array(v), np.array(f), smooth=False)
    fn = m.face_normals()
    cen = m.positions[m.faces].mean(axis=1)
    flip = (fn * cen).sum(axis=1) < 0
    m.faces[flip] = m.faces[flip][:, ::-1]
    if colors is not None:
        m.colors = np.tile(np.asarray(colors, np.float32)[None, :], (m.n_verts, 1))
    return m


def sphere_mesh(r=1.0, nu=48, nv=24):
    th = np.linspace(0, np.pi, nv + 1)
    ph = np.linspace(0, 2 * np.pi, nu + 1)[:-1]
    T, P = np.meshgrid(th, ph, indexing="ij")
    pts = np.stack([r * np.sin(T) * np.cos(P), r * np.sin(T) * np.sin(P), r * np.cos(T)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(nv), np.arange(nu), indexing="ij")
    a = (i * nu + j).ravel()
    b = (i * nu + (j + 1) % nu).ravel()
    c = ((i + 1) * nu + j).ravel()
    d = ((i + 1) * nu + (j + 1) % nu).ravel()
    f = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])
    m = Mesh(pts, f, smooth=True)
    fn = m.face_normals()
    cen = m.positions[m.faces].mean(axis=1)
    flip = (fn * cen).sum(axis=1) < 0
    m.faces[flip] = m.faces[flip][:, ::-1]
    return m


def quad_mesh(size=2.0, z=0.0, uvs=True):
    h = size / 2.0
    m = Mesh(np.array([(-h, -h, z), (h, -h, z), (h, h, z), (-h, h, z)]), np.array([(0, 1, 2), (0, 2, 3)]),
             uvs=np.array([(0, 0), (1, 0), (1, 1), (0, 1)]) if uvs else None, smooth=False)
    return m


def render(sc, view="front", size=128, **kw):
    from chimera3d.render import render_image
    img, info = render_image(sc, view, size, **kw)
    assert img.dtype == np.uint8 and img.shape[2] == 4
    return img, info


def bg_rgb(sc):
    from chimera3d.render import tonemap
    from chimera3d.render.shading import world_color
    return np.round(tonemap(world_color(sc)[None, :])[0] * 255).astype(int)


def foreground(img, sc, tol=6):
    return (np.abs(img[..., :3].astype(int) - bg_rgb(sc)[None, None, :]).max(axis=2) > tol)


# --------------------------------------------------------------------------
# core image checks
# --------------------------------------------------------------------------

def test_cube_front_is_centred_square():
    sc = Scene()
    sc.add(Obj("cube", "mesh", cube_mesh(2.0)))
    img, info = render(sc, "front", 160)
    fg = foreground(img, sc)
    ys, xs = np.nonzero(fg)
    w = xs.max() - xs.min() + 1
    h = ys.max() - ys.min() + 1
    assert abs(w - h) <= 2                                  # square
    assert abs((xs.min() + xs.max()) / 2 - 79.5) <= 1.5     # centred
    assert abs((ys.min() + ys.max()) / 2 - 79.5) <= 1.5
    assert 0.25 < fg.mean() < 0.7
    assert abs(fg.mean() - w * h / 160 ** 2) < 0.02         # filled square, no holes
    assert info["view"] == "front" and not info["empty"]


def test_views_look_from_the_right_sides():
    # a red block at -Y (front) and a blue block at +Y (back) on a grey slab
    sc = Scene()
    sc.materials["red"] = Material("red", color=(0.8, 0.02, 0.02, 1))
    sc.materials["blue"] = Material("blue", color=(0.02, 0.02, 0.8, 1))
    sc.add(Obj("slab", "mesh", cube_mesh(1.0), scale=(1.0, 2.0, 1.0)))
    sc.add(Obj("front", "mesh", cube_mesh(0.6), location=(0, -1.3, 0), materials=["red"]))
    sc.add(Obj("back", "mesh", cube_mesh(0.6), location=(0, 1.3, 0), materials=["blue"]))
    img, _ = render(sc, "front", 96)
    c = img[48, 48, :3].astype(int)
    assert c[0] > c[2] + 40                                  # front view sees the red one
    img, _ = render(sc, "back", 96)
    c = img[48, 48, :3].astype(int)
    assert c[2] > c[0] + 40
    img, _ = render(sc, "right", 96)                         # right view: -Y (red) is on the left
    xs = np.flatnonzero(foreground(img, sc)[48])
    left, right = img[48, xs.min() + 3, :3].astype(int), img[48, xs.max() - 3, :3].astype(int)
    assert left[0] > left[2] + 40 and right[2] > right[0] + 40
    img, _ = render(sc, "top", 96)                           # top view: +Y (blue) is up
    ys = np.flatnonzero(foreground(img, sc)[:, 48])
    top, bottom = img[ys.min() + 3, 48, :3].astype(int), img[ys.max() - 3, 48, :3].astype(int)
    assert top[2] > top[0] + 40 and bottom[0] > bottom[2] + 40


def test_nearer_object_occludes_farther():
    sc = Scene()
    sc.materials["red"] = Material("red", color=(0.9, 0.02, 0.02, 1))
    sc.materials["green"] = Material("green", color=(0.02, 0.9, 0.02, 1))
    sc.add(Obj("near", "mesh", cube_mesh(1.0), location=(0, -2, 0), materials=["red"]))
    sc.add(Obj("far", "mesh", cube_mesh(2.0), location=(0, 2, 0), materials=["green"]))
    img, _ = render(sc, "front", 128)
    c = img[64, 64, :3].astype(int)
    assert c[0] > 2 * c[1]                                    # red (near) in front of green
    img, _ = render(sc, "back", 128)
    c = img[64, 64, :3].astype(int)
    assert c[1] > 2 * c[0]                                    # from the back, green is nearer


def test_vertex_colors_visible():
    sc = Scene()
    m = sphere_mesh(1.0)
    p = m.positions
    col = np.zeros((m.n_verts, 4), np.float32)
    col[:, 3] = 1
    col[p[:, 0] < 0, 0] = 0.9                                 # left half red
    col[p[:, 0] >= 0, 2] = 0.9                                # right half blue
    m.colors = col
    sc.add(Obj("ball", "mesh", m))
    img, _ = render(sc, "front", 128)
    left, right = img[64, 40, :3].astype(int), img[64, 88, :3].astype(int)
    assert left[0] > left[2] + 60
    assert right[2] > right[0] + 60


def test_lights_change_brightness():
    def scene(power, kind="point"):
        sc = Scene()
        sc.add(Obj("ball", "mesh", sphere_mesh(1.0)))
        sc.add(Obj("lamp", "light", Light(kind=kind, power=power), location=(0, -4, 2)))
        return sc
    dim, _ = render(scene(100), "front", 96)
    bright, _ = render(scene(2000), "front", 96)
    assert bright[48, 48, :3].mean() > dim[48, 48, :3].mean() + 20
    # a light behind the ball leaves its front dark
    sc = Scene()
    sc.add(Obj("ball", "mesh", sphere_mesh(1.0)))
    sc.add(Obj("lamp", "light", Light(kind="point", power=2000), location=(0, 4, 0)))
    back_lit, info = render(sc, "front", 96)
    assert info["lights"] == "scene"
    assert back_lit[48, 48, :3].mean() < bright[48, 48, :3].mean() - 40


def test_light_units_match_blender():
    """Radiance from a white matte plane under each light kind, against values measured in
    Cycles (Blender 5.2.2): sun 3 -> 0.7639, point 1000 W at 5 m -> 0.8105, spot -> 0.8105,
    area 100 W at 5 m -> 0.3242 (base colour 0.8)."""
    from chimera3d.render.shading import RigLight, incidence
    P = np.zeros((1, 3))
    alb = 0.8 / math.pi
    sun = RigLight("sun", np.ones(3, np.float32) * 3.0, direction=np.array([0, 0, 1.0], np.float32))
    assert abs(alb * float(incidence(sun, P)[1]) * 3.0 - 0.7639) < 2e-3
    pt = RigLight("point", np.ones(3, np.float32) * 1000.0, position=np.array([0, 0, 5.0]))
    assert abs(alb * float(incidence(pt, P)[1][0]) * 1000.0 - 0.8105) < 2e-3
    area = RigLight("area", np.ones(3, np.float32) * 100.0, position=np.array([0, 0, 5.0]),
                    direction=np.array([0, 0, -1.0], np.float32), radius=0.05)
    assert abs(alb * float(incidence(area, P)[1][0]) * 100.0 - 0.3242) < 2e-3


def test_agx_matches_blender_reference():
    """AgX + Medium High Contrast against Blender 5.2.2's view transform (8-bit PNG values)."""
    from chimera3d.render import tonemap
    greys = {0.0625: 0.2275, 0.17678: 0.4549, 0.5: 0.6980, 1.0: 0.8157, 2.0: 0.8980, 4.0: 0.9608, 16.0: 1.0}
    for v, want in greys.items():
        got = float(tonemap(np.array([[v, v, v]], np.float32))[0, 0])
        assert abs(got - want) < 0.006, (v, got, want)
    got = tonemap(np.array([[0.8, 0.05, 0.05], [0.18, 0.1, 0.05]], np.float32))
    assert np.abs(got[0] - [0.855, 0.263, 0.220]).max() < 0.02
    assert np.abs(got[1] - [0.451, 0.310, 0.180]).max() < 0.02
    assert float(tonemap(np.zeros((1, 3), np.float32)).max()) < 0.01
    ramp = tonemap(np.repeat(np.geomspace(1e-4, 100, 200)[:, None], 3, 1).astype(np.float32))[:, 1]
    assert (np.diff(ramp) >= -1e-6).all()                     # monotonic


def test_isotropic_splat_is_symmetric_blob_of_its_colour():
    sc = Scene()
    sp = Splats(positions=[[0, 0, 0]], scales=[[0.1, 0.1, 0.1]], rotations=[[1, 0, 0, 0]],
                colors=[[1.0, 0.5, 0.0]], opacities=[1.0])
    sc.add(Obj("blob", "splats", sp))
    img, info = render(sc, "front", 129, transparent=True)
    a = img[..., 3].astype(float) / 255.0
    assert info["splats"] == 1
    ys, xs = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    cy, cx = (a * ys).sum() / a.sum(), (a * xs).sum() / a.sum()
    assert abs(cy - 64) < 0.5 and abs(cx - 64) < 0.5         # centred
    assert a.max() > 0.95                                     # opaque core (min(0.99, 1))
    assert np.abs(a - a[::-1, :]).max() < 0.03                # mirror symmetric
    assert np.abs(a - a[:, ::-1]).max() < 0.03
    assert np.abs(a - a.T).max() < 0.03                       # round, not elliptical
    core = img[60:69, 60:69, :3].astype(int)
    assert np.abs(core - [255, 128, 0]).max() <= 3            # sRGB colour shown as-is
    assert a[0, 0] == 0 and a[64, 0] < 0.02                   # falls off to nothing


def test_anisotropic_splat_follows_rotation():
    q = matrix3_to_quat(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]))  # 90 deg about Z
    sc = Scene()
    sc.add(Obj("s", "splats", Splats([[0, 0, 0]], [[0.4, 0.05, 0.05]], [q], [[1, 1, 1]], [1.0])))
    img, _ = render(sc, "top", 128, transparent=True)
    a = img[..., 3]
    # long axis X rotated onto Y: seen from the top it is tall, not wide
    assert (a[:, 64] > 128).sum() > 3 * (a[64, :] > 128).sum()


def test_transparent_background_alpha():
    sc = Scene()
    sc.add(Obj("cube", "mesh", cube_mesh(1.0)))
    img, info = render(sc, "three-quarter", 96, transparent=True)
    assert img[0, 0, 3] == 0 and img[-1, -1, 3] == 0
    assert img[48, 48, 3] == 255
    edge = img[..., 3]
    assert ((edge > 0) & (edge < 255)).any()                  # anti-aliased edges
    opaque, _ = render(sc, "three-quarter", 96)
    assert (opaque[..., 3] == 255).all()
    assert abs(info["coverage"] - (img[..., 3] > 127).mean()) < 0.02


def test_points_are_depth_tested_with_meshes():
    sc = Scene()
    sc.add(Obj("wall", "mesh", cube_mesh(1.0)))
    pts = Points(positions=[[0, -2, 0], [0.0, 2, 0]], colors=[[1, 0, 0, 1], [0, 1, 0, 1]], point_size=0.2)
    sc.add(Obj("dots", "points", pts))
    img, info = render(sc, "front", 128)
    c = img[64, 64, :3].astype(int)
    assert c[0] > 200 and c[1] < 60                            # red dot in front of the cube
    img, _ = render(sc, "back", 128)
    c = img[64, 64, :3].astype(int)
    assert c[1] > 200 and c[0] < 60                            # green dot in front from the back
    assert info["points"] == 2


def test_point_disc_size_follows_world_radius():
    def width(r):
        sc = Scene()
        sc.add(Obj("p", "points", Points([[0, 0, 0], [3, 0, 0], [-3, 0, 0]], [[1, 1, 1, 1]] * 3, radii=[r, 0.01, 0.01])))
        img, _ = render(sc, "front", 200, transparent=True)
        return (img[100, :, 3] > 128).sum()
    assert width(0.4) > 1.7 * width(0.2)


def test_splats_respect_mesh_depth():
    sc = Scene()
    sc.materials["grey"] = Material("grey", color=(0.5, 0.5, 0.5, 1))
    sc.add(Obj("wall", "mesh", cube_mesh(1.0), materials=["grey"]))
    sp = Splats([[0, 1.5, 0]], [[0.3, 0.3, 0.3]], [[1, 0, 0, 0]], [[0, 1, 0]], [1.0])
    sc.add(Obj("blob", "splats", sp))
    front, _ = render(sc, "front", 128)                       # splat hidden behind the cube
    c = front[64, 64, :3].astype(int)
    assert abs(c[1] - c[0]) < 20
    back, _ = render(sc, "back", 128)                         # splat in front of it
    c = back[64, 64, :3].astype(int)
    assert c[1] > c[0] + 100


def test_glass_is_see_through_and_tinted():
    sc = Scene()
    sc.materials["red"] = Material("red", color=(0.9, 0.02, 0.02, 1))
    sc.materials["glass"] = Material("glass", color=(1.0, 1.0, 1.0, 1), roughness=0.0, preset="glass")
    sc.add(Obj("back", "mesh", cube_mesh(1.0), location=(0, 2, 0), materials=["red"]))
    sc.add(Obj("pane", "mesh", cube_mesh(2.0), location=(0, -1, 0), scale=(1, 0.05, 1), materials=["glass"]))
    without = sc.copy()
    without.remove("pane")
    img0, _ = render(without, "front", 128)
    img, info = render(sc, "front", 128)
    c0, c = img0[64, 64, :3].astype(int), img[64, 64, :3].astype(int)
    assert info["glass_tris"] > 0
    assert c[0] > c[1] + 60                                   # the red cube shows through clear glass
    assert np.abs(c - c0).max() < 70                          # ... a little dimmer / hazier
    sc.materials["glass"].color = (0.05, 0.6, 1.0, 1.0)       # cyan glass tints it
    img, _ = render(sc, "front", 128)
    t = img[64, 64, :3].astype(int)
    assert t[0] < c[0] - 40
    sc.materials["glass"].preset = "matte"                     # an opaque pane hides it
    img2, _ = render(sc, "front", 128)
    c2 = img2[64, 64, :3].astype(int)
    assert c2[2] > c2[0]


def test_toon_has_few_tones_and_unlit_is_flat():
    sc = Scene()
    sc.materials["toon"] = Material("toon", color=(0.8, 0.3, 0.1, 1), preset="toon")
    sc.add(Obj("ball", "mesh", sphere_mesh(1.0, 96, 48), materials=["toon"]))
    img, _ = render(sc, "front", 128)
    fg = foreground(img, sc, 20)
    inner = fg & np.roll(fg, 3, 0) & np.roll(fg, -3, 0) & np.roll(fg, 3, 1) & np.roll(fg, -3, 1)
    vals = img[..., 0][inner].astype(int)
    hist = np.bincount(vals // 8, minlength=32)
    assert (hist > 0.04 * inner.sum()).sum() <= 5            # a few flat bands
    sc.materials["toon"].preset = "unlit"
    img, _ = render(sc, "front", 128)
    from chimera3d.scene import linear_to_srgb
    want = np.round(linear_to_srgb(np.array([0.8, 0.3, 0.1])) * 255)
    assert np.abs(img[64, 64, :3].astype(int) - want).max() <= 2


def test_texture_is_sampled():
    from PIL import Image
    tex = np.zeros((8, 8, 3), np.uint8)
    tex[:, :4] = (255, 0, 0)                                  # left half red
    tex[:, 4:] = (0, 0, 255)                                  # right half blue
    buf = io.BytesIO()
    Image.fromarray(tex).save(buf, format="PNG")
    sc = Scene()
    sc.images["tex"] = (buf.getvalue(), "image/png")
    sc.materials["m"] = Material("m", color=(1, 1, 1, 1), texture="tex", preset="unlit")
    sc.add(Obj("quad", "mesh", quad_mesh(2.0), rotation=(90, 0, 0)))  # stands up, faces -Y
    sc.objects["quad"].materials = ["m"]
    img, _ = render(sc, "front", 128)
    left, right = img[64, 40, :3].astype(int), img[64, 88, :3].astype(int)
    assert left[0] > 200 and left[2] < 60
    assert right[2] > 200 and right[0] < 60


def test_shadow_falls_on_the_ground():
    sc = Scene()
    sc.add(Obj("ground", "mesh", quad_mesh(6.0, uvs=False)))
    sc.add(Obj("box", "mesh", cube_mesh(1.0), location=(0, 0, 1.5)))
    sc.add(Obj("sun", "light", Light(kind="sun", power=3.0)))  # straight down
    img, _ = render(sc, "top", 160)
    # the ground just outside the box (lit) vs under it is hidden; compare ring vs far ground
    from chimera3d.render import Renderer
    r = Renderer(sc)
    lt = r.lighting(r.view("top", 64)[0])
    assert lt.key == 0
    # render from the front-ish: the shadow under the box makes the ground darker there
    sc.objects["box"].location = (0, 0, 0.8)
    img, _ = render(sc, "three-quarter", 160)
    lum = img[..., :3].mean(axis=2)
    assert lum.max() - np.percentile(lum, 5) > 60


# --------------------------------------------------------------------------
# robustness
# --------------------------------------------------------------------------

def test_near_plane_clipping_never_explodes():
    sc = Scene()
    sc.add(Obj("room", "mesh", cube_mesh(10.0)))              # the camera sits inside it
    sc.add(Obj("ball", "mesh", sphere_mesh(0.5), location=(2, 0, 0)))
    cam = Obj("cam", "camera", Camera(lens_mm=20, clip_start=0.1))
    cam.location = (0.0, 0.0, 0.0)
    cam.rotation = (90.0, 0.0, -90.0)                         # looks along +X
    sc.add(cam)
    img, info = render(sc, "camera", 128)
    assert info["view"] == "camera" and (img.shape[0], img.shape[1]) == (72, 128)
    assert info["coverage"] > 0.99                            # the walls fill the frame
    c = img[36, 64, :3].astype(int)
    assert np.isfinite(img).all()
    # 20 cm from a wall: side walls cross the near plane, the wall fills the frame
    cam.location = (4.8, 0.0, 0.0)
    img, info = render(sc, "camera", 64)
    assert info["coverage"] > 0.99


def test_clip_project_splits_and_keeps_barycentrics():
    from chimera3d.render.raster import clip_project
    P = np.array([[[0, 0, -2.0], [1, 0, 1.0], [0, 1, 1.0]],      # one vertex in front
                  [[0, 0, -2.0], [1, 0, -2.0], [0, 1, 1.0]],     # two in front
                  [[0, 0, 1.0], [1, 0, 1.0], [0, 1, 1.0]],       # behind: dropped
                  [[0, 0, -2.0], [1, 0, -2.0], [0, 1, -2.0]]])   # all in front
    sx, sy, sz, src, basis, n_full = clip_project(P, 100.0, 50.0, 50.0, 0.5)
    assert n_full == 1 and sorted(src.tolist()) == [0, 1, 1, 3]
    assert (sz >= 0.5 * 0.999).all() and np.isfinite(sx).all() and np.isfinite(sy).all()
    assert np.allclose(basis.sum(axis=2), 1.0, atol=1e-5)
    # vertices of clipped triangles really lie on their source triangles
    for k in range(len(basis)):
        s = src[n_full + k]
        pts = basis[k] @ P[s]
        assert np.allclose(-pts[:, 2] >= 0.5 - 1e-6, True)


def test_degenerate_and_bad_input():
    sc = Scene()
    sc.add(Obj("empty_mesh", "mesh", Mesh(np.zeros((0, 3)), np.zeros((0, 3), int))))
    sc.add(Obj("flat", "mesh", Mesh([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]])))   # zero area
    bad = cube_mesh(1.0)
    bad.positions[0] = np.nan
    bad.faces[0] = [0, 1, 99]                                  # out-of-range index
    sc.add(Obj("bad", "mesh", bad, location=(2, 0, 0)))
    sc.add(Obj("one", "points", Points([[0, 0, 1]], None, point_size=0.05)))
    sc.add(Obj("nanpts", "points", Points([[np.nan, 0, 0], [0, 0, 2]], None)))
    sc.add(Obj("nansplat", "splats", Splats([[np.nan, 0, 0], [0, 0, -1]], [[0.1] * 3, [0.1] * 3],
                                            [[1, 0, 0, 0], [0, 0, 0, 0]], [[1, 0, 0], [0, 1, 0]], [1.0, 0.5])))
    for v in ("front", "three-quarter", "top"):
        img, info = render(sc, v, 64)
        assert np.isfinite(info["coverage"])


def test_single_point_and_empty_scene():
    sc = Scene()
    img, info = render(sc, "three-quarter", 32)
    assert info["empty"] and info["coverage"] == 0
    sc.add(Obj("p", "points", Points([[5, 5, 5]], [[1, 0, 0, 1]], point_size=0.02)))
    img, info = render(sc, "front", 64, transparent=True)
    assert info["points"] == 1 and img[..., 3].max() == 255


def test_hidden_objects_are_skipped():
    sc = Scene()
    sc.add(Obj("a", "mesh", cube_mesh(1.0)))
    sc.objects["a"].visible = False
    img, info = render(sc, "front", 32)
    assert info["empty"]


def test_camera_animation_is_used_per_frame():
    sc = Scene()
    sc.add(Obj("cube", "mesh", cube_mesh(1.0)))
    T = 10
    pos, rot = [], []
    for i in range(T):
        a = math.radians(-90 + 9 * i)
        eye = np.array([6 * math.cos(a), 6 * math.sin(a), 1.0])
        pos.append(eye)
        rot.append(matrix3_to_quat(look_at_matrix3(eye, (0, 0, 0))))
    cam = Camera(lens_mm=50, anim=CameraAnim(np.array(pos), np.array(rot), np.full(T, 50.0)))
    sc.add(Obj("cam", "camera", cam))
    from chimera3d.render.views import camera_view
    v0 = camera_view(sc, 1)
    v9 = camera_view(sc, 10)
    assert np.allclose(v0.position, pos[0], atol=1e-5) and np.allclose(v9.position, pos[9], atol=1e-5)
    assert np.allclose(v0.forward, -pos[0] / np.linalg.norm(pos[0]), atol=1e-4)
    v_far = camera_view(sc, 500)
    assert np.allclose(v_far.position, pos[-1], atol=1e-5) and "outside" in v_far.note
    a, _ = render(sc, "camera", 64, frame=1)
    b, _ = render(sc, "camera", 64, frame=10)
    assert np.abs(a.astype(int) - b.astype(int)).mean() > 1    # the cube is seen from elsewhere


def test_cut_off_names_objects_but_not_backdrops(c3d):
    sc = Scene()
    sc.add(Obj("ground", "mesh", quad_mesh(20.0, uvs=False)))
    sc.add(Obj("room", "mesh", cube_mesh(30.0), location=(0, 0, 14.9)))
    sc.add(Obj("box", "mesh", cube_mesh(1.0), location=(1.2, 0, 0.5)))
    eye = np.array([0.0, -4.0, 1.0])
    cam = Camera(lens_mm=50)
    sc.add(Obj("cam", "camera", cam, location=tuple(eye)))
    from chimera3d.scene import matrix3_to_euler
    sc.objects["cam"].rotation = matrix3_to_euler(look_at_matrix3(eye, (0, 0, 0.5)))
    _, info = render(sc, "camera", 128)
    assert set(info["cut_off"]) == {"box"} and "right" in info["cut_off"]["box"]
    sc.save(c3d.scene_path)
    ok, res = c3d("render --view camera --size 64")
    assert ok and "cut off at the frame edge: box (right)" in res[0]["message"]
    sc.objects["box"].location = (0, 0, 0.5)                # back in frame: nothing to report
    _, info = render(sc, "camera", 128)
    assert info["cut_off"] == {}


def test_contact_sheet_size_and_labels():
    from chimera3d.render import contact_sheet
    sc = Scene()
    sc.add(Obj("cube", "mesh", cube_mesh(1.0)))
    sheet, info = contact_sheet(sc, size=200)
    assert sheet.shape == (200, 200, 4)
    assert len(info["tiles"]) == 4 and [t["view"] for t in info["tiles"]] == ["front", "right", "top", "three-quarter"]
    nolab, _ = contact_sheet(sc, size=200, labels=False)
    assert np.abs(sheet[:20, :60].astype(int) - nolab[:20, :60].astype(int)).max() > 50   # label drawn


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------

def _save(sc, path):
    sc.save(path)
    return path


def test_render_command_writes_png(c3d, tmp_path):
    from PIL import Image
    sc = Scene()
    sc.add(Obj("cube", "mesh", cube_mesh(1.0)))
    _save(sc, c3d.scene_path)
    out = str(tmp_path / "shot.png")
    ok, res = c3d(f"render {out} --view front --size 200")
    assert ok, res
    assert res[0]["files"] == [out] and os.path.exists(out)
    msg = res[0]["message"]
    assert msg.startswith("render front 200x200 in") and "fills" in msg and "12 tris" in msg
    assert Image.open(out).size == (200, 200)
    ok, res = c3d("render")                                    # default file in the renders folder
    assert ok and os.path.exists(res[0]["files"][0])
    assert os.sep + "renders" + os.sep in res[0]["files"][0]
    ok, res = c3d(f"render {tmp_path / 'see.png'} --transparent --samples 9")
    assert ok and "samples 9 -> 4" in res[0]["message"]
    assert Image.open(res[0]["files"][0]).mode == "RGBA"


def test_render_command_near_misses(c3d, tmp_path):
    sc = Scene()
    sc.add(Obj("cube", "mesh", cube_mesh(1.0)))
    _save(sc, c3d.scene_path)
    ok, res = c3d("render top")
    assert ok and res[0]["data"]["view"] == "top"
    ok, res = c3d("render 3/4 --size 64")
    assert ok and res[0]["data"]["view"] == "three-quarter"
    ok, res = c3d("render 96")
    assert ok and res[0]["data"]["width"] == 96
    ok, res = c3d(f"render {tmp_path / 'x.tiff'} --size 32")
    assert ok and res[0]["files"][0].endswith("x.png") and "not supported" in res[0]["message"]
    ok, res = c3d("render --view camera --size 32")
    assert ok and "no camera" in res[0]["message"]
    ok, res = c3d("render --view nonsense --size 32")       # clamp, don't reject: default view + note
    assert ok and res[0]["data"]["view"] == "three-quarter"
    assert "unknown view 'nonsense'" in res[0]["message"] and "front" in res[0]["message"]


def test_render_empty_scene_reports_it(c3d):
    ok, res = c3d("render --size 32")
    assert ok and "empty" in res[0]["message"]


def test_views_command_size(c3d, tmp_path):
    from PIL import Image
    sc = Scene()
    sc.add(Obj("cube", "mesh", cube_mesh(1.0)))
    _save(sc, c3d.scene_path)
    out = str(tmp_path / "sheet.png")
    ok, res = c3d(f"views {out} --size 300")
    assert ok, res
    assert Image.open(out).size == (300, 300)
    assert "front, right / top, three-quarter" in res[0]["message"]


def test_turntable_gif_frame_count(c3d, tmp_path):
    from PIL import Image
    sc = Scene()
    sc.add(Obj("cube", "mesh", cube_mesh(1.0, colors=(0.9, 0.5, 0.1, 1.0))))
    _save(sc, c3d.scene_path)
    out = str(tmp_path / "spin.gif")
    ok, res = c3d(f"turntable {out} --frames 7 --size 64")
    assert ok, res
    im = Image.open(out)
    assert im.n_frames == 7 and im.size == (64, 64)
    assert res[0]["message"].startswith("turntable 7 frames 64x64")
    out2 = str(tmp_path / "spin.webp")
    ok, res = c3d(f"turntable {out2} --frames 5 --size 48")
    assert ok and Image.open(out2).n_frames == 5


def test_animate_command(c3d, tmp_path):
    from PIL import Image
    sc = Scene()
    sc.add(Obj("cube", "mesh", cube_mesh(1.0)))
    _save(sc, c3d.scene_path)
    ok, res = c3d("animate")
    assert not ok and "no camera" in res[0]["message"] and "turntable" in res[0]["message"]
    sc.add(Obj("cam", "camera", Camera(), location=(0, -6, 1), rotation=(80, 0, 0)))
    _save(sc, c3d.scene_path)
    ok, res = c3d("animate")
    assert not ok and "no animation" in res[0]["message"]
    T = 12
    pos = np.stack([np.linspace(-2, 2, T), np.full(T, -6.0), np.ones(T)], 1)
    rot = np.array([matrix3_to_quat(look_at_matrix3(p, (0, 0, 0))) for p in pos])
    sc.objects["cam"].data.anim = CameraAnim(pos, rot, np.full(T, 35.0))
    sc.frame_end = 1 + T - 1
    _save(sc, c3d.scene_path)
    out = str(tmp_path / "cam.gif")
    ok, res = c3d(f"animate {out} --every 3 --size 80")
    assert ok, res
    im = Image.open(out)
    assert im.n_frames == 4 and im.size == (80, 45)
    assert "frames 1-12 every 3 (4 images)" in res[0]["message"]


def test_render_commands_do_not_change_the_scene(c3d, tmp_path):
    sc = Scene()
    sc.add(Obj("cube", "mesh", cube_mesh(1.0)))
    _save(sc, c3d.scene_path)
    before = os.path.getmtime(c3d.scene_path)
    ok, _ = c3d(f"render {tmp_path / 'a.png'} --size 32; views {tmp_path / 'b.png'} --size 64")
    assert ok
    assert os.path.getmtime(c3d.scene_path) == before
    assert not os.path.exists(os.path.join(os.path.dirname(c3d.scene_path), ".scene.c3d.undo1"))


# --------------------------------------------------------------------------
# speed (small versions of the targets; full benchmarks in the report)
# --------------------------------------------------------------------------

def test_speed_smoke():
    import time
    from chimera3d.render import render_image
    sc = Scene()
    sc.add(Obj("ball", "mesh", sphere_mesh(1.0, 200, 100)))   # 40k tris
    rng = np.random.default_rng(0)
    sc.add(Obj("dots", "points", Points(rng.normal(size=(100_000, 3)) + [3, 0, 0], None, point_size=0.005)))
    t = time.time()
    img, info = render_image(sc, "three-quarter", 256)
    assert time.time() - t < 5.0
    assert info["points"] > 90_000


# --------------------------------------------------------------------------
# review: adversarial checks and regressions
# --------------------------------------------------------------------------

def _srgb255(lin):
    from chimera3d.scene import linear_to_srgb
    return np.round(linear_to_srgb(np.asarray(lin, np.float32)) * 255).astype(int)


def test_unlit_shows_base_colour_not_base_plus_emission():
    """'material x unlit' stores the colour as emission too (strength 1): unlit must show the
    colour once (glTF KHR_materials_unlit), with vertex colours and textures multiplied in."""
    red = (0.745, 0.01, 0.018)
    sc = Scene()
    sc.materials["u"] = Material("u", color=red + (1.0,), emission=red, emission_strength=1.0, preset="unlit")
    sc.add(Obj("ball", "mesh", sphere_mesh(1.0), materials=["u"]))
    img, _ = render(sc, "front", 96)
    assert np.abs(img[48, 48, :3].astype(int) - _srgb255(red)).max() <= 2
    # a photo mesh made unlit keeps its vertex colours (base 0.8 x vertex colour)
    m = sphere_mesh(1.0)
    m.colors = np.tile(np.array([[0.1, 0.5, 0.9, 1.0]], np.float32), (m.n_verts, 1))
    sc = Scene()
    sc.materials["u"] = Material("u", color=(0.8, 0.8, 0.8, 1), emission=(0.8, 0.8, 0.8), emission_strength=1.0,
                                 preset="unlit")
    sc.add(Obj("photo", "mesh", m, materials=["u"]))
    img, _ = render(sc, "front", 96)
    assert np.abs(img[48, 48, :3].astype(int) - _srgb255(np.array([0.08, 0.4, 0.72]))).max() <= 2
    # unlit behind glass goes through the same path
    sc.materials["g"] = Material("g", color=(1, 1, 1, 1), roughness=0.0, preset="glass")
    sc.add(Obj("pane", "mesh", quad_mesh(3.0, uvs=False), location=(0, -1.5, 0), rotation=(90, 0, 0), materials=["g"]))
    img2, _ = render(sc, "front", 96)
    c = img2[48, 48, :3].astype(int)
    assert c[2] > c[1] > c[0] and c.max() < 250                # still the blue, not washed to white


def test_unlit_command_end_to_end(c3d):
    from PIL import Image
    from chimera3d.scene import parse_color
    ok, res = c3d("add sphere ball; material ball unlit red; render --view front --size 128")
    assert ok, res
    img = np.asarray(Image.open(res[-1]["files"][0]))
    want = _srgb255(np.array(parse_color("red")[:3]))           # #e01b24 shown as itself
    assert np.abs(img[64, 64, :3].astype(int) - want).max() <= 2


def test_view_flag_reads_aliases_and_clamps_unknown(c3d):
    sc = Scene()
    sc.add(Obj("cube", "mesh", cube_mesh(1.0)))
    sc.save(c3d.scene_path)
    for word, want in (("3/4", "three-quarter"), ("iso", "three-quarter"), ("side", "right"),
                       ("above", "top"), ("FRONT", "front"), ("frnt", "front"), ("persp", "three-quarter")):
        ok, res = c3d(f"render --view {word} --size 24")
        assert ok, (word, res)
        assert res[0]["data"]["view"] == want, (word, res[0]["data"]["view"])
        assert "unknown view" not in res[0]["message"]
    ok, res = c3d("render --view bottom --size 24")
    assert ok and res[0]["data"]["view"] == "three-quarter" and "unknown view 'bottom'" in res[0]["message"]


def test_file_slot_near_misses_and_bare_names(c3d, tmp_path, monkeypatch):
    from PIL import Image
    from chimera3d import config
    monkeypatch.chdir(tmp_path)                                # nothing may land in the working folder
    sc = Scene()
    sc.add(Obj("cube", "mesh", cube_mesh(1.0)))
    sc.save(c3d.scene_path)
    renders = config.renders_dir()
    ok, res = c3d("render shot.png --size 24")                 # bare name -> renders folder (like save/export)
    assert ok and res[0]["files"][0] == os.path.join(renders, "shot.png")
    ok, res = c3d("render shot1 --size 24")                    # not the 'shot' (camera) alias
    assert ok and res[0]["files"][0] == os.path.join(renders, "shot1.png") and res[0]["data"]["view"] == "three-quarter"
    ok, res = c3d("render all --size 24")
    assert ok and os.path.basename(res[0]["files"][0]) == "scene_three-quarter.png"
    ok, res = c3d("render --transparent yes --size 24")        # the bool flag takes no value: 'yes' is not a file
    assert ok and os.path.basename(res[0]["files"][0]) == "scene_three-quarter.png"
    assert Image.open(res[0]["files"][0]).mode == "RGBA"
    ok, res = c3d("render --transparent no --size 24")
    assert ok and Image.open(res[0]["files"][0]).mode == "RGB"
    ok, res = c3d("render transparent --size 24")
    assert ok and Image.open(res[0]["files"][0]).mode == "RGBA"
    ok, res = c3d("render 34")                                 # an exact alias of three-quarter, not size 34
    assert ok and res[0]["data"]["view"] == "three-quarter" and res[0]["data"]["width"] == 512
    ok, res = c3d("views front --size 64")                     # a view word: the sheet keeps its default name
    assert ok and os.path.basename(res[0]["files"][0]) == "scene_views.png" and "render --view front" in res[0]["message"]
    ok, res = c3d("turntable spin --frames 2 --size 32")
    assert ok and res[0]["files"][0] == os.path.join(renders, "spin.gif")
    assert not [n for n in os.listdir(tmp_path) if n.endswith((".png", ".gif"))]


def test_unwritable_output_is_a_plain_error(c3d, tmp_path):
    sc = Scene()
    sc.add(Obj("cube", "mesh", cube_mesh(1.0)))
    sc.save(c3d.scene_path)
    blocker = tmp_path / "afile"
    blocker.write_text("x")
    ok, res = c3d(f"render {blocker / 'x.png'} --size 24")
    assert not ok and "cannot write" in res[0]["message"] and "internal" not in res[0]["message"]


def test_object_name_frames_that_object(c3d):
    sc = Scene()
    sc.add(Obj("floor", "mesh", quad_mesh(20.0, uvs=False)))
    sc.materials["red"] = Material("red", color=(0.8, 0.02, 0.02, 1))
    sc.add(Obj("box", "mesh", cube_mesh(0.5), location=(3, 2, 0.25), materials=["red"]))
    sc.add(Obj("wall", "mesh", cube_mesh(1.0), location=(0, 9.5, 2), scale=(20, 0.2, 4)))
    sc.save(c3d.scene_path)
    ok, whole = c3d("render --view front --size 96")
    ok2, close = c3d("render box --view front --size 96")
    assert ok and ok2, close
    assert close[0]["data"]["object"] == "box" and "front of box" in close[0]["message"]
    from PIL import Image
    a = np.asarray(Image.open(whole[0]["files"][0])).astype(int)
    b = np.asarray(Image.open(close[0]["files"][0])).astype(int)
    red = lambda im: ((im[..., 0] > im[..., 1] + 60) & (im[..., 0] > im[..., 2] + 60)).mean()
    assert red(b) > 0.25 and red(b) > 10 * red(a)              # the box fills the close-up
    top = b[:20].reshape(-1, 4)                                # the far wall is still there behind it
    from chimera3d.render import tonemap
    from chimera3d.render.shading import world_color
    bg = np.round(tonemap(world_color(sc)[None])[0] * 255)
    assert (np.abs(top[:, :3] - bg).max(axis=1) > 12).mean() > 0.5
    ok, res = c3d("views box --size 96; turntable box --frames 2 --size 32")
    assert ok and "views of box" in res[0]["message"] and "turntable of box" in res[1]["message"]
    sc.objects["box"].visible = False
    sc.save(c3d.scene_path)
    ok, res = c3d("render box --size 32")
    assert ok and "hidden" in res[0]["message"] and res[0]["data"]["object"] is None


def test_render_through_a_named_camera_keeps_the_active_one(c3d):
    sc = Scene()
    sc.materials["red"] = Material("red", color=(0.8, 0.02, 0.02, 1))
    sc.add(Obj("cube", "mesh", cube_mesh(1.0), materials=["red"]))
    sc.add(Obj("Camera", "camera", Camera(), location=(0, -6, 0), rotation=(90, 0, 0)))      # sees the cube
    sc.add(Obj("away", "camera", Camera(), location=(0, -6, 0), rotation=(90, 0, 180)))      # looks away
    sc.active_camera = "away"
    sc.save(c3d.scene_path)
    ok, res = c3d("render Camera --size 64")
    assert ok and "camera Camera" in res[0]["message"], res
    assert res[0]["data"]["coverage"] > 0.05
    ok, res = c3d("render camera --size 64")                    # the view word: the active camera
    assert ok and "camera away" in res[0]["message"] and res[0]["data"]["coverage"] < 0.01
    assert c3d.load().active_camera == "away"


def test_faceless_mesh_is_named_not_called_empty(c3d):
    sc = Scene()
    sc.add(Obj("scan", "mesh", Mesh(np.random.default_rng(0).random((50, 3)), np.zeros((0, 3), int))))
    sc.save(c3d.scene_path)
    ok, res = c3d("render --size 32")
    msg = res[0]["message"]
    assert ok and "no faces" in msg and "to-points scan" in msg
    assert "empty" not in msg and "almost nothing" not in msg


def test_very_dark_advice_matches_the_lighting(c3d):
    sc = Scene()
    sc.materials["coal"] = Material("coal", color=(0.004, 0.004, 0.004, 1), roughness=1.0)
    sc.add(Obj("cube", "mesh", cube_mesh(1.0), materials=["coal"]))
    sc.save(c3d.scene_path)
    ok, res = c3d("render --size 32")                           # studio rig: the surface is dark, not the light
    assert ok and "near black" in res[0]["message"] and "add a light" not in res[0]["message"]
    sc.materials["coal"].color = (0.8, 0.8, 0.8, 1)
    sc.world = {"color": [0, 0, 0], "strength": 0.0}
    sc.add(Obj("lamp", "light", Light(kind="point", power=0.5), location=(2, -2, 2)))
    sc.save(c3d.scene_path)
    ok, res = c3d("render --size 32")
    assert ok and "add a light" in res[0]["message"]


def test_bad_coordinates_print_no_numpy_warnings():
    import warnings
    from chimera3d.render import render_image
    m = cube_mesh(1.0)
    m.positions[0] = np.inf
    m.positions[1] = np.nan
    sc = Scene()
    sc.add(Obj("bad", "mesh", m))
    sc.add(Obj("far", "mesh", cube_mesh(1.0), location=(1e30, 0, 0), visible=True))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for v in ("front", "three-quarter"):
            img, info = render_image(sc, v, 32)
            assert np.isfinite(info["coverage"])


def test_perspective_correct_through_near_clipping():
    """World points rebuilt from the (clipped) barycentrics must lie on each pixel's ray."""
    from chimera3d.render import Renderer
    from chimera3d.render import raster as R
    sc = Scene()
    sc.add(Obj("ground", "mesh", Mesh([(-50, -50, 0), (50, -50, 0), (50, 50, 0), (-50, 50, 0)],
                                      [(0, 1, 2), (0, 2, 3)], smooth=False)))
    sc.add(Obj("cam", "camera", Camera(lens_mm=24, clip_start=0.1), location=(0, -2, 1), rotation=(70, 0, 20)))
    r = Renderer(sc)
    v, W, H = r.view("camera", 160)
    f = v.focal_px(W, H)
    ms = r.meshes
    cam = (ms.pos - v.position) @ v.rotation
    sx, sy, sz, src, basis, n_full = R.clip_project(cam[ms.faces], f, W / 2, H / 2, v.clip_start)
    assert len(src) > n_full                                   # the ground really is clipped
    ts = R.TriSetup(sx, sy, sz, W, H)
    kb = R.new_keybuf(W * H)
    R.raster_tris(ts, keybuf=kb)
    ids, depth = R.unpack_keys(kb)
    pix = np.flatnonzero(ids >= 0)
    b = R.source_barycentrics(R.barycentrics(ts, ids[pix], pix), ids[pix], basis, n_full)
    P = np.einsum("nk,nkj->nj", b.astype(np.float64), ms.pos[ms.faces[src[ids[pix]]]])
    c = (P - v.position) @ v.rotation
    err = np.hypot(W / 2 + f * c[:, 0] / -c[:, 2] - (pix % W) - 0.5, H / 2 - f * c[:, 1] / -c[:, 2] - (pix // W) - 0.5)
    assert np.percentile(err, 99) < 0.01 and np.median(err) < 1e-3
    assert np.percentile(np.abs(-c[:, 2] - depth[pix]) / -c[:, 2], 99) < 1e-4


def test_splats_match_a_brute_force_reference():
    """Vectorized EWA splatting (chunks, early stop) equals a per-pixel, per-splat loop."""
    import chimera3d.render.splats as S
    from chimera3d.render import Renderer
    from chimera3d.scene import quat_to_matrix3
    rng = np.random.default_rng(7)
    n = 150
    P = rng.normal(size=(n, 3)) * 0.2
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    Sc = np.exp(rng.uniform(-3.0, -1.5, size=(n, 3)))
    C = rng.random((n, 3))
    O = rng.uniform(0.3, 1.0, n)
    sc = Scene()
    sc.add(Obj("s", "splats", Splats(P, Sc, q, C, O), location=(0.1, 0.2, -0.1), rotation=(10, 20, 30), scale=(1.2,) * 3))
    r = Renderer(sc)
    v, _, _ = r.view("three-quarter", 48)
    W, H = 48, 36
    f = v.focal_px(W, H)
    old = S.CHUNK_CELLS
    S.CHUNK_CELLS = 2000                                       # many depth chunks
    try:
        rgb, alpha, info = S.render_splats(r.splats, v, W, H, f, np.zeros((H, W, 3), np.float32),
                                           np.zeros((H, W), np.float32), None)
    finally:
        S.CHUNK_CELLS = old
    M = sc.world_matrix(sc.objects["s"])
    A = M[:3, :3]
    G = np.einsum("ij,njk->nik", A, quat_to_matrix3(q) * Sc[:, None, :])
    cam = (P @ A.T + M[:3, 3] - v.position) @ v.rotation
    d = -cam[:, 2]
    ref = np.zeros((H, W, 3))
    T = np.ones((H, W))
    done = np.zeros((H, W), bool)
    ys, xs = np.mgrid[0:H, 0:W] + 0.5
    for i in np.argsort(d, kind="stable"):
        tx = np.clip(cam[i, 0] / d[i], -1.3 * W / 2 / f, 1.3 * W / 2 / f)
        ty = np.clip(cam[i, 1] / d[i], -1.3 * H / 2 / f, 1.3 * H / 2 / f)
        J = np.array([[f / d[i], 0, f * tx / d[i]], [0, -f / d[i], -f * ty / d[i]]])
        S2 = J @ v.rotation.T @ G[i] @ G[i].T @ v.rotation @ J.T + 0.3 * np.eye(2)
        u, w = W / 2 + f * cam[i, 0] / d[i], H / 2 - f * cam[i, 1] / d[i]
        k = min(3.0, math.sqrt(max(2 * math.log(O[i] * 255), 0)))
        box = (np.abs(xs - u) <= k * math.sqrt(S2[0, 0])) & (np.abs(ys - w) <= k * math.sqrt(S2[1, 1]))
        Si = np.linalg.inv(S2)
        dx, dy = xs - u, ys - w
        a = np.minimum(0.99, O[i] * np.exp(-0.5 * (Si[0, 0] * dx * dx + 2 * Si[0, 1] * dx * dy + Si[1, 1] * dy * dy)))
        m = box & (a >= 1 / 255) & ~done
        stop = m & (T * (1 - a) < 1e-4)
        done |= stop
        m &= ~stop
        ref[m] += (T[m] * a[m])[:, None] * C[i]
        T[m] *= 1 - a[m]
    assert info["splats_drawn"] == n
    assert np.abs(rgb - ref).max() < 1e-4 and np.abs(alpha - (1 - T)).max() < 1e-4


def test_camera_euler_convention_and_focal_scale():
    """A camera at +X with Euler (90, 0, 90) looks down -X (Blender); a 1 m face 5.5 m away
    spans f * 1 / 5.5 pixels with f = lens / 36 mm * width."""
    from chimera3d.render import render_image
    sc = Scene()
    sc.materials["red"] = Material("red", color=(0.9, 0.02, 0.02, 1))
    sc.add(Obj("cube", "mesh", cube_mesh(1.0), materials=["red"]))
    sc.add(Obj("cam", "camera", Camera(lens_mm=50), location=(6, 0, 0), rotation=(90, 0, 90)))
    img, info = render_image(sc, "camera", 192)
    assert img.shape[:2] == (108, 192)
    ys, xs = np.nonzero(img[..., 0].astype(int) > img[..., 2].astype(int) + 40)
    assert abs(xs.mean() - 95.5) < 1.0 and abs(ys.mean() - 53.5) < 1.0
    assert abs((xs.max() - xs.min() + 1) - 50 / 36 * 192 / 5.5) <= 1.5


def test_texture_v_follows_blender():
    """Image top row is v = 1 (Blender/glTF-as-imported UVs): an upright quad shows the
    image the right way up."""
    from PIL import Image
    tex = np.zeros((8, 8, 3), np.uint8)
    tex[:4] = (255, 0, 0)
    tex[4:] = (0, 0, 255)
    buf = io.BytesIO()
    Image.fromarray(tex).save(buf, format="PNG")
    sc = Scene()
    sc.images["t"] = (buf.getvalue(), "image/png")
    sc.materials["m"] = Material("m", color=(1, 1, 1, 1), texture="t", preset="unlit")
    sc.add(Obj("q", "mesh", quad_mesh(2.0), rotation=(90, 0, 0), materials=["m"]))
    img, _ = render(sc, "front", 96)
    assert img[30, 48, 0] > 200 and img[30, 48, 2] < 60          # upper half red
    assert img[66, 48, 2] > 200 and img[66, 48, 0] < 60          # lower half blue


def test_agx_more_colours_against_blender():
    """Emission patches rendered by Blender 5.2.2 (Cycles, AgX + Medium High Contrast)."""
    from chimera3d.render import tonemap
    ref = {(0.9, 0.7, 0.1): (0.816, 0.737, 0.471), (0.6, 0.4, 0.3): (0.737, 0.651, 0.600),
           (2.0, 2.0, 0.2): (0.906, 0.890, 0.694), (0.3, 0.3, 2.5): (0.651, 0.702, 0.957),
           (0.7, 0.1, 0.6): (0.780, 0.471, 0.745), (1.0, 0.766, 0.336): (0.824, 0.765, 0.647),
           (3.0, 3.0, 3.0): (0.937, 0.937, 0.937), (0.02, 0.02, 0.02): (0.086, 0.086, 0.086)}
    got = tonemap(np.array(list(ref), np.float32))
    assert np.abs(got - np.array(list(ref.values()))).max() < 0.025


def test_shadow_map_size_follows_the_view():
    from chimera3d.render import shadow_resolution
    # whole-scene thumbnails get a small map; a close-up of a small part of a big scene a big one
    assert shadow_resolution(768, 768, 1.0, 533.0, 2.2) == 512
    assert shadow_resolution(1024, 1024, 1.0, 711.0, 2.2) == 512
    assert shadow_resolution(768, 768, 4.3, 533.0, 1.6) == 2048
    assert shadow_resolution(3000, 3000) == 2048 and shadow_resolution(600, 600) == 512


def test_transparent_layers_composite_the_same_in_small_chunks(monkeypatch):
    """Glass is shaded and composited chunk by chunk (bounded memory with many layers): the
    image must not depend on the chunk size."""
    import chimera3d.render as R
    sc = Scene()
    sc.materials["g"] = Material("g", color=(0.6, 0.9, 1.0, 0.3), roughness=0.1, preset="glass")
    sc.materials["h"] = Material("h", color=(1.0, 0.3, 0.1, 0.4), roughness=0.5)          # plain alpha < 1
    sc.add(Obj("back", "mesh", cube_mesh(1.0), location=(0, 3, 0)))
    for i in range(6):
        sc.add(Obj(f"p{i}", "mesh", quad_mesh(3.0, uvs=False), location=(0.2 * i - 0.5, -1 + 0.3 * i, 0),
                   rotation=(90, 0, 10 * i), materials=["g" if i % 2 else "h"]))
    big, info = R.render_image(sc, "front", 64)
    monkeypatch.setattr(R, "SHADE_CHUNK", 777)
    small, info2 = R.render_image(sc, "front", 64)
    assert info["glass_tris"] == info2["glass_tris"] == 12
    assert np.abs(big.astype(int) - small.astype(int)).max() <= 1


def test_object_boxes_one_pass_matches_per_object():
    """Per-object boxes (used to tell backdrops from cut-off objects) in one reduceat pass:
    same as a loop per object, skipping non-finite rows and objects with no finite rows."""
    from chimera3d.render import _object_boxes
    rng = np.random.default_rng(3)
    counts = [5, 0, 3, 1, 4, 0]
    pos = rng.normal(size=(sum(counts), 3))
    idx = np.repeat(np.arange(len(counts)), counts)
    pos[0] = np.nan                       # one bad row in object 0
    pos[5:8] = np.inf                     # object 2 has no finite row at all
    names = [f"o{i}" for i in range(len(counts))]
    boxes = _object_boxes(names, pos, idx)
    assert set(boxes) == {"o0", "o3", "o4"}
    for i in (0, 3, 4):
        p = pos[idx == i]
        p = p[np.isfinite(p).all(axis=1)]
        assert np.allclose(boxes[f"o{i}"][0], p.min(axis=0)) and np.allclose(boxes[f"o{i}"][1], p.max(axis=0))
    assert _object_boxes([], np.zeros((0, 3)), np.zeros(0, np.int64)) == {}


def test_huge_points_have_a_time_budget(c3d, monkeypatch):
    """'pointsize cloud 5' (metres, meant as mm) makes every disc cover the frame: the discs
    are drawn nearest first within a cell budget, and the message says some were skipped."""
    import chimera3d.render.points as RP
    rng = np.random.default_rng(0)
    P = rng.normal(size=(400, 3))
    col = np.tile([[0.2, 0.2, 0.9, 1.0]], (400, 1))
    P[0] = (0.0, -6.0, 0.0)                                   # the nearest point (front view) is red
    col[0] = (0.9, 0.05, 0.05, 1.0)
    sc = Scene()
    sc.add(Obj("cloud", "points", Points(P, col, point_size=1.0)))
    sc.save(c3d.scene_path)
    monkeypatch.setattr(RP, "MAX_CELLS", 5_000)
    ok, res = c3d("render --view front --size 64")
    assert ok and "points are huge on screen" in res[0]["message"]
    from PIL import Image
    img = np.asarray(Image.open(res[0]["files"][0])).astype(int)
    c = img[32, 32, :3]
    assert c[0] > 150 and c[2] < 80                           # the nearest disc is never the one skipped
    monkeypatch.setattr(RP, "MAX_CELLS", 10 ** 12)
    ok, res = c3d("render --view front --size 64")
    assert ok and "huge" not in res[0]["message"]


# --------------------------------------------------------------------------
# phase 3: camera shape and sensor fit (K26, Blender/Mixxer framing), the photo
# view (K27), frames on threads, bounded splat memory, animation budget
# --------------------------------------------------------------------------

def _red_mask(img):
    return (img[..., 0].astype(int) > img[..., 2].astype(int) + 40) & (img[..., 0].astype(int) > 60)


def test_camera_render_shape_comes_from_scene_resolution(c3d):
    """K26: a camera render takes its shape from Scene.resolution(): 'WxH' text (read as text,
    not as the characters '1' and '2'), [w, h], a wide 20:1 (no 5:1 clamp), and the 1920x1080
    default for values it cannot use."""
    from chimera3d.render.views import resolve_view
    sc = Scene()
    sc.add(Obj("cube", "mesh", cube_mesh(1.0)))
    sc.add(Obj("cam", "camera", Camera(lens_mm=50), location=(0, -6, 0), rotation=(90, 0, 0)))
    for res, want in (("1280x720", (256, 144)), ([1080, 1920], (144, 256)), ([2000, 100], (256, 13)),
                      ("abc", (256, 144)), ([0, 5], (256, 144)), ([True, 3], (256, 144)), (None, (256, 144))):
        if res is None:
            sc.meta.pop("resolution", None)
        else:
            sc.meta["resolution"] = res
        v, w, h = resolve_view(sc, "camera", 256)
        assert (w, h) == want, (res, w, h)
    sc.meta["resolution"] = [1080, 1920]
    sc.save(c3d.scene_path)
    ok, res = c3d("render --view camera --size 256; settings --res 1280x720; render --view camera --size 256")
    assert ok, res
    assert (res[0]["data"]["width"], res[0]["data"]["height"]) == (144, 256)
    assert (res[2]["data"]["width"], res[2]["data"]["height"]) == (256, 144)


def test_lens_spans_the_image_width_at_any_shape():
    """The 36 mm sensor spans the image width (Blender's HORIZONTAL fit, as on Mixxer's cameras
    and on the camera camexport + blender_apply key in Blender): a 1 m cube 5.5 m in front of a
    50 mm lens is 50/36 * W / 5.5 px wide in a 16:9 and a 9:16 frame alike; the portrait frame
    shows more above and below. (With the old AUTO fit the portrait cube was 1.8x wider.)"""
    from chimera3d.render import render_image
    from chimera3d.render.views import View
    assert View("v", np.zeros(3), np.eye(3), lens_mm=50).focal_px(1080, 1920) == pytest.approx(50 / 36 * 1080)
    sc = Scene()
    sc.materials["red"] = Material("red", color=(0.9, 0.02, 0.02, 1), preset="unlit")
    sc.add(Obj("cube", "mesh", cube_mesh(1.0), materials=["red"]))
    sc.add(Obj("cam", "camera", Camera(lens_mm=50), location=(6, 0, 0), rotation=(90, 0, 90)))
    for res, size in (([1920, 1080], 192), ([1080, 1920], 341)):
        sc.meta["resolution"] = res
        img, _ = render_image(sc, "camera", size)
        H, W = img.shape[:2]
        assert W == 192 and H == (108 if res[0] > res[1] else 341)
        ys, xs = np.nonzero(_red_mask(img))
        assert abs((xs.max() - xs.min() + 1) - 50 / 36 * 192 / 5.5) <= 1.5, res
        assert abs((ys.max() - ys.min() + 1) - 50 / 36 * 192 / 5.5) <= 1.5, res
        assert abs(xs.mean() - (W - 1) / 2) < 1.0 and abs(ys.mean() - (H - 1) / 2) < 1.0


def test_portrait_camera_render_keeps_the_planned_framing(c3d):
    """The camera moves and the default camera are planned for a 36 mm-wide frame: in a 9:16
    scene the render keeps the subject inside the side edges (the AUTO fit cut a 3 m box off at
    both sides and called it cut off)."""
    from PIL import Image
    ok, res = c3d("add cube box; scale box 3,1,1; material box unlit red; world #000000; camera cam; "
                  "settings --res 1080x1920; render --view camera --size 384")
    assert ok, res
    msg = res[-1]["message"]
    assert "216x384" in msg and "cut off" not in msg
    img = np.asarray(Image.open(res[-1]["files"][0]))
    fg = img[..., :3].max(axis=2) > 40
    assert fg.any() and not fg[:, 0].any() and not fg[:, -1].any()


def _photo_scene(picture_size=(512, 323)):
    """A result the way 'photo' leaves one: an unlit red board 2 x 1 m standing at y = 2, made
    from a picture taken 4 m in front of it at half its height (meta['photo'] camera 0,-2,0.5
    looking +Y, fov 60 x 40 degrees). The stored picture is that board seen from there,
    worked out by hand (alpha 0 where the background was removed)."""
    from PIL import Image
    sc = Scene()
    red = (0.8, 0.05, 0.05)
    sc.materials["board"] = Material("board", color=red + (1.0,), preset="unlit")
    quad = Mesh([(-1, 2, 0), (1, 2, 0), (1, 2, 1), (-1, 2, 1)], [(0, 1, 2), (0, 2, 3)], smooth=False)
    meta = {"photo": {"source": "/nowhere/board.png", "camera": [0.0, -2.0, 0.5], "fov": [60.0, 40.0],
                      "camera_looks": "+Y", "kind": "mesh", "image": "board_photo"}}
    sc.add(Obj("board", "mesh", quad, materials=["board"], meta=meta))
    if picture_size:
        W, H = picture_size
        f = W / 2 / math.tan(math.radians(30))
        x = np.arange(W) + 0.5
        y = np.arange(H) + 0.5
        inside = ((np.abs(x - W / 2) <= f * 0.25)[None, :]) & ((np.abs(y - H / 2) <= f * 0.125)[:, None])
        from chimera3d.scene import linear_to_srgb
        pic = np.zeros((H, W, 4), np.uint8)
        pic[inside, :3] = np.round(linear_to_srgb(np.array(red)) * 255).astype(np.uint8)
        pic[inside, 3] = 255
        buf = io.BytesIO()
        Image.fromarray(pic, "RGBA").save(buf, format="PNG")
        sc.images["board_photo"] = (buf.getvalue(), "image/png")
    return sc


def test_photo_view_looks_through_the_photo_camera(c3d):
    """K27: 'render --view photo' looks from obj.meta['photo'] camera along +Y with its fov, in
    the photo's shape: the board lands where the picture has it (worked out by hand), and the
    result says how much of the picture it covers and how far its colours are off."""
    from PIL import Image
    sc = _photo_scene()
    sc.save(c3d.scene_path)
    ok, res = c3d("render --view photo --size 256")
    assert ok, res
    d = res[0]["data"]
    assert d["view"] == "photo" and d["object"] == "board" and (d["width"], d["height"]) == (256, 161)
    img = np.asarray(Image.open(res[0]["files"][0]))
    ys, xs = np.nonzero(_red_mask(img))
    f = 128 / math.tan(math.radians(30))                       # 1 m at 4 m: 0.25 f either side
    assert abs(xs.min() - (128 - 0.25 * f)) <= 1.0 and abs(xs.max() + 1 - (128 + 0.25 * f)) <= 1.0
    assert abs(ys.min() - (80.5 - 0.125 * f)) <= 1.0 and abs(ys.max() + 1 - (80.5 + 0.125 * f)) <= 1.0
    assert d["photo"]["covered"] > 0.97 and d["photo"]["colour"] < 0.03
    assert "render photo of board 256x161" in res[0]["message"]
    assert "photo check: covers 100% of the picture, colours 0% off" in res[0]["message"]
    assert os.path.basename(res[0]["files"][0]) == "scene_photo.png"
    # the photo camera moves, turns and scales with its object: the same picture
    ok, res = c3d("move board 1,2,0.3; rotate board z 40; scale board 1.5; render --view photo --size 256")
    assert ok, res
    img2 = np.asarray(Image.open(res[-1]["files"][0]))
    assert (np.abs(img2.astype(int) - img.astype(int)).max(axis=2) > 8).mean() < 0.002
    assert res[-1]["data"]["photo"]["covered"] > 0.97
    # a changed look shows in the check
    ok, res = c3d("material board glossy blue; render --view photo --size 128")
    assert ok and res[-1]["data"]["photo"]["colour"] > 0.2
    # a command that bakes a turn into the geometry can keep the camera with meta 'look' / 'up'
    from chimera3d.render.views import photo_view
    sc = _photo_scene(None)
    v0, w0, h0 = photo_view(sc, 64)
    o = sc.objects["board"]
    q = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])   # 90 degrees about z, baked
    o.data.positions = o.data.positions @ q.T
    o.meta["photo"].update(camera=(q @ np.array([0.0, -2.0, 0.5])).tolist(), look=[-1.0, 0.0, 0.0], up=[0, 0, 1])
    v1, w1, h1 = photo_view(sc, 64)
    assert (w1, h1) == (w0, h0) and np.allclose(v1.rotation, q @ v0.rotation, atol=1e-9)
    assert np.allclose(v1.position, q @ v0.position, atol=1e-9)


def test_photo_view_errors_and_near_misses(c3d):
    """No object from a photo: a plain error that says what to do. 'render photos' stays a file
    name, an object named 'photo' (from photo.png) is still framed, and --frame is ignored."""
    sc = Scene()
    sc.add(Obj("cube", "mesh", cube_mesh(1.0)))
    sc.save(c3d.scene_path)
    ok, res = c3d("render --view photo --size 32")
    assert not ok and "no object in the scene came from a photo" in res[0]["message"]
    assert "photo <image>" in res[0]["message"]
    ok, res = c3d("views --photo --size 64")
    assert not ok and "no object in the scene came from a photo" in res[0]["message"]
    ok, res = c3d("render photos --size 32")                    # a file name, as before
    assert ok and os.path.basename(res[0]["files"][0]) == "photos.png"
    sc = _photo_scene()
    sc.add(Obj("cube", "mesh", cube_mesh(1.0)))
    sc.save(c3d.scene_path)
    ok, res = c3d("render cube --view photo --size 32")
    assert not ok and "'cube' was not made from a photo" in res[0]["message"]
    assert "render board --view photo" in res[0]["message"]
    ok, res = c3d("render photo --size 64 --frame 5")            # the view word; --frame is for cameras
    assert ok and res[0]["data"]["view"] == "photo" and "--frame is for --view camera" in res[0]["message"]
    ok, res = c3d("rename board photo; render photo --size 32")   # photo.png -> an object named 'photo'
    assert ok and res[-1]["data"]["view"] == "three-quarter" and res[-1]["data"]["object"] == "photo"
    assert "render --view photo" in res[-1]["message"]
    ok, res = c3d("render photo --view photo --size 32; hide photo; render --view photo --size 32")
    assert ok and res[0]["data"]["object"] == "photo" and "hidden" in res[2]["message"]


def test_views_photo_sheet_adds_the_photo_view_and_the_picture(c3d):
    """K27: 'views --photo' (or 'views photo'): front, right, top / three-quarter, the photo
    view and the picture itself side by side, with the photo check."""
    from PIL import Image
    sc = _photo_scene()
    sc.save(c3d.scene_path)
    ok, res = c3d("views --photo --size 300")
    assert ok, res
    sheet = np.asarray(Image.open(res[0]["files"][0]))
    assert sheet.shape[:2] == (300, 450)
    msg = res[0]["message"]
    assert "views 450x300 (front, right, top / three-quarter, photo of board, picture)" in msg
    assert "photo check: covers" in msg and res[0]["data"]["photo"]["covered"] > 0.95
    photo_tile, pic_tile = sheet[150:, 150:300], sheet[150:, 300:]
    assert _red_mask(photo_tile).sum() > 500                   # the board, seen from the photo camera
    a, b = _red_mask(photo_tile)[30:], _red_mask(pic_tile)[30:]   # (below the labels)
    assert (a & b).sum() / max((a | b).sum(), 1) > 0.9          # ... where the picture has it
    ok, res = c3d("views photo --size 200")
    assert ok and Image.open(res[0]["files"][0]).size == (300, 200) and "photo of board" in res[0]["message"]
    ok, res = c3d("add cube box; move box 4,0,0; views box --photo --size 200")   # framed on the box,
    assert ok and "views of box" in res[-1]["message"] and "photo of board" in res[-1]["message"]   # photo: the board's
    assert os.path.basename(res[-1]["files"][0]) == "scene_box_photo_views.png"
    sc = c3d.load()
    sc.images.clear()                                           # no stored picture: the view, no check
    sc.save(c3d.scene_path)
    ok, res = c3d("views --photo --size 200; render --view photo --size 64")
    assert ok and "no picture stored" in res[0]["message"] and "photo check" not in res[1]["message"]


def test_frames_render_on_threads_and_match_one_at_a_time(monkeypatch):
    """Sheets, turntables and camera animations render their frames on threads (the default
    animate of 500k splats took 84 s on one core); the images equal one-at-a-time renders."""
    import threading
    import chimera3d.render as R
    rng = np.random.default_rng(5)
    sc = Scene()
    sc.add(Obj("cube", "mesh", cube_mesh(1.0, colors=(0.9, 0.5, 0.1, 1.0))))
    sc.add(Obj("dots", "points", Points(rng.normal(size=(300, 3)) + [2, 0, 0], None, point_size=0.03)))
    sc.add(Obj("blobs", "splats", Splats(rng.normal(size=(400, 3)) * 0.4 - [2, 0, 0], np.full((400, 3), 0.05),
                                         np.tile([1.0, 0, 0, 0], (400, 1)), rng.random((400, 3)),
                                         np.full(400, 0.8))))
    T = 8
    pos = np.stack([np.linspace(-3, 3, T), np.full(T, -7.0), np.ones(T)], 1)
    rot = np.array([matrix3_to_quat(look_at_matrix3(p, (0, 0, 0))) for p in pos])
    sc.add(Obj("cam", "camera", Camera(anim=CameraAnim(pos, rot, np.full(T, 35.0)))))
    monkeypatch.setenv("C3D_RENDER_THREADS", "1")
    t1, _ = R.turntable_frames(sc, frames=6, size=48)
    s1, _ = R.contact_sheet(sc, size=96)
    a1, n1, _ = R.camera_animation_frames(sc, every=2, size=48)
    seen = set()
    real = R.Renderer.render

    def spy(self, *a, **k):
        seen.add(threading.current_thread().name)
        return real(self, *a, **k)

    monkeypatch.setattr(R.Renderer, "render", spy)
    monkeypatch.setenv("C3D_RENDER_THREADS", "4")
    t4, _ = R.turntable_frames(sc, frames=6, size=48)
    s4, _ = R.contact_sheet(sc, size=96)
    a4, n4, _ = R.camera_animation_frames(sc, every=2, size=48)
    assert len(seen) > 1                                       # more than one thread drew frames
    assert all(np.array_equal(x, y) for x, y in zip(t1, t4)) and len(t4) == 6
    assert np.array_equal(s1, s4)
    assert n1 == n4 and all(np.array_equal(x, y) for x, y in zip(a1, a4))


def test_frame_threads_follow_cores_memory_and_the_setting(monkeypatch):
    import chimera3d.render as R
    monkeypatch.delenv("C3D_RENDER_THREADS", raising=False)
    monkeypatch.setattr(R.os, "cpu_count", lambda: 14)
    monkeypatch.setattr(R, "physical_memory", lambda: 16 << 30)
    assert R.frame_threads(100, 100 << 20) == R.MAX_THREADS == 8
    assert R.frame_threads(3, 100 << 20) == 3                  # never more than the frames
    assert R.frame_threads(100, 1 << 30) == 3                  # a quarter of 16 GB, at most 3 GB, for 1 GB frames
    assert R.frame_threads(100, 64 << 30) == 1
    monkeypatch.setattr(R, "physical_memory", lambda: 8 << 30)
    assert R.frame_threads(100, 1 << 30) == 2                  # a quarter of 8 GB
    monkeypatch.setattr(R, "physical_memory", lambda: 64 << 30)
    assert R.frame_threads(100, 1 << 30) == 3                  # never more than 3 GB, however big the computer
    monkeypatch.setattr(R, "physical_memory", lambda: 0)       # unknown: 1.5 GB
    assert R.frame_threads(100, 500 << 20) == 3
    monkeypatch.setattr(R.os, "cpu_count", lambda: 2)
    assert R.frame_threads(100, 1) == 1                        # one core for us, one for the rest
    monkeypatch.setenv("C3D_RENDER_THREADS", "3")
    assert R.frame_threads(100, 64 << 30) == 3
    monkeypatch.setenv("C3D_RENDER_THREADS", "1")
    assert R.frame_threads(100) == 1


def test_splat_keys_sort_like_an_argsort(monkeypatch):
    """Fragments sort as one int64 key (pixel, splat in its chunk, alpha): the same image as the
    argsort path, which is kept for frames too big to leave 16 alpha bits."""
    import chimera3d.render.splats as S
    from chimera3d.render import render_image
    assert S.key_bits(384 * 216, 250_000) == (18, 24)
    assert S.key_bits(4096 * 4096, 2_000_000) == (21, 18)
    assert S.key_bits(4096 * 4096, 1 << 30)[1] == 0             # no room: argsort
    rng = np.random.default_rng(2)
    n = 3000
    q = rng.normal(size=(n, 4))
    sc = Scene()
    sc.add(Obj("s", "splats", Splats(rng.normal(size=(n, 3)) * 0.5, np.exp(rng.uniform(-4, -2, (n, 3))),
                                     q / np.linalg.norm(q, axis=1, keepdims=True), rng.random((n, 3)),
                                     rng.uniform(0.2, 1.0, n))))
    a, _ = render_image(sc, "three-quarter", 96, transparent=True)
    monkeypatch.setattr(S, "key_bits", lambda npix, k: (max(1, int(k - 1).bit_length()), 0))
    b, _ = render_image(sc, "three-quarter", 96, transparent=True)
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1


def test_a_splat_frame_holds_one_chunk_of_fragments_at_a_time():
    """Fragments are made, sorted and composited CHUNK_CELLS box cells at a time and the per-splat
    temporaries are freed first: a frame of 40k overlapping splats (about 3.9M box cells) peaks
    near 60 MB, far below what all its fragments take (the old 6M-cell chunks: 625 MB)."""
    import tracemalloc
    import chimera3d.render.splats as S
    from chimera3d.render import Renderer
    rng = np.random.default_rng(4)
    n = 40_000
    sc = Scene()
    sc.add(Obj("s", "splats", Splats(rng.normal(size=(n, 3)) * 0.4, np.full((n, 3), 0.02),
                                     np.tile([1.0, 0, 0, 0], (n, 1)), rng.random((n, 3)), np.full(n, 0.6))))
    r = Renderer(sc)
    v, w, h = r.view("front", 384)
    if hasattr(S, "_screen"):                                  # (the box cells this frame has to fill)
        sp = S._screen(r.splats, v, w, h, v.focal_px(w, h))
        cells = int(((sp["x1"] - sp["x0"]) * (sp["y1"] - sp["y0"])).sum())
        assert cells > 10 * S.CHUNK_CELLS and cells > 3_500_000
    tracemalloc.start()
    try:
        img, info = r.render(v, w, h, samples=1)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert info["splats"] == n
    assert peak < 200e6, peak / 1e6


def test_animations_have_a_pixel_budget_and_a_size_note(c3d, monkeypatch, tmp_path):
    """turntable 360 frames at 1024 px ran 11 minutes into an 85 MB GIF: an animation renders at
    most ANIM_PIXELS output pixels (fewer frames, with a note), and any render file over what
    Chimera carries gets the note 'export' gives, with what to type instead."""
    from PIL import Image
    import chimera3d.render as R
    import chimera3d.ops.render_ops as RO
    assert 30 <= R.ANIM_PIXELS // (1024 * 1024) <= 60           # 360 frames at 1024 px -> under 60
    assert R.ANIM_PIXELS // (384 * 384) >= 300                  # a default-size turntable keeps its frames
    sc = Scene()
    sc.add(Obj("cube", "mesh", cube_mesh(1.0, colors=(0.9, 0.5, 0.1, 1.0))))
    T = 40
    pos = np.stack([np.linspace(-2, 2, T), np.full(T, -6.0), np.ones(T)], 1)
    rot = np.array([matrix3_to_quat(look_at_matrix3(p, (0, 0, 0))) for p in pos])
    sc.add(Obj("cam", "camera", Camera(anim=CameraAnim(pos, rot, np.full(T, 35.0)))))
    sc.frame_end = T
    sc.save(c3d.scene_path)
    monkeypatch.setattr(R, "ANIM_PIXELS", 64 * 64 * 5)
    out = tmp_path / "t.gif"
    ok, res = c3d(f"turntable {out} --frames 20 --size 64")
    assert ok, res
    assert Image.open(out).n_frames == 5 and res[0]["data"]["frames"] == 5
    assert "frames 20 -> 5 at 64 px" in res[0]["message"] and "over what Chimera carries" not in res[0]["message"]
    ok, res = c3d(f"animate {tmp_path / 'a.gif'} --every 1 --size 64")
    assert ok and res[0]["data"]["frames"] <= 8                 # 64x36 frames: 5 x 64 x 64 pixels in all
    assert "to stay under 8 frames at 64x36" in res[0]["message"]
    monkeypatch.setattr(RO, "CHIMERA_FILE_LIMIT", 200)
    ok, res = c3d(f"turntable {tmp_path / 't2.gif'} --frames 3 --size 64; render {tmp_path / 'r.png'} --size 64; "
                  f"animate {tmp_path / 'a2.webp'} --size 64")
    assert ok, res
    msg = res[0]["message"]
    assert "note: t2.gif is" in msg and "over what Chimera carries (32 MB a file)" in msg
    assert "--frames 2 or --size 32" in msg and "t2.webp" in msg
    assert "note: r.png is" in res[1]["message"] and "--size 32" in res[1]["message"]
    assert "note: a2.webp is" in res[2]["message"] and "--every" in res[2]["message"] and ".webp (" not in res[2]["message"]


def test_splats_behind_an_opaque_layer_are_skipped_exactly(monkeypatch):
    """A splat whose whole box is opaque already is skipped before its Gaussian is evaluated
    (the 1M-splat 3DGS render went from 4.9 s to 1.6 s): the image is the same as without."""
    import chimera3d.render.splats as S
    from chimera3d.render import Renderer
    rng = np.random.default_rng(9)
    wall = 3000                                                # an opaque wall of splats in front ...
    P = np.concatenate([np.stack([rng.uniform(-1, 1, wall), np.full(wall, -0.5), rng.uniform(-1, 1, wall)], 1),
                        rng.normal(size=(3000, 3)) * 0.3 + [0, 0.5, 0]])   # ... and a cloud behind it
    n = len(P)
    sc = Scene()
    sc.add(Obj("s", "splats", Splats(P, np.full((n, 3), 0.06), np.tile([1.0, 0, 0, 0], (n, 1)), rng.random((n, 3)),
                                     np.full(n, 0.99))))
    monkeypatch.setattr(S, "CHUNK_CELLS", 20_000)
    r = Renderer(sc)
    v, w, h = r.view("front", 96)
    f = v.focal_px(w, h)
    blank = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    rgb_a, al_a, info_a = S.render_splats(r.splats, v, w, h, f, *blank, None)
    monkeypatch.setattr(S, "SKIP_COVERED", False)
    rgb_b, al_b, info_b = S.render_splats(r.splats, v, w, h, f, *blank, None)
    assert info_a["skipped_covered"] > 1000 and info_b["skipped_covered"] == 0
    assert np.array_equal(rgb_a, rgb_b) and np.array_equal(al_a, al_b)


# ---------------------------------------------------------------- the sweep

def test_a_picture_size_in_the_file_slot_is_size(c3d):
    """'render 1080x1080' and 'render 1080px' wrote 512 px pictures named 1080x1080.png / 1080px.png."""
    from PIL import Image
    from chimera3d import config
    for word, px in (("100x100", 100), ("96px", 96), ("120x80", 120)):
        ok, res = c3d(f"add cube; render {word} --samples 1")
        assert ok and f"read '{word}' as --size {px}" in res[-1]["message"], res[-1]
        path = res[-1]["files"][0]
        assert os.path.basename(path) != f"{word}.png" and max(Image.open(path).size) == px
        assert c3d("new")[0]
    ok, res = c3d("add cube; views 160x160")
    assert ok and "read '160x160' as --size 160" in res[-1]["message"]
    ok, res = c3d("render shot1 --size 32 --samples 1")              # a name with a digit stays a file name
    assert ok and os.path.basename(res[-1]["files"][0]) == "shot1.png"
    assert not os.path.exists(os.path.join(config.renders_dir(), "100x100.png"))

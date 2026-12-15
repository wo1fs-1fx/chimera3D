"""Materials (color, material presets, gradient, texture, world) and lights (light, lights)."""
import math

import numpy as np
import pytest

from chimera3d.ops.light import DEFAULT_POWER, RIGS, aim_euler
from chimera3d.ops.material import GOLD_LINEAR, PRESETS, safe_name
from chimera3d.scene import Light, Obj, Points, Scene, Splats, euler_to_matrix3, parse_color

RESERVED = ("MX_", "MX ", "L_", "CAM_", "FX_", "AUDIO_CTRL")


def _mat(sc, name):
    o = sc.objects[name]
    return sc.materials[o.materials[0]]


def _aim_dir(o):
    """World direction a light shines along (its local -Z)."""
    return -euler_to_matrix3(o.rotation)[:, 2]


def _no_reserved(sc):
    names = list(sc.objects) + list(sc.materials) + list(sc.images)
    assert not any(n.startswith(RESERVED) for n in names), names


# ---------------------------------------------------------------- color / material

def test_color_sets_material_and_says_vertex_colors_off(c3d):
    ok, res = c3d("add cube; gradient cube red blue; color cube #ff0044")
    assert ok, res
    sc = c3d.load()
    m = _mat(sc, "cube")
    assert np.allclose(m.color, parse_color("#ff0044"), atol=1e-6)
    assert m.use_vertex_colors is False
    assert "vertex colors off" in res[2]["message"]
    ok, res = c3d("color red")                          # one object: the name can be left out
    assert ok and res[0]["message"].startswith("color cube: #e01b24")


def test_color_points_splats_lights(c3d):
    sc = Scene()
    sc.add(Obj("cloud", "points", Points(np.random.rand(50, 3))))
    sc.add(Obj("gs", "splats", Splats(np.zeros((4, 3)), np.full((4, 3), 0.01), np.tile([1, 0, 0, 0], (4, 1)),
                                      np.zeros((4, 3)), np.ones(4))))
    sc.add(Obj("lamp", "light", Light()))
    sc.save(c3d.scene_path)
    ok, res = c3d("color cloud #ff8000; color gs #ff8000; color lamp #ff8000")
    assert ok, res
    sc = c3d.load()
    lin = np.asarray(parse_color("#ff8000"))
    assert np.allclose(sc.objects["cloud"].data.colors, lin, atol=1e-6)            # linear
    assert np.allclose(sc.objects["gs"].data.colors, [1.0, 128 / 255, 0], atol=2e-3)  # sRGB for splats
    assert np.allclose(sc.objects["lamp"].data.color, lin[:3], atol=1e-6)
    assert "50 points" in res[0]["message"]


@pytest.mark.parametrize("preset", list(PRESETS))
def test_material_preset_values(c3d, preset):
    ok, res = c3d(f"add sphere ball; material ball {preset}")
    assert ok, res
    m = _mat(c3d.load(), "ball")
    metallic, rough, glow, alpha, fixed, _default = PRESETS[preset]
    assert m.preset == preset and m.metallic == metallic and m.roughness == rough
    assert m.emission_strength == glow and abs(m.color[3] - alpha) < 1e-9
    if glow:
        assert np.allclose(m.emission, m.color[:3])
    else:
        assert tuple(m.emission) == (0.0, 0.0, 0.0)
    if fixed is not None:
        assert np.allclose(m.color[:3], fixed, atol=1e-6)


def test_material_specific_looks(c3d):
    ok, res = c3d("add sphere a; add sphere b --at 2,0,0; add sphere c --at 4,0,0; "
                  "material a gold; material b neon #00ff88; material c glass")
    assert ok, res
    sc = c3d.load()
    assert np.allclose(_mat(sc, "a").color[:3], GOLD_LINEAR) and _mat(sc, "a").metallic == 1.0
    nb = _mat(sc, "b")
    assert np.allclose(nb.emission, parse_color("#00ff88")[:3]) and nb.emission_strength >= 5
    assert _mat(sc, "c").color[3] < 0.5
    assert "glow" in res[4]["message"] and "alpha" in res[5]["message"]


def test_material_near_misses(c3d):
    ok, res = c3d("add sphere ball; material ball shiny; material ball red; material ball blue metal; "
                  "material ball mirror; material ball glosy")
    assert ok, res
    assert res[1]["message"].startswith("material ball: glossy ")       # a synonym (read by the registry)
    assert "no look given, kept the glossy look" in res[2]["message"]   # a colour alone keeps the look
    assert res[3]["data"]["preset"] == "metal" and res[4]["data"]["preset"] == "chrome"
    assert "read 'glosy' as 'glossy'" in res[5]["message"]              # a near-miss says so
    sc = c3d.load()
    m = _mat(sc, "ball")
    assert m.preset == "glossy" and np.allclose(m.color[:3], parse_color("#e8e8e8")[:3])   # chrome's colour kept
    ok, res = c3d("material ball holographic")
    assert not ok and "matte, glossy" in res[-1]["message"]


def test_shared_material_is_copied_not_changed(c3d):
    sc = Scene()
    from chimera3d.geom import box
    sc.materials["shared"] = __import__("chimera3d.scene", fromlist=["Material"]).Material("shared")
    sc.add(Obj("a", "mesh", box(), materials=["shared"]))
    sc.add(Obj("b", "mesh", box(), location=(2, 0, 0), materials=["shared"]))
    sc.save(c3d.scene_path)
    ok, res = c3d("color a red")
    assert ok, res
    sc = c3d.load()
    assert sc.objects["b"].materials == ["shared"]
    assert sc.objects["a"].materials[0] != "shared"
    assert np.allclose(sc.materials["shared"].color, (0.8, 0.8, 0.8, 1.0))


def test_reserved_names_never_created(c3d):
    sc = Scene()
    from chimera3d.geom import box
    sc.add(Obj("MX_logo", "mesh", box()))
    sc.save(c3d.scene_path)
    ok, res = c3d("color MX_logo red; light point L_key; add cube CAM_box")
    assert ok, res
    sc = c3d.load()
    assert not any(n.startswith(RESERVED) for n in sc.materials)
    assert "key" in sc.objects and "box" in sc.objects
    assert safe_name("MX_L_thing", "x") == "thing" and safe_name("FX_", "fallback") == "fallback"


# ---------------------------------------------------------------- gradient

def test_gradient_end_colours(c3d):
    ok, res = c3d("add cube; material cube glossy #336699; gradient cube red blue")
    assert ok, res
    sc = c3d.load()
    me = sc.objects["cube"].data
    z = sc.world_positions(sc.objects["cube"])[:, 2]
    red, blue = np.asarray(parse_color("red")), np.asarray(parse_color("blue"))
    assert np.allclose(me.colors[z <= z.min() + 1e-6], red, atol=1e-6)
    assert np.allclose(me.colors[z >= z.max() - 1e-6], blue, atol=1e-6)
    m = _mat(sc, "cube")
    assert m.use_vertex_colors is True and np.allclose(m.color[:3], 1.0)
    assert m.preset == "glossy"                       # the look is kept, only the colour goes white
    ok, res = c3d("gradient cube red blue --axis -z")
    me = c3d.load().objects["cube"].data
    assert np.allclose(me.colors[z <= z.min() + 1e-6], blue, atol=1e-6)


def test_gradient_midpoint_is_srgb_even(c3d):
    ok, res = c3d("add grid g --segments 10; gradient g black white --axis x")
    assert ok, res
    sc = c3d.load()
    me = sc.objects["g"].data
    x = sc.world_positions(sc.objects["g"])[:, 0]
    mid = me.colors[np.abs(x - x.mean()) < 1e-6][0]
    assert abs(mid[0] - parse_color((0.5, 0.5, 0.5))[0]) < 1e-3   # 50% grey in sRGB, stored linear
    assert "flat along z" not in res[1]["message"]


def test_gradient_radial_and_flat_axis(c3d):
    ok, res = c3d("add grid g --segments 10; gradient g black white --mode radial; add plane p --at 3,0,0; "
                  "gradient p red blue")
    assert ok, res
    sc = c3d.load()
    me = sc.objects["g"].data
    p = sc.world_positions(sc.objects["g"])
    r = np.hypot(p[:, 0] - p[:, 0].mean(), p[:, 1] - p[:, 1].mean())
    assert np.allclose(me.colors[np.argmin(r)], parse_color("black"))
    assert np.allclose(me.colors[np.argmax(r)], parse_color("white"))
    assert "flat along z, used x" in res[3]["message"]


def test_gradient_points_and_splats(c3d):
    sc = Scene()
    pts = np.stack([np.zeros(11), np.zeros(11), np.linspace(0, 1, 11)], 1)
    sc.add(Obj("cloud", "points", Points(pts)))
    sc.add(Obj("gs", "splats", Splats(pts, np.full((11, 3), 0.01), np.tile([1, 0, 0, 0], (11, 1)),
                                      np.zeros((11, 3)), np.ones(11))))
    sc.save(c3d.scene_path)
    ok, res = c3d("gradient all black white")
    assert ok, res
    sc = c3d.load()
    assert np.allclose(sc.objects["cloud"].data.colors[-1], parse_color("white"))
    assert np.allclose(sc.objects["gs"].data.colors[5], 0.5, atol=2e-3)        # sRGB midpoint


# ---------------------------------------------------------------- texture

@pytest.fixture
def poster(tmp_path):
    from PIL import Image
    a = np.zeros((40, 60, 3), np.uint8)
    a[..., 0] = np.linspace(0, 255, 60)[None]
    p = tmp_path / "poster.png"
    Image.fromarray(a).save(p)
    Image.fromarray(a).save(tmp_path / "poster.webp")
    return p


@pytest.mark.parametrize("mode", ["front", "box", "top"])
def test_texture_uvs_in_range(c3d, poster, mode):
    ok, res = c3d(f'add sphere ball; texture ball "{poster}" --project {mode}')
    assert ok, res
    sc = c3d.load()
    o = sc.objects["ball"]
    m = _mat(sc, "ball")
    assert m.texture in sc.images and sc.images[m.texture][1] == "image/png"
    uv = o.data.uvs
    assert uv is not None and len(uv) == o.data.n_verts
    assert uv.min() >= 0.0 and uv.max() <= 1.0
    assert np.allclose(m.color[:3], 1.0) and m.use_vertex_colors is False
    assert f"{mode} projection" in res[1]["message"]


def test_texture_box_splits_faces_and_front_maps_x(c3d, poster):
    ok, res = c3d(f'add cube; texture cube "{poster}" --project front')
    assert ok, res
    sc = c3d.load()
    o = sc.objects["cube"]
    w = sc.world_positions(o)
    uv = o.data.uvs
    assert np.allclose(uv[:, 0], (w[:, 0] - w[:, 0].min()) / np.ptp(w[:, 0]), atol=1e-6)
    assert np.allclose(uv[:, 1], (w[:, 2] - w[:, 2].min()) / np.ptp(w[:, 2]), atol=1e-6)
    ok, res = c3d(f'add sphere s --at 3,0,0; texture s "{poster}" --project box')
    s = c3d.load().objects["s"]
    assert s.data.n_verts > 559 and s.data.n_faces == 960
    from chimera3d import geom
    assert geom.open_edges(s.data) == 0               # splitting kept the surface closed


def test_texture_reuse_webp_and_errors(c3d, poster):
    ok, res = c3d(f'add cube; add sphere b --at 2,0,0; texture cube "{poster}"; texture b "{poster}"; '
                  f'texture b "{poster.with_suffix(".webp")}"')
    assert ok, res
    sc = c3d.load()
    assert len(sc.images) == 2                         # same png stored once, webp re-encoded
    assert all(mime in ("image/png", "image/jpeg") for _b, mime in sc.images.values())
    ok, res = c3d("color all red")                     # texture removed -> unused images pruned
    assert ok and len(c3d.load().images) == 0
    ok, res = c3d(f'texture cube "{poster.parent / "nope.png"}"')
    assert not ok and "image not found" in res[-1]["message"]


# ---------------------------------------------------------------- world

def test_world(c3d):
    ok, res = c3d("world #102030 --strength 2")
    assert ok and res[0]["message"] == "world: #102030, strength 2"
    w = c3d.load().world
    assert np.allclose(w["color"], parse_color("#102030")[:3]) and w["strength"] == 2.0
    ok, res = c3d("world black --strength 500")
    assert ok and "clamped" in res[0]["message"] and c3d.load().world["strength"] == 100.0


# ---------------------------------------------------------------- lights

def test_light_default_is_key_front_right_above_and_aimed(c3d):
    ok, res = c3d("add cube; light point")
    assert ok, res
    sc = c3d.load()
    o = sc.objects["point"]
    x, y, z = o.location
    assert x > 0.5 and y < -0.5 and z > 1.0                       # front-right, above the cube
    target = np.array([0, 0, 0.5])
    d = target - np.asarray(o.location)
    assert np.dot(_aim_dir(o), d / np.linalg.norm(d)) > 0.9999   # local -Z points at the centre
    assert o.data.power == 500.0 and "front-right above" in res[1]["message"]


@pytest.mark.parametrize("kind", ["sun", "point", "spot", "area"])
def test_light_kind_defaults(c3d, kind):
    ok, res = c3d(f"add cube; light {kind}")
    assert ok, res
    o = c3d.load().objects[kind]
    assert o.data.kind == kind and o.data.power == DEFAULT_POWER[kind]
    d = np.array([0, 0, 0.5]) - np.asarray(o.location)
    assert np.dot(_aim_dir(o), d / np.linalg.norm(d)) > 0.9999


def test_light_power_scales_with_scene(c3d):
    ok, res = c3d("add cube big --size 10; light point")
    assert ok, res
    o = c3d.load().objects["point"]
    assert abs(o.data.power - 50000) / 50000 < 0.02          # 10x the size -> 100x the watts


def test_light_edit_only_changes_given(c3d):
    ok, res = c3d("add cube; light point key; light point key --power 900; light point key --color orange")
    assert ok, res
    sc = c3d.load()
    lights = [o for o in sc.objects.values() if o.kind == "light"]
    assert len(lights) == 1
    k = sc.objects["key"]
    assert k.data.power == 900 and np.allclose(k.data.color, parse_color("orange")[:3])
    assert res[2]["message"] == "light 'key': 900W"
    loc = k.location
    ok, res = c3d("light sun key")
    k = c3d.load().objects["key"]
    assert k.data.kind == "sun" and k.data.power == 3.0 and k.location == loc
    ok, res = c3d("light sun key")
    assert ok and "unchanged" in res[0]["message"]


def test_light_at_and_aim(c3d):
    ok, res = c3d("add cube; add sphere ball --at 3,0,0; light spot s --at 3,-3,3 --aim ball; "
                  "light point p --at 0,0,4 --aim 1,1,0")
    assert ok, res
    sc = c3d.load()
    s = sc.objects["s"]
    d = np.array([3, 0, 0.5]) - np.array([3, -3, 3])
    assert np.dot(_aim_dir(s), d / np.linalg.norm(d)) > 0.9999
    assert s.meta["aim"] == "ball"
    p = sc.objects["p"]
    d = np.array([1, 1, 0]) - np.array([0, 0, 4])
    assert np.dot(_aim_dir(p), d / np.linalg.norm(d)) > 0.9999
    # straight down works (look-at with a vertical view)
    e = aim_euler((0, 0, 5), (0, 0, 0))
    assert np.allclose(-euler_to_matrix3(e)[:, 2], [0, 0, -1], atol=1e-9)
    ok, res = c3d("light spot x --at 0,0,0.5 --aim cube")
    assert not ok and "sits on the point it aims at" in res[-1]["message"]


def test_light_moving_reaims_at_stored_target(c3d):
    ok, res = c3d("add cube; add sphere ball --at 3,0,0; light spot s --aim ball; light spot s --at 6,-2,2")
    assert ok, res
    s = c3d.load().objects["s"]
    d = np.array([3, 0, 0.5]) - np.array([6, -2, 2])
    assert np.dot(_aim_dir(s), d / np.linalg.norm(d)) > 0.9999


def test_light_roles_by_name_and_order(c3d):
    ok, res = c3d("add cube; light point; light area fill; light spot back")
    assert ok, res
    sc = c3d.load()
    assert sc.objects["fill"].location[0] < 0                    # fill: front-left
    assert sc.objects["back"].location[1] > 0                    # rim/back: behind
    assert sc.objects["point"].meta["role"] == "key"


def test_light_empty_scene_and_names(c3d):
    ok, res = c3d("light sun; light point cube_light")
    assert ok, res
    sc = c3d.load()
    assert sc.objects["sun"].data.power == 3.0
    ok, res = c3d("add cube; light point cube")
    assert ok, res
    assert "is a mesh, so the light got its own name" in res[-1]["message"]
    assert c3d.load().objects["cube_light2"].kind == "light"
    ok, res = c3d("light laser")
    assert not ok and "sun, point, spot, area" in res[-1]["message"]


@pytest.mark.parametrize("preset", [p for p in RIGS if p != "off"])
def test_lights_presets(c3d, preset):
    ok, res = c3d(f"add cube; light point old; lights {preset}")
    assert ok, res
    sc = c3d.load()
    lights = [o for o in sc.objects.values() if o.kind == "light"]
    assert len(lights) == len(RIGS[preset]) and "old" not in sc.objects
    for o in lights:
        d = np.array([0, 0, 0.5]) - np.asarray(o.location)
        assert np.dot(_aim_dir(o), d / np.linalg.norm(d)) > 0.9999, o.name
        assert o.data.power > 0
    _no_reserved(sc)
    if preset in ("club", "neon"):
        cols = [np.asarray(o.data.color) for o in lights if o.data.kind in ("spot", "area")]
        assert all(c.max() - c.min() > 0.5 for c in cols)       # saturated colours
        assert sum(o.data.kind == "spot" for o in lights) >= (3 if preset == "club" else 1)


def test_lights_off_and_bounds(c3d):
    ok, res = c3d("add cube big --size 4 --at 10,0,0; lights studio")
    assert ok, res
    sc = c3d.load()
    for o in sc.objects.values():
        if o.kind == "light":
            assert np.linalg.norm(np.asarray(o.location) - np.array([10, 0, 2])) > 4   # placed around the scene
    ok, res = c3d("lights off")
    assert ok and res[0]["message"] == "lights off: removed 3 lights"
    assert not [o for o in c3d.load().objects.values() if o.kind == "light"]
    ok, res = c3d("lights laser")
    assert not ok and "studio" in res[-1]["message"]


# ---------------------------------------------------------------- review regressions

def _two_slot_scene(path):
    from chimera3d.geom import box
    from chimera3d.scene import Material
    sc = Scene()
    m = box(2, 1, 1)
    fm = np.zeros(m.n_faces, np.int32)
    fm[:4] = 1
    m.face_materials = fm
    sc.materials["body"] = Material("body", color=parse_color("red"))
    sc.materials["window"] = Material("window", color=parse_color("blue"))
    sc.add(Obj("car", "mesh", m, materials=["body", "window"]))
    sc.save(path)


def test_material_keeps_multi_material_meshes(c3d):
    """'material car glossy' used to drop every slot but the first (and face_materials)."""
    _two_slot_scene(c3d.scene_path)
    ok, res = c3d("material car glossy")
    assert ok, res
    sc = c3d.load()
    o = sc.objects["car"]
    assert o.materials == ["body", "window"] and o.data.face_materials is not None
    assert np.allclose(sc.materials["body"].color, parse_color("red"))      # each slot keeps its colour
    assert np.allclose(sc.materials["window"].color, parse_color("blue"))
    assert all(sc.materials[n].preset == "glossy" for n in o.materials)
    assert "on all 2 materials" in res[0]["message"]
    ok, res = c3d("color car green")
    assert ok, res
    sc = c3d.load()
    o = sc.objects["car"]
    assert len(o.materials) == 2 and o.data.face_materials is not None
    assert all(np.allclose(sc.materials[n].color, parse_color("green")) for n in o.materials)
    assert "2 materials" in res[0]["message"]


def test_texture_all_and_multi_slot(c3d, poster):
    _two_slot_scene(c3d.scene_path)
    ok, res = c3d(f'add sphere ball --at 4,0,0; texture all "{poster}"')
    assert ok, res
    assert res[1]["message"].startswith("texture 2 meshes: poster.png 60x40")
    sc = c3d.load()
    car = sc.objects["car"]
    assert len(car.materials) == 2 and all(sc.materials[n].texture for n in car.materials)
    assert sc.materials[sc.objects["ball"].materials[0]].texture
    assert len(sc.images) == 1


def test_color_keeps_transparency_unless_given(c3d):
    """'color' on glass used to reset alpha to 1 (the glTF export then lost alphaMode BLEND)."""
    ok, res = c3d("add sphere ball; material ball glass; color ball red")
    assert ok, res
    m = _mat(c3d.load(), "ball")
    assert m.preset == "glass" and abs(m.color[3] - 0.3) < 1e-6
    assert np.allclose(m.color[:3], parse_color("red")[:3])
    ok, res = c3d("color ball #ff000080")                  # an explicit alpha is used
    assert ok and abs(_mat(c3d.load(), "ball").color[3] - 128 / 255) < 1e-6


def test_gradient_ignores_broken_points(c3d):
    sc = Scene()
    pts = np.array([[0, 0, 0], [np.nan, 0, 1], [0, 0, 2]], float)
    sc.add(Obj("cloud", "points", Points(pts)))
    sc.save(c3d.scene_path)
    ok, res = c3d("gradient cloud black white")
    assert ok and "1 broken point in cloud got the start colour" in res[0]["message"]
    cols = c3d.load().objects["cloud"].data.colors
    assert np.allclose(cols[0], parse_color("black")) and np.allclose(cols[2], parse_color("white"))


def test_texture_photo_orientation_and_downscale_note(c3d, tmp_path):
    from PIL import Image
    a = np.zeros((40, 80, 3), np.uint8)
    a[:, :40, 0] = 255                                    # left half red
    ex = Image.Exif()
    ex[0x0112] = 6                                        # shown turned 90 degrees clockwise
    Image.fromarray(a).save(tmp_path / "phone.jpg", exif=ex.tobytes())
    Image.fromarray(np.zeros((300, 2500, 3), np.uint8)).save(tmp_path / "wide.png")
    ok, res = c3d(f'add cube; texture cube "{tmp_path / "phone.jpg"}"')
    assert ok and "40x80" in res[1]["message"] and "upright" in res[1]["message"]
    import io
    sc = c3d.load()
    im = np.asarray(Image.open(io.BytesIO(next(iter(sc.images.values()))[0])).convert("RGB"))
    assert im.shape[:2] == (80, 40) and im[0, :, 0].mean() > 128   # red is now on top, as the photo is shown
    ok, res = c3d(f'texture cube "{tmp_path / "wide.png"}"')
    assert ok and "downscaled from 2500x300" in res[0]["message"]


def test_light_auto_words_units_and_percent(c3d):
    """The usage shows '--power auto'; typing it used to fail with 'not a number'."""
    ok, res = c3d("add cube; light point a --power auto --size auto --angle auto; light spot b --power 2kw; "
                  "light spot b --power 50%; light point c --power 1e9; light point 1000w; light point 2kw")
    assert ok, res
    sc = c3d.load()
    assert sc.objects["a"].data.power == DEFAULT_POWER["point"]
    assert sc.objects["b"].data.power == 1000.0
    assert sc.objects["c"].data.power == 1e7 and "power cut to" in res[4]["message"]
    assert sorted(o.data.power for o in sc.objects.values() if o.kind == "light" and o.name not in {"a", "b", "c"}) == \
        [1000.0, 2000.0]
    ok, res = c3d("light point d --power lots")
    assert not ok and "2kw" in res[-1]["message"]


def test_light_colour_words_and_temperatures(c3d):
    from chimera3d.ops.light import kelvin_rgb
    ok, res = c3d("add cube; light spot key --color warm; light area 3200k; light point m --color moonlight; "
                  "light spot key --color white")
    assert ok, res
    sc = c3d.load()
    assert "3000K" in res[1]["message"] and "3200K" in res[2]["message"]
    area = sc.objects["area"].data                         # '3200k' where the name goes is the colour
    assert area.color[0] == 1.0 and area.color[2] < 0.3
    m = sc.objects["m"].data
    assert m.color[2] == 1.0 and m.color[0] < 1.0          # moonlight is bluish
    assert np.allclose(sc.objects["key"].data.color, 1.0)  # a typed 'white' still edits the light
    assert min(kelvin_rgb(6500)) > 0.93                    # about white
    ok, res = c3d("light point --color nonsense")
    assert not ok and "3200k" in res[-1]["message"]


def test_light_aim_errors_and_edit_is_atomic(c3d):
    ok, res = c3d("add cube; light spot key --at 2,-2,2")
    assert ok, res
    ok, res = c3d("light spot s --aim 1,2")
    assert not ok and "3 numbers x,y,z" in res[-1]["message"]
    before = c3d.load().objects["key"]
    # a failing edit inside a batch must not leave a half-edited light behind
    ok, res = c3d("add sphere ball --at 3,0,0; light sun key --at 5,5,5 --aim nothing")
    assert not ok
    after = c3d.load().objects["key"]
    assert after.data.kind == "spot" and after.location == before.location and after.rotation == before.rotation
    ok, res = c3d("light spot key --aim ball; light spot key --aim scene")
    assert ok, res
    k = c3d.load().objects["key"]
    assert k.meta["aim"] == "scene"


def test_light_reserved_word_name(c3d):
    ok, res = c3d("light spot all")
    assert ok and "means every object" in res[0]["message"]
    assert "all" not in c3d.load().objects


# ---------------------------------------------------------------- rig levels (white floor not blown out)

def _floor_front(c3d, rig, size=192):
    """Median display colour (sRGB 0..1, AgX Medium High Contrast) of a white matte 6 m floor in front of
    a grey cube, seen from the front like Mixxer's camera, under a light rig."""
    from chimera3d.render import Renderer
    from chimera3d.scene import Camera, look_at_matrix3, matrix3_to_euler
    ok, res = c3d(f"add plane floor --size 6; color floor white; add cube; color cube #808080; lights {rig}")
    assert ok, res
    sc = c3d.load()
    eye = np.array([0.0, -6.0, 3.0])
    sc.add(Obj("cam", "camera", Camera(lens_mm=35.0), location=tuple(eye),
               rotation=matrix3_to_euler(look_at_matrix3(eye, np.array([0.0, 0.0, 0.4])))))
    sc.active_camera = "cam"
    r = Renderer(sc)
    v, w, h = r.view("camera", size)
    rgba, _ = r.render(v, w, h, samples=1, rig="world")
    img = rgba[..., :3].astype(np.float64) / 255.0
    H, W = img.shape[:2]
    patch = img[int(0.81 * H):int(0.89 * H), int(0.46 * W):int(0.54 * W)].reshape(-1, 3)
    return np.median(patch, 0)


@pytest.mark.parametrize("rig", ["studio", "soft"])
def test_white_floor_under_studio_and_soft_lands_near_0_8(c3d, rig):
    c = _floor_front(c3d, rig)
    lum = float(c @ [0.2126, 0.7152, 0.0722])
    assert 0.75 <= lum <= 0.85, (rig, c)            # was ~0.99-1.0 (blown out)


def test_other_rigs_keep_their_character_without_blowing_out(c3d):
    looks = {}
    for rig in ("rim", "club", "neon", "sunset", "dark"):
        c3d("lights off; delete all")
        looks[rig] = _floor_front(c3d, rig)
    for rig, c in looks.items():
        assert float(c.max()) < 0.88, (rig, c)
    for rig in ("club", "neon"):                   # coloured, not pastel white
        assert float(looks[rig].max() - looks[rig].min()) > 0.15, (rig, looks[rig])
    assert float(looks["dark"] @ [0.2126, 0.7152, 0.0722]) < 0.55     # moody stays dark
    assert looks["sunset"][2] > looks["sunset"][0]                    # blue sky over the floor


def test_rig_level_scales_every_light_of_the_rig(c3d):
    from chimera3d.ops.light import RIG_LEVEL, auto_power
    ok, res = c3d("add cube; lights studio")
    assert ok, res
    sc = c3d.load()
    for o in sc.objects.values():
        if o.kind != "light":
            continue
        role = next(r for r in RIGS["studio"] if r[0] == o.name)
        dist = float(np.linalg.norm(np.asarray(o.location) - np.array([0, 0, 0.5])))
        assert o.data.power == pytest.approx(auto_power(role[1], dist, role[5] * RIG_LEVEL["studio"]), rel=0.02)
    assert set(RIG_LEVEL) == set(RIGS) - {"off"}


@pytest.mark.parametrize("word", ["party", "disco", "PARTY"])
def test_lights_party_and_disco_mean_club(c3d, word):
    ok, res = c3d(f"add cube; lights {word}")
    assert ok, res
    assert res[-1]["data"]["preset"] == "club" and res[-1]["message"].startswith("lights club:")
    assert len([o for o in c3d.load().objects.values() if o.kind == "light"]) == len(RIGS["club"])


# ---------------------------------------------------------------- phase 3 fixes

def test_k25_material_preset_is_a_choice_with_the_looks_as_enum():
    """K25: 'c3d tools' gives the looks as an enum (synonyms are read, not listed); no registry warnings."""
    from chimera3d import registry as R
    from chimera3d.cli import load_commands
    from chimera3d.ops.material import PRESET_NAMES, PRESET_SYNONYMS
    load_commands()
    cmd = R.COMMANDS["material"]
    props = R.tool_schema(cmd)["function"]["parameters"]["properties"]
    assert props["preset"]["enum"] == PRESET_NAMES and "shiny" not in props["preset"]["enum"]
    assert set(PRESET_SYNONYMS.values()) <= set(PRESET_NAMES)
    assert not [w for w in R.REGISTRY_WARNINGS if w.startswith("material ")]
    assert "one of: matte, glossy, plastic" in cmd.help()


@pytest.mark.parametrize("line,preset,color", [
    ("material ball glossy", "glossy", None),
    ("material ball GLOSSY", "glossy", None),
    ("material ball shiny", "glossy", None),                  # synonyms, as before
    ("material ball see-through", "glass", None),
    ("material ball silver", "chrome", "#e8e8e8"),           # a synonym wins over the colour silver
    ("material ball metal silver", "metal", "silver"),
    ("material ball red", "matte", "red"),                   # a colour alone keeps the look
    ("material ball ff0044", "matte", "#ff0044"),
    ("material ball '#ff0044'", "matte", "#ff0044"),
    ("material ball red glossy", "glossy", "red"),           # the colour first
    ("material ball pink neon", "neon", "pink"),
    ("material ball glossy 255,0,68", "glossy", "#ff0044"),
    ("material ball --preset metal --color blue", "metal", "blue"),
    ("material ball wood", "matte", None),                   # new synonyms: materials people name
    ("material ball copper", "metal", None),
    ("material ball cel-shaded red", "toon", "red"),
    ("mat ball chrome", "chrome", "#e8e8e8"),
    ("material ball car-paint red", "glossy", "red"),          # R5 car-red: car paint is glossy (was read as matte)
    ("material ball 'car paint' red", "glossy", "red"),
    ("material ball clearcoat", "glossy", None),
    ("material ball matte paint", "matte", None),              # 'paint' only qualifies the look named with it
    ("material ball glossy red paint", "glossy", "red"),
])
def test_k25_material_keeps_accepting_what_it_accepted(c3d, line, preset, color):
    ok, res = c3d(f"add sphere ball; add cube; {line}")
    assert ok, res
    m = _mat(c3d.load(), "ball")
    assert m.preset == preset and res[-1]["data"]["preset"] == preset
    if color is not None:
        assert np.allclose(m.color[:3], parse_color(color)[:3], atol=1e-6)


def test_k25_colour_alone_in_a_one_mesh_scene_and_as_a_flag(c3d):
    ok, res = c3d("add sphere ball; material ball glass; material red; material ball --color blue")
    assert ok, res
    assert "kept the glass look" in res[2]["message"] and "kept the glass look" in res[3]["message"]
    m = _mat(c3d.load(), "ball")
    assert m.preset == "glass" and np.allclose(m.color[:3], parse_color("blue")[:3])
    ok, res = c3d("material ball")
    assert not ok and "needs a look" in res[-1]["message"] and "material ball glossy red" in res[-1]["message"]


def test_material_colour_alone_keeps_each_objects_own_look(c3d):
    """'material all red' gave every object the first object's look (the cube became glass)."""
    ok, res = c3d("add sphere ball; material ball glass; add cube; material cube metal; material all red")
    assert ok, res
    sc = c3d.load()
    assert _mat(sc, "ball").preset == "glass" and _mat(sc, "cube").preset == "metal"
    assert all(np.allclose(_mat(sc, n).color[:3], parse_color("red")[:3]) for n in ("ball", "cube"))
    assert "each object kept its look" in res[-1]["message"]


def test_wrong_object_name_error_gives_the_line_to_type(c3d):
    """A name that names nothing, in a scene with one object, says the line with that object."""
    ok, res = c3d("text BASS DROP")
    assert ok, res
    ok, res = c3d("color text gold")
    assert not ok and res[-1]["message"].startswith("error: no object named 'text'")
    assert res[-1]["message"].endswith("bass_drop. like: color bass_drop gold")
    ok, res = c3d("gradient text red blue --axis x")
    assert not ok and res[-1]["message"].endswith("like: gradient bass_drop red blue --axis x")
    ok, res = c3d("color logo '#ff0044'")
    assert not ok and res[-1]["message"].endswith("like: color bass_drop '#ff0044'")   # quoted for a shell
    from chimera3d.ops.material import material_cmd
    from chimera3d.registry import C3DError
    with pytest.raises(C3DError, match=r"objects: bass_drop\. like: material bass_drop gold$"):
        material_cmd(c3d.load(), "text", "gold")              # (what the parser hands over once it stops
    ok, res = c3d("add cube; color text gold")                 # filling in the only object: core)
    assert not ok and "objects: bass_drop, cube" in res[-1]["message"] and "like:" not in res[-1]["message"]


def test_light_colour_word_where_the_name_goes(c3d):
    """'light spot red' made a white light named red; a colour there is the colour, with a note."""
    ok, res = c3d("text DROP --name logo; light spot red --aim logo; light point ff0044; light point 1e3")
    assert ok, res
    msg = res[1]["message"]
    assert msg.startswith("added spot light 'spot'") and "#e01b24" in msg and "took 'red' as --color" in msg
    sc = c3d.load()
    assert "red" not in sc.objects and np.allclose(sc.objects["spot"].data.color, parse_color("red")[:3])
    assert np.allclose(sc.objects["point"].data.color, parse_color("#ff0044")[:3])
    assert sc.objects["point2"].data.power == 1000.0                     # a number is still the power
    ok, res = c3d("light spot red --color blue; light spot red --power 900")   # --color given: red is the name
    assert ok, res
    sc = c3d.load()
    assert np.allclose(sc.objects["red"].data.color, parse_color("blue")[:3]) and sc.objects["red"].data.power == 900
    ok, res = c3d("light area 3200k")
    assert ok and "3200K" in res[0]["message"] and "took '3200k' as --color" in res[0]["message"]


def test_k23_light_sizes_angles_and_aim_take_units(c3d):
    """--size 50cm and --aim 0,0,50cm were errors (float(s.rstrip('m')))."""
    ok, res = c3d("add cube; light spot s --size 50cm --angle 30deg --aim 0,0,50cm; light point p --aim (0,0,1) "
                  "--size 5mm; light spot q --size nan")
    assert ok, res
    sc = c3d.load()
    s = sc.objects["s"]
    assert s.data.size == pytest.approx(0.5) and s.data.spot_angle == pytest.approx(30.0)
    d = np.array([0, 0, 0.5]) - np.asarray(s.location)
    assert np.dot(_aim_dir(s), d / np.linalg.norm(d)) > 0.9999
    p = sc.objects["p"]
    d = np.array([0, 0, 1.0]) - np.asarray(p.location)
    assert np.dot(_aim_dir(p), d / np.linalg.norm(d)) > 0.9999 and p.data.size == pytest.approx(0.005)
    ok, res = c3d("light spot t --size big")
    assert not ok and "size: 'big' is not a number" in res[-1]["message"] and "50cm" in res[-1]["message"]


def _my_commands():
    from chimera3d import registry as R
    from chimera3d.cli import load_commands
    load_commands()
    mods = ("chimera3d.ops.material", "chimera3d.ops.light", "chimera3d.ops.primitives", "chimera3d.ops.text3d")
    return [c for c in R.COMMANDS.values() if getattr(c.fn, "__module__", "") in mods]


def test_examples_and_hex_hints_work_typed_into_a_shell():
    """'#' starts a comment in sh/bash/zsh -c: 'color cube #ff0044' reached c3d as 'color cube'. Examples,
    summaries and colour hints must read the same with and without shell comments."""
    import re
    import shlex
    cmds = _my_commands()
    assert {c.name for c in cmds} >= {"color", "material", "gradient", "texture", "world", "light", "lights",
                                       "add", "text"}
    for c in cmds:
        typed = [c.example] + ([c.summary.rsplit(": ", 1)[-1]] if ": " in c.summary else [])
        for t in typed:                                        # what models copy into a shell
            assert shlex.split(t, comments=True) == shlex.split(t), (c.name, t)
        for t in typed + [a.help for a in c.args]:             # and the colour hints they copy from
            assert not re.search(r"(?<!')#[0-9a-f]{3,8}", t, re.I), (c.name, t)


@pytest.mark.parametrize("cmd", ["color", "gradient", "world"])
def test_hex_examples_run_as_written(c3d, cmd):
    from chimera3d import registry as R
    from chimera3d.cli import load_commands
    load_commands()
    ok, res = c3d(f"add cube; {R.COMMANDS[cmd].example}")
    assert ok, res
    sc = c3d.load()
    if cmd == "color":
        assert np.allclose(_mat(sc, "cube").color, parse_color("#ff0044"), atol=1e-6)
    elif cmd == "world":
        assert np.allclose(sc.world["color"], parse_color("#0b0b12")[:3], atol=1e-6)


# ---------------------------------------------------------------- the sweep

def test_finish_words_next_to_a_look_give_that_look(c3d):
    """'material ball shiny chrome' gave glossy grey (shiny = glossy, chrome = the colour chrome) and 'chrome shiny'
    said "bad color 'shiny'"; both are chrome now, with a note."""
    for line in ("material ball shiny chrome", "material ball chrome shiny", "material ball polished gold"):
        ok, res = c3d(f"add sphere ball; {line}")
        assert ok, res
        look = line.split()[-1] if line.split()[-1] != "shiny" else "chrome"
        m = _mat(c3d.load(), "ball")
        assert m.preset == look and m.metallic == 1.0 and "as " + look in res[-1]["message"], res[-1]["message"]
        assert c3d("new")[0]
    ok, res = c3d("add sphere ball; material ball shiny red")
    assert ok and _mat(c3d.load(), "ball").preset == "glossy"


def test_help_says_what_world_and_color_do():
    from chimera3d import registry as R
    from chimera3d.cli import load_commands
    load_commands()
    assert "brightness 0-100" in R.COMMANDS["world"].help()
    assert "object or light name, or all (objects)" in R.COMMANDS["color"].help()


def test_texture_completes_a_picture_name(c3d, tmp_path, monkeypatch):
    """K12: 'texture box kitty' takes kitty.png beside it, with a note."""
    from PIL import Image
    monkeypatch.chdir(tmp_path)
    Image.new("RGB", (8, 8), (200, 30, 30)).save(tmp_path / "kitty.png")
    ok, res = c3d("add cube box; texture box kitty")
    assert ok and "used kitty.png for 'kitty'" in res[-1]["message"], res[-1]
    ok, res = c3d("texture box kity")
    assert not ok and "image not found: kity. did you mean: kitty.png?" in res[-1]["message"]


def test_light_reads_a_colour_or_side_after_its_name(c3d):
    """'light spot key red' and 'light area key warm left' failed ("unexpected 'red'"); --side puts a light on a
    side of the scene, and '--at left' is read as --side left."""
    ok, res = c3d("add cube; light spot key red; light area fill warm left; light point rim --at left; light sun right")
    assert ok, res
    sc = c3d.load()
    assert np.allclose(sc.objects["key"].data.color, parse_color("red")[:3])
    assert sc.objects["fill"].location[0] < -1.0 and "3000K" in res[2]["message"]
    assert sc.objects["rim"].location[0] < -1.0 and "read '--at left' as --side left" in res[3]["message"]
    assert sc.objects["sun"].location[0] > 1.0 and "took 'right' as --side" in res[4]["message"]
    ok, res = c3d("light spot back")                                # a role's name stays a name (the rim light)
    assert ok and c3d.load().objects["back"].location[1] > 0


# ---------------------------------------------------------------- bench R5: a colour on a textured mesh

def _textured(c3d, poster, names=("car",)):
    """Cubes with the poster as their image texture (the texture command's image: pruned once nothing uses it)."""
    line = "; ".join(f'add cube {n} --at {2 * i},0,0; texture {n} "{poster}"' for i, n in enumerate(names))
    ok, res = c3d(line)
    assert ok, res


def test_material_colour_replaces_a_texture(c3d, poster):
    """car-red (R5, 0 of 5): 'material car glossy red' kept the picture under a dark red tint and said nothing."""
    _textured(c3d, poster)
    ok, res = c3d("material car glossy red")
    assert ok, res
    assert res[0]["message"] == ("material car: glossy #e01b24 metal 0 rough 0.15 "
                                 "(texture removed; --keep-texture keeps it, tinted)")
    sc = c3d.load()
    m = _mat(sc, "car")
    assert m.texture is None and len(sc.images) == 0           # (the texture command's image goes with it)
    assert m.preset == "glossy" and np.allclose(m.color, parse_color("red"), atol=1e-6)
    ok, res = c3d("material car glossy blue")                    # nothing left to remove: nothing said
    assert ok and res[0]["message"] == "material car: glossy #1c71d8 metal 0 rough 0.15"


def test_material_keep_texture_tints_it(c3d, poster):
    _textured(c3d, poster)
    ok, res = c3d("material car glossy red --keep-texture")
    assert ok, res
    msg = res[0]["message"]
    assert msg == "material car: glossy, texture poster tinted #e01b24, metal 0 rough 0.15" and "removed" not in msg
    sc = c3d.load()
    m = _mat(sc, "car")
    assert m.texture == "poster" and "poster" in sc.images and np.allclose(m.color, parse_color("red"), atol=1e-6)
    ok, res = c3d("material car glossy red keep-texture")         # the bare word sets it too
    assert ok and _mat(c3d.load(), "car").texture == "poster"


def test_material_look_alone_keeps_the_texture_and_glow_says_it_covers_it(c3d, poster):
    _textured(c3d, poster)
    ok, res = c3d("material car glossy; material car neon; material car unlit")
    assert ok, res
    assert res[0]["message"] == "material car: glossy, texture poster, metal 0 rough 0.15"
    assert res[1]["message"] == ("material car: neon, texture poster, metal 0 rough 0.3 glow 10 "
                                 "(it glows #ffffff all over the texture)")
    assert "glows" not in res[2]["message"]                    # unlit shows the picture as it is
    m = _mat(c3d.load(), "car")
    assert m.texture == "poster" and np.allclose(m.color[:3], 1.0)
    ok, res = c3d("material car red")                           # a colour alone (the look kept) replaces it
    assert ok and res[0]["message"].endswith("(no look given, kept the unlit look; texture removed; "
                                             "--keep-texture keeps it, tinted)"), res[0]["message"]


def test_gold_and_chrome_replace_a_texture_unless_kept(c3d, poster):
    _textured(c3d, poster, ("car", "b"))
    ok, res = c3d("material car gold; material b chrome --keep-texture")
    assert ok, res
    assert res[0]["message"] == ("material car: gold #ffe39d metal 1 rough 0.22 "
                                 "(texture removed; --keep-texture keeps it, tinted)")
    assert res[1]["message"] == "material b: chrome, texture poster tinted #e8e8e8, metal 1 rough 0.05"
    sc = c3d.load()
    assert _mat(sc, "car").texture is None and _mat(sc, "b").texture == "poster" and "poster" in sc.images


def test_material_and_color_on_several_count_the_textures(c3d, poster):
    _textured(c3d, poster, ("a", "b"))
    ok, res = c3d("add sphere c --at 6,0,0; material all glossy red")
    assert ok, res
    assert res[1]["message"] == ("material 3 objects: glossy #e01b24 metal 0 rough 0.15 "
                                 "(texture removed on 2; --keep-texture keeps them, tinted)")
    _textured(c3d, poster, ("d", "e"))
    ok, res = c3d("color all blue")
    assert ok and res[0]["message"] == ("color 5 objects: #1c71d8 (texture removed on 2; --keep-texture keeps them, "
                                        "tinted)")


def test_a_shared_textured_material_is_copied_first(c3d, poster):
    from chimera3d.geom import box
    from chimera3d.scene import Material
    sc = Scene()
    sc.images["wood"] = (poster.read_bytes(), "image/png")
    sc.materials["shared"] = Material("shared", color=(1.0, 1.0, 1.0, 1.0), texture="wood")
    sc.add(Obj("a", "mesh", box(), materials=["shared"]))
    sc.add(Obj("b", "mesh", box(), location=(2, 0, 0), materials=["shared"]))
    sc.save(c3d.scene_path)
    ok, res = c3d("material a glossy red")
    assert ok and "texture removed" in res[0]["message"], res
    sc = c3d.load()
    assert _mat(sc, "a").texture is None and _mat(sc, "b").texture == "wood" and "wood" in sc.images
    assert sc.objects["b"].materials == ["shared"]
    ok, res = c3d("texture b none")                              # the last user: the image stays (it came in a file)
    assert ok and res[0]["message"] == "texture b: took off wood; it shows its colour #ffffff now"
    sc = c3d.load()
    assert _mat(sc, "b").texture is None and "wood" in sc.images


def test_every_slot_loses_its_texture_with_one_note(c3d, poster):
    _two_slot_scene(c3d.scene_path)
    ok, res = c3d(f'texture car "{poster}"; material car glossy yellow')
    assert ok, res
    msg = res[1]["message"]
    assert msg.count("texture removed") == 1 and msg.endswith("on all 2 materials (texture removed; --keep-texture "
                                                              "keeps it, tinted)"), msg
    sc = c3d.load()
    assert all(sc.materials[n].texture is None for n in sc.objects["car"].materials) and not sc.images


def test_repainted_car_exports_one_plain_red_paint(c3d, poster, tmp_path):
    """The car-red job end to end: a textured model, repainted with what all five models typed, has no picture
    in its GLB and a red base colour."""
    from chimera3d.io.gltf import parse_glb
    _textured(c3d, poster)
    car, red = tmp_path / "car.glb", tmp_path / "car_red.glb"
    ok, res = c3d(f'export "{car}"')
    assert ok, res
    doc, _ = parse_glb(car.read_bytes(), str(car))
    assert doc.get("images") and doc.get("textures")              # (the file starts out textured)
    ok, res = c3d(f'new; import "{car}" car; info car')
    assert ok and "texture" in res[-1]["message"] and "textured matte" in res[-1]["message"], res[-1]
    ok, res = c3d(f'material car glossy red; info car; export "{red}"')
    assert ok and "texture removed" in res[0]["message"], res
    assert "texture" not in res[1]["message"] and "(#e01b24 glossy)" in res[1]["message"]
    doc, _ = parse_glb(red.read_bytes(), str(red))
    assert "images" not in doc and "textures" not in doc
    pbr = doc["materials"][0]["pbrMetallicRoughness"]
    assert "baseColorTexture" not in pbr and np.allclose(pbr["baseColorFactor"][:3], parse_color("red")[:3], atol=1e-4)
    assert abs(pbr["roughnessFactor"] - 0.15) < 1e-6 and pbr["metallicFactor"] == 0


def test_info_and_the_summary_say_when_a_texture_covers_the_colour(c3d, poster):
    """'info car' said 'mat asset(#e01b24 glossy)' while the car was still textured: no model could see it."""
    _textured(c3d, poster)
    ok, res = c3d("info; info car")
    assert ok, res
    assert "mat car_mat(textured matte)" in res[0]["message"]
    assert "  material car_mat: matte, texture poster 60x40, metal 0 rough 0.5" in res[1]["message"].splitlines()
    ok, res = c3d("material car glossy red --keep-texture; info; info car")
    assert ok, res
    assert "mat car_mat(textured glossy, tinted #e01b24)" in res[1]["message"]
    assert "material car_mat: glossy, texture poster 60x40 tinted #e01b24, metal 0 rough 0.15" in res[2]["message"]
    ok, res = c3d("material car glossy red; info; info car")
    assert ok, res
    assert "mat car_mat(#e01b24 glossy)" in res[1]["message"] and "textur" not in res[1]["message"] + res[2]["message"]
    assert "  material car_mat: glossy #e01b24 metal 0 rough 0.15" in res[2]["message"].splitlines()


def test_scene_material_words_read_no_dangling_texture():
    from chimera3d.scene import Material
    sc = Scene()
    m = Material("m", color=parse_color("red"), preset="glossy", texture="gone")     # a key naming no image
    assert sc.texture_of(m) is None and sc.texture_of(None) is None
    assert sc.look_words(m) == "#e01b24 glossy" and sc.material_text(m, size=True) == "glossy #e01b24"
    sc.images["gone"] = (b"not a picture", "image/png")
    assert sc.texture_of(m) == "gone" and sc.look_words(m) == "textured glossy, tinted #e01b24"
    assert sc.material_text(m, size=True) == "glossy, texture gone tinted #e01b24,"      # (size unreadable: left out)


def test_color_keep_texture_tints_it(c3d, poster):
    _textured(c3d, poster)
    ok, res = c3d("color car red --keep-texture")
    assert ok and res[0]["message"] == "color car: #e01b24 (material car_mat, texture kept: the colour tints it)", res
    sc = c3d.load()
    m = _mat(sc, "car")
    assert m.texture == "poster" and "poster" in sc.images and np.allclose(m.color, parse_color("red"), atol=1e-6)
    ok, res = c3d("color car blue")
    assert ok and res[0]["message"] == ("color car: #1c71d8 (material car_mat, texture removed; --keep-texture keeps "
                                        "it, tinted)"), res
    assert _mat(c3d.load(), "car").texture is None


def test_gradient_says_it_removed_a_texture(c3d, poster):
    _textured(c3d, poster)
    ok, res = c3d("gradient car red blue; gradient car red blue")
    assert ok, res
    assert res[0]["message"] == "gradient car: #e01b24 -> #1c71d8 along z, 24 verts (texture removed)"
    assert "texture" not in res[1]["message"]
    assert _mat(c3d.load(), "car").texture is None


def test_texture_none_takes_it_off(c3d, poster):
    _textured(c3d, poster, ("car", "b"))
    ok, res = c3d("color car orange --keep-texture; texture car none; texture car none; texture car off")
    assert ok, res
    assert res[1]["message"] == "texture car: took off poster; it shows its colour #ff7800 now"
    assert res[2]["message"] == res[3]["message"] == "texture car: it has no texture (nothing to take off)"
    sc = c3d.load()
    m = _mat(sc, "car")
    assert m.texture is None and np.allclose(m.color, parse_color("orange"), atol=1e-6)     # the colour stays
    assert "poster" in sc.images                               # (b still uses it)
    ok, res = c3d("add sphere s --at 6,0,0; texture all remove; texture all none")
    assert ok, res
    assert res[1]["message"] == "texture 3 meshes: took off 1 texture"
    assert res[2]["message"] == "texture 3 meshes: none of them has a texture (nothing to take off)"
    assert not c3d.load().images                               # nothing uses the picture any more
    from chimera3d import registry as R
    from chimera3d.cli import load_commands
    load_commands()
    assert "or none to take it off" in R.COMMANDS["texture"].help()


def test_help_says_what_keep_texture_does():
    from chimera3d import registry as R
    from chimera3d.cli import load_commands
    load_commands()
    assert "keep-texture: keep its image texture: the colour tints it instead" in R.COMMANDS["material"].help()
    assert "keep-texture: keep its image texture: the colour tints it (else it goes)" in R.COMMANDS["color"].help()
    assert R.COMMANDS["color"].usage().endswith("[--keep-texture]")


@pytest.mark.parametrize("line,says", [
    ("material car glossy red --no-texture", "a colour, gold or chrome takes the image texture off already"),
    ("material car glossy red --remove-textures", "a colour, gold or chrome takes the image texture off already"),
    ("mat car gold --notexture", "a colour, gold or chrome takes the image texture off already"),
    ("color car red --no-texture", "a colour takes the image texture off already: type the line without it"),
    ("colour car red --untextured", "a colour takes the image texture off already: type the line without it"),
])
def test_no_texture_typed_as_an_option_is_not_offered_keep_texture(c3d, line, says):
    """R5 review: '--no-texture' was answered 'did you mean --keep-texture?', the opposite of what it asked."""
    ok, res = c3d(f"add cube car; {line}")
    msg = res[-1]["message"]
    assert not ok and says in msg and "keep-texture" not in msg, msg


def test_a_near_miss_of_keep_texture_still_offers_it(c3d):
    ok, res = c3d("add cube car; material car glossy red --keep-textures")
    assert not ok and "did you mean --keep-texture?" in res[-1]["message"], res[-1]


def test_the_retry_line_for_a_wrong_name_keeps_keep_texture(c3d):
    """The 'like:' line after a wrong name is copied as given (agent runs cannot undo): it keeps --keep-texture."""
    ok, res = c3d("add cube crate; light point")
    assert ok, res
    for line, like in (("material car glossy red --keep-texture", "like: material crate glossy red --keep-texture"),
                       ("color car red --keep-texture", "like: color crate red --keep-texture"),
                       ("material car glossy red", "like: material crate glossy red"),
                       ("color car red", "like: color crate red")):
        ok, res = c3d(line)
        assert not ok and res[-1]["message"].endswith(like), res[-1]["message"]


def test_car_paint_reads_glossy_and_paint_only_qualifies_a_look(c3d):
    """R5 car-red: 'car-paint' was read as matte (rough 0.9) and 'glossy red paint' failed ("unexpected 'paint'")."""
    ok, res = c3d("add sphere ball; material ball car-paint red; material ball matte paint; "
                  "material ball glossy red paint")
    assert ok, res
    assert res[1]["message"] == "material ball: glossy #e01b24 metal 0 rough 0.15"      # a synonym: read silently
    assert "read 'matte paint' as matte" in res[2]["message"] and "read 'glossy paint' as glossy" in res[3]["message"]


def test_car_paint_typed_apart_is_glossy_never_glass(c3d):
    """Review E3: 'material car car paint red' made a see-through glass car: 'car' read as near 'clear' (glass), then
    'paint' qualified it. 'car paint' typed apart is glossy, as car-paint is."""
    ok, res = c3d("add cube car 1.8,4.2,1.4; add sphere ball; material car car paint red; material ball red car paint; "
                  "material ball car paint")
    assert ok, res
    for r in res[2:]:
        assert r["message"].startswith(f"material {r['data']['objects'][0]}: glossy ") and "alpha" not in r["message"], r
    assert "#e01b24" in res[2]["message"] and "#e01b24" in res[3]["message"]
    ok, res = c3d("material ball cr paint")                        # (a near word with paint: an error, not a look)
    assert not ok and "bad color 'paint'" in res[-1]["message"]


@pytest.mark.parametrize("line", ["material car glossy red --texture none", "material car glossy red --texture=none",
                                  "material car glossy red --textures none", "material car glossy red --texture keep",
                                  "material car glossy red --texture on", "color car red --texture off",
                                  "color car red --image none", "color car red --tex keep",
                                  "material car matte --texture none"])
def test_a_bare_texture_option_is_answered_both_ways(c3d, line):
    """Final review C6: '--texture none' got 'did you mean --keep-texture?', the opposite of what it asked. The hint
    never sees the value ('--texture keep' is the other spelling), so it says both ways. Re-review W7: on material it
    also says a look alone keeps the texture and how to take it off ('material car matte' retyped kept it)."""
    ok, res = c3d(f"add cube car; {line}")
    msg = res[-1]["message"]
    assert not ok and "takes the image texture off already: type the line without it" in msg, msg
    assert "to keep it under the colour, tinted: --keep-texture" in msg and "did you mean" not in msg, msg
    if line.startswith("material"):
        assert "a look alone keeps it: texture <obj> none takes it off" in msg, msg


def _two_slot_textured(path, poster):
    """A car whose first slot (glass) is plain and whose second (body) shows a picture."""
    from chimera3d.geom import box
    from chimera3d.scene import Material
    sc = Scene()
    m = box(2, 1, 1)
    fm = np.zeros(m.n_faces, np.int32)
    fm[:4] = 1
    m.face_materials = fm
    m.uvs = np.zeros((m.n_verts, 2), np.float32)
    sc.images["paint"] = (poster.read_bytes(), "image/png")
    sc.materials["glass"] = Material("glass", color=parse_color("#88aaff"))
    sc.materials["body"] = Material("body", color=(1.0, 1.0, 1.0, 1.0), texture="paint")
    sc.add(Obj("car", "mesh", m, materials=["glass", "body"]))
    sc.save(path)


def test_a_texture_kept_on_a_slot_the_answer_does_not_describe_is_said(c3d, poster):
    """Final review C10: on a car with a plain first slot and a textured body, 'material car glossy red --keep-texture'
    answered only the glass ('glossy #e01b24 ... on all 2 materials') and the scene line said 'mat glass(#e01b24
    glossy)': nothing said the body was still textured."""
    _two_slot_textured(c3d.scene_path, poster)
    ok, res = c3d("info; material car glossy red --keep-texture; info; material car glossy; material car glossy red; "
                  "info")
    assert ok, res
    assert "mat glass(#88aaff matte), body textured" in res[0]["message"]
    assert res[1]["message"] == ("material car: glossy #e01b24 metal 0 rough 0.15 on all 2 materials "
                                 "(texture kept on body: the colour tints it)")
    assert "mat glass(#e01b24 glossy), body textured" in res[2]["message"]
    assert res[3]["message"].endswith("on all 2 materials (texture kept on body)")         # (a look alone keeps it)
    assert res[4]["message"].endswith("(texture removed; --keep-texture keeps it, tinted)")
    assert "textured" not in res[5]["message"] and "mat glass(#e01b24 glossy)" in res[5]["message"]


def test_textures_kept_on_several_objects_are_counted(c3d, poster):
    _textured(c3d, poster, ("a", "b"))
    ok, res = c3d("add sphere c --at 6,0,0; material all glossy blue --keep-texture; material a glossy")
    assert ok, res
    assert res[1]["message"].endswith("(texture kept on 2: the colour tints them)"), res[1]["message"]
    assert res[2]["message"] == "material a: glossy, texture poster tinted #1c71d8, metal 0 rough 0.15"    # (one slot)


# ---------------------------------------------------------------- R6 real runs: a light or camera inside a part (CR2)

STAGE = "add plane floor 4; add sphere product 0.6 --onto floor"


def _inside(sc, o):
    from chimera3d.ops.light import box_around
    return box_around(sc, sc.world_matrix(sc.objects[o])[:3, 3])


def test_cr2_a_light_or_camera_inside_a_part_says_so_with_a_line_that_runs(c3d):
    """hydra:1.0 on the stage: 'light spot main ... --at 0,0,0' lit the 0.6 m sphere (z 0..0.6) from inside and
    'camera --at 0,0,0.3 --aim product' sat in it ('0.03 m away'); both answers said nothing of it. Each now says it
    is inside, with the line that puts it outside (a light 2 m over the part's top, aimed at it), which runs."""
    ok, res = c3d(STAGE + "; light spot main --power 1000 --color orange --at 0,0,0")
    msg = res[-1]["message"]
    assert ok and msg.endswith(". main is inside product (z 0..0.6): it lights it from inside. above it: light spot "
                               "main --at 0,0,2.6 --aim product"), msg
    ok, res = c3d("light spot main --at 0,0,2.6 --aim product")
    sc = c3d.load()
    assert ok and "inside" not in res[-1]["message"] and _inside(sc, "main") is None
    assert np.allclose(_aim_dir(sc.objects["main"]), [0, 0, -1], atol=1e-6)        # (aimed down at it)
    ok, res = c3d("light spot main --at 0,0,0.1")                                   # (re-placed inside: said too)
    assert ok and "main is inside product" in res[-1]["message"]
    ok, res = c3d("camera --at 0,0,0.3 --aim product")
    msg = res[-1]["message"]
    assert ok and "Camera is inside product (z 0..0.6). to frame it from outside: camera --at " in msg, msg
    line = msg.rsplit("to frame it from outside: ", 1)[1]
    ok, res = c3d(line)
    assert ok and "inside" not in res[-1]["message"] and _inside(c3d.load(), "Camera") is None, res[-1]["message"]


def test_cr2_no_inside_note_outside_every_box_or_over_a_flat_part(c3d):
    """Never for a point outside every box (beside the sphere at its middle height, as qwen3.5:2b put its light), nor
    for a flat part: the floor plane's box has no thickness."""
    ok, res = c3d(STAGE + "; light spot warm --color orange --at 0,1.5,0.3; light point lamp --at 1,1,0; "
                  "camera --at 0,-4,0.3 --aim product; light point low --at 1.5,1.5,0")
    assert ok and not any("inside" in r["message"] for r in res), [r["message"] for r in res]


def test_cr2_a_moved_light_or_camera_keeps_looking_at_what_it_was_aimed_at(c3d):
    """'move main --to 0,0,2.6' moved a spot that pointed up at the sphere from below and kept its turn, so it pointed
    up and away. A move keeps a light or camera aimed at what it was aimed at, and says so; one turned away from its
    aim since keeps its turn and says which way it points."""
    ok, res = c3d(STAGE + "; light spot main --at 0,0,0 --aim product; move main --to 0,0,2.6")
    msg = res[-1]["message"]
    sc = c3d.load()
    assert ok and msg == ("move main: at 0,0,2.6 (moved 0,0,2.6), still aimed at 'product' (0,0,0.3), 627W for its "
                          "new distance"), msg              # (CN1: light's own power, for there)
    assert np.allclose(_aim_dir(sc.objects["main"]), [0, 0, -1], atol=1e-6)
    ok, res = c3d("camera --at 0,-4,0.3 --aim product; move camera 0,0,1")
    sc = c3d.load()
    cam = sc.objects["Camera"]
    look = sc.world_matrix(cam)[:3, :3] @ np.array([0.0, 0.0, -1.0])
    to = np.array([0.0, 0.0, 0.27]) - sc.world_matrix(cam)[:3, 3]
    assert ok and "still aimed at 'product'" in res[-1]["message"], res[-1]["message"]
    assert np.dot(look, to) / np.linalg.norm(to) > 0.9999
    ok, res = c3d("rotate main x 30; move main 1,0,0")
    assert ok and res[-1]["message"] == "move main: at 1,0,2.6 (moved 1,0,0), its turn kept: it points down", \
        res[-1]["message"]
    ok, res = c3d("move main --to 0,0,0.3")                                       # (into the sphere: said)
    assert ok and "main is inside product" in res[-1]["message"]


# ---------------------------------------------------------------- R6 review: the inside notes' lines (F4)

def test_cr2_f4_the_inside_lines_give_a_light_its_power_there_and_keep_the_render_camera(c3d):
    """The light line ('light spot key --at 0,0,2.6 --aim product') kept the power the light got 0.2 m from its
    target (4.7 W): 2.3 m away it lit the part about 130x dimmer than a light added there (627 W). A light that has
    the power light gave it on its own gets the power for there when the line re-places it (CN1: the light command
    does it, so the line needs no --power); a power typed stays. The camera line for a camera added with
    --keep-active made it the render camera: it keeps the render camera now."""
    ok, res = c3d(STAGE + "; light spot key --at 0,0,0.1")
    msg = res[-1]["message"]
    assert ok and msg.endswith("above it: light spot key --at 0,0,2.6 --aim product"), msg
    ok, res = c3d(msg.rsplit("above it: ", 1)[1] + "; light spot fresh --at 0,0,2.6 --aim product")
    sc = c3d.load()
    assert ok and sc.objects["key"].data.power == sc.objects["fresh"].data.power == 627, res[-1]["message"]
    assert _inside(sc, "key") is None
    ok, res = c3d("light spot main --power 1000 --at 0,0,0")                 # (a power typed: the line keeps it)
    assert ok and res[-1]["message"].endswith("above it: light spot main --at 0,0,2.6 --aim product"), res[-1]
    ok, res = c3d("camera --at 0,-4,1 --aim product; camera cam2 --at 0,0,0.3 --keep-active")
    msg = res[-1]["message"]
    line = msg.rsplit("to frame it from outside: ", 1)[1]
    assert ok and line.startswith("camera cam2 --at ") and line.endswith(" --aim product --keep-active"), msg
    ok, res = c3d(line)
    sc = c3d.load()
    assert ok and sc.active_camera == "Camera" and _inside(sc, "cam2") is None, res[-1]["message"]
    ok, res = c3d("camera --at 0,0,0.3 --aim product")                       # (the render camera: no name, no flag)
    line = res[-1]["message"].rsplit("to frame it from outside: ", 1)[1]
    assert ok and line.startswith("camera --at ") and line.endswith(" --aim product"), line


# ---------------------------------------------------------------- R6 review: every move keeps the aim (F9)

def test_cr2_f9_a_light_moved_in_place_or_onto_a_part_is_turned_and_saved(c3d):
    """A move by nothing after the light's target moved said "still aimed at 'product' (1,0,0.3)" but saved nothing
    (changed was False): the stored light pointed at the old spot. 'move key --onto product' kept its old turn and
    said nothing of where it points. Both turn it to its target, say so, and are saved."""
    ok, res = c3d(STAGE + "; light spot key --at 0,-3,3 --aim product; move product 1,0,0; move key --to 0,-3,3")
    msg = res[-1]["message"]
    assert ok and msg == ("move key: at 0,-3,3 (moved 0,0,0), still aimed at 'product' (1,0,0.3), 2050W for its new "
                          "distance"), msg              # (CN1: farther from its target now: light's own power for there)
    d = np.array([1, 0, 0.3]) - np.array([0, -3, 3])
    assert np.dot(_aim_dir(c3d.load().objects["key"]), d / np.linalg.norm(d)) > 0.9999
    ok, res = c3d("move key --onto product")
    msg = res[-1]["message"]
    assert ok and msg.startswith("move key: on top of product, centred (") and \
        ", still aimed at 'product' (1,0,0.3), 10.7W for its new distance. key is inside product (z 0..0.6)" in msg, msg
    sc = c3d.load()
    assert np.allclose(sc.world_matrix(sc.objects["key"])[:3, 3], [1, 0, 0.6], atol=1e-6)
    assert np.allclose(_aim_dir(sc.objects["key"]), [0, 0, -1], atol=1e-6)          # (down, at the product)
    ok, res = c3d("camera --at 0,-4,0.3 --aim product; move Camera --onto floor")
    msg = res[-1]["message"]
    assert ok and msg.endswith("center 0,0,0), still aimed at 'product' (1,0,0.27)"), msg
    ok, res = c3d("move product -1,0,0; move Camera --onto floor")            # (on the floor in the product's box)
    msg = res[-1]["message"]
    assert ok and ", still aimed at 'product' (0,0,0.27). Camera is inside product (z 0..0.6)" in msg, msg


# ---------------------------------------------------------------- R6: a re-placed light gets the power for there (CN1)

def _power(sc, name):
    return float(sc.objects[name].data.power)


@pytest.mark.parametrize("line,want,words", [
    ("light spot key --at 0,0,2.6 --aim product", 627.0, "light 'key': at 0,0,2.6, aimed at 'product' (0,0,0.3), "
                                                         "627W for its new distance"),
    ("move key 0,0,2.5", 627.0, "move key: at 0,0,2.6 (moved 0,0,2.5), still aimed at 0,0,0.3, 627W for its new "
                                "distance"),
    ("move key --to 0,0,2.6", 627.0, "move key: at 0,0,2.6 (moved 0,0,2.5), still aimed at 0,0,0.3, 627W for its new "
                                     "distance"),
    ("move key --onto product", 10.7, ", still aimed at 0,0,0.3, 10.7W for its new distance. key is inside product"),
])
def test_cn1_a_light_whose_power_light_picked_gets_the_power_for_where_it_is_put(c3d, line, want, words):
    """'light spot key --at 0,0,0.1' picks 4.7 W for 0.2 m from its target; the agent's line for a light that is not
    above the part ('light spot key --at 0,0,2.6 --aim product') kept that 4.7 W 2.3 m away, about 130x dimmer than a
    light added there (627 W). Re-placed (light --at, move, move --to, move --onto), a light whose power light picked
    on its own gets the power for its new distance, and the answer says so."""
    ok, res = c3d(STAGE + "; light spot key --at 0,0,0.1; light spot fresh --at 0,0,2.6 --aim product")
    assert ok and abs(_power(c3d.load(), "key") - 4.74) < 1e-9 and _power(c3d.load(), "fresh") == 627.0
    ok, res = c3d(line)
    msg = res[-1]["message"]
    assert ok and words in msg, msg
    assert _power(c3d.load(), "key") == want, msg


def test_cn1_a_power_typed_stays_and_light_s_own_share_is_kept(c3d):
    """A power that was typed (--power 5, or 50%) is kept wherever the light goes, with no words for it; an
    auto-placed fill (half the power of a key) keeps its half; a sun has no distance; a light turned away from its
    target since keeps its turn and its power; a rig's lights (lights) keep theirs."""
    from chimera3d.ops.light import auto_power
    ok, res = c3d(STAGE + "; light spot key --at 0,0,0.1 --power 5; light spot key --at 0,0,2.6 --aim product; "
                  "move key 1,0,0")
    assert ok and _power(c3d.load(), "key") == 5.0 and not any("new distance" in r["message"] for r in res), res
    ok, res = c3d("light spot half --at 0,0,0.1 --power 50%; move half 0,0,2")
    assert ok and "new distance" not in res[-1]["message"] and _power(c3d.load(), "half") == 2.37, res[-1]
    ok, res = c3d("light point fill; move fill 0,0,1")
    sc = c3d.load()
    o = sc.objects["fill"]
    d = float(np.linalg.norm(sc.world_matrix(o)[:3, 3] - np.asarray(o.meta["aim_at"])))
    assert ok and _power(sc, "fill") == auto_power("point", d, 0.5) and "W for its new distance" in res[-1]["message"]
    ok, res = c3d("light sun sunny --at 0,0,5 --aim product; move sunny 0,0,3")
    assert ok and _power(c3d.load(), "sunny") == 3.0 and "new distance" not in res[-1]["message"]
    ok, res = c3d("light spot turned --at 0,-3,3 --aim product; rotate turned x 30; move turned 1,0,0")
    assert ok and _power(c3d.load(), "turned") == 1930.0 and res[-1]["message"].endswith("its turn kept: it points "
                                                                                          "toward y"), res[-1]
    ok, res = c3d("lights studio; move key 0,0,1")
    before = _power(c3d.load(), "key")
    ok, res = c3d("move key 0,0,1")
    assert ok and _power(c3d.load(), "key") == before and "new distance" not in res[-1]["message"]


def test_cn1_lights_moved_together_and_a_light_re_aimed_get_the_power_for_there(c3d):
    """Several things moved at once say which lights got a power for there; a light aimed at another target (its
    distance to what it lights changed) gets the power for that distance, so it stays light's own for a later move."""
    from chimera3d.ops.light import auto_power
    ok, res = c3d(STAGE + "; light spot key --at 0,-3,3 --aim product; light area key2 --at 3,0,3 --aim product; "
                  "move key,key2 0,0,1")
    assert ok and res[-1]["message"].endswith("; key 2690W for its new distance; key2 1010W for its new distance"), \
        res[-1]["message"]
    ok, res = c3d("light spot top --at 0,0,3 --aim product; light spot top --aim floor")
    assert ok and res[-1]["message"] == "light 'top': aimed at 'floor' (0,0,0), 1070W for its new distance", res[-1]
    ok, res = c3d("move top 0,0,1")
    assert ok and _power(c3d.load(), "top") == auto_power("spot", 4.0), res[-1]["message"]


def test_cn1_the_inside_line_runs_as_written_and_gives_the_light_a_new_one_gets_there(c3d):
    """The inside note's line no longer needs '--power N': light re-places a light it powered with the power for
    there, so the line as written gives the same light as one added at that spot."""
    ok, res = c3d(STAGE + "; light spot key --at 0,0,0.1")
    msg = res[-1]["message"]
    line = msg.rsplit("above it: ", 1)[1]
    assert ok and line == "light spot key --at 0,0,2.6 --aim product" and "--power" not in msg, msg
    ok, res = c3d(line + "; light spot fresh --at 0,0,2.6 --aim product")
    sc = c3d.load()
    assert ok and _power(sc, "key") == _power(sc, "fresh") == 627.0
    assert np.allclose(sc.objects["key"].location, sc.objects["fresh"].location)
    assert np.allclose(_aim_dir(sc.objects["key"]), _aim_dir(sc.objects["fresh"]), atol=1e-9)


# ---------------------------------------------------------------- R6: info leaves bookkeeping out of meta (CN2)

def test_cn2_info_names_no_bookkeeping_meta_keys(c3d):
    """info showed 'meta: aim, aim_at' for a light and a new 'meta: aim, aim_at' line for a camera the camera command
    aimed: keys commands keep for themselves (where a light or camera was last aimed, what the camera command aimed a
    camera at). info reads as before: a light's 'meta: aim' (and its role), no meta line for a camera; every other key
    stays ('front', 'shape')."""
    ok, res = c3d(STAGE + "; light spot key --at 0,0,3 --aim product; light point fill; "
                  "camera --at 0,-4,1 --aim product; camera cam2 --at 3,0,1; face product x; "
                  "info key; info fill; info Camera; info cam2; info product")
    assert ok, res[-1]["message"]
    sc = c3d.load()
    assert "aim_at" in sc.objects["key"].meta and "aim_at" in sc.objects["Camera"].meta    # (still kept)
    key, fill, cam, cam2, product = (r["message"].splitlines() for r in res[-5:])
    assert key[-1] == "  meta: aim" and fill[-1] == "  meta: aim, role", (key, fill)
    assert not any("meta" in ln for ln in cam + cam2), (cam, cam2)
    assert product[-1] == "  meta: front, shape", product

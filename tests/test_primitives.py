"""Primitives: geom generators (closed, outward, sized, uv'd) and the 'add' command."""
import math
import time

import numpy as np
import pytest

from chimera3d import geom
from chimera3d.ops.primitives import build_shape
from chimera3d.scene import parse_color

CLOSED = ["cube", "sphere", "ico", "cylinder", "cone", "torus", "capsule", "pyramid", "tube"]
FLAT = ["plane", "grid", "disc"]
CONVEX = ["cube", "sphere", "ico", "cylinder", "cone", "capsule", "pyramid"]


def _mesh(shape, **kw):
    m, _notes = build_shape(shape, **kw)
    return m


def _face_areas(m):
    p = m.positions.astype(np.float64)
    f = m.faces
    return 0.5 * np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1)


@pytest.mark.parametrize("shape", CLOSED)
def test_closed_and_outward(shape):
    m = _mesh(shape)
    assert m.n_faces > 0
    assert geom.open_edges(m) == 0, f"{shape} has open or flipped edges"
    assert geom.signed_volume(m) > 0, f"{shape} faces point inward"
    # stored vertex normals agree with the winding
    fn = m.face_normals()
    vn = m.normals[m.faces].mean(axis=1)
    ok = _face_areas(m) > 1e-12
    assert (np.einsum("ij,ij->i", fn[ok], vn[ok]) > 0).all()
    assert (_face_areas(m) > 1e-12).all(), "no degenerate triangles in primitives"


@pytest.mark.parametrize("shape", CONVEX)
def test_convex_faces_point_away_from_centre(shape):
    m = _mesh(shape)
    p = m.positions.astype(np.float64)
    cen = p[m.faces].mean(axis=1)
    assert (np.einsum("ij,ij->i", m.face_normals(), cen) > 0).all()


@pytest.mark.parametrize("shape", FLAT)
def test_flat_shapes_face_up(shape):
    m = _mesh(shape)
    fn = m.face_normals()
    assert np.allclose(fn, [0, 0, 1], atol=1e-6)
    assert geom.open_edges(m) > 0                  # a sheet has a border
    lo, hi = geom.mesh_bounds(m)
    assert hi[2] - lo[2] == 0


def test_volumes_close_to_analytic():
    cases = {
        "cube": (geom.box(1, 1, 1), 1.0),
        "sphere": (geom.uv_sphere(0.5, 64, 32), 4 / 3 * math.pi * 0.125),
        "ico": (geom.icosphere(0.5, 4), 4 / 3 * math.pi * 0.125),
        "cylinder": (geom.cylinder(0.5, 1, 64), math.pi * 0.25),
        "cone": (geom.cone(0.5, 1, 64), math.pi * 0.25 / 3),
        "torus": (geom.torus(0.4, 0.1, 96, 32), 2 * math.pi ** 2 * 0.4 * 0.01),
        "tube": (geom.tube(0.5, 0.4, 1, 64), math.pi * (0.25 - 0.16)),
        "pyramid": (geom.pyramid(1, 1, 4), 1 / 3),
        "capsule": (geom.capsule(0.25, 1, 64, 16), math.pi * 0.0625 * 0.5 + 4 / 3 * math.pi * 0.25 ** 3),
    }
    for name, (m, want) in cases.items():
        got = geom.signed_volume(m)
        assert abs(got - want) / want < 0.02, f"{name}: volume {got} vs {want}"


@pytest.mark.parametrize("shape", CLOSED + FLAT)
def test_centred_uvs_normals(shape):
    m = _mesh(shape)
    lo, hi = geom.mesh_bounds(m)
    assert np.allclose((lo + hi) / 2, 0, atol=1e-6), "centred at origin"
    assert m.uvs is not None and len(m.uvs) == m.n_verts
    assert np.isfinite(m.uvs).all()
    top = 1.11 if shape == "ico" else 1.0         # spherical seam column may pass 1 a little
    assert m.uvs.min() >= -0.05 and m.uvs.max() <= top + 1e-6
    assert np.allclose(np.linalg.norm(m.normals, axis=1), 1, atol=1e-5)
    assert m.faces.dtype == np.int32 and m.faces.min() >= 0 and m.faces.max() < m.n_verts


def test_default_sizes():
    exp = {"cube": (1, 1, 1), "sphere": (1, 1, 1), "ico": (1, 1, 1), "cylinder": (1, 1, 1), "cone": (1, 1, 1),
           "torus": (1, 1, 0.2), "capsule": (0.5, 0.5, 1), "pyramid": (1, 1, 1), "tube": (1, 1, 1),
           "plane": (1, 1, 0), "grid": (1, 1, 0), "disc": (1, 1, 0)}
    for shape, want in exp.items():
        lo, hi = geom.mesh_bounds(_mesh(shape))
        assert np.allclose(hi - lo, want, atol=0.011), f"{shape}: {hi - lo}"


@pytest.mark.parametrize("shape", CLOSED + FLAT)
def test_add_stands_on_floor_at(c3d, shape):
    ok, res = c3d(f"add {shape} thing --at 1,2,0")
    assert ok, res
    msg = res[-1]["message"]
    assert msg.startswith(f"added {shape} 'thing'") and "bottom at z=0" in msg
    sc = c3d.load()
    lo, hi = sc.bounds(sc.objects["thing"])
    assert abs(lo[2]) < 1e-5
    assert np.allclose(((lo + hi) / 2)[:2], [1, 2], atol=1e-5)


def test_add_message_exact(c3d):
    ok, res = c3d("add cube")
    assert ok and res[0]["message"] == "added cube 'cube' 1x1x1m, bottom at z=0"
    ok, res = c3d("add cube --at 0,0,1")
    assert ok and "bottom at z=1" in res[0]["message"]
    lo, _hi = c3d.load().bounds("cube2")
    assert abs(lo[2] - 1) < 1e-6


def test_size_options(c3d):
    ok, res = c3d("add box crate --size 2x1x0.5; add cylinder col --radius 0.25 --height 2; "
                  "add sphere egg --height 1.5; add torus ring --radius 1 --thickness 0.2; "
                  "add pyramid tri --segments 3; add grid g --segments 4; add tube pipe --thickness 0.05; "
                  "add cylinder c2 --size 0.5,2")
    assert ok, res
    sc = c3d.load()

    def dims(n):
        lo, hi = sc.bounds(n)
        return hi - lo
    assert np.allclose(dims("crate"), [2, 1, 0.5], atol=1e-5)
    assert np.allclose(dims("col"), [0.5, 0.5, 2], atol=1e-5)
    assert np.allclose(dims("egg"), [1, 1, 1.5], atol=1e-5)
    assert np.allclose(dims("ring"), [2.2, 2.2, 0.2], atol=1e-4)
    assert sc.objects["tri"].data.n_faces == 4
    assert sc.objects["g"].data.n_faces == 32
    assert np.allclose(dims("c2"), [0.5, 0.5, 2], atol=1e-5)
    # tube wall: inner radius 0.45
    p = sc.objects["pipe"].data.positions
    r = np.hypot(p[:, 0], p[:, 1])
    assert abs(r.min() - 0.45) < 1e-4 and abs(r.max() - 0.5) < 1e-4


def test_color_option(c3d):
    ok, res = c3d("add sphere ball --color red")
    assert ok, res
    sc = c3d.load()
    o = sc.objects["ball"]
    m = sc.materials[o.materials[0]]
    assert np.allclose(m.color, parse_color("red"), atol=1e-6)
    assert m.use_vertex_colors is False
    assert not m.name.startswith(("MX_", "L_", "CAM_", "FX_"))


def test_names_and_near_misses(c3d):
    ok, res = c3d("add cube MX_box; add sphre; add box; add cube 2; add ring")
    assert ok, res
    sc = c3d.load()
    assert "box" in sc.objects and not any(n.startswith("MX_") for n in sc.objects)
    assert "sphere" in sc.objects
    assert "read 'sphre' as sphere" in res[1]["message"]
    assert "cube" in sc.objects and "cube2" in sc.objects
    lo, hi = sc.bounds("cube2")
    assert np.allclose(hi - lo, 2)
    assert "torus" in sc.objects
    ok, res = c3d("add banana")
    assert not ok and "Shapes:" in res[-1]["message"]
    ok, res = c3d("add text")
    assert not ok and "text HELLO" in res[-1]["message"]


def test_clamps_and_bad_input(c3d):
    ok, res = c3d("add cube tiny --size 0; add sphere s --segments 1; add sphere big --segments 5000")
    assert ok, res
    assert "0.001m minimum" in res[0]["message"]
    sc = c3d.load()
    assert sc.objects["s"].data.n_faces > 0
    assert "segments clamped to 256" in res[2]["message"]
    ok, res = c3d("add cube --size nan")
    assert not ok and res[-1]["message"].startswith("error:") and "internal" not in res[-1]["message"]
    ok, res = c3d("add cube --at 1,2")
    assert not ok and "internal" not in res[-1]["message"]


def test_capsule_height_below_diameter_is_sphere():
    m, notes = build_shape("capsule", 1.0, radius=0.5, height=0.5)
    assert notes and geom.open_edges(m) == 0
    lo, hi = geom.mesh_bounds(m)
    assert np.allclose(hi - lo, 1.0, atol=1e-6)


def test_scale_mesh_keeps_outward():
    m = geom.uv_sphere(0.5, 16, 8)
    geom.scale_mesh(m, (2.0, -1.0, 0.5))           # mirrored: winding must be flipped back
    assert geom.signed_volume(m) > 0
    assert geom.open_edges(m) == 0


def test_icosphere_levels_and_speed():
    for lv in range(0, 5):
        m = geom.icosphere(0.5, lv)
        assert m.n_faces == 20 * 4 ** lv
        assert geom.open_edges(m) == 0
    t0 = time.time()
    m = geom.icosphere(0.5, 6)
    big = geom.uv_sphere(0.5, 256, 128)
    assert time.time() - t0 < 3.0
    assert m.n_faces == 81920 and big.n_faces > 60000


def test_weld_and_open_edges_on_empty():
    from chimera3d.scene import Mesh
    e = Mesh(positions=np.zeros((0, 3)), faces=np.zeros((0, 3)))
    assert geom.open_edges(e) == 0 and geom.signed_volume(e) == 0.0
    assert geom.mesh_bounds(e) is None
    assert len(geom.weld_ids(np.zeros((0, 3)))) == 0


# ---------------------------------------------------------------- review regressions

def test_torus_thick_ring_keeps_its_size(c3d):
    """A tube thicker than the hole used to collapse the ring to 0.0004 m (major radius 1e-4)."""
    ok, res = c3d("add torus fat --size 2 --thickness 3; add torus t2 --size 2 --thickness 1; "
                  "add torus t3 --radius 1 --thickness 5")
    assert ok, res
    sc = c3d.load()
    for n in ("fat", "t2"):
        lo, hi = sc.bounds(n)
        assert np.allclose((hi - lo)[:2], 2.0, atol=1e-4), (n, hi - lo)
        assert geom.open_edges(sc.objects[n].data) == 0 and geom.signed_volume(sc.objects[n].data) > 0
    assert "thickness reduced to 0.99m" in res[0]["message"]
    lo, hi = sc.bounds("t3")                       # ring radius 1, tube cut to 0.98 of it
    assert np.allclose((hi - lo)[:2], 3.96, atol=1e-3)
    m, notes = build_shape("torus", 2.0, thickness=0.2)
    assert not notes                               # a normal ring says nothing


def test_auto_and_percent_options(c3d):
    """The usage shows '--radius auto' etc.; typing that must work (it was 'not a number')."""
    ok, res = c3d("add cylinder c --radius auto --height auto --segments auto --thickness auto; "
                  "add cylinder d --height 50%; add cone k --radius 0; add cube q --size 2 --radius nan; "
                  "add sphere s2 --segments 2.6")
    assert ok, res
    sc = c3d.load()
    lo, hi = sc.bounds("d")
    assert abs((hi - lo)[2] - 0.5) < 1e-6
    assert "--radius 0 is not a size, used auto" in res[2]["message"]
    assert "--radius was not a number, used auto" in res[3]["message"]
    ok, res = c3d("add cube --radius big")
    assert not ok and "not a number" in res[-1]["message"] and "auto" in res[-1]["message"]


def test_positional_size_and_word_order(c3d):
    ok, res = c3d("add sphere ball 2; add cube 2 box; add red cube; add cube crate gold; add cube 2 3; "
                  "add cube x1; add cube 0.5 cyan")
    assert ok, res
    sc = c3d.load()

    def dims(n):
        lo, hi = sc.bounds(n)
        return hi - lo
    assert np.allclose(dims("ball"), 2) and np.allclose(dims("box"), 2)
    red = sc.objects["cube"]
    assert np.allclose(sc.materials[red.materials[0]].color, parse_color("red"))
    assert np.allclose(sc.materials[sc.objects["crate"].materials[0]].color, parse_color("gold"))
    assert np.allclose(dims("cube2"), [2, 2, 3])            # 'add cube 2 3': 2 wide, 3 tall
    assert "x1" in sc.objects                               # a name that only looks like a size
    c3 = sc.objects["cube3"]
    assert np.allclose(dims("cube3"), 0.5) and np.allclose(sc.materials[c3.materials[0]].color, parse_color("cyan"))
    ok, res = c3d("add cube --size large")
    assert not ok and "not a number" in res[-1]["message"]
    ok, res = c3d("add cube big huge")
    assert not ok and "example: add cube" in res[-1]["message"]


def test_reserved_word_and_thin_wall_notes(c3d):
    ok, res = c3d("add sphere all; add tube pipe --thickness 0.0001")
    assert ok, res
    sc = c3d.load()
    assert "all" not in sc.objects and "sphere" in sc.objects
    assert "means every object" in res[0]["message"]
    assert "wall raised to 0.01m" in res[1]["message"]


def test_clamped_counts_are_announced(c3d):
    ok, res = c3d("add grid --segments 100000; add pyramid --segments 2; add ico --segments 64; add ico i2 --segments 3")
    assert ok, res
    assert "cuts clamped to 512" in res[0]["message"]
    assert "sides clamped to 3" in res[1]["message"]
    assert "read --segments 64 as ico detail 4 of 0-6" in res[2]["message"]
    assert "ico detail" not in res[3]["message"] and "1,280 tris" in res[3]["message"]


# ---------------------------------------------------------------- phase 3 fixes

def test_k23_sizes_take_length_units(c3d):
    """'5mm' made a 5 m cube and '25cm' was an error or a name (float(s.rstrip('m'))): registry.number now."""
    ok, res = c3d("add cube tiny 5mm; add cube mid --size 25cm; add cube 25cm; add cylinder col --radius 25cm "
                  "--height 50mm; add cube crate --size 2mx1mx50cm; add tube pipe --thickness 5cm; "
                  "add cube box 50 cm; add cube big 2 metres; add sphere ball --radius 10 centimeters")
    assert ok, res
    sc = c3d.load()

    def dims(n):
        lo, hi = sc.bounds(n)
        return hi - lo
    assert np.allclose(dims("tiny"), 0.005) and np.allclose(dims("mid"), 0.25)
    assert "25cm" not in sc.objects and np.allclose(dims("cube"), 0.25)       # a size, not a name
    assert np.allclose(dims("col"), [0.5, 0.5, 0.05], atol=1e-6)
    assert np.allclose(dims("crate"), [2, 1, 0.5], atol=1e-6)
    p = sc.objects["pipe"].data.positions
    assert abs(np.hypot(p[:, 0], p[:, 1]).min() - 0.45) < 1e-4                # a 5 cm wall
    assert np.allclose(dims("box"), 0.5) and "cm" not in sc.objects           # 'add cube box 50 cm'
    assert np.allclose(dims("big"), 2) and "metres" not in sc.objects
    assert np.allclose(dims("ball"), 0.2, atol=1e-6)
    ok, res = c3d("add cube 50 cm; add cube 2 m")         # the number in the name slot, the unit after it
    assert ok and res[0]["message"].startswith("added cube 'cube2' 0.5x0.5x0.5m"), res
    assert res[1]["message"].startswith("added cube 'cube3' 2x2x2m")


def test_k23_other_units_are_not_sizes_and_errors_keep_their_wording(c3d):
    ok, res = c3d("add cube 2s; add cube 90deg")
    assert ok, res
    sc = c3d.load()
    assert "2s" in sc.objects and "90deg" in sc.objects                      # names, as before
    ok, res = c3d("add cube --size 2s")
    assert not ok and res[-1]["message"] == "error: size: '2s' is not a number. Use 2, 25cm or x,y,z like 2,1,0.5"
    ok, res = c3d("add sphere --radius 3fps")
    assert not ok and "--radius: '3fps' is not a number" in res[-1]["message"] and "auto" in res[-1]["message"]


def test_bare_hex_colours_in_the_name_and_size_slots(c3d):
    """'#ff0044' is a shell comment; the shell-safe ff0044 works where a colour word does."""
    ok, res = c3d("add cube crate ff0044; add cube 00e5ff box; add cube a1; add cube bed")
    assert ok, res
    sc = c3d.load()
    assert np.allclose(sc.materials[sc.objects["crate"].materials[0]].color, parse_color("#ff0044"), atol=1e-6)
    assert np.allclose(sc.materials[sc.objects["box"].materials[0]].color, parse_color("#00e5ff"), atol=1e-6)
    assert "a1" in sc.objects and "bed" in sc.objects                       # names stay names


def test_a_lone_decimal_comma_with_a_zero_is_one_size(c3d):
    """'add sphere s 0,5' made a 1 mm x 1 mm x 5 m needle (two sizes: 0 and 5); no size is 0, so it is 0.5."""
    ok, res = c3d("add sphere s 0,5; add cube k 0,25; add cylinder c2 --size 0.5,2; add cube c 1,5")
    assert ok, res
    sc = c3d.load()

    def dims(n):
        lo, hi = sc.bounds(n)
        return hi - lo
    assert np.allclose(dims("s"), 0.5, atol=1e-6) and np.allclose(dims("k"), 0.25, atol=1e-6)
    assert np.allclose(dims("c2"), [0.5, 0.5, 2], atol=1e-5)      # two sizes as before (width, height)
    assert np.allclose(dims("c"), [1, 1, 5], atol=1e-5)


def test_add_says_the_radius_and_stands_onto_another(c3d):
    ok, res = c3d("add sphere bottom --radius 0.5")
    assert ok and res[0]["message"].startswith("added sphere 'bottom' 1x1x1m (radius 0.5)"), res[0]["message"]
    ok, res = c3d("add sphere middle 0.7 --onto bottom")
    msg = res[0]["message"]
    assert ok and "(radius 0.35)" in msg and "bottom at z=1 (on top of bottom, centred)" in msg, msg
    ok, res = c3d("add cone hat 0.4 --at 5,5,0 --onto middle")
    assert ok and "--onto places it, so --at was left out" in res[0]["message"]
    sc = c3d.load()
    lo, hi = sc.bounds(sc.objects["hat"])
    assert np.allclose([lo[2], (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2], [1.7, 0, 0], atol=1e-6)
    ok, res = c3d("add cube box 1")
    assert ok and "radius" not in res[0]["message"]

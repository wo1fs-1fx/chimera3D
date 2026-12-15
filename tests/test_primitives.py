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


# ---------------------------------------------------------------- bench R5: sizes typed apart, upright, onto all

def _dims(sc, name):
    lo, hi = sc.bounds(sc.objects[name])
    return hi - lo


@pytest.mark.parametrize("line,name,dims,bottom,note", [
    ("add box top x=1.2 y=0.8 z=0.05", "top", (1.2, 0.8, 0.05), 0, "(read x=1.2 y=0.8 z=0.05 as its size)"),
    ("add box leg x=0.05 y=0.05 z=0.75", "leg", (0.05, 0.05, 0.75), 0, "(read x=0.05 y=0.05 z=0.75 as its size)"),
    ("add cube post 0.1 1", "post", (0.1, 0.1, 1), 0, "(read '0.1 1' as 0.1 wide and deep, 1 tall)"),
    ("add cube fence_rail 0.1 0.01", "fence_rail", (0.1, 0.1, 0.01), 0, "as 0.1 wide and deep, 0.01 tall"),
    ("add plane floor 4 4", "floor", (4, 4, 0), 0, None),
    ("add cube floor --size 4 4 0.1", "floor", (4, 4, 0.1), 0, None),
    ("add plane floor --size 4 --z 0", "floor", (4, 4, 0), 0, "(read z=0 as --at 0,0,0: where its bottom goes)"),
    ("add cube rail 0.1 1 --at 0,0,1", "rail", (0.1, 0.1, 1), 1,
     "bottom at z=1, top at z=2 (read '0.1 1' as 0.1 wide and deep, 1 tall)"),
])
def test_bench_r5_add_lines(c3d, line, name, dims, bottom, note):
    """README 5: 15 of 65 add lines failed with 'unexpected' or 'unknown option'; each now runs and says how."""
    ok, res = c3d(line)
    assert ok, res
    msg = res[-1]["message"]
    sc = c3d.load()
    assert np.allclose(_dims(sc, name), dims, atol=1e-5), (line, _dims(sc, name))
    assert abs(sc.bounds(sc.objects[name])[0][2] - bottom) < 1e-6
    if note is None:
        assert "(" not in msg, msg
    else:
        assert note in msg, msg


def test_two_sizes_per_shape(c3d):
    ok, res = c3d("add cylinder c 0.2 1; add sphere s 0.5 1; add torus ring 0.3 0.05; add plane p 4 3; "
                  "add plane slab 4 4 0.1; add cube k 2 2; add torus t2 0.3 0.05 --thickness 0.02")
    assert ok, res
    sc = c3d.load()
    assert "(read '0.2 1' as 0.2 across, 1 tall)" in res[0]["message"]
    assert "stretched; one size keeps it round" in res[1]["message"] and np.allclose(_dims(sc, "s"), [0.5, 0.5, 1])
    assert "(read '0.3 0.05' as 0.3 across, a tube 0.05 thick)" in res[2]["message"]
    assert np.allclose(_dims(sc, "ring"), [0.3, 0.3, 0.05], atol=1e-4)
    p = sc.objects["ring"].data.positions.astype(np.float64)
    r = np.hypot(p[:, 0], p[:, 1])
    assert abs((r.max() - r.min()) - 0.05) < 1e-3                 # a round tube, not a squashed one
    assert np.allclose(_dims(sc, "p"), [4, 3, 0]) and "(" not in res[3]["message"]
    assert "(a plane is flat: its height 0.1 was left out; for a slab: delete slab; add cube slab 4,4,0.1)" \
           in res[4]["message"]
    assert "read" not in res[5]["message"]                         # two equal sizes: nothing to say
    assert "0.05 left out: --thickness sets its tube" in res[6]["message"]
    assert abs(_dims(sc, "t2")[2] - 0.02) < 1e-4
    ok, res = c3d("add cube --size 2 3")                           # was 3x3x2 (the 3 read as a name)
    assert ok and np.allclose(_dims(c3d.load(), "cube"), [2, 2, 3])


def test_the_slab_line_replaces_the_flat_one(c3d):
    """The flat note's line is run as given: one slab, not a plane with a second floor (floor2) beside it."""
    ok, res = c3d("add plane floor 4 4 0.1")
    assert ok, res
    line = res[0]["message"].split("for a slab: ", 1)[1].rstrip(")")
    assert line == "delete floor; add cube floor 4,4,0.1"
    ok, res = c3d(line + "; add sphere ball 0.6 --onto floor")
    sc = c3d.load()
    assert ok and sorted(sc.objects) == ["ball", "floor"] and np.allclose(_dims(sc, "floor"), [4, 4, 0.1])
    assert "bottom at z=0.1 (on top of floor, centred)" in res[-1]["message"]


def test_a_round_torus_given_three_sizes_keeps_a_round_tube(c3d):
    ok, res = c3d("add torus r 0.3,0.3,0.05; add torus t 0.3,0.3,0.05 --thickness 0.02; add torus e 0.3,0.2,0.05")
    assert ok, res
    sc = c3d.load()
    p = sc.objects["r"].data.positions.astype(np.float64)
    rad = np.hypot(p[:, 0], p[:, 1])
    assert np.allclose(_dims(sc, "r"), [0.3, 0.3, 0.05], atol=1e-4) and abs((rad.max() - rad.min()) - 0.05) < 1e-3
    assert abs(_dims(sc, "t")[2] - 0.02) < 1e-4 and "0.05 left out: --thickness sets its tube" in res[1]["message"]
    assert np.allclose(_dims(sc, "e"), [0.3, 0.2, 0.05], atol=1e-4)            # an oval ring: scaled, as before


def test_axis_sizes_and_places(c3d):
    ok, res = c3d("add cube a x=2.5 y=0.1; add cube b --x 1.2 --y 0.8 --z 0.05; add cube c --z 1; "
                  "add cube d x=2; add plane f x=4 y=4; add cube w --width 1.2 --depth 0.8 --height 0.05; "
                  "add cube l --length 2.5 --width 0.1 --height 0.1; add cylinder pole --width 0.1 --height 2; "
                  "add sphere ball --width 0.5; add cube q x=0 y=0 z=1")
    assert ok, res
    sc = c3d.load()
    assert np.allclose(_dims(sc, "a"), [2.5, 0.1, 0.1])
    assert "(read x=2.5 y=0.1 as its size; z not given: 0.1, like its thinner side" in res[0]["message"]
    assert np.allclose(_dims(sc, "b"), [1.2, 0.8, 0.05])
    lo, _hi = sc.bounds(sc.objects["c"])
    assert abs(lo[2] - 1) < 1e-6 and "read z=1 as --at 0,0,1: where its bottom goes" in res[2]["message"]
    lo, hi = sc.bounds(sc.objects["d"])
    assert abs((lo[0] + hi[0]) / 2 - 2) < 1e-6 and "read x=2 as --at 2,0,0" in res[3]["message"]
    assert np.allclose(_dims(sc, "f"), [4, 4, 0])
    assert np.allclose(_dims(sc, "w"), [1.2, 0.8, 0.05]) and np.allclose(_dims(sc, "l"), [2.5, 0.1, 0.1])
    assert np.allclose(_dims(sc, "pole"), [0.1, 0.1, 2])         # one width keeps it round
    assert np.allclose(_dims(sc, "ball"), 0.5)                    # a ball's width is its size
    lo, _hi = sc.bounds(sc.objects["q"])                          # a 0 is no size: x=0 y=0 z=1 is a place
    assert np.allclose(_dims(sc, "q"), 1) and abs(lo[2] - 1) < 1e-6
    assert "read x=0 y=0 z=1 as --at 0,0,1" in res[9]["message"]
    ok, res = c3d("add cube big 2 --x 3 --y 4")                   # a size typed: x and y are where it goes
    lo, hi = c3d.load().bounds("big")
    assert ok and np.allclose(hi - lo, 2) and np.allclose((lo + hi)[:2] / 2, [3, 4])
    ok, res = c3d("add sphere s --radius 0.3 z=0.3")              # Blender's habit: the answer says the bottom
    assert ok and "bottom at z=0.3, top at z=0.9 (read z=0.3 as --at 0,0,0.3" in res[0]["message"]
    ok, res = c3d("add torus ring x=0.3 y=0.3; add torus r2 x=0.3 y=0.3 z=0.02")    # no z: its usual tube
    sc = c3d.load()
    assert ok and np.allclose(_dims(sc, "ring"), [0.3, 0.3, 0.06], atol=1e-4)
    assert res[0]["message"].endswith("(read x=0.3 y=0.3 as its size)") and np.allclose(_dims(sc, "r2")[2], 0.02)


def test_one_side_takes_one_number(c3d):
    """--x 1,2,3 / --width 1.2,0.8 got 'use x,y,z like 2,1,0.5', which a model had typed already."""
    for line, want in (("add cube --x 1,2,3", "--x takes one number in metres, like --x 1.2, not '1,2,3'. all three "
                                              "sides at once: add cube top 1.2,0.8,0.05"),
                       ("add cube box --width 1.2,0.8", "--width takes one number in metres, like --width 1.2, "
                                                        "not '1.2,0.8'. all three sides at once: add cube box "
                                                        "1.2,0.8,0.05"),
                       ("add cube --x big", "--x takes one number in metres, like --x 1.2, not 'big'")):
        ok, res = c3d(line)
        assert not ok and want in res[-1]["message"], res[-1]["message"]


def test_width_depth_length_are_said_and_a_round_shapes_depth_is_its_height(c3d):
    """Blender's cylinder and cone take radius and depth (the height); --width / --depth / --length were applied
    with no note, read as across on a pole, or dropped next to a radius without a word."""
    ok, res = c3d("add cylinder pole --radius 0.05 --depth 2; add cone c --radius 0.1 --depth 0.3; "
                  "add cylinder p2 --radius 0.05 --length 2; add cylinder c2 --radius 0.05 --height 2 --width 0.3; "
                  "add sphere s --width 0.5 --radius 0.3; add cylinder c3 0.2 --width 0.5; "
                  "add capsule cap --width 0.2 --depth 1; add cube w --width 1.2 --depth 0.8 --height 0.05; "
                  "add cube k --length 2 --width 1 --depth 0.5 --height 3; "
                  "add plane p --length 4 --width 4 --depth 0.1")
    assert ok, res
    sc = c3d.load()
    msg = [r["message"] for r in res]
    assert np.allclose(_dims(sc, "pole"), [0.1, 0.1, 2]) and msg[0].endswith("(read --depth 2 as its height (z))")
    assert np.allclose(_dims(sc, "c"), [0.2, 0.2, 0.3]) and np.allclose(_dims(sc, "p2"), [0.1, 0.1, 2])
    assert np.allclose(_dims(sc, "c2"), [0.1, 0.1, 2]) and "(--width 0.3 left out: --radius 0.05 sets it)" in msg[3]
    assert np.allclose(_dims(sc, "s"), 0.6) and "(--width 0.5 left out: --radius 0.3 sets it)" in msg[4]
    assert np.allclose(_dims(sc, "c3"), [0.5, 0.5, 0.2]) and "(read --width 0.5 as across)" in msg[5]
    assert np.allclose(_dims(sc, "cap"), [0.2, 0.2, 1]) and "--depth 1 as its height (z)" in msg[6]
    assert np.allclose(_dims(sc, "w"), [1.2, 0.8, 0.05]) and "(read --width 1.2 as x, --depth 0.8 as y)" in msg[7]
    assert np.allclose(_dims(sc, "k"), [2, 1, 3]) and "--depth 0.5 left out: --height 3 sets it" in msg[8]
    assert np.allclose(_dims(sc, "p"), [4, 4, 0]) and "a plane is flat: --depth 0.1 left out" in msg[9]
    ok, res = c3d("add pyramid py --radius 0.5 --depth 2; add pyramid roof --width 4 --depth 3 --height 1")
    sc = c3d.load()                                    # a radius sets the base: Blender's depth is the height
    assert ok and np.allclose(_dims(sc, "py"), [1, 1, 2]) and "(read --depth 2 as its height (z))" in res[0]["message"]
    assert np.allclose(_dims(sc, "roof"), [4, 3, 1])


def test_brackets_and_a_colour_after_the_size(c3d):
    ok, res = c3d("add cube top [1.2,0.8,0.05]; add cube box 1 red; add cube 1.2 x 0.8 x 0.05; "
                  "add cube k 120 80 5 cm; add cube m (1.2, 0.8, 0.05)")
    assert ok, res
    sc = c3d.load()
    assert np.allclose(_dims(sc, "top"), [1.2, 0.8, 0.05])
    assert np.allclose(sc.materials[sc.objects["box"].materials[0]].color, parse_color("red"))
    assert np.allclose(_dims(sc, "cube"), [1.2, 0.8, 0.05]) and "no size given" not in res[2]["message"]
    assert np.allclose(_dims(sc, "k"), [1.2, 0.8, 0.05]) and np.allclose(_dims(sc, "m"), [1.2, 0.8, 0.05])


def test_upright_stands_flat_shapes_up(c3d):
    ok, res = c3d("add torus ring 0.3 --upright")
    assert ok, res
    assert res[0]["message"] == "added torus 'ring' 0.3x0.06x0.3m standing up (hole facing the front), 1,536 tris, " \
                                "bottom at z=0"
    sc = c3d.load()
    o = sc.objects["ring"]
    assert np.allclose(_dims(sc, "ring"), [0.3, 0.06, 0.3], atol=1e-6) and tuple(o.rotation) == (0, 0, 0)
    assert geom.open_edges(o.data) == 0 and geom.signed_volume(o.data) > 0
    assert o.meta["shape"] == {"kind": "torus", "axis": [0.0, -1.0, 0.0], "at": list(o.location)}  # (where add put it)
    ok, res = c3d("face ring")                                     # it faces the front already
    assert ok and "already faces -y" in res[0]["message"]
    ok, res = c3d("add disc d 1 upright; add plane wall 4 3 --upright; add cylinder c --upright; add cube box; "
                  "add torus t 0.3 --upright --onto box; add plane flat")
    assert ok, res
    sc = c3d.load()
    assert np.allclose(_dims(sc, "d"), [1, 0, 1], atol=1e-6) and "standing up (facing the front)" in res[0]["message"]
    fn = sc.objects["d"].data.face_normals()
    assert np.allclose(fn, [0, -1, 0], atol=1e-6)                   # its face looks at the front
    assert np.allclose(_dims(sc, "wall"), [4, 0, 3], atol=1e-6)
    assert np.allclose(_dims(sc, "c"), 1) and "a cylinder stands upright already" in res[2]["message"]
    lo, _hi = sc.bounds(sc.objects["t"])
    assert abs(lo[2] - 1) < 1e-6 and "(on top of box, centred)" in res[4]["message"]
    assert sc.objects["flat"].meta["shape"] == {"kind": "plane", "axis": [0.0, 0.0, 1.0],
                                                "at": list(sc.objects["flat"].location)}
    ok, res = c3d("add torus r2 upright; add torus upright 0.3")       # the word in the name or size slot
    assert ok and all("standing up (hole facing the front)" in r["message"] for r in res), res
    assert "upright" not in c3d.load().objects


def test_upright_word_anywhere_and_a_post_named_upright(c3d):
    """'upright' before the size took the size's slot ('unexpected 0.3'); a cube or post named upright (a shelf's
    uprights) lost its name to the option."""
    ok, res = c3d("add torus ring upright 0.3; add torus upright r2 0.3; add plane wall upright 4 3; "
                  "add torus r3 upright 1")
    assert ok, res
    sc = c3d.load()
    assert all("standing up" in r["message"] for r in res), res
    assert np.allclose(_dims(sc, "ring"), [0.3, 0.06, 0.3], atol=1e-6)
    assert np.allclose(_dims(sc, "r2"), _dims(sc, "ring"))
    assert np.allclose(_dims(sc, "wall"), [4, 0, 3], atol=1e-6)
    assert np.allclose(_dims(sc, "r3"), [1, 0.2, 1], atol=1e-6)        # (the 1 is its size, not a yes)
    ok, res = c3d("new; add cube upright 0.05,0.3,2; add cylinder upright 0.05 2")
    sc = c3d.load()
    assert ok and sorted(sc.objects) == ["upright", "upright2"], res
    assert "stands upright already" not in res[1]["message"] and np.allclose(_dims(sc, "upright"), [0.05, 0.3, 2])


def test_upright_walls_take_their_height(c3d):
    """A plane stood up after it was built flat lost a typed --height or z (a 1 m or 4 m tall wall)."""
    ok, res = c3d("add plane wall --width 4 --height 3 --upright; add plane w2 x=4 z=3 --upright; "
                  "add plane w3 x=4 y=0.1 z=3 --upright; add plane w4 4 0.1 3 --upright; "
                  "add plane w5 x=4 y=3 --upright; "
                  "add plane w6 4 --height 3 --upright; add torus ring x=0.3 z=0.3 --upright")
    assert ok, res
    sc = c3d.load()
    for n in ("wall", "w2", "w3", "w4", "w5", "w6"):
        assert np.allclose(_dims(sc, n), [4, 0, 3], atol=1e-6), (n, _dims(sc, n))
    msg = [r["message"] for r in res]
    assert msg[0].endswith("standing up (facing the front), bottom at z=0 (read --width 4 as x)")
    assert msg[1].endswith("(read x=4 z=3 as its size)") and "flat" not in msg[5]
    assert "(read x=4 y=0.1 z=3 as its size; a plane is flat: its thickness 0.1 was left out; for a slab: delete " \
           "w3; add cube w3 4,0.1,3)" in msg[2]
    assert "a plane is flat: its thickness 0.1 was left out; for a slab: delete w4; add cube w4 4,0.1,3" in msg[3]
    assert np.allclose(_dims(sc, "ring"), [0.3, 0.06, 0.3], atol=1e-6) and msg[6].endswith("as its size)")


def test_part_size_notes(c3d):
    ok, res = c3d("add sphere head 0.5; add cone nose; add cone hat --onto head; add cone hat2 0.3 --onto head")
    assert ok, res
    assert "no size given" not in res[0]["message"]                 # (alone, and sized)
    assert res[1]["message"].endswith("(no size given: 1 m)")
    assert "bottom at z=0.5 (on top of head, centred), top at z=1.5 (wider than head under it: 1 m on 0.5 m)" \
           in res[2]["message"]
    assert "(" not in res[3]["message"].split("centred)")[1]       # a size typed: nothing to say
    ok, res = c3d("new; add cube")
    assert ok and res[-1]["message"] == "added cube 'cube' 1x1x1m, bottom at z=0"


def test_onto_all_and_floor(c3d):
    ok, res = c3d("add plane floor --size 4 --onto all")
    assert ok and res[0]["message"] == "added plane 'floor' 4x4x0m, bottom at z=0 (nothing to stand on yet: it " \
                                       "stands on the floor)"
    ok, res = c3d("new; add sphere ball --radius 0.3 --color red --onto floor")
    assert ok and "bottom at z=0, #e01b24 (no object named floor: it stands on the floor, z=0)" in res[-1]["message"]
    ok, res = c3d("new; add cube box; add cube box2 2 --at 3,0,0; add cone hat 0.5 --onto all")
    assert ok and res[-1]["message"].endswith("bottom at z=2 (on top of box2, centred), top at z=2.5 (box2 is the "
                                              "tallest)")
    lo, hi = c3d.load().bounds("hat")
    assert np.allclose([(lo[0] + hi[0]) / 2, lo[2]], [3, 2], atol=1e-6)       # on the tallest, not over the gap
    ok, res = c3d("new; add cube table 1.2,0.8,0.75; add sphere lamp 0.3 --at 3,0,0; "
                  "add cube book 0.2,0.3,0.05 --onto all")                     # the middle of both is in the air
    lo, hi = c3d.load().bounds("book")
    assert ok and "(on top of table, centred), top at z=0.8 (table is the tallest)" in res[-1]["message"]
    assert np.allclose([(lo[0] + hi[0]) / 2, lo[2]], [0, 0.75], atol=1e-6)
    ok, res = c3d("new; add cube a --at -2,0,0; add cube b --at 2,0,0; add cube c; add cone hat 0.5 --onto all")
    assert ok and "(on top of c, centred)" in res[-1]["message"] and "(c is one of the tallest)" in res[-1]["message"]
    ok, res = c3d("new; add cube only; add cone hat 0.5 --onto all")          # one thing: nothing more to say
    assert ok and res[-1]["message"].endswith("bottom at z=1 (on top of only, centred), top at z=1.5")
    ok, res = c3d("new; add cube floor 4,4,0.1; add sphere ball 0.6 --onto floor")      # a real floor wins
    assert ok and "bottom at z=0.1 (on top of floor, centred)" in res[-1]["message"]
    ok, res = c3d("add cone x1 --onto nothing_here")
    assert not ok and "no object named 'nothing_here'" in res[-1]["message"]


def _world_axis(sc, name):
    """Where add's record of a shape (meta['shape']['axis']) points in the world."""
    o = sc.objects[name]
    v = sc.world_matrix(o)[:3, :3] @ np.asarray(o.meta["shape"]["axis"], dtype=np.float64)
    return v / np.linalg.norm(v)


def test_add_side_puts_a_part_on_a_face_pointing_out(c3d):
    """Bench R5 snowman: no model got the nose out of the head's front. add --onto <obj> --side front stands it there
    as move --onto --side does (transform.stand_on): turned by its shape's axis so its tip points out of that face."""
    ok, res = c3d("add sphere body 0.8; add sphere head 0.5 --onto body; "
                  "add cone nose 0.05,0.05,0.15 --onto head --side front")
    msg = res[-1]["message"]                    # (its size as it stands after the turn, as info says: review F6)
    assert ok and msg == ("added cone 'nose' 0.05x0.15x0.05m (radius 0.025), 64 tris, on the front (-y) of head, "
                          "centred, turned 90 about x so it points out (y -0.4..-0.25, center 0,-0.33,1.05)"), msg
    assert res[-1]["data"]["onto"] == "head" and res[-1]["data"]["side"] == "front"
    assert np.allclose(res[-1]["data"]["size"], [0.05, 0.15, 0.05], atol=1e-6)
    sc = c3d.load()
    lo, hi = sc.bounds("nose")
    hlo, hhi = sc.bounds("head")
    assert np.allclose(_world_axis(sc, "nose"), [0, -1, 0], atol=1e-9)              # the tip looks at the front
    assert np.isclose(hi[1], hlo[1]) and np.allclose((lo + hi)[[0, 2]] / 2, (hlo + hhi)[[0, 2]] / 2)
    assert np.allclose(hi - lo, [0.05, 0.15, 0.05], atol=1e-6)
    # a sign on a wall's side: a plane is turned to face out, a thin cube is a panel already, one stood up faces out
    ok, res = c3d("new; add cube wall 4,0.2,2; add plane sign 1,0.5 --onto wall --side front; "
                  "add cube board 1,0.05,0.5 --onto wall --side back; "
                  "add plane poster 1,0.5 --upright --onto wall --side front")
    assert ok and "on the front (-y) of wall, centred, turned 90 about x so it points out" in res[2]["message"]
    assert res[2]["message"].startswith("added plane 'sign' 1x0x0.5m, "), res[2]["message"]    # (as it stands now)
    assert "on the back (+y) of wall, centred, its flat side already facing out" in res[3]["message"]
    assert "standing up (facing the front), on the front (-y) of wall, centred, already pointing out" \
           in res[4]["message"], res[4]["message"]
    sc = c3d.load()
    assert np.allclose(_world_axis(sc, "sign"), [0, -1, 0], atol=1e-9)
    assert np.isclose(sc.bounds("board")[0][1], sc.bounds("wall")[1][1])               # on the back face
    # on top: what --onto always did; under: hung, and said when that sinks it into the floor
    ok, res = c3d("add cube cap 0.3 --onto wall --side top; add cube lamp 0.2 --onto wall --side bottom")
    assert ok and res[0]["message"] == "added cube 'cap' 0.3x0.3x0.3m, bottom at z=2 (on top of wall, centred), " \
                                       "top at z=2.3"
    assert res[1]["message"].endswith("under wall, centred (top z=0.00, bottom z=-0.20, center 0,0,-0.1), 0.20m "
                                      "under the floor now"), res[1]["message"]
    # all: the tallest thing's face (the cap on the wall, said); -y is the front
    ok, res = c3d("add cube tag 0.3,0.05,0.2 --onto all --side -y")
    assert ok and "on the front (-y) of cap, centred" in res[-1]["message"] and \
        res[-1]["message"].endswith("(cap is the tallest)"), res[-1]["message"]
    # no object to go on: nothing is added, and the line to type is given (with <obj> and the parts when the part it
    # goes on is not plain from the scene: the last part, a tag stuck on the cap, is no sure base: review F8)
    n = len(c3d.load().objects)
    for line, want in (("add cone nose 0.05,0.05,0.15 --side front",
                        "add: --side needs --onto, the object it goes on (one of sign, board, poster, cap, lamp, tag "
                        "+1 more): add cone nose 0.05,0.05,0.15 --onto <obj> --side front"),
                       ("add cone nose 0.05 0.05 0.15 --onto floor --side left",
                        "add: the floor has only a top: --side left needs an object to go on (one of sign, board, "
                        "poster, cap, lamp, tag +1 more), like: add cone nose 0.05,0.05,0.15 --onto <obj> --side left"),
                       ("add cone nose --onto wall --side sideways",
                        "add: --side takes top, front, back, left, right or bottom (or -y, y, -x, x, z, -z), not "
                        "'sideways', like: add cone nose --onto wall --side front"),
                       ("add cone nose front --onto wall",          # (a face typed before --onto: the line with --side)
                        "size: 'front' is not a number or a colour. on that face of wall: add cone nose --onto wall "
                        "--side front"),
                       ("add cone front --onto wall",               # (no name: a face, or a part named front? F7)
                        "add: is 'front' a face of wall or a name? on that face: add cone --onto wall --side front; a "
                        "part named front: add cone front 1 --onto wall"),
                       ("add cube box --side 2",                    # (a size typed as --side: review F5)
                        "add: --side is the face of --onto it goes on (front, back, left, right, top, bottom); a size "
                        "goes after the name: add cube box 2"),
                       ("add cube box --onto wall side=0.5,0.5,0.1 --color red",
                        "a size goes after the name: add cube box 0.5,0.5,0.1 --color red --onto wall")):
        ok, res = c3d(line)
        assert not ok and res[-1]["message"].endswith(want), (line, res[-1]["message"])
    assert len(c3d.load().objects) == n
    # a face typed after --onto's object is its side, as move reads it (final review F4: never the part's name)
    ok, res = c3d("add cone nose --onto wall front; add cone --onto wall back")
    assert ok and "added cone 'nose' 1x1x1m" in res[0]["message"] and "on the front (-y) of wall" in res[0]["message"]
    assert "added cone 'cone' 1x1x1m" in res[1]["message"] and "on the back (+y) of wall" in res[1]["message"], res
    ok, res = c3d("add cone top --onto wall; add cube box 1 --side top --onto wall")    # (top: on top, as always)
    assert ok and "'top'" in res[0]["message"] and "on top of wall" in res[1]["message"], res[0]["message"]
    ok, res = c3d("new; add cone nose --onto all --side front")
    assert not ok and res[-1]["message"].endswith("add: --side front needs an object to go on, and the scene has "
                                                  "none yet: add that first"), res[-1]["message"]
    ok, res = c3d("add cone nose --side front")
    assert not ok and res[-1]["message"].endswith("add: --side front needs --onto, the object it goes on, and the "
                                                  "scene has none yet: add that first"), res[-1]["message"]


def test_add_side_lines_name_the_part_it_goes_on(c3d):
    """Integration review F8: --side with no --onto gave a line with the last part added, so a snowman's eye went on
    its nose. The line names the part the last one sticks out of when that one is small next to it (the head),
    the part nearest --at, or <obj> with the parts to choose from; never one of the new part's own name."""
    ok, res = c3d("add sphere body 0.8; add sphere head 0.5 --onto body; "
                  "add cone nose 0.05,0.05,0.15 --onto head --side front")
    assert ok
    ok, res = c3d("add sphere eye_l 0.06 --side front")
    assert not ok and res[-1]["message"] == ("error: add: --side needs --onto, the object it goes on: add sphere eye_l "
                                             "0.06 --onto head --side front"), res[-1]["message"]
    ok, res = c3d("add cone nose 0.05,0.05,0.15 --side front")         # (a second nose: never on the first)
    assert not ok and res[-1]["message"].endswith("the object it goes on (one of body, head): add cone nose "
                                                  "0.05,0.05,0.15 --onto <obj> --side front"), res[-1]["message"]
    ok, res = c3d("add sphere eye_r 0.06 --at 0,-0.2,1.2 --side front")
    assert not ok and res[-1]["message"].endswith("--onto head --side front"), res[-1]["message"]
    ok, res = c3d("add cone hat 0.3 --at 2,0,0")                        # (a part on the floor last: no sure base)
    ok, res = c3d("add cone nose2 0.05,0.05,0.15 --onto ground --side front")
    assert not ok and res[-1]["message"] == ("error: add: the floor has only a top: --side front needs an object to go "
                                             "on (one of body, head, nose, hat), like: add cone nose2 0.05,0.05,0.15 "
                                             "--onto <obj> --side front"), res[-1]["message"]
    assert sorted(c3d.load().objects) == ["body", "hat", "head", "nose"]


def test_add_side_bottom_hangs_a_tip_pointing_down(c3d):
    """Integration review F4: add --side bottom never turned the part, so an icicle hung under a roof kept its tip
    pointing up into it although --side says 'pointing out of it'. A cone, pyramid or flat part whose tip or face
    looks up into the base gets half a turn about x; a cylinder (the same either way) hangs as it stands."""
    ok, res = c3d("add cube roof 2,2,0.1 --at 0,0,3; add cone icicle 0.1,0.1,0.4 --onto roof --side bottom; "
                  "add cylinder lamp 0.2,0.4 --onto roof --side bottom; add plane panel 1 --onto roof --side bottom")
    assert ok and res[1]["message"] == ("added cone 'icicle' 0.1x0.1x0.4m (radius 0.05), 64 tris, under roof, centred, "
                                        "turned 180 about x so it points down (top z=3.00, bottom z=2.60, center "
                                        "0,0,2.8)"), res[1]["message"]
    assert res[1]["data"]["turned"] == ["x", 180.0] or res[1]["data"]["turned"] == ("x", 180.0)
    assert "under roof, centred (top z=3.00" in res[2]["message"], res[2]["message"]        # not turned
    assert "under roof, centred, turned 180 about x so it points down" in res[3]["message"], res[3]["message"]
    sc = c3d.load()
    assert np.allclose(_world_axis(sc, "icicle"), [0, 0, -1], atol=1e-9)
    assert np.allclose(_world_axis(sc, "panel"), [0, 0, -1], atol=1e-9)
    assert sc.objects["lamp"].rotation == (0.0, 0.0, 0.0)
    assert np.isclose(sc.bounds("icicle")[1][2], 3.0) and np.isclose(sc.bounds("icicle")[0][2], 2.6)
    ok, res = c3d("add cone spike 0.1,0.1,0.3; move spike --onto roof --side bottom")      # (move does the same)
    assert ok and "under roof, centred, turned 180 about x so it points down" in res[-1]["message"], res[-1]
    assert np.allclose(_world_axis(c3d.load(), "spike"), [0, 0, -1], atol=1e-9)
    ok, res = c3d("move spike --onto roof --side bottom")              # (pointing down already: left as it is)
    assert ok and "turned" not in res[-1]["message"], res[-1]["message"]


# ---------------------------------------------------------------- final review: lines that keep what was typed, lists

def test_add_lines_keep_what_was_typed(c3d):
    """Review B2: the lines add's --side errors and its face-word question offer kept only shape, name, size and
    colour, so copying them made the 1 m default part (the R5 '1 m nose'); a size typed as --radius did not count
    as a size, so 'add sphere bottom --radius 0.35 --onto floor' asked whether bottom was a face."""
    assert c3d("add sphere head 0.5")[0]
    for line, want in (("add cone nose front --radius 0.05 --height 0.15 --onto head",
                        "on that face of head: add cone nose --radius 0.05 --height 0.15 --onto head --side front"),
                       ("add cone nose --radius 0.05 --height 0.15 --side front",
                        "the object it goes on: add cone nose --radius 0.05 --height 0.15 --onto head --side front"),
                       ("add cone nose --radius 0.05 --height 0.15 --onto head --side frnt",
                        "like: add cone nose --radius 0.05 --height 0.15 --onto head --side front"),
                       ("add cone nose --radius 0.05 --height 0.15 --onto floor --side front",
                        "like: add cone nose --radius 0.05 --height 0.15 --onto head --side front"),
                       ("add cone nose x=0.1 y=0.1 z=0.2 --segments 8 --at 1,0,0 --side front",
                        "add cone nose --segments 8 x=0.1 y=0.1 z=0.2 --onto head --side front"),
                       ("add cube box --side 2 --upright --at 1,0,0",
                        "a size goes after the name: add cube box 2 --upright --at 1,0,0")):
        ok, res = c3d(line)
        assert not ok and res[-1]["message"].endswith(want), (line, res[-1]["message"])
    ok, res = c3d("add cone nose --radius 0.05 --height 0.15 --onto head --side front")     # the line runs as it is
    assert ok and np.allclose(_dims(c3d.load(), "nose"), [0.1, 0.15, 0.1], atol=1e-6), res
    ok, res = c3d("new; add plane floor 4; add sphere bottom --radius 0.35 --onto floor")    # a size by --radius
    assert ok and np.allclose(_dims(c3d.load(), "bottom"), [0.7, 0.7, 0.7], atol=1e-6), res
    for typed in ("--height 0.2", "x=0.2 y=0.2 z=0.3", "--width 0.3"):
        ok, res = c3d(f"add cone top {typed} --onto floor")                                 # a name, not a face
        assert ok and "'top" in res[-1]["message"], (typed, res[-1]["message"])
    ok, res = c3d("add cone front --segments 8 --onto floor")                              # (nothing about its size)
    assert not ok and res[-1]["message"].endswith(
        "on that face: add cone --segments 8 --onto floor --side front; a part named front: add cone front 1 "
        "--segments 8 --onto floor"), res[-1]["message"]


def test_a_face_word_after_onto_is_its_side(c3d):
    """Review E13: with a size, 'add cone nose 0.1,0.1,0.2 --onto head front' failed with a bare "unexpected 'front'"
    while 'move nose --onto head front' works: a face word with no slot left is --side (Arg.accepts)."""
    ok, res = c3d("add sphere head 0.5; add cone nose 0.1,0.1,0.2 --onto head front; add cone n2 0.1 --onto head left")
    assert ok and "on the front (-y) of head, centred, turned 90 about x so it points out" in res[1]["message"], res
    assert "on the left (-x) of head" in res[2]["message"] and res[2]["data"]["side"] == "left"
    assert np.allclose(_world_axis(c3d.load(), "nose"), [0, -1, 0], atol=1e-9)
    ok, res = c3d("add cone n3 0.1 front")                         # (no --onto: the line with the part it goes on)
    assert not ok and res[-1]["message"].endswith("add: --side needs --onto, the object it goes on: add cone n3 0.1 "
                                                  "--onto head --side front"), res[-1]["message"]


def test_a_face_typed_after_onto_is_its_side_even_with_a_size_option(c3d):
    """Final review F4 and F5: once --radius or --height counted as a size (B2), 'add cone --radius 0.05 --height
    0.15 --onto head front' built a cone named 'front' on top of the head; 'the front', 'front side', 'its front'
    and '--side the front' failed with a bare "unexpected". Where the word was typed decides: after --onto's object
    it is the face (the registry hands it to --side, as move reads 'move nose --onto head front'); before --onto,
    with a size, it is a name."""
    assert c3d("add sphere head 0.5")[0]
    for line, name in (("add cone --radius 0.05 --height 0.15 --onto head front", "cone"),
                       ("add cone n1 0.1 --onto head the front", "n1"),
                       ("add cone n2 0.1 --onto head front side", "n2"),
                       ("add cone n3 0.1 --onto head --side the front", "n3"),
                       ("add cone n4 0.1 --onto head its front", "n4"),
                       ("add cone n5 --onto head --radius 0.05 --height 0.15 front", "n5"),
                       ("add cone 0.1 --onto head front", "cone2"),     # (was a cone named front, on top)
                       ("add cone n6 0.1 --onto head front orange", "n6")):
        ok, res = c3d(line)
        assert ok and f"added cone '{name}' " in res[-1]["message"], (line, res[-1]["message"])
        assert "on the front (-y) of head, centred, turned 90 about x so it points out" in res[-1]["message"], line
        assert np.allclose(_world_axis(c3d.load(), name), [0, -1, 0], atol=1e-9), line
    assert "#ff7800" in res[-1]["message"], res[-1]["message"]           # (n6: orange, a colour after the face)
    sc = c3d.load()
    assert "front" not in sc.objects and np.allclose(_dims(sc, "cone"), [0.1, 0.15, 0.1], atol=1e-6)
    ok, res = c3d("add sphere bottom --radius 0.35 --onto head")       # (before --onto, with a size: its name)
    assert ok and "added sphere 'bottom' 0.7x0.7x0.7m" in res[-1]["message"], res[-1]["message"]
    ok, res = c3d("add cone front --onto head")                        # (before --onto, nothing else: which is it?)
    assert not ok and res[-1]["message"].startswith("error: add: is 'front' a face of head or a name?")


def test_cm5_a_face_word_typed_apart_after_side_is_part_of_it(c3d):
    """CM5: 'add cube box2 0.3 --onto table --side front side' (and 'front face') failed with "add: unexpected 'side'":
    a 'side' or 'face' typed after --side's value is part of it, as 'front side' in one word is."""
    assert c3d("add cube table 1,1,0.8")[0]
    for line, name in (("add cube box2 0.3 --onto table --side front side", "box2"),
                       ("add cube box3 0.3 --onto table --side front face", "box3"),
                       ("add cube box4 0.3 --onto table --side the front side", "box4"),
                       ("add cube box5 0.3 --side front side --onto table --color red", "box5")):
        ok, res = c3d(line)
        assert ok and f"added cube '{name}' 0.3x0.3x0.3m, on the front (-y) of table" in res[-1]["message"], \
            (line, res[-1]["message"])
        lo, hi = c3d.load().bounds(name)
        assert np.allclose(lo, [-0.15, -0.8, 0.25]) and np.allclose(hi, [0.15, -0.5, 0.55]), (line, lo, hi)
    sc = c3d.load()
    assert "side" not in sc.objects and "face" not in sc.objects


def test_add_names_typed_apart_after_onto_get_the_list_line(c3d):
    """Final review F2: 'add cube rail --onto post post_6' said only "size: 'post_6' is not a number or a colour"; a
    range typed apart got a bare "unexpected". Both get the line with commas, as move does."""
    assert c3d("add cube post 0.1,0.1,1; array post 6 0.5,0,0")[0]
    for line, want in (("add cube rail --onto post post_6",
                        "add: a list takes commas: add cube rail --onto post,post_6"),
                       ("add cube r2 0.2 --onto post post_2..post_6",
                        "a list takes commas: add cube r2 0.2 --onto post,post_2..post_6. usage:")):
        ok, res = c3d(line)
        assert not ok and want in res[-1]["message"], (line, res[-1]["message"])
    ok, res = c3d("add cube rail 2.6,0.1,0.1 --onto post,post_6")
    assert ok and "on top of post,post_6 (2 objects, x -0.05..2.55)" in res[-1]["message"], res[-1]["message"]


def test_a_colour_in_the_size_slot_still_gets_the_size_notes(c3d):
    """Review B6: 'add cone nose orange' moved the colour out of the size slot but still counted a size as typed: no
    'no size given: 1 m' or 'wider than' note, and x=, y=, z= were read as where it goes (a 1 m cube)."""
    ok, res = c3d("add sphere head 0.5; add cone nose orange; add cone hat orange --onto head; "
                  "add cube top red x=1.2 y=0.8 z=0.05; add cone orange n5 --onto head")
    assert ok, res
    assert res[1]["message"].endswith("#ff7800 (no size given: 1 m)"), res[1]["message"]
    assert res[2]["message"].endswith("(wider than head under it: 1 m on 0.5 m)"), res[2]["message"]
    assert np.allclose(_dims(c3d.load(), "top"), [1.2, 0.8, 0.05], atol=1e-6) and "as its size" in res[3]["message"]
    assert "wider than head" in res[4]["message"]


def test_a_unit_on_the_last_size_counts_for_each(c3d):
    """Review B5: '120 80 5cm' built a 120 x 80 m box (the unit only on the last number); size reads it as cm each
    (transform._unit_once), and add does too now, saying so."""
    for line, dims in (("add cube c 120 80 5cm", (1.2, 0.8, 0.05)), ("add cube a --size 120 80 5cm", (1.2, 0.8, 0.05)),
                       ("add cube g 120 x 80 x 5cm", (1.2, 0.8, 0.05)), ("add cube h 120x80x5cm", (1.2, 0.8, 0.05)),
                       ("add cylinder f 10 200cm", (0.1, 0.1, 2)), ("add cube k 1.2 0.8 5cm", (0.012, 0.008, 0.05))):
        ok, res = c3d(f"new; {line}")
        name = line.split()[2]
        assert ok and np.allclose(_dims(c3d.load(), name), dims, atol=1e-9), (line, res)
        assert "cm each)" in res[-1]["message"] or "cm each;" in res[-1]["message"], res[-1]["message"]
    ok, res = c3d("new; add cube m 120 80 5 cm; add cube b 2x1x0.5m; add cube d 0,5m")    # (as before, nothing said)
    assert ok and "each" not in " ".join(r["message"] for r in res)
    sc = c3d.load()
    assert np.allclose(_dims(sc, "m"), [1.2, 0.8, 0.05]) and np.allclose(_dims(sc, "b"), [2, 1, 0.5])
    assert np.allclose(_dims(sc, "d"), [0.5, 0.5, 0.5])


def test_onto_a_list_range_or_wildcard_stands_it_on_all_of_them(c3d):
    """Real-model spot check RM7: hydra's fence rail was never placed; '--onto post..post_6' (a list, range or
    wildcard, Scene.pick) stands a part on top of all of them together, centred over them, and says their extent."""
    ok, res = c3d("add cube post 0.1,0.1,1; array post 6 0.5,0,0; add cube rail 2.6,0.1,0.1 --onto post..post_6")
    assert ok and res[-1]["message"] == ("added cube 'rail' 2.6x0.1x0.1m, bottom at z=1 (on top of post..post_6 (6 "
                                         "objects, x -0.05..2.55), centred), top at z=1.1"), res[-1]["message"]
    lo, hi = c3d.load().bounds("rail")
    assert np.allclose(lo, [-0.05, -0.05, 1]) and np.allclose(hi, [2.55, 0.05, 1.1])
    ok, res = c3d("add cube r2 2.6,0.1,0.1 --onto post, post_6; add cube r3 1 --onto post")      # (one name: one)
    assert ok and "(on top of post,post_6 (2 objects, x -0.05..2.55), centred)" in res[0]["message"], res
    assert "bottom at z=1 (on top of post, centred)" in res[1]["message"], res[1]["message"]
    assert np.allclose(c3d.load().bounds("r3")[0][:2], [-0.5, -0.5])                  # (centred on post alone)
    ok, res = c3d("add cone tip 0.1 --onto post..post_6 --side front")       # a face is one object's
    assert not ok and res[-1]["message"].endswith("add: --side front needs one object to go on, and post..post_6 is "
                                                  "6. on post's front: add cone tip 0.1 --onto post --side front")
    ok, res = c3d("add cube r4 2.6,0.1,0.1 --onto post post_6")               # (a list takes commas)
    assert not ok and "a list takes commas: add cube r4 2.6,0.1,0.1 --onto post,post_6. usage:" in res[-1]["message"]
    ok, res = c3d("new; add cube leg 0.05,0.05,0.7 --at 0.55,0.35,0; add cube leg_2 0.05,0.05,0.7 --at -0.55,0.35,0; "
                  "add cube leg_3 0.05,0.05,0.7 --at 0.55,-0.35,0; add cube leg_4 0.05,0.05,0.7 --at -0.55,-0.35,0; "
                  "add cube top 1.2,0.8,0.05 --onto leg*")
    assert ok and "(on top of leg* (4 objects, x -0.58..0.58, y -0.38..0.38), centred), top at z=0.75" \
        in res[-1]["message"], res[-1]["message"]
    lo, hi = c3d.load().bounds("top")
    assert np.allclose((lo + hi)[:2] / 2, [0, 0], atol=1e-9) and np.isclose(lo[2], 0.7)
    ok, res = c3d("add cube t2 1 --onto nothing*")
    assert not ok and "no object matches 'nothing*'" in res[-1]["message"]


def test_onto_reads_the_floor_and_the_object_with_an_article(c3d):
    """Review D9: a tool call's onto 'the ground' or 'the table' said "no object named 'the ground'"."""
    ok, res = c3d("add cube table 1.2,0.8,0.75; add cone nose 0.1 --onto 'the ground' --at 2,0,0; "
                  "add cone hat 0.2 --onto 'the table'; add cone cap 0.2 --onto the table")
    assert ok and "(no object named ground: it stands on the floor, z=0)" in res[1]["message"], res
    assert "(on top of table, centred)" in res[2]["message"] and "(on top of table, centred)" in res[3]["message"]


# ---------------------------------------------------------------- R6 real runs: a flat shape's 0 side (CR1)

@pytest.mark.parametrize("line,name,dims,note", [
    # hydra:1.0 on the stage: 'a square floor plane 4 m wide' made a 4 x 0.001 m sliver ('size raised to ...')
    ("add plane floor 4,0,0 --at 0,0,0", "floor", (4, 4, 0), "(read '4,0,0' as 4x4: a plane's 0 side is taken as the "
                                                             "other)"),
    ("add disc d1 2,0,0", "d1", (2, 2, 0), "(read '2,0,0' as 2x2: a disc's 0 side is taken as the other)"),
    ("add grid g1 0,3,0", "g1", (3, 3, 0), "read '0,3,0' as 3x3: a grid's 0 side is taken as the other"),
    ("add plane p 0 4", "p", (4, 4, 0), "(read '0 4' as 4x4: a plane's 0 side is taken as the other)"),
    ("add plane q --size 4,0,0", "q", (4, 4, 0), "(read '4,0,0' as 4x4"),
    ("add plane p6 0,0,4", "p6", (4, 4, 0), "(read '0,0,4' as 4x4: a plane's sides are the numbers above 0)"),
    ("add plane wall 3,0,2", "wall", (3, 2, 0), "(read '3,0,2' as 3x2: a plane's sides are the numbers above 0)"),
    # stood up, typed as it stands (x wide, y thick, z tall)
    ("add plane w2 4,0,0 --upright", "w2", (4, 0, 4), "(read '4,0,0' as 4x4: a plane's 0 side is taken as the other)"),
    ("add plane w3 4,4,0 --upright", "w3", (4, 0, 4), "(read '4,4,0' as 4x4: a plane's sides are the numbers above 0)"),
    # a flat shape's own flat side of 0 is no raised size; a decimal comma stays one number (0,4 is 0.4; 4,0 is 4)
    ("add plane f0 4,4,0", "f0", (4, 4, 0), None),
    ("add plane w 4,0,3 --upright", "w", (4, 0, 3), None),
    ("add plane floor2 0,4", "floor2", (0.4, 0.4, 0), None),
    ("add plane floor3 4,0", "floor3", (4, 4, 0), None),
])
def test_cr1_a_flat_shape_given_a_0_side_takes_the_other(c3d, line, name, dims, note):
    """A plane, grid or disc with a 0 side is a line, never wanted: its sides are the numbers above 0 (one 0 side is
    the other side), said in a short note; nothing else in the answer changes."""
    ok, res = c3d(line)
    assert ok, res
    msg = res[-1]["message"]
    assert np.allclose(_dims(c3d.load(), name), dims, atol=1e-6), (line, _dims(c3d.load(), name))
    assert "0.001m minimum" not in msg and "for a slab" not in msg, msg
    if note is None:
        assert "(" not in msg.split("bottom at", 1)[1], msg
    else:
        assert note in msg, msg


def test_cr1_size_reads_a_flat_objects_0_side_the_same_way(c3d):
    """'size floor 4,0,0' on a floor plane refused ('0 m would make floor flat along y') and 'size floor 0 4' (two
    numbers typed apart) read as 0,4, a decimal: 0.4 m. A flat object's 0 side is the other side, as add reads it;
    a 0 side with nothing to take is still refused, and the line offered runs as written."""
    ok, res = c3d("add plane floor 2")
    for line, want, note in (("size floor 4,0,0", (4, 4, 0), "floor's 0 side is taken as the other"),
                             ("size floor 0 3", (3, 3, 0), "floor's 0 side is taken as the other"),
                             ("size floor 0,0,5", (3, 3, 0), None),       # (both 0: kept, as -,-,5: F3)
                             ("size floor 0,5", (0.5, 0.5, 0), None)):          # (a decimal comma: one number)
        ok, res = c3d(line)
        assert ok and np.allclose(_dims(c3d.load(), "floor"), want, atol=1e-6), (line, res[-1]["message"])
        assert (note is None) == ("0 side" not in res[-1]["message"] and "above 0" not in res[-1]["message"]), line
        if note:
            assert note in res[-1]["message"] and "z kept" not in res[-1]["message"], res[-1]["message"]
    for setup, line, offered in (("add plane floor 2", "size floor 0,0,0", "size floor -,-,0"),
                                 ("add cube box 1", "size box 0 4", "size box -,-,4"),
                                 ("add cube box 1", "size box 2,0,0", "size box 2,-,-")):
        ok, res = c3d("new; " + setup + "; " + line)
        msg = res[-1]["message"]
        assert not ok and msg.endswith("To keep a side, type -: " + offered), msg
        ok, res = c3d(offered)                                              # (every 0 side kept: it runs)
        assert ok, res[-1]["message"]


# ---------------------------------------------------------------- R6 review: add and size read 0 sides alike (F3)

@pytest.mark.parametrize("numbers,up,want,how", [
    ("4,0,0", False, (4, 4, 0), "0 side is taken as the other"),
    ("4,0,0.1", False, (4, 4, 0), "0 side is taken as the other"),     # (0.1 beside a 4 m side: a thickness)
    ("3,0,2", False, (3, 2, 0), "sides are the numbers above 0"),      # (2 beside 3: a side in the flat one's place)
    ("4,3,0", True, (4, 0, 3), "sides are the numbers above 0"),       # (stood up, typed as it stands: y its flat side)
    ("4,0,0", True, (4, 0, 4), "0 side is taken as the other"),
])
def test_cr1_f3_add_and_size_read_a_flat_shapes_0_sides_alike(c3d, numbers, up, want, how):
    """'add plane floor 4,0,0.1' made a 4 x 0.1 m strip while 'size floor 4,0,0.1' gave 4x4 and a slab line, and on a
    standing plane 'size w 4,3,0' gave 4 x 4 m and the slab line 'add cube w 4,3,4' where add made 4 wide, 3 tall. One
    reader (primitives.zero_sides) for both: a number in the flat side's place at least a quarter of the other side is
    a side, a thinner one a thickness (add's slab note, size's slab line, each line running as written)."""
    flag = " --upright" if up else ""
    ok, res = c3d(f"add plane a {numbers}{flag}; add plane b 2{flag} --at 5,0,0; size b {numbers}")
    assert ok, res[-1]["message"]
    sc = c3d.load()
    assert np.allclose(_dims(sc, "a"), want, atol=1e-6) and np.allclose(_dims(sc, "b"), want, atol=1e-6), \
        (numbers, _dims(sc, "a"), _dims(sc, "b"))
    assert f"a plane's {how}" in res[0]["message"] and f"b's {how}" in res[2]["message"], (res[0], res[2])
    for r, name in ((res[0], "a"), (res[2], "b")):                      # (a thickness typed: the slab, which runs)
        if "for a slab: " in r["message"]:
            line = r["message"].rsplit("for a slab: ", 1)[1].rstrip(")")
            assert line.endswith(f"add cube {name} 4,4,0.1") or line.endswith(f"add cube {name} 4,4,0.1 --at 5,0,0"), \
                line
            ok, res2 = c3d(line)
            assert ok and np.allclose(_dims(c3d.load(), name), (4, 4, 0.1), atol=1e-6), res2[-1]["message"]
    assert ("for a slab" in res[0]["message"]) is (numbers == "4,0,0.1")


def test_cr1_f3_size_keeps_a_flat_objects_sides_when_both_are_0(c3d):
    """'size floor 0,0,0.1' on a 4x4 floor plane with a ball on it shrank the floor to 0.1 x 0.1 m (and 'size wall
    0,0.1,0' a 3x3 standing plane to 0.1 x 0.1). Both sides 0 keep the sides it has, as '-,-,0.1' does, and the
    flat side's number goes to the slab line, which runs: the slab's top where the floor was, the ball on it."""
    ok, res = c3d("add plane floor 4; add sphere ball 0.6 --onto floor; size floor 0,0,0.1")
    msg = res[-1]["message"]
    assert ok and np.allclose(_dims(c3d.load(), "floor"), (4, 4, 0), atol=1e-6), msg
    assert "x and y kept" in msg and msg.endswith("for a slab: delete floor; add cube floor 4,4,0.1 --at 0,0,-0.1)"), \
        msg
    ok, res = c3d(msg.rsplit("for a slab: ", 1)[1].rstrip(")"))
    sc = c3d.load()
    assert ok and np.allclose(sc.bounds(sc.objects["floor"])[1][2], 0, atol=1e-6)
    assert np.allclose(sc.bounds(sc.objects["ball"])[0][2], 0, atol=1e-6)              # (still on top of it)
    ok, res = c3d("new; add plane wall 3 --upright; size wall 0,0.1,0")
    msg = res[-1]["message"]
    assert ok and np.allclose(_dims(c3d.load(), "wall"), (3, 0, 3), atol=1e-6), msg
    assert "x and z kept" in msg and msg.endswith("for a slab: delete wall; add cube wall 3,0.1,3)"), msg
    ok, res = c3d(msg.rsplit("for a slab: ", 1)[1].rstrip(")"))
    assert ok and np.allclose(_dims(c3d.load(), "wall"), (3, 0.1, 3), atol=1e-6), res[-1]["message"]
    ok, res = c3d("new; add cube box 1; size box 0,0,0.1")                  # (a box: as before, the line with -)
    assert not ok and res[-1]["message"].endswith("To keep a side, type -: size box -,-,0.1"), res[-1]["message"]

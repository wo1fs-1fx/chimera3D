"""3D text: fonts, glyph outlines (nonzero union), triangulation with holes, extrusion, layout."""
import time

import numpy as np
import pytest

from chimera3d import geom
from chimera3d.geom import polygon_area, triangulate_polygon
from chimera3d.text import (build_text, clean_loop, glyph_hole_count, load_font, nonzero_union,
                            resolve_font, split_lines)

FONTS = ["regular", "bold", "black"]


def _closed_outward(m):
    assert geom.open_edges(m) == 0, "text mesh is not watertight"
    assert geom.signed_volume(m) > 0, "text faces point inward"
    p = m.positions.astype(np.float64)
    f = m.faces
    area = 0.5 * np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1)
    ok = area > 1e-10
    fn = m.face_normals()
    vn = m.normals[f].mean(axis=1)
    assert (np.einsum("ij,ij->i", fn[ok], vn[ok]) > 0).all(), "normals disagree with winding"


# ---------------------------------------------------------------- command layer

def test_hello_sizes_and_placement(c3d):
    ok, res = c3d("text HELLO")
    assert ok, res
    msg = res[0]["message"]
    assert msg.startswith("added text 'hello' \"HELLO\"") and "5 letters" in msg and "bottom at z=0" in msg
    sc = c3d.load()
    o = sc.objects["hello"]
    lo, hi = sc.bounds(o)
    assert abs(lo[2]) < 1e-5                          # stands on the floor
    assert 1.0 <= hi[2] - lo[2] < 1.05                # cap height 1 (+ round-letter overshoot)
    assert abs(lo[1]) < 1e-5 and abs(hi[1] - 0.2) < 1e-5   # front face y=0, extruded to +Y
    assert abs((lo[0] + hi[0]) / 2) < 1e-4            # centred on x
    assert 3.0 < hi[0] - lo[0] < 5.5
    assert o.meta["text"]["words"] == "HELLO" and o.meta["text"]["size"] == 1.0
    _closed_outward(o.data)
    # the H is exactly the cap height: front faces facing -Y exist
    fn = o.data.face_normals()
    assert (fn[:, 1] < -0.99).sum() > 0 and (fn[:, 1] > 0.99).sum() > 0


def test_letters_face_front_readable(c3d):
    """'L' foot points to +X when seen from the front camera (at -Y looking +Y): not mirrored."""
    ok, res = c3d("text L --name l")
    assert ok, res
    p = c3d.load().objects["l"].data.positions
    bottom = p[p[:, 2] < p[:, 2].min() + 0.05]
    top = p[p[:, 2] > p[:, 2].max() - 0.05]
    assert bottom[:, 0].max() > top[:, 0].max() + 0.2   # the foot sticks out to the right


def test_size_depth_and_color(c3d):
    ok, res = c3d('text "HELLO WORLD" --size 0.5 --depth 0.1 --color gold --name hw')
    assert ok, res
    sc = c3d.load()
    lo, hi = sc.bounds("hw")
    assert 0.5 <= hi[2] - lo[2] < 0.53 and abs(hi[1] - lo[1] - 0.1) < 1e-5
    m = sc.materials[sc.objects["hw"].materials[0]]
    assert m.use_vertex_colors is False


def test_multiline_and_align(c3d):
    ok, res = c3d('text "AB|CD" --name t2; text "A\\nB" --name t3; text "Wide line|x" --align left --name t4')
    assert ok, res
    sc = c3d.load()
    assert sc.objects["t2"].meta["text"]["lines"] == 2
    assert sc.objects["t3"].meta["text"]["lines"] == 2
    lo, hi = sc.bounds("t2")
    assert hi[2] - lo[2] > 2.0                         # two lines stacked
    assert "2 lines" in res[0]["message"]
    # left aligned: both lines start at x=0 (the default anchor)
    p = sc.world_positions(sc.objects["t4"])
    z_mid = (p[:, 2].min() + p[:, 2].max()) / 2
    upper, lower = p[p[:, 2] > z_mid], p[p[:, 2] < z_mid]
    assert abs(upper[:, 0].min()) < 0.05 and abs(lower[:, 0].min()) < 0.05


def test_accents_digits_symbols(c3d):
    ok, res = c3d('text "O B 8 @ % é 0123456789 ÀÉÎÕÜ ç ñ ß €" --name sym')
    assert ok, res
    assert "skipped" not in res[0]["message"]
    _closed_outward(c3d.load().objects["sym"].data)
    font, _ = load_font("bold")
    e, _ = build_text("e", font)
    ea, _ = build_text("é", font)
    assert ea.positions[:, 2].max() > e.positions[:, 2].max() + 0.1   # the accent sits above


def test_reedit_keeps_settings_and_place(c3d):
    ok, res = c3d("text HELLO --name t --size 2 --align left --at 1,0,0; text WORLD --name t")
    assert ok, res
    assert res[1]["message"].startswith("updated text 't'")
    sc = c3d.load()
    assert len([o for o in sc.objects.values() if o.kind == "mesh"]) == 1
    o = sc.objects["t"]
    assert o.meta["text"]["words"] == "WORLD" and o.meta["text"]["size"] == 2.0
    assert o.meta["text"]["align"] == "left"
    lo, hi = sc.bounds(o)
    assert abs(lo[0] - 1.0) < 0.05 and abs(lo[2]) < 1e-5 and hi[2] - lo[2] > 1.9
    # moved objects stay where they were moved to
    o.location = (o.location[0] + 5, o.location[1], o.location[2])
    sc.save(c3d.scene_path)
    ok, res = c3d("text NEW --name t")
    assert ok, res
    lo2, _ = c3d.load().bounds("t")
    assert abs(lo2[0] - 6.0) < 0.05


def test_font_choices_and_fallback(c3d):
    ok, res = c3d("text Hi --font regular --name a; text Hi --font black --name b; text Hi --font heavy --name c; "
                  "text Hi --font NoSuchFont12345 --name d")
    assert ok, res
    assert "Inter Regular" in res[0]["message"] and "Inter Black" in res[1]["message"]
    assert "not found, used Inter Bold" in res[3]["message"]
    sc = c3d.load()
    assert sc.objects["c"].meta["text"]["font_label"] == "Inter Black"
    path, num, label, note = resolve_font("Inter-Bold")
    assert label == "Inter Bold" and note == ""


def test_font_file_path(c3d, tmp_path):
    import os
    import shutil
    from chimera3d.text import FONT_DIR
    dst = tmp_path / "MyFont.ttf"
    shutil.copy(os.path.join(FONT_DIR, "Inter-Black.ttf"), dst)
    ok, res = c3d(f'text Hi --font "{dst}" --name f')
    assert ok, res
    assert c3d.load().objects["f"].meta["text"]["font_label"] == "MyFont.ttf"


def test_bevel(c3d):
    font, _ = load_font("bold")
    plain, _ = build_text("HOB8", font, 1.0, 0.2, 0.0)
    bev, info = build_text("HOB8", font, 1.0, 0.2, 0.03)
    _closed_outward(bev)
    assert bev.n_faces > plain.n_faces
    assert geom.signed_volume(bev) < geom.signed_volume(plain)
    p = bev.positions
    front = p[np.abs(p[:, 1]) < 1e-6]                  # the front cap is inset by the bevel
    assert front[:, 0].min() > p[:, 0].min() + 0.02
    # chamfer normals lean toward the camera
    fn = bev.face_normals()
    assert ((fn[:, 1] < -0.5) & (fn[:, 1] > -0.9)).sum() > 0
    ok, res = c3d("text Bevel --bevel 5 --name bv")
    assert ok and "bevel limited" in res[0]["message"]
    _closed_outward(c3d.load().objects["bv"].data)


def test_flat_text():
    font, _ = load_font("bold")
    m, info = build_text("Flat 8", font, 1.0, 0.0)
    assert info["depth"] == 0.0
    assert np.allclose(m.face_normals()[:, 1], -1, atol=1e-6)


def test_errors(c3d):
    ok, res = c3d('text "   "')
    assert not ok and "needs some words" in res[-1]["message"]
    ok, res = c3d('text "☕☕"')
    assert not ok and "nothing to draw" in res[-1]["message"]
    ok, res = c3d('text "café ☕"')
    assert ok and "skipped ☕" in res[-1]["message"]


def test_reserved_name(c3d):
    ok, res = c3d("text Hi --name MX_title")
    assert ok, res
    assert not any(n.startswith("MX_") for n in c3d.load().objects)


# ---------------------------------------------------------------- outlines

@pytest.mark.parametrize("font_name", FONTS)
def test_holes_counted(font_name):
    font, _ = load_font(font_name)
    want = {"O": 1, "B": 2, "8": 2, "A": 1, "D": 1, "R": 1, "P": 1, "%": 2, "e": 1, "é": 1, "H": 0, "L": 0}
    got = {ch: glyph_hole_count(font, ch) for ch in want}
    assert got == want


def test_union_merges_overlapping_strokes():
    """Inter draws A as two crossing contours; the union has 1 outline with 1 counter."""
    font, _ = load_font("bold")
    regs = font.regions(font.glyph("A"))
    assert len(regs) == 1 and len(regs[0]) == 2
    outer, hole = regs[0]
    assert polygon_area(outer) > 0 > polygon_area(hole)
    # two overlapping squares -> one L-free outline with area of the union
    a = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)
    b = a + 1.0
    loops = nonzero_union([a, b], 1e-9)
    assert len(loops) == 1 and abs(polygon_area(loops[0]) - 7.0) < 1e-9
    # same-direction nested square is redundant, opposite-direction one is a hole
    inner = np.array([[0.5, 0.5], [1.5, 0.5], [1.5, 1.5], [0.5, 1.5]], float)
    assert len(nonzero_union([a, inner], 1e-9)) == 1
    holes = nonzero_union([a, inner[::-1]], 1e-9)
    assert sorted(round(polygon_area(l), 6) for l in holes) == [-1.0, 4.0]


@pytest.mark.parametrize("font_name", FONTS)
def test_triangulation_exact_for_ascii_and_latin(font_name):
    font, _ = load_font(font_name)
    chars = [chr(c) for c in range(33, 127)] + list("ÀÉÎÕÜçñßøæœ€£¥©®™@&")
    for ch in chars:
        gn = font.glyph(ch)
        if gn is None:
            continue
        for reg in font.regions(gn):
            tri = triangulate_polygon(reg[0], reg[1:])
            V = np.concatenate(reg)
            a = V[tri]
            ta = 0.5 * ((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) -
                        (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0]))
            poly = polygon_area(reg[0]) + sum(polygon_area(h) for h in reg[1:])
            assert (ta >= -1e-9 * poly).all(), f"{ch}: flipped triangle"
            assert abs(ta.sum() - poly) <= 1e-7 * poly, f"{ch}: area {ta.sum()} vs {poly}"


def test_watertight_all_fonts():
    for name in FONTS:
        font, _ = load_font(name)
        for bevel in (0.0, 0.02):
            m, _ = build_text("AaBbGg 0123456789 @%&$ éÉçñ", font, 1.0, 0.25, bevel)
            _closed_outward(m)


# ---------------------------------------------------------------- triangulator edge cases

def _tri_area(V, T):
    a = V[T]
    return 0.5 * ((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) -
                  (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0]))


def test_triangulate_polygon_cases():
    sq = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], float)
    h1 = np.array([[1, 1], [2, 1], [2, 2], [1, 2]], float)
    h2 = np.array([[2.5, 2.5], [3.5, 2.5], [3.5, 3.5], [2.5, 3.5]], float)
    for outer, holes, want in [(sq, [], 16), (sq[::-1], [], 16), (sq, [h1], 15), (sq, [h1[::-1], h2], 14),
                               (np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], float), [], 3),
                               (np.array([[0, 0], [1, 0], [2, 0], [2, 2], [0, 2], [0, 1]], float), [], 4)]:
        T = triangulate_polygon(outer, holes)
        V = np.concatenate([outer] + list(holes))
        ta = _tri_area(V, T)
        assert (ta >= -1e-12).all() and abs(ta.sum() - want) < 1e-9
    assert len(triangulate_polygon(np.zeros((2, 2)))) == 0
    # holes touching the outer boundary: mid-edge (T-junction) and at an outer vertex
    touch = np.array([[2, 0.0], [3, 1], [2, 2], [1, 1]], float)[::-1]
    corner = np.array([[0, 0.0], [1, 1], [0, 2]], float)
    for hole, want in ((touch, 14.0), (corner, 15.0), (corner[::-1], 15.0)):
        T = triangulate_polygon(sq, [hole])
        ta = _tri_area(np.concatenate([sq, hole]), T)
        assert (ta >= -1e-12).all() and abs(ta.sum() - want) < 1e-9, (hole, ta)


def test_clean_loop_drops_junk():
    p = np.array([[0, 0], [1, 0], [1, 0], [2, 0], [2, 1], [2, 2], [1.5, 2], [0, 2]], float)
    c = clean_loop(p, 1e-9)
    assert len(c) == 4 and abs(polygon_area(c) - 4) < 1e-12
    assert clean_loop(np.array([[0, 0], [1, 1], [2, 2]], float), 1e-9) is None


def test_kerning_and_lines():
    font, _ = load_font("bold")
    av = font.kern(font.glyph("A"), font.glyph("V"))
    assert av < 0                                   # Inter kerns AV
    assert split_lines("a|b\\nc\nd") == ["a", "b", "c", "d"]


def test_speed():
    font, _ = load_font("black")
    words = "The quick brown fox jumps over the lazy dog 0123456789! " * 2
    t0 = time.time()
    m, info = build_text(words, font, 1.0, 0.2, 0.02)
    assert time.time() - t0 < 4.0
    assert info["glyphs"] > 80 and m.n_faces > 10000


# ---------------------------------------------------------------- review regressions

def test_size_sign_zero_and_tiny_dims(c3d):
    """--size -2 used to give 1 mm letters silently; --size 0 printed '0x0.2x0m'."""
    ok, res = c3d("text Hi --size -2 --name neg; text Hi --size 0 --name tiny; text Hi --depth -0.3 --name nd")
    assert ok, res
    sc = c3d.load()
    lo, hi = sc.bounds("neg")
    assert 2.0 <= hi[2] - lo[2] < 2.1
    assert "size raised to the 0.001m minimum" in res[1]["message"]
    assert "0x0.2x0m" not in res[1]["message"] and "0.00119x0.2x0.00101m" in res[1]["message"]
    lo, hi = sc.bounds("nd")
    assert abs((hi - lo)[1] - 0.3) < 1e-6                 # negative depth read as its size
    ok, res = c3d("text Hi --bevel 0.05 --depth 0 --name flat")
    assert ok and "no bevel on flat text" in res[0]["message"]


def test_rebuild_says_what_it_drops(c3d):
    ok, res = c3d("text Hi --name t; gradient t red blue; text Bye --name t")
    assert ok, res
    assert "old vertex colours cleared" in res[2]["message"]
    sc = c3d.load()
    sc.objects["t"].scale = (2.0, 2.0, 2.0)
    sc.save(c3d.scene_path)
    ok, res = c3d("text Again --name t --size 0.5")
    assert ok and "object scale 2 also applies" in res[0]["message"]


def test_reserved_word_name(c3d):
    ok, res = c3d("text Hi --name all")
    assert ok and "means every object" in res[0]["message"]
    assert "all" not in c3d.load().objects


def test_edit_without_retyping_words(c3d):
    ok, res = c3d("text HELLO --name title; text --name title --size 2 --color gold")
    assert ok, res
    assert res[1]["message"].startswith("updated text 'title' \"HELLO\"")
    sc = c3d.load()
    lo, hi = sc.bounds("title")
    assert 2.0 <= hi[2] - lo[2] < 2.1 and sc.objects["title"].meta["text"]["words"] == "HELLO"
    ok, res = c3d("add cube; text --name cube")
    assert not ok and "not a text object" in res[-1]["message"]
    ok, res = c3d("text")
    assert not ok and "needs some words" in res[-1]["message"]


def test_rebuild_says_when_mesh_edits_are_replaced(c3d):
    ok, res = c3d("text HI --name title; subdivide title; text BYE --name title; text AGAIN --name title")
    assert ok, res
    assert "earlier mesh edits such as decimate or noise were replaced" in res[2]["message"]
    assert "earlier mesh edits" not in res[3]["message"]


def test_family_name_picks_the_body_weight():
    """'Hiragino Sans' used to resolve to W0, its thinnest face."""
    from chimera3d.text import _style_rank
    order = sorted(["W0", "Bold", "Thin Italic", "W3", "Light", "Regular", "Medium", "Italic"], key=_style_rank)
    assert order[:3] == ["Regular", "Medium", "W3"] and order[-1] == "Thin Italic"
    assert _style_rank("W3") < _style_rank("W0") < _style_rank("Light")


# ---------------------------------------------------------------- phase 3 fixes

def test_k24_names_drop_apostrophes(c3d):
    """LET'S GO was named let_s_go."""
    from chimera3d.ops.text3d import _slug
    ok, res = c3d("text LET'S GO; text \"DON'T STOP\"; text it’s on; text ROCK'N'ROLL")
    assert ok, res
    sc = c3d.load()
    assert {"lets_go", "dont_stop", "its_on", "rocknroll"} <= set(sc.objects)
    assert res[0]["message"].startswith("added text 'lets_go' \"LET'S GO\"")
    assert _slug("Y’ALL ʼBOUT IT") == "yall_bout_it" and _slug("'''") == "text"
    ok, res = c3d("fit lets_go 2")
    assert ok, res


def test_words_ending_in_a_length_and_thick_or_tall_set_that_option(c3d):
    """'text Chimera 20cm thick' made the 16 letters 'Chimera 20cm thick'."""
    ok, res = c3d("text Chimera 20cm thick; text \"BASS DROP\" 50 cm tall; text TOP 10M DEEP; text CREW 100 deep; "
                  "text Hi 20cm thick --depth 0.1 --name typed")
    assert ok, res
    sc = c3d.load()
    assert sc.objects["chimera"].meta["text"]["words"] == "Chimera" and "read '20cm thick' as --depth 0.2" in \
        res[0]["message"]
    lo, hi = sc.bounds("chimera")
    assert abs((hi - lo)[1] - 0.2) < 1e-6
    lo, hi = sc.bounds("bass_drop")
    assert 0.5 <= hi[2] - lo[2] < 0.53                                   # 50 cm letters
    assert sc.objects["top_10m_deep"].meta["text"]["words"] == "TOP 10M DEEP"   # capitals: display text
    assert sc.objects["crew_100_deep"].meta["text"]["words"] == "CREW 100 deep"  # no unit: words
    assert sc.objects["typed"].meta["text"]["words"] == "Hi 20cm thick"       # --depth typed: words


def test_a_colour_or_size_after_quoted_words_is_no_letter(c3d):
    """'text "BASS DROP" gold' made the letters BASS DROP gold; one quoted token with a space, then plain option
    words: --color and --size (letter height), with a note. Unquoted words stay letters."""
    from chimera3d.scene import parse_color
    ok, res = c3d('text "BASS DROP" gold')
    assert ok and "'bass_drop' \"BASS DROP\"" in res[0]["message"] and "read 'gold' as --color gold" in \
        res[0]["message"], res
    ok, res = c3d('text "LET\'S GO" red 10cm')
    assert ok and "read 'red' as --color red, '10cm' as --size 0.1" in res[0]["message"], res
    sc = c3d.load()
    assert sc.objects["lets_go"].meta["text"]["words"] == "LET'S GO" and \
        abs(sc.objects["lets_go"].meta["text"]["size"] - 0.1) < 1e-9
    ok, res = c3d("text BASS DROP gold")                             # unquoted: all letters, as before
    assert ok and '"BASS DROP gold"' in res[0]["message"]
    ok, res = c3d('text "BASS DROP" tonight')                       # a word that is no option: letters
    assert ok and '"BASS DROP tonight"' in res[0]["message"]


# ---------------------------------------------------------------- bench R5: glowing letters

def _mat_of(sc, name):
    return sc.materials[sc.objects[name].materials[0]]


def _hex_of(m):
    from chimera3d.scene import color_to_hex
    return color_to_hex(m.color)


def test_glow_makes_glowing_letters(c3d):
    """R5 text (hydra, qwen3:4b): 'text HELLO --size 0.4 --color hotpink' was all they ran: no glow."""
    from chimera3d.scene import parse_color
    ok, res = c3d("text HELLO --size 0.4 --color hotpink --glow")
    assert ok, res
    msg = res[0]["message"]
    assert msg.startswith("added text 'hello' \"HELLO\" in glowing hotpink (#ff1493): ") and res[0]["data"]["glow"]
    m = _mat_of(c3d.load(), "hello")
    assert m.preset == "neon" and m.emission_strength == 10
    assert np.allclose(m.emission, parse_color("hotpink")[:3], atol=1e-6)
    assert np.allclose(m.color[:3], parse_color("hotpink")[:3], atol=1e-6)
    ok, res = c3d("text HI --color 'hot pink' --glow yes --name hp")
    assert ok and "in glowing hot pink (#ff1493)" in res[0]["message"], res


def test_glow_without_a_colour_an_edit_and_glow_off(c3d):
    ok, res = c3d("text HELLO --glow")
    assert ok and "\"HELLO\" in glowing #ff10f0: " in res[0]["message"], res        # neon's own pink
    ok, res = c3d("text HI --name t --color gold; text --name t --glow")
    assert ok and res[1]["message"].startswith("updated text 't' \"HI\" in glowing #d4af37: "), res
    m = _mat_of(c3d.load(), "t")
    assert m.preset == "neon" and m.emission_strength == 10 and _hex_of(m) == "#d4af37"   # its own colour
    ok, res = c3d("text --name t --no-glow")
    assert ok and res[0]["message"].endswith("(glow off: matte)") and not res[0]["data"]["glow"], res
    m = _mat_of(c3d.load(), "t")
    assert m.preset == "matte" and m.emission_strength == 0 and _hex_of(m) == "#d4af37"    # the colour stays
    ok, res = c3d("text --name t --no-glow --color red")       # letters that do not glow: just the colour
    assert ok and "glow off" not in res[0]["message"] and "in red (#e01b24)" in res[0]["message"], res


def test_glow_survives_a_rebuild_and_a_new_colour(c3d):
    ok, res = c3d("text A --name t --glow --color cyan; text B --name t; text --name t --color red")
    assert ok, res
    assert "glowing" not in res[1]["message"]                  # nothing about the colour typed: said nothing
    assert "in glowing red (#e01b24)" in res[2]["message"]     # a new colour on glowing letters: they glow in it
    m = _mat_of(c3d.load(), "t")
    assert m.preset == "neon" and _hex_of(m) == "#e01b24" and m.emission_strength == 10
    assert "glow" not in c3d.load().objects["t"].meta["text"]          # (the material keeps it, not the settings)


def test_glow_words_stay_letters_unless_after_quoted_words(c3d):
    ok, res = c3d("text GLOW; text HELLO glowing")
    assert ok, res
    sc = c3d.load()
    assert sc.objects["glow"].meta["text"]["words"] == "GLOW" and not sc.objects["glow"].materials
    assert sc.objects["hello_glowing"].meta["text"]["words"] == "HELLO glowing"      # unquoted: letters
    ok, res = c3d('text "BASS DROP" glowing pink; text "NIGHT SHIFT" neon; text "BIG GLOW" GLOW')
    assert ok, res
    assert "\"BASS DROP\" in glowing pink (#ff6eb4)" in res[0]["message"]
    assert "read 'glowing' as --glow, 'pink' as --color pink" in res[0]["message"]
    assert "in glowing #ff10f0" in res[1]["message"] and "read 'neon' as --glow" in res[1]["message"]
    sc = c3d.load()
    assert _mat_of(sc, "bass_drop").preset == "neon" and _mat_of(sc, "night_shift").preset == "neon"
    assert sc.objects["big_glow_glow"].meta["text"]["words"] == "BIG GLOW GLOW"         # capitals: letters
    from chimera3d import registry as R
    from chimera3d.cli import load_commands
    load_commands()
    assert "[--color color] [--glow]" in R.COMMANDS["text"].usage()
    assert "glow: the letters glow in their colour (the neon look)" in R.COMMANDS["text"].help()


def test_a_colour_after_glow_is_its_colour(c3d):
    """Review E4: 'text HELLO --size 0.4 --glow hotpink' wrote the letters 'HELLO hotpink' in neon's pink, and
    '--glow=hotpink' said 'use true or false'. A colour typed right after --glow (or as its value) is the colour;
    --neon and --emissive read as --glow."""
    ok, res = c3d("text HELLO --size 0.4 --glow hotpink")
    msg = res[0]["message"]
    assert ok and msg.startswith("added text 'hello' \"HELLO\" in glowing hotpink (#ff1493): ") and \
        msg.endswith("(read 'hotpink' after --glow as --color hotpink)"), msg
    ok, res = c3d("text HI --glow=hot-pink --name a; text HI --glow hot pink --name b; text HI --neon --name c; "
                  "text HI --emissive pink --name d")
    assert ok and all("glowing" in r["message"] for r in res), res
    assert "in glowing hot-pink (#ff1493)" in res[0]["message"] and "in glowing hotpink (#ff1493)" in res[1]["message"]
    assert "read --neon as --glow" in res[2]["message"] and "in glowing pink (#ff6eb4)" in res[3]["message"]
    sc = c3d.load()
    assert [sc.objects[n].meta["text"]["words"] for n in "abcd"] == ["HI"] * 4
    ok, res = c3d("text GO --glow GOLD --name e")                  # (capitals: display text, as typed)
    assert ok and c3d.load().objects["e"].meta["text"]["words"] == "GO GOLD"


def test_a_glow_word_after_quoted_words_is_read_with_glow_typed_too(c3d):
    """Final review C13: with --glow typed, 'glowing' after the quoted words was letters again, and the colour after it
    too: "BASS DROP glowing pink" in 19 letters. --glow and 'glowing' say the same; --no-glow keeps them letters."""
    ok, res = c3d('text "BASS DROP" glowing pink --glow --name a; text "BASS DROP" neon pink --glow --name b; '
                  'text "BASS DROP" --glow glowing pink --name c')
    assert ok, res
    for r in res:
        assert '"BASS DROP" in glowing pink (#ff6eb4)' in r["message"] and "8 letters" in r["message"], r["message"]
    sc = c3d.load()
    assert all(sc.objects[n].meta["text"]["words"] == "BASS DROP" for n in "abc")
    ok, res = c3d('text "BASS DROP" glowing pink --no-glow --name d')
    assert ok and c3d.load().objects["d"].meta["text"]["words"] == "BASS DROP glowing pink", res

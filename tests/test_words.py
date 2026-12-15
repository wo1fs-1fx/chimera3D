"""Tests for chimera3d/words.py (plain words -> canonical command lines) and the ask command's dry run."""
import json
import os
import re
import shlex

import numpy as np
import pytest

from chimera3d import run, words as W

ROCK = "add cube rock 1"
TWO = "add cube rock 1; add cone tree 1"
SCAN = "add sphere ball 1; sample ball 2000 --name scan; delete ball"
TEXT = "text WRAITH"


def _scene(tmp_path, setup, name="scene.c3d"):
    path = str(tmp_path / name)
    if setup:
        ok, res = run(setup, scene=path)
        assert ok, res[-1]["message"]
    return path


def dry(tmp_path, setup, words, extra=""):
    """The lines `ask <words> --dry` prints for a scene made by `setup`."""
    path = _scene(tmp_path, setup)
    ok, res = run(f"ask {shlex.quote(words)} --dry {extra}", scene=path)
    assert ok, res[-1]["message"]
    return res[-1]["data"]["lines"]


def png(tmp_path, name="cat.png"):
    from PIL import Image
    p = tmp_path / name
    Image.new("RGB", (8, 8), (200, 40, 40)).save(p)
    return str(p)


# ---------------------------------------------------------------------------------------------- phrasings
# (scene, words, the canonical lines ask chooses)
PHRASES = [
    # decimate
    (ROCK, "make it half the triangles", ["decimate rock 0.5"]),
    (ROCK, "decimate it to 5k triangles", ["decimate rock 5000"]),
    (ROCK, "reduce the polycount to 20,000", ["decimate rock 20000"]),
    (ROCK, "cut the triangles by 30%", ["decimate rock 0.7"]),
    (ROCK, "keep 25% of the polygons", ["decimate rock 0.25"]),
    (ROCK, "make it a quarter of the triangles", ["decimate rock 0.25"]),
    (ROCK, "10x fewer faces", ["decimate rock 0.1"]),
    (ROCK, "simplify it", ["decimate rock 0.5"]),
    (ROCK, "make it low poly", ["lowpoly rock"]),
    (ROCK, "low poly 2000 triangles", ["lowpoly rock 2000"]),
    (ROCK, "decimate 0.3", ["decimate rock 0.3"]),                     # a command line, object filled in
    # size
    (ROCK, "2 metres tall", ["fit rock 2 height"]),
    (ROCK, "make it 50 cm wide", ["fit rock 0.5 width"]),
    (ROCK, "resize it to 180 cm", ["fit rock 1.8"]),
    (ROCK, "6 ft tall", ["fit rock 1.8288 height"]),
    (ROCK, "longest side 3 m", ["fit rock 3"]),
    (ROCK, "make it two metres long", ["fit rock 2"]),
    (ROCK, "twice as big", ["scale rock 2"]),
    (ROCK, "half the size", ["scale rock 0.5"]),
    (ROCK, "scale it by 150%", ["scale rock 1.5"]),
    (ROCK, "make it a bit smaller", ["scale rock 0.8"]),
    (ROCK, "stretch it along z by 2", ["scale rock 1,1,2"]),
    # turning
    (ROCK, "rotate it 45 degrees around x", ["rotate rock x 45"]),
    (ROCK, "turn it 90° clockwise", ["rotate rock z -90"]),
    (ROCK, "spin it half a turn", ["rotate rock z 180"]),
    (ROCK, "turn it upside down", ["rotate rock y 180"]),        # about the axis it faces along: it keeps facing -y
    (ROCK, "rotate 90 on z and 45 on x", ["rotate rock z 90", "rotate rock x 45"]),
    (ROCK, "it's y-up", ["upaxis rock y"]),
    (ROCK, "the front faces +x", ["face rock x"]),
    # colour and looks
    (ROCK, "make it red", ["color rock red"]),
    (ROCK, "paint it #ff8800", ["color rock #ff8800"]),
    (ROCK, "light blue", ["color rock lightblue"]),             # the core's name (#add8e6, CSS)
    (ROCK, "turn it dark green", ["color rock darkgreen"]),
    (ROCK, "shiny red", ["material rock glossy red"]),
    (ROCK, "neon pink and glowing", ["material rock neon pink"]),
    (ROCK, "chrome finish", ["material rock chrome"]),
    (ROCK, "metallic gold", ["material rock gold"]),
    (ROCK, "gradient from red at the bottom to blue at the top", ["gradient rock red blue"]),
    (ROCK, "fade from purple to cyan left to right", ["gradient rock purple cyan --axis x"]),
    (ROCK, "black background", ["world black"]),
    (ROCK, "club lights", ["lights club"]),
    # placing
    (ROCK, "center it", ["center rock"]),
    (ROCK, "stand it on the floor", ["ground rock"]),
    (ROCK, "centre it on the ground", ["center rock xy", "ground rock"]),
    (ROCK, "move it up 50 cm", ["move rock 0,0,0.5"]),
    (ROCK, "move it 2 m left", ["move rock -2,0,0"]),
    (ROCK, "move it to 0,0,1", ["move rock --to 0,0,1"]),
    (ROCK, "move it to 1,2,3 and make it red", ["move rock --to 1,2,3", "color rock red"]),
    # mesh edits
    (ROCK, "smooth it 5 times", ["smooth rock 5"]),
    (ROCK, "subdivide it twice", ["subdivide rock 2"]),
    (ROCK, "fill the holes", ["fill-holes rock"]),
    (ROCK, "flip the normals", ["normals rock flip"]),
    (ROCK, "flat shading", ["normals rock flat"]),
    (ROCK, "mirror it on y", ["mirror rock y"]),
    (ROCK, "give it a thickness of 2 cm", ["solidify rock 0.02"]),
    (ROCK, "add some noise", ["noise rock"]),
    (ROCK, "clean it up", ["clean rock"]),
    # text and shapes (words only)
    ("", 'make 3d text that says "DROP THE BASS" in neon green', ['text "DROP THE BASS" --color neongreen']),
    ("", "make 3d text that says WRAITH", ["text WRAITH"]),
    ("", "3d text WRAITH in gold, 1 metre tall", ["text WRAITH --color gold", "fit wraith 1 height"]),
    ("", "add a red sphere 50 cm wide", ["add sphere --size 0.5 --color red"]),
    ("", "make a 2 metre cube", ["add cube --size 2"]),
    ("", "add a donut", ["add torus"]),
    ("", "3d text that says hello world in white, then make it 2 m wide and export for mixxer",
     ['text "hello world" --color white', "fit hello_world 2 width", "export hello_world mixxer"]),
    # exports
    (ROCK, "export for mixxer", ["export rock mixxer"]),
    (ROCK, "convert to obj", ["export rock --format obj"]),
    (ROCK, "as the smallest file", ["export rock"]),
    (ROCK, "for blender with draco", ["export rock blender --draco"]),
    (ROCK, "save it as a ply for the web", ["export rock web --format ply"]),
    (ROCK, "make it red for my edm visual", ["color rock red", "export rock mixxer"]),
    (ROCK, "make it half the triangles and 2 metres tall, red, export for mixxer",
     ["decimate rock 0.5", "fit rock 2 height", "color rock red", "export rock mixxer"]),
    # points
    (SCAN, "remove stray points", ["denoise scan"]),
    (SCAN, "downsample to 50k points", ["downsample scan 50000"]),
    (SCAN, "point size 5 mm", ["pointsize scan 0.005"]),
    (SCAN, "turn the points into a mesh", ["points-to-mesh scan"]),
    # several objects
    (TWO, "make the rock red and the tree blue", ["color rock red", "color tree blue"]),
    (TWO, "decimate everything to 50%", ["decimate all 0.5"]),
    (TWO, "decimate it to 38 triangles", ["decimate all 38"]),           # 38 in all (decimate shares a count out)
    (TWO, "delete the tree", ["delete tree"]),
    # longer and messier requests
    (ROCK, "make the file smaller for mixxer", ["export rock mixxer"]),
    (ROCK, "reduce triangles by half, rotate 180 degrees around z axis, scale 2x",
     ["decimate rock 0.5", "rotate rock z 180", "scale rock 2"]),
    (ROCK, "Decimate to 50%, then center + ground, finally export as GLB",
     ["decimate rock 0.5", "center rock xy", "ground rock", "export rock --format glb"]),
    (ROCK, "put it on the ground and give it a gold metallic look", ["ground rock", "material rock gold"]),
    (ROCK, "turn it 45 degrees to the right", ["rotate rock z -45"]),
    (ROCK, "make a copy 2 m to the right", ["duplicate rock --offset 2,0,0"]),
    (ROCK, "colour: #12abef", ["color rock #12abef"]),
    (TWO, "move the rock up 1 m and the tree left 2 m", ["move rock 0,0,1", "move tree -2,0,0"]),
    (TWO, "paint everything white", ["color all white"]),
    (TWO, "join them into one object", ["join all"]),
    ("", "make the word DROP in 3D, chrome, 50 cm tall", ["text DROP", "material drop chrome", "fit drop 0.5 height"]),
    ("", "title: NIGHT DRIVE in bold font with rounded edges", ['text "NIGHT DRIVE" --bevel 0.02 --font bold']),
    ("", "a torus and a cone", ["add torus", "add cone"]),
    (SCAN, "make the dots 3 mm", ["pointsize scan 0.003"]),
    (SCAN, "keep only 20% of the points", ["downsample scan 20%"]),
    (SCAN, "clean up the point cloud and make it mixxer ready", ["denoise scan", "export scan mixxer"]),
    # command lines as they are, questions about the scene
    (ROCK, "c3d decimate rock 0.3; rotate rock z 90", ["decimate rock 0.3", "rotate rock z 90"]),
    (ROCK, "paint rock blue", ["color rock blue"]),
    (ROCK, "how many triangles does it have?", ["info"]),
    # review fixes (2026-12-06): growing by a share grows, shrinking and size words scale (not decimate)
    (ROCK, "grow it by 20%", ["scale rock 1.2"]),
    (ROCK, "enlarge it by 50%", ["scale rock 1.5"]),
    (ROCK, "scale it down by 2", ["scale rock 0.5"]),
    (ROCK, "scale it up 3x", ["scale rock 3"]),
    (ROCK, "shrink it by 50%", ["scale rock 0.5"]),
    (ROCK, "reduce the size by 30%", ["scale rock 0.7"]),
    (ROCK, "reduce its size to half", ["scale rock 0.5"]),
    (ROCK, "reduce the file size", ["export rock"]),
    (ROCK, "make it 2 times taller", ["scale rock 1,1,2"]),             # taller: the height only
    (ROCK, "rotate it -30 degrees on the y axis", ["rotate rock y -30"]),
    # 3D text keeps mixed case whole; a size after it is not part of it
    ("", "make 3d text that says Hello", ["text Hello"]),
    ("", "3d text that says DJ Wraith in gold", ['text "DJ Wraith" --color gold']),
    ("", "3d text that says Wraith, 2 m wide", ["text Wraith", "fit wraith 2 width"]),
    ("", "make the text WRAITH 2m tall", ["text WRAITH --size 2"]),
    ("", "WRAITH in 3d letters", ["text WRAITH"]),
    ("", '"WRAITH" in gold', ["text WRAITH --color gold"]),
    ("", "write WRAITH in chrome letters", ["text WRAITH", "material wraith chrome"]),
    # words about a text that is there are edits of it, not new text
    (TEXT, "make the letters red", ["color wraith red"]),
    (TEXT, "rotate the text 90 degrees", ["rotate wraith z 90"]),
    (TEXT, "make the text bigger", ["scale wraith 1.5"]),
    (TEXT, "change the text to NIGHT", ["text NIGHT --name wraith"]),
]


@pytest.mark.parametrize("setup,words,want", PHRASES, ids=[p[1][:40] for p in PHRASES])
def test_phrasings(tmp_path, setup, words, want):
    assert dry(tmp_path, setup, words) == want


def test_there_are_many_phrasings():
    assert len(PHRASES) >= 40


# ---------------------------------------------------------------------------------------------- photo runs

@pytest.mark.parametrize("words,want", [
    ("turn this photo into a point cloud",
     ['photo {img} points --name cat', 'export {out}/cat__points.glb web --obj cat']),
    ("gaussian splats with 100k points, keep the background",
     ['photo {img} splats --name cat --points 100000 --keep-background', 'export {out}/cat__splat.spz --obj cat']),
    ("a flatter depth mesh for mixxer",
     ['photo {img} mesh --name cat --depth 0.5', 'export {out}/cat__mesh.glb mixxer --obj cat']),
    ("I want a visual for my EDM song",
     ['photo {img} mesh --name cat', 'export {out}/cat__mesh.glb mixxer --obj cat']),
    ("points and splats, high detail, with moge",
     ['photo {img} all --name cat --detail high --model moge', 'export {out}/cat__points.glb web --obj cat_points',
      'export {out}/cat__splat.spz --obj cat_splats']),
    ("", ['photo {img} all --name cat', 'export {out}/cat__mesh.glb mixxer --obj cat',
          'export {out}/cat__points.glb web --obj cat_points', 'export {out}/cat__splat.spz --obj cat_splats']),
    ("splats as spz and points as ply",
     ['photo {img} all --name cat', 'export {out}/cat__points.ply --obj cat_points',
      'export {out}/cat__splat.spz --obj cat_splats']),
    ("a 2.5d relief, 4 metres across, draft quality",
     ['photo {img} mesh --name cat --detail draft --size 4', 'export {out}/cat__mesh.glb mixxer --obj cat']),
    ("splats as spz, real depth, 3 metres wide",
     ['photo {img} splats --name cat --depth real', 'fit cat 3 width', 'export {out}/cat__splat.spz --obj cat']),
    # a triangle count is the mesh's: the points and splats made beside it keep theirs
    ("decimate to 20k triangles",
     ['photo {img} all --name cat', 'decimate cat 20000', 'export {out}/cat__mesh.glb mixxer --obj cat',
      'export {out}/cat__points.glb web --obj cat_points', 'export {out}/cat__splat.spz --obj cat_splats']),
])
def test_photo_phrasings(tmp_path, words, want):
    img = png(tmp_path)
    out = str(tmp_path / "files")
    lines = dry(tmp_path, "", words, f"--image {shlex.quote(img)} --out {shlex.quote(out)}")
    assert lines == [w.format(img=W.quote(img), out=out) for w in want]


def test_mixxer_words_beat_a_model_filled_output(tmp_path):
    img = png(tmp_path)
    opts = json.dumps({"output": "all"})            # what qwen3.5:2b filled for this request on 2026-12-06
    lines = dry(tmp_path, "", "I want a visual for my EDM song", f"--image {shlex.quote(img)} --opts {shlex.quote(opts)}")
    assert lines[0] == f"photo {W.quote(img)} mesh --name cat"


def test_photo_options_fill_what_the_words_leave_open(tmp_path):
    img = png(tmp_path)
    opts = json.dumps({"output": "points", "points": 50000, "depth": 0.5, "remove_background": False})
    lines = dry(tmp_path, "", "", f"--image {shlex.quote(img)} --opts {shlex.quote(opts)}")
    assert lines[0] == f"photo {W.quote(img)} points --name cat --points 50000 --depth 0.5 --keep-background"


# ---------------------------------------------------------------------------------------------- the parser itself

def test_parse_orders_inputs_edits_exports():
    req = W.parse("export for mixxer, make it red and decimate it to 2k triangles", [("rock", "mesh", False)])
    assert [i.op for i in req.intents] == ["color", "decimate", "export"]
    assert req.intents[-1].args["dest"] == "mixxer"


def test_questions_and_unknown_words():
    req = W.parse("what is a polygon?", [("rock", "mesh", False)])
    assert req.question and not req.intents
    req = W.parse("sing me a song", [("rock", "mesh", False)])
    assert not req.intents            # a Mixxer word alone is no 3D edit
    req = W.parse("make it red and dance", [("rock", "mesh", False)])
    assert [i.op for i in req.intents] == ["color"] and req.unknown == ["dance"]


def test_quoted_text_keeps_case_and_commas():
    req = W.parse('text that says "Hello, World; again" in gold')
    t = [i for i in req.intents if i.op == "text"][0]
    assert t.args == {"words": "Hello, World; again", "color": "gold"}
    view = W.View()
    assert W.lines_for(t, view)[0].text == 'text "Hello, World; again" --color gold'


def test_object_names_are_found_in_the_words():
    objs = [("big_rock", "mesh", False), ("tree", "mesh", False)]
    req = W.parse("make the big rock 2 m tall", objs)
    assert req.intents[0].target == "big_rock"
    assert W.lines_for(req.intents[0], W.View(objects=objs))[0].text == "fit big_rock 2 height"


def test_filter_options_drops_what_the_words_never_mention():
    opts = {"op": "decimate", "triangles": 5000, "color": "red", "format": "glb"}
    assert W.filter_options(opts, "decimate it a lot") == {"op": "decimate"}
    assert W.filter_options(opts, "decimate it to 5000 triangles, red") == {"op": "decimate", "triangles": 5000,
                                                                            "color": "red"}
    assert W.filter_options(opts, "") == opts               # no words: a program's own options


def test_options_only_when_the_words_have_no_edit():
    objs = [("rock", "mesh", False)]
    req = W.parse("", objs, options={"op": "resize", "size_m": 2})
    assert W.lines_for(req.intents[0], W.View(objects=objs))[0].text == "fit rock 2"
    req = W.parse("make it red", objs, options={"op": "decimate", "percent": 50, "format": "ply"})
    assert [i.op for i in req.intents] == ["color", "export"]
    assert req.intents[-1].args["format"] == "ply"


def test_export_paths_with_an_out_folder():
    objs = [("rock", "mesh", False)]
    view = W.View(objects=objs, out="/tmp/x", base="rock")
    req = W.parse("export for mixxer", objs)
    line = W.lines_for(req.intents[-1], view)[0]
    assert line.text == "export /tmp/x/rock__mesh.glb mixxer --obj rock" and line.post == "photo_png"
    req = W.parse("the smallest file", objs)
    assert W.lines_for(req.intents[-1], view)[0].text == "export /tmp/x/rock --obj rock"
    d = W.default_export(req)
    assert W.lines_for(d, view)[0].text == "export /tmp/x/rock.glb --obj rock"
    view = W.View(objects=objs, out="/tmp/my folder", base="rock")
    assert W.lines_for(d, view)[0].text == 'export "/tmp/my folder/rock.glb" --obj rock'


def test_no_object_for_an_edit():
    req = W.parse("make it red")
    with pytest.raises(W.WordsError):
        W.lines_for(req.intents[0], W.View())


def test_numbers_units_and_words():
    assert W._words_to_digits("two metres and forty five degrees") == "2 metres and 45 degrees"
    assert W._length("180", "cm") == pytest.approx(1.8)
    assert W._count("1.5", "m") == 1_500_000
    assert W.slug("MX_thing.png") == "c3d_MX_thing_png"


# ---------------------------------------------------------------------------------------------- ask runs them

def test_ask_runs_the_lines(c3d, tmp_path):
    ok, res = c3d("add cube rock 1")
    out = tmp_path / "files"
    ok, res = c3d(f"ask 'make it 2 metres tall, red, export for mixxer' --out {shlex.quote(str(out))}")
    assert ok, res[-1]["message"]
    r = res[-1]
    assert r["data"]["lines"] == ["fit rock 2 height", "color rock red",
                                  f"export {W.quote(str(out / 'rock__mesh.glb'))} mixxer --obj rock"]
    assert r["message"].startswith("ask ran 3 commands")
    assert any(f.endswith("__mesh.glb") and os.path.isfile(f) for f in r["files"])
    sc = c3d.load()
    b = sc.bounds(sc.objects["rock"])
    assert b[1][2] - b[0][2] == pytest.approx(2.0, abs=1e-4)


def test_ask_dry_changes_nothing(c3d):
    c3d("add cube rock 1")
    ok, res = c3d("ask 'twice as big and red' --dry")
    assert ok and res[-1]["data"]["lines"] == ["scale rock 2", "color rock red"]
    assert res[-1]["message"].startswith("ask would run")
    sc = c3d.load()
    b = sc.bounds(sc.objects["rock"])
    assert b[1][0] - b[0][0] == pytest.approx(1.0)


def test_ask_errors_say_what_to_type(c3d):
    c3d("add cube rock 1")
    ok, res = c3d("ask 'what is a polygon?'")
    assert not ok and "question" in res[-1]["message"]
    ok, res = c3d("ask 'sing me a song'")
    assert not ok and "try words like" in res[-1]["message"]
    ok, res = c3d("ask")
    assert not ok and "ask needs words" in res[-1]["message"]
    ok, res = c3d("ask 'make it red' --opts '[1, 2]'")
    assert not ok and "--opts" in res[-1]["message"]


def test_ask_is_one_step_all_or_nothing(c3d):
    c3d("add cube rock 1")
    ok, res = c3d("ask 'c3d color rock red; decimate nothing 0.5'")
    assert not ok
    msg = res[-1]["message"]
    assert "ask stopped at `decimate nothing 0.5`" in msg and "as it was before ask" in msg
    sc = c3d.load()
    assert not sc.objects["rock"].materials            # the colour did not stay
    ok, res = c3d("ask 'make it red'")
    assert ok
    ok, res = c3d("undo")                              # one ask = one undo step
    assert ok
    assert not c3d.load().objects["rock"].materials


def test_ask_names_objects_it_makes_and_follows_them(c3d, tmp_path):
    out = tmp_path / "o"
    ok, res = c3d(f"ask '3d text that says \"DROP\" in gold, 2 metres wide' --out {shlex.quote(str(out))}")
    assert ok, res[-1]["message"]
    lines = res[-1]["data"]["lines"]
    assert lines[0] == "text DROP --color gold" and lines[1] == "fit drop 2 width"
    assert os.path.isfile(out / "drop.glb")


def test_ask_options_commands_run_as_written(c3d, tmp_path):
    c3d("add cube rock 1")
    out = tmp_path / "o"
    opts = json.dumps({"commands": ["scale rock 2", "color rock blue"], "format": "ply"})
    ok, res = c3d(f"ask --out {shlex.quote(str(out))} --opts {shlex.quote(opts)}")
    assert ok, res[-1]["message"]
    lines = res[-1]["data"]["lines"]
    assert lines[:2] == ["scale rock 2", "color rock blue"]
    assert lines[2].endswith(".ply --obj rock")


# ---------------------------------------------------------------------------------------------- review fixes

@pytest.mark.parametrize("word", ["1" * 1500, "." * 1500, "ü" * 1500 + " red", "-" * 1500, "a" * 1500 + ".gl",
                                  "x/" * 700 + "y.gl", "1." + "2" * 1500])
def test_long_words_do_not_hang(word):
    # the file-name pattern had a nested repeat: 40 digits in one word took minutes (exponential)
    import time
    t = time.time()
    W.parse(word, [("rock", "mesh", False)])
    assert time.time() - t < 3.0


def test_file_names_are_still_found():
    req = W.parse("open ~/models/my.rock-v2.glb, make it red and save as (out/rock_red.obj).", [])
    assert [(i.op, i.args.get("path")) for i in req.intents] == [
        ("open", "~/models/my.rock-v2.glb"), ("color", None), ("export", "out/rock_red.obj")]


def test_placeholder_marks_in_the_words():
    # the parser's own marks typed by someone used to crash it (IndexError)
    req = W.parse("make it ⟪t5⟫ red", [("rock", "mesh", False)])
    assert [i.op for i in req.intents] == ["color"]
    assert W.parse("⟪f0⟫", [("rock", "mesh", False)]).unknown == ["<f0>"]


def test_model_filled_op_needs_the_words():
    # what qwen3.5:2b filled from Chimera's options prompt on 2026-12-06
    assert W.filter_options({"op": "decimate"}, "is this model too big?") == {}
    assert W.filter_options({"op": "shape", "shape": "cube"}, "what is a polygon?") == {}
    assert W.filter_options({"op": "decimate", "percent": 50}, "make it lighter") == {"op": "decimate"}
    assert W.filter_options({"op": "recolor", "color": "red"}, "paint it red") == {"op": "recolor", "color": "red"}
    assert W.filter_options({"op": "teleport"}, "teleport it") == {}
    # word checks are whole words: 'tan' is not in 'stand', 'ring' not in 'bring'
    assert W.filter_options({"color": "tan", "shape": "ring"}, "stand it up and bring it closer") == {}
    objs = [("rock", "mesh", False)]
    assert W.parse("what is a polygon?", objs, options={"op": "shape"}).intents == []


def test_ask_refuses_a_question_with_a_model_filled_op(c3d):
    c3d("add cube rock 1")
    ok, res = c3d("ask 'is this model too big?' --opts '{\"op\": \"decimate\"}'")
    assert not ok and "question" in res[-1]["message"]
    assert c3d.load().objects["rock"].data.n_faces == 12


def test_ask_text_without_its_words(c3d):
    ok, res = c3d("ask 'make 3d letters of my artist name in gold'")
    assert not ok and "3D text needs its words" in res[-1]["message"]


def test_ask_out_keeps_every_file_in_the_out_folder(c3d, tmp_path):
    c3d("add cube rock 1")
    out = tmp_path / "o"
    ok, res = c3d(f"ask 'save it as /nowhere/else/rock2.glb' --out {shlex.quote(str(out))}")
    assert ok, res[-1]["message"]
    assert os.path.isfile(out / "rock2.glb")
    assert any("out folder" in n for n in res[-1]["data"]["notes"])


def test_ask_commands_as_one_string(c3d, tmp_path):
    c3d("add cube rock 1")
    out = tmp_path / "o"
    opts = json.dumps({"commands": "scale rock 2; color rock blue"})
    ok, res = c3d(f"ask --out {shlex.quote(str(out))} --opts {shlex.quote(opts)}")
    assert ok, res[-1]["message"]
    assert res[-1]["data"]["lines"][:2] == ["scale rock 2", "color rock blue"]


def test_a_triangle_count_never_thins_points():
    objs = [("a", "mesh", False), ("b", "mesh", False), ("p", "points", False)]
    view = W.View(objects=objs, tris={"a": 10000, "b": 10000})
    req = W.parse("decimate it to 5k triangles", objs)
    assert [ln.text for it in req.intents for ln in W.lines_for(it, view)] == ["decimate a 0.25", "decimate b 0.25"]
    req = W.parse("decimate it to 50%", objs)
    assert [ln.text for it in req.intents for ln in W.lines_for(it, view)] == ["decimate all 0.5"]


def test_model_filled_text_that_only_describes_the_text_is_refused():
    # qwen3.5:2b filled these 'text' options on 2026-12-06; none says what the letters are
    for words, text in [("make my name in 3d", "my name"), ("make my band logo in 3d letters", "my band logo"),
                        ("put my DJ name on it", "DJ Name")]:
        req = W.parse(words, [], options={"op": "text", "text": text})
        assert not req.has("text") and any("3D text needs its words" in n for n in req.notes), words
    req = W.parse("I need the word hello in 3D", [], options={"op": "text", "text": "hello"})
    assert [i.args for i in req.intents if i.op == "text"] == [{"words": "hello"}]


def test_moving_words_are_not_a_scale():
    objs = [("rock", "mesh", False)]
    for words in ("raise it higher", "move it a bit higher"):
        assert not any(i.op == "scale" for i in W.parse(words, objs).intents), words


# ---------------------------------------------------------------------------------------------- phase 3 fixes
# (the small-model, robustness and completeness reviews: each request below was misread before)

LOGO = "text DROP --name logo"
CHAIR = "add cube seat 0.5; add cube back 0.5 --at 0,0.3,0.5; add cylinder leg1 0.05"
BROKEN = "add cube broken 1"
CAM = "add cube rock 1; cammove orbit --bars 1"

PHASE3 = [
    # one size grows one way: the others stay ('twice as wide' doubled the height too)
    (ROCK, "Make the rock twice as wide.", ["scale rock 2,1,1"]),
    (ROCK, "make it twice as wide but keep its height", ["scale rock 2,1,1"]),
    (ROCK, "2x wider", ["scale rock 2,1,1"]),
    (ROCK, "stretch the rock to double width", ["scale rock 2,1,1"]),
    (ROCK, "make it 50% thinner", ["scale rock 1,0.5,1"]),
    (ROCK, "twice as wide, keep the proportions", ["scale rock 2"]),
    ("add cube box 1; scale box 1,3,1", "make it twice as long", ["scale box 1,2,1"]),     # the longer side: y
    ("", "Write Chimera in 3D letters, 5 cm thick.", ["text Chimera --depth 0.05"]),   # not a fit to 5 cm deep
    (CHAIR, "Shrink the chair to 75% of its size.", ["scale all 0.75"]),              # 'chair' names no object
    # orientation: what it looks like now, and back the right way
    (LOGO + "; rotate logo z 90", "The logo is turned sideways; make it face the camera.", ["face logo"]),
    (LOGO + "; rotate logo y 180", "The logo is upside down; turn it the right way up.", ["rotate logo y 180"]),
    (LOGO + "; rotate logo x 180", "it's upside down, turn it the right way up", ["rotate logo y 180", "face logo"]),
    (ROCK, "it faces backwards", ["face rock y"]),
    (ROCK, "make it face left", ["rotate rock z -90"]),
    (ROCK, "rotate it so it faces the camera", ["face rock"]),
    (ROCK, "put it on its side", ["rotate rock y 90"]),
    # lights, looks, splats, the camera
    (LOGO, "Add a red spotlight shining down on the logo.", ["light spot --color red --aim logo"]),
    (ROCK, "add a blue light", ["light point --color blue"]),
    (ROCK, "add a spot light", ["light spot"]),
    (ROCK, "add club lights", ["lights club"]),               # (was a cube called 'lights': club read as cube)
    (ROCK, "add neon lights", ["lights neon"]),               # (was "unknown shape 'neon'")
    (ROCK, "add lights", ["lights studio"]),
    (ROCK, "with a blue rim light", ["light spot rim --color blue"]),
    (ROCK, "make it light blue", ["color rock lightblue"]),
    ("add sphere ball 1", "Make the ball shiny chrome.", ["material ball chrome"]),
    (ROCK, "shiny red", ["material rock glossy red"]),
    (CAM, "Export the camera animation so I can use it in Blender.", ["camexport"]),
    (ROCK, "add a slingshot camera move at 128 bpm", ["cammove slingshot --bpm 128"]),
    (ROCK, "barrel roll camera, 140 bpm, 8 bars", ["cammove barrel-roll --bpm 140 --bars 8"]),
    (ROCK, "add a camera", ["camera"]),
    (ROCK, "spin it 90 degrees", ["rotate rock z 90"]),        # a turn, not the 'spin' camera move
    # repairs
    (BROKEN, "Repair it.", ["clean broken", "merge broken", "fill-holes broken", "normals broken recalc"]),
    (BROKEN, "Fix the broken mesh.", ["clean broken", "merge broken", "fill-holes broken", "normals broken recalc"]),
    (BROKEN, "It is inside out.", ["normals broken recalc"]),
    (BROKEN, "fill the hole and flip the normals", ["fill-holes broken", "normals broken flip"]),
    (BROKEN, "The vase I imported from broken.stl is all loose triangles. Weld it.", ["merge broken"]),
    (BROKEN, "fix it: it is upside down", ["rotate broken y 180"]),     # a bare 'fix it' next to an edit is that edit
    ("", "broken.stl has a hole and is inside out. Repair it and save it for Blender.",
     ["open broken.stl", "clean broken", "merge broken", "fill-holes broken", "normals broken recalc",
      "export broken blender"]),
    ("", "fix broken.stl", ["open broken.stl", "clean broken", "merge broken", "fill-holes broken",
                            "normals broken recalc"]),
    (SCAN, "Remove the stray floating points from the point cloud.", ["denoise scan"]),
    # file sizes are not model sizes
    (ROCK, "make it smaller than 8 MB for mixxer", ["recipe shrink rock mb=8 target=mixxer"]),
    (ROCK, "make it under 500kb", ["recipe shrink rock mb=500kb target=blender"]),
    (ROCK, "the file is 40 MB, get it under 10 MB for blender", ["recipe shrink rock mb=10 target=blender"]),
    (ROCK, "the file is too big, make it smaller", ["export rock"]),
    (ROCK, "make the glb smaller", ["export rock --format glb"]),
    (ROCK, "make it a bit smaller and export the glb", ["scale rock 0.8", "export rock --format glb"]),
    (ROCK, "decimate to 5k triangles and keep it under 2 MB", ["decimate rock 5000",
                                                                "recipe shrink rock mb=2 target=blender"]),
    # CSS colour names written as words
    (ROCK, "make it dark slate gray", ["color rock darkslategray"]),
    (ROCK, "gradient from hot pink to light sea green", ["gradient rock hotpink lightseagreen"]),
    # a clause that names nothing is still about the object named before it
    (TWO, "make the rock red, 2 m tall", ["color rock red", "fit rock 2 height"]),
    (TWO, "make the rock red and make it 2 m tall", ["color rock red", "fit rock 2 height"]),
    (ROCK, "save a screenshot to shot.png", ["render shot.png"]),       # a picture, not an export of the model
]


@pytest.mark.parametrize("setup,words,want", PHASE3, ids=[p[1][:40] for p in PHASE3])
def test_phase3_phrasings(tmp_path, setup, words, want):
    assert dry(tmp_path, setup, words) == want


def test_upside_down_and_sideways_end_upright_facing_the_camera(c3d):
    for setup, words in ((LOGO + "; rotate logo z 90", "The logo is turned sideways; make it face the camera."),
                         (LOGO + "; rotate logo y 180", "The logo is upside down; turn it the right way up."),
                         (LOGO + "; rotate logo x 180", "it's upside down, turn it the right way up")):
        c3d("new")
        ok, res = c3d(setup)
        assert ok, res[-1]["message"]
        ok, res = c3d(f"ask {shlex.quote(words)}")
        assert ok, res[-1]["message"]
        import numpy as np
        o = c3d.load().objects["logo"]
        m = o.local_matrix()[:3, :3]
        assert np.allclose(m, np.eye(3), atol=1e-5), (words, o.rotation)


def test_splats_that_look_too_big_get_smaller_splats_not_a_smaller_cloud():
    objs = [("photo", "mesh", False), ("photo_points", "points", False), ("photo_splats", "splats", False)]
    view = W.View(objects=objs)
    req = W.parse("The splats look too big and blurry; make them 30% smaller.", objs)
    lines = [ln.text for it in req.intents for ln in W.lines_for(it, view)]
    assert lines == ["splat-tune photo_splats --scale 0.7 --prune 0"]
    req = W.parse("make the point cloud 2x bigger", objs)
    assert [ln.text for it in req.intents for ln in W.lines_for(it, view)] == ["scale photo_points 2"]


def test_lights_and_a_camera_move_travel_in_the_out_file(c3d, tmp_path):
    out = tmp_path / "o"
    ok, res = c3d(f"ask 'make 3d text that says WRAITH with club lights and a slingshot camera move at 174 bpm' "
                  f"--out {shlex.quote(str(out))}")
    assert ok, res[-1]["message"]
    lines = res[-1]["data"]["lines"]
    assert lines[:3] == ["text WRAITH", "lights club", "cammove slingshot --bpm 174"]
    assert lines[-1] == f"export {W.quote(str(out / 'wraith.glb'))}"          # no --obj: lights and camera too
    import struct
    blob = (out / "wraith.glb").read_bytes()
    doc = json.loads(blob[20:20 + struct.unpack("<I", blob[12:16])[0]])
    assert "KHR_lights_punctual" in doc.get("extensionsUsed", []) and doc.get("animations")
    ok, res = c3d(f"ask 'with club lights, export for mixxer' --out {shlex.quote(str(out))} --dry")
    assert any("Mixxer file holds the mesh only" in n for n in res[-1]["data"]["notes"])


def test_head_mode_words_never_write_outside_out_or_download(c3d, tmp_path):
    c3d("add cube rock 1")
    out, away = tmp_path / "o", tmp_path / "elsewhere"
    q = shlex.quote
    ok, res = c3d(f"ask 'c3d models fetch da3' --out {q(str(out))}")
    assert not ok and "no 3D edit found" in res[-1]["message"]
    for words in (f"views {away}/v.png", f"c3d camera cam; camexport {away}/cam.json", f"c3d export {away}/x.glb",
                  f"render it to {away}/r.png", f"recipe logo HI out={away}", f"c3d recipe logo HI --out {away}"):
        ok, res = c3d(f"ask {q(words)} --out {q(str(out))}")
        assert ok, (words, res[-1]["message"])
        assert not away.exists(), words
        # into --out, or the data folder (a Head's own cache): never the folder the words name
        assert all(f.startswith(str(tmp_path)) and not f.startswith(str(away)) for f in res[-1]["files"]), \
            (words, res[-1]["files"])
    # without --out (the command line) a program's own lines still run as written
    ok, res = c3d("ask 'c3d rotate rock z 90' --dry")
    assert ok and res[-1]["data"]["lines"] == ["rotate rock z 90"]


def test_a_recipe_line_in_head_mode_writes_into_out(c3d, tmp_path):
    out = tmp_path / "o"
    ok, res = c3d(f"ask 'recipe logo HI out=/nowhere' --out {shlex.quote(str(out))} --dry")
    assert ok, res[-1]["message"]
    line = res[-1]["data"]["lines"][0]
    assert line.startswith("recipe logo HI ") and "/nowhere" not in line and f"out={out}" in line
    assert not any(ln.startswith("text ") for ln in res[-1]["data"]["lines"])     # the line holds the text


def test_a_file_named_in_the_words_that_is_open_already_is_not_opened_again():
    objs = [("broken", "mesh", False)]
    req = W.parse("weld broken.stl", objs)
    assert [(i.op, i.target) for i in req.intents] == [("merge", "broken")]
    # a Head opened cat__mesh.glb as the scene 'cat': the words name the file it came from
    req = W.parse("decimate cat__mesh.glb to 20k triangles", [("rock", "mesh", False)], base="cat")
    assert [i.op for i in req.intents] == ["decimate"]
    req = W.parse("import rock.glb", [("tree", "mesh", False)])
    assert [i.op for i in req.intents] == ["import"]


def test_canonical_lines_keep_a_recipe_and_free_text_whole(c3d):
    c3d("add cube rock 1")
    ok, res = c3d("ask 'recipe logo HI style=neon' --dry")
    assert ok and res[-1]["data"]["lines"] == ["recipe logo HI style=neon"]


def test_literal_lines_need_every_word_read_exactly():
    from chimera3d.ops import ask as A
    from chimera3d.scene import Scene

    class S:
        scene = Scene()
    ok = A._literal_checker(S())
    assert not ok("add club lights") and not ok("add neon lights") and not ok("views /tmp/x.png")
    assert ok("add cube") == "add cube"


def test_k32_words_follow_the_core_after_wave_1(tmp_path, c3d):
    # 'decimate all N' is a total in the core now: the words say the count, not a share they worked out
    for sub in ("a", "b", "c"):
        (tmp_path / sub).mkdir()
    assert dry(tmp_path / "a", TWO, "decimate it to 38 triangles") == ["decimate all 38"]
    # CSS colour names as the core reads them (one source of truth: khaki is CSS khaki)
    assert dry(tmp_path / "b", ROCK, "make it khaki") == ["color rock khaki"]
    req = W.parse("paint it light sea green", [("rock", "mesh", False)])
    assert [i.args for i in req.intents] == [{"color": "lightseagreen"}]
    # the photo's own view
    assert dry(tmp_path / "c", ROCK, "render it from the photo's view") == ["render --view photo"]
    # a model named without its ending: the file commands complete it (find_input)
    (tmp_path / "rock.glb").write_bytes(b"")
    req = W.parse("open rock and make it red", [])
    assert [(i.op, i.args.get("path")) for i in req.intents] == [("open", "rock"), ("color", None)]
    assert W.parse("open rock and make it red", [("rock", "mesh", False)]).intents[0].op == "color"
    # a Mixxer export of a photo scene leaves the points and splats to the core (export all mixxer)
    objs = [("photo", "mesh", False), ("photo_points", "points", False), ("photo_splats", "splats", False)]
    req = W.parse("export for mixxer", objs)
    assert [ln.text for it in req.intents for ln in W.lines_for(it, W.View(objects=objs))] == ["export all mixxer"]


def test_head_mode_reads_only_the_file_it_was_sent(c3d, tmp_path):
    # an unsandboxed Head (Windows) would read and send back any file the words named
    c3d("add cube rock 1")
    out = shlex.quote(str(tmp_path / "o"))
    for words in ("import /etc/hosts.glb and make it red", "texture rock /tmp/secret.png",
                  "make ~/x/cat.png into points"):
        ok, res = c3d(f"ask {shlex.quote(words)} --out {out} --dry")
        assert not ok and "reads only the file sent" in res[-1]["message"], words
    ok, res = c3d("ask 'texture rock /tmp/secret.png' --dry")          # the command line: as written
    assert ok and res[-1]["data"]["lines"] == ["texture rock /tmp/secret.png"]


def test_repairing_points_removes_stray_points(tmp_path):
    assert dry(tmp_path, SCAN, "repair it") == ["denoise scan"]


# ---------------------------------------------------------------- the sweep (recheck findings)

STATUE = "add cone statue --radius 0.4 --height 2; rotate statue x 90; apply statue"     # head toward -y

SWEEP = [
    # a camera move 'for my track' is no Mixxer export (the Mixxer file drops the camera)
    (ROCK, "Add a fast camera move for a 140 bpm track, 16 bars.", ["cammove slingshot --bpm 140 --bars 16"]),
    (ROCK, "Add a camera move for my track.", ["cammove orbit"]),
    (ROCK, "Add club lights for my song.", ["lights club"]),
    (ROCK, "Make it red for my song.", ["color rock red", "export rock mixxer"]),      # a mesh edit still ships
    # lying on its face is -y; the note names the fix the command offers
    (STATUE, "statue.obj came in lying on its face. Stand it upright.", ["upaxis statue -y"]),
    (STATUE, "It fell face down, stand it up.", ["upaxis statue -y"]),
    (STATUE, "The statue lies on its back; stand it upright.", ["upaxis statue y"]),
    # lengths, cuts, moods, sides, sizes, objects
    (ROCK, "Make a 30-second camera move at 128 bpm.", ["cammove orbit --bpm 128 --seconds 30"]),
    (ROCK, "Make a 30 second camera move at 128 bpm.", ["cammove orbit --bpm 128 --seconds 30"]),
    (ROCK, "a 2-minute orbit camera move", ["cammove orbit --seconds 120"]),
    (ROCK, "Camera cuts on every beat for a 174 bpm drum and bass track, 32 bars.",
     ["cammove half-bar-cuts --bpm 174 --bars 32"]),
    (ROCK, "Make the lighting dark and moody.", ["lights dark"]),
    (ROCK, "moody lighting", ["lights dark"]),
    (ROCK, "Add a warm key light from the left.", ["light area key --color warm --side left"]),
    (ROCK, "add a blue light behind the rock", ["light point --color blue --side back --aim rock"]),
    (LOGO, "Render a square 1080x1080 preview of the scene.", ["render --size 1080"]),
    (LOGO, "Make a spinning GIF of the logo.", ["turntable logo"]),
    ("", "Make a logo with NIGHT on top and SHIFT underneath, in chrome.",
     ['text "NIGHT|SHIFT"', "material night_shift chrome"]),
    # 'each' keeps a count per object (K32)
    (TWO, "decimate each object to 5000 triangles", ["decimate all 5000 --each"]),
    (TWO, "5000 triangles per object", ["decimate all 5000 --each"]),
    (TWO, "cut each model to 5k triangles", ["decimate all 5000 --each"]),
    (TWO, "decimate all to 5000 triangles", ["decimate all 5000"]),
    (TWO, "half the triangles on each", ["decimate all 0.5"]),
    # a new shape beside one of that name; a name after called/named
    ("add cube gray16; add cube", "add a cube", ["add cube"]),
    ("add cube gray16; add cube", "add another cube and make it red", ["add cube", "color cube2 red"]),
    ("add cube gray16; add cube", "add a cube called box and make it red", ["add cube box", "color box red"]),
    ("add cube gray16; add cube", "make the cube red", ["color cube red"]),
]


@pytest.mark.parametrize("setup,words,want", SWEEP, ids=[p[1][:40] for p in SWEEP])
def test_sweep_phrasings(tmp_path, setup, words, want):
    assert dry(tmp_path, setup, words) == want


def test_upright_notes_name_the_fix_the_command_offers(tmp_path):
    """The note 'if it is still wrong, try upaxis -y' laid the statue down again after 'upaxis y' stood it on its
    head; the fix from there is upaxis -z, which the note now names."""
    path = _scene(tmp_path, STATUE)
    ok, res = run("ask 'Stand it upright.' --dry", scene=path)
    assert ok and "if it stands on its head now: upaxis -z" in res[-1]["message"] and "try upaxis -y" not in \
        res[-1]["message"]


def test_splats_default_to_spz_in_head_runs_and_ply_when_asked(tmp_path):
    img = png(tmp_path)
    out = str(tmp_path / "files")
    lines = dry(tmp_path, "", "splats as ply", f"--image {shlex.quote(img)} --out {shlex.quote(out)}")
    assert lines[-1] == f"export {out}/cat__splat.ply --obj cat"
    lines = dry(tmp_path, "", "gaussian splats", f"--image {shlex.quote(img)} --out {shlex.quote(out)}")
    assert lines[-1] == f"export {out}/cat__splat.spz --obj cat"


# ---------------------------------------------------------------------------------------------- bench R5: textures
# A colour replaces a model's image texture (color, material with a colour, gold, chrome). Words that keep the texture
# give the lines --keep-texture (the colour tints it); words that take it off are 'texture <obj> none', never a delete.
CRATE = "add cube crate 1"
CRATES = "add cube crate 1; add cube barrel 1 --at 2,0,0"

TEXTURE_PHRASES = [
    (CRATE, "make the crate glossy red, keep its texture", ["material crate glossy red --keep-texture"]),
    (CRATE, "make the crate red but keep its texture", ["color crate red --keep-texture"]),
    (CRATE, "paint it blue and keep the texture", ["color crate blue --keep-texture"]),
    (CRATE, "make it gold, keeping its size and its texture", ["color crate gold --keep-texture"]),
    (CRATE, "make it shiny red, the texture stays", ["material crate glossy red --keep-texture"]),
    (CRATE, "remove the texture from the crate", ["texture crate none"]),
    (CRATE, "take the texture off", ["texture crate none"]),
    (CRATE, "take off the crate's texture", ["texture crate none"]),
    (CRATE, "make it glossy, no textures", ["material crate glossy", "texture crate none"]),   # a look keeps it
    (CRATE, "make it red with no textures", ["color crate red"]),               # the colour takes it off already
    (CRATE, "keep the size but remove the texture", ["texture crate none"]),
    (CRATE, "make it red, don't keep the texture", ["color crate red"]),         # (not kept: the colour replaces it)
    (CRATE, "make it glossy, don't keep the texture", ["material crate glossy", "texture crate none"]),
    (CRATE, "glossy red car paint", ["material crate glossy red"]),
    (CRATES, "remove the textures", ["texture all none"]),
    (CRATES, "remove the barrel", ["delete barrel"]),                           # (an object is still deleted)
    # a 'not' in front of taking it off keeps it (a look alone keeps it by itself: no flag on its line)
    (CRATE, "decimate it to 500 triangles, don't lose the texture", ["decimate crate 500"]),
    (CRATE, "make it glossy but don't remove the texture", ["material crate glossy"]),
    (CRATE, "make it glossy, do not remove its texture", ["material crate glossy"]),
    (CRATE, "make it glossy and never strip the texture", ["material crate glossy"]),
    (CRATE, "make it red but don't remove the texture", ["color crate red --keep-texture"]),
    (CRATE, "make it red without removing the texture", ["color crate red --keep-texture"]),
    (CRATE, "make it red but don't touch the texture", ["color crate red --keep-texture"]),
    (CRATE, "make it red so it doesn't lose its texture", ["color crate red --keep-texture"]),
    (CRATE, "make it red, the texture shouldn't change", ["color crate red --keep-texture"]),
    (CRATE, "the texture should stay, make it red", ["color crate red --keep-texture"]),
    # 'texture' that names something else takes nothing off (and 'remove' is no delete)
    (CRATE, "decimate it to 2000 triangles and lose no texture detail", ["decimate crate 2000"]),
    (CRATE, "export it as crate.glb without texture compression", ["export crate.glb"]),
    (CRATE, "drop the texture resolution to 1024 and export it as crate.glb", ["export crate.glb"]),
    (CRATE, "decimate it to 500 and remove the texture seams from the crate", ["decimate crate 500"]),
    (CRATE, "remove the texture's seams and make it red", ["color crate red"]),
    (CRATE, "make it glossy, no texture changes", ["material crate glossy"]),
    (CRATE, "make it glossy, no textures at all", ["material crate glossy", "texture crate none"]),
    (CRATE, "export it as crate.glb without textures", ["texture crate none", "export crate.glb"]),
    (CRATE, "rotate it 90 degrees, take the texture off", ["rotate crate z 90", "texture crate none"]),
    (CRATE, "turn off the textures", ["texture crate none"]),                  # (no turn, no hide of the object)
    (CRATE, "hide the texture on the crate", ["texture crate none"]),
    (CRATE, "hide the texture seams on the crate and make it red", ["color crate red"]),
    (CRATES, "hide the barrel", ["hide barrel"]),
    # a keep that does something else to the texture, or has a 'not' further back, is no keep
    (CRATE, "keep its shape and replace its textures with glossy red paint", ["material crate glossy red"]),
    (CRATE, "make it red, keep its size and swap the texture for red paint", ["color crate red", "color crate red"]),
    (CRATE, "make it red, keep the size and change its texture to plain red", ["color crate red", "color crate red"]),
    (CRATE, "make it red, I don't want to keep the texture", ["color crate red"]),
    (CRATE, "make it red, we won't keep the texture", ["color crate red"]),
    (CRATE, "make it red; you shouldn't keep the texture", ["color crate red"]),
    (CRATE, "make it glossy, I don't want to keep the texture", ["material crate glossy", "texture crate none"]),
    # the keep goes to the object it was said about ('their textures': every one)
    (CRATES, "make the crate red but keep its texture, and paint the barrel blue",
     ["color crate red --keep-texture", "color barrel blue"]),
    (CRATES, "paint the barrel blue, make the crate red, keep the texture",
     ["color barrel blue", "color crate red --keep-texture"]),
    (CRATES, "keep the crate's texture and make it red, then paint the barrel blue",
     ["color crate red --keep-texture", "color barrel blue"]),
    (CRATES, "make the crate red and the barrel blue, keep their textures",
     ["color crate red --keep-texture", "color barrel blue --keep-texture"]),
]


@pytest.mark.parametrize("setup,words,want", TEXTURE_PHRASES, ids=[p[1][:40] for p in TEXTURE_PHRASES])
def test_texture_phrasings(tmp_path, setup, words, want):
    assert dry(tmp_path, setup, words) == want


def test_texture_words_are_read_not_skipped():
    """'keep its texture' was a clause nobody understood, and 'remove the texture from the crate' deleted the crate."""
    objs = [("crate", "mesh", False), ("barrel", "mesh", False)]
    req = W.parse("make the crate glossy red, keep its texture", objs)
    assert req.unknown == [] and req.notes == [] and req.intents[0].args.get("keep_texture") is True
    req = W.parse("remove the texture from the crate", objs)
    assert [i.op for i in req.intents] == ["texture"] and not req.notes and req.intents[0].target == "crate"
    req = W.parse("make the crate red, keep the barrel as it is", objs)          # no texture named: no flag
    assert not any(i.args.get("keep_texture") for i in req.intents)
    req = W.parse("make it red but don't remove the texture", objs)               # (no 'did not use: don't')
    assert req.unknown == [] and req.notes == [] and req.intents[0].args.get("keep_texture") is True


def test_texture_words_about_something_else_delete_nothing(tmp_path):
    """'remove the texture seams from the crate' deleted the crate before: now it is an edit ask cannot make."""
    path = _scene(tmp_path, CRATE)
    ok, res = run(f"ask {shlex.quote('remove the texture seams from the crate')} --dry", scene=path)
    assert not ok and "no 3D edit found" in res[-1]["message"] and "delete" not in res[-1]["message"]


@pytest.mark.parametrize("words,want", [
    ("make the crate red but keep its texture", True), ("make it red, keeping its size and its texture", True),
    ("make it red but don't lose the texture", True), ("the texture stays", True),
    ("make it red, I don't want to keep the texture", False), ("make it red, don't keep the texture", False),
    ("keep its shape and replace its texture with plain red", False), ("keep the size but remove the texture", False),
    ("decimate it to 2000 triangles and lose no texture detail", False), ("make it red", False)])
def test_keeps_texture_reads_a_not(words, want):
    """The agent's keep-texture note reads the words through keeps_texture (the pattern alone reads no 'not')."""
    assert W.keeps_texture(words) is want


def test_ask_takes_a_texture_off_and_keeps_the_crate(c3d, tmp_path):
    from PIL import Image
    p = tmp_path / "wood.png"
    Image.new("RGB", (8, 8), (150, 90, 40)).save(p)
    ok, res = c3d(f'add cube crate 1; texture crate "{p}"; ask "remove the texture from the crate"')
    assert ok, res[-1]["message"]
    assert res[-1]["data"]["lines"] == ["texture crate none"]
    sc = c3d.load()
    assert "crate" in sc.objects and sc.materials[sc.objects["crate"].materials[0]].texture is None


# ---------------------------------------------------------------------------------------- bench R5: rigs, turns, sides
# A rigged model made static is 'unrig <obj>' (chimera3d/rig.py: its skeleton and animations go). 'About the origin' is
# rotate --about origin: the rifle's grip, at the origin and off its centre, stays there. A part put on another object's
# side is add or move --onto <it> --side <side>, only with a placing word. Every line is run as written.

RIFLE = "add cube rifle 0.24,0.9,0.18; move rifle 0.09,-0.17,-0.07; apply rifle"   # (origin = its grip, off its centre)
HEAD = "add sphere head 0.5"
NOSE = "add sphere head 0.5; add cone nose 0.1 --at 2,0,0"


def _rigged(tmp_path):
    import rigkit
    return f"import {rigkit.rigged_glb(tmp_path / 'hero.glb')} character"


def _ran(tmp_path, setup, lines):
    """The scene after the lines ran as written (every line words.py writes must run)."""
    from chimera3d.scene import Scene
    path = _scene(tmp_path, setup, "ran.c3d")
    ok, res = run("; ".join(lines), scene=path)
    assert ok, res[-1]["message"]
    return Scene.load(path)


@pytest.mark.parametrize("words", [
    "make it a static mesh", "no skeleton", "remove the rig", "without its bones",
    "drop the animations and the skeleton", "remove the character's skeleton",
    "turn it into one static mesh with no skeleton or animations", "unrig it", "remove the rig from the character",
    "no skeleton, no rig"])
def test_words_that_drop_a_skeleton_unrig_the_model(tmp_path, words):
    setup = _rigged(tmp_path)
    assert dry(tmp_path, setup, words) == ["unrig character"]
    req = W.parse(words, [("character", "mesh", False)])
    assert not req.unknown and not req.notes, (req.unknown, req.notes)
    sc = _ran(tmp_path, setup, ["unrig character"])
    assert sc.rig_of(sc.objects["character"]) is None


def test_the_rig_static_job_reads_as_unrig_then_the_rest(tmp_path, _isolated_data):
    setup = _rigged(tmp_path)
    words = ("The character is a rigged game character. Turn it into one static mesh with no skeleton or animations, "
             "standing on the floor (z=0), 1.8 m tall, with at most 15,000 triangles, and export it as "
             "ranger_static.glb.")
    lines = dry(tmp_path, setup, words)
    assert lines == ["unrig character", "ground character", "fit character 1.8 height", "decimate character 15000",
                     "export ranger_static.glb"]
    sc = _ran(tmp_path, setup, lines)
    o = sc.objects["character"]
    lo, hi = sc.bounds(o)
    assert sc.rig_of(o) is None and abs(lo[2]) < 1e-4 and abs(hi[2] - lo[2] - 1.8) < 1e-3
    assert os.path.isfile(os.path.join(str(_isolated_data), "out", "ranger_static.glb"))


def test_words_about_something_else_unrig_nothing(tmp_path):
    objs = [("character", "mesh", False), ("bones", "mesh", False), ("Camera", "camera", False)]
    for words in ("don't remove the rig", "make it 2 m tall without losing the skeleton", "keep the skeleton",
                  "export it without the animations", "remove the light rig", "make the camera static",
                  "add a studio light rig", "drop the animations"):
        assert not any(i.op == "unrig" for i in W.parse(words, objs).intents), words
    assert dry(tmp_path, "add cube bones 1; add cube rock 1 --at 2,0,0", "remove the bones") == ["delete bones"]
    assert dry(tmp_path, "add cube crate 1; add cube barrel 1 --at 2,0,0", "remove the barrel") == ["delete barrel"]


@pytest.mark.parametrize("words,want", [
    ("turn it 180 about the origin", ["rotate rifle z 180 --about origin"]),
    ("turn it 180 around its grip at the origin", ["rotate rifle z 180 --about origin"]),
    ("rotate the rifle half a turn around its pivot", ["rotate rifle z 180 --about origin"]),
    ("rotate it 90 degrees about its centre", ["rotate rifle z 90 --about center"]),
    ("rotate it 45 degrees about the world origin", ["rotate rifle z 45 --about 0,0,0"]),
    # the rifle job: 'faces the wrong way' is the face turn (about its origin, the grip, which lies on it); its grip at
    # the origin is a fact, and 'so turn it about the origin' says where that turn goes, no second turn; 'faces' is
    # no polygon count
    ("The rifle faces the wrong way for the game: turn it half a turn (180 degrees) about the vertical axis so its "
     "barrel points the other way. Its grip is at the origin and must stay there, so turn it about the origin; keep "
     "its size, and export it as rifle_turned.glb.", ["face rifle y", "export rifle_turned.glb"]),
])
def test_a_turn_about_the_origin_keeps_the_grip_there(tmp_path, words, want):
    lines = dry(tmp_path, RIFLE, words)
    assert lines == want
    sc = _ran(tmp_path, RIFLE, lines)
    lo, hi = sc.bounds(sc.objects["rifle"])
    grip = sc.world_matrix(sc.objects["rifle"])[:3, 3]
    if want[0].endswith("--about center"):          # (in place: its box's centre stays, the grip goes round it)
        assert np.allclose((lo + hi) / 2, [0.09, -0.17, 0.02], atol=1e-6) and not np.allclose(grip, 0, atol=1e-3)
    else:                                           # (the grip, at the origin, stays there)
        assert np.allclose(grip, 0, atol=1e-6)
    if "180" in want[0] or want[0].startswith("face"):     # half a turn about the grip: the box turned round it
        assert np.allclose(lo, [-0.21, -0.28, -0.07], atol=1e-6) and np.allclose(hi, [0.03, 0.62, 0.11], atol=1e-6)


@pytest.mark.parametrize("setup,words,want", [
    (HEAD, "put a cone on the front of the head", ["add cone --onto head --side front"]),
    (HEAD, "a nose sticking out of the front of the head", ["add cone nose --onto head --side front"]),
    (HEAD, "put an orange cone for a nose sticking out of the front of the head",
     ["add cone nose --onto head --side front --color orange"]),
    (NOSE, "put the nose on the front of the head", ["move nose --onto head --side front"]),
    (NOSE, "stick the nose onto the front of the head", ["move nose --onto head --side front"]),
    (RIFLE, "put a cone on the front of the rifle", ["add cone --onto rifle --side front"]),
    (HEAD, "put a cone on top of the head", ["add cone --onto head"]),
    (HEAD, "add a small sphere on the left of the head", ["add sphere --onto head --side left"]),
])
def test_a_part_put_on_the_side_of_another(tmp_path, setup, words, want):
    lines = dry(tmp_path, setup, words)
    assert lines == want
    sc = _ran(tmp_path, setup, lines)
    part = next(n for n in sc.objects if n not in ("head", "rifle") and (n != "nose" or "nose" in lines[0]))
    plo, phi = sc.bounds(sc.objects[part])
    blo, bhi = sc.bounds(sc.objects["rifle" if "rifle" in words else "head"])
    if "front" in lines[0]:                         # on its front face (-y), pointing out of it
        assert phi[1] <= blo[1] + 1e-3 and phi[1] >= blo[1] - 0.05, (plo, phi, blo, bhi)
    elif "left" in lines[0]:
        assert phi[0] <= blo[0] + 1e-3
    else:                                           # on top
        assert plo[2] >= bhi[2] - 1e-3


@pytest.mark.parametrize("setup,words,want", [
    (HEAD, "turn it so the front faces the camera", ["face head"]),
    (HEAD, "the front of the head is red", ["color head red"]),
    (ROCK, "it is lying on its front", ["upaxis rock -y"]),
    (ROCK, "the front faces +x", ["face rock x"]),
    (ROCK, "spin it around", ["rotate rock z 180"]),
    (ROCK, "center it at the origin", ["center rock"]),
])
def test_face_and_turn_readings_stay(tmp_path, setup, words, want):
    assert dry(tmp_path, setup, words) == want


# ------------------------------------------------------------------------------------- review fixes: close variants
# Close variants of the bench R5 readings: plural parts are added (never the snowman's body moved onto its head), 'it'
# after a new shape is that shape, 'to the left of' / 'from the top of' are no place on a face, 'faces down to 5k' is a
# count, a centring verb before 'its middle is at the origin' asks for a centre, lighting words drop no skeleton, one
# unrig reading cut at 'and' is about the object it names, and the scene's centre is the world's.

SNOW = "add sphere body 0.5; add sphere head 0.3 --onto body"
TABLE = "add cube table 1.2,0.8,0.75; add cube lamp 0.2,0.2,0.4 --at 2,0,0"
STACK = ("add sphere bottom --radius 0.5; add sphere middle --radius 0.35 --onto bottom; "
         "add sphere top --radius 0.25 --onto middle")


def _made(tmp_path, setup):
    from chimera3d.scene import Scene
    return Scene.load(_scene(tmp_path, setup, "made.c3d"))


def _bounds(sc, name):
    lo, hi = sc.bounds(sc.objects[name])
    return np.asarray(lo), np.asarray(hi)


def _on_face(sc, part, base, side):
    """part sits on base's side face, pointing out of it (what add/move --onto --side do)."""
    plo, phi = _bounds(sc, part)
    blo, bhi = _bounds(sc, base)
    k, sign = {"front": (1, -1), "back": (1, 1), "left": (0, -1), "right": (0, 1), "top": (2, 1),
               "bottom": (2, -1)}[side]
    if sign > 0:
        return abs(plo[k] - bhi[k]) < 0.05
    return abs(phi[k] - blo[k]) < 0.05


@pytest.mark.parametrize("setup,words,want", [
    (SNOW, "put two horns on top of the head", ["add cone horn --onto head"]),
    (SNOW, "add horns on top of the head", ["add cone horn --onto head"]),
    (SNOW, "put two noses on the front of the head", ["add cone nose --onto head --side front"]),
    (SNOW, "put spikes on the back of the body", ["add cone spike --onto body --side back"]),
    (SNOW, "add an orange cone and put it on the front of the head",
     ["add cone --onto head --side front --color orange"]),
    (SNOW, "add a cone, then put it on top of the head", ["add cone --onto head"]),
    (SNOW, "add a cone, make it red and put it on top of the head", ["add cone --onto head", "color cone red"]),
    (SNOW, "add a cone called nose and put it on the front of the head", ["add cone nose --onto head --side front"]),
    (TABLE, "add a sphere and put it on top of the table", ["add sphere --onto table"]),
    (STACK, "add a cone and put it on the front of the top sphere", ["add cone --onto top --side front"]),
    (SNOW, "add a nose to the front of the head", ["add cone nose --onto head --side front"]),
    (TABLE, "hang a sphere from the bottom of the table", ["add sphere --onto table --side bottom"]),
])
def test_a_new_part_goes_on_the_other_object_and_nothing_else_moves(tmp_path, setup, words, want):
    """'two horns' once moved the snowman's body onto its head (no horn was added: the part was singular only), and
    'add a cone and put it on ...' moved the only other object: 'it' is the new cone."""
    lines = dry(tmp_path, setup, words)
    assert lines == want
    before = _made(tmp_path, setup)
    sc = _ran(tmp_path, setup, lines)
    for n in before.objects:                       # (what was there stays where it was)
        assert np.allclose(_bounds(sc, n)[0], _bounds(before, n)[0]), n
    new = next(n for n in sc.objects if n not in before.objects)
    side = re.search(r"--side (\w+)", lines[0])
    assert _on_face(sc, new, re.search(r"--onto (\w+)", lines[0]).group(1), side.group(1) if side else "top")


@pytest.mark.parametrize("setup,words", [
    (SNOW, "put the beaks on the front of the head"),
    (TABLE, "move the lamp to the left of the table"),
    (TABLE, "put the lamp to the right of the table"),
    (TABLE, "move the lamp away from the front of the table"),
    (TABLE, "place the lamp at the back of the table"),
    ("add cube stage 4,2,0.5; add sphere ball 0.3 --at 3,3,0", "put the ball at the front of the stage"),
])
def test_beside_and_away_are_no_place_on_a_face(tmp_path, setup, words):
    """'to the left of the table' is beside it (the move command says where: both stand on the floor), 'away from the
    front of' no place at all: none of them hangs the lamp on the table's face, moves another object or makes a
    light of the lamp."""
    objs = [(n, k, False) for n, k, _ in W.View.of_scene(_made(tmp_path, setup)).objects]
    req = W.parse(words, objs)
    assert not [i for i in req.intents if i.op in ("move", "light") or i.args.get("onto")], req.intents


def test_from_the_top_of_the_table_is_where_it_comes_from(tmp_path):
    """It once read 'move lamp --onto table' (and the table was the clause's object before that): the lamp comes off
    the table, onto the floor (ground leaves a part resting on another without --force)."""
    setup = "add cube table 1.2,0.8,0.75; add cube lamp 0.2,0.2,0.4 --onto table"
    lines = dry(tmp_path, setup, "move the lamp from the top of the table to the floor")
    assert lines == ["ground lamp --force"]
    sc = _ran(tmp_path, setup, lines)
    assert abs(_bounds(sc, "lamp")[0][2]) < 1e-6 and abs(_bounds(sc, "table")[0][2]) < 1e-6
    assert dry(tmp_path, "new; " + TABLE, "move the lamp 1 m up from the top of the table") == ["move lamp 0,0,1"]
    assert dry(tmp_path, "new; " + TABLE, "put the lamp at the top of the table") == ["move lamp --onto table"]


@pytest.mark.parametrize("words,want", [
    ("bring the faces down to 5k", ["decimate rock 5000"]),
    ("cut the faces down to 1000", ["decimate rock 1000"]),
    ("take the faces down to 2000", ["decimate rock 2000"]),
    ("faces down to 500", ["decimate rock 500"]),
    ("keep the faces up to 5000", ["decimate rock 5000"]),
    ("faces up to 3000", ["decimate rock 3000"]),
    ("it faces down", ["face rock -z"]),
    ("it faces up", ["face rock z"]),
    ("the rock faces the wrong way", ["face rock y"]),
])
def test_faces_down_to_a_count_is_a_decimate(tmp_path, words, want):
    """'faces' is the verb in 'it faces down', a count in 'bring the faces down to 5k' (that once tipped the rock)."""
    assert dry(tmp_path, "add cube rock 2,1,0.5", words) == want


@pytest.mark.parametrize("words", [
    "center it so its middle is at the origin", "move it so its centre is at the origin",
    "move it so its centre is on the origin", "make sure its base is at the origin",
    "put it so its pivot is at the origin", "move it until its bottom is at the origin",
    "make it so its middle sits at the origin", "center it at the origin so its middle is at the origin"])
def test_a_centring_verb_before_its_middle_at_the_origin_centres_it(tmp_path, words):
    """'its grip is at the origin' alone is a fact (the rifle job); with a verb that moves it, a centre is asked."""
    setup = "add cube rock 1 --at 3,2,1"
    assert dry(tmp_path, setup, words) == ["center rock"]
    sc = _ran(tmp_path, setup, ["center rock"])
    lo, hi = _bounds(sc, "rock")
    assert np.allclose((lo + hi) / 2, 0, atol=1e-6)


def test_lighting_and_shot_words_keep_the_skeleton(tmp_path):
    objs = [("character", "mesh", False), ("key", "light", False), ("fill", "light", False), ("rim", "light", False),
            ("Camera", "camera", False)]
    for words in ("make the lighting static", "remove the rig lights", "delete the rig's lights",
                  "make the shot static", "make the background static", "make the world static", "make the sky static",
                  "make the view static", "make the animation static", "remove the rigging lights"):
        assert not any(i.op == "unrig" for i in W.parse(words, objs).intents), words
    setup = "new; " + _rigged(tmp_path) + "; lights studio"        # (new: dry runs the setup on one scene file)
    for words in ("make the character static", "make the model static", "make them static", "make it static"):
        assert dry(tmp_path, setup, words) == ["unrig character"], words
    assert dry(tmp_path, setup, "remove the rig lights and make it red") == ["color character red"]


@pytest.mark.parametrize("words", ["drop the animations and the skeleton of the hero",
                                   "remove the skeleton and the animations of the hero"])
def test_one_unrig_cut_at_and_is_about_the_object_it_names(tmp_path, words):
    """The piece with no object name once became 'unrig all': the villain lost its skeleton too."""
    import rigkit
    glb = rigkit.rigged_glb(tmp_path / "hero.glb")
    setup = f"import {glb} hero; import {glb} villain; move villain 2,0,0"
    lines = dry(tmp_path, setup, words)
    assert lines == ["unrig hero"]
    sc = _ran(tmp_path, setup, lines)
    assert sc.rig_of(sc.objects["hero"]) is None and sc.rig_of(sc.objects["villain"]) is not None
    one = "new; " + _rigged(tmp_path)
    assert dry(tmp_path, one, "drop the animations and the skeleton of the character") == ["unrig character"]


@pytest.mark.parametrize("words,want", [
    ("rotate it 90 degrees around the centre of the scene", ["rotate rock z 90 --about 0,0,0"]),
    ("spin it around the center of the world", ["rotate rock z 180 --about 0,0,0"]),
    ("rotate it 90 degrees around the origin of the world", ["rotate rock z 90 --about 0,0,0"]),
    ("rotate it 90 degrees around the middle of the scene", ["rotate rock z 90 --about 0,0,0"]),
])
def test_the_centre_of_the_scene_is_the_world_origin(tmp_path, words, want):
    """'the centre of the scene' was read as the rock's own centre: it spun in place instead of going round 0,0,0."""
    setup = "add cube rock 1 --at 3,0,0"
    lines = dry(tmp_path, setup, words)
    assert lines == want
    sc = _ran(tmp_path, setup, lines)
    lo, hi = _bounds(sc, "rock")
    c = (lo + hi) / 2
    assert np.allclose(c[:2], [0, 3] if "90" in want[0] else [-3, 0], atol=1e-6), c


def test_a_turn_around_the_centre_of_another_object(tmp_path):
    lines = dry(tmp_path, TABLE, "rotate the lamp 90 degrees around the center of the table")
    assert lines == ["rotate lamp z 90 --about table"]
    sc = _ran(tmp_path, TABLE, lines)
    lo, hi = _bounds(sc, "lamp")
    assert np.allclose(((lo + hi) / 2)[:2], [0, 2], atol=1e-6)
    assert dry(tmp_path, "new; " + TABLE, "rotate it around the centre of the table") == [
        "rotate lamp z 180 --about table"]


# ------------------------------------------------------------------------------- final review: words that edit
# A keep reads only its own words, a picture's size takes no texture off, more ways to keep one, a static mesh only for
# a rig, turns about the point named, sides named together, a height cut off and a base slab, parts and rings, and no
# glow. Each line ask prints is run as written (_ran) on the same scene.

TEXCRATE = "add cube crate 1; texture crate {img} --project box"


def _poster(tmp_path):
    from PIL import Image
    p = tmp_path / "poster.png"
    Image.new("RGB", (8, 4), (200, 120, 40)).save(p)
    return shlex.quote(str(p))


def _textured(crate):
    return crate.materials[crate.objects["crate"].materials[0]].texture is not None


KEEP_PHRASES = [
    # C1: 'keep ... with its texture' takes the keep and the texture only: the words between are the edit
    ("keep it under 5000 triangles with its textures", ["decimate crate 5000"], True),
    ("make it red and keep it 2 m tall with its texture", ["color crate red --keep-texture", "fit crate 2 height"],
     True),
    ("keep the model under 5k tris with the texture", ["decimate crate 5000"], True),
    ("keep the crate at 2 m wide with its texture", ["fit crate 2 width"], True),
    ("keep it lowpoly with the texture", ["lowpoly crate"], True),
    ("keep it red with the texture", ["color crate red --keep-texture"], True),
    ("make it glossy but keep the red texture", ["material crate glossy"], True),
    ("make it red, keep its blue texture", ["color crate red --keep-texture"], True),
    # C2: a size for the picture takes no texture off (and its number is no size, scale or triangle count)
    ("export it for the web, no textures over 1024 px", ["export crate web"], True),
    ("make it lowpoly, no texture over 1k", ["lowpoly crate"], True),
    ("make it lowpoly with 2k textures", ["lowpoly crate"], True),
    ("resize the textures to 512 and make it glossy", ["material crate glossy"], True),
    ("remove the texture and make it 2 m tall", ["texture crate none", "fit crate 2 height"], False),
    ("remove the textures so it is 2 m tall", ["texture crate none", "fit crate 2 height"], False),
    ("make it glossy, no textures at all", ["material crate glossy", "texture crate none"], False),
    # C4: more ways to keep it; a colour line typed as it is gets the keep too; 'texture intact' is no picture
    ("make it glossy red but keep it textured", ["material crate glossy red --keep-texture"], True),
    ("make it glossy red, preserve the texture", ["material crate glossy red --keep-texture"], True),
    ("make it glossy red and retain the texture", ["material crate glossy red --keep-texture"], True),
    ("make it glossy red, maintain the texture", ["material crate glossy red --keep-texture"], True),
    ("make it red but leave the texture", ["color crate red --keep-texture"], True),
    ("tint the texture red", ["color crate red --keep-texture"], True),
    ("make it glossy red, texture intact", ["material crate glossy red --keep-texture"], True),
    ("make it glossy red, texture kept", ["material crate glossy red --keep-texture"], True),
    ("make it red, texture stays", ["color crate red --keep-texture"], True),
    ("material crate glossy red, keep the texture", ["material crate glossy red --keep-texture"], True),
    ("color crate red, keep the texture", ["color crate red --keep-texture"], True),
    ("keep the crate textured and make it red", ["color crate red --keep-texture"], True),
    ("tint it red", ["color crate red"], False),
    ("make it red and leave the texture off", ["color crate red"], False),
    # re-review W1: taking a texture off that names its size takes it off (never a delete of the crate, or no edit)
    ("remove the crate's 4k textures", ["texture crate none"], False),
    ("remove the 2k texture from the crate", ["texture crate none"], False),
    ("remove the crate's textures over 1024 px", ["texture crate none"], False),
    ("take the 2k texture off", ["texture crate none"], False),
    ("get rid of the 4k textures", ["texture crate none"], False),
    ("strip off the 2k textures", ["texture crate none"], False),
    # W2: a picture's size with the object named, with no relation word or with no number: no decimate, scale or fit
    ("reduce the crate's textures to 512 px and make it glossy", ["material crate glossy"], True),
    ("shrink the crate's textures to 1k, make it glossy", ["material crate glossy"], True),
    ("texture size 1024, make it glossy", ["material crate glossy"], True),
    ("make the texture smaller and make it glossy", ["material crate glossy"], True),
    ("drop the textures of the crate to 1024, make it glossy", ["material crate glossy"], True),
    ("scale the textures down by half, make it glossy", ["material crate glossy"], True),       # (was scale crate 0.5)
    # W3: a 'not' in front of 'stay textured' takes it off
    ("make it red, it should not stay textured", ["color crate red"], False),
    ("make it glossy red, it shouldn't remain textured", ["material crate glossy red"], False),
]


@pytest.mark.parametrize("words,want,kept", KEEP_PHRASES, ids=[p[0][:40] for p in KEEP_PHRASES])
def test_keep_and_picture_size_words_on_a_textured_crate(tmp_path, words, want, kept):
    """C1: 'keep it under 5000 triangles with its textures' found no edit (the keep took every word up to 'texture');
    C2: 'no textures over 1024 px' took the texture off; C4: 'keep it textured', 'preserve the texture' and 'material
    crate glossy red, keep the texture' lost it, and 'texture intact' stopped the ask as a picture called intact."""
    setup = TEXCRATE.format(img=_poster(tmp_path))
    assert dry(tmp_path, setup, words) == want
    assert _textured(_ran(tmp_path, setup, want)) is kept


def test_a_picture_size_is_said_not_understood_and_keeps_the_texture_in_a_head(tmp_path, _isolated_data):
    """C2 on the mesh-tweaks Head's route (open; ask --out): the file keeps its picture, and the size limit is in the
    clauses no rule understood (the Head's reply says so), as at 795de6a."""
    from chimera3d.io.gltf import parse_glb
    crate = tmp_path / "crate.glb"
    ok, res = run(TEXCRATE.format(img=_poster(tmp_path)) + f"; export {crate}", scene=str(tmp_path / "make.c3d"))
    assert ok, res[-1]["message"]
    for i, (words, unknown, images) in enumerate((
            ("export it for the web, no textures over 1024 px", ["no textures over 1024 px"], 1),
            ("make it glossy red but keep it textured", [], 1),
            # re-review W2: 'scale crate 1024' (a 1000 m crate) and 'decimate crate 0.5' were written
            ("export it for the web, texture size 1024 px", ["texture size 1024 px"], 1),
            ("reduce the crate's textures to 512 px, make it glossy", ["reduce the crate's textures to 512 px"], 1),
            # W1: 'delete crate' left nothing to export
            ("remove the crate's 4k textures", [], 0))):
        out = tmp_path / ("out" + str(i))
        ok, res = run(f"open {crate}; ask {shlex.quote(words)} --out {out}", scene=str(tmp_path / "head.c3d"))
        assert ok and res[-1]["data"]["unknown"] == unknown, res[-1]
        assert not any(ln.split()[0] in ("scale", "decimate", "fit", "delete") for ln in res[-1]["data"]["lines"])
        glb = [f for f in os.listdir(out) if f.endswith(".glb")]
        doc, _ = parse_glb((out / glb[0]).read_bytes(), glb[0])
        assert len(doc.get("images", [])) == images, words
        mn, mx = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]["min"], \
            doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]["max"]
        assert np.allclose(np.subtract(mx, mn), 1.0, atol=1e-4), words      # (the crate, its size kept)


def test_the_agent_texture_notes_read_the_same_words(tmp_path):
    """The agent's note told models 'texture crate none' for 'no textures over 1024 px', and gave nothing for 'keep it
    textured' (agent.request_notes reads words.keeps_texture and texture_says)."""
    from chimera3d import agent
    from chimera3d.cli import Session
    ses = Session(_scene(tmp_path, TEXCRATE.format(img=_poster(tmp_path))))
    notes = agent.request_notes("Export the crate for the web as crate_web.glb, no textures over 1024 px.", ses)
    assert not any("texture crate none" in n for n in notes), notes
    for words in ("Make the crate glossy red but keep it textured, and export it as crate_red.glb.",
                  "Make the crate glossy red, preserve the texture, and export it as crate_red.glb."):
        assert W.keeps_texture(words)
        assert any("--keep-texture" in n for n in agent.request_notes(words, ses)), words
    assert not W.keeps_texture("make it red and leave the texture off") and not W.keeps_texture("tint it red")
    # re-review W3: a 'not' in front of 'stay textured' (the agent was told to type --keep-texture)
    for words in ("Make the crate red; it should not stay textured. Export it as crate_red.glb.",
                  "nothing should stay textured", "it should never stay textured"):
        assert not W.keeps_texture(words), words
    assert not any("--keep-texture" in n for n in agent.request_notes(
        "Make the crate red; it should not stay textured. Export it as crate_red.glb.", ses))
    assert W.keeps_texture("make it red, it stays textured") and W.keeps_texture("I don't mind if it stays textured")


def test_a_rigged_model_made_static_in_a_head_writes_no_skeleton(tmp_path, _isolated_data):
    """C3: through the Head's route (open <rigged glb>; ask --out) the written file has no skin and no animations."""
    import rigkit
    from chimera3d.io.gltf import parse_glb
    glb = rigkit.rigged_glb(tmp_path / "ranger.glb")
    out = tmp_path / "out"
    words = "turn it into one static mesh with no skeleton or animations, 1.8 m tall"
    ok, res = run(f"open {glb}; ask {shlex.quote(words)} --out {out}", scene=str(tmp_path / "head.c3d"))
    assert ok, res[-1]["message"]
    lines = res[-1]["data"]["lines"]
    assert lines[0].startswith("unrig ") and lines[1].startswith("fit ") and not res[-1]["data"]["unknown"]
    glb = [f for f in os.listdir(out) if f.endswith(".glb")]
    doc, _ = parse_glb((out / glb[0]).read_bytes(), glb[0])
    assert len(glb) == 1 and not doc.get("skins") and not doc.get("animations")


def test_unrig_only_for_a_rig_runs_first_and_reads_bake(tmp_path):
    """C3: 'unrig crate' on a crate with no skeleton said nothing to do; it is no line now, with a note. An unrig runs
    before the other edits; 'bake it to a static mesh' leaves no word unread."""
    path = _scene(tmp_path, ROCK)
    ok, res = run("ask 'make it a static mesh, 2 m tall' --dry", scene=path)
    assert ok and res[-1]["data"]["lines"] == ["fit rock 2 height"]
    assert "static already: no mesh here has a skeleton" in res[-1]["data"]["notes"]
    setup = "new; " + _rigged(tmp_path)
    assert dry(tmp_path, setup, "make it 1.8 m tall and remove the skeleton") == ["unrig character",
                                                                                  "fit character 1.8 height"]
    path = _scene(tmp_path, setup)
    ok, res = run("ask 'bake it to a static mesh' --dry", scene=path)
    assert ok and res[-1]["data"]["lines"] == ["unrig character"] and not res[-1]["data"]["notes"], res[-1]


FIG = "add cone fig 0.4,0.3,1.8"           # (its origin at its feet)


@pytest.mark.parametrize("setup,words,want", [
    (RIFLE, "rotate it 90 degrees in place", ["rotate rifle z 90 --about center"]),
    (RIFLE, "turn it half a turn, in place", ["rotate rifle z 180 --about center"]),
    (RIFLE, "spin it 45 degrees around itself", ["rotate rifle z 45 --about center"]),
    (FIG, "rotate it 90 degrees about x in place", ["rotate fig x 90 --about center"]),
    (RIFLE, "rotate it 90 degrees about the point 1,2,0", ["rotate rifle z 90 --about 1,2,0"]),
    (RIFLE, "rotate it 90 degrees around 1, 2, 0", ["rotate rifle z 90 --about 1,2,0"]),
    (RIFLE, "rotate it about (1,2,0) by 90 degrees", ["rotate rifle z 90 --about 1,2,0"]),
    (RIFLE, "rotate it 90 degrees about zero", ["rotate rifle z 90 --about 0,0,0"]),
    (RIFLE, "rotate it 90 degrees around the world", ["rotate rifle z 90 --about 0,0,0"]),
])
def test_a_turn_goes_about_the_point_the_words_name(tmp_path, setup, words, want):
    """C5: 'in place' and a point were left out ('did not use: place'), so the turn went about the model's origin."""
    lines = dry(tmp_path, setup, words)
    assert lines == want
    name = lines[0].split()[1]
    lo, hi = _bounds(_made(tmp_path, setup), name)
    c0 = (lo + hi) / 2
    lo, hi = _bounds(_ran(tmp_path, setup, lines), name)
    c1 = (lo + hi) / 2
    about = lines[0].rsplit(" ", 1)[1]
    if about == "center":                           # (its box's centre stays where it was; kept on the ground)
        assert np.allclose(c1[:2], c0[:2], atol=1e-6), (c0, c1)
    else:                                           # (its centre went round the point, 90 about z)
        p = np.array([float(v) for v in about.split(",")])
        want_c = p + np.array([-(c0[1] - p[1]), c0[0] - p[0], c0[2] - p[2]])
        assert np.allclose(c1, want_c, atol=1e-6), (c1, want_c)


def test_a_unit_vector_after_around_is_the_axis_and_other_numbers_a_point(tmp_path):
    """'around 1,0,0' with no axis named is the x axis (as a direction is written); 'the point 1,0,0', a point with
    other numbers, or an axis named too are where the turn goes (--about)."""
    for words, want in (("rotate it 90 degrees around 1,0,0", ["rotate rifle x 90"]),
                        ("rotate it 90 degrees around 0, 0, -1", ["rotate rifle z -90"]),
                        ("rotate it 45 degrees around the axis 0,1,0", ["rotate rifle y 45"]),
                        ("rotate it 90 degrees about the point 1,0,0", ["rotate rifle z 90 --about 1,0,0"]),
                        ("rotate it 90 degrees about x around 1,0,0", ["rotate rifle x 90 --about 1,0,0"])):
        lines = dry(tmp_path, "new; " + RIFLE, words)
        assert lines == want, words
        _ran(tmp_path, "new; " + RIFLE, lines)


BOX = "add cube box 1"


@pytest.mark.parametrize("setup,words,want,size", [
    (BOX, "make it 2 m wide, 1 m deep and 0.5 m tall", ["size box 2,1,0.5"], (2, 1, 0.5)),
    (BOX, "size it 2,1,0.5", ["size box 2,1,0.5"], (2, 1, 0.5)),
    (BOX, "make it 2 by 1 by 0.5 m", ["size box 2,1,0.5"], (2, 1, 0.5)),
    (BOX, "make it 2x1x0.5 m", ["size box 2,1,0.5"], (2, 1, 0.5)),
    (BOX, "resize it to 2 x 1 x 0.5 m", ["size box 2,1,0.5"], (2, 1, 0.5)),
    (BOX, "make it 200 x 100 x 50 cm", ["size box 2,1,0.5"], (2, 1, 0.5)),
    (BOX, "make it 2 m wide and 0.5 m tall", ["size box 2,-,0.5"], (2, 1, 0.5)),
    (BOX, "2m wide 1m deep", ["size box 2,1,-"], (2, 1, 1)),
    (BOX, "width 2 m, height 0.5 m", ["size box 2,-,0.5"], (2, 1, 0.5)),
    (BOX, "make it 2 m wide, red, and 1 m tall", ["size box 2,-,1", "color box red"], (2, 1, 1)),
    (BOX, "make it 2 m long and 30 cm wide", ["size box length 2 width 0.3"], (2, 0.3, 1)),
    (BOX, "scale it 2,1,0.5", ["scale box 2,1,0.5"], (2, 1, 0.5)),
    (BOX, "scale it 2x", ["scale box 2"], (2, 2, 2)),                       # (one number: still a scale)
    (BOX, "make it 2 m wide", ["fit box 2 width"], (2, 2, 2)),               # (one side: still a fit)
    ("add cube table 1.2,0.8,0.75", "make the table 2 by 1 m", ["size table 2,1,-"], (2, 1, 0.75)),
    ("add cube sign 1,0.05,0.5", "make the sign 2 by 1 m", ["size sign 2,-,1"], (2, 0.05, 1)),
    ("", "a cube 2 by 1 by 0.5 m", ["add cube --size 2,1,0.5"], (2, 1, 0.5)),
    # re-review W13: a decimal comma before a length is one number; two numbers by a comma before a side are no list
    (BOX, "make it 2,5 m tall", ["fit box 2.5 height"], (2.5, 2.5, 2.5)),
    (BOX, "make it 2, 1 m tall", ["fit box 1 height"], (1, 1, 1)),
    (BOX, "make it 1,75 m wide and 0,5 m deep", ["size box 1.75,0.5,-"], (1.75, 0.5, 1)),
    ("", "add a cube 2,5 m wide", ["add cube --size 2.5"], (2.5, 2.5, 2.5)),
])
def test_sides_named_together_are_one_size_line(tmp_path, setup, words, want, size):
    """C7: three sides were three fits (each in proportion: only the last held), and '2,1,0.5' or '2 by 1 by 0.5 m'
    dropped numbers ('scale box 2', 'fit box 0.5')."""
    lines = dry(tmp_path, setup, words)
    assert lines == want
    sc = _ran(tmp_path, setup, lines)
    name = next(n for n in sc.objects)
    lo, hi = _bounds(sc, name)
    assert np.allclose(hi - lo, size, atol=1e-6), (hi - lo)


def _robot_on_slab(path):
    """A 0.4x0.3x0.5 robot standing on a 2x2 m, 3 cm slab, all one mesh (what a 3D generator gives)."""
    from chimera3d import mesh_utils as mu
    from chimera3d.ops.edit import subdivide_once
    from chimera3d.scene import Mesh, Obj, Scene

    def box(sx, sy, sz, c):
        p = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * [sx, sy, sz] + c
        f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                      [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        return Mesh(positions=p, faces=f)
    slab = box(2, 2, 0.03, (0, 0, -0.265))
    for _ in range(3):
        slab = subdivide_once(slab, False)
    sc = Scene()
    sc.add(Obj("robot", "mesh", mu.concat_meshes([slab, box(0.4, 0.3, 0.5, (0, 0, 0))])))
    sc.save(path)
    return path


@pytest.mark.parametrize("words,want", [
    ("cut off the bottom 3 cm", ["cut robot bottom 0.03"]),
    ("remove the bottom 3 cm", ["cut robot bottom 0.03"]),
    ("cut 3 cm off the bottom", ["cut robot bottom 0.03"]),
    ("trim 3 cm from the bottom", ["cut robot bottom 0.03"]),
    ("cut off the top 10 cm", ["cut robot top 0.1"]),
    ("cut off the bottom 10%", ["cut robot bottom 10%"]),
    ("remove the slab", ["clean robot --slab"]),
    ("cut the base off", ["clean robot --slab"]),
    ("get rid of the base plate", ["clean robot --slab"]),
    ("remove the slab so only the robot is left", ["clean robot --slab"]),
    # re-review W5: a second height after 'and' or 'then' (no verb of its own) is a cut too, never a fit to its length
    ("remove the bottom 3 cm and the top 5 cm", ["cut robot bottom 0.03", "cut robot top 0.05"]),
    ("cut 3 cm off the bottom and 5 cm off the top", ["cut robot bottom 0.03", "cut robot top 0.05"]),
    ("cut off the bottom 3 cm, then the top 5 cm", ["cut robot bottom 0.03", "cut robot top 0.05"]),
    ("remove 3 cm from the bottom and 5 cm from the top", ["cut robot bottom 0.03", "cut robot top 0.05"]),
    ("remove the slab and the bottom 1 cm", ["clean robot --slab", "cut robot bottom 0.01"]),
    ("remove the big flat floor slab", ["clean robot --slab"]),
])
def test_a_height_cut_off_and_a_base_slab_are_cut_and_clean(tmp_path, words, want):
    """C8: 'cut off the bottom 3 cm' was 'fit robot 0.03' (the model shrunk to 3 cm) and 'remove the slab so only the
    robot is left' deleted the robot."""
    path = _robot_on_slab(str(tmp_path / "slab.c3d"))
    ok, res = run(f"ask {shlex.quote(words)} --dry", scene=path)
    assert ok and res[-1]["data"]["lines"] == want, res[-1]
    ok, res = run("; ".join(want), scene=path)
    assert ok, res[-1]["message"]
    from chimera3d.scene import Scene
    lo, hi = _bounds(Scene.load(path), "robot")
    assert hi[2] - lo[2] > 0.4 and hi[0] - lo[0] > 0.3          # (the robot is there, never 3 cm)
    if "slab" in want[0] or "bottom 0.03" in want[0]:
        assert hi[0] - lo[0] < 0.5                                # (and the slab is gone)


def test_slab_words_only_for_a_mesh_on_one_and_the_robot_is_never_deleted(tmp_path):
    for words in ("remove the slab", "remove the slab so only the box is left"):
        path = _scene(tmp_path, BOX)
        ok, res = run(f"ask {shlex.quote(words)} --dry", scene=path)
        assert not ok and "no 3D edit found" in res[-1]["message"] and "delete" not in res[-1]["message"]
    assert dry(tmp_path, "new; " + BOX + "; add cube slab 2,2,0.1 --at 3,0,0", "remove the slab") == ["delete slab"]
    assert dry(tmp_path, "new; " + TWO, "remove the tree so only the rock is left") == ["delete tree"]


@pytest.mark.parametrize("setup,words,want", [
    (NOSE, "move the nose onto the head", ["move nose --onto head"]),
    (NOSE, "put the nose onto the head", ["move nose --onto head"]),
    ("", "a gold torus 0.3 m across, standing upright with its hole facing the front",
     ["add torus --size 0.3 --upright --color gold"]),
    ("", "add a torus standing upright", ["add torus --upright"]),
    ("", "add a disc standing upright", ["add disc --upright"]),
    ("", "add a torus, make it stand upright", ["add torus --upright"]),
    ("add torus ring 0.3", "make the ring stand up with its hole facing the front", ["face ring z"]),
    ("add torus ring 0.3", "turn the ring so its hole faces the front", ["face ring z"]),
])
def test_parts_go_onto_another_and_rings_stand_up(tmp_path, setup, words, want):
    """C9: 'move the nose onto the head' found no edit; a torus 'standing upright with its hole facing the front' was
    made flat (face only said how to stand it up)."""
    lines = dry(tmp_path, setup, words)
    assert lines == want
    sc = _ran(tmp_path, setup, lines)
    if "nose" in words:
        assert _on_face(sc, "nose", "head", "top")
    else:                                           # (standing: its hole faces the front, -y, so y is its thin side)
        name = next(n for n in sc.objects)
        lo, hi = _bounds(sc, name)
        d = hi - lo
        assert d[1] < d[0] - 1e-6 and d[1] < d[2] - 1e-6, d


GLOWING = "text HELLO --glow --color pink"
NEON = "add cube crate 1; material crate neon"


@pytest.mark.parametrize("setup,words,want", [
    (GLOWING, "turn off the glow", ["text --name hello --no-glow"]),
    (GLOWING, "no glow", ["text --name hello --no-glow"]),
    (GLOWING, "make it not glow", ["text --name hello --no-glow"]),
    (GLOWING, "it shouldn't glow", ["text --name hello --no-glow"]),
    (GLOWING, "stop the glow", ["text --name hello --no-glow"]),
    (GLOWING, "remove the glow", ["text --name hello --no-glow"]),
    (GLOWING, "don't make it glow", ["text --name hello --no-glow"]),
    (GLOWING, "make it red, not glowing", ["color hello red", "text --name hello --no-glow"]),
    (NEON, "turn off the glow", ["material crate matte"]),
    (NEON, "make it matte, no glow", ["material crate matte"]),
    (NEON, "make it glossy and stop it glowing", ["material crate glossy"]),
    (NEON, "without the neon", ["material crate matte"]),
    ("", "make 3d text that says HELLO in pink, no glow", ["text HELLO --color pink"]),
    # re-review W6: a glow taken off beside a neon look (either way round): the look keeps its colour and glows not
    ("add cube crate 1", "make it neon pink but not glowing", ["material crate matte pink"]),
    (NEON, "make it neon green but not glowing", ["material crate matte green"]),
    ("text HELLO", "make it neon pink but not glowing", ["material hello matte pink"]),
    ("text HELLO", "no glow, make it neon pink", ["material hello matte pink"]),
    (GLOWING, "make it neon blue, no glow", ["material hello matte blue"]),
])
def test_glow_said_with_a_not_takes_the_glow_off(tmp_path, setup, words, want):
    """C12: 'turn off the glow', 'no glow' and 'make it not glow' were 'material <obj> emissive': it glowed. W6: 'make it
    neon pink but not glowing' still glowed ('nothing here glows' said the note)."""
    path = _scene(tmp_path, setup)
    ok, res = run(f"ask {shlex.quote(words)} --dry", scene=path)
    assert ok and not any("glows" in n for n in res[-1]["data"]["notes"]), res[-1]
    lines = res[-1]["data"]["lines"]
    assert lines == want
    sc = _ran(tmp_path, setup, lines)
    assert all(float(m.emission_strength) == 0 for m in sc.materials.values()), [
        (m.name, m.preset, m.emission_strength) for m in sc.materials.values()]


def test_glow_off_reads_a_not_and_nothing_glowing_gets_a_note(tmp_path):
    for words, want in (("no glow", True), ("turn the glow off", True), ("make it glow", False),
                        ("glow in the dark paint", False), ("Make 3D text HELLO in pink, no glow.", True),
                        ("make it glowing red", False), ("it doesn't glow", True)):
        assert W.glow_off(words) is want, words
    assert dry(tmp_path, "text HELLO", "make it glow") == ["material hello emissive"]     # (a glow asked: still one)
    path = _scene(tmp_path, "new; " + ROCK)
    ok, res = run("ask 'no glow' --dry", scene=path)
    assert ok and res[-1]["data"]["lines"] == []
    assert "nothing here glows: no glow to turn off" in res[-1]["data"]["notes"]


# ------------------------------------------------------------------- re-review: the final-review fixes, made whole
# A texture taken off that names its size, a light or a pole beside a new plane, a cut said twice, a neon look said with
# no glow, a light's glow, a side after 'onto', what a delete keeps, a colour or a size after a turn, a slab described,
# a decimal comma and 'all of its textures'. Every line ask prints runs as written (_ran).

def test_a_texture_taken_off_from_two_crates_names_no_picture_size(tmp_path):
    """W1: 'of the 2 crates' and 'in 2 places' were read as a picture's size: no edit found (the texture stayed)."""
    img = _poster(tmp_path)
    setup = TEXCRATE.format(img=img) + f"; add cube crate2 1 --at 3,0,0; texture crate2 {img} --project box"
    for words in ("remove the texture of the 2 crates", "remove the texture in 2 places"):
        lines = dry(tmp_path, "new; " + setup, words)
        assert lines == ["texture all none"], words
        sc = _ran(tmp_path, "new; " + setup, lines)
        assert sorted(sc.objects) == ["crate", "crate2"] and not _textured(sc)
        assert sc.materials[sc.objects["crate2"].materials[0]].texture is None


@pytest.mark.parametrize("words,want,unknown", [
    ("add a plane and a light shining vertically down on it", ["add plane", "light point"], []),
    ("add a plane, then a sun pointing vertically down", ["add plane", "light sun"], []),
    ("add a plane and a vertical pole", ["add plane"], ["a vertical pole"]),
    ("add a floor plane, and a camera looking at it vertically", ["add plane"], ["a camera looking at it vertically"]),
])
def test_an_upright_word_about_something_else_leaves_the_plane_flat(tmp_path, words, want, unknown):
    """W4: the plane added before stood up ('add plane --upright') for any later upright word: a floor became a wall."""
    path = _scene(tmp_path, "")
    ok, res = run(f"ask {shlex.quote(words)} --dry", scene=path)
    assert ok and res[-1]["data"]["lines"] == want and res[-1]["data"]["unknown"] == unknown, res[-1]
    lo, hi = _bounds(_ran(tmp_path, "", want), "plane")
    assert hi[2] - lo[2] < 1e-6 and hi[0] - lo[0] > 0.5          # (flat on the floor)


def test_a_ring_said_upright_on_the_floor_still_stands(tmp_path):
    """W4's check reads the words after the upright ones: the floor, the front and -Y say where the ring stands."""
    words = ("Make a gold ring: a torus about 0.3 m across, standing upright on the floor with its hole facing the "
             "front (-Y), with a shiny gold metal material.")
    lines = dry(tmp_path, "", words)
    assert lines[0] == "add torus --size 0.3 --upright --color gold", lines
    lo, hi = _bounds(_ran(tmp_path, "", lines), "torus")
    d = hi - lo
    assert d[1] < d[0] and d[1] < d[2], d


def test_a_light_or_a_camera_has_no_glow_to_turn_off(tmp_path):
    """W8: 'turn off the glow of the lamp' wrote 'material lamp matte', which stopped the ask (a light is no mesh)."""
    for setup, words, who in (("light point lamp --at 0,0,3", "turn off the glow of the lamp", "lamp is a light"),
                              ("add cube crate 1; light point lamp --at 0,0,3", "the lamp shouldn't glow",
                               "lamp is a light"),
                              ("camera; add cube crate 1", "the camera shouldn't glow", "Camera is a camera")):
        path = _scene(tmp_path, "new; " + setup)
        ok, res = run(f"ask {shlex.quote(words)}", scene=path)
        assert ok and res[-1]["data"]["lines"] == [], res[-1]
        assert any(n.startswith(who) for n in res[-1]["data"]["notes"]), res[-1]["data"]["notes"]
    path = _scene(tmp_path, "new; add cube crate 1; add cube barrel 1 --at 3,0,0")     # (the crate is made to glow)
    ok, res = run("ask 'make the crate neon pink. the barrel should not glow' --dry", scene=path)
    assert ok and res[-1]["data"]["lines"] == ["material crate neon pink"]
    assert res[-1]["data"]["notes"] == ["barrel does not glow: no glow to turn off"]


@pytest.mark.parametrize("words,want,side", [
    ("stick the nose onto the head's front", ["move nose --onto head --side front"], "front"),
    ("move the nose onto the head at the front", ["move nose --onto head --side front"], "front"),
    ("put the nose onto the head's left side", ["move nose --onto head --side left"], "left"),
    ("put the nose on the head's back", ["move nose --onto head --side back"], "back"),
])
def test_a_side_said_after_onto_its_object_is_that_side(tmp_path, words, want, side):
    """W9: "onto the head's front" put the nose on top ('did not use: front')."""
    assert dry(tmp_path, NOSE, words) == want
    assert _on_face(_ran(tmp_path, NOSE, want), "nose", "head", side)


THREE = "add cube rock 1; add cone tree 1 --at 2,0,0; add sphere bush 1 --at 4,0,0"


@pytest.mark.parametrize("words,want,left", [
    ("remove the bush so only the rock and the tree are left", ["delete bush"], {"rock", "tree"}),
    ("remove everything except the rock", ["delete tree", "delete bush"], {"rock"}),
    ("remove the bush but keep the rock", ["delete bush"], {"rock", "tree"}),
    ("remove the tree and the bush so only the rock is left", ["delete tree", "delete bush"], {"rock"}),
    ("delete all except the bush", ["delete rock", "delete tree"], {"bush"}),
    ("remove everything but the rock", ["delete tree", "delete bush"], {"rock"}),
    ("remove the tree and the bush", ["delete tree", "delete bush"], {"rock"}),
    ("remove the bush from the tree", ["delete bush"], {"rock", "tree"}),
    ("don't remove the rock, make it red", ["color rock red"], {"rock", "tree", "bush"}),
    ("remove the rock and the tree is fine", ["delete rock"], {"tree", "bush"}),
    ("delete the rock, all done", ["delete rock"], {"tree", "bush"}),             # ('all' after no verb: no delete all)
    ("make the rock red and delete everything else", ["color rock red", "delete tree", "delete bush"], {"rock"}),
    ("keep the rock, remove the rest", ["delete tree", "delete bush"], {"rock"}),
    ("only the rock should stay, delete the others", ["delete tree", "delete bush"], {"rock"}),
])
def test_a_delete_never_takes_what_the_words_keep(tmp_path, words, want, left):
    """W10: 'remove the bush but keep the rock' deleted the rock, 'remove everything except the rock' too, and 'the bush'
    after 'and' was dropped: the kept object is read over the whole request, every other object named goes."""
    assert dry(tmp_path, THREE, words) == want
    assert set(_ran(tmp_path, THREE, want).objects) == left


def test_slab_words_on_a_mesh_with_no_slab_delete_nothing(tmp_path):
    """W10: 'remove the slab from the box' deleted the box (no slab under it): the words are taken, with a note."""
    path = _scene(tmp_path, BOX)
    ok, res = run("ask 'remove the slab from the box' --dry", scene=path)
    msg = res[-1]["message"]
    assert not ok and "no 3D edit found" in msg and "delete" not in msg and "no base slab found on box" in msg, msg
    ok, res = run("ask 'remove the base from the box, make it red' --dry", scene=path)
    assert ok and res[-1]["data"]["lines"] == ["color box red"]
    assert res[-1]["data"]["notes"] == ["no base slab found on box: nothing to cut off"]


@pytest.mark.parametrize("words,want,size", [
    ("rotate it 180 degrees, red", ["rotate box z 180", "color box red"], (1, 1, 1)),
    ("rotate it 90 degrees, 2 m tall", ["rotate box z 90", "fit box 2 height"], (2, 2, 2)),
    ("turn it 90 degrees, 50% smaller", ["rotate box z 90", "scale box 0.5"], (0.5, 0.5, 0.5)),
    ("make it 2 m wide, rotate it 90 degrees, 1 m deep", ["fit box 2 width", "rotate box z 90", "fit box 1 depth"],
     (1, 1, 1)),
    ("rotate it 90 degrees, 2 m wide and 1 m deep", ["rotate box z 90", "size box 2,1,-"], (2, 1, 1)),
    ("rotate it 90 degrees, then 2 m to the left", ["rotate box z 90", "move box -2,0,0"], (1, 1, 1)),   # (a move)
    # (a clause that turns on its own still carries the turn)
    ("rotate 90 on z and 45 on x", ["rotate box z 90", "rotate box x 45"], None),
    ("rotate it 90 degrees, then 45", ["rotate box z 90", "rotate box z 45"], None),
])
def test_a_colour_or_a_size_after_a_turn_is_no_turn(tmp_path, words, want, size):
    """W11: a clause with no verb after a turn got 'rotate' put in front: 'red' and '2 m tall' became more turns."""
    assert dry(tmp_path, BOX, words) == want
    sc = _ran(tmp_path, BOX, want)
    if size is not None:
        lo, hi = _bounds(sc, "box")
        assert np.allclose(hi - lo, size, atol=1e-6), hi - lo


def test_the_bench_slab_request_keeps_the_robot_and_drops_the_slab(tmp_path, _isolated_data):
    """W12: the slab described ('a big flat floor slab about 3 cm thick ..., much wider than the robot') was read as
    'add plane --size 0.03' and 'scale robot 1.5,1,1', and robot_only.glb held the plane alone."""
    from chimera3d.io.gltf import parse_glb
    glb = tmp_path / "robot.glb"
    ok, res = run(f"open {_robot_on_slab(str(tmp_path / 'slab.c3d'))}; export {glb}", scene=str(tmp_path / "x.c3d"))
    assert ok, res[-1]["message"]
    words = ("The robot (object robot) came from a 3D generator, which put it on a big flat floor slab about 3 cm thick "
             "at the very bottom, much wider than the robot. Remove the slab so only the robot is left, put the robot on "
             "the floor (z=0) in the middle, and export it as robot_only.glb.")
    out = tmp_path / "out"
    ok, res = run(f"open {glb}; ask {shlex.quote(words)} --out {out}", scene=str(tmp_path / "head.c3d"))
    assert ok, res[-1]["message"]
    assert res[-1]["data"]["lines"][:3] == ["clean robot --slab", "center robot xy", "ground robot"]
    doc, _ = parse_glb((out / "robot_only.glb").read_bytes(), "robot_only.glb")
    assert len(doc["meshes"]) == 1
    acc = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    size = np.subtract(acc["max"], acc["min"])                         # (glTF is Y-up: x, height, depth)
    assert np.allclose(size, (0.4, 0.5, 0.3), atol=0.02), (acc["min"], acc["max"])
    path = _robot_on_slab(str(tmp_path / "slab2.c3d"))
    for words in ("it stands on a slab about 3 cm thick", "much wider than the robot"):
        ok, res = run(f"ask {shlex.quote(words)} --dry", scene=path)
        assert not ok and "no 3D edit found" in res[-1]["message"], res[-1]


def test_all_of_its_textures_is_no_target(tmp_path):
    """W14: 'keep it 2 m tall with all of its textures' read 'all' as every object: the barrel was resized too."""
    setup = TEXCRATE.format(img=_poster(tmp_path)) + "; add cube barrel 1 --at 3,0,0"
    for words, want in (("make the crate red and keep it 2 m tall with all of its textures",
                         ["color crate red --keep-texture", "fit crate 2 height"]),
                        ("make the crate red and keep it under 5000 triangles with all of its textures",
                         ["color crate red --keep-texture", "decimate crate 5000"]),
                        ("make the crate red and keep it 2 m tall with all the textures",
                         ["color crate red --keep-texture", "fit crate 2 height"])):
        lines = dry(tmp_path, "new; " + setup, words)
        assert lines == want, words
        sc = _ran(tmp_path, "new; " + setup, lines)
        lo, hi = _bounds(sc, "barrel")
        assert np.allclose(hi - lo, 1.0) and _textured(sc), words
    assert dry(tmp_path, "new; " + setup, "remove all the textures") == ["texture all none"]     # ('all' still all)


# ---------------------------------------------------------------------------------------------- several objects
LIST2 = "add cube crate 1; add cylinder barrel 0.5 1 --at 2,0,0"
LIST3 = LIST2 + "; add sphere ball 0.5 --at -2,0,0"


def _colour(sc, name):
    mats = sc.objects[name].materials
    return tuple(sc.materials[mats[0]].color[:3]) if mats else None


@pytest.mark.parametrize("words,want", [
    ("make the crate and the barrel red", ["color crate red", "color barrel red"]),
    ("paint the crate and barrel blue", ["color crate blue", "color barrel blue"]),
    ("scale the crate and the barrel by 2", ["scale crate 2", "scale barrel 2"]),
    ("rotate the crate and the barrel 45 degrees", ["rotate crate z 45", "rotate barrel z 45"]),
    ("the crate and the barrel should be red", ["color crate red", "color barrel red"]),
    ("make the crate and the barrel red, 2 m tall",
     ["color crate red", "color barrel red", "fit crate 2 height", "fit barrel 2 height"]),
    ("make the crate and the barrel red, then rotate them 90 degrees",
     ["color crate red", "color barrel red", "rotate crate z 90", "rotate barrel z 90"]),
    ("the crate and the barrel, make them red", ["color crate red", "color barrel red"]),
    ("turn the crate and the barrel half a turn, clockwise", ["rotate crate z -180", "rotate barrel z -180"]),
    ("smooth the crate, the barrel and the ball", ["smooth crate", "smooth barrel", "smooth ball"]),
    ("move the crate and the barrel 1 m to the left", ["move crate -1,0,0", "move barrel -1,0,0"]),
    # (as before: each its own edit, a delete names both, one verb each)
    ("make the crate red and the barrel blue", ["color crate red", "color barrel blue"]),
    ("delete the crate and the barrel", ["delete crate", "delete barrel"]),
    ("rotate the crate and make the barrel red", ["rotate crate z 90", "color barrel red"]),
    ("Rotate the crate. The barrel should be red.", ["rotate crate z 90", "color barrel red"]),    # (two sentences)
    # (F2: an amount said for each object is that object's; an object named after the edit gets the same)
    ("scale the crate by 2 and the barrel by 3", ["scale crate 2", "scale barrel 3"]),
    ("rotate the crate 90 and the barrel 45", ["rotate crate z 90", "rotate barrel z 45"]),
    ("decimate the crate to 50% and the barrel to 25%", ["decimate crate 0.5", "decimate barrel 0.25"]),
    ("resize the crate to 2 and the barrel to 3", ["scale crate 2", "scale barrel 3"]),
    ("scale the crate by 2 and the barrel", ["scale crate 2", "scale barrel 2"]),
    ("scale the crate by 2, the barrel by 3 and the ball by 4", ["scale crate 2", "scale barrel 3", "scale ball 4"]),
])
def test_cm1_every_object_named_gets_the_edit(tmp_path, words, want):
    """CM1: 'make the crate and the barrel red' coloured only the barrel and 'scale the crate and the barrel by 2' found
    no edit: the list was cut at 'and' and the edit went to the last object alone. Each one named gets it now, one line
    each (color, scale and rotate take one object), in the order named, and the lines run as written."""
    lines = dry(tmp_path, LIST3, words)
    assert lines == want
    sc = _ran(tmp_path, LIST3, lines)
    if "color crate red" in lines and "color barrel red" in lines:
        assert _colour(sc, "crate") == _colour(sc, "barrel") != _colour(sc, "ball")    # (the ball, not named: its own)


def test_cm1_three_objects_listed_and_a_missing_one(tmp_path):
    """CM1: a list of three gets one line each; an object that is not in the scene never gets another's edit: its
    clause is left out and the note says it is not there."""
    lines = dry(tmp_path, LIST3, "make the crate, the barrel and the ball red")
    assert lines == ["color crate red", "color barrel red", "color ball red"]
    sc = _ran(tmp_path, LIST3, lines)
    assert _colour(sc, "crate") == _colour(sc, "barrel") == _colour(sc, "ball")
    path = _scene(tmp_path, "add cube crate 1", "one.c3d")
    for words, want, note in (
            ("make the crate red and the barrel blue", ["color crate red"],
             "left out 'the barrel blue': no barrel in the scene (objects: crate)"),
            ("make the crate and the barrel red", ["color crate red"], "no barrel in the scene (objects: crate)")):
        ok, res = run(f"ask {shlex.quote(words)} --dry", scene=path)
        assert ok and res[-1]["data"]["lines"] == want and res[-1]["data"]["notes"] == [note], res[-1]
    ok, res = run("ask 'make the crate red and the barrel blue'", scene=path)
    from chimera3d.scene import Scene
    r, g, b = _colour(Scene.load(path), "crate")
    assert ok and r > 0.5 and b < 0.1, (r, g, b)                    # (red, never the barrel's blue)


@pytest.mark.parametrize("words,want,note", [
    ("make the robot red, the arms blue", ["color robot red"],
     "left out 'the arms blue': no arms in the scene (objects: robot)"),
    ("make the robot red and the cactus 2 m tall", ["color robot red"],
     "left out 'the cactus 2 m tall': no cactus in the scene (objects: robot)"),
    # (a part that says where it goes or which way it faces, or a word for its own surface: still the robot's)
    ("make the robot red, the bottom on the floor", ["color robot red", "ground robot"], None),
    ("rotate the robot 90 degrees, the front facing the camera", ["rotate robot z 90", "face robot"], None),
    ("make the robot red and the edges smooth", ["color robot red", "smooth robot"], None),
])
def test_cm1_a_clause_about_something_not_in_the_scene_is_left_out(tmp_path, words, want, note):
    """CM1: 'make the robot red, the arms blue' coloured the whole robot blue (its arms are no object): a clause whose
    object is not in the scene is left out with a note; a part that places or turns it is still about it."""
    path = _scene(tmp_path, "add cube robot 0.4,0.3,0.5")
    ok, res = run(f"ask {shlex.quote(words)} --dry", scene=path)
    assert ok and res[-1]["data"]["lines"] == want, res[-1]
    assert (note in res[-1]["data"]["notes"]) if note else not any("left out" in n for n in res[-1]["data"]["notes"])
    _ran(tmp_path, "add cube robot 0.4,0.3,0.5", want)


@pytest.mark.parametrize("words", ["remove both", "delete both of them", "remove both of them"])
def test_cm2_both_with_two_objects_deletes_both(tmp_path, words):
    """CM2: 'remove both' found no edit. With two objects it deletes both, each by name (never 'delete all', which
    takes the lights and cameras too)."""
    lines = dry(tmp_path, LIST2 + "; light point lamp", words)
    assert lines == ["delete crate", "delete barrel"]
    sc = _ran(tmp_path, LIST2 + "; light point lamp", lines)
    assert set(sc.objects) == {"lamp"}


def test_cm2_both_with_three_objects_names_none(tmp_path):
    """CM2: with three or more objects 'both' names none of them for sure: no line, a note naming the objects. Right
    after a list of two, 'both' is those two."""
    assert dry(tmp_path, "new; " + LIST2, "make both red") == ["color all red"]
    assert dry(tmp_path, "new; " + LIST2, "make them both red") == ["color all red"]
    path = _scene(tmp_path, LIST3, "three.c3d")
    for words in ("make both red", "make them both red", "remove both", "delete both of them"):
        ok, res = run(f"ask {shlex.quote(words)} --dry", scene=path)
        msg = res[-1]["message"]
        assert not ok and "no 3D edit found" in msg and \
            "'both' is two objects, and the scene has 3: crate, barrel, ball. say which two" in msg, msg
    assert dry(tmp_path, "new; " + LIST3, "make the crate and the barrel red, then make both blue") == [
        "color crate red", "color barrel red", "color crate blue", "color barrel blue"]
    assert dry(tmp_path, "new; " + LIST3, "fill both holes") == ["fill-holes all"]      # ('both holes': as before)


@pytest.mark.parametrize("words,want,rot", [
    ("turn it half a turn, clockwise", ["rotate box z -180"], (0, 0, 180)),
    ("rotate it 90 degrees, around the x axis", ["rotate box x 90"], (90, 0, 0)),
    ("turn it around the y axis, half a turn", ["rotate box y 180"], (0, 180, 0)),
    ("turn it to the left, 45 degrees", ["rotate box z 45"], (0, 0, 45)),
    ("turn it clockwise, 45 degrees", ["rotate box z -45"], (0, 0, -45)),
    ("rotate it 90 degrees, clockwise, in place", ["rotate box z -90 --about center"], (0, 0, -90)),
    ("turn it to the left", ["rotate box z 90"], (0, 0, 90)),        # (as 'rotate it to the left'; right was a turn)
    # (a clause that says again what the turn said is a turn of its own)
    ("rotate 90 on z and 45 on x", ["rotate box z 90", "rotate box x 45"], None),
    ("rotate it 90 degrees, then 45", ["rotate box z 90", "rotate box z 45"], None),
    ("rotate it 90 degrees around z, and around x", ["rotate box z 90", "rotate box x 90"], None),
])
def test_cm3_one_turn_is_one_rotate(tmp_path, words, want, rot):
    """CM3: 'turn it half a turn, clockwise' gave two turns (z 180, then z -90) and 'rotate it 90 degrees, around the x
    axis' two more (z 90, x 90): a clause with no verb that only adds the direction, axis, pivot or angle the turn
    before it left open is that turn."""
    setup = "add cube box 2,1,0.5"
    lines = dry(tmp_path, setup, words)
    assert lines == want
    sc = _ran(tmp_path, setup, lines)
    if rot is not None:                                 # (the turn it made, as a matrix: Euler angles are not unique)
        from chimera3d.scene import compose_matrix
        got = sc.objects["box"].local_matrix()[:3, :3]
        assert np.allclose(got, compose_matrix((0, 0, 0), rot, (1, 1, 1))[:3, :3], atol=1e-6), \
            sc.objects["box"].rotation


def test_cm3_a_turn_carried_on_stays_on_its_object(tmp_path):
    """'rotate the crate 90 degrees, then 45' turned every object the second time (rotate all z 45): a bare number
    after a turn is that object's turn."""
    lines = dry(tmp_path, LIST2, "rotate the crate 90 degrees, then 45")
    assert lines == ["rotate crate z 90", "rotate crate z 45"]
    sc = _ran(tmp_path, LIST2, lines)
    assert np.allclose(sc.objects["barrel"].rotation, 0) and np.isclose(sc.objects["crate"].rotation[2], 135)
    assert dry(tmp_path, "new; " + LIST2, "turn the crate left, 45") == ["rotate crate z 45"]


@pytest.mark.parametrize("words,want", [
    ("make it a light shade of blue", ["color crate lightblue"]),
    ("make it a light tint of green", ["color crate lightgreen"]),
    ("make it a dark shade of green", ["color crate darkgreen"]),
    ("give it a light red colour", ["color crate red"]),
    ("add a light wood floor", ["add plane"]),
    # (a lamp is still a lamp)
    ("add a light", ["light point"]),
    ("put a light above it", ["light point --side above"]),
    ("add a light blue light", ["light point --color lightblue"]),
])
def test_cm4_light_before_a_colour_or_a_shade_is_no_lamp(tmp_path, words, want):
    """CM4: 'a light shade of blue', 'a light red colour' and 'a light wood floor' added a point light: 'light' before a
    colour or a shade noun (wood, shade, tint, colour, finish ...) is a colour word there, never a lamp (as the agent
    reads it). 'A light wood colour' names no colour the core knows, so it is still no edit, but never a lamp."""
    lines = dry(tmp_path, CRATE, words)
    assert lines == want
    _ran(tmp_path, CRATE, lines)


@pytest.mark.parametrize("words", ["give the crate a light wood colour", "give it a light finish",
                                   "make it a light colour"])
def test_cm4_a_light_wood_colour_adds_no_lamp(tmp_path, words):
    """CM4: with no colour the core knows for it, the words stay no edit (never a point light)."""
    ok, res = run(f"ask {shlex.quote(words)} --dry", scene=_scene(tmp_path, CRATE))
    assert not ok and "no 3D edit found" in res[-1]["message"], res[-1]


# ---------------------------------------------------------------------------------------------- review of CM1-CM4
@pytest.mark.parametrize("words,want", [
    ("hide the crate, the barrel blue", ["hide crate", "color barrel blue"]),
    ("rotate the crate, the barrel red", ["rotate crate z 90", "color barrel red"]),
    ("smooth the crate, the barrel 2 m tall", ["smooth crate", "fit barrel 2 height"]),
    ("decimate the crate, the barrel red", ["decimate crate 0.5", "color barrel red"]),
    ("smooth the crate and the barrel twice as big", ["smooth crate", "scale barrel 2"]),
    ("ground the crate, and the barrel 2 m tall", ["ground crate", "fit barrel 2 height"]),
    # (a verb alone still waits on the words of its own kind after the next object: the list's)
    ("rotate the crate and the barrel 45 degrees", ["rotate crate z 45", "rotate barrel z 45"]),
    ("smooth the crate and the barrel twice", ["smooth crate 2", "smooth barrel 2"]),
    ("hide the crate and the barrel", ["hide crate", "hide barrel"]),
])
def test_f1_a_verb_alone_keeps_its_edit_when_the_next_object_has_its_own(tmp_path, words, want):
    """Review F1: 'hide the crate, the barrel blue' hid both and coloured both blue: a clause that is a verb and its
    object waited for the next object as a list, whatever the next one said. It waits only when the next clause's own
    words make no edit, or one of the same kind (a turn's angle); 'the barrel blue' is the barrel's own edit."""
    lines = dry(tmp_path, LIST3, words)
    assert lines == want
    sc = _ran(tmp_path, LIST3, lines)
    if words.startswith("hide the crate, the barrel blue"):
        assert not sc.objects["crate"].visible and sc.objects["barrel"].visible
        assert _colour(sc, "crate") != _colour(sc, "barrel")
    if words.startswith("rotate the crate, the barrel red"):
        assert np.allclose(sc.objects["barrel"].rotation, 0) and _colour(sc, "crate") != _colour(sc, "barrel")


def test_f2_each_object_keeps_the_amount_said_for_it(tmp_path):
    """Review F2: 'scale the crate by 2 and the barrel by 3' made the crate 3x3x3: a clause with its own amount was
    read as a verb alone. Each object keeps its own amount, and one named after the edit gets the same."""
    sc = _ran(tmp_path, LIST3, dry(tmp_path, LIST3, "scale the crate by 2 and the barrel by 3"))
    lo, hi = _bounds(sc, "crate")
    assert np.allclose(hi - lo, [2, 2, 2])
    lo, hi = _bounds(sc, "barrel")
    assert np.allclose(hi - lo, [1.5, 1.5, 3])
    sc = _ran(tmp_path, "new; " + LIST3, dry(tmp_path, "new; " + LIST3, "rotate the crate 90 and the barrel 45"))
    assert np.isclose(sc.objects["crate"].rotation[2], 90) and np.isclose(sc.objects["barrel"].rotation[2], 45)


@pytest.mark.parametrize("words,want", [
    ("add a light red above it", ["light point --color red --side above"]),
    ("put a light white above the crate", ["light point --color white --side above --aim crate"]),
    ("place a light red behind it", ["light point --color red --side back"]),
    ("add a light white", ["light point --color white"]),
    ("add a light gold", ["light point --color gold"]),
    # (a colour still: no add, put or place before it, or a colour word after it)
    ("give it a light red colour", ["color crate red"]),
    ("make it a light red", ["color crate red"]),
    ("give it a light sea green colour", ["color crate lightseagreen"]),
])
def test_f3_a_lamp_asked_for_with_its_colour_is_a_lamp(tmp_path, words, want):
    """Review F3: 'add a light red above it' recoloured the crate red ('did not use: add light above'): 'light' before a
    colour was always read as a shade. A lamp added, put or placed with its colour is a lamp again; 'a light red colour'
    and 'make it a light red' stay a colour on the model."""
    lines = dry(tmp_path, CRATE, words)
    assert lines == want
    sc = _ran(tmp_path, CRATE, lines)
    lamps = [o for o in sc.objects.values() if o.kind == "light"]
    assert (len(lamps) == 1 and _colour(sc, "crate") is None) if want[0].startswith("light") else not lamps


@pytest.mark.parametrize("words", ["turn the camera to the left", "turn the camera to the right",
                                   "rotate the camera 90 degrees", "turn off the light on the left",
                                   "turn the light on the left off", "turn the view to the left"])
def test_f4_turning_a_camera_light_or_view_turns_no_model(tmp_path, words):
    """Review F4: 'turn the camera to the left' (a camera called cam) and 'turn off the light on the left' turned the
    crate 90 degrees: a turn of a camera, a light or the view, or a light switched, is no turn of the model."""
    path = _scene(tmp_path, "add cube crate 1; camera cam --at 0,-5,1; light point lamp --at -2,0,3; "
                            "light point lamp2 --at 2,0,3")
    ok, res = run(f"ask {shlex.quote(words)} --dry", scene=path)
    assert not ok and "no 3D edit found" in res[-1]["message"], res[-1]


def test_f4_turn_its_front_to_a_side_faces_that_side(tmp_path):
    """Review F4: 'turn its front to the left' turned +90 (its front to +x, the right as the camera sees it), unlike
    'turn it to face left': both face it left now. A turn of the model to a side, or of a camera named as the object,
    still turns."""
    for words in ("turn its front to the left", "turn it to face left"):
        lines = dry(tmp_path, "new; " + CRATE, words)
        assert lines == ["rotate crate z -90"], words
    sc = _ran(tmp_path, CRATE, ["rotate crate z -90"])
    front = sc.objects["crate"].local_matrix()[:3, :3] @ np.array([0.0, -1.0, 0.0])
    assert np.allclose(front, [-1, 0, 0], atol=1e-9)                     # (-x: the left as the camera sees it)
    assert dry(tmp_path, "new; " + CRATE, "turn it to the left") == ["rotate crate z 90"]
    assert dry(tmp_path, "new; " + CRATE + "; camera cam --at 0,-5,1", "turn cam to the left") == ["rotate cam z 90"]


def test_f5_both_and_them_in_a_command_line_are_read_by_the_words(tmp_path):
    """Review F5: 'color both red', 'hide both' and 'move them up 1 m' passed as command lines with 'both' or 'them' as
    the object and failed as written; with three objects the failure offered 'color all red'. The words read them:
    the two there are, the objects just named, or a note."""
    for words, want in (("color both red", ["color all red"]), ("hide both", ["hide all"]),
                        ("ground both", ["ground all"]), ("move both up 1 m", ["move all 0,0,1"])):
        lines = dry(tmp_path, "new; " + LIST2 + "; light point lamp --at 0,0,3", words)
        assert lines == want, words
        sc = _ran(tmp_path, "new; " + LIST2 + "; light point lamp --at 0,0,3", lines)
        assert np.allclose(sc.objects["lamp"].location, [0, 0, 3]) and sc.objects["lamp"].visible
    ok, res = run("ask 'color both red' --dry", scene=_scene(tmp_path, LIST3, "three.c3d"))
    assert not ok and "'both' is two objects, and the scene has 3: crate, barrel, ball. say which two" in \
        res[-1]["message"] and "color all" not in res[-1]["message"], res[-1]["message"]
    lines = dry(tmp_path, "new; " + LIST3, "make the crate and the barrel red, then move them up 1 m")
    assert lines == ["color crate red", "color barrel red", "move crate 0,0,1", "move barrel 0,0,1"]
    sc = _ran(tmp_path, "new; " + LIST3, lines)
    assert np.isclose(_bounds(sc, "barrel")[0][2], 1) and np.isclose(_bounds(sc, "ball")[0][2], 0)
    lines = dry(tmp_path, "new; " + LIST3, "make the crate and the barrel red, then join them")
    assert lines == ["color crate red", "color barrel red", "join crate,barrel"]      # (never 'join them' or all)
    assert set(_ran(tmp_path, "new; " + LIST3, lines).objects) == {"crate", "ball"}


@pytest.mark.parametrize("words,left", [
    ("make it red and the barrel blue", "the barrel blue"),
    ("make the crate red, then make the barrel blue", "make the barrel blue"),
    ("make the crate red. Make the barrel blue.", "make the barrel blue"),
    ("make the crate red and barrel blue", "barrel blue"),
])
def test_f6_an_edit_for_an_object_not_there_never_goes_to_another(tmp_path, words, left):
    """Review F6: with only a crate, 'make it red and the barrel blue' (or 'then make the barrel blue', or 'and barrel
    blue') left the crate blue: only a clause starting with 'the <noun>' after an object named by name was checked. The
    barrel's clause is left out now, with a note, after 'it' too, after a verb, and with no 'the'."""
    path = _scene(tmp_path, CRATE)
    ok, res = run(f"ask {shlex.quote(words)} --dry", scene=path)
    assert ok and res[-1]["data"]["lines"] == ["color crate red"], res[-1]
    assert res[-1]["data"]["notes"] == [f"left out '{left}': no barrel in the scene (objects: crate)"]
    r, g, b = _colour(_ran(tmp_path, CRATE, res[-1]["data"]["lines"]), "crate")
    assert r > 0.5 and b < 0.1


@pytest.mark.parametrize("words,want", [
    ("make the crate red and the floor grey", ["color crate red"]),               # (the floor's, never a ground)
    # (still the crate's, or its first word: a part that places it, its own look, a noun said for it before)
    ("make the crate red, then put it on the floor", ["color crate red", "ground crate"]),
    ("make the crate red and the bottom on the floor", ["color crate red", "ground crate"]),
    ("make the crate red and the edges smooth", ["color crate red", "smooth crate"]),
    ("make the crate red, then cut the bottom 3 cm off", ["color crate red", "cut crate bottom 0.03"]),
    ("make the car red, the car 2 m tall", ["color crate red", "fit crate 2 height"]),
    ("make the background navy and the car blue", ["world navy", "color crate blue"]),
    ("make it red and the cube shiny", ["color crate red", "material crate glossy"]),
])
def test_f6_what_is_left_out_and_what_stays(tmp_path, words, want):
    """Review F6: 'make the crate red and the floor grey' coloured the crate grey and grounded it. A clause about a
    floor (or another object) that is not there is left out; one about the crate's own parts or look, or a noun the
    request already used for it, or the first word for a model after the background, is not."""
    assert dry(tmp_path, CRATE, words) == want
    _ran(tmp_path, CRATE, want)


@pytest.mark.parametrize("words,want", [
    ("clean the crate and the barrel", ["clean crate", "clean barrel"]),
    ("fix the crate and the barrel", ["clean crate", "merge crate", "fill-holes crate", "normals crate recalc",
                                      "clean barrel", "merge barrel", "fill-holes barrel", "normals barrel recalc"]),
    ("fill the holes in the crate and the barrel", ["fill-holes crate", "fill-holes barrel"]),
    ("remove the texture from the crate and the barrel", ["texture crate none", "texture barrel none"]),
    ("make the crate and the barrel stand on the floor", ["ground crate", "ground barrel"]),
    ("have the crate and the barrel face the front", ["face crate", "face barrel"]),
    ("make the crate red; the barrel too", ["color crate red", "color barrel red"]),
    ("make the crate red, the barrel as well", ["color crate red", "color barrel red"]),
    ("rotate the crate 90 degrees and the barrel", ["rotate crate z 90", "rotate barrel z 90"]),
    ("join the crate and the barrel", ["join crate,barrel"]),
    ("join the crate, the barrel and the ball", ["join crate,barrel,ball"]),
])
def test_f7_objects_named_around_an_edit_each_get_it(tmp_path, words, want):
    """Review F7: 'clean the crate and the barrel' cleaned the crate alone, 'make the crate and the barrel stand on the
    floor' grounded the barrel alone, 'join the crate and the barrel' joined all three: an object named after the edit
    gets it too (and ', the barrel too'), a list waits on a verb after its last object, and join joins those named."""
    path = _scene(tmp_path, LIST3)
    ok, res = run(f"ask {shlex.quote(words)} --dry", scene=path)
    assert ok and res[-1]["data"]["lines"] == want and res[-1]["data"]["notes"] == [], res[-1]
    sc = _ran(tmp_path, LIST3, want)
    if words == "join the crate and the barrel":
        assert set(sc.objects) == {"crate", "ball"}
    if words.startswith("make the crate red"):
        assert _colour(sc, "crate") == _colour(sc, "barrel") != _colour(sc, "ball")


def test_f7_an_object_said_alone_after_a_new_sentence_is_named_in_a_note(tmp_path):
    """Review F7: 'make the crate red. The barrel.' dropped the barrel without a word."""
    ok, res = run("ask 'make the crate red. The barrel.' --dry", scene=_scene(tmp_path, LIST3))
    assert ok and res[-1]["data"]["lines"] == ["color crate red"] and \
        res[-1]["data"]["notes"] == ["did not use: barrel"], res[-1]


@pytest.mark.parametrize("words,want", [
    ("rotate it around the origin, 45 degrees", ["rotate crate z 45 --about origin"]),
    ("turn it around the origin, a quarter turn", ["rotate crate z 90 --about origin"]),
    ("rotate it around its centre, 90 degrees", ["rotate crate z 90 --about center"]),
    ("rotate it 45 degrees, around its centre", ["rotate crate z 45 --about center"]),
    ("turn it around the origin, clockwise", ["rotate crate z -180 --about origin"]),     # ('around': half a turn)
    ("rotate it around the origin", ["rotate crate z 180 --about origin"]),
])
def test_f8_a_pivot_before_or_after_the_angle_is_one_turn(tmp_path, words, want):
    """Review F8: 'rotate it around the origin, 45 degrees' turned 180 and then 45 more, and 'rotate it 45 degrees,
    around its centre' moved the crate to the middle of the world (center crate): a pivot said before the angle or
    after it is one turn about that pivot."""
    setup = "add cube crate 1 --at 2,1,0"
    lines = dry(tmp_path, setup, words)
    assert lines == want
    sc = _ran(tmp_path, setup, lines)
    lo, hi = _bounds(sc, "crate")
    if "center" in want[0]:
        assert np.allclose((lo + hi) / 2, [2, 1, 0.5])                    # (turned in place, never moved)


@pytest.mark.parametrize("words,want", [
    ("move it up 1 m, then half a turn", ["move crate 0,0,1", "rotate crate z 180"]),
    ("move it 2 m to the left, a quarter turn", ["move crate -2,0,0", "rotate crate z 90"]),
    ("raise it 1 m, a quarter turn clockwise", ["move crate 0,0,1", "rotate crate z -90"]),
    ("move it up 1 m, then 45 degrees", ["move crate 0,0,1", "rotate crate z 45"]),
])
def test_f9_a_turn_after_a_move_is_a_turn(tmp_path, words, want):
    """Review F9: after a move, 'then half a turn' was read as one more move ('did not use: move' in the answer, a word
    never typed there): words only a turn says, with no distance, are a turn."""
    path = _scene(tmp_path, CRATE)
    ok, res = run(f"ask {shlex.quote(words)} --dry", scene=path)
    assert ok and res[-1]["data"]["lines"] == want and res[-1]["data"]["notes"] == [], res[-1]
    _ran(tmp_path, CRATE, want)


def test_f10_both_about_axes_or_its_parts_is_no_two_objects(tmp_path):
    """Review F10: with three objects 'rotate it 90 degrees on both x and y' and 'make both of its sides red' found no
    edit ("'both' is two objects ..."): 'both' before an axis or 'of its' is no two objects. 'Delete both objects' and
    'remove both models' found no edit with two: they are both."""
    path = _scene(tmp_path, LIST3, "three.c3d")
    for words, want in (("rotate it 90 degrees on both x and y", ["rotate all x 90", "rotate all y 90"]),
                        ("make both of its sides red", ["color all red"])):
        ok, res = run(f"ask {shlex.quote(words)} --dry", scene=path)
        assert ok and res[-1]["data"]["lines"] == want and not any("'both'" in n for n in res[-1]["data"]["notes"]), \
            res[-1]
    for words in ("delete both objects", "remove both models", "delete both of the objects"):
        lines = dry(tmp_path, "new; " + LIST2 + "; light point lamp --at 0,0,3", words)
        assert lines == ["delete crate", "delete barrel"], words
        assert set(_ran(tmp_path, "new; " + LIST2 + "; light point lamp --at 0,0,3", lines).objects) == {"lamp"}


# ---------------------------------------------------------------- R6 real runs: one reading of 'no glow' (CR6)

@pytest.mark.parametrize("words,off,span", [
    ("don't forget to make it glow", False, None),          # a glow asked for: the not is said of forgetting
    ("do not forget to make it glow", False, None),
    ("never forget to make it glow", False, None),
    ("don't forget the glow", False, None),
    ("make it non-glowing red", True, "non-glowing"),
    ("a non glowing sign", True, "non glowing"),
    ("make it non-emissive", True, "non-emissive"),
    ("switch off the neon glow", True, "switch off the neon glow"),     # (the span ended at 'neon')
    ("turn the neon glow off", True, "turn the neon glow off"),
    ("remove the neon glow", True, "remove the neon glow"),
    ("no neon glow", True, "no neon glow"),
    ("do not forget to turn off the glow", True, "turn off the glow"),
    ("glow in the dark", False, None),                       # (paint: neither, as before)
    ("make it glow in the dark", False, None),
])
def test_cr6_one_reading_of_no_glow(words, off, span):
    """The last round's notes: "don't forget to make it glow" read as no glow, 'non-glowing' as a glow, and the span
    of 'switch off the neon glow' ended at 'neon'. The agent loop shares glow_off and glow_off_says."""
    assert W.glow_off(words) is off, words
    low = words.lower()
    got = [low[a:b] for a, b in W.glow_off_says(low)]
    assert got == ([span] if span else []), (words, got)


def test_cr6_ask_reads_the_glow_the_same_way(tmp_path):
    """With a sign in the scene: "don't forget to make it glow" said 'nothing here glows: no glow to turn off', and
    'make it non-glowing red' wrote 'material sign emissive red'. Each line runs as written."""
    for setup, words, want in (("add cube sign 1", "don't forget to make it glow", ["material sign emissive"]),
                               ("add cube sign 1", "do not forget to make it glow", ["material sign emissive"]),
                               ("add cube sign 1", "make it non-glowing red", ["color sign red"]),
                               ("add cube sign 1; material sign neon pink", "make it non-glowing red",
                                ["material sign matte", "color sign red"]),
                               ("add cube sign 1; material sign neon pink", "switch off the neon glow",
                                ["material sign matte"])):
        lines = dry(tmp_path, "new; " + setup, words)
        assert lines == want, (words, lines)
        sc = _ran(tmp_path, "new; " + setup, lines)
        glows = any(float(m.emission_strength) > 0 for m in sc.materials.values())
        assert glows is ("forget" in words), words


# ---------------------------------------------------------------- R6 real runs: an export that names objects (CR10)

@pytest.mark.parametrize("words,want", [
    ("export the crate and the barrel", ["export crate,barrel"]),
    ("export the crate", ["export crate"]),
    ("export crate and barrel as props.glb", ["export props.glb --obj crate,barrel"]),
    ("export the crate and the barrel for mixxer", ["export crate,barrel mixxer"]),
    ("save the barrel as barrel.obj", ["export barrel.obj --obj barrel"]),
    ("export the crate, the barrel and the rock", ["export all"]),          # (every object: all says it)
    ("export everything", ["export all"]),
    ("export it", ["export all"]),
])
def test_cr10_an_export_writes_the_objects_it_names(tmp_path, words, want):
    """With a crate, a barrel and a rock, 'export the crate and the barrel' wrote 'export all' (and 'save the barrel as
    barrel.obj' every object into it): the export takes the objects named after its verb, as export's own list."""
    setup = "add cube crate 1; add cylinder barrel 0.6 --at 2,0,0; add sphere rock 0.5 --at -2,0,0"
    lines = dry(tmp_path, setup, words)
    assert lines == want, (words, lines)
    path = _scene(tmp_path, setup, "ran.c3d")
    ok, res = run("; ".join(lines), scene=path)
    assert ok, res[-1]["message"]
    n = {"crate,barrel": 2, "crate": 1, "barrel": 1, "all": 3}
    key = next(k for k in n if f" {k}" in lines[0] or lines[0].endswith(k))
    assert f"exported {n[key]} objects" in res[-1]["message"] or (n[key] == 1 and "exported " in res[-1]["message"])


# ---------------------------------------------------------------- R6 review: each export its own objects (F1)

CRATES = "add cube crate 1; add cylinder barrel 0.6 --at 2,0,0; add sphere rock 0.5 --at -2,0,0"


def _glb_nodes(path):
    """The node names a GLB file holds."""
    import struct
    with open(path, "rb") as f:
        b = f.read()
    n = struct.unpack("<I", b[12:16])[0]
    return sorted(x.get("name") for x in json.loads(b[20:20 + n]).get("nodes", []))


@pytest.mark.parametrize("words,want", [
    ("save the crate as crate.glb and the barrel as barrel.glb",
     ["export crate.glb --obj crate", "export barrel.glb --obj barrel"]),
    ("export the crate as crate.glb; export the barrel as barrel.glb",
     ["export crate.glb --obj crate", "export barrel.glb --obj barrel"]),
    ("make the crate red, export it as crate.glb, then export the barrel as barrel.glb",
     ["color crate red", "export crate.glb", "export barrel.glb --obj barrel"]),    # ('it': every object, as before)
    ("export the crate for mixxer and the barrel for blender", ["export crate mixxer", "export barrel blender"]),
    ("export the crate as crate.obj and everything as all.glb", ["export crate.obj --obj crate", "export all.glb"]),
    ("export the rock as rock.glb and the crate and barrel as props.glb",
     ["export rock.glb --obj rock", "export props.glb --obj crate,barrel"]),
    ("export the crate and the barrel as props.glb", ["export props.glb --obj crate,barrel"]),
    # a send, a download or 'save the barrel's color' names nothing for the export; everything says every object
    ("send the crate to the left of the barrel and export everything", ["export all"]),
    ("move the crate up 1 m, save the barrel's color, and export all of it", ["move crate 0,0,1", "export all"]),
    ("download the crate and then export everything", ["export all"]),
    ("save the barrel's color and export the crate", ["export crate"]),
    ("export only the crate", ["export crate"]),
    ("export the crate and the box", ["export all"]),          # (a box the scene has not: every object, as before)
])
def test_cr10_f1_each_export_writes_the_objects_its_own_clause_names(tmp_path, words, want):
    """The last round read the names once, from the first export verb anywhere in the request, and put them on every
    export line: 'save the crate as crate.glb and the barrel as barrel.glb' wrote the crate into barrel.glb, and a
    'send the crate' elsewhere turned 'export everything' into 'export crate'. Each export line now takes the objects
    named in its own clause; every line runs, and each file holds what its line names."""
    lines = dry(tmp_path, CRATES, words)
    assert lines == want, (words, lines)
    path = _scene(tmp_path, CRATES, "ran.c3d")
    ok, res = run("; ".join(lines), scene=path)
    assert ok, res[-1]["message"]
    out = os.path.join(os.environ["CHIMERA3D_DATA"], "out")
    for line in lines:
        m = re.fullmatch(r"export (\w+)\.glb(?: --obj ([\w,]+))?", line)
        if m:
            got = _glb_nodes(os.path.join(out, m.group(1) + ".glb"))
            assert got == sorted((m.group(2) or "crate,barrel,rock").split(",")), (line, got)


@pytest.mark.parametrize("words,want,has", [
    ("export the crate and the barrel for blender with the lights and the camera",
     ["export crate,barrel,Camera,key blender"], ("1 camera", "1 light")),
    ("export the crate with the lights", ["export crate,key"], ("1 light",)),
    ("export the crate and the camera", ["export crate,Camera"], ("1 camera",)),
    ("export the crate, the key light and the camera", ["export crate,key,Camera"], ("1 camera", "1 light")),
    ("export the crate for mixxer with the lights", ["export crate mixxer"], ()),    # (Mixxer: the mesh alone)
    ("export the camera", ["export all"], ("1 camera", "1 light")),                 # (no part named: every object)
])
def test_cr10_f1_a_named_export_keeps_the_lights_and_camera_it_names(tmp_path, words, want, has):
    """'export the crate and the barrel for blender with the lights and the camera' wrote 'export crate,barrel
    blender', a file with no light or camera (before the names, 'export all blender' kept both). A light or camera the
    words name, by its name, as 'the lights' or 'the camera', or with 'with', goes in the list too."""
    setup = CRATES + "; light spot key; camera"
    lines = dry(tmp_path, setup, words)
    assert lines == want, (words, lines)
    path = _scene(tmp_path, setup, "ran.c3d")
    ok, res = run("; ".join(lines), scene=path)
    msg = res[-1]["message"]
    assert ok and all(h in msg for h in has), msg
    assert ("light" in msg) == ("1 light" in has) and ("camera" in msg) == ("1 camera" in has), msg


# ---------------------------------------------------------------- R6: a height above the floor is a place (CN4)

_ROCKS = "add sphere rock 1 --at 2,0,0.2; add cube box 1"


@pytest.mark.parametrize("words,height", [
    ("put the rock 1 m above the floor", 1.0),
    ("lift the rock 1 m off the floor", 1.0),
    ("put the rock with its bottom at 1 m", 1.0),
    ("move the rock up, the bottom at 1 m", 1.0),
    ("the rock should float 50 cm above the ground", 0.5),
    ("put the rock bottom at z=1", 1.0),
    ("set the rock's base to 2 m", 2.0),
    ("put the rock at a height of 1 m", 1.0),
    ("put the rock at height 1 m", 1.0),                    # (CN4-6: close variants read 'fit rock 1 height')
    ("put the rock at 1 m height", 1.0),
    ("put the bottom of the rock at 1 m", 1.0),             # (and 'fit rock 1')
    ("set the bottom of the rock at 1 m", 1.0),
    ("the bottom of the rock should be 2 m above the floor", 2.0),
])
def test_cn4_a_height_above_the_floor_is_a_place_never_a_size(tmp_path, words, height):
    """'put the rock 1 m above the floor' read 'fit rock 1; ground rock', 'lift the rock 1 m off the floor' 'ground rock',
    'put the rock with its bottom at 1 m' 'fit rock 1': a height above the floor is where its bottom goes. Its bottom
    on the floor, then up by it: the lines run, and the rock keeps its size with its bottom at that height."""
    lines = dry(tmp_path, _ROCKS, words)
    assert lines == ["ground rock", f"move rock 0,0,{height:g}"], lines
    sc = _ran(tmp_path, _ROCKS, lines)
    lo, hi = _bounds(sc, "rock")
    assert abs(lo[2] - height) < 1e-6 and np.allclose(hi - lo, 1.0, atol=1e-6), (lo, hi)


@pytest.mark.parametrize("words", [
    "put the rock 1 m above the floor", "lift the rock 1 m off the floor", "put the rock with its bottom at 1 m",
    "move the rock up, the bottom at 1 m", "hang the lamp 2 m above the floor"])
def test_cn4_a_height_for_a_part_the_scene_does_not_have_makes_no_edit(tmp_path, words):
    """With no rock, 'move the rock up, the bottom at 1 m' gave 'fit all 1': a height for a part the scene does not
    have is no edit (ask's 'no 3D edit found' answer, which says which part is not there)."""
    path = _scene(tmp_path, "add cube box 1; add sphere ball 1 --at 2,0,0")
    ok, res = run(f"ask {shlex.quote(words)} --dry", scene=path)
    msg = res[-1]["message"]
    assert not ok and "no 3D edit found" in msg and re.search(r"no (?:rock|lamp) in the scene", msg), msg


def test_cn4_on_another_part_over_a_part_and_with_a_floor_plane(tmp_path):
    """A part resting on another gets 'ground <obj> --force' (ground alone leaves it there); '2 m above the table' is
    on the table's top, then up; a plane called floor is the floor, never a part to fit; a new shape goes up after it
    is made; a light, a lamp or a camera said there is never a fit of a part."""
    setup = "new; add cube table 1,1,0.75; add sphere rock 0.4 --onto table"    # (new: dry runs on one file)
    lines = dry(tmp_path, setup, "put the rock 1 m above the floor")
    assert lines == ["ground rock --force", "move rock 0,0,1"], lines
    lo, _hi = _bounds(_ran(tmp_path, setup, lines), "rock")
    assert abs(lo[2] - 1.0) < 1e-6, lo
    setup = "new; add cube table 1,1,0.75; add sphere rock 0.4 --at 3,0,0"
    lines = dry(tmp_path, setup, "put the rock 2 m above the table")
    assert lines == ["move rock --onto table", "move rock 0,0,2"], lines
    lo, _hi = _bounds(_ran(tmp_path, setup, lines), "rock")
    assert abs(lo[2] - 2.75) < 1e-6, lo
    setup = "new; add plane floor 6; add sphere rock 0.4 --at 1,0,0"
    assert dry(tmp_path, setup, "put the rock 1 m above the floor") == ["ground rock", "move rock 0,0,1"]
    assert dry(tmp_path, "new; add cube box 1", "add a ball 1 m above the floor") == \
        ["add sphere", "ground sphere", "move sphere 0,0,1"]
    for words in ("put a light 2 m above the floor", "add a spot light 3 m above the rock",
                  "put the camera 1.5 m above the floor"):
        assert not any(ln.startswith("fit ") for ln in dry(tmp_path, setup, words)), words


@pytest.mark.parametrize("words", ["the rock's top should be 1 m above the floor", "put the rock with its top at 1 m",
                                   "put the rock with its upper surface 1 m above the floor"])
def test_cn4_a_top_height_puts_its_top_there(tmp_path, words):
    """A height said of its top ('whose upper surface is 0.75 m above the floor') is a place too, never its bottom's:
    on the floor, then up by the height less its own (the 0.4 m rock: 0.6)."""
    setup = "new; add sphere rock 0.4 --at 2,0,0.3; add cube box 1"
    lines = dry(tmp_path, setup, words)
    assert lines == ["ground rock", "move rock 0,0,0.6"], lines
    _lo, hi = _bounds(_ran(tmp_path, setup, lines), "rock")
    assert abs(hi[2] - 1.0) < 1e-6, hi


def _ask_dry(tmp_path, setup, words):
    """ask --dry on a fresh scene: (ok, its message, its lines)."""
    path = _scene(tmp_path, "new; " + setup, "dry.c3d")
    ok, res = run(f"ask {shlex.quote(words)} --dry", scene=path)
    return ok, res[-1]["message"], (res[-1].get("data") or {}).get("lines", [])


def _boxes(sc):
    return {n: tuple(np.round(np.concatenate(sc.bounds(o)), 4)) for n, o in sc.objects.items() if o.kind == "mesh"}


_STAGE = "add plane floor 4; add sphere product 0.6 --onto floor"


@pytest.mark.parametrize("setup,words,want", [
    (_STAGE, "add a lamp 2 m above the product", ["light point --side above --aim product"]),
    (_ROCKS, "put a lamp 2 m above the rock", ["light point --side above --aim rock"]),
    (_ROCKS, "hang a lamp 2 m above the floor", ["light point --side above"]),
    (_ROCKS, "place the bulb 2 m above the floor", ["light point --side above"]),
    (_ROCKS, "put a light 2 m above the floor", ["light point --side above"]),
    (_ROCKS, "add a spot light 3 m above the rock", ["light spot --side above --aim rock"]),
    ("add sphere rock 1", "put a softbox 3 m above the rock", ["light area --side above --aim rock"]),
])
def test_cn4_1_a_lamp_said_at_a_height_is_a_light_and_moves_no_part(tmp_path, setup, words, want):
    """'add a lamp 2 m above the product' ran 'move floor --onto product; move floor 0,0,2; light point' (the floor
    plane lifted onto the product), 'hang a lamp 2 m above the floor' 'ground all; move all 0,0,2; light point': a
    lamp, bulb or softbox said at a height is a light, as the light rule reads it, never a part to move; the light
    keeps its '--side above --aim <part>'. Every part stays where it was."""
    ok, msg, lines = _ask_dry(tmp_path, setup, words)
    assert ok and lines == want, msg
    before = _boxes(_ran(tmp_path, "new; " + setup, []))
    assert _boxes(_ran(tmp_path, "new; " + setup, lines)) == before


def test_cn4_1_a_part_named_like_a_light_is_lifted_and_a_cut_height_moves_nothing(tmp_path):
    """A mesh called lamp (or lamp_post) said at a height is that part, lifted; 'the light blue box' is a colour, not
    a lamp. A height in a request to cut ('cut the rock 1 m above the floor') says where a cut goes: no part moves
    (ask has no line for it), where it moved the rock up 1 m ('without removing its texture' is no cut)."""
    for setup, words, want in [
            ("add cylinder lamp 0.3; add cube box 1 --at 2,0,0", "put the lamp 1 m above the floor",
             ["ground lamp", "move lamp 0,0,1"]),
            ("add cylinder lamp_post 0.3; add cube box 1 --at 2,0,0", "put the lamp post 1 m above the floor",
             ["ground lamp_post", "move lamp_post 0,0,1"]),
            (_ROCKS, "put the light blue box 1 m above the floor", ["color box lightblue", "ground box",
                                                                    "move box 0,0,1"]),
            (_ROCKS, "put the rock 1 m above the floor without removing its texture", ["ground rock",
                                                                                         "move rock 0,0,1"])]:
        ok, msg, lines = _ask_dry(tmp_path, setup, words)
        assert ok and lines == want, msg
        _ran(tmp_path, "new; " + setup, lines)
    for words in ("cut the rock 1 m above the floor", "slice the rock at 0.5 m above the floor",
                  "cut the rock at a height of 0.5 m"):
        ok, msg, lines = _ask_dry(tmp_path, _ROCKS, words)
        assert not ok and "no 3D edit found" in msg, (words, msg)


@pytest.mark.parametrize("setup,words,want,low", [
    (_STAGE, "put it 1 m above the floor", ["ground product", "move product 0,0,1"], {"product": 1.0}),
    (_STAGE, "put everything 1 m above the floor", ["ground product", "move product 0,0,1"], {"product": 1.0}),
    ("add plane floor 4; add sphere rock 0.4 --at 1,0,0; add cube box 0.5 --at -1,0,0",
     "put everything 1 m above the floor", ["ground rock,box", "move rock,box 0,0,1"], {"rock": 1.0, "box": 1.0}),
    ("add cube stage 3,3,0.1 --at 0,0,-0.1; add sphere ball 0.5 --onto stage", "put it 1 m above the floor",
     ["ground ball", "move ball 0,0,1"], {"ball": 1.0}),
])
def test_cn4_2_the_floor_itself_is_never_lifted_with_the_rest(tmp_path, setup, words, want, low):
    """'put it 1 m above the floor' with a floor plane and a product on it ran 'ground all; move all 0,0,1': the floor
    plane went up with the product, which still rested on it. A part that is the floor (called floor or ground, or a
    wide flat plane or slab topped at z=0) is never what goes above the floor; the rest goes, as one list."""
    ok, msg, lines = _ask_dry(tmp_path, setup, words)
    assert ok and lines == want, msg
    sc = _ran(tmp_path, "new; " + setup, lines)
    floor = next(n for n in sc.objects if n in ("floor", "stage"))
    assert abs(_bounds(sc, floor)[1][2]) < 1e-6, _bounds(sc, floor)
    for n, z in low.items():
        assert abs(_bounds(sc, n)[0][2] - z) < 1e-6, (n, _bounds(sc, n))
    ok, msg, _lines = _ask_dry(tmp_path, "add plane floor 4", "put everything 1 m above the floor")
    assert not ok and "only the floor is here (floor)" in msg, msg


@pytest.mark.parametrize("words,want,bottom,top", [
    ("make the crate 0.5 m tall with its bottom at 1 m", ["fit crate 0.5 height", "ground crate", "move crate 0,0,1"],
     1.0, 1.5),
    ("make the crate 0.5 m tall with its top at 2 m", ["fit crate 0.5 height", "ground crate", "move crate 0,0,1.5"],
     1.5, 2.0),
    ("put the crate 1 m above the floor and make it twice as big", ["scale crate 2", "ground crate",
                                                                     "move crate 0,0,1"], 1.0, 3.0),
    ("put the crate 1 m above the floor, then turn it 45 degrees about x", ["rotate crate x 45", "ground crate",
                                                                             "move crate 0,0,1"], 1.0, None),
])
def test_cn4_3_a_height_said_with_a_size_or_a_turn_is_set_last(tmp_path, words, want, bottom, top):
    """'make the crate 0.5 m tall with its bottom at 1 m' ran 'ground crate; move crate 0,0,1; fit crate 0.5 height',
    and the fit (which keeps the centre) left the crate at z 1.25..1.75. The height goes after the request's size
    changes and turns, planned on the size they leave: the dry run and the run give the same lines, and the crate
    ends where the words put it."""
    ok, msg, lines = _ask_dry(tmp_path, ROCK.replace("rock", "crate"), words)
    assert ok and lines == want, msg
    path = _scene(tmp_path, "new; add cube crate 1", "ask.c3d")
    ok, res = run(f"ask {shlex.quote(words)}", scene=path)
    assert ok and res[-1]["data"]["lines"] == want, res[-1]["message"]
    from chimera3d.scene import Scene
    lo, hi = _bounds(Scene.load(path), "crate")
    assert abs(lo[2] - bottom) < 1e-6 and (top is None or abs(hi[2] - top) < 1e-6), (lo, hi)


@pytest.mark.parametrize("setup,words", [
    (_ROCKS, "make the shelf top 1 m above the floor"),
    (_ROCKS, "put the shelf's base 1 m above the floor"),
    (_ROCKS, "put a shelf 1 m above the floor"),
    (_ROCKS, "Hang a banner across the two poles, 1.5 m above the floor."),
    ("add cube crate 1", "put the rock's bottom 1 m above the floor"),
    ("add cube crate 1", "elevate the rock 1 m above the floor"),
    ("add cube crate 1", "put the bottom of the rock at 1 m"),
    ("add cube crate 1", "the rock's top should be 1 m above the floor"),
])
def test_cn4_4_a_height_for_a_part_the_scene_lacks_moves_nothing(tmp_path, setup, words):
    """'make the shelf top 1 m above the floor' (no shelf) ran 'ground all; move all 0,0,1', "put the rock's bottom 1
    m above the floor" and 'elevate the rock 1 m above the floor' with only a crate 'ground crate; move crate 0,0,1':
    a part or side said after the noun ('top', 'base', "'s bottom"), a verb ask has no rule for, 'a' and 'the bottom of
    the rock' still name the part, and a part the scene lacks gets no edit, with the note that names it."""
    ok, msg, _lines = _ask_dry(tmp_path, setup, words)
    noun = re.search(r"\b(shelf|rock|banner)\b", words.lower()).group(1)
    assert not ok and "no 3D edit found" in msg and f"no {noun} in the scene" in msg, msg


@pytest.mark.parametrize("setup,words", [
    ("add cube crate 1", "make the crate 0.5 m tall and put its top at 2 m"),
    ("add sphere rock 0.3 --at 3,0,0", "add a 0.5 m cube with its top at 2 m"),
    ("add cube crate 1,2,0.5", "lay the crate on its side with its top at 2 m"),
    ("add cube table 1,1,0.75; add sphere rock 0.4 --onto table", "move the rock 2 m to the right and 1 m above the floor"),
])
def test_cn4_5_a_dry_run_prints_the_lines_the_run_runs(tmp_path, setup, words):
    """For a top at a height after a size change, ask --dry printed 'move crate 0,0,1' while the run did 'move crate
    0,0,1.5' (the dry view kept the old height), and for a shape the request adds it failed with 'no height known for
    cube yet' while the run worked. The dry run reads sizes from a copy the lines so far ran on: it prints the run's
    lines, and those lines run as written."""
    ok, msg, dry_lines = _ask_dry(tmp_path, setup, words)
    assert ok, msg
    path = _scene(tmp_path, "new; " + setup, "ask.c3d")
    ok, res = run(f"ask {shlex.quote(words)}", scene=path)
    assert ok and res[-1]["data"]["lines"] == dry_lines, (dry_lines, res[-1]["message"])
    _ran(tmp_path, "new; " + setup, dry_lines)


@pytest.mark.parametrize("words,want", [
    ("scale the rock to 2 m over its longest side", ["fit rock 2"]),
    ("resize the rock to 1.5 m over its longest dimension", ["fit rock 1.5"]),
    ("make it 2 m over its longest side", ["fit all 2"]),
    ("make the rock 1 m over all", ["fit rock 1"]),
])
def test_cn4_7_a_length_over_its_longest_side_is_still_a_size(tmp_path, words, want):
    """The rule that a length before above, over, below, under or off is a place took 'over its longest side' too:
    'scale the rock to 2 m over its longest side' became 'scale rock 2' and 'make it 2 m over its longest side' no
    edit. A size word after it (its longest side, dimension, all) keeps the size reading."""
    ok, msg, lines = _ask_dry(tmp_path, _ROCKS, words)
    assert ok and lines == want, msg
    _ran(tmp_path, "new; " + _ROCKS, lines)


@pytest.mark.parametrize("setup,words,noun", [
    (_ROCKS, "The banner hangs across the two poles, 1.5 m above the floor.", "banner"),
    ("add cube crate 1", "make the rock sit 1 m above the floor", "rock"),
    ("add cube crate 1", "raise the rock until its bottom is 1 m above the floor", "rock"),
    ("add cube crate 1", "the rock floats 1 m above the floor", "rock"),
])
def test_cn4_8_the_note_names_the_missing_part_alone(tmp_path, setup, words, noun):
    """ask's note named a phrase: 'no banner hangs across in the scene', 'no rock sit in the scene', 'no rock until in
    the scene'. It names the part alone, cut at the verb or preposition after it: 'no banner in the scene'."""
    ok, msg, _lines = _ask_dry(tmp_path, setup, words)
    assert not ok and re.search(rf"no {noun} in the scene \(objects: ", msg), msg

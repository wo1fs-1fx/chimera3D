"""Tests for chimera3d/words.py (plain words -> canonical command lines) and the ask command's dry run."""
import json
import os
import shlex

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

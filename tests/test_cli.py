"""Tests for chimera3d/cli.py and commands_core.py: batches, undo, failed steps, 'given', notes,
macOS sidecar tidying, settings, doctor and help."""
import json
import os

import pytest

from chimera3d import config
from chimera3d import registry as R
from chimera3d.cli import Session, load_commands, main, run_lines
from chimera3d.registry import Arg, C3DError, Result
from chimera3d.scene import Obj, Scene

MAGIC = b"\x00\x05\x16\x07" + b"\x00" * 60


@pytest.fixture(autouse=True)
def _loaded():
    load_commands()


@pytest.fixture
def reg():
    """Register throwaway commands; the registry is put back afterwards."""
    cmds, als, warns = dict(R.COMMANDS), dict(R.ALIASES), list(R.REGISTRY_WARNINGS)
    yield R
    R.COMMANDS.clear()
    R.COMMANDS.update(cmds)
    R.ALIASES.clear()
    R.ALIASES.update(als)
    R.REGISTRY_WARNINGS[:] = warns


def msg(res):
    return res[-1]["message"]


def names(path):
    return list(Scene.load(path).objects)


def sidecar(path):
    """A fake macOS AppleDouble companion for path (what exFAT drives get)."""
    d, b = os.path.split(str(path))
    p = os.path.join(d, "._" + b)
    with open(p, "wb") as fh:
        fh.write(MAGIC)
    return p


# ---------------------------------------------------------------- batches and undo

def test_do_batch_saves_once_and_stops_at_the_first_error(c3d):
    ok, res = c3d("add cube; add sphere; fit nothing 2; add cone")
    assert not ok and len(res) == 3 and res[2]["ok"] is False and "no object named 'nothing'" in msg(res)
    assert names(c3d.scene_path) == ["cube", "sphere"]                 # the good steps were kept
    assert not os.path.exists(os.path.join(os.path.dirname(c3d.scene_path), ".scene.c3d.undo2"))


def test_main_do_run_json_and_quiet(tmp_path, capsys):
    scene = str(tmp_path / "m.c3d")
    assert main(["do", "add cube; fit cube 2", "--scene", scene]) == 0
    out = capsys.readouterr().out
    assert out.startswith("[1] ") and "\n[2] fit cube" in out
    steps = tmp_path / "steps.txt"
    steps.write_text("# a comment\nadd sphere ball\n\nmove ball 0,0,1\nfit nope 2\nadd cone\n")
    assert main(["run", str(steps), "--scene", scene]) == 1
    out = capsys.readouterr().out
    assert "[3] fit nope 2 -> error:" in out and "stopped at step 3; 2 step(s) before it were kept" in out
    assert main(["list", "--scene", scene, "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["ok"] and doc["scene"] == scene and doc["results"][0]["data"]["objects"] == ["cube", "ball"]
    assert main(["add", "cone", "--scene", scene, "--quiet"]) == 0 and capsys.readouterr().out == ""
    assert main(["frobnicate", "--scene", scene]) == 1
    assert "unknown command 'frobnicate'" in capsys.readouterr().out
    assert main(["run", str(tmp_path / "missing.txt")]) == 1
    assert "cannot read" in capsys.readouterr().out


def test_main_keeps_quoted_words(tmp_path, capsys):
    scene = str(tmp_path / "q.c3d")
    assert main(["text", "HELLO WORLD", "--name", "t", "--scene", scene]) == 0
    assert Scene.load(scene).objects["t"].meta["text"]["words"] == "HELLO WORLD"


def test_undo_three_levels(c3d):
    for line in ("add cube", "add sphere", "add cone", "add torus"):
        assert c3d(line)[0]
    for left in (["cube", "sphere", "cone"], ["cube", "sphere"], ["cube"]):
        ok, res = c3d("undo")
        assert ok and names(c3d.scene_path) == left
    ok, res = c3d("undo")
    assert not ok and "nothing to undo" in msg(res)
    ok, res = c3d("add cone; undo")
    assert not ok and "undo must be its own command" in msg(res)


# ---------------------------------------------------------------- R10: a failed step is never saved

def _register_breakers(R):
    @R.command("zz-boom", group="test", summary="adds an object, then fails")
    def boom(scene):
        scene.add(Obj("half_done", "empty"))
        raise C3DError("boom failed")

    @R.command("zz-crash", group="test", summary="adds an object, then crashes")
    def crash(scene):
        scene.add(Obj("crashed", "empty"))
        raise KeyError("bug")


def test_failed_step_changes_are_not_saved(c3d, reg):
    _register_breakers(reg)
    ok, res = c3d("add cube; zz-boom; add sphere")
    assert not ok and "boom failed" in msg(res)
    assert names(c3d.scene_path) == ["cube"]                              # cube kept, half_done dropped
    ok, res = c3d("add cone; zz-crash")
    assert not ok and "KeyError" in msg(res) and "internal" in msg(res)
    assert names(c3d.scene_path) == ["cube", "cone"]
    before = os.path.getmtime(c3d.scene_path)
    ok, res = c3d("zz-boom")                                              # first step: nothing saved at all
    assert not ok and names(c3d.scene_path) == ["cube", "cone"] and os.path.getmtime(c3d.scene_path) == before


def test_session_restores_after_a_failed_step(tmp_path, reg):
    _register_breakers(reg)
    ses = Session(str(tmp_path / "s.c3d"))
    ses.run_line("add cube")
    with pytest.raises(C3DError):
        ses.run_line("zz-boom")
    assert list(ses.scene.objects) == ["cube"] and ses.dirty
    ses.save()
    ses2 = Session(str(tmp_path / "s.c3d"))
    with pytest.raises(KeyError):
        ses2.run_line("zz-crash")
    assert not ses2.dirty and list(ses2.scene.objects) == ["cube"]       # reloaded from the file


# ---------------------------------------------------------------- R6 'given' and notes

def test_given_reaches_commands_that_ask(c3d, reg):
    seen = {}

    @reg.command("zz-given", group="test", summary="records what was typed", mutates=False,
                 args=[Arg("obj", "obj", "", kinds=("mesh",)), Arg("size", "float", "", default=1.0),
                       Arg("mode", "choice", "", default="a", choices=["a", "b"], flag=True)])
    def zz_given(scene, obj, size=1.0, mode="a", given=frozenset(), session=None):
        seen.update(given=given, session=session)
        return Result(f"{obj} {size} {mode}")

    assert c3d("add cube")[0]
    ok, res = c3d("zz-given 2 --mode bb")
    assert ok and seen["given"] == frozenset({"size", "mode"}) and isinstance(seen["session"], Session)
    assert res[0]["message"] == "cube 2.0 b\n(read 'bb' as 'b')"
    ok, res = c3d("zz-given cube")
    assert seen["given"] == frozenset({"obj"})


def test_notes_ride_along_on_errors(c3d, reg):
    @reg.command("zz-note", group="test", summary="fails after a fuzzy word", mutates=False,
                 args=[Arg("model", "choice", "", default="auto", choices=["auto", "da3"], flag=True)])
    def zz_note(scene, model="auto"):
        raise C3DError(f"{model} is not installed. models fetch da3")

    ok, res = c3d("zz-note --model dax")
    assert not ok and msg(res).endswith("da3 is not installed. models fetch da3\n(read 'dax' as 'da3')")


def test_text_align_middle_end_to_end(c3d):
    ok, res = c3d("text HI --align middle --name t")
    assert ok and c3d.load().objects["t"].meta["text"]["align"] == "center"
    assert "(read" not in res[0]["message"]


def test_render_transparent_yes(c3d):
    ok, res = c3d("add cube; render --transparent yes --size 32")
    assert ok and res[1]["data"]["path"].endswith(".png") and "yes" not in os.path.basename(res[1]["data"]["path"])


def test_move_typo_in_a_one_object_scene_says_how_it_was_read(c3d):
    assert c3d("add cube rock")[0]
    ok, res = c3d("move rokc 0,0,1")
    assert ok and res[0]["message"].endswith("(read 'rokc' as 'rock')")
    ok, res = c3d("decimate rok 0.5")
    assert not ok and "did you mean rock" in msg(res)


# ---------------------------------------------------------------- R11 macOS '._' sidecars

def test_tidy_sidecars_only_under_the_data_folder(tmp_path):
    data = config.data_dir()
    sub = os.path.join(data, "renders", "deep")
    os.makedirs(sub)
    f = os.path.join(sub, "x.png")
    open(f, "wb").close()
    own = sidecar(f)
    up1, up2 = sidecar(os.path.join(data, "renders", "deep")), sidecar(os.path.join(data, "renders"))
    other = os.path.join(sub, "._notes.txt")                              # not AppleDouble: kept
    with open(other, "w") as fh:
        fh.write("mine")
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    g = outside_dir / "y.png"
    g.write_bytes(b"")
    out_side = sidecar(g)
    assert config.tidy_sidecars([f, str(g), None, ""]) == 3
    assert not any(os.path.exists(p) for p in (own, up1, up2))
    assert os.path.exists(other) and os.path.exists(out_side)
    assert config.tidy_sidecars([f]) == 0


def test_cli_tidies_written_files_scene_and_undo(reg):
    data = config.data_dir()
    scene_path = os.path.join(data, "work", "s.c3d")
    os.makedirs(os.path.dirname(scene_path))
    Scene().save(scene_path)
    made = {}

    @reg.command("zz-write", group="test", summary="writes a file like macOS would on exFAT")
    def zz_write(scene):
        p = os.path.join(data, "out", "thing.bin")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "wb").close()
        made["side"] = [sidecar(p), sidecar(scene_path), sidecar(os.path.join(data, "work", ".s.c3d.undo1")),
                        sidecar(os.path.join(data, "out"))]
        scene.add(Obj("e", "empty"))
        return Result("wrote", files=[p])

    ok, res = run_lines(["zz-write"], scene_path)
    assert ok and os.path.exists(os.path.join(data, "work", ".s.c3d.undo1"))
    assert not any(os.path.exists(p) for p in made["side"])


def test_doctor_counts_and_tidies(c3d):
    data = config.data_dir()
    os.makedirs(os.path.join(data, "renders"))
    for i in range(3):
        p = os.path.join(data, "renders", f"r{i}.png")
        open(p, "wb").close()
        sidecar(p)
    keep = os.path.join(data, "._not_apple")
    with open(keep, "w") as fh:
        fh.write("x")
    ok, res = c3d("doctor")
    assert ok and "macOS '._' files in the data folder: 3" in msg(res) and "doctor --tidy" in msg(res)
    assert res[0]["data"]["sidecars"] == 3
    ok, res = c3d("doctor --tidy")
    assert ok and "removed 3 macOS '._' files from the data folder" in msg(res) and "MB freed" in msg(res)
    assert res[0]["data"]["sidecars_removed"] == 3 and res[0]["data"]["bytes_freed"] > 0
    assert os.path.exists(keep)
    ok, res = c3d("doctor")
    assert "macOS '._' files in the data folder: none" in msg(res)


# ---------------------------------------------------------------- R14 doctor

def test_doctor_lists_models_and_warnings(c3d, tmp_path, monkeypatch):
    models = tmp_path / "models"
    (models / "da3-small" / "onnx").mkdir(parents=True)
    (models / "da3-small" / "onnx" / "model.onnx").write_bytes(b"x")
    (models / "moge2-vits").mkdir()
    (models / "moge2-vits" / "model.onnx").write_bytes(b"x")
    (models / "da3-small" / "onnx" / "._model.onnx").write_bytes(MAGIC)
    monkeypatch.setenv("CHIMERA3D_MODELS", str(models))
    ok, res = c3d("doctor")
    assert ok and "depth models: da3-small, moge2-vits" in msg(res)
    monkeypatch.setenv("CHIMERA3D_MODELS", str(tmp_path / "empty"))
    (tmp_path / "empty").mkdir()
    ok, res = c3d("doctor")
    assert "depth models: none yet. get one with: models fetch da3" in msg(res)
    assert "downloaded on first" not in msg(res)
    monkeypatch.setattr(R, "REGISTRY_WARNINGS", ["alias 'x' of y is already used by z: kept z"])
    import chimera3d.commands_core as core
    monkeypatch.setattr(core, "REGISTRY_WARNINGS", R.REGISTRY_WARNINGS)
    from chimera3d import cli
    monkeypatch.setattr(cli, "LOAD_ERRORS", ["ops.broken: SyntaxError: bad"])
    ok, res = c3d("doctor")
    assert "!! alias 'x' of y is already used by z: kept z" in msg(res) and "!! ops.broken: SyntaxError" in msg(res)


def test_real_doctor_has_no_load_errors_or_warnings(c3d):
    ok, res = c3d("doctor")
    assert ok and "!!" not in msg(res)
    assert res[0]["data"]["load_errors"] == [] and res[0]["data"]["warnings"] == []


# ---------------------------------------------------------------- R13 settings

def test_settings_show_and_set(c3d):
    ok, res = c3d("settings")
    assert ok and msg(res) == "settings: 24 fps, frames 1-240 (240 frames, 10s), 1920x1080 (16:9)"
    assert res[0]["data"] == {"fps": 24, "frame_start": 1, "frame_end": 240, "resolution": [1920, 1080]}
    assert not os.path.exists(c3d.scene_path)                            # showing changes nothing
    ok, res = c3d("settings --fps 30 --start 1 --end 300 --res 720p")
    assert ok and msg(res).startswith("settings: fps 24 -> 30; frames 1-240 -> 1-300; resolution 1920x1080 -> 1280x720")
    sc = c3d.load()
    assert (sc.fps, sc.frame_start, sc.frame_end, sc.meta["resolution"]) == (30, 1, 300, [1280, 720])
    ok, res = c3d("timeline")
    assert ok and "30 fps, frames 1-300 (300 frames, 10s), 1280x720 (16:9)" in msg(res)


def test_settings_end_as_a_length(c3d):
    ok, res = c3d("settings --fps 30 --end 10s")
    assert ok and (c3d.load().frame_start, c3d.load().frame_end) == (1, 300)
    for line, want in [("settings --end 2:15", 4050), ("settings --end 1.5min", 2700), ("settings --end 1,440", 1440),
                       ("settings --start 101 --end 10 s", 400)]:
        ok, res = c3d(line)
        assert ok and c3d.load().frame_end == want, (line, msg(res))
    ok, res = c3d("settings --end soon")
    assert not ok and "use a frame like 240 or a length like 30s" in msg(res)


@pytest.mark.parametrize("text,want", [("1920x1080", (1920, 1080)), ("1080p", (1920, 1080)), ("720p", (1280, 720)),
                                       ("4k", (3840, 2160)), ("4K", (3840, 2160)), ("square", (1080, 1080)),
                                       ("1080", (1920, 1080)), ("1920*1080", (1920, 1080)), ("9:16", (1080, 1920)),
                                       ("16:9", (1920, 1080)), ("vertical", (1080, 1920)), ("1280 x 720", (1280, 720))])
def test_resolution_words(text, want):
    from chimera3d.commands_core import parse_resolution
    assert parse_resolution(text) == want


def test_settings_errors_say_what_to_type(c3d):
    for line, words in [("settings --res huge", "use 1920x1080, 1080p, 720p, 4k or square"),
                        ("settings --res 99999x2", "out of range"),
                        ("settings --res 1920", "'1920' is not a resolution"),
                        ("settings --fps 0", "fps must be 1-240"),
                        ("settings --fps nan", "fps: 'nan' is not a number"),
                        ("settings --start 300", "end frame 240 is before start frame 300. example: settings --start 300"),
                        ("settings --end -5", "end frame must be 0-"),
                        ("settings 30", "usage: settings [--fps N] [--start N] [--end N] [--res WxH]")]:
        ok, res = c3d(line)
        assert not ok and words in msg(res), (line, msg(res))


def test_settings_refuses_fps_with_a_baked_move(c3d):
    assert c3d("add cube; cammove idle --bars 1")[0]
    cam = next(o.name for o in c3d.load().objects.values() if o.kind == "camera")
    ok, res = c3d("settings --fps 30")
    assert not ok and msg(res) == (f"error: camera {cam} has a move baked at 24 fps. run 'camclear {cam}', "
                                   f"change fps, then cammove again")
    assert c3d.load().fps == 24
    ok, res = c3d("settings --fps 24 --end 480")                         # same fps: fine; the range note
    assert ok and f"note: {cam}'s move covers frames 1-" in msg(res)
    ok, res = c3d(f"camclear {cam}; settings --fps 30")
    assert ok and c3d.load().fps == 30


# ---------------------------------------------------------------- R2 help

@pytest.mark.parametrize("topic,first,more", [
    ("camera", "camera [name]", "more in [camera]: camclear, camexport, cammove, campresets"),
    ("render", "render [file]", "more in [render]: animate, turntable, views"),
    ("photo", "photo <image>", "more in [photo]: depthmap, models"),
    ("color", "color <obj> <color>", "more in [color]: gradient, material, texture, world"),
    ("light", "light <sun|point|spot|area>", "more in [light]: lights"),
    ("help", "help [topic]", "more in [help]: doctor, tools, version"),
])
def test_help_prefers_the_command(c3d, topic, first, more):
    ok, res = c3d(f"help {topic}")
    text = msg(res)
    last = text.splitlines()[-1]
    assert ok and text.startswith(first) and last.startswith(more.split(":")[0] + ": ")
    assert set(more.split(": ")[1].split(", ")) <= set(last.split(": ")[1].split(", "))   # (others may add more)


def test_help_groups_aliases_and_unknown(c3d):
    ok, res = c3d("help mesh")
    assert ok and msg(res).startswith("clean <obj>") and "subdivide <obj>" in msg(res)
    ok, res = c3d("help text")
    assert ok and msg(res).startswith("text [words]") and "more in" not in msg(res)   # nothing else in [text]
    ok, res = c3d("help colour")
    assert ok and msg(res).startswith("color <obj>") and "more in" not in msg(res)     # an alias, not a group
    ok, res = c3d("help decimat")
    assert not ok and "did you mean: decimate" in msg(res)
    ok, res = c3d("help")
    setup = [ln for ln in msg(res).splitlines() if ln.startswith("[help] ")]
    assert ok and msg(res).startswith("c3d <command>") and "doctor .., help [topic]" in setup[0]


def test_load_errors_are_kept():
    from chimera3d import cli
    assert isinstance(cli.LOAD_ERRORS, list) and cli.LOAD_ERRORS == []
    assert "settings" in R.COMMANDS and R.find_command("timeline").name == "settings"


# ---------------------------------------------------------------- review fixes (independent review)

def test_scene_path_problems_are_clean_errors(tmp_path, capsys):
    folder = tmp_path / "work"
    folder.mkdir()
    ok, res = run_lines(["add cube"], str(folder))
    assert not ok and msg(res) == (f"error: the scene {folder} is a folder. give a file: --scene "
                                   f"{folder / 'scene.c3d'}")
    import zipfile
    broken = tmp_path / "broken.c3d"
    with zipfile.ZipFile(broken, "w") as z:                               # a zip without scene.json
        z.writestr("other.txt", "x")
    ok, res = run_lines(["list"], str(broken))
    assert not ok and msg(res).startswith(f"error: {broken} is a damaged Chimera3D scene (no scene.json inside)")
    assert "internal" not in msg(res)
    assert main(["help", "--scene", str(folder)]) == 0                    # help needs no scene
    capsys.readouterr()


def test_a_failed_save_is_a_clean_error_and_keeps_the_undo_levels(c3d, monkeypatch):
    import errno
    assert c3d("add cube")[0] and c3d("add sphere")[0]
    d = os.path.dirname(c3d.scene_path)
    undo1, undo2 = os.path.join(d, ".scene.c3d.undo1"), os.path.join(d, ".scene.c3d.undo2")
    before, before_undo = open(c3d.scene_path, "rb").read(), open(undo1, "rb").read()

    def no_space(self, path):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(Scene, "save", no_space)
    ok, res = c3d("add cone")
    assert not ok and res[0]["ok"] and res[-1]["command"] == "(save)"
    assert msg(res).startswith(f"error: could not save the scene to {c3d.scene_path} (No space left on device)")
    monkeypatch.undo()
    assert open(c3d.scene_path, "rb").read() == before and open(undo1, "rb").read() == before_undo
    assert not os.path.exists(undo2)
    ok, res = c3d("undo")                                                 # still one real step back
    assert ok and names(c3d.scene_path) == ["cube"]


def test_help_with_several_words(c3d):
    for line, first in [("help add cube", "add <shape>"), ("help camera move", "camera [name]"),
                        ("help fill holes", "fill-holes <obj>"), ("help points to mesh", "points-to-mesh <obj>"),
                        ("help --topic mesh", "clean <obj>")]:
        ok, res = c3d(line)
        assert ok and msg(res).startswith(first), (line, msg(res))
    ok, res = c3d("help frobnicate now")
    assert not ok and "unknown command 'frobnicate'" in msg(res)
    ok, res = c3d("help turn")                                            # a verb synonym: its command
    assert ok and msg(res).startswith("rotate <obj>") and msg(res).endswith("(read 'turn' as 'rotate')")


def test_settings_review_fixes(c3d):
    assert c3d("add cube; cammove idle --bars 1")[0]
    cam = next(o.name for o in c3d.load().objects.values() if o.kind == "camera")
    n = c3d.load().objects[cam].data.anim.n_frames
    ok, res = c3d("settings --start 50 --end 400")                       # a move plays from the first frame
    assert ok and f"note: {cam}'s move covers frames 50-{49 + n}; to fill 50-400: cammove again" in msg(res)
    ok, res = c3d(f"settings --start 1 --end {n - 10}")
    assert ok and f"note: {cam}'s move covers frames 1-{n}, past the last frame ({n - 10})" in msg(res)
    ok, res = c3d("settings --end 1.5m")                                  # minutes, never 1.5 million frames
    assert ok and c3d.load().frame_end == 1 + 36 * 60 - 1
    ok, res = c3d("settings --end 1:99")
    assert not ok and "is not a time. use minutes:seconds like 2:15" in msg(res)
    ok, res = c3d("settings --res 16384x16")
    assert not ok and "wider or taller than 20:1" in msg(res)
    ok, res = c3d("settings --res 7680x1080")                            # an LED wall is fine
    assert ok and c3d.load().meta["resolution"] == [7680, 1080]


def test_settings_reads_resolution_like_the_renderer():
    from chimera3d.commands_core import scene_resolution
    sc = Scene()
    for bad in ([1920.5, 1080], ["a", 2], [0, 1080], None, [100000, 10]):
        sc.meta["resolution"] = bad
        assert scene_resolution(sc) == sc.resolution() == (1920, 1080), bad
    sc.meta["resolution"] = [1280, 720]
    assert scene_resolution(sc) == (1280, 720)


def test_early_errors_are_json_with_json_and_never_tracebacks(tmp_path, capsys):
    scene = str(tmp_path / "e.c3d")
    assert main(["run", "--json", "--scene", scene]) == 1
    doc = json.loads(capsys.readouterr().out)
    assert doc["ok"] is False and doc["results"][0]["message"] == "error: run needs a file with one command per line"
    binary = tmp_path / "steps.bin"
    binary.write_bytes(b"\xff\xfe\x00bad")
    assert main(["run", str(binary), "--scene", scene]) == 1
    assert "is not a text file" in capsys.readouterr().out
    assert main(["do", '"open quote', "--scene", scene, "--json"]) == 1
    assert "Check your quotes" in json.loads(capsys.readouterr().out)["results"][0]["message"]
    assert not os.path.exists(scene)


def test_new_checks_fps(c3d):
    ok, res = c3d("new --fps 0")
    assert not ok and "fps must be 1-240" in msg(res)
    ok, res = c3d("new --fps 30")
    assert ok and msg(res).endswith(", 30 fps") and c3d.load().fps == 30


def test_info_all_is_the_whole_scene(c3d):
    assert c3d("add cube rock")[0]
    for line in ("info all", "info scene", "info auto"):
        ok, res = c3d(line)
        assert ok and msg(res).startswith("1 objects |"), (line, msg(res))
    ok, res = c3d("info rok")
    assert not ok and "did you mean rock" in msg(res)


def test_info_names_a_slab_and_the_line_that_cuts_it_off(c3d):
    """bench R5 (slab-robot): info <obj> says what the slab measures and how to cut it off (the scene line, which the
    agent reads on every step, gives the fact only); nothing for a mesh without one."""
    import numpy as np
    from chimera3d import mesh_utils as mu
    from chimera3d.scene import Mesh

    def box(sx, sy, sz, cz):
        p = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * [sx, sy, sz] + [0, 0, cz]
        f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
             [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
        return Mesh(positions=p, faces=f)
    sc = Scene()
    sc.add(Obj("robot", "mesh", mu.concat_meshes([box(2, 2, 0.03, -0.265), box(0.4, 0.3, 0.5, 0)])))
    sc.add(Obj("crate", "mesh", box(1, 1, 1, 3)))
    sc.save(c3d.scene_path)
    ok, res = c3d("info robot")
    lines = msg(res).splitlines()
    assert ok and lines[0].endswith("on a 3 cm slab 2.00x2.00m (part of the mesh)") and "--slab" not in lines[0]
    assert lines[3] == "  slab: 3 cm thick, 2.00x2.00m, 14 tris, under 0.40x0.30x0.50m of model: clean robot --slab " \
                       "cuts it off", lines
    ok, res = c3d("info crate")
    assert ok and "slab" not in msg(res)


# ---------------------------------------------------------------- phase 3 fixes (fix-core)

def test_k5_settings_reads_a_wxh_text_like_the_renderer(c3d):
    sc = Scene()
    sc.meta["resolution"] = "1280x720"                     # (the old reading took '1' and '2' from the text)
    sc.save(c3d.scene_path)
    ok, res = c3d("settings")
    assert ok and msg(res).endswith("1280x720 (16:9)") and res[0]["data"]["resolution"] == [1280, 720]
    from chimera3d.commands_core import scene_resolution
    assert scene_resolution(sc) == sc.resolution() == (1280, 720)


def test_k6_settings_start_keeps_camera_params_in_scene_frames(c3d):
    assert c3d("add cube; cammove slingshot --bpm 120 --bars 2")[0]
    cam = next(o for o in c3d.load().objects.values() if o.kind == "camera")
    before = cam.data.anim.params
    assert before["frame_start"] == 1 and before["hits"] and before["beat_frames"]
    ok, res = c3d("settings --start 50 --end 200")
    assert ok
    after = next(o for o in c3d.load().objects.values() if o.kind == "camera").data.anim.params
    n = cam.data.anim.n_frames
    assert (after["frame_start"], after["frame_end"]) == (50, 49 + n)
    assert after["beat_frames"] == [b + 49 for b in before["beat_frames"] if b + 49 <= 49 + n]
    assert [h[0] for h in after["hits"]] == [h[0] + 49 for h in before["hits"]]
    assert after["cuts"] == [c + 49 for c in before["cuts"]]
    ok, res = c3d("settings --end 300")                    # the start did not move: nothing renumbered
    assert ok and next(o for o in c3d.load().objects.values() if o.kind == "camera").data.anim.params == after


@pytest.mark.parametrize("line,want,res_", [("settings 1080p", "resolution 1920x1080 -> 1920x1080", [1920, 1080]),
                                           ("settings 4k", "resolution 1920x1080 -> 3840x2160", [3840, 2160]),
                                           ("settings square", "resolution 1920x1080 -> 1080x1080", [1080, 1080]),
                                           ("settings 30fps", "fps 24 -> 30", None),
                                           ("settings 30 fps", "fps 24 -> 30", None),
                                           ("settings 4k 60fps", "fps 24 -> 60; resolution", [3840, 2160])])
def test_k8_settings_words_without_options(c3d, line, want, res_):
    ok, res = c3d(line)
    assert ok, msg(res)
    if line == "settings 1080p":                           # (1080p is the default: shown, nothing changed)
        assert msg(res) == "settings: 24 fps, frames 1-240 (240 frames, 10s), 1920x1080 (16:9)"
        return
    assert msg(res).startswith(f"settings: {want}") and "\nnow: " in msg(res)
    if res_:
        assert c3d.load().meta["resolution"] == res_
        assert "render --size N" in msg(res)               # previews keep --size: the result says so


def test_f2_verb_synonyms_run_with_a_note_and_hints_give_the_line(c3d):
    assert c3d("add cube rock")[0]
    ok, res = c3d("turn rock z 90")
    assert ok and res[0]["message"].endswith("(read 'turn' as 'rotate')") and c3d.load().objects["rock"].rotation[2] == 90
    ok, res = c3d("copy rock")
    assert ok and "rock2" in c3d.load().objects
    ok, res = c3d("lift rock 1")
    assert not ok and msg(res) == "error: unknown command 'lift'. use: move rock 0,0,1 (z is up, metres)"


def test_f2_open_and_load_say_the_scene_was_replaced(c3d, tmp_path):
    other = tmp_path / "other.c3d"
    sc = Scene()
    sc.add(Obj("thing", "empty"))
    sc.save(str(other))
    assert c3d("add cube; add sphere; light spot key")[0]
    ok, res = c3d(f"load {other}")
    assert ok and res[0]["message"].endswith("(replaced the scene: 3 objects gone, undo brings them back)")
    assert names(c3d.scene_path) == ["thing"]
    ok, res = c3d(f"open {other}")
    assert ok and res[0]["message"].endswith("(replaced the scene: 1 object gone, undo brings them back)")
    ok, res = c3d("new")
    assert ok and msg(res) == "new empty scene (undo brings the old one back)"           # said once, not twice
    ok, res = c3d(f"open {other}")
    assert ok and "replaced the scene" not in res[0]["message"]                            # nothing was there


NO_DRIVE = "/Volumes/C3D-test-no-such-drive/Chimera3D_SSD"   # (never made: /Volumes is root's, and it is checked)


def test_f6_a_data_folder_on_a_missing_drive_is_a_clear_error(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CHIMERA3D_DATA", NO_DRIVE)
    with pytest.raises(config.DataDirError) as e:
        config.data_dir()
    assert isinstance(e.value, C3DError) and isinstance(e.value, OSError)
    assert "(CHIMERA3D_DATA)" in str(e.value) and "plug it in, or set CHIMERA3D_DATA=" in str(e.value)
    monkeypatch.delenv("CHIMERA3D_DATA")
    monkeypatch.setattr(config, "_CFG_CACHE", {"data_dir": NO_DRIVE})
    with pytest.raises(config.DataDirError, match=r"\(chimera3d.json\) is not there"):
        config.data_dir()
    scene = str(tmp_path / "s.c3d")
    ok, res = run_lines(["add cube rock", "export rock mixxer"], scene)
    assert not ok and res[0]["ok"] and msg(res).startswith(f"error: the data folder {NO_DRIVE} (chimera3d.json) is "
                                                           f"not there") and "internal" not in msg(res)
    ok, res = run_lines(["render --size 32"], scene)
    assert not ok and "is not there" in msg(res)
    ok, res = run_lines(["doctor"], scene)
    assert ok and f"!! the data folder {NO_DRIVE}" in msg(res) and res[0]["data"]["data_dir"] is None
    ok, res = run_lines(["recipes"], scene)                  # (only the user recipe folder is skipped)
    assert ok and "photo-to-mixxer" in msg(res)
    assert not (home / "Chimera3D_data").exists()            # never the system disk behind its back
    assert names(scene) == ["rock"]


def test_f6_a_data_folder_that_cannot_be_made_is_a_clear_error(tmp_path, monkeypatch):
    f = tmp_path / "a_file"
    f.write_text("x")
    monkeypatch.setenv("CHIMERA3D_DATA", str(f / "data"))
    with pytest.raises(config.DataDirError, match=r"cannot be made \(.*\)\. set CHIMERA3D_DATA=|cannot be made"):
        config.data_dir()
    ok, res = run_lines(["add cube", "export cube"], str(tmp_path / "s.c3d"))
    assert not ok and "cannot be made" in msg(res) and "internal" not in msg(res) and "PermissionError" not in msg(res)


def test_f8_the_default_scene_lives_in_the_data_folder(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    from chimera3d.cli import default_scene_path
    want = os.path.join(config.data_dir(), "scenes", "scene.c3d")
    assert default_scene_path() == want and not os.path.exists(os.path.dirname(want))   # (made by the first save)
    ok, res = run_lines(["doctor"])
    assert ok and f"scene: {want} (none yet)" in msg(res) and not os.path.exists(os.path.dirname(want))
    ok, res = run_lines(["add cube"])
    ok2, res2 = run_lines(["add sphere"])
    assert ok and ok2 and names(want) == ["cube", "sphere"] and os.path.exists(os.path.join(os.path.dirname(want),
                                                                                             ".scene.c3d.undo1"))
    assert os.listdir(work) == []                            # nothing in the current folder
    Scene().save(str(work / "scene.c3d"))                    # an older setup's ./scene.c3d is still used
    assert default_scene_path() == str(work / "scene.c3d")
    monkeypatch.setenv("C3D_SCENE", str(tmp_path / "env.c3d"))
    assert default_scene_path() == str(tmp_path / "env.c3d")
    ses = Session()
    assert ses.scene_path == str(tmp_path / "env.c3d")


def test_f8_doctor_shows_the_scene_and_its_undo_size(c3d):
    assert c3d("add cube")[0] and c3d("add sphere")[0]
    ok, res = c3d("doctor")
    assert ok and f"scene: {c3d.scene_path} (" in msg(res) and "undo copies" in msg(res)
    assert res[0]["data"]["scene_bytes"] > 0 and res[0]["data"]["undo_bytes"] > 0


def test_f9_the_undo_copy_is_atomic_and_stale_temp_files_go(c3d, monkeypatch):
    import shutil
    import time as _time
    assert c3d("add cube")[0] and c3d("add sphere")[0]
    d = os.path.dirname(c3d.scene_path)
    levels = sorted(n for n in os.listdir(d) if ".undo" in n)
    real = shutil.copyfileobj

    def half_copy(fsrc, fdst, length=0):
        fdst.write(b"PK half")
        raise KeyboardInterrupt                                  # stopped in the middle of the copy

    monkeypatch.setattr(shutil, "copyfileobj", half_copy)
    with pytest.raises(KeyboardInterrupt):
        c3d("add cone")
    monkeypatch.setattr(shutil, "copyfileobj", real)
    assert sorted(n for n in os.listdir(d) if ".undo" in n) == levels   # no half copy became a level
    assert not [n for n in os.listdir(d) if n.endswith(".tmp")]         # (and its temp file went)
    assert names(c3d.scene_path) == ["cube", "sphere"]
    old, new = os.path.join(d, ".c3d_ab12cd34.tmp"), os.path.join(d, ".c3d_zz98yy76.tmp")
    for p in (old, new):
        open(p, "wb").close()
    os.utime(old, (_time.time() - 3600, _time.time() - 3600))
    assert c3d("add cone")[0]
    assert not os.path.exists(old) and os.path.exists(new)       # (a save in progress elsewhere is young)


SIGTERM_SCRIPT = r'''
import os, signal, sys, time
sys.path.insert(0, sys.argv[1])
import numpy as np
from chimera3d import cli
cli.load_commands()
real = np.save
def stop_midway(*a, **k):                    # SIGTERM in the middle of writing the scene file
    real(*a, **k)
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(2)
np.save = stop_midway
sys.exit(cli.main(["add", "sphere", "--scene", sys.argv[2]]))
'''


def test_f9_sigterm_during_a_save_leaves_nothing_behind(c3d, tmp_path):
    import subprocess
    import sys
    if not hasattr(__import__("signal"), "SIGTERM"):
        pytest.skip("no SIGTERM here")
    assert c3d("add cube")[0]
    before = open(c3d.scene_path, "rb").read()
    d = os.path.dirname(c3d.scene_path)
    script = tmp_path / "term.py"
    script.write_text(SIGTERM_SCRIPT)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = subprocess.run([sys.executable, str(script), root, c3d.scene_path], capture_output=True, text=True,
                       timeout=60, env=dict(os.environ))
    assert p.returncode == 143, p.stdout + p.stderr
    assert "Traceback" not in p.stderr
    assert open(c3d.scene_path, "rb").read() == before            # not saved, not damaged
    assert not [n for n in os.listdir(d) if n.endswith(".tmp")]    # no temp file left
    assert not [n for n in os.listdir(d) if ".undo" in n]          # and no undo level for a save that never was


def test_f11_tools_has_no_dead_json_flag(capsys, tmp_path):
    usage = R.COMMANDS["tools"].usage()
    assert usage == "tools [group]" and "--json" not in R.COMMANDS["tools"].help()
    assert main(["tools", "mesh"]) == 0
    arr = json.loads(capsys.readouterr().out)
    assert isinstance(arr, list) and {t["function"]["name"] for t in arr} >= {"c3d_decimate", "c3d_clean"}
    assert main(["tools", "mesh", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["ok"] and doc["results"][0]["data"]["schemas"] == arr          # the array itself, not a string
    assert main(["tools", "meshes"]) == 1 and "groups:" in capsys.readouterr().out


def test_f12_bool_flags_that_are_on_show_how_to_turn_them_off():
    assert "[--no-merge]" in R.COMMANDS["mirror"].usage() and "[--merge]" not in R.COMMANDS["mirror"].usage()
    for c in R.COMMANDS.values():
        for a in c.args:
            if a.flag and a.type == "bool":
                assert a.usage() == (f"[--no-{a.name}]" if a.default is True else f"[--{a.name}]"), (c.name, a.name)


def test_f14_passed_tests_leave_no_temp_folders(request):
    factory = request.config._tmp_path_factory
    if os.environ.get("C3D_KEEP_TMP") == "1":
        pytest.skip("C3D_KEEP_TMP=1 keeps them")
    assert factory._retention_policy == "failed"

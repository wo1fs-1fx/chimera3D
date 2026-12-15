"""Tests for chimera3d/registry.py: Arg usage/help, numbers, the parser (strict and lenient paths),
duplicate names, signatures, synonyms and the cheat sheet."""
import functools
import math

import numpy as np
import pytest

from chimera3d import registry as R
from chimera3d.registry import Arg, C3DError, Command, parse, parse_ex
from chimera3d.scene import Camera, Mesh, Obj, Scene


# ---------------------------------------------------------------- helpers

def box():
    p = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (0, 1)], dtype=float)
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return Mesh(p, f)


def scene(*names, cams=()):
    sc = Scene()
    for n in names:
        sc.add(Obj(n, "mesh", box()))
    for n in cams:
        sc.add(Obj(n, "camera", Camera()))
    return sc


def mk(*args, name="t", example=""):
    return Command(name=name, group="test", summary="a test command", args=list(args),
                   fn=lambda *a, **k: None, example=example or f"{name} ...")


def P(cmd, line, sc=None):
    return parse_ex(cmd, line.split(), sc)


def err(cmd, line, sc=None) -> str:
    with pytest.raises(C3DError) as e:
        parse_ex(cmd, line.split(), sc)
    return str(e.value)


@pytest.fixture(scope="module", autouse=True)
def _loaded():
    from chimera3d.cli import load_commands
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


class _Shown(str):
    pass


class _DefFloat(float):
    def __str__(self):
        return f"{float(self):g}"


# ---------------------------------------------------------------- R1 usage / help

@pytest.mark.parametrize("arg,usage", [
    (Arg("res", "str", "", default=None, flag=True, show="WxH"), "[--res WxH]"),
    (Arg("fps", "int", "", default=None, flag=True), "[--fps N]"),
    (Arg("scale", "float", "", default=None, flag=True), "[--scale N]"),
    (Arg("to", "vec3", "", default=None, flag=True), "[--to x,y,z]"),
    (Arg("color", "color", "", default=None, flag=True), "[--color color]"),
    (Arg("song", "path", "", default=None, flag=True), "[--song file]"),
    (Arg("aim", "obj", "", default=None, flag=True), "[--aim name]"),
    (Arg("name", "str", "", default=None, flag=True), "[--name text]"),
    (Arg("words", "text", "", default=None, flag=True), "[--words text]"),
    (Arg("mode", "choice", "", default=None, choices=["a", "b"], flag=True), "[--mode a|b]"),
    (Arg("pick", "choice", "", default=None, choices=list("abcdefghi"), flag=True), "[--pick pick]"),
    (Arg("need", "int", "", flag=True), "[--need N]"),                            # REQUIRED flag: a hint too
    (Arg("size", "float", "", default=_DefFloat(1.0), flag=True), "[--size 1]"),
    (Arg("at", "vec3", "", default=(0.0, 0.5, 0.0), flag=True), "[--at 0,0.5,0]"),
    (Arg("camera", "str", "", default=_Shown("active"), flag=True), "[--camera active]"),
    (Arg("x", "bool", "", default=False, flag=True), "[--x]"),
    (Arg("merge", "bool", "", default=True, flag=True), "[--no-merge]"),            # on by default: how to turn it off
    (Arg("obj", "obj", ""), "<obj>"),
    (Arg("axis", "choice", "", choices=["x", "y"]), "<x|y>"),
    (Arg("offset", "vec3", "", default=None), "[offset:x,y,z]"),
    (Arg("amount", "text", "", show="0.3|5000"), "<0.3|5000>"),
])
def test_usage_labels(arg, usage):
    assert arg.usage() == usage


def test_default_str_still_works_for_modules():
    assert Arg("n", "str", "", default=None)._default_str() == "n"
    assert Arg("n", "str", "")._default_str() == "n"
    assert Arg("v", "vec3", "", default=(1.0, 2.5, 0.0))._default_str() == "1,2.5,0"
    assert Arg("c", "str", "", default=_Shown("all"))._default_str() == "all"


def test_help_omits_none_defaults_and_keeps_real_ones():
    c = mk(Arg("obj", "obj", "the object"), Arg("scale", "float", "bump width", default=None, flag=True),
           Arg("seed", "int", "seed", default=0, flag=True),
           Arg("target", "str", "what to circle", default=_Shown("all"), flag=True),
           Arg("mode", "choice", "how", default="a", choices=["a", "b"], flag=True))
    h = c.help()
    assert "scale: bump width\n" in h and "(default scale)" not in h
    assert "seed: seed (default 0)" in h and "target: what to circle (default all)" in h
    assert "mode: how; one of: a, b (default a)" in h
    assert c.usage() == "t <obj> [--scale N] [--seed 0] [--target all] [--mode a]"


def test_usage_labels_are_values_not_whole_options():
    # show labels the value (--res WxH): a whole option there reads twice ('[--onto [--onto obj]]')
    assert not [(c.name, a.name, a.show) for c in R.COMMANDS.values() for a in c.args
                if a.show.strip().startswith(("[", "<", "-"))]
    assert not [(c.name, a.name) for c in R.COMMANDS.values() for a in c.args if "[--" in a.usage()[1:]]
    assert R.COMMANDS["move"].usage() == ("move <obj> [offset] [--to x,y,z] [--onto obj] "
                                          "[--side top|front|back|left|right|bottom]")
    assert R.COMMANDS["add"].usage().endswith(" [--color color] [--onto obj] "
                                              "[--side top|front|back|left|right|bottom]")


def test_a_whole_option_as_show_is_warned_about(reg):
    # (a plugin's mistake shows in its usage twice: the registry says so when it loads)
    @reg.command("zzshow", "test", "a command with a bad usage label",
                 args=[Arg("seed", "int", "seed", default=None, flag=True, show="[--seed N]")])
    def _zz(scene, seed=None):
        return None
    assert any("zzshow seed: show='[--seed N]' is a whole option" in w for w in reg.REGISTRY_WARNINGS)


def test_real_usage_lines():
    assert R.COMMANDS["settings"].usage() == "settings [--fps N] [--start N] [--end N] [--res WxH]"
    assert "[--scale N]" in R.COMMANDS["noise"].usage()
    assert "(default strength)" not in R.COMMANDS["noise"].help()          # strength: default None


# ---------------------------------------------------------------- R3 numbers

@pytest.mark.parametrize("tok,want", [
    ("2", 2.0), ("0.5", 0.5), (".5", 0.5), ("-3", -3.0), ("+2", 2.0), ("1e3", 1000.0), ("1_000", 1000.0),
    ("5mm", 0.005), ("50cm", 0.5), ("2m", 2.0), ("1.5km", 1500.0), ("2 m", 2.0), ("2meters", 2.0),
    ("30%", 0.3), ("90deg", 90.0), ("90°", 90.0), ("90degrees", 90.0), ("2x", 2.0), ("x2", 2.0),
    ("1.5s", 1.5), ("2sec", 2.0), ("3seconds", 3.0), ("128bpm", 128.0), ("512px", 512.0),
    ("20,000", 20000.0), ("1,234.5", 1234.5), ("0,5", 0.5), ("12,25", 12.25), ("-0,75", -0.75), ("0,125", 0.125),
    ("-5cm", -0.05),
])
def test_float_numbers(tok, want):
    assert R.number(tok, "float") == pytest.approx(want)
    a = Arg("size", "float", "")
    assert R.convert(a, tok, None) == pytest.approx(want)


@pytest.mark.parametrize("tok,want", [
    ("24", 24), ("50k", 50000), ("50K", 50000), ("1.5m", 1500000), ("2M", 2000000), ("20,000", 20000),
    ("1,000,000", 1000000), ("1024px", 1024), ("30fps", 30), ("3x", 3), ("2.6", 3),
])
def test_int_numbers(tok, want):
    assert R.convert(Arg("n", "int", ""), tok, None) == want


@pytest.mark.parametrize("tok", ["nan", "inf", "-inf", "infinity", "1e999", "NaN", "lots", "", "1,5", "5cm",
                                 "50%", "2,0000", "1,2,3", "0x10", "--"])
def test_bad_ints_are_clean_errors(tok):
    with pytest.raises(C3DError, match="iterations: .* is not a number. use a whole number"):
        R.convert(Arg("iterations", "int", ""), tok, None)


@pytest.mark.parametrize("tok", ["nan", "inf", "-inf", "1e999", "big", "5kg", "2k", "1,2,3", "1,2345", "12,255,5"])
def test_bad_floats_are_clean_errors(tok):
    with pytest.raises(C3DError) as e:
        R.convert(Arg("size", "float", ""), tok, None)
    assert str(e.value) == f"size: '{tok}' is not a number. use a number like 2, 0.5, 30%, 5cm"


def test_python_numbers_and_non_finite_values():
    assert R.convert(Arg("s", "float", ""), 2, None) == 2
    assert R.convert(Arg("n", "int", ""), 2.0, None) == 2
    for bad in (math.nan, math.inf):
        with pytest.raises(C3DError):
            R.convert(Arg("s", "float", ""), bad, None)
        with pytest.raises(C3DError):
            R.convert(Arg("n", "int", ""), bad, None)


def test_lens_unit_reads_millimetres():
    lens = Arg("lens", "float", "", default=35, flag=True, unit="mm")
    assert R.convert(lens, "50mm", None) == 50 and R.convert(lens, "5cm", None) == pytest.approx(50)
    assert R.convert(lens, "50", None) == 50
    assert [a for a in R.COMMANDS["camera"].args if a.name == "lens"][0].unit == "mm"


def test_old_rstrip_m_bug_is_gone():
    a = Arg("size", "float", "")
    assert R.convert(a, "5mm", None) == pytest.approx(0.005)       # was 5 metres
    assert R.convert(a, "50cm", None) == pytest.approx(0.5)        # was an error


# ---------------------------------------------------------------- vec3 (R9)

@pytest.mark.parametrize("val,want", [("1,2,3", (1, 2, 3)), ("1 2 3", (1, 2, 3)), ("(1, 2, 3)", (1, 2, 3)),
                                      ("[0,0,1]", (0, 0, 1)), ("1m,50cm,0", (1, 0.5, 0)), ("2", (2, 2, 2)),
                                      ((1, 2, 3), (1, 2, 3))])
def test_vec3_forms(val, want):
    assert R.convert(Arg("at", "vec3", ""), val, None) == pytest.approx(want)


def test_vec3_errors_and_single_error():
    a = Arg("at", "vec3", "")
    with pytest.raises(C3DError, match=r"at: need 3 numbers like 0,0,1 \(got '1,2'\)"):
        R.convert(a, "1,2", None)
    with pytest.raises(C3DError, match="at: 'nan' is not a number. use 3 numbers like 0,0,1"):
        R.convert(a, "nan,0,0", None)
    with pytest.raises(C3DError, match="at: 'inf' is not a number"):
        R.convert(a, "1 inf 2", None)
    single = Arg("offset", "vec3", "", default=(0, 0, 0), flag=True, single="error")
    with pytest.raises(C3DError, match=r"offset: give 3 numbers x,y,z like 2,0,0 \(got '2'\)"):
        R.convert(single, "2", None)
    assert R.convert(single, "2,0,0", None) == (2, 0, 0)


def test_duplicate_offset_asks_for_three_numbers():
    dup = R.COMMANDS["duplicate"]
    assert next(a for a in dup.args if a.name == "offset").single == "error"
    assert "give 3 numbers" in err(dup, "rock --offset 2", scene("rock"))


# ---------------------------------------------------------------- the existing parser

def test_keyword_forms_and_positionals():
    c = mk(Arg("obj", "obj", ""), Arg("size", "float", "", default=1.0), Arg("mode", "choice", "", default="a",
           choices=["a", "b"], flag=True), Arg("keep-edges", "bool", "", default=False, flag=True))
    sc = scene("rock", "tree")
    for line in ("rock 2 --mode b", "rock 2 --mode=b", "rock 2 mode=b", "--mode b rock size=2", "rock --size 2 --mode B"):
        kw, given, notes = P(c, line, sc)
        assert kw["obj"] == "rock" and kw["size"] == 2 and kw["mode"] == "b", line
    kw, given, _ = P(c, "rock --keep-edges", sc)
    assert kw["keep-edges"] is True and given == {"obj", "keep-edges"}
    assert P(c, "rock keep_edges=true", sc)[0]["keep-edges"] is True


def test_vec3_three_numbers_positional_and_flag():
    c = mk(Arg("obj", "obj", ""), Arg("offset", "vec3", "", default=None), Arg("to", "vec3", "", default=None, flag=True))
    sc = scene("rock", "tree")
    assert P(c, "rock 1 2 3", sc)[0]["offset"] == (1, 2, 3)
    assert P(c, "rock 1,2,3", sc)[0]["offset"] == (1, 2, 3)
    kw = P(c, "rock --to 4 5 6", sc)[0]
    assert kw["to"] == (4, 5, 6) and kw["offset"] is None


def test_missing_args_get_the_default_object_itself():
    sentinel, tup = _Shown("x,y,z"), (0.0, 0.0, 0.0)
    c = mk(Arg("obj", "obj", ""), Arg("at", "vec3", "", default=sentinel, flag=True),
           Arg("off", "vec3", "", default=tup, flag=True), Arg("size", "float", "", default=_DefFloat(1.0), flag=True))
    kw, given, _ = P(c, "rock", scene("rock", "tree"))
    assert kw["at"] is sentinel and kw["off"] is tup and type(kw["size"]) is _DefFloat and given == {"obj"}


def test_obj_auto_fill_and_skip_in_a_one_object_scene():
    c = mk(Arg("obj", "obj", "", kinds=("mesh",)), Arg("size", "float", ""))
    sc = scene("rock", cams=["Camera"])
    kw, given, _ = P(c, "2", sc)
    assert kw == {"obj": "rock", "size": 2} and given == {"size"}           # filled in, not typed
    kw, given, _ = P(c, "rock 2", sc)
    assert given == {"obj", "size"}
    with pytest.raises(C3DError, match="t: missing <obj>"):
        P(c, "", scene("a", "b"))


def test_text_swallows_the_rest():
    c = mk(Arg("words", "text", "", default=None), Arg("size", "float", "", default=1.0, flag=True))
    kw, given, _ = P(c, "HELLO BIG WORLD --size 2")
    assert kw["words"] == "HELLO BIG WORLD" and kw["size"] == 2 and given == {"words", "size"}


def test_error_hints():
    c = mk(Arg("obj", "obj", ""), Arg("size", "float", "size in m"), Arg("mode", "choice", "", default="alpha",
           choices=["alpha", "beta"], flag=True), example="t rock 2")
    sc = scene("rock", "tree")
    assert "unknown option --sise. did you mean --size?" in err(c, "rock --sise 2", sc)
    assert "--size needs a value" in err(c, "rock --size", sc)
    assert err(c, "rock", sc) == "t: missing <size> (size in m). usage: t <obj> <size> [--mode alpha]  example: t rock 2"
    assert "t: unexpected 'what now'. usage:" in err(c, "rock 2 what now", sc)
    assert "mode: 'gamma' is not one of alpha, beta" in err(c, "rock 2 --mode gamma", sc)


def test_a_command_may_word_its_own_missing_positional():
    """Command.missing (@command(missing=...)): the command's own words for a needed positional left out, given the
    arg's name, what was read and the names typed; None keeps the parser's error. The usage is unchanged (rotate's
    axis stays <axis>: 'rotate rock --about 0 0 0' says give the turn too, the point kept: integration review F9)."""
    seen = []

    def own(arg, kwargs, given):
        seen.append((arg, dict(kwargs), set(given)))
        return f"t: give the {arg} too, like: t {kwargs['obj']} 2 --mode beta" if "mode" in given else None
    c = mk(Arg("obj", "obj", ""), Arg("size", "float", "size in m"), Arg("mode", "choice", "", default="alpha",
           choices=["alpha", "beta"], flag=True), example="t rock 2")
    c.missing = own
    sc = scene("rock", "tree")
    assert err(c, "rock --mode beta", sc) == "t: give the size too, like: t rock 2 --mode beta"
    assert seen[-1][0] == "size" and seen[-1][1]["obj"] == "rock" and seen[-1][2] == {"obj", "mode"}
    assert err(c, "rock", sc) == ("t: missing <size> (size in m). usage: t <obj> <size> [--mode alpha]  example: "
                                  "t rock 2")                                       # (None: the parser's own)
    assert c.usage() == "t <obj> <size> [--mode alpha]"
    rot = R.COMMANDS["rotate"]
    assert rot.usage().startswith("rotate <obj> <axis> [degrees]") and rot.missing is not None
    assert err(rot, "rock --about 0 0 0", sc) == ("rotate: 0 0 0 is the point to turn around; give the turn too, "
                                                 "like: rotate rock z 90 --about 0,0,0")
    assert "missing <axis>" in err(rot, "rock", sc)


def test_fuzzy_choices_add_a_note():
    c = mk(Arg("model", "choice", "", default="auto", choices=["auto", "da3", "da2", "moge"], flag=True))
    kw, given, notes = P(c, "--model midas")
    assert kw["model"] == "da3" and notes == ["read 'midas' as 'da3'"]
    kw, given, notes = P(c, "--model DA2")
    assert kw["model"] == "da2" and notes == []                             # case only: no note


def test_parse_returns_kwargs_only():
    c = mk(Arg("n", "int", "", default=3))
    assert parse(c, ["5"], None) == {"n": 5}


# ---------------------------------------------------------------- R4 bool flags take a true/false word

@pytest.mark.parametrize("line,want", [("--transparent yes", True), ("--transparent no", False),
                                       ("--transparent on", True), ("--transparent off", False),
                                       ("--transparent 1", True), ("--transparent 0", False),
                                       ("--transparent", True), ("--transparent=no", False),
                                       ("--transparent shot.png", True), ("--no-transparent", False)])
def test_bool_flag_words(line, want):
    c = mk(Arg("file", "path", "", default=None), Arg("transparent", "bool", "", default=False, flag=True))
    kw, given, _ = P(c, line)
    assert kw["transparent"] is want and "transparent" in given
    assert kw["file"] == ("shot.png" if "shot" in line else None)


# ---------------------------------------------------------------- R5 duplicate names

def test_no_registration_warnings_in_the_real_commands():
    assert R.REGISTRY_WARNINGS == []
    assert R.find_command("camanim").name == "cammove"
    assert "camanim" not in R.COMMANDS["animate"].aliases


def test_duplicates_keep_the_first(reg):
    @R.command("zz-first", group="test", summary="first", aliases=["zz-a", "zz-b"], mutates=False)
    def first():
        return R.Result("first")

    @R.command("zz-first", group="test", summary="second", mutates=False)
    def second():
        return R.Result("second")

    @R.command("zz-other", group="test", summary="other", aliases=["zz-a", "zz-c"], mutates=False)
    def other():
        return R.Result("other")

    assert R.COMMANDS["zz-first"].fn is first and R.COMMANDS["zz-first"].summary == "first"
    assert R.ALIASES["zz-a"] == "zz-first" and R.ALIASES["zz-c"] == "zz-other"
    assert R.COMMANDS["zz-other"].aliases == ["zz-c"]
    assert len(R.REGISTRY_WARNINGS) == 2
    assert "command 'zz-first'" in R.REGISTRY_WARNINGS[0] and "kept the first" in R.REGISTRY_WARNINGS[0]
    assert "alias 'zz-a' of zz-other is already used by zz-first" in R.REGISTRY_WARNINGS[1]


def test_synonym_to_a_missing_choice_is_a_warning(reg):
    R.command("zz-syn", group="test", summary="s",
              args=[Arg("m", "choice", "", default="a", choices=["a"], synonyms={"x": "nope"})])(lambda m="a": None)
    assert any("synonym 'x' -> 'nope'" in w for w in R.REGISTRY_WARNINGS)


# ---------------------------------------------------------------- R6 signatures and 'given'

def test_wants_follows_functools_wraps():
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **k):
            return fn(*a, **k)
        return wrapper

    @deco
    def f(scene, obj, session=None, given=frozenset()):
        return None

    def g(scene, obj, **kw):
        session = 1  # a local named session is not a parameter  # noqa: F841
        return None

    c = mk(Arg("obj", "obj", ""))
    c.fn = f
    assert c.wants() == (True, True)
    c2 = mk(Arg("obj", "obj", ""))
    c2.fn = g
    assert c2.wants() == (False, False)
    c3 = mk(Arg("given", "str", "", default=None))          # an arg named 'given' wins
    c3.fn = lambda given=None, session=None: None
    assert c3.wants() == (True, False)


def test_given_counts_typed_args_only():
    c = mk(Arg("obj", "obj", ""), Arg("size", "float", "", default=1.0), Arg("mode", "choice", "", default="a",
           choices=["a", "b"], flag=True), Arg("seed", "int", "", default=0, flag=True))
    sc = scene("rock")
    assert P(c, "", sc)[1] == frozenset()
    assert P(c, "rock", sc)[1] == {"obj"}
    assert P(c, "3 --mode b", sc)[1] == {"size", "mode"}
    assert P(c, "rock auto --seed default", sc)[1] == {"obj"}                # 'auto' is not typing a value


# ---------------------------------------------------------------- R7 synonyms

def test_synonyms_and_tool_schema():
    c = mk(Arg("align", "choice", "", default="center", choices=["center", "left", "right"], flag=True,
               synonyms={"middle": "center", "centre": "center"}))
    for word in ("middle", "MIDDLE", "centre"):
        kw, _, notes = P(c, f"--align {word}")
        assert kw["align"] == "center" and notes == []
    kw, _, notes = P(c, "--align midle")
    assert kw["align"] == "center" and notes == ["read 'midle' as 'center'"]
    assert R.tool_schema(c)["function"]["parameters"]["properties"]["align"]["enum"] == ["center", "left", "right"]


def test_text_align_middle_is_center():
    txt = R.COMMANDS["text"]
    kw, given, notes = P(txt, "HI --align middle")
    assert kw["align"] == "center" and "align" in given and not notes


# ---------------------------------------------------------------- R8 lenient positionals

def test_auto_and_default_give_the_default_object():
    sentinel = _DefFloat(120)
    c = mk(Arg("obj", "obj", ""), Arg("n", "int", "", default=10), Arg("dist", "float", "", default=None),
           Arg("bpm", "float", "", default=sentinel, flag=True),
           Arg("detail", "choice", "", default="normal", choices=["draft", "normal", "high"], flag=True),
           Arg("fmt", "choice", "", default="auto", choices=["auto", "glb"], flag=True),
           Arg("label", "str", "", default=None, flag=True))
    sc = scene("rock", "tree")
    kw, given, notes = P(c, "rock auto default --bpm auto --detail default --fmt auto --label auto", sc)
    assert kw["n"] == 10 and kw["dist"] is None and kw["bpm"] is sentinel
    assert kw["detail"] == "normal" and not notes                         # not the fuzzy 'draft'
    assert kw["fmt"] == "auto" and "fmt" in given                         # a real choice stays typed
    assert kw["label"] is None and "label" not in given                   # str args too (R8a: any optional arg)
    assert "required" not in err(mk(Arg("n", "int", "")), "auto")         # required args: still an error
    assert "n: 'auto' is not a number" in err(mk(Arg("n", "int", "")), "auto")


def test_auto_for_names_files_and_objects():
    c = mk(Arg("shape", "str", ""), Arg("name", "str", "", default=None), Arg("out", "path", "", default=None,
           flag=True), Arg("aim", "obj", "", default="all", flag=True), Arg("words", "text", "", default=None,
           flag=True), Arg("file", "path", "", default=_Shown("file.wav"), flag=True))
    kw, given, _ = P(c, "cube default --out auto --aim auto --words auto --file default", scene("rock"))
    assert kw["name"] is None and kw["out"] is None and kw["aim"] == "all" and kw["file"] is c.args[-1].default
    assert kw["words"] == "auto" and given == {"shape", "words"}          # free text keeps its words
    kw, given, _ = P(c, "cube auto --aim auto", scene("auto", "rock"))    # an object named 'auto' wins
    assert kw["name"] == "auto" and kw["aim"] == "auto"
    assert P(c, "auto", scene("rock"))[0]["shape"] == "auto"              # a required arg takes the word
    kw = P(R.COMMANDS["add"], "cube auto 2", Scene())[0]
    assert kw["name"] is None and kw["size"] == "2"


def test_a_word_naming_a_bool_flag_sets_it():
    sub = R.COMMANDS["subdivide"]
    sc = scene("rock")
    for line in ("rock 2 smooth", "rock smooth 2", "rock smooth"):
        kw, given, _ = P(sub, line, sc)
        assert kw["smooth"] is True and kw["levels"] == (1 if line == "rock smooth" else 2), line
    exp = R.COMMANDS["export"]
    kw, given, _ = P(exp, "rock draco", scene("rock"))
    assert kw["draco"] is True and kw["file"] == "rock"
    dec = R.COMMANDS["decimate"]
    assert P(dec, "rock 0.5 --keep_edges", scene("rock"))[0]["keep-edges"] is True
    mir = R.COMMANDS["mirror"]
    kw = P(mir, "rock x no-merge", scene("rock"))[0]
    assert kw["merge"] is False and kw["axis"] == "x"


def test_a_value_goes_to_the_later_positional_it_fits():
    cut = R.COMMANDS["cut"]
    sc = scene("rock", "tree")
    kw, given, _ = P(cut, "rock 0.5 z", sc)
    assert (kw["axis"], kw["value"], kw["keep"]) == ("z", 0.5, "above")
    kw, _, _ = P(cut, "rock 0.5 z below", sc)
    assert kw["keep"] == "below"
    kw, _, _ = P(cut, "0.5 z", scene("rock"))                            # one object: skipped, then reordered
    assert (kw["obj"], kw["axis"], kw["value"]) == ("rock", "z", 0.5)


def test_choice_flag_words_left_over_go_to_their_flag():
    exp = R.COMMANDS["export"]
    kw, given, _ = P(exp, "rock mixxer glb", scene("rock", "tree"))
    assert kw["target"] == "mixxer" and kw["format"] == "glb" and "format" in given
    grad = R.COMMANDS["gradient"]
    kw, _, _ = P(grad, "rock red blue radial x", scene("rock", "tree"))
    assert kw["mode"] == "radial" and kw["axis"] == "x"


def test_k1_a_choice_flag_word_in_a_choice_slot_goes_to_its_flag():
    """K1 (R8b): 'export ball glb' means --format glb and 'photo cat.png da3' means --model da3 (it said
    'did you mean: ...' before); a word that is a real choice of the positional still goes there."""
    sc = scene("rock", "tree")
    kw, given, notes = P(R.COMMANDS["export"], "rock glb", sc)
    assert (kw["file"], kw["target"], kw["format"]) == ("rock", "blender", "glb") and given == {"file", "format"}
    assert not notes
    kw = P(R.COMMANDS["export"], "rock opencv", sc)[0]
    assert kw["frame"] == "opencv" and kw["target"] == "blender"
    kw, given, _ = P(R.COMMANDS["photo"], "cat.png da3")
    assert (kw["image"], kw["as"], kw["model"]) == ("cat.png", "mesh", "da3") and "as" not in given
    kw = P(R.COMMANDS["photo"], "cat.png high")[0]
    assert kw["detail"] == "high" and kw["as"] == "mesh"
    # a real positional choice still wins, before or after the flag's word
    for line in ("rock web", "rock web glb", "rock glb web"):
        kw = P(R.COMMANDS["export"], line, sc)[0]
        assert kw["target"] == "web" and kw["format"] == ("glb" if "glb" in line else "auto"), line
    kw = P(R.COMMANDS["photo"], "cat.png points moge")[0]
    assert (kw["as"], kw["model"]) == ("points", "moge")
    assert "as: 'zzqx' is not one of mesh, points, splats, all" in err(R.COMMANDS["photo"], "cat.png zzqx")


def test_exact_words_beat_fuzzy_choices():
    c = mk(Arg("obj", "obj", ""), Arg("kind", "choice", "", default="mesh", choices=["mesh", "points"]),
           Arg("pointy", "bool", "", default=False, flag=True))
    kw, given, notes = P(c, "rock pointy", scene("rock", "tree"))           # fuzzy would read 'points'
    assert kw["pointy"] is True and kw["kind"] == "mesh" and not notes


def test_near_miss_object_names_are_not_skipped():
    dec = R.COMMANDS["decimate"]
    kw, given, _ = P(dec, "rok 0.3", scene("rock"))
    assert kw["obj"] == "rok" and kw["amount"] == "0.3"                   # selection then says 'did you mean rock'
    col = R.COMMANDS["color"]
    msg = err(col, "sphre", scene("sphere", cams=["Camera"]))
    assert "no object named 'sphre'. did you mean sphere?" in msg
    kw, given, _ = P(col, "red", scene("bed"))                            # a real colour still skips ('bed' ~ 'red')
    assert kw == {"obj": "bed", "color": "red", "keep-texture": False}
    kw, _, _ = P(col, "cbe red", scene("cube"))                           # bare hex that is a typo: kept as the object
    assert kw["obj"] == "cbe" and kw["color"] == "red"
    assert "did you mean cube?" in err(col, "cbe", scene("cube"))


def test_unknown_object_beats_a_later_missing_arg():
    sc = scene("rock", "tree")
    msg = err(R.COMMANDS["gradient"], "red blue", sc)
    assert msg == ("gradient: which object? 'red' is not one. objects: rock, tree. put one first, or all for every "
                   "object, like: gradient all red blue (or gradient rock red blue)")       # (gradient takes all)
    assert "missing" not in err(R.COMMANDS["color"], "red", sc)
    msg = err(R.COMMANDS["fit"], "rok", sc)
    assert "no object named 'rok'. did you mean rock? objects: rock, tree" in msg
    many = scene(*[f"o{i}" for i in range(14)])
    assert "(+4 more)" in err(R.COMMANDS["fit"], "zz", many)
    assert "the scene is empty" in err(R.COMMANDS["color"], "red", Scene())


def test_object_typed_after_the_values_moves_first():
    sc = scene("rock", "tree")
    assert P(R.COMMANDS["color"], "red tree", sc)[0] == {"obj": "tree", "color": "red", "keep-texture": False}
    kw = P(R.COMMANDS["gradient"], "red blue tree", sc)[0]
    assert (kw["obj"], kw["color1"], kw["color2"]) == ("tree", "red", "blue")
    assert P(R.COMMANDS["fit"], "2 rock", sc)[0]["obj"] == "rock"
    kw = P(R.COMMANDS["rename"], "2 rock", sc)[0]                         # a name slot never moves
    assert kw == {"obj": "2", "name": "rock"}


def test_a_name_from_its_file_is_an_object_word():
    """crate.glb's 'asset' opened as crate: 'scale asset 2' names the object (Scene.get finds crate by it), never a
    value with the only object filled in ('duplicate asset' made a copy called asset)."""
    sc = scene("crate")
    sc.objects["crate"].meta["name_in_file"] = "asset"
    for line, want in (("scale asset 2", {"obj": "asset"}), ("duplicate asset", {"obj": "asset", "name": None}),
                       ("rename asset box", {"obj": "asset", "name": "box"}), ("move asset 1,0,0", {"obj": "asset"}),
                       ("decimate asset 0.5", {"obj": "asset"})):
        name, rest = line.split(" ", 1)
        kw = P(R.COMMANDS[name], rest, sc)[0]
        assert {k: kw[k] for k in want} == want, line
    assert R._object_words(sc) == {"crate", "asset"} and R._object_words(None) == set()
    sc.add(Obj("crate2", "mesh", box(), meta={"name_in_file": "asset"}))   # two from files called asset: neither
    assert R._object_words(sc) == {"crate", "crate2"}


def test_glued_choice_and_value():
    cut = R.COMMANDS["cut"]
    for sc in (scene("rock"), scene("rock", "tree")):
        kw, given, _ = P(cut, "rock z=0.5", sc)
        assert (kw["axis"], kw["value"]) == ("z", 0.5) and {"axis", "value"} <= given
    kw, _, _ = P(cut, "z=0.5", scene("rock"))
    assert (kw["obj"], kw["axis"], kw["value"]) == ("rock", "z", 0.5)


def test_unit_words_typed_apart():
    fit = R.COMMANDS["fit"]
    sc = scene("rock")
    assert P(fit, "rock 2 m", sc)[0]["size"] == 2
    assert P(fit, "rock 50 cm", sc)[0]["size"] == pytest.approx(0.5)
    assert P(fit, "rock 180 centimeters height", sc)[0]["axis"] == "height"
    txt = R.COMMANDS["text"]
    kw = P(txt, "HELLO --size 50 cm")[0]
    assert kw["words"] == "HELLO" and kw["size"] == pytest.approx(0.5)
    arr = R.COMMANDS["array"]
    assert "offset" in err(arr, "rock 3 m", sc)                           # never 3 million copies
    cut = R.COMMANDS["cut"]
    kw = P(cut, "rock --value 0.5 x", scene("rock", "tree"))[0]           # a lone x is the axis, not 'times'
    assert kw["axis"] == "x" and kw["value"] == 0.5


def test_name_then_value_words():
    st = R.COMMANDS["settings"]
    kw, given, _ = P(st, "fps 30 res 1080p")
    assert kw["fps"] == 30 and kw["res"] == "1080p" and given == {"fps", "res"}
    assert P(R.COMMANDS["fit"], "rock size 2", scene("rock"))[0]["size"] == 2


def test_successful_parses_are_unchanged():
    """Lines that parsed before the lenient rules give exactly the same kwargs."""
    sc = scene("rock", "tree")
    cases = [("decimate", "rock 0.3", {"obj": "rock", "amount": "0.3", "mode": "collapse", "keep-edges": False}),
             ("move", "rock 0,0,1", {"obj": "rock", "offset": "0,0,1", "to": None}),
             ("center", "rock xy", {"obj": "rock", "axes": "xy"}),
             ("fit", "rock 2 height", {"obj": "rock", "size": 2.0, "axis": "height"}),
             ("normals", "rock flip", {"obj": "rock", "mode": "flip"}),
             ("export", "rock mixxer", {"file": "rock", "target": "mixxer", "format": "auto", "obj": "all",
                                        "frame": "auto", "draco": False})]
    for name, line, want in cases:                  # (args added to a command later are not compared)
        kw = P(R.COMMANDS[name], line, sc)[0]
        assert {k: kw[k] for k in want} == want, name


# ---------------------------------------------------------------- R12 cheat sheet

def test_no_dict_literal_repeats_a_key():
    """Python keeps only the last of a key typed twice in a dict literal, silently: two branches merged into one table
    (OPTION_SYNONYMS, OPTION_READS, OPTION_HINTS, VERB_HINTS ...) could each add the same key. Every dict literal in
    the package, read with ast."""
    import ast
    import pathlib
    root = pathlib.Path(R.__file__).parent
    twice = []
    for f in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(f.read_text(), str(f))):
            if not isinstance(node, ast.Dict):
                continue
            seen = set()
            for k in node.keys:
                if k is None:                                   # (**other)
                    continue
                try:
                    key = ast.literal_eval(k)
                except ValueError:
                    key = ast.dump(k)
                if key in seen:
                    twice.append(f"{f.relative_to(root)}:{k.lineno} {key!r}")
                seen.add(key)
    assert not twice, twice


def test_cheat_sheet_lines():
    sheet = R.cheat_sheet()
    lines = sheet.splitlines()
    assert all(len(ln) <= 100 for ln in lines)
    assert len(sheet) <= 72 * len(R.COMMANDS) + 300                     # was 6,843 characters for 71 commands
    body = {ln.split()[0]: ln for ln in lines if ln.startswith(" ") and not ln.startswith(" ..")}
    setup = " ".join(ln for ln in lines if ln.startswith("[help]") or (ln.startswith(" ") and "," in ln[:30]))
    for c in R.ordered_commands():
        if c.group == "help":
            assert c.name in setup
            continue
        ln = body[c.name]
        assert ln.startswith(f" {c.name}")
        assert (" .." in ln) == (any(a.flag and not a.hidden for a in c.args) or ln.count("<") + ln.count("[") <
                                 len([a for a in c.args if not a.flag]))
        assert " - " in ln
        summary = ln.split(" - ", 1)[1]
        assert c.summary.startswith(summary)                              # cut only at word ends
        assert summary == c.summary or c.summary[len(summary)] in " :,"
    assert body["fit"].startswith(" fit <obj> <size> [longest|height|width|depth|x|y|z] - ")
    assert body["decimate"].startswith(" decimate <obj> <amount> .. - ")
    assert body["clean"] == " clean <obj> .. - remove bad faces; --bits: floating bits, --slab: a base slab"
    assert body["cut"] == " cut <obj> <x|y|z|bottom|top> <value> [above|below|both] .. - plane cut: cut rock z 0.5 keeps above"
    assert body["size"] == " size <obj> <dims> - set its size in metres: size rail 2.5,0.1,0.1"
    assert body["move"] == " move <obj> [offset] .. - move by x,y,z; --to x,y,z (centre); --onto obj --side front"


def test_help_group_line_wraps_instead_of_dropping(reg):
    for i in range(12):
        R.command(f"zz-setup-{i}", group="help", summary="s", mutates=False, needs_scene=False,
                  args=[Arg("thing", "str", "", default=None)])(lambda thing=None: None)
    lines = R.cheat_sheet().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("[help]"))
    text = " ".join(lines[start:-1])
    assert all(f"zz-setup-{i} [thing]" in text for i in range(12)) and all(len(ln) <= 100 for ln in lines)


def test_sheet_line_never_cuts_a_word():
    c = Command(name="longcmd", group="x", summary="a fairly long summary that has to be cut somewhere: x y z",
                args=[Arg("obj", "obj", ""), Arg("first", "choice", "", default="aaaaaaaaaaaa",
                      choices=["aaaaaaaaaaaa", "bbbbbbbbbbbbbbb", "cccccccccccc"]),
                      Arg("second", "str", "", default=None)], fn=lambda: None)
    for width in (100, 80, 60, 50):
        ln = R.sheet_line(c, width)
        assert len(ln) <= width or ln.endswith(" - a"), (width, ln)
        head, _, summ = ln.partition(" - ")
        assert all(t.startswith(("<", "[")) or t in ("longcmd", "..") for t in head.split())
        assert c.summary.startswith(summ)


# ---------------------------------------------------------------- never an internal error

def test_bad_colours_are_clean_errors():
    for bad in ("0,5", "1,2", "1,2,3,4,5", "nan,0,0", "1,inf,0", "1e999,0,0", "-1,0,0", "256,0,0", "#12", "blurple",
                "", "red,green,blue", "1,,2"):
        with pytest.raises(C3DError) as e:
            R.convert(Arg("color", "color", ""), bad, None)
        assert str(e.value) == (f"bad color '{bad}'. use a name like red or gold, hex like #ff0044, or r,g,b like "
                                f"255,0,68")
    for good in ("255,0,68", "1,0,0.5", "255,0,68,128", "rgb(255, 0, 68)", "#ff0044", "darkblue", "Dark-Blue"):
        assert R.convert(Arg("color", "color", ""), good, None) == good


def test_random_lines_only_raise_c3derror():
    """Small models type anything: the parser answers with a C3DError, never a traceback."""
    import random
    words = ["rock", "rok", "pts", "Camera", "all", "auto", "default", "x", "-z", "z=0.5", "x=", "=", "--", "2",
             "0.5", "-1", "nan", "inf", "1e999", "50%", "5cm", "m", "deg", "x2", "20,000", "0,5", "1,2,3", "(1,2,3)",
             "red", "#ff0044", "bed", "yes", "no", "smooth", "no-merge", "draco", "glb", "mixxer", "high", "--size",
             "--size=", "--to", "--mode", "--no-x", "--transparent", "size=2", "mode=", "--fps", "30fps", "50k",
             "1.5m", "1080p", "name", "fps", "value", "--name", "--color", "é", "°"]
    sc = scene("rock")
    sc.add(Obj("Camera", "camera", Camera()))
    rng = random.Random(3)
    cmds = list(R.COMMANDS.values())
    for _ in range(4000):
        c = rng.choice(cmds)
        toks = [rng.choice(words) for _ in range(rng.randint(0, 6))]
        for s in (sc, scene("a", "b"), Scene()):
            try:
                parse_ex(c, toks, s if c.needs_scene else None)
            except C3DError:
                pass


# ---------------------------------------------------------------- review fixes (independent review)

def test_option_words_in_a_one_object_scene():
    """'subdivide smooth' with one object said "no object named 'smooth'": the object is filled in and the
    word sets its option."""
    sc = scene("rock")
    kw, given, _ = P(R.COMMANDS["subdivide"], "smooth", sc)
    assert kw["obj"] == "rock" and kw["smooth"] is True and given == {"smooth"}
    assert P(R.COMMANDS["merge"], "seams", sc)[0]["seams"] is True
    assert P(R.COMMANDS["mirror"], "no-copy", sc)[0]["no-copy"] is True
    kw = P(R.COMMANDS["decimate"], "keep-edges 0.5", sc)[0]
    assert kw["keep-edges"] is True and kw["amount"] == "0.5" and kw["obj"] == "rock"
    kw = P(R.COMMANDS["gradient"], "radial red blue", sc)[0]                # an exact choice of a choice option
    assert (kw["obj"], kw["mode"], kw["color1"], kw["color2"]) == ("rock", "radial", "red", "blue")
    kw = P(R.COMMANDS["fit"], "size 2", sc)[0]                              # an option name and its value
    assert kw["obj"] == "rock" and kw["size"] == 2
    kw = P(R.COMMANDS["texture"], "front poster.png", sc)[0]               # the word never lands in a text slot
    assert (kw["obj"], kw["project"], kw["image"]) == ("rock", "front", "poster.png")
    assert P(R.COMMANDS["subdivide"], "smoth", scene("rock", "tree"))[0]["obj"] == "smoth"   # (selection says it)


def test_a_bool_word_takes_a_following_true_false_word():
    sub = R.COMMANDS["subdivide"]
    for line, want in [("rock smooth yes", True), ("rock smooth no", False), ("rock 2 smooth off", False),
                       ("smooth on", True)]:
        kw = P(sub, line, scene("rock"))[0]
        assert kw["smooth"] is want and kw["levels"] == (2 if " 2 " in line else 1), line
    mir = R.COMMANDS["mirror"]
    assert P(mir, "rock x no-merge yes", scene("rock"))[0]["merge"] is False
    assert P(mir, "rock x no-merge no", scene("rock"))[0]["merge"] is True
    lights_like = mk(Arg("obj", "obj", ""), Arg("cap", "bool", "", default=False, flag=True),
                     Arg("mode", "choice", "", default="on", choices=["on", "off"]))
    kw = P(lights_like, "rock cap off", scene("rock", "tree"))[0]           # 'off' is the next positional's value
    assert kw["cap"] is True and kw["mode"] == "off"


def test_value_texts_after_an_object_lose_option_words_at_their_ends():
    dec = R.COMMANDS["decimate"]
    sc = scene("rock", "tree")
    kw, given, _ = P(dec, "rock 0.5 keep-edges", sc)
    assert kw["amount"] == "0.5" and kw["keep-edges"] is True and given == {"obj", "amount", "keep-edges"}
    assert P(dec, "rock keep-edges 30%", sc)[0]["amount"] == "30%"
    assert "missing <amount>" in err(dec, "rock keep-edges", sc)
    kw = P(R.COMMANDS["crop"], "rock box 0,0,0 1,1,1 invert", sc)[0]
    assert kw["values"] == "0,0,0 1,1,1" and kw["invert"] is True
    kw = P(R.COMMANDS["ask"], "make it look dry", None)[0]                  # prose keeps its words
    assert kw["words"] == "make it look dry" and kw["dry"] is False


@pytest.mark.parametrize("cmd,line,want", [
    ("turntable", "12 frames", {"frames": 12, "file": None}),
    ("render", "512 size", {"size": 512, "file": None}),
    ("settings", "30 fps", {"fps": 30}),
    ("settings", "30fps", {"fps": 30}),
    ("settings", "--res 1920 1080", {"res": "1920x1080"}),
    ("settings", "--res 1280 x 720", {"res": "1280x720"}),
    ("settings", "--res 1280 by 720 --fps 25", {"res": "1280x720", "fps": 25}),
])
def test_second_reading_of_a_failed_line(cmd, line, want):
    kw, given, _ = P(R.COMMANDS[cmd], line, scene("rock"))
    for k, v in want.items():
        assert kw[k] == v, (line, kw)
    assert {k for k, v in want.items() if v is not None} <= given


def test_second_reading_never_changes_a_line_that_parses():
    rot = R.COMMANDS["rotate"]
    kw = P(rot, "rock 90 degrees", scene("rock", "tree"))[0]                # (degrees is an arg name too)
    assert kw["axis"] == "90 degrees" and kw["degrees"] is None            # rotate reads its own words
    msg = err(R.COMMANDS["export"], "rock blob", scene("rock", "tree"))     # still the target error
    assert "is not one of blender, mixxer, web" in msg
    assert "unexpected '25 fps 2'" in err(R.COMMANDS["settings"], "25 fps 2", None)   # both fail: the first error
    kw = P(R.COMMANDS["gradient"], "rock green yellow", scene("rock", "tree"))[0]      # never 'greenyellow'
    assert (kw["color1"], kw["color2"]) == ("green", "yellow")


def test_commands_that_need_points_say_so():
    msg = err(R.COMMANDS["downsample"], "0.05", scene("rock"))
    assert msg.startswith("downsample works on points/splats and the scene has none: rock (mesh)")
    assert "usage: downsample <obj> <amount>" in msg


def test_object_first_hint_uses_the_object_the_line_names():
    sc = scene("rock", "tree", cams=["Camera"])
    msg = err(R.COMMANDS["gradient"], "red blue tre", sc)
    assert msg.endswith("put it first, like: gradient tree red blue")
    msg = err(R.COMMANDS["subdivide"], "4 Camera --smooth", sc)            # a camera cannot be subdivided
    assert msg.endswith("like: subdivide all 4 --smooth (or subdivide rock 4 --smooth)")
    assert P(R.COMMANDS["smooth"], "0 all", sc)[0]["obj"] == "all"          # 'all' typed after the value
    kw = P(R.COMMANDS["cut"], "50% x tree", sc)[0]                         # a value for any later positional
    assert (kw["obj"], kw["axis"], kw["value"]) == ("tree", "x", 0.5)


def test_usage_labels_typed_back_are_the_default():
    cam = R.COMMANDS["camera"]
    kw, given, _ = P(cam, "--at x,y,z --aim obj", scene("rock"))
    assert kw["at"] is cam.args[1].default and "at" not in given
    noise = R.COMMANDS["noise"]
    kw, given, _ = P(noise, "rock 0.1 --scale N", scene("rock"))
    assert kw["scale"] is None and given == {"obj", "strength"}
    assert "n: 'N' is not a number" in err(mk(Arg("n", "int", "")), "N")  # a required arg: still an error


def test_help_leaves_placeholder_defaults_out():
    h = R.COMMANDS["camera"].help()
    assert "(default x,y,z)" not in h and "(default obj)" not in h and "lens: " in h and "(default 35)" in h
    assert "(default file.wav)" not in R.COMMANDS["cammove"].help()
    assert "(default scene)" in R.COMMANDS["light"].help()                 # a real default stays
    props = R.tool_schema(R.COMMANDS["camera"])["function"]["parameters"]["properties"]
    assert not props["at"]["description"].endswith(")") and props["lens"]["description"].endswith("(default 35)")
    # (--aim takes a point too, typed apart or not: review B10)
    assert R.COMMANDS["camera"].usage() == "camera [name] [--at x,y,z] [--aim obj|x,y,z] [--lens 35] [--keep-active]"


def test_apostrophes_inside_words_are_letters():
    """'text LET'S GO' failed with 'No closing quotation' and cut a do-script short; it's 5 o'clock lost its
    apostrophes."""
    assert R.split_line("text LET'S GO") == ["text", "LET'S", "GO"]
    assert R.split_line("text it's 5 o'clock") == ["text", "it's", "5", "o'clock"]
    assert R.split_line("text 'HELLO WORLD' --name x") == ["text", "HELLO WORLD", "--name", "x"]
    assert R.split_line('text "LET\'S GO"') == ["text", "LET'S GO"]
    assert R.split_line("text don\\'t") == ["text", "don't"]
    assert R.split_script("text LET'S GO; fit lets 2") == ["text LET'S GO", "fit lets 2"]
    assert R.split_script("text 'a;b'; add cube # x\n# note\nc3d fit cube 2") == ["text 'a;b'", "add cube # x",
                                                                                   "fit cube 2"]
    with pytest.raises(C3DError, match="Check your quotes"):
        R.split_line('text "open')


def test_a_choice_typed_after_its_neighbour_goes_first():
    kw = P(R.COMMANDS["light"], "key spot", scene("rock"))[0]
    assert (kw["kind"], kw["name"]) == ("spot", "key")
    kw, given, _ = P(R.COMMANDS["export"], "rock glb mixxer", scene("rock", "tree"))
    assert (kw["file"], kw["target"], kw["format"]) == ("rock", "mixxer", "glb") and "format" in given
    kw = P(R.COMMANDS["export"], "a glb", scene("a", "b"))[0]               # K1: the format word goes to --format
    assert (kw["file"], kw["format"]) == ("a", "glb")


def test_script_lines_copied_with_their_prompt():
    assert R.split_script("./c3d add cube; $ c3d fit cube 2\n c3d  list ;c3d ") == ["add cube", "fit cube 2", "list", "c3d"]


# ---------------------------------------------------------------- phase 3 fixes (fix-core)

def test_k7_rest_takes_the_words_after_it_as_typed(reg):
    """K7: a 'rest' arg (wrappers like recipe) takes every token after the positionals before it, exactly as typed:
    --flags and key=value stay its words, a quoted value stays one token (split_line gives the tokens back)."""
    seen = {}

    @R.command("zz-wrap", group="test", summary="a wrapper", mutates=False,
               args=[Arg("name", "str", "what to run"), Arg("dry", "bool", "only show", default=False, flag=True),
                     Arg("values", "rest", "its values, as typed", default=None)])
    def zz_wrap(name, values=None, dry=False):
        seen.update(name=name, values=values, dry=dry)

    c = R.COMMANDS["zz-wrap"]
    for line, toks in [("logo DROP --style neon", ["DROP", "--style", "neon"]),
                       ("logo 'HELLO WORLD' style=neon --name x", ["HELLO WORLD", "style=neon", "--name", "x"]),
                       ("logo LET'S --dry GO", ["LET'S", "--dry", "GO"]),
                       ("logo dark blue 36 frames", ["dark", "blue", "36", "frames"])]:
        kw, given, notes = parse_ex(c, R.split_line(line), None)
        assert kw["name"] == "logo" and R.split_line(kw["values"]) == toks and kw["dry"] is False, line
        assert given == {"name", "values"} and not notes
    for line in ("--dry logo a --b", "logo --dry a --b", "logo --dry yes a --b"):   # its own flag, before the rest
        kw, given, _ = parse_ex(c, R.split_line(line), None)
        assert kw["dry"] is True and R.split_line(kw["values"]) == ["a", "--b"], line
    kw, given, _ = parse_ex(c, ["logo"], None)
    assert kw["values"] is None and given == {"name"}
    assert R.convert(c.args[-1], ["a b", "c"], None) == "'a b' c"
    assert R.tool_schema(c)["function"]["parameters"]["properties"]["values"]["type"] == "string"
    assert c.usage() == "zz-wrap <name> [--dry] [values]" and c.args[-1].type_hint() == "words"
    R.command("zz-bad", group="test", summary="s", args=[Arg("v", "rest", "", default=None),
                                                         Arg("n", "int", "", default=1)])(lambda v=None, n=1: None)
    assert any("zz-bad v: a 'rest' arg must be the last positional" in w for w in R.REGISTRY_WARNINGS)


def test_k8_a_bare_word_a_flag_accepts_goes_to_it():
    st = R.COMMANDS["settings"]
    for line, want in [("1080p", {"res": "1080p"}), ("4k", {"res": "4k"}), ("30fps", {"fps": 30}),
                       ("30 fps", {"fps": 30}), ("4k 60fps", {"res": "4k", "fps": 60}),
                       ("1920 x 1080", {"res": "1920x1080"}), ("square --fps 25", {"res": "square", "fps": 25}),
                       ("16:9", {"res": "16:9"})]:
        kw, given, _ = P(st, line)
        assert {k: kw[k] for k in want} == want and set(want) == given, line
    assert "unexpected '30'" in err(st, "30")                             # a bare number says nothing
    c = mk(Arg("size", "float", "", default=1.0, flag=True, accepts=lambda t: t.endswith("m")),
           Arg("odd", "str", "", default=None, flag=True, accepts=lambda t: 1 / 0))   # a broken test is a 'no'
    assert P(c, "3m")[0]["size"] == 3.0


def test_f2_verbs_models_guess_run_or_say_the_line(reg):
    notes = []
    assert R.find_command("turn", ["rock", "z", "90"], notes).name == "rotate" and notes == ["read 'turn' as 'rotate'"]
    for word, cmd in [("copy", "duplicate"), ("clone", "duplicate"), ("reduce", "decimate"), ("erase", "delete"),
                      ("enlarge", "scale"), ("grow", "scale")]:
        assert R.find_command(word, [], []).name == cmd
    with pytest.raises(C3DError, match="did you mean: rotate"):            # not inside a session: no silent run
        R.find_command("turn")
    for line, want in [("shrink rock 0.5", "use: scale rock 0.5 "), ("shrink rock 2", "use: scale rock 0.5 "),
                       ("lift rock 1", "use: move rock 0,0,1 "), ("raise rock 50cm", "use: move rock 0,0,0.5 "),
                       ("lower rock 0.5", "use: move rock 0,0,-0.5 "), ("place rock 0,0,1", "move rock --to x,y,z"),
                       ("flip rock", "normals rock flip"), ("repair rock", "recipe fix rock"),
                       ("make a cube", "use: add cube ")]:
        word, *rest = line.split()
        with pytest.raises(C3DError) as e:
            R.find_command(word, rest, [])
        assert str(e.value).startswith(f"unknown command '{word}'. ") and want in str(e.value), line
    assert R.find_command("size", ["rock", "2"], []).name == "size"          # a command now: each side in metres
    assert R.lookup("dimensions").name == "size" and "size" not in R.VERB_HINTS
    for word in list(R.VERB_SYNONYMS) + list(R.VERB_HINTS):              # never a real command or alias
        assert R.lookup(word) is None, word
    with pytest.raises(C3DError, match="unknown command 'turntablez'. did you mean: turntable"):
        R.find_command("turntablez", [], [])


def test_f3_colour_names_typed_as_two_or_three_words():
    sc = scene("rock", "tree")
    for cmd, line, want in [("color", "rock dark grey", {"color": "darkgrey"}),
                            ("color", "rock hot pink", {"color": "hotpink"}),
                            ("color", "rock lime green", {"color": "limegreen"}),
                            ("world", "dark blue", {"color": "darkblue"}),
                            ("world", "light sea green --strength 2", {"color": "lightseagreen", "strength": 2}),
                            ("material", "rock glass light blue", {"preset": "glass", "color": "lightblue"}),
                            ("material", "rock light blue glass", {"preset": "glass", "color": "lightblue"}),
                            ("gradient", "rock dark blue light blue", {"color1": "darkblue", "color2": "lightblue"}),
                            ("text", "HI --color dark blue", {"color": "darkblue", "words": "HI"}),
                            ("color", "rock color=sky blue", {"color": "skyblue"})]:
        kw = P(R.COMMANDS[cmd], line, sc if R.COMMANDS[cmd].needs_scene else None)[0]
        assert {k: kw[k] for k in want} == want, line
    assert "bad color 'dark'" in err(R.COMMANDS["color"], "rock dark", sc)      # one word alone: the colour error
    kw = parse_ex(R.COMMANDS["color"], R.split_line("rock 'dark grey'"), sc)[0]   # one quoted token reads too
    assert kw["color"] == "dark grey" and R._color_word("dark grey")


def test_f4_pronouns_and_articles_in_the_object_slot():
    one, two = scene("rock"), scene("rock", "tree")
    for cmd, line, sc, want in [("color", "it red", one, {"obj": "rock", "color": "red"}),
                                ("color", "this red", one, {"obj": "rock", "color": "red"}),
                                ("decimate", "it 50%", one, {"obj": "rock", "amount": "50%"}),
                                ("delete", "the rock", two, {"obj": "rock"}),
                                ("delete", "it", one, {"obj": "rock"}),
                                ("join", "the rock the tree", two, {"names": "rock tree"}),
                                ("color", "the rock red", two, {"obj": "rock", "color": "red"}),
                                ("color", "my tree red", two, {"obj": "tree", "color": "red"}),
                                ("add", "a cube", Scene(), {"shape": "cube"}),
                                ("add", "an ico", Scene(), {"shape": "ico"}),
                                ("light", "a spot", one, {"kind": "spot"}),
                                ("add", "cube a", Scene(), {"shape": "cube", "name": "a"}),     # a last word stays
                                ("add", "cube a 1", Scene(), {"shape": "cube", "name": "a", "size": "1"}),  # a name
                                ("import", "the rock.glb", Scene(), {"file": "rock.glb"}),
                                ("rename", "rock the boulder", one, {"obj": "rock", "name": "boulder"}),
                                ("color", "it red", scene("it", "tree"), {"obj": "it"}),        # a real 'it' wins
                                ("text", "A BIG DEAL", None, {"words": "A BIG DEAL"})]:         # text keeps them
        kw, given, _ = P(R.COMMANDS[cmd], line, sc)
        assert {k: kw[k] for k in want} == want, line
    kw, given, _ = P(R.COMMANDS["color"], "it red", one)
    assert given == {"color"}                                             # filled in, as when left out
    msg = err(R.COMMANDS["color"], "it red", two)
    assert msg == "color: 'it' is not an object name. say which object: rock, tree. like: color rock red"
    assert "say which object: rock, tree. like: delete rock" in err(R.COMMANDS["delete"], "it", two)
    assert "the scene is empty" in err(R.COMMANDS["color"], "it red", Scene())


def test_f5_unknown_options_and_values_in_the_wrong_slot():
    sc = scene("rock")
    assert "unknown option --res. did you mean --size?" in err(R.COMMANDS["render"], "--res 1080x1080", sc)
    assert "unknown option --width. did you mean --size?" in err(R.COMMANDS["photo"], "cat.png --size 3 --width")
    kw, _g, notes = P(R.COMMANDS["settings"], "--resolution 1080p")     # (OPTION_READS: read outright, said)
    assert kw["res"] == "1080p" and notes == ["read --resolution as --res"]
    kw, _g, notes = P(R.COMMANDS["settings"], "--framerate 30")
    assert kw["fps"] == 30 and notes == ["read --framerate as --fps"]
    assert "unknown option --sise. did you mean --size?" in err(R.COMMANDS["render"], "--sise 64", sc)   # typos too
    msg = err(R.COMMANDS["cammove"], "slingshot --bpm 128 --bars 30s", sc)
    assert msg.startswith("bars: '30s' is a length in seconds. use --seconds 30 (usage: cammove <preset>")
    assert "use --seconds 135" in err(R.COMMANDS["cammove"], "slingshot --bars 2:15", sc)
    assert "is not a number. use a whole number" in err(R.COMMANDS["cammove"], "slingshot --bars lots", sc)
    # (a ready test for a size flag's accepts: 'photo cat.png 3m' -> --size 3m once photo's --size uses it)
    assert all(R.length_word(t) for t in ("3m", "50cm", "2metres", "1.5km", "2 m"))
    assert not any(R.length_word(t) for t in ("3", "3x", "30%", "m", "10s", "big"))
    c = mk(Arg("image", "path", ""), Arg("as", "choice", "", default="mesh", choices=["mesh", "points"]),
           Arg("size", "float", "", default=2.0, flag=True, accepts=R.length_word))
    kw = P(c, "cat.png 3m")[0]
    assert (kw["as"], kw["size"]) == ("mesh", 3.0)


def test_slab_words_as_options_point_at_clean_slab():
    """bench R5 (slab-robot): '--base' got 'did you mean --bits?' (a near spelling); the words a model uses for a base
    slab point at --slab. The bare words and 'base' for cut's axis read as they should."""
    sc = scene("robot")
    for word in ("base", "platform", "pedestal", "plinth", "floor"):
        assert f"unknown option --{word}. did you mean --slab?" in err(R.COMMANDS["clean"], f"robot --{word}", sc)
    assert P(R.COMMANDS["clean"], "robot slab", sc)[0]["slab"] is True
    kw, given, _ = P(R.COMMANDS["cut"], "robot base 3cm", sc)
    assert (kw["axis"], kw["value"], kw["keep"]) == ("bottom", 0.03, "above") and "keep" not in given
    kw, given, _ = P(R.COMMANDS["cut"], "robot 0.1 top below force", sc)
    assert (kw["axis"], kw["value"], kw["keep"], kw["force"]) == ("top", 0.1, "below", True) and "keep" in given
    # bottom or top where the side to keep goes is that side ('bottom' was read as a near word, keep 'both': a
    # second object at world z 0.5; then an error whose hint, 'cut robot bottom 0.5', kept the part above)
    kw, given, _ = P(R.COMMANDS["cut"], "robot z 0.5 bottom", sc)
    assert (kw["axis"], kw["value"], kw["keep"]) == ("z", 0.5, "below") and "keep" in given
    kw, _, _ = P(R.COMMANDS["cut"], "robot bottom 0.03 top", sc)
    assert (kw["axis"], kw["keep"]) == ("bottom", "above")
    kw, _, _ = P(R.COMMANDS["cut"], "robot 0.03 bottom", sc)                   # (the first one is the axis)
    assert (kw["axis"], kw["value"], kw["keep"]) == ("bottom", 0.03, "above")
    # another arg's own word is never read as a near word of this one, and the error gives a line to type; a near
    # word of its own still reads
    assert err(R.COMMANDS["cut"], "robot bottom 0.5 x --cap", sc).endswith(
        "keep: 'x' is not one of above, below, both ('x' is a word for axis, given as bottom). like: cut robot "
        "bottom 0.5 above --cap")
    kw, _, notes = P(R.COMMANDS["cut"], "robot z 0.5 abov", sc)
    assert kw["keep"] == "above" and notes == ["read 'abov' as 'above'"]


def test_a_percent_reaches_the_command_as_a_percent():
    """'cut robot bottom 10%' is a tenth of its height, not 10 cm: a float typed as a percent arrives as a Percent,
    the same number (0.1) to every other use."""
    sc = scene("robot")
    for line in ("robot bottom 10%", "robot bottom 10 percent", "robot bottom --value 10pct"):
        v = P(R.COMMANDS["cut"], line, sc)[0]["value"]
        assert isinstance(v, R.Percent) and v == pytest.approx(0.1) and isinstance(v, float), line
    for line in ("robot bottom 0.1", "robot bottom 10cm"):
        v = P(R.COMMANDS["cut"], line, sc)[0]["value"]
        assert not isinstance(v, R.Percent) and v == pytest.approx(0.1), line
    v = P(mk(Arg("amount", "float", "")), "30%")[0]["amount"]
    assert v == pytest.approx(0.3) and v * 2 == pytest.approx(0.6) and f"{v:g}" == "0.3"


# ---------------------------------------------------------------- the sweep (phase 3 recheck findings)

def test_single_x_reads_one_number_as_a_step_along_x():
    """K18: Arg(single='x') turns one number into v,0,0 with a note; three numbers stay as typed."""
    c = mk(Arg("obj", "obj", "o"), Arg("count", "int", "n"), Arg("offset", "vec3", "step", default=None, single="x"))
    kw, _g, notes = P(c, "post 5 2", scene("post"))
    assert kw["offset"] == (2.0, 0.0, 0.0) and notes == ["read '2' as 2,0,0: a step along x"]
    kw, _g, notes = P(c, "post 5 2,2,2", scene("post"))
    assert kw["offset"] == (2.0, 2.0, 2.0) and notes == []
    kw, _g, _n = P(mk(Arg("v", "vec3", "v", default=None)), "--v 2")
    assert kw["v"] == (2.0, 2.0, 2.0)                       # 'repeat' stays the default


def test_an_unknown_single_value_is_a_registry_warning(reg):
    R.command("t_single", group="test", summary="s", args=[Arg("v", "vec3", "v", default=None, single="y")])(
        lambda scene, v=None: None)
    assert any("single='y'" in w for w in R.REGISTRY_WARNINGS)


@pytest.mark.parametrize("line,want", [
    ("export rock to mixxer", {"file": "rock", "target": "mixxer"}),
    ("export rock for mixxer", {"file": "rock", "target": "mixxer"}),
    ("export rock for web", {"file": "rock", "target": "web"}),
    ("export rock to blender", {"file": "rock", "target": "blender"}),
    ("export rock as glb", {"file": "rock", "format": "glb"}),
    ("export rock as obj", {"file": "rock", "format": "obj"}),
    ("export the rock for mixxer", {"file": "rock", "target": "mixxer"}),
    ("export it for mixxer", {"file": "it", "target": "mixxer"}),
    ("export rock rock_mixxer mixxer", {"obj": "rock", "file": "rock_mixxer", "target": "mixxer"}),
])
def test_connector_words_and_the_object_before_a_file_name(line, want):
    """K9/K10: a connector word before a plain value is dropped by the second reading; with more positional words
    than slots a first word naming an object goes to --obj."""
    toks = line.split()
    kw, _g, _n = parse_ex(R.lookup(toks[0]), toks[1:], scene("rock", "box"))
    assert {k: kw[k] for k in want} == want


def test_connectors_only_before_plain_values():
    sc = scene("rock")
    assert parse_ex(R.lookup("gradient"), "rock from orange to yellow".split(), sc)[0]["color2"] == "yellow"
    assert parse_ex(R.lookup("gradient"), "rock from dark blue to light blue".split(), sc)[0]["color1"] == "darkblue"
    assert parse_ex(R.lookup("color"), "rock to red".split(), sc)[0]["color"] == "red"
    with pytest.raises(C3DError):                        # 'to 2' is no plain value: fit's size is not 'to'
        parse_ex(R.lookup("fit"), "rock to 2".split(), sc)
    kw = parse_ex(R.lookup("move"), "rock to 0,0,1".split(), sc)[0]          # move reads its own 'to'
    assert kw["offset"] == "to 0,0,1"


def test_a_wrong_object_name_before_a_word_that_fits_is_no_look():
    """'material text gold' (one object, bass_drop): 'text' only loosely fits the look slot while 'gold' fits it
    exactly, so 'text' is a wrong object name (the command says which object to use)."""
    sc = scene("bass_drop")
    for line, look, colour in (("text gold", "gold", None), ("logo neon pink", "neon", "pink")):
        kw = parse_ex(R.lookup("material"), line.split(), sc)[0]
        assert kw["obj"] == line.split()[0] and kw["preset"] == look and kw.get("color") == colour
    kw = parse_ex(R.lookup("material"), "glosy red".split(), sc)[0]     # a misspelt look still is the look
    assert kw["obj"] == "bass_drop" and kw["preset"] == "glossy"


def test_a_second_word_naming_the_same_choice_is_absorbed():
    sc = scene("rock")
    for line, want in (("cat.png point cloud", "points"), ("cat.png gaussian splats", "splats")):
        assert parse_ex(R.lookup("photo"), line.split(), sc)[0]["as"] == want
    with pytest.raises(C3DError):                        # two different kinds still say so
        parse_ex(R.lookup("photo"), "cat.png points splats".split(), sc)


def test_modifiers_qualify_a_choice_in_either_order():
    sc = scene("ball")
    for line in ("ball shiny chrome", "ball chrome shiny"):
        kw, _g, notes = parse_ex(R.lookup("material"), line.split(), sc)
        assert kw["preset"] == "chrome" and kw.get("color") is None and notes and "as chrome" in notes[0]
    kw = parse_ex(R.lookup("material"), "ball shiny red".split(), sc)[0]
    assert kw["preset"] == "glossy" and kw["color"] == "red"
    assert parse_ex(R.lookup("material"), "ball shiny".split(), sc)[0]["preset"] == "glossy"


def test_free_text_keeps_its_tokens():
    kw = parse_ex(R.lookup("text"), ["BASS DROP", "gold"], Scene())[0]
    assert kw["words"] == "BASS DROP gold" and kw["words"].parts == ("BASS DROP", "gold")
    assert isinstance(kw["words"], str) and type(str(kw["words"])) is str


def test_option_hints_and_thickness():
    kw, _g, notes = P(R.lookup("text"), "Chimera --thickness 20cm", Scene())
    assert kw["depth"] == pytest.approx(0.2) and notes == ["read --thickness as --depth"]
    assert "put | where a new line starts" in err(R.lookup("text"), "NIGHT SHIFT --lines 2", Scene())


@pytest.mark.parametrize("word,key", [("3:30", "end"), ("2:15", "end"), ("30s", "end"), ("16:9", "res"),
                                      ("9:16", "res"), ("4:3", "res"), ("2.35:1", "res"), ("1080p", "res")])
def test_settings_reads_a_song_length_apart_from_an_aspect_ratio(word, key):
    """K8 side effect: 'settings 3:30' was read as a 1:10 aspect ratio (1080x10800)."""
    kw, given, _n = parse_ex(R.lookup("settings"), [word], Scene())
    assert given == frozenset({key}) and kw[key] == word


def test_a_value_where_the_object_goes_offers_all():
    sc = scene("rock", "statue")
    msg = err(R.lookup("decimate"), "10%", sc)
    assert "like: decimate all 10% (or decimate rock 10%)" in msg
    assert "like: scale all 75%" in err(R.lookup("scale"), "75%", sc)
    assert "put it first, like: array rock" in err(R.lookup("array"), "5", sc)   # (array takes one object)


def test_object_hint_gives_the_all_line(c3d, tmp_path):
    """'scale chair 75%' when chair.obj came in as six parts: the line with all."""
    ok, res = c3d("add cube seat; add cube back; add cube leg1; scale chair 75%")
    assert not ok and res[-1]["message"].endswith("for all of them: scale all 75%"), res[-1]
    ok, res = c3d("scale seet 75%")                      # a near name: the did-you-mean, no all line
    assert not ok and "did you mean seat" in res[-1]["message"] and "for all of them" not in res[-1]["message"]


def test_a_flag_value_of_another_choice_flag_goes_there():
    kw, _g, notes = parse_ex(R.lookup("light"), "area key --color warm --at left".split(), scene("rock"))
    assert kw["side"] == "left" and kw["color"] == "warm" and "read '--at left' as --side left" in notes


def test_the_flip_hint_turns_upside_down_text_about_y():
    with pytest.raises(C3DError) as e:
        R.find_command("flip", ["logo"])
    assert "rotate logo y 180 (upside down)" in str(e.value)


def test_a_missing_positional_gets_the_line_it_meant():
    # a model that writes every value as a flag ('add --name top --size ...') gets the line back, not only the usage
    import os
    import tempfile
    from chimera3d import run
    with tempfile.TemporaryDirectory() as d:
        ok, res = run("add --name top --size 1.2,0.8,0.05 --at 0,0,0.7", scene=os.path.join(d, "s.c3d"))
        assert not ok and "like: add cube top 1.2,0.8,0.05 --at 0,0,0.7." in res[-1]["message"], res[-1]["message"]
        ok, res = run("add", scene=os.path.join(d, "s.c3d"))            # nothing else typed: no line to fill
        assert not ok and "like:" not in res[-1]["message"]


def test_unrig_is_on_the_sheet_with_its_alias():
    from chimera3d import cli
    cli.load_commands()
    c = R.COMMANDS["unrig"]
    assert R.ALIASES["unskin"] == "unrig" and c.group == "edit" and len(c.summary) <= 60
    line = R.sheet_line(c)
    assert line.startswith(" unrig <obj>") and len(line) <= 100 and "static" in line


# ---------------------------------------------------------------- bench R5: sizes typed apart, hidden flags, reads

def test_numbers_arg_reads_values_typed_apart():
    """Arg.numbers: 'add cube post 0.1 1', '--size 4 4 0.1' and size=4 4 0.1 failed with 'unexpected'."""
    c = mk(Arg("size", "str", "", default=None, numbers=3), Arg("at", "vec3", "", default=(0, 0, 0), flag=True))
    assert P(c, "2 1 0.5")[0]["size"] == "2 1 0.5"
    for line in ("--size 4 4 0.1", "--size=4 4 0.1", "size=4 4 0.1"):
        kw, given, notes = P(c, line)
        assert kw["size"] == "4 4 0.1" and given == {"size"} and notes == [], line
    kw = P(c, "--size 4 --at 1,2,3")[0]                        # an option stops it
    assert kw["size"] == "4" and kw["at"] == (1, 2, 3)
    assert P(c, "2 3 --at 1 2 3")[0]["size"] == "2 3"
    for line in ("1.2 x 0.8 x 0.05", "1.2, 0.8, 0.05", "(1.2, 0.8, 0.05)", "1.2 by 0.8 * 0.05"):
        assert P(c, line)[0]["size"] == "1.2 0.8 0.05", line
    assert "unexpected '4'" in err(c, "1 2 3 4")               # at most three
    assert "unexpected '1'" in err(c, "0,5 1")                 # a decimal comma is one number, never joined
    assert P(c, "120 80 5 cm")[0]["size"] == "120cm 80cm 5cm"  # a unit after them goes on each
    assert P(c, "50 cm")[0]["size"] == "50cm"                  # one number and its unit, as before
    assert P(c, "2")[0]["size"] == "2"
    # the line it meant shows the numbers as one value
    need = mk(Arg("shape", "str", "cube sphere cone torus plane grid disc tube capsule ico"),
              Arg("size", "str", "", default=None, numbers=3), name="mk")
    assert "like: mk cube 0.1,1." in err(need, "--size 0.1 1")


def test_hidden_args_are_read_never_shown(reg):
    c = mk(Arg("size", "str", "size", default=None, numbers=3),
           Arg("color", "str", "colour", default=None, flag=True),
           Arg("x", "str", "x size", default=None, flag=True, hidden=True))
    assert c.usage() == "t [size] [--color text]" and "x size" not in c.help()
    assert "x" not in R.tool_schema(c)["function"]["parameters"]["properties"]
    for line in ("x=1.2", "--x 1.2", "--x=1.2"):
        kw, given, _n = P(c, line)
        assert kw["x"] == "1.2" and given == {"x"}, line
    kw = P(c, "1.2 x 0.8")[0]                                  # a bare word naming it never sets it
    assert kw["size"] == "1.2 0.8" and kw["x"] is None
    assert "did you mean --x" not in err(c, "--xx 2")          # and it is never offered
    R.command("t_hidden_pos", group="test", summary="s", args=[Arg("v", "str", "v", default=None, hidden=True)])(
        lambda scene, v=None: None)
    R.command("t_numbers_float", group="test", summary="s", args=[Arg("v", "float", "v", default=1.0, numbers=3)])(
        lambda scene, v=1.0: None)
    assert any("t_hidden_pos v: hidden needs flag=True" in w for w in R.REGISTRY_WARNINGS)
    assert any("t_numbers_float v: numbers is for a str or text arg" in w for w in R.REGISTRY_WARNINGS)
    # the real add: its x, y, z, width, depth and length are read but never listed
    add = R.COMMANDS["add"]
    hidden = {a.name for a in add.args if a.hidden}
    assert hidden == {"x", "y", "z", "width", "depth", "length"}
    sheet = next(ln for ln in R.cheat_sheet().splitlines() if ln.startswith(" add "))
    shown = add.usage() + add.help() + sheet + str(R.tool_schema(add))
    assert not any(f"--{h} " in shown or f"'{h}'" in shown for h in hidden)
    assert add.usage().endswith("[--thickness auto] [--upright] [--at 0,0,0] [--color color] [--onto obj] "
                                "[--side top|front|back|left|right|bottom]")


def test_curated_option_reads():
    """README 10: camera --to / --look-at were refused with a 'did you mean'; read outright with a note."""
    sc = scene("rock")
    kw, _g, notes = P(R.lookup("camera"), "--to 0,-4,1", sc)
    assert kw["at"] == (0, -4, 1) and notes == ["read --to as --at"]
    for line in ("--look-at rock", "--look-at=rock", "look_at=rock", "--target rock", "--lookat rock"):
        kw, _g, notes = P(R.lookup("camera"), line, sc)
        assert kw["aim"] == "rock" and len(notes) == 1 and notes[0].endswith("as --aim"), line
    assert "unknown option --to. did you mean --at?" in err(R.lookup("camera"), "--at 0,-4,1 --to 0,-5,1", sc)
    assert "did you mean --at?" in err(R.lookup("camera"), "--to 0,-5,1 --at 0,-4,1", sc)   # one place, twice
    kw, _g, notes = P(R.lookup("text"), "to=be", Scene())       # a bare key=value that is no value: words
    assert kw["words"] == "to=be" and notes == []
    kw, _g, notes = P(R.lookup("camera"), "look_at=0,0,1", sc)  # an object, all or a point x,y,z
    assert kw["aim"] == "0,0,1" and kw["name"] is None and notes == ["read look_at as --aim"]
    kw, _g, _n = P(R.lookup("camera"), "look_at=up_there", sc)  # (no object, no point: a word, as before)
    assert kw["name"] == "look_at=up_there"
    assert "unknown option --length" in err(R.lookup("cammove"), "slingshot --length 8", sc)   # hint only
    assert "unknown option --px" in err(R.lookup("add"), "cube --px 3", sc)
    assert "unknown option --res. did you mean --size?" in err(R.lookup("render"), "--res 1080x1080", sc)
    kw, _g, notes = P(R.lookup("light"), "spot key --to 0,0,2 --look-at rock", sc)
    assert kw["at"] == (0, 0, 2) and kw["aim"] == "rock"
    assert notes == ["read --to as --at", "read --look-at as --aim"]
    kw, _g, notes = P(R.lookup("light"), "spot key --to left", sc)           # the word another flag takes
    assert kw["side"] == "left" and notes == ["read '--to left' as --side left"]
    kw, _g, notes = P(R.lookup("add"), "cube --location 0,0,0.3 --colour red", sc)
    assert kw["at"] == (0, 0, 0.3) and kw["color"] == "red"
    assert notes == ["read --location as --at", "read --colour as --color"]
    assert P(R.lookup("add"), "cube --dims 1 2 3", sc)[0]["size"] == "1 2 3"
    kw, _g, notes = P(R.lookup("cammove"), "slingshot --tempo 128 --duration 12", sc)
    assert kw["bpm"] == 128 and kw["seconds"] == "12" and len(notes) == 2
    assert P(R.lookup("export"), "--type glb", sc)[0]["format"] == "glb"
    # pivot / around -> about, for a command that has one (rotate --about)
    c = mk(Arg("obj", "obj", ""), Arg("about", "str", "", default=None, flag=True))
    for line in ("rock --pivot origin", "rock --around origin", "rock pivot=origin"):
        kw, _g, notes = P(c, line, sc)
        assert kw["about"] == "origin" and len(notes) == 1 and notes[0].endswith("as --about"), line
    # never a read when the command has the word as its own option, or two targets fit
    own = mk(Arg("to", "vec3", "", default=None, flag=True), Arg("at", "vec3", "", default=None, flag=True))
    assert P(own, "--to 1,2,3")[0]["to"] == (1, 2, 3) and P(own, "--to 1,2,3")[0]["at"] is None
    two = mk(Arg("at", "vec3", "", default=None, flag=True), Arg("to", "vec3", "", default=None, flag=True))
    assert "unknown option --position" in err(two, "--position 1,2,3")


def test_a_missing_object_names_the_scene():
    """qwen3:4b's 'array --count 6 ...' on an empty scene got only the usage, and hydra's bare 'color' too."""
    line = "--count 6 --offset 0.5,0,0 --circle 0"
    msg = err(R.lookup("array"), line, Scene())
    assert msg.startswith("array: missing <obj> (object name), and the scene is empty: add, text or import "
                          "something first. usage: array <obj> <count>")
    msg = err(R.lookup("array"), line, scene("post", "rail"))
    assert "array: missing <obj> (object name). objects: post, rail. like: array post 6 0.5,0,0 --circle 0. " \
           "usage:" in msg
    assert P(R.lookup("array"), line, scene("post"))[0]["obj"] == "post"        # one object: filled in, as before
    msg = err(R.lookup("color"), "", scene("ball", "floor"))
    assert "objects: ball, floor. like: color ball <color> (or all: color all <color>). usage: color" in msg
    assert "and the scene is empty" in err(R.lookup("color"), "", Scene())
    assert "denoise works on points/splats and the scene has none: rock (mesh)" in err(R.lookup("denoise"), "",
                                                                                      scene("rock"))
    assert "put it first, like: array rock 5" in err(R.lookup("array"), "5", scene("rock", "tree"))   # unchanged


def test_a_read_into_a_slot_the_line_types_too():
    """--type / --output / --dims filled light's kind, export's file, add's size; the same word typed as well
    then had no slot ('light: unexpected key'). The same value twice is read once; another gets the key's hint."""
    sc = scene("rock")
    kw, given, notes = P(R.lookup("light"), "point key --type point", sc)
    assert (kw["kind"], kw["name"]) == ("point", "key") and notes == [] and "kind" in given
    kw, _g, notes = P(R.lookup("light"), "key --type spot", sc)                 # (nothing typed twice: read)
    assert (kw["kind"], kw["name"]) == ("spot", "key") and notes == ["read --type as --kind"]
    assert P(R.lookup("add"), "cube box 2 --dims 2", sc)[0]["size"] == "2"
    assert "light: unknown option --type. did you mean --kind? usage: light" in err(R.lookup("light"),
                                                                                  "point key --type spot", sc)
    assert "export: unknown option --output. did you mean --file?" in err(R.lookup("export"), "x.glb --output y.glb",
                                                                          sc)
    assert "add: unknown option --dims. did you mean --size?" in err(R.lookup("add"), "cube box 2 --dims 1 2 3", sc)


def test_a_bool_word_before_other_words_is_that_flag():
    """'add torus ring upright 0.3': the word took the size's slot and 0.3 was 'unexpected'."""
    sc = Scene()
    for line in ("torus ring upright 0.3", "torus upright ring 0.3", "upright torus ring 0.3",
                 "torus ring 0.3 upright"):
        kw, _g, _n = P(R.lookup("add"), line, sc)
        assert (kw["shape"], kw["name"], kw["size"], kw["upright"]) == ("torus", "ring", "0.3", True), line
    kw = P(R.lookup("add"), "plane wall upright 4 3", sc)[0]
    assert (kw["name"], kw["size"], kw["upright"]) == ("wall", "4 3", True)
    kw = P(R.lookup("add"), "torus r upright 1", sc)[0]                      # last: no yes/no after it to take
    assert (kw["size"], kw["upright"]) == ("1", True)
    kw = P(R.lookup("add"), "cube upright 0.05,0.3,2", sc)[0]                 # the first reading stands
    assert (kw["name"], kw["upright"]) == ("upright", False)
    c = mk(Arg("name", "str", "", default=None), Arg("size", "str", "", default=None),
           Arg("smooth", "bool", "", default=False, flag=True))
    assert "unexpected" in err(c, "box upright 2")                              # (only a flag of the command)
    kw = P(c, "box smooth 2")[0]
    assert (kw["name"], kw["size"], kw["smooth"]) == ("box", "2", True)
    assert "unexpected" in err(c, "box smooth 2", scene("smooth"))             # an object named so: not the flag


def test_add_sizes_typed_with_x_between_them():
    """'add cube 1.2 x 0.8 x 0.05' (no name: 1.2 lands in the name slot) is read again as 1.2x0.8x0.05."""
    kw, _g, _n = P(R.lookup("add"), "cube 1.2 x 0.8 x 0.05", Scene())
    assert kw["name"] == "1.2x0.8x0.05" and kw["x"] is None
    kw, _g, _n = P(R.lookup("add"), "cube top 1.2 x 0.8 x 0.05", Scene())
    assert kw["name"] == "top" and kw["size"] == "1.2 0.8 0.05"
    kw, _g, _n = P(R.lookup("add"), "box top x=1.2 y=0.8 z=0.05", Scene())
    assert (kw["x"], kw["y"], kw["z"]) == ("1.2", "0.8", "0.05")
    kw, _g, _n = P(R.lookup("add"), "cube box 1 red", Scene())               # a colour after the size
    assert kw["size"] == "1" and kw["color"] == "red"


def test_a_command_with_only_hidden_flags_shows_no_more_options(reg):
    """'..' says 'more options: help <command>'; hidden flags are none of them (sheet, setup line, AGENTS.md)."""
    import importlib.util
    import os
    c = Command(name="zz-hid", group="mesh", summary="s", fn=lambda: None,
                args=[Arg("obj", "obj", ""), Arg("x", "str", "", default=None, flag=True, hidden=True)])
    assert R.sheet_line(c) == " zz-hid <obj> - s"
    R.command("zz-hid-setup", group="help", summary="s", mutates=False, needs_scene=False,
              args=[Arg("x", "str", "", default=None, flag=True, hidden=True)])(lambda x=None: None)
    assert "zz-hid-setup .." not in R.cheat_sheet() and "zz-hid-setup" in R.cheat_sheet()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("gen_agents_md", os.path.join(root, "tools", "gen_agents_md.py"))
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    assert gen.line(c) == "zz-hid <obj> - s"


# ---------------------------------------------------------------- final review: lines that run, lists, reads

def test_a_missing_object_line_never_names_the_object_another_value_names():
    """Review B3: 'move --onto head --side front' offered 'like: move body --onto head ...' (the first object; it
    moved the snowman's body) and 'or all: move all --onto head' (head on itself). The line takes the last other
    object, never one the line names, and no all."""
    sc = scene("body", "head", "nose")
    msg = err(R.lookup("move"), "--onto head --side front", sc)
    assert "objects: body, head, nose. like: move nose --onto head --side front. usage:" in msg, msg
    msg = err(R.lookup("move"), "--onto table", scene("table", "book"))
    assert "like: move book --onto table. usage:" in msg and "(or all:" not in msg, msg
    msg = err(R.lookup("move"), "--onto a,b", scene("a", "b"))                  # (a list names its objects too)
    assert "like: move <obj> --onto a,b. usage:" in msg, msg
    assert "like: array post 6 0.5,0,0 --circle 0." in err(R.lookup("array"), "--count 6 --offset 0.5,0,0 --circle 0",
                                                             scene("post", "rail"))      # (nothing named: as before)


def test_a_percent_comes_back_as_a_percent_in_a_line():
    """Review B11: 'cut --axis bottom --value 10%' offered 'like: cut table bottom 0.1', which cuts 10 cm, not 10%."""
    msg = err(R.lookup("cut"), "--axis bottom --value 10%", scene("table", "book"))
    assert "like: cut table bottom 10% (or all: cut all bottom 10%)." in msg, msg


def test_two_words_that_name_one_choice_and_modifiers_after_a_near_word():
    """Review E3: 'material car car paint red' made a glass car: 'car' was read as near 'clear' (glass) and 'paint'
    qualified it. Two words typed together that name a choice are that choice; a modifier qualifies only a choice
    typed as one."""
    sc = scene("ball")
    for line in ("ball car paint red", "ball red car paint", "ball clear coat red"):
        kw, _g, notes = parse_ex(R.lookup("material"), line.split(), sc)
        assert (kw["preset"], kw["color"], notes) == ("glossy", "red", []), line
    assert "bad color 'paint'" in err(R.lookup("material"), "ball cr paint", sc)        # (a near word + paint: no look)
    kw, _g, notes = P(R.lookup("material"), "ball glas", sc)                            # (a near word alone: as before)
    assert kw["preset"] == "glass" and notes == ["read 'glas' as 'glass'"]


def test_an_objects_name_is_never_a_near_choice_and_obj_lists_gather():
    """Review E6 / A9: 'export x.glb --obj crate lantern' read 'lantern' as 'blender' (one object written), and
    '--obj crate, lantern' failed. An obj flag that takes several joins the object names typed after it."""
    sc = scene("crate", "lantern", "b")
    for line in ("x.glb --obj crate lantern", "x.glb --obj crate, lantern", "x.glb --obj=crate lantern",
                 "x.glb --obj the crate lantern"):
        kw, given, notes = P(R.lookup("export"), line, sc)
        assert (kw["obj"], kw["target"], notes) == ("crate,lantern", "blender", []), line
    kw, _g, notes = P(R.lookup("export"), "y.glb --obj crate b mixxer", sc)
    assert (kw["obj"], kw["target"]) == ("crate,b", "mixxer") and notes == []
    kw, _g, notes = P(R.lookup("export"), "y.glb lantern", sc)                         # never read as 'blender':
    assert (kw["file"], kw["obj"], kw["target"], notes) == ("y.glb", "lantern", "blender", [])     # it is --obj


def test_object_words_where_export_wants_a_file_and_target_join_obj():
    """Final review F1: the line E6's error gave moved one object word to --obj and left the others where they were
    ('export crate lantern' -> 'export crate --obj lantern': the lantern alone, in a file named crate). The second
    reading puts every object word there in --obj as one list (after a typed --obj); the first reading's error, seen
    only when that fails too, gives that line when it reads, else where objects go."""
    sc = scene("crate", "lantern", "lamp")
    ex = R.lookup("export")
    for line, want in (("crate lantern", (None, "crate,lantern", "blender")),
                       ("both.glb crate lantern", ("both.glb", "crate,lantern", "blender")),
                       ("both.glb crate,lantern", ("both.glb", "crate,lantern", "blender")),
                       ("both.glb crate..lantern web", ("both.glb", "crate..lantern", "web")),
                       ("both.glb lantern --obj crate", ("both.glb", "crate,lantern", "blender")),
                       ("both.glb lantern --obj=crate", ("both.glb", "crate,lantern", "blender")),
                       ("both.glb lantern --obj the crate", ("both.glb", "crate,lantern", "blender")),
                       ("the crate the lantern mixxer", ("mixxer", "crate,lantern", "blender")),    # (export: a
                       # target in the file slot is the target)
                       ("the crate and the lantern", (None, "crate,lantern", "blender")),   # (never 'and.glb')
                       ("both.glb crate with lantern", ("both.glb", "crate,lantern", "blender")),
                       ("crate both.glb", ("both.glb", "crate", "blender")),
                       ("crate web.glb", ("web.glb", "crate", "blender")),      # (a file name is never near 'web')
                       ("lamp lamp_mixxer mixxer", ("lamp_mixxer", "lamp", "mixxer"))):     # (as before)
        kw, _g, notes = P(ex, line, sc)
        assert (kw["file"], kw["obj"], kw["target"], notes) == (*want, []), (line, kw)
    with pytest.raises(C3DError) as e:                     # the first reading alone: the line to type, which reads
        R._parse_once(ex, "both.glb crate lantern".split(), sc)
    assert str(e.value) == ("target: 'crate' is not one of blender, mixxer, web. 'crate' is an object: export "
                            "both.glb --obj crate,lantern"), str(e.value)
    with pytest.raises(C3DError) as e:
        R._parse_once(ex, "both.glb crate..lantern".split(), sc)
    assert str(e.value).endswith("'crate..lantern' names objects: export both.glb --obj crate..lantern"), str(e.value)
    assert P(ex, "both.glb --obj crate,lantern", sc)[0]["obj"] == "crate,lantern"
    assert err(ex, "crate lantern foo bar", sc).endswith("'lantern' is an object: objects go after --obj, like --obj "
                                                         "crate,lantern")
    assert "is not one of" in err(ex, "both.glb crate,nothere", sc)     # (a part that names nothing: no objects)
    kw, _g, _n = P(R.lookup("camera"), "--aim the crate", sc)                          # (an article before it)
    assert kw["aim"] == "crate"


def test_object_hint_never_offers_all_when_another_value_names_one_of_them(c3d, tmp_path):
    """Review E15: two props both called 'asset' in their files: 'move asset --onto crate' offered 'move all --onto
    crate' (crate on itself). No all line then; a name several parts had in their files says which they are."""
    from chimera3d.io import save_file
    for name in ("crate", "lantern"):
        one = Scene()
        one.add(Obj("asset", "mesh", box()))
        save_file(one, str(tmp_path / f"{name}.glb"))
    ok, res = c3d(f"import {tmp_path / 'crate.glb'} crate; import {tmp_path / 'lantern.glb'} lantern; move lantern 3,0,0")
    assert ok, res
    ok, res = c3d("move asset --onto crate")
    msg = res[-1]["message"]
    assert not ok and msg.endswith("'asset' is what crate.glb and lantern.glb call their parts: say which: crate, "
                                   "lantern"), msg
    ok, res = c3d("scale asset 2")                                       # (nothing else named: all is still offered)
    assert not ok and res[-1]["message"].endswith("say which: crate, lantern; for all of them: scale all 2")
    ok, res = c3d("add cube table; scale chair 75%")
    assert not ok and res[-1]["message"].endswith("for all of them: scale all 75%")


def test_list_and_word_to_args_are_checked_and_read(reg):
    """Arg.many and Arg.word_to: what they are for is checked when a command registers; word_to reads a colour typed
    right after a bool flag, never one in capitals or one the line types as its own option."""
    @reg.command("zzmany", "test", "s", args=[Arg("n", "int", "", default=1, many=True),
                                              Arg("glow", "bool", "", default=False, flag=True, word_to="nope")])
    def _zz(scene, n=1, glow=False):
        return None
    assert any("zzmany n: many is for a flag that names objects" in w for w in reg.REGISTRY_WARNINGS)
    assert any("zzmany glow: word_to is for a bool flag" in w for w in reg.REGISTRY_WARNINGS)
    text = R.lookup("text")
    for line, words, colour in (("HELLO --glow hotpink", "HELLO", "hotpink"), ("HELLO --glow=hotpink", "HELLO", "hotpink"),
                                ("HELLO --glow hot pink", "HELLO", "hotpink"), ("RED ALERT --glow RED", "RED ALERT RED",
                                                                                 None),
                                ("HELLO --glow red --color blue", "HELLO red", "blue")):
        kw, _g, notes = P(text, line, Scene())
        assert (str(kw["words"]), kw["color"], kw["glow"]) == (words, colour, True), line
    assert P(text, "HI --glow hotpink", Scene())[2] == ["read 'hotpink' after --glow as --color hotpink"]
    kw, _g, notes = P(text, "HI --emissive pink", Scene())
    assert kw["glow"] and kw["color"] == "pink" and notes == ["read 'pink' after --emissive as --color pink",
                                                              "read --emissive as --glow"]


def test_cm6_a_command_has_its_own_words_for_an_unknown_option():
    """CM6: Command.unknown(key, tokens, scene) gives a command's own words after 'unknown option --<key>', as
    Command.missing does for a missing positional; OPTION_HINTS still come first, a close name after."""
    seen = []

    def own(key, tokens, scene):
        seen.append((key, list(tokens)))
        return "like: demo rock 2" if key != "plain" else None

    cmd = R.Command(name="demo", group="edit", summary="a test", fn=lambda **kw: None, unknown=own,
                    args=[R.Arg("obj", "obj", "object name"), R.Arg("size", "float", "metres", default=1.0, flag=True)])
    assert err(cmd, "rock --thickness 0.1") == "demo: unknown option --thickness. like: demo rock 2"
    assert seen[-1] == ("thickness", ["rock", "--thickness", "0.1"])
    assert err(cmd, "rock --plain 2").startswith("demo: unknown option --plain. usage: demo <obj>")   # (None)
    assert err(cmd, "rock --sise 2").startswith("demo: unknown option --sise. like: demo rock 2")
    text = R.Command(name="text", group="text", summary="a test", fn=lambda **kw: None, unknown=own,
                     args=[R.Arg("words", "str", "the words")])
    assert err(text, "HI --lines 2") == ('text: unknown option --lines. put | where a new line starts, like: text '
                                         '"NIGHT|SHIFT"')                 # (OPTION_HINTS before the hook)

    def broken(key, tokens, scene):
        raise ValueError("a bug in the hook")
    cmd.unknown = broken                                                  # (a hook that fails: the parser's words)
    assert err(cmd, "rock --thickness 0.1").startswith("demo: unknown option --thickness. usage: demo <obj>")



# ---------------------------------------------------------------- R6 real runs: a camera or light word (CR4)

def test_cr4_a_missing_camera_or_light_offers_the_line_that_makes_one_never_all(tmp_path):
    """qwen3.5:2b on the stage: 'move camera -4,0,0' with no camera answered "... for all of them: move all -4,0,0"
    (the floor and the ball). A camera or light word that names nothing gets the line that adds one there (named by
    the word, so the next line finds it), or names the one there is; 'all' never. Each line runs as written."""
    from chimera3d import run
    path = str(tmp_path / "s.c3d")
    ok, res = run("add plane floor --size 4; add sphere ball 0.6", scene=path)
    cases = [("move camera -4,0,0", "no camera yet; to add one there: camera --at -4,0,0 --aim ball"),
             ("move light 0,0,2", "no light yet; to add one there: light point light --at 0,0,2 --aim ball"),
             ("move sun 0,0,5", "no light yet; to add one there: light sun --at 0,0,5 --aim ball"),
             ("move warm_light to 0,1,2",
              "no light yet; to add one there: light point warm_light --at 0,1,2 --aim ball"),
             ("rotate camera z 90", "no camera yet; to add one: camera --aim ball")]
    for line, tail in cases:
        ok, res = run(line, scene=path)
        msg = res[-1]["message"]
        assert not ok and msg.endswith(tail) and "for all of them" not in msg and " all " not in msg, (line, msg)
    ok, res = run("scale light 2", scene=path)                       # (other commands: no line, and never all)
    assert not ok and res[-1]["message"].endswith("objects: floor, ball"), res[-1]["message"]
    for line, tail in cases[:2]:
        ok, res = run(tail.rsplit(": ", 1)[1], scene=path)
        assert ok, res[-1]["message"]
    ok, res = run("move light 0,0,1", scene=path)                     # (named by the word: found now)
    assert ok, res[-1]["message"]
    ok, res = run("move cam 1,0,0", scene=path)
    msg = res[-1]["message"]
    assert not ok and msg.endswith("the camera is Camera: move Camera 1,0,0"), msg
    ok, res = run("light spot key --at 2,0,2; move lamp 0,0,1", scene=path)
    assert not ok and res[-1]["message"].endswith("the lights are light and key: move light 0,0,1"), res[-1]
    ok, res = run("scale lamp 2", scene=path)                         # (scale takes no light: no line to offer)
    assert not ok and res[-1]["message"].endswith("the lights are light and key"), res[-1]["message"]
    ok, res = run("move Camera 1,0,0", scene=path)
    assert ok
    ok, res = run("move chiar 1,0,0", scene=path)                     # (any other word: as before)
    assert not ok and res[-1]["message"].endswith("for all of them: move all 1,0,0"), res[-1]["message"]


# ---------------------------------------------------------------- R6 review: the CR4 hint only where it fits (F5)

@pytest.mark.parametrize("setup,line,tail", [
    ("add plane floor 4; add cylinder lamp_post 0.3", "move lamp 0,0,1",
     "no object named 'lamp'. did you mean lamp_post? objects: floor, lamp_post"),
    ("add plane floor 4; add cube camera_body 0.3", "move camera 0,0,1",
     "no object named 'camera'. did you mean camera_body? objects: floor, camera_body"),
    ("add sphere sun 1; add sphere earth 0.3 --at 3,0,0", "move suns 1,0,0",
     "no object named 'suns'. did you mean sun? objects: sun, earth"),
    ("add cube crate 0.6; add cylinder lantern 0.2 --height 0.4 --at 2,0,0", "move lamp --onto crate",
     "no object named 'lamp'. objects: crate, lantern"),
    ("add cube desk 1; add cube desk_lamp 0.2 --at 2,0,0; light spot key --at 0,0,3", "move lamp 0,0,1",
     "no object named 'lamp'. did you mean desk_lamp? objects: desk, desk_lamp, key"),
])
def test_cr4_f5_a_light_or_camera_word_that_may_name_a_part_gets_no_line(tmp_path, setup, line, tail):
    """The add-a-light or add-a-camera line came next to 'did you mean lamp_post' (a mesh), on a mesh named
    camera_body, for 'suns' beside a sphere called sun, and on an --onto placement: on requests about a part. There
    the error stays as it was (and never offers 'all')."""
    from chimera3d import run
    path = str(tmp_path / "s.c3d")
    ok, res = run(setup, scene=path)
    assert ok, res[-1]["message"]
    ok, res = run(line, scene=path)
    msg = res[-1]["message"]
    assert not ok and msg.endswith(tail), msg


def test_cr4_f5_a_lights_role_name_finds_the_light_there_is(tmp_path):
    """'move key 0,0,1' with the light named main answered 'for all of them: move all 0,0,1': key, fill and rim (the
    light command's own names) are light words when the scene has a light. With no light, as before."""
    from chimera3d import run
    path = str(tmp_path / "s.c3d")
    ok, res = run("add plane floor 4; add sphere ball 0.6", scene=path)
    ok, res = run("move key 0,0,1", scene=path)
    assert not ok and res[-1]["message"].endswith("for all of them: move all 0,0,1"), res[-1]["message"]
    ok, res = run("light spot main --at 0,0,3", scene=path)
    for line, tail in (("move key 0,0,1", "the light is main: move main 0,0,1"),
                       ("rotate fill x 10", "the light is main: rotate main x 10")):
        ok, res = run(line, scene=path)
        msg = res[-1]["message"]
        assert not ok and msg.endswith(tail) and " all " not in msg, msg
        ok, res = run(tail.rsplit(": ", 1)[1], scene=path)
        assert ok, res[-1]["message"]


# ---------------------------------------------------------------- R6: groups in an object slot (CN3)

def test_cn3_a_group_in_an_object_slot_that_takes_all_arrives_as_a_group():
    """'size post1..post3 1', 'size post* 1', 'color post1,post2 red': the object slot of a command that takes 'all'
    hands a list, range or wildcard whose pieces all name objects to the command as a scene.Group (the command reads
    it as 'all' over those objects); an object's own name, a word that names nothing, a piece that names nothing,
    'all' itself and a slot that takes one object (array) get the word as typed. 'post1, post2' with a space after the
    comma is one list; 'post1,' alone is post1."""
    from chimera3d.scene import Group
    sc = scene("post1", "post2", "post3", "rail")
    size, color, array = R.lookup("size"), R.lookup("color"), R.lookup("array")
    for line, want in [("post1..post3 1", "post1..post3"), ("post* 1", "post*"), ("post1,post2 1", "post1,post2")]:
        kw = parse_ex(size, line.split(), sc)[0]
        assert isinstance(kw["obj"], Group) and kw["obj"] == want, (line, kw)
    for line, want in [("post1 1", "post1"), ("all 1", "all"), ("foo* 1", "foo*"), ("post1..post9 1", "post1..post9")]:
        kw = parse_ex(size, line.split(), sc)[0]
        assert not isinstance(kw["obj"], Group) and kw["obj"] == want, (line, kw)
    kw = parse_ex(color, ["post1,", "post2", "white"], sc)[0]
    assert isinstance(kw["obj"], Group) and kw["obj"] == "post1,post2" and kw["color"] == "white", kw
    kw = parse_ex(color, ["the", "post1,", "post3", "white"], sc)[0]
    assert kw["obj"] == "post1,post3" and kw["color"] == "white", kw
    kw = parse_ex(color, ["post1,", "white"], sc)[0]
    assert kw["obj"] == "post1" and not isinstance(kw["obj"], Group), kw
    kw = parse_ex(array, ["post1..post3", "3"], sc)[0]
    assert kw["obj"] == "post1..post3" and not isinstance(kw["obj"], Group), kw

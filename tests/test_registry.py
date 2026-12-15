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
    assert R.COMMANDS["move"].usage() == "move <obj> [offset] [--to x,y,z] [--onto obj]"
    assert R.COMMANDS["add"].usage().endswith(" [--color color] [--onto obj]")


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
    assert kw == {"obj": "bed", "color": "red"}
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
    assert P(R.COMMANDS["color"], "red tree", sc)[0] == {"obj": "tree", "color": "red"}
    kw = P(R.COMMANDS["gradient"], "red blue tree", sc)[0]
    assert (kw["obj"], kw["color1"], kw["color2"]) == ("tree", "red", "blue")
    assert P(R.COMMANDS["fit"], "2 rock", sc)[0]["obj"] == "rock"
    kw = P(R.COMMANDS["rename"], "2 rock", sc)[0]                         # a name slot never moves
    assert kw == {"obj": "2", "name": "rock"}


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
        assert (" .." in ln) == (any(a.flag for a in c.args) or ln.count("<") + ln.count("[") <
                                 len([a for a in c.args if not a.flag]))
        assert " - " in ln
        summary = ln.split(" - ", 1)[1]
        assert c.summary.startswith(summary)                              # cut only at word ends
        assert summary == c.summary or c.summary[len(summary)] in " :,"
    assert body["fit"].startswith(" fit <obj> <size> [longest|height|width|depth|x|y|z] - ")
    assert body["decimate"].startswith(" decimate <obj> <amount> .. - ")
    assert body["clean"] == " clean <obj> .. - remove bad faces, NaNs, specks; --bits: floating bits too"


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
    assert R.COMMANDS["camera"].usage() == "camera [name] [--at x,y,z] [--aim obj] [--lens 35] [--keep-active]"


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
                       ("size rock 2", "use: fit rock 2 "), ("make a cube", "use: add cube ")]:
        word, *rest = line.split()
        with pytest.raises(C3DError) as e:
            R.find_command(word, rest, [])
        assert str(e.value).startswith(f"unknown command '{word}'. ") and want in str(e.value), line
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
    assert "unknown option --resolution. did you mean --res?" in err(R.COMMANDS["settings"], "--resolution 1080p")
    assert "unknown option --framerate. did you mean --fps?" in err(R.COMMANDS["settings"], "--framerate 30")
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
    assert "did you mean --depth?" in err(R.lookup("text"), "Chimera --thickness 20cm", Scene())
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

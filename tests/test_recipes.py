"""Recipes (chimera3d/ops/recipes.py and chimera3d/recipes/*): listing, binding values, every built-in
recipe through the command layer, failures that leave the scene alone, user recipe folders."""
import os
import py_compile
import re
import sys

import numpy as np
import pytest

from chimera3d.registry import C3DError
from chimera3d.scene import Scene

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUG = os.path.join(ROOT, "plugins", "splatgen")
if PLUG not in sys.path:
    sys.path.insert(0, PLUG)

MODELS = os.environ.get("SPLATGEN_TEST_MODELS") or "/Volumes/Extreme SSD/Chimera3D_SSD/models"
ASSETS = os.environ.get("SPLATGEN_TEST_ASSETS") or "/Volumes/Extreme SSD/Chimera3D_SSD/test_assets"
BUILTIN = ["fix", "logo", "lowpoly", "mixxer-ready", "photo-points", "photo-splats", "photo-to-mixxer", "preview",
           "shrink", "showcase"]


def R():
    from chimera3d.cli import load_commands
    load_commands()
    from chimera3d.ops import recipes
    return recipes


def ok(res):
    good, out = res
    assert good, out[-1]["message"]
    return out


def last(res):
    return res[1][-1]


def dense_rock(c3d, name="rock", segs=96, levels=1):
    ok(c3d(f"add sphere {name} 1 --segments {segs}; subdivide {name} {levels}; noise {name} 0.04"))


def out_dir(data):
    return os.path.join(str(data), "out")


@pytest.fixture
def fake_depth(monkeypatch):
    from splatgen import depth as D
    monkeypatch.setenv(D.ENV_FAKE, "sphere")
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", None)


def photo_png(path, w=96, h=72):
    from PIL import Image
    y, x = np.mgrid[0:h, 0:w]
    rgb = np.stack([x * 255 // w, y * 255 // h, np.full_like(x, 160)], axis=-1).astype(np.uint8)
    Image.fromarray(rgb, "RGB").save(path)
    return str(path)


# ---------------------------------------------------------------- the recipe files

def test_builtin_recipes_are_listed_one_line_each():
    rc = R()
    allr = rc.load_recipes()
    assert set(BUILTIN) <= set(allr)
    from chimera3d.registry import COMMANDS
    msg = COMMANDS["recipes"].fn().message.splitlines()
    for name in BUILTIN:
        assert sum(1 for ln in msg if ln.startswith(name + " ")) == 1
    assert msg[-1].startswith("run one: recipe <name>")


@pytest.mark.parametrize("name", BUILTIN)
def test_every_builtin_header_is_complete(name):
    rc = R()
    rec = rc.get_recipe(name)
    assert rec.summary and len(rec.summary) <= 80 and rec.summary != "(no summary)"
    assert rec.example.startswith(f"recipe {name}")
    assert all(p.help for p in rec.params)
    if rec.kind == "c3d":
        used = set(re.findall(r"\{([a-z_]+)\}", rec.body))
        known = {p.name for p in rec.params} | {"obj", "slug"}
        assert used <= known, used - known
    else:
        with open(rec.path, "rb") as fh:                 # (py_compile would write __pycache__ into the project)
            compile(fh.read(), rec.path, "exec")


def test_recipes_details_and_unknown_names():
    rc = R()
    from chimera3d.registry import COMMANDS
    det = COMMANDS["recipes"].fn(recipe="fix").message
    assert det.startswith("recipe fix <file>") and "runs: clean {obj}" in det and "example: recipe fix" in det
    with pytest.raises(C3DError, match="did you mean mixxer-ready"):
        rc.get_recipe("mixer-ready")
    assert rc.get_recipe("Photo_To_Mixxer").name == "photo-to-mixxer"


# ---------------------------------------------------------------- values -> params

def test_bind_positional_choices_numbers_and_text():
    rc = R()
    logo = rc.get_recipe("logo")
    p, notes = rc.bind(logo, "HELLO WORLD neon cyan")
    assert p["text"] == "HELLO WORLD" and p["style"] == "neon" and p["color"] == "cyan" and not notes
    p, _ = rc.bind(logo, "LET'S GO style=gold size=0.3")
    assert p["text"] == "LET'S GO" and p["style"] == "gold" and p["size"] == "0.3" and p["color"] == "auto"
    show = rc.get_recipe("showcase")
    p, _ = rc.bind(show, "slingshot 128 4")
    assert (p["preset"], p["bpm"], p["bars"], p["lights"]) == ("slingshot", "128", "4", "club")
    p, _ = rc.bind(show, "128 neon")                              # a number skips the move's slot
    assert (p["preset"], p["bpm"], p["lights"]) == ("orbit", "128", "neon")
    p, _ = rc.bind(rc.get_recipe("shrink"), "rock.glb 2 blender")
    assert (p["file"], p["mb"], p["target"]) == ("rock.glb", "2", "blender")


def test_bind_keys_near_misses_and_errors():
    rc = R()
    logo = rc.get_recipe("logo")
    p, notes = rc.bind(logo, "DROP colour=red --style neon")
    assert p["color"] == "red" and p["style"] == "neon" and notes == ["read 'colour' as 'color'"]
    p, notes = rc.bind(logo, "DROP style=neonn")
    assert p["style"] == "neon" and "read 'neonn' as 'neon'" in notes
    with pytest.raises(C3DError, match="no option 'flavour'"):
        rc.bind(logo, "DROP flavour=lime")
    with pytest.raises(C3DError, match="needs <text>"):
        rc.bind(logo, "")
    with pytest.raises(C3DError, match="is not one of chrome, neon, gold, matte"):
        rc.bind(logo, "DROP style=velvet")
    with pytest.raises(C3DError, match="--style needs a value, like style="):
        rc.bind(logo, "DROP --style")
    with pytest.raises(C3DError, match="too many values"):
        rc.bind(rc.get_recipe("preview"), "rock tree")
    p, _ = rc.bind(rc.get_recipe("mixxer-ready"), "")             # file left out: the scene's only object
    assert p["file"] == ""


def test_bind_rejoins_a_path_with_spaces(tmp_path):
    rc = R()
    d = tmp_path / "Extreme SSD" / "my photos"
    d.mkdir(parents=True)
    img = d / "cat photo.png"
    img.write_bytes(b"x")
    p, _ = rc.bind(rc.get_recipe("photo-to-mixxer"), f"{img} detail=draft")
    assert p["image"] == str(img) and p["detail"] == "draft"
    p, _ = rc.bind(rc.get_recipe("photo-to-mixxer"), f"{img} out={tmp_path / 'Extreme SSD'}/new job")
    assert p["out"] == f"{tmp_path / 'Extreme SSD'}/new job"


# ---------------------------------------------------------------- the built-in recipes

def test_mixxer_ready_from_a_file(c3d, tmp_path, _isolated_data):
    dense_rock(c3d, "statue", segs=160, levels=1)
    ok(c3d(f"export {tmp_path / 'statue.glb'} --obj statue; new"))
    out = ok(c3d(f"recipe mixxer-ready {tmp_path / 'statue.glb'} verts=20000"))
    msg = out[-1]["message"]
    assert msg.startswith("recipe mixxer-ready statue.glb:")
    lines = msg.splitlines()
    assert [ln.split(".")[0].strip() for ln in lines[1:4]] == ["1", "2", "3"]
    assert any("exported statue for mixxer" in ln for ln in lines)
    sc = c3d.load()
    o = sc.objects["statue"]
    assert o.data.n_verts <= 20000
    lo, hi = sc.bounds(o)
    assert abs((hi - lo).max() - 2.0) < 1e-3 and abs(lo[2]) < 1e-4
    assert abs((lo[0] + hi[0]) / 2) < 1e-3 and abs((lo[1] + hi[1]) / 2) < 1e-3
    files = out[-1]["files"]
    assert os.path.join(out_dir(_isolated_data), "statue__mesh.glb") in files
    assert any(f.endswith("_views.png") for f in files) and all(os.path.isfile(f) for f in files)


def test_mixxer_ready_takes_the_only_object_and_joins_parts(c3d, _isolated_data):
    ok(c3d("add cube a 1; add sphere b 1 --at 2,0,0; join a b --name a; add cube c 1 --at 0,3,0"))
    ok(c3d("recipe mixxer-ready a size=3"))
    sc = c3d.load()
    lo, hi = sc.bounds(sc.objects["a"])
    assert abs((hi - lo).max() - 3.0) < 1e-3
    good, out = c3d("delete c; delete a")
    assert good
    good, out = c3d("recipe mixxer-ready")
    assert not good and "needs a model file" in out[-1]["message"]


def test_mixxer_ready_checks_its_budget(c3d):
    ok(c3d("add cube box 1"))
    good, out = c3d("recipe mixxer-ready box verts=70000")
    assert not good and "verts must be 1,000-65,535" in out[-1]["message"]


def test_fix_closes_holes_and_turns_normals_out(c3d, _isolated_data):
    ok(c3d("add sphere vase 1 --segments 32; cut vase z 0.8 below; normals vase flip"))
    out = ok(c3d("recipe fix"))
    msg = out[-1]["message"]
    assert "fill-holes vase" in msg or "filled" in msg
    sc = c3d.load()
    m = sc.objects["vase"].data
    from chimera3d import mesh_utils as mu
    assert mu.signed_volume(m.positions, m.faces) > 0
    assert os.path.isfile(os.path.join(out_dir(_isolated_data), "vase__fixed.glb"))


def test_lowpoly_and_preview(c3d, _isolated_data):
    dense_rock(c3d)
    out = ok(c3d("recipe lowpoly rock 800"))
    m = c3d.load().objects["rock"].data
    assert 500 <= m.n_faces <= 1200 and not m.smooth, out[-1]["message"]       # (seams can stop it a bit above)
    assert os.path.isfile(os.path.join(out_dir(_isolated_data), "rock__lowpoly.glb"))
    out = ok(c3d("recipe preview"))
    files = out[-1]["files"]
    assert len(files) == 2 and files[0].endswith(".png") and files[1].endswith((".gif", ".webp"))


def test_shrink_gets_under_the_limit(c3d, _isolated_data):
    dense_rock(c3d, segs=128, levels=1)
    out = ok(c3d("recipe shrink rock mb=0.25"))
    path = os.path.join(out_dir(_isolated_data), "rock__mesh.glb")
    assert os.path.getsize(path) <= 0.25 * 1024 * 1024
    assert "done:" in out[-1]["message"] and "decimate rock" in out[-1]["message"]


def test_shrink_thins_points(c3d, _isolated_data):
    ok(c3d("add sphere ball 1; sample ball 60000 --name scan; delete ball"))
    ok(c3d("recipe shrink scan mb=0.3 target=blender"))
    sc = c3d.load()
    assert sc.objects["scan"].data.n_points < 60000


@pytest.mark.parametrize("style,preset,rig", [("chrome", "chrome", "studio"), ("neon", "neon", "neon"),
                                              ("gold", "gold", "studio"), ("matte", "matte", "soft")])
def test_logo_styles(c3d, _isolated_data, style, preset, rig):
    out = ok(c3d(f"recipe logo DROP {style}"))
    sc = c3d.load()
    o = sc.objects["logo"]
    assert o.meta["text"]["words"] == "DROP" and abs(o.meta["text"]["size"] - 0.5) < 1e-9
    assert sc.materials[o.materials[0]].preset == preset
    assert sum(1 for x in sc.objects.values() if x.kind == "light") >= 2
    assert f"lights {rig}" in out[-1]["message"]
    assert os.path.isfile(os.path.join(out_dir(_isolated_data), "logo.glb"))


def test_logo_again_edits_the_same_text(c3d):
    ok(c3d("recipe logo HELLO neon"))
    ok(c3d("recipe logo \"LET'S GO\" gold color=white"))
    sc = c3d.load()
    texts = [o for o in sc.objects.values() if "text" in (o.meta or {})]
    assert len(texts) == 1 and texts[0].meta["text"]["words"] == "LET'S GO"
    ok(c3d("add cube logo2; rename logo2 x"))
    good, out = c3d("recipe logo")
    assert not good and "needs <text>" in out[-1]["message"]


def test_showcase(c3d, _isolated_data):
    ok(c3d("add cube box 1"))
    out = ok(c3d("recipe showcase slingshot 128 2 neon"))
    sc = c3d.load()
    cam = next(o for o in sc.objects.values() if o.kind == "camera")
    p = cam.data.anim.params
    assert p["preset"] == "slingshot" and p["bpm"] == 128 and p["bars"] == 2
    files = out[-1]["files"]
    assert any(f.endswith(".gif") for f in files) and any(f.endswith(".cam.json") for f in files)


def test_photo_recipes_with_the_test_depth(c3d, tmp_path, fake_depth, _isolated_data):
    img = photo_png(tmp_path / "My Cat.png")
    out = ok(c3d(f'recipe photo-to-mixxer "{img}" detail=draft'))
    msg = out[-1]["message"]
    job = os.path.join(out_dir(_isolated_data), "my_cat")
    names = sorted(os.listdir(job))
    for want in ("my_cat__mesh.glb", "my_cat__photo.png", "my_cat__points.ply", "my_cat__splat.spz",
                 "my_cat__load_in_mixxer.py", "my_cat__preview.png"):
        assert want in names, names
    assert "ship (" in msg and "my_cat__load_in_mixxer.py" in msg and "Mixxer Your Picture" in msg
    loader = os.path.join(job, "my_cat__load_in_mixxer.py")
    py_compile.compile(loader, doraise=True)
    text = open(loader).read()
    assert "CC_MEMORYSCAN" in text and "bpy.ops.mixxer.load_model" in text and repr(job) in text
    out = ok(c3d(f'recipe photo-points "{img}" 3000 detail=draft'))
    assert os.path.isfile(os.path.join(out_dir(_isolated_data), "my_cat2__points.ply"))
    out = ok(c3d(f'recipe photo-splats "{img}" format=ply detail=draft'))
    assert os.path.isfile(os.path.join(out_dir(_isolated_data), "my_cat3__splat.ply"))
    sc = c3d.load()
    assert {"My_Cat", "My_Cat_points", "My_Cat_splats", "my_cat2", "my_cat3"} <= set(sc.objects) or \
        len(sc.objects) == 5


@pytest.mark.skipif(not (os.path.isdir(os.path.join(MODELS, "da3-small")) and
                         os.path.isfile(os.path.join(ASSETS, "test_photo.png"))),
                    reason="the DA3 weights or the test photo are not on this machine")
def test_photo_to_mixxer_with_the_real_model(c3d, monkeypatch, _isolated_data):
    monkeypatch.setenv("CHIMERA3D_MODELS", MODELS)
    out = ok(c3d(f'recipe photo-to-mixxer "{os.path.join(ASSETS, "test_photo.png")}"'))
    job = os.path.join(out_dir(_isolated_data), "test_photo")
    glb = os.path.join(job, "test_photo__mesh.glb")
    assert os.path.getsize(glb) < 8 * 1024 * 1024
    from chimera3d import io as c3dio
    m = next(o for o in c3dio.load_file(glb).objects.values() if o.kind == "mesh").data
    assert 0 < m.n_verts <= 65535 and m.colors is not None
    assert c3d.load().objects["test_photo"].meta["photo"]["model"].startswith("da3")
    assert "ship (" in out[-1]["message"]


# ---------------------------------------------------------------- failures and folders

def test_a_failing_step_leaves_the_scene_as_it_was(c3d, tmp_path, monkeypatch):
    ok(c3d("add cube box 1"))
    before = open(c3d.scene_path, "rb").read()
    rdir = tmp_path / "my_recipes"
    rdir.mkdir()
    (rdir / "broken.c3d").write_text("# broken: scales then fails\n# param: file  the object\n"
                                     "# example: recipe broken box\nscale {obj} 2\ndecimate {obj} banana\n")
    monkeypatch.setenv("CHIMERA3D_RECIPES", str(rdir))
    good, out = c3d("recipe broken box")
    msg = out[-1]["message"]
    assert not good and "stopped at step 2 (decimate box banana)" in msg and "as it was before" in msg
    assert open(c3d.scene_path, "rb").read() == before


def test_user_recipe_folder_c3d_only(c3d, _isolated_data):
    rdir = os.path.join(str(_isolated_data), "recipes")
    os.makedirs(rdir)
    with open(os.path.join(rdir, "red-box.c3d"), "w") as fh:
        fh.write("# red-box: a red box of a given size\n# param: size=1  box size in metres\n"
                 "# example: recipe red-box 2\nadd cube box {size} --color red\n")
    with open(os.path.join(rdir, "evil.py"), "w") as fh:
        fh.write("# evil: runs code\n# example: recipe evil\ndef run(r, p):\n    raise SystemExit\n")
    with open(os.path.join(rdir, "fix.c3d"), "w") as fh:          # a built-in name: the built-in wins
        fh.write("# fix: not the real one\n# example: recipe fix\nadd cube nope\n")
    rc = R()
    allr = rc.load_recipes()
    assert "red-box" in allr and "evil" not in allr and allr["fix"].path.startswith(rc.BUILTIN_DIR)
    ok(c3d("recipe red-box 2"))
    sc = c3d.load()
    lo, hi = sc.bounds(sc.objects["box"])
    assert abs((hi - lo)[0] - 2) < 1e-6


def test_recipe_errors_say_what_to_type(c3d):
    good, out = c3d("recipe mixer-ready rock.glb")
    assert not good and "did you mean mixxer-ready" in out[-1]["message"]
    ok(c3d("add cube rock 1; add cube tree 1 --at 3,0,0"))
    good, out = c3d("recipe fix")
    assert not good and "which object? rock, tree" in out[-1]["message"]
    good, out = c3d("recipe fix rok")
    assert not good and "did you mean rock" in out[-1]["message"]
    good, out = c3d("recipe fix nothing_here.glb")
    assert not good and "no object and no file" in out[-1]["message"]


# ---------------------------------------------------------------- review fixes

def test_a_new_out_folder_with_spaces_keeps_the_options_after_it(tmp_path):
    rc = R()
    d = tmp_path / "Extreme SSD"
    d.mkdir()
    img = d / "cat photo.png"
    img.write_bytes(b"x")
    p, _ = rc.bind(rc.get_recipe("photo-to-mixxer"), f"{img} out={d}/new job detail=draft splat=spz")
    assert (p["image"], p["out"], p["detail"], p["splat"]) == (str(img), f"{d}/new job", "draft", "spz")
    p, _ = rc.bind(rc.get_recipe("photo-to-mixxer"), f"{img} --detail high")
    assert p["image"] == str(img) and p["detail"] == "high"


@pytest.mark.parametrize("name,values,want", [
    ("shrink", "rock 2 mb", {"file": "rock", "mb": "2", "target": "mixxer"}),
    ("shrink", "rock 500 kb blender", {"mb": "500kb", "target": "blender"}),
    ("shrink", "rock mb=2 MB", {"mb": "2", "target": "mixxer"}),
    ("lowpoly", "rock 1500 tris", {"tris": "1500", "out": "auto"}),
    ("lowpoly", "rock 1500 triangles", {"tris": "1500", "out": "auto"}),
    ("showcase", "slingshot 128 bpm 8 bars neon", {"preset": "slingshot", "bpm": "128", "bars": "8", "lights": "neon"}),
    ("mixxer-ready", "rock 3 m", {"size": "3m", "verts": "60000"}),
    ("photo-points", "cat.jpg 3000 points high", {"points": "3000", "detail": "high", "name": "auto"}),
])
def test_a_unit_or_name_after_a_number_belongs_to_it(name, values, want):
    """'1500 tris' once made a folder named 'tris' (the word filled out=); '2 mb' failed as a target."""
    rc = R()
    p, _ = rc.bind(rc.get_recipe(name), values)
    assert {k: p[k] for k in want} == want


def test_a_needed_text_is_never_taken_as_a_choice():
    rc = R()
    logo = rc.get_recipe("logo")
    p, _ = rc.bind(logo, "GOLD")                                  # was: 'needs <text>'
    assert (p["text"], p["style"]) == ("GOLD", "chrome")
    p, _ = rc.bind(logo, "NEON neon cyan")
    assert (p["text"], p["style"], p["color"]) == ("NEON", "neon", "cyan")
    p, _ = rc.bind(logo, "DROP neon")
    assert (p["text"], p["style"]) == ("DROP", "neon")


def test_shrink_reads_sizes_with_units(c3d, _isolated_data):
    import importlib.util
    spec = importlib.util.spec_from_file_location("shrink_recipe", os.path.join(R().BUILTIN_DIR, "shrink.py"))
    sh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sh)
    assert [sh.megabytes(v) for v in ("2", "2mb", "2 MB", "8MiB", "1.5gb")] == [2, 2, 2, 8, 1536]
    assert abs(sh.megabytes("512kb") - 0.5) < 1e-9
    with pytest.raises(ValueError):
        sh.megabytes("two")
    dense_rock(c3d, segs=96, levels=1)
    out = ok(c3d("recipe shrink rock 200 kb"))
    assert os.path.getsize(os.path.join(out_dir(_isolated_data), "rock__mesh.glb")) <= 200 * 1024, out[-1]["message"]


def test_photo_points_finds_a_photo_named_without_its_extension(c3d, tmp_path, fake_depth, _isolated_data):
    photo_png(tmp_path / "kitty.png")
    ok(c3d("recipe photo-points kitty 2000 points detail=draft"))
    assert os.path.isfile(os.path.join(out_dir(_isolated_data), "kitty__points.ply"))


def test_mixxer_ready_ends_exactly_on_the_floor_at_its_size(c3d, _isolated_data):
    """Decimating moves vertices, so it runs before centre / ground / fit."""
    dense_rock(c3d, "rock", segs=128, levels=1)
    out = ok(c3d("recipe mixxer-ready rock verts=3000 size=1.5"))
    steps = [ln.split(". ", 1)[1].split()[0] for ln in out[-1]["message"].splitlines()[1:] if ". " in ln[:4]]
    assert steps.index("decimate") < steps.index("center") < steps.index("ground") < steps.index("fit")
    sc = c3d.load()
    lo, hi = sc.bounds(sc.objects["rock"])
    assert sc.objects["rock"].data.n_verts <= 3000
    assert abs((hi - lo).max() - 1.5) < 1e-5 and abs(lo[2]) < 1e-5
    assert abs(lo[0] + hi[0]) < 1e-4 and abs(lo[1] + hi[1]) < 1e-4


def test_mixxer_ready_grounds_a_model_that_rests_on_another(c3d, _isolated_data):
    """ground leaves a part resting on another object unless --force; a Mixxer file must stand on z=0, so the
    recipe grounds with --force."""
    ok(c3d("add cube stand 2; add sphere ball 1 --onto stand"))
    out = ok(c3d("recipe mixxer-ready ball verts=3000 size=1"))
    assert "ground ball: bottom at z=0" in out[-1]["message"], out[-1]["message"]
    sc = c3d.load()
    lo, hi = sc.bounds(sc.objects["ball"])
    assert abs(lo[2]) < 1e-5 and abs((hi - lo).max() - 1) < 1e-5


def test_a_py_recipe_error_after_its_steps_leaves_the_scene_as_it_was(c3d, tmp_path, monkeypatch):
    rc = R()
    ok(c3d("add cube box 1"))
    before = open(c3d.scene_path, "rb").read()
    d = tmp_path / "builtin"
    d.mkdir()
    (d / "half.py").write_text("# half: scales, then gives up\n# param: file  the object\n# example: recipe half box\n"
                               "from chimera3d.registry import C3DError\n\n\ndef run(r, p):\n"
                               "    r.run('scale box 2')\n"
                               "    raise C3DError('recipe half: gave up. try: scale box 2')\n")
    monkeypatch.setattr(rc, "BUILTIN_DIR", str(d))
    good, out = c3d("recipe half box")
    msg = out[-1]["message"]
    assert not good and "recipe half: gave up" in msg and "the scene is as it was before the recipe" in msg
    assert open(c3d.scene_path, "rb").read() == before


def test_the_mixxer_loader_packs_the_picture_it_loaded(tmp_path, monkeypatch):
    """The written loader run with stand-ins for bpy and Mixxer's kit: it finds the kit, puts on Memory Scan,
    loads both files and packs the picture it loaded, also when an older picture already has that name
    (Blender then names the new one '<name>.001'; the loader once packed the old one)."""
    import importlib.util
    import runpy
    import types
    spec = importlib.util.spec_from_file_location("p2m_recipe", os.path.join(R().BUILTIN_DIR, "photo_to_mixxer.py"))
    p2m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p2m)
    job = tmp_path / "Extreme SSD" / "job"
    job.mkdir(parents=True)
    for f in ("cat__mesh.glb", "cat__photo.png"):
        (job / f).write_bytes(b"x")
    loader = job / "cat__load_in_mixxer.py"
    loader.write_text(p2m.LOADER.format(slug="cat", folder=str(job), mesh="cat__mesh.glb", photo="cat__photo.png"))
    home = tmp_path / "Mixxer"
    (home / "agent").mkdir(parents=True)
    (home / "agent" / "mixxer_kit.py").write_text(
        "def put_on(key):\n    return {'put_on': True, 'key': key, 'label': 'Memory Scan'}\n"
        "def _op(op, *args, **kw):\n    return sorted(op(*args, **kw))\n"
        "def visualizers():\n    return [{'name': 'MX_Point Scan'}]\n")

    class Img:
        def __init__(self, name, path):
            self.name, self.filepath, self.packed_file = name, path, None

        def pack(self):
            self.packed_file = b"packed"

    images, calls = [], []

    def load_model(ctx, filepath=""):
        calls.append(("model", ctx, filepath))
        return {"FINISHED"}

    def load_picture(ctx, filepath=""):
        calls.append(("picture", ctx, filepath))
        name = os.path.basename(filepath)
        images.append(Img(name + ".001" if any(i.name == name for i in images) else name, filepath))
        return {"FINISHED"}

    old = Img("cat__photo.png", str(tmp_path / "old" / "cat__photo.png"))
    images.append(old)
    bpy = types.SimpleNamespace(data=types.SimpleNamespace(images=images),
                                ops=types.SimpleNamespace(mixxer=types.SimpleNamespace(load_model=load_model,
                                                                                       load_picture=load_picture)),
                                path=types.SimpleNamespace(abspath=lambda p: p))
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("MIXXER_HOME", str(home))
    try:
        res = runpy.run_path(str(loader))["result"]
    finally:
        sys.modules.pop("mixxer_kit", None)
    assert res["model"] == ["FINISHED"] and res["picture"] == ["FINISHED"] and res["picture_packed"] is True
    assert calls == [("model", "EXEC_DEFAULT", str(job / "cat__mesh.glb")),
                     ("picture", "EXEC_DEFAULT", str(job / "cat__photo.png"))]
    assert images[-1].name == "cat__photo.png.001" and images[-1].packed_file and old.packed_file is None


def test_an_option_inside_another_is_read_as_meant():
    """qwen3.5:2b wrote options 'mb=target=mixxer' twice and stopped on the same error."""
    rc = R()
    p, notes = rc.bind(rc.get_recipe("shrink"), "statue.glb mb=target=mixxer")
    assert (p["target"], p["mb"]) == ("mixxer", "8") and notes == ["read 'mb=target=mixxer' as target=mixxer"]
    p, notes = rc.bind(rc.get_recipe("logo"), "text=E=MC2")                 # (E is no option: the words stay)
    assert p["text"] == "E=MC2" and not notes


def test_a_ship_folder_outside_the_data_folder_loses_the_macos_sidecars(c3d, tmp_path):
    """On an exFAT drive macOS writes '._<name>' beside every file and folder; inside the data folder the command
    layer removes them, and a recipe now removes the ones of what it wrote anywhere (real AppleDouble only)."""
    from chimera3d.config import APPLEDOUBLE_MAGIC
    ship = tmp_path / "ship"
    ship.mkdir()
    (ship / "._a b").write_bytes(APPLEDOUBLE_MAGIC + b"x" * 60)        # for the folder 'a b' the recipe makes
    out = ship / "a b" / "c"
    ok(c3d(f'recipe logo HI "out={out}"'))
    assert (out / "logo.glb").is_file() and not (ship / "._a b").exists()
    (out / "._logo.glb").write_bytes(APPLEDOUBLE_MAGIC + b"x" * 60)
    (out / "._notes").write_bytes(b"not an AppleDouble file")
    ok(c3d(f'recipe logo HO "out={out}"'))
    assert not (out / "._logo.glb").exists() and (out / "._notes").exists()


def test_an_out_folder_in_new_folders_with_spaces(tmp_path):
    rc = R()
    img = tmp_path / "cat.jpg"
    img.write_bytes(b"x")
    rec = rc.get_recipe("photo-to-mixxer")
    p, _ = rc.bind(rec, f"{img} out={tmp_path}/my jobs/cat one detail=draft")
    assert (p["out"], p["detail"]) == (f"{tmp_path}/my jobs/cat one", "draft")
    p, _ = rc.bind(rec, f"out={tmp_path}/new jobs {img}")              # a file after it is a value of its own
    assert (p["out"], p["image"]) == (f"{tmp_path}/new jobs", str(img))


# ---------------------------------------------------------------- phase 3 fixes

def test_k33_recipe_values_reach_the_recipe_as_typed(tmp_path, fake_depth, _isolated_data, monkeypatch, capsys):
    """K33: the recipe command's values are a 'rest' arg: '--style neon' is the recipe's option (it was an
    'unknown option' of the recipe command), and a quoted path with spaces stays one value. key=value still works."""
    R()
    from chimera3d import cli
    from chimera3d import registry as REG
    kw = REG.parse(REG.COMMANDS["recipe"], ["logo", "DROP", "--style", "neon"], None)
    assert REG.split_line(kw["values"]) == ["DROP", "--style", "neon"]
    scene = str(tmp_path / "k33.c3d")
    assert cli.main(["--scene", scene, "recipe", "logo", "DROP", "--style", "neon"]) == 0, capsys.readouterr().out
    sc = Scene.load(scene)
    assert sc.materials[sc.objects["logo"].materials[0]].preset == "neon"
    assert cli.main(["--scene", scene, "recipe", "logo", "DROP", "style=gold", "color=white"]) == 0
    sc = Scene.load(scene)
    assert sc.materials[sc.objects["logo"].materials[0]].preset == "gold"
    d = tmp_path / "my photos"
    d.mkdir()
    photo_png(d / "my photo.png")
    monkeypatch.chdir(d)
    assert cli.main(["--scene", scene, "recipe", "photo-points", "my photo.png", "detail=draft"]) == 0, \
        capsys.readouterr().out
    assert os.path.isfile(os.path.join(out_dir(_isolated_data), "my_photo__points.ply"))
    assert cli.main(["--scene", scene, "recipe", "photo-points", str(d / "my photo"), "--detail", "draft"]) == 0


def test_a_photo_path_with_spaces_and_no_extension(c3d, tmp_path, fake_depth, _isolated_data):
    """'recipe photo-points <dir>/ph sp/cat detail=draft' said 'file not found: <dir>/ph' (quoted or not)."""
    d = tmp_path / "ph sp"
    d.mkdir()
    photo_png(d / "cat.png")
    ok(c3d(f"recipe photo-points {d}/cat detail=draft"))                   # unquoted, as 'c3d do' gets it
    ok(c3d(f'recipe photo-points "{d}/cat" detail=draft'))
    names = sorted(os.listdir(out_dir(_isolated_data)))
    assert "cat__points.ply" in names and "cat2__points.ply" in names, names
    rc = R()
    p, _ = rc.bind(rc.get_recipe("photo-points"), f"{d}/cat detail=draft")
    assert p["image"] == f"{d}/cat" and p["detail"] == "draft"


def test_photo_to_mixxer_ships_spz_and_points_for_the_extension(c3d, tmp_path, fake_depth, _isolated_data):
    """Splats shipped as a 3DGS PLY by default (10.3 MB against 1.2 MB as SPZ), and the ship list sent points to
    Blender's own PLY import, which gives loose vertices that render nothing."""
    rc = R()
    assert rc.get_recipe("photo-to-mixxer").param("splat").default == "spz"
    assert rc.get_recipe("photo-splats").param("format").default == "spz"
    img = photo_png(tmp_path / "cat.png")
    out = ok(c3d(f'recipe photo-to-mixxer "{img}" detail=draft'))
    msg = out[-1]["message"]
    assert "cat__splat.spz" in msg and "Stanford PLY" not in msg
    assert "cat__points.ply" in msg and "Chimera Splat > Import Point Cloud (Blender's own PLY import" in msg


def test_photo_to_mixxer_again_with_the_other_splat_format_leaves_no_old_splat(c3d, tmp_path, fake_depth,
                                                                              _isolated_data):
    """A second run with splat=spz left the first run's 5.8 MB __splat.ply in the folder you send."""
    img = photo_png(tmp_path / "cat.png")
    ok(c3d(f'recipe photo-to-mixxer "{img}" detail=draft splat=ply'))
    job = os.path.join(out_dir(_isolated_data), "cat")
    assert "cat__splat.ply" in os.listdir(job)
    out = ok(c3d(f'new; recipe photo-to-mixxer "{img}" detail=draft splat=spz'))
    names = sorted(os.listdir(job))
    assert "cat__splat.spz" in names and "cat__splat.ply" not in names, names
    assert "removed cat__splat.ply of an earlier run (this run wrote .spz)" in out[-1]["message"]
    with open(os.path.join(job, "cat__notes.txt"), "w") as fh:                  # not ours: named, never removed
        fh.write("x")
    out = ok(c3d(f'new; recipe photo-to-mixxer "{img}" detail=draft splat=ply'))
    names = sorted(os.listdir(job))
    assert "cat__splat.ply" in names and "cat__splat.spz" not in names and "cat__notes.txt" in names
    assert "also in the folder, from an earlier run (not in the list above): cat__notes.txt" in out[-1]["message"]


# ---------------------------------------------------------------- K35: the docs' examples run as written

SKIP_DOC = ("agent", "models fetch")               # Ollama / a download: run by hand (docs/agent-eval.md)


def _doc_commands(text, inline_any=False):
    """The command examples of a doc: lines of code blocks that start with './c3d ' or 'c3d ' (a trailing '# note'
    or a two-space description dropped), inline `c3d ...` and `recipe ...`, and with inline_any=True any inline
    `<command> <args>` (AGENTS.md's rules: `decimate rock 5000`). Usage lines (<x>, [x], ...) are left out."""
    from chimera3d.registry import lookup
    out = []
    for raw in text.splitlines():
        t = raw.strip()
        for pre in ("./c3d ", "c3d "):
            if t.startswith(pre) and raw.startswith("    "):
                out.append(re.split(r"\s{2,}", t[len(pre):])[0])
    for m in re.finditer(r"`(?:\./)?c3d ([^`]+)`|`(recipe [a-z][^`]*)`", text):
        out.append(m.group(1) or m.group(2))
    if inline_any:
        for m in re.finditer(r"`([a-z][a-z-]* [^`]+)`", text):
            if lookup(m.group(1).split()[0]) is not None:
                out.append(m.group(1))
    keep = []
    for c in out:
        c = c.strip()
        if not c or any(x in c for x in ("<", "[--", "...", "..", '"a; b"')) or c.startswith(SKIP_DOC) or c in keep:
            continue
        keep.append(c)
    return keep


@pytest.fixture
def doc_world(tmp_path, fake_depth, monkeypatch, _isolated_data):
    """A folder with the files the docs' examples name, and a scene with the objects they name."""
    from chimera3d import cli
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    scene = str(work / "base.c3d")

    def c(line, sc=scene):
        import shlex
        return cli.main(shlex.split(line) + ["--scene", sc, "--quiet"])

    assert c("add sphere rock 1 --segments 64") == 0 and c("subdivide rock 1") == 0 and c("noise rock 0.03") == 0
    assert c(f"export {work / 'rock.glb'} --obj rock") == 0
    assert c("add cone statue --radius 0.3 --height 1.8 --at 3,0,0") == 0
    assert c(f"export {work / 'statue.glb'} --obj statue") == 0
    assert c("rotate statue x -90") == 0 and c("apply statue") == 0             # lies on its back: Y-up
    assert c("cammove orbit --bars 2") == 0                                     # (for camexport)
    for name in ("cat.jpg", "photo.png", "test_photo.png"):
        photo_png(work / name)
    (tmp_path / "Extreme SSD" / "photos").mkdir(parents=True)
    photo_png(tmp_path / "Extreme SSD" / "photos" / "cat.jpg")
    return {"work": work, "scene": scene, "c": c, "tmp": tmp_path, "data": _isolated_data}


def _run_doc_line(w, line, n, capsys):
    import shutil
    line = line.replace("/Volumes/Extreme SSD/photos/", f"{w['tmp']}/Extreme SSD/photos/")
    sc = str(w["work"] / f"s{n}.c3d")
    shutil.copy(w["scene"], sc)
    capsys.readouterr()
    code = w["c"](line, sc)
    out = capsys.readouterr().out
    return code, out


def test_k35_readme_examples_run_as_written(doc_world, capsys):
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as fh:
        text = fh.read()
    cmds = _doc_commands(text)
    for need in ("help decimate", "import rock.glb", "decimate rock 5000", "fit rock 2 height", "export rock mixxer",
                 "recipe photo-to-mixxer cat.jpg", "undo", "recipe logo DROP --style neon", "doctor --tidy"):
        assert need in cmds, (need, cmds)
    w = doc_world
    for n, line in enumerate(cmds):
        if line == "undo":                               # (needs a step before it: the quick start below)
            continue
        code, out = _run_doc_line(w, line, n, capsys)
        assert code == 0, (line, out[-800:])
    seq = str(w["work"] / "seq.c3d")                     # the quick start in one scene, in its order
    quick = text.split("## Quick start", 1)[1].split("##", 1)[0]
    for line in _doc_commands(quick):
        assert w["c"](line, seq) == 0, (line, capsys.readouterr().out[-800:])
    from chimera3d import run
    ok_, results = run("import rock.glb; decimate rock 0.3; export rock mixxer", scene=str(w["work"] / "job.c3d"))
    assert ok_, results[-1]["message"]


def test_k35_agents_md_examples_run_as_written(doc_world, capsys):
    with open(os.path.join(ROOT, "docs", "AGENTS.md"), encoding="utf-8") as fh:
        text = fh.read()
    cmds = _doc_commands(text, inline_any=True)
    for need in ("decimate rock 5000", "fit rock 2", "scale rock 0.5", "export rock mixxer",
                 "recipe logo DROP style=neon color=hotpink", "recipe logo DROP style=neon"):
        assert need in cmds, (need, cmds)
    w = doc_world
    for n, line in enumerate(cmds):
        code, out = _run_doc_line(w, line, n, capsys)
        assert code == 0, (line, out[-800:])
    ex = text.split("## Examples", 1)[1]                 # each example in one scene, in its order
    ran = []
    for k, block in enumerate(re.split(r'\n"', ex)):
        sc = str(w["work"] / f"ex{k}.c3d")
        import shutil
        shutil.copy(w["scene"], sc)
        for line in [ln.strip() for ln in block.splitlines() if ln.startswith("    ") and ln.strip()]:
            assert w["c"](line, sc) == 0, (line, capsys.readouterr().out[-800:])
            ran.append(line)
    for need in ("decimate rock 5000", "fit rock 2 height", "export rock mixxer", "material logo neon hotpink",
                 "recipe photo-to-mixxer photo.png", "upaxis statue y", "cammove slingshot --bpm 128 --bars 8"):
        assert need in ran, (need, ran)
    sc = Scene.load(str(w["work"] / f"ex{k}.c3d"))         # the last: the statue stands upright on the floor
    lo, hi = sc.bounds(sc.objects["statue"])
    assert abs(lo[2]) < 1e-3 and (hi - lo)[2] > 1.7


def test_k35_recipes_md_examples_run_as_written(doc_world, capsys):
    with open(os.path.join(ROOT, "docs", "RECIPES.md"), encoding="utf-8") as fh:
        text = fh.read()
    cmds = _doc_commands(text)
    for need in ("recipes", "recipes photo-to-mixxer", "recipe logo DROP --style neon", "recipe mixxer-ready statue.glb",
                 "recipe mixxer-ready rock size=3 verts=30000", "recipe showcase slingshot 128 8",
                 "recipe lowpoly rock 1500 tris", "recipe shrink rock 2 mb", "recipe logo HELLO WORLD neon cyan",
                 'recipe photo-to-mixxer "/Volumes/Extreme SSD/photos/cat.jpg" detail=high splat=ply'):
        assert need in cmds, (need, cmds)
    w = doc_world
    for n, line in enumerate(cmds):
        code, out = _run_doc_line(w, line, n, capsys)
        assert code == 0, (line, out[-800:])
    block = text[text.index("    # red-box:"):]                 # 'Writing your own': the red-box recipe, twice
    block = block[:block.index("\n\n")]
    rdir = os.path.join(str(w["data"]), "recipes")
    os.makedirs(rdir, exist_ok=True)
    with open(os.path.join(rdir, "red-box.c3d"), "w") as fh:
        fh.write("\n".join(ln[4:] for ln in block.splitlines()) + "\n")
    sc = str(w["work"] / "rb.c3d")
    assert w["c"]("new", sc) == 0
    assert w["c"]("recipe red-box 1 matte", sc) == 0 and w["c"]("recipe red-box 3 metal", sc) == 0
    s = Scene.load(sc)
    sizes = sorted(round(float((s.bounds(o)[1] - s.bounds(o)[0])[0]), 3) for o in s.objects.values())
    assert sizes == [1.0, 3.0]
    presets = sorted(s.materials[o.materials[0]].preset for o in s.objects.values())
    assert presets == ["matte", "metal"]
    outs = sorted(os.listdir(os.path.join(str(w["data"]), "out")))
    assert any(f.startswith("red-box.") for f in outs) and any(f.startswith("red-box2.") for f in outs), outs


# ---------------------------------------------------------------- the sweep

def test_photo_to_mixxer_preview_shows_only_its_own_objects(c3d, tmp_path, fake_depth, _isolated_data):
    """The shipped __preview.png drew every object in the scene (an earlier run's figure, tree and rock stood in the
    room); the others are hidden while it is drawn, then shown again."""
    img = photo_png(tmp_path / "cat.png")
    ok(c3d("add cube crate 1 --at 5,5,0; add sphere moon 1 --at -5,5,0; hide moon"))
    out = ok(c3d(f'recipe photo-to-mixxer "{img}" detail=draft'))
    msg = out[-1]["message"]
    assert "the preview shows cat's files only (1 other object in the scene left out of it)" in msg
    sc = c3d.load()
    assert sc.objects["crate"].visible and not sc.objects["moon"].visible      # (as they were)
    out = ok(c3d(f'new; recipe photo-to-mixxer "{img}" detail=draft'))
    assert "left out of it" not in out[-1]["message"]


def test_mixxer_ready_and_shrink_name_a_file_of_parts_after_the_file(c3d, tmp_path, _isolated_data):
    """statue_on_base.glb (two meshes) became base__mesh.glb: joined parts are named after the file now."""
    ok(c3d(f'add cube base 2,2,0.3; add ico statue 1 --segments 3 --at 0,0,0.3; export "{tmp_path / "statue_on_base.glb"}"'))
    out = ok(c3d(f'new; recipe mixxer-ready "{tmp_path / "statue_on_base.glb"}"'))
    assert "join: 2 meshes -> statue_on_base" in out[-1]["message"]
    assert os.path.isfile(os.path.join(out_dir(_isolated_data), "statue_on_base__mesh.glb"))
    out = ok(c3d(f'new; recipe shrink "{tmp_path / "statue_on_base.glb"}" mb=1'))
    assert "-> statue_on_base" in out[-1]["message"]
    ok(c3d("new; add cube a 1; add sphere b 1 --at 2,0,0; recipe mixxer-ready all"))   # objects: the first's name
    assert "a" in c3d.load().objects


def test_the_mixxer_recipes_take_draco(c3d, monkeypatch, _isolated_data):
    """draco=yes adds --draco to their Mixxer export (io makes the Draco GLB through Blender when it is smaller)."""
    from chimera3d.ops import recipes as RC
    for name in ("photo-to-mixxer", "mixxer-ready", "shrink"):
        p = RC.get_recipe(name).param("draco")
        assert p is not None and p.choices == ["no", "yes"] and p.default == "no"
    seen = []
    from chimera3d.cli import Session
    orig = Session.run_line

    def spy(self, line):
        seen.append(line)
        if line.startswith("export ") and "--draco" in line:
            line = line.replace(" --draco", "")                # (no Blender run in a unit test)
        return orig(self, line)
    monkeypatch.setattr(Session, "run_line", spy)
    ok(c3d("add cube box 1; recipe mixxer-ready box draco=yes"))
    assert any(ln.startswith("export ") and ln.endswith("mixxer --obj box --draco") for ln in seen), seen
    seen.clear()
    ok(c3d("recipe shrink box mb=1 target=web draco=yes"))       # web: never Draco
    assert not any("--draco" in ln for ln in seen), seen


def test_a_missing_value_gets_the_line_to_type(c3d):
    """hydra (ring job): 'recipe logo style=gold color=yellow size=0.3' meant a gold ring, not words; the error
    gave an example without its own options. The example stays last: a line with nothing in its place
    ('recipe photo-points <image>') is no line to copy."""
    rc = R()
    logo = rc.get_recipe("logo")
    with pytest.raises(C3DError) as e:
        rc.bind(logo, "style=gold color=yellow size=0.3")
    msg = str(e.value)
    assert msg == ("recipe logo needs <text>: the words to make in 3D ('|' starts a new line), like: recipe logo "
                   "<text> style=gold color=yellow size=0.3. for a shape, not words: add <shape> <name>, then "
                   "material <name> gold. example: recipe logo DROP style=neon color=cyan")
    with pytest.raises(C3DError) as e:
        rc.bind(logo, "")
    assert str(e.value) == ("recipe logo needs <text>: the words to make in 3D ('|' starts a new line). for a "
                            "shape, not words: add <shape> <name>. example: recipe logo DROP style=neon color=cyan")
    good, out = c3d("recipe logo style=neon")
    assert not good and "needs <text>" in out[-1]["message"] and "then material <name> neon" in out[-1]["message"]
    good, out = c3d("recipe photo-points")
    assert not good and out[-1]["message"].endswith("recipe photo-points needs <image>: photo file: .jpg .png "
                                                    ".webp. example: recipe photo-points cat.jpg 100000")


# ---------------------------------------------------------------- bench R5: out=<file>
# qwen3:4b's 'recipe lowpoly crate tris=2000' wrote crate__lowpoly.glb, not the request's crate_low.glb, and
# 'out=crate_low.glb' made a folder of that name. A recipe that writes one model file now writes the file out= names.

def _no_folder_named(root, name):
    return not [d for d, subs, _ in os.walk(str(root)) if name in subs]


def test_out_names_the_file_a_one_file_recipe_writes(c3d, tmp_path, _isolated_data, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)                                   # (out=low.glb once made ./low.glb/, a folder)
    ok(c3d("add sphere crate 0.64 --segments 64"))
    out = ok(c3d("recipe lowpoly crate tris=500 out=low.glb"))
    low = os.path.join(out_dir(_isolated_data), "low.glb")
    msg = out[-1]["message"]
    assert os.path.isfile(low) and f"wrote {low}" in msg.splitlines(), msg
    assert _no_folder_named(tmp_path, "low.glb")
    assert not os.path.exists(os.path.join(out_dir(_isolated_data), "crate__lowpoly.glb"))
    files = out[-1]["files"]
    assert files[0] == low and any(f.endswith("_views.png") and os.sep + "renders" + os.sep in f for f in files)
    ok(c3d(f"new; import {low} x"))
    assert 300 <= c3d.load().objects["x"].data.n_faces <= 600
    ok(c3d("new; add sphere crate 0.64 --segments 64"))
    fixed = tmp_path / "a" / "fixed.glb"                      # (a full path: its new folder is made)
    out = ok(c3d(f"recipe fix crate out={fixed}"))
    assert fixed.is_file() and f"wrote {fixed}" in out[-1]["message"] and sorted(os.listdir(fixed.parent)) == \
        ["fixed.glb"]
    out = ok(c3d("recipe lowpoly crate 300"))                 # (no out=: its own name, and the answer names it)
    own = os.path.join(out_dir(_isolated_data), "crate__lowpoly.glb")
    assert os.path.isfile(own) and f"wrote {own}" in out[-1]["message"]


def test_a_recipe_of_several_parts_writes_them_into_the_one_file(c3d, tmp_path, _isolated_data):
    ok(c3d(f"add cube a 1; add sphere b 1 --at 2,0,0; export {tmp_path / 'parts.glb'}; new"))
    out = ok(c3d(f"recipe lowpoly {tmp_path / 'parts.glb'} 100 out=parts_low.glb"))
    assert sum(1 for ln in out[-1]["message"].splitlines() if "exported" in ln) == 1
    good, res = c3d(f"new; import {os.path.join(out_dir(_isolated_data), 'parts_low.glb')}")
    assert good and sorted(res[-1]["data"]["objects"]) == ["a", "b"], res[-1]["message"]


def test_logo_out_names_its_glb(c3d, _isolated_data):
    out = ok(c3d("recipe logo HI out=sign.glb"))
    sign = os.path.join(out_dir(_isolated_data), "sign.glb")
    assert os.path.isfile(sign) and f"wrote {sign}" in out[-1]["message"]
    assert not os.path.exists(os.path.join(out_dir(_isolated_data), "logo.glb"))


def test_a_recipe_that_writes_several_files_refuses_a_file_name(c3d, tmp_path, fake_depth, _isolated_data,
                                                                monkeypatch):
    """Refused before any step, with the line that writes the file; never a folder named like a file."""
    monkeypatch.chdir(tmp_path)
    photo_png(tmp_path / "cat.png")
    ok(c3d("add cube box 1"))
    before = open(c3d.scene_path, "rb").read()
    good, out = c3d("recipe photo-points cat.png out=cat.ply")
    assert not good and out[-1]["message"] == (
        "error: recipe photo-points: out= takes a folder here (it writes several files), and cat.ply is a file name. "
        "give a folder like out=~/Desktop/job, then: export cat.ply --obj cat")
    good, out = c3d("recipe mixxer-ready box out=box.glb")
    assert not good and out[-1]["message"] == (
        "error: recipe mixxer-ready: out= takes a folder here (it writes Mixxer's own file names, like "
        "box__mesh.glb), and box.glb is a file name. give a folder like out=~/Desktop/job, then: export box.glb "
        "--obj box")
    for line in ("recipe shrink box out=small.glb", "recipe photo-to-mixxer cat.png out=cat.glb",
                 "recipe mixxer-ready box out=shot.png"):
        good, out = c3d(line)
        assert not good and "out= takes a folder here" in out[-1]["message"], line
    good, out = c3d("recipe lowpoly box out=shot.png")            # (no model file: neither a folder nor a file)
    assert not good and out[-1]["message"].endswith("and shot.png is neither. give a folder like out=~/Desktop/job, "
                                                    "or a file like out=shot.glb")
    assert open(c3d.scene_path, "rb").read() == before
    for name in ("cat.ply", "box.glb", "small.glb", "cat.glb", "shot.png"):
        assert _no_folder_named(tmp_path, name) and not os.path.exists(os.path.join(out_dir(_isolated_data), name))
    job = tmp_path / "job"                                         # what the refusal says to do runs
    ok(c3d(f"recipe photo-points cat.png out={job}; export cat.ply --obj cat"))
    assert os.path.isfile(os.path.join(out_dir(_isolated_data), "cat.ply")) and (job / "cat__points.ply").is_file()


def test_out_file_exts_are_what_export_writes():
    rc = R()
    from chimera3d.ops.file_ops import FORMAT_CHOICES
    assert rc.OUT_FILE_EXTS == tuple("." + f for f in FORMAT_CHOICES if f != "auto")
    one = {n for n, r in rc.load_recipes().items() if rc.writes(r) == rc.ONE_FILE}
    assert one == {"fix", "logo", "lowpoly", "photo-splats"}
    assert rc.writes(rc.get_recipe("photo-points")) == "several files" and rc.writes(rc.get_recipe("preview")) == ""


# ---------------------------------------------------------------- review fixes: out= names a file
def test_a_format_chimera3d_cannot_write_is_never_made_a_folder(c3d, tmp_path, _isolated_data, monkeypatch):
    """out=crate.fbx made a folder crate.fbx/ (only the formats export writes counted as file names): a recipe that
    writes one model file writes crate.glb (export swaps such a format the same way), the others refuse it."""
    monkeypatch.chdir(tmp_path)
    ok(c3d("add cube box 1"))
    out = ok(c3d("recipe lowpoly box out=crate.fbx"))
    glb = os.path.join(out_dir(_isolated_data), "crate.glb")
    msg = out[-1]["message"]
    assert os.path.isfile(glb) and f"wrote {glb}" in msg.splitlines() and ".fbx cannot be written" in msg, msg
    ok(c3d(f"recipe fix box out={tmp_path / 'a' / 'fixed.usdz'}"))
    assert sorted(os.listdir(tmp_path / "a")) == ["fixed.glb"]
    ok(c3d("recipe logo HI out=sign.fbx"))
    assert os.path.isfile(os.path.join(out_dir(_isolated_data), "sign.glb"))
    before = open(c3d.scene_path, "rb").read()
    good, out = c3d("recipe mixxer-ready box out=crate.blend")
    assert not good and out[-1]["message"] == (
        "error: recipe mixxer-ready: out= takes a folder here (it writes Mixxer's own file names, like box__mesh.glb), "
        "and crate.blend is a file name. give a folder like out=~/Desktop/job, then: export crate.glb --obj box "
        "(.blend cannot be written)")
    assert open(c3d.scene_path, "rb").read() == before
    for name in ("crate.fbx", "fixed.usdz", "sign.fbx", "crate.blend"):
        assert _no_folder_named(tmp_path, name), name
    ok(c3d("export crate.glb --obj box"))                       # (what the refusal says runs)


def test_an_unquoted_out_file_in_a_folder_with_a_space(c3d, tmp_path):
    """'out=/Volumes/Extreme SSD/jobs/box_low.glb' typed without quotes: the file name ends that path (it stood alone
    as a value: "tris: 'SSD/jobs/box_low.glb' is not a number", and a folder named Extreme was left behind)."""
    ssd = tmp_path / "Extreme SSD"
    (ssd / "jobs").mkdir(parents=True)
    ok(c3d("add cube box 1"))
    out = ok(c3d(f"recipe lowpoly box out={ssd}/jobs/box_low.glb"))
    assert (ssd / "jobs" / "box_low.glb").is_file() and f"wrote {ssd}/jobs/box_low.glb" in out[-1]["message"]
    assert not (tmp_path / "Extreme").exists()
    rc = R()
    p, _ = rc.bind(rc.get_recipe("lowpoly"), f"box out={ssd}/jobs/box_low.glb tris=300")
    assert (p["out"], p["tris"]) == (f"{ssd}/jobs/box_low.glb", "300")
    img = tmp_path / "cat.jpg"                                  # (a file of its own after a new folder stays apart)
    img.write_bytes(b"x")
    p, _ = rc.bind(rc.get_recipe("photo-to-mixxer"), f"out={ssd}/new jobs {img}")
    assert (p["out"], p["image"]) == (f"{ssd}/new jobs", str(img))


def test_out_named_like_a_file_where_a_folder_is_stays_a_folder(c3d, _isolated_data):
    """out=old.glb where <data>/out/old.glb is a folder: export wrote its own name there in the smallest format
    (box.ply); that folder is the out folder now, and the recipe writes its own .glb into it."""
    old = os.path.join(out_dir(_isolated_data), "old.glb")
    os.makedirs(old)
    ok(c3d("add cube box 1"))
    out = ok(c3d("recipe lowpoly box out=old.glb"))
    got = os.path.join(old, "box__lowpoly.glb")
    msg = out[-1]["message"]
    assert os.listdir(old) == ["box__lowpoly.glb"] and f"wrote {got}" in msg and "out=old.glb is a folder" in msg
    ok(c3d("recipe logo HI out=old.glb"))
    assert sorted(os.listdir(old)) == ["box__lowpoly.glb", "logo.glb"]

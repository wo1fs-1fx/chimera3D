"""Command-layer tests for open / import / save / export / formats."""
import os

import numpy as np
import pytest

from chimera3d.io import load_file, save_file
from chimera3d.scene import C3DError, Mesh, Obj, Points, Scene


def _msg(results):
    return "\n".join(r["message"] for r in results)


def _write_box(path, name="box"):
    sc = Scene()
    pos = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], np.float32)
    col = np.array([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 1]], np.float32)
    sc.add(Obj(name=name, kind="mesh", data=Mesh(positions=pos, faces=[[0, 1, 2], [0, 2, 3]], colors=col)))
    return save_file(sc, str(path))["path"]


def _write_cloud(path, n=3000):
    sc = Scene()
    rng = np.random.default_rng(0)
    sc.add(Obj(name="cloud", kind="points", data=Points(positions=rng.normal(size=(n, 3)),
                                                         colors=np.concatenate([rng.uniform(0, 1, (n, 3)),
                                                                                np.ones((n, 1))], 1))))
    return save_file(sc, str(path))["path"]


def test_import_names_and_message(c3d, tmp_path):
    f = _write_box(tmp_path / "rock.glb", name="rock")
    ok, res = c3d(f"import {f}")
    assert ok, _msg(res)
    msg = res[0]["message"]
    assert msg.startswith("imported rock.glb as rock: mesh 2 tris") and "size 1.00x0.00x1.00 m" in msg
    ok, res = c3d(f"import {f} stone")
    assert ok and "as stone" in res[0]["message"]
    ok, res = c3d(f"import {f} stone")
    assert ok and "stone2" in _msg(res) and "was taken" in _msg(res)
    sc = c3d.load()
    assert set(sc.objects) == {"rock", "stone", "stone2"}
    assert sc.objects["rock"].data.colors is not None


def test_import_finds_near_misses(c3d, tmp_path, monkeypatch):
    _write_box(tmp_path / "Rock.glb")
    monkeypatch.chdir(tmp_path)
    ok, res = c3d("import rock")                    # no extension, wrong case
    assert ok, _msg(res)
    ok, res = c3d("import rokc.glb")
    assert not ok and "did you mean: Rock.glb" in _msg(res)
    ok, res = c3d("import /no/such/file.glb")
    assert not ok and "file not found" in _msg(res)


def test_import_finds_files_in_out_folder(c3d, tmp_path):
    from chimera3d import config
    _write_box(os.path.join(config.out_dir(), "made.glb"))
    ok, res = c3d("import made.glb")
    assert ok, _msg(res)


def test_open_replaces_scene_and_undo(c3d, tmp_path):
    a = _write_box(tmp_path / "a.glb", name="a")
    b = _write_cloud(tmp_path / "b.ply")
    assert c3d(f"import {a}")[0]
    ok, res = c3d(f"open {b}")
    assert ok and res[0]["message"].startswith("opened b.ply as b: 3,000 points")
    assert list(c3d.load().objects) == ["b"]
    ok, res = c3d("undo")
    assert ok and list(c3d.load().objects) == ["a"]


def test_open_3dgs_frame_flag(c3d, tmp_path):
    from chimera3d.scene import Splats
    sc = Scene()
    sc.add(Obj(name="gs", kind="splats", data=Splats(positions=[[0, 1, 2]], scales=[[0.1, 0.1, 0.1]],
                                                      rotations=[[1, 0, 0, 0]], colors=[[0.5, 0.5, 0.5]],
                                                      opacities=[0.9])))
    f = save_file(sc, str(tmp_path / "gs.ply"), frame="zup")["path"]
    ok, _ = c3d(f"open {f} --frame opencv")         # force the other reading
    p = c3d.load().objects["gs"].data.positions[0]
    assert np.allclose(p, [0, 2, -1])
    ok, _ = c3d(f"open {f}")                        # auto: our header comment says Z-up
    assert np.allclose(c3d.load().objects["gs"].data.positions[0], [0, 1, 2])


def test_import_errors_are_short_and_helpful(c3d, tmp_path):
    (tmp_path / "junk.glb").write_bytes(b"glTF" + os.urandom(100))
    ok, res = c3d(f"import {tmp_path / 'junk.glb'}")
    assert not ok and "error:" in _msg(res) and "Traceback" not in _msg(res)
    (tmp_path / "m.fbx").write_bytes(b"Kaydara FBX Binary")
    ok, res = c3d(f"import {tmp_path / 'm.fbx'}")
    assert not ok and ".glb" in _msg(res)


def test_export_default_folder_and_name(c3d, tmp_path):
    from chimera3d import config
    f = _write_box(tmp_path / "rock.glb", name="rock")
    assert c3d(f"import {f}")[0]
    ok, res = c3d("export")
    assert ok, _msg(res)
    r = res[0]
    assert r["data"]["path"] == os.path.join(config.out_dir(), "rock.glb") or r["data"]["path"].endswith("rock.ply")
    assert os.path.dirname(r["files"][0]) == config.out_dir()
    assert "exported rock for blender" in r["message"] and "smallest of" in r["message"]
    assert "--draco" in r["message"]


def test_export_mixxer_target(c3d, tmp_path):
    from chimera3d import config
    f = _write_cloud(tmp_path / "scan.ply", n=30000)
    assert c3d(f"import {f}")[0]
    ok, res = c3d("export --target mixxer")
    assert ok, _msg(res)
    r = res[0]
    assert r["files"][0] == os.path.join(config.out_dir(), "scan__mesh.glb")
    assert "thinned to" in r["message"] and "uint16 indices" in r["message"]
    m = load_file(r["files"][0])
    o = list(m.objects.values())[0]
    assert o.kind == "mesh" and o.data.n_verts <= 65535


def test_export_object_name_near_miss_and_obj_flag(c3d, tmp_path):
    a = _write_box(tmp_path / "a.glb", name="a")
    b = _write_cloud(tmp_path / "b.ply", n=100)
    assert c3d(f"import {a}; import {b}")[0]
    ok, res = c3d("export a")                       # 'a' is an object, not a file name
    assert ok and res[0]["message"].startswith("exported a for blender")
    out = res[0]["files"][0]
    assert list(load_file(out).objects) == ["a"]
    ok, res = c3d("export all")                     # for Blender: the mesh, and the points in a PLY of their own
    files = res[0]["files"]
    assert ok and len(files) == 2 and files[1].endswith("__points.ply") and not any("all." in f for f in files)
    assert sum(len(load_file(f).objects) for f in files) == 2
    ok, res = c3d(f"export {tmp_path / 'only_b.glb'} --obj b")
    assert ok and list(load_file(res[0]["files"][0]).objects) == ["b"]


def test_export_explicit_format_and_extension(c3d, tmp_path):
    f = _write_box(tmp_path / "rock.glb", name="rock")
    assert c3d(f"import {f}")[0]
    ok, res = c3d(f"export {tmp_path / 'r.obj'}")
    assert ok and res[0]["message"].startswith("exported rock for blender: obj")
    assert os.path.isfile(tmp_path / "r.obj")
    ok, res = c3d(f"export {tmp_path / 'r2.glb'} --format stl")
    assert ok and os.path.isfile(tmp_path / "r2.stl")
    ok, res = c3d(f"export {tmp_path / 'r3'} --format plyy")            # near-miss choice
    assert ok and os.path.isfile(tmp_path / "r3.ply")
    ok, res = c3d(f"export {tmp_path / 'x.spz'} --target mixxer")         # Mixxer takes GLB: a note, and a GLB
    assert ok and res[0]["files"] == [str(tmp_path / "x__mesh.glb")] and "Mixxer takes GLB" in _msg(res)


def test_export_splats_two_files_for_mixed_scene(c3d, tmp_path):
    from chimera3d.scene import Splats
    sc = Scene()
    rng = np.random.default_rng(0)
    n = 200
    sc.add(Obj(name="gs", kind="splats", data=Splats(positions=rng.normal(size=(n, 3)), scales=np.full((n, 3), 0.01),
                                                      rotations=np.tile([1, 0, 0, 0], (n, 1)),
                                                      colors=rng.uniform(0, 1, (n, 3)), opacities=np.full(n, 0.8))))
    f = save_file(sc, str(tmp_path / "gs.spz"))["path"]
    g = _write_box(tmp_path / "box.glb")
    assert c3d(f"import {f}; import {g}")[0]
    ok, res = c3d(f"export {tmp_path / 'both'}")
    assert ok, _msg(res)
    files = res[0]["files"]
    assert files[0].endswith(("both.glb", "both.ply")) and files[1].endswith("both__splats.spz")
    assert "spz" in res[0]["message"] and len(res[0]["message"].splitlines()) <= 4


def test_save_copy(c3d, tmp_path):
    f = _write_box(tmp_path / "rock.glb", name="rock")
    assert c3d(f"import {f}")[0]
    ok, res = c3d(f"save {tmp_path / 'copy'}")
    assert ok and res[0]["message"].startswith("saved a copy: 1 objects")
    assert os.path.isfile(tmp_path / "copy.c3d")
    assert list(Scene.load(str(tmp_path / "copy.c3d")).objects) == ["rock"]
    ok, res = c3d("save")
    assert ok and os.path.isfile(res[0]["files"][0])
    ok, res = c3d(f"save {tmp_path / 'as.glb'}")      # near-miss: save to a mesh format
    assert ok and "save writes .c3d" in res[0]["message"] and os.path.isfile(tmp_path / "as.glb")
    ok, res = c3d(f"save {c3d.scene_path}")
    assert not ok and "working scene" in _msg(res)


def test_formats_and_help(c3d):
    ok, res = c3d("formats")
    assert ok
    lines = res[0]["message"].splitlines()
    assert lines[0].startswith("glb") and any(ln.startswith("spz") for ln in lines)
    assert all(len(ln) <= 100 for ln in lines)
    from chimera3d.registry import COMMANDS
    for name in ("open", "import", "save", "export", "formats"):
        c = COMMANDS[name]
        assert len(c.summary) <= 60 and c.example
        args = [a for a in c.args if not a.flag]
        assert all(not a.required for a in args[1:])          # positionals first, optional ones have defaults
    ok, res = c3d("help export")
    assert ok and "[blender|mixxer|web]" in res[0]["message"] and "target:" in res[0]["message"]


def test_export_empty_scene_error(c3d):
    ok, res = c3d("export")
    assert not ok and "nothing to export" in _msg(res)


# --------------------------------------------------------------------------
# review regressions
# --------------------------------------------------------------------------

def test_export_target_and_format_words_are_understood(c3d, tmp_path):
    from chimera3d import config
    a = _write_box(tmp_path / "a.glb", name="a")
    b = _write_box(tmp_path / "b.glb", name="b")
    assert c3d(f"import {a}; import {b}")[0]
    ok, res = c3d("export mixxer")                  # was: a Blender GLB named mixxer.glb
    assert ok and "for mixxer" in res[0]["message"] and res[0]["files"][0].endswith("__mesh.glb")
    ok, res = c3d("export a mixxer")                # was: "unexpected 'mixxer'"
    assert ok and res[0]["files"][0] == os.path.join(config.out_dir(), "a__mesh.glb")
    ok, res = c3d("export a --target web")          # the flag form still works
    assert ok and res[0]["files"][0].endswith("a__web.glb")
    ok, res = c3d("export ply")                     # a bare format word
    assert ok and res[0]["files"][0].endswith(".ply") and "ply.ply" not in res[0]["files"][0]


def test_export_and_save_into_a_folder(c3d, tmp_path):
    f = _write_box(tmp_path / "rock.glb", name="rock")
    assert c3d(f"import {f}")[0]
    out = tmp_path / "outdir"
    out.mkdir()
    ok, res = c3d(f"export {out}")                  # was: wrote outdir.glb next to the folder
    assert ok and os.path.dirname(res[0]["files"][0]) == str(out)
    ok, res = c3d(f"export {tmp_path / 'newdir'}/")
    assert ok and os.path.dirname(res[0]["files"][0]) == str(tmp_path / "newdir")
    ok, res = c3d(f"save {out}")
    assert ok and res[0]["files"][0] == str(out / "scene.c3d")


def test_open_of_an_empty_file_keeps_the_scene(c3d, tmp_path):
    f = _write_box(tmp_path / "rock.glb", name="rock")
    assert c3d(f"import {f}")[0]
    import json
    (tmp_path / "lines.gltf").write_text(json.dumps({"asset": {"version": "2.0"}, "nodes": [], "scenes": [{"nodes": []}]}))
    ok, res = c3d(f"open {tmp_path / 'lines.gltf'}")
    assert not ok and "not changed" in _msg(res)    # was: the scene was replaced by an empty one
    assert list(c3d.load().objects) == ["rock"]


def test_import_retimes_a_camera_for_this_scene(c3d, tmp_path):
    from chimera3d.scene import Camera, CameraAnim
    sc = Scene(fps=30)
    n = 90
    sc.add(Obj(name="cam", kind="camera", data=Camera(anim=CameraAnim(
        positions=np.stack([np.linspace(0, 1, n), np.full(n, -5.0), np.ones(n)], 1),
        rotations=np.tile([1.0, 0, 0, 0], (n, 1)), lens_mm=np.full(n, 50.0)))))
    f = save_file(sc, str(tmp_path / "cam30.glb"))["path"]
    ok, res = c3d(f"import {f}")
    assert ok and "re-timed from 30 to 24 fps" in _msg(res)
    s = c3d.load()
    assert s.fps == 24 and s.objects["cam"].data.anim.n_frames == 72      # 3 s at 24 fps


def test_import_suggestions_compare_names_not_extensions(c3d, tmp_path, monkeypatch):
    _write_box(tmp_path / "rock.glb")
    _write_box(tmp_path / "tree.glb")
    monkeypatch.chdir(tmp_path)
    ok, res = c3d("import nothing.glb")
    assert not ok and "did you mean" not in _msg(res) and "looked in" in _msg(res)
    ok, res = c3d("import rokc.glb")
    assert not ok and "did you mean: rock.glb" in _msg(res)


def test_export_format_gltf_is_not_turned_into_glb(c3d, tmp_path):
    f = _write_box(tmp_path / "rock.glb", name="rock")
    assert c3d(f"import {f}")[0]
    ok, res = c3d(f"export {tmp_path / 'r'} --format gltf")     # was: fuzzy-matched to glb
    assert ok and res[0]["files"][0].endswith("r.gltf")


def _photo_scene_file(path):
    """A photo mesh like 'photo' makes: unlit textured material that replaces the vertex colours."""
    import io as _io
    from PIL import Image
    from chimera3d.scene import Material
    sc = Scene()
    buf = _io.BytesIO()
    Image.new("RGBA", (8, 4), (200, 100, 50, 255)).save(buf, format="PNG")
    sc.images["cat_photo"] = (buf.getvalue(), "image/png")
    sc.materials["cat_photo"] = Material(name="cat_photo", color=(1, 1, 1, 1), preset="unlit",
                                         use_vertex_colors=False, texture="cat_photo")
    pos = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], np.float32)
    uv = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], np.float32)
    col = np.full((4, 4), 0.25, np.float32)
    sc.add(Obj(name="cat", kind="mesh", materials=["cat_photo"],
               data=Mesh(positions=pos, faces=[[0, 1, 2], [0, 2, 3]], colors=col, uvs=uv),
               meta={"photo": {"kind": "mesh", "image": "cat_photo"}}))
    sc.save(str(path))


def test_export_mixxer_writes_and_lists_the_photo(c3d, tmp_path):
    from chimera3d import config
    _photo_scene_file(c3d.scene_path)
    ok, res = c3d("export cat mixxer")
    assert ok, _msg(res)
    r = res[0]
    out = config.out_dir()
    assert r["files"] == [os.path.join(out, "cat__mesh.glb"), os.path.join(out, "cat__photo.png")]
    assert all(os.path.isfile(f) for f in r["files"])
    lines = r["message"].splitlines()
    assert lines[0].startswith("exported cat for mixxer: glb ")
    assert any(ln.strip().startswith("+ cat__photo.png") and "Your Picture" in ln for ln in lines)
    assert r["data"]["bytes"] == os.path.getsize(r["files"][0])          # the mesh, not mesh + picture
    m = list(load_file(r["files"][0]).objects.values())[0].data
    assert np.allclose(m.colors[:, :3], m.colors[0, :3])                 # the texture's colour everywhere
    from chimera3d.scene import srgb_to_linear
    assert np.abs(m.colors[:, :3] - srgb_to_linear(np.array([200, 100, 50]) / 255.0)).max() < 0.01  # the photo
    # an explicit format still writes the picture and names it, and the blender target never does
    ok, res = c3d(f"export {tmp_path / 'cat.ply'} mixxer")     # Mixxer takes GLB; a typed name keeps its naming
    assert ok and [os.path.basename(f) for f in res[0]["files"]] == ["cat__mesh.glb", "cat__photo.png"]
    assert "cat__photo.png" in res[0]["message"] and "Mixxer takes GLB: wrote .glb, not .ply" in res[0]["message"]
    ok, res = c3d(f"export {tmp_path / 'web'}/ web")
    assert ok and len(res[0]["files"]) == 1 and "photo" not in res[0]["message"]


def test_export_warns_when_a_file_is_too_big_for_chimera_or_mixxer(c3d, tmp_path, monkeypatch):
    from chimera3d.ops import file_ops as FO
    _write_box(tmp_path / "rock.glb", name="rock")
    ok, res = c3d(f"import {tmp_path / 'rock.glb'}")
    assert ok, _msg(res)
    ok, res = c3d(f"export {tmp_path / 'out'}/ mixxer")
    assert ok and "note:" not in res[0]["message"]                  # small files: no note
    monkeypatch.setattr(FO, "MIXXER_AIM", 100)
    ok, res = c3d(f"export {tmp_path / 'out'}/ mixxer")
    assert ok and res[0]["message"].splitlines()[-1].startswith("note: Mixxer works best under 8 MB")
    assert "decimate rock 0.5" in res[0]["message"]
    monkeypatch.setattr(FO, "CHIMERA_FILE_LIMIT", 100)
    for cmd in (f"export {tmp_path / 'out'}/ web", f"export {tmp_path / 'out' / 'r.obj'}"):
        ok, res = c3d(cmd)
        assert ok and "over what Chimera carries (32 MB a file)" in res[0]["message"], _msg(res)
        assert res[0]["message"].count("\n") <= 3


# --------------------------------------------------------------------------
# phase 3 fixes (fix-io)
# --------------------------------------------------------------------------

def _photo_like_scene(path, rng_seed=0):
    """A mesh with a photo, its points and its splats, as 'photo x.png all' leaves them."""
    from chimera3d.scene import Splats
    _photo_scene_file(path)
    sc = Scene.load(str(path))
    rng = np.random.default_rng(rng_seed)
    n = 3000
    sc.add(Obj(name="cat_points", kind="points", data=Points(positions=rng.normal(size=(n, 3)),
                                                              colors=np.concatenate([rng.random((n, 3)), np.ones((n, 1))], 1))))
    sc.add(Obj(name="cat_splats", kind="splats", data=Splats(
        positions=rng.normal(size=(n, 3)), scales=np.full((n, 3), 0.01), rotations=np.tile([1, 0, 0, 0], (n, 1)),
        colors=rng.random((n, 3)), opacities=np.full(n, 0.8))))
    sc.save(str(path))


def test_export_ball_glb_writes_a_glb(c3d):
    """K1: a format word in the target slot is the format (the registry reads it, the export writes it)."""
    assert c3d("add sphere ball")[0]
    ok, res = c3d("export ball glb")
    assert ok, _msg(res)
    assert res[0]["files"][0].endswith("ball.glb") and res[0]["data"]["format"] == "glb"
    assert list(load_file(res[0]["files"][0]).objects) == ["ball"]


def test_export_filler_words_are_no_file_name(c3d):
    """K9: 'export for mixxer' wrote for.glb; a lone filler word in the file slot means no file name."""
    from chimera3d import config
    from chimera3d.ops.file_ops import FILLER, export_cmd
    assert c3d("add cube box")[0]
    for line in ("export for mixxer", "export to mixxer", "export the mixxer", "export a mixxer"):
        ok, res = c3d(line)
        assert ok, _msg(res)
        assert res[0]["files"][0] == os.path.join(config.out_dir(), "box__mesh.glb"), line
    for line in ("export it", "export this", "export please"):
        ok, res = c3d(line)
        assert ok and res[0]["files"][0].startswith(os.path.join(config.out_dir(), "box.")), _msg(res)
    assert not any(f.split(".")[0] in FILLER for f in os.listdir(config.out_dir()))
    sc = c3d.load()
    for word in FILLER:                             # the word itself, as the parser hands it over
        res = export_cmd(sc, file=word, target="mixxer")
        assert res.files[0] == os.path.join(config.out_dir(), "box__mesh.glb")
        assert f"note: '{word}' is not a file name" in res.message


def test_export_object_to_target_reads_past_the_filler(c3d):
    """K9: 'export box to mixxer' works: the parser's second reading drops a connector word before a plain value
    (registry.CONNECTORS); 'the' before an object goes too."""
    from chimera3d import config
    assert c3d("add cube box; add cube ball --at 3,0,0")[0]
    for line in ("export box to mixxer", "export box for mixxer", "export the box for mixxer"):
        ok, res = c3d(line)
        assert ok and res[0]["files"][0] == os.path.join(config.out_dir(), "box__mesh.glb"), _msg(res)
    ok, res = c3d("export box as glb")
    assert ok and res[0]["files"][0] == os.path.join(config.out_dir(), "box.glb"), _msg(res)
    ok, res = c3d("export box as obj")
    assert ok and res[0]["files"][0] == os.path.join(config.out_dir(), "box.obj"), _msg(res)


def test_export_mixxer_writes_glb_only_and_keeps_its_naming(c3d, tmp_path):
    """K10: another format with target mixxer gets a note and a GLB; a typed name keeps the Mixxer naming
    (<name>__mesh.glb and <name>__photo.png)."""
    _photo_scene_file(c3d.scene_path)
    for fmt in ("gltf", "obj", "spz", "ply"):
        ok, res = c3d(f"export {tmp_path / 'a'} mixxer --format {fmt}")
        assert ok, _msg(res)
        assert res[0]["files"][0] == str(tmp_path / "a__mesh.glb")
        assert f"Mixxer takes GLB: wrote .glb, not .{fmt}" in res[0]["message"]
    ok, res = c3d(f"export {tmp_path / 'rock_mixxer'} mixxer --obj cat")
    assert ok and [os.path.basename(f) for f in res[0]["files"]] == ["rock_mixxer__mesh.glb", "rock_mixxer__photo.png"]
    doc_names = [o for o in load_file(res[0]["files"][0]).objects]
    assert doc_names == ["rock_mixxer"]                       # node C3D_rock_mixxer: the slug of the name
    ok, res = c3d(f"export {tmp_path / 'cat__mesh.glb'} mixxer")      # never cat__mesh__mesh.glb
    assert ok and res[0]["files"][0] == str(tmp_path / "cat__mesh.glb") and "Mixxer takes GLB" not in _msg(res)
    ok, res = c3d("export cat rock_mixxer mixxer")             # an object, then the name (the parser: --obj cat)
    assert ok and [os.path.basename(f) for f in res[0]["files"]] == ["rock_mixxer__mesh.glb",
                                                                      "rock_mixxer__photo.png"], _msg(res)


def test_export_mixxer_leaves_clouds_out_next_to_a_mesh(c3d, tmp_path):
    """K11: with meshes in the scene, 'export mixxer' writes the meshes only (a photo scene made a 129k-vertex
    uint32 GLB) and says which clouds stayed out; named clouds, or a scene with no mesh, become tiny triangles."""
    _photo_like_scene(c3d.scene_path)
    ok, res = c3d(f"export {tmp_path / 'all'}/ mixxer")
    assert ok, _msg(res)
    msg = res[0]["message"]
    assert "left out cat_points, cat_splats: Mixxer takes one mesh; export them for blender" in msg
    m = only_mesh(res[0]["files"][0])
    assert m.n_verts == 4 and m.n_faces == 2                  # the photo mesh alone
    assert os.path.basename(res[0]["files"][0]) == "cat__mesh.glb"
    ok, res = c3d(f"export {tmp_path / 'pts'}/ mixxer --obj cat_points")
    assert ok and "tiny triangles" in res[0]["message"] and "left out" not in res[0]["message"]
    ok, res = c3d("delete cat")
    assert ok, _msg(res)
    ok, res = c3d(f"export {tmp_path / 'clouds'}/ mixxer")     # no mesh: the clouds are what there is
    assert ok and "tiny triangles" in res[0]["message"] and "left out" not in res[0]["message"]


def only_mesh(path):
    objs = list(load_file(path).objects.values())
    assert len(objs) == 1 and objs[0].kind == "mesh"
    return objs[0].data


def test_export_for_blender_writes_points_beside_the_mesh(c3d, tmp_path):
    """Finding: points went into the Blender GLB as a vertex-only mesh Blender cannot render; they now get
    <stem>__points.ply (Chimera Splat > Import Point Cloud reads colours and radius), like splats."""
    _photo_like_scene(c3d.scene_path)
    ok, res = c3d(f"export {tmp_path / 'ph'}")
    assert ok, _msg(res)
    names = [os.path.basename(f) for f in res[0]["files"]]
    assert names == ["ph.glb", "ph__points.ply", "ph__splats.spz"]
    lines = res[0]["message"].splitlines()
    assert len(lines) <= 5 and lines[0].startswith("exported cat for blender: glb")
    assert any(ln.startswith("exported cat_points for blender: ply") and "Import Point Cloud" in ln for ln in lines)
    head = open(tmp_path / "ph__points.ply", "rb").read(500)
    assert b"property float radius" in head
    ok, res = c3d(f"export {tmp_path / 'one.glb'}")           # a .glb asked for: one file, and a note
    assert ok and len(res[0]["files"]) == 1
    assert "Blender draws points from a PLY only (Chimera Splat > Import Point Cloud): export cat_points" \
        in res[0]["message"]


def test_export_draco_for_mixxer_and_a_note_for_web(c3d, tmp_path, monkeypatch):
    """Finding: '--draco' was dropped silently for mixxer (Mixxer loads GLBs with Blender's importer, which
    decodes Draco: 6.6x smaller); for the web it says why not (Chimera's chat viewer shows plain GLB only)."""
    from chimera3d import config
    from chimera3d.io import gltf as G
    _photo_scene_file(c3d.scene_path)
    calls = []

    def fake_draco(blob, blender, timeout=120.0, want_normals=False, want_uvs=True):
        calls.append((want_normals, want_uvs))
        return blob[:200]                                    # (stands in for the smaller Draco file)
    monkeypatch.setattr(config, "blender_path", lambda: "/fake/blender")
    monkeypatch.setattr(G, "draco_glb", fake_draco)
    ok, res = c3d(f"export {tmp_path / 'm'}/ mixxer --obj cat --draco")
    assert ok, _msg(res)
    assert calls == [(False, False)]                         # Mixxer's mesh: no normals, no uvs
    assert "glb+draco" in res[0]["message"] and "smallest of glb" in res[0]["message"]
    assert [os.path.basename(f) for f in res[0]["files"]] == ["cat__mesh.glb", "cat__photo.png"]
    assert os.path.getsize(res[0]["files"][0]) == 200
    ok, res = c3d(f"export {tmp_path / 'w'}/ web --obj cat --draco")
    assert ok and "no Draco for web" in res[0]["message"] and len(calls) == 1
    ok, res = c3d(f"export {tmp_path / 'x'}/ mixxer --obj cat")    # no --draco: the plain profile, no Blender
    assert ok and "draco" not in res[0]["message"].lower() and len(calls) == 1


def test_find_input_completes_pictures_and_models(c3d, tmp_path, monkeypatch):
    """K12: a name without an extension tries .png .jpg .jpeg .webp for pictures and .glb .gltf .obj .ply
    .stl .splat .spz .c3d for models; the result says which file was used."""
    from chimera3d.ops.file_ops import find_input, used_note
    from PIL import Image
    monkeypatch.chdir(tmp_path)
    Image.new("RGB", (4, 4)).save(tmp_path / "cat.jpg")
    _write_box(tmp_path / "rock.ply")
    assert find_input("cat", kind="picture") == str(tmp_path / "cat.jpg")
    assert find_input("rock") == str(tmp_path / "rock.ply")
    assert used_note("cat", str(tmp_path / "cat.jpg")) == "used cat.jpg for 'cat'"
    assert used_note("cat.jpg", str(tmp_path / "cat.jpg")) is None
    with pytest.raises(C3DError, match="file not found"):
        find_input("cat")                                   # a picture is not a model
    ok, res = c3d("import rock")
    assert ok and "used rock.ply for 'rock'" in res[0]["message"]

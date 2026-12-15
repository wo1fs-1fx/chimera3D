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
    assert r["message"].startswith("exported rock: ") and "smallest of" in r["message"]   # (no target typed)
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
    assert ok and res[0]["message"].startswith("exported a: ")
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
    assert ok and res[0]["message"].startswith("exported rock: obj")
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


def test_export_names_the_target_only_when_typed(c3d, tmp_path):
    """Studio finding: a plain export said 'exported asset for blender'. The answer names a target only when one was
    asked for (data['target'] still says whose rules were used), and data['files'] lists the files written."""
    f = _write_box(tmp_path / "rock.glb", name="rock")
    assert c3d(f"import {f}")[0]
    r = tmp_path / "r.glb"
    for line, start in (("export", "exported rock: "), (f"export {r}", "exported rock: glb"),
                        (f"export {r} --format glb", "exported rock: glb"),
                        (f"export {r} blender", "exported rock for blender: glb"),
                        ("export blender", "exported rock for blender: "),
                        ("export --target web", "exported rock for web: "),
                        ("export for web", "exported rock for web: "),
                        ("export rock mixxer", "exported rock for mixxer: ")):
        ok, res = c3d(line)
        assert ok and res[0]["message"].startswith(start), (line, _msg(res))
        assert res[0]["data"]["files"] == res[0]["files"] and all(os.path.isfile(p) for p in res[0]["files"]), line
    ok, res = c3d(f"export {r}")
    assert res[0]["data"]["target"] == "blender" and "names" not in res[0]["data"]
    ok, res = c3d(f"save {tmp_path / 'r.ply'}; save {tmp_path / 'copy.c3d'}")
    assert ok and [x["data"]["files"] for x in res] == [x["files"] for x in res] == [[str(tmp_path / "r.ply")],
                                                                                    [str(tmp_path / "copy.c3d")]]


def _write_crate(path):
    """A prop as Chimera's shelf has them (Blender's exporter, images as WebP): node, mesh and material 'asset', a
    textured quad whose picture is a WebP through EXT_texture_webp, required. -> the WebP's bytes."""
    import io
    from PIL import Image, features
    from chimera3d.io import gltf as G
    if not features.check("webp"):
        pytest.skip("this Pillow cannot write WebP")
    px = np.random.default_rng(0).integers(0, 255, (96, 96, 3), dtype=np.uint8)       # (a PNG of it is ~27 KB)
    buf = io.BytesIO()
    Image.fromarray(px, "RGB").save(buf, format="WEBP", quality=80)
    webp = buf.getvalue()
    blobs = [np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32).tobytes(),
             np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32).tobytes(),
             np.array([0, 1, 2, 0, 2, 3], np.uint16).tobytes(), webp]
    views, binc = [], b""
    for b in blobs:
        views.append({"buffer": 0, "byteOffset": len(binc), "byteLength": len(b)})
        binc += b + b"\0" * (-len(b) % 4)
    doc = {"asset": {"version": "2.0", "generator": "Khronos glTF Blender I/O v5.2.40"}, "scene": 0,
           "scenes": [{"nodes": [0]}], "nodes": [{"name": "asset", "mesh": 0}],
           "meshes": [{"name": "asset", "primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2,
                                                         "material": 0}]}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                         {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"},
                         {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"}],
           "bufferViews": views, "buffers": [{"byteLength": len(binc)}],
           "materials": [{"name": "asset", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
           "textures": [{"sampler": 0, "extensions": {"EXT_texture_webp": {"source": 0}}}], "samplers": [{}],
           "images": [{"bufferView": 3, "mimeType": "image/webp"}],
           "extensionsUsed": ["EXT_texture_webp"], "extensionsRequired": ["EXT_texture_webp"]}
    with open(path, "wb") as fh:
        fh.write(G.glb_bytes(doc, binc))
    return webp


def _glb_doc(path):
    import json
    import struct
    data = open(path, "rb").read()
    n = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + n]), data[28 + n:]


def test_open_and_export_keep_a_chimera_props_names_and_webp(c3d, tmp_path):
    """Studio findings, as commands: Chimera's crate.glb (node 'asset', a WebP picture) opens as crate, lines that
    call it asset still find it, and an export is the file's own size again, with its node called asset."""
    webp = _write_crate(tmp_path / "crate.glb")
    ok, res = c3d(f"open {tmp_path / 'crate.glb'}")
    assert ok and res[0]["message"].startswith("opened crate.glb as crate: mesh 2 tris"), _msg(res)
    ok, res = c3d("scale asset 2; duplicate asset")
    assert ok and res[0]["message"].startswith("scale crate x2") and "crate -> crate2" in res[1]["message"], _msg(res)
    ok, res = c3d(f"export {tmp_path / 'both.glb'}")                 # (the copy is a new part, with its own name)
    assert ok and [n["name"] for n in _glb_doc(tmp_path / "both.glb")[0]["nodes"]] == ["asset", "crate2"]
    ok, res = c3d(f"delete crate2; export {tmp_path / 'x.glb'}")
    assert ok, _msg(res)
    r = res[1]
    assert r["message"].startswith("exported crate: glb") and "1 texture" in r["message"], r["message"]
    assert r["data"]["names"] == {"crate": "asset"} and r["data"]["files"] == [str(tmp_path / "x.glb")]
    assert os.path.getsize(tmp_path / "x.glb") <= os.path.getsize(tmp_path / "crate.glb") + 1024
    doc, binc = _glb_doc(tmp_path / "x.glb")
    assert [n["name"] for n in doc["nodes"]] == ["asset"] and doc["extensionsRequired"] == ["EXT_texture_webp"]
    bv = doc["bufferViews"][doc["images"][0]["bufferView"]]
    assert binc[bv["byteOffset"]:bv["byteOffset"] + bv["byteLength"]] == webp


def test_export_finds_a_part_by_its_files_name(c3d, tmp_path):
    """Review finding: with crate.glb's part opened as crate beside a rock, 'export asset' wrote both to asset.glb.
    A word in the file slot that names a part as its file does is that part, as for --obj and every other command."""
    _write_crate(tmp_path / "crate.glb")
    assert c3d(f"add cube rock; import {tmp_path / 'crate.glb'}")[0]
    for line in ("export asset --format glb", "export the asset --format glb", "export ASSET --format glb"):
        ok, res = c3d(line)
        assert ok and res[0]["message"].startswith("exported crate: glb"), (line, _msg(res))
        (path,) = res[0]["files"]
        assert os.path.basename(path) == "crate.glb", line
        assert [n["name"] for n in _glb_doc(path)[0]["nodes"]] == ["asset"], line


def test_a_part_called_by_its_files_name_takes_every_edit(c3d, tmp_path):
    """Where the io, mat, add and edit workstreams meet: crate.glb's part opened as crate (name_in_file 'asset').
    material, color and texture none called by 'asset' change it and keep the name a written file gives it; export
    --obj, delete and join find it by that name too (Scene.pick), and its file's own name never deletes it."""
    _write_crate(tmp_path / "crate.glb")
    assert c3d(f"open {tmp_path / 'crate.glb'}")[0]
    for line, says in (("material asset glossy red", "material crate: glossy #e01b24 metal 0 rough 0.15 (texture "
                                                     "removed; --keep-texture keeps it, tinted)"),
                       ("color asset blue", "color crate: #1c71d8 (material asset, texture removed"),
                       ("texture asset none", "texture crate: took off texture0; it shows its colour")):
        ok, res = c3d(line)
        assert ok and res[0]["message"].startswith(says), (line, _msg(res))
        sc = c3d.load()
        crate = sc.objects["crate"]
        assert crate.meta["name_in_file"] == "asset" and sc.texture_of(sc.materials[crate.materials[0]]) is None, line
        assert c3d("undo")[0]
    ok, res = c3d(f"add cube rock --at 3,0,0; export {tmp_path / 'x.glb'} --obj asset,rock; "
                  f"export {tmp_path / 'y.glb'} --obj asset")
    assert ok, _msg(res)
    assert [n["name"] for n in _glb_doc(tmp_path / "x.glb")[0]["nodes"]] == ["asset", "rock"]
    assert [n["name"] for n in _glb_doc(tmp_path / "y.glb")[0]["nodes"]] == ["asset"]
    ok, res = c3d("delete crate.glb")
    assert not ok and "it is the file crate came from, and crate is the whole model" in res[-1]["message"]
    ok, res = c3d("delete asset")
    assert ok and res[0]["message"] == "delete crate: removed (1 object left)", _msg(res)
    ok, res = c3d("undo; join asset rock --name pile")
    assert ok and res[-1]["message"].startswith("join: 2 meshes -> pile"), _msg(res)


def test_an_imported_part_whose_name_is_taken_keeps_its_files_name(c3d, tmp_path):
    """Review finding: 'import rock.glb' beside a rock of yours makes rock2, and its file's name rock was lost (a
    name that is not typeable, 'Wheel FL', came back). A file written without the other rock calls it rock again."""
    f = _write_box(tmp_path / "rock.glb", name="rock")
    ok, res = c3d(f"add cube rock; import {f}")
    assert ok and res[1]["message"].startswith("imported rock.glb as rock2"), _msg(res)
    ok, res = c3d(f"export {tmp_path / 'one.glb'} --obj rock2; export {tmp_path / 'both.glb'}")
    assert ok, _msg(res)
    assert [n["name"] for n in _glb_doc(tmp_path / "one.glb")[0]["nodes"]] == ["rock"]
    assert [n["name"] for n in _glb_doc(tmp_path / "both.glb")[0]["nodes"]] == ["rock", "rock2"]   # (never twice)
    ok, res = c3d(f"import {f} stone; import {f} stone")             # (named on import: the file's name still)
    assert ok and res[1]["message"].startswith("imported rock.glb as stone2"), _msg(res)
    ok, res = c3d(f"export {tmp_path / 'two.glb'} --obj stone2")
    assert ok and [n["name"] for n in _glb_doc(tmp_path / "two.glb")[0]["nodes"]] == ["rock"]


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
    assert len(lines) <= 5 and lines[0].startswith("exported cat: glb")
    assert any(ln.startswith("exported cat_points: ply") and "Import Point Cloud" in ln for ln in lines)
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


def test_export_takes_a_list_of_objects(c3d, tmp_path):
    """gemma (crate-row): '--obj crate,crate_2,...' and '--obj crate..crate_5' were 'no object named ...'."""
    assert c3d("add cube crate; add cube crate_2; add cube crate_3; add cube crate_4; add cube crate_5; "
               "add sphere ball")[0]
    ok, res = c3d(f"export {tmp_path / 'two.glb'} --obj crate,crate_2")
    assert ok and res[0]["message"].startswith("exported 2 objects: glb"), _msg(res)   # (no target typed: none named)
    assert sorted(load_file(res[0]["files"][0]).objects) == ["crate", "crate_2"]
    for i, sel in enumerate(("crate..crate_5", "crate*", "crate_*,crate")):
        ok, res = c3d(f"export {tmp_path / f'five{i}.glb'} --obj {sel}")
        assert ok and sorted(load_file(res[0]["files"][0]).objects) == ["crate", "crate_2", "crate_3", "crate_4",
                                                                        "crate_5"], (sel, _msg(res))
    ok, res = c3d(f"export {tmp_path / 'x.glb'} --obj crate,crate_9")
    assert not ok and "no object named 'crate_9'. did you mean" in _msg(res)
    ok, res = c3d(f"export {tmp_path / 'x.glb'} --obj barrel*")
    assert not ok and "no object matches 'barrel*'. objects: crate, crate_2" in _msg(res)
    assert "a list like a,b" in c3d("help export")[1][0]["message"]
    # array's copies come after a part added between: the range takes the copies, never that part (review F1)
    ok, res = c3d("new; add cube post 0.1,0.1,1; add cube rail 3,0.05,0.1 --at 1.25,0,0.8; array post 3 0.5,0,0; "
                  f"export {tmp_path / 'posts.glb'} --obj post..post_3")
    assert ok and res[-1]["message"].startswith("exported 3 objects: glb"), _msg(res)
    assert "note: left out rail: not one of post..post_3" in res[-1]["message"], _msg(res)
    assert sorted(load_file(res[-1]["files"][0]).objects) == ["post", "post_2", "post_3"]


def test_import_keeps_the_files_name_and_names_the_object_for_it(c3d, tmp_path):
    """gemma (slab-robot): 'delete robot_on_slab.glb' said only 'no object named'; the answer now says which
    object came from that file, and the object stays."""
    f = _write_box(tmp_path / "robot_on_slab.glb", name="robot")
    ok, res = c3d(f"import {f} robot")
    assert ok, _msg(res)
    sc = c3d.load()
    assert sc.objects["robot"].meta["file"] == "robot_on_slab.glb"
    for word in ("robot_on_slab.glb", "robot_on_slab"):
        ok, res = c3d(f"scale {word} 2")
        assert not ok and f"no object named '{word}': that is the file robot came from. objects: robot" in _msg(res)
    assert "robot" in c3d.load().objects
    ok, res = c3d(f"open {f}")
    assert ok and c3d.load().objects["robot"].meta["file"] == "robot_on_slab.glb"
    saved = tmp_path / "kept.c3d"
    assert c3d(f"save {saved}")[0]
    ok, res = c3d(f"new; add cube box; import {saved}")               # a scene's objects keep their own
    sc = c3d.load()
    assert ok and sc.objects["robot"].meta["file"] == "robot_on_slab.glb" and "file" not in sc.objects["box"].meta


def test_a_files_name_offers_all_only_when_all_came_from_it(c3d, tmp_path):
    """'for all of them: decimate all 50%' after "that is the file robot, slab came from" read as the file's
    objects, but all is every object: a tree beside them was decimated too."""
    f = tmp_path / "robot_on_slab.glb"
    assert c3d(f"add cube robot --at 0,0,0.1; add cube slab 2,2,0.1; export {f}")[0]
    ok, res = c3d(f"new; add cube tree --at 5,0,0; import {f}; decimate robot_on_slab 50%")
    msg = _msg(res)
    assert not ok and msg.endswith("no object named 'robot_on_slab': that is the file robot, slab came from. "
                                   "objects: tree, robot, slab"), msg
    ok, res = c3d("scale robot_on_slab.glb 2")
    assert not ok and "for all of them" not in _msg(res)
    ok, res = c3d(f"new; import {f}; scale robot_on_slab.glb 2")                  # only its objects: all is right
    assert not ok and _msg(res).endswith("objects: robot, slab. for all of them: scale all 2"), _msg(res)


def test_export_reads_object_lists_typed_apart_and_in_the_file_slot(c3d, tmp_path):
    """Review E6 / A9: 'export x.glb --obj crate lantern' wrote the crate alone ('lantern' read as 'blender'),
    '--obj crate, lantern' failed, and 'export crate,box' / crate..box / crate* wrote a file of that name holding
    every object, the lamp too."""
    assert c3d("add cube crate 0.8,0.8,0.64; add cylinder lantern 0.28,0.22,0.6 --at 1.2,0,0; "
               "add cube box --at 3,0,0; add cube lamp --at 5,0,0")[0]
    for i, sel in enumerate(("--obj crate lantern", "--obj crate, lantern", "--obj crate lantern blender")):
        ok, res = c3d(f"export {tmp_path / f'cl{i}.glb'} {sel}")
        assert ok and sorted(load_file(res[0]["files"][0]).objects) == ["crate", "lantern"], (sel, _msg(res))
        assert "read 'lantern'" not in _msg(res) and res[0]["data"]["target"] == "blender"
    ok, res = c3d(f"export {tmp_path / 'y.glb'} --obj crate box web")
    assert ok and sorted(load_file(res[0]["files"][0]).objects) == ["box", "crate"] and res[0]["data"]["target"] == "web"
    ok, res = c3d(f"export {tmp_path / 'z.glb'} lantern")                # an object's name is never a near target:
    assert ok and sorted(load_file(res[0]["files"][0]).objects) == ["lantern"], _msg(res)     # it is what is written
    assert "read 'lantern'" not in _msg(res) and res[0]["data"]["target"] == "blender"
    for sel, want in (("crate,box", ["box", "crate"]), ("crate..box", ["box", "crate", "lantern"]),
                      ("lant*", ["lantern"])):
        ok, res = c3d(f"export {sel} --format glb")
        files = res[0]["files"]
        assert ok and sorted(load_file(files[0]).objects) == want, (sel, _msg(res))
        assert not any(ch in os.path.basename(files[0]) for ch in ",*") and ".." not in os.path.basename(files[0])
    ok, res = c3d("export crate,nothere --format glb")                  # (a part that names nothing: a file name)
    assert ok and os.path.basename(res[0]["files"][0]) == "crate,nothere.glb"


def test_object_words_where_the_file_and_target_go_are_what_is_written(c3d, tmp_path):
    """Final review F1: 'export crate lantern' offered 'export crate --obj lantern', which wrote the lantern alone into
    crate.ply; 'export both.glb crate lantern' offered a line that failed, and a list where the target goes ('export
    both.glb crate,lantern') got a bare 'not one of'. Object words there are --obj, as one list (the lantern-crate
    job: 'Export both together')."""
    assert c3d("add cube crate 0.8,0.8,0.64; add cylinder lantern 0.28,0.22,0.6 --at 1.2,0,0; "
               "move lantern --onto crate; add cube lamp --at 4,0,0")[0]
    for i, sel in enumerate(("{f} crate lantern", "{f} crate,lantern", "{f} crate..lantern", "{f} lantern --obj crate",
                             "{f} lantern obj=crate", "crate lantern {f}", "crate lantern")):
        f = tmp_path / f"both{i}.glb"
        ok, res = c3d(f"export {sel.format(f=f)} --format glb")
        assert ok and sorted(load_file(res[0]["files"][0]).objects) == ["crate", "lantern"], (sel, _msg(res))
        assert res[0]["data"]["target"] == "blender" and "read '" not in _msg(res), (sel, _msg(res))
        assert "{f}" not in sel or res[0]["files"][0] == str(f), (sel, res[0]["files"])
    ok, res = c3d(f"export crate {tmp_path / 'one.glb'}")              # (an object, then a file name)
    one = str(tmp_path / "one.glb")
    assert ok and res[0]["files"] == [one] and list(load_file(one).objects) == ["crate"], _msg(res)
    ok, res = c3d(f"export {tmp_path / 'm'} crate lantern mixxer")      # (a target after them stays the target)
    assert ok and res[0]["data"]["target"] == "mixxer" and _msg(res).startswith("exported 2 objects for mixxer")
    ok, res = c3d("export crate --obj lantern")                        # (the old line: crate names the file; said)
    assert ok and _msg(res).endswith("note: crate is an object, but here it names the file: for both, export --obj "
                                     "lantern,crate"), _msg(res)
    ok, res = c3d("export crate lantern foo bar")                      # (still too many words: where they go)
    assert not ok and _msg(res).endswith("'lantern' is an object: objects go after --obj, like --obj crate,lantern")
    from chimera3d import registry as R                                # the first reading's line, run as given
    f = tmp_path / "line.glb"
    with pytest.raises(C3DError) as e:
        R._parse_once(R.lookup("export"), f"{f} crate lantern".split(), c3d.load())
    line = str(e.value).split("'crate' is an object: ", 1)[1]
    assert line == f"export {f} --obj crate,lantern", str(e.value)
    ok, res = c3d(line)
    assert ok and sorted(load_file(str(f)).objects) == ["crate", "lantern"], _msg(res)

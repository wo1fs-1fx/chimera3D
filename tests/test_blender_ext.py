"""Chimera Splat, the Blender 5.2 extension (blender/chimera_splat).

Fast tests run the extension's pure modules (no bpy) against Chimera3D's own writers and readers: the splat /
point readers (.ply, and the points of a .glb / .gltf), damaged and hostile files, the quad frame, Mixxer triangles
(the same points as Chimera3D's export, through the vendored thin.py) and 16-bit GLB colours, the external-Python
runner (the real `python -m splatgen` CLI with synthetic depth, and with the real DA3 model when it is on the SSD)
against the in-process one, CoreML's cache folder, and the manifest rules.
The slow test builds the zips, installs the macOS one into a throwaway Blender profile, runs every operator
headless (real DA3 model, EEVEE renders) and removes it again: blender/tests/run_ext_test.py.
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLENDER_DIR = os.path.join(ROOT, "blender")
EXT_DIR = os.path.join(BLENDER_DIR, "chimera_splat")
SSD = "/Volumes/Extreme SSD/Chimera3D_SSD"
PHOTO = os.path.join(SSD, "test_assets", "test_photo.png")


def _import_ext():
    """Vendor splatgen + blender_apply + thin fresh (the build's first step), then import the pure modules (inside
    the build lock, so another build cannot swap the vendored folder while it is being imported)."""
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if BLENDER_DIR not in sys.path:
            sys.path.insert(0, BLENDER_DIR)
        import build_extension as B
        with B.build_lock():
            B.vendor()
            import chimera_splat.exif as E
            import chimera_splat.mixxer as X
            import chimera_splat.pipeline as P
            import chimera_splat.splat_io as S
        return B, S, X, P, E
    finally:
        sys.dont_write_bytecode = old


@pytest.fixture(scope="module")
def ext():
    B, S, X, P, E = _import_ext()
    return {"B": B, "S": S, "X": X, "P": P, "E": E}


def _random_splats(n=400, seed=3):
    rng = np.random.default_rng(seed)
    pos = (rng.uniform(-1, 1, (n, 3)) * [1.0, 0.6, 0.8] + [0, 0, 1]).astype(np.float32)
    sc = np.exp(rng.uniform(-4.5, -2.5, (n, 3))).astype(np.float32)
    q = rng.normal(size=(n, 4))
    q = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)
    col = rng.uniform(0, 1, (n, 3)).astype(np.float32)
    op = rng.uniform(0.2, 0.99, n).astype(np.float32)
    return pos, sc, q, col, op


def _cov(S, scales, quats):
    R = S.quat_to_mat(quats)
    return np.einsum("nij,nj,nkj->nik", R, np.asarray(scales, np.float64) ** 2, R)


# ------------------------------------------------------------------------------------------------ manifest
def test_manifest_follows_blender_rules():
    import re
    import tomllib
    with open(os.path.join(EXT_DIR, "blender_manifest.toml"), "rb") as fh:
        m = tomllib.load(fh)
    assert m["schema_version"] == "1.0.0" and m["id"] == "chimera_splat" and m["type"] == "add-on"
    assert re.fullmatch(r"\d+\.\d+\.\d+", m["version"]) and m["blender_version_min"] == "5.2.0"
    assert len(m["tagline"]) <= 64 and m["tagline"][-1].isalnum()
    assert m["license"] == ["SPDX:GPL-3.0-or-later"]
    assert all(re.fullmatch(r"\d{4}(-\d{4})? .+", c) for c in m["copyright"])
    assert set(m["permissions"]) == {"files", "network"}
    assert all(len(v) <= 64 and v[-1].isalnum() for v in m["permissions"].values())
    assert m["platforms"] == ["macos-arm64", "windows-x64", "linux-x64"]
    wheels = [w.split("/")[-1] for w in m["wheels"]]
    assert all(w.startswith("./wheels/") and w.endswith(".whl") for w in m["wheels"])
    assert {w.split("-")[0] for w in wheels} == {"onnxruntime", "protobuf", "flatbuffers"}
    assert all(("cp313" in w or "py3-none-any" in w) for w in wheels)
    if os.path.isdir(os.path.join(SSD, "wheels")):
        assert all(os.path.isfile(os.path.join(SSD, "wheels", w)) for w in wheels)
    assert ".*" in m["build"]["paths_exclude_pattern"]          # keeps macOS '._*' files out of the zip


def test_vendored_copies_are_the_sources(ext):
    src = os.path.join(ROOT, "plugins", "splatgen", "splatgen")
    for f in sorted(os.listdir(src)):
        if f.endswith(".py"):
            with open(os.path.join(src, f), "rb") as a, open(os.path.join(EXT_DIR, "splatgen", f), "rb") as b:
                assert a.read() == b.read(), f
    for src, name in ((("cameras", "blender_apply.py"), "blender_apply.py"), (("io", "thin.py"), "thin.py")):
        with open(os.path.join(ROOT, "chimera3d", *src), "rb") as a, open(os.path.join(EXT_DIR, name), "rb") as b:
            assert a.read() == b.read(), name
    assert not os.path.isdir(os.path.join(EXT_DIR, "wheels"))   # wheels exist only during a build


def test_single_vendored_files_must_stand_alone(ext):
    """thin.py and blender_apply.py are copied on their own into the extension, where chimera3d does not exist: the
    build refuses one that imports it (or a sibling module)."""
    B = ext["B"]
    for name, src in B.SINGLE_FILES.items():
        with open(src, encoding="utf-8") as fh:
            assert B.standalone_problem(fh.read(), src) == "", name
    assert "must stand alone" in B.standalone_problem("from chimera3d.scene import Mesh\n", "x.py")
    assert "must stand alone" in B.standalone_problem("import numpy\nfrom . import convert\n", "x.py")
    assert "must stand alone" in B.standalone_problem("def f():\n    import chimera3d.io\n", "x.py")
    assert "does not compile" in B.standalone_problem("def f(:\n", "x.py")


def test_package_imports_without_bpy(ext):
    import chimera_splat
    assert callable(chimera_splat.register) and callable(chimera_splat.unregister)
    assert hasattr(ext["P"].sg, "generate")


# ------------------------------------------------------------------------------------------------ readers
@pytest.mark.parametrize("fmt", ["ply", "splat", "spz"])
def test_splat_readers_match_chimera3d(ext, tmp_path, fmt):
    from chimera3d.io import load_file, save_file
    from chimera3d.scene import Obj, Scene, Splats
    S = ext["S"]
    pos, sc, q, col, op = _random_splats()
    scene = Scene()
    scene.add(Obj(name="gs", kind="splats", data=Splats(positions=pos, scales=sc, rotations=q, colors=col,
                                                        opacities=op)))
    path = str(tmp_path / f"gs.{fmt}")
    save_file(scene, path)
    ref = next(iter(load_file(path).objects.values())).data       # Chimera3D's reading of the same file
    s = S.read_splats(path)
    assert s.n == len(pos)
    order_a = np.lexsort(s.positions.T[::-1])
    order_b = np.lexsort(ref.positions.T[::-1])
    assert np.abs(s.positions[order_a] - ref.positions[order_b]).max() < 1e-6
    assert np.abs(s.colors[order_a] - ref.colors[order_b]).max() < 1e-5
    assert np.abs(s.opacities[order_a] - ref.opacities[order_b]).max() < 1e-5
    assert np.abs(_cov(S, s.scales[order_a], s.rotations[order_a]) -
                  _cov(S, ref.scales[order_b], ref.rotations[order_b])).max() < 1e-9
    if fmt == "ply":                                               # and both equal what was written
        assert np.abs(s.positions - pos).max() < 1e-6 and np.abs(s.opacities - op).max() < 1e-5


def test_ply_frame_comment_and_default(ext, tmp_path):
    from chimera3d.io import save_file
    from chimera3d.scene import Obj, Scene, Splats
    S = ext["S"]
    pos, sc, q, col, op = _random_splats(50)
    scene = Scene()
    scene.add(Obj(name="gs", kind="splats", data=Splats(positions=pos, scales=sc, rotations=q, colors=col,
                                                        opacities=op)))
    zup = str(tmp_path / "zup.ply")
    save_file(scene, zup, frame="zup")
    s = S.read_splats(zup)
    assert s.frame == "zup" and np.abs(s.positions - pos).max() < 1e-6 and not s.notes
    with open(zup, "rb") as fh:                                    # the same file without its frame comment
        data = fh.read()
    head, body = data.split(b"end_header\n", 1)
    head = b"\n".join(ln for ln in head.split(b"\n") if not ln.startswith(b"comment"))
    bare = tmp_path / "bare.ply"
    bare.write_bytes(head + b"end_header\n" + body)
    s2 = S.read_splats(str(bare))
    assert s2.frame == "opencv" and "OpenCV" in s2.notes[0]
    assert np.abs(s2.positions - np.stack([pos[:, 0], pos[:, 2], -pos[:, 1]], 1)).max() < 1e-6
    forced = S.read_splats(str(bare), "zup")
    assert np.abs(forced.positions - pos).max() < 1e-6


def test_points_reader_matches_chimera3d(ext, tmp_path):
    from chimera3d.io import load_file, save_file
    from chimera3d.scene import Obj, Points, Scene
    S = ext["S"]
    rng = np.random.default_rng(1)
    p = rng.uniform(-1, 1, (300, 3)).astype(np.float32)
    srgb = rng.integers(0, 256, (300, 3)) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    c = np.concatenate([lin, np.ones((300, 1))], 1).astype(np.float32)
    scene = Scene()
    scene.add(Obj(name="pts", kind="points", data=Points(positions=p, colors=c, radii=np.full(300, 0.02))))
    path = str(tmp_path / "pts.ply")
    save_file(scene, path)
    ref = next(iter(load_file(path).objects.values())).data
    r = S.read_points_ply(path)
    assert np.abs(r.positions - ref.positions).max() < 1e-6
    assert np.abs(r.colors - ref.colors).max() < 1e-5 and np.abs(r.colors[:, :3] - lin).max() < 1e-5
    # ascii PLY with faces: vertices kept, faces noted
    asc = tmp_path / "tri.ply"
    asc.write_text("ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
                   "property uchar red\nproperty uchar green\nproperty uchar blue\nelement face 1\n"
                   "property list uchar int vertex_indices\nend_header\n0 0 0 255 0 0\n1 0 0 0 255 0\n0 1 0 0 0 255\n"
                   "3 0 1 2\n")
    t = S.read_points_ply(str(asc))
    assert t.n == 3 and t.colors[0, 0] == pytest.approx(1.0) and "faces ignored" in t.notes[0]
    with pytest.raises(S.ReadError, match="Import Point Cloud"):
        S.read_splats(path)                                         # plain points are not splats


def test_reader_errors_say_what_to_do(ext, tmp_path):
    S = ext["S"]
    v4 = tmp_path / "new.spz"
    v4.write_bytes(b"NGSP" + b"\x00" * 60)
    with pytest.raises(S.ReadError, match="version 3"):
        S.read_splats(str(v4))
    bad = tmp_path / "x.splat"
    bad.write_bytes(b"\x00" * 33)
    with pytest.raises(S.ReadError, match="multiple of 32"):
        S.read_splats(str(bad))
    obj = tmp_path / "a.obj"
    obj.write_text("v 0 0 0\n")
    with pytest.raises(S.ReadError, match=r"\.ply, \.splat or \.spz"):
        S.read_splats(str(obj))


def _ply_bytes(props, rows, fmt="binary_little_endian"):
    head = f"ply\nformat {fmt} 1.0\nelement vertex {len(rows)}\n" + "".join(f"property float {p}\n" for p in props)
    return (head + "end_header\n").encode() + np.asarray(rows, np.float32).tobytes()


@pytest.mark.parametrize("props, words", [
    (("x", "y", "z", "red", "opacity", "scale_0", "rot_0"), "a colour is missing (needs f_dc_0..2, or red, green and blue)"),
    (("x", "y", "z", "f_dc_0", "opacity", "scale_0", "rot_0"), "a colour is missing"),
    (("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "rot_0"), "a scale is missing"),
    (("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_3"),
     "a rotation is missing"),
    (("y", "z", "red", "green", "blue", "opacity", "scale_0", "rot_0"), "the x y z vertex properties are missing"),
])
def test_splat_ply_missing_properties_are_read_errors(ext, tmp_path, props, words):
    """A 3DGS PLY with half a property set (the robustness lens: 'red' without green and blue) is a ReadError the
    importer shows as one line, never a TypeError traceback."""
    S = ext["S"]
    f = tmp_path / "half.ply"
    f.write_bytes(_ply_bytes(props, np.ones((2, len(props)))))
    with pytest.raises(S.ReadError) as e:
        S.read_splats(str(f))
    assert words in str(e.value) and str(e.value).startswith("half.ply")
    if "x" in props:                                               # as points it reads (grey without a colour)
        p = S.read_points(str(f))
        assert p.n == 2 and (p.colors is None) == (not {"red", "green", "blue"} <= set(props) and
                                                    not {"f_dc_0", "f_dc_1", "f_dc_2"} <= set(props))
    bad = tmp_path / "count.ply"
    bad.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex -3\nproperty float x\nend_header\n")
    with pytest.raises(S.ReadError, match="damaged"):
        S.read_points(str(bad))


def test_spz_reader_refuses_a_decompression_bomb(ext, tmp_path):
    """An .spz is unpacked in steps (chimera3d/io/splat.py's reading, ported): a 64 KB file whose stream runs on to
    64 MB past its one splat, a header that claims far more splats than the file can hold, and a cut-off stream
    are ReadErrors, and none of them unpacks more than its splats need."""
    import gzip
    import struct
    import tracemalloc
    S = ext["S"]
    head = struct.pack("<IIIBBBB", S.SPZ_MAGIC, 3, 1, 0, 12, 0, 0)
    one = bytes(S.spz_size(3, 1, 0) - 16)
    cases = {"bomb.spz": (gzip.compress(head + one + bytes(64 << 20), 9), "more data than its 1 splats need"),
             "liar.spz": (gzip.compress(struct.pack("<IIIBBBB", S.SPZ_MAGIC, 3, 4_000_000_000, 3, 12, 0, 0) + one),
                          "far more than"),
             "cut.spz": (gzip.compress(head + one)[:-12], "damaged .spz")}
    tracemalloc.start()
    try:
        for name, (data, words) in cases.items():
            f = tmp_path / name
            f.write_bytes(data)
            with pytest.raises(S.ReadError, match=words):
                S.read_splats(str(f))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 8 << 20, peak
    f = tmp_path / "ok.spz"                                         # a sound stream still reads
    f.write_bytes(gzip.compress(head + one))
    assert S.read_splats(str(f)).n == 1


def _points_scene(n=500, seed=6, radii=True):
    from chimera3d.scene import Obj, Points, Scene
    rng = np.random.default_rng(seed)
    pos = (rng.uniform(-1, 1, (n, 3)) * [1.0, 0.4, 0.8] + [0, 0, 1]).astype(np.float32)
    srgb = rng.integers(0, 256, (n, 3)) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    col = np.concatenate([lin, np.ones((n, 1))], 1).astype(np.float32)
    rad = rng.uniform(0.002, 0.02, n).astype(np.float32) if radii else None
    sc = Scene()
    sc.add(Obj(name="pts", kind="points", data=Points(positions=pos, colors=col, radii=rad)))
    return sc


@pytest.mark.parametrize("ext_, target", [(".glb", "web"), (".glb", "blender"), (".gltf", "blender")])
def test_points_glb_reader_matches_chimera3d(ext, tmp_path, ext_, target):
    """Finding (e2e): splat-gen's Head ships its points as __points.glb (glTF POINTS + COLOR_0), which Import Point
    Cloud refused ('not a PLY file'). Now it reads them like Chimera3D does: positions Z-up, the linear colours,
    and the per-point radii (_RADIUS), or the point size Chimera3D keeps in the mesh extras."""
    from chimera3d.io import load_file, save_file
    S = ext["S"]
    sc = _points_scene()
    src = sc.objects["pts"].data
    path = str(tmp_path / f"pts{ext_}")
    save_file(sc, path, target=target)
    ref = next(iter(load_file(path).objects.values())).data
    p = S.read_points(path)
    assert p.n == src.n_points and not p.notes
    assert np.abs(p.positions - src.positions).max() < 1e-6
    assert np.abs(p.colors - ref.colors).max() < 1e-6 and np.abs(p.colors - src.colors).max() < 0.004
    assert p.radii is not None and np.abs(p.radii - src.radii).max() < 1e-6
    sc2 = _points_scene(radii=False)                                # no radii: the extras' point size
    sc2.objects["pts"].data.point_size = 0.0123
    path2 = str(tmp_path / f"size{ext_}")
    save_file(sc2, path2, target=target)
    assert np.allclose(S.read_points(path2).radii, 0.0123)


def _gltf_doc(positions, colors=None, mode=0, extra_nodes=None, **acc_over):
    """A small .gltf document (embedded buffer) with one primitive; colours as given (dtype decides the type)."""
    import base64
    blobs, views, accs = [], [], []

    def add(arr, ct, typ, normalized=False):
        arr = np.ascontiguousarray(arr)
        off = sum(len(b) for b in blobs)
        b = arr.tobytes() + b"\x00" * ((4 - arr.nbytes % 4) % 4)
        blobs.append(b)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": arr.nbytes})
        a = {"bufferView": len(views) - 1, "componentType": ct, "count": len(arr), "type": typ}
        if normalized:
            a["normalized"] = True
        accs.append(a)
        return len(accs) - 1

    attrs = {"POSITION": add(np.asarray(positions, "<f4"), 5126, "VEC3")}
    if colors is not None:
        c = np.asarray(colors)
        ct = {np.dtype("uint8"): 5121, np.dtype("uint16"): 5123}.get(c.dtype, 5126)
        attrs["COLOR_0"] = add(c if ct != 5126 else c.astype("<f4"), ct, "VEC4" if c.shape[1] == 4 else "VEC3",
                               normalized=ct != 5126)
    accs[attrs["POSITION"]].update(acc_over)
    data = b"".join(blobs)
    nodes = [{"mesh": 0}] + list(extra_nodes or [])
    return {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes,
            "meshes": [{"primitives": [{"attributes": attrs, "mode": mode}]}], "accessors": accs,
            "bufferViews": views,
            "buffers": [{"byteLength": len(data),
                         "uri": "data:application/octet-stream;base64," + base64.b64encode(data).decode()}]}


def test_points_gltf_reader_types_transforms_and_meshes(ext, tmp_path):
    """COLOR_0 as bytes, shorts or floats (VEC3 or VEC4), a node transform (moved, turned, scaled), and a triangle
    mesh's vertices (read as points, noted)."""
    S = ext["S"]
    rng = np.random.default_rng(3)
    P = rng.uniform(-1, 1, (40, 3))
    lin = rng.uniform(0, 1, (40, 4))
    for cols, tol in ((np.round(lin * 255).astype(np.uint8), 0.5 / 255), (np.round(lin * 65535).astype(np.uint16),
                      0.5 / 65535), (lin.astype(np.float32), 1e-7), (lin[:, :3].astype(np.float32), 1e-7)):
        f = tmp_path / "c.gltf"
        f.write_text(json.dumps(_gltf_doc(P, cols)))
        p = S.read_points(str(f))
        want = np.concatenate([lin[:, :3], lin[:, 3:] if cols.shape[1] == 4 else np.ones((40, 1))], axis=1)
        assert np.abs(p.colors - want).max() <= tol + 1e-7 and p.radii is None
        assert np.abs(p.positions - np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)).max() < 1e-6     # Y-up -> Z-up
    doc = _gltf_doc(P)
    doc["nodes"][0].update(translation=[1, 2, 3], rotation=[0, 0.7071068, 0, 0.7071068], scale=[2, 2, 2])
    f.write_text(json.dumps(doc))
    p = S.read_points(str(f))
    R = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])               # 90 degrees about glTF's +Y
    world = (P * 2.0) @ R.T + [1, 2, 3]
    assert np.abs(p.positions - np.stack([world[:, 0], -world[:, 2], world[:, 1]], 1)).max() < 1e-5
    assert p.colors is None
    f.write_text(json.dumps(_gltf_doc(P[:30], mode=4)))
    p = S.read_points(str(f))
    assert p.n == 30 and "read as points" in p.notes[0]
    import base64                                                      # a sparse accessor and indexed POINTS
    base = np.asarray(P[:6], "<f4").tobytes()
    sidx, sval, pidx = np.array([1, 4], "<u2").tobytes(), np.array([[9, 8, 7], [6, 5, 4]], "<f4").tobytes(), \
        np.array([0, 1, 4, 5], "<u1").tobytes()
    blob = base + sidx + sval + pidx
    views = [{"buffer": 0, "byteOffset": 0, "byteLength": 72}, {"buffer": 0, "byteOffset": 72, "byteLength": 4},
             {"buffer": 0, "byteOffset": 76, "byteLength": 24}, {"buffer": 0, "byteOffset": 100, "byteLength": 4}]
    doc = {"asset": {"version": "2.0"}, "nodes": [{"mesh": 0}], "bufferViews": views,
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 0}]}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC3",
                          "sparse": {"count": 2, "indices": {"bufferView": 1, "componentType": 5123},
                                     "values": {"bufferView": 2}}},
                         {"bufferView": 3, "componentType": 5121, "count": 4, "type": "SCALAR"}],
           "buffers": [{"byteLength": len(blob),
                        "uri": "data:application/octet-stream;base64," + base64.b64encode(blob).decode()}]}
    f.write_text(json.dumps(doc))
    p = S.read_points(str(f))
    want = np.asarray(P[:6], np.float32).astype(np.float64)
    want[[1, 4]] = [[9, 8, 7], [6, 5, 4]]
    want = want[[0, 1, 4, 5]]
    assert p.n == 4 and np.abs(p.positions - np.stack([want[:, 0], -want[:, 2], want[:, 1]], 1)).max() < 1e-6


def test_points_gltf_reader_refuses_damaged_files(ext, tmp_path):
    """Hostile or broken .glb / .gltf files: one-line ReadErrors, nothing big allocated, no file outside the .gltf's
    folder read."""
    from chimera3d.io import save_file
    S = ext["S"]
    path = str(tmp_path / "pts.glb")
    save_file(_points_scene(), path)
    data = open(path, "rb").read()
    cases = {"cut.glb": (data[: len(data) // 2], "truncated"),
             "json.glb": (data[:20] + b"{" * 8 + data[28:], "JSON is damaged"),
             "ver.glb": (data[:4] + b"\x01\x00\x00\x00" + data[8:], "version 1")}
    for name, (blob, words) in cases.items():
        (tmp_path / name).write_bytes(blob)
        with pytest.raises(S.ReadError, match=words):
            S.read_points(str(tmp_path / name))
    P = np.zeros((4, 3))
    for over, words in (({"count": 4_000_000}, "runs past"), ({"byteOffset": -4}, "does not fit"),
                        ({"componentType": 7}, "unknown type"), ({"count": -1}, "unknown type")):
        f = tmp_path / "bad.gltf"
        f.write_text(json.dumps(_gltf_doc(P, **over)))
        with pytest.raises(S.ReadError, match=words):
            S.read_points(str(f))
    doc = _gltf_doc(P)                                              # POSITION without data: 48 MB of zeros asked
    del doc["accessors"][0]["bufferView"]
    doc["accessors"][0]["count"] = 4_000_000
    f.write_text(json.dumps(doc))
    with pytest.raises(S.ReadError, match="no data behind them"):
        S.read_points(str(f))
    doc = _gltf_doc(P)                                              # a buffer outside the .gltf's folder
    doc["buffers"][0]["uri"] = "/etc/hosts"
    f.write_text(json.dumps(doc))
    with pytest.raises(S.ReadError, match="outside its folder"):
        S.read_points(str(f))
    doc = _gltf_doc(P)
    doc["extensionsRequired"] = doc["extensionsUsed"] = ["KHR_draco_mesh_compression"]
    f.write_text(json.dumps(doc))
    with pytest.raises(S.ReadError, match="compressed"):
        S.read_points(str(f))
    doc = _gltf_doc(P, extra_nodes=[{"children": [1]}])             # a node loop is not followed
    doc["nodes"][0]["children"] = [1]
    doc["nodes"][1]["children"] = [0]
    f.write_text(json.dumps(doc))
    assert S.read_points(str(f)).n == 4
    (tmp_path / "x.obj").write_text("v 0 0 0\n")
    with pytest.raises(S.ReadError, match=r"\.ply, \.glb or \.gltf"):
        S.read_points(str(tmp_path / "x.obj"))


def test_quad_frame_keeps_each_gaussian(ext):
    S = ext["S"]
    _, sc, q, _, _ = _random_splats(500, seed=9)
    sc2, q2 = S.quad_frame(sc, q)
    assert (sc2[:, 0] >= sc2[:, 1]).all() and (sc2[:, 1] >= sc2[:, 2]).all()
    c0, c1 = _cov(S, sc, q), _cov(S, sc2, q2)                        # float32 outputs: relative 1e-6
    assert (np.abs(c0 - c1).max(axis=(1, 2)) / np.abs(c0).max(axis=(1, 2))).max() < 1e-5
    assert np.allclose(np.linalg.det(S.quat_to_mat(q2)), 1.0)
    attrs = S.splat_quad_attributes(S.SplatArrays(positions=np.zeros((500, 3), np.float32), scales=sc, rotations=q,
                                                  colors=np.full((500, 3), 0.5, np.float32),
                                                  opacities=np.ones(500, np.float32)))
    assert np.allclose(attrs["scale"], sc2 * 6.0) and np.allclose(attrs["Col"][:, 0], 0.21404114, atol=1e-6)


def test_back_to_front_order(ext):
    S = ext["S"]
    p = np.array([[0, 1, 0], [0, 5, 0], [0, 3, 0]], np.float32)
    assert list(S.back_to_front(p, (0, 0, 0))) == [1, 2, 0]
    # no camera: the stored order is back to front as seen from the front (-Y), far side (+Y) first
    eye = S.front_eye(p)
    assert eye[1] < p[:, 1].min() and list(S.back_to_front(p, eye)) == [1, 2, 0]
    assert np.isfinite(S.front_eye(np.full((3, 3), np.nan))).all()


# ------------------------------------------------------------------------------------------------ EXIF
@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_exif_orientation_and_lens_match_pillow(ext, fmt):
    """Blender ignores EXIF; Chimera3D (Pillow) turns photos upright. The add-on must give the same picture and
    the same field-of-view hint for every orientation."""
    import io
    Image = pytest.importorskip("PIL.Image")
    ImageOps = pytest.importorskip("PIL.ImageOps")
    from chimera_splat.splatgen import image_io
    E = ext["E"]
    rng = np.random.default_rng(5)
    stored = rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)
    for o in range(1, 9):
        ex = Image.Exif()
        ex[0x0112] = o
        ex.get_ifd(0x8769)[0xA405] = 26
        buf = io.BytesIO()
        kw = {"lossless": True} if fmt == "WEBP" else ({"quality": 100} if fmt == "JPEG" else {})
        Image.fromarray(stored).save(buf, fmt, exif=ex.tobytes(), **kw)
        data = buf.getvalue()
        info = E.read_photo_exif(data)
        assert info == {"orientation": o, "focal_35mm": 26.0}
        im = Image.open(io.BytesIO(data))
        decoded = np.asarray(im.convert("RGB"))                       # what Blender hands over: as stored
        upright = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        ref = np.asarray(upright.convert("RGB"))
        mine = E.apply_orientation(decoded, info["orientation"])
        assert mine.shape == ref.shape and np.array_equal(mine, ref), (fmt, o)
        fov = E.fov_x_from_35mm(info["focal_35mm"], mine.shape[1], mine.shape[0])
        assert fov == pytest.approx(image_io.fov_from_exif(upright, *upright.size), abs=1e-9)


def test_exif_reader_is_safe_on_odd_files(ext, tmp_path):
    E = ext["E"]
    none = {"orientation": 1, "focal_35mm": None}
    assert E.read_photo_exif(b"") == none and E.read_photo_exif(b"\xff\xd8\xff\xe1\x00") == none
    assert E.read_photo_exif(str(tmp_path / "missing.jpg")) == none
    assert E.read_photo_exif(b"\xff\xd8" + b"\xff\xe1\xff\xff" + b"Exif\x00\x00MM\x00\x2a" + b"\xff" * 40) == none
    assert E.parse_tiff(b"II*\x00" + b"\xff\xff\xff\x7f") == none               # IFD offset past the end
    assert E.fov_x_from_35mm(0, 10, 10) is None and E.fov_x_from_35mm("x", 10, 10) is None
    a = np.arange(24).reshape(2, 3, 4)
    assert np.array_equal(E.apply_orientation(a, 1), a) and np.array_equal(E.apply_orientation(a, 99), a)


def test_exif_lens_reaches_the_external_cli(ext, tmp_path):
    """The external runner writes Blender's (upright) pixels as PNG with only the lens in an eXIf chunk: the CLI's
    Pillow loader must read the same field of view and keep the pixels as they are."""
    pytest.importorskip("PIL")
    from chimera_splat.splatgen import formats, image_io
    E = ext["E"]
    a = np.zeros((40, 60, 4), np.uint8)
    a[..., 3] = 255
    a[:5, :5, 0] = 255
    p = tmp_path / "x.png"
    p.write_bytes(E.png_with_exif(formats.png_bytes(a, 1), E.exif_focal_35mm(26)))
    arr, info = image_io.load_image(str(p))
    assert np.array_equal(arr, a)
    assert info["fov_x"] == pytest.approx(E.fov_x_from_35mm(26, 60, 40), abs=1e-9)
    assert E.read_photo_exif(str(p)) == {"orientation": 1, "focal_35mm": 26.0}


# ------------------------------------------------------------------------------------------------ Mixxer helpers
def test_points_to_triangles_face_front_and_cap(ext):
    X = ext["X"]
    rng = np.random.default_rng(2)
    pos = rng.uniform(-1, 1, (50000, 3))
    cols = rng.uniform(0, 1, (50000, 4)).astype(np.float32)
    v, f, c, info = X.points_to_triangles(pos, cols)
    assert info["downsampled"] and len(f) == X.MAX_POINTS == 21845 and len(v) == 3 * len(f) == 65535
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    assert (n[:, 1] < 0).all() and np.allclose(n[:, [0, 2]], 0, atol=1e-9)
    assert c.shape == (len(v), 4) and np.allclose(c[0::3], c[1::3])


@pytest.mark.parametrize("n", [50000, 21846, 3000, 1])
def test_mixxer_export_keeps_chimera3ds_points(ext, n):
    """K28: Export for Mixxer thins a point cloud with Chimera3D's own code (chimera3d/io/thin.py, vendored as
    chimera_splat/thin.py): the same cloud keeps exactly the same indices and gets identical triangles, edge and
    colours as 'c3d export --target mixxer' (io.convert.points_to_tri_mesh)."""
    from chimera3d.io import thin as core_thin
    from chimera3d.io.convert import points_to_tri_mesh
    X = ext["X"]
    rng = np.random.default_rng(n)
    pos = rng.normal(size=(n, 3)) * [1.0, 0.3, 0.8] + [0.0, 0.0, 1.0]
    pos[: n // 50] *= 4.0                                         # a sparse halo around a dense core
    if n > 10:
        pos[3] = np.nan                                           # dropped by both
    cols = rng.uniform(0, 1, (n, 4)).astype(np.float32)
    assert X.thin.__file__ != core_thin.__file__ and os.path.dirname(X.thin.__file__) == EXT_DIR
    fin = pos[np.isfinite(pos).all(axis=1)]
    if len(fin) > X.MAX_POINTS:
        assert np.array_equal(X.thin.stratified_indices(fin, X.MAX_POINTS),
                              core_thin.stratified_indices(fin, X.MAX_POINTS))
    v, f, c, info = X.points_to_triangles(pos, cols)
    mesh, cinfo = points_to_tri_mesh(pos, cols)
    assert np.array_equal(v, mesh.positions) and np.array_equal(f, mesh.faces) and np.array_equal(c, mesh.colors)
    assert info == cinfo and info["points"] == min(len(fin), X.MAX_POINTS)
    centres = v.reshape(-1, 3, 3).astype(np.float64).mean(axis=1)
    if len(fin) > X.MAX_POINTS:                                  # the triangles sit on the kept points
        kept = fin[core_thin.stratified_indices(fin, X.MAX_POINTS)]
        assert np.abs(centres - kept).max() < 1e-5
    v2, f2, c2, _ = X.points_to_triangles(pos, None, 100)        # (a lower cap, as the operator allows)
    m2, _ = points_to_tri_mesh(pos, None, max_points=100)
    assert np.array_equal(v2, m2.positions) and c2 is None and len(f2) == min(len(fin), 100)


def test_mixxer_export_matches_c3d_export_target_mixxer(ext, tmp_path, c3d):
    """K28 end to end: 'c3d export pts mixxer' on a 60,000-point cloud writes the triangles of exactly the points
    the extension's Export for Mixxer keeps (mixxer.points_to_triangles on the same world positions)."""
    from chimera3d.io import save_file
    from chimera3d.scene import Obj, Points, Scene
    X = ext["X"]
    rng = np.random.default_rng(11)
    pos = (rng.normal(size=(60000, 3)) * [1.0, 0.25, 0.6] + [0, 0, 1]).astype(np.float32)
    col = rng.uniform(0, 1, (60000, 4)).astype(np.float32)
    sc = Scene()
    sc.add(Obj(name="pts", kind="points", data=Points(positions=pos, colors=col)))
    ply = str(tmp_path / "pts.ply")
    save_file(sc, ply)
    ok, res = c3d(f'import "{ply}"; export pts mixxer')
    assert ok, res
    glb = next(f for r in res for f in (r.get("files") or []) if f.endswith("__mesh.glb"))
    doc, binary = X.read_glb(glb)
    prim = doc["meshes"][0]["primitives"][0]
    v = X._accessor_array(doc, binary, prim["attributes"]["POSITION"]).astype(np.float64)
    tri = X._accessor_array(doc, binary, prim["indices"]).reshape(-1, 3).astype(np.int64)
    got = v[tri].mean(axis=1) @ np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]).T       # Y-up -> Z-up
    vx, fx, _, info = X.points_to_triangles(pos.astype(np.float64), col)
    want = vx.reshape(-1, 3, 3).astype(np.float64).mean(axis=1)
    assert len(got) == len(want) == X.MAX_POINTS and info["downsampled"]
    got, want = got[np.lexsort(got.T[::-1])], want[np.lexsort(want.T[::-1])]
    assert np.abs(got - want).max() < 1e-5


def test_slugs_never_use_mixxer_names(ext):
    X = ext["X"]
    assert X.slugify("C3D_Test Photo.001") == "test_photo"
    assert X.slugify("") == "c3d"
    assert X.safe_name("MX_Floor").startswith("c3d_") and X.safe_name("CAM_x").startswith("c3d_")
    assert X.safe_name("my photo (1)") == "my_photo_1"
    assert X.safe_name("café Ünïcode") == "café_Ünïcode"          # object names keep their letters
    assert X.slugify("C3D_café") == "caf"                           # file names stay [a-z0-9_-]


def _glb(path, colors_u16, positions, indices):
    """A minimal GLB like Blender's exporter writes: COLOR_0 as normalized unsigned short."""
    bins, views, acc = [], [], []

    def add(arr, ctype, typ, target, normalized=False, minmax=False):
        off = sum(len(b) for b in bins)
        b = np.ascontiguousarray(arr).tobytes()
        b += b"\x00" * ((4 - len(b) % 4) % 4)
        bins.append(b)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": arr.nbytes, "target": target})
        a = {"bufferView": len(views) - 1, "componentType": ctype, "count": len(arr), "type": typ}
        if normalized:
            a["normalized"] = True
        if minmax:
            a["min"], a["max"] = arr.min(0).tolist(), arr.max(0).tolist()
        acc.append(a)
        return len(acc) - 1

    pa = add(positions.astype("<f4"), 5126, "VEC3", 34962, minmax=True)
    ca = add(colors_u16.astype("<u2"), 5123, "VEC4", 34962, normalized=True)
    ia = add(indices.astype("<u2").ravel(), 5123, "SCALAR", 34963)
    acc[ia]["count"] = indices.size
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
           "nodes": [{"name": "C3D_x", "mesh": 0}],
           "meshes": [{"name": "C3D_x", "primitives": [{"attributes": {"POSITION": pa, "COLOR_0": ca},
                                                         "indices": ia, "mode": 4}]}],
           "accessors": acc, "bufferViews": views, "buffers": [{"byteLength": sum(len(b) for b in bins)}]}
    from chimera_splat.mixxer import write_glb
    write_glb(path, doc, b"".join(bins))


def test_mixxer_glb_keeps_16_bit_colors(ext, tmp_path):
    """Blender's glTF exporter writes COLOR_0 as normalized unsigned short; Export for Mixxer keeps it (the profile's
    16-bit linear colours, as Chimera3D's own Mixxer GLB: 8 bits of linear light band the dark colours). The old
    rewrite to bytes is gone, and the summary reads the 16-bit colours exactly."""
    X = ext["X"]
    assert X.COLOR_TYPE == 5123 and not hasattr(X, "glb_colors_to_ubyte")
    with open(os.path.join(EXT_DIR, "ops_export.py"), encoding="utf-8") as fh:
        assert "glb_colors_to_ubyte" not in fh.read()
    rng = np.random.default_rng(4)
    pos = rng.uniform(-1, 1, (7, 3))
    u16 = rng.integers(0, 65536, (7, 4)).astype(np.uint16)
    u16[0, :3] = (257, 300, 1000)                                  # dark linear values 8 bits cannot keep apart
    idx = np.array([[0, 1, 2], [2, 3, 4], [4, 5, 6]])
    path = str(tmp_path / "t.glb")
    _glb(path, u16, pos, idx)
    doc, binary = X.read_glb(path)
    s = X.glb_summary(path)
    c0 = s["primitives"][0]["attributes"]["COLOR_0"]
    assert c0 == {"type": "VEC4", "componentType": 5123, "normalized": True, "count": 7}
    assert np.array_equal(X._accessor_array(doc, binary, 1), u16)
    assert np.allclose(X._accessor_array(doc, binary, 0), pos.astype(np.float32))
    assert np.array_equal(X._accessor_array(doc, binary, 2).ravel(), idx.ravel())
    assert len(np.unique(u16[0, :3] // 257)) < 3                  # (what bytes made of them)


# ------------------------------------------------------------------------------------------------ external runner
def test_external_runner_matches_in_process(ext, tmp_path, monkeypatch):
    """The real `python -m splatgen photo` CLI (this test's own Python) with synthetic depth (a ball in front of a
    wall: silhouettes), read back, equals splatgen.generate in this process: mesh, UVs from the photo camera, point
    radii from the grid (POINT_RADIUS, footprints stopping at the silhouettes, as make_points), splats."""
    P = ext["P"]
    sg = P.sg
    pytest.importorskip("onnxruntime")
    pytest.importorskip("PIL")
    monkeypatch.setenv("CHIMERA3D_FAKE_DEPTH", "sphere")
    yy, xx = np.mgrid[0:180, 0:270]
    img = np.stack([xx * 255 // 269, yy * 255 // 179, (xx + yy) % 256, np.full_like(xx, 255)], -1).astype(np.uint8)
    src = str(tmp_path / "photo.png")
    sg.formats.write_png(src, img)
    o = P.PhotoOptions(outputs=("mesh", "points", "splats"), detail="draft", runner="external", python=sys.executable,
                       image_path=src, models_dir=str(tmp_path / "models"), tmp_root=str(tmp_path))
    job = P.Job(P.run_photo, img, o).run_here()
    assert job.error is None, job.error
    ext_res = job.result
    try:
        gen = sg.generate(img, ["mesh", "points", "splats"], detail="draft", point_radius=sg.build.POINT_RADIUS)
        m, me = gen.mesh, ext_res.mesh
        assert np.abs(m.positions - me["positions"]).max() < 1e-5 and np.array_equal(m.faces, me["faces"])
        assert np.abs(m.uvs - me["uvs"]).max() < 1e-4
        assert np.abs(m.colors - me["colors"]).max() < 0.01
        p, pe = gen.points, ext_res.points
        assert np.abs(p.positions - pe["positions"]).max() < 1e-5
        rel = np.abs(p.radii - pe["radii"]) / p.radii
        assert np.median(rel) < 1e-4 and (rel > 1e-3).sum() == 0, (rel > 1e-3).sum()   # (silhouettes included)
        s, se = gen.splats, ext_res.splats
        assert np.abs(s.positions - se["positions"]).max() < 1e-5 and np.abs(s.opacities - se["opacities"]).max() < 1e-5
        S = ext["S"]
        assert np.abs(_cov(S, s.scales, s.rotations) - _cov(S, se["scales"], se["rotations"])).max() < 1e-9
        assert np.allclose(ext_res.camera, gen.camera, atol=1e-5) and ext_res.fov[0] == pytest.approx(gen.fov[0], abs=1e-3)
        assert os.path.isfile(ext_res.photo_path) and ext_res.runner == "external"
    finally:
        ext_res.cleanup()
    assert not os.path.exists(ext_res.photo_path)


def test_in_blender_runner_makes_point_radius_points(ext, monkeypatch):
    """Both runners make radii with POINT_RADIUS (0.75 x the spacing: round dots cover the photo, no pinholes):
    the in-Blender one passes it to splatgen.generate, the external one recomputes with it."""
    P = ext["P"]
    sg = P.sg
    assert sg.build.POINT_RADIUS == pytest.approx(0.75)
    monkeypatch.setenv("CHIMERA3D_FAKE_DEPTH", "plane")
    yy, xx = np.mgrid[0:64, 0:96]
    img = np.stack([xx * 2, yy * 3, xx + yy, np.full_like(xx, 255)], -1).astype(np.uint8)
    job = P.Job(P.run_photo, img, P.PhotoOptions(outputs=("points",), detail="draft")).run_here()
    assert job.error is None, job.error
    want = sg.generate(img, ["points"], detail="draft", point_radius=sg.build.POINT_RADIUS).points.radii
    assert np.allclose(job.result.points["radii"], want, rtol=1e-6)
    legacy = sg.generate(img, ["points"], detail="draft", point_radius=0.6).points.radii
    assert np.allclose(job.result.points["radii"] / legacy, 0.75 / 0.6, rtol=1e-5)


def test_lattice_step_survives_float_noise(ext):
    """The external runner finds the grid step from the points' photo coordinates. Float32 positions put them a
    little off the lattice; rounding to two decimals used to split a column in two now and then, and those tiny
    steps pulled the mean (the grid's focal length came out up to 20% off on real photos)."""
    P = ext["P"]
    rng = np.random.default_rng(0)
    for step in (1.4040219378427787, 1.0, 2.75, 4.0):
        cols = np.sort(rng.choice(np.arange(600), 450, replace=False))       # columns with gaps
        u = np.repeat(step * (cols + 0.5), 7) + rng.uniform(-4e-4, 4e-4, 7 * len(cols))
        assert P._lattice_step(u) == pytest.approx(step, rel=1e-5), step
    assert P._lattice_step(np.full(10, 3.5)) == 0.0 and P._lattice_step([1.0]) == 0.0


@pytest.mark.parametrize("relief", [dict(z0=0.36, squeeze=0.63, depth=1.0), dict(z0=0.4, squeeze=0.59, depth=0.5),
                                    dict(z0=1.5, squeeze=1.0, depth=2.0), dict(z0=1.0, squeeze=1.0, depth=1.0,
                                                                                real=True),
                                    dict(z0=2.0, squeeze=1.7, depth=1.0)])
def test_measured_depth_undoes_the_relief_squeeze(ext, relief):
    """The external runner finds splatgen's silhouettes again on the depth before the relief squeeze: the inverse of
    geometry.compress_depth, in the output's units (z0 x the final scale)."""
    P = ext["P"]
    G = P.sg.geometry
    rng = np.random.default_rng(1)
    z = rng.uniform(1.0, 40.0, 5000).astype(np.float32) * relief["z0"]
    real = relief.get("real", False)
    squeezed = G.compress_depth(z, relief["z0"], 1.0 if real else relief["squeeze"], 1.0 if real else relief["depth"])
    scale = 0.37                                                         # the final fit
    back = P.measured_depth(squeezed.astype(np.float64) * scale, dict(relief, real=real), scale)
    assert back is not None and np.allclose(back, z.astype(np.float64) * scale, rtol=2e-4)
    if not real:                                                        # a flat card cannot be undone
        assert P.measured_depth(squeezed, dict(relief, depth=0.0), 1.0) is None


def test_external_runner_radii_on_a_real_photo(ext, tmp_path):
    """K29 on a real picture (the DA3 model on the SSD): every radius the external runner recovers equals the
    in-process one, silhouettes included (they spanned the depth jump before: 2% of the points, up to 4x)."""
    P = ext["P"]
    sg = P.sg
    models = os.path.join(SSD, "models")
    if not (os.path.isfile(PHOTO) and os.path.isfile(os.path.join(models, "da3-small", "onnx", "model.onnx"))):
        pytest.skip("needs the DA3 model and the test photo on the Chimera3D SSD")
    pytest.importorskip("onnxruntime")
    Image = pytest.importorskip("PIL.Image")
    img = np.asarray(Image.open(PHOTO).convert("RGBA"))
    o = P.PhotoOptions(outputs=("points",), detail="draft", model="da3", runner="external", python=sys.executable,
                       models_dir=models, tmp_root=str(tmp_path))
    job = P.Job(P.run_photo, img, o).run_here()
    assert job.error is None, job.error
    try:
        gen = sg.generate(img, ["points"], model="da3", detail="draft", models_dir=models,
                          point_radius=sg.build.POINT_RADIUS)
        p, pe = gen.points, job.result.points
        assert np.abs(p.positions - pe["positions"]).max() < 1e-5
        rel = np.abs(p.radii - pe["radii"]) / p.radii
        assert np.median(rel) < 1e-4 and (rel > 1e-3).mean() < 1e-3, ((rel > 1e-3).sum(), rel.max())
    finally:
        job.result.cleanup()


def _fake_python(tmp_path, body: str):
    """An executable standing in for the external Python: a shell script."""
    f = tmp_path / "fakepy"
    f.write_text("#!/bin/sh\n" + body)
    f.chmod(0o755)
    return str(f)


@pytest.mark.skipif(sys.platform != "darwin", reason="CoreML is macOS only")
def test_external_coreml_run_keeps_its_cache_off_the_system_disk(ext, tmp_path, monkeypatch):
    """K30: CoreML's compile cache goes to <home>/Library/Caches/<app>/com.apple.e5rt.e5bundlecache (50-80 MB a
    process). An external CoreML run gets CFFIXED_USER_HOME = a folder of its own under the models folder, removed
    when the run ends (also when it fails); folders left by a Blender that ended go; CPU runs get none."""
    P = ext["P"]
    monkeypatch.delenv("CFFIXED_USER_HOME", raising=False)
    models = tmp_path / "models"
    models.mkdir()
    root = models / P.COREML_HOME
    stale = root / "999999_dead"                                    # a Blender (pid 999999) that ended mid-run
    (stale / "Library").mkdir(parents=True)
    log = tmp_path / "env.txt"
    py = _fake_python(tmp_path, f'echo "home=$CFFIXED_USER_HOME" > "{log}"\n'
                                '[ -n "$CFFIXED_USER_HOME" ] && mkdir -p "$CFFIXED_USER_HOME/Library/Caches/org.python.python" '
                                '&& head -c 4096 /dev/zero > "$CFFIXED_USER_HOME/Library/Caches/org.python.python/x"\n'
                                'echo "error: no depth model here" >&2\nexit 1\n')
    img = np.zeros((64, 64, 4), np.uint8)
    o = P.PhotoOptions(runner="external", python=py, provider="coreml", models_dir=str(models),
                       tmp_root=str(tmp_path))
    job = P.Job(P.run_photo, img, o).run_here()
    assert isinstance(job.error, P.PipelineError) and "no depth model" in str(job.error)
    home = log.read_text().strip().split("=", 1)[1]
    assert os.path.dirname(home) == str(root) and os.path.basename(home).startswith(f"{os.getpid()}_")
    assert not os.path.exists(home) and not root.exists()            # removed, and the empty parent too
    assert not stale.exists()
    o.provider = "cpu"
    P.Job(P.run_photo, img, o).run_here()
    assert log.read_text().strip() == "home="                         # no CoreML: nothing set
    o.provider, o.models_dir = "coreml", ""                           # no models folder: inside the run's temp
    P.Job(P.run_photo, img, o).run_here()
    home = log.read_text().strip().split("=", 1)[1]
    assert os.path.basename(home) == "coreml_home" and os.path.basename(os.path.dirname(home)).startswith(
        "chimera_splat_") and not os.path.exists(home)
    assert not [d for d in os.listdir(tmp_path) if d.startswith("chimera_splat_")]


@pytest.mark.skipif(sys.platform != "darwin", reason="CoreML is macOS only")
def test_in_blender_coreml_run_hides_its_stdout_noise(ext, monkeypatch):
    """K30: CoreML in Blender's own process writes file-system noise to stdout while it compiles: the run happens
    inside splatgen.depth.quiet_stdout (file descriptor 1 on /dev/null), and Blender's CFFIXED_USER_HOME is left
    alone (the preference description says where macOS keeps the cache instead)."""
    P = ext["P"]
    sg = P.sg
    seen = {}
    null = os.stat(os.devnull)

    def fake_estimate(raw, **kw):
        st = os.fstat(1)
        seen["quiet"] = (st.st_ino, st.st_dev, st.st_rdev) == (null.st_ino, null.st_dev, null.st_rdev)
        seen["home"] = os.environ.get("CFFIXED_USER_HOME")
        return sg.depth.synthetic_depth(raw, "plane")

    monkeypatch.setattr(sg, "estimate", fake_estimate)
    monkeypatch.delenv("CFFIXED_USER_HOME", raising=False)
    img = np.zeros((48, 64, 4), np.uint8)
    img[..., 3] = 255
    for provider, quiet in (("coreml", True), ("cpu", False)):
        job = P.Job(P.run_photo, img, P.PhotoOptions(outputs=("mesh",), detail="draft", provider=provider)).run_here()
        assert job.error is None, job.error
        assert seen == {"quiet": quiet, "home": None}, provider
    import ast
    with open(os.path.join(EXT_DIR, "prefs.py"), encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    desc = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and
                getattr(n.targets[0], "id", "") == "COREML_DESCRIPTION")
    assert "~/Library/Caches" in desc and "External Python" in desc and "removed after each run" in desc


def test_external_runner_errors(ext, tmp_path):
    P = ext["P"]
    assert "no external Python" in P.external_python_problem("")
    assert "no file" in P.external_python_problem(str(tmp_path / "nope"))
    o = P.PhotoOptions(runner="external", python=str(tmp_path / "nope"))
    job = P.Job(P.run_photo, np.zeros((64, 64, 4), np.uint8), o).run_here()
    assert isinstance(job.error, P.PipelineError) and "no file" in str(job.error)
    msg = P._cli_error("Traceback...\nerror: da2 (da2-small) depth model is not installed. type: python -m splatgen "
                       "fetch da2 (99 MB, once)\n", "", 1)
    assert msg.startswith("da2") and "Fetch model da2" in msg
    assert "pip install onnxruntime" in P._cli_error("error: onnxruntime is not installed, so ...", "", 1)
    assert "macos_arm64" in P.missing_runtime_message() or "linux_x64" in P.missing_runtime_message() or \
        "windows_x64" in P.missing_runtime_message()


def test_cancel_stops_the_external_process(ext, tmp_path):
    """Esc on a running external job: the subprocess is terminated and the job ends as Cancelled."""
    import threading
    P = ext["P"]
    slow = tmp_path / "slowpy"
    slow.write_text("#!/bin/sh\nexec sleep 30\n")
    slow.chmod(0o755)
    o = P.PhotoOptions(runner="external", python=str(slow), tmp_root=str(tmp_path))
    job = P.Job(P.run_photo, np.zeros((64, 64, 4), np.uint8), o).start()
    for _ in range(100):
        if job.proc is not None:
            break
        threading.Event().wait(0.05)
    job.cancel()
    assert job.done_event.wait(10)
    assert isinstance(job.error, P.Cancelled)
    assert not [d for d in os.listdir(tmp_path) if d.startswith("chimera_splat_")]   # temp folder removed


# ------------------------------------------------------------------------------------------------ Blender
def _blender():
    try:
        from chimera3d import config
        b = config.blender_path()
    except Exception:  # noqa: BLE001
        b = None
    b = b or "/Applications/Blender.app/Contents/MacOS/Blender"
    return b if os.path.isfile(b) else None


def _e2e_ready():
    return (_blender() is not None and sys.platform == "darwin" and os.path.isfile(PHOTO) and
            os.path.isdir(os.path.join(SSD, "wheels")) and
            os.path.isfile(os.path.join(SSD, "models", "da3-small", "onnx", "model.onnx_data")))


@pytest.mark.slow
@pytest.mark.skipif(not _e2e_ready(), reason="needs Blender 5.2, the Chimera3D SSD (wheels, DA3 model, test photo)")
def test_extension_end_to_end_in_blender(tmp_path):
    """Build, install into a throwaway BLENDER_USER_RESOURCES, run every operator headless, remove. The two check
    renders use Cycles on the CPU: EEVEE fills a shader cache on the system disk, so it is opt-in here
    (C3D_EXT_EEVEE=1; run_ext_test.py by hand renders with EEVEE unless --engine cycles)."""
    report = tmp_path / "report.json"
    env = {k: v for k, v in os.environ.items() if k not in ("CHIMERA3D_FAKE_DEPTH", "CHIMERA3D_MODELS")}
    env.pop("CHIMERA3D_DATA", None)                     # the build and the renders use the real data folder
    engine = "eevee" if os.environ.get("C3D_EXT_EEVEE") == "1" else "cycles"
    p = subprocess.run([sys.executable, os.path.join(BLENDER_DIR, "tests", "run_ext_test.py"), "--json", str(report),
                        "--blender", _blender(), "--engine", engine], capture_output=True, text=True, timeout=1500,
                       env=env)
    out = p.stdout[-6000:] + p.stderr[-3000:]
    assert p.returncode == 0, out
    r = json.loads(report.read_text())
    assert r["ok"] and r["steps"] == {"install": True, "inside_blender": True, "remove": True}, out
    n = r["inside"]["numbers"]
    assert n["render_engine"] == ("CYCLES" if engine == "cycles" else "BLENDER_EEVEE")
    assert n["render_splats_mae"] < 0.06 and n["render_mesh_mae"] < 0.06
    assert math.isfinite(n["photo_to_3d_seconds"])

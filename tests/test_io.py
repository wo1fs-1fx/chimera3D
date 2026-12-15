"""Tests for chimera3d.io: every format round trip, axes, GLB structure, mixxer profile, smallest export."""
import base64
import gzip
import json
import math
import os
import struct

import numpy as np
import pytest

from chimera3d.io import convert as cv
from chimera3d.io import export_smallest, load_file, save_file
from chimera3d.io import gltf as G
from chimera3d.io import ply as P
from chimera3d.io import splat as SP
from chimera3d.scene import (C3DError, Camera, CameraAnim, Light, Material, Mesh, Obj, Points, Scene, Splats,
                             euler_to_matrix3, linear_to_srgb, look_at_matrix3, srgb_to_linear)

import rigkit           # (tests/rigkit.py: rigged glTF files and their oracles; pytest puts tests/ on the path)


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------

def png_bytes(w=4, h=2, color=(255, 0, 0, 255)):
    from PIL import Image
    import io
    im = Image.new("RGBA", (w, h), color)
    im.putpixel((0, 0), (0, 0, 255, 255))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def box_mesh(colors=True, uvs=True, normals=False):
    # a unit cube made of 6 quads (24 verts) so uvs/normals are per face
    pos, faces, uv = [], [], []
    for axis in range(3):
        for sgn in (-1, 1):
            base = len(pos)
            u, v = [(1, 2), (2, 0), (0, 1)][axis]
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = [0.0, 0.0, 0.0]
                p[axis] = 0.5 * sgn
                p[u] = 0.5 * a * sgn
                p[v] = 0.5 * b
                pos.append(p)
                uv.append(((a + 1) / 2, (b + 1) / 2))
            faces += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    pos = np.array(pos, np.float32) + np.array([0, 0, 0.5], np.float32)
    rng = np.random.default_rng(1)
    col = np.concatenate([rng.uniform(0, 1, (len(pos), 3)), np.ones((len(pos), 1))], 1) if colors else None
    m = Mesh(positions=pos, faces=np.array(faces), colors=col, uvs=np.array(uv) if uvs else None, smooth=normals)
    if normals:
        m.normals = m.vertex_normals()
    return m


def mesh_scene(**kw):
    sc = Scene()
    sc.add(Obj(name="box", kind="mesh", data=box_mesh(**kw)))
    return sc


def grid_mesh(nx=40, nz=30, seed=0):
    xs, zs = np.meshgrid(np.linspace(-1, 1, nx), np.linspace(0, 1.5, nz))
    ys = 0.1 * np.sin(xs * 3) * np.cos(zs * 2)
    pos = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], 1)
    ids = np.arange(nx * nz).reshape(nz, nx)
    a, b, c, d = ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel(), ids[1:, 1:].ravel(), ids[1:, :-1].ravel()
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    rng = np.random.default_rng(seed)
    col = np.concatenate([rng.uniform(0, 1, (len(pos), 3)), np.ones((len(pos), 1))], 1)
    return Mesh(positions=pos, faces=faces, colors=col, smooth=True)


def random_points(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.normal(size=(n, 3))
    col = np.concatenate([rng.uniform(0, 1, (n, 3)), np.ones((n, 1))], 1)
    return Points(positions=pos, colors=col, point_size=0.02)


def random_splats(n=1500, seed=0, sh=0):
    rng = np.random.default_rng(seed)
    k = {0: 0, 1: 3, 2: 8, 3: 15}[sh]
    return Splats(positions=rng.normal(size=(n, 3)), scales=np.exp(rng.uniform(-5, -1, (n, 3))),
                  rotations=cv.quat_normalize(rng.normal(size=(n, 4))), colors=rng.uniform(0, 1, (n, 3)),
                  opacities=rng.uniform(0.05, 0.95, n),
                  sh_rest=(rng.uniform(-0.6, 0.6, (n, k, 3)).astype(np.float32) if k else None))


def only(sc, kind=None):
    objs = [o for o in sc.objects.values() if kind is None or o.kind == kind]
    assert len(objs) == 1, [o.name for o in objs]
    return objs[0]


def srgb_close(a, b, tol=1.0 / 255 + 1e-6):
    return np.abs(linear_to_srgb(np.asarray(a)[:, :3]) - linear_to_srgb(np.asarray(b)[:, :3])).max() <= tol


def splat_err(a: Splats, b: Splats):
    qd = np.abs(np.einsum("ij,ij->i", cv.quat_normalize(a.rotations), cv.quat_normalize(b.rotations))).min()
    return dict(pos=np.abs(a.positions - b.positions).max(), col=np.abs(a.colors - b.colors).max(),
                op=np.abs(a.opacities - b.opacities).max(),
                logs=np.abs(np.log(a.scales) - np.log(b.scales)).max(), quat=qd)


# --------------------------------------------------------------------------
# GLB structure helpers
# --------------------------------------------------------------------------

def glb_parts(path):
    data = open(path, "rb").read()
    magic, ver, length = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF" and ver == 2 and length == len(data)
    jl, jt = struct.unpack_from("<II", data, 12)
    assert jt == 0x4E4F534A and jl % 4 == 0
    js = data[20:20 + jl]
    assert js.rstrip(b" ") == js.rstrip()          # padded with spaces only
    doc = json.loads(js)
    binc = b""
    off = 20 + jl
    if off < len(data):
        bl, bt = struct.unpack_from("<II", data, off)
        assert bt == 0x004E4942 and bl % 4 == 0
        binc = data[off + 8:off + 8 + bl]
        assert off + 8 + bl == len(data)
    return doc, binc


def accessor_array(doc, binc, ai):
    a = doc["accessors"][ai]
    bv = doc["bufferViews"][a["bufferView"]]
    dt = np.dtype("<" + G.COMPONENT[a["componentType"]])
    nc = G.NCOMP[a["type"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    arr = np.frombuffer(binc, dt, a["count"] * nc, off).reshape(a["count"], nc)
    return arr


def check_glb_valid(path):
    doc, binc = glb_parts(path)
    assert doc["asset"]["version"] == "2.0"
    if binc:
        assert doc["buffers"][0]["byteLength"] <= len(binc) and len(binc) - doc["buffers"][0]["byteLength"] < 4
    for bv in doc.get("bufferViews", []):
        assert bv["byteOffset"] % 4 == 0
        assert bv["byteLength"] > 0
        assert bv["byteOffset"] + bv["byteLength"] <= len(binc)
    for i, a in enumerate(doc.get("accessors", [])):
        assert a["count"] > 0
        arr = accessor_array(doc, binc, i)
        if "min" in a:
            assert np.allclose(arr.min(axis=0), a["min"], rtol=0, atol=0)
            assert np.allclose(arr.max(axis=0), a["max"], rtol=0, atol=0)
    for m in doc.get("meshes", []):
        for p in m["primitives"]:
            pa = doc["accessors"][p["attributes"]["POSITION"]]
            assert "min" in pa and "max" in pa
            n = pa["count"]
            for k, v in p["attributes"].items():
                assert doc["accessors"][v]["count"] == n
            if "indices" in p:
                idx = accessor_array(doc, binc, p["indices"])
                assert idx.max() < n
                ct = doc["accessors"][p["indices"]]["componentType"]
                assert ct == (G.USHORT if n <= 65535 else G.UINT)
    assert "KHR_materials_emissive_strength" not in (doc.get("extensionsRequired") or [])
    return doc, binc


# --------------------------------------------------------------------------
# glTF / GLB
# --------------------------------------------------------------------------

def test_glb_mesh_roundtrip_positions_faces_colors_uvs(tmp_path):
    sc = mesh_scene()
    m0 = sc.objects["box"].data
    res = save_file(sc, str(tmp_path / "box.glb"))
    check_glb_valid(res["path"])
    o = only(load_file(res["path"]), "mesh")
    assert o.name == "box"
    m = o.data
    assert np.allclose(m.positions, m0.positions, atol=1e-6)
    assert np.array_equal(m.faces, m0.faces)
    assert np.abs(m.colors - m0.colors).max() <= 0.5 / 255 + 1e-6
    assert np.allclose(m.uvs, m0.uvs, atol=1e-6)
    assert tuple(o.location) == (0.0, 0.0, 0.0)


def test_glb_normals_written_for_smooth_meshes(tmp_path):
    sc = mesh_scene(normals=True)
    n0 = sc.objects["box"].data.normals
    res = save_file(sc, str(tmp_path / "s.glb"))
    doc, _ = check_glb_valid(res["path"])
    assert "NORMAL" in doc["meshes"][0]["primitives"][0]["attributes"]
    m = only(load_file(res["path"])).data
    assert np.allclose(m.normals, n0, atol=1e-5) and m.smooth
    res = save_file(mesh_scene(normals=False), str(tmp_path / "f.glb"))
    doc, _ = glb_parts(res["path"])
    assert "NORMAL" not in doc["meshes"][0]["primitives"][0]["attributes"]


def test_axis_conversion_c3d_z_is_gltf_y(tmp_path):
    sc = Scene()
    sc.add(Obj(name="tri", kind="mesh", data=Mesh(positions=[[0, 0, 1], [1, 0, 0], [0, -1, 0]], faces=[[0, 1, 2]])))
    res = save_file(sc, str(tmp_path / "a.glb"))
    doc, binc = glb_parts(res["path"])
    pos = accessor_array(doc, binc, doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
    assert np.allclose(pos[0], [0, 1, 0])          # c3d +Z -> glTF +Y
    assert np.allclose(pos[1], [1, 0, 0])
    assert np.allclose(pos[2], [0, 0, 1])          # c3d -Y (front) -> glTF +Z (toward the viewer)
    back = only(load_file(res["path"])).data.positions
    assert np.allclose(back, [[0, 0, 1], [1, 0, 0], [0, -1, 0]], atol=1e-7)


def test_glb_structure_and_alignment(tmp_path):
    sc = Scene()
    m = box_mesh()
    m.colors = m.colors[:, :3]                     # 3-channel colours still give VEC4 COLOR_0
    sc.add(Obj(name="a", kind="mesh", data=m))
    sc.add(Obj(name="b", kind="points", data=random_points(7)))
    sc.images["tex"] = (png_bytes(), "image/png")
    sc.materials["red"] = Material(name="red", color=(1, 0, 0, 1), texture="tex")
    sc.objects["a"].materials = ["red"]
    res = save_file(sc, str(tmp_path / "s.glb"))
    doc, binc = check_glb_valid(res["path"])
    col = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]]
    assert col["componentType"] == G.UBYTE and col["normalized"] and col["type"] == "VEC4"
    assert doc["meshes"][1]["primitives"][0]["mode"] == 0      # points
    assert doc["images"][0]["mimeType"] == "image/png"
    assert [n["name"] for n in doc["nodes"]] == ["a", "b"]                    # (the objects' own names)
    assert all("translation" not in n and "matrix" not in n for n in doc["nodes"])


def test_glb_materials_roundtrip(tmp_path):
    sc = mesh_scene()
    tex = png_bytes()
    sc.images["paint"] = (tex, "image/png")
    sc.materials["shiny"] = Material(name="shiny", color=(0.2, 0.4, 0.6, 1.0), metallic=0.9, roughness=0.1,
                                     preset="chrome", texture="paint", double_sided=False)
    sc.materials["glow"] = Material(name="glow", color=(1, 1, 1, 0.5), emission=(1.0, 0.5, 0.0),
                                    emission_strength=4.0, preset="neon")
    o = sc.objects["box"]
    o.materials = ["shiny", "glow"]
    o.data.face_materials = np.array([0] * 6 + [1] * 6)
    res = save_file(sc, str(tmp_path / "m.glb"))
    doc, _ = check_glb_valid(res["path"])
    assert "KHR_materials_emissive_strength" in doc["extensionsUsed"]
    assert len(doc["meshes"][0]["primitives"]) == 2
    s2 = load_file(res["path"])
    o2 = only(s2, "mesh")
    assert len(o2.materials) == 2
    a, b = (s2.materials[n] for n in o2.materials)
    assert np.allclose(a.color, (0.2, 0.4, 0.6, 1.0)) and a.metallic == pytest.approx(0.9)
    assert a.roughness == pytest.approx(0.1) and a.preset == "chrome" and a.double_sided is False
    assert s2.images[a.texture][0] == tex
    assert b.color[3] == pytest.approx(0.5)
    assert np.allclose(np.array(b.emission) * b.emission_strength, (4.0, 2.0, 0.0), atol=1e-5)
    assert b.preset == "neon"
    fm = o2.data.face_materials
    assert np.array_equal(np.sort(fm), np.array([0] * 6 + [1] * 6))
    # face -> material assignment survives (compare face centres per material)
    m0 = sc.objects["box"].data
    c0 = {tuple(np.round(m0.positions[f].mean(0), 4)): k for f, k in zip(m0.faces, m0.face_materials)}
    c1 = {tuple(np.round(o2.data.positions[f].mean(0), 4)): k for f, k in zip(o2.data.faces, fm)}
    assert c0 == c1


def test_glb_points_and_splat_centres(tmp_path):
    sc = Scene()
    pts = random_points(500)
    sc.add(Obj(name="cloud", kind="points", data=pts))
    res = save_file(sc, str(tmp_path / "p.glb"))
    check_glb_valid(res["path"])
    p2 = only(load_file(res["path"]), "points").data
    assert np.allclose(p2.positions, pts.positions, atol=1e-6)
    assert np.abs(p2.colors - pts.colors).max() <= 0.5 / 255 + 1e-6
    assert p2.point_size == pytest.approx(0.02)
    sc = Scene()
    s = random_splats(300)
    sc.add(Obj(name="gs", kind="splats", data=s))
    res = save_file(sc, str(tmp_path / "s.glb"), target="web")
    doc, _ = check_glb_valid(res["path"])
    assert doc["meshes"][0]["primitives"][0]["mode"] == 0
    p3 = only(load_file(res["path"]), "points").data
    assert np.allclose(p3.positions, s.positions, atol=1e-6)
    assert np.abs(p3.colors[:, :3] - srgb_to_linear(s.colors)).max() <= 0.5 / 255 + 1e-6   # COLOR_0 is linear


def test_glb_khr_gaussian_splatting_roundtrip(tmp_path):
    sc = Scene()
    s = random_splats(200, sh=1)
    sc.add(Obj(name="gs", kind="splats", data=s))
    res = save_file(sc, str(tmp_path / "k.glb"), khr_splats=True)
    doc, _ = check_glb_valid(res["path"])
    assert "KHR_gaussian_splatting" in doc["extensionsUsed"]
    s2 = only(load_file(res["path"]), "splats").data
    e = splat_err(s, s2)
    assert e["pos"] < 1e-6 and e["col"] < 1e-5 and e["op"] < 1e-6 and e["logs"] < 1e-5 and e["quat"] > 0.99999
    assert np.allclose(s2.sh_rest, s.sh_rest, atol=1e-5)


def test_glb_camera_light_roundtrip(tmp_path):
    sc = Scene()
    eye, target = np.array([0.0, -5.0, 1.5]), np.array([0.0, 0.0, 0.5])
    rot = look_at_matrix3(eye, target)
    from chimera3d.scene import matrix3_to_euler
    sc.add(Obj(name="cam", kind="camera", data=Camera(lens_mm=35.0, clip_start=0.1, clip_end=200.0),
               location=tuple(eye), rotation=matrix3_to_euler(rot)))
    lights = {"sun": Light(kind="sun", power=3.0, color=(1, 0.9, 0.8)),
              "bulb": Light(kind="point", power=500.0),
              "spot": Light(kind="spot", power=800.0, spot_angle=60.0, spot_blend=0.2),
              "panel": Light(kind="area", power=200.0, size=1.5)}
    for i, (n, l) in enumerate(lights.items()):
        sc.add(Obj(name=n, kind="light", data=l, location=(i, 1.0, 3.0), rotation=(30.0, 10.0 * i, 45.0)))
    res = save_file(sc, str(tmp_path / "cl.glb"))
    doc, _ = check_glb_valid(res["path"])
    assert [n["name"] for n in doc["nodes"]] == ["cam", "sun", "bulb", "spot", "panel"]     # (the objects' names)
    assert "KHR_lights_punctual" in doc["extensionsUsed"]
    assert "extensionsRequired" not in doc
    kinds = [lt["type"] for lt in doc["extensions"]["KHR_lights_punctual"]["lights"]]
    assert kinds == ["directional", "point", "spot", "spot"]
    pt = doc["extensions"]["KHR_lights_punctual"]["lights"][1]
    assert pt["intensity"] == pytest.approx(500 / (4 * math.pi) * 683)
    s2 = load_file(res["path"])
    c = s2.objects["cam"]
    assert c.data.lens_mm == pytest.approx(35.0) and c.data.clip_end == pytest.approx(200.0)
    assert np.allclose(c.location, eye, atol=1e-5)
    assert np.allclose(euler_to_matrix3(c.rotation), rot, atol=1e-5)
    for n, l in lights.items():
        o = s2.objects[n]
        assert o.data.kind == l.kind and o.data.power == pytest.approx(l.power)
        assert np.allclose(euler_to_matrix3(o.rotation), euler_to_matrix3(sc.objects[n].rotation), atol=1e-5)
        assert np.allclose(o.location, sc.objects[n].location, atol=1e-6)
    assert s2.objects["spot"].data.spot_angle == pytest.approx(60.0)
    assert s2.objects["spot"].data.spot_blend == pytest.approx(0.2)
    # without our extras, Blender's unit conversions apply
    for lt in doc["extensions"]["KHR_lights_punctual"]["lights"]:
        lt.pop("extras", None)
    for cam in doc["cameras"]:
        cam.pop("extras", None)
    gl = tmp_path / "noextras.gltf"
    _, binc = glb_parts(res["path"])
    doc["buffers"] = [{"byteLength": len(binc), "uri": "data:application/octet-stream;base64,"
                       + base64.b64encode(binc).decode()}] if binc else []
    if not binc:
        doc.pop("buffers", None)
    gl.write_text(json.dumps(doc))
    s3 = load_file(str(gl))
    assert s3.objects["bulb"].data.power == pytest.approx(500.0)
    assert s3.objects["sun"].data.power == pytest.approx(3.0)
    assert s3.objects["spot"].data.spot_angle == pytest.approx(60.0)
    assert s3.objects["cam"].data.lens_mm == pytest.approx(35.0, rel=1e-4)


def test_glb_camera_animation_and_cuts(tmp_path):
    sc = Scene(fps=24)
    n = 48
    t = np.arange(n)
    eye = np.stack([4 * np.cos(t / 10), 4 * np.sin(t / 10) - 4, 1 + 0.01 * t], 1)
    eye[24:] += [0, 0, 2]                                   # a jump: the cut at scene frame 25
    rots = np.stack([look_at_matrix3(e, (0, 0, 0.5)) for e in eye])
    q = cv.quat_continuous(cv.mat_to_quat(rots))
    lens = np.full(n, 35.0)
    lens[30:] = 50.0
    anim = CameraAnim(positions=eye, rotations=q, lens_mm=lens, preset="orbit", params={"cuts": [25], "bpm": 120})
    from chimera3d.scene import matrix3_to_euler
    sc.add(Obj(name="cam", kind="camera", data=Camera(lens_mm=35.0, anim=anim), location=tuple(eye[0]),
               rotation=matrix3_to_euler(rots[0])))
    res = save_file(sc, str(tmp_path / "anim.glb"))
    doc, binc = check_glb_valid(res["path"])
    an = doc["animations"][0]
    times = accessor_array(doc, binc, an["samplers"][0]["input"])[:, 0]
    assert len(times) == n + 2 and np.all(np.diff(times) > 0)
    assert all(s["interpolation"] == "LINEAR" for s in an["samplers"])
    tr = accessor_array(doc, binc, an["samplers"][0]["output"])
    k = int(np.argmin(np.abs(times - 25 / 24.0)))           # key at the cut frame (scene frame 25)
    assert times[k] == pytest.approx(25 / 24.0)
    # switch 0.25 frame before the cut: frame 24 (+-0.25 motion blur) sees only the old pose,
    # frame 25 (+-0.25) only the new one
    assert times[k - 1] == pytest.approx(24.75 / 24.0, abs=1e-6) and np.allclose(tr[k - 1], tr[k])
    assert times[k - 2] == pytest.approx(24.73 / 24.0, abs=1e-6) and np.allclose(tr[k - 2], tr[k - 3])
    assert times[0] == pytest.approx(1 / 24.0)               # key times are scene frame / fps
    t_blur = np.linspace(24 / 24.0 - 0.25 / 24, 24 / 24.0 + 0.25 / 24, 11)
    zs = np.interp(t_blur, times, tr[:, 1])                  # glTF Y = c3d Z (jumps by 2 at the cut)
    assert np.ptp(zs) < 0.05
    assert "KHR_animation_pointer" in doc["extensionsUsed"]
    s2 = load_file(res["path"])
    a2 = s2.objects["cam"].data.anim
    assert a2.n_frames == n and a2.preset == "orbit" and a2.params.get("cuts") == [25]
    assert np.allclose(a2.positions, eye, atol=1e-5)
    assert np.allclose(cv.quat_to_mats(a2.rotations), rots, atol=1e-5)
    assert np.allclose(a2.lens_mm, lens, atol=1e-3)
    # web target: no animation pointer (viewers may not know it)
    res = save_file(sc, str(tmp_path / "anim_web.glb"), target="web")
    doc, _ = glb_parts(res["path"])
    assert "KHR_animation_pointer" not in (doc.get("extensionsUsed") or [])


def test_glb_parent_transforms_are_baked(tmp_path):
    sc = Scene()
    sc.add(Obj(name="root", kind="empty", location=(1, 2, 3), rotation=(0, 0, 90), scale=(2, 2, 2)))
    m = box_mesh(colors=False, uvs=False)
    sc.add(Obj(name="kid", kind="mesh", data=m, parent="root", location=(1, 0, 0)))
    want = sc.world_positions("kid")
    res = save_file(sc, str(tmp_path / "p.glb"))
    got = only(load_file(res["path"]), "mesh").data.positions
    assert np.allclose(got, want, atol=1e-5)


def test_glb_mirrored_object_keeps_outward_winding(tmp_path):
    sc = Scene()
    m = box_mesh(colors=False, uvs=False)
    sc.add(Obj(name="m", kind="mesh", data=m, scale=(-1, 1, 1)))
    res = save_file(sc, str(tmp_path / "mir.glb"))
    m2 = only(load_file(res["path"])).data
    c = m2.positions.mean(0)
    fc = m2.positions[m2.faces].mean(1)
    assert (np.einsum("ij,ij->i", m2.face_normals(), fc - c) > 0).all()


def test_gltf_json_with_data_uri_roundtrip(tmp_path):
    sc = mesh_scene()
    res = save_file(sc, str(tmp_path / "x.gltf"))
    assert res["format"] == "gltf"
    doc = json.loads(open(res["path"]).read())
    assert doc["buffers"][0]["uri"].startswith("data:")
    m = only(load_file(res["path"])).data
    assert np.allclose(m.positions, sc.objects["box"].data.positions, atol=1e-6)


# ---- hand-made glTF files for reader features

class GB:
    def __init__(self):
        self.bin = bytearray()
        self.doc = {"asset": {"version": "2.0"}, "bufferViews": [], "accessors": [], "meshes": [], "nodes": [],
                    "scenes": [{"nodes": []}], "scene": 0}

    def view(self, data, stride=None):
        self.bin += b"\0" * ((-len(self.bin)) % 4)
        v = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if stride:
            v["byteStride"] = stride
        self.bin += data
        self.doc["bufferViews"].append(v)
        return len(self.doc["bufferViews"]) - 1

    def acc(self, view, ct, typ, count, offset=0, normalized=False, **extra):
        a = {"componentType": ct, "type": typ, "count": count}
        if view is not None:
            a["bufferView"] = view
        if offset:
            a["byteOffset"] = offset
        if normalized:
            a["normalized"] = True
        a.update(extra)
        self.doc["accessors"].append(a)
        return len(self.doc["accessors"]) - 1

    def arr(self, a, ct, typ, normalized=False):
        a = np.ascontiguousarray(a)
        n = len(a)
        return self.acc(self.view(a.tobytes()), ct, typ, n, normalized=normalized)

    def mesh(self, prims, name="m"):
        self.doc["meshes"].append({"name": name, "primitives": prims})
        return len(self.doc["meshes"]) - 1

    def node(self, root=True, **kw):
        self.doc["nodes"].append(kw)
        i = len(self.doc["nodes"]) - 1
        if root:
            self.doc["scenes"][0]["nodes"].append(i)
        return i

    def glb(self):
        self.bin += b"\0" * ((-len(self.bin)) % 4)
        self.doc["buffers"] = [{"byteLength": len(self.bin)}]
        return G.glb_bytes(self.doc, bytes(self.bin))


def test_reader_interleaved_stride_normalized_and_sparse(tmp_path):
    g = GB()
    # interleaved: position int16 normalized (x,y,z,pad) + colour u8 normalized, stride 12
    pos = np.array([[0, 0, 0], [32767, 0, 0], [0, 32767, 0], [0, 0, -32767]], np.int16)
    col = np.array([[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 255, 128]], np.uint8)
    rec = np.zeros(4, dtype=[("p", "<i2", (3,)), ("pad", "<i2"), ("c", "u1", (4,))])
    rec["p"], rec["c"] = pos, col
    v = g.view(rec.tobytes(), stride=12)
    pa = g.acc(v, 5122, "VEC3", 4, normalized=True)
    ca = g.acc(v, 5121, "VEC4", 4, offset=8, normalized=True)
    # sparse accessor on top of zeros: moves vertex 3 to (0, 0, -0.5) via a float accessor
    ix = g.view(np.array([3], np.uint16).tobytes())
    vals = g.view(np.array([[0.25, 0.0, 0.0]], np.float32).tobytes())
    sp = g.acc(None, 5126, "VEC3", 4, sparse={"count": 1, "indices": {"bufferView": ix, "componentType": 5123},
                                              "values": {"bufferView": vals}})
    ind = g.arr(np.array([0, 1, 2, 0, 2, 3], np.uint8), 5121, "SCALAR")
    mi = g.mesh([{"attributes": {"POSITION": pa, "COLOR_0": ca, "_EXTRA": sp}, "indices": ind}])
    g.node(mesh=mi, name="Q")
    path = tmp_path / "q.glb"
    path.write_bytes(g.glb())
    m = only(load_file(str(path))).data
    want = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0]], np.float64)   # glTF -> c3d
    assert np.allclose(m.positions, want, atol=1e-6)
    assert np.allclose(m.colors[3], [1, 1, 1, 128 / 255], atol=1e-6)
    assert m.faces.shape == (2, 3)
    r = G._Reader(json.loads(json.dumps(g.doc)), bytes(g.bin), str(tmp_path), "q.glb")
    assert np.allclose(r.accessor(sp)[3], [0.25, 0, 0]) and np.allclose(r.accessor(sp)[:3], 0)


def test_reader_strip_fan_points_lines_and_hierarchy(tmp_path):
    g = GB()
    pos = g.arr(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 2, 0]], np.float32), 5126, "VEC3")
    strip = g.arr(np.arange(5, dtype=np.uint16), 5123, "SCALAR")
    m_strip = g.mesh([{"attributes": {"POSITION": pos}, "indices": strip, "mode": 5},
                      {"attributes": {"POSITION": pos}, "mode": 1}], name="strip")
    m_fan = g.mesh([{"attributes": {"POSITION": pos}, "mode": 6}], name="fan")
    m_pts = g.mesh([{"attributes": {"POSITION": pos}, "mode": 0}], name="dots")
    child = g.node(root=False, mesh=m_strip, name="kid", translation=[0, 0, 5])
    mat = np.eye(4)
    mat[:3, 3] = [10, 0, 0]
    g.node(name="parent", matrix=mat.T.reshape(-1).tolist(), children=[child])
    g.node(mesh=m_fan, name="fan", scale=[2, 2, 2])
    g.node(mesh=m_pts, name="dots")
    path = tmp_path / "s.glb"
    path.write_bytes(g.glb())
    sc = load_file(str(path))
    kid = sc.objects["kid"].data
    assert kid.n_faces == 3
    # consistent winding: all strip triangles face the same way (+Z in glTF = -Y in c3d)
    assert (kid.face_normals()[:, 1] < 0).all()
    assert np.allclose(kid.positions.min(0), [10, -5, 0])     # matrix + TRS baked, then Y-up -> Z-up
    fan = sc.objects["fan"].data
    assert fan.n_faces == 3 and np.allclose(fan.positions.max(0), [2, 0, 4])
    assert sc.objects["dots"].kind == "points" and sc.objects["dots"].data.n_points == 5
    assert any("line" in n for n in sc.meta["io_notes"])


def test_reader_lights_cameras_conversions(tmp_path):
    g = GB()
    g.doc["extensions"] = {"KHR_lights_punctual": {"lights": [
        {"type": "point", "intensity": 683 / (4 * math.pi)},
        {"type": "directional", "intensity": 683.0, "color": [1, 0, 0]},
        {"type": "spot", "intensity": 683 / (4 * math.pi), "spot": {"outerConeAngle": math.pi / 6,
                                                                       "innerConeAngle": math.pi / 12}}]}}
    for i in range(3):
        g.node(name=f"L{i}", translation=[0, 3, 0], extensions={"KHR_lights_punctual": {"light": i}})
    g.doc["cameras"] = [{"type": "perspective", "perspective": {"yfov": 2 * math.atan(18 / 50 / 1.5),
                                                                 "aspectRatio": 1.5, "znear": 0.1}}]
    g.node(name="cam", camera=0, translation=[0, 1, 10])
    path = tmp_path / "l.glb"
    path.write_bytes(g.glb())
    sc = load_file(str(path))
    assert sc.objects["L0"].data.power == pytest.approx(1.0)           # 1 W like Blender's importer
    assert sc.objects["L1"].data.kind == "sun" and sc.objects["L1"].data.power == pytest.approx(1.0)
    sp = sc.objects["L2"].data
    assert sp.spot_angle == pytest.approx(60.0) and sp.spot_blend == pytest.approx(0.5)
    assert np.allclose(sc.objects["L0"].location, [0, 0, 3])
    cam = sc.objects["cam"]
    assert cam.data.lens_mm == pytest.approx(50.0, rel=1e-6)
    assert np.allclose(cam.location, [0, -10, 1])
    # unrotated glTF camera looks down glTF -Z = c3d +Y, up glTF +Y = c3d +Z
    r = euler_to_matrix3(cam.rotation)
    assert np.allclose(r @ [0, 0, -1], [0, 1, 0], atol=1e-6) and np.allclose(r @ [0, 1, 0], [0, 0, 1], atol=1e-6)


def test_reader_skin_rest_pose(tmp_path):
    g = GB()
    pos = g.arr(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), 5126, "VEC3")
    joints = g.arr(np.zeros((3, 4), np.uint8), 5121, "VEC4")
    w = np.zeros((3, 4), np.float32)
    w[:, 0] = 1
    weights = g.arr(w, 5126, "VEC4")
    ib = g.arr(np.eye(4, dtype=np.float32).reshape(1, 16), 5126, "MAT4")
    mi = g.mesh([{"attributes": {"POSITION": pos, "JOINTS_0": joints, "WEIGHTS_0": weights}}])
    j = g.node(name="bone", translation=[0, 0, 2])
    g.node(name="skinned", mesh=mi, skin=0, translation=[100, 0, 0])      # node transform must be ignored
    g.doc["skins"] = [{"joints": [j], "inverseBindMatrices": ib}]
    path = tmp_path / "sk.glb"
    path.write_bytes(g.glb())
    m = only(load_file(str(path)), "mesh").data
    assert np.allclose(m.positions, [[0, -2, 0], [1, -2, 0], [0, -2, 1]], atol=1e-6)


def test_reader_external_bin_and_texture(tmp_path):
    g = GB()
    pos = g.arr(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), 5126, "VEC3")
    uv = g.arr(np.array([[0, 0], [1, 0], [0, 1]], np.float32), 5126, "VEC2")
    mi = g.mesh([{"attributes": {"POSITION": pos, "TEXCOORD_0": uv}, "material": 0}])
    g.node(mesh=mi, name="t")
    g.doc["materials"] = [{"name": "tex", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]
    g.doc["textures"] = [{"source": 0}]
    g.doc["images"] = [{"uri": "my%20tex.png"}]
    g.doc["buffers"] = [{"byteLength": len(g.bin), "uri": "data.bin"}]
    (tmp_path / "data.bin").write_bytes(bytes(g.bin))
    (tmp_path / "my tex.png").write_bytes(png_bytes())
    (tmp_path / "t.gltf").write_text(json.dumps(g.doc))
    sc = load_file(str(tmp_path / "t.gltf"))
    o = only(sc, "mesh")
    mat = sc.materials[o.materials[0]]
    assert sc.images[mat.texture][1] == "image/png"
    assert np.allclose(o.data.uvs, [[0, 1], [1, 1], [0, 0]])               # v flipped to Blender's convention
    (tmp_path / "data.bin").unlink()
    with pytest.raises(C3DError, match="data.bin"):
        load_file(str(tmp_path / "t.gltf"))


def test_reader_data_uri_image_and_buffer(tmp_path):
    g = GB()
    pos = g.arr(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), 5126, "VEC3")
    mi = g.mesh([{"attributes": {"POSITION": pos}, "material": 0}])
    g.node(mesh=mi, name="t")
    tex = png_bytes()
    g.doc["materials"] = [{"name": "MX_bad", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
                                                                     "baseColorFactor": [0.5, 0.5, 0.5, 1]},
                           "emissiveFactor": [1, 0.5, 0], "alphaMode": "MASK",
                           "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 3.0}}}]
    g.doc["textures"] = [{"source": 0}]
    g.doc["images"] = [{"uri": "data:image/png;base64," + base64.b64encode(tex).decode()}]
    g.doc["buffers"] = [{"byteLength": len(g.bin),
                         "uri": "data:application/octet-stream;base64," + base64.b64encode(bytes(g.bin)).decode()}]
    (tmp_path / "u.gltf").write_text(json.dumps(g.doc))
    sc = load_file(str(tmp_path / "u.gltf"))
    mat = sc.materials[only(sc).materials[0]]
    assert not mat.name.startswith("MX_")
    assert sc.images[mat.texture] == (tex, "image/png")
    assert mat.emission_strength == pytest.approx(3.0) and mat.preset == "emissive"
    assert mat.metallic == pytest.approx(1.0)                 # glTF default metallicFactor


def test_draco_without_blender_gives_clear_error(tmp_path, monkeypatch):
    g = GB()
    g.doc["extensionsUsed"] = ["KHR_draco_mesh_compression"]
    g.doc["extensionsRequired"] = ["KHR_draco_mesh_compression"]
    pa = g.acc(None, 5126, "VEC3", 3)
    g.mesh([{"attributes": {"POSITION": pa}, "extensions": {"KHR_draco_mesh_compression": {"bufferView": 0,
                                                                                          "attributes": {}}}}])
    g.view(b"\0\0\0\0")
    g.node(mesh=0)
    (tmp_path / "d.glb").write_bytes(g.glb())
    from chimera3d import config
    monkeypatch.setattr(config, "blender_path", lambda: None)
    with pytest.raises(C3DError, match="Draco"):
        load_file(str(tmp_path / "d.glb"))


# --------------------------------------------------------------------------
# mixxer profile and export_smallest
# --------------------------------------------------------------------------

def test_mixxer_profile(tmp_path):
    sc = Scene()
    sc.add(Obj(name="Depth_Mesh", kind="mesh", data=grid_mesh()))
    sc.add(Obj(name="cam", kind="camera", data=Camera()))
    res = export_smallest(sc, str(tmp_path / "depth__mesh"), target="mixxer")
    assert res["format"] == "glb" and res["path"].endswith("depth__mesh.glb")
    assert [c["format"] for c in res["candidates"]] == ["glb"]
    doc, binc = check_glb_valid(res["path"])
    assert "extensionsRequired" not in doc and "extensionsUsed" not in doc
    assert len(doc["nodes"]) == 1 and len(doc["meshes"]) == 1
    assert doc["nodes"][0]["name"] == "C3D_depth" and doc["meshes"][0]["name"] == "C3D_depth"
    prim = doc["meshes"][0]["primitives"]
    assert len(prim) == 1 and prim[0]["mode"] == 4
    attrs = prim[0]["attributes"]
    assert set(attrs) == {"POSITION", "COLOR_0"}
    c = doc["accessors"][attrs["COLOR_0"]]
    # 16-bit: glTF colours are linear and Blender (Mixxer's loader) keeps 8-bit sRGB (8-bit linear banded darks)
    assert c["componentType"] == G.USHORT and c["normalized"] is True and c["type"] == "VEC4"
    assert doc["accessors"][prim[0]["indices"]]["componentType"] == G.USHORT
    assert doc["materials"][0]["name"] == "C3D_depth"
    assert "cameras" not in doc
    m = only(load_file(res["path"]), "mesh").data
    assert np.allclose(m.positions, sc.objects["Depth_Mesh"].data.positions, atol=1e-6)


def test_mixxer_big_mesh_uses_uint32(tmp_path):
    sc = Scene()
    sc.add(Obj(name="big", kind="mesh", data=grid_mesh(300, 250)))
    res = export_smallest(sc, str(tmp_path / "big__mesh"), target="mixxer")
    doc, _ = check_glb_valid(res["path"])
    assert doc["accessors"][doc["meshes"][0]["primitives"][0]["indices"]]["componentType"] == G.UINT


def test_mixxer_points_become_tiny_triangles(tmp_path):
    sc = Scene()
    sc.add(Obj(name="cloud", kind="points", data=random_points(30000)))
    res = export_smallest(sc, str(tmp_path / "cloud__mesh"), target="mixxer")
    doc, _ = check_glb_valid(res["path"])
    prim = doc["meshes"][0]["primitives"][0]
    assert prim["mode"] == 4
    n = doc["accessors"][prim["attributes"]["POSITION"]]["count"]
    assert n <= 65535 and doc["accessors"][prim["indices"]]["componentType"] == G.USHORT
    m = only(load_file(res["path"])).data
    assert m.n_faces <= cv.MIXXER_MAX_POINTS and m.n_faces > 0.9 * cv.MIXXER_MAX_POINTS
    assert (m.face_normals()[:, 1] < -0.999).all()          # every triangle faces the front (-Y)
    assert res["groups"][0]["info"]["downsampled"]


def test_mixxer_splats_and_textures_bake_to_vertex_colours(tmp_path):
    sc = Scene()
    sc.add(Obj(name="gs", kind="splats", data=random_splats(100)))
    res = export_smallest(sc, str(tmp_path / "gs__mesh"), target="mixxer")
    m = only(load_file(res["path"])).data
    assert m.n_faces == 100 and m.colors is not None
    # a red textured quad comes out with red vertex colours
    sc = Scene()
    q = Mesh(positions=[[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], faces=[[0, 1, 2], [0, 2, 3]],
             uvs=[[0.5, 0.25], [0.6, 0.25], [0.6, 0.3], [0.5, 0.3]])
    sc.images["red"] = (png_bytes(8, 8, (255, 0, 0, 255)), "image/png")
    sc.materials["m"] = Material(name="m", color=(1, 1, 1, 1), texture="red")
    sc.add(Obj(name="quad", kind="mesh", data=q, materials=["m"]))
    res = export_smallest(sc, str(tmp_path / "quad__mesh"), target="mixxer")
    m = only(load_file(res["path"])).data
    assert np.allclose(m.colors[:, :3], [1, 0, 0], atol=0.01)


def test_export_smallest_choices_per_target(tmp_path):
    # mesh -> blender: glb vs ply (draco only with allow_blender)
    sc = Scene()
    sc.add(Obj(name="g", kind="mesh", data=grid_mesh(60, 40)))
    r = export_smallest(sc, str(tmp_path / "g"), target="blender")
    fm = [c["format"] for c in r["candidates"]]
    assert fm[:2] == ["glb", "ply"] and r["format"] == "glb"
    assert any(c.get("skipped") == "off" for c in r["candidates"])
    assert r["bytes"] == min(c["bytes"] for c in r["candidates"] if c["bytes"])
    assert r["bytes"] == os.path.getsize(r["path"])
    # points -> blender: a PLY (Chimera Splat's Import Point Cloud draws it; GLB POINTS render nothing there)
    sc = Scene()
    sc.add(Obj(name="p", kind="points", data=random_points(5000)))
    r = export_smallest(sc, str(tmp_path / "p"), target="blender")
    assert r["format"] == "ply" and [c["format"] for c in r["candidates"]] == ["ply"]
    assert only(load_file(r["path"]), "points").data.n_points == 5000
    # splats -> blender: spz beats the 3DGS ply; web: glb points; mixxer: glb mesh
    sc = Scene()
    sc.add(Obj(name="s", kind="splats", data=random_splats(3000)))
    r = export_smallest(sc, str(tmp_path / "s"), target="blender")
    assert r["format"] == "spz" and {c["format"] for c in r["candidates"]} == {"spz", "ply"}
    r = export_smallest(sc, str(tmp_path / "s_web"), target="web")
    assert r["format"] == "glb"
    assert only(load_file(r["path"])).kind == "points"
    r = export_smallest(sc, str(tmp_path / "s_mx"), target="mixxer")
    assert only(load_file(r["path"])).kind == "mesh"
    # mixed mesh + splats for blender: two files
    sc.add(Obj(name="g", kind="mesh", data=grid_mesh()))
    r = export_smallest(sc, str(tmp_path / "mix"), target="blender")
    assert len(r["groups"]) == 2 and r["path"].endswith("mix.glb") and r["files"][1].endswith("mix__splats.spz")


def test_export_smallest_ignores_extension_and_textured_mesh_skips_ply(tmp_path):
    sc = mesh_scene()
    sc.images["t"] = (png_bytes(), "image/png")
    sc.materials["m"] = Material(name="m", texture="t")
    sc.objects["box"].materials = ["m"]
    r = export_smallest(sc, str(tmp_path / "box.obj"), target="blender")
    assert r["path"].endswith("box.glb")
    assert [c["format"] for c in r["candidates"] if c["bytes"]] == ["glb"]


def test_unknown_target_and_format_messages():
    from chimera3d.io import normalize_format, normalize_target
    assert normalize_target("Mixer") == "mixxer"
    assert normalize_format("GLTF2") == "gltf"
    with pytest.raises(C3DError, match="blender, mixxer, web"):
        normalize_target("unity")


# --------------------------------------------------------------------------
# OBJ
# --------------------------------------------------------------------------

def test_obj_roundtrip_with_material_texture_and_colors(tmp_path):
    sc = mesh_scene(normals=True)
    tex = png_bytes()
    sc.images["wood"] = (tex, "image/png")
    sc.materials["wood"] = Material(name="wood", color=(0.5, 0.25, 0.1, 0.8), metallic=0.3, roughness=0.6,
                                    emission=(0.1, 0.2, 0.3), emission_strength=1.0, texture="wood")
    sc.objects["box"].materials = ["wood"]
    m0 = sc.objects["box"].data
    res = save_file(sc, str(tmp_path / "box.obj"), normals=True)
    names = sorted(os.path.basename(p) for p in res["files"])
    assert names == ["box.mtl", "box.obj", "box_wood.png"]
    text = open(res["path"]).read()
    assert "mtllib box.mtl" in text and "usemtl wood" in text
    sc2 = load_file(res["path"])
    o = only(sc2, "mesh")
    m = o.data
    assert m.n_faces == m0.n_faces and m.n_verts == m0.n_verts
    assert np.allclose(m.positions, m0.positions, atol=2e-6)
    assert srgb_close(m.colors, m0.colors, tol=1e-4)
    assert np.allclose(m.uvs, m0.uvs, atol=2e-6)
    assert np.allclose(m.normals, m0.normals, atol=1e-3)
    mat = sc2.materials[o.materials[0]]
    assert np.allclose(mat.color, (0.5, 0.25, 0.1, 0.8), atol=1e-5)
    assert mat.metallic == pytest.approx(0.3) and mat.roughness == pytest.approx(0.6)
    assert np.allclose(np.array(mat.emission) * mat.emission_strength, (0.1, 0.2, 0.3), atol=1e-5)
    assert sc2.images[mat.texture][0] == tex


def test_obj_reader_features(tmp_path):
    (tmp_path / "m.mtl").write_text("newmtl red\nKd 1 0 0\nd 0.5\nnewmtl blue\nKd 0 0 1\nKe 0 0 2\n"
                                    "map_Kd -s 1 1 1 missing.png\n")
    text = """# test
mtllib m.mtl
o quad
v 0 0 0 1 0 0
v 1 0 0 0 1 0
v 1 1 0 0 0 1
v 0 1 0 1 1 1
vt 0 0
vt 1 0
vt 1 1
vt 0 1
usemtl red
f 1/1 2/2 3/3 4/4
o tri
v 0 0 1
v 1 0 1
v 0 1 1
usemtl blue
f -3 -2 -1
l 1 2
"""
    (tmp_path / "m.obj").write_text(text)
    sc = load_file(str(tmp_path / "m.obj"))
    q, t = sc.objects["quad"], sc.objects["tri"]
    assert q.data.n_faces == 2 and q.data.n_verts == 4 and t.data.n_faces == 1
    # Y-up file -> Z-up: obj (0,1,0) -> c3d (0,0,1)
    assert np.allclose(q.data.positions.max(0), [1, 0, 1])
    assert np.allclose(t.data.positions[:, 1], -1)
    # v x y z r g b colours are sRGB
    assert np.allclose(q.data.colors[0], [1, 0, 0, 1]) and np.allclose(q.data.colors[3], [1, 1, 1, 1])
    assert q.data.uvs is not None and t.data.uvs is None
    red, blue = sc.materials[q.materials[0]], sc.materials[t.materials[0]]
    assert red.color == pytest.approx((1, 0, 0, 0.5)) and blue.emission_strength > 0
    notes = " ".join(sc.meta["io_notes"])
    assert "missing.png" in notes and "line" in notes


def test_obj_groups_ngons_and_points(tmp_path):
    text = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0.5 1.5 0\nv 0 1 0\ng a\nf 1 2 3 4 5\ng b\nf 1//1 3//1 5//1\nvn 0 0 1\n"
    (tmp_path / "g.obj").write_text(text)
    sc = load_file(str(tmp_path / "g.obj"))
    assert set(sc.objects) == {"a", "b"}
    assert sc.objects["a"].data.n_faces == 3                  # pentagon fan
    (tmp_path / "pts.obj").write_text("v 0 0 0 255 0 0\nv 1 2 3 0 255 0\n")
    p = only(load_file(str(tmp_path / "pts.obj")), "points").data
    assert p.n_points == 2 and np.allclose(p.colors[1], [0, 1, 0, 1])
    assert np.allclose(p.positions[1], [1, -3, 2])


def test_obj_points_and_splats_written_as_vertices(tmp_path):
    sc = Scene()
    pts = random_points(50)
    sc.add(Obj(name="cloud", kind="points", data=pts))
    res = save_file(sc, str(tmp_path / "c.obj"))
    p2 = only(load_file(res["path"]), "points").data
    assert np.allclose(p2.positions, pts.positions, atol=2e-6)
    assert srgb_close(p2.colors, pts.colors, tol=1e-4)
    # mixed with a mesh: the vertex-only object comes back as points
    sc.add(Obj(name="box", kind="mesh", data=box_mesh()))
    sc.add(Obj(name="gs", kind="splats", data=random_splats(30)))
    res = save_file(sc, str(tmp_path / "mixed.obj"))
    s2 = load_file(res["path"])
    assert {(o.name, o.kind) for o in s2.objects.values()} == {("box", "mesh"), ("cloud", "points"), ("gs", "points")}
    assert s2.objects["cloud"].data.n_points == 50 and s2.objects["box"].data.n_faces == 12


# --------------------------------------------------------------------------
# PLY
# --------------------------------------------------------------------------

def test_ply_mesh_roundtrip(tmp_path):
    sc = mesh_scene(normals=True)
    m0 = sc.objects["box"].data
    res = save_file(sc, str(tmp_path / "b.ply"))
    m = only(load_file(res["path"]), "mesh").data
    assert np.allclose(m.positions, m0.positions) and np.array_equal(m.faces, m0.faces)
    assert srgb_close(m.colors, m0.colors)
    assert np.allclose(m.uvs, m0.uvs) and np.allclose(m.normals, m0.normals, atol=1e-6)


def test_ply_points_roundtrip_and_alpha(tmp_path):
    sc = Scene()
    pts = random_points(1000)
    pts.colors[:10, 3] = 0.5
    sc.add(Obj(name="p", kind="points", data=pts))
    res = save_file(sc, str(tmp_path / "p.ply"))
    hdr = open(res["path"], "rb").read(400)
    assert b"property uchar alpha" in hdr and b"binary_little_endian" in hdr
    p = only(load_file(res["path"]), "points").data
    assert np.allclose(p.positions, pts.positions, atol=1e-6) and srgb_close(p.colors, pts.colors)
    assert np.abs(p.colors[:, 3] - pts.colors[:, 3]).max() <= 0.5 / 255 + 1e-6


def test_ply_ascii_and_big_endian_with_mixed_ngons(tmp_path):
    hdr = ("ply\nformat {fmt} 1.0\ncomment hi\nelement vertex 5\nproperty float x\nproperty float y\n"
           "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
           "element face 2\nproperty list uchar int vertex_indices\nelement edge 1\nproperty int a\n"
           "property int b\nend_header\n")
    verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 2, 0]], np.float32)
    rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128], [0, 0, 0]], np.uint8)
    body = "\n".join(" ".join(map(str, list(v) + list(c))) for v, c in zip(verts, rgb))
    (tmp_path / "a.ply").write_text(hdr.format(fmt="ascii") + body + "\n4 0 1 2 3\n3 3 2 4\n0 1\n")
    m = only(load_file(str(tmp_path / "a.ply"))).data
    assert m.n_faces == 3 and np.allclose(m.positions, verts)
    assert np.allclose(m.colors[3, :3], srgb_to_linear([128 / 255] * 3))
    # binary big endian, same content
    vrec = np.zeros(5, dtype=[("p", ">f4", (3,)), ("c", "u1", (3,))])
    vrec["p"], vrec["c"] = verts, rgb
    f1 = struct.pack(">B4i", 4, 0, 1, 2, 3) + struct.pack(">B3i", 3, 3, 2, 4)
    data = hdr.format(fmt="binary_big_endian").encode() + vrec.tobytes() + f1 + struct.pack(">2i", 0, 1)
    (tmp_path / "be.ply").write_bytes(data)
    m2 = only(load_file(str(tmp_path / "be.ply"))).data
    assert np.array_equal(m2.faces, m.faces) and np.allclose(m2.colors, m.colors)


def test_ply_index_types_and_vertex_only(tmp_path):
    hdr = ("ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty double x\nproperty double y\n"
           "property double z\nelement face 1\nproperty list uint8 uint16 vertex_index\nend_header\n")
    data = hdr.encode() + np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], "<f8").tobytes() + struct.pack("<B3H", 3, 0, 1, 2)
    (tmp_path / "u16.ply").write_bytes(data)
    m = only(load_file(str(tmp_path / "u16.ply"))).data
    assert m.n_faces == 1 and np.array_equal(m.faces[0], [0, 1, 2])
    hdr = "ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
    (tmp_path / "v.ply").write_text(hdr + "0 0 0\n1 2 3\n")
    p = only(load_file(str(tmp_path / "v.ply")))
    assert p.kind == "points" and np.allclose(p.data.positions[1], [1, 2, 3])        # Z-up as-is


@pytest.mark.parametrize("frame", ["opencv", "zup"])
def test_ply_3dgs_roundtrip_both_frames(tmp_path, frame):
    sc = Scene()
    s = random_splats(800, sh=3)
    sc.add(Obj(name="gs", kind="splats", data=s))
    res = save_file(sc, str(tmp_path / "gs.ply"), frame=frame)
    head = open(res["path"], "rb").read(2000)
    assert b"f_rest_44" in head and b"property float opacity" in head
    assert (b"frame=OpenCV" in head) == (frame == "opencv")
    s2 = only(load_file(res["path"]), "splats").data            # auto-detects our frame comment
    e = splat_err(s, s2)
    assert e["pos"] < 1e-5 and e["col"] < 1e-6 and e["op"] < 1e-6 and e["logs"] < 1e-5 and e["quat"] > 0.99999
    assert np.allclose(s2.sh_rest, s.sh_rest, atol=1e-5)


def test_ply_3dgs_opencv_axes_and_activations(tmp_path):
    # one splat written by hand in the INRIA layout (OpenCV: y down, z forward)
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
             "rot_0", "rot_1", "rot_2", "rot_3"]
    vals = [1, 2, 3, 0, 1, -1, 0.0, math.log(0.1), math.log(0.2), math.log(0.3), 2, 0, 0, 0]
    hdr = "ply\nformat binary_little_endian 1.0\nelement vertex 1\n" + \
        "".join(f"property float {n}\n" for n in names) + "end_header\n"
    (tmp_path / "one.ply").write_bytes(hdr.encode() + np.array(vals, "<f4").tobytes())
    s = only(load_file(str(tmp_path / "one.ply"))).data
    assert np.allclose(s.positions[0], [1, 3, -2])               # OpenCV (x, y, z) -> c3d (x, z, -y)
    assert np.allclose(s.colors[0], [0.5, 0.5 + cv.SH_C0, 0.5 - cv.SH_C0], atol=1e-6)
    assert s.opacities[0] == pytest.approx(0.5)
    assert np.allclose(s.scales[0], [0.1, 0.2, 0.3], atol=1e-6)
    r = cv.quat_to_mats(s.rotations)[0]
    assert np.allclose(r, cv.CV_TO_C3D, atol=1e-6)                # identity in OpenCV = Rx(-90) in c3d
    s_as_is = only(load_file(str(tmp_path / "one.ply"), frame="zup")).data
    assert np.allclose(s_as_is.positions[0], [1, 2, 3])


def test_ply_errors(tmp_path):
    (tmp_path / "bad.ply").write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 10\n"
                                       b"property float x\nproperty float y\nproperty float z\nend_header\n" + b"\0" * 20)
    with pytest.raises(C3DError, match="truncated"):
        load_file(str(tmp_path / "bad.ply"))
    (tmp_path / "nohdr.ply").write_bytes(b"ply\nformat ascii 1.0\nelement vertex 1\n")
    with pytest.raises(C3DError, match="end_header"):
        load_file(str(tmp_path / "nohdr.ply"))
    (tmp_path / "notply.ply").write_bytes(b"hello world")
    with pytest.raises(C3DError, match="PLY"):
        load_file(str(tmp_path / "notply.ply"))


def test_ply_mixed_kinds_error(tmp_path):
    sc = Scene()
    sc.add(Obj(name="m", kind="mesh", data=box_mesh()))
    sc.add(Obj(name="p", kind="points", data=random_points(5)))
    with pytest.raises(C3DError, match="one kind"):
        save_file(sc, str(tmp_path / "x.ply"))


# --------------------------------------------------------------------------
# .splat / .spz
# --------------------------------------------------------------------------

@pytest.mark.parametrize("frame", ["opencv", "zup"])
def test_splat_roundtrip(tmp_path, frame):
    sc = Scene()
    s = random_splats(1000)
    sc.add(Obj(name="gs", kind="splats", data=s))
    res = save_file(sc, str(tmp_path / "a.splat"), frame=frame)
    assert os.path.getsize(res["path"]) == 32 * 1000
    s2 = only(load_file(res["path"], frame=frame)).data
    order = np.argsort(-(np.prod(s.scales, 1) * s.opacities), kind="stable")   # largest first
    s_sorted = Splats(s.positions[order], s.scales[order], s.rotations[order], s.colors[order], s.opacities[order])
    e = splat_err(s_sorted, s2)
    assert e["pos"] < 1e-5 and e["col"] <= 0.5 / 255 + 1e-6 and e["op"] <= 0.5 / 255 + 1e-6
    assert e["logs"] < 1e-5 and e["quat"] > 0.9999


def test_spz_roundtrip_v3(tmp_path):
    sc = Scene()
    s = random_splats(2000, sh=2)
    sc.add(Obj(name="gs", kind="splats", data=s))
    res = save_file(sc, str(tmp_path / "a.spz"))
    raw = gzip.decompress(open(res["path"], "rb").read())
    magic, ver, n, shd, fb, flags, _ = struct.unpack_from("<IIIBBBB", raw, 0)
    assert magic == SP.SPZ_MAGIC and ver == 3 and n == 2000 and shd == 2 and fb == 12
    s2 = only(load_file(res["path"])).data
    e = splat_err(s, s2)
    assert e["pos"] <= 1 / 8192 + 1e-6 and e["op"] <= 0.5 / 255 + 1e-6 and e["logs"] <= 1 / 32 + 1e-6
    assert e["col"] < 0.01 and e["quat"] > 0.9999
    # 4-5 bit buckets; the RUB frame mixes degree-2 coefficients (weights 0.5, 0.87) so errors add up
    assert np.abs(s2.sh_rest - s.sh_rest).max() < 0.1


def test_spz_far_positions_use_fewer_fraction_bits(tmp_path):
    sc = Scene()
    s = random_splats(50)
    s.positions[:] *= 3000.0
    sc.add(Obj(name="far", kind="splats", data=s))
    res = save_file(sc, str(tmp_path / "far.spz"))
    raw = gzip.decompress(open(res["path"], "rb").read())
    assert struct.unpack_from("<IIIBBBB", raw, 0)[4] < 12
    s2 = only(load_file(res["path"])).data
    assert np.abs(s2.positions - s.positions).max() < 0.01


def test_spz_v2_reader(tmp_path):
    # hand-built v2 (3-byte rotations), RUB frame
    n = 2
    xyz = np.array([[1.0, 2.0, 3.0], [-0.5, 0.25, 0.0]])
    fixed = np.round(xyz * 4096).astype(np.int64)
    pos = np.zeros((n, 3, 3), np.uint8)
    for b in range(3):
        pos[:, :, b] = (fixed >> (8 * b)) & 0xFF
    alpha = np.array([255, 128], np.uint8)
    color = np.array([[128, 128, 128], [200, 50, 128]], np.uint8)
    scale = np.full((n, 3), 96, np.uint8)                        # log s = -4
    rot = np.array([[128, 128, 128], [128, 128, 128]], np.uint8)  # ~identity (x,y,z ~ 0)
    raw = struct.pack("<IIIBBBB", SP.SPZ_MAGIC, 2, n, 0, 12, 0, 0) + pos.tobytes() + alpha.tobytes() + \
        color.tobytes() + scale.tobytes() + rot.tobytes()
    (tmp_path / "v2.spz").write_bytes(gzip.compress(raw))
    s = only(load_file(str(tmp_path / "v2.spz"))).data
    assert np.allclose(s.positions, xyz @ cv.RUB_TO_C3D.T, atol=1e-3)
    assert np.allclose(s.scales, math.exp(-4), rtol=1e-6)
    assert s.opacities[0] == pytest.approx(1.0)
    assert np.allclose(cv.quat_to_mats(s.rotations)[0], cv.RUB_TO_C3D, atol=0.02)


def test_splat_format_errors(tmp_path):
    (tmp_path / "x.splat").write_bytes(b"\0" * 33)
    with pytest.raises(C3DError, match="multiple of 32"):
        load_file(str(tmp_path / "x.splat"))
    (tmp_path / "x.spz").write_bytes(b"NGSP" + b"\0" * 40)
    with pytest.raises(C3DError, match="v4"):
        load_file(str(tmp_path / "x.spz"))
    (tmp_path / "y.spz").write_bytes(b"\x1f\x8b" + b"junkjunkjunk")
    with pytest.raises(C3DError, match="damaged"):
        load_file(str(tmp_path / "y.spz"))
    sc = Scene()
    sc.add(Obj(name="m", kind="mesh", data=box_mesh()))
    with pytest.raises(C3DError, match="only splats"):
        save_file(sc, str(tmp_path / "m.spz"))


def test_points_written_as_round_splats(tmp_path):
    sc = Scene()
    sc.add(Obj(name="p", kind="points", data=random_points(20)))
    res = save_file(sc, str(tmp_path / "p.spz"))
    s = only(load_file(res["path"])).data
    assert s.n_splats == 20 and np.allclose(s.scales[:, 0], s.scales[:, 2], rtol=0.07)


# --------------------------------------------------------------------------
# STL
# --------------------------------------------------------------------------

def test_stl_binary_roundtrip_welds(tmp_path):
    sc = mesh_scene(colors=False, uvs=False)
    m0 = sc.objects["box"].data
    res = save_file(sc, str(tmp_path / "b.stl"))
    assert os.path.getsize(res["path"]) == 84 + 50 * m0.n_faces
    m = only(load_file(res["path"])).data
    assert m.n_verts == 8 and m.n_faces == 12                  # 24 corners of the cube welded to 8
    assert np.allclose(np.sort(m.positions, 0), np.sort(np.unique(m0.positions, axis=0), 0))
    assert m.surface_area() == pytest.approx(m0.surface_area())


def test_stl_ascii_and_errors(tmp_path):
    txt = ("solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\n"
           "facet normal 0 0 1\nouter loop\nvertex 1 0 0\nvertex 1 1 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid t\n")
    (tmp_path / "a.stl").write_text(txt)
    m = only(load_file(str(tmp_path / "a.stl"))).data
    assert m.n_verts == 4 and m.n_faces == 2
    (tmp_path / "bad.stl").write_bytes(b"\0" * 80 + struct.pack("<I", 5) + b"\0" * 60)
    with pytest.raises(C3DError, match="truncated"):
        load_file(str(tmp_path / "bad.stl"))
    sc = Scene()
    sc.add(Obj(name="p", kind="points", data=random_points(5)))
    with pytest.raises(C3DError, match="only meshes"):
        save_file(sc, str(tmp_path / "p.stl"))


def test_stl_size_hint_for_millimetre_files(tmp_path):
    sc = Scene()
    m = box_mesh(colors=False, uvs=False)
    m.positions *= 250.0
    sc.add(Obj(name="part", kind="mesh", data=m))
    res = save_file(sc, str(tmp_path / "part.stl"))
    s2 = load_file(res["path"])
    assert any("fit part" in n for n in s2.meta.get("io_notes", []))


# --------------------------------------------------------------------------
# general errors, names, c3d
# --------------------------------------------------------------------------

def test_load_errors(tmp_path):
    with pytest.raises(C3DError, match="not found"):
        load_file(str(tmp_path / "nope.glb"))
    (tmp_path / "junk.glb").write_bytes(os.urandom(200))
    with pytest.raises(C3DError, match="GLB|glTF"):
        load_file(str(tmp_path / "junk.glb"))
    good = save_file(mesh_scene(), str(tmp_path / "good.glb"))["path"]
    data = open(good, "rb").read()
    (tmp_path / "cut.glb").write_bytes(data[:len(data) // 2])
    with pytest.raises(C3DError, match="truncated|damaged"):
        load_file(str(tmp_path / "cut.glb"))
    (tmp_path / "x.fbx").write_bytes(b"Kaydara FBX Binary  \0")
    with pytest.raises(C3DError, match="glb"):
        load_file(str(tmp_path / "x.fbx"))
    (tmp_path / "empty.obj").write_bytes(b"")
    with pytest.raises(C3DError, match="empty"):
        load_file(str(tmp_path / "empty.obj"))
    (tmp_path / "words.obj").write_text("hello\nworld\n")
    with pytest.raises(C3DError, match="no vertices"):
        load_file(str(tmp_path / "words.obj"))
    (tmp_path / "j.gltf").write_text('{"not": "gltf"}')
    with pytest.raises(C3DError, match="not glTF"):
        load_file(str(tmp_path / "j.gltf"))


def test_names_reserved_prefixes_and_c3d_prefix(tmp_path):
    sc = Scene()
    sc.add(Obj(name="CAM_Mixxer", kind="mesh", data=box_mesh()))
    sc.add(Obj(name="rock", kind="mesh", data=box_mesh()))
    res = save_file(sc, str(tmp_path / "n.glb"))
    doc, _ = glb_parts(res["path"])
    assert [n["name"] for n in doc["nodes"]] == ["c3d_CAM_Mixxer", "rock"]     # (never a name Mixxer reserves)
    s2 = load_file(res["path"])
    assert "rock" in s2.objects
    assert not any(n.startswith(("MX_", "CAM_", "L_", "FX_")) for n in s2.objects)
    s3 = load_file(res["path"], name="pile")
    assert set(s3.objects) == {"pile_c3d_CAM_Mixxer", "pile_rock"}


def test_generic_single_object_takes_file_name(tmp_path):
    g = GB()
    pos = g.arr(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), 5126, "VEC3")
    g.node(mesh=g.mesh([{"attributes": {"POSITION": pos}}], name="Mesh_0"), name="Object_2")
    (tmp_path / "rock.glb").write_bytes(g.glb())
    assert list(load_file(str(tmp_path / "rock.glb")).objects) == ["rock"]
    assert list(load_file(str(tmp_path / "rock.glb"), name="stone").objects) == ["stone"]
    # Chimera calls every prop 'asset': it takes the file's name, and keeps 'asset' to write back
    for node, path, name, want in (("asset", "crate.glb", None, "crate"), ("Asset.001", "crate.glb", None, "crate"),
                                   ("asset", "crate.glb", "box", "box"), ("asset", "asset.glb", None, "asset")):
        crate_glb(tmp_path / path, png_bytes(), mime="image/png", node=node)
        sc = load_file(str(tmp_path / path), name=name)
        assert list(sc.objects) == [want], (node, path, name)
        o = sc.objects[want]
        assert o.meta.get("name_in_file") == (None if want == node else node), (node, want)


# --------------------------------------------------------------------------
# a file's own names and pictures come back (Chimera's props: node 'asset', a WebP texture)
# --------------------------------------------------------------------------

def webp_bytes(w=16, h=8):
    from PIL import Image, features
    if not features.check("webp"):
        pytest.skip("this Pillow cannot write WebP")
    import io
    im = Image.new("RGB", (w, h), (200, 120, 40))
    im.putpixel((0, 0), (0, 0, 255))
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=88)
    return buf.getvalue()


def jpeg_bytes(w=16, h=8):
    from PIL import Image
    import io
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (30, 140, 90)).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def crate_glb(path, tex, mime="image/webp", node="asset", fallback=None,
              generator="Khronos glTF Blender I/O v5.2.40"):
    """A prop as Chimera's shelf has them (Blender's exporter, images as WebP): one node, mesh and material named
    `node` ('asset'), a textured box. A WebP texture goes through EXT_texture_webp (required when there is no
    fallback); fallback: PNG bytes as the texture's core source beside it. Other types are a plain source."""
    g = GB()
    g.doc["asset"]["generator"] = generator
    m = box_mesh(colors=False, uvs=True)
    pos = g.arr((m.positions @ cv.C3D_TO_GLTF.T).astype(np.float32), 5126, "VEC3")
    uv = g.arr(np.stack([m.uvs[:, 0], 1.0 - m.uvs[:, 1]], 1).astype(np.float32), 5126, "VEC2")
    ind = g.arr(m.faces.astype(np.uint16).reshape(-1), 5123, "SCALAR")
    g.doc["images"] = [{"bufferView": g.view(tex), "mimeType": mime, "name": "crate_color"}]
    tx = {"sampler": 0}
    if mime == "image/webp":
        tx["extensions"] = {"EXT_texture_webp": {"source": 0}}
        g.doc["extensionsUsed"] = ["EXT_texture_webp"]
        if fallback is None:
            g.doc["extensionsRequired"] = ["EXT_texture_webp"]
        else:
            g.doc["images"].append({"bufferView": g.view(fallback), "mimeType": "image/png", "name": "crate_png"})
            tx["source"] = 1
    else:
        tx["source"] = 0
    g.doc["samplers"] = [{"magFilter": 9729, "minFilter": 9987}]
    g.doc["textures"] = [tx]
    g.doc["materials"] = [{"name": "asset", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
                                                                     "metallicFactor": 0.0}}]
    prim = {"attributes": {"POSITION": pos, "TEXCOORD_0": uv}, "indices": ind, "material": 0}
    g.node(mesh=g.mesh([prim], name=node), name=node)
    path.write_bytes(g.glb())
    return path


def image_bytes(doc, binc, ii):
    bv = doc["bufferViews"][doc["images"][ii]["bufferView"]]
    return bytes(binc[bv["byteOffset"]:bv["byteOffset"] + bv["byteLength"]])


def test_glb_keeps_webp_texture_bytes(tmp_path):
    """Studio finding: a crate.glb with a WebP texture grew 77% on every save (the WebP came back as a PNG). The
    texture is written with its own bytes, through EXT_texture_webp, which is then required (no fallback image)."""
    webp = webp_bytes(256, 128)
    src = crate_glb(tmp_path / "crate.glb", webp)
    sc = load_file(str(src))
    assert list(sc.objects) == ["crate"]
    assert list(sc.images.values()) == [(webp, "image/webp")]
    res = save_file(sc, str(tmp_path / "out.glb"))
    doc, binc = check_glb_valid(res["path"])
    assert doc["images"][0]["mimeType"] == "image/webp" and image_bytes(doc, binc, 0) == webp
    tex = doc["textures"][0]
    assert "source" not in tex and tex["extensions"] == {"EXT_texture_webp": {"source": 0}}
    assert doc["extensionsUsed"] == ["EXT_texture_webp"] and doc["extensionsRequired"] == ["EXT_texture_webp"]
    assert os.path.getsize(res["path"]) <= os.path.getsize(src) + 1024
    assert res["info"]["textures"] == 1 and not res["info"]["notes"]
    assert list(load_file(res["path"]).images.values()) == [(webp, "image/webp")]        # and again
    res = save_file(sc, str(tmp_path / "out.gltf"))                                       # inside the base64 buffer
    doc = json.loads(open(res["path"]).read())
    binc = base64.b64decode(doc["buffers"][0]["uri"].split(",", 1)[1])
    assert image_bytes(doc, binc, 0) == webp and doc["extensionsRequired"] == ["EXT_texture_webp"]
    assert list(load_file(res["path"]).images.values()) == [(webp, "image/webp")]


def test_glb_keeps_jpeg_texture_bytes(tmp_path):
    jpg = jpeg_bytes()
    sc = load_file(str(crate_glb(tmp_path / "crate.glb", jpg, mime="image/jpeg")))
    res = save_file(sc, str(tmp_path / "out.glb"))
    doc, binc = check_glb_valid(res["path"])
    assert doc["images"][0]["mimeType"] == "image/jpeg" and image_bytes(doc, binc, 0) == jpg
    assert doc["textures"][0] == {"source": 0, "sampler": 0}
    assert "extensionsRequired" not in doc and "extensionsUsed" not in doc


def test_glb_webp_with_fallback_writes_the_fallback(tmp_path):
    """A WebP with a PNG fallback reads the fallback (readable everywhere) and writes it as it is."""
    png = png_bytes()
    sc = load_file(str(crate_glb(tmp_path / "crate.glb", webp_bytes(), fallback=png)))
    assert list(sc.images.values()) == [(png, "image/png")]
    res = save_file(sc, str(tmp_path / "out.glb"))
    doc, binc = check_glb_valid(res["path"])
    assert len(doc["images"]) == 1 and image_bytes(doc, binc, 0) == png
    assert doc["textures"][0] == {"source": 0, "sampler": 0} and "extensionsUsed" not in doc


def test_glb_texture_type_comes_from_its_bytes(tmp_path):
    """The bytes decide how a texture is written, not the mime the scene says. Types glTF cannot hold are written as
    PNG, and a picture nothing can read is left out, each with a note (once for a picture two materials share)."""
    from PIL import Image
    import io
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (10, 200, 30)).save(buf, format="BMP")
    bmp = buf.getvalue()
    webp = webp_bytes()
    for blob, mime, want in ((webp, "image/png", "image/webp"), (bmp, "image/bmp", "image/png"),
                             (b"not a picture", "image/png", None)):
        sc = mesh_scene()
        sc.images["t"] = (blob, mime)
        sc.materials["a"] = Material(name="a", texture="t")
        sc.materials["b"] = Material(name="b", color=(1, 0, 0, 1), texture="t")
        sc.objects["box"].materials = ["a", "b"]
        sc.objects["box"].data.face_materials = np.array([0] * 6 + [1] * 6)
        res = save_file(sc, str(tmp_path / "t.glb"))
        doc, binc = check_glb_valid(res["path"])
        notes = res["info"]["notes"]
        if want is None:
            assert "images" not in doc and "textures" not in doc and "extensionsUsed" not in doc
            assert all("baseColorTexture" not in m["pbrMetallicRoughness"] for m in doc["materials"])
            assert notes == ["texture t could not be read: left out"] and not res["info"].get("textures")
            continue
        assert len(doc["images"]) == 1 and len(doc["textures"]) == 1 and res["info"]["textures"] == 1
        assert [m["pbrMetallicRoughness"]["baseColorTexture"]["index"] for m in doc["materials"]] == [0, 0]
        assert doc["images"][0]["mimeType"] == want
        if want == "image/webp":
            assert image_bytes(doc, binc, 0) == webp and doc["extensionsRequired"] == ["EXT_texture_webp"]
            assert notes == []
        else:
            assert image_bytes(doc, binc, 0)[:8] == b"\x89PNG\r\n\x1a\n" and "extensionsUsed" not in doc
            assert notes == ["texture t written as PNG"]


def test_mixxer_export_of_a_webp_textured_mesh(tmp_path):
    """The Mixxer profile keeps its own rules: colours baked into COLOR_0, no image in the GLB, and the picture
    beside it as a PNG for Mixxer's Your Picture."""
    sc = load_file(str(crate_glb(tmp_path / "crate.glb", webp_bytes())))
    res = export_smallest(sc, str(tmp_path / "crate__mesh"), target="mixxer")
    doc, _ = check_glb_valid(res["path"])
    assert "images" not in doc and "textures" not in doc and "extensionsUsed" not in doc
    assert [n["name"] for n in doc["nodes"]] == ["C3D_crate"] and "extras" not in doc["asset"]   # (C3D_: ours)
    assert os.path.basename(res["files"][1]) == "crate__photo.png"
    assert open(res["files"][1], "rb").read(8) == b"\x89PNG\r\n\x1a\n"
    (back,) = load_file(res["path"]).objects.values()             # read back: the prefix goes, as before
    assert back.name == "crate" and "name_in_file" not in back.meta


def test_glb_node_names_are_the_object_names(tmp_path):
    """Studio finding: 'asset' came back as C3D_asset, and games find parts by name. Nodes, meshes, cameras and
    lights carry the object's own name (only the Mixxer profile's one node is C3D_<slug>)."""
    sc = Scene()
    sc.add(Obj(name="rock", kind="mesh", data=box_mesh()))
    sc.add(Obj(name="dust", kind="points", data=random_points(20)))
    sc.add(Obj(name="cam", kind="camera", data=Camera(), location=(0, -5, 1)))
    sc.add(Obj(name="sun", kind="light", data=Light(kind="sun")))
    sc.add(Obj(name="C3D_CAM_hero", kind="camera", data=Camera(), location=(1, -5, 1)))   # (camera's own guard)
    res = save_file(sc, str(tmp_path / "n.glb"), target="web")
    doc, _ = check_glb_valid(res["path"])
    assert [n["name"] for n in doc["nodes"]] == ["rock", "dust", "cam", "C3D_CAM_hero", "sun"]
    assert [m["name"] for m in doc["meshes"]] == ["rock", "dust"]
    assert [c["name"] for c in doc["cameras"]] == ["cam", "C3D_CAM_hero"]
    assert doc["extensions"]["KHR_lights_punctual"]["lights"][0]["name"] == "sun"
    assert "names" not in res["info"]                                    # (every node is called what its object is)
    s2 = load_file(res["path"])
    assert set(s2.objects) == {"rock", "dust", "cam", "c3d_CAM_hero", "sun"}   # (read as before)
    assert {n: o.meta["name_in_file"] for n, o in s2.objects.items() if "name_in_file" in o.meta} == \
        {"c3d_CAM_hero": "C3D_CAM_hero"}
    doc, _ = glb_parts(save_file(s2, str(tmp_path / "n2.glb"), target="web")["path"])
    assert sorted(n["name"] for n in doc["nodes"]) == sorted(["rock", "dust", "cam", "C3D_CAM_hero", "sun"])


def test_glb_keeps_the_files_node_names(tmp_path):
    """A part keeps the name it had in its file (obj.meta['name_in_file']) where the scene's own name differs: a game
    finds 'Wheel FL' and 'Würfel' again, not Wheel_FL and W_rfel."""
    g = GB()
    g.doc["asset"]["generator"] = "Khronos glTF Blender I/O v5.2.40"
    pos = g.arr(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), 5126, "VEC3")
    want = ["body", "Wheel FL", "door.001", "Würfel"]
    for i, nm in enumerate(want):
        g.node(mesh=g.mesh([{"attributes": {"POSITION": pos}}], name=f"mesh{i}"), name=nm, translation=[i, 0, 0])
    (tmp_path / "car.glb").write_bytes(g.glb())
    sc = load_file(str(tmp_path / "car.glb"))
    assert list(sc.objects) == ["body", "Wheel_FL", "door.001", "W_rfel"]
    assert {n: o.meta["name_in_file"] for n, o in sc.objects.items() if "name_in_file" in o.meta} == \
        {"Wheel_FL": "Wheel FL", "W_rfel": "Würfel"}
    res = save_file(sc, str(tmp_path / "out.glb"))
    doc, _ = check_glb_valid(res["path"])
    assert [n["name"] for n in doc["nodes"]] == want and [m["name"] for m in doc["meshes"]] == want
    assert res["info"]["names"] == {"Wheel_FL": "Wheel FL", "W_rfel": "Würfel"}
    assert list(load_file(res["path"]).objects) == list(sc.objects)          # (and the scene's names come back)
    g = GB()
    g.node(mesh=g.mesh([{"attributes": {"POSITION": g.arr(np.eye(3, dtype=np.float32), 5126, "VEC3")}}]),
           name="x" * (G.MAX_FILE_NAME + 1))
    (tmp_path / "long.glb").write_bytes(g.glb())
    (o,) = load_file(str(tmp_path / "long.glb")).objects.values()
    assert o.name == "x" * 48 and "name_in_file" not in o.meta              # (an absurd name is not kept)


def test_own_old_files_drop_the_c3d_prefix(tmp_path):
    """Our older files put C3D_ before every node: read back, the prefix goes (written now: 'rock'). Another tool's
    C3D_ name is that file's own name and comes back as it was."""
    for gen, node, scene_name, kept in (("Chimera3D 0.1.0", "C3D_rock", "rock", None),
                                        ("Chimera3D 0.1.0", "C3D_c3d_CAM_x", "c3d_CAM_x", None),
                                        ("Khronos glTF Blender I/O v5.2.40", "C3D_cat", "cat", "C3D_cat")):
        g = GB()
        g.doc["asset"]["generator"] = gen
        pos = g.arr(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), 5126, "VEC3")
        g.node(mesh=g.mesh([{"attributes": {"POSITION": pos}}], name=node), name=node)
        g.node(mesh=g.mesh([{"attributes": {"POSITION": pos}}], name="C3D_other"), name="C3D_other")
        (tmp_path / "f.glb").write_bytes(g.glb())
        sc = load_file(str(tmp_path / "f.glb"))
        o = sc.objects[scene_name]
        assert o.meta.get("name_in_file") == kept, node
        doc, _ = glb_parts(save_file(sc, str(tmp_path / "out.glb"))["path"])
        assert doc["nodes"][0]["name"] == (kept or scene_name)


def test_another_tools_c3d_names_stay_on_every_save(tmp_path):
    """Review finding: a Blender file's C3D_cat (the Chimera Splat extension names its objects so) was written back
    as C3D_cat, then read as one of our older files and written as cat on the next save. The files we write now say
    their names are as they are (asset.extras.c3d.names), so every save keeps them."""
    g = GB()
    g.doc["asset"]["generator"] = "Khronos glTF Blender I/O v5.2.40"
    pos = g.arr(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), 5126, "VEC3")
    for i, nm in enumerate(("C3D_cat", "C3D_cat_points")):
        g.node(mesh=g.mesh([{"attributes": {"POSITION": pos}}], name=nm), name=nm, translation=[i, 0, 0])
    path = tmp_path / "photo.glb"
    path.write_bytes(g.glb())
    for again in range(3):                                   # (opened and saved over itself, three times)
        sc = load_file(str(path))
        assert {n: o.meta.get("name_in_file") for n, o in sc.objects.items()} == \
            {"cat": "C3D_cat", "cat_points": "C3D_cat_points"}, again
        doc, _ = check_glb_valid(save_file(sc, str(path))["path"])
        assert [n["name"] for n in doc["nodes"]] == ["C3D_cat", "C3D_cat_points"], again
        assert doc["asset"]["generator"].startswith("Chimera3D") and \
            doc["asset"]["extras"] == {"c3d": {"names": G.NAMES_AS_IS}}


def test_a_files_name_is_written_once_per_file(tmp_path):
    """Two written objects that came from files calling them the same ('asset' twice: a duplicate, or two props)
    keep their scene names; one alone gets its file's name; never another written object's own name, never a name
    Mixxer reserves, and never twice."""
    def obj(name, file_name=None):
        return Obj(name=name, kind="mesh", data=box_mesh(), meta={"name_in_file": file_name} if file_name else {})

    assert cv.export_names([obj("crate", "asset"), obj("crate2", "asset")]) == {"crate": "crate", "crate2": "crate2"}
    assert cv.export_names([obj("crate", "asset"), obj("lamp")]) == {"crate": "asset", "lamp": "lamp"}
    assert cv.export_names([obj("crate", "lamp"), obj("lamp")]) == {"crate": "crate", "lamp": "lamp"}
    assert cv.export_names([obj("floor", "MX_Floor")]) == {"floor": "c3d_MX_Floor"}
    assert cv.export_names([obj("c3d_MX_a"), obj("b", "MX_a")]) == {"c3d_MX_a": "c3d_MX_a", "b": "b"}
    assert cv.export_names([obj("a", "x\ty \n")]) == {"a": "xy"}            # (control characters and ends dropped)
    assert cv.export_names([obj("a", 5)]) == {"a": "a"} and cv.export_names([obj("a", " ")]) == {"a": "a"}
    sc = Scene()
    sc.add(obj("crate", "asset"))
    sc.add(obj("crate2", "asset"))
    sc.objects["crate2"].location = (2, 0, 0)
    doc, _ = glb_parts(save_file(sc, str(tmp_path / "two.glb"))["path"])
    assert [n["name"] for n in doc["nodes"]] == ["crate", "crate2"]
    res = save_file(sc, str(tmp_path / "one.glb"), objects=["crate"])
    doc, _ = glb_parts(res["path"])
    assert [n["name"] for n in doc["nodes"]] == ["asset"] and res["info"]["names"] == {"crate": "asset"}


def test_c3d_save_subset_and_load(tmp_path):
    sc = mesh_scene()
    sc.add(Obj(name="p", kind="points", data=random_points(10)))
    res = save_file(sc, str(tmp_path / "sub.c3d"), objects=["p"])
    s2 = load_file(res["path"])
    assert list(s2.objects) == ["p"]


def test_degenerate_inputs_do_not_crash(tmp_path):
    sc = Scene()
    m = Mesh(positions=[[0, 0, 0], [np.nan, 0, 0], [0, 0, 0]], faces=[[0, 1, 2]], colors=[[np.nan, 0, 0, 1]] * 3)
    sc.add(Obj(name="bad", kind="mesh", data=m))
    sc.add(Obj(name="one", kind="points", data=Points(positions=[[1, 2, 3]])))
    sc.add(Obj(name="empty", kind="mesh", data=Mesh(positions=np.zeros((0, 3)), faces=np.zeros((0, 3)))))
    for fmt in ("glb", "obj"):
        res = save_file(sc, str(tmp_path / f"d.{fmt}"))
        assert os.path.getsize(res["path"]) > 0
        load_file(res["path"])
    check_glb_valid(str(tmp_path / "d.glb"))
    r = export_smallest(sc, str(tmp_path / "dm"), target="mixxer")
    assert os.path.getsize(r["path"]) > 0
    tri, info = cv.points_to_tri_mesh(np.zeros((1, 3)))
    assert tri.n_faces == 1 and info["edge"] > 0
    tri, _ = cv.points_to_tri_mesh(np.zeros((0, 3)))
    assert tri.n_faces == 0
    sc2 = Scene()
    sc2.add(Obj(name="s1", kind="splats", data=random_splats(1)))
    for fmt in ("ply", "splat", "spz"):
        load_file(save_file(sc2, str(tmp_path / f"one.{fmt}"))["path"])


# --------------------------------------------------------------------------
# convert helpers
# --------------------------------------------------------------------------

def test_sh_rotation_is_exact():
    rng = np.random.default_rng(3)
    r = euler_to_matrix3((20, -70, 130))
    sh = rng.normal(size=(10, 15, 3)).astype(np.float32)
    d = rng.normal(size=(10, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    sh2 = cv.rotate_sh(sh, r)
    assert np.allclose(cv.eval_sh(sh, d), cv.eval_sh(sh2, d @ r.T), atol=1e-5)


def test_bake_splats_general_transform_preserves_covariance():
    s = random_splats(20)
    sc = Scene()
    sc.add(Obj(name="s", kind="splats", data=s, rotation=(10, 20, 30), scale=(1, 2, 0.5), location=(1, 2, 3)))
    b = cv.bake_object(sc, sc.objects["s"])
    m = sc.world_matrix("s")[:3, :3]
    r0 = cv.quat_to_mats(s.rotations) * s.scales[:, None, :]
    cov0 = m[None] @ r0 @ r0.transpose(0, 2, 1) @ m.T[None]
    r1 = cv.quat_to_mats(b.rotations) * b.scales[:, None, :]
    assert np.allclose(cov0, r1 @ r1.transpose(0, 2, 1), atol=1e-6)


def test_voxel_subsample_spreads_points():
    rng = np.random.default_rng(0)
    pos = np.concatenate([rng.normal(size=(50000, 3)) * 0.01, rng.uniform(-1, 1, (5000, 3))])
    idx, size = cv.voxel_subsample(pos, 2000)
    assert 1500 <= len(idx) <= 2000 and size > 0
    # the dense blob does not eat the budget: most kept points are from the uniform part
    assert (idx >= 50000).mean() > 0.5


def test_large_mesh_speed(tmp_path):
    import time
    sc = Scene()
    sc.add(Obj(name="g", kind="mesh", data=grid_mesh(400, 250)))        # ~200k triangles
    t = time.time()
    for fmt in ("glb", "ply", "obj", "stl"):
        load_file(save_file(sc, str(tmp_path / f"big.{fmt}"))["path"])
    assert time.time() - t < 20


# --------------------------------------------------------------------------
# review regressions (each test failed before the fix next to it)
# --------------------------------------------------------------------------

def _png(rgb, w=8, h=8):
    from PIL import Image
    import io
    buf = io.BytesIO()
    Image.new("RGB", (w, h), rgb).save(buf, format="PNG")
    return buf.getvalue()


def _cube(smooth=False):
    p = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                  [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return Mesh(positions=p, faces=f, smooth=smooth)


def _cam_scene(fps, frame_start, n, cut_index=None):
    sc = Scene(fps=fps, frame_start=frame_start, frame_end=frame_start + n - 1)
    eye = np.stack([np.linspace(-2, 2, n), np.full(n, -5.0), np.full(n, 1.5)], 1)
    params = {}
    if cut_index is not None:
        eye[cut_index:] += [0, 0, 2]
        params["cuts"] = [frame_start + cut_index]
    rots = np.stack([look_at_matrix3(e, (0, 0, 0.5)) for e in eye])
    anim = CameraAnim(positions=eye, rotations=cv.mat_to_quat(rots), lens_mm=np.full(n, 35.0), params=params)
    sc.add(Obj(name="cam", kind="camera", data=Camera(lens_mm=35.0, anim=anim), location=tuple(eye[0])))
    return sc, eye


def test_huge_or_negative_accessor_counts_fail_fast(tmp_path):
    import time
    t0 = time.time()
    for name, make in (("huge", lambda g: g.acc(g.view(b"\0" * 12), 5126, "VEC3", 10 ** 12)),
                       ("sparse", lambda g: g.acc(None, 5126, "VEC3", 10 ** 11)),
                       ("neg", lambda g: g.acc(g.view(np.zeros((3, 3), np.float32).tobytes()), 5126, "VEC3", -3))):
        g = GB()
        pa = make(g)
        g.node(mesh=g.mesh([{"attributes": {"POSITION": pa}}]), name=name)
        (tmp_path / f"{name}.glb").write_bytes(g.glb())
        with pytest.raises(C3DError, match="damaged|truncated"):
            load_file(str(tmp_path / f"{name}.glb"))
    assert time.time() - t0 < 5                      # was: np.arange(10**12) filled memory


def test_glb_points_with_bad_indices_and_absurd_animation_time(tmp_path):
    g = GB()
    pos = g.arr(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), 5126, "VEC3")
    ind = g.arr(np.array([0, 1, 7], np.uint16), 5123, "SCALAR")
    g.node(mesh=g.mesh([{"attributes": {"POSITION": pos}, "indices": ind, "mode": 0}]), name="pts")
    g.doc["cameras"] = [{"type": "perspective", "perspective": {"yfov": 0.5, "znear": 0.1}}]
    cam = g.node(camera=0, name="cam")
    t = g.arr(np.array([0.0, 1e12], np.float32), 5126, "SCALAR")
    v = g.arr(np.array([[0, 0, 0], [1, 0, 0]], np.float32), 5126, "VEC3")
    g.doc["animations"] = [{"samplers": [{"input": t, "output": v}],
                            "channels": [{"sampler": 0, "target": {"node": cam, "path": "translation"}}]}]
    (tmp_path / "p.glb").write_bytes(g.glb())
    sc = load_file(str(tmp_path / "p.glb"))
    assert sc.objects["pts"].data.n_points == 2
    assert sc.objects["cam"].data.anim.n_frames == G.MAX_ANIM_FRAMES
    notes = " ".join(sc.meta["io_notes"])
    assert "out of range" in notes and "cut to" in notes


def test_glb_camera_anim_keeps_fps_frame_start_and_cuts(tmp_path):
    sc, eye = _cam_scene(30, 10, 60, cut_index=30)
    s2 = load_file(save_file(sc, str(tmp_path / "c.glb"))["path"])
    a = s2.objects["cam"].data.anim
    assert (s2.fps, s2.frame_start, s2.frame_end) == (30, 10, 69)     # was: 24 fps, start 1 (resampled)
    assert a.n_frames == 60 and a.params["cuts"] == [40]
    assert np.allclose(a.positions, eye, atol=1e-5)


def test_import_retimes_camera_anim_to_the_scene_fps():
    src, eye = _cam_scene(30, 1, 60, cut_index=30)          # cut at scene frame 31 (t = 31/30 s)
    dst = Scene(fps=24, frame_end=10)
    notes = []
    from chimera3d.io import merge_into
    cam = merge_into(dst, src, notes=notes)[0]
    a = cam.data.anim
    assert a.n_frames == 48 and dst.frame_end == 48          # 60 frames at 30 fps = 2 s = 48 frames at 24
    t = (dst.frame_start + np.arange(a.n_frames)) / 24.0
    want_x = np.interp(t, np.arange(1, 61) / 30.0, eye[:, 0])
    assert np.allclose(a.positions[:, 0], want_x, atol=1e-5)
    cut = a.params["cuts"][0]
    assert cut == math.ceil((31 - 0.25) * 24 / 30)          # first frame showing the new set-up
    z = a.positions[:, 2]
    assert np.allclose(z[:cut - 1], 1.5) and np.allclose(z[cut - 1:], 3.5)   # never a blend of the two
    assert any("re-timed" in n for n in notes) and any("frame range" in n for n in notes)
    same = cv.retime_camera_anim(a, 24, 1, 24, 1)
    assert same is a


def test_export_smallest_never_drops_a_material_for_ply(tmp_path):
    looks = {"chrome": Material(name="chrome", metallic=1.0, roughness=0.05, preset="chrome"),
             "glow": Material(name="glow", color=(1, 0, 0, 1), emission=(1, 0, 0), emission_strength=5.0,
                              preset="emissive"),
             "glass": Material(name="glass", color=(1, 1, 1, 0.3), roughness=0.05, preset="glass"),
             "glossy": Material(name="glossy", roughness=0.15, preset="glossy")}
    for name, mat in looks.items():
        sc = Scene()
        sc.materials[name] = mat
        sc.add(Obj(name="cube", kind="mesh", data=_cube(), materials=[name]))
        r = export_smallest(sc, str(tmp_path / name), target="blender")
        assert [c["format"] for c in r["candidates"] if c["bytes"]] == ["glb"], name     # was: ply won
        back = only(load_file(r["path"]))
        assert back.materials and load_file(r["path"]).materials[back.materials[0]].preset == mat.preset
    sc = Scene()                                       # a plain colour may still go to PLY
    sc.materials["red"] = Material(name="red", color=(1, 0, 0, 1))
    sc.add(Obj(name="cube", kind="mesh", data=_cube(), materials=["red"]))
    r = export_smallest(sc, str(tmp_path / "red"), target="blender")
    assert {c["format"] for c in r["candidates"] if c["bytes"]} == {"glb", "ply"}
    # two plain materials sharing vertices would blend in a PLY: GLB only
    sc.materials["blue"] = Material(name="blue", color=(0, 0, 1, 1))
    o = sc.objects["cube"]
    o.materials = ["red", "blue"]
    o.data.face_materials = np.array([0] * 6 + [1] * 6)
    r = export_smallest(sc, str(tmp_path / "two"), target="blender")
    assert [c["format"] for c in r["candidates"] if c["bytes"]] == ["glb"]


def test_mixxer_glb_always_has_color0_with_the_render_grey(tmp_path):
    from chimera3d.io import plain_material  # noqa: F401  (public helper used by export)
    sc = Scene()
    sc.add(Obj(name="cube", kind="mesh", data=_cube()))
    r = export_smallest(sc, str(tmp_path / "plain__mesh"), target="mixxer")
    doc, _ = check_glb_valid(r["path"])
    assert set(doc["meshes"][0]["primitives"][0]["attributes"]) == {"POSITION", "COLOR_0"}   # was: no COLOR_0
    assert np.allclose(only(load_file(r["path"])).data.colors, [0.8, 0.8, 0.8, 1.0], atol=0.5 / 255)
    m1 = _cube()
    m1.colors = np.tile([1.0, 0, 0, 1], (8, 1))
    sc.add(Obj(name="red", kind="mesh", data=m1, location=(3, 0, 0)))
    sc.add(Obj(name="cloud", kind="points", data=Points(positions=np.random.default_rng(0).normal(size=(50, 3)))))
    m = only(load_file(export_smallest(sc, str(tmp_path / "mix__mesh"), target="mixxer")["path"])).data
    grey = np.isclose(m.colors[:, 0], 0.8, atol=0.01) & np.isclose(m.colors[:, 1], 0.8, atol=0.01)
    red = np.isclose(m.colors[:, 0], 1.0) & np.isclose(m.colors[:, 1], 0.0)
    assert grey.sum() == 8 + 150 and red.sum() == 8             # was: the uncoloured parts came out white


def test_nan_parameters_write_strict_json(tmp_path):
    nan = float("nan")
    sc = Scene()
    sc.add(Obj(name="t", kind="mesh", data=_cube(), materials=["m"]))
    sc.materials["m"] = Material(name="m", color=(nan, 0.5, 0.5, 1.0), metallic=nan, roughness=nan,
                                 emission=(nan, 1, 1), emission_strength=nan)
    sc.add(Obj(name="L", kind="light", data=Light(kind="spot", power=nan, spot_angle=nan, spot_blend=nan),
               location=(0, 0, nan)))
    sc.add(Obj(name="cam", kind="camera", data=Camera(lens_mm=nan, clip_start=nan, clip_end=nan),
               rotation=(nan, 0, 0)))                    # was: LinAlgError (SVD did not converge)
    sc.meta["resolution"] = ["wide", 0]

    def strict(text):
        return json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))

    for ext in ("glb", "gltf", "obj"):
        res = save_file(sc, str(tmp_path / f"n.{ext}"))
        if ext == "glb":
            doc, _ = check_glb_valid(res["path"])
            assert doc["cameras"][0]["perspective"]["yfov"] > 0
        elif ext == "gltf":
            strict(open(res["path"]).read())                # was: NaN tokens (invalid JSON for browsers)
        else:
            assert "nan" not in open(tmp_path / "n.mtl").read().lower().replace("newmtl", "")
        load_file(res["path"])


def test_nonfinite_vertices_are_dropped_on_import(tmp_path):
    g = GB()
    pos = g.arr(np.array([[0, 0, 0], [np.nan, 0, 0], [0, 1, 0], [1, 1, 0]], np.float32), 5126, "VEC3")
    ind = g.arr(np.array([0, 1, 2, 0, 2, 3], np.uint16), 5123, "SCALAR")
    g.node(mesh=g.mesh([{"attributes": {"POSITION": pos}, "indices": ind}]), name="nan")
    (tmp_path / "nan.glb").write_bytes(g.glb())
    sc = load_file(str(tmp_path / "nan.glb"))
    m = sc.objects["nan"].data
    assert np.isfinite(m.positions).all() and m.n_verts == 3 and m.n_faces == 1
    assert any("NaN" in n for n in sc.meta["io_notes"])
    (tmp_path / "nan.obj").write_text("v 0 0 0\nv nan 0 0\nv 0 1 0\nv 1 1 0\nf 1 2 3\nf 1 3 4\n")
    m = only(load_file(str(tmp_path / "nan.obj"))).data           # was: the NaN vertex moved to the origin
    assert m.n_verts == 3 and m.n_faces == 1 and np.isfinite(m.positions).all()


def test_obj_inline_comments_and_clashing_material_names(tmp_path):
    (tmp_path / "c.obj").write_text("v 0 0 0 # a\r\nv 1 0 0\r\nv\t0 1 0\r\nvt 0 0 # uv\nf 1 2 3 # face\r\n")
    m = only(load_file(str(tmp_path / "c.obj"))).data            # was: "invalid literal for int(): '#'"
    assert m.n_faces == 1 and np.allclose(m.positions[2], [0, 0, 1])
    sc = Scene()
    q = Mesh(positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], faces=[[0, 1, 2], [1, 3, 2]], face_materials=[0, 1])
    sc.add(Obj(name="q", kind="mesh", data=q, materials=["my mat", "my_mat"]))
    sc.materials["my mat"] = Material(name="my mat", color=(1, 0, 0, 1))
    sc.materials["my_mat"] = Material(name="my_mat", color=(0, 0, 1, 1))
    res = save_file(sc, str(tmp_path / "dup.obj"))
    assert open(tmp_path / "dup.mtl").read().count("newmtl my_mat\n") == 1        # was: written twice
    s2 = load_file(res["path"])
    o = only(s2)
    cols = {tuple(np.round(o.data.positions[f].mean(0), 3)): s2.materials[o.materials[k]].color[:3]
            for f, k in zip(o.data.faces, o.data.face_materials)}
    assert sorted(cols.values()) == [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0)]


def test_stl_padded_binary_and_uppercase_ascii(tmp_path):
    from chimera3d.io import stl as ST
    tri = np.zeros(2, dtype=ST.STL_DTYPE)
    tri["v"][0] = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    tri["v"][1] = [[1, 0, 0], [1, 1, 0], [0, 1, 0]]
    for name, head, tail in (("pad", b"binary", b"\0\0"), ("solidpad", b"solid exported by CAD", b"\n")):
        (tmp_path / f"{name}.stl").write_bytes(head.ljust(80, b" ") + struct.pack("<I", 2) + tri.tobytes() + tail)
        assert only(load_file(str(tmp_path / f"{name}.stl"))).data.n_faces == 2     # was: "not an STL file"
    (tmp_path / "up.stl").write_text("SOLID t\r\n FACET NORMAL 0 0 1\r\n OUTER LOOP\r\n VERTEX 0 0 0\r\n VERTEX 1 0 0\r\n"
                                     " VERTEX 0 1 0\r\n ENDLOOP\r\n ENDFACET\r\nENDSOLID t\r\n")
    assert only(load_file(str(tmp_path / "up.stl"))).data.n_faces == 1


def test_gltf_metallic_roughness_and_emissive_textures_are_averaged(tmp_path):
    g = GB()
    pos = g.arr(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), 5126, "VEC3")
    g.node(mesh=g.mesh([{"attributes": {"POSITION": pos}, "material": 0}]), name="m")
    v1, v2 = g.view(_png((0, 128, 26))), g.view(_png((0, 0, 0)))
    g.doc["images"] = [{"bufferView": v1, "mimeType": "image/png"}, {"bufferView": v2, "mimeType": "image/png"}]
    g.doc["textures"] = [{"source": 0}, {"source": 1}]
    g.doc["materials"] = [{"pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": 0}},
                           "emissiveFactor": [1, 1, 1], "emissiveTexture": {"index": 1}}]
    (tmp_path / "mr.glb").write_bytes(g.glb())
    sc = load_file(str(tmp_path / "mr.glb"))
    mat = sc.materials[only(sc).materials[0]]
    # was: metallic 1, roughness 1 (polished metal) glowing white all over
    assert mat.metallic == pytest.approx(26 / 255, abs=0.01) and mat.roughness == pytest.approx(128 / 255, abs=0.01)
    assert mat.emission_strength == 0 and mat.preset == "matte"
    assert not sc.images                                       # helper textures are not kept as images


def test_point_normals_survive_ply_and_glb(tmp_path):
    rng = np.random.default_rng(0)
    pos = rng.normal(size=(200, 3))
    nrm = pos / np.linalg.norm(pos, axis=1, keepdims=True)
    sc = Scene()
    sc.add(Obj(name="p", kind="points", data=Points(positions=pos, normals=nrm)))
    for ext in ("ply", "glb"):
        p = only(load_file(save_file(sc, str(tmp_path / f"p.{ext}"))["path"])).data
        assert p.normals is not None and np.allclose(p.normals, nrm, atol=1e-5), ext
    doc, _ = glb_parts(save_file(sc, str(tmp_path / "w.glb"), target="web")["path"])
    assert "NORMAL" not in doc["meshes"][0]["primitives"][0]["attributes"]     # the web viewer needs none


def test_damaged_c3d_and_unwritable_folder_give_clean_errors(tmp_path):
    import zipfile
    with zipfile.ZipFile(tmp_path / "bad.c3d", "w") as z:
        z.writestr("other.txt", "x")
    with pytest.raises(C3DError, match="damaged"):
        load_file(str(tmp_path / "bad.c3d"))
    (tmp_path / "file").write_text("x")
    with pytest.raises(C3DError, match="cannot create the folder"):
        save_file(mesh_scene(), str(tmp_path / "file" / "sub" / "x.glb"))


def test_import_keeps_the_files_active_camera():
    from chimera3d.io import merge_into
    src = Scene()
    src.add(Obj(name="a", kind="camera", data=Camera()))
    src.add(Obj(name="b", kind="camera", data=Camera(lens_mm=85)))
    src.active_camera = "b"
    dst = Scene()
    merge_into(dst, src)
    assert dst.active_camera == "b"                             # was: the first camera ('a')


def test_draco_is_not_offered_when_it_would_lose_a_camera_animation(tmp_path, monkeypatch):
    from chimera3d import config
    calls = []
    monkeypatch.setattr(config, "blender_path", lambda: "/fake/blender")
    monkeypatch.setattr(G, "draco_glb", lambda blob, *a, **k: calls.append(1) or b"glTF-tiny")
    sc, _ = _cam_scene(30, 1, 60, cut_index=30)
    sc.add(Obj(name="g", kind="mesh", data=grid_mesh()))
    r = export_smallest(sc, str(tmp_path / "anim"), target="blender", allow_blender=True)
    assert not calls and r["format"] == "glb"          # was: Blender's re-export won and dropped fps, cuts, lens
    assert {"format": "glb+draco", "bytes": None, "skipped": "camera animation"} in r["candidates"]
    r = export_smallest(sc, str(tmp_path / "plain"), target="blender")   # (A7/E12: and no --draco offer for it)
    assert {"format": "glb+draco", "bytes": None, "skipped": "camera animation"} in r["candidates"]
    assert not any(c.get("skipped") == "off" for c in r["candidates"])
    sc.objects["cam"].data.anim = None                  # a still camera survives Blender's round trip
    r = export_smallest(sc, str(tmp_path / "still"), target="blender", allow_blender=True)
    assert calls and any(c["format"] == "glb+draco" and c["bytes"] for c in r["candidates"])


def test_stl_in_millimetres_gets_a_fit_hint(tmp_path):
    sc = Scene()
    m = box_mesh(colors=False, uvs=False)
    m.positions *= 40.0                                  # a 40 mm printed part read as 40 m
    sc.add(Obj(name="part", kind="mesh", data=m))
    s2 = load_file(save_file(sc, str(tmp_path / "part.stl"))["path"])
    assert any("fit part 2" in n for n in s2.meta.get("io_notes", []))     # was: no hint below 100 m
    s3 = load_file(save_file(sc, str(tmp_path / "part.glb"))["path"])
    assert not s3.meta.get("io_notes")                  # 40 m is plausible for a glTF scene


# --------------------------------------------------------------------------
# review fixes: photo meshes (no COLOR_0 next to a texture that replaces it, the mixxer photo),
# Material.meta in glTF, camera params on trim/pad/re-time
# --------------------------------------------------------------------------

def photo_scene(w=16, h=8, fmt="PNG", photo_image=None):
    """A photo-like mesh (what 'photo' makes): unlit material whose texture REPLACES the vertex
    colours; uvs at pixel centres; vertex colours = the photo (linear)."""
    from PIL import Image
    import io as _io
    rng = np.random.default_rng(7)
    px = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    buf = _io.BytesIO()
    Image.fromarray(px).save(buf, format=fmt)
    sc = Scene()
    mime = "image/png" if fmt == "PNG" else "image/jpeg"
    sc.images["cat_photo"] = (buf.getvalue(), mime)
    sc.materials["cat_photo"] = Material(name="cat_photo", color=(1, 1, 1, 1), roughness=1.0, preset="unlit",
                                         use_vertex_colors=False, texture="cat_photo")
    j, i = np.mgrid[0:h, 0:w]
    pos = np.stack([i.ravel() / w * 2 - 1, np.zeros(w * h), (h - 1 - j.ravel()) / w * 2], 1)
    uv = np.stack([(i.ravel() + 0.5) / w, 1.0 - (j.ravel() + 0.5) / h], 1)
    ids = np.arange(w * h).reshape(h, w)
    a, b, c, d = ids[1:, :-1].ravel(), ids[1:, 1:].ravel(), ids[:-1, 1:].ravel(), ids[:-1, :-1].ravel()
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    col = np.concatenate([srgb_to_linear(px.reshape(-1, 3) / 255.0), np.ones((w * h, 1))], 1)
    meta = {"photo": {"kind": "mesh", "image": photo_image or "cat_photo"}}
    sc.add(Obj(name="cat", kind="mesh", data=Mesh(positions=pos, faces=faces, colors=col, uvs=uv),
               materials=["cat_photo"], meta=meta))
    return sc, px


def _prims(path):
    doc, binc = glb_parts(path)
    return doc, binc, [p for m in doc["meshes"] for p in m["primitives"]]


@pytest.mark.parametrize("target", ["blender", "web"])
def test_photo_mesh_glb_has_no_color0_next_to_its_texture(tmp_path, target):
    sc, _ = photo_scene()
    r = export_smallest(sc, str(tmp_path / f"cat_{target}"), target=target)
    doc, _, prims = _prims(r["path"])
    assert len(prims) == 1
    assert "COLOR_0" not in prims[0]["attributes"] and "TEXCOORD_0" in prims[0]["attributes"]
    mat = doc["materials"][prims[0]["material"]]
    assert "baseColorTexture" in mat["pbrMetallicRoughness"] and "KHR_materials_unlit" in mat["extensions"]
    assert len(r["files"]) == 1                              # no photo file outside the mixxer target
    o2 = only(load_file(r["path"]), "mesh")
    m2 = sc.materials["cat_photo"]
    assert o2.data.colors is None and o2.data.uvs is not None
    back = load_file(r["path"]).materials[o2.materials[0]]
    assert back.use_vertex_colors is False and back.texture is not None and back.preset == m2.preset


def test_only_the_primitive_whose_material_ignores_vertex_colours_drops_color0(tmp_path):
    sc, _ = photo_scene()
    o = sc.objects["cat"]
    sc.materials["paint"] = Material(name="paint", color=(1, 1, 1, 1))            # multiplies vertex colours
    o.materials = ["cat_photo", "paint"]
    fm = np.zeros(o.data.n_faces, np.int32)
    fm[: o.data.n_faces // 3] = 1
    o.data.face_materials = fm
    path = save_file(sc, str(tmp_path / "two.glb"))["path"]
    doc, _, prims = _prims(path)
    by_mat = {doc["materials"][p["material"]]["name"]: p for p in prims}
    assert "COLOR_0" not in by_mat["cat_photo"]["attributes"] and "COLOR_0" in by_mat["paint"]["attributes"]
    assert by_mat["cat_photo"]["attributes"]["POSITION"] == by_mat["paint"]["attributes"]["POSITION"]
    m2 = only(load_file(path), "mesh").data                    # one vertex set again, not split per primitive
    assert m2.n_verts == o.data.n_verts and m2.colors is not None
    paint_v = np.unique(o.data.faces[fm == 1])
    near = {tuple(np.round(p, 5)): c for p, c in zip(m2.positions, m2.colors)}
    got = np.array([near[tuple(np.round(p, 5))] for p in o.data.positions[paint_v]])
    assert np.abs(got - o.data.colors[paint_v]).max() < 1.0 / 255 + 1e-6


def test_a_plain_colour_that_replaces_vertex_colours_drops_color0(tmp_path):
    sc = mesh_scene()                                            # vertex colours ...
    sc.materials["red"] = Material(name="red", color=(1, 0, 0, 1), use_vertex_colors=False)   # ... switched off
    sc.objects["box"].materials = ["red"]
    _, _, prims = _prims(save_file(sc, str(tmp_path / "red.glb"))["path"])
    assert "COLOR_0" not in prims[0]["attributes"]
    sc.materials["red"].use_vertex_colors = True
    _, _, prims = _prims(save_file(sc, str(tmp_path / "red2.glb"))["path"])
    assert "COLOR_0" in prims[0]["attributes"]


def test_mixxer_photo_mesh_bakes_the_photo_and_writes_the_picture(tmp_path):
    sc, px = photo_scene()
    r = export_smallest(sc, str(tmp_path / "cat__mesh"), target="mixxer")
    doc, binc, prims = _prims(r["path"])
    assert set(prims[0]["attributes"]) == {"POSITION", "COLOR_0"}
    assert "images" not in doc and "textures" not in doc
    col = accessor_array(doc, binc, prims[0]["attributes"]["COLOR_0"]).astype(np.float64) / 65535.0
    want = srgb_to_linear(px.reshape(-1, 3) / 255.0)             # the photo at each vertex's pixel
    assert np.abs(col[:, :3] - want).max() <= 0.5 / 65535 + 1e-6 and (col[:, 3] == 1).all()
    photo = str(tmp_path / "cat__photo.png")
    assert r["files"] == [r["path"], photo]
    assert open(photo, "rb").read() == sc.images["cat_photo"][0]    # a PNG that fits is copied as is
    assert r["bytes"] == os.path.getsize(r["path"])               # the mesh alone, not the picture
    assert r["groups"][0]["info"]["photo"]["file"] == "cat__photo.png"
    # save_file with the mixxer target writes it too
    res = save_file(sc, str(tmp_path / "x" / "rock.glb"), target="mixxer")
    assert [os.path.basename(f) for f in res["files"]] == ["rock.glb", "rock__photo.png"]


def test_mixxer_photo_prefers_the_source_photo_converts_and_scales(tmp_path):
    from PIL import Image
    import io as _io
    sc, _ = photo_scene(photo_image="orig")
    big = Image.new("RGB", (3000, 1500), (10, 200, 30))
    buf = _io.BytesIO()
    big.save(buf, format="JPEG")
    sc.images["orig"] = (buf.getvalue(), "image/jpeg")
    r = export_smallest(sc, str(tmp_path / "cat__mesh"), target="mixxer")
    ph = r["groups"][0]["info"]["photo"]
    assert ph["image"] == "orig" and ph["scaled"]
    with Image.open(str(tmp_path / "cat__photo.png")) as im:
        assert im.format == "PNG" and im.size == (2048, 1024)
    # a textured mesh without photo meta: its texture is the picture; a mesh without either: no picture
    sc, _ = photo_scene()
    sc.objects["cat"].meta = {}
    sc.images["cat_photo"] = (sc.images["cat_photo"][0], "image/png")
    r = export_smallest(sc, str(tmp_path / "t__mesh"), target="mixxer")
    assert r["files"][-1].endswith("t__photo.png")
    sc2 = Scene()
    sc2.add(Obj(name="g", kind="mesh", data=grid_mesh()))
    r = export_smallest(sc2, str(tmp_path / "g__mesh"), target="mixxer")
    assert r["files"] == [r["path"]] and "photo" not in r["groups"][0]["info"]


def test_gltf_alpha_mask_cutoff_blend_and_extras_round_trip(tmp_path):
    g = GB()
    pa = g.arr(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), 5126, "VEC3")
    pa_min = {"min": [0, 0, 0], "max": [1, 1, 0]}
    g.doc["accessors"][pa].update(pa_min)
    g.doc["materials"] = [
        {"name": "leaf", "alphaMode": "MASK", "alphaCutoff": 0.3, "extras": {"author": "me", "tags": ["a"]},
         "pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.8, 0.2, 1.0]}},
        {"name": "veil", "alphaMode": "BLEND", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1]}}]
    g.node(mesh=g.mesh([{"attributes": {"POSITION": pa}, "material": 0},
                        {"attributes": {"POSITION": pa}, "material": 1}]))
    (tmp_path / "in.glb").write_bytes(g.glb())
    sc = load_file(str(tmp_path / "in.glb"))
    leaf, veil = sc.materials["leaf"], sc.materials["veil"]
    assert leaf.meta == {"alpha_mode": "MASK", "alpha_cutoff": pytest.approx(0.3),
                         "extras": {"author": "me", "tags": ["a"]}}
    assert veil.meta == {"alpha_mode": "BLEND"}
    leaf.meta["note"] = "kept by c3d"
    doc, _ = check_glb_valid(save_file(sc, str(tmp_path / "out.glb"))["path"])
    mats = {m["name"]: m for m in doc["materials"]}
    assert mats["leaf"]["alphaMode"] == "MASK" and mats["leaf"]["alphaCutoff"] == pytest.approx(0.3)
    assert mats["leaf"]["extras"]["author"] == "me" and mats["leaf"]["extras"]["c3d"]["meta"] == {"note": "kept by c3d"}
    assert mats["veil"]["alphaMode"] == "BLEND"
    s3 = load_file(str(tmp_path / "out.glb"))
    assert s3.materials["leaf"].meta == leaf.meta and s3.materials["veil"].meta == {"alpha_mode": "BLEND"}
    # and through a .c3d save
    p = s3.save(str(tmp_path / "s.c3d"))
    assert Scene.load(p).materials["leaf"].meta == leaf.meta


def _move_with_params(f0=1, n=48, fps=24):
    sc, eye = _cam_scene(fps, f0, n, cut_index=9)               # cut at f0 + 9
    a = sc.objects["cam"].data.anim
    a.params.update(frame_start=f0, frames=n, frame_end=f0 + n - 1, fps=fps, seconds=round(n / fps, 4),
                    cuts=[f0 + 9, f0 + 29], hits=[[f0 + 4.0, "snap"], [f0 + 9.0, "cut"], [f0 + 29.0, "cut"],
                                                  [f0 + n - 1.5, "kick"]],
                    beat_frames=[f0 + 12.0 * k for k in range(4)], recipe={"frames": n, "frame_start": f0})
    return sc, eye


def test_merge_into_trims_a_move_and_its_params():
    from chimera3d.io import merge_into
    src, eye = _move_with_params(f0=1, n=48)
    dst = Scene(frame_start=20, frame_end=30)
    cam = merge_into(dst, src)[0]
    a = cam.data.anim
    assert a.n_frames == 29 and np.allclose(a.positions, eye[19:])            # frames keep their numbers
    p = a.params
    assert (p["frame_start"], p["frames"], p["frame_end"], p["seconds"]) == (20, 29, 48, round(29 / 24, 4))
    assert p["cuts"] == [30]                                                  # 10 is before the new start
    assert p["hits"] == [[30.0, "cut"], [47.5, "kick"]]
    assert p["beat_frames"] == [25.0, 37.0]
    assert p["recipe"] == {"frames": 48, "frame_start": 1}                    # never edited
    from chimera3d.cameras.presets import export_keys
    keys = export_keys(dst, cam)
    assert keys["cuts"] == [30] and keys["frame_start"] == 20


def test_merge_into_pads_a_move_and_keeps_its_frame_numbers(tmp_path):
    from chimera3d.io import merge_into
    src, eye = _move_with_params(f0=50, n=48)
    dst = Scene(frame_start=1, frame_end=10)
    a = merge_into(dst, src)[0].data.anim
    assert a.n_frames == 97 and np.allclose(a.positions[:49], eye[0]) and np.allclose(a.positions[49:], eye)
    p = a.params
    assert (p["frame_start"], p["frames"], p["frame_end"]) == (1, 97, 97) and dst.frame_end == 97
    assert p["cuts"] == [59, 79] and p["beat_frames"] == [50.0, 62.0, 74.0, 86.0]
    assert [h[0] for h in p["hits"]] == [54.0, 59.0, 79.0, 96.5]
    # the GLB writer switches 0.25 frame before each cut, at the same scene frames
    path = save_file(dst, str(tmp_path / "padded.glb"))["path"]
    doc, binc = glb_parts(path)
    t = accessor_array(doc, binc, doc["animations"][0]["samplers"][0]["input"])[:, 0]
    for c in (59, 79):
        assert np.isclose(t, (c - 0.25) / 24, atol=1e-5).any()
    back = load_file(path).objects["cam"].data.anim
    assert back.params["cuts"] == [59, 79] and back.n_frames == 97


def test_retime_moves_every_frame_param():
    src, eye = _move_with_params(f0=1, n=60, fps=30)
    a = cv.retime_camera_anim(src.objects["cam"].data.anim, 30, 1, 24, 1)
    p = a.params
    assert a.n_frames == 48 and (p["fps"], p["frame_start"], p["frames"], p["frame_end"]) == (24, 1, 48, 48)
    assert p["seconds"] == 2.0
    assert p["cuts"] == [math.ceil((10 - 0.25) * 0.8), math.ceil((30 - 0.25) * 0.8)]
    assert p["beat_frames"] == [round(b * 0.8, 3) for b in (1.0, 13.0, 25.0, 37.0)]
    assert p["hits"][0] == [round(5.0 * 0.8, 3), "snap"] and p["hits"][-1][1] == "kick"


def test_glb_cut_keys_follow_the_params_frame_numbers(tmp_path):
    """A move baked at frame 1 in a scene whose first frame later became 101 (params not shifted):
    the cut is anim frame 9 either way, not dropped."""
    sc, eye = _move_with_params(f0=1, n=48)
    sc.frame_start, sc.frame_end = 101, 148
    path = save_file(sc, str(tmp_path / "late.glb"))["path"]
    doc, binc = glb_parts(path)
    smp = doc["animations"][0]["samplers"][0]
    t = accessor_array(doc, binc, smp["input"])[:, 0]
    assert len(t) == 48 + 4                                        # two hold/switch keys per cut
    for k in (9, 29):
        sw = (101 + k - 0.25) / 24
        assert np.isclose(t, sw, atol=1e-5).any()


def test_obj_leaves_out_vertex_colours_a_texture_replaces(tmp_path):
    sc, _ = photo_scene()
    files = save_file(sc, str(tmp_path / "cat.obj"))["files"]
    text = open(files[0]).read()
    v = [ln for ln in text.splitlines() if ln.startswith("v ")]
    assert v and all(len(ln.split()) == 4 for ln in v)            # x y z only
    mtl = next(f for f in files if f.endswith(".mtl"))
    assert any(f.endswith(".png") for f in files) and "map_Kd" in open(mtl).read()
    sc.materials["cat_photo"].use_vertex_colors = True
    text = open(save_file(sc, str(tmp_path / "cat2.obj"))["files"][0]).read()
    assert all(len(ln.split()) == 7 for ln in text.splitlines() if ln.startswith("v "))


def test_renumber_camera_params_when_the_first_frame_moves():
    sc, eye = _move_with_params(f0=1, n=48)
    a = sc.objects["cam"].data.anim
    cv.renumber_camera_params(a, 101, 24)
    p = a.params
    assert a.n_frames == 48 and np.allclose(a.positions, eye)                 # frames untouched
    assert (p["frame_start"], p["frame_end"], p["frames"]) == (101, 148, 48)
    assert p["cuts"] == [110, 130] and p["beat_frames"] == [101.0, 113.0, 125.0, 137.0]
    assert [h[0] for h in p["hits"]] == [105.0, 110.0, 130.0, 147.5]
    assert cv.anim_cut_indices(a, 101) == [9, 29]                             # the same frames cut


# ---------------------------------------------------------------- review fixes (core-scene-io)

def test_reader_keeps_a_third_party_primitive_without_color0_white(tmp_path):
    """Two primitives share POSITION, only one has COLOR_0, and neither material is ours: glTF draws
    the second without vertex colours (white), so it must not take the first one's colours."""
    g = GB()
    pa = g.arr(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32), 5126, "VEC3")
    g.doc["accessors"][pa].update({"min": [0, 0, 0], "max": [1, 1, 0]})
    ca = g.arr(np.tile(np.array([[255, 0, 0, 255]], np.uint8), (4, 1)), 5121, "VEC4", normalized=True)
    i1 = g.arr(np.array([0, 1, 2], np.uint16), 5123, "SCALAR")
    i2 = g.arr(np.array([0, 2, 3], np.uint16), 5123, "SCALAR")
    g.doc["materials"] = [{"name": "red_paint"}, {"name": "plain"}]
    g.node(mesh=g.mesh([{"attributes": {"POSITION": pa, "COLOR_0": ca}, "indices": i1, "material": 0},
                        {"attributes": {"POSITION": pa}, "indices": i2, "material": 1}]))
    (tmp_path / "q.glb").write_bytes(g.glb())
    sc = load_file(str(tmp_path / "q.glb"))
    o = only(sc, "mesh")
    m = o.data
    col = cv.bake_colors(sc, o, m)
    fm = m.face_materials
    plain = o.materials.index("plain")
    assert np.allclose(col[m.faces[fm == plain].reshape(-1), :3], 1.0)        # white, as in the file
    assert np.allclose(col[m.faces[fm != plain].reshape(-1), :3], [1, 0, 0])
    # re-exported, the plain primitive still shows white in any viewer
    doc, binc, prims = _prims(save_file(sc, str(tmp_path / "again.glb"))["path"])
    for p in prims:
        name = doc["materials"][p["material"]]["name"]
        c = accessor_array(doc, binc, p["attributes"]["COLOR_0"]).astype(float) / 255.0
        used = np.unique(accessor_array(doc, binc, p["indices"]).reshape(-1)).astype(int)
        assert np.allclose(c[used, :3], [1, 1, 1] if name == "plain" else [1, 0, 0]), name


@pytest.mark.parametrize("fmt", ["glb", "obj", "ply", "stl"])
def test_exporting_a_mesh_with_broken_face_numbers_names_it_and_writes_nothing(tmp_path, fmt):
    out = tmp_path / "out"
    out.mkdir()
    sc = Scene()
    sc.add(Obj(name="rock", kind="mesh", data=Mesh(positions=np.eye(3), faces=[[0, 1, 2], [0, 1, 7]])))
    with pytest.raises(C3DError, match="'rock' has faces .* Run: clean rock"):
        save_file(sc, str(out / f"r.{fmt}"))
    sc.objects["rock"].data.faces = np.array([[0, 1, 2], [0, 1, -1]], np.int32)       # numpy would wrap -1
    with pytest.raises(C3DError, match="Run: clean rock"):
        export_smallest(sc, str(out / "r__mesh"), target="mixxer")
    assert os.listdir(out) == []                                   # no broken file left behind


def test_merge_into_sets_the_still_pose_to_the_trimmed_moves_first_frame():
    from chimera3d.io import merge_into
    from chimera3d.scene import quat_to_matrix3
    src, eye = _move_with_params(f0=1, n=48)
    a0 = src.objects["cam"].data.anim
    a0.lens_mm[:] = np.linspace(30, 60, 48)
    dst = Scene(frame_start=20, frame_end=30)
    cam = merge_into(dst, src)[0]
    a = cam.data.anim
    assert np.allclose(cam.location, eye[19]) and np.allclose(cam.location, a.positions[0])
    assert np.allclose(euler_to_matrix3(cam.rotation), quat_to_matrix3(a.rotations[0].astype(np.float64)),
                       atol=1e-6)
    assert cam.data.lens_mm == pytest.approx(float(a.lens_mm[0]))
    src2, eye2 = _move_with_params(f0=1, n=48)                    # same start and fps: nothing changes
    cam2 = merge_into(Scene(frame_start=1), src2)[0]
    assert np.allclose(cam2.location, eye2[0]) and cam2.data.anim is src2.objects["cam"].data.anim


# ---------------------------------------------------------------- phase 3 fixes (fix-io)

def test_thin_module_is_numpy_only_and_shared_by_convert_and_points():
    """K13: the stratified thinning lives in io/thin.py, which imports only numpy (the Blender extension
    copies it), and every old name still imports from io.convert and ops.points (the same functions)."""
    import ast
    from chimera3d.io import thin
    from chimera3d.ops import points as PT
    tree = ast.parse(open(thin.__file__, encoding="utf-8").read())
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert mods <= {"numpy", "math", "typing", "__future__"}, mods
    assert not any(isinstance(n, ast.ImportFrom) and n.level for n in ast.walk(tree))      # no relative imports
    for name in ("stratified_indices", "morton_codes", "knn_mean_dist", "point_spacing", "points_to_triangles",
                 "_spread3", "_SHIFTS", "_facing_basis", "MIXXER_MAX_POINTS", "FRONT"):
        assert getattr(cv, name) is getattr(thin, name), name
    for name in ("stratified_indices", "morton_codes", "knn_mean_dist", "point_spacing", "points_to_triangles",
                 "_spread3", "_SHIFTS", "_facing_basis"):
        assert getattr(PT, name) is getattr(thin, name), name
    # the builder and its numpy-only core give the same triangles
    P = np.random.default_rng(2).normal(size=(30000, 3))
    m, info = cv.points_to_tri_mesh(P, np.ones((len(P), 4)))
    v, f, c, info2 = thin.tri_cloud(P, np.ones((len(P), 4)))
    assert np.array_equal(m.positions, v) and np.array_equal(m.faces, f) and info == info2
    assert info["points"] == cv.MIXXER_MAX_POINTS and info["downsampled"]


def _mesh_points_splats_scene():
    sc = Scene()
    sc.add(Obj(name="room", kind="mesh", data=grid_mesh(20, 15)))
    sc.add(Obj(name="room_points", kind="points", data=random_points(3000)))
    sc.add(Obj(name="room_splats", kind="splats", data=random_splats(500)))
    return sc


def test_blender_export_puts_points_in_their_own_ply(tmp_path):
    """Blender draws a cloud only from a PLY (Chimera Splat > Import Point Cloud): glTF POINTS come in as a
    vertex-only mesh that renders nothing.  So, like splats, points get a file of their own."""
    sc = _mesh_points_splats_scene()
    r = export_smallest(sc, str(tmp_path / "ph"), target="blender")
    names = [os.path.basename(f) for f in r["files"]]
    assert names[0] in ("ph.glb", "ph.ply") and names[1:] == ["ph__points.ply", "ph__splats.spz"]
    assert [g["objects"] for g in r["groups"]] == [["room"], ["room_points"], ["room_splats"]]
    assert all(o.kind == "mesh" for o in load_file(r["files"][0]).objects.values())        # no POINTS in it
    pts = only(load_file(r["files"][1]), "points").data
    assert pts.n_points == 3000
    # points with a camera: the camera in the GLB, the cloud in the PLY; points alone keep the plain stem
    sc2 = Scene()
    sc2.add(Obj(name="p", kind="points", data=random_points(100)))
    sc2.add(Obj(name="cam", kind="camera", data=Camera(), location=(0, -5, 1)))
    r = export_smallest(sc2, str(tmp_path / "pc"), target="blender")
    assert [os.path.basename(f) for f in r["files"]] == ["pc.glb", "pc__points.ply"]
    r = export_smallest(sc2, str(tmp_path / "solo"), objects=["p"], target="blender")
    assert [os.path.basename(f) for f in r["files"]] == ["solo.ply"]
    # the web viewer and Mixxer still get one file
    assert len(export_smallest(sc, str(tmp_path / "w"), target="web")["files"]) == 1


def test_point_radii_survive_ply_and_glb(tmp_path):
    """PLY points carry 'property float radius' (world: times the object's scale), as c3d and Chimera
    Splat's Import Point Cloud read it; GLB keeps per-point radii in a _RADIUS attribute."""
    sc = Scene()
    sc.add(Obj(name="pts", kind="points", data=Points(positions=random_points(500).positions, point_size=0.015)))
    res = save_file(sc, str(tmp_path / "pts.ply"))
    head = open(res["path"], "rb").read(400)
    assert b"property float radius" in head
    p = only(load_file(res["path"]), "points").data
    assert p.point_size == pytest.approx(0.015) and p.radii is None          # one radius: the point size
    # per-point radii, and an object scale of 2 (world radius = stored x 2)
    rad = np.linspace(0.005, 0.02, 500).astype(np.float32)
    sc.objects["pts"].data.radii = rad
    sc.objects["pts"].scale = (2.0, 2.0, 2.0)
    for fmt in ("ply", "glb"):
        p = only(load_file(save_file(sc, str(tmp_path / f"r.{fmt}"))["path"]), "points").data
        assert np.allclose(p.radii, rad * 2, rtol=1e-6), fmt
    doc, _ = glb_parts(str(tmp_path / "r.glb"))
    assert "_RADIUS" in doc["meshes"][0]["primitives"][0]["attributes"]
    # clouds of different point sizes merged into one PLY keep their own sizes
    sc2 = Scene()
    sc2.add(Obj(name="a", kind="points", data=Points(positions=np.zeros((3, 3)), point_size=0.01)))
    sc2.add(Obj(name="b", kind="points", data=Points(positions=np.ones((2, 3)), point_size=0.03)))
    p = only(load_file(save_file(sc2, str(tmp_path / "ab.ply"))["path"]), "points").data
    assert np.allclose(np.sort(p.radii), [0.01, 0.01, 0.01, 0.03, 0.03])


def test_mixxer_colors_are_16_bit_and_keep_dark_photos(tmp_path):
    """glTF COLOR_0 is linear and Blender (Mixxer's loader) keeps 8-bit sRGB: 8-bit linear left a dark photo
    only 4 levels below sRGB 40.  The Mixxer GLB writes normalized 16-bit colours (within 0.5/255 in sRGB)."""
    sc = Scene()
    m = grid_mesh(16, 16)
    srgb = np.linspace(0, 40, m.n_verts) / 255.0                               # a dark ramp
    m.colors = np.concatenate([np.repeat(srgb_to_linear(srgb)[:, None], 3, 1), np.ones((m.n_verts, 1))], 1)
    sc.add(Obj(name="dark", kind="mesh", data=m))
    r = export_smallest(sc, str(tmp_path / "dark__mesh"), target="mixxer")
    doc, binc, prims = _prims(r["path"])
    acc = doc["accessors"][prims[0]["attributes"]["COLOR_0"]]
    assert acc["componentType"] == G.USHORT and acc["normalized"] and acc["type"] == "VEC4"
    back = only(load_file(r["path"])).data.colors[:, 0]
    got = np.round(linear_to_srgb(back) * 255)
    assert np.abs(linear_to_srgb(back) - srgb).max() * 255 < 0.51
    assert len(np.unique(got[got < 40])) >= 30                                  # was 6 levels (0, 13, 22, 28 ..)
    # other targets: 16-bit only where 8 bits of linear light would band the colours
    assert G.u8_bands(m.colors) and not G.u8_bands(np.tile([1.0, 0.5, 0.25, 1.0], (50, 1)))
    doc, _, prims = _prims(save_file(sc, str(tmp_path / "d.glb"), target="web")["path"])
    assert doc["accessors"][prims[0]["attributes"]["COLOR_0"]]["componentType"] == G.USHORT
    sc.objects["dark"].data.colors[:, :3] = [1.0, 0.5, 0.25]
    doc, _, prims = _prims(save_file(sc, str(tmp_path / "b.glb"), target="web")["path"])
    assert doc["accessors"][prims[0]["attributes"]["COLOR_0"]]["componentType"] == G.UBYTE


def test_two_animated_cameras_share_one_gltf_animation(tmp_path):
    """Blender's glTF importer plays only a file's first animation (the rest become muted NLA tracks), so
    every camera move goes into one animation; c3d reads each camera's preset and params back."""
    sc = Scene(fps=24)
    n = 48
    for name, preset, r0 in (("camA", "slingshot", 4.0), ("camB", "whip-orbit", 6.0)):
        t = np.arange(n) / 10.0
        eye = np.stack([r0 * np.cos(t), r0 * np.sin(t) - 4, 1 + 0.01 * np.arange(n)], 1)
        q = cv.quat_continuous(cv.mat_to_quat(np.stack([look_at_matrix3(e, (0, 0, 0.5)) for e in eye])))
        anim = CameraAnim(positions=eye, rotations=q, lens_mm=np.full(n, 35.0), preset=preset,
                          params={"bpm": 120 if name == "camA" else 128, "cuts": []})
        sc.add(Obj(name=name, kind="camera", data=Camera(lens_mm=35.0, anim=anim), location=tuple(eye[0])))
    res = save_file(sc, str(tmp_path / "two.glb"))
    doc, _ = check_glb_valid(res["path"])
    assert len(doc["animations"]) == 1
    an = doc["animations"][0]
    nodes = {ch["target"]["node"] for ch in an["channels"]}
    assert len(nodes) == 2 and all(an["samplers"][ch["sampler"]] for ch in an["channels"])
    s2 = load_file(res["path"])
    for name, preset, bpm in (("camA", "slingshot", 120), ("camB", "whip-orbit", 128)):
        a, b = sc.objects[name].data.anim, s2.objects[name].data.anim
        assert b.preset == preset and b.params["bpm"] == bpm
        assert np.allclose(a.positions, b.positions, atol=1e-5)
    assert res["info"]["anim_keys"] == 2 * n
    # an older file (one animation per camera) still reads with its own extras
    an = doc["animations"][0]
    old = []
    for k, cam in enumerate(an["extras"]["c3d"]["cameras"]):
        chans = [dict(ch, sampler=len(old) * 0 + i) for i, ch in enumerate(c for c in an["channels"]
                                                                            if c["target"].get("node") == cam["node"])]
        smps = [an["samplers"][c["sampler"]] for c in an["channels"] if c["target"].get("node") == cam["node"]]
        old.append({"name": cam["name"], "samplers": smps, "channels": chans,
                    "extras": {"c3d": {"preset": cam["preset"], "params": cam["params"], "fps": 24, "frame_start": 1}}})
    doc["animations"] = old
    _, binc = glb_parts(res["path"])
    (tmp_path / "old.glb").write_bytes(G.glb_bytes(doc, binc))
    s3 = load_file(str(tmp_path / "old.glb"))
    assert [s3.objects[c].data.anim.preset for c in ("camA", "camB")] == ["slingshot", "whip-orbit"]


def _ply_face_file(tmp_path, name, count_type, face_bytes, n_faces):
    hdr = ("ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
           f"property float z\nelement face {n_faces}\nproperty list {count_type} int vertex_indices\nend_header\n")
    p = tmp_path / name
    p.write_bytes(hdr.encode() + np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], "<f4").tobytes() + face_bytes)
    return str(p)


def test_ply_list_counts_are_checked_before_anything_is_allocated(tmp_path):
    """A list count is damage when it is negative, needs more bytes than are left, or (ASCII) does not match
    the values on its line: a C3DError at once, never a loop over a header's 10^15 faces or 40 GB."""
    import time
    t0 = time.time()
    tri = struct.pack("<b3i", 3, 0, 1, 2)
    neg = struct.pack("<b", -1) + b"\xff" * 12
    for name, data, n in (("neg_first", neg, 1), ("neg_later", tri + neg, 2),           # fast and general path
                          ("huge", tri, 10 ** 15), ("short", tri, 3)):
        with pytest.raises(C3DError, match="damaged|truncated"):
            load_file(_ply_face_file(tmp_path, name + ".ply", "char", data, n))
    hdr = ("ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
           "element face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n")
    for line in ("1000000000 0 1 2", "-3 0 1 2", "inf 0 1 2"):
        (tmp_path / "a.ply").write_text(hdr + line + "\n")
        with pytest.raises(C3DError, match="damaged|bad 'face'"):
            load_file(str(tmp_path / "a.ply"))
    assert time.time() - t0 < 5
    with pytest.raises(ValueError):
        cv.fan_triangulate(np.array([10 ** 9]), np.array([0, 1, 2]))
    # mixed polygon sizes and other list types still read
    quad = struct.pack("<B4i", 4, 0, 1, 2, 0)
    m = only(load_file(_ply_face_file(tmp_path, "mixed.ply", "uchar", struct.pack("<B3i", 3, 0, 1, 2) + quad, 2))).data
    assert m.n_faces == 2                                     # (the quad repeats a corner: one fan triangle left)


def test_spz_is_decompressed_no_further_than_its_splats_need(tmp_path):
    """A 300 KB .spz of one splat followed by 300 MB of deflated zeros used 662 MB: the header is read
    first, then at most what its splats need (plus 1 MB); a longer stream is damaged."""
    import tracemalloc
    import zlib
    one = SP.spz_bytes(random_splats(1))
    raw = gzip.decompress(one)
    co = zlib.compressobj(9, zlib.DEFLATED, 31)
    bomb = co.compress(raw) + b"".join(co.compress(bytes(1 << 20)) for _ in range(64)) + co.flush()
    (tmp_path / "bomb.spz").write_bytes(bomb)
    tracemalloc.start()
    with pytest.raises(C3DError, match="more data than its 1 splats need"):
        load_file(str(tmp_path / "bomb.spz"))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 16 << 20, peak                              # was: the whole 64 MB stream (and more)
    # a header that claims far more splats than the file could hold
    co = zlib.compressobj(9, zlib.DEFLATED, 31)
    liar = co.compress(struct.pack("<IIIBBBB", SP.SPZ_MAGIC, 3, 10 ** 9, 0, 12, 0, 0)) + co.flush()
    (tmp_path / "liar.spz").write_bytes(liar)
    with pytest.raises(C3DError, match="claims 1,000,000,000 splats"):
        load_file(str(tmp_path / "liar.spz"))
    # a little extra data after the splats (an extension) is fine; a cut stream is damaged
    (tmp_path / "ext.spz").write_bytes(gzip.compress(raw + b"\0" * 1000))
    assert only(load_file(str(tmp_path / "ext.spz"))).data.n_splats == 1
    good = SP.spz_bytes(random_splats(3000))
    (tmp_path / "cut.spz").write_bytes(good[:len(good) // 2])
    with pytest.raises(C3DError, match="damaged"):
        load_file(str(tmp_path / "cut.spz"))


def test_spz_is_written_at_gzip_level_6():
    """Level 9 took 58 s for a million SH-3 splats (level 6: 5 s, 3% bigger), as splatgen's own writer."""
    data = SP.spz_bytes(random_splats(200, sh=1))
    assert data[8] == 0                                       # gzip XFL: 2 = level 9, 4 = level 1, 0 = others
    assert gzip.decompress(data)[:4] == struct.pack("<I", SP.SPZ_MAGIC)


def test_accessors_without_data_cost_at_most_a_few_times_the_file(tmp_path):
    """A 448-byte GLB whose POSITION accessor had no bufferView made 1M-4M zero vertices (1 GB RSS)."""
    for count in (100_000, 1_000_000):
        g = GB()
        g.arr(np.zeros((3, 3), np.float32), 5126, "VEC3")
        pa = g.acc(None, 5126, "VEC3", count)
        g.node(mesh=g.mesh([{"attributes": {"POSITION": pa}}]), name="z")
        (tmp_path / "z.glb").write_bytes(g.glb())
        with pytest.raises(C3DError, match="no data behind them"):
            load_file(str(tmp_path / "z.glb"))
    # a sparse accessor over a base of zeros the size of real data still reads
    g = GB()
    pos = g.arr(np.random.default_rng(0).random((20000, 3)).astype(np.float32), 5126, "VEC3")
    ix = g.view(np.array([3], np.uint16).tobytes())
    vals = g.view(np.array([[0.25, 0.5, 1.0, 1.0]], np.float32).tobytes())
    ca = g.acc(None, 5126, "VEC4", 20000, sparse={"count": 1, "indices": {"bufferView": ix, "componentType": 5123},
                                                  "values": {"bufferView": vals}})
    g.node(mesh=g.mesh([{"attributes": {"POSITION": pos, "COLOR_0": ca}, "mode": 0}]), name="s")
    (tmp_path / "s.glb").write_bytes(g.glb())
    p = only(load_file(str(tmp_path / "s.glb"))).data
    assert p.n_points == 20000 and np.allclose(p.colors[3], [0.25, 0.5, 1.0, 1.0])


def test_external_references_stay_inside_the_models_folder(tmp_path):
    """glTF URIs are relative: an absolute path, a scheme or '..' out of the folder never reads another
    file of this computer into the scene (or into a shipped export); a buffer reads at most byteLength."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.png").write_bytes(png_bytes())
    (outside / "secret.bin").write_bytes(np.zeros((3, 3), np.float32).tobytes())
    model = tmp_path / "model"
    model.mkdir()
    g = GB()
    pos = g.arr(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), 5126, "VEC3")
    uv = g.arr(np.array([[0, 0], [1, 0], [0, 1]], np.float32), 5126, "VEC2")
    g.node(mesh=g.mesh([{"attributes": {"POSITION": pos, "TEXCOORD_0": uv}, "material": 0}]), name="t")
    g.doc["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]
    g.doc["textures"] = [{"source": 0}]
    blob = bytes(g.bin) + b"\0" * ((-len(g.bin)) % 4)
    (model / "data.bin").write_bytes(blob + b"EXTRA" * 1000)              # longer than byteLength
    for uri in (str(outside / "secret.png"), "../outside/secret.png", "file://" + str(outside / "secret.png")):
        g.doc["images"] = [{"uri": uri}]
        g.doc["buffers"] = [{"byteLength": len(blob), "uri": "data.bin"}]
        (model / "t.gltf").write_text(json.dumps(g.doc))
        sc = load_file(str(model / "t.gltf"))
        assert not sc.images, uri
        assert any("outside the model's folder" in n for n in sc.meta["io_notes"]), uri
    # a texture of that name beside the model is used (copying textures there is the fix)
    (model / "secret.png").write_bytes(png_bytes(color=(0, 255, 0, 255)))
    sc = load_file(str(model / "t.gltf"))
    assert len(sc.images) == 1
    for uri in (str(outside / "secret.bin"), "../outside/secret.bin"):
        g.doc["buffers"] = [{"byteLength": 36, "uri": uri}]
        (model / "b.gltf").write_text(json.dumps(g.doc))
        with pytest.raises(C3DError, match="outside the model's folder"):
            load_file(str(model / "b.gltf"))
    r = G._Reader({"buffers": [{"byteLength": len(blob), "uri": "data.bin"}]}, None, str(model), "t.gltf")
    assert r.buffer(0) == blob                                # never more than byteLength
    # OBJ: map_Kd with an absolute path or '..' only finds a file of that name beside the .obj
    (tmp_path / "other.png").write_bytes(png_bytes())
    for ref in (str(tmp_path / "other.png"), "../other.png"):
        (model / "m.mtl").write_text(f"newmtl m\nKd 1 1 1\nmap_Kd {ref}\n")
        (model / "m.obj").write_text("mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\n"
                                     "usemtl m\nf 1/1 2/2 3/3\n")
        sc = load_file(str(model / "m.obj"))
        assert not sc.images, ref
        assert any("outside the model's folder" in n for n in sc.meta["io_notes"]), ref


def test_ascii_stl_memory_follows_the_vertices_not_the_longest_word(tmp_path):
    """numpy's fixed-width string array of every word made a 176 KB file with a 4,000-character solid name
    use 995 MB; only the words after 'vertex' are read now."""
    import tracemalloc
    tri = "facet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\n"
    (tmp_path / "long.stl").write_text("solid " + "N" * 4000 + "\n" + tri * 2000 + "endsolid\n")
    tracemalloc.start()
    m = only(load_file(str(tmp_path / "long.stl"))).data
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert m.n_faces == 2000 and m.n_verts == 3 and peak < 32 << 20, peak
    (tmp_path / "bad.stl").write_text("solid x\nfacet normal 0 0 1\nouter loop\nvertex 0 0 zero\nvertex 1 0 0\n"
                                      "vertex 0 1 0\nendloop\nendfacet\nendsolid\n")
    with pytest.raises(C3DError, match="bad number after 'vertex'"):
        load_file(str(tmp_path / "bad.stl"))


def test_texture_sampling_memory_follows_the_samples(tmp_path):
    """The Mixxer bake converted the whole texture to float and linearised it for a few UVs (one triangle
    with a 6000x6000 texture used 2.8 GB): only the 4 texels around each sample are converted now."""
    import tracemalloc
    rng = np.random.default_rng(5)
    img = rng.integers(0, 256, (2048, 2048, 4), dtype=np.uint8)
    uv = rng.random((300, 2))
    tracemalloc.start()
    got = cv.sample_texture(img, uv)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 4 << 20, peak                               # the old way: 2048 x 2048 x 4 floats = 64 MB
    full = img.astype(np.float32) / 255.0                     # the reference: convert everything first
    full[..., :3] = srgb_to_linear(full[..., :3])
    h, w = img.shape[:2]
    x, y = uv[:, 0] * w - 0.5, (1.0 - uv[:, 1]) * h - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    want = (full[y0 % h, x0 % w] * (1 - fx) * (1 - fy) + full[y0 % h, (x0 + 1) % w] * fx * (1 - fy)
            + full[(y0 + 1) % h, x0 % w] * (1 - fx) * fy + full[(y0 + 1) % h, (x0 + 1) % w] * fx * fy)
    assert np.allclose(got, want, atol=1e-6)


# ---------------------------------------------------------------- the sweep

def test_dark_point_colours_get_16_bit_color_0(tmp_path):
    """splat-gen ships points as GLB and Chimera Splat imports them: a night photo's points kept 8-9 levels a channel
    in 8-bit linear COLOR_0. Point colours now get 16 bits whenever 8 would band them; bright plain ones stay 8."""
    from chimera3d.scene import linear_to_srgb, srgb_to_linear
    n = 4000
    srgb = np.linspace(0, 50, n) / 255.0                       # sRGB 0..50: a dark ramp
    lin = srgb_to_linear(srgb)
    pts = Points(positions=np.random.default_rng(1).random((n, 3)),
                 colors=np.stack([lin, lin, lin, np.ones(n)], 1))
    sc = Scene()
    sc.add(Obj(name="night", kind="points", data=pts))
    path = save_file(sc, str(tmp_path / "night.glb"), target="web")["path"]
    doc, _b, prims = _prims(path)
    acc = doc["accessors"][prims[0]["attributes"]["COLOR_0"]]
    assert prims[0]["mode"] == 0 and acc["componentType"] == G.USHORT and acc["normalized"]
    back = only(load_file(path), "points").data.colors[:, 0]
    assert np.abs(linear_to_srgb(np.clip(back, 0, 1)) - srgb).max() * 255 < 0.51
    sc.objects["night"].data.colors = np.tile([1.0, 0.5, 0.25, 1.0], (n, 1))
    doc, _b, prims = _prims(save_file(sc, str(tmp_path / "bright.glb"), target="web")["path"])
    assert doc["accessors"][prims[0]["attributes"]["COLOR_0"]]["componentType"] == G.UBYTE


def test_a_picture_given_to_import_says_photo(c3d, tmp_path, monkeypatch):
    """'import cat.png' said "cannot read .png" and qwen3.5:2b sent it twice; 'import kitty' said file not found."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cat.png").write_bytes(png_bytes())
    (tmp_path / "kitty.png").write_bytes(png_bytes())
    for line, name in (("import cat.png", "cat.png"), ("open cat.png", "cat.png"), ("import kitty", "kitty.png")):
        ok, res = c3d(line)
        assert not ok and f"{name} is a picture, not a 3D file. make 3D from it: photo {name} points" in \
            res[-1]["message"], res[-1]
    with pytest.raises(C3DError) as e:
        load_file(str(tmp_path / "cat.png"))
    assert "photo cat.png points" in str(e.value)


def test_a_c3d_export_of_photo_points_keeps_the_picture(c3d, tmp_path):
    """K14 follow-up: points and splats carry meta['photo']['image'] without a material, and the .c3d export left the
    picture out, so 'export pp mixxer' after opening it wrote no __photo.png."""
    sc = Scene()
    sc.images["cat_photo"] = (png_bytes(8, 8), "image/png")
    sc.add(Obj(name="cat_points", kind="points", data=Points(positions=np.random.default_rng(2).random((30, 3))),
               meta={"photo": {"image": "cat_photo", "kind": "points"}}))
    sc.save(c3d.scene_path)
    ok, res = c3d(f'export "{tmp_path / "pts_only.c3d"}" --obj cat_points')
    assert ok, res
    assert "cat_photo" in Scene.load(str(tmp_path / "pts_only.c3d")).images
    ok, res = c3d(f'open "{tmp_path / "pts_only.c3d"}"; export "{tmp_path / "pp"}" mixxer')
    assert ok and os.path.isfile(tmp_path / "pp__photo.png"), res


def test_a_3dgs_ply_without_all_its_colours_says_so(tmp_path):
    names = ["x", "y", "z", "red", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    head = "ply\nformat binary_little_endian 1.0\nelement vertex 2\n" + "".join(
        f"property float {n}\n" for n in names) + "end_header\n"
    path = tmp_path / "red_only.ply"
    path.write_bytes(head.encode() + np.zeros((2, len(names)), "<f4").tobytes())
    with pytest.raises(C3DError) as e:
        load_file(str(path))
    assert str(e.value) == ("red_only.ply: a colour is missing (needs f_dc_0..2, or red, green and blue). "
                            "export it again")


def test_temp_folders_go_on_the_data_drive(_isolated_data, monkeypatch):
    """Blender/Draco temp folders and a .c3d being packed used the system temp folder (a killed or big job filled the
    system disk); they go in the data folder's scratch/ now, and a Blender child's TMPDIR is inside its own."""
    from chimera3d import config
    from chimera3d.io import gltf as GL
    assert config.temp_parent() == config.scratch_dir() and config.temp_parent().startswith(str(_isolated_data))
    seen = {}

    def fake_run(cmd, capture_output, timeout, env):
        seen["tmp"], seen["env"] = os.path.dirname(cmd[cmd.index("--python") + 1]), env
        raise OSError("no blender here")
    monkeypatch.setattr(GL.subprocess, "run", fake_run)
    ok, why = GL.run_blender("a.glb", "b.glb", "plain", "/nonexistent/blender")
    assert not ok and seen["tmp"].startswith(config.scratch_dir())
    assert seen["env"]["TMPDIR"].startswith(seen["tmp"]) and not os.path.exists(seen["tmp"])
    monkeypatch.setenv("CHIMERA3D_DATA", "/Volumes/No Such Drive C3D/data")
    assert config.temp_parent() is None                    # (the system temp folder when the data folder is away)


def test_big_textures_are_read_reduced_for_baking(tmp_path):
    """A 6000 px texture on one triangle cost 700 MB in a Mixxer export (4 full copies); a texture baked into vertex
    colours is box-reduced while it is read (at most 4096 px), and the Mixxer photo too (at most 2048 px)."""
    from PIL import Image
    import io as _io
    from chimera3d.io import png_picture
    im = Image.new("RGB", (5000, 300), (10, 200, 30))
    buf = _io.BytesIO()
    im.save(buf, format="PNG")
    arr = cv.decode_image(buf.getvalue(), max_side=4096)
    assert arr.shape == (150, 2500, 4) and tuple(arr[0, 0]) == (10, 200, 30, 255)
    assert cv.decode_image(buf.getvalue()).shape == (300, 5000, 4)
    png, scaled = png_picture(buf.getvalue(), "image/png", max_side=2048)
    assert scaled and Image.open(_io.BytesIO(png)).size == (2048, 123)


def _skinned_glb(tmp_path, animations=2):
    """A one-triangle skinned mesh on a 3-bone skin with some (empty-channel) animations."""
    g = GB()
    pos = g.arr(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), 5126, "VEC3")
    joints = g.arr(np.zeros((3, 4), np.uint8), 5121, "VEC4")
    w = np.zeros((3, 4), np.float32)
    w[:, 0] = 1
    weights = g.arr(w, 5126, "VEC4")
    ib = g.arr(np.tile(np.eye(4, dtype=np.float32).reshape(1, 16), (3, 1)), 5126, "MAT4")
    mi = g.mesh([{"attributes": {"POSITION": pos, "JOINTS_0": joints, "WEIGHTS_0": weights}}])
    j0 = g.node(name="hips", translation=[0, 0, 0])
    j1 = g.node(name="spine", translation=[0, 1, 0])
    j2 = g.node(name="head", translation=[0, 2, 0])
    g.node(name="body", mesh=mi, skin=0)
    g.doc["skins"] = [{"joints": [j0, j1, j2], "inverseBindMatrices": ib}]
    t = g.arr(np.array([0.0, 1.0], np.float32), 5126, "SCALAR")
    r = g.arr(np.array([[0, 0, 0, 1], [0, 0, 0, 1]], np.float32), 5126, "VEC4")
    g.doc["animations"] = [{"name": f"clip{i}", "samplers": [{"input": t, "output": r}],
                            "channels": [{"sampler": 0, "target": {"node": j1, "path": "rotation"}}]}
                           for i in range(animations)]
    path = tmp_path / "rigged.glb"
    path.write_bytes(g.glb())
    return path


def test_a_rigged_file_keeps_its_skeleton(tmp_path):
    # the skeleton and animations are kept (rig.py): the mesh keeps its bone influences, the scene the skeleton, and
    # info, the agent's scene summary and the import note say so
    sc = load_file(str(_skinned_glb(tmp_path)))
    o = only(sc, "mesh")
    assert o.meta["rig"] == {"key": "rigged", "skin": 0, "inst": 0, "bones": 3, "animations": 2, "lost": 0}
    assert sc.rig_of(o) is o.meta["rig"] and set(sc.rigs) == {"rigged"}
    assert o.data.joints.shape == (3, 4) and o.data.joints.dtype == np.uint16 and (o.data.joints == 0).all()
    assert o.data.weights.dtype == np.float32 and np.allclose(o.data.weights, [[1, 0, 0, 0]] * 3)
    notes = sc.meta.get("io_notes") or []
    assert any(n.startswith("rigged: its skeleton (3 bones) and 2 animations are kept") for n in notes), notes
    assert sc.describe_object(o).endswith(" rigged (3 bones, 2 animations)")
    one = load_file(str(_skinned_glb(tmp_path, animations=0)))
    assert any("its skeleton (3 bones) is kept" in n for n in one.meta.get("io_notes") or [])
    assert one.describe_object(only(one, "mesh")).endswith(" rigged (3 bones)")


def test_hand_edited_rig_counts_never_stop_info(c3d):
    # a scene edited by hand can hold anything in meta['rig']: info still says the skeleton was not kept (without a
    # number), never an internal error
    assert c3d("add cube")[0]
    for bad in ("many", [3], float("inf"), float("nan"), -2, True, 2.5, 10 ** 30, None, {"x": 1}):
        sc = c3d.load()
        sc.objects["cube"].meta["rig"] = {"bones": bad, "animations": bad}
        sc.save(c3d.scene_path)
        ok, res = c3d("info cube")
        assert ok and "(static: its skeleton was not kept on import)" in res[-1]["message"], (bad, res[-1])
    o = c3d.load().objects["cube"]
    o.meta["rig"] = {"bones": 4.0, "animations": 1}
    assert o.rig_counts() == (4, 1)
    o.meta["rig"] = "a rig"
    assert o.rig_counts() is None


def test_a_hand_edited_rig_reads_as_damaged_never_as_an_error(tmp_path, c3d):
    # A6: an accessor type that is a list, a clip, bone or skin name that is not text (rig.json inside the .c3d), or
    # animations 'x' in meta['rig']: info and export failed with internal errors. The rig reads as one that cannot be
    # read back: written static with that note
    import json
    src = rigkit.rigged_glb(tmp_path / "r.glb")
    edits = {"accessor type": lambda d: d["accessors"][0].__setitem__("type", []),
             "clip name": lambda d: d["animations"][0].__setitem__("name", {}),
             "bone name": lambda d: d["nodes"][1].__setitem__("name", [1]),
             "skin name": lambda d: d["skins"][0].__setitem__("name", 7)}
    for what, edit in edits.items():
        c3d("new")
        assert c3d(f"import {src} character")[0]
        sc = c3d.load()
        key = sc.objects["character"].meta["rig"]["key"]
        doc = json.loads(sc.rigs[key][0])
        edit(doc)
        sc.rigs[key] = (json.dumps(doc).encode(), sc.rigs[key][1])
        sc.save(c3d.scene_path)
        ok, res = c3d("info character")
        assert ok, (what, res[-1]["message"])
        ok, res = c3d(f"export {tmp_path / 'o.glb'}")
        assert ok and "its skeleton could not be read back from the scene: written as a static mesh" in \
            res[-1]["message"], (what, res[-1]["message"])
    c3d("new")
    assert c3d(f"import {src} character")[0]
    for bad in ("x", float("nan"), [1]):
        sc = c3d.load()
        sc.objects["character"].meta["rig"]["animations"] = bad
        sc.save(c3d.scene_path)
        for line in ("info character", f"export {tmp_path / 'p.glb'}", f"export {tmp_path / 'p.obj'}"):
            ok, res = c3d(line)
            assert ok and "internal" not in res[-1]["message"], (bad, line, res[-1]["message"])
        ok, res = c3d("unrig character")                # (its answer counts what is a count: 3 bones, no animations)
        assert ok and res[-1]["message"] == "unrig character: a static mesh now (its skeleton of 3 bones dropped)", \
            (bad, res[-1]["message"])
        assert c3d("undo")[0]
    sc = c3d.load()                                     # (a key that is no text: importing that scene elsewhere)
    sc.objects["character"].meta["rig"].update(key=[1], animations=2)
    sc.save(str(tmp_path / "hand.c3d"))
    ok, res = c3d(f"new; import {tmp_path / 'hand.c3d'}; info character")
    assert ok and "(static: its skeleton of 3 bones and 2 animations were lost)" in res[-1]["message"], \
        res[-1]["message"]


def test_what_a_rigged_file_loses_is_counted_as_the_reader_keeps_it():
    # bones: the skin a mesh uses (a leftover bigger skin is not it); animations: the ones that move its skeleton or
    # anything Chimera3D does not keep; lost: those that move something it does not keep (it keeps the skeleton of
    # the skins a mesh uses, and camera moves), as the import note, info and the Studio's question all say
    from chimera3d.io.gltf import lost_animations, rig_summary
    yfov = {"path": "pointer", "extensions": {"KHR_animation_pointer": {"pointer": "/cameras/0/perspective/yfov"}}}
    doc = {"nodes": [{"name": "hips", "children": [3]}, {"name": "body", "mesh": 0, "skin": 0},
                     {"name": "cam", "camera": 0}, {"name": "spine"}],
           "cameras": [{"type": "perspective"}], "skins": [{"joints": [0, 3]}, {"joints": list(range(30))}],
           "animations": [{"channels": [{"target": {"node": 0, "path": "rotation"}}]},       # a joint: kept
                          {"channels": [{"target": {"node": 2, "path": "translation"}}]},    # a camera move: kept
                          {"channels": [{"target": yfov}]},                                 # a camera's lens: kept
                          {"channels": [{"target": {"node": 1, "path": "weights"}}]}]}       # morph weights: lost
    assert lost_animations(doc) == 2                                         # (no skeleton kept: joints lost too)
    assert lost_animations(doc, {0, 3}) == 1
    assert rig_summary(doc) == {"bones": 2, "animations": 2, "lost": 1}
    del doc["nodes"][1]["skin"]
    assert rig_summary(doc)["bones"] == 30                                   # (no mesh uses one: any skin)
    assert rig_summary({"skins": []}) is None and rig_summary([]) is None and lost_animations({"animations": 1}) == 0
    odd = {"skins": [{"joints": "x"}, 5], "nodes": [{"mesh": 0, "skin": [1]}, 7],
           "animations": [{"channels": [5, {"target": {"node": [1]}}]}, {"channels": "x"}, 3]}
    assert rig_summary(odd) == {"bones": 0, "animations": 1, "lost": 1}
    assert rig_summary(odd, names=True)["names"] == (frozenset(), None)
    # only what the reader imports (the scene it reads) is counted, and only a camera's first take is kept
    two = {"scene": 0, "scenes": [{"nodes": [0, 1]}, {"nodes": [2, 3]}], "cameras": [{"type": "perspective"}],
           "nodes": [{"name": "hips"}, {"name": "body", "mesh": 0, "skin": 0}, {"name": "big", "mesh": 0, "skin": 1},
                     {"name": "cam", "camera": 0}],
           "skins": [{"joints": [0]}, {"joints": list(range(40))}],
           "animations": [{"channels": [{"target": {"node": 3, "path": "translation"}}]}]}   # (a camera not imported)
    assert rig_summary(two) == {"bones": 1, "animations": 1, "lost": 1}
    takes = {"nodes": [{"name": "cam", "camera": 0}], "cameras": [{"type": "perspective"}], "skins": [{"joints": [0]}],
             "animations": [{"channels": [{"target": {"node": 0, "path": "translation"}}]},
                            {"channels": [{"target": {"node": 0, "path": "translation"}}]}]}
    assert lost_animations(takes) == 1
    # names: the bones of the skins a mesh uses and the animations counted (None when one has none)
    named = {"nodes": [{"name": "mixamorig:Hips"}, {"name": "body", "mesh": 0, "skin": 0}],
             "skins": [{"joints": [0]}],
             "animations": [{"name": "Walk", "channels": [{"target": {"node": 0, "path": "rotation"}}]},
                            {"channels": [{"target": {"node": 0, "path": "scale"}}]}]}
    assert rig_summary(named, names=True)["names"] == (frozenset({"mixamorig:Hips"}), None)
    named["animations"][1]["name"] = "Run"
    assert rig_summary(named, names=True) == {"bones": 1, "animations": 2,
                                              "names": (frozenset({"mixamorig:Hips"}), frozenset({"Walk", "Run"}))}


def test_export_writes_a_kept_skeleton(tmp_path, c3d):
    path = _skinned_glb(tmp_path)
    ok, res = c3d(f"import {path} body")
    assert ok and "skeleton (3 bones)" in res[-1]["message"]
    ok, res = c3d(f"save keep.c3d; export {tmp_path / 'part.c3d'} --obj body; info")   # (it travels with scenes)
    assert ok and "body" in res[-1]["message"] and "rigged (3 bones, 2 animations)" in res[-1]["message"]
    for p in (res[0]["data"]["path"], tmp_path / "part.c3d"):
        sc = Scene.load(str(p))
        assert sc.rig_of(sc.objects["body"]) is not None and list(sc.rigs) == ["rigged"], p
    ok, res = c3d(f"export {tmp_path / 'out.glb'}")
    assert ok and "skeleton 3 bones, 2 animations" in res[-1]["message"] and "static" not in res[-1]["message"]
    doc, _ = rigkit.read(tmp_path / "out.glb")
    assert len(doc["skins"]) == 1 and [a["name"] for a in doc["animations"]] == ["clip0", "clip1"]
    ok, res = c3d("add cube box; export box")            # an ordinary mesh: no such words
    assert ok and "skeleton" not in res[-1]["message"]




# --------------------------------------------------------------------------
# kept skeletons (chimera3d/rig.py): reading, keeping, writing back
# --------------------------------------------------------------------------

def _rest_err(sc, back):
    """The largest distance between each object of sc and the object read back from a file under the name it was
    written with (the one it had in its file, else its own: convert.export_names)."""
    return max(float(np.abs(back.objects[o.meta.get("name_in_file") or o.name].data.positions -
                            sc.world_positions64(o)).max())
               for o in sc.objects.values() if o.kind == "mesh")


def _clip_err(src, out, sc, lead):
    """The largest distance, over every clip at a few times, between the written file's skinned mesh and the
    source's moved by the skeleton root's transform R (the object's place in the scene)."""
    from chimera3d import rig as RG
    doc, rd = rigkit.read(src)
    doc2, rd2 = rigkit.read(out)
    r = RG.C2G4 @ sc.world_matrix(lead) @ RG.G2C4
    worst = 0.0
    for a in range(len(doc.get("animations", []))):
        for t in (0.0, 0.25, 0.5, 0.8):
            s1 = rigkit.skinned(doc, rd, rigkit.mesh_nodes(doc)[0], rigkit.pose(doc, rd, a, t))
            s2 = rigkit.skinned(doc2, rd2, rigkit.mesh_nodes(doc2)[0], rigkit.pose(doc2, rd2, a, t))
            worst = max(worst, float(np.abs(s1 @ r[:3, :3].T + r[:3, 3] - s2).max()))
    return worst


def test_the_reader_keeps_each_vertex_bones_as_the_file_gives_them(tmp_path):
    # u16 joints and normalized u8 weights (KHR_mesh_quantization) are read as indices and weights summing to 1
    p = rigkit.rigged_glb(tmp_path / "q.glb", joints_u16=True, weights_u8=True)
    sc = load_file(str(p), name="character")
    m = sc.objects["character"].data
    assert m.joints.dtype == np.uint16 and m.weights.dtype == np.float32
    assert np.allclose(m.weights.sum(axis=1), 1.0, atol=1e-6) and int(m.joints.max()) <= 2
    doc, rd = rigkit.read(p)
    assert np.abs(m.positions - rigkit.to_c3d(rigkit.skinned(doc, rd, 4, rigkit.pose(doc, rd)))).max() < 1e-5
    # a vertex with no weight at all leans on its first joint
    g = GB()
    pos = g.arr(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), 5126, "VEC3")
    joints = g.arr(np.array([[2, 1, 0, 0]] * 3, np.uint8), 5121, "VEC4")
    weights = g.arr(np.zeros((3, 4), np.float32), 5126, "VEC4")
    ib = g.arr(np.tile(np.eye(4, dtype=np.float32).reshape(1, 16), (3, 1)), 5126, "MAT4")
    mi = g.mesh([{"attributes": {"POSITION": pos, "JOINTS_0": joints, "WEIGHTS_0": weights}}])
    j = [g.node(name=f"b{k}") for k in range(3)]
    g.node(name="body", mesh=mi, skin=0)
    g.doc["skins"] = [{"joints": j, "inverseBindMatrices": ib}]
    (tmp_path / "z.glb").write_bytes(g.glb())
    m = only(load_file(str(tmp_path / "z.glb")), "mesh").data
    assert (m.joints[:, 0] == 2).all() and np.allclose(m.weights, [[1, 0, 0, 0]] * 3)


def test_the_kept_skeleton_is_the_files_own(tmp_path):
    # names verbatim ('mixamorig:Hips'), a socket under a joint kept, the node that held the skinned mesh and a prop
    # beside the skeleton left out, a time accessor two channels share stored once, a morph-weights channel left
    # out and counted as lost
    from chimera3d import rig as RG
    g = GB()
    pos = g.arr(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), 5126, "VEC3")
    jt = g.arr(np.array([[0, 1, 0, 0]] * 3, np.uint8), 5121, "VEC4")
    wt = g.arr(np.array([[0.5, 0.5, 0, 0]] * 3, np.float32), 5126, "VEC4")
    ib = g.arr(np.tile(np.eye(4, dtype=np.float32).reshape(1, 16), (2, 1)), 5126, "MAT4")
    mi = g.mesh([{"attributes": {"POSITION": pos, "JOINTS_0": jt, "WEIGHTS_0": wt}}])
    pi = g.mesh([{"attributes": {"POSITION": pos}}], name="prop")
    g.doc["nodes"] = [{"name": "RootNode", "children": [1, 4, 5]}, {"name": "mixamorig:Hips", "children": [2]},
                      {"name": "mixamorig:Spine", "children": [3], "translation": [0, 1, 0]},
                      {"name": "socket_hand"}, {"name": "Body", "mesh": mi, "skin": 0},
                      {"name": "crate", "mesh": pi, "translation": [3, 0, 0]}]
    g.doc["scenes"][0]["nodes"] = [0]
    g.doc["skins"] = [{"joints": [1, 2], "inverseBindMatrices": ib}]
    t = g.arr(np.array([0.0, 1.0], np.float32), 5126, "SCALAR")
    r = g.arr(np.array([[0, 0, 0, 1], [0, 0, 0, 1]], np.float32), 5126, "VEC4")
    tr = g.arr(np.array([[0, 0, 0], [0, 0.1, 0]], np.float32), 5126, "VEC3")
    w = g.arr(np.array([0.0, 1.0], np.float32), 5126, "SCALAR")
    g.doc["animations"] = [{"name": "Walk", "samplers": [{"input": t, "output": r}, {"input": t, "output": tr},
                                                         {"input": t, "output": w}],
                            "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}},
                                         {"sampler": 1, "target": {"node": 1, "path": "translation"}},
                                         {"sampler": 2, "target": {"node": 4, "path": "weights"}}]}]
    (tmp_path / "m.glb").write_bytes(g.glb())
    sc = load_file(str(tmp_path / "m.glb"))
    body = sc.objects["Body"]
    rg = RG.rig_in(sc, body)
    assert [n.get("name") for n in rg.nodes] == ["RootNode", "mixamorig:Hips", "mixamorig:Spine", "socket_hand"]
    assert rg.roots == [0] and rg.skins[0]["joints"] == [1, 2] and len(rg.animations) == 1
    assert [c["target"]["path"] for c in rg.animations[0]["channels"]] == ["rotation", "translation"]
    assert sum(1 for a in rg.accessors if a["type"] == "SCALAR") == 1             # (the shared times, once)
    assert body.meta["rig"]["lost"] == 1 and sc.rig_of(sc.objects["crate"]) is None
    assert any("1 animation moves morph targets" in n for n in sc.meta["io_notes"]), sc.meta["io_notes"]


def test_skins_of_one_skeleton_are_one_rig_and_two_skeletons_two(tmp_path):
    from chimera3d import rig as RG
    g = GB()
    pos = g.arr(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), 5126, "VEC3")
    jt = g.arr(np.zeros((3, 4), np.uint8), 5121, "VEC4")
    wt = g.arr(np.array([[1, 0, 0, 0]] * 3, np.float32), 5126, "VEC4")
    ib = g.arr(np.eye(4, dtype=np.float32).reshape(1, 16), 5126, "MAT4")
    mi = g.mesh([{"attributes": {"POSITION": pos, "JOINTS_0": jt, "WEIGHTS_0": wt}}])
    g.doc["nodes"] = [{"name": "Armature", "children": [1]}, {"name": "hips"},
                      {"name": "body", "mesh": mi, "skin": 0}, {"name": "hat", "mesh": mi, "skin": 1},
                      {"name": "other"}, {"name": "rock", "mesh": mi, "skin": 2}]
    g.doc["scenes"][0]["nodes"] = [0, 2, 3, 4, 5]
    g.doc["skins"] = [{"joints": [1], "inverseBindMatrices": ib}, {"joints": [1], "inverseBindMatrices": ib},
                      {"joints": [4], "inverseBindMatrices": ib}]
    (tmp_path / "two.glb").write_bytes(g.glb())
    sc = load_file(str(tmp_path / "two.glb"))
    r = {n: sc.objects[n].meta["rig"] for n in ("body", "hat", "rock")}
    assert r["body"]["key"] == r["hat"]["key"] != r["rock"]["key"] and len(sc.rigs) == 2
    assert (r["body"]["skin"], r["hat"]["skin"], r["rock"]["skin"]) == (0, 1, 0)
    assert len(RG.rig_in(sc, sc.objects["body"]).skins) == 2


def test_importing_a_rigged_file_twice_gives_two_characters(tmp_path, c3d):
    p = rigkit.rigged_glb(tmp_path / "ranger.glb")
    other = rigkit.rigged_glb(tmp_path / "x" / "ranger.glb", clips=1)          # (same name, other bytes)
    assert c3d(f"import {p} a; import {p} b; import {other} c")[0]
    sc = c3d.load()
    a, b, c = (sc.objects[n].meta["rig"] for n in "abc")
    assert a["key"] == b["key"] == "ranger" and (a["inst"], b["inst"]) == (0, 1)
    assert c["key"] == "ranger2" and c["inst"] == 0 and set(sc.rigs) == {"ranger", "ranger2"}
    assert sc.rigs["ranger"] != sc.rigs["ranger2"]


def test_describe_says_what_happened_to_a_skeleton(tmp_path):
    sc = load_file(str(rigkit.rigged_glb(tmp_path / "r.glb")), name="character")
    o = sc.objects["character"]
    assert sc.describe_object(o).endswith(" rigged (3 bones, 2 animations)")
    o.visible = False                                   # (one word in brackets: nothing reads as 'hidden skeleton')
    assert sc.describe_object(o).endswith(" hidden rigged (3 bones, 2 animations)")
    o.visible = True
    from chimera3d import rig as RG
    RG.make_static(o, "unrig")
    assert sc.describe_object(o).endswith(" (static: unrig dropped its skeleton of 3 bones and 2 animations)")
    o.meta["rig"] = {"key": "gone", "bones": 3, "animations": 2}             # (a key the scene no longer holds)
    assert sc.describe_object(o).endswith(" (static: its skeleton of 3 bones and 2 animations were lost)")


def test_nan_vertices_of_a_rigged_mesh_go_with_their_bones():
    from chimera3d.io import convert
    m = Mesh(positions=[[0, 0, 0], [np.nan, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 2, 3]],
             joints=[[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0], [3, 0, 0, 0]], weights=[[1, 0, 0, 0]] * 4)
    o = Obj(name="o", kind="mesh", data=m)
    assert convert.drop_nonfinite(o) == 1
    assert o.data.joints[:, 0].tolist() == [0, 2, 3] and o.data.weights.shape == (3, 4)


@pytest.mark.parametrize("variant", [{}, {"bent": True}, {"top": "flat"}, {"step": True}])
def test_rig_short_round_trip_keeps_skeleton_clips_and_size(tmp_path, c3d, variant):
    # rig-short: fit and ground a rigged character, export it: one skin, its own joints, the clips as they were, the
    # mesh at the scene root with no transform, the size on the skeleton's root; read back, it stands where the scene
    # shows it, and every clip plays the source's moves under that root
    src = rigkit.rigged_glb(tmp_path / "ranger.glb", **variant)
    out = tmp_path / "ranger_short.glb"
    ok, res = c3d(f"import {src} character; fit character 1.6; ground character; export {out} --obj character")
    assert ok and "skeleton 3 bones, 2 animations" in res[-1]["message"], res[-1]["message"]
    sc = c3d.load()
    doc, rd = rigkit.read(out)
    sdoc, _ = rigkit.read(src)
    assert len(doc["skins"]) == 1 and [a["name"] for a in doc["animations"]] == ["walk", "idle"]
    assert [doc["nodes"][j]["name"] for j in doc["skins"][0]["joints"]] == ["hips", "spine", "head"]
    mesh = rigkit.mesh_nodes(doc)[0]
    assert not {"translation", "rotation", "scale", "matrix"} & set(doc["nodes"][mesh]) and \
        mesh in doc["scenes"][0]["nodes"]
    ib = rd.accessor(doc["skins"][0]["inverseBindMatrices"])
    sib = rigkit.read(src)[1].accessor(sdoc["skins"][0]["inverseBindMatrices"])
    assert np.array_equal(ib, sib)
    back = load_file(str(out))
    assert _rest_err(sc, back) < 1e-5
    lo, hi = back.bounds()
    assert abs(hi[2] - lo[2] - 1.6) < 1e-5 and abs(lo[2]) < 1e-5
    assert _clip_err(src, out, sc, sc.objects["character"]) < 1e-5
    if variant.get("top") == "flat":                    # (several roots: the size goes on a root node it adds)
        assert doc["nodes"][doc["scenes"][0]["nodes"][0]]["name"] == "body_rig"
    else:                                               # (its own root takes it: no extra node)
        assert len(doc["nodes"]) == len(sdoc["nodes"])


def test_an_added_root_is_used_again_on_the_next_export(tmp_path, c3d):
    # the hips are the scene root and are animated: the export adds a root node; read back and exported again (moved),
    # that node takes the new transform: never a second one
    src = rigkit.rigged_glb(tmp_path / "hips.glb", top="hips")
    one, two = tmp_path / "one.glb", tmp_path / "two.glb"
    assert c3d(f"import {src} character; scale character 2; export {one} --obj character")[0]
    doc, _ = rigkit.read(one)
    assert [doc["nodes"][i]["name"] for i in doc["scenes"][0]["nodes"]] == ["body_rig", "body"]
    assert c3d(f"new; import {one} character; move character 1,0,0; export {two} --obj character")[0]
    doc2, _ = rigkit.read(two)
    assert sum(1 for n in doc2["nodes"] if n.get("name", "").endswith("_rig")) == 1
    assert _rest_err(c3d.load(), load_file(str(two))) < 1e-5


def test_turned_moved_and_mirrored_rigs_are_written_where_they_stand(tmp_path, c3d):
    src = rigkit.rigged_glb(tmp_path / "r.glb", bent=True)
    out = tmp_path / "o.glb"
    assert c3d(f"import {src} character; rotate character z 30; move character 1,0,0; scale character -1,1,1; "
               f"export {out}")[0]
    sc = c3d.load()
    back = load_file(str(out))
    assert _rest_err(sc, back) < 1e-5
    o, b = sc.objects["character"], back.objects["body"]       # (written under its file's name: body)
    p = sc.world_positions64(o)
    f = o.data.faces[:, [0, 2, 1]]                      # (mirrored: the scene's own winding is turned)
    n1 = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    q = b.data.positions.astype(np.float64)
    n2 = np.cross(q[b.data.faces[:, 1]] - q[b.data.faces[:, 0]], q[b.data.faces[:, 2]] - q[b.data.faces[:, 0]])
    assert ((n1 * n2).sum(axis=1) > 0).all()             # (faces point out, as in the scene)
    assert _clip_err(src, out, sc, o) < 1e-5


def test_parts_of_one_skeleton_share_it_on_export(tmp_path, c3d):
    src = rigkit.rigged_glb(tmp_path / "hat.glb", hat=True)
    out = tmp_path / "o.glb"
    assert c3d(f"import {src} character; fit all 1.6; move character_hat 0,0,0.1; export {out}")[0]
    doc, _ = rigkit.read(out)
    assert len(doc["skins"]) == 1 and [doc["nodes"][i]["skin"] for i in rigkit.mesh_nodes(doc)] == [0, 0]
    assert sum(1 for n in doc["nodes"] if n.get("name") == "hips") == 1
    assert _rest_err(c3d.load(), load_file(str(out))) < 1e-5


def test_formats_and_targets_without_skeletons_say_so(tmp_path, c3d, monkeypatch):
    src = rigkit.rigged_glb(tmp_path / "r.glb")
    assert c3d(f"import {src} character")[0]
    ok, res = c3d(f"export {tmp_path / 'x.ply'}")
    msg = res[-1]["message"]
    assert ok and "character's skeleton (3 bones) and 2 animations are not in a .ply" in msg, msg
    assert "export character.glb keeps them" in msg
    ok, res = c3d(f"export {tmp_path / 'y'} --format obj")
    assert ok and "not in a .obj" in res[-1]["message"]
    ok, res = c3d("export character mixxer")
    msg = res[-1]["message"]
    assert ok and "Mixxer takes a still mesh: character goes in without its skeleton and 2 animations" in msg, msg
    ok, res = c3d(f"export {tmp_path / 'auto'}")           # (plain matte: a PLY would be smaller, but holds no rig)
    assert ok and res[-1]["data"]["format"] == "glb" and "skeleton 3 bones" in res[-1]["message"]
    from chimera3d import config
    monkeypatch.setattr(config, "blender_path", lambda: "/nowhere/blender")
    ok, res = c3d(f"export {tmp_path / 'd'} --draco")
    assert ok and "no Draco (Blender would re-sample its animations)" in res[-1]["message"], res[-1]["message"]
    # A7/E12: an automatic export of it offered '; add --draco to try a smaller Draco GLB', a line that only says no
    ok, res = c3d(f"export {tmp_path / 'e'}")
    assert ok and "--draco" not in res[-1]["message"] and "Draco" not in res[-1]["message"], res[-1]["message"]
    assert {"format": "glb+draco", "bytes": None, "skipped": "rig"} in res[-1]["data"]["candidates"]
    ok, res = c3d(f"unrig character; export {tmp_path / 'f'}")          # (a static mesh: Draco could help)
    assert ok and "; add --draco to try a smaller Draco GLB" in res[-1]["message"], res[-1]["message"]


def test_a_skewed_rig_is_written_static_with_a_note(tmp_path, c3d):
    # (a scene edited by hand: no command made the skew, so none is blamed for it; the export says so, and how to keep
    # the skeleton: a skew made by a command is caught by that command, test_transform)
    src = rigkit.rigged_glb(tmp_path / "r.glb")
    assert c3d(f"import {src} character")[0]
    sc = c3d.load()
    sc.add(Obj(name="holder", kind="empty", rotation=(0.0, 0.0, 45.0), scale=(1.0, 3.0, 1.0)))
    sc.objects["character"].parent = "holder"           # (a turned, stretched parent: a shear no TRS holds)
    sc.objects["character"].rotation = (0.0, 0.0, 30.0)
    sc.save(c3d.scene_path)
    ok, res = c3d("add cube box --at 3,0,0")             # (an unrelated command leaves it as it is)
    sc = c3d.load()
    assert ok and "skew" not in res[-1]["message"] and sc.rig_of(sc.objects["character"]) is not None
    ok, res = c3d(f"export {tmp_path / 'o.glb'} --obj character")
    msg = res[-1]["message"]
    assert ok and "character is skewed (an uneven scale after a turn, its own or a parent's)" in msg, msg
    assert "written as a static mesh (undo that scale to keep the skeleton: fit cannot take a skew out)" in msg
    doc, _ = rigkit.read(tmp_path / "o.glb")
    assert not doc.get("skins")
    back = load_file(str(tmp_path / "o.glb")).objects["body"].data.positions     # (its file's name)
    assert np.abs(back - sc.world_positions64(sc.objects["character"])).max() < 1e-5


def test_a_skin_part_without_bones_comes_in_static_with_a_note(tmp_path):
    # a skinned mesh with a part that has no JOINTS_0/WEIGHTS_0: the whole mesh is static, in its rest pose, and the
    # import says why (its skeleton is not kept, so nothing claims it)
    def bare_part(doc, add):
        prim = doc["meshes"][0]["primitives"][0]
        doc["meshes"][0]["primitives"].append({"attributes": {"POSITION": prim["attributes"]["POSITION"]},
                                               "indices": prim["indices"]})
    src = rigkit.rewrite(rigkit.rigged_glb(tmp_path / "r.glb"), tmp_path / "part.glb", bare_part)
    sc = load_file(str(src), name="character")
    o = sc.objects["character"]
    assert sc.rig_of(o) is None and o.data.joints is None and not sc.rigs
    assert o.meta["rig"] == {"bones": 3, "animations": 2}
    assert "rigged, but its skin misses JOINTS_0/WEIGHTS_0 on some parts: a static mesh in its rest pose (its " \
           "skeleton (3 bones) and 2 animations are not kept)" in sc.meta["io_notes"], sc.meta["io_notes"]
    assert sc.describe_object(o).endswith("(static: its skeleton of 3 bones and 2 animations were not kept on import)")


def test_a_skeletons_uneven_scale_keeps_its_normals_through_a_round_trip(tmp_path, c3d):
    # A5: one rule for skinned normals, the blend of the joints' normal matrices (inverse transposes: the Khronos glTF
    # Sample Viewer, and Blender, which shades the skeleton root's scale as an object's): the reader applied the joint
    # matrices to normals as they are, so a character resized unevenly (the root holds that scale) read its own export
    # back up to 35 degrees off. (three.js applies them as they are: there such a file stays off; ARCHITECTURE.md)
    from chimera3d.scene import normal_matrix

    def angle(a, b):
        u = lambda x: np.asarray(x, float) / np.linalg.norm(x, axis=1, keepdims=True)    # noqa: E731
        return float(np.degrees(np.arccos(np.clip((u(a) * u(b)).sum(axis=1), -1, 1))).max())

    src = rigkit.rigged_glb(tmp_path / "r.glb", bent=True)
    for script in ("scale character 2,1,1", "size character 0.6,0.4,1.8", "rotate character z 30"):
        out = tmp_path / "o.glb"
        ok, res = c3d(f"new; import {src} character; normals character smooth; {script}; export {out}")
        assert ok, res[-1]["message"]
        sc = c3d.load()
        o = sc.objects["character"]
        want = np.asarray(o.data.normals, float) @ normal_matrix(sc.world_matrix(o)).T
        assert sc.rig_of(o) is not None and angle(load_file(str(out)).objects["body"].data.normals, want) < 0.05
        doc, rd = rigkit.read(out)                          # (the file itself, skinned as the Sample Viewer does)
        nd = doc["nodes"][rigkit.mesh_nodes(doc)[0]]
        skin = doc["skins"][nd["skin"]]
        world = rigkit.pose(doc, rd)
        m = np.stack([world[j] for j in skin["joints"]]) @ np.asarray(
            rd.accessor(skin["inverseBindMatrices"]), float).reshape(-1, 4, 4).transpose(0, 2, 1)
        prim = doc["meshes"][nd["mesh"]]["primitives"][0]
        jj = rd.accessor(prim["attributes"]["JOINTS_0"], normalize=False).astype(np.int64)
        ww = np.asarray(rd.accessor(prim["attributes"]["WEIGHTS_0"]), float)
        nm = np.linalg.inv(m[:, :3, :3]).transpose(0, 2, 1)
        shown = np.einsum("nij,nj->ni", np.einsum("nk,nkij->nij", ww, nm[jj]),
                          np.asarray(rd.accessor(prim["attributes"]["NORMAL"]), float))
        assert angle(rigkit.to_c3d(shown), want) < 0.05, script


def test_exports_and_saves_say_when_a_files_skeleton_is_not_in_them(tmp_path, c3d):
    # A3: a mesh whose file had a skeleton the import could not keep was exported without a word (795de6a's note
    # went with its 'Chimera3D does not keep rigs'); save x.obj wrote a kept rig's mesh without its skeleton, silently
    def bare_part(doc, add):
        prim = doc["meshes"][0]["primitives"][0]
        doc["meshes"][0]["primitives"].append({"attributes": {"POSITION": prim["attributes"]["POSITION"]},
                                               "indices": prim["indices"]})
    src = rigkit.rewrite(rigkit.rigged_glb(tmp_path / "r.glb"), tmp_path / "part.glb", bare_part)
    ok, res = c3d(f"import {src} character; fit character 1.6 height; export {tmp_path / 'short.glb'}")
    assert ok and res[-1]["message"].endswith(
        "\nnote: character is static: its skeleton of 3 bones and 2 animations were not kept on import"), \
        res[-1]["message"]
    ok, res = c3d(f"save {tmp_path / 'a.ply'}")
    assert ok and "note: character is static: its skeleton of 3 bones and 2 animations were not kept on import" in \
        res[-1]["message"] and res[-1]["data"]["notes"], res[-1]["message"]
    ok, res = c3d(f"import {src} b; import {src} c; export {tmp_path / 'three.glb'}")      # (two named, then a count)
    assert ok and res[-1]["message"].endswith("b is static: its skeleton of 3 bones and 2 animations were not kept on "
                                              "import; 1 more static mesh"), res[-1]["message"]
    c3d("new")
    ok, res = c3d(f"import {rigkit.rigged_glb(tmp_path / 'k.glb')} character; save {tmp_path / 'b.obj'}")
    assert ok and res[-1]["message"].endswith(
        "note: character's skeleton (3 bones) and 2 animations are not in a .obj: only .glb and .gltf hold them "
        "(export b.glb keeps them)"), res[-1]["message"]
    # a file name with a space: the export the note offers is one line that runs as it is written
    ok, res = c3d(f"save '{tmp_path / 'my char.stl'}'")
    assert ok and res[-1]["message"].endswith("(export 'my char.glb' keeps them)"), res[-1]["message"]
    ok, res = c3d(res[-1]["message"].rsplit("(", 1)[1][:-len(" keeps them)")])
    assert ok and "skeleton 3 bones, 2 animations" in res[-1]["message"], res[-1]["message"]
    ok, res = c3d(f"save {tmp_path / 'b.glb'}")
    assert ok and "note" not in res[-1]["message"] and "notes" not in res[-1]["data"]
    ok, res = c3d(f"solidify character 0.5; export {tmp_path / 'c.glb'}")
    assert ok and res[-1]["message"].endswith("note: character is static: solidify dropped its skeleton of 3 bones and "
                                              "2 animations"), res[-1]["message"]
    ok, res = c3d(f"undo; unrig character; export {tmp_path / 'd.glb'}; save {tmp_path / 'd.obj'}")
    assert ok and all("note" not in r["message"] for r in res[-2:]), [r["message"] for r in res[-2:]]


def test_a_skeleton_the_scene_cannot_read_back_is_written_static_with_a_note(tmp_path, c3d):
    src = rigkit.rigged_glb(tmp_path / "r.glb")
    assert c3d(f"import {src} character")[0]
    sc = c3d.load()
    key = sc.objects["character"].meta["rig"]["key"]
    js, bn = sc.rigs[key]
    sc.rigs[key] = (js[:-9], bn)                       # (a damaged rig part: its JSON cut short)
    sc.save(c3d.scene_path)
    out = tmp_path / "o.glb"
    ok, res = c3d(f"export {out} --obj character")
    msg = res[-1]["message"]
    assert ok and "character: its skeleton could not be read back from the scene: written as a static mesh" in msg, msg
    assert "skeleton 3 bones" not in msg
    doc, _ = rigkit.read(out)
    assert not doc.get("skins") and not doc.get("animations")
    assert _rest_err(c3d.load(), load_file(str(out))) < 1e-5


def test_vertices_on_bones_of_no_size_are_written_where_they_stand(tmp_path, c3d):
    # the head bone scaled to 0 at rest: its own vertices sit on one point, which no inverse skinning can undo; they
    # are written where they stand (read back, they are there again) and the export says how many
    src = rigkit.rigged_glb(tmp_path / "r.glb")
    _, rd = rigkit.read(src)

    def flat_head(doc, add):
        head = next(i for i, n in enumerate(doc["nodes"]) if n.get("name") == "head")
        doc["nodes"][head]["scale"] = [0.0, 0.0, 0.0]
        acc = doc["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_0"]
        w = np.asarray(rd.accessor(acc), np.float32).copy()
        top = w[:, 2] > 0.99
        w[top] = (0, 0, 1, 0)                           # (the head alone: a blended bone of no size)
        flat_head.n = int(top.sum())
        doc["accessors"][acc]["bufferView"] = add(w)
        doc["accessors"][acc].pop("byteOffset", None)
    flat = rigkit.rewrite(src, tmp_path / "flat.glb", flat_head)
    out = tmp_path / "o.glb"
    ok, res = c3d(f"import {flat} character; export {out} --obj character")
    msg = res[-1]["message"]
    assert ok and flat_head.n > 0, msg
    assert f"{flat_head.n} vertices of character sit on bones of no size: written where they stand" in msg, msg
    doc, _ = rigkit.read(out)
    assert len(doc["skins"]) == 1
    assert _rest_err(c3d.load(), load_file(str(out))) < 1e-5


def test_what_rides_a_skeleton_and_shape_keys_are_counted_and_said(tmp_path):
    # the reader keeps neither shape keys nor a mesh, camera or light hung on a bone (that comes in still, at rest):
    # rig_summary counts them (the Studio asks before writing over such a file) and the import says so
    from chimera3d.io.gltf import rig_summary
    prop = rigkit.prop_glb(tmp_path / "prop.glb")
    doc, _ = rigkit.read(prop)
    assert rig_summary(doc) == {"bones": 3, "animations": 2, "props": 1, "prop_names": ["sword"]}
    sc = load_file(str(prop), name="character")
    assert "sword hangs on its bones: it comes in on its own, at rest (the skeleton's animations do not move it)" \
        in sc.meta["io_notes"], sc.meta["io_notes"]
    assert sc.rig_of(sc.objects["character_sword"]) is None and sc.rig_of(sc.objects["character_body"]) is not None
    # shape keys no clip moves: counted too (a clip that moves them also counts as lost)
    keys = rigkit.shape_keys_glb(tmp_path / "keys.glb")
    assert rig_summary(rigkit.read(keys)[0]) == {"bones": 3, "animations": 2, "morphs": 1}
    morph = rigkit.rigged_glb(tmp_path / "m.glb", morph=True)
    assert rig_summary(rigkit.read(morph)[0]) == {"bones": 3, "animations": 3, "lost": 2, "morphs": 1}
    # (JSON only) under the 'Armature' root but on no bone, and nothing moves that root: no rider; once a clip moves
    # it, the crate rides along. A camera and a light on a bone ride it too; a skinned mesh never does
    doc = {"nodes": [{"name": "Armature", "children": [1, 3, 4]}, {"name": "hips", "children": [2, 5]},
                     {"name": "cam", "camera": 0}, {"name": "crate", "mesh": 0}, {"name": "body", "mesh": 0, "skin": 0},
                     {"name": "lamp", "extensions": {"KHR_lights_punctual": {"light": 0}}}],
           "scenes": [{"nodes": [0]}], "meshes": [{"primitives": [{"attributes": {}}]}], "skins": [{"joints": [1]}]}
    assert rig_summary(doc)["prop_names"] == ["cam", "lamp"] and rig_summary(doc)["props"] == 2
    doc["animations"] = [{"channels": [{"target": {"node": 0, "path": "rotation"}}]}]
    assert rig_summary(doc)["prop_names"] == ["cam", "lamp", "crate"] and rig_summary(doc)["props"] == 3


def test_copies_of_one_skeleton_are_counted_once_on_import(tmp_path, c3d):
    # a file with two copies of a character, both moved by its 2 animations: the import says 2 skeletons and 2
    # animations (not 4), as each object's info does
    src = rigkit.rigged_glb(tmp_path / "hat.glb", hat=True)
    out = tmp_path / "two.glb"
    assert c3d(f"import {src} character; duplicate character_body; export {out}")[0]
    sc = load_file(str(out))
    assert "rigged: its 2 skeletons (3 bones each) and 2 animations are kept, in their rest pose (.glb exports write " \
           "them; unrig makes a mesh static)" in sc.meta["io_notes"], sc.meta["io_notes"]
    assert {o.meta["rig"]["animations"] for o in sc.objects.values()} == {2} and len(sc.rigs) == 2
    # exported again, each animation is one again, moving both copies (as the file had it)
    again = tmp_path / "again.glb"
    ok, res = c3d(f"new; import {out}; export {again}")
    assert ok and "2 skeletons of 3 bones, 2 animations" in res[-1]["message"], res[-1]["message"]
    doc, _ = rigkit.read(again)
    hips = {i for i, n in enumerate(doc["nodes"]) if n.get("name") == "hips"}
    assert [a["name"] for a in doc["animations"]] == ["walk", "idle"] and len(hips) == 2
    assert {c["target"]["node"] for c in doc["animations"][0]["channels"] if c["target"]["path"] == "translation"} \
        == hips
    assert _rest_err(c3d.load(), load_file(str(again))) < 1e-5


def test_a_skeleton_without_animations_is_said_without_a_count(tmp_path, c3d):
    src = rigkit.rigged_glb(tmp_path / "still.glb", clips=0)
    ok, res = c3d(f"import {src} character; export {tmp_path / 'o.glb'} --obj character; info character")
    msgs = [r["message"] for r in res]
    assert ok and "skeleton 3 bones" in msgs[1] and "animation" not in msgs[1], msgs[1]
    assert "rigged (3 bones)" in msgs[2] and "  skeleton: 3 bones" in msgs[2], msgs[2]


def test_a_camera_move_stays_the_first_animation(tmp_path, c3d):
    src = rigkit.rigged_glb(tmp_path / "r.glb")
    assert c3d(f"import {src} character; add cube box --at 2,0,0; camera cam --at 0,-5,1 --aim character; "
               f"cammove orbit")[0]
    out = tmp_path / "o.glb"
    assert c3d(f"export {out}")[0]
    doc, _ = rigkit.read(out)
    names = [a.get("name") for a in doc["animations"]]
    assert names[1:] == ["walk", "idle"] and "c3d" in doc["animations"][0].get("extras", {}), names


def test_written_bones_are_clean_glTF(tmp_path, c3d):
    src = rigkit.rigged_glb(tmp_path / "r.glb", weights_u8=True)
    assert c3d(f"import {src} character; export {tmp_path / 'o.glb'}")[0]
    doc, rd = rigkit.read(tmp_path / "o.glb")
    attrs = doc["meshes"][doc["nodes"][rigkit.mesh_nodes(doc)[0]]["mesh"]]["primitives"][0]["attributes"]
    assert doc["accessors"][attrs["JOINTS_0"]]["componentType"] == 5121          # (<= 256 joints: bytes)
    w = np.asarray(rd.accessor(attrs["WEIGHTS_0"]), np.float64)
    j = rd.accessor(attrs["JOINTS_0"], normalize=False)
    assert np.abs(w.sum(axis=1) - 1).max() < 1e-6 and (j[w == 0] == 0).all()
    for an in doc["animations"]:
        for smp in an["samplers"]:
            assert "min" in doc["accessors"][smp["input"]] and "max" in doc["accessors"][smp["input"]]


def test_pack_keeps_glTF_rules():
    from chimera3d import rig as RG
    j, w = RG.pack(np.array([[3, 3, 1, 0], [2, 0, 0, 0]]), np.array([[0.25, 0.25, 0.5, 0], [0, 0, 0, 0]]), 300)
    assert j.dtype == np.uint16 and w.dtype == np.float32
    assert j[0].tolist() == [3, 0, 1, 0] and np.allclose(w[0], [0.5, 0, 0.5, 0])      # (a joint once)
    assert j[1].tolist() == [2, 0, 0, 0] and w[1].tolist() == [1, 0, 0, 0]            # (no weight: all on joint 1)
    assert RG.pack(np.zeros((1, 4)), np.array([[1, 0, 0, 0]]), 4)[0].dtype == np.uint8


def test_a_big_rig_reads_fits_and_writes_in_seconds(tmp_path, c3d):
    # 40,000 triangles, 65 bones, 20 clips keying every bone: import + fit + export well under 5 s, and the scene
    # file grows by about the source's skeleton and clips
    import time
    src = rigkit.big_glb(tmp_path / "big.glb")
    t0 = time.perf_counter()
    ok, res = c3d(f"import {src} character; fit character 1.6; ground character; export {tmp_path / 'o.glb'}")
    took = time.perf_counter() - t0
    assert ok and "skeleton 65 bones, 20 animations" in res[-1]["message"], res[-1]["message"]
    assert took < 5.0, took
    rigged = os.path.getsize(c3d.scene_path)
    assert c3d("unrig character")[0]
    static = os.path.getsize(c3d.scene_path)
    assert rigged < static + os.path.getsize(src) + 2 ** 20, (rigged, static)

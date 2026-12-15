"""Tests for chimera3d/ops/transform.py (object transforms and object commands)."""
import math
import re

import numpy as np
import pytest

from chimera3d import mesh_utils as mu
from chimera3d import run
from chimera3d.scene import Material, Mesh, Obj, Points, Scene, Splats, quat_to_matrix3


# ---------------------------------------------------------------- meshes built with numpy

def box(sx=1.0, sy=1.0, sz=1.0, center=(0.0, 0.0, 0.0)):
    """Closed box, outward winding. Vertex index = 4*ix + 2*iy + iz."""
    p = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * [sx, sy, sz] + center
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return Mesh(positions=p, faces=f)


def uv_sphere(rings=16, segs=32, r=1.0):
    th = np.linspace(0, np.pi, rings + 1)[1:-1]
    ph = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    pts = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3) * r
    pts = np.vstack([[0, 0, r], pts, [0, 0, -r]])
    n = len(pts)
    j = np.arange(segs)
    jn = (j + 1) % segs
    faces = [np.stack([np.zeros(segs, int), 1 + j, 1 + jn], 1)]
    for i in range(rings - 2):
        a, b = 1 + i * segs + j, 1 + (i + 1) * segs + j
        c, d = 1 + (i + 1) * segs + jn, 1 + i * segs + jn
        faces += [np.stack([a, b, c], 1), np.stack([a, c, d], 1)]
    faces.append(np.stack([np.full(segs, n - 1), 1 + (rings - 2) * segs + jn, 1 + (rings - 2) * segs + j], 1))
    return Mesh(positions=pts, faces=np.concatenate(faces))


def make_scene(tmp_path, objs, materials=()):
    sc = Scene()
    for m in materials:
        sc.materials[m.name] = m
    for o in objs:
        sc.add(o)
    path = str(tmp_path / "s.c3d")
    sc.save(path)
    return path


def go(path, line):
    ok, res = run(line, scene=path)
    assert ok, res[-1]["message"]
    return res[-1]["message"]


def fail(path, line):
    ok, res = run(line, scene=path)
    assert not ok
    return res[-1]["message"]


def wb(path, name):
    sc = Scene.load(path)
    lo, hi = sc.bounds(name)
    return np.asarray(lo), np.asarray(hi)


def world_pts(path, name):
    sc = Scene.load(path)
    return sc.world_positions(name).astype(np.float64)


def mesh_obj(name, mesh, **kw):
    return Obj(name=name, kind="mesh", data=mesh, **kw)


# ---------------------------------------------------------------- move

def test_move_relative_and_to(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(2, 1, 0.5))])
    msg = go(path, "move rock 0,0,1")
    assert "center 0,0,1" in msg
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, [0, 0, 1])
    go(path, "move rock --to 3,-2,0.25")
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, [3, -2, 0.25])
    go(path, "move rock 1 0 0")              # three numbers instead of x,y,z
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, [4, -2, 0.25])
    sc = Scene.load(path)
    assert np.allclose(sc.objects["rock"].data.positions, box(2, 1, 0.5).positions)  # geometry stays local


@pytest.mark.parametrize("form,delta", [("up 0.5", [0, 0, 0.5]), ("left 20cm up 1", [-0.2, 0, 1]),
                                        ("z=2", [0, 0, 2]), ("x 1 y -1", [1, -1, 0]), ("forward 1", [0, -1, 0]),
                                        ("2 up", [0, 0, 2]), ("0,0,50cm", [0, 0, 0.5])])
def test_move_directions(tmp_path, form, delta):
    path = make_scene(tmp_path, [mesh_obj("rock", box())])
    go(path, f"move rock {form}")
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, delta)


def test_move_near_misses_say_what_to_type(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box())])
    assert "move rock up 2" in fail(path, "move rock 2")
    assert "move rock up 0.5" in fail(path, "move rock up")
    assert "move rock 0,0,1" in fail(path, "move rock sideways 3")


def test_move_all_moves_group_and_needs_numbers(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("a", box(center=(-2, 0, 0))), mesh_obj("b", box(center=(2, 0, 1)))])
    go(path, "move all --to 0,0,0")
    lo, hi = wb(path, "a")
    lo2, hi2 = wb(path, "b")
    assert np.allclose(np.minimum(lo, lo2) + np.maximum(hi, hi2), 0)
    assert np.allclose((lo2 + hi2) / 2 - (lo + hi) / 2, [4, 0, 1])     # spacing kept
    assert "move a 0,0,1" in fail(path, "move a")


# ---------------------------------------------------------------- rotate

def test_rotate_z90_maps_x_to_y(tmp_path):
    m = Mesh(positions=[[1, 0, 0], [-1, 0.1, 0], [-1, -0.1, 0]], faces=[[0, 1, 2]])
    path = make_scene(tmp_path, [mesh_obj("tri", m)])
    go(path, "rotate tri z 90")
    p = world_pts(path, "tri")
    assert np.allclose(p[0], [0, 1, 0], atol=1e-6)
    sc = Scene.load(path)
    assert np.allclose(sc.objects["tri"].rotation, [0, 0, 90])


@pytest.mark.parametrize("form", ["z 90", "0,0,90", "90", "z90", "0 0 1 90", "Z 90"])
def test_rotate_forms_are_equivalent(tmp_path, form):
    path = make_scene(tmp_path, [mesh_obj("rock", box(2, 1, 0.5))])
    go(path, f"rotate rock {form}")
    lo, hi = wb(path, "rock")
    assert np.allclose(hi - lo, [1, 2, 0.5], atol=1e-6)


def test_rotate_bad_axis_says_what_to_type(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box())])
    msg = fail(path, "rotate rock sideways")
    assert "rotate rock z 90" in msg


def test_rotate_keeps_grounded_object_on_floor(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 1, 3, center=(0, 0, 1.5)))])
    msg = go(path, "rotate rock x 90")
    lo, hi = wb(path, "rock")
    assert abs(lo[2]) < 1e-6 and np.allclose(hi - lo, [1, 3, 1], atol=1e-6)
    assert "kept on the ground" in msg


def test_rotate_light_by_name(tmp_path):
    from chimera3d.scene import Light
    path = make_scene(tmp_path, [mesh_obj("rock", box()), Obj(name="sun", kind="light", data=Light(kind="sun"),
                                                             location=(1, 2, 3))])
    go(path, "rotate sun x 45")
    sc = Scene.load(path)
    assert np.allclose(sc.objects["sun"].rotation, [45, 0, 0]) and np.allclose(sc.objects["sun"].location, [1, 2, 3])


# ---------------------------------------------------------------- scale / fit

def test_scale_uniform_and_clamp(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 2, 3))])
    go(path, "scale rock 2")
    lo, hi = wb(path, "rock")
    assert np.allclose(hi - lo, [2, 4, 6]) and np.allclose((lo + hi) / 2, 0)
    msg = go(path, "scale rock 0")
    assert "clamped" in msg
    lo, hi = wb(path, "rock")
    assert np.allclose(hi - lo, [0.002, 0.004, 0.006], rtol=1e-4)
    go(path, "scale rock 50%")
    lo, hi = wb(path, "rock")
    assert np.allclose(hi - lo, [0.001, 0.002, 0.003], rtol=1e-4)


def test_scale_per_axis_on_rotated_object_uses_world_axes(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 1, 1))])
    go(path, "rotate rock z 45")
    before = world_pts(path, "rock")
    go(path, "scale rock 2,1,1")
    after = world_pts(path, "rock")
    c = (before.min(0) + before.max(0)) / 2
    expect = (before - c) * [2, 1, 1] + c
    assert np.allclose(after, expect, atol=1e-5)
    sc = Scene.load(path)
    o = sc.objects["rock"]
    assert np.allclose(o.rotation, [0, 0, 45]) or np.all(np.isfinite(o.rotation))


def test_fit_longest_and_height(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(4, 2, 1))])
    msg = go(path, "fit rock 2")
    lo, hi = wb(path, "rock")
    assert np.allclose(hi - lo, [2, 1, 0.5]) and "x0.5" in msg
    go(path, "fit rock 3 height")
    lo, hi = wb(path, "rock")
    assert np.allclose(hi - lo, [12, 6, 3])
    go(path, "fit rock 1 --axis width")
    lo, hi = wb(path, "rock")
    assert np.allclose(hi - lo, [1, 0.5, 0.25])


def test_fit_keeps_grounded_and_object_can_be_omitted(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 1, 1, center=(5, 5, 0.5)))])
    go(path, "fit 4")                         # one mesh in the scene: the name can be left out
    lo, hi = wb(path, "rock")
    assert np.allclose(hi - lo, [4, 4, 4]) and abs(lo[2]) < 1e-9
    assert np.allclose((lo + hi)[:2] / 2, [5, 5])


def test_fit_flat_axis_error(tmp_path):
    m = Mesh(positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]])
    path = make_scene(tmp_path, [mesh_obj("plane", m)])
    msg = fail(path, "fit plane 2 height")
    assert "fit plane 2" in msg


# ---------------------------------------------------------------- center / ground

def test_center_and_center_xy(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 1, 1, center=(3, 4, 5)))])
    go(path, "center rock xy")
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, [0, 0, 5])
    go(path, "center rock")
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, [0, 0, 0])


def test_ground_and_ground_all_moves_group_together(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("a", box(center=(0, 0, 3))), mesh_obj("b", box(center=(2, 0, 5)))])
    go(path, "ground a")
    lo, _ = wb(path, "a")
    assert abs(lo[2]) < 1e-9
    go(path, "move a 0,0,7")
    go(path, "ground all")
    la, _ = wb(path, "a")
    lb, _ = wb(path, "b")
    assert abs(min(la[2], lb[2])) < 1e-9
    assert np.isclose(la[2] - lb[2], 7 - 4.5)            # a's bottom was at 7, b's at 4.5: gap kept
    msg = go(path, "ground b")
    assert "already on the ground" in msg


# ---------------------------------------------------------------- upaxis / face

def test_upaxis_y_turns_y_up_tall_box_into_z_up(tmp_path):
    m = box(1, 3, 1, center=(0, 1.5, 0))            # tall along +Y (a Y-up model standing on y=0)
    m.positions[:, 0] += np.where(m.positions[:, 1] > 2.9, 0.0, 0.0)
    path = make_scene(tmp_path, [mesh_obj("statue", m)])
    go(path, "upaxis statue y")
    lo, hi = wb(path, "statue")
    assert np.allclose(hi - lo, [1, 1, 3], atol=1e-6)
    p = world_pts(path, "statue")
    top = np.asarray(m.positions)[:, 1] > 2.9        # what was the top (+Y) is now the top (+Z)
    assert np.all(p[top, 2] > p[~top, 2].max() - 1e-6)
    # glTF-style front (+Z in a Y-up model) now faces -Y
    sc = Scene.load(path)
    r = sc.world_matrix("statue")[:3, :3]
    assert np.allclose(r @ [0, 0, 1], [0, -1, 0], atol=1e-9)
    assert np.allclose(r @ [0, 1, 0], [0, 0, 1], atol=1e-9)


@pytest.mark.parametrize("axis,vec", [("x", [1, 0, 0]), ("-x", [-1, 0, 0]), ("y", [0, 1, 0]),
                                      ("z", [0, 0, 1]), ("-z", [0, 0, -1])])
def test_face_turns_front_to_minus_y(tmp_path, axis, vec):
    path = make_scene(tmp_path, [mesh_obj("car", box(1, 1, 1))])
    go(path, f"face car {axis}")
    sc = Scene.load(path)
    r = sc.world_matrix("car")[:3, :3]
    assert np.allclose(r @ vec, [0, -1, 0], atol=1e-9)


@pytest.mark.parametrize("axis,vec", [("y", [0, 1, 0]), ("-y", [0, -1, 0]), ("x", [1, 0, 0]),
                                      ("-x", [-1, 0, 0]), ("-z", [0, 0, -1])])
def test_upaxis_maps_axis_to_z(tmp_path, axis, vec):
    path = make_scene(tmp_path, [mesh_obj("m", box(1, 1, 1))])
    go(path, f"upaxis m {axis}")
    sc = Scene.load(path)
    r = sc.world_matrix("m")[:3, :3]
    assert np.allclose(r @ vec, [0, 0, 1], atol=1e-9)
    assert "already" in go(path, "upaxis m z")


# ---------------------------------------------------------------- apply

def test_apply_bakes_and_keeps_world_positions_and_normals(tmp_path):
    m = uv_sphere(8, 16)
    m.normals = m.vertex_normals()
    path = make_scene(tmp_path, [mesh_obj("ball", m)])
    go(path, "rotate ball x 30; scale ball 2,1,0.5; move ball 1,2,3")
    before = world_pts(path, "ball")
    msg = go(path, "apply ball")
    assert "baked" in msg
    sc = Scene.load(path)
    o = sc.objects["ball"]
    assert o.location == (0, 0, 0) and o.rotation == (0, 0, 0) and o.scale == (1, 1, 1)
    assert np.allclose(sc.world_positions("ball"), before, atol=1e-5)
    # baked normals agree with the geometry (outward, unit length)
    vn = o.data.vertex_normals()
    assert np.all(np.einsum("ij,ij->i", vn, o.data.normals) > 0.9)
    assert mu.signed_volume(o.data.positions, o.data.faces) > 0


def test_apply_negative_scale_keeps_outward_winding(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("ball", uv_sphere(8, 16))])
    go(path, "scale ball -1,1,1")
    go(path, "apply ball")
    sc = Scene.load(path)
    m = sc.objects["ball"].data
    assert mu.signed_volume(m.positions, m.faces) > 0


# ---------------------------------------------------------------- duplicate / delete / rename / hide / show

def test_duplicate_delete_rename_hide_show(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box())])
    assert "rock2" in go(path, "duplicate rock")
    go(path, "duplicate rock big --offset 3,0,0")
    lo, hi = wb(path, "big")
    assert np.allclose((lo + hi) / 2, [3, 0, 0])
    assert "reserved by Mixxer" in fail(path, "rename big MX_rock")
    assert "already exists" in fail(path, "rename big rock")
    go(path, "rename big boulder")
    go(path, "hide boulder")
    assert not Scene.load(path).objects["boulder"].visible
    msg = go(path, "show all")
    assert "boulder" in msg and Scene.load(path).objects["boulder"].visible
    go(path, "delete rock2")
    assert list(Scene.load(path).objects) == ["rock", "boulder"]
    go(path, "delete all")
    assert not Scene.load(path).objects


def test_rename_takes_over_the_files_name(tmp_path):
    """An object keeps the name it had in its file (meta['name_in_file']: crate.glb's 'asset' opened as crate) for the
    files it is exported to, until it is renamed: a typed name goes into files from then on, and the answer says so."""
    import json
    import struct
    path = make_scene(tmp_path, [mesh_obj("crate", box(), meta={"name_in_file": "asset"}), mesh_obj("rock", box())])

    def nodes(obj):
        go(path, f"export {tmp_path / 'out.glb'} --obj {obj}")
        data = open(tmp_path / "out.glb", "rb").read()
        return [n["name"] for n in json.loads(data[20:20 + struct.unpack_from("<I", data, 12)[0]])["nodes"]]

    assert nodes("crate") == ["asset"]
    assert go(path, "rename crate box") == "rename crate -> box (files you export now call it box, not asset)"
    assert "name_in_file" not in Scene.load(path).objects["box"].meta and nodes("box") == ["box"]
    assert go(path, "rename box crate") == "rename box -> crate"
    sc = Scene.load(path)
    sc.objects["rock"].meta["name_in_file"] = "Rock 01"
    sc.save(path)
    assert go(path, "rename rock rock") == "rename rock: already named rock (files you export now call it rock, " \
                                          "not Rock 01)"
    assert go(path, "rename rock rock") == "rename rock: already named rock" and nodes("rock") == ["rock"]


def test_copies_are_new_parts_not_the_files(tmp_path):
    """Review finding: duplicate and array copied the name the original had in its file, so written together none
    got it and a game's 'asset' was gone. The original keeps it; copies are written under their own names."""
    import json
    import struct
    path = make_scene(tmp_path, [mesh_obj("crate", box(), meta={"name_in_file": "asset"})])
    go(path, "duplicate asset")
    go(path, "array crate 3")
    sc = Scene.load(path)
    assert {n: o.meta.get("name_in_file") for n, o in sc.objects.items()} == \
        {"crate": "asset", "crate2": None, "crate_2": None, "crate_3": None}
    go(path, f"export {tmp_path / 'all.glb'}")
    data = open(tmp_path / "all.glb", "rb").read()
    doc = json.loads(data[20:20 + struct.unpack_from("<I", data, 12)[0]])
    assert [n["name"] for n in doc["nodes"]] == ["asset", "crate2", "crate_2", "crate_3"]


def test_derived_names_never_use_mixxer_prefixes(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("MX_rock", box())])
    go(path, "duplicate MX_rock")
    go(path, "array MX_rock 2")
    assert not [n for n in Scene.load(path).objects if n != "MX_rock" and n.upper().startswith("MX_")]


def test_duplicate_is_independent_copy(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box())])
    go(path, "duplicate rock copy")
    go(path, "scale copy 3")
    sc = Scene.load(path)
    assert sc.objects["rock"].scale == (1, 1, 1)
    assert sc.objects["copy"].scale == (3, 3, 3)


# ---------------------------------------------------------------- join / separate

def test_join_merges_materials_colors_and_transforms(tmp_path):
    a = box(center=(0, 0, 0))
    a.colors = np.tile([1, 0, 0, 1], (8, 1))
    b = box(center=(0, 0, 0))
    b.uvs = np.zeros((8, 2))
    mats = [Material(name="red", color=(1, 0, 0, 1)), Material(name="blue", color=(0, 0, 1, 1))]
    path = make_scene(tmp_path, [mesh_obj("a", a, materials=["red"]),
                                 mesh_obj("b", b, materials=["blue", "red"], location=(3, 0, 0))], mats)
    sc = Scene.load(path)
    sc.objects["b"].data.face_materials = np.array([0] * 6 + [1] * 6)
    sc.save(path)
    msg = go(path, "join a b --name pile")
    assert "pile" in msg and "2 materials" in msg
    sc = Scene.load(path)
    assert list(sc.objects) == ["pile"]
    o = sc.objects["pile"]
    m = o.data
    assert o.materials == ["red", "blue"]
    assert m.n_faces == 24 and m.n_verts == 16
    assert m.colors.shape == (16, 4) and np.allclose(m.colors[8:], 1)     # b had none: white
    assert m.uvs.shape == (16, 2)
    assert list(m.face_materials[:12]) == [0] * 12
    assert list(m.face_materials[12:]) == [1] * 6 + [0] * 6                # b's slots remapped
    lo, hi = sc.bounds("pile")
    assert np.allclose(lo, [-0.5, -0.5, -0.5]) and np.allclose(hi, [3.5, 0.5, 0.5])


def test_join_all_skips_hidden_and_reads_and(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("a", box()), mesh_obj("b", box(center=(2, 0, 0))),
                                 mesh_obj("c", box(center=(4, 0, 0)), visible=False)])
    go(path, "join all")
    sc = Scene.load(path)
    assert set(sc.objects) == {"a", "c"} and sc.objects["a"].data.n_faces == 24
    go(path, "join a and c --name both")
    assert list(Scene.load(path).objects) == ["both"]


def test_join_needs_same_kind(tmp_path):
    pts = Points(positions=np.zeros((3, 3)))
    path = make_scene(tmp_path, [mesh_obj("a", box()), Obj(name="p", kind="points", data=pts)])
    assert "one kind" in fail(path, "join a p")


def test_separate_loose_parts(tmp_path):
    a = box(center=(0, 0, 0))
    b = box(center=(5, 0, 0))
    joined = mu.concat_meshes([a, b])
    path = make_scene(tmp_path, [mesh_obj("pair", joined)])
    msg = go(path, "separate pair")
    assert "2 objects" in msg
    sc = Scene.load(path)
    assert set(sc.objects) == {"pair", "pair_2"}
    assert sc.objects["pair"].data.n_faces == 12 and sc.objects["pair_2"].data.n_faces == 12


def test_separate_merges_tiny_bits_and_caps_count(tmp_path):
    big = uv_sphere(32, 64)                                   # 3,968 tris
    bits = [box(0.01, 0.01, 0.01, center=(1.2 + 0.05 * i, 0, 0)) for i in range(3)]   # 12 tris each (< 0.1%)
    many = [box(0.3, 0.3, 0.3, center=(10 + i, 0, 0)) for i in range(205)]
    path = make_scene(tmp_path, [mesh_obj("thing", mu.concat_meshes([big] + bits + many))])
    msg = go(path, "separate thing")
    sc = Scene.load(path)
    assert len(sc.objects) == 200
    assert "merged into the nearest" in msg
    total = sum(o.data.n_faces for o in sc.objects.values())
    assert total == big.n_faces + 12 * 3 + 12 * 205


def test_separate_split_uv_seams_stay_one_piece(tmp_path):
    m = box()
    p = m.positions[m.faces].reshape(-1, 3)                  # every face has its own vertices
    soup = Mesh(positions=p, faces=np.arange(36).reshape(-1, 3))
    path = make_scene(tmp_path, [mesh_obj("cube", soup)])
    assert "one piece" in go(path, "separate cube")


# ---------------------------------------------------------------- array

def test_array_row_circle_and_join(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("post", box(0.2, 0.2, 2, center=(0, 0, 1)))])
    go(path, "array post 4 --offset 1,0,0")
    sc = Scene.load(path)
    assert [o for o in sc.objects] == ["post", "post_2", "post_3", "post_4"]
    lo, hi = sc.bounds("post_4")
    assert np.allclose((lo + hi) / 2, [3, 0, 1])
    go(path, "delete post_2; delete post_3; delete post_4")
    go(path, "array post 8 --circle 3 --join")
    sc = Scene.load(path)
    assert list(sc.objects) == ["post"] and sc.objects["post"].data.n_faces == 8 * 12
    c = sc.world_positions("post").astype(np.float64)
    r = np.linalg.norm(c[:, :2], axis=1)
    assert np.all(np.abs(r - 3) < 0.2)
    assert "clamped" in go(path, "array post 5000 --offset 50,0,0")
    assert len(Scene.load(path).objects) == 1000


# ---------------------------------------------------------------- parents, points, splats

def test_children_follow_parent_and_survive_parent_delete(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("base", box()), mesh_obj("top", box(center=(0, 0, 2)), parent="base")])
    go(path, "move base 1,0,0")
    lo, hi = wb(path, "top")
    assert np.allclose((lo + hi) / 2, [1, 0, 2])
    go(path, "rotate all z 90")                   # child is not turned twice
    lo, hi = wb(path, "top")
    assert np.allclose((lo + hi) / 2, [1, 0, 2], atol=1e-6)
    go(path, "delete base")
    lo, hi = wb(path, "top")
    assert np.allclose((lo + hi) / 2, [1, 0, 2], atol=1e-6)
    assert Scene.load(path).objects["top"].parent is None


def test_points_and_splats_apply_keep_world_shape(tmp_path):
    rng = np.random.default_rng(0)
    pts = Points(positions=rng.random((50, 3)), colors=np.ones((50, 4)))
    n = 40
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    spl = Splats(positions=rng.random((n, 3)), scales=rng.uniform(0.01, 0.1, (n, 3)), rotations=q,
                 colors=rng.random((n, 3)), opacities=np.ones(n))
    path = make_scene(tmp_path, [Obj(name="cloud", kind="points", data=pts), Obj(name="gs", kind="splats", data=spl)])
    go(path, "rotate all x 30; scale gs 2,1,0.5; move all 1,1,1")
    sc = Scene.load(path)
    w = sc.world_matrix("gs")
    a = w[:3, :3]
    g0 = sc.objects["gs"].data                     # (the shear of 'scale 2,1,0.5' is already baked in)
    r = quat_to_matrix3(g0.rotations.astype(np.float64))
    cov_before = np.einsum("ij,njk,nk,nlk,ml->nim", a, r, g0.scales.astype(np.float64) ** 2, r, a)
    pos_before = sc.world_positions("gs")
    cloud_before = sc.world_positions("cloud")
    go(path, "apply all")
    sc = Scene.load(path)
    g = sc.objects["gs"].data
    r2 = quat_to_matrix3(g.rotations.astype(np.float64))
    cov_after = np.einsum("njk,nk,nlk->njl", r2, g.scales.astype(np.float64) ** 2, r2)
    assert np.allclose(cov_after, cov_before, atol=1e-6)
    # end to end: world covariance = L S L^T with L = diag(2,1,0.5) @ Rx(30) applied to the original splats
    t = math.radians(30)
    rx = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
    lin = np.diag([2, 1, 0.5]) @ rx
    r0 = quat_to_matrix3(spl.rotations.astype(np.float64))
    cov0 = np.einsum("ij,njk,nk,nlk,ml->nim", lin, r0, spl.scales.astype(np.float64) ** 2, r0, lin)
    assert np.allclose(cov_after, cov0, atol=1e-6)
    assert np.allclose(sc.world_positions("gs"), pos_before, atol=1e-5)
    assert np.allclose(sc.world_positions("cloud"), cloud_before, atol=1e-5)


def test_messages_are_short_and_numeric(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(2, 1, 0.5))])
    for line in ["move rock 0,0,1", "rotate rock z 90", "scale rock 2", "fit rock 2", "center rock",
                 "ground rock", "upaxis rock y", "face rock x", "apply rock"]:
        msg = go(path, line)
        assert len(msg.splitlines()) <= 3 and len(msg) < 200, msg
        assert any(ch.isdigit() for ch in msg)


def test_unknown_object_lists_choices(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box()), mesh_obj("tree", box())])
    msg = fail(path, "move rokc 0,0,1")
    assert "rock" in msg


# ================================================================ review: regression tests
# (each one failed before the fix it guards)

def soup(m):
    """Every face with its own 3 vertices (flat shading / UV seams everywhere, like 'add cube')."""
    p = m.positions[m.faces].reshape(-1, 3)
    return Mesh(positions=p, faces=np.arange(len(p)).reshape(-1, 3))


def test_euler_stays_exact_next_to_gimbal_lock(tmp_path):
    from chimera3d.scene import euler_to_matrix3
    from chimera3d.ops.transform import euler_xyz
    for x, y, z in [(0, 89.95, 30), (77, 89.999, 120), (30, -89.95, 120), (10, 90, 0), (5, 45, -170)]:
        r = euler_to_matrix3((x, y, z))
        assert np.abs(euler_to_matrix3(euler_xyz(r)) - r).max() < 1e-9
    path = make_scene(tmp_path, [mesh_obj("rock", box(2, 1, 0.5))])
    msg = go(path, "rotate rock y 89.95")
    assert "89.95 deg" in msg                         # not rounded to '90'
    go(path, "rotate rock z 30")
    r = Scene.load(path).world_matrix("rock")[:3, :3]
    assert np.abs(r - euler_to_matrix3((0, 0, 30)) @ euler_to_matrix3((0, 89.95, 0))).max() < 1e-7


def test_repeated_tiny_scales_never_flatten_the_mesh(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 2, 3))])
    go(path, "scale rock 0; scale rock 0; scale rock 0; scale rock 0; scale rock 0")
    assert all(s > 0 for s in Scene.load(path).objects["rock"].scale)
    go(path, "scale rock 1000; scale rock 1000; scale rock 1000; scale rock 1000; scale rock 1000")
    sc = Scene.load(path)
    assert np.allclose(sc.objects["rock"].data.positions, box(1, 2, 3).positions)   # geometry untouched
    lo, hi = sc.bounds("rock")
    assert np.allclose(hi - lo, [1, 2, 3], rtol=1e-6)


def test_zero_scale_object_is_not_baked_flat(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 2, 3), scale=(1, 1, 0))])
    go(path, "rotate rock z 30; move rock 1,0,0")
    o = Scene.load(path).objects["rock"]
    assert np.allclose(o.data.positions, box(1, 2, 3).positions)
    assert abs(o.scale[2]) < 1e-12 and np.allclose(o.rotation, [0, 0, 30])


def test_z_mirror_reads_as_scale_and_stays_on_the_floor(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 1, 2, center=(0, 0, 1)))])
    msg = go(path, "scale rock 1,1,-1")
    o = Scene.load(path).objects["rock"]
    assert o.rotation == (0, 0, 0) and np.allclose(o.scale, [1, 1, -1])
    lo, hi = wb(path, "rock")
    assert abs(lo[2]) < 1e-9 and np.isclose(hi[2], 2) and "kept on the ground" in msg
    go(path, "apply rock")
    m = Scene.load(path).objects["rock"].data
    assert mu.signed_volume(m.positions, m.faces) > 0


@pytest.mark.parametrize("form,center", [("to 0,0,0", [0, 0, 0]), ("to origin", [0, 0, 0]), ("at 1 2 3", [1, 2, 3]),
                                         ("(0, 0, 1)", [3, 0, 1]), ("by 0,0,1", [3, 0, 1]), ("[1,0,0]", [4, 0, 0])])
def test_move_near_misses_are_read(tmp_path, form, center):
    path = make_scene(tmp_path, [mesh_obj("rock", box(center=(3, 0, 0)))])
    go(path, f"move rock {form}")
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, center)


def test_move_typo_in_the_only_objects_name(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box())])
    go(path, "move rokc 0,0,1")
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, [0, 0, 1])
    two = make_scene(tmp_path / "b", [mesh_obj("rock", box()), mesh_obj("tree", box())])
    assert "did you mean rock" in fail(two, "move rokc 0,0,1")         # two objects: the parser's own hint


def test_move_to_reports_an_exact_center(tmp_path):
    m = box(0.3, 0.7, 0.1, center=(1.95, 2.1, 1.3))                  # float32 values that are not exact
    path = make_scene(tmp_path, [mesh_obj("rock", m, location=(0.1, 0.2, 0.3))])
    assert "center 0,0,0 " in go(path, "move rock --to 0 0 0") + " "
    assert "center 0,0,0 " in go(path, "move rock 0,0,0") + " "


@pytest.mark.parametrize("form,image_of_x", [("45 z", [0.7071, 0.7071, 0]), ("90 around z", [0, 1, 0]),
                                             ("z by 90", [0, 1, 0]), ("left 90", [0, 1, 0]),
                                             ("right 90", [0, -1, 0]), ("90 degrees about the z axis", [0, 1, 0]),
                                             ("y 90 z 90", [0, 0, -1]), ("x 90 z 90", [0, 1, 0]),
                                             ("yaw 90", [0, 1, 0]), ("roll 90", [0, 0, -1])])
def test_rotate_more_forms(tmp_path, form, image_of_x):
    m = Mesh(positions=[[1, 0, 0], [-1, 0.1, 0], [-1, -0.1, 0]], faces=[[0, 1, 2]])
    path = make_scene(tmp_path, [mesh_obj("tri", m)])
    go(path, f"rotate tri {form}")
    r = Scene.load(path).world_matrix("tri")[:3, :3]
    assert np.allclose(r @ [1, 0, 0], image_of_x, atol=1e-4)


def test_rotate_sequence_order_is_as_written(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box())])
    go(path, "rotate rock x 90 z 90")
    r = Scene.load(path).world_matrix("rock")[:3, :3]
    from chimera3d.scene import euler_to_matrix3
    assert np.allclose(r, euler_to_matrix3((0, 0, 90)) @ euler_to_matrix3((90, 0, 0)), atol=1e-9)


@pytest.mark.parametrize("form,dims", [("2x", [2, 4, 6]), ("x2", [2, 4, 6]), ("double", [2, 4, 6]),
                                       ("half", [0.5, 1, 1.5]), ("200%", [2, 4, 6]), ("z 2", [1, 2, 6]),
                                       ("x=3", [3, 2, 3]), ("1 1 2", [1, 2, 6]), ("by 2", [2, 4, 6])])
def test_scale_forms(tmp_path, form, dims):
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 2, 3))])
    go(path, f"scale rock {form}")
    lo, hi = wb(path, "rock")
    assert np.allclose(hi - lo, dims)


def test_scale_bad_factor_says_what_to_type(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box())])
    msg = fail(path, "scale rock 2m")
    assert "scale rock 2" in msg and "fit rock 2" in msg


def test_duplicate_numbers_are_an_offset_not_a_name(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box())])
    go(path, "duplicate rock 2,0,0")
    sc = Scene.load(path)
    assert set(sc.objects) == {"rock", "rock2"}
    lo, hi = sc.bounds("rock2")
    assert np.allclose((lo + hi) / 2, [2, 0, 0])
    go(path, "duplicate rock up 1")
    lo, hi = Scene.load(path).bounds("rock3")
    assert np.allclose((lo + hi) / 2, [0, 0, 1])
    go(path, "duplicate rock 0 3 0")
    lo, hi = Scene.load(path).bounds("rock4")
    assert np.allclose((lo + hi) / 2, [0, 3, 0])
    assert "array rock 3" in fail(path, "duplicate rock 3")
    assert "needs a letter" in fail(path, "rename rock 5")
    assert set(Scene.load(path).objects) == {"rock", "rock2", "rock3", "rock4"}


def test_delete_several_and_never_without_a_name(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("a", box()), mesh_obj("b", box()), mesh_obj("c", box())])
    go(path, "delete a, b")
    assert list(Scene.load(path).objects) == ["c"]
    assert "missing" in fail(path, "delete")                          # the only object is not deleted by default
    assert "no object named" in fail(path, "delete c zz")
    assert list(Scene.load(path).objects) == ["c"]                     # nothing removed when one name is wrong


def test_delete_and_join_take_lists_ranges_and_wildcards(tmp_path):
    """delete and join find their objects as export --obj does (Scene.pick): a list, a range in scene order, a
    wildcard, and a part by the name it had in its file ('asset'); a wrong name still removes nothing."""
    from chimera3d.scene import Light
    objs = [mesh_obj(n, box(center=(2 * i, 0, 0))) for i, n in enumerate(("crate", "crate_2", "crate_3", "crate_4",
                                                                            "crate_5"))]
    objs[0].meta["name_in_file"] = "asset"
    path = make_scene(tmp_path, objs + [mesh_obj("ball", uv_sphere(), location=(0, 5, 1)),
                                        Obj(name="crate_lamp", kind="light", data=Light())])
    assert go(path, "delete crate_2..crate_3") == "delete crate_2, crate_3: removed (5 objects left)"
    assert go(path, "delete crate_4,ball") == "delete crate_4, ball: removed (3 objects left)"
    assert "no object named 'crate_9'. did you mean" in fail(path, "delete crate_5 crate_9")
    assert "no object matches 'barrel*'. objects: crate, crate_5, crate_lamp" in fail(path, "delete barrel*")
    assert list(Scene.load(path).objects) == ["crate", "crate_5", "crate_lamp"]
    msg = go(path, "join crate*")                   # (a pattern takes only what join merges, and says what it took)
    assert msg == ("join: 2 meshes (crate, crate_5) -> crate (24 tris) (left out crate_lamp (light): join merges "
                   "meshes, point clouds or splats)"), msg
    assert list(Scene.load(path).objects) == ["crate_lamp", "crate"]
    assert "join needs 2 or more objects, like: join crate other" in fail(path, "join crate")
    assert "one kind" in fail(path, "join crate crate_lamp")            # (a name typed: join's own error)
    path = make_scene(tmp_path, [mesh_obj("crate", box(), meta={"name_in_file": "asset"}),
                                 mesh_obj("rock", box(center=(3, 0, 0)))])
    assert go(path, "join asset rock --name pile").startswith("join: 2 meshes -> pile")
    path = make_scene(tmp_path, [mesh_obj("crate", box(), meta={"name_in_file": "asset"}),
                                 mesh_obj("rock", box(center=(3, 0, 0)))])
    assert go(path, "delete asset") == "delete crate: removed (1 object left)"


def test_a_range_after_array_takes_only_the_copies(c3d):
    """Integration review F1: 'post..post_6' (array's own answer) swept in a rail added between the post and its
    copies in scene order: join merged it into the posts and delete removed it. A range of one series of copies
    takes only that series, and the answer says what it passed over."""
    fence = "add cube post 0.1,0.1,1; add cube rail 3,0.05,0.1 --at 1.25,0,0.8; array post 6 0.5,0,0"
    ok, res = c3d(fence)                        # (RM7a: then where the row runs, for a rail along it)
    assert ok and res[-1]["message"].endswith("(post..post_6), spanning x -0.05..2.55 (2.6 m)"), res[-1]["message"]
    ok, res = c3d("join post..post_6 --name posts")
    assert ok and res[-1]["message"] == ("join: 6 meshes (post, post_2, post_3, post_4, post_5, post_6) -> posts (72 "
                                         "tris) (left out rail: not one of post..post_6)"), res[-1]["message"]
    sc = c3d.load()
    assert list(sc.objects) == ["rail", "posts"] and sc.objects["rail"].data.n_faces == 12
    ok, res = c3d("new; " + fence + "; delete post..post_6")
    assert ok and res[-1]["message"] == ("delete post, post_2, post_3, post_4, post_5, post_6: removed (1 object "
                                         "left; kept rail: not one of post..post_6)"), res[-1]["message"]
    assert list(c3d.load().objects) == ["rail"]
    ok, res = c3d("new; add cube crate; add cube table 1.2,0.8,0.75 --at 3,0,0; array crate 3; join crate..crate_3")
    assert ok and res[-1]["message"].startswith("join: 3 meshes (crate, crate_2, crate_3) -> crate"), res[-1]
    assert sorted(c3d.load().objects) == ["crate", "table"]
    ok, res = c3d("new; add cube a; add cube b --at 2,0,0; add cube c --at 4,0,0; delete a..c")    # (no series: all)
    assert ok and res[-1]["message"] == "delete a, b, c: removed (0 objects left)", res[-1]["message"]


def test_join_says_what_a_pattern_found_that_it_cannot_merge(c3d):
    """Integration review F2: 'join lamp..lamp_3' over three lights was an internal IndexError, and 'join lamp*'
    said no object matches although three lamps were there (lights). Both say what they are and what join can
    merge; nothing changes."""
    ok, res = c3d("light point lamp; light point lamp_2; light point lamp_3; add cube crate")
    for line in ("join lamp..lamp_3", "join lamp*"):
        ok, res = c3d(line)
        assert not ok and res[-1]["message"] == (f"error: join merges meshes, point clouds or splats; "
                                                 f"{line.split()[1]} names lamp (light), lamp_2 (light), lamp_3 "
                                                 f"(light). objects it can merge: crate"), res[-1]["message"]
    ok, res = c3d("join crate lamp*")
    assert not ok and res[-1]["message"] == ("error: join merges meshes, point clouds or splats; crate lamp* names "
                                             "only crate and lamp (light), lamp_2 (light), lamp_3 (light). objects "
                                             "it can merge: crate"), res[-1]["message"]
    assert list(c3d.load().objects) == ["lamp", "lamp_2", "lamp_3", "crate"]


def slab_robot():
    """A generator's robot fused to its floor: a 2 x 2 m slab 3 cm thick under a 0.4 x 0.3 x 0.5 m box."""
    return mu.concat_meshes([box(2, 2, 0.03, center=(0, 0, -0.265)), box(0.4, 0.3, 0.5)])


def test_delete_a_slab_or_a_file_name_points_at_clean_slab(tmp_path):
    """bench R5 (slab-robot): 'delete robot_on_slab.glb' and 'delete slab' found no object, and 'did you mean robot?'
    pointed at deleting the whole model. A slab word, or the file a model came from (meta['file']), never deletes it:
    the error says what that is and which line does the job."""
    robot = mesh_obj("robot", slab_robot(), meta={"file": "robot_on_slab.glb"})
    path = make_scene(tmp_path, [robot])
    for word in ("robot_on_slab.glb", "robot_on_slab", "ROBOT_ON_SLAB.GLB", "models/robot_on_slab.glb"):
        msg = fail(path, f"delete {word}")
        assert msg.endswith(f"no object named '{word}': it is the file robot came from, and robot is the whole model. "
                            "its 3 cm slab 2.00x2.00m is part of its mesh: clean robot --slab cuts it off. objects: "
                            "robot"), msg
    for word in ("slab", "the slab", "floor", "base", "platform", "robot's slab", "the robot's base plate",
                 "robots slab", "robot slab"):          # (every word is read first: no 'did you mean robot?')
        msg = fail(path, f"delete {word}")
        assert "robot's 3 cm slab 2.00x2.00m is part of its mesh, not an object. clean robot --slab cuts it off. " \
               "objects: robot" in msg and "did you mean" not in msg, msg
    msg = fail(path, "delete robot's robot_on_slab.glb")
    assert "it is the file robot came from, and robot is the whole model" in msg and "did you mean" not in msg, msg
    assert list(Scene.load(path).objects) == ["robot"] and Scene.load(path).objects["robot"].data.n_faces == 24
    from chimera3d.scene import Light
    two = mu.concat_meshes([box(), box(center=(3, 0, 0))])              # no slab: what fits the model
    path = make_scene(tmp_path, [mesh_obj("car", two, meta={"file": "car.glb"}),
                                 mesh_obj("rock", uv_sphere(), meta={"file": "/scans/rock_scan.obj"}),
                                 Obj(name="slab_light", kind="light", data=Light())])
    assert "it is the file car came from, and car is the whole model. its loose parts: separate car makes each one " \
           "an object of its own" in fail(path, "delete car.glb")
    assert "and rock is the whole model. to cut something off its bottom: cut rock bottom 0.05" in \
        fail(path, "delete rock_scan.glb")
    assert "did you mean slab_light?" in fail(path, "delete slab")       # no slab: the usual error
    assert "no object named 'foo'" in fail(path, "delete foo")
    go(path, "delete car")                                               # its own name deletes it, as always
    assert list(Scene.load(path).objects) == ["rock", "slab_light"]


def test_separate_one_piece_names_its_slab(tmp_path):
    """bench R5 (slab-robot): 'separate robot' said 'one piece already', and the model went on to a wrong cut."""
    from chimera3d.ops.edit import subdivide_once
    slab = box(2, 2, 0.03, center=(0, 0, -0.265))
    for _ in range(3):                                   # (a grid with points where the robot's corners stand)
        slab = subdivide_once(slab, False)
    fused = mu.weld(mu.concat_meshes([slab, box(0.5, 0.5, 0.5)]), 1e-6)[0]      # welded to it, as generators do
    path = make_scene(tmp_path, [mesh_obj("robot", fused), mesh_obj("ball", uv_sphere())])
    msg = go(path, "separate robot")
    assert msg == "separate robot: one piece already (780 tris); a 3 cm slab 2.00x2.00m is part of it: clean robot " \
                  "--slab cuts it off", msg
    assert go(path, "separate ball") == "separate ball: one piece already (960 tris)"


def test_show_all_names_what_stays_hidden(tmp_path):
    from chimera3d.scene import Light
    path = make_scene(tmp_path, [mesh_obj("a", box(), visible=False), mesh_obj("b", box(), visible=False),
                                 Obj(name="sun", kind="light", data=Light(kind="sun"), visible=False)])
    msg = go(path, "show all")
    assert "still hidden: sun" in msg and "show sun" in msg


def test_array_offset_can_be_positional(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("post", box(0.2, 0.2, 2, center=(0, 0, 1)))])
    go(path, "array post 3 2,0,0")
    lo, hi = wb(path, "post_3")
    assert np.allclose((lo + hi) / 2, [4, 0, 1])


def test_array_says_where_a_row_runs(c3d):
    """Real-model spot check RM7 (fence): hydra made the posts and the array right, then a rail it never sized or
    placed. array's answer says where the row runs along its step (a rail along the tops takes its length and middle
    from it); a ring says nothing new."""
    ok, res = c3d("add cube post 0.1,0.1,1; array post 6 0.5,0,0")
    assert ok and res[-1]["message"] == ("array post: 6 objects step 0.5,0,0 (post..post_6), spanning x -0.05..2.55 "
                                         "(2.6 m)"), res[-1]["message"]
    assert list(res[-1]["data"]["span"]) == ["x"] and np.allclose(res[-1]["data"]["span"]["x"], [-0.05, 2.55])
    ok, res = c3d("add cube rail 2.6,0.05,0.1 --at 1.25,0,1")           # (its length and middle, from the span)
    lo, hi = c3d.load().bounds("rail")
    assert ok and np.allclose([lo[0], hi[0]], [-0.05, 2.55])
    ok, res = c3d("new; add cube post 0.1,0.1,1; array post 4 --offset 0,-0.5,0 --join")
    assert ok and res[-1]["message"] == ("array post: 4 copies joined, step 0,-0.5,0 (48 tris), spanning y "
                                         "-1.55..0.05 (1.6 m)"), res[-1]["message"]
    ok, res = c3d("new; add cube post 0.1,0.1,1; array post 8 --circle 2")
    assert ok and "spanning" not in res[-1]["message"] and "span" not in res[-1]["data"], res[-1]


def test_points_apply_and_join_keep_their_look(tmp_path):
    rng = np.random.default_rng(0)
    a = Points(positions=rng.random((20, 3)), point_size=0.01)
    b = Points(positions=rng.random((10, 3)), radii=np.full(10, 0.02), point_size=0.02)
    path = make_scene(tmp_path, [Obj(name="a", kind="points", data=a, scale=(2, 2, 2)),
                                 Obj(name="b", kind="points", data=b, scale=(3, 3, 3), location=(5, 0, 0))])
    go(path, "apply a")
    pa = Scene.load(path).objects["a"].data
    assert np.isclose(pa.point_size, 0.02)                             # renders the same size as before
    go(path, "join a b")
    p = Scene.load(path).objects["a"].data
    assert p.radii is not None and np.allclose(p.radii[:20], 0.02) and np.allclose(p.radii[20:], 0.06)


@pytest.mark.parametrize("rot,scl", [((20, -30, 75), (2, 2, 2)), ((0, 0, 0), (-1, 1, 1)), ((0, 30, 0), (-1, -1, 1))])
def test_splat_apply_keeps_view_dependent_colour(tmp_path, rot, scl):
    from chimera3d.ops.transform import _sh_basis, rotate_sh
    rng = np.random.default_rng(1)
    n = 12
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    sh = rng.normal(size=(n, 15, 3)).astype(np.float32)
    spl = Splats(positions=rng.random((n, 3)), scales=np.full((n, 3), 0.05), rotations=q, colors=rng.random((n, 3)),
                 opacities=np.ones(n), sh_rest=sh)
    path = make_scene(tmp_path, [Obj(name="gs", kind="splats", data=spl, rotation=rot, scale=scl)])
    a = Scene.load(path).world_matrix("gs")[:3, :3]
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d_obj = d @ np.linalg.inv(a).T                                     # the splat renderer's view direction
    d_obj /= np.linalg.norm(d_obj, axis=1, keepdims=True)
    before = np.einsum("nk,nkc->nc", _sh_basis(d_obj), sh.astype(np.float64))
    go(path, "apply gs")
    g = Scene.load(path).objects["gs"].data
    after = np.einsum("nk,nkc->nc", _sh_basis(d), g.sh_rest.astype(np.float64))
    assert np.allclose(before, after, atol=1e-4)
    from chimera3d.io.convert import rotate_sh as io_rotate_sh        # agrees with the io module's version
    from chimera3d.scene import euler_to_matrix3
    r = euler_to_matrix3((10, 20, 30))
    assert np.allclose(rotate_sh(sh, r), io_rotate_sh(sh, r), atol=1e-5)


@pytest.mark.parametrize("parts,expect", [
    (lambda: [soup(box()), soup(box(center=(0, 0, 1)))], 2),                      # stacked 'add cube' boxes
    (lambda: [box(), box(center=(0, 0, 1))], 2),                                  # shared-vertex boxes, stacked
    (lambda: [soup(box(center=(i, 0, 0))) for i in range(3)], 3),                 # a joined array of touching posts
    (lambda: [soup(box()), soup(box(center=(1, 1, 0)))], 2),                      # touching along an edge
    (lambda: [box(), box(center=(1, 1, 1))], 2),                                  # touching at a corner
    (lambda: [soup(box(center=(i, j, k))) for i in (0, 1) for j in (0, 1) for k in (0, 1)], 8),
    (lambda: [soup(uv_sphere(8, 16))], 1),                                        # seams everywhere: one piece
    (lambda: [box(), box()], 1),                                                  # coincident copies: unclear, kept together
])
def test_separate_touching_parts(tmp_path, parts, expect):
    path = make_scene(tmp_path, [mesh_obj("thing", mu.concat_meshes(parts()))])
    go(path, "separate thing")
    assert len(Scene.load(path).objects) == expect


def test_apply_all_message_counts_each_kind(tmp_path):
    pts = Points(positions=np.zeros((5, 3)))
    path = make_scene(tmp_path, [mesh_obj("rock", box(), location=(1, 0, 0)),
                                 Obj(name="p", kind="points", data=pts, location=(0, 1, 0))])
    msg = go(path, "apply all")
    assert "8 verts" in msg and "5 points" in msg


# ---------------------------------------------------------------- phase 3: decided items and review findings

def sunk_rock(sink=0.018, h=0.99):
    """A lumpy imported rock: it rests on the floor but its bottom is `sink` metres under it."""
    m = uv_sphere(16, 32)
    m.positions = m.positions * [0.78, 0.62, h / 2] + [0, 0, h / 2 - sink]
    return m


def test_numbers_typed_as_text_take_a_decimal_comma_and_units(tmp_path):
    """K16: every number typed as text goes through registry.number: 'scale cube 0,5', 'rotate cube z 22,5'."""
    path = make_scene(tmp_path, [mesh_obj("cube", box(2, 2, 2, center=(0, 0, 1)))])
    assert "x0.5" in go(path, "scale cube 0,5")
    lo, hi = wb(path, "cube")
    assert np.allclose(hi - lo, [1, 1, 1])
    assert "22.5 deg" in go(path, "rotate cube z 22,5")
    assert np.allclose(Scene.load(path).objects["cube"].rotation, [0, 0, 22.5])
    lo0, hi0 = wb(path, "cube")
    go(path, "move cube up 0,5")
    go(path, "move cube 0,5 0 1")
    go(path, "move cube left 20 cm")
    lo, hi = wb(path, "cube")
    assert np.allclose((lo + hi) / 2 - (lo0 + hi0) / 2, [0.3, 0, 1.5])
    assert "x0.5" in go(path, "scale cube 50 %")
    assert "x2" in go(path, "scale cube x2")
    msg = fail(path, "scale cube 2m")                    # a length is a size, not a factor
    assert "fit cube 2" in msg
    go(path, "rotate cube 0,0,90")                       # three numbers stay x,y,z degrees
    assert np.allclose(Scene.load(path).objects["cube"].rotation, [0, 0, 112.5])


@pytest.mark.parametrize("word,axis", [("tall", 2), ("high", 2), ("wide", 0), ("deep", 1), ("thick", 1)])
def test_fit_axis_synonyms(tmp_path, word, axis):
    """K17: 'fit rock 2 tall' is the height, 'wide' the width, 'deep'/'thick' the depth, 'long' the longest."""
    path = make_scene(tmp_path, [mesh_obj("rock", box(4, 2, 1, center=(0, 0, 0.5)))])
    msg = go(path, f"fit rock 2 {word}")
    lo, hi = wb(path, "rock")
    assert abs((hi - lo)[axis] - 2) < 1e-9 and "read" not in msg
    go(path, "fit rock 8 long")
    lo, hi = wb(path, "rock")
    assert abs((hi - lo).max() - 8) < 1e-9


def test_center_keeps_an_object_on_the_floor_unless_told(tmp_path):
    """K19: 'center rock' keeps a grounded object on the floor (x and y only) and says so; 'center rock xyz'
    still centres it fully; an object off the floor centres in x, y and z as before."""
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 1, 1, center=(3, 4, 0.5)))])
    msg = go(path, "center rock")
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, [0, 0, 0.5]) and abs(lo[2]) < 1e-9
    assert "kept on the floor" in msg and "center rock xyz" in msg
    go(path, "center rock xyz")
    lo, hi = wb(path, "rock")
    assert np.allclose((lo + hi) / 2, [0, 0, 0])
    path = make_scene(tmp_path, [mesh_obj("ball", box(1, 1, 1, center=(3, 4, 2)))])
    msg = go(path, "center ball")
    lo, hi = wb(path, "ball")
    assert np.allclose((lo + hi) / 2, [0, 0, 0]) and "kept on the floor" not in msg
    path = make_scene(tmp_path, [mesh_obj("rock", sunk_rock())])
    msg = go(path, "center rock auto")                   # ('auto' is the same as leaving it out)
    assert "kept on the floor" in msg and wb(path, "rock")[0][2] < 0


def test_grounded_means_within_one_percent_of_the_height(tmp_path):
    """K20: a model whose bottom is 0.8 cm under (or 3 mm over) the floor still stands on it: fit and scale
    keep it there and a turn puts it back exactly on z=0."""
    from chimera3d.ops.transform import is_grounded
    assert is_grounded((np.array([0, 0, -0.008]), np.array([1, 1, 1])))
    assert is_grounded((np.array([0, 0, 0.003]), np.array([1, 1, 1.02])))
    assert is_grounded((np.array([0, 0, 0.0029]), np.array([1, 1, 0.01])))      # 3 mm at least
    assert not is_grounded((np.array([0, 0, -0.018]), np.array([1, 1, 0.97])))
    path = make_scene(tmp_path, [mesh_obj("statue", box(0.9, 0.9, 1.8, center=(0, 0, 0.9 - 0.008)))])
    msg = go(path, "fit statue 1 height")
    lo, hi = wb(path, "statue")
    assert abs(lo[2]) < 0.008 and "kept on the ground" in msg
    go(path, "rotate statue z 45")
    assert abs(wb(path, "statue")[0][2]) < 1e-9


@pytest.mark.parametrize("line", ["fit rock 50cm width", "fit rock 2 height", "scale rock 0.5", "scale rock 2"])
def test_resizing_a_slightly_sunk_rock_keeps_it_on_the_floor(tmp_path, line):
    """review: fit/scale left a rock sunk 1.8% of its height floating (fit 50cm width: bottom 0.32) or buried
    (fit 2 height: bottom -0.53) and the line said nothing. It scales about the floor now and says where its
    bottom is."""
    path = make_scene(tmp_path, [mesh_obj("rock", sunk_rock())])
    msg = go(path, line)
    lo, hi = wb(path, "rock")
    h = hi[2] - lo[2]
    assert -0.02 * h < lo[2] <= 0 and "kept on the ground" in msg, msg
    assert np.isclose(lo[2] / h, -0.018 / 0.99, atol=1e-6)                 # the same share stays sunk
    assert "bottom z=" in msg


def test_resizing_says_when_the_bottom_goes_under_the_floor(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("ball", box(1, 1, 1, center=(0, 0, 0.7)))])     # 20 cm over the floor
    msg = go(path, "scale ball 2")
    assert wb(path, "ball")[0][2] < 0 and "under the floor" in msg and "ground ball" in msg
    path = make_scene(tmp_path, [mesh_obj("ball", box(1, 1, 1, center=(0, 0, 3)))])
    assert "floor" not in go(path, "scale ball 2")                            # far over it: nothing to say


@pytest.mark.parametrize("line,tip", [("scale rock -30%", "scale rock 0.7"), ("scale rock -0.5", "scale rock 0.5"),
                                      ("scale rock -2", "scale rock 2")])
def test_negative_scale_factor_is_refused_with_what_to_type(tmp_path, line, tip):
    """review: 'scale rock -30%' mirrored the rock through its centre (x-0.3) instead of making it smaller."""
    path = make_scene(tmp_path, [mesh_obj("rock", box(1, 1, 1, center=(0, 0, 0.5)))])
    msg = fail(path, line)
    assert tip in msg and "scale rock -1,1,1" in msg
    o = Scene.load(path).objects["rock"]
    assert o.scale == (1.0, 1.0, 1.0)
    go(path, "scale rock -1,1,1")                        # a mirror typed per axis still works
    assert Scene.load(path).objects["rock"].scale == (-1.0, 1.0, 1.0)
    assert "above 0" in fail(path, "fit rock -2")


def text_like(name="logo"):
    """Letters standing in the XZ plane, facing -Y, wider than deep (like 'text DROP')."""
    return mesh_obj(name, box(3.6, 0.2, 1.0, center=(0, 0, 0.5)))


@pytest.mark.parametrize("words", ["", " camera", " front", " auto"])
def test_face_with_no_axis_turns_its_own_front_back_to_the_camera(tmp_path, words):
    """review: 'face logo camera' / 'face logo front' / 'face logo' were errors; a model turned the logo
    flat or rotated it 11 times."""
    path = make_scene(tmp_path, [text_like()])
    go(path, "rotate logo z 90")
    msg = go(path, "face logo" + words)
    o = Scene.load(path).objects["logo"]
    assert np.allclose(o.rotation, [0, 0, 0], atol=1e-6) and "-90 about z" in msg
    assert "already faces -y" in go(path, "face logo" + words)


def test_face_follows_the_model_through_upaxis_apply_and_join(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("statue", box(0.9, 1.8, 0.9, center=(0, -0.9, 0.45)))])
    msg = go(path, "upaxis statue y")                    # lying down, made Y-up: stood up, facing -Y now
    assert "upside down now? upaxis statue -z" in msg
    assert "already faces -y" in go(path, "face statue")
    go(path, "rotate statue z 90")
    go(path, "apply statue")                             # the turn baked into the geometry: the front follows
    assert "-90 about z" in go(path, "face statue")
    go(path, "rotate statue z 180")
    sc = Scene.load(path)
    sc.add(text_like("logo"))
    sc.save(path)
    go(path, "join statue logo --name both")             # the joined model faces as the first one did
    assert "180 about z" in go(path, "face both")
    assert "already faces -y" in go(path, "face both")


def test_face_lying_flat_stands_up_and_upaxis_z_names_the_fixes(tmp_path):
    path = make_scene(tmp_path, [text_like()])
    go(path, "rotate logo x -90")                         # lying on its back: its front points up
    msg = go(path, "face logo")
    o = Scene.load(path).objects["logo"]
    assert np.allclose(o.rotation, [0, 0, 0], atol=1e-6) and "about x" in msg
    assert abs(wb(path, "logo")[0][2]) < 1e-9             # kept on the ground
    msg = go(path, "upaxis logo z")
    assert "upaxis logo -z" in msg and "upaxis logo y" in msg


def _registry_reads_one_number_as_x():
    """K18 needs the registry to read Arg(single='x') (one number v -> v,0,0); array's offset asks for it."""
    from chimera3d import registry as R
    from chimera3d.cli import load_commands
    load_commands()
    sc = Scene()
    sc.add(mesh_obj("post", box()))
    try:
        kw = R.parse(R.COMMANDS["array"], ["post", "5", "2"], sc)
    except Exception:  # noqa: BLE001
        return False
    return tuple(kw["offset"]) == (2.0, 0.0, 0.0)


def test_array_one_offset_number_is_the_x_step(tmp_path):
    """K18: 'array post 5 2' steps 2,0,0 (with a note), not 2,2,2 up and away; 2,2,2 typed stays diagonal."""
    path = make_scene(tmp_path, [mesh_obj("post", box(0.2, 0.2, 1, center=(0, 0, 0.5)))])
    msg = go(path, "array post 5 2")
    sc = Scene.load(path)
    assert "step 2,0,0" in msg and "read '2' as 2,0,0: a step along x" in msg
    assert np.allclose(sc.objects["post_5"].location, [8, 0, 0])
    assert _registry_reads_one_number_as_x()
    path = make_scene(tmp_path, [mesh_obj("post", box(0.2, 0.2, 1, center=(0, 0, 0.5)))])
    assert "step 2,2,2" in go(path, "array post 3 2,2,2")


# ---------------------------------------------------------------- the sweep

def _cone(name="statue", h=2.0, r=0.4, n=24, apex_up=True):
    """A cone whose wide base is at the bottom (apex_up) or the top: a statue on its feet or on its head."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([r * np.cos(a), r * np.sin(a), np.zeros(n)], 1)
    apex = np.array([[0.0, 0.0, h]])
    base_c = np.array([[0.0, 0.0, 0.0]])
    p = np.concatenate([ring, apex, base_c])
    f = [[i, (i + 1) % n, n] for i in range(n)] + [[(i + 1) % n, i, n + 1] for i in range(n)]
    if not apex_up:
        p = p * [1, 1, -1] + [0, 0, h]
        f = [[a_, c_, b_] for a_, b_, c_ in f]
    return mesh_obj(name, Mesh(positions=p, faces=np.array(f)))


def test_upaxis_says_upside_down_only_when_it_looks_so(tmp_path):
    """The '-z' tail came after every upaxis (also the right one), so a model that cannot see the result could not
    use it: now a clearly wider base gives no question, a clearly wider top says it looks upside down, and a shape
    that is alike at both ends keeps the question."""
    from chimera3d.ops.transform import stands_upright
    path = make_scene(tmp_path, [_cone()])
    go(path, "rotate statue x -90")                     # lying, head toward +y (a Y-up file read as Z-up)
    msg = go(path, "upaxis statue y")
    assert "upside down" not in msg and Scene.load(path).objects["statue"] is not None
    msg = go(path, "upaxis statue -z")                  # now on its head
    assert "it looks upside down (wider at the top than at the bottom): upaxis statue -z" in msg
    sc = Scene.load(path)
    assert stands_upright(sc, [sc.objects["statue"]]) is False
    path = make_scene(tmp_path, [mesh_obj("box", box(1, 1, 2, center=(0, 0, 1)))])
    go(path, "rotate box x 90")
    assert "upside down now? upaxis box -z" in go(path, "upaxis box y")       # a box: alike at both ends


def test_mesh_edits_on_points_name_the_mesh_and_denoise(tmp_path):
    pts = Obj(name="photo_points", kind="points", data=Points(positions=np.random.default_rng(0).random((50, 3))))
    path = make_scene(tmp_path, [mesh_obj("photo", box()), pts])
    for cmd in ("clean", "noise", "smooth", "normals"):
        ok, res = run(f"{cmd} photo_points", scene=path)
        assert not ok and res[-1]["message"].startswith(
            f"error: 'photo_points' is a point cloud; {cmd} works on meshes: photo. for stray points: denoise "
            f"photo_points"), res[-1]["message"]


def test_move_onto_stands_it_centred_on_top(c3d):
    ok, res = c3d("add sphere bottom 1; add sphere middle 0.7 --at 3,2,0; move middle --onto bottom")
    msg = res[-1]["message"]
    assert ok and "on top of bottom, centred (bottom z=1.00, top z=1.70, center 0,0,1.35)" in msg, msg
    ok, res = c3d("add sphere head 0.5; move head onto middle")      # said in words
    assert ok and "on top of middle" in res[-1]["message"]
    sc = c3d.load()
    lo, hi = sc.bounds(sc.objects["head"])
    assert np.allclose([lo[2], (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2], [1.7, 0, 0], atol=1e-6)
    ok, res = c3d("move head --onto middle --to 0,0,5")
    assert not ok and "give --onto alone" in res[-1]["message"]
    ok, res = c3d("move head --onto head")
    assert not ok and "can not stand on itself" in res[-1]["message"]


def test_move_onto_all_and_floor(c3d):
    """move --onto takes what add --onto takes (primitives.onto_base): all is the tallest other thing (never what
    moves, nor what is parented under it), floor or ground the floor under it, where it is in x and y."""
    ok, res = c3d("add cube table 1.2,0.8,0.75; add sphere lamp 0.3 --at 3,0,0; add cube book 0.2,0.3,0.05 --at 5,0,2")
    ok, res = c3d("move book --onto all")
    assert ok and res[-1]["message"] == "move book: on top of table, centred (bottom z=0.75, top z=0.80, center " \
                                        "0,0,0.78) (table is the tallest)", res[-1]["message"]
    ok, res = c3d("move book --onto floor")         # (straight down from the table: in its box now, said: review F3)
    assert ok and res[-1]["message"] == "move book: on the floor (bottom z=0.00, top z=0.05, center 0,0,0.025) (no " \
                                        "object named floor: it stands on the floor, z=0); it is now inside table " \
                                        "(100% of its box)", res[-1]["message"]
    assert res[-1]["data"]["onto"] is None
    ok, res = c3d("move book 2,0,1; move book onto the ground")         # said in words; x and y stay
    lo, hi = c3d.load().bounds("book")
    assert ok and "on the floor" in res[-1]["message"] and np.allclose([(lo[0] + hi[0]) / 2, lo[2]], [2, 0])
    assert "inside" not in res[-1]["message"], res[-1]["message"]       # (beside the table: nothing to say)
    ok, res = c3d("move book --onto all --side front")                  # a face of the tallest
    assert ok and res[-1]["message"].startswith("move book: on the front (-y) of table, centred") and \
        res[-1]["message"].endswith("(table is the tallest)"), res[-1]["message"]
    ok, res = c3d("move book --onto floor; move book 5,0,0; move table --onto all")    # (not its own tallest thing)
    assert ok and "on top of lamp" in res[-1]["message"] and "(lamp is the tallest)" in res[-1]["message"]
    ok, res = c3d("move book --onto floor --side front")
    assert not ok and res[-1]["message"] == ("error: move: the floor has only a top: --side front needs an object to "
                                             "go on, like: move book --onto lamp --side front"), res[-1]["message"]
    ok, res = c3d("new; add cube box --at 0,0,3; move box --onto all")  # nothing else: the floor
    assert ok and res[-1]["message"].endswith("on the floor (bottom z=0.00, top z=1.00, center 0,0,0.5) (nothing to "
                                              "stand on yet: it stands on the floor)"), res[-1]["message"]
    sc = c3d.load()                                     # its children move with it: never the base it stands on
    sc.add(Obj(name="cap", kind="mesh", data=box(0.2, 0.2, 2, center=(0, 0, 2)), parent="box"))
    sc.add(Obj(name="stool", kind="mesh", data=box(0.5, 0.5, 0.5, center=(3, 0, 0.25))))
    sc.save(c3d.scene_path)
    ok, res = c3d("move box --onto all")
    assert ok and "on top of stool" in res[-1]["message"], res[-1]["message"]


def test_move_says_its_height_and_when_it_sank_into_the_floor(c3d):
    ok, res = c3d("add cube leg 0.05,0.05,0.7; move leg --to 0.5,0.3,0")
    msg = res[-1]["message"]
    assert ok and "bottom z=-0.35 top z=0.35" in msg and "now 0.35m under the floor: 'ground leg'" in msg, msg
    ok, res = c3d("ground leg; move leg 0,0,0.5")
    assert ok and "bottom z=0.50 top z=1.20" in res[-1]["message"] and "under the floor" not in res[-1]["message"]


# ---------------------------------------------------------------- kept skeletons (rig.py): what each command does

import rigkit                       # noqa: E402  (tests/rigkit.py: rigged glTF files; pytest puts tests/ on the path)


def _rigged(tmp_path, c3d, **kw):
    """A scene with a rigged character imported (rigkit.rigged_glb(**kw)); -> the file."""
    src = rigkit.rigged_glb(tmp_path / "ranger.glb", **kw)
    ok, res = c3d(f"import {src} character")
    assert ok, res[-1]["message"]
    return src


def _rest_err(sc, path):
    from chimera3d.io import load_file
    back = load_file(str(path))                         # (a part comes back under the name it had in its file)
    return max(float(np.abs(back.objects[o.meta.get("name_in_file") or o.name].data.positions -
                            sc.world_positions64(o)).max())
               for o in sc.objects.values() if sc.rig_of(o) is not None)


def test_transforms_leave_a_rig_as_it_is(tmp_path, c3d):
    _rigged(tmp_path, c3d)
    before = c3d.load().objects["character"]
    ok, res = c3d("fit character 1.6; ground character; rotate character z 40; move character 1,2,0; "
                  "scale character 1.5; center character xy; face character x; upaxis character -y")
    assert ok, res[-1]["message"]
    o = c3d.load().objects["character"]
    assert np.array_equal(o.data.joints, before.data.joints) and np.array_equal(o.data.weights, before.data.weights)
    assert np.array_equal(o.data.positions, before.data.positions) and o.meta["rig"] == before.meta["rig"]


def test_the_new_transforms_leave_a_rig_as_it_is(tmp_path, c3d):
    """size, rotate --about, move --onto --side and ground (left, then --force) change only a rigged character's TRS
    (its vertices and bone rows stay as they were); apply then folds it into the skeleton's root (rig.baked), and the
    export writes the skin and its clips where the scene shows the character."""
    _rigged(tmp_path, c3d)
    before = c3d.load().objects["character"]
    ok, res = c3d("size character 0.6,0.6,1.6; rotate character z 90 --about origin; "
                  "rotate character z 30 --about 1 0 0; add cube table 1,1,0.8 --at 3,0,0; "
                  "move character --onto table --side front; move character --onto table; ground character")
    assert ok and res[-1]["message"].startswith("ground character: left where it is: it rests on table"), \
        res[-1]["message"]
    assert all("skeleton" not in r["message"] for r in res), [r["message"] for r in res]
    ok, res = c3d("ground character --force")
    sc = c3d.load()
    o = sc.objects["character"]
    assert ok and sc.rig_of(o) is not None and abs(sc.bounds(o)[0][2]) < 1e-9
    assert np.array_equal(o.data.positions, before.data.positions) and np.array_equal(o.data.joints, before.data.joints)
    assert np.array_equal(o.data.weights, before.data.weights) and o.meta["rig"] == before.meta["rig"]
    ok, res = c3d(f"apply character; export {tmp_path / 'o.glb'} --obj character")
    assert ok and "skeleton 3 bones, 2 animations" in res[-1]["message"], res[-1]["message"]
    sc = c3d.load()
    assert "root" in sc.objects["character"].meta["rig"] and sc.rig_of(sc.objects["character"]) is not None
    doc, _ = rigkit.read(tmp_path / "o.glb")
    assert len(doc["skins"]) == 1 and len(doc["animations"]) == 2
    assert _rest_err(sc, tmp_path / "o.glb") < 1e-5


def test_apply_folds_its_transform_into_the_root(tmp_path, c3d):
    _rigged(tmp_path, c3d, bent=True)
    ok, res = c3d(f"rotate character z 30; scale character 0.5; apply character; export {tmp_path / 'o.glb'}")
    assert ok, res[-1]["message"]
    sc = c3d.load()
    o = sc.objects["character"]
    assert o.scale == (1.0, 1.0, 1.0) and len(o.meta["rig"]["root"]) == 16 and sc.rig_of(o) is not None
    assert _rest_err(sc, tmp_path / "o.glb") < 1e-5


def test_copies_of_a_rigged_character_have_their_own_skeletons(tmp_path, c3d):
    _rigged(tmp_path, c3d)
    ok, res = c3d(f"duplicate character --offset 1,0,0; array character 3 0,2,0; export {tmp_path / 'o.glb'}")
    assert ok, res[-1]["message"]
    sc = c3d.load()
    insts = sorted(o.meta["rig"]["inst"] for o in sc.objects.values())
    assert insts == [0, 1, 2, 3] and len({o.meta["rig"]["key"] for o in sc.objects.values()}) == 1
    doc, _ = rigkit.read(tmp_path / "o.glb")
    assert len(doc["skins"]) == 4 and sum(1 for n in doc["nodes"] if n.get("name") == "hips") == 4
    assert [len(a["channels"]) for a in doc["animations"]] == [8, 4]           # (each clip moves every copy)
    assert _rest_err(sc, tmp_path / "o.glb") < 1e-5


def test_array_join_cannot_move_its_copies_on_one_skeleton(tmp_path, c3d):
    _rigged(tmp_path, c3d)
    ok, res = c3d("array character 3 1,0,0 --join")
    msg = res[-1]["message"]
    assert ok and msg.endswith("; a static mesh: one skeleton cannot move 3 copies (array without --join keeps one "
                               "per copy)"), msg
    o = c3d.load().objects["character"]
    assert o.meta["rig"] == {"bones": 3, "animations": 2, "dropped": "array --join"} and o.data.joints is None


def test_separate_and_join_keep_one_characters_skeleton(tmp_path, c3d):
    _rigged(tmp_path, c3d, hat=True)
    ok, res = c3d("move character_hat 0,0,1; join character_body character_hat --name hero; separate hero")
    assert ok, res[-1]["message"]
    sc = c3d.load()
    pieces = [o for o in sc.objects.values()]
    assert len(pieces) == 2 and all(sc.rig_of(o) is not None for o in pieces)
    assert len({(o.meta["rig"]["key"], o.meta["rig"]["inst"]) for o in pieces}) == 1
    hat = min(pieces, key=lambda o: o.data.n_faces)
    assert hat.data.n_faces == 6 and (hat.data.joints[:, 0] == 2).all()         # (the hat's own rows, on the head)
    assert c3d(f"export {tmp_path / 'o.glb'}")[0] and _rest_err(sc, tmp_path / "o.glb") < 1e-5
    ok, res = c3d("add cube rock --at 3,0,0; join hero rock")
    msg = res[-1]["message"]
    assert ok and "a static mesh: rock has no place on hero's skeleton (join only hero's own parts to keep it)" in msg
    o = c3d.load().objects["hero"]
    assert o.meta["rig"]["dropped"] == "join" and o.data.joints is None


def test_join_keeps_a_skeleton_whose_parts_have_skins_of_their_own(tmp_path, c3d):
    # A2: one skin per mesh with only the joints it uses (FBX2glTF, Assimp): the hat's skin [head], with the body
    # skin's own inverse bind matrix for the head, fits in the body's [hips, spine, head]. join dropped the skeleton
    # ('their skeletons do not match (join only the parts of one skeleton to keep it)': advice nobody could follow)
    from chimera3d import rig as RG
    src = _rigged(tmp_path, c3d, hat=True, hat_skin=0.0)
    sc = c3d.load()
    body, hat = sc.objects["character_body"], sc.objects["character_hat"]
    assert sc.rig_of(body)["skin"] != sc.rig_of(hat)["skin"] and RG.joinable(sc, [body, hat])
    ok, res = c3d("join character_body character_hat --name hero")
    assert ok and res[-1]["message"] == "join: 2 meshes -> hero (438 tris, 1 materials)", res[-1]["message"]
    sc = c3d.load()
    o = sc.objects["hero"]
    assert sc.rig_of(o) is not None and (o.meta["rig"]["skin"], o.meta["rig"]["bones"]) == (0, 3)
    assert (o.data.joints[-5:, 0] == 2).all()             # (the hat's 5 vertices, last: the head on the body's skin)
    out = tmp_path / "o.glb"
    ok, res = c3d(f"export {out}")
    assert ok and "skeleton 3 bones, 2 animations" in res[-1]["message"], res[-1]["message"]
    sdoc, srd = rigkit.read(src)
    doc, rd = rigkit.read(out)
    hat_node = next(i for i in rigkit.mesh_nodes(sdoc) if sdoc["nodes"][i]["name"] == "hat")
    for a in range(2):                                    # (the hat turns with the head in both clips)
        want = rigkit.skinned(sdoc, srd, hat_node, rigkit.pose(sdoc, srd, a, 0.5))
        got = rigkit.skinned(doc, rd, rigkit.mesh_nodes(doc)[0], rigkit.pose(doc, rd, a, 0.5))[-5:]
        assert np.abs(got - want).max() < 1e-5
    # a hat bound in another pose (its own inverse bind matrix for the head): join cannot put it on the body's skin,
    # and says what is true
    c3d("new")
    _rigged(tmp_path, c3d, hat=True, hat_skin=0.1)
    sc = c3d.load()
    assert not RG.joinable(sc, list(sc.objects.values()))
    for line in ("join character_body character_hat", "join character_hat character_body"):
        ok, res = c3d(line)
        assert ok and res[-1]["message"].endswith(
            "; a static mesh: character_hat uses another skin of character_body's skeleton, which join cannot merge "
            "(keep them apart to keep it: fit, move and scale them with all)"), res[-1]["message"]
        # (the skeleton it dropped is the one the import kept, 3 bones, in either typed order: the hat's own skin of
        # 1 bone typed first said 1)
        ok, res = c3d("info")
        assert ok and "(static: join dropped its skeleton of 3 bones and 2 animations)" in res[-1]["message"], \
            res[-1]["message"]
        assert c3d("undo")[0] and set(c3d.load().objects) == {"character_body", "character_hat"}


def test_mirror_in_place_keeps_a_rig_as_a_mirrored_transform(tmp_path, c3d):
    _rigged(tmp_path, c3d, bent=True)
    ok, res = c3d("mirror character x --no-copy")
    assert ok and "by its transform, so its skeleton and animations are kept" in res[-1]["message"]
    sc = c3d.load()
    o = sc.objects["character"]
    assert np.linalg.det(sc.world_matrix(o)[:3, :3]) < 0 and sc.rig_of(o) is not None
    assert c3d(f"export {tmp_path / 'o.glb'}")[0] and _rest_err(sc, tmp_path / "o.glb") < 1e-5


def test_unrig_makes_a_mesh_static(tmp_path, c3d):
    _rigged(tmp_path, c3d, hat=True)
    ok, res = c3d("unrig character_hat")
    assert ok and res[-1]["message"] == ("unrig character_hat: a static mesh now (its skeleton of 3 bones and 2 "
                                         "animations dropped)")
    ok, res = c3d("unrig character_hat")
    assert ok and res[-1]["message"] == ("unrig character_hat: already static (unrig dropped its skeleton of 3 bones "
                                         "and 2 animations)") and res[-1].get("changed") in (False, None)
    ok, res = c3d("add cube rock; unrig rock")
    assert ok and res[-1]["message"] == "unrig rock: rock has no skeleton (nothing to do)"
    ok, res = c3d("unskin all")
    assert ok and res[-1]["message"] == "unrig all (3 objects): 1 static mesh now (character_body)"
    ok, res = c3d("unrig all")
    assert ok and res[-1]["message"] == "unrig all: no mesh has a skeleton (nothing to do)"
    ok, res = c3d(f"fit all 1.8; ground all; decimate character_body 0.5; export {tmp_path / 'static.glb'}")
    assert ok and "skeleton" not in res[-1]["message"]
    doc, _ = rigkit.read(tmp_path / "static.glb")
    assert not doc.get("skins") and not doc.get("animations")
    assert not c3d.load().rigs or "rigs" not in __import__("json").loads(
        __import__("zipfile").ZipFile(c3d.scene_path).read("scene.json"))


def test_topology_edits_keep_a_rig_through_the_nearest_original_vertex(tmp_path, c3d):
    _rigged(tmp_path, c3d)
    before = c3d.load().objects["character"].data
    ok, res = c3d("subdivide character; cut character z 1.0 below; fill-holes character; merge character")
    assert ok, res[-1]["message"]
    sc = c3d.load()
    o = sc.objects["character"]
    assert sc.rig_of(o) is not None and o.data.n_verts != before.n_verts
    rows = {tuple(r) for r in np.hstack([before.joints, before.weights.round(6)])}
    kept = np.hstack([o.data.joints, o.data.weights.round(6)])
    assert all(tuple(r) in rows for r in kept)                       # (every row is an original vertex's)
    assert c3d(f"export {tmp_path / 'o.glb'}")[0] and _rest_err(sc, tmp_path / "o.glb") < 1e-5


def _seam_wrong(m, rings=(15,)) -> int:
    """Corners of a segmented character's faces (rigkit.segmented_glb, its seams at these rings: z = ring / 10) on
    another piece's bone: every corner of a face between two seams on that piece's bone (one seam: above it on the
    head (2), below it on the spine (1); two: on the hips (0), the spine and the head from the bottom up)."""
    zc = np.asarray(m.positions, np.float64)[m.faces][:, :, 2].mean(axis=1)
    want = np.searchsorted(np.sort(np.asarray(rings, np.float64)) / 10, zc) + 2 - len(rings)
    return int((m.joints[:, 0][m.faces] != want[:, None]).sum())


@pytest.mark.parametrize("rings", [(15,), (6,), (3, 10)], ids=["seam15", "seam6", "seams3+10"])
@pytest.mark.parametrize("uvs", [False, True])
def test_a_segmented_characters_pieces_keep_their_own_bones_through_topology_edits(tmp_path, c3d, uvs, rings):
    # A1: a rigid robot's head piece sits on its neck: two rings on one spot, one on the head bone, one on the spine.
    # An edit far from that seam (a cut 1 m below it, crop) or one that adds vertices (fill-holes, subdivide,
    # solidify) or simplifies (decimate, lowpoly) left both rings on the spine (the nearest of two vertices on one
    # spot was always the first): the head piece's rim stayed behind when its head turned. The reader skins each
    # ring by its own bone, so most seams (ring 6's, 3's and 10's; not 15's) come in a float step or a few apart:
    # still one spot (rig._spots), or subdivide --smooth put the new vertices there on the other piece's bone
    src = rigkit.segmented_glb(tmp_path / "robot.glb", uvs=uvs, ring=rings)
    assert c3d(f"import {src} robot")[0]
    m = c3d.load().objects["robot"].data
    assert _seam_wrong(m, rings) == 0
    if rings != (15,):                                 # (what these cases are for: the first seam's rings apart)
        p = np.asarray(m.positions, np.float64)
        assert 0 < np.abs(p[12 * rings[0]:12 * rings[0] + 12] - p[228:240]).max() < 1e-6
    for edit in ("cut robot z 0.5 above", "crop robot below 0.2", "fill-holes robot", "subdivide robot",
                 "subdivide robot --smooth", "solidify robot 0.01", "decimate robot 0.8", "lowpoly robot 300",
                 "cut robot z 1 both", "cut robot z 1.6 below --cap", "mirror robot x"):
        ok, res = c3d(edit)
        assert ok and "static" not in res[-1]["message"], (edit, res[-1]["message"])
        sc = c3d.load()
        for o in sc.objects.values():
            assert sc.rig_of(o) is not None and _seam_wrong(o.data, rings) == 0, (edit, o.name,
                                                                                 _seam_wrong(o.data, rings))
        if edit in ("subdivide robot", "subdivide robot --smooth", "decimate robot 0.8"):     # (and the written file)
            from chimera3d.io import load_file
            assert c3d(f"export {tmp_path / 'o.glb'} --obj robot")[0]
            assert _seam_wrong(next(iter(load_file(str(tmp_path / "o.glb")).objects.values())).data, rings) == 0, edit
        assert c3d("undo")[0]


def test_mirror_keeps_a_rig_only_where_the_copy_lies_on_the_mesh(tmp_path, c3d):
    # a symmetric mesh mirrored onto itself: every copied vertex lies on an original one, whose rows it takes; half a
    # model mirrored into a whole one: the copy lies where no vertex was (bones are not paired left and right), so
    # the rig is dropped, with a note
    _rigged(tmp_path, c3d)
    ok, res = c3d("mirror character x")
    sc = c3d.load()
    assert ok and "skeleton" not in res[-1]["message"] and sc.rig_of(sc.objects["character"]) is not None
    ok, res = c3d("cut character x 0 above; mirror character x")
    msg = res[-1]["message"]
    assert ok and "(mirror changed character too much to keep its skeleton: a static mesh now" in msg, msg
    assert c3d.load().objects["character"].meta["rig"]["dropped"] == "mirror"


def test_an_edit_that_moves_vertices_too_far_drops_the_rig_with_a_note(tmp_path):
    from chimera3d import rig as RG
    from chimera3d.io import load_file
    sc = load_file(str(rigkit.rigged_glb(tmp_path / "r.glb")), name="character")
    o = sc.objects["character"]
    tracked = RG.before(sc)
    m = o.data
    o.data = Mesh(positions=np.concatenate([m.positions, m.positions + [5, 0, 0]]),
                  faces=np.concatenate([m.faces, m.faces + m.n_verts]))         # (a copy far away: no bones there)
    notes, changed = RG.after(sc, tracked, "array --join")
    assert changed and notes == ["array --join changed character too much to keep its skeleton: a static mesh now "
                                 "(its skeleton of 3 bones and 2 animations are gone; undo brings them back)"]
    assert o.meta["rig"] == {"bones": 3, "animations": 2, "dropped": "array --join"}
    # within reach: the rows come from the nearest original vertex, exactly where nothing moved
    sc = load_file(str(rigkit.rigged_glb(tmp_path / "r.glb")), name="character")
    o = sc.objects["character"]
    tracked = RG.before(sc)
    m = o.data
    o.data = Mesh(positions=m.positions[::-1].copy(), faces=(m.n_verts - 1 - m.faces))
    assert RG.after(sc, tracked, "x") == ([], True)
    assert np.array_equal(o.data.joints, m.joints[::-1]) and np.array_equal(o.data.weights, m.weights[::-1])


def test_the_drop_note_speaks_of_one_or_several_meshes(tmp_path, c3d):
    # (plural for several meshes, and for several skeletons: never 'their skeleton ... (its skeleton ... is gone)')
    _rigged(tmp_path, c3d, hat=True)
    ok, res = c3d("solidify all 0.5")
    msg = res[-1]["message"]
    assert ok and "solidify changed character_body, character_hat too much to keep their skeleton: static meshes now " \
                  "(their skeleton of 3 bones and 2 animations are gone; undo brings them back)" in msg, msg
    assert c3d("undo")[0]
    ok, res = c3d("duplicate character_hat --offset 2,0,0; solidify all 0.5")      # (a copy: a skeleton of its own)
    msg = res[-1]["message"]
    assert ok and "character_body, character_hat, character_hat2 too much to keep their skeletons: static meshes " \
                  "now (their skeletons and animations are gone; undo brings them back)" in msg, msg
    from chimera3d import rig as RG
    from chimera3d.io import load_file
    sc = load_file(str(rigkit.rigged_glb(tmp_path / "still.glb", clips=0)), name="still")   # (no animations)
    tracked = RG.before(sc)
    o = sc.objects["still"]
    m = o.data
    o.data = Mesh(positions=np.concatenate([m.positions, m.positions + [9, 0, 0]]),
                  faces=np.concatenate([m.faces, m.faces + m.n_verts]))
    assert RG.after(sc, tracked, "array --join")[0] == [
        "array --join changed still too much to keep its skeleton: a static mesh now (its skeleton of 3 bones is gone; "
        "undo brings it back)"]


def test_a_skewing_scale_drops_the_rig_at_once_and_says_how_to_keep_it(tmp_path, c3d):
    # a skeleton's root holds no skew (an uneven scale in world axes after a turn): the command that makes one makes
    # the mesh static and says so (undo, or scale --local), so neither info nor the scene summary claim a skeleton
    # an export could not write; fit cannot take a skew out
    _rigged(tmp_path, c3d)
    ok, res = c3d("rotate character z 45; scale character 2,1,1")
    msg = res[-1]["message"]
    assert ok and msg.endswith("(scale skewed character (an uneven scale after a turn), which a skeleton cannot "
                               "follow: a static mesh now (its skeleton of 3 bones and 2 animations are gone; undo "
                               "brings them back; scale character x,y,z --local stretches it along its own axes and "
                               "keeps them))"), msg
    sc = c3d.load()
    o = sc.objects["character"]
    assert sc.rig_of(o) is None and o.meta["rig"] == {"bones": 3, "animations": 2, "dropped": "scale"}
    assert sc.describe_object(o).endswith("(static: scale dropped its skeleton of 3 bones and 2 animations)")
    ok, res = c3d(f"export {tmp_path / 'static.glb'}")
    msg = res[-1]["message"]                            # (written static, as info says it: A3, no skew note again)
    assert ok and "skew" not in msg and "skeleton 3 bones" not in msg, msg
    assert msg.endswith("note: character is static: scale dropped its skeleton of 3 bones and 2 animations"), msg
    assert c3d("undo")[0]
    ok, res = c3d(f"scale character 2,1,1 --local; export {tmp_path / 'o.glb'}")
    assert ok and "skeleton 3 bones, 2 animations" in res[-1]["message"], res[-1]["message"]
    sc = c3d.load()
    assert sc.rig_of(sc.objects["character"]) is not None and _rest_err(sc, tmp_path / "o.glb") < 1e-5
    # a turn applied into its vertices: its own axes are no longer its skeleton's, so no --local way is offered
    ok, res = c3d("rotate character z 30; apply character; scale character 1,2,1")
    msg = res[-1]["message"]
    assert ok and "(scale skewed character" in msg and "--local" not in msg, msg
    # one of a character's meshes skewed: the skeleton's root is the first mesh's, so the hat keeps it (its own
    # stretch goes into its bind pose); skewing the body (that first mesh) hands the skeleton to the hat
    c3d("new")
    _rigged(tmp_path, c3d, hat=True)
    ok, res = c3d("rotate character_hat z 45; scale character_hat 2,1,1")
    assert ok and "skew" not in res[-1]["message"], res[-1]["message"]
    ok, res = c3d("rotate character_body z 45; scale character_body 1,2,1")
    msg = res[-1]["message"]
    assert ok and "(scale skewed character_body (an uneven scale after a turn)" in msg, msg
    sc = c3d.load()
    assert sc.rig_of(sc.objects["character_body"]) is None and sc.rig_of(sc.objects["character_hat"]) is not None
    assert c3d(f"export {tmp_path / 'hat.glb'}")[0] and _rest_err(sc, tmp_path / "hat.glb") < 1e-5


def test_undo_brings_a_dropped_rig_back(tmp_path, c3d):
    _rigged(tmp_path, c3d)
    assert c3d("unrig character")[0]
    ok, res = c3d("undo")
    assert ok
    sc = c3d.load()
    assert sc.rig_of(sc.objects["character"]) is not None


def test_edits_that_move_vertices_keep_their_rows_exactly(tmp_path, c3d):
    # smooth and noise move the vertices (a new mesh, the same vertices and faces): the rows follow by index
    _rigged(tmp_path, c3d, rings=30, seg=16)
    before = c3d.load().objects["character"].data
    ok, res = c3d("smooth character; noise character 0.01; info character")
    assert ok and "  skeleton: 3 bones, 2 animations: walk, idle" in res[-1]["message"], res[-1]["message"]
    sc = c3d.load()
    m = sc.objects["character"].data
    assert sc.rig_of(sc.objects["character"]) is not None and not np.array_equal(m.positions, before.positions)
    assert np.array_equal(m.joints, before.joints) and np.array_equal(m.weights, before.weights)


def test_the_check_never_fails_the_command_it_follows(tmp_path, monkeypatch):
    # should the check itself go wrong, a rig that no longer fits its mesh becomes static (the command stands)
    from chimera3d import rig as RG
    from chimera3d.io import load_file
    sc = load_file(str(rigkit.rigged_glb(tmp_path / "r.glb")), name="character")
    tracked = RG.before(sc)
    sc.objects["character"].data.joints = None
    monkeypatch.setattr(RG, "_after", lambda *a: 1 / 0)
    notes, changed = RG.after(sc, tracked, "subdivide")
    assert changed and notes == ["subdivide: character is static now (its skeleton no longer fits it)"]
    assert sc.objects["character"].meta["rig"]["dropped"] == "subdivide"


# ---------------------------------------------------------------- bench R5: turns, sizes, stacks and the floor

RIFLE_LO, RIFLE_HI = np.array([-0.206, -0.623, -0.071]), np.array([0.032, 0.277, 0.105])


def rifle():
    """An imported rifle: geometry baked in, location 0, so its origin (0,0,0) is the grip, not the box centre."""
    return mesh_obj("rifle", box(*(RIFLE_HI - RIFLE_LO), center=(RIFLE_LO + RIFLE_HI) / 2))


TURNED_LO, TURNED_HI = np.array([-0.032, -0.277, -0.071]), np.array([0.206, 0.623, 0.105])   # 180 about z, grip kept


def test_rotate_turns_about_its_origin_when_it_lies_on_it(tmp_path):
    """T2b: all five models wrote 'rotate rifle z 180' and expected a turn about the grip (the origin), as Blender
    does; it turned about the box centre and the grip moved 0.35 m. The answer names the point now."""
    path = make_scene(tmp_path, [rifle()])
    msg = go(path, "rotate rifle z 180")
    lo, hi = wb(path, "rifle")
    assert np.allclose(lo, TURNED_LO, atol=1e-6) and np.allclose(hi, TURNED_HI, atol=1e-6)
    assert np.allclose(Scene.load(path).objects["rifle"].location, [0, 0, 0], atol=1e-9)
    assert "around its origin 0,0,0" in msg and "--about center turns it in place" in msg, msg


def test_a_shape_turns_about_its_centre_with_the_same_answer_as_before(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(2, 1, 0.5))])          # origin = centre, as add makes it
    assert go(path, "rotate rock z 90") == "rotate rock: 90 deg about z. rot 0,0,90, size 1x2x0.5m"
    ok, res = run("add cube box 1,1,2; rotate box x 90", scene=str(tmp_path / "b.c3d"))
    assert ok and res[-1]["message"] == "rotate box: 90 deg about x. rot 90,0,0, size 1x2x1m (kept on the ground)"


def test_rotate_origin_off_its_box_uses_the_centre(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("scan", box(2, 3, 1, center=(10, 0, 0.5)))])
    msg = go(path, "rotate scan z 90")
    lo, hi = wb(path, "scan")
    assert np.allclose((lo + hi) / 2, [10, 0, 0.5]) and np.allclose(hi - lo, [3, 2, 1])
    assert "around its centre 10,0,0.5" in msg and "its origin 0,0,0 is off it: --about origin" in msg, msg


@pytest.mark.parametrize("line", ["rotate rifle z 180 --about origin", "rotate rifle z 180 --about 0,0,0",
                                  "rotate rifle z 180 --about 0 0 0", "rotate rifle --about 0 0 0 z 180",
                                  "rotate rifle z 180 about=origin", "rotate rifle z 180 around the origin",
                                  "rotate rifle z 180 --about the origin", "rotate rifle z 180 --about its own origin",
                                  "rotate rifle z 180 about its pivot", "rotate rifle 180 --about world",
                                  "rotate rifle --about 0 0 0 180", "rotate rifle z --about 0 0 0 180",
                                  # --pivot and --around are read as --about (registry.OPTION_READS)
                                  "rotate rifle z 180 --pivot origin", "rotate rifle z 180 --around origin",
                                  "rotate rifle z 180 pivot=origin", "rotate rifle z 180 --pivot 0 0 0"])
def test_rotate_about_forms(tmp_path, line):
    """T2a: the ways a model names the point a turn goes around (--about takes up to 3 numbers typed apart)."""
    path = make_scene(tmp_path, [rifle()])
    msg = go(path, line)
    lo, hi = wb(path, "rifle")
    assert np.allclose(lo, TURNED_LO, atol=1e-6) and np.allclose(hi, TURNED_HI, atol=1e-6), (line, msg)
    assert "around" in msg and "0,0,0" in msg


@pytest.mark.parametrize("line", ["rotate rifle z 180 --about center", "rotate rifle z 180 in place",
                                  "rotate rifle z 180 around its centre", "rotate rifle z 180 --about middle"])
def test_rotate_about_center_turns_it_in_place_and_says_where_the_origin_went(tmp_path, line):
    path = make_scene(tmp_path, [rifle()])
    msg = go(path, line)
    lo, hi = wb(path, "rifle")
    assert np.allclose(lo, RIFLE_LO, atol=1e-6) and np.allclose(hi, RIFLE_HI, atol=1e-6)
    assert np.allclose(Scene.load(path).objects["rifle"].location, [-0.174, -0.346, 0], atol=1e-6)
    assert "around its centre -0.087,-0.17,0.017" in msg and "its origin moved to -0.17,-0.35,0" in msg, msg


@pytest.mark.parametrize("line,turn,centre", [
    ("rotate rock --about 0 0 0 90", "90 deg about z around 0,0,0.", [0, 5, 2]),
    ("rotate rock z --about 0 0 0 90", "90 deg about z around 0,0,0.", [0, 5, 2]),
    ("rotate rock 45 --about 1 2 0", "45 deg about z around 1,2,0.", None),
    ("rotate rock z 90 --about 1 2 3", "90 deg about z around 1,2,3.", [3, 6, 2]),
    ("rotate rock --about 1 2 3 z 90", "90 deg about z around 1,2,3.", [3, 6, 2])])
def test_rotate_about_a_point_typed_apart(tmp_path, line, turn, centre):
    """Review F4: '--about 0 0 0 90' turned 0 degrees around 0,0,90. --about now takes up to 3 numbers typed apart
    (Arg.numbers), so the point is kept whole and the rest is the turn."""
    path = make_scene(tmp_path, [mesh_obj("rock", box(2, 1, 0.5), location=(5, 0, 2))])
    msg = go(path, line)
    assert msg.startswith(f"rotate rock: {turn}"), msg
    if centre is not None:
        lo, hi = wb(path, "rock")
        assert np.allclose((lo + hi) / 2, centre, atol=1e-9), msg


def test_rotate_about_a_point_typed_apart_is_kept_whole(tmp_path):
    """rotate's --about takes up to 3 numbers typed apart (Arg.numbers), so the lines that used to read two ways
    (the point's last number or the angle?) read as typed; a point with no turn gets rotate's own line with the
    point kept (registry Command.missing: integration review F9, not the parser's example without it); a turn it
    can't read, the turn's own error."""
    path = make_scene(tmp_path, [mesh_obj("rock", box(2, 1, 0.5), location=(5, 0, 2))])
    assert go(path, "rotate rock --about 1 2 0 45").startswith("rotate rock: 45 deg about z around 1,2,0.")
    assert go(path, "undo")
    assert go(path, "rotate rock 45 --about 1 2 3").startswith("rotate rock: 45 deg about z around 1,2,3.")
    assert go(path, "undo")
    assert "give the turn too, like: rotate rock z 90 --about 0,0,0" in fail(path, "rotate rock --about 0 0 0")
    for line, want in (("rotate rock --about 0,0,0", "0,0,0 is the point to turn around; give the turn too, like: "
                                                     "rotate rock z 90 --about 0,0,0"),
                       ("rotate rock --about origin", "origin is the point to turn around; give the turn too, like: "
                                                      "rotate rock z 90 --about origin"),
                       ("rotate rock --pivot 1 2 3", "like: rotate rock z 90 --about 1,2,3"),
                       ("rotate rock --degrees 45 --about 1 2 3", "like: rotate rock z 45 --about 1,2,3"),
                       ("rotate rock 0 0 --about 0", "like: rotate rock z 90 --about 0,0,0")):
        msg = fail(path, line)
        assert msg.endswith(want), (line, msg)
    assert "missing <axis>" in fail(path, "rotate rock")                 # (no point: the parser's own line)
    assert "can't read 'sideways'" in fail(path, "rotate rock sideways --about 1 2 3")    # the turn's own error
    assert "can't read --about '1 2'" in fail(path, "rotate rock z 90 --about 1 2")       # (two numbers: no point)
    assert Scene.load(path).objects["rock"].rotation == (0.0, 0.0, 0.0)
    assert go(path, "rotate rock 45 --about 1,2,3").startswith("rotate rock: 45 deg about z around 1,2,3.")


def test_rotate_pivot_words_never_take_an_axis_or_euler_degrees(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rock", box(2, 1, 0.5))])
    go(path, "rotate rock 90 around z")
    go(path, "rotate rock about 0 0 90")                # x,y,z degrees, as before
    assert np.allclose(Scene.load(path).objects["rock"].rotation, [0, 0, 180])
    go(path, "rotate rock 90 degrees about the z axis")
    assert np.allclose(Scene.load(path).objects["rock"].rotation, [0, 0, -90])


def test_rotate_about_another_object_orbits_it(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("earth", box()), mesh_obj("moon", box(0.2, 0.2, 0.2), location=(2, 0, 0))])
    msg = go(path, "rotate moon z 90 --about earth")
    lo, hi = wb(path, "moon")
    assert np.allclose((lo + hi) / 2, [0, 2, 0], atol=1e-6) and "around earth's centre 0,0,0" in msg, msg
    go(path, "rotate moon z 90 around earth")
    lo, hi = wb(path, "moon")
    assert np.allclose((lo + hi) / 2, [-2, 0, 0], atol=1e-6)


def test_rotate_all_about_one_of_them_orbits_the_rest(tmp_path):
    """Review F11: 'rotate all z 90 --about earth' turned the group about its box centre; earth turns in place
    now and the rest orbit it."""
    path = make_scene(tmp_path, [mesh_obj("earth", box(center=(0, 0, 0.5))),
                                 mesh_obj("moon", box(0.2, 0.2, 0.2), location=(2, 0, 0.5)),
                                 mesh_obj("sat", box(0.2, 0.2, 0.2), location=(0, 3, 0.5))])
    msg = go(path, "rotate all z 90 --about earth")
    assert msg.startswith("rotate all (3 objects): 90 deg about z. around earth's centre 0,0,0.5,"), msg
    for n, c in (("earth", [0, 0, 0.5]), ("moon", [0, 2, 0.5]), ("sat", [-3, 0, 0.5])):
        lo, hi = wb(path, n)
        assert np.allclose((lo + hi) / 2, c, atol=1e-9), n
    assert "around its centre 0,0,0.5" in go(path, "rotate earth z 90 --about earth")     # itself: in place


def test_rotate_all_about_origin_turns_each_in_place(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("a", box(1, 3, 1), location=(2, 0, 0.5)),
                                 mesh_obj("b", box(1, 3, 1), location=(-2, 0, 0.5))])
    msg = go(path, "rotate all z 90 --about origin")
    for n, x in (("a", 2), ("b", -2)):
        lo, hi = wb(path, n)
        assert np.allclose((lo + hi) / 2, [x, 0, 0.5]) and np.allclose(hi - lo, [3, 1, 1])
    assert "each around its own origin" in msg
    go(path, "rotate all z 90 --about 0,0,0")            # the group about one point
    lo, hi = wb(path, "a")
    assert np.allclose((lo + hi) / 2, [0, 2, 0.5], atol=1e-6)


def test_rotate_explicit_pivot_does_not_reground(tmp_path):
    """A named point stays put; a default turn keeps a grounded post on the floor as before."""
    path = make_scene(tmp_path, [mesh_obj("post", box(1, 1, 3, center=(0, 0, 1.5)))])
    msg = go(path, "rotate post x 90 --about origin")
    lo, hi = wb(path, "post")
    assert np.allclose(Scene.load(path).objects["post"].location, [0, 0, 0]) and np.isclose(lo[2], -0.5)
    assert "bottom z=-0.5 is under the floor: ground post stands it on it" in msg, msg
    path = make_scene(tmp_path / "b", [mesh_obj("post", box(1, 1, 3, center=(0, 0, 1.5)))])
    msg = go(path, "rotate post x 90")
    lo, hi = wb(path, "post")
    assert abs(lo[2]) < 1e-9 and np.allclose(hi - lo, [1, 3, 1]) and "kept on the ground" in msg, msg


def test_bad_about_says_what_to_type(tmp_path):
    path = make_scene(tmp_path, [rifle()])
    msg = fail(path, "rotate rifle z 180 --about grip")
    assert "--about 'grip'" in msg and "rotate rifle z 180 --about origin" in msg, msg
    assert "rotate rifle z 90" in fail(path, "rotate rifle sideways --about origin")


def test_face_and_upaxis_keep_a_props_origin(tmp_path):
    path = make_scene(tmp_path, [rifle()])
    msg = go(path, "face rifle y")
    assert np.allclose(Scene.load(path).objects["rifle"].location, [0, 0, 0], atol=1e-9)
    assert "turned 180 about z around its origin 0,0,0" in msg, msg


def test_default_pivot_rule():
    from chimera3d.ops.transform import default_pivot, world_bounds
    sc = Scene()
    r = sc.add(rifle())
    p, kind = default_pivot(sc, [r], world_bounds(sc, [r]))
    assert kind == "origin" and np.allclose(p, 0)
    near = sc.add(mesh_obj("near", box(1, 1, 1), location=(5, 0, 0.004)))       # 4 mm off: the centre (1% = 1 cm)
    assert default_pivot(sc, [near], world_bounds(sc, [near]))[1] == "centre"
    p, kind = default_pivot(sc, [r, near], world_bounds(sc, [r, near]))          # several: their box centre
    assert kind == "centre"


# ---------------------------------------------------------------- size

def test_size_sets_each_side_in_metres(c3d):
    """T6: the fence's rail in one step (qwen3.8 took four relative scales, and the guard refused the fourth)."""
    ok, res = c3d("add cube rail 0.1; size rail 2.5,0.1,0.1")
    msg = res[-1]["message"]
    sc = c3d.load()
    lo, hi = sc.bounds("rail")
    assert ok and np.allclose(hi - lo, [2.5, 0.1, 0.1]) and abs(lo[2]) < 1e-9
    assert msg == "size rail: 2.5x0.1x0.1m (was 0.1x0.1x0.1m; kept on the ground)", msg


@pytest.mark.parametrize("dims,want", [("2.5 0.1 0.1", [2.5, 0.1, 0.1]), ("2.5x0.1x0.1", [2.5, 0.1, 0.1]),
                                       ("2.5 x 0.1 x 0.1", [2.5, 0.1, 0.1]), ("2.5 by 0.1 by 0.1", [2.5, 0.1, 0.1]),
                                       ("x=2.5 y=0.1 z=0.1", [2.5, 0.1, 0.1]), ("x2.5 y0.1 z0.1", [2.5, 0.1, 0.1]),
                                       ("250cm,10cm,10cm", [2.5, 0.1, 0.1]), ("250 cm 10 cm 10 cm", [2.5, 0.1, 0.1]),
                                       ("x 2.5", [2.5, 0.2, 0.1]), ("2.5,-,-", [2.5, 0.2, 0.1]),
                                       ("width 2.5 depth 0.5", [2.5, 0.5, 0.1]), ("2 tall", [1, 0.2, 2]),
                                       ("height 2", [1, 0.2, 2]), ("length 2.5", [2.5, 0.2, 0.1]),
                                       ("2", [2, 0.4, 0.2]), ("0,5", [0.5, 0.1, 0.05]), ("0.1,1", [0.1, 0.1, 1]),
                                       # review F3: a unit typed once after the last number counts for each
                                       ("120 x 60 x 75 cm", [1.2, 0.6, 0.75]), ("250x10x10cm", [2.5, 0.1, 0.1]),
                                       ("250x10x10 cm", [2.5, 0.1, 0.1]),
                                       ("2500x100x100mm", [2.5, 0.1, 0.1]), ("120,60,75cm", [1.2, 0.6, 0.75]),
                                       ("250 cm x 10 cm x 10 cm", [2.5, 0.1, 0.1]), ("0,5m", [0.5, 0.1, 0.05]),
                                       ("z 0.1 x 2.5 y 0.1", [2.5, 0.1, 0.1]),
                                       # review F9: a length with other sides; with a width, the two level sides
                                       ("length 2.5 width 0.1 height 0.1", [2.5, 0.1, 0.1]),
                                       ("2.5 long, 0.1 wide, 0.1 tall", [2.5, 0.1, 0.1]),
                                       ("2.5m long 10cm wide 10cm high", [2.5, 0.1, 0.1]),
                                       ("length 2.5 height 0.3", [2.5, 0.2, 0.3])])
def test_size_forms(tmp_path, dims, want):
    path = make_scene(tmp_path, [mesh_obj("rail", box(1, 0.2, 0.1, center=(0, 0, 0.05)))])
    go(path, f"size rail {dims}")
    lo, hi = wb(path, "rail")
    assert np.allclose(hi - lo, want), (dims, hi - lo)
    assert abs(lo[2]) < 1e-9                                  # it stood on the floor: it still does


def test_size_length_and_width_keep_a_rail_running_its_way(tmp_path):
    """'length 2.5 width 0.1' on a rail along y sets y 2.5 and x 0.1 (it does not turn it); a length with its
    level sides taken, or with a width and a depth, can't be read."""
    path = make_scene(tmp_path, [mesh_obj("rail", box(0.2, 1, 0.1, center=(0, 0, 0.05)))])
    msg = go(path, "size rail length 2.5 width 0.1 height 0.1")
    lo, hi = wb(path, "rail")
    assert np.allclose(hi - lo, [0.1, 2.5, 0.1]) and msg.startswith("size rail: 0.1x2.5x0.1m (was 0.2x1x0.1m"), msg
    assert "size rail 2.5,0.1,0.1" in fail(path, "size rail length 2 width 1 depth 0.5")
    assert "size rail 2.5,0.1,0.1" in fail(path, "size rail length 2 x 1 y 1 z 1")


def test_size_answers_say_what_was_kept(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rail", box(1, 0.1, 0.1, center=(0, 0, 0.05)), meta={"shape": {
        "kind": "cube", "axis": [0, 0, 1]}})])
    assert go(path, "size rail x 2.5") == "size rail: 2.5x0.1x0.1m (y and z kept; was 1x0.1x0.1m; kept on the ground)"
    msg = go(path, "size rail 5")
    assert msg == "size rail: 5x0.2x0.2m, its longest side 5m in proportion (x2; kept on the ground)", msg


def test_size_on_a_flat_plane(c3d):
    """Final review B7: the slab line added a second object ('add cube slab ...') beside the plane, and --onto floor
    kept standing parts on the plane inside the slab. The line replaces the plane, as add's flat note does, where it
    is and in its colour; it ends the answer."""
    ok, res = c3d("add plane floor 1; size floor 4,4")
    assert ok and res[-1]["message"].startswith("size floor: 4x4x0m")
    ok, res = c3d("size floor 4,4,0.1")
    msg = res[-1]["message"]
    assert ok and msg.endswith("; z kept: floor is flat, with no thickness to set; for a slab: delete floor; add cube "
                               "floor 4,4,0.1)"), msg
    ok, res = c3d("delete floor; add cube floor 4,4,0.1; add sphere ball 0.6 --onto floor")
    sc = c3d.load()
    assert ok and list(sc.objects) == ["floor", "ball"] and np.isclose(sc.bounds("ball")[0][2], 0.1)
    ok, res = c3d("new; add plane poster 1 --upright --at 0,-0.1,0.5 --color red; size poster 1,0.02,0.7")
    msg = res[-1]["message"]
    line = "delete poster; add cube poster 1,0.02,0.7 --at 0,-0.1,0.65 --color #e01b24"
    assert ok and msg.endswith(f"; for a slab: {line})"), msg
    ok, res = c3d(line)
    sc = c3d.load()
    lo, hi = sc.bounds("poster")
    assert ok and list(sc.objects) == ["poster"] and np.allclose(lo, [-0.5, -0.11, 0.65]) and \
        np.allclose(hi, [0.5, -0.09, 1.35]), (lo, hi)


def _offered_line(msg):
    """The line a flat object's size answer ends with: after 'thick: ' (solidify) or 'for a slab: '."""
    return msg.rstrip(")").split("thick: " if "thick: " in msg else "for a slab: ", 1)[1]


def test_size_gives_a_flat_object_its_thickness_and_keeps_what_it_is(c3d, tmp_path):
    """Final review of B7: the slab line 'delete X; add cube X ...' was offered for any flat object: a gold disc came
    back a matte square box, a logo from a file a 12-triangle box, a textured poster lost its picture. Only a plain
    plane or grid add made (one colour or none, square to the world, no parent or children) is replaced by a cube;
    any other mesh keeps its outline, look and place: solidify, growing away from the floor or from what holds it
    (CM7: solidify measures world metres, so a stretched one needs no 'apply' first). A shelf with a box on it grows
    down."""
    from PIL import Image
    ok, res = c3d("add disc plate 1; material plate gold; size plate 1,1,0.05")
    msg = res[-1]["message"]
    assert ok and msg.endswith("; z kept: plate is flat, with no thickness to set; to make it 0.05m thick: solidify "
                               "plate -0.05)"), msg
    ok, res = c3d(_offered_line(msg))
    sc = c3d.load()
    lo, hi = sc.bounds("plate")
    p = sc.objects["plate"]
    assert ok and np.allclose(lo, [-0.5, -0.5, 0]) and np.allclose(hi, [0.5, 0.5, 0.05]) and p.data.n_faces > 32
    assert sc.materials[p.materials[0]].preset == "gold" and sc.objects["plate"].meta["shape"]["kind"] == "disc"
    Image.fromarray(np.full((8, 8, 3), 200, np.uint8)).save(tmp_path / "pic.png")
    ok, res = c3d(f"new; add plane poster 1 --upright --at 0,-0.1,0.5; texture poster {tmp_path / 'pic.png'}; "
                  f"size poster 1,0.02,0.7")
    msg = res[-1]["message"]
    assert ok and msg.endswith("to make it 0.02m thick: solidify poster 0.02)"), msg     # (scale 1,1,0.7: no apply)
    ok, res = c3d(_offered_line(msg))
    sc = c3d.load()
    lo, hi = sc.bounds("poster")
    assert ok and np.allclose(hi - lo, [1, 0.02, 0.7]) and np.isclose(lo[1], -0.1) and np.isclose(lo[2], 0.65)
    assert sc.materials[sc.objects["poster"].materials[0]].texture
    ok, res = c3d("new; add plane shelf 1 --at 0,0,1; add cube box 0.2 --onto shelf; size shelf 1,1,0.05")
    line = _offered_line(res[-1]["message"])
    assert ok and line == "delete shelf; add cube shelf 1,1,0.05 --at 0,0,0.95", res[-1]["message"]
    ok, res = c3d(line)
    assert ok and np.isclose(c3d.load().bounds("shelf")[1][2], 1.0)    # (its top stays under the box)
    quad = Mesh(positions=np.array([[-0.5, 0, 1], [0.5, 0, 1], [0.5, 0, 2], [-0.5, 0, 2]], float),
                faces=np.array([[0, 1, 2], [0, 2, 3]]))                  # a sign from a file, facing -y
    path = make_scene(tmp_path / "f", [mesh_obj("logo", quad)])
    msg = go(path, "size logo 1,0.02,1")
    assert _offered_line(msg) == "solidify logo 0.02", msg               # (behind the side it shows)
    go(path, "solidify logo 0.02")
    lo, hi = wb(path, "logo")
    assert np.allclose(lo, [-0.5, 0, 1]) and np.allclose(hi, [0.5, 0.02, 2]) and Scene.load(path).objects[
        "logo"].data.n_faces == 12
    pts = Points(positions=np.array([[x, y, 0.0] for x in range(3) for y in range(3)], float))
    path = make_scene(tmp_path / "p", [Obj(name="scan", kind="points", data=pts)])
    msg = go(path, "size scan 2,2,0.1")                               # (a point cloud: the fact, no line)
    assert msg.endswith("z kept: scan is flat, with no thickness to set)") and "delete" not in msg, msg


@pytest.mark.parametrize("line,want", [
    ("size rail --x 2.5 --y 0.1 --z 0.3", [2.5, 0.1, 0.3]), ("size rail --width 2.5", [2.5, 0.2, 0.1]),
    ("size rail --height 0.3", [1, 0.2, 0.3]), ("size rail --depth 0.5", [1, 0.5, 0.1]),
    ("size rail --length 2.5", [2.5, 0.2, 0.1]), ("size rail --x=2.5", [2.5, 0.2, 0.1]),
    ("size rail --size 2.5,0.1,0.3", [2.5, 0.1, 0.3]), ("size rail --size 2.5 0.1 0.3", [2.5, 0.1, 0.3]),
    ("size rail size=2.5,0.1,0.3", [2.5, 0.1, 0.3]), ("size rail --dimensions 2.5,0.1,0.3", [2.5, 0.1, 0.3]),
    ("size rail to 2.5,0.1,0.3", [2.5, 0.1, 0.3]), ("size rail height=0.3", [1, 0.2, 0.3]),
    ("size rail x=2.5 y=0.1 z=0.3", [2.5, 0.1, 0.3]), ("size rail x 2.5 --height 0.3", [2.5, 0.2, 0.3]),
    ("size rail --length 2.5 --width 0.1 --height 0.3", [2.5, 0.1, 0.3])])
def test_size_reads_the_option_forms_add_reads(tmp_path, line, want):
    """Final review E11/B10: size refused the option spellings add reads (--x --y --z --width --depth --height
    --length --size) with a bare 'unknown option', and 'to 2.5,0.1,0.1'. They read as the same words in its dims;
    its usage still reads 'size <obj> <dims>' (the flags are never listed)."""
    path = make_scene(tmp_path, [mesh_obj("rail", box(1, 0.2, 0.1, center=(0, 0, 0.05)))])
    go(path, line)
    lo, hi = wb(path, "rail")
    assert np.allclose(hi - lo, want) and abs(lo[2]) < 1e-9, (line, hi - lo)


def test_size_with_no_sides_gives_the_line_for_its_size_now(tmp_path):
    from chimera3d import registry as R
    path = make_scene(tmp_path, [mesh_obj("rail", box(1, 0.2, 0.1, center=(0, 0, 0.05)))])
    msg = fail(path, "size rail")
    assert msg.endswith("size: give its sides in metres: size rail 1,0.2,0.1 is its size now (change the numbers), or "
                        "one side: size rail x 1"), msg
    assert R.COMMANDS["size"].usage() == "size <obj> <dims>" and "--x" not in R.COMMANDS["size"].help()
    assert "--radius" not in R.COMMANDS["size"].help()
    go(path, "size rail 1,0.2,0.1")                                    # (the line runs as written)


@pytest.mark.parametrize("line,want", [
    ("size rail --x 2.5 0.1 0.1", "size: '--x 2.5' names a side and '0.1 0.1' none. Just that: size rail x 2.5. All "
                                  "three: size rail 1,0.2,0.1 is its size now (change the numbers)"),
    ("size rail 2.5 --x 0.1", "size: '--x 0.1' names a side and '2.5' none. Just that: size rail x 0.1. All three: "
                              "size rail 1,0.2,0.1 is its size now (change the numbers)"),
    ("size rail --size 2.5,0.1,0.1 --height 3", "size: '--height 3' names a side and '--size 2.5,0.1,0.1' none. Just "
                                                "that: size rail height 3. All three: size rail 1,0.2,0.1 is its size "
                                                "now (change the numbers)")])
def test_size_never_reads_a_side_flag_next_to_plain_numbers(tmp_path, line, want):
    """Final review of E11: the side flags were joined after the numbers ('0.1 0.1 x 2.5'), and the lone x read as
    'by': 'size rail --x 2.5 0.1 0.1' made a 0.1x0.1x2.5 post, 'size rail 2.5 --x 0.1' a 2.5x2.5x0.1 slab, both
    without a word. A side by name with plain numbers is refused with both lines; sides by name on both sides of a
    flag still read ('x 2.5 --height 0.3', test_size_reads_the_option_forms_add_reads)."""
    path = make_scene(tmp_path, [mesh_obj("rail", box(1, 0.2, 0.1, center=(0, 0, 0.05)))])
    msg = fail(path, line)
    assert msg.endswith(want), msg
    lo, hi = wb(path, "rail")
    assert np.allclose(hi - lo, [1, 0.2, 0.1])


def test_size_with_the_object_left_out_names_the_objects_never_all(tmp_path):
    """Final review of E11: dims became optional for the hidden flags, so 'size 2.5,0.1,0.1' (object left out, two
    objects) no longer failed in the parser: the lookup did, with 'for all of them: size all', a line that fails as
    written, and whose filled form 'size all 2.5,0.1,0.1' makes every object a 2.5 m stick. It says which objects
    there are, with the sides after the first one, as scale's line does; 'size all' with no sides gives one object's
    line, never 'size all 1,1,1'."""
    path = make_scene(tmp_path, [mesh_obj("rail", box(1, 0.2, 0.1, center=(0, 0, 0.05))),
                                 mesh_obj("ball", box(0.5, 0.5, 0.5, center=(2, 0, 0.25)))])
    msg = fail(path, "size 2.5,0.1,0.1")
    assert msg.endswith("size: which object? '2.5,0.1,0.1' is not one. objects: rail, ball. put it first, like: size "
                        "rail 2.5,0.1,0.1"), msg
    msg = fail(path, "size x 2.5")
    assert msg.endswith("put it first, like: size rail x 2.5") and "size all" not in msg, msg
    msg = fail(path, "size 2 ball")                                   # (the object after the sides)
    assert msg.endswith("size: which object? '2' is not one. objects: rail, ball. put it first, like: size ball 2"), \
        msg
    msg = fail(path, "size all")
    assert msg.endswith("size: give the sides in metres after one object's name: size rail 1,0.2,0.1 is rail's size "
                        "now (change the numbers). objects: rail, ball") and "size all" not in msg, msg
    msg = fail(path, "size rial 2")                                   # (a near name: the lookup's own words)
    assert "did you mean rail" in msg, msg
    go(path, "size rail 2.5,0.1,0.1")


@pytest.mark.parametrize("line,want", [
    ("size ball --thickness 0.1", "size ball 1,1,1 (its size now: change the numbers) or one side: size ball z 0.1"),
    ("size ball --thick 0.1", "size ball 1,1,1 (its size now: change the numbers) or one side: size ball z 0.1"),
    ("size rail --thickness 0.05", "size rail 1,0.2,0.1 (its size now: change the numbers) or one side: size rail z "
                                   "0.05"),
    ("size poster --thick 0.05", "size poster 2,0.02,1 (its size now: change the numbers) or one side: size poster y "
                                 "0.05"),
    ("size ball --tall 2", "size ball 1,1,1 (its size now: change the numbers) or one side: size ball z 2"),
    ("size ball --hight 2", "size ball 1,1,1 (its size now: change the numbers) or one side: size ball z 2"),
    ("size ball --wide 2", "size ball 1,1,1 (its size now: change the numbers) or one side: size ball x 2"),
    ("size ball --lenght 2", "size ball 1,1,1 (its size now: change the numbers) or one side: size ball length 2"),
    ("size ball --thickness=10cm", "or one side: size ball z 0.1"),
    ("size ball --to 2", "size ball 1,1,1 (its size now: change the numbers) or one side: size ball x 1"),
])
def test_cm6_size_unknown_options_end_with_its_size_now(tmp_path, line, want):
    """CM6: size answered --thickness, --thick, --lenght, --hight, --tall, --wide and --to with a bare 'unknown option
    ... usage: size <obj> <dims>'. Its own words (registry Command.unknown) end with its size now and one side, read
    from the option where it is plain, with the number typed; both lines run as written."""
    path = make_scene(tmp_path, [mesh_obj("ball", box(1, 1, 1, center=(0, 0, 0.5))),
                                 mesh_obj("rail", box(1, 0.2, 0.1, center=(3, 0, 0.05))),
                                 mesh_obj("poster", box(2, 0.02, 1, center=(-3, 0, 0.5)))])
    msg = fail(path, line)
    key = line.split()[2].split("=")[0]
    assert msg.startswith(f"error: size: unknown option {key}. like: ") and msg.endswith(want), msg
    go(path, msg.split("like: ", 1)[1].split(" (its size now", 1)[0])       # (both lines run as written)
    go(path, msg.rsplit("one side: ", 1)[1])


def test_cm6_size_never_offers_size_all_for_an_unknown_object(tmp_path):
    """CM6: 'size chiar 2' offered 'for all of them: size all 2' (every object the same sides) and 'size 2 rail ball'
    'size all rail ball', which fails: size has no 'all' hint (registry Command.all_hint); scale keeps its own."""
    path = make_scene(tmp_path, [mesh_obj("rail", box(1, 0.2, 0.1, center=(0, 0, 0.05))),
                                 mesh_obj("ball", box(0.5, 0.5, 0.5, center=(2, 0, 0.25)))])
    for line in ("size chiar 2", "size 2 rail ball"):
        msg = fail(path, line)
        assert "no object named" in msg and "for all of them" not in msg and "size all" not in msg, msg
    assert fail(path, "scale chiar 2").endswith("for all of them: scale all 2")


@pytest.mark.parametrize("setup,line,tail,size", [
    ("add plane poster 2 --upright --at 0,0,1", "size poster --thickness 0.05",
     "; for a slab: delete poster; add cube poster 2,0.05,2 --at 0,0,1", (2, 0.05, 2)),
    ("add plane floor 4", "size floor --thick 0.1", "; for a slab: delete floor; add cube floor 4,4,0.1", (4, 4, 0.1)),
    ("add disc plate 1; material plate gold", "size plate --thickness 0.05",
     "; to make it 0.05m thick: solidify plate -0.05", (1, 1, 0.05)),
    ("add plane floor 4", "size floor --thick 0", "like: size floor 4,4,0 (its size now: change the numbers)", None),
    ("add sphere ball 1", "size ball --thickness 0", "or one side: size ball z 1", (1, 1, 1)),
    ("add sphere ball 1", "size ball --thickness -0.1", "or one side: size ball z 1", (1, 1, 1)),
])
def test_f11_size_hint_on_a_flat_side_or_a_side_not_above_0(c3d, setup, line, tail, size):
    """Review F11: on a flat poster '--thickness 0.05' offered 'size poster y 0.05', which runs and leaves it flat (size
    keeps a flat side flat), and '--thickness 0' or -0.1 offered 'size ball z 0', which fails. A flat side gets the line
    size's own flat note gives (a slab or solidify); a side of 0 m or less is never offered: the side as it is now. Each
    line offered runs and makes what it says."""
    assert c3d(setup)[0]
    ok, res = c3d(line)
    msg = res[-1]["message"]
    assert not ok and msg.startswith(f"error: size: unknown option {line.split()[2]}. like: "), msg
    assert msg.endswith(tail), msg
    if size is not None:
        offered = next(msg.rsplit(m, 1)[1] for m in ("; for a slab: ", "thick: ", "one side: ") if m in msg)
        ok, res = c3d(offered)
        lo, hi = c3d.load().bounds(line.split()[1])
        assert ok and np.allclose(hi - lo, size, atol=1e-6), (offered, res[-1]["message"], hi - lo)


def test_size_takes_a_radius_as_add_does(c3d):
    """Final review of E11: 'size ball --radius 0.5' answered 'did you mean --dims?', and --dims 0.5 makes a ball
    0.5 m across, half of it (the radius-for-size mix-up behind RM3's snowman). --radius and --diameter (hidden,
    as add reads them) set a round part's sides across: a ball's three, a cylinder's or a disc's two across its axis
    as it stands; a box has no radius."""
    ok, res = c3d("add sphere ball 0.5; add cylinder pole 0.2,1 --at 2,0,0; add cylinder log 0.3,2 --at 5,0,0; "
                  "rotate log y 90; add torus ring 0.3 --upright --at 0,3,0; add cube box 1 --at 0,6,0")
    assert ok, res[-1]["message"]
    for line, name, want in [("size ball --radius 0.5", "ball", [1, 1, 1]),
                             ("size pole --radius 0.05 --height 2", "pole", [0.1, 0.1, 2]),
                             ("size log --diameter 0.5", "log", [2, 0.5, 0.5]),
                             ("size ring --radius 0.25", "ring", [0.5, 0.06, 0.5])]:
        ok, res = c3d(line)
        lo, hi = c3d.load().bounds(name)
        assert ok and np.allclose(hi - lo, want, atol=1e-6), (line, res[-1]["message"], hi - lo)
    ok, res = c3d("size box --radius 0.5")
    assert not ok and res[-1]["message"].endswith("size: box is not round, so it has no radius: size box 1,1,1 is its "
                                                  "size now (change the numbers)"), res[-1]["message"]


def test_size_two_numbers_on_a_standing_flat_object(c3d):
    """Review F8: two numbers are a flat object's two sides, whichever way it is flat (a standing poster: x and z;
    a wall turned to face x: y and z), never a width copied onto its flat side (with a slab tip 2,2,1)."""
    ok, res = c3d("add plane poster 1; rotate poster x 90; size poster 2,1")
    msg = res[-1]["message"]
    lo, hi = c3d.load().bounds("poster")
    assert ok and np.allclose(hi - lo, [2, 0, 1], atol=1e-9) and msg == "size poster: 2x0x1m (was 1x0x1m; kept on " \
        "the ground)", msg
    ok, res = c3d("add plane wall 1; rotate wall y 90; size wall 2,3")
    lo, hi = c3d.load().bounds("wall")
    assert ok and np.allclose(hi - lo, [0, 2, 3], atol=1e-9) and "slab" not in res[-1]["message"]


def test_size_errors_say_what_to_type(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("rail", box(1, 0.1, 0.1))])
    assert "To keep a side, type -: size rail 2.5,-,0.1" in fail(path, "size rail 2.5,0,0.1")
    assert "To mirror it: scale rail -1,1,1" in fail(path, "size rail -2,0.1,0.1")
    msg = fail(path, "size rail big")
    assert "size rail 2.5,0.1,0.1" in msg and "size rail x 2.5" in msg and "size rail 2" in msg, msg
    assert "scale rail 2" in fail(path, "size rail 2x")
    assert "scale rail 0.5" in fail(path, "size rail 50%")
    assert "can not be 0 m" in fail(path, "size rail 0")
    assert "is a mesh" not in fail(path, "size rail")                 # (the parser's: missing <dims>)
    # review F7: one side given as 0 has no other side to keep: its size now, not the no-op 'size rail -,-,-'
    msg = fail(path, "size rail x 0")
    assert msg.endswith("A side takes metres above 0: size rail x 1 is its x now (change the number)"), msg
    assert "size rail z 0.1 is its z now" in fail(path, "size rail height 0")
    assert "To keep a side, type -: size rail -,-,0.5" in fail(path, "size rail x 0 z 0.5")
    lo, hi = wb(path, "rail")
    assert np.allclose(hi - lo, [1, 0.1, 0.1])                         # nothing changed


def test_size_floating_object_scales_about_its_centre(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("lamp", box(1, 1, 1, center=(1, 2, 3)))])
    go(path, "size lamp 2,1,0.5")
    lo, hi = wb(path, "lamp")
    assert np.allclose((lo + hi) / 2, [1, 2, 3]) and np.allclose(hi - lo, [2, 1, 0.5])


def test_size_says_when_the_bottom_stays_under_the_floor(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("fig", box(1, 1, 1))])               # centred on 0,0,0: half under it
    msg = go(path, "size fig 1,1,2")
    assert "bottom z=-1 is under the floor: ground fig stands it on it" in msg, msg


def test_size_all_sets_each_object(tmp_path):
    path = make_scene(tmp_path, [mesh_obj(f"post{i}", box(0.2, 0.2, 0.5, center=(i, 0, 0.25))) for i in range(3)])
    msg = go(path, "size all 0.1,0.1,1")
    assert msg == "size all: 3 objects, each 0.1x0.1x1m", msg
    for i in range(3):
        lo, hi = wb(path, f"post{i}")
        assert np.allclose(hi - lo, [0.1, 0.1, 1]) and np.allclose((lo + hi)[:2] / 2, [i, 0]) and abs(lo[2]) < 1e-9


def test_size_points_and_splats_exact(tmp_path):
    rng = np.random.default_rng(0)
    p = rng.random((200, 3))
    n = 50
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    spl = Splats(positions=rng.random((n, 3)) * 2, scales=np.full((n, 3), 0.01), rotations=q,
                 colors=rng.random((n, 3)), opacities=np.ones(n))
    path = make_scene(tmp_path, [Obj(name="cloud", kind="points", data=Points(positions=p)),
                                 Obj(name="gs", kind="splats", data=spl)])
    go(path, "size cloud 3,2,1")
    go(path, "size gs 1,1,1")
    for name, want in (("cloud", [3, 2, 1]), ("gs", [1, 1, 1])):
        lo, hi = wb(path, name)
        assert np.allclose(hi - lo, want, atol=1e-6), name


def test_size_of_a_model_names_fit_when_one_side_stretches_it(tmp_path):
    """A model from a file (no meta['shape']): setting one side stretches it, and the answer says how to keep its
    proportions instead; a shape add made gets no such tip (a rail is meant to stretch)."""
    m = uv_sphere(8, 16)
    m.positions = m.positions * [0.33, 0.33, 1.0] + [0, 0, 1.0]           # 0.66 x 0.66 x 2, on the floor
    path = make_scene(tmp_path, [mesh_obj("figure", m)])
    msg = go(path, "size figure z 1.8")
    assert "stretched x1,1,0.9; to keep its proportions: fit figure 1.8 height" in msg, msg
    path = make_scene(tmp_path / "b", [mesh_obj("rail", box(1, 0.1, 0.1, center=(0, 0, 0.05)))])
    assert "stretched" not in go(path, "size rail x 2.5")                  # a box: meant to stretch


def test_size_sentence_for_the_repeat_guard(tmp_path):
    """The agent's repeat guard names the size line when fit or scale are refused (agent workstream wires it)."""
    from chimera3d.ops.transform import size_line, size_of, size_sentence
    sc = Scene()
    sc.add(mesh_obj("rail", box(1, 0.1, 0.1, center=(0, 0, 0.05))))
    assert np.allclose(size_of(sc, "RAIL"), [1, 0.1, 0.1]) and size_of(sc, "nope") is None
    assert size_line("rail", [2.5, 0.1, 0.1]) == "size rail 2.5,0.1,0.1"
    assert size_sentence(sc, "rail", [2.5, 0.1, 0.1]) == \
        "To set its size outright: size rail 2.5,0.1,0.1 (it is 1x0.1x0.1m now)"
    assert size_sentence(sc, "rail") == \
        "To set each side in metres: size rail 1,0.1,0.1 is its size now (change the numbers)"


# ---------------------------------------------------------------- ground leaves a stacked part

def test_ground_leaves_an_object_resting_on_another(c3d):
    """T7a: qwen3:4b added each snowman sphere --onto the one below, then grounded it into the sphere below."""
    from chimera3d.ops.transform import ground_cmd, held_by
    ok, res = c3d("add sphere body --radius 0.5; add sphere body2 --radius 0.35 --onto body")
    assert ok
    sc = c3d.load()
    before = sc.bounds("body2")
    x, rel = held_by(sc, sc.objects["body2"])
    assert x.name == "body" and rel == "on"
    r = ground_cmd(sc, "body2")
    assert r.changed is False and r.data == {"rests_on": "body", "side": "on"}
    assert r.message == ("ground body2: left where it is: it rests on body (its bottom z=1, body's top z=1). "
                         "On the floor anyway: ground body2 --force"), r.message
    assert np.allclose(sc.bounds("body2")[0], before[0])
    ok, res = c3d("ground body2 --force")
    assert ok and abs(c3d.load().bounds("body2")[0][2]) < 1e-9 and "moved down 1m" in res[-1]["message"]
    ok, res = c3d("ground body2")                                    # on the floor now: nothing holds it
    assert ok and "already on the ground" in res[-1]["message"]


def test_ground_leaves_a_part_on_a_side(c3d):
    ok, res = c3d("add sphere head --radius 0.25 --at 0,0,1.7; add cone nose 0.1; move nose --onto head --side front; "
                  "ground nose")
    assert ok and res[-1]["message"] == ("ground nose: left where it is: it sits on head's front (-y). On the floor "
                                         "anyway: ground nose --force"), res[-1]["message"]


def test_ground_leaves_a_part_on_a_plane_or_hung_under_a_shelf(c3d):
    """Review F5: a box --onto a raised plane was not held (a plane's bottom is its top), so ground dropped it.
    Review F6: a lamp hung under a shelf (move --side bottom) was not held either."""
    ok, res = c3d("add plane shelf 1 --at 0,0,1; add cube box 0.2 --onto shelf; ground box")
    assert ok and res[-1]["message"] == ("ground box: left where it is: it rests on shelf (its bottom z=1, shelf's top "
                                         "z=1). On the floor anyway: ground box --force"), res[-1]["message"]
    ok, res = c3d("add cube board 1,0.3,0.05 --at 3,0,2; add cylinder lamp 0.2,0.4; move lamp --onto board --side "
                  "bottom; ground lamp")
    assert ok and res[-1]["message"] == ("ground lamp: left where it is: it hangs under board (its top z=2, board's "
                                         "bottom z=2). On the floor anyway: ground lamp --force"), res[-1]["message"]
    assert np.isclose(c3d.load().bounds("lamp")[1][2], 2.0)
    ok, res = c3d("ground lamp --force")
    assert ok and abs(c3d.load().bounds("lamp")[0][2]) < 1e-9


def test_ground_stands_a_part_pushed_through_a_floor_plane_on_it(c3d):
    """Final review B1: a plane at z=0 'held' a ball pushed 5 cm through it ('it rests on floor') and a box wholly
    under it ('it hangs under floor'), so ground left both under the floor although move had said 'ground ball'
    stands it on the floor. A plane (or a slab) whose top is at the floor is the floor: ground stands the part on
    it. A raised plane still holds a part."""
    ok, res = c3d("add plane floor 4; add sphere ball 0.6; move ball --to 0,0,0.25")
    assert ok and "'ground ball' stands it on the floor" in res[-1]["message"]
    ok, res = c3d("ground ball")
    assert ok and res[-1]["message"] == "ground ball: bottom at z=0 (moved up 0.05m)", res[-1]["message"]
    assert abs(c3d.load().bounds("ball")[0][2]) < 1e-9
    ok, res = c3d("new; add plane floor 4; add cube box 0.5 --at 0,0,-0.5; ground box")
    assert ok and res[-1]["message"] == "ground box: bottom at z=0 (moved up 0.5m)", res[-1]["message"]
    ok, res = c3d("new; add cube floor 4,4,0.1 --at 0,0,-0.1; add sphere ball 0.6; move ball 0,0,-0.05; ground ball")
    assert ok and res[-1]["message"] == "ground ball: bottom at z=0 (moved up 0.05m)", res[-1]["message"]
    from chimera3d.ops.transform import held_by
    sc = Scene()
    sc.add(Obj(name="floor", kind="mesh", data=Mesh(positions=np.array(
        [[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]], float), faces=np.array([[0, 1, 2], [0, 2, 3]]))))
    stage = sc.add(Obj(name="stage", kind="mesh", data=Mesh(positions=np.array(
        [[4, -1, 0.5], [6, -1, 0.5], [6, 1, 0.5], [4, 1, 0.5]], float), faces=np.array([[0, 1, 2], [0, 2, 3]]))))
    sunk = sc.add(mesh_obj("sunk", box(0.6, 0.6, 0.6, center=(0, 0, 0.25))))
    hung = sc.add(mesh_obj("hung", box(0.5, 0.5, 0.5, center=(1, 0, -0.25))))
    prop = sc.add(mesh_obj("prop", box(0.2, 0.2, 0.2, center=(5, 0, 0.58))))       # 2 cm into a raised stage
    assert held_by(sc, sunk) is None and held_by(sc, hung) is None and held_by(sc, prop) == (stage, "on")


def test_held_by_planes_and_hanging_parts():
    from chimera3d.ops.transform import held_by
    sc = Scene()
    stage = sc.add(Obj(name="stage", kind="mesh", data=Mesh(positions=np.array(
        [[-1, -1, 0.5], [1, -1, 0.5], [1, 1, 0.5], [-1, 1, 0.5]], float), faces=np.array([[0, 1, 2], [0, 2, 3]]))))
    prop = sc.add(mesh_obj("prop", box(0.2, 0.2, 0.2, center=(0, 0, 0.6))))
    assert held_by(sc, prop) == (stage, "on")
    ceiling = sc.add(mesh_obj("ceiling", box(2, 2, 0.1, center=(5, 0, 2.55))))
    lamp = sc.add(mesh_obj("lamp", box(0.2, 0.2, 0.4, center=(5, 0, 2.3))))
    assert held_by(sc, lamp) == (ceiling, "under")
    a = sc.add(mesh_obj("a", box(1, 1, 1, center=(9, 0, 1.5))))      # the same bottom: side by side, not on it
    b = sc.add(mesh_obj("b", box(0.5, 0.5, 0.2, center=(9, 0, 1.1))))
    assert held_by(sc, a) is None and held_by(sc, b) is None


def test_ground_all_still_moves_a_stack_together(c3d):
    ok, res = c3d("add sphere body 1; add sphere top 0.5 --onto body; move all 0,0,2; ground all")
    sc = c3d.load()
    assert ok and abs(sc.bounds("body")[0][2]) < 1e-9 and np.isclose(sc.bounds("top")[0][2], 1.0)


def test_held_by_is_none_on_the_floor_and_for_crates_side_by_side(tmp_path):
    from chimera3d.ops.transform import held_by
    sc = Scene()
    a = sc.add(mesh_obj("a", box(center=(0, 0, 1.5))))
    sc.add(mesh_obj("b", box(center=(1, 0, 1.5))))                    # touching, the same size: not held
    assert held_by(sc, a) is None
    knob = sc.add(mesh_obj("knob", box(0.1, 0.1, 0.1, center=(-0.55, 0, 1.5))))   # a small part on a's left side
    assert held_by(sc, knob) == (a, "left")
    floor = sc.add(mesh_obj("floor", box(4, 4, 1, center=(0, 0, 0.5))))
    assert held_by(sc, a)[0] is floor                                  # a rests on the floor block now
    c = sc.add(mesh_obj("c", box(center=(9, 0, 0.5))))
    assert held_by(sc, c) is None                                      # on the floor
    d = sc.add(mesh_obj("d", box(center=(9, 0, 3)), parent="c"))     # a child never holds or is held by its parent
    assert held_by(sc, d) is None


# ---------------------------------------------------------------- move --onto --side

def nose_scene(c3d):
    ok, res = c3d("add sphere head --radius 0.25 --at 0,0,1.7; add cone nose 0.1")
    assert ok, res[-1]["message"]


def own_z(c3d, name="nose"):
    return Scene.load(c3d.scene_path).world_matrix(name)[:3, :3] @ [0, 0, 1]


def test_move_onto_side_front_points_a_cone_out(c3d):
    """T7b: no model got the snowman's nose out of the front of the head."""
    nose_scene(c3d)
    ok, res = c3d("move nose --onto head --side front")
    msg = res[-1]["message"]
    assert ok and msg == ("move nose: on the front (-y) of head, centred, turned 90 about x so it points out "
                          "(y -0.35..-0.25, center 0,-0.3,1.95)"), msg
    lo, hi = c3d.load().bounds("nose")
    assert np.allclose([lo[1], hi[1], lo[2], hi[2]], [-0.35, -0.25, 1.9, 2.0], atol=1e-6)
    assert np.allclose(own_z(c3d), [0, -1, 0], atol=1e-9)


@pytest.mark.parametrize("line", ["move nose --onto head --side -y", "move nose --onto head side=-y",
                                  "move nose --onto head --side=front", "move nose --onto head front",
                                  "move nose onto the front of head", "move nose on the front side of head",
                                  "move nose --onto head --side forward", "move nose --side front --onto head",
                                  "move nose to the front of head", "move nose onto head's front",
                                  "move nose on the head's front side", "move nose at the front face of head"])
def test_move_onto_side_forms(c3d, line):
    nose_scene(c3d)
    ok, res = c3d(line)
    assert ok and "on the front (-y) of head" in res[-1]["message"], (line, res[-1]["message"])
    assert np.allclose(own_z(c3d), [0, -1, 0], atol=1e-9)


def test_side_turns_only_what_needs_it(c3d):
    nose_scene(c3d)
    ok, res = c3d("rotate nose x 90; move nose --onto head --side front")
    assert ok and "already pointing out" in res[-1]["message"]
    ok, res = c3d("rotate nose z 180; move nose --onto head --side front")          # pointing in: half a turn
    assert ok and "turned 180 about z so it points out" in res[-1]["message"], res[-1]["message"]
    assert np.allclose(own_z(c3d), [0, -1, 0], atol=1e-9)
    ok, res = c3d("add cube wall 4,1,1; add cube sign 1,0.05,0.5; move sign --onto wall --side front")
    assert ok and "its flat side already facing out" in res[-1]["message"], res[-1]["message"]
    assert Scene.load(c3d.scene_path).objects["sign"].rotation == (0.0, 0.0, 0.0)


def test_side_turns_a_flat_part_whose_face_looks_into_the_base(c3d):
    """Review F2: a text, a disc or a plane whose face pointed into the wall was left as a panel 'already facing
    out' (the letters read mirrored from behind). A known face that looks in gets half a turn about z."""
    from chimera3d.ops.transform import world_front
    ok, res = c3d("add cube wall 4,0.2,2; text OPEN --name logo; move logo --onto wall --side back")
    msg = res[-1]["message"]
    assert ok and msg.startswith("move logo: on the back (+y) of wall, centred, turned 180 about z so it points "
                                 "out"), msg
    sc = c3d.load()
    assert np.allclose(world_front(sc, sc.objects["logo"]), [0, 1, 0], atol=1e-9)
    ok, res = c3d("add disc button 0.1; rotate button x 90; move button --onto wall --side back")
    assert ok and "turned 180 about z" in res[-1]["message"], res[-1]["message"]
    assert np.allclose(own_z(c3d, "button"), [0, 1, 0], atol=1e-9)
    ok, res = c3d("add plane poster 1; rotate poster x -90; move poster --onto wall --side front")
    assert ok and "turned 180 about z" in res[-1]["message"], res[-1]["message"]
    assert np.allclose(own_z(c3d, "poster"), [0, -1, 0], atol=1e-9)
    ok, res = c3d("text SALE --name tag; move tag --onto wall --side front")      # facing out already
    assert ok and "already pointing out" in res[-1]["message"], res[-1]["message"]


def test_stand_on_keeps_a_panel_that_add_recorded_as_a_cube():
    """With meta['shape'] (add records it), a cube sign has no axis, and is still a panel facing out."""
    from chimera3d.ops.transform import stand_on
    sc = Scene()
    wall = sc.add(mesh_obj("wall", box(4, 1, 1, center=(0, 0, 0.5))))
    sign = sc.add(mesh_obj("sign", box(1, 0.05, 0.5), meta={"shape": {"kind": "cube"}}))
    assert stand_on(sc, [sign], wall, "front")["kept"] == "panel"
    cube = sc.add(mesh_obj("cube", box(0.3, 0.3, 0.3), meta={"shape": {"kind": "cube"}}))
    assert stand_on(sc, [cube], wall, "front")["kept"] == "no axis"


def test_side_left_right_back_and_bottom(c3d):
    ok, res = c3d("add cube body 1,0.6,1.2; add cylinder arm 0.1,0.6; move arm --onto body --side left")
    assert ok and "turned -90 about y" in res[-1]["message"], res[-1]["message"]
    assert np.allclose(own_z(c3d, "arm"), [-1, 0, 0], atol=1e-9)
    lo, hi = c3d.load().bounds("arm")
    assert np.allclose([hi[0], (lo[2] + hi[2]) / 2], [-0.5, 0.6], atol=1e-6)
    ok, res = c3d("add plane poster 0.5; move poster --onto body --side back")
    assert ok and np.allclose(own_z(c3d, "poster"), [0, 1, 0], atol=1e-9)
    ok, res = c3d("add cube shelf 1,0.3,0.05 --at 3,0,2; add cylinder lamp 0.2,0.4; move lamp --onto shelf --side under")
    msg = res[-1]["message"]
    assert ok and msg == "move lamp: under shelf, centred (top z=2.00, bottom z=1.60, center 3,0,1.8)", msg
    assert Scene.load(c3d.scene_path).objects["lamp"].rotation == (0.0, 0.0, 0.0)       # hung as it stands


def test_a_part_on_a_low_parts_side_says_when_it_ends_under_the_floor(c3d):
    """Final review B8: only --side bottom said when the part ended under the floor; a sign on a low bench's front is
    centred on that face's height and ended 0.2 m under the floor with nothing said."""
    ok, res = c3d("add cube bench 1.5,0.4,0.2; add plane sign 1,0.6 --upright --onto bench --side front")
    msg = res[-1]["message"]
    assert ok and msg.endswith("on the front (-y) of bench, centred, already pointing out (y -0.2..-0.2, center "
                               "0,-0.2,0.1), 0.20m under the floor now"), msg
    assert np.isclose(c3d.load().bounds("sign")[0][2], -0.2)
    ok, res = c3d("move sign --onto bench --side left")
    assert ok and res[-1]["message"].endswith(", 0.20m under the floor now"), res[-1]["message"]
    ok, res = c3d("new; add cube wall 4,0.2,2; add plane sign 1,0.5 --onto wall --side front")
    assert ok and "under the floor" not in res[-1]["message"], res[-1]["message"]


def test_side_needs_onto_and_a_face(c3d):
    nose_scene(c3d)
    ok, res = c3d("move nose --side front")
    assert not ok and res[-1]["message"] == "error: move: --side needs --onto: move nose --onto head --side front"
    ok, res = c3d("move nose --onto head --side inside")
    assert not ok and "--side takes top, front, back, left, right or bottom" in res[-1]["message"]


def test_side_words_say_a_missing_object_and_ask_beside_or_on(c3d):
    """Review F10: side words naming no object said 'a point needs 3 numbers'; they say which objects there are
    now. 'to the left of table' when both stand on the floor may mean beside it: both lines, nothing moved."""
    nose_scene(c3d)
    ok, res = c3d("move nose onto the front of nothere")
    msg = res[-1]["message"]
    assert not ok and "no object named 'nothere'" in msg and "objects: head, nose" in msg, msg
    assert msg.endswith("To put nose on another's front: move nose --onto head --side front"), msg
    ok, res = c3d("new; add cube table 1.2,0.8,0.75; add cube chair 0.5,0.5,1 --at 3,0,0; move chair to the left of "
                  "table")
    msg = res[-1]["message"]
    assert not ok and msg == ("error: move: chair and table both stand on the floor. Beside table on its left: move "
                              "chair to -0.85,0,0.5; on its left face, turned to point out: move chair --onto table "
                              "--side left"), msg
    ok, res = c3d("move chair to -0.85,0,0.5")
    lo, hi = c3d.load().bounds("chair")
    assert ok and np.isclose(hi[0], -0.6) and abs(lo[2]) < 1e-9 and "inside" not in res[-1]["message"]
    ok, res = c3d("move chair onto the left of table")                  # 'onto': on its face, as asked
    assert ok and "on the left (-x) of table" in res[-1]["message"], res[-1]["message"]


def test_side_words_never_take_a_move_in_a_one_object_scene(c3d):
    """--side is a str option: a choice option would take the bare words of 'move left 2' (the object left out)."""
    ok, res = c3d("add cube box; move left 2; move up 0.5")
    lo, hi = c3d.load().bounds("box")
    assert ok and np.allclose((lo + hi) / 2, [-2, 0, 1], atol=1e-9)


def test_stand_on_contract():
    """What add --onto --side and move --onto --side call: placement, turns, what it says."""
    from chimera3d.ops.transform import side_word, stand_on
    sc = Scene()
    head = sc.add(mesh_obj("head", box(0.5, 0.5, 0.5, center=(0, 0, 1.95))))
    cone = sc.add(mesh_obj("nose", box(0.1, 0.1, 0.2), meta={"shape": {"kind": "cone", "axis": [0, 0, 1]}}))
    res = stand_on(sc, [cone], head, "-y")
    assert res["side"] == "front" and res["turned"] == ("x", 90.0) and res["kept"] is None
    assert np.allclose(res["bounds"][1][1], -0.25) and set(res) == {"side", "delta", "turned", "kept", "bounds"}
    eye = sc.add(mesh_obj("eye", box(0.1, 0.1, 0.1), meta={"shape": {"kind": "sphere", "axis": [0, 0, 1]}}))
    assert stand_on(sc, [eye], head, "left")["kept"] == "no axis"
    disc = sc.add(mesh_obj("button", box(0.1, 0.1, 0.01), meta={"shape": {"kind": "disc", "axis": [0, -1, 0]}}))
    assert stand_on(sc, [disc], head, "front")["kept"] == "out"      # stood up already: its face looks out
    pair = [sc.add(mesh_obj("p1", box(0.1, 0.1, 0.1))), sc.add(mesh_obj("p2", box(0.1, 0.1, 0.1), location=(1, 0, 0)))]
    assert stand_on(sc, pair, head, "front")["turned"] is None        # several: placed, not turned
    with pytest.raises(Exception, match="can not stand on itself"):
        stand_on(sc, [head], head, "top")
    with pytest.raises(Exception, match="--side takes"):
        stand_on(sc, [cone], head, "inside")
    assert side_word("Behind") == "back" and side_word("-z") == "bottom" and side_word("over") is None


def shape_axis(c3d, name):
    """meta['shape']['axis'] (add's record of where a shape's tip, hole or face points) in the world, or None."""
    sc = Scene.load(c3d.scene_path)
    o = sc.objects[name]
    sh = o.meta.get("shape")
    if sh is None:
        return None
    v = sc.world_matrix(o)[:3, :3] @ np.asarray(sh["axis"], dtype=np.float64)
    return v / np.linalg.norm(v)


def test_a_shapes_axis_turns_with_its_baked_geometry(c3d):
    """meta['shape']['axis'] is in the shape's own space: wherever its geometry is baked by a matrix (apply, a shear
    an uneven scale after a turn bakes, mirror) the axis turns with it, so --side, lies_flat and face still read where
    it points; join makes a model (no record); copies keep theirs."""
    ok, res = c3d("add cone c1; rotate c1 x 90; apply c1")
    assert ok and Scene.load(c3d.scene_path).objects["c1"].meta["shape"]["axis"] == [0.0, -1.0, 0.0]
    assert np.allclose(shape_axis(c3d, "c1"), [0, -1, 0], atol=1e-9)
    ok, res = c3d("add cone c2 --at 2,0,0; rotate c2 x 30; scale c2 1,1,2")       # (a shear: baked)
    tip = np.array([0, -math.sin(math.radians(30)), 2 * math.cos(math.radians(30))])
    assert ok and np.allclose(shape_axis(c3d, "c2"), tip / np.linalg.norm(tip), atol=1e-6)
    ok, res = c3d("add disc d1 --at 4,0,0; rotate d1 x 30; scale d1 1,1,3")       # a face: its normal, square to it
    sc = Scene.load(c3d.scene_path)
    o = sc.objects["d1"]
    p = sc.world_positions64(o)
    f = o.data.faces
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    n = n[np.linalg.norm(n, axis=1) > 1e-12]
    n = n[n[:, 2] > 0].mean(0)                                          # (its top face)
    assert ok and np.allclose(shape_axis(c3d, "d1"), n / np.linalg.norm(n), atol=1e-6)
    ok, res = c3d("add disc d2 --at 6,0,0; mirror d2 z --no-copy")              # flipped in place: it faces down
    assert ok and np.allclose(shape_axis(c3d, "d2"), [0, 0, -1], atol=1e-9)
    ok, res = c3d("add cone c3 --at 8,0,0; rotate c3 y 45; apply c3; mirror c3 x")   # the copy points the other way:
    assert ok and np.allclose(shape_axis(c3d, "c3"), [0, 0, 1], atol=1e-9)    # the pair points between them
    ok, res = c3d("add cone c4 --at 10,0,0; mirror c4 x")                       # mirrored onto itself: as it was
    assert ok and np.allclose(shape_axis(c3d, "c4"), [0, 0, 1], atol=1e-9)
    ok, res = c3d("add cone c5 --at 12,0,0; add cone c6 --at 14,0,0; join c5 c6; duplicate c4")
    sc = Scene.load(c3d.scene_path)
    assert ok and "shape" not in sc.objects["c5"].meta and sc.objects["c4_2"].meta["shape"]["kind"] == "cone"
    ok, res = c3d("add cone c7 --at 0,5,0; array c7 3 --join")                  # a row: every copy points one way
    assert ok and np.allclose(shape_axis(c3d, "c7"), [0, 0, 1], atol=1e-9)
    ok, res = c3d("add cone c8 --at 0,9,0; rotate c8 y 90; array c8 4 --circle 2 --join")   # every way: a model
    assert ok and shape_axis(c3d, "c8") is None
    ok, res = c3d("add torus ring 0.6; rotate ring x 90; apply ring; face ring -y")    # stood up, baked: it stands
    assert ok and res[-1]["message"] == "face ring: front already faces -y (the camera), nothing to do", \
        res[-1]["message"]                                              # (not 'ring lies flat ... its hole facing up')


# ---------------------------------------------------------------- move / center say when a part ends inside another

def test_move_says_when_it_ends_inside_another(c3d):
    """T7c: qwen3.8 put the middle sphere's bottom at 0.5, inside the bottom one; gemma's nose ended inside the head."""
    ok, res = c3d("add sphere bottom 1; add sphere middle 0.7; move middle --to 0,0,0.85")
    msg = res[-1]["message"]
    assert ok and msg.endswith("; it is now mostly inside bottom (71% of its box): to rest it on bottom instead: "
                               "move middle --onto bottom"), msg
    ok, res = c3d("add sphere head --radius 0.25 --at 0,0,1.7; add cone nose 0.2; move nose --to 0,-0.1,1.95")
    msg = res[-1]["message"]
    assert ok and "it is now inside head (100% of its box): to put it on head's front instead: move nose --onto head " \
                  "--side front" in msg, msg


def test_move_beside_or_touching_says_nothing(c3d):
    ok, res = c3d("add cube leg 0.05,0.05,0.7; add cube top 1.2,0.8,0.05; move top 0,0,0.7")
    assert ok and "inside" not in res[-1]["message"]
    ok, res = c3d("add cube post 0.1,0.1,1; add cube rail 2.5,0.1,0.1; move rail --to 1.2,0,1")
    assert ok and "inside" not in res[-1]["message"]                  # 4% of its box in the post


def test_center_warns_when_it_lands_inside(c3d):
    nose_scene(c3d)
    ok, res = c3d("move nose --onto head --side front; center nose xy")
    msg = res[-1]["message"]
    assert ok and "inside head" in msg and "move nose --onto head --side front" in msg, msg


def test_inside_never_puts_a_part_under_the_floor_or_lifts_it_off(c3d):
    """Review F1: a chair on the floor inside a room was told to hang under it (under the floor); by a wall a side
    would lift it to the room's middle height. Only the fact is said then; a ball on the floor inside a ball not
    twice its height is put on top, and a part inside something high up may still hang under it."""
    ok, res = c3d("add cube room 10,10,3; add cube chair 0.5,0.5,1; move chair --to 2,1,0.5")
    msg = res[-1]["message"]
    assert ok and msg.endswith("1.00; it is now inside room (100% of its box)"), msg
    ok, res = c3d("move chair --to 4,1,0.5")
    assert ok and res[-1]["message"].endswith("it is now inside room (100% of its box)"), res[-1]["message"]
    ok, res = c3d("new; add cube crate 2; add ico gem 0.3; center gem")
    assert ok and res[-1]["message"].endswith("; it is now inside crate (100% of its box)"), res[-1]["message"]
    ok, res = c3d("new; add sphere bottom 1; add sphere middle 0.7; center middle")
    msg = res[-1]["message"]
    assert ok and msg.endswith("to rest it on bottom instead: move middle --onto bottom"), msg
    ok, res = c3d("new; add cube shelf 2,2,1 --at 0,0,3; add cube lamp 0.2; move lamp --to 0,0,3.15")
    msg = res[-1]["message"]
    assert ok and msg.endswith("to hang it under shelf instead: move lamp --onto shelf --side bottom"), msg
    ok, res = c3d("move lamp --onto shelf --side bottom")
    assert ok and c3d.load().bounds("lamp")[0][2] > 2.7                  # (above the floor)


def test_two_parts_with_about_the_same_box_overlap_and_neither_is_stacked(c3d):
    """Final review D6/E7: qwen4's snowman added a 1 m cone 'nose' at the origin (no size given); then 'move bottom
    --to 0,0,0.5' (right, and moved 0,0,0) said 'it is now inside nose (100% of its box): to rest it on nose instead:
    move bottom --onto nose', which stood the base on the cone. Two parts with about the same box overlap: neither is
    inside the other, and no line stacks one on the other (the misplaced one may be the other). A part clearly
    smaller than the other keeps its line."""
    ok, res = c3d("add sphere bottom --radius 0.5; add cone nose; move bottom --to 0,0,0.5")
    msg = res[-1]["message"]
    assert ok and msg.endswith("(moved 0,0,0), bottom z=0.00 top z=1.00; it overlaps nose (about the same box)"), msg
    ok, res = c3d("new; add cube a 1; add sphere b 1; center a")
    assert ok and res[-1]["message"].endswith("; it overlaps b (about the same box)"), res[-1]["message"]
    ok, res = c3d("new; add cube post 0.1,0.1,1; add cube rail 0.1,0.1,1; move post --to 0,0,0.5")
    assert ok and res[-1]["message"].endswith("; it overlaps rail (about the same box)"), res[-1]["message"]
    ok, res = c3d("new; add cube a 1; add cube b 1,1,0.9 --at 0,0,0.4; move a --to 0,0,0.5")   # (b is no bigger)
    assert ok and res[-1]["message"].endswith("; it overlaps b (about the same box)"), res[-1]["message"]
    ok, res = c3d("new; add sphere bottom 1; add sphere middle 0.8; center middle")
    assert ok and res[-1]["message"].endswith("to rest it on bottom instead: move middle --onto bottom")


# ---------------------------------------------------------------- face on a ring lying flat

def test_face_on_a_flat_ring_says_how_to_stand_it_up(c3d):
    """T8b: 'face ring y' and 'face ring -y' said the front faced -y; the ring still lay flat."""
    ok, res = c3d("add torus ring 0.3")
    for line in ("face ring -y", "face ring", "face ring y"):
        ok, res = c3d(line)
        msg = res[-1]["message"]
        assert ok and "lies flat" in msg and "To stand it up facing the front: face ring z" in msg, (line, msg)
    ok, res = c3d("face ring z")
    lo, hi = c3d.load().bounds("ring")
    assert ok and np.allclose(hi - lo, [0.3, 0.06, 0.3], atol=1e-6) and abs(lo[2]) < 1e-9
    ok, res = c3d("face ring")                                         # standing: face leaves it so
    assert ok and "nothing to do" in res[-1]["message"] and "lies flat" not in res[-1]["message"]


def test_face_flat_note_for_planes_and_shapes_add_records(c3d, tmp_path):
    from chimera3d.ops.transform import lies_flat
    ok, res = c3d("add plane sign 1; face sign")
    assert ok and "sign lies flat (1x1x0m), its flat side facing up" in res[-1]["message"]
    ok, res = c3d("text HELLO --name logo; face logo")
    assert ok and "lies flat" not in res[-1]["message"]
    sc = Scene()
    ring = sc.add(mesh_obj("ring", box(0.3, 0.3, 0.06), meta={"shape": {"kind": "torus", "axis": [0, 0, 1]}}))
    up = sc.add(mesh_obj("up", box(0.3, 0.06, 0.3), meta={"shape": {"kind": "torus", "axis": [0, -1, 0]}}))
    slab = sc.add(mesh_obj("slab", box(1.2, 0.8, 0.05), meta={"shape": {"kind": "cube", "axis": [0, 0, 1]}}))
    rug = sc.add(mesh_obj("rug", box(2, 1, 0.02)))                     # from a file: the box says it
    assert lies_flat(sc, ring) and not lies_flat(sc, up) and not lies_flat(sc, slab) and lies_flat(sc, rug)
    path = make_scene(tmp_path / "r", [mesh_obj("ring", box(0.3, 0.3, 0.06),
                                                meta={"shape": {"kind": "torus", "axis": [0, 0, 1]}})])
    assert "its hole facing up" in go(path, "face ring")


def test_face_never_calls_a_model_on_a_base_or_a_joined_build_flat(c3d, tmp_path):
    """Final review B4: a robot on a generator's 2 x 2 m slab (0.53 m high) and a joined floor plane and ball passed
    the box test, so face said '... lies flat ... To stand it up facing the front: face robot z', which tips the robot
    onto its back. A wide, low thing without a shape add made lies flat only when it is flat all over (its top fifth
    spreads over most of its footprint, and no slab is under it): a rug, a ring or a sign from a file."""
    from chimera3d import geom
    from chimera3d.ops.transform import lies_flat
    path = make_scene(tmp_path, [mesh_obj("robot", slab_robot())])
    for line in ("face robot", "face robot -y", "face robot auto"):
        msg = go(path, line)
        assert "lies flat" not in msg and "nothing to do" in msg, (line, msg)
    msg = go(path, "face robot x")
    assert "lies flat" not in msg and "face robot z" not in msg, msg
    ok, res = c3d("add plane floor 4; add sphere ball 0.6; join floor ball --name stage; face stage")
    assert ok and "lies flat" not in res[-1]["message"] and "nothing to do" in res[-1]["message"], res[-1]["message"]
    ok, res = c3d("new; add cube base 4,4,0.3; add sphere ball 0.6 --onto base; join base ball --name stage2; "
                  "face stage2")
    assert ok and "lies flat" not in res[-1]["message"], res[-1]["message"]
    sc = Scene()
    rug = sc.add(mesh_obj("rug", box(2, 1, 0.02)))
    ring = sc.add(mesh_obj("ring", geom.torus(0.12, 0.03)))           # from a file: no meta['shape']
    sign = sc.add(mesh_obj("sign", box(1, 0.6, 0.02, center=(5, 0, 0.01))))
    robot = sc.add(mesh_obj("robot", slab_robot(), location=(9, 0, 0)))
    assert lies_flat(sc, rug) and lies_flat(sc, ring) and lies_flat(sc, sign) and not lies_flat(sc, robot)


def test_face_says_when_a_ring_stands_sideways_and_how_to_turn_it(c3d):
    """Final review E5: qwen3:4b's 'rotate ring y -90' stood the ring with its hole facing -x and said nothing, and
    'face ring -y' and 'face ring' said 'nothing to do'. rotate says where the hole faces now, and face says how to
    turn it to the front; that line does it. A disc the same (its flat side)."""
    ok, res = c3d("add torus ring 0.3; rotate ring y -90")
    msg = res[-1]["message"]
    assert ok and msg == ("rotate ring: -90 deg about y. rot 0,-90,0, size 0.06x0.3x0.3m (kept on the ground; its "
                          "hole faces -x now: face ring -x turns it to face the front)"), msg
    for line in ("face ring -y", "face ring"):
        ok, res = c3d(line)
        assert ok and res[-1]["message"] == ("face ring: its front already faces -y, but ring stands with its hole "
                                             "facing -x. To turn it to face the front: face ring -x"), res[-1]
    ok, res = c3d("face ring -x")
    lo, hi = c3d.load().bounds("ring")
    assert ok and np.allclose(hi - lo, [0.3, 0.06, 0.3], atol=1e-6) and "stands" not in res[-1]["message"]
    assert abs(shape_axis(c3d, "ring")[1]) > 0.999
    ok, res = c3d("rotate ring z 30")                                  # (no longer sideways or flat: nothing more)
    assert ok and "faces" not in res[-1]["message"], res[-1]["message"]
    ok, res = c3d("new; add disc plate 0.3; rotate plate y 90")
    assert ok and res[-1]["message"].endswith("its flat side faces x now: face plate x turns it to face the front)")
    ok, res = c3d("face plate -y")
    assert ok and res[-1]["message"].endswith("plate stands with its flat side facing x. To turn it to face the "
                                              "front: face plate x"), res[-1]["message"]
    ok, res = c3d("face plate x")
    assert ok and np.allclose(shape_axis(c3d, "plate"), [0, -1, 0], atol=1e-9)
    ok, res = c3d("face plate")
    assert ok and "nothing to do" in res[-1]["message"] and "stands" not in res[-1]["message"]


def test_face_z_on_a_standing_ring_and_the_way_a_flat_one_faces(c3d, tmp_path):
    """Final review E9: 'face ring z' on a ring added --upright laid it flat and said 'ring still lies flat, its hole
    facing up' (it stood before; its hole faced down). face z is the line that stands a lying ring up: on one that
    stands it turns nothing and says so. The note says up or down from the way the hole or face points (a disc lying
    face down: 'face plate -z'), and 'still' only when it lay flat before the turn ('now' when the turn laid it)."""
    ok, res = c3d("add torus ring 0.3 --upright; face ring z")
    assert ok and res[-1]["message"] == "face ring: ring already stands, its hole facing the front (-y): nothing to do"
    sc = c3d.load()
    lo, hi = sc.bounds("ring")
    assert np.allclose(hi - lo, [0.3, 0.06, 0.3], atol=1e-6) and sc.objects["ring"].rotation == (0.0, 0.0, 0.0)
    ok, res = c3d("face ring -z")
    assert ok and "already stands" in res[-1]["message"]
    ok, res = c3d("new; add torus ring 0.3; rotate ring y 90; face ring z")       # sideways: no turn about x
    assert ok and res[-1]["message"] == ("face ring: ring stands with its hole facing x. To turn it to face the front: "
                                         "face ring x"), res[-1]["message"]
    ok, res = c3d("new; add disc plate 0.3; rotate plate x 180; face plate")
    msg = res[-1]["message"]
    assert ok and msg.endswith("plate still lies flat, its flat side facing down. To stand it up facing the front: "
                               "face plate -z"), msg
    ok, res = c3d("face plate -z")
    assert ok and np.allclose(shape_axis(c3d, "plate"), [0, -1, 0], atol=1e-9)
    ok, res = c3d("new; add torus ring 0.3; face ring x")
    assert ok and res[-1]["message"].endswith(". ring still lies flat, its hole facing up. To stand it up facing the "
                                              "front: face ring z"), res[-1]["message"]
    path = make_scene(tmp_path, [mesh_obj("sign", box(1, 0.05, 0.6, center=(0, 0, 0.3)))])    # a sign from a file
    msg = go(path, "face sign z")
    assert msg.endswith(". sign lies flat now, its flat side facing up. To stand it up facing the front: "
                        "face sign z"), msg


def test_a_ring_turned_part_way_is_never_said_to_face_the_front(c3d):
    """Final review of E5/E9: standing_way called a ring or disc facing the front up to 60 degrees off it (|y| >= 0.5),
    so 'face ring z' on a ring turned 50 degrees about z answered 'already stands, its hole facing the front (-y):
    nothing to do'. Facing a way is within FACE_TOL degrees of it; in between, the answer gives the exact turn about
    z (face's quarter turns would leave it off the front), and that line stands it facing the front. A turn in
    between asked of rotate says nothing new; a quarter turn to the side still does."""
    ok, res = c3d("add torus ring 0.3 --upright; rotate ring z 50")
    assert ok and "faces" not in res[-1]["message"], res[-1]["message"]
    for line in ("face ring z", "face ring -z"):
        ok, res = c3d(line)
        assert ok and res[-1]["message"] == ("face ring: ring stands with its hole turned 50 degrees from the front. "
                                             "To turn it to face the front: rotate ring z -50"), res[-1]["message"]
    ok, res = c3d("face ring -y")
    assert ok and res[-1]["message"].endswith("but ring stands with its hole turned 50 degrees from the front. To turn "
                                              "it to face the front: rotate ring z -50"), res[-1]["message"]
    ok, res = c3d("rotate ring z -50; face ring z")
    assert ok and np.allclose(shape_axis(c3d, "ring"), [0, -1, 0], atol=1e-9)
    assert res[-1]["message"] == "face ring: ring already stands, its hole facing the front (-y): nothing to do"
    ok, res = c3d("new; add disc plate 0.3 --upright; rotate plate z 55; face plate z")
    assert ok and res[-1]["message"] == ("face plate: plate stands with its flat side turned 55 degrees from the "
                                         "front. To turn it to face the front: rotate plate z -55"), res[-1]["message"]
    ok, res = c3d("rotate plate z -55")
    assert ok and np.allclose(shape_axis(c3d, "plate"), [0, -1, 0], atol=1e-9)
    ok, res = c3d("new; add disc plate 0.3 --upright; rotate plate z 120; face plate z")   # (nearer the back)
    assert ok and res[-1]["message"].endswith("turned 120 degrees from the front. To turn it to face the front: "
                                              "rotate plate z -120"), res[-1]["message"]
    ok, res = c3d("new; add torus ring 0.3 --upright; rotate ring z 140; face ring z")   # (a hole goes through)
    assert ok and res[-1]["message"].endswith("turned 40 degrees from the front. To turn it to face the front: "
                                              "rotate ring z 40"), res[-1]["message"]
    ok, res = c3d("new; add disc plate 0.3 --upright; rotate plate z 90")
    assert ok and res[-1]["message"].endswith("(its flat side faces x now: face plate x turns it to face the front)")


# ---------------------------------------------------------------- the floor: center, resize, upaxis

def test_center_says_when_it_leaves_the_bottom_under_the_floor(c3d):
    """T10a: hydra's 'ground rock; center rock xyz' sank half the rock; the answer said only 'center 0,0,0'."""
    ok, res = c3d("add ico rock 1; ground rock; center rock xyz")
    msg = res[-1]["message"]
    assert ok and msg == ("center rock: center 0,0,0 (its bottom z=-0.5 is under the floor: ground rock puts it on "
                          "the floor and keeps it in the middle)"), msg
    ok, res = c3d("center rock z")
    assert ok and "under the floor" in res[-1]["message"] and "ground rock" in res[-1]["message"]
    ok, res = c3d("ground rock; center rock")                          # on the floor: kept there, nothing to say
    assert ok and "under" not in res[-1]["message"]


def test_center_xy_says_a_bottom_under_the_floor(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("fig", box(0.6, 0.6, 1.8, center=(2, 1, 0)))])
    msg = go(path, "center fig xy")
    assert msg == "center fig: center 0,0,0 (height kept, bottom z=-0.9 is under the floor: ground fig stands it on it)"
    path = make_scene(tmp_path / "b", [mesh_obj("rock", sunk_rock())])
    assert "under" not in go(path, "center rock")                      # sunk 1.8%: it rests on the floor


def test_resizing_a_part_that_rests_on_another_keeps_it_there(c3d):
    """Final review E10: 'size middle 0.8' on a stacked snowman scaled the middle about its centre, so it sank 5 cm
    into the bottom and into the head, with no word; fit and scale did the same. A part another holds keeps the face
    it touches it with (its bottom on the part below, its top under a board, its inner face on a head's front),
    said 'kept on X'; what rested on its top moves with its top (test_resizing_carries_what_rests_on_its_top)."""
    ok, res = c3d("add sphere bottom 1; add sphere middle 0.7 --onto bottom; add sphere head 0.5 --onto middle; "
                  "size middle 0.8")
    msg = res[-1]["message"]
    sc = c3d.load()
    lo, hi = sc.bounds("middle")
    assert ok and msg == ("size middle: 0.8x0.8x0.8m, its longest side 0.8m in proportion (x1.14; kept on bottom; "
                          "head moved up 0.1m with it)"), msg
    assert np.allclose([lo[2], hi[2]], [1.0, 1.8]) and np.isclose(sc.bounds("head")[0][2], 1.8)
    ok, res = c3d("fit head 0.6")
    assert ok and res[-1]["message"].endswith("(kept on middle)"), res[-1]["message"]
    assert np.isclose(c3d.load().bounds("head")[0][2], 1.8)
    ok, res = c3d("scale middle 0.875")
    msg = res[-1]["message"]
    assert ok and msg.endswith("(kept on bottom; head moved down 0.1m with it)"), msg
    assert np.isclose(c3d.load().bounds("head")[0][2], 1.7)
    ok, res = c3d("scale middle 1,1,-1")                                # a mirror keeps it on the bottom too
    lo, hi = c3d.load().bounds("middle")
    assert ok and np.allclose([lo[2], hi[2]], [1.0, 1.7]) and "kept on bottom" in res[-1]["message"]
    ok, res = c3d("new; add cube board 1,0.3,0.05 --at 3,0,2; add cylinder lamp 0.2,0.4; move lamp --onto board "
                  "--side bottom; size lamp 0.3,0.3,0.6")
    lo, hi = c3d.load().bounds("lamp")
    assert ok and res[-1]["message"].endswith("(was 0.2x0.2x0.4m; kept under board)") and np.isclose(hi[2], 2.0), \
        res[-1]["message"]
    ok, res = c3d("new; add sphere head --radius 0.25 --at 0,0,1.7; add cone nose 0.1; move nose --onto head --side "
                  "front; fit nose 0.2")
    lo, hi = c3d.load().bounds("nose")
    assert ok and res[-1]["message"].endswith("(kept on head's front)") and np.isclose(hi[1], -0.25), \
        res[-1]["message"]
    ok, res = c3d("new; add cube box 1; add cube lid 1,1,0.1 --onto box; size box 1,1,0.5")   # (on the floor)
    assert ok and res[-1]["message"] == ("size box: 1x1x0.5m (was 1x1x1m; kept on the ground; lid moved down 0.5m "
                                         "with it)"), res[-1]["message"]
    assert np.isclose(c3d.load().bounds("lid")[0][2], 0.5)


def test_resizing_carries_what_rests_on_its_top(c3d):
    """Final review of E10: the note for a part resting on the resized one offered 'move <part> --onto <o>', which
    centres it on o (an off-centre book jumped into a lamp, a table top went to one leg's middle), named only the
    first part, missed a top on four legs (held_by picks one leg) and moved one level of a stack. A resize carries
    what rides on its top up or down as far as its top moved, x and y kept, a whole stack with what sits on its
    parts' sides; a part that rests on parts that stay too is left on them, and said so."""
    ok, res = c3d("add cube leg 0.1,0.1,0.7; add cube top 1.2,0.8,0.05 --onto leg; add cube book 0.2,0.3,0.05 "
                  "--onto top; move book 0.4,0.2,0; add cube lamp 0.2 --onto top; size top 1.2,0.8,0.1")
    assert ok and res[-1]["message"] == ("size top: 1.2x0.8x0.1m (was 1.2x0.8x0.05m; kept on leg; book and lamp moved "
                                         "up 0.05m with it)"), res[-1]["message"]
    sc = c3d.load()
    lo, hi = sc.bounds("book")
    assert np.allclose((lo + hi) / 2, [0.4, 0.2, 0.825]) and np.isclose(sc.bounds("lamp")[0][2], 0.8)
    ok, res = c3d("new; add sphere bottom 1; add sphere middle 0.7 --onto bottom; add sphere head 0.5 --onto middle; "
                  "add cone nose 0.1 --onto head --side front; size bottom 1.2")
    assert ok and res[-1]["message"].endswith("(x1.2; kept on the ground; middle, head and nose moved up 0.2m with "
                                              "it)"), res[-1]["message"]
    sc = c3d.load()
    assert np.allclose([sc.bounds(n)[0][2] for n in ("middle", "head", "nose")], [1.2, 1.9, 2.1])
    legs = "; ".join(f"add cube leg{i} 0.05,0.05,0.7 --at {x},{y},0" for i, (x, y) in
                     enumerate([(-0.575, -0.375), (0.575, -0.375), (-0.575, 0.375), (0.575, 0.375)], 1))
    ok, res = c3d(f"new; add cube table_top 1.2,0.8,0.05 --at 0,0,0.7; {legs}; size leg1 0.05,0.05,0.75")
    assert ok and res[-1]["message"] == ("size leg1: 0.05x0.05x0.75m (was 0.05x0.05x0.7m; kept on the ground; "
                                         "table_top stays on leg2, leg3 and leg4 (leg1 now reaches 0.05m into it))"), \
        res[-1]["message"]
    assert np.isclose(c3d.load().bounds("table_top")[0][2], 0.7)
    ok, res = c3d("size leg2 0.05,0.05,0.75; size leg3 0.05,0.05,0.75; size leg4 0.05,0.05,0.75")
    assert ok and res[-1]["message"].endswith("table_top moved up 0.05m with it)"), res[-1]["message"]
    lo, hi = c3d.load().bounds("table_top")
    assert np.allclose(lo, [-0.6, -0.4, 0.75]) and np.allclose(hi, [0.6, 0.4, 0.8])
    ok, res = c3d("fit leg1 0.65 height")                               # (the other three hold it up)
    assert ok and res[-1]["message"].endswith("; table_top stays on leg2, leg3 and leg4 (leg1 now ends 0.1m under "
                                              "it))"), res[-1]["message"]
    assert np.isclose(c3d.load().bounds("table_top")[0][2], 0.75)
    ok, res = c3d("new; add cube crate 0.5; add cube box 0.3 --at 1,0,0; scale crate 2")   # (beside it, on the floor)
    sc = c3d.load()
    assert ok and "with it" not in res[-1]["message"] and np.isclose(sc.bounds("box")[0][2], 0)


def test_resizing_says_when_the_bottom_stays_under_the_floor(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("fig", box(1, 1, 1))])        # straddling the floor before and after
    msg = go(path, "fit fig 2")
    assert "bottom z=-1 is under the floor: ground fig stands it on it" in msg, msg
    path = make_scene(tmp_path / "b", [mesh_obj("ball", box(1, 1, 1, center=(0, 0, 3)))])
    assert "floor" not in go(path, "fit ball 2")


def test_a_held_part_grown_through_the_floor_gets_the_lines_that_raise_both(c3d):
    """Final review of E10, then CR9: a lamp hung under a board is kept under it while it grows, so it can grow through
    the floor. 'ground lamp' is refused (it hangs under board) and 'ground lamp --force', the line it gave next, takes
    the lamp off the board (the agent's own floor fact offered the opposite fix). A part hung under another gets the
    two moves that raise both, each running as written: the board up by the depth, then the lamp under it again."""
    ok, res = c3d("add cube board 1,0.3,0.05 --at 0,0,1; add cylinder lamp 0.2,0.4; move lamp --onto board --side "
                  "bottom; fit lamp 1.5 height")
    assert ok and res[-1]["message"].endswith(
        "(kept under board; its bottom is now under the floor, z=-0.5: to raise both: move board 0,0,0.5; move lamp "
        "--onto board --side bottom)"), res[-1]["message"]
    assert "--force" not in res[-1]["message"]
    for line in ("move board 0,0,0.5", "move lamp --onto board --side bottom"):
        ok, res = c3d(line)
        assert ok, res[-1]["message"]
    sc = c3d.load()
    lamp, board = sc.bounds("lamp"), sc.bounds("board")
    assert abs(lamp[0][2]) < 1e-6 and abs(lamp[1][2] - board[0][2]) < 1e-6 and np.isclose(board[0][2], 1.5)
    ok, res = c3d("new; add cube shelf 1,0.3,0.05 --at 0,0,0.3; add cube lamp 0.2 --onto shelf --side bottom; "
                  "scale lamp 3")                                       # (CR9's own case: 0.3 m under the floor)
    assert ok and res[-1]["message"].endswith("to raise both: move shelf 0,0,0.3; move lamp --onto shelf --side "
                                              "bottom)"), res[-1]["message"]
    ok, res = c3d("new; add cube board 1,0.3,0.05 --at 0,0,3; add cylinder lamp 0.2,0.4 --at 3,0,0.5; fit lamp 1.5 "
                  "height")                                             # (held by nothing: the plain line)
    assert ok and "ground lamp puts it on the floor" in res[-1]["message"], res[-1]["message"]


def test_upaxis_stands_a_model_that_crossed_the_floor_on_it(c3d):
    """T10b: figure-up: a lying model centred on the origin was stood up with its bottom at -1, then fit kept it there."""
    ok, res = c3d("add cone figure --radius 0.33 --height 1.99; rotate figure x -90; apply figure; center figure xyz; "
                  "upaxis figure y")
    msg = res[-1]["message"]
    lo, hi = c3d.load().bounds("figure")
    assert ok and abs(lo[2]) < 1e-9 and np.isclose(hi[2], 1.99) and "(stood on the floor: its bottom was under it)" \
        in msg, msg
    ok, res = c3d("fit figure 1.8 height")
    lo, hi = c3d.load().bounds("figure")
    assert ok and abs(lo[2]) < 1e-9 and "kept on the ground" in res[-1]["message"]


def test_upaxis_keeps_a_floating_model_where_it_is(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("statue", box(1, 3, 1, center=(0, 0, 2.5)))])
    msg = go(path, "upaxis statue y")
    lo, hi = wb(path, "statue")
    assert np.allclose((lo + hi) / 2, [0, 0, 2.5]) and "floor" not in msg


def test_face_z_on_a_lying_logo_crossing_the_floor_stands_it_on_it(tmp_path):
    path = make_scene(tmp_path, [mesh_obj("logo", box(3.6, 1.0, 0.2, center=(0, 0, 0)))])   # its front faces up
    msg = go(path, "face logo z")
    lo, hi = wb(path, "logo")
    assert abs(lo[2]) < 1e-9 and np.allclose(hi - lo, [3.6, 0.2, 1.0]) and "stood on the floor" in msg, msg


# ---------------------------------------------------------------- final review: --onto lists, side words, lines

def test_move_onto_a_list_range_or_wildcard(c3d):
    """Real-model spot check RM7: move --onto post..post_6 (Scene.pick) stands a part on top of all of them together,
    centred over them; what moves (and its children) is never part of it; a face is one object's."""
    ok, res = c3d("add cube post 0.1,0.1,1; array post 6 0.5,0,0; add cube rail 2.6,0.1,0.1 --at 5,5,0")
    ok, res = c3d("move rail --onto post..post_6")
    assert ok and res[-1]["message"] == ("move rail: on top of post..post_6 (6 objects, x -0.05..2.55), centred (bottom "
                                         "z=1.00, top z=1.10, center 1.25,0,1.05)"), res[-1]["message"]
    assert res[-1]["data"]["onto"] == ["post", "post_2", "post_3", "post_4", "post_5", "post_6"]
    lo, hi = c3d.load().bounds("rail")
    assert np.allclose(lo, [-0.05, -0.05, 1]) and np.allclose(hi, [2.55, 0.05, 1.1])
    ok, res = c3d("move rail --onto rail,post_2")                     # (what moves is no part of it: post_2 alone)
    assert ok and res[-1]["message"].startswith("move rail: on top of post_2, centred"), res[-1]["message"]
    ok, res = c3d("move rail --onto rail*")
    assert not ok and "rail* names only what it moves" in res[-1]["message"], res[-1]["message"]
    ok, res = c3d("move rail --onto post..post_6 --side front")
    assert not ok and res[-1]["message"].endswith("move: --side front needs one object to go on, and post..post_6 is 6. "
                                                  "on post's front: move rail --onto post --side front")
    sc = c3d.load()                                                    # a child of what moves never holds it up
    sc.add(Obj(name="post_cap", kind="mesh", data=box(0.3, 0.3, 3, center=(5, 5, 1.5)), parent="rail"))
    sc.save(c3d.scene_path)
    ok, res = c3d("move rail --onto post*")
    assert ok and "(6 objects, x -0.05..2.55)" in res[-1]["message"], res[-1]["message"]


def test_side_words_from_a_tool_call_and_lines_with_the_onto_typed(c3d):
    """Review D9: onto 'the floor' and side 'the front' / 'front side' (a tool call's words) failed; the --side error
    line said '--onto <obj>' and 'give --onto alone' always said 'table', though --onto was typed."""
    from chimera3d.ops.transform import side_word
    assert [side_word(w) for w in ("the front", "front side", "Front face", "the back side", "its left", "side")] == \
        ["front", "front", "front", "back", "left", None]
    ok, res = c3d("add cube table 1.2,0.8,0.75; add sphere head 0.5 --at 2,0,0")
    for side in ("'the front'", "'front side'", "'front face'"):
        ok, res = c3d(f"move head --onto table --side {side}")
        assert ok and res[-1]["message"].startswith("move head: on the front (-y) of table"), (side, res[-1]["message"])
    ok, res = c3d("move head --onto table --side frnt")
    assert not ok and res[-1]["message"].endswith("like: move head --onto table --side front"), res[-1]["message"]
    ok, res = c3d("move head 1,0,0 --onto table")
    assert not ok and "give --onto alone, like 'move head --onto table' (it stands head on top of table, centred)" \
        in res[-1]["message"], res[-1]["message"]
    ok, res = c3d("move table 1,0,0 --onto head")
    assert not ok and "like 'move table --onto head' (it stands table on top of head, centred)" in res[-1]["message"]
    ok, res = c3d("move head 1,0,0 --onto floor")
    assert not ok and "like 'move head --onto floor' (it stands head on the floor)" in res[-1]["message"]
    for onto in ("'the floor'", "the floor", "the ground"):
        ok, res = c3d(f"move head 0,0,2; move head --onto {onto}")
        assert ok and "on the floor (bottom z=0.00" in res[-1]["message"], (onto, res[-1]["message"])
    ok, res = c3d("move head --onto the table")
    assert ok and res[-1]["message"].startswith("move head: on top of table, centred"), res[-1]["message"]


def test_move_lines_never_repeat_an_onto_that_names_nothing(c3d):
    """Final review F3: the lines move's errors give put in the --onto typed, so a typo there ('tabel') or a wildcard
    that matches nothing came back in a line that failed as written. The typed --onto when it reads, else the name
    nearest it, else the nearest other object; never what moves."""
    assert c3d("add cube table 1.2,0.8,0.75; add sphere head 0.5 --at 2,0,0")[0]
    for line, want in (("move head --onto tabel --side frnt", "like: move head --onto table --side front"),
                       ("move head --onto post* --side frnt", "like: move head --onto table --side front"),
                       ("move head --onto head --side frnt", "like: move head --onto table --side front"),
                       ("move head 1,0,0 --onto tabel", "like 'move head --onto table' (it stands head on top of "
                                                         "table, centred)"),
                       ("move head 1,0,0 --onto zzzz", "like 'move head --onto table' (it stands head on top of table"),
                       ("move head 1,0,0 --onto head", "like 'move head --onto table' (it stands head on top of table"),
                       ("add cone nose --onto tabel --side frnt", "like: add cone nose --onto table --side front"),
                       ("add cone nose --onto zzzz --side sideways",
                        "like: add cone nose --onto <obj> --side front (one of table, head)"),
                       ("add cube box --onto tabel --side 2", "a size goes after the name: add cube box 2 --onto table")):
        ok, res = c3d(line)
        assert not ok and want in res[-1]["message"], (line, res[-1]["message"])
    ok, res = c3d("move head --onto table --side front")                 # (the line as given runs)
    assert ok and res[-1]["message"].startswith("move head: on the front (-y) of table"), res[-1]["message"]


def test_move_side_typed_apart_with_its_article(c3d):
    """Final review F5 (move's half): '--side the front' typed apart left 'front' in move's offset and --side 'the',
    an error; the words together are the face, as add reads them now."""
    ok, res = c3d("add sphere head 0.5; add cone nose 0.1 --at 2,0,0; move nose --onto head --side the front")
    assert ok and res[-1]["message"].startswith("move nose: on the front (-y) of head"), res[-1]["message"]
    ok, res = c3d("move nose --side its back")
    assert not ok and res[-1]["message"].endswith("move: --side needs --onto: move nose --onto head --side back")


def test_cm5_move_side_with_side_or_face_typed_apart(c3d):
    """CM5 (move's half): 'move box --onto table --side front side' put 'side' in move's offset and answered 'give
    --onto alone'; the words together are the face."""
    assert c3d("add cube table 1,1,0.8; add cube box 0.3 --at 3,0,0")[0]
    for line, way, lo_w, hi_w in (("move box --onto table --side front side", "front (-y)", [-0.15, -0.8, 0.25],
                                   [0.15, -0.5, 0.55]),
                                  ("move box --onto table --side back face", "back (+y)", [-0.15, 0.5, 0.25],
                                   [0.15, 0.8, 0.55]),
                                  ("move box --onto table --side the left side", "left (-x)", [-0.8, -0.15, 0.25],
                                   [-0.5, 0.15, 0.55])):
        ok, res = c3d(line)
        assert ok and res[-1]["message"].startswith(f"move box: on the {way} of table"), (line, res[-1]["message"])
        lo, hi = c3d.load().bounds("box")
        assert np.allclose(lo, lo_w) and np.allclose(hi, hi_w), (line, lo, hi)


def test_move_names_typed_apart_after_onto_get_the_list_line(c3d):
    """Final review F2: 'move rail --onto post post_6' (a list without commas) put post_6 in move's offset and offered
    'move rail --onto post', which stands the 2.6 m rail on the first post alone. Object names typed after --onto's
    object are a list: the line with commas. A face word there is still its face (a snowman's 'top')."""
    assert c3d("add cube post 0.1,0.1,1; array post 6 0.5,0,0; add cube rail 2.6,0.1,0.1 --at 5,5,0")[0]
    for line, want in (("move rail --onto post post_6", "move: a list takes commas: move rail --onto post,post_6"),
                       ("move rail --onto post post_3 post_6",
                        "move: a list takes commas: move rail --onto post,post_3,post_6"),
                       ("move rail --onto post post_2..post_6",
                        "move: a list takes commas: move rail --onto post,post_2..post_6")):
        ok, res = c3d(line)
        assert not ok and res[-1]["message"].endswith(want), (line, res[-1]["message"])
    ok, res = c3d("move rail --onto post,post_6")                         # the line runs: on both, centred
    lo, hi = c3d.load().bounds("rail")
    assert ok and np.allclose(lo, [-0.05, -0.05, 1]) and np.allclose(hi, [2.55, 0.05, 1.1]), res[-1]["message"]
    ok, res = c3d("new; add sphere bottom 1; add sphere middle 0.7 --onto bottom; add sphere top 0.5 --onto middle; "
                  "add cone hat 0.3 --at 3,0,0; move hat --onto bottom middle")
    assert not ok and res[-1]["message"].endswith("move: a list takes commas: move hat --onto bottom,middle")
    ok, res = c3d("move hat --onto middle top")                           # (a face word: its top, as before)
    assert ok and res[-1]["message"].startswith("move hat: on top of middle, centred"), res[-1]["message"]


# ------------------------------------------------------------- R6 real runs: arrays, apply, size (CR3, CR5, CR7-CR8)

def test_cr3_an_array_step_of_0_is_refused_with_a_row_that_runs(c3d):
    """qwen3.5:2b on the fence: 'array post1 6 0,0,0' answered 'array post1: 6 objects step 0,0,0 (post1..post1_6)':
    six copies in one place, never a row. It is an error with the line that steps by the post's width and a quarter
    (what the step left out does); that line runs and makes a row."""
    ok, res = c3d("add cube post1 0.1,0.1,1")
    for line in ("array post1 6 0,0,0", "array post1 6 0", "array post1 6 --offset 0,0,0",
                 "array post1 6 0,0,0 --join"):
        ok, res = c3d(line)
        msg = res[-1]["message"]
        assert not ok and msg.startswith("error: array: a step of 0,0,0 puts every copy in the same place. like: "
                                         "array post1 6 0.13,0,0"), (line, msg)
    assert set(c3d.load().objects) == {"post1"}                            # (nothing was made)
    ok, res = c3d("array post1 6 0.13,0,0")
    sc = c3d.load()
    xs = sorted(float(sc.bounds(n)[0][0]) for n in sc.objects)
    assert ok and len(xs) == 6 and np.allclose(np.diff(xs), 0.13), xs


def test_cr5_apply_on_a_part_as_add_made_it_has_nothing_to_bake(c3d):
    """qwen3.5:2b typed 'apply table-top' on four fresh parts; each answered 'transforms baked into 24 verts; location
    0,0,0 ...' and moved the part's origin off it, to 0,0,0. A part as add made it (no move, turn or scale since) has
    nothing to bake: said plainly, nothing changes. A part moved, turned or resized since is baked as before (its origin
    goes to 0,0,0: 'move rifle ...; apply rifle' puts a rifle's grip there)."""
    ok, res = c3d("add cube table-top 1.2,0.8,0.05; add cube leg-2 0.05,0.05,0.75 --at 1,0,0; "
                  "add cube lamp 0.2 --onto table-top")
    for name in ("table-top", "leg-2", "lamp"):
        before = c3d.load().objects[name].location
        ok, res = c3d(f"apply {name}")
        assert ok and res[-1]["message"] == f"apply {name}: nothing to bake: it has no move, turn or scale", \
            res[-1]["message"]
        assert np.allclose(c3d.load().objects[name].location, before)
    ok, res = c3d("apply all")
    assert ok and res[-1]["message"] == "apply all (3 objects): nothing to bake: they have no move, turn or scale"
    ok, res = c3d("move leg-2 0,1,0; apply leg-2")
    sc = c3d.load()
    assert ok and res[-1]["message"] == ("apply leg-2: transforms baked into 24 verts; location 0,0,0 rot 0,0,0 "
                                         "scale 1"), res[-1]["message"]
    assert np.allclose(sc.objects["leg-2"].location, 0) and np.allclose(sc.bounds("leg-2")[0], [0.975, 0.975, 0])
    for line in ("rotate table-top z 90", "scale lamp 2"):
        ok, res = c3d(f"{line}; apply {line.split()[1]}")
        assert ok and "transforms baked into" in res[-1]["message"], res[-1]["message"]
    ok, res = c3d("new; add cube post 0.1,0.1,1; array post 6 0.5,0,0; apply post_3; move post 1,0,0; "
                  "array post 2 0,2,0; apply post_2_2")                 # (copies of a part as add made it: the same)
    assert ok and res[3]["message"] == "apply post_3: nothing to bake: it has no move, turn or scale", res[3]
    assert "transforms baked into" in res[-1]["message"], res[-1]["message"]
    ok, res = c3d("new; add cube rifle 0.238,0.9,0.176; move rifle -0.087,-0.173,-0.071; apply rifle; "
                  "rotate rifle z 180 --about origin")                  # (the grip at the origin, as the bench's)
    lo, hi = c3d.load().bounds("rifle")
    assert ok and np.allclose(lo, [-0.032, -0.277, -0.071], atol=2e-3) and np.allclose(hi, [0.206, 0.623, 0.105],
                                                                                        atol=2e-3)


def test_cr7_the_slab_line_for_a_floor_plane_keeps_what_stands_on_it(c3d):
    """'size floor 4,4,0.1' on a floor plane at z=0 with a ball on it offered 'delete floor; add cube floor 4,4,0.1':
    add's --at is the bottom, so the slab's top ended 0.1 m into the ball. Parts resting on the plane (on the floor
    too) keep resting on it: the slab goes down, its top where the plane was. With nothing on it, it still grows up."""
    ok, res = c3d("add plane floor 4; add sphere ball 0.6 --onto floor; size floor 4,4,0.1")
    msg = res[-1]["message"]
    assert ok and msg.endswith("for a slab: delete floor; add cube floor 4,4,0.1 --at 0,0,-0.1)"), msg
    ok, res = c3d(msg.rsplit("for a slab: ", 1)[1].rstrip(")"))           # (run as written)
    sc = c3d.load()
    lo, hi = sc.bounds("floor")
    assert ok and np.allclose(hi - lo, [4, 4, 0.1]) and np.isclose(hi[2], 0) and np.isclose(sc.bounds("ball")[0][2], 0)
    ok, res = c3d("new; add plane floor 4; size floor 4,4,0.1")              # (nothing on it: up, out of the floor)
    assert ok and res[-1]["message"].endswith("for a slab: delete floor; add cube floor 4,4,0.1)"), res[-1]["message"]


@pytest.mark.parametrize("line,want", [
    ("size ball thickness 0.1", (1, 1, 0.1)),
    ("size ball 0.2 thick", (1, 1, 0.2)),
    ("size ball thick 10cm", (1, 1, 0.1)),
    ("size ball thickness=0.3", (1, 1, 0.3)),
    ("size ball radius 0.3", (0.6, 0.6, 0.6)),
    ("size ball diameter 2", (2, 2, 2)),
    ("size ball height 2", (1, 1, 2)),
    ("size ball tall 2", (1, 1, 2)),
    ("size ball wide 2", (2, 1, 1)),
    ("size ball deep 2", (1, 2, 1)),
    ("size ball length 3", (3, 1, 1)),
])
def test_cr8_size_reads_its_side_words_typed_without_dashes(c3d, line, want):
    """'size ball thickness 0.1' answered "size: can't read 'thickness 0.1'"; the side words (thickness and thick: its
    thinnest side, radius and diameter: a round part's sides across, and the ones it read already) run as typed."""
    ok, res = c3d("add sphere ball 1; " + line)
    assert ok, res[-1]["message"]
    lo, hi = c3d.load().bounds("ball")
    assert np.allclose(hi - lo, want, atol=1e-6), (line, hi - lo)


def test_cr8_side_words_on_a_flat_or_square_part(c3d):
    """On a floor plane its thickness is its flat side, which size keeps flat with the slab line (that line runs); a
    box has no radius; a word with no metres says what to type."""
    ok, res = c3d("add plane floor 4; size floor thickness 0.1")
    msg = res[-1]["message"]
    assert ok and msg.endswith("for a slab: delete floor; add cube floor 4,4,0.1)"), msg
    ok, res = c3d(msg.rsplit("for a slab: ", 1)[1].rstrip(")"))
    assert ok and np.allclose(np.subtract(*c3d.load().bounds("floor")[::-1]), [4, 4, 0.1])
    ok, res = c3d("new; add cube box 2,1,0.5; size box thickness 0.1")
    assert ok and np.allclose(np.subtract(*c3d.load().bounds("box")[::-1]), [2, 1, 0.1])
    ok, res = c3d("size box radius 0.3")
    assert not ok and "box is not round, so it has no radius" in res[-1]["message"]
    ok, res = c3d("size box thick")
    assert not ok and res[-1]["message"].endswith("size: 'thick' needs metres next to it, like: size box thick 0.1")
    ok, res = c3d("size box thick 0.1")
    assert ok


# ---------------------------------------------------------------- R6 review: size's side words (F7), info (F8)

def test_cr8_f7_side_words_never_take_a_side_another_word_names_and_their_lines_run(c3d):
    """'size panel width 2 thickness 0.1' on a panel 0.05 m thick along x set x to 0.1 and dropped 'width 2'; 'size
    box radius' on a box offered 'size box radius 0.1', which fails (not round); 'size all radius 0.5' named a ball
    the scene did not have; and a line size could not read was quoted as its reading ('3 2 1 z 0.1'). Each error
    now offers a line that runs."""
    ok, res = c3d("add cube panel 0.05,1,1; size panel width 2 thickness 0.1")
    msg = res[-1]["message"]
    assert not ok and msg.endswith("size: thickness and width both set panel's x side (0.05 m now): give each side "
                                   "once, like: size panel x 0.1"), msg
    assert np.allclose(np.subtract(*c3d.load().bounds("panel")[::-1]), [0.05, 1, 1])     # (nothing changed)
    ok, res = c3d("size panel x 0.1; size panel height 2 thickness 0.02")    # (two sides: each its own)
    assert ok and np.allclose(np.subtract(*c3d.load().bounds("panel")[::-1]), [0.02, 1, 2]), res[-1]["message"]
    ok, res = c3d("new; add cube box 1; size box radius")
    msg = res[-1]["message"]
    assert not ok and msg.endswith("size: box is not round, so it has no radius: size box 1,1,1 is its size now "
                                   "(change the numbers)"), msg
    ok, res = c3d("size box 1,1,1")
    assert ok
    ok, res = c3d("new; add sphere sun 1; add cube moon 0.3 --at 3,0,0")
    for line, tail in (("size all radius 0.5", "like size sun radius 0.5"),
                       ("size all --radius 0.5", "like size sun --radius 0.5"),
                       ("size all diameter 2", "like size sun diameter 1"),
                       ("size sun radius", "like: size sun radius 0.5")):
        ok, res = c3d(line)
        msg = res[-1]["message"]
        assert not ok and msg.endswith(tail) and "ball" not in msg, (line, msg)
        ok, res = c3d(msg.rsplit("like", 1)[1].lstrip(": "))
        assert ok, (line, res[-1]["message"])
    ok, res = c3d("new; add cube box 1; add cube b2 1 --at 2,0,0; size all radius 0.5")    # (none round: box's line)
    assert not ok and res[-1]["message"].endswith("size box 1,1,1 is its size now (change the numbers)")
    ok, res = c3d("new; add cube box 2,1,0.5; size box 3,2,1 thickness 0.1")
    msg = res[-1]["message"]
    assert not ok and "can't read '3,2,1 thickness 0.1'" in msg, msg


def test_cr5_f8_info_reads_as_before_for_a_part_as_added(c3d):
    """add's place for apply (CR5) showed in info's meta line ('meta: added_at, shape'): it is kept in add's own record
    of the shape now, so info reads as before; apply still has nothing to bake on such a part, or its copies."""
    ok, res = c3d("add cube box 1 --at 1,0,0; info box")
    assert ok and res[-1]["message"].splitlines()[-1] == "  meta: shape", res[-1]["message"]
    ok, res = c3d("array box 2 2,0,0; info box_2; apply box_2")
    assert ok and res[-2]["message"].splitlines()[-1] == "  meta: shape", res[-2]["message"]
    assert res[-1]["message"] == "apply box_2: nothing to bake: it has no move, turn or scale", res[-1]["message"]
    ok, res = c3d("move box 1,0,0; apply box")
    assert ok and res[-1]["message"].startswith("apply box: transforms baked into 24 verts"), res[-1]["message"]


# ---------------------------------------------------------------- R6: a list, range or wildcard where the object goes (CN3)

_POSTS = "add cube post1 0.1; add cube post2 0.1 --at 0.5,0,0.2; add cube post3 0.1 --at 1,0,0"
_RAIL = "; add sphere rail 0.3 --at 0,2,0.5"


def _state(path, names=("post1", "post2", "post3", "rail", "post1_2", "post2_2", "post3_2")):
    """Each object's world box, visibility, looks and triangle count, rounded: what a command changed."""
    sc = Scene.load(path)
    out = {}
    for n in names:
        o = sc.objects.get(n)
        if o is None:
            continue
        b = sc.bounds(o)
        out[n] = (None if b is None else np.round(np.concatenate(b), 6).tolist(), o.visible,
                  [(sc.materials[m].preset, tuple(round(c, 4) for c in sc.materials[m].color)) for m in o.materials],
                  o.data.n_faces if o.kind == "mesh" else None)
    return out


@pytest.mark.parametrize("group", ["post1..post3", "post*", "post1,post2,post3"])
@pytest.mark.parametrize("line", [
    "size G 0.1,0.1,1", "size G 2", "fit G 2", "fit G 1 height", "scale G 2", "scale G 0.5,1,1", "move G 0,0,0.5",
    "move G 0,0,-0.5", "rotate G z 45", "ground G", "center G", "center G xyz", "color G white", "material G gold",
    "gradient G red blue", "hide G", "upaxis G y", "face G x", "apply G", "duplicate G", "smooth G", "decimate G 0.5",
    "lowpoly G", "subdivide G", "normals G flip", "mirror G x", "merge G", "clean G", "fill-holes G", "solidify G 0.01"])
def test_cn3_a_group_in_the_object_slot_means_what_all_means_for_those_objects(tmp_path, group, line):
    """'size post1..post6 0.1,0.1,1', 'size post* ...', 'color post1,post2 white', 'move post1..post6 0,0,0.5' said "no
    object named 'post1..post6'", while 'move rail --onto post1..post6' read the group. Every command that takes 'all'
    takes the groups --onto takes, and does to those objects what 'all' does to every object (the posts alone): the
    same change, the same answer with the group where 'all' was; nothing else moves."""
    a, b = str(tmp_path / "group.c3d"), str(tmp_path / "all.c3d")
    assert run("new; " + _POSTS + _RAIL, scene=a)[0] and run("new; " + _POSTS, scene=b)[0]
    rail = _state(a)["rail"]
    ok, res = run(line.replace("G", group), scene=a)
    got = res[-1]["message"]
    ok_all, res_all = run(line.replace("G", "all"), scene=b)
    want = res_all[-1]["message"]
    assert ok and ok_all, (got, want)
    assert got == re.sub(r"\ball\b", group, want), (got, want)       # (the lines it offers name the group too)
    sa, sb = _state(a), _state(b)
    assert sa["rail"] == rail and all(sa[k] == sb[k] for k in sb), (sa, sb)


def test_cn3_the_answer_names_the_group_where_it_names_all(tmp_path):
    """The answers word for word: 'size post1..post3: 3 objects, each ...' as 'size all: 3 objects, each ...'; a line
    an answer offers names the group (it runs, and moves those objects only)."""
    def fresh(name):
        p = str(tmp_path / f"{name}.c3d")
        assert run("new; add cube post1 0.1; add cube post2 0.1 --at 0.5,0,0; add cube post3 0.1 --at 1,0,0" + _RAIL,
                   scene=p)[0]
        return p
    p = fresh("a")
    ok, res = run("size post1..post3 0.1,0.1,1; fit post* 2; color post1,post2 white; hide post1,post2; "
                  "show post1,post2", scene=p)
    msgs = [r["message"] for r in res]
    assert ok and msgs[0] == "size post1..post3: 3 objects, each 0.1x0.1x1m", msgs
    assert msgs[1] == "fit post* (3 objects): width 2m (x1.82). size 2x0.18x1.82m (kept on the ground)", msgs
    assert msgs[2] == "color 2 objects: #ffffff" and msgs[3] == "hide post1,post2: 2 now hidden (post1, post2)", msgs
    assert msgs[4] == "show post1,post2: 2 now visible (post1, post2)", msgs
    p = fresh("b")
    rail = _state(p)["rail"]
    ok, res = run("move post1..post3 0,0,-0.5", scene=p)
    msg = res[-1]["message"]
    assert ok and msg.endswith("now 0.50m under the floor: 'ground post1..post3' stands it on the floor"), msg
    ok, res = run("ground post1..post3; center post*", scene=p)
    assert ok and res[0]["message"] == "ground post1..post3 (3 objects): bottom at z=0 (moved up 0.5m)", res[0]
    assert res[1]["message"].endswith("to 0,0,0 too: center post* xyz)"), res[1]["message"]
    ok, res = run("center post* xyz", scene=p)
    assert ok and _state(p)["rail"] == rail


def test_cn3_a_list_typed_with_spaces_after_its_commas_is_one_list(tmp_path):
    """Small models type 'color snowman_bottom, snowman_middle, snowman_top white': a list with a space after each
    comma is one list in the object slot, as --onto reads 'leg, leg_2'; 'the' before it is dropped; a lone trailing
    comma is the object itself."""
    p = str(tmp_path / "s.c3d")
    assert run("new; add sphere snowman_bottom 0.6; add sphere snowman_middle 0.45 --onto snowman_bottom; "
               "add sphere snowman_top 0.3 --onto snowman_middle; add cone nose 0.1 --at 0,-0.2,1.2", scene=p)[0]
    ok, res = run("color snowman_bottom, snowman_middle, snowman_top white; color the snowman_top, nose orange; "
                  "size snowman_bottom, snowman_middle 0.5; color snowman_bottom, red", scene=p)
    msgs = [r["message"] for r in res]
    assert ok and msgs[0] == "color 3 objects: #ffffff" and msgs[1].startswith("color 2 objects: #"), msgs
    assert msgs[2] == "size snowman_bottom,snowman_middle: 2 objects, each 0.5x0.5x0.5m", msgs
    assert msgs[3].startswith("color snowman_bottom: #e01b24"), msgs


def test_cn3_a_group_that_names_nothing_keeps_its_error_and_a_wrong_piece_is_named(tmp_path):
    """A group that names nothing gets the error any word naming nothing gets ("no object named 'foo*'" and its
    hints); a piece of a list or range that names nothing is named; a command that takes one object (array) reads a
    group as before; a light typed by name in a list is that light, as alone, for a command that takes it (move), and
    the kind error for one that does not (size)."""
    p = str(tmp_path / "s.c3d")
    assert run("new; " + _POSTS + _RAIL + "; light point key --at 0,0,3", scene=p)[0]
    for line, start in [("size foo* 1", "error: no object named 'foo*'. objects: "),
                        ("size foo..bar 1", "error: no object named 'foo..bar'. objects: "),
                        ("move foo,bar 0,0,1", "error: no object named 'foo,bar'. objects: "),
                        ("color foo* red", "error: no object named 'foo*'. "),
                        ("size post1..post9 1", "error: no object named 'post9'. did you mean "),
                        ("array post1..post3 3", "error: no object named 'post1..post3'. did you mean "),
                        ("size key,post1 1", "error: 'key' is a light; size works on meshes/points/splats: ")]:
        ok, res = run(line, scene=p)
        assert not ok and res[-1]["message"].startswith(start), (line, res[-1]["message"])
    ok, res = run("move key,post1 0,0,1", scene=p)
    sc = Scene.load(p)
    assert ok and np.allclose(sc.objects["key"].location, (0, 0, 4)) and \
        np.allclose(sc.bounds(sc.objects["post1"])[0][2], 1.0), res[-1]["message"]


@pytest.mark.parametrize("typed", ["post1 and post2", "post1 post2", "post1+post2", "post1 & post2", "post1;post2",
                                   "post1, post2", "the post1 and the post2", "POST1 and Post2"])
@pytest.mark.parametrize("line,offered", [
    ("move G 0,0,-0.5", r"'(ground \S+)' stands it on the floor$"),
    ("upaxis G y", r"upside down now\? (upaxis \S+ -z)$"),
    ("center G", r"to 0,0,0 too: (center \S+ xyz)\)$")])
def test_cn3_1_a_list_typed_with_spaces_or_and_is_named_as_it_runs(tmp_path, typed, line, offered):
    """A tool call's obj 'post1 and post2' (or 'post1 post2', 'post1+post2', 'post1 & post2', 'post1;post2') ran on
    those posts while the answer called them 'all' and offered 'ground post1 and post2' (which did not run), 'upaxis
    all -z' (which turned the rail and post3 too) or 'center all xyz'. The answer names them in one word that runs,
    'post1,post2' (their own names), and the line it offers runs on those two posts only."""
    from chimera3d.cli import run_lines
    p = str(tmp_path / "s.c3d")
    assert run("new; add cube post1 0.1; add cube post2 0.1 --at 0.5,0,0; add cube post3 0.1 --at 1,0,0" + _RAIL,
               scene=p)[0]
    keep = {n: v for n, v in _state(p).items() if n in ("post3", "rail")}
    ok, res = run_lines([line.replace("G", f"'{typed}'")], p)
    msg = res[-1]["message"]
    head = line.split()[0]
    assert ok and msg.startswith(f"{head} post1,post2 (2 objects): ") and " all" not in msg, msg
    m = re.search(offered, msg)
    assert m and m.group(1).split()[1] == "post1,post2", msg
    ok, res = run_lines([m.group(1)], p)
    assert ok and res[-1]["message"].startswith(f"{m.group(1).split()[0]} post1,post2 (2 objects): "), res[-1]["message"]
    assert {n: v for n, v in _state(p).items() if n in keep} == keep


def test_cn3_1_one_name_with_a_space_keeps_its_error_and_a_spaced_list_arrives_as_a_group():
    """Words typed apart by spaces alone are a list only when each names an object: 'the box', 'red box' and 'box
    please' (one wrong name) keep the error that names the word and its likely object ("no object named 'the box'.
    did you mean box?"), never "no object named 'the'"; 'post1 and post2' reaches the command as the group
    'post1,post2', and a range typed with spaces ('post1 .. post3') is that range."""
    from chimera3d import registry as R
    from chimera3d.cli import load_commands
    from chimera3d.scene import Group
    load_commands()
    sc = Scene()
    for i, n in enumerate(("post1", "post2", "post3", "box")):
        o = sc.add(Obj(name=n, kind="mesh", data=box(0.1, 0.1, 0.1, center=(i * 0.5, 0, 0.05))))
        assert o.name == n
    move = R.lookup("move")
    for typed, want in [("post1 and post2", "post1,post2"), ("post1 post2", "post1,post2"),
                        ("post1+post2", "post1,post2"), ("post1 .. post3", "post1..post3"),
                        ("the post1, the post3", "post1,post3")]:
        kw = R.parse_ex(move, [typed, "0,0,1"], sc)[0]
        assert isinstance(kw["obj"], Group) and kw["obj"] == want, (typed, kw)
    for typed in ("the box", "red box", "box please"):
        kw = R.parse_ex(move, [typed, "0,0,1"], sc)[0]
        assert not isinstance(kw["obj"], Group) and not sc.is_group(typed), (typed, kw)
        with pytest.raises(Exception) as e:
            sc.select(typed)
        assert str(e.value).startswith(f"no object named '{typed}'"), str(e.value)

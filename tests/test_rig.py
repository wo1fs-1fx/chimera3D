"""Editing a kept skeleton by hand (chimera3d/rig_edit.py, ops/rig_ops.py): the Rig tools' view of rig.py's skeleton,
bone turns and moves, straighten, skin weights, and how each lands back in rig.py's form (the fragment, the skins'
inverse bind matrices, the mesh's vertices as its rest pose's skin)."""
import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

import rigkit as K
from chimera3d import rig as RG
from chimera3d import rig_edit as RE
from chimera3d.cli import Session, load_commands
from chimera3d.io import load_file
from chimera3d.scene import C3DError, Scene


# ------------------------------------------------------------------------------------------------ fixtures

def tube(x0=0.0, x1=1.0, n_ring=12, n_len=41, radius=0.05):
    """A closed tube along glTF x from x0 to x1 (glTF's axes; c3d's x is glTF's x), its two cap centres last."""
    xs = np.linspace(x0, x1, n_len)
    a = np.linspace(0, 2 * math.pi, n_ring, endpoint=False)
    pos = np.array([[x, radius * math.cos(t), radius * math.sin(t)] for x in xs for t in a])
    faces = []
    for i in range(n_len - 1):
        for k in range(n_ring):
            p0, p1 = i * n_ring + k, i * n_ring + (k + 1) % n_ring
            q0, q1 = p0 + n_ring, p1 + n_ring
            faces += [[p0, q0, p1], [p1, q0, q1]]
    c0, c1 = len(pos), len(pos) + 1
    pos = np.vstack([pos, [[x0, 0, 0], [x1, 0, 0]]])
    last = (n_len - 1) * n_ring
    for k in range(n_ring):
        faces.append([c0, (k + 1) % n_ring, k])
        faces.append([c1, last + k, last + (k + 1) % n_ring])
    if x1 < x0:                                        # (the left tube mirrored: its faces turned outward again)
        faces = [[f[0], f[2], f[1]] for f in faces]
    return pos.astype(np.float32), np.array(faces, dtype=np.uint16)


def _skinned(d, pos, faces, joints, weights):
    w = np.zeros((len(pos), 4), np.float32)
    w[:, 0] = weights
    j = np.zeros((len(pos), 4), np.uint8)
    j[:, 0] = joints
    return {"attributes": {"POSITION": d.acc(pos, 5126, "VEC3", minmax=True), "JOINTS_0": d.acc(j, 5121, "VEC4"),
                           "WEIGHTS_0": d.acc(w, 5126, "VEC4")},
            "indices": d.acc(faces.reshape(-1), 5123, "SCALAR")}


def arm_glb(path, clip=True, hand_keys=False):
    """An arm along +x: joints shoulder_l (0), lowerarm_l (0.5), hand_l (0.9), hand_end_l (1.0) under a top node
    'rig', bound in their rest pose; a tube weighted rigidly by x (shoulder < 0.5, forearm < 0.9, hand). clip: 'Bend'
    turns the elbow 90 degrees about glTF z (x toward glTF y, c3d z) and keys its translation; hand_keys: it also keys
    hand_l's translation (0.4 along x)."""
    d = K.Doc()
    pos, faces = tube()
    x = pos[:, 0]
    jn = np.where(x < 0.5, 0, np.where(x < 0.9, 1, 2))
    d.doc["meshes"] = [{"name": "arm", "primitives": [_skinned(d, pos, faces, jn, 1.0)]}]
    d.doc["nodes"] = [{"name": "rig", "children": [1]},
                      {"name": "shoulder_l", "children": [2]},
                      {"name": "lowerarm_l", "translation": [0.5, 0, 0], "children": [3]},
                      {"name": "hand_l", "translation": [0.4, 0, 0], "children": [4]},
                      {"name": "hand_end_l", "translation": [0.1, 0, 0]},
                      {"name": "arm", "mesh": 0, "skin": 0}]
    worlds = [K.trs((0, 0, 0)), K.trs((0.5, 0, 0)), K.trs((0.9, 0, 0)), K.trs((1.0, 0, 0))]
    ib = np.stack([np.linalg.inv(m) for m in worlds]).astype(np.float32)
    d.doc["skins"] = [{"joints": [1, 2, 3, 4], "inverseBindMatrices": d.acc(
        np.ascontiguousarray(ib.transpose(0, 2, 1)).reshape(-1, 16), 5126, "MAT4")}]
    d.doc["scenes"] = [{"nodes": [0, 5]}]
    if clip:
        t = d.acc(np.array([0.0, 1.0], np.float32), 5126, "SCALAR", minmax=True)
        q = np.array([[0, 0, 0, 1], K.quat_axis((0, 0, 1), 90)], np.float32)
        tr = np.array([[0.5, 0, 0], [0.5, 0, 0]], np.float32)
        samplers = [{"input": t, "output": d.acc(q, 5126, "VEC4")}, {"input": t, "output": d.acc(tr, 5126, "VEC3")}]
        channels = [{"sampler": 0, "target": {"node": 2, "path": "rotation"}},
                    {"sampler": 1, "target": {"node": 2, "path": "translation"}}]
        if hand_keys:
            samplers.append({"input": t, "output": d.acc(np.array([[0.4, 0, 0], [0.4, 0, 0]], np.float32), 5126,
                                                         "VEC3")})
            channels.append({"sampler": 2, "target": {"node": 3, "path": "translation"}})
        d.doc["animations"] = [{"name": "Bend", "samplers": samplers, "channels": channels}]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(d.glb())
    return path


def two_arms_glb(path):
    """Two arms along +x and -x: upperarm_l (x 0.2) with hand_l (0.7), upperarm_r (-0.2) with hand_r (-0.7), under
    'rig'; a tube on each, weighted rigidly by the bone it is on (the left forearm part 70/30 with the hand)."""
    d = K.Doc()
    pl, fl = tube(0.2, 1.0)
    pr, fr = tube(-0.2, -1.0)
    jl = np.where(pl[:, 0] < 0.7, 0, 1)
    jr = np.where(pr[:, 0] > -0.7, 2, 3)
    d.doc["meshes"] = [{"name": "arms", "primitives": [_skinned(d, pl, fl, jl, 1.0), _skinned(d, pr, fr, jr, 1.0)]}]
    d.doc["nodes"] = [{"name": "rig", "children": [1, 3]},
                      {"name": "upperarm_l", "translation": [0.2, 0, 0], "children": [2]},
                      {"name": "hand_l", "translation": [0.5, 0, 0]},
                      {"name": "upperarm_r", "translation": [-0.2, 0, 0], "children": [4]},
                      {"name": "hand_r", "translation": [-0.5, 0, 0]},
                      {"name": "arms", "mesh": 0, "skin": 0}]
    worlds = [K.trs((0.2, 0, 0)), K.trs((0.7, 0, 0)), K.trs((-0.2, 0, 0)), K.trs((-0.7, 0, 0))]
    ib = np.stack([np.linalg.inv(m) for m in worlds]).astype(np.float32)
    d.doc["skins"] = [{"joints": [1, 2, 3, 4], "inverseBindMatrices": d.acc(
        np.ascontiguousarray(ib.transpose(0, 2, 1)).reshape(-1, 16), 5126, "MAT4")}]
    d.doc["scenes"] = [{"nodes": [0, 5]}]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(d.glb())
    return path


def scene_of(path):
    sc = load_file(str(path))
    o = next(o for o in sc.objects.values() if o.kind == "mesh")
    assert sc.rig_of(o) is not None
    return sc, o


def run(sc_path, *lines):
    load_commands()
    ses = Session(str(sc_path))
    out = [ses.run_line(line) for line in lines]
    ses.save()
    return out


def glb_doc(path):
    data = Path(path).read_bytes()
    n = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + n])


# ------------------------------------------------------------------------------------------------ the view

def test_the_kept_skeleton_as_the_rig_tools_see_it(tmp_path):
    sc, o = scene_of(arm_glb(tmp_path / "arm.glb"))
    sk = RE.skeleton(sc, o)
    assert sk.nodes == ["rig", "shoulder_l", "lowerarm_l", "hand_l", "hand_end_l"] and list(sk.parents) == \
        [-1, 0, 1, 2, 3]
    assert sk.joint_names == ["shoulder_l", "lowerarm_l", "hand_l", "hand_end_l"] and RE.fitted_joints(sk) == []
    heads = RE.bind_heads(sk)
    assert np.allclose(heads[:, 0], [0, 0.5, 0.9, 1.0], atol=1e-6) and np.allclose(heads[:, 1:], 0, atol=1e-6)
    m = o.data
    p, _ = RE.skin(m.positions, m.joints, m.weights, RE.skin_mats(sk, RE.node_worlds(sk)))
    assert np.allclose(p, m.positions, atol=1e-6)            # (the rest pose leaves a mesh bound in it where it is)
    w = RE.node_worlds(sk, RE.pose_trs(sk, sk.clips[0], 1.0))
    p, _ = RE.skin(m.positions, m.joints, m.weights, RE.skin_mats(sk, w))
    assert np.allclose(p[m.n_verts - 1], [0.5, 0, 0.5], atol=1e-5)      # (the hand's cap turned up about the elbow)
    half = RE.node_worlds(sk, RE.pose_trs(sk, sk.clips[0], 0.5))[sk.joints[2]][:3, 3]
    assert np.allclose(half, [0.5 + 0.4 * math.cos(math.radians(45)), 0, 0.4 * math.sin(math.radians(45))], atol=1e-5)
    bp, bn, moved = RE.bind_pose(sc, o)
    assert not moved.any() and np.array_equal(bp, m.positions.astype(np.float64))
    assert RE.skeleton(sc, o) is sk                           # (made once for the same bytes)


def test_mirror_names():
    for a, b in [("hand_l", "hand_r"), ("index_04_leaf_l", "index_04_leaf_r"), ("Hand.L", "Hand.R"),
                 ("mixamorig:LeftArm", "mixamorig:RightArm"), ("L_thigh", "R_thigh"), ("thigh_R", "thigh_L")]:
        assert RE.mirror_name(a) == b and RE.mirror_name(b) == a
    for mid in ("Head", "spine_01", "pelvis", "root", "neck_01"):
        assert RE.mirror_name(mid) is None


# ------------------------------------------------------------------------------------------------ bones

def test_turning_a_bone_fits_the_skeleton_and_the_rest_pose_bends_the_mesh_to_it(tmp_path):
    sc, o = scene_of(arm_glb(tmp_path / "arm.glb"))
    before = RE.skeleton(sc, o)
    p0 = o.data.positions.copy()
    assert RE.turn(sc, o, 1, (0, 1, 0), 30) == [1]               # the forearm down 30 degrees about y, at the elbow
    sk = RE.skeleton(sc, o)
    heads = RE.bind_heads(sk)
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    assert np.allclose(heads[0], 0, atol=1e-6) and np.allclose(heads[1], [0.5, 0, 0], atol=1e-6)   # (elbow stays)
    assert np.allclose(heads[2], [0.5 + 0.4 * c, 0, -0.4 * s], atol=1e-6)                         # (hand swung)
    assert RE.fitted_joints(sk) == [1, 2, 3] and sc.rig_of(o) is not None
    # its vertices are the rest pose's skin: the forearm bent up by 30 degrees; as bound, it stayed where it was
    tip = o.data.n_verts - 1
    assert np.allclose(o.data.positions[tip], [0.5 + 0.5 * c, 0, 0.5 * s], atol=1e-5)
    upper = p0[:, 0] < 0.5
    assert np.array_equal(o.data.positions[upper], p0[upper])      # (the upper arm's: not moved by a byte)
    bp, _, moved = RE.bind_pose(sc, o)
    assert np.allclose(bp, p0, atol=1e-5) and moved.any()
    # the animations are the skeleton's: unchanged
    w0 = RE.node_worlds(before, RE.pose_trs(before, before.clips[0], 1.0))[before.joints]
    w1 = RE.node_worlds(sk, RE.pose_trs(sk, sk.clips[0], 1.0))[sk.joints]
    assert np.allclose(w0, w1, atol=1e-6) and np.allclose(sk.rest, before.rest)


def test_moving_a_joint_moves_the_pivot_and_the_mesh_stays(tmp_path):
    sc, o = scene_of(arm_glb(tmp_path / "arm.glb"))
    p0 = o.data.positions.copy()
    assert RE.move(sc, o, 2, (-0.1, 0, 0)) == [2]                   # the wrist 10 cm toward the elbow
    sk = RE.skeleton(sc, o)
    heads = RE.bind_heads(sk)
    assert np.allclose(heads[2], [0.8, 0, 0], atol=1e-6) and np.allclose(heads[3], [0.9, 0, 0], atol=1e-6)
    assert np.allclose(sk.rest[3, 0:3], [0.3, 0, 0], atol=1e-6)                 # (the skeleton's own offset)
    assert np.allclose(o.data.positions, p0, atol=1e-6) and RE.fitted_joints(sk) == []
    sc, o = scene_of(arm_glb(tmp_path / "arm2.glb"))
    RE.move(sc, o, 2, (-0.1, 0, 0), children=False)
    sk = RE.skeleton(sc, o)
    assert np.allclose(RE.bind_heads(sk)[3], [1.0, 0, 0], atol=1e-6) and np.allclose(sk.rest[4, 0:3], [0.2, 0, 0],
                                                                                       atol=1e-6)
    assert np.allclose(o.data.positions, p0, atol=1e-6) and RE.fitted_joints(sk) == []


def test_moving_a_joint_shifts_its_animation_keys_too(tmp_path):
    sc, o = scene_of(arm_glb(tmp_path / "arm.glb", hand_keys=True))
    RE.move(sc, o, 2, (-0.1, 0, 0))
    sk = RE.skeleton(sc, o)
    c = sk.clips[0]
    row = next(r for r in range(len(c.channels)) if c.channels[r, 0] == 3 and c.channels[r, 1] == 0)
    assert np.allclose(c.keys(row)[1], [[0.3, 0, 0], [0.3, 0, 0]], atol=1e-6)
    w = RE.node_worlds(sk, RE.pose_trs(sk, c, 0.0))
    assert np.allclose(w[sk.joints[2]][:3, 3], [0.8, 0, 0], atol=1e-6)
    # the fragment stays compact: one accessor per use, nothing left over
    rg = RG.rig_in(sc, o)
    used = {sk_["ibm"] for sk_ in rg.skins} | {s[k] for an in rg.animations for s in an["samplers"]
                                                for k in ("input", "output")}
    assert used == set(range(len(rg.accessors)))


def test_bone_edits_after_apply_work_in_the_objects_own_space(tmp_path):
    # apply folds a resize into the skeleton's root (rig.py): the Rig tools still work in the object's own space
    p = tmp_path / "s.c3d"
    run(p, f"import {arm_glb(tmp_path / 'arm.glb')} arm", "scale arm 2", "apply arm")
    sc = Scene.load(str(p))
    o = sc.objects["arm"]
    h = RE.bind_heads(RE.skeleton(sc, o))
    x0 = h[0, 0]                                                      # (scale grows it about its box's middle)
    assert np.allclose(h[:, 0] - x0, [0, 1.0, 1.8, 2.0], atol=1e-5) and np.allclose(h[:, 1:], 0, atol=1e-6)
    p0 = o.data.positions.copy()
    RE.move(sc, o, 2, (-0.2, 0, 0))                                    # (20 cm here: 10 cm in the file's units)
    assert np.allclose(RE.skeleton(sc, o).rest[3, 0:3], [0.3, 0, 0], atol=1e-6)
    assert np.allclose(RE.bind_heads(RE.skeleton(sc, o))[2, 0], x0 + 1.6, atol=1e-5)
    RE.turn(sc, o, 1, (0, 1, 0), 30)
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    elbow = np.array([x0 + 1.0, 0, 0])
    assert np.allclose(RE.bind_heads(RE.skeleton(sc, o))[2], elbow + [0.6 * c, 0, -0.6 * s], atol=1e-5)
    assert np.allclose(o.data.positions[o.data.n_verts - 1], elbow + [c, 0, s], atol=1e-4)
    assert np.allclose(RE.bind_pose(sc, o)[0], p0, atol=1e-5)


def test_mirror_turns_and_moves_the_other_side(tmp_path):
    sc, o = scene_of(two_arms_glb(tmp_path / "arms.glb"))
    sk = RE.skeleton(sc, o)
    assert sk.joint_names == ["upperarm_l", "hand_l", "upperarm_r", "hand_r"] and RE.mirror_x(sk) == 0
    assert RE.turn(sc, o, 0, (0, 1, 0), 40, mirror=True) == [0, 2]
    h = RE.bind_heads(RE.skeleton(sc, o))
    c, s = math.cos(math.radians(40)), math.sin(math.radians(40))
    assert np.allclose(h[1], [0.2 + 0.5 * c, 0, -0.5 * s], atol=1e-6)
    assert np.allclose(h[3], [-h[1][0], h[1][1], h[1][2]], atol=1e-6)        # (the right arm the same, mirrored)
    sc, o = scene_of(two_arms_glb(tmp_path / "arms2.glb"))
    RE.move(sc, o, 1, (0.0, -0.05, 0.02), mirror=True)
    assert np.allclose(RE.bind_heads(RE.skeleton(sc, o))[3], [-0.7, -0.05, 0.02], atol=1e-6)


def test_straighten_binds_the_mesh_where_the_rest_pose_shows_it(tmp_path):
    sc, o = scene_of(arm_glb(tmp_path / "arm.glb"))
    RE.turn(sc, o, 1, (0, 1, 0), 30)
    p1 = o.data.positions.copy()
    fitted, moved = RE.straighten(sc, o)
    assert fitted == [1, 2, 3] and moved > 0.1
    sk = RE.skeleton(sc, o)
    assert RE.fitted_joints(sk) == [] and np.array_equal(o.data.positions, p1)      # (its vertices stay)
    bp, _, mv = RE.bind_pose(sc, o)
    assert not mv.any()
    assert RE.straighten(sc, o) == ([], 0.0)                     # (nothing fitted: nothing to do)


def test_a_file_bound_in_another_pose_straightens(tmp_path):
    # a Mixamo-like file: its joints' own TRS are not its bind pose (rigkit bent=True): fitted from the start
    sc, o = scene_of(K.rigged_glb(tmp_path / "bent.glb", bent=True))
    sk = RE.skeleton(sc, o)
    assert [sk.joint_names[i] for i in RE.fitted_joints(sk)] == ["spine", "head"]
    p0 = o.data.positions.copy()
    bp, _, moved = RE.bind_pose(sc, o)
    assert moved.any() and np.abs(bp - p0).max() > 0.05         # (the file's bind pose: unbent)
    fitted, _ = RE.straighten(sc, o)
    assert len(fitted) == 2 and RE.fitted_joints(RE.skeleton(sc, o)) == [] and np.array_equal(o.data.positions, p0)
    out = tmp_path / "straight.glb"
    from chimera3d.io import gltf as G
    files, info = G.write_glb(sc, [o], str(out.with_suffix("")))
    out.write_bytes(files[str(out.with_suffix("")) + ".glb"])
    back = load_file(str(out))
    b = next(x for x in back.objects.values() if x.kind == "mesh")
    rg = RG.rig_in(back, b)
    assert np.allclose(rg.world()[rg.joints(0)] @ rg.ibm(0), np.eye(4), atol=1e-5)   # (bound in its rest pose now)
    assert len(rg.animations) == 2


def test_two_skins_of_one_skeleton_turn_together(tmp_path):
    # FBX2glTF-style: the hat on a skin of its own (head only): a turn of the head fits both skins' head
    sc = load_file(str(K.rigged_glb(tmp_path / "hat.glb", hat=True, hat_skin=0.0)))
    body, hat = sc.objects["body"], sc.objects["hat"]
    assert sc.rig_of(hat)["skin"] != sc.rig_of(body)["skin"]
    hat0 = hat.data.positions.copy()
    sk = RE.skeleton(sc, body)
    RE.turn(sc, body, sk.find("head"), (1, 0, 0), 20)
    rg = RG.rig_in(sc, body)
    s_body, s_hat = sc.rig_of(body)["skin"], sc.rig_of(hat)["skin"]
    head = rg.joints(s_body).index(rg.joints(s_hat)[0])
    assert np.allclose(rg.ibm(s_body)[head], rg.ibm(s_hat)[0], atol=1e-6)        # (the same fit in both skins)
    assert sc.rig_of(body)["key"] == sc.rig_of(hat)["key"] and sc.rig_of(hat) is not None
    assert np.abs(hat.data.positions - hat0).max() > 0.01                       # (its rest pose bends too)
    bp, _, _ = RE.bind_pose(sc, hat)
    assert np.allclose(bp, hat0, atol=1e-5)


def test_every_mesh_of_a_character_follows_a_bone_edit_and_a_copy_keeps_its_own(tmp_path):
    sc = load_file(str(K.rigged_glb(tmp_path / "hat.glb", hat=True)))
    body, hat = sc.objects["body"], sc.objects["hat"]
    hat0, body0 = hat.data.positions.copy(), body.data.positions.copy()
    key = sc.rig_of(body)["key"]
    sk = RE.skeleton(sc, body)
    RE.turn(sc, body, sk.find("spine"), (1, 0, 0), 15)
    assert sc.rig_of(body)["key"] == key == sc.rig_of(hat)["key"]               # (no copy shares it: rewritten)
    assert np.abs(hat.data.positions - hat0).max() > 0.01 and np.abs(body.data.positions - body0).max() > 0.01
    # a duplicate is another character: editing it writes a fragment of its own
    sc = load_file(str(K.rigged_glb(tmp_path / "one.glb")))
    load_commands()
    from chimera3d.ops.transform import duplicate_cmd
    duplicate_cmd(sc, "body")
    a, b = [o for o in sc.objects.values() if o.kind == "mesh"]
    assert sc.rig_of(a)["key"] == sc.rig_of(b)["key"] and sc.rig_of(a)["inst"] != sc.rig_of(b)["inst"]
    blob_a, pa = sc.rigs[sc.rig_of(a)["key"]], a.data.positions.copy()
    RE.turn(sc, b, RE.skeleton(sc, b).find("spine"), (1, 0, 0), 15)
    assert sc.rig_of(b)["key"] != sc.rig_of(a)["key"] and sc.rigs[sc.rig_of(a)["key"]] == blob_a
    assert np.array_equal(a.data.positions, pa) and RE.fitted_joints(RE.skeleton(sc, a)) == []


def test_edits_survive_the_scene_file_and_a_glb(tmp_path):
    sc, o = scene_of(arm_glb(tmp_path / "arm.glb"))
    RE.turn(sc, o, 1, (0, 1, 0), 30)
    sk = RE.skeleton(sc, o)
    j, w, _ = RE.paint(RE.bind_pose(sc, o)[0], o.data.faces, o.data.joints, o.data.weights, sk, 2, "add",
                       np.array([[0.85, 0, 0.05]]), 0.08, 1.0)
    RE.set_weights(sc, o, j, w)
    p = sc.save(str(tmp_path / "arm.c3d"))
    back = Scene.load(p)
    ob = back.objects["arm"]
    assert np.allclose(RE.bind_heads(RE.skeleton(back, ob)), RE.bind_heads(sk)) and np.array_equal(
        ob.data.weights, o.data.weights)
    from chimera3d.io import gltf as G
    files, info = G.write_glb(sc, [o], str(tmp_path / "out"))
    (tmp_path / "out.glb").write_bytes(files[str(tmp_path / "out") + ".glb"])
    doc = glb_doc(tmp_path / "out.glb")
    assert len(doc["skins"]) == 1 and len(doc["animations"]) == 1 and doc["animations"][0]["name"] == "Bend"
    rt = load_file(str(tmp_path / "out.glb"))
    m2 = next(x for x in rt.objects.values() if x.kind == "mesh")
    assert np.allclose(m2.data.positions, o.data.positions, atol=1e-5)          # (the rest pose, as shown)
    assert np.allclose(RE.dense(m2.data.joints, m2.data.weights, 4), RE.dense(o.data.joints, o.data.weights, 4),
                       atol=1e-6)
    sk2 = RE.skeleton(rt, m2)
    assert RE.fitted_joints(sk2) == [1, 2, 3]                                   # (the fit travels in the file)
    assert np.allclose(RE.bind_heads(sk2), RE.bind_heads(sk), atol=1e-5)


# ------------------------------------------------------------------------------------------------ weights

def test_sparse_keeps_the_four_strongest_and_adds_up_to_one():
    d = np.array([[0.1, 0.2, 0.3, 0.05, 0.35], [0, 0, 0, 0, 0], [0.5, 0, 0, 0, 0.5]])
    j, w = RE.sparse(d)
    assert w.shape == (3, 4) and np.allclose(w.sum(1), 1)
    assert set(j[0][w[0] > 0].tolist()) == {4, 2, 1, 0} and np.isclose(w[0][0], 0.35 / 0.95)
    assert np.allclose(w[1], [1, 0, 0, 0])                                # nothing: its first bone, whole
    assert sorted(j[2][w[2] > 0].tolist()) == [0, 4]


def test_painting_adds_subtracts_and_sets_a_bones_weight(tmp_path):
    sc, o = scene_of(arm_glb(tmp_path / "arm.glb"))
    m, sk = o.data, RE.skeleton(sc, o)
    path = np.array([[0.7, 0, 0.05], [0.75, 0, 0.05]])
    j, w, n = RE.paint(m.positions, m.faces, m.joints, m.weights, sk, 2, "add", path, 0.06, 1.0)
    d = RE.dense(j, w, sk.n_joints)
    near = np.linalg.norm(m.positions - [0.72, 0, 0.05], axis=1) < 0.02
    assert n > 0 and (d[near, 2] > 0.5).all() and np.allclose(d.sum(1), 1)
    far = m.positions[:, 0] < 0.5
    assert np.allclose(d[far, 0], 1)                                     # outside the brush: untouched
    j2, w2, _ = RE.paint(m.positions, m.faces, j, w, sk, 2, "subtract", path, 0.06, 1.0)
    d2 = RE.dense(j2, w2, sk.n_joints)
    assert (d2[near, 2] < d[near, 2]).all() and np.allclose(d2.sum(1), 1)
    j3, w3, _ = RE.paint(m.positions, m.faces, m.joints, m.weights, sk, 2, "set", path, 0.06, 1.0, value=0.5)
    assert np.allclose(RE.dense(j3, w3, sk.n_joints)[np.linalg.norm(m.positions - path[0], axis=1) < 1e-3, 2], 0.5,
                       atol=0.02)
    with pytest.raises(C3DError, match="radius"):
        RE.paint(m.positions, m.faces, m.joints, m.weights, sk, 2, "add", path, 0.0, 1.0)


def test_taking_all_of_a_bones_weight_gives_it_to_its_parent(tmp_path):
    sc, o = scene_of(arm_glb(tmp_path / "arm.glb"))
    m, sk = o.data, RE.skeleton(sc, o)
    hand = m.positions[:, 0] >= 0.9
    path = m.positions[hand][:1].astype(np.float64)
    j, w, _ = RE.paint(m.positions, m.faces, m.joints, m.weights, sk, 2, "subtract", path, 0.03, 1.0)
    d = RE.dense(j, w, sk.n_joints)
    i = int(np.flatnonzero(hand)[0])
    assert d[i, 2] < 1e-6 and np.isclose(d[i, 1], 1.0)                    # (it had no other bone: the elbow's now)


def test_smooth_give_mirror_and_clean(tmp_path):
    sc, o = scene_of(arm_glb(tmp_path / "arm.glb"))
    m, sk = o.data, RE.skeleton(sc, o)
    j, w, n = RE.smooth_weights(m.positions, m.faces, m.joints, m.weights, sk, [1], times=3)
    d = RE.dense(j, w, sk.n_joints)
    seam = np.abs(m.positions[:, 0] - 0.5) < 0.03
    assert n > 0 and (d[seam, 0] > 0).all() and (d[seam, 1] > 0).all() and np.allclose(d.sum(1), 1)
    j, w, n = RE.give_weights(m.joints, m.weights, sk, [2, 3], 1)
    d = RE.dense(j, w, sk.n_joints)
    assert n == int((m.positions[:, 0] >= 0.9).sum()) and np.allclose(d[:, 2:], 0)
    j, w = RE.sparse(np.array([[0.995, 0.005, 0, 0]]), floor=0.01)
    assert np.allclose(w[0], [1, 0, 0, 0])


def test_weights_follow_the_mirror(tmp_path):
    sc, o = scene_of(two_arms_glb(tmp_path / "arms.glb"))
    m, sk = o.data, RE.skeleton(sc, o)
    d = RE.dense(m.joints, m.weights, sk.n_joints)
    fore = (m.positions[:, 0] > 0.55) & (m.positions[:, 0] < 0.7)
    d[fore] = 0
    d[fore, 0], d[fore, 1] = 0.7, 0.3                                  # (the left forearm blended with its hand)
    j, w = RE.sparse(d)
    jo, wo, n = RE.mirror_weights(m.positions, j, w, sk, "right")
    assert n == int((m.positions[:, 0] < 0).sum())
    dd = RE.dense(jo, wo, sk.n_joints)
    mine = (m.positions[:, 0] < -0.55) & (m.positions[:, 0] > -0.7)
    assert mine.any() and np.allclose(dd[mine][:, 2:], [0.7, 0.3], atol=1e-6)     # (the left's, bones swapped)


def test_weights_from_bones_follow_the_bones(tmp_path):
    sc, o = scene_of(arm_glb(tmp_path / "arm.glb"))
    m, sk = o.data, RE.skeleton(sc, o)
    joints = np.zeros_like(m.joints)                       # start from weights that are all wrong: the shoulder's
    weights = np.zeros_like(m.weights)
    weights[:, 0] = 1
    jo, wo, info = RE.auto_weights(m.positions, m.faces, None, joints, weights, sk)
    d = RE.dense(jo, wo, sk.n_joints)
    x = m.positions[:, 0]
    assert (d[x < 0.3, 0] > 0.9).all() and (d[(x > 0.68) & (x < 0.8), 1] > 0.85).all() and (d[x > 0.95, 2] > 0.5).all()
    assert (d[(x > 0.55) & (x < 0.85)].argmax(1) == 1).all()           # (the forearm's: blended round the joints)
    assert d[:, 3].max() == 0                               # an end marker takes none
    assert np.allclose(d.sum(1), 1) and info["changed"] > 0
    jo2, wo2, _ = RE.auto_weights(m.positions, m.faces, None, jo, wo, sk, bones=[2])    # round one bone only
    d2 = RE.dense(jo2, wo2, sk.n_joints)
    assert (d2[x < 0.3, 0] > 0.99).all() and (d2[x > 0.95, 2] > 0.5).all()


def test_weights_keep_the_mesh_where_it_is_bound(tmp_path):
    sc, o = scene_of(arm_glb(tmp_path / "arm.glb"))
    m = o.data
    p0 = m.positions.copy()
    sk = RE.skeleton(sc, o)
    j, w, _ = RE.paint(p0, m.faces, m.joints, m.weights, sk, 2, "add", np.array([[0.8, 0, 0.05]]), 0.08, 1.0)
    RE.set_weights(sc, o, j, w)
    assert np.array_equal(o.data.positions, p0)               # (bound in its rest pose: nothing moves)
    RE.turn(sc, o, 1, (0, 1, 0), 30)
    p1 = o.data.positions.copy()
    sk = RE.skeleton(sc, o)
    bp, _, _ = RE.bind_pose(sc, o)
    # (the shoulder's weight onto the forearm: a bone the turn left alone, where the forearm and the hand both moved)
    j, w, n = RE.paint(bp, m.faces, o.data.joints, o.data.weights, sk, 0, "add", np.array([[0.7, 0, 0.0]]), 0.08,
                       1.0)
    before = RE.dense(o.data.joints, o.data.weights, 4)
    RE.set_weights(sc, o, j, w)
    painted = np.abs(RE.dense(j, w, 4) - before).max(axis=1) > 1e-6
    moved = np.linalg.norm(o.data.positions - p1, axis=1) > 1e-6
    assert n > 0 and moved.any() and not (moved & ~painted).any()      # (only vertices whose weights changed move)
    bp2, _, _ = RE.bind_pose(sc, o)
    assert np.allclose(bp2, bp, atol=1e-5)                    # (the mesh as bound stays: the rest pose follows)
    with pytest.raises(C3DError, match="vertices"):
        RE.set_weights(sc, o, j[:3], w[:3])


def test_nearest_is_exact():
    rng = np.random.default_rng(3)
    src = rng.random((500, 3))
    q = np.vstack([rng.random((200, 3)), [[5, 5, 5]]])
    i, d = RE.nearest(src, q)
    full = np.linalg.norm(q[:, None] - src[None], axis=2)
    assert (i == full.argmin(1)).all() and np.allclose(d, full.min(1))


# ------------------------------------------------------------------------------------------------ commands

def test_the_rig_commands(tmp_path):
    p = tmp_path / "s.c3d"
    arm = arm_glb(tmp_path / "arm.glb")
    run(p, f"import {arm} arm")
    out = run(p, "bones arm")
    assert "arm: 4 bones, 1 animation (Bend)" in out[0].message and "lowerarm_l" in out[0].message
    out = run(p, "bones arm hand_l")
    assert "parent lowerarm_l" in out[0].message and out[0].data["parent"] == "lowerarm_l"
    out = run(p, "bone arm lowerarm_l turn y 30")
    assert "turned lowerarm_l by 30 degrees about y" in out[0].message
    assert run(p, "bones arm")[0].data["fitted"] == ["lowerarm_l", "hand_l", "hand_end_l"]
    out = run(p, "weights arm auto lowerarm_l")
    assert "worked out from the bones round lowerarm_l" in out[0].message
    out = run(p, "straighten arm")
    assert "bent into the rest pose and bound there" in out[0].message
    out = run(p, "straighten arm")
    assert "already in its rest pose" in out[0].message and out[0].changed is False
    out = run(p, "bone arm hand_l move -0.05,0,0 --alone",
              "weights arm paint hand_l --path \"0.85,0,0.04 0.88,0,0.04\" --radius 0.04")
    assert "moved hand_l's joint by -0.05,0,0 m" in out[0].message and "painted hand_l" in out[1].message
    out = run(p, "weights arm give hand_end_l --to hand_l", "weights arm smooth hand_l", "weights arm clean",
              "weights arm mirror --to right")
    assert all(r.message.startswith("weights arm:") for r in out)
    with pytest.raises(C3DError, match="no bone 'elbow'"):
        run(p, "bone arm elbow turn y 10")
    with pytest.raises(C3DError, match="how far"):
        run(p, "bone arm hand_l turn y")
    sc = Scene.load(str(p))
    assert sc.rig_of(sc.objects["arm"]) is not None
    run(p, "unrig arm")
    with pytest.raises(C3DError, match="no skeleton .unrig dropped it: undo brings it back"):
        run(p, "bones arm")
    run(p, "add cube box")
    with pytest.raises(C3DError, match="box has no skeleton. Bones and weights come with a rigged"):
        run(p, "weights box auto")


def test_bench_r6s_rig_rules_hold_after_hand_edits(tmp_path):
    """A rigged character fitted and painted by hand still goes through decimate, fit and export with one skin and
    its animations (rig.py), and unrig still makes it static."""
    p = tmp_path / "s.c3d"
    src = K.rigged_glb(tmp_path / "char.glb")
    run(p, f"import {src} body", "bone body spine turn x 10", "weights body auto spine",
        "weights body paint head --path \"0,0,1.6 0,0,1.7\" --radius 0.1")
    out = run(p, "decimate body 0.5", "fit body 1.6 height", "ground body", f"export {tmp_path / 'out.glb'}")
    assert "skeleton 3 bones, 2 animations" in out[-1].message, out[-1].message
    doc = glb_doc(tmp_path / "out.glb")
    assert len(doc["skins"]) == 1 and len(doc["animations"]) == 2
    back = load_file(str(tmp_path / "out.glb"))
    b = next(x for x in back.objects.values() if x.kind == "mesh")
    lo, hi = back.bounds()
    assert back.rig_of(b) is not None and abs(float(hi[2] - lo[2]) - 1.6) < 1e-3
    assert RE.fitted_joints(RE.skeleton(back, b)) != []                 # (the fit is in the file: not straightened)
    out = run(p, "unrig body", f"export {tmp_path / 'static.glb'}")
    assert not glb_doc(tmp_path / "static.glb").get("skins")


# ------------------------------------------------------------------------------------------------ the Studio, agent

def test_the_studio_sends_the_rig_to_the_page(tmp_path):
    from chimera3d.studio import geometry as GE
    from chimera3d.studio.document import fingerprint
    sc, o = scene_of(arm_glb(tmp_path / "arm.glb"))

    def head_of(blob):
        n = struct.unpack_from("<I", blob, 4)[0]
        return json.loads(blob[8:8 + n])

    head = head_of(GE.encode(sc, o, "x"))
    assert set(head["buffers"]) >= {"joints", "weights", "clip_times", "clip_values"}
    assert "bind_positions" not in head["buffers"]                       # (bound in its rest pose)
    assert head["buffers"]["joints"]["type"] == "u16" and head["rig"]["nodes"][1] == "shoulder_l"
    assert len(head["rig"]["bind"]) == 4 * 16 and head["rig"]["clips"][0]["name"] == "Bend"
    s = GE.summary(sc, {})
    rig = s["objects"][0]["rig"]
    assert rig["bones"] == ["shoulder_l", "lowerarm_l", "hand_l", "hand_end_l"] and rig["parents"] == [-1, 0, 1, 2]
    assert rig["leaves"] == [3] and rig["clips"][0]["name"] == "Bend" and rig["fitted"] == []
    f0 = fingerprint(o, sc)
    RE.move(sc, o, 2, (-0.05, 0, 0))                                      # (the vertices stay, the bones move)
    assert fingerprint(o, sc) != f0
    p0 = o.data.positions.copy()
    RE.turn(sc, o, 1, (0, 1, 0), 30)
    blob = GE.encode(sc, o, "y")
    head = head_of(blob)
    assert {"bind_positions", "bind_normals"} <= set(head["buffers"])
    b = head["buffers"]["bind_positions"]
    data = blob[8 + struct.unpack_from("<I", blob, 4)[0]:]
    bp = np.frombuffer(data, "<f4", count=b["count"] * 3, offset=b["offset"]).reshape(-1, 3)
    assert np.allclose(bp, p0, atol=1e-5)                                 # (the mesh as bound, for the Rig tools)
    assert GE.summary(sc, {})["objects"][0]["rig"]["fitted"] == ["lowerarm_l", "hand_l", "hand_end_l"]


def test_the_agent_is_not_offered_the_rig_commands(tmp_path):
    load_commands()
    from chimera3d import agent as A
    from chimera3d import registry as R
    assert {c.name for c in R.COMMANDS.values() if c.group in A.HAND_GROUPS} == {"bones", "bone", "weights",
                                                                                 "straighten"}
    help_sheet = R.cheat_sheet()
    assert "[rig]" in help_sheet and " straighten <obj>" in help_sheet           # (c3d help lists them)
    p = tmp_path / "s.c3d"
    run(p, f"import {arm_glb(tmp_path / 'arm.glb')} arm")
    ses = Session(str(p))
    prompt = A.system_prompt(ses, "Fix the arm's bones and its skin weights, then straighten it.")
    assert "[rig]" not in prompt and "straighten" not in prompt.split("Recipes")[0] and " bones <obj>" not in prompt
    c3d = A.c3d_tool()["function"]["description"]
    assert not any(f" {n}," in c3d or c3d.endswith(f" {n}.") for n in ("bones", "bone", "weights", "straighten"))
    assert A._reroute(R.COMMANDS["color"], {"obj": "arm", "how": "auto"}) is None   # (never rerouted to weights)

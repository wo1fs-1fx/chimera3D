"""Camera moves: Mixxer's engine copies (md5 + all 210 golden plans), the bake (frames, cuts on beats, finite unit
continuous quaternions, the subject in view, mirror, framing of odd subjects), the Blender key export, the
commands, the WAV tempo estimate, and blender_apply.py in a real Blender when one is installed."""
import hashlib
import json
import math
import os
import random
import struct
import subprocess
import wave

import numpy as np
import pytest

from chimera3d.cameras import beatloop as BL
from chimera3d.cameras import eduard as ED
from chimera3d.cameras import mixxer_helpers as MH
from chimera3d.cameras import presets as P
from chimera3d.cameras import timing as TM
from chimera3d.scene import C3DError, CameraAnim, Mesh, Obj, Points, Scene, quat_to_matrix3

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), "chimera3d", "cameras")
GOLDEN = os.path.join(HERE, "fixtures", "beatloop_golden.json")


# ------------------------------------------------------------------------------------------------ helpers
def box_mesh(x0, x1, y0, y1, z0, z1):
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                  [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return Mesh(v, f)


def scene_with_box(x0=-1.0, x1=1.0, y0=-0.5, y1=0.5, z0=0.0, z1=1.5, name="rock", fps=24):
    sc = Scene(fps=fps)
    sc.add(Obj(name, "mesh", box_mesh(x0, x1, y0, y1, z0, z1)))
    return sc


def project(anim, pts):
    """Normalized image coords (x right, y up; +-1 = the frame's edges, 36 mm wide 16:9) and depth of world points,
    per frame. -> (u (T,K), v (T,K), depth (T,K))."""
    R = quat_to_matrix3(anim.rotations.astype(np.float64))              # (T,3,3) camera -> world
    rel = np.asarray(pts, float)[None, :, :] - anim.positions.astype(np.float64)[:, None, :]
    cam = np.einsum("tji,tkj->tki", R, rel)                              # world -> camera (R^T rel)
    depth = -cam[:, :, 2]
    tan_h = 18.0 / anim.lens_mm.astype(np.float64)[:, None]
    u = cam[:, :, 0] / np.maximum(depth, 1e-9) / tan_h
    v = cam[:, :, 1] / np.maximum(depth, 1e-9) / (tan_h / (16.0 / 9.0))
    return u, v, depth


def azimuth_turn(anim, centre):
    rel = anim.positions[:, :2].astype(np.float64) - np.asarray(centre[:2])
    return float(np.unwrap(np.arctan2(rel[:, 1], rel[:, 0]))[-1] - np.arctan2(rel[0, 1], rel[0, 0]))


def quats_ok(q):
    q = np.asarray(q, float)
    return (np.isfinite(q).all() and np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-5)
            and (np.einsum("ij,ij->i", q[1:], q[:-1]) >= -1e-6).all())


def write_wav(path, y, sr=22050, bits=16, ch=2):
    y = np.clip(np.asarray(y, float), -1, 1)
    if bits == 32:                                   # IEEE float: the stdlib wave module can't write it
        data = np.repeat(y[:, None], ch, 1).astype("<f4").tobytes()
        fmt = struct.pack("<HHIIHH", 3, ch, sr, sr * ch * 4, ch * 4, 32)
        with open(path, "wb") as fh:
            fh.write(b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(data)) + b"WAVE")
            fh.write(b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data)
        return
    with wave.open(str(path), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(bits // 8)
        w.setframerate(sr)
        if bits == 16:
            d = (y * 32767).astype("<i2")
            w.writeframes(np.repeat(d[:, None], ch, 1).tobytes())
        elif bits == 24:
            b = (y * 8388607).astype("<i4").view("u1").reshape(-1, 4)[:, :3]
            w.writeframes(np.repeat(b[:, None, :], ch, 1).tobytes())
        else:
            d = (y * 127 + 128).astype("u1")
            w.writeframes(np.repeat(d[:, None], ch, 1).tobytes())


def drums(bpm, offset, seconds=20.0, sr=22050, seed=3):
    """Kick (with a bass hit on the downbeat), snare on 2 and 4, hats on the eighths."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    y = np.zeros(n)
    t = np.arange(int(0.25 * sr)) / sr
    kick = np.sin(2 * np.pi * (55 + 90 * np.exp(-t * 30)) * t) * np.exp(-t * 12)
    bass = np.sin(2 * np.pi * 41.0 * t) * np.exp(-t * 4) * 0.9
    snare = rng.standard_normal(int(0.15 * sr)) * np.exp(-np.arange(int(0.15 * sr)) / sr * 25) * 0.6
    hat = np.diff(rng.standard_normal(int(0.04 * sr)) * np.exp(-np.arange(int(0.04 * sr)) / sr * 90) * 0.2,
                  prepend=0)

    def add(tt, s):
        i = int(round(tt * sr))
        if 0 <= i < n:
            m = min(len(s), n - i)
            y[i:i + m] += s[:m]
    spb = 60.0 / bpm
    k = int(math.floor(-offset / spb)) - 1
    while offset + k * spb < seconds:
        tt = offset + k * spb
        pos = k % 4
        if pos in (0, 2):
            add(tt, kick)
        if pos == 0:
            add(tt, bass)
        if pos in (1, 3):
            add(tt, snare)
        add(tt + spb / 2, hat)
        k += 1
    y += 0.01 * rng.standard_normal(n)
    return 0.8 * y / np.abs(y).max()


# ------------------------------------------------------------------------------------------------ the copies
def _md5(b):
    return hashlib.md5(b).hexdigest()


def test_engine_files_are_verbatim_copies():
    for name, want in (("beatloop.py", "9d7e3fe1063eb200b2e466db4e1c9b16"),
                       ("eduard.py", "56c037de622af660bcd8ed6bbfe9ab88")):
        lines = open(os.path.join(PKG, name), "rb").read().split(b"\n")
        assert lines[0].startswith(b"# Chimera3D: copied from Mixxer") and b"GPL-3.0-or-later" in lines[0]
        body = b"\n".join(l for i, l in enumerate(lines) if not (i < 5 and l.startswith(b"# Chimera3D:")))
        assert _md5(body) == want, name
    txt = open(os.path.join(PKG, "mixxer_helpers.py"), encoding="utf-8").read()
    a = txt.index("\n", txt.index("# ---- Chimera3D: verbatim from")) + 1
    b = txt.index("# ---- Chimera3D: end of the verbatim block")
    assert _md5(txt[a:b].encode("utf-8")) == "3c98f8708883f6059de1c3ffff6ae5b5"
    assert BL.VERSION == "1.3" and len(BL.RECIPES) == 35 and len(ED.MOVES) == 14
    assert _md5(open(GOLDEN, "rb").read()) == "250f72036aa0b5e6196883d57fc8b53d"


def test_golden_plans_reproduce_to_1e5():
    gold = json.load(open(GOLDEN, encoding="utf-8"))
    assert gold["engine"] == BL.VERSION

    def grid(s):
        if "bpm" in s:
            return BL.Grid.steady(s["bpm"], bars=s["bars"], fps=24)
        if "map" in s:
            return BL.Grid.tempo_map([tuple(p) for p in s["map"]], fps=24)
        return BL.Grid.from_beats(s["beats"], downbeats=s["downbeats"])
    grids = {k: grid(v) for k, v in gold["grids"].items()}
    bad, worst = [], 0.0
    for key, want in sorted(gold["plans"].items()):
        size, d0 = gold["subjects"][want["machine"]]
        p = BL.build(want["code"], grids[want["grid"]], BL.Subject(tuple(size), d0=d0, scale=1.0,
                                                                  machine=want["machine"]))
        if p.n != want["n"] or p.cuts != want["cuts"]:
            bad.append((key, "frames/cuts"))
        if [[round(f, 3), k] for f, k in p.hits] != want["hits"]:
            bad.append((key, "hits"))
        if (p.info.get("steps") or None) != (want["steps"] or None):
            bad.append((key, "steps"))
        if (p.info.get("camera") or None) != (want["camera"] or None):
            bad.append((key, "camera"))
        for row in want["samples"]:
            pos, look, roll, lens = p.state(row[0])
            got = list(pos) + list(look) + [roll, lens]
            worst = max(worst, max(abs(a - b) for a, b in zip(got, row[1:])))
    assert len(gold["plans"]) == 210
    assert not bad, bad[:5]
    assert worst <= 1e-5, worst


# ------------------------------------------------------------------------------------------------ helpers copied
def test_mixxer_helpers_examples():
    assert MH.beats_for([], [], 4, 2.0, 4.0, steady=(0.5, 120.0)) == ([2.0, 2.5, 3.0, 3.5, 4.0], [1])
    kt = MH.key_times([12], 101, 105, 115)
    near = [k for k in kt if 110.9 < k[0] < 112.1]
    assert near == [(111.0, 11.0, False), (111.5, 11.5, True), (111.75, 12.0, False), (112.0, 12.0, False)]
    assert kt[0] == (104.75, 4.75, False) and kt[-1] == (115.5, 15.5, True)
    s = MH.bpm_subject((4.4, 1.7, 2.8))                # the doc's computed example: scale 1, d0 7.691, aim 1.0 up
    assert s.scale == 1.0 and abs(s.d0 - 7.691) < 1e-3 and s.T0 == (0.0, 0.0, 1.0)
    small, big = MH.bpm_subject((1.0, 0.6, 0.8)), MH.bpm_subject((14.0, 4.0, 6.0))
    assert small.scale < 1.0 < big.scale
    q1, u1 = MH.view_quat((0.3, 0.0, -1.0), 0.0)
    q2, _u2 = MH.view_quat((0.0, 0.0, -1.0), 0.0, prev_up=u1)
    up = quat_to_matrix3(np.array(q2)) @ np.array([0.0, 1.0, 0.0])
    assert np.allclose(up, [1.0, 0.0, 0.0], atol=1e-9)


def test_vectorized_view_quats_match_mixxer():
    rnd = random.Random(5)
    looks, rolls = [], []
    for k in range(300):
        if k % 37 in (5, 6, 7):                       # runs of (nearly) straight-down views: the up is carried
            looks.append((rnd.uniform(-0.05, 0.05), rnd.uniform(-0.05, 0.05), -1.0))
        else:
            looks.append((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 0.6)))
        rolls.append(rnd.uniform(-400, 400) if k % 3 else 0.0)
    looks[0] = (0.0, 0.0, -1.0)                       # straight down on the first key: up = front
    q, ups = P.view_quats(looks, rolls)
    prev = None
    for i, (lk, r) in enumerate(zip(looks, rolls)):
        qm, prev = MH.view_quat(lk, r, prev)
        assert np.allclose(q[i], qm, atol=1e-12), i
        assert np.allclose(ups[i], prev, atol=1e-12), i


# ------------------------------------------------------------------------------------------------ the bake
@pytest.mark.parametrize("bpm,bars,fps,seconds,offset,want", [
    (120, 8, 24, None, 0.0, 384), (128, 4, 30, None, 0.0, 225), (174, 4, 24, None, 0.0, 132),
    (120, 8, 24, 10.0, 0.0, 240), (120, 8, 24, None, 0.5, 396), (90, 2, 25, None, 0.0, 133),
    (128, 1, 60, None, 0.0, 112)])
def test_frame_counts(bpm, bars, fps, seconds, offset, want):
    sc = scene_with_box(fps=fps)
    a = P.bake(sc, "slingshot", bpm=bpm, bars=bars, seconds=seconds, offset_s=offset)
    assert a.n_frames == want
    assert a.params["frames"] == want and a.params["frame_end"] == sc.frame_start + want - 1
    assert a.params["fps"] == fps and a.params["bars"] == (bars if seconds is None else 5)


@pytest.mark.parametrize("key", ["half-bar-cuts", "seesaw", "pingpong-cuts", "123-cut", "long-cuts", "slow-cuts",
                                 "drop-punch", "spiral-in", "fisheye-cuts"])
@pytest.mark.parametrize("bpm,offset,fps", [(85, 0.0, 24), (128, 0.31, 24), (174, 1.05, 30)])
def test_cuts_land_on_beat_frames(key, bpm, offset, fps):
    sc = scene_with_box(fps=fps)
    a = P.bake(sc, key, bpm=bpm, bars=6, offset_s=offset)
    cuts = a.params["cuts"]
    assert cuts, key
    beats = TM.BeatClock.steady(bpm, offset).beat_times(-1.0, a.n_frames / fps + 1.0)
    for c in cuts:
        t = (c - sc.frame_start) / fps
        assert np.min(np.abs(beats - t)) <= 0.5 / fps + 1e-9, (key, c)
        assert sc.frame_start < c <= a.params["frame_end"]
    bf = np.asarray(a.params["beat_frames"])
    assert len(bf) and np.all(np.diff(bf) > 0)


def test_every_preset_finite_unit_continuous():
    sc = scene_with_box()
    for p in P.PRESETS:
        for bpm in (92, 150):
            a = P.bake(sc, p.key, bpm=bpm, bars=4, offset_s=0.2)
            assert np.isfinite(a.positions).all() and np.isfinite(a.lens_mm).all(), p.key
            assert (a.lens_mm > 0).all()
            assert quats_ok(a.rotations), p.key
            assert a.preset == p.key and a.params["code"] == p.code


def test_listed_catalogue_is_about_40_with_the_suggested_ones():
    listed = [p for p in P.PRESETS if p.listed]
    assert 36 <= len(listed) <= 44
    codes = {p.code for p in listed}
    suggested = {"M240-3", "M240-9", "MB8", "MB7", "MB15", "MB16b", "MB17", "MB18", "MB19", "MB20", "M240-4", "MB2",
                 "MB3", "C15-10", "ED2", "ED6", "MF4", "MF6", "MF8", "MF14", "ED3", "ED7", "ED9", "ED10", "MB9",
                 "MB21", "M60-2", "ED5"}
    assert suggested <= codes
    basic = {"idle", "orbit", "push-in", "pull-out", "crane-up", "truck", "flyby", "dolly-zoom"}
    assert basic <= {p.key for p in listed}
    assert len({p.key for p in P.PRESETS}) == len(P.PRESETS) and len({p.code for p in P.PRESETS}) == len(P.PRESETS)
    for p in P.PRESETS:
        assert p.family in P.FAMILIES and p.motion in P.MOTIONS and p.bpm[0] < p.bpm[1]
        assert len(p.line()) <= 100
    every_code = set(BL.RECIPES) | set(BL.CAMERAS_ONLY) | set(ED.codes())
    assert every_code <= {p.code for p in P.PRESETS}           # every Mixxer move works by its code
    assert P.find_preset("MB15")[0].key == "slingshot" and P.find_preset("BPM:mb16B")[0].key == "barrel-roll"
    assert P.find_preset("Slingshot")[0].key == "slingshot" and P.find_preset("fly by")[0].key == "flyby"
    p, note = P.find_preset("slingshoot")
    assert p.key == "slingshot" and "slingshot" in note
    with pytest.raises(C3DError, match="campresets"):
        P.find_preset("xylophone")
    fast, _ = P.list_presets("fast")
    assert fast and all(p.high_motion for p in fast)
    assert {p.key for p in P.list_presets("174")[0]} >= {"half-bar-cuts", "yoyo"}
    assert "123-cut" not in {p.key for p in P.list_presets("174")[0]}


def _non_cut_frames(a, pad=2):
    keep = np.ones(a.n_frames, bool)
    fs = a.params["frame_start"]
    for c in a.params["cuts"]:
        keep[max(0, c - fs - pad):c - fs + pad + 1] = False
    return keep


@pytest.mark.parametrize("box", [(1.0, 5.0, -0.6, 0.6, 0.2, 1.9),      # long, off the origin, raised
                                 (-0.2, 0.2, -0.2, 0.2, 0.0, 3.0),     # a tall thin pole
                                 (-6.0, 6.0, -6.0, 6.0, 0.0, 0.3)])    # a wide flat slab
def test_subject_stays_in_view(box):
    sc = scene_with_box(*box)
    for p in [p for p in P.PRESETS if p.listed]:
        a = P.bake(sc, p.key, bpm=128, bars=4, target="rock")
        box = P.SubjectBox.from_json(a.params["subject"])
        aim = np.asarray(box.base) + np.array([0.0, 0.0, 0.4 * box.size[2]])
        u, v, depth = project(a, aim[None, :])
        keep = _non_cut_frames(a)
        assert (depth[keep] > 0).all(), p.key
        assert (np.abs(u[keep]) <= 1.0).all() and (np.abs(v[keep]) <= 1.0).all(), (p.key, np.abs(u).max(),
                                                                                    np.abs(v).max())


def test_world_mapping_front_is_minus_y():
    sc = scene_with_box(2.0, 4.0, -0.5, 0.5, 0.0, 1.5)
    a = P.bake(sc, "half-bar-cuts", bpm=120, bars=2)
    box = P.SubjectBox.from_json(a.params["subject"])
    assert abs(box.heading + math.pi / 2) < 1e-9
    assert np.allclose(box.base, (3.0, 0.0, 0.0)) and np.allclose(box.size, (1.0, 2.0, 1.5))   # L along -Y, W along X
    p0 = a.positions[0]                       # a C-shot starts on the subject's right side (az -90): world -X
    assert p0[0] < 3.0 - 0.5 and abs(p0[1]) < 0.2
    fwd, up = P.quat_to_forward_up(a.rotations[:1])
    assert fwd[0, 0] > 0.9 and up[0, 2] > 0.9
    b = P.bake(sc, "dolly-zoom", bpm=120, bars=2)        # front three-quarter: in front (-Y) and to the right (+X)
    assert b.positions[0, 1] < -1.0 and b.positions[0, 0] > 3.0


@pytest.mark.parametrize("rot,scale", [((0, 0, 90), (1, 1, 1)), ((0, 0, -90), (1, 1, 1)), ((0, 180, 0), (1, 1, 1)),
                                       ((180, 0, 0), (1, 1, 1)), ((0, 0, 0), (-1, 1, 1)), ((0, 0, 30), (1, -1, 2))])
def test_target_front_is_minus_y_whatever_its_rotation(rot, scale):
    """Review fix: the move's front is the world's -Y for a turned or mirrored target too (it followed the target's
    yaw, so after 'face rock x', which turns the model so its front faces -Y, the moves were built on its side).
    A move round a turned target equals the move round the same geometry with the turn baked in."""
    turned = Scene()
    turned.add(Obj("rock", "mesh", box_mesh(-2.0, 2.0, -0.5, 0.5, 0.0, 1.0), rotation=rot, scale=scale))
    baked = Scene()
    w = turned.world_positions("rock")
    baked.add(Obj("rock", "mesh", Mesh(w, turned.objects["rock"].data.faces)))
    box = P.measure_subject(turned, "rock")
    assert abs(box.heading + math.pi / 2) < 1e-12
    lo, hi = w.min(0), w.max(0)
    assert np.allclose(box.size, [hi[1] - lo[1], hi[0] - lo[0], hi[2] - lo[2]], atol=1e-5)   # (along -Y, X, Z)
    for key in ("slingshot", "dolly-zoom", "drop-punch"):
        a = P.bake(turned, key, bpm=128, bars=2, target="rock")
        b = P.bake(baked, key, bpm=128, bars=2, target="rock")
        assert np.allclose(a.positions, b.positions, atol=1e-4) and np.allclose(a.rotations, b.rotations, atol=1e-5)


def test_face_then_cammove_starts_in_front(c3d):
    """The house workflow: a model whose front was +x is turned with 'face car x'; the front three-quarter moves and
    the default camera must then sit at -Y (in front) and +X (the viewer's right), not on the car's side."""
    ok, res = c3d("add cube car --size 4,1.6,1.4; face car x; cammove dolly-zoom --target car --bars 1")
    assert ok, res[-1]["message"]
    p0 = c3d.load().objects["Camera"].data.anim.positions[0].astype(float)
    assert p0[1] < -2.0 and 0.0 < p0[0] < -p0[1]
    _ok(c3d("delete Camera; camera --aim car"))
    cam = c3d.load().objects["Camera"]
    assert cam.location[1] < -1.0 and cam.location[0] > 0.0 and cam.location[2] > 0.7


def test_mirror_flips_handedness():
    sc = scene_with_box(-1.0, 1.0, -0.5, 0.5, 0.0, 1.5)
    for key in ("whip-orbit", "slingshot", "idle", "spiral-dive", "orbit-whip"):
        a = P.bake(sc, key, bpm=120, bars=4)
        m = P.bake(sc, key, bpm=120, bars=4, mirror=True)
        box = P.SubjectBox.from_json(a.params["subject"])
        c = np.asarray(box.base)
        assert np.sign(azimuth_turn(a, c)) == -np.sign(azimuth_turn(m, c)) != 0, key
        want = a.positions.astype(float).copy()          # reflected across the subject's front-up plane (x = base.x)
        want[:, 0] = 2 * c[0] - want[:, 0]
        assert np.allclose(m.positions, want, atol=1e-4), key
        fa, ua = P.quat_to_forward_up(a.rotations)
        fm, um = P.quat_to_forward_up(m.rotations)
        assert np.allclose(fm, fa * [-1, 1, 1], atol=1e-4), key        # views mirrored
        assert np.allclose(um, ua * [-1, 1, 1], atol=1e-4), key        # upright: ups mirrored, never flipped
        assert quats_ok(m.rotations)
    assert (P.bake(sc, "slingshot", bpm=120, bars=1, mirror=True).params["mirror"]) is True


def test_odd_subjects():
    tiny = scene_with_box(0, 0.01, 0, 0.01, 0, 0.01)
    huge = scene_with_box(0, 1000, 0, 1000, 0, 400)
    ref = scene_with_box(0, 2, 0, 2, 0, 0.8)
    da = [np.linalg.norm(P.bake(s, "whip-orbit", bpm=120, bars=1).positions[0] - P.SubjectBox.from_json(
        P.bake(s, "whip-orbit", bpm=120, bars=1).params["subject"]).centre()) for s in (tiny, ref, huge)]
    assert 0.005 < da[0] < 0.2 and 1.0 < da[1] < 20 and 300 < da[2] < 20000      # the move scales with the subject
    flat = Scene()
    flat.add(Obj("plane", "mesh", Mesh([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2], [0, 2, 3]])))
    empty = Scene()
    point = Scene()
    point.add(Obj("dot", "points", Points(np.array([[1.0, 2.0, 3.0]]))))
    nan = Scene()
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 1], [np.nan, 5, 5], [np.inf, 0, 0]], float)
    nan.add(Obj("bad", "mesh", Mesh(v, [[0, 1, 2], [2, 3, 4]])))
    for s, note in ((flat, ""), (empty, "empty scene"), (point, "no size"), (nan, "")):
        for key in ("half-bar-cuts", "slingshot", "top-spin", "drop-punch", "truck"):
            a = P.bake(s, key, bpm=128, bars=1)
            assert np.isfinite(a.positions).all() and quats_ok(a.rotations), key
            assert note in " ".join(a.params["notes"])
    box = P.measure_subject(nan)
    assert np.allclose(box.size, (1.0, 1.0, 1.0)) and np.isfinite(box.base).all()


def test_clamps_and_notes():
    sc = scene_with_box()
    a = P.bake(sc, "slingshot", bpm=500, bars=5000, energy=7)
    notes = " ".join(a.params["notes"])
    assert "bpm 500 -> 300" in notes and "energy 7 -> 1.5" in notes and "bars" in notes
    b = P.bake(sc, "half-bar-cuts", bpm=240, bars=2)               # cuts every 2nd beat above 200 bpm
    assert 0 < len(b.params["cuts"]) < 16
    low_fps = scene_with_box(fps=8)
    c = P.bake(low_fps, "half-bar-cuts", bpm=180, bars=2)          # cuts too close: Mixxer's calmer fallback
    assert c.params["cuts"] and all(np.diff(c.params["cuts"]) >= 3)
    assert np.isfinite(c.positions).all()


def test_no_lens_pumps_unless_punch():
    sc = scene_with_box()
    a = P.bake(sc, "slingshot", bpm=128, bars=4)
    assert np.ptp(a.lens_mm) == 0.0
    b = P.bake(sc, "slingshot", bpm=128, bars=4, lens_punch=True)
    assert b.lens_mm.max() > a.lens_mm.max() * 1.1
    beats = np.asarray(b.params["beat_frames"])
    up = np.nonzero(b.lens_mm > a.lens_mm[0] * 1.07)[0] + sc.frame_start        # up on the beat, gone in 3 frames
    assert all(np.any((f >= beats - 1.0) & (f <= beats + 3.0)) for f in up)
    L = b.lens_mm
    peaks = [f for f in range(1, b.n_frames - 1) if L[f] > L[f - 1] and L[f] >= L[f + 1]]
    assert all(np.min(np.abs(beats - (f + sc.frame_start))) <= 1.0 for f in peaks)


def test_eduard_shots_on_his_timing():
    sc = scene_with_box()
    a = P.bake(sc, "drop-punch", bpm=120, bars=8, seed=4)        # drop: shots of 6, 8, 4, 6, 8 beats
    assert a.params["cuts"] == [1 + 6 * 12, 1 + 14 * 12, 1 + 18 * 12, 1 + 24 * 12]
    b = P.bake(sc, "drop-punch", bpm=120, bars=8, seed=5)
    assert not np.allclose(a.positions, b.positions)              # another seed: other angles
    c = P.bake(sc, "spiral-in", bpm=120, bars=8)                  # a build: 8s, then 4, 2, 1, 1 into the drop
    assert np.diff([1] + c.params["cuts"] + [385]).tolist() == [96, 96, 96, 48, 24, 12, 12]


def test_long_moves_are_built_in_seamless_blocks():
    sc = scene_with_box()
    a = P.bake(sc, "slingshot", bpm=128, bars=100)
    assert a.params["info"]["blocks"] == 3 and a.params["cuts"] == []
    loop = P.bake(sc, "slingshot", bpm=128, bars=4)                # Mixxer's loops tile: the blocks join seamlessly
    tiled = np.tile(loop.positions, (a.n_frames // loop.n_frames + 1, 1))[:a.n_frames]
    assert np.abs(a.positions - tiled).max() < 1e-3
    qa, ql = a.rotations.astype(float), np.tile(loop.rotations, (a.n_frames // loop.n_frames + 1, 1))[:a.n_frames]
    assert np.abs(np.abs(np.einsum("ij,ij->i", qa, ql)) - 1.0).max() < 1e-5
    b = P.bake(sc, "half-bar-cuts", bpm=128, bars=100)
    assert len(b.params["cuts"]) == 100 * 4 - 1                    # a cut on every beat, block edges too


def test_beat_lists_and_mixxer_beats_dict():
    sc = scene_with_box()
    bt = list(np.cumsum([0.0] + [0.5] * 16 + [0.4] * 16))        # 120 then 150 bpm
    a = P.bake(sc, "half-bar-cuts", beats=bt, bars=8)
    t = (np.asarray(a.params["cuts"]) - 1) / 24.0
    assert all(np.min(np.abs(np.asarray(bt) - x)) <= 0.5 / 24 + 1e-9 for x in t)
    d = {"beat_times": bt, "beats_per_bar": 4, "downbeats": list(range(0, len(bt), 4))}
    b = P.bake(sc, "half-bar-cuts", beats=d, bars=8)
    assert b.params["cuts"] == a.params["cuts"]


def test_basic_moves_do_what_they_say():
    subj = BL.Subject((2.0, 1.0, 1.5), scale=1.0)
    t = np.linspace(0.0, 8.0, 193)
    beats = t / 0.5
    out = {k: P.basic_move(k, t, 8.0, subj, beats, 2.0) for k in P.BASIC_MOVES}
    for k, (pos, aim, roll, lens) in out.items():
        assert pos.shape == (193, 3) and aim.shape == (193, 3) and roll.shape == (193,) and lens.shape == (193,), k
        assert np.isfinite(pos).all() and (lens > 0).all(), k
        again = P.basic_move(k, t[::-1], 8.0, subj, beats[::-1], 2.0)           # pure: same in, same out
        assert np.allclose(again[0][::-1], pos), k
    dist = lambda k: np.linalg.norm(out[k][0] - out[k][1], axis=1)
    assert np.all(np.diff(dist("push-in")) <= 1e-12) and dist("push-in")[-1] < 0.6 * dist("push-in")[0]
    assert np.all(np.diff(dist("pull-out")) >= -1e-12) and dist("pull-out")[-1] > 1.5 * dist("pull-out")[0]
    assert np.all(np.diff(out["crane-up"][0][:, 2]) >= -1e-12) and out["crane-up"][0][-1, 2] > 2.5
    z = out["dolly-zoom"]
    assert z[3][0] == 24.0 and z[3][-1] == 70.0 and np.allclose(dist("dolly-zoom") * 24.0 / z[3], dist("dolly-zoom")[0])
    assert out["truck"][0][0, 1] < 0 < out["truck"][0][-1, 1] and np.ptp(out["truck"][0][:, 0]) < 1e-9
    assert out["flyby"][0][0, 1] < 0 < out["flyby"][0][-1, 1] and np.allclose(np.diff(out["flyby"][0][:, 1], 2), 0)
    idle = P.basic_move("idle", np.arange(0, 41.0, 0.5), 41.0, subj, np.arange(0, 82.0), 2.0)[0]
    az = np.degrees(np.unwrap(np.arctan2(idle[:, 1], idle[:, 0])))
    i16 = int(np.searchsorted(np.arange(0, 41.0, 0.5), 16.0))
    assert abs(az[i16] - az[0] - 360.0) < 1e-6 and abs(az[2 * i16] - az[0] - 720.0) < 1e-6    # a lap per 8 bars (~20 s)
    fast = P.basic_move("idle", np.array([0.0, 16.0]), 41.0, subj, np.array([0.0, 32.0]), 2.0, energy=1.5)[0]
    assert abs(np.degrees(np.arctan2(fast[1, 1], fast[1, 0])) - np.degrees(np.arctan2(fast[0, 1], fast[0, 0]))) < 1e-6


def test_default_view_fits_the_box_front_right_above():
    sc = scene_with_box(1.0, 5.0, -0.6, 0.6, 0.2, 1.9)
    for lens in (18.0, 35.0, 85.0):
        eye, aim, box = P.default_view(sc, "rock", lens)
        assert eye[0] > aim[0] and eye[1] < aim[1] and eye[2] > aim[2]               # right (+X), front (-Y), above
        R = __import__("chimera3d.scene", fromlist=["look_at_matrix3"]).look_at_matrix3(eye, aim)
        cam = (box.corners() - eye) @ R                                              # world -> camera
        depth = -cam[:, 2]
        u = cam[:, 0] / depth / (18.0 / lens)
        v = cam[:, 1] / depth / (18.0 / lens / (16.0 / 9.0))
        assert (depth > 0).all() and max(np.abs(u).max(), np.abs(v).max()) == pytest.approx(0.8, abs=1e-3)


# ------------------------------------------------------------------------------------------------ export
def test_export_keys_follow_mixxers_rules():
    sc = scene_with_box()
    cam = sc.add(Obj("Camera", "camera", __import__("chimera3d.scene", fromlist=["Camera"]).Camera()))
    cam.data.anim = P.bake(sc, "seesaw", bpm=128, bars=2, offset_s=0.13)
    d = P.export_keys(sc, cam)
    keys = d["keys"]
    frames = [k["frame"] for k in keys]
    assert d["source"] == "recipe" and frames == sorted(frames)
    N = cam.data.anim.n_frames
    assert frames[0] == 0.75 and frames[-1] == N + 0.5
    assert len(keys) == 2 * N + 1 + len(d["cuts"]) and d["cuts"] == cam.data.anim.params["cuts"]
    by = {k["frame"]: k for k in keys}
    for c in d["cuts"]:
        assert by[c - 0.5]["interpolation"] == "CONSTANT" and by[c - 0.25]["interpolation"] == "LINEAR"
        assert np.allclose(by[c - 0.25]["location"], cam.data.anim.positions[c - 1], atol=1e-4)
    assert by[N + 0.5]["interpolation"] == "CONSTANT"
    assert sum(k["interpolation"] == "CONSTANT" for k in keys) == len(d["cuts"]) + 1
    for i in range(N):
        k = by[float(i + 1)]
        assert np.allclose(k["location"], cam.data.anim.positions[i], atol=1e-4)
        assert abs(abs(np.dot(k["rotation_quaternion"], cam.data.anim.rotations[i])) - 1.0) < 1e-5
        assert abs(k["lens"] - cam.data.anim.lens_mm[i]) < 1e-3
    q = np.array([k["rotation_quaternion"] for k in keys])
    assert quats_ok(q)
    assert [m["frame"] for m in d["markers"]] == d["cuts"]
    assert d["motion_blur"] == {"shutter": 0.5, "position": "CENTER"} and d["rotation_mode"] == "QUATERNION"
    # a move that was changed after baking is keyed frame by frame (the recipe no longer matches)
    cam.data.anim.positions = cam.data.anim.positions + np.float32(0.5)
    d2 = P.export_keys(sc, cam)
    assert d2["source"] == "frames" and len(d2["keys"]) == N + len(d2["cuts"])
    k2 = {k["frame"]: k for k in d2["keys"]}
    for c in d2["cuts"]:
        assert k2[float(c - 1)]["interpolation"] == "CONSTANT" and k2[c - 0.25]["interpolation"] == "LINEAR"


def test_export_any_anim_and_still_camera():
    from chimera3d.scene import Camera
    sc = scene_with_box()
    cam = sc.add(Obj("Cam", "camera", Camera(lens_mm=40.0), location=(0, -5, 1), rotation=(90, 0, 0)))
    d = P.export_keys(sc, cam)
    assert len(d["keys"]) == 1 and d["source"] == "still"
    fwd, up = P.quat_to_forward_up(np.array([d["keys"][0]["rotation_quaternion"]]))
    assert np.allclose(fwd[0], [0, 1, 0], atol=1e-6) and np.allclose(up[0], [0, 0, 1], atol=1e-6)
    T = 10
    q = np.tile([1.0, 0, 0, 0], (T, 1))
    q[5:] *= -1                                         # a sign flip in the data: the export makes it continuous
    cam.data.anim = CameraAnim(np.zeros((T, 3)), q, np.full(T, 30.0), preset="custom", params={"cuts": [6]})
    d = P.export_keys(sc, cam)
    assert d["source"] == "frames" and quats_ok([k["rotation_quaternion"] for k in d["keys"]])
    assert [k["frame"] for k in d["keys"] if k["interpolation"] == "CONSTANT"] == [5.0, 10.0]


# ------------------------------------------------------------------------------------------------ commands
def _ok(res):
    ok, results = res
    assert ok, results[-1]["message"]
    return results


def test_commands(c3d, tmp_path):
    scene_with_box(2, 4, -0.5, 0.5, 0, 1.5).save(c3d.scene_path)
    r = _ok(c3d("camera"))[0]
    assert r["message"].startswith("camera Camera added") and "aiming at the scene" in r["message"]
    sc = c3d.load()
    cam = sc.objects["Camera"]
    assert sc.active_camera == "Camera" and cam.location[0] > 3 and cam.location[1] < 0 and cam.location[2] > 0.75
    r = _ok(c3d("camera --lens 50"))[0]
    assert "50mm" in r["message"] and c3d.load().objects["Camera"].location == cam.location
    _ok(c3d("camera --at 0,-8,3 --aim rock"))
    cam = c3d.load().objects["Camera"]
    assert np.allclose(cam.location, (0, -8, 3))
    r = _ok(c3d("camera CAM_hero --lens 900"))[0]
    assert "C3D_CAM_hero" in r["message"] and "lens 900 -> 400" in r["message"]
    r = _ok(c3d("cammove slingshot --bpm 128 --bars 4 --target rock"))[0]
    assert "frames 1-180" in r["message"] and "MB15" in r["message"] and r["data"]["frames"] == 180
    sc = c3d.load()
    assert sc.frame_end == 180 and sc.objects[sc.active_camera].data.anim.n_frames == 180
    r = _ok(c3d("cammove half-bar-cuts --bpm 128 --bars 2"))[0]
    assert "7 cuts" in r["message"] and "cuts at" in r["message"]
    r = _ok(c3d("campresets fast"))[0]
    assert "slingshot" in r["message"] and "idle" not in r["message"]
    assert len(_ok(c3d("campresets"))[0]["message"].splitlines()) <= 44
    out = tmp_path / "cam.json"
    r = _ok(c3d(f"camexport {out}"))[0]
    d = json.load(open(out))
    assert d["format"] == "chimera3d-camera" and d["cuts"] == r["data"]["cuts"] and r["files"] == [str(out)]
    assert r["data"]["source"] == "recipe"              # rebuilt exactly after the scene was saved and loaded
    r = _ok(c3d("camexport"))[0]                         # default: under the data folder's out/
    assert r["files"][0].startswith(os.environ["CHIMERA3D_DATA"]) and os.path.exists(r["files"][0])
    r = _ok(c3d("camclear"))[0]
    assert "removed the move" in r["message"]
    assert c3d.load().objects[c3d.load().active_camera].data.anim is None
    assert "no move" in _ok(c3d("camclear"))[0]["message"]
    ok, res = c3d("cammove nosuchmove")
    assert not ok and "campresets" in res[-1]["message"]
    ok, res = c3d("camclear rock")
    assert not ok and "camera" in res[-1]["message"]
    ok, res = c3d("cammove idle --song nope.mp3")
    assert not ok and ".wav" in res[-1]["message"]


def test_cammove_on_empty_scene_makes_a_camera(c3d):
    r = _ok(c3d("cammove idle --bars 1"))[0]
    assert "(new)" in r["message"] and "empty scene" in r["message"]
    assert c3d.load().active_camera == "Camera"


# ------------------------------------------------------------------------------------------------ timing
def test_beat_clock():
    c = TM.BeatClock.steady(120, 0.35)
    assert c.bar_at_or_after(0.0) == pytest.approx(0.35) and c.bar_at_or_before(0.0) == pytest.approx(-1.65)
    assert c.bars_after(0.0, 8) == pytest.approx(16.35)
    g = TM.beat_grid(128, offset=0.35, bars=2)
    assert g["offset"] == pytest.approx(0.35) and g["downbeats"] == [0, 4, 8] and g["seconds"] == pytest.approx(4.1)
    cl = TM.BeatClock.from_beats([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], [0, 4])
    assert cl.bar_at_or_before(0.0) == pytest.approx(-1.5) and cl.bars_after(0.0, 3) == pytest.approx(6.5)
    assert np.allclose(cl.beats_since([0.5, 0.75, 4.0], 0.5), [0.0, 0.5, 7.0])
    with pytest.raises(C3DError):
        TM.BeatClock.from_beats([1.0, 1.0])


@pytest.mark.parametrize("bpm,offset,bits", [(128, 0.25, 16), (90, 0.1, 24), (140, 1.3, 32), (120, 0.0, 8)])
def test_estimate_bpm_on_synthetic_drums(tmp_path, bpm, offset, bits):
    p = tmp_path / f"d{bpm}.wav"
    write_wav(p, drums(bpm, offset), bits=bits)
    r = TM.estimate_bpm(str(p))
    assert abs(r["bpm"] - bpm) < 0.1, r["bpm"]
    spb = 60.0 / bpm
    first = offset % (4 * spb)
    assert abs(r["offset"] - first) < 0.015 or abs(r["offset"] - first - 4 * spb) < 0.015, (r["offset"], first)
    assert abs(r["duration"] - 20.0) < 0.01 and r["strength"] > 2
    beats = np.asarray(r["beats"])
    assert np.allclose(np.diff(beats), spb, atol=1e-3) and r["downbeats"][0] == int(np.argmin(np.abs(beats -
                                                                                                    r["offset"])))


def test_estimate_bpm_given_tempo_and_bad_files(tmp_path):
    p = tmp_path / "d.wav"
    write_wav(p, drums(174, 0.4, seconds=12.0))
    r = TM.estimate_bpm(str(p), bpm=174)
    assert r["bpm"] == 174 and abs(r["offset"] - 0.4) < 0.015
    silent = tmp_path / "s.wav"
    write_wav(silent, np.zeros(22050 * 3))
    with pytest.raises(C3DError, match="--bpm"):
        TM.estimate_bpm(str(silent))
    junk = tmp_path / "j.wav"
    junk.write_bytes(b"not a wav at all" * 10)
    with pytest.raises(C3DError, match="WAV"):
        TM.estimate_bpm(str(junk))
    with pytest.raises(C3DError, match="not found"):
        TM.estimate_bpm(str(tmp_path / "missing.wav"))


def test_cammove_song_covers_the_whole_song(c3d, tmp_path):
    p = tmp_path / "song.wav"
    write_wav(p, drums(128, 0.25, seconds=15.0))
    scene_with_box().save(c3d.scene_path)
    r = _ok(c3d(f"cammove half-bar-cuts --song {p}"))[0]
    assert "128 bpm" in r["message"] and r["data"]["frames"] == 360 and r["data"]["bpm"] == 128
    cuts = np.asarray(r["data"]["cuts"])
    ph = ((cuts - 1) / 24.0 - 0.25) % (60 / 128.0)
    assert np.all(np.minimum(ph, 60 / 128.0 - ph) <= 0.5 / 24 + 0.01)          # each on the frame nearest a beat
    r = _ok(c3d(f"cammove idle --song {p} --bars 2"))[0]
    assert r["data"]["bars"] == 2


# ------------------------------------------------------------------------------------------------ Blender
def _blender():
    from chimera3d import config
    b = config.blender_path()
    return b if b and os.path.exists(b) else None


@pytest.mark.skipif(_blender() is None, reason="Blender is not installed")
def test_blender_apply_keys_the_camera(tmp_path):
    from chimera3d.scene import Camera
    sc = scene_with_box()
    cam = sc.add(Obj("CAM_x", "camera", Camera()))
    cam.data.anim = P.bake(sc, "half-bar-cuts", bpm=128, bars=2)
    d = {"format": "chimera3d-camera", "version": 1}
    d.update(P.export_keys(sc, cam))
    jp = tmp_path / "cam.json"
    jp.write_text(json.dumps(d))
    verify = tmp_path / "verify.py"
    verify.write_text(r'''
import bpy, json, sys, math, importlib.util
from mathutils import Quaternion, Vector
mod, jp, out = sys.argv[sys.argv.index('--') + 1:]
sys.dont_write_bytecode = True     # (Blender's Python ignores PYTHONDONTWRITEBYTECODE: no __pycache__ in the project)
spec = importlib.util.spec_from_file_location('blender_apply', mod)
ba = importlib.util.module_from_spec(spec); spec.loader.exec_module(ba)
res = ba.apply(jp, None)
sc = bpy.context.scene
cam = bpy.data.objects[res['camera']]
d = json.load(open(jp))
keys = {round(k['frame'], 4): k for k in d['keys']}
wp = wa = wl = 0.0
for F in range(d['frame_start'], d['frame_end'] + 1):
    sc.frame_set(F)
    k = keys[float(F)]
    m = cam.matrix_world
    wp = max(wp, (m.translation - Vector(k['location'])).length)
    a = m.to_quaternion().rotation_difference(Quaternion(k['rotation_quaternion'])).angle
    wa = max(wa, math.degrees(min(a, 2 * math.pi - a)))
    wl = max(wl, abs(cam.data.lens - k['lens']))
c = d['cuts'][0]
sc.frame_set(c - 1, subframe=0.7)
held = (cam.matrix_world.translation - Vector(keys[round(c - 0.5, 4)]['location'])).length
from bpy_extras.anim_utils import action_get_channelbag_for_slot
ad = cam.animation_data
fc = action_get_channelbag_for_slot(ad.action, ad.action_slot).fcurves.find('location', index=0)
interp = {round(kp.co[0], 3): kp.interpolation for kp in fc.keyframe_points}
r = sc.render
json.dump(dict(res=res, wp=wp, wa=wa, wl=wl, held=held, old=interp[round(c - 0.5, 3)], new=interp[round(c - 0.25, 3)],
               mb=[r.use_motion_blur, r.motion_blur_shutter, r.motion_blur_position], active=sc.camera == cam,
               mode=cam.rotation_mode, markers=len([m for m in sc.timeline_markers if m.name.startswith('C3D ')]),
               fps=r.fps), open(out, 'w'))
''')
    res_path = tmp_path / "res.json"
    env = dict(os.environ, BLENDER_USER_RESOURCES=str(tmp_path / "bl_user"))
    proc = subprocess.run([_blender(), "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(verify),
                           "--", os.path.join(PKG, "blender_apply.py"), str(jp), str(res_path)],
                          capture_output=True, text=True, timeout=180, env=env)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    r = json.load(open(res_path))
    assert r["res"]["camera"] == "C3D_CAM_x"                       # never a Mixxer-owned CAM_ name
    assert r["wp"] < 1e-4 and r["wa"] < 0.01 and r["wl"] < 1e-3
    assert r["held"] < 1e-5 and r["old"] == "CONSTANT" and r["new"] == "LINEAR"
    assert r["mb"] == [True, 0.5, "CENTER"] and r["active"] and r["mode"] == "QUATERNION"
    assert r["markers"] == len(d["cuts"]) and r["fps"] == 24
    # the command-line form saves a .blend
    blend = tmp_path / "out.blend"
    proc = subprocess.run([_blender(), "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                           os.path.join(PKG, "blender_apply.py"), "--", str(jp), "--camera", "Shot",
                           "--out", str(blend)], capture_output=True, text=True, timeout=180, env=env)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert blend.exists() and not (tmp_path / "out.blend1").exists()
    assert "keyed Shot" in proc.stdout


# ------------------------------------------------------------------------------------------------ review: regressions
def test_camera_all_means_everything(c3d):
    """'camera all' made a camera named 'all'; 'camera --aim all' failed with 'no object named all'."""
    scene_with_box().save(c3d.scene_path)
    r = _ok(c3d("camera all"))[0]
    assert r["message"].startswith("camera Camera added") and "aiming at the scene" in r["message"]
    assert [o.name for o in c3d.load().objects.values() if o.kind == "camera"] == ["Camera"]
    _ok(c3d("camera --at 0,-9,1"))
    r = _ok(c3d("camera --aim all"))[0]
    sc = c3d.load()
    assert "aiming at the scene" in r["message"] and np.allclose(sc.objects["Camera"].location, (0, -9, 1))
    ok, res = c3d("camera --at 0,0,0.675 --aim rock")               # sitting on its own aim point: a clean error
    assert not ok and "--at" in res[-1]["message"] and len(c3d.load().objects) == 2


@pytest.mark.parametrize("line,want", [
    ("cammove slingshot rock", dict(preset="slingshot", target="rock", bpm=120)),
    ("cammove slingshot 128", dict(preset="slingshot", bpm=128, bars=8)),
    ("cammove slingshot rock 128 4", dict(preset="slingshot", target="rock", bpm=128, bars=4)),
    ("cammove rock slingshot", dict(preset="slingshot", target="rock")),
    ("cammove half bar cuts", dict(preset="half-bar-cuts")),
    ("cammove 123 cut 90", dict(preset="123-cut", bpm=90)),
    ("cammove idle 2 bars at 128 bpm", dict(preset="idle", bpm=128, bars=2)),
    ("cammove orbit for 1:30", dict(preset="orbit", seconds=90.0)),
    ("cammove M240 3 rock", dict(preset="half-bar-cuts", target="rock")),
    ("cammove slingshoot rock", dict(preset="slingshot", target="rock")),
    ("cammove slingshot --seconds 1:30", dict(preset="slingshot", seconds=90.0)),
])
def test_cammove_reads_near_miss_words(c3d, line, want):
    """Small models write 'cammove slingshot rock 128' or 'cammove half bar cuts': read them (with a note) instead of
    'unexpected rock'."""
    sc = scene_with_box()
    sc.add(Obj("tree", "mesh", box_mesh(3, 4, 0, 1, 0, 2)))
    sc.save(c3d.scene_path)
    r = _ok(c3d(line))[0]
    d = r["data"]
    assert d["preset"] == want["preset"], r["message"]
    pr = c3d.load().objects["Camera"].data.anim.params
    assert pr["target"] == want.get("target", "the scene")
    if "bpm" in want:
        assert d["bpm"] == want["bpm"]
    if "bars" in want:
        assert d["bars"] == want["bars"]
    if "seconds" in want:
        assert d["seconds"] == pytest.approx(want["seconds"])


@pytest.mark.parametrize("line,words", [("cammove slingshot 128 --bpm 140", "tempos"),
                                        ("cammove slingshot rock --target tree", "objects"),
                                        ("cammove rock 128", "which move"),
                                        ("cammove fisheye", "top-spin"), ("cammove crazzy", "slingshot"),
                                        ("cammove fast", "campresets fast")])
def test_cammove_word_errors_say_what_to_type(c3d, line, words):
    sc = scene_with_box()
    sc.add(Obj("tree", "mesh", box_mesh(3, 4, 0, 1, 0, 2)))
    sc.save(c3d.scene_path)
    ok, res = c3d(line)
    assert not ok and words in res[-1]["message"], res[-1]["message"]
    assert not any(o.kind == "camera" for o in c3d.load().objects.values())     # a failed cammove adds no camera


def test_campresets_synonyms(c3d):
    assert [p.key for p in P.list_presets("slow")[0]] == [p.key for p in P.list_presets("calm")[0]]
    assert P.list_presets("wild")[1] == "crazy" and P.list_presets("high-motion")[1] == "fast"
    for kind in ("128 bpm", "bpm 128", "128bpm"):
        assert P.list_presets(kind)[1] == "good at 128 bpm"
    r = _ok(c3d("campresets 128 bpm"))[0]                     # (two words, unquoted)
    assert "good at 128 bpm" in r["message"]


def test_parented_camera_gets_world_poses(c3d):
    """camera --at and cammove's first pose are world poses: under a parent they go through the parent's transform."""
    from chimera3d.scene import Camera
    sc = scene_with_box()
    sc.add(Obj("rig", "empty", None, location=(10.0, 2.0, 1.0), rotation=(0.0, 0.0, 90.0), scale=(2.0, 2.0, 2.0)))
    sc.add(Obj("Camera", "camera", Camera(), parent="rig"))
    sc.save(c3d.scene_path)
    _ok(c3d("camera --at 0,-6,2 --aim rock"))
    sc = c3d.load()
    m = sc.world_matrix("Camera")
    assert np.allclose(m[:3, 3], (0, -6, 2), atol=1e-6)
    fwd = -m[:3, 2] / np.linalg.norm(m[:3, 2])
    box = P.measure_subject(sc, "rock")
    aim = np.asarray(box.base) + [0, 0, 0.45 * box.size[2]]
    assert np.allclose(fwd, (aim - m[:3, 3]) / np.linalg.norm(aim - m[:3, 3]), atol=1e-6)
    _ok(c3d("cammove slingshot --bars 1"))
    sc = c3d.load()
    a = sc.objects["Camera"].data.anim
    m = sc.world_matrix("Camera")
    R = m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)
    assert np.allclose(m[:3, 3], a.positions[0], atol=1e-4)
    assert np.allclose(R, quat_to_matrix3(a.rotations[0].astype(float)), atol=1e-5)


def test_export_frames_path_holds_bad_frames():
    """A camera anim with NaN rows or a zero quaternion (not from cammove) exported NaN keys (invalid JSON)."""
    from chimera3d.scene import Camera
    sc = scene_with_box()
    cam = sc.add(Obj("Cam", "camera", Camera(lens_mm=30.0)))
    T = 8
    pos = np.tile([0.0, -5.0, 1.0], (T, 1))
    pos[3] = np.nan
    q = np.tile([0.7071068, 0.7071068, 0.0, 0.0], (T, 1))
    q[5] = 0.0
    q[6] *= 3.0                                          # (not unit)
    lens = np.full(T, 30.0)
    lens[2] = np.inf
    cam.data.anim = CameraAnim(pos, q, lens, preset="custom")
    d = P.export_keys(sc, cam)
    json.dumps(d, allow_nan=False)
    k = d["keys"]
    assert len(k) == T and quats_ok([x["rotation_quaternion"] for x in k])
    assert k[3]["location"] == [0.0, -5.0, 1.0] and k[2]["lens"] == 30.0
    cam.data.anim = CameraAnim(np.full((3, 3), np.nan), q[:3], lens[:3])
    with pytest.raises(C3DError, match="camclear"):
        P.export_keys(sc, cam)
    cam.data.anim = P.bake(sc, "slingshot", bars=1)              # a hand-edited recipe that no longer reads
    del cam.data.anim.params["recipe"]["clock"]
    d = P.export_keys(sc, cam)
    assert d["source"] == "frames" and len(d["keys"]) == cam.data.anim.n_frames


def test_export_after_an_import_trimmed_the_move():
    """io.merge_into trims a camera move to a later frame_start keeping its frames' numbers; the export shifted the
    cuts by the frame_start difference as well."""
    from chimera3d.io import merge_into
    from chimera3d.scene import Camera
    src = scene_with_box()
    cam = src.add(Obj("Cam", "camera", Camera()))
    cam.data.anim = P.bake(src, "half-bar-cuts", bpm=120, bars=2)
    cuts = list(cam.data.anim.params["cuts"])
    before = cam.data.anim.positions.copy()            # (merge_into trims the anim in place)
    dst = Scene(frame_start=11)
    merge_into(dst, src)
    d = P.export_keys(dst, dst.objects["Cam"])
    assert d["frame_start"] == 11 and d["cuts"] == [c for c in cuts if c > 11]
    by = {k["frame"]: k for k in d["keys"]}
    assert d["source"] == "frames" and np.allclose(by[float(cuts[1])]["location"], before[cuts[1] - 1], atol=1e-5)


def test_frame_cap_and_beat_list_tempo_note(monkeypatch):
    sc = scene_with_box()
    monkeypatch.setattr(P, "MAX_FRAMES", 500)
    a = P.bake(sc, "idle", seconds=60.0)
    assert a.n_frames == 500 and any("capped at 500 frames" in n for n in a.params["notes"])
    b = P.bake(sc, "idle", beats=[0.0, 0.001, 0.002], seconds=1.0)
    assert any("check it" in n for n in b.params["notes"])


def test_cut_error_at_24fps_does_not_ask_for_24fps():
    with pytest.raises(C3DError) as e:
        P.bake(scene_with_box(), "half-bar-cuts", beats=[0.0, 0.5, 0.6, 9.0, 9.1, 30.0])
    assert "24 fps or more" not in str(e.value) and "whip-orbit" in str(e.value)


def test_point_target_is_aimed_at_exactly():
    sc = Scene()
    sc.add(Obj("dot", "empty", None, location=(1.0, 2.0, 3.0)))
    box = P.measure_subject(sc, "dot")
    assert np.allclose(np.asarray(box.base) + [0, 0, 0.45 * box.size[2]], (1.0, 2.0, 3.0))


def test_tempo_strength_flags_beatless_audio(tmp_path):
    """A DC step or one click scored a 'strong' beat (strength 15-29) on a grid that missed nearly every beat."""
    sr = 22050
    t = np.arange(sr * 12) / sr
    for name, y in (("dc", np.full(len(t), 0.3)), ("click", np.where((t > 5) & (t < 5.02), 0.9, 0.0)),
                    ("hum", 0.5 * np.sin(2 * np.pi * 220 * t))):
        p = tmp_path / f"{name}.wav"
        write_wav(p, y)
        r = TM.estimate_bpm(str(p))
        assert r["strength"] < 2.0 and r["hit_rate"] < 0.3, (name, r["strength"], r["hit_rate"])
    p = tmp_path / "drums.wav"
    write_wav(p, drums(128, 0.25, seconds=12.0))
    r = TM.estimate_bpm(str(p))
    assert r["strength"] > 2.0 and r["hit_rate"] > 0.8


def test_broken_wav_headers_give_clean_errors(tmp_path):
    def riff(chunks):
        body = b"WAVE" + b"".join(c + struct.pack("<I", len(d)) + d + (b"\0" if len(d) & 1 else b"") for c, d in chunks)
        return b"RIFF" + struct.pack("<I", len(body)) + body
    pcm = (np.sin(np.arange(22050 * 3) / 3.0) * 9000).astype("<i2").tobytes()
    p = tmp_path / "short_fmt.wav"
    p.write_bytes(riff([(b"fmt ", b"\x01\x00\x01\x00"), (b"data", pcm)]))
    with pytest.raises(C3DError, match="WAV"):
        TM.estimate_bpm(str(p))


def test_camexport_hint_is_pasteable(c3d, tmp_path):
    """The printed Blender line must survive a space in the path (the data folder is '/Volumes/Extreme SSD/...')."""
    import shlex
    scene_with_box().save(c3d.scene_path)
    out = tmp_path / "my exports" / "cam one.json"
    r = _ok(c3d(f"cammove idle --bars 1; camexport '{out}'"))[-1]
    line = r["message"].splitlines()[1].split("Blender: ", 1)[1]
    argv = shlex.split(line)
    assert argv[argv.index("--") + 1] == str(out) and os.path.exists(argv[argv.index("--python") + 1])


@pytest.mark.skipif(_blender() is None, reason="Blender is not installed")
def test_blender_apply_never_keys_mixxer_cameras_and_fisheye_in_cycles(tmp_path):
    """--camera CAM_Mixxer used to key Mixxer's own camera when it exists; markers bound to other cameras override
    scene.camera (now reported); a fisheye move becomes a panoramic camera under Cycles."""
    from chimera3d.scene import Camera
    sc = scene_with_box()
    cam = sc.add(Obj("Shot", "camera", Camera()))
    cam.data.anim = P.bake(sc, "top-spin", bpm=128, bars=1)
    d = {"format": "chimera3d-camera", "version": 1}
    d.update(P.export_keys(sc, cam))
    jp = tmp_path / "cam.json"
    jp.write_text(json.dumps(d))
    setup = tmp_path / "setup.py"
    setup.write_text(r'''
import bpy, sys
out = sys.argv[sys.argv.index('--') + 1]
sc = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
cd = bpy.data.cameras.new('CAM_Mixxer'); mx = bpy.data.objects.new('CAM_Mixxer', cd); sc.collection.objects.link(mx)
mx.location = (1.0, 2.0, 3.0)
m = sc.timeline_markers.new('mixxer shot', frame=1); m.camera = mx
try:
    sc.render.engine = 'CYCLES'
except TypeError:
    pass
bpy.ops.wm.save_as_mainfile(filepath=out)
''')
    check = tmp_path / "check.py"
    check.write_text(r'''
import bpy, json, sys
out = sys.argv[sys.argv.index('--') + 1]
mx = bpy.data.objects['CAM_Mixxer']; ours = bpy.data.objects.get('C3D_CAM_Mixxer')
json.dump(dict(mx_loc=list(mx.location), mx_anim=mx.animation_data is not None, ours=ours is not None,
               ours_type=ours.data.type if ours else None, engine=bpy.context.scene.render.engine,
               keyed=bool(ours and ours.animation_data and ours.animation_data.action)), open(out, 'w'))
''')
    blend = tmp_path / "mx.blend"
    env = dict(os.environ, BLENDER_USER_RESOURCES=str(tmp_path / "bl_user"))
    run = lambda *a: subprocess.run([_blender(), "-b", "--factory-startup", "--python-exit-code", "1"] + list(a),
                                    capture_output=True, text=True, timeout=180, env=env)
    p = run("--python", str(setup), "--", str(blend))
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:]
    p = run(str(blend), "--python", os.path.join(PKG, "blender_apply.py"), "--", str(jp), "--camera", "CAM_Mixxer")
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:]
    assert "Mixxer owns that name" in p.stdout and "switch to other cameras" in p.stdout
    res = tmp_path / "res.json"
    p = run(str(blend), "--python", str(check), "--", str(res))
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:]
    r = json.load(open(res))
    assert r["mx_loc"] == [1.0, 2.0, 3.0] and not r["mx_anim"]         # Mixxer's camera untouched
    assert r["ours"] and r["keyed"]
    assert r["engine"] == "CYCLES" and r["ours_type"] == "PANO"         # Mixxer's Equisolid fisheye under Cycles


def test_camexport_camera_name_and_self_target(c3d, tmp_path, monkeypatch):
    """'camexport Camera' wrote ./Camera.json (into whatever folder c3d ran in, the source tree too); it means the
    camera. 'cammove ... --target Camera' made the camera circle its own position."""
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    scene_with_box().save(c3d.scene_path)
    r = _ok(c3d("cammove idle --bars 1; camexport Camera"))
    assert "1 bar at" in r[0]["message"] and "1 bars" not in r[0]["message"]
    assert r[1]["files"][0].startswith(os.environ["CHIMERA3D_DATA"]) and not os.listdir(work)
    ok, res = c3d("cammove slingshot --target Camera")
    assert not ok and "--target rock" in res[-1]["message"]


def test_help_labels_read_as_defaults():
    from chimera3d.registry import COMMANDS, tool_schema
    import chimera3d.ops.camera  # noqa: F401
    h = COMMANDS["cammove"].help()
    assert "target: object to move round, or all (default all)" in h and "(default obj)" not in h
    props = tool_schema(COMMANDS["camexport"])["function"]["parameters"]["properties"]
    assert props["camera"]["description"].endswith("(default active)")


def test_cammove_words_name_the_camera_or_fail_clearly(c3d):
    sc = scene_with_box()
    from chimera3d.scene import Camera
    sc.add(Obj("Camera", "camera", Camera()))
    sc.add(Obj("Cam2", "camera", Camera()))
    sc.save(c3d.scene_path)
    r = _ok(c3d("cammove slingshot Cam2 rock"))[0]                  # a camera's name is the camera to move
    assert r["data"]["camera"] == "Cam2" and "--camera Cam2" in r["message"]
    assert c3d.load().objects["Cam2"].data.anim.params["target"] == "rock"
    ok, res = c3d("cammove idle rok")                              # a typo in the object: say so, with the fix
    assert not ok and "did you mean rock" in res[-1]["message"] and "--target rock" in res[-1]["message"]
    ok, res = c3d("cammove slingshot Cam2 --camera Camera")
    assert not ok and "two cameras" in res[-1]["message"]


# ------------------------------------------------------------------------------------------------ phase 3
from chimera3d.cameras import blender_apply as BA          # noqa: E402  (outside Blender: load() and check() work)

NOT_EXPORT = "is not a Chimera3D camera export (make one with: c3d camexport)"


def _cam_json(preset="half-bar-cuts", name="Shot", bars=1):
    """A real camexport dict for a baked move."""
    from chimera3d.scene import Camera
    sc = scene_with_box()
    cam = sc.add(Obj(name, "camera", Camera()))
    cam.data.anim = P.bake(sc, preset, bpm=128, bars=bars)
    d = {"format": "chimera3d-camera", "version": 1}
    d.update(P.export_keys(sc, cam))
    return json.loads(json.dumps(d))


NOT_CAMERA_FILES = [b"", b"  \n", b"not json at all", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", b"[1, 2]",
                    b'"chimera3d-camera"', b"5", b"null", b"{", b'{"format": "chimera3d-camera"', b'{"keys": []}',
                    b'{"format": "a-camera", "keys": []}', b'{"format": "chimera3d-camera"}',
                    b'{"format": "chimera3d-camera", "keys": {}}', b'{"format": "chimera3d-camera", "keys": 3}',
                    b'{"format": "\xff\xfe"}', b'{"a":' * 100000 + b"1" + b"}" * 100000]


@pytest.mark.parametrize("raw", NOT_CAMERA_FILES, ids=lambda r: repr(r[:16]))
def test_k15_load_refuses_what_is_not_a_camera_export(tmp_path, raw):
    """K15: a JSON list or string, a picture, text, or an object without the format and keys raised AttributeError or
    JSONDecodeError (or worse, later, half way through keying): now one ValueError that says what to do."""
    p = tmp_path / "cam.json"
    p.write_bytes(raw)
    with pytest.raises(ValueError) as e:
        BA.load(str(p))
    assert str(e.value) == f"{p} {NOT_EXPORT}"


def test_k15_load_lets_a_missing_file_say_so(tmp_path):
    with pytest.raises(FileNotFoundError):
        BA.load(str(tmp_path / "nope.json"))


BROKEN = [  # (what to break in a real export, words the error must have)
    (lambda d: d.update(keys=[]), "it has no camera keys"),
    (lambda d: d["keys"][-1].pop("frame"), "has no frame number"),           # (used to fail after a camera was made)
    (lambda d: d["keys"][2].update(frame=float("nan")), "key 3 has no frame number"),
    (lambda d: d["keys"][2].update(frame=True), "key 3 has no frame number"),
    (lambda d: d["keys"][2].update(frame="12"), "key 3 has no frame number"),
    (lambda d: d["keys"][2].update(frame=2_000_000), "key 3 has no frame number"),
    (lambda d: d["keys"][2].update(frame=10 ** 400), "key 3 has no frame number"),
    (lambda d: d["keys"][3].update(location=[0, 0]), "key 4 has no location (3 numbers)"),
    (lambda d: d["keys"][3].update(location=[0, float("inf"), 0]), "key 4 has no location"),
    (lambda d: d["keys"][3].update(location=[0, 1e300, 0]), "key 4 has no location"),
    (lambda d: d["keys"][3].update(location="0,0,0"), "key 4 has no location"),
    (lambda d: d["keys"][3].update(rotation_quaternion=[0, 0, 0, 0]), "key 4 has no rotation_quaternion"),
    (lambda d: d["keys"][3].update(rotation_quaternion=[1, 0, 0]), "key 4 has no rotation_quaternion"),
    (lambda d: d["keys"][1].update(lens=0), "key 2's lens is 0"),
    (lambda d: d["keys"][1].update(lens="wide"), "key 2's lens is 'wide'"),
    (lambda d: d["keys"].__setitem__(1, [1, 2, 3]), "key 2 is not an object"),
    (lambda d: d.update(markers={"cut 1": 12}), "markers is not a list"),
    (lambda d: d["markers"].append({"name": "late"}), "marker 4 has no frame number"),  # (failed after keying)
    (lambda d: d["markers"].append("cut"), "marker 4 has no frame number"),
    (lambda d: d["markers"].append({"frame": -5_000_000}), "marker 4 has no frame number"),
    (lambda d: d.update(cuts=["12"]), "cuts is not a list of frame numbers"),
    (lambda d: d.update(cuts=12), "cuts is not a list of frame numbers"),
    (lambda d: d.update(fps=0), "fps is 0, not frames per second"),
    (lambda d: d.update(fps="24"), "fps is '24'"),
    (lambda d: d.update(fps=float("nan")), "fps is nan"),
    (lambda d: d.update(frame_start="1"), "frame_start is '1'"),
    (lambda d: d.update(frame_end=5_000_000), "frame_end is 5000000"),             # (frame_end: null failed late)
    (lambda d: d.update(frame_start=50, frame_end=10), "frame_end 10 is before frame_start 50"),
    (lambda d: d.update(sensor_width=0), "sensor_width is 0"),
    (lambda d: d.update(clip_end=-1), "clip_end is -1"),
    (lambda d: d.update(clip_start="near"), "clip_start is 'near'"),
    (lambda d: d.update(fisheye=True), "fisheye is True"),                          # (failed late, in Cycles)
    (lambda d: d.update(fisheye="yes"), "fisheye is 'yes'"),
    (lambda d: d.update(fisheye={"fov": "wide"}), "fisheye fov is 'wide'"),
    (lambda d: d.update(camera=5), "camera is 5, not a name"),
    (lambda d: d.update(camera=["Shot"]), "camera is ['Shot'], not a name"),
]


@pytest.mark.parametrize("i", range(len(BROKEN)))
def test_k15_load_checks_every_key_marker_and_frame(tmp_path, i):
    """K15: every value apply() uses is checked before it makes or keys anything, so a bad file never leaves a camera
    half keyed; the error names the entry and says how to get a good file."""
    change, words = BROKEN[i]
    d = _cam_json()
    assert len(d["markers"]) == 3 and BA.check(json.loads(json.dumps(d)))["keys"]    # (the export itself reads)
    change(d)
    p = tmp_path / "cam.json"
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError) as e:
        BA.load(str(p))
    msg = str(e.value)
    assert msg.startswith(f"{p}: ") and words in msg and msg.endswith("(make it again with: c3d camexport)"), msg
    assert len(msg) < len(str(p)) + 160


def _hand_key(frame, **kw):
    k = {"frame": frame, "location": [0.0, -5.0, 1.0], "rotation_quaternion": [1.0, 0.0, 0.0, 0.0]}
    k.update(kw)
    return k


def test_k15_check_gives_apply_its_values(tmp_path):
    d = _cam_json()
    frames = sorted(k["frame"] for k in d["keys"])
    d["keys"] = d["keys"][::-1]                                       # any order: sorted by frame
    p = tmp_path / "cam.json"
    p.write_bytes(b"\xef\xbb\xbf \n" + json.dumps(d).encode("utf-8"))  # a BOM and blank space first
    c = BA.load(str(p))
    assert [k["frame"] for k in c["keys"]] == frames and c["camera"] == "Shot" and c["preset"] == "half-bar-cuts"
    assert (c["fps"], c["frame_start"], c["frame_end"]) == (24, 1, d["frame_end"])
    assert c["cuts"] == d["cuts"] and [m["frame"] for m in c["markers"]] == d["cuts"]
    assert {k["interpolation"] for k in c["keys"]} == {"LINEAR", "CONSTANT"} and c["fisheye"] is None
    # a hand-made file: what is missing or null gets apply()'s defaults; an unknown interpolation is Linear
    m = {"format": "chimera3d-camera", "keys": [_hand_key(2, lens=None, interpolation="bezier"), _hand_key(1.5)],
         "markers": None, "cuts": None, "fisheye": None, "camera": "  ", "frame_end": None, "preset": 5}
    c = BA.check(m, "hand.json")
    assert [k["frame"] for k in c["keys"]] == [1.5, 2.0] and c["keys"][1]["lens"] == 35.0
    assert c["keys"][1]["interpolation"] == "LINEAR" and c["camera"] is None and c["preset"] is None
    assert (c["fps"], c["frame_start"], c["frame_end"], c["markers"], c["cuts"]) == (None, None, None, [], [])
    assert (c["sensor_width"], c["clip_start"], c["clip_end"], c["fisheye"]) == (36.0, 0.05, 1000.0, None)
    assert BA.check(dict(m, fisheye={"lens": 10}))["fisheye"] == {"lens": 10.0, "fov": 180.0}
    assert BA.check(dict(m, fisheye={}))["fisheye"] is None and BA.check(dict(m, fisheye=False))["fisheye"] is None


class _NoBlender:
    """Stands in for bpy: any use fails the test (the file must be checked before Blender is touched)."""

    def __getattr__(self, name):
        raise AssertionError(f"bpy.{name} used")


def test_k15_apply_checks_the_file_before_it_touches_blender(tmp_path, monkeypatch):
    monkeypatch.setattr(BA, "bpy", _NoBlender())
    d = _cam_json()
    d["markers"].append({"name": "late"})                             # (this used to fail after the keys were set)
    p = tmp_path / "cam.json"
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="marker 4 has no frame number"):
        BA.apply(str(p))
    d["markers"].pop()
    p.write_text(json.dumps(d))
    cube = type("Obj", (), {"type": "MESH", "name": "Cube"})()
    with pytest.raises(ValueError, match="Cube is a MESH, not a camera"):
        BA.apply(str(p), cube, scene=object())
    with pytest.raises(AssertionError, match="bpy.context used"):     # (a good file goes on into Blender)
        BA.apply(str(p))


@pytest.mark.skipif(_blender() is None, reason="Blender is not installed")
def test_k15_bad_files_change_nothing_in_blender(tmp_path):
    """In a real Blender: each bad file raises ValueError and leaves the objects, cameras, actions, markers, fps, frame
    range and active camera as they were; the command line prints one line and saves nothing."""
    d = _cam_json("top-spin")                                         # (a fisheye move: Cycles reads its entry)
    d["markers"] = d["markers"] or [{"frame": 12, "name": "cut 1"}]
    bad = {"key_without_frame": lambda x: x["keys"][-1].pop("frame"),
           "marker_without_frame": lambda x: x["markers"].append({"name": "late"}),
           "fisheye_true": lambda x: x.update(fisheye=True),
           "frame_end_text": lambda x: x.update(frame_end="end"),
           "camera_number": lambda x: x.update(camera=7)}
    files = {}
    for name, change in bad.items():
        x = json.loads(json.dumps(d))
        change(x)
        files[name] = str(tmp_path / f"{name}.json")
        with open(files[name], "w") as fh:
            json.dump(x, fh)
    files["a_list"] = str(tmp_path / "a_list.json")
    with open(files["a_list"], "w") as fh:
        fh.write("[1, 2]")
    good = tmp_path / "good.json"
    good.write_text(json.dumps(d))
    script = tmp_path / "bad.py"
    script.write_text(r'''
import bpy, json, sys, importlib.util
mod, files, good, out = sys.argv[sys.argv.index('--') + 1:]
sys.dont_write_bytecode = True     # (Blender's Python ignores PYTHONDONTWRITEBYTECODE: no __pycache__ in the project)
spec = importlib.util.spec_from_file_location('blender_apply', mod)
ba = importlib.util.module_from_spec(spec); spec.loader.exec_module(ba)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
def state():
    return [sorted(o.name for o in bpy.data.objects), len(bpy.data.cameras), len(bpy.data.actions),
            sorted((m.name, m.frame) for m in sc.timeline_markers), sc.render.fps, sc.render.fps_base,
            sc.frame_start, sc.frame_end, sc.camera.name if sc.camera else None, sc.render.use_motion_blur,
            [(o.name, list(o.location), o.rotation_mode, o.animation_data is not None) for o in bpy.data.objects]]
res = {}
for name, path in json.loads(files).items():
    before = state()
    try:
        ba.apply(path, None)
        err = None
    except Exception as e:
        err = [type(e).__name__, str(e)]
    res[name] = dict(err=err, same=state() == before)
r = ba.apply(good, None)
shot = bpy.data.objects['Shot']
res['good'] = dict(r=r, pano=shot.data.type, keyed=shot.animation_data is not None)
json.dump(res, open(out, 'w'))
''')
    out = tmp_path / "res.json"
    env = dict(os.environ, BLENDER_USER_RESOURCES=str(tmp_path / "bl_user"))
    run = lambda *a: subprocess.run([_blender(), "-b", "--factory-startup", "--python-exit-code", "1"] + list(a),
                                    capture_output=True, text=True, timeout=180, env=env)
    p = run("--python", str(script), "--", os.path.join(PKG, "blender_apply.py"), json.dumps(files), str(good),
            str(out))
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    r = json.load(open(out))
    for name in files:
        assert r[name]["err"] and r[name]["err"][0] == "ValueError" and "camexport" in r[name]["err"][1], r[name]
        assert r[name]["same"], name                                  # nothing made, keyed or set
    assert r["good"]["r"]["camera"] == "Shot" and r["good"]["keyed"] and r["good"]["pano"] == "PANO"
    blend = tmp_path / "out.blend"
    p = run("--python", os.path.join(PKG, "blender_apply.py"), "--", files["marker_without_frame"], "--camera",
            "Shot2", "--out", str(blend))
    text = p.stdout + p.stderr
    assert p.returncode != 0 and "blender_apply: " in text and "has no frame number" in text
    assert "Traceback" not in text and not blend.exists()


def test_camexport_default_name_never_leaves_the_data_folder(c3d, tmp_path):
    """A camera named '../../../../ESCAPED_CAM' made camexport write <data>/out/scene_../../../../ESCAPED_CAM.cam.json,
    a file above the data folder (and a stray 'scene_..' folder in out/). The default name is made of slugs now, like
    export's, and a typed camera name is cleaned like an imported one."""
    data = os.environ["CHIMERA3D_DATA"]
    out = os.path.join(data, "out")
    r = _ok(c3d('camera "../../../../ESCAPED_CAM"; camexport'))
    assert r[0]["data"]["camera"] == "ESCAPED_CAM" and "a name keeps letters, digits" in r[0]["message"]
    assert r[1]["files"] == [os.path.join(out, "scene_escaped_cam.cam.json")] and os.listdir(out) == [
        "scene_escaped_cam.cam.json"]
    from chimera3d.scene import Camera                                # a raw name from a .c3d made elsewhere
    sc = c3d.load()
    sc.active_camera = sc.add(Obj("../../x;y", "camera", Camera())).name
    sc.save(c3d.scene_path)
    r = _ok(c3d("camexport"))[0]
    assert r["files"] == [os.path.join(out, "scene_x_y.cam.json")] and "1 key, " in r["message"]
    walk = list(os.walk(tmp_path))
    written = [os.path.join(d, f) for d, _s, fs in walk for f in fs if f.endswith(".cam.json")]
    assert sorted(written) == sorted(os.path.join(out, f) for f in os.listdir(out))   # nothing anywhere else
    assert not [d for d, _s, _f in walk if ".." in os.path.basename(d)]               # no stray 'scene_..' folder


def test_typed_camera_names_are_cleaned_like_imported_names(c3d):
    """camera <name> and cammove --camera kept '/', '..' and ';' in names; and 'camera "my cam"' twice made my_cam and
    then my_cam2 (with a note about Mixxer's names). The cleaned name finds the camera again."""
    import re
    scene_with_box().save(c3d.scene_path)
    r = _ok(c3d('camera "my cam"; camera "my cam" --lens 50'))
    assert [x["data"]["camera"] for x in r] == ["my_cam", "my_cam"] and not r[1]["data"]["created"]
    assert "Mixxer" not in r[0]["message"] + r[1]["message"]
    r = _ok(c3d('camera "a;b"'))[0]
    assert r["data"]["camera"] == "a_b" and "a name keeps letters" in r["message"]
    r = _ok(c3d("camera CAM_hero; camera CAM_hero --lens 20"))
    assert [x["data"]["camera"] for x in r] == ["C3D_CAM_hero"] * 2 and "Mixxer owns names" in r[0]["message"]
    r = _ok(c3d('cammove idle --bars 1 --camera "x/y"'))[0]
    assert r["data"]["camera"] == "x_y"
    _ok(c3d('cammove idle --bars 1 --camera "my cam"; camexport --camera "my cam"; camclear "my cam"'))
    cams = [o for o in c3d.load().objects.values() if o.kind == "camera"]
    assert [o.name for o in cams] == ["my_cam", "a_b", "C3D_CAM_hero", "x_y"]
    assert all(re.fullmatch(r"[A-Za-z0-9_.\-]+", o.name) for o in cams) and cams[0].data.anim is None


def test_every_move_can_be_listed(c3d):
    """20 of the 52 Mixxer moves ported (Mixxer's default favourites M240-37, M120-19 and M120-18 among them) were in
    no list at all: 'more' lists the moves left out of the main list, 'every' all of them, a family all of its own
    (the main list's first), and a list that leaves moves out says how to see them."""
    main = [p for p in P.PRESETS if p.listed]
    rest = [p for p in P.PRESETS if not p.listed]
    assert P.list_presets()[0] == P.list_presets("all")[0] == main and 36 <= len(main) <= 44
    assert P.list_presets("more")[0] == rest and P.list_presets("every")[0] == main + rest
    for word in ("hidden", "others", "rest", "all more"):
        assert P.list_presets(word)[0] == rest, word
    for word in ("everything", "full", "every all"):
        assert P.list_presets(word)[0] == main + rest, word
    fe = P.list_presets("fisheye")[0]
    assert [p.key for p in fe] == [p.key for p in main + rest if p.family == "fisheye"] and len(fe) > 4
    cuts, title = P.list_presets("cuts")                              # the family, not the alias of half-bar-cuts
    assert title == "cuts" and {"halo-cuts", "tubes-cuts"} <= {p.key for p in cuts}
    fast_more = [p for p in rest if p.motion == "fast"]
    assert P.list_presets("fast more")[0] == P.list_presets("more fast")[0] == fast_more
    assert P.list_presets("fast", every=True)[0] == [p for p in main + rest if p.motion == "fast"]
    assert P.list_presets("every 128 bpm")[0] == [p for p in main + rest if p.bpm[0] <= 128 <= p.bpm[1]]
    assert P.list_presets("more", every=True)[0] == rest and P.list_presets("slingshot")[0] == [P.BY_KEY["slingshot"]]
    favourites = {"M240-37", "M120-19", "M120-18", "M240-3", "M240-4", "M60-3", "M60-2"}     # Mixxer's FAV_DEFAULT
    assert favourites <= {p.code for p in P.list_presets("every")[0]}
    mixxer = set(BL.RECIPES) | set(BL.CAMERAS_ONLY) | set(ED.codes())
    assert len(mixxer) == 52 and {p.code for p in P.PRESETS} == mixxer | {f"K{i}" for i in range(1, 11)}
    r = _ok(c3d("campresets"))[0]
    lines = r["message"].splitlines()
    assert len(lines) <= 44 and lines[-1] == (f"{len(rest)} more not in this list: campresets more "
                                              f"(all {len(P.PRESETS)}: campresets every)")
    assert r["data"]["more"] == [p.key for p in rest]
    r = _ok(c3d("campresets every"))[0]
    assert r["data"]["presets"] == [p.key for p in main + rest] and not r["data"]["more"]
    for p, ln in zip(main + rest, r["message"].splitlines()[1:]):  # the columns never run together
        assert ln.split()[:2] == [p.key, p.code] and len(ln) <= 100, ln
    r = _ok(c3d("campresets fast"))[0]
    assert r["message"].splitlines()[-1] == f"{len(fast_more)} more not in this list: campresets fast more"
    assert _ok(c3d("campresets fast more"))[0]["data"]["presets"] == [p.key for p in fast_more]
    r = _ok(c3d("campresets 128 bpm"))[0]
    assert r["message"].splitlines()[-1].endswith("campresets 128 bpm more")
    r = _ok(c3d("campresets fisheye"))[0]
    assert "not in this list" not in r["message"] and "fisheye-slingshot" in r["message"]
    ok, res = c3d("cammove more")
    assert not ok and "campresets more" in res[-1]["message"]


def test_crane_down_and_reveal_low_are_mixxers_kinetic_moves(c3d):
    """'cammove crane-down' said "did you mean crane-up, crane-snaps?", the opposite move: Mixxer's kinetic crane_down
    (crane_up the other way, on its Glide timing) and reveal_low (off the floor up to a 3/4 view) were not ported."""
    subj = BL.Subject((2.0, 1.0, 1.5), scale=1.0)
    t = np.linspace(0.0, 8.0, 193)
    up = P.basic_move("crane-up", t, 8.0, subj, t / 0.5, 2.0)
    dn = P.basic_move("crane-down", t, 8.0, subj, t / 0.5, 2.0)
    z = dn[0][:, 2]
    assert np.all(np.diff(z) < 0) and z[0] == pytest.approx(up[0][-1, 2]) and z[-1] == pytest.approx(up[0][0, 2])
    az = lambda pos: np.degrees(np.arctan2(pos[:, 1], pos[:, 0]))
    assert np.allclose(az(dn[0]), az(up[0])) and np.allclose(dn[1], up[1]) and np.allclose(dn[3], up[3])
    v = -np.diff(z)
    assert v[0] > 1.5 * v.mean() and v[-1] < 0.3 * v.mean()           # leaves briskly and settles (Glide)
    lo = P.basic_move("reveal-low", t, 8.0, subj, t / 0.5, 2.0)[0]
    assert np.all(np.diff(lo[:, 2]) > 0) and lo[0, 2] == pytest.approx(0.05 * 1.5) and lo[-1, 2] > 1.0
    assert az(lo)[-1] - az(lo)[0] == pytest.approx(25.0) and az(lo)[-1] == pytest.approx(35.0)
    p, note = P.find_preset("crane down")
    assert (p.key, p.code, p.listed, note) == ("crane-down", "K9", True, "")
    assert P.find_preset("descend")[0] is p and P.find_preset("K10")[0].key == "reveal-low"
    for box in ((1.0, 5.0, -0.6, 0.6, 0.2, 1.9), (-0.2, 0.2, -0.2, 0.2, 0.0, 3.0), (-6.0, 6.0, -6.0, 6.0, 0.0, 0.3)):
        sc = scene_with_box(*box)
        for key in ("crane-down", "reveal-low"):                     # the subject stays in view
            a = P.bake(sc, key, bpm=128, bars=4, target="rock")
            b = P.SubjectBox.from_json(a.params["subject"])
            u, v_, depth = project(a, (np.asarray(b.base) + [0.0, 0.0, 0.4 * b.size[2]])[None, :])
            assert (depth > 0).all() and np.abs(u).max() <= 1.0 and np.abs(v_).max() <= 1.0, (key, box)
    scene_with_box().save(c3d.scene_path)
    r = _ok(c3d("cammove crane down --bpm 128 --bars 2"))[0]
    assert (r["data"]["preset"], r["data"]["code"]) == ("crane-down", "K9")
    a = c3d.load().objects["Camera"].data.anim
    assert a.positions[0, 2] > a.positions[-1, 2] + 2.0 and np.all(np.diff(a.positions[:, 2]) < 0)


def test_camexport_says_so_instead_of_writing_nan(tmp_path):
    """A camera at NaN (a .c3d from elsewhere) was written as 'NaN' keys, a file Blender's side now refuses: camexport
    says what to do and writes nothing (no .tmp either)."""
    from chimera3d.ops.camera import camexport_cmd
    from chimera3d.scene import Camera
    sc = scene_with_box()
    sc.add(Obj("Cam", "camera", Camera(), location=(float("nan"), 0.0, 1.0)))
    out = tmp_path / "cams" / "cam.json"
    with pytest.raises(C3DError, match="not a number.*camera Cam --at"):
        camexport_cmd(sc, file=str(out))
    assert not out.exists() and not os.path.exists(str(out) + ".tmp")


def _forward(sc, name):
    """A camera's world view direction (its -z)."""
    R = sc.world_matrix(sc.objects[name])[:3, :3]
    return -R[:, 2] / np.linalg.norm(R[:, 2])


def test_camera_reads_to_and_look_at(c3d):
    """README 10 (stage job): 'camera --to 0,-4,0.3' and '--look-at ball' were refused; read with a note."""
    scene_with_box().save(c3d.scene_path)
    r = _ok(c3d("camera --to 0,-6,1 --look-at rock"))[0]
    sc = c3d.load()
    assert np.allclose(sc.objects["Camera"].location, (0, -6, 1))
    assert "aiming at rock" in r["message"] and r["message"].endswith("(read --to as --at; read --look-at as --aim)")
    ok, res = c3d("camera --at 0,-4,1 --to 0,-5,1")                  # one place twice: still the hint
    assert not ok and "unknown option --to. did you mean --at?" in res[-1]["message"]


def test_camera_aims_at_a_point(c3d):
    scene_with_box().save(c3d.scene_path)
    r = _ok(c3d("camera --at 0,-4,0.3 --aim 0,0,0.3"))[0]
    assert r["message"] == "camera Camera added: at 0,-4,0.3, 35mm, aiming at 0,0,0.3 (4 m away)"
    sc = c3d.load()
    assert np.allclose(_forward(sc, "Camera"), (0, 1, 0), atol=1e-6)
    r = _ok(c3d("camera --aim 2,0,0.3"))[0]                          # an existing camera turns to it, in place
    sc = c3d.load()
    assert "camera Camera set: at 0,-4,0.3" in r["message"] and "aiming at 2,0,0.3" in r["message"]
    want = np.array([2.0, 4.0, 0.0]) / np.linalg.norm([2.0, 4.0, 0.0])
    assert np.allclose(_forward(sc, "Camera"), want, atol=1e-6)
    r = _ok(c3d("camera side --aim 0,0,1"))[0]                       # a new one: framed as usual, turned to it
    sc = c3d.load()
    eye = np.asarray(sc.objects["side"].location, dtype=float)
    to = (np.array([0.0, 0.0, 1.0]) - eye) / np.linalg.norm(np.array([0.0, 0.0, 1.0]) - eye)
    assert "aiming at 0,0,1" in r["message"] and np.allclose(_forward(sc, "side"), to, atol=1e-6)
    ok, res = c3d("camera --aim 1,2")                                # two numbers are no point (and no object)
    assert not ok and "no object named '1,2'" in res[-1]["message"]


def test_camera_aims_at_a_point_typed_apart(c3d):
    """Review B10: '--aim 0 0 0.3' (the point typed apart, as --at takes it) failed with "unexpected '0.3'" and a
    usage that showed only '[--aim obj]'."""
    scene_with_box().save(c3d.scene_path)
    r = _ok(c3d("camera --at 0,-4,0.3 --aim 0 0 0.3"))[0]
    assert r["message"] == "camera Camera added: at 0,-4,0.3, 35mm, aiming at 0,0,0.3 (4 m away)", r["message"]
    assert np.allclose(_forward(c3d.load(), "Camera"), (0, 1, 0), atol=1e-6)
    r = _ok(c3d("camera --aim 2 0 0.3"))[0]
    assert "aiming at 2,0,0.3" in r["message"]
    from chimera3d.registry import COMMANDS
    assert "[--aim obj|x,y,z]" in COMMANDS["camera"].usage()
    r = _ok(c3d("camera --aim obj|x,y,z"))[0]                    # (its usage label typed back: not given)
    assert "aiming at the scene" in r["message"], r["message"]
    r = _ok(c3d("camera --aim the rock"))[0]                     # (an article before the object)
    assert "aiming at rock" in r["message"]

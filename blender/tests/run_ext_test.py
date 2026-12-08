#!/usr/bin/env python3
"""End-to-end test of the Chimera Splat extension in a real, isolated, headless Blender 5.2.

    .venv/bin/python blender/tests/run_ext_test.py [--zip ZIP] [--blender PATH] [--keep] [--json FILE]
                                                   [--engine eevee|cycles]

1. builds the zips with blender/build_extension.py (unless --zip) and takes this platform's zip
2. writes inputs with Chimera3D itself: 3DGS .ply, .splat and .spz files, a point .ply and .glb (what splat-gen's
   Head ships), a camexport JSON, and damaged files (a 3DGS PLY without green and blue, an .spz whose stream runs
   on far past its splats, a cut-off .glb)
3. BLENDER_USER_RESOURCES = a new folder under <data>/scratch/blender_ext (the user's Blender is never touched)
4. blender --command extension install-file -r user_default --enable <zip>
5. blender -b --factory-startup --python-exit-code 1 --python inside_blender.py -- args.json (it enables the add-on
   itself: --factory-startup reads no preferences, not even the throwaway profile's)
   (two 384x256 renders land in <data>/scratch/blender_ext/ext_render_{splats,mesh}.png: EEVEE by default, or
   Cycles on the CPU with --engine cycles (or C3D_EXT_ENGINE=cycles), which fills no EEVEE shader cache on the
   system disk)
6. blender --command extension remove user_default.chimera_splat, then checks the add-on and its wheels are gone
Exit 0 when every check passed. Run it with the project's .venv Python: it is also the external Python that the
external-runner check uses (numpy, onnxruntime, Pillow).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BLENDER_DIR = os.path.dirname(HERE)
ROOT = os.path.dirname(BLENDER_DIR)
sys.path.insert(0, BLENDER_DIR)
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

import build_extension as B  # noqa: E402

PHOTO = os.path.join(B.SSD, "test_assets", "test_photo.png")
EXT = "chimera_splat"


def make_inputs(folder: str) -> dict:
    """Files written by Chimera3D's own writers (the formats the extension must read)."""
    import numpy as np
    from chimera3d import run
    from chimera3d.io import save_file
    from chimera3d.scene import Obj, Points, Scene, Splats

    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(7)
    n = 3000
    pos = (rng.uniform(-1, 1, (n, 3)) * [1.0, 0.5, 0.8] + [0, 0, 1]).astype(np.float32)
    scales = np.exp(rng.uniform(-4.5, -2.5, (n, 3))).astype(np.float32)
    q = rng.normal(size=(n, 4))
    q = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)
    cols = rng.uniform(0, 1, (n, 3)).astype(np.float32)
    op = rng.uniform(0.2, 0.99, n).astype(np.float32)
    sc = Scene()
    sc.add(Obj(name="gs", kind="splats", data=Splats(positions=pos, scales=scales, rotations=q, colors=cols,
                                                     opacities=op)))
    s = sc.objects["gs"].data
    files = {}
    for ext in ("ply", "splat", "spz"):
        p = os.path.join(folder, f"gs.{ext}")
        save_file(sc, p)
        files[f"splats_{ext}"] = p
    exp = os.path.join(folder, "gs_expected.npz")
    np.savez(exp, positions=s.positions, scales=s.scales, rotations=s.rotations, colors=s.colors,
             opacities=s.opacities)
    files["splats_expected"] = exp
    m = 2000
    ppos = rng.uniform(-1, 1, (m, 3)).astype(np.float32)
    srgb = rng.integers(0, 256, (m, 3)) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    pcol = np.concatenate([lin, np.ones((m, 1))], axis=1).astype(np.float32)
    ps = Scene()
    ps.add(Obj(name="pts", kind="points", data=Points(positions=ppos, colors=pcol)))
    pp = os.path.join(folder, "pts.ply")
    save_file(ps, pp)
    pexp = os.path.join(folder, "pts_expected.npz")
    np.savez(pexp, positions=ps.objects["pts"].data.positions, colors=ps.objects["pts"].data.colors)
    files.update(points_ply=pp, points_expected=pexp)
    # the points as splat-gen's Head ships them: a .glb with glTF POINTS, COLOR_0 and per-point radii (_RADIUS)
    gs = Scene()
    grad = rng.uniform(0.002, 0.02, m).astype(np.float32)
    gs.add(Obj(name="gpts", kind="points", data=Points(positions=ppos, colors=pcol, radii=grad)))
    gp = os.path.join(folder, "pts.glb")
    save_file(gs, gp)
    gexp = os.path.join(folder, "pts_glb_expected.npz")
    g = gs.objects["gpts"].data
    np.savez(gexp, positions=g.positions, colors=g.colors, radii=g.radii)
    files.update(points_glb=gp, points_glb_expected=gexp)
    # damaged files: the importers must say what is wrong, never show a traceback
    import gzip
    red = os.path.join(folder, "red_only.ply")                    # a 3DGS PLY with 'red' but no green / blue
    with open(red, "wb") as fh:
        fh.write(b"ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float x\nproperty float y\n"
                 b"property float z\nproperty float red\nproperty float opacity\nproperty float scale_0\n"
                 b"property float rot_0\nend_header\n" + np.ones((2, 7), np.float32).tobytes())
    bomb = os.path.join(folder, "bomb.spz")                       # 1 splat, then 64 MB of zeros (~64 KB on disk)
    with open(bomb, "wb") as fh:
        fh.write(gzip.compress(struct.pack("<IIIBBBB", 0x5053474E, 3, 1, 0, 12, 0, 0) + bytes(64 << 20), 9))
    cut = os.path.join(folder, "cut.glb")
    with open(gp, "rb") as fh:
        whole = fh.read()
    with open(cut, "wb") as fh:
        fh.write(whole[:len(whole) // 2])
    files.update(ply_red_only=red, spz_bomb=bomb, glb_truncated=cut)
    cam = os.path.join(folder, "cam.json")
    ok, res = run(f"add cube; camera; cammove half-bar-cuts --bpm 128 --bars 2; camexport '{cam}'",
                  scene=os.path.join(folder, "cam.c3d"))
    if not ok or not os.path.isfile(cam):
        raise SystemExit(f"could not make the camexport JSON: {res}")
    files["cam_json"] = cam
    # a 16-bit RGBA PNG (Blender loads it as a float image: linear, premultiplied) with its exact values
    import zlib
    h, w = 64, 96
    v = np.zeros((h, w, 4), np.uint16)
    v[..., 0] = np.linspace(0, 65535, w)[None].astype(np.uint16)
    v[..., 1] = np.linspace(0, 65535, h)[:, None].astype(np.uint16)
    v[..., 2] = 20000
    v[..., 3] = 65535
    v[:8, :8, 3] = 32768
    raw = b"".join(b"\x00" + v[r].astype(">u2").tobytes() for r in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    p16 = os.path.join(folder, "ramp16.png")
    with open(p16, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 6, 0, 0, 0)) +
                 chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    np.save(os.path.join(folder, "ramp16.npy"), v)
    files.update(png16=p16, png16_expected=os.path.join(folder, "ramp16.npy"))
    # EXIF (Blender ignores it, Chimera3D does not): the test photo as an upright JPEG, the same picture stored
    # on its side with orientation 6 (how phones save portrait shots), and one with a 26 mm lens (35 mm equiv.)
    from PIL import Image
    src = Image.open(PHOTO).convert("RGB")
    up = os.path.join(folder, "upright.jpg")
    src.save(up, quality=92)
    ex = Image.Exif()
    ex[0x0112] = 6
    side = os.path.join(folder, "sideways.jpg")
    src.transpose(Image.Transpose.ROTATE_90).save(side, quality=92, exif=ex.tobytes())
    ex = Image.Exif()
    ex.get_ifd(0x8769)[0xA405] = 26
    lens = os.path.join(folder, "lens26.jpg")
    src.save(lens, quality=92, exif=ex.tobytes())
    files.update(jpg_upright=up, jpg_exif6=side, jpg_lens26=lens)
    bad = os.path.join(folder, "cam_list.json")                  # JSON, but not a camexport file
    with open(bad, "w", encoding="utf-8") as fh:
        json.dump([1, 2, 3], fh)
    files["cam_list"] = bad
    return files


def remove_tree(path: str, tries: int = 4) -> list:
    """rmtree that retries (exFAT: macOS drops a file's '._' companion with it, so listings go stale) and
    returns what it could not remove."""
    errors = []
    for _ in range(tries):
        errors = []
        shutil.rmtree(path, onerror=lambda fn, p, exc: errors.append(f"{fn.__name__} {p}: {exc[1]}"))
        if not os.path.exists(path):
            return []
        time.sleep(0.5)
    return errors or [f"{path} still exists"]


def blender_cmd(blender, args, env, timeout=900):
    return subprocess.run([blender] + args, env=env, capture_output=True, text=True, timeout=timeout)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="run_ext_test.py")
    ap.add_argument("--zip", default="", help="an already built zip for this platform (default: build now)")
    ap.add_argument("--blender", default="")
    ap.add_argument("--keep", action="store_true", help="keep the temporary folder (user dir, inputs, exports)")
    ap.add_argument("--json", default="", help="write the full report here")
    ap.add_argument("--engine", default=os.environ.get("C3D_EXT_ENGINE", "eevee"), choices=["eevee", "cycles"],
                    help="render engine of the two check renders (cycles: on the CPU, no EEVEE shader cache)")
    a = ap.parse_args(argv)
    blender = B.find_blender(a.blender)
    if not blender:
        print("Blender 5.2 not found: give --blender", file=sys.stderr)
        return 2
    t0 = time.time()
    report = {"steps": {}}
    scratch = B.ensure_dir(os.path.join(B.data_dir(), "scratch", "blender_ext"))
    run_dir = tempfile.mkdtemp(prefix=f"run_{time.strftime('%H%M%S')}_", dir=scratch)
    user = os.path.join(run_dir, "user")
    os.makedirs(user)
    env = dict(os.environ, BLENDER_USER_RESOURCES=user)
    env.pop("CHIMERA3D_FAKE_DEPTH", None)
    env.pop("CHIMERA3D_MODELS", None)
    ok = False
    try:
        with B.build_lock():                       # (another run may rebuild the zip meanwhile: test a copy)
            zip_path = a.zip
            if not zip_path:
                info = B.build(blender, os.path.join(B.data_dir(), "dist", "blender"),
                               os.path.join(B.data_dir(), "wheels"))
                zip_path = B.zip_for_this_platform(info)
                report["build"] = {"zips": info["zips"], "seconds": info["seconds"]}
                print(f"build: {len(info['zips'])} zips in {info['seconds']} s; testing {os.path.basename(zip_path)}")
            if not zip_path or not os.path.isfile(zip_path):
                print(f"no zip for this platform ({zip_path!r})", file=sys.stderr)
                return 2
            copy = os.path.join(run_dir, os.path.basename(zip_path))
            shutil.copyfile(zip_path, copy)
            zip_path = copy
        files = make_inputs(os.path.join(run_dir, "inputs"))
        p = blender_cmd(blender, ["--factory-startup", "--command", "extension", "install-file", "-r", "user_default",
                                  "--enable", zip_path], env)
        installed = p.returncode == 0 and "Installed" in (p.stdout + p.stderr)
        report["steps"]["install"] = installed
        print(f"install: {'ok' if installed else 'FAILED'}")
        if not installed:
            print(p.stdout[-3000:] + p.stderr[-3000:])
            return 1
        args = dict(files, photo=PHOTO, out_dir=scratch, work_dir=run_dir, external_python=sys.executable,
                    result=os.path.join(run_dir, "inside_result.json"), engine=a.engine.upper())
        ap_json = os.path.join(run_dir, "args.json")
        with open(ap_json, "w", encoding="utf-8") as fh:
            json.dump(args, fh)
        p = blender_cmd(blender, ["-b", "--factory-startup", "--python-exit-code", "1", "--python",
                                  os.path.join(HERE, "inside_blender.py"), "--", ap_json], env)
        res = {}
        if os.path.isfile(args["result"]):
            with open(args["result"], "r", encoding="utf-8") as fh:
                res = json.load(fh)
        report["inside"] = res
        report["steps"]["inside_blender"] = p.returncode == 0 and bool(res.get("ok"))
        n = len(res.get("checks", {}))
        print(f"inside Blender: {n - len(res.get('failed', []))}/{n} checks passed (exit {p.returncode})")
        for name in res.get("failed", []):
            print(f"  FAILED {name}: {res.get('checks', {}).get(name, {}).get('detail', '')}")
        if p.returncode != 0 and not res.get("failed"):
            print(p.stdout[-4000:] + p.stderr[-4000:])
        for k in ("photo_to_3d_seconds", "mesh_verts", "points", "splats", "render_engine", "render_splats_mae",
                  "render_mesh_mae", "glb_bytes", "glb_draco_bytes", "external_uv_err", "external_radius_rel_err_median",
                  "external_radius_share_off", "points_export_vs_thin_err", "import_points_glb_color_err"):
            if k in res.get("numbers", {}):
                print(f"  {k}: {res['numbers'][k]}")
        for k, v in res.get("renders", {}).items():
            print(f"  render {k}: {v}")
        p = blender_cmd(blender, ["--factory-startup", "--command", "extension", "remove", f"user_default.{EXT}"], env)
        ext_dir = os.path.join(user, "extensions", "user_default", EXT)
        site = os.path.join(user, "extensions", ".local")
        left = []
        for dp, dn, fn in os.walk(site):
            left += [d for d in dn if d.startswith("onnxruntime")]
        removed = p.returncode == 0 and not os.path.exists(ext_dir) and not left
        report["steps"]["remove"] = removed
        print(f"remove: {'ok' if removed else 'FAILED'}" + ("" if removed else f" ({p.stdout[-500:]} {left})"))
        ok = all(report["steps"].values())
        return 0 if ok else 1
    finally:
        report["ok"] = ok
        report["seconds"] = round(time.time() - t0, 1)
        if a.json:
            with open(a.json, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=1, default=str)
        if not a.keep:
            left = remove_tree(run_dir)
            if left:
                print(f"warning: could not remove {run_dir}: {left[:3]}")
        B.tidy_sidecars(scratch)
        print(f"{'PASS' if ok else 'FAIL'} in {report['seconds']} s")


if __name__ == "__main__":
    sys.exit(main())

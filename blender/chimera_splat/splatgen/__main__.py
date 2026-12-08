"""Standalone command line (no Chimera3D needed; Pillow reads the photo).

    python -m splatgen photo.jpg --out DIR [--as mesh|points|splats|all] [--model auto|da3|da2|moge]
                       [--detail draft|normal|high] [--size 2] [--depth 1|0.5|2|real] [--keep-background]
                       [--name NAME] [--frame opencv|z-up] [--models DIR] [--ep cpu|coreml]
    python -m splatgen models [--models DIR]                      list depth models
    python -m splatgen fetch [da3|da2|moge|all] [--models DIR]     download (the only command that does)

Run it from plugins/splatgen (or put that folder on PYTHONPATH). Files written to DIR (default: beside
the photo): <name>__mesh.ply, <name>__points.ply, <name>__splat.ply (3DGS), <name>__splat.spz,
<name>__photo.png (background alpha 0), <name>__depth.png (coloured depth) and <name>__c3d.json.
Mesh and points PLY are Z-up (Blender's PLY import reads them as is). The 3DGS PLY is in the usual 3DGS
camera frame (OpenCV: what SuperSplat and Blender 5.3 expect) unless --frame z-up; SPZ is in its RUB frame.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

from . import build, depth, formats, models
from .models import SplatgenError


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_.-")[:48] or "photo"


def _mb(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 100_000 else f"{n / 1e3:.0f} KB"


def _progress(done: int, total: int, label: str) -> None:
    sys.stderr.write(f"\r  {label}: {done / 1e6:6.1f}/{total / 1e6:.1f} MB")
    if done >= total:
        sys.stderr.write("\n")
    sys.stderr.flush()


def cmd_models(a) -> int:
    folder = models.resolve_dir(a.models)
    print(f"depth models in {folder}:")
    for r in models.list_models(folder):
        state = "installed" if r["installed"] else "missing"
        print(f"  {r['short']:<5}{r['key']:<11}{r['role']:<9}{state:<10}{r['bytes'] / 1e6:4.0f} MB  "
              f"{r['licence']:<11}{r['predicts']}")
    if not models.first_installed(folder):
        print("none installed. get the default once: python -m splatgen fetch da3")
    return 0


def cmd_fetch(a) -> int:
    folder = models.resolve_dir(a.models)
    keys = list(models.ORDER) if (a.name or "").lower() == "all" else [models.resolve_key(a.name or "da3")]
    for k in keys:
        r = models.fetch(k, folder, progress=_progress)
        if r["downloaded"]:
            print(f"fetched {k}: {r['downloaded']} file(s), {_mb(r['bytes'])} in {r['seconds']:.1f}s, sha256 ok "
                  f"-> {r['dir']}")
        else:
            print(f"{k} already installed (sha256 ok) in {r['dir']}")
    return 0


def cmd_photo(a) -> int:
    from . import image_io  # noqa: PLC0415 - Pillow only here
    t0 = time.time()
    img, info = image_io.load_image(a.image, max_side=2048)
    gen = build.generate(img, a.outputs, model=a.model, detail=a.detail, size=a.size, depth=a.depth,
                         keep_background=a.keep_background, models_dir=a.models, provider=a.ep,
                         fov_x=info.get("fov_x"))
    name = _slug(a.name or os.path.splitext(os.path.basename(info["path"]))[0])
    out = os.path.abspath(a.out or os.path.dirname(info["path"]))
    models.ensure_dir(out)
    files = {}

    def put(kind, fname, writer):
        p = os.path.join(out, fname)
        writer(p)
        files[kind] = p

    m, p, s = gen.mesh, gen.points, gen.splats
    if m is not None and len(m.faces):
        put("mesh", f"{name}__mesh.ply", lambda f: formats.write_mesh_ply(f, m.positions, m.faces, m.colors))
    if p is not None and p.n:
        put("points", f"{name}__points.ply", lambda f: formats.write_points_ply(f, p.positions, p.colors))
    if s is not None and s.n:
        put("splats", f"{name}__splat.ply", lambda f: formats.write_splat_ply(
            f, s.positions, s.scales, s.rotations, s.colors, s.opacities, s.normals, frame=a.frame))
        put("spz", f"{name}__splat.spz", lambda f: formats.write_spz(
            f, s.positions, s.scales, s.rotations, s.colors, s.opacities))
    put("photo", f"{name}__photo.png", lambda f: formats.write_png(f, gen.photo))
    put("depth", f"{name}__depth.png", lambda f: formats.write_png(f, depth.preview_rgb(gen.depth)))
    meta = build.sidecar(gen, name, {k: os.path.basename(v) for k, v in files.items()})
    meta["frames"] = {"mesh": "z-up", "points": "z-up", "splats": a.frame, "spz": "rub"}
    jp = os.path.join(out, f"{name}__c3d.json")
    with open(jp, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    models.tidy_sidecar(jp)
    files["json"] = jp
    parts = []
    if m is not None:
        parts.append(f"mesh {m.n:,} verts / {len(m.faces):,} tris")
    if p is not None:
        parts.append(f"{p.n:,} points")
    if s is not None:
        parts.append(f"{s.n:,} splats")
    sz = gen.size
    print(f"splatgen {name}: " + ", ".join(parts) + f"; size {sz[0]:.2f}x{sz[1]:.2f}x{sz[2]:.2f} m "
          f"({gen.depth.model}, depth {gen.seconds['depth']:.1f}s, total {time.time() - t0:.1f}s)")
    for k in ("mesh", "points", "splats", "spz", "photo", "depth", "json"):
        if k in files:
            print(f"  wrote {files[k]} ({_mb(os.path.getsize(files[k]))})")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__.strip())
        return 0
    verb = argv[0].lower()
    ap = argparse.ArgumentParser(prog="python -m splatgen")
    ap.add_argument("--models", default=None, help="folder with the weights (default: $CHIMERA3D_MODELS)")
    if verb in ("models", "list"):
        return _guard(cmd_models, ap.parse_args(argv[1:]))
    if verb in ("fetch", "download"):
        ap.add_argument("name", nargs="?", default="da3")
        return _guard(cmd_fetch, ap.parse_args(argv[1:]))
    if verb == "photo":
        argv = argv[1:]
    ap.add_argument("image")
    ap.add_argument("--out", default=None, help="output folder (default: beside the photo)")
    ap.add_argument("--as", dest="outputs", default="all", help="mesh, points, splats or all (default all)")
    ap.add_argument("--model", default="auto", help="auto, da3, da2 or moge")
    ap.add_argument("--detail", default="normal", choices=["draft", "normal", "high"])
    ap.add_argument("--size", type=float, default=2.0, help="longest side in metres (default 2)")
    ap.add_argument("--depth", default="1", help="relief: 1 auto, 0.5 flatter, 2 deeper, real = as measured")
    ap.add_argument("--keep-background", action="store_true", help="keep sky and backdrop")
    ap.add_argument("--name", default=None, help="file name stem (default: the photo's)")
    ap.add_argument("--frame", default="opencv", choices=["opencv", "z-up"], help="frame of the 3DGS PLY")
    ap.add_argument("--ep", default=None, choices=["cpu", "coreml"], help="onnxruntime provider (default cpu)")
    return _guard(cmd_photo, ap.parse_args(argv))


def _guard(fn, a) -> int:
    try:
        return fn(a)
    except SplatgenError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except OSError as e:                                     # unwritable --out, full disk, ...
        where = f" ({e.filename})" if getattr(e, "filename", None) else ""
        print(f"error: {e.strerror or e}{where}. choose a folder you can write with --out", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())

"""Chimera3D plugin 'splatgen': photo -> depth -> depth mesh / point cloud / Gaussian splats.

Commands (group 'photo'): photo, depthmap, models. The work is done by the pure core package beside this
file (plugins/splatgen/splatgen, numpy only, never imports chimera3d); this file maps it onto Chimera3D
commands, scene objects and data folders. Weights live in config.models_dir() and are only downloaded by
'models fetch'.
"""
from __future__ import annotations

import atexit
import math
import os
import re
import shutil
import sys
import time

from chimera3d.registry import Arg, C3DError, Result, command

try:                                    # (a size typed alone, 'photo cat.png 3m' -> --size 3m)
    from chimera3d.registry import length_word as _length_word
except ImportError:                     # an older registry
    _length_word = None

PLUGIN = "splatgen"
_HERE = os.path.dirname(os.path.abspath(__file__))
RESERVED = ("MX_", "MX ", "L_", "CAM_", "FX_", "AUDIO_CTRL")
MODELS = ["auto", "da3", "da2", "moge"]
DETAILS = ["draft", "normal", "high"]
MIN_COUNT = 100
MAX_COUNT = 1_000_000


class _Untyped(str):
    """A default that prints like its text but lets the command tell it was not typed (photo infers
    'points' from 'points=50000' when no kind was given)."""


AS_DEFAULT = _Untyped("mesh")

# other words small models use for the choices (registry Arg(synonyms=...)); tool schemas list only the choices.
# Two-word names match when they arrive as one value (quoted, or a tool call's argument).
AS_WORDS = {"cloud": "points", "pointcloud": "points", "point-cloud": "points", "point": "points", "dots": "points",
            "point cloud": "points", "point clouds": "points",
            "gaussians": "splats", "gaussian": "splats", "3dgs": "splats", "gs": "splats", "splat": "splats",
            "gaussian splats": "splats", "gaussian splat": "splats", "gaussian splatting": "splats",
            "surface": "mesh", "model": "mesh", "relief": "mesh", "depth mesh": "mesh",
            "everything": "all", "both": "all"}
MODEL_WORDS = {"default": "auto", "best": "auto", "v3": "da3", "dav3": "da3", "depth-anything-3": "da3",
               "v2": "da2", "dav2": "da2", "depth-anything-2": "da2", "moge2": "moge", "moge-2": "moge"}
DETAIL_WORDS = {"fast": "draft", "quick": "draft", "low": "draft", "lowest": "draft", "rough": "draft",
                "preview": "draft", "medium": "normal", "default": "normal", "fine": "high", "best": "high",
                "max": "high", "dense": "high", "ultra": "high", "hq": "high", "highest": "high", "detailed": "high"}
ACTION_WORDS = {"download": "fetch", "get": "fetch", "install": "fetch", "pull": "fetch", "ls": "list",
                "show": "list", "status": "list"}


def _arg(*a, **kw):
    """Arg(...) without options this registry does not know (synonyms and accepts came later than this plugin)."""
    fields = getattr(Arg, "__dataclass_fields__", {})
    return Arg(*a, **{k: v for k, v in kw.items() if k in fields or k not in ("synonyms", "accepts")})


def _picture(image, session):
    """The picture a name means: 'photo kitty' takes kitty.png beside it (K12: find_input completes the name
    and searches the scene's folder and the out folder) -> (path, note or None). A name that finds nothing is
    passed on as typed, so the image reader's own error ('no image at ... did you mean ...') shows."""
    try:
        from chimera3d.ops.file_ops import find_input, used_note  # noqa: PLC0415
        path = find_input(image, session, kind="picture")
    except (ImportError, C3DError):
        return image, None
    return path, used_note(image, path)


def _core():
    """Import the core package that sits in this folder (not this plugin folder, which has the same name)."""
    mod = sys.modules.get("splatgen")
    if mod is not None and getattr(mod, "__file__", None) is None:     # a namespace package: plugins/splatgen
        for k in [k for k in sys.modules if k == "splatgen" or k.startswith("splatgen.")]:
            del sys.modules[k]
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    import splatgen  # noqa: PLC0415
    splatgen.models.FETCH_HINT = "models fetch {short}"
    return splatgen


def _models_dir() -> str:
    from chimera3d import config  # noqa: PLC0415
    return config.models_dir()


def _coreml_cache_home(sg) -> None:
    """CoreML is opt-in (env CHIMERA3D_DEPTH_EP=coreml). macOS keeps CoreML's compile cache in
    ~/Library/Caches/<app>/com.apple.e5rt.e5bundlecache unless CFFIXED_USER_HOME points elsewhere; CoreFoundation
    reads it when CoreML first runs (checked: setting it in this process before the first session works). The cache
    is never reused (every new process compiles again, 13-15 s) yet each run added ~50-80 MB, so each process gets
    its own folder under the data folder's cache, removed at exit, and folders left by ended processes go at the
    next CoreML start. The system disk stays clean. An existing CFFIXED_USER_HOME is kept."""
    if sys.platform != "darwin" or os.environ.get("CFFIXED_USER_HOME"):
        return
    if (os.environ.get(sg.depth.ENV_EP) or "").strip().lower() != "coreml":
        return
    from chimera3d import config  # noqa: PLC0415
    base = os.path.join(config.cache_dir(), "coreml", "home")
    try:
        sg.models.ensure_dir(base)
        for name in os.listdir(base):
            if name.isdigit() and int(name) != os.getpid() and not _alive(int(name)):
                _remove_tree(sg, os.path.join(base, name))
        home = sg.models.ensure_dir(os.path.join(base, str(os.getpid())))
    except OSError:
        return
    os.environ["CFFIXED_USER_HOME"] = home
    atexit.register(_remove_tree, sg, home)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _remove_tree(sg, path: str) -> None:
    shutil.rmtree(path, ignore_errors=True)
    sg.models.tidy_sidecar(path)                              # exFAT: the folder's '._' companion


def _slug(path: str, name=None) -> str:
    """Object name: letters, digits, '_' and '-' only (Mixxer slugs are [a-z0-9_-]), never a reserved prefix."""
    base = name if name else os.path.splitext(os.path.basename(str(path)))[0]
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", str(base).strip()).strip("_-")[:48] or "photo"
    if s.upper().startswith(tuple(r.upper() for r in RESERVED)):
        s = "c3d_" + s
    return s


def _count(v):
    """'50000', '50k', '1.5m', '50,000' -> the count asked for, an int (photo clamps it to 100..1,000,000);
    'auto', 0, '' or None -> None."""
    if v is None or isinstance(v, bool):
        return None
    s = str(v).strip().lower().replace(",", "").replace("_", "")
    if s in ("", "auto", "default", "0"):
        return None
    mult = 1
    if s[-1:] in ("k", "m"):
        mult, s = (1000 if s[-1] == "k" else 1_000_000), s[:-1]
    try:
        n = float(s) * mult
    except ValueError:
        raise C3DError(f"points: '{v}' is not a count. use a number like 50000 (or auto)")
    if not math.isfinite(n) or n <= 0:
        return None
    return max(int(round(min(n, 1e15))), 1)


def _cap_notes(asked, made: dict, what: str, pixels: int, sg) -> list:
    """Notes for a count that was asked for and not given because of a limit: the splat cap (PLY size for
    Chimera), the Mixxer vertex limit (mesh alone), 1,000,000 points, at least 100. A photo with fewer pixels
    than a limit is what limits the count there (one point per pixel cell): no note then."""
    if asked is None:
        return []
    if asked < MIN_COUNT:
        return [f"count raised to {MIN_COUNT} (the least)"]
    notes = []
    for kind, cap, why in (("points", MAX_COUNT, ""),
                           ("splats", min(sg.build.MAX_SPLATS, MAX_COUNT), " (keeps the PLY under ~17 MB for Chimera)"),
                           ("mesh", sg.build.MIXXER_MAX_VERTS, " vertices (Mixxer's limit)")):
        if made.get(kind) and asked > cap and pixels > cap and (kind != "mesh" or what == "mesh"):
            notes.append(f"{kind} capped at {cap:,}{why}")
    return notes


def _num(v, default: float, lo: float, hi: float) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return min(max(f, lo), hi)


def _err(e) -> C3DError:
    return C3DError(str(e).rstrip("."))


@command("photo", group="photo", summary="photo -> 3D mesh, points or splats (depth AI)",
         args=[Arg("image", "path", "photo file: .jpg .png .webp (transparent pixels are dropped)"),
               _arg("as", "choice", "what to make", default=AS_DEFAULT, choices=["mesh", "points", "splats", "all"],
                    synonyms=AS_WORDS),
               _arg("model", "choice", "depth model; auto = best installed", default="auto", choices=MODELS,
                    flag=True, synonyms=MODEL_WORDS),
               _arg("detail", "choice", "draft is fast, high is dense", default="normal", choices=DETAILS, flag=True,
                    synonyms=DETAIL_WORDS),
               _arg("size", "float", "longest side in meters", default=2, flag=True, accepts=_length_word),
               Arg("depth", "str", "relief: 1 auto (no deeper than wide), 0.5 flatter, 2 deeper, real = as measured",
                   default=1, flag=True),
               Arg("points", "str", "how many points/splats (mesh: vertices), e.g. 50000; auto = by detail; "
                                    "at most 1M points, 250k splats, 65,535 verts", default="auto", flag=True),
               Arg("keep-background", "bool", "keep sky and backdrop instead of removing them", default=False, flag=True),
               Arg("name", "str", "object name (default: the file name)", default=None, flag=True)],
         example="photo cat.jpg mesh --size 2", plugin=PLUGIN)
def photo_cmd(scene, image, session=None, **kw):
    sg = _core()
    from splatgen import image_io  # noqa: PLC0415
    from chimera3d import config  # noqa: PLC0415
    from chimera3d.scene import Material, Mesh, Obj, Points, Splats  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    image, used = _picture(image, session)                 # 'photo kitty points' -> kitty.png

    what = kw.get("as") or "mesh"
    asked = _count(kw.get("points"))
    count = None if asked is None else min(max(asked, MIN_COUNT), MAX_COUNT)
    if count and isinstance(kw.get("as"), _Untyped):         # 'photo cat.jpg points=50000': they want points
        what = "points"
    detail = kw.get("detail") or "normal"
    size = _num(kw.get("size"), 2.0, 0.0, 1000.0) or 2.0
    try:
        mult, real = sg.build.relief_setting(kw.get("depth", 1))
    except sg.SplatgenError as e:
        raise _err(e)
    keep = bool(kw.get("keep-background"))
    t0 = time.time()
    _coreml_cache_home(sg)
    try:
        img, info = image_io.load_image(image, max_side=2048)
        gen = sg.generate(img, what, model=kw.get("model") or "auto", detail=detail, size=size,
                          depth="real" if real else mult, keep_background=keep, models_dir=_models_dir(),
                          fov_x=info.get("fov_x"), cache_dir=os.path.join(config.cache_dir(), "coreml"),
                          points=count, splats=count,
                          max_mesh_verts=min(count, sg.build.MIXXER_MAX_VERTS) if count else None,
                          point_radius=sg.build.POINT_RADIUS)
    except sg.NothingLeft as e:
        shown = os.path.basename(str(image))
        shown = f'"{shown}"' if any(c.isspace() for c in shown) else shown    # a tip a model can type as is
        tip = f"photo {shown} --keep-background" if not keep else "another photo"
        raise C3DError(f"{str(e).split('. try')[0]}. try: {tip}")
    except sg.SplatgenError as e:
        raise _err(e)
    base = _slug(image, kw.get("name"))
    what = str(what)
    multi = what == "all"
    made, data = [], {"model": gen.depth.model, "detail": detail}
    kept = float(gen.relief.get("k", 1.0))                    # share of the measured depth relief kept
    meta = {"source": info["path"], "model": gen.depth.model, "detail": detail, "size": size,
            "depth": "real" if real else mult, "relief_kept": round(kept, 4),
            "keep_background": keep, "camera": [round(float(v), 5) for v in gen.camera],
            "fov": [round(float(v), 3) for v in gen.fov], "camera_looks": "+Y"}
    skipped = []
    m, p, s = gen.mesh, gen.points, gen.splats
    has = {"mesh": m is not None and len(m.faces) > 0, "points": p is not None and p.n > 0,
           "splats": s is not None and s.n > 0}
    if not any(has.values()):
        raise C3DError(f"no {what} left from {os.path.basename(str(image))} (too few pixels kept). "
                       f"try: --detail high or --keep-background")
    # the cut-out photo, once per run: the mesh's texture, and meta['photo']['image'] of every object made, so
    # 'export <any of them> mixxer' writes <slug>__photo.png (Mixxer's Your Picture) beside the mesh
    key = f"{base}_photo"
    i = 2
    while key in scene.images:
        key, i = f"{base}_photo{i}", i + 1
    scene.images[key] = (_png(gen.photo, sg), "image/png")
    data["image"] = key
    if m is not None:
        if has["mesh"]:
            mat = scene.unique_material_name(f"{base}_photo")
            scene.materials[mat] = Material(name=mat, color=(1.0, 1.0, 1.0, 1.0), metallic=0.0, roughness=1.0,
                                            preset="unlit", use_vertex_colors=False, texture=key)
            o = scene.add(Obj(name=base, kind="mesh", materials=[mat],
                              data=Mesh(positions=m.positions, faces=m.faces, colors=m.colors, uvs=m.uvs),
                              meta={"photo": dict(meta, kind="mesh", image=key)}))
            made.append(f"{o.name} (mesh {m.n:,} verts, {len(m.faces):,} tris)")
            data.update(mesh=o.name, mesh_verts=m.n, mesh_tris=int(len(m.faces)))
        else:
            skipped.append("mesh (no faces left)")
    if has["points"]:
        o = scene.add(Obj(name=f"{base}_points" if multi else base, kind="points",
                          data=Points(positions=p.positions, colors=p.colors, radii=p.radii,
                                      point_size=float(np.median(p.radii))),
                          meta={"photo": dict(meta, kind="points", image=key)}))
        made.append(f"{o.name} ({p.n:,} points)")
        data.update(points=o.name, point_count=p.n)
    if has["splats"]:
        o = scene.add(Obj(name=f"{base}_splats" if multi else base, kind="splats",
                          data=Splats(positions=s.positions, scales=s.scales, rotations=s.rotations,
                                      colors=s.colors, opacities=s.opacities),
                          meta={"photo": dict(meta, kind="splats", image=key)}))
        made.append(f"{o.name} ({s.n:,} splats)")
        data.update(splats=o.name, splat_count=s.n)
    sz = gen.size
    secs = time.time() - t0
    lines = [f"photo {base}: added " + ", ".join(made),
             f"size {sz[0]:.2f}x{sz[1]:.2f}x{sz[2]:.2f}m, bottom z=0, front -Y | "
             f"{sg.models.short_name(gen.depth.model)} {gen.seconds['depth']:.1f}s, total {secs:.1f}s"]
    notes = _cap_notes(asked, has, what, int(img.shape[0]) * int(img.shape[1]), sg)
    if notes:
        data["capped"] = list(notes)
    if used:
        notes.insert(0, used)
    if gen.removed >= 0.01:
        notes.append(f"background removed {round(100 * gen.removed)}%")
    if not real and abs(mult - 1.0) < 1e-9 and kept < 0.995:  # the automatic squeeze: say so, and how to undo it
        near = float(gen.relief.get("near", kept))
        part = f", near parts {max(round(100 * near), 1)}%" if near - kept >= 0.05 else ""
        notes.append(f"depth squeezed to {max(round(100 * kept), 1)}%{part} (true depth: --depth real)")
    if skipped:
        notes.append("skipped " + ", ".join(skipped))
    if notes:
        lines.append(" | ".join(notes))
    data.update(size=[round(float(v), 4) for v in sz], camera=meta["camera"], fov=meta["fov"],
                seconds=round(secs, 2), depth_seconds=gen.seconds["depth"], removed=round(gen.removed, 4),
                relief_kept=round(kept, 4))
    return Result("\n".join(lines), data=data)


def _png(rgba, sg) -> bytes:
    """PNG bytes with Pillow when present (fast C encoder), else the core's own writer."""
    try:
        import io  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415
        buf = io.BytesIO()
        Image.fromarray(rgba, "RGBA").save(buf, format="PNG", compress_level=6)
        return buf.getvalue()
    except ImportError:
        return sg.formats.png_bytes(rgba)


@command("depthmap", group="photo", summary="save a coloured depth picture (near = bright)",
         args=[Arg("image", "path", "photo file: .jpg .png .webp"),
               Arg("out", "path", "output .png (default: the renders folder)", default=None),
               _arg("model", "choice", "depth model; auto = best installed", default="auto", choices=MODELS,
                    flag=True, synonyms=MODEL_WORDS),
               _arg("detail", "choice", "draft is fast, high is sharper", default="normal", choices=DETAILS,
                    flag=True, synonyms=DETAIL_WORDS)],
         mutates=False, needs_scene=False, example="depthmap cat.jpg cat_depth.png", plugin=PLUGIN)
def depthmap_cmd(image, out=None, model="auto", detail="normal", session=None):
    sg = _core()
    from splatgen import image_io  # noqa: PLC0415
    from chimera3d import config  # noqa: PLC0415
    image, used = _picture(image, session)                 # 'depthmap kitty' -> kitty.png
    _coreml_cache_home(sg)
    try:
        img, info = image_io.load_image(image, max_side=2048)
        res = sg.estimate(img, model=model, detail=detail, models_dir=_models_dir(), fov_x=info.get("fov_x"),
                          cache_dir=os.path.join(config.cache_dir(), "coreml"))
    except sg.SplatgenError as e:
        raise _err(e)
    if out:
        out = os.path.abspath(os.path.expanduser(str(out)))
        if os.path.isdir(out):
            out = os.path.join(out, f"{_slug(image)}_depth.png")
        elif not os.path.splitext(out)[1]:
            out += ".png"
    else:
        out = os.path.join(config.renders_dir(), f"{_slug(image)}_depth.png")
    if img.ndim == 3 and img.shape[2] == 4 and (img[..., 3] < 128).any():   # cut-outs: no depth where transparent
        import dataclasses  # noqa: PLC0415
        res = dataclasses.replace(res, valid=res.valid & (img[..., 3] >= 128))
        if not res.valid.any():
            raise C3DError(f"{os.path.basename(info['path'])} is fully transparent: nothing to show")
    rgb = sg.depth.preview_rgb(res)
    try:
        if out.lower().endswith(".png"):
            sg.formats.write_png(out, rgb)
        else:
            image_io.save_image(out, rgb)
    except (OSError, ValueError) as e:
        raise C3DError(f"could not write {out}: {getattr(e, 'strerror', None) or e}. give a .png path you can write")
    v = res.depth[res.valid]
    import numpy as np  # noqa: PLC0415
    near, far = (float(x) for x in np.percentile(v, [2, 98]))
    h, w = res.depth.shape
    return Result(f"depthmap {os.path.basename(info['path'])}: {w}x{h}, far/near {far / max(near, 1e-9):.1f}x "
                  f"({sg.models.short_name(res.model)} {res.seconds:.1f}s)" + (f" ({used})" if used else ""),
                  files=[out],
                  data={"path": out, "width": w, "height": h, "near": near, "far": far, "model": res.model})


@command("models", group="photo", summary="list depth models, or fetch one (downloads it)",
         args=[_arg("action", "choice", "list or fetch", default="list", choices=["list", "fetch"],
                    synonyms=ACTION_WORDS),
               Arg("name", "str", "da3, da2, moge or all (fetch default: da3)", default=None)],
         mutates=False, needs_scene=False, example="models fetch da3", plugin=PLUGIN)
def models_cmd(action="list", name=None):
    sg = _core()
    M = sg.models
    folder = _models_dir()
    if action == "fetch":
        keys = list(M.ORDER) if str(name or "").strip().lower() in ("all", "*", "every", "everything") else \
            [M.resolve_key(name or "da3")] if _ok_name(M, name) else None
        if keys is None:
            raise C3DError(f"unknown model '{name}'. type: models fetch da3 (or da2, moge, all)")
        lines, total = [], 0
        for k in keys:
            try:
                r = M.fetch(k, folder, progress=_progress)
            except M.SplatgenError as e:
                raise C3DError(str(e).rstrip("."))
            total += r["bytes"]
            if r["downloaded"]:
                lines.append(f"fetched {k}: {r['downloaded']} file(s), {r['bytes'] / 1e6:.1f} MB in {r['seconds']:.1f}s, "
                             f"sha256 ok -> {r['dir']}")
            else:
                lines.append(f"{k} already installed (sha256 ok) in {r['dir']}")
        return Result("\n".join(lines), data={"models": keys, "bytes": total, "dir": folder})
    if name and not _ok_name(M, name):
        raise C3DError(f"unknown model '{name}'. choose da3, da2 or moge")
    rows = M.list_models(folder)
    if name:
        k = M.resolve_key(name)
        rows = [r for r in rows if r["key"] == k]
    lines = [f"depth models in {folder}:"]
    for r in rows:
        state = "installed" if r["installed"] else "missing"
        lines.append(f"  {r['short']:<5}{r['key']:<11}{r['role']:<9}{state:<10}{r['bytes'] / 1e6:4.0f} MB  "
                     f"{r['licence']:<11}{r['predicts']}")
    first = M.first_installed(folder)
    if first:
        lines.append(f"photo uses {M.short_name(first)} by default (auto = first installed of da3, da2, moge)")
    else:
        spec = M.MODELS[M.DEFAULT]
        lines.append(f"none installed. get the default once ({spec.size / 1e6:.0f} MB): models fetch da3")
    return Result("\n".join(lines), data={"dir": folder, "models": rows})


def _ok_name(M, name) -> bool:
    try:
        M.resolve_key(name or "da3")
        return True
    except M.SplatgenError:
        return False


_LAST = [0.0]


def _progress(done: int, total: int, label: str) -> None:
    now = time.time()
    if now - _LAST[0] < 2.0 and done < total:
        return
    _LAST[0] = now
    pct = 100.0 * done / max(total, 1)
    try:
        sys.stderr.write(f"  {label}: {done / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.0f}%)\n")
        sys.stderr.flush()
    except (OSError, ValueError):
        pass

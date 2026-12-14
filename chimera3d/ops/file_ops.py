"""File commands: open, import, save, export, formats."""
from __future__ import annotations

import difflib
import os
from typing import Dict, List, Optional

import numpy as np

from ..registry import Arg, C3DError, Result, command
from ..scene import Obj, Scene
from .. import io as c3dio
from ..io import convert as cv

FRAMES = ["auto", "opencv", "zup"]
FORMAT_CHOICES = ["auto", "glb", "gltf", "obj", "ply", "stl", "splat", "spz"]
TARGET_SUFFIX = {"blender": "", "mixxer": "__mesh", "web": "__web"}
NO_WRITE = {"fbx", "usd", "usda", "usdc", "usdz", "abc", "blend", "dae", "3ds", "x3d", "wrl", "3mf", "max", "ma",
            "mb", "c4d", "lwo", "dxf"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _size(n: Optional[int]) -> str:
    """Bytes as KB / MB counted in 1024s, the way Chimera itself lists files (its attachment sizes, and
    its 32 MB file limit is 32 x 1024 x 1024 bytes)."""
    if n is None:
        return "n/a"
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.2f} MB"


def _out_dir() -> str:
    from .. import config
    return config.out_dir()


def _search_dirs(session) -> List[str]:
    dirs = [os.getcwd()]
    if session is not None:
        dirs.append(os.path.dirname(session.scene_path))
    try:
        dirs.append(_out_dir())
    except OSError:
        pass
    return list(dict.fromkeys(dirs))


MODEL_EXTS = tuple(c3dio.READ_EXTS)                    # .glb .gltf .obj .ply .stl .splat .spz .c3d
PICTURE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
KIND_EXTS = {"model": MODEL_EXTS, "picture": PICTURE_EXTS, "any": MODEL_EXTS + PICTURE_EXTS}


def _typed(file: str) -> str:
    return os.path.expanduser(str(file).strip().strip('"').strip("'"))


def find_input(file: str, session=None, kind: str = "model") -> str:
    """The file a command reads: kind 'model' (import, open) or 'picture' (photo, texture).  Near-misses
    are accepted: the scene's folder and the out folder are searched too; a name that does not exist and
    has none of the kind's extensions tries them in order (.png .jpg .jpeg .webp for pictures, .glb
    .gltf .obj .ply .stl .splat .spz .c3d for models); case differences are ignored.  used_note() says
    which file was taken when it is not the name typed."""
    exts = KIND_EXTS.get(kind, MODEL_EXTS)
    raw = _typed(file)
    if os.path.isabs(raw):
        cands = [raw]
    else:
        cands = [os.path.join(d, raw) for d in _search_dirs(session)]
    for c in cands:
        if os.path.isfile(c):
            return os.path.abspath(c)
    complete = os.path.splitext(raw)[1].lower() not in exts     # 'rock' -> rock.glb, 'cat' -> cat.png
    if complete:
        for c in cands:
            for ext in exts:
                if os.path.isfile(c + ext):
                    return os.path.abspath(c + ext)
    pool: Dict[str, str] = {}
    for c in cands:
        d = os.path.dirname(c) or "."
        try:
            for f in os.listdir(d):
                if os.path.splitext(f)[1].lower() in exts and not f.startswith("._"):
                    pool.setdefault(f, os.path.join(d, f))
        except OSError:
            continue
    want = os.path.basename(raw)
    low = {k.lower(): v for k, v in pool.items()}
    if want.lower() in low:
        return os.path.abspath(low[want.lower()])
    if complete:                                       # 'Cat' -> cat.JPG on a case-sensitive drive
        for ext in exts:
            if (want + ext).lower() in low:
                return os.path.abspath(low[(want + ext).lower()])
    # suggest by name without the extension (shared '.glb' endings made unrelated files look close)
    stems: Dict[str, List[str]] = {}
    for f in pool:
        stems.setdefault(os.path.splitext(f)[0].lower(), []).append(f)
    want_stem = os.path.splitext(want)[0].lower()
    close = [f for st in difflib.get_close_matches(want_stem, list(stems), n=3, cutoff=0.6) for f in stems[st]][:3]
    hint = f" did you mean: {', '.join(close)}?" if close else ""
    if os.path.isdir(cands[0]):
        raise C3DError(f"{file} is a folder. give a file inside it")
    where = "" if close else f" (looked in {', '.join(_search_dirs(session))})"
    raise C3DError(f"file not found: {file}.{hint} give the full path{where}")


def used_note(file: str, path: str) -> Optional[str]:
    """'used cat.jpg for cat' when find_input took another name than the one typed (an extension
    completed, another case), else None."""
    typed, got = os.path.basename(_typed(file)), os.path.basename(path)
    return None if typed == got else f"used {got} for '{typed}'"


def _describe(o: Obj) -> str:
    d = o.data
    if o.kind == "mesh":
        return f"mesh {d.n_faces:,} tris"
    if o.kind == "points":
        return f"{d.n_points:,} points"
    if o.kind == "splats":
        return f"{d.n_splats:,} splats"
    if o.kind == "camera":
        extra = f", {d.anim.n_frames} frames anim" if d.anim is not None else ""
        return f"camera {d.lens_mm:g}mm{extra}"
    if o.kind == "light":
        return f"{d.kind} light"
    return o.kind


def _dims(scene: Scene, objs: List[Obj]) -> str:
    pts = [scene.world_positions(o) for o in objs if o.kind in cv.GEOMETRY]
    pts = [p for p in pts if p is not None and len(p)]
    if not pts:
        return ""
    allp = np.concatenate(pts)
    allp = allp[np.isfinite(allp).all(axis=1)]
    if not len(allp):
        return ""
    d = allp.max(axis=0) - allp.min(axis=0)
    return f"size {d[0]:.2f}x{d[1]:.2f}x{d[2]:.2f} m"


def _summary(scene: Scene, objs: List[Obj], base: str, verb: str) -> str:
    dims = _dims(scene, objs)
    if len(objs) == 1:
        o = objs[0]
        line = f"{verb} {base} as {o.name}: {_describe(o)}"
    else:
        parts = [f"{o.name} ({_describe(o)})" for o in objs[:4]]
        more = f" +{len(objs) - 4} more" if len(objs) > 4 else ""
        line = f"{verb} {base}: {len(objs)} objects: " + ", ".join(parts) + more
    return line + (f", {dims}" if dims else "")


def _notes_line(notes: List[str]) -> Optional[str]:
    if not notes:
        return None
    return "note: " + "; ".join(notes[:4]) + (f" (+{len(notes) - 4} more)" if len(notes) > 4 else "")


def _load(file: str, session, name: Optional[str], frame: str):
    typed = _typed(file)
    if os.path.splitext(typed)[1].lower() in c3dio.PICTURE_EXTS:        # 'import cat.png': photo makes 3D
        find_input(file, session, kind="any")                         # (a missing file says so first)
        raise c3dio.picture_error(str(file).strip())
    try:
        path = find_input(file, session, kind="model")
    except C3DError:
        try:                                                          # 'import kitty' with kitty.png beside
            pic = find_input(file, session, kind="picture")
        except C3DError:
            pic = None
        if pic is not None and os.path.splitext(pic)[1].lower() in c3dio.PICTURE_EXTS:
            shown = os.path.basename(pic) if os.path.dirname(pic) == os.getcwd() else pic
            raise c3dio.picture_error(shown) from None
        raise
    sc = c3dio.load_file(path, name=name, frame=frame)
    used = used_note(file, path)
    if used:
        c3dio.add_note(sc, used)
    return path, sc


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------

@command("open", group="file", summary="open a file as a new scene (.glb .obj .ply ...)",
         args=[Arg("file", "path", "file to open: .glb .gltf .obj .ply .stl .splat .spz .c3d"),
               Arg("frame", "choice", "axes of 3DGS .ply/.splat files", default="auto", choices=FRAMES, flag=True)],
         example="open rock.glb", aliases=["load"])
def open_cmd(scene: Scene, file: str, frame: str = "auto", session=None):
    path, sc = _load(file, session, None, frame)
    notes = c3dio.pop_notes(sc)
    if not sc.objects and not path.lower().endswith(".c3d"):
        why = f" ({'; '.join(notes[:2])})" if notes else ""
        raise C3DError(f"{os.path.basename(path)} has nothing Chimera3D can load{why}. the scene was not changed")
    if session is not None:
        session.replace_scene(sc)
    else:                                   # direct Python use: replace in place
        scene.objects, scene.materials, scene.images = sc.objects, sc.materials, sc.images
        scene.fps, scene.frame_start, scene.frame_end = sc.fps, sc.frame_start, sc.frame_end
        scene.active_camera, scene.meta, scene.world = sc.active_camera, sc.meta, sc.world
    objs = list(sc.objects.values())
    base = os.path.basename(path)
    lines = [_summary(sc, objs, base, "opened") if objs else f"opened {base}: no objects"]
    nl = _notes_line(notes)
    if nl:
        lines.append(nl)
    return Result("\n".join(lines), data={"path": path, "objects": [o.name for o in objs], "notes": notes})


@command("import", group="file", summary="add a file's objects to the scene",
         args=[Arg("file", "path", "file to add: .glb .gltf .obj .ply .stl .splat .spz .c3d"),
               Arg("name", "str", "name for the new object (several get name_part)", default=None),
               Arg("frame", "choice", "axes of 3DGS .ply/.splat files", default="auto", choices=FRAMES, flag=True)],
         example="import rock.glb rock", aliases=["append"])
def import_cmd(scene: Scene, file: str, name: Optional[str] = None, frame: str = "auto", session=None):
    path, sc = _load(file, session, name, frame)
    notes = c3dio.pop_notes(sc)
    if not sc.objects:
        why = f" ({'; '.join(notes[:2])})" if notes else ""
        raise C3DError(f"{os.path.basename(path)} has no objects to import{why}")
    added = c3dio.merge_into(scene, sc, notes=notes)
    base = os.path.basename(path)
    lines = [_summary(scene, added, base, "imported")]
    renamed = [o.name for o in added if name and len(added) == 1 and o.name != cv.safe_name(name)]
    if renamed:
        lines.append(f"note: '{cv.safe_name(name)}' was taken, so it is called {renamed[0]}")
    nl = _notes_line(notes)
    if nl:
        lines.append(nl)
    return Result("\n".join(lines), data={"path": path, "objects": [o.name for o in added], "notes": notes})


@command("save", group="file", summary="save a copy of the scene as a .c3d file",
         args=[Arg("file", "path", "where to save; a bare name goes in the out folder", default=None)],
         mutates=False, example="save backup.c3d", aliases=["save-as"])
def save_cmd(scene: Scene, file: Optional[str] = None, session=None):
    stem = "scene"
    if session is not None:
        stem = os.path.splitext(os.path.basename(session.scene_path))[0] or "scene"
    if not file:
        path = os.path.join(_out_dir(), stem + ".c3d")
    else:
        f = os.path.expanduser(file)
        path = f if os.path.dirname(f) else os.path.join(_out_dir(), f)
        if os.path.isdir(path) or file.endswith(("/", os.sep)):          # a folder: default name inside it
            path = os.path.join(path, stem + ".c3d")
    ext = os.path.splitext(path)[1].lower()
    if ext and ext != ".c3d" and ext in [".glb", ".gltf", ".obj", ".ply", ".stl", ".splat", ".spz"]:
        res = c3dio.save_file(scene, path, fmt=ext.lstrip("."))
        return Result(f"saved as {ext.lstrip('.')} {_size(res['bytes'])} (save writes .c3d; 'export' has more "
                      f"options)", data={k: res[k] for k in ("path", "format", "bytes")}, files=res["files"])
    if ext != ".c3d":
        path = path + ".c3d"
    path = os.path.abspath(path)
    if session is not None and path == os.path.abspath(session.scene_path):
        raise C3DError("that is the working scene file itself (it saves after every command). "
                       "give another name: save copy.c3d")
    tmp = Scene(fps=scene.fps, frame_start=scene.frame_start, frame_end=scene.frame_end, world=scene.world,
                active_camera=scene.active_camera, meta={k: v for k, v in scene.meta.items() if k != "io_notes"})
    tmp.objects, tmp.materials, tmp.images = scene.objects, scene.materials, scene.images
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp.save(path)
    except OSError as e:
        raise C3DError(f"cannot write {path}: {e.strerror or e}. pick another folder")
    s = scene.stats()
    return Result(f"saved a copy: {s['objects']} objects, {_size(os.path.getsize(path))}",
                  data={"path": path, "bytes": os.path.getsize(path)}, files=[path])


@command("export", group="file", summary="write a file for Blender, Mixxer or the web",
         args=[Arg("file", "path", "file, folder or name; empty = object name, in the out folder", default=None),
               Arg("target", "choice", "who opens it", default="blender", choices=list(c3dio.TARGETS)),
               Arg("format", "choice", "file type; auto writes the smallest that fits", default="auto",
                   choices=FORMAT_CHOICES, flag=True),
               Arg("obj", "obj", "object name or all", default="all", flag=True),
               Arg("frame", "choice", "axes for 3DGS .ply/.splat (auto = opencv)", default="auto", choices=FRAMES,
                   flag=True),
               Arg("draco", "bool", "also try a Draco GLB made by Blender (slower)", default=False, flag=True)],
         mutates=False, example="export rock mixxer", aliases=["write"])
def export_cmd(scene: Scene, file: Optional[str] = None, format: str = "auto", target: str = "blender",
               obj: str = "all", frame: str = "auto", draco: bool = False, session=None):
    target = c3dio.normalize_target(target)
    fmt = c3dio.normalize_format(format)
    names: Optional[List[str]] = None if (obj or "all").lower() in ("all", "*", "everything") else [obj]
    notes: List[str] = []
    filler = None
    # near-misses in the file slot: 'export all', 'export rock' (an object), 'export for mixxer' (a filler
    # word: no file name), 'export mixxer' (a target), 'export glb' (a format)
    if file and not os.path.splitext(file)[1] and "/" not in file and os.sep not in file:
        word = file.strip().lower()
        hit = {n.lower(): n for n in scene.objects}.get(word)
        if word in ("all", "*", "everything"):
            file = None
        elif hit and names is None:
            names, file = [hit], None
        elif hit is None and word in FILLER:
            filler, file = word, None
        elif hit is None and word in c3dio.TARGETS + ("mixer",) and target == "blender":
            target, file = c3dio.normalize_target(word), None
        elif hit is None and word in c3dio.FORMATS and word != "c3d" and fmt is None:
            fmt, file = word, None
    objs = c3dio.resolve_objects(scene, names)
    if target == "mixxer" and names is None:
        # Mixxer takes one mesh: next to meshes, points and splats would only add a cloud of tiny triangles
        # (a photo scene came out 129k vertices, uint32): they stay out unless named or the scene has no mesh
        clouds = [o for o in objs if o.kind in ("points", "splats")]
        if clouds and any(o.kind == "mesh" and o.data is not None and o.data.n_faces for o in objs):
            objs = [o for o in objs if o.kind not in ("points", "splats")]
            shown = ", ".join(o.name for o in clouds[:3]) + (f" +{len(clouds) - 3} more" if len(clouds) > 3 else "")
            notes.append(f"left out {shown}: Mixxer takes one mesh; export them for blender")
    geo = [o for o in objs if o.kind in cv.GEOMETRY]
    rigged = [o.name for o in geo if isinstance(o.meta, dict) and isinstance(o.meta.get("rig"), dict)]
    if rigged:
        # (the file had a skeleton: what is written is the static mesh, which a request to keep the rig should know)
        notes.append(f"{', '.join(rigged[:3])}: a static mesh, without the skeleton and animations its file had "
                     f"(Chimera3D does not keep rigs)")
    if len(objs) == 1 or len(geo) == 1:
        stem = cv.slugify((geo or objs)[0].name)
    else:
        stem = cv.slugify(os.path.splitext(os.path.basename(session.scene_path))[0] if session else "scene")
    stem += TARGET_SUFFIX[target]
    if filler:
        notes.insert(0, f"'{filler}' is not a file name: used the default name")
    if file:
        f = os.path.expanduser(file)
        base_path = f if os.path.dirname(f) else os.path.join(_out_dir(), f)
        if os.path.isdir(base_path) or file.endswith(("/", os.sep)):      # a folder: default name inside it
            base_path = os.path.join(base_path, stem)
    else:
        base_path = os.path.join(_out_dir(), stem)
    base_path = os.path.abspath(base_path)
    ext = os.path.splitext(base_path)[1].lower().lstrip(".")
    swapped = None
    if ext in NO_WRITE:
        swapped = ext
        base_path = os.path.splitext(base_path)[0]
        ext = ""
    if target == "mixxer":
        # Mixxer loads one GLB (Your Object): another format asked for gets a note and a GLB, and a typed
        # name keeps Mixxer's naming (<name>__mesh.glb, <name>__photo.png)
        asked = fmt if fmt not in (None, "glb") else (ext if ext in c3dio.FORMATS and ext != "glb" else swapped)
        if asked:
            notes.append(f"Mixxer takes GLB: wrote .glb, not .{asked}")
        swapped = None
        if ext in c3dio.FORMATS:
            base_path = os.path.splitext(base_path)[0]
        fmt = None
        if not os.path.basename(base_path).endswith("__mesh"):
            base_path += "__mesh"
    elif fmt is None and ext in c3dio.FORMATS:
        fmt = ext
    what = objs[0].name if len(objs) == 1 else f"{len(objs)} objects"
    opts = {"frame": frame}
    if fmt is not None:
        res = c3dio.save_file(scene, base_path, objects=[o.name for o in objs], fmt=fmt, target=target, **opts)
        info = res["info"]
        side = set(c3dio.extra_files(info))            # the mixxer photo is listed on its own line
        main = [f for f in res["files"] if os.path.basename(f) not in side]
        side_bytes = int((info.get("photo") or {}).get("bytes", 0)) if side else 0
        line = f"exported {what} for {target}: {res['format']} {_size(res['total_bytes'] - side_bytes)}"
        if len(main) > 1:
            line += f" in {len(main)} files"
        if swapped:
            notes.append(f".{swapped} cannot be written; wrote .{res['format']} (Blender and Mixxer read it)")
        clouds = [o.name for o in objs if o.kind == "points"]
        if target == "blender" and res["format"] in ("glb", "gltf") and clouds:
            # (Blender imports glTF points as a vertex-only mesh, which renders nothing)
            notes.append(f"Blender draws points from a PLY only (Chimera Splat > Import Point Cloud): "
                         f"export {clouds[0]} --format ply")
        if draco and target == "web":
            notes.append("no Draco for web (Chimera's chat viewer shows plain GLB only)")
        elif draco:
            notes.append(f"Draco is tried with the automatic format only: export {stem} --draco")
        lines = [line, _details(info, target), _photo_line(info), _notes_line(notes), _size_note(main, objs, target)]
        lines = [x for x in lines if x]
        return Result("\n".join(lines), data={"path": res["path"], "format": res["format"], "bytes": res["bytes"],
                                              "candidates": [{"format": res["format"], "bytes": res["bytes"]}],
                                              "target": target, "notes": notes}, files=res["files"])
    res = c3dio.export_smallest(scene, base_path, objects=[o.name for o in objs], target=target,
                                allow_blender=bool(draco), **opts)
    groups = res["groups"]
    lines = []
    for gi, g in enumerate(groups):
        win = g["format"] + ("+draco" if g.get("variant") == "draco" else "")
        who = what if len(groups) == 1 else (", ".join(g["objects"][:3]) +
                                             (f" +{len(g['objects']) - 3}" if len(g["objects"]) > 3 else ""))
        line = f"exported {who} for {target}: {win} {_size(g['bytes'])}"
        cands = [c for c in g["candidates"] if c.get("bytes") is not None]
        more = []
        if len(cands) > 1:
            more.append("smallest of " + ", ".join(f"{c['format']} {_size(c['bytes'])}" for c in cands))
        det = _details(g["info"], target)
        if gi and det:                                 # later files: their facts on their own line
            more.append(det.strip())
        if more:
            line += " (" + "; ".join(more) + ")"
        for c in g["candidates"]:
            why = c.get("skipped")
            if why == "off" and gi == 0:
                line += "; add --draco to try a smaller Draco GLB"
            elif why in DRACO_SKIPPED:
                line += DRACO_SKIPPED[why]
        lines.append(line)
        if gi == 0 and det:
            lines.append(det)
        ph = _photo_line(g["info"])
        if ph:
            lines.append(ph)
    if swapped:
        notes.append(f".{swapped} cannot be written; wrote .{res['format']} (Blender and Mixxer read it)")
    nl = _notes_line(notes)
    side = {f for g in groups for f in c3dio.extra_files(g["info"])}      # (the Mixxer photo: not the mesh)
    big = _size_note([f for f in res["files"] if os.path.basename(f) not in side], objs, target)
    keep = 4 + max(len(groups) - 1, 0)                 # one more line for each extra file (points, splats)
    tail = [x for x in (nl, big) if x]                 # never cut off by the line limit
    lines = lines[:keep - len(tail)] + tail
    data = {"path": res["path"], "format": res["format"], "bytes": res["bytes"], "candidates": res["candidates"],
            "target": target, "files": res["files"], "notes": notes}
    return Result("\n".join(lines), data=data, files=res["files"])


FILLER = ("for", "to", "as", "the", "it", "please", "a", "my", "this")     # 'export for mixxer': no file name
DRACO_SKIPPED = {"no blender": "; Draco skipped (no Blender found)", "failed": "; Draco via Blender failed",
                 "camera animation": "; no Draco (it would lose the camera animation)",
                 "web": "; no Draco for web (Chimera's chat viewer shows plain GLB only)"}


CHIMERA_FILE_LIMIT = 30 * 1024 * 1024     # Chimera carries 32 MB a file; keep a little room
MIXXER_AIM = 8 * 1024 * 1024              # the Mixxer profile's aim (docs/research/mixxer-ingest.md 6.1)


def _size_note(paths: List[str], objs: List[Obj], target: str) -> str:
    """A note when a written file is too big for Chimera (32 MB a file) or over the Mixxer aim."""
    sizes = [(p, os.path.getsize(p)) for p in paths if os.path.isfile(p)]
    if not sizes:
        return ""
    p, n = max(sizes, key=lambda t: t[1])
    geo = [o for o in objs if o.kind in cv.GEOMETRY]
    who = geo[0].name if len(geo) == 1 else "all"
    if n > CHIMERA_FILE_LIMIT:
        return (f"note: {os.path.basename(p)} is {_size(n)}, over what Chimera carries (32 MB a file). "
                f"make it smaller: decimate {who} 0.5")
    if target == "mixxer" and n > MIXXER_AIM:
        return f"note: Mixxer works best under 8 MB ({os.path.basename(p)} is {_size(n)}): decimate {who} 0.5"
    return ""


def _photo_line(info: Dict) -> str:
    """The picture written beside a Mixxer mesh (io.build_files: <slug>__photo.png)."""
    ph = info.get("photo") if isinstance(info, dict) else None
    if not isinstance(ph, dict) or not ph.get("file"):
        return ""
    scaled = ", scaled to 2048 px" if ph.get("scaled") else ""
    return f"  + {ph['file']} {_size(ph.get('bytes'))}: the photo for Mixxer's Your Picture (Memory Scan){scaled}"


def _details(info: Dict, target: str = "") -> str:
    parts = []
    if info.get("downsampled"):
        parts.append(f"{info.get('cloud_in', 0):,} points thinned to {info.get('cloud_kept', 0):,} tiny triangles")
    elif info.get("cloud_in"):
        parts.append(f"{info['cloud_in']:,} points as tiny triangles")
    if info.get("tris"):
        s = f"{info.get('verts', 0):,} verts, {info['tris']:,} tris"
        if info.get("index_type") and info.get("meshes", 1) == 1:
            s += f", {info['index_type']} indices"
        parts.append(s)
    if info.get("points"):
        parts.append(f"{info['points']:,} points")
        if target == "blender" and info.get("kind") == "points":
            parts.append("in Blender: Chimera Splat > Import Point Cloud")
    if info.get("splats"):
        s = f"{info['splats']:,} splats"
        if info.get("frame"):
            s += f" ({'OpenCV' if info['frame'] == 'opencv' else 'Z-up'} axes)"
        parts.append(s)
    if info.get("cameras"):
        parts.append(f"{info['cameras']} camera" + ("s" if info["cameras"] > 1 else "") +
                     (f" ({info['anim_keys']} anim keys)" if info.get("anim_keys") else ""))
    if info.get("lights"):
        parts.append(f"{info['lights']} light" + ("s" if info["lights"] > 1 else ""))
    if info.get("textures"):
        parts.append(f"{info['textures']} texture" + ("s" if info["textures"] > 1 else ""))
    if info.get("dropped"):
        parts.append(f"{info['dropped']} camera/light left out (mixxer takes one mesh)")
    if info.get("note"):
        parts.append(info["note"])
    for n in info.get("notes", [])[:2]:
        parts.append(n)
    return "  " + ", ".join(parts) if parts else ""


@command("formats", group="file", summary="list file types and what each one keeps",
         mutates=False, needs_scene=False, example="formats", aliases=["filetypes"])
def formats_cmd():
    rows = [f"{f:<6} {rw:<10} {keeps}" for f, rw, keeps in c3dio.formats_info()]
    rows.append("export writes the smallest file that keeps your data: export rock mixxer (or blender, web)")
    return Result("\n".join(rows), data={"formats": [f for f, _, _ in c3dio.formats_info()]})

"""Chimera3D file input/output (the IO contract in docs/ARCHITECTURE.md).

    load_file(path, name=None, **opts) -> Scene
    save_file(scene, path, objects=None, fmt=None, **opts) -> {"path", "format", "bytes", "files", "info"}
    export_smallest(scene, out_base, objects=None, target="blender", allow_blender=False)
        -> {"path", "format", "bytes", "candidates": [{"format", "bytes"}...], "files", "groups"}

Conventions at the file boundary (scene.py has the in-memory ones):

* glTF and OBJ are Y-up: file (X, Y, Z) -> c3d (X, -Z, Y).  PLY meshes/points, STL: Z-up as-is.
* 3DGS PLY and .splat: OpenCV frame by default (x right, y down, z forward -> c3d (x, z, -y));
  ``frame='zup'`` keeps the coordinates as-is.  SPZ: RUB (= glTF) by its spec.
* Colours: glTF COLOR_0 linear; PLY uchar sRGB; OBJ ``v x y z r g b`` sRGB; splat colours sRGB.
* UVs: Blender convention (origin bottom-left); glTF's top-left v is flipped on the way in and out.
* World transforms are baked into geometry on import (objects come in with identity TRS);
  cameras and lights keep their transforms.  Exports bake world transforms the same way, except a
  mesh whose skeleton is kept (chimera3d/rig.py): .glb/.gltf write its skeleton, skins and clips
  back, its transform on the skeleton's root (auto export picks GLB for it, never Draco); other
  formats and Mixxer write it static, with a note.
* Object names: file names are sanitized (no MX_/L_/CAM_/FX_/AUDIO_CTRL prefixes) and our own older
  ``C3D_`` export prefix is stripped again on import. A glTF node's own name stays in
  ``obj.meta['name_in_file']`` where the scene's name differs ('Wheel FL' as Wheel_FL; 'asset' opened as
  crate), as does any part's name an import found taken (rock as rock2: merge_into), and written glTFs give it
  back (convert.export_names; ``rename`` drops it, a name typed on import keeps it); other nodes carry
  the object's name. The Mixxer profile's one node is ``C3D_<slug>``.
* Textures are written with their own bytes: PNG, JPEG, and WebP through EXT_texture_webp (gltf._Writer.texture);
  a scene keeps only base-colour textures (normal and occlusion maps are not read).
* Vertex colours are written only where a material shows them (use_vertex_colors=False: the texture
  or colour replaces them, and viewers would multiply them in).  Target mixxer bakes everything into
  COLOR_0 (normalized 16-bit: dark photo colours keep their levels; no texture) and writes the
  photo/texture beside the mesh as ``<slug>__photo.png``.
* Target blender writes a file per part (export_groups): meshes, cameras and lights; point clouds as
  ``<stem>__points.ply`` (with each point's radius: Chimera Splat's Import Point Cloud draws it, glTF
  POINTS render nothing in Blender); splats as ``<stem>__splats`` (SPZ or 3DGS PLY).

Notes for the user (skipped lines, unsupported extensions, size hints) are left in
``scene.meta["io_notes"]`` by load_file; the file commands print and remove them.
"""
from __future__ import annotations

import contextvars
import copy
import difflib
import os
import shlex
import struct
import tempfile
import zlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..scene import C3DError, Obj, Points, Scene, fmt_num, keep_mode
from . import convert as cv

READ_EXTS = {".glb": "gltf", ".gltf": "gltf", ".obj": "obj", ".ply": "ply", ".stl": "stl", ".splat": "splat",
             ".spz": "spz", ".c3d": "c3d"}
FORMATS = ("glb", "gltf", "obj", "ply", "stl", "splat", "spz", "c3d")
EXT = {f: "." + f for f in FORMATS}
TARGETS = ("blender", "mixxer", "web")
GEOMETRY = cv.GEOMETRY

FORMAT_INFO = [
    ("glb", "read+write", "meshes, points, cameras + animation, lights, materials, textures; Y-up"),
    ("gltf", "read+write", "same as glb as JSON (+ .bin / textures beside it); Y-up"),
    ("obj", "read+write", "meshes, uvs, normals, sRGB vertex colours, .mtl + map_Kd; Y-up"),
    ("ply", "read+write", "one mesh, points or 3DGS splats (auto); sRGB uchar colours; Z-up"),
    ("stl", "read+write", "one mesh, no colour; Z-up; duplicate corners welded"),
    ("splat", "read+write", "splats, 32 bytes each (antimatter15); OpenCV frame like 3DGS PLY"),
    ("spz", "read+write", "splats, gzip v3, smallest for splats (read v1-v3)"),
    ("c3d", "read+write", "the whole Chimera3D scene"),
]
MIME_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
PICTURE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif", ".bmp", ".tif", ".tiff", ".gif")


def picture_error(file: str) -> C3DError:
    """The error for a picture given to import/open: 'cat.png is a picture: photo cat.png points ...'."""
    q = shlex.quote(str(file))
    return C3DError(f"{file} is a picture, not a 3D file. make 3D from it: photo {q} points (or mesh, splats, "
                    f"all); or put it on a model: texture <obj> {q}")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def normalize_target(target: Optional[str]) -> str:
    t = (target or "blender").strip().lower()
    if t in TARGETS:
        return t
    close = difflib.get_close_matches(t, TARGETS, n=1, cutoff=0.4)
    if close:
        return close[0]
    if t in ("bl", "b3d", "blend"):
        return "blender"
    raise C3DError(f"unknown target '{target}'. use one of: blender, mixxer, web")


def normalize_format(fmt: Optional[str]) -> Optional[str]:
    if fmt is None:
        return None
    f = fmt.strip().lower().lstrip(".")
    if f in ("", "auto"):
        return None
    if f in FORMATS:
        return f
    alias = {"gltf2": "gltf", "gltfb": "glb", "binary": "glb", "3dgs": "ply", "gs": "ply", "splats": "splat",
             "wavefront": "obj", "c3d_scene": "c3d"}
    if f in alias:
        return alias[f]
    close = difflib.get_close_matches(f, FORMATS, n=1, cutoff=0.5)
    if close:
        return close[0]
    raise C3DError(f"unknown format '{fmt}'. use one of: auto, glb, gltf, obj, ply, stl, splat, spz")


def sniff_format(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as fh:
            head = fh.read(512)
    except OSError:
        return None
    if head[:4] == b"glTF":
        return "gltf"
    if head[:3] == b"ply":
        return "ply"
    if head[:2] == b"PK":
        return "c3d"
    if head[:2] == b"\x1f\x8b":
        return "spz"
    if head.lstrip()[:1] == b"{" and b'"asset"' in head:
        return "gltf"
    if head.lstrip()[:5].lower() == b"solid":
        return "stl"
    text = head.decode("latin-1")
    if any(ln.startswith(("v ", "o ", "mtllib", "f ")) for ln in text.splitlines()[:20]):
        return "obj"
    return None


def _reader(fmt: str) -> Callable[..., Scene]:
    if fmt == "gltf":
        from .gltf import read_gltf
        return read_gltf
    if fmt == "obj":
        from .obj import read_obj
        return read_obj
    if fmt == "ply":
        from .ply import read_ply
        return read_ply
    if fmt == "stl":
        from .stl import read_stl
        return read_stl
    if fmt == "splat":
        from .splat import read_splat
        return read_splat
    if fmt == "spz":
        from .splat import read_spz
        return read_spz
    raise C3DError(f"internal: no reader for {fmt}")


def _writer(fmt: str) -> Callable[..., Tuple[Dict[str, bytes], Dict]]:
    if fmt in ("glb", "gltf"):
        from .gltf import write_glb
        if fmt == "gltf":
            return lambda sc, objs, stem, **kw: write_glb(sc, objs, stem, as_gltf=True, **kw)
        return write_glb
    if fmt == "obj":
        from .obj import write_obj
        return write_obj
    if fmt == "ply":
        from .ply import write_ply
        return write_ply
    if fmt == "stl":
        from .stl import write_stl
        return write_stl
    if fmt == "splat":
        from .splat import write_splat
        return write_splat
    if fmt == "spz":
        from .splat import write_spz
        return write_spz
    raise C3DError(f"internal: no writer for {fmt}")


def add_note(sc: Scene, note: str) -> None:
    notes = sc.meta.setdefault("io_notes", [])
    if note not in notes:
        notes.append(note)


def pop_notes(sc: Scene) -> List[str]:
    return list(sc.meta.pop("io_notes", []) or [])


def size_hint(sc: Scene, names: Sequence[str], big: float = 100.0) -> Optional[str]:
    objs = [sc.objects[n] for n in names if n in sc.objects and sc.objects[n].kind in GEOMETRY]
    pts = [p for p in (sc.world_positions(o) for o in objs) if p is not None and len(p)]
    if not pts:
        return None
    allp = np.concatenate(pts)
    allp = allp[np.isfinite(allp).all(axis=1)]
    if not len(allp):
        return None
    ext = float(np.max(allp.max(axis=0) - allp.min(axis=0)))
    first = objs[0].name
    if ext > big:
        return f"very big ({fmt_num(ext, 1)} m): if it was in mm or cm, run 'fit {first} 2'"
    if 0 < ext < 0.01:
        return f"very small ({fmt_num(ext * 1000, 2)} mm): run 'fit {first} 2' to make it 2 m"
    return None


def _name_objects(sc: Scene, path: str, name: Optional[str]) -> None:
    """name given: one object -> that name, several -> name_<orig>.  No name: a single geometry
    object with a generic name ('mesh', 'Object', 'node0') takes the file name."""
    stem = cv.safe_name(os.path.splitext(os.path.basename(path))[0], "object")
    objs = list(sc.objects.values())
    if not objs:
        return
    if name:
        base = cv.safe_name(name, "object")
        if len(objs) == 1:
            new_names = {objs[0].name: base}
        else:
            new_names = {o.name: f"{base}_{o.name}" if not o.name.startswith(base) else o.name for o in objs}
    else:
        geo = [o for o in objs if o.kind in GEOMETRY]
        new_names = {}
        if len(geo) == 1 and (cv.is_generic_name(geo[0].name) or len(objs) == 1 and geo[0].name.lower()
                              in ("scene", "root", "model", "rootnode", "sketchfab_model")):
            new_names = {geo[0].name: stem}
    for old, new in new_names.items():
        if old == new or old not in sc.objects:
            continue
        target = new
        if target in sc.objects:
            target = sc.unique_name(new)
        sc.rename(old, target)


def _drop_same_file_names(sc: Scene) -> None:
    """obj.meta['name_in_file'] (a glTF node's own name, which the reader keeps) stays only where the scene calls the
    object something else: there the writer gives the file its name back."""
    for o in sc.objects.values():
        if isinstance(o.meta, dict) and o.meta.get("name_in_file") == o.name:
            del o.meta["name_in_file"]


def _keep_a_taken_name(o: Obj, old: str) -> None:
    """merge_into renamed o because its name was taken here (rock -> rock2): the name it had in its file stays
    meta['name_in_file'] (unless it holds one already, 'Wheel FL'), so a file written without the other rock still
    calls it rock."""
    if isinstance(o.meta, dict) and old and o.name != old:
        o.meta.setdefault("name_in_file", old)


def _wrap_read_error(path: str, e: Exception) -> C3DError:
    base = os.path.basename(path)
    msg = str(e).strip().splitlines()[0][:120] if str(e).strip() else type(e).__name__
    return C3DError(f"could not read {base} ({msg}). The file may be damaged: re-export it and retry")


# --------------------------------------------------------------------------
# load
# --------------------------------------------------------------------------

def load_file(path: str, name: Optional[str] = None, **opts) -> Scene:
    """Read any supported file into a new Scene (world transforms baked, see module docstring).
    opts: frame='auto'|'opencv'|'zup' (3DGS PLY/.splat), allow_blender=True (Draco/meshopt GLB)."""
    path = os.path.expanduser(str(path))
    if not os.path.exists(path):
        raise C3DError(f"file not found: {path}")
    if os.path.isdir(path):
        raise C3DError(f"{path} is a folder. give a file inside it")
    ext = os.path.splitext(path)[1].lower()
    fmt = READ_EXTS.get(ext)
    if fmt is None:
        fmt = sniff_format(path)
        if fmt is None:
            if ext in PICTURE_EXTS:                  # 'import cat.png': a picture becomes 3D through photo
                raise picture_error(os.path.basename(path))
            raise C3DError(f"cannot read {ext or 'files without an extension'}. readable: .glb .gltf .obj .ply "
                           f".stl .splat .spz .c3d (from Blender: File > Export > glTF 2.0 (.glb))")
    if os.path.getsize(path) == 0:
        raise C3DError(f"{os.path.basename(path)} is empty (0 bytes)")
    base = os.path.basename(path)
    if fmt == "c3d":
        try:
            sc = Scene.load(path)
        except C3DError:
            raise
        except MemoryError:
            raise C3DError(f"{base} is too big to load in memory")
        except PermissionError as e:
            raise C3DError(f"cannot open {base}: {e.strerror}. check the file's permissions")
        except Exception as e:                  # zipfile/json/numpy raise many kinds on a damaged scene
            raise C3DError(f"{base} is a damaged Chimera3D scene ({type(e).__name__}). Use a backup or re-export it")
        if name:
            _name_objects(sc, path, name)
    else:
        rd = _reader(fmt)
        try:
            with np.errstate(all="ignore"):     # garbage floats (NaN, overflow) must not print warnings
                sc = rd(path, name=None, frame=opts.get("frame", "auto"),
                        allow_blender=opts.get("allow_blender", True))
        except C3DError:
            raise
        except MemoryError:
            raise C3DError(f"{base} is too big to load in memory")
        except PermissionError as e:
            raise C3DError(f"cannot open {base}: {e.strerror}. check the file's permissions")
        except (ValueError, IndexError, KeyError, TypeError, struct.error, UnicodeDecodeError, zlib.error,
                EOFError, ArithmeticError, AttributeError, NotImplementedError, RecursionError, OSError) as e:
            raise _wrap_read_error(path, e)
        _name_objects(sc, path, name)
        _drop_same_file_names(sc)
    if fmt != "c3d":
        dropped = sum(cv.drop_nonfinite(o) for o in sc.objects.values())
        if dropped:
            add_note(sc, f"dropped {dropped:,} vertices/points with NaN or inf coordinates")
        hint = size_hint(sc, list(sc.objects), big=10.0 if fmt == "stl" else 100.0)   # STL is usually mm
        if hint:
            add_note(sc, hint)
    return sc


def _pose_from_first_frame(o: Obj, a) -> None:
    """A camera's still pose and lens = its move's first frame (what cammove leaves), after an import
    trimmed, padded or re-timed the move. Non-finite frames are left alone."""
    from ..scene import matrix3_to_euler, quat_to_matrix3
    p = np.asarray(a.positions[0], dtype=np.float64)
    q = np.asarray(a.rotations[0], dtype=np.float64)
    if not (np.isfinite(p).all() and np.isfinite(q).all() and np.linalg.norm(q) > 1e-9):
        return
    o.location = tuple(float(v) for v in p)
    o.rotation = tuple(float(v) for v in matrix3_to_euler(quat_to_matrix3(q)))
    if len(a.lens_mm) and np.isfinite(a.lens_mm[0]) and float(a.lens_mm[0]) > 0:
        o.data.lens_mm = float(a.lens_mm[0])


def _merge_rigs(dst: Scene, src: Scene) -> None:
    """src's kept skeletons (Scene.rigs) into dst, re-keyed like images (the same bytes keep one key), and src's
    objects pointed at their new keys. The same file imported twice is two characters: when a key was already in dst,
    each of src's skeleton copies (inst) gets a new one after dst's."""
    rig_map: Dict[str, str] = {}
    had = set()
    for key, val in src.rigs.items():
        k, i = key, 2
        while k in dst.rigs and dst.rigs[k] != val:
            k = f"{key}{i}"
            i += 1
        if k in dst.rigs:
            had.add(k)
        dst.rigs[k] = val
        rig_map[key] = k
    top: Dict[str, int] = {}
    for o in dst.objects.values():               # (a key that is no text: a hand-edited scene, a static mesh)
        r = o.meta.get("rig") if isinstance(o.meta, dict) else None
        if isinstance(r, dict) and isinstance(r.get("key"), str) and r["key"] in had and \
                isinstance(r.get("inst", 0), int):
            top[r["key"]] = max(top.get(r["key"], -1), int(r.get("inst", 0)))
    insts: Dict[Tuple[str, int], int] = {}
    for o in src.objects.values():
        r = o.meta.get("rig") if isinstance(o.meta, dict) else None
        if not (isinstance(r, dict) and isinstance(r.get("key"), str) and r["key"] in rig_map):
            continue
        k = rig_map[r["key"]]
        r["key"] = k
        if k in had:
            was = r.get("inst") if isinstance(r.get("inst"), int) else 0
            if (k, was) not in insts:
                top[k] = top.get(k, -1) + 1
                insts[(k, was)] = top[k]
            r["inst"] = insts[(k, was)]


def merge_into(dst: Scene, src: Scene, notes: Optional[List[str]] = None) -> List[Obj]:
    """Move src's objects, materials and images into dst (renaming on clashes). Returns the new objects.
    Camera animations are re-timed to dst's fps and first frame (same seconds, cuts kept; at the same
    fps frames keep their numbers: trimmed at the start or padded with the first pose), their params
    (frame_start, frames, cuts, hits, beat_frames) follow, the camera's still pose and lens become the
    move's new first frame (as cammove leaves them), and dst's frame range grows to cover them;
    ``notes`` (a list) collects what changed. Kept skeletons come along (_merge_rigs)."""
    _merge_rigs(dst, src)
    img_map: Dict[str, str] = {}
    for key, val in src.images.items():
        k, i = key, 2
        while k in dst.images and dst.images[k] != val:
            k = f"{key}{i}"
            i += 1
        dst.images[k] = val
        img_map[key] = k
    mat_map: Dict[str, str] = {}
    for mname, m in src.materials.items():
        m2 = copy.copy(m)
        if m2.texture is not None:
            m2.texture = img_map.get(m2.texture, m2.texture)
        if mname in dst.materials and dst.materials[mname] == m2:
            mat_map[mname] = mname
            continue
        new = dst.unique_material_name(cv.safe_name(mname, "material"))
        m2.name = new
        dst.materials[new] = m2
        mat_map[mname] = new
    obj_map: Dict[str, str] = {}
    added: List[Obj] = []
    had_camera = dst.active_camera is not None and dst.active_camera in dst.objects
    shift = int(dst.frame_start) - int(src.frame_start)
    same_fps = int(dst.fps or 24) == int(src.fps or 24)
    new_end = int(dst.frame_end)
    for o in list(src.objects.values()):
        old = o.name
        o.materials = [mat_map.get(n, n) for n in o.materials]
        a = a0 = o.data.anim if o.kind == "camera" and o.data is not None else None
        if a is not None and a.n_frames and not same_fps:
            o.data.anim = a = cv.retime_camera_anim(a, src.fps, src.frame_start, dst.fps, dst.frame_start)
            if notes is not None:
                add_to = f"camera {old}: animation re-timed from {src.fps} to {dst.fps} fps"
                if add_to not in notes:
                    notes.append(add_to)
        elif a is not None and a.n_frames and shift:
            o.data.anim = a = cv.shift_camera_anim(a, src.frame_start, dst.frame_start, fps=dst.fps or 24)
        if a is not None and a.n_frames:
            new_end = max(new_end, int(dst.frame_start) + a.n_frames - 1)
            if a is not a0 and o.parent is None:
                _pose_from_first_frame(o, a)      # (as cammove leaves it: the still pose is frame 0)
        dst.add(o)
        _keep_a_taken_name(o, old)
        obj_map[old] = o.name
        added.append(o)
    if new_end > dst.frame_end:
        dst.frame_end = new_end
        if notes is not None:
            notes.append(f"frame range now {dst.frame_start}-{new_end} to fit the camera animation")
    for o in added:
        if o.parent is not None:
            o.parent = obj_map.get(o.parent)
    if not had_camera and src.active_camera in obj_map:          # keep the file's own active camera
        dst.active_camera = obj_map[src.active_camera]
    return added


# --------------------------------------------------------------------------
# selection / preparation for writers
# --------------------------------------------------------------------------

def resolve_objects(scene: Scene, objects: Optional[Sequence[str]] = None) -> List[Obj]:
    if objects is None or (isinstance(objects, (list, tuple)) and len(objects) == 0):
        objs = [o for o in scene.objects.values() if o.visible] or list(scene.objects.values())
    else:
        if isinstance(objects, str):
            objects = [objects]
        objs = []
        for n in objects:
            for o in scene.select(n):
                if not any(o is x for x in objs):
                    objs.append(o)
    objs = [o for o in objs if o.kind in ("mesh", "points", "splats", "camera", "light")]
    if not objs:
        raise C3DError("nothing to export: the scene has no mesh, points, splats, camera or light. "
                       "add or import something first")
    return objs


def mixxer_mesh(scene: Scene, objs: List[Obj], slug: str) -> Tuple[Scene, List[Obj], Dict[str, Any]]:
    """Everything -> one triangle mesh with baked LINEAR vertex colours (Mixxer needs faces)."""
    g = cv.gather(scene, objs)
    info: Dict[str, Any] = {}
    parts = [(m, cv.bake_colors(scene, o, m, textures=True)) for o, m in g["mesh"] if m.n_faces]
    loose = [(o, m) for o, m in g["mesh"] if not m.n_faces and m.n_verts]
    clouds = [d for _, d in g["points"]] + [cv.splats_to_points(d) for _, d in g["splats"]] + \
             [Points(positions=m.positions, colors=m.colors) for _, m in loose]
    if clouds:
        pc = cv.merge_points(clouds)
        # the same builder as 'points-to-mesh' (identical mesh from the same cloud)
        tri, pinfo = cv.points_to_tri_mesh(pc.positions, pc.colors, point_size=pc.point_size)
        info.update(cloud_in=pinfo["points_in"], cloud_kept=pinfo["points"], downsampled=pinfo["downsampled"],
                    tri_edge=pinfo.get("edge"))
        if tri.n_faces:
            parts.append((tri, tri.colors))
    if g["camera"] or g["light"]:
        info["dropped"] = len(g["camera"]) + len(g["light"])
    if not parts:
        raise C3DError("nothing for mixxer: it needs a mesh, points or splats")
    # the profile always has COLOR_0: uncoloured parts get the grey c3d renders them with
    # (without it Mixxer would use its own grey)
    mesh = cv.merge_meshes(parts, always_colors=True)
    mesh.colors[:, 3] = 1.0
    tmp = Scene(fps=scene.fps, frame_start=scene.frame_start, frame_end=scene.frame_end)
    o = Obj(name=slug, kind="mesh", data=mesh)
    tmp.objects[o.name] = o
    return tmp, [o], info


PHOTO_MAX_SIDE = 2048          # Mixxer's Memory Smear samples ~480 columns; Point Scan reads <= 1024 px
# the Mixxer GLB's COLOR_0: normalized UNSIGNED_SHORT.  glTF colours are linear and Blender (so Mixxer,
# which loads through Blender's importer) keeps 8-bit sRGB: 8-bit linear left dark photos with 4 levels
# below sRGB 40 (mean error 2.4/255); 16-bit lands within 0.5/255, for about 14% more bytes
MIXXER_COLORS = "unorm16"


def mixxer_photo_key(scene: Scene, objs: List[Obj]) -> Optional[str]:
    """The picture that goes with a Mixxer mesh: the photo an object was made from
    (obj.meta['photo']['image'], a key into scene.images), else the first texture of an exported
    mesh's materials. None when there is none."""
    for o in objs:
        ph = o.meta.get("photo") if isinstance(o.meta, dict) else None
        key = ph.get("image") if isinstance(ph, dict) else None
        if isinstance(key, str) and key in scene.images:
            return key
    for o in objs:
        if o.kind != "mesh":
            continue
        for mn in o.materials:
            m = scene.materials.get(mn)
            if m is not None and m.texture and m.texture in scene.images:
                return m.texture
    return None


def png_picture(blob: bytes, mime: str, max_side: int = PHOTO_MAX_SIDE) -> Tuple[Optional[bytes], bool]:
    """An image as PNG bytes no bigger than max_side on its long side (a PNG that fits is passed
    through untouched). -> (png or None when it cannot be read, scaled?)."""
    import io as _io
    try:
        from PIL import Image
        with Image.open(_io.BytesIO(blob)) as im:
            w, h = im.size
            if mime == "image/png" and im.format == "PNG" and max(w, h) <= max_side:
                return blob, False
            scaled = max(w, h) > max_side
            if scaled and im.format == "JPEG":              # decoded at 1/2..1/8 size: less memory
                im.draft("RGB", (max(1, w * max_side // max(w, h)), max(1, h * max_side // max(w, h))))
            im.load()
            mode = "RGBA" if ("A" in im.getbands() or "transparency" in im.info) else "RGB"
            img = im if im.mode == mode else im.convert(mode)
            if scaled:
                f = max(img.size) // max_side                # a whole-factor box reduce first (fast, small)
                if f > 1:
                    img = img.reduce(f)
                k = max_side / float(max(img.size))
                lanczos = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
                if k < 1:
                    img = img.resize((max(1, int(round(img.size[0] * k))), max(1, int(round(img.size[1] * k)))),
                                     lanczos)
            buf = _io.BytesIO()
            img.save(buf, format="PNG", compress_level=6)
        return buf.getvalue(), scaled
    except Exception:
        return None, False


# A check every model-file write goes through first, before anything is written (it raises C3DError to refuse a
# path). Chimera3D Studio sets it while it runs command lines and saves, so no line writes over its open model file
# behind its Save question, and nothing writes over a glTF with a skeleton unasked. If the check has a `last_look`
# attribute, it is called with each path again right before that file is replaced (its temporary file written: a
# refusal then removes it), and a `written` attribute is called with each path once that file has been written (so
# the check knows which writes were its run's own). Context-local: other threads and plain c3d runs never see it.
WRITE_CHECK: "contextvars.ContextVar[Optional[Callable[[str], None]]]" = contextvars.ContextVar("c3d_write_check",
                                                                                               default=None)
# The bytes of the file the check is asked about, while it is asked (the Studio reads a glTF's skeleton from them, to
# ask about writing over a rigged file only when the written one would lose some of its skeleton or animations, or
# the file has what Chimera3D does not keep: shape keys, what rides its bones).
WRITING: "contextvars.ContextVar[Optional[bytes]]" = contextvars.ContextVar("c3d_writing", default=None)


def _write_files(files: Dict[str, bytes], out_dir: str) -> List[str]:
    check = WRITE_CHECK.get()
    if check is not None:
        for fn in files:
            token = WRITING.set(files[fn])
            try:
                check(os.path.join(out_dir, fn))
            finally:
                WRITING.reset(token)
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as e:
        raise C3DError(f"cannot create the folder {out_dir}: {e.strerror or e}. pick another folder")
    paths = []
    for fn, blob in files.items():
        p = os.path.join(out_dir, fn)
        tmp = None
        try:
            fd, tmp = tempfile.mkstemp(prefix=".c3d_", suffix=".tmp", dir=out_dir)
            with os.fdopen(fd, "wb") as fh:
                fh.write(blob)
                keep_mode(fh.fileno(), p)          # (a file it replaces keeps its permissions, when it is yours)
            last = getattr(check, "last_look", None)
            if last is not None:
                token = WRITING.set(blob)
                try:
                    last(p)                        # (the check looks again right before the file is replaced)
                except BaseException:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                    raise
                finally:
                    WRITING.reset(token)
            os.replace(tmp, p)
            done = getattr(check, "written", None)
            if done is not None:
                done(p)                            # (the check hears that this write has ended)
        except OSError as e:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
            raise C3DError(f"cannot write {p}: {e.strerror or e}. pick another folder")
        paths.append(p)
    return paths


def _c3d_bytes(scene: Scene, objs: List[Obj]) -> bytes:
    keep = {o.name for o in objs}
    for o in objs:                       # keep parents so transforms stay right
        p = o.parent
        while p and p in scene.objects and p not in keep:
            keep.add(p)
            p = scene.objects[p].parent
    sub = Scene(fps=scene.fps, frame_start=scene.frame_start, frame_end=scene.frame_end, world=scene.world,
                meta={k: v for k, v in scene.meta.items() if k != "io_notes"})
    sub.objects = {k: v for k, v in scene.objects.items() if k in keep}
    used = {m for o in sub.objects.values() for m in o.materials}
    sub.materials = {k: v for k, v in scene.materials.items() if k in used}
    tex = {m.texture for m in sub.materials.values() if m.texture}
    # (and a photo object's picture, which points and splats carry without a material: 'export cat mixxer'
    # after opening the file writes cat__photo.png from it)
    tex |= {o.meta["photo"]["image"] for o in sub.objects.values() if isinstance(o.meta, dict)
            and isinstance(o.meta.get("photo"), dict) and isinstance(o.meta["photo"].get("image"), str)}
    sub.images = {k: v for k, v in scene.images.items() if k in tex}
    sub.rigs = scene.rigs                      # (save writes only the skeletons the kept objects name)
    sub.active_camera = scene.active_camera if scene.active_camera in sub.objects else None
    from .. import config
    fd, tmp = tempfile.mkstemp(prefix=".c3d_pack_", suffix=".c3d", dir=config.temp_parent())   # (the data drive)
    os.close(fd)
    try:
        sub.save(tmp)
        with open(tmp, "rb") as fh:
            return fh.read()
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
        config.tidy_sidecars([tmp])


def build_files(scene: Scene, objs: List[Obj], fmt: str, stem: str, target: str = "blender",
                **opts) -> Tuple[Dict[str, bytes], Dict[str, Any]]:
    """In-memory files for one format (main file first) + info, applying the target's rules.
    Target mixxer: one mesh with the photo colours baked into COLOR_0 (no texture), plus the
    picture beside it as <slug>__photo.png (info['photo']) when the objects have one: Mixxer's
    Memory Scan takes the mesh as 'Your Object' and the picture as 'Your Picture'."""
    target = normalize_target(target)
    info: Dict[str, Any] = {"target": target}
    if fmt == "c3d":
        return {stem + ".c3d": _c3d_bytes(scene, objs)}, {"kind": "scene", "objects": len(objs)}
    if target == "mixxer":
        if fmt in ("splat", "spz"):
            raise C3DError(f"mixxer cannot load .{fmt} files (it needs a mesh). use: export --target mixxer")
        slug = cv.slugify(opts.pop("slug", None) or stem.replace("__mesh", ""))
        work, wobjs, minfo = mixxer_mesh(scene, objs, slug)
        info.update(minfo)
        kw = dict(opts)
        if fmt in ("glb", "gltf"):
            kw.update(profile="mixxer", mixxer_name=slug, normals=False)
            kw.setdefault("colors", MIXXER_COLORS)
        else:
            kw.update(normals=False)
        files, winfo = _writer(fmt)(work, wobjs, stem, **kw)
        key = mixxer_photo_key(scene, objs)
        if key is not None:
            blob, mime = scene.images[key]
            png, scaled = png_picture(blob, mime)
            if png is not None:
                fn = f"{slug}__photo.png"
                files[fn] = png
                info["photo"] = {"file": fn, "bytes": len(png), "image": key, "scaled": scaled}
            else:
                winfo.setdefault("notes", []).append(f"picture '{key}' could not be read (no {slug}__photo.png)")
    else:
        files, winfo = _writer(fmt)(scene, objs, stem, target=target, **opts)
    info.update(winfo)
    return files, info


def extra_files(info: Dict[str, Any]) -> List[str]:
    """File names build_files adds beside the main file that are not part of it (the Mixxer photo)."""
    ph = info.get("photo") if isinstance(info, dict) else None
    return [ph["file"]] if isinstance(ph, dict) and ph.get("file") else []


# --------------------------------------------------------------------------
# save / export
# --------------------------------------------------------------------------

def save_file(scene: Scene, path: str, objects: Optional[Sequence[str]] = None, fmt: Optional[str] = None,
              **opts) -> Dict[str, Any]:
    """Write objects (default: every visible object) to one file in the given format (from the
    extension when fmt is None).  opts: target='blender'|'mixxer'|'web', normals=None|bool,
    frame='opencv'|'zup' (3DGS PLY/.splat), colors='auto'|'unorm8'|'unorm16'|'float' (glTF COLOR_0; auto: 16-bit
    when 8 bits of linear light would band the colours, the mixxer profile always 16-bit), khr_splats=False."""
    path = os.path.abspath(os.path.expanduser(str(path)))
    ext = os.path.splitext(path)[1].lower()
    f = normalize_format(fmt) if fmt else normalize_format(ext.lstrip(".")) if ext else None
    if f is None:
        raise C3DError(f"which format for {os.path.basename(path)}? add an extension like .glb, .obj, .ply, .stl, "
                       f".splat, .spz or .c3d")
    if ext != EXT[f]:
        path = os.path.splitext(path)[0] + EXT[f] if ext in [EXT[x] for x in FORMATS] else path + EXT[f]
    objs = resolve_objects(scene, objects)
    stem = os.path.splitext(os.path.basename(path))[0]
    with np.errstate(all="ignore"):
        files, info = build_files(scene, objs, f, stem, **opts)
    paths = _write_files(files, os.path.dirname(path))
    main = paths[0]
    return {"path": main, "format": f, "bytes": len(next(iter(files.values()))), "files": paths, "info": info,
            "total_bytes": sum(len(b) for b in files.values())}


def plain_material(m) -> bool:
    """True when vertex colours alone reproduce the material's look (a PLY can then stand in for a GLB):
    a matte-ish colour, no texture, no metal, no glow, no transparency."""
    if m is None:
        return True
    try:
        rough = float(m.roughness)
        glow = float(m.emission_strength) * max(float(x) for x in m.emission) if len(m.emission) else 0.0
        return (not m.texture and float(m.metallic) <= 1e-3 and not glow > 0 and float(m.color[3]) >= 0.999
                and str(m.preset or "matte") in ("matte", "plastic") and rough >= 0.3)
    except (TypeError, ValueError, IndexError):
        return False


def _candidates_for(objs: List[Obj], target: str, scene: Scene) -> List[str]:
    kinds = {o.kind for o in objs}
    if target in ("mixxer", "web"):
        return ["glb"]
    if any(scene.rig_of(o) is not None for o in objs):
        return ["glb"]                        # (a kept skeleton: only glTF holds it, rig.py)
    geo = kinds & set(GEOMETRY)
    if geo == {"splats"} and not (kinds & {"camera", "light"}):
        return ["spz", "ply"]
    if geo == {"points"} and not (kinds & {"camera", "light"}):
        # Blender draws a cloud only from a PLY (Chimera Splat > Import Point Cloud: colours and radius);
        # glTF POINTS come in as a vertex-only mesh that renders nothing
        return ["ply"]
    if len(objs) == 1 and geo == {"mesh"}:
        # a PLY keeps vertex colours only: textures, metal, glow and glass need the GLB, and so do
        # several materials that share vertices (their colours would blend along the border)
        o = objs[0]
        plain = all(plain_material(scene.materials.get(m)) for m in o.materials)
        return ["glb", "ply"] if plain and not _materials_share_vertices(o) else ["glb"]
    return ["glb"]


def export_groups(objs: List[Obj], stem: str, target: str) -> List[Tuple[List[Obj], str]]:
    """The files an export writes: one for Mixxer and the web; for Blender the meshes, cameras and
    lights in one file, point clouds in '<stem>__points' (a PLY Blender can draw) and splats in
    '<stem>__splats' (SPZ or 3DGS PLY), each part keeping the plain stem when it is alone."""
    if target != "blender":
        return [(objs, stem)]
    rest = [o for o in objs if o.kind not in ("points", "splats")]
    out: List[Tuple[List[Obj], str]] = []
    for part, suffix in ((rest, ""), ([o for o in objs if o.kind == "points"], "__points"),
                         ([o for o in objs if o.kind == "splats"], "__splats")):
        if part:
            out.append((part, stem + suffix if out else stem))
    return out or [(objs, stem)]


def _materials_share_vertices(o: Obj) -> bool:
    m = o.data
    if len(o.materials) < 2 or m is None or m.face_materials is None or len(m.face_materials) != m.n_faces:
        return False
    fm = np.clip(m.face_materials.astype(np.int64), 0, len(o.materials) - 1)
    if len(np.unique(fm)) < 2:
        return False
    lo = np.full(m.n_verts, np.iinfo(np.int64).max)
    hi = np.full(m.n_verts, -1)
    per_corner = np.repeat(fm, 3)
    np.minimum.at(lo, m.faces.reshape(-1), per_corner)
    np.maximum.at(hi, m.faces.reshape(-1), per_corner)
    used = hi >= 0
    return bool((lo[used] != hi[used]).any())


def export_smallest(scene: Scene, out_base: str, objects: Optional[Sequence[str]] = None, target: str = "blender",
                    allow_blender: bool = False, timeout: float = 120.0, **opts) -> Dict[str, Any]:
    """Write the smallest file that keeps the content for the target (docs/ARCHITECTURE.md table).
    out_base: path without extension (an extension is ignored).  Returns the winner's path/format/bytes,
    every candidate measured, and (export_groups) for target blender a file per part: meshes, cameras and
    lights; '<stem>__points' (PLY); '<stem>__splats' (SPZ or PLY).  allow_blender=True also tries a Draco
    GLB made by Blender for meshes (blender, mixxer: Mixxer loads GLBs with Blender's importer, which
    decodes Draco); the web target never uses Draco (Chimera's chat viewer shows plain GLB only)."""
    target = normalize_target(target)
    objs = resolve_objects(scene, objects)
    out_base = os.path.abspath(os.path.expanduser(str(out_base)))
    root, ext = os.path.splitext(out_base)
    if ext.lower() in [EXT[x] for x in FORMATS]:
        out_base = root
    out_dir, stem = os.path.dirname(out_base), os.path.basename(out_base)
    groups = export_groups(objs, stem, target)
    results = []
    for gobjs, gstem in groups:
        if not gobjs:
            continue
        cands = []
        for fmt in _candidates_for(gobjs, target, scene):
            with np.errstate(all="ignore"):
                files, info = build_files(scene, gobjs, fmt, gstem, target=target, **opts)
            extra = set(extra_files(info))         # the mixxer photo rides along; it is not the candidate
            cands.append({"format": fmt, "variant": "",
                          "bytes": sum(len(b) for fn, b in files.items() if fn not in extra),
                          "files": files, "info": info})
        has_faces = any(o.kind == "mesh" and o.data is not None and o.data.n_faces for o in gobjs)
        if target == "web" and allow_blender:
            # (Chimera's chat viewer shows plain GLB only)
            cands.append({"format": "glb", "variant": "draco", "bytes": None, "files": {}, "info": {},
                          "skipped": "web"})
        elif (target == "blender" and has_faces) or (target == "mixxer" and allow_blender):
            from .. import config
            bp = config.blender_path()
            note = ""
            animated = any(o.kind == "camera" and o.data is not None and o.data.anim is not None
                           and o.data.anim.n_frames > 1 for o in gobjs)
            # (what would keep Draco out comes first: 'off', the --draco offer, only when Draco could be tried)
            if animated and target == "blender":
                # Blender re-samples the camera on export: our fps, cuts and lens track would be lost
                note = "camera animation"
            elif target == "blender" and any(scene.rig_of(o) is not None for o in gobjs):
                note = "rig"                          # (and a skeleton's clips: Blender re-samples them too)
            elif not allow_blender:
                note = "off"
            elif not bp:
                note = "no blender"
            else:
                glb = next(c for c in cands if c["format"] == "glb")
                extra = set(extra_files(glb["info"]))
                main_fn, blob = next((fn, b) for fn, b in glb["files"].items() if fn not in extra)
                mixxer = target == "mixxer"           # (Mixxer's mesh: colours only, it shades its own)
                want_n = not mixxer and any(o.kind == "mesh" and o.data.smooth for o in gobjs)
                want_uv = not mixxer and any(o.kind == "mesh" and o.data.uvs is not None for o in gobjs)
                from .gltf import draco_glb
                d = draco_glb(blob, bp, timeout=timeout, want_normals=want_n, want_uvs=want_uv)
                if d is not None:
                    files = {main_fn: d}
                    files.update({fn: b for fn, b in glb["files"].items() if fn in extra})   # the photo
                    cands.append({"format": "glb", "variant": "draco", "bytes": len(d), "files": files,
                                  "info": dict(glb["info"], draco=True)})
                else:
                    note = "failed"
            if note:
                cands.append({"format": "glb", "variant": "draco", "bytes": None, "files": {}, "info": {},
                              "skipped": note})
        valid = [c for c in cands if c["bytes"] is not None]
        win = min(valid, key=lambda c: c["bytes"])
        paths = _write_files(win["files"], out_dir)
        results.append({"path": paths[0], "format": win["format"], "variant": win["variant"],
                        "bytes": win["bytes"], "files": paths, "info": win["info"],
                        "candidates": [{"format": c["format"] + ("+draco" if c["variant"] == "draco" else ""),
                                        "bytes": c["bytes"], **({"skipped": c["skipped"]} if c.get("skipped") else {})}
                                       for c in cands],
                        "objects": [o.name for o in gobjs]})
    main = results[0]
    return {"path": main["path"], "format": main["format"], "bytes": main["bytes"],
            "candidates": main["candidates"], "files": [p for r in results for p in r["files"]],
            "groups": results, "target": target}


def formats_info() -> List[Tuple[str, str, str]]:
    return list(FORMAT_INFO)

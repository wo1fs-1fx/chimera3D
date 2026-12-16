"""What the Studio page needs to draw a scene: a JSON summary, and each object's geometry as one binary blob.

The blob (GET /api/geometry/<object>):

    bytes 0-3   b"C3DG"
    bytes 4-7   uint32 little-endian: n, the length of the JSON header (padded with spaces to a multiple of 4)
    8 .. 8+n    the JSON header (utf-8)
    then        the buffers, each at a multiple of 4 bytes from the start of this binary part

The header: {"name", "kind", "fingerprint", "buffers": {name: {"offset", "type" (f32|u32|u8), "size" (components),
"count" (items)}}, ...}. Buffers by kind (positions and normals in OBJECT space; the page applies the object's
matrix from the summary):

    mesh     positions f32x3, normals f32x3, colors u8x4 (sRGB, only with vertex colours), uvs f32x2 (only with a
             texture), indices u32x1 (triangles, grouped by material: "groups" [{start, count, material}],
             start/count in indices), "smooth"; a mesh with a kept skeleton (chimera3d/rig.py) also joints u16x4,
             weights f32x4, clip_times f32 and clip_values f32, and, when its bind pose is not its rest pose (fitted
             bones), bind_positions and bind_normals f32x3 (the mesh as bound, for the Rig tools), with its skeleton
             and animations in "rig" (rig_part)
    points   positions f32x3, colors u8x4 (sRGB), radii f32x1 (object units; absent: "point_size")
    splats   positions f32x3, scales f32x3 (std devs, object units), rotations f32x4 (w,x,y,z),
             colors u8x4 (sRGB + opacity)
"""
from __future__ import annotations

import json
import math
import struct
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..scene import Obj, Scene, color_to_hex, linear_to_srgb

MAGIC = b"C3DG"


def _srgb_u8(linear_rgba: np.ndarray) -> np.ndarray:
    c = np.asarray(linear_rgba, dtype=np.float32)
    rgb = np.clip(linear_to_srgb(np.nan_to_num(c[:, :3], nan=0.0)) * 255.0 + 0.5, 0, 255)
    if c.shape[1] > 3:
        a = np.clip(np.nan_to_num(c[:, 3:4], nan=1.0) * 255.0 + 0.5, 0, 255)
    else:
        a = np.full((len(c), 1), 255.0, dtype=np.float32)
    return np.concatenate([rgb, a], axis=1).astype(np.uint8)


def _finite(a: np.ndarray, fill: float = 0.0) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    if not np.isfinite(a).all():
        a = np.nan_to_num(a, nan=fill, posinf=fill, neginf=fill)
    return a


def _pack(header: Dict[str, Any], buffers: List[Tuple[str, np.ndarray, str, int]]) -> bytes:
    parts, offset, table = [], 0, {}
    for name, arr, typ, size in buffers:
        dt = {"f32": "<f4", "u32": "<u4", "u16": "<u2", "u8": "u1"}[typ]
        raw = np.ascontiguousarray(arr, dtype=dt).tobytes()
        count = len(raw) // (np.dtype(dt).itemsize * size) if size else 0
        table[name] = {"offset": offset, "type": typ, "size": size, "count": count}
        pad = (-len(raw)) % 4
        parts.append(raw + b"\0" * pad)
        offset += len(raw) + pad
    header = dict(header, buffers=table, bytes=offset)
    js = json.dumps(header, separators=(",", ":")).encode("utf-8")
    js += b" " * ((-len(js)) % 4)
    return MAGIC + struct.pack("<I", len(js)) + js + b"".join(parts)


POINT_LIMIT = 4_000_000          # points and splats past these are thinned for the view (never in the scene)
SPLAT_LIMIT = 1_000_000


def _thin(n: int, limit: Optional[int]) -> Optional[np.ndarray]:
    """Evenly spread indices when n is over the limit (the same every time, so the view does not flicker)."""
    if not limit or n <= limit:
        return None
    return np.linspace(0, n - 1, int(limit)).round().astype(np.int64)


def encode(scene: Scene, obj: Obj, fingerprint: str = "", limit: Optional[int] = None) -> bytes:
    """One object's geometry blob (see the module docstring). Points and splats over `limit` (default POINT_LIMIT /
    SPLAT_LIMIT) are thinned evenly for drawing; the header then says "shown" and "total"."""
    head: Dict[str, Any] = {"name": obj.name, "kind": obj.kind, "fingerprint": fingerprint}
    d = obj.data
    if obj.kind == "mesh" and d is not None:
        pos = _finite(d.positions)
        faces = np.asarray(d.faces, dtype=np.int64).reshape(-1, 3)
        n = len(pos)
        if len(faces) and (faces.min() < 0 or faces.max() >= n):
            faces = faces[(faces >= 0).all(axis=1) & (faces < n).all(axis=1)]
        try:
            nrm = d.normals if d.normals is not None and len(d.normals) == n else d.vertex_normals()
        except Exception:  # noqa: BLE001 - degenerate meshes: the page shades them flat
            nrm = np.zeros_like(pos)
        nrm = _finite(nrm)
        bufs = [("positions", pos, "f32", 3), ("normals", nrm, "f32", 3)]
        cols = d.colors if d.colors is not None and len(d.colors) == n else None
        if cols is not None:
            bufs.append(("colors", _srgb_u8(cols), "u8", 4))
        textured = any(scene.materials.get(m) is not None and scene.materials[m].texture for m in obj.materials)
        if textured and d.uvs is not None and len(d.uvs) == n:
            bufs.append(("uvs", _finite(d.uvs), "f32", 2))
        groups = []
        fm = d.face_materials if d.face_materials is not None and len(d.face_materials) == len(d.faces) else None
        if fm is not None and len(faces) == len(fm) and len(set(np.unique(fm).tolist())) > 1:
            order = np.argsort(fm, kind="stable")
            faces, fm = faces[order], np.asarray(fm)[order]
            starts = np.flatnonzero(np.r_[True, fm[1:] != fm[:-1]])
            ends = np.r_[starts[1:], len(fm)]
            for s, e in zip(starts.tolist(), ends.tolist()):
                k = int(fm[s])
                groups.append({"start": s * 3, "count": (e - s) * 3,
                               "material": obj.materials[k] if 0 <= k < len(obj.materials) else None})
        else:
            k = int(fm[0]) if fm is not None and len(fm) else 0
            groups.append({"start": 0, "count": int(len(faces) * 3),
                           "material": obj.materials[k] if 0 <= k < len(obj.materials) else
                           (obj.materials[0] if obj.materials else None)})
        bufs.append(("indices", faces.astype(np.uint32).reshape(-1), "u32", 1))
        head.update(groups=groups, smooth=bool(getattr(d, "smooth", True)), verts=int(n), faces=int(len(faces)),
                    has_colors=cols is not None)
        if scene.rig_of(obj) is not None:
            rig_part(scene, obj, head, bufs)
        return _pack(head, bufs)
    if obj.kind == "points" and d is not None:
        total = len(d.positions)
        pick = _thin(total, limit or POINT_LIMIT)
        sel = (lambda a: a) if pick is None else (lambda a: a[pick])
        pos = sel(_finite(d.positions))
        n = len(pos)
        bufs = [("positions", pos, "f32", 3)]
        cols = sel(d.colors) if d.colors is not None and len(d.colors) == total else None
        bufs.append(("colors", _srgb_u8(cols) if cols is not None else np.full((n, 4), 255, np.uint8), "u8", 4))
        if d.radii is not None and len(d.radii) == total:
            bufs.append(("radii", sel(_finite(d.radii, 0.0)), "f32", 1))
        head.update(point_size=float(d.point_size), points=int(total), shown=int(n), total=int(total),
                    has_colors=cols is not None, material=obj.materials[0] if obj.materials else None)
        return _pack(head, bufs)
    if obj.kind == "splats" and d is not None:
        total = len(d.positions)
        pick = _thin(total, limit or SPLAT_LIMIT)
        sel = (lambda a: a) if pick is None else (lambda a: a[pick])
        pos = sel(_finite(d.positions))
        rgb = np.clip(sel(_finite(d.colors)) * 255.0 + 0.5, 0, 255)
        a = np.clip(sel(_finite(d.opacities, 0.0).reshape(-1, 1)) * 255.0 + 0.5, 0, 255)
        bufs = [("positions", pos, "f32", 3), ("scales", sel(_finite(d.scales)), "f32", 3),
                ("rotations", sel(_finite(d.rotations)), "f32", 4),
                ("colors", np.concatenate([rgb, a], axis=1).astype(np.uint8), "u8", 4)]
        head.update(splats=int(total), shown=int(len(pos)), total=int(total))
        return _pack(head, bufs)
    return _pack(head, [])


def rig_part(scene: Scene, obj: Obj, head: Dict[str, Any], bufs: List) -> None:
    """A rigged mesh's skin for the page (chimera3d/rig_edit.py's Skeleton, in the object's own space): buffers joints
    (u16x4) and weights (f32x4), the mesh as bound (bind_positions, bind_normals) when that is not its rest pose, the
    skeleton in head['rig'] (nodes parents first, parents, rest as 10 floats a node, joints, bind as 16 row-major
    floats a joint, top) and every animation (each channel: node, path 0 t/1 r/2 s, interpolation 0 LINEAR/1 STEP/2
    CUBICSPLINE, first time, keys, first value, into the clip_times and clip_values buffers). Nothing for a skeleton
    the rig tools cannot edit."""
    from .. import rig_edit as RE
    from ..scene import C3DError
    try:
        sk = RE.skeleton(scene, obj)
        bind_p, bind_n, moved = RE.bind_pose(scene, obj)
    except (C3DError, ValueError, np.linalg.LinAlgError):
        return
    d = obj.data
    bufs.append(("joints", np.asarray(d.joints, np.uint16), "u16", 4))
    bufs.append(("weights", _finite(d.weights), "f32", 4))
    if moved.any():
        bufs.append(("bind_positions", _finite(bind_p), "f32", 3))
        if bind_n is None:                       # (no normals of its own: the page shades the mesh as bound by its own)
            from ..scene import Mesh
            try:
                bind_n = Mesh(positions=bind_p, faces=d.faces).vertex_normals()
            except C3DError:
                bind_n = None
        if bind_n is not None:
            bufs.append(("bind_normals", _finite(bind_n), "f32", 3))
    clips, times, values, toff, voff = [], [], [], 0, 0
    for c in sk.clips:
        ch = np.asarray(c.channels, dtype=np.int64).copy()
        if len(ch):
            ch[:, 3] += toff
            ch[:, 5] += voff
        clips.append({"name": c.name, "start": c.start, "end": c.end, "channels": ch.reshape(-1).tolist()})
        times.append(c.times)
        values.append(c.values)
        toff += len(c.times)
        voff += len(c.values)
    if times:
        bufs.append(("clip_times", _finite(np.concatenate(times)), "f32", 1))
        bufs.append(("clip_values", _finite(np.concatenate(values)), "f32", 1))
    head["rig"] = {"nodes": list(sk.nodes), "parents": [int(x) for x in sk.parents],
                   "rest": [float(x) for x in np.nan_to_num(sk.rest).reshape(-1)],
                   "joints": [int(x) for x in sk.joints],
                   "bind": [float(x) for x in np.nan_to_num(sk.bind).reshape(-1)],
                   "top": [float(x) for x in np.nan_to_num(sk.top).reshape(-1)], "clips": clips}


def rig_summary_of(scene: Scene, o: Obj) -> Optional[Dict[str, Any]]:
    """What the page's rig panel lists (small): bones (names, parents as joint numbers, mirror partners), animations,
    the bones fitted since the mesh was bound, the end markers (rig_edit.studio_summary). None for no kept skeleton."""
    if o.kind != "mesh" or scene.rig_of(o) is None:
        return None
    from .. import rig_edit as RE
    try:
        return RE.studio_summary(scene, o)
    except Exception:  # noqa: BLE001 - a skeleton that cannot be shown: the mesh is drawn as it is
        return None


def _jsonable_small(v):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, np.generic):
        return v.item()
    return str(v)


def _vec(v, n=3) -> List[float]:
    out = []
    for x in list(v)[:n]:
        x = float(x)
        out.append(x if math.isfinite(x) else 0.0)
    return out


def _counts(o: Obj) -> Dict[str, int]:
    d = o.data
    if o.kind == "mesh" and d is not None:
        return {"verts": int(len(d.positions)), "faces": int(len(d.faces))}
    if o.kind == "points" and d is not None:
        return {"points": int(len(d.positions))}
    if o.kind == "splats" and d is not None:
        return {"splats": int(len(d.positions))}
    return {}


def summary(scene: Scene, prints: Dict[str, str]) -> Dict[str, Any]:
    """The scene as JSON for the page (no geometry arrays)."""
    objects = []
    for name, o in scene.objects.items():
        item: Dict[str, Any] = {
            "name": name, "kind": o.kind, "location": _vec(o.location), "rotation": _vec(o.rotation),
            "scale": _vec(o.scale), "parent": o.parent, "visible": bool(o.visible), "materials": list(o.materials),
            "fingerprint": prints.get(name, ""), "counts": _counts(o),
        }
        try:
            b = scene.bounds(o)
        except Exception:  # noqa: BLE001
            b = None
        item["bounds"] = [_vec(b[0]), _vec(b[1])] if b is not None else None
        try:
            item["world_matrix"] = [_vec(row, 4) for row in scene.world_matrix(o)]
        except Exception:  # noqa: BLE001
            item["world_matrix"] = None
        if o.kind == "mesh" and o.data is not None:
            item["has_colors"] = o.data.colors is not None
            item["smooth"] = bool(getattr(o.data, "smooth", True))
            rs = rig_summary_of(scene, o)
            if rs is not None:
                item["rig"] = rs                     # (its kept skeleton: the Rig section's bones and weights)
        if o.kind in ("points", "splats") and o.data is not None:
            item["has_colors"] = _varied(getattr(o.data, "colors", None), prints.get(name, ""))
        if o.kind == "light" and o.data is not None:
            item["light"] = o.data.to_json()
            item["light"]["hex"] = color_to_hex(tuple(o.data.color) + (1.0,))
        if o.kind == "camera" and o.data is not None:
            item["camera"] = o.data.to_json()
            item["camera"]["fov_deg"] = o.data.fov_deg()
            item["camera"]["frames"] = o.data.anim.n_frames if o.data.anim is not None else 0
            item["camera"]["preset"] = o.data.anim.preset if o.data.anim is not None else ""
        in_file = o.meta.get("name_in_file") if isinstance(o.meta, dict) else None
        if isinstance(in_file, str) and in_file:
            item["name_in_file"] = in_file           # (a written glTF's name for it: a page may select by it)
        text = o.meta.get("text") if isinstance(o.meta, dict) else None
        if isinstance(text, dict):
            item["text"] = {k: _jsonable_small(text[k]) for k in ("words", "font", "font_label", "size", "depth",
                                                                  "bevel", "align", "spacing") if k in text}
            item["text"]["text"] = str(text.get("words") or "")
        objects.append(item)
    materials = []
    for name, m in scene.materials.items():
        d = m.to_json()
        d["hex"] = color_to_hex(m.color)
        d.pop("meta", None)
        materials.append(d)
    world = scene.world if isinstance(scene.world, dict) else {}
    wc = world.get("color", [0.05, 0.05, 0.06])
    return {
        "objects": objects, "materials": materials, "images": sorted(scene.images),
        "world": {"color": _vec(wc), "hex": color_to_hex(tuple(_vec(wc)) + (1.0,)),
                  "strength": float(world.get("strength", 1.0) or 0.0)},
        "fps": scene.fps, "frame_start": scene.frame_start, "frame_end": scene.frame_end,
        "active_camera": scene.active_camera, "resolution": list(scene.resolution()),
        "bounds": _bounds_all(scene),
    }


_VARIED: Dict[str, bool] = {}


def _varied(colors, key: str) -> bool:
    """Do a cloud's colours really differ (a photo scan), not one colour all over? (Kept per fingerprint: the
    summary is made often, and a cloud can hold millions of points.)"""
    if key and key in _VARIED:
        return _VARIED[key]
    out = False
    if colors is not None:
        c = np.asarray(colors)
        if c.ndim == 2 and c.shape[0] > 1 and c.shape[1] >= 3:
            rgb = c[:, :3]
            out = bool(np.any(rgb.max(axis=0) - rgb.min(axis=0) > (0 if c.dtype.kind in "iu" else 1e-6)))
    if key:
        if len(_VARIED) > 512:
            _VARIED.clear()
        _VARIED[key] = out
    return out


def _bounds_all(scene: Scene) -> Optional[List[List[float]]]:
    try:
        b = scene.bounds()
    except Exception:  # noqa: BLE001
        return None
    return [_vec(b[0]), _vec(b[1])] if b is not None else None


def choices() -> Dict[str, Any]:
    """Menus for the page, read from the command registry (so they match what the commands take)."""
    from .. import registry
    from ..cli import load_commands
    load_commands()

    def arg_choices(cmd: str, arg: str) -> List[str]:
        c = registry.COMMANDS.get(cmd)
        for a in (c.args if c else []):
            if a.name == arg and a.choices:
                return list(a.choices)
        return []

    try:
        from ..ops.primitives import SHAPES
    except ImportError:
        SHAPES = []
    try:
        from ..render.views import VIEWS
    except ImportError:
        VIEWS = ()
    return {
        "material_presets": arg_choices("material", "preset"),
        "light_rigs": arg_choices("lights", "preset"),
        "light_kinds": arg_choices("light", "kind"),
        "light_sides": arg_choices("light", "side"),
        "shapes": list(SHAPES),
        "export_targets": arg_choices("export", "target"),
        "views": [v for v in VIEWS if v != "photo"],
        "normals_modes": arg_choices("normals", "mode"),
        "crop_regions": arg_choices("crop", "region"),
        "commands": sorted(registry.COMMANDS),
        "material_presets_own_color": _own_color_presets(),
    }


def _own_color_presets() -> List[str]:
    """The looks that bring their own colour (they replace a mesh's image texture and turn its vertex colours off;
    the page asks first)."""
    try:
        from ..ops.material import PRESETS
    except ImportError:
        return []
    return [k for k, v in PRESETS.items() if v[4] is not None]

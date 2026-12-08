"""PLY: ascii and binary (little/big endian), any element/property layout.

Reading (``read_ply``) picks the kind from the properties:

* ``f_dc_0`` (or red), ``opacity``, ``scale_0``, ``rot_0`` -> **Splats** (3DGS: exp scales, sigmoid opacity,
  normalized w,x,y,z quaternions, colour = 0.5 + C0 * f_dc clipped, f_rest -> sh_rest).
* a ``face`` element with faces -> **Mesh** (n-gons fan-triangulated).
* otherwise -> **Points**.

Colours: integer colour properties are sRGB (uchar/255) and become LINEAR (Blender's PLY default
``import_colors='SRGB'``); float colours are read as sRGB too. Meshes and points are Z-up as-is.

3DGS frame rule (research: docs/research/depth-splat-research.md 6.1/6.7): 3DGS PLY files are in the
**OpenCV camera frame** (x right, y down, z forward) - what trainers write and what Blender 5.3 and
SuperSplat expect.  Read: (x, y, z) -> c3d (x, z, -y); write: the inverse, plus a header comment
``frame=OpenCV``.  ``frame='zup'`` reads/writes coordinates as-is (Z-up) instead; ``frame='auto'``
(read) honours our own header comment and otherwise assumes OpenCV.

Writing is binary little endian: meshes ``x y z [nx ny nz] [s t] [red green blue [alpha]]`` +
``list uchar uint vertex_indices``; points ``x y z [nx ny nz] red green blue [alpha] radius`` (the
world radius of each point, as Chimera Splat's Import Point Cloud reads it); splats the
standard INRIA layout ``x y z f_dc_0..2 [f_rest_*] opacity scale_0..2 rot_0..3`` (float32).
"""
from __future__ import annotations

import array
import os
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..scene import C3DError, Mesh, Obj, Points, Scene, Splats, linear_to_srgb, srgb_to_linear
from . import convert as cv

PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
             "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
             "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}
_STRUCT = {"i1": "b", "u1": "B", "i2": "h", "u2": "H", "i4": "i", "u4": "I", "f4": "f", "f8": "d"}


class _Prop:
    __slots__ = ("name", "dtype", "count_dtype")

    def __init__(self, name: str, dtype: str, count_dtype: Optional[str] = None):
        self.name, self.dtype, self.count_dtype = name, dtype, count_dtype

    @property
    def is_list(self) -> bool:
        return self.count_dtype is not None


class _Element:
    def __init__(self, name: str, count: int):
        self.name, self.count, self.props = name, count, []  # type: str, int, List[_Prop]


def _bad(path: str, why: str) -> C3DError:
    return C3DError(f"{os.path.basename(path)}: {why}. Is it really a PLY file? Re-export it (binary PLY) and retry")


def parse_header(data: bytes, path: str = "file.ply"):
    if not data.startswith(b"ply"):
        raise _bad(path, "does not start with 'ply'")
    end = data.find(b"end_header", 0, 1 << 22)
    if end < 0:
        raise _bad(path, "no 'end_header' line")
    nl = data.find(b"\n", end)
    if nl < 0:
        raise _bad(path, "header never ends")
    body = nl + 1
    text = data[:end].decode("latin-1").replace("\r", "")
    fmt, endian = None, "<"
    elements: List[_Element] = []
    comments: List[str] = []
    for raw in text.split("\n")[1:]:
        tok = raw.split()
        if not tok:
            continue
        key = tok[0]
        if key == "format" and len(tok) >= 2:
            fmt = tok[1]
            if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
                raise _bad(path, f"unknown format '{fmt}'")
            endian = ">" if fmt == "binary_big_endian" else "<"
        elif key in ("comment", "obj_info"):
            comments.append(raw.split(None, 1)[1] if len(tok) > 1 else "")
        elif key == "element" and len(tok) >= 3:
            try:
                elements.append(_Element(tok[1], int(tok[2])))
            except ValueError:
                raise _bad(path, f"bad element line '{raw.strip()}'")
        elif key == "property" and elements:
            try:
                if tok[1] == "list":
                    elements[-1].props.append(_Prop(tok[4], PLY_TYPES[tok[3]], PLY_TYPES[tok[2]]))
                else:
                    elements[-1].props.append(_Prop(tok[2], PLY_TYPES[tok[1]]))
            except (KeyError, IndexError):
                raise _bad(path, f"bad property line '{raw.strip()}'")
    if fmt is None:
        raise _bad(path, "no 'format' line")
    return fmt, endian, elements, comments, body


# --------------------------------------------------------------------------
# body readers
# --------------------------------------------------------------------------

def _gather(u8: np.ndarray, offsets: np.ndarray, dtype: np.dtype) -> np.ndarray:
    isz = dtype.itemsize
    idx = offsets[:, None] + np.arange(isz)
    return np.ascontiguousarray(u8[idx]).reshape(-1).view(dtype)


def _damaged_list(path: str, el: _Element) -> C3DError:
    return C3DError(f"{os.path.basename(path)} is damaged: a '{el.name}' list has a negative size. Re-export the file")


def _truncated(path: str, el: _Element) -> C3DError:
    return C3DError(f"{os.path.basename(path)} is truncated in '{el.name}'. Re-export the file")


def _read_binary(data: bytes, off: int, el: _Element, endian: str, path: str):
    n = el.count
    out: Dict[str, object] = {}
    if n == 0:
        return out, off
    if n < 0:
        raise C3DError(f"{os.path.basename(path)} is damaged: element '{el.name}' has a negative count. "
                       f"Re-export the file")
    props = el.props
    if not props:                              # an element with no properties takes no bytes
        return out, off
    if not any(p.is_list for p in props):
        dt = np.dtype([(p.name, endian + p.dtype) for p in props])
        need = n * dt.itemsize
        if off + need > len(data):
            raise C3DError(f"{os.path.basename(path)} is truncated: '{el.name}' needs {need:,} bytes, "
                           f"only {max(len(data) - off, 0):,} left. Re-export the file")
        arr = np.frombuffer(data, dt, n, off)
        return {p.name: arr[p.name] for p in props}, off + need
    # every instance takes at least its fixed fields and list counts: a count the bytes left cannot
    # hold is damage, found before any loop runs (a header may claim 10^15 faces)
    least = sum(np.dtype(p.count_dtype if p.is_list else p.dtype).itemsize for p in props)
    if n * least > len(data) - off:
        raise C3DError(f"{os.path.basename(path)} is truncated: '{el.name}' claims {n:,} entries, the file "
                       f"holds at most {max(len(data) - off, 0) // least:,}. Re-export the file")
    # fast path: every list has the same length as in the first instance
    p0 = off
    lens = []
    try:
        for p in props:
            if p.is_list:
                c = struct.unpack_from(endian + _STRUCT[p.count_dtype], data, p0)[0]
                if c < 0:
                    raise _damaged_list(path, el)
                lens.append(c)
                p0 += np.dtype(p.count_dtype).itemsize + c * np.dtype(p.dtype).itemsize
            else:
                p0 += np.dtype(p.dtype).itemsize
    except struct.error:
        raise _truncated(path, el)
    if p0 > len(data):                           # the first entry alone runs past the end
        raise _truncated(path, el)
    fields, li = [], 0
    for p in props:
        if p.is_list:
            fields.append((p.name + "__n", endian + p.count_dtype))
            if lens[li] > 0:
                fields.append((p.name, endian + p.dtype, (lens[li],)))
            li += 1
        else:
            fields.append((p.name, endian + p.dtype))
    dt = np.dtype(fields)
    if off + n * dt.itemsize <= len(data):
        arr = np.frombuffer(data, dt, n, off)
        li, ok = 0, True
        for p in props:
            if p.is_list:
                if not (arr[p.name + "__n"] == lens[li]).all():
                    ok = False
                    break
                li += 1
        if ok:
            li = 0
            for p in props:
                if p.is_list:
                    k = lens[li]
                    items = arr[p.name].reshape(n, k) if k > 0 else np.zeros((n, 0))
                    out[p.name] = (np.full(n, k, np.int64), np.ascontiguousarray(items).reshape(-1))
                    li += 1
                else:
                    out[p.name] = arr[p.name]
            return out, off + n * dt.itemsize
    # general path: variable-length lists.  One walk reads only the list counts (compact arrays, at
    # most one entry per byte of the file); every offset then follows from them with numpy, and the list
    # items are cut out of the bytes with a mask, so memory stays a few times the file size.
    u8 = np.frombuffer(data, np.uint8)
    size = len(data)
    sizes = [np.dtype(p.dtype).itemsize for p in props]
    csz = [np.dtype(p.count_dtype).itemsize if p.is_list else 0 for p in props]
    cfmt = [endian + _STRUCT[p.count_dtype] if p.is_list else "" for p in props]
    lists = [j for j, p in enumerate(props) if p.is_list]
    pos = off
    try:
        if len(props) == 1 and props[0].count_dtype == "u1":
            isz = sizes[0]
            kk = bytearray(n)                    # n <= the bytes left (checked above)
            for i in range(n):
                k = data[pos]
                kk[i] = k
                pos += 1 + k * isz
            counts = {0: np.frombuffer(bytes(kk), np.uint8).astype(np.int64)}
        else:
            arrs = {j: array.array("q") for j in lists}
            for _ in range(n):
                for j, p in enumerate(props):
                    if p.is_list:
                        k = struct.unpack_from(cfmt[j], data, pos)[0]
                        if k < 0:
                            raise _damaged_list(path, el)
                        arrs[j].append(k)
                        pos += csz[j] + k * sizes[j]
                    else:
                        pos += sizes[j]
                if pos > size:
                    raise _truncated(path, el)
            counts = {j: np.frombuffer(arrs[j], np.int64) if len(arrs[j]) else np.zeros(0, np.int64) for j in lists}
    except (IndexError, struct.error, OverflowError):
        raise _truncated(path, el)
    if pos > size:
        raise _truncated(path, el)
    inst = np.zeros(n, np.int64)                 # bytes of each instance
    for j, p in enumerate(props):
        inst += csz[j] + counts[j] * sizes[j] if p.is_list else sizes[j]
    cur = off + np.cumsum(inst) - inst           # where each instance starts, then each property
    for j, p in enumerate(props):
        dt = np.dtype(endian + p.dtype)
        if not p.is_list:
            out[p.name] = _gather(u8, cur, dt)
            cur = cur + sizes[j]
            continue
        c = counts[j]
        start = cur + csz[j]
        cur = start + c * sizes[j]
        nz = c > 0
        if nz.any():
            mark = np.zeros(size + 1, np.int8)   # +1 where a list's items start, -1 where they end
            mark[start[nz]] = 1
            mark[cur[nz]] = -1
            keep = np.cumsum(mark[:-1], dtype=np.int8).view(np.bool_)
            items = np.frombuffer(u8[keep].tobytes(), dt)
        else:
            items = np.zeros(0, dt)
        out[p.name] = (c, items)
    return out, pos


def _read_ascii(lines: List[str], li: int, el: _Element, path: str):
    n = el.count
    out: Dict[str, object] = {}
    if n == 0:
        return out, li
    chunk = lines[li:li + n]
    if len(chunk) < n:
        raise C3DError(f"{os.path.basename(path)} is truncated: '{el.name}' wants {n:,} lines, has {len(chunk):,}")
    props = el.props
    if not any(p.is_list for p in props):
        k = len(props)
        try:
            vals = np.array(" ".join(chunk).split(), dtype=np.float64)
        except ValueError:
            raise _bad(path, f"non-numeric value in '{el.name}'")
        if vals.size != n * k:
            rows = [ln.split()[:k] for ln in chunk]
            if any(len(r) < k for r in rows):
                raise _bad(path, f"a '{el.name}' line has too few values")
            vals = np.array(rows, dtype=np.float64)
        vals = vals.reshape(n, k)
        return {p.name: vals[:, j] for j, p in enumerate(props)}, li + n
    rows = [ln.split() for ln in chunk]
    if len(props) == 1:
        lens = {len(r) for r in rows}
        if len(lens) == 1:
            arr = np.array(rows, dtype=np.float64)
            if arr.shape[1] >= 1 and (arr[:, 0] == arr.shape[1] - 1).all():
                out[props[0].name] = (arr[:, 0].astype(np.int64), arr[:, 1:].reshape(-1))
                return out, li + n
    cols: List[list] = [[] for _ in props]
    cnts: List[list] = [[] for _ in props]
    try:
        for r in rows:
            t = 0
            for j, p in enumerate(props):
                if p.is_list:
                    k = int(float(r[t]))
                    if k < 0 or t + 1 + k > len(r):     # the count must match the values on its line
                        raise C3DError(f"{os.path.basename(path)} is damaged: a '{el.name}' line says {k:,} "
                                       f"values follow but has {max(len(r) - t - 1, 0):,}. Re-export the file")
                    cnts[j].append(k)
                    cols[j].extend(r[t + 1:t + 1 + k])
                    t += 1 + k
                else:
                    cols[j].append(r[t])
                    t += 1
    except (IndexError, ValueError, OverflowError):
        raise _bad(path, f"bad '{el.name}' line")
    for j, p in enumerate(props):
        v = np.array(cols[j], dtype=np.float64)
        out[p.name] = (np.asarray(cnts[j], np.int64), v) if p.is_list else v
    return out, li + n


def read_ply_elements(data: bytes, path: str = "file.ply"):
    fmt, endian, elements, comments, body = parse_header(data, path)
    parsed: Dict[str, Dict[str, object]] = {}
    if fmt == "ascii":
        lines = [ln for ln in data[body:].decode("latin-1").splitlines() if ln.strip()]
        li = 0
        for el in elements:
            vals, li = _read_ascii(lines, li, el, path)
            parsed.setdefault(el.name, vals)
    else:
        off = body
        for el in elements:
            vals, off = _read_binary(data, off, el, endian, path)
            parsed.setdefault(el.name, vals)
    return parsed, elements, comments


# --------------------------------------------------------------------------
# PLY -> scene
# --------------------------------------------------------------------------

def _decl(elements: List[_Element], el_name: str) -> Dict[str, str]:
    for el in elements:
        if el.name == el_name:
            return {p.name: p.dtype for p in el.props}
    return {}


def _norm_channel(a: np.ndarray, dtype: str) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if dtype in ("u1", "i1"):
        return a / 255.0
    if dtype in ("u2", "i2"):
        return a / 65535.0
    if dtype in ("u4", "i4"):
        return a / (255.0 if a.size and np.nanmax(a) <= 255 else 65535.0)
    if a.size and np.nanmax(a) > 1.0:          # float colours written as 0..255
        return a / 255.0
    return a


def _colors(v: Dict[str, object], decl: Dict[str, str]) -> Optional[np.ndarray]:
    for names in (("red", "green", "blue", "alpha"), ("r", "g", "b", "a"),
                  ("diffuse_red", "diffuse_green", "diffuse_blue", "diffuse_alpha")):
        if all(n in v for n in names[:3]):
            rgb = np.stack([_norm_channel(v[n], decl.get(n, "f4")) for n in names[:3]], axis=1)
            lin = srgb_to_linear(np.clip(rgb, 0.0, 1.0))
            a = _norm_channel(v[names[3]], decl.get(names[3], "f4")) if names[3] in v else np.ones(len(rgb))
            return np.concatenate([lin, np.clip(a, 0, 1)[:, None]], axis=1).astype(np.float32)
    return None


def _vec(v: Dict[str, object], names) -> Optional[np.ndarray]:
    if all(n in v for n in names):
        return np.stack([np.asarray(v[n], dtype=np.float64) for n in names], axis=1)
    return None


def _frame_from_comments(comments: List[str]) -> Optional[str]:
    for c in comments:
        low = c.lower().replace(" ", "")
        if "frame=" in low:
            val = low.split("frame=", 1)[1]
            if val.startswith(("opencv", "cv", "colmap", "rdf")):
                return "opencv"
            if val.startswith(("z-up", "zup", "blender", "c3d")):
                return "zup"
    return None


def is_3dgs(names) -> bool:
    names = set(names)
    return {"opacity", "scale_0", "rot_0"} <= names and ("f_dc_0" in names or "red" in names)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -60, 60)))


def splats_from_vertex(v: Dict[str, object], decl: Dict[str, str], frame: str = "opencv") -> Splats:
    xyz = _vec(v, ("x", "y", "z"))
    n = len(xyz)
    if all(f"f_dc_{i}" in v for i in range(3)):
        f_dc = _vec(v, ("f_dc_0", "f_dc_1", "f_dc_2"))
        cols = np.clip(0.5 + cv.SH_C0 * f_dc, 0.0, 1.0)
    else:
        cols = np.stack([_norm_channel(v[c], decl.get(c, "u1")) for c in ("red", "green", "blue")], 1)
    opac = _sigmoid(v["opacity"])
    if "scale_2" in v:
        logs = _vec(v, ("scale_0", "scale_1", "scale_2"))
    else:                                   # 2DGS surfel: give it a thin third axis
        s01 = _vec(v, ("scale_0", "scale_1"))
        logs = np.concatenate([s01, s01.min(axis=1, keepdims=True) - 4.6], axis=1)
    scales = np.exp(np.clip(np.nan_to_num(logs, nan=-10.0), -30, 30))
    rot = cv.quat_normalize(_vec(v, ("rot_0", "rot_1", "rot_2", "rot_3")) if "rot_3" in v
                            else np.tile([1.0, 0, 0, 0], (n, 1)))
    rest_names = sorted((k for k in v if k.startswith("f_rest_")), key=lambda s: int(s[7:]) if s[7:].isdigit() else 0)
    sh = None
    if rest_names and len(rest_names) % 3 == 0:
        k = len(rest_names) // 3
        flat = np.stack([np.asarray(v[nm], dtype=np.float32) for nm in rest_names], axis=1)
        sh = np.transpose(flat.reshape(n, 3, k), (0, 2, 1))            # channel-major -> (N, K, 3)
    s = Splats(positions=xyz, scales=scales, rotations=rot, colors=cols, opacities=opac, sh_rest=sh)
    m = cv.frame_matrix(frame, to_c3d=True)
    return cv.rotate_splats(s, m) if not np.allclose(m, np.eye(3)) else s


def read_ply(path: str, name: Optional[str] = None, frame: str = "auto", **_) -> Scene:
    with open(path, "rb") as fh:
        data = fh.read()
    parsed, elements, comments = read_ply_elements(data, path)
    vname = "vertex" if "vertex" in parsed else next((e.name for e in elements if e.name.startswith("vert")), None)
    v = parsed.get(vname) if vname else None
    if not v or not all(k in v for k in ("x", "y", "z")):
        raise C3DError(f"{os.path.basename(path)} has no vertices (needs vertex x, y, z)")
    decl = _decl(elements, vname)
    sc = Scene()
    stem = cv.safe_name(name or os.path.splitext(os.path.basename(path))[0], "ply")
    notes: List[str] = []
    if is_3dgs(v.keys()):
        if not (all(f"f_dc_{i}" in v for i in range(3)) or all(c in v for c in ("red", "green", "blue"))):
            raise C3DError(f"{os.path.basename(path)}: a colour is missing (needs f_dc_0..2, or red, green and "
                           f"blue). export it again")
        fr = (frame or "auto").lower()
        if fr == "auto":
            fr = _frame_from_comments(comments) or "opencv"
            if not _frame_from_comments(comments):
                notes.append("3DGS axes read as OpenCV (y down, z forward); if it looks wrong, "
                             "load it again with --frame zup")
        s = splats_from_vertex(v, decl, fr)
        sc.add(Obj(name=stem, kind="splats", data=s))
        sc.meta["io_frame"] = fr
        return _finish(sc, notes)
    xyz = _vec(v, ("x", "y", "z")).astype(np.float32)
    n = len(xyz)
    colors = _colors(v, decl)
    normals = _vec(v, ("nx", "ny", "nz"))
    uvs = None
    for a, b in (("s", "t"), ("u", "v"), ("texture_u", "texture_v"), ("texture_s", "texture_t")):
        if a in v and b in v:
            uvs = _vec(v, (a, b))
            break
    fname = "face" if "face" in parsed else next((e.name for e in elements if e.name.startswith("face")), None)
    faces = None
    if fname and parsed.get(fname):
        f = parsed[fname]
        lists = [k for k, val in f.items() if isinstance(val, tuple)]
        key = "vertex_indices" if "vertex_indices" in f else ("vertex_index" if "vertex_index" in f
                                                               else (lists[0] if lists else None))
        if key is not None:
            counts, items = f[key]
            tris, _ = cv.fan_triangulate(counts, items)
            faces, ok = cv.clean_faces(tris, n)
            if (~ok).sum():
                notes.append(f"dropped {int((~ok).sum()):,} bad faces")
            if any(isinstance(val, tuple) and k != key for k, val in f.items()):
                notes.append("per-face extras (e.g. texcoord lists) ignored")
    if faces is not None and len(faces):
        mesh = Mesh(positions=xyz, faces=faces, colors=colors,
                    normals=normals if normals is not None else None, uvs=uvs, smooth=normals is not None)
        sc.add(Obj(name=stem, kind="mesh", data=mesh))
    else:
        radii, size = None, 0.01
        if "radius" in v and n:
            radii = np.abs(np.asarray(v["radius"], dtype=np.float32))
            ok = np.isfinite(radii) & (radii > 0)
            size = float(np.median(radii[ok])) if ok.any() else 0.01
            radii = np.where(ok, radii, np.float32(size)).astype(np.float32)
            if float(radii.max() - radii.min()) <= 1e-6 * max(size, 1e-12):
                radii = None                   # one radius for every point: the cloud's point size
        pts = Points(positions=xyz, colors=colors, normals=normals, radii=radii, point_size=size)
        sc.add(Obj(name=stem, kind="points", data=pts))
    return _finish(sc, notes)


def _finish(sc: Scene, notes: List[str]) -> Scene:
    if notes:
        sc.meta.setdefault("io_notes", []).extend(notes)
    return sc


# --------------------------------------------------------------------------
# writers
# --------------------------------------------------------------------------

def _header(n_vert: int, vprops: List[Tuple[str, str]], n_face: int = 0, index_type: str = "uint",
            comments: Optional[List[str]] = None) -> bytes:
    h = ["ply", "format binary_little_endian 1.0", "comment Created by Chimera3D"]
    h += [f"comment {c}" for c in (comments or [])]
    h.append(f"element vertex {n_vert}")
    h += [f"property {t} {nm}" for nm, t in vprops]
    if n_face:
        h += [f"element face {n_face}", f"property list uchar {index_type} vertex_indices"]
    h.append("end_header")
    return ("\n".join(h) + "\n").encode("ascii")


def _u8(c: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.nan_to_num(c) * 255.0), 0, 255).astype(np.uint8)


def mesh_bytes(mesh: Mesh, colors: Optional[np.ndarray] = None, normals: bool = False, uvs: bool = True,
               comments: Optional[List[str]] = None) -> bytes:
    n, nf = mesh.n_verts, mesh.n_faces
    pos = np.nan_to_num(mesh.positions.astype(np.float32))
    props: List[Tuple[str, str]] = [("x", "float"), ("y", "float"), ("z", "float")]
    fields: list = [("p", "<f4", (3,))]
    cols = {"p": pos}
    if normals:
        nrm = mesh.normals if mesh.normals is not None and len(mesh.normals) == n else mesh.vertex_normals()
        props += [("nx", "float"), ("ny", "float"), ("nz", "float")]
        fields.append(("n", "<f4", (3,)))
        cols["n"] = np.nan_to_num(nrm)
    if uvs and mesh.uvs is not None and len(mesh.uvs) == n:
        props += [("s", "float"), ("t", "float")]
        fields.append(("uv", "<f4", (2,)))
        cols["uv"] = np.nan_to_num(mesh.uvs)
    if colors is not None:
        c = np.asarray(colors, dtype=np.float32)
        srgb = _u8(linear_to_srgb(c[:, :3]))
        alpha = _u8(c[:, 3]) if c.shape[1] > 3 else None
        has_a = alpha is not None and (alpha < 255).any()
        props += [("red", "uchar"), ("green", "uchar"), ("blue", "uchar")] + ([("alpha", "uchar")] if has_a else [])
        fields.append(("c", "u1", (4 if has_a else 3,)))
        cols["c"] = np.concatenate([srgb, alpha[:, None]], axis=1) if has_a else srgb
    rec = np.zeros(n, dtype=np.dtype(fields))
    for k, val in cols.items():
        rec[k] = val
    small = n <= 65535                      # Blender 5.2's PLY importer reads ushort lists (verified)
    index_type = "ushort" if small else "uint"
    frec = np.zeros(nf, dtype=[("n", "u1"), ("i", "<u2" if small else "<u4", (3,))])
    frec["n"] = 3
    frec["i"] = mesh.faces
    return _header(n, props, nf, index_type, comments) + rec.tobytes() + frec.tobytes()


def point_radii(p: Points) -> np.ndarray:
    """Each point's radius (the cloud's own radii, else its point_size for every point), finite and >= 0."""
    n = p.n_points
    r = p.radii if p.radii is not None and len(p.radii) == n else np.full(n, p.point_size, np.float32)
    ps = float(p.point_size) if np.isfinite(p.point_size) and p.point_size > 0 else 0.01
    r = np.abs(np.asarray(r, dtype=np.float32))
    return np.where(np.isfinite(r), r, np.float32(ps)).astype(np.float32)


def points_bytes(p: Points, normals: bool = False, radius: bool = True) -> bytes:
    """Binary PLY of a point cloud: x y z [nx ny nz] red green blue [alpha] radius.  The radius (the
    world radius when p is baked) is what Chimera3D and Chimera Splat's Import Point Cloud read back."""
    n = p.n_points
    props: List[Tuple[str, str]] = [("x", "float"), ("y", "float"), ("z", "float")]
    fields: list = [("p", "<f4", (3,))]
    cols = {"p": np.nan_to_num(p.positions)}
    if normals and p.normals is not None and len(p.normals) == n:
        props += [("nx", "float"), ("ny", "float"), ("nz", "float")]
        fields.append(("n", "<f4", (3,)))
        cols["n"] = np.nan_to_num(p.normals)
    if p.colors is not None and len(p.colors) == n:
        srgb = _u8(linear_to_srgb(p.colors[:, :3]))
        alpha = _u8(p.colors[:, 3])
        has_a = bool((alpha < 255).any())
        props += [("red", "uchar"), ("green", "uchar"), ("blue", "uchar")] + ([("alpha", "uchar")] if has_a else [])
        fields.append(("c", "u1", (4 if has_a else 3,)))
        cols["c"] = np.concatenate([srgb, alpha[:, None]], axis=1) if has_a else srgb
    if radius:
        props.append(("radius", "float"))
        fields.append(("r", "<f4"))
        cols["r"] = point_radii(p)
    rec = np.zeros(n, dtype=np.dtype(fields))
    for k, val in cols.items():
        rec[k] = val
    return _header(n, props) + rec.tobytes()


def splats_bytes(s: Splats, frame: str = "opencv", normals: bool = False) -> bytes:
    fr = (frame or "opencv").lower()
    fr = "opencv" if fr == "auto" else fr
    m = cv.frame_matrix(fr, to_c3d=False)
    if not np.allclose(m, np.eye(3)):
        s = cv.rotate_splats(s, m)
    n = s.n_splats
    names = ["x", "y", "z"] + (["nx", "ny", "nz"] if normals else []) + ["f_dc_0", "f_dc_1", "f_dc_2"]
    cols = [s.positions.astype(np.float32)]
    if normals:
        cols.append(np.zeros((n, 3), np.float32))
    cols.append(((np.clip(s.colors, 0, 1) - 0.5) / cv.SH_C0).astype(np.float32))
    if s.sh_rest is not None and s.sh_rest.ndim == 3 and s.sh_rest.shape[0] == n and s.sh_rest.shape[1]:
        k = s.sh_rest.shape[1]
        names += [f"f_rest_{i}" for i in range(3 * k)]
        cols.append(np.transpose(s.sh_rest, (0, 2, 1)).reshape(n, 3 * k).astype(np.float32))
    o = np.clip(s.opacities.astype(np.float64), 1e-6, 1 - 1e-6)
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    cols.append(np.log(o / (1 - o))[:, None].astype(np.float32))
    cols.append(np.log(np.maximum(np.abs(s.scales.astype(np.float64)), 1e-12)).astype(np.float32))
    cols.append(cv.quat_normalize(s.rotations).astype(np.float32) if n else np.zeros((0, 4), np.float32))
    data = np.ascontiguousarray(np.nan_to_num(np.concatenate(cols, axis=1)).astype("<f4"))
    k_rest = sum(1 for x in names if x.startswith("f_rest_")) // 3
    degree = {3: 1, 8: 2, 15: 3}.get(k_rest, 0)
    where = "OpenCV (x right, y down, z forward)" if _is_cv(fr) else "Z-up (Blender)"
    comment = f"3DGS SH degree {degree}; frame={where}"
    return _header(n, [(nm, "float") for nm in names], comments=[comment]) + data.tobytes()


def _is_cv(frame: str) -> bool:
    return not np.allclose(cv.frame_matrix(frame or "opencv", to_c3d=True), np.eye(3))


def write_ply(scene: Scene, objs: List[Obj], stem: str, frame: str = "opencv", normals: Optional[bool] = None,
              textures: bool = True, **_) -> Tuple[Dict[str, bytes], Dict]:
    g = cv.gather(scene, objs)
    kinds = [k for k in cv.GEOMETRY if g[k]]
    if not kinds:
        raise C3DError("nothing to write: a .ply needs a mesh, points or splats")
    if len(kinds) > 1:
        raise C3DError(f"a .ply holds one kind of data, these objects mix {' and '.join(kinds)}. "
                       f"export them one at a time: export NAME.ply --obj NAME")
    kind = kinds[0]
    info: Dict = {"kind": kind}
    if kind == "mesh":
        parts = [(m, cv.bake_colors(scene, o, m, textures=textures)) for o, m in g["mesh"]]
        mesh = cv.merge_meshes(parts, keep_uvs=True)
        want_n = all(m.smooth for _, m in g["mesh"]) if normals is None else bool(normals)
        blob = mesh_bytes(mesh, mesh.colors, normals=want_n and mesh.n_faces > 0)
        info.update(verts=mesh.n_verts, tris=mesh.n_faces)
    elif kind == "points":
        p = cv.merge_points([d for _, d in g["points"]])
        blob = points_bytes(p, normals=normals is None or bool(normals))      # normals kept when present
        info.update(points=p.n_points)
    else:
        fr = "opencv" if (frame or "auto") == "auto" else frame
        s = cv.merge_splats([d for _, d in g["splats"]])
        blob = splats_bytes(s, frame=fr, normals=bool(normals))
        info.update(splats=s.n_splats, frame="opencv" if _is_cv(fr) else "zup")
    return {stem + ".ply": blob}, info

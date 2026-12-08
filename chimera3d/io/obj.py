"""Wavefront OBJ + MTL.

Read: ``v`` (``v x y z r g b`` colours are sRGB, as Blender writes them), ``vt``, ``vn``, ``f``
(n-gons fan-triangulated, negative indices, v/vt/vn in any form), objects from ``o`` lines (from
``g`` lines when the file has no ``o``), ``usemtl``/``mtllib`` (Kd, Ke, d/Tr, Ns, Pr/Pm, map_Kd loaded
into scene.images when the file exists).  A file with vertices but no faces becomes a point cloud.
OBJ is Y-up: (x, y, z) -> c3d (x, -z, y).  MTL colours are taken as linear (Blender reads and
writes Kd that way).  UVs keep the OBJ convention (origin bottom-left), the same as c3d.

Write: positions, uvs, optional normals, sRGB vertex colours when present (and shown: not when every
material of the object has use_vertex_colors=False), ``s 1``/``s 0`` per object, and an MTL with
Kd/d/Ke/Ns/Pr/Pm/map_Kd (textures written beside the OBJ).
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..scene import C3DError, Material, Mesh, Obj, Points, Scene, linear_to_srgb, srgb_to_linear
from . import convert as cv

_MAP_OPTS = {"-blendu": 1, "-blendv": 1, "-bm": 1, "-boost": 1, "-cc": 1, "-clamp": 1, "-imfchan": 1,
             "-mm": 2, "-o": 3, "-s": 3, "-t": 3, "-texres": 1, "-type": 1}
_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _floats(lines: List[str], ncols: int) -> Tuple[np.ndarray, np.ndarray]:
    """Parse 'v 1 2 3'-style lines -> (n, ncols) floats (missing = 0, extras dropped) and the number
    of values on each line."""
    n = len(lines)
    if n == 0:
        return np.zeros((0, ncols)), np.zeros(0, np.int64)
    big = " ".join(lines).split()
    first = len(lines[0].split())
    if first > 0 and len(big) == n * first and big[::first].count(big[0]) == n:
        k = min(first - 1, ncols)
        arr = np.zeros((n, ncols))
        try:
            if k > 0:
                arr[:, :k] = np.array([big[j::first] for j in range(1, 1 + k)], dtype=np.float64).T
            return arr, np.full(n, first - 1, np.int64)
        except ValueError:
            pass
    arr = np.zeros((n, ncols))
    cnt = np.zeros(n, np.int64)
    for i, ln in enumerate(lines):
        t = ln.split("#", 1)[0].split()[1:]
        cnt[i] = len(t)
        for j, x in enumerate(t[:ncols]):
            try:
                arr[i, j] = float(x)
            except ValueError:
                arr[i, j] = np.nan
    return arr, cnt


def _vertex_block(lines: List[str]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """'v' lines -> positions (n,3) and sRGB colours (n,3) or None (Blender: a colour when >= 6 values)."""
    arr, cnt = _floats(lines, 6)
    has_c = cnt >= 6
    if not has_c.any():
        return arr[:, :3], None
    cols = np.where(has_c[:, None], arr[:, 3:6], 1.0)
    if cols.size and np.nanmax(cols) > 1.0:
        cols = np.where(has_c[:, None], cols / 255.0, 1.0)
    return arr[:, :3], cols


def _parse_corners(f_lines: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """'f' lines -> (counts per face, (M,3) int64 corner indices v/vt/vn, 1-based, 0 = missing)."""
    counts = np.fromiter((len(ln.split()) - 1 for ln in f_lines), dtype=np.int64, count=len(f_lines))
    s = " ".join(f_lines)
    s = s.replace("f ", " ").replace("f\t", " ")
    m = int(counts.sum())
    toks = s.split()
    if len(toks) != m:
        raise C3DError("bad 'f' line in OBJ (could not read the face corners)")
    s2 = " ".join(toks).replace("//", "/0/")
    slashes = s2.count("/")
    k = {0: 1, m: 2, 2 * m: 3}.get(slashes) if m else 1
    if k == 2 and any(t.count("/") != 1 for t in toks):
        k = None
    idx = None
    if k is not None:
        parts = s2.replace("/", " ").split()
        if len(parts) == m * k:
            try:
                idx = np.array(parts, dtype=np.int64).reshape(m, k)
            except ValueError:
                idx = None
    if idx is None:
        rows = []
        for t in toks:
            p = (t.split("/") + ["", ""])[:3]
            rows.append([int(x) if x not in ("", "+", "-") else 0 for x in p])
        idx = np.array(rows, dtype=np.int64).reshape(m, 3)
    if idx.shape[1] < 3:
        idx = np.concatenate([idx, np.zeros((m, 3 - idx.shape[1]), np.int64)], axis=1)
    return counts, idx


def _map_file(tokens: List[str]) -> str:
    i = 0
    while i < len(tokens) and tokens[i].startswith("-") and tokens[i] in _MAP_OPTS:
        nargs = _MAP_OPTS[tokens[i]]
        i += 1
        taken = 0
        while taken < nargs and i < len(tokens):
            try:
                float(tokens[i])
            except ValueError:
                if tokens[i] in ("on", "off") or taken == 0:
                    i += 1
                break
            i += 1
            taken += 1
    return " ".join(tokens[i:]).strip().strip('"')


def _find_file(base_dir: str, ref: str) -> Optional[str]:
    """A file the OBJ or its .mtl names, inside the model's folder tree only (as glTF URIs): an absolute
    path or '..' out of the folder finds only a file of that name beside the model (any case)."""
    if not ref:
        return None
    from .gltf import local_ref
    ref = ref.replace("\\", "/")
    hit, _ = local_ref(base_dir, ref, url=False)
    if hit:
        return hit
    try:
        low = {f.lower(): f for f in os.listdir(base_dir)}
    except OSError:
        return None
    name = low.get(os.path.basename(ref).lower())
    return local_ref(base_dir, name, url=False)[0] if name else None


def _outside(base_dir: str, ref: str) -> bool:
    """Does ref point out of the model's folder (an absolute path, a scheme, '..' too far)?"""
    from .gltf import local_ref
    return local_ref(base_dir, str(ref).replace("\\", "/"), url=False)[1] == "outside"


def load_image_file(path: str) -> Optional[Tuple[bytes, str]]:
    """Read an image file; PNG/JPEG/WebP kept as-is, anything Pillow reads (tga, bmp, tif) becomes PNG."""
    try:
        with open(path, "rb") as fh:
            blob = fh.read()
    except OSError:
        return None
    mime = _sniff_mime(blob) or _MIME.get(os.path.splitext(path)[1].lower())
    if mime in ("image/png", "image/jpeg", "image/webp"):
        return blob, mime
    try:
        import io as _io
        from PIL import Image
        with Image.open(_io.BytesIO(blob)) as im:
            buf = _io.BytesIO()
            im.save(buf, format="PNG")
            return buf.getvalue(), "image/png"
    except Exception:
        return None


def _sniff_mime(blob: bytes) -> Optional[str]:
    if blob[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if blob[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if blob[:4] == b"RIFF" and blob[8:12] == b"WEBP":
        return "image/webp"
    return None


def parse_mtl(path: str) -> Dict[str, Dict[str, object]]:
    mats: Dict[str, Dict[str, object]] = {}
    cur: Optional[Dict[str, object]] = None
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return mats
    for raw in text.splitlines():
        t = raw.strip().split()
        if not t or t[0].startswith("#"):
            continue
        key = t[0]
        if key == "newmtl":
            name = " ".join(t[1:]) or "material"
            cur = mats.setdefault(name, {})
            continue
        if cur is None:
            continue
        try:
            if key in ("Kd", "Ke", "Ks", "Ka") and len(t) >= 2:
                vals = [float(x) for x in t[1:4]]
                cur[key] = (vals * 3)[:3] if len(vals) == 1 else (vals + [0, 0])[:3]
            elif key in ("d", "Tr", "Ns", "Pr", "Pm", "Ni") and len(t) >= 2:
                cur[key] = float(t[1])
            elif key.lower() in ("map_kd", "map_ke"):
                cur[key.lower()] = _map_file(t[1:])
        except ValueError:
            continue
    return mats


def _material_from_mtl(name: str, m: Dict[str, object], tex_key: Optional[str]) -> Material:
    kd = tuple(float(x) for x in m.get("Kd", (0.8, 0.8, 0.8)))
    alpha = float(m["d"]) if "d" in m else (1.0 - float(m["Tr"]) if "Tr" in m else 1.0)
    alpha = min(max(alpha, 0.0), 1.0)
    ke = tuple(float(x) for x in m.get("Ke", (0.0, 0.0, 0.0)))
    if "Pr" in m:
        rough = float(m["Pr"])
    elif "Ns" in m:
        rough = 1.0 - (max(float(m["Ns"]), 0.0) / 1000.0) ** 0.5
    else:
        rough = 0.5
    rough = min(max(rough, 0.0), 1.0)
    metal = min(max(float(m.get("Pm", 0.0)), 0.0), 1.0)
    glow = max(ke) if ke else 0.0
    if glow > 0:
        preset = "emissive"
    elif metal >= 0.5:
        preset = "chrome" if rough < 0.15 else "metal"
    elif alpha < 0.5:
        preset = "glass"
    elif rough < 0.35:
        preset = "glossy"
    else:
        preset = "matte"
    # Blender writes Ke = emission colour x strength: split it again (colour 0..1, strength >= 1)
    k = max(glow, 1.0)
    return Material(name=name, color=(kd[0], kd[1], kd[2], alpha), metallic=metal, roughness=rough,
                    emission=tuple(x / k for x in ke) if glow > 0 else (0.0, 0.0, 0.0),
                    emission_strength=k if glow > 0 else 0.0, preset=preset, texture=tex_key)


# --------------------------------------------------------------------------
# read
# --------------------------------------------------------------------------

def read_obj(path: str, name: Optional[str] = None, **_) -> Scene:
    base = os.path.basename(path)
    base_dir = os.path.dirname(os.path.abspath(path))
    with open(path, "rb") as fh:
        data = fh.read()
    if b"\x00" in data[:4096]:
        raise C3DError(f"{base} is not a text OBJ file (binary data). Re-export it as .obj")
    text = data.decode("utf-8", errors="replace")
    if "\\\n" in text or "\\\r\n" in text:
        text = text.replace("\\\r\n", " ").replace("\\\n", " ")
    lines = text.splitlines()
    if "\n " in text or "\n\t" in text or text[:1] in (" ", "\t"):
        lines = [ln.lstrip() for ln in lines]
    use_o = text.startswith(("o ", "o\t")) or "\no " in text or "\no\t" in text
    v_lines: List[str] = []
    vt_lines: List[str] = []
    vn_lines: List[str] = []
    f_lines: List[str] = []
    groups: List[str] = [""]
    g_vstart: List[int] = [0]                               # first 'v' index written under each group
    smooth: Dict[int, bool] = {}
    mats: List[str] = []
    mat_idx: Dict[str, int] = {}
    mtllibs: List[str] = []
    cur_g, cur_m = 0, -1
    segs: List[Tuple[int, int, int, int, int, int]] = []    # (first face, group, mat, nv, nvt, nvn)
    dirty = True
    n_lines = n_pts = 0
    for ln in lines:
        if not ln:
            continue
        c = ln[0]
        if c in "vfpl" and "#" in ln:                    # 'f 1 2 3  # comment': data lines only
            ln = ln.split("#", 1)[0].rstrip()
        if c == "v":
            c1 = ln[1:2]
            if c1 == " " or c1 == "\t":
                v_lines.append(ln)
                dirty = True
            elif c1 == "t":
                vt_lines.append(ln)
                dirty = True
            elif c1 == "n":
                vn_lines.append(ln)
                dirty = True
        elif c == "f":
            if ln[1:2] in (" ", "\t"):
                if dirty:
                    segs.append((len(f_lines), cur_g, cur_m, len(v_lines), len(vt_lines), len(vn_lines)))
                    dirty = False
                f_lines.append(ln)
        elif c == "#":
            continue
        elif (c == "o" and use_o) or (c == "g" and not use_o):
            if ln[1:2] in (" ", "\t", ""):
                groups.append(ln[1:].strip())
                g_vstart.append(len(v_lines))
                cur_g = len(groups) - 1
                dirty = True
        elif c == "u" and ln.startswith("usemtl"):
            nm = ln[6:].strip()
            if nm == NO_MTL:                          # (no material: what write_obj selects for such objects)
                cur_m = -1
            else:
                if nm not in mat_idx:
                    mat_idx[nm] = len(mats)
                    mats.append(nm)
                cur_m = mat_idx[nm]
            dirty = True
        elif c == "m" and ln.startswith("mtllib"):
            mtllibs.append(ln[6:].strip())
        elif c == "s" and ln[1:2] in (" ", "\t"):
            smooth[cur_g] = ln[1:].strip().lower() not in ("off", "0", "")
        elif c == "l" and ln[1:2] in (" ", "\t"):
            n_lines += 1
        elif c == "p" and ln[1:2] in (" ", "\t"):
            n_pts += 1
    notes: List[str] = []
    if not v_lines:
        raise C3DError(f"{base} has no vertices ('v' lines). Is it really an OBJ file?")
    V, VC = _vertex_block(v_lines)
    VT = _floats(vt_lines, 2)[0]
    VN = _floats(vn_lines, 3)[0]
    vc_lin = None
    if VC is not None:
        vc_lin = np.concatenate([srgb_to_linear(np.clip(np.nan_to_num(VC, nan=1.0), 0, 1)),
                                 np.ones((len(VC), 1), np.float32)], axis=1)
    # ---- materials
    sc = Scene()
    mtl_data: Dict[str, Dict[str, object]] = {}
    for lib in mtllibs:
        whole = _find_file(base_dir, lib)
        refs = [whole] if whole else [_find_file(base_dir, r) for r in lib.split()]
        found = [r for r in refs if r]
        for r in found:
            mtl_data.update(parse_mtl(r))
        if not found:
            notes.append(f"material file {lib} not found")
    mat_names: Dict[int, str] = {}

    def material_for(mi: int) -> str:
        if mi in mat_names:
            return mat_names[mi]
        raw_name = mats[mi]
        m = mtl_data.get(raw_name, {})
        tex_key = None
        ref = m.get("map_kd")
        if ref:
            p = _find_file(base_dir, str(ref))
            img = load_image_file(p) if p else None
            if img is not None:
                tex_key = cv.safe_name(os.path.splitext(os.path.basename(p))[0], "texture")
                k, j = tex_key, 2
                while k in sc.images and sc.images[k] != img:
                    k = f"{tex_key}{j}"
                    j += 1
                sc.images[k] = img
                tex_key = k
            elif _outside(base_dir, str(ref)):
                notes.append(f"texture {ref} is outside the model's folder (skipped): copy it beside the .obj")
            else:
                notes.append(f"texture {ref} not found (skipped)")
        nm = sc.unique_material_name(cv.safe_name(raw_name, "material"))
        sc.materials[nm] = _material_from_mtl(nm, m, tex_key)
        if raw_name not in mtl_data and mtllibs:
            notes.append(f"material {raw_name} not in the .mtl (grey used)")
        mat_names[mi] = nm
        return nm

    stem = os.path.splitext(base)[0]
    if not f_lines:
        pts = Points(positions=V @ cv.GLTF_TO_C3D.T,
                     colors=vc_lin)
        nm = cv.safe_name(name or next((g for g in groups if g), "") or stem, "points")
        sc.add(Obj(name=nm, kind="points", data=pts))
        if n_lines:
            notes.append(f"skipped {n_lines:,} line elements")
        sc.meta["io_notes"] = notes
        return sc
    counts, idx = _parse_corners(f_lines)
    nf = len(f_lines)
    # per-face state from the segments
    seg_first = np.array([s[0] for s in segs] + [nf], dtype=np.int64)
    seg_of_face = np.repeat(np.arange(len(segs)), np.diff(seg_first))
    seg_arr = np.array([s[1:] for s in segs], dtype=np.int64).reshape(-1, 5)
    face_state = seg_arr[seg_of_face]                     # group, mat, nv, nvt, nvn
    corner_state = np.repeat(face_state, counts, axis=0)
    for j, col in enumerate((2, 3, 4)):
        neg = idx[:, j] < 0
        if neg.any():
            idx[neg, j] = idx[neg, j] + corner_state[neg, col] + 1
    idx -= 1                                              # 0-based, missing -> -1
    nv, nvt, nvn = len(V), len(VT), len(VN)
    tris, face_of = cv.fan_triangulate(counts, np.arange(len(idx)))
    for j, cnt_ in ((1, nvt), (2, nvn)):                   # bad uv/normal refs: ignore them, keep the face
        idx[(idx[:, j] < -1) | (idx[:, j] >= cnt_), j] = -1
    tri_v = idx[tris, 0]
    bad = ((tri_v < 0) | (tri_v >= nv)).any(axis=1)
    bad |= (tri_v[:, 0] == tri_v[:, 1]) | (tri_v[:, 1] == tri_v[:, 2]) | (tri_v[:, 0] == tri_v[:, 2])
    if bad.any():
        notes.append(f"dropped {int(bad.sum()):,} bad triangles (indices out of range or repeated)")
        tris, face_of = tris[~bad], face_of[~bad]
    tri_group = face_state[face_of, 0]
    tri_mat = face_state[face_of, 1]
    used_groups = list(dict.fromkeys(tri_group.tolist()))
    big_key = float(nv) * (nvt + 1) * (nvn + 1) < 9e18
    n_geo = len(used_groups)
    for gi in used_groups:
        sel = tri_group == gi
        t = tris[sel]
        corners = idx[t.reshape(-1)]                       # (3T, 3)
        if big_key:
            key = (corners[:, 0] * (nvt + 1) + (corners[:, 1] + 1)) * (nvn + 1) + (corners[:, 2] + 1)
            _, first, inv = np.unique(key, return_index=True, return_inverse=True)
            uniq = corners[first]
        else:
            uniq, inv = np.unique(corners, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        pos = V[uniq[:, 0]] @ cv.GLTF_TO_C3D.T
        uv = None
        if nvt and (uniq[:, 1] >= 0).any():
            uv = np.where((uniq[:, 1] >= 0)[:, None], VT[np.clip(uniq[:, 1], 0, None)], 0.0)
        nrm = None
        if nvn and (uniq[:, 2] >= 0).all():
            nrm = VN[uniq[:, 2]] @ cv.GLTF_TO_C3D.T
            ln = np.linalg.norm(nrm, axis=1, keepdims=True)
            nrm = np.where(ln > 1e-12, nrm / np.where(ln > 1e-12, ln, 1.0), np.array([0.0, 0.0, 1.0]))
        col = vc_lin[uniq[:, 0]] if vc_lin is not None else None
        tm = tri_mat[sel]
        obj_mats: List[str] = []
        fm = None
        if (tm >= 0).any():
            local = {}
            for mi in dict.fromkeys(tm.tolist()):
                if mi < 0:
                    continue
                local[mi] = len(obj_mats)
                obj_mats.append(material_for(mi))
            if (tm < 0).any():
                local[-1] = len(obj_mats)
                if "default" not in sc.materials:
                    sc.materials["default"] = Material(name="default")
                obj_mats.append("default")
            lut = np.zeros(max(local) + 2, dtype=np.int32)
            for k_, v_ in local.items():
                lut[k_] = v_
            fm = lut[tm]
            if len(obj_mats) == 1:
                fm = None
        sm = smooth.get(int(gi), nrm is not None)
        mesh = Mesh(positions=pos, faces=inv.reshape(-1, 3), normals=nrm, colors=col, uvs=uv,
                    face_materials=fm, smooth=bool(sm))
        gname = groups[int(gi)] if int(gi) < len(groups) else ""
        if n_geo == 1 and (name or not gname or cv.is_generic_name(gname)):
            oname = cv.safe_name(name or stem, "mesh")
        else:
            oname = cv.safe_name(gname or stem, "mesh")
        sc.add(Obj(name=oname, kind="mesh", data=mesh, materials=obj_mats))
    # objects that only list vertices (point clouds written as OBJ): their vertices no face uses
    used = np.zeros(nv, dtype=bool)
    used[np.clip(idx[tris.reshape(-1), 0], 0, max(nv - 1, 0))] = True
    g_vend = g_vstart[1:] + [nv]
    faced = set(int(x) for x in used_groups)
    for gi in range(len(groups)):
        if gi in faced or g_vend[gi] <= g_vstart[gi]:
            continue
        vi = np.arange(g_vstart[gi], g_vend[gi])
        vi = vi[~used[vi]]
        if len(vi) == 0:
            continue
        pts = Points(positions=V[vi] @ cv.GLTF_TO_C3D.T,
                     colors=vc_lin[vi] if vc_lin is not None else None)
        sc.add(Obj(name=cv.safe_name(groups[gi] or stem, "points"), kind="points", data=pts))
    if n_lines:
        notes.append(f"skipped {n_lines:,} line elements")
    if n_pts:
        notes.append(f"skipped {n_pts:,} point elements")
    if notes:
        sc.meta["io_notes"] = notes
    return sc


# --------------------------------------------------------------------------
# write
# --------------------------------------------------------------------------

def _fmt_rows(fmt: str, arr: np.ndarray) -> str:
    if len(arr) == 0:
        return ""
    return (fmt * len(arr)) % tuple(np.asarray(arr, dtype=np.float64).reshape(-1).tolist())


def _fmt_int_rows(fmt: str, arr: np.ndarray) -> str:
    if len(arr) == 0:
        return ""
    return (fmt * len(arr)) % tuple(np.asarray(arr, dtype=np.int64).reshape(-1).tolist())


NO_MTL = "(null)"       # what an object without a material selects after one with a material (readers carry usemtl over
                         # 'o' lines; Blender's old exporter used this name; no Chimera3D material name has brackets)


def write_obj(scene: Scene, objs: List[Obj], stem: str, normals: Optional[bool] = None, **_) \
        -> Tuple[Dict[str, bytes], Dict]:
    g = cv.gather(scene, objs)
    if not (g["mesh"] or g["points"] or g["splats"]):
        raise C3DError("nothing to write: a .obj needs a mesh, points or splats")
    out: List[str] = ["# Chimera3D OBJ (Y up, meters)\n"]
    used_mats: List[str] = []
    mtl_names: Dict[str, str] = {}          # material name -> unique name in the .mtl ('a b' and 'a_b' differ)

    def mtl_name_for(raw: str) -> str:
        if raw not in mtl_names:
            base = cv.safe_name(raw, "material")
            nm, i, taken = base, 2, set(mtl_names.values())
            while nm in taken:
                nm, i = f"{base}{i}", i + 1
            mtl_names[raw] = nm
            used_mats.append(raw)
        return mtl_names[raw]
    voff = vtoff = vnoff = 0
    tris = verts = pts = 0
    cur_mtl: Optional[str] = None
    no_mtl = False
    mtl_name = stem + ".mtl"
    if any(o.materials for o, _ in g["mesh"]):
        out.append(f"mtllib {mtl_name}\n")
    for o, m in g["mesh"]:
        out.append(f"o {cv.safe_name(o.name)}\n")
        p = m.positions.astype(np.float64) @ cv.C3D_TO_GLTF.T
        # vertex colours only when a material shows them: OBJ viewers (three.js) multiply them into map_Kd
        if m.colors is not None and len(m.colors) == m.n_verts and cv.uses_vertex_colors(scene, o, m):
            srgb = _srgb01(m.colors)
            out.append(_fmt_rows("v %.6f %.6f %.6f %.4f %.4f %.4f\n", np.concatenate([np.nan_to_num(p), srgb], 1)))
        else:
            out.append(_fmt_rows("v %.6f %.6f %.6f\n", np.nan_to_num(p)))
        has_uv = m.uvs is not None and len(m.uvs) == m.n_verts
        if has_uv:
            out.append(_fmt_rows("vt %.6f %.6f\n", np.nan_to_num(m.uvs)))
        want_n = bool(normals) and m.n_faces > 0
        if want_n:
            nrm = (m.normals if m.normals is not None and len(m.normals) == m.n_verts else m.vertex_normals())
            out.append(_fmt_rows("vn %.4f %.4f %.4f\n", np.nan_to_num(nrm.astype(np.float64) @ cv.C3D_TO_GLTF.T)))
        out.append("s 1\n" if m.smooth else "s 0\n")
        f = m.faces.astype(np.int64)
        fm = m.face_materials if m.face_materials is not None and len(m.face_materials) == m.n_faces \
            else np.zeros(m.n_faces, np.int64)
        order = np.argsort(fm, kind="stable")
        f, fm = f[order], fm[order]
        bounds = np.flatnonzero(np.diff(fm)) + 1
        starts = np.concatenate([[0], bounds]) if len(f) else np.zeros(0, np.int64)
        ends = np.concatenate([bounds, [len(f)]]) if len(f) else np.zeros(0, np.int64)
        for a, b in zip(starts, ends):
            mi = int(fm[a])
            if o.materials:
                cur_mtl = mtl_name_for(o.materials[min(max(mi, 0), len(o.materials) - 1)])
                out.append(f"usemtl {cur_mtl}\n")
            elif cur_mtl not in (None, NO_MTL):       # (else these faces would take the object before's material)
                cur_mtl, no_mtl = NO_MTL, True
                out.append(f"usemtl {NO_MTL}\n")
            seg = f[a:b]
            vi = seg + 1 + voff
            if has_uv and want_n:
                arr = np.stack([vi, seg + 1 + vtoff, seg + 1 + vnoff], axis=2).reshape(len(seg), 9)
                out.append(_fmt_int_rows("f %d/%d/%d %d/%d/%d %d/%d/%d\n", arr))
            elif has_uv:
                arr = np.stack([vi, seg + 1 + vtoff], axis=2).reshape(len(seg), 6)
                out.append(_fmt_int_rows("f %d/%d %d/%d %d/%d\n", arr))
            elif want_n:
                arr = np.stack([vi, seg + 1 + vnoff], axis=2).reshape(len(seg), 6)
                out.append(_fmt_int_rows("f %d//%d %d//%d %d//%d\n", arr))
            else:
                out.append(_fmt_int_rows("f %d %d %d\n", vi))
        voff += m.n_verts
        vtoff += m.n_verts if has_uv else 0
        vnoff += m.n_verts if want_n else 0
        tris += m.n_faces
        verts += m.n_verts
    cloud = [(o, d) for o, d in g["points"]] + [(o, cv.splats_to_points(d)) for o, d in g["splats"]]
    for o, d in cloud:
        out.append(f"o {cv.safe_name(o.name)}\n")
        p = np.nan_to_num(d.positions.astype(np.float64) @ cv.C3D_TO_GLTF.T)
        if d.colors is not None:
            out.append(_fmt_rows("v %.6f %.6f %.6f %.4f %.4f %.4f\n", np.concatenate([p, _srgb01(d.colors)], 1)))
        else:
            out.append(_fmt_rows("v %.6f %.6f %.6f\n", p))
        pts += d.n_points
        voff += d.n_points
    files: Dict[str, bytes] = {stem + ".obj": "".join(out).encode("utf-8")}
    if used_mats:
        mtl: List[str] = ["# Chimera3D MTL (linear colours, like Blender)\n"]
        written_tex: Dict[str, str] = {}
        for mn in used_mats:
            mat = scene.materials.get(mn) or Material(name=mn)
            rgba = (list(mat.color) + [1.0] * 4)[:4]
            r, gg, b, a = (_fin(x, d) for x, d in zip(rgba, (0.8, 0.8, 0.8, 1.0)))
            em = np.nan_to_num(np.asarray(mat.emission, dtype=np.float64).reshape(-1)[:3], nan=0.0, posinf=0.0,
                               neginf=0.0) * max(_fin(mat.emission_strength, 0.0), 0.0)
            em = np.concatenate([em, np.zeros(3)])[:3]
            rough = min(max(_fin(mat.roughness, 0.5), 0.0), 1.0)
            metal = min(max(_fin(mat.metallic, 0.0), 0.0), 1.0)
            ns = (1.0 - rough) ** 2 * 1000.0
            mtl.append(f"\nnewmtl {mtl_names[mn]}\n")
            mtl.append(f"Kd {r:.6f} {gg:.6f} {b:.6f}\nd {min(max(a, 0.0), 1.0):.6f}\nNs {ns:.3f}\n")
            mtl.append(f"Ke {em[0]:.6f} {em[1]:.6f} {em[2]:.6f}\n")
            mtl.append(f"Pr {rough:.6f}\nPm {metal:.6f}\nillum 2\n")
            if mat.texture and mat.texture in scene.images:
                if mat.texture not in written_tex:
                    blob, mime = scene.images[mat.texture]
                    key = cv.safe_name(mat.texture, "texture")
                    fn = (key if key.startswith(stem + "_") else f"{stem}_{key}") + _EXT.get(mime, ".png")
                    if mime not in _EXT:
                        conv = _to_png(blob)
                        if conv is None:
                            continue
                        blob = conv
                    files[fn] = blob
                    written_tex[mat.texture] = fn
                mtl.append(f"map_Kd {written_tex[mat.texture]}\n")
        if no_mtl:                                # (a plain grey, like an object with no material)
            mtl.append(f"\nnewmtl {NO_MTL}\nKd 0.800000 0.800000 0.800000\nd 1.000000\nNs 250.000\n"
                       f"Ke 0.000000 0.000000 0.000000\nPr 0.500000\nPm 0.000000\nillum 2\n")
        files[mtl_name] = "".join(mtl).encode("utf-8")
    info = {"kind": "mesh" if g["mesh"] else "points", "verts": verts, "tris": tris, "points": pts,
            "textures": sum(1 for k in files if not k.endswith((".obj", ".mtl")))}
    return files, info


def _srgb01(linear_rgba: np.ndarray) -> np.ndarray:
    """LINEAR colours -> sRGB 0..1 for 'v x y z r g b' (NaN -> 0)."""
    c = np.nan_to_num(np.asarray(linear_rgba, dtype=np.float32)[:, :3], nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(linear_to_srgb(c), 0.0, 1.0)


def _fin(x, default: float = 0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return v if np.isfinite(v) else float(default)


def _to_png(blob: bytes) -> Optional[bytes]:
    try:
        import io as _io
        from PIL import Image
        with Image.open(_io.BytesIO(blob)) as im:
            buf = _io.BytesIO()
            im.save(buf, format="PNG")
            return buf.getvalue()
    except Exception:
        return None

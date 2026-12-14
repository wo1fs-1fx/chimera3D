"""Object transforms and object-level commands.

move rotate scale fit center ground upaxis face apply duplicate delete rename
hide show join separate array

Transforms change an object's location/rotation/scale (Euler XYZ degrees);
geometry stays in local space. Sizes, centres and the floor are measured in
world space. Every world-space operation is "left-multiply the world matrix,
then decompose back to location/rotation/scale"; when that cannot be written as
rotation+scale (non-uniform scale of a rotated object) the leftover shear is
baked into the geometry, so the result is always exact.
"""
from __future__ import annotations

import copy
import difflib
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import mesh_utils as mu
from ..registry import UNIT_WORDS, Arg, C3DError, Result, command, number
from ..scene import (Mesh, Obj, Points, Scene, Splats, euler_to_matrix3, fmt_num, quat_to_matrix3,
                     transform_normals, transform_points)

GEOM = ("mesh", "points", "splats")
ALL_WORDS = ("all", "*", "everything")
RESERVED = ("MX_", "MX ", "L_", "CAM_", "FX_", "AUDIO_CTRL")
MAX_PARTS = 200
MAX_ARRAY = 1000
MAX_ARRAY_TRIS = 10_000_000


# ============================================================== formatting

def num(x) -> str:
    """Compact number for model-facing text: 2 -> '2', 1.234 -> '1.23', 0.00042 -> '0.00042'."""
    x = float(x)
    if not math.isfinite(x):
        return "nan"
    ax = abs(x)
    if ax >= 100:
        nd = 0
    elif ax >= 10:
        nd = 1
    elif ax >= 0.1 or ax == 0:
        nd = 2
    else:
        nd = min(8, int(-math.floor(math.log10(ax))) + 2)
    return fmt_num(x, nd)


def vec(v) -> str:
    return ",".join(num(x) for x in v)


# ============================================================== numbers typed as text

LENGTH = ("mm", "cm", "m", "km")
_NUM_UNIT_RE = re.compile(r"^[-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:e[-+]?\d+)?\s*(\S*)$")


def unit_of(tok) -> Optional[str]:
    """The unit typed with one number, as registry.number reads it: '' (none), 'mm' 'cm' 'm' 'km', '%',
    'deg', 'x' (2x, x2), 's', 'k' ... or None when tok is not a number with a known unit."""
    t = str(tok).strip().lower().replace("×", "x").replace("º", "°")
    t = re.sub(r"(?<=\d)_(?=\d)", "", t)
    if t.startswith("x") and len(t) > 1:
        return "x" if _NUM_UNIT_RE.match(t[1:]) and not _NUM_UNIT_RE.match(t[1:]).group(1) else None
    m = _NUM_UNIT_RE.match(t)
    if not m:
        return None
    return UNIT_WORDS.get(m.group(1)) if m.group(1) else ""


def read_num(tok, units: Sequence[str] = ("",)) -> float:
    """One number typed as text, read by registry.number (decimal comma 0,5, thousands 20,000, 1e3, +2),
    only with one of these units ('' = a bare number; LENGTH units become metres). ValueError otherwise."""
    u = unit_of(tok)
    if u is None or u not in units:
        raise ValueError(tok)
    return number(tok, "float")


def num_tokens(text, glue: Sequence[str] = ()) -> List[str]:
    """Split typed text into words and numbers: on spaces, and on commas between numbers ('0,0,1'), but a
    lone decimal comma or thousands group stays one number ('0,5', '22,5', '20,000'). A unit word typed
    apart joins the bare number before it when its unit is in `glue` ('20 cm' -> '20cm')."""
    out: List[str] = []
    for t in str(text).split():
        parts = t.split(",")
        if len(parts) == 2 and all(parts) and unit_of(t) is not None:
            out.append(t)
        else:
            out += [p for p in parts if p]
    if not glue:
        return out
    joined: List[str] = []
    for t in out:
        u = UNIT_WORDS.get(t.lower())
        if joined and u in glue and unit_of(joined[-1]) == "":
            joined[-1] = joined[-1] + t
        else:
            joined.append(t)
    return joined


def size_str(b) -> str:
    if b is None:
        return "empty"
    return "x".join(num(d) for d in (b[1] - b[0])) + "m"


A_KIND = {"mesh": "a mesh", "points": "a point cloud", "splats": "a splat object", "light": "a light",
          "camera": "a camera", "empty": "an empty"}


def a_kind(kind: str) -> str:
    return A_KIND.get(kind, f"a {kind}")


def nice_kinds(kinds: Sequence[str]) -> str:
    words = {"mesh": "meshes", "points": "points", "splats": "splats", "light": "lights",
             "camera": "cameras", "empty": "empties"}
    k = [words.get(x, x) for x in kinds]
    return k[0] if len(k) == 1 else ", ".join(k[:-1]) + " and " + k[-1]


# ============================================================== selection / bounds

def is_all(name) -> bool:
    return name is not None and str(name).strip().lower() in ALL_WORDS


def resolve(scene: Scene, name, allow: Optional[Sequence[str]] = None,
            all_kinds: Sequence[str] = GEOM, verb: str = "this") -> List[Obj]:
    """Objects for an 'obj' argument: one name, or 'all' (= every object of all_kinds)."""
    if is_all(name):
        pool = [o for o in scene.objects.values() if o.kind in all_kinds]
        if not pool:
            raise C3DError(f"no {nice_kinds(all_kinds)} in the scene. Add or import one first")
        return pool
    if name is None or not str(name).strip():
        return [scene.get(None, all_kinds)]
    o = scene.get(str(name))
    if allow and o.kind not in allow:      # what it is, which objects fit, and denoise for stray points
        raise scene.kind_error(o, allow, "" if verb == "this" else verb)
    return [o]


def label(objs: List[Obj], name) -> str:
    if is_all(name) or len(objs) > 1:
        return f"all ({len(objs)} objects)" if len(objs) != 1 else objs[0].name
    return objs[0].name


def world_points(scene: Scene, o: Obj) -> Optional[np.ndarray]:
    """World-space points in float64 (scene.world_positions rounds to float32, which shows up
    as noise like 'center -0.00000006' after an exact move)."""
    if o.kind in GEOM:
        if o.data is None or not len(o.data.positions):
            return None
        m = scene.world_matrix(o)
        p = np.asarray(o.data.positions, dtype=np.float64).reshape(-1, 3)
        return p @ m[:3, :3].T + m[:3, 3]
    if o.kind in ("light", "camera", "empty"):
        return scene.world_matrix(o)[:3, 3][None, :].copy()
    return None


def world_bounds(scene: Scene, objs: Sequence[Obj]):
    """World-space (min, max) of the objects' finite points, or None."""
    lo = hi = None
    for o in objs:
        wp = world_points(scene, o)
        if wp is None:
            continue
        b = mu.bbox(wp)
        if b is None:
            continue
        lo = b[0] if lo is None else np.minimum(lo, b[0])
        hi = b[1] if hi is None else np.maximum(hi, b[1])
    return None if lo is None else (lo, hi)


def need_bounds(scene: Scene, objs: Sequence[Obj], name) -> Tuple[np.ndarray, np.ndarray]:
    b = world_bounds(scene, objs)
    if b is None:
        raise C3DError(f"{label(list(objs), name)} has no points to measure (empty geometry)")
    return b


GROUND_SHARE = 0.01      # standing on the floor: bottom within 1% of the height of z=0 ...
GROUND_MIN = 0.003       # ... or within 3 mm (photo meshes stand 3 mm up, imports sink a few mm)
NEAR_SHARE = 0.05        # near the floor (fit/scale/center keep it there): within 5% of the height


def _floor_tol(b, share: float) -> float:
    h = float(b[1][2] - b[0][2])
    return max(GROUND_MIN, share * h) if math.isfinite(h) else GROUND_MIN


def is_grounded(b) -> bool:
    """The bounds (min, max) stand on the floor: the bottom is within 1% of the height (3 mm at least)
    of z=0. Rotations put such an object back on the floor exactly."""
    if b is None:
        return False
    return abs(float(b[0][2])) <= _floor_tol(b, GROUND_SHARE)


def near_floor(b) -> bool:
    """The bottom is within 5% of the height (3 mm at least) of z=0, under or over it: a model resting on
    the floor (a lumpy rock sinks a little into it). fit, scale and center keep it there."""
    if b is None:
        return False
    return abs(float(b[0][2])) <= _floor_tol(b, NEAR_SHARE)


def world_scale(scene: Scene, o: Obj) -> float:
    """Average linear scale of an object's world matrix (to turn metres into local units)."""
    a = scene.world_matrix(o)[:3, :3]
    d = abs(float(np.linalg.det(a))) ** (1.0 / 3.0)
    return d if d > 1e-12 and math.isfinite(d) else 1.0


def safe_name(base: str) -> str:
    """A name derived from another one, never starting with a prefix Mixxer reserves."""
    s = (base or "object").strip().replace(" ", "_") or "object"
    for p in RESERVED:
        if s.upper().startswith(p.upper()):
            return "c3d_" + (s[len(p):] or "obj")
    return s


def check_name(new: str, what: str = "name") -> str:
    """A new object name as the scene keeps it (scene.clean_name: letters, digits, _ . -); errors for an empty
    name, 'all', a number or a name Mixxer reserves."""
    from ..scene import clean_name
    if not (new or "").strip():
        raise C3DError(f"{what} is empty. Example: rename rock boulder")
    s = clean_name(new, "")
    if not s:
        raise C3DError(f"'{new}' has no letters or digits. use letters, digits, _ . -, like: rename rock boulder")
    if s.lower() in ALL_WORDS:
        raise C3DError(f"'{s}' is reserved (it means every object). Pick another {what}, like {s}_1")
    if s.lower() in ("and", "with"):
        raise C3DError(f"'{s}' is a word commands skip between names (delete a and b). Pick another {what}, "
                       f"like {s}_1")
    if re.fullmatch(r"[-+]?[\d.,%]+[a-z]{0,2}", s.lower()):
        raise C3DError(f"'{s}' looks like a number; a {what} needs a letter. Example: rename rock rock2")
    for p in RESERVED:
        if s.upper().startswith(p.upper()):
            raise C3DError(f"names starting with {p.strip()} are reserved by Mixxer. Pick another {what}, like c3d_{s[len(p):] or 'obj'}")
    return s


# ============================================================== matrices

def mat_t(v) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = np.asarray(v, dtype=np.float64)
    return m


def mat_l(a) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = np.asarray(a, dtype=np.float64)
    return m


def about(pivot, a) -> np.ndarray:
    """4x4: linear map a applied around a world point."""
    p = np.asarray(pivot, dtype=np.float64)
    return mat_t(p) @ mat_l(a) @ mat_t(-p)


def axis_angle(axis, degrees: float) -> np.ndarray:
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    t = math.radians(degrees)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    r = np.eye(3) + math.sin(t) * kx + (1 - math.cos(t)) * (kx @ kx)
    r[np.abs(r) < 1e-15] = 0.0
    return r


AXES = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}


def decompose(a) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """3x3 -> (rotation R, scale s, shear K or None) with a = R @ diag(s) (@ K when sheared).
    A reflection becomes a negative scale on the axis that leaves the simplest rotation
    (a z mirror reads 'scale 1,1,-1', not 'rot 180,0,180 scale -1,1,1'). With shear:
    a = R @ K (polar), s = 1. A singular map (a zero scale) is never returned as a shear:
    baking it would flatten the geometry for good."""
    a = np.asarray(a, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise C3DError("the transform became invalid (NaN). Use undo")
    s = np.linalg.norm(a, axis=0)
    if np.all(s > 1e-300):
        r = a / s
        if np.linalg.det(r) < 0:
            k = int(np.argmin(np.diag(r)))
            r[:, k] = -r[:, k]
            s = s.copy()
            s[k] = -s[k]
        if np.abs(r.T @ r - np.eye(3)).max() < 1e-6:
            return r, s, None
    w, sv, vt = np.linalg.svd(a)
    u = w @ vt
    if np.linalg.det(u) < 0:
        w = w.copy()
        sv = sv.copy()
        w[:, 2] = -w[:, 2]
        sv[2] = -sv[2]
        u = w @ vt
    if not sv.any() or np.abs(sv).min() <= 1e-12 * np.abs(sv).max():
        return u, np.diag(u.T @ a).copy(), None      # (near) zero scale: keep the geometry, drop the shear
    k = vt.T @ np.diag(sv) @ vt
    return u, np.ones(3), k


def _clean(v, nd: int = 9) -> Tuple[float, float, float]:
    out = []
    for x in v:
        x = round(float(x), nd)
        out.append(0.0 if abs(x) < 10 ** -nd else x + 0.0)
    return (out[0], out[1], out[2])


def _clean_scale(v) -> Tuple[float, float, float]:
    """Scales keep 12 significant digits: a fixed number of decimals would round a tiny
    scale (0.001 x 0.001 x 0.001 x 0.001) to 0 and the next transform would flatten the mesh."""
    out = [float(f"{float(x):.12g}") + 0.0 for x in v]
    return (out[0], out[1], out[2])


def euler_xyz(r) -> Tuple[float, float, float]:
    """3x3 rotation -> Euler XYZ degrees (R = Rz @ Ry @ Rx). Exact up to rounding even a hair
    from gimbal lock (scene.matrix3_to_euler switches formulas at |sin y| > 0.999999 and is
    then off by up to 0.1 degree)."""
    m = np.asarray(r, dtype=np.float64)
    cy = math.hypot(m[0, 0], m[1, 0])
    y = math.atan2(-m[2, 0], cy)
    if cy > 1e-12:
        x = math.atan2(m[2, 1], m[2, 2])
        z = math.atan2(m[1, 0], m[0, 0])
    else:                                   # exactly at gimbal lock: z folds into x
        x = math.atan2(-m[1, 2], m[1, 1])
        z = 0.0
    return (math.degrees(x), math.degrees(y), math.degrees(z))


def _clean_euler(r) -> Tuple[float, float, float]:
    out = []
    for x in euler_xyz(r):
        x = round(float(x), 6)
        if abs(x) < 1e-6:
            x = 0.0
        if x <= -180.0 + 1e-6:
            x = 180.0
        out.append(x + 0.0)
    return (out[0], out[1], out[2])


def children(scene: Scene, o: Obj) -> List[Obj]:
    return [c for c in scene.objects.values() if c.parent == o.name]


def set_local(scene: Scene, o: Obj, m: np.ndarray, _seen: Optional[set] = None) -> None:
    """Give an object this local 4x4 matrix. A shear is baked into its geometry; a light, camera or empty cannot hold
    one, so its children take what it leaves out (they stay where the matrix puts them)."""
    r, s, k = decompose(m[:3, :3])
    carry = None
    if k is not None:
        if o.kind in GEOM and o.data is not None:
            bake_linear(o, mat_l(k))
            _carry_front(o, k)
            carry = k
        else:
            s = np.linalg.norm(m[:3, :3], axis=0)
    o.location = _clean(m[:3, 3])
    o.rotation = _clean_euler(r)
    o.scale = _clean_scale(s)
    if k is not None and carry is None:
        try:
            carry = np.linalg.solve(o.local_matrix()[:3, :3], m[:3, :3])
        except np.linalg.LinAlgError:
            carry = None
    if carry is not None:
        seen = (_seen or set()) | {o.name}
        for c in children(scene, o):
            if c.name not in seen:
                set_local(scene, c, mat_l(carry) @ c.local_matrix(), seen)


def set_world(scene: Scene, o: Obj, w: np.ndarray) -> None:
    if o.parent and o.parent in scene.objects and o.parent != o.name:
        p = scene.world_matrix(o.parent)
        try:
            m = np.linalg.solve(p, w)
        except np.linalg.LinAlgError:
            # a flat parent (a scale of 0): keep the part of the old local matrix the parent flattens away, change only
            # what shows (pinv alone would zero the child's own scale and place along that axis)
            l = o.local_matrix()
            pp = np.linalg.pinv(p[:3, :3])
            m = l.copy()
            m[:3, :3] = l[:3, :3] + pp @ (w[:3, :3] - p[:3, :3] @ l[:3, :3])
            m[:3, 3] = l[:3, 3] + pp @ (w[:3, 3] - p[:3, :3] @ l[:3, 3] - p[:3, 3])
    else:
        m = w
    set_local(scene, o, m)


def top_level(scene: Scene, objs: Sequence[Obj]) -> List[Obj]:
    """Drop objects whose parent (or grand-parent...) is also in the list (they follow it)."""
    names = {o.name for o in objs}
    out = []
    for o in objs:
        p, seen, inside = o.parent, set(), False
        while p and p in scene.objects and p not in seen:
            if p in names:
                inside = True
                break
            seen.add(p)
            p = scene.objects[p].parent
        if not inside:
            out.append(o)
    return out


def transform_objects(scene: Scene, objs: Sequence[Obj], m: np.ndarray) -> None:
    """Apply a world-space 4x4 to the objects (children follow their parents)."""
    for o in top_level(scene, objs):
        set_world(scene, o, m @ scene.world_matrix(o))


def regrounded(scene: Scene, objs: Sequence[Obj], was_grounded: bool) -> bool:
    """After a rotation: put a group that stood on the floor back on it."""
    if not was_grounded:
        return False
    b = world_bounds(scene, objs)
    if b is None or abs(float(b[0][2])) < 1e-9:
        return False
    transform_objects(scene, objs, mat_t((0.0, 0.0, -float(b[0][2]))))
    return True


# ============================================================== baking geometry

def mesh_transformed(mesh: Mesh, m: np.ndarray) -> Mesh:
    """A copy of mesh with a 4x4 baked in (normals too; winding flips for mirror maps)."""
    a = m[:3, :3]
    det = float(np.linalg.det(a))
    pos = transform_points(m, mesh.positions) if mesh.n_verts else mesh.positions.copy()
    attrs = {k: v.copy() for k, v in mu.vertex_attrs(mesh).items()}
    if "normals" in attrs:
        if abs(det) > 1e-300 and math.isfinite(det):
            attrs["normals"] = transform_normals(m, attrs["normals"])
        else:
            del attrs["normals"]
    faces = mesh.faces[:, [0, 2, 1]] if det < 0 else mesh.faces.copy()
    fm = mu.face_mats(mesh)
    out = mu.make_mesh(mesh, pos, faces, attrs, None if fm is None else fm.copy())
    if mesh.normals is not None and out.normals is None and out.n_faces:
        out.normals = mu.vertex_normals(out.positions, out.faces)
    return out


def points_transformed(pts: Points, m: np.ndarray) -> Points:
    """Points with a 4x4 baked in. Radii and point_size grow with the object's average scale,
    as the point renderer and io.convert.bake_points read them, so a cloud looks the same
    after apply/join."""
    pos = transform_points(m, pts.positions) if pts.n_points else pts.positions.copy()
    det = float(np.linalg.det(m[:3, :3]))
    k = abs(det) ** (1.0 / 3.0) if math.isfinite(det) and abs(det) > 1e-300 else 1.0
    nrm = None
    if pts.normals is not None and len(pts.normals) == pts.n_points:
        nrm = transform_normals(m, pts.normals) if abs(det) > 1e-300 else None
    radii = None if pts.radii is None else (pts.radii.astype(np.float64) * k).astype(np.float32)
    return Points(positions=pos, colors=None if pts.colors is None else pts.colors.copy(), normals=nrm,
                  radii=radii, point_size=float(pts.point_size) * k)


def quat_mul(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)


def mat2quat(m) -> np.ndarray:
    """(N,3,3) rotation matrices -> (N,4) unit quaternions (w,x,y,z), vectorized."""
    m = np.asarray(m, dtype=np.float64).reshape(-1, 3, 3)
    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    tr = m00 + m11 + m22
    cands = np.stack([tr, m00, m11, m22], axis=1)
    pick = np.argmax(cands, axis=1)
    q = np.empty((len(m), 4))
    s0 = np.sqrt(np.maximum(tr + 1.0, 1e-30)) * 2
    s1 = np.sqrt(np.maximum(1.0 + m00 - m11 - m22, 1e-30)) * 2
    s2 = np.sqrt(np.maximum(1.0 + m11 - m00 - m22, 1e-30)) * 2
    s3 = np.sqrt(np.maximum(1.0 + m22 - m00 - m11, 1e-30)) * 2
    q0 = np.stack([0.25 * s0, (m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0], axis=1)
    q1 = np.stack([(m21 - m12) / s1, 0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1], axis=1)
    q2 = np.stack([(m02 - m20) / s2, (m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2], axis=1)
    q3 = np.stack([(m10 - m01) / s3, (m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3], axis=1)
    for k, qk in enumerate((q0, q1, q2, q3)):
        sel = pick == k
        q[sel] = qk[sel]
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-300)
    q[q[:, 0] < 0] *= -1
    return q


def _sh_basis(d: np.ndarray) -> np.ndarray:
    """(S,3) unit directions -> (S,15) real SH bands 1..3 in the 3DGS (graphdeco eval_sh) order."""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    xx, yy, zz = x * x, y * y, z * z
    c1, c2, c3 = 0.4886025119029199, 1.0925484305920792, 0.5900435899266435
    return np.stack([
        -c1 * y, c1 * z, -c1 * x,
        c2 * x * y, -c2 * y * z, 0.31539156525252005 * (2 * zz - xx - yy), -c2 * x * z,
        0.5462742152960396 * (xx - yy),
        -c3 * y * (3 * xx - yy), 2.890611442640554 * x * y * z, -0.4570457994644658 * y * (4 * zz - xx - yy),
        0.3731763325901154 * z * (2 * zz - 3 * xx - 3 * yy), -0.4570457994644658 * x * (4 * zz - xx - yy),
        1.445305721320277 * z * (xx - yy), -c3 * x * (xx - 3 * yy)], axis=1)


def rotate_sh(sh_rest, q) -> Optional[np.ndarray]:
    """Re-express (N,K,3) SH coefficients (bands 1..3) after an orthogonal map q (3x3) is baked
    in: new(d) = old(q^T d), so a splat's view-dependent colour stays the same in the world.
    Each band maps onto itself; its K x K matrix is fitted on fixed sample directions."""
    if sh_rest is None:
        return None
    sh = np.asarray(sh_rest)
    q = np.asarray(q, dtype=np.float64)
    if sh.ndim != 3 or sh.shape[1] < 3 or sh.shape[2] != 3 or np.allclose(q, np.eye(3), atol=1e-12):
        return sh_rest.copy()
    d = np.random.default_rng(12345).normal(size=(96, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    b, b_q = _sh_basis(d), _sh_basis(d @ q)        # rows of b_q: Y(q^T d)
    out = sh.astype(np.float64)
    src = out.copy()
    for lo, hi in ((0, 3), (3, 8), (8, 15)):
        if hi > sh.shape[1]:
            break
        mband = np.linalg.lstsq(b[:, lo:hi], b_q[:, lo:hi], rcond=None)[0]
        out[:, lo:hi, :] = np.einsum("ij,njc->nic", mband, src[:, lo:hi, :])
    return out.astype(np.float32)


def splats_transformed(spl: Splats, m: np.ndarray, chunk: int = 200_000) -> Splats:
    """Splats with a 4x4 baked in: centres move, each Gaussian's covariance becomes
    A S A^T (fast path for rotation + uniform scale), and view-dependent colour (sh_rest)
    is turned with the rotation part of A."""
    a = np.asarray(m[:3, :3], dtype=np.float64)
    pos = transform_points(m, spl.positions) if spl.n_splats else spl.positions.copy()
    det = float(np.linalg.det(a))
    sc = abs(det) ** (1.0 / 3.0)
    scales = spl.scales.astype(np.float64)
    rots = spl.rotations.astype(np.float64)
    if spl.n_splats and det > 0 and np.allclose(a.T @ a, sc * sc * np.eye(3), atol=1e-6 * sc * sc):
        q = mat2quat((a / sc)[None])[0]
        rots = quat_mul(q[None, :], rots)
        rots /= np.maximum(np.linalg.norm(rots, axis=1, keepdims=True), 1e-300)
        scales = scales * sc
    elif spl.n_splats:
        new_s = np.empty_like(scales)
        new_q = np.empty_like(rots)
        for i in range(0, spl.n_splats, chunk):
            r = quat_to_matrix3(rots[i:i + chunk]).reshape(-1, 3, 3)
            s2 = scales[i:i + chunk] ** 2
            cov = np.einsum("nij,nj,nkj->nik", r, s2, r)
            cov = np.einsum("ij,njk,lk->nil", a, cov, a)
            w, v = np.linalg.eigh(cov)
            neg = np.linalg.det(v) < 0
            v[neg, :, 0] *= -1
            new_s[i:i + chunk] = np.sqrt(np.maximum(w, 0.0))
            new_q[i:i + chunk] = mat2quat(v)
        scales, rots = new_s, new_q
    sh = None
    if spl.sh_rest is not None:
        sh = spl.sh_rest.copy()
        if spl.n_splats and math.isfinite(det) and abs(det) > 1e-300:
            w_, _, vt_ = np.linalg.svd(a)
            sh = rotate_sh(spl.sh_rest, w_ @ vt_)      # orthogonal part (a mirror included)
    return Splats(positions=pos, scales=scales.astype(np.float32), rotations=rots.astype(np.float32),
                  colors=spl.colors.copy(), opacities=spl.opacities.copy(), sh_rest=sh)


def data_transformed(o: Obj, m: np.ndarray):
    if o.kind == "mesh":
        return mesh_transformed(o.data, m)
    if o.kind == "points":
        return points_transformed(o.data, m)
    if o.kind == "splats":
        return splats_transformed(o.data, m)
    return o.data


def bake_linear(o: Obj, m: np.ndarray) -> None:
    if o.kind in GEOM and o.data is not None:
        o.data = data_transformed(o, m)


def bake_object(scene: Scene, o: Obj) -> bool:
    """Bake the object's own location/rotation/scale into its geometry (children keep
    their place). Returns False when it already had none."""
    m = o.local_matrix()
    if np.allclose(m, np.eye(4), atol=1e-12):
        return False
    o.data = data_transformed(o, m)
    _carry_front(o, m)
    o.location, o.rotation, o.scale = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    for c in children(scene, o):
        set_local(scene, c, m @ c.local_matrix())
    return True


def detach_children(scene: Scene, o: Obj) -> None:
    """Before removing o: its children keep their world placement."""
    for c in children(scene, o):
        w = scene.world_matrix(c)
        c.parent = o.parent if (o.parent and o.parent in scene.objects) else None
        set_world(scene, c, w)


def depth(scene: Scene, o: Obj) -> int:
    d, p, seen = 0, o.parent, set()
    while p and p in scene.objects and p not in seen:
        seen.add(p)
        d += 1
        p = scene.objects[p].parent
    return d


# ============================================================== move / rotate / scale

OBJ_ARG = Arg("obj", "obj", "object name, or all", kinds=GEOM)

_DIRS = {"up": (0, 0, 1), "down": (0, 0, -1), "left": (-1, 0, 0), "right": (1, 0, 0),
         "forward": (0, -1, 0), "forwards": (0, -1, 0), "front": (0, -1, 0), "toward": (0, -1, 0),
         "back": (0, 1, 0), "backward": (0, 1, 0), "backwards": (0, 1, 0), "away": (0, 1, 0),
         "x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1), "+x": (1, 0, 0), "+y": (0, 1, 0), "+z": (0, 0, 1),
         "-x": (-1, 0, 0), "-y": (0, -1, 0), "-z": (0, 0, -1)}


def _metres(tok: str) -> float:
    """A length: a bare number (metres) or with mm/cm/m/km; '0,5' is a decimal comma."""
    return read_num(tok, ("",) + LENGTH)


def _plain(text) -> str:
    """Lower-case, with brackets and '=' / ':' turned into spaces: '(0, 0, 1)' and 'x:1' read like '0 0 1', 'x 1'."""
    s = str(text).strip().lower()
    for ch in "()[]{}=:":
        s = s.replace(ch, " ")
    return s


def split_target(text) -> Tuple[Optional[str], Optional[str]]:
    """'to 0,0,1' / 'at 0 0 1' / 'origin' -> (None, '0,0,1'); anything else -> (text, None)."""
    toks = _plain(text).split()
    if toks and toks[0] in ("to", "at", "--to", "onto"):
        rest = " ".join(toks[1:])
        return None, ("0,0,0" if rest in ("origin", "the origin", "center", "centre", "zero", "0") else rest)
    if toks in (["origin"], ["to", "origin"], ["the", "origin"]):
        return None, "0,0,0"
    return text, None


def parse_point(text, name: str = "rock") -> np.ndarray:
    """Three numbers (metres, cm/mm allowed) -> a point."""
    toks = num_tokens(_plain(text), glue=LENGTH)
    try:
        vals = [_metres(t) for t in toks]
    except ValueError:
        vals = []
    if len(vals) != 3:
        raise C3DError(f"move: a point needs 3 numbers, like 'move {name} to 0,0,0' (the center goes there)")
    return np.asarray(vals, dtype=np.float64)


def own_name(scene: Scene, name) -> Tuple[object, Optional[str]]:
    """In a one-object scene a typo of that object's name ('move rokc 0,0,1') still means it. The parser
    hands a near-miss name over as the object (it used to land in the free text, see drop_own_name)
    -> (the name to use, a note like "read 'rokc' as 'rock'" or None)."""
    if name is None or is_all(name) or not str(name).strip():
        return name, None
    n = str(name).strip()
    if n in scene.objects or n.lower() in {k.lower() for k in scene.objects}:
        return name, None
    geo = [o for o in scene.objects.values() if o.kind in GEOM]
    if len(geo) == 1 and difflib.SequenceMatcher(None, n.lower(), geo[0].name.lower()).ratio() >= 0.6:
        return geo[0].name, f"read '{n}' as '{geo[0].name}'"
    return name, None


def with_note(msg: str, note: Optional[str]) -> str:
    return f"{msg}\n({note})" if note else msg


def drop_own_name(text, o: Obj, scene: Scene):
    """In a one-object scene the parser skips an unknown first word ('move rokc 0,0,1') and it lands
    in the free-text argument. When that word is close to the object's own name, drop it."""
    if text is None or sum(1 for x in scene.objects.values() if x.kind in GEOM) != 1:
        return text
    toks = str(text).split()
    if len(toks) < 2:
        return text
    t = toks[0].lower()
    if t in _known_words() or re.fullmatch(r"[-+]?[xyz]?[-+]?[\d.,%]*[a-z]{0,2}", t):
        return text
    if difflib.SequenceMatcher(None, t, o.name.lower()).ratio() >= 0.6:
        return " ".join(toks[1:])
    return text


def parse_offset(text: str, name: str = "rock") -> np.ndarray:
    """'0,0,1' / '0 0 1' / 'up 0.5' / 'z 1' / 'x=1 z=2' / 'left 20cm up 1' -> metres (x,y,z)."""
    s = _plain(text)
    toks = [t for t in num_tokens(s, glue=LENGTH) if t not in ("by", "and", "then", "move")]
    bad = C3DError(f"move: can't read '{str(text).strip()}'. Use metres x,y,z like 'move {name} 0,0,1', "
                   f"a direction like 'move {name} up 0.5', or a point: 'move {name} to 0,0,0'")
    nums = []
    for t in toks:
        try:
            nums.append(_metres(t))
        except ValueError:
            nums = None
            break
    if nums is not None:
        if len(nums) == 3:
            return np.asarray(nums, dtype=np.float64)
        if len(nums) == 1:
            raise C3DError(f"move: {num(nums[0])}m along which way? Use x,y,z like 'move {name} 0,0,{num(nums[0])}' "
                           f"or 'move {name} up {num(nums[0])}'")
        raise bad
    out = np.zeros(3)
    i = 0
    while i < len(toks):
        t = toks[i]
        if t in _DIRS:
            if i + 1 >= len(toks):
                raise C3DError(f"move: how far {t}? Like 'move {name} {t} 0.5' (metres)")
            try:
                amt = _metres(toks[i + 1])
            except ValueError:
                raise bad
            out += amt * np.asarray(_DIRS[t], dtype=np.float64)
            i += 2
            continue
        try:                                        # '2 up' (amount first)
            amt = _metres(t)
        except ValueError:
            raise bad
        if i + 1 < len(toks) and toks[i + 1] in _DIRS:
            out += amt * np.asarray(_DIRS[toks[i + 1]], dtype=np.float64)
            i += 2
            continue
        raise bad
    return out


@command("move", group="edit", summary="move by x,y,z, or --to x,y,z (its centre), or --onto obj",
         args=[OBJ_ARG,
               Arg("offset", "text", "metres x,y,z (z is up), or a direction: up 0.5, left 2", default=None),
               Arg("to", "vec3", "put the center at this point instead", default=None, flag=True),
               Arg("onto", "str", "stand it on top of this object, centred on it", default=None, flag=True,
                   show="[--onto obj]")],
         example="move rock 0,0,1", aliases=["translate"])
@mu.quiet
def move_cmd(scene: Scene, obj, offset=None, to=None, onto=None):
    obj, typo = own_name(scene, obj)
    objs = resolve(scene, obj, all_kinds=GEOM)
    if offset is not None and not str(offset).strip():
        offset = None
    if offset is not None and onto is None:
        # 'move middle onto bottom', 'move lid on top of box': an object to stand it on
        m = re.match(r"^(?:onto|on\s+top\s+of|on\s+to|on)\s+(?:the\s+)?(\S+)$", _plain(offset).strip(), re.I)
        if m and m.group(1).lower() in {k.lower() for k in scene.objects}:
            onto, offset = m.group(1), None
    if onto is not None:
        if offset is not None or to is not None:
            raise C3DError(f"move: give --onto alone, like 'move {objs[0].name} --onto table' (it stands "
                           f"{objs[0].name} on top of table, centred), or a point or metres without it")
        base = scene.get(str(onto), GEOM)
        if any(o.name == base.name for o in objs):
            raise C3DError(f"move: {base.name} can not stand on itself. name another object to stand it on")
        bb, b = world_bounds(scene, [base]), world_bounds(scene, objs)
        if bb is None or b is None:
            raise C3DError(f"move: {base.name if bb is None else objs[0].name} has no geometry to stand on")
        delta = np.array([(bb[0][0] + bb[1][0]) / 2 - (b[0][0] + b[1][0]) / 2,
                          (bb[0][1] + bb[1][1]) / 2 - (b[0][1] + b[1][1]) / 2, bb[1][2] - b[0][2]])
        transform_objects(scene, objs, mat_t(delta))
        b2 = world_bounds(scene, objs)
        c1 = (b2[0] + b2[1]) / 2
        msg = with_note(f"move {label(objs, obj)}: on top of {base.name}, centred (bottom z={b2[0][2]:.2f}, "
                        f"top z={b2[1][2]:.2f}, center {vec(c1)})", typo)
        return Result(msg, data={"center": [float(x) for x in c1], "moved": [float(x) for x in delta],
                                 "onto": base.name}, changed=bool(np.any(np.abs(delta) > 1e-12)))
    if offset is not None:
        offset, target = split_target(drop_own_name(offset, objs[0], scene))   # 'move rock to 0,0,0' = --to
        if target is not None:
            if to is not None:
                raise C3DError(f"move: give the point once, like 'move {objs[0].name} to 0,0,0'")
            to = tuple(parse_point(target, objs[0].name))
    if offset is None and to is None:
        raise C3DError(f"move: give metres, like 'move {objs[0].name} 0,0,1', or a point: "
                       f"'move {objs[0].name} to 0,0,0'")
    b = world_bounds(scene, objs)
    if b is None:
        c0 = scene.world_matrix(objs[0])[:3, 3].copy()
    else:
        c0 = (b[0] + b[1]) / 2
    delta = np.zeros(3)
    if to is not None:
        delta += np.asarray(to, dtype=np.float64) - c0
    if offset is not None:
        delta += parse_offset(offset, objs[0].name)
    if not np.all(np.isfinite(delta)):
        raise C3DError("move: the numbers must be finite, like 0,0,1")
    transform_objects(scene, objs, mat_t(delta))
    b2 = world_bounds(scene, objs)
    c1 = c0 + delta if b2 is None else (b2[0] + b2[1]) / 2
    msg = f"move {label(objs, obj)}: center {vec(c1)} (moved {vec(delta)})"
    if b2 is not None:
        # the height it spans: a centre put where a bottom was meant (or a move by where it should go) shows here
        msg += f", bottom z={b2[0][2] + 0.0:.2f} top z={b2[1][2] + 0.0:.2f}"
        if b is not None and b[0][2] >= -0.005 and b2[0][2] < -0.005:
            msg += (f"; now {-b2[0][2]:.2f}m under the floor: 'ground {objs[0].name if len(objs) == 1 else obj}' "
                    f"stands it on the floor")
    msg = with_note(msg, typo)
    return Result(msg, data={"center": [float(x) for x in c1], "moved": [float(x) for x in delta]},
                  changed=bool(np.any(np.abs(delta) > 1e-12)))


_ROT_SOFT = ("turn", "spin", "yaw", "heading", "vertical", "up")     # = z unless an axis is named too
_ROT_HARD = {"pitch": "x", "tilt": "x", "roll": "y"}
_ROT_SIGNED = {"left": 1.0, "ccw": 1.0, "counterclockwise": 1.0, "anticlockwise": 1.0,
               "right": -1.0, "cw": -1.0, "clockwise": -1.0}                # seen from above (about z)
_ROT_FILLER = {"around", "about", "by", "on", "the", "axis", "along", "angle", "of", "and", "then",
               "rotate", "rotation", "rot", "world"}
_AXIS_TOK = re.compile(r"([+-]?)([xyz])([-+]?\d*\.?\d+)?")


def _angle(tok: str) -> float:
    """Degrees: '90', '22,5' (decimal comma), '90deg', '90°', '90d'."""
    t = str(tok).strip().lower()
    if t.endswith("d") and unit_of(t[:-1]) == "":
        t = t[:-1]
    return read_num(t, ("", "deg"))


def deg(x) -> str:
    """An angle for messages: up to 2 decimals, so 89.95 does not read back as 90."""
    return fmt_num(x, 2)


def degs(v) -> str:
    return ",".join(deg(x) for x in v)


def parse_rotation(axis: str, degrees: Optional[float], name: str = "rock") -> Tuple[np.ndarray, str, Optional[str]]:
    """Read every way of saying a turn -> (3x3, text, note):
    'z 90', 'z90', 'z=90', '-z 45', '90 z', '90 around z', 'z by 90', 'z' (90), '90' (about z),
    'left 90' / 'right 90' (seen from above), 'x 90 z 45' (one turn after the other, world axes),
    '0,0,90' or '0 0 90' (Euler x,y,z degrees), '0,0,1 45' (axis direction + angle).
    An explicit degrees value fills a missing angle."""
    s = _plain(axis).replace("\u00b0", " ")
    for w in ("degrees", "degree", "deg"):
        s = s.replace(w, " ")
    toks = [t for t in num_tokens(s) if t not in _ROT_FILLER]
    bad = C3DError(f"rotate: can't read '{str(axis).strip()}'. Use an axis and degrees: rotate {name} z 90 "
                   f"(or x,y,z degrees: rotate {name} 0,0,90)")
    if not toks:
        raise bad
    try:
        vals = [_angle(t) for t in toks]
    except ValueError:
        vals = None
    if vals is not None:                                   # numbers only
        if len(vals) == 3 and degrees is not None:
            vals.append(float(degrees))
        if len(vals) == 1:
            return axis_angle(AXES["z"], vals[0]), f"{deg(vals[0])} deg about z", None
        if len(vals) == 3:
            return euler_to_matrix3(vals), f"{degs(vals)} deg (x,y,z)", None
        if len(vals) == 4:
            v = np.asarray(vals[:3], dtype=np.float64)
            if np.linalg.norm(v) < 1e-12:
                raise C3DError(f"rotate: the axis 0,0,0 has no direction. Use x, y or z: rotate {name} z 90")
            return axis_angle(v, vals[3]), f"{deg(vals[3])} deg about {vec(v / np.linalg.norm(v))}", None
        raise bad
    named = any(_AXIS_TOK.fullmatch(t) or t in _ROT_HARD or t in _ROT_SIGNED for t in toks)
    items: List[list] = []                                 # ["a", axis, sign, attached angle] or ["n", value]
    for t in toks:
        m = _AXIS_TOK.fullmatch(t)
        if m:
            items.append(["a", m.group(2), -1.0 if m.group(1) == "-" else 1.0,
                          float(m.group(3)) if m.group(3) is not None else None])
        elif t in _ROT_SIGNED:
            items.append(["a", "z", _ROT_SIGNED[t], None])
        elif t in _ROT_HARD:
            items.append(["a", _ROT_HARD[t], 1.0, None])
        elif t in _ROT_SOFT:
            if not named:
                items.append(["a", "z", 1.0, None])
        else:
            try:
                items.append(["n", _angle(t)])
            except ValueError:
                raise bad
    turns: List[Tuple[str, float]] = []
    defaulted = False
    i = 0
    while i < len(items):
        it = items[i]
        if it[0] == "a":
            _, ax, sg, att = it
            if att is not None:
                turns.append((ax, sg * att))
                i += 1
            elif i + 1 < len(items) and items[i + 1][0] == "n":
                turns.append((ax, sg * items[i + 1][1]))
                i += 2
            else:
                if degrees is None:
                    defaulted = True
                turns.append((ax, sg * (90.0 if degrees is None else float(degrees))))
                i += 1
        elif i + 1 < len(items) and items[i + 1][0] == "a" and items[i + 1][3] is None:   # '90 z'
            turns.append((items[i + 1][1], items[i + 1][2] * it[1]))
            i += 2
        else:
            raise bad
    if not turns:
        raise bad
    r = np.eye(3)
    for ax, ang in turns:
        r = axis_angle(AXES[ax], ang) @ r
    desc = ", then ".join(f"{deg(ang)} deg about {ax}" for ax, ang in turns)
    return r, desc, ("90 by default" if defaulted else None)


@command("rotate", group="edit", summary="turn around world x/y/z by degrees",
         args=[OBJ_ARG,
               Arg("axis", "text", "x, y or z (world axis), or x,y,z degrees like 0,0,90"),
               Arg("degrees", "float", "angle, + is counter-clockwise seen from the axis tip", default=None)],
         example="rotate rock z 90", aliases=["rot"])
@mu.quiet
def rotate_cmd(scene: Scene, obj, axis, degrees=None):
    obj, typo = own_name(scene, obj)
    objs = resolve(scene, obj, all_kinds=GEOM)
    if degrees is not None and not math.isfinite(float(degrees)):
        raise C3DError("rotate: degrees must be a number like 90")
    r, desc, note = parse_rotation(drop_own_name(axis, objs[0], scene), degrees, objs[0].name)
    b = world_bounds(scene, objs)
    geo = all(o.kind in GEOM for o in objs)
    pivot = (b[0] + b[1]) / 2 if b is not None else scene.world_matrix(objs[0])[:3, 3]
    grounded = geo and is_grounded(b)
    transform_objects(scene, objs, about(pivot, r))
    kept = regrounded(scene, objs, grounded)
    b2 = world_bounds(scene, objs)
    tail = f"rot {degs(objs[0].rotation)}" if len(objs) == 1 else f"around {vec(pivot)}"
    msg = f"rotate {label(objs, obj)}: {desc}. {tail}"
    if geo and b2 is not None:
        msg += f", size {size_str(b2)}"
    extras = [x for x in (note, "kept on the ground" if kept else None) if x]
    if extras:
        msg += f" ({'; '.join(extras)})"
    return Result(with_note(msg, typo), data={"rotation": list(objs[0].rotation),
                             "size": None if b2 is None else [float(x) for x in (b2[1] - b2[0])]},
                  changed=not np.allclose(r, np.eye(3), atol=1e-12))


def _clamp_factor(f) -> Tuple[np.ndarray, Optional[str]]:
    f = np.asarray(f, dtype=np.float64)
    if not np.all(np.isfinite(f)):
        raise C3DError("scale: the factor must be a number like 2 or 0.5")
    sign = np.where(f < 0, -1.0, 1.0)
    mag = np.abs(f)
    cl = np.clip(mag, 0.001, 1000.0)
    note = None
    if np.any(cl != mag):
        note = "clamped to 0.001..1000"
    return sign * cl, note


_SCALE_WORDS = {"double": 2.0, "twice": 2.0, "triple": 3.0, "half": 0.5, "halve": 0.5, "quarter": 0.25}
_SCALE_FILLER = {"by", "times", "of", "scale", "factor", "x", "\u00d7"}


def _factor(tok: str) -> float:
    """'2', '0.5', '0,5' (decimal comma), '50%', '2x', 'x2', 'double', 'half' -> a number (ValueError
    otherwise: a length like '50cm' is a size, not a factor)."""
    t = tok.strip().lower()
    if t in _SCALE_WORDS:
        return _SCALE_WORDS[t]
    if len(t) > 1 and t[0] == "*":
        t = t[1:]
    return read_num(t, ("", "%", "x"))


def parse_factor(text, name: str = "rock") -> np.ndarray:
    """'2', '50%', '2x', 'x2', 'double', 'half' (even), '2,1,1' or '2 1 1' (per axis),
    'z 2' / 'z=2' / 'x 2 y 0.5' (only the named axes) -> (3,) factors."""
    return parse_factor_ex(text, name)[0]


def parse_factor_ex(text, name: str = "rock") -> Tuple[np.ndarray, bool]:
    """parse_factor -> (factors, True when one number was typed for all three axes)."""
    s = _plain(text).replace("\u00d7", "x").replace("*", "x")
    toks = num_tokens(s, glue=("%",))
    bad = C3DError(f"scale: can't read '{str(text).strip()}'. Use a factor like 'scale {name} 2' (double), "
                   f"'scale {name} 0.5' (half) or one per axis: 'scale {name} 1,1,2'. "
                   f"For a size in metres: fit {name} 2")
    if any(t in ("x", "y", "z") for t in toks):               # axis + factor pairs
        out = np.ones(3)
        i = 0
        while i < len(toks):
            if toks[i] in ("x", "y", "z") and i + 1 < len(toks):
                try:
                    out["xyz".index(toks[i])] = _factor(toks[i + 1])
                except ValueError:
                    raise bad
                i += 2
            elif toks[i] in ("by", "times"):
                i += 1
            else:
                raise bad
        return out, False
    try:
        vals = [_factor(t) for t in toks if t not in _SCALE_FILLER]
    except ValueError:
        raise bad
    if len(vals) == 1:
        return np.full(3, vals[0]), True
    if len(vals) == 3:
        return np.asarray(vals, dtype=np.float64), False
    raise bad


def _known_words() -> set:
    """Every keyword the move/rotate/scale readers understand (never mistaken for a typo'd name)."""
    return (set(_DIRS) | set(_ROT_SOFT) | set(_ROT_HARD) | set(_ROT_SIGNED) | _ROT_FILLER | set(_SCALE_WORDS)
            | _SCALE_FILLER | {"to", "at", "onto", "origin", "and", "then", "move"})


def _scale_pivot(b) -> np.ndarray:
    """Scale about the centre; an object resting on the floor (near_floor) about the floor under its
    centre, so it stays on it (a bottom a little under or over z=0 keeps its share of the height)."""
    c = (b[0] + b[1]) / 2
    if near_floor(b):
        c = c.copy()
        c[2] = 0.0
    return c


def _floor_note(b, b2, on_floor: bool, name: str) -> Optional[str]:
    """Where the bottom went after a resize: 'kept on the ground' (with the bottom when it sits a little
    under or over z=0), or a warning when an object that stood over the floor now sinks into it."""
    if b2 is None:
        return None
    z = float(b2[0][2])
    if on_floor:
        return "kept on the ground" if is_grounded(b2) or abs(z) < 0.001 else f"kept on the ground, bottom z={fmt_num(z, 3)}"
    if float(b[0][2]) >= -_floor_tol(b, GROUND_SHARE) and z < -_floor_tol(b2, GROUND_SHARE):
        return f"its bottom is now under the floor, z={fmt_num(z, 3)}: ground {name} puts it on the floor"
    return None


def _group_name(objs: Sequence[Obj], obj) -> str:
    return "all" if is_all(obj) or len(objs) > 1 else objs[0].name


def _negative_factor(v: float, name: str) -> C3DError:
    """'scale rock -30%' means smaller, never 'turned inside out through its centre': say what to type."""
    a = abs(float(v))
    tips = []
    if a < 1:
        tips.append(f"{num(a * 100)}% smaller: scale {name} {num(1 - a)}")
    tips.append(f"{num(a)} times the size: scale {name} {num(a)}")
    tips.append(f"to mirror it: scale {name} -1,1,1")
    return C3DError(f"scale: a negative factor ({num(v)}) would turn {name} inside out. " + "; ".join(tips))


@command("scale", group="edit", summary="resize: 2 = double, 0.5 = half, or x,y,z",
         args=[OBJ_ARG, Arg("factor", "text", "2 doubles, 0.5 halves, 50% halves; x,y,z or 'z 2' stretches per axis "
                                              "(-1,1,1 mirrors)"),
               Arg("local", "bool", "x,y,z along the object's own axes (a turned object keeps its shape)",
                   default=False, flag=True)],
         example="scale rock 2", aliases=["resize"])
@mu.quiet
def scale_cmd(scene: Scene, obj, factor, local=False):
    obj, typo = own_name(scene, obj)
    objs = resolve(scene, obj, allow=GEOM + ("empty",), all_kinds=GEOM, verb="scale")
    raw, single = parse_factor_ex(drop_own_name(factor, objs[0], scene), objs[0].name)
    if single and raw[0] < 0:
        raise _negative_factor(float(raw[0]), objs[0].name)
    f, note = _clamp_factor(raw)
    b = need_bounds(scene, objs, obj)
    geo = any(o.kind in GEOM for o in objs)
    on_floor = geo and near_floor(b)
    pivot = _scale_pivot(b) if geo else (b[0] + b[1]) / 2
    if local and not np.allclose(f, f[0]):
        # along each object's own axes, about the same pivot: the map A = W F W^-1 (W its world 3x3) makes the new
        # world 3x3 W F, so its local part R S becomes R (S F): nothing sheared or baked, also under a parent with an
        # uneven scale (world axes would shear a turned object). A flat axis (scale 0) is left alone.
        for o in top_level(scene, objs):
            # in its own coordinates: scale s becomes s*f and the place moves so the pivot stays put (exact under any
            # parent, a flat one too; its rotation is kept and nothing is baked)
            wm = scene.world_matrix(o)
            q = np.linalg.pinv(wm[:3, :3]) @ (pivot - wm[:3, 3])
            s0 = np.asarray(o.scale, dtype=np.float64)
            o.location = _clean(np.asarray(o.location, dtype=np.float64) + euler_to_matrix3(o.rotation) @ (s0 * (1 - f) * q))
            o.scale = _clean_scale(s0 * f)
        if on_floor:
            # plain scale's floor rule: the bottom keeps its share of the height (a tilted stretch moves it a little)
            b1 = world_bounds(scene, objs)
            h0 = float(b[1][2] - b[0][2])
            if b1 is not None:
                want = float(b[0][2]) * (float(b1[1][2] - b1[0][2]) / h0) if h0 > 1e-12 else float(b[0][2])
                dz = want - float(b1[0][2])
                if abs(dz) > 1e-12:
                    transform_objects(scene, objs, mat_t((0.0, 0.0, dz)))
    else:
        transform_objects(scene, objs, about(pivot, np.diag(f)))
        if on_floor and f[2] < 0:             # a z mirror about the floor ends up under it: lift it back
            regrounded(scene, objs, True)
    b2 = world_bounds(scene, objs)
    fs = num(f[0]) if np.allclose(f, f[0]) else vec(f)
    msg = f"scale {label(objs, obj)} x{fs}: size {size_str(b2)}"
    floor = _floor_note(b, b2, on_floor, _group_name(objs, obj)) if geo else None
    own = "along its own axes" if local and not np.allclose(f, f[0]) else None
    notes = [x for x in (own, note, "mirrored" if np.prod(f) < 0 else None, floor) if x]
    if notes:
        msg += f" ({'; '.join(notes)})"
    return Result(with_note(msg, typo), data={"factor": [float(x) for x in f], "size": [float(x) for x in (b2[1] - b2[0])],
                                              "bottom": float(b2[0][2])},
                  changed=not np.allclose(f, 1.0, atol=1e-12))


_FIT_AXES = {"x": 0, "width": 0, "y": 1, "depth": 1, "z": 2, "height": 2}
_FIT_SYNONYMS = {"tall": "height", "high": "height", "wide": "width", "deep": "depth", "thick": "depth",
                 "long": "longest", "length": "longest", "longest-side": "longest"}


@command("fit", group="edit", summary="scale evenly so its size is N metres",
         args=[OBJ_ARG, Arg("size", "float", "target size in metres"),
               Arg("axis", "choice", "which size to match (tall = height, wide = width, deep = depth)",
                   default="longest", choices=["longest", "height", "width", "depth", "x", "y", "z"],
                   synonyms=_FIT_SYNONYMS)],
         example="fit rock 2")
@mu.quiet
def fit_cmd(scene: Scene, obj, size, axis="longest"):
    objs = resolve(scene, obj, allow=GEOM, all_kinds=GEOM, verb="fit")
    size = float(size)
    if not math.isfinite(size):
        raise C3DError("fit: size must be a number of metres, like 2")
    if size <= 0:
        raise C3DError(f"fit: the size must be above 0 metres (got {num(size)}). Example: fit {objs[0].name} 2 "
                       f"(to make it smaller: scale {objs[0].name} 0.5)")
    note = None
    if size < 0.001 or size > 10000:
        size = min(max(size, 0.001), 10000.0)
        note = "clamped to 0.001..10000m"
    b = need_bounds(scene, objs, obj)
    dims = b[1] - b[0]
    idx = int(np.argmax(dims)) if axis == "longest" else _FIT_AXES[axis]
    cur = float(dims[idx])
    if cur <= 1e-12:
        if axis == "longest":
            raise C3DError(f"{label(objs, obj)} has zero size (a single point); fit needs some extent")
        raise C3DError(f"{label(objs, obj)} has no {axis} (it is flat that way). Use 'fit {objs[0].name} {num(size)}' "
                       f"(longest side)")
    k = size / cur
    on_floor = near_floor(b)
    transform_objects(scene, objs, about(_scale_pivot(b), np.eye(3) * k))
    b2 = world_bounds(scene, objs)
    word = {0: "width", 1: "depth", 2: "height"}[idx] if axis in ("longest",) else axis
    msg = f"fit {label(objs, obj)}: {word} {num(size)}m (x{num(k)}). size {size_str(b2)}"
    notes = [x for x in (note, _floor_note(b, b2, on_floor, _group_name(objs, obj))) if x]
    if notes:
        msg += f" ({'; '.join(notes)})"
    return Result(msg, data={"factor": k, "size": [float(x) for x in (b2[1] - b2[0])], "bottom": float(b2[0][2])})


@command("center", group="edit", summary="move its center to 0,0,0 (xy keeps height)",
         args=[OBJ_ARG, Arg("axes", "choice", "which axes to center; left out: all three, or x and y for an object "
                                              "standing on the floor (it stays on it)", default="xyz",
                            choices=["xyz", "xy", "x", "y", "z", "xz", "yz"])],
         example="center rock xy", aliases=["centre"])
@mu.quiet
def center_cmd(scene: Scene, obj, axes="xyz", given=frozenset()):
    objs = resolve(scene, obj, allow=GEOM, all_kinds=GEOM, verb="center")
    b = need_bounds(scene, objs, obj)
    stays = "axes" not in given and near_floor(b)       # 'center rock' keeps a rock on the floor
    if stays:
        axes = "xy"
    c = (b[0] + b[1]) / 2
    delta = np.array([-c[i] if "xyz"[i] in axes else 0.0 for i in range(3)])
    transform_objects(scene, objs, mat_t(delta))
    b2 = world_bounds(scene, objs)
    c2 = (b2[0] + b2[1]) / 2
    msg = f"center {label(objs, obj)}: center {vec(c2)}"
    if stays:
        msg += (f" (kept on the floor: x and y only, bottom z={fmt_num(b2[0][2], 3)}; to 0,0,0 too: "
                f"center {_group_name(objs, obj)} xyz)")
    elif "z" not in axes:
        msg += f" (height kept, bottom z={num(b2[0][2])})"
    return Result(msg, data={"center": [float(x) for x in c2], "moved": [float(x) for x in delta], "axes": axes})


@command("ground", group="edit", summary="put its bottom on the floor (z=0)",
         args=[OBJ_ARG], example="ground rock")
@mu.quiet
def ground_cmd(scene: Scene, obj):
    objs = resolve(scene, obj, allow=GEOM, all_kinds=GEOM, verb="ground")
    b = need_bounds(scene, objs, obj)
    dz = -float(b[0][2])
    if abs(dz) < 1e-9:
        return Result(f"ground {label(objs, obj)}: already on the ground (bottom z=0)", changed=False)
    transform_objects(scene, objs, mat_t((0.0, 0.0, dz)))
    word = "up" if dz > 0 else "down"
    return Result(f"ground {label(objs, obj)}: bottom at z=0 (moved {word} {num(abs(dz))}m)",
                  data={"moved_z": dz})


# ============================================================== orientation fixes

_UP_FIX = {"y": ("x", 90.0), "-y": ("x", -90.0), "x": ("y", -90.0), "-x": ("y", 90.0), "-z": ("x", 180.0)}
_FACE_FIX = {"x": ("z", -90.0), "-x": ("z", 90.0), "y": ("z", 180.0), "z": ("x", 90.0), "-z": ("x", -90.0)}


FRONT = np.array([0.0, -1.0, 0.0])     # where a model faces: -Y (Blender, Mixxer and the camera)


def own_front(o: Obj) -> np.ndarray:
    """The model's front in its own (object) space: meta['front'] when upaxis or face set it, else -Y (text,
    shapes, photo meshes and files made for Blender all face -Y)."""
    f = o.meta.get("front") if isinstance(o.meta, dict) else None
    if f is not None:
        try:
            v = np.asarray(f, dtype=np.float64).reshape(3)
            n = float(np.linalg.norm(v))
            if math.isfinite(n) and n > 1e-9:
                return v / n
        except (TypeError, ValueError):
            pass
    return FRONT.copy()


def _store_front(o: Obj, v) -> bool:
    """Keep an object-space front direction in meta (none for the default -Y). True when it changed."""
    v = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(v))
    if not (math.isfinite(n) and n > 1e-12):
        return False
    v = v / n
    old = o.meta.get("front")
    if np.allclose(v, FRONT, atol=1e-6):
        o.meta.pop("front", None)
        return old is not None
    o.meta["front"] = [float(f"{x:.9f}") + 0.0 for x in v]
    return old != o.meta["front"]


def set_world_front(scene: Scene, o: Obj, world_dir=FRONT) -> bool:
    """Record that the model now faces this world direction (after upaxis or face)."""
    if not isinstance(o.meta, dict):
        o.meta = {}
    try:
        v = np.linalg.solve(scene.world_matrix(o)[:3, :3], np.asarray(world_dir, dtype=np.float64))
    except np.linalg.LinAlgError:
        return False
    return _store_front(o, v)


def _carry_front(o: Obj, a) -> None:
    """Geometry baked with the linear map a (apply, join, a shear): its front turns with it."""
    if not isinstance(o.meta, dict):
        o.meta = {}
    _store_front(o, np.asarray(a, dtype=np.float64)[:3, :3] @ own_front(o))


def world_front(scene: Scene, o: Obj) -> np.ndarray:
    v = scene.world_matrix(o)[:3, :3] @ own_front(o)
    n = float(np.linalg.norm(v))
    return v / n if math.isfinite(n) and n > 1e-12 else FRONT.copy()


def _turn(scene: Scene, objs: List[Obj], ax, ang: float) -> Tuple[bool, Optional[tuple]]:
    b = need_bounds(scene, objs, None)
    pivot = (b[0] + b[1]) / 2
    grounded = is_grounded(b)
    transform_objects(scene, objs, about(pivot, axis_angle(AXES[ax] if isinstance(ax, str) else ax, ang)))
    kept = regrounded(scene, objs, grounded)
    return kept, world_bounds(scene, objs)


@command("upaxis", group="edit", summary="fix the up axis: upaxis rock y (was Y-up)",
         args=[OBJ_ARG, Arg("axis", "choice", "the axis that points up in the model now (-z = upside down)",
                            choices=["y", "-y", "x", "-x", "z", "-z"])],
         example="upaxis rock y", aliases=["up-axis"])
@mu.quiet
def upaxis_cmd(scene: Scene, obj, axis):
    objs = resolve(scene, obj, allow=GEOM, all_kinds=GEOM, verb="upaxis")
    who = _group_name(objs, obj)
    if axis == "z":
        b = world_bounds(scene, objs)
        return Result(f"upaxis {label(objs, obj)}: already z-up, nothing to do. size {size_str(b)} (upside down: "
                      f"upaxis {who} -z; lying down: upaxis {who} y)", changed=False)
    ax, ang = _UP_FIX[axis]
    kept, b2 = _turn(scene, objs, ax, ang)
    for o in objs:                               # upright now, facing the camera as files made for Blender do
        set_world_front(scene, o)
    msg = f"upaxis {label(objs, obj)}: {axis}-up -> z-up (turned {num(ang)} about {ax}). size {size_str(b2)}"
    if kept:
        msg += " (kept on the ground)"
    guess = stands_upright(scene, objs)
    if guess is False:                           # (a model that cannot see the result can use this fact)
        msg += f". it looks upside down (wider at the top than at the bottom): upaxis {who} -z"
    elif guess is None and axis != "-z":         # (a clearly wider base: no question)
        msg += f". upside down now? upaxis {who} -z"
    return Result(msg, data={"size": [float(x) for x in (b2[1] - b2[0])], "upright": guess})


def stands_upright(scene: Scene, objs: Sequence[Obj], slab: float = 0.05, clear: float = 1.5) -> Optional[bool]:
    """A guess from the footprints of the bottom and top 5% of the height (the x/y extent of the points
    there): True when the base is clearly wider than the top (a statue on its feet, a cone, a chair on its
    legs), False when the top is clearly wider (one standing on its head), None when they are alike (a box,
    a rock, a word) or it cannot tell."""
    pts = [world_points(scene, o) for o in objs]
    pts = [p[np.isfinite(p).all(axis=1)] for p in pts if p is not None and len(p)]
    if not pts:
        return None
    p = np.concatenate(pts)
    if len(p) < 8:
        return None
    lo, hi = p.min(axis=0), p.max(axis=0)
    h = float(hi[2] - lo[2])
    if not h > 1e-9:
        return None

    def area(sel: np.ndarray) -> float:
        q = p[sel, :2]
        if len(q) < 2:
            return 0.0
        d = q.max(axis=0) - q.min(axis=0)
        return float(d[0] * d[1])
    bottom, top = area(p[:, 2] <= lo[2] + slab * h), area(p[:, 2] >= hi[2] - slab * h)
    if bottom > clear * top:
        return True
    if top > clear * bottom:
        return False
    return None


def _yaw_to_front(d: np.ndarray) -> Tuple[np.ndarray, str, float]:
    """The turn that brings a front direction d (world) to -Y: about z when d is within 60 degrees of
    level (a tilt the model was given stays), else the shortest turn (a model lying on its back or face)
    -> (axis, axis name, degrees)."""
    h = math.hypot(d[0], d[1])
    if h >= 0.5:
        ang = math.degrees(math.atan2(-1.0, 0.0) - math.atan2(d[1], d[0]))
        ang = (ang + 180.0) % 360.0 - 180.0
        if ang <= -180.0 + 1e-9:
            ang = 180.0
        return AXES["z"], "z", ang
    ax = np.cross(d, FRONT)
    n = float(np.linalg.norm(ax))
    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(d @ FRONT)))))
    if n < 1e-12:                                  # straight back (+Y): turn about z
        return AXES["z"], "z", 180.0
    ax = ax / n
    name = next((k for k, v in AXES.items() if np.allclose(np.abs(ax), np.abs(v), atol=1e-6)), None)
    if name is not None and float(ax @ AXES[name]) < 0:
        ax, ang = -ax, -ang
    return ax, name or vec(ax), ang


@command("face", group="edit", summary="turn its front to -Y: face rock x (was +x)",
         args=[OBJ_ARG, Arg("axis", "choice", "where the model's front points now; left out (or camera): turn "
                                              "its own front back to -y", default="auto",
                            choices=["x", "-x", "y", "-y", "z", "-z", "auto"],
                            synonyms={"camera": "auto", "front": "auto", "forward": "auto", "cam": "auto",
                                      "viewer": "auto", "me": "auto", "screen": "auto", "own": "auto"})],
         example="face rock x")
@mu.quiet
def face_cmd(scene: Scene, obj, axis="auto"):
    objs = resolve(scene, obj, allow=GEOM, all_kinds=GEOM, verb="face")
    who = _group_name(objs, obj)
    if axis == "auto":
        return _face_auto(scene, objs, obj, who)
    if axis == "-y":
        changed = any([set_world_front(scene, o) for o in objs])
        return Result(f"face {label(objs, obj)}: front already faces -y (the camera), nothing to do",
                      changed=changed)
    ax, ang = _FACE_FIX[axis]
    kept, b2 = _turn(scene, objs, ax, ang)
    for o in objs:
        set_world_front(scene, o)
    msg = f"face {label(objs, obj)}: front {axis} -> -y (turned {num(ang)} about {ax}). size {size_str(b2)}"
    if kept:
        msg += " (kept on the ground)"
    return Result(msg, data={"size": [float(x) for x in (b2[1] - b2[0])]})


def _face_auto(scene: Scene, objs: List[Obj], obj, who: str) -> Result:
    """'face rock' / 'face rock camera': turn each object so its own front (own_front) faces -Y again."""
    turned = []
    for o in top_level(scene, objs):
        d = world_front(scene, o)
        ax, name, ang = _yaw_to_front(d)
        if abs(ang) < 0.01:
            continue
        kept, _ = _turn(scene, [o], ax, ang)
        turned.append((o, name, ang, kept))
    tip = f"if the model itself faces another way, say where it faces now: face {who} x (or -x, y, z, -z)"
    if not turned:
        return Result(f"face {label(objs, obj)}: its front already faces -y (the camera), nothing to do. {tip}",
                      changed=False)
    b2 = world_bounds(scene, objs)
    if len(turned) == 1 and len(objs) == 1:
        o, name, ang, kept = turned[0]
        msg = (f"face {o.name}: its own front turned to -y (the camera): {num(ang)} about {name}. "
               f"rot {degs(o.rotation)}, size {size_str(b2)}")
        if kept:
            msg += " (kept on the ground)"
    else:
        each = ", ".join(f"{o.name} {num(ang)} about {name}" for o, name, ang, _ in turned[:5])
        msg = (f"face {label(objs, obj)}: {len(turned)} object{'s' if len(turned) != 1 else ''} turned to face -y "
               f"({each}{'...' if len(turned) > 5 else ''})")
    return Result(msg, data={"turned": [o.name for o, *_ in turned],
                             "size": None if b2 is None else [float(x) for x in (b2[1] - b2[0])]})


@command("apply", group="edit", summary="bake move/rotate/scale into the geometry",
         args=[OBJ_ARG], example="apply rock")
@mu.quiet
def apply_cmd(scene: Scene, obj):
    objs = resolve(scene, obj, allow=GEOM, all_kinds=GEOM, verb="apply")
    done: List[str] = []
    counts: Dict[str, int] = {}
    for o in sorted(objs, key=lambda x: depth(scene, x)):
        if bake_object(scene, o):
            done.append(o.name)
            d = o.data
            unit = "verts" if o.kind == "mesh" else o.kind
            counts[unit] = counts.get(unit, 0) + (d.n_verts if o.kind == "mesh" else
                                                  (d.n_points if o.kind == "points" else d.n_splats))
    if not done:
        return Result(f"apply {label(objs, obj)}: nothing to bake (no move/rotate/scale set)", changed=False)
    what = ", ".join(f"{n:,} {u}" for u, n in counts.items())
    msg = f"apply {label(objs, obj)}: transforms baked into {what}; location 0,0,0 rot 0,0,0 scale 1"
    return Result(msg, data={"objects": done})


# ============================================================== object management

@command("duplicate", group="edit", summary="copy an object (optionally moved by --offset)",
         args=[OBJ_ARG, Arg("name", "text", "name for the copy (x,y,z numbers move it instead)", default=None),
               Arg("offset", "vec3", "move the copy by x,y,z metres", default=(0.0, 0.0, 0.0), flag=True,
                   single="error")],
         example="duplicate rock rock2 --offset 2,0,0", aliases=["dup"])
@mu.quiet
def duplicate_cmd(scene: Scene, obj, name=None, offset=(0.0, 0.0, 0.0)):
    objs = resolve(scene, obj, all_kinds=GEOM)
    off = np.asarray(offset if offset is not None else (0, 0, 0), dtype=np.float64)
    if name is not None:
        try:                                   # 'duplicate rock 2,0,0' / 'duplicate rock up 1': an offset, not a name
            as_off = parse_offset(name, objs[0].name)
        except C3DError:
            as_off = None
        if as_off is not None and not np.any(off != 0):
            off, name = as_off, None
        elif re.fullmatch(r"[-+]?[\d.,%]+[a-z]{0,2}", str(name).strip().lower()):
            o0 = objs[0].name
            raise C3DError(f"duplicate {o0}: '{name}' is a number, not a name. Move the copy with "
                           f"'duplicate {o0} --offset 2,0,0', name it with 'duplicate {o0} {o0}2', "
                           f"or make several with 'array {o0} 3'")
    if name is not None:
        name = check_name(name)
        if len(objs) > 1:
            raise C3DError("duplicate all makes one copy of each object; leave out the name")
    made = []
    for o in objs:
        new = copy.deepcopy(o)
        new.name = name or safe_name(o.name)
        scene.add(new)
        if np.any(off != 0):
            transform_objects(scene, [new], mat_t(off))
        made.append(new.name)
    if len(made) == 1:
        msg = f"duplicate {objs[0].name} -> {made[0]}"
        if np.any(off != 0):
            msg += f" (moved {vec(off)})"
        else:
            msg += f" in the same place; move it with: move {made[0]} 2,0,0"
    else:
        msg = f"duplicate all: {len(made)} copies ({', '.join(made[:6])}{'...' if len(made) > 6 else ''})"
    return Result(msg, data={"names": made})


@command("delete", group="edit", summary="remove an object ('delete all' clears the scene)",
         args=[Arg("obj", "text", "object name(s), or all")], example="delete rock", aliases=["del", "remove"])
@mu.quiet
def delete_cmd(scene: Scene, obj):
    toks = [t for t in re.split(r"[,\s+&;]+", str(obj or "")) if t and t.lower() not in ("and", "with")]
    if not toks:
        raise C3DError("delete: which object? Like 'delete rock' (or 'delete all'). objects: "
                       + (", ".join(scene.objects) or "(none)"))
    if any(is_all(t) for t in toks):
        objs = list(scene.objects.values())
        if not objs:
            return Result("delete all: the scene is already empty", changed=False)
        kinds: Dict[str, int] = {}
        for o in objs:
            kinds[o.kind] = kinds.get(o.kind, 0) + 1
        for o in objs:
            scene.remove(o.name)
        what = ", ".join(f"{n} {k}" + ("es" if k == "mesh" and n != 1 else "s" if k in ("light", "camera", "empty") and n != 1 else "")
                         for k, n in kinds.items())
        return Result(f"delete all: removed {len(objs)} object{'s' if len(objs) != 1 else ''} ({what}); the scene is empty",
                      data={"removed": [o.name for o in objs]})
    objs: List[Obj] = []
    for t in toks:                          # every name is checked before anything is removed
        o = scene.get(t)
        if o not in objs:
            objs.append(o)
    names = [o.name for o in objs]
    for o in objs:
        detach_children(scene, o)
        scene.remove(o.name)
    left = len(scene.objects)
    return Result(f"delete {', '.join(names)}: removed ({left} object{'s' if left != 1 else ''} left)",
                  data={"removed": names})


@command("rename", group="edit", summary="rename an object",
         args=[Arg("obj", "obj", "object name"), Arg("name", "str", "the new name")],
         example="rename rock boulder")
@mu.quiet
def rename_cmd(scene: Scene, obj, name):
    o = scene.get(obj)
    new = check_name(name)
    if new == o.name:
        return Result(f"rename {o.name}: already named {new}", changed=False)
    other = next((k for k in scene.objects if k.lower() == new.lower() and k != o.name), None)
    if other:
        raise C3DError(f"an object named '{other}' already exists. Pick another name, like {new}_2")
    old = o.name
    scene.rename(old, new)
    return Result(f"rename {old} -> {new}", data={"name": new})


def _visibility(scene: Scene, obj, visible: bool) -> Result:
    verb = "show" if visible else "hide"
    objs = resolve(scene, obj, all_kinds=GEOM)
    changed = [o for o in objs if o.visible != visible]
    for o in changed:
        o.visible = visible
    state = "visible" if visible else "hidden"
    if not changed:
        return Result(f"{verb} {label(objs, obj)}: already {state}", changed=False)
    hidden = sum(1 for o in scene.objects.values() if not o.visible)
    tail = f" ({hidden} hidden in the scene)" if hidden else " (nothing hidden now)"
    if len(objs) > 1:
        names = ", ".join(o.name for o in changed[:5]) + ("..." if len(changed) > 5 else "")
        msg = f"{verb} all: {len(changed)} now {state} ({names})"
        if visible and hidden:
            still = [o.name for o in scene.objects.values() if not o.visible]
            msg += f"; still hidden: {', '.join(still[:5])}{'...' if len(still) > 5 else ''} (show {still[0]})"
        return Result(msg, data={"names": [o.name for o in changed]})
    return Result(f"{verb} {changed[0].name}: {state}{tail}", data={"names": [o.name for o in changed]})


@command("hide", group="edit", summary="hide an object (it stays in the scene)",
         args=[OBJ_ARG], example="hide rock")
@mu.quiet
def hide_cmd(scene: Scene, obj):
    return _visibility(scene, obj, False)


@command("show", group="edit", summary="show a hidden object again",
         args=[OBJ_ARG], example="show rock", aliases=["unhide"])
@mu.quiet
def show_cmd(scene: Scene, obj):
    return _visibility(scene, obj, True)


# ============================================================== join / separate / array

DEFAULT_MAT = "c3d_default"


def _material_slots(scene: Scene, objs: Sequence[Obj]) -> Tuple[List[str], List[Optional[np.ndarray]]]:
    """Union of material slots and every object's face_materials remapped into it."""
    any_mats = any(o.materials for o in objs)
    if not any_mats:
        return [], [None] * len(objs)
    slots: List[str] = []
    fms: List[Optional[np.ndarray]] = []
    for o in objs:
        mats = list(o.materials) or [DEFAULT_MAT]
        if DEFAULT_MAT in mats and DEFAULT_MAT not in scene.materials:
            scene.ensure_material(DEFAULT_MAT)
        idx = []
        for nm in mats:
            if nm not in slots:
                slots.append(nm)
            idx.append(slots.index(nm))
        idx = np.asarray(idx, dtype=np.int32)
        fm = mu.face_mats(o.data)
        if fm is None:
            fms.append(np.full(o.data.n_faces, idx[0], dtype=np.int32))
        else:
            fms.append(idx[np.clip(fm, 0, len(idx) - 1)])
    return slots, fms


def join_meshes(scene: Scene, objs: Sequence[Obj], mats: Sequence[np.ndarray]) -> Tuple[Mesh, List[str]]:
    slots, fms = _material_slots(scene, objs)
    parts = [mesh_transformed(o.data, m) for o, m in zip(objs, mats)]
    smooth_first = objs[0].data.smooth
    out = mu.concat_meshes(parts, fms if slots else None)
    out.smooth = smooth_first
    return out, slots


def join_points(objs: Sequence[Obj], mats: Sequence[np.ndarray]) -> Points:
    parts = [points_transformed(o.data, m) for o, m in zip(objs, mats)]
    pos = np.concatenate([p.positions for p in parts])
    cols = None
    has_c = [p.colors is not None and len(p.colors) == p.n_points for p in parts]
    if any(has_c):
        cols = np.concatenate([p.colors if h else np.ones((p.n_points, 4), np.float32)
                               for p, h in zip(parts, has_c)])
    nrm = None
    if all(p.normals is not None and len(p.normals) == p.n_points for p in parts):
        nrm = np.concatenate([p.normals for p in parts])
    radii = None
    sizes = np.array([float(p.point_size) for p in parts])
    has_r = [p.radii is not None and len(p.radii) == p.n_points for p in parts]
    if any(has_r) or not np.allclose(sizes, sizes[0]):      # different point sizes: keep each one as radii
        radii = np.concatenate([p.radii if h else np.full(p.n_points, p.point_size, np.float32)
                                for p, h in zip(parts, has_r)]).astype(np.float32)
    return Points(positions=pos, colors=cols, normals=nrm, radii=radii, point_size=parts[0].point_size)


def join_splats(objs: Sequence[Obj], mats: Sequence[np.ndarray]) -> Tuple[Splats, bool]:
    parts = [splats_transformed(o.data, m) for o, m in zip(objs, mats)]
    sh = None
    dropped = False
    shapes = {None if p.sh_rest is None else p.sh_rest.shape[1:] for p in parts}
    if len(shapes) == 1 and None not in shapes:
        sh = np.concatenate([p.sh_rest for p in parts])
    elif shapes != {None}:
        dropped = True
    out = Splats(positions=np.concatenate([p.positions for p in parts]),
                 scales=np.concatenate([p.scales for p in parts]),
                 rotations=np.concatenate([p.rotations for p in parts]),
                 colors=np.concatenate([p.colors for p in parts]),
                 opacities=np.concatenate([p.opacities for p in parts]), sh_rest=sh)
    return out, dropped


def _count(o: Obj) -> Tuple[int, str]:
    if o.kind == "mesh":
        return o.data.n_faces, "tris"
    if o.kind == "points":
        return o.data.n_points, "points"
    return o.data.n_splats, "splats"


@command("join", group="edit", summary="merge objects into one: join rock tree",
         args=[Arg("names", "text", "object names, or all", default="all"),
               Arg("name", "str", "name of the joined object; left out = the first one's", default=None, flag=True)],
         example="join rock tree --name pile", aliases=["combine"])
@mu.quiet
def join_cmd(scene: Scene, names="all", name=None):
    toks = [t for t in re.split(r"[,\s+&;]+", str(names or "all")) if t and t.lower() not in ("and", "with")]
    if not toks or any(is_all(t) for t in toks):
        by_kind = {k: [o for o in scene.objects.values() if o.kind == k and o.visible] for k in GEOM}
        if not any(by_kind.values()):
            by_kind = {k: [o for o in scene.objects.values() if o.kind == k] for k in GEOM}
        kind = max(GEOM, key=lambda k: len(by_kind[k]))
        objs = by_kind[kind]
        if len(objs) < 2:
            raise C3DError("join needs at least 2 meshes (or 2 point clouds). objects: "
                           + (", ".join(scene.objects) or "(none)"))
    else:
        objs = []
        for t in toks:
            o = scene.get(t)
            if o not in objs:
                objs.append(o)
    if len(objs) < 2:
        raise C3DError(f"join needs 2 or more objects, like: join {objs[0].name} other")
    kinds = {o.kind for o in objs}
    if len(kinds) > 1 or not kinds <= set(GEOM):
        desc = ", ".join(f"{o.name} ({o.kind})" for o in objs)
        raise C3DError(f"join needs objects of one kind (all meshes, all points or all splats); got {desc}")
    kind = objs[0].kind
    new_name = check_name(name) if name else safe_name(objs[0].name)
    mats = [scene.world_matrix(o) for o in objs]
    before = sum(_count(o)[0] for o in objs)
    note = None
    slots: List[str] = []
    if kind == "mesh":
        data, slots = join_meshes(scene, objs, mats)
    elif kind == "points":
        data = join_points(objs, mats)
    else:
        data, dropped = join_splats(objs, mats)
        note = "view-dependent colour dropped (mixed SH)" if dropped else None
    visible = any(o.visible for o in objs)
    front = scene.world_matrix(objs[0])[:3, :3] @ own_front(objs[0])     # the joined model faces as the first
    for o in objs:
        detach_children(scene, o)
    for o in objs:
        scene.remove(o.name)
    new = scene.add(Obj(name=new_name, kind=kind, data=data, materials=slots, visible=visible))
    _store_front(new, front)
    unit = _count(new)[1]
    msg = f"join: {len(objs)} {nice_kinds([kind])} -> {new.name} ({before:,} {unit}"
    msg += f", {len(slots)} materials)" if slots else ")"
    if note:
        msg += f" ({note})"
    return Result(msg, data={"name": new.name, "count": before, "materials": slots})


def _nearest_part(cent_small: np.ndarray, cent_big: np.ndarray) -> np.ndarray:
    out = np.empty(len(cent_small), dtype=np.int64)
    step = max(1, 4_000_000 // max(1, len(cent_big)))
    for i in range(0, len(cent_small), step):
        d = ((cent_small[i:i + step, None, :] - cent_big[None, :, :]) ** 2).sum(-1)
        out[i:i + step] = np.argmin(d, axis=1)
    return out


@command("separate", group="edit", summary="split loose parts into separate objects",
         args=[Arg("obj", "obj", "mesh name", kinds=("mesh",))], example="separate car")
@mu.quiet
def separate_cmd(scene: Scene, obj):
    objs = resolve(scene, obj, allow=("mesh",), all_kinds=("mesh",), verb="separate")
    lines, made_all = [], []
    for o in objs:
        m = o.data
        nf = m.n_faces
        if nf == 0:
            lines.append(f"separate {o.name}: no triangles")
            continue
        flab, k = mu.loose_parts(m.positions, m.faces)     # seams stay joined, touching parts split
        if k <= 1:
            lines.append(f"separate {o.name}: one piece already ({nf:,} tris)")
            continue
        sizes = np.bincount(flab, minlength=k)
        order = np.argsort(-sizes, kind="stable")
        thr = max(2, int(math.ceil(0.001 * nf)))
        n_real = int((sizes >= thr).sum())
        big = [int(g) for g in order if sizes[g] >= thr][:MAX_PARTS]
        if not big:
            big = [int(g) for g in order[:MAX_PARTS]]
        capped = n_real > MAX_PARTS or (n_real == 0 and k > MAX_PARTS)
        part = np.full(k, -1, dtype=np.int64)
        part[big] = np.arange(len(big))
        small = np.flatnonzero(part < 0)
        if len(small):
            fc = mu.face_cross(m.positions, m.faces)
            area = np.linalg.norm(fc, axis=1) + 1e-30
            cen = m.positions.astype(np.float64)[m.faces].mean(axis=1)
            w = np.bincount(flab, weights=area, minlength=k)
            pc = np.stack([np.bincount(flab, weights=cen[:, c] * area, minlength=k) for c in range(3)], 1) / w[:, None]
            part[small] = _nearest_part(pc[small], pc[big])
        fpart = part[flab]
        forder = np.argsort(fpart, kind="stable")
        bounds_ = np.searchsorted(fpart[forder], np.arange(len(big) + 1))
        pieces = [mu.keep_faces(m, forder[bounds_[j]:bounds_[j + 1]]) for j in range(len(big))]
        o.data = pieces[0]
        made = [o.name]
        for j in range(1, len(pieces)):
            new = Obj(name=safe_name(f"{o.name}_{j + 1}"), kind="mesh", data=pieces[j], location=tuple(o.location),
                      rotation=tuple(o.rotation), scale=tuple(o.scale), materials=list(o.materials),
                      parent=o.parent, visible=o.visible)
            if isinstance(o.meta, dict) and "front" in o.meta:
                new.meta["front"] = list(o.meta["front"])
            made.append(scene.add(new).name)
        made_all += made
        merged = len(small)
        names = ", ".join(made) if len(made) <= 4 else f"{made[0]}, {made[1]}..{made[-1]}"
        line = f"separate {o.name}: {k:,} parts -> {len(made)} objects ({names})"
        if merged and capped:
            line += f"; the other {merged:,} merged into the nearest ({MAX_PARTS} objects at most)"
        elif merged:
            line += f"; {merged:,} tiny parts merged into the nearest"
        lines.append(line)
    changed = bool(made_all)
    return Result("\n".join(lines), data={"objects": made_all}, changed=changed)


@command("array", group="edit", summary="copies in a row (step x,y,z) or ring (--circle r)",
         args=[Arg("obj", "obj", "object name", kinds=GEOM),
               Arg("count", "int", "how many in total, the original included"),
               Arg("offset", "vec3", "step between copies in metres; left out = its width + 25% along x "
                                     "(one number = a step along x)",
                   default=None, single="x"),      # K18: 'array post 5 2' steps 2,0,0
               Arg("circle", "float", "ring radius in metres (0 = a row)", default=0, flag=True),
               Arg("join", "bool", "make one object instead of copies", default=False, flag=True)],
         example="array post 5 2,0,0")
@mu.quiet
def array_cmd(scene: Scene, obj, count, offset=None, circle=0, join=False):
    if is_all(obj):
        raise C3DError("array works on one object at a time, like: array rock 5")
    o = scene.get(obj)
    if o.kind not in GEOM:
        raise C3DError(f"'{o.name}' is {a_kind(o.kind)}; array works on meshes, points and splats")
    notes = []
    n = int(count)
    if n < 1 or n > MAX_ARRAY:
        n = min(max(n, 1), MAX_ARRAY)
        notes.append(f"count clamped to 1..{MAX_ARRAY}")
    size_one = _count(o)[0]
    if size_one * n > MAX_ARRAY_TRIS:
        n = max(1, MAX_ARRAY_TRIS // max(size_one, 1))
        notes.append(f"count lowered to {n} to stay under {MAX_ARRAY_TRIS // 1_000_000}M")
    if n == 1:
        return Result(f"array {o.name}: count 1 is just the original, nothing to do", changed=False)
    b = need_bounds(scene, [o], obj)
    c = (b[0] + b[1]) / 2
    radius = float(circle or 0.0)
    if not math.isfinite(radius):
        raise C3DError("array: --circle needs a radius in metres, like --circle 3")
    mats: List[np.ndarray] = []
    if radius > 0:
        radius = max(radius, 0.001)
        for k in range(n):
            ang = 360.0 * k / n
            mats.append(mat_t(c) @ mat_l(axis_angle(AXES["z"], ang)) @ mat_t((radius, 0.0, 0.0)) @ mat_t(-c))
        how = f"on a ring r={num(radius)}m around {vec(c[:2])}"
    else:
        if offset is None:
            dims = b[1] - b[0]
            w = float(dims[0]) if dims[0] > 1e-9 else float(max(dims.max(), 1.0))
            step = np.array([w * 1.25, 0.0, 0.0])
        else:
            step = np.asarray(offset, dtype=np.float64)
            if not np.all(np.isfinite(step)):
                raise C3DError("array: --offset needs 3 numbers, like --offset 2,0,0")
        for k in range(n):
            mats.append(mat_t(step * k))
        how = f"step {vec(step)}"
    w0 = scene.world_matrix(o)
    if join:
        try:
            inv = np.linalg.inv(w0)
        except np.linalg.LinAlgError:
            raise C3DError(f"'{o.name}' has zero scale; fix it with: scale {o.name} 1")
        rel = [inv @ t @ w0 for t in mats]
        if o.kind == "mesh":
            parts = [mesh_transformed(o.data, r) for r in rel]
            out = mu.concat_meshes(parts)
            out.smooth = o.data.smooth
            o.data = out
        elif o.kind == "points":
            tmp = [Obj(name="t", kind="points", data=o.data)] * n
            o.data = join_points(tmp, rel)
        else:
            tmp = [Obj(name="t", kind="splats", data=o.data)] * n
            o.data, _ = join_splats(tmp, rel)
        total, unit = _count(o)
        msg = f"array {o.name}: {n} copies joined, {how} ({total:,} {unit})"
        names = [o.name]
    else:
        names = [o.name]
        for k in range(1, n):
            new = copy.deepcopy(o)
            new.name = safe_name(f"{o.name}_{k + 1}")
            scene.add(new)
            set_world(scene, new, mats[k] @ w0)
            names.append(new.name)
        if not np.allclose(mats[0], np.eye(4)):
            set_world(scene, o, mats[0] @ w0)
        msg = f"array {o.name}: {n} objects {how} ({names[0]}..{names[-1]})"
    if notes:
        msg += f" ({'; '.join(notes)})"
    return Result(msg, data={"names": names, "count": n})

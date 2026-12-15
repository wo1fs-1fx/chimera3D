"""Object transforms and object-level commands.

move rotate scale size fit center ground upaxis face apply unrig duplicate delete rename
hide show join separate array

Transforms change an object's location/rotation/scale (Euler XYZ degrees);
geometry stays in local space. Sizes, centres and the floor are measured in
world space. Every world-space operation is "left-multiply the world matrix,
then decompose back to location/rotation/scale"; when that cannot be written as
rotation+scale (non-uniform scale of a rotated object) the leftover shear is
baked into the geometry, so the result is always exact.

A rigged mesh (chimera3d/rig.py) keeps its skeleton through all of these: transforms change only
its TRS, which the skeleton's root carries on export; apply and a baked shear fold their matrix into
its rig's root; a duplicate or an array copy gets a skeleton of its own; separate's pieces share
theirs; join keeps it only for one skeleton's own parts whose skins fit in one
(rig.joinable), array --join never; unrig drops it.

Turns (rotate, face, upaxis) go around one object's origin (where its own 0,0,0
is: an imported prop's grip or base) when that lies on its world box and is off
its centre, as in Blender, else around the box centre (default_pivot); rotate
--about names another point. Parts stack and stick out with move --onto <obj>
--side front (stand_on; add --onto --side calls it too; --onto all, floor and a
list, range or wildcard, on top of all of them together, go through
primitives.onto_base for both); ground leaves a part that rests on another, sits
on its side or hangs under it (held_by; a floor plane at z=0 is the floor) unless
--force, and scale, fit and size keep it there (_resize_anchor) and carry what
rides on its top with it, a whole stack (_stack_on, _carry_stack); move and center
say when a part ends up inside another (inside_of), never with a line that sinks it
under the floor or stacks two parts of about the same box. delete and join take
lists, ranges and wildcards (Scene.pick). Geometry baked by a matrix (apply, a
shear, mirror) turns the ways it faces and points with it (carry_axes:
meta['front'], meta['shape']['axis']); face and rotate say when a ring or a sign add
made lies flat or stands sideways (lies_flat, standing_way).
"""
from __future__ import annotations

import copy
import difflib
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import mesh_utils as mu
from .. import rig
from ..registry import UNIT_WORDS, Arg, C3DError, Result, command, number
from ..scene import (Group, Mesh, Obj, Points, Scene, Splats, euler_to_matrix3, fmt_num, group_word,
                     quat_to_matrix3, range_note, transform_normals, transform_points)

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
    """'all' (or '*', 'everything'), or a Group: a list, range or wildcard of objects the parser handed over, which a
    command reads as 'all' over those objects only (all_word names it)."""
    return isinstance(name, Group) or (name is not None and str(name).strip().lower() in ALL_WORDS)


def all_word(name) -> str:
    """How an answer names what 'all' took: 'all', or a group as it runs in one word ('post1..post6', 'post1,post2'
    for 'post1 and post2': scene.group_word), so a line it offers works on those objects only."""
    if isinstance(name, Group):
        return str(name).strip()
    w = str(name or "").strip()
    if not w or w.lower() in ALL_WORDS or not re.search(r"[,*?+&;\s]|\.\.", w):
        return "all"
    return group_word(w) or "all"


def resolve(scene: Scene, name, allow: Optional[Sequence[str]] = None,
            all_kinds: Sequence[str] = GEOM, verb: str = "this") -> List[Obj]:
    """Objects for an 'obj' argument: one name, 'all' (= every object of all_kinds), or a list, range or wildcard
    (post1,post2, post1..post6, post*: Scene.group, what 'all' takes of those objects; a name typed in it whole is
    that object, as alone)."""
    if scene.is_group(name) and scene.names_any(name):  # (one that names nothing: the lookup below, as any word)
        return scene.group(name, all_kinds, named=allow, verb="" if verb == "this" else verb)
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
        return f"{all_word(name)} ({len(objs)} objects)" if len(objs) != 1 else objs[0].name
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
            carry_axes(o, k)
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


# ---------------------------------------------------------------- where a turn goes around (rotate, face, upaxis)

def origin_of(scene: Scene, o: Obj) -> np.ndarray:
    """An object's origin in the world: where its own 0,0,0 is. An import's is the file's (often a prop's grip or
    base, the feet of a character); a shape's or a text's is its centre; join and apply put it at world 0,0,0."""
    return np.asarray(scene.world_matrix(o)[:3, 3], dtype=np.float64).copy()


def pivot_tol(b) -> float:
    """How far an origin may be from a box and still lie on it, or from its centre and still be the centre: 1% of
    the longest side, 1 mm at least (the Studio's viewer.js turnPivot uses the same)."""
    d = np.asarray(b[1], dtype=np.float64) - np.asarray(b[0], dtype=np.float64)
    m = float(d.max()) if d.size else 0.0
    return max(0.001, 0.01 * m) if math.isfinite(m) else 0.001


def default_pivot(scene: Scene, objs: Sequence[Obj], b) -> Tuple[np.ndarray, str]:
    """Where rotate, face and upaxis turn objs when no point is named -> (point, 'origin' | 'centre'). One geometry
    object turns about its origin when that lies on its world box b (within pivot_tol) and is more than pivot_tol
    from the box centre (Blender's pivot: a prop's grip, a model's base; what models expect), else about the box
    centre (a shape's origin is its centre anyway; a scan whose origin is far off it). Several objects turn about
    the centre of their box together; a light, camera or empty about its origin."""
    if b is None:
        return origin_of(scene, objs[0]), "centre"
    c = (np.asarray(b[0], dtype=np.float64) + np.asarray(b[1], dtype=np.float64)) / 2
    if len(objs) == 1 and objs[0].kind in GEOM:
        org = origin_of(scene, objs[0])
        tol = pivot_tol(b)
        if np.all(org >= b[0] - tol) and np.all(org <= b[1] + tol) and float(np.linalg.norm(org - c)) > tol:
            return org, "origin"
    return c, "centre"


_PIVOT_ARTICLES = ("the", "its", "it's", "a", "an", "his", "her", "their", "this")
_ORIGIN_WORDS = ("origin", "own", "pivot", "own origin", "origin point", "pivot point", "own pivot", "object origin")
_CENTRE_WORDS = ("center", "centre", "middle", "box", "bbox", "bounds", "box center", "box centre", "bounding box",
                 "center point", "centre point", "own center", "own centre", "own middle", "in place", "in-place",
                 "inplace", "place", "itself")
_WORLD_WORDS = ("world", "zero", "world origin", "world center", "world centre", "scene origin", "scene center",
                "scene centre", "world zero")


def read_pivot(scene: Scene, text) -> Optional[Tuple[str, object]]:
    """A point to turn around, as typed for rotate --about (or after 'around' / 'about' in its axis text):
    ('origin', None) its own origin (origin, own, pivot); ('centre', None) the centre of its box (center, centre,
    middle, box, in place); ('point', xyz) a world point (x,y,z in metres; world, zero, world origin = 0,0,0);
    ('object', obj) another object's box centre (an orbit). None when the words name none of these (an axis, an
    angle). A keyword wins over an object of that name."""
    if text is None:
        return None
    words = _plain(text).split()
    while len(words) > 1 and words[0] in _PIVOT_ARTICLES:
        words = words[1:]
    s = " ".join(words)
    if not s:
        return None
    if s in _ORIGIN_WORDS:
        return "origin", None
    if s in _CENTRE_WORDS:
        return "centre", None
    if s in _WORLD_WORDS:
        return "point", np.zeros(3)
    toks = num_tokens(s, glue=LENGTH)
    if len(toks) == 3:
        try:
            p = np.asarray([_metres(t) for t in toks], dtype=np.float64)
        except ValueError:
            p = None
        if p is not None and np.all(np.isfinite(p)):
            return "point", p
    low = {k.lower(): k for k in scene.objects}
    if s in low:
        return "object", scene.objects[low[s]]
    return None


_PIVOT_TRIGGERS = ("around", "about", "round", "at", "on", "pivot", "pivoting", "pivoted", "pivots")


def _pivot_in_text(scene: Scene, text, about: Optional[str]) -> Optional[Tuple[str, Tuple[str, object]]]:
    """Pivot words a model left in rotate's axis text, read only when the strict reading failed -> (axis text
    without them, read_pivot(...)) or None: 'z 180 around the origin', '90 about its centre', 'z 90 at 0,0,1',
    'z 90 in place'; --about given as 'the' / 'its' with the pivot word in the text ('--about the origin': the
    parser gives a flag one word; one number of a point is _about_split's). Never an axis ('90 around z' stays a
    turn about z)."""
    toks = _plain(text).split()
    a = None if about is None else str(about).strip().lower()
    if a is not None and a in _PIVOT_ARTICLES:               # '--about the origin': the word went into the text
        for n in (3, 2, 1):
            if len(toks) > n:
                for rest, tail in ((toks[:-n], toks[-n:]), (toks[n:], toks[:n])):
                    p = read_pivot(scene, " ".join([a] + tail))
                    if p is not None:
                        return " ".join(rest), p
        return None
    if len(toks) > 2 and toks[-2:] == ["in", "place"]:       # 'rotate rock z 90 in place'
        return " ".join(toks[:-2]), ("centre", None)
    for i in range(len(toks) - 1, -1, -1):
        if toks[i] not in _PIVOT_TRIGGERS:
            continue
        tail = toks[i + 1:]
        for n in range(len(tail), 0, -1):
            p = read_pivot(scene, " ".join(tail[:n]))
            if p is not None:
                return " ".join(toks[:i] + tail[n:]), p
    return None


def _bad_about(about, name: str) -> C3DError:
    return C3DError(f"rotate: can't read --about '{str(about).strip()}'. It takes origin (its own origin), center "
                    f"(the middle of its box), a point x,y,z or another object's name, like: "
                    f"rotate {name} z 180 --about origin")


def named_pivot(scene: Scene, objs: Sequence[Obj], b, piv: Tuple[str, object]
                ) -> Tuple[Optional[np.ndarray], str, Optional[Obj]]:
    """read_pivot's answer as a world point -> (point, kind, the other object or None). The point is None for
    'origin' with several objects: each turns about its own origin. An object named as the pivot turns the others
    about its box centre ('rotate all z 90 --about earth': earth turns in place, the rest orbit it)."""
    kind, val = piv
    if kind == "object" and len(objs) == 1 and objs[0] is val:     # 'rotate moon z 90 --about moon': in place
        kind = "centre"
    if kind == "origin":
        return (origin_of(scene, objs[0]) if len(objs) == 1 else None), "origin", None
    if kind == "centre":
        if b is None:
            return origin_of(scene, objs[0]), "centre", None
        return (np.asarray(b[0], dtype=np.float64) + np.asarray(b[1], dtype=np.float64)) / 2, "centre", None
    if kind == "object":
        x = val
        xb = world_bounds(scene, [x])
        p = origin_of(scene, x) if xb is None else (xb[0] + xb[1]) / 2
        return np.asarray(p, dtype=np.float64), "object", x
    return np.asarray(val, dtype=np.float64), "point", None


def turn_objects(scene: Scene, objs: Sequence[Obj], r: np.ndarray, pivot: Optional[np.ndarray]) -> None:
    """Turn objs by the 3x3 r about a world point; pivot None: each top-level object about its own origin."""
    if pivot is None:
        for o in top_level(scene, objs):
            transform_objects(scene, [o], about(origin_of(scene, o), r))
    else:
        transform_objects(scene, objs, about(pivot, r))


# ============================================================== baking geometry

def mesh_transformed(mesh: Mesh, m: np.ndarray) -> Mesh:
    """A copy of mesh with a 4x4 baked in (normals too; winding flips for mirror maps)."""
    a = m[:3, :3]
    det = float(np.linalg.det(a))
    pos = transform_points(m, mesh.positions) if mesh.n_verts else mesh.positions.copy()
    attrs = {k: v.copy() for k, v in mu.vertex_attrs(mesh).items()}
    attrs.update({k: v.copy() for k, v in mu.skin_attrs(mesh).items()})   # (bone influences: same vertices)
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
        rig.baked(o, m)                     # (a skeleton's root goes with its vertices)


def _added_at(o: Obj):
    """The place add gave a part (meta['shape']['at'], in add's record of its shape), else None."""
    sh = o.meta.get("shape") if isinstance(o.meta, dict) else None
    return sh.get("at") if isinstance(sh, dict) else None


def as_added(o: Obj) -> bool:
    """o stands just as add made it (meta['shape']['at'], the place add gave it): no turn, no scale and that place, so
    apply has nothing to bake (its origin is its centre, as add makes every part; baking that would only move the
    origin off it, to 0,0,0). A part moved, turned or resized since is baked as before ('move rifle ...; apply rifle'
    puts its origin at 0,0,0)."""
    at = _added_at(o)
    if o.parent or not isinstance(at, (list, tuple)) or len(at) != 3:
        return False
    try:
        placed = np.asarray(at, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return bool(np.all(np.isfinite(placed)) and np.allclose(o.location, placed, rtol=0.0, atol=1e-9)
                and np.allclose(o.rotation, 0.0, atol=1e-9) and np.allclose(o.scale, 1.0, rtol=0.0, atol=1e-9))


def bake_object(scene: Scene, o: Obj) -> bool:
    """Bake the object's own location/rotation/scale into its geometry (children keep
    their place). Returns False when it already had none."""
    m = o.local_matrix()
    if np.allclose(m, np.eye(4), atol=1e-12):
        return False
    o.data = data_transformed(o, m)
    rig.baked(o, m)                         # (a skeleton's root goes with its vertices)
    carry_axes(o, m)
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


# ---------------------------------------------------------------- parts on parts: what holds an object, what it is in

SIDES = {"top": (2, 1.0), "bottom": (2, -1.0), "front": (1, -1.0), "back": (1, 1.0), "left": (0, -1.0),
         "right": (0, 1.0)}                                  # face of a box: (axis, which end)
SIDE_AXIS = {"top": "+z", "bottom": "-z", "front": "-y", "back": "+y", "left": "-x", "right": "+x"}
SIDE_SYNONYMS = {"-y": "front", "forward": "front", "forwards": "front", "y": "back", "+y": "back",
                 "behind": "back", "rear": "back", "-x": "left", "x": "right", "+x": "right", "z": "top",
                 "+z": "top", "up": "top", "above": "top", "-z": "bottom", "down": "bottom", "under": "bottom",
                 "below": "bottom", "underneath": "bottom", "beneath": "bottom"}
HOLD_SHARE = 0.25          # a part may sink this share of its own size into what holds it (a sphere on a sphere)


def side_word(word) -> Optional[str]:
    """A face of a box as typed (move --side, add --side): top front back left right bottom, or -y y -x x z -z,
    forward behind up under ... -> the face, or None; 'the front', 'its front', 'front side' and 'front face' too
    (a tool call's words). A str option read here, never a choice arg: the parser would hand a choice option the
    bare words of 'move left 2' and 'move up 0.5'."""
    w = " ".join(str(word or "").strip().lower().split())
    w = re.sub(r"\s+(?:side|face)$", "", re.sub(r"^(?:the|its)\s+", "", w))
    return w if w in SIDES else SIDE_SYNONYMS.get(w)


def _overlap(a0, a1, b0, b1) -> float:
    return float(min(a1, b1) - max(a0, b0))


def _family(scene: Scene, o: Obj) -> set:
    """o's name, its parents' up the chain and those of everything parented under it."""
    out = {o.name}
    p = o.parent
    while p and p in scene.objects and p not in out:
        out.add(p)
        p = scene.objects[p].parent
    kids: Dict[str, List[str]] = {}
    for x in scene.objects.values():
        if x.parent:
            kids.setdefault(x.parent, []).append(x.name)
    stack = [o.name]
    while stack:
        for k in kids.get(stack.pop(), []):
            if k not in out:
                out.add(k)
                stack.append(k)
    return out


def _others(scene: Scene, o: Obj) -> List[Tuple[Obj, tuple]]:
    """(object, world box) of every other visible geometry object, not o's parents or children (they move with
    it). One bounds computation each: ground, move and center use it for one object, never the summary."""
    skip = _family(scene, o)
    out = []
    for x in scene.objects.values():
        if x.name in skip or x.kind not in GEOM or not x.visible:
            continue
        xb = world_bounds(scene, [x])
        if xb is not None:
            out.append((x, xb))
    return out


def _side_contact(b, xb) -> Optional[str]:
    """The side face of box xb that box b sits on: it touches that face or sinks into it by at most HOLD_SHARE of
    its own size along that axis, overlaps xb along the other level axis, its middle height is within xb's, and it
    is the lower of the two (a nose on a head, an arm on a body; not two crates side by side)."""
    lo, hi = b
    xl, xh = xb
    cz = float(lo[2] + hi[2]) / 2
    if not xl[2] <= cz <= xh[2] or not float(hi[2] - lo[2]) < float(xh[2] - xl[2]):
        return None
    for side in ("front", "back", "left", "right"):
        k, sg = SIDES[side]
        j = 1 - k
        if _overlap(lo[j], hi[j], xl[j], xh[j]) <= 1e-9:
            continue
        e = float(hi[k] - lo[k])
        sink = float(xh[k] - lo[k]) if sg > 0 else float(hi[k] - xl[k])
        if -max(GROUND_MIN, 0.02 * e) <= sink <= HOLD_SHARE * e:
            return side
    return None


def held_by(scene: Scene, o: Obj, b=None) -> Optional[Tuple[Obj, str]]:
    """What o rests on when it is not on the floor -> (X, 'on') when its bottom sits on X's top (their footprints
    overlap, X starts lower or is a plane or board no thicker than the tolerance, and o's bottom is within 2% of its
    height (3 mm at least) above X's top or sunk at most a quarter of its height into it: a snowman's spheres, a box
    on a shelf), (X, 'front' | 'back' | 'left' | 'right') when it sits on that side of X (move --onto X --side front
    puts a nose there), or (X, 'under') when it hangs under X (footprints overlap, X reaches higher or is a plane,
    and o's top is at X's bottom or sunk at most a quarter of its height into it: move --onto X --side bottom puts a
    lamp there); None when it stands on the floor or nothing holds it. Resting on wins over a side, a side over
    hanging; the highest top wins. Something whose top is at the floor (z=0, within is_grounded's tolerance: a floor
    plane, a slab sunk into the ground) holds nothing on it, as ground puts the part on it anyway (a ball pushed 5 cm
    through a floor plane is under the floor, not resting on it); nothing hangs under something whose bottom is at
    the floor (that part is under the floor). Other visible geometry only, never o's parents or children; one bounds
    computation per object (ground and the agent's floor facts use it, never the scene summary)."""
    if o.kind not in GEOM:
        return None
    b = world_bounds(scene, [o]) if b is None else b
    if b is None or is_grounded(b):
        return None
    return _held_in(b, _others(scene, o))


def _footprints_meet(b, xb) -> bool:
    """Boxes b and xb overlap seen from above (x and y)."""
    return (_overlap(b[0][0], b[1][0], xb[0][0], xb[1][0]) > 1e-9 and
            _overlap(b[0][1], b[1][1], xb[0][1], xb[1][1]) > 1e-9)


def _on_top_of(b, xb) -> bool:
    """Box b rests on box xb's top, as held_by reads it: their footprints overlap, xb starts lower or is a plane (no
    thicker than b's tolerance: 2% of b's height, 3 mm at least), xb's top is off the floor (a floor plane at z=0 is
    the floor, as is_grounded's tolerance reads it), and b's bottom is within that tolerance over xb's top or sunk at
    most HOLD_SHARE of its height into it."""
    lo, hi = b
    xl, xh = xb
    if not _footprints_meet(b, xb):
        return False
    h = float(hi[2] - lo[2])
    tol = max(GROUND_MIN, 0.02 * h)
    thin = float(xh[2] - xl[2]) <= tol                     # a plane (a shelf, a stage) has no height of its own
    return abs(float(xh[2])) > _floor_tol(b, GROUND_SHARE) and (xl[2] < lo[2] or thin) and \
        xh[2] - HOLD_SHARE * h <= lo[2] <= xh[2] + tol


def _hangs_under(b, xb) -> bool:
    """Box b hangs under box xb, as held_by reads it: their footprints overlap, xb reaches higher or is a plane, xb's
    bottom is off the floor, and b's top is at xb's bottom or sunk at most HOLD_SHARE of b's height into it."""
    lo, hi = b
    xl, xh = xb
    if not _footprints_meet(b, xb):
        return False
    h = float(hi[2] - lo[2])
    tol = max(GROUND_MIN, 0.02 * h)
    thin = float(xh[2] - xl[2]) <= tol
    return abs(float(xl[2])) > _floor_tol(b, GROUND_SHARE) and (xh[2] > hi[2] or thin) and \
        xl[2] - tol <= hi[2] <= xl[2] + HOLD_SHARE * h


def _held_in(b, others: Sequence[Tuple[Obj, tuple]]) -> Optional[Tuple[Obj, str]]:
    """held_by's reading of box b among (object, world box) pairs: resting on (the highest top) wins over a side, a
    side over hanging under."""
    best, top, side, under = None, -math.inf, None, None
    for x, xb in others:
        if _on_top_of(b, xb):
            if xb[1][2] > top:
                best, top = x, float(xb[1][2])
            continue
        if side is None:
            rel = _side_contact(b, xb)
            if rel is not None:
                side = (x, rel)
        if under is None and _hangs_under(b, xb):
            under = (x, "under")
    return (best, "on") if best is not None else (side or under)


ALIKE_SHARE = 0.8         # inside_of: X's own box this much inside o's too: the same box, neither is inside the other


def _padded(b) -> Tuple[np.ndarray, np.ndarray]:
    """A world box with each side 1 mm at least (about its middle), so a flat part has a volume."""
    c = (np.asarray(b[0], dtype=np.float64) + np.asarray(b[1], dtype=np.float64)) / 2
    half = np.maximum((np.asarray(b[1], dtype=np.float64) - np.asarray(b[0], dtype=np.float64)) / 2, 0.0005)
    return c - half, c + half


def inside_of(scene: Scene, o: Obj, b=None) -> Optional[Tuple[Obj, float, Optional[str]]]:
    """The other object whose box holds most of o's box, when that is more than half of it -> (X, share 0-1, the
    face of X o is nearest: 'top', 'front' ...; with the same middle, the face the part points to (a nose), else
    'top'), else None. Each side of o counts as 1 mm at least, so a flat part has a volume. move and center say
    so: a part put inside another by a wrong number. The face is never one that would put o under the floor or
    lift it off it (_inside_face): 'top' or None (no face to name) then. When X's own box is at least ALIKE_SHARE
    inside o's too, or no bigger than o's, the two have about the same box (a 1 m ball and a 1 m cone left at the
    origin): neither is inside the other, the misplaced one may be X, so the face is 'same' (inside_note: only that
    they overlap, no line). One bounds computation per other object, never the scene summary."""
    if o.kind not in GEOM:
        return None
    b = world_bounds(scene, [o]) if b is None else b
    if b is None:
        return None
    c = (b[0] + b[1]) / 2
    lo, hi = _padded(b)
    vol = float(np.prod(hi - lo))
    best = None
    for x, xb in _others(scene, o):
        d = np.minimum(hi, xb[1]) - np.maximum(lo, xb[0])
        if np.any(d <= 0):
            continue
        share = float(np.prod(d)) / vol
        if share > 0.5 and (best is None or share > best[1]):
            best = (x, share, xb)
    if best is None:
        return None
    x, share, xb = best
    xlo, xhi = _padded(xb)
    xvol = float(np.prod(xhi - xlo))
    common = np.minimum(hi, xhi) - np.maximum(lo, xlo)
    if xvol <= vol or float(np.prod(np.maximum(common, 0.0))) >= ALIKE_SHARE * xvol:
        return x, share, "same"                  # (never a line that stacks it on something no bigger than itself)
    v = (c - (xb[0] + xb[1]) / 2) / np.maximum((xb[1] - xb[0]) / 2, 1e-9)
    if float(np.abs(v).max()) < 0.05:            # the same middle: the way the part points (a nose), else its top
        u = _part_axis(scene, o)
        v = u if u is not None and float(np.abs(u).max()) > 0.9 else np.array([0.0, 0.0, 1.0])
    k = int(np.argmax(np.abs(v)))
    side = next(s for s, (ax, sg) in SIDES.items() if ax == k and sg * float(v[k]) > 0)
    return x, share, _inside_face(side, b, xb)


def _inside_face(side: str, b, xb) -> Optional[str]:
    """The face inside_of names, checked against the floor: hung under X (bottom) a part would go under the floor
    when X stands low (a gem resting in a crate): then on X's top when X is at most twice its height (a snowman's
    ball inside the one below), else None (a chair in a room: no face fits); and a part standing on the floor is
    never sent to a side face, which would lift it to X's middle height (a chair by a room's wall)."""
    h = float(b[1][2] - b[0][2])
    if side == "bottom" and float(xb[0][2]) - h < -_floor_tol(b, NEAR_SHARE):
        return "top" if float(xb[1][2] - xb[0][2]) <= 2 * h else None
    if side not in ("top", "bottom") and is_grounded(b):
        return None
    return side


def inside_note(o: Obj, ins) -> str:
    """'it is now mostly inside bottom (71% of its box): to rest it on bottom instead: move middle --onto bottom';
    with no face to name only the fact: 'it is now inside room (100% of its box)'; two parts with about the same box
    (face 'same'): 'it overlaps nose (about the same box)', never a line that stacks one on the other."""
    x, share, side = ins
    if side == "same":
        return f"it overlaps {x.name} (about the same box)"
    how = "inside" if share >= 0.995 else "mostly inside"
    if side is None:
        return f"it is now {how} {x.name} ({int(round(share * 100))}% of its box)"
    if side == "top":
        fix, what = f"move {o.name} --onto {x.name}", f"to rest it on {x.name} instead"
    elif side == "bottom":
        fix, what = f"move {o.name} --onto {x.name} --side bottom", f"to hang it under {x.name} instead"
    else:
        fix, what = f"move {o.name} --onto {x.name} --side {side}", f"to put it on {x.name}'s {side} instead"
    return f"it is now {how} {x.name} ({int(round(share * 100))}% of its box): {what}: {fix}"


_NO_AXIS = ("cube", "sphere", "ico")          # shapes add makes that point nowhere: placed by --side, never turned
_ENDS_ALIKE = ("cylinder", "capsule", "tube", "torus")   # the same turned end over end: hung under as they stand


def shape_of(o: Obj) -> Optional[Tuple[str, Optional[np.ndarray]]]:
    """add's record of a shape, meta['shape'] = {'kind': 'cone', 'axis': [0, 0, 1]} (the local way its tip, hole or
    face points), read defensively -> (kind, unit axis or None), or None when there is none (an import, a text, a
    shape added before add kept it)."""
    m = o.meta.get("shape") if isinstance(o.meta, dict) else None
    if not isinstance(m, dict) or not isinstance(m.get("kind"), str):
        return None
    axis = None
    try:
        v = np.asarray(m.get("axis"), dtype=np.float64).reshape(3)
        n = float(np.linalg.norm(v))
        if math.isfinite(n) and n > 1e-9:
            axis = v / n
    except (TypeError, ValueError):
        axis = None
    return m["kind"].strip().lower(), axis


def _part_axis(scene: Scene, o: Obj) -> Optional[np.ndarray]:
    """The world way a part points, for --side: meta['shape']'s axis (none for a cube, sphere or ico); a text or a
    model whose front is known (meta['front'], set by face and upaxis): its front; else its own z axis (a cone's
    tip, a cylinder's length, a disc's face)."""
    w = scene.world_matrix(o)[:3, :3]
    shp = shape_of(o)
    m = o.meta if isinstance(o.meta, dict) else {}
    if shp is not None:
        if shp[0] in _NO_AXIS:
            return None
        v = w @ (shp[1] if shp[1] is not None else np.array([0.0, 0.0, 1.0]))
    elif "text" in m or "front" in m:
        v = w @ own_front(o)
    else:
        v = w @ np.array([0.0, 0.0, 1.0])
    n = float(np.linalg.norm(v))
    return v / n if math.isfinite(n) and n > 1e-12 else None


def _facing_known(o: Obj, u: Optional[np.ndarray], panel: bool, k: int) -> bool:
    """Whether u (_part_axis) is the way the part really faces: add's recorded axis, a text's or a faced model's
    front, or its own z when that crosses a flat part along its thin side k (the face of a plane, a disc, a sign
    modelled lying flat). Else its own z says nothing about it (an import standing as it was modelled)."""
    if u is None:
        return False
    m = o.meta if isinstance(o.meta, dict) else {}
    if shape_of(o) is not None or "text" in m or "front" in m:
        return True
    return panel and abs(float(u[k])) > 0.9


def _turn_to(u: np.ndarray, n: np.ndarray) -> Tuple[np.ndarray, str, float]:
    """The smallest turn that takes direction u to n (180 about z when u points straight back from a level n, so a
    text stays upright) -> (3x3, axis word for answers, degrees)."""
    c = float(np.clip(u @ n, -1.0, 1.0))
    if c < -0.9999:
        ax, ang = (AXES["z"] if abs(float(n[2])) < 0.5 else AXES["x"]).copy(), 180.0
    else:
        ax = np.cross(u, n)
        ax = ax / np.linalg.norm(ax)
        ang = math.degrees(math.acos(c))
    name = next((k for k, v in AXES.items() if np.allclose(np.abs(ax), np.abs(v), atol=1e-6)), None)
    if name is not None and float(ax @ AXES[name]) < 0:
        ax, ang = -ax, -ang
    return axis_angle(ax, ang), name or vec(ax), ang


def stand_on(scene: Scene, objs: Sequence[Obj], base: Obj, side: str = "top") -> Dict[str, object]:
    """Put objs (already in the scene) on one face of base's world box, centred on that face. move --onto --side
    uses it, and so does add --onto --side (it builds the shape, then calls this). side (or a side_word): top (its
    bottom on base's top, centred in x and y: what --onto always did), bottom (hung under it: its top on base's bottom,
    centred in x and y), front back left right (-y +y -x +x: its inner face on that face of base's box, centred on
    it in the other two axes). On a side, one geometry part is first turned about its own box centre, by the
    smallest turn (180 about z when it points straight in), so the way it points looks out of that face
    (_part_axis: meta['shape']['axis'], a text's or a faced model's front, else its own z: a cone's tip, a
    cylinder's length, a disc's face). It is not turned when it already points out (within 1 degree), when it is a
    panel already facing out (its thinnest side lies along that axis and is under half its middle one: a sign) and
    its face is not known to point into base (a text's front, a disc's or plane's face: that one gets half a turn
    about z, _facing_known), when it has no axis (a cube, sphere or ico add made), on top, or for several objects,
    lights, cameras and empties (placed only). Hung under (bottom), it is turned only when its known tip or face
    looks up into base (a cone under a roof: half a turn about x, so the icicle points down); a cylinder, capsule,
    tube or torus looks the same either way and hangs as it stands. Children follow. C3DError when base is one of
    objs, an object has no box or side is no face.
    -> {'side': face, 'delta': [x, y, z] (the move after the turn), 'turned': (axis word, degrees) or None,
    'kept': 'out' | 'panel' | 'no axis' | None (why it was not turned), 'bounds': (lo, hi) of objs after}."""
    face = side_word(side)
    if face is None:
        raise C3DError(f"--side takes top, front, back, left, right or bottom (or -y, y, -x, x, z, -z), not '{side}'")
    if any(o.name == base.name for o in objs):
        raise C3DError(f"{base.name} can not stand on itself. name another object to stand it on")
    bb, b = world_bounds(scene, [base]), world_bounds(scene, objs)
    if bb is None or b is None:
        raise C3DError(f"{base.name if bb is None else objs[0].name} has no geometry to stand on")
    k, sg = SIDES[face]
    turned, kept = None, None
    if face != "top" and len(objs) == 1 and objs[0].kind in GEOM:
        o = objs[0]
        n = np.zeros(3)
        n[k] = sg
        u = _part_axis(scene, o)
        d = b[1] - b[0]
        panel = int(np.argmin(d)) == k and float(d[k]) < 0.5 * float(np.sort(d)[1])
        if face == "bottom":                   # hung under: turned only when its tip or face looks up into base
            sh = shape_of(o)
            if u is not None and float(u @ n) < -0.5 and _facing_known(o, u, panel, k) and \
                    not (sh is not None and sh[0] in _ENDS_ALIKE):
                r, word, ang = _turn_to(u, n)
                transform_objects(scene, [o], about((b[0] + b[1]) / 2, r))
                turned = (word, ang)
                b = world_bounds(scene, objs)
        elif u is not None and float(u @ n) >= math.cos(math.radians(1.0)):
            kept = "out"
        elif panel and not (_facing_known(o, u, panel, k) and float(u @ n) < -0.5):
            kept = "panel"                     # a sign against the face (its face, if known, does not look in)
        elif u is None:
            kept = "no axis"
        else:
            r, word, ang = _turn_to(u, n)
            transform_objects(scene, [o], about((b[0] + b[1]) / 2, r))
            turned = (word, ang)
            b = world_bounds(scene, objs)
    delta = (bb[0] + bb[1]) / 2 - (b[0] + b[1]) / 2
    delta[k] = (bb[1][k] - b[0][k]) if sg > 0 else (bb[0][k] - b[1][k])
    transform_objects(scene, objs, mat_t(delta))
    return {"side": face, "delta": [float(x) for x in delta], "turned": turned, "kept": kept,
            "bounds": world_bounds(scene, objs)}


def _z2(v) -> str:
    """A height with 2 decimals, never '-0.00' (a bottom put on the floor can land a hair under it)."""
    return f"{round(float(v), 2) + 0.0:.2f}"


def side_text(res: Dict[str, object], base: Obj) -> str:
    """stand_on's result in words: 'on top of bottom, centred (bottom z=1.00, top z=1.70, center 0,0,1.35)', 'on the
    front (-y) of head, centred, turned 90 about x so it points out (y -0.35..-0.25, center 0,-0.3,1.95)', 'under
    roof, centred, turned 180 about x so it points down (top z=3.00, bottom z=2.60, center 0,0,2.8)'. Hung under or
    on a side of something low (centred on that face's height), it says when its bottom ends under the floor: ',
    0.20m under the floor now'."""
    face = res["side"]
    lo, hi = res["bounds"]
    c = (lo + hi) / 2
    if face == "top":
        return f"on top of {base.name}, centred (bottom z={_z2(lo[2])}, top z={_z2(hi[2])}, center {vec(c)})"
    # (under something that stands on the floor, or on a low bench's front: in the floor)
    sunk = f", {_z2(-lo[2])}m under the floor now" if lo[2] < -_floor_tol(res["bounds"], GROUND_SHARE) else ""
    if face == "bottom":
        how = (f", turned {num(res['turned'][1])} about {res['turned'][0]} so it points down"
               if res["turned"] is not None else "")
        return f"under {base.name}, centred{how} (top z={_z2(hi[2])}, bottom z={_z2(lo[2])}, center {vec(c)}){sunk}"
    k = SIDES[face][0]
    how = ""
    if res["turned"] is not None:
        how = f", turned {num(res['turned'][1])} about {res['turned'][0]} so it points out"
    elif res["kept"] == "out":
        how = ", already pointing out"
    elif res["kept"] == "panel":
        how = ", its flat side already facing out"
    return (f"on the {face} ({SIDE_AXIS[face]}) of {base.name}, centred{how} ({'xyz'[k]} {num(lo[k])}..{num(hi[k])}, "
            f"center {vec(c)}){sunk}")


_SIDE_OF = re.compile(r"^(onto|on\s+to|on|against|to|at)\s+(?:the\s+)?(\S+)(?:\s+side|\s+face)?\s+of\s+"
                      r"(?:the\s+)?(\S+)$")                                  # 'onto the front of head'
_SIDE_POSS = re.compile(r"^(onto|on\s+to|on|against|to|at)\s+(?:the\s+)?(\S+?)(?:'s|’s|'|’)\s+(\S+)"
                        r"(?:\s+side|\s+face)?$")                            # "onto head's front"


def _side_in_words(text, names) -> Tuple[Optional[str], Optional[str], bool]:
    """'on the front of head', 'onto the left side of body', "onto head's front", 'to the front of head' -> (face,
    object: its name, or the word as typed when no object has it, for the caller's lookup to say so, loose);
    'front', 'the front side', 'on the front' -> (face, None, False); else (None, None, False). loose: the words
    were 'to' or 'at', which may mean beside it rather than on it ('to the left of table')."""
    s = " ".join(_plain(text).split())
    for rx, f, w in ((_SIDE_OF, 2, 3), (_SIDE_POSS, 3, 2)):
        m = rx.match(s)
        if m and side_word(m.group(f)):
            return side_word(m.group(f)), names.get(m.group(w), m.group(w)), m.group(1) in ("to", "at")
    m = re.match(r"^(?:(?:onto|on\s+to|on|at|to)\s+)?(?:the\s+|its\s+)?(\S+)(?:\s+side|\s+face)?$", s)
    if m and side_word(m.group(1)):
        return side_word(m.group(1)), None, False
    return None, None, False


def _nearest_other(scene: Scene, objs: Sequence[Obj]) -> str:
    """The name of the other object nearest objs (one object), for an example line ('move nose --onto head
    --side front'), or '<obj>'."""
    b = world_bounds(scene, objs)
    if b is None or len(objs) != 1:
        return "<obj>"
    c = (b[0] + b[1]) / 2
    near = sorted(_others(scene, objs[0]), key=lambda it: float(np.linalg.norm((it[1][0] + it[1][1]) / 2 - c)))
    return near[0][0].name if near else "<obj>"


def _beside_or_on(o: Obj, base: Obj, face: str, b, bb) -> C3DError:
    """'move chair to the left of table' when both stand on the floor: beside it, or on that face (what --side
    does: centred on the face, turned to point out)? The error names both lines; beside keeps its height and
    touches base, centred on it along the other level axis."""
    k, sg = SIDES[face]
    c = (b[0] + b[1]) / 2
    half = float(b[1][k] - b[0][k]) / 2
    c[k] = float(bb[1][k]) + half if sg > 0 else float(bb[0][k]) - half
    c[1 - k] = float(bb[0][1 - k] + bb[1][1 - k]) / 2
    return C3DError(f"move: {o.name} and {base.name} both stand on the floor. Beside {base.name} on its {face}: "
                    f"move {o.name} to {vec(c)}; on its {face} face, turned to point out: move {o.name} --onto "
                    f"{base.name} --side {face}")


def _with_children(scene: Scene, objs: Sequence[Obj]) -> List[Obj]:
    """objs and everything parented under them (they move together: never what they are stood on)."""
    out, seen = list(objs), {o.name for o in objs}
    kids: Dict[str, List[Obj]] = {}
    for x in scene.objects.values():
        if x.parent:
            kids.setdefault(x.parent, []).append(x)
    stack = [o.name for o in objs]
    while stack:
        for k in kids.get(stack.pop(), []):
            if k.name not in seen:
                seen.add(k.name)
                out.append(k)
                stack.append(k.name)
    return out


def _onto_floor(scene: Scene, objs: List[Obj], obj, b, side, under, typo) -> Result:
    """move --onto floor (no object of that name), or --onto all with nothing else to stand on (under: onto_base's
    Onto, bounds None): its bottom centre on the floor under where it is (Onto.top), said when that puts it inside
    another (inside_of: a book taken off a table straight down). The floor has only a top: another --side is an
    error with the line."""
    face = side_word(side) if side is not None else "top"
    if face != "top":
        other = _nearest_other(scene, objs)
        if other == "<obj>":
            raise C3DError(f"move: --side {face} needs another object to go on, and there is none")
        raise C3DError(f"move: the floor has only a top: --side {face} needs an object to go on, like: "
                       f"move {objs[0].name} --onto {other} --side {face}")
    if b is None:
        raise C3DError(f"move: {objs[0].name} has no geometry to stand on the floor")
    c = (b[0] + b[1]) / 2
    delta = np.asarray(under.top((c[0], c[1], 0.0)), dtype=np.float64) - np.array([c[0], c[1], b[0][2]])
    transform_objects(scene, objs, mat_t(delta))
    b2 = world_bounds(scene, objs)
    c1 = (b2[0] + b2[1]) / 2
    msg = (f"move {label(objs, obj)}: on {under.label} (bottom z={_z2(b2[0][2])}, top z={_z2(b2[1][2])}, "
           f"center {vec(c1)})" + (f" ({under.note})" if under.note else ""))
    ins = inside_of(scene, objs[0], b2) if len(objs) == 1 and not is_all(obj) else None
    if ins is not None:                          # (a book taken off a table straight down: in the table's box now)
        msg += f"; {inside_note(objs[0], ins)}"
    return Result(with_note(msg, typo), data={"center": [float(x) for x in c1], "moved": [float(x) for x in delta],
                                              "onto": None, "side": "top", "turned": None},
                  changed=bool(abs(float(delta[2])) > 1e-12))


@command("move", group="edit", summary="move by x,y,z; --to x,y,z (centre); --onto obj --side front",
         args=[OBJ_ARG,
               Arg("offset", "text", "metres x,y,z (z is up), or a direction: up 0.5, left 2", default=None),
               Arg("to", "vec3", "put the center at this point instead", default=None, flag=True),
               Arg("onto", "str", "stand it on top of this object, centred (a list a,b / a..c / a*: on them all; "
                                  "all: the tallest other; floor: the floor)", default=None, flag=True, show="obj",
                   many=True),
               Arg("side", "str", "which face of --onto it goes on, pointing out of it: top, front, back, left, "
                                  "right, bottom (or -y, y, -x, x, z, -z)", default=None, flag=True,
                   show="top|front|back|left|right|bottom")],
         example="move rock 0,0,1", aliases=["translate"])
@mu.quiet
def move_cmd(scene: Scene, obj, offset=None, to=None, onto=None, side=None):
    from .primitives import (ONTO_ALL, ONTO_FLOOR, names_objects, on_group, one_of, onto_base,  # (it imports us)
                             onto_shown, several)
    obj, typo = own_name(scene, obj)
    objs = resolve(scene, obj, all_kinds=GEOM)
    if offset is not None and not str(offset).strip():
        offset = None
    names = {k.lower(): k for k in scene.objects}
    loose = False                                # the side came as 'to the left of X': beside X may be meant
    if offset is not None and onto is None:
        # 'move middle onto bottom', 'move lid on top of box', 'move box onto the floor': what to stand it on
        m = re.match(r"^(?:onto|on\s+top\s+of|on\s+to|on)\s+(?:the\s+)?(\S+)$", _plain(offset).strip(), re.I)
        if m and (m.group(1).lower() in names or m.group(1).lower() in ONTO_FLOOR + ONTO_ALL
                  or several(m.group(1))):            # ('onto post..post_6': on them all; 'onto 1,2,3' is --to)
            onto, offset = m.group(1), None
        else:                                   # 'move nose onto the front of head', "onto head's front"
            face, other, loose = _side_in_words(offset, names)
            if face is not None and other is not None and side is None:
                if other not in scene.objects:              # a side phrase naming no object: say which there are
                    try:
                        scene.get(other, GEOM)
                    except C3DError as e:
                        raise C3DError(f"{e}. To put {objs[0].name} on another's {face}: move {objs[0].name} "
                                       f"--onto {_nearest_other(scene, objs)} --side {face}") from None
                onto, side, offset = other, face, None
            else:
                loose = False
    if onto is not None and offset is not None and side is None:
        face, other, _ = _side_in_words(offset, names)     # 'move nose --onto head front'
        if face is not None and other is None:
            side, offset = face, None
    if side is not None and offset is not None and side_word(f"{side} {offset}") and (
            side_word(side) is None or str(offset).strip().lower() in ("side", "face")):
        side, offset = f"{side} {offset}", None             # '--side the front', '--side front side' typed apart
    movers = _with_children(scene, objs)                  # (never a base: none stands on itself)
    if onto is not None and offset is not None and names_objects(scene, offset):
        # 'move rail --onto post post_6': object names typed apart after it, a list without commas (a face word
        # came first: 'move hat --onto middle top' is its top in a snowman of bottom, middle and top)
        typed = ",".join([onto_shown(scene, onto, movers) or str(onto).strip()]
                         + str(offset).replace(",", " ").split())
        raise C3DError(f"move: a list takes commas: move {objs[0].name if len(objs) == 1 else obj} --onto {typed}"
                       + (f" --side {side_word(side)}" if side is not None and side_word(side) else ""))

    def on() -> str:
        """The object an example line with --side puts after --onto: the one typed when it reads (a list: its first
        one that does not move; a typo: the name nearest it, onto_shown), else the nearest other object (the head
        for a nose; never the floor, which has no side)."""
        w = onto_shown(scene, onto, movers) if onto is not None else None   # (without 'the')
        if w is None or (w.lower() not in names and w.lower() in ONTO_FLOOR + ONTO_ALL):
            return _nearest_other(scene, objs)
        if w.lower() not in names and several(w):
            try:
                w = next((o.name for o in scene.pick(w, GEOM) if all(o is not m for m in movers)), None)
            except C3DError:
                w = None
        return w if w is not None else _nearest_other(scene, objs)

    if side is not None and side_word(side) is None:
        raise C3DError(f"move: --side takes top, front, back, left, right or bottom (or -y, y, -x, x, z, -z), "
                       f"like: move {objs[0].name} --onto {on()} --side front")
    if side is not None and onto is None:            # (the nearest other object as the example: the head for a nose)
        raise C3DError(f"move: --side needs --onto: move {objs[0].name} --onto {on()} --side {side_word(side)}")
    if onto is not None:
        if offset is not None or to is not None:     # (the --onto typed when it reads, else the name nearest it)
            base_word = onto_shown(scene, onto, movers) or _nearest_other(scene, objs)
            what = f"on top of {base_word}, centred"
            if base_word.lower() not in names and base_word.lower() in ONTO_FLOOR + ONTO_ALL:
                what = "on the floor" if base_word.lower() in ONTO_FLOOR else "on the tallest other thing"
            raise C3DError(f"move: give --onto alone, like 'move {objs[0].name} --onto {base_word}' (it stands "
                           f"{objs[0].name} {what}), or a point or metres without it")
        # an object's name; all (on the tallest other thing), floor (z=0) or a list, range or wildcard (on top of
        # them all together), as add --onto (primitives.onto_base)
        under = onto_base(scene, str(onto), exclude=_with_children(scene, objs), verb="move")
        base = under.obj
        if base is not None and any(o.name == base.name for o in objs):
            raise C3DError(f"move: {base.name} can not stand on itself. name another object to stand it on")
        b = world_bounds(scene, objs)
        before = _aims_before(scene, objs)           # (a light or camera put on a part: still aimed, as moved)
        if under.objs:                               # a group: on top of all of them, centred over them
            face = side_word(side) if side is not None else "top"
            if face != "top":
                raise one_of(under, "move", face, f"move {objs[0].name if len(objs) == 1 else obj} --onto "
                                                  f"{under.objs[0].name} --side {face}")
            res = on_group(scene, objs, under)
            lo, hi = res["bounds"]
            c1 = (lo + hi) / 2
            msg = (f"move {label(objs, obj)}: on top of {under.label}, centred (bottom z={_z2(lo[2])}, top "
                   f"z={_z2(hi[2])}, center {vec(c1)})" + (f" ({under.note})" if under.note else ""))
            return _placed_aims(scene, objs, before, Result(
                with_note(msg, typo), data={"center": [float(x) for x in c1], "moved": res["delta"],
                                            "onto": [o.name for o in under.objs], "side": "top", "turned": None},
                changed=bool(np.any(np.abs(np.asarray(res["delta"])) > 1e-12))))
        if base is None:                             # the floor: its bottom on z=0, where it is in x and y
            return _placed_aims(scene, objs, before, _onto_floor(scene, objs, obj, b, side, under, typo))
        bb = world_bounds(scene, [base])
        if bb is None or b is None:
            raise C3DError(f"move: {base.name if bb is None else objs[0].name} has no geometry to stand on")
        if loose and len(objs) == 1 and SIDES[side_word(side)][0] != 2 and is_grounded(b) and is_grounded(bb):
            raise _beside_or_on(objs[0], base, side_word(side), b, bb)    # 'move chair to the left of table'
        res = stand_on(scene, objs, base, side or "top")
        delta = np.asarray(res["delta"])
        c1 = (res["bounds"][0] + res["bounds"][1]) / 2
        msg = f"move {label(objs, obj)}: {side_text(res, base)}" + (f" ({under.note})" if under.note else "")
        return _placed_aims(scene, objs, before, Result(
            with_note(msg, typo), data={"center": [float(x) for x in c1], "moved": [float(x) for x in delta],
                                        "onto": base.name, "side": res["side"], "turned": res["turned"]},
            changed=bool(np.any(np.abs(delta) > 1e-12)) or res["turned"] is not None))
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
    before = _aims_before(scene, objs)                 # (what each light and camera looks at)
    transform_objects(scene, objs, mat_t(delta))
    kept, turned, powered = _aims_kept(scene, before)
    if len(objs) == 1 and objs[0].kind in ("light", "camera"):
        return _moved_light(scene, objs[0], delta, kept.get(objs[0].name), typo, turned, powered.get(objs[0].name))
    b2 = world_bounds(scene, objs)
    c1 = c0 + delta if b2 is None else (b2[0] + b2[1]) / 2
    msg = f"move {label(objs, obj)}: center {vec(c1)} (moved {vec(delta)})"
    if b2 is not None:
        # the height it spans: a centre put where a bottom was meant (or a move by where it should go) shows here
        msg += f", bottom z={b2[0][2] + 0.0:.2f} top z={b2[1][2] + 0.0:.2f}"
        if b is not None and b[0][2] >= -0.005 and b2[0][2] < -0.005:
            msg += (f"; now {-b2[0][2]:.2f}m under the floor: 'ground {objs[0].name if len(objs) == 1 else obj}' "
                    f"stands it on the floor")
        ins = inside_of(scene, objs[0], b2) if len(objs) == 1 and not is_all(obj) else None
        if ins is not None:                              # a part put inside another by a wrong number
            msg += f"; {inside_note(objs[0], ins)}"
    if powered:                                          # (lights moved with others: light's own power for there)
        msg += f"; {_powers_note(powered)}"
    msg = with_note(msg, typo)
    return Result(msg, data={"center": [float(x) for x in c1], "moved": [float(x) for x in delta]},
                  changed=bool(np.any(np.abs(delta) > 1e-12)) or turned)


def _pointing(scene: Scene, o: Obj) -> str:
    """The way a light or a camera looks (its own -z) in plain words: 'down', 'up', 'toward -y' ..."""
    f = scene.world_matrix(o)[:3, :3] @ np.array([0.0, 0.0, -1.0])
    n = float(np.linalg.norm(f))
    if n <= 1e-12:
        return "nowhere"
    f = f / n
    if f[2] <= -0.7:
        return "down"
    if f[2] >= 0.7:
        return "up"
    k = 0 if abs(f[0]) >= abs(f[1]) else 1
    return f"toward {'-' if f[k] < 0 else ''}{'xy'[k]}"


def _aims_before(scene: Scene, objs: Sequence[Obj]) -> Dict[str, Tuple[Optional[Tuple[np.ndarray, str]], Tuple,
                                                                         Optional[float]]]:
    """Before a move: each light's and camera's aim (light.aim_before: what it looks at, None when it keeps its turn),
    its turn, and a light's light.auto_share (its power light's own: None when typed), by name."""
    from .light import aim_before, auto_share
    return {o.name: (aim_before(scene, o), tuple(o.rotation), auto_share(scene, o))
            for o in objs if o.kind in ("light", "camera")}


def _aims_kept(scene: Scene, before) -> Tuple[Dict[str, str], bool, Dict[str, str]]:
    """After a move: each light and camera turned to look at what it looked at before (light.reaim), and a light whose
    power light picked on its own given the power for its distance now (light.repower) -> (name: the words for what
    it still looks at, whether a turn or a power changed: then the move changed the scene even when it moved nothing,
    as 'move key --to <where it is>' after its target moved, name: its new power's words)."""
    from .light import reaim, repower
    kept: Dict[str, str] = {}
    powered: Dict[str, str] = {}
    turned = False
    for n, (got, rot, share) in before.items():
        o = scene.objects.get(n)
        if o is None:
            continue
        if got is not None and reaim(scene, o, got[0]):
            kept[n] = got[1]
            now = repower(scene, o, share)            # (still aimed: its distance to what it lights is known)
            if now:
                powered[n] = now
        turned = turned or not np.allclose(o.rotation, rot, atol=1e-9) or n in powered
    return kept, turned, powered


def _aim_words(scene: Scene, o: Obj, aimed: Optional[str], power: Optional[str] = None) -> str:
    """A moved light's or camera's words: what it still looks at (', still aimed at 'product' (0,0,0.3)') and a power
    light gave it for there (', 627W for its new distance'), else which way it points (a spot, area light or camera
    turned away from its aim before, or with none stored, keeps its turn: ', its turn kept: it points down'); and,
    when it ends inside a part's box, the line that puts it outside (light.inside_note, camera.inside_note)."""
    from .camera import inside_note as camera_inside
    from .light import inside_note as light_inside
    msg = ""
    if aimed:
        msg += f", still aimed at {aimed}"
    elif o.kind == "camera" or (o.data is not None and getattr(o.data, "kind", "") in ("spot", "area")):
        msg += f", its turn kept: it points {_pointing(scene, o)}"
    if power:
        msg += f", {power} for its new distance"
    note = light_inside(scene, o) if o.kind == "light" else camera_inside(scene, o)
    return msg + (f". {note}" if note else "")


def _moved_light(scene: Scene, o: Obj, delta, aimed: Optional[str], typo, turned: bool = False,
                 power: Optional[str] = None) -> Result:
    """move's answer for one light or camera: where it is now, and _aim_words."""
    p = np.asarray(scene.world_matrix(o)[:3, 3], dtype=np.float64)
    msg = f"move {o.name}: at {vec(p)} (moved {vec(delta)})" + _aim_words(scene, o, aimed, power)
    return Result(with_note(msg, typo), data={"center": [float(x) for x in p], "moved": [float(x) for x in delta]},
                  changed=bool(np.any(np.abs(delta) > 1e-12)) or turned)


def _powers_note(powered: Dict[str, str]) -> str:
    """Several things moved: the lights light gave a power for there, in a few words ('key 627W for its new distance;
    fill 313W for its new distance'), else ''."""
    return "; ".join(f"{n} {w} for its new distance" for n, w in list(powered.items())[:3])


def _placed_aims(scene: Scene, objs: Sequence[Obj], before, res: Result) -> Result:
    """move --onto's answer for lights and cameras: turned back to what they looked at (_aims_kept), and one moved
    alone says so in its first line (_aim_words), as a move by metres does."""
    if not before:
        return res
    kept, turned, powered = _aims_kept(scene, before)
    if len(objs) == 1 and objs[0].name in before:
        head, sep, tail = str(res.message).partition("\n")
        res.message = head + _aim_words(scene, objs[0], kept.get(objs[0].name), powered.get(objs[0].name)) + sep + tail
    elif powered:
        head, sep, tail = str(res.message).partition("\n")
        res.message = head + f"; {_powers_note(powered)}" + sep + tail
    if turned:
        res.changed = True
    return res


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


def _is_one_length(tok) -> bool:
    """One number, bare or with a length unit: '1', '0', '2m', '0,5' (not '1,2,0', 'origin' or '90deg')."""
    return unit_of(tok) in ("",) + LENGTH and len(num_tokens(tok)) == 1


def _about_split(scene: Scene, text, a: str, degrees, name: str):
    """--about given only the first number of a point (the parser keeps up to 3 numbers typed apart for --about,
    Arg.numbers: this is the fallback when the others did not come with it), the other two in the axis text ->
    (3x3, text, note, ('point', xyz)), or None when no two numbers there make a point and leave a turn. They sit at
    the end of the text, at its start ('2 3 z 90'), or, only when neither reads, inside it. A reading that turns by 0
    degrees is never what was typed ('0 0 90' with 0: 90 about z around 0,0,0, not 0 around 0,0,90); two readings
    that both turn -> C3DError with both lines, the point written with commas; a point with a turn that can't be
    read -> the turn's own error."""
    toks = _plain(text).split()
    n = len(toks)
    if n == 2 and all(_is_one_length(t) for t in toks):       # 'rotate rock --about 0 0 0': a point, no turn
        raise C3DError(f"rotate: {a} {' '.join(toks)} is the point to turn around; give the turn too, like: "
                       f"rotate {name} z 90 --about {','.join([a] + toks)}")
    turn_err = None
    for group in (list(dict.fromkeys((n - 2, 0))) if n > 2 else [], list(range(1, n - 2))):
        hits = []
        for p in group:
            two = toks[p:p + 2]
            if not all(_is_one_length(t) for t in two):
                continue
            piv = read_pivot(scene, " ".join([a] + two))
            piv = piv if piv is not None and piv[0] == "point" else None
            rest = " ".join(toks[:p] + toks[p + 2:])
            try:
                r, desc, note = parse_rotation(rest, degrees, name)
            except C3DError as e:
                turn_err = turn_err or (e if piv is not None else None)
                continue
            line = f"rotate {name} {rest} --about {vec(piv[1])}" if piv is not None else ""
            if piv is not None and not np.allclose(r, np.eye(3), atol=1e-9) and all(h[4] != line for h in hits):
                hits.append((r, desc, note, piv, line, rest))
        if len(hits) == 1:
            return hits[0][:4]
        if hits:            # (turns by whole multiples of 5 degrees first: the likelier reading, '45' over '3')
            hits.sort(key=lambda h: not _round_turn(h[5]))
            raise C3DError(f"rotate: --about {a} with '{' '.join(toks)}' reads {len(hits)} ways. Give the point with "
                           f"commas: {' or '.join(h[4] for h in hits)}")
    if turn_err is not None:
        raise turn_err
    return None


def _round_turn(text: str) -> bool:
    """Every number in a turn's text is a whole multiple of 5 degrees (90, 45, 0,0,90; not 3 or 2)."""
    vals = []
    for t in num_tokens(_plain(text)):
        try:
            vals.append(_angle(t))
        except ValueError:
            continue
    return bool(vals) and all(abs(v / 5 - round(v / 5)) < 1e-9 for v in vals)


def _read_turn(scene: Scene, text, degrees, about, name: str):
    """parse_rotation and the point to turn around -> (3x3, text, note, read_pivot(...) or None = the default).
    The pivot words a model leaves in the axis text are read only when the strict reading fails (_pivot_in_text),
    so 'rotate rock about 0 0 90' stays x,y,z degrees; one number after --about takes two more from the text
    (_about_split)."""
    a = None if about is None or not str(about).strip() else str(about).strip()
    piv = read_pivot(scene, a) if a is not None else None
    if a is not None and piv is None and _is_one_length(a):       # '--about 1 2 3': the parser took only the 1
        got = _about_split(scene, text, a, degrees, name)
        if got is None:
            raise _bad_about(a, name)
        return got
    bad = None
    try:
        r, desc, note = parse_rotation(text, degrees, name)
        if a is None or piv is not None:
            return r, desc, note, piv
    except C3DError as e:
        bad = e
    alt = _pivot_in_text(scene, text, a if piv is None else None)
    if alt is not None:
        try:
            r, desc, note = parse_rotation(alt[0], degrees, name)
            return r, desc, note, (piv if piv is not None else alt[1])
        except C3DError:
            pass
    if bad is not None and (a is None or piv is not None):
        raise bad
    raise _bad_about(a, name)


def _turn_left_out(arg: str, kwargs: Dict[str, object], given) -> Optional[str]:
    """rotate's own error when the turn is left out but --about came ('rotate rock --about 0 0 0': the parser keeps
    the point whole, Arg.numbers): give the turn too, with the point written with commas (registry Command.missing).
    None for anything else (the parser's own error)."""
    about = str(kwargs.get("about") or "").strip() if "about" in given else ""
    if arg != "axis" or not about:
        return None
    words = about.replace(",", " ").split()
    point = ",".join(words) if len(words) == 3 and all(_is_one_length(w) for w in words) else about
    obj = kwargs.get("obj")
    name = str(obj).strip() if isinstance(obj, str) and str(obj).strip() else "rock"
    deg = kwargs.get("degrees") if "degrees" in given else None
    turn = f"z {num(deg)}" if isinstance(deg, (int, float)) and math.isfinite(float(deg)) else "z 90"
    return (f"rotate: {about} is the point to turn around; give the turn too, like: rotate {name} {turn} --about "
            f"{point}")


def _pivot_words(kind: str, pivot: np.ndarray, other: Optional[Obj]) -> str:
    """'its origin 0,0,0', 'its centre 1,0,0.5', '0,0,1' (a point), "earth's centre 0,0,1"."""
    if kind == "origin":
        return f"its origin {vec(pivot)}"
    if kind == "centre":
        return f"its centre {vec(pivot)}"
    if kind == "object" and other is not None:
        return f"{other.name}'s centre {vec(pivot)}"
    return vec(pivot)


@command("rotate", group="edit", summary="turn around world x/y/z by degrees",
         args=[OBJ_ARG,
               Arg("axis", "text", "x, y or z (world axis), or x,y,z degrees like 0,0,90"),
               Arg("degrees", "float", "angle, + is counter-clockwise seen from the axis tip", default=None),
               Arg("about", "str", "the point it turns around: origin (its own), center (its box) or x,y,z; left "
                                   "out: its origin when that lies on it, else its centre", default=None, flag=True,
                   show="origin|center|x,y,z", numbers=3)],        # ('--about 1 2 0': the point typed apart)
         example="rotate rock z 90", aliases=["rot"], missing=_turn_left_out)
@mu.quiet
def rotate_cmd(scene: Scene, obj, axis, degrees=None, about=None):
    obj, typo = own_name(scene, obj)
    objs = resolve(scene, obj, all_kinds=GEOM)
    if degrees is not None and not math.isfinite(float(degrees)):
        raise C3DError("rotate: degrees must be a number like 90")
    r, desc, note, piv = _read_turn(scene, drop_own_name(axis, objs[0], scene), degrees, about, objs[0].name)
    b = world_bounds(scene, objs)
    geo = all(o.kind in GEOM for o in objs)
    one = len(objs) == 1
    other = None
    if piv is None:
        pivot, kind = default_pivot(scene, objs, b)
    else:
        pivot, kind, other = named_pivot(scene, objs, b, piv)
    grounded = geo and is_grounded(b)
    c0 = None if b is None else (b[0] + b[1]) / 2
    org0 = origin_of(scene, objs[0])
    tol = pivot_tol(b) if b is not None else 0.001
    off = one and geo and c0 is not None and float(np.linalg.norm(org0 - c0)) > tol    # an origin that is not the centre
    way0 = standing_way(scene, objs[0]) if one else None        # (a ring or a sign add made: how it stood before)
    turn_objects(scene, objs, r, pivot)
    # a default turn (and --about center) keeps a grounded object on the floor; a point named stays put
    kept = regrounded(scene, objs, grounded) if piv is None or kind == "centre" else False
    b2 = world_bounds(scene, objs)
    head = f"rotate {label(objs, obj)}: {desc}"
    if one:
        named = piv is not None or kind == "origin" or off
        msg = head + (f" around {_pivot_words(kind, pivot, other)}" if named else "") + f". rot {degs(objs[0].rotation)}"
    elif pivot is None:
        msg = head + ". each around its own origin"
    else:                                   # (the group's centre, a point, or "earth's centre 0,0,0.5")
        msg = head + f". around {_pivot_words(kind, pivot, other) if kind == 'object' else vec(pivot)}"
    moved = False
    if geo and b2 is not None:
        msg += f", size {size_str(b2)}"
        c2 = (b2[0] + b2[1]) / 2               # (a turn about its centre moves it only back onto the floor)
        moved = one and kind != "centre" and c0 is not None and float(np.linalg.norm(c2 - c0)) > tol
        if moved:
            msg += f", center {vec(c2)}"
    extras = [note, "kept on the ground" if kept else None]
    if geo and not kept and under_floor(b, b2):
        extras.append(floor_tail(b2, _group_name(objs, obj)))
    if one and geo and piv is None and kind == "origin" and moved:
        extras.append("its centre moved: --about center turns it in place")
    elif one and off and piv is None and kind == "centre":
        extras.append(f"its origin {vec(org0)} is off it: --about origin turns about that")
    elif one and off and piv is not None and kind != "origin":
        org1 = origin_of(scene, objs[0])
        if float(np.linalg.norm(org1 - org0)) > tol:
            extras.append(f"its origin moved to {vec(org1)}")
    way = standing_way(scene, objs[0]) if one else None
    # 'rotate ring y -90': stood up, but its hole faces the side (a turn in between, 'rotate ring z 30', was asked)
    if way in _WAY_YAW and way != way0:
        extras.append(f"{_flat_side(objs[0])} faces {way} now: face {objs[0].name} {way} turns it to face the front")
    extras = [x for x in extras if x]
    if extras:
        msg += f" ({'; '.join(extras)})"
    return Result(with_note(msg, typo), data={"rotation": list(objs[0].rotation),
                             "size": None if b2 is None else [float(x) for x in (b2[1] - b2[0])],
                             "pivot": None if pivot is None else [float(x) for x in pivot], "about": kind},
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
                   f"For a size in metres: fit {name} 2, or each side: size {name} 2,1,0.5")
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
            | _SCALE_FILLER | {"to", "at", "onto", "origin", "and", "then", "move"}
            | set(SIDES) | set(SIDE_SYNONYMS) | set(_DIM_AXES) | set(_DIM_KEEP) | set(_PIVOT_TRIGGERS)
            | set(_CENTRE_WORDS) | {"in", "side", "of"})


def _scale_pivot(b) -> np.ndarray:
    """Scale about the centre; an object resting on the floor (near_floor) about the floor under its
    centre, so it stays on it (a bottom a little under or over z=0 keeps its share of the height)."""
    c = (b[0] + b[1]) / 2
    if near_floor(b):
        c = c.copy()
        c[2] = 0.0
    return c


def under_floor(b, b2, always: bool = False) -> bool:
    """b2's bottom is under the floor by more than 5% of its height (3 mm at least: a lumpy rock sunk a little into
    it is fine), and, unless always, deeper than b's by more than that: what a step made worse."""
    if b2 is None:
        return False
    z2 = float(b2[0][2])
    tol = _floor_tol(b2, NEAR_SHARE)
    if not z2 < -tol:
        return False
    return always or b is None or z2 < float(b[0][2]) - tol


def floor_tail(b2, who: str, fix: str = "stands it on it") -> str:
    """The words for a bottom left under the floor: 'bottom z=-0.75 is under the floor: ground rock stands it on
    it' (center says 'puts it on the floor and keeps it in the middle')."""
    return f"bottom z={num(b2[0][2])} is under the floor: ground {who} {fix}"


def _floor_note(b, b2, on_floor: bool, name: str, force: bool = False) -> Optional[str]:
    """Where the bottom went after a resize: 'kept on the ground' (with the bottom when it sits a little
    under or over z=0), a warning when an object that stood over the floor now sinks into it, or the bottom
    when it is (still) under the floor, whatever it was before (a model centred on 0,0,0). force: ground would
    leave it where it is (it rests on, sits on or hangs under another part), so the line is 'ground lamp --force'."""
    if b2 is None:
        return None
    z = float(b2[0][2])
    if on_floor:
        return "kept on the ground" if is_grounded(b2) or abs(z) < 0.001 else f"kept on the ground, bottom z={fmt_num(z, 3)}"
    who = f"{name} --force" if force else name
    if float(b[0][2]) >= -_floor_tol(b, GROUND_SHARE) and z < -_floor_tol(b2, GROUND_SHARE):
        return f"its bottom is now under the floor, z={fmt_num(z, 3)}: ground {who} puts it on the floor"
    if under_floor(b, b2, always=True):
        return floor_tail(b2, who)
    return None


def _group_name(objs: Sequence[Obj], obj) -> str:
    """The word a line an answer offers puts for what was changed: the object's name, or all_word ('all', a group
    as typed) for several."""
    return all_word(obj) if is_all(obj) or len(objs) > 1 else objs[0].name


_HELD_FACE = {"on": "top", "under": "bottom"}           # held_by's word -> the face of X it is on (SIDES)


def _held_pivot(b, rel: str) -> np.ndarray:
    """Where a resize keeps a part that held_by finds held (rel 'on', 'under' or a side of X): the middle of its
    face that touches X (its bottom on X's top, its top under X's bottom, its inner face on X's side)."""
    k, sg = SIDES[_HELD_FACE.get(rel, rel)]
    c = (np.asarray(b[0], dtype=np.float64) + np.asarray(b[1], dtype=np.float64)) / 2
    c[k] = float(b[0][k]) if sg > 0 else float(b[1][k])
    return c


def _held_words(held: Tuple[Obj, str]) -> str:
    """'kept on bottom', 'kept under shelf', "kept on head's front": where a resize kept a held part."""
    x, rel = held
    if rel == "on":
        return f"kept on {x.name}"
    if rel == "under":
        return f"kept under {x.name}"
    return f"kept on {x.name}'s {rel}"


Stack = Tuple[List[Obj], List[Tuple[Obj, float, List[str], List[str]]]]


def _stack_on(scene: Scene, o: Obj, b) -> Stack:
    """What rides on o's top, read before a resize of o -> (carried, left). carried: the parts a change of o's top
    height moves with it, in the order found: those resting on its top (_on_top_of) with nothing else under them,
    and in turn whatever rests on those (on them alone, or on them and o), sits on their sides or hangs under them
    (held_by): a whole stack (a snowman's middle, head and the head's nose). left: (part, the names of what it rests
    on that stays, of what it rests on that moves) for a part that rests on o's top, or a carried part's, and on
    parts that stay too (a table top on four legs: sizing one leg leaves it on the other three). o's parents and
    children move with o and are never in either; parts on the floor are never carried. One bounds computation per
    object; only boxes that touch are compared (_touching)."""
    others = _others(scene, o)
    every = others + [(o, b)]
    lo = np.array([np.asarray(xb[0], dtype=np.float64) for _x, xb in every]).reshape(-1, 3)
    hi = np.array([np.asarray(xb[1], dtype=np.float64) for _x, xb in every]).reshape(-1, 3)
    pad = np.maximum(GROUND_MIN, 0.02 * (hi - lo).max(axis=1))     # (the widest gap a part's contacts allow)

    def _touching(bb, grow) -> List[int]:
        """Indices into every of the boxes that touch box bb when grown by grow (each its own, or one for all):
        the only ones that can rest on it, sit on its side or hang under it, or hold it so."""
        g = np.broadcast_to(np.asarray(grow, dtype=np.float64), (len(lo),))[:, None]
        ok = np.all((lo - g <= np.asarray(bb[1], dtype=np.float64)) & (hi + g >= np.asarray(bb[0], dtype=np.float64)),
                    axis=1)
        return [int(i) for i in np.nonzero(ok)[0]]

    moving = {o.name}
    carried: List[Obj] = []
    pool: Dict[str, Tuple[Obj, tuple, set, bool]] = {}     # name -> (part, box, what holds it, resting on it)

    def holders(i: int) -> Tuple[set, bool]:
        """The names of what every[i] rests on (True), else of the one part it sits on the side of or hangs under
        (False); never its own parents or children (they move with it)."""
        x, xb = every[i]
        if is_grounded(xb):
            return set(), False
        fam = _family(scene, x)
        near = [every[j] for j in _touching(xb, pad[i]) if every[j][0].name not in fam]
        on = {y.name for y, yb in near if _on_top_of(xb, yb)}
        if on:
            return on, True
        h = _held_in(xb, near)
        return ({h[0].name} if h is not None else set()), False

    frontier = [(o, b)]
    while frontier:
        for base, bb in frontier:
            for i in _touching(bb, pad):
                x, xb = every[i]
                if x is o or x.name in moving or x.name in pool:
                    continue
                if _on_top_of(xb, bb) or (base is not o and (_hangs_under(xb, bb) or
                                                              _side_contact(xb, bb) is not None)):
                    dep, rests = holders(i)
                    pool[x.name] = (x, xb, dep, rests)
        frontier = []
        grew = True
        while grew:                                  # (a part on two carried parts goes once both are carried)
            grew = False
            for name, (x, xb, dep, _rests) in list(pool.items()):
                if dep and dep <= moving:
                    moving.add(name)
                    carried.append(x)
                    frontier.append((x, xb))
                    del pool[name]
                    grew = True
    left = [(x, float(xb[1][2] - xb[0][2]), sorted(dep - moving), sorted(dep & moving))
            for x, xb, dep, rests in pool.values() if rests and dep & moving and dep - moving]
    return carried, left


def _names_and(names: Sequence[str], n: int = 4) -> str:
    """'head', 'middle and head', 'book, lamp and cup', 'a, b, c, d and 3 more'."""
    names = list(names)
    if len(names) > n:
        return f"{', '.join(names[:n])} and {len(names) - n} more"
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _carry_stack(scene: Scene, o: Obj, stack: Optional[Stack], b, b2) -> List[str]:
    """After a resize of o: move what rode on its top (_stack_on) up or down as far as its top moved, so a stack
    stays one (x and y kept: an off-centre book stays where it was on the table) -> the notes: 'middle and head
    moved up 0.2m with it'; a part that rests on parts that stay too is left there: 'table_top stays on leg2, leg3
    and leg4 (leg1 now reaches 0.05m into it)'."""
    if not stack or b2 is None:
        return []
    carried, left = stack
    dz = float(b2[1][2]) - float(b[1][2])
    if abs(dz) <= 1e-9:
        return []
    out = []
    if carried:
        transform_objects(scene, carried, mat_t((0.0, 0.0, dz)))
        out.append(f"{_names_and([x.name for x in carried])} moved {'up' if dz > 0 else 'down'} {num(abs(dz))}m "
                   f"with it")
    for x, h, stay, moved in left[:3]:
        if abs(dz) <= max(GROUND_MIN, 0.02 * h):
            continue                                  # (a hair: it still rests on it)
        by = o.name if o.name in moved else moved[0]
        how = f"now reaches {num(dz)}m into it" if dz > 0 else f"now ends {num(-dz)}m under it"
        out.append(f"{x.name} stays on {_names_and(stay)} ({by} {how})")
    return out


def _resize_anchor(scene: Scene, objs: Sequence[Obj], obj, b, geo: bool = True):
    """Where scale, fit and size keep what they resize -> (pivot, held, on_floor, stack): one part another holds
    (held_by: a snowman's middle on its bottom, a lamp under a shelf, a nose on a head's front) keeps the face it
    touches it with (_held_pivot, then _keep_held); else one on the floor (near_floor) the floor under its centre
    (_scale_pivot); else its centre. stack: what rides on one part's top (_stack_on, for _carry_stack)."""
    one = len(objs) == 1 and not is_all(obj) and objs[0].kind in GEOM
    held = held_by(scene, objs[0], b) if one else None
    stack = _stack_on(scene, objs[0], b) if one else None
    if held is not None:
        return _held_pivot(b, held[1]), held, False, stack
    on_floor = geo and near_floor(b)
    return (_scale_pivot(b) if geo else (b[0] + b[1]) / 2), None, on_floor, stack


def _keep_held(scene: Scene, objs: Sequence[Obj], held: Optional[Tuple[Obj, str]], b) -> None:
    """After a resize of a held part: shift it back along the axis it touches X on, so that face is where it was
    (a mirror or a turned part's own axes move it; a plain resize about _held_pivot leaves it there)."""
    if held is None:
        return
    k, sg = SIDES[_HELD_FACE.get(held[1], held[1])]
    b1 = world_bounds(scene, objs)
    if b1 is None:
        return
    d = (float(b[0][k]) - float(b1[0][k])) if sg > 0 else (float(b[1][k]) - float(b1[1][k]))
    if abs(d) > 1e-12:
        v = np.zeros(3)
        v[k] = d
        transform_objects(scene, objs, mat_t(v))


def _resize_notes(scene: Scene, objs: Sequence[Obj], obj, b, b2, held, on_floor: bool, stack) -> List[str]:
    """What a resize says and does about where it kept things: 'kept on bottom' (a held part), the floor
    (_floor_note: 'ground lamp --force' when ground would leave the part on what holds it), and what rode on its top,
    carried with it (_carry_stack)."""
    name = _group_name(objs, obj)
    many = is_all(obj) or len(objs) > 1
    floor = _floor_note(b, b2, on_floor, name)
    now = held_by(scene, objs[0], b2) if floor and not on_floor and not many else None
    if now is not None and now[1] == "under":
        # hung under X with its bottom under the floor: raise X by that much, then hang it under X again (ground,
        # even with --force, would take it off X)
        up = math.ceil(-float(b2[0][2]) * 1000.0 - 1e-4) / 1000.0         # (whole mm, never short of the floor)
        floor = (f"its bottom is now under the floor, z={fmt_num(float(b2[0][2]), 3)}: to raise both: move "
                 f"{now[0].name} 0,0,{fmt_num(up, 3)}; move {name} --onto {now[0].name} --side bottom")
    elif now is not None:
        floor = _floor_note(b, b2, on_floor, name, force=True)      # (ground would answer 'left where it is')
    out = [_held_words(held) if held is not None else None, floor]
    out += _carry_stack(scene, objs[0], stack, b, b2) if not many else []
    return [x for x in out if x]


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
    pivot, held, on_floor, stack = _resize_anchor(scene, objs, obj, b, geo)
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
    _keep_held(scene, objs, held, b)          # (a part resting on another stays on it: a mirror, its own axes)
    b2 = world_bounds(scene, objs)
    fs = num(f[0]) if np.allclose(f, f[0]) else vec(f)
    msg = f"scale {label(objs, obj)} x{fs}: size {size_str(b2)}"
    kept = _resize_notes(scene, objs, obj, b, b2, held, on_floor, stack) if geo else []
    own = "along its own axes" if local and not np.allclose(f, f[0]) else None
    notes = [x for x in [own, note, "mirrored" if np.prod(f) < 0 else None] + kept if x]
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
    pivot, held, on_floor, stack = _resize_anchor(scene, objs, obj, b)
    transform_objects(scene, objs, about(pivot, np.eye(3) * k))
    _keep_held(scene, objs, held, b)
    b2 = world_bounds(scene, objs)
    word = {0: "width", 1: "depth", 2: "height"}[idx] if axis in ("longest",) else axis
    msg = f"fit {label(objs, obj)}: {word} {num(size)}m (x{num(k)}). size {size_str(b2)}"
    notes = [x for x in [note] + _resize_notes(scene, objs, obj, b, b2, held, on_floor, stack) if x]
    if notes:
        msg += f" ({'; '.join(notes)})"
    return Result(msg, data={"factor": k, "size": [float(x) for x in (b2[1] - b2[0])], "bottom": float(b2[0][2])})


# ---------------------------------------------------------------- size: each side in metres

_DIM_AXES = {"x": 0, "width": 0, "wide": 0, "y": 1, "depth": 1, "deep": 1, "z": 2, "height": 2, "tall": 2,
             "high": 2, "length": 3, "long": 3, "longest": 3}           # 3: the longest side (alone)
_GLUED_AXIS = re.compile(r"^([xyz])([-+]?\.?\d.*)$")                     # 'x2.5 y0.1 z0.1'
_DIM_KEEP = ("-", "_", "auto", "keep", "kept", "same", "?", "unchanged", "as-is")
_LEN_WORD = r"(?:mm|cm|km|m|millimet(?:er|re)s?|centimet(?:er|re)s?|kilomet(?:er|re)s?|met(?:er|re)s?)"
_UNIT_APART = re.compile(r"(\d)\s+(" + _LEN_WORD + r")\b")                    # '250 cm' -> 250cm
_X_APART = re.compile(r"([\d.]" + _LEN_WORD + r"?)\s*x\s*(?=[-+]?\.?\d)")      # '2.5 x 0.1', '250cm x 10cm'
_NUM_HEAD = re.compile(r"^[-+]?(?:\d[\d_]*\.?\d*|\.\d+)(?:e[-+]?\d+)?")


def _unit_once(text: str) -> str:
    """'120,60,75cm' -> '120cm,60cm,75cm': a length unit typed once, after the last number, counts for each bare
    number before it, as sizes are written ('120 x 60 x 75 cm', '250x10x10cm'). A decimal comma ('0,5m', read as
    add reads it) and numbers with their own units are left as typed."""
    m = re.fullmatch(r"([-+]?\d+),(\d+)\s*([a-z%]*)", text)
    if m and (int(m.group(1)) == 0 or int(m.group(2)) == 0):
        return text
    parts = [p for p in text.split(",") if p]
    if len(parts) < 2 or unit_of(parts[-1]) not in LENGTH or any(unit_of(p) != "" for p in parts[:-1]):
        return text
    unit = _NUM_HEAD.sub("", parts[-1])
    return ",".join([p + unit for p in parts[:-1]] + [parts[-1]])


def parse_dims(text, name: str = "rail", typed=None) -> Tuple[str, List[Optional[float]]]:
    """size's sides in metres -> (form, [x, y, z]) with None for a side to keep (typed: the words as typed, which
    the error quotes when text is size's reading of them: 'thickness 0.1' read as 'z 0.1'):
    'xyz' from '2.5,0.1,0.1', '2.5 0.1 0.1', '2.5x0.1x0.1', '250cm 10cm 10cm', '250x10x10cm' or '120 x 60 x 75 cm'
    (a unit typed once after the last number counts for each), '2.5,-,-' (- keeps a side);
    'axes' from 'x=2.5 z=1', 'width 1.2 depth 0.8', 'height 2', '2 tall' (only the sides named);
    'longest' from one number ([N, None, None]: the longest side, in proportion);
    'long' from a length, alone or with other sides ([x, y, z, length, width]: 'length 2.5' sets the longest side
    alone, the others kept; with sides named, the longest side not named; with a width, the two level sides, the
    longer one and the other: 'length 2.5 width 0.1 height 0.1', '2.5 long 10cm wide');
    'two' from two numbers ([a, b, None]: read by size_cmd as width, height, or for a flat object its two sides).
    Pure numbers go through add's own size reader (primitives._parse_size), so '4,4' is two sizes and '0,5'
    a decimal comma, as in 'add plane floor 4,4'. A leading 'to' (or '=') is skipped: 'to 2.5,0.1,0.1'."""
    bad = C3DError(f"size: can't read '{str(text if typed is None else typed).strip()}'. Give metres x,y,z like "
                   f"'size {name} 2.5,0.1,0.1' "
                   f"(width, depth, height), one side like 'size {name} x 2.5', or one number for the longest "
                   f"side: 'size {name} 2'")
    s = _plain(text).replace("×", "x").replace("*", "x")
    s = re.sub(r"^\s*to\s+", "", s)                     # 'size rail to 2.5,0.1,0.1' ('=' is a space already)
    s = re.sub(r"\bby\b", " ", s)
    s = _UNIT_APART.sub(r"\1\2", s)                     # '250 cm' -> 250cm (before the x: '250 cm x 10 cm')
    words = s.split()
    if not words:
        raise bad
    if len(words) > 1 and all(_GLUED_AXIS.match(w) for w in words):     # 'x2.5 y0.1': sides, not 'x2' (times 2)
        s = " ".join(" ".join(_GLUED_AXIS.match(w).groups()) for w in words)
    elif not any(w in _DIM_AXES and w != "x" for w in words):           # (in 'z 0.1 x 2.5' the x is a side)
        s = _X_APART.sub(r"\1,", s)                                     # '2.5 x 0.1 x 0.1' -> 2.5,0.1,0.1
    words = s.split()
    times = next((w for w in num_tokens(s) if unit_of(w) in ("%", "x")), None)
    if times is not None or " percent" in f" {s} ":         # a factor: scale's job
        raise C3DError(f"size: give metres, like 'size {name} 2.5,0.1,0.1'. '{times or 'percent'}' is a share of its "
                       f"size: scale {name} {num(_factor(times)) if times and unit_of(times) else 'N'}")
    if any(w in _DIM_AXES for w in words):                    # sides by name: 'x 2.5', 'height 2', '2 tall'
        out: List[Optional[float]] = [None, None, None, None, None]     # x, y, z, length, width with a length
        toks = num_tokens(" ".join(words), glue=LENGTH)
        lengthy = any(_DIM_AXES.get(t) == 3 for t in toks)
        i = 0
        while i < len(toks):
            t = toks[i]
            pair = None
            if t in _DIM_AXES and i + 1 < len(toks) and toks[i + 1] not in _DIM_AXES:
                pair = (t, toks[i + 1])
            elif t not in _DIM_AXES and i + 1 < len(toks) and toks[i + 1] in _DIM_AXES:
                pair = (toks[i + 1], t)
            if pair is None:
                raise bad
            try:
                v = _metres(pair[1])
            except ValueError:
                raise bad
            k = _DIM_AXES[pair[0]]
            if lengthy and pair[0] in ("width", "wide"):
                k = 4                                 # with a length, a width is the other level side
            out[k] = v
            i += 2
        if not lengthy:
            return "axes", out[:3]
        if all(x is not None for x in out[:3]) or (out[4] is not None and (out[0] is not None or out[1] is not None)):
            raise bad                                 # no side left for the length (or the width)
        return "long", out
    if any(w in _DIM_KEEP for w in num_tokens(s)):            # '2.5,-,-': a dash keeps that side
        toks = num_tokens(s, glue=LENGTH)
        if len(toks) != 3:
            raise bad
        try:
            return "xyz", [None if t in _DIM_KEEP else _metres(t) for t in toks]
        except ValueError:
            raise bad
    from .primitives import _parse_size                       # (add's reader: '4,4' two sizes, '0,5' a decimal)
    joined = ",".join(words)
    if len(words) > 1 and re.fullmatch(r"[-+]?\d+,\d+\s*[a-z%]*", joined):
        joined = " ".join(words)                              # ('0 4' typed apart: two sizes, never 0,4: as add)
    try:
        one, dims = _parse_size(_unit_once(joined) if "," in joined else joined)
    except C3DError:
        raise bad
    if dims is None:
        return "longest", [float(one), None, None]
    if len(dims) == 2:
        return "two", [float(dims[0]), float(dims[1]), None]
    return "xyz", [float(x) for x in dims]


def _is_model(o: Obj) -> bool:
    """A model from a file (or a join of parts): not a shape add made (meta['shape']), not a text and not a lone
    box (12 triangles: a cube added before add kept meta['shape']). A stretch changes such a thing's proportions,
    which size says."""
    m = o.meta if isinstance(o.meta, dict) else {}
    if "shape" in m or "text" in m:
        return False
    return not (o.kind == "mesh" and o.data is not None and o.data.n_faces <= 12)


def _long_sides(want: List[Optional[float]], cur) -> List[Optional[float]]:
    """parse_dims' 'long' form for one object -> [x, y, z]: a length with a width sets the two level sides, the
    longer one now and the other ('length 2.5 width 0.1' on a rail along x: x 2.5, y 0.1, so it does not turn);
    a length alone or with other sides the longest side not named ('length 2.5 height 0.1': x or y)."""
    w = (list(want) + [None] * 5)[:5]
    out, length, width = w[:3], w[3], w[4]
    if width is not None:
        k = 0 if float(cur[0]) >= float(cur[1]) else 1
        out[k], out[1 - k] = length, width
    else:
        free = [i for i in range(3) if out[i] is None]
        out[max(free, key=lambda i: float(cur[i]))] = length
    return out


def _plain_look(scene: Scene, o: Obj) -> Tuple[bool, Optional[str]]:
    """Whether add can make o's look again -> (yes, the --color that does it): a mesh with no material, or one matte
    colour as add --color makes it (no texture, finish such as gold, glow, see-through or vertex colours)."""
    if o.kind != "mesh" or (o.data is not None and o.data.colors is not None) or len(o.materials) > 1:
        return False, None
    m = scene.materials.get(o.materials[0]) if o.materials else None
    if m is None:
        return True, None
    if m.texture or m.preset != "matte" or m.meta or abs(float(m.metallic)) > 1e-6 or \
            abs(float(m.roughness) - 0.5) > 1e-6 or float(m.emission_strength) > 0 or float(m.color[3]) < 0.999:
        return False, None
    from ..scene import color_to_hex
    return True, color_to_hex(m.color)


def _square_and_alone(scene: Scene, o: Obj) -> bool:
    """o's own axes lie along the world's (turned by quarter turns at most) and it has no parent, children or
    skeleton: a box added where it is puts the same box back."""
    if o.parent or children(scene, o) or scene.rig_of(o) is not None:
        return False
    m = np.abs(scene.world_matrix(o)[:3, :3])
    n = np.linalg.norm(m, axis=0)
    return bool(np.all((n <= 1e-12) | (m.max(axis=0) >= (1 - 1e-6) * n)))


def _grow_way(scene: Scene, o: Obj, k: int, t: float, b2, nk: float) -> int:
    """Which way along world axis k a flat object grows when it takes a thickness t (+1 or -1): away from what
    holds it (up from a table, out from a wall's front, down from under a shelf); else, lying, down when parts
    stand on it, so its top stays where they rest (a shelf; a floor plane at z=0 with a ball on it, whose slab goes
    under the floor), up otherwise (out of the floor); standing, behind the side it shows (its normals: +k when
    nk > 0)."""
    held = held_by(scene, o, b2)
    if held is not None:
        rel = held[1]
        if rel in ("on", "under"):
            if k == 2:
                return 1 if rel == "on" else -1
        elif SIDES[rel][0] == k:
            return int(SIDES[rel][1])
    if k == 2:
        def rests(xb) -> bool:                       # (as _on_top_of reads it, a floor plane's top at z=0 too)
            h = float(xb[1][2] - xb[0][2])
            return _footprints_meet(xb, b2) and \
                float(b2[1][2]) - HOLD_SHARE * h <= float(xb[0][2]) <= float(b2[1][2]) + max(GROUND_MIN, 0.02 * h)
        return -1 if any(rests(xb) for _x, xb in _others(scene, o)) else 1
    return -1 if nk > 0 else 1


def _thick_line(scene: Scene, o: Obj, k: int, sides: Sequence[float], b2) -> Optional[str]:
    """The line that gives an object, flat along world axis k, the thickness asked (sides: the three sides asked).
    A plane or grid add made, with no look add can't make again, square to the world and alone: 'for a slab:
    delete floor; add cube floor 4,4,0.1' (--at its bottom centre when that is not 0,0,0, --color its colour: one
    object, as add's flat note says, never a second floor beside the plane). Any other mesh (a disc, a textured or
    gold plane, a logo from a file) keeps its outline, look and place: 'to make it 0.05m thick: solidify plate
    -0.05' (_grow_way's side; solidify measures world metres, so a stretched one needs no apply first). A slab for
    a lying plane goes the same way (a shelf with a box on it grows down: --at its bottom then). None for a point
    cloud or splats, or a mesh whose faces face both ways."""
    if o.kind != "mesh" or o.data is None or not len(o.data.faces):
        return None
    t = float(sides[k])
    p = world_points(scene, o)
    f = np.asarray(o.data.faces, dtype=np.int64).reshape(-1, 3)
    if p is None or int(f.max()) >= len(p) or int(f.min()) < 0:
        return None
    cr = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    area = float(np.linalg.norm(cr, axis=1).sum())
    if not math.isfinite(area) or area <= 1e-18:
        return None
    nk = float(cr[:, k].sum()) / area            # +1: all of it faces +k, -1: -k; near 0: two sides facing both ways
    if float(np.linalg.det(scene.world_matrix(o)[:3, :3])) < 0:
        nk = -nk                                 # (mirrored: its faces face the other way, as solidify reads them)
    shp = shape_of(o)
    plain, col = _plain_look(scene, o)
    if shp is not None and shp[0] in ("plane", "grid") and plain and _square_and_alone(scene, o):
        line = f"delete {o.name}; add cube {o.name} {','.join(num(v) for v in sides)}"
        down = k == 2 and _grow_way(scene, o, k, t, b2, nk) < 0
        at = [float(b2[0][0] + b2[1][0]) / 2, float(b2[0][1] + b2[1][1]) / 2, float(b2[0][2]) - (t if down else 0.0)]
        if vec(at) != vec((0.0, 0.0, 0.0)):
            line += f" --at {vec(at)}"
        return "for a slab: " + line + (f" --color {col}" if col else "")
    if abs(nk) < 0.5:
        return None
    g = _grow_way(scene, o, k, t, b2, nk)
    line = f"solidify {o.name} {num(-t if nk * g > 0 else t)}"      # (solidify grows against its faces above 0)
    return f"to make it {num(t)}m thick: {line}"


def _flat_zero(want: List[Optional[float]], k: int, name: str, notes: List[str]) -> List[Optional[float]]:
    """Sides asked for an object flat along world axis k with a 0 where a side goes (a line, never wanted), read as
    add reads a plane's (primitives.zero_sides, its sides in x,y,z order around k: a standing plane's x and z): one 0
    side is the other ('size floor 4,0,0' on a floor plane: 4x4; 4,0,0.1 4x4 and the slab line), or the number typed
    for its flat side when that is a side ('3,0,2': 3x2; 'size wall 4,3,0' on a standing plane: 4 wide, 3 tall); both 0
    keep the sides it has ('0,0,0.1' as '-,-,0.1': the slab line). A side kept (-) beside a 0 is left as typed (size's
    own error says what to type)."""
    from .primitives import ZERO_HOW, zero_sides
    face = [i for i in range(3) if i != k]
    got = zero_sides([want[face[0]], want[face[1]]], want[k], keep=True)
    if got is None:
        return want
    out = list(want)
    (out[face[0]], out[face[1]]), out[k], how = got
    if how:
        notes.append(ZERO_HOW[how].format(name))
    return out


def _size_one(scene: Scene, o: Obj, form: str, want: List[Optional[float]], notes: List[str], alone: bool = False):
    """Resize one object (and what hangs under it) to the wanted sides -> (bounds before, after, factors, the
    sides asked [x, y, z] with None for one kept). alone: the only object sized, so a part resting on another keeps
    resting on it (_resize_anchor)."""
    b = need_bounds(scene, [o], o.name)
    cur = b[1] - b[0]
    big = float(cur.max())
    flat = [float(c) <= max(1e-9, 1e-7 * big) for c in cur]
    slab = None                                    # (a thickness asked for a flat side: the box that has one)
    if form == "longest":
        t = want[0]
        if t < 0:
            raise C3DError(f"size: a side can't be below 0 (got {num(t)}). Its longest side in metres, like: "
                           f"size {o.name} {num(abs(t))}")
        if t == 0 or big <= 1e-12:
            raise C3DError(f"size: {o.name} {'has no size to set' if big <= 1e-12 else 'can not be 0 m'}. Its longest "
                           f"side in metres, like: size {o.name} 2")
        tc = min(max(t, 0.001), 10000.0)
        if tc != t:
            notes.append("clamped to 0.001..10000m")
        f = np.full(3, tc / big)
    else:
        thin = [i for i in range(3) if flat[i]]
        if form == "two":
            if len(thin) == 1:                  # a flat object: its two sides in x,y,z order (a standing poster: x, z)
                two = iter(want[:2])
                want = [None if i == thin[0] else next(two) for i in range(3)]
            else:
                want = [want[0], want[0], want[1]]
        elif form == "long":                                  # 'length 2.5': its longest side alone
            want = _long_sides(want, cur)
        if len(thin) == 1 and form in ("xyz", "two"):         # (a flat object given a 0 side: as add reads it)
            want = _flat_zero(want, thin[0], o.name, notes)
        f = np.ones(3)
        for i, t in enumerate(want):
            if t is None:
                continue
            if t < 0:
                mirror = ",".join("-1" if j == i else "1" for j in range(3))
                raise C3DError(f"size: a side can't be below 0 (got {num(t)}). To mirror it: scale {o.name} {mirror}")
            if flat[i]:
                if t > 0 and slab is None:
                    slab = (i, [float(cur[j]) if want[j] is None else float(want[j]) for j in range(3)])
                continue
            if t == 0:
                a = "xyz"[i]
                if all(want[j] is None for j in range(3) if j != i):       # 'size rail x 0': no other side to set
                    raise C3DError(f"size: 0 m would make {o.name} flat along {a}. A side takes metres above 0: "
                                   f"size {o.name} {a} {num(cur[i])} is its {a} now (change the number)")
                keep = ",".join("-" if want[j] is None or (want[j] == 0 and not flat[j]) else num(want[j])
                                for j in range(3))          # (every 0 side kept: the line runs as written)
                raise C3DError(f"size: 0 m would make {o.name} flat along {a}. To keep a side, type -: "
                               f"size {o.name} {keep}")
            tc = min(max(t, 0.001), 10000.0)
            if tc != t and "clamped to 0.001..10000m" not in notes:
                notes.append("clamped to 0.001..10000m")
            f[i] = tc / float(cur[i])
    pivot, held, on_floor, stack = _resize_anchor(scene, [o], o.name if alone else "all", b)
    if not np.allclose(f, 1.0, atol=1e-12):
        transform_objects(scene, [o], about(pivot, np.diag(f)))
        _keep_held(scene, [o], held, b)
    b2 = world_bounds(scene, [o])
    notes += _resize_notes(scene, [o], o.name, b, b2, held, on_floor, stack)
    if slab is not None:                        # (last: the answer ends with the line, never a note after it)
        i, sides = slab
        line = _thick_line(scene, o, i, sides, b2)
        notes.append(f"{'xyz'[i]} kept: {o.name} is flat, with no thickness to set" + (f"; {line}" if line else ""))
    return b, b2, f, want


class _ShownNeeded(Arg):
    """A positional the parser may find left out, because hidden flags of the command stand in for it (size's --x,
    --height, --size ...), that usage, help and the cheat sheet still show as needed: <dims>."""

    def usage(self) -> str:
        return f"<{self.show or self.name}>"


_SIDE_FLAGS = ("x", "y", "z", "width", "depth", "height", "length")     # size's hidden flags: one side each
_WHOLE_FLAGS = ("size", "dimensions")                                    # ... all its sides at once
_ROUND_FLAGS = ("radius", "diameter")                                    # ... a round part's sides across
_ROUND_ALL = ("sphere", "ico")                                           # round every way: all three sides
_ROUND_AXIS = ("cylinder", "cone", "capsule", "tube", "torus", "disc")   # round about their axis: the two across it


def _typed(sides: Dict[str, object], k: str) -> Optional[str]:
    """A hidden flag of size as typed, or None when it was not."""
    v = sides.get(k)
    return str(v).strip() if v is not None and str(v).strip() else None


def _round_sides(scene: Scene, o: Obj, flag: str, value: str) -> List[str]:
    """size --radius 0.5 / --diameter 1, as add reads a radius -> the sides it sets, as words of the dims text
    ('x 1 y 1 z 1'): a sphere's three; a cylinder's, cone's, torus's or disc's two across its axis (meta['shape'], as
    it stands: a cylinder lying along x takes y and z); a model's sides that are alike (a ball from a file all three,
    a barrel the two that match). Anything else is not round: the error gives its size line."""
    try:
        v = _metres(value)
    except ValueError:
        v = math.nan
    d = 2.0 * v if flag == "radius" else v
    if not math.isfinite(d) or d <= 0:
        raise C3DError(f"size: --{flag} takes metres above 0, like: size {o.name} --{flag} "
                       f"{'0.5' if flag == 'radius' else '1'}")
    cur = size_of(scene, o)
    shp = shape_of(o)
    axes: Optional[List[int]] = None
    if shp is not None and shp[0] in _ROUND_ALL:
        axes = [0, 1, 2]
    elif shp is not None and shp[0] in _ROUND_AXIS:
        a = scene.world_matrix(o)[:3, :3] @ (shp[1] if shp[1] is not None else np.array([0.0, 0.0, 1.0]))
        k = int(np.argmax(np.abs(a)))
        axes = [i for i in range(3) if i != k]
    elif shp is None and cur is not None and float(cur.max()) > 1e-9:       # a model: its sides that are alike
        def alike(i: int, j: int) -> bool:
            return abs(float(cur[i] - cur[j])) <= 0.02 * float(max(cur[i], cur[j])) and float(cur[i]) > 1e-9
        axes = [0, 1, 2] if alike(0, 1) and alike(1, 2) else next(
            ([i, j] for i, j in ((0, 1), (1, 2), (0, 2)) if alike(i, j)), None)
    if axes is None:
        now = f": {size_line(o.name, cur)} is its size now (change the numbers)" if cur is not None else ""
        raise C3DError(f"size: {o.name} is not round, so it has no {flag}{now}")
    return [f"{'xyz'[i]} {d:.12g}" for i in axes]


_THICK_WORDS = ("thickness", "thick")                                  # size's words for its thinnest side
_WORD_SIDES = _THICK_WORDS + _ROUND_FLAGS                                # (side words read per object)


def has_side_word(text) -> bool:
    """The dims text names a side by a word that depends on the object (thickness, thick, radius, diameter)."""
    return any(w in _WORD_SIDES for w in num_tokens(_plain(text)))


def is_round(scene: Scene, o: Obj) -> bool:
    """o has a radius to set (_round_sides reads one: a sphere, cylinder, cone, torus, disc, or a model with sides
    alike)."""
    try:
        _round_sides(scene, o, "radius", "0.5")
    except C3DError:
        return False
    return True


def _round_example(word: str) -> str:
    """The metres an example line gives a round side word: radius 0.5, diameter 1."""
    return "0.5" if word.lstrip("-") == "radius" else "1"


def one_round(scene: Scene, objs: Sequence[Obj], word: str) -> C3DError:
    """size's error for radius or diameter (word: as typed, '--radius' or 'radius') with several objects: it is for one
    round object, the first of them in its line ('like: size sun radius 0.5'); none round: the first one's own
    not-round error, with its size line."""
    rnd = next((o for o in objs if is_round(scene, o)), None)
    if rnd is None:
        try:
            _round_sides(scene, objs[0], word.lstrip("-"), "1")
        except C3DError as e:
            return e
    return C3DError(f"size: {word} is for one round object, alone: like size {rnd.name if rnd else objs[0].name} "
                    f"{word} {_round_example(word)}")


def _thick_axis(scene: Scene, o: Obj, word: str, value: str, named: Dict[int, str]) -> str:
    """The side a thickness sets: o's thinnest (a tie: one no other word in the line names, z first). Another word
    naming it too ('width 2 thickness 0.1' on a panel 0.05 m thick along x) is refused: which one is meant?"""
    d = size_of(scene, o)
    if d is None:
        return "z"
    low = float(min(d))
    thin = [i for i in (2, 1, 0) if float(d[i]) <= low + 1e-9 * max(1.0, float(max(d)))]
    free = [i for i in thin if i not in named]
    if free:
        return "xyz"[free[0]]
    i = thin[0]
    raise C3DError(f"size: {word} and {named[i]} both set {o.name}'s {'xyz'[i]} side ({num(float(d[i]))} m now): "
                   f"give each side once, like: size {o.name} {'xyz'[i]} {value}")


def _side_word_text(scene: Scene, o: Obj, text: str) -> str:
    """size's side words typed without '--', read as the options are: 'thickness 0.1' or '0.1 thick' -> its thinnest
    side ('z 0.1'; on a flat object its flat side, which size keeps flat with the slab line; never a side another word
    of the line names: _thick_axis), 'radius 0.3' or 'diameter 0.6' -> the sides across a round part (_round_sides,
    as --radius). The other words stay as typed. A word with no metres says what to type (on a part that is not
    round, radius gets the not-round error and its size line)."""
    toks = num_tokens(_plain(text), glue=LENGTH)
    named = {_DIM_AXES[t]: t for t in toks if t in _DIM_AXES and _DIM_AXES[t] < 3}  # (x, width ... height, tall)
    out: List[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t not in _WORD_SIDES:
            out.append(t)
            i += 1
            continue
        if i + 1 < len(toks) and toks[i + 1] not in _DIM_AXES and toks[i + 1] not in _WORD_SIDES:
            value, i = toks[i + 1], i + 2                        # 'thickness 0.1'
        elif out and out[-1] not in _DIM_AXES:
            value, i = out.pop(), i + 1                          # '0.1 thick'
        else:
            if t in _ROUND_FLAGS and not is_round(scene, o):
                _round_sides(scene, o, t, "1")                   # (not round: that error, with its size line)
            raise C3DError(f"size: '{t}' needs metres next to it, like: size {o.name} {t} "
                           f"{_round_example(t) if t in _ROUND_FLAGS else '0.1'}")
        if t in _ROUND_FLAGS:
            out += " ".join(_round_sides(scene, o, t, value)).split()
        else:
            out += [_thick_axis(scene, o, t, value, named), value]
    return " ".join(out)


def _object_left_out(scene: Scene, obj, dims: Optional[str], flags: Sequence[str]) -> None:
    """'size 2.5,0.1,0.1' with several objects: the sides came where the object goes (dims may be left out, for the
    hidden flags, so the parser no longer asks), or before it ('size 2 rail'). The error that scale's line gets,
    with the object put first, never 'size all' (every object those same sides). Nothing when obj names an object
    or, with the dims after it, does not read as sides."""
    t = str(obj).strip() if obj is not None else ""
    low = {k.lower(): k for k in scene.objects}
    if not t or is_all(obj) or scene.is_group(obj) or t in scene.objects or t.lower() in low or \
            scene.by_file_name(t) is not None:
        return
    words = str(dims or "").split()
    named = [w for w in words if w.lower() in low and scene.objects[low[w.lower()]].kind in GEOM]
    first = low[named[0].lower()] if len(named) == 1 else None          # ('size 2 rail': the object came last)
    typed = " ".join([t] + [w for w in words if first is None or w.lower() != first.lower()])
    try:
        parse_dims(typed)
    except C3DError:
        return
    names = [o.name for o in scene.objects.values() if o.kind in GEOM]
    if names:
        shown = ", ".join(names[:10]) + (f" (+{len(names) - 10} more)" if len(names) > 10 else "")
        raise C3DError(f"size: which object? '{t}' is not one. objects: {shown}. put it first, like: "
                       f"size {' '.join([first or names[0], typed] + list(flags))}")


def _one_way(o: Obj, scene: Scene, flags: List[str], bare: List[Tuple[str, str]]) -> None:
    """size given sides by name (--x 2.5, --radius 0.5) and plain numbers too ('size rail --x 2.5 0.1 0.1': the x
    would read as 'by' between them, a 0.1x0.1x2.5 post): an error with both lines, unless the other words name
    their sides too ('x 2.5 --height 0.3')."""
    for part, typed in bare:
        try:
            form, _ = parse_dims(part, o.name)
        except C3DError:
            continue                                 # (unreadable: parse_dims' own error for the whole of it)
        if form in ("axes", "long"):
            continue
        cur = size_of(scene, o)
        now = f" All three: {size_line(o.name, cur)} is its size now (change the numbers)" if cur is not None else ""
        just = " ".join(x[2:] if x.split()[0][2:] in _SIDE_FLAGS else x for x in flags)
        one = len(flags) == 1 and flags[0].split()[0][2:] in _SIDE_FLAGS
        raise C3DError(f"size: '{' '.join(flags)}' names {'a side' if one else 'sides'} and '{typed}' none. "
                       f"Just {'that' if one else 'those'}: size {o.name} {just}.{now}")


# options models give size that name a side plainly (an unknown option, never read silently): the side they mean
_SIZE_OPTION_SIDES = {"thickness": "thin", "thick": "thin", "tall": "z", "hight": "z", "heigth": "z", "hieght": "z",
                      "wide": "x", "widht": "x", "deep": "y", "depht": "y", "lenght": "length", "lengh": "length"}


def _size_unknown(key: str, tokens: Sequence[str], scene: Optional[Scene]) -> Optional[str]:
    """size's words after 'unknown option --<key>' (registry Command.unknown): its size now and one side, the side read
    from the option where it is plain (--thickness, --thick: its thinnest side; --tall, --hight: z; --wide: x; --deep:
    y; --lenght: length) with the number typed after it (above 0), else as it is now: 'like: size ball 1,1,1 (its size
    now: change the numbers) or one side: size ball z 0.1'. A flat side (size keeps it flat) gets the line size's flat
    note gives instead: '...; for a slab: delete floor; add cube floor 4,4,0.1'. None (the parser's words) when no
    one object is named or fits."""
    if scene is None:
        return None
    low = {k.lower(): k for k in scene.objects if scene.objects[k].kind in GEOM}
    name = next((low[t.lower()] for t in tokens if t.lower() in low), None)
    if name is None:
        name = next(iter(low.values())) if len(low) == 1 else None
    d = size_of(scene, name) if name is not None else None
    if d is None:
        return None
    k = key.split("=", 1)[0]
    side = _SIZE_OPTION_SIDES.get(re.sub(r"[\s_-]+", "", k.lower()))
    if side == "thin":                                # (a tie: z first, the way a slab or a poster lies)
        side = "xyz"[min((2, 1, 0), key=lambda i: float(d[i]))]
    typed = None
    for i, t in enumerate(tokens):                    # the number typed with it: --thickness 0.1, --thickness=10cm
        if t.lower() == f"--{k.lower()}" and i + 1 < len(tokens):
            typed = tokens[i + 1]
        elif t.lower().startswith(f"--{k.lower()}="):
            typed = t.split("=", 1)[1]
    try:                                              # (only for a side it names: '--to 2' says no side)
        value = float(number(typed, "float")) if typed is not None and side is not None else None
    except (ValueError, TypeError, OverflowError):
        value = None
    if value is not None and not (math.isfinite(value) and value > 0):
        value = None                                  # (a side takes metres above 0: never offered as typed)
    side = side or "x"
    now = f"like: {size_line(name, d)} (its size now: change the numbers)"
    i = None if side == "length" else "xyz".index(side)
    cur = float(max(d[0], d[1]) if i is None else d[i])
    if i is not None and cur <= max(1e-9, 1e-7 * float(max(d))):
        # a flat side size keeps flat ('y kept: poster is flat'): the line its flat note gives for that thickness
        o = scene.objects[name]
        sides = [float(x) for x in d]
        sides[i] = value if value is not None else 0.0
        line = _thick_line(scene, o, i, sides, world_bounds(scene, [o])) if value is not None else None
        return now + (f"; {line}" if line else "")
    return f"{now} or one side: size {name} {side} {num(value if value is not None else cur)}"


@command("size", group="edit", summary="set its size in metres: size rail 2.5,0.1,0.1",
         args=[OBJ_ARG, _ShownNeeded("dims", "text", "metres x,y,z (width, depth, height); one number = its longest "
                                                     "side, in proportion; - keeps a side: 2.5,-,-; or one side: x "
                                                     "2.5, height 2", default=None)]
         # words models bring from add: read as the dims text, never listed (registry Arg.hidden)
         + [Arg(k, "str", f"its {k} in metres", default=None, flag=True, hidden=True) for k in _SIDE_FLAGS]
         + [Arg(k, "str", "its sides in metres x,y,z", default=None, flag=True, hidden=True, numbers=3)
            for k in _WHOLE_FLAGS]
         + [Arg(k, "str", f"a round part's {k} in metres", default=None, flag=True, hidden=True)
            for k in _ROUND_FLAGS],
         example="size rail 2.5,0.1,0.1", aliases=["dims", "dimensions"], unknown=_size_unknown, all_hint=False)
@mu.quiet
def size_cmd(scene: Scene, obj, dims=None, **sides):
    """Each side in metres (world x, y, z), where fit scales evenly and scale multiplies: the rail of a fence in one
    step. Scales about its centre, or the floor under it for an object on the floor (it stays there), or the face it
    touches another part with for a part that rests on, sits on or hangs under it (held_by), as scale does; a turned
    object's world sides (a shear is baked, as scale's). The option forms add reads (--x 2.5 --y 0.1, --height 0.2,
    --size 2.5,0.1,0.1, --radius 0.5) are read as the same words in dims ('x 2.5 y 0.1', 'height 0.2',
    '2.5,0.1,0.1', 'x 1 y 1 z 1' for a ball: _round_sides); sides by name with plain numbers too are refused
    (_one_way)."""
    pos = str(dims).strip() if dims is not None and str(dims).strip() else None
    flags = [f"--{k} {_typed(sides, k)}" for k in _SIDE_FLAGS + _ROUND_FLAGS if _typed(sides, k)]
    whole = [(_typed(sides, k), f"--{k} {_typed(sides, k)}") for k in _WHOLE_FLAGS if _typed(sides, k)]
    _object_left_out(scene, obj, pos, [w for _v, w in whole] + flags)
    obj, typo = own_name(scene, obj)
    objs = resolve(scene, obj, allow=GEOM, all_kinds=GEOM, verb="size")
    many = is_all(obj) or len(objs) > 1
    if pos is not None:
        pos = str(drop_own_name(pos, objs[0], scene)).strip() or None
    named = [f"{k} {_typed(sides, k)}" for k in _SIDE_FLAGS if _typed(sides, k)]
    rounds = [(k, _typed(sides, k)) for k in _ROUND_FLAGS if _typed(sides, k)]
    if rounds:                                        # (--radius 0.5: the sides it sets on this object)
        if many or len(rounds) > 1:                   # (its line names a round one of them: never a ball not there)
            raise one_round(scene, objs, f"--{rounds[0][0]}")
        named += _round_sides(scene, objs[0], *rounds[0])
    bare = whole + ([(pos, pos)] if pos else [])
    if named:
        _one_way(objs[0], scene, flags, bare)
    text = " ".join(named + [v for v, _w in bare])   # (sides by name first: 'height 0.3 x 2.5')
    if not text:                                      # (dims is optional only so the flags above can stand in for it)
        d = size_of(scene, objs[0])
        if d is None:
            raise C3DError(f"size: {objs[0].name} has no size to set")
        if many:                                      # ('size all 1,1,1' would give every object the same sides)
            shown = ", ".join(o.name for o in objs[:10]) + (" ..." if len(objs) > 10 else "")
            raise C3DError(f"size: give the sides in metres after one object's name: {size_line(objs[0].name, d)} is "
                           f"{objs[0].name}'s size now (change the numbers). objects: {shown}")
        raise C3DError(f"size: give its sides in metres: {size_line(objs[0].name, d)} is its size now (change the "
                       f"numbers), or one side: size {objs[0].name} x {num(d[0])}")
    worded = has_side_word(text)                      # ('thickness 0.1', 'radius 0.3': each object's own sides)
    if worded and many:
        word = next((w for w in num_tokens(_plain(text)) if w in _ROUND_FLAGS), None)
        if word is not None:
            raise one_round(scene, objs, word)
    form, want = parse_dims(_side_word_text(scene, objs[0], text) if worded else text, objs[0].name, typed=text)
    done = []
    for o in (top_level(scene, objs) if many else objs):
        notes: List[str] = []
        if worded and o is not objs[0]:
            form, want = parse_dims(_side_word_text(scene, o, text), o.name, typed=text)
        b, b2, f, asked = _size_one(scene, o, form, list(want), notes, alone=not many)
        done.append((o, b, b2, f, notes, asked))
    changed = any(not np.allclose(d[3], 1.0, atol=1e-12) for d in done)
    if many:
        sizes = [size_str(d[2]) for d in done]
        each = f"each {sizes[0]}" if len(set(sizes)) == 1 else ", ".join(
            f"{o.name} {s}" for (o, *_), s in zip(done[:4], sizes)) + (" ..." if len(done) > 4 else "")
        under = next((n for d in done for n in d[4] if "under the floor" in n), None)
        msg = f"size {all_word(obj)}: {len(done)} objects, {each}" + (f" ({under})" if under else "")
        return Result(with_note(msg, typo), data={"names": [d[0].name for d in done], "sizes": sizes},
                      changed=changed)
    o, b, b2, f, notes, asked = done[0]
    msg = f"size {o.name}: {size_str(b2)}"
    extra = []
    if form == "longest":
        msg += f", its longest side {num(float((b2[1] - b2[0]).max()))}m in proportion"
        extra.append(f"x{num(f[0])}")
    else:
        full = asked if form != "two" else [0.0, 0.0, 0.0]    # (two numbers: a flat side has nothing to keep)
        kept = [a for a, t in zip("xyz", full) if t is None]
        if kept and len(kept) < 3:
            extra.append(f"{' and '.join(kept)} kept")
        extra.append(f"was {size_str(b)}")
        set_ = [i for i, t in enumerate(full) if t is not None]
        if _is_model(o) and len(set_) == 1 and not np.allclose(f, f[0]):
            i = set_[0]
            extra.append(f"stretched x{vec(f)}; to keep its proportions: fit {o.name} "
                         f"{num(float((b2[1] - b2[0])[i]))} {('width', 'depth', 'height')[i]}")
    extra += [n for n in notes if n]
    if extra:
        msg += f" ({'; '.join(extra)})"
    return Result(with_note(msg, typo), data={"size": [float(x) for x in (b2[1] - b2[0])],
                                              "factor": [float(x) for x in f], "bottom": float(b2[0][2])},
                  changed=changed)


def size_of(scene: Scene, obj) -> Optional[np.ndarray]:
    """World box size (x, y, z metres) of one object (an Obj or its name, any case), or None (no such object, no
    geometry)."""
    o = obj
    if not isinstance(obj, Obj):
        low = {k.lower(): k for k in scene.objects}
        key = low.get(str(obj or "").strip().lower())
        o = scene.objects.get(key) if key else None
    if o is None:
        return None
    b = world_bounds(scene, [o])
    return None if b is None else b[1] - b[0]


def size_line(name: str, dims) -> str:
    """'size rail 2.5,0.1,0.1': the line that sets these sides (metres, written as answers write them)."""
    return f"size {name} {','.join(num(x) for x in dims)}"


def size_sentence(scene: Scene, obj, want=None) -> Optional[str]:
    """The size line the agent's repeat guard gives once fit or scale changed an object 3 times. want: the sides
    the refused line would have made -> 'To set its size outright: size rail 2.5,0.1,0.1 (it is 1x0.1x0.1m now)';
    left out -> 'To set each side in metres: size rail 1,0.1,0.1 is its size now (change the numbers)'. None when
    obj has no size."""
    d = size_of(scene, obj)
    if d is None:
        return None
    name = obj.name if isinstance(obj, Obj) else next(
        (k for k in scene.objects if k.lower() == str(obj).strip().lower()), str(obj))
    now = "x".join(num(x) for x in d) + "m"
    if want is None:
        return f"To set each side in metres: {size_line(name, d)} is its size now (change the numbers)"
    return f"To set its size outright: {size_line(name, want)} (it is {now} now)"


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
    who = _group_name(objs, obj)
    if stays:
        msg += (f" (kept on the floor: x and y only, bottom z={fmt_num(b2[0][2], 3)}; to 0,0,0 too: "
                f"center {_group_name(objs, obj)} xyz)")
    elif "z" not in axes:
        if under_floor(b, b2, always=True):          # (a model centred on 0,0,0 before: say it is in the floor)
            msg += f" (height kept, {floor_tail(b2, who)})"
        else:
            msg += f" (height kept, bottom z={num(b2[0][2])})"
    elif under_floor(b, b2, always=True):            # 'center rock xyz' after 'ground rock' sinks half of it
        msg += f" (its {floor_tail(b2, who, 'puts it on the floor and keeps it in the middle')})"
    ins = inside_of(scene, objs[0], b2) if len(objs) == 1 and not is_all(obj) else None
    if ins is not None:
        msg += f"; {inside_note(objs[0], ins)}"
    return Result(msg, data={"center": [float(x) for x in c2], "moved": [float(x) for x in delta], "axes": axes})


def _left_on(o: Obj, held: Tuple[Obj, str], b, scene: Scene) -> Result:
    """ground's answer for an object that rests on another (or hangs under it): it stays, and the line that grounds
    it anyway."""
    x, rel = held
    if rel == "on":
        xb = world_bounds(scene, [x])
        where = f"it rests on {x.name} (its bottom z={num(b[0][2])}, {x.name}'s top z={num(xb[1][2])})"
    elif rel == "under":
        xb = world_bounds(scene, [x])
        where = f"it hangs under {x.name} (its top z={num(b[1][2])}, {x.name}'s bottom z={num(xb[0][2])})"
    else:
        where = f"it sits on {x.name}'s {rel} ({SIDE_AXIS[rel]})"
    return Result(f"ground {o.name}: left where it is: {where}. On the floor anyway: ground {o.name} --force",
                  data={"rests_on": x.name, "side": rel}, changed=False)


@command("ground", group="edit", summary="put its bottom on the floor (z=0)",
         args=[OBJ_ARG, Arg("force", "bool", "put it on the floor even when it rests on another object (a part "
                                             "stacked on a part stays where it is without it)", default=False,
                            flag=True)],
         example="ground rock")
@mu.quiet
def ground_cmd(scene: Scene, obj, force=False):
    objs = resolve(scene, obj, allow=GEOM, all_kinds=GEOM, verb="ground")
    b = need_bounds(scene, objs, obj)
    dz = -float(b[0][2])
    if abs(dz) < 1e-9:
        return Result(f"ground {label(objs, obj)}: already on the ground (bottom z=0)", changed=False)
    if not force and len(objs) == 1 and not is_all(obj):     # a snowman's middle on its bottom stays there
        held = held_by(scene, objs[0], b)
        if held is not None:
            return _left_on(objs[0], held, b, scene)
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


def _turned_axis(kind: str, axis: np.ndarray, a) -> Optional[np.ndarray]:
    """A shape's axis (shape_of) after its geometry is baked with the linear map a, normalised: a cone's tip or a
    cylinder's length by a itself; a torus's hole or a disc's, plane's or grid's face as a normal (by a's inverse
    transpose, so a sheared plane's axis stays square to it). None when a flattens it (a scale of 0)."""
    m = np.asarray(a, dtype=np.float64)[:3, :3]
    if kind in _FLAT_KINDS:
        try:
            m = np.linalg.inv(m).T
        except np.linalg.LinAlgError:
            return None
    v = m @ np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if math.isfinite(n) and n > 1e-12 else None


def _carry_shape(o: Obj, a) -> None:
    """Geometry baked with the linear map a: the way add's shape points (meta['shape']['axis'], in its own space)
    turns with it (_turned_axis); left as it was when a flattens it."""
    sh = o.meta.get("shape") if isinstance(o.meta, dict) else None
    got = shape_of(o)
    if not isinstance(sh, dict) or got is None or got[1] is None:
        return
    v = _turned_axis(got[0], got[1], a)
    if v is not None:
        sh["axis"] = [float(f"{x:.9f}") + 0.0 for x in v]


def _joined_copies_shape(o: Obj, rel: Sequence[np.ndarray]) -> None:
    """array --join made o one object of copies placed by the local matrices rel: add's record of its shape stays
    when every copy points the same way (a row; a ring of upright parts), else it goes, as join's does (a ring of
    tipped cones points every way: a model now)."""
    got = shape_of(o)
    if got is None or got[1] is None:
        return
    for r in rel:
        v = _turned_axis(got[0], got[1], r)
        if v is None or float(v @ got[1]) < math.cos(math.radians(1.0)):
            o.meta.pop("shape", None)
            return


def carry_axes(o: Obj, a) -> None:
    """Geometry baked with the linear map a (apply, a baked shear, mirror --no-copy): the ways it faces and points
    turn with it, its front (meta['front']) and its shape's axis (meta['shape']['axis'])."""
    _carry_front(o, a)
    _carry_shape(o, a)


def world_front(scene: Scene, o: Obj) -> np.ndarray:
    v = scene.world_matrix(o)[:3, :3] @ own_front(o)
    n = float(np.linalg.norm(v))
    return v / n if math.isfinite(n) and n > 1e-12 else FRONT.copy()


def _turn(scene: Scene, objs: List[Obj], ax, ang: float) -> Tuple[bool, Optional[tuple], Dict[str, object]]:
    """face's and upaxis's turn, about default_pivot (one object's origin when it lies on it, else the centre). A
    grounded object stays on the floor; one that crossed the floor (bottom under it, top over it) and is tipped
    over (not a turn about z) is stood on it, a model lying half in the floor -> (kept on the ground, bounds after,
    {'pivot', 'kind', 'stood', 'tipped', 'before'})."""
    b = need_bounds(scene, objs, None)
    pivot, kind = default_pivot(scene, objs, b)
    grounded = is_grounded(b)
    v = np.asarray(AXES[ax] if isinstance(ax, str) else ax, dtype=np.float64)
    tipped = abs(float(v[2])) < 0.999 * float(np.linalg.norm(v)) and abs(ang) % 360.0 > 1e-6
    crossed = not grounded and float(b[0][2]) <= _floor_tol(b, GROUND_SHARE) and float(b[1][2]) > 0
    transform_objects(scene, objs, about(pivot, axis_angle(v, ang)))
    kept = regrounded(scene, objs, grounded)
    stood = regrounded(scene, objs, True) if crossed and tipped else False
    return kept, world_bounds(scene, objs), {"pivot": pivot, "kind": kind, "stood": stood, "tipped": tipped,
                                             "before": b}


def _turn_words(info: Dict[str, object]) -> str:
    """' around its origin 0,0,0' when _turn went around an origin (else nothing: the centre, as ever)."""
    return f" around its origin {vec(info['pivot'])}" if info["kind"] == "origin" else ""


def _turn_floor(kept: bool, b2, info: Dict[str, object], who: str) -> List[str]:
    """The floor words after a face/upaxis turn: kept on it, stood on it, or a tipped model left under it."""
    if kept:
        return ["kept on the ground"]
    if info["stood"]:
        return ["stood on the floor: its bottom was under it"]
    if info["tipped"] and under_floor(info["before"], b2, always=True):
        return [floor_tail(b2, who)]
    return []


_FLAT_KINDS = ("torus", "disc", "plane", "grid")     # shapes add makes that can lie flat (meta['shape'])
FLAT_TOP = 0.2           # lies_flat without a shape: the points in the top fifth of its height ...
FLAT_SPREAD = 0.5        # ... spread over at least half of its footprint box (a rug, a ring or a sign from a file)


def _flat_axis(scene: Scene, o: Obj) -> Optional[np.ndarray]:
    """The world way a torus's hole or a disc's, plane's or grid's face points (add's meta['shape'] axis), unit;
    None for any other object."""
    shp = shape_of(o)
    if o.kind not in GEOM or shp is None or shp[0] not in _FLAT_KINDS:
        return None
    a = scene.world_matrix(o)[:3, :3] @ (shp[1] if shp[1] is not None else np.array([0.0, 0.0, 1.0]))
    n = float(np.linalg.norm(a))
    return a / n if math.isfinite(n) and n > 1e-12 else None


def _flat_all_over(scene: Scene, o: Obj, b) -> bool:
    """A wide, low object with no shape add recorded is flat all over (a rug, a ring or a sign from a file): the
    points in the top FLAT_TOP of its height spread over at least FLAT_SPREAD of its footprint box, and no base slab
    is under it (mu.slab_of). Not a model standing on a base slab (its top fifth is the model, small next to the
    slab) or a joined build on a floor plane (the parts standing on it)."""
    p = world_points(scene, o)
    if p is None:
        return False
    p = p[np.isfinite(p).all(axis=1)]
    lo, hi = np.asarray(b[0], dtype=np.float64), np.asarray(b[1], dtype=np.float64)
    d = hi - lo
    top = p[p[:, 2] >= hi[2] - FLAT_TOP * d[2]]
    if not len(top):
        return False
    e = top[:, :2].max(axis=0) - top[:, :2].min(axis=0)
    if float(e[0] * e[1]) < FLAT_SPREAD * float(d[0] * d[1]):
        return False
    return mu.slab_of(scene, o) is None


def lies_flat(scene: Scene, o: Obj, b=None) -> bool:
    """o lies flat on its broad side with its front level: a torus, disc or plane as add makes it (its axis,
    meta['shape'], points up or down), or, for anything else, a world box whose height is at most 0.35 of its
    smaller level side and that is flat all over (_flat_all_over: a slab, a rug, a ring from a file; not a model on
    a base slab or a joined build on a floor plane). face then says how to stand it up: 'face <obj> -y' and
    'face <obj>' found nothing to do on a lying ring. A model lying on its back (front up or down) is face's own
    fix, so it is not 'flat' here."""
    if o.kind not in GEOM:
        return False
    b = world_bounds(scene, [o]) if b is None else b
    if b is None or abs(float(world_front(scene, o)[2])) >= 0.5:
        return False
    if shape_of(o) is not None:              # a shape add made: only the flat ones (a cube slab is meant to lie)
        a = _flat_axis(scene, o)
        return a is not None and abs(float(a[2])) >= 0.9
    d = b[1] - b[0]
    return float(d[2]) <= 0.35 * float(min(d[0], d[1])) and _flat_all_over(scene, o, b)


def _flat_side(o: Obj) -> str:
    """'its hole' (a torus) or 'its flat side' (a disc, plane, grid or anything flat)."""
    shp = shape_of(o)
    return "its hole" if shp is not None and shp[0] == "torus" else "its flat side"


def flat_note(scene: Scene, o: Obj, b, who: str, when: str = "") -> str:
    """'ring lies flat (0.3x0.3x0.06m), its hole facing up. To stand it up facing the front: face ring z' (face z
    stands it up and keeps that side as its front, so a later 'face ring' leaves it standing). A torus, disc or
    plane add made whose axis points down faces down: '... its flat side facing down. ...: face plate -z'. when: ''
    (with its size), 'still' or 'now' (after a turn, whose answer gave the size: it lay flat before, or the turn
    laid it flat)."""
    a = _flat_axis(scene, o)
    down = a is not None and float(a[2]) < 0
    head = {"still": "still lies flat", "now": "lies flat now"}.get(when, f"lies flat ({size_str(b)})")
    return (f"{o.name} {head}, {_flat_side(o)} facing {'down' if down else 'up'}. To stand it up facing the front: "
            f"face {who} {'-z' if down else 'z'}")


FACE_TOL = 1.0           # degrees: a ring or sign add made faces a way (standing_way) when its axis is this close to it
_WAY_YAW = {"x": -90.0, "-x": 90.0, "y": 180.0}       # the turn about z that 'face <obj> <way>' makes (_FACE_FIX)


def _stand_yaw(scene: Scene, o: Obj) -> Optional[float]:
    """The turn about z (degrees, -180..180) that brings the level part of a standing torus's, disc's, plane's or
    grid's axis to the front (-y; a torus to -y or +y, whichever is nearer: the hole goes through); None for any
    other object, or one that lies flat or is tipped (its axis more than 30 degrees off level)."""
    a = _flat_axis(scene, o)
    if a is None or abs(float(a[2])) >= 0.5:
        return None
    ang = -90.0 - math.degrees(math.atan2(float(a[1]), float(a[0])))
    ang = (ang + 180.0) % 360.0 - 180.0
    if shape_of(o)[0] == "torus" and abs(ang) > 90.0:
        ang -= math.copysign(180.0, ang)
    return 180.0 if ang <= -180.0 + 1e-9 else ang


def standing_way(scene: Scene, o: Obj) -> Optional[str]:
    """How a torus, disc, plane or grid add made stands (its axis level, within 30 degrees), within FACE_TOL degrees:
    '-y' facing the front (a torus either way along y: the hole goes through), 'y' facing the back (a disc, plane or
    grid), 'x' or '-x' sideways (rotate ring y 90); 'turned' in between (rotate ring z 50: stand_note gives the turn
    about z, never a face line, whose quarter turns would leave it off the front). None for any other object, or one
    that lies flat or is tipped."""
    ang = _stand_yaw(scene, o)
    if ang is None:
        return None
    if abs(ang) <= FACE_TOL:
        return "-y"
    return next((w for w, y in _WAY_YAW.items() if abs((ang - y + 180.0) % 360.0 - 180.0) <= FACE_TOL), "turned")


def stand_note(scene: Scene, o: Obj, way: str, who: str) -> str:
    """'ring stands with its hole facing -x. To turn it to face the front: face ring -x' (face <way> says where it
    faces now: it turns that way to -y); turned in between: 'ring stands with its hole turned 50 degrees from the
    front. To turn it to face the front: rotate ring z -50'; for the front: 'ring already stands, its hole facing the
    front (-y)'."""
    if way == "-y":
        return f"{o.name} already stands, {_flat_side(o)} facing the front (-y)"
    if way == "turned":
        ang = _stand_yaw(scene, o) or 0.0
        return (f"{o.name} stands with {_flat_side(o)} turned {deg(abs(ang))} degrees from the front. To turn it to "
                f"face the front: rotate {who} z {deg(ang)}")
    return f"{o.name} stands with {_flat_side(o)} facing {way}. To turn it to face the front: face {who} {way}"


def _how_it_faces(scene: Scene, o: Obj, b, who: str, when: str = "") -> Optional[str]:
    """face's note on one object that a ring or a sign should face otherwise: it lies flat (flat_note) or a torus,
    disc or plane add made stands facing another way (stand_note); None otherwise."""
    b = world_bounds(scene, [o]) if b is None else b
    if lies_flat(scene, o, b):
        return flat_note(scene, o, b, who, when)
    way = standing_way(scene, o)
    return stand_note(scene, o, way, who) if way not in (None, "-y") else None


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
    kept, b2, info = _turn(scene, objs, ax, ang)
    for o in objs:                               # upright now, facing the camera as files made for Blender do
        set_world_front(scene, o)
    msg = (f"upaxis {label(objs, obj)}: {axis}-up -> z-up (turned {num(ang)} about {ax}{_turn_words(info)}). "
           f"size {size_str(b2)}")
    floor = _turn_floor(kept, b2, info, who)
    if floor:
        msg += f" ({'; '.join(floor)})"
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
    one = objs[0] if len(objs) == 1 else None
    if axis == "auto":
        return _face_auto(scene, objs, obj, who)
    if axis == "-y":
        changed = any([set_world_front(scene, o) for o in objs])
        note = _how_it_faces(scene, one, None, who) if one is not None else None
        if note:                                    # a ring lying on the floor, or standing sideways, 'faces -y' too
            return Result(f"face {one.name}: its front already faces -y, but {note}", changed=changed)
        return Result(f"face {label(objs, obj)}: front already faces -y (the camera), nothing to do",
                      changed=changed)
    way = standing_way(scene, one) if one is not None and axis in ("z", "-z") else None
    if way is not None:          # (face z stands up a lying ring; this one stands: tipping it would lay it flat)
        tail = ": nothing to do" if way == "-y" else ""
        return Result(f"face {one.name}: {stand_note(scene, one, way, who)}{tail}", changed=False)
    flat0 = one is not None and lies_flat(scene, one)
    ax, ang = _FACE_FIX[axis]
    kept, b2, info = _turn(scene, objs, ax, ang)
    for o in objs:
        set_world_front(scene, o)
    msg = (f"face {label(objs, obj)}: front {axis} -> -y (turned {num(ang)} about {ax}{_turn_words(info)}). "
           f"size {size_str(b2)}")
    floor = _turn_floor(kept, b2, info, who)
    if floor:
        msg += f" ({'; '.join(floor)})"
    note = _how_it_faces(scene, one, b2, who, "still" if flat0 else "now") if one is not None else None
    if note:
        msg += f". {note}"
    return Result(msg, data={"size": [float(x) for x in (b2[1] - b2[0])]})


def _face_auto(scene: Scene, objs: List[Obj], obj, who: str) -> Result:
    """'face rock' / 'face rock camera': turn each object so its own front (own_front) faces -Y again."""
    flat0 = len(objs) == 1 and lies_flat(scene, objs[0])
    turned = []
    for o in top_level(scene, objs):
        d = world_front(scene, o)
        ax, name, ang = _yaw_to_front(d)
        if abs(ang) < 0.01:
            continue
        kept, _, info = _turn(scene, [o], ax, ang)
        turned.append((o, name, ang, kept, info))
    tip = f"if the model itself faces another way, say where it faces now: face {who} x (or -x, y, z, -z)"
    if not turned:
        note = _how_it_faces(scene, objs[0], None, who) if len(objs) == 1 else None
        if note:                                    # the flat or sideways ring: how to stand it up, not the tip
            return Result(f"face {objs[0].name}: its front already faces -y, but {note}", changed=False)
        return Result(f"face {label(objs, obj)}: its front already faces -y (the camera), nothing to do. {tip}",
                      changed=False)
    b2 = world_bounds(scene, objs)
    if len(turned) == 1 and len(objs) == 1:
        o, name, ang, kept, info = turned[0]
        msg = (f"face {o.name}: its own front turned to -y (the camera): {num(ang)} about {name}"
               f"{_turn_words(info)}. rot {degs(o.rotation)}, size {size_str(b2)}")
        floor = _turn_floor(kept, b2, info, who)
        if floor:
            msg += f" ({'; '.join(floor)})"
        note = _how_it_faces(scene, o, b2, who, "still" if flat0 else "now")
        if note:
            msg += f". {note}"
    else:
        each = ", ".join(f"{o.name} {num(ang)} about {name}" for o, name, ang, *_ in turned[:5])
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
        if not as_added(o) and bake_object(scene, o):
            done.append(o.name)
            d = o.data
            unit = "verts" if o.kind == "mesh" else o.kind
            counts[unit] = counts.get(unit, 0) + (d.n_verts if o.kind == "mesh" else
                                                  (d.n_points if o.kind == "points" else d.n_splats))
    if not done:
        who = "it has" if len(objs) == 1 and not is_all(obj) else "they have"
        return Result(f"apply {label(objs, obj)}: nothing to bake: {who} no move, turn or scale", changed=False)
    what = ", ".join(f"{n:,} {u}" for u, n in counts.items())
    msg = f"apply {label(objs, obj)}: transforms baked into {what}; location 0,0,0 rot 0,0,0 scale 1"
    return Result(msg, data={"objects": done})


@command("unrig", group="edit", summary="make a rigged mesh static: no skeleton or animations",
         args=[Arg("obj", "obj", "rigged mesh name, or all", kinds=("mesh",))], example="unrig hero",
         aliases=["unskin"])
@mu.quiet
def unrig_cmd(scene: Scene, obj):
    objs = resolve(scene, obj, allow=("mesh",), all_kinds=("mesh",), verb="unrig")
    done = [(o, scene.rig_of(o)) for o in objs if scene.rig_of(o) is not None]
    for o, _ in done:
        rig.make_static(o, "unrig")
    if not done:
        if len(objs) > 1:
            return Result(f"unrig {all_word(obj)}: no mesh has a skeleton (nothing to do)", changed=False)
        o = objs[0]
        if o.rig_counts() is not None:
            return Result(f"unrig {o.name}: already static ({scene.describe_object(o).rsplit('(static: ', 1)[-1]}",
                          changed=False)
        return Result(f"unrig {o.name}: {o.name} has no skeleton (nothing to do)", changed=False)
    if len(done) == 1 and len(objs) == 1:
        o = done[0][0]
        gone = rig.counts_words(*(o.rig_counts() or (0, 0)))     # (the counts make_static kept; hand-edited: 0)
        msg = f"unrig {o.name}: a static mesh now (its skeleton{' of ' + gone if gone else ''} dropped)"
    else:
        names = ", ".join(o.name for o, _ in done[:6]) + ("..." if len(done) > 6 else "")
        msg = f"unrig {label(objs, obj)}: {len(done)} static mesh{'es' if len(done) != 1 else ''} now ({names})"
    return Result(msg, data={"objects": [o.name for o, _ in done]})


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
            raise C3DError(f"duplicate {all_word(obj)} makes one copy of each object; leave out the name")
    made = []
    copies = []
    for o in objs:
        new = copy.deepcopy(o)
        _a_copy_is_a_new_part(new)
        new.name = name or safe_name(o.name)
        scene.add(new)
        if np.any(off != 0):
            transform_objects(scene, [new], mat_t(off))
        _added_too(o, new)
        made.append(new.name)
        copies.append(new)
    rig.fresh_instances(scene, copies)           # (a copy of a rigged character has its own skeleton)
    if len(made) == 1:
        msg = f"duplicate {objs[0].name} -> {made[0]}"
        if np.any(off != 0):
            msg += f" (moved {vec(off)})"
        else:
            msg += f" in the same place; move it with: move {made[0]} 2,0,0"
    else:
        msg = f"duplicate {all_word(obj)}: {len(made)} copies ({', '.join(made[:6])}{'...' if len(made) > 6 else ''})"
    return Result(msg, data={"names": made})


@command("delete", group="edit", summary="remove an object ('delete all' clears the scene)",
         args=[Arg("obj", "text", "object name, a list like a,b (or a..c, a*), or all")], example="delete rock",
         aliases=["del", "remove"])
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
    for t in toks:                          # (a slab or the file a model came from: never the whole model; all words
        _not_an_object(scene, t)            # first, so 'delete robot's slab' gets that, not 'did you mean robot?')
    # every name is found before anything is removed: names, lists (a,b), ranges (crate..crate_5: only that series,
    # never a rail added between a post and its copies), wildcards (crate*)
    passed: List[Tuple[str, str]] = []
    objs = scene.pick(str(obj), skipped=passed)
    names = [o.name for o in objs]
    for o in objs:
        detach_children(scene, o)
        scene.remove(o.name)
    left = len(scene.objects)
    kept = f"; {range_note(passed, 'kept')}" if passed else ""
    return Result(f"delete {', '.join(names)}: removed ({left} object{'s' if left != 1 else ''} left{kept})",
                  data={"removed": names})


_SLAB_WORDS_RE = re.compile(r"(?<![a-z])(?:slabs?|bases?|baseplates?|platforms?|plinths?|pedestals?|plates?|floors?|"
                            r"ground)(?![a-z])", re.I)


def _file_stem(name: str) -> str:
    base = re.split(r"[/\\]", str(name).strip().lower())[-1]
    return base.rsplit(".", 1)[0] if "." in base[1:] else base


def _not_an_object(scene: Scene, t: str) -> None:
    """delete's error for a word that names no object but the file a model came from (its meta['file']: 'delete
    robot_on_slab.glb' must never remove the robot) or a slab ('slab', 'robot_on_slab', 'floor': a base slab is part
    of a mesh): what it is and the line that does the job (clean <obj> --slab, separate <obj>, cut <obj> bottom N).
    Any other word gets scene.get's own error (as does a slab word near another object's name)."""
    low = str(t).strip().lower()
    if not low or low in {n.lower() for n in scene.objects}:
        return
    objs = ", ".join(scene.objects) or "(none)"
    stem = _file_stem(low)
    src = [o for o in scene.objects.values() if isinstance(o.meta, dict) and isinstance(o.meta.get("file"), str)
           and stem and _file_stem(o.meta["file"]) == stem]
    if len(src) > 1:
        raise C3DError(f"no object named '{t}': it is the file {', '.join(o.name for o in src[:6])} came from, not an "
                       f"object; delete takes object names. objects: {objs}")
    if src:
        o = src[0]
        s = mu.slab_of(scene, o)
        if s:
            what = f"its{mu.slab_words(s)[1:]} is part of its mesh: clean {o.name} --slab cuts it off"
        elif o.kind == "mesh" and o.data is not None and o.data.n_faces and \
                mu.loose_parts(o.data.positions, o.data.faces)[1] > 1:
            what = f"its loose parts: separate {o.name} makes each one an object of its own"
        elif o.kind == "mesh":
            what = f"to cut something off its bottom: cut {o.name} bottom 0.05 (metres up from its bottom)"
        else:
            what = "delete takes object names"
        raise C3DError(f"no object named '{t}': it is the file {o.name} came from, and {o.name} is the whole model. "
                       f"{what}. objects: {objs}")
    if not _SLAB_WORDS_RE.search(low):
        return
    on = [(o, s) for o in scene.objects.values() for s in [mu.slab_of(scene, o)] if s]
    near = difflib.get_close_matches(str(t), list(scene.objects), n=3, cutoff=0.5)
    if not on or any(n not in {o.name for o, _ in on} for n in near):
        return                              # (no slab, or it may mean another object: 'did you mean')
    if len(on) == 1:
        o, s = on[0]
        raise C3DError(f"no object named '{t}': {o.name}'s{mu.slab_words(s)[1:]} is part of its mesh, not an object. "
                       f"clean {o.name} --slab cuts it off. objects: {objs}")
    raise C3DError(f"no object named '{t}': the slabs under {', '.join(o.name for o, _ in on[:6])} are part of their "
                   f"meshes, not objects. clean all --slab cuts them off. objects: {objs}")


@command("rename", group="edit", summary="rename an object",
         args=[Arg("obj", "obj", "object name"), Arg("name", "str", "the new name")],
         example="rename rock boulder")
@mu.quiet
def rename_cmd(scene: Scene, obj, name):
    o = scene.get(obj)
    new = check_name(name)
    if new == o.name:
        took = _takes_the_files_name(o, new)
        return Result(f"rename {o.name}: already named {new}{took}", changed=bool(took))
    other = next((k for k in scene.objects if k.lower() == new.lower() and k != o.name), None)
    if other:
        raise C3DError(f"an object named '{other}' already exists. Pick another name, like {new}_2")
    old = o.name
    took = _takes_the_files_name(o, new)
    scene.rename(old, new)
    return Result(f"rename {old} -> {new}{took}", data={"name": new})


def _takes_the_files_name(o: Obj, new: str) -> str:
    """rename: a name typed with rename goes into written files from then on, in place of the name the object had in
    its file (meta['name_in_file'], which the glTF writer gives back). -> the answer's note when that name was
    another one, else ''."""
    was = o.meta.pop("name_in_file", None) if isinstance(o.meta, dict) else None
    if isinstance(was, str) and was and was != new:
        return f" (files you export now call it {new}, not {was})"
    return ""


def _added_too(o: Obj, new: Obj) -> None:
    """A copy of a part as add made it (as_added), moved only, is one too where it stands: apply has nothing to bake
    on it either. Any other copy keeps no such place (meta['shape']['at'] dropped). (copy.deepcopy: the copy's
    record is its own.)"""
    sh = new.meta.get("shape") if isinstance(new.meta, dict) else None
    if not isinstance(sh, dict):
        return
    if as_added(o) and np.allclose(new.rotation, 0.0, atol=1e-9) and np.allclose(new.scale, 1.0, atol=1e-9) \
            and not new.parent:
        sh["at"] = [float(v) for v in new.location]
    else:
        sh.pop("at", None)


def _a_copy_is_a_new_part(new: Obj) -> None:
    """duplicate/array: the name the original had in its file (meta['name_in_file']) stays the original's, so a game
    still finds its part by it ('asset' next to crate2); written files call a copy by its own name."""
    if isinstance(new.meta, dict):
        new.meta.pop("name_in_file", None)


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
        msg = f"{verb} {all_word(obj)}: {len(changed)} now {state} ({names})"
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


def _names_text(names: Sequence[str], n: int = 8) -> str:
    """'post, post_2, post_3' (at most n names, then '+12 more')."""
    return ", ".join(names[:n]) + (f" +{len(names) - n} more" if len(names) > n else "")


def _kinds_text(objs: Sequence[Obj]) -> str:
    """'lamp (light), cam (camera)' for an answer (at most 6, then '+N more')."""
    return _names_text([f"{o.name} ({o.kind})" for o in objs], 6)


def _mergeable(scene: Scene) -> str:
    """What join could merge here: 'objects it can merge: crate, rock', or that there is none."""
    fit = [o.name for o in scene.objects.values() if o.kind in GEOM]
    return f"objects it can merge: {_names_text(fit, 10)}" if fit else "the scene has no mesh, point cloud or splats"


def _join_pick(scene: Scene, toks: Sequence[str]) -> Tuple[List[Obj], List[Obj], List[Tuple[str, str]], bool]:
    """join's words -> (the objects to merge, what a pattern found that join cannot merge, what a range passed over as
    no part of its series (Scene.pick), whether a pattern was typed). A name typed out is kept whatever it is (join's
    one-kind error says it); a range (rock..rock_5) or wildcard (rock*) takes only meshes, points and splats."""
    objs: List[Obj] = []
    other: List[Obj] = []
    passed: List[Tuple[str, str]] = []
    pattern = False
    names = {k.lower() for k in scene.objects}
    for t in toks:
        got = scene.pick(t, skipped=passed)
        if t.lower() not in names and ("*" in t or "?" in t or ".." in t.strip(".")):
            pattern = True
            other += [o for o in got if o.kind not in GEOM and not any(o is x for x in other)]
            got = [o for o in got if o.kind in GEOM]
        objs += [o for o in got if not any(o is x for x in objs)]
    other = [o for o in other if not any(o is x for x in objs)]          # (named too: join's own error says it)
    passed = [p for p in passed if not any(o.name == p[0] for o in objs)]
    return objs, other, passed, pattern


@command("join", group="edit", summary="merge objects into one: join rock tree",
         args=[Arg("names", "text", "object names: a list like a,b (or a..c, a*), or all", default="all"),
               Arg("name", "str", "name of the joined object; left out = the first one's", default=None, flag=True)],
         example="join rock tree --name pile", aliases=["combine"])
@mu.quiet
def join_cmd(scene: Scene, names="all", name=None):
    toks = [t for t in re.split(r"[,\s+&;]+", str(names or "all")) if t and t.lower() not in ("and", "with")]
    other: List[Obj] = []                   # what a pattern found that join cannot merge (a light called crate_lamp)
    passed: List[Tuple[str, str]] = []      # what a range passed over (a rail between a post and its copies)
    pattern = False
    if not toks or any(is_all(t) for t in toks):
        by_kind = {k: [o for o in scene.objects.values() if o.kind == k and o.visible] for k in GEOM}
        if not any(by_kind.values()):
            by_kind = {k: [o for o in scene.objects.values() if o.kind == k] for k in GEOM}
        kind = max(GEOM, key=lambda k: len(by_kind[k]))
        objs = by_kind[kind]
        if len(objs) < 2:
            raise C3DError("join needs at least 2 meshes (or 2 point clouds). objects: "
                           + (", ".join(scene.objects) or "(none)"))
    else:                                   # names, lists, ranges (rock..rock_5) and wildcards (rock*): a pattern takes
        objs, other, passed, pattern = _join_pick(scene, toks)   # only what join can merge; the answer says the rest
        if len(objs) < 2 and other:             # ('join lamp*' with lamps that are lights: what they are)
            have = f"only {objs[0].name} and " if objs else ""
            raise C3DError(f"join merges meshes, point clouds or splats; {' '.join(toks)} names {have}"
                           f"{_kinds_text(other)}. {_mergeable(scene)}")
    if len(objs) < 2:
        raise C3DError(f"join needs 2 or more objects, like: join {objs[0].name if objs else 'rock'} other")
    kinds = {o.kind for o in objs}
    if len(kinds) > 1 or not kinds <= set(GEOM):
        desc = ", ".join(f"{o.name} ({o.kind})" for o in objs)
        raise C3DError(f"join needs objects of one kind (all meshes, all points or all splats); got {desc}")
    kind = objs[0].kind
    new_name = check_name(name) if name else safe_name(objs[0].name)
    mats = [scene.world_matrix(o) for o in objs]
    rigs = rig.join_plan(scene, objs, mats)         # (one skeleton's own parts keep it, on one skin: rig.joinable)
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
    tail = rig.join_apply(new, rigs)
    unit = _count(new)[1]
    picked = f" ({_names_text([o.name for o in objs])})" if pattern else ""     # (a pattern: what it took)
    msg = f"join: {len(objs)} {nice_kinds([kind])}{picked} -> {new.name} ({before:,} {unit}"
    msg += f", {len(slots)} materials)" if slots else ")"
    notes = [x for x in (note, f"left out {_kinds_text(other)}: join merges meshes, point clouds or splats"
                         if other else None, range_note(passed) if passed else None) if x]
    if notes:
        msg += f" ({'; '.join(notes)})"
    msg += tail
    return Result(msg, data={"name": new.name, "count": before, "materials": slots})


def _nearest_part(cent_small: np.ndarray, cent_big: np.ndarray) -> np.ndarray:
    out = np.empty(len(cent_small), dtype=np.int64)
    step = max(1, 4_000_000 // max(1, len(cent_big)))
    for i in range(0, len(cent_small), step):
        d = ((cent_small[i:i + step, None, :] - cent_big[None, :, :]) ** 2).sum(-1)
        out[i:i + step] = np.argmin(d, axis=1)
    return out


def _slab_in_one_piece(scene: Scene, o: Obj) -> str:
    """'; a 3 cm slab 1.99x1.99m is part of it: clean robot --slab cuts it off' for a mesh in one piece that stands on
    a base slab (welded to it, so separate cannot split it off), else ''."""
    s = mu.slab_of(scene, o)
    return f"; {mu.slab_words(s)} is part of it: clean {o.name} --slab cuts it off" if s else ""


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
            lines.append(f"separate {o.name}: one piece already ({nf:,} tris)" + _slab_in_one_piece(scene, o))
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
            rig.copy_to(o, new)                   # (a piece of a rigged character keeps its skeleton)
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
    span: Dict[str, List[float]] = {}           # a row: where it runs, along each axis its step moves
    if radius > 0:
        radius = max(radius, 0.001)
        for k in range(n):
            ang = 360.0 * k / n
            mats.append(mat_t(c) @ mat_l(axis_angle(AXES["z"], ang)) @ mat_t((radius, 0.0, 0.0)) @ mat_t(-c))
        how = f"on a ring r={num(radius)}m around {vec(c[:2])}"
    else:
        dims = b[1] - b[0]
        w = float(dims[0]) if dims[0] > 1e-9 else float(max(dims.max(), 1.0))
        if offset is None:
            step = np.array([w * 1.25, 0.0, 0.0])
        else:
            step = np.asarray(offset, dtype=np.float64)
            if not np.all(np.isfinite(step)):
                raise C3DError("array: --offset needs 3 numbers, like --offset 2,0,0")
            if np.all(np.abs(step) <= 1e-9):
                # every copy in one place is never a row: the line steps by its width and a quarter, as the default
                raise C3DError(f"array: a step of 0,0,0 puts every copy in the same place. like: array {o.name} "
                               f"{n} {vec((w * 1.25, 0.0, 0.0))}")
        for k in range(n):
            mats.append(mat_t(step * k))
        how = f"step {vec(step)}"
        run = step * (n - 1)
        for k in range(3):                        # (a part running along the row: its length and where it goes)
            if abs(float(step[k])) > 1e-9:
                span["xyz"[k]] = [float(b[0][k]) + min(0.0, float(run[k])), float(b[1][k]) + max(0.0, float(run[k]))]
    w0 = scene.world_matrix(o)
    rigged = scene.rig_of(o) is not None
    if join:
        try:
            inv = np.linalg.inv(w0)
        except np.linalg.LinAlgError:
            raise C3DError(f"'{o.name}' has zero scale; fix it with: scale {o.name} 1")
        rel = [inv @ t @ w0 for t in mats]
        _joined_copies_shape(o, rel)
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
        msg = f"array {o.name}: {n} copies joined, {how} ({total:,} {unit}){_span_words(span)}"
        if rigged and rig.make_static(o, "array --join"):
            msg += (f"; a static mesh: one skeleton cannot move {n} copies (array without --join keeps one per "
                    f"copy)")
        names = [o.name]
    else:
        names = [o.name]
        for k in range(1, n):
            new = copy.deepcopy(o)
            _a_copy_is_a_new_part(new)
            new.name = safe_name(f"{o.name}_{k + 1}")
            scene.add(new)
            set_world(scene, new, mats[k] @ w0)
            _added_too(o, new)
            rig.fresh_instances(scene, [new])     # (each copy of a rigged character has its own skeleton)
            names.append(new.name)
        if not np.allclose(mats[0], np.eye(4)):
            set_world(scene, o, mats[0] @ w0)
        msg = f"array {o.name}: {n} objects {how} ({names[0]}..{names[-1]}){_span_words(span)}"
    if notes:
        msg += f" ({'; '.join(notes)})"
    data = {"names": names, "count": n}
    if span:
        data["span"] = span
    return Result(msg, data=data)


def _span_words(span: Dict[str, List[float]]) -> str:
    """', spanning x -0.05..2.55 (2.6 m)': where a row of copies runs, along each axis its step moves (a rail along
    the tops of posts takes its length and middle from it); '' for a ring."""
    return "".join(f"{', spanning' if i == 0 else ','} {k} {num(lo)}..{num(hi)} ({num(hi - lo)} m)"
                   for i, (k, (lo, hi)) in enumerate(span.items()))

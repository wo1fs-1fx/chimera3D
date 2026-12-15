"""Conversions shared by the file readers/writers.

* Axis frames.  c3d is Z-up with -Y as the front (Blender).  Row-vector arrays convert with
  ``P_dst = P_src @ M.T`` where ``M`` maps a column vector from one frame to the other:

  =========  ==============================  =====================================
  frame      used by                         to c3d
  =========  ==============================  =====================================
  glTF/RUB   .glb/.gltf, .obj, SPZ           (x, y, z) -> (x, -z, y)   = Rx(+90)
  OpenCV     3DGS .ply and .splat (default)  (x, y, z) -> (x, z, -y)   = Rx(-90)
  =========  ==============================  =====================================

  Both are proper rotations, so triangle winding and splat handedness survive.
* ``bake_object``: world transform baked into a copy of the geometry (mesh/points/splats).
* ``rotate_sh``: higher-order spherical-harmonic colours for a rotated frame (3DGS basis).
* ``points_to_tri_mesh``: one small triangle per point, facing -Y (Mixxer needs faces). The one
  implementation behind 'export --target mixxer' and 'points-to-mesh'.  Its numpy-only parts
  (``stratified_indices``, ``morton_codes``, ``knn_mean_dist``, ``point_spacing``, ``points_to_triangles``,
  ``tri_cloud``) live in thin.py and are re-exported here (ops/points.py imports them from here).
* ``retime_camera_anim`` / ``shift_camera_anim``: a camera move onto another fps / first frame, with
  its params (frame_start, frames, cuts, hits, beat_frames) kept in step; ``renumber_camera_params``
  for a move whose first frame moved with the scene's frame_start (frames untouched).
* ``splats_to_points``, ``bake_colors`` (material x vertex colour x texture -> vertex colours),
  ``merge_meshes``, ``safe_name``, ``slugify``.
* Names at the file boundary: ``safe_name`` reads a file's names into the scene (ASCII, at most 48, our old
  ``C3D_`` prefix dropped); ``export_names`` / ``export_name`` give a written glTF's nodes the objects' names, or
  the names they had in their file (obj.meta['name_in_file']); ``node_name`` is the Mixxer profile's ``C3D_<slug>``.
"""
from __future__ import annotations

import io as _io
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..scene import C3DError, Mesh, Points, Splats, matrix3_to_quat, srgb_to_linear, transform_normals
from .thin import (FRONT, MIXXER_MAX_POINTS, _SHIFTS, _facing_basis, _spread3,  # noqa: F401 (re-exports)
                   knn_mean_dist, morton_codes, point_spacing, points_to_triangles, stratified_indices,
                   tri_cloud)

SH_C0 = 0.28209479177387814

GLTF_TO_C3D = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)   # Rx(+90)
C3D_TO_GLTF = GLTF_TO_C3D.T.copy()                                             # Rx(-90)
CV_TO_C3D = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)     # Rx(-90)
C3D_TO_CV = CV_TO_C3D.T.copy()                                                 # Rx(+90)
RUB_TO_C3D = GLTF_TO_C3D
C3D_TO_RUB = C3D_TO_GLTF

RESERVED_PREFIXES = ("MX_", "MX ", "L_", "CAM_", "FX_", "AUDIO_CTRL")


# --------------------------------------------------------------------------
# names
# --------------------------------------------------------------------------

_GENERIC = re.compile(r"^(mesh|object|obj|node|geometry|geom|default|model|scene|untitled|primitive|group|"
                      r"pointcloud|points|splats?|c3d|asset)?[_.\-]?\d*$", re.IGNORECASE)    # (asset: Chimera's props)


def safe_name(name: Optional[str], fallback: str = "object") -> str:
    """Shell-friendly object/material name that never uses a prefix Mixxer reserves."""
    s = (name or "").strip()
    if s.upper().startswith("C3D_") and len(s) > 4:
        s = s[4:]                      # our own export prefix: strip on the way back in
    s = re.sub(r"[^A-Za-z0-9_.\-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_.-")
    if not s:
        s = fallback
    for p in RESERVED_PREFIXES:
        if s.startswith(p.replace(" ", "_")) or s.startswith(p):
            s = "c3d_" + s
            break
    return s[:48]


def is_generic_name(name: str) -> bool:
    return bool(_GENERIC.match(name or ""))


def slugify(name: Optional[str], fallback: str = "c3d") -> str:
    """[a-z0-9_-]{1,48} (Mixxer shows the file stem)."""
    s = (name or "").strip().lower()
    s = re.sub(r"[^a-z0-9_\-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_-")
    return (s or fallback)[:48]


def node_name(name: str) -> str:
    """The Mixxer profile's one node and mesh: C3D_<slug> (other files name nodes with export_names)."""
    n = safe_name(name)
    return n if n.startswith("C3D_") else "C3D_" + n


_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]+")


def is_reserved(name: str) -> bool:
    """Does a name start with a prefix Mixxer reserves (MX_, 'MX ', L_, CAM_, FX_, AUDIO_CTRL)? (safe_name's test)"""
    return any(name.startswith(p) or name.startswith(p.replace(" ", "_")) for p in RESERVED_PREFIXES)


def export_name(name: Optional[str], fallback: str = "object") -> str:
    """The name a written glTF gives an object's node and mesh: the name as it is (glTF names are free UTF-8, and
    three.js finds parts by their exact name: no ASCII-only or 48-character cut), control characters dropped and its
    ends stripped; 'c3d_' in front of a name Mixxer reserves."""
    s = _CONTROL.sub("", str(name if name is not None else "")).strip() or fallback
    return "c3d_" + s if is_reserved(s) else s


def export_names(objs: Sequence[Any]) -> Dict[str, str]:
    """{object name: its node's name} for the objects one file gets: the name the object had in the file it came
    from (obj.meta['name_in_file'], kept where the scene's name differs: scene.py) when it is the only
    written object with that name from its file and no other written object is called so; else its own name. Both
    through export_name. Unique: an object's own name comes first, so a name from a file never takes another
    object's; a clash left falls back to the object's own name, then to <name>_2, _3 ..."""
    def wanted(o: Any) -> Optional[str]:
        w = o.meta.get("name_in_file") if isinstance(getattr(o, "meta", None), dict) else None
        return w if isinstance(w, str) and w.strip() else None

    want = {o.name: wanted(o) for o in objs}
    count: Dict[str, int] = {}
    for w in want.values():
        if w:
            count[w] = count.get(w, 0) + 1
    own = {o.name for o in objs}
    picks = {n: w for n, w in want.items() if w and count[w] == 1 and (w == n or w not in own)}
    out: Dict[str, str] = {}
    taken: set = set()
    for o in sorted(objs, key=lambda x: x.name in picks):          # (own names first)
        cands = ([export_name(picks[o.name])] if o.name in picks else []) + [export_name(o.name)]
        name = next((c for c in cands if c not in taken), None)
        if name is None:
            i = 2
            while f"{cands[-1]}_{i}" in taken:
                i += 1
            name = f"{cands[-1]}_{i}"
        taken.add(name)
        out[o.name] = name
    return out


# --------------------------------------------------------------------------
# quaternions (w, x, y, z), vectorized
# --------------------------------------------------------------------------

def quat_normalize(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(-1, 4)
    n = np.linalg.norm(q, axis=1, keepdims=True)
    bad = ~np.isfinite(n[:, 0]) | (n[:, 0] < 1e-12)
    out = np.where(bad[:, None], np.array([1.0, 0, 0, 0]), q / np.where(bad[:, None], 1.0, n))
    return out


def quat_mul(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    aw, ax, ay, az = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bw, bx, by, bz = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=1)


def mat_to_quat(m) -> np.ndarray:
    """(N,3,3) or (3,3) rotation matrices -> (N,4) / (4,) unit quaternions (w,x,y,z), w >= 0.
    scene.matrix3_to_quat, except that a matrix with NaN/inf gives the identity (files must never
    carry NaN)."""
    m = np.asarray(m, dtype=np.float64)
    single = m.ndim == 2
    q = quat_normalize(matrix3_to_quat(m.reshape(-1, 3, 3)))
    q[q[:, 0] < 0] *= -1
    return q[0] if single else q


def quat_to_mats(q) -> np.ndarray:
    """(N,4) w,x,y,z -> (N,3,3)."""
    q = quat_normalize(q)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    m = np.empty((len(q), 3, 3))
    m[:, 0, 0] = 1 - 2 * (y * y + z * z); m[:, 0, 1] = 2 * (x * y - z * w); m[:, 0, 2] = 2 * (x * z + y * w)
    m[:, 1, 0] = 2 * (x * y + z * w); m[:, 1, 1] = 1 - 2 * (x * x + z * z); m[:, 1, 2] = 2 * (y * z - x * w)
    m[:, 2, 0] = 2 * (x * z - y * w); m[:, 2, 1] = 2 * (y * z + x * w); m[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def quat_continuous(q) -> np.ndarray:
    """Flip signs so consecutive quaternions stay in one hemisphere (clean slerp)."""
    q = np.array(q, dtype=np.float64).reshape(-1, 4)
    if len(q) < 2:
        return q
    d = np.einsum("ij,ij->i", q[1:], q[:-1])
    flips = np.concatenate([[False], d < 0])
    sign = np.where(np.cumsum(flips) % 2 == 1, -1.0, 1.0)
    return q * sign[:, None]


def slerp(q0, q1, t) -> np.ndarray:
    """Row-wise slerp between (N,4) arrays with (N,) weights."""
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    d = np.einsum("ij,ij->i", q0, q1)
    q1 = np.where((d < 0)[:, None], -q1, q1)
    d = np.abs(d)
    lin = d > 0.9995
    th = np.arccos(np.clip(d, -1.0, 1.0))
    s = np.sin(th)
    s = np.where(lin, 1.0, s)
    w0 = np.where(lin, 1 - t, np.sin((1 - t) * th) / s)
    w1 = np.where(lin, t, np.sin(t * th) / s)
    return quat_normalize(q0 * w0[:, None] + q1 * w1[:, None])


def rotation_part(lin: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Polar decomposition of a 3x3 linear map: (closest rotation, symmetric stretch).
    A map with NaN/inf in it counts as the identity (SVD would not converge)."""
    lin = np.asarray(lin, dtype=np.float64)
    if not np.isfinite(lin).all():
        return np.eye(3), np.eye(3)
    u, s, vt = np.linalg.svd(lin)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r, vt.T @ np.diag(s) @ vt


def rotation_parts(lins: np.ndarray) -> np.ndarray:
    """Vectorized closest rotations of (N,3,3) linear maps (SVD polar decomposition)."""
    lins = np.asarray(lins, dtype=np.float64).reshape(-1, 3, 3)
    if len(lins) == 0:
        return lins
    bad = ~np.isfinite(lins).all(axis=(1, 2))
    if bad.any():
        lins = lins.copy()
        lins[bad] = np.eye(3)
    u, _, vt = np.linalg.svd(lins)
    r = u @ vt
    neg = np.linalg.det(r) < 0
    if neg.any():
        u[neg, :, -1] *= -1
        r[neg] = u[neg] @ vt[neg]
    return r


# --------------------------------------------------------------------------
# spherical harmonics (3DGS real basis, degree 1..3)
# --------------------------------------------------------------------------

_C1 = 0.4886025119029199
_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
       -0.4570457994644658, 1.445305721320277, -0.5900435899266435)


def sh_basis(d: np.ndarray) -> np.ndarray:
    """(S,3) unit directions -> (S,15) basis values of bands 1..3 (graphdeco sh_utils.eval_sh order)."""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    xx, yy, zz = x * x, y * y, z * z
    return np.stack([
        -_C1 * y, _C1 * z, -_C1 * x,
        _C2[0] * x * y, _C2[1] * y * z, _C2[2] * (2 * zz - xx - yy), _C2[3] * x * z, _C2[4] * (xx - yy),
        _C3[0] * y * (3 * xx - yy), _C3[1] * x * y * z, _C3[2] * y * (4 * zz - xx - yy),
        _C3[3] * z * (2 * zz - 3 * xx - 3 * yy), _C3[4] * x * (4 * zz - xx - yy), _C3[5] * z * (xx - yy),
        _C3[6] * x * (xx - 3 * yy)], axis=1)


_SH_CACHE: Dict[bytes, List[np.ndarray]] = {}


def _sh_band_mats(r: np.ndarray) -> List[np.ndarray]:
    key = np.round(np.asarray(r, dtype=np.float64), 12).tobytes()
    if key in _SH_CACHE:
        return _SH_CACHE[key]
    rng = np.random.default_rng(12345)
    d = rng.normal(size=(96, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    b = sh_basis(d)
    b_rot = sh_basis(d @ r)          # rows: (R^T d)^T
    mats = []
    for lo, hi in ((0, 3), (3, 8), (8, 15)):
        # Y(R^T d) = M Y(d)  ->  B_rot = B M^T  ->  lstsq gives X = M^T, and sh' = M^T sh = X sh
        x, *_ = np.linalg.lstsq(b[:, lo:hi], b_rot[:, lo:hi], rcond=None)
        mats.append(x)
    if len(_SH_CACHE) > 64:
        _SH_CACHE.clear()
    _SH_CACHE[key] = mats
    return mats


def rotate_sh(sh_rest: Optional[np.ndarray], r: np.ndarray) -> Optional[np.ndarray]:
    """Re-express (N,K,3) SH coefficients (bands 1..3) after rotating the world by r (3x3)."""
    if sh_rest is None or sh_rest.size == 0:
        return sh_rest
    r = np.asarray(r, dtype=np.float64)
    if np.allclose(r, np.eye(3), atol=1e-12):
        return sh_rest
    sh = np.asarray(sh_rest, dtype=np.float64)
    out = sh.copy()
    k = sh.shape[1]
    for (lo, hi), x in zip(((0, 3), (3, 8), (8, 15)), _sh_band_mats(r)):
        if hi > k:
            break
        out[:, lo:hi, :] = np.einsum("ij,njc->nic", x, sh[:, lo:hi, :])
    return out.astype(np.float32)


def eval_sh(sh_rest: np.ndarray, d: np.ndarray) -> np.ndarray:
    """View-dependent part of the colour: (N,K,3) coefficients, (N,3) unit directions -> (N,3)."""
    k = sh_rest.shape[1]
    b = sh_basis(np.asarray(d, dtype=np.float64))[:, :k]
    return np.einsum("nk,nkc->nc", b, sh_rest)


# --------------------------------------------------------------------------
# frames for splats
# --------------------------------------------------------------------------

def rotate_splats(s: Splats, r: np.ndarray) -> Splats:
    """Apply a pure rotation r (3x3) to splats (positions, orientations, SH)."""
    r = np.asarray(r, dtype=np.float64)
    qr = mat_to_quat(r)
    pos = s.positions.astype(np.float64) @ r.T
    rot = quat_mul(np.broadcast_to(qr, (s.n_splats, 4)), s.rotations) if s.n_splats else s.rotations
    return Splats(positions=pos, scales=s.scales.copy(), rotations=quat_normalize(rot) if s.n_splats else rot,
                  colors=s.colors.copy(), opacities=s.opacities.copy(), sh_rest=rotate_sh(s.sh_rest, r))


def frame_matrix(frame: str, to_c3d: bool = True) -> np.ndarray:
    """3DGS frame option -> rotation into (or out of) c3d."""
    f = (frame or "opencv").lower()
    if f in ("zup", "z-up", "blender", "c3d", "asis", "as-is", "none"):
        return np.eye(3)
    if f in ("opencv", "cv", "colmap", "rdf"):
        return CV_TO_C3D if to_c3d else C3D_TO_CV
    if f in ("gltf", "rub", "yup", "y-up", "opengl"):
        return GLTF_TO_C3D if to_c3d else C3D_TO_GLTF
    raise ValueError(f)


# --------------------------------------------------------------------------
# baking world transforms
# --------------------------------------------------------------------------

def _is_identity(m: np.ndarray) -> bool:
    return bool(np.allclose(m, np.eye(4), atol=1e-12))


def transform_normals_safe(m4: np.ndarray, nrm: np.ndarray) -> np.ndarray:
    """scene.transform_normals (inverse transpose, unit length; a zero scale flattens the normals
    onto the flat side, NaN in the matrix counts as identity) for files: normals that come out zero
    (NaN in, or a direction a flattening removes) become +Z, never (0, 0, 0)."""
    out = transform_normals(m4, nrm).astype(np.float64)
    ln = np.linalg.norm(out, axis=1)
    out[~(ln > 1e-6)] = (0.0, 0.0, 1.0)
    return out.astype(np.float32)


def bake_mesh(mesh: Mesh, m: np.ndarray) -> Mesh:
    if _is_identity(m):
        return mesh
    lin = m[:3, :3]
    pos = (mesh.positions.astype(np.float64) @ lin.T + m[:3, 3])
    nrm = transform_normals_safe(m, mesh.normals) if mesh.normals is not None and len(mesh.normals) else mesh.normals
    faces = mesh.faces
    if np.linalg.det(lin) < 0 and len(faces):
        faces = faces[:, [0, 2, 1]]
    return Mesh(positions=pos, faces=faces, normals=nrm, colors=mesh.colors, uvs=mesh.uvs,
                face_materials=mesh.face_materials, smooth=mesh.smooth)


def bake_points(p: Points, m: np.ndarray) -> Points:
    if _is_identity(m):
        return p
    lin = m[:3, :3]
    pos = p.positions.astype(np.float64) @ lin.T + m[:3, 3]
    nrm = transform_normals_safe(m, p.normals) if p.normals is not None and len(p.normals) else p.normals
    k = abs(np.linalg.det(lin)) ** (1.0 / 3.0)
    radii = None if p.radii is None else p.radii * k
    return Points(positions=pos, colors=p.colors, normals=nrm, radii=radii, point_size=p.point_size * k)


def bake_splats(s: Splats, m: np.ndarray) -> Splats:
    if _is_identity(m):
        return s
    lin = m[:3, :3].astype(np.float64)
    pos = s.positions.astype(np.float64) @ lin.T + m[:3, 3]
    n = s.n_splats
    gram = lin.T @ lin
    sc = math.sqrt(max(np.trace(gram) / 3.0, 0.0))
    r_part, _ = rotation_part(lin)
    if sc > 0 and np.allclose(gram, np.eye(3) * sc * sc, rtol=1e-6, atol=1e-12) and np.linalg.det(lin) > 0:
        qr = mat_to_quat(lin / sc)
        rot = quat_mul(np.broadcast_to(qr, (n, 4)), s.rotations) if n else s.rotations
        scales = s.scales * sc
    elif n:
        # general linear map: new covariance L R S^2 R^T L^T, re-diagonalised
        rm = quat_to_mats(s.rotations)
        a = lin[None] @ rm * s.scales.astype(np.float64)[:, None, :]
        cov = a @ np.transpose(a, (0, 2, 1))
        w, v = np.linalg.eigh(cov)
        det = np.linalg.det(v)
        v[det < 0, :, 0] *= -1
        rot = mat_to_quat(v)
        scales = np.sqrt(np.maximum(w, 0.0))
    else:
        rot, scales = s.rotations, s.scales
    return Splats(positions=pos, scales=scales, rotations=quat_normalize(rot) if n else rot, colors=s.colors,
                  opacities=s.opacities, sh_rest=rotate_sh(s.sh_rest, r_part))


def bake_object(scene, obj):
    """World-space copy of an object's geometry (the original may be returned when already identity)."""
    m = scene.world_matrix(obj)
    if obj.kind == "mesh":
        return bake_mesh(obj.data, m)
    if obj.kind == "points":
        return bake_points(obj.data, m)
    if obj.kind == "splats":
        return bake_splats(obj.data, m)
    return obj.data


# --------------------------------------------------------------------------
# colours
# --------------------------------------------------------------------------

SAMPLE_MAX_SIDE = 4096         # textures baked into vertex colours are read at most this big (box-reduced)


def decode_image(blob: bytes, max_side: Optional[int] = None) -> Optional[np.ndarray]:
    """Image bytes -> (H,W,4) uint8 RGBA, or None when Pillow cannot read it.  With max_side, a bigger picture
    is box-reduced by a whole factor while it is read (a JPEG is decoded smaller to begin with), so only the
    decoded picture and the reduced copy are ever in memory (a 6000 px texture on one triangle cost 4 copies)."""
    try:
        from PIL import Image
        with Image.open(_io.BytesIO(blob)) as im:
            w, h = im.size
            k = -(-max(w, h) // int(max_side)) if max_side and max(w, h) > max_side else 1
            if k > 1 and im.format == "JPEG":
                im.draft("RGB", (max(1, w // k), max(1, h // k)))      # decoded at 1/2, 1/4 or 1/8 size
            im.load()
            if k > 1:
                k = -(-max(im.size) // int(max_side))
                img = im.reduce(k) if k > 1 else im
            else:
                img = im
            return np.asarray(img if img.mode == "RGBA" else img.convert("RGBA"))
    except Exception:
        return None


def sample_texture(rgba_u8: np.ndarray, uvs: np.ndarray, linear: bool = True) -> np.ndarray:
    """Bilinear, wrapped; uvs in Blender convention (origin bottom-left). Returns (N,4) float.
    Only the 4 uint8 texels around each sample are converted (and linearised), so memory follows the
    number of samples, not the texture size (one triangle with an 8K texture stays cheap)."""
    h, w = rgba_u8.shape[:2]
    uv = np.nan_to_num(np.asarray(uvs, dtype=np.float64)).reshape(-1, 2)
    x = (uv[:, 0] % 1.0) * w - 0.5
    y = ((1.0 - uv[:, 1]) % 1.0) * h - 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    x0m, x1m = x0 % w, (x0 + 1) % w
    y0m, y1m = y0 % h, (y0 + 1) % h

    def texel(yy: np.ndarray, xx: np.ndarray) -> np.ndarray:
        t = rgba_u8[yy, xx].astype(np.float32) / 255.0
        if linear:
            t[:, :3] = srgb_to_linear(t[:, :3])
        return t

    c = (texel(y0m, x0m) * (1 - fx) * (1 - fy) + texel(y0m, x1m) * fx * (1 - fy)
         + texel(y1m, x0m) * (1 - fx) * fy + texel(y1m, x1m) * fx * fy)
    return c.astype(np.float32)


DEFAULT_RGBA = (0.8, 0.8, 0.8, 1.0)   # what the renderer draws for a mesh/cloud with no colour at all


def uses_vertex_colors(scene, obj, mesh: Mesh) -> bool:
    """Does any face of the mesh show its vertex colours?  Not when every material slot its faces
    use ignores them (use_vertex_colors=False: a texture or colour replaces them).  A mesh with no
    materials, or a slot without a material, shows them."""
    if not obj.materials:
        return True
    n = len(obj.materials)
    fm = mesh.face_materials if mesh.face_materials is not None and len(mesh.face_materials) == mesh.n_faces \
        else np.zeros(mesh.n_faces, np.int64)
    slots = np.unique(np.clip(fm, 0, n - 1)) if mesh.n_faces else np.arange(n)
    for s in slots:
        mat = scene.materials.get(obj.materials[int(s)])
        if mat is None or bool(getattr(mat, "use_vertex_colors", True)):
            return True
    return False


def bake_colors(scene, obj, mesh: Mesh, textures: bool = True) -> Optional[np.ndarray]:
    """Per-vertex LINEAR RGBA = vertex colour x material colour x texture (what c3d renders).
    None when the object has neither vertex colours nor materials.  A missing material slot
    shows the vertex colours, else the renderer's grey (DEFAULT_RGBA)."""
    n = mesh.n_verts
    mats = [scene.materials.get(nm) for nm in (obj.materials or [])]
    if not any(mats):
        return None if mesh.colors is None else mesh.colors.astype(np.float32)
    vc = mesh.colors if mesh.colors is not None and len(mesh.colors) == n else None
    nf = mesh.n_faces
    fm = mesh.face_materials if mesh.face_materials is not None and len(mesh.face_materials) == nf \
        else np.zeros(nf, dtype=np.int32)
    fm = np.clip(fm, 0, len(mats) - 1)
    # per-material colour applied to the vertices of its faces (averaged where materials meet)
    acc = np.zeros((n, 4), dtype=np.float64)
    cnt = np.zeros(n, dtype=np.float64)
    tex_cache: Dict[str, Optional[np.ndarray]] = {}
    for mi, mat in enumerate(mats):
        sel = fm == mi
        if not sel.any():
            continue
        vid = np.unique(mesh.faces[sel].reshape(-1))
        if mat is None:
            col = np.tile(np.asarray(DEFAULT_RGBA, dtype=np.float64), (len(vid), 1))
            if vc is not None:
                col = vc[vid].astype(np.float64)
        else:
            col = np.broadcast_to(np.asarray(mat.color, dtype=np.float64), (len(vid), 4)).copy()
            if mat.use_vertex_colors and vc is not None:
                col *= vc[vid]
            if textures and mat.texture and mesh.uvs is not None and mat.texture in scene.images:
                if mat.texture not in tex_cache:
                    tex_cache[mat.texture] = decode_image(scene.images[mat.texture][0], SAMPLE_MAX_SIDE)
                img = tex_cache[mat.texture]
                if img is not None:
                    col *= sample_texture(img, mesh.uvs[vid])
        acc[vid] += col
        cnt[vid] += 1
    unused = cnt == 0
    if unused.any():
        acc[unused] = vc[unused] if vc is not None else np.asarray(DEFAULT_RGBA)
        cnt[unused] = 1
    return (acc / cnt[:, None]).astype(np.float32)


# --------------------------------------------------------------------------
# merging
# --------------------------------------------------------------------------

def merge_meshes(parts: Sequence[Tuple[Mesh, Optional[np.ndarray]]], keep_uvs: bool = False,
                 keep_normals: bool = False, fill=DEFAULT_RGBA, always_colors: bool = False) -> Mesh:
    """Concatenate meshes (already in world space). parts: (mesh, colors or None).  When some part
    has colours (or always_colors), parts without colours get ``fill`` (the renderer's grey)."""
    parts = [(m, c) for m, c in parts if m is not None and m.n_verts]
    if not parts:
        return Mesh(positions=np.zeros((0, 3)), faces=np.zeros((0, 3)))
    any_col = always_colors or any(c is not None for _, c in parts)
    fill = np.asarray(fill, dtype=np.float32).reshape(4)
    pos, faces, cols, uvs, nrms = [], [], [], [], []
    off = 0
    all_uv = keep_uvs and all(m.uvs is not None for m, _ in parts)
    all_n = keep_normals and all(m.normals is not None or m.n_faces for m, _ in parts)
    for m, c in parts:
        pos.append(m.positions)
        faces.append(m.faces.astype(np.int64) + off)
        off += m.n_verts
        if any_col:
            cols.append(to_linear_rgba(c, m.n_verts) if c is not None else np.tile(fill, (m.n_verts, 1)))
        if all_uv:
            uvs.append(m.uvs)
        if all_n:
            nrms.append(m.normals if m.normals is not None and len(m.normals) == m.n_verts else m.vertex_normals())
    return Mesh(positions=np.concatenate(pos), faces=np.concatenate(faces),
                colors=np.concatenate(cols) if any_col else None,
                uvs=np.concatenate(uvs) if all_uv else None,
                normals=np.concatenate(nrms) if all_n else None,
                smooth=all(m.smooth for m, _ in parts))


# --------------------------------------------------------------------------
# point clouds -> tiny triangles, splats -> points
# --------------------------------------------------------------------------

def _voxel_count(pos: np.ndarray, size: float, lo: np.ndarray) -> Tuple[int, np.ndarray]:
    keys = np.floor((pos - lo) / size).astype(np.int64)
    keys -= keys.min(axis=0)
    dims = keys.max(axis=0) + 1
    if float(np.prod(dims.astype(np.float64))) < 9e18:
        flat = (keys[:, 0] * dims[1] + keys[:, 1]) * dims[2] + keys[:, 2]
        _, first = np.unique(flat, return_index=True)
    else:
        _, first = np.unique(keys, axis=0, return_index=True)
    return len(first), first


def voxel_subsample(pos: np.ndarray, target: int) -> Tuple[np.ndarray, float]:
    """Indices of <= target points spread evenly in space (one per voxel), and the voxel size."""
    pos = np.asarray(pos, dtype=np.float64)
    n = len(pos)
    if n <= target:
        return np.arange(n), 0.0
    lo = pos.min(axis=0)
    ext = float(np.max(pos.max(axis=0) - lo))
    if not np.isfinite(ext) or ext <= 0:
        rng = np.random.default_rng(0)
        return np.sort(rng.choice(n, target, replace=False)), 0.0
    a, b = ext / (4.0 * max(target, 1) ** (1 / 3) * 64), ext   # a: too fine, b: one voxel
    best_idx, best_size = None, b
    for _ in range(24):
        mid = math.sqrt(a * b)
        cnt, first = _voxel_count(pos, mid, lo)
        if cnt > target:
            a = mid
        else:
            b = mid
            best_idx, best_size = first, mid
            if cnt >= 0.97 * target:
                break
    if best_idx is None:
        _, best_idx = _voxel_count(pos, b, lo)
    idx = np.sort(best_idx)
    if len(idx) > target:
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(idx, target, replace=False))
    return idx, best_size


# ---- thinning, spacing and the tiny-triangle builder live in thin.py (numpy only: the Blender
# extension copies that file, so both exports keep the same points); re-exported here ----

def points_to_tri_mesh(positions: np.ndarray, colors: Optional[np.ndarray] = None,
                       max_points: int = MIXXER_MAX_POINTS, edge: Optional[float] = None,
                       facing=FRONT, toward=None, point_size: float = 0.01,
                       seed: int = 0) -> Tuple[Mesh, Dict[str, Any]]:
    """World-space points -> one small equilateral triangle per point (Mixxer only loads faces).
    The one implementation behind 'export --target mixxer' and 'points-to-mesh', so both build
    identical meshes from the same cloud (thin.tri_cloud, which the Blender extension shares):

    * points with NaN/inf are dropped; more than ``max_points`` (21,845 = 65,535 vertices, uint16
      indices) are thinned to exactly ``max_points`` spread evenly in space (stratified_indices);
    * edge = 1.5 x the kept points' typical spacing (point_spacing); with no spacing (one point, or
      all on one spot) the extent / sqrt(n), else 2 x ``point_size``;
    * triangles face ``facing`` (default -Y, counter-clockwise seen from the front) or, with
      ``toward`` (a world point such as a camera), each faces that point;
    * colours (N,3|4) LINEAR are repeated per corner (alpha 1 when RGB); None stays None.

    Returns (Mesh with smooth=False, {'points_in', 'points', 'downsampled', 'edge'})."""
    verts, faces, cols, info = tri_cloud(positions, colors, max_points=max_points, edge=edge, facing=facing,
                                         toward=toward, point_size=point_size, seed=seed)
    if not len(faces):
        return Mesh(positions=np.zeros((0, 3)), faces=np.zeros((0, 3))), info
    return Mesh(positions=verts, faces=faces, colors=cols, smooth=False), info


def splats_to_points(s: Splats, alpha_from_opacity: bool = False) -> Points:
    """Splat centres as a coloured point cloud (colours become LINEAR, radius ~ 2 sigma)."""
    n = s.n_splats
    lin = srgb_to_linear(np.clip(s.colors, 0.0, 1.0)) if n else np.zeros((0, 3), np.float32)
    a = np.clip(s.opacities, 0, 1)[:, None] if alpha_from_opacity else np.ones((n, 1), np.float32)
    cols = np.concatenate([lin, a.astype(np.float32)], axis=1) if n else np.zeros((0, 4), np.float32)
    radii = None
    if n:
        sc = np.sort(np.abs(s.scales.astype(np.float64)), axis=1)
        radii = (sc[:, 1] + sc[:, 2])          # 2 x mean of the two largest sigmas
    ps = float(np.median(radii)) if n else 0.01
    return Points(positions=s.positions, colors=cols, radii=radii, point_size=ps if ps > 0 else 0.01)


def points_to_splats(p: Points) -> Splats:
    """Isotropic splats from points (sigma = radius / 2, opacity 1, colours to sRGB)."""
    from ..scene import linear_to_srgb
    n = p.n_points
    r = p.radii if p.radii is not None and len(p.radii) == n else np.full(n, p.point_size, np.float32)
    sig = np.maximum(np.asarray(r, dtype=np.float32) / 2.0, 1e-6)
    cols = linear_to_srgb(p.colors[:, :3]) if p.colors is not None else np.ones((n, 3), np.float32)
    rot = np.zeros((n, 4), np.float32)
    rot[:, 0] = 1
    return Splats(positions=p.positions, scales=np.repeat(sig[:, None], 3, axis=1), rotations=rot,
                  colors=np.clip(cols, 0, 1), opacities=np.ones(n, np.float32))


def fan_triangulate(counts: np.ndarray, items: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Polygons given as (counts, flat vertex list) -> (F,3) fan triangles and the polygon of each.
    ValueError (before anything big is allocated) when a count is negative or the counts do not add
    up to the list's length: a damaged file must not size the arrays."""
    counts = np.asarray(counts, dtype=np.int64).reshape(-1)
    items = np.asarray(items, dtype=np.int64).reshape(-1)
    if len(counts) == 0:
        return np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    if int(counts.min()) < 0 or int(counts.sum()) != len(items):
        raise ValueError(f"the polygon sizes ({int(counts.sum()):,} corners) do not match the corner list "
                         f"({len(items):,})")
    starts = np.cumsum(counts) - counts
    ntri = np.maximum(counts - 2, 0)
    total = int(ntri.sum())
    face_of = np.repeat(np.arange(len(counts)), ntri)
    k = np.arange(total) - np.repeat(np.cumsum(ntri) - ntri, ntri)
    s = starts[face_of]
    tris = np.stack([items[s], items[s + k + 1], items[s + k + 2]], axis=1)
    return tris, face_of


def clean_faces(faces: np.ndarray, n_verts: int) -> Tuple[np.ndarray, np.ndarray]:
    """Drop triangles with out-of-range or repeated indices. Returns (faces, kept mask)."""
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    ok = ((f >= 0) & (f < n_verts)).all(axis=1)
    ok &= (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    return f[ok], ok


GEOMETRY = ("mesh", "points", "splats")


def check_mesh_faces(obj) -> None:
    """C3DError naming the object when its faces use vertex numbers outside its vertices: a writer
    would write a broken file (uint16 wraps -1 to 65535) and numpy would wrap negative numbers."""
    m = obj.data if obj.kind == "mesh" else None
    if m is None or not m.n_faces:
        return
    if int(m.faces.min()) < 0 or int(m.faces.max()) >= m.n_verts:
        raise C3DError(f"'{obj.name}' has faces that use vertex numbers outside its {m.n_verts:,} vertices. "
                       f"Run: clean {obj.name}")


def gather(scene, objs) -> Dict[str, list]:
    """{'mesh': [(obj, baked Mesh)], 'points': [...], 'splats': [...], 'camera': [obj], 'light': [obj]}
    A mesh with broken faces raises C3DError (run 'clean') instead of being written broken."""
    out: Dict[str, list] = {"mesh": [], "points": [], "splats": [], "camera": [], "light": []}
    for o in objs:
        if o.kind in GEOMETRY:
            if o.data is None:
                continue
            check_mesh_faces(o)
            out[o.kind].append((o, bake_object(scene, o)))
        elif o.kind in ("camera", "light"):
            out[o.kind].append(o)
    return out


def merge_points(items: Sequence[Points]) -> Points:
    items = [p for p in items if p is not None and p.n_points]
    if not items:
        return Points(positions=np.zeros((0, 3)))
    if len(items) == 1:
        return items[0]
    any_col = any(p.colors is not None for p in items)
    all_n = all(p.normals is not None for p in items)
    # per-point radii when any cloud has them, or when the clouds' point sizes differ (one shared
    # point_size would resize all but one of them)
    any_r = any(p.radii is not None for p in items) or len({float(p.point_size) for p in items}) > 1
    grey = np.asarray(DEFAULT_RGBA, np.float32)          # an uncoloured cloud keeps the grey c3d draws it with
    return Points(positions=np.concatenate([p.positions for p in items]),
                  colors=np.concatenate([to_linear_rgba(p.colors, p.n_points) if p.colors is not None
                                         else np.tile(grey, (p.n_points, 1)) for p in items]) if any_col else None,
                  normals=np.concatenate([p.normals for p in items]) if all_n else None,
                  radii=np.concatenate([p.radii if p.radii is not None
                                        else np.full(p.n_points, p.point_size, np.float32)
                                        for p in items]) if any_r else None,
                  point_size=float(np.median([p.point_size for p in items])))


def merge_splats(items: Sequence[Splats]) -> Splats:
    items = [s for s in items if s is not None and s.n_splats]
    if not items:
        z = np.zeros((0, 3), np.float32)
        return Splats(positions=z, scales=z, rotations=np.zeros((0, 4)), colors=z, opacities=np.zeros(0))
    if len(items) == 1:
        return items[0]
    ks = {s.sh_rest.shape[1] if s.sh_rest is not None else 0 for s in items}
    sh = None
    if len(ks) == 1 and 0 not in ks:
        sh = np.concatenate([s.sh_rest for s in items])
    return Splats(positions=np.concatenate([s.positions for s in items]),
                  scales=np.concatenate([s.scales for s in items]),
                  rotations=np.concatenate([s.rotations for s in items]),
                  colors=np.concatenate([s.colors for s in items]),
                  opacities=np.concatenate([s.opacities for s in items]), sh_rest=sh)


def to_linear_rgba(c: Optional[np.ndarray], n: int) -> Optional[np.ndarray]:
    if c is None:
        return None
    c = np.asarray(c, dtype=np.float32).reshape(n, -1)
    if c.shape[1] == 3:
        c = np.concatenate([c, np.ones((n, 1), np.float32)], axis=1)
    return c[:, :4]


# --------------------------------------------------------------------------
# camera animation re-timing, non-finite geometry
# --------------------------------------------------------------------------

def _num_or_none(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        return None
    return v if math.isfinite(v) else None


def anim_first_frame(anim, scene_f0: int) -> int:
    """The frame number that anim frame 0 has in its own params (params['frame_start'], which
    cuts/hits/beat_frames count from); the scene's first frame when the params do not say."""
    v = _num_or_none((anim.params or {}).get("frame_start")) if isinstance(anim.params, dict) else None
    return int(round(v)) if v is not None and abs(v) < 1e9 else int(scene_f0)


def anim_cut_indices(anim, scene_f0: int) -> List[int]:
    """params['cuts'] as anim frame indices k (1 <= k < n_frames): frame k starts a new shot."""
    n = anim.n_frames
    pf0 = anim_first_frame(anim, scene_f0)
    out = set()
    for c in (anim.params or {}).get("cuts", []) or []:
        v = _num_or_none(c)
        if v is None:
            continue
        k = int(round(v)) - pf0
        if 1 <= k < n:
            out.add(k)
    return sorted(out)


def _remap_params(params: Dict[str, Any], to_new, f0: int, n: int, fps: float, cut_frames: List[int]) -> None:
    """Rewrite a camera move's frame params in place for frames f0 .. f0 + n - 1 at fps:
    to_new(old params frame) -> new scene frame for hits and beat_frames; cuts are given."""
    fe = f0 + n - 1
    params["frame_start"], params["frame_end"], params["frames"] = int(f0), int(fe), int(n)
    params["fps"] = int(round(fps)) if abs(fps - round(fps)) < 1e-9 else float(fps)
    params["seconds"] = round(n / fps, 4)
    params["cuts"] = sorted({int(c) for c in cut_frames if f0 < int(c) <= fe})
    if isinstance(params.get("hits"), list):
        hits = []
        for h in params["hits"]:
            try:
                fr, kind = h[0], h[1]
            except (TypeError, IndexError, KeyError):
                continue
            v = _num_or_none(fr)
            if v is None:
                continue
            nv = to_new(v)
            if f0 - 0.5 <= nv <= fe + 0.5:
                hits.append([round(nv, 3), kind])
        params["hits"] = hits
    if isinstance(params.get("beat_frames"), list):
        beats = [to_new(v) for v in (_num_or_none(b) for b in params["beat_frames"]) if v is not None]
        params["beat_frames"] = [round(b, 3) for b in beats if f0 - 0.5 <= b <= fe + 0.5]


def renumber_camera_params(anim, new_f0: int, fps: float) -> None:
    """In place, frames untouched: the move now starts at scene frame new_f0 (e.g. the scene's
    frame_start was changed), so every frame number in its params (frame_start, frame_end, cuts,
    hits, beat_frames) moves by the same amount and they stay scene frames."""
    n = anim.n_frames
    if not isinstance(anim.params, dict) or n == 0:
        return
    pf0 = anim_first_frame(anim, new_f0)
    d = int(new_f0) - pf0
    cuts = [pf0 + k + d for k in anim_cut_indices(anim, pf0)]
    fps_v = _num_or_none(fps)
    _remap_params(anim.params, lambda f: f + d, int(new_f0), n, fps_v if fps_v and fps_v > 0 else 24.0, cuts)


def retime_camera_anim(anim, src_fps: float, src_f0: int, dst_fps: float, dst_f0: int):
    """Move a CameraAnim (frame i = f0 + i) onto another fps / start frame, keeping absolute time
    (scene frame f is at time f / fps, as in our glTF files and Blender's importer).  Cuts in
    ``params['cuts']`` (scene frame numbers) move with it, and no frame blends two set-ups across a
    cut: the switch happens 0.25 frame before the cut frame, as the GLB writer keys it.  The params
    follow: fps, frame_start, frame_end, frames, seconds, cuts, hits and beat_frames."""
    from ..scene import CameraAnim
    n = anim.n_frames
    src_fps, dst_fps = float(src_fps or 24), float(dst_fps or 24)
    src_f0, dst_f0 = int(src_f0), int(dst_f0)
    if n == 0 or (src_fps == dst_fps and src_f0 == dst_f0):
        return anim
    params = dict(anim.params or {})
    cuts = anim_cut_indices(anim, src_f0)
    off = anim_first_frame(anim, src_f0) - src_f0          # params numbering - source scene numbering
    t_end = (src_f0 + n - 1) / src_fps
    f_last = max(int(math.ceil(t_end * dst_fps - 1e-6)), dst_f0)
    frames = np.arange(dst_f0, f_last + 1, dtype=np.float64)
    u = np.clip(frames / dst_fps * src_fps - src_f0, 0.0, n - 1)       # fractional source frame index
    if n == 1:
        i0, w = np.zeros(len(u), np.int64), np.zeros(len(u))
    else:
        i0 = np.clip(np.floor(u).astype(np.int64), 0, n - 2)
        w = u - i0
        for k in cuts:                                                  # hold, then switch: no blending
            sel = i0 == k - 1
            w[sel] = (u[sel] >= k - 0.25).astype(np.float64)
    i1 = np.minimum(i0 + 1, n - 1)
    pos = anim.positions.astype(np.float64)
    lens = anim.lens_mm.astype(np.float64)
    new_pos = pos[i0] * (1 - w)[:, None] + pos[i1] * w[:, None]
    new_lens = lens[i0] * (1 - w) + lens[i1] * w
    new_rot = slerp(anim.rotations[i0], anim.rotations[i1], w)
    r = dst_fps / src_fps
    new_cuts = [int(math.ceil((src_f0 + k - 0.25) * r - 1e-9)) for k in cuts]
    _remap_params(params, lambda f: (f - off) * r, dst_f0, len(frames), dst_fps, new_cuts)
    return CameraAnim(positions=new_pos, rotations=quat_continuous(new_rot), lens_mm=new_lens,
                      preset=anim.preset, params=params)


def shift_camera_anim(anim, src_f0: int, dst_f0: int, fps: float = 24.0):
    """Same fps, another first frame: frames keep their scene numbers (frame i was at src_f0 + i,
    becomes dst_f0 + i), so a scene that starts later drops the move's first frames and one that
    starts earlier holds its first pose until the move begins.  The params follow (frame_start,
    frame_end, frames, seconds, cuts, hits, beat_frames).  When the move ends before dst_f0 its
    last pose is kept as the only frame."""
    from ..scene import CameraAnim
    n = anim.n_frames
    src_f0, dst_f0 = int(src_f0), int(dst_f0)
    shift = dst_f0 - src_f0
    if n == 0 or shift == 0:
        return anim
    params = dict(anim.params or {})
    cuts = anim_cut_indices(anim, src_f0)
    off = anim_first_frame(anim, src_f0) - src_f0
    if shift > 0:
        drop = min(shift, n - 1)
        pos, rot, lens = anim.positions[drop:], anim.rotations[drop:], anim.lens_mm[drop:]
        first_src = src_f0 + drop                       # source scene frame of the new frame 0
    else:
        pad = -shift
        pos = np.concatenate([np.repeat(anim.positions[:1], pad, 0), anim.positions])
        rot = np.concatenate([np.repeat(anim.rotations[:1], pad, 0), anim.rotations])
        lens = np.concatenate([np.repeat(anim.lens_mm[:1], pad), anim.lens_mm])
        first_src = dst_f0
    d = dst_f0 - first_src                              # 0 unless the whole move was before dst_f0
    new_cuts = [src_f0 + k + d for k in cuts]
    fps_v = _num_or_none(fps)
    _remap_params(params, lambda f: f - off + d, dst_f0, len(pos), fps_v if fps_v and fps_v > 0 else 24.0,
                  new_cuts)
    return CameraAnim(positions=pos, rotations=rot, lens_mm=lens, preset=anim.preset, params=params)


def drop_nonfinite(obj) -> int:
    """Remove vertices/points/splats with NaN or inf positions from an object (in place); faces that
    used them go too.  Returns how many were removed."""
    d = obj.data
    if obj.kind not in GEOMETRY or d is None or not len(d.positions):
        return 0
    ok = np.isfinite(d.positions).all(axis=1)
    bad = int((~ok).sum())
    if not bad:
        return 0
    if obj.kind == "mesh":
        keep_face = ok[d.faces].all(axis=1) if d.n_faces else np.zeros(0, bool)
        remap = np.full(len(ok), -1, np.int64)
        remap[ok] = np.arange(int(ok.sum()))
        d.faces = remap[d.faces[keep_face]].astype(np.int32).reshape(-1, 3)
        if d.face_materials is not None and len(d.face_materials) == len(keep_face):
            d.face_materials = d.face_materials[keep_face]
        for key in ("positions", "normals", "colors", "uvs", "joints", "weights"):
            a = getattr(d, key)
            if a is not None and len(a) == len(ok):
                setattr(d, key, np.ascontiguousarray(a[ok]))
    else:
        for key in type(d).ARRAYS:
            a = getattr(d, key)
            if a is not None and len(a) == len(ok):
                setattr(d, key, np.ascontiguousarray(a[ok]))
    return bad

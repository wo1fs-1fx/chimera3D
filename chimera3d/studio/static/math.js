// Chimera3D Studio: vector and matrix helpers (column-major 4x4 as in WebGL, Float64Array).
// Conventions match chimera3d/scene.py: metres, Z up, the front faces -Y, Euler XYZ in degrees with
// R = Rz @ Ry @ Rx, and an object's matrix = T @ R @ S (scale along the object's own axes).

export const DEG = Math.PI / 180;

// ---- vec3 (plain arrays) ----
export const v3 = {
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  scale: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  len: (a) => Math.hypot(a[0], a[1], a[2]),
  norm: (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; },
  lerp: (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t],
  dist: (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]),
};

// ---- mat3 (row-major nested arrays [[r0],[r1],[r2]], as numpy) ----
export function eulerToMat3(rotDeg) {
  const [x, y, z] = rotDeg.map((a) => a * DEG);
  const cx = Math.cos(x), sx = Math.sin(x), cy = Math.cos(y), sy = Math.sin(y), cz = Math.cos(z), sz = Math.sin(z);
  // Rz @ Ry @ Rx
  return [
    [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
    [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
    [-sy, cy * sx, cy * cx],
  ];
}

export function mat3Mul(a, b) {
  const r = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
  return r;
}

const GIMBAL_EPS = 1e-12;

// Inverse of eulerToMat3 (degrees), the same formulas as scene.matrix3_to_euler.
export function mat3ToEuler(m) {
  const cy = Math.hypot(m[0][0], m[1][0]);
  const y = Math.atan2(-m[2][0], cy);
  let x, z;
  if (cy > GIMBAL_EPS) {
    z = Math.atan2(m[1][0], m[0][0]);
    const cz = Math.cos(z), sz = Math.sin(z);
    x = Math.atan2(sz * m[0][2] - cz * m[1][2], cz * m[1][1] - sz * m[0][1]);
  } else {
    x = Math.atan2(-m[1][2], m[1][1]);
    z = 0;
  }
  return [x / DEG, y / DEG, z / DEG];
}

// rotation by `deg` about a unit world axis (Rodrigues), row-major mat3
export function axisAngleMat3(axis, deg) {
  const [x, y, z] = v3.norm(axis);
  const a = deg * DEG, c = Math.cos(a), s = Math.sin(a), t = 1 - c;
  return [
    [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
    [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
    [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
  ];
}

// an object's Euler after turning it `deg` about a world axis (what `rotate <obj> <axis> <deg>` does)
export function turnEuler(rotDeg, axis, deg) {
  return mat3ToEuler(mat3Mul(axisAngleMat3(axis, deg), eulerToMat3(rotDeg)));
}

// quaternion (w, x, y, z) -> row-major mat3
export function quatToMat3(q) {
  let [w, x, y, z] = q;
  const n = Math.hypot(w, x, y, z) || 1;
  w /= n; x /= n; y /= n; z /= n;
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
  ];
}

// ---- mat4 (column-major Float64Array(16): element (row r, col c) at [c * 4 + r]) ----
export const m4 = {
  identity() { const m = new Float64Array(16); m[0] = m[5] = m[10] = m[15] = 1; return m; },

  mul(a, b) {
    const r = new Float64Array(16);
    for (let c = 0; c < 4; c++) {
      for (let row = 0; row < 4; row++) {
        r[c * 4 + row] = a[row] * b[c * 4] + a[4 + row] * b[c * 4 + 1] + a[8 + row] * b[c * 4 + 2] + a[12 + row] * b[c * 4 + 3];
      }
    }
    return r;
  },

  // T @ R @ S from location, Euler degrees and scale (scene.compose_matrix)
  fromTRS(loc, rotDeg, scl) {
    const R = eulerToMat3(rotDeg);
    const m = new Float64Array(16);
    for (let c = 0; c < 3; c++) for (let r = 0; r < 3; r++) m[c * 4 + r] = R[r][c] * scl[c];
    m[12] = loc[0]; m[13] = loc[1]; m[14] = loc[2]; m[15] = 1;
    return m;
  },

  fromMat3(R) {
    const m = m4.identity();
    for (let c = 0; c < 3; c++) for (let r = 0; r < 3; r++) m[c * 4 + r] = R[r][c];
    return m;
  },

  translation(t) { const m = m4.identity(); m[12] = t[0]; m[13] = t[1]; m[14] = t[2]; return m; },

  scaling(s) { const m = m4.identity(); m[0] = s[0]; m[5] = s[1]; m[10] = s[2]; return m; },

  invert(m) {
    const a = m, r = new Float64Array(16);
    const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3], a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
    const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11], a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];
    const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
    const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
    const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
    const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
    let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (!det || !Number.isFinite(det)) return null;
    det = 1 / det;
    r[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
    r[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
    r[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
    r[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
    r[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
    r[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
    r[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
    r[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
    r[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
    r[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
    r[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
    r[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
    r[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
    r[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
    r[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
    r[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
    return r;
  },

  perspective(fovyDeg, aspect, near, far) {
    const f = 1 / Math.tan((fovyDeg * DEG) / 2), m = new Float64Array(16);
    m[0] = f / aspect; m[5] = f; m[10] = (far + near) / (near - far); m[11] = -1;
    m[14] = (2 * far * near) / (near - far);
    return m;
  },

  ortho(l, r, b, t, n, f) {
    const m = new Float64Array(16);
    m[0] = 2 / (r - l); m[5] = 2 / (t - b); m[10] = -2 / (f - n);
    m[12] = -(r + l) / (r - l); m[13] = -(t + b) / (t - b); m[14] = -(f + n) / (f - n); m[15] = 1;
    return m;
  },

  lookAt(eye, target, up) {
    const zA = v3.norm(v3.sub(eye, target));
    let xA = v3.cross(up, zA);
    if (v3.len(xA) < 1e-9) xA = v3.cross([0, 1, 0], zA);
    xA = v3.norm(xA);
    const yA = v3.cross(zA, xA);
    const m = new Float64Array(16);
    m[0] = xA[0]; m[4] = xA[1]; m[8] = xA[2];
    m[1] = yA[0]; m[5] = yA[1]; m[9] = yA[2];
    m[2] = zA[0]; m[6] = zA[1]; m[10] = zA[2];
    m[12] = -v3.dot(xA, eye); m[13] = -v3.dot(yA, eye); m[14] = -v3.dot(zA, eye); m[15] = 1;
    return m;
  },

  point(m, p) {
    const x = p[0], y = p[1], z = p[2];
    const w = m[3] * x + m[7] * y + m[11] * z + m[15];
    return [(m[0] * x + m[4] * y + m[8] * z + m[12]) / w, (m[1] * x + m[5] * y + m[9] * z + m[13]) / w,
      (m[2] * x + m[6] * y + m[10] * z + m[14]) / w];
  },

  dir(m, d) {
    return [m[0] * d[0] + m[4] * d[1] + m[8] * d[2], m[1] * d[0] + m[5] * d[1] + m[9] * d[2],
      m[2] * d[0] + m[6] * d[1] + m[10] * d[2]];
  },

  // 3x3 inverse-transpose of the linear part, as a column-major Float32Array(9) for a normal uniform
  normal3(m) {
    const a = m[0], b = m[4], c = m[8], d = m[1], e = m[5], f = m[9], g = m[2], h = m[6], i = m[10];
    const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    const D = -(b * i - c * h), E = a * i - c * g, F = -(a * h - b * g);
    const G = b * f - c * e, H = -(a * f - c * d), I = a * e - b * d;
    let det = a * A + b * B + c * C;
    if (!det || !Number.isFinite(det)) det = 1;     // flattened: the cofactors still point across the flat side
    const s = 1 / det;
    // inverse = cofactor^T / det, so the inverse-transpose is the cofactor matrix / det; stored column by column
    return new Float32Array([A * s, D * s, G * s, B * s, E * s, H * s, C * s, F * s, I * s]);
  },

  f32(m) { return new Float32Array(m); },
};

// ---- rays and picking helpers ----

// a world-space ray through a point in normalized device coordinates (-1..1), from the inverse view-projection
export function rayFromNdc(invViewProj, nx, ny) {
  const a = m4.point(invViewProj, [nx, ny, -1]);
  const b = m4.point(invViewProj, [nx, ny, 1]);
  return { origin: a, dir: v3.norm(v3.sub(b, a)) };
}

export function rayPlane(ray, point, normal) {
  const d = v3.dot(ray.dir, normal);
  if (Math.abs(d) < 1e-9) return null;
  const t = v3.dot(v3.sub(point, ray.origin), normal) / d;
  return t >= 0 ? v3.add(ray.origin, v3.scale(ray.dir, t)) : null;
}

// the parameter s of the point on the line (origin + s * dir) closest to the ray: dragging along an axis
export function closestOnAxis(ray, origin, dir) {
  const w0 = v3.sub(origin, ray.origin);
  const a = v3.dot(dir, dir), b = v3.dot(dir, ray.dir), c = v3.dot(ray.dir, ray.dir);
  const d = v3.dot(dir, w0), e = v3.dot(ray.dir, w0);
  const den = a * c - b * b;
  if (Math.abs(den) < 1e-12) return null;          // the ray runs along the axis
  return (b * e - c * d) / den;
}

export function rayAabb(ray, lo, hi) {
  let t0 = -Infinity, t1 = Infinity;
  for (let i = 0; i < 3; i++) {
    if (Math.abs(ray.dir[i]) < 1e-12) {
      if (ray.origin[i] < lo[i] || ray.origin[i] > hi[i]) return null;
    } else {
      let a = (lo[i] - ray.origin[i]) / ray.dir[i], b = (hi[i] - ray.origin[i]) / ray.dir[i];
      if (a > b) [a, b] = [b, a];
      t0 = Math.max(t0, a); t1 = Math.min(t1, b);
      if (t0 > t1) return null;
    }
  }
  return t1 >= 0 ? Math.max(t0, 0) : null;
}

// round for display and for command lines: up to `digits` decimals, no "-0"
export function fmt(x, digits = 4) {
  const s = Number(x).toFixed(digits).replace(/\.?0+$/, "");
  return s === "-0" ? "0" : s;
}

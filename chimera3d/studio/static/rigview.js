// Chimera3D Studio: a rigged mesh's skeleton in the 3D view (the server's chimera3d/rig.py, read for drawing).
//
// The geometry blob of a rigged mesh carries its skin (joints u16x4, weights f32x4 per vertex), its skeleton
// (header.rig: nodes, parents, rest as translation + quaternion x,y,z,w + scale per node, the skin's joints, each
// joint's bind frame and the top frame, row-major) and its animations (channels: node, path 0 t/1 r/2 s, interpolation
// 0 LINEAR/1 STEP/2 CUBICSPLINE, first time, keys, first value; into clip_times and clip_values). This file poses it
// (rest pose or a clip at a time), skins it on the CPU (linear blend, as three.js and Chimera3D do), gives each
// vertex's weight for a bone and a heat colour for it, and finds where a ray meets the mesh (painting). Matrices here
// are column-major Float64Array(16), as the viewer's.

const PATH_SIZE = [3, 4, 3];
const LEAF_WORDS = ['leaf', '_end', '.end', 'end_', 'nub', 'tip'];

// the other side's name (chimera3d/rig.py mirror_name): hand_l / hand_r, Hand.L, LeftHand, L_hand
const SIDE_RULES = [
  [/^(.*[_.\-])([lL])$/, { l: 'r', L: 'R' }], [/^(.*[_.\-])([rR])$/, { r: 'l', R: 'L' }],
  [/^(.*[_.\-])([lL])([_.\-].*)$/, { l: 'r', L: 'R' }], [/^(.*[_.\-])([rR])([_.\-].*)$/, { r: 'l', R: 'L' }],
  [/^([lL])([_.\-].*)$/, { l: 'r', L: 'R' }], [/^([rR])([_.\-].*)$/, { r: 'l', R: 'L' }],
  [/^(.*?)(Left|LEFT|left)(.*)$/, { Left: 'Right', LEFT: 'RIGHT', left: 'right' }],
  [/^(.*?)(Right|RIGHT|right)(.*)$/, { Right: 'Left', RIGHT: 'LEFT', right: 'left' }],
];

export function mirrorName(name) {
  for (const [rx, swap] of SIDE_RULES) {
    const m = rx.exec(name);
    if (!m) continue;
    const g = m.slice(1);
    for (let i = 0; i < g.length; i++) {
      if (Object.prototype.hasOwnProperty.call(swap, g[i])) { g[i] = swap[g[i]]; return g.join(''); }
    }
  }
  return null;
}

export const isLeaf = (name) => LEAF_WORDS.some((w) => String(name).toLowerCase().includes(w));

// row-major list (Python) -> column-major Float64Array(16)
function colMajor(list, off = 0) {
  const m = new Float64Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) m[c * 4 + r] = Number(list[off + r * 4 + c]) || 0;
  return m;
}

export function mul4(o, a, b) {
  const a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], a4 = a[4], a5 = a[5], a6 = a[6], a7 = a[7];
  const a8 = a[8], a9 = a[9], a10 = a[10], a11 = a[11], a12 = a[12], a13 = a[13], a14 = a[14], a15 = a[15];
  for (let c = 0; c < 16; c += 4) {
    const b0 = b[c], b1 = b[c + 1], b2 = b[c + 2], b3 = b[c + 3];
    o[c] = a0 * b0 + a4 * b1 + a8 * b2 + a12 * b3;
    o[c + 1] = a1 * b0 + a5 * b1 + a9 * b2 + a13 * b3;
    o[c + 2] = a2 * b0 + a6 * b1 + a10 * b2 + a14 * b3;
    o[c + 3] = a3 * b0 + a7 * b1 + a11 * b2 + a15 * b3;
  }
  return o;
}

export function inv4(m) {
  const o = new Float64Array(16);
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3], a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11], a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!det || !Number.isFinite(det)) { o[0] = o[5] = o[10] = o[15] = 1; return o; }
  det = 1 / det;
  o[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  o[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  o[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  o[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  o[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  o[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  o[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  o[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  o[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  o[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  o[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  o[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  o[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  o[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  o[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  o[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return o;
}

// T @ R @ S from 10 floats at trs[o..o+9] (translation, quaternion x,y,z,w, scale)
function trsInto(out, trs, o) {
  let x = trs[o + 3], y = trs[o + 4], z = trs[o + 5], w = trs[o + 6];
  const l = Math.hypot(x, y, z, w) || 1;
  x /= l; y /= l; z /= l; w /= l;
  const sx = trs[o + 7], sy = trs[o + 8], sz = trs[o + 9];
  out[0] = (1 - 2 * (y * y + z * z)) * sx; out[1] = 2 * (x * y + z * w) * sx; out[2] = 2 * (x * z - y * w) * sx; out[3] = 0;
  out[4] = 2 * (x * y - z * w) * sy; out[5] = (1 - 2 * (x * x + z * z)) * sy; out[6] = 2 * (y * z + x * w) * sy; out[7] = 0;
  out[8] = 2 * (x * z + y * w) * sz; out[9] = 2 * (y * z - x * w) * sz; out[10] = (1 - 2 * (x * x + y * y)) * sz; out[11] = 0;
  out[12] = trs[o]; out[13] = trs[o + 1]; out[14] = trs[o + 2]; out[15] = 1;
  return out;
}

// the 4x4 turning by deg about axis through point (column-major)
export function rotationAbout(axis, deg, p) {
  let [x, y, z] = axis;
  const l = Math.hypot(x, y, z) || 1;
  x /= l; y /= l; z /= l;
  const t = (deg * Math.PI) / 180, c = Math.cos(t), s = Math.sin(t), k = 1 - c;
  const r = [[c + x * x * k, x * y * k - z * s, x * z * k + y * s], [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
    [z * x * k - y * s, z * y * k + x * s, c + z * z * k]];
  const m = new Float64Array(16);
  for (let row = 0; row < 3; row++) for (let col = 0; col < 3; col++) m[col * 4 + row] = r[row][col];
  for (let row = 0; row < 3; row++) m[12 + row] = p[row] - (r[row][0] * p[0] + r[row][1] * p[1] + r[row][2] * p[2]);
  m[15] = 1;
  return m;
}

function slerp(out, o, q0, i0, q1, i1, a) {
  let x0 = q0[i0], y0 = q0[i0 + 1], z0 = q0[i0 + 2], w0 = q0[i0 + 3];
  let x1 = q1[i1], y1 = q1[i1 + 1], z1 = q1[i1 + 2], w1 = q1[i1 + 3];
  let d = x0 * x1 + y0 * y1 + z0 * z1 + w0 * w1;
  if (d < 0) { x1 = -x1; y1 = -y1; z1 = -z1; w1 = -w1; d = -d; }
  let s0, s1;
  if (d > 0.9995) { s0 = 1 - a; s1 = a; } else {
    const th = Math.acos(Math.min(d, 1)), st = Math.sin(th);
    s0 = Math.sin((1 - a) * th) / st; s1 = Math.sin(a * th) / st;
  }
  const x = s0 * x0 + s1 * x1, y = s0 * y0 + s1 * y1, z = s0 * z0 + s1 * z1, w = s0 * w0 + s1 * w1;
  const l = Math.hypot(x, y, z, w) || 1;
  out[o] = x / l; out[o + 1] = y / l; out[o + 2] = z / l; out[o + 3] = w / l;
}

export class RigData {
  /** r: header.rig of the blob; A: its arrays (joints, weights, clip_times, clip_values); n: vertex count */
  constructor(r, A, n) {
    this.nodes = Array.isArray(r.nodes) ? r.nodes.map(String) : [];
    const K = this.nodes.length;
    this.parents = Int32Array.from(r.parents || []);
    this.rest = Float64Array.from(r.rest || []);
    this.joints = Int32Array.from(r.joints || []);
    const J = this.joints.length;
    if (!K || !J || this.parents.length !== K || this.rest.length !== K * 10 || (r.bind || []).length !== J * 16) {
      throw new Error('a skeleton whose parts do not fit together');
    }
    this.bind = [];
    for (let j = 0; j < J; j++) this.bind.push(colMajor(r.bind, j * 16));
    this.top = colMajor(r.top || [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    this.invBind = this.bind.map(inv4);
    this.jointOfNode = new Map();
    this.joints.forEach((nd, j) => this.jointOfNode.set(nd, j));
    this.names = Array.from(this.joints, (nd) => this.nodes[nd]);
    this.parentJoint = new Int32Array(J).fill(-1);
    for (let j = 0; j < J; j++) {
      let p = this.parents[this.joints[j]];
      while (p >= 0 && !this.jointOfNode.has(p)) p = this.parents[p];
      this.parentJoint[j] = p >= 0 ? this.jointOfNode.get(p) : -1;
    }
    this.childJoints = Array.from({ length: J }, () => []);
    for (let j = 0; j < J; j++) if (this.parentJoint[j] >= 0) this.childJoints[this.parentJoint[j]].push(j);
    const at = new Map(this.names.map((nm, j) => [nm, j]));
    this.mirror = this.names.map((nm, j) => { const m = mirrorName(nm); return m != null && at.has(m) ? at.get(m) : j; });
    this.leaf = this.names.map(isLeaf);
    this.clips = (Array.isArray(r.clips) ? r.clips : []).map((c) => ({ name: String(c.name), start: Number(c.start) || 0,
      end: Number(c.end) || 0, ch: Int32Array.from(c.channels || []) }));
    this.times = A.clip_times || new Float32Array(0);
    this.values = A.clip_values || new Float32Array(0);
    this.vj = A.joints;
    this.vw = A.weights;
    if (!this.vj || !this.vw || this.vj.length !== n * 4 || this.vw.length !== n * 4) throw new Error('weights that do not fit the mesh');
    this.n = n;
    this._m = new Float64Array(16);
  }

  get nJoints() { return this.joints.length; }

  /** joint j and every joint under it */
  subtree(j) {
    const out = [], stack = [j];
    while (stack.length) { const k = stack.pop(); out.push(k); stack.push(...this.childJoints[k]); }
    return out;
  }

  /** the rest pose, or a clip at time t (held before its first key and after its last) */
  poseTRS(ci = -1, t = 0) {
    const trs = Float64Array.from(this.rest);
    const c = ci >= 0 ? this.clips[ci] : null;
    if (!c) return trs;
    const ch = c.ch, T = this.times, V = this.values;
    for (let r = 0; r + 5 < ch.length; r += 6) {
      const node = ch[r], path = ch[r + 1], interp = ch[r + 2], t0 = ch[r + 3], nt = ch[r + 4], v0 = ch[r + 5];
      const size = PATH_SIZE[path], stride = interp === 2 ? size * 3 : size, inner = interp === 2 ? size : 0;
      const off = node * 10 + (path === 0 ? 0 : path === 1 ? 3 : 7);
      if (!nt) continue;
      let i = 0;
      if (t <= T[t0] || nt === 1) i = -1;
      else if (t >= T[t0 + nt - 1]) i = nt - 1;
      else { let lo = 0, hi = nt - 1; while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (T[t0 + mid] <= t) lo = mid; else hi = mid; } i = lo; }
      if (i < 0 || i >= nt - 1 || interp === 1) {
        const k = i < 0 ? 0 : i;
        for (let e = 0; e < size; e++) trs[off + e] = V[v0 + k * stride + inner + e];
        continue;
      }
      const ta = T[t0 + i], tb = T[t0 + i + 1], a = tb > ta ? (t - ta) / (tb - ta) : 0;
      const ia = v0 + i * stride + inner, ib = v0 + (i + 1) * stride + inner;
      if (interp === 2) {
        const dt = tb - ta, a2 = a * a, a3 = a2 * a;
        for (let e = 0; e < size; e++) {
          const p0 = V[ia + e], p1 = V[ib + e], m0 = V[ia + size + e] * dt, m1 = V[ib - size + e] * dt;
          trs[off + e] = (2 * a3 - 3 * a2 + 1) * p0 + (a3 - 2 * a2 + a) * m0 + (-2 * a3 + 3 * a2) * p1 + (a3 - a2) * m1;
        }
      } else if (path === 1) slerp(trs, off, V, ia, V, ib, a);
      else for (let e = 0; e < size; e++) trs[off + e] = V[ia + e] + a * (V[ib + e] - V[ia + e]);
    }
    return trs;
  }

  /** each node's frame in object space (K*16) */
  worlds(trs) {
    const K = this.nodes.length, out = new Float64Array(K * 16), m = this._m;
    const tmp = new Float64Array(16);
    for (let k = 0; k < K; k++) {
      trsInto(m, trs, k * 10);
      const p = this.parents[k];
      const parent = p >= 0 ? out.subarray(p * 16, p * 16 + 16) : this.top;
      mul4(tmp, parent, m);
      out.set(tmp, k * 16);
    }
    return out;
  }

  /** each joint's skin matrix (J*16): its frame now @ inverse(bind frame); bind: another set of bind frames */
  skinMats(worlds, bind = null) {
    const J = this.nJoints, out = new Float64Array(J * 16), tmp = new Float64Array(16);
    for (let j = 0; j < J; j++) {
      const n = this.joints[j];
      const inv = bind ? inv4(bind[j]) : this.invBind[j];
      mul4(tmp, worlds.subarray(n * 16, n * 16 + 16), inv);
      out.set(tmp, j * 16);
    }
    return out;
  }

  /** linear blend skinning into outP / outN (Float32Array N*3) */
  skin(pos, nrm, mats, outP, outN) {
    const vj = this.vj, vw = this.vw, n = this.n;
    for (let i = 0; i < n; i++) {
      let m0 = 0, m1 = 0, m2 = 0, m4 = 0, m5 = 0, m6 = 0, m8 = 0, m9 = 0, m10 = 0, m12 = 0, m13 = 0, m14 = 0;
      for (let k = 0; k < 4; k++) {
        const w = vw[4 * i + k];
        if (!(w > 0)) continue;
        const o = vj[4 * i + k] * 16;
        m0 += w * mats[o]; m1 += w * mats[o + 1]; m2 += w * mats[o + 2];
        m4 += w * mats[o + 4]; m5 += w * mats[o + 5]; m6 += w * mats[o + 6];
        m8 += w * mats[o + 8]; m9 += w * mats[o + 9]; m10 += w * mats[o + 10];
        m12 += w * mats[o + 12]; m13 += w * mats[o + 13]; m14 += w * mats[o + 14];
      }
      const x = pos[3 * i], y = pos[3 * i + 1], z = pos[3 * i + 2];
      outP[3 * i] = m0 * x + m4 * y + m8 * z + m12;
      outP[3 * i + 1] = m1 * x + m5 * y + m9 * z + m13;
      outP[3 * i + 2] = m2 * x + m6 * y + m10 * z + m14;
      if (nrm && outN) {
        const a = nrm[3 * i], b = nrm[3 * i + 1], c = nrm[3 * i + 2];
        const nx = m0 * a + m4 * b + m8 * c, ny = m1 * a + m5 * b + m9 * c, nz = m2 * a + m6 * b + m10 * c;
        const l = Math.hypot(nx, ny, nz) || 1;
        outN[3 * i] = nx / l; outN[3 * i + 1] = ny / l; outN[3 * i + 2] = nz / l;
      }
    }
  }

  /** where each joint is (J*3) for node frames, or (worlds null) in the bind pose (bind: other bind frames) */
  heads(worlds = null, bind = null) {
    const J = this.nJoints, out = new Float64Array(J * 3);
    for (let j = 0; j < J; j++) {
      if (worlds) { const o = this.joints[j] * 16; out[3 * j] = worlds[o + 12]; out[3 * j + 1] = worlds[o + 13]; out[3 * j + 2] = worlds[o + 14]; } else {
        const b = (bind || this.bind)[j];
        out[3 * j] = b[12]; out[3 * j + 1] = b[13]; out[3 * j + 2] = b[14];
      }
    }
    return out;
  }

  /** each vertex's weight for bone b (Float32Array N) */
  boneWeights(b) {
    const out = new Float32Array(this.n), vj = this.vj, vw = this.vw;
    for (let i = 0; i < this.n; i++) {
      let s = 0;
      for (let k = 0; k < 4; k++) if (vj[4 * i + k] === b) s += vw[4 * i + k];
      out[i] = s;
    }
    return out;
  }

  /** each vertex's strongest bone (Uint16Array N) */
  strongest() {
    const out = new Uint16Array(this.n), vj = this.vj, vw = this.vw;
    for (let i = 0; i < this.n; i++) {
      let best = 0, bw = -1;
      for (let k = 0; k < 4; k++) if (vw[4 * i + k] > bw) { bw = vw[4 * i + k]; best = vj[4 * i + k]; }
      out[i] = best;
    }
    return out;
  }
}

// weight 0..1 -> sRGB bytes: deep blue, blue, green, yellow, red (Blender's weight colours)
const HEAT = [[0.0, [16, 28, 110]], [0.25, [0, 150, 255]], [0.5, [40, 210, 70]], [0.75, [250, 215, 30]], [1.0, [235, 40, 30]]];

export function heatColors(w, out = null) {
  const n = w.length, c = out && out.length === n * 4 ? out : new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) {
    const x = Math.min(Math.max(w[i], 0), 1);
    let k = 1;
    while (k < HEAT.length - 1 && x > HEAT[k][0]) k++;
    const [xa, ca] = HEAT[k - 1], [xb, cb] = HEAT[k], a = (x - xa) / (xb - xa || 1);
    c[4 * i] = ca[0] + (cb[0] - ca[0]) * a;
    c[4 * i + 1] = ca[1] + (cb[1] - ca[1]) * a;
    c[4 * i + 2] = ca[2] + (cb[2] - ca[2]) * a;
    c[4 * i + 3] = 255;
  }
  return c;
}

/** where a ray (object space: origin o, direction d) first meets the triangles: {t, tri, u, v} or null */
export function raycast(o, d, pos, idx, count) {
  let best = Infinity, hit = null;
  const ox = o[0], oy = o[1], oz = o[2], dx = d[0], dy = d[1], dz = d[2];
  const n = Math.min(count == null ? idx.length : count, idx.length);
  for (let t = 0; t + 2 < n; t += 3) {
    const a = idx[t] * 3, b = idx[t + 1] * 3, c = idx[t + 2] * 3;
    const e1x = pos[b] - pos[a], e1y = pos[b + 1] - pos[a + 1], e1z = pos[b + 2] - pos[a + 2];
    const e2x = pos[c] - pos[a], e2y = pos[c + 1] - pos[a + 1], e2z = pos[c + 2] - pos[a + 2];
    const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x;
    const det = e1x * px + e1y * py + e1z * pz;
    if (Math.abs(det) < 1e-14) continue;
    const inv = 1 / det;
    const sx = ox - pos[a], sy = oy - pos[a + 1], sz = oz - pos[a + 2];
    const u = (sx * px + sy * py + sz * pz) * inv;
    if (u < 0 || u > 1) continue;
    const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
    const v = (dx * qx + dy * qy + dz * qz) * inv;
    if (v < 0 || u + v > 1) continue;
    const dist = (e2x * qx + e2y * qy + e2z * qz) * inv;
    if (dist > 1e-9 && dist < best) { best = dist; hit = { t: dist, tri: t / 3, u, v }; }
  }
  return hit;
}

/** the brush on one bone's weights (a preview of the server's chimera3d/rig.py paint: same falloff and modes) */
export function brushPreview(w, pos, center, radius, strength, mode, value = 1) {
  const r2 = radius * radius, n = w.length;
  let changed = 0;
  for (let i = 0; i < n; i++) {
    const dx = pos[3 * i] - center[0], dy = pos[3 * i + 1] - center[1], dz = pos[3 * i + 2] - center[2];
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > r2) continue;
    const t = 1 - Math.sqrt(d2) / radius, f = t * t * (3 - 2 * t) * strength;
    if (f <= 1e-6) continue;
    const old = w[i];
    if (mode === 'add') w[i] = old + f * (1 - old);
    else if (mode === 'subtract') w[i] = old - f * old;
    else if (mode === 'set') w[i] = old + f * (value - old);
    else continue;                                          // (smooth: the server's result shows)
    changed++;
  }
  return changed;
}

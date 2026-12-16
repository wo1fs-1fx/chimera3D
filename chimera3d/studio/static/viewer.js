// Chimera3D Studio: the 3D view (WebGL2, no libraries, no build step).
//
// It draws a Chimera3D scene the way Chimera3D's own renderer shows it (chimera3d/render: Lambert diffuse,
// normalized Blinn-Phong with Schlick Fresnel, the gradient-sky reflection with Karis' environment BRDF, toon
// bands, unlit and glass looks, Blender's AgX "Medium High Contrast" tone curve; points and unlit surfaces shown
// as they are; Gaussian splats composited in display space), and it reports what a person does to it: picks,
// drags of the gizmo, G/R/S key moves. The page (app.js) owns the document and turns those reports into
// Chimera3D command lines; this file never changes the scene itself.
//
// One frame, drawn only when something changed:
//  1. the scene pass, multisampled: opaque meshes, points, then glass and see-through surfaces back to front.
//     HDR mode (a float buffer) keeps scene-linear light with alpha 0, and display colours (points, unlit) with
//     alpha 1 so the tone pass skips the curve for them. Without float buffers each fragment tone maps itself.
//  2. the selection mask with the same multisampled depth: the selected objects' whole silhouettes and their
//     visible parts (the outline is solid where visible, faint where hidden).
//  3. resolve, then tone map into an 8-bit buffer that keeps the scene depth.
//  4. display-space layers tested against that depth: grid and axes, splats (sorted when the camera rests),
//     loading boxes, the cut plane, wireframe, light/camera/empty icons.
//  5. to the canvas with the orange outline, then the gizmo on top.

import { DEG, v3, fmt, axisAngleMat3, closestOnAxis, rayPlane, rayFromNdc, m4 as M4 } from './math.js';
import { RigData, heatColors, raycast, brushPreview, rotationAbout, mul4 } from './rigview.js';

// ---------------------------------------------------------------------------------------------------- constants

const GEO_KINDS = new Set(['mesh', 'points', 'splats']);
const VIEW_FOV = 54.4;              // degrees across the wider side of the view (a 35 mm lens on 36 mm)
const MAX_LIGHTS = 16;
const PICK_N = 31;                  // the pick buffer (device px), centred on the click
const GIZMO_PX = 82;                // gizmo arm length on screen (CSS px)
const SPLAT_SORT_MAX = 1500000;     // more splats than this are drawn in file order
const SPLAT_DIR_TOL = 1e-5;         // copies whose view-z directions differ less than this share one draw order
// draw orders one splat geometry keeps: as many as a sorting budget allows (each order is a pass over its splats and
// the 65536 buckets), at least 6: 109 for 20k splats, 6 for 1.5M. Copies turned more ways than that (a big ring of a
// big scan) use the closest order; the copies biggest on the screen get theirs first.
const MIN_SPLAT_ORDERS = 6;
const SPLAT_SORT_BUDGET = MIN_SPLAT_ORDERS * (SPLAT_SORT_MAX + 65536);
const KEEP_UNUSED_BYTES = 256 << 20; // geometry no object uses any more, kept for undo/redo
const MAX_DEVICE_PIXELS = 8.3e6;    // a bigger canvas renders at a lower pixel ratio
const PENDING_MS = 15000;           // how long a released drag keeps its preview while the server works
const XRAY_ALPHA = 0.35;
const AXIS_RGB = [[1.0, 0.2, 0.322], [0.545, 0.863, 0.0], [0.157, 0.565, 1.0]];   // Blender's x, y, z
const ACT_RGB = [1.0, 0.624, 0.263];   // #ff9f43, the active object
const SEL_RGB = [0.91, 0.467, 0.122];  // other selected objects
const ICON_RGB = [0.84, 0.86, 0.89];
const LOADING_RGB = [0.5, 0.8, 0.93];
const AXES = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const NAMED_VIEWS = { front: [0, 0], back: [180, 0], right: [90, 0], left: [-90, 0], top: [0, 90], bottom: [0, -90],
  'three-quarter': [45, 25] };
const PRESET_MODE = { toon: 1, cel: 1, unlit: 2, shadeless: 2, flat: 2, glass: 3 };
const IDENT32 = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
const IS_MAC = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent || '');

// AgX "Medium High Contrast" (chimera3d/render/shading.py tonemap), matrices as columns (GLSL mat3 order),
// computed from shading.py's own matrices: look space in, image formation in, display out.
const AGX_LOOK_IN = [[0.544814765, 0.14041695, 0.0888104215], [0.373787403, 0.754137576, 0.178871751],
  [0.0813978538, 0.105445497, 0.732317805]];
const AGX_M_IN = [[1.14233172, -0.0643712357, -0.000875863945], [-0.159790665, 1.04621065, 0.00658288132],
  [0.0174588412, 0.0181605536, 0.994292974]];
const AGX_M_OUT = [[1.71244943, -0.192157894, -0.162326142], [-0.579921722, 1.23920691, -0.260487348],
  [-0.132527411, -0.0470488854, 1.4228121]];
const AGX = { log2Min: -12.47393, log2Mid: -2.473931188332412, range: 16.5, contrast: 1.2,
  xp: 0.6060606060606061, yp: 0.4894370895738783, sHi: 0.7151982862790444, sLo: 0.5656756066543747 };

// ---------------------------------------------------------------------------------------------- colour helpers

const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const num = (x, d) => (typeof x === 'number' && Number.isFinite(x) ? x : d);
export function srgbToLinear1(c) { return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }
export function linearToSrgb1(c) { c = Math.max(c, 0); return c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055; }
const mulCols = (cols, v) => [0, 1, 2].map((i) => cols[0][i] * v[0] + cols[1][i] * v[1] + cols[2][i] * v[2]);

function agxCurve1(x) {
  x = clamp(x, 0, 1);
  const t = 2.4 * (x - AGX.xp), hi = t >= 0;
  const z = Math.abs(t) / (hi ? AGX.sHi : AGX.sLo);
  const h = z / Math.pow(1 + Math.pow(z, 1.5), 1 / 1.5);
  return Math.pow(clamp(hi ? AGX.yp + AGX.sHi * h : AGX.yp - AGX.sLo * h, 0, 1), 2.4);
}

// scene-linear Rec.709 -> display sRGB 0..1, as Chimera3D's tonemap() (Blender AgX, Medium High Contrast)
export function agx(lin) {
  const minV = Math.pow(2, AGX.log2Min);
  let u = mulCols(AGX_LOOK_IN, lin.map((c) => (Number.isFinite(c) ? Math.max(c, 0) : 0))).map((c) => Math.max(c, minV));
  u = u.map((c) => Math.pow(2, (Math.log2(c) - AGX.log2Mid) * AGX.contrast + AGX.log2Mid));
  const w = mulCols(AGX_M_IN, u);
  const y = w.map((c) => agxCurve1((Math.log2(Math.max(c, 1e-10)) - AGX.log2Min) / AGX.range));
  return mulCols(AGX_M_OUT, y).map((c) => linearToSrgb1(clamp(c, 0, 1)));
}

const glslMat3 = (name, cols) => `const mat3 ${name} = mat3(${cols.flat().map((x) => x.toPrecision(9)).join(', ')});\n`;

// ------------------------------------------------------------------------- in-place 4x4 helpers (Float64Array)
// column-major as WebGL: element (row r, column c) at [c * 4 + r]

function mIdent(o) { o.fill(0); o[0] = o[5] = o[10] = o[15] = 1; return o; }

function mMul(o, a, b) {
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

function mInvert(o, m) {
  const r = M4.invert(m);           // (math.js; not in the per-object path)
  if (!r) return false;
  o.set(r);
  return true;
}

function mLookAt(o, eye, target, up) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let l = Math.hypot(zx, zy, zz) || 1; zx /= l; zy /= l; zz /= l;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  l = Math.hypot(xx, xy, xz);
  if (l < 1e-12) { xx = zz; xy = 0; xz = -zx; l = Math.hypot(xx, xy, xz) || 1; }
  xx /= l; xy /= l; xz /= l;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  o[0] = xx; o[4] = xy; o[8] = xz; o[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  o[1] = yx; o[5] = yy; o[9] = yz; o[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  o[2] = zx; o[6] = zy; o[10] = zz; o[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  o[3] = 0; o[7] = 0; o[11] = 0; o[15] = 1;
  return o;
}

function mPersp(o, fovy, aspect, n, f) {
  const t = 1 / Math.tan(fovy / 2);
  o.fill(0);
  o[0] = t / aspect; o[5] = t; o[10] = (f + n) / (n - f); o[11] = -1; o[14] = (2 * f * n) / (n - f);
  return o;
}

function mOrtho(o, l, r, b, t, n, f) {
  o.fill(0);
  o[0] = 2 / (r - l); o[5] = 2 / (t - b); o[10] = -2 / (f - n);
  o[12] = -(r + l) / (r - l); o[13] = -(t + b) / (t - b); o[14] = -(f + n) / (f - n); o[15] = 1;
  return o;
}

// world_matrix from the summary (row-major nested 4x4) -> column-major; false when it is not a finite 4x4
function mFromRows(o, rows) {
  if (!Array.isArray(rows) || rows.length !== 4) return false;
  for (let r = 0; r < 4; r++) {
    const row = rows[r];
    if (!Array.isArray(row) || row.length !== 4) return false;
    for (let c = 0; c < 4; c++) {
      const x = row[c];
      if (typeof x !== 'number' || !Number.isFinite(x)) return false;
      o[c * 4 + r] = x;
    }
  }
  return true;
}

// T(p) @ L @ T(-p) for a row-major 3x3 L
function mAbout(o, p, L) {
  mIdent(o);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[c * 4 + r] = L[r][c];
  for (let r = 0; r < 3; r++) o[12 + r] = p[r] - (L[r][0] * p[0] + L[r][1] * p[1] + L[r][2] * p[2]);
  return o;
}

// inverse-transpose of the 3x3 part as a column-major 9-array; returns the determinant
function mNormal3(o, m) {
  const a = m[0], b = m[4], c = m[8], d = m[1], e = m[5], f = m[9], g = m[2], h = m[6], i = m[10];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const D = -(b * i - c * h), E = a * i - c * g, F = -(a * h - b * g);
  const G = b * f - c * e, H = -(a * f - c * d), I = a * e - b * d;
  const det = a * A + b * B + c * C;
  const s = det && Number.isFinite(det) ? 1 / det : 1;   // flattened objects keep the cofactor directions
  o[0] = A * s; o[1] = D * s; o[2] = G * s; o[3] = B * s; o[4] = E * s; o[5] = H * s; o[6] = C * s; o[7] = F * s; o[8] = I * s;
  return det;
}

const xformPoint = (m, p) => [m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
  m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13], m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]];

// Where `rotate <obj> <axis> <deg>` turns one object (transform.py default_pivot): its origin (the world matrix's
// translation) when that lies on its world box, within 1% of the longest side (1 mm at least), and is further than
// that from the box centre (an imported prop's grip or base, as in Blender), else the box centre. bounds: [lo, hi];
// world: column-major 4x4.
export function turnPivot(bounds, world) {
  const lo = bounds[0], hi = bounds[1];
  const c = [0, 1, 2].map((i) => (lo[i] + hi[i]) / 2);
  const o = [world[12], world[13], world[14]];
  const tol = Math.max(0.001, 0.01 * Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]));
  if (!o.every(Number.isFinite)) return c;
  const on = [0, 1, 2].every((i) => o[i] >= lo[i] - tol && o[i] <= hi[i] + tol);
  return on && Math.hypot(o[0] - c[0], o[1] - c[1], o[2] - c[2]) > tol ? o : c;
}

// --------------------------------------------------------------------------------------------- the C3DG blob

// bytes 0-3 "C3DG", 4-7 uint32 LE header length n, 8..8+n JSON header, then 4-aligned buffers (geometry.py)
export function parseGeometry(buffer) {
  let buf = buffer;
  if (ArrayBuffer.isView(buf)) buf = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  if (!(buf instanceof ArrayBuffer)) throw new Error('the geometry is not binary data');
  if (buf.byteLength < 8) throw new Error('the geometry blob is too short');
  const tag = new Uint8Array(buf, 0, 4);
  if (tag[0] !== 0x43 || tag[1] !== 0x33 || tag[2] !== 0x44 || tag[3] !== 0x47) throw new Error('not a C3DG geometry blob');
  const n = new DataView(buf).getUint32(4, true);
  if (8 + n > buf.byteLength) throw new Error('the geometry header runs past the end');
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n)));
  if (!header || typeof header !== 'object') throw new Error('the geometry header is not an object');
  const base = 8 + n, arrays = {}, sizes = {};
  for (const [name, d] of Object.entries(header.buffers || {})) {
    const T = d.type === 'f32' ? Float32Array : d.type === 'u32' ? Uint32Array : d.type === 'u16' ? Uint16Array
      : d.type === 'u8' ? Uint8Array : null;
    const size = d.size | 0, count = d.count | 0, start = base + (d.offset | 0);
    if (!T || size <= 0 || count < 0) continue;
    const len = size * count, bytes = len * T.BYTES_PER_ELEMENT;
    if (start < base || start + bytes > buf.byteLength) throw new Error(`geometry buffer '${name}' runs past the end`);
    arrays[name] = start % T.BYTES_PER_ELEMENT === 0 ? new T(buf, start, len) : new T(buf.slice(start, start + bytes));
    sizes[name] = size;
  }
  return { header, arrays, sizes, bytes: buf.byteLength };
}

// float bits of a number, for the splat data texture
const F32 = new Float32Array(1), U32 = new Uint32Array(F32.buffer);

// ------------------------------------------------------------------------------------------------------ shaders

const GLSL_HEAD = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;
#define PI 3.141592653589793
#define MAX_LIGHTS ${MAX_LIGHTS}
`;

const GLSL_COLOR = `
vec3 srgbToLinear(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c)); }
vec3 linearToSrgb(vec3 c) {
  c = max(c, vec3(0.0));
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}
${glslMat3('AGX_LOOK_IN', AGX_LOOK_IN)}${glslMat3('AGX_M_IN', AGX_M_IN)}${glslMat3('AGX_M_OUT', AGX_M_OUT)}
// Blender AgX with the Medium High Contrast look: scene-linear -> display sRGB (Chimera3D's tonemap())
vec3 agxCurve(vec3 x) {
  x = clamp(x, 0.0, 1.0);
  vec3 t = 2.4 * (x - ${AGX.xp});
  vec3 hi = step(vec3(0.0), t);
  vec3 z = abs(t) / mix(vec3(${AGX.sLo}), vec3(${AGX.sHi}), hi);
  vec3 h = z / pow(1.0 + pow(z, vec3(1.5)), vec3(1.0 / 1.5));
  vec3 y = mix(${AGX.yp} - ${AGX.sLo} * h, ${AGX.yp} + ${AGX.sHi} * h, hi);
  return pow(clamp(y, 0.0, 1.0), vec3(2.4));
}
vec3 agx(vec3 lin) {
  vec3 u = max(AGX_LOOK_IN * max(lin, vec3(0.0)), vec3(exp2(${AGX.log2Min})));
  u = exp2((log2(u) - (${AGX.log2Mid})) * ${AGX.contrast} + (${AGX.log2Mid}));
  vec3 w = AGX_M_IN * u;
  vec3 x = (log2(max(w, vec3(1e-10))) - (${AGX.log2Min})) / ${AGX.range};
  return linearToSrgb(clamp(AGX_M_OUT * agxCurve(x), 0.0, 1.0));
}
// what a fragment writes: HDR keeps light (alpha 0 = tone map it, 1 = shown as it is); LDR tone maps here
#ifdef HDR
vec4 sceneOut(vec3 lin) { return vec4(lin, 0.0); }
vec4 sceneOutA(vec3 lin, float a) { return vec4(lin * a, a); }
vec4 displayOut(vec3 dl) { return vec4(dl, 1.0); }
vec4 displayOutA(vec3 dl, float a) { return vec4(dl * a, a); }
vec4 glassMul(vec3 tr) { return vec4(tr, 1.0); }
vec4 glassAdd(vec3 add, vec3 tr) { return vec4(add, 0.0); }
#else
vec4 sceneOut(vec3 lin) { return vec4(agx(lin), 1.0); }
vec4 sceneOutA(vec3 lin, float a) { return vec4(agx(lin) * a, a); }
vec4 displayOut(vec3 dl) { return vec4(linearToSrgb(dl), 1.0); }
vec4 displayOutA(vec3 dl, float a) { return vec4(linearToSrgb(dl) * a, a); }
vec4 glassMul(vec3 tr) { return vec4(pow(tr, vec3(1.0 / 2.2)), 1.0); }
vec4 glassAdd(vec3 add, vec3 tr) { vec3 b = 0.18 * tr; return vec4(max(agx(add + b) - agx(b), vec3(0.0)), 1.0); }
#endif
`;

const MESH_VS = `
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_nrm;
layout(location = 2) in vec4 a_col;
layout(location = 3) in vec2 a_uv;
uniform mat4 u_mv;
uniform mat3 u_nmv;
uniform mat4 u_proj;
uniform mat4 u_post;
out vec3 v_pos;
out vec3 v_nrm;
out vec4 v_col;
out vec2 v_uv;
invariant gl_Position;
void main() {
  vec4 p = u_mv * vec4(a_pos, 1.0);
  v_pos = p.xyz;
  v_nrm = u_nmv * a_nrm;
  v_col = vec4(srgbToLinear(a_col.rgb), a_col.a);
  v_uv = a_uv;
  gl_Position = u_post * (u_proj * p);
}`;

// Chimera3D's shade_surface / shade_glass (render/shading.py), in view space: u_upView is the world's +Z.
const MESH_FS = `
in vec3 v_pos;
in vec3 v_nrm;
in vec4 v_col;
in vec2 v_uv;
uniform bool u_ortho;
uniform vec4 u_base;
uniform float u_metal;
uniform float u_rough;
uniform vec3 u_emis;
uniform int u_mode;          // 0 standard, 1 toon, 2 unlit, 3 glass
uniform bool u_useVC;
uniform bool u_hasTex;
uniform sampler2D u_tex;
uniform bool u_flat;
uniform int u_pass;          // 0 opaque, 1 see-through (premultiplied), 2 glass transmittance, 3 glass light
uniform float u_alphaMul;
uniform vec3 u_upView;
uniform int u_nLights;
uniform vec4 u_lPos[MAX_LIGHTS];   // view-space position, w = kind (0 sun, 1 point, 2 spot, 3 area)
uniform vec4 u_lDir[MAX_LIGHTS];   // sun: toward the light; spot/area: emission axis; w = cos(half angle)
uniform vec4 u_lCol[MAX_LIGHTS];   // colour x power, w = radius
uniform float u_lSpread[MAX_LIGHTS];
uniform vec3 u_ambSky;
uniform vec3 u_ambGround;
uniform vec3 u_envZenith;
uniform vec3 u_envHorizon;
uniform vec3 u_envGround;
uniform vec4 u_cutPlane;     // view space
uniform float u_cutSide;     // 0 none, +1 keep the + side, -1 keep the - side
uniform float u_cutBoth;
out vec4 o_col;
const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);

vec3 envSharp(float z) {
  z = clamp(z, -1.0, 1.0);
  if (z >= 0.0) return u_envHorizon + (u_envZenith - u_envHorizon) * sqrt(z);
  float t = clamp(-z * 3.0, 0.0, 1.0);
  t = t * t * (3.0 - 2.0 * t);
  return u_envHorizon + (u_envGround - u_envHorizon) * t;
}
vec3 skyEnv(float z, float r) {
  r = clamp(r, 0.0, 1.0);
  float w = 0.04 + 0.8 * r * r;
  vec3 env = 0.5 * envSharp(z) + 0.25 * envSharp(z - w) + 0.25 * envSharp(z + w);
  vec3 avg = 0.35 * u_envZenith + 0.4 * u_envHorizon + 0.25 * u_envGround;
  float k = 0.6 * pow(r, 1.5);
  return env * (1.0 - k) + avg * k;
}
vec3 envBrdf(vec3 F0, float r, float nv) {
  float r0 = 1.0 - r, r1 = 0.0425 - 0.0275 * r, r2 = 1.04 - 0.572 * r, r3 = -0.04 + 0.022 * r;
  float a004 = min(r0 * r0, exp2(-9.28 * nv)) * r0 + r1;
  return F0 * (-1.04 * a004 + r2) + (1.04 * a004 + r3);
}
void incidence(int i, vec3 P, out vec3 L, out float E) {
  int kind = int(u_lPos[i].w + 0.5);
  if (kind == 0) { L = u_lDir[i].xyz; E = 1.0; return; }
  vec3 v = u_lPos[i].xyz - P;
  float d2 = dot(v, v);
  L = v * inversesqrt(max(d2, 1e-18));
  float r = u_lCol[i].w;
  float d2e = max(d2, max(r * r, 1e-6));
  if (kind == 3) { E = max(-dot(L, u_lDir[i].xyz), 0.0) / (PI * d2e); return; }
  E = 1.0 / (4.0 * PI * d2e);
  if (kind == 2) {
    float x = clamp((-dot(L, u_lDir[i].xyz) - u_lDir[i].w) * u_lSpread[i], 0.0, 1.0);
    E *= x * x * (3.0 - 2.0 * x);
  }
}
vec3 halfway(vec3 L, vec3 V, vec3 N) { vec3 h = L + V; float l = dot(h, h); return l > 1e-12 ? h * inversesqrt(l) : N; }
vec3 shadeSurface(vec3 P, vec3 N, vec3 V, vec3 alb, float metal, float rough, vec3 emis, bool toon) {
  float nv = clamp(dot(N, V), 1e-4, 1.0);
  vec3 diff = alb * (1.0 - metal);
  vec3 F0 = 0.04 * (1.0 - metal) + alb * metal;
  float a = clamp(rough, 0.03, 1.0); a *= a;
  float nexp = clamp(2.0 / (a * a) - 2.0, 1.0, 4096.0);
  float norm = (nexp + 8.0) / (8.0 * PI);
  vec3 outc = vec3(0.0), litSum = vec3(0.0), refc = vec3(0.0);
  for (int i = 0; i < MAX_LIGHTS; i++) {
    if (i >= u_nLights) break;
    vec3 L; float E;
    incidence(i, P, L, E);
    float w = max(dot(N, L), 0.0);
    vec3 H = halfway(L, V, N);
    float nh = clamp(dot(N, H), 0.0, 1.0), vh = clamp(dot(V, H), 0.0, 1.0);
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - vh, 5.0);
    float specD = norm * pow(nh, nexp);
    vec3 Ec = E * u_lCol[i].rgb;
    float wd = w;
    if (toon) { specD = specD > norm * 0.5 ? 0.6 : 0.0; litSum += Ec * w; refc = max(refc, Ec); wd = 0.0; }
    outc += (diff * (wd / PI) + F * (specD * w)) * Ec;
  }
  if (toon) {
    float level = dot(litSum, LUMA) / max(dot(refc, LUMA), 1e-12);
    outc += diff / PI * refc * (level > 0.5 ? 1.0 : (level > 0.12 ? 0.5 : 0.15));
  }
  outc += diff * mix(u_ambGround, u_ambSky, 0.5 + 0.5 * dot(N, u_upView));
  vec3 R = 2.0 * nv * N - V;
  vec3 env = skyEnv(dot(R, u_upView), rough) * envBrdf(F0, rough, nv);
  return outc + (toon ? env * 0.3 : env) + emis;
}
void shadeGlass(vec3 P, vec3 N, vec3 V, vec3 alb, float rough, vec3 emis, out vec3 add, out vec3 trans) {
  float nv = clamp(dot(N, V), 1e-4, 1.0);
  float F = 0.04 + 0.96 * pow(1.0 - nv, 5.0);
  vec3 R = 2.0 * nv * N - V;
  add = skyEnv(dot(R, u_upView), rough * 0.5) * F;
  float a = clamp(rough, 0.03, 1.0); a *= a;
  float nexp = clamp(2.0 / (a * a) - 2.0, 1.0, 4096.0);
  float norm = (nexp + 8.0) / (8.0 * PI);
  vec3 frost = vec3(0.0);
  for (int i = 0; i < MAX_LIGHTS; i++) {
    if (i >= u_nLights) break;
    vec3 L; float E;
    incidence(i, P, L, E);
    float nl = max(dot(N, L), 0.0);
    float nh = clamp(dot(N, halfway(L, V, N)), 0.0, 1.0);
    vec3 Ec = E * u_lCol[i].rgb;
    add += (F * norm * pow(nh, nexp) * nl) * Ec;
    frost += (nl / PI) * Ec;
  }
  frost += mix(u_ambGround, u_ambSky, 0.5 + 0.5 * dot(N, u_upView));
  add += frost * alb * (0.015 + 0.5 * rough) + emis;
  vec3 body = (0.9 - 0.45 * rough) * (0.08 + 0.92 * clamp(alb, 0.0, 1.0));
  trans = clamp((1.0 - F) * body, 0.0, 1.0);
}
void main() {
  vec3 P = v_pos;
  vec3 V = u_ortho ? vec3(0.0, 0.0, 1.0) : normalize(-P);
  // the face normal from screen derivatives always faces the viewer: double-sided shading as Chimera3D does
  vec3 Ng = cross(dFdx(P), dFdy(P));
  float g2 = dot(Ng, Ng);
  Ng = g2 > 1e-36 ? Ng * inversesqrt(g2) : V;
  if (dot(Ng, V) < 0.0) Ng = -Ng;
  vec3 N = v_nrm;
  float n2 = dot(N, N);
  N = (u_flat || !(n2 > 1e-12)) ? Ng : N * inversesqrt(n2);
  if (dot(N, Ng) < 0.0) N = -N;
  vec3 alb = u_base.rgb;
  float a = u_base.a;
  if (u_useVC) { alb *= max(v_col.rgb, vec3(0.0)); a *= clamp(v_col.a, 0.0, 1.0); }
  if (u_hasTex) { vec4 t = texture(u_tex, v_uv); alb *= t.rgb; a *= t.a; }
  a *= u_alphaMul;
  if (u_cutSide != 0.0 && (dot(u_cutPlane.xyz, P) + u_cutPlane.w) * u_cutSide < 0.0) {
    alb = mix(alb, u_cutBoth > 0.5 ? vec3(0.05, 0.35, 0.9) : vec3(0.9, 0.04, 0.03), 0.8);   // the part a cut removes
  }
  if (u_mode == 3 && u_pass >= 2) {
    vec3 add, trans;
    shadeGlass(P, N, V, alb, u_rough, u_emis, add, trans);
    o_col = u_pass == 2 ? glassMul(trans) : glassAdd(add, trans);
    return;
  }
  if (u_mode == 2) {
    vec3 dl = clamp(alb, 0.0, 1.0);          // unlit: base x vertex colours x texture, as it is
    o_col = u_pass == 1 ? displayOutA(dl, a) : displayOut(dl);
    return;
  }
  vec3 lin = shadeSurface(P, N, V, alb, u_metal, u_rough, u_emis, u_mode == 1);
  o_col = u_pass == 1 ? sceneOutA(lin, a) : sceneOut(lin);
}`;

const FLAT_FS = `
uniform vec4 u_color;
out vec4 o_col;
void main() { o_col = u_color; }`;

const POINT_VS = `
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec4 a_col;
layout(location = 4) in float a_rad;
uniform mat4 u_mv;
uniform mat4 u_proj;
uniform mat4 u_post;
uniform float u_scale;       // the object's mean scale |det|^(1/3)
uniform float u_pxPerUnit;   // device px per unit at depth 1 (ortho: per unit)
uniform bool u_ortho;
uniform float u_minSize;
uniform float u_maxSize;
uniform bool u_useTint;
uniform vec3 u_tint;
out vec3 v_col;
out float v_size;
invariant gl_Position;
void main() {
  vec4 p = u_mv * vec4(a_pos, 1.0);
  float d = u_ortho ? 1.0 : max(-p.z, 1e-6);
  v_size = clamp(2.0 * abs(a_rad) * u_scale * u_pxPerUnit / d, u_minSize, u_maxSize);
  gl_PointSize = v_size;
  v_col = u_useTint ? u_tint : srgbToLinear(a_col.rgb);
  gl_Position = u_post * (u_proj * p);
}`;

const POINT_FS = `
in vec3 v_col;
in float v_size;
uniform vec4 u_color;
out vec4 o_col;
void main() {
  float cov = 1.0;
  if (v_size > 2.5) {
    float r = length(gl_PointCoord * 2.0 - 1.0);
    cov = clamp((1.0 - r) * v_size * 0.5 + 0.5, 0.0, 1.0);
    if (cov <= 0.0) discard;
  }
#ifdef FLAT
  if (cov < 0.5) discard;
  o_col = u_color;
#else
  o_col = displayOut(v_col);
  o_col.a = cov;               // alpha to coverage: round, antialiased discs
#endif
}`;

// splats: one instance each, data from an RGBA32UI texture (3 texels: position + colour, covariance x2)
const SPLAT_VS = `
layout(location = 5) in uint a_index;
uniform highp usampler2D u_data;
uniform int u_rowShift;
uniform mat4 u_mv;
uniform mat4 u_proj;
uniform mat4 u_post;
uniform vec2 u_viewport;
uniform float u_focal;
uniform bool u_ortho;
uniform float u_maxRadius;
out vec2 v_d;
flat out vec3 v_conic;
flat out vec4 v_col;
void cull() { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); v_d = vec2(0.0); v_conic = vec3(0.0); v_col = vec4(0.0); }
void main() {
  int i = int(a_index);
  int perRow = 1 << u_rowShift;
  ivec2 tc = ivec2((i & (perRow - 1)) * 3, i >> u_rowShift);
  uvec4 A = texelFetch(u_data, tc, 0);
  vec4 B = uintBitsToFloat(texelFetch(u_data, tc + ivec2(1, 0), 0));
  vec4 C = uintBitsToFloat(texelFetch(u_data, tc + ivec2(2, 0), 0));
  vec4 col = vec4(uvec4(A.w, A.w >> 8, A.w >> 16, A.w >> 24) & 255u) / 255.0;   // (no unpackUnorm4x8 in ES 3.00)
  vec4 p = u_mv * vec4(uintBitsToFloat(A.xyz), 1.0);
  float d = -p.z;
  if (!u_ortho && d < 1e-5) { cull(); return; }
  mat3 S = mat3(B.x, B.y, B.z, B.y, B.w, C.x, B.z, C.x, C.y);   // object-space covariance
  mat3 T = mat3(u_mv);
  mat3 Sv = T * S * transpose(T);
  mat3 J;
  if (u_ortho) {
    J = mat3(u_focal, 0.0, 0.0, 0.0, u_focal, 0.0, 0.0, 0.0, 0.0);
  } else {
    vec2 lim = 1.3 * 0.5 * u_viewport / u_focal;
    vec2 t = clamp(p.xy / d, -lim, lim);
    float f = u_focal / d;
    J = mat3(f, 0.0, 0.0, 0.0, f, 0.0, f * t.x, f * t.y, 0.0);
  }
  mat3 cov = J * Sv * transpose(J);
  float a = cov[0][0] + 0.3, b = cov[0][1], c = cov[1][1] + 0.3;   // + the 0.3 px low-pass of 3DGS
  float det = a * c - b * b;
  if (!(det > 0.0)) { cull(); return; }
  float mid = 0.5 * (a + c), rad = sqrt(max(mid * mid - det, 0.0));
  float l1 = mid + rad, l2 = max(mid - rad, 0.0);
  vec2 e1 = abs(b) > 1e-9 ? normalize(vec2(b, l1 - a)) : (a >= c ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
  vec2 e2 = vec2(-e1.y, e1.x);
  // the box reaches where opacity * exp(-r^2/2) falls to 1/255 (at most 3 sigma), as Chimera3D does
  float kk = min(3.0, sqrt(max(2.0 * log(max(col.a * 255.0, 1e-6)), 0.0)));
  vec2 r = kk * sqrt(vec2(l1, l2));
  if (kk <= 0.0 || r.x > u_maxRadius) { cull(); return; }
  vec2 corner = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2.0 - 1.0;
  vec2 off = corner.x * r.x * e1 + corner.y * r.y * e2;
  v_d = off;
  v_conic = vec3(c, -b, a) / det;
  v_col = col;
  vec4 clip = u_proj * p;
  clip.xy += off * 2.0 / u_viewport * clip.w;
  gl_Position = u_post * clip;
}`;

// (MASK: the selection mask of splats, drawn single-sample after the depth resolve: r and b the silhouette, g and a
// the part in front of the scene's depth, which it reads itself: u_depth)
const SPLAT_FS = `
in vec2 v_d;
flat in vec3 v_conic;
flat in vec4 v_col;
uniform vec4 u_color;
uniform float u_alphaMin;
#ifdef MASK
uniform highp sampler2D u_depth;
uniform bool u_xray;
#endif
out vec4 o_col;
void main() {
  float power = -0.5 * (v_conic.x * v_d.x * v_d.x + v_conic.z * v_d.y * v_d.y) - v_conic.y * v_d.x * v_d.y;
  if (power > 0.0) discard;
  float alpha = min(0.99, v_col.a * exp(power));
#ifdef FLAT
  if (alpha < u_alphaMin) discard;
#ifdef MASK
  float vis = u_xray || gl_FragCoord.z <= texelFetch(u_depth, ivec2(gl_FragCoord.xy), 0).r ? 1.0 : 0.0;
  o_col = vec4(u_color.r, u_color.g * vis, u_color.b, u_color.a * vis);
#else
  o_col = u_color;
#endif
#else
  if (alpha < 1.0 / 255.0) discard;
  o_col = vec4(v_col.rgb * alpha, alpha);   // sRGB, premultiplied: composited in display space
#endif
}`;

// thick lines: one instance per segment, a screen-space quad with an antialiased edge
const LINE_VS = `
layout(location = 0) in vec3 a_a;
layout(location = 1) in vec3 a_b;
uniform mat4 u_mv;
uniform mat4 u_proj;
uniform mat4 u_post;
uniform vec2 u_viewport;
uniform float u_width;
out float v_d;
void main() {
  float t = float(gl_VertexID >> 1);
  float s = float(gl_VertexID & 1) * 2.0 - 1.0;
  vec4 ca = u_proj * (u_mv * vec4(a_a, 1.0));
  vec4 cb = u_proj * (u_mv * vec4(a_b, 1.0));
  const float EPS = 1e-6;
  v_d = 0.0;
  if (ca.w < EPS && cb.w < EPS) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  if (ca.w < EPS) ca = mix(ca, cb, (EPS - ca.w) / (cb.w - ca.w));
  else if (cb.w < EPS) cb = mix(cb, ca, (EPS - cb.w) / (ca.w - cb.w));
  vec2 sa = ca.xy / ca.w * 0.5 * u_viewport, sb = cb.xy / cb.w * 0.5 * u_viewport;
  vec2 dir = sb - sa;
  float len = length(dir);
  dir = len > 1e-6 ? dir / len : vec2(1.0, 0.0);
  vec2 nrm = vec2(-dir.y, dir.x);
  float hw = u_width * 0.5 + 1.0;
  vec4 c = t < 0.5 ? ca : cb;
  vec2 off = nrm * s * hw + dir * (t < 0.5 ? -0.5 : 0.5) * u_width;
  c.xy += off / (0.5 * u_viewport) * c.w;
  v_d = s * hw;
  gl_Position = u_post * c;
}`;

const LINE_FS = `
in float v_d;
uniform vec4 u_color;
uniform float u_width;
out vec4 o_col;
void main() {
  float a = clamp(u_width * 0.5 + 0.5 - abs(v_d), 0.0, 1.0);
#ifdef FLAT
  if (a < 0.5) discard;
  o_col = u_color;
#else
  if (a <= 0.0) discard;
  o_col = vec4(u_color.rgb, u_color.a * a);
#endif
}`;

// a light's ring (point sprite at the object's origin, constant size on screen)
const SPRITE_VS = `
uniform mat4 u_mv;
uniform mat4 u_proj;
uniform mat4 u_post;
uniform float u_size;
void main() {
  gl_PointSize = u_size;
  gl_Position = u_post * (u_proj * (u_mv * vec4(0.0, 0.0, 0.0, 1.0)));
}`;

const SPRITE_FS = `
uniform vec4 u_color;
uniform vec4 u_dot;
uniform float u_size;
uniform float u_ring;
uniform float u_px;
uniform int u_style;      // 0 point, 1 sun, 2 spot, 3 area
out vec4 o_col;
void main() {
  vec2 d = (gl_PointCoord * 2.0 - 1.0) * u_size * 0.5;
  float r = length(d);
#ifdef FLAT
  if (r > u_ring + 3.0 * u_px) discard;
  o_col = u_color;
#else
  float w = 1.5 * u_px;
  float line = clamp(w * 0.5 + 0.5 - abs(r - u_ring), 0.0, 1.0);
  if (u_style == 1) {
    float seg = PI / 4.0;
    float k = abs(fract(atan(d.y, d.x) / seg + 0.5) - 0.5) * seg * r;
    float ray = clamp(w * 0.5 + 0.5 - k, 0.0, 1.0) * step(u_ring + 3.0 * u_px, r) * step(r, u_ring + 7.0 * u_px);
    line = max(line, ray);
  }
  float la = line * u_color.a;
  float da = clamp(u_ring * 0.5 + 0.5 - r, 0.0, 1.0) * u_dot.a;
  float A = da + la * (1.0 - da);
  if (A <= 0.0) discard;
  o_col = vec4((u_dot.rgb * da + u_color.rgb * la * (1.0 - da)) / A, A);
#endif
}`;

const SIMPLE_VS = `
layout(location = 0) in vec3 a_pos;
uniform mat4 u_mv;
uniform mat4 u_proj;
uniform mat4 u_post;
uniform float u_pull;        // toward the camera by this share of the depth (lines over their own surface)
void main() {
  vec4 p = u_mv * vec4(a_pos, 1.0);
  p.z += u_pull * abs(p.z);
  gl_Position = u_post * (u_proj * p);
}`;

const FULL_VS = `
out vec2 v_ndc;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)) * 2.0 - 1.0;
  v_ndc = p;
  gl_Position = vec4(p, 0.0, 1.0);
}`;

// an endless grid on a plane through the origin; lines every 10^k units, finer levels fade in as you get closer
const GRID_FS = `
in vec2 v_ndc;
uniform mat4 u_invViewProj;
uniform mat4 u_viewProj;
uniform vec3 u_eye;
uniform vec3 u_pn;
uniform vec3 u_pu;
uniform vec3 u_pv;
uniform vec3 u_lineRgb;
uniform float u_gridAlpha;
uniform vec4 u_colU;
uniform vec4 u_colV;
uniform float u_axesAlpha;
uniform bool u_back;
uniform float u_fade;
uniform float u_px;
out vec4 o_col;
float lines(vec2 uv, vec2 fw, float s, float w) {
  vec2 g = abs(fract(uv / s - 0.5) - 0.5) * s / fw;
  vec2 c = clamp(w * 0.5 + 0.5 - g, 0.0, 1.0);
  return max(c.x, c.y);
}
vec4 over(vec4 top, vec4 under) {
  float a = top.a + under.a * (1.0 - top.a);
  return a > 0.0 ? vec4((top.rgb * top.a + under.rgb * under.a * (1.0 - top.a)) / a, a) : vec4(0.0);
}
void main() {
  vec4 a = u_invViewProj * vec4(v_ndc, -1.0, 1.0), b = u_invViewProj * vec4(v_ndc, 1.0, 1.0);
  vec3 ro = a.xyz / a.w, rd = normalize(b.xyz / b.w - ro);
  float den = dot(rd, u_pn);
  if (abs(den) < 1e-7) discard;
  float t = -dot(ro, u_pn) / den;
  if (t < 0.0) discard;
  vec3 P = ro + rd * t;
  vec4 clip = u_viewProj * vec4(P, 1.0);
  float z = clip.z / clip.w;
  if (z > 1.0) discard;
  gl_FragDepth = u_back ? 1.0 : clamp(z * 0.5 + 0.5, 0.0, 1.0);
  vec2 uv = vec2(dot(P, u_pu), dot(P, u_pv));
  vec2 fw = max(fwidth(uv), vec2(1e-12));
  float lod = log2(max(fw.x, fw.y) * 14.0 * u_px) / log2(10.0);   // finest lines at least 14 CSS px apart
  float l0 = ceil(lod), f = lod - (l0 - 1.0);
  float s0 = pow(10.0, l0);
  float grid = max(lines(uv, fw, s0, u_px) * (1.0 - f), lines(uv, fw, s0 * 10.0, u_px)) * u_gridAlpha;
  float au = clamp(1.25 * u_px + 0.5 - abs(uv.y) / fw.y, 0.0, 1.0) * u_colU.a * u_axesAlpha;
  float av = clamp(1.25 * u_px + 0.5 - abs(uv.x) / fw.x, 0.0, 1.0) * u_colV.a * u_axesAlpha;
  vec4 c = over(vec4(u_colV.rgb, av), over(vec4(u_colU.rgb, au), vec4(u_lineRgb, grid)));
  c.a *= (1.0 - smoothstep(u_fade * 0.3, u_fade, length(P - u_eye))) * smoothstep(0.0, 0.1, abs(den));
  if (c.a <= 0.002) discard;
  o_col = c;
}`;

const TONEMAP_FS = `
uniform sampler2D u_hdr;
out vec4 o_col;
void main() {
  vec4 c = texelFetch(u_hdr, ivec2(gl_FragCoord.xy), 0);
  vec3 lin = c.rgb;
  if (any(isnan(lin))) lin = vec3(0.0);
  lin = max(lin, vec3(0.0));
  o_col = vec4(mix(agx(lin), linearToSrgb(clamp(lin, 0.0, 1.0)), clamp(c.a, 0.0, 1.0)), 1.0);
}`;

// the canvas: the tone-mapped picture plus an outline around the selection mask (r: selected, g: their
// visible part, b: the active object, a: its visible part)
const FINAL_FS = `
uniform sampler2D u_ldr;
uniform sampler2D u_mask;
uniform bool u_outline;
uniform float u_radius;
uniform vec2 u_size;
uniform vec3 u_selRgb;
uniform vec3 u_actRgb;
out vec4 o_col;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec3 col = texelFetch(u_ldr, p, 0).rgb;
  if (u_outline) {
    vec4 c = texelFetch(u_mask, p, 0);
    vec4 mx = c;
    for (int i = 0; i < 12; i++) {
      float ang = float(i) * (PI / 6.0);
      vec2 dir = vec2(cos(ang), sin(ang));
      mx = max(mx, texture(u_mask, (gl_FragCoord.xy + dir * u_radius) / u_size));
      mx = max(mx, texture(u_mask, (gl_FragCoord.xy + dir * u_radius * 0.5) / u_size));
    }
    float sel = max(mx.r * 0.3, mx.g) * (1.0 - c.r);
    float act = max(mx.b * 0.35, mx.a) * (1.0 - c.b);
    col = mix(col, u_selRgb, clamp(sel, 0.0, 1.0));
    col = mix(col, u_actRgb, clamp(act, 0.0, 1.0));
  }
  o_col = vec4(col, 1.0);
}`;

// the gizmo and guides: 2D triangles in device pixels (y down), antialiased by feathered edges
const UI_VS = `
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec4 a_col;
uniform vec2 u_size;
out vec4 v_col;
void main() {
  v_col = a_col;
  gl_Position = vec4(a_pos.x / u_size.x * 2.0 - 1.0, 1.0 - a_pos.y / u_size.y * 2.0, 0.0, 1.0);
}`;

const UI_FS = `
in vec4 v_col;
out vec4 o_col;
void main() { o_col = v_col; }`;

// -------------------------------------------------------------------------------------------------- GL helpers

function compileShader(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) {
    const log = gl.getShaderInfoLog(s) || 'unknown error';
    gl.deleteShader(s);
    throw new Error(`${type === gl.VERTEX_SHADER ? 'vertex' : 'fragment'} shader: ${log}`);
  }
  return s;
}

function linkProgram(gl, vsSrc, fsSrc, samplers) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc), fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const p = gl.createProgram();
  gl.attachShader(p, vs);
  gl.attachShader(p, fs);
  gl.linkProgram(p);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) {
    throw new Error(`shader link: ${gl.getProgramInfoLog(p) || 'unknown error'}`);
  }
  const u = {};
  const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) || 0;
  for (let i = 0; i < n; i++) {
    const info = gl.getActiveUniform(p, i);
    if (!info) continue;
    const loc = gl.getUniformLocation(p, info.name);
    u[info.name] = loc;
    if (info.name.endsWith('[0]')) u[info.name.slice(0, -3)] = loc;
  }
  if (samplers) {
    gl.useProgram(p);
    for (const [name, unit] of Object.entries(samplers)) if (u[name]) gl.uniform1i(u[name], unit);
  }
  return { p, u };
}

// =============================================================================================== the viewer

export class Viewer {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {object} callbacks onSelect(name|null, {shift}), onTransform(t), onTransformLive(t),
   *   onContextMenu({name, x, y}), onHover(name|null), onReady(); options: loadImage(name) -> Promise of a
   *   Blob / ImageBitmap / image (default: GET /api/image/<name> with the page's token), hud (true/false: show
   *   the viewer's own readout during G/R/S and drags; default: only when there is no onTransformLive)
   */
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.cb = callbacks || {};
    this.ok = false;
    this.error = null;
    this.lost = false;
    this.opts = { grid: true, axes: true, sceneLights: false, wireframe: false, xray: false, showLights: true,
      showCameras: true };
    this.tool = 'select';
    this.objs = [];
    this.byName = new Map();
    this.children = new Map();
    this.matDefs = new Map();
    this.matCache = new Map();
    this.world = [0.05, 0.05, 0.06];
    this.sceneBounds = null;
    this.activeCamera = null;
    this.resolution = [1920, 1080];
    this.geo = new Map();          // 'kind:fingerprint' -> uploaded geometry
    this.broken = new Map();       // keys whose blob could not be read: {tries, message} (asked for 3 times)
    this.textures = new Map();     // image name -> {tex, state}
    this.selection = [];
    this.selSet = new Set();
    this.cam = { target: [0, 0, 0.5], dist: 8, yaw: 45, pitch: 25, ortho: false, fovX: null };
    this.camTouched = false;
    this.autoFramed = false;
    this.tween = null;
    this.cut = null;
    this.session = null;           // a running move/turn/resize (gizmo drag or G/R/S)
    this.rig = { name: null, mode: 'off', bone: -1, mirror: false, clip: -1, t: 0, playing: false, speed: 1, tool: 'turn',
      brush: { mode: 'add', radius: 0.03, strength: 0.5, value: 1 }, showBones: true };   // the rig tools (setRig)
    this.rigDrag = null;           // a bone being turned or moved, or a stroke being painted
    this.rigPending = null;        // a released bone edit's preview, until its new blob comes
    this.rigCursor = null;         // the brush where it would paint
    this.rigShown = null;          // the geometry entry the rig tools posed or coloured
    this.rigScreen = null;         // the joints on screen this frame
    this.rigDirty = false;
    this.rigLast = 0;
    this.pending = null;           // a released one waiting for the server's new state
    this.drag = null;              // orbit/pan/click in progress
    this.touches = new Map();
    this.pinch = null;
    this.mouse = { x: -1, y: -1, inside: false, shift: false, ctrl: false };
    this.gz = null;                // last gizmo layout (for hit tests)
    this.gzHover = null;
    this.hoverName = null;
    this.hoverTimer = 0;
    this.hoverReq = null;
    this.altCycle = null;
    this.raf = 0;
    this.frameNo = 0;
    this.frameMs = 0;
    this.sortTimer = 0;
    this.wheel = { t: 0, mode: 'mouse', gestureT: 0 };
    this.listeners = [];
    // per-frame scratch (no allocation while drawing)
    this.view = new Float64Array(16);
    this.proj = new Float64Array(16);
    this.viewProj = new Float64Array(16);
    this.invViewProj = new Float64Array(16);
    this.tmp64 = new Float64Array(16);
    this.proj32 = new Float32Array(16);
    this.viewProj32 = new Float32Array(16);
    this.invViewProj32 = new Float32Array(16);
    this.post32 = new Float32Array(16);
    this.m32 = new Float32Array(16);
    this.v3a = new Float32Array(3);
    this.v4a = new Float32Array(4);
    this.eye = [0, 0, 0];
    this.basis = { right: [1, 0, 0], up: [0, 0, 1], back: [0, -1, 0] };
    this.L = { n: 0, pos: new Float32Array(MAX_LIGHTS * 4), dir: new Float32Array(MAX_LIGHTS * 4),
      col: new Float32Array(MAX_LIGHTS * 4), spread: new Float32Array(MAX_LIGHTS), ambSky: new Float32Array(3),
      ambGround: new Float32Array(3), envZ: new Float32Array(3), envH: new Float32Array(3), envG: new Float32Array(3),
      source: 'studio' };
    this.upView32 = new Float32Array(3);
    this.uiData = new Float32Array(6 * 30000);
    this.uiN = 0;
    this.sortCounts = new Uint32Array(65536);
    this.splatDirA = new Float64Array(3);
    this.splatDirs = new Float64Array(3 * MIN_SPLAT_ORDERS);   // (grown when an entry needs more: _splatDirs)
    this.splatScore = new Float64Array(MIN_SPLAT_ORDERS);
    this.splatSeen = new Set();
    this.sortScratch = new Uint32Array(0);                    // a sorted order on its way to a GPU buffer
    this.pickPixels = new Uint8Array(PICK_N * PICK_N * 4);
    this.transList = [];
    this.splatList = [];
    this.clear4 = new Float32Array(4);
    this.zero4 = new Float32Array(4);
    this.one1 = new Float32Array([1]);
    this.bgDisplay = agx(this.world);
    this.glInfo = 'WebGL2';
    this.byDepth = (a, b) => a._depth - b._depth;
    try {
      this._initGL();
      this.ok = true;
    } catch (e) {
      this.error = String((e && e.message) || e);
      console.error('Chimera3D Studio viewer:', e);
      this._message(`The 3D view is not available: ${this.error}`);
    }
    this._listen();
    queueMicrotask(() => this._emit('onReady'));
  }

  // ======================================================================================== public API

  /** state.scene from GET /api/state (or null). Geometry whose fingerprint still matches stays loaded. */
  setScene(scene) {
    const objects = scene && Array.isArray(scene.objects) ? scene.objects : [];
    this.matDefs = new Map();
    for (const m of (scene && Array.isArray(scene.materials) ? scene.materials : [])) {
      if (m && typeof m.name === 'string') this.matDefs.set(m.name, m);
    }
    this.matCache.clear();
    const w = scene && scene.world;
    if (w && Array.isArray(w.color) && w.color.length >= 3) {
      const s = Math.max(0, num(w.strength, 1));
      this.world = [0, 1, 2].map((i) => Math.max(0, num(w.color[i], 0)) * s);
    } else {
      this.world = [0.05, 0.05, 0.06];    // Chimera3D's default world: a dark neutral
    }
    this.bgDisplay = agx(this.world);
    this.activeCamera = scene && typeof scene.active_camera === 'string' ? scene.active_camera : null;
    const res = scene && scene.resolution;
    this.resolution = Array.isArray(res) && res[0] > 0 && res[1] > 0 ? [res[0], res[1]] : [1920, 1080];
    this.objs = [];
    this.byName = new Map();
    for (const o of objects) {
      if (!o || typeof o.name !== 'string' || this.byName.has(o.name)) continue;
      const rec = this._record(o, this.objs.length + 1);    // id = index + 1 (0 = nothing, in the id pass)
      this.objs.push(rec);
      this.byName.set(rec.name, rec);
    }
    this.children = new Map();
    for (const rec of this.objs) {
      if (rec.parent && this.byName.has(rec.parent)) {
        if (!this.children.has(rec.parent)) this.children.set(rec.parent, []);
        this.children.get(rec.parent).push(rec.name);
      }
    }
    this.sceneBounds = this._boundsOf(null, scene && scene.bounds);
    const images = new Set(scene && Array.isArray(scene.images) ? scene.images : []);
    for (const [name, t] of this.textures) {
      if (images.has(name)) continue;
      if (t.tex && this.gl && !this.gl.isContextLost()) this.gl.deleteTexture(t.tex);
      this.textures.delete(name);
    }
    // a released drag was waiting for this state; a running one stops if its object changed underneath
    if (this.pending) { clearTimeout(this.pending.timer); this.pending = null; }
    if (this.session) {
      // (a drag started while the previous one was still on its way starts from that preview: the server's
      // result is the same transform, up to the 4 decimals of the command line)
      const s = this.session, rec = this.byName.get(s.name);
      const base = s.base.get(s.name);
      const tol = (i) => (i >= 12 ? 1e-3 * (1 + Math.abs(base[i])) : 1e-3);
      if (!rec || !rec.visible || !base || rec.world.some((x, i) => Math.abs(x - base[i]) > tol(i))) this._endSession(false);
      else this._sessionApply();
    }
    this.selection = this.selection.filter((n) => this.byName.has(n));
    this.selSet = new Set(this.selection);
    this._sweepGeometry();
    if (this.ok) this._buildIcons();
    if (this.cut) this._updateCut();
    if (!this.camTouched && !this.autoFramed && this.sceneBounds) {
      this._frameBox(this.sceneBounds, false);
      this.autoFramed = true;
    }
    this.requestRender();
  }

  /** Geometry objects whose blob is missing or stale: [{name, fingerprint}] (one per distinct geometry). */
  needsGeometry() {
    const out = [], seen = new Set();
    for (const rec of this.objs) {
      if (!rec.key || seen.has(rec.key) || this._gaveUp(rec.key)) continue;
      const e = this.geo.get(rec.key);
      if (e && !(rec.kind === 'mesh' && this._needsUV(rec) && !e.fetchedTextured)) continue;
      seen.add(rec.key);
      out.push(rec);
    }
    // what is visible first, small before big: something shows up quickly
    out.sort((a, b) => (b.visible - a.visible) || (this._size(a) - this._size(b)));
    return out.map((rec) => ({ name: rec.name, fingerprint: rec.fingerprint }));
  }

  /** Parses an object's C3DG blob (GET /api/geometry/<name>) and uploads it. Returns false when unusable. */
  setGeometry(name, buffer) {
    const rec = this.byName.get(name);
    let parsed;
    try {
      parsed = parseGeometry(buffer);
    } catch (e) {
      if (rec && rec.key) this._failed(rec.key, e);
      console.warn(`Chimera3D Studio viewer: geometry of '${name}':`, e);
      return false;
    }
    const h = parsed.header;
    const kind = GEO_KINDS.has(h.kind) ? h.kind : rec && rec.kind;
    if (!GEO_KINDS.has(kind)) return false;
    const fp = typeof h.fingerprint === 'string' && h.fingerprint ? h.fingerprint : rec ? rec.fingerprint : '';
    const key = `${kind}:${fp}`;
    const entry = { key, kind, parsed, header: h, bytes: parsed.bytes, unusedSince: 0 };
    try {
      this._prepare(entry, rec);
      if (kind === 'mesh' && h.rig) {
        try { entry.rig = new RigData(h.rig, parsed.arrays, entry.n); } catch (err) {
          console.warn(`Chimera3D Studio viewer: the skeleton of '${name}':`, err);
          entry.rig = null;
        }
      }
      if (this.ok && !this.lost) this._upload(entry);
    } catch (e) {
      this._failed(key, e);
      console.warn(`Chimera3D Studio viewer: geometry of '${name}':`, e);
      return false;
    }
    if (entry.rig && name === this.rig.name) {         // (a bone or weights edit came back: its preview goes)
      if (this.rigPending) { clearTimeout(this.rigPending.timer); this.rigPending = null; }
      this.rigDirty = true;
    }
    entry.fetchedTextured = !!(rec && this._needsUV(rec)) || entry.hasUV;
    const old = this.geo.get(key);
    if (old) this._freeEntry(old);
    this.geo.set(key, entry);
    this.broken.delete(key);
    this._sweepGeometry();
    this.requestRender();
    return true;
  }

  // a blob that could not be read is asked for again (a cut-off download), up to three times
  _failed(key, e) {
    const b = this.broken.get(key) || { tries: 0, message: '' };
    b.tries++;
    b.message = String((e && e.message) || e);
    this.broken.set(key, b);
  }

  _gaveUp(key) { const b = this.broken.get(key); return !!b && b.tries >= 3; }

  /** The selected objects (the last one is active: it gets the gizmo). */
  setSelection(names) {
    const list = [];
    for (const n of Array.isArray(names) ? names : []) {
      if (typeof n === 'string' && this.byName.has(n) && !list.includes(n)) list.push(n);
    }
    this.selection = list;
    this.selSet = new Set(list);
    if (this.session && this.session.name !== list[list.length - 1]) this._endSession(false);
    this.gzHover = null;
    this.requestRender();
  }

  setTool(tool) {
    this.tool = ['select', 'move', 'rotate', 'scale'].includes(tool) ? tool : 'select';
    if (this.session && !this.session.modal) this._endSession(false);
    this.gzHover = null;
    this.requestRender();
  }

  setOptions(o) {
    if (!o || typeof o !== 'object') return;
    for (const k of Object.keys(this.opts)) if (k in o) this.opts[k] = !!o[k];
    this.requestRender();
  }

  /** Frames these objects (or everything visible) with the camera. */
  frame(names) {
    const list = Array.isArray(names) ? names : typeof names === 'string' ? [names] : null;
    const box = list && list.length ? this._boundsOf(list) : this._boundsOf(null) || this.sceneBounds;
    this._frameBox(box || [[-1, -1, 0], [1, 1, 1]], true);
  }

  setView(name) {
    if (name === 'camera') return this._cameraView();
    const v = NAMED_VIEWS[name] || NAMED_VIEWS['three-quarter'];
    this._tweenTo({ yaw: v[0], pitch: v[1], fovX: null });
  }

  toggleOrtho() {
    this.cam.ortho = !this.cam.ortho;
    this.camTouched = true;
    this.requestRender();
    return this.cam.ortho;
  }

  isOrtho() { return this.cam.ortho; }

  /** {name, axis 'x'|'y'|'z', value (world metres), keep 'above'|'below'|'both'} or null. */
  setCutPreview(c) {
    if (!c || typeof c !== 'object' || !this.byName.has(c.name) || !['x', 'y', 'z'].includes(c.axis)
        || !Number.isFinite(Number(c.value))) {
      this.cut = null;
    } else {
      this.cut = { name: c.name, axis: c.axis, value: Number(c.value), keep: ['above', 'below', 'both'].includes(c.keep) ? c.keep : 'above' };
      this._updateCut();
    }
    this.requestRender();
  }

  requestRender() {
    if (this.raf || !this.ok || this.lost || this.disposed) return;
    this.raf = requestAnimationFrame(() => this._draw());
  }

  stats() {
    let triangles = 0, points = 0, splats = 0, loaded = 0;
    for (const rec of this.objs) {
      if (!rec.key) continue;
      const e = this.geo.get(rec.key);
      if (e) loaded++;
      if (!rec.visible) continue;
      const c = rec.counts || {};
      if (rec.kind === 'mesh') triangles += e ? e.indexCount / 3 : num(c.faces, 0);
      else if (rec.kind === 'points') points += e ? e.n : num(c.points, 0);
      else if (rec.kind === 'splats') splats += e ? e.n : num(c.splats, 0);
    }
    return { objects: this.objs.length, triangles, points, splats, gl: this.ok ? this.glInfo : `unavailable: ${this.error}`,
      loaded, missing: this.needsGeometry().length, frameMs: Math.round(this.frameMs * 10) / 10 };
  }

  /** The object under a canvas point (CSS px from the canvas's top-left), or null. */
  pick(x, y) { return this.ok && !this.lost ? this._pick(x, y, null) : null; }

  dispose() {
    this.disposed = true;
    if (this.raf) cancelAnimationFrame(this.raf);
    clearTimeout(this.sortTimer);
    clearTimeout(this.hoverTimer);
    if (this.pending) clearTimeout(this.pending.timer);
    for (const [target, type, fn, opt] of this.listeners) target.removeEventListener(type, fn, opt);
    this.listeners = [];
    if (this.resizeObs) this.resizeObs.disconnect();
    if (this.hudEl) this.hudEl.remove();
    if (this.msgEl) this.msgEl.remove();
    const gl = this.gl;
    if (gl && !gl.isContextLost()) {
      for (const e of this.geo.values()) this._freeEntry(e);
      for (const t of this.textures.values()) if (t.tex) gl.deleteTexture(t.tex);
      this._freeTargets();
      for (const P of Object.values(this.P || {})) gl.deleteProgram(P.p);
    }
    this.geo.clear();
    this.textures.clear();
    this.ok = false;
  }

  // ===================================================================================== scene records

  _record(o, id) {
    const rec = {
      name: o.name, kind: String(o.kind || 'empty'), id, visible: o.visible !== false,
      materials: Array.isArray(o.materials) ? o.materials.filter((m) => typeof m === 'string') : [],
      fingerprint: typeof o.fingerprint === 'string' ? o.fingerprint : '',
      counts: o.counts && typeof o.counts === 'object' ? o.counts : {},
      bounds: this._validBox(o.bounds), parent: typeof o.parent === 'string' ? o.parent : null,
      light: o.light && typeof o.light === 'object' ? o.light : null,
      camera: o.camera && typeof o.camera === 'object' ? o.camera : null,
      smooth: o.smooth !== false,
      world: new Float64Array(16), nmat: new Float64Array(9), det: 1, scale: 1,
      preview: null, delta: null, pnmat: null, pdet: 1, pscale: 1,
      mv64: new Float64Array(16), mv32: new Float32Array(16), nmv32: new Float32Array(9), mvFrame: -1,
      key: null, icon: null, _depth: 0,
    };
    if (!mFromRows(rec.world, o.world_matrix)) {          // no usable world matrix: compose T @ R @ S
      const v3of = (a, d) => [0, 1, 2].map((i) => num(Array.isArray(a) ? a[i] : undefined, d));
      rec.world.set(M4.fromTRS(v3of(o.location, 0), v3of(o.rotation, 0), v3of(o.scale, 1)));
    }
    rec.det = mNormal3(rec.nmat, rec.world);
    rec.scale = Math.cbrt(Math.abs(rec.det)) || 1;
    if (GEO_KINDS.has(rec.kind) && this._hasGeometry(rec)) rec.key = `${rec.kind}:${rec.fingerprint}`;
    return rec;
  }

  _hasGeometry(rec) {
    const c = rec.counts;
    if (rec.kind === 'mesh') return num(c.verts, 0) > 0 && num(c.faces, 0) > 0;
    if (rec.kind === 'points') return num(c.points, 0) > 0;
    if (rec.kind === 'splats') return num(c.splats, 0) > 0;
    return false;
  }

  _size(rec) { const c = rec.counts; return num(c.faces, 0) + num(c.points, 0) + num(c.splats, 0); }

  _needsUV(rec) {
    for (const n of rec.materials) { const m = this.matDefs.get(n); if (m && m.texture) return true; }
    return false;
  }

  _validBox(b) {
    if (!Array.isArray(b) || b.length !== 2) return null;
    const lo = b[0], hi = b[1];
    if (!Array.isArray(lo) || !Array.isArray(hi) || lo.length < 3 || hi.length < 3) return null;
    for (let i = 0; i < 3; i++) if (!Number.isFinite(lo[i]) || !Number.isFinite(hi[i]) || lo[i] > hi[i]) return null;
    return [[lo[0], lo[1], lo[2]], [hi[0], hi[1], hi[2]]];
  }

  // world box of some objects; null = everything visible: the geometry (what people look at), or the lights,
  // cameras and empties when there is no geometry (they count as points)
  _boundsOf(names, fallback) {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    let any = false;
    const add = (p) => { for (let i = 0; i < 3; i++) { lo[i] = Math.min(lo[i], p[i]); hi[i] = Math.max(hi[i], p[i]); } any = true; };
    const recs = names ? names.map((n) => this.byName.get(n)).filter(Boolean) : this.objs.filter((r) => r.visible);
    for (let pass = 0; pass < 2 && !any; pass++) {
      for (const rec of recs) {
        const geo = !!(rec.bounds && GEO_KINDS.has(rec.kind));
        if (geo) {
          if (pass === 1) continue;
          if (rec.delta) {
            const [a, b] = rec.bounds;
            for (let k = 0; k < 8; k++) add(xformPoint(rec.delta, [k & 1 ? b[0] : a[0], k & 2 ? b[1] : a[1], k & 4 ? b[2] : a[2]]));
          } else { add(rec.bounds[0]); add(rec.bounds[1]); }
        } else if (names || pass === 1) {
          const m = rec.preview || rec.world;
          add([m[12], m[13], m[14]]);
        }
      }
      if (!any && pass === 0 && fallback) { const f = this._validBox(fallback); if (f) return f; }
    }
    return any ? [lo, hi] : null;
  }

  // the server's pivot, where the gizmo sits: for a turn (and a move) what rotate turns one object about (turnPivot:
  // its origin when that lies on it, else its box centre); for a resize the box centre, as scale and fit; the origin
  // for lights/cameras/empties
  _pivot(rec, op) {
    let p;
    if (rec.bounds && GEO_KINDS.has(rec.kind)) {
      p = op === 'scale' ? [0, 1, 2].map((i) => (rec.bounds[0][i] + rec.bounds[1][i]) / 2) : turnPivot(rec.bounds, rec.world);
    } else p = [rec.world[12], rec.world[13], rec.world[14]];
    return rec.delta ? xformPoint(rec.delta, p) : p;
  }

  _drawWorld(rec) { return rec.preview || rec.world; }

  // model-view (float64 product, then float32) and its normal matrix, once per frame per object
  _mv(rec) {
    if (rec.mvFrame === this.frameNo) return rec;
    mMul(rec.mv64, this.view, this._drawWorld(rec));
    for (let i = 0; i < 16; i++) rec.mv32[i] = rec.mv64[i];
    const n = rec.preview ? rec.pnmat : rec.nmat, v = this.view;
    for (let c = 0; c < 3; c++) {
      for (let r = 0; r < 3; r++) rec.nmv32[c * 3 + r] = v[r] * n[c * 3] + v[4 + r] * n[c * 3 + 1] + v[8 + r] * n[c * 3 + 2];
    }
    rec.mvFrame = this.frameNo;
    return rec;
  }

  // ======================================================================================= materials

  // Chimera3D's MaterialTable rows (render/shading.py): presets fill in what a material leaves at defaults
  _material(name, hasVC) {
    const key = `${name}\u0000${hasVC ? 1 : 0}`;
    let m = this.matCache.get(key);
    if (m) return m;
    const d = name != null ? this.matDefs.get(name) : null;
    m = { base: new Float32Array([0.8, 0.8, 0.8, 1]), metal: 0, rough: 0.5, emis: new Float32Array(3), mode: 0,
      vc: true, tex: null, double: true, transparent: false };
    if (!d) {
      if (hasVC) m.base.set([1, 1, 1, 1]);
    } else {
      const col = Array.isArray(d.color) ? d.color : [];
      for (let i = 0; i < 3; i++) m.base[i] = Math.max(0, num(col[i], 0.8));
      m.base[3] = clamp(num(col[3], 1), 0, 1);
      const preset = String(d.preset || '').toLowerCase();
      let metal = clamp(num(d.metallic, 0), 0, 1), rough = clamp(num(d.roughness, 0.5), 0, 1);
      const em = Array.isArray(d.emission) ? d.emission : [];
      let emis = [0, 1, 2].map((i) => Math.max(0, num(em[i], 0)));
      let strength = Math.max(0, num(d.emission_strength, 0));
      const atDefaults = metal === 0 && rough === 0.5;
      if (preset === 'chrome' && atDefaults) { metal = 1; rough = 0.05; }
      else if (preset === 'metal' && atDefaults) { metal = 1; rough = 0.3; }
      else if (preset === 'glossy' && atDefaults) rough = 0.15;
      const glows = preset === 'emissive' || preset === 'neon' || preset === 'glow';
      if (glows && strength <= 0 && Math.max(...emis) <= 0) { emis = [m.base[0], m.base[1], m.base[2]]; strength = preset === 'neon' ? 4 : 2; }
      else if (strength > 0 && Math.max(...emis) <= 0 && glows) emis = [m.base[0], m.base[1], m.base[2]];
      m.metal = metal;
      m.rough = rough;
      for (let i = 0; i < 3; i++) m.emis[i] = emis[i] * strength;
      m.mode = PRESET_MODE[preset] || 0;
      m.vc = d.use_vertex_colors !== false;
      m.tex = typeof d.texture === 'string' && d.texture ? d.texture : null;
      m.double = d.double_sided !== false;
    }
    m.transparent = m.mode === 3 || m.base[3] < 0.999;
    this.matCache.set(key, m);
    return m;
  }

  // the material of each index group, resolved once per scene/geometry (the draw loop does no lookups)
  _groupMats(rec, entry) {
    if (rec.matEntry === entry && rec.groupMats) return rec.groupMats;
    rec.matEntry = entry;
    rec.groupMats = entry.groups.map((g) => {
      let name = null;
      if (g.slot >= 0 && g.slot < rec.materials.length) name = rec.materials[g.slot];
      else if (g.material != null && this.matDefs.has(g.material)) name = g.material;
      else if (rec.materials.length) name = rec.materials[0];
      return this._material(name, entry.hasColors);
    });
    return rec.groupMats;
  }

  // a texture by image name: GL texture once loaded, else null (and loading starts)
  _texture(name) {
    let t = this.textures.get(name);
    if (t) return t.tex;
    t = { tex: null, state: 'loading' };
    this.textures.set(name, t);
    this._loadTexture(name).then((img) => {
      if (this.disposed || this.textures.get(name) !== t || !this.ok || this.lost) return;
      t.tex = this._uploadTexture(img);
      t.state = 'ready';
      if (img && img.close && typeof ImageBitmap !== 'undefined' && img instanceof ImageBitmap) img.close();
      this.requestRender();
    }).catch((e) => {
      t.state = 'failed';
      console.warn(`Chimera3D Studio viewer: texture '${name}':`, e);
    });
    return null;
  }

  async _loadTexture(name) {
    let src;
    if (typeof this.cb.loadImage === 'function') {
      src = await this.cb.loadImage(name);
    } else {
      let token = null;
      try { token = sessionStorage.getItem('c3d-token'); } catch (_) { /* storage blocked */ }
      const r = await fetch(`/api/image/${encodeURIComponent(name)}`, { headers: token ? { 'X-C3D-Token': token } : {} });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      src = await r.blob();
    }
    if (typeof Blob !== 'undefined' && src instanceof Blob) {
      const url = URL.createObjectURL(src);
      try {
        const img = new Image();
        img.src = url;
        await img.decode();
        return img;
      } finally {
        setTimeout(() => URL.revokeObjectURL(url), 0);
      }
    }
    return src;
  }

  _uploadTexture(img) {
    const gl = this.gl;
    let src = img;
    const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
    const max = Math.min(this.caps.maxTex, 4096);
    if (!(w > 0 && h > 0)) throw new Error('empty image');
    if (w > max || h > max) {                        // too big for the GPU: scale it down first
      const k = max / Math.max(w, h);
      const c = document.createElement('canvas');
      c.width = Math.max(1, Math.round(w * k));
      c.height = Math.max(1, Math.round(h * k));
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
      src = c;
    }
    const tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);           // Blender UVs: v = 0 is the bottom row
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.SRGB8_ALPHA8, gl.RGBA, gl.UNSIGNED_BYTE, src);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    if (this.aniso) gl.texParameterf(gl.TEXTURE_2D, this.aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, this.caps.maxAniso));
    return tex;
  }

  // ========================================================================================= GL setup

  _initGL() {
    const c = this.canvas;
    if (!c || typeof c.getContext !== 'function') throw new Error('no canvas');
    if (c.tabIndex < 0) c.tabIndex = 0;
    if (!c.style.touchAction) c.style.touchAction = 'none';
    const gl = c.getContext('webgl2', { antialias: false, alpha: false, depth: false, stencil: false,
      premultipliedAlpha: true, preserveDrawingBuffer: false, powerPreference: 'high-performance' });
    if (!gl) throw new Error('WebGL2 is turned off or not supported in this browser');
    this.gl = gl;
    this._initResources();
  }

  _initResources() {
    const gl = this.gl;
    const cbf = gl.getExtension('EXT_color_buffer_float');
    this.aniso = gl.getExtension('EXT_texture_filter_anisotropic');
    const ps = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE);
    this.caps = { maxTex: gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096, maxPoint: ps && ps[1] > 1 ? ps[1] : 64,
      maxAniso: this.aniso ? gl.getParameter(this.aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT) || 1 : 1 };
    this.hdr = !!cbf;
    let renderer = '';
    try {
      const dbg = gl.getExtension('WEBGL_debug_renderer_info');
      renderer = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    } catch (_) { renderer = ''; }
    this.renderer = String(renderer || 'WebGL2').replace(/^ANGLE \(|\)$/g, '');
    this._buildPrograms();
    this.T = null;
    this.emptyVAO = gl.createVertexArray();
    // instanced segments (icons, loading boxes, cut border): a = attribute 0, b = attribute 1
    this.segBuf = gl.createBuffer();
    this.segVAO = gl.createVertexArray();
    gl.bindVertexArray(this.segVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.segBuf);
    gl.bufferData(gl.ARRAY_BUFFER, 24, gl.STATIC_DRAW);
    for (const loc of [0, 1]) {
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 24, loc * 12);
      gl.vertexAttribDivisor(loc, 1);
    }
    this.boxBuf = gl.createBuffer();          // a unit cube's 12 edges
    const e = [];
    for (let a = 0; a < 3; a++) {
      const b = (a + 1) % 3, c2 = (a + 2) % 3;
      for (const [u, v] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
        const p = [0, 0, 0], q = [0, 0, 0];
        p[b] = q[b] = u; p[c2] = q[c2] = v; q[a] = 1;
        e.push(...p, ...q);
      }
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, this.boxBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(e), gl.STATIC_DRAW);
    this.dynBuf = gl.createBuffer();          // small per-frame geometry (cut plane fill)
    this.dynVAO = gl.createVertexArray();
    gl.bindVertexArray(this.dynVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.dynBuf);
    gl.bufferData(gl.ARRAY_BUFFER, 4096, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
    this.uiBuf = gl.createBuffer();
    this.uiVAO = gl.createVertexArray();
    gl.bindVertexArray(this.uiVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.uiBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.uiData.byteLength, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 24, 8);
    gl.bindVertexArray(null);
    // picking: a small target centred on the click; hover reads it back without stalling (a pixel buffer)
    this.pickTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.pickTex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, PICK_N, PICK_N);
    this.pickDepth = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, this.pickDepth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, PICK_N, PICK_N);
    this.pickFB = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.pickFB);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.pickTex, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.pickDepth);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.pickPBO = gl.createBuffer();
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pickPBO);
    gl.bufferData(gl.PIXEL_PACK_BUFFER, PICK_N * PICK_N * 4, gl.STREAM_READ);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    this.iconCount = 0;
  }

  _buildPrograms() {
    const gl = this.gl;
    const head = GLSL_HEAD + (this.hdr ? '#define HDR 1\n' : '') + GLSL_COLOR;
    const mk = (vs, fs, flat, samplers) => {
      const d = flat ? '#define FLAT 1\n' : '';
      return linkProgram(gl, head + d + vs, head + d + fs, samplers);
    };
    if (this.P) for (const P of Object.values(this.P)) gl.deleteProgram(P.p);
    this.P = {
      mesh: mk(MESH_VS, MESH_FS, false, { u_tex: 0 }),
      meshFlat: mk(MESH_VS, FLAT_FS, true),
      point: mk(POINT_VS, POINT_FS, false),
      pointFlat: mk(POINT_VS, POINT_FS, true),
      splat: mk(SPLAT_VS, SPLAT_FS, false, { u_data: 1 }),
      splatFlat: mk(SPLAT_VS, SPLAT_FS, true, { u_data: 1 }),
      splatMask: mk(SPLAT_VS, '#define MASK 1\n' + SPLAT_FS, true, { u_data: 1, u_depth: 2 }),
      line: mk(LINE_VS, LINE_FS, false),
      lineFlat: mk(LINE_VS, LINE_FS, true),
      sprite: mk(SPRITE_VS, SPRITE_FS, false),
      spriteFlat: mk(SPRITE_VS, SPRITE_FS, true),
      simple: mk(SIMPLE_VS, FLAT_FS, false),
      grid: mk(FULL_VS, GRID_FS, false),
      tonemap: mk(FULL_VS, TONEMAP_FS, false, { u_hdr: 0 }),
      final: mk(FULL_VS, FINAL_FS, false, { u_ldr: 0, u_mask: 1 }),
      ui: mk(UI_VS, UI_FS, false),
    };
  }

  _samplesFor(fmt) {
    try {
      const a = this.gl.getInternalformatParameter(this.gl.RENDERBUFFER, fmt, this.gl.SAMPLES);
      return a ? Array.from(a) : [];
    } catch (_) { return []; }
  }

  // render targets for a W x H canvas: tries 4x, 2x, then no multisampling; drops to LDR if float fails
  _allocTargets(W, H) {
    const gl = this.gl;
    this._freeTargets();
    const want = W * H <= 3.2e6 ? 4 : W * H <= 9e6 ? 2 : 0;
    for (let attempt = 0; attempt < 2; attempt++) {
      const colorFmt = this.hdr ? gl.RGBA16F : gl.RGBA8;
      const ok = new Set([0]);
      const sc = this._samplesFor(colorFmt), s8 = this._samplesFor(gl.RGBA8), sd = this._samplesFor(gl.DEPTH_COMPONENT24);
      for (const s of [4, 2]) if (s <= want && sc.some((x) => x >= s) && s8.some((x) => x >= s) && sd.some((x) => x >= s)) ok.add(s);
      for (const s of [4, 2, 0]) {
        if (!ok.has(s)) continue;
        const T = this._makeTargets(W, H, s, colorFmt);
        if (T) { this.T = T; this._updateGLInfo(); return true; }
      }
      if (!this.hdr) break;
      this.hdr = false;                      // float targets did not work here: tone map in the shaders
      this._buildPrograms();
    }
    this.T = null;
    return false;
  }

  _makeTargets(W, H, s, colorFmt) {
    const gl = this.gl;
    const T = { W, H, s, rbs: [], texs: [], fbs: [] };
    const rb = (fmt) => {
      const r = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, r);
      if (s > 0) gl.renderbufferStorageMultisample(gl.RENDERBUFFER, s, fmt, W, H);
      else gl.renderbufferStorage(gl.RENDERBUFFER, fmt, W, H);
      T.rbs.push(r);
      return r;
    };
    const tex = (fmt, filter) => {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texStorage2D(gl.TEXTURE_2D, 1, fmt, W, H);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      T.texs.push(t);
      return t;
    };
    const fb = (color, depth, colorIsTex, depthIsTex) => {
      const f = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, f);
      if (colorIsTex) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, color, 0);
      else gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, color);
      if (depth) {
        if (depthIsTex) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, depth, 0);
        else gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
      }
      T.fbs.push(f);
      return gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE ? f : null;
    };
    try {
      T.colorRB = rb(colorFmt);
      T.depthRB = rb(gl.DEPTH_COMPONENT24);
      T.maskRB = rb(gl.RGBA8);
      if (s > 0) {                          // every attachment must really have the same sample count
        const counts = T.rbs.map((r) => { gl.bindRenderbuffer(gl.RENDERBUFFER, r); return gl.getRenderbufferParameter(gl.RENDERBUFFER, gl.RENDERBUFFER_SAMPLES); });
        if (counts.some((c) => c !== counts[0])) throw new Error('sample counts differ');
        T.s = counts[0];
      }
      T.sceneFB = fb(T.colorRB, T.depthRB);
      T.maskFB = fb(T.maskRB, T.depthRB);
      if (this.hdr) { T.hdrTex = tex(gl.RGBA16F, gl.NEAREST); T.hdrFB = fb(T.hdrTex, null, true); }
      T.ldrTex = tex(gl.RGBA8, gl.NEAREST);
      T.depthTex = tex(gl.DEPTH_COMPONENT24, gl.NEAREST);
      T.ldrFB = fb(T.ldrTex, T.depthTex, true, true);
      T.maskTex = tex(gl.RGBA8, gl.LINEAR);
      T.maskResFB = fb(T.maskTex, null, true);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      if (!T.sceneFB || !T.maskFB || !T.ldrFB || !T.maskResFB || (this.hdr && !T.hdrFB)) throw new Error('incomplete');
      return T;
    } catch (_) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      this._freeTargets(T);
      return null;
    }
  }

  _freeTargets(T = this.T) {
    if (!T) return;
    const gl = this.gl;
    for (const f of T.fbs) gl.deleteFramebuffer(f);
    for (const r of T.rbs) gl.deleteRenderbuffer(r);
    for (const t of T.texs) gl.deleteTexture(t);
    if (T === this.T) this.T = null;
  }

  _updateGLInfo() {
    const T = this.T;
    this.glInfo = `WebGL2 · ${this.renderer} · ${this.hdr ? 'HDR' : 'LDR'} · ${T && T.s ? `MSAA ${T.s}x` : 'no MSAA'}`;
  }

  // ======================================================================================== geometry

  // CPU side of a blob: checks, derived data (wireframe edges come later, on demand)
  _prepare(entry, rec) {
    const { arrays: A, sizes: S, header: h } = entry.parsed;
    const pos = A.positions;
    if (!pos || S.positions !== 3) {
      if (Object.keys(A).length === 0) { entry.n = 0; entry.indexCount = 0; entry.empty = true; return; }
      throw new Error('no positions');
    }
    const n = pos.length / 3;
    entry.n = n;
    entry.pos = pos;
    if (entry.kind === 'mesh') {
      const idx = A.indices;
      if (!idx) throw new Error('a mesh blob without indices');
      entry.indexCount = idx.length - (idx.length % 3);
      entry.hasNormals = !!(A.normals && S.normals === 3 && A.normals.length === pos.length);
      entry.hasColors = !!(A.colors && S.colors === 4 && A.colors.length === n * 4);
      entry.hasUV = !!(A.uvs && S.uvs === 2 && A.uvs.length === n * 2);
      // a rigged mesh whose bind pose is not its rest pose (fitted bones): the mesh as bound, which the rig tools
      // show and paint on; the vertices themselves are its rest pose, what Look shows and Save writes
      entry.bindP = A.bind_positions && S.bind_positions === 3 && A.bind_positions.length === pos.length ? A.bind_positions : null;
      entry.bindN = entry.bindP && A.bind_normals && S.bind_normals === 3 && A.bind_normals.length === pos.length ? A.bind_normals : null;
      entry.smooth = h.smooth !== false;
      const names = rec ? rec.materials : [];
      const groups = Array.isArray(h.groups) && h.groups.length ? h.groups : [{ start: 0, count: entry.indexCount, material: null }];
      entry.groups = [];
      for (const g of groups) {
        let start = Math.max(0, num(g.start, 0) | 0), count = Math.max(0, num(g.count, 0) | 0);
        start -= start % 3;
        count = Math.min(count - (count % 3), entry.indexCount - start);
        if (count <= 0) continue;
        const material = typeof g.material === 'string' ? g.material : null;
        entry.groups.push({ start, count, material, slot: material != null ? names.indexOf(material) : -1 });
      }
    } else if (entry.kind === 'points') {
      if (!A.colors || A.colors.length !== n * 4) throw new Error('point colours do not match the points');
      entry.hasRadii = !!(A.radii && A.radii.length === n);
      entry.pointSize = Math.abs(num(h.point_size, 0.01));
      entry.material = typeof h.material === 'string' ? h.material : null;
      // a cloud without colours of its own (the header's has_colors) shows its material's colour, or Chimera3D's
      // 0.8 grey without one; one with colours shows them (white ones too). An older header: all white = none.
      if (typeof h.has_colors === 'boolean') entry.hasColors = h.has_colors;
      else {
        const c = A.colors;
        let white = true;
        for (let i = 0; i < c.length; i++) if (c[i] !== 255) { white = false; break; }
        entry.hasColors = !white;
      }
    } else if (entry.kind === 'splats') {
      const sc = A.scales, rot = A.rotations, col = A.colors;
      if (!sc || sc.length !== n * 3 || !rot || rot.length !== n * 4 || !col || col.length !== n * 4) {
        throw new Error('splat arrays do not match');
      }
      const maxTex = this.caps ? this.caps.maxTex : 4096;
      let shift = 12;
      while (shift > 0 && 3 * (1 << shift) > maxTex) shift--;
      const rows = Math.ceil(n / (1 << shift));
      if (rows > maxTex) throw new Error(`too many splats (${n}) for this GPU`);
      entry.rowShift = shift;
      entry.texW = 3 * (1 << shift);
      entry.texH = Math.max(1, rows);
      entry.order = new Uint32Array(n);
      for (let i = 0; i < n; i++) entry.order[i] = i;
      entry.sorts = [];                  // draw orders, one per view direction its copies are seen from (_sortSplats)
    }
  }

  // the splat data texture: 3 RGBA32UI texels a splat, position + packed sRGB colour/opacity, then the
  // object-space covariance (6 floats). Built at upload and not kept (a lost context builds it again).
  _packSplats(entry) {
    const A = entry.parsed.arrays, pos = A.positions, sc = A.scales, rot = A.rotations, col = A.colors;
    const n = entry.n, shift = entry.rowShift;
    const data = new Uint32Array(entry.texW * entry.texH * 4);
    const f = new Float32Array(data.buffer);
    for (let i = 0; i < n; i++) {
      const o = (((i >> shift) * entry.texW) + (i & ((1 << shift) - 1)) * 3) * 4;
      f[o] = pos[3 * i]; f[o + 1] = pos[3 * i + 1]; f[o + 2] = pos[3 * i + 2];
      data[o + 3] = (col[4 * i] | (col[4 * i + 1] << 8) | (col[4 * i + 2] << 16) | (col[4 * i + 3] << 24)) >>> 0;
      let w = rot[4 * i], x = rot[4 * i + 1], y = rot[4 * i + 2], z = rot[4 * i + 3];
      const ql = Math.hypot(w, x, y, z) || 1;
      w /= ql; x /= ql; y /= ql; z /= ql;
      const sx = Math.abs(sc[3 * i]), sy = Math.abs(sc[3 * i + 1]), sz = Math.abs(sc[3 * i + 2]);
      // M = R diag(s); Sigma = M M^T
      const m00 = (1 - 2 * (y * y + z * z)) * sx, m01 = 2 * (x * y - z * w) * sy, m02 = 2 * (x * z + y * w) * sz;
      const m10 = 2 * (x * y + z * w) * sx, m11 = (1 - 2 * (x * x + z * z)) * sy, m12 = 2 * (y * z - x * w) * sz;
      const m20 = 2 * (x * z - y * w) * sx, m21 = 2 * (y * z + x * w) * sy, m22 = (1 - 2 * (x * x + y * y)) * sz;
      f[o + 4] = m00 * m00 + m01 * m01 + m02 * m02;
      f[o + 5] = m00 * m10 + m01 * m11 + m02 * m12;
      f[o + 6] = m00 * m20 + m01 * m21 + m02 * m22;
      f[o + 7] = m10 * m10 + m11 * m11 + m12 * m12;
      f[o + 8] = m10 * m20 + m11 * m21 + m12 * m22;
      f[o + 9] = m20 * m20 + m21 * m21 + m22 * m22;
    }
    return data;
  }

  _upload(entry) {
    const gl = this.gl, A = entry.parsed.arrays;
    entry.gl = { bufs: [], tex: null, vao: null, edgeVAO: null, edgeBuf: null };
    if (entry.empty) return;
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const attr = (loc, data, size, type, normalized) => {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, type, normalized, 0, 0);
      entry.gl.bufs.push(b);
      return b;
    };
    if (entry.kind === 'mesh') {
      entry.gl.posBuf = attr(0, A.positions, 3, gl.FLOAT, false);
      if (entry.hasNormals) entry.gl.nrmBuf = attr(1, A.normals, 3, gl.FLOAT, false);
      if (entry.hasColors) entry.gl.colBuf = attr(2, A.colors, 4, gl.UNSIGNED_BYTE, true);
      entry.rigSig = 'stored';
      entry.rigHeat = null;
      if (entry.hasUV) attr(3, A.uvs, 2, gl.FLOAT, false);
      const ib = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, entry.indexCount === A.indices.length ? A.indices : A.indices.subarray(0, entry.indexCount), gl.STATIC_DRAW);
      entry.gl.bufs.push(ib);
    } else if (entry.kind === 'points') {
      attr(0, A.positions, 3, gl.FLOAT, false);
      attr(2, A.colors, 4, gl.UNSIGNED_BYTE, true);
      if (entry.hasRadii) attr(4, A.radii, 1, gl.FLOAT, false);
    } else if (entry.kind === 'splats') {
      const ob = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, ob);
      gl.bufferData(gl.ARRAY_BUFFER, entry.order, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(5);
      gl.vertexAttribIPointer(5, 1, gl.UNSIGNED_INT, 0, 0);
      gl.vertexAttribDivisor(5, 1);
      entry.gl.bufs.push(ob);
      entry.gl.orderBuf = ob;
      const t = gl.createTexture();
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32UI, entry.texW, entry.texH);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, entry.texW, entry.texH, gl.RGBA_INTEGER, gl.UNSIGNED_INT, this._packSplats(entry));
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.activeTexture(gl.TEXTURE0);
      entry.gl.tex = t;
      entry.sorts = [];                  // (the order buffers of a lost context are gone with it)
    }
    gl.bindVertexArray(null);
    entry.gl.vao = vao;
  }

  // wireframe edges, built the first time the wireframe is shown (3 per triangle, shared ones twice)
  _edges(entry) {
    if (entry.gl.edgeVAO || !entry.gl.posBuf) return entry.gl.edgeVAO;
    const gl = this.gl, idx = entry.parsed.arrays.indices, nt = entry.indexCount / 3;
    const e = new Uint32Array(nt * 6);
    for (let t = 0, o = 0; t < nt; t++, o += 6) {
      const a = idx[3 * t], b = idx[3 * t + 1], c = idx[3 * t + 2];
      e[o] = a; e[o + 1] = b; e[o + 2] = b; e[o + 3] = c; e[o + 4] = c; e[o + 5] = a;
    }
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, entry.gl.posBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    const eb = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, eb);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, e, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    entry.gl.edgeVAO = vao;
    entry.gl.edgeBuf = eb;
    entry.edgeCount = e.length;
    return vao;
  }

  _freeEntry(entry) {
    const gl = this.gl, g = entry.gl;
    const sorts = entry.sorts || [];
    entry.sorts = [];
    if (!g || !gl || gl.isContextLost()) { entry.gl = null; return; }
    for (const o of sorts) if (!o.base) { gl.deleteBuffer(o.buf); gl.deleteVertexArray(o.vao); }
    for (const b of g.bufs) gl.deleteBuffer(b);
    if (g.edgeBuf) gl.deleteBuffer(g.edgeBuf);
    if (g.vao) gl.deleteVertexArray(g.vao);
    if (g.edgeVAO) gl.deleteVertexArray(g.edgeVAO);
    if (g.tex) gl.deleteTexture(g.tex);
    entry.gl = null;
  }

  // geometry nothing uses any more stays a while (undo/redo brings it back), oldest dropped beyond a budget
  _sweepGeometry() {
    const used = new Set(this.objs.map((r) => r.key).filter(Boolean));
    const now = performance.now();
    const unused = [];
    for (const e of this.geo.values()) {
      if (used.has(e.key)) e.unusedSince = 0;
      else { if (!e.unusedSince) e.unusedSince = now; unused.push(e); }
    }
    unused.sort((a, b) => b.unusedSince - a.unusedSince);
    let total = 0;
    for (const e of unused) {
      total += e.bytes;
      if (total > KEEP_UNUSED_BYTES) { this._freeEntry(e); this.geo.delete(e.key); }
    }
    for (const k of [...this.broken.keys()]) if (!used.has(k)) this.broken.delete(k);
  }

  // =========================================================================================== icons

  // light, camera and empty icons as object-space segments in one buffer
  _buildIcons() {
    const segs = [];
    const line = (a, b) => segs.push(a[0], a[1], a[2], b[0], b[1], b[2]);
    const circle = (r, z, n = 32) => {
      for (let i = 0; i < n; i++) {
        const a0 = (i / n) * 2 * Math.PI, a1 = ((i + 1) / n) * 2 * Math.PI;
        line([r * Math.cos(a0), r * Math.sin(a0), z], [r * Math.cos(a1), r * Math.sin(a1), z]);
      }
    };
    for (const rec of this.objs) {
      rec.icon = null;
      if (rec.kind !== 'light' && rec.kind !== 'camera' && rec.kind !== 'empty') continue;
      const start = segs.length / 6;
      let style = -1;
      if (rec.kind === 'light') {
        const L = rec.light || {};
        const kind = String(L.kind || 'point');
        style = { point: 0, sun: 1, spot: 2, area: 3 }[kind] ?? 0;
        if (kind === 'sun') line([0, 0, 0], [0, 0, -1.2]);
        else if (kind === 'spot') {
          const d = 0.9, r = Math.min(d * Math.tan((clamp(num(L.spot_angle, 45), 1, 170) / 2) * DEG), 2.5);
          circle(r, -d);
          for (let i = 0; i < 4; i++) line([0, 0, 0], [r * Math.cos(i * Math.PI / 2), r * Math.sin(i * Math.PI / 2), -d]);
        } else if (kind === 'area') {
          const h = Math.max(num(L.size, 0.25), 0.02) / 2;
          line([-h, -h, 0], [h, -h, 0]); line([h, -h, 0], [h, h, 0]); line([h, h, 0], [-h, h, 0]); line([-h, h, 0], [-h, -h, 0]);
          line([0, 0, 0], [0, 0, -0.6]);
        }
      } else if (rec.kind === 'camera') {
        const C = rec.camera || {};
        const lens = num(C.lens_mm, 50) > 0 ? num(C.lens_mm, 50) : 50, sensor = num(C.sensor_mm, 36) > 0 ? num(C.sensor_mm, 36) : 36;
        const d = 1, hw = (d * sensor) / (2 * lens), hh = hw / (this.resolution[0] / this.resolution[1]);
        const c = [[-hw, -hh, -d], [hw, -hh, -d], [hw, hh, -d], [-hw, hh, -d]];
        for (let i = 0; i < 4; i++) { line([0, 0, 0], c[i]); line(c[i], c[(i + 1) % 4]); }
        const t0 = [-hw * 0.6, hh * 1.1, -d], t1 = [0, hh * 1.6, -d], t2 = [hw * 0.6, hh * 1.1, -d];
        line(t0, t1); line(t1, t2); line(t2, t0);
      } else {
        line([-0.5, 0, 0], [0.5, 0, 0]); line([0, -0.5, 0], [0, 0.5, 0]); line([0, 0, -0.5], [0, 0, 0.5]);
      }
      rec.icon = { start, count: segs.length / 6 - start, style };
    }
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.segBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(segs.length ? segs : [0, 0, 0, 0, 0, 0]), gl.STATIC_DRAW);
    this.iconCount = segs.length / 6;
  }

  _iconShown(rec) {
    if (!rec.visible || !rec.icon) return false;
    if (rec.kind === 'light') return this.opts.showLights;
    if (rec.kind === 'camera') return this.opts.showCameras;
    return true;
  }

  // ========================================================================================== camera

  _fovs(aspect) {
    const c = this.cam;
    if (c.fovX != null) {                    // a scene camera: the sensor spans the width (Chimera3D/Blender)
      const fx = c.fovX * DEG;
      return [fx, 2 * Math.atan(Math.tan(fx / 2) / aspect)];
    }
    const f = VIEW_FOV * DEG;
    if (aspect >= 1) return [f, 2 * Math.atan(Math.tan(f / 2) / aspect)];
    return [2 * Math.atan(Math.tan(f / 2) * aspect), f];
  }

  _updateCamera() {
    const c = this.cam, W = this.W || 1, H = this.H || 1, aspect = W / H;
    const [fx, fy] = this._fovs(aspect);
    this.fovY = fy;
    this.fovX = fx;
    const yaw = c.yaw * DEG, pitch = clamp(c.pitch, -90, 90) * DEG;
    const cp = Math.cos(pitch), sp = Math.sin(pitch), cy = Math.cos(yaw), sy = Math.sin(yaw);
    const back = [sy * cp, -cy * cp, sp];
    // straight up or down: keep the turn's own up (Blender's top view has +Y up at yaw 0)
    const up = Math.abs(cp) < 1e-9 ? (sp > 0 ? [-sy, cy, 0] : [sy, -cy, 0]) : [0, 0, 1];
    const sb = this.sceneBounds || this._boundsOf(null);
    const sc = sb ? v3.scale(v3.add(sb[0], sb[1]), 0.5) : c.target;
    const sr = sb ? Math.max(v3.dist(sb[0], sb[1]) / 2, 1e-3) : 1;
    let eye;
    if (c.ortho) {
      const hh = c.dist * Math.tan(fy / 2), hw = hh * aspect;
      const reach = v3.dist(c.target, sc) + sr * 2 + c.dist;
      eye = v3.add(c.target, v3.scale(back, reach));
      mLookAt(this.view, eye, c.target, up);
      mOrtho(this.proj, -hw, hw, -hh, hh, reach * 1e-4, reach * 2 + sr * 2);
      this.halfH = hh;
      this.pxPerUnit = H / 2 / hh;
    } else {
      eye = v3.add(c.target, v3.scale(back, c.dist));
      mLookAt(this.view, eye, c.target, up);
      const fade = this._gridFade();
      const far = Math.max(v3.dist(eye, sc) + sr * 2, c.dist * 10, fade * 1.2);
      const near = Math.max(c.dist * 0.002, far * 2e-6, 1e-6);
      mPersp(this.proj, fy, aspect, near, far);
      this.pxPerUnit = H / 2 / Math.tan(fy / 2);
    }
    this.eye = eye;
    const v = this.view;
    this.basis = { right: [v[0], v[4], v[8]], up: [v[1], v[5], v[9]], back: [v[2], v[6], v[10]] };
    mMul(this.viewProj, this.proj, this.view);
    if (!mInvert(this.invViewProj, this.viewProj)) mIdent(this.invViewProj);
    for (let i = 0; i < 16; i++) {
      this.proj32[i] = this.proj[i];
      this.viewProj32[i] = this.viewProj[i];
      this.invViewProj32[i] = this.invViewProj[i];
    }
    this.upView32[0] = v[2]; this.upView32[1] = v[6]; this.upView32[2] = v[10];   // world +Z in view space
    this.frameNo++;
  }

  _gridFade() {
    const sb = this.sceneBounds;
    const sr = sb ? v3.dist(sb[0], sb[1]) / 2 : 1;
    return Math.max(this.cam.dist * 12, sr * 4, 4);
  }

  // fit a world box as seen from where the camera looks (or will look, at the end of a view change)
  _frameBox(box, animate) {
    if (!box) return;
    const center = v3.scale(v3.add(box[0], box[1]), 0.5);
    const ext = v3.sub(box[1], box[0]);
    const tiny = Math.max(ext[0], ext[1], ext[2]) < 1e-6;
    const half = tiny ? [1.2, 1.2, 1.2] : v3.scale(ext, 0.5);   // a light or an empty: a little room around it
    const g = this.tween ? this.tween.goal : this.cam;
    const yaw = g.yaw * DEG, pitch = clamp(g.pitch, -90, 90) * DEG;
    const back = [Math.sin(yaw) * Math.cos(pitch), -Math.cos(yaw) * Math.cos(pitch), Math.sin(pitch)];
    const up0 = Math.abs(Math.cos(pitch)) < 1e-9 ? [-Math.sin(yaw) * Math.sign(pitch), Math.cos(yaw) * Math.sign(pitch), 0] : [0, 0, 1];
    const right = v3.norm(v3.cross(up0, back)), up = v3.cross(back, right);
    // the box's half sizes across the view, up the view and along it
    const across = (d) => Math.abs(d[0]) * half[0] + Math.abs(d[1]) * half[1] + Math.abs(d[2]) * half[2];
    const hw = Math.max(across(right), 1e-4) * 1.1, hh = Math.max(across(up), 1e-4) * 1.1, hd = across(back);
    const aspect = (this.W || 16) / (this.H || 9);
    const [fx, fy] = this._fovs(aspect);
    let dist;
    if (this.cam.ortho) dist = Math.max(hh, hw / aspect) / Math.tan(fy / 2);   // the visible height there
    else dist = Math.max(hw / Math.tan(fx / 2), hh / Math.tan(fy / 2)) + hd;   // the near face fits
    dist = clamp(dist, 1e-3, 1e7);
    if (animate) this._tweenTo({ target: center, dist });
    else { this.cam.target = center; this.cam.dist = dist; this.requestRender(); }
  }

  _cameraView() {
    let rec = this.activeCamera ? this.byName.get(this.activeCamera) : null;
    if (!rec || rec.kind !== 'camera') rec = this.objs.find((r) => r.kind === 'camera');
    if (!rec) return this.setView('three-quarter');
    const m = rec.world;
    const eye = [m[12], m[13], m[14]];
    const back = v3.norm([m[8], m[9], m[10]]);
    const sb = this.sceneBounds;
    const toScene = sb ? v3.dist(eye, v3.scale(v3.add(sb[0], sb[1]), 0.5)) : 5;
    const dist = Math.max(toScene, 0.5);
    const target = v3.sub(eye, v3.scale(back, dist));
    const pitch = Math.asin(clamp(back[2], -1, 1)) / DEG;
    const yaw = Math.atan2(back[0], -back[1]) / DEG;
    const fov = num(rec.camera && rec.camera.fov_deg, 39.6);
    this._tweenTo({ target, dist, yaw, pitch, fovX: fov });
  }

  _tweenTo(to) {
    const c = this.cam;
    const from = { target: c.target.slice(), dist: c.dist, yaw: c.yaw, pitch: c.pitch };
    const g = this.tween ? this.tween.goal : c;      // a view change then a frame: both happen
    const goal = { target: to.target || g.target.slice(), dist: to.dist || g.dist, yaw: to.yaw ?? g.yaw, pitch: to.pitch ?? g.pitch };
    goal.yaw = from.yaw + ((((goal.yaw - from.yaw) % 360) + 540) % 360) - 180;   // the short way round
    if ('fovX' in to) c.fovX = to.fovX;
    this.tween = { from, goal, t0: performance.now(), dur: 220 };
    this.camTouched = true;
    this.requestRender();
  }

  _stepTween(now) {
    const t = this.tween;
    if (!t) return;
    let k = clamp((now - t.t0) / t.dur, 0, 1);
    const e = 1 - Math.pow(1 - k, 3);
    const c = this.cam;
    c.target = v3.lerp(t.from.target, t.goal.target, e);
    c.dist = Math.exp(Math.log(t.from.dist) + (Math.log(t.goal.dist) - Math.log(t.from.dist)) * e);
    c.yaw = t.from.yaw + (t.goal.yaw - t.from.yaw) * e;
    c.pitch = t.from.pitch + (t.goal.pitch - t.from.pitch) * e;
    if (k >= 1) { this.tween = null; c.yaw = ((c.yaw % 360) + 540) % 360 - 180; }
    else this.requestRender();
  }

  _userCamera() {
    this.tween = null;
    this.camTouched = true;
    if (this.cam.fovX != null) this.cam.fovX = null;   // leaving a camera's view: the viewport lens again
  }

  _orbit(dx, dy) {
    this._userCamera();
    this.cam.yaw -= dx * 0.4;
    this.cam.pitch = clamp(this.cam.pitch + dy * 0.4, -90, 90);
    this.requestRender();
  }

  _pan(dx, dy) {
    this._userCamera();
    if (this.W) this._updateCamera();         // several events can come between two frames
    const k = this._worldPerPx(this.cam.target);
    const { right, up } = this.basis;
    this.cam.target = v3.add(this.cam.target, v3.add(v3.scale(right, -dx * k), v3.scale(up, dy * k)));
    this.requestRender();
  }

  // closer (f < 1) or farther, keeping the point under the cursor where it is
  _dolly(f, x, y) {
    this._userCamera();
    if (this.W) this._updateCamera();
    const c = this.cam;
    const nd = clamp(c.dist * f, 1e-4, 1e7), k = nd / c.dist;
    if (x != null) {
      const ray = this._ray(x, y);
      const P = ray && rayPlane(ray, c.target, this.basis.back);
      if (P) c.target = v3.add(P, v3.scale(v3.sub(c.target, P), k));
    }
    c.dist = nd;
    this.requestRender();
  }

  // a world ray through a canvas point (CSS px)
  _ray(x, y) {
    if (!this.cssW) return null;
    return rayFromNdc(this.invViewProj, (x / this.cssW) * 2 - 1, 1 - (y / this.cssH) * 2);
  }

  // world point -> [x, y] CSS px and the clip w (<= 0: behind the camera)
  _project(p) {
    const m = this.viewProj;
    const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    const x = (m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) / w;
    const y = (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) / w;
    return [(x * 0.5 + 0.5) * this.cssW, (0.5 - y * 0.5) * this.cssH, w];
  }

  _worldPerPx(p) {
    if (this.cam.ortho) return (2 * this.halfH) / (this.cssH || 1);
    const d = Math.max(v3.dot(v3.sub(p, this.eye), v3.scale(this.basis.back, -1)), 1e-6);
    return (2 * d * Math.tan(this.fovY / 2)) / (this.cssH || 1);
  }

  // ========================================================================================== lights

  _updateLights() {
    const L = this.L, w = this.world, v = this.view;
    let n = 0;
    if (this.opts.sceneLights) {
      const found = [];
      for (const rec of this.objs) {
        if (rec.kind !== 'light' || !rec.visible || !rec.light) continue;
        const d = rec.light, power = num(d.power, 0);
        const col = Array.isArray(d.color) ? d.color.map((x) => Math.max(0, num(x, 1))) : [1, 1, 1];
        if (power <= 0 || Math.max(...col) <= 0) continue;
        const m = this._drawWorld(rec);
        const z = v3.norm([m[8], m[9], m[10]]);
        let kind = String(d.kind || 'point');
        if (!['sun', 'point', 'spot', 'area'].includes(kind)) kind = 'point';
        const size = Math.max(0, num(d.size, 0.25));
        const lt = { kind: { sun: 0, point: 1, spot: 2, area: 3 }[kind], pos: [m[12], m[13], m[14]],
          dir: kind === 'sun' ? z : v3.scale(z, -1), col: col.map((x) => x * power),
          radius: kind === 'area' ? size : size * 0.5, cosHalf: -1, spread: 1e6 };
        if (kind === 'spot') {
          const half = (clamp(num(d.spot_angle, 45), 0.5, 179) * DEG) / 2;
          lt.cosHalf = Math.cos(half);
          const s = (1 - lt.cosHalf) * clamp(num(d.spot_blend, 0.15), 0, 1);
          lt.spread = s > 1e-6 ? 1 / s : 1e6;
        }
        found.push(lt);
      }
      if (found.length > MAX_LIGHTS) {      // the strongest at the scene's centre, as Chimera3D picks its key
        const sb = this.sceneBounds, c = sb ? v3.scale(v3.add(sb[0], sb[1]), 0.5) : [0, 0, 0];
        const score = (lt) => {
          const lum = 0.2126 * lt.col[0] + 0.7152 * lt.col[1] + 0.0722 * lt.col[2];
          return lt.kind === 0 ? lum : lum / Math.max(v3.dot(v3.sub(lt.pos, c), v3.sub(lt.pos, c)), 1e-6);
        };
        found.sort((a, b) => score(b) - score(a));
        found.length = MAX_LIGHTS;
      }
      for (const lt of found) {
        const p = lt.pos;
        L.pos[n * 4] = v[0] * p[0] + v[4] * p[1] + v[8] * p[2] + v[12];
        L.pos[n * 4 + 1] = v[1] * p[0] + v[5] * p[1] + v[9] * p[2] + v[13];
        L.pos[n * 4 + 2] = v[2] * p[0] + v[6] * p[1] + v[10] * p[2] + v[14];
        L.pos[n * 4 + 3] = lt.kind;
        const d = lt.dir;
        L.dir[n * 4] = v[0] * d[0] + v[4] * d[1] + v[8] * d[2];
        L.dir[n * 4 + 1] = v[1] * d[0] + v[5] * d[1] + v[9] * d[2];
        L.dir[n * 4 + 2] = v[2] * d[0] + v[6] * d[1] + v[10] * d[2];
        L.dir[n * 4 + 3] = lt.cosHalf;
        L.col[n * 4] = lt.col[0]; L.col[n * 4 + 1] = lt.col[1]; L.col[n * 4 + 2] = lt.col[2]; L.col[n * 4 + 3] = lt.radius;
        L.spread[n] = lt.spread;
        n++;
      }
    }
    if (n > 0) {
      L.source = 'scene';
      for (let i = 0; i < 3; i++) {
        L.ambSky[i] = w[i]; L.ambGround[i] = w[i];
        L.envZ[i] = [0.95, 0.97, 1.0][i] * 0.45 + w[i];
        L.envH[i] = [0.52, 0.52, 0.53][i] * 0.45 + w[i];
        L.envG[i] = [0.09, 0.085, 0.08][i] * 0.45 + w[i];
      }
    } else {
      // Chimera3D's studio rig: key, fill and rim suns placed relative to the camera (so: fixed in view space)
      L.source = 'studio';
      const rig = [[[-0.55, 0.62, 0.56], [1.0, 0.98, 0.95], 2.6], [[0.78, 0.12, 0.62], [0.9, 0.95, 1.0], 0.55],
        [[0.22, 0.52, -0.82], [1, 1, 1], 1.6]];
      for (const [d, col, k] of rig) {
        const u = v3.norm(d);
        L.pos.fill(0, n * 4, n * 4 + 4);
        L.dir[n * 4] = u[0]; L.dir[n * 4 + 1] = u[1]; L.dir[n * 4 + 2] = u[2]; L.dir[n * 4 + 3] = -1;
        L.col[n * 4] = col[0] * k; L.col[n * 4 + 1] = col[1] * k; L.col[n * 4 + 2] = col[2] * k; L.col[n * 4 + 3] = 0;
        L.spread[n] = 1e6;
        n++;
      }
      for (let i = 0; i < 3; i++) {
        L.ambSky[i] = [0.09, 0.094, 0.1][i] + w[i];
        L.ambGround[i] = [0.04, 0.036, 0.032][i] + w[i];
        L.envZ[i] = [0.95, 0.97, 1.0][i] + w[i];
        L.envH[i] = [0.52, 0.52, 0.53][i] + w[i];
        L.envG[i] = [0.09, 0.085, 0.08][i] + w[i];
      }
    }
    L.n = n;
  }

  // =========================================================================================== frame

  _resize() {
    const r = this.canvas.getBoundingClientRect();
    const cw = r.width, ch = r.height;
    if (!(cw >= 1 && ch >= 1)) return false;
    let dpr = window.devicePixelRatio || 1;
    if (cw * ch * dpr * dpr > MAX_DEVICE_PIXELS) dpr = Math.sqrt(MAX_DEVICE_PIXELS / (cw * ch));
    const W = Math.max(1, Math.round(cw * dpr)), H = Math.max(1, Math.round(ch * dpr));
    this.cssW = cw; this.cssH = ch; this.cssLeft = r.left; this.cssTop = r.top;
    if (this.canvas.width !== W) this.canvas.width = W;
    if (this.canvas.height !== H) this.canvas.height = H;
    this.W = W; this.H = H;
    this.px = W / cw;                       // device px per CSS px
    if (!this.T || this.T.W !== W || this.T.H !== H) {
      if (!this._allocTargets(W, H)) {
        this._message('The 3D view could not make its drawing buffers (the GPU may be out of memory).');
        return false;
      }
    }
    return true;
  }

  _draw() {
    this.raf = 0;
    if (!this.ok || this.lost || this.disposed) return;
    const t0 = performance.now();
    try {
      if (!this._resize()) return;
      this._stepTween(t0);
      this._updateCamera();
      this._updateLights();
      const animating = this._rigUpdate(t0);
      this._drawFrame();
      if (animating) this.requestRender();              // (a clip playing: the next frame)
    } catch (e) {
      console.error('Chimera3D Studio viewer: drawing failed', e);
    }
    this.frameMs = performance.now() - t0;
  }

  _drawFrame() {
    const gl = this.gl, T = this.T, W = this.W, H = this.H;
    const c = this.cut;
    if (c && c.plane) {                      // the cut plane in view space, for the tint of the part it removes
      const v = this.view, n = c.normal, p0 = [0, 0, 0];
      p0['xyz'.indexOf(c.axis)] = c.value;
      const nv = [v[0] * n[0] + v[4] * n[1] + v[8] * n[2], v[1] * n[0] + v[5] * n[1] + v[9] * n[2],
        v[2] * n[0] + v[6] * n[1] + v[10] * n[2]];
      const pv = xformPoint(v, p0);
      c.planeView[0] = nv[0]; c.planeView[1] = nv[1]; c.planeView[2] = nv[2];
      c.planeView[3] = -(nv[0] * pv[0] + nv[1] * pv[1] + nv[2] * pv[2]);
    }
    const hasSel = this._drawScene();
    // resolve: colour (and depth, which the display-space layers test against)
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, T.sceneFB);
    if (this.hdr) {
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, T.hdrFB);
      gl.blitFramebuffer(0, 0, W, H, 0, 0, W, H, gl.COLOR_BUFFER_BIT, gl.NEAREST);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, T.ldrFB);
      gl.blitFramebuffer(0, 0, W, H, 0, 0, W, H, gl.DEPTH_BUFFER_BIT, gl.NEAREST);
    } else {
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, T.ldrFB);
      gl.blitFramebuffer(0, 0, W, H, 0, 0, W, H, gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT, gl.NEAREST);
    }
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    if (hasSel) this._drawSplatMask();      // (needs this frame's resolved depth)
    gl.bindFramebuffer(gl.FRAMEBUFFER, T.ldrFB);
    gl.viewport(0, 0, W, H);
    if (this.hdr) {
      gl.disable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.disable(gl.BLEND);
      gl.useProgram(this.P.tonemap.p);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, T.hdrTex);
      gl.bindVertexArray(this.emptyVAO);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    this._drawDisplayLayers();
    // the canvas
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, W, H);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    const P = this.P.final;
    gl.useProgram(P.p);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, T.ldrTex);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, T.maskTex);
    gl.activeTexture(gl.TEXTURE0);
    gl.uniform1i(P.u.u_outline, hasSel ? 1 : 0);
    gl.uniform1f(P.u.u_radius, 2 * this.px);
    gl.uniform2f(P.u.u_size, W, H);
    gl.uniform3fv(P.u.u_selRgb, SEL_RGB);
    gl.uniform3fv(P.u.u_actRgb, ACT_RGB);
    gl.bindVertexArray(this.emptyVAO);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this._drawGizmo();
    gl.bindVertexArray(null);
    this._maybeSortSplats();
  }

  // ---------------------------------------------------------------------------- 1. the scene pass + mask

  _drawScene() {
    const gl = this.gl, T = this.T, W = this.W, H = this.H;
    gl.bindFramebuffer(gl.FRAMEBUFFER, T.sceneFB);
    gl.viewport(0, 0, W, H);
    gl.disable(gl.SCISSOR_TEST);
    gl.colorMask(true, true, true, true);
    gl.depthMask(true);
    // the world colour: scene-linear (tone mapped later, as Chimera3D's background) or already tone mapped
    const w = this.world, d = this.bgDisplay, cl = this.clear4;
    if (this.hdr) { cl[0] = w[0]; cl[1] = w[1]; cl[2] = w[2]; cl[3] = 0; } else { cl[0] = d[0]; cl[1] = d[1]; cl[2] = d[2]; cl[3] = 1; }
    gl.clearBufferfv(gl.COLOR, 0, cl);
    gl.clearBufferfv(gl.DEPTH, 0, this.one1);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.disable(gl.BLEND);
    // opaque surfaces
    const P = this.P.mesh;
    this._meshProgram(P);
    const xray = this.opts.xray;
    const trans = this.transList;
    trans.length = 0;
    for (const rec of this.objs) {
      if (rec.kind !== 'mesh' || !rec.visible || !rec.key) continue;
      const e = this.geo.get(rec.key);
      if (!e || !e.gl || !e.gl.vao) continue;
      let anyTrans = xray;
      if (!xray) {
        this._meshObject(P, rec, e);
        const mats = this._groupMats(rec, e);
        for (let gi = 0; gi < e.groups.length; gi++) {
          const m = mats[gi];
          if (m.transparent) { anyTrans = true; continue; }
          this._meshGroup(P, rec, e, e.groups[gi], m, 0, m.double ? 0 : gl.BACK);
        }
      }
      if (anyTrans) { rec._depth = this._viewDepth(rec); trans.push(rec); }
    }
    // points: opaque discs, antialiased by alpha-to-coverage
    if (T.s > 0) gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE);
    this._drawAllPoints(this.P.point, null);
    gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE);
    // see-through surfaces, back to front; glass: multiply what is behind, then add its own light
    if (trans.length) {
      trans.sort(this.byDepth);
      gl.useProgram(P.p);
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      const both = this.sidesBoth || (this.sidesBoth = [gl.FRONT, gl.BACK]), back = this.sidesBack || (this.sidesBack = [gl.BACK]);
      for (const rec of trans) {
        const e = this.geo.get(rec.key);
        this._meshObject(P, rec, e);
        const mats = this._groupMats(rec, e);
        for (let gi = 0; gi < e.groups.length; gi++) {
          const m = mats[gi], g = e.groups[gi];
          if (!m.transparent && !xray) continue;
          const sides = m.double || xray ? both : back;      // back faces first, then front faces
          for (const cull of sides) {
            if (m.mode === 3) {
              gl.blendFuncSeparate(gl.ZERO, gl.SRC_COLOR, gl.ZERO, gl.ONE);
              this._meshGroup(P, rec, e, g, m, 2, cull);
              gl.blendFuncSeparate(gl.ONE, gl.ONE, gl.ZERO, gl.ONE);
              this._meshGroup(P, rec, e, g, m, 3, cull);
            } else {
              gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE);
              this._meshGroup(P, rec, e, g, m, 1, cull);
            }
          }
        }
      }
      gl.disable(gl.BLEND);
      gl.depthMask(true);
    }
    gl.disable(gl.CULL_FACE);
    return this._drawMask();
  }

  _viewDepth(rec) {
    const v = this.view;
    let p;
    if (rec.bounds) p = [0, 1, 2].map((i) => (rec.bounds[0][i] + rec.bounds[1][i]) / 2);
    else { const m = this._drawWorld(rec); p = [m[12], m[13], m[14]]; }
    if (rec.delta) p = xformPoint(rec.delta, p);
    return v[2] * p[0] + v[6] * p[1] + v[10] * p[2] + v[14];   // view z: more negative = farther
  }

  _meshProgram(P) {
    const gl = this.gl, u = P.u, L = this.L;
    gl.useProgram(P.p);
    gl.uniformMatrix4fv(u.u_proj, false, this.proj32);
    gl.uniformMatrix4fv(u.u_post, false, IDENT32);
    gl.uniform1i(u.u_ortho, this.cam.ortho ? 1 : 0);
    gl.uniform3fv(u.u_upView, this.upView32);
    gl.uniform1i(u.u_nLights, L.n);
    gl.uniform4fv(u.u_lPos, L.pos);
    gl.uniform4fv(u.u_lDir, L.dir);
    gl.uniform4fv(u.u_lCol, L.col);
    gl.uniform1fv(u.u_lSpread, L.spread);
    gl.uniform3fv(u.u_ambSky, L.ambSky);
    gl.uniform3fv(u.u_ambGround, L.ambGround);
    gl.uniform3fv(u.u_envZenith, L.envZ);
    gl.uniform3fv(u.u_envHorizon, L.envH);
    gl.uniform3fv(u.u_envGround, L.envG);
    gl.uniform1f(u.u_alphaMul, this.opts.xray ? XRAY_ALPHA : 1);
  }

  _meshObject(P, rec, e) {
    const gl = this.gl, u = P.u;
    this._mv(rec);
    gl.uniformMatrix4fv(u.u_mv, false, rec.mv32);
    gl.uniformMatrix3fv(u.u_nmv, false, rec.nmv32);
    gl.uniform1i(u.u_flat, e.smooth && rec.smooth ? 0 : 1);
    const det = rec.preview ? rec.pdet : rec.det;
    gl.frontFace(det < 0 ? gl.CW : gl.CCW);
    const c = this.cut;
    if (c && c.name === rec.name && c.plane) {
      gl.uniform4fv(u.u_cutPlane, c.planeView);
      gl.uniform1f(u.u_cutSide, c.keep === 'below' ? -1 : 1);
      gl.uniform1f(u.u_cutBoth, c.keep === 'both' ? 1 : 0);
    } else {
      gl.uniform1f(u.u_cutSide, 0);
    }
    gl.bindVertexArray(e.gl.vao);
  }

  _meshGroup(P, rec, e, g, m, pass, cull) {
    const gl = this.gl, u = P.u;
    if (cull) { gl.enable(gl.CULL_FACE); gl.cullFace(cull); } else gl.disable(gl.CULL_FACE);
    gl.uniform1i(u.u_pass, pass);
    if (e.rigHeat && rec.name === this.rig.name && this.rig.mode === 'weights') {   // the chosen bone's weights
      gl.uniform4fv(u.u_base, this.heatBase || (this.heatBase = new Float32Array([1, 1, 1, 1])));
      gl.uniform1f(u.u_metal, 0);
      gl.uniform1f(u.u_rough, 0.75);
      gl.uniform3fv(u.u_emis, this.zero4.subarray(0, 3));
      gl.uniform1i(u.u_mode, 0);
      gl.uniform1i(u.u_useVC, 1);
      gl.uniform1i(u.u_hasTex, 0);
      gl.drawElements(gl.TRIANGLES, g.count, gl.UNSIGNED_INT, g.start * 4);
      return;
    }
    gl.uniform4fv(u.u_base, m.base);
    gl.uniform1f(u.u_metal, m.metal);
    gl.uniform1f(u.u_rough, m.rough);
    gl.uniform3fv(u.u_emis, m.emis);
    gl.uniform1i(u.u_mode, m.mode);
    gl.uniform1i(u.u_useVC, m.vc && e.hasColors ? 1 : 0);
    const tex = m.tex && e.hasUV ? this._texture(m.tex) : null;
    gl.uniform1i(u.u_hasTex, tex ? 1 : 0);
    if (tex) { gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex); }
    gl.drawElements(gl.TRIANGLES, g.count, gl.UNSIGNED_INT, g.start * 4);
  }

  _pointsUniforms(P, post, minSize = 1) {
    const gl = this.gl, u = P.u;
    gl.useProgram(P.p);
    gl.uniformMatrix4fv(u.u_proj, false, this.proj32);
    gl.uniformMatrix4fv(u.u_post, false, post || IDENT32);
    gl.uniform1f(u.u_pxPerUnit, this.pxPerUnit);
    gl.uniform1i(u.u_ortho, this.cam.ortho ? 1 : 0);
    gl.uniform1f(u.u_maxSize, this.caps.maxPoint);
    gl.uniform1f(u.u_minSize, minSize);
  }

  _drawPointsObject(P, rec, e, color) {
    const gl = this.gl, u = P.u;
    this._mv(rec);
    gl.uniformMatrix4fv(u.u_mv, false, rec.mv32);
    gl.uniform1f(u.u_scale, rec.preview ? rec.pscale : rec.scale);
    let tint = false;
    if (!e.hasColors) {
      // Chimera3D's first_color: the object's first material (the current summary's, not the blob's), its grey
      // 0.8 row when it has none or names one that is not there
      const m = this._material(rec.materials.length ? rec.materials[0] : null, false);
      tint = true;
      this.v3a[0] = clamp(m.base[0], 0, 1); this.v3a[1] = clamp(m.base[1], 0, 1); this.v3a[2] = clamp(m.base[2], 0, 1);
      gl.uniform3fv(u.u_tint, this.v3a);
    }
    gl.uniform1i(u.u_useTint, tint ? 1 : 0);
    if (color) gl.uniform4fv(u.u_color, color);
    gl.bindVertexArray(e.gl.vao);
    if (!e.hasRadii) gl.vertexAttrib1f(4, e.pointSize);
    gl.drawArrays(gl.POINTS, 0, e.n);
  }

  _drawAllPoints(P, post) {
    let first = true;
    for (const rec of this.objs) {
      if (rec.kind !== 'points' || !rec.visible || !rec.key) continue;
      const e = this.geo.get(rec.key);
      if (!e || !e.gl || !e.gl.vao) continue;
      if (first) { this._pointsUniforms(P, post); first = false; }
      this._drawPointsObject(P, rec, e, null);
    }
  }

  // the selection mask: r = silhouette of every selected object, g = its visible part; b/a = the active one.
  // Meshes and points go into the multisampled mask here; splats later, single-sample (_drawSplatMask: their alpha
  // edge decides their outline per pixel, and drawing a million of them twice at 4x was most of a frame)
  _drawMask() {
    const gl = this.gl, T = this.T;
    const all = this.selection.map((n) => this.byName.get(n)).filter((r) => r && r.visible && r.key && this.geo.get(r.key)
      && this.geo.get(r.key).gl);
    const splats = this.maskSplats || (this.maskSplats = []);
    splats.length = 0;
    for (const r of all) if (r.kind === 'splats') splats.push(r);
    if (!all.length) return false;
    const recs = all.filter((r) => r.kind !== 'splats');
    if (!recs.length) {                      // (only splats: the resolved mask starts empty)
      gl.bindFramebuffer(gl.FRAMEBUFFER, T.maskResFB);
      gl.clearBufferfv(gl.COLOR, 0, this.zero4);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return true;
    }
    const active = this.byName.get(this.selection[this.selection.length - 1]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, T.maskFB);
    gl.clearBufferfv(gl.COLOR, 0, this.zero4);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.MAX);
    gl.depthMask(false);
    gl.disable(gl.CULL_FACE);
    const col = this.v4a;
    for (let pass = 0; pass < 2; pass++) {
      if (pass === 0 || this.opts.xray) gl.disable(gl.DEPTH_TEST);
      else { gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); }
      for (const rec of recs) {
        const act = rec === active ? 1 : 0;
        if (pass === 0) col.set([1, 0, act, 0]); else col.set([0, 1, 0, act]);
        if (pass === 0 && this.opts.xray) col.set([1, 1, act, act]);
        this._drawFlat(rec, col, null);
      }
      if (this.opts.xray) break;
    }
    gl.blendEquation(gl.FUNC_ADD);
    gl.disable(gl.BLEND);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, T.maskFB);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, T.maskResFB);
    gl.blitFramebuffer(0, 0, this.W, this.H, 0, 0, this.W, this.H, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    return true;
  }

  // the selected splats' mask, after the depth resolve (T.depthTex is this frame's): one pass into the resolved mask,
  // the shader testing each fragment against the depth the visible splats are tested against
  _drawSplatMask() {
    const gl = this.gl, T = this.T, P = this.P.splatMask, recs = this.maskSplats;
    if (!recs || !recs.length || !P) return;
    gl.bindFramebuffer(gl.FRAMEBUFFER, T.maskResFB);
    gl.viewport(0, 0, this.W, this.H);
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.disable(gl.CULL_FACE);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.MAX);
    this._splatUniforms(P, null);
    gl.uniform1f(P.u.u_alphaMin, 0.2);
    gl.uniform1i(P.u.u_xray, this.opts.xray ? 1 : 0);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, T.depthTex);
    gl.activeTexture(gl.TEXTURE0);
    const active = this.byName.get(this.selection[this.selection.length - 1]);
    for (const rec of recs) {
      const act = rec === active ? 1 : 0;
      gl.uniform4f(P.u.u_color, 1, 1, act, act);
      this._drawSplatObject(P, rec, this.geo.get(rec.key));
    }
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.activeTexture(gl.TEXTURE0);
    gl.blendEquation(gl.FUNC_ADD);
    gl.disable(gl.BLEND);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
  }

  // one object in a flat colour (mask, ids); post = the pick window matrix
  _drawFlat(rec, color, post) {
    const gl = this.gl, e = rec.key ? this.geo.get(rec.key) : null;
    if (!e || !e.gl || !e.gl.vao) return;
    this._mv(rec);
    if (rec.kind === 'mesh') {
      const P = this.P.meshFlat, u = P.u;
      gl.useProgram(P.p);
      gl.uniformMatrix4fv(u.u_proj, false, this.proj32);
      gl.uniformMatrix4fv(u.u_post, false, post || IDENT32);
      gl.uniformMatrix4fv(u.u_mv, false, rec.mv32);
      gl.uniformMatrix3fv(u.u_nmv, false, rec.nmv32);
      gl.uniform4fv(u.u_color, color);
      gl.bindVertexArray(e.gl.vao);
      gl.drawElements(gl.TRIANGLES, e.indexCount, gl.UNSIGNED_INT, 0);
    } else if (rec.kind === 'points') {
      // a little bigger than drawn: easier to click, and a dense cloud's mask closes up (outline outside only)
      const P = this.P.pointFlat;
      this._pointsUniforms(P, post, (post ? 3 : 2.5) * this.px);
      this._drawPointsObject(P, rec, e, color);
    } else if (rec.kind === 'splats') {
      const P = this.P.splatFlat;
      this._splatUniforms(P, post);
      gl.uniform4fv(P.u.u_color, color);
      gl.uniform1f(P.u.u_alphaMin, 0.2);
      this._drawSplatObject(P, rec, e);
    }
  }

  // ------------------------------------------------------------------------- 4. display-space layers

  _drawDisplayLayers() {
    const gl = this.gl;
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(false);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.disable(gl.CULL_FACE);
    if (this.opts.grid || this.opts.axes) this._drawGrid();
    this._drawSplats();
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    this._drawLoadingBoxes();
    if (this.cut && this.cut.plane) this._drawCutPlane();
    if (this.opts.wireframe) this._drawWireframe();
    this._drawIcons();
    gl.disable(gl.BLEND);
    gl.depthMask(true);
  }

  _gridPlane() {
    const b = this.basis.back;
    if (this.cam.ortho) {
      if (Math.abs(b[1]) > 0.9999) return { n: [0, 1, 0], u: [1, 0, 0], v: [0, 0, 1], cu: AXIS_RGB[0], cv: AXIS_RGB[2], back: true };
      if (Math.abs(b[0]) > 0.9999) return { n: [1, 0, 0], u: [0, 1, 0], v: [0, 0, 1], cu: AXIS_RGB[1], cv: AXIS_RGB[2], back: true };
    }
    return { n: [0, 0, 1], u: [1, 0, 0], v: [0, 1, 0], cu: AXIS_RGB[0], cv: AXIS_RGB[1], back: false };
  }

  _drawGrid() {
    const gl = this.gl, P = this.P.grid, u = P.u;
    const g = this._gridPlane();
    const bg = this.bgDisplay;
    const light = 0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2] > 0.5;   // dark lines on a light world
    gl.useProgram(P.p);
    gl.uniformMatrix4fv(u.u_invViewProj, false, this.invViewProj32);
    gl.uniformMatrix4fv(u.u_viewProj, false, this.viewProj32);
    gl.uniform3f(u.u_eye, this.eye[0], this.eye[1], this.eye[2]);
    gl.uniform3fv(u.u_pn, g.n);
    gl.uniform3fv(u.u_pu, g.u);
    gl.uniform3fv(u.u_pv, g.v);
    gl.uniform3fv(u.u_lineRgb, light ? [0, 0, 0] : [1, 1, 1]);
    gl.uniform1f(u.u_gridAlpha, this.opts.grid ? (light ? 0.22 : 0.16) : 0);
    gl.uniform4f(u.u_colU, g.cu[0], g.cu[1], g.cu[2], 0.8);
    gl.uniform4f(u.u_colV, g.cv[0], g.cv[1], g.cv[2], 0.8);
    gl.uniform1f(u.u_axesAlpha, this.opts.axes ? 1 : 0);
    gl.uniform1i(u.u_back, g.back ? 1 : 0);
    gl.uniform1f(u.u_fade, this.cam.ortho ? 1e30 : this._gridFade());
    gl.uniform1f(u.u_px, this.px);
    gl.bindVertexArray(this.emptyVAO);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  _splatUniforms(P, post) {
    const gl = this.gl, u = P.u;
    gl.useProgram(P.p);
    gl.uniformMatrix4fv(u.u_proj, false, this.proj32);
    gl.uniformMatrix4fv(u.u_post, false, post || IDENT32);
    gl.uniform2f(u.u_viewport, this.W, this.H);
    gl.uniform1f(u.u_focal, this.pxPerUnit);
    gl.uniform1i(u.u_ortho, this.cam.ortho ? 1 : 0);
    gl.uniform1f(u.u_maxRadius, 2.5 * Math.max(this.W, this.H));
  }

  _drawSplatObject(P, rec, e) {
    const gl = this.gl, u = P.u;
    this._mv(rec);
    gl.uniformMatrix4fv(u.u_mv, false, rec.mv32);
    gl.uniform1i(u.u_rowShift, e.rowShift);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, e.gl.tex);
    gl.activeTexture(gl.TEXTURE0);
    // the order made for this copy's view direction (while the camera moves: the closest one, till it rests)
    const o = e.sorts && e.sorts.length ? this._splatOrder(e, this._splatDir(rec, this.splatDirA), 0, false) : null;
    gl.bindVertexArray(o && o.vao ? o.vao : e.gl.vao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, e.n);
  }

  // the direction the depth of a copy's splats is measured along: the model-view's z row, made unit length (its
  // length and the view's offset change no order, so moving or uniformly resizing a copy needs no new sort)
  _splatDir(rec, out) {
    const m = rec.mv64, a = m[2], b = m[6], c = m[10];
    const l = Math.hypot(a, b, c) || 1;
    out[0] = a / l; out[1] = b / l; out[2] = c / l;
    return out;
  }

  // an entry's draw order for direction d[3k..3k+2]: the one made for it (exact), or else the closest one
  _splatOrder(e, d, k, exact) {
    let best = null, bestDot = -Infinity;
    const x = d[3 * k], y = d[3 * k + 1], z = d[3 * k + 2];
    for (const o of e.sorts) {
      const g = o.dir;
      if (Math.abs(g[0] - x) + Math.abs(g[1] - y) + Math.abs(g[2] - z) <= SPLAT_DIR_TOL) return o;
      if (!exact) {
        const dot = g[0] * x + g[1] * y + g[2] * z;
        if (dot > bestDot) { bestDot = dot; best = o; }
      }
    }
    return exact ? null : best;
  }

  // how many draw orders an entry keeps (the sorting budget: see SPLAT_SORT_BUDGET)
  _splatCap(e) { return Math.max(MIN_SPLAT_ORDERS, Math.floor(SPLAT_SORT_BUDGET / (e.n + 65536))); }

  // the view directions an entry's visible copies need orders for, each once, into this.splatDirs (grown to fit),
  // the count returned. Past the entry's cap, the copies covering most of the screen get theirs (_splatScreenSize;
  // a copy the camera stands in first): the others draw with the closest order (small, off screen or behind the
  // camera). _maybeSortSplats and _sortSplats ask the same thing at rest, so once each of these directions has its
  // order the view rests.
  _splatDirs(e) {
    const d = this.splatDirA;
    let k = 0;
    for (const rec of this.objs) {
      if (rec.key !== e.key || !rec.visible) continue;
      this._mv(rec);
      this._splatDir(rec, d);
      const size = this._splatScreenSize(rec);
      const dirs = this.splatDirs;
      let j = 0;
      for (; j < k; j++) {
        if (Math.abs(dirs[3 * j] - d[0]) + Math.abs(dirs[3 * j + 1] - d[1]) + Math.abs(dirs[3 * j + 2] - d[2]) <= SPLAT_DIR_TOL) break;
      }
      if (j < k) { if (size > this.splatScore[j]) this.splatScore[j] = size; continue; }
      if (3 * (k + 1) > this.splatDirs.length) {
        const nd = new Float64Array(this.splatDirs.length * 2), ns = new Float64Array(this.splatScore.length * 2);
        nd.set(this.splatDirs); ns.set(this.splatScore);
        this.splatDirs = nd; this.splatScore = ns;
      }
      this.splatDirs[3 * k] = d[0]; this.splatDirs[3 * k + 1] = d[1]; this.splatDirs[3 * k + 2] = d[2];
      this.splatScore[k] = size;
      k++;
    }
    const cap = this._splatCap(e);
    if (k > cap) {                                   // the biggest on screen (ties: the first), kept in their order
      const dirs = this.splatDirs, score = this.splatScore;
      const pick = Array.from({ length: k }, (_, i) => i).sort((a, b) => score[b] - score[a] || a - b).slice(0, cap).sort((a, b) => a - b);
      pick.forEach((i, j) => {
        dirs[3 * j] = dirs[3 * i]; dirs[3 * j + 1] = dirs[3 * i + 1]; dirs[3 * j + 2] = dirs[3 * i + 2];
        score[j] = score[i];
      });
      k = cap;
    }
    return k;
  }

  // how much of the view a copy covers (which copies get their own order past the cap): the area of its world box's
  // corners on the screen, clipped to the view (0..4); 4 when the box reaches the near plane (the camera stands in it
  // or right at it); -1 when it is wholly off screen or behind the camera. The same for ortho and perspective views.
  _splatScreenSize(rec) {
    const b = rec.bounds, m = this.viewProj;
    if (!b || !m) return 0;
    const dl = rec.delta;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity, reaches = false;
    let l = 0, r = 0, dn = 0, up = 0, nr = 0, fr = 0;              // corners past each clip plane
    for (let k = 0; k < 8; k++) {
      let p = [k & 1 ? b[1][0] : b[0][0], k & 2 ? b[1][1] : b[0][1], k & 4 ? b[1][2] : b[0][2]];
      if (dl) p = xformPoint(dl, p);
      const x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12], y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
      const z = m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14], w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
      if (x < -w) l++;
      if (x > w) r++;
      if (y < -w) dn++;
      if (y > w) up++;
      if (z > w) fr++;
      if (z < -w || !(w > 1e-9)) { nr++; reaches = true; continue; }     // (nearer than the near plane, or behind the eye)
      x0 = Math.min(x0, x / w); x1 = Math.max(x1, x / w); y0 = Math.min(y0, y / w); y1 = Math.max(y1, y / w);
    }
    if (l === 8 || r === 8 || dn === 8 || up === 8 || nr === 8 || fr === 8) return -1;
    if (reaches) return 4;
    const sw = Math.min(x1, 1) - Math.max(x0, -1), sh = Math.min(y1, 1) - Math.max(y0, -1);
    return sw > 0 && sh > 0 ? sw * sh : -1;
  }

  _drawSplats() {
    const list = this.splatList;
    list.length = 0;
    for (const rec of this.objs) {
      if (rec.kind !== 'splats' || !rec.visible || !rec.key) continue;
      const e = this.geo.get(rec.key);
      if (!e || !e.gl || !e.gl.tex) continue;
      rec._depth = this._viewDepth(rec);
      list.push(rec);
    }
    if (!list.length) return;
    list.sort(this.byDepth);
    const gl = this.gl, P = this.P.splat;
    this._splatUniforms(P, null);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    for (const rec of list) this._drawSplatObject(P, rec, this.geo.get(rec.key));
  }

  // splats are sorted back to front once the camera rests (a 16-bit counting sort on view depth). The order belongs
  // to a view direction, not to the geometry: copies of one splat object (Duplicate, array) that are only moved
  // share one, a turned copy gets its own (as many as the entry's cap: _splatCap). Nothing is stale once each
  // direction the visible copies need has its order, so the view rests (no sorting and drawing again and again).
  _maybeSortSplats() {
    let stale = false, first = false;
    const seen = this.splatSeen;
    seen.clear();
    for (const rec of this.objs) {
      if (rec.kind !== 'splats' || !rec.visible || !rec.key || seen.has(rec.key)) continue;
      seen.add(rec.key);
      const e = this.geo.get(rec.key);
      if (!e || !e.gl || !e.gl.tex || e.n > SPLAT_SORT_MAX) continue;
      const k = this._splatDirs(e);
      for (let j = 0; j < k; j++) {
        if (this._splatOrder(e, this.splatDirs, j, true)) continue;
        stale = true;
        if (!e.sorts.length) first = true;
        break;
      }
      if (first) break;
    }
    if (!stale) return;
    clearTimeout(this.sortTimer);
    this.sortTimer = setTimeout(() => this._sortSplats(), first ? 0 : 140);
  }

  _sortSplats() {
    if (!this.ok || this.lost || this.disposed) return;
    const seen = new Set();
    for (const rec of this.objs) {
      if (rec.kind !== 'splats' || !rec.visible || !rec.key || seen.has(rec.key)) continue;
      seen.add(rec.key);
      const e = this.geo.get(rec.key);
      if (!e || !e.gl || !e.gl.tex || e.n > SPLAT_SORT_MAX) continue;
      const k = this._splatDirs(e);
      const dirs = this.splatDirs;
      // orders still right for a direction stay; the others are sorted again for a direction that has none
      const keep = new Set(), todo = [];
      for (let j = 0; j < k; j++) {
        const o = this._splatOrder(e, dirs, j, true);
        if (o) keep.add(o); else todo.push(j);
      }
      const spare = e.sorts.filter((o) => !keep.has(o));
      for (const j of todo) {
        const o = spare.length ? spare.shift() : this._newSplatOrder(e);
        this._sortInto(e, o, dirs[3 * j], dirs[3 * j + 1], dirs[3 * j + 2]);
        keep.add(o);
      }
      // orders no visible copy needs any more go (their memory too)
      const gl = this.gl;
      for (const o of spare) if (!o.base) { gl.deleteBuffer(o.buf); gl.deleteVertexArray(o.vao); }
      e.sorts = e.sorts.filter((o) => keep.has(o));
    }
    this.requestRender();
  }

  // a new draw order for an entry: the first one uses the buffer the entry was uploaded with (and keeps its order on
  // the CPU too, for a lost context), the others only a buffer and vertex array of their own (the order is the only
  // per-instance attribute: location 5); the splat data is shared
  _newSplatOrder(e) {
    if (!e.sorts.some((o) => o.base)) {
      const o = { base: true, buf: e.gl.orderBuf, vao: e.gl.vao, order: e.order, dir: new Float64Array(3) };
      e.sorts.push(o);
      return o;
    }
    const gl = this.gl;
    const o = { base: false, buf: gl.createBuffer(), vao: gl.createVertexArray(), order: null, dir: new Float64Array(3) };
    gl.bindVertexArray(o.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, o.buf);
    gl.bufferData(gl.ARRAY_BUFFER, 4 * e.n, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(5);
    gl.vertexAttribIPointer(5, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(5, 1);
    gl.bindVertexArray(null);
    e.sorts.push(o);
    return o;
  }

  // back to front along the unit direction (a, b, c): farthest (most negative view z) first. Depths are kept in
  // doubles: a scan far from its own origin (site coordinates, then centred) keeps its depth detail, and every key is
  // made from the same numbers as lo and hi (so the order is always each splat once)
  _sortInto(e, o, a, b, c) {
    const gl = this.gl, n = e.n, p = e.pos;
    if (!e.depth || e.depth.length !== n) { e.depth = new Float64Array(n); e.keys = new Uint16Array(n); }
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n; i++) {
      const z = a * p[3 * i] + b * p[3 * i + 1] + c * p[3 * i + 2];
      e.depth[i] = z;
      if (z < lo) lo = z;
      if (z > hi) hi = z;
    }
    const counts = this.sortCounts;
    counts.fill(0);
    const k = hi > lo ? 65535 / (hi - lo) : 0;
    for (let i = 0; i < n; i++) {
      let key = ((e.depth[i] - lo) * k) | 0;
      if (key > 65535) key = 65535;
      e.keys[i] = key;
      counts[key]++;
    }
    for (let i = 0, sum = 0; i < 65536; i++) { const t = counts[i]; counts[i] = sum; sum += t; }
    let out = o.order;
    if (!out) {                                      // (one scratch array for the orders that live only on the GPU)
      if (this.sortScratch.length < n) this.sortScratch = new Uint32Array(n);
      out = this.sortScratch.length === n ? this.sortScratch : this.sortScratch.subarray(0, n);
    }
    for (let i = 0; i < n; i++) out[counts[e.keys[i]]++] = i;
    gl.bindBuffer(gl.ARRAY_BUFFER, o.buf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, out);
    o.dir[0] = a; o.dir[1] = b; o.dir[2] = c;
  }

  _segments(rec, start, count, width, rgb, alpha, post, flat, world) {
    const gl = this.gl, P = flat ? this.P.lineFlat : this.P.line, u = P.u;
    gl.useProgram(P.p);
    gl.uniformMatrix4fv(u.u_proj, false, this.proj32);
    gl.uniformMatrix4fv(u.u_post, false, post || IDENT32);
    gl.uniform2f(u.u_viewport, this.W, this.H);
    gl.uniform1f(u.u_width, width);
    if (flat) gl.uniform4fv(u.u_color, rgb);
    else gl.uniform4f(u.u_color, rgb[0], rgb[1], rgb[2], alpha);
    if (world) {                             // world-space segments (identity model)
      mMul(this.tmp64, this.view, world);
      for (let i = 0; i < 16; i++) this.m32[i] = this.tmp64[i];
      gl.uniformMatrix4fv(u.u_mv, false, this.m32);
    } else {
      this._mv(rec);
      gl.uniformMatrix4fv(u.u_mv, false, rec.mv32);
    }
    gl.bindVertexArray(this.segVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.curSegBuf || this.segBuf);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, start * 24);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, start * 24 + 12);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
  }

  _iconColor(rec) {
    if (this.selSet.has(rec.name)) return rec.name === this.selection[this.selection.length - 1] ? ACT_RGB : SEL_RGB;
    return ICON_RGB;
  }

  _drawIcons(post, flatId, exclude) {
    const gl = this.gl;
    this.curSegBuf = this.segBuf;
    for (const rec of this.objs) {
      if (!this._iconShown(rec) || (exclude && exclude.has(rec.name))) continue;
      const ic = rec.icon;
      const sel = this.selSet.has(rec.name);
      const rgb = flatId ? flatId(rec) : this._iconColor(rec);
      const active = rec.kind === 'camera' && rec.name === this.activeCamera;
      const width = flatId ? 9 * this.px : (sel || active ? 2 : 1.4) * this.px;
      if (ic.count) this._segments(rec, ic.start, ic.count, width, rgb, sel ? 1 : 0.85, post, !!flatId, null);
      if (rec.kind === 'light') {
        const P = flatId ? this.P.spriteFlat : this.P.sprite, u = P.u;
        gl.useProgram(P.p);
        gl.uniformMatrix4fv(u.u_proj, false, this.proj32);
        gl.uniformMatrix4fv(u.u_post, false, post || IDENT32);
        this._mv(rec);
        gl.uniformMatrix4fv(u.u_mv, false, rec.mv32);
        const ring = 7 * this.px;
        gl.uniform1f(u.u_size, 2 * (ring + 8 * this.px));
        gl.uniform1f(u.u_ring, ring);
        gl.uniform1f(u.u_px, this.px);
        gl.uniform1i(u.u_style, ic.style);
        if (flatId) gl.uniform4fv(u.u_color, rgb);
        else {
          gl.uniform4f(u.u_color, rgb[0], rgb[1], rgb[2], 0.95);
          const lc = rec.light && Array.isArray(rec.light.color) ? rec.light.color : [1, 1, 1];
          gl.uniform4f(u.u_dot, linearToSrgb1(clamp(num(lc[0], 1), 0, 1)), linearToSrgb1(clamp(num(lc[1], 1), 0, 1)),
            linearToSrgb1(clamp(num(lc[2], 1), 0, 1)), 0.95);
        }
        gl.bindVertexArray(this.emptyVAO);
        gl.drawArrays(gl.POINTS, 0, 1);
      }
    }
  }

  // objects whose geometry is still on its way: their bounding box
  _drawLoadingBoxes() {
    for (const rec of this.objs) {
      if (!rec.visible || !rec.key || !rec.bounds) continue;
      const e = this.geo.get(rec.key);
      if (e && e.gl) continue;
      const [lo, hi] = rec.bounds;
      const s = [0, 1, 2].map((i) => Math.max(hi[i] - lo[i], 1e-4));
      const m = this.tmp64b || (this.tmp64b = new Float64Array(16));
      mIdent(m);
      m[0] = s[0]; m[5] = s[1]; m[10] = s[2]; m[12] = lo[0]; m[13] = lo[1]; m[14] = lo[2];
      if (rec.delta) mMul(m, rec.delta, m);
      this.curSegBuf = this.boxBuf;
      this._segments(null, 0, 12, 1.2 * this.px, this._gaveUp(rec.key) ? [1, 0.42, 0.42] : LOADING_RGB, 0.7, null, false, m);
    }
    this.curSegBuf = this.segBuf;
  }

  _updateCut() {
    const c = this.cut, rec = c && this.byName.get(c.name);
    c.plane = null;
    if (!rec || !rec.bounds) return;
    const k = 'xyz'.indexOf(c.axis);
    const [lo, hi] = rec.bounds;
    const ext = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 0.01);
    const pad = ext * 0.08;
    const i = (k + 1) % 3, j = (k + 2) % 3;
    const corner = (a, b) => { const p = [0, 0, 0]; p[k] = c.value; p[i] = a; p[j] = b; return p; };
    const a0 = lo[i] - pad, a1 = hi[i] + pad, b0 = lo[j] - pad, b1 = hi[j] + pad;
    const q = [corner(a0, b0), corner(a1, b0), corner(a1, b1), corner(a0, b1)];
    c.plane = { quad: new Float32Array([...q[0], ...q[1], ...q[2], ...q[0], ...q[2], ...q[3]]),
      border: new Float32Array([...q[0], ...q[1], ...q[1], ...q[2], ...q[2], ...q[3], ...q[3], ...q[0]]) };
    c.normal = [0, 0, 0];
    c.normal[k] = 1;
    c.planeView = new Float32Array(4);
  }

  _drawCutPlane() {
    const gl = this.gl, c = this.cut;
    const P = this.P.simple, u = P.u;
    gl.useProgram(P.p);
    gl.uniformMatrix4fv(u.u_proj, false, this.proj32);
    gl.uniformMatrix4fv(u.u_post, false, IDENT32);
    for (let i = 0; i < 16; i++) this.m32[i] = this.view[i];
    gl.uniformMatrix4fv(u.u_mv, false, this.m32);
    gl.uniform1f(u.u_pull, 0);
    gl.uniform4f(u.u_color, 0.502, 0.804, 0.933, 0.2);
    gl.bindVertexArray(this.dynVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.dynBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, c.plane.quad);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    // the border as thick lines (two triangles' worth of segments in the shared dynamic buffer)
    gl.bufferSubData(gl.ARRAY_BUFFER, 256, c.plane.border);
    this.curSegBuf = this.dynBuf;
    mIdent(this.tmp64c || (this.tmp64c = new Float64Array(16)));
    this._segments(null, 256 / 24, 4, 1.5 * this.px, [0.502, 0.804, 0.933], 0.95, null, false, this.tmp64c);
    this.curSegBuf = this.segBuf;
  }

  _drawWireframe() {
    const gl = this.gl, P = this.P.simple, u = P.u;
    gl.useProgram(P.p);
    gl.uniformMatrix4fv(u.u_proj, false, this.proj32);
    gl.uniformMatrix4fv(u.u_post, false, IDENT32);
    gl.uniform1f(u.u_pull, 0.0015);
    for (const rec of this.objs) {
      if (rec.kind !== 'mesh' || !rec.visible || !rec.key) continue;
      const e = this.geo.get(rec.key);
      if (!e || !e.gl || !e.gl.posBuf) continue;
      const vao = this._edges(e);
      if (!vao) continue;
      this._mv(rec);
      gl.useProgram(P.p);
      gl.uniformMatrix4fv(u.u_mv, false, rec.mv32);
      const sel = this.selSet.has(rec.name);
      if (sel) gl.uniform4f(u.u_color, ACT_RGB[0], ACT_RGB[1], ACT_RGB[2], 0.55);
      else gl.uniform4f(u.u_color, 0, 0, 0, 0.45);
      gl.bindVertexArray(vao);
      gl.drawElements(gl.LINES, e.edgeCount, gl.UNSIGNED_INT, 0);
    }
  }

  // ======================================================================================== picking

  // which object covers a canvas point: an id pass into a small buffer centred on it
  _pick(x, y, exclude) {
    if (!this._resize()) return null;
    this._updateCamera();
    this._renderIds(x, y, exclude);
    const gl = this.gl;
    gl.readPixels(0, 0, PICK_N, PICK_N, gl.RGBA, gl.UNSIGNED_BYTE, this.pickPixels);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return this._decodePick(this.pickPixels);
  }

  _renderIds(x, y, exclude) {
    const gl = this.gl, W = this.W, H = this.H;
    const px = x * this.px, py = H - y * this.px;
    // the pick window: one device pixel of the view = one pixel of the small buffer
    const post = this.post32;
    post.fill(0);
    const sx = W / PICK_N, sy = H / PICK_N;
    post[0] = sx; post[5] = sy; post[10] = 1; post[15] = 1;
    post[12] = -((2 * px) / W - 1) * sx;
    post[13] = -((2 * py) / H - 1) * sy;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.pickFB);
    gl.viewport(0, 0, PICK_N, PICK_N);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE);
    gl.colorMask(true, true, true, true);
    gl.depthMask(true);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.clearBufferfv(gl.COLOR, 0, this.zero4);
    gl.clearBufferfv(gl.DEPTH, 0, this.one1);
    // ids are the record index + 1 in the colour's rgb (0 = nothing)
    const col = this.idCol || (this.idCol = new Float32Array(4));
    const idColor = (rec) => { col[0] = (rec.id & 255) / 255; col[1] = ((rec.id >> 8) & 255) / 255; col[2] = ((rec.id >> 16) & 255) / 255; col[3] = 1; return col; };
    for (const rec of this.objs) {
      if (!rec.visible || !rec.key || (exclude && exclude.has(rec.name))) continue;
      this._drawFlat(rec, idColor(rec), post);
    }
    this._drawIcons(post, idColor, exclude);
  }

  _decodePick(px) {
    const c = (PICK_N - 1) / 2, R = Math.max(2, Math.round(5 * this.px));
    let best = 0, bestD = Infinity;
    for (let y = 0; y < PICK_N; y++) {
      for (let x = 0; x < PICK_N; x++) {
        const d = (x - c) * (x - c) + (y - c) * (y - c);
        if (d > R * R || d >= bestD) continue;
        const i = (y * PICK_N + x) * 4;
        const id = px[i] | (px[i + 1] << 8) | (px[i + 2] << 16);
        if (id) { best = id; bestD = d; }
      }
    }
    const rec = best ? this.objs[best - 1] : null;
    return rec ? rec.name : null;
  }

  // hover: the same id pass, read back through a pixel buffer and a fence so the GPU never stalls
  _hoverPick() {
    if (!this.ok || this.lost || this.hoverReq || this.session || this.drag || !this.mouse.inside) return;
    if (!this._resize()) return;
    const gl = this.gl;
    this._updateCamera();
    this._renderIds(this.mouse.x, this.mouse.y, null);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pickPBO);
    gl.readPixels(0, 0, PICK_N, PICK_N, gl.RGBA, gl.UNSIGNED_BYTE, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    const req = { sync, tries: 0 };
    this.hoverReq = req;
    const poll = () => {
      if (this.hoverReq !== req || this.lost || this.disposed) return;
      const st = gl.clientWaitSync(sync, 0, 0);
      if (st === gl.TIMEOUT_EXPIRED && req.tries++ < 60) { setTimeout(poll, 8); return; }
      gl.deleteSync(sync);
      this.hoverReq = null;
      if (st === gl.WAIT_FAILED || st === gl.TIMEOUT_EXPIRED) return;
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pickPBO);
      gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, this.pickPixels);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      const name = this.mouse.inside ? this._decodePick(this.pickPixels) : null;
      this._setHover(name);
    };
    setTimeout(poll, 4);
  }

  _setHover(name) {
    if (name === this.hoverName) return;
    this.hoverName = name;
    this._emit('onHover', name);
  }

  // =========================================================================================== gizmo

  _activeRec() {
    const name = this.selection[this.selection.length - 1];
    const rec = name ? this.byName.get(name) : null;
    return rec && rec.visible ? rec : null;
  }

  _canScale(rec) { return GEO_KINDS.has(rec.kind) || rec.kind === 'empty'; }

  // the object a transform of the active one turns about and moves (it only follows a selected ancestor: see
  // _startSession): its topmost visible selected ancestor (for a resize, one that can resize), else itself
  _pivotRec(op, rec) {
    const sel = this.selSet || new Set(this.selection);
    let top = rec;
    const seen = new Set([rec.name]);
    for (let p = rec.parent; p && !seen.has(p);) {
      seen.add(p);
      const r = this.byName.get(p);
      if (!r) break;
      if (sel.has(p) && r.visible && (op !== 'scale' || this._canScale(r))) top = r;
      p = r.parent;
    }
    return top;
  }

  // screen layout of the gizmo (CSS px) for drawing and hit tests
  _gizmoLayout() {
    const s = this.session;
    const op = s ? s.op : this.tool;
    if (op === 'select' || !this.cssW || this._rigOn()) return null;   // (the rig tools use the mouse instead)
    const rec = s ? this.byName.get(s.name) : this._activeRec();
    if (!rec || (op === 'scale' && !this._canScale(rec))) return null;
    // (idle: where a session will turn about, the selected parent the active object follows, so it never jumps)
    const C = s ? (s.op === 'move' ? v3.add(s.pivot, s.moveDelta || [0, 0, 0]) : s.pivot) : this._pivot(this._pivotRec(op, rec), op);
    const c = this._project(C);
    if (!(c[2] > 0)) return null;
    const L = GIZMO_PX * this._worldPerPx(C);
    const toCam = this.cam.ortho ? this.basis.back : v3.norm(v3.sub(this.eye, C));
    const g = { op, rec, C, c, L, toCam, axes: [], planes: [], rings: [], R: GIZMO_PX * 1.22 };
    for (let k = 0; k < 3; k++) {
      const e = AXES[k];
      const end = this._project(v3.add(C, v3.scale(e, L)));
      const st = this._project(v3.add(C, v3.scale(e, L * 0.22)));
      const dx = end[0] - c[0], dy = end[1] - c[1], len = Math.hypot(dx, dy);
      const vis = end[2] > 0 ? clamp((len / GIZMO_PX - 0.12) / 0.18, 0, 1) : 0;
      g.axes.push({ start: st, end, dir: len > 1e-6 ? [dx / len, dy / len] : [1, 0], len, vis });
      const i = (k + 1) % 3, j = (k + 2) % 3;
      const pts = [[0.3, 0.3], [0.52, 0.3], [0.52, 0.52], [0.3, 0.52]].map(([a, b]) =>
        this._project(v3.add(C, v3.add(v3.scale(AXES[i], a * L), v3.scale(AXES[j], b * L)))));
      g.planes.push({ pts, vis: clamp((Math.abs(v3.dot(e, toCam)) - 0.12) / 0.2, 0, 1) });
      const ring = [];
      for (let n = 0; n <= 64; n++) {
        const a = (n / 64) * 2 * Math.PI;
        const off = v3.add(v3.scale(AXES[i], Math.cos(a) * L), v3.scale(AXES[j], Math.sin(a) * L));
        const p = this._project(v3.add(C, off));
        p.push(v3.dot(off, toCam) >= -0.04 * L ? 1 : 0);
        ring.push(p);
      }
      g.rings.push(ring);
    }
    return g;
  }

  _gizmoHit(x, y) {
    const g = this.gz;
    if (!g || this.session) return null;
    const dc = Math.hypot(x - g.c[0], y - g.c[1]);
    let best = null, bestD = 9;
    const consider = (h, d) => { if (d < bestD) { bestD = d; best = h; } };
    if (g.op === 'move') {
      if (dc < 11) return { type: 'view' };
      g.axes.forEach((a, k) => {
        if (a.vis < 0.05) return;
        const tip = [a.end[0] + a.dir[0] * 15, a.end[1] + a.dir[1] * 15];
        consider({ type: 'axis', axis: k }, distSeg(x, y, a.start, tip));
      });
      if (!best) g.planes.forEach((p, k) => { if (p.vis > 0.05 && inQuad(x, y, p.pts)) consider({ type: 'plane', axis: k }, 0); });
    } else if (g.op === 'rotate') {
      g.rings.forEach((ring, k) => {
        for (let n = 0; n < 64; n++) if (ring[n][3] && ring[n + 1][3]) consider({ type: 'ring', axis: k }, distSeg(x, y, ring[n], ring[n + 1]));
      });
      consider({ type: 'view' }, Math.abs(dc - g.R));
    } else if (g.op === 'scale') {
      g.axes.forEach((a, k) => {
        if (a.vis < 0.05) return;
        consider({ type: 'axis', axis: k }, Math.min(distSeg(x, y, a.start, a.end), Math.max(Math.abs(x - a.end[0]), Math.abs(y - a.end[1])) - 3));
      });
      consider({ type: 'uniform' }, Math.abs(dc - g.R));
    }
    return best;
  }

  _drawGizmo() {
    this.uiN = 0;
    const g = this._gizmoLayout();
    this.gz = g;
    const s = this.session;
    if (g) {
      const hov = this.gzHover;
      const same = (h, type, axis) => h && h.type === type && (axis == null || h.axis === axis);
      const lit = (rgb, on) => (on ? rgb.map((x) => x + (1 - x) * 0.45) : rgb);
      const k = this.px;
      const cx = g.c[0] * k, cy = g.c[1] * k;
      const active = s ? s.handle : null;
      const shown = (type, axis) => !s || same(active, type, axis);
      if (g.op === 'move') {
        for (let a = 0; a < 3; a++) {
          const p = g.planes[a];
          if (p.vis < 0.02 || !shown('plane', a)) continue;
          const on = same(hov, 'plane', a) || same(active, 'plane', a);
          this._uiPoly(p.pts.map((q) => [q[0] * k, q[1] * k]), lit(AXIS_RGB[a], on), (on ? 0.75 : 0.45) * p.vis);
        }
        for (let a = 0; a < 3; a++) {
          const ax = g.axes[a];
          if (ax.vis < 0.02 || !shown('axis', a)) continue;
          const on = same(hov, 'axis', a) || same(active, 'axis', a);
          const col = lit(AXIS_RGB[a], on);
          this._uiLine(ax.start[0] * k, ax.start[1] * k, ax.end[0] * k, ax.end[1] * k, (on ? 3 : 2.2) * k, col, ax.vis);
          const d = ax.dir, n = [-d[1], d[0]];
          const ex = ax.end[0] * k, ey = ax.end[1] * k, hl = 15 * k, hw = 5.5 * k;
          this._uiPoly([[ex + d[0] * hl, ey + d[1] * hl], [ex + n[0] * hw, ey + n[1] * hw], [ex - n[0] * hw, ey - n[1] * hw]], col, ax.vis);
        }
        if (shown('view')) {
          const on = same(hov, 'view') || same(active, 'view');
          this._uiCircle(cx, cy, 8 * k, (on ? 2.4 : 1.6) * k, [1, 1, 1], on ? 1 : 0.8);
        }
      } else if (g.op === 'rotate') {
        for (let a = 0; a < 3; a++) {
          if (!shown('ring', a)) continue;
          const on = same(hov, 'ring', a) || same(active, 'ring', a);
          const ring = g.rings[a], col = lit(AXIS_RGB[a], on), w = (on ? 3.2 : 2.2) * k;
          for (let n = 0; n < 64; n++) {
            if (ring[n][3] && ring[n + 1][3]) this._uiLine(ring[n][0] * k, ring[n][1] * k, ring[n + 1][0] * k, ring[n + 1][1] * k, w, col, 1);
          }
        }
        if (shown('view')) {
          const on = same(hov, 'view') || same(active, 'view');
          this._uiCircle(cx, cy, g.R * k, (on ? 2.6 : 1.6) * k, [1, 1, 1], on ? 0.95 : 0.6);
        }
      } else if (g.op === 'scale') {
        for (let a = 0; a < 3; a++) {
          const ax = g.axes[a];
          if (ax.vis < 0.02 || !shown('axis', a)) continue;
          const on = same(hov, 'axis', a) || same(active, 'axis', a);
          const col = lit(AXIS_RGB[a], on);
          this._uiLine(cx, cy, ax.end[0] * k, ax.end[1] * k, (on ? 3 : 2.2) * k, col, ax.vis);
          const ex = ax.end[0] * k, ey = ax.end[1] * k, h = (on ? 6 : 5) * k;
          this._uiPoly([[ex - h, ey - h], [ex + h, ey - h], [ex + h, ey + h], [ex - h, ey + h]], col, ax.vis);
        }
        if (shown('uniform')) {
          const on = same(hov, 'uniform') || same(active, 'uniform');
          this._uiCircle(cx, cy, g.R * k, (on ? 2.6 : 1.6) * k, [1, 1, 1], on ? 0.95 : 0.6);
        }
      }
    }
    if (s) this._drawSessionGuides(s);
    this._rigOverlay();
    if (!this.uiN) return;
    const gl = this.gl, P = this.P.ui;
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(P.p);
    gl.uniform2f(P.u.u_size, this.W, this.H);
    gl.bindVertexArray(this.uiVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.uiBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.uiData, 0, this.uiN * 6);
    gl.drawArrays(gl.TRIANGLES, 0, this.uiN);
    gl.disable(gl.BLEND);
  }

  // an axis line through the pivot while constrained, and a line to the cursor while turning/resizing
  _drawSessionGuides(s) {
    const k = this.px;
    const piv = s.op === 'move' ? v3.add(s.pivot, s.moveDelta || [0, 0, 0]) : s.pivot;
    const c = this._project(piv);
    if (!(c[2] > 0)) return;
    const guide = (axis, rgb) => {
      const e = this._project(v3.add(piv, v3.scale(AXES[axis], this._worldPerPx(piv) * 50)));
      let dx = e[0] - c[0], dy = e[1] - c[1];
      const l = Math.hypot(dx, dy);
      if (l < 1e-6) return;
      dx /= l; dy /= l;
      const far = 6000;
      this._uiLine((c[0] - dx * far) * k, (c[1] - dy * far) * k, (c[0] + dx * far) * k, (c[1] + dy * far) * k, 1.4 * k, rgb, 0.75);
    };
    const con = s.con;
    if (con.kind === 'axis') guide(con.axis, AXIS_RGB[con.axis]);
    else if (con.kind === 'plane') { guide((con.axis + 1) % 3, AXIS_RGB[(con.axis + 1) % 3]); guide((con.axis + 2) % 3, AXIS_RGB[(con.axis + 2) % 3]); }
    if (s.modal && (s.op === 'rotate' || s.op === 'scale') && s.lastX != null) {
      this._uiLine(c[0] * k, c[1] * k, s.lastX * k, s.lastY * k, 1.2 * k, [1, 1, 1], 0.55);
    }
    if (s.modal && s.op === 'move' && con.kind === 'none') this._uiCircle(c[0] * k, c[1] * k, 4 * k, 1.5 * k, [1, 1, 1], 0.8);
  }

  // ---- 2D drawing helpers (device px): every edge gets a 1 px feather for antialiasing

  _uiV(x, y, c, a) {
    const d = this.uiData, i = this.uiN * 6;
    if (i + 6 > d.length) return;
    d[i] = x; d[i + 1] = y; d[i + 2] = c[0]; d[i + 3] = c[1]; d[i + 4] = c[2]; d[i + 5] = a;
    this.uiN++;
  }

  _uiQuad(x0, y0, x1, y1, nx, ny, o1, o2, c, a1, a2) {
    this._uiV(x0 + nx * o1, y0 + ny * o1, c, a1); this._uiV(x1 + nx * o1, y1 + ny * o1, c, a1); this._uiV(x0 + nx * o2, y0 + ny * o2, c, a2);
    this._uiV(x1 + nx * o1, y1 + ny * o1, c, a1); this._uiV(x1 + nx * o2, y1 + ny * o2, c, a2); this._uiV(x0 + nx * o2, y0 + ny * o2, c, a2);
  }

  _uiLine(x0, y0, x1, y1, w, c, a) {
    const dx = x1 - x0, dy = y1 - y0, l = Math.hypot(dx, dy);
    if (l < 1e-6) return;
    const nx = -dy / l, ny = dx / l, hi = Math.max(w / 2 - 0.5, 0), ho = w / 2 + 0.5;
    this._uiQuad(x0, y0, x1, y1, nx, ny, -ho, -hi, c, 0, a);
    this._uiQuad(x0, y0, x1, y1, nx, ny, -hi, hi, c, a, a);
    this._uiQuad(x0, y0, x1, y1, nx, ny, hi, ho, c, a, 0);
  }

  _uiCircle(cx, cy, r, w, c, a) {
    const n = Math.max(24, Math.min(96, Math.round(r / 2)));
    for (let i = 0; i < n; i++) {
      const a0 = (i / n) * 2 * Math.PI, a1 = ((i + 1) / n) * 2 * Math.PI;
      this._uiLine(cx + r * Math.cos(a0), cy + r * Math.sin(a0), cx + r * Math.cos(a1), cy + r * Math.sin(a1), w, c, a);
    }
  }

  // a convex polygon with a feathered rim
  _uiPoly(pts, c, a) {
    const n = pts.length;
    let mx = 0, my = 0;
    for (const p of pts) { mx += p[0] / n; my += p[1] / n; }
    for (let i = 0; i < n; i++) {
      const p = pts[i], q = pts[(i + 1) % n];
      this._uiV(mx, my, c, a); this._uiV(p[0], p[1], c, a); this._uiV(q[0], q[1], c, a);
      const dx = q[0] - p[0], dy = q[1] - p[1], l = Math.hypot(dx, dy);
      if (l < 1e-6) continue;
      let nx = dy / l, ny = -dx / l;
      if ((p[0] - mx) * nx + (p[1] - my) * ny < 0) { nx = -nx; ny = -ny; }   // outward
      this._uiQuad(p[0], p[1], q[0], q[1], nx, ny, 0, 1, c, a, 0);
    }
  }

  // ===================================================================================== transforms

  // a move/turn/resize of the active object, from a gizmo handle (drag) or from G/R/S (modal)
  _startSession(op, modal, handle, x, y) {
    const rec = this._activeRec();
    if (!rec || this.session) return false;
    if (op === 'scale' && !this._canScale(rec)) {
      this._hud('Lights and cameras do not resize', 1600);
      return false;
    }
    if (!this.cssW) this._resize();
    this._updateCamera();
    const s = {
      op, modal, name: rec.name, handle: handle || { type: modal ? 'free' : 'view' },
      x0: x, y0: y, lastX: x, lastY: y, pivot: this._pivot(rec, op), typed: '',
      con: { kind: 'none', axis: -1 }, fine: null, value: null, moveDelta: [0, 0, 0], angle: 0, members: [],
    };
    // the page applies the release to every selected object, each about its own pivot (one command line
    // each): the preview does the same. The gizmo follows the active one.
    for (const name of this.selection) {
      const r = this.byName.get(name);
      if (!r || !r.visible || (op === 'scale' && !this._canScale(r))) continue;
      s.members.push(this._member(r));
    }
    // one under another member (its parent, or further up) only follows it, as the command moves what hangs under
    // an object: no line (and no second move) of its own. Checked against the members, so a hidden parent, or a
    // light parent in a resize, does not take its child's place.
    const inSet = new Set(s.members.map((m) => m.name));
    const under = (n) => {
      const seen = new Set([n]);
      for (let r = this.byName.get(n), p = r && r.parent; p && !seen.has(p); r = this.byName.get(p), p = r && r.parent) {
        if (inSet.has(p)) return true;
        seen.add(p);
      }
      return false;
    };
    const top = s.members.filter((m) => !under(m.name));
    if (top.some((m) => m.base.has(rec.name))) s.members = top;            // (a parent loop: all of them stay)
    // the same object the idle gizmo is drawn on (_pivotRec), so grabbing a handle never moves it
    const pr = this._pivotRec(op, rec);
    const own = s.members.find((m) => m.name === pr.name && m.base.has(rec.name)) || s.members.find((m) => m.base.has(rec.name));
    if (!own) return false;
    s.base = own.base;
    if (own.name !== rec.name) s.pivot = (op === 'scale' ? own.center : own.pivot).slice();   // (it turns about the parent it follows)
    if (handle && (handle.type === 'axis' || handle.type === 'ring')) s.con = { kind: 'axis', axis: handle.axis };
    else if (handle && handle.type === 'plane') s.con = { kind: 'plane', axis: handle.axis };
    // a ring seen edge-on cannot be dragged along its plane: turn by the angle around the centre instead
    s.ringPlane = handle && handle.type === 'ring' && Math.abs(v3.dot(AXES[handle.axis], this.basis.back)) > 0.25;
    this._clearPreviews();
    if (this.pending) { clearTimeout(this.pending.timer); this.pending = null; }
    this.session = s;
    this._sessionRefs();
    this._sessionUpdate(x, y);
    this.canvas.style.cursor = modal ? 'move' : 'grabbing';
    return true;
  }

  // one object a session transforms: its pivots (the server's: the turn's, its origin when that lies on it, and the
  // resize's, its box centre), whether the command keeps it on the floor, and the matrices it and everything
  // parented under it start from
  _member(rec) {
    const b = rec.bounds && GEO_KINDS.has(rec.kind) ? rec.bounds : null;
    const pivot = this._pivot(rec, 'rotate'), center = this._pivot(rec, 'scale');
    const m = { name: rec.name, pivot, center, scalePivot: center.slice(), grounded: false, base: new Map() };
    if (b) {
      const h = b[1][2] - b[0][2];
      m.grounded = Math.abs(b[0][2]) <= Math.max(0.003, 0.01 * h);       // transform.py is_grounded
      if (Math.abs(b[0][2]) <= Math.max(0.003, 0.05 * h)) m.scalePivot[2] = 0;   // near_floor: about the floor
    }
    const stack = [rec.name];
    while (stack.length) {
      const n = stack.pop();
      const r = this.byName.get(n);
      if (!r || m.base.has(n)) continue;
      m.base.set(n, Float64Array.from(r.preview || r.world));
      for (const ch of this.children.get(n) || []) stack.push(ch);
    }
    return m;
  }

  // reference values for the current constraint, from where the session started (a new constraint starts from
  // its own raw value: nothing of the last one's carries over, as if its key had been pressed first)
  _sessionRefs() {
    const s = this.session, ray = this._ray(s.x0, s.y0);
    s.fine = null;
    s.eff = null;
    s.angle = 0;
    s.ref = null;
    const c = this._project(s.pivot);
    s.c = c;
    if (s.op === 'move') {
      if (s.con.kind === 'axis') s.ref = ray && closestOnAxis(ray, s.pivot, AXES[s.con.axis]);
      else s.ref = ray && rayPlane(ray, s.pivot, s.con.kind === 'plane' ? AXES[s.con.axis] : this.basis.back);
    } else if (s.op === 'rotate') {
      if (s.ringPlane && s.con.kind === 'axis') {
        const hit = ray && rayPlane(ray, s.pivot, AXES[s.con.axis]);
        s.prevV = hit ? v3.sub(hit, s.pivot) : null;
      }
      s.prevA = Math.atan2(-(s.y0 - c[1]), s.x0 - c[0]);
    } else {
      s.d0 = Math.max(Math.hypot(s.x0 - c[0], s.y0 - c[1]), 20);
      if (s.con.kind === 'axis') {
        const e = this._project(v3.add(s.pivot, AXES[s.con.axis]));
        let dx = e[0] - c[0], dy = e[1] - c[1];
        const l = Math.hypot(dx, dy) || 1;
        s.u = [dx / l, dy / l];
        const p0 = (s.x0 - c[0]) * s.u[0] + (s.y0 - c[1]) * s.u[1];
        s.p0 = Math.abs(p0) < 15 ? (p0 < 0 ? -60 : 60) : p0;
      }
    }
  }

  // raw value for the mouse: move -> [dx,dy,dz]; rotate -> degrees; resize -> log of the factor
  _sessionRaw(x, y) {
    const s = this.session;
    if (s.op === 'move') {
      const ray = this._ray(x, y);
      if (!ray || s.ref == null) return null;
      if (s.con.kind === 'axis') {
        const t = closestOnAxis(ray, s.pivot, AXES[s.con.axis]);
        return t == null || !Number.isFinite(t) ? null : [t - s.ref];
      }
      const n = s.con.kind === 'plane' ? AXES[s.con.axis] : this.basis.back;
      const hit = rayPlane(ray, s.pivot, n);
      if (!hit) return null;
      const d = v3.sub(hit, s.ref);
      if (s.con.kind === 'plane') d[s.con.axis] = 0;
      return d;
    }
    if (s.op === 'rotate') {
      if (s.ringPlane && s.con.kind === 'axis' && s.prevV) {
        const ray = this._ray(x, y), e = AXES[s.con.axis];
        const hit = ray && rayPlane(ray, s.pivot, e);
        if (hit) {
          const v = v3.sub(hit, s.pivot);
          if (v3.len(v) > 1e-9 && v3.len(s.prevV) > 1e-9) {
            s.angle += Math.atan2(v3.dot(e, v3.cross(s.prevV, v)), v3.dot(s.prevV, v)) / DEG;
            s.prevV = v;
          }
        }
        return [s.angle];
      }
      const a = Math.atan2(-(y - s.c[1]), x - s.c[0]);
      let d = a - s.prevA;
      d -= Math.round(d / (2 * Math.PI)) * 2 * Math.PI;
      s.prevA = a;
      const sign = s.con.kind === 'axis' && v3.dot(AXES[s.con.axis], this.basis.back) < 0 ? -1 : 1;
      s.angle += (sign * d) / DEG;
      return [s.angle];
    }
    const c = s.c;
    let f;
    if (s.con.kind === 'axis') f = ((x - c[0]) * s.u[0] + (y - c[1]) * s.u[1]) / s.p0;
    else f = Math.hypot(x - c[0], y - c[1]) / s.d0;
    return [Math.log(clamp(f, 0.01, 1000))];
  }

  _sessionUpdate(x, y) {
    const s = this.session;
    if (!s) return;
    s.lastX = x;
    s.lastY = y;
    const raw = this._sessionRaw(x, y);
    if (raw) {
      // Shift: a tenth of the motion from where it was pressed (fine)
      const shift = this.mouse.shift;
      if (!s.fine || s.fine.shift !== shift || s.fine.raw.length !== raw.length) {
        s.fine = { shift, raw: raw.slice(), eff: s.eff && s.eff.length === raw.length ? s.eff.slice() : raw.slice() };
      }
      s.eff = raw.map((r, i) => s.fine.eff[i] + (r - s.fine.raw[i]) * (shift ? 0.1 : 1));
    }
    this._sessionValue();
    this._sessionApply();
    this._emitLive(false, false);
  }

  // the transform as the command will get it: snapped (Ctrl/Cmd) or typed
  _sessionValue() {
    const s = this.session, eff = s.eff, snap = this.mouse.ctrl;
    const typed = s.typed !== '' && s.typed !== '-' && s.typed !== '.' ? Number(s.typed) : NaN;
    const r4 = (x) => Math.round(x * 1e4) / 1e4;
    if (s.op === 'move') {
      let d = [0, 0, 0];
      if (s.con.kind === 'axis') {
        let t = eff ? eff[0] : 0;
        if (Number.isFinite(typed)) t = typed;
        else if (snap) t = Math.round(t * 10) / 10;
        d[s.con.axis] = t;
      } else if (Number.isFinite(typed)) {            // a number with no axis goes along X (the plane's first axis), as Blender
        d[s.con.kind === 'plane' ? (s.con.axis + 1) % 3 : 0] = typed;
      } else if (eff) {
        d = eff.slice();
        if (snap) d = d.map((x) => Math.round(x * 10) / 10);
      }
      s.value = d.map((x) => r4(x) || 0);
      s.moveDelta = s.value;
    } else if (s.op === 'rotate') {
      let deg = eff ? eff[0] : 0;
      if (Number.isFinite(typed)) deg = typed;
      else if (snap) deg = Math.round(deg / 15) * 15;
      const axis = s.con.kind === 'axis' ? AXES[s.con.axis].slice() : this.basis.back.map((x) => Math.round(x * 1e6) / 1e6);
      s.value = { axis: v3.norm(axis), degrees: Math.round(deg * 1e3) / 1e3 || 0 };
    } else {
      let f = eff ? Math.exp(eff[0]) : 1;
      if (Number.isFinite(typed)) f = typed;
      else if (snap) f = Math.max(0.1, Math.round(f * 10) / 10);
      f = clamp(Math.abs(f) || 0.001, 0.001, 1000);
      f = r4(f) || 0.001;
      if (s.con.kind === 'axis') { const v = [1, 1, 1]; v[s.con.axis] = f; s.value = v; }
      else if (s.con.kind === 'plane') { const v = [f, f, f]; v[s.con.axis] = 1; s.value = v; }
      else s.value = f;
    }
  }

  // the preview: the session's world transform applied to the object (and what hangs under it)
  _sessionApply() {
    const s = this.session;
    if (!s || s.value == null) return;
    const D = this.sessD || (this.sessD = new Float64Array(16));
    const R = s.op === 'rotate' ? axisAngleMat3(s.value.axis, s.value.degrees) : null;
    const f = s.op === 'scale' ? (Array.isArray(s.value) ? s.value : [s.value, s.value, s.value]) : null;
    for (const m of s.members) {
      if (s.op === 'move') {
        mIdent(D);
        D[12] = s.value[0]; D[13] = s.value[1]; D[14] = s.value[2];
      } else if (s.op === 'rotate') {
        mAbout(D, m.pivot, R);
        if (m.grounded) {                     // the command puts a grounded object back on the floor
          const z = this._minZ(m.name, D, m.base.get(m.name));
          if (z != null) D[14] -= z;
        }
      } else {
        mAbout(D, m.scalePivot, [[f[0], 0, 0], [0, f[1], 0], [0, 0, f[2]]]);
      }
      this._applyPreview(D, m.base);
    }
  }

  // lowest world z of an object's points under D @ base (exact up to 1.5M points, sampled beyond)
  _minZ(name, D, base) {
    const rec = this.byName.get(name), e = rec && rec.key ? this.geo.get(rec.key) : null;
    if (!e || !e.pos || !base) return null;
    const r = [0, 1, 2, 3].map((j) => D[2] * base[j * 4] + D[6] * base[j * 4 + 1] + D[10] * base[j * 4 + 2] + D[14] * base[j * 4 + 3]);
    const p = e.pos, n = p.length / 3, step = n > 1500000 ? Math.ceil(n / 1500000) : 1;
    let mn = Infinity;
    for (let i = 0; i < n; i += step) {
      const z = r[0] * p[3 * i] + r[1] * p[3 * i + 1] + r[2] * p[3 * i + 2] + r[3];
      if (z < mn) mn = z;
    }
    return Number.isFinite(mn) ? mn : null;
  }

  _applyPreview(D, base) {
    for (const [name, B] of base) {
      const rec = this.byName.get(name);
      if (!rec) continue;
      rec.preview = rec.preview || new Float64Array(16);
      rec.delta = rec.delta || new Float64Array(16);
      rec.pnmat = rec.pnmat || new Float64Array(9);
      mMul(rec.preview, D, B);
      // delta relative to the summary's own matrix, for bounds and pivots
      const inv = this.tmpInv || (this.tmpInv = new Float64Array(16));
      if (mInvert(inv, rec.world)) mMul(rec.delta, rec.preview, inv);
      else rec.delta.set(D);
      rec.pdet = mNormal3(rec.pnmat, rec.preview);
      rec.pscale = Math.cbrt(Math.abs(rec.pdet)) || 1;
      rec.mvFrame = -1;
    }
    this.requestRender();
  }

  _clearPreviews() {
    for (const rec of this.objs) {
      if (rec.preview) { rec.preview = null; rec.delta = null; rec.mvFrame = -1; }
    }
  }

  // names: every object the preview moved on its own (the visible selected ones that are not under another of them;
  // for a resize, those that resize): the page sends a line for each of these and no others. The active one may
  // not be among them (it follows a selected parent).
  _sessionT(done, cancelled) {
    const s = this.session;
    const names = s.members.map((m) => m.name);
    if (s.op === 'move') return { name: s.name, names, op: 'move', delta: cancelled ? [0, 0, 0] : s.value.slice(), done, cancelled };
    if (s.op === 'rotate') return { name: s.name, names, op: 'rotate', axis: s.value.axis.slice(), degrees: cancelled ? 0 : s.value.degrees, done, cancelled };
    const f = cancelled ? 1 : s.value;
    return { name: s.name, names, op: 'scale', factor: Array.isArray(f) ? f.slice() : f, done, cancelled };
  }

  _sessionText() {
    const s = this.session, ax = s.con.kind === 'axis' ? ' ' + 'XYZ'[s.con.axis] : s.con.kind === 'plane' ? ` ${'XYZ'.replace('XYZ'[s.con.axis], '')} plane` : '';
    let t;
    if (s.op === 'move') {
      t = s.con.kind === 'axis' ? `Move${ax}  ${fmt(s.value[s.con.axis], 3)} m` : `Move${ax}  ${s.value.map((x) => fmt(x, 3)).join(', ')} m`;
    } else if (s.op === 'rotate') {
      t = `Turn${ax || ' (view)'}  ${fmt(s.value.degrees, 2)}°`;
    } else {
      t = Array.isArray(s.value) ? `Resize${ax}  ×${fmt(Math.max(...s.value.map((x) => (x === 1 ? 0 : x))) || 1, 3)}` : `Resize  ×${fmt(s.value, 3)}`;
    }
    if (s.typed) t += `   [${s.typed}]`;
    const hint = s.modal ? 'X Y Z: axis · Shift+X: plane · type a number · Ctrl: snap · Shift: fine · Enter/click: apply · Esc: cancel'
      : 'Ctrl: snap · Shift: fine · Esc: cancel';
    return { text: t, hint };
  }

  _emitLive(done, cancelled) {
    const s = this.session;
    if (!s || s.value == null) return;
    const t = this._sessionT(done, cancelled);
    const { text, hint } = this._sessionText();
    t.text = text;
    t.hint = hint;
    t.modal = s.modal;
    this._emit('onTransformLive', t);
    if (done) this._hud(null);
    else if (this.cb.hud === true || (this.cb.hud !== false && typeof this.cb.onTransformLive !== 'function')) this._hud(`${text}\n${hint}`);
  }

  _endSession(commit) {
    const s = this.session;
    if (!s) return;
    let changed = false;
    if (commit && s.value != null) {
      if (s.op === 'move') changed = s.value.some((x) => Math.abs(x) > 1e-9);
      else if (s.op === 'rotate') changed = Math.abs(s.value.degrees) > 1e-6;
      else changed = (Array.isArray(s.value) ? s.value : [s.value]).some((x) => Math.abs(x - 1) > 1e-6);
    }
    this._emitLive(true, !changed);
    const t = changed ? this._sessionT(true, false) : null;
    this.session = null;
    this.canvas.style.cursor = '';
    if (changed) {
      // keep showing the moved object until setScene() brings the server's result (or give up later)
      const timer = setTimeout(() => {
        if (this.pending && this.pending.timer === timer) { this.pending = null; this._clearPreviews(); this.requestRender(); }
      }, PENDING_MS);
      this.pending = { name: s.name, timer };
      delete t.done; delete t.cancelled;
      this._emit('onTransform', t);
    } else {
      this._clearPreviews();
    }
    this.requestRender();
  }

  // ========================================================================================== input

  _on(target, type, fn, opt) {
    target.addEventListener(type, fn, opt);
    this.listeners.push([target, type, fn, opt]);
  }

  _listen() {
    const c = this.canvas;
    if (!c || !c.addEventListener) return;
    this._on(c, 'pointerdown', (e) => this._onDown(e));
    this._on(c, 'pointermove', (e) => this._onMove(e));
    this._on(c, 'pointerup', (e) => this._onUp(e));
    this._on(c, 'pointercancel', (e) => this._onCancel(e));
    this._on(c, 'pointerleave', () => { this.mouse.inside = false; clearTimeout(this.hoverTimer); this._setHover(null); if (this.gzHover) { this.gzHover = null; this.requestRender(); } if (this.rigCursor && !this.rigDrag) { this.rigCursor = null; this.requestRender(); } });
    this._on(c, 'pointerenter', () => { this.mouse.inside = true; });
    this._on(c, 'wheel', (e) => this._onWheel(e), { passive: false });
    this._on(c, 'contextmenu', (e) => e.preventDefault());
    this._on(c, 'keydown', (e) => this._onKey(e));
    this._on(c, 'keyup', (e) => this._onKeyUp(e));
    this._on(c, 'blur', () => { if (this.session && this.session.modal) this._endSession(false); });
    this._on(window, 'blur', () => this._dropDrag());
    this._on(c, 'lostpointercapture', (e) => { if (this.drag && this.drag.id === e.pointerId) this._dropDrag(); });
    this._on(c, 'gesturestart', (e) => { e.preventDefault(); this.gestureScale = 1; this.wheel.gestureT = performance.now(); });
    this._on(c, 'gesturechange', (e) => {
      e.preventDefault();
      const f = (this.gestureScale || 1) / (e.scale || 1);
      this.gestureScale = e.scale || 1;
      this.wheel.gestureT = performance.now();
      const p = this._local(e);
      this._dolly(f, p.x, p.y);
    });
    this._on(c, 'gestureend', (e) => e.preventDefault());
    this._on(c, 'webglcontextlost', (e) => {
      e.preventDefault();
      this.lost = true;
      if (this.raf) cancelAnimationFrame(this.raf);
      this.raf = 0;
      this.hoverReq = null;
    });
    this._on(c, 'webglcontextrestored', () => this._restore());
    this._on(window, 'pointermove', (e) => { if (this.session && this.session.modal && e.target !== c) this._onMove(e); });
    this._on(window, 'pointerdown', (e) => { if (this.session && this.session.modal && e.target !== c) this._endSession(false); }, true);
    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObs = new ResizeObserver(() => this.requestRender());
      this.resizeObs.observe(c);
    } else {
      this._on(window, 'resize', () => this.requestRender());
    }
    this._on(window, 'resize', () => this.requestRender());
    this._watchPixelRatio();
  }

  // a different screen (pixel ratio) fires no resize: watch the resolution media query, again after each change
  _watchPixelRatio() {
    if (typeof matchMedia !== 'function' || this.disposed) return;
    const mq = matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
    const fn = () => { mq.removeEventListener('change', fn); this.requestRender(); this._watchPixelRatio(); };
    mq.addEventListener('change', fn);
    this.listeners.push([mq, 'change', fn, undefined]);
  }

  // a drag that lost its pointer (window switched, capture lost): a gizmo drag is cancelled, not applied
  _dropDrag() {
    const d = this.drag;
    if (!d) return;
    this.drag = null;
    if (d.mode === 'gizmo' && this.session && !this.session.modal) this._endSession(false);
    this.canvas.style.cursor = '';
  }

  _restore() {
    if (this.disposed) return;
    this.lost = false;
    try {
      this.T = null;
      this.P = null;
      this.textures.clear();
      this._initResources();
      for (const e of this.geo.values()) {
        e.gl = null;
        if (e.kind === 'splats') e.sorts = [];
        this._upload(e);
      }
      this._buildIcons();
      this.ok = true;
      this.requestRender();
    } catch (err) {
      this.ok = false;
      this.error = String(err.message || err);
      this._message(`The 3D view stopped: ${this.error}`);
    }
  }

  _local(e) {
    const r = this.canvas.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  }

  _mods(e) {
    this.mouse.shift = !!e.shiftKey;
    this.mouse.ctrl = !!(e.ctrlKey || e.metaKey);
  }

  _onDown(e) {
    if (!this.ok || this.lost) return;
    this._mods(e);
    const p = this._local(e);
    try { this.canvas.focus({ preventScroll: true }); } catch (_) { this.canvas.focus(); }
    if (this.session && this.session.modal) {             // click applies, right-click cancels
      e.preventDefault();
      this._endSession(e.button === 0);
      return;
    }
    if (e.pointerType === 'touch') {
      this.touches.set(e.pointerId, p);
      try { this.canvas.setPointerCapture(e.pointerId); } catch (_) { /* gone */ }
      if (this.touches.size === 2) {
        this.drag = null;
        const [a, b] = [...this.touches.values()];
        this.pinch = { d: Math.hypot(a.x - b.x, a.y - b.y) || 1, mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2 };
        return;
      }
      if (this.touches.size > 2) return;
    }
    if (this.drag && this.drag.id === e.pointerId && e.pointerType !== 'touch') {   // its pointerup never came
      if (this.drag.mode === 'gizmo') this._endSession(false);
      this.drag = null;
    }
    if (this.drag || this.session) return;
    if (e.pointerType !== 'touch' || this.touches.size === 1) { if (this._rigPointerDown(e, p)) return; }
    if (e.button === 0 && !e.altKey && !e.shiftKey) {
      const h = this._gizmoHit(p.x, p.y);
      if (h) {
        const op = this.gz.op;
        if (this._startSession(op, false, h, p.x, p.y)) {
          this.drag = { id: e.pointerId, mode: 'gizmo' };
          try { this.canvas.setPointerCapture(e.pointerId); } catch (_) { /* gone */ }
          e.preventDefault();
          return;
        }
      }
    }
    const button = e.button === 0 && e.ctrlKey && IS_MAC ? 2 : e.button;   // Ctrl+click on a Mac: the context menu
    this.drag = { id: e.pointerId, mode: 'pending', button, x0: p.x, y0: p.y, x: p.x, y: p.y,
      shift: e.shiftKey, alt: e.altKey, touch: e.pointerType === 'touch' };
    try { this.canvas.setPointerCapture(e.pointerId); } catch (_) { /* gone */ }
    if (e.button !== 0) e.preventDefault();
  }

  _onMove(e) {
    if (!this.ok || this.lost) return;
    this._mods(e);
    const p = this._local(e);
    this.mouse.x = p.x;
    this.mouse.y = p.y;
    if (this.session) {
      this._sessionUpdate(p.x, p.y);
      return;
    }
    if (this.rigDrag) { this._rigMove(p.x, p.y); return; }
    if (e.pointerType === 'touch' && this.touches.has(e.pointerId)) {
      this.touches.set(e.pointerId, p);
      if (this.pinch && this.touches.size === 2) {
        const [a, b] = [...this.touches.values()];
        const d = Math.hypot(a.x - b.x, a.y - b.y) || 1, mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
        this._pan(mx - this.pinch.mx, my - this.pinch.my);
        this._dolly(this.pinch.d / d, mx, my);
        this.pinch = { d, mx, my };
        return;
      }
    }
    const d = this.drag;
    if (d && d.id === e.pointerId) {
      if (d.mode === 'pending') {
        if (Math.hypot(p.x - d.x0, p.y - d.y0) < (d.touch ? 6 : 3)) return;
        d.mode = d.button === 1 || d.button === 2 || (d.button === 0 && d.shift) ? 'pan' : 'orbit';
        this.canvas.style.cursor = d.mode === 'pan' ? 'move' : 'grabbing';
        this._setHover(null);
      }
      const dx = p.x - d.x, dy = p.y - d.y;
      d.x = p.x;
      d.y = p.y;
      if (d.mode === 'orbit') this._orbit(dx, dy);
      else if (d.mode === 'pan') this._pan(dx, dy);
      return;
    }
    if (e.buttons) return;
    if (this.rig.mode === 'weights' && this._rigOn()) {      // the brush follows the mouse over the mesh
      this.rigCursor = this.rig.bone >= 0 ? this._rigSurface(p.x, p.y) : null;
      this.requestRender();
    }
    // hover: gizmo handles at once, objects when the mouse rests
    this.mouse.inside = true;
    const h = this._gizmoHit(p.x, p.y);
    const key = (x) => (x ? `${x.type}${x.axis}` : '');
    if (key(h) !== key(this.gzHover)) { this.gzHover = h; this.requestRender(); }
    this.canvas.style.cursor = h ? 'grab' : '';
    clearTimeout(this.hoverTimer);
    if (typeof this.cb.onHover === 'function') this.hoverTimer = setTimeout(() => this._hoverPick(), 70);
  }

  _onUp(e) {
    if (!this.ok || this.lost) return;
    this._mods(e);
    if (e.pointerType === 'touch') {
      this.touches.delete(e.pointerId);
      if (this.touches.size < 2) this.pinch = null;
    }
    if (this.rigDrag && !this.rigDrag.modal && this.rigDrag.id === e.pointerId) { this._rigFinish(true); return; }
    const d = this.drag;
    if (!d || d.id !== e.pointerId) return;
    this.drag = null;
    try { this.canvas.releasePointerCapture(e.pointerId); } catch (_) { /* gone */ }
    this.canvas.style.cursor = '';
    if (d.mode === 'gizmo') { this._endSession(true); return; }
    if (d.mode !== 'pending') return;
    const p = this._local(e);
    if (d.button === 0) {
      // Alt-click again on the same spot: the next object behind
      let exclude = null;
      if (d.alt && this.altCycle && Math.hypot(p.x - this.altCycle.x, p.y - this.altCycle.y) < 4) exclude = this.altCycle.names;
      let name = this._pick(p.x, p.y, exclude);
      if (d.alt) {
        if (!name && exclude && exclude.size) { exclude = null; name = this._pick(p.x, p.y, null); }
        this.altCycle = { x: p.x, y: p.y, names: new Set(exclude || []) };
        if (name) this.altCycle.names.add(name);
      } else this.altCycle = null;
      this._emit('onSelect', name, { shift: !!(e.shiftKey || e.metaKey || e.ctrlKey) });
    } else if (d.button === 2) {
      const name = this._pick(p.x, p.y, null);
      this._emit('onContextMenu', { name, x: e.clientX, y: e.clientY });
    }
  }

  _onCancel(e) {
    if (this.rigDrag && this.rigDrag.id === e.pointerId) this._rigFinish(false);
    this.touches.delete(e.pointerId);
    this.pinch = null;
    if (this.drag && this.drag.id === e.pointerId) {
      if (this.drag.mode === 'gizmo') this._endSession(false);
      this.drag = null;
    }
    this.canvas.style.cursor = '';
  }

  _onWheel(e) {
    e.preventDefault();
    if (!this.ok || this.lost || this.session) return;
    const mode = e.deltaMode;                            // (read first: Firefox then reports lines for a mouse)
    const p = this._local(e);
    let dx = e.deltaX, dy = e.deltaY;
    if (mode === 1) { dx *= 16; dy *= 16; } else if (mode === 2) { dx *= 400; dy *= 400; }
    const now = performance.now();
    if (e.ctrlKey) {                                     // trackpad pinch (Chrome, Firefox)
      if (now - this.wheel.gestureT < 300) return;       // Safari already pinches through gesture events
      this._dolly(Math.exp(clamp(dy, -50, 50) * 0.01), p.x, p.y);
      return;
    }
    // a trackpad scroll orbits (Shift pans); a mouse wheel zooms. Decided once per gesture.
    if (now - this.wheel.t > 220) this.wheel.mode = wheelKind(e);
    this.wheel.t = now;
    if (this.wheel.mode === 'trackpad') {
      if (e.shiftKey) this._pan(-dx, -dy);
      else this._orbit(-dx * 0.6, -dy * 0.6);
    } else {
      this._dolly(Math.exp(clamp(dy || dx, -400, 400) * 0.0012), p.x, p.y);
    }
  }

  _onKey(e) {
    if (!this.ok || this.lost) return;
    this._mods(e);
    const s = this.session;
    const k = e.key, lower = k.length === 1 ? k.toLowerCase() : k;
    const consume = () => { e.preventDefault(); e.stopPropagation(); };
    if (!s && this._rigKey(e, lower)) { consume(); return; }
    if (s) {
      if (k === 'Escape') { consume(); this._endSession(false); return; }
      if (!s.modal) {
        if (k === 'Shift' || k === 'Control' || k === 'Meta') this._sessionUpdate(s.lastX, s.lastY);
        return;
      }
      if (k === 'Enter') { consume(); this._endSession(true); return; }
      if (lower === 'x' || lower === 'y' || lower === 'z') {
        consume();
        const axis = 'xyz'.indexOf(lower), kind = e.shiftKey ? 'plane' : 'axis';
        s.con = s.con.kind === kind && s.con.axis === axis ? { kind: 'none', axis: -1 } : { kind, axis };
        if (s.op === 'rotate' && s.con.kind === 'plane') s.con = { kind: 'axis', axis };
        s.ringPlane = false;
        this._sessionRefs();
        this.mouse.shift = false;
        this._sessionUpdate(s.lastX, s.lastY);
        return;
      }
      if (/^[0-9]$/.test(k) || k === '.' || k === ',' || k === '-' || k === 'Backspace') {
        consume();
        if (k === 'Backspace') s.typed = s.typed.slice(0, -1);
        else if (k === '-') s.typed = s.typed.startsWith('-') ? s.typed.slice(1) : '-' + s.typed;
        else if (s.typed.length < 12) s.typed += k === ',' ? '.' : k;
        this._sessionUpdate(s.lastX, s.lastY);
        return;
      }
      if (k === 'Shift' || k === 'Control' || k === 'Meta') { this._sessionUpdate(s.lastX, s.lastY); return; }
      consume();                                         // nothing else happens during a modal move
      return;
    }
    if (e.metaKey) return;                               // Cmd shortcuts belong to the page
    const code = e.code || '';
    const opposite = e.ctrlKey || e.altKey;
    const digit = /^(Digit|Numpad)([0-9])$/.exec(code);
    if (!e.ctrlKey && !e.altKey && (lower === 'g' || lower === 'r' || lower === 's') && !e.repeat) {
      const op = lower === 'g' ? 'move' : lower === 'r' ? 'rotate' : 'scale';
      if (!this._activeRec()) return;
      consume();
      const x = this.mouse.x >= 0 ? this.mouse.x : (this.cssW || 0) / 2, y = this.mouse.y >= 0 ? this.mouse.y : (this.cssH || 0) / 2;
      this._startSession(op, true, null, x, y);
      return;
    }
    if (!e.ctrlKey && !e.altKey && (lower === 'f' || code === 'NumpadDecimal')) {
      consume();
      this.frame(this.selection.length ? this.selection : null);
      return;
    }
    if (k === 'Home' || (lower === 'a' && !e.ctrlKey && !e.altKey && !e.shiftKey)) { consume(); this.frame(null); return; }
    if (digit) {
      const n = digit[2];
      const views = { 1: opposite ? 'back' : 'front', 3: opposite ? 'left' : 'right', 7: opposite ? 'bottom' : 'top' };
      if (views[n]) { consume(); this.setView(views[n]); return; }
      if (n === '5' && !opposite) { consume(); this.toggleOrtho(); return; }
      if (n === '0' && !opposite) { consume(); this.setView('camera'); return; }
    }
  }

  _onKeyUp(e) {
    this._mods(e);
    const s = this.session;
    if (s && (e.key === 'Shift' || e.key === 'Control' || e.key === 'Meta')) this._sessionUpdate(s.lastX, s.lastY);
  }

  // ========================================================================================== rigs
  // The rig tools (chimera3d/rig.py on the server; rigview.js here). this.rig: what the page asked for (setRig):
  // the rigged object, the mode (off; pose: the rest pose or a clip at a time, skinned here; fit: the mesh as it was
  // bound and the bones in it, to turn or move; weights: the mesh as bound coloured by the chosen bone's weights,
  // to paint), the chosen bone, mirror, the clip and time, and the brush. Edits are reported (onRigEdit, onRigPaint)
  // and the page turns them into bone/weights commands; their result comes back as a new geometry blob.

  /** {name, mode: off|pose|fit|weights, bone, mirror, clip, t, playing, speed, tool: turn|move, brush: {mode,
   *  radius, strength, value}}: fields left out keep their value. */
  setRig(o) {
    if (!o || typeof o !== 'object') return;
    const r = this.rig, before = `${r.name}|${r.mode}`;
    if ('name' in o) r.name = typeof o.name === 'string' ? o.name : null;
    if ('mode' in o) r.mode = ['off', 'pose', 'fit', 'weights'].includes(o.mode) ? o.mode : 'off';
    if ('bone' in o) r.bone = Number.isInteger(o.bone) ? o.bone : -1;
    if ('mirror' in o) r.mirror = !!o.mirror;
    if ('clip' in o) r.clip = Number.isInteger(o.clip) ? o.clip : -1;
    if ('t' in o) r.t = num(o.t, 0);
    if ('playing' in o) r.playing = !!o.playing;
    if ('speed' in o) r.speed = clamp(num(o.speed, 1), 0.05, 4);
    if ('tool' in o) r.tool = o.tool === 'move' ? 'move' : 'turn';
    if ('showBones' in o) r.showBones = o.showBones !== false;
    if (o.brush && typeof o.brush === 'object') {
      const b = r.brush;
      if (['add', 'subtract', 'set', 'smooth'].includes(o.brush.mode)) b.mode = o.brush.mode;
      if (num(o.brush.radius, 0) > 0) b.radius = o.brush.radius;
      if ('strength' in o.brush) b.strength = clamp(num(o.brush.strength, b.strength), 0, 1);
      if ('value' in o.brush) b.value = clamp(num(o.brush.value, b.value), 0, 1);
    }
    if (before !== `${r.name}|${r.mode}`) { this._rigCancel(); this.rigCursor = null; }
    if (r.mode === 'off' || !r.playing) this.rigLast = 0;
    this.rigDirty = true;
    if (this.session && this._rigOn()) this._endSession(false);
    this.requestRender();
  }

  /** What the rig tools show now: {mode, t, playing, clips, bones} (null without a rigged object). */
  rigState() {
    const rd = this._rigData();
    if (!rd) return null;
    return { mode: this.rig.mode, t: this.rig.t, playing: this.rig.playing, bone: this.rig.bone,
      clips: rd.clips.map((c) => ({ name: c.name, start: c.start, end: c.end })), bones: rd.names.slice() };
  }

  _rigRec() { const n = this.rig.name; const rec = n ? this.byName.get(n) : null; return rec && rec.kind === 'mesh' && rec.visible ? rec : null; }

  _rigData() {
    const rec = this._rigRec();
    const e = rec && rec.key ? this.geo.get(rec.key) : null;
    return e && e.rig ? e.rig : null;
  }

  _rigOn() { return this.rig.mode !== 'off' && !!this._rigData(); }

  // every frame: the clip moves on, the GPU buffers hold the pose or the mesh as bound, and the heat colours
  _rigUpdate(now) {
    const r = this.rig, rec = this._rigRec();
    const e = rec && rec.key ? this.geo.get(rec.key) : null;
    const rd = e && e.rig && e.gl ? e.rig : null;
    if (this.rigShown && this.rigShown !== e) { this._rigRestore(this.rigShown); this.rigShown = null; }
    if (!rd || r.mode === 'off') {
      if (e && e.rig) this._rigRestore(e);
      this.rigShown = null;
      return false;
    }
    this.rigShown = e;
    let animating = false;
    if (r.mode === 'pose' && r.playing && r.clip >= 0 && rd.clips[r.clip]) {
      const c = rd.clips[r.clip], s = Math.min(c.start, 0), len = Math.max(c.end - s, 1e-3);
      const dt = this.rigLast ? (now - this.rigLast) / 1000 : 0;
      this.rigLast = now;
      r.t = s + ((((r.t - s) + dt * r.speed) % len) + len) % len;
      this.rigDirty = true;
      animating = true;
      if (now - (this.rigTold || 0) > 90) { this.rigTold = now; this._emit('onRigTime', r.t); }
    }
    const A = e.parsed.arrays;
    // pose: the mesh as bound, skinned here; bones and weights: the mesh as bound (its own vertices when that is its
    // rest pose: 'stored', as uploaded)
    const sig = r.mode === 'pose' ? `pose|${r.clip}|${r.t}` : e.bindP ? 'bind' : 'stored';
    if (this.rigDirty || e.rigSig !== sig) {
      if (r.mode === 'pose') {
        const worlds = rd.worlds(rd.poseTRS(r.clip, r.t));
        if (!e.skinP) { e.skinP = new Float32Array(A.positions.length); e.skinN = new Float32Array(A.positions.length); }
        rd.skin(this._rigBindP(e), e.hasNormals ? this._rigBindN(e) : null, rd.skinMats(worlds), e.skinP, e.hasNormals ? e.skinN : null);
        this._rigBuffers(e, e.skinP, e.hasNormals ? e.skinN : null);
        e.rigWorlds = worlds;
      } else {
        if (e.rigSig !== sig) this._rigBuffers(e, this._rigBindP(e), e.hasNormals ? this._rigBindN(e) : null);
        e.rigWorlds = null;
      }
      e.rigSig = sig;
    }
    if (r.mode === 'weights' && r.bone >= 0 && r.bone < rd.nJoints) {
      if (!e.rigHeat || e.rigHeat.bone !== r.bone || this.rigDirty) {
        const w = this.rigDrag && this.rigDrag.kind === 'paint' ? this.rigDrag.w : rd.boneWeights(r.bone);
        this._rigHeat(e, r.bone, w);
      }
    } else if (e.rigHeat) this._rigHeatOff(e);
    this.rigDirty = false;
    return animating;
  }

  // the mesh as bound (positions, normals): sent apart when its bind pose is not its rest pose, else its own
  _rigBindP(e) { return e.bindP || e.parsed.arrays.positions; }

  _rigBindN(e) { return e.bindP ? (e.bindN || e.parsed.arrays.normals) : e.parsed.arrays.normals; }

  _rigBuffers(e, P, N) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, e.gl.posBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, P);
    if (N && e.gl.nrmBuf) { gl.bindBuffer(gl.ARRAY_BUFFER, e.gl.nrmBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, N); }
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  _rigHeat(e, bone, w) {
    const gl = this.gl;
    e.rigHeatBytes = heatColors(w, e.rigHeatBytes);
    if (!e.gl.heatBuf) { e.gl.heatBuf = gl.createBuffer(); e.gl.bufs.push(e.gl.heatBuf); }
    gl.bindVertexArray(e.gl.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, e.gl.heatBuf);
    gl.bufferData(gl.ARRAY_BUFFER, e.rigHeatBytes, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    e.rigHeat = { bone };
  }

  _rigHeatOff(e) {
    const gl = this.gl;
    if (!e.gl || !e.gl.vao) { e.rigHeat = null; return; }
    gl.bindVertexArray(e.gl.vao);
    if (e.hasColors && e.gl.colBuf) {
      gl.bindBuffer(gl.ARRAY_BUFFER, e.gl.colBuf);
      gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, 0, 0);
    } else gl.disableVertexAttribArray(2);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    e.rigHeat = null;
  }

  _rigRestore(e) {
    if (!e || !e.gl || !this.gl || this.gl.isContextLost()) return;
    if (e.rigSig && e.rigSig !== 'stored') this._rigBuffers(e, e.parsed.arrays.positions, e.hasNormals ? e.parsed.arrays.normals : null);
    e.rigSig = 'stored';
    e.rigWorlds = null;
    if (e.rigHeat) this._rigHeatOff(e);
  }

  // where each joint is drawn (object space): posed, or as bound (with a running edit's preview)
  _rigHeads(e, rd) {
    if (this.rig.mode === 'pose' && e.rigWorlds) return rd.heads(e.rigWorlds);
    const over = this.rigDrag && this.rigDrag.bind ? this.rigDrag.bind : this.rigPending ? this.rigPending.bind : null;
    return rd.heads(null, over);
  }

  // the skeleton over the view: bones from each joint to the ones under it, the chosen bone (and its other side)
  // lit, and the brush's circle where it would paint
  _rigOverlay() {
    if (!this._rigOn() || (this.rig.showBones === false && this.rig.mode === 'pose')) { this.rigScreen = null; return; }
    const rec = this._rigRec(), e = this.geo.get(rec.key), rd = e.rig, k = this.px;
    const W = this._drawWorld(rec), heads = this._rigHeads(e, rd), J = rd.nJoints;
    const scr = new Float64Array(J * 3);
    for (let j = 0; j < J; j++) {
      const p = xformPoint(W, [heads[3 * j], heads[3 * j + 1], heads[3 * j + 2]]);
      const s = this._project(p);
      scr[3 * j] = s[0]; scr[3 * j + 1] = s[1]; scr[3 * j + 2] = s[2];
    }
    this.rigScreen = scr;
    const sel = this.rig.bone, mir = this.rig.mirror && sel >= 0 ? rd.mirror[sel] : -1;
    const hot = new Set(sel >= 0 ? [sel] : []);
    if (mir >= 0 && mir !== sel) hot.add(mir);
    const lit = [1.0, 0.62, 0.26], dim = [0.86, 0.88, 0.92];
    for (let pass = 0; pass < 2; pass++) {                 // (lit bones drawn last, over the others)
      for (let j = 0; j < J; j++) {
        const p = rd.parentJoint[j];
        if (p < 0 || !(scr[3 * j + 2] > 0) || !(scr[3 * p + 2] > 0)) continue;
        const on = hot.has(p);
        if ((pass === 1) !== on) continue;
        this._uiLine(scr[3 * p] * k, scr[3 * p + 1] * k, scr[3 * j] * k, scr[3 * j + 1] * k, (on ? 3 : rd.leaf[j] ? 1.2 : 2) * k,
          on ? lit : dim, on ? 1 : rd.leaf[j] ? 0.45 : 0.75);
      }
    }
    for (let j = 0; j < J; j++) {
      if (!(scr[3 * j + 2] > 0)) continue;
      const on = hot.has(j), x = scr[3 * j] * k, y = scr[3 * j + 1] * k;
      const rad = (on ? 5 : rd.leaf[j] ? 2 : 3.2) * k;
      this._uiCircle(x, y, rad, (on ? 3 : 1.6) * k, on ? lit : dim, on ? 1 : rd.leaf[j] ? 0.45 : 0.85);
    }
    const c = this.rigCursor;
    if (c && this.rig.mode === 'weights' && c.r > 0) {
      this._uiCircle(c.x * k, c.y * k, c.r * k, 1.4 * k, [1, 1, 1], 0.9);
      this._uiCircle(c.x * k, c.y * k, Math.max(c.r * (1 - this.rig.brush.strength * 0.6), 2) * k, 1 * k, [1, 1, 1], 0.4);
    }
  }

  // the joint (or the bone between a joint and one under it: that bone's joint) under a point (CSS px), or -1
  _rigHitJoint(x, y) {
    const scr = this.rigScreen, rd = this._rigData();
    if (!scr || !rd) return -1;
    let best = -1, bd = 9;
    for (let j = 0; j < rd.nJoints; j++) {
      if (!(scr[3 * j + 2] > 0)) continue;
      const d = Math.hypot(x - scr[3 * j], y - scr[3 * j + 1]) - (rd.leaf[j] ? 2 : 0);
      if (d < bd) { bd = d; best = j; }
    }
    if (best >= 0) return best;
    bd = 5;
    for (let j = 0; j < rd.nJoints; j++) {
      const p = rd.parentJoint[j];
      if (p < 0 || !(scr[3 * j + 2] > 0) || !(scr[3 * p + 2] > 0)) continue;
      const d = distSeg(x, y, [scr[3 * p], scr[3 * p + 1]], [scr[3 * j], scr[3 * j + 1]]);
      if (d < bd) { bd = d; best = p; }
    }
    return best;
  }

  // object space for the rigged object: its world matrix's inverse, and a ray through a point (CSS px)
  _rigObjectRay(x, y) {
    const rec = this._rigRec(), ray = this._ray(x, y);
    if (!rec || !ray) return null;
    const inv = M4.invert(this._drawWorld(rec));
    if (!inv) return null;
    const o = xformPoint(inv, ray.origin);
    const d = [inv[0] * ray.dir[0] + inv[4] * ray.dir[1] + inv[8] * ray.dir[2],
      inv[1] * ray.dir[0] + inv[5] * ray.dir[1] + inv[9] * ray.dir[2], inv[2] * ray.dir[0] + inv[6] * ray.dir[1] + inv[10] * ray.dir[2]];
    return { o, d, inv };
  }

  // the point of the mesh (as bound: where weights live) under a point (CSS px), and how many px the brush is
  _rigSurface(x, y) {
    const rec = this._rigRec(), e = rec && this.geo.get(rec.key);
    const rd = e && e.rig;
    const or = this._rigObjectRay(x, y);
    if (!rd || !or) return null;
    const A = e.parsed.arrays, shown = this.rig.mode === 'pose' && e.skinP ? e.skinP : this._rigBindP(e);
    const hit = raycast(or.o, or.d, shown, A.indices, e.indexCount);
    if (!hit) return null;
    const I = A.indices, a = I[3 * hit.tri] * 3, b = I[3 * hit.tri + 1] * 3, c = I[3 * hit.tri + 2] * 3, P = this._rigBindP(e);
    const w0 = 1 - hit.u - hit.v;
    const p = [w0 * P[a] + hit.u * P[b] + hit.v * P[c], w0 * P[a + 1] + hit.u * P[b + 1] + hit.v * P[c + 1],
      w0 * P[a + 2] + hit.u * P[b + 2] + hit.v * P[c + 2]];
    const wp = xformPoint(this._drawWorld(rec), [or.o[0] + or.d[0] * hit.t, or.o[1] + or.d[1] * hit.t, or.o[2] + or.d[2] * hit.t]);
    const sc = this._project(wp);
    const W = this._drawWorld(rec), scale = Math.cbrt(Math.abs(rec.det)) || 1;
    const rpx = (this.rig.brush.radius * scale) / Math.max(this._worldPerPx(wp), 1e-9);
    void W;
    return { p, x: sc[0], y: sc[1], r: rpx };
  }

  _rigPointerDown(e, p) {
    const r = this.rig;
    if (!this._rigOn() || e.button !== 0 || e.altKey) return false;
    if (this.rigDrag && this.rigDrag.modal) {                // a click ends R/G on a bone
      e.preventDefault();
      this._rigFinish(true);
      return true;
    }
    const rd = this._rigData();
    // (painting: a plain drag paints, even over a bone's line or joint; Shift-click picks a bone there)
    const j = r.mode !== 'weights' || e.shiftKey ? this._rigHitJoint(p.x, p.y) : -1;
    if (j >= 0) {
      e.preventDefault();
      if (r.mode === 'fit') {
        const turn = r.tool === 'turn' && rd.parentJoint[j] >= 0;
        const bone = turn ? rd.parentJoint[j] : j;
        r.bone = bone;
        this._emit('onRigBone', bone);
        this._rigStart(turn ? 'turn' : 'move', bone, p.x, p.y, false, j);
        this.rigDrag.id = e.pointerId;
        try { this.canvas.setPointerCapture(e.pointerId); } catch (_) { /* gone */ }
      } else {
        r.bone = j;
        this.rigDirty = true;
        this._emit('onRigBone', j);
      }
      this.requestRender();
      return true;
    }
    if (r.mode === 'weights' && r.bone >= 0 && !e.shiftKey) {
      const hit = this._rigSurface(p.x, p.y);
      if (!hit) return false;
      e.preventDefault();
      const ent = this.geo.get(this._rigRec().key);
      const w = rd.boneWeights(r.bone);
      this.rigDrag = { kind: 'paint', id: e.pointerId, path: [hit.p], w, bone: r.bone, last: hit.p };
      brushPreview(w, this._rigBindP(ent), hit.p, r.brush.radius, r.brush.strength, r.brush.mode, r.brush.value);
      this._rigHeat(ent, r.bone, w);
      this.rigCursor = hit;
      try { this.canvas.setPointerCapture(e.pointerId); } catch (_) { /* gone */ }
      this.requestRender();
      return true;
    }
    return false;
  }

  // a turn (about the bone's joint, in the view plane or about x/y/z) or a move (of its joint) of a bone
  _rigStart(kind, bone, x, y, modal, grabbed = -1) {
    const rec = this._rigRec(), e = this.geo.get(rec.key), rd = e.rig;
    const W = this._drawWorld(rec);
    const head = [rd.bind[bone][12], rd.bind[bone][13], rd.bind[bone][14]];
    const pw = xformPoint(W, head);
    const c = this._project(pw);
    this.rigDrag = { kind, bone, modal, x0: x, y0: y, x, y, pivotW: pw, c, axis: -1, grabbed, bind: rd.bind.slice(),
      value: 0, d: [0, 0, 0], inv: M4.invert(W) || M4.identity() };
    if (kind === 'move') {
      const n = this.basis.back;                            // (the view's plane through the joint)
      this.rigDrag.plane = n;
      const ray = this._ray(x, y);
      this.rigDrag.start = (ray && rayPlane(ray, pw, n)) || pw;
    }
    this._hud(kind === 'turn' ? `Turn ${rd.names[bone]}: move the mouse; X, Y or Z keeps to that axis; click to keep, Esc to cancel`
      : `Move ${rd.names[bone]}'s joint (the pivot): click to keep, Esc to cancel`, modal ? 0 : 1200);
  }

  _rigMove(x, y) {
    const g = this.rigDrag, rec = this._rigRec(), rd = this._rigData();
    if (!g || !rec || !rd) return;
    g.x = x; g.y = y;
    if (g.kind === 'paint') {
      const hit = this._rigSurface(x, y);
      this.rigCursor = hit;
      if (hit && v3.dist(hit.p, g.last) >= this.rig.brush.radius * 0.25) {
        const e = this.geo.get(rec.key), P = this._rigBindP(e);
        const steps = Math.max(1, Math.ceil(v3.dist(hit.p, g.last) / (this.rig.brush.radius * 0.25)));
        for (let s = 1; s <= steps; s++) {
          const q = v3.lerp(g.last, hit.p, s / steps);
          brushPreview(g.w, P, q, this.rig.brush.radius, this.rig.brush.strength, this.rig.brush.mode, this.rig.brush.value);
        }
        g.path.push(hit.p);
        g.last = hit.p;
        this._rigHeat(e, g.bone, g.w);
      }
      this.requestRender();
      return;
    }
    const lin = (v) => [g.inv[0] * v[0] + g.inv[4] * v[1] + g.inv[8] * v[2], g.inv[1] * v[0] + g.inv[5] * v[1] + g.inv[9] * v[2],
      g.inv[2] * v[0] + g.inv[6] * v[1] + g.inv[10] * v[2]];
    const subtreeOf = (b) => rd.subtree(b);
    const bind = rd.bind.slice();
    const mir = this.rig.mirror ? rd.mirror[g.bone] : g.bone;
    if (g.kind === 'turn') {
      const a0 = Math.atan2(g.y0 - g.c[1], g.x0 - g.c[0]), a1 = Math.atan2(y - g.c[1], x - g.c[0]);
      let deg = ((a1 - a0) * 180) / Math.PI;
      deg = ((deg + 540) % 360) - 180;
      if (this.mouse.ctrl) deg = Math.round(deg / 5) * 5;
      let axis;
      if (g.axis >= 0) {
        axis = AXES[g.axis].slice();
        const toCam = this.cam.ortho ? this.basis.back : v3.norm(v3.sub(this.eye, g.pivotW));
        const wa = v3.norm([this._drawWorld(rec)[0] * axis[0] + this._drawWorld(rec)[4] * axis[1] + this._drawWorld(rec)[8] * axis[2],
          this._drawWorld(rec)[1] * axis[0] + this._drawWorld(rec)[5] * axis[1] + this._drawWorld(rec)[9] * axis[2],
          this._drawWorld(rec)[2] * axis[0] + this._drawWorld(rec)[6] * axis[1] + this._drawWorld(rec)[10] * axis[2]]);
        if (v3.dot(wa, toCam) > 0) deg = -deg;
      } else {                                            // (the view's own axis: from the front view, exactly y)
        axis = v3.norm(lin(v3.scale(this.basis.back, -1)));
      }
      g.value = deg;
      g.axisVec = axis;
      const apply = (b, ax) => {
        const h = [rd.bind[b][12], rd.bind[b][13], rd.bind[b][14]];
        const m = rotationAbout(ax, deg, h);
        for (const k of subtreeOf(b)) bind[k] = mul4(new Float64Array(16), m, rd.bind[k]);
      };
      apply(g.bone, axis);
      if (mir !== g.bone) apply(mir, [axis[0], -axis[1], -axis[2]]);
      this._hud(`Turn ${rd.names[g.bone]}${mir !== g.bone ? ` and ${rd.names[mir]}` : ''} ${fmt(deg, 1)}°${g.axis >= 0 ? ` about ${'xyz'[g.axis]}` : ''}`, 0);
    } else {
      const ray = this._ray(x, y);
      let pw = ray ? rayPlane(ray, g.pivotW, g.plane) : null;
      if (!pw) return;
      let dw = v3.sub(pw, g.start);
      let d = lin(dw);
      if (g.axis >= 0) { const a = d[g.axis]; d = [0, 0, 0]; d[g.axis] = a; }
      g.d = d;
      const shift = (b, dd) => { for (const k of subtreeOf(b)) { const m = rd.bind[k].slice(); m[12] += dd[0]; m[13] += dd[1]; m[14] += dd[2]; bind[k] = m; } };
      shift(g.bone, d);
      if (mir !== g.bone) shift(mir, [-d[0], d[1], d[2]]);
      this._hud(`Move ${rd.names[g.bone]}'s joint ${d.map((v) => fmt(v * 100, 1)).join(', ')} cm`, 0);
    }
    g.bind = bind;
    this.requestRender();
  }

  _rigFinish(keep) {
    const g = this.rigDrag, rd = this._rigData();
    this.rigDrag = null;
    this._hud('');
    if (g && g.id != null) { try { this.canvas.releasePointerCapture(g.id); } catch (_) { /* gone */ } }
    if (!g || !rd) { this.requestRender(); return; }
    if (g.kind === 'paint') {
      this.rigDirty = true;
      if (keep && g.path.length) {
        const b = this.rig.brush;
        this._emit('onRigPaint', { bone: g.bone, name: rd.names[g.bone], path: g.path, mode: b.mode, radius: b.radius,
          strength: b.strength, value: b.value, mirror: this.rig.mirror });
      }
    } else if (keep) {
      if (g.kind === 'turn' && Math.abs(g.value) >= 0.05 && g.axisVec) {
        this._emit('onRigEdit', { how: 'turn', bone: g.bone, name: rd.names[g.bone], axis: g.axisVec, degrees: g.value,
          mirror: this.rig.mirror });
      } else if (g.kind === 'move' && Math.hypot(...g.d) > 1e-5) {
        this._emit('onRigEdit', { how: 'move', bone: g.bone, name: rd.names[g.bone], d: g.d, mirror: this.rig.mirror });
      }
      // (the bones stay where the preview put them until the new blob comes)
      if (this.rigPending) clearTimeout(this.rigPending.timer);
      this.rigPending = { bind: g.bind, timer: setTimeout(() => { this.rigPending = null; this.requestRender(); }, PENDING_MS) };
    }
    this.requestRender();
  }

  _rigCancel() {
    if (this.rigDrag) { const id = this.rigDrag.id; this.rigDrag = null; this._hud(''); if (id != null) { try { this.canvas.releasePointerCapture(id); } catch (_) { /* gone */ } } }
    if (this.rigPending) { clearTimeout(this.rigPending.timer); this.rigPending = null; }
    this.rigDirty = true;
  }

  _rigKey(e, lower) {
    if (!this._rigOn() || e.ctrlKey || e.metaKey || e.altKey) return false;
    const g = this.rigDrag;
    if (g && g.kind !== 'paint') {
      if (e.key === 'Escape') { this._rigFinish(false); this.rigDirty = true; return true; }
      if (e.key === 'Enter') { this._rigFinish(true); return true; }
      if (lower === 'x' || lower === 'y' || lower === 'z') {
        const a = 'xyz'.indexOf(lower);
        g.axis = g.axis === a ? -1 : a;
        this._rigMove(g.x, g.y);
        return true;
      }
      return true;                                           // (nothing else happens while a bone moves)
    }
    if (g && g.kind === 'paint') { if (e.key === 'Escape') { this._rigFinish(false); return true; } return true; }
    if (this.rig.mode === 'fit' && (lower === 'r' || lower === 'g') && this.rig.bone >= 0 && !e.repeat) {
      const x = this.mouse.x >= 0 ? this.mouse.x : (this.cssW || 0) / 2, y = this.mouse.y >= 0 ? this.mouse.y : (this.cssH || 0) / 2;
      this._rigStart(lower === 'r' ? 'turn' : 'move', this.rig.bone, x, y, true);
      this._rigMove(x, y);
      return true;
    }
    return false;
  }

  // ========================================================================================= helpers

  _emit(name, ...args) {
    const f = this.cb && this.cb[name];
    if (typeof f !== 'function') return;
    try { f(...args); } catch (e) { console.error(`Chimera3D Studio viewer: ${name} failed`, e); }
  }

  // a small readout over the view (the page can show its own instead: see onTransformLive's text/hint)
  _hud(text, ms) {
    clearTimeout(this.hudTimer);
    if (!text) { if (this.hudEl) this.hudEl.style.display = 'none'; return; }
    if (!this.hudEl) {
      const el = document.createElement('div');
      el.setAttribute('aria-live', 'polite');
      Object.assign(el.style, { position: 'fixed', zIndex: '50', pointerEvents: 'none', padding: '5px 10px',
        borderRadius: '8px', background: 'rgba(20, 22, 26, 0.88)', border: '1px solid rgba(255, 159, 67, 0.4)',
        color: '#ffd2a6', font: '12px ui-monospace, SFMono-Regular, Menlo, monospace', whiteSpace: 'pre',
        lineHeight: '1.5', display: 'none' });
      document.body.appendChild(el);
      this.hudEl = el;
    }
    const r = this.canvas.getBoundingClientRect();
    this.hudEl.textContent = text;
    this.hudEl.style.left = `${Math.round(r.left + 12)}px`;
    this.hudEl.style.bottom = `${Math.round(window.innerHeight - r.bottom + 12)}px`;
    this.hudEl.style.display = 'block';
    if (ms) this.hudTimer = setTimeout(() => this._hud(null), ms);
  }

  _message(text) {
    try {
      if (!this.canvas || !document.body) return;
      if (!this.msgEl) {
        const el = document.createElement('div');
        Object.assign(el.style, { position: 'fixed', zIndex: '40', pointerEvents: 'none', maxWidth: '420px',
          padding: '12px 16px', borderRadius: '10px', background: 'rgba(31, 34, 40, 0.95)', color: '#d9dce1',
          border: '1px solid rgba(255, 107, 107, 0.5)', font: '13px system-ui, -apple-system, sans-serif',
          transform: 'translate(-50%, -50%)', textAlign: 'center', lineHeight: '1.5' });
        document.body.appendChild(el);
        this.msgEl = el;
      }
      const r = this.canvas.getBoundingClientRect();
      this.msgEl.textContent = text;
      this.msgEl.style.left = `${Math.round(r.left + r.width / 2)}px`;
      this.msgEl.style.top = `${Math.round(r.top + r.height / 2)}px`;
    } catch (_) { /* no document (tests) */ }
  }
}

// ---------------------------------------------------------------------------------------- small functions

function distSeg(x, y, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1], l2 = dx * dx + dy * dy;
  const t = l2 > 0 ? clamp(((x - a[0]) * dx + (y - a[1]) * dy) / l2, 0, 1) : 0;
  return Math.hypot(x - (a[0] + t * dx), y - (a[1] + t * dy));
}

function inQuad(x, y, pts) {
  let sign = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i], b = pts[(i + 1) % pts.length];
    const c = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
    if (c !== 0) {
      if (sign && Math.sign(c) !== sign) return false;
      sign = Math.sign(c);
    }
  }
  return true;
}

// a trackpad sends pixel deltas whose legacy wheelDelta is exactly -3x (Chrome, Safari); a mouse sends notches
// (lines in Firefox, 120-multiples or rounded values elsewhere). Without legacy deltas: sideways or fractional
// pixel deltas mean a trackpad.
export function wheelKind(e) {
  if (e.deltaMode !== 0) return 'mouse';
  if (typeof e.wheelDeltaY === 'number' && e.wheelDeltaY !== 0) return e.wheelDeltaY === -3 * e.deltaY ? 'trackpad' : 'mouse';
  if (typeof e.wheelDeltaX === 'number' && e.wheelDeltaX !== 0) return e.wheelDeltaX === -3 * e.deltaX ? 'trackpad' : 'mouse';
  return e.deltaX !== 0 || !Number.isInteger(e.deltaY) ? 'trackpad' : 'mouse';
}

// pure helpers, exported for tests
export const internals = { mMul, mInvert, mLookAt, mPersp, mOrtho, mFromRows, mAbout, mNormal3, xformPoint, distSeg, inQuad };

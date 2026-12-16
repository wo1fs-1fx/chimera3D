// Chimera3D Studio: the app shell. Panels, every action as Chimera3D command lines (POST /api/run), the API client,
// live sync with the server (/api/events), the Mac app bridge and embedding in another harness's page.
// The 3D view is viewer.js (class Viewer); the matrix helpers are math.js. No libraries, no build step.
//
// The top of this file is pure functions (exported, so node can test them); everything that touches the page
// starts in boot() at the bottom.

import { DEG, v3, eulerToMat3, mat3Mul, axisAngleMat3, turnEuler, fmt } from './math.js';

// ==================================================================================================== pure helpers

/** One command-line word, quoted only when it needs it, exactly like Python's shlex.quote (what c3d re-quotes with). */
export function quoteWord(value) {
  const s = String(value);
  if (s === '') return "''";
  if (!/[^\w@%+=:,.\/-]/.test(s)) return s;               // (\w without the u flag is ASCII, as shlex's)
  return "'" + s.replace(/'/g, `'"'"'`) + "'";
}

/** A number for a command line: up to `digits` decimals, no "-0". Throws on NaN/Infinity. */
export function num(x, digits = 4) {
  const v = Number(x);
  if (!Number.isFinite(v)) throw new Error(`not a number: ${x}`);
  return fmt(v, digits);
}

/** A resize factor: 4 decimals from 1 up; below 1 six significant digits, so 1/3 resizes to exactly 1 again. */
export function factorStr(f) {
  const v = Number(f);
  if (!Number.isFinite(v)) throw new Error(`not a number: ${f}`);
  const a = Math.abs(v);
  if (a >= 1 || a === 0) return fmt(v, 4);
  return fmt(v, Math.min(10, Math.max(4, 5 - Math.floor(Math.log10(a)))));
}

/** v with p significant digits, no exponent for the factors commands take (0.001..1000), no trailing zeros. */
function sigStr(v, p) {
  let s = Number(v).toPrecision(p);
  if (/e/i.test(s)) s = String(Number(s));
  if (s.includes('.') && !/e/i.test(s)) s = s.replace(/0+$/, '').replace(/\.$/, '');
  return s === '-0' ? '0' : s;
}

/** A factor's text. With cur and want: the shortest of 4 decimals, then 7, 10, 13 and 17 significant digits that
 *  makes cur * factor the wanted value (7/3 at 4 decimals would leave 3 -> 6.9999); without: 13 digits. */
export function factorText(f, cur = null, want = null) {
  const v = Number(f);
  if (!Number.isFinite(v)) throw new Error(`not a number: ${f}`);
  const cands = [factorStr(v), sigStr(v, 7), sigStr(v, 10), sigStr(v, 13), sigStr(v, 17)];
  if (cur == null || want == null) return cands[3];
  const curs = Array.isArray(cur) ? cur : [cur], wants = Array.isArray(want) ? want : [want];
  const hits = (t) => curs.every((c, i) => Math.abs(c * Number(t) - wants[i]) <= 1e-9 * Math.max(1, Math.abs(wants[i])));
  for (const t of cands) if (hits(t)) return t;
  return cands[cands.length - 1];
}

/** `scale` lines that take each axis i from cur[i] to want[i] by the factor f[i]. The command clamps a factor to
 *  0.001..1000, so a bigger change is split into k equal steps (one run, one undo step); the last step makes up
 *  for the rounding of the ones before it. local: along the object's own axes (`--local`). */
export function scaleStepLines(name, f, cur, want, local = false) {
  const k = Math.max(1, ...f.map((x) => (Math.abs(x - 1) < 1e-12 || x === 0 ? 1
    : Math.ceil(Math.abs(Math.log10(Math.abs(x))) / 3 - 1e-12))));
  const done = [1, 1, 1];
  const lines = [];
  // the same factor on every axis stays one number: per-axis texts that differ in the last digit would be a
  // (tiny) stretch, which on a turned object the command bakes into the mesh
  const uni = f.every((x) => Math.abs(x - f[0]) < 1e-12) && f[0] > 0;
  for (let s = 0; s < k; s++) {
    const last = s === k - 1;
    let words;
    if (uni) {
      const step = last ? f[0] / done[0] : f[0] ** (1 / k);
      const t = last ? factorText(step, cur.map((c, i) => c * done[i]), want) : factorText(step);
      for (let i = 0; i < 3; i++) done[i] *= Number(t);
      words = [t, t, t];
    } else {
      words = f.map((x, i) => {
        if (Math.abs(x - 1) < 1e-12) return '1';
        const step = last ? x / done[i] : (s === 0 ? Math.sign(x) : 1) * Math.abs(x) ** (1 / k);
        const t = last ? factorText(step, cur[i] * done[i], want[i]) : factorText(step);
        done[i] *= Number(t);
        return t;
      });
    }
    if (words.every((w) => w === '1')) continue;
    const uniform = words[0] === words[1] && words[1] === words[2] && Number(words[0]) > 0;
    lines.push(`scale ${quoteWord(name)} ${uniform ? words[0] : words.join(',')}${local && !uniform ? ' --local' : ''}`);
  }
  return lines;
}

export const vecStr = (v, digits = 4) => [0, 1, 2].map((i) => num(v[i], digits)).join(',');

/** A colour for commands: 'rrggbb' (no '#'). */
export function hexArg(hex) {
  const s = String(hex || '').trim().replace(/^#/, '').toLowerCase();
  const full = /^[0-9a-f]{3}$/.test(s) ? s.split('').map((c) => c + c).join('') : s;
  if (!/^[0-9a-f]{6}$/.test(full)) throw new Error(`not a colour: ${hex}`);
  return full;
}

/** A typed amount (50%, 5000, 5k, 0.02m) as one command word. */
export function amountArg(text) {
  const s = String(text ?? '').trim();
  if (!s) throw new Error('give an amount, like 50% or 5000');
  return s.split(/\s+/).map(quoteWord).join(' ');
}

export const mat3T = (m) => [[m[0][0], m[1][0], m[2][0]], [m[0][1], m[1][1], m[2][1]], [m[0][2], m[1][2], m[2][2]]];
export const mat3Vec = (m, v) => [
  m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
  m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
  m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
];

/** Rotation matrix (row-major 3x3) -> {axis (unit), degrees in [0, 180]}, through a quaternion (stable at 0 and 180). */
export function mat3ToAxisAngle(m) {
  const tr = m[0][0] + m[1][1] + m[2][2];
  let w, x, y, z;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1) * 2;
    w = s / 4; x = (m[2][1] - m[1][2]) / s; y = (m[0][2] - m[2][0]) / s; z = (m[1][0] - m[0][1]) / s;
  } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
    const s = Math.sqrt(Math.max(0, 1 + m[0][0] - m[1][1] - m[2][2])) * 2;
    w = (m[2][1] - m[1][2]) / s; x = s / 4; y = (m[0][1] + m[1][0]) / s; z = (m[0][2] + m[2][0]) / s;
  } else if (m[1][1] > m[2][2]) {
    const s = Math.sqrt(Math.max(0, 1 + m[1][1] - m[0][0] - m[2][2])) * 2;
    w = (m[0][2] - m[2][0]) / s; x = (m[0][1] + m[1][0]) / s; y = s / 4; z = (m[1][2] + m[2][1]) / s;
  } else {
    const s = Math.sqrt(Math.max(0, 1 + m[2][2] - m[0][0] - m[1][1])) * 2;
    w = (m[1][0] - m[0][1]) / s; x = (m[0][2] + m[2][0]) / s; y = (m[1][2] + m[2][1]) / s; z = s / 4;
  }
  if (w < 0) { w = -w; x = -x; y = -y; z = -z; }
  const n = Math.hypot(x, y, z);
  if (!(n > 1e-15)) return { axis: [0, 0, 1], degrees: 0 };
  return { axis: [x / n, y / n, z / n], degrees: (2 * Math.atan2(n, w)) / DEG };
}

/** The 3x3 (row-major) of a summary's world_matrix (row-major 4x4 nested list). */
export const linear3 = (wm) => (wm ? [wm[0].slice(0, 3), wm[1].slice(0, 3), wm[2].slice(0, 3)] : null);

/** The rotation in a 3x3 that may carry scale: columns made orthonormal (always a proper rotation). */
export function rotationPart(m) {
  const col = (c) => [m[0][c], m[1][c], m[2][c]];
  const a = col(0), b = col(1);
  if (!(v3.len(a) > 1e-12) || !(v3.len(b) > 1e-12)) return null;
  const x = v3.norm(a);
  const yRaw = v3.sub(b, v3.scale(x, v3.dot(x, b)));
  if (!(v3.len(yRaw) > 1e-12)) return null;
  const y = v3.norm(yRaw);
  const z = v3.cross(x, y);
  return [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]];
}

/** Where an object's parent puts it: the parent's world linear map and rotation, or null (no parent). */
export function parentFrame(obj, objects) {
  const p = obj && obj.parent && obj.parent !== obj.name ? objects.get(obj.parent) : null;
  if (!p || !p.world_matrix) return null;
  const lin = linear3(p.world_matrix);
  return { lin, rot: rotationPart(lin) };
}

// ---- command lines (contract section 3)

const AXES = ['x', 'y', 'z'];

export function moveLine(name, d) {
  const s = vecStr(d);
  if (s === '0,0,0') return null;                          // nothing left at command precision
  return `move ${quoteWord(name)} ${s}`;
}

/** A turn as command words at `digits` decimals: {words: 'z 45' | 'ax,ay,az 45', axis, degrees} as the command
 *  will read them back, or null when it rounds to nothing. A world axis is named (x, y or z). */
export function turnWords(axis, degrees, digits = 4) {
  const len = Math.hypot(axis[0], axis[1], axis[2]);
  const deg = Number(degrees);
  if (!(len > 1e-12) || !Number.isFinite(deg)) return null;
  const a = [axis[0] / len, axis[1] / len, axis[2] / len];
  const i = [0, 1, 2].find((k) => Math.abs(a[(k + 1) % 3]) < 1e-12 && Math.abs(a[(k + 2) % 3]) < 1e-12);
  if (i !== undefined) {
    const d = num(Math.sign(a[i]) * deg, digits);
    if (d === '0') return null;
    const unit = [0, 0, 0];
    unit[i] = 1;
    return { words: `${AXES[i]} ${d}`, axis: unit, degrees: Number(d) };
  }
  const d = num(deg, digits);
  const v = vecStr(a, digits);
  if (d === '0' || v === '0,0,0') return null;
  return { words: `${v} ${d}`, axis: v.split(',').map(Number), degrees: Number(d) };
}

/** `rotate <obj> x|y|z <deg>` for a world axis, else `rotate <obj> ax,ay,az <deg>`. */
export function rotateLine(name, axis, degrees, digits = 4) {
  const t = turnWords(axis, degrees, digits);
  return t ? `rotate ${quoteWord(name)} ${t.words}` : null;
}

/** `scale <obj> f` (uniform) or `scale <obj> fx,fy,fz` (along world axes). */
export function scaleLine(name, factor) {
  const f = Array.isArray(factor) ? factor.map(Number) : [Number(factor), Number(factor), Number(factor)];
  if (f.some((x) => !Number.isFinite(x))) return null;
  const s = f.map(factorStr);
  if (s.every((x) => x === '1')) return null;
  if (s[0] === s[1] && s[1] === s[2] && f[0] > 0) return `scale ${quoteWord(name)} ${s[0]}`;
  return `scale ${quoteWord(name)} ${s.join(',')}`;
}

/** Location field edit: move by target - current (turned into world metres through the parent, if any). */
export function locationEditLines(obj, target, parent = null) {
  const d = [0, 1, 2].map((i) => Number(target[i]) - Number(obj.location[i]));
  if (d.some((x) => !Number.isFinite(x))) throw new Error('give the location as numbers');
  const line = moveLine(obj.name, parent ? mat3Vec(parent.lin, d) : d);
  return line ? [line] : [];
}

/** Rotation field edit: Rdelta = R(target) @ R(current)^T as one turn about a world axis. The numbers get 4
 *  decimals when that lands exactly on the typed angles, else as many more (6, 9, 12) as it takes: an axis
 *  like 0.866,0.5,0 at 4 decimals would leave 45 degrees as 45, 0.0005, 30.0002. */
export function rotationEditLines(obj, target, parent = null) {
  if (target.some((x) => !Number.isFinite(Number(x)))) throw new Error('give the rotation in degrees');
  const rc = eulerToMat3(obj.rotation.map(Number)), rt = eulerToMat3(target.map(Number));
  const rd = mat3Mul(rt, mat3T(rc));
  const { axis, degrees } = mat3ToAxisAngle(rd);
  if (!(degrees > 1e-6)) return [];
  const q = parent && parent.rot ? parent.rot : null;
  const world = q ? mat3Vec(q, axis) : axis;
  const cur = q ? mat3Mul(q, rc) : rc, want = q ? mat3Mul(q, rt) : rt;
  let pick = null;
  for (const digits of [4, 6, 9, 12]) {
    const t = turnWords(world, degrees, digits);
    if (!t) continue;
    pick = t;
    const got = mat3Mul(axisAngleMat3(t.axis, t.degrees), cur);
    if (Math.max(...got.flatMap((r, i) => r.map((x, j) => Math.abs(x - want[i][j])))) < 1e-9) break;
  }
  return pick ? [`rotate ${quoteWord(obj.name)} ${pick.words}`] : [];
}

/** Scale field edit: the object's own scale goes from cur to the typed value. An object square to the world (and
 *  with no parent) gets a world-axis `scale`; a turned one, and any object with a parent, `scale ... --local`
 *  (along its own axes, one step: no slide, no shear; a parent that is turned and stretched would make a
 *  world-axis resize shear its child). */
export function scaleEditLines(obj, target, parent = null) {
  const cur = obj.scale.map(Number), tgt = target.map(Number);
  for (let i = 0; i < 3; i++) {
    if (!Number.isFinite(tgt[i])) throw new Error('give the scale as a number, like 1.5');
    if (tgt[i] === 0 && cur[i] !== 0) throw new Error('a scale of 0 would flatten it for good: use a small number like 0.01');
    if (cur[i] === 0 && tgt[i] !== 0) throw new Error(`its ${'XYZ'[i]} scale is 0 (flat), so it cannot be resized along ${'XYZ'[i]}`);
  }
  const f = tgt.map((t, i) => (cur[i] === 0 ? 1 : t / cur[i]));
  if (f.every((x) => Math.abs(x - 1) < 1e-12)) return [];
  const name = obj.name;
  if (Math.abs(f[0] - f[1]) < 1e-12 && Math.abs(f[1] - f[2]) < 1e-12 && f[0] > 0) {
    return scaleStepLines(name, f, cur, tgt);
  }
  if (parent) return scaleStepLines(name, f, cur, tgt, true);
  // the object's own axes in the world
  const R = eulerToMat3(obj.rotation);
  // each axis that changes lies along a world axis (no rotation, or turns of 90 degrees): a world-axis resize
  const g = [1, 1, 1], gc = [1, 1, 1], gw = [1, 1, 1];
  let aligned = true;
  for (let i = 0; i < 3 && aligned; i++) {
    if (Math.abs(f[i] - 1) < 1e-12) continue;
    const w = [0, 1, 2].find((k) => Math.abs(R[k][i]) > 1 - 1e-9);
    if (w === undefined) aligned = false;
    else { g[w] = f[i]; gc[w] = cur[i]; gw[w] = tgt[i]; }
  }
  if (aligned) return scaleStepLines(name, g, gc, gw);
  return scaleStepLines(name, f, cur, tgt, true);
}

/** Lens field edit: `camera <name> --lens <mm> --keep-active`. Without --keep-active the camera command also makes
 *  the camera the one renders use; with it only the lens changes, whatever camera renders. */
export function lensEditLines(name, mm) {
  return [`camera ${quoteWord(name)} --lens ${num(mm)} --keep-active`];
}

/** An object's parent, its parent's parent ... (names, nearest first; a parent loop ends it). objects: name -> summary. */
export function ancestorsOf(name, objects) {
  const out = [], seen = new Set([name]);
  for (let p = (objects.get(name) || {}).parent; p && objects.has(p) && !seen.has(p); p = objects.get(p).parent) {
    seen.add(p);
    out.push(p);
  }
  return out;
}

/** names with parents before their children (a stable sort by how many ancestors each has): a line for a parent
 *  then runs before the lines of what hangs under it, which the parent's line carries along. */
export function parentsFirst(names, objects) {
  return names.map((n, i) => [ancestorsOf(n, objects).length, i, n]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((x) => x[2]);
}

/** The names a gizmo release sends a line for: the viewer's `names` (what its preview moved: the top-level
 *  selected objects; a child of a selected parent only follows it), else the visible selected objects. The active
 *  one goes first when it is among them. */
export function transformNames(t, selection, objects, accepts = null) {
  let pool;
  if (Array.isArray(t.names) && t.names.length) pool = t.names.slice();
  else {
    pool = (selection.includes(t.name) ? selection : [t.name]).filter((n) => {
      const o = objects.get(n);
      return o && (n === t.name || o.visible) && (!accepts || accepts.includes(o.kind));
    });
    const inSet = new Set(pool);
    pool = pool.filter((n) => !ancestorsOf(n, objects).some((a) => inSet.has(a)));
  }
  pool = pool.filter((n) => objects.has(n));
  return pool.includes(t.name) ? [t.name, ...pool.filter((n) => n !== t.name)] : pool;
}

/** The viewer's onTransform(t) as command lines for the given objects. */
export function gizmoLines(t, names) {
  const out = [];
  for (const n of names) {
    let l = null;
    if (t.op === 'move') l = moveLine(n, t.delta);
    else if (t.op === 'rotate') l = rotateLine(n, t.axis, t.degrees);
    else if (t.op === 'scale') l = scaleLine(n, t.factor);
    if (l) out.push(l);
  }
  return out;
}

/** Every other UI action's command line. */
export const cmd = {
  del: (n) => `delete ${quoteWord(n)}`,
  duplicate: (n) => `duplicate ${quoteWord(n)}`,
  rename: (n, to) => `rename ${quoteWord(n)} ${quoteWord(to)}`,
  hide: (n) => `hide ${quoteWord(n)}`,
  show: (n) => `show ${quoteWord(n)}`,
  ground: (n) => `ground ${quoteWord(n)} --force`,      // (the Floor button: also a part resting on another)
  center: (n) => `center ${quoteWord(n)} xy`,
  fit: (n, metres) => `fit ${quoteWord(n)} ${num(metres)} longest`,
  color: (n, hex) => `color ${quoteWord(n)} ${hexArg(hex)}`,
  material: (n, preset, hex) => `material ${quoteWord(n)} ${quoteWord(preset)}${hex ? ' ' + hexArg(hex) : ''}`,
  world: (hex, strength) => `world ${hexArg(hex)} --strength ${num(strength)}`,
  lights: (preset) => `lights ${quoteWord(preset)}`,
  add: (shape) => `add ${quoteWord(shape)}`,
  text: (words, size = 0.5, depth = 0.2) => `text ${quoteWord(words)} --size ${num(size)} --depth ${num(depth)}`,
  light: (kind) => `light ${quoteWord(kind)}`,
  lightEdit: (kind, name, o = {}) => [`light ${quoteWord(kind)} ${quoteWord(name)}`,
    o.power != null ? `--power ${num(o.power)}` : '', o.color != null ? `--color ${hexArg(o.color)}` : '',
    o.size != null ? `--size ${num(o.size)}` : '', o.angle != null ? `--angle ${num(o.angle)}` : '']
    .filter(Boolean).join(' '),
  camera: (name) => (name ? `camera ${quoteWord(name)}` : 'camera'),
  cameraLens: (name, mm) => `camera ${quoteWord(name)} --lens ${num(mm)}`,
  // --force: the plane in the view is where it cuts (no move onto a slab's top, no 'from its bottom' check: those are for typed lines)
  cut: (n, axis, value, keep, cap) => `cut ${quoteWord(n)} ${axis} ${num(value)} ${keep}${cap ? ' --cap' : ''} --force`,
  separate: (n) => `separate ${quoteWord(n)}`,
  clean: (n) => `clean ${quoteWord(n)}`,
  merge: (n) => `merge ${quoteWord(n)}`,
  fillHoles: (n) => `fill-holes ${quoteWord(n)}`,
  normals: (n, mode) => `normals ${quoteWord(n)} ${quoteWord(mode)}`,
  smooth: (n) => `smooth ${quoteWord(n)}`,
  decimate: (n, amount) => `decimate ${quoteWord(n)} ${amountArg(amount)}`,
  pointsize: (n, metres) => `pointsize ${quoteWord(n)} ${num(metres, 6)}`,
  downsample: (n, amount) => `downsample ${quoteWord(n)} ${amountArg(amount)}`,
  denoise: (n, strength) => `denoise ${quoteWord(n)} ${num(strength)}`,
  crop: (n, region, values, invert) => `crop ${quoteWord(n)} ${quoteWord(region)}` +
    (String(values ?? '').trim() ? ' ' + amountArg(values) : '') + (invert ? ' --invert' : ''),
  // the rig tools (chimera3d/ops/rig_ops.py)
  boneTurn: (n, bone, axis, deg, mirror) => `bone ${quoteWord(n)} ${quoteWord(bone)} turn ${vecStr(axis, 5)} ${num(deg, 3)}` +
    (mirror ? ' --mirror' : ''),
  boneMove: (n, bone, d, mirror) => `bone ${quoteWord(n)} ${quoteWord(bone)} move ${vecStr(d, 5)}${mirror ? ' --mirror' : ''}`,
  weightsPaint: (n, bone, p) => `weights ${quoteWord(n)} paint ${quoteWord(bone)} --mode ${p.mode} --radius ${num(p.radius, 4)} ` +
    `--strength ${num(p.strength, 3)}${p.mode === 'set' ? ` --value ${num(p.value, 3)}` : ''} --path ${quoteWord(pathArg(p.path))}` +
    (p.mirror ? ' --mirror' : ''),
  weightsAuto: (n, bone, mirror) => `weights ${quoteWord(n)} auto ${bone ? quoteWord(bone) : 'all'}${bone && mirror ? ' --mirror' : ''}`,
  weightsSmooth: (n, bone) => `weights ${quoteWord(n)} smooth ${bone ? quoteWord(bone) : 'all'}`,
  weightsGive: (n, bone, to, children, mirror) => `weights ${quoteWord(n)} give ${quoteWord(bone)} --to ${quoteWord(to)}` +
    (children ? '' : ' --no-children') + (mirror ? ' --mirror' : ''),
  weightsMirror: (n, side) => `weights ${quoteWord(n)} mirror --to ${side}`,
  straighten: (n) => `straighten ${quoteWord(n)}`,
  unrig: (n) => `unrig ${quoteWord(n)}`,
};

// ---- typed numbers: "1.5", "0,5", "90/4", "2*(1+0.5)", "50cm", "45°", "50%"

const UNITS = {
  plain: {},
  length: { m: 1, cm: 0.01, mm: 0.001, km: 1000 },
  angle: { '°': 1, deg: 1, rad: 180 / Math.PI },
  factor: { '%': 0.01, x: 1 },
  power: { w: 1, kw: 1000 },
};

// one number with commas, read the way Chimera3D's commands read them (registry.number): 1,000 and 1,000.5 are
// thousands; 0,5 and 12,25 (one or two digits after it, or 0,xxx) are decimal commas; any other comma is refused
const NUM_THOUSANDS = /^[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?(?![\d,.])/;
const NUM_DEC_COMMA = /^(?:\d+,\d{1,2}|0,\d+)(?![\d,])/;
const NUM_PLAIN = /^(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?/;

/** A number typed in a field (small arithmetic and units allowed), or NaN. No eval: a tiny parser. */
export function parseNumber(text, units = 'plain') {
  const s = String(text ?? '').trim().toLowerCase().replace(/[−–]/g, '-').replace(/×/g, '*');
  if (!s) return NaN;
  const table = UNITS[units] || UNITS.plain;
  let i = 0;
  const ws = () => { while (s[i] === ' ') i++; };
  const fail = () => { throw new Error('bad'); };
  const expr = () => {
    let v = term();
    for (;;) {
      ws();
      const c = s[i];
      if (c !== '+' && c !== '-') return v;
      i++;
      const r = term();
      v = c === '+' ? v + r : v - r;
    }
  };
  const term = () => {
    let v = factor();
    for (;;) {
      ws();
      const c = s[i];
      if (c !== '*' && c !== '/') return v;
      i++;
      const r = factor();
      v = c === '*' ? v * r : v / r;
    }
  };
  const factor = () => {
    ws();
    const c = s[i];
    if (c === '-') { i++; return -factor(); }
    if (c === '+') { i++; return factor(); }
    if (c === '(') {
      i++;
      const v = expr();
      ws();
      if (s[i] !== ')') fail();
      i++;
      return v;
    }
    const rest = s.slice(i);
    let m, v;
    if ((m = NUM_THOUSANDS.exec(rest))) v = parseFloat(m[0].replace(/,/g, ''));
    else if ((m = NUM_DEC_COMMA.exec(rest))) v = parseFloat(m[0].replace(',', '.'));
    else if ((m = NUM_PLAIN.exec(rest))) v = parseFloat(m[0]);
    else fail();
    i += m[0].length;
    if (s[i] === ',') fail();                                  // '1,2345', '1,2,3': not a number either way
    const u = /^\s*(°|%|[a-z]+)/.exec(s.slice(i));
    if (u) {
      if (!Object.prototype.hasOwnProperty.call(table, u[1])) fail();
      i += u[0].length;
      v *= table[u[1]];
    }
    return v;
  };
  try {
    const v = expr();
    ws();
    return i === s.length && Number.isFinite(v) ? v : NaN;
  } catch {
    return NaN;
  }
}

/** 1234 -> "1.2k", 2500000 -> "2.5M". */
export function compact(n) {
  const v = Number(n) || 0;
  if (v < 1000) return String(Math.round(v));
  if (v < 1e6) return (v / 1e3).toFixed(v < 1e4 ? 1 : 0).replace(/\.0$/, '') + 'k';
  if (v < 1e9) return (v / 1e6).toFixed(v < 1e7 ? 1 : 0).replace(/\.0$/, '') + 'M';
  return (v / 1e9).toFixed(1).replace(/\.0$/, '') + 'B';
}

export function bytesText(n) {
  const v = Number(n) || 0;
  if (v < 1024) return `${v} B`;
  if (v < 1024 * 1024) return `${(v / 1024).toFixed(v < 10240 ? 1 : 0)} KB`;
  if (v < 1024 ** 3) return `${(v / 1024 / 1024).toFixed(v < 10 * 1024 * 1024 ? 1 : 0)} MB`;
  return `${(v / 1024 ** 3).toFixed(1)} GB`;
}

export const basename = (p) => String(p || '').replace(/[\\/]+$/, '').split(/[\\/]/).pop() || '';
export const dirname = (p) => {
  const s = String(p || '').replace(/[\\/]+$/, '');
  const i = Math.max(s.lastIndexOf('/'), s.lastIndexOf('\\'));
  return i > 0 ? s.slice(0, i) : i === 0 ? s.slice(0, 1) : '';
};
export const extOf = (p) => {
  const b = basename(p);
  const i = b.lastIndexOf('.');
  return i > 0 ? b.slice(i).toLowerCase() : '';
};

/** The geometry blob's fingerprint (from its JSON header), or '' when it is not a C3DG blob. */
export function blobFingerprint(buf) {
  try {
    if (!buf || buf.byteLength < 8) return '';
    const head = new Uint8Array(buf, 0, 4);
    if (String.fromCharCode(...head) !== 'C3DG') return '';
    const n = new DataView(buf).getUint32(4, true);
    if (8 + n > buf.byteLength) return '';
    const json = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n)));
    return String(json.fingerprint || '');
  } catch {
    return '';
  }
}

export const OPENABLE = ['.c3d', '.glb', '.gltf', '.obj', '.ply', '.stl', '.spz', '.splat'];

// ==================================================================================================== the page
// Everything below runs only in a browser (boot() at the end).

const S = {
  token: '',
  native: null,             // webkit.messageHandlers.studio (the Mac app)
  isMac: false,             // ?app=mac or the Mac app's handler
  embed: false,             // ?embed=1
  macKeys: false,           // show Mac key symbols
  state: null,              // the last GET /api/state
  objects: new Map(),       // name -> object summary
  selection: [],            // object names; the last one is the active one
  hover: null,
  viewer: null,
  viewerProblem: null,
  tool: 'select',
  ortho: false,
  view: { grid: true, axes: true, sceneLights: false, wireframe: false, xray: false, showLights: true, showCameras: true },
  busy: 0,
  conn: 'connecting',
  es: null, esTimer: 0, backoff: 1000,
  loading: null, reloadAgain: false, reloadTimer: 0,
  firstLoad: true,
  tokenBad: false,
  chain: Promise.resolve(),
  geo: { inflight: new Map(), spare: new Map(), failed: new Map(), given: new Map() },
  sizes: { left: 248, right: 308, bottom: 172 },
  forceShow: {},
  preview: false,           // the viewer shows a scene with a transform being scrubbed
  liveT: null,              // the gizmo's live transform
  // auto: the plane sits at its default place for the object's bounds (and follows them) until a value is picked
  cut: { axis: 'z', keep: 'above', cap: false, value: null, auto: true, forName: null, open: false, show: true },
  agentChanges: 0,
  agentIds: [],             // the history ids of the agent changes the agent toast counts (its Undo takes exactly these)
  agentVersion: null,       // the version after the last of them
  pendingEdits: new Set(),  // field changes still waiting on a question ("Replace its own colours?"): saves wait for them
  colourRuns: new Set(),    // colour and look changes on their way (sent, not landed): a colour picked meanwhile waits
  askCount: 0,              // questions open or waiting (one dialog: each waits for the one before)
  askWaiting: 0,            // of those, the ones built at their turn that have not been built yet (no dialog for them)
  openAsk: null,            // the question on screen: {doc, finish} (applyState closes it when another document opens)
  saveAsDoc: null,          // the document a Save As was started for (its dialog or the Mac save panel answers for it)
  renamed: new Map(),       // docId -> docId: the page's own Save As gave a document a new key (same objects, history)
  saveAsBusy: null,         // the docId a Save As of the page's is being written for (its new key is not known yet)
  docKey: null,             // the open document's docId as last seen (a change not from the page's own Save As clears renamed)
  docSeen: null,            // the version that was seen at (an older state read, answered late, changes nothing)
  switchedFrom: null,       // a switch seen while a Save As of the page's was being written: decided by its reply
  queued: 0,                // changes queued so far (the quit check's own waits do not count: it waits for new ones)
  quitChecking: null,       // the quit check in progress (the Mac app's studioNative.quitCheck: one at a time)
  askChain: Promise.resolve(),
  lastTitle: '',
  prefs: null,
  // the rig tools: the rigged object they are for, what they show, the bone, the clip and the brush
  rig: { name: null, mode: 'off', bone: -1, mirror: true, clip: -1, t: 0, playing: false, speed: 1, tool: 'turn',
    brush: { mode: 'add', radius: 0.03, strength: 0.5, value: 1 } },
  rigUpdaters: [],
  rigTimeUpdaters: [],
};

const $ = (sel, root = document) => root.querySelector(sel);
const SVGNS = 'http://www.w3.org/2000/svg';

/** h('div', {class, text, onclick, ...attrs}, ...children) */
function h(tag, props, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'text') el.textContent = v;
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'value' || k === 'checked' || k === 'disabled' || k === 'hidden' || k === 'tabIndex') el[k] = v;
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else el.setAttribute(k, v === true ? '' : String(v));
  }
  for (const c of children.flat(Infinity)) {
    if (c == null || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

function icon(name, cls = '') {
  const s = document.createElementNS(SVGNS, 'svg');
  s.setAttribute('class', 'ic' + (cls ? ' ' + cls : ''));
  s.setAttribute('aria-hidden', 'true');
  const u = document.createElementNS(SVGNS, 'use');
  u.setAttribute('href', '#i-' + name);
  s.append(u);
  return s;
}

function setIcon(svg, name) {
  const u = svg && svg.querySelector('use');
  if (u) u.setAttribute('href', '#i-' + name);
}

const isTextField = (el) => !!el && (el.isContentEditable || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' ||
  (el.tagName === 'INPUT' && !['checkbox', 'radio', 'range', 'color', 'button', 'submit', 'reset', 'file'].includes(el.type)));
const textFocused = () => isTextField(document.activeElement);
const modKey = (e) => (S.macKeys ? e.metaKey : e.ctrlKey);
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

function keyLabel(combo) {
  // 'shift+mod+Z' -> '⇧⌘Z' on a Mac, 'Ctrl+Shift+Z' elsewhere
  const parts = combo.split('+');
  const key = parts.pop();
  if (S.macKeys) {
    const sym = { shift: '⇧', mod: '⌘', alt: '⌥', ctrl: '⌃' };
    return parts.map((p) => sym[p] || p).join('') + key;
  }
  const word = { shift: 'Shift', mod: 'Ctrl', alt: 'Alt', ctrl: 'Ctrl' };
  const order = ['Ctrl', 'Alt', 'Shift'];
  return [...parts.map((p) => word[p] || p).sort((a, b) => order.indexOf(a) - order.indexOf(b)), key].join('+');
}

// ---------------------------------------------------------------------------------------------------- preferences

// Settings (panel sizes, view options, the command box's history ...) live on the server (GET/POST /api/prefs, a
// file in the data folder): the Mac app starts on a new port each time, and a page's own storage belongs to one
// port. localStorage is only a stand-in while the server cannot keep them (not reached, or it refused them): what
// is there goes to the server once it can.
const PREFS_MAX = 60000;                  // bytes of UTF-8 JSON (the server keeps up to 64 KB, measured the same way)
const UTF8 = typeof TextEncoder === 'function' ? new TextEncoder() : null;

function isPlainObject(x) { return !!x && typeof x === 'object' && !Array.isArray(x); }

/** The settings' size as the server measures it: UTF-8 bytes of the compact JSON. */
export function prefsSize(o) {
  const s = JSON.stringify(o);
  return UTF8 ? UTF8.encode(s).length : s.length * 3;
}

/** The settings cut to fit: the oldest command-box lines go first (a long history is what makes them big). */
export function trimPrefs(data, max = PREFS_MAX) {
  let out = { ...data };
  while (prefsSize(out) > max && Array.isArray(out['cmd-history']) && out['cmd-history'].length) {
    out = { ...out, 'cmd-history': out['cmd-history'].slice(Math.ceil(out['cmd-history'].length / 4)) };
  }
  return out;
}

/** A stored setting read as the type of its default: a value of another type (a hand edit, another program) is
 *  passed over, so whatever the file holds, the page starts. null (what the server sends for a number JSON cannot
 *  carry, NaN or Infinity) is no value: the default. */
export function prefValue(v, d) {
  if (v === undefined || v === null) return d;
  if (Array.isArray(d)) return Array.isArray(v) ? v : d;
  if (isPlainObject(d)) return isPlainObject(v) ? v : d;
  if (typeof d === 'number') return typeof v === 'number' && Number.isFinite(v) ? v : d;
  if (d === undefined || d === null) return v;
  return typeof v === typeof d ? v : d;
}

/** A setting as JSON keeps it (what the server is sent, and what this page holds): NaN and Infinity, which JSON
 *  cannot carry (the server refuses them), become null inside a list or an object, and a bare one is no setting
 *  at all (undefined: the key's default applies). */
export function jsonSafe(v) {
  if (typeof v === 'number') return Number.isFinite(v) ? v : undefined;
  if (v === undefined || typeof v === 'function' || typeof v === 'symbol' || typeof v === 'bigint') return undefined;
  if (v === null || typeof v !== 'object') return v;
  try { return JSON.parse(JSON.stringify(v)); } catch { return undefined; }
}

/** A copy of the settings `base` with `mine` (changes this page has not had kept yet) on top, merged where they
 *  were changed: the view's options one by one, the command history's lines added after the stored ones. So a page
 *  that started with defaults never writes them over settings it had not read yet. */
export function mergePrefs(base, mine) {
  const out = { ...(isPlainObject(base) ? base : {}) };
  for (const [k, v] of Object.entries(isPlainObject(mine) ? mine : {})) {
    const b = out[k];
    if (k === 'cmd-history' && Array.isArray(b) && Array.isArray(v)) out[k] = [...b.filter((x) => !v.includes(x)), ...v].slice(-200);
    else if (isPlainObject(b) && isPlainObject(v)) out[k] = { ...b, ...v };
    else out[k] = v;
  }
  return out;
}

/** The server's settings, or null (an older server, offline, or slower than `ms`). */
async function fetchPrefs(ms = 1500) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), ms);
  try {
    const r = await api('/api/prefs', undefined, { signal: ctrl.signal });
    return r && r.ok && isPlainObject(r.prefs) ? r.prefs : null;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

const LOCAL_KEY = 'c3d-studio', UNSYNCED_KEY = 'c3d-studio-unsynced';

function readLocal(key) {
  try {
    const v = JSON.parse(localStorage.getItem(key) || '{}');
    return isPlainObject(v) ? v : {};
  } catch { return {}; }
}

/** The page's settings. server: what GET /api/prefs gave (null: not reached at start; attach() later). This page's
 *  storage keeps only what the server could not take: the whole set (for a start without the server) and, apart,
 *  just the changes it never got, which go on top of the server's copy at the next start (never a whole stale copy
 *  over newer settings). */
export function makePrefs(server = null) {
  const local = readLocal(LOCAL_KEY), unsynced = readLocal(UNSYNCED_KEY);
  let onServer = isPlainObject(server);
  let data = onServer && Object.keys(server).length ? mergePrefs(server, unsynced) : mergePrefs(local, unsynced);
  const touched = new Set();                // keys set in this session (kept when a late server copy arrives)
  const pending = new Set();                // keys changed since the server last took them
  let timer = 0, sending = Promise.resolve(), warned = false;
  const body = () => trimPrefs(data);
  const keepLocal = (keys) => {             // (only what the server could not take)
    try {
      const un = readLocal(UNSYNCED_KEY);
      for (const k of keys) un[k] = data[k];
      localStorage.setItem(UNSYNCED_KEY, JSON.stringify(un));
      localStorage.setItem(LOCAL_KEY, JSON.stringify(body()));
    } catch { /* private mode: fine */ }
  };
  const dropLocal = () => {
    try { localStorage.removeItem(LOCAL_KEY); localStorage.removeItem(UNSYNCED_KEY); } catch { /* fine */ }
  };
  // one POST at a time, in order. A refusal (a full disk, a read-only or unplugged data folder) is said once and the
  // changes wait here for the next one: the settings themselves are never cut for it (the server already drops the
  // oldest command-history lines itself when they are too big, so fewer lines would cure nothing)
  const post = async () => {
    const sent = new Set(pending);
    pending.clear();
    const r = await api('/api/prefs', { prefs: body() });
    if (r && r.ok) { if (!pending.size) dropLocal(); return true; }
    for (const k of sent) pending.add(k);
    keepLocal(pending);
    if (!r || r.offline || r.status === 401) return false;     // (not reached: kept here, sent with the next change)
    if (!warned) {
      warned = true;
      toast(`Your settings could not be kept: ${(r.message || '').replace(/^error: /, '') || 'the server refused them'}.`, { kind: 'error' });
    }
    return false;
  };
  const push = () => {
    timer = 0;
    sending = sending.then(() => post()).catch(() => false);
    return sending;
  };
  const schedule = (ms = 800) => {
    if (!onServer) { keepLocal(pending); return; }
    clearTimeout(timer);
    timer = setTimeout(push, ms);
  };
  // what the server never got (or, the first time, what this page had) goes to it now
  if (onServer && (Object.keys(unsynced).length || (!Object.keys(server).length && Object.keys(local).length))) {
    for (const k of Object.keys(Object.keys(server).length ? unsynced : data)) pending.add(k);
    schedule(0);
  }
  return {
    get onServer() { return onServer; },
    get: (k, d) => prefValue(Object.prototype.hasOwnProperty.call(data, k) ? data[k] : undefined, d),
    set: (k, v) => {
      const val = jsonSafe(v);              // (what is kept is what JSON carries: never NaN or Infinity)
      if (val === undefined) delete data[k]; else data[k] = val;
      touched.add(k);
      pending.add(k);
      schedule();
    },
    /** The server answered after all (it was slow when the page started): its settings, with what this session
     *  changed merged in (the options and lines changed, not whole defaults), are kept there from now on. True when
     *  its copy was taken: the page then shows those settings (start() applies them). */
    attach: (srv) => {
      if (onServer || !isPlainObject(srv)) return false;
      onServer = true;
      const took = Object.keys(srv).length > 0;
      if (took) {
        const mine = {};
        for (const k of touched) mine[k] = data[k];
        data = mergePrefs(mergePrefs(srv, readLocal(UNSYNCED_KEY)), mine);
      }
      for (const k of Object.keys(data)) pending.add(k);
      schedule(0);
      return took;
    },
    /** Send a change still waiting now; resolves once the server answered (or could not be reached). */
    send: () => {
      if (timer) { clearTimeout(timer); return push(); }
      return sending;
    },
    /** Send a change still waiting (the page is going away: a request that outlives it). The changed keys are kept
     *  here too, in case it does not arrive: the next start puts them on top of the server's copy. */
    flush: () => {
      if (!timer) return;
      clearTimeout(timer);
      timer = 0;
      keepLocal(pending);
      try {
        fetch('/api/prefs', { method: 'POST', keepalive: true, cache: 'no-store',
          headers: { 'X-C3D-Token': S.token, 'Content-Type': 'application/json' }, body: JSON.stringify({ prefs: body() }) })
          .then((r) => r.json()).then((d) => { if (d && d.ok) dropLocal(); }).catch(() => {});
      } catch { /* the page is closing */ }
    },
  };
}

// ---------------------------------------------------------------------------------------------------- API client

async function api(path, body, opts = {}) {
  const init = { method: body === undefined ? 'GET' : 'POST', headers: { 'X-C3D-Token': S.token }, cache: 'no-store' };
  if (opts.signal) init.signal = opts.signal;
  if (body !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(body ?? {});
  }
  let res;
  try {
    res = await fetch(path, init);
  } catch (e) {
    if (e && e.name === 'AbortError') throw e;
    if (!S.es || S.es.readyState !== 1) setConn('offline');
    return { ok: false, offline: true, message: 'error: cannot reach the Studio server (is it still running?)' };
  }
  let data = null;
  try { data = await res.json(); } catch { data = null; }
  if (!data || typeof data !== 'object' || Array.isArray(data)) {
    data = { ok: res.ok, message: res.ok ? '' : `error: the Studio server answered ${res.status} ${res.statusText}` };
  }
  if (!res.ok) {
    data.ok = false;
    data.status = res.status;
    if (!data.message) data.message = `error: the Studio server answered ${res.status}`;
    if (res.status === 401) tokenRefused();
  }
  return data;
}

/** GET a binary file with the token header; onProgress(loaded, total) while it arrives. */
async function fetchBinary(url, signal, onProgress) {
  const res = await fetch(url, { headers: { 'X-C3D-Token': S.token }, cache: 'no-store', signal });
  if (!res.ok) {
    let msg = `the server answered ${res.status}`;
    try { msg = (await res.json()).message || msg; } catch { /* not JSON */ }
    if (res.status === 401) tokenRefused();
    const err = new Error(msg);
    err.status = res.status;
    throw err;
  }
  const total = Number(res.headers.get('Content-Length')) || 0;
  if (!res.body || typeof res.body.getReader !== 'function' || !total) {
    const buf = await res.arrayBuffer();
    if (onProgress) onProgress(buf.byteLength, buf.byteLength);
    return buf;
  }
  const reader = res.body.getReader();
  let out = new Uint8Array(total);
  let off = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (off + value.length > out.length) {                  // more than Content-Length said: grow
      const bigger = new Uint8Array(Math.max(out.length * 2, off + value.length));
      bigger.set(out.subarray(0, off));
      out = bigger;
    }
    out.set(value, off);
    off += value.length;
    if (onProgress) onProgress(off, Math.max(total, off));
  }
  return off === out.length ? out.buffer : out.slice(0, off).buffer;
}

function tokenRefused() {
  if (S.tokenBad) return;
  S.tokenBad = true;
  if (S.es) { S.es.close(); S.es = null; }
  clearTimeout(S.esTimer);
  setConn('offline');
  try { sessionStorage.removeItem('c3d-token'); } catch { /* fine */ }
  const text = "This page's key was not accepted.";
  const detail = 'The Studio server was probably restarted with a new key. Paste the link the server printed ' +
    '(…/#token=…) into this tab, or open the Studio again from the Chimera3D Studio app.';
  if (S.firstLoad) bootMessage(text, detail, false);
  else toast(`${text} ${detail}`, { kind: 'error', timeout: 0 });
}

// ---------------------------------------------------------------------------------------------------- toasts

function toast(message, opts = {}) {
  const kind = opts.kind || 'info';
  const box = $('#toasts');
  let t = opts.key ? [...box.querySelectorAll('.toast:not(.leaving)')].find((x) => x.dataset.key === opts.key) || null : null;
  const timeout = opts.timeout ?? (kind === 'error' || kind === 'warn' ? 9000 : 4200);
  if (!t) {
    t = h('div', { class: `toast ${kind}`, role: kind === 'error' || kind === 'warn' ? 'alert' : 'status' });
    if (opts.key) t.dataset.key = opts.key;
    t.append(icon(kind === 'error' || kind === 'warn' ? 'warn' : kind === 'ok' ? 'check' : kind === 'agent' ? 'agents' : 'info'),
      h('div', { class: 'body' }, h('div', { class: 'msg' }), h('div', { class: 'acts', hidden: true })),
      h('button', { type: 'button', class: 'icon-btn x', 'aria-label': 'Dismiss', onclick: () => dismiss(t) }, icon('close')));
    t.addEventListener('mouseenter', () => clearTimeout(t._timer));
    t.addEventListener('mouseleave', () => arm(t, t._timeout));
    box.append(t);
    const all = box.querySelectorAll('.toast:not(.leaving)');
    for (let i = 0; i < all.length - 4; i++) dismiss(all[i]);
  } else {
    t.className = `toast ${kind}`;
  }
  t.querySelector('.msg').textContent = String(message || '');
  const acts = t.querySelector('.acts');
  acts.replaceChildren();
  for (const a of opts.actions || []) {
    const b = h('button', { type: 'button', class: 'btn small', text: a.label });
    b.addEventListener('click', () => { if (!a.keep) dismiss(t); a.run(); });
    if (a.version != null) {                        // an Undo for the step that made this version (see syncUndoButtons)
      b.dataset.undoVersion = String(a.version);
      const cur = S.state && S.state.doc ? Number(S.state.doc.version) : NaN;
      if (cur > Number(a.version)) b.disabled = true;
    }
    acts.append(b);
  }
  acts.hidden = !acts.childElementCount;
  t._timeout = timeout;
  arm(t, timeout);
  return t;

  function arm(el, ms) {
    clearTimeout(el._timer);
    if (ms > 0) el._timer = setTimeout(() => dismiss(el), ms);
  }
}

function dismiss(t) {
  if (!t || t.classList.contains('leaving')) return;
  clearTimeout(t._timer);
  t.classList.add('leaving');
  setTimeout(() => t.remove(), 170);
}

// ---------------------------------------------------------------------------------------------------- menus

let menuState = null;
let menuSkipClick = null;          // the button whose menu a press just closed (its click must not reopen it)

/** items: {label, icon, key, checked, disabled, danger, run} | '-' | {header}. at: an element or {x, y}. */
function openMenu(at, items, label = 'Menu') {
  closeMenu();
  const layer = $('#menu-layer');
  const menu = h('div', { class: 'menu', role: 'menu', 'aria-label': label, tabindex: '-1' });
  for (const it of items) {
    if (!it) continue;
    if (it === '-') { menu.append(h('div', { class: 'sep', role: 'separator' })); continue; }
    if (it.header) { menu.append(h('div', { class: 'mh', role: 'presentation', text: it.header })); continue; }
    const checkable = typeof it.checked === 'boolean';
    const b = h('button', {
      type: 'button', class: 'mi' + (it.danger ? ' danger' : ''), role: checkable ? 'menuitemcheckbox' : 'menuitem',
      'aria-checked': checkable ? String(it.checked) : null, disabled: !!it.disabled, tabindex: '-1', title: it.title || null,
    });
    if (checkable) b.append(icon('check', 'tick'));
    else if (it.icon) b.append(icon(it.icon));
    b.append(h('span', { class: 'lbl', text: it.label }));
    if (it.key) b.append(h('span', { class: 'key', text: it.key }));
    b.addEventListener('click', () => {
      // focus goes back where the menu came from first: an item that moves it itself (Rename, a dialog) still wins,
      // and a dialog then gives it back to that button when it closes
      closeMenu(true);
      try { it.run && it.run(); } catch (e) { toast(`error: ${e.message}`, { kind: 'error' }); }
    });
    menu.append(b);
  }
  layer.append(menu);
  // place it under the anchor (or at the point); when it does not fit, on the side with more room, scrolling
  const r = menu.getBoundingClientRect();
  const a = at instanceof Element ? at.getBoundingClientRect() : { left: at.x, right: at.x, top: at.y, bottom: at.y };
  const gap = at instanceof Element ? 4 : 0;
  const below = innerHeight - a.bottom - gap - 8, above = a.top - gap - 8;
  let y;
  if (r.height <= below || below >= above) {
    y = a.bottom + gap;
    menu.style.maxHeight = `${Math.max(120, below)}px`;
  } else {
    const hgt = Math.min(r.height, above);
    y = a.top - gap - hgt;
    menu.style.maxHeight = `${Math.max(120, above)}px`;
  }
  let x = a.left;
  if (x + r.width > innerWidth - 6) x = Math.max(6, innerWidth - r.width - 6);
  menu.style.left = `${Math.round(x)}px`;
  menu.style.top = `${Math.round(Math.max(6, y))}px`;
  if (at instanceof Element) at.setAttribute('aria-expanded', 'true');
  const prevFocus = document.activeElement;
  menuState = { menu, anchor: at instanceof Element ? at : null, prevFocus };
  menu.focus({ preventScroll: true });
  menu.addEventListener('keydown', menuKeys);
  setTimeout(() => document.addEventListener('pointerdown', menuOutside, true), 0);
}

function menuItems() {
  return menuState ? [...menuState.menu.querySelectorAll('.mi:not(:disabled)')] : [];
}

function menuKeys(e) {
  const items = menuItems();
  const i = items.indexOf(document.activeElement);
  if (e.key === 'ArrowDown') { e.preventDefault(); items[(i + 1) % items.length]?.focus(); }
  else if (e.key === 'ArrowUp') { e.preventDefault(); items[(i - 1 + items.length) % items.length]?.focus(); }
  else if (e.key === 'Home') { e.preventDefault(); items[0]?.focus(); }
  else if (e.key === 'End') { e.preventDefault(); items[items.length - 1]?.focus(); }
  else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeMenu(true); }
  else if (e.key === 'Tab') { e.preventDefault(); closeMenu(true); }
  else if (e.key.length === 1 && /\S/.test(e.key) && !e.metaKey && !e.ctrlKey) {
    const k = e.key.toLowerCase();
    const start = i < 0 ? 0 : i + 1;
    const hit = [...items.slice(start), ...items.slice(0, start)].find((b) => b.textContent.trim().toLowerCase().startsWith(k));
    if (hit) { e.preventDefault(); hit.focus(); }
  }
}

function menuOutside(e) {
  if (!menuState) return;
  if (menuState.menu.contains(e.target)) return;
  const anchor = menuState.anchor;
  closeMenu(false);
  if (anchor && anchor.contains(e.target)) {                 // a press on the button that opened it just closes it
    menuSkipClick = anchor;
    setTimeout(() => { if (menuSkipClick === anchor) menuSkipClick = null; }, 600);
  }
}

function closeMenu(restoreFocus = false) {
  if (!menuState) return false;
  const { menu, anchor, prevFocus } = menuState;
  menuState = null;
  document.removeEventListener('pointerdown', menuOutside, true);
  menu.remove();
  if (anchor) anchor.setAttribute('aria-expanded', 'false');
  if (restoreFocus) {
    // the button or field it came from, if it is still on the page (one removed while the menu was open: the view).
    // What an item removes afterwards (Delete) is handled where it is removed: renderTree and renderProps.
    const back = [anchor, prevFocus].find((el) => el && el !== document.body && el.isConnected && typeof el.focus === 'function');
    (back || $('#view') || $('#tree'))?.focus?.({ preventScroll: true });
  }
  return true;
}

function menuButton(btn, build, label) {
  btn.addEventListener('click', () => {
    if (menuSkipClick === btn) { menuSkipClick = null; return; }
    if (menuState && menuState.anchor === btn) { closeMenu(true); return; }
    openMenu(btn, build(), label);
  });
  btn.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      openMenu(btn, build(), label);
      menuItems()[0]?.focus();
    }
  });
}

// ---------------------------------------------------------------------------------------------------- dialogs

function openDialog(dlg) {
  closeMenu();
  if (!dlg.open) dlg.showModal();
}

function setupDialogs() {
  for (const dlg of document.querySelectorAll('dialog.dlg')) {
    for (const b of dlg.querySelectorAll('[data-close]')) b.addEventListener('click', () => dlg.close('cancel'));
    // a click on the dimmed backdrop closes (the press has to start there too: no closing at the end of a text drag)
    let downOnBackdrop = false;
    dlg.addEventListener('pointerdown', (e) => { downOnBackdrop = e.target === dlg; });
    dlg.addEventListener('click', (e) => {
      if (e.target === dlg && downOnBackdrop && dlg.id !== 'dlg-confirm') dlg.close('cancel');
    });
  }
}

/** A question: resolves with the chosen button's value ('cancel' for Esc). There is one question dialog: a question
 *  asked while another is open waits for that one's answer (it never replaces it). title may instead be a function
 *  called when the question's turn comes, giving {title, text, buttons} (or a promise of it), or null when there is
 *  nothing to ask by then (ask resolves null). Either way it counts as a question from the moment it is asked.
 *  A question is about a document (opts.doc, a docId; by default the one open when it is asked): when another one
 *  opens, it is closed if open and never shown if still waiting, and resolves 'cancel' (its Replace never runs).
 *  opts.doc null: about no document. */
function ask(title, text, buttons, opts = {}) {
  S.askCount++;
  const doc = opts.doc !== undefined ? opts.doc : (docId(S.state && S.state.doc) || null);
  const gone = () => docIsGone(doc);
  const later = typeof title === 'function';               // (no dialog until its turn comes and it is built)
  let waiting = later;
  if (waiting) S.askWaiting++;
  const settled = () => { if (waiting) { waiting = false; S.askWaiting--; } };
  const run = async () => {
    if (gone()) { settled(); docGone(); return 'cancel'; }
    let q = { title, text, buttons };
    if (later) {
      try { q = await title(); } finally { settled(); }
      if (gone()) { docGone(); return 'cancel'; }
      if (!q) return null;
    }
    return askNow(q.title, q.text, q.buttons, doc);
  };
  const p = S.askChain.then(run, run).finally(() => { settled(); S.askCount--; });
  S.askChain = p.catch(() => {});
  return p;
}

/** The docId a document has now: the page's own Save As gives the same document (same objects, same history) a new
 *  key, so a colour, a look or a question made for it before still counts for it. Forced requests (a Replace)
 *  keep their exact key instead: the file they answered for is no longer the open one. The open document's own
 *  key is always itself; a chain of renames stops there, and at a key it has been through (Save As back to an
 *  earlier name). */
function currentDoc(k) {
  const open = docId(S.state && S.state.doc);
  const seen = new Set();
  let x = k;
  while (x != null && x !== open && S.renamed.has(x) && !seen.has(x)) { seen.add(x); x = S.renamed.get(x); }
  return x;
}

/** Where the page's own Save As took a document: the end of its chain of renames (itself when it has none). */
function renamedTo(k) {
  const seen = new Set();
  let x = k;
  while (x != null && S.renamed.has(x) && !seen.has(x)) { seen.add(x); x = S.renamed.get(x); }
  return x;
}

/** The open document's key, as a state or a reply shows it (version: theirs). A change that is not the page's own
 *  Save As (another document was opened: by you, another client, an agent) forgets every rename: nothing made
 *  before it counts for the document opened, not even when it is one a Save As started from. While a Save As of
 *  the page's is being written, the change may be that one: its reply decides (settleSwitch). */
function sawDoc(key, version) {
  if (!key) return;
  const v = Number(version);
  if (Number.isFinite(v)) {
    if (S.docSeen != null && v < S.docSeen) return;        // (a read answered late: older than what was seen)
    S.docSeen = v;
  }
  if (key === S.docKey) return;
  const prev = S.docKey;
  S.docKey = key;
  if (prev == null) return;
  if (S.saveAsBusy) { if (S.switchedFrom == null) S.switchedFrom = prev; return; }
  if (renamedTo(prev) !== key) S.renamed.clear();
}

/** After a Save As reply of the page's: a document change seen while it was written was its own, or another one. */
function settleSwitch() {
  const from = S.switchedFrom;
  S.switchedFrom = null;
  if (from != null && renamedTo(from) !== S.docKey) S.renamed.clear();
}

/** Is a question about this document void now? Another document is open (not the same one under the name the
 *  page's own Save As gave it); while such a Save As is being written its new key is not known yet, so not yet. */
function docIsGone(doc) {
  if (doc == null) return false;
  const cur = currentDoc(doc);
  return cur !== docId(S.state && S.state.doc) && cur !== S.saveAsBusy;
}

/** The question on screen is closed, cancelled, when its document is no longer open (see docIsGone). */
function closeStaleQuestion() {
  if (S.openAsk && docIsGone(S.openAsk.doc)) { S.openAsk.finish('cancel'); docGone(); }
}

/** A question about a document that is no longer open was closed (or never shown): say so, once for a switch. */
function docGone() {
  toast('Another document is open now: the question about the one before was closed, and nothing was done.',
    { kind: 'info', key: 'doc-gone', timeout: 6000 });
}

function askNow(title, text, buttons, doc = null) {
  const dlg = $('#dlg-confirm');
  $('#confirm-title').textContent = title;
  $('#confirm-text').textContent = text;
  const row = $('#confirm-buttons');
  row.replaceChildren();
  return new Promise((resolve) => {
    let done = false;
    const finish = (v) => {
      if (done) return;
      done = true;
      if (S.openAsk && S.openAsk.finish === finish) S.openAsk = null;
      dlg.removeEventListener('close', onClose);
      if (dlg.open) dlg.close();
      resolve(v);
    };
    S.openAsk = { doc, finish };                            // (applyState closes it when another document opens)
    // close() only queues the dialog's 'close' event: the question before this one closed the dialog just before
    // this one opened it again, so its event can arrive now. A 'close' while the dialog is open again is not this
    // question's (only Esc, which leaves the dialog closed, cancels it)
    const onClose = () => { if (!dlg.open) finish('cancel'); };
    dlg.addEventListener('close', onClose);
    let first = null;
    for (const b of buttons) {
      const el = h('button', { type: 'button', class: 'btn' + (b.primary ? ' primary' : '') + (b.danger ? ' danger' : ''), text: b.label });
      el.addEventListener('click', () => finish(b.value));
      row.append(el);
      if (b.primary) first = el;
    }
    openDialog(dlg);
    (first || row.lastElementChild)?.focus();
  });
}

// ---------------------------------------------------------------------------------------------------- the viewer

function vcall(method, ...args) {
  const v = S.viewer;
  if (!v || typeof v[method] !== 'function') return undefined;
  try {
    return v[method](...args);
  } catch (e) {
    console.error(`viewer.${method}`, e);
    if (!S.viewerErrors) S.viewerErrors = new Set();
    if (!S.viewerErrors.has(method)) {
      S.viewerErrors.add(method);
      toast(`The 3D view had a problem (${method}): ${e && e.message ? e.message : e}`, { kind: 'error' });
    }
    return undefined;
  }
}

async function startViewer() {
  const canvas = $('#view');
  let Viewer;
  try {
    ({ Viewer } = await import('./viewer.js'));
  } catch (e) {
    viewerUnavailable('The 3D view could not load', `viewer.js: ${e && e.message ? e.message : e}`);
    return;
  }
  try {
    S.viewer = new Viewer(canvas, {
      onSelect: (name, mods) => onViewerSelect(name, mods || {}),
      onTransform: (t) => onViewerTransform(t),
      onTransformLive: (t) => onViewerTransformLive(t),
      onContextMenu: (e) => onViewerContextMenu(e || {}),
      onHover: (name) => setHover(name),
      onRigBone: (j) => onRigBone(j),
      onRigEdit: (ed) => onRigEdit(ed),
      onRigPaint: (p) => onRigPaint(p),
      onRigTime: (t) => onRigTime(t),
      onReady: () => { S.viewerReady = true; },
      // textures come with the page's key (an embedded page may not be allowed to keep it in sessionStorage)
      loadImage: async (name) => new Blob([await fetchBinary(`/api/image/${encodeURIComponent(name)}`)]),
    });
  } catch (e) {
    S.viewer = null;
    viewerUnavailable('This browser cannot show the 3D view', `${e && e.message ? e.message : e}\n\nEverything else works: ` +
      'the list of objects, the properties, the commands. Chimera3D Studio needs WebGL 2 (Safari 15+, Chrome, Firefox).');
    return;
  }
  if (S.viewer.ok === false) {                              // no WebGL 2: our own message, in the view's place
    if (S.viewer.msgEl) S.viewer.msgEl.style.display = 'none';
    viewerUnavailable('This browser cannot show the 3D view', `${S.viewer.error || 'WebGL 2 is not available.'}\n\n` +
      'Everything else works: the list of objects, the properties, the commands. The 3D view needs WebGL 2 ' +
      '(Safari 15+, Chrome, Firefox) with graphics acceleration on.');
  }
  $('#view').addEventListener('keyup', syncOrtho);
  vcall('setOptions', { ...S.view });
  vcall('setTool', S.tool);
  if (S.state) {
    vcall('setScene', sceneForViewer());
    vcall('setSelection', S.selection);
    vcall('frame', null);
    pumpGeometry();
    refreshCutPreview();
  }
}

function viewerUnavailable(title, detail) {
  S.viewerProblem = title;
  const box = $('#vmsg');
  box.querySelector('.t').textContent = title;
  box.querySelector('.d').textContent = detail;
  box.hidden = false;
  $('#vempty').hidden = true;
}

const EMPTY_SCENE = { objects: [], materials: [], images: [], world: { color: [0.05, 0.05, 0.06], hex: '#3f3f45', strength: 1 },
  fps: 24, frame_start: 1, frame_end: 240, active_camera: null, resolution: [1920, 1080], bounds: null };

function sceneForViewer() {
  return (S.state && S.state.scene) || EMPTY_SCENE;
}

function onViewerSelect(name, mods) {
  if (name == null) {
    if (!mods.shift) select([]);
    return;
  }
  if (mods.shift || mods.ctrl || mods.meta) toggleSelect(name);
  else select([name]);
}

function onViewerContextMenu(e) {
  const x = Number.isFinite(e.x) ? e.x : innerWidth / 2;
  const y = Number.isFinite(e.y) ? e.y : innerHeight / 2;
  if (e.name && S.objects.has(e.name)) {
    if (!S.selection.includes(e.name)) select([e.name]);
    openMenu({ x, y }, objectMenuItems(e.name), `${e.name}`);
  } else {
    openMenu({ x, y }, [
      { header: 'Add' }, ...addMenuItems(true), '-',
      { label: 'Frame everything', icon: 'frame-all', key: 'Home', run: () => vcall('frame', null) },
      { label: 'Select nothing', icon: 'select', key: 'Esc', disabled: !S.selection.length, run: () => select([]) },
    ], 'Scene');
  }
}

/** The gizmo was released: one run with a line for each object the preview moved (the viewer's `names`: the
 *  visible selected objects that are not under another one of them, and for a resize only those that resize), the
 *  active one first when it is among them (a child of a selected parent just follows its parent's line). */
function onViewerTransform(t) {
  clearLive();
  if (!t || !t.op) return;
  const names = transformNames(t, S.selection, S.objects, t.op === 'scale' ? ACCEPTS.scale : null);
  let lines;
  try { lines = gizmoLines(t, names); } catch (e) { toast(`error: ${e.message}`, { kind: 'error' }); return; }
  const back = () => { vcall('setScene', sceneForViewer()); vcall('setSelection', S.selection); };
  if (!lines.length) { back(); return; }
  runLines(lines).then((r) => { if (!r || !r.changed) back(); });
}

/** While the gizmo drags: a heads-up line and the numbers on the right follow it. */
function onViewerTransformLive(t) {
  if (!t || !t.op || t.done || t.cancelled) { clearLive(); return; }
  try {
    S.liveT = t;
    const hud = $('#hud');
    let text = typeof t.text === 'string' ? t.text : '';
    if (!text && t.op === 'move' && Array.isArray(t.delta)) text = `Move  ${t.delta.map((x) => fmt(x, 3)).join(', ')} m`;
    else if (!text && t.op === 'rotate') text = `Turn  ${fmt(t.degrees, 1)}°  about ${axisText(t.axis)}`;
    else if (!text && t.op === 'scale') text = `Resize  ×${Array.isArray(t.factor) ? t.factor.map((x) => fmt(x, 3)).join(', ') : fmt(t.factor, 3)}`;
    hud.replaceChildren(h('div', { class: 't', text }), t.hint ? h('div', { class: 'hint', text: t.hint }) : null);
    hud.hidden = !text;
    livePropsPreview(t);
  } catch (e) {
    console.error('transform preview', e);
  }
}

function axisText(a) {
  if (!Array.isArray(a)) return '?';
  const i = [0, 1, 2].find((k) => Math.abs(a[(k + 1) % 3]) < 1e-6 && Math.abs(a[(k + 2) % 3]) < 1e-6);
  if (i !== undefined) return (a[i] < 0 ? '-' : '') + AXES[i];
  return a.map((x) => fmt(x, 2)).join(', ');
}

function clearLive() {
  if (!S.liveT) return;
  S.liveT = null;
  $('#hud').hidden = true;
  updateProps();
}

function setHover(name) {
  if (S.hover === name) return;
  const tree = $('#tree');
  if (S.hover) tree.querySelector(`.orow.hover`)?.classList.remove('hover');
  S.hover = name || null;
  if (S.hover) rowFor(S.hover)?.classList.add('hover');
}

// ---- geometry: fetched by fingerprint, at most 4 at a time

function currentPrint(name) {
  const o = S.objects.get(name);
  return o ? o.fingerprint || '' : null;
}

function giveGeometry(name, fp, buf) {
  const prev = S.geo.given.get(name);
  S.geo.given.set(name, { fp, count: prev && prev.fp === fp ? prev.count + 1 : 1 });
  vcall('setGeometry', name, buf);
}

function pumpGeometry() {
  if (!S.viewer || S.viewer.ok === false) return;
  const g = S.geo;
  let needs = vcall('needsGeometry');
  if (!Array.isArray(needs)) needs = [];
  const want = new Map(needs.map((n) => [n.name, n.fingerprint]));
  // stop downloads nobody needs any more (deleted, or the geometry changed again)
  for (const [name, job] of g.inflight) {
    if (want.get(name) !== job.fp) { job.ctrl.abort(); g.inflight.delete(name); }
  }
  for (const name of [...g.spare.keys()]) if (!S.objects.has(name)) g.spare.delete(name);
  const queue = [];
  for (const { name, fingerprint } of needs) {
    if (g.inflight.has(name)) continue;
    const sp = g.spare.get(name);
    if (sp && sp.fp === fingerprint) { g.spare.delete(name); giveGeometry(name, fingerprint, sp.buf); continue; }
    if (g.failed.get(name) === fingerprint) continue;
    // handed over already and asked for again (a lost GL context drops it: fine a few times, never in a loop)
    const gv = g.given.get(name);
    if (gv && gv.fp === fingerprint && gv.count >= 3) {
      g.failed.set(name, fingerprint);
      console.warn(`the 3D view keeps asking for the geometry of ${name}; not fetching it again`);
      continue;
    }
    queue.push({ name, fingerprint });
  }
  // small objects first: the scene fills in quickly, the big scan arrives last
  const size = (n) => { const c = S.objects.get(n)?.counts || {}; return (c.faces || 0) * 3 + (c.verts || 0) + (c.points || 0) + (c.splats || 0) * 4; };
  queue.sort((a, b) => size(a.name) - size(b.name));
  while (g.inflight.size < 4 && queue.length) startFetch(queue.shift());
  showLoading();
}

function startFetch({ name, fingerprint }) {
  const g = S.geo;
  const ctrl = new AbortController();
  const job = { fp: fingerprint, ctrl, loaded: 0, total: 0 };
  g.inflight.set(name, job);
  fetchBinary(`/api/geometry/${encodeURIComponent(name)}`, ctrl.signal, (loaded, total) => {
    job.loaded = loaded; job.total = total;
    showLoadingSoon();
  }).then((buf) => {
    if (g.inflight.get(name) !== job) return;                // replaced or stopped meanwhile
    g.inflight.delete(name);
    const fp = blobFingerprint(buf) || fingerprint;
    if (fp === currentPrint(name)) giveGeometry(name, fp, buf);
    else g.spare.set(name, { fp, buf });                     // newer than our summary: kept for the next one
  }).catch((e) => {
    if (e && e.name === 'AbortError') return;
    if (g.inflight.get(name) === job) g.inflight.delete(name);
    g.failed.set(name, fingerprint);
    if (e && e.status === 404) scheduleReload(0);           // gone meanwhile (deleted, renamed): the next state says
    else toast(`Could not load ${name}: ${e && e.message ? e.message : e}`, { kind: 'error', key: `geo-${name}` });
  }).finally(() => pumpGeometry());
}

let loadingTimer = 0;
function showLoadingSoon() {
  if (loadingTimer) return;
  loadingTimer = setTimeout(() => { loadingTimer = 0; showLoading(); }, 120);
}

function showLoading() {
  const box = $('#vload');
  const jobs = [...S.geo.inflight.values()];
  if (!jobs.length) { box.hidden = true; $('#st-load').hidden = true; return; }
  const loaded = jobs.reduce((a, j) => a + j.loaded, 0);
  const total = jobs.reduce((a, j) => a + j.total, 0);
  const what = jobs.length === 1 ? '1 object' : `${jobs.length} objects`;
  const t = total > 2e6 ? `Loading ${what} · ${bytesText(loaded)} of ${bytesText(total)}` : `Loading ${what}…`;
  box.querySelector('.t').textContent = t;
  box.hidden = false;
  const st = $('#st-load');
  st.textContent = t;
  st.hidden = false;
}

// ---- previews while a field is scrubbed (the viewer draws from world_matrix: move it there, children too)

function previewLocation(name, local) {
  const sc = S.state && S.state.scene;
  const o = S.objects.get(name);
  if (!sc || !o || !o.world_matrix || !S.viewer) return;
  const pf = parentFrame(o, S.objects);
  const d = [0, 1, 2].map((i) => local[i] - o.location[i]);
  const dw = pf ? mat3Vec(pf.lin, d) : d;
  const moved = new Set([name]);
  let grew = true;
  while (grew) {                                             // the object and everything under it
    grew = false;
    for (const x of sc.objects) if (x.parent && moved.has(x.parent) && !moved.has(x.name)) { moved.add(x.name); grew = true; }
  }
  const objects = sc.objects.map((x) => {
    if (!moved.has(x.name) || !x.world_matrix) return x;
    const wm = x.world_matrix.map((r) => r.slice());
    for (let i = 0; i < 3; i++) wm[i][3] += dw[i];
    const b = x.bounds ? x.bounds.map((p) => p.map((c, i) => c + dw[i])) : x.bounds;
    return { ...x, world_matrix: wm, bounds: b, location: x.name === name ? local.slice() : x.location };
  });
  S.preview = true;
  vcall('setScene', { ...sc, objects });
  vcall('setSelection', S.selection);
}

function endPreview() {
  if (!S.preview) return;
  S.preview = false;
  vcall('setScene', sceneForViewer());
  vcall('setSelection', S.selection);
}

// ---------------------------------------------------------------------------------------------------- state and live sync

function scheduleReload(delay = 100) {
  clearTimeout(S.reloadTimer);
  S.reloadTimer = setTimeout(() => { reloadNow().catch(() => {}); }, delay);
}

function reloadNow() {
  if (S.loading) { S.reloadAgain = true; return S.loading; }
  S.loading = (async () => {
    const st = await api('/api/state');
    if (st && st.doc && 'scene' in st) applyState(st);
    else if (S.firstLoad && !S.tokenBad) throw new Error(st && st.message ? st.message : 'no answer');
  })().finally(() => {
    S.loading = null;
    if (S.reloadAgain) { S.reloadAgain = false; scheduleReload(0); }
  });
  return S.loading;
}

/** Wait until the page shows at least this version (after our own change). */
async function ensureVersion(v) {
  for (let i = 0; i < 4 && S.state && (S.state.doc.version ?? 0) < v; i++) {
    try { await reloadNow(); } catch { return; }
  }
}

function applyState(st) {
  const prev = S.state;
  const opened = prev && (prev.doc.scene !== st.doc.scene || prev.doc.source !== st.doc.source);
  S.state = st;
  const objects = (st.scene && st.scene.objects) || [];
  S.objects = new Map(objects.map((o) => [o.name, o]));
  const before = S.selection.join('\n');
  S.selection = S.selection.filter((n) => S.objects.has(n));
  if (S.hover && !S.objects.has(S.hover)) S.hover = null;
  S.preview = false;
  if (opened) {
    S.geo.spare.clear();
    Object.assign(S.cut, { value: null, auto: true, show: true });   // (a new document: the plane starts at its default)
  }
  // a warning about another document is void now (it went: Open, Save As, an agent's open; a reply's doc may have
  // been merged before this state came, so this is checked on every state, not only when `opened` sees the switch)
  const now = docId(st.doc);
  sawDoc(now, st.doc && st.doc.version);                   // (another document: the page's own renames are forgotten)
  for (const x of document.querySelectorAll('.toast[data-doc]:not(.leaving)')) if (x.dataset.doc !== now) dismiss(x);
  // so is a question about it: closed as if cancelled (its Replace never runs); the ones still waiting are never shown.
  // (Not for the page's own Save As: the same document under a new name)
  closeStaleQuestion();
  for (const m of [S.geo.given, S.geo.failed, S.geo.spare]) {   // forget objects that are gone (an undo may bring them back)
    for (const name of [...m.keys()]) if (!S.objects.has(name)) m.delete(name);
  }
  vcall('setScene', sceneForViewer());
  vcall('setSelection', S.selection);
  renderAll();
  syncUndoButtons();
  pumpGeometry();
  if (S.selection.join('\n') !== before) postEmbed('selected', { names: S.selection.slice(), name: activeName() });
  if (S.firstLoad) {
    S.firstLoad = false;
    vcall('frame', null);
    bootDone();
  } else if (opened) {
    vcall('frame', null);
  }
  if (prev && prev.doc.version !== st.doc.version) postEmbed('changed', { version: st.doc.version, doc: st.doc });
}

/** A reply's "doc" (undo/redo state, dirty) shows at once, before the full state arrives. */
function mergeDoc(doc) {
  if (!doc || !S.state) return;
  S.state.doc = { ...S.state.doc, ...doc, version: Math.min(doc.version ?? Infinity, S.state.doc.version ?? 0) };
  sawDoc(docId(S.state.doc), doc.version);                 // (an open's reply says it first)
  renderChrome();
}

function setConn(c) {
  S.conn = c;
  const el = $('#st-live');
  if (!el) return;
  el.classList.toggle('live', c === 'live');
  el.classList.toggle('offline', c === 'offline');
  el.querySelector('.t').textContent = c === 'live' ? 'Live' : c === 'offline' ? (S.tokenBad ? 'Not allowed' : 'Offline, retrying…') : 'Connecting…';
  el.title = c === 'live' ? 'Live: changes made by agents show up here at once'
    : c === 'offline' ? 'Not connected to the Studio server' : 'Connecting to the Studio server';
}

function connectEvents() {
  if (S.tokenBad) return;
  clearTimeout(S.esTimer);
  if (S.es) S.es.close();
  setConn(S.conn === 'live' ? 'connecting' : S.conn);
  let es;
  try {
    es = new EventSource(`/api/events?token=${encodeURIComponent(S.token)}`);
  } catch {
    S.esTimer = setTimeout(connectEvents, S.backoff);
    return;
  }
  S.es = es;
  const data = (e) => { try { return JSON.parse(e.data) || {}; } catch { return {}; } };
  // a stream that (re)connects cannot know what it missed (a problem, a history line, a file that changed on disk
  // move no version): the state is read again every time
  es.addEventListener('hello', () => {
    S.backoff = 1000;
    setConn('live');
    scheduleReload(0);
  });
  es.addEventListener('changed', (e) => {
    const d = data(e);
    // (events come in the server's order: anything but an agent's change ends the agent toast's count)
    if (d.by === 'outside') noteOutsideChange(d.version, d.id);
    else endAgentToast();
    if (!S.state || !(Number(d.version) <= Number(S.state.doc.version))) scheduleReload(100);
  });
  es.addEventListener('opened', () => scheduleReload(0));
  // a new line in the history (also runs that changed nothing: an export, a render, a failed line)
  es.addEventListener('history', () => scheduleReload(100));
  // the scene file cannot be read (or is gone), or the model file changed on disk: the next state says so
  es.addEventListener('problem', () => scheduleReload(0));
  es.addEventListener('chimera-result', (e) => {
    const d = data(e);
    if (!d.ref) return;
    // (Chimera was set up after this page read its places: read them again, so Open lists its chats)
    if (!((S.state && S.state.places) || []).some((p) => p.key === 'chimera')) scheduleReload(0);
    const from = [d.plugin, d.title ? `"${d.title}"` : ''].filter(Boolean).join(' in ');
    toast(`New from Chimera: ${d.name || 'a 3D result'}${from ? ` (${from})` : ''}.`, {
      kind: 'agent', key: `chimera-${d.ref}`, timeout: 20000,
      actions: [{ label: 'Open it', run: () => openPath(d.ref) }],
    });
  });
  es.addEventListener('saved', (e) => {
    const d = data(e);
    scheduleReload(0);
    postSaved(d.path || null, d.version);
  });
  es.onerror = () => {
    if (S.es !== es) return;
    es.close();
    S.es = null;
    setConn('offline');
    api('/api/ping').then(() => {                          // a 401 here means a new server with a new key
      if (S.tokenBad) return;
      S.esTimer = setTimeout(connectEvents, S.backoff);
      S.backoff = Math.min(S.backoff * 2, 15000);
    });
  };
}

/** An agent changed the scene (version: the document's version after it; id: its history entry). The toast counts
 *  only changes that follow one another with nothing in between (an outside change raises the version by exactly 1;
 *  an undo, a redo, an edit or a save in between starts the count again). Its Undo takes back exactly the steps it
 *  counted (their ids), and only while nothing else happened since: the server checks both. */
function noteOutsideChange(version, id) {
  const live = $('#st-live');
  live.classList.remove('pulse');
  void live.offsetWidth;                                     // restart the animation
  live.classList.add('pulse');
  const existing = document.querySelector('.toast[data-key="agent"]:not(.leaving)');
  const v = Number(version);
  const follows = !!existing && Number.isFinite(v) && S.agentVersion === v - 1;
  S.agentChanges = follows ? S.agentChanges + 1 : 1;
  S.agentVersion = Number.isFinite(v) ? v : null;
  const hid = Number(id);
  S.agentIds = [...(follows ? S.agentIds || [] : []), ...(Number.isFinite(hid) ? [hid] : [])].slice(-40);
  const n = S.agentChanges;
  const text = n > 1 ? `An agent changed the scene (${n} changes).` : 'An agent changed the scene.';
  const actions = [];
  if (Number.isFinite(v)) {
    const steps = Math.min(n, 40);
    const ids = S.agentIds.length === steps ? S.agentIds.slice() : null;    // (an older server sends no ids)
    actions.push({ label: n > 1 ? `Undo all ${steps}` : 'Undo it', version: v,
      run: () => undo({ version: v, steps, outside: true, ids }) });
  }
  toast(text, { kind: 'agent', key: 'agent', timeout: 6000, actions });
}

/** The agent toast's count ends: a change of another kind came (yours, an undo, a redo, another page's). upTo: only
 *  if the toast is about changes up to that version (an agent change that came after it keeps its toast). */
function endAgentToast(upTo = null) {
  if (upTo != null && S.agentVersion != null && S.agentVersion > Number(upTo)) return;
  const a = document.querySelector('.toast[data-key="agent"]:not(.leaving)');
  if (a) dismiss(a);
  S.agentChanges = 0;
  S.agentIds = [];
  S.agentVersion = null;
}

/** A toast's Undo works only while the scene is still at the version its step made (an undo, a redo, an agent
 *  or a later edit of yours changes it): the others are greyed out. */
function syncUndoButtons() {
  const v = S.state && S.state.doc ? Number(S.state.doc.version) : NaN;
  if (!Number.isFinite(v)) return;
  for (const b of document.querySelectorAll('.toast button[data-undo-version]')) b.disabled = Number(b.dataset.undoVersion) !== v;
}

// ---------------------------------------------------------------------------------------------------- actions

/** Run something after everything queued before it (so each change is computed on the state the last one left). */
function enqueue(fn, opts = {}) {
  if (opts.mark !== false) S.queued++;                     // (mark false: a wait of the quit check's, not a change)
  const p = S.chain.then(fn, fn);
  S.chain = p.catch(() => {});
  return p;
}

function busy(delta) {
  S.busy = Math.max(0, S.busy + delta);
  clearTimeout(S.busyTimer);
  if (S.busy) {
    S.busyTimer = setTimeout(() => { $('#st-busy').hidden = !S.busy; $('#vprogress').hidden = !S.busy; }, 180);
  } else {
    $('#st-busy').hidden = true;
    $('#vprogress').hidden = true;
  }
}

/**
 * Run command lines as one undo step. `lines` may be a function, called when the run's turn comes (so it is built
 * against the latest state). opts: select ('new' selects what the run made), quiet (no toast when it worked),
 * after (called when it is over), undoable (an Undo button on the toast), doc (run only while that document is the
 * open one: the server refuses it, stale, when another was opened meanwhile), force (may write over the open model
 * file) with seen (only while that file is as the question about it saw it).
 */
function runLines(lines, opts = {}) {
  return enqueue(async () => {
    let list;
    try {
      list = typeof lines === 'function' ? lines() : lines;
    } catch (e) {
      toast(`error: ${e.message}`, { kind: 'error' });
      opts.after?.();
      return { ok: false, message: `error: ${e.message}` };
    }
    if (typeof list === 'string') list = [list];
    list = (list || []).filter((l) => typeof l === 'string' && l.trim());
    if (!list.length) { opts.after?.(); return null; }
    const before = new Set(S.objects.keys());
    busy(+1);
    try {
      // (a forced run names its document: the server refuses it when another one was opened meanwhile, by anyone; and
      // the file as its question saw it: changed since, it is asked again, about what the file is now)
      const body = { lines: list };
      // (a colour or look made before the page's own Save As is for the same document under its new name; a forced
      // run answers for the exact file its question was about)
      if (opts.doc) body.doc = opts.force ? opts.doc : currentDoc(opts.doc);
      if (opts.force) {
        body.force = true;
        if (opts.seen) body.seen = opts.seen;
        if (opts.answers) body.answers = opts.answers;          // (every question this command's Replaces answered)
      }
      const res = await api('/api/run', body);
      // the document this reply is about, as the server named it under its lock: taken now, since the state read
      // below may already show a document another client opened meanwhile
      const about = res.key || docId(res.doc || (S.state && S.state.doc));
      if (res.doc) mergeDoc(res.doc);
      if (res.changed || (res.version && S.state && res.version > S.state.doc.version)) await ensureVersion(res.version);
      else scheduleReload(0);                               // (nothing changed: the history still has a new line)
      if (res.changed) endAgentToast(res.version);          // your own change landed: the agent toast's Undo is past
      if (res.ok && opts.select === 'new') {
        const made = [...S.objects.keys()].filter((n) => !before.has(n));
        if (made.length) select(made);
      }
      report(res, opts, list, about);
      return res;
    } catch (e) {                                            // a bug here must not leave the queue or the page stuck
      console.error('run', e);
      toast(`error: ${e && e.message ? e.message : e}`, { kind: 'error' });
      return { ok: false, message: `error: ${e && e.message ? e.message : e}` };
    } finally {
      busy(-1);
      opts.after?.();
    }
  });
}

/** A run refused because one of its lines would have written over the open model file ({conflict}): the index in
 *  `lines` (as sent) its "Replace it" starts again from, or -1 (no Replace it). The lines before the refused one
 *  ran and are kept (a run keeps the good steps before an error), the refused one wrote nothing and changed nothing
 *  (a failed line leaves the scene as it was), the ones after it never ran: so that line and those after it. A
 *  conflict with no failed line can only be sent whole again when the run changed nothing. */
export function conflictRestart(res, lines) {
  if (!res || res.ok || !res.conflict || !Array.isArray(lines) || !lines.length) return -1;
  const failed = (res.results || []).find((r) => r && r.ok === false && r.command !== '(save)');
  if (!failed) return res.changed ? -1 : 0;
  const cmd = String(failed.command || '').trim();
  const at = Number.isInteger(failed.step) ? failed.step - 1 : -1;
  if (at >= 0 && at < lines.length && String(lines[at]).trim() === cmd) return at;
  // (the server numbers the lines it kept: a line only it reads as blank shifts the count) the nearest same line
  let best = -1;
  lines.forEach((l, i) => { if (String(l).trim() === cmd && (best < 0 || Math.abs(i - at) < Math.abs(best - at))) best = i; });
  return best;
}

/**
 * A run's toast. opts: quiet (none when it worked), undoable (false: no Undo), note (a line added at the end),
 * pick(res) (the message to show instead). Several lines show what each one said (a clamped factor, a note), and
 * the server's own note (res.note: no undo copy could be kept ...) is always shown. lines: what was sent (a
 * refusal to write over the open file then offers Replace it). about: the document the reply is about (its key, taken
 * when it came: runLines).
 */
function report(res, opts = {}, lines = null, about = null) {
  if (!res) return;
  const files = res.files || [];
  const actions = [];
  if (res.ok && files.length) actions.push({ label: S.macKeys ? 'Show in Finder' : 'Show the file', run: () => reveal(files[0]) });
  // a line would have written over the open model file (refused before anything was written there): Replace it
  // sends that line and the ones after it again, allowed to write there (see conflictRestart). Only for the document
  // the refusal was about (the server's key for it, not the state read since, which may show another one): none when
  // another one is open by now; the toast goes when another one opens (applyState), and its Replace it checks again
  // at the run's turn (an open queued before it). It answers the file as the refusal saw it (seen): a file changed
  // since is refused again, and that refusal offers Replace it again, with its own reason. So another document's
  // file, or a newer one, is never written over without its own question
  const from = conflictRestart(res, lines);
  const id = about || res.key || docId(res.doc || (S.state && S.state.doc));
  const here = id === docId(S.state && S.state.doc);
  if (from >= 0 && here) {
    const seen = typeof res.seen === 'string' ? res.seen : null;
    // (one command can write several such files: each Replace adds its answer, path and seen, to the ones before, as
    // the server gives them back: a file the command already wrote over is as it left it)
    const before = res.answers && typeof res.answers === 'object' ? res.answers : (opts.answers || {});
    const answers = { ...before, ...(seen && typeof res.path === 'string' ? { [res.path]: seen } : {}) };
    actions.push({ label: 'Replace it', run: () => runLines(() => {
      if (docId(S.state && S.state.doc) === id) return lines.slice(from);
      toast('That warning was about a file that is no longer open: nothing was written.', { kind: 'info', timeout: 3500 });
      return [];
    }, { ...opts, force: true, doc: id, seen, answers }) });
  }
  // (a run that stopped at an error keeps the lines before it: that is a step to undo too)
  if (res.changed && opts.undoable !== false && Number.isFinite(Number(res.version))) {
    const v = Number(res.version);
    actions.push({ label: 'Undo', version: v, run: () => undo({ version: v }) });
  }
  const resNote = typeof res.note === 'string' ? res.note : '';       // (the server's: e.g. no undo copy after a step)
  if (res.ok && opts.quiet && !files.length && !opts.note && !resNote) return;
  let msg = res.message || (res.ok ? 'Done.' : 'error: it did not work');
  if (res.ok && typeof opts.pick === 'function') msg = opts.pick(res) || msg;
  else if (res.ok) {
    const said = (res.results || []).filter((r) => r && r.message && r.command !== '(save)').map((r) => r.message);
    if (said.length > 1) msg = said.length <= 4 ? said.join('\n') : [...said.slice(0, 3), `… and ${said.length - 3} more`].join('\n');
  }
  for (const n of [opts.note, resNote]) if (n && !msg.includes(n)) msg += `\n${n}`;
  // a Replace it refused: the file changed on disk again after its question (the server says so itself: again)
  // (a Replace refused again says so itself, again: a refusal without it asks about another file of the command)
  if (from >= 0 && !here) {                                 // (its question cannot be answered here any more)
    msg = `${msg.replace(/\s*Replace it with this export\?\s*$/, '')}\n(Another document is open now.)`;
  }
  const isRefusal = !res.ok && /^nothing to (undo|redo)/.test(msg);
  const t = toast(msg, { kind: res.ok ? 'ok' : isRefusal ? 'info' : 'error', actions });
  if (from >= 0 && here && t && t.dataset) t.dataset.doc = id;
}

/**
 * Undo. opts (from a toast's Undo): version (only if the scene is still at that version: the server refuses
 * otherwise, so the step it undoes is the one the toast was about), steps (that many), outside (only changes
 * made outside the Studio). Without opts: the latest step, whatever it was (the Undo button, ⌘Z).
 */
function undo(opts = {}) {
  if (opts.version == null && textFocused()) { document.execCommand('undo'); return; }
  enqueue(async () => {
    busy(+1);
    try {
      const body = {};
      if (opts.version != null) body.version = opts.version;
      if (Array.isArray(opts.ids) && opts.ids.length) body.ids = opts.ids;     // (exactly these steps, or nothing)
      else if (opts.steps > 1) body.steps = opts.steps;
      if (opts.outside) body.outside = true;
      const r = await api('/api/undo', body);
      if (r.doc) mergeDoc(r.doc);
      if (r.changed) { endAgentToast(r.version); await ensureVersion(r.version); }
      else scheduleReload(0);
      // (put_back: a link had been put in place of the scene file; Undo put the scene back, no step was undone)
      const done = r.put_back ? r.message : opts.steps > 1 ? (r.message || `Undone (${opts.steps} steps).`) : 'Undone.';
      toast(r.ok ? done : r.message || 'nothing to undo', { kind: r.ok ? 'ok' : 'info', timeout: r.ok ? 2200 : 5000 });
    } finally { busy(-1); }
  });
}

function redo() {
  if (textFocused()) { document.execCommand('redo'); return; }
  enqueue(async () => {
    busy(+1);
    try {
      const r = await api('/api/redo', {});
      if (r.doc) mergeDoc(r.doc);
      if (r.changed) { endAgentToast(r.version); await ensureVersion(r.version); }
      toast(r.ok ? 'Redone.' : r.message || 'nothing to redo', { kind: r.ok ? 'ok' : 'info', timeout: 2200 });
    } finally { busy(-1); }
  });
}

const docPath = () => (S.state ? S.state.doc.source || S.state.doc.scene : '');
const isDirty = () => !!(S.state && S.state.doc && S.state.doc.dirty);

/** A value still being typed in the properties (or a rename in the list) is part of what happens next: it is
 *  committed first (leaving the field commits it, and its run is queued before whatever comes after). A change that
 *  first asks something ("Replace its own colours?") is waited for: await this before queueing what comes next
 *  (save, export, render, open), and that runs after the answer, with the change in it (or without, on Cancel). */
async function commitEditing() {
  const a = document.activeElement;
  if (a && isTextField(a) && a.id !== 'cmd' && a.id !== 'filter' && (a.closest('#props-body') || a.classList.contains('rename'))) a.blur();
  for (const p of document.querySelectorAll('#props-body input[type="color"]')) if (p._flush) p._flush();  // (a pick being gathered)
  while (S.pendingEdits.size) await Promise.all([...S.pendingEdits].map((p) => p.catch(() => {})));
}

/** A field change that may ask first: while it is waiting, saves and the quit check know (commitEditing). Its
 *  promise settles once its run is queued (or it was cancelled). */
function pendingEdit(p) {
  S.pendingEdits.add(p);
  const done = () => { S.pendingEdits.delete(p); };
  p.then(done, done);
  return p;
}

/** A colour or look change on its way (queued or running, until its state has come back): a colour picked meanwhile
 *  asks (or not) from the state it leaves, not from the one before it. p: its run (forSelection's promise). */
function colourRun(p) {
  S.colourRuns.add(p);
  const done = () => { S.colourRuns.delete(p); };
  p.then(done, done);
  return p;
}

/** Is a question waiting on the person? (A change that asks asks at once, in the same turn as the field's commit.) */
const asking = () => S.askCount > 0 || !!(document.querySelector('#dlg-confirm') || {}).open;

/** Before the document is replaced: keep, drop or cancel unsaved changes to a model file. */
async function okToLeave() {
  await commitEditing();                                    // (a change waiting on its question is answered first)
  await enqueue(async () => {});                            // (what was just typed is in the document now)
  if (!isDirty() || S.state.doc.kind !== 'file') return true;
  const name = S.state.doc.name || 'this file';
  const v = await ask(`Save the changes to ${name}?`, `${name} has changes that are not written to the file yet. ` +
    'If you go on without saving, they are lost.', [
    { label: 'Cancel', value: 'cancel' }, { label: "Don't save", value: 'drop', danger: true },
    { label: 'Save', value: 'save', primary: true }]);
  if (v === 'cancel') return false;
  if (v === 'save') return await save();
  return true;
}

/** Open: the Studio's own dialog (recent files, Chimera's chats, the usual folders); in the Mac app it also has
 *  "Choose a file…" for the system's panel. */
function openFile() {
  fileDialog('open');
}

/** File > Open from Chimera… : the Open dialog at Chimera's chats. Chimera may have been set up since the page last
 *  read its places, so they are read again first (the dialog says so when Chimera's chats are still not there). */
async function openFromChimera() {
  if (!((S.state && S.state.places) || []).some((p) => p.key === 'chimera')) await reloadNow().catch(() => {});
  fileDialog('open', 'chimera');
}

async function openPath(path) {
  path = String(path || '').trim();
  if (!path) return;
  if (!(await okToLeave())) return;
  return enqueue(async () => {
    busy(+1);
    try {
      const r = await api('/api/open', { path });
      if (r.ok && !r.already) S.selection = [];
      if (r.ok) await reloadNow().catch(() => {});
      if (r.ok && r.already) vcall('frame', null);           // (already open: same document, same undo steps)
      toast(r.message || (r.ok ? 'Opened.' : 'error: could not open it'), { kind: r.ok ? 'ok' : 'error' });
      return r;
    } finally { busy(-1); }
  });
}

async function openAgentsScene() {
  if (!(await okToLeave())) return;
  return enqueue(async () => {
    busy(+1);
    try {
      const r = await api('/api/open-agents', {});
      if (r.ok && !r.already) S.selection = [];
      if (r.ok) await reloadNow().catch(() => {});
      if (r.ok && r.already) vcall('frame', null);
      toast(r.message || (r.ok ? "Opened the agents' scene." : 'error'), { kind: r.ok ? 'ok' : 'error' });
      return r;
    } finally { busy(-1); }
  });
}

/** Which document is open (a warning about one is void once another is open). */
const docId = (d) => (d ? `${d.kind}|${d.scene}|${d.source}` : '');

/** A save that wrote the file but left objects out (a .obj holds no lights or cameras ...): the document is still
 *  unsaved. Says what is missing and offers Save As, for that document only (the warning goes when another
 *  document opens: applyState). A Save As from a scene (kept_in, not_in_file): the Studio now edits the written
 *  file, which never held them; they are still in that scene, so it offers to open it (not Save As, which would
 *  save the written file without them). from: the document the Save As came from. extra: more actions. about: the
 *  document the warning is about (the reply's, taken when it came: the state read since may show another one). */
function leftOutToast(res, from = null, extra = [], about = null) {
  const names = res.left_out || res.not_in_file || [];
  const msg = res.message || `Written, but ${names.join(', ')} ${names.length === 1 ? 'is' : 'are'} not in it.`;
  const id = about || docId(S.state && S.state.doc);
  const sameDoc = (run) => () => {
    if (docId(S.state && S.state.doc) === id) run();
    else toast('That warning was about a file that is no longer open.', { kind: 'info', timeout: 3500 });
  };
  let action;
  if (res.kept_in) {
    // (openPath knows the agents' scene by its path too: the label says which it is)
    const agents = !!(from && from.agents && from.scene === res.kept_in);
    action = { label: agents ? "Open the agents' scene" : `Open ${basename(res.kept_in) || res.kept_in}`,
      run: sameDoc(() => (agents ? openAgentsScene() : openPath(res.kept_in))) };
  } else {
    action = { label: 'Save As…', run: sameDoc(() => saveAs()) };
  }
  const t = toast(msg, { kind: 'warn', timeout: 14000, actions: [action, ...extra] });
  if (t && t.dataset) t.dataset.doc = id;
}
const leftOut = (res) => !!(res && Array.isArray(res.left_out) && res.left_out.length);
const notInFile = (res) => !!(res && res.kept_in && Array.isArray(res.not_in_file) && res.not_in_file.length);

/** The skeleton a glTF on disk holds, in words: a reply's rig ({bones, animations, kept}). */
export function rigWords(rig) {
  const count = (v) => { const n = Math.floor(Number(v)); return Number.isFinite(n) && n > 0 ? n : 0; };
  const nb = count(rig && rig.bones), na = count(rig && rig.animations);
  return (nb ? `a skeleton (${nb} bone${nb === 1 ? '' : 's'})` : 'a skeleton')
    + (na ? ` and ${na} animation${na === 1 ? '' : 's'}` : '');
}

/** A reply's rig whose write keeps none of it (rig.kept null): the file would get a plain mesh. */
export const rigPlain = (rig) => !(rig && rig.kept);

/** What rides a file's bones (rig.props, rig.prop_names: meshes, cameras or lights hung on them), in words: 'sword',
 *  'sword and shield', 'sword, shield, bow and 2 more'. */
export function rigRiders(rig) {
  const count = (v) => { const n = Math.floor(Number(v)); return Number.isFinite(n) && n > 0 ? n : 0; };
  const n = count(rig && rig.props);
  const names = (rig && Array.isArray(rig.prop_names) ? rig.prop_names : []).slice(0, 3).map(String);
  if (!names.length) return `${n} object${n === 1 ? '' : 's'}`;
  if (n > names.length) names.push(`${n - names.length} more`);
  return names.length === 1 ? names[0] : `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`;
}

/** What writing over such a file loses: every question about writing over it says so. rig.kept: what the write keeps
 *  of it (null: nothing, a plain mesh; {animations}: the skeleton and these animations; {other}: another skeleton);
 *  rig.morphs (shape keys) and rig.props (what rides its bones) are never written back. */
export function rigLoss(rig, subject, what = 'this version') {
  const count = (v) => { const n = Math.floor(Number(v)); return Number.isFinite(n) && n > 0 ? n : 0; };
  const na = count(rig && rig.animations);
  const gone = na ? 'they are' : 'it is';
  const kept = rig && rig.kept;
  if (!kept) {
    return `${subject} has ${rigWords(rig)}, which ${what} does not have: written over, the file keeps only the `
      + `plain mesh, and ${gone} lost.`;
  }
  if (kept.other) return `${subject} has ${rigWords(rig)} of its own: written over, it gets ${what}'s skeleton instead, and ${gone} lost.`;
  const k = Math.min(count(kept.animations), na);
  let text = `${subject} has ${rigWords(rig)}: written over, it keeps the skeleton`;
  if (k < na) text += ` and ${k} of the animations whole, and ${na - k} lose${na - k === 1 ? 's' : ''} what ${what} does not have`;
  else if (na) text += ` and its animation${na === 1 ? '' : 's'}`;
  const extra = [];
  if (count(rig.morphs)) extra.push('its shape keys (morph targets) are lost');
  const np = count(rig.props);
  if (np) extra.push(`${rigRiders(rig)} no longer move${np === 1 ? 's' : ''} with its bones`);
  if (extra.length) text += (k < na ? '; ' : ', but ') + extra.join(' and ');
  return `${text}.`;
}

/** Save: a model file is written back; a scene saves as it goes. Resolves true when it worked (false when the format
 *  could not hold everything: the document stays unsaved). A file that changed on disk since it was opened (or a
 *  Save target that was already there) is not replaced without asking. A Save is about the document open when it
 *  is made (doc: the server saves nothing when another one was opened meanwhile, by anyone); a Replace answers the
 *  file as its question saw it (seen: a file changed again since is asked about again). */
async function save(opts = {}) {
  await commitEditing();
  const r = await enqueue(async () => {
    busy(+1);
    try {
      // the document this Save is about. Asked for one by key (the quit question's Save): the page's own Save As since
      // (one queued ahead of this Save too, since this runs after it) gave it a new name, and that is followed; a
      // forced Save (a Replace) keeps its exact key
      const asked = !opts.doc ? docId(S.state && S.state.doc) : opts.force ? opts.doc : currentDoc(opts.doc);
      const body = asked ? { doc: asked } : {};
      if (opts.force) {
        body.force = true;
        if (opts.seen) body.seen = opts.seen;
      }
      const res = await api('/api/save', body);
      const about = res.key || asked;
      if (res.doc) mergeDoc(res.doc);
      await reloadNow().catch(() => {});
      // (asked below, after the queue moves on; a forced Save refused because the file changed again after its
      // question says so itself, again: one refused for a skeleton no question named yet is a first question)
      if (!res.ok && res.conflict) return { ...res, asked: about, again: !!res.again };
      if (res.stale) toast('Another document is open now: nothing was saved.', { kind: 'info' });
      else if (res.ok && leftOut(res)) leftOutToast(res, null, [], about);
      else toast(res.message || (res.ok ? 'Saved.' : 'error: not saved'), { kind: res.ok ? 'ok' : 'error' });
      if (res.ok) postSaved(res.path || docPath(), res.version);
      return res;
    } finally { busy(-1); }
  });
  if (r && !r.ok && r.conflict) {
    // (also when a Replace came back: the file changed again after that question, and this one says so: r.again)
    const v = await askConflict(r);
    if (v === 'replace') return save({ force: true, doc: r.asked, seen: r.seen });
    if (v === 'saveas') saveAs();
    return false;
  }
  return !!(r && r.ok) && !leftOut(r);
}

/** The file on disk is not the one the Studio opened or last saved, or writing over it would lose some of its skeleton
 *  (conflict 'rig'): replace it, save under another name, or not. what: 'save', or 'export' (an export that would
 *  write over the open file). The question is about the document the refusal was about (r.asked): it closes,
 *  cancelled, when another one opens. r.again: it answers a Replace that was refused because the file changed on disk
 *  again after its question (an agent may still be writing it). r.rig: the file has a skeleton, which every question
 *  about it names (writing over it loses it). */
function askConflict(r, what = 'save') {
  const d = (S.state && S.state.doc) || {};
  const path = r.path || d.source || 'the file';
  const name = basename(path) || path;
  const exists = r.conflict === 'exists';
  const how = what === 'export' ? 'This export would write over it.' : 'Save replaces it with what you see here.';
  const about = { doc: r.asked || r.key || undefined };
  const writer = what === 'export' ? 'this export' : 'this version';
  const loss = r.rig ? ` ${rigLoss(r.rig, 'It', writer)}` : '';
  const buttons = [{ label: 'Cancel', value: 'cancel' }, { label: 'Save As…', value: 'saveas', primary: true },
    { label: 'Replace it', value: 'replace', danger: true }];
  // (an export over another file than the open one: Save As… is no way to keep it, so no such button)
  const other = what === 'export' && r.conflict === 'rig';
  const exportButtons = [{ label: 'Cancel', value: 'cancel', primary: true },
    { label: 'Replace it', value: 'replace', danger: true }];
  if (r.again) {
    // (not the same question again: the Replace just chosen wrote nothing, because the file is not the one it saw)
    const rest = r.conflict === 'open'
      ? `This export would write over ${path}, the file you have open, with only what it exports. Save writes your whole document there.`
      : `${what === 'export' ? how : 'Save replaces that newer version with yours.'}`;
    return ask(`${name} changed on disk again`, `${path} changed on disk again after you chose Replace it (an agent `
      + `or another app may still be writing it), so nothing was written. ${rest}${loss}`, other ? exportButtons : buttons,
    about);
  }
  if (r.conflict === 'open') {
    // (nothing changed on disk: the export would land on the file that is open, with only what it exports)
    return ask(`Write over ${name}?`, `This export would write over ${path}, the file you have open, with only what it `
      + 'exports (hidden objects, or the other objects for an export of one, are left out). Save writes your whole '
      + `document there.${loss}`, buttons, about);
  }
  if (other) {
    // (another file than the open one: an export's default name, or a path typed in the command box)
    const title = rigPlain(r.rig) ? `Write a plain mesh over ${name}?` : `Write over ${name}?`;
    return ask(title, `This export would write over ${path}. ${rigLoss(r.rig || {}, 'It', 'this export')} `
      + 'To keep it, cancel and export under another name (an export is named after its object).', exportButtons,
    about);
  }
  if (r.conflict === 'rig') {
    // (the file is as the Studio opened or saved it, but writing it again loses what this version does not have)
    const title = rigPlain(r.rig) ? `Replace ${name} with a plain mesh?` : `Replace ${name}?`;
    return ask(title, `${rigLoss(r.rig || {}, name)} Save As… keeps ${name} as it is `
      + 'and saves what you see here under another name.', buttons, about);
  }
  const text = exists
    ? `${path} is already there (changes saved to it earlier, or another file with this name). ${how}`
    : `${path} changed on disk after the Studio opened it (an agent or another app wrote it). ${what === 'export' ? how : 'Save replaces that version with yours.'}`;
  return ask(exists ? `Replace ${name}?` : `${name} changed on disk`, text + loss, buttons, about);
}

function suggestedSave() {
  const d = S.state ? S.state.doc : {};
  const name = d.kind === 'file' ? basename(d.source) : d.agents_scene ? 'scene.c3d' : basename(d.scene) || 'scene.c3d';
  let folder = d.kind === 'file' ? dirname(d.source) : d.agents_scene ? '' : dirname(d.scene);
  if (!folder && S.state && S.state.data_dir) folder = `${S.state.data_dir}/out`;
  return { name, folder };
}

async function saveAs() {
  await commitEditing();
  const { name, folder } = suggestedSave();
  // (the document this Save As is for: what its dialog or panel answers is saved only while it is still the open one)
  S.saveAsDoc = docId(S.state && S.state.doc) || null;
  if (S.native) postNative({ type: 'save-panel', name, folder, purpose: 'save-as' });
  else fileDialog('save');
}

/** Save As to a path. opts.replace: a file already there may be replaced (the Mac app's save panel asked). Without
 *  it the server refuses an existing file ({exists, seen}) and the page asks first. A glTF there with a skeleton
 *  the write would lose is refused even with replace ({exists, rig, seen}: the save panel's question does not
 *  say what would be lost), and so is a file that changed after its question or while it was written ({exists, again,
 *  seen}): the page asks, and its Replace sends opts.seen (that file as the question saw it; changed since, it is
 *  asked about again). opts.doc: the document the Save As was started for (the server saves nothing when another one
 *  is open by then, whoever opened it). */
async function saveAsPath(path, opts = {}) {
  path = String(path || '').trim();
  if (!path) return null;
  await commitEditing();
  const r = await enqueue(async () => {
    busy(+1);
    try {
      const d = S.state && S.state.doc;
      const from = d ? { agents: !!d.agents_scene, scene: d.scene } : null;   // (what the Save As came from)
      // its Replace saves that document only. A Save As started before an earlier one of the page's landed (queued
      // behind it) is for the same document under the name that one gave it
      const asked = opts.doc ? currentDoc(opts.doc) : docId(d);
      // while it is written, a state read may already show the document under its new name, before this reply says
      // so: a question about it is not closed for that meanwhile (docIsGone), nor are the renames forgotten (sawDoc)
      S.saveAsBusy = asked || null;
      let res;
      try {
        res = await api('/api/save-as', { path, replace: !!opts.replace, ...(opts.seen ? { seen: opts.seen } : {}),
          ...(asked ? { doc: asked } : {}) });
      } finally {
        S.saveAsBusy = null;
      }
      // the same document under a new name (its objects and history go with it): a colour, a look or a question
      // made for it before still counts for it. (Not a Replace: those keep their exact key.) The new name starts
      // with no rename of its own (an earlier one, from before a Save As back to it, is void)
      if (res.ok && res.doc && asked && docId(res.doc) !== asked) {
        S.renamed.delete(docId(res.doc));
        S.renamed.set(asked, docId(res.doc));
      }
      if (res.doc) mergeDoc(res.doc);
      settleSwitch();                                       // (a change seen while it was written: this, or another)
      closeStaleQuestion();                                 // (another document was opened meanwhile: now it is known)
      if (res.exists && (!opts.replace || res.rig || res.again)) return { ...res, asked };     // (asked below)
      await reloadNow().catch(() => {});
      const where = res.path || path;
      const show = { label: S.macKeys ? 'Show in Finder' : 'Show the file', run: () => reveal(where) };
      if (res.stale) toast('Another document is open now: nothing was saved.', { kind: 'info' });
      else if (res.ok && (leftOut(res) || notInFile(res))) leftOutToast(res, from, [show], res.doc ? docId(res.doc) : null);
      else if (!res.ok && res.written) {
        // written, but the Studio could not switch to it (it still edits what it had): not 'saved'
        toast(res.message || `${where} was written, but the Studio still edits ${(S.state && S.state.doc.name) || 'the old file'}.`, {
          kind: 'warn', timeout: 14000, actions: [show] });
      } else {
        toast(res.message || (res.ok ? 'Saved.' : 'error: not saved'), { kind: res.ok ? 'ok' : 'error', actions: res.ok ? [show] : [] });
      }
      if (res.ok) postSaved(where, res.version);
      return res;
    } finally { busy(-1); }
  });
  if (r && r.exists && (!opts.replace || r.rig || r.again)) {
    const shown = r.path || path;
    const nm = basename(shown);
    // (its Replace holds only for that file as this question saw it, r.seen: a skeleton there is lost too)
    const head = r.again ? `${shown} changed on disk again after you chose Replace (or while it was being saved), so `
      + 'nothing was written.' : `${shown} already exists.`;
    const text = r.rig ? `${head} ${rigLoss(r.rig, 'It')}` : `${head} Saving replaces it.`;
    const title = r.again ? `${nm} changed on disk again`
      : r.rig && rigPlain(r.rig) ? `Replace ${nm} with a plain mesh?` : `Replace ${nm}?`;
    const v = await ask(title, text, [
      { label: 'Cancel', value: 'cancel', primary: true }, { label: 'Replace', value: 'ok', danger: true }],
    { doc: r.asked || undefined });
    if (v === 'ok') return saveAsPath(shown, { replace: true, doc: r.asked, ...(r.seen ? { seen: r.seen } : {}) });
  }
  return r;
}

/** Export for a target (the whole scene, or one object). An export that would write over the open model file after it
 *  changed on disk is refused by the server ({conflict}): asked like Save, and Replace sends it again with force. */
async function exportTo(target, obj, opts = {}) {
  await commitEditing();
  const r = await enqueue(async () => {
    busy(+1);
    try {
      // (about the document open when it is made: nothing is written when another one was opened meanwhile. A Replace
      // answers the file as its question saw it: a file changed again since is asked about again)
      const asked = opts.doc || docId(S.state && S.state.doc);
      const body = { target };
      if (obj) body.obj = obj;
      if (asked) body.doc = asked;
      if (opts.force) {
        body.force = true;
        if (opts.seen) body.seen = opts.seen;
        if (opts.answers) body.answers = opts.answers;          // (every question this export's Replaces answered)
      }
      const res = await api('/api/export', body);
      const about = res.key || asked;
      if (res.doc) mergeDoc(res.doc);
      scheduleReload(0);                                    // (its line in the history)
      // (asked below; a forced export refused because a file changed again after its question says so itself: again)
      if (!res.ok && res.conflict) return { ...res, asked: about, again: !!res.again };
      report(res, { undoable: false }, null, about);
      return res;
    } finally { busy(-1); }
  });
  if (r && !r.ok && r.conflict) {
    const v = await askConflict(r, 'export');
    // (an export can write several such files: each Replace adds its answer to the ones before, as the server gives
    // them back)
    const before = r.answers && typeof r.answers === 'object' ? r.answers : (opts.answers || {});
    const answers = { ...before, ...(r.seen && typeof r.path === 'string' ? { [r.path]: r.seen } : {}) };
    if (v === 'replace') return exportTo(target, obj, { force: true, doc: r.asked, seen: r.seen, answers });
    if (v === 'saveas') saveAs();
  }
  return r;
}

async function reveal(path) {
  if (!path) return;
  if (S.native) { postNative({ type: 'reveal', path }); return; }
  const r = await api('/api/reveal', { path });
  if (!r.ok) toast(r.message || 'error: could not show it', { kind: 'error' });
}

/** Show the document's file. A model that is not saved yet (a Chimera result before its first Save) has no file:
 *  say where Save puts it, and offer its folder. */
function revealDoc() {
  const d = S.state && S.state.doc;
  if (d && d.kind === 'file' && d.source && d.source_exists === false) {
    const folder = dirname(d.source);
    toast(`Not saved yet: Save (${keyLabel('mod+S')}) writes it to ${d.source}`, {
      kind: 'info', timeout: 8000,
      actions: folder ? [{ label: S.macKeys ? 'Show the folder in Finder' : 'Show the folder', run: () => reveal(folder) }] : [],
    });
    return;
  }
  reveal(docPath());
}

// ---- selection

const activeName = () => (S.selection.length ? S.selection[S.selection.length - 1] : null);
const activeObject = () => (activeName() ? S.objects.get(activeName()) || null : null);

function select(names) {
  let list = names == null ? [] : Array.isArray(names) ? names : [names];
  list = [...new Set(list.map(String))].filter((n) => S.objects.has(n));
  if (list.join('\n') === S.selection.join('\n')) return;
  S.selection = list;
  vcall('setSelection', S.selection);
  updateTreeSelection(true);
  renderProps();
  renderStatus();
  postEmbed('selected', { names: S.selection.slice(), name: activeName() });
}

function toggleSelect(name) {
  if (S.selection.includes(name)) select(S.selection.filter((n) => n !== name));
  else select([...S.selection, name]);
}

// the kinds each action's command takes (it refuses the others, and a refused line stops the run part-way)
const GEO3 = ['mesh', 'points', 'splats'];
const ACCEPTS = { ground: GEO3, center: GEO3, color: [...GEO3, 'light'], scale: [...GEO3, 'empty'], material: ['mesh'] };
const KIND_A = { mesh: 'a mesh', points: 'a point cloud', splats: 'splats', light: 'a light', camera: 'a camera', empty: 'an empty' };

const kindOf = (n) => (S.objects.get(n) || {}).kind;
/** Does any selected object (or the given names) take this action? (Buttons and menu items go grey when none does.) */
const anyFits = (kinds, names = S.selection) => names.some((n) => kinds.includes(kindOf(n)));

/** One run with a line per selected object: make(name, index, names in the run). opts.kinds: only those kinds (the
 *  others are named in the toast); opts.what: the action's name for that note; opts.parentsFirst: lines for parents
 *  before their children's (what a parent's line does carries its children along, so theirs come after). Other opts
 *  go to runLines. Returns the run's promise. */
function forSelection(make, opts = {}) {
  const { kinds, what, parentsFirst: pf, names: given, ...rest } = opts;
  // opts.names: exactly these objects (a change made for them, which may have waited for its turn), else the
  // selection. Those of them that are gone by then are left out, and when none is left that is said, never dropped
  const gone = (list) => toast(`${what || 'That'} not applied: ${list.slice(0, 4).join(', ')}${list.length > 4 ? ` and ${list.length - 4} more` : ''} `
    + `${list.length === 1 ? 'is' : 'are'} not there any more.`, { kind: 'info' });
  const names = (given || S.selection).filter((n) => S.objects.has(n));
  if (!names.length) {
    if (given && given.length) gone(given);
    return Promise.resolve(null);
  }
  const fits = (n) => !kinds || kinds.includes(kindOf(n));
  const skipped = names.filter((n) => !fits(n));
  const left = skipped.length ? `left out ${skipped.slice(0, 4).map((n) => `${n} (${KIND_A[kindOf(n)] || kindOf(n)})`).join(', ')}` +
    `${skipped.length > 4 ? ` and ${skipped.length - 4} more` : ''}: ${what || 'that'} does not apply to ${skipped.length === 1 ? 'it' : 'them'}` : '';
  if (skipped.length === names.length) { toast(`Nothing to do: ${left.replace(/^left out /, '')}.`, { kind: 'info' }); return Promise.resolve(null); }
  const want = names.filter(fits);
  return runLines(() => {
    let run = want.filter((n) => S.objects.has(n) && fits(n));
    if (given && !run.length) gone(want);                  // (gone while it waited in the queue)
    if (pf) run = parentsFirst(run, S.objects);
    return run.map(make);
  }, { ...rest, note: left ? `(${left})` : '' });
}

/** "To the middle": shapes, point clouds and splats with `center` (their middle); a light, camera or empty is moved
 *  to x = y = 0 (in the world), keeping its height: `move --to`, which reads where it is when the line runs (after a
 *  parent's line in the same run has carried it along). run: the names in the run. */
function centerLine(n, _i, run = []) {
  const o = S.objects.get(n);
  if (!o) return null;
  if (GEO3.includes(o.kind)) return cmd.center(n);
  const wm = o.world_matrix;
  const p = wm ? [wm[0][3], wm[1][3], wm[2][3]] : o.location;
  const carried = ancestorsOf(n, S.objects).some((a) => run.includes(a));
  if (!carried && fmt(Number(p[0]) || 0, 9) === '0' && fmt(Number(p[1]) || 0, 9) === '0') return null;   // (there already)
  return `move ${quoteWord(n)} --to 0,0,${num(Number(p[2]) || 0, 9)}`;
}

const deleteSelection = () => forSelection(cmd.del);
const duplicateSelection = () => forSelection(cmd.duplicate, { select: 'new' });
const groundSelection = () => forSelection(cmd.ground, { kinds: ACCEPTS.ground, what: 'Floor', parentsFirst: true });
const centerSelection = () => forSelection(centerLine, { parentsFirst: true });

function toggleVisible(name) {
  const o = S.objects.get(name);
  if (!o) return;
  const names = S.selection.includes(name) ? S.selection : [name];
  const show = !o.visible;
  runLines(names.filter((n) => S.objects.has(n)).map((n) => (show ? cmd.show(n) : cmd.hide(n))), { quiet: true });
}

function frameSelection() {
  vcall('frame', S.selection.length ? S.selection.slice() : null);
}

// ---- adding

/** A name no object has, compared without case (commands find 'camera' when the scene has 'Camera'). */
function uniqueName(base) {
  const taken = new Set([...S.objects.keys()].map((n) => n.toLowerCase()));
  if (!taken.has(base.toLowerCase())) return base;
  for (let i = 2; i < 10000; i++) if (!taken.has(`${base}${i}`.toLowerCase())) return `${base}${i}`;
  return `${base}_${Date.now()}`;
}

function addMenuItems(compact = false) {
  const ch = (S.state && S.state.choices) || {};
  const shapes = ch.shapes && ch.shapes.length ? ch.shapes : ['cube', 'sphere', 'cylinder', 'cone', 'torus', 'plane'];
  const kinds = ch.light_kinds && ch.light_kinds.length ? ch.light_kinds : ['sun', 'point', 'spot', 'area'];
  const lightIcon = { sun: 'sun', spot: 'spot', area: 'area' };
  const items = [];
  if (!compact) items.push({ header: 'Shapes' });
  for (const s of shapes) items.push({ label: s[0].toUpperCase() + s.slice(1), icon: 'mesh', run: () => runLines([cmd.add(s)], { select: 'new' }) });
  items.push('-', { label: 'Text…', icon: 'text', run: () => addTextDialog() }, '-');
  if (!compact) items.push({ header: 'Lights' });
  for (const k of kinds) items.push({ label: `${k[0].toUpperCase() + k.slice(1)} light`, icon: lightIcon[k] || 'light', run: () => runLines([cmd.light(k)], { select: 'new' }) });
  const hasCam = [...S.objects.values()].some((o) => o.kind === 'camera');
  items.push('-', {
    label: hasCam ? 'Another camera' : 'Camera', icon: 'camera',
    title: 'A camera that frames the scene',
    run: () => runLines([cmd.camera(hasCam ? uniqueName('camera') : '')], { select: 'new' }),
  });
  return items;
}

function addTextDialog() {
  const dlg = $('#dlg-text');
  const words = $('#text-words');
  openDialog(dlg);
  words.focus();
  words.select();
}

function addTextOk() {
  const words = $('#text-words').value.split(/\r?\n/).map((s) => s.trim()).filter(Boolean).join('|');
  const size = parseNumber($('#text-size').value, 'length');
  const depth = parseNumber($('#text-depth').value, 'length');
  if (!words) { flashBad($('#text-words')); return; }
  if (!(size > 0)) { flashBad($('#text-size')); return; }
  if (!(depth >= 0)) { flashBad($('#text-depth')); return; }
  $('#dlg-text').close();
  runLines([cmd.text(words, size, depth)], { select: 'new' });
}

function flashBad(input) {
  input.classList.remove('bad');
  void input.offsetWidth;
  input.classList.add('bad');
  setTimeout(() => input.classList.remove('bad'), 900);
  input.focus();
}

// ---- object menu (right-click in the view or the list)

function objectMenuItems(name) {
  const o = S.objects.get(name);
  if (!o) return [];
  const many = S.selection.length > 1 && S.selection.includes(name);
  const n = many ? `${S.selection.length} objects` : '';
  const geo = anyFits(ACCEPTS.ground, many ? S.selection : [name]);   // (the action runs on the whole selection)
  return [
    { header: many ? n : name },
    { label: 'Frame', icon: 'frame', key: 'F', run: () => vcall('frame', many ? S.selection.slice() : [name]) },
    { label: 'Rename…', icon: 'text', key: 'F2', disabled: many, run: () => startRename(name) },
    { label: o.visible ? 'Hide' : 'Show', icon: o.visible ? 'eye-off' : 'view', run: () => toggleVisible(name) },
    '-',
    { label: 'Put on the floor', icon: 'ground', disabled: !geo, run: groundSelection },
    { label: 'To the middle', icon: 'center', run: centerSelection },
    { label: 'Duplicate', icon: 'duplicate', key: keyLabel('mod+D'), run: duplicateSelection },
    '-',
    { label: many ? `Delete ${n}` : 'Delete', icon: 'trash', key: S.macKeys ? '⌫' : 'Del', danger: true, run: deleteSelection },
  ];
}

// ---- exporting and rendering

function exportMenuItems() {
  const ch = (S.state && S.state.choices) || {};
  const targets = ch.export_targets && ch.export_targets.length ? ch.export_targets : ['blender', 'mixxer', 'web'];
  const label = { blender: 'For Blender', mixxer: 'For Mixxer', web: "For the web (Chimera's chat)" };
  const one = S.selection.length === 1 ? S.selection[0] : null;
  const items = [{ header: 'The whole scene' }];
  for (const t of targets) items.push({ label: label[t] || t, icon: 'export', run: () => exportTo(t) });
  if (one) {
    items.push('-', { header: `Only ${one}` });
    for (const t of targets) items.push({ label: label[t] || t, icon: 'export', run: () => exportTo(t, one) });
  }
  const out = S.state && S.state.data_dir ? `${S.state.data_dir}/out` : null;
  if (out) items.push('-', { label: 'Show the exports folder', icon: 'reveal', run: () => reveal(out) });
  return items;
}

let renderUrl = null;
let renderFile = null;

async function openRender(start = true) {
  await commitEditing();                                    // (a change waiting on its question first: its dialog)
  const dlg = $('#dlg-render');
  const sel = $('#render-view');
  const views = (S.state && S.state.choices && S.state.choices.views) || ['three-quarter', 'front', 'back', 'left', 'right', 'top', 'camera'];
  const want = S.prefs.get('render-view', 'three-quarter');
  sel.replaceChildren(...views.map((v) => h('option', { value: v, text: v.replace('-', ' ') })));
  sel.value = views.includes(want) ? want : views[0];
  $('#render-size').value = String(S.prefs.get('render-size', 1024));
  $('#render-reveal').querySelector('span').textContent = S.macKeys ? 'Show in Finder' : 'Show the file';
  openDialog(dlg);
  if (start) doRender();
  else $('#render-go').focus();
}

function renderMessage(text, bad = false, spinning = false) {
  const m = $('#render-msg');
  m.replaceChildren();
  if (spinning) m.append(h('span', { class: 'spinner' }));
  if (text) m.append(h('span', { text }));
  m.classList.toggle('bad', bad);
  m.hidden = !text && !spinning;
}

/** The render's notes, under the picture (not over it). */
function renderNotes(text) {
  const n = $('#render-notes');
  if (!n) return;
  n.textContent = text || '';
  n.hidden = !text;
}

async function doRender() {
  const view = $('#render-view').value;
  const size = Number($('#render-size').value) || 1024;
  S.prefs.set('render-view', view);
  S.prefs.set('render-size', size);
  const go = $('#render-go');
  go.disabled = true;
  renderMessage('Rendering…', false, true);
  renderNotes('');
  $('#render-img').classList.add('dim');
  try {
    const r = await enqueue(async () => {
      busy(+1);
      try { return await api('/api/render', { view, size }); } finally { busy(-1); }
    });
    scheduleReload(0);                                      // (its line in the history)
    if (!r || !r.ok) { renderMessage(r && r.message ? r.message : 'error: the render did not work', true); return; }
    const file = (r.files || [])[0];
    if (!file) { renderMessage(r.message || 'The render made no picture.', true); return; }
    const buf = await fetchBinary(`/api/file?path=${encodeURIComponent(file)}`);
    const type = /\.jpe?g$/i.test(file) ? 'image/jpeg' : /\.webp$/i.test(file) ? 'image/webp' : 'image/png';
    if (renderUrl) URL.revokeObjectURL(renderUrl);
    renderUrl = URL.createObjectURL(new Blob([buf], { type }));
    renderFile = file;
    const img = $('#render-img');
    img.src = renderUrl;
    // the view it really is (no camera in the scene: 'camera' renders three-quarter, and the server says so)
    const done = (r.results || []).map((x) => x && x.data && x.data.view).find((x) => typeof x === 'string') || view;
    img.alt = `Render of the scene, ${String(done).replace('-', ' ')} view`;
    img.hidden = false;
    renderMessage('');
    // what the server noted (the view used instead, a smaller size, fewer samples): the lines after the first
    renderNotes(String(r.message || '').split('\n').slice(1).map((s) => s.trim()).filter(Boolean).join('\n'));
    $('#render-path').textContent = `\u200E${file}\u200E`;
    $('#render-path').title = file;
    $('#render-reveal').hidden = false;
    $('#render-open').hidden = !S.native;
    const dl = $('#render-download');
    dl.hidden = !!S.native;
    dl.href = renderUrl;
    dl.download = basename(file);
  } catch (e) {
    renderMessage(`error: ${e && e.message ? e.message : e}`, true);
  } finally {
    go.disabled = false;
    $('#render-img').classList.remove('dim');
  }
}

// ---------------------------------------------------------------------------------------------------- rendering the page

function renderAll() {
  renderChrome();
  renderTree();
  renderProps();
  renderHistory();
  renderStatus();
  renderViewportNotes();
}

/** Top bar, title, status bar: what depends on the document. */
function renderChrome() {
  const d = S.state && S.state.doc;
  if (!d) return;
  $('#b-undo').disabled = !d.can_undo;
  $('#b-redo').disabled = !d.can_redo;
  $('#b-save').classList.toggle('attention', d.kind === 'file' && d.dirty);
  const title = $('#doc-title');
  title.classList.toggle('dirty', !!d.dirty);
  title.querySelector('.name').textContent = d.name || 'untitled';
  title.title = d.source || d.scene || '';
  setIcon(title.querySelector('.ic'), d.kind === 'file' ? 'file' : 'scene');
  const badge = title.querySelector('.badge');
  badge.hidden = false;
  badge.className = 'badge' + (d.agents_scene ? '' : ' file');
  badge.textContent = d.agents_scene ? "agents' scene · live" : d.kind === 'file' ? 'model file' : 'scene';
  const label = `${d.dirty ? '● ' : ''}${d.name || 'untitled'}${d.agents_scene ? " — the agents' scene" : ''}`;
  document.title = `${label} — Chimera3D Studio`;
  const unsaved = !!(d.kind === 'file' && d.dirty);           // (the window's edited dot: a model with changes to save)
  const key = `${label}|${d.source || d.scene}|${d.version}|${unsaved}`;
  if (key !== S.lastTitle) {
    S.lastTitle = key;
    postNative({ type: 'title', title: label, name: label, path: d.source || d.scene || '', dirty: unsaved });
  }
  renderStatus();
}

function renderStatus() {
  const st = S.state;
  if (!st) return;
  const d = st.doc;
  const doc = $('#st-doc');
  const fromChimera = d.origin && d.origin.from === 'chimera';
  doc.textContent = `${fromChimera ? 'From Chimera' : d.kind === 'file' ? 'Model file' : d.agents_scene ? "The agents' scene" : 'Scene'}: ${d.name || ''}`;
  doc.title = (fromChimera ? `From ${d.origin.plugin || 'a reply'} in the Chimera chat "${d.origin.title || ''}"\n` : '')
    + (d.source ? `Save writes to ${d.source}\n(edited in ${d.scene})` : d.scene || '');
  const saved = $('#st-saved');
  if (d.kind === 'file') {
    const fresh = d.source_exists === false;            // (a Chimera result: Save makes it in the out folder)
    const conflict = d.source_conflict === 'changed' || d.source_conflict === 'exists' ? d.source_conflict : '';
    const nm = d.name || 'the file';
    saved.textContent = [d.dirty ? '● Unsaved changes' : fresh ? 'Not saved yet' : conflict ? '' : 'Saved',
      conflict === 'changed' ? `${nm} changed on disk` : conflict ? `${nm} already exists` : ''].filter(Boolean).join(' · ');
    saved.classList.toggle('unsaved', !!d.dirty || !!conflict);
    saved.title = conflict === 'changed'
      ? `${d.source} was changed by something else after the Studio opened it. Save asks before replacing it.`
      : conflict ? `${d.source} is already there (saved earlier?). Save asks before replacing it.`
        : d.dirty || fresh ? `Save (${keyLabel('mod+S')}) writes to ${d.source || 'the file'}` : 'The file has all your changes';
  } else {
    saved.textContent = 'Saves as you go';
    saved.classList.remove('unsaved');
    saved.title = 'A .c3d scene saves every change at once, as agents do';
  }
  const objs = (st.scene && st.scene.objects) || [];
  let tris = 0, pts = 0, spl = 0;
  for (const o of objs) {
    const c = o.counts || {};
    tris += c.faces || 0; pts += c.points || 0; spl += c.splats || 0;
  }
  const parts = [`${objs.length} object${objs.length === 1 ? '' : 's'}`];
  if (tris) parts.push(`${compact(tris)} tris`);
  if (pts) parts.push(`${compact(pts)} points`);
  if (spl) parts.push(`${compact(spl)} splats`);
  $('#st-counts').textContent = parts.join(' · ');
  const sel = $('#st-sel');
  sel.textContent = S.selection.length === 1 ? `Selected: ${S.selection[0]}` : S.selection.length ? `${S.selection.length} selected` : '';
  const prob = $('#st-problem');
  const problem = d.problem || (st.scene ? '' : 'The scene cannot be read.');
  prob.hidden = !problem;
  prob.querySelector('.t').textContent = problem || '';
  prob.title = problem || '';
}

function renderViewportNotes() {
  const st = S.state;
  const empty = $('#vempty');
  const msg = $('#vmsg');
  // (the empty scene's Add and Open buttons may have the focus: it goes to the view, never to the page itself)
  const showEmpty = (show) => {
    if (!show && !empty.hidden && empty.contains(document.activeElement)) $('#view')?.focus({ preventScroll: true });
    empty.hidden = !show;
  };
  if (S.viewerProblem) { showEmpty(false); return; }
  if (st && !st.scene) {
    msg.querySelector('.t').textContent = 'The scene cannot be read';
    msg.querySelector('.d').textContent = st.doc.problem || 'The file may be half written. The Studio tries again when it changes.';
    msg.hidden = false;
    showEmpty(false);
    return;
  }
  msg.hidden = true;
  showEmpty(!!(st && st.scene && st.scene.objects.length === 0));
}

// ---- the outliner

const KIND_ORDER = ['mesh', 'points', 'splats', 'light', 'camera', 'empty'];
const KIND_GROUP = { mesh: 'Meshes', points: 'Point clouds', splats: 'Splats', light: 'Lights', camera: 'Cameras', empty: 'Empties' };
const KIND_NAME = { mesh: 'Mesh', points: 'Point cloud', splats: 'Gaussian splats', light: 'Light', camera: 'Camera', empty: 'Empty' };

function kindIcon(o) {
  if (!o) return 'mesh';
  if (o.kind === 'mesh') return o.text ? 'text' : 'mesh';
  if (o.kind === 'light') return { sun: 'sun', spot: 'spot', area: 'area' }[o.light && o.light.kind] || 'light';
  return { points: 'points', splats: 'splats', camera: 'camera', empty: 'empty' }[o.kind] || 'mesh';
}

function metaText(o) {
  const c = o.counts || {};
  if (o.kind === 'mesh') return c.faces != null ? `${compact(c.faces)} tris` : '';
  if (o.kind === 'points') return c.points != null ? `${compact(c.points)} pts` : '';
  if (o.kind === 'splats') return c.splats != null ? `${compact(c.splats)}` : '';
  if (o.kind === 'light') return o.light ? o.light.kind : '';
  if (o.kind === 'camera') return o.camera && Number.isFinite(o.camera.lens_mm) ? `${Math.round(o.camera.lens_mm)}mm` : '';
  return '';
}

function rowFor(name) {
  for (const r of $('#tree').querySelectorAll('.orow')) if (r.dataset.name === name) return r;
  return null;
}

function renderTree() {
  const tree = $('#tree');
  const st = S.state;
  const objs = (st && st.scene && st.scene.objects) || [];
  const filter = $('#filter').value.trim().toLowerCase();
  const collapsed = S.prefs.get('collapsed-groups', {});
  const activeCam = st && st.scene ? st.scene.active_camera : null;
  // (the note shown when there are no objects is part of what is drawn: an unreadable scene and an empty one differ)
  const emptyNote = objs.length ? '' : st && !st.scene ? 'The scene cannot be read right now.'
    : 'No objects yet. Use Add, open a file, or let an agent make something.';
  const sig = JSON.stringify([emptyNote, filter, collapsed, activeCam, objs.map((o) => [o.name, o.kind, o.parent, o.visible, metaText(o), kindIcon(o)])]);
  $('#obj-count').textContent = objs.length ? String(objs.length) : '';
  if (sig === S.treeSig) { updateTreeSelection(); return; }
  // a name being typed in a row stays: the list is rebuilt when the rename ends (S.treeSig stays old till then)
  if (tree.querySelector('input.rename')) { updateTreeSelection(); return; }
  S.treeSig = sig;
  // the row with the focus keeps it; if it went (deleted), the row now in its place takes it (a menu's Delete, the
  // Delete key), else the list itself: focus never falls out of the list to the page
  const focusRow = document.activeElement && document.activeElement.closest ? document.activeElement.closest('#tree .orow') : null;
  const focusName = focusRow ? focusRow.dataset.name : null;
  const focusAt = focusRow ? [...tree.querySelectorAll('.orow')].indexOf(focusRow) : -1;
  const focusInTree = !!focusRow || document.activeElement === tree;
  const frag = document.createDocumentFragment();
  if (emptyNote) frag.append(h('div', { class: 'empty-note', text: emptyNote }));
  const kinds = [...KIND_ORDER, ...new Set(objs.map((o) => o.kind).filter((k) => !KIND_ORDER.includes(k)))];
  let shown = 0;
  for (const kind of kinds) {
    let list = objs.filter((o) => o.kind === kind);
    if (!list.length) continue;
    if (filter) list = list.filter((o) => o.name.toLowerCase().includes(filter));
    if (!list.length) continue;
    const isCollapsed = !filter && !!collapsed[kind];
    const head = h('button', {
      type: 'button', class: 'group-head' + (isCollapsed ? ' collapsed' : ''), 'aria-expanded': String(!isCollapsed),
      onclick: () => {
        const c = { ...S.prefs.get('collapsed-groups', {}) };
        c[kind] = !c[kind];
        S.prefs.set('collapsed-groups', c);
        renderTree();
      },
    }, icon('chev-down', 'chev'), KIND_GROUP[kind] || kind, h('span', { class: 'n', text: String(list.length) }));
    frag.append(head);
    if (isCollapsed) continue;
    for (const [o, depth] of orderByParent(list, !!filter)) {
      shown++;
      const parentElsewhere = o.parent && !list.some((x) => x.name === o.parent);
      const row = h('div', {
        class: `orow k-${o.kind}` + (o.visible ? '' : ' hidden-obj'), role: 'option', 'aria-selected': 'false',
        tabindex: '-1', title: parentElsewhere ? `${o.name} (in ${o.parent})` : o.name,
      },
      icon(kindIcon(o), 'kind-ic'),
      h('span', { class: 'name', text: o.name }),
      o.kind === 'camera' && activeCam === o.name ? h('span', { class: 'star', title: 'The active camera', text: '●' }) : null,
      h('span', { class: 'meta', text: metaText(o) }),
      h('button', { type: 'button', class: 'eye', tabindex: '-1', 'aria-label': `${o.visible ? 'Hide' : 'Show'} ${o.name}`, title: o.visible ? 'Hide' : 'Show' },
        icon(o.visible ? 'view' : 'eye-off')));
      row.dataset.name = o.name;
      row.style.setProperty('--depth', String(depth));
      frag.append(row);
    }
  }
  if (objs.length && !shown) frag.append(h('div', { class: 'empty-note', text: filter ? `Nothing called “${filter}”.` : '' }));
  tree.replaceChildren(frag);
  updateTreeSelection();
  if (focusName) {
    const rows = tree.querySelectorAll('.orow');
    (rowFor(focusName) || rows[Math.min(focusAt, rows.length - 1)] || tree).focus({ preventScroll: true });
  } else if (focusInTree && document.activeElement !== tree) tree.focus({ preventScroll: true });
}

/** Objects in list order with each one's children (in the same group) under it. */
function orderByParent(list, flat) {
  if (flat) return list.map((o) => [o, 0]);
  const names = new Set(list.map((o) => o.name));
  const kids = new Map();
  const roots = [];
  for (const o of list) {
    if (o.parent && o.parent !== o.name && names.has(o.parent)) {
      if (!kids.has(o.parent)) kids.set(o.parent, []);
      kids.get(o.parent).push(o);
    } else roots.push(o);
  }
  const out = [];
  const seen = new Set();
  const walk = (o, d) => {
    if (seen.has(o.name)) return;
    seen.add(o.name);
    out.push([o, Math.min(d, 8)]);
    for (const c of kids.get(o.name) || []) walk(c, d + 1);
  };
  roots.forEach((o) => walk(o, 0));
  for (const o of list) if (!seen.has(o.name)) walk(o, 0);    // (a parent loop)
  return out;
}

function updateTreeSelection(scroll = false) {
  const sel = new Set(S.selection);
  const act = activeName();
  for (const r of $('#tree').querySelectorAll('.orow')) {
    const n = r.dataset.name;
    const on = sel.has(n);
    r.classList.toggle('sel', on);
    r.classList.toggle('active', n === act);
    r.classList.toggle('hover', n === S.hover);
    r.setAttribute('aria-selected', String(on));
  }
  if (act && scroll) {
    const r = rowFor(act);
    if (r) {
      const tree = $('#tree');
      const a = r.getBoundingClientRect(), b = tree.getBoundingClientRect();
      if (a.top < b.top || a.bottom > b.bottom) r.scrollIntoView({ block: 'nearest' });
    }
  }
}

function setupTree() {
  const tree = $('#tree');
  tree.addEventListener('click', (e) => {
    const row = e.target.closest('.orow');
    if (!row) { if (e.target === tree) select([]); return; }
    const name = row.dataset.name;
    if (e.target.closest('.eye')) { toggleVisible(name); return; }
    if (e.target.closest('.rename')) return;
    if (e.shiftKey || e.metaKey || e.ctrlKey) toggleSelect(name);
    else select([name]);
    row.focus({ preventScroll: true });
  });
  tree.addEventListener('dblclick', (e) => {
    const row = e.target.closest('.orow');
    if (row && !e.target.closest('.eye')) startRename(row.dataset.name);
  });
  tree.addEventListener('contextmenu', (e) => {
    const row = e.target.closest('.orow');
    if (!row) return;
    e.preventDefault();
    const name = row.dataset.name;
    if (!S.selection.includes(name)) select([name]);
    openMenu({ x: e.clientX, y: e.clientY }, objectMenuItems(name), name);
  });
  tree.addEventListener('keydown', (e) => {
    if (e.target.closest('.rename')) return;
    const rows = [...tree.querySelectorAll('.orow')];
    if (!rows.length) return;
    const cur = e.target.closest('.orow') || rowFor(activeName());
    let i = cur ? rows.indexOf(cur) : -1;
    const go = (j) => {
      j = clamp(j, 0, rows.length - 1);
      const r = rows[j];
      if (e.shiftKey) { if (!S.selection.includes(r.dataset.name)) select([...S.selection, r.dataset.name]); }
      else select([r.dataset.name]);
      r.focus({ preventScroll: false });
    };
    if (e.key === 'ArrowDown') { e.preventDefault(); go(i + 1); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); go(i < 0 ? rows.length - 1 : i - 1); }
    else if (e.key === 'Home') { e.preventDefault(); go(0); }
    else if (e.key === 'End') { e.preventDefault(); go(rows.length - 1); }
    else if ((e.key === 'Enter' || e.key === 'F2') && cur) { e.preventDefault(); startRename(cur.dataset.name); }
    else if (e.key === ' ' && cur) { e.preventDefault(); toggleVisible(cur.dataset.name); }
    else if ((e.key === 'f' || e.key === 'F') && !e.metaKey && !e.ctrlKey) { e.preventDefault(); frameSelection(); }
  });
  $('#filter').addEventListener('input', () => renderTree());
  $('#filter').addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && e.target.value) { e.preventDefault(); e.stopPropagation(); e.target.value = ''; renderTree(); }
    else if (e.key === 'ArrowDown') { e.preventDefault(); tree.querySelector('.orow')?.focus(); }
  });
}

/** Rename in place (the list row, or the name field on the right when the row is not shown). */
function startRename(name) {
  const row = rowFor(name);
  if (!row) { const f = $('#props-body input.name'); if (f) { f.focus(); f.select(); } return; }
  const label = row.querySelector('.name');
  if (!label) return;
  const input = h('input', { type: 'text', class: 'rename', value: name, 'aria-label': `New name for ${name}`, spellcheck: 'false' });
  label.replaceWith(input);
  input.focus();
  input.select();
  let done = false;
  const finish = (ok) => {
    if (done) return;
    done = true;
    const to = input.value.trim();
    input.replaceWith(label);
    if (ok && to && to !== name) {
      if (S.objects.has(name)) runLines([cmd.rename(name, to)], { select: 'new' });
      else toast(`${name} is not in the scene any more (an agent changed it): nothing renamed.`, { kind: 'info' });
    }
    renderTree();                                          // (what changed while the name was typed)
    $('#tree').focus({ preventScroll: true });
  };
  input.addEventListener('keydown', (e) => {
    e.stopPropagation();
    if (e.key === 'Enter') { e.preventDefault(); finish(true); }
    else if (e.key === 'Escape') { e.preventDefault(); finish(false); }
  });
  input.addEventListener('blur', () => finish(true));
}

// ---- the properties panel

/** A number field: Enter or leaving it commits, Esc reverts, ↑/↓ step (Shift ×10, Alt ×0.1), drag the label to scrub. */
function numField(o) {
  const digits = o.digits ?? 4;
  const wrap = h('div', { class: 'num' + (o.axis ? '' : ' plain') + (o.unit ? ' has-unit' : '') });
  const input = h('input', { type: 'text', inputmode: 'decimal', spellcheck: 'false', autocomplete: 'off', 'aria-label': o.label });
  // shown: the value the field stands for; baseText: the text it last put up itself. Only text that differs from
  // baseText was typed (or stepped with ↑/↓): a field that was merely clicked into commits nothing on leaving.
  let shown = null, baseText = '', focused = false, committed = false, scrubbing = false;
  const text = (v) => (v == null || !Number.isFinite(v) ? '' : fmt(v, digits));
  const show = (v) => { shown = v; baseText = input.value = text(v); input.classList.remove('preview'); };
  const commit = () => {
    const t = input.value.trim();
    if (t === baseText) return;                             // untouched
    if (t === text(shown)) { show(shown); return; }         // already that value: nothing to send (untouched again)
    let v = parseNumber(t, o.units || 'plain');
    if (!Number.isFinite(v)) {
      flashBad(input);
      toast(`“${t}” is not a number${o.units === 'length' ? ' (metres; 5cm and 2*0.3 work too)' : ''}.`, { kind: 'error', timeout: 4000 });
      show(shown);                                          // (its own text again: later changes show, leaving sends nothing)
      return;
    }
    if (o.min != null) v = Math.max(o.min, v);
    if (o.max != null) v = Math.min(o.max, v);
    committed = true;
    o.commit(v);
  };
  input.addEventListener('focus', () => {
    focused = true;
    baseText = input.value.trim();
    setTimeout(() => { if (document.activeElement === input) input.select(); }, 0);
  });
  input.addEventListener('blur', () => { focused = false; commit(); });
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); commit(); input.select(); }
    else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); show(shown); input.blur(); }
    else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
      e.preventDefault();
      const cur = parseNumber(input.value, o.units || 'plain');
      const base = Number.isFinite(cur) ? cur : shown ?? 0;
      const step = (o.step ?? 0.1) * (e.shiftKey ? 10 : e.altKey ? 0.1 : 1);
      input.value = text(base + (e.key === 'ArrowUp' ? step : -step));
    }
  });
  if (o.axis) {
    const ax = h('span', { class: `ax ${o.axis}`, text: o.axis.toUpperCase(), title: o.drag ? `Drag to change (Shift: finer, ${S.macKeys ? '⌘' : 'Ctrl'}: snap)` : '', 'aria-hidden': 'true' });
    wrap.append(ax);
    if (o.drag) scrubber(ax);
  }
  wrap.append(input);
  if (o.unit) wrap.append(h('span', { class: 'unit', text: o.unit }));

  // drag the X/Y/Z label left and right to change the value; it commits on release
  function scrubber(handle) {
    handle.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || shown == null) return;
      e.preventDefault();
      try { handle.setPointerCapture(e.pointerId); } catch { /* a pointer the browser does not track */ }
      const start = shown, x0 = e.clientX;
      let value = start, moved = false;
      const onMove = (ev) => {
        const dx = ev.clientX - x0;
        if (!moved && Math.abs(dx) < 3) return;
        moved = true;
        scrubbing = true;
        wrap.classList.add('scrubbing');
        value = start + dx * o.drag * (ev.shiftKey ? 0.1 : 1);
        const snap = o.snap ?? o.step ?? 0.1;
        if (ev.metaKey || ev.ctrlKey) value = Math.round(value / snap) * snap;
        input.value = text(value);
        input.classList.add('preview');
        if (o.preview) o.preview(value);
      };
      const finish = (ev, cancel) => {
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
        window.removeEventListener('pointercancel', onCancel);
        window.removeEventListener('keydown', onKey, true);
        try { handle.releasePointerCapture(e.pointerId); } catch { /* gone */ }
        wrap.classList.remove('scrubbing');
        scrubbing = false;
        if (!moved) { input.focus(); return; }
        if (cancel || fmt(value, digits) === fmt(start, digits)) {
          show(start);
          if (o.preview) o.preview(null);
          return;
        }
        committed = true;
        o.commit(value);
      };
      const onUp = (ev) => finish(ev, false);
      const onCancel = (ev) => finish(ev, true);
      const onKey = (ev) => { if (ev.key === 'Escape') { ev.preventDefault(); ev.stopPropagation(); finish(ev, true); } };
      window.addEventListener('pointermove', onMove);           // (on the window: the drag goes on past the label)
      window.addEventListener('pointerup', onUp);
      window.addEventListener('pointercancel', onCancel);
      window.addEventListener('keydown', onKey, true);
    });
  }
  return {
    el: wrap,
    input,
    set(v) {
      // a field being typed in keeps the typing, unless what it shows was just committed; a field that only has
      // the focus (nothing typed) shows the new value at once (an agent's change, an undo)
      if (scrubbing) return;
      if (focused && !committed && input.value.trim() !== baseText) {
        // (the value changed under the typing: the text it first showed no longer counts as untouched)
        if (text(v) !== text(shown)) baseText = null;
        shown = v;
        return;
      }
      committed = false;
      const all = focused && input.selectionStart === 0 && input.selectionEnd === input.value.length;
      show(v);
      if (focused && all) input.select();
    },
    preview(v) {
      if (focused || scrubbing) return;
      if (v == null) { input.value = text(shown); input.classList.remove('preview'); return; }
      input.value = text(v);
      input.classList.add('preview');
    },
  };
}

function vec3Field(label, o) {
  const fields = [0, 1, 2].map((i) => numField({ ...o, axis: AXES[i], label: `${label} ${AXES[i].toUpperCase()}`,
    commit: (v) => o.commit(i, v), preview: o.preview ? (v) => o.preview(i, v) : null }));
  const row = h('div', { class: 'prow' }, h('span', { class: 'lbl', text: label }), h('div', { class: 'val' }, h('div', { class: 'vec3', style: 'flex:1' }, fields.map((f) => f.el))));
  return {
    el: row,
    set: (v) => fields.forEach((f, i) => f.set(v ? v[i] : null)),
    preview: (v) => fields.forEach((f, i) => f.preview(v ? v[i] : null)),
  };
}

/** A colour picker and its hex field. The text field applies on Enter or leaving it ('change'); the picker's
 *  changes are gathered for a moment (the macOS colour panel can send many), so one pick is one undo step. */
function colorInputs(picker, hexIn, apply) {
  let timer = 0;
  let picked = null;                        // (the pick as it was made: the swatch may show the state again meanwhile)
  picker.addEventListener('input', () => { hexIn.value = picker.value; });
  picker.addEventListener('change', () => {
    clearTimeout(timer);
    picked = picker.value;
    timer = setTimeout(() => { timer = 0; apply(picked); }, 250);
  });
  picker._flush = () => {                   // (commitEditing: a pick still being gathered goes in now)
    if (!timer) return;
    clearTimeout(timer);
    timer = 0;
    apply(picked);
  };
  picker._busy = () => !!timer;             // (a pick being gathered: the swatch keeps it until it goes in)
  hexIn.addEventListener('change', () => apply(hexIn.value));
}

/** A colour as a swatch (<input type=color>) takes it: '#rrggbb' from '#rrggbb' or '#rgb' (any case), else fallback. */
export function swatchHex(hex, fallback) {
  const s = String(hex || '').trim().toLowerCase();
  if (/^#[0-9a-f]{6}$/.test(s)) return s;
  if (/^#[0-9a-f]{3}$/.test(s)) return `#${s.slice(1).split('').map((c) => c + c).join('')}`;
  return fallback;
}

/** The colour fields show the state: the swatch always (unless a pick of the person's is being gathered), the hex
 *  text only while it does not have the focus (what is typed there stays: Enter keeps the focus). */
function showColourFields(picker, hexIn, hex) {
  if (!(picker._busy && picker._busy())) picker.value = hex;
  if (document.activeElement !== hexIn) hexIn.value = hex;
}

function prow(label, ...content) {
  return h('div', { class: 'prow' }, h('span', { class: 'lbl', text: label }), h('div', { class: 'val' }, ...content));
}

function section(id, title, iconName, build, opts = {}) {
  const collapsedAll = S.prefs.get('collapsed-sections', {});
  const isCollapsed = collapsedAll[id] ?? !!opts.collapsed;
  const body = h('div', { class: 'sec-body' });
  const aside = h('span', { class: 'aside' });
  const head = h('button', { type: 'button', class: 'sec-head', 'aria-expanded': String(!isCollapsed) },
    icon('chev-down', 'chev'), icon(iconName), h('span', { text: title }), aside);
  const sec = h('section', { class: 'sec' + (isCollapsed ? ' collapsed' : ''), 'data-sec': id }, head, body);
  head.addEventListener('click', () => {
    const c = { ...S.prefs.get('collapsed-sections', {}) };
    const now = !sec.classList.contains('collapsed');
    c[id] = now;
    S.prefs.set('collapsed-sections', c);
    sec.classList.toggle('collapsed', now);
    head.setAttribute('aria-expanded', String(!now));
    if (opts.onToggle) opts.onToggle(!now);
  });
  build(body, aside);
  return sec;
}

function segmented(options, value, onPick, label) {
  const box = h('div', { class: 'segmented', role: 'radiogroup', 'aria-label': label });
  const buttons = options.map(([v, text, cls]) => {
    const b = h('button', { type: 'button', role: 'radio', class: cls || '', 'aria-checked': String(v === value), text });
    b.addEventListener('click', () => { set(v); onPick(v); });
    return b;
  });
  box.append(...buttons);
  function set(v) { buttons.forEach((b, i) => b.setAttribute('aria-checked', String(options[i][0] === v))); }
  return { el: box, set };
}

function selectEl(options, value, onChange, label) {
  const s = h('select', { 'aria-label': label });
  for (const [v, text] of options) s.append(h('option', { value: v, text }));
  s.value = value;
  s.addEventListener('change', () => onChange(s.value));
  return s;
}

const dims = (b) => (b ? [0, 1, 2].map((i) => Math.max(0, b[1][i] - b[0][i])) : null);

/** The panel on the right: built for the active object's name and kind, then updated in place on every state. */
function renderProps() {
  const body = $('#props-body');
  if (!body) return;
  const o = activeObject();
  const many = S.selection.length > 1;
  const key = !S.state ? 'none' : o ? `obj\n${o.name}\n${o.kind}\n${S.selection.length}\n${o.light ? o.light.kind : ''}\n${!!o.text}\n${!!o.rig}`
    : S.state.scene ? 'scene' : 'scene-unreadable';       // (readable or not: the panel's sections differ)
  rigFollowSelection();
  if (key !== S.propsKey) {
    S.propsKey = key;
    endPreview();
    S.propsUpdaters = [];
    // a control with the focus that the new panel replaces: the same control in it takes the focus (the new
    // object's "More actions" after Duplicate), else the object list (after Delete): never the page itself
    const ae = document.activeElement;
    const had = ae && ae !== body && body.contains(ae) ? (ae.getAttribute('aria-label') || '') : null;
    const parts = !S.state ? [] : o ? objectPanel(o, many) : scenePanel();
    body.replaceChildren(...parts);
    if (had != null && !body.contains(document.activeElement)) {
      const same = had ? [...body.querySelectorAll('button[aria-label]')].find((x) => x.getAttribute('aria-label') === had) : null;
      (same || $('#tree'))?.focus({ preventScroll: true });
    }
    refreshCutPreview();
  }
  updateProps();
}

function updateProps() {
  const o = activeObject();
  for (const up of S.propsUpdaters || []) {
    try { up(o); } catch (e) { console.error('properties', e); }
  }
}

function edit(lines, opts) {
  runLines(lines, { after: endPreview, ...opts });
}

function objectPanel(o0, many) {
  const name = o0.name;
  const ups = S.propsUpdaters;
  const out = [];
  const get = () => S.objects.get(name);

  // header: kind, name (rename), visibility, more
  const nameInput = h('input', { type: 'text', class: 'name', value: name, spellcheck: 'false', 'aria-label': 'Name' });
  const commitName = () => {
    const to = nameInput.value.trim();
    if (!to || to === name) { nameInput.value = name; return; }
    // a rename that worked rebuilds this panel under the new name; one that did not (a name taken) leaves the
    // object as it was, so the field shows its real name again (unless you are typing in it once more)
    runLines([cmd.rename(name, to)], { select: 'new' }).finally(() => {
      if (nameInput.isConnected && document.activeElement !== nameInput) nameInput.value = name;
    });
  };
  nameInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); nameInput.blur(); }
    else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); nameInput.value = name; nameInput.blur(); }
  });
  nameInput.addEventListener('blur', commitName);
  const eye = h('button', { type: 'button', class: 'icon-btn eye-btn', onclick: () => toggleVisible(name) }, icon('view'));
  const more = h('button', { type: 'button', class: 'icon-btn', 'aria-label': 'More actions', title: 'More', 'aria-haspopup': 'menu', 'aria-expanded': 'false' }, icon('more'));
  menuButton(more, () => objectMenuItems(name), name);
  const kindLabel = o0.text ? '3D text' : o0.kind === 'light' && o0.light ? `${o0.light.kind[0].toUpperCase()}${o0.light.kind.slice(1)} light` : KIND_NAME[o0.kind] || o0.kind;
  out.push(h('div', { class: 'p-head' }, h('span', { class: 'kind', title: kindLabel, 'aria-label': kindLabel, role: 'img' }, icon(kindIcon(o0), 'kind-ic')), nameInput, eye, more));
  ups.push((o) => {
    if (!o) return;
    if (document.activeElement !== nameInput && nameInput.value !== o.name) nameInput.value = o.name;
    eye.setAttribute('aria-pressed', String(!!o.visible));
    eye.setAttribute('aria-label', o.visible ? `Hide ${o.name}` : `Show ${o.name}`);
    eye.title = o.visible ? 'Visible: click to hide' : 'Hidden: click to show';
    setIcon(eye.querySelector('svg'), o.visible ? 'view' : 'eye-off');
  });
  if (many) {
    out.push(h('div', { class: 'p-note', text: `${S.selection.length} objects selected. The fields edit ${name} (the last one picked). ` +
      'Delete, Duplicate, Hide and Middle change all of them; Floor changes the shapes, point clouds and splats, ' +
      'Colour those and the lights, Look the meshes (the others are left out).' }));
  }
  const geoKind = ['mesh', 'points', 'splats'].includes(o0.kind);

  // transform
  out.push(section('transform', 'Transform', 'move', (body, aside) => {
    const loc = vec3Field('Location', {
      digits: 4, units: 'length', step: 0.1, drag: 0.01, snap: 0.1,
      commit: (i, v) => edit(() => {
        const cur = get(); if (!cur) return [];
        const t = cur.location.slice(); t[i] = v;
        return locationEditLines(cur, t, parentFrame(cur, S.objects));
      }),
      preview: (i, v) => {
        const o = get();
        if (!o) return;
        if (v == null) { endPreview(); return; }
        const t = o.location.slice(); t[i] = v;
        previewLocation(name, t);
      },
    });
    const rot = vec3Field('Rotation', {
      digits: 2, units: 'angle', step: 15, drag: 0.5, snap: 15,
      commit: (i, v) => edit(() => {
        const cur = get(); if (!cur) return [];
        const t = cur.rotation.slice(); t[i] = v;
        return rotationEditLines(cur, t, parentFrame(cur, S.objects));
      }),
    });
    body.append(loc.el, rot.el);
    let scl = null;
    if (!['light', 'camera'].includes(o0.kind)) {
      scl = vec3Field('Scale', {
        digits: 4, units: 'factor', step: 0.1, drag: 0.005, snap: 0.1,
        commit: (i, v) => edit(() => {
          const cur = get(); if (!cur) return [];
          const t = cur.scale.slice(); t[i] = v;
          return scaleEditLines(cur, t, parentFrame(cur, S.objects));
        }),
      });
      body.append(scl.el);
    }
    const dimText = h('span', { class: 'dims' });
    if (geoKind || o0.kind === 'empty') body.append(prow('Size', dimText));
    const fitIn = numField({ label: 'Fit: longest side in metres', digits: 3, units: 'length', unit: 'm', step: 0.1, commit: () => {} });
    const fitBtn = h('button', { type: 'button', class: 'btn small', text: 'Fit' });
    const doFit = () => {
      const v = parseNumber(fitIn.input.value, 'length');
      if (!(v > 0)) { flashBad(fitIn.input); return; }
      runLines(() => (get() ? [cmd.fit(name, v)] : []));
    };
    fitIn.input.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); doFit(); } });
    fitBtn.addEventListener('click', doFit);
    if (geoKind) body.append(prow('Fit to', fitIn.el, fitBtn));
    const floorBtn = h('button', { type: 'button', class: 'btn small', title: 'Put its bottom on the floor (z = 0): shapes, point clouds and splats', onclick: groundSelection, disabled: !anyFits(ACCEPTS.ground) }, icon('ground'), h('span', { text: 'Floor' }));
    const acts = h('div', { class: 'btn-grid three' },
      floorBtn,
      h('button', { type: 'button', class: 'btn small', title: 'Move it to the middle (x = y = 0), keeping its height', onclick: centerSelection }, icon('center'), h('span', { text: 'Middle' })),
      h('button', { type: 'button', class: 'btn small', title: 'Frame it in the view (F)', onclick: () => vcall('frame', [name]) }, icon('frame'), h('span', { text: 'Frame' })),
      h('button', { type: 'button', class: 'btn small', title: `Duplicate (${keyLabel('mod+D')})`, onclick: duplicateSelection }, icon('duplicate'), h('span', { text: 'Duplicate' })),
      h('button', { type: 'button', class: 'btn small danger', title: 'Delete (Delete key)', onclick: deleteSelection, style: 'grid-column: span 2' }, icon('trash'), h('span', { text: many ? `Delete ${S.selection.length}` : 'Delete' })));
    body.append(acts);
    ups.push((o) => {
      if (!o) return;
      floorBtn.disabled = !anyFits(ACCEPTS.ground);          // (another selection with as many objects keeps this panel)
      if (S.liveT && S.liveT.name === o.name) return;       // the gizmo's preview shows instead
      loc.set(o.location);
      rot.set(o.rotation);
      if (scl) scl.set(o.scale);
      const d = dims(o.bounds);
      dimText.textContent = d ? `${d.map((x) => fmt(x, 3)).join(' × ')} m` : '—';
      if (d && document.activeElement !== fitIn.input) fitIn.set(Math.max(...d));
      aside.textContent = o.parent ? `in ${o.parent}` : '';
    });
    S.liveFields = { name, loc, rot, scl };
  }));

  if (geoKind) out.push(materialSection(o0, get));
  if (o0.kind === 'light') out.push(lightSection(o0, get));
  if (o0.kind === 'camera') out.push(cameraSection(o0, get));
  if (o0.kind === 'mesh' && o0.rig) out.push(rigSection(o0, get));
  if (o0.kind === 'mesh') out.push(meshSection(o0, get));
  if (o0.kind === 'points' || o0.kind === 'splats') out.push(pointsSection(o0, get));
  return out;
}

// ============================================================================================ the rig tools
// A rigged mesh (its skeleton kept from a rigged .glb: chimera3d/rig.py; edited by chimera3d/rig_edit.py) gets a Rig
// section: Pose plays its clips (or shows the rest pose, the T-pose), Bones fits the skeleton into the mesh (drag a
// joint: its bone swings; Move joint moves the pivot), Weights shows a bone's weights as heat and paints them. Look
// (and Pose's rest pose) shows the mesh as it is kept and saved; Bones and Weights show it as it is bound. Every
// change is a bone/weights/straighten command.

export const RIG_MODES = [['off', 'Look'], ['pose', 'Pose'], ['fit', 'Bones'], ['weights', 'Weights']];

/** "x,y,z x,y,z" for a painted path (4 decimals: a tenth of a millimetre) */
export function pathArg(points) {
  return points.map((p) => [0, 1, 2].map((i) => num(p[i], 4)).join(',')).join(' ');
}

function rigOf(name) { const o = S.objects.get(name); return o && o.kind === 'mesh' && o.rig ? o.rig : null; }

function rigSync(extra = {}) {
  const R = S.rig;
  vcall('setRig', { name: R.name, mode: R.mode, bone: R.bone, mirror: R.mirror, clip: R.clip, playing: R.playing,
    speed: R.speed, tool: R.tool, brush: { ...R.brush }, ...extra });
}

/** the rig tools follow the active object: another object (or none) turns them off */
function rigFollowSelection() {
  const o = activeObject();
  const R = S.rig;
  if (!o || !o.rig || o.name !== R.name) {
    if (R.mode !== 'off' || R.name) { R.mode = 'off'; R.playing = false; R.name = o && o.rig ? o.name : null; rigSync(); }
  }
}

function onRigBone(j) {
  S.rig.bone = j;
  for (const up of S.rigUpdaters || []) up();
}

function onRigTime(t) {
  S.rig.t = t;
  for (const up of S.rigTimeUpdaters || []) up(t);
}

function onRigEdit(ed) {
  const name = S.rig.name, rig = rigOf(name);
  if (!rig || !ed || !rig.bones[ed.bone]) return;
  const bone = rig.bones[ed.bone];
  const line = ed.how === 'turn' ? cmd.boneTurn(name, bone, ed.axis, ed.degrees, ed.mirror)
    : cmd.boneMove(name, bone, ed.d, ed.mirror);
  runLines([line]);
}

function onRigPaint(p) {
  const name = S.rig.name, rig = rigOf(name);
  if (!rig || !p || !rig.bones[p.bone] || !p.path.length) return;
  runLines([cmd.weightsPaint(name, rig.bones[p.bone], p)], { quiet: true });   // (a stroke: History says it)
}

function rigSection(o0, get) {
  const name = o0.name;
  const R = S.rig;
  if (R.name !== name) { R.name = name; R.mode = 'off'; R.bone = -1; R.clip = -1; R.playing = false; R.t = 0; }
  S.rigUpdaters = [];
  S.rigTimeUpdaters = [];
  const ups = S.propsUpdaters;
  const rig = () => rigOf(name);
  const boneName = () => { const r = rig(); return r && R.bone >= 0 ? r.bones[R.bone] : null; };
  return section('rig', 'Rig: bones and weights', 'tools', (body, aside) => {
    const r0 = rig();
    aside.textContent = `${r0.bones.length} bones`;
    // ---- mode and bone
    const modeSeg = segmented(RIG_MODES, R.mode, (v) => {
      R.mode = v;
      if (v === 'weights' && R.bone < 0) R.bone = firstBone(rig(), 'hand');
      if (v !== 'pose') R.playing = false;
      rigSync();
      refresh();
    }, 'What the rig tools show');
    const boneSel = h('select', { 'aria-label': 'Bone' });
    boneSel.addEventListener('change', () => { R.bone = Number(boneSel.value); rigSync(); refresh(); });
    const mirror = h('input', { type: 'checkbox', checked: R.mirror });
    mirror.addEventListener('change', () => { R.mirror = mirror.checked; rigSync(); });
    const mirrorRow = h('label', { class: 'check', title: 'Turn, move and paint the other side’s bone the same way (hand_l and hand_r)' },
      mirror, 'Both sides (mirror)');
    body.append(modeSeg.el, prow('Bone', boneSel), mirrorRow);

    // ---- pose: clips and the rest pose
    const pose = h('div', { class: 'rig-box' });
    const clipSel = h('select', { 'aria-label': 'Animation' });
    clipSel.addEventListener('change', () => { R.clip = Number(clipSel.value); R.t = 0; R.playing = R.clip >= 0; rigSync({ t: 0 }); refresh(); });
    const playText = h('span', { text: 'Play' });
    const play = h('button', { type: 'button', class: 'btn small', title: 'Play or pause the animation' }, icon('play'), playText);
    play.addEventListener('click', () => {
      if (R.clip < 0) { const r = rig(); if (r.clips.length) { R.clip = 0; } else return; }
      R.playing = !R.playing; rigSync(); refresh();
    });
    const time = h('input', { type: 'range', min: '0', max: '1', step: 'any', 'aria-label': 'Time in the animation' });
    const timeText = h('span', { class: 'rig-time' });
    time.addEventListener('input', () => {
      const c = rig().clips[R.clip];
      if (!c) return;
      R.playing = false;
      R.t = Math.min(c.start, 0) + Number(time.value) * (c.end - Math.min(c.start, 0));
      rigSync({ t: R.t });
      refresh();
    });
    const speed = selectEl([['0.25', '¼×'], ['0.5', '½×'], ['1', '1×'], ['2', '2×']], String(R.speed), (v) => { R.speed = Number(v); rigSync(); }, 'Speed');
    const bonesOn = h('input', { type: 'checkbox', checked: R.showBones !== false });
    bonesOn.addEventListener('change', () => { R.showBones = bonesOn.checked; vcall('setRig', { showBones: R.showBones }); });
    pose.append(prow('Clip', clipSel, play), h('div', { class: 'slider-row' }, time, timeText), prow('Speed', speed),
      h('label', { class: 'check' }, bonesOn, 'Show the bones'),
      h('div', { class: 'hint-text', text: 'Rest pose: the T-pose the animations start from, as Look shows the mesh and Save writes it: fitted bones show their effect here. Click a joint to pick its bone.' }));
    S.rigTimeUpdaters.push((t) => {
      const c = rig() && rig().clips[R.clip];
      if (!c) return;
      const s = Math.min(c.start, 0), len = Math.max(c.end - s, 1e-6);
      if (document.activeElement !== time) time.value = String((t - s) / len);
      timeText.textContent = `${fmt(t, 2)} / ${fmt(c.end, 2)} s`;
    });

    // ---- bones: fit the skeleton into the mesh
    const fit = h('div', { class: 'rig-box' });
    const toolSeg = segmented([['turn', 'Turn'], ['move', 'Move joint']], R.tool, (v) => { R.tool = v; rigSync(); }, 'What dragging a joint does');
    const nudges = h('div', { class: 'rig-nudge' });
    const turnBy = (axis, deg) => {
      const b = boneName(); if (!b) return;
      runLines(() => (rig() ? [cmd.boneTurn(name, b, axis, deg, R.mirror)] : []));
    };
    const moveBy = (d) => {
      const b = boneName(); if (!b) return;
      runLines(() => (rig() ? [cmd.boneMove(name, b, d, R.mirror)] : []));
    };
    for (const [ax, vec] of [['X', [1, 0, 0]], ['Y', [0, 1, 0]], ['Z', [0, 0, 1]]]) {
      nudges.append(h('span', { class: 'ax ' + ax.toLowerCase(), text: ax }),
        h('button', { type: 'button', class: 'btn small', text: '−5°', title: `Turn the bone 5° about ${ax}`, onclick: () => turnBy(vec, -5) }),
        h('button', { type: 'button', class: 'btn small', text: '+5°', title: `Turn the bone 5° about ${ax}`, onclick: () => turnBy(vec, 5) }),
        h('button', { type: 'button', class: 'btn small', text: '−1 cm', title: `Move the joint 1 cm along ${ax}`, onclick: () => moveBy(vec.map((x) => -0.01 * x)) }),
        h('button', { type: 'button', class: 'btn small', text: '+1 cm', title: `Move the joint 1 cm along ${ax}`, onclick: () => moveBy(vec.map((x) => 0.01 * x)) }));
    }
    fit.append(prow('Drag', toolSeg.el), nudges,
      h('div', { class: 'hint-text', text: 'The mesh as it is bound. Drag a joint: Turn swings the bone above it (the arm follows); Move joint moves the pivot, and the mesh stays. Or pick a bone and press R or G, then X, Y or Z to keep to an axis. An A-pose: in the front view (1), drag each elbow down onto the mesh’s arm, then Weights from bones, then Straighten.' }));

    // ---- weights: heat and the brush
    const wts = h('div', { class: 'rig-box' });
    const brushSeg = segmented([['add', 'Add'], ['subtract', 'Subtract'], ['smooth', 'Smooth'], ['set', 'Set']], R.brush.mode,
      (v) => { R.brush.mode = v; rigSync(); refresh(); }, 'Brush');
    const radius = numField({ label: 'Brush radius in centimetres', digits: 1, unit: 'cm', step: 0.5, min: 0.2, max: 100,
      commit: (v) => { R.brush.radius = v / 100; rigSync(); } });
    const strength = h('input', { type: 'range', min: '0.05', max: '1', step: '0.05', value: String(R.brush.strength), 'aria-label': 'Brush strength' });
    const strengthText = h('span', { class: 'rig-time' });
    strength.addEventListener('input', () => { R.brush.strength = Number(strength.value); strengthText.textContent = fmt(R.brush.strength, 2); rigSync(); });
    const value = numField({ label: 'The weight Set paints (0 to 1)', digits: 2, step: 0.1, min: 0, max: 1,
      commit: (v) => { R.brush.value = v; rigSync(); } });
    const valueRow = prow('Value', value.el);
    const auto = h('button', { type: 'button', class: 'btn small', title: 'Work the weights out from where the bones are, round this bone and the bones after it (and the other side with mirror)' }, h('span', { text: 'From bones: this bone' }));
    auto.addEventListener('click', () => { const b = boneName(); if (b) runLines(() => (rig() ? [cmd.weightsAuto(name, b, R.mirror)] : [])); });
    const autoAll = h('button', { type: 'button', class: 'btn small', title: 'Work every weight out from where the bones are' }, h('span', { text: 'From bones: all' }));
    autoAll.addEventListener('click', () => runLines(() => (rig() ? [cmd.weightsAuto(name, null, false)] : [])));
    const smoothB = h('button', { type: 'button', class: 'btn small', title: 'Even out the weights round this bone' }, h('span', { text: 'Smooth' }));
    smoothB.addEventListener('click', () => { const b = boneName(); if (b) runLines(() => (rig() ? [cmd.weightsSmooth(name, b)] : [])); });
    const give = h('button', { type: 'button', class: 'btn small', title: 'Give this bone’s weights (and the bones after it) to the bone above it: a mitten hand’s fingers to the hand' }, h('span', { text: 'Give to parent' }));
    give.addEventListener('click', () => {
      const r = rig(), b = boneName();
      if (!r || !b || r.parents[R.bone] < 0) return;
      runLines([cmd.weightsGive(name, b, r.bones[r.parents[R.bone]], true, R.mirror)]);
    });
    const take = h('button', { type: 'button', class: 'btn small', title: 'Give the weights of the bones after this one to it: a mitten hand stops bending with its finger bones' }, h('span', { text: 'Take its children’s' }));
    take.addEventListener('click', () => {
      const r = rig(), b = boneName();
      if (!r || !b) return;
      const kids = r.bones.filter((_, k) => r.parents[k] === R.bone);
      if (kids.length) runLines([cmd.weightsGive(name, kids.join(','), b, true, R.mirror)]);
    });
    const mirL = h('button', { type: 'button', class: 'btn small', title: 'Copy the left side’s weights (the character’s own left) onto the right side' }, h('span', { text: 'Left → right' }));
    mirL.addEventListener('click', () => runLines(() => (rig() ? [cmd.weightsMirror(name, 'right')] : [])));
    const mirR = h('button', { type: 'button', class: 'btn small', title: 'Copy the right side’s weights onto the left side' }, h('span', { text: 'Right → left' }));
    mirR.addEventListener('click', () => runLines(() => (rig() ? [cmd.weightsMirror(name, 'left')] : [])));
    wts.append(prow('Brush', brushSeg.el), prow('Radius', radius.el), prow('Strength', strength, strengthText), valueRow,
      h('div', { class: 'btn-grid' }, auto, autoAll, smoothB, give, take, mirL, mirR),
      h('div', { class: 'hint-text', text: 'Paint on the mesh: red moves fully with the bone, blue not at all. Shift-click a joint to pick its bone. Drag on empty space, or with the right button, to turn the view.' }));

    // ---- straighten, and what was fitted
    const fittedNote = h('div', { class: 'p-note info' });
    const straight = h('button', { type: 'button', class: 'btn small primary', title: 'Bend the mesh into the rest pose (the T-pose) and bind it there' }, h('span', { text: 'Straighten into the rest pose' }));
    straight.addEventListener('click', () => runLines(() => (rig() ? [cmd.straighten(name)] : [])));
    body.append(pose, fit, wts, fittedNote, straight);

    function firstBone(r, word) { const i = r ? r.bones.findIndex((b) => b.toLowerCase().includes(word)) : -1; return i >= 0 ? i : 0; }

    function fillBones(r) {
      const key = r.bones.join('\n');
      if (boneSel.dataset.key !== key) {
        boneSel.dataset.key = key;
        const depth = r.bones.map(() => 0);
        for (let j = 0; j < r.bones.length; j++) { let p = r.parents[j], d = 0; while (p >= 0 && d < 30) { d++; p = r.parents[p]; } depth[j] = d; }
        const leaves = new Set(r.leaves || []);
        boneSel.replaceChildren(h('option', { value: '-1', text: '(pick a bone)' }),
          ...r.bones.map((b, j) => h('option', { value: String(j), text: `${' '.repeat(Math.min(depth[j], 8))}${b}${leaves.has(j) ? ' (end)' : ''}` })));
      }
      boneSel.value = String(R.bone);
    }

    function fillClips(r) {
      const key = r.clips.map((c) => c.name).join('\n');
      if (clipSel.dataset.key !== key) {
        clipSel.dataset.key = key;
        clipSel.replaceChildren(h('option', { value: '-1', text: 'Rest pose (T-pose)' }),
          ...r.clips.map((c, i) => h('option', { value: String(i), text: c.name })));
      }
      clipSel.value = String(R.clip);
    }

    function refresh() {
      const r = rig();
      if (!r) return;
      fillBones(r);
      fillClips(r);
      modeSeg.set(R.mode);
      pose.hidden = R.mode !== 'pose';
      fit.hidden = R.mode !== 'fit';
      wts.hidden = R.mode !== 'weights';
      mirror.checked = R.mirror;
      setIcon(play.querySelector('svg'), R.playing ? 'pause' : 'play');
      playText.textContent = R.playing ? 'Pause' : 'Play';
      play.disabled = !r.clips.length;
      time.disabled = R.clip < 0;
      if (R.clip < 0) timeText.textContent = '';
      else for (const up of S.rigTimeUpdaters) up(R.t);
      brushSeg.set(R.brush.mode);
      if (document.activeElement !== radius.input) radius.set(R.brush.radius * 100);
      strength.value = String(R.brush.strength);
      strengthText.textContent = fmt(R.brush.strength, 2);
      if (document.activeElement !== value.input) value.set(R.brush.value);
      valueRow.hidden = R.brush.mode !== 'set';
      const picked = R.bone >= 0;
      for (const b of [auto, smoothB, give, take]) b.disabled = !picked;
      give.disabled = !picked || r.parents[R.bone] < 0;
      take.disabled = !picked || !r.parents.some((p) => p === R.bone);
      const fitted = r.fitted || [];
      if (fitted.length) {
        const shown = fitted.slice(0, 4).join(', ') + (fitted.length > 4 ? ` and ${fitted.length - 4} more` : '');
        fittedNote.textContent = `Fitted into the mesh: ${shown}. Look and Pose show the result (the rest pose, which Save writes); Straighten binds the mesh there, so Bones and Weights show it too.`;
      } else fittedNote.textContent = 'The mesh is bound in its rest pose. Fit bones (Bones), fix weights (Weights), then check the clips (Pose).';
      straight.disabled = !fitted.length;
    }
    S.rigUpdaters.push(refresh);
    ups.push((o) => { if (o && o.name === name && o.rig) refresh(); });
    refresh();
    rigSync();
  });
}

/** The numbers on the right follow the gizmo while it drags. */
function livePropsPreview(t) {
  const f = S.liveFields;
  const o = activeObject();
  if (!f || !o || f.name !== o.name || t.name !== o.name) return;
  if (Array.isArray(t.names) && !t.names.includes(t.name)) return;   // (it only follows a selected parent: its own values stay)
  const pf = parentFrame(o, S.objects);
  if (t.op === 'move' && Array.isArray(t.delta)) {
    let d = t.delta;
    if (pf) {
      const inv = invert3(pf.lin);
      if (!inv) return;
      d = mat3Vec(inv, d);
    }
    f.loc.preview(o.location.map((x, i) => x + d[i]));
  } else if (t.op === 'rotate' && Array.isArray(t.axis)) {
    let axis = t.axis;
    if (pf && pf.rot) axis = mat3Vec(mat3T(pf.rot), axis);
    f.rot.preview(turnEuler(o.rotation, axis, t.degrees));
  } else if (t.op === 'scale' && f.scl) {
    if (typeof t.factor === 'number') f.scl.preview(o.scale.map((x) => x * t.factor));
    else if (Array.isArray(t.factor)) {
      const R = eulerToMat3(o.rotation);
      const idx = [0, 1, 2].map((i) => [0, 1, 2].find((k) => Math.abs(R[k][i]) > 1 - 1e-6));
      if (!pf && idx.every((k) => k !== undefined)) f.scl.preview(o.scale.map((x, i) => x * t.factor[idx[i]]));
    }
  }
}

function invert3(m) {
  const [a, b, c] = m[0], [d, e, f] = m[1], [g, hh, i] = m[2];
  const A = e * i - f * hh, B = -(d * i - f * g), C = d * hh - e * g;
  const det = a * A + b * B + c * C;
  if (!det || !Number.isFinite(det)) return null;
  const s = 1 / det;
  return [[A * s, -(b * i - c * hh) * s, (b * f - c * e) * s], [B * s, (a * i - c * g) * s, -(a * f - c * d) * s],
    [C * s, -(a * hh - b * g) * s, (a * e - b * d) * s]];
}

/** An object's materials as the scene summary lists them (the first is the one a colour or a look changes). */
function materialsOf(o) {
  const mats = (S.state && S.state.scene && S.state.scene.materials) || [];
  return ((o && o.materials) || []).map((m) => mats.find((x) => x.name === m)).filter(Boolean);
}
const firstMaterial = (o) => materialsOf(o)[0] || null;

/** Does o show colours of its own now? Points and splats: has_colors (colours that really vary). A mesh: its vertex
 *  colours, unless the material on every slot turns them off (a colour, chrome or gold did). A slot with no material,
 *  or one naming a material that is missing, shows them (as the viewer and Chimera3D draw it). */
export function showsOwnColours(o, materials) {
  if (!o || !o.has_colors) return false;
  if (o.kind !== 'mesh') return true;
  const mats = materials || [];
  const slots = o.materials || [];
  return !slots.length || slots.some((n) => { const m = mats.find((x) => x.name === n); return !m || m.use_vertex_colors !== false; });
}

/** What a mesh whose own vertex colours are off shows instead: its materials (a texture is an image, `texture` turns
 *  them off too; a joined mesh keeps a material for each of its parts). mine: its materials (missing ones left out). */
export function shownInstead(mine) {
  const all = [...new Map((mine || []).map((m) => [m.name, m])).values()];
  const textured = all.filter((m) => m.texture).length;
  if (all.length <= 1) return textured ? 'its texture shows instead' : 'its material shows one colour';
  if (textured === all.length) return "its materials' textures show instead";
  return textured ? "its materials' textures and colours show instead" : "its materials' colours show instead";
}

function materialSection(o0, get) {
  const name = o0.name;
  const ups = S.propsUpdaters;
  return section('material', 'Material', 'material', (body) => {
    const picker = h('input', { type: 'color', 'aria-label': 'Colour', title: 'Pick a colour' });
    const hexIn = h('input', { type: 'text', spellcheck: 'false', 'aria-label': 'Colour as hex', placeholder: '#rrggbb', style: 'font-family: var(--mono)' });
    // the two inputs show the object's own colour (its first material's); also after a cancelled change. keepText:
    // the hex field has the focus, so what is typed there stays (Enter keeps the focus), and only the swatch follows
    const showColour = (o, keepText = false) => {
      const first = o ? firstMaterial(o) : null;
      const hex = swatchHex(first && first.hex, '#cccccc');
      if (!picker._busy || !picker._busy()) picker.value = hex;
      if (keepText) return;
      hexIn.value = first ? hex : '';
      hexIn.placeholder = first ? '#rrggbb' : 'its own colours';
    };
    // (a change that asks first is pending until it is answered: Save, Export, Render, Open and quitting wait)
    const apply = (hex) => pendingEdit(applyNow(hex));
    // objects with colours of their own (a photo texture, vertex colours, a scan's point colours) lose them: the
    // question about that, for these objects as they are now (null: none of them has colours of its own)
    const colourQuestion = (names) => {
      const mats = (S.state && S.state.scene && S.state.scene.materials) || [];
      const photo = names.map((n) => S.objects.get(n)).filter((o) => o && ACCEPTS.color.includes(o.kind) && (showsOwnColours(o, mats)
        || (o.materials || []).some((m) => mats.find((x) => x.name === m && x.texture))));
      if (!photo.length) return null;
      const meshes = photo.some((o) => o.kind === 'mesh');
      const text = `${photo.map((o) => o.name).join(', ')} ${photo.length === 1 ? 'has' : 'have'} colours of ${photo.length === 1 ? 'its' : 'their'} own `
        + (meshes ? '(a photo texture, vertex colours or a scan\'s colours). ' : '(the colours of the scan). ')
        + `Colour paints ${photo.length === 1 ? 'it' : 'them'} one flat colour instead; Undo brings them back.`
        + (meshes ? ' To keep them on a mesh and change only the finish, use Look (except chrome and gold, which bring their own colour).' : '');
      return { title: photo.length === 1 ? 'Replace its own colours?' : 'Replace their own colours?', text,
        buttons: [{ label: 'Cancel', value: 'cancel' }, { label: 'Paint it', value: 'ok', primary: true }] };
    };
    const applyNow = async (hex) => {
      // the objects (and the document) this colour was typed for: what is selected later, while it waits, is not
      const names = S.selection.filter((n) => S.objects.has(n));
      const doc = docId(S.state && S.state.doc) || null;
      let arg;
      try { arg = hexArg(hex); } catch { flashBad(hexIn); return; }
      let v = 'ok';
      const q = colourQuestion(names);
      if (q && (asking() || S.colourRuns.size)) {
        // what it would ask about may be gone by its turn: another question is open (the system's colour panel stays
        // usable while one is), or a colour picked just before is still on its way. So this colour is decided at its
        // turn, once the changes queued ahead have run, from the state they left (the colour before may have replaced
        // these colours already: then it just paints, nothing more is asked). It counts as a question meanwhile.
        v = (await ask(async () => {
          await new Promise((r) => setTimeout(r, 0));          // (an answer's own change is queued by then)
          await enqueue(async () => {});                       // (and has run: S.objects is what it left)
          return colourQuestion(names);
        }, null, null, { doc })) || 'ok';
      } else if (q) {
        v = await ask(q.title, q.text, q.buttons, { doc });
      }
      if (v !== 'ok') {
        // the fields show the object's colour again. The field keeps the focus the question gave back (no blur: a
        // value set while it has the focus is also its new 'last value', so typing the cancelled colour again asks
        // again, and leaving the field sends nothing). Had nothing the focus when it asked (Save committed the field
        // first), or was the panel rebuilt meanwhile: the colour field takes it, never the page itself
        showColour(get());
        const ae = document.activeElement;
        if (!ae || ae === document.body) {
          const field = hexIn.isConnected ? hexIn : document.querySelector('#props-body input[aria-label="Colour as hex"]');
          (field || $('#tree'))?.focus({ preventScroll: true });
        }
        return;
      }
      // (exactly those objects, in that document: the server runs nothing when another one was opened meanwhile)
      colourRun(forSelection((n) => cmd.color(n, arg), { names, doc: doc || undefined, kinds: ACCEPTS.color, what: 'Colour' }));
    };
    colorInputs(picker, hexIn, apply);
    body.append(prow('Colour', picker, hexIn));
    let look = null;
    const ch = S.state.choices || {};
    // a look: chrome and gold bring a colour of their own: on a mesh with an image texture that removes it, on one with
    // vertex colours (a photo scan) it turns them off, and another look later does not bring either back (asked first:
    // pending till then, as a colour is)
    const pickLook = async (v) => {
      if (!v) return;
      // the objects (and the document) this look was picked for, as for a colour
      const names = S.selection.filter((n) => S.objects.has(n));
      const doc = docId(S.state && S.state.doc) || null;
      const before = (() => { const o = get(); const m = o && firstMaterial(o); return m && m.preset ? m.preset : ''; })();
      const own = Array.isArray(ch.material_presets_own_color) ? ch.material_presets_own_color : ['chrome', 'gold'];
      if (own.includes(v)) {
        const mats = (S.state.scene && S.state.scene.materials) || [];
        const textured = (o) => (o.materials || []).some((m) => mats.find((x) => x.name === m && x.texture));
        const lose = names.map((n) => S.objects.get(n)).filter((o) => o && o.kind === 'mesh'
          && (showsOwnColours(o, mats) || textured(o)));
        if (lose.length) {
          const tex = lose.some(textured), vc = lose.some((o) => showsOwnColours(o, mats));
          const many = lose.length > 1, its = many ? 'their' : 'its';
          const does = [tex ? `removes ${its} texture${many ? 's' : ''}` : '',
            vc ? `turns ${its} vertex colours off` : ''].filter(Boolean).join(' and ');
          const a = await ask(`Use ${v}?`, `${v} gives ${lose.map((o) => o.name).join(', ')} a colour of ${its} `
            + `own: it ${does}. Another look later does not bring ${many || vc ? 'them' : 'it'} back; Undo does.`, [
            { label: 'Cancel', value: 'cancel' }, { label: `Use ${v}`, value: 'ok', primary: true }], { doc });
          if (a !== 'ok') { look.value = before; return; }
        }
      }
      colourRun(forSelection((n) => cmd.material(n, v), { names, doc: doc || undefined, kinds: ACCEPTS.material, what: 'Look' }));
    };
    if (o0.kind === 'mesh') {
      const presets = ch.material_presets || [];
      look = selectEl([['', '—'], ...presets.map((p) => [p, p])], '', (v) => pendingEdit(pickLook(v)), 'Look (material preset)');
      body.append(prow('Look', look));
    }
    const note = h('div', { class: 'hint-text' });
    const list = h('div', { class: 'mat-list' });
    body.append(note, list);
    ups.push((o) => {
      if (!o) return;
      const mats = (S.state.scene.materials || []);
      const mine = o.materials.map((m) => mats.find((x) => x.name === m)).filter(Boolean);
      const first = mine[0];
      showColour(o, document.activeElement === hexIn);    // (the swatch follows the state, focus or not)
      if (look && document.activeElement !== look) look.value = first && first.preset ? first.preset : '';
      const notes = [];
      if (o.kind === 'mesh') {
        if (showsOwnColours(o, mats)) notes.push('It has its own vertex colours; Colour paints the whole object one colour.');
        else if (o.has_colors) notes.push(`Its own vertex colours are off: ${shownInstead(mine)}.`);
        if (!mine.length) notes.push('No material yet: a colour or a look makes one.');
      } else {
        notes.push(o.has_colors ? 'It has the colours of its scan; Colour paints every point one colour (Undo brings them back).'
          : 'Colour paints every point one colour.');
      }
      note.textContent = notes.join(' ');
      note.hidden = !notes.length;
      list.replaceChildren(...mine.map((m) => h('div', { class: 'mat-item', title: m.name },
        h('span', { class: 'swatch', style: `background:${/^#[0-9a-f]{6}$/i.test(m.hex) ? m.hex : '#888'}` }),
        h('span', { class: 'n', text: m.name }),
        h('span', { class: 'd', text: [m.preset, m.metallic ? `metal ${fmt(m.metallic, 2)}` : '', `rough ${fmt(m.roughness ?? 0.5, 2)}`,
          m.texture ? `texture ${m.texture}` : '', m.use_vertex_colors ? 'vertex colours' : ''].filter(Boolean).join(' · ') }))));
      list.hidden = !mine.length;
    });
  });
}

function lightSection(o0, get) {
  const name = o0.name;
  const ups = S.propsUpdaters;
  return section('light', 'Light', 'light', (body) => {
    const kinds = (S.state.choices && S.state.choices.light_kinds) || ['sun', 'point', 'spot', 'area'];
    const kindSel = selectEl(kinds.map((k) => [k, k]), o0.light ? o0.light.kind : 'point', (v) => {
      runLines(() => (get() ? [`light ${quoteWord(v)} ${quoteWord(name)}`] : []));
    }, 'Kind of light');
    body.append(prow('Kind', kindSel));
    const kindNow = () => (get() && get().light ? get().light.kind : 'point');
    const picker = h('input', { type: 'color', 'aria-label': 'Light colour' });
    const hexIn = h('input', { type: 'text', spellcheck: 'false', 'aria-label': 'Light colour as hex', style: 'font-family: var(--mono)' });
    const setColor = (hex) => {
      let arg;
      try { arg = hexArg(hex); } catch { flashBad(hexIn); return; }
      runLines(() => (get() ? [cmd.lightEdit(kindNow(), name, { color: arg })] : []));
    };
    colorInputs(picker, hexIn, setColor);
    body.append(prow('Colour', picker, hexIn));
    const sun = o0.light && o0.light.kind === 'sun';
    const power = numField({ label: sun ? 'Strength' : 'Power in watts', digits: 2, units: sun ? 'plain' : 'power', unit: sun ? '' : 'W', step: sun ? 0.5 : 100, min: 0,
      commit: (v) => runLines(() => (get() ? [cmd.lightEdit(kindNow(), name, { power: v })] : [])) });
    body.append(prow(sun ? 'Strength' : 'Power', power.el));
    const size = numField({ label: 'Size in metres', digits: 3, units: 'length', unit: 'm', step: 0.1, min: 0,
      commit: (v) => runLines(() => (get() ? [cmd.lightEdit(kindNow(), name, { size: v })] : [])) });
    if (!sun) body.append(prow(o0.light && o0.light.kind === 'area' ? 'Width' : 'Softness', size.el));
    let angle = null;
    if (o0.light && o0.light.kind === 'spot') {
      angle = numField({ label: 'Cone angle in degrees', digits: 1, units: 'angle', unit: '°', step: 5, min: 5, max: 170,
        commit: (v) => runLines(() => (get() ? [cmd.lightEdit('spot', name, { angle: v })] : [])) });
      body.append(prow('Cone', angle.el));
    }
    body.append(h('div', { class: 'hint-text', text: 'Turn or move it like any object. The view shows scene lights when the sun button above the view is on.' }));
    ups.push((o) => {
      if (!o || !o.light) return;
      if (document.activeElement !== kindSel) kindSel.value = o.light.kind;
      showColourFields(picker, hexIn, swatchHex(o.light.hex, '#ffffff'));   // (the swatch follows the state, focus or not)
      power.set(o.light.power);
      size.set(o.light.size);
      if (angle) angle.set(o.light.spot_angle);
    });
  });
}

function cameraSection(o0, get) {
  const name = o0.name;
  const ups = S.propsUpdaters;
  return section('camera', 'Camera', 'camera', (body) => {
    // (--keep-active: a new lens never changes which camera renders)
    const lens = numField({ label: 'Lens in millimetres', digits: 1, unit: 'mm', step: 5, min: 1, max: 1000,
      commit: (v) => runLines(() => (get() ? lensEditLines(name, v) : [])) });
    body.append(prow('Lens', lens.el));
    const kv = h('dl', { class: 'kv' });
    body.append(kv);
    body.append(h('div', { class: 'hint-text', text: '18 mm is wide, 35 normal, 85 close-up. Move and turn it like any object.' }));
    ups.push((o) => {
      if (!o || !o.camera) return;
      const c = o.camera;
      lens.set(c.lens_mm);
      const rows = [['Field of view', `${fmt(c.fov_deg, 1)}°`], ['Sensor', `${fmt(c.sensor_mm, 1)} mm`],
        ['Clipping', `${fmt(c.clip_start, 3)} – ${fmt(c.clip_end, 1)} m`]];
      if (c.frames) rows.push(['Camera move', `${c.preset || 'animated'}, ${c.frames} frames`]);
      if (S.state.scene.active_camera === o.name) rows.push(['Renders', 'the active camera']);
      kv.replaceChildren(...rows.flatMap(([k, v]) => [h('dt', { text: k }), h('dd', { text: v })]));
    });
  });
}

function meshSection(o0, get) {
  const name = o0.name;
  const ups = S.propsUpdaters;
  const ch = S.state.choices || {};
  return section('mesh', 'Mesh tools', 'tools', (body, aside) => {
    // ---- cut with a plane (a stray floor, a wall) with a live plane in the view
    const c = S.cut;
    if (c.forName !== name) { c.forName = name; c.value = null; c.auto = true; c.show = true; }
    const det = h('details', { class: 'tool' });
    det.open = !!c.open;
    det.append(h('summary', {}, icon('cut'), h('span', { text: 'Cut with a plane' }), icon('chev-down', 'chev')));
    const tb = h('div', { class: 'tool-body' });
    det.append(tb);
    const axisSeg = segmented([['x', 'X', 'x'], ['y', 'Y', 'y'], ['z', 'Z (height)', 'z']], c.axis, (v) => {
      c.axis = v; c.value = null; c.auto = true; c.show = true; syncCut(); refreshCutPreview();
    }, 'Cut across this axis');
    const range = h('input', { type: 'range', min: '0', max: '1', step: 'any', 'aria-label': 'Where the plane cuts' });
    const valIn = numField({ label: 'Plane position in metres', digits: 3, units: 'length', unit: 'm', step: 0.05,
      commit: (v) => { c.value = v; c.auto = false; c.show = true; syncCut(); refreshCutPreview(); } });
    const keepSeg = segmented([['above', 'Keep above'], ['below', 'Keep below'], ['both', 'Keep both']], c.keep, (v) => {
      c.keep = v; c.show = true; refreshCutPreview();
    }, 'Which side to keep');
    const cap = h('input', { type: 'checkbox', checked: c.cap, onchange: () => { c.cap = cap.checked; } });
    const go = h('button', { type: 'button', class: 'btn primary small', text: 'Cut' });
    tb.append(prow('Across', axisSeg.el), h('div', { class: 'slider-row' }, range, valIn.el), keepSeg.el,
      h('label', { class: 'check' }, cap, 'Close the opening (cap)'), go,
      h('div', { class: 'hint-text', text: 'The orange plane in the view shows the cut. "Above" keeps bigger values (higher up, for Z). "Both" splits it in two objects.' }));
    range.addEventListener('input', () => {
      const [lo, hi] = cutRange();
      c.value = lo + (hi - lo) * Number(range.value);
      c.auto = false;                                       // (a place picked: it stays in metres as the object changes)
      c.show = true;
      valIn.set(c.value);
      refreshCutPreview();
    });
    go.addEventListener('click', () => {
      const o = get();
      if (!o || c.value == null) return;
      const v = c.value;
      c.show = false;
      refreshCutPreview();
      runLines(() => (get() ? [cmd.cut(name, c.axis, v, c.keep, c.cap)] : []), { select: c.keep === 'both' ? 'new' : undefined });
    });
    det.addEventListener('toggle', () => { c.open = det.open; c.show = true; refreshCutPreview(); });
    function cutRange() {
      const o = get();
      const i = AXES.indexOf(c.axis);
      if (!o || !o.bounds) return [0, 1];
      const lo = o.bounds[0][i], hi = o.bounds[1][i];
      return hi > lo ? [lo, hi] : [lo - 0.5, lo + 0.5];
    }
    function syncCut() {
      const [lo, hi] = cutRange();
      // the default place (10% up, or the middle) follows the object's bounds (it moved, was resized, an agent
      // changed it) until a place is picked
      if (c.auto || c.value == null || !Number.isFinite(c.value)) {
        c.value = c.axis === 'z' ? lo + (hi - lo) * 0.1 : (lo + hi) / 2;
        c.auto = true;
      }
      range.value = String(clamp((c.value - lo) / (hi - lo || 1), 0, 1));
      valIn.set(c.value);
    }
    body.append(det);

    // ---- loose parts and repairs
    const normalsSel = selectEl((ch.normals_modes || ['recalc', 'flip', 'smooth', 'flat']).map((m) => [m, { recalc: 'Recalculate (outward)', flip: 'Flip', smooth: 'Smooth shading', flat: 'Flat shading' }[m] || m]), 'recalc', () => {}, 'Normals');
    const amount = h('input', { type: 'text', value: S.prefs.get('decimate', '50%'), spellcheck: 'false', 'aria-label': 'Decimate: share or triangle count', title: '50% keeps half the triangles; 5000 keeps 5000' });
    const doDecimate = () => {
      const a = amount.value.trim();
      if (!a) { flashBad(amount); return; }
      S.prefs.set('decimate', a);
      runLines(() => (get() ? [cmd.decimate(name, a)] : []));
    };
    amount.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); doDecimate(); } });
    body.append(
      h('div', { class: 'sub' },
        h('div', { class: 'sub-title' }, h('span', { text: 'Parts' })),
        h('button', { type: 'button', class: 'btn small', title: 'Split loose parts into objects of their own (then delete the ones you do not want)', onclick: () => runLines(() => (get() ? [cmd.separate(name)] : []), { select: 'new' }) }, icon('cut'), h('span', { text: 'Separate loose parts' }))),
      h('div', { class: 'sub' },
        h('div', { class: 'sub-title' }, h('span', { text: 'Repair' })),
        h('div', { class: 'btn-grid' },
          h('button', { type: 'button', class: 'btn small', title: 'Remove bad faces, unused points and specks', onclick: () => runLines(() => (get() ? [cmd.clean(name)] : [])) }, h('span', { text: 'Clean' })),
          h('button', { type: 'button', class: 'btn small', title: 'Weld points that sit on top of each other', onclick: () => runLines(() => (get() ? [cmd.merge(name)] : [])) }, h('span', { text: 'Weld' })),
          h('button', { type: 'button', class: 'btn small', title: 'Close holes in the surface', onclick: () => runLines(() => (get() ? [cmd.fillHoles(name)] : [])) }, h('span', { text: 'Fill holes' })),
          h('button', { type: 'button', class: 'btn small', title: 'Smooth the surface without shrinking it', onclick: () => runLines(() => (get() ? [cmd.smooth(name)] : [])) }, h('span', { text: 'Smooth' }))),
        prow('Normals', normalsSel, h('button', { type: 'button', class: 'btn small', text: 'Apply', onclick: () => runLines(() => (get() ? [cmd.normals(name, normalsSel.value)] : [])) }))),
      h('div', { class: 'sub' },
        h('div', { class: 'sub-title' }, h('span', { text: 'Fewer triangles' })),
        prow('Keep', amount, h('button', { type: 'button', class: 'btn small', text: 'Decimate', onclick: doDecimate }))));
    const info = h('div', { class: 'hint-text' });
    body.append(info);
    ups.push((o) => {
      if (!o) return;
      const cnt = o.counts || {};
      aside.textContent = cnt.faces != null ? `${compact(cnt.faces)} tris` : '';
      info.textContent = cnt.faces != null ? `${(cnt.verts || 0).toLocaleString()} points, ${(cnt.faces || 0).toLocaleString()} triangles` +
        `${o.smooth === false ? ', flat shading' : ''}${o.has_colors ? ', vertex colours' : ''}.` : '';
      syncCut();
      if (det.open) refreshCutPreview();
    });
  });
}

function refreshCutPreview() {
  const o = activeObject();
  const c = S.cut;
  if (!o || o.kind !== 'mesh' || !c.open || !c.show || c.value == null || c.forName !== o.name) {
    vcall('setCutPreview', null);
    return;
  }
  vcall('setCutPreview', { name: o.name, axis: c.axis, value: c.value, keep: c.keep });
}

function pointsSection(o0, get) {
  const name = o0.name;
  const ups = S.propsUpdaters;
  const ch = S.state.choices || {};
  const isPoints = o0.kind === 'points';
  return section('points', isPoints ? 'Point tools' : 'Splat tools', 'tools', (body, aside) => {
    if (isPoints) {
      const size = numField({ label: 'Point radius in metres', digits: 4, units: 'length', unit: 'm', step: 0.001, min: 0.00001,
        commit: (v) => runLines(() => (get() ? [cmd.pointsize(name, v)] : [])) });
      size.input.placeholder = '0.005';
      body.append(prow('Point size', size.el));
    }
    const down = h('input', { type: 'text', value: '50%', spellcheck: 'false', 'aria-label': 'Downsample amount', title: '50% keeps half; 20000 keeps that many; 0.02m merges points closer than 2 cm' });
    const doDown = () => { const a = down.value.trim(); if (!a) { flashBad(down); return; } runLines(() => (get() ? [cmd.downsample(name, a)] : [])); };
    down.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); doDown(); } });
    body.append(prow('Fewer', down, h('button', { type: 'button', class: 'btn small', text: 'Downsample', onclick: doDown })));
    const strength = h('input', { type: 'range', min: '0.5', max: '3', step: '0.1', value: '1', 'aria-label': 'Denoise strength' });
    const sLabel = h('span', { class: 'dims', text: '1' });
    strength.addEventListener('input', () => { sLabel.textContent = strength.value; });
    body.append(prow('Strays', strength, sLabel, h('button', { type: 'button', class: 'btn small', text: 'Remove', title: 'Remove stray points (higher removes more)', onclick: () => runLines(() => (get() ? [cmd.denoise(name, Number(strength.value))] : [])) })));
    // crop
    const regions = ch.crop_regions || ['above', 'below', 'far', 'box', 'sphere'];
    const ph = { above: 'z, like 2 or 90%', below: 'z, like 0 or 10%', far: 'metres or 10%', box: 'x0,y0,z0 x1,y1,z1', sphere: 'x,y,z r' };
    const vals = h('input', { type: 'text', spellcheck: 'false', 'aria-label': 'Crop values', placeholder: ph.below });
    const region = selectEl(regions.map((r) => [r, { above: 'Above', below: 'Below', far: 'Far away', box: 'Outside a box', sphere: 'Outside a sphere' }[r] || r]), 'below', (v) => { vals.placeholder = ph[v] || ''; }, 'Crop: what to cut away');
    const invert = h('input', { type: 'checkbox' });
    body.append(h('div', { class: 'sub' },
      h('div', { class: 'sub-title' }, h('span', { text: 'Crop: cut away' })),
      prow('Region', region), prow('Values', vals),
      h('label', { class: 'check' }, invert, 'Keep that part instead'),
      h('button', { type: 'button', class: 'btn small', text: 'Crop', onclick: () => runLines(() => (get() ? [cmd.crop(name, region.value, vals.value, invert.checked)] : [])) })));
    ups.push((o) => {
      if (!o) return;
      const cnt = o.counts || {};
      const n = cnt.points ?? cnt.splats;
      aside.textContent = n != null ? `${compact(n)} ${isPoints ? 'points' : 'splats'}` : '';
    });
  });
}

/** Nothing selected: the world, the lights, the scene. */
function scenePanel() {
  const ups = S.propsUpdaters;
  const st = S.state;
  const out = [h('div', { class: 'p-head' }, icon('world', 'kind-ic'), h('span', { class: 'title', text: 'Scene' }))];
  if (!st.scene) {
    const note = h('div', { class: 'p-note' });
    out.push(note);
    ups.push(() => { note.textContent = (S.state && S.state.doc.problem) || 'The scene cannot be read right now.'; });
    return out;
  }
  out.push(section('world', 'World', 'world', (body) => {
    const picker = h('input', { type: 'color', 'aria-label': 'Background colour' });
    const hexIn = h('input', { type: 'text', spellcheck: 'false', 'aria-label': 'Background colour as hex', style: 'font-family: var(--mono)' });
    const strength = numField({ label: 'World light strength', digits: 2, step: 0.1, min: 0, max: 100, commit: (v) => setWorld(null, v) });
    const setWorld = (hex, s) => {
      const w = S.state.scene.world || {};
      let arg;
      try { arg = hexArg(hex || w.hex || '#3f3f45'); } catch { flashBad(hexIn); return; }
      runLines([cmd.world(arg, s ?? w.strength ?? 1)]);
    };
    colorInputs(picker, hexIn, (hex) => setWorld(hex));
    body.append(prow('Colour', picker, hexIn), prow('Strength', strength.el),
      h('div', { class: 'hint-text', text: 'The background, and the soft light it gives (0 = black, no light).' }));
    ups.push(() => {
      const w = S.state.scene && S.state.scene.world;
      if (!w) return;
      showColourFields(picker, hexIn, swatchHex(w.hex, '#3f3f45'));        // (the swatch follows the state, focus or not)
      strength.set(w.strength);
    });
  }));
  out.push(section('rigs', 'Lights', 'sun', (body, aside) => {
    const rigs = (st.choices && st.choices.light_rigs) || [];
    const words = { studio: '3-point studio', soft: 'soft and even', rim: 'outlines from behind', club: 'coloured club', neon: 'neon colours', sunset: 'warm sunset', dark: 'dark and moody', off: 'remove all lights' };
    body.append(h('div', { class: 'hint-text', text: 'Replace every light with a ready-made set:' }),
      h('div', { class: 'chips' }, rigs.map((r) => h('button', {
        type: 'button', class: 'chip' + (r === 'off' ? ' off' : ''), text: r, title: words[r] || r,
        onclick: () => runLines([cmd.lights(r)]),
      }))),
      h('div', { class: 'btn-row' }, ((st.choices && st.choices.light_kinds) || ['sun', 'point', 'spot', 'area']).map((k) =>
        h('button', { type: 'button', class: 'btn small', title: `Add a ${k} light`, onclick: () => runLines([cmd.light(k)], { select: 'new' }) },
          icon({ sun: 'sun', spot: 'spot', area: 'area' }[k] || 'light'), h('span', { text: k })))));
    ups.push(() => {
      const n = ((S.state.scene && S.state.scene.objects) || []).filter((o) => o.kind === 'light').length;
      aside.textContent = n ? `${n} in the scene` : 'none';
    });
  }));
  out.push(section('info', 'Scene', 'info', (body) => {
    const kv = h('dl', { class: 'kv' });
    const pathEl = h('div', { class: 'path selectable' });
    const reveal1 = h('button', { type: 'button', class: 'btn small', onclick: revealDoc }, icon('reveal'), h('span', { text: S.macKeys ? 'Show in Finder' : 'Show the file' }));
    body.append(kv, pathEl, h('div', { class: 'btn-row' }, reveal1));
    ups.push(() => {
      const sc = S.state.scene;
      const d = S.state.doc;
      if (!sc) return;
      const by = {};
      let tris = 0, pts = 0, spl = 0;
      for (const o of sc.objects) {
        by[o.kind] = (by[o.kind] || 0) + 1;
        tris += (o.counts && o.counts.faces) || 0;
        pts += (o.counts && o.counts.points) || 0;
        spl += (o.counts && o.counts.splats) || 0;
      }
      const rows = [['Objects', String(sc.objects.length)]];
      for (const k of KIND_ORDER) if (by[k]) rows.push([KIND_GROUP[k], String(by[k]), 'kv-sub']);
      if (tris) rows.push(['Triangles', tris.toLocaleString()]);
      if (pts) rows.push(['Points', pts.toLocaleString()]);
      if (spl) rows.push(['Splats', spl.toLocaleString()]);
      const d3 = dims(sc.bounds);
      if (d3) rows.push(['Size', `${d3.map((x) => fmt(x, 2)).join(' × ')} m`]);
      rows.push(['Frames', `${sc.frame_start}–${sc.frame_end} at ${sc.fps} fps`]);
      if (sc.resolution) rows.push(['Render size', `${sc.resolution[0]} × ${sc.resolution[1]}`]);
      if (sc.active_camera) rows.push(['Camera', sc.active_camera]);
      kv.replaceChildren(...rows.flatMap(([k, v, cls]) => [h('dt', { text: k, class: cls }), h('dd', { text: v, title: v, class: cls })]));
      pathEl.textContent = d.source ? `${d.source}\n(the Studio edits a copy: ${d.scene})` : d.scene;
    });
  }));
  return out;
}

// ---- history and the command box

function renderHistory() {
  const list = (S.state && S.state.history) || [];
  const box = $('#history');
  const key = (e) => `${e.id}|${e.time}|${e.undone ? 1 : 0}`;   // (an undo greys an older entry: it is drawn again)
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 30;
  const keys = list.map(key);
  const done = S.histKeys || [];
  let start = 0;
  if (done.length && keys.length >= done.length && done.every((k, i) => k === keys[i])) start = done.length;
  else if (done.length && keys.length && keys.indexOf(done[done.length - 1]) >= 0 &&
    keys.slice(0, keys.indexOf(done[done.length - 1]) + 1).every((k) => done.includes(k))) {
    // older entries dropped off the front: drop their rows, keep the rest
    const last = keys.indexOf(done[done.length - 1]);
    const keep = new Set(keys.slice(0, last + 1));
    for (const el of [...box.querySelectorAll('.h-entry')]) if (!keep.has(el.dataset.key)) el.remove();
    start = last + 1;
  } else {
    box.replaceChildren();
    start = 0;
  }
  if (!list.length) box.replaceChildren(h('div', { class: 'empty-note', text: 'Nothing has changed yet. Changes made here and by agents are listed here, as commands.' }));
  else box.querySelector('.empty-note')?.remove();
  for (const e of list.slice(start)) box.append(historyEntry(e));
  // the panel shows the newest steps: say how many older ones there are, and whether Copy still has your commands
  // from them (state.copy.cut: the server no longer keeps the oldest steps of a long session)
  const older = Number(S.state && S.state.history_older) || 0;
  let olderNote = box.querySelector('.h-older');
  if (older > 0 && list.length) {
    if (!olderNote) { olderNote = h('div', { class: 'h-older' }); box.prepend(olderNote); }
    olderNote.textContent = olderStepsNote(older, copyLines(S.state));
  } else if (olderNote) olderNote.remove();
  S.histKeys = keys;
  $('#hist-count').textContent = list.length ? String(list.length) : '';
  if (atBottom || start === 0) box.scrollTop = box.scrollHeight;
}

/** What a history entry is: 'edit' (lines run here or through the API), 'outside' (an agent), 'undo', 'redo' or
 *  'file' (open, save, export). Older servers send no kind: it is worked out from the entry. */
export function entryKind(e) {
  if (e && typeof e.kind === 'string' && e.kind) return e.kind;
  const lines = (e && e.lines) || [];
  if (e && e.by === 'outside') return 'outside';
  if (lines.includes('(undo)')) return 'undo';
  if (lines.includes('(redo)')) return 'redo';
  return 'edit';
}

/** The lines that make the scene as it is now: from your edits that changed it and are not undone, the lines that
 *  ran and worked (a failed line, and those after it, never ran). */
export function replayLines(history) {
  const out = [];
  for (const e of history || []) {
    if (entryKind(e) !== 'edit' || e.undone || e.changed === false) continue;
    (e.lines || []).forEach((l, i) => {
      const ok = Array.isArray(e.line_ok) ? e.line_ok[i] === true : e.ok !== false;
      if (ok && l !== '(undo)' && l !== '(redo)') out.push(l);
    });
  }
  return out;
}

/** The History panel's line about the older steps it does not show. copy: copyLines(state). Copy still has your
 *  commands from them unless the server dropped some (copy.cut: past the steps it keeps of a long session); then
 *  it says so, as Copy's own message does. */
export function olderStepsNote(older, copy) {
  const n = `${Number(older).toLocaleString()} older step${Number(older) === 1 ? '' : 's'} not shown`;
  if (!copy || !copy.cut) return `${n} (Copy still has your commands from them).`;
  return copy.lines && copy.lines.length
    ? `${n}. The first steps of this session are no longer kept, so Copy has your commands from the rest, not from those.`
    : `${n}. The first steps of this session are no longer kept, so Copy does not have your commands from them.`;
}

/** What History's Copy copies: {lines, cut}. The server's state.copy covers every step of the session it keeps
 *  (cut: older ones were dropped); an older server sends none, then the history the page has. */
export function copyLines(st) {
  const c = st && st.copy;
  if (c && Array.isArray(c.lines)) return { lines: c.lines.filter((l) => typeof l === 'string'), cut: !!c.cut };
  return { lines: replayLines((st && st.history) || []), cut: false };
}

function historyEntry(e) {
  const kind = entryKind(e);
  const by = kind === 'outside' ? 'Agent' : kind === 'undo' ? 'Undo' : kind === 'redo' ? 'Redo'
    : !e.by || e.by === 'studio' ? 'You' : String(e.by);
  const time = e.time ? new Date(e.time * 1000) : null;
  const t = time && !Number.isNaN(time.getTime()) ? time.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : '';
  const msgs = (e.messages || []).filter(Boolean);
  const lineOk = Array.isArray(e.line_ok) ? e.line_ok : null;
  const rows = [];
  (e.lines || []).forEach((l, i) => {
    if (l === '(undo)' || l === '(redo)') return;
    const st = lineOk ? lineOk[i] : true;                    // true: ran; false: failed (or not kept); null: never ran
    const cls = st === false ? ' bad' : st == null ? ' skipped' : '';
    const note = st === false ? ' (it did not work)' : st == null ? ' (it did not run: a line before it failed)' : '';
    rows.push(h('code', { class: 'h-line' + cls, text: l, title: `Put this command in the box below${note}`, role: 'button', tabindex: '0' }));
  });
  const el = h('div', { class: 'h-entry' + (e.ok ? '' : ' err') + (kind === 'outside' ? ' outside' : '') + (e.undone ? ' undone' : '') },
    h('div', { class: 'h-meta' }, h('span', { class: 'h-time', text: t, title: time ? time.toLocaleString() : '' }),
      h('span', { class: 'h-by', text: by }), e.undone ? h('span', { class: 'h-undone', text: 'undone', title: 'This step is undone' }) : null),
    h('div', { class: 'h-body' }, rows, msgs.length ? h('div', { class: 'h-msg', text: msgs.join('\n') }) : null));
  el.dataset.key = `${e.id}|${e.time}|${e.undone ? 1 : 0}`;
  return el;
}

function setupConsole() {
  const box = $('#history');
  const cmdIn = $('#cmd');
  const toCommandBox = (text) => {
    if (S.prefs.get('no-bottom', false)) setPanel('bottom', true);
    cmdIn.value = text;
    cmdIn.focus();
    cmdIn.setSelectionRange(text.length, text.length);
  };
  box.addEventListener('click', (e) => {
    const line = e.target.closest('.h-line');
    if (line) toCommandBox(line.textContent);
  });
  box.addEventListener('keydown', (e) => {
    const line = e.target.closest('.h-line');
    if (line && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); toCommandBox(line.textContent); }
  });
  $('#hist-copy').addEventListener('click', async () => {
    // only what makes the scene as it is: your changes that worked and are not undone (an agent's changes are
    // in the scene file already, not lines). The server's list covers the whole session (the panel shows only the
    // newest steps); without it (an older server), what the panel has.
    const { lines, cut } = copyLines(S.state);
    if (!lines.length) {
      toast(cut ? 'Your earlier commands are no longer in the history (it keeps the newest steps of a session).'
        : 'No commands of yours that changed the scene yet.', { kind: 'info', timeout: 3500 });
      return;
    }
    try {
      await navigator.clipboard.writeText(lines.join('\n') + '\n');
      toast(`Copied ${lines.length} command${lines.length === 1 ? '' : 's'} (yours that changed the scene, not undone): paste them into the terminal or an agent's chat.` +
        (cut ? '\nThe first steps of this session are no longer kept, so its earliest commands are missing.' : ''),
      { kind: cut ? 'info' : 'ok', timeout: cut ? 8000 : 4500 });
    } catch {
      toast('Could not copy (the browser did not allow it).', { kind: 'error' });
    }
  });
  $('#console-toggle').addEventListener('click', () => setPanel('bottom', !!S.prefs.get('no-bottom', false)));

  // the command box: sends the line as typed; ↑/↓ walk earlier lines; Tab completes a command name. The lines are
  // read from the settings when a walk starts and when a line is sent (a late settings answer may have added some)
  const readHist = () => S.prefs.get('cmd-history', []).filter((x) => typeof x === 'string');
  let hist = readHist();
  let pos = hist.length, draft = '';
  let hint = null;
  const hideHint = () => { if (hint) { hint.remove(); hint = null; } };
  $('#cmdbox').addEventListener('submit', (e) => {
    e.preventDefault();
    hideHint();
    const line = cmdIn.value.trim();
    if (!line) return;
    hist = [...readHist().filter((x) => x !== line), line].slice(-200);
    S.prefs.set('cmd-history', hist);
    pos = hist.length;
    draft = '';
    const verb = line.split(/\s+/)[0].toLowerCase();
    runLines([line], { select: 'new', undoable: verb !== 'undo' && verb !== 'redo' })
      .then((r) => { if (r && r.ok && cmdIn.value.trim() === line) cmdIn.value = ''; });
  });
  cmdIn.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowUp') {
      if (pos === hist.length) { hist = readHist(); pos = hist.length; }
      if (!hist.length) return;
      e.preventDefault();
      if (pos === hist.length) draft = cmdIn.value;
      pos = Math.max(0, pos - 1);
      cmdIn.value = hist[pos];
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      pos = Math.min(hist.length, pos + 1);
      cmdIn.value = pos === hist.length ? draft : hist[pos];
    } else if (e.key === 'Tab' && !e.shiftKey && !e.altKey && !e.ctrlKey && !e.metaKey) {
      // Tab completes the first word when there is something to complete; otherwise it moves on, as everywhere
      const v = cmdIn.value;
      const m = /^(\s*)(\S+)$/.exec(v);
      if (!m) { hideHint(); return; }                         // an empty box, or past the first word
      const all = (S.state && S.state.choices && S.state.choices.commands) || [];
      const hits = all.filter((c) => c.startsWith(m[2].toLowerCase()));
      if (!hits.length) { hideHint(); return; }               // nothing starts like that
      let p = hits[0];
      for (const x of hits) while (!x.startsWith(p)) p = p.slice(0, -1);
      const next = hits.length === 1 ? `${m[1]}${hits[0]} ` : m[1] + p;
      if (next === v && hint) { hideHint(); return; }          // the choices are shown already: a second Tab moves on
      e.preventDefault();
      hideHint();
      cmdIn.value = next;
      if (hits.length > 1) {
        hint = h('div', { class: 'cmd-hint', text: hits.join('  ') });
        $('#cmdbox').append(hint);
      }
    } else if (e.key === 'Escape') {
      e.stopPropagation();
      if (hint) hideHint(); else cmdIn.blur();
    } else hideHint();
  });
  cmdIn.addEventListener('blur', () => setTimeout(hideHint, 150));
}

// ---------------------------------------------------------------------------------------------------- the file dialog (browser)

const SAVE_FORMATS = [
  ['.c3d', 'Chimera3D scene (.c3d): everything'], ['.glb', 'glTF binary (.glb): Blender, web, Mixxer'], ['.gltf', 'glTF (.gltf)'],
  ['.obj', 'OBJ mesh (.obj)'], ['.ply', 'PLY (.ply): meshes, points, splats'], ['.stl', 'STL (.stl): 3D printing'],
  ['.spz', 'SPZ splats (.spz)'], ['.splat', 'Splats (.splat)'],
];

const FD = { mode: 'open', where: 'recent', folder: null, files: [], pick: null, req: 0, loading: null, saving: false };

/** The Studio's Open / Save As dialog. start: the place to show first in Open (a place key: 'recent', 'chimera',
 *  'out' ...). In the Mac app, Open also has "Choose a file…" (the system's panel). */
function fileDialog(mode, start = null) {
  const dlg = $('#dlg-files');
  FD.mode = mode;
  FD.pick = null;
  dlg.classList.toggle('saving', mode === 'save');
  $('#files-title').textContent = mode === 'save' ? 'Save As' : 'Open a scene or a model';
  $('#files-ok').textContent = mode === 'save' ? 'Save' : 'Open';
  const native = $('#files-native');
  if (native) native.hidden = !(S.native && mode === 'open');
  $('#files-path-label').textContent = mode === 'save' ? 'Folder' : 'Path';
  $('#files-path').placeholder = mode === 'save' ? '/full/path/to/a/folder' : '/full/path/to/a/file.glb';
  const fmtSel = $('#files-format');
  if (!fmtSel.options.length) for (const [v, t] of SAVE_FORMATS) fmtSel.append(h('option', { value: v, text: t }));
  note('');
  const places = $('#files-places');
  const st = S.state || {};
  const docDir = dirname(docPath());
  const list = [{ key: 'recent', label: 'Recent', icon: 'clock' }];
  if (docDir) list.push({ key: 'doc', label: "This file's folder", icon: 'open', path: docDir });
  for (const p of st.places || []) {
    if (mode === 'save' && p.key === 'chimera') continue;     // (the Studio never writes into Chimera's folder)
    list.push({ key: p.key, label: p.label, path: p.path, icon: { out: 'export', chimera: 'agents', downloads: 'download', home: 'home' }[p.key] || 'open' });
  }
  places.replaceChildren(...list.map((p) => {
    const b = h('button', { type: 'button', title: p.path || p.label }, icon(p.icon), h('span', { text: p.label }));
    b.dataset.key = p.key;
    b.addEventListener('click', () => loadPlace(p));
    return b;
  }));
  if (mode === 'save') {
    const { name, folder } = suggestedSave();
    const ext = extOf(name);
    fmtSel.value = SAVE_FORMATS.some(([v]) => v === ext) ? ext : '.c3d';
    $('#files-name').value = name;
    $('#files-path').value = folder;
    const start = list.find((p) => p.path && folder && p.path === folder) || (docDir ? list[1] : list.find((p) => p.key === 'out')) || list[0];
    loadPlace(start, true);
  } else {
    $('#files-path').value = '';
    const want = start ? list.find((p) => p.key === start) : null;
    loadPlace(want || list[0]);
    if (start === 'chimera' && !want) {
      // (Open from Chimera, but no chats folder: say where it looked and how to point it elsewhere)
      const looked = st.chimera_looked ? ` (there is no ${st.chimera_looked})` : '';
      // (written after loadPlace began: it goes with the Recent list shown now, and goes when another is listed)
      note(`Chimera's chats were not found${looked}. Is Chimera on this computer? If it keeps its data somewhere else ` +
        '(its --data-dir), start the Studio with CHIMERA_DATA set to that folder (the one that holds sessions/).', true);
    }
  }
  openDialog(dlg);
  (mode === 'save' ? $('#files-name') : $('#files-list')).focus();
  if (mode === 'save') $('#files-name').select();

  function note(t, bad = false) { const n = $('#files-note'); n.textContent = t; n.classList.toggle('bad', bad); }
  FD.note = note;
}

function loadPlace(p, keepFields = false) {
  const run = listPlace(p, keepFields);
  FD.loading = run;
  run.finally(() => { if (FD.loading === run) FD.loading = null; });
  return run;
}

async function listPlace(p, keepFields) {
  FD.where = p.key;
  FD.folder = p.path || null;
  // a note is about the listing it came with (Open from Chimera's "not found", Save As's "press Save again"): it
  // goes when another place is listed. (Cleared here, before the first await: a note written right after this
  // listing began, or after it ended, stays with it. FD.note is not set yet on the dialog's first opening.)
  { const n = $('#files-note'); n.textContent = ''; n.classList.remove('bad'); }
  for (const b of $('#files-places').querySelectorAll('button')) b.setAttribute('aria-current', String(b.dataset.key === p.key));
  if (FD.mode === 'save' && p.path && !keepFields) $('#files-path').value = p.path;
  const where = $('#files-where');
  where.textContent = p.path || 'Files opened recently';
  const listEl = $('#files-list');
  listEl.replaceChildren(h('div', { class: 'empty-note' }, h('span', { class: 'spinner' })));
  const req = ++FD.req;
  const q = p.key === 'doc' || p.key === 'custom' ? `where=home&path=${encodeURIComponent(p.path)}` : `where=${encodeURIComponent(p.key)}`;
  const field = $('#files-path').value.trim().replace(/[\\/]+$/, '');
  const r = await api(`/api/files?${q}`);
  if (req !== FD.req) return null;
  if (!r.ok) {
    FD.files = [];
    listEl.replaceChildren(h('div', { class: 'empty-note', text: r.message || 'error: cannot list that folder' }));
    return r;
  }
  FD.files = r.files || [];
  if (r.folder) {
    FD.folder = r.folder;
    where.textContent = r.folder;
    // a typed folder ('~/x', 'a/../b') becomes the folder it is: the file is saved in that one (unless the
    // Folder field was changed meanwhile)
    if (FD.mode === 'save' && (p.key === 'custom' || field === p.path) && $('#files-path').value.trim().replace(/[\\/]+$/, '') === field) {
      $('#files-path').value = r.folder;
    }
  }
  renderFiles();
  return r;
}

function renderFiles() {
  const listEl = $('#files-list');
  if (!FD.files.length) {
    listEl.replaceChildren(h('div', { class: 'empty-note', text: FD.where === 'recent' ? 'Nothing opened yet. Pick a place on the left, or type a path below.'
      : 'No scenes or model files here (.c3d .glb .gltf .obj .ply .stl .spz .splat).' }));
    return;
  }
  const now = Date.now() / 1000;
  const when = (t) => {
    const d = now - t;
    if (d < 60) return 'just now';
    if (d < 3600) return `${Math.floor(d / 60)} min ago`;
    if (d < 86400) return `${Math.floor(d / 3600)} h ago`;
    return new Date(t * 1000).toLocaleDateString([], { year: 'numeric', month: 'short', day: 'numeric' });
  };
  listEl.replaceChildren(...FD.files.map((f, i) => {
    const ext = extOf(f.name);
    const rel = FD.folder && f.folder && f.folder.startsWith(FD.folder) ? f.folder.slice(FD.folder.length).replace(/^[\\/]/, '') : f.folder;
    const el = h('div', { class: 'f-item' + (ext === '.c3d' ? ' c3d' : ''), role: 'option', 'aria-selected': 'false', tabindex: '-1', title: f.path },
      icon(ext === '.c3d' ? 'scene' : 'file'),
      // (the folder is cut at the left: right-to-left text, with left-to-right marks so the slashes stay put)
      h('div', { class: 'nm' }, h('b', { text: f.name }), h('small', { text: `\u200E${rel || (FD.where === 'recent' ? f.folder : '')}\u200E` })),
      h('span', { class: 'sz', text: bytesText(f.size) }), h('span', { class: 'tm', text: when(f.mtime) }));
    el.dataset.i = String(i);
    return el;
  }));
}

function pickFile(i, focus = true) {
  const f = FD.files[i];
  if (!f) return;
  FD.pick = f;
  for (const el of $('#files-list').querySelectorAll('.f-item')) el.setAttribute('aria-selected', String(el.dataset.i === String(i)));
  const el = $('#files-list').querySelector(`.f-item[data-i="${i}"]`);
  if (el && focus) { el.focus({ preventScroll: true }); el.scrollIntoView({ block: 'nearest' }); }
  if (FD.mode === 'save') {
    $('#files-name').value = f.name;
    $('#files-path').value = f.folder;
    const ext = extOf(f.name);
    if (SAVE_FORMATS.some(([v]) => v === ext)) $('#files-format').value = ext;
  } else {
    $('#files-path').value = f.path;
  }
  FD.note('');
}

async function fileDialogOk() {
  if (FD.mode === 'open') {
    const path = $('#files-path').value.trim() || (FD.pick && FD.pick.path) || '';
    if (!path) { FD.note('Pick a file, or type its full path.', true); return; }
    if (!path.startsWith('chimera:') && !OPENABLE.includes(extOf(path))) { FD.note(`The Studio opens ${OPENABLE.join(' ')} files.`, true); return; }
    $('#dlg-files').close();
    openPath(path);
    return;
  }
  if (FD.loading) {                                         // a folder is being listed: wait for it
    FD.note('Listing the folder…');
    await FD.loading;
    FD.note('');
  }
  let name = $('#files-name').value.trim();
  const folder = $('#files-path').value.trim().replace(/[\\/]+$/, '');
  if (!name) { FD.note('Give the file a name.', true); flashBad($('#files-name')); return; }
  if (!folder) { FD.note('Give the folder it goes in (a full path).', true); flashBad($('#files-path')); return; }
  if (/[\\/]/.test(name)) { FD.note('The name cannot have / in it: put the folder in the Folder field.', true); return; }
  // a folder typed but not listed yet: list it first (what is in it shows, and the next Save goes there)
  if (folder !== FD.folder) {
    const r = await loadPlace({ key: 'custom', label: folder, path: folder }, true);
    if (r && r.ok) FD.note(`This is ${FD.folder || folder}: press ${$('#files-ok').textContent} again to save here.`);
    else if (r) FD.note(r.message || `There is no folder ${folder}.`, true);
    return;
  }
  const fmtExt = $('#files-format').value;
  if (!OPENABLE.includes(extOf(name))) name += fmtExt;
  const path = `${folder}/${name}`;
  // (a file already there is asked about once, by saveAsPath: the server looks at the real file, and says what would
  // be lost, such as a skeleton, and its Replace holds only for that file as the question saw it). About the document
  // this Save As was started for: saved only while it is still the open one. The dialog stays while it is asked
  // about: Cancel there goes back to it, to pick another name
  if (FD.saving) return;
  const doc = S.saveAsDoc || docId(S.state && S.state.doc) || null;
  FD.saving = true;
  let r;
  try {
    r = await saveAsPath(path, { replace: false, doc });
  } finally {
    FD.saving = false;
  }
  if (r && !r.ok && r.exists) { FD.note(`${name} was not replaced: pick another name, or save again.`); return; }
  $('#dlg-files').close();
}

function setupFileDialog() {
  const listEl = $('#files-list');
  listEl.addEventListener('click', (e) => {
    const it = e.target.closest('.f-item');
    if (it) pickFile(Number(it.dataset.i));
  });
  listEl.addEventListener('dblclick', (e) => {
    const it = e.target.closest('.f-item');
    if (it) { pickFile(Number(it.dataset.i)); fileDialogOk(); }
  });
  listEl.addEventListener('keydown', (e) => {
    const items = [...listEl.querySelectorAll('.f-item')];
    if (!items.length) return;
    const cur = items.findIndex((x) => x.getAttribute('aria-selected') === 'true');
    if (e.key === 'ArrowDown') { e.preventDefault(); pickFile(Math.min(items.length - 1, cur + 1)); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); pickFile(Math.max(0, cur - 1)); }
    else if (e.key === 'Enter') { e.preventDefault(); fileDialogOk(); }
  });
  $('#files-ok').addEventListener('click', fileDialogOk);
  $('#files-native').addEventListener('click', () => {        // the Mac app: the system's Open panel instead
    $('#dlg-files').close();
    postNative({ type: 'open-panel' });
  });
  for (const id of ['#files-path', '#files-name']) {
    $(id).addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        const v = $('#files-path').value.trim();
        // a typed folder (no file extension) in Open: list it instead of opening it
        if (FD.mode === 'open' && id === '#files-path' && v && !OPENABLE.includes(extOf(v))) {
          loadPlace({ key: 'custom', label: v, path: v.replace(/[\\/]+$/, '') });
          return;
        }
        fileDialogOk();
      }
    });
  }
  $('#files-path').addEventListener('change', () => {
    const v = $('#files-path').value.trim().replace(/[\\/]+$/, '');
    if (FD.mode === 'save' && v && v !== FD.folder) loadPlace({ key: 'custom', label: v, path: v }, true);
  });
  $('#files-format').addEventListener('change', () => {
    const n = $('#files-name');
    const ext = extOf(n.value);
    const want = $('#files-format').value;
    if (n.value && ext !== want) n.value = (OPENABLE.includes(ext) ? n.value.slice(0, -ext.length) : n.value) + want;
  });
}

// ---------------------------------------------------------------------------------------------------- help

function shortcutGroups() {
  const m = (c) => keyLabel(c);
  return [
    ['Anywhere', [
      ['Undo', m('mod+Z')], ['Redo', m('shift+mod+Z')], ['Save', m('mod+S')], ['Save As', m('shift+mod+S')],
      ['Open', m('mod+O')], ["The agents' scene", m('shift+mod+O')], ['Duplicate the selection', m('mod+D')],
      ['Delete the selection', 'Delete  ⌫'], ['Select nothing / close', 'Esc'], ['This sheet', '?'],
    ]],
    ['In the 3D view (click it first)', [
      ['Move, turn, resize following the mouse', 'G  R  S'], ['…only along an axis', 'X  Y  Z'], ['Confirm / cancel', 'Enter  Esc'],
      ['Frame the selection', 'F'], ['Frame everything', 'Home  A'], ['Front, right, top', '1  3  7'],
      ['…from the other side', `${S.macKeys ? '⌃' : 'Ctrl+'}1 3 7`], ['Perspective / orthographic', '5'],
      ['Orbit', 'drag'], ['Pan', 'right-drag, Shift-drag'], ['Zoom', 'scroll, pinch'],
      ['Snap while dragging', S.macKeys ? '⌘' : 'Ctrl'], ['Fine while dragging', 'Shift'],
    ]],
    ['In the object list', [
      ['Add to the selection', 'Shift-click'], ['Rename', 'double-click, Enter, F2'], ['Hide / show', 'Space'], ['Walk the list', '↑  ↓'],
    ]],
    ['In number fields', [
      ['Step up / down', '↑  ↓'], ['…×10 / ×0.1', 'Shift  Alt'], ['Scrub', 'drag the X Y Z label'], ['Sums and units', '2*0.5, 30cm, 45°'],
    ]],
  ];
}

function openHelp(tab = 'basics') {
  const keys = $('#keys-table');
  keys.replaceChildren(...shortcutGroups().flatMap(([title, rows]) => [h('h4', { text: title }),
    ...rows.map(([what, combo]) => h('div', { class: 'k' }, h('span', { text: what }), h('span', { class: 'combo' }, h('kbd', { text: combo }))))]));
  const about = $('#about-list');
  const st = S.state || {};
  const stats = vcall('stats') || {};
  const rows = [
    ['Studio', st.studio ? `version ${st.studio}` : '—'],
    ['Running as', S.native ? 'the Mac app' : S.embed ? 'embedded in another page' : 'a page in the browser'],
    ['Server', location.origin],
    ['Document', docPath() || '—'],
    ['Data folder', st.data_dir || '—'],
    ['3D view', S.viewer ? (stats.gl || 'WebGL 2') : S.viewerProblem || 'not loaded'],
  ];
  about.replaceChildren(...rows.flatMap(([k, v]) => [h('dt', { text: k }), h('dd', { text: String(v) })]));
  for (const k of $('#dlg-help').querySelectorAll('kbd.mod')) k.textContent = S.macKeys ? '⌘' : 'Ctrl';
  showHelpTab(tab);
  openDialog($('#dlg-help'));
}

function showHelpTab(tab) {
  for (const t of ['basics', 'keys', 'about']) {
    $(`#tab-${t}`).setAttribute('aria-selected', String(t === tab));
    $(`#help-${t}`).hidden = t !== tab;
  }
}

// ---------------------------------------------------------------------------------------------------- panels and layout

function setPanel(which, show) {
  S.prefs.set(`no-${which}`, !show);
  S.forceShow[which] = !!show;            // shown on purpose: a narrow window does not hide it again
  layout();
}

/** Panel sizes -> CSS variables. A window too narrow for both side panels hides the list, then the properties. */
function layout() {
  const app = $('#app');
  const root = document.documentElement;
  const sz = S.sizes;
  let l = sz.left, r = sz.right;
  let showL = !S.prefs.get('no-left', false), showR = !S.prefs.get('no-right', false);
  const showB = !S.prefs.get('no-bottom', false);
  const total = () => (showL ? l : 0) + (showR ? r : 0);
  const roomWide = innerWidth - 420;                         // panels narrow down to leave the view 420 px…
  if (total() > roomWide) {
    const k = Math.max(0, roomWide) / total();
    if (showL) l = Math.max(170, Math.round(l * k));
    if (showR) r = Math.max(256, Math.round(r * k));
  }
  const room = innerWidth - 280;                             // …and go away only to leave it 280 px
  if (total() > room && showL && !S.forceShow.left) showL = false;
  if (total() > room && showR && !S.forceShow.right) showR = false;
  app.classList.toggle('no-left', !showL);
  app.classList.toggle('no-right', !showR);
  app.classList.toggle('no-bottom', !showB);
  root.style.setProperty('--lw', showL ? `${l}px` : '0px');
  root.style.setProperty('--ls', showL ? '5px' : '0px');
  root.style.setProperty('--rw', showR ? `${r}px` : '0px');
  root.style.setProperty('--rs', showR ? '5px' : '0px');
  const ch = $('#center').clientHeight || innerHeight;
  root.style.setProperty('--bottom-h', `${Math.round(Math.min(sz.bottom, Math.max(90, ch - 140)))}px`);
  $('#console-toggle').setAttribute('aria-expanded', String(showB));
  vcall('requestRender');
}

function setupSplitters() {
  const sizes = S.sizes;
  const apply = layout;
  const drag = (el, which, cursor) => {
    el.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      try { el.setPointerCapture(e.pointerId); } catch { /* a pointer the browser does not track */ }
      el.classList.add('dragging');
      document.body.classList.add('resizing', cursor);
      const x0 = e.clientX, y0 = e.clientY;
      const start = which === 'bottom' ? $('#console').getBoundingClientRect().height
        : (which === 'left' ? $('#outliner') : $('#props')).getBoundingClientRect().width;
      const move = (ev) => {
        const other = which === 'left' ? $('#props').getBoundingClientRect().width : $('#outliner').getBoundingClientRect().width;
        if (which === 'left') sizes.left = clamp(start + ev.clientX - x0, 170, Math.max(170, Math.min(520, innerWidth - other - 300)));
        else if (which === 'right') sizes.right = clamp(start - (ev.clientX - x0), 256, Math.max(256, Math.min(560, innerWidth - other - 300)));
        else sizes.bottom = clamp(start - (ev.clientY - y0), 90, Math.max(90, $('#center').clientHeight - 140));
        apply();
      };
      const up = () => {
        el.removeEventListener('pointermove', move);
        el.removeEventListener('pointerup', up);
        el.removeEventListener('pointercancel', up);
        el.classList.remove('dragging');
        document.body.classList.remove('resizing', cursor);
        S.prefs.set(`${which}-${which === 'bottom' ? 'h' : 'w'}`, sizes[which]);
        vcall('requestRender');
      };
      el.addEventListener('pointermove', move);
      el.addEventListener('pointerup', up);
      el.addEventListener('pointercancel', up);
    });
    el.addEventListener('dblclick', () => {
      sizes[which] = { left: 248, right: 308, bottom: 172 }[which];
      apply();
      S.prefs.set(`${which}-${which === 'bottom' ? 'h' : 'w'}`, sizes[which]);
    });
  };
  drag($('#split-left'), 'left', 'resizing-col');
  drag($('#split-right'), 'right', 'resizing-col');
  drag($('#split-bottom'), 'bottom', 'resizing-row');
  let pending = 0;
  window.addEventListener('resize', () => {
    if (pending) return;
    pending = requestAnimationFrame(() => { pending = 0; layout(); });
  });
  layout();
}

// ---------------------------------------------------------------------------------------------------- view options and tools

function setTool(t) {
  S.tool = t;
  for (const b of document.querySelectorAll('#tools [data-tool]')) b.setAttribute('aria-checked', String(b.dataset.tool === t));
  vcall('setTool', t);
}

function setViewOption(k, v) {
  S.view[k] = v;
  S.prefs.set('view', { ...S.prefs.get('view', {}), [k]: v });   // (the stored view plus this option, never defaults)
  for (const b of document.querySelectorAll(`[data-opt="${k}"]`)) b.setAttribute('aria-pressed', String(!!v));
  vcall('setOptions', { [k]: v });
}

function toggleOrtho() {
  const r = vcall('toggleOrtho');
  S.ortho = typeof r === 'boolean' ? r : !S.ortho;
  showOrtho();
}

function syncOrtho() {
  const r = vcall('isOrtho');
  if (typeof r === 'boolean' && r !== S.ortho) { S.ortho = r; showOrtho(); }
}

function showOrtho() {
  const b = $('#v-ortho');
  b.textContent = S.ortho ? 'Ortho' : 'Persp';
  b.setAttribute('aria-pressed', String(S.ortho));
}

const VIEWS = [['front', 'Front', '1'], ['back', 'Back', 'Ctrl 1'], ['left', 'Left', 'Ctrl 3'], ['right', 'Right', '3'],
  ['top', 'Top', '7'], ['bottom', 'Bottom', 'Ctrl 7'], ['three-quarter', 'Three-quarter', ''], ['camera', 'Through the camera', '0']];

function viewMenuItems() {
  syncOrtho();
  const v = S.view;
  const opt = (k, label, ic) => ({ label, icon: ic, checked: !!v[k], run: () => setViewOption(k, !v[k]) });
  const app = $('#app');
  return [
    { label: 'Frame everything', icon: 'frame-all', key: 'Home', run: () => vcall('frame', null) },
    { label: 'Frame the selection', icon: 'frame', key: 'F', disabled: !S.selection.length, run: frameSelection },
    '-', { header: 'Look from' },
    ...VIEWS.map(([id, label, key]) => ({ label, icon: 'view', key: key.replace('Ctrl', S.macKeys ? '⌃' : 'Ctrl'), run: () => vcall('setView', id) })),
    { label: S.ortho ? 'Perspective' : 'Orthographic', icon: 'grid', key: '5', run: toggleOrtho },
    '-', { header: 'Show' },
    opt('grid', 'Grid', 'grid'), opt('axes', 'Axes', 'axes'), opt('sceneLights', 'Scene lights', 'sun'),
    opt('wireframe', 'Wireframe', 'wire'), opt('xray', 'X-ray', 'xray'), opt('showLights', 'Light icons', 'light'),
    opt('showCameras', 'Cameras', 'camera'),
    '-', { header: 'Panels' },
    { label: 'Objects', checked: !app.classList.contains('no-left'), run: () => setPanel('left', app.classList.contains('no-left')) },
    { label: 'Properties', checked: !app.classList.contains('no-right'), run: () => setPanel('right', app.classList.contains('no-right')) },
    { label: 'History', checked: !app.classList.contains('no-bottom'), run: () => setPanel('bottom', app.classList.contains('no-bottom')) },
  ];
}

function helpMenuItems() {
  return [
    { label: 'How the Studio works', icon: 'help', run: () => openHelp('basics') },
    { label: 'Keyboard shortcuts', icon: 'terminal', key: '?', run: () => openHelp('keys') },
    { label: 'About Chimera3D Studio', icon: 'info', run: () => openHelp('about') },
  ];
}

// ---------------------------------------------------------------------------------------------------- keyboard

function onKeyDown(e) {
  if (e.defaultPrevented || e.isComposing) return;
  const k = e.key;
  const mod = modKey(e);
  const typing = textFocused();
  const letter = k.length === 1 ? k.toLowerCase() : '';
  if (document.querySelector('dialog[open]')) {             // a dialog has the keyboard (Esc closes it natively)
    if (mod && !typing && 'sod'.includes(letter) && letter) e.preventDefault();   // no browser Save Page / bookmark
    return;
  }
  if (menuState) return;
  // in the Mac app the menu bar has these keys: it calls studioNative.menu(...), so the page leaves them alone
  if (S.native && mod && ['z', 's', 'o', 'd'].includes(letter)) return;
  if (mod && !e.altKey && (k === 'z' || k === 'Z')) {
    if (typing) return;                                     // the field's own undo
    e.preventDefault();
    if (e.shiftKey) redo(); else undo();
    return;
  }
  if (mod && !S.macKeys && (k === 'y' || k === 'Y')) { if (typing) return; e.preventDefault(); redo(); return; }
  if (mod && (k === 's' || k === 'S')) { e.preventDefault(); if (e.shiftKey) saveAs(); else save(); return; }
  if (mod && (k === 'o' || k === 'O')) { e.preventDefault(); if (e.shiftKey) openAgentsScene(); else openFile(); return; }
  if (mod && (k === 'd' || k === 'D')) { if (typing) return; e.preventDefault(); duplicateSelection(); return; }
  if (typing) return;
  if ((k === 'Delete' || k === 'Backspace') && !mod && !e.altKey) {
    if (S.selection.length) { e.preventDefault(); deleteSelection(); }
    return;
  }
  if (k === 'Escape') {
    const a = activeObject();
    if (a && a.kind === 'mesh' && S.cut.open && S.cut.show && S.cut.forName === a.name) { S.cut.show = false; refreshCutPreview(); return; }
    if (S.selection.length) { e.preventDefault(); select([]); }
    return;
  }
  if (k === '?' && !mod) { e.preventDefault(); openHelp('keys'); return; }
}

// ---------------------------------------------------------------------------------------------------- Mac app and embedding

function postNative(msg) {
  if (!S.native) return;
  try { S.native.postMessage(msg); } catch (e) { console.warn('native bridge', e); }
}

function nativeMenu(name, arg) {
  switch (name) {
    case 'open': fileDialog('open'); break;
    case 'open-chimera': openFromChimera(); break;
    case 'open-agents-scene': openAgentsScene(); break;
    case 'save': save(); break;
    case 'save-as-ask': saveAs(); break;                               // (commits what is typed, then the save panel)
    // (the save panel asked about replacing; it answers for the document it was opened for, saveAs: S.saveAsDoc)
    case 'save-as': saveAsPath(arg, { replace: true, doc: S.saveAsDoc || undefined }); break;
    case 'export': exportTo(arg || 'blender'); break;                  // the whole scene, as the menu says
    case 'reveal': revealDoc(); break;
    case 'undo': undo(); break;
    case 'redo': redo(); break;
    case 'duplicate': if (!textFocused()) duplicateSelection(); break;
    case 'frame-all': vcall('frame', null); break;
    case 'frame-selected': frameSelection(); break;
    case 'render': openRender(true); break;
    case 'help': openHelp('basics'); break;
    default: console.warn('unknown menu', name);
  }
}

/** 'saved' for the embedding page, once per save: the reply and the live event both report it, each with the
 *  version the save made (a scene's save has none: then once per path within 3 s). */
function postSaved(path, version) {
  const v = version == null || !Number.isFinite(Number(version)) ? null : Number(version);
  const last = S.lastSaved;
  if (v != null && last && last.version === v) return;
  if (v == null && last && last.path === path && Date.now() - last.at < 3000) return;
  S.lastSaved = { version: v, path, at: Date.now() };
  postEmbed('saved', { path });
}

function embedOrigins() {
  return (S.state && Array.isArray(S.state.embed_origins) ? S.state.embed_origins : []).map((o) => String(o).replace(/\/$/, ''));
}

/** Tell the page that embeds us. Sent only to the origins the server allows (--allow-origin), and our own. */
function postEmbed(type, extra = {}) {
  if (!S.embed || window.parent === window) return;
  const msg = { source: 'chimera3d-studio', type, ...extra };
  for (const o of new Set([...embedOrigins(), location.origin])) {
    try { window.parent.postMessage(msg, o); } catch { /* a bad origin string */ }
  }
}

function onParentMessage(e) {
  if (!S.embed || e.source !== window.parent || !embedOrigins().includes(e.origin)) return;
  const d = e.data;
  if (!d || typeof d !== 'object' || d.source === 'chimera3d-studio') return;
  if (d.type === 'open' && typeof d.path === 'string') openPath(d.path);
  else if (d.type === 'run') {
    const lines = typeof d.lines === 'string' ? [d.lines] : Array.isArray(d.lines) ? d.lines.filter((x) => typeof x === 'string') : [];
    if (lines.length) runLines(lines, { select: 'new' }).then((r) => postEmbed('ran', { ok: !!(r && r.ok), message: r ? r.message : '' }));
  } else if (d.type === 'select') select(d.name == null ? [] : namesFromParent(d.name));
}

/** The objects an embedding page's select names, found as a command line finds them (Scene.get): the object of
 *  that name, else of that name in any case (the last, as Scene.get), else the one object whose name in its file
 *  (name_in_file: what a written glTF calls it, 'asset' for a crate.glb opened as crate) is that, in any case. */
function namesFromParent(names) {
  const list = Array.isArray(names) ? names : [names];
  return list.map((n) => {
    const name = String(n);
    if (S.objects.has(name)) return name;
    const low = name.toLowerCase();
    const own = [...S.objects.keys()].filter((k) => k.toLowerCase() === low).pop();
    if (own !== undefined) return own;
    const hits = [...S.objects.values()].filter((o) => typeof o.name_in_file === 'string'
      && o.name_in_file.toLowerCase() === low);
    return hits.length === 1 ? hits[0].name : name;
  });
}

// ---------------------------------------------------------------------------------------------------- boot

function bootMessage(text, detail = '', retry = false) {
  const b = $('#boot');
  b.classList.remove('gone');
  b.hidden = false;
  $('#boot-text').textContent = text;
  $('#boot-detail').textContent = detail;
  $('#boot-actions').hidden = !retry;
}

function bootDone() {
  const b = $('#boot');
  b.classList.add('gone');
  setTimeout(() => { b.hidden = true; }, 300);
  postNative({ type: 'ready' });
  postEmbed('ready', { version: S.state.doc.version, doc: S.state.doc });
  if (S.readyResolve) S.readyResolve(true);
}

function readToken() {
  const m = /(?:^#|&)token=([^&]+)/.exec(location.hash || '');
  if (m) {
    S.token = decodeURIComponent(m[1]);
    try { sessionStorage.setItem('c3d-token', S.token); } catch { /* storage blocked: the token lives in memory */ }
    try { history.replaceState(null, '', location.pathname + location.search); } catch { /* fine */ }
  } else {
    try { S.token = sessionStorage.getItem('c3d-token') || ''; } catch { S.token = ''; }
  }
}

async function firstLoad() {
  let wait = 800;
  for (let attempt = 0; ; attempt++) {
    try {
      await reloadNow();
      if (S.state) return;
    } catch (e) {
      if (S.tokenBad) return;
      bootMessage('Cannot reach the Studio server', `${e && e.message ? e.message : e}\nTrying again…`, true);
    }
    if (S.tokenBad) return;
    await new Promise((r) => { S.bootRetry = r; setTimeout(r, wait); });
    wait = Math.min(wait * 1.6, 8000);
  }
}

function wire() {
  // top bar
  $('#b-open').addEventListener('click', openFile);
  $('#b-agents').addEventListener('click', openAgentsScene);
  $('#b-save').addEventListener('click', () => save());
  $('#b-saveas').addEventListener('click', saveAs);
  menuButton($('#b-export'), exportMenuItems, 'Export');
  $('#b-undo').addEventListener('click', undo);
  $('#b-redo').addEventListener('click', redo);
  $('#b-render').addEventListener('click', () => openRender(true));
  menuButton($('#b-view'), viewMenuItems, 'View');
  menuButton($('#b-help'), helpMenuItems, 'Help');
  const titles = {
    'b-open': ['Open a scene or a model file', 'mod+O'], 'b-agents': ["Open the agents' scene (what agents work on)", 'shift+mod+O'],
    'b-save': ['Save', 'mod+S'], 'b-saveas': ['Save a copy under another name or type', 'shift+mod+S'],
    'b-export': ['Write files for Blender, Mixxer or the web'], 'b-undo': ['Undo', 'mod+Z'], 'b-redo': ['Redo', 'shift+mod+Z'],
    'b-render': ['Render a preview picture'], 'b-view': ['View options'], 'b-help': ['Help and shortcuts', '?'],
  };
  for (const [id, [t, key]] of Object.entries(titles)) {
    const b = $(`#${id}`);
    b.title = key ? `${t} (${key === '?' ? '?' : keyLabel(key)})` : t;
    // the name is the label on the button ("Save As", "Export": what voice control hears); the sentence stays the
    // tooltip (its description). A narrow window hides the label, so the name is set, not left to the text.
    const vis = b.querySelector('span') && b.querySelector('span').textContent.trim();
    if (!b.getAttribute('aria-label')) b.setAttribute('aria-label', vis || t);
  }
  // outliner
  menuButton($('#b-add'), () => addMenuItems(false), 'Add');
  menuButton($('#e-add'), () => addMenuItems(false), 'Add');
  $('#e-open').addEventListener('click', openFile);
  // view toolbar
  for (const b of document.querySelectorAll('#tools [data-tool]')) b.addEventListener('click', () => setTool(b.dataset.tool));
  $('#v-frame-sel').addEventListener('click', frameSelection);
  $('#v-frame-all').addEventListener('click', () => vcall('frame', null));
  menuButton($('#v-views'), () => VIEWS.map(([id, label, key]) => ({ label, key: key.replace('Ctrl', S.macKeys ? '⌃' : 'Ctrl'), run: () => vcall('setView', id) })), 'Look from');
  $('#v-ortho').addEventListener('click', toggleOrtho);
  for (const b of document.querySelectorAll('.vbar [data-opt]')) {
    b.setAttribute('aria-pressed', String(!!S.view[b.dataset.opt]));
    b.addEventListener('click', () => setViewOption(b.dataset.opt, !S.view[b.dataset.opt]));
  }
  // dialogs
  setupDialogs();
  setupFileDialog();
  $('#text-ok').addEventListener('click', addTextOk);
  $('#text-words').addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); addTextOk(); } });
  for (const id of ['#text-size', '#text-depth']) $(id).addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); addTextOk(); } });
  $('#render-go').addEventListener('click', doRender);
  $('#render-reveal').addEventListener('click', () => reveal(renderFile));
  $('#render-open').addEventListener('click', () => { if (renderFile) postNative({ type: 'open-file', path: renderFile }); });
  for (const t of ['basics', 'keys', 'about']) $(`#tab-${t}`).addEventListener('click', () => showHelpTab(t));
  $('#st-problem').addEventListener('click', () => { const p = $('#st-problem').title; if (p) toast(p, { kind: 'error', timeout: 12000 }); });
  $('#boot-retry').addEventListener('click', () => { if (S.bootRetry) S.bootRetry(); });
  // panels, console, list
  setupTree();
  setupConsole();
  setupSplitters();
  // keyboard and the window
  window.addEventListener('keydown', onKeyDown);
  window.addEventListener('beforeunload', (e) => {
    if (S.native || !isDirty() || S.state.doc.kind !== 'file') return;
    e.preventDefault();
    e.returnValue = '';
  });
  // a cancelled gizmo drag (no onTransform): the numbers go back
  window.addEventListener('pointerup', () => { if (S.liveT) setTimeout(() => { if (S.liveT) clearLive(); }, 80); }, true);
  window.addEventListener('keydown', (e) => { if (e.key === 'Escape' && S.liveT) setTimeout(clearLive, 80); }, true);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible' && !S.es && !S.tokenBad && S.state) { S.backoff = 1000; connectEvents(); }
  });
  window.addEventListener('online', () => { if (!S.es && !S.tokenBad) { S.backoff = 1000; connectEvents(); } });
  window.addEventListener('message', onParentMessage);
  window.addEventListener('pagehide', () => { if (S.prefs && S.prefs.flush) S.prefs.flush(); });
}

/** The link the server printed, pasted into this tab after a refused (or missing) key: start again with it. (Set up
 *  before anything else, so it works even when the page could not start.) */
function listenForKey() {
  window.addEventListener('hashchange', () => {
    const m = /(?:^#|&)token=([^&]+)/.exec(location.hash || '');
    if (!m) return;
    let tok = '';
    try { tok = decodeURIComponent(m[1]); } catch { return; }
    if (S.tokenBad || tok !== S.token) location.reload();     // (the reload keeps the #token=…: readToken takes it)
    else { try { history.replaceState(null, '', location.pathname + location.search); } catch { /* fine */ } }
  });
}

export function boot() {
  const params = new URLSearchParams(location.search);
  S.native = (window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.studio) || null;
  S.isMac = params.get('app') === 'mac' || !!S.native;
  S.embed = params.get('embed') === '1';
  S.macKeys = S.isMac || /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent || '');
  document.body.classList.toggle('embed', S.embed);
  document.body.classList.toggle('mac', S.isMac);

  const ready = new Promise((resolve) => { S.readyResolve = resolve; });
  window.studio = {
    ready,
    state: () => S.state,
    get viewer() { return S.viewer; },
    select: (name) => select(name == null ? [] : name),
    run: (lines) => runLines(typeof lines === 'string' ? [lines] : lines, { select: 'new' }),
    api: (path, body) => api(path, body),
  };
  if (S.isMac) {
    window.studioNative = {
      openPath: (p) => openPath(String(p || '')),
      menu: (name, arg) => nativeMenu(String(name || ''), arg == null ? arg : String(arg)),
      isDirty: () => isDirty(),
      // (one check at a time: a quit started again while one still waits, after Cancel on the app's 'not answering'
      // sheet, gets that check's answer; once it has answered, the next quit starts a new one)
      quitCheck: () => S.quitChecking || (S.quitChecking = checkForQuit().finally(() => { S.quitChecking = null; })),
      /** Save (the page's own Save: it asks when the file changed on disk). true when it is saved (a scene always).
       *  doc: the document the quit question named (quitCheck's doc): only that one is saved, under the name the
       *  page's own Save As gave it since if it did (save follows it); when another one is open by then nothing is
       *  saved, the page says so, and the answer is false. */
      save: async (doc) => {
        let ok = false;
        try { ok = !!(await save(doc ? { doc: String(doc) } : {})); } catch (e) { console.error('save', e); }
        if (S.prefs && S.prefs.send) await Promise.race([S.prefs.send(), new Promise((r) => setTimeout(r, 1000))]);
        return ok;
      },
      /** A question is on screen or waiting for its turn (Save's, say, while the app waits to quit). */
      asking: () => S.askCount > 0,
    };

    /** Before the window closes or the app quits: {dirty, name, kind, doc}, once what is being typed is committed and
     *  every queued change has run, also one made after the quit started (dirty: a model file with changes not
     *  written to it; doc: the document they describe, its docId, for the Save that answers them). */
    async function checkForQuit() {
      let typing = commitEditing();
      const doc = () => S.state && S.state.doc;
      const answer = (extra = {}) => {
        const d = doc();
        return { dirty: !!(d && d.kind === 'file' && d.dirty), name: (d && d.name) || '', kind: (d && d.kind) || '',
          doc: docId(d) || null, ...extra };
      };
      const later = (ms) => new Promise((r) => setTimeout(r, ms));
      const dialogOpen = () => !!(document.querySelector('#dlg-confirm') || {}).open;
      // Pass after pass, until one finds nothing new: the window stays editable while the app waits for this answer
      // (a Save, Export or Render may still be running), so an edit made after Quit, or a value typed meanwhile,
      // queues behind what was there and must be in the answer too. Long waits are the app's to bound: its 'not
      // answering' sheet, which this answer settles when it comes.
      for (;;) {
        // a question still to be built (a colour waiting for its turn) has no dialog yet: whether it asks is known
        // once the changes queued before it have run, so that is waited for (also with a question queued behind it)
        while (S.askWaiting > 0 && !dialogOpen()) await later(50);
        // a question waits on the person ("Replace its own colours?" for a colour just typed): never wait for them
        // here. The app calls the quit off and brings the window forward; they answer, then quit again.
        if (asking()) return answer({ asking: true });
        await typing;
        // (counted, not compared by identity: this wait itself is not a change, so nothing else that waits on the
        // queue can keep it going)
        const n = S.queued;
        await enqueue(async () => {}, { mark: false });
        typing = commitEditing();                             // (a value typed meanwhile queues at once)
        if (S.queued === n && !S.pendingEdits.size) break;    // (nothing more was queued while it waited)
      }
      if (asking()) return answer({ asking: true });
      // the settings changed just before (a panel, a view option): sent now, before the server stops (at most 1 s)
      await Promise.race([Promise.all([reloadNow().catch(() => {}), S.prefs && S.prefs.send ? S.prefs.send() : null]), later(1500)]);
      return answer();
    }
  }

  readToken();
  listenForKey();
  start().catch(startFailed);
}

/** The view options and panel sizes as the settings hold them (known keys, right types only). */
function readViewPrefs() {
  const view = S.prefs.get('view', {});
  for (const k of Object.keys(S.view)) if (typeof view[k] === typeof S.view[k]) S.view[k] = view[k];   // (known keys only)
  const sizes = { left: S.prefs.get('left-w', 248), right: S.prefs.get('right-w', 308), bottom: S.prefs.get('bottom-h', 172) };
  if (S.sizes) Object.assign(S.sizes, sizes);           // (in place: the splitters keep a reference to it)
  else S.sizes = sizes;
}

/** Settings that came late (after the page was put together): show them. (The command box reads its lines from the
 *  settings when it uses them; the panel sections take theirs when they are next built.) */
function applyPrefs() {
  readViewPrefs();
  for (const b of document.querySelectorAll('[data-opt]')) b.setAttribute('aria-pressed', String(!!S.view[b.dataset.opt]));
  vcall('setOptions', { ...S.view });
  layout();                                              // (the sizes, and the panels kept hidden)
  if (S.state) renderTree();                             // (the groups kept folded)
}

async function start() {
  // the settings first: panel sizes and view options are read while the page is put together
  const server = S.token ? await fetchPrefs() : null;
  S.prefs = makePrefs(server);
  readViewPrefs();
  wire();
  if (!S.token) {
    S.tokenBad = true;
    bootMessage('This page needs its key', 'Open the Studio from the Chimera3D Studio app, or paste the link the server ' +
      'printed when it started (it ends in #token=…) into this tab.', false);
    setConn('offline');
    S.readyResolve(false);
    return;
  }
  startViewer();
  // (no state: the key was refused. firstLoad keeps trying while the server cannot be reached)
  firstLoad().then(() => {
    if (!S.state) { if (S.readyResolve) S.readyResolve(false); return; }
    connectEvents();
    // the settings did not come in time at the start (a slow server): ask once more, and keep them there from now on
    if (!S.prefs.onServer) fetchPrefs(5000).then((p) => { if (p && S.prefs.attach(p)) applyPrefs(); });
  });
}

/** The page could not start. When the server's settings may be why (a value another program wrote), offer to start
 *  with the default settings: that clears them on the server and loads the page again. */
function startFailed(e) {
  console.error('Chimera3D Studio', e);
  bootMessage('The Studio page could not start', String((e && e.message) || e), false);
  const acts = $('#boot-actions'), retry = $('#boot-retry');
  if (acts && S.token && !S.tokenBad) {
    if (retry) retry.hidden = true;
    let reset = $('#boot-reset');
    if (!reset) {
      reset = h('button', { type: 'button', class: 'btn', id: 'boot-reset', text: 'Start with default settings' });
      reset.addEventListener('click', async () => {
        reset.disabled = true;
        try { localStorage.removeItem(LOCAL_KEY); localStorage.removeItem(UNSYNCED_KEY); } catch { /* fine */ }
        await api('/api/prefs', { prefs: {} }).catch(() => {});
        location.reload();
      });
      acts.append(reset);
    }
    acts.hidden = false;
  }
  if (S.readyResolve) S.readyResolve(false);
}

if (typeof window !== 'undefined' && typeof document !== 'undefined' && !globalThis.C3D_STUDIO_NO_BOOT) {
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot, { once: true });
  else boot();
}

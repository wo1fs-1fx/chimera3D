# Chimera3D: copied from Mixxer src/mixxer/bpmcams/eduard.py (Mixxer v56, commit d4673bf), GPL-3.0-or-later.
# Chimera3D: verbatim below these header lines (md5 56c037de622af660bcd8ed6bbfe9ab88); no bpy in it. Never edit here:
# Chimera3D: re-copy instead. tests/test_cameras.py checks the md5.
"""Eduard cameras: Eduard_ov's camera moves and cut timing, for Auto Shots (Use: Eduard) and the camera lines.

Ported from the /eduard skill's kit (Eduard Lab, kit 2026-10-20.7: eduard_kit.plan and eduard_kit._pose), whose
numbers were measured on his reels in October 2026 (docs/style_bible.md). Mixxer keeps its own frame rate (24): every
timing here is in beats and seconds.

His cut timing (cut_plan): a shot every 6 to 8 beats (drops 6, 8, 4, 6, 8, 4 beats; verses 8, 6; intros, breaks and
outros 8), a build's shots of 8 ending in cuts 4, 2, 1 and 1 beats long into the drop, the drop's first shot the punch,
never the same move twice in a row, the direction (and the tilt's side) the other way each shot. Every cut on a beat
(Mixxer's rule; his reels put about 4 in 10 drop cuts on a strong kick between beats: not here).

His moves (plan): one continuous move a shot round the subject's box (R half the diagonal of its footprint, H its
height), framed between 1.15 R and 3.6 R on 14 to 28 mm, mostly low and looking up. Every move breathes in depth
(pushing 70 % of the time) and sways its tilt over 2 bars (here turning on a beat); the whips, rushes, skims and
fly-pasts catch the subject (the aim starts off to the side and settles on it, 0.35 s). Energy by section (intro 0.7,
verse 1, build 1 rising to 2.2 at the drop, drop 1.6, break and outro 0.6) times the camera's own Energy.

A plan works as a BPM Camera's (bpmcams.beatloop.Plan): state(f) -> (position, view direction in the subject's frame
(x its front, y its left, z up, the floor centre at 0), roll in degrees, lens in mm), no cuts inside, no hits. Mixxer
keys it as it keys the BPM Cameras, with his camera shake baked in from the song's kicks and drops (shake_angles). No
Blender imports here: the plain tests run it."""
import math
import random

KIT_VERSION = '2026-10-20.7'                  # the Eduard Lab kit these moves and this timing were ported from

# code, the kit's move, name, what it does
MOVES = [
    ('ED1', 'worm_push', 'Worm Push', 'Low and close on 15 mm, looking up, pushing in (in a build: faster and '
                                      'faster toward the drop)'),
    ('ED2', 'drop_punch', 'Drop Punch', 'The drop\'s lunge: rushes in on the downbeat at 4 x a second, gone within '
                                        'a second, then a slow push'),
    ('ED3', 'rush_in', 'Rush In', 'A fast straight dolly at the subject from up to 4 x its size out'),
    ('ED4', 'pull_out', 'Pull Out', 'Dollies back out of a close-up'),
    ('ED5', 'orbit_sway', 'Orbit Sway', 'A slow orbit, its tilt swaying over two bars'),
    ('ED6', 'orbit_whip', 'Orbit Whip', 'Whips round at 150 degrees a second off the cut and settles into a drift'),
    ('ED7', 'ground_skim', 'Ground Skim', 'Just off the floor, a pass across the front on 14 mm'),
    ('ED8', 'underbelly', 'Underbelly', 'On the floor at the subject\'s edge, looking up its side, spinning'),
    ('ED9', 'fly_past', 'Fly Past', 'A straight pass at mid height'),
    ('ED10', 'spiral_in', 'Spiral In', 'Orbits in while its push speeds up'),
    ('ED11', 'rise_reveal', 'Rise Reveal', 'Cranes up from the floor to two thirds of the subject\'s height'),
    ('ED12', 'detail_drift', 'Detail Drift', 'Close on one side on 28 mm, drifting'),
    ('ED13', 'dutch_hold', 'Dutch Hold', 'Held at an 18 degree tilt, breathing in and out'),
    ('ED14', 'pull_away', 'Pull Away', 'Pulls back and rises (an outro)'),
]
BY_CODE = {c: dict(code=c, move=m, name=n, what=w, feel='eduard', at=[], drop=[]) for c, m, n, w in MOVES}
CODE_OF = {m: c for c, m, _n, _w in MOVES}

# ---------------------------------------------------------------------------------------------- his timing (3D)
KINDS = ('intro', 'verse', 'build', 'drop', 'brk', 'outro')
SHOT_BEATS = dict(intro=[8], verse=[8, 6], brk=[8], outro=[8], drop=[6, 8, 4, 6, 8, 4])
BUILD_TAIL = [4, 2, 1, 1]
POOLS = {                                     # (move, weight) by section; a drop's first shot is the punch
    'intro': [('rise_reveal', 2), ('worm_push', 3), ('orbit_sway', 2)],
    'verse': [('orbit_sway', 3), ('worm_push', 2), ('fly_past', 1), ('detail_drift', 1)],
    'build': [('worm_push', 3), ('spiral_in', 3), ('rush_in', 1), ('underbelly', 1)],
    'drop': [('ground_skim', 3), ('orbit_whip', 3), ('rush_in', 3), ('underbelly', 2), ('worm_push', 2),
             ('fly_past', 2), ('pull_out', 1), ('dutch_hold', 1)],
    'brk': [('orbit_sway', 2), ('detail_drift', 2), ('rise_reveal', 1)],
    'outro': [('pull_away', 1)],
}
ENERGY = dict(intro=0.7, verse=1.0, build=1.0, drop=1.6, brk=0.6, outro=0.6)
BUILD_RISE = 1.2                              # a build's energy climbs from 1 to 2.2 at the drop
PUNCH_RATE, PUNCH_TAU = 4.0, 0.35             # the drop lunge: 4 x a second (x drop energy), gone with 0.35 s
CATCH_TAU = 0.35                              # the aim settling on the subject after a cut
SHAKE_IDLE, SHAKE_HIT = 0.0026, 0.0175        # his camera shake (radians): 0.15 degrees, about 1 more on kicks


def is_ed(code):
    return str(code or '') in BY_CODE


def codes():
    return [c for c, _m, _n, _w in MOVES]


def shot(code):
    return BY_CODE.get(str(code or ''))


def kind_of(label, cls):
    """His section kind for a Mixxer section: its label, else its pace (shots.pace_class: 0 calm, 1 medium, 2 fast):
    a fast Main or Chorus plays like a drop (without the punch unless a build came before it), a calm one like a
    break."""
    lab = (label or '').title()
    named = {'Drop': 'drop', 'Build': 'build', 'Intro': 'intro', 'Outro': 'outro', 'Break': 'brk', 'Bridge': 'brk'}
    if lab in named:
        return named[lab]
    return 'drop' if int(cls) >= 2 else ('verse' if int(cls) == 1 else 'brk')


def section_energy(kind, pos_in=0.0):
    """His energy for a shot starting pos_in (0 to 1) of the way into a section of that kind."""
    k = kind if kind in ENERGY else 'verse'
    return ENERGY[k] + (BUILD_RISE * min(1.0, max(0.0, float(pos_in))) if k == 'build' else 0.0)


# ---------------------------------------------------------------------------------------------- the cut plan
def build_beats(n):
    """A build's shot lengths (beats): 8s, then 4, 2, 1, 1 into the drop."""
    n = int(n)
    tail = BUILD_TAIL if n >= 8 else ([2, 1, 1] if n >= 4 else [n])
    head = n - sum(tail)
    return [8] * (head // 8) + ([head % 8] if head % 8 else []) + list(tail)


def fill(pattern, n):
    """Shot lengths (beats) taking the pattern in turn to fill n beats; a last piece under 2 beats joins the one
    before. (The kit's own `_fill` reads the one before, pops the last and then writes one place further back: a
    drop of 33 beats came out 6, 8, 4, 9, 8, 35 beats in all. Here the piece joins the shot before it.)"""
    n = int(n)
    out, i = [], 0
    while sum(out) < n:
        out.append(int(pattern[i % len(pattern)]))
        i += 1
    over = sum(out) - n
    if over:
        out[-1] -= over
        if out[-1] < 2 and len(out) > 1:
            rest = out.pop()
            out[-1] += rest
    return [x for x in out if x > 0]


def cut_plan(sections, seed=7, last=None):
    """His shots for stretches of a song. sections: [dict(kind, k0, k1, punch)] in order, k0 / k1 in the song's
    beats (a stretch can start before a whole beat at the song's start, or end past its last one). -> [dict(k0, k1,
    kind, code, sec, dir)] back to back: every cut on a whole beat; a punch stretch starts with the Drop Punch; never
    the same move twice in a row (last: the move just before the first); dir +1 / -1 in turn."""
    rng = random.Random(seed)
    out = []
    for si, s in enumerate(sections):
        kind = s['kind'] if s['kind'] in KINDS else 'verse'
        k0, k1 = float(s['k0']), float(s['k1'])
        c0, c1 = int(math.ceil(k0 - 1e-6)), int(math.floor(k1 + 1e-6))
        n = c1 - c0
        if n <= 0:
            seq = []
        elif kind == 'build':
            seq = build_beats(n)
        else:
            seq = fill(SHOT_BEATS.get(kind, SHOT_BEATS['verse']), n)
        edges = [k0]
        acc = c0
        for L in seq[:-1]:
            acc += L
            edges.append(float(acc))
        edges.append(k1)
        if len(edges) > 2 and edges[1] - edges[0] < 0.5:          # (a sliver of a pickup joins the first shot)
            del edges[1]
        for j in range(len(edges) - 1):
            if kind == 'drop' and j == 0 and s.get('punch'):
                mv = 'drop_punch'
            else:
                pool = [m for m in POOLS[kind] if m[0] != last] or POOLS['verse']
                r = rng.random() * sum(w for _m, w in pool)
                mv = pool[-1][0]
                for m, w in pool:
                    r -= w
                    if r <= 0:
                        mv = m
                        break
            last = mv
            out.append(dict(k0=edges[j], k1=edges[j + 1], kind=kind, code=CODE_OF[mv], sec=si,
                            dir=1 if len(out) % 2 == 0 else -1))
    return out


# ---------------------------------------------------------------------------------------------- his moves
def _add(a, b, k=1.0):
    return (a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2])


class Plan:
    """An Eduard camera's plan, in the shape of a BPM Camera's: n frames at fps, state(f) for plan frame f (1 = its
    first frame; fractional and past both ends for the blur), no cuts, no hits."""

    def __init__(self, code, n, fps, state, info):
        self.code, self.n, self.fps = code, int(n), float(fps)
        self.state = state
        self.cuts = []
        self.hits = []
        self.info = dict(info)
        self.grid = None


def subject_of(size):
    """(R, H) of Mixxer's subject box (length along its front, width, height): R the farthest the footprint reaches
    from its vertical axis (half its diagonal), H its height."""
    L, W, H = (max(float(v), 0.05) for v in size)
    return 0.5 * math.sqrt(L * L + W * W), H


def plan(code, size, fps, frames, energy=1.0, ctx=None):
    """An Eduard camera on a block of `frames` frames at fps round a subject of `size`. ctx: kind (his section kind),
    pos_in (where the block starts in its section, 0 to 1), span (the section's seconds), bar (seconds a bar),
    seed, dir (+1 / -1; Mixxer turns a camera the other way round with Mirror). energy: the camera's Energy (his
    section energy times this)."""
    c = dict(ctx or {})
    mv = BY_CODE[code]['move']
    R, H = subject_of(size)
    fps = float(fps)
    n = max(1, int(frames))
    T = n / fps
    kind = c.get('kind', 'verse')
    pos_in = min(1.0, max(0.0, float(c.get('pos_in', 0.0))))
    span = max(float(c.get('span', T) or T), 1e-6)
    bar = max(float(c.get('bar', 2.0) or 2.0), 0.2)
    e = max(0.0, float(energy)) * section_energy(kind, pos_in)
    d = 1.0 if float(c.get('dir', 1)) >= 0 else -1.0
    rnd = random.Random(int(c.get('seed', 0)))
    th0 = math.radians(rnd.uniform(-70, 70) + (180 if rnd.random() < 0.25 else 0))
    dutch = d * rnd.uniform(4, 12) * min(1.4, e)
    ph = 0.0 if rnd.uniform(0, 2 * math.pi) < math.pi else math.pi    # (his: any phase; here the sway turns on a beat)
    rd = (0.35 + 0.35 * rnd.random()) * math.sqrt(e) * (1.0 if rnd.random() < 0.7 else -1.1)
    psway = 2.0 * bar
    dmin, dmax = 1.15 * R, 3.6 * R

    def sway(amp, t):
        return 0.9 * amp * math.sin(2 * math.pi * t / psway + ph)

    def ring(theta, dist, h):
        return (dist * math.cos(theta), dist * math.sin(theta), h)

    def side(theta):
        return (-math.sin(theta), math.cos(theta), 0.0)

    def breathe(base, t, k=1.0, lim=1.15):
        Ltot = lim * math.tanh(k * rd * T / lim)
        d0 = max(base, 1.15 * R * math.exp(Ltot)) if rd > 0 else base
        L = lim * math.tanh(k * rd * t / lim)
        return max(1.1 * R, d0 * math.exp(-L))

    def catch(theta, t, amt=0.5):
        return side(theta), amt * R * d * math.exp(-max(t, 0.0) / CATCH_TAU)

    def push(r0, r1, t, punch=False):
        L = r0 * t + 0.5 * (r1 - r0) * t * t / max(T, 1e-6)
        if punch:
            A = PUNCH_RATE * min(1.4, e / 1.6)
            L += A * PUNCH_TAU * (1 - math.exp(-max(t, 0) / PUNCH_TAU)) if t > 0 else A * t
        return L

    def fit_push(r0, r1, punch=False):
        Lp = PUNCH_RATE * min(1.4, e / 1.6) * PUNCH_TAU if punch else 0.0
        Lb = 0.5 * (r0 + r1) * T
        room = math.log(dmax / dmin)
        if Lb + Lp > room and Lb > 0:
            k = max(0.0, room - Lp) / Lb
            r0, r1 = r0 * k, r1 * k
        L = 0.5 * (r0 + r1) * T + Lp
        return r0, r1, max(1.6 * R, dmin * math.exp(L))

    # (the parts of each move that don't change over the shot)
    if mv in ('worm_push', 'drop_punch'):
        if kind == 'build':
            r0, r1 = 0.3 + 0.5 * pos_in, 0.45 + 0.45 * min(1.0, pos_in + T / span)
        else:
            r0 = r1 = 0.38 * e
        pn = mv == 'drop_punch'
        r0, r1, d0w = fit_push(r0, r1, pn)
    elif mv == 'rush_in':
        rr = 0.75 * math.sqrt(e)
        d0r = min(4.0 * R, dmin * math.exp(rr * T))
        rr = math.log(d0r / dmin) / max(T, 1e-6)
    elif mv == 'spiral_in':
        r0s, r1s, d0s = fit_push(0.2 + 0.4 * pos_in, 0.5 + 0.4 * pos_in)

    def pose(t):
        """(camera position, aim point, roll degrees, lens mm) t seconds into the shot (his _pose)."""
        if mv in ('worm_push', 'drop_punch'):
            dist = d0w * math.exp(-push(r0, r1, t, pn))
            theta = th0 + math.radians(4 * d * t)
            pos = ring(theta, max(dist, 1.08 * R), (0.06 + 0.05 * min(1.0, t / max(T, 1e-6))) * H)
            return pos, (0.0, 0.0, 0.62 * H), dutch * 0.6 + sway(14 * math.sqrt(e), t), 15.0
        if mv == 'rush_in':
            dist = d0r * math.exp(-rr * t)
            sd, k = catch(th0, t, 0.5)
            return (ring(th0 + math.radians(3 * d * t), max(dist, 1.08 * R), 0.3 * H), _add((0.0, 0.0, 0.5 * H), sd, k),
                    dutch * 0.8 + sway(12 * math.sqrt(e), t), 16.0)
        if mv == 'pull_out':
            dist = min(4.5 * R, 1.2 * R * math.exp(0.6 * math.sqrt(e) * t))
            return (ring(th0 - math.radians(5 * d * t), dist, 0.25 * H), (0.0, 0.0, 0.5 * H),
                    dutch + sway(14 * math.sqrt(e), t), 16.0)
        if mv == 'orbit_sway':
            theta = th0 + d * math.radians(18 * e) * t
            return (ring(theta, breathe(2.2 * R, t), 0.35 * H), (0.0, 0.0, 0.5 * H),
                    dutch + sway(24 * math.sqrt(e), t), 18.0)
        if mv == 'orbit_whip':
            w0, w1, tau = math.radians(150), math.radians(22 * e), 0.3
            if t > 0:
                theta = th0 + d * (w1 * t + (w0 - w1) * tau * (1 - math.exp(-t / tau)))
            else:
                theta = th0 + d * w0 * t
            sd, k = catch(theta, t, 0.5)
            return (ring(theta, breathe(2.0 * R, t), 0.25 * H), _add((0.0, 0.0, 0.5 * H), sd, k),
                    dutch * 1.2 + sway(24 * math.sqrt(e), t), 16.0)
        if mv == 'ground_skim':
            x = -0.8 * R * d + 1.6 * R * d * (t / max(T, 1e-6))
            pos = _add(ring(th0, breathe(1.55 * R, t, 0.5), max(0.03 * H, 0.03)), side(th0), x)
            sd, k = catch(th0, t, 0.35)
            return pos, _add((0.0, 0.0, 0.45 * H), sd, k), sway(17 * math.sqrt(e), t), 14.0
        if mv == 'underbelly':
            theta = th0 + math.radians(8 * d * t)
            return (ring(theta, 1.05 * R, max(0.03 * H, 0.03)), (0.0, 0.0, 1.0 * H), dutch + d * 30 * e * t, 14.0)
        if mv == 'fly_past':
            x = -1.8 * R * d + 3.6 * R * d * (t / max(T, 1e-6))
            pos = _add(ring(th0, 1.3 * R, 0.5 * H), side(th0), x)
            sd, k = catch(th0, t, 0.35)
            return pos, _add((0.0, 0.0, 0.5 * H), sd, k), dutch * 0.5 + sway(14, t), 16.0
        if mv == 'spiral_in':
            dist = d0s * math.exp(-push(r0s, r1s, t))
            theta = th0 + d * math.radians(30 * e) * t
            h = (0.15 + 0.4 * min(1.0, max(0.0, t / max(T, 1e-6)))) * H
            return ring(theta, max(dist, 1.08 * R), h), (0.0, 0.0, 0.55 * H), dutch + d * 20 * t + sway(17, t), 16.0
        if mv == 'rise_reveal':
            u = min(1.0, max(0.0, t / max(T, 1e-6)))
            u = u * u * (3 - 2 * u)
            theta = th0 + math.radians(6 * d * t)
            return (ring(theta, (2.3 - 0.3 * u) * R, (0.05 + 0.65 * u) * H), (0.0, 0.0, (0.3 + 0.3 * u) * H),
                    dutch * 0.5 + sway(8, t), 18.0)
        if mv == 'detail_drift':
            theta = th0 + math.radians(5 * d * t)
            aim = _add((0.0, 0.0, 0.6 * H), side(th0), 0.25 * R * d)
            return ring(theta, breathe(1.3 * R, t, 0.5), 0.5 * H), aim, dutch * 0.5 + sway(6, t), 28.0
        if mv == 'dutch_hold':
            return ring(th0, breathe(1.7 * R, t), 0.2 * H), (0.0, 0.0, 0.55 * H), d * 18 + sway(5, t), 16.0
        if mv == 'pull_away':
            u = min(1.0, max(0.0, t / max(T, 1e-6)))
            return (ring(th0 + math.radians(8 * d * t), 1.8 * R * math.exp(0.35 * t), (0.3 + 0.6 * u) * H),
                    (0.0, 0.0, 0.5 * H), dutch * 0.4, 18.0)
        return ring(th0, 2.4 * R, 0.3 * H), (0.0, 0.0, 0.5 * H), 0.0, 18.0

    def state(f):
        """(position, view direction, roll degrees, lens mm) at plan frame f, in the BPM Cameras' terms (their roll
        turns the picture the other way round from his)."""
        pos, aim, roll, lens = pose((float(f) - 1.0) / fps)
        return pos, (aim[0] - pos[0], aim[1] - pos[1], aim[2] - pos[2]), -roll, lens

    info = dict(pattern='eduard', move=mv, kind=kind, energy=round(e, 3), seconds=round(T, 3), R=round(R, 3),
                H=round(H, 3), kit=KIT_VERSION)
    return Plan(code, n, fps, state, info)


# ---------------------------------------------------------------------------------------------- his shake
def shake_value(kick, drop, bass, hot):
    """His shake channel: kicks, the drop's first half bar and the bass while it's hot (0 to 1.2)."""
    return max(0.0, min(1.2, 0.55 * kick + 0.9 * drop + 0.2 * bass * (1.0 if hot else 0.0)))


def shake_phases(seed):
    """The shake's phases for a camera (his rig: one Random per shot)."""
    rnd = random.Random(int(seed) + 1)
    return [rnd.uniform(0, 6.28) for _ in range(6)]


def shake_angles(frame, s, ph, amount=1.0):
    """(x, y, z) radians of his camera shake at scene frame `frame` with shake channel value s: 0.15 degrees idle,
    about 1 more on kicks and drops, on the camera's own axes."""
    a0, a1 = SHAKE_IDLE * amount, SHAKE_HIT * amount
    f = float(frame)
    x = (a0 + a1 * s) * (math.sin(f * 0.37 + ph[0]) + 0.6 * math.sin(f * 1.91 + ph[1]))
    y = (a0 + a1 * s) * (math.sin(f * 0.29 + ph[2]) + 0.6 * math.sin(f * 2.23 + ph[3]))
    z = (0.6 * a0 + 0.5 * a1 * s) * math.sin(f * 0.53 + ph[4])
    return x, y, z


def shake_quat(x, y, z):
    """The quaternion (w, x, y, z) of his shake's angles (an XYZ Euler on the camera's own axes): the camera's
    orientation times this."""
    cx, sx = math.cos(x / 2), math.sin(x / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    cz, sz = math.cos(z / 2), math.sin(z / 2)
    return (cx * cy * cz + sx * sy * sz, sx * cy * cz - cx * sy * sz, cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz)


def qmul(a, b):
    return (a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0])


# ---------------------------------------------------------------------------------------------- measuring
def telemetry(samples, fps, aspect=16.0 / 9.0, bin_s=0.5):
    """Image-space rates of a camera, binned like his measurements (0.5 s bins, medians), from samples
    [(shot id, position, quaternion (w, x, y, z) of the camera (it looks down its -Z), lens mm, distance to what's
    on the view axis, subject centre)] a frame apart: push (/s: how fast the picture grows), roll (deg/s about the
    view), drift (how fast the subject's centre crosses the frame, in the frame's short side a second: his 9:16
    reels' frame widths; a 16:9 frame's width is 1.78 of them), and the share of time pushing or pulling. 36 mm
    across the frame's long side (Mixxer's shot camera: Horizontal)."""
    def qconj(a):
        return (a[0], -a[1], -a[2], -a[3])

    def rot(q, v):
        p = qmul(qmul(q, (0.0, v[0], v[1], v[2])), qconj(q))
        return p[1], p[2], p[3]

    def uv(s):
        _i, pos, q, lens, _dist, ctr = s
        rel = (ctr[0] - pos[0], ctr[1] - pos[1], ctr[2] - pos[2])
        c = rot(qconj(q), rel)                    # in the camera's frame (x right, y up, -z ahead)
        if c[2] >= -1e-6:
            return None
        th = 18.0 / lens / max(aspect, 1.0 / aspect)   # (the short side's half-angle tangent)
        return (c[0] / -c[2]) / th / 2, (c[1] / -c[2]) / th / 2
    rows = []
    for a, b in zip(samples, samples[1:]):
        if a[0] != b[0]:
            continue
        push = (math.log(max(a[4], 1e-6)) - math.log(max(b[4], 1e-6))) * fps
        r = qmul(qconj(a[2]), b[2])               # b relative to a, in a's own axes
        ang = 2 * math.atan2(math.sqrt(r[1] ** 2 + r[2] ** 2 + r[3] ** 2), r[0])
        k = ang / max(math.sqrt(r[1] ** 2 + r[2] ** 2 + r[3] ** 2), 1e-12)
        roll = math.degrees(r[3] * k) * fps
        ua, ub = uv(a), uv(b)
        pan = math.hypot(ub[0] - ua[0], ub[1] - ua[1]) * fps if ua and ub else 0.0
        rows.append((len(rows) / fps, max(-4.0, min(4.0, push)), roll, pan))
    if not rows:
        return {}
    bins = {}
    for t, p, r, pn in rows:
        bins.setdefault(int(t / bin_s), []).append((p, r, pn))

    def med(v):
        v = sorted(v)
        m = len(v) // 2
        return v[m] if len(v) % 2 else 0.5 * (v[m - 1] + v[m])

    def pct(v, q):
        v = sorted(v)
        return v[min(len(v) - 1, max(0, int(round(q / 100.0 * (len(v) - 1)))))]
    bz = [med([x[0] for x in v]) for v in bins.values()]
    br = [abs(med([x[1] for x in v])) for v in bins.values()]
    bp = [med([x[2] for x in v]) for v in bins.values()]
    return dict(push_median=round(med(bz), 3), push_p90=round(pct(bz, 90), 3),
                moving_frac=round(sum(1 for x in bz if abs(x) > 0.15) / float(len(bz)), 2),
                roll_median=round(med(br), 2), roll_p90=round(pct(br, 90), 2),
                drift_median=round(med(bp), 3), drift_p90=round(pct(bp, 90), 3), bins=len(bz))


HIS = dict(push_median=(0.09, 0.43), push_p90=(0.54, 1.16), moving_frac=(0.59, 0.91), roll_median=(10, 20),
           roll_p90=(30, 50), drift_median=(0.05, 0.12), drift_p90=(0.21, 0.52), punch_peak=(1.3, 2.4),
           cuts_per_s=(0.28, 0.5), shot_s=(2.4, 3.5))

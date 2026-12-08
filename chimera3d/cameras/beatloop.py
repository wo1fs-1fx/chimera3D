# Chimera3D: copied from Mixxer src/mixxer/bpmcams/beatloop.py (Mixxer v56, commit d4673bf), GPL-3.0-or-later.
# Chimera3D: verbatim below these header lines (md5 9d7e3fe1063eb200b2e466db4e1c9b16); no bpy in it. Never edit here:
# Chimera3D: re-copy instead. tests/test_cameras.py checks the md5 and rebuilds Mixxer's 210 golden plans to 1e-5.
"""
beatloop.py - camera loops built from a song's beats (the music catalogue). Pure Python, no Blender, one file: the same
code runs in Blender, in Mixxer and in plain checks. beatloop_blender.py keys a plan onto any Blender camera.

A fixed shot is keyframed for one tempo. A beat loop is built from the beats themselves: give it a tempo, or the beat
times of a track (a tempo map, so tempo changes work), and it lays its snaps, whips, cuts and light hits on those beats.
What changes with the tempo:

  step    how many beats between snaps or cuts (1, 2 or 4), picked bar by bar so the hits stay near the shot's own pace
          (about one every half second at full energy). Slow songs snap or cut on every beat, fast ones on every second
          beat. It only changes on a bar line, and only once the tempo has clearly moved, so it never flips back and forth.
  size    snaps get bigger when there is more time between them (30 deg a quarter second apart, 40 at half a second, 70
          at a second: the snaps you kept at 240, 120 and 60 bpm) and a touch softer.
  travel  whole laps per loop, picked so the average speed stays near the shot's own (about 100 deg/s); inside a loop
          the camera speeds up and slows down with the tempo.
  cuts    every cut lands on the frame nearest its beat, and the whips keep the C shots' speed at any tempo.
  energy  0..1.5 (1 by default): 0.5 is half as busy, 0 a quarter; Mixxer's feel / intensity can drive it.

Every shot loops: orbits close on whole laps, the calm moves go there and back, the crazy ones repeat their cycle, and cut
shots start and end on the standard whip like every C shot, so the end of a loop cuts back into its start.

Round 18: every change in motion lands on a beat. Beat shots hit on every beat up to 200 bpm (every second beat only
above that), as the click goes; quick cut shots whip tight round each cut and settle between, cutting every second beat
with a snap on the beat between once the beats are quicker than CUT_GAP; and the continuous shots (MB9, MB15 to MB20)
move in lunges that leave on their beat at full speed and ease to a stop before the next one - freeze, then move on the
beat - so nothing creeps ahead of a beat. Long cycles (a slingshot, a roll, a dive) still pick how many bars they last
from the tempo, but every beat inside them carries its own move.

Round 19 added the fisheye series (MF: a panoramic fisheye camera, Cycles only). Round 20, the last review round: the
big moves on the 4s (beat 4 of every bar, counting the downbeat as 1) - C15-10's up-down on quick songs is a hop on
every beat 4, MB7 holds before its cut on beat 4 and the new view whips off on the beat, MF6 jumps up and drops down
on the 4s, most of the new fisheye shots (MF8-MF14) save their big move for beat 4 - and MB8 cuts on every beat up to
200 bpm (MB8h: every second beat on fast songs, nothing between). Version 1.3 is the catalogue as approved.

Lights are not part of this: they belong to a separate beat-lights tool, which can sync to plan.hits.

    import beatloop as BL
    grid = BL.Grid.steady(128, bars=4)                        # or BL.Grid.from_beats(times, downbeats)
    plan = BL.build('MB1', grid, BL.Subject((4.4, 1.7, 2.8)))   # any catalogue code
    pos, look, roll, lens = plan.state(1)                     # frame 1 = the grid's first beat
    plan.cuts, plan.hits                                      # cut frames; snaps, whips, cuts and rolls to sync to
"""
import bisect
import copy
import math

FPS = 24.0
VERSION = '1.3'

# ---------------------------------------------------------------------------------------------- the C shots' whip
# O2b-4's Inverse S (cutcore.py), in seconds so it is the same at any frame rate
_E_X, _M_X, _N0, _SWEEP0 = 7.0, 0.35, 89, 180.0
_TAU = (1 - _M_X) / (2 * (_E_X - _M_X))
TAUF24 = _TAU * _N0                        # 4.35 frames at 24 fps
AW = _SWEEP0 * (_E_X - _M_X) * _TAU         # 58.5 deg in each whip beyond the drift
WM24 = _SWEEP0 * _M_X / _N0                # 0.708 deg/frame
WE24 = WM24 + AW / TAUF24                  # 14.16 deg/frame on the cut frames
TAU = TAUF24 / 24.0                        # 0.181 s
WM = WM24 * 24.0                           # 17.0 deg/s drift between the whips
WE = WE24 * 24.0                           # 339.8 deg/s on the cut frames
TH0, TH1 = -90.0, 90.0                     # a C shot starts at -90 deg and ends at +90 deg (plus whole turns)

# ---------------------------------------------------------------------------------------------- looks (cuts_spec_r13/14)
# on top of the standard framing: d x the standard distance, h (m), lens (mm), t (aim point, m), roll (deg)
STD = {}
SIDE_HI = dict(h=1.8, d=0.9, lens=20.0)
TOP = dict(h=4.6, d=0.55, lens=22.0, t=(0.0, 0.0, 0.25))
FLOOR = dict(h=0.22, d=0.9, lens=18.0, t=(0.0, 0.0, 0.7))
HIGH34 = dict(h=2.8, d=1.0, lens=22.0, t=(0.0, 0.0, 0.4))
LONG = dict(h=1.3, d=1.65, lens=38.0)
DUTCH = dict(h=0.6, d=0.66, lens=16.0, roll=16.0)
DUTCH2 = dict(h=2.2, d=0.8, lens=18.0, roll=-14.0, t=(0.0, 0.0, 0.5))
CLOSE = dict(h=0.9, d=0.62, lens=18.0, t=(0.3, 0.0, 0.6))
WIDE = dict(h=3.0, d=1.05, lens=22.0, t=(0.0, 0.0, 0.6))
HERO = dict(h=0.4, d=0.78, lens=16.0, t=(0.0, 0.0, 0.95))
OVER = dict(h=3.8, d=0.7, lens=20.0, t=(0.0, 0.0, 0.35))
LOW = [FLOOR, HERO, CLOSE, DUTCH]
HIGH = [OVER, TOP, HIGH34, WIDE, SIDE_HI, DUTCH2]
MIX = [HIGH34, FLOOR, DUTCH, CLOSE, OVER, LONG, HERO, DUTCH2, SIDE_HI, TOP, WIDE]
FLAT = [dict(h=1.0), dict(h=1.6, d=0.9, lens=22.0), dict(h=0.7, d=0.75, lens=18.0),
        dict(h=2.2, d=1.0, lens=22.0, t=(0.0, 0.0, 0.4)), dict(h=1.2, d=1.3, lens=30.0),
        dict(h=0.5, d=0.85, lens=18.0, t=(0.0, 0.0, 0.7))]
LOOKS = dict(STD=STD, SIDE_HI=SIDE_HI, TOP=TOP, FLOOR=FLOOR, HIGH34=HIGH34, LONG=LONG, DUTCH=DUTCH, DUTCH2=DUTCH2,
             CLOSE=CLOSE, WIDE=WIDE, HERO=HERO, OVER=OVER)

# ---------------------------------------------------------------------------------------------- tempo rules
STEPS = (1, 2, 4)
# snap size and softness against the time between snaps (s): M240-31 (30 deg, 0.8 f), M120-19 (40, 1.0), M60-12 (70, 1.3)
SNAP_DEG = ((0.25, 30.0), (0.5, 40.0), (1.0, 70.0), (2.0, 90.0))
SNAP_W24 = ((0.25, 0.8), (0.5, 1.0), (1.0, 1.3), (2.0, 1.6))      # logistic width in 24 fps frames
MIN_GAP = 0.3                               # never a hit closer than this (s): bursts on every beat at 240 were dropped
BEAT_PACE = 0.75                            # shots this quick (pace, s) hit on every beat, as the click goes (round 18)
CUT_GAP = 0.42                              # cut on every beat down to this beat length (s, about 143 bpm); quicker
                                            # beats cut every second beat with a snap on the beat between
FILL_SCALE = 0.55                           # size of those in-between snaps against a snap orbit's
K_IN, K_OUT = 4.5, 5.5                      # a whip into a set-up dies away within 1/K_IN of the time to the next
                                            # event, the whip out of it builds within 1/K_OUT of the time since the last


def interp(table, x):
    if x <= table[0][0]:
        return table[0][1]
    for (x0, y0), (x1, y1) in zip(table, table[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return table[-1][1]


def sig(x):
    if x > 40.0:
        return 1.0
    if x < -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def snap_size(gap, scale=1.0):
    return interp(SNAP_DEG, gap) * scale


def snap_width(gap, scale=1.0):
    """Logistic width (s) of a snap with `gap` seconds to the next: about 4 widths long."""
    return interp(SNAP_W24, gap) / 24.0 * scale


def feel(pace, energy=1.0):
    """Seconds between hits for a shot whose own pace is `pace`, at an energy: 1 its own, 0.5 half as busy, 0 a quarter
    as busy, 1.5 twice as busy."""
    e = max(0.0, min(1.5, float(energy)))
    return pace * 4.0 ** (1.0 - e)


def bar_events(nb, s):
    """Beats inside a bar of nb beats where a step of s beats lands (odd bars group as 2 + 3, 2 + 2 + 3 ...)."""
    return [k * s for k in range(nb) if k == 0 or k * s <= nb - s]


# ---------------------------------------------------------------------------------------------- the beat grid
class Grid:
    """Beat times in seconds: t[0] is the downbeat that starts the first bar and t[-1] closes the last beat (so a grid of
    four 4/4 bars has 17 times). Bars are (first beat, beats) pairs."""

    def __init__(self, times, bar_starts=None, beats_per_bar=4, label=''):
        t = [float(x) for x in times]
        if len(t) < 2:
            raise ValueError('a grid needs at least two beat times')
        if any(b <= a for a, b in zip(t, t[1:])):
            raise ValueError('beat times must rise')
        self.t = t
        n = len(t) - 1
        if bar_starts is None:
            bar_starts = range(0, n, beats_per_bar)
        bs = sorted({int(b) for b in bar_starts if 0 <= int(b) < n} | {0})
        self.bar_list = [(b0, (bs[i + 1] if i + 1 < len(bs) else n) - b0) for i, b0 in enumerate(bs)]
        self.label = label
        self.origin = None                     # seconds of plan frame 1 (default: the first beat); see section_frames
        self.nframes = None                    # frames a plan covers (default: up to the last beat)

    # ---- making one
    @classmethod
    def steady(cls, bpm, bars=4, beats_per_bar=4, fps=None):
        """A steady tempo. With fps the tempo is nudged (well under 1 %) so the grid is a whole number of frames long
        and a clip of it loops exactly."""
        nb = int(bars * beats_per_bar)
        spb = 60.0 / float(bpm)
        if fps:
            spb = max(1, round(nb * spb * fps)) / float(fps) / nb
        return cls([k * spb for k in range(nb + 1)], beats_per_bar=beats_per_bar, label=f'{60.0 / spb:.5g} bpm')

    @classmethod
    def tempo_map(cls, parts, beats_per_bar=4, fps=None):
        """parts: [(bars, bpm at the start, bpm at the end)]: steady when the two match, else the tempo glides beat by
        beat. With fps the whole map is nudged to a whole number of frames."""
        times, t = [0.0], 0.0
        for bars, b0, b1 in parts:
            nb = int(bars * beats_per_bar)
            for k in range(nb):
                t += 60.0 / (b0 + (b1 - b0) * (k + 0.5) / nb)
                times.append(t)
        if fps:
            s = max(1, round(times[-1] * fps)) / float(fps) / times[-1]
            times = [x * s for x in times]
        label = ', '.join(f'{b:g} bars at {a:g}' if a == c else f'{b:g} bars {a:g} to {c:g}' for b, a, c in parts) + ' bpm'
        return cls(times, beats_per_bar=beats_per_bar, label=label)

    @classmethod
    def from_beats(cls, times, downbeats=None, beats_per_bar=4):
        """Beat times from a beat tracker (seconds), first one on a downbeat. downbeats: the times (or beat indices) where
        bars start; None counts bars of beats_per_bar from the first beat."""
        times = [float(x) for x in times]
        bars = None
        if downbeats is not None:
            bars = []
            for d in downbeats:
                if isinstance(d, int):
                    bars.append(d)
                else:
                    bars.append(min(range(len(times)), key=lambda i: abs(times[i] - float(d))))
        return cls(times, bar_starts=bars, beats_per_bar=beats_per_bar)

    # ---- reading it
    @property
    def t0(self):
        return self.t[0]

    @property
    def clock0(self):
        """The time of plan frame 1: the first beat, or the scene frame nearest it (section_frames)."""
        return self.t[0] if self.origin is None else self.origin

    @property
    def duration(self):
        return self.t[-1] - self.t[0]

    @property
    def nbeats(self):
        return len(self.t) - 1

    def bars(self):
        return list(self.bar_list)

    def bar_dur(self, i):
        b0, nb = self.bar_list[i]
        return self.t[b0 + nb] - self.t[b0]

    def bar_beat(self, i):
        return self.bar_dur(i) / self.bar_list[i][1]

    def time(self, b):
        """Seconds at fractional beat b (straight between beats; past the ends at the end beat's length)."""
        t, n = self.t, len(self.t) - 1
        if b <= 0:
            return t[0] + b * (t[1] - t[0])
        if b >= n:
            return t[n] + (b - n) * (t[n] - t[n - 1])
        i = int(b)
        return t[i] + (b - i) * (t[i + 1] - t[i])

    def beat(self, x):
        """Fractional beat at x seconds."""
        t, n = self.t, len(self.t) - 1
        if x <= t[0]:
            return (x - t[0]) / (t[1] - t[0])
        if x >= t[n]:
            return n + (x - t[n]) / (t[n] - t[n - 1])
        i = bisect.bisect_right(t, x) - 1
        return i + (x - t[i]) / (t[i + 1] - t[i])

    def bar_at(self, b):
        """(bar index, beats into that bar) at fractional beat b."""
        starts = [s for s, _ in self.bar_list]
        i = max(0, min(len(starts) - 1, bisect.bisect_right(starts, b) - 1))
        return i, b - starts[i]

    def bar_pos(self, b):
        """Fractional bar number at fractional beat b (bar 0 starts at beat 0)."""
        i, u = self.bar_at(b)
        return i + u / float(self.bar_list[i][1])

    def bpm_at(self, b):
        n = len(self.t) - 1
        i = max(0, min(n - 1, int(b)))
        return 60.0 / (self.t[i + 1] - self.t[i])

    def median_beat(self):
        d = sorted(self.t[i + 1] - self.t[i] for i in range(len(self.t) - 1))
        return d[len(d) // 2]

    def steady_bpm(self):
        """The tempo if every beat is the same length (to a part in a thousand), else None."""
        d = [self.t[i + 1] - self.t[i] for i in range(len(self.t) - 1)]
        return 60.0 / (sum(d) / len(d)) if max(d) - min(d) < 1e-3 * max(d) else None

    def loops(self, loop_bars):
        """Bars grouped into loops of loop_bars (the last may be shorter): [(first bar, bars)]."""
        nb = len(self.bar_list)
        return [(i, min(loop_bars, nb - i)) for i in range(0, nb, loop_bars)]


def pick_steps(grid, pace, options=STEPS, margin=0.1, min_gap=MIN_GAP, beat_pace=BEAT_PACE, hold_gap=None):
    """Beats between hits for each bar. A beat shot (its pace beat_pace s or quicker) hits on every beat, the way the
    click goes, and on every second beat only when the beats come quicker than min_gap (above 200 bpm); near that line
    it keeps what the bar before had, so it never flips back and forth. hold_gap: a step the bar before already had is
    kept while it is at least this long, so a shot that is hitting every beat keeps doing so as a song speeds up
    (round 19: MB8 dropping to a cut every second beat after a jump to 180 read as falling behind). A slower shot takes
    the option whose time apart is nearest its `pace` (in octaves), kept from the bar before unless another is clearly
    nearer (by `margin` octaves), and never closer than min_gap seconds."""
    out, cur = [], None
    for i, (b0, nb) in enumerate(grid.bars()):
        B = grid.bar_beat(i)
        opts = sorted(options)
        if pace <= beat_pace:
            pick = None
            for s in opts:
                if hold_gap is not None and s == cur:
                    lim = min(hold_gap, min_gap * 0.95)
                else:
                    lim = min_gap * (0.95 if s == cur else (1.05 if cur is not None and s < cur else 1.0))
                if s * B >= lim:
                    pick = s
                    break
            if pick is None:
                pick = opts[-1]
        else:
            def cost(s):
                return abs(math.log2(s * B / pace))
            best = min(opts, key=lambda s: (cost(s), -s))
            pick = cur if (cur in opts and cost(cur) <= cost(best) + margin) else best
            while pick * B < min_gap and any(s > pick for s in opts):
                pick = min(s for s in opts if s > pick)
        out.append(pick)
        cur = pick
    return out


def step_events(grid, steps):
    """[(beat index, bar index, beats to the next event, is downbeat)] for every step across the grid."""
    out = []
    for i, (b0, nb) in enumerate(grid.bars()):
        pos = bar_events(nb, steps[i])
        for j, p in enumerate(pos):
            nxt = pos[j + 1] if j + 1 < len(pos) else nb
            out.append((b0 + p, i, nxt - p, p == 0))
    return out


# ---------------------------------------------------------------------------------------------- the subject
class Subject:
    """What the camera circles: a box (length along +X, width, height) standing on the origin, its front +X.
    d0: the standard distance (24 mm, the box 80 % of the frame from -90 to +90 deg); worked out from the box when not
    given (the lab passes the one fitted to the machine's real outline). scale: multiplies the heights and offsets in the
    looks; 1 for the machines the shots were made on (about 2 m across), else worked out from the box."""

    def __init__(self, size, d0=None, scale=None, machine=None, fill=0.8):
        L, W, H = (max(float(v), 0.05) for v in size)
        self.size = (L, W, H)
        self.machine = machine
        R = 0.5 * math.sqrt(L * L + W * W + H * H)
        self.radius = R
        self.scale = float(scale) if scale else (1.0 if machine else max(0.05, R / 2.4))
        tz = min(1.0 * self.scale, 0.45 * H)
        self.T0 = (0.0, 0.0, tz)
        self.h0 = tz
        if d0 is None:
            corners = [(x, y, z) for x in (-L / 2, L / 2) for y in (-W / 2, W / 2) for z in (0.0, H)]
            d0 = max(fit_distance(corners, 24.0, az, self.h0, self.T0, fill) for az in range(-90, 91, 10))
        self.d0 = float(d0)


def fit_distance(corners, lens, az, height, target, fill=0.8, aspect=16 / 9):
    """Nearest distance at which the points fit in `fill` of a 36 mm-wide frame (cutcore.fit_distance)."""
    half_w = 18.0 / lens
    half_h = half_w / aspect
    a = math.radians(az)

    def ok(d):
        P = (d * math.cos(a), d * math.sin(a), height)
        fx, fy, fz = (target[0] - P[0], target[1] - P[1], target[2] - P[2])
        L = math.sqrt(fx * fx + fy * fy + fz * fz)
        fwd = (fx / L, fy / L, fz / L)
        rx, ry = fwd[1], -fwd[0]
        rl = math.sqrt(rx * rx + ry * ry) or 1.0
        right = (rx / rl, ry / rl, 0.0)
        up = (right[1] * fwd[2], -right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0])
        for c in corners:
            v = (c[0] - P[0], c[1] - P[1], c[2] - P[2])
            z = v[0] * fwd[0] + v[1] * fwd[1] + v[2] * fwd[2]
            if z <= 0.05:
                return False
            if (abs((v[0] * right[0] + v[1] * right[1]) / z) > fill * half_w
                    or abs((v[0] * up[0] + v[1] * up[1] + v[2] * up[2]) / z) > fill * half_h):
                return False
        return True
    lo, hi = 0.3, 400.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


def _look(lk, subj):
    """(distance, height, lens, aim, roll, centre offset) of a look on this subject."""
    s = subj.scale
    d = subj.d0 * lk.get('d', 1.0)
    h = lk['h'] * s if 'h' in lk else subj.h0
    t = lk.get('t')
    tg = (t[0] * s, t[1] * s, t[2] * s) if t is not None else subj.T0
    p = lk.get('p', (0.0, 0.0))
    return d, h, lk.get('lens', 24.0), tg, lk.get('roll', 0.0), (p[0] * s, p[1] * s)


# ---------------------------------------------------------------------------------------------- the result
class Plan:
    """A built beat shot: frames 1..n at fps (frame 1 is the grid's first beat, frame n + 1 is where the loop starts
    again). state(f) -> (position, view direction, roll deg, lens mm) in the subject's frame (x forward, z up, floor
    centre at the origin); f may be fractional and run past both ends (motion blur).
    cuts: frames where a new set-up starts. hits: [(frame, kind)] where the camera hits the beat ('cut', 'snap',
    'whip', 'roll'), to draw on a beat bar or to sync anything else to."""

    def __init__(self, code, grid, fps, n, state, cuts=(), hits=(), info=None):
        self.code, self.grid, self.fps, self.n = code, grid, float(fps), int(n)
        self.state = state
        self.cuts = sorted(int(c) for c in cuts)
        self.hits = sorted([(round(float(f), 3), k) for f, k in hits])
        self.info = dict(info or {})

    def frame_of(self, t):
        return 1.0 + (t - self.grid.clock0) * self.fps

    def beat_frames(self):
        return [self.frame_of(t) for t in self.grid.t]

    def markers(self):
        """Timeline markers ('1.1' = bar 1, beat 1) on every beat."""
        out = []
        for i, (b0, nb) in enumerate(self.grid.bars()):
            for k in range(nb):
                out.append((f'{i + 1}.{k + 1}', int(round(self.frame_of(self.grid.t[b0 + k])))))
        return out

    def samples(self):
        """Frames to key, as key_free_frames does: every frame from 0 to n + 1 (Linear), and before each cut the frame
        f + 0.5 still on the old set-up (Constant, so the cut is clean and the blur on the frame before it is right)."""
        cutset = set(self.cuts)
        out = []
        for f in range(0, self.n + 2):
            out.append((float(f), 'LINEAR'))
            if (f + 1) in cutset and 1 <= f <= self.n:
                out.append((f + 0.5, 'CONSTANT'))
        return out

    def to_dict(self):
        g = self.grid
        return dict(code=self.code, fps=self.fps, frames=self.n, origin=g.clock0, bpm=g.steady_bpm(), grid=g.label,
                    beats=[round(f, 3) for f in self.beat_frames()], bars=[list(b) for b in g.bars()],
                    cuts=self.cuts, hits=[list(h) for h in self.hits], info=self.info)


def _frames(grid, fps):
    if grid.nframes:
        return int(grid.nframes)
    return max(1, int(round((grid.t[-1] - grid.clock0) * fps)))


def _azimuth(pos):
    return math.degrees(math.atan2(pos[1], pos[0]))


# ---------------------------------------------------------------------------------------------- whip set-ups
def setup_az(t, T, th0=0.0, w=WM, tau_in=TAU, tau_out=TAU):
    """Azimuth t seconds into a set-up whose last frame is T seconds after its first: the C shots' whip in and out
    (WE on the first and last frame) on a steady middle speed w (deg/s). tau_in: how quickly the whip in dies away,
    tau_out: how quickly the whip out builds (TAU in the C shots; shorter when the set-up's next or last event is close,
    so the camera settles between and each whip sits tight on its beat; 0: no whip out - the set-up drifts into its cut,
    round 20's MB7). Just past T (the half frame keyed before a cut, the blur frame after the end) the same curve carries
    on, as in the kit."""
    out = tau_out * (math.exp(-(T - t) / tau_out) - math.exp(-T / tau_out)) if tau_out > 0 else 0.0
    return th0 + w * t + (WE - w) * (tau_in * (1 - math.exp(-t / tau_in)) + out)


def setup_sweep(T, w=WM, tau_in=TAU, tau_out=TAU):
    return setup_az(T, T, 0.0, w, tau_in, tau_out)


def wmid_for(T, sweep, tau_in=TAU, tau_out=TAU):
    """Steady middle speed (deg/s) so a set-up T seconds long (first to last frame) sweeps `sweep` deg with the whips."""
    c = tau_in * (1 - math.exp(-T / tau_in)) + (tau_out * (1 - math.exp(-T / tau_out)) if tau_out > 0 else 0.0)
    return (sweep - WE * c) / (T - c)


def whip_taus(g_in, g_out):
    """(tau_in, tau_out) for a set-up whose first event after its cut is g_in s away and whose last event before its
    end is g_out s back: the C shots' TAU when there is room (a second and a quarter or so), shorter when there isn't,
    so the whip into the cut builds late and the whip out of it is over well before the next beat."""
    return min(TAU, g_in / K_IN), min(TAU, g_out / K_OUT)


def plan_az0(sweeps, k=None, jump_range=(20.0, 100.0)):
    """Start azimuths for set-ups that sweep `sweeps` deg each (signed: a ping-pong set-up sweeps backwards), so the
    first starts at -90, the last ends at +90 + 360 k and every cut jumps the same amount forward. k None picks the
    jump nearest the middle of jump_range. Returns (starts, jump, k)."""
    gaps = len(sweeps) - 1
    if gaps == 0:
        return [TH0], 0.0, 0
    tot = sum(sweeps)
    if k is None:
        lo, hi = jump_range
        mid = 0.5 * (lo + hi)
        top = int(math.ceil((abs(tot) + gaps * hi) / 360.0)) + 3
        cands = [(kk, (TH1 - TH0 + 360.0 * kk - tot) / gaps) for kk in range(0, top + 1)]
        cands = [c for c in cands if c[1] > 10.0]
        inside = [c for c in cands if lo <= c[1] <= hi]
        k, J = min(inside or cands, key=lambda c: abs(c[1] - mid))
    else:
        J = (TH1 - TH0 + 360.0 * k - tot) / gaps
    out, a = [], TH0
    for s in sweeps:
        out.append(a)
        a += s + J
    return out, J, k


def plan_az_cyclic(sweeps, k=None, jump_range=(20.0, 100.0), a0=TH0):
    """Start azimuths for set-ups that loop round with a cut after every one of them, the loop's own included: every
    cut jumps the same amount forward and the loop closes on whole turns (sweeps + one jump per set-up = 360 k).
    Returns (starts, jump, k)."""
    n = len(sweeps)
    tot = sum(sweeps)
    if k is None:
        lo, hi = jump_range
        mid = 0.5 * (lo + hi)
        k_lo = int(math.floor((tot + n * lo) / 360.0)) - 2
        k_hi = int(math.ceil((tot + n * hi) / 360.0)) + 2
        cands = [(kk, (360.0 * kk - tot) / n) for kk in range(k_lo, k_hi + 1)]
        cands = [c for c in cands if c[1] > 10.0]
        inside = [c for c in cands if lo <= c[1] <= hi]
        k, J = min(inside or cands, key=lambda c: abs(c[1] - mid))
    else:
        J = (360.0 * k - tot) / n
    out, a = [], a0
    for s in sweeps:
        out.append(a)
        a += s + J
    return out, J, k


def cut_shot(code, grid, subj, setups, fps=FPS, k=None, info=None, cyclic=False, wrap=False, jump_range=(20.0, 100.0)):
    """Whip-cut set-ups on the grid: setups = [dict(b=first beat, look=dict, dir=+1/-1, snaps=[beat], snap=deg list,
    snap_w=s list, kicks=[(beat, deg, settle beats, p, lift)], wmid=deg/s, tau=s)]; each runs to the next one's first
    beat. Every set-up starts on the frame nearest its beat and whips in and out at the C shots' speed: tight on the
    beat when it has snaps or kicks (see whip_taus), or with the time constant `tau` when it gives one. Kicks leave on
    their beat at full speed and ease to a stop `settle` beats later, in the set-up's direction (lift: metres up).
    The azimuths are planned so that
      default: the first set-up starts at -90 deg on frame 1, the last ends at +90 deg, every cut jumps the same amount
               forward (the C shots: any two cut together);
      cyclic:  the loop point is a cut like the others (the last set-up cuts back to the first);
      wrap:    the set-ups need not start on frame 1: the frames before the first cut belong to the last set-up, carried
               on round the loop point (which is then inside a set-up, not a cut)."""
    n = _frames(grid, fps)
    fr = lambda t: 1.0 + (t - grid.clock0) * fps
    starts = [int(round(fr(grid.time(s['b'])))) for s in setups]
    if not wrap:
        starts[0] = 1
    for i in range(1, len(starts)):
        if starts[i] <= starts[i - 1] + 2:
            raise ValueError(f'{code}: set-ups {i - 1} and {i} are under three frames apart')
    if wrap and (starts[0] < 2 or starts[-1] > n):
        raise ValueError(f'{code}: wrapped set-ups must start inside the clip, after frame 1')
    spans = []
    for i, s in enumerate(setups):
        a0 = starts[i]
        if i + 1 < len(setups):
            b0 = starts[i + 1] - 1
        else:
            b0 = (starts[0] - 1 + n) if wrap else n
        nf = b0 - a0 + 1
        T = (nf - 1) / fps
        sn = [((fr(grid.time(b)) - a0) / fps, deg, w) for b, deg, w in zip(s.get('snaps', []), s.get('snap', []), s.get('snap_w', []))]
        kk = []
        for kick in s.get('kicks', []):
            b, deg, sb, pk = kick[:4]
            lift = kick[4] if len(kick) > 4 else 0.0
            if wrap and b >= grid.nbeats:
                # a kick past the grid's end plays at the start (wrap): on the first bar's own beat, so it stays on
                # the beat when the tempo changes inside the grid (a song's section rather than a loop)
                bw = b - grid.nbeats
                ts = (fr(grid.time(bw)) + n - a0) / fps
                D = max(1.0 / fps, grid.time(bw + sb) - grid.time(bw))
            else:
                ts = (fr(grid.time(b)) - a0) / fps
                D = max(1.0 / fps, grid.time(b + sb) - grid.time(b))
            kk.append((ts, deg, D, pk, lift))
        ev = [x[0] for x in sn] + [x[0] for x in kk]
        # whips tight on the beat: the room before the set-up's first event and after its last sets how long they run
        t_in, t_out = whip_taus(min(ev + [T + 1.0 / fps]), (T + 1.0 / fps) - max(ev + [0.0]))
        if 'tau' in s:
            t_in, t_out = (min(s['tau'], t_in), min(s['tau'], t_out)) if ev else (s['tau'], s['tau'])
        if 'tau_out' in s:
            t_out = s['tau_out']                # 0: no whip out of this set-up (it drifts into its cut)
        spans.append(dict(a0=a0, b0=b0, T=T, look=s['look'], dir=s.get('dir', 1), w=s.get('wmid', WM), snaps=sn,
                          kicks=kk, tin=t_in, tout=t_out))
    sweeps = [sp['dir'] * (setup_sweep(sp['T'], sp['w'], sp['tin'], sp['tout']) + sum(x[1] for x in sp['snaps'])
                           + sum(x[1] for x in sp['kicks'])) for sp in spans]
    if cyclic or wrap:
        az0s, J, kk_ = plan_az_cyclic(sweeps, k=k, jump_range=jump_range)
    else:
        az0s, J, kk_ = plan_az0(sweeps, k=k, jump_range=jump_range)
    cuts = [sp['a0'] for sp in (spans if wrap else spans[1:])]
    a_starts = [sp['a0'] for sp in spans]

    def where(f):
        """(set-up index, frame on that set-up's own count)."""
        if wrap and f < a_starts[0]:
            return len(spans) - 1, f + n
        if f < 1:
            return 0, f
        return max(0, bisect.bisect_right(a_starts, math.floor(f)) - 1), f

    def az_of(f):
        i, fv = where(f)
        sp = spans[i]
        tr = (fv - sp['a0']) / fps
        rel = (setup_az(tr, sp['T'], 0.0, sp['w'], sp['tin'], sp['tout'])
               + sum(deg * sig((tr - ts) / w) for ts, deg, w in sp['snaps'])
               + sum(deg * _ease_out((tr - ts) / D, pk) for ts, deg, D, pk, lift in sp['kicks']))
        up = sum(lift * _ease_out((tr - ts) / D, pk) for ts, deg, D, pk, lift in sp['kicks'])
        return az0s[i] + sp['dir'] * rel, up, sp

    def state(f):
        az, up, sp = az_of(f)
        d, h, lens, tg, roll, (px, py) = _look(sp['look'], subj)
        if 'hug' in sp['look']:
            d = _hug(subj, az, sp['look']['hug'])
        a = math.radians(az)
        pos = (px + d * math.cos(a), py + d * math.sin(a), h + up * subj.scale)
        return pos, (tg[0] - pos[0], tg[1] - pos[1], tg[2] - pos[2]), roll, lens
    hits = [(c, 'cut') for c in cuts]
    for sp in spans:
        hits += [(sp['a0'] + ts * fps, 'snap') for ts, _, _ in sp['snaps']]
        hits += [((sp['a0'] + ts * fps - 1.0) % n + 1.0 if wrap else sp['a0'] + ts * fps, 'kick')
                 for ts, _, _, _, _ in sp['kicks']]
    inf = dict(info or {}, setups=len(spans), jump=round(J, 2), turns=kk_,
               lengths=[sp['b0'] - sp['a0'] + 1 for sp in spans], dirs=[sp['dir'] for sp in spans])
    return Plan(code, grid, fps, n, state, cuts, hits, inf)


def _middle_looks(looks, count, offset=0):
    return [dict(looks[(offset + i) % len(looks)]) for i in range(count)]


def cut_events(grid, pace, energy=1.0, cut_gap=CUT_GAP):
    """The cuts and the beat hits of a cut shot: (cut steps, cut events, hit steps, hit beats). A beat-paced cut shot
    cuts on every beat while a beat is cut_gap s or longer (CUT_GAP: up to about 143 bpm), and once it is cutting on
    every beat it keeps on as a song speeds up, down to MIN_GAP (200 bpm); otherwise, quicker, it cuts on every second
    beat and the beats between get a snap (fills), so every beat still lands with something; above 200 bpm the beats are
    too quick for even the snaps. Slower shots (M60-3, M60-2) cut at their own pace with nothing between."""
    p = feel(pace, energy)
    csteps = pick_steps(grid, p, min_gap=cut_gap, hold_gap=MIN_GAP)
    hsteps = pick_steps(grid, p) if p <= BEAT_PACE else list(csteps)
    return csteps, step_events(grid, csteps), hsteps, [e[0] for e in step_events(grid, hsteps)]


def _fills(setups, hit_beats, grid, scale=FILL_SCALE, end=None):
    """Give each set-up a snap (in its own direction) on every beat hit between its cut and the next one."""
    for i, s in enumerate(setups):
        b0 = s['b']
        b1 = setups[i + 1]['b'] if i + 1 < len(setups) else (grid.nbeats if end is None else end)
        inside = [b for b in hit_beats if b0 < b < b1]
        if not inside:
            continue
        marks = [b0] + inside + [b1]
        s['snaps'] = list(inside)
        s['snap'] = [snap_size(grid.time(marks[j + 2]) - grid.time(marks[j + 1]), scale) for j in range(len(inside))]
        s['snap_w'] = [snap_width(grid.time(marks[j + 2]) - grid.time(marks[j + 1])) for j in range(len(inside))]
    return setups


def _scaled_tau(grid, b, gap, ref_gap):
    """Whips the shape a favourite had at its own tempo: the C shots' TAU when a cut step lasts ref_gap s, in
    proportion when it is shorter or longer (round 19: M240-3 and M240-9 keep their wide, never-settling whips)."""
    return TAU * (grid.time(b + gap) - grid.time(b)) / ref_gap


def beat_cuts(code, grid, subj, fps=FPS, energy=1.0, pace=0.5, looks=MIX, wmid=None, long_wmid=None, k=None, fill=True,
              cut_gap=CUT_GAP, whips='tight', ref_gap=None, std=None):
    """A whip cut on every step, always forward round the subject, the standard look first and last and the looks in
    between in turn (M240-3, M60-3, M120-14). wmid: middle speed (deg/s; long set-ups of 1.5 s or more use long_wmid).
    fill: on fast songs, a snap on the beats between the cuts (see cut_events). cut_gap: the shortest beat it cuts on
    every one of. whips 'scaled': the whips keep the shape they had at the shot's own tempo, where a cut step lasted
    ref_gap s (default its pace). std: the first and last look (STD: the C shots' standard framing)."""
    steps, ev, hsteps, hits = cut_events(grid, pace, energy, cut_gap)
    mids = _middle_looks(looks, max(0, len(ev) - 2))
    std = STD if std is None else std
    setups = []
    for i, (b, bar, gap, down) in enumerate(ev):
        lk = std if i in (0, len(ev) - 1) else mids[i - 1]
        s = dict(b=b, look=dict(lk), dir=1)
        dur = grid.time(b + gap) - grid.time(b)
        w = wmid if wmid is not None else (long_wmid if (long_wmid is not None and dur >= 1.5) else None)
        if w is not None:
            s['wmid'] = w
        if whips == 'scaled':
            s['tau'] = _scaled_tau(grid, b, gap, ref_gap or pace)
        setups.append(s)
    if fill:
        _fills(setups, hits, grid)
    return cut_shot(code, grid, subj, setups, fps, k=k,
                    info=dict(pattern='beat_cuts', steps=steps, hit_steps=hsteps, pace=feel(pace, energy)))


def _pp_merge(ev):
    """Ping-pong: the first set-up runs two steps (so the count is odd and the last one whips out the standard way);
    if the count is still even the last two merge as well."""
    ev = list(ev)
    if len(ev) >= 3:
        ev.pop(1)
    if len(ev) % 2 == 0 and len(ev) >= 3:
        ev.pop(-1)
    return ev


def ping_pong(code, grid, subj, fps=FPS, energy=1.0, pace=0.5, looks=MIX, plus=None, minus=None, roll=None, k=None,
              fill=True, cut_gap=CUT_GAP, whips='tight', ref_gap=None, cyclic=False, std=None):
    """A whip cut on every step, every set-up whipping the other way round from the one before (M240-9); plus/minus:
    looks for the set-ups that whip forward / back (the see-saw), roll: tilt each set-up toward its whip (the pendulum).
    fill: a snap on any beat hit that has no cut (on fast songs the beats between the cuts, and the step merged into the
    first set-up), so every beat lands. cyclic (round 19, MB8): no merged step - a cut on every step, the see-saw
    carrying on through the loop point, which is a cut like the others (the first set-up stays the standard look, the
    last is one of the others, so no two neighbours look alike). whips, ref_gap, cut_gap, std: see beat_cuts."""
    steps, ev0, hsteps, hits = cut_events(grid, pace, energy, cut_gap)
    ev = list(ev0) if cyclic else _pp_merge(ev0)
    m = len(ev)
    std = STD if std is None else std
    setups, ip, im = [], 0, 0
    for i, (b, bar, gap, down) in enumerate(ev):
        dr = 1 if i % 2 == 0 else -1
        if i == 0 or (i == m - 1 and not cyclic):
            lk = dict(std)
        elif plus is not None and dr > 0:
            lk, ip = dict(plus[ip % len(plus)]), ip + 1
        elif minus is not None and dr < 0:
            lk, im = dict(minus[im % len(minus)]), im + 1
        else:
            lk = dict(looks[(i - 1) % len(looks)])
        if roll:
            lk['roll'] = roll * dr if not (i == 0 or (i == m - 1 and not cyclic)) else 0.0
        s = dict(b=b, look=lk, dir=dr)
        if whips == 'scaled':
            s['tau'] = _scaled_tau(grid, b, gap, ref_gap or pace)
        setups.append(s)
    if fill:
        _fills(setups, hits, grid)
    return cut_shot(code, grid, subj, setups, fps, k=k, cyclic=cyclic,
                    info=dict(pattern='ping_pong', steps=steps, hit_steps=hsteps, pace=feel(pace, energy)))


def cut_and_snap(code, grid, subj, fps=FPS, energy=1.0, pace=0.5, looks=MIX, snap_scale=0.75, wmid=0.6 * 24, k=None):
    """A whip cut on every second step and a snap round the subject on the step between, so every step lands with
    something: cut, snap, cut, snap (M60-9, M60-8)."""
    steps = pick_steps(grid, feel(pace, energy))
    ev = step_events(grid, steps)
    cuts = ev[0::2]
    mids = _middle_looks(looks, max(0, len(cuts) - 2))
    setups = []
    for i, (b, bar, gap, down) in enumerate(cuts):
        lk = STD if i in (0, len(cuts) - 1) else mids[i - 1]
        s = dict(b=b, look=dict(lk), dir=1, wmid=wmid)
        j = 2 * i + 1
        if j < len(ev) and (i + 1 >= len(cuts) or ev[j][0] < cuts[i + 1][0]):
            sb, sbar, sgap, _ = ev[j]
            g = grid.time(sb + sgap) - grid.time(sb)
            s.update(snaps=[sb], snap=[snap_size(g, snap_scale)], snap_w=[snap_width(g)])
        setups.append(s)
    return cut_shot(code, grid, subj, setups, fps, k=k,
                    info=dict(pattern='cut_and_snap', steps=steps, pace=feel(pace, energy)))


def bar_cut(code, grid, subj, fps=FPS, energy=1.0, looks=MIX, cut_beat=3, kicks=(0.5, 0.75, 1.0), kick_scale=0.6,
            settle=0.85, p=2.2, lift=0.1, wmid=0.6 * 24, k=None, jump_range=(50.0, 130.0), out_whip=True):
    """1, 2, 3, cut (MB7, round 19): a big jump cut on every bar's last beat (cut_beat, counted from 0) to a new look,
    and on the beats before it the camera kicks round and up a little - freeze, then move on the beat - each kick
    bigger than the last (kicks: their sizes against a snap's for the time to the next beat, times kick_scale), so the
    bar builds into the cut. Each set-up runs from one bar's last beat to the next bar's, so the loop point (frame 1,
    the downbeat) is inside a set-up and plays round without a cut.
    out_whip False (round 20): no whip into the cut - the third kick settles, the camera holds, and the cut comes out of
    the hold with the new view whipping off on the beat, so the cut moves on its beat like the kicks (a whip into a
    cut builds before its beat, which read as early at 174)."""
    bars = grid.bars()
    setups = []
    for i, (b0, nb) in enumerate(bars):
        cb = b0 + min(cut_beat, nb - 1)
        nxt0 = b0 + nb
        nnb = bars[(i + 1) % len(bars)][1]
        kk = []
        for j in range(min(cut_beat, nnb - 1)):
            b = nxt0 + j
            gap = grid.time(b + 1) - grid.time(b)
            kk.append((b, snap_size(gap, kick_scale) * kicks[min(j, len(kicks) - 1)], settle, p, lift))
        st = dict(b=cb, look=dict(looks[i % len(looks)]), dir=1, wmid=wmid, kicks=kk)
        if not out_whip:
            st['tau_out'] = 0.0
        setups.append(st)
    return cut_shot(code, grid, subj, setups, fps, k=k, wrap=True, jump_range=jump_range,
                    info=dict(pattern='bar_cut', steps=[1] * len(bars), cut_beat=cut_beat, out_whip=out_whip))


# ---------------------------------------------------------------------------------------------- orbits
def _laps(grid, speed, loop_bars):
    """Whole laps per loop so the average speed is nearest `speed` deg/s at the grid's usual tempo."""
    loop_s = grid.median_beat() * 4.0 * loop_bars
    return max(1, int(round(speed * loop_s / 360.0)))


def _periodic(events, grid, periodic):
    """Snap events (time, deg, width, bar, downbeat) plus copies one grid-length either side, their bar numbers shifted
    to match (their tails reach across the loop point)."""
    if not periodic:
        return list(events)
    T, nb = grid.duration, len(grid.bars())
    out = list(events)
    for e in events:
        for sh, sb in ((-T, -nb), (T, nb)):
            out.append((e[0] + sh, e[1], e[2], e[3] + sb, e[4]))
    return out


class _Drift:
    """Steady drift, a rate per bar, integrated from the grid's start (the first and last rates carry on past the ends)."""

    def __init__(self, grid, rates):
        self.starts = [grid.t[b0] for b0, _ in grid.bars()]
        self.rates = rates
        self.pre = [0.0]
        for i, r in enumerate(rates):
            self.pre.append(self.pre[-1] + r * grid.bar_dur(i))

    def __call__(self, t):
        if t <= self.starts[0]:
            return self.rates[0] * (t - self.starts[0])
        i = bisect.bisect_right(self.starts, t) - 1
        return self.pre[i] + self.rates[i] * (t - self.starts[i])


def snap_orbit(code, grid, subj, fps=FPS, energy=1.0, pace=0.5, speed=100.0, loop_bars=4, h=1.0, lens=24.0, d=1.0,
               snap_scale=1.0, width_scale=1.0, drift=(4.0, 45.0), height=None, periodic=True, az0=TH0, hug=None,
               accent=1.0):
    """An orbit that snaps round on every step and drifts between (M120-19, M240-31, M60-12): snaps sized by the time
    between them, whole laps per loop. Each bar turns the same amount (laps x 360 / loop bars), so the loop closes
    whatever the tempo does; the drift takes up the rest, held between drift[0] and drift[1] deg/s (the snaps grow or
    shrink when it would leave that range).
    height: None (steady h), ('rise', low, high): rises over half the loop and comes back down, or ('steps', low, high):
    every downbeat's snap also cranes the camera up (even bars) or down (odd bars); ('steps4', low, high) (round 20):
    the crane goes on beat 4's snap instead - up on one bar's beat 4, down on the next's - and accent makes beat 4's
    snap round that much bigger. hug (the fisheye series): the camera keeps this gap (x the standard distance) to the
    subject's outline, or (gap low, gap high) with the height steps."""
    bars = grid.bars()
    steps = pick_steps(grid, feel(pace, energy))
    k = _laps(grid, speed, loop_bars)
    per_beat = 360.0 * k / (4.0 * loop_bars)
    events, rates, cranes = [], [], []
    for i, (b0, nb) in enumerate(bars):
        D, B, s = grid.bar_dur(i), grid.bar_beat(i), steps[i]
        pos = bar_events(nb, s)
        R = per_beat * nb
        lo, hi = drift
        sizes = []
        p4 = max([q for q in pos if q <= 3] or [0])
        for j, p in enumerate(pos):
            gap = ((pos[j + 1] if j + 1 < len(pos) else nb) - p) * B
            acc = accent if (p == p4 and height is not None and height[0] == 'steps4') else 1.0
            sizes.append((snap_size(gap, snap_scale) * acc, snap_width(gap, width_scale)))
        tot = sum(x[0] for x in sizes)
        dr = (R - tot) / D
        if dr < lo or dr > hi:
            dr = min(hi, max(lo, dr))
            f = (R - dr * D) / tot
            sizes = [(x[0] * f, x[1]) for x in sizes]
        rates.append(dr)
        for p, (deg, w) in zip(pos, sizes):
            events.append((grid.time(b0 + p), deg, w, i, p == 0))
            if p == p4:
                cranes.append((grid.time(b0 + p), w, i))
    drift_f = _Drift(grid, rates)
    ev_all = _periodic(events, grid, periodic)
    T0 = grid.t0

    def az_t(t):
        return az0 + drift_f(t) + sum(deg * (sig((t - te) / w) - sig((T0 - te) / w)) for te, deg, w, _, _ in ev_all)

    s = subj.scale
    fr = lambda t: 1.0 + (t - grid.clock0) * fps
    # the crane steps of ('steps', low, high): up on every even bar's downbeat, down on every odd one's, starting low
    # (steps that finished before the grid starts are left out)
    downs = sorted((te, w, 1.0 if bi % 2 == 0 else -1.0) for te, deg, w, bi, dn in ev_all if dn and te >= T0 - 4 * w)
    if height is not None and height[0] == 'steps4':
        # up on even bars' beat 4, down on odd bars'; a loop of an odd number of bars stays down on its last bar
        nbars = len(bars)
        cr = []
        for te, w, bi in cranes:
            sg = 1.0 if bi % 2 == 0 else -1.0
            if nbars % 2 and bi == nbars - 1:
                continue
            cr.append((te, w, sg))
        T_ = grid.duration
        downs = sorted([x for x in cr] + [(te + T_, w, sg) for te, w, sg in cr])
    d0 = subj.d0 * d

    def height_at(t):
        if height is None:
            return h * s, 0.0
        kind, lo_h, hi_h = height
        if kind == 'rise':
            ph = grid.bar_pos(grid.beat(t)) / float(loop_bars)
            u = 0.5 - 0.5 * math.cos(2 * math.pi * ph)
        else:
            u = min(1.0, max(0.0, sum(sg * sig((t - te) / w) for te, w, sg in downs)))
        return (lo_h + (hi_h - lo_h) * u) * s, u

    def state(f):
        t = grid.clock0 + (f - 1.0) / fps
        azd = az_t(t)
        a = math.radians(azd)
        z, u = height_at(t)
        if hug is not None:
            g0, g1 = (hug, hug) if isinstance(hug, (int, float)) else hug
            r = _hug(subj, azd, g0 + (g1 - g0) * u)          # (gap low, gap high): closer in when craned up
        else:
            r = d0
        pos = (r * math.cos(a), r * math.sin(a), z)
        tg = subj.T0
        if height is not None and height[0] in ('steps', 'steps4'):
            tg = (tg[0], tg[1], tg[2] + 0.25 * s * (1.0 - u))      # aim a little higher while low
        return pos, (tg[0] - pos[0], tg[1] - pos[1], tg[2] - pos[2]), 0.0, lens
    hits = [(fr(te), 'snap') for te, deg, w, i, dn in events]
    return Plan(code, grid, fps, _frames(grid, fps), state, [], hits,
                dict(pattern='snap_orbit', steps=steps, laps=k, loop_bars=loop_bars, pace=feel(pace, energy),
                     snaps=[round(e[1], 2) for e in events[:8]], drift=[round(r, 2) for r in rates]))


def whip_orbit(code, grid, subj, fps=FPS, energy=1.0, pace=0.5, speed=130.0, loop_bars=4, a=0.7, h=1.0, lens=24.0,
               d=1.0, weave=None, az0=TH0):
    """One continuous orbit whose speed peaks on every step, (1 + a) x its average, and slows between (M240-4, M60-6):
    no cuts, whole laps per loop. weave: (close d, high h, wide d, low h) over every two bars: close and high on the
    loop's downbeat, out wide and low by the next bar, back by the one after."""
    steps = pick_steps(grid, feel(pace, energy))
    ev = step_events(grid, steps)
    k = _laps(grid, speed, loop_bars)
    per_beat = 360.0 * k / (4.0 * loop_bars)
    seg_b = [e[0] for e in ev]
    seg_g = [e[2] for e in ev]
    seg_c = [0.0]
    for g in seg_g:
        seg_c.append(seg_c[-1] + per_beat * g)

    def az_b(b):
        if b < 0:
            g = seg_g[0]
            return az0 + per_beat * (b + g * a / (2 * math.pi) * math.sin(2 * math.pi * b / g))
        j = max(0, min(len(seg_b) - 1, bisect.bisect_right(seg_b, b) - 1))
        v, g = b - seg_b[j], seg_g[j]
        return az0 + seg_c[j] + per_beat * (v + g * a / (2 * math.pi) * math.sin(2 * math.pi * v / g))
    s = subj.scale

    def state(f):
        t = grid.clock0 + (f - 1.0) / fps
        b = grid.beat(t)
        az = math.radians(az_b(b))
        dd, hh = subj.d0 * d, h * s
        if weave:
            dc, hc, dw, hw = weave
            u = 0.5 - 0.5 * math.cos(math.pi * grid.bar_pos(b))
            dd = subj.d0 * (dc + (dw - dc) * u)
            hh = (hc + (hw - hc) * u) * s
        pos = (dd * math.cos(az), dd * math.sin(az), hh)
        tg = subj.T0
        return pos, (tg[0] - pos[0], tg[1] - pos[1], tg[2] - pos[2]), 0.0, lens
    fr = lambda t: 1.0 + (t - grid.clock0) * fps
    hits = [(fr(grid.time(b)), 'whip') for b in seg_b]
    return Plan(code, grid, fps, _frames(grid, fps), state, [], hits,
                dict(pattern='whip_orbit', steps=steps, laps=k, loop_bars=loop_bars, pace=feel(pace, energy)))


# ---------------------------------------------------------------------------------------------- C15-10's loop
def pchip(xs, ys):
    """Monotone cubic through (xs, ys), flat where the data turns and at both ends (cutcore.pchip)."""
    n = len(xs)
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    dl = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    dd = [0.0] * n
    for i in range(1, n - 1):
        if dl[i - 1] * dl[i] <= 0:
            dd[i] = 0.0
        else:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            dd[i] = (w1 + w2) / (w1 / dl[i - 1] + w2 / dl[i])

    def f(x):
        if x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        i = 0
        while xs[i + 1] < x:
            i += 1
        t = (x - xs[i]) / h[i]
        t2, t3 = t * t, t * t * t
        return ((2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * h[i] * dd[i] + (-2 * t3 + 3 * t2) * ys[i + 1]
                + (t3 - t2) * h[i] * dd[i + 1])
    return f


def _track(keys, base):
    pts = [(-0.25, base), (0.0, base)] + sorted(keys) + [(1.0, base), (1.25, base)]
    return pchip([p[0] for p in pts], [float(p[1]) for p in pts])


def _bar_beat_times(grid, pos):
    """[(time of beat `pos` in each bar (the bar's last beat if it is shorter), time of the beat after it)]."""
    out = []
    for b0, nb in grid.bars():
        k = min(pos, nb - 1)
        out.append((grid.time(b0 + k), grid.time(b0 + k + 1)))
    return out


def _flip_kicks(grid, pos=3, settle=0.8, p=2.5):
    """Up on beat `pos` of every even bar, back down on beat `pos` of every odd bar (round 20: 'on the 4s'): kicks of
    +1 / -1 that leave on their beat and settle `settle` of the way to the next one. A loop of an odd number of bars
    stays down on its last bar, so the loop always comes round down. Reads 0 down, 1 up (see _Kicks)."""
    tt = _bar_beat_times(grid, pos)
    lv = [1.0 if i % 2 == 0 else 0.0 for i in range(len(tt))]
    if len(lv) % 2:
        lv[-1] = 0.0
    out, prev = [], 0.0
    for (ta, tb), L in zip(tt, lv):
        if L != prev:
            out.append((ta, L - prev, settle * (tb - ta), p))
        prev = L
    return out


class _Hops:
    """A hop on beat `pos` of every bar: up off the beat at full speed, over the top half way to the next beat and back
    down to land on it (4u(1 - u), like a jump), so the take-off and the landing are both on beats. Loops with the
    grid. __call__(t): 0 on the ground, 1 at the top."""

    def __init__(self, grid, pos=3, periodic=True):
        tt = _bar_beat_times(grid, pos)
        T = grid.duration
        self.h = sorted(tt + ([(a + sh, b + sh) for a, b in tt for sh in (-T, T)] if periodic else []))
        self.starts = [a for a, b in self.h]

    def __call__(self, t):
        j = bisect.bisect_right(self.starts, t) - 1
        if j < 0:
            return 0.0
        a, b = self.h[j]
        if t >= b:
            return 0.0
        u = (t - a) / (b - a)
        return 4.0 * u * (1.0 - u)


def low_close(code, grid, subj, fps=FPS, energy=1.0, pace=0.5, speed=135.0, loop_bars=4, h=0.3, d=0.62, lens=18.0,
              tilt=0.6, bob=0.14, snap_scale=0.9, width_scale=1.3, edge=0.25, quick=0.4, rock=None, fast_rock='13',
              hug=None):
    """C15-10 on any beat: a seamless loop low and close round the subject, a snap on every step but the loop's first
    downbeat (where the loop whip is: the C shots' whip out of one loop straight into the next), whole turns per loop,
    and the aim rocking `tilt` m once a bar (up on beat 2, down on beat 4) with the camera bobbing `bob` m against it.
    The low, close framing eases in from the standard whip framing over the first 12 % of the loop and back out over the
    last 12 %.
    quick (round 19): on songs whose beats are shorter than this (s; about 150 bpm and up) the rock moves on the beat -
    up on beat 1 and settled by beat 2, down on beat 3 and settled by beat 4 - the loop whip is tight on its beat, and
    the framing stays low and close the whole way round (no push in and out at the loop point), so nothing drifts across
    the beats and the loop's start and end move alike. Slower songs are unchanged.
    rock (round 20), at any tempo, with the steady low framing: '4s' - the up-down on the 4s: up on beat 4 of one bar,
    down on beat 4 of the next (each leaving on its beat); 'hop' - up and back down on every beat 4, landing on the
    next downbeat. fast_rock: the rock on quick songs only ('13': up on beat 1, down on beat 3, round 19; '4s' or 'hop'),
    slower songs keeping the wave. hug: the camera keeps this gap (x the standard distance) to the subject's outline
    instead of a circle (the fisheye series)."""
    steps = pick_steps(grid, feel(pace, energy))
    ev = step_events(grid, steps)
    s = subj.scale
    B = grid.median_beat()
    fast = quick is not None and B < quick
    steady = fast or rock is not None or hug is not None
    mode = rock or (fast_rock if fast else 'wave')
    tw_in, tw_out = (min(TAU, B / K_IN), min(TAU, B / K_OUT)) if fast else (TAU, TAU)
    loops = []
    for li, (bar0, nbar) in enumerate(grid.loops(loop_bars)):
        b_a = grid.bars()[bar0][0]
        last = grid.bars()[bar0 + nbar - 1]
        b_b = last[0] + last[1]
        ta, tb = grid.t[b_a], grid.t[b_b]
        T = tb - ta
        Tl = T - 1.0 / fps                     # the loop's last frame
        sn = []
        for b, bar, gap, down in ev:
            if b_a < b < b_b:
                g = grid.time(b + gap) - grid.time(b)
                sn.append([grid.time(b), snap_size(g, snap_scale), snap_width(g, width_scale)])
        kk = max(1, int(round(speed * T / 360.0)))
        need = 360.0 * kk - WE / fps
        w = wmid_for(Tl, need - sum(x[1] for x in sn), tw_in, tw_out)
        wmin = 0.3 * 24
        if w < wmin and sn:
            # too much in the snaps for the turns: shrink them so the middle keeps moving at wmin
            avail = need - (setup_sweep(Tl, wmin, tw_in, tw_out))
            f = max(0.2, avail / sum(x[1] for x in sn))
            for x in sn:
                x[1] *= f
            w = wmid_for(Tl, need - sum(x[1] for x in sn), tw_in, tw_out)
        loops.append(dict(ta=ta, tb=tb, T=T, Tl=Tl, snaps=sn, k=kk, w=w))
    turns = [0]
    for L in loops:
        turns.append(turns[-1] + L['k'])
    starts = [L['ta'] for L in loops]
    H = _track([(0.12, h * s), (0.88, h * s)], subj.h0)
    Dk = _track([(0.12, d), (0.88, d)], 1.0)
    Lk = _track([(0.12, lens), (0.88, lens)], 24.0)
    V = HP = None
    if mode in ('13', '4s'):
        if mode == '13':
            rk = []
            for b0, nb in grid.bars():
                rk.append((grid.time(b0), 1.0, 0.8 * (grid.time(b0 + 1) - grid.time(b0)), 2.5))
                k3 = min(2, nb - 1)
                rk.append((grid.time(b0 + k3), -1.0, 0.8 * (grid.time(b0 + k3 + 1) - grid.time(b0 + k3)), 2.5))
        else:
            rk = _flip_kicks(grid, 3, 0.8, 2.5)
        V = _Kicks(_copies(grid, rk, True))
        v0 = V(grid.t0)
    elif mode == 'hop':
        HP = _Hops(grid, 3)

    def state(f):
        t = grid.clock0 + (f - 1.0) / fps
        j = max(0, min(len(loops) - 1, bisect.bisect_right(starts, t) - 1))
        L = loops[j]
        tr = t - L['ta']
        az = TH0 + 360.0 * turns[j] + setup_az(tr, L['Tl'], 0.0, L['w'], tw_in, tw_out)
        az += sum(deg * sig((t - te) / wd) for te, deg, wd in L['snaps'])
        if steady:
            # low and close the whole way round (no push in and out at the loop point), the rock on the beat: it holds
            # at each end, so it goes 0.6 as far as the slow wave (and sits a little high) to keep the machine in frame
            r, hh, ln = subj.d0 * d, h * s, lens
        else:
            m = (tr - edge) / max(1e-6, (L['Tl'] - edge) - edge)
            r = subj.d0 * Dk(m)
            hh = H(m)
            ln = Lk(m)
        if V is not None:
            wv = 0.6 * (2.0 * max(0.0, min(1.0, V(t) - v0)) - 1.0) + 0.15
        elif HP is not None:
            wv = 0.6 * (2.0 * HP(t) - 1.0) + 0.15
        else:
            bi, uu = grid.bar_at(grid.beat(t))
            wv = math.sin(2 * math.pi * uu / grid.bars()[bi][1])
        if hug is not None:
            r = _hug(subj, az, hug)
        a = math.radians(az)
        pos = (r * math.cos(a), r * math.sin(a), max(0.12 * s, hh - bob * s * wv))
        tg = (subj.T0[0], subj.T0[1], subj.T0[2] + tilt * s * wv)
        return pos, (tg[0] - pos[0], tg[1] - pos[1], tg[2] - pos[2]), 0.0, ln
    fr = lambda t: 1.0 + (t - grid.clock0) * fps
    hits = [(fr(L['ta']), 'whip') for L in loops]
    for L in loops:
        hits += [(fr(te), 'snap') for te, _, _ in L['snaps']]
    if mode in ('4s', 'hop'):
        hits += [(fr(ta), 'rock') for ta, tb in _bar_beat_times(grid, 3)]
    return Plan(code, grid, fps, _frames(grid, fps), state, [], hits,
                dict(pattern='low_close', steps=steps, laps=[L['k'] for L in loops], loop_bars=loop_bars,
                     pace=feel(pace, energy), wmid=[round(L['w'], 2) for L in loops], quick=fast, rock=mode))


# ---------------------------------------------------------------------------------------------- moves and cycles
def schedule(grid, target, options=(8, 16, 32), margin=0.15):
    """Moves (or cycles) tiling the grid: [(first beat, beats)], each `options` beats long (2 = half a bar, 4 = a bar,
    8, 16, 32 = 2, 4 or 8 bars), the one nearest `target` seconds at that bar's tempo. They start on bar lines (half-bar
    ones come in pairs) and keep the length of the one before unless another is clearly nearer (by `margin` octaves)."""
    bars = grid.bars()
    out, cur, i = [], None, 0
    while i < len(bars):
        b0, nb = bars[i]
        B = grid.bar_beat(i)
        opts = [o for o in options if (o < nb and nb % o == 0) or (o >= nb and o % nb == 0 and i + o // nb <= len(bars))]
        if not opts:
            opts = [nb]

        def cost(o):
            return abs(math.log2(o * B / target))
        best = min(opts, key=lambda o: (cost(o), -o))
        pick = cur if (cur in opts and cost(cur) <= cost(best) + margin) else best
        if pick < nb:
            out += [(b0 + k * pick, pick) for k in range(nb // pick)]
            i += 1
        else:
            out.append((b0, pick))
            i += pick // nb
        cur = pick
    return out


def slower(target, energy=1.0):
    """A move or cycle length (s) at an energy: 1 its own, 0.5 about 1.4x longer, 0 twice as long, 1.5 0.7x."""
    e = max(0.0, min(1.5, float(energy)))
    return target * 2.0 ** (1.0 - e)


class _Cycles:
    """Which move or cycle a moment falls in: (index, phase 0..1, its beats); the phase runs on past the ends."""

    def __init__(self, grid, cycles):
        self.grid, self.c = grid, cycles
        self.starts = [b for b, o in cycles]

    def at(self, t):
        b = self.grid.beat(t)
        i = max(0, min(len(self.c) - 1, bisect.bisect_right(self.starts, b) - 1))
        b0, o = self.c[i]
        return i, (b - b0) / float(o), o

    def times(self):
        return [self.grid.time(b) for b, o in self.c]

    def durations(self):
        return [self.grid.time(b + o) - self.grid.time(b) for b, o in self.c]


def _polar(az, d, h, px=0.0, py=0.0):
    a = math.radians(az)
    return (px + d * math.cos(a), py + d * math.sin(a), h)


def _lens_d(subj, d, lens):
    """Distance that frames the subject at `lens` the way d x the standard distance does at 24 mm."""
    return subj.d0 * d * lens / 24.0


def _outline(subj, az, n=4.0):
    """Distance from the subject's middle to its outline at azimuth az (deg): a rounded box (a superellipse of power n,
    so a camera following it never kinks at the corners)."""
    L, W = subj.size[0] * 0.5, subj.size[1] * 0.5
    a = math.radians(az)
    c, s_ = abs(math.cos(a)) / L, abs(math.sin(a)) / W
    return (c ** n + s_ ** n) ** (-1.0 / n)


def _hug(subj, az, gap):
    """Distance that keeps `gap` x the standard distance between the camera and the subject's outline at az (close
    shots that must stay clear of the machine, the fisheye series)."""
    return _outline(subj, az) + gap * subj.d0


def _ease(i, ph):
    """Ping-pong progress: 0 -> 1 over even moves and 1 -> 0 over odd ones, easing out and in (a cosine)."""
    return 0.5 - 0.5 * math.cos(math.pi * (i + ph))


def _Phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _path(code, grid, subj, fps, fn, hits=(), info=None):
    """A continuous shot from fn(t) -> (position, aim point, roll deg, lens mm)."""
    def state(f):
        t = grid.clock0 + (f - 1.0) / fps
        pos, tg, roll, lens = fn(t)
        return pos, (tg[0] - pos[0], tg[1] - pos[1], tg[2] - pos[2]), roll, lens
    fr = lambda t: 1.0 + (t - grid.clock0) * fps
    return Plan(code, grid, fps, _frames(grid, fps), state, [], [(fr(t), k) for t, k in hits], info)


def _bumps(grid, centres, periodic=True):
    """Centres (t, amount, width s) plus copies one grid-length either side (for the loop point)."""
    out = list(centres)
    if periodic:
        T = grid.duration
        out += [(t + sh, a, w) for t, a, w in centres for sh in (-T, T)]
    return out


def _whip_az(grid, energy, pace, speed, loop_bars, a, az0=TH0):
    """whip_orbit's azimuth: whole laps per loop, (1 + a) x the average speed on every step. Returns (az(beat), steps,
    laps, step beats)."""
    steps = pick_steps(grid, feel(pace, energy))
    ev = step_events(grid, steps)
    k = _laps(grid, speed, loop_bars)
    per_beat = 360.0 * k / (4.0 * loop_bars)
    seg_b = [e[0] for e in ev]
    seg_g = [e[2] for e in ev]
    seg_c = [0.0]
    for g in seg_g:
        seg_c.append(seg_c[-1] + per_beat * g)

    def az_b(b):
        if b < 0:
            g = seg_g[0]
            return az0 + per_beat * (b + g * a / (2 * math.pi) * math.sin(2 * math.pi * b / g))
        j = max(0, min(len(seg_b) - 1, bisect.bisect_right(seg_b, b) - 1))
        v, g = b - seg_b[j], seg_g[j]
        return az0 + seg_c[j] + per_beat * (v + g * a / (2 * math.pi) * math.sin(2 * math.pi * v / g))
    return az_b, steps, k, seg_b


# ---- moves on the beat (round 18) ---------------------------------------------------------------------------------
# Every change in motion lands on a beat: a move leaves on its beat at full speed and eases to a stop before the next
# one, and the camera holds (or barely drifts) until then - freeze, then move on the beat. Nothing moves ahead of a beat.
def _ease_out(u, p):
    """Progress 0..1 of a move that leaves at full speed and eases to a stop (u = 0..1 of its length)."""
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return 1.0 - (1.0 - u) ** p


def _env(u, a=0.15):
    """An envelope for a move's side effects (bank, dip): up within the first `a` of the move, back to 0 at its end."""
    if u <= 0.0 or u >= 1.0:
        return 0.0
    x = min(1.0, u / a)
    y = max(0.0, (u - a) / (1.0 - a))
    return (x * x * (3.0 - 2.0 * x)) * (1.0 - y * y * (3.0 - 2.0 * y))


class _Kicks:
    """Moves that start on beats: each (start s, amount, length s, p) leaves at full speed on its beat and eases to a
    stop `length` later (1 - (1 - u)^p). __call__(t): their total at t; speed(t): its rate; env(t): the sum of their
    envelopes (see _env), each scaled by its amount's sign and size relative to the biggest."""

    def __init__(self, kicks):
        self.k = sorted(kicks)
        self.t0 = [x[0] for x in self.k]
        self.cum = [0.0]
        for x in self.k:
            self.cum.append(self.cum[-1] + x[1])
        self.dmax = max([x[2] for x in self.k] or [0.0])
        self.amax = max([abs(x[1]) for x in self.k] or [1.0]) or 1.0

    def _active(self, t):
        j = bisect.bisect_left(self.t0, t) - 1
        while j >= 0 and t - self.k[j][0] < self.dmax:
            yield self.k[j]
            j -= 1

    def __call__(self, t):
        s = self.cum[bisect.bisect_left(self.t0, t)]
        for t0, A, D, p in self._active(t):
            s -= A * (1.0 - _ease_out((t - t0) / D, p))
        return s

    def speed(self, t):
        v = 0.0
        for t0, A, D, p in self._active(t):
            u = (t - t0) / D
            if 0.0 < u < 1.0:
                v += A * p * (1.0 - u) ** (p - 1) / D
        return v

    def env(self, t):
        return sum(A / self.amax * _env((t - t0) / D) for t0, A, D, p in self._active(t))


def _copies(grid, kicks, periodic=True):
    """Kicks plus copies one grid-length either side (a loop's moves reach across its loop point)."""
    if not periodic:
        return list(kicks)
    T = grid.duration
    return list(kicks) + [(t + sh, A, D, p) for t, A, D, p in kicks for sh in (-T, T)]


def _accent_at(mine, b0, pos):
    """The beat of a bar's events that takes the accent: the last one at or before `pos` beats into the bar (pos 0: the
    downbeat; pos 3: beat 4, 'on the 4s')."""
    best = None
    for b, bar, gap, down in mine:
        if b - b0 <= pos + 1e-9:
            best = b
    return best


class _BeatClock:
    """A clock in beats that runs the way a camera moving on the beat does: each step's share leaves on its beat at full
    speed and settles `settle` of the way to the next step; a small share (`drift`) runs on evenly so the camera never
    quite stops. It reads 0 on the grid's first beat and the beat count on every bar line. accent: how much further a
    downbeat's move goes than the other beats' in its bar (accent_beats: only these beats get it). accent_pos (round 20):
    the beat in the bar that takes the accent instead of the downbeat (3: beat 4, the big move 'on the 4s'). Loops with
    the grid."""

    def __init__(self, grid, steps=None, drift=0.2, settle=0.8, p=2.5, accent=1.0, accent_beats=None, periodic=True,
                 accent_pos=0):
        bars = grid.bars()
        if steps is None:
            steps = [1] * len(bars)
        ev = step_events(grid, steps)
        kicks = []
        for i, (b0, nb) in enumerate(bars):
            mine = [e for e in ev if e[1] == i]
            ab = _accent_at(mine, b0, accent_pos)
            wts = []
            for b, bar, gap, down in mine:
                acc = accent if (b == ab and (accent_beats is None or b in accent_beats)) else 1.0
                wts.append(gap * acc)
            norm = sum(wts) / float(nb)
            for (b, bar, gap, down), wt in zip(mine, wts):
                t0, t1 = grid.time(b), grid.time(b + gap)
                kicks.append((t0, (1.0 - drift) * wt / norm, settle * (t1 - t0), p))
        self.grid, self.drift = grid, drift
        self.K = _Kicks(_copies(grid, kicks, periodic))
        self.k0 = self.K(grid.t0)
        self.steps = steps

    def __call__(self, t):
        return self.drift * self.grid.beat(t) + self.K(t) - self.k0

    def speed(self, t):
        """Beats per second."""
        g = self.grid
        b = g.beat(t)
        i = max(0, min(len(g.t) - 2, int(math.floor(b))))
        return self.drift / (g.t[i + 1] - g.t[i]) + self.K.speed(t)


def _kick_orbit(grid, energy, pace, speed, loop_bars, drift, settle, p, accent=1.0, az0=TH0, accent_pos=0):
    """An orbit on the beat: whole laps per loop, the camera lunging round on every step and holding between.
    Returns (az(t), clock, steps, laps)."""
    steps = pick_steps(grid, feel(pace, energy))
    k = _laps(grid, speed, loop_bars)
    per_beat = 360.0 * k / (4.0 * loop_bars)
    U = _BeatClock(grid, steps, drift, settle, p, accent, accent_pos=accent_pos)
    return (lambda t: az0 + per_beat * U(t)), U, steps, k


def _hit_times(grid, steps):
    return [grid.time(e[0]) for e in step_events(grid, steps)]


def _merge_hits(base, extra):
    """Hits (time, kind): the extra ones (a jump, a roll on the 4s) replace base hits on the same beat."""
    out = [h for h in base if not any(abs(h[0] - x[0]) < 1e-6 for x in extra)]
    return sorted(out + list(extra))


# ---- calm: near-still, moves a phrase long ------------------------------------------------------------------------
def _rand(seed, j, k):
    """A repeatable number in -1..1 for beat j, channel k."""
    x = (seed * 7919 + j * 104729 + k * 1299709) % 2147483647
    for _ in range(3):
        x = (x * 48271) % 2147483647
    return 2.0 * x / 2147483647.0 - 1.0


def float_lens(code, grid, subj, fps=FPS, energy=1.0, az=-38.0, d=0.78, h=1.15, lens=50.0, pan=3.0, tilt=1.5,
               roll=3.5, push=0.05, nod=1.9, sway=2.4, drift=0.12, settle=0.6, p=3.0, loop_bars=4, seed=7):
    """A long lens from the front three-quarter that rides the beat like a camera on someone's shoulder: on every beat it
    bobs to a new spot - a little pan, tilt and roll, never the same twice in a loop - easing to a stop well before the
    next beat and holding there; every downbeat it nods down and pushes in a touch, and a slow sway over the four bars
    carries it round. Energy scales the bob."""
    s, T = subj.scale, subj.T0
    k = 0.5 + 0.5 * max(0.0, min(1.5, energy))
    D = _lens_d(subj, d, lens)
    steps = pick_steps(grid, 0.5)
    U = _BeatClock(grid, steps, drift, settle, p)
    nl = 4 * loop_bars
    poses = []
    for j in range(nl):
        down = j % 4 == 0
        poses.append((k * (pan * _rand(seed, j, 0) + sway * math.sin(2.0 * math.pi * j / nl)),
                      k * (tilt * _rand(seed, j, 1) - (nod if down else 0.0)),
                      k * roll * (0.65 * (1.0 if j % 2 else -1.0) + 0.35 * _rand(seed, j, 2)),
                      k * push * (1.0 if down else 0.25 * _rand(seed, j, 3))))

    def pose(u):
        # the move that leaves on beat j heads for poses[j]: between beats j and j + 1 the clock runs j -> j + 1
        j = int(math.floor(u))
        f = u - j
        a, b = poses[(j - 1) % nl], poses[j % nl]
        return tuple(x + (y - x) * f for x, y in zip(a, b))

    def fn(t):
        pa, ti, ro, pu = pose(U(t))
        pos = _polar(az, D * (1.0 - pu), h * s)
        aim = math.radians(az + 180.0 + pa)                       # looking back at the subject, panned
        el = math.atan2(T[2] - pos[2], D * (1.0 - pu)) + math.radians(ti)
        R = D * (1.0 - pu)
        tg = (pos[0] + R * math.cos(el) * math.cos(aim), pos[1] + R * math.cos(el) * math.sin(aim), pos[2] + R * math.sin(el))
        return pos, tg, ro, lens
    return _path(code, grid, subj, fps, fn, [(x, 'snap') for x in _hit_times(grid, steps)],
                 dict(pattern='float_lens', steps=steps, loop_bars=loop_bars))


def tick_orbit(code, grid, subj, fps=FPS, energy=1.0, pace=0.5, phrase=5.5, sweep=70.0, az=-58.0, d=1.0, h=1.35,
               lens=35.0, drift=1.5):
    """Holds still and ticks a few degrees round on every step, like a clock on the beat: ticking one way for a phrase
    (2, 4 or 8 bars, about `phrase` seconds) and back the other way for the next. Each phrase sweeps about `sweep` deg."""
    steps = pick_steps(grid, feel(pace, energy))
    ev = step_events(grid, steps)
    moves = schedule(grid, slower(phrase, energy))
    cyc = _Cycles(grid, moves)
    count = [0] * len(moves)
    which = []
    for b, bar, gap, down in ev:
        i = cyc.at(grid.time(b) + 1e-9)[0]
        count[i] += 1
        which.append(i)
    ticks = []
    for (b, bar, gap, down), i in zip(ev, which):
        size = max(3.0, min(9.0, sweep / max(1, count[i])))
        g = grid.time(b + gap) - grid.time(b)
        ticks.append((grid.time(b), size * (1.0 if i % 2 == 0 else -1.0), snap_width(g, 0.7)))
    T0 = grid.t0
    m_t = cyc.times()
    m_d = cyc.durations()
    pre = [0.0]
    for i, dur in enumerate(m_d):
        pre.append(pre[-1] + (1.0 if i % 2 == 0 else -1.0) * drift * dur)

    def D(t):
        if t <= m_t[0]:
            return drift * (t - m_t[0])
        i = min(len(m_t) - 1, bisect.bisect_right(m_t, t) - 1)
        return pre[i] + (1.0 if i % 2 == 0 else -1.0) * drift * (t - m_t[i])
    allt = _bumps(grid, ticks)
    first = sum(x[1] for x, i in zip(ticks, which) if i == 0) + drift * m_d[0]
    az_s = az - first / 2.0
    s = subj.scale
    dist = _lens_d(subj, d, lens)

    def fn(t):
        a = az_s + D(t) + sum(deg * (sig((t - te) / w) - sig((T0 - te) / w)) for te, deg, w in allt)
        return _polar(a, dist, h * s), subj.T0, 0.0, lens
    return _path(code, grid, subj, fps, fn, [(te, 'snap') for te, _, _ in ticks],
                 dict(pattern='tick_orbit', steps=steps, moves=moves, loop_moves=2, ticks=[round(abs(x[1]), 2) for x in ticks[:4]]))


def tick_circle(code, grid, subj, fps=FPS, energy=1.0, pace=0.5, loop_bars=8, laps=1, az=-58.0, d=1.0, h=1.35,
                lens=35.0, drift=1.5, width=0.7, periodic=True, accent=1.0, accent_pos=3, hug=None, aim=1.0):
    """MB10's ticks all the way round: holds still and ticks round on every beat like a clock's second hand, a full
    circle every `loop_bars` bars (each tick about 360 / the beats in it), then on round again.
    accent (round 20): the tick on beat accent_pos (3: beat 4) is this much bigger than the others in its bar. hug (the
    fisheye series): the camera keeps this gap (x the standard distance) to the subject's outline; aim: the aim point's
    height x the usual."""
    steps = pick_steps(grid, feel(pace, energy))
    ev = step_events(grid, steps)
    bars = grid.bars()
    ticks = []
    for b_first, nbar in grid.loops(loop_bars):
        b_a = bars[b_first][0]
        last = bars[b_first + nbar - 1]
        b_b = last[0] + last[1]
        mine = [e for e in ev if b_a <= e[0] < b_b]
        Tl = grid.t[b_b] - grid.t[b_a]
        wts = []
        for e in mine:
            bb0 = bars[e[1]][0]
            ab = _accent_at([x for x in mine if x[1] == e[1]], bb0, accent_pos)
            wts.append(accent if e[0] == ab else 1.0)
        size = (360.0 * laps * nbar / float(loop_bars) - drift * Tl) / max(1e-9, sum(wts))
        for (b, bar, gap, down), wt in zip(mine, wts):
            ticks.append((grid.time(b), size * wt, snap_width(grid.time(b + gap) - grid.time(b), width)))
    allt = _periodic([(te, deg, w, 0, False) for te, deg, w in ticks], grid, periodic)
    T0 = grid.t0
    dist = _lens_d(subj, d, lens)
    s = subj.scale
    tg = subj.T0 if aim == 1.0 else (subj.T0[0], subj.T0[1], subj.T0[2] * aim)

    def fn(t):
        a = az + drift * (t - T0) + sum(deg * (sig((t - te) / w) - sig((T0 - te) / w)) for te, deg, w, _, _ in allt)
        return _polar(a, _hug(subj, a, hug) if hug is not None else dist, h * s), tg, 0.0, lens
    return _path(code, grid, subj, fps, fn, [(te, 'snap') for te, _, _ in ticks],
                 dict(pattern='tick_circle', steps=steps, loop_bars=loop_bars, laps=laps,
                      ticks=[round(x[1], 2) for x in ticks[:4]]))


def slide(code, grid, subj, fps=FPS, energy=1.0, phrase=5.5, lens=60.0, d=1.15, h=1.0, travel=0.5, follow=0.25, az=-90.0):
    """A long-lens slide along the subject's side and back, a phrase each way (2, 4 or 8 bars, about `phrase` seconds),
    easing out and in at the ends. The camera turns to keep the subject nearly centred (the aim follows a quarter of the
    slide), so the subject drifts only a little in frame while the floor glides behind it."""
    moves = schedule(grid, slower(phrase, energy))
    cyc = _Cycles(grid, moves)
    s, L = subj.scale, subj.size[0]
    D = _lens_d(subj, d, lens)
    a = math.radians(az)

    def fn(t):
        i, ph, o = cyc.at(t)
        x = travel * L * (2.0 * _ease(i, ph) - 1.0)
        pos = (D * math.cos(a) + x, D * math.sin(a), h * s)
        return pos, (follow * x, 0.0, subj.T0[2]), 0.0, lens
    return _path(code, grid, subj, fps, fn, [], dict(pattern='slide', moves=moves, loop_moves=2))


def phrase_move(code, grid, subj, fps=FPS, energy=1.0, phrase=5.5, a=None, b=None, lens=24.0):
    """Eases from look a to look b over one phrase and back over the next (2, 4 or 8 bars, about `phrase` seconds).
    A look: az (deg), d (x the distance that frames it like the standard 24 mm view), h (m), aim (x the standard aim
    height)."""
    a = dict(dict(az=-45.0, d=1.0, h=1.0, aim=1.0), **(a or {}))
    b = dict(dict(az=-45.0, d=1.0, h=1.0, aim=1.0), **(b or {}))
    moves = schedule(grid, slower(phrase, energy))
    cyc = _Cycles(grid, moves)
    s, T = subj.scale, subj.T0

    def fn(t):
        i, ph, o = cyc.at(t)
        e = _ease(i, ph)
        g = lambda k: a[k] + (b[k] - a[k]) * e
        pos = _polar(g('az'), _lens_d(subj, g('d'), lens), g('h') * s)
        return pos, (T[0], T[1], T[2] * g('aim')), 0.0, lens
    return _path(code, grid, subj, fps, fn, [], dict(pattern='phrase_move', moves=moves, loop_moves=2))


def sway(code, grid, subj, fps=FPS, energy=1.0, swing=3.0, az=-42.0, amp=30.0, lens=26.0, d=1.0, h=0.95, rise=0.4):
    """Swings gently from side to side round the front, one swing every bar or two (about `swing` seconds), turning
    round on the downbeats and rising a little at each end (A8's pendulum, calm)."""
    moves = schedule(grid, slower(swing, energy), options=(4, 8, 16))
    cyc = _Cycles(grid, moves)
    s = subj.scale
    dist = _lens_d(subj, d, lens)

    def fn(t):
        i, ph, o = cyc.at(t)
        u = 2.0 * _ease(i, ph) - 1.0
        return _polar(az + amp * u, dist, (h + rise * u * u) * s), subj.T0, 0.0, lens
    return _path(code, grid, subj, fps, fn, [(x, 'whip') for x in cyc.times()],
                 dict(pattern='sway', moves=moves, loop_moves=2))


# ---- crazy ------------------------------------------------------------------------------------------------------
# Round 18: every one of these moves on the beat - each move leaves on its beat at full speed and eases to a stop
# before the next, so the changes in motion are all on beats and nothing creeps ahead of one.
def slingshot(code, grid, subj, fps=FPS, energy=1.0, turn=270.0, wind=22.0, drift=8.0, bank=24.0, dip=0.8, h=1.5,
              d=1.0, lens=22.0, push=(0.68, 0.32), settle=0.85, launch_p=2.2, wind_p=2.0, az0=TH0, periodic=True,
              hug=None, aim=1.0):
    """A50's slingshot on the beat, once a bar: on the bar's last beat it winds back a little, easing to a stop right
    on the downbeat; on the downbeat it lets go - whipping round at full speed, snapping into a bank and dipping low -
    and on the second beat it throws again, `turn` deg round in all, each push easing to a stop before the next beat;
    on the third beat it levels out and lifts back up, then winds up again. Four bars make whole laps.
    hug (the fisheye series): (gap, gap low in the dip) to the subject's outline (x the standard distance); aim: the aim
    point's height x the usual."""
    bars = grid.bars()
    launches, winds, banks = [], [], []
    for i, (b0, nb) in enumerate(bars):
        W = turn + wind - drift * grid.bar_dur(i)
        for k, share in enumerate(push[:max(1, nb - 1)]):
            ta, tb = grid.time(b0 + k), grid.time(b0 + k + 1)
            launches.append((ta, W * share, settle * (tb - ta), launch_p))
        tw, te = grid.time(b0 + nb - 1), grid.time(b0 + nb)
        winds.append((tw, -wind, te - tw, wind_p))
        t1, t2 = grid.time(b0), grid.time(b0 + 1)
        banks.append((t1, 1.0, 0.18 * (t2 - t1), 2.0))                     # into the bank as it lets go
        k3 = min(2, nb - 1)
        t3, t4 = grid.time(b0 + k3), grid.time(b0 + k3 + 1)
        banks.append((t3, -1.0, settle * (t4 - t3), 2.0))                  # level and up again on the third beat
    L = _Kicks(_copies(grid, launches, periodic))
    Wk = _Kicks(_copies(grid, winds, periodic))
    Bk = _Kicks(_copies(grid, banks, periodic))
    T0 = grid.t0
    l0, w0, b0_ = L(T0), Wk(T0), Bk(T0)
    s = subj.scale

    tg = subj.T0 if aim == 1.0 else (subj.T0[0], subj.T0[1], subj.T0[2] * aim)

    def fn(t):
        a = az0 + drift * (t - T0) + (L(t) - l0) + (Wk(t) - w0)
        e = max(0.0, min(1.0, Bk(t) - b0_))
        dist = _hug(subj, a, hug[0] + (hug[1] - hug[0]) * e) if hug is not None else _lens_d(subj, d - 0.1 * e, lens)
        pos = _polar(a, dist, (h - dip * e) * s)
        return pos, tg, bank * e, lens
    return _path(code, grid, subj, fps, fn, [(x[0], 'whip') for x in launches] + [(x[0], 'snap') for x in winds],
                 dict(pattern='slingshot', moves=[(b0, nb) for b0, nb in bars], loop_moves=4,
                      whips=[round(x[1], 1) for x in launches[:4]]))


def barrel_orbit(code, grid, subj, fps=FPS, energy=1.0, pace=0.5, speed=140.0, loop_bars=4, every=3.0, roll_beats=None,
                 roll_s=0.7, h=1.25, rise=0.5, d=0.95, lens=22.0, drift=0.3, settle=0.85, p=2.2, roll_p=3.0,
                 periodic=True, roll_steps=None, roll_every=2, roll_settle=0.8, roll_on=None, accent=1.0, accent_pos=0,
                 hug=None, aim=1.0):
    """A fast orbit that lunges round on every beat and holds between, with a full barrel roll every bar or two (about
    `every` seconds) that leaves on the downbeat at full spin and eases out level one or two beats later (whichever is
    nearer roll_s), most of the turn in the first beat, the camera lifting through it (A49).
    roll_steps (round 19): the roll goes round in steps on the beat instead - every beat of a roll pushes it another
    360 / roll_steps deg (leaving on the beat, settled by roll_settle of the way to the next) - one roll every
    roll_every bars, starting on the downbeat: 4 steps every 2 bars rolls through one bar and stays level for the next;
    8 steps every 2 bars never stops rolling.
    roll_on '4s' (round 20): a whole roll on beat 4 of every bar, leaving on the beat at full spin and level again by
    roll_settle of the way to the downbeat; accent / accent_pos: a bigger lunge on that beat too (see _BeatClock).
    hug: the camera keeps this gap (x the standard distance) to the subject's outline (the fisheye series); aim: the aim
    point's height x the usual."""
    az_t, U, steps, k = _kick_orbit(grid, energy, pace, speed, loop_bars, drift, settle, p, accent, accent_pos=accent_pos)
    rolls = []
    if roll_on == '4s':
        moves = [(b0, nb) for b0, nb in grid.bars()]
        for ta, tb in _bar_beat_times(grid, 3):
            rolls.append((ta, 360.0, roll_settle * (tb - ta), roll_p))
    elif roll_steps:
        bars_ = grid.bars()
        moves = [(bars_[i][0], int(roll_steps)) for i in range(0, len(bars_), max(1, int(roll_every)))]
        per = 360.0 / roll_steps
        for b, o in moves:
            for j in range(o):
                if b + j >= grid.nbeats:          # a grid with an odd number of bars (a song's section, not a loop):
                    break                         # the last roll stops at its end instead of running past it
                t0, t1 = grid.time(b + j), grid.time(b + j + 1)
                rolls.append((t0, per, roll_settle * (t1 - t0), roll_p))
        rise = rise * 0.5
    else:
        moves = schedule(grid, slower(every, energy), options=(4, 8))
        for b, o in moves:
            B = grid.time(b + 1) - grid.time(b)
            nbt = roll_beats or min((1, 2), key=lambda m: abs(math.log2(m * B / roll_s)))
            t0, t1 = grid.time(b), grid.time(b + min(nbt, o))
            rolls.append((t0, 360.0, settle * (t1 - t0), roll_p))
    R = _Kicks(_copies(grid, rolls, periodic))
    r0 = R(grid.t0)
    s = subj.scale
    dist = _lens_d(subj, d, lens)
    tg = subj.T0 if aim == 1.0 else (subj.T0[0], subj.T0[1], subj.T0[2] * aim)

    def fn(t):
        az = az_t(t)
        dd = _hug(subj, az, hug) if hug is not None else dist
        return _polar(az, dd, (h + rise * R.env(t)) * s), tg, R(t) - r0, lens
    hits = [(x, 'whip') for x in _hit_times(grid, steps)] + [(x[0], 'roll') for x in rolls]
    return _path(code, grid, subj, fps, fn, hits,
                 dict(pattern='barrel_orbit', steps=steps, laps=k, loop_bars=loop_bars, moves=moves, roll_on=roll_on))


def spiral_dive(code, grid, subj, fps=FPS, energy=1.0, pace=0.5, speed=150.0, loop_bars=4, high_d=0.62, low=0.35,
                d_high=0.85, d_low=0.62, bank=20.0, lens=22.0, drift=0.12, settle=0.7, p=2.5, accent=1.5, accent_pos=0,
                hug=None, over=0.3, tilt=25.0):
    """Spirals down from high over the subject to skim the floor and climbs back up every loop, in moves on the beat:
    on every beat it lunges round and a step down (or up), settles and holds still until the next - freeze, then move
    on the beat - the downbeat's lunge the biggest; it rolls into the spin as it gets low and close (A40's vortex). The
    top is high_d x the standard distance up, so the subject stays big whatever its size.
    accent_pos (round 20): the beat that takes the biggest lunge (3: beat 4). hug (the fisheye series): the gap to the
    subject's outline at the bottom (x the standard distance); the top is then `over` x the standard distance above the
    subject, looking down `tilt` deg off straight down - it climbs out wide first and only comes in over the top high
    up, so it never passes through the subject."""
    az_t, U, steps, k = _kick_orbit(grid, energy, pace, speed, loop_bars, drift, settle, p, accent, accent_pos=accent_pos)
    s = subj.scale
    high = high_d * subj.d0 / s
    nbl = 4.0 * loop_bars
    if hug is not None:
        h_top = subj.size[2] + over * subj.d0
        r_top = (h_top - subj.T0[2]) * math.tan(math.radians(tilt))

    def fn(t):
        hn = 0.5 + 0.5 * math.cos(2.0 * math.pi * U(t) / nbl)
        az = az_t(t)
        if hug is not None:
            r_low = _hug(subj, az, hug)
            r = r_low + (r_top - r_low) * hn * hn
            z = low * s + (h_top - low * s) * (1.0 - (1.0 - hn) * (1.0 - hn))
            pos = _polar(az, r, z)
        else:
            pos = _polar(az, _lens_d(subj, d_low + (d_high - d_low) * hn, lens), (low + (high - low) * hn) * s)
        return pos, subj.T0, bank * (1.0 - hn), lens
    return _path(code, grid, subj, fps, fn, [(x, 'whip') for x in _hit_times(grid, steps)],
                 dict(pattern='spiral_dive', steps=steps, laps=k, loop_bars=loop_bars))


def yoyo(code, grid, subj, fps=FPS, energy=1.0, pace=0.5, speed=110.0, loop_bars=4, near=0.8, far=1.2, h_near=0.85,
         h_far_d=0.38, lens=24.0, drift=0.3, settle=0.85, p=2.2, out_beats=2, out_p=2.5, in_p=2.0, periodic=True,
         hug=None):
    """A48's yo-yo on the beat: orbiting with a lunge on every beat, it blasts out and up on the downbeat (fast off the
    beat, slowing to a stop out wide by the third beat), holds, and on the bar's last beat swings back in, arriving
    close right on the next downbeat to blast out again. It blasts out less where it sees the subject end-on.
    hug (the fisheye series): (near gap, far gap) to the subject's outline (x the standard distance) instead."""
    az_t, U, steps, k = _kick_orbit(grid, energy, pace, speed, loop_bars, drift, settle, p)
    outs, ins = [], []
    for i, (b0, nb) in enumerate(grid.bars()):
        ta, tb = grid.time(b0), grid.time(b0 + min(out_beats, nb - 1))
        outs.append((ta, 1.0, tb - ta, out_p))
        tw, te = grid.time(b0 + nb - 1), grid.time(b0 + nb)
        ins.append((tw, -1.0, te - tw, in_p))
    Y = _Kicks(_copies(grid, outs + ins, periodic))
    y0 = Y(grid.t0)
    s, T = subj.scale, subj.T0
    h_far = h_far_d * subj.d0 / s
    L, Wd = subj.size[0], subj.size[1]

    def fn(t):
        y = min(1.0, max(0.0, Y(t) - y0))
        az = az_t(t)
        a = math.radians(az)
        if hug is not None:
            dist = _hug(subj, az, hug[0] + (hug[1] - hug[0]) * y)
        else:
            wide = (abs(L * math.sin(a)) + abs(Wd * math.cos(a))) / max(L, Wd)      # 1 side-on, small end-on
            dist = _lens_d(subj, near + (far - near) * y * max(0.45, min(1.0, wide)), lens)
        pos = _polar(az, dist, (h_near + (h_far - h_near) * y) * s)
        return pos, (T[0], T[1], T[2] * (1.0 - 0.15 * y)), 0.0, lens
    return _path(code, grid, subj, fps, fn, [(x[0], 'whip') for x in outs],
                 dict(pattern='yoyo', steps=steps, laps=k, loop_bars=loop_bars))


def sky_drop(code, grid, subj, fps=FPS, energy=1.0, cycle=2.8, low=0.4, high_d=0.55, near=0.7, far=1.15, bank=16.0,
             lens=20.0, az0=TH0, drift=0.25, settle=0.85, p=2.2, accent=2.4, hug=False, jumps=None):
    """A37's sky drop on the beat: every bar or two (about `cycle` seconds) a whole lap in moves on the beat - the
    downbeat's the biggest, leaving at full speed to skim past low and close, banked, then climbing on the beats after,
    high and wide by the middle of the lap, and dropping back down on the beats into the next downbeat.
    hug: near and far are gaps to the subject's outline (see pendulum).
    jumps '4s' (round 20, MF6): the big moves on the 4s - beat 4 of every bar takes the biggest lunge round, and the
    height goes with it: low and close through one bar, a big jump up on its beat 4, high and wide through the next, a
    big drop back down on that bar's beat 4, landing low for the downbeat."""
    moves = schedule(grid, slower(cycle, energy), options=(4, 8))
    starts = {b for b, o in moves}
    Y = None
    if jumps == '4s':
        U = _BeatClock(grid, None, drift, settle, p, accent, accent_pos=3)
        Y = _Kicks(_copies(grid, _flip_kicks(grid, 3, settle, p), True))
        y0 = Y(grid.t0)
    else:
        U = _BeatClock(grid, None, drift, settle, p, accent, accent_beats=starts)
    cyc = [(b, o) for b, o in moves]
    s = subj.scale
    high = high_d * subj.d0 / s
    mb = [b for b, o in cyc]
    total = float(sum(o for b, o in cyc))

    def fn(t):
        u = U(t)
        n = len(cyc)
        if u < 0:
            i, ph = -1, 1.0 + u / cyc[-1][1]
        elif u >= total:
            i, ph = n, (u - total) / cyc[0][1]
        else:
            i = max(0, min(n - 1, bisect.bisect_right(mb, u) - 1))
            ph = (u - cyc[i][0]) / float(cyc[i][1])
        az = az0 + 360.0 * (i + ph)
        y = math.sin(math.pi * ph) ** 2 if Y is None else max(0.0, min(1.0, Y(t) - y0))
        dist = _hug(subj, az, near + (far - near) * y) if hug else _lens_d(subj, near + (far - near) * y, lens)
        pos = _polar(az, dist, (low + (high - low) * y) * s)
        return pos, subj.T0, bank * (1.0 - y), lens
    hits = [(grid.time(b), 'whip') for b, o in cyc]
    if Y is not None:
        hits = [(ta, 'jump') for ta, tb in _bar_beat_times(grid, 3)]
    return _path(code, grid, subj, fps, fn, hits,
                 dict(pattern='sky_drop', steps=U.steps, moves=moves, loop_moves=2 if Y is not None else 1,
                      jumps=jumps))


def pendulum(code, grid, subj, fps=FPS, energy=1.0, pace=0.5, az=-45.0, amp=62.0, amp_ref=0.47, amp_lim=(38.0, 75.0),
             bank=24.0, low=0.55, high=2.1, near=0.82, far=1.05, lens=20.0, drift=0.12, settle=0.8, p=2.2, snap=0.6,
             hug=False, aim=1.0):
    """Swings round the front from end to end on every beat: it holds high at one end, and on the beat throws itself
    across - fast off the beat, down low and banked through the middle - easing up into the other end and holding
    there for the next beat. The swing is wider when the beats are longer (amp at amp_ref s a beat).
    hug: near and far are the gap (x the standard distance) to the subject's outline instead of the distance to its
    middle (close sweeps that must stay clear of it); aim: the aim point's height x the usual."""
    steps = pick_steps(grid, feel(pace, energy))
    U = _BeatClock(grid, steps, drift, settle, p)
    s = subj.scale
    B = grid.median_beat()
    A = max(amp_lim[0], min(amp_lim[1], amp * B / amp_ref))

    def fn(t):
        u = U(t)
        fr = u - math.floor(u)
        tri = (1.0 - 2.0 * fr) * (1.0 if int(math.floor(u)) % 2 == 0 else -1.0)
        x = (1.0 - snap) * math.cos(math.pi * u) + snap * tri     # +1 / -1 at the ends, on the beats; 0 in the middle
        uu = x * x
        a_now = az + A * x
        dist = _hug(subj, a_now, near + (far - near) * uu) if hug else _lens_d(subj, near + (far - near) * uu, lens)
        pos = _polar(a_now, dist, (low + (high - low) * uu) * s)
        tg = subj.T0 if aim == 1.0 else (subj.T0[0], subj.T0[1], subj.T0[2] * aim)
        return pos, tg, -bank * math.sin(math.pi * u), lens
    return _path(code, grid, subj, fps, fn, [(x, 'whip') for x in _hit_times(grid, steps)],
                 dict(pattern='pendulum', steps=steps, loop_bars=1, amp=round(A, 1)))


# ---------------------------------------------------------------------------------------------- the fisheye series
# Round 19. A fisheye camera (Blender: Camera type Panoramic, Fisheye Equisolid, 14.6 mm on the 36 mm sensor is a full-
# frame fisheye: 180 deg corner to corner). Panoramic cameras render in Cycles only; plan.info['camera'] says so and
# beatloop_blender.key_camera sets the camera up from it.
FISHEYE = dict(type='FISHEYE', lens=14.6, fov=180.0)
# looks for close fisheye set-ups: hug = gap to the subject's outline (x the standard distance), h in m, t the aim
FE_STD = dict(h=0.62, hug=0.16)
FE_LOW = dict(h=0.24, hug=0.12, t=(0.0, 0.0, 0.8))
FE_UP = dict(h=0.12, hug=0.1, t=(0.0, 0.0, 1.3))
FE_CORNER = dict(h=0.9, hug=0.08, t=(0.3, 0.0, 0.7))
FE_TOP = dict(h=3.1, d=0.22, t=(0.0, 0.0, 0.3))
FE_HIGH = dict(h=2.0, hug=0.14, t=(0.0, 0.0, 0.5))
FE_DUTCH = dict(h=0.5, hug=0.1, roll=14.0)
FE_SIDE = dict(h=1.2, hug=0.12)
FE_CUT_LOOKS = [FE_LOW, FE_HIGH, FE_UP, FE_CORNER, FE_SIDE, FE_DUTCH]


def fisheye_orbit(code, grid, subj, fps=FPS, energy=1.0, pace=0.5, speed=110.0, loop_bars=4, h=0.42, gap=0.3, lens=24.0,
                  drift=0.15, settle=0.8, p=2.4, lean=9.0, aim=0.9, ollie=None, ollie_gap=None, accent=1.0,
                  accent_pos=3):
    """Skate orbit (MF1): low and close round the subject with a fisheye, keeping the same small gap to its outline the
    whole way round (so it hugs the long sides and swings wide round the ends), lunging on every beat and holding
    between - freeze, then move on the beat - and leaning into each lunge like a skater.
    ollie (round 20, MF8): on beat 4 of every bar the camera jumps - up off the beat at full speed, over the top half way
    to the downbeat and back down to land on it (see _Hops) - `ollie` x the subject's height up, the gap opening to
    ollie_gap at the top; accent: the beat-4 lunge round is this much bigger (accent_pos: which beat)."""
    az_t, U, steps, k = _kick_orbit(grid, energy, pace, speed, loop_bars, drift, settle, p, accent, accent_pos=accent_pos)
    s = subj.scale
    tg = (subj.T0[0], subj.T0[1], subj.T0[2] * aim)
    HP = _Hops(grid, 3) if ollie else None
    top = subj.size[2]

    def fn(t):
        az = az_t(t)
        hop = HP(t) if HP is not None else 0.0
        g = gap + ((ollie_gap - gap) * hop if (HP is not None and ollie_gap is not None) else 0.0)
        z = h * s + (ollie * top * hop if HP is not None else 0.0)
        return _polar(az, _hug(subj, az, g), z), tg, -lean * U.K.env(t), lens
    hits = _merge_hits([(x, 'whip') for x in _hit_times(grid, steps)],
                       [(ta, 'jump') for ta, tb in _bar_beat_times(grid, 3)] if HP is not None else [])
    return _path(code, grid, subj, fps, fn, hits,
                 dict(pattern='fisheye_orbit', steps=steps, laps=k, loop_bars=loop_bars, ollie=ollie))


def top_spin(code, grid, subj, fps=FPS, energy=1.0, pace=0.5, turn_bars=4, above=0.24, tilt=20.0, drop=0.1, drift=0.1,
             settle=0.8, p=2.4, lens=24.0):
    """Top-down spin (MF4): high over the subject looking down with a fisheye, a little off its middle so the picture
    turns as the camera goes round: a whole turn every turn_bars bars in steps on every beat (freeze, then turn on the
    beat); it drops `drop` x the standard distance closer on each downbeat and lifts back on beat 3, both on the beat.
    above: how far over the subject's top (x the standard distance); tilt: how far off straight down (deg)."""
    steps = pick_steps(grid, feel(pace, energy))
    U = _BeatClock(grid, steps, drift, settle, p)
    per_beat = 360.0 / (4.0 * turn_bars)
    s = subj.scale
    top = subj.size[2]
    dk = []
    for b0, nb in grid.bars():
        dk.append((grid.time(b0), 1.0, 0.8 * (grid.time(b0 + 1) - grid.time(b0)), 2.4))
        k3 = min(2, nb - 1)
        dk.append((grid.time(b0 + k3), -1.0, 0.8 * (grid.time(b0 + k3 + 1) - grid.time(b0 + k3)), 2.4))
    V = _Kicks(_copies(grid, dk, True))
    v0 = V(grid.t0)
    tg = (subj.T0[0], subj.T0[1], 0.35 * top)

    def fn(t):
        y = max(0.0, min(1.0, V(t) - v0))
        H = top + (above - drop * y) * subj.d0
        r = (H - tg[2]) * math.tan(math.radians(tilt))
        return _polar(TH0 + per_beat * U(t), r, H), tg, 0.0, lens
    return _path(code, grid, subj, fps, fn, [(x, 'whip') for x in _hit_times(grid, steps)],
                 dict(pattern='top_spin', steps=steps, loop_bars=turn_bars))


# ---------------------------------------------------------------------------------------------- the catalogue recipes
PATTERNS = dict(snap_orbit=snap_orbit, whip_orbit=whip_orbit, beat_cuts=beat_cuts, ping_pong=ping_pong,
                cut_and_snap=cut_and_snap, low_close=low_close, float_lens=float_lens, tick_orbit=tick_orbit,
                tick_circle=tick_circle, slide=slide, phrase_move=phrase_move, sway=sway, slingshot=slingshot,
                barrel_orbit=barrel_orbit, spiral_dive=spiral_dive, yoyo=yoyo, sky_drop=sky_drop, pendulum=pendulum,
                bar_cut=bar_cut, fisheye_orbit=fisheye_orbit, top_spin=top_spin)

M240_3_LOOKS = [HIGH34, FLOOR, LONG, CLOSE, TOP, DUTCH, SIDE_HI, WIDE, FLOOR, DUTCH2, HIGH34, CLOSE, LONG, TOP]
M120_14_LOOKS = [HIGH34, FLOOR, LONG, CLOSE, OVER, DUTCH, HERO, SIDE_HI, DUTCH2, FLOOR, TOP, CLOSE, WIDE, LONG]
M60_3_LOOKS = [HIGH34, FLOOR, LONG, CLOSE, TOP, DUTCH]
M60_2_LOOKS = [FLOOR, DUTCH2]
M240_9_LOOKS = [HIGH34, FLOOR, DUTCH, CLOSE, OVER, LONG, HERO, DUTCH2, SIDE_HI, FLOOR, TOP, CLOSE, HIGH34]
MB5_LOOKS = [HERO, HIGH34, DUTCH, FLOOR, OVER, CLOSE, LONG, DUTCH2, SIDE_HI, FLOOR, TOP, CLOSE, WIDE, HERO]
MB7_LOOKS = [FLOOR, HIGH34, DUTCH, HERO, OVER, CLOSE, DUTCH2, LONG, SIDE_HI, TOP, WIDE]

# code -> pattern, its settings, lights. 'pace' is the shot's own time between hits (s); the best-of shots are your
# favourites, rebuilt from the beats: at their own tempo they are the shots you kept, at any other they keep their pace.
RECIPES = {
    # ------------------------------------------------------------------ the best of the music shots (no lights)
    # round 19: M240-3 and M240-9 keep the wide whips they had at 240 (scaled to the time between cuts), and M240-3
    # cuts on every beat down to 0.3 s (174 bpm cuts on every beat; 240 every second beat, as kept)
    'M240-3': dict(pattern='beat_cuts', looks=M240_3_LOOKS, whips='scaled', cut_gap=0.3),
    'M240-4': dict(pattern='whip_orbit', loop_bars=8),
    'M60-3': dict(pattern='beat_cuts', looks=M60_3_LOOKS, pace=1.0),
    'M60-2': dict(pattern='beat_cuts', looks=M60_2_LOOKS, pace=2.0, wmid=1.0 * 24),
    'M240-9': dict(pattern='ping_pong', looks=M240_9_LOOKS, whips='scaled', fill=False),
    'C15-10': dict(pattern='low_close', fast_rock='hop'),            # round 20: on quick songs a hop on every beat 4
    # ------------------------------------------------------------------ new in round 17: built for any tempo
    'MB2': dict(pattern='snap_orbit', height=('steps', 0.35, 3.0), lens=20.0, d=0.95),
    'MB3': dict(pattern='whip_orbit', weave=(0.72, 2.0, 1.0, 0.5)),
    'MB6': dict(pattern='low_close', h=0.5, d=0.62, lens=20.0, tilt=1.1, bob=0.22, fast_rock='hop'),  # dropped at 174
    # round 19: 1, 2, 3, cut; round 20: no whip into the cut (it holds, then cuts and whips off on beat 4), crisper kicks
    'MB7': dict(pattern='bar_cut', looks=MB7_LOOKS, out_whip=False, wmid=0.25 * 24, settle=0.7, p=2.5),
    # round 19: a cut on every beat, no merged step; round 20: on every beat up to 200 bpm (174 too, as M240-3)
    'MB8': dict(pattern='ping_pong', looks=MIX, plus=[OVER, HIGH34, TOP, DUTCH2], minus=[FLOOR, HERO, DUTCH],
                cyclic=True, cut_gap=0.3),
    # round 20: MB8 in half time on fast songs - a cut every second beat over about 143 bpm, nothing between (both kept)
    'MB8h': dict(pattern='ping_pong', looks=MIX, plus=[OVER, HIGH34, TOP, DUTCH2], minus=[FLOOR, HERO, DUTCH],
                 cyclic=True, cut_gap=0.42, fill=False),
    # ------------------------------------------------------------------ continuous, calm (MB11-MB14 dropped in round 17)
    'MB9': dict(pattern='float_lens'),
    'MB10': dict(pattern='tick_orbit'),
    'MB21': dict(pattern='tick_circle'),
    # ------------------------------------------------------------------ continuous, crazy
    'MB15': dict(pattern='slingshot'),
    # MB16 (the roll in four hits, then a level bar) dropped in round 20
    'MB16b': dict(pattern='barrel_orbit', roll_steps=8, roll_every=2),  # a step of the roll on every beat, always rolling
    'MB17': dict(pattern='spiral_dive'),
    'MB18': dict(pattern='yoyo'),
    'MB19': dict(pattern='sky_drop'),
    'MB20': dict(pattern='pendulum'),
    # ------------------------------------------------------------------ the fisheye series (round 19; Cycles)
    'MF1': dict(pattern='fisheye_orbit', camera=FISHEYE),
    'MF2': dict(pattern='beat_cuts', looks=FE_CUT_LOOKS, std=FE_STD, cut_gap=0.3, camera=FISHEYE),
    'MF3': dict(pattern='ping_pong', looks=FE_CUT_LOOKS, plus=[FE_HIGH, FE_CORNER, FE_SIDE], minus=[FE_UP, FE_LOW, FE_DUTCH],
                std=FE_STD, cyclic=True, cut_gap=0.3, camera=FISHEYE),
    'MF4': dict(pattern='top_spin', camera=FISHEYE),
    'MF5': dict(pattern='pendulum', az=0.0, amp=60.0, low=0.2, high=0.6, near=0.22, far=0.3, bank=10.0, hug=True,
                aim=1.2, lens=24.0, camera=FISHEYE),
    'MF6': dict(pattern='sky_drop', low=0.3, high_d=0.42, near=0.18, far=0.32, bank=18.0, hug=True, lens=24.0,
                jumps='4s', camera=FISHEYE),                            # round 20: the big jumps on the 4s
    # ------------------------------------------------------------------ round 20: more fisheye, big moves on the 4s
    # MF7 (a whole roll on every beat 4) dropped in round 20; MF7b, the roll in eight hits, stays
    'MF7b': dict(pattern='barrel_orbit', roll_steps=8, roll_every=2, hug=0.26, h=0.9, speed=110.0, lens=24.0,
                 camera=FISHEYE),
    'MF8': dict(pattern='fisheye_orbit', ollie=1.1, ollie_gap=0.35, accent=1.8, accent_pos=3, camera=FISHEYE),
    'MF9': dict(pattern='low_close', rock='4s', hug=0.12, h=0.25, tilt=1.0, bob=0.1, lens=24.0, camera=FISHEYE),
    'MF10': dict(pattern='spiral_dive', hug=0.14, low=0.3, over=0.3, tilt=25.0, accent=1.6, accent_pos=3, bank=20.0,
                 lens=24.0, camera=FISHEYE),
    'MF11': dict(pattern='slingshot', hug=(0.25, 0.14), h=1.0, dip=0.6, bank=24.0, lens=24.0, camera=FISHEYE),
    'MF12': dict(pattern='yoyo', hug=(0.08, 0.28), h_near=0.5, h_far_d=0.38, lens=24.0, camera=FISHEYE),
    'MF13': dict(pattern='tick_circle', hug=0.22, h=0.9, accent=2.0, accent_pos=3, loop_bars=4, lens=24.0,
                 camera=FISHEYE),
    'MF14': dict(pattern='snap_orbit', hug=(0.24, 0.12), height=('steps4', 0.3, 1.9), accent=1.6, lens=24.0,
                 camera=FISHEYE),
}

# the camera moves of three favourites that carried beat lights (M240-37, M120-19, M120-18): lights now belong to a
# separate tool, so they are not in the catalogue, but their cameras are kept here (the checks rebuild them exactly)
CAMERAS_ONLY = {
    'M240-37': dict(pattern='ping_pong', looks=FLAT, roll=16.0),
    'M120-19': dict(pattern='snap_orbit', h=1.2),
    'M120-18': dict(pattern='beat_cuts', looks=M120_14_LOOKS),
}


def section_frames(t_start, t_end, fps=FPS, first_frame=1, t_song=0.0):
    """Scene frames for a section of a song whose time t_song (s) is on scene frame first_frame: returns (frame_start,
    origin, frames) - the scene frame nearest the section's first downbeat, that frame's time, and how many frames the
    section runs (up to the frame before the one nearest t_end, where the next section starts). Pass origin and frames
    to build() and frame_start to beatloop_blender.key_camera, and every cut lands on the scene frame nearest its beat."""
    fs = first_frame + int(round((t_start - t_song) * fps))
    fe = first_frame + int(round((t_end - t_song) * fps))
    return fs, t_song + (fs - first_frame) / float(fps), max(1, fe - fs)


def build(code, grid, subject, fps=FPS, energy=1.0, origin=None, frames=None, **over):
    """Build catalogue shot `code` on the grid round the subject. origin / frames: see section_frames (default: plan
    frame 1 on the first beat, running to the last). Settings in `over` replace the recipe's."""
    if origin is not None or frames is not None:
        grid = copy.copy(grid)
        grid.origin, grid.nframes = origin, frames
    rc = dict(RECIPES[code] if code in RECIPES else CAMERAS_ONLY[code])
    rc.update(over)
    fn = PATTERNS[rc.pop('pattern')]
    cam = rc.pop('camera', None)
    plan = fn(code, grid, subject, fps=fps, energy=energy, **rc)
    if cam:
        plan.info['camera'] = dict(cam)
    return plan


def needs_cycles(code):
    """True for shots that need Cycles (the fisheye series: Blender's panoramic cameras render in Cycles only)."""
    rc = RECIPES.get(code) or CAMERAS_ONLY.get(code) or {}
    return bool(rc.get('camera'))


def natural_loop(code, bpm=None, grid=None):
    """Bars in one loop of a shot at a steady tempo: orbits and cut shots 4 (M240-4 8); the calm moves two moves (there
    and back); the slingshot four cycles (whole laps); the sky drop and the pendulum two."""
    g = grid or Grid.steady(bpm, bars=32)
    p = build(code, g, Subject((4.0, 1.6, 2.0), machine='BOX'))
    if 'loop_moves' in p.info:
        return sum(o for b, o in p.info['moves'][:p.info['loop_moves']]) / 4.0
    return float(p.info.get('loop_bars', 4))

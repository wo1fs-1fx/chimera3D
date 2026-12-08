# Chimera3D: helpers copied from Mixxer src/mixxer/bpmcams/__init__.py (Mixxer v56, commit d4673bf), GPL-3.0-or-later.
# Chimera3D: beats_for, key_times, view_quat, bpm_subject and make_grid are verbatim (lines 207-358 of that file,
# Chimera3D: between the two marker lines below; tests/test_cameras.py checks their md5). They had no bpy in them; the
# Chimera3D: only additions are engine() and the _SUBJ cache they use, which in Mixxer live higher up the same file.
"""Mixxer's BPM-camera glue that Chimera3D needs (no Blender): a camera block's beats from a beat list or a steady
tempo (beats_for), the key times with clean cuts under motion blur (key_times), a level-horizon camera quaternion with
the last key's up carried when looking straight down (view_quat), the engine's subject for a box (bpm_subject: the
reviewed framing, scale 1 for half-diagonals of 1.6-3.6 m) and the engine's grid (make_grid)."""
import math

_SUBJ = {}


def engine():
    """The engine (beatloop.py, the verbatim copy next to this file)."""
    from . import beatloop
    return beatloop


# ---- Chimera3D: verbatim from Mixxer bpmcams/__init__.py lines 207-358 (md5 3c98f8708883f6059de1c3ffff6ae5b5) ----
# ====================================================================================== the song's beats
def beats_for(bt, downs, bpb, t0, t1, steady=(0.0, 120.0)):
    """The song's beats for a camera from t0 to t1 (seconds on the song's clock): (beat times from its first beat at or
    after t0 to the beat that closes its last one: t1 when that is a beat, else the beat after it; the bar lines among
    them as plain ints counted from its first beat). bt: the song's beat times, downs: its bar lines (indices into
    bt, a tempo map's too); beats before the first or after the last go on at the nearest beat's length, with a bar
    line every bar's beats. Without beats (fewer than two): a steady grid, steady = (bar 1's downbeat time, bpm)."""
    import bisect
    bt = [float(x) for x in bt]
    q = max(1, int(bpb))
    tol = 1e-4
    t0, t1 = float(t0), float(t1)
    if len(bt) < 2:                                   # a steady grid (no beat list): its own beats
        beat0, bpm = float(steady[0]), max(float(steady[1]), 1.0)
        spb = 60.0 / bpm
        k0 = int(math.ceil((t0 - beat0) / spb - tol / spb))
        k1 = max(k0 + 1, int(math.ceil((t1 - beat0) / spb - tol / spb)))
        return [beat0 + k * spb for k in range(k0, k1 + 1)], [k - k0 for k in range(k0, k1) if k % q == 0]
    downs = sorted(set(int(x) for x in downs))
    d0, dn = bt[1] - bt[0], bt[-1] - bt[-2]
    n_pre = int(math.ceil((bt[0] - t0) / d0 + 1e-6)) if t0 < bt[0] - tol else 0
    n_post = int(math.ceil((t1 - bt[-1]) / dn + 1e-6)) + 1 if t1 > bt[-1] - tol else 0
    ext = [bt[0] - k * d0 for k in range(n_pre, 0, -1)] + bt + [bt[-1] + k * dn for k in range(1, n_post + 1)]
    marks = set(i + n_pre for i in downs)
    if downs:
        first, last = downs[0] + n_pre, downs[-1] + n_pre
        k = first - q
        while k >= 0:
            marks.add(k)
            k -= q
        step = max(1, (downs[-1] - downs[-2]) if len(downs) >= 2 else q)
        k = last + step
        while k < len(ext):
            marks.add(k)
            k += step
    else:
        marks |= set(range(0, len(ext), q))
    i0 = bisect.bisect_left(ext, t0 - tol)
    i1 = max(i0 + 1, bisect.bisect_left(ext, t1 - tol))
    i0, i1 = min(i0, len(ext) - 2), min(i1, len(ext) - 1)
    return ext[i0:i1 + 1], [i - i0 for i in sorted(marks) if i0 <= i < i1]


# ====================================================================================== keys
def key_times(cuts, F0b, Fa, Fb):
    """A BPM camera's keys on scene frames Fa..Fb (inside its own frames from F0b, its plan frame 1), as Mixxer's
    retime.section_keys: every half frame from a quarter frame before Fa to half a frame after Fb, plus a key a quarter
    frame after the last one before each cut; the old set-up's last key Constant, so with motion blur (Center or Start)
    no frame shows two set-ups. cuts: the plan's (plan frames). -> [(scene frame, plan frame to take the camera from,
    constant)]: a key between the old set-up's last key and its cut takes the new set-up as it starts (the cut
    frame's): the plan holds the old set-up up to the cut."""
    import bisect
    cs = sorted(int(c) + int(F0b) - 1 for c in cuts)
    cutset = set(cs)
    tau, const = [Fa - 0.25], [False]
    for F in range(int(Fa), int(Fb) + 1):
        tau += [float(F), F + 0.5]
        const += [False, False]
        last = F == Fb
        if last or (F + 1) in cutset:
            const[-1] = True
            if not last:
                tau.append(F + 0.75)
                const.append(False)
    out = []
    for t, c in zip(tau, const):
        pf = t - F0b + 1.0
        j = bisect.bisect_right(cs, t)
        if j < len(cs) and cs[j] - 0.5 < t < cs[j]:
            pf = cs[j] - F0b + 1.0
        out.append((float(t), float(pf), bool(c)))
    return out


def view_quat(look, roll, prev_up=None):
    """A camera looking along `look` with a level horizon, then turned `roll` degrees about its view; looking almost
    straight down it keeps the last key's level up (prev_up), as the lab's beatloop_blender.key_camera.
    -> ((w, x, y, z), its level up) in the frame `look` is given in."""
    def dot(a, b):
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    def cross(a, b):
        return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

    def unit(a):
        n = math.sqrt(dot(a, a))
        return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-12 else (0.0, 0.0, 0.0)

    def rej(a, d):                                    # a without its part along d
        k = dot(a, d)
        return (a[0] - d[0] * k, a[1] - d[1] * k, a[2] - d[2] * k)

    d = unit(look)
    if d == (0.0, 0.0, 0.0):
        d = (1.0, 0.0, 0.0)
    up0 = rej((0.0, 0.0, 1.0), d)
    if math.sqrt(dot(up0, up0)) < 0.25 and prev_up is not None:
        up0 = rej(tuple(prev_up), d)
    if math.sqrt(dot(up0, up0)) < 1e-6:               # straight down on the first key: up toward the front
        up0 = rej((1.0, 0.0, 0.0), d)
    up0 = unit(up0)
    right0 = cross(d, up0)
    ph = math.radians(float(roll))
    c, s = math.cos(ph), math.sin(ph)
    up = unit((up0[0] * c + right0[0] * s, up0[1] * c + right0[1] * s, up0[2] * c + right0[2] * s))
    r = unit(cross(d, up))
    b = (-d[0], -d[1], -d[2])                         # the camera looks down its -Z: columns right, up, -view
    m00, m01, m02 = r[0], up[0], b[0]
    m10, m11, m12 = r[1], up[1], b[1]
    m20, m21, m22 = r[2], up[2], b[2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        k = 0.5 / math.sqrt(tr + 1.0)
        q = (0.25 / k, (m21 - m12) * k, (m02 - m20) * k, (m10 - m01) * k)
    elif m00 > m11 and m00 > m22:
        k = 2.0 * math.sqrt(1.0 + m00 - m11 - m22)
        q = ((m21 - m12) / k, 0.25 * k, (m01 + m10) / k, (m02 + m20) / k)
    elif m11 > m22:
        k = 2.0 * math.sqrt(1.0 + m11 - m00 - m22)
        q = ((m02 - m20) / k, (m01 + m10) / k, 0.25 * k, (m12 + m21) / k)
    else:
        k = 2.0 * math.sqrt(1.0 + m22 - m00 - m11)
        q = ((m10 - m01) / k, (m02 + m20) / k, (m12 + m21) / k, 0.25 * k)
    if q[0] < 0.0:
        q = (-q[0], -q[1], -q[2], -q[3])
    return q, up0


# ====================================================================================== building
def bpm_subject(size):
    """The engine's subject for Mixxer's box (length along its front, width, height; m): framed as reviewed (scale 1)
    for a box like the review machines' (half the diagonal 1.6 to 3.6 m), grown from those ends outside it."""
    key = tuple(round(float(v), 4) for v in size)
    s = _SUBJ.get(key)
    if s is None:
        L, W, H = (max(float(v), 0.05) for v in key)
        R = 0.5 * math.sqrt(L * L + W * W + H * H)
        sc = R / 1.6 if R < 1.6 else R / 3.6 if R > 3.6 else 1.0
        s = engine().Subject((L, W, H), scale=sc)
        if len(_SUBJ) > 32:
            _SUBJ.clear()
        _SUBJ[key] = s
    return s


def make_grid(times, downs, bpb=4):
    """The engine's grid for a camera: beat times (s, on the song's clock; times[0] its first beat) and the bar lines
    among them as plain ints counted from its first beat (from_beats reads anything else as a time)."""
    BL = engine()
    return BL.Grid.from_beats([float(t) for t in times], downbeats=[int(d) for d in downs],
                              beats_per_bar=max(1, int(bpb)))

# ---- Chimera3D: end of the verbatim block ----

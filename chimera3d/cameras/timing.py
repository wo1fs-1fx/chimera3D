"""Beat timing for the camera moves: a beat clock from a bpm and the time of bar 1's downbeat (or from a beat list),
and a tempo / downbeat estimate for a WAV file (stdlib wave + numpy: a log spectral-flux onset envelope, its
autocorrelation with a tempo prior, then a fine bpm + phase search on the whole song).

Song time 0 is the scene's first frame. Bars are 4 beats unless a beat list says otherwise.

    clock = BeatClock.steady(128, offset=0.35)       # bar 1's downbeat at 0.35 s
    clock.bar_at_or_after(0.0) -> 0.35
    beat_grid(128, offset=0.35, bars=8) -> {'bpm', 'offset', 'beats': [...], 'downbeats': [...], 'seconds'}
    estimate_bpm('song.wav') -> {'bpm', 'offset', 'beats', 'downbeats', 'duration', 'strength', ...}
"""
from __future__ import annotations

import math
import os
import struct
import wave
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..scene import C3DError
from . import mixxer_helpers as MH

TOL = 1e-6
BPM_MIN, BPM_MAX = 30.0, 300.0


# ------------------------------------------------------------------------------------------------ the beat clock
class BeatClock:
    """A song's beats: steady (bpm and the time of a downbeat) or a beat list with its bar lines (indices into it).
    Beats before the first or after the last carry on at the nearest beat's length, with a bar line every bar's
    beats (Mixxer's beats_for rule), so any time range has beats."""

    def __init__(self, bpm: float = 120.0, offset: float = 0.0, times: Optional[Sequence[float]] = None,
                 downbeats: Optional[Sequence[int]] = None, bpb: int = 4):
        self.bpb = max(1, int(bpb))
        if times is not None and len(times) >= 2:
            t = np.asarray([float(x) for x in times], dtype=np.float64)
            t = t[np.isfinite(t)]
            t = np.unique(t)                                   # sorted, strictly rising
            if len(t) < 2:
                raise C3DError("a beat list needs at least two different times. Give --bpm instead")
            self.times = t
            if downbeats is None or len(downbeats) == 0:
                first = int(np.argmin(np.abs(t - float(offset)))) if offset else 0
                downbeats = list(range(first % self.bpb, len(t), self.bpb))
            self.downs = sorted({int(d) for d in downbeats if 0 <= int(d) < len(t)})
            if not self.downs:
                self.downs = list(range(0, len(t), self.bpb))
            self.bpm = 60.0 / float(np.median(np.diff(t)))
            self.offset = float(t[self.downs[0]])
            self.steady_grid = False
        else:
            self.bpm = float(min(BPM_MAX, max(BPM_MIN, float(bpm))))
            self.offset = float(offset)
            self.times = None
            self.downs = []
            self.steady_grid = True

    @classmethod
    def steady(cls, bpm: float, offset: float = 0.0, bpb: int = 4) -> "BeatClock":
        return cls(bpm=bpm, offset=offset, bpb=bpb)

    @classmethod
    def from_beats(cls, times: Sequence[float], downbeats: Optional[Sequence[int]] = None, bpb: int = 4,
                   offset: float = 0.0) -> "BeatClock":
        return cls(times=times, downbeats=downbeats, bpb=bpb, offset=offset)

    @classmethod
    def from_any(cls, beats, bpm: float = 120.0, offset: float = 0.0, bpb: int = 4) -> "BeatClock":
        """beats: None (steady bpm + offset), a list of beat times, or Mixxer's analysis 'beats' dict
        (beat_times, downbeats, beats_per_bar, beat0_index)."""
        if beats is None:
            return cls.steady(bpm, offset, bpb)
        if isinstance(beats, dict):
            bt = beats.get("beat_times") or beats.get("beats") or beats.get("times") or []
            q = int(beats.get("beats_per_bar") or beats.get("bpb") or bpb)
            downs = beats.get("downbeats")
            if not downs and beats.get("beat0_index") is not None:
                b0 = int(beats["beat0_index"])
                downs = list(range(b0 % q, len(bt), q))
            if len(bt) < 2:
                return cls.steady(float(beats.get("bpm") or bpm), float(beats.get("beat0_time") or offset), q)
            return cls.from_beats(bt, downs, q)
        return cls.from_beats(list(beats), None, bpb, offset)

    # ---- beats and bar lines in a window
    @property
    def spb(self) -> float:
        return 60.0 / self.bpm

    @property
    def bar_seconds(self) -> float:
        return self.spb * self.bpb

    def window(self, t0: float, t1: float) -> Tuple[np.ndarray, List[int]]:
        """Beat times covering [t0, t1] with a bar's margin each side, and which of them start bars."""
        t0, t1 = float(t0), float(max(t1, t0))
        q = self.bpb
        if self.steady_grid:
            spb = self.spb
            k0 = int(math.floor((t0 - self.offset) / spb)) - 2 * q
            k1 = int(math.ceil((t1 - self.offset) / spb)) + 2 * q
            ks = np.arange(k0, k1 + 1)
            return self.offset + ks * spb, [i for i, k in enumerate(ks) if k % q == 0]
        t = self.times
        d0, dn = t[1] - t[0], t[-1] - t[-2]
        n_pre = max(0, int(math.ceil((t[0] - t0) / d0)) + 2 * q) if t0 < t[0] + 2 * q * d0 else 0
        n_post = max(0, int(math.ceil((t1 - t[-1]) / dn)) + 2 * q) if t1 > t[-1] - 2 * q * dn else 0
        ext = np.concatenate([t[0] - d0 * np.arange(n_pre, 0, -1), t, t[-1] + dn * np.arange(1, n_post + 1)])
        marks = {d + n_pre for d in self.downs}
        first, last = self.downs[0] + n_pre, self.downs[-1] + n_pre
        k = first - q
        while k >= 0:
            marks.add(k)
            k -= q
        step = max(1, (self.downs[-1] - self.downs[-2]) if len(self.downs) >= 2 else q)
        k = last + step
        while k < len(ext):
            marks.add(k)
            k += step
        return ext, sorted(marks)

    def bar_lines(self, t0: float, t1: float) -> np.ndarray:
        ext, marks = self.window(t0, t1)
        bl = ext[marks]
        return bl[(bl >= t0 - 1e-6) & (bl <= t1 + 1e-6)]

    def bar_at_or_before(self, t: float) -> float:
        ext, marks = self.window(t - 2 * self.bar_seconds, t + 1e-6)
        bl = ext[marks]
        bl = bl[bl <= t + 1e-6]
        return float(bl[-1])

    def bar_at_or_after(self, t: float) -> float:
        ext, marks = self.window(t - 1e-6, t + 2 * self.bar_seconds)
        bl = ext[marks]
        bl = bl[bl >= t - 1e-6]
        return float(bl[0])

    def bars_after(self, t: float, n: int) -> float:
        """The time of the bar line n bars after the bar line at or after t."""
        start = self.bar_at_or_after(t)
        n = max(0, int(n))
        if n == 0:
            return start
        span = (n + 2) * self.bar_seconds * (1.0 if self.steady_grid else 2.0) + 1.0
        while True:
            bl = self.bar_lines(start - 1e-6, start + span)
            if len(bl) > n:
                return float(bl[n])
            span *= 2.0

    def beats_between(self, t0: float, t1: float) -> Tuple[List[float], List[int]]:
        """Mixxer's beats_for: the beats from the first at or after t0 to the one closing t1, and the bar lines among
        them as ints counted from the first (what make_grid wants)."""
        if self.steady_grid:
            return MH.beats_for([], [], self.bpb, t0, t1, steady=(self.offset, self.bpm))
        return MH.beats_for(list(self.times), list(self.downs), self.bpb, t0, t1)

    def beat_times(self, t0: float, t1: float) -> np.ndarray:
        ext, _ = self.window(t0, t1)
        return ext[(ext >= t0 - 1e-9) & (ext <= t1 + 1e-9)]

    def downbeat_times(self, t0: float, t1: float) -> np.ndarray:
        return self.bar_lines(t0, t1)

    def beats_since(self, t, ref: float) -> np.ndarray:
        """Fractional beats from time `ref` to time(s) t (negative before ref), counting the song's own beats."""
        t = np.asarray(t, dtype=np.float64)
        lo = min(float(t.min()), float(ref)) if t.size else float(ref)
        hi = max(float(t.max()), float(ref)) if t.size else float(ref)
        ext, _ = self.window(lo, hi)
        idx = np.arange(len(ext), dtype=np.float64)
        return np.interp(t, ext, idx) - float(np.interp(float(ref), ext, idx))

    def describe(self) -> str:
        if self.steady_grid:
            return f"{self.bpm:.4g} bpm, bar 1 at {self.offset:.3g}s"
        return f"{len(self.times)} beats (~{self.bpm:.4g} bpm)"

    def to_json(self) -> Dict:
        if self.steady_grid:
            return {"bpm": self.bpm, "offset_s": self.offset, "bpb": self.bpb}
        return {"beats": [round(float(x), 6) for x in self.times], "downbeats": list(self.downs), "bpb": self.bpb}

    @classmethod
    def from_json(cls, d: Dict) -> "BeatClock":
        if d.get("beats"):
            return cls.from_beats(d["beats"], d.get("downbeats"), int(d.get("bpb", 4)))
        return cls.steady(float(d.get("bpm", 120.0)), float(d.get("offset_s", 0.0)), int(d.get("bpb", 4)))


def beat_grid(bpm: float, offset: float = 0.0, bars: int = 8, bpb: int = 4, start: float = 0.0) -> Dict:
    """A steady beat grid from `start` (s): `bars` whole bars after the first downbeat at or after it (plus the pickup
    before that downbeat). -> {'bpm', 'offset' (first downbeat), 'beats': times, 'downbeats': indices, 'seconds'}"""
    clock = BeatClock.steady(bpm, offset, bpb)
    first = clock.bar_at_or_after(start)
    end = clock.bars_after(first, bars)
    bt = clock.beat_times(start, end)
    downs = [i for i, t in enumerate(bt) if abs(((t - clock.offset) / clock.spb) % bpb) < 1e-6
             or abs(((t - clock.offset) / clock.spb) % bpb - bpb) < 1e-6]
    return {"bpm": clock.bpm, "offset": first, "beats": [float(x) for x in bt], "downbeats": downs,
            "bar_seconds": clock.bar_seconds, "seconds": end - start}


# ------------------------------------------------------------------------------------------------ reading WAV files
def _riff_chunks(path: str):
    """(fmt dict, data offset, data size) from a RIFF/WAVE file, for the formats `wave` refuses (float, extensible)."""
    with open(path, "rb") as fh:
        head = fh.read(12)
        if len(head) < 12 or head[:4] not in (b"RIFF", b"RF64") or head[8:12] != b"WAVE":
            raise C3DError(f"{os.path.basename(path)} is not a WAV file. Convert it first "
                           f"(e.g. ffmpeg -i song.mp3 song.wav)")
        fmt, data = None, None
        while True:
            hdr = fh.read(8)
            if len(hdr) < 8:
                break
            cid, size = hdr[:4], struct.unpack("<I", hdr[4:])[0]
            if cid == b"fmt ":
                raw = fh.read(size)
                if len(raw) < 16:
                    raise C3DError(f"{os.path.basename(path)}: broken WAV header (its format block is too short). "
                                   f"Save it again as a 16-bit PCM WAV")
                tag, ch, sr, _br, _ba, bits = struct.unpack("<HHIIHH", raw[:16])
                if tag == 0xFFFE and len(raw) >= 26:
                    tag = struct.unpack("<H", raw[24:26])[0]
                fmt = {"tag": tag, "channels": ch, "rate": sr, "bits": bits}
            elif cid == b"data":
                data = (fh.tell(), size)
                fh.seek(size + (size & 1), 1)
            else:
                fh.seek(size + (size & 1), 1)
        if fmt is None or data is None:
            raise C3DError(f"{os.path.basename(path)}: no audio found in the WAV file")
        file_size = os.fstat(fh.fileno()).st_size
    off, size = data
    size = min(size, max(0, file_size - off))
    return fmt, off, size


def _decode(raw: np.ndarray, kind: str, bits: int) -> np.ndarray:
    if kind == "float":
        return raw.astype(np.float32)
    if bits == 8:
        return (raw.astype(np.float32) - 128.0) / 128.0
    if bits == 16:
        return raw.astype(np.float32) / 32768.0
    if bits == 24:
        b = raw.reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        return v.astype(np.float32) / float(1 << 23)
    return raw.astype(np.float32) / float(1 << 31)


def read_wav(path: str, target_rate: int = 11025, max_seconds: float = 1800.0) -> Tuple[np.ndarray, float, float]:
    """A WAV file as mono float32 at about target_rate (box-filter decimation, read in chunks so long songs stay
    small). PCM 8/16/24/32-bit and float 32/64, any channel count. -> (samples, rate, duration_s)."""
    if not os.path.exists(path):
        raise C3DError(f"song file not found: {path}. Give the path to a .wav file")
    try:
        with wave.open(path, "rb") as w:
            ch, width, sr, nfr = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            kind, bits = "int", 8 * width
            return _read_frames(lambda n, _w=w: _w.readframes(n), ch, bits, kind, sr, nfr, target_rate, max_seconds)
    except (wave.Error, EOFError):
        pass
    fmt, off, size = _riff_chunks(path)
    tag, ch, sr, bits = fmt["tag"], max(1, fmt["channels"]), fmt["rate"], fmt["bits"]
    if tag == 3 and bits in (32, 64):
        kind = "float"
    elif tag == 1 and bits in (8, 16, 24, 32):
        kind = "int"
    else:
        raise C3DError(f"{os.path.basename(path)}: unsupported WAV encoding (format {tag}, {bits} bit). "
                       f"Save it as 16-bit PCM WAV")
    if sr <= 0:
        raise C3DError(f"{os.path.basename(path)}: bad sample rate {sr}")
    frame_bytes = ch * bits // 8
    nfr = size // frame_bytes
    with open(path, "rb") as fh:
        fh.seek(off)
        return _read_frames(lambda n, _f=fh: _f.read(n * frame_bytes), ch, bits, kind, sr, nfr, target_rate,
                            max_seconds)


def _read_frames(read, ch, bits, kind, sr, nfr, target_rate, max_seconds):
    if sr <= 0 or ch <= 0:
        raise C3DError("bad WAV header (no channels or sample rate)")
    f = max(1, int(round(sr / float(target_rate))))
    nfr = min(int(nfr), int(max_seconds * sr))
    chunk = f * max(1, (1 << 20) // f)                 # frames per read, a multiple of the decimation factor
    if kind == "float":
        dtype = np.float32 if bits == 32 else np.float64
    else:
        dtype = {8: np.uint8, 16: np.int16, 24: np.uint8, 32: np.int32}[bits]
    out = []
    got = 0
    while got < nfr:
        n = min(chunk, nfr - got)
        buf = read(n)
        if not buf:
            break
        usable = (len(buf) // (ch * bits // 8)) * (ch * bits // 8)
        raw = np.frombuffer(buf[:usable], dtype=dtype)
        x = _decode(raw, kind, bits)
        frames = len(x) // ch
        x = x[:frames * ch].reshape(frames, ch).mean(axis=1)
        m = (len(x) // f) * f
        if m:
            out.append(x[:m].reshape(-1, f).mean(axis=1).astype(np.float32))
        got += frames
        if frames < n:
            break
    y = np.concatenate(out) if out else np.zeros(0, np.float32)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    return y, sr / float(f), got / float(sr)


# ------------------------------------------------------------------------------------------------ onsets and tempo
N_FFT, HOP = 1024, 128
BANDS = (0.0, 150.0, 600.0, 3000.0, 6000.0)       # kick | bass and toms | snare body | hats and snare noise (Hz)
LATENCY = 0.021        # s: a log-flux peak leads the hit by about this much (measured on drum hits, 1024/128 at 11 kHz)
TEMPO_PRIOR = (130.0, 0.6)                        # bpm and octave width the tempo choice leans toward


def onset_envelope(x: np.ndarray, rate: float, n_fft: int = N_FFT, hop: int = HOP):
    """Log spectral flux in four bands (kick, bass, snare, hats) and the kick band's power, at rate/hop frames a
    second, read in blocks so a long song stays small. The signal gets n_fft of silence in front, so a hit right at
    0 s counts. -> ((4, frames) band fluxes, (frames,) low-band power, envelope rate, time of frame 0's centre)."""
    x = np.asarray(x, dtype=np.float32)
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if len(x) else 0.0
    t0 = (0.5 * n_fft - n_fft) / rate
    if rms < 1e-7:
        return np.zeros((len(BANDS) - 1, 0), np.float32), np.zeros(0, np.float32), rate / hop, t0
    x = np.concatenate([np.zeros(n_fft, np.float32), x * (0.1 / rms), np.zeros(n_fft, np.float32)])
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    win = np.hanning(n_fft).astype(np.float32)
    fb = np.fft.rfftfreq(n_fft, 1.0 / rate)
    sel = [(fb >= lo) & (fb < hi) for lo, hi in zip(BANDS[:-1], BANDS[1:])]
    out = np.zeros((len(sel), len(frames)), np.float32)
    power = np.zeros(len(frames), np.float32)
    prev = None
    step = 2048
    for a in range(0, len(frames), step):
        S = np.abs(np.fft.rfft(frames[a:a + step] * win, axis=1)).astype(np.float32)
        power[a:a + len(S)] = (S[:, sel[0]] ** 2).sum(axis=1)
        L = np.log1p(100.0 * S)
        if prev is None:
            prev = L[:1]
        D = np.diff(np.concatenate([prev, L], axis=0), axis=0)
        np.maximum(D, 0.0, out=D)
        for j, m in enumerate(sel):
            out[j, a:a + len(L)] = D[:, m].sum(axis=1)
        prev = L[-1:]
    return out, power, rate / hop, t0


def _detrend(e: np.ndarray, width: int) -> np.ndarray:
    """e minus its moving average (width frames), half-wave rectified, unit std."""
    if len(e) == 0:
        return np.asarray(e, dtype=np.float64)
    k = max(1, int(width))
    c = np.cumsum(np.concatenate([[0.0], np.asarray(e, dtype=np.float64)]))
    lo = np.clip(np.arange(len(e)) - k // 2, 0, len(e))
    hi = np.clip(np.arange(len(e)) + k // 2 + 1, 0, len(e))
    avg = (c[hi] - c[lo]) / np.maximum(hi - lo, 1)
    d = np.maximum(e - avg, 0.0)
    sd = float(d.std())
    return d / sd if sd > 1e-12 else d


def _smooth(e: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    r = max(1, int(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return np.convolve(e, k / k.sum(), mode="same")


def _comb(env: np.ndarray, rate: float, bpm: float, phases: np.ndarray) -> np.ndarray:
    """Mean envelope on a beat grid of `bpm` starting at each phase (frames). -> one score per phase."""
    P = 60.0 * rate / bpm
    nk = int((len(env) - 2 - float(np.max(phases))) / P)
    if nk < 2:
        return np.zeros(len(phases))
    pos = phases[:, None] + np.arange(nk)[None, :] * P
    i0 = np.floor(pos).astype(np.int64)
    fr = pos - i0
    return (env[i0] * (1.0 - fr) + env[i0 + 1] * fr).mean(axis=1)


def _best_phase(env, rate, bpm, step=1.0, around=None, span=None):
    P = 60.0 * rate / bpm
    if around is None:
        ph = np.arange(0.0, P, step)
    else:
        ph = np.mod(np.arange(around - span, around + span + 1e-9, step), P)
    sc = _comb(env, rate, bpm, ph)
    i = int(np.argmax(sc))
    return float(ph[i]), float(sc[i])


def _tempo(env: np.ndarray, er: float, lo_b: float, hi_b: float) -> float:
    """The tempo from the envelope's autocorrelation (a beat and two beats apart), leaning toward TEMPO_PRIOR."""
    e = env - env.mean()
    n = len(e)
    ac = np.fft.irfft(np.abs(np.fft.rfft(e, 2 * n)) ** 2)[:n]
    ac = ac / (ac[0] + 1e-12)
    cand = np.arange(lo_b, hi_b + 1e-9, 0.05)
    lag = 60.0 * er / cand
    ok = 2 * lag < n - 1
    a1 = np.interp(lag, np.arange(n), ac)
    a2 = np.interp(np.minimum(2 * lag, n - 1), np.arange(n), ac)
    c0, width = TEMPO_PRIOR
    prior = np.exp(-0.5 * (np.log2(cand / c0) / width) ** 2)
    score = np.where(ok, (np.maximum(a1, 0.0) + 0.5 * np.maximum(a2, 0.0)) * prior, -1.0)
    return float(cand[int(np.argmax(score))])


def estimate_bpm(wav_path: str, bpm_range: Tuple[float, float] = (60.0, 200.0), bpm: Optional[float] = None,
                 bpb: int = 4) -> Dict:
    """Tempo, beat phase and downbeat of a WAV file (a steady grid; a song that changes tempo gets its average).
    bpm: a known tempo (only the phase and downbeat are searched). -> {'bpm', 'offset' (first downbeat at or after
    0 s), 'beat_offset' (first beat), 'beats' (times), 'downbeats' (indices into beats), 'duration', 'strength'
    (how clearly the grid stands out: under about 2 is weak), 'hit_rate' (the share of its beats that land on an
    onset), 'alt_bpm' (the tempo an octave away worth trying)}"""
    x, rate, duration = read_wav(wav_path)
    if duration < 2.0:
        raise C3DError(f"{os.path.basename(wav_path)} is only {duration:.1f}s long; need a few seconds of music "
                       f"to find the beat. Give --bpm instead")
    bands, power, er, t0 = onset_envelope(x, rate)
    if bands.shape[1] == 0 or float(bands.max()) <= 0:
        raise C3DError(f"no beats found in {os.path.basename(wav_path)} (silent?). Give the tempo with --bpm")
    w = int(0.5 * er)
    norm = [_detrend(b, w) for b in bands]
    env = _smooth(sum(norm), 1.0)
    kick = _smooth(norm[0], 1.5)
    snare = _smooth(norm[2] + norm[3], 1.5)
    low_e = np.log1p(power / (float(np.median(power)) + 1e-12))
    low_e = (low_e - low_e.mean()) / (low_e.std() + 1e-12)
    lo_b, hi_b = float(min(bpm_range)), float(max(bpm_range))
    if bpm is None:
        b0 = _tempo(env, er, lo_b, hi_b)
        best = (-1.0, b0, 0.0)                          # fine search: +-1.5 % in 0.05 bpm, then 0.005 round the best
        for b in np.arange(b0 * 0.985, b0 * 1.015, 0.05):
            ph, sc = _best_phase(env, er, float(b))
            if sc > best[0]:
                best = (sc, float(b), ph)
        for b in np.arange(best[1] - 0.06, best[1] + 0.06, 0.005):
            ph, sc = _best_phase(env, er, float(b), 0.25, best[2], 3.0)
            if sc > best[0]:
                best = (sc, float(b), ph)
        sc, bpm_f, phase = best
        whole = float(round(bpm_f))                     # most music is made at a whole bpm
        if abs(whole - bpm_f) <= 0.15:
            ph_w, sc_w = _best_phase(env, er, whole, 0.25)
            if sc_w >= 0.98 * sc:
                bpm_f, phase, sc = whole, ph_w, sc_w
    else:
        bpm_f = float(min(BPM_MAX, max(BPM_MIN, float(bpm))))
        phase, sc = _best_phase(env, er, bpm_f, 0.25)
    spb = 60.0 / bpm_f
    t_first = (t0 + phase / er + LATENCY) % spb
    if t_first > spb - 0.03:                            # a beat right on 0 s (or a hair before it): keep it
        t_first -= spb
    beats = np.arange(t_first, duration + 1e-9, spb)
    if len(beats) < 2:
        beats = np.array([t_first, t_first + spb])
    # the downbeat: the beat of the bar with the most kick and bass, and the least snare (the backbeat)
    idx = np.clip(np.round((beats - LATENCY - t0) * er).astype(np.int64), 0, len(env) - 1)
    near = np.clip(idx[:, None] + np.arange(int(0.08 * er) + 1)[None, :], 0, len(env) - 1)
    bass = low_e[near].max(axis=1)                     # the kick band's power just after each beat
    q = max(1, int(bpb))
    scores = [float(kick[idx[m::q]].mean() + bass[m::q].mean() - 0.6 * snare[idx[m::q]].mean())
              if len(idx[m::q]) else -1e9 for m in range(q)]
    m = int(np.argmax(scores))
    downs = list(range(m, len(beats), q))
    # how clearly the grid stands out: its comb score against the envelope's mean, times how many of its beats land
    # on an onset (a lone hit, a hum or a DC step can score high on the comb, but their grids miss nearly every beat)
    near2 = np.clip(idx[:, None] + np.arange(-2, 3)[None, :], 0, len(env) - 1)
    hit_rate = float(np.mean(env[near2].max(axis=1) > float(np.median(env)) + float(env.std())))
    strength = float(sc / (env.mean() + 1e-9)) * min(1.0, (hit_rate / 0.5) ** 2)
    alt = bpm_f * 2 if bpm_f < 100 else (bpm_f / 2 if bpm_f > 150 else None)
    return {"bpm": round(bpm_f, 3), "offset": float(beats[m]), "beat_offset": float(beats[0]),
            "beats": [round(float(b), 5) for b in beats], "downbeats": downs, "duration": round(duration, 3),
            "strength": round(strength, 2), "hit_rate": round(hit_rate, 2), "alt_bpm": round(alt, 3) if alt else None}

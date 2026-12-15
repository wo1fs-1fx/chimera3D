#!/usr/bin/env python3
"""Score Chimera3D's agent loop (chimera3d/agent.py) on real local models.

    .venv/bin/python tools/eval_agent.py                          # hydra:1.0 then qwen3.5:2b, every task
    .venv/bin/python tools/eval_agent.py --models qwen3.5:2b --tasks logo-neon,recolor-red
    .venv/bin/python tools/eval_agent.py --label after --report docs/agent-eval.md
    .venv/bin/python tools/eval_agent.py --report-only --report docs/agent-eval.md

Each task (tests/agent_tasks.json) gets its own folder with a fresh data folder: the setup lines build
the scene (and files), the agent runs the request there (cwd = the task folder), then machine checks
read the saved scene and the files. One model at a time; each model is unloaded at the end.

Results go to <results>/<label>__<model>.json (default <data>/scratch/agent-eval); --report writes the
markdown summary of every label found there (pass rates, per-task table, common failure modes).
"""
from __future__ import annotations

import argparse
import colorsys
import glob
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from chimera3d import agent as A  # noqa: E402
from chimera3d import config  # noqa: E402
from chimera3d.cli import Session, load_commands, run_lines  # noqa: E402
from chimera3d.scene import Scene, linear_to_srgb  # noqa: E402

TASKS = os.path.join(ROOT, "tests", "agent_tasks.json")
ASSETS = os.environ.get("CHIMERA3D_TEST_ASSETS", "/Volumes/Extreme SSD/Chimera3D_SSD/test_assets")
MODELS = ["hydra:1.0", "qwen3.5:2b"]


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------

def _find(sc: Scene, ref: str, kinds=None):
    """An object by name (any case), '@text' = the text object, '@mesh' / '@points' = the only (or biggest)
    one of that kind, or a name prefix when only one object starts with it."""
    objs = [o for o in sc.objects.values() if not kinds or o.kind in kinds]
    if ref == "@text":
        hits = [o for o in objs if isinstance(o.meta, dict) and "text" in o.meta]
        return hits[-1] if hits else None
    if ref.startswith("@"):
        kind = ref[1:]
        hits = [o for o in objs if o.kind == kind and o.data is not None]
        if not hits:
            return None
        size = {"mesh": lambda o: o.data.n_faces, "points": lambda o: o.data.n_points,
                "splats": lambda o: o.data.n_splats}.get(kind, lambda o: 0)
        return max(hits, key=size)
    low = {o.name.lower(): o for o in objs}
    if ref.lower() in low:
        return low[ref.lower()]
    pre = [o for o in objs if o.name.lower().startswith(ref.lower())]
    return pre[0] if len(pre) == 1 else None


def _rgb_of(sc: Scene, o) -> Optional[Tuple[float, float, float]]:
    """The sRGB colour an object shows: its material colour (x the mean vertex colour when it multiplies),
    or its mean vertex colour."""
    lin = None
    mat = sc.materials.get(o.materials[0]) if o.materials else None
    vc = None
    if o.kind == "mesh" and o.data is not None and o.data.colors is not None and len(o.data.colors):
        vc = np.asarray(o.data.colors, dtype=np.float64)[:, :3].mean(axis=0)
    if mat is not None:
        lin = np.asarray(mat.color[:3], dtype=np.float64)
        if mat.use_vertex_colors and vc is not None:
            lin = lin * vc
        if mat.emission_strength and np.asarray(mat.emission).max() > 0 and mat.preset in ("neon", "emissive"):
            lin = np.asarray(mat.emission, dtype=np.float64)
    elif vc is not None:
        lin = vc
    if lin is None:
        return None
    s = linear_to_srgb(np.clip(lin, 0, None))
    return float(s[0]), float(s[1]), float(s[2])


def _hsv(rgb):
    h, s, v = colorsys.rgb_to_hsv(*[min(max(x, 0.0), 1.0) for x in rgb])
    return h * 360.0, s, v


def _hue_ok(h: float, want: float, tol: float) -> bool:
    d = abs((h - want + 180.0) % 360.0 - 180.0)
    return d <= tol


def _open_edges(mesh) -> int:
    """Border edges, with vertices at the same place counted as one (a UV seam is no hole)."""
    from chimera3d import mesh_utils as mu
    f = np.asarray(mesh.faces, dtype=np.int64)
    if not len(f):
        return 0
    ids, _ = mu.topo_ids(mesh.positions)
    f = np.asarray(ids, dtype=np.int64)[f]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e.sort(axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int((counts == 1).sum())


def _signed_volume(sc: Scene, o) -> float:
    m = o.data
    p = sc.world_positions64(o)
    f = np.asarray(m.faces, dtype=np.int64)
    if p is None or not len(f):
        return 0.0
    a, b, c = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def check(one: Dict[str, Any], sc: Scene, folder: str) -> Tuple[bool, str]:
    """One machine check -> (passed, what was found)."""
    kind = next(iter(one))
    v = one[kind]
    if kind == "file":
        hits = sorted(glob.glob(os.path.join(folder, v), recursive=True))
        hits = [h for h in hits if not os.path.basename(h).startswith("._")]
        if not hits:
            return False, f"no file {v}"
        mx = one.get("max_bytes")
        if mx is not None:
            small = [h for h in hits if os.path.getsize(h) <= mx]
            if not small:
                return False, f"{os.path.basename(hits[0])} is {os.path.getsize(hits[0]):,} bytes (max {mx:,})"
        return True, os.path.basename(hits[0])
    if kind == "count":
        n = sum(1 for o in sc.objects.values() if o.kind == v)
        ok = one.get("min", 0) <= n <= one.get("max", 10 ** 9)
        return ok, f"{n} {v} objects"
    if kind == "world":
        col = sc.world.get("color") if isinstance(sc.world, dict) else None
        if not col:
            return False, "no world colour"
        h, s, val = _hsv(linear_to_srgb(np.asarray(col[:3], dtype=np.float64)))
        ok = _hue_ok(h, one["hue"], one.get("tol", 30)) and s >= one.get("min_sat", 0) and \
            val <= one.get("max_value", 1.0)
        return ok, f"world hue {h:.0f} sat {s:.2f} value {val:.2f}"
    if kind == "camanim":
        cams = [o for o in sc.objects.values() if o.kind == "camera" and o.data is not None and o.data.anim]
        if not cams:
            return False, "no camera move"
        p = cams[-1].data.anim.params or {}
        got = f"{p.get('preset')} ({p.get('code')}) {p.get('bpm')} bpm {p.get('bars')} bars " \
              f"{cams[-1].data.anim.n_frames} frames {p.get('motion')}"
        if "preset" in one and str(p.get("preset")) not in one["preset"] and str(p.get("code")) not in one["preset"]:
            return False, got
        if "bpm" in one and abs(float(p.get("bpm") or 0) - one["bpm"]) > 0.5:
            return False, got
        if "bars" in one and int(p.get("bars") or 0) != one["bars"]:
            return False, got
        if "frames" in one and abs(cams[-1].data.anim.n_frames - one["frames"]) > one.get("frames_tol", 0):
            return False, got
        if "motion" in one and p.get("motion") not in one["motion"]:
            return False, got
        return True, got
    if kind == "light":                       # {"light": "spot", "above": "statue"}: a light of that kind (higher)
        lights = [o for o in sc.objects.values() if o.kind == "light" and o.data is not None]
        hits = [o for o in lights if o.data.kind == v]
        top = None
        if one.get("above"):
            ref = _find(sc, str(one["above"]))
            b = sc.bounds(ref) if ref is not None else None
            if b is None:
                return False, f"no object {one['above']}"
            top = float(b[1][2])
            hits = [o for o in hits if float(sc.world_matrix(o)[2, 3]) > top]
        got = ", ".join(f"{o.name} ({o.data.kind}, z={float(sc.world_matrix(o)[2, 3]):.2f})" for o in lights)
        return bool(hits), (got or "no lights") + (f"; top of {one['above']} z={top:.2f}" if top is not None else "")
    if kind == "light_side":                  # {"light_side": "left", "warm": true}: a light on that side (warm)
        lights = [o for o in sc.objects.values() if o.kind == "light" and o.data is not None]
        axis, sign = {"left": (0, -1), "right": (0, 1), "front": (1, -1), "back": (1, 1)}[str(v)]
        hits = [o for o in lights if sign * float(sc.world_matrix(o)[axis, 3]) > 0.2]
        if one.get("warm"):
            hits = [o for o in hits if float(o.data.color[0]) > 1.4 * float(o.data.color[2])]
        got = ", ".join(f"{o.name} ({o.data.kind} at {', '.join(f'{x:.1f}' for x in sc.world_matrix(o)[:3, 3])}, "
                        f"rgb {', '.join(f'{x:.2f}' for x in o.data.color[:3])})" for o in lights)
        return bool(hits), got or "no lights"
    if kind == "text":
        texts = [o for o in sc.objects.values() if isinstance(o.meta, dict) and "text" in o.meta]
        words = [str(o.meta["text"].get("words", "")) for o in texts]
        want = str(v).replace("\n", "|").upper()
        ok = any(w.replace("\n", "|").upper().strip() == want for w in words)
        return ok, f"texts: {words}"
    o = _find(sc, str(v)) if isinstance(v, str) else None
    if o is None:
        return False, f"no object {v}"
    if kind == "tris":
        n = o.data.n_faces if o.kind == "mesh" else -1
        return one.get("min", 0) <= n <= one.get("max", 10 ** 9), f"{o.name} {n:,} tris"
    if kind == "verts":
        n = o.data.n_verts if o.kind == "mesh" else -1
        return one.get("min", 0) <= n <= one.get("max", 10 ** 9), f"{o.name} {n:,} verts"
    if kind == "points":
        n = o.data.n_points if o.kind == "points" else -1
        return one.get("min", 0) <= n <= one.get("max", 10 ** 9), f"{o.name} {n:,} points"
    b = sc.bounds(o)
    if kind in ("size", "upright", "center_xy", "bottom"):
        if b is None:
            return False, f"{o.name} has no geometry"
        d = b[1] - b[0]
        if kind == "size":
            ax = one.get("axis", "longest")
            got = float(d.max()) if ax == "longest" else float(d["xyz".index(ax)])
            ok = abs(got - one["value"]) <= one.get("tol", 0.03) * one["value"]
            return ok, f"{o.name} {ax} {got:.3f} m (size {d[0]:.2f}x{d[1]:.2f}x{d[2]:.2f})"
        if kind == "upright":
            ok = d[2] >= one.get("min_height", 0) and d[2] >= d[0] and d[2] >= d[1]
            return ok, f"{o.name} size {d[0]:.2f}x{d[1]:.2f}x{d[2]:.2f}"
        if kind == "center_xy":
            c = (b[0] + b[1]) / 2
            ok = abs(c[0]) <= one.get("tol", 0.05) and abs(c[1]) <= one.get("tol", 0.05)
            return ok, f"{o.name} centre {c[0]:.3f},{c[1]:.3f}"
        if kind == "bottom":
            ok = abs(b[0][2] - one["value"]) <= one.get("tol", 0.02)
            return ok, f"{o.name} bottom z={b[0][2]:.3f}"
    if kind == "tip_up":
        p = sc.world_positions64(o)
        lo, hi = p[:, 2].min(), p[:, 2].max()
        share = float((p[:, 2].mean() - lo) / max(hi - lo, 1e-9))
        return share < 0.5, f"{o.name} vertex mean at {share:.2f} of its height (base low = upright)"
    if kind == "material":
        mat = sc.materials.get(o.materials[0]) if o.materials else None
        if mat is None:
            return False, f"{o.name} has no material"
        return mat.preset in one["preset"], f"{o.name} material {mat.preset}"
    if kind == "hue":
        rgb = _rgb_of(sc, o)
        if rgb is None:
            return False, f"{o.name} has no colour"
        h, s, val = _hsv(rgb)
        ok = _hue_ok(h, one["value"], one.get("tol", 25)) and s >= one.get("min_sat", 0)
        return ok, f"{o.name} hue {h:.0f} sat {s:.2f}"
    if kind == "white":
        rgb = _rgb_of(sc, o)
        if rgb is None:
            return False, f"{o.name} has no colour"
        h, s, val = _hsv(rgb)
        return s <= 0.15 and val >= 0.8, f"{o.name} sat {s:.2f} value {val:.2f}"
    if kind == "grey":                        # {"grey": "rock", "max_value": 0.4}: a grey (dark when max_value < 0.5)
        rgb = _rgb_of(sc, o)
        if rgb is None:
            return False, f"{o.name} has no colour"
        h, s, val = _hsv(rgb)
        return s <= 0.15 and val <= one.get("max_value", 1.0), f"{o.name} sat {s:.2f} value {val:.2f}"
    if kind == "text_size":
        t = (o.meta or {}).get("text", {})
        sz = float(t.get("size", 0)) * float(np.mean(np.abs(o.scale)))
        if b is not None and not t:
            sz = float((b[1] - b[0])[2])
        return abs(sz - one["value"]) <= one.get("tol", 0.05) * one["value"] * 2 or \
            abs(sz - one["value"]) <= one.get("tol", 0.05), f"{o.name} letter height {sz:.3f}"
    if kind == "open_edges":
        n = _open_edges(o.data) if o.kind == "mesh" else -1
        return 0 <= n <= one.get("max", 0), f"{o.name} {n} open edges"
    if kind == "outward":
        vol = _signed_volume(sc, o)
        return vol > 0, f"{o.name} signed volume {vol:.4f}"
    if kind == "flat":
        return o.kind == "mesh" and not o.data.smooth, f"{o.name} {'smooth' if o.data.smooth else 'flat'}"
    if kind == "parts":
        parts = [x for x in sc.objects.values() if x.kind == "mesh" and x.name.lower().startswith(str(v).lower())]
        if len(parts) == 1 and parts[0].data is not None:              # one joined object: count loose parts
            from chimera3d import mesh_utils as mu
            try:
                n = int(mu.loose_parts(parts[0].data.positions, parts[0].data.faces)[1])
            except Exception:  # noqa: BLE001
                n = 1
        else:
            n = len(parts)
        return n >= one.get("min", 1), f"{n} parts named {v}*"
    if kind == "spacing":
        parts = [x for x in sc.objects.values() if x.kind == "mesh" and x.name.lower().startswith(str(v).lower())]
        cs = []
        for x in parts:
            bb = sc.bounds(x)
            if bb is not None:
                cs.append((bb[0] + bb[1]) / 2)
        if len(cs) < 2:
            return False, "fewer than 2 parts"
        cs = np.array(cs)
        ax = int(np.argmax(cs.max(axis=0) - cs.min(axis=0)))
        xs = np.sort(cs[:, ax])
        gaps = np.diff(xs)
        ok = bool(np.all(np.abs(gaps - one["value"]) <= one.get("tol", 0.1)))
        return ok, f"gaps {', '.join(f'{g:.2f}' for g in gaps)}"
    if kind == "gradient":
        m = o.data
        if o.kind != "mesh" or m.colors is None:
            return False, f"{o.name} has no vertex colours"
        p = sc.world_positions64(o)
        z = p[:, 2]
        lo, hi = z.min(), z.max()
        bot = np.asarray(m.colors[z <= lo + 0.15 * (hi - lo)])[:, :3].mean(axis=0)
        top = np.asarray(m.colors[z >= hi - 0.15 * (hi - lo)])[:, :3].mean(axis=0)
        hb = _hsv(linear_to_srgb(bot))[0]
        ht = _hsv(linear_to_srgb(top))[0]
        ok = _hue_ok(hb, one["bottom_hue"], one.get("tol", 40)) and _hue_ok(ht, one["top_hue"], one.get("tol", 40))
        return ok, f"{o.name} bottom hue {hb:.0f}, top hue {ht:.0f}"
    return False, f"unknown check {kind}"


# --------------------------------------------------------------------------
# running one task
# --------------------------------------------------------------------------

def _available(task: Dict[str, Any]) -> Optional[str]:
    needs = task.get("needs") or []
    if "assets" in needs and not os.path.isdir(ASSETS):
        return f"no test assets at {ASSETS}"
    if "depth-model" in needs and not config.installed_models(MODELS_DIR):
        return "no depth model installed"
    return None


def run_task(task: Dict[str, Any], model: str, steps: int, host: str, client=None, keep: bool = False,
             work: Optional[str] = None, keep_alive: str = "5m") -> Dict[str, Any]:
    folder = tempfile.mkdtemp(prefix=f"c3d_eval_{task['id']}_", dir=work)
    data = os.path.join(folder, "data")
    os.makedirs(data, exist_ok=True)
    old_env = {k: os.environ.get(k) for k in ("CHIMERA3D_DATA", "CHIMERA3D_MODELS", "C3D_SCENE")}
    old_cwd = os.getcwd()
    rec: Dict[str, Any] = {"id": task["id"], "model": model, "request": task["request"]}
    try:
        os.environ["CHIMERA3D_DATA"] = data
        os.environ["CHIMERA3D_MODELS"] = MODELS_DIR
        os.environ.pop("C3D_SCENE", None)
        os.chdir(folder)
        scene_path = os.path.join(folder, "scene.c3d")
        for src, dst in task.get("copy") or []:
            shutil.copy(src.replace("{assets}", ASSETS), os.path.join(folder, dst))
        lines = [ln.replace("{dir}", folder).replace("{assets}", ASSETS) for ln in task.get("setup") or []]
        if lines:
            ok, res = run_lines(lines, scene_path)
            if not ok:
                rec.update(passed=False, error="setup failed: " + res[-1]["message"])
                return rec
        ses = Session(scene_path)
        t0 = time.time()
        try:
            run = A.run_agent(task["request"], ses, model=model, steps=steps, host=host, client=client,
                              keep_alive=keep_alive, check_model=False)
            ses.save()
        except Exception as e:  # noqa: BLE001 - a crash is a result too
            rec.update(passed=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:],
                       seconds=round(time.time() - t0, 1))
            return rec
        sc = Scene.load(scene_path) if os.path.exists(scene_path) else Scene()
        results = []
        for c in task["checks"]:
            try:
                ok, got = check(c, sc, folder)
            except Exception as e:  # noqa: BLE001
                ok, got = False, f"check crashed: {type(e).__name__}: {e}"
            results.append({"check": c, "ok": bool(ok), "got": got})
        # auto: a step the loop ran itself (the export of a file the request names; never via_text, so never
        # 'calls written as text'); missing: the files the request names that the run did not write; rigged: those it
        # wrote with the skeleton a request for a static mesh drops; writes: each of them -> the lines that write it;
        # lacks: what the request names that the scene still lacks at the end, with its line
        rec.update(passed=all(r["ok"] for r in results), checks=results, stop=run.stop, answer=run.answer,
                   steps=[{"line": s.line, "ok": s.ok, "message": (s.message.splitlines() or [""])[0][:200],
                           "tool": s.tool, "args": s.args if isinstance(s.args, (dict, str)) else str(s.args),
                           "via_text": s.via_text, "auto": s.auto} for s in run.steps],
                   turns=run.turns, seconds=round(run.seconds, 1), prompt_tokens=run.prompt_tokens,
                   out_tokens=run.out_tokens)
        rec["missing"] = list(run.missing)
        rec["rigged"] = list(run.rigged)
        rec["writes"] = dict(run.writes)
        rec["lacks"] = list(getattr(run, "lacks", []))
        return rec
    finally:
        os.chdir(old_cwd)
        for k, val in old_env.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val
        if keep:
            rec["folder"] = folder
        else:
            shutil.rmtree(folder, ignore_errors=True)


# --------------------------------------------------------------------------
# failure modes and the report
# --------------------------------------------------------------------------

def failure_modes(rec: Dict[str, Any]) -> List[str]:
    """Short labels for why a task failed (several may apply)."""
    if rec.get("passed"):
        return []
    if rec.get("skipped"):
        return ["skipped"]
    out = []
    if rec.get("error"):
        out.append("crash" if not str(rec["error"]).startswith("setup") else "setup failed")
        return out
    steps = rec.get("steps") or []
    stop = str(rec.get("stop") or "")
    if not steps:
        out.append("no tool call")
    if stop.startswith("the same error"):
        out.append("same error twice")
    if stop.startswith("step limit"):
        out.append("ran out of steps")
    if "three times" in stop or "repeat" in stop:
        out.append("repeated a call")
    errs = [s for s in steps if not s["ok"]]
    if errs and "same error twice" not in out:
        out.append("command errors")
    if any(s.get("via_text") for s in steps):
        out.append("calls written as text")
    if rec.get("missing"):                              # a file the request names that the run did not write
        out.append("file not written")
    if rec.get("rigged"):                               # ... or wrote with the skeleton a static mesh drops
        out.append("file still rigged")
    for c in rec.get("checks") or []:
        if c["ok"]:
            continue
        k = next(iter(c["check"]))
        label = {"file": "missing export/file", "size": "wrong size", "tris": "wrong triangle count",
                 "camanim": "wrong camera move", "material": "wrong material", "hue": "wrong colour",
                 "white": "wrong colour", "world": "wrong background", "text": "wrong text",
                 "text_size": "wrong text size", "upright": "not upright", "tip_up": "upside down",
                 "open_edges": "holes left", "outward": "normals not fixed", "flat": "not flat shaded",
                 "count": "missing objects", "points": "wrong point count", "parts": "too few copies",
                 "spacing": "wrong spacing", "gradient": "wrong gradient", "center_xy": "not centred",
                 "bottom": "not on the floor", "verts": "too many verts",
                 "light": "wrong light", "light_side": "wrong light", "grey": "wrong colour"}.get(k, f"check {k}")
        if label not in out:
            out.append(label)
    return out or ["unknown"]


def write_report(results_dir: str, path: str, tasks: List[Dict[str, Any]]) -> str:
    """The markdown report: pass rates of every run (in the order they ran), the first run against the last
    one per task, the failure modes, and what each model ran in the last run. Text after the notes marker in
    an existing report is kept."""
    runs: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for f in sorted(glob.glob(os.path.join(results_dir, "*__*.json"))):
        if os.path.basename(f).startswith("._"):
            continue
        try:
            with open(f, "r", encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            continue
        runs[(d["label"], d["model"])] = d
    when = {}
    for (lab, _m), d in runs.items():
        when[lab] = min(when.get(lab, "9"), d.get("when", "9"))
    labels = sorted(when, key=lambda lab: (lab != "before", when[lab]))          # (the order they ran)
    models = [m for m in MODELS if any(k[1] == m for k in runs)] + sorted({k[1] for k in runs} - set(MODELS))
    ids = [t["id"] for t in tasks]
    first, last = (labels[0], labels[-1]) if labels else (None, None)

    def rate(d):
        res = [r for r in d["results"] if not r.get("skipped")]
        p = sum(1 for r in res if r.get("passed"))
        secs = sum(float(r.get("seconds") or 0) for r in res) / max(len(res), 1)
        steps = sum(len(r.get("steps") or []) for r in res) / max(len(res), 1)
        return p, len(res), secs, steps

    def cell(r):
        if r is None:
            return "-"
        if r.get("skipped"):
            return "skipped"
        if r.get("passed"):
            return f"pass ({len(r.get('steps') or [])})"
        return "FAIL: " + ", ".join(failure_modes(r))

    L = ["# Agent eval", "",
         "Chimera3D's agent loop (`c3d agent`, chimera3d/agent.py) on the user's local models, scored by "
         "`tools/eval_agent.py` on the requests in `tests/agent_tasks.json`: each task builds its scene, the model "
         "works on it through Ollama (native tools, think off, temperature 0, num_ctx 8192, at most 12 steps), "
         "then machine checks read the saved scene and the files. A task passes when every check passes. One "
         "model at a time on the M4 Pro (24 GB). Re-run: `.venv/bin/python tools/eval_agent.py --label <name> "
         "--report docs/agent-eval.md`.", ""]
    L += ["## Pass rate by run", "", "| run | what changed | " + " | ".join(models) + " |",
          "|---|---|" + "---|" * len(models)]
    for lab in labels:
        cells = []
        for m in models:
            d = runs.get((lab, m))
            if not d:
                cells.append("-")
                continue
            p, n, secs, steps = rate(d)
            cells.append(f"**{p}/{n}** ({100 * p / max(n, 1):.0f}%), {steps:.1f} steps, {secs:.0f}s a task")
        note = next((runs[(lab, m)].get("note", "") for m in models if (lab, m) in runs), "")
        L.append(f"| {lab} | {note or '-'} | " + " | ".join(cells) + " |")
    L.append("")
    if first and last and first != last:
        heads = [f"{m} {lab}" for m in models for lab in (first, last)]
        L += [f"## Tasks: {first} and {last}", "", "Cells: pass (steps run), or the failure modes.", "",
              "| task | " + " | ".join(heads) + " |", "|---|" + "---|" * len(heads)]
        for tid in ids:
            cells = []
            for m in models:
                for lab in (first, last):
                    d = runs.get((lab, m))
                    cells.append(cell(next((x for x in (d or {}).get("results", []) if x["id"] == tid), None)))
            held = " (held out)" if next((t for t in tasks if t["id"] == tid), {}).get("held_out") else ""
            L.append(f"| {tid}{held} | " + " | ".join(cells) + " |")
        L.append("")
    for lab in [x for x in (first, last) if x]:
        L += [f"## Failure modes: {lab}", ""]
        for m in models:
            d = runs.get((lab, m))
            if not d:
                continue
            counts: Dict[str, int] = {}
            for r in d["results"]:
                for f in failure_modes(r):
                    if f != "skipped":
                        counts[f] = counts.get(f, 0) + 1
            L.append(f"- **{m}**: " + (", ".join(f"{k} ({v})" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
                                       or "none"))
        L.append("")
        if lab == first and first == last:
            break
    if last:
        L += [f"## What the models ran ({last})", ""]
        for m in models:
            d = runs.get((last, m))
            if not d:
                continue
            L += [f"### {m}", ""]
            for r in d["results"]:
                if r.get("skipped"):
                    L.append(f"- {r['id']} skipped: {r['skipped']}")
                    continue
                mark = "pass" if r.get("passed") else "FAIL"
                lines = "; ".join(s["line"] + ("" if s["ok"] else " (error)") for s in r.get("steps") or [])
                why = "" if r.get("passed") else " | " + "; ".join(c["got"] for c in r.get("checks") or []
                                                                   if not c["ok"])
                if r.get("error"):
                    why = f" | {r['error'][:160]}"
                L.append(f"- {r['id']} {mark}: `{lines or '(nothing)'}` ({r.get('stop', '')}){why}")
            L.append("")
    text = "\n".join(L).rstrip() + "\n"
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        marker = "<!-- notes below are kept by tools/eval_agent.py -->"
        keep = ""
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                old = fh.read()
            if marker in old:
                keep = old[old.index(marker):]
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n" + (keep or marker + "\n"))
    return text


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

MODELS_DIR = ""


def main(argv: Optional[List[str]] = None) -> int:
    global MODELS_DIR
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--tasks", default="", help="task ids, comma separated (default all)")
    ap.add_argument("--label", default="run", help="name of this run in the report, like before or after")
    ap.add_argument("--note", default="", help="one line about what changed for this run")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--host", default=A.DEFAULT_HOST)
    ap.add_argument("--results", default="", help="folder for the results JSON")
    ap.add_argument("--report", default="", help="write the markdown report here (e.g. docs/agent-eval.md)")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep each task's folder")
    ap.add_argument("--repeat", type=int, default=1, help="run each task this many times")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=TEXT",
                    help="try another value of a text setting of chimera3d/agent.py, like DONE_HINT=...")
    a = ap.parse_args(argv)
    load_commands()
    MODELS_DIR = config.models_dir()
    for kv in a.set:
        k, _, v = kv.partition("=")
        if not hasattr(A, k) or not isinstance(getattr(A, k), str):
            print(f"--set: chimera3d.agent has no text setting {k}")
            return 2
        setattr(A, k, v)
    with open(TASKS, "r", encoding="utf-8") as fh:
        tasks = json.load(fh)["tasks"]
    results_dir = a.results or os.path.join(config.scratch_dir(), "agent-eval")
    os.makedirs(results_dir, exist_ok=True)
    if a.report_only:
        print(write_report(results_dir, a.report, tasks))
        return 0
    want = [t for t in a.tasks.split(",") if t]
    todo = [t for t in tasks if not want or t["id"] in want]
    client = A.Ollama(a.host)
    have = client.models()
    for model in [m for m in a.models.split(",") if m]:
        if model not in have:
            print(f"skip {model}: not in Ollama ({', '.join(have)})")
            continue
        out = []
        t_all = time.time()
        for t in todo:
            why = _available(t)
            if why:
                out.append({"id": t["id"], "model": model, "skipped": why})
                print(f"{model:<12} {t['id']:<20} skipped: {why}", flush=True)
                continue
            for k in range(a.repeat):
                rec = run_task(t, model, a.steps, a.host, client=client, keep=a.keep)
                out.append(rec)
                mark = "pass" if rec.get("passed") else "FAIL"
                lines = "; ".join(s["line"] for s in rec.get("steps") or [])
                print(f"{model:<12} {t['id']:<20} {mark} {rec.get('seconds', 0):>5}s {rec.get('stop', rec.get('error', ''))!s:.40} "
                      f"| {lines[:140]}", flush=True)
                if not rec.get("passed") and rec.get("checks"):
                    print("    " + "; ".join(c["got"] for c in rec["checks"] if not c["ok"]), flush=True)
        client.unload(model)
        doc = {"label": a.label, "note": a.note, "model": model, "when": time.strftime("%Y-%m-%d %H:%M"),
               "seconds": round(time.time() - t_all, 1), "results": out}
        safe = model.replace(":", "_").replace("/", "_")
        path = os.path.join(results_dir, f"{a.label}__{safe}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1, default=str)
        config.tidy_sidecars([path])
        res = [r for r in out if not r.get("skipped")]
        p = sum(1 for r in res if r.get("passed"))
        print(f"== {model} [{a.label}]: {p}/{len(res)} passed ({path})", flush=True)
    if a.report:
        write_report(results_dir, a.report, tasks)
        print(f"report: {a.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

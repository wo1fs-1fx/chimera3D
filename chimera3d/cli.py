"""`c3d` command line.

    c3d <command> [args]            run one command on the current scene
    c3d do "cmd1; cmd2; cmd3"       run several, saving once (one undo point)
    c3d run steps.txt               same, from a file (one command per line, # comments)
    c3d help [command]              cheat sheet, or one command's details
    c3d tools [group]               tool schemas (JSON) for function-calling models

Global options (anywhere on the line): --scene PATH, --json (machine-readable result), --quiet.
The scene is --scene PATH, else $C3D_SCENE, else ./scene.c3d when the current folder has one (older
setups), else <data folder>/scenes/scene.c3d: the scene and its 3 undo copies stay on the data
folder (the SSD on the main Mac), not the system disk.

A batch stops at the first failing step; the steps before it are saved, the failing step's
own half-done changes never are. Words read by similarity are reported after the result:
"(read 'midas' as 'da3')". Files written under the data folder lose their macOS '._' twins.
A run stopped by SIGTERM or SIGHUP ends like Ctrl-C: nothing half-written is left behind.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil
import signal
import stat
import sys
import tempfile
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

from . import registry
from . import rig as _rig
from .registry import (C3DError, Result, find_command, object_hint, parse, parse_ex, split_line,  # noqa: F401
                       split_script)
from .scene import Scene, copy_mode

UNDO_LEVELS = 3
STALE_TMP_SECONDS = 15 * 60          # a '.c3d_*.tmp' this old beside a scene is left from a stopped save


def default_scene_path() -> str:
    """$C3D_SCENE, else ./scene.c3d if the current folder has one, else <data>/scenes/scene.c3d (raises the
    data folder's C3DError when it is not there)."""
    env = os.environ.get("C3D_SCENE")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    here = os.path.abspath("scene.c3d")
    if os.path.isfile(here):
        return here
    from .config import data_dir
    try:
        return os.path.join(data_dir(), "scenes", "scene.c3d")    # (the folder is made by the first save)
    except C3DError as e:
        raise C3DError(f"{e}; or give --scene FILE") from None


def _scene_shown(path: Optional[str]) -> str:
    """The scene path for --json output (never raises)."""
    try:
        return os.path.abspath(path) if path else default_scene_path()
    except (C3DError, OSError):
        return ""


def _undo_path(scene_path: str, level: int) -> str:
    d, b = os.path.split(scene_path)
    return os.path.join(d, f".{b}.undo{level}")


def push_undo(scene_path: str) -> bool:
    """The scene file becomes undo level 1 (older levels move up one; 3 are kept). The copy is made in a new temp file
    first ('.c3d_<random>.tmp', made new and written through its own descriptor), so a copy that is stopped halfway
    never becomes a level and a link put at a name beside the scene is never written through. The scene is read only
    when it is a regular file, never through a link, and the level gets its permissions (scene.copy_mode).
    -> True when a level was made."""
    try:
        src = os.open(scene_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        return False                             # (not there, or a link: no level)
    try:
        st = os.fstat(src)
        if not stat.S_ISREG(st.st_mode):
            return False
        fd, tmp = tempfile.mkstemp(prefix=".c3d_", suffix=".tmp", dir=os.path.dirname(os.path.abspath(scene_path)))
        try:
            with os.fdopen(fd, "wb") as out, os.fdopen(src, "rb", closefd=False) as fh:
                shutil.copyfileobj(fh, out, 1 << 20)
                copy_mode(out.fileno(), st)
            for lv in range(UNDO_LEVELS, 1, -1):
                older = _undo_path(scene_path, lv - 1)
                if os.path.lexists(older):
                    os.replace(older, _undo_path(scene_path, lv))
            os.replace(tmp, _undo_path(scene_path, 1))
        except BaseException:
            try:
                os.remove(tmp)
            except OSError:
                pass
            tidy([tmp])
            raise
    finally:
        os.close(src)
    return True


def _regular(path: str) -> bool:
    """A regular file (not a link, a folder or anything else) at path."""
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def pop_undo(scene_path: str) -> bool:
    """Undo level 1 becomes the scene file again (older levels move down). Only regular files move: a link put
    at a level's name is never moved into the scene's place."""
    first = _undo_path(scene_path, 1)
    if not _regular(first):
        return False
    os.replace(first, scene_path)
    for lv in range(2, UNDO_LEVELS + 1):
        src = _undo_path(scene_path, lv)
        if _regular(src):
            os.replace(src, _undo_path(scene_path, lv - 1))
    return True


_LOADED = False
LOAD_ERRORS: List[str] = []


def load_commands() -> None:
    """Import every module that registers commands, then plugins."""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    import importlib
    import pkgutil
    from . import commands_core  # noqa: F401  (help, undo, new, info, ...)
    from . import ops as _ops_pkg
    order = ["file_ops", "transform", "edit", "decimate", "primitives", "text3d",
             "material", "light", "camera", "points", "render_ops", "recipes"]
    # every other module in chimera3d/ops loads too (alphabetical, after the known ones)
    extra = sorted(m.name for m in pkgutil.iter_modules(_ops_pkg.__path__)
                   if not m.name.startswith("_") and m.name not in order)
    for mod in order + extra:
        try:
            importlib.import_module(f"chimera3d.ops.{mod}")
        except ModuleNotFoundError as e:
            if e.name and e.name.endswith(mod):
                continue  # module not written yet / optional
            LOAD_ERRORS.append(f"ops.{mod}: {e}")
        except Exception as e:  # keep the CLI usable if one module is broken
            LOAD_ERRORS.append(f"ops.{mod}: {type(e).__name__}: {e}")
    from .plugins import load_plugins
    LOAD_ERRORS.extend(load_plugins())


def _fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024.0
    return f"{n}B"


def _with_notes(text: str, notes: List[str]) -> str:
    return f"{text}\n({'; '.join(notes)})" if notes else text


def tidy(paths) -> None:
    """Remove macOS '._' companions of files we wrote under the data folder (never fails a command)."""
    try:
        from .config import tidy_sidecars
        tidy_sidecars(paths)
    except Exception:  # noqa: BLE001 - housekeeping only
        pass


class Session:
    """Runs command lines against one scene file, loading/saving it at most once per batch."""

    def __init__(self, scene_path: Optional[str] = None):
        self._scene_path = os.path.abspath(scene_path) if scene_path else None
        self._scene: Optional[Scene] = None
        self.dirty = False
        self._replaced: Optional[str] = None     # the note of a command that replaced the scene (open/load)

    @property
    def scene_path(self) -> str:
        """The scene file (default_scene_path() when none was given, worked out when first needed)."""
        if self._scene_path is None:
            self._scene_path = default_scene_path()
        return self._scene_path

    @scene_path.setter
    def scene_path(self, path: Optional[str]) -> None:
        self._scene_path = os.path.abspath(path) if path else None

    @property
    def scene(self) -> Scene:
        if self._scene is None:
            if os.path.isdir(self.scene_path):
                raise C3DError(f"the scene {self.scene_path} is a folder. give a file: --scene "
                               f"{os.path.join(self.scene_path, 'scene.c3d')}")
            if os.path.exists(self.scene_path):
                try:
                    self._scene = Scene.load(self.scene_path)
                except C3DError:
                    raise
                except Exception as e:  # noqa: BLE001 - a broken or unreadable file, not a bug here
                    why = getattr(e, "strerror", None) or f"{type(e).__name__}: {e}"
                    raise C3DError(f"cannot read the scene {self.scene_path} ({why}). give another --scene, "
                                   f"or move that file away to start empty") from None
            else:
                self._scene = Scene()
        return self._scene

    def replace_scene(self, sc: Scene, note: bool = True) -> None:
        """Put a whole new scene in place (open, new). With note=True and objects in the old one, the command's
        result says so: "(replaced the scene: 7 objects gone, undo brings them back)"."""
        old = self._scene
        n = len(old.objects) if old is not None else 0
        self._scene = sc
        self.dirty = True
        if note and n:
            self._replaced = f"replaced the scene: {n} object{'' if n == 1 else 's'} gone, undo brings them back"

    def run_line(self, line: str) -> Result:
        """Parse and run one command. A command that fails leaves the in-memory scene as it was
        before it (so a batch never saves a half-done step)."""
        tokens = split_line(line)
        if not tokens:
            raise C3DError("empty command")
        verb_notes: List[str] = []
        cmd = find_command(tokens[0], tokens[1:], verb_notes)    # ('turn' runs rotate, with a note)
        sc = self.scene if cmd.needs_scene else None
        kwargs, given, notes = parse_ex(cmd, tokens[1:], sc)
        notes = verb_notes + notes
        wants_session, wants_given = cmd.wants()
        if wants_session:
            kwargs["session"] = self
        if wants_given:
            kwargs["given"] = given
        dirty_before = self.dirty
        snap = sc.copy() if (dirty_before and cmd.mutates and sc is not None) else None
        self._replaced = None
        tracked = _rig.before(sc) if (cmd.mutates and sc is not None) else None   # (kept skeletons: rig.py)
        try:
            out = cmd.fn(sc, **kwargs) if cmd.needs_scene else cmd.fn(**kwargs)
        except C3DError as e:
            self._restore(snap, dirty_before)
            msg = str(e)
            hint = object_hint(cmd, tokens[1:], kwargs, sc, msg)    # 'scale chair 75%' -> scale all 75%
            raise C3DError(_with_notes(f"{msg}. {hint}" if hint else msg, notes)) from None
        except Exception:
            self._restore(snap, dirty_before)
            raise
        if self._replaced:
            notes.append(self._replaced)
            self._replaced = None
        res = out if isinstance(out, Result) else Result(str(out) if out is not None else f"ok {cmd.name}")
        rig_notes, rig_changed = _rig.after(sc, tracked, cmd.name) if tracked and self._scene is sc else ([], False)
        notes += rig_notes
        if notes:
            res = dataclasses.replace(res, message=_with_notes(res.message, notes))
        changed = cmd.mutates if res.changed is None else res.changed
        changed = changed or rig_changed
        if changed:
            self.dirty = True
        return res

    def _restore(self, snap: Optional[Scene], dirty_before: bool) -> None:
        if snap is not None:                     # earlier steps of the batch changed it: back to after them
            self._scene = snap
            self.dirty = dirty_before
        elif not dirty_before:                   # nothing unsaved before: reload from the file if needed
            self._scene = None
            self.dirty = False

    def undo_paths(self) -> List[str]:
        return [_undo_path(self.scene_path, lv) for lv in range(1, UNDO_LEVELS + 1)]

    def save(self) -> None:
        """Write the scene if anything changed (the old file becomes undo level 1). If writing fails the
        undo levels are put back as they were, so 'undo' still goes back one real step. A save's own temp
        file never stays; ones left by a stopped process (older than 15 minutes) are removed here."""
        if self.dirty and self._scene is not None:
            sweep_stale_tmp(os.path.dirname(self.scene_path))
            pushed = False
            try:
                pushed = push_undo(self.scene_path)
                self._scene.save(self.scene_path)
            except BaseException:            # (an error, Ctrl-C or SIGTERM: the levels go back as they were)
                if pushed:                   # (the file itself is untouched: Scene.save replaces it whole)
                    try:
                        pop_undo(self.scene_path)
                    except OSError:
                        pass
                raise
            self.dirty = False
            tidy([self.scene_path] + self.undo_paths())


_STALE_TMP_RE = re.compile(r"^(?:\.c3d_[A-Za-z0-9_]{4,}\.tmp|\..+\.undo1\.tmp)$")   # Scene.save's, push_undo's


def sweep_stale_tmp(folder: str, older_than: float = STALE_TMP_SECONDS) -> int:
    """Remove '.c3d_XXXX.tmp' and '.<scene>.undo1.tmp' files (a save's temp files) older than older_than seconds
    from folder: what a killed or crashed c3d left. A save in progress elsewhere is younger, so it is never
    touched. -> how many were removed."""
    n = 0
    try:
        names = os.listdir(folder or ".")
    except OSError:
        return 0
    now = time.time()
    for name in names:
        if not _STALE_TMP_RE.match(name):
            continue
        p = os.path.join(folder, name)
        try:
            if os.path.isfile(p) and not os.path.islink(p) and now - os.path.getmtime(p) > older_than:
                os.remove(p)
                n += 1
                tidy([p])
        except OSError:
            pass
    return n


def run_lines(lines: List[str], scene_path: Optional[str] = None) -> Tuple[bool, List[Dict[str, Any]]]:
    """Run lines in order on one scene; stop at the first error; save once at the end
    if anything changed (even when a later step failed, earlier good steps are kept)."""
    load_commands()
    ses = Session(scene_path)
    results: List[Dict[str, Any]] = []
    ok = True
    for i, line in enumerate(lines, 1):
        t0 = time.time()
        try:
            res = ses.run_line(line)
            results.append({"step": i, "command": line, "ok": True, "message": res.message,
                            "data": res.data, "files": res.files, "seconds": round(time.time() - t0, 2)})
            if res.files:
                tidy(res.files)
        except C3DError as e:
            ok = False
            results.append({"step": i, "command": line, "ok": False, "message": f"error: {e}"})
            break
        except KeyboardInterrupt:
            raise
        except Exception as e:  # unexpected bug: one line for the model, full trace in the log
            ok = False
            _log_trace(line)
            results.append({"step": i, "command": line, "ok": False,
                            "message": f"error: {type(e).__name__}: {e} (internal; see {_log_where()})"})
            break
    try:
        ses.save()
    except C3DError as e:
        ok = False
        results.append({"step": len(results) + 1, "command": "(save)", "ok": False, "message": f"error: {e}"})
    except OSError as e:
        ok = False
        results.append({"step": len(results) + 1, "command": "(save)", "ok": False,
                        "message": f"error: could not save the scene to {ses.scene_path} ({e.strerror or e}); "
                                   f"the scene file was not changed. give --scene a file in a folder you can write"})
    except Exception as e:  # noqa: BLE001 - unexpected bug: one line for the model, the trace in the log
        ok = False
        _log_trace("(save)")
        results.append({"step": len(results) + 1, "command": "(save)", "ok": False,
                        "message": f"error: {type(e).__name__}: {e} while saving (internal; see {_log_where()})"})
    return ok, results


def LOG_PATH() -> str:
    from .config import cache_dir
    return os.path.join(cache_dir(), "c3d_errors.log")


def _log_where() -> str:
    try:
        return LOG_PATH()
    except OSError:                      # (the data folder cannot be made: no log either)
        return "no log: the data folder is not writable"


def _log_trace(line: str) -> None:
    try:
        with open(LOG_PATH(), "a", encoding="utf-8") as fh:
            fh.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} :: {line}\n")
            fh.write(traceback.format_exc())
        tidy([LOG_PATH()])
    except OSError:
        pass


def format_results(ok: bool, results: List[Dict[str, Any]], multi: bool) -> str:
    out = []
    for r in results:
        msg = r["message"]
        if multi:
            msg = f"[{r['step']}] {msg}" if r["ok"] else f"[{r['step']}] {r['command']} -> {msg}"
        out.append(msg)
        for f in r.get("files") or []:
            try:
                out.append(f"  wrote {f} ({_fmt_size(os.path.getsize(f))})")
            except OSError:
                out.append(f"  wrote {f}")
    if multi and not ok:
        done = sum(1 for r in results if r["ok"])
        out.append(f"stopped at step {len(results)}; {done} step(s) before it were kept")
    return "\n".join(out)


def _pull_global(argv: List[str]) -> Tuple[List[str], Dict[str, Any]]:
    opts: Dict[str, Any] = {"scene": None, "json": False, "quiet": False}
    rest: List[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--scene" and i + 1 < len(argv):
            opts["scene"] = argv[i + 1]
            i += 2
            continue
        if a.startswith("--scene="):
            opts["scene"] = a.split("=", 1)[1]
        elif a == "--json":
            opts["json"] = True
        elif a == "--quiet":
            opts["quiet"] = True
        else:
            rest.append(a)
        i += 1
    return rest, opts


class Stopped(SystemExit):
    """SIGTERM / SIGHUP: unwinds like Ctrl-C, so every finally block runs (a save's temp file is removed, a
    Blender child is killed, temp folders go) and nothing is saved."""


def _on_signal(signum, frame) -> None:  # noqa: ARG001 - signal handler signature
    raise Stopped(128 + int(signum))


def _install_signals() -> Dict[int, Any]:
    """SIGTERM and SIGHUP raise Stopped (main thread only); -> the old handlers, to put back."""
    old: Dict[int, Any] = {}
    for name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            old[sig] = signal.signal(sig, _on_signal)
        except (ValueError, OSError):            # (not the main thread, or not allowed here)
            pass
    return old


def _restore_signals(old: Dict[int, Any]) -> None:
    for sig, handler in old.items():
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError, TypeError):
            pass


def main(argv: Optional[List[str]] = None) -> int:
    old = _install_signals()
    try:
        return _main(argv)
    except KeyboardInterrupt:
        print("stopped (Ctrl-C): the scene was not saved", file=sys.stderr)
        return 130
    finally:
        _restore_signals(old)


def _main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    argv, opts = _pull_global(argv)
    load_commands()
    if not argv:
        argv = ["help"]
    verb = argv[0].lower()

    def early(message: str) -> int:              # a line that never reached a command (JSON too with --json)
        if opts["json"]:
            print(json.dumps({"ok": False, "scene": _scene_shown(opts["scene"]),
                              "results": [{"step": 0, "command": " ".join(argv), "ok": False,
                                           "message": f"error: {message}"}]}))
        else:
            print(f"error: {message}")
        return 1

    try:
        if verb in ("do", "batch"):
            lines = split_script(" ".join(argv[1:]) if len(argv) > 2 else (argv[1] if len(argv) > 1 else ""))
            multi = True
        elif verb == "run":
            if len(argv) < 2:
                return early("run needs a file with one command per line")
            try:
                with open(argv[1], "r", encoding="utf-8") as fh:
                    lines = split_script(fh.read())
            except OSError as e:
                return early(f"cannot read {argv[1]}: {e.strerror}")
            except UnicodeDecodeError:
                return early(f"cannot read {argv[1]}: it is not a text file. give a file with one command per line")
            multi = True
        else:
            # re-quote so that 'c3d text "HELLO WORLD"' survives the round trip through one line
            import shlex
            lines = [" ".join(shlex.quote(a) for a in argv)]
            multi = False
    except C3DError as e:
        return early(str(e))
    if not lines:
        return early("nothing to run")
    ok, results = run_lines(lines, opts["scene"])
    if opts["json"]:
        print(json.dumps({"ok": ok, "scene": _scene_shown(opts["scene"]), "results": results}, default=str))
    elif not opts["quiet"] or not ok:
        print(format_results(ok, results, multi))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

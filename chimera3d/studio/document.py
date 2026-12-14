"""The Studio's document: one scene file the Studio edits, how it got there, and its history.

Two kinds:

* a scene (a .c3d, such as the agents' scene): edits save into it at once, as agents' commands do;
* a model file (.glb .gltf .obj .ply .stl .spz .splat): opened into a working scene of this open's own
  (<data>/scenes/studio/.run<pid>-<id>/<name>-<hash>.c3d: the file name stays the model's, so default export and
  render names stay the same); Save writes it back to the file, so until then it is "unsaved". Save never replaces a
  file that changed on disk since it was opened or saved without being told to, and a format that cannot hold
  everything (a light in an .obj) leaves the document unsaved and says what it left out.

Edits run as Chimera3D command lines (chimera3d.cli.run_lines). Undo and redo keep whole copies of the scene file in
<data>/scratch/studio/<run>/ (the data folder: the SSD on the main Mac), up to UNDO_STEPS, and changes made outside
the Studio (an agent in the terminal) are steps too. These are the Studio's own copies, not c3d's .undoN levels, so
`c3d undo` in the terminal goes back over c3d's own saves only. Everything here runs under one lock.
"""
from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import stat
import tempfile
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .. import config
from .. import io as c3dio
from ..scene import C3DError, Scene, keep_mode
from . import chimera

UNDO_STEPS = 40
MODEL_EXTS = (".glb", ".gltf", ".obj", ".ply", ".stl", ".spz", ".splat")
SCENE_EXTS = (".c3d",)
OPENABLE = SCENE_EXTS + MODEL_EXTS
EXPORT_KINDS = ("mesh", "points", "splats", "camera", "light")      # what export writes (io.resolve_objects)
FORMAT_KINDS = {"glb": EXPORT_KINDS, "gltf": EXPORT_KINDS,              # what each written format can hold
                "obj": ("mesh", "points", "splats"), "ply": ("mesh", "points", "splats"), "stl": ("mesh",),
                "spz": ("points", "splats"), "splat": ("points", "splats")}
HISTORY_KEEP = 2000
LINKED = ("the scene file was replaced by a link (from outside the Studio), which the Studio neither reads nor writes "
          "through: Undo puts the scene back as the Studio last saw it")
PREFS_MAX = 64 * 1024
PREFS_DEPTH = 32                           # settings nest at most this deep (the page's own go three deep)
# commands the Studio's command box does not run, and what to do instead
REFUSED = {
    "agent": "agents run in the Chimera3D app (Terminal) or in Chimera; the Studio shows what they change as they "
             "change it",
    "models": "fetch depth models in the Chimera3D app (Terminal): './c3d models fetch da3'",
}
Step = Tuple[Optional[str], bool, Tuple[int, ...]]   # (a copy of the scene, dirty then, the history entries it undoes)


def _stamp(path: str) -> Optional[Tuple[int, int, int]]:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def _digest(path: str) -> Optional[str]:
    """A hash of a file's bytes (None when it cannot be read)."""
    h = hashlib.blake2b(digest_size=16)
    try:
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
    except OSError:
        return None
    return h.hexdigest()


def _seen_of(st: Optional[Tuple[int, int, int]]) -> str:
    """A file's stamp as a conflict reply's seen ('none' for no file)."""
    return "none" if st is None else "-".join(str(x) for x in st)


def _same(a: Optional[str], b: Optional[str]) -> bool:
    """One file (or one place) on disk: by the file system when both exist (letter case, links), else by path."""
    if not a or not b:
        return False
    try:
        if os.path.exists(a) and os.path.exists(b):
            return os.path.samefile(a, b)
    except OSError:
        pass
    return os.path.realpath(a) == os.path.realpath(b)


def _copy(src: str, dst: str, nofollow: bool = False) -> None:
    """dst becomes a copy of src, all at once (readers never see half a file; a failed copy leaves nothing). The
    temporary file gets a name nobody can guess and is made new, and it is written and given its mode through the open
    file, never by name (so a link planted or swapped in beside dst is never written through or changed). dst keeps
    its permissions when it is a file of yours (as c3d's own writes do); anything else is 0600. nofollow: src is read
    only when it is a regular file, never through a link (the scene file: OSError otherwise)."""
    if nofollow:
        fd_in = os.open(src, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        try:
            if not stat.S_ISREG(os.fstat(fd_in).st_mode):
                raise OSError(errno.EINVAL, "not a regular file", src)
            fh = os.fdopen(fd_in, "rb")
        except BaseException:
            os.close(fd_in)
            raise
    else:
        fh = open(src, "rb")
    with fh:
        folder = os.path.dirname(os.path.abspath(dst))
        fd, tmp = tempfile.mkstemp(prefix="." + os.path.basename(dst)[:80] + ".", suffix=".studio-tmp", dir=folder)
        try:
            with os.fdopen(fd, "wb") as out:
                shutil.copyfileobj(fh, out, 1 << 20)
                keep_mode(out.fileno(), dst)
            os.replace(tmp, dst)
        except BaseException:
            _unlink(tmp)
            raise


def quote(value: str) -> str:
    """One command-line word, quoted if it needs it (the way c3d's own command line re-quotes)."""
    return shlex.quote(str(value))


def fingerprint(obj, scene: Optional[Scene] = None) -> str:
    """A short hash of everything an object's geometry blob holds (what the viewer fetches again when it
    changes): its arrays, and the materials and textures its blob names (groups, uvs)."""
    h = hashlib.blake2b(digest_size=8)
    h.update(obj.kind.encode())
    data = obj.data
    names = getattr(data, "ARRAYS", ())
    for n in names:
        a = getattr(data, n, None)
        if a is None:
            h.update(b"-")
            continue
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        if a.size:                                    # (an empty array cannot be viewed as bytes)
            h.update(memoryview(a.reshape(-1)).cast("B"))
    for extra in ("point_size", "smooth"):
        if hasattr(data, extra):
            h.update(repr(getattr(data, extra)).encode())
    for m in obj.materials:
        mat = scene.materials.get(m) if scene is not None else None
        h.update(f"|{m}:{mat.texture if mat is not None else ''}".encode())
    return h.hexdigest()


class Document:
    """The scene file being edited. All public methods take the lock."""

    def __init__(self, notify: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.lock = threading.RLock()
        self.notify = notify or (lambda event: None)
        self.kind = "scene"                    # 'scene' | 'file'
        self.scene_path = ""
        self.source: Optional[str] = None      # the model file (kind 'file')
        self.agents_scene = False
        self.origin: Optional[Dict[str, Any]] = None   # where a file came from (a Chimera chat)
        self.dirty = False                     # kind 'file': edits since it was opened or saved
        self.version = 0
        self.history: List[Dict[str, Any]] = []
        self.hist_dropped = 0                    # entries past HISTORY_KEEP (state says how many are not sent)
        self.copy_cut = False                    # a dropped entry had lines History Copy would have copied
        self._gone_undone: set = set()           # dropped undone edits with such lines (a Redo brings them back)
        self._hist_seq = 0
        self._heal_at = 0.0
        self._seq = 0
        self._stamp: Optional[Tuple[int, int, int]] = None
        self._scene: Optional[Scene] = None
        self._scene_stamp: Optional[Tuple[int, int, int]] = None
        self._prints: Dict[str, str] = {}
        self._undo: List[Step] = []
        self._redo: List[Step] = []
        self._work: Optional[str] = None
        self._was: List[str] = []                # this document's keys before your own Save As (newest last)
        self._current: Optional[str] = None     # a copy of the scene file as the Studio last saw it
        self._clean: Optional[str] = None       # the copy that matches the file on disk (opened or saved)
        self._saved_now = False                  # the scene as it is now is in the file, though no copy names it
        self.last_problem: Optional[str] = None
        self._bad_stamp: Optional[Tuple[int, int, int]] = None     # the unreadable scene file last reported
        # the model file on disk: what it held when it was opened or saved, so Save never silently replaces a
        # newer one (source_conflict: 'changed' since then; 'exists': a Chimera result's Save target was there)
        self.source_conflict: Optional[str] = None
        self._source_digest: Optional[str] = None
        self._source_seen: Optional[Tuple[int, int, int]] = None
        self._source_foreign = False

    # ------------------------------------------------------------------ folders
    def work_dir(self) -> str:
        """<data>/scratch/studio/<run>: undo copies (removed by close())."""
        if self._work is not None and not os.path.isdir(self._work):
            config.scratch_dir()                    # (says 'plug it in' when the data folder is gone)
            os.makedirs(self._work, exist_ok=True)
        if self._work is None:
            base = os.path.join(config.scratch_dir(), "studio")
            os.makedirs(base, exist_ok=True)
            _remove_stale_runs(base)
            self._work = os.path.join(base, f"{os.getpid()}-{uuid.uuid4().hex[:8]}")
            os.makedirs(self._work)
            config.tidy_sidecars([base, self._work])
        return self._work

    def _new_copy(self, tag: str) -> str:
        self._seq += 1
        return os.path.join(self.work_dir(), f"{self._seq:05d}-{tag}.c3d")

    def close(self) -> None:
        with self.lock:
            if self._work and os.path.isdir(self._work):
                shutil.rmtree(self._work, ignore_errors=True)
            self._work = None
            self._current = None
            self._undo.clear()
            self._redo.clear()

    def shutdown(self) -> None:
        """The Studio is stopping: undo copies go, and so does a model's working scene (this run's own)."""
        with self.lock:
            self.close()
            if self.kind == "file" and self.scene_path and _is_working_scene(self.scene_path):
                _remove_working_scene(self.scene_path)

    # ------------------------------------------------------------------ opening
    def open(self, path: str, create: bool = False) -> Dict[str, Any]:
        """Open a .c3d scene, a model file, or a Chimera chat result ('chimera:<chat>/<file>', see chimera.py).
        create: a .c3d that is not there yet is made (empty), as `c3d --scene NEW.c3d` does. Returns
        {'ok', 'message'}; the old document stays on failure."""
        if str(path).startswith(chimera.PREFIX):
            return self.open_chimera(str(path))
        path = os.path.abspath(os.path.expanduser(str(path)))
        ext = os.path.splitext(path)[1].lower()
        if ext not in OPENABLE:
            return {"ok": False, "message": f"error: the Studio opens {' '.join(OPENABLE)} files, not {ext or path}"}
        if os.path.isdir(path):
            return {"ok": False, "message": f"error: {path} is a folder"}
        if ext in MODEL_EXTS and os.path.islink(path):   # (Save then writes the file it points to, there)
            path = os.path.realpath(path)
        with self.lock:
            # (the open scene's own file, removed meanwhile: _open_scene makes it again, empty, as an undo step)
            reopen = ext in SCENE_EXTS and self.kind == "scene" and self._is_open_scene(path)
            if not os.path.isfile(path) and not ((create or reopen) and ext in SCENE_EXTS
                                                 and os.path.isdir(os.path.dirname(path))):
                return {"ok": False, "message": f"error: no file {path}"}
            try:
                if ext in SCENE_EXTS:
                    return self._open_scene(path, agents=False)
                return self._open_model(path)
            except (OSError, C3DError) as e:
                return {"ok": False, "message": f"error: cannot open {os.path.basename(path)}: {e}"}

    def open_chimera(self, ref: str) -> Dict[str, Any]:
        """A 3D result from a Chimera chat: a copy is opened (Chimera's own files are never written), and Save
        writes into Chimera3D's out folder under the result's name (where mesh-tweaks finds models by name)."""
        r = chimera.find(ref)
        if r is None:
            return {"ok": False, "message": "error: that Chimera result is not there any more (or Chimera is not "
                                            "on this computer)"}
        with self.lock:
            name = chimera.safe_name(r["name"])
            try:
                folder = os.path.join(config.data_dir(), "scenes", "studio", "from-chimera",
                                      f"{r['chat']}-{r['file']}")
                os.makedirs(folder, exist_ok=True)
                copy = os.path.join(folder, name)
                _copy(r["path"], copy)
                config.tidy_sidecars([folder, copy])
                save_to = os.path.join(config.out_dir(), name)
                res = self._open_model(copy, remember=False)     # (Recent gets out/<name> when it is saved)
            except (OSError, C3DError) as e:
                return {"ok": False, "message": f"error: cannot open it from Chimera: {e}"}
            if not res["ok"]:
                return res
            self.source = save_to
            self.origin = {"from": "chimera", "title": r["title"], "plugin": r["plugin"], "name": r["name"],
                           "chat": r["chat"], "file": r["file"]}
            where = f"opened {r['name']} from Chimera ({r['plugin'] or 'a reply'} in '{r['title']}')"
            if os.path.exists(save_to):
                self._source_foreign = True            # (earlier saved edits, or another chat's file of that name)
                self._source_seen = _stamp(save_to)
                self._source_digest = None
                self.source_conflict = "exists"
                res["message"] = (f"{where}. {save_to} already exists (saved earlier): Save asks before replacing "
                                  f"it. To keep working on that one, open it from Chimera3D exports")
            else:
                self._mark_source_clean()
                res["message"] = f"{where}: Save writes it to {save_to}, where the mesh-tweaks Head finds it by name"
            return res

    def open_agents_scene(self) -> Dict[str, Any]:
        from ..cli import default_scene_path
        with self.lock:
            try:
                path = default_scene_path()
                return self._open_scene(path, agents=True)
            except (OSError, C3DError) as e:
                return {"ok": False, "message": f"error: {e}"}

    def _reset(self, kind: str, scene_path: str, source: Optional[str], agents: bool) -> None:
        """The document becomes another scene file. Everything that can fail happens first, so a failure leaves
        the open document as it was."""
        old_work, old_kind, old_scene = self._work, self.kind, self.scene_path
        self._work = None
        try:
            first = self._new_copy("current")          # (a fresh run folder)
            _copy(scene_path, first, nofollow=True)
        except BaseException:
            if self._work and self._work != old_work:
                shutil.rmtree(self._work, ignore_errors=True)
            self._work = old_work
            raise
        if old_work and old_work != self._work and os.path.isdir(old_work):
            shutil.rmtree(old_work, ignore_errors=True)
        self._undo.clear()
        self._redo.clear()
        if old_kind == "file" and old_scene and not _same(old_scene, scene_path) and _is_working_scene(old_scene):
            _remove_working_scene(old_scene)           # (the last model's working scene: this open's own)
        self.kind, self.scene_path, self.source, self.agents_scene = kind, scene_path, source, agents
        self._was = []
        self.origin = None
        self.dirty = False
        self._scene = None
        self._scene_stamp = None
        self._prints = {}
        self.history = []
        self.hist_dropped = 0
        self.copy_cut = False
        self._gone_undone = set()
        self._current = first
        self._clean = first
        self._saved_now = False
        self._stamp = _stamp(scene_path)
        self.last_problem = None
        self._bad_stamp = None
        self.source_conflict = None
        self._source_digest = None
        self._source_seen = None
        self._source_foreign = False
        self.version += 1
        self.notify({"type": "opened", "version": self.version})

    def _open_scene(self, path: str, agents: bool) -> Dict[str, Any]:
        from ..cli import default_scene_path
        try:
            agents_path: Optional[str] = os.path.abspath(default_scene_path())
        except (OSError, C3DError):
            agents_path = None
        if os.path.islink(path) and os.path.abspath(path) != agents_path:
            # never through a link: one to the agents' scene opens the agents' scene by its own path (where agents and
            # the Studio share it); any other opens the file it points to, which the Studio then edits there
            real = os.path.realpath(path)
            if agents_path and _is_agents_scene(real):
                path, agents = agents_path, True
            else:
                path, agents = real, False
        agents = agents or _is_agents_scene(path)
        if os.path.islink(path):                     # (the agents' scene itself is a link now)
            return {"ok": False, "message": f"error: the agents' scene ({path}) is a link now (to "
                                            f"{os.path.realpath(path)}), which the Studio does not open: remove the "
                                            f"link, then open the agents' scene again (the next c3d command makes a "
                                            f"real scene there)"}
        if self.kind == "scene" and self._is_open_scene(path):
            # already open: keep the undo history (an agent's change since is a step, as always). Its file gone
            # (removed outside the Studio): the empty scene c3d would make, as a step, so Undo brings back what it held
            what = "the agents' scene" if agents else os.path.basename(path)
            gone = not os.path.exists(path)
            if gone:
                self.check_outside()
                try:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    Scene().save(path)
                    config.tidy_sidecars([path])
                except (OSError, C3DError) as e:
                    return {"ok": False, "message": f"error: cannot make the scene {path}: {e}"}
                self.check_outside(by="studio", message=f"{what} was not there any more: an empty one was made "
                                                        f"(Undo brings back what it held)")
            else:
                self.check_outside()
            self.agents_scene = agents
            _remember(path)
            msg = (f"{what} was not there any more: it is an empty scene now (Undo brings back what it held)" if gone
                   else f"{what} is already open (undo history kept)")
            return {"ok": True, "already": True, "message": msg}
        if not os.path.exists(path):
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                Scene().save(path)                       # an empty scene, as the first c3d command would make
                config.tidy_sidecars([path])
            except (OSError, C3DError) as e:
                return {"ok": False, "message": f"error: cannot make the scene {path}: {e}"}
        try:
            Scene.load(path)
        except Exception as e:  # noqa: BLE001 - a damaged or foreign file
            return {"ok": False, "message": f"error: cannot read the scene {path}: {e}"}
        self._reset("scene", path, None, agents)
        _remember(path)
        what = "the agents' scene" if agents else os.path.basename(path)
        return {"ok": True, "message": f"opened {what} ({path}): changes save as you make them"}

    def _open_model(self, path: str, remember: bool = True) -> Dict[str, Any]:
        from ..cli import run_lines
        stem = os.path.splitext(os.path.basename(path))[0]
        key = hashlib.blake2b(os.path.realpath(path).encode(), digest_size=4).hexdigest()
        folder = os.path.join(config.data_dir(), "scenes", "studio")
        # this open's own folder: another Studio (the app and a browser) never shares its working scene, and the open
        # document's scene is untouched until this one works. The scene keeps the model's name (export and render
        # name their files after it), with the key so two models of one name never meet
        run_dir = os.path.join(folder, f".run{os.getpid()}-{uuid.uuid4().hex[:8]}")
        os.makedirs(run_dir)
        work = os.path.join(run_dir, f"{_slug(stem)}-{key}.c3d")
        try:
            ok, results = run_lines([f"open {quote(path)}"], work)
        except BaseException:
            _remove_working_scene(work)
            raise
        if not ok or not os.path.exists(work):
            _remove_working_scene(work)
            msg = results[-1]["message"] if results else "error: could not open it"
            return {"ok": False, "message": msg}
        config.tidy_sidecars([folder, run_dir, work])
        keep = self.scene_path
        try:
            self._reset("file", work, path, False)
        except BaseException:
            _remove_working_scene(work)
            raise
        _sweep_working_scenes(folder, keep=(work, keep))
        self._mark_source_clean()
        self._record(["open " + quote(path)], ok, results, by="studio", kind="file")
        if remember:
            _remember(path)
        return {"ok": True, "message": f"opened {os.path.basename(path)}: Save writes your changes back to it",
                "results": results}

    # ------------------------------------------------------------------ watching
    def check_outside(self, by: str = "outside", message: Optional[str] = None) -> bool:
        """Notices a change to the scene file the Studio did not make (an agent, the terminal): it becomes an
        undo step and the page is told. True when there was one. A scene file that cannot be read (or is gone),
        and a model file that changed on disk, are reported once each (event 'problem'). by/message: a change the
        Studio made itself this way (an empty scene made again)."""
        with self.lock:
            if not self.scene_path:
                return False
            self._check_source()
            if self._linked_now():                   # (whatever stamp was kept: a link is never followed)
                self._report_problem(("link", 0, 0), LINKED)
                return False
            now = _stamp(self.scene_path)
            if now == self._stamp:
                if self._bad_stamp is not None:      # (back as it was)
                    self._bad_stamp = None
                    self.last_problem = None
                    self.notify({"type": "problem", "version": self.version, "problem": None})
                if self._current is None and time.monotonic() - self._heal_at > 5:
                    self._heal_at = time.monotonic()
                    try:
                        self._ensure_current()       # (the last copy could not be made: try again now and then)
                    except (OSError, C3DError):
                        pass
                return False
            if now is None:
                self._report_problem(("gone", 0, 0), f"the scene file is not there any more ({self.scene_path})")
                return False
            try:
                Scene.load(self.scene_path)          # (a whole, readable file: c3d replaces it in one go)
            except Exception as e:  # noqa: BLE001
                self._report_problem(now, f"the scene file changed but cannot be read ({e})")
                return False
            self._bad_stamp = None
            self.last_problem = None
            held, held_dirty = self._current, self.dirty
            try:
                cur: Optional[str] = self._new_copy("current")
                _copy(self.scene_path, cur, nofollow=True)
            except (OSError, C3DError):
                cur = None                           # (no copy after it: Undo still takes it back, Redo cannot)
            self._current = cur
            self._saved_now = False
            self._stamp = now
            self._redo_clear()
            self.version += 1
            outside = by == "outside"
            hid = self._record([], True, [{"ok": True, "message": message or "changed outside the Studio (an agent "
                                                                             "or the terminal)"}],
                               by=by, kind="outside" if outside else "file", changed=True)
            self._push_step(held, held_dirty, hid)
            self._update_dirty()
            self.notify({"type": "changed", "version": self.version, "by": by, **({"id": hid} if outside else {})})
            return True

    def _report_problem(self, stamp: Tuple[int, int, int], message: str) -> None:
        if stamp == self._bad_stamp:
            return
        self._bad_stamp = stamp
        self.last_problem = message
        self.notify({"type": "problem", "version": self.version, "problem": message})

    def _check_source(self) -> None:
        """Has the model file on disk changed since it was opened or saved? (A hash, only when its stamp moved.)"""
        if self.kind != "file" or not self.source:
            return
        st = _stamp(self.source)
        if st == self._source_seen:
            return
        self._source_seen = st
        if st is None:
            conflict = None                          # (gone: Save writes it again)
        elif self._source_foreign:
            conflict = "exists"
        else:
            conflict = None if _digest(self.source) == self._source_digest else "changed"
        if conflict != self.source_conflict:
            self.source_conflict = conflict
            self.notify({"type": "problem", "version": self.version, "problem": self.last_problem,
                         "source_conflict": conflict})

    def _mark_source_clean(self) -> None:
        """The model file on disk now holds what the Studio opened or wrote."""
        self._source_foreign = False
        self._source_seen = _stamp(self.source) if self.source else None
        self._source_digest = _digest(self.source) if self._source_seen else None
        if self.source_conflict is not None:
            self.source_conflict = None
            self.notify({"type": "problem", "version": self.version, "problem": self.last_problem,
                         "source_conflict": None})

    # ------------------------------------------------------------------ edits
    def _is_open_scene(self, path: str) -> bool:
        """path is the open scene file (by its path while a link stands there: never the file the link points to)."""
        if not self.scene_path:
            return False
        if self._linked_now():
            return os.path.abspath(path) == os.path.abspath(self.scene_path)
        return _same(path, self.scene_path)

    def _linked_now(self) -> bool:
        """The scene file was replaced by a link (a co-writer of a shared folder can do that; the Studio never opens a
        scene through a link): the Studio neither reads nor writes through it, and nothing runs on it. Undo puts the
        scene back in its place."""
        return bool(self.scene_path) and os.path.islink(self.scene_path)

    def _ready_for_steps(self) -> None:
        """Raises (the 'plug it in' message) when the undo copies cannot be kept, or the scene file is a link now:
        nothing runs then."""
        if self._linked_now():
            raise C3DError(f"nothing ran: {LINKED}")
        config.scratch_dir()
        if not os.path.isdir(self.work_dir()):
            raise C3DError(f"the Studio's undo folder {self._work} is not there")
        try:
            self._ensure_current()
        except OSError as e:
            raise C3DError(f"the Studio cannot keep an undo copy of the scene ({e.strerror or e}): nothing ran. "
                           f"Free some space on the data drive") from None
        if not self._current:
            raise C3DError("the Studio has no undo copy of the scene yet (it changed and cannot be read): nothing ran")

    def _ensure_current(self) -> None:
        """A copy of the scene as it is now when the Studio has none (its last one could not be made), so the next
        step has its own undo copy. Only while the file still holds what the Studio last saw."""
        if self._current and os.path.exists(self._current):
            return
        if not self.scene_path or _stamp(self.scene_path) != self._stamp:
            return
        cur = self._new_copy("current")
        _copy(self.scene_path, cur, nofollow=True)
        if _stamp(self.scene_path) != self._stamp:  # (it changed during the copy: check_outside sees to it)
            _unlink(cur)
            return
        self._current = cur
        if self._saved_now:                          # (the state a Save wrote without a copy: now it has one)
            self._clean, self._saved_now = cur, False
        self._update_dirty()

    def _push_step(self, held: Optional[str], held_dirty: bool, hid: int) -> None:
        """A step goes on the undo stack. Without a copy of the state before it (that copy could not be made), it
        joins the step before, so one Undo takes both back and both are marked undone."""
        if held and os.path.exists(held):
            self._undo.append((held, held_dirty, (hid,)))
            self._trim_undo()
        elif self._undo:
            copy, dirty, hids = self._undo[-1]
            self._undo[-1] = (copy, dirty, hids + (hid,))

    def run(self, lines: List[str], by: str = "studio", force_source: bool = False,
            expect_doc: Optional[str] = None, seen: Optional[str] = None) -> Dict[str, Any]:
        """Runs command lines on the scene (one undo step for all of them). For a model document no line writes the
        open model file unless force_source: such a write is refused before anything is written (export, save,
        recipes: every model write asks io.WRITE_CHECK first), and the reply says why, as Save's question does (with
        seen: the file as it was then). expect_doc (key()): only while that document is the open one (a question's
        answer is about that one). seen: force_source holds only while the file is still as that question saw it
        (else it is asked again, about what the file is now)."""
        from ..cli import run_lines
        from ..registry import split_line
        lines = [str(ln).strip() for ln in lines if str(ln).strip()]
        if not lines:
            return self._refused("error: nothing to run")
        verbs = []
        for ln in lines:
            try:
                verb = (split_line(ln) or [""])[0].lower()
            except Exception:  # noqa: BLE001 - the command itself reports bad quoting
                verb = ln.split(None, 1)[0].lower()
            if verb in REFUSED:
                return self._refused(f"error: {REFUSED[verb]}")
            verbs.append(verb)
        if "undo" in verbs:
            if len(lines) == 1:
                return self.undo(expect_doc=expect_doc)
            return self._refused("error: undo goes on a line of its own (it takes back a whole step)")
        with self.lock:
            self.check_outside()
            gone = self._not_open(expect_doc, forced=force_source)
            if gone:
                return gone
            try:
                self._ready_for_steps()
            except (OSError, C3DError) as e:
                return self._refused(f"error: {e}")
            conflict = self.source_conflict if self.kind == "file" else None
            source = self.source if self.kind == "file" else None
            # (the file as check_outside's _check_source just judged it: the same look that gave `conflict`)
            start_seen = _seen_of(self._source_seen) if source else "none"
            asked = force_source                     # (a Replace: refused, it is about a file that changed again)
            again = [False]
            if force_source and seen is not None and seen != start_seen:
                force_source, again[0] = False, True   # (changed since that question: ask about it as it is now)
            refused: List[Tuple[str, str, str]] = []   # (path, why: changed/exists/open, the file as it was then)
            made: List[str] = []                     # this run's own writes of the source
            mine: List[Optional[Tuple[int, int, int]]] = [None]   # the stamp its last one left

            def keep_source(path: str) -> None:
                # Every model-file write asks first: the open model file is written only by Save, or when asked
                # (force_source: for the file as its question saw it, seen). A Save target that is not there yet,
                # such as an unsaved Chimera result's, has nothing to write over: the write makes it, and the document
                # stays unsaved. A later write of this run replaces what this run wrote, while nobody else wrote it
                if not (source and _same(path, source)):
                    return
                now = self._seen()
                if mine[0] is not None:
                    if _stamp(source) == mine[0]:
                        return
                    why = "changed"                  # (someone else wrote it since this run did)
                elif force_source:
                    if seen is None or now in (seen, "none"):
                        return
                    why, again[0] = "changed", True
                elif now == "none" and not conflict:
                    return
                else:
                    why = "changed" if now != start_seen else (conflict or "open")
                refused.append((path, why, now))
                raise C3DError(f"{os.path.basename(source)} is the file open in the Studio: not written over "
                               f"(Save writes your whole document there)")

            def written(path: str) -> None:          # (io._write_files: a write of path has just ended)
                if source and _same(path, source):
                    made.append(path)
                    mine[0] = _stamp(source)

            keep_source.written = written            # type: ignore[attr-defined]
            token = c3dio.WRITE_CHECK.set(keep_source) if source else None
            before = _stamp(self.scene_path)
            held, held_dirty = self._current, self.dirty
            try:
                ok, results = run_lines(lines, self.scene_path)
            finally:
                if token is not None:
                    c3dio.WRITE_CHECK.reset(token)
            after = _stamp(self.scene_path)
            changed = after != before
            note = ""
            if changed:
                try:
                    cur: Optional[str] = self._new_copy("current")
                    _copy(self.scene_path, cur, nofollow=True)
                except (OSError, C3DError) as e:
                    cur = None
                    if self._linked_now():
                        note = ("a link was put in place of the scene file right after this step (from outside the "
                                "Studio), before the Studio could keep a copy of it: Undo puts the scene back as it "
                                "was before this step")
                    else:
                        note = (f"the Studio could not keep an undo copy after this step "
                                f"({getattr(e, 'strerror', None) or e}): Undo still takes it back, but Redo can bring "
                                f"it back only if the Studio can write its undo copies again by then (free some space "
                                f"on the data drive)")
                self._current = cur
                self._saved_now = False
                self._stamp = after
                self._redo_clear()
                self.version += 1
            files = [f for r in results for f in (r.get("files") or [])]
            if files:
                config.tidy_sidecars(files)
            # (this run's own writes of the source count, even when their command stopped later (a stopped recipe
            # lists no files), while the file is still what the last one left: written over since, it is someone
            # else's, and _check_source says so)
            wrote_source = bool(source) and ((bool(made) and _stamp(source) == mine[0])
                                             or (not made and any(_same(f, source) for f in files)))
            hid = self._record(lines, ok, results, by=by, kind="edit", changed=changed)
            if changed:
                self._push_step(held, held_dirty, hid)
            if wrote_source or made:                     # (the file holds that export, or another's: not the document)
                if wrote_source:
                    self._mark_source_clean()
                self._clean = None
                self._saved_now = False
            if changed or wrote_source or made:
                self._update_dirty()
            if changed:
                self.notify({"type": "changed", "version": self.version, "by": by})
            self._check_source()
            last = (results[-1]["message"] if results else "") + (f" ({note})" if note else "")
            out = {"ok": ok, "message": last, "results": results, "changed": changed, "files": files,
                   "version": self.version, "key": self.key()}
            if note:
                out["note"] = note
            if refused:
                name = os.path.basename(source)
                _, kind, seen_then = refused[0]
                now = self._seen()
                if now != seen_then:                 # (it changed again after that: the question is about it as it is)
                    kind, seen_then = (self.source_conflict or "changed"), now
                why = {"changed": f"{name} changed on disk since the Studio opened or saved it",
                       "exists": f"{source} already exists (saved earlier)",
                       "open": f"{name} is the file you have open (Save writes your whole document there)"}[kind]
                if asked or again[0]:
                    why = f"{name} changed on disk again since that question (an agent may still be writing it)"
                    out["again"] = True
                tail = ("an earlier step of this run wrote it, and the run stopped before writing over it again"
                        if made else "this would have written over it, so nothing was written there")
                out.update(ok=False, conflict=kind, path=source, seen=seen_then,
                           message=f"{why}: {tail}. Replace it with this export?")
            return out

    def undo(self, version: Optional[int] = None, steps: int = 1, outside: bool = False,
             ids: Optional[List[int]] = None, expect_doc: Optional[str] = None) -> Dict[str, Any]:
        """Takes back the newest step (or `steps` of them). version: only if the document is still at that
        version (a toast's Undo must undo its own step). outside: only steps made outside the Studio. ids: exactly
        the steps of those history entries (oldest first), which must be the newest ones. expect_doc: as for run."""
        with self.lock:
            self.check_outside()
            gone = self._not_open(expect_doc)
            if gone:
                return gone
            if self._linked_now():
                if version is not None or ids is not None or outside or (steps or 1) > 1:
                    return {**self._refused("the scene file was replaced by a link: nothing undone (Undo in the top "
                                            "bar puts the scene back first)"), "stale": True}
                return self._put_back()
            stale = "the scene changed since: nothing undone (Undo in the top bar takes back the newest step)"
            if version is not None and int(version) != self.version:
                return {**self._refused(stale), "stale": True}
            if not self._undo:
                return self._refused("nothing to undo")
            steps = max(1, min(int(steps or 1), UNDO_STEPS))
            if ids is not None:
                k, flat = 0, []
                while k < len(self._undo) and len(flat) < len(ids):
                    k += 1
                    flat = [h for _, _, hs in self._undo[-k:] for h in hs]
                if flat != [int(i) for i in ids]:
                    return {**self._refused(stale), "stale": True}
                steps = k
            if outside:
                top = self._undo[-steps:] if len(self._undo) >= steps else None
                if top is None or any((self._entry(h) or {}).get("kind") != "outside" for _, _, hs in top for h in hs):
                    return {**self._refused("the newest steps are not all changes made outside the Studio: "
                                            "nothing undone"), "stale": True}
            done = 0
            for _ in range(steps):
                if not self._undo:
                    break
                back, _, hids = self._undo[-1]
                try:
                    self._ensure_current()            # (so this step can be redone, if its copy was missing)
                except (OSError, C3DError):
                    pass
                now = (self._current, self.dirty, hids)
                try:
                    self._restore(back)               # (first: a failed restore leaves the steps as they were)
                except (OSError, C3DError) as e:
                    if not done:
                        return self._refused(f"error: cannot undo: {e}")
                    break
                self._undo.pop()
                if now[0] is not None:
                    self._redo.append(now)
                self._set_undone(hids, True)
                done += 1
            self._update_dirty()
            msg = "undone" if done == 1 else f"undone {done} steps"
            self._record(["(undo)"] * done, True,
                         [{"command": "(undo)", "ok": True, "message": msg if i == done - 1 else ""}
                          for i in range(done)], by="studio", kind="undo")
            self.notify({"type": "changed", "version": self.version, "by": "undo"})
            return {"ok": True, "message": msg, "results": [], "changed": True, "version": self.version,
                    "steps": done, "key": self.key()}

    def redo(self, version: Optional[int] = None, expect_doc: Optional[str] = None) -> Dict[str, Any]:
        with self.lock:
            self.check_outside()
            gone = self._not_open(expect_doc)
            if gone:
                return gone
            if version is not None and int(version) != self.version:
                return {**self._refused("the scene changed since: nothing redone"), "stale": True}
            if not self._redo:
                return self._refused("nothing to redo")
            fwd, _, hids = self._redo[-1]
            try:
                self._ensure_current()
            except (OSError, C3DError):
                pass
            now = (self._current, self.dirty, hids)
            try:
                self._restore(fwd)
            except (OSError, C3DError) as e:
                return self._refused(f"error: cannot redo: {e}")
            self._redo.pop()
            if now[0] is not None:
                self._undo.append(now)
            self._set_undone(hids, False)
            self._update_dirty()
            self._record(["(redo)"], True, [{"command": "(redo)", "ok": True, "message": "redone"}], by="studio",
                         kind="redo")
            self.notify({"type": "changed", "version": self.version, "by": "redo"})
            return {"ok": True, "message": "redone", "results": [], "changed": True, "version": self.version,
                    "key": self.key()}

    def _put_back(self) -> Dict[str, Any]:
        """Undo while a link is in place of the scene file: the scene as the Studio last saw it goes back in its
        place (the link is replaced, never followed); the undo steps and your edits stay as they were."""
        undone: Tuple[int, ...] = ()
        if self._current and os.path.exists(self._current):
            back = self._current
            msg = "the scene is back in its place (a link had been put there from outside the Studio)"
        elif self._undo:                             # (no copy after the last step: the scene as it was before it)
            back, _, undone = self._undo[-1]
            msg = ("the scene is back in its place as it was before your last step (a link had been put there from "
                   "outside the Studio right after that step, before the Studio could keep a copy of it)")
        else:
            return self._refused("error: the Studio has no copy of the scene to put back: remove the link")
        try:
            self._restore(back)
        except (OSError, C3DError) as e:
            return self._refused(f"error: cannot put the scene back: {e}")
        if undone:
            self._undo.pop()
            self._set_undone(undone, True)
            self._update_dirty()
        self._bad_stamp = None
        self.last_problem = None
        self._record(["(undo)"], True, [{"command": "(undo)", "ok": True, "message": msg}], by="studio", kind="undo")
        self.notify({"type": "problem", "version": self.version, "problem": None})
        self.notify({"type": "changed", "version": self.version, "by": "undo"})
        return {"ok": True, "message": msg, "results": [], "changed": True, "version": self.version, "key": self.key(),
                "put_back": True}

    def _update_dirty(self) -> None:
        """A model file is unsaved when the scene is not the state last opened or saved (undo can make it saved
        again, and undo past a save makes it unsaved)."""
        self.dirty = self.kind == "file" and not self._saved_now and (self._current is None
                                                                       or self._current != self._clean)

    def _refused(self, message: str) -> Dict[str, Any]:
        return {"ok": False, "message": message, "results": [], "changed": False, "files": [],
                "version": self.version, "key": self.key()}

    def key(self) -> str:
        """Which document is open, as the page names it (kind|scene|source, from info(); null for none)."""
        return "|".join("null" if v is None else str(v) for v in (self.kind, self.scene_path, self.source))

    def _seen(self) -> str:
        """The model file on disk as it is now ('none' when it is not there), as a conflict reply's seen: a forced
        write answered for that state is let through only while the file is still in it."""
        return _seen_of(_stamp(self.source) if self.kind == "file" and self.source else None)

    def _not_open(self, expect_doc: Optional[str], forced: bool = False) -> Optional[Dict[str, Any]]:
        """A request about a document that is no longer the open one (another was opened meanwhile, for example by
        another client) is refused: nothing is done. None when it still is, or when the request names none. A key
        this document had before your own Save As (was) still names it, except for a forced request (a Replace is
        about that exact file)."""
        if expect_doc is None or expect_doc == self.key():
            return None
        if not forced and expect_doc in self._was:
            return None
        return {**self._refused("another document is open now: nothing was done (that was about the one open "
                                "before)"), "stale": True}

    def _restore(self, copy_path: Optional[str]) -> None:
        if not copy_path:
            raise C3DError("that step has no copy to go back to")
        _copy(copy_path, self.scene_path)
        config.tidy_sidecars([self.scene_path])
        self._current = copy_path
        self._saved_now = False
        self._stamp = _stamp(self.scene_path)
        self.version += 1

    def _trim_undo(self) -> None:
        while len(self._undo) > UNDO_STEPS:
            old, _, _ = self._undo.pop(0)
            if self.kind != "file" or old != self._clean:   # (a file's saved state stays: 'unsaved' stays right)
                _unlink(old)

    def _redo_clear(self) -> None:
        for path, _, _ in self._redo:
            if self.kind != "file" or path != self._clean:
                _unlink(path)
        self._redo.clear()
        self._gone_undone.clear()                    # (undone steps can no longer come back)

    # ------------------------------------------------------------------ saving
    def save(self, force: bool = False, expect_doc: Optional[str] = None,
             seen: Optional[str] = None) -> Dict[str, Any]:
        """A model file: writes the scene back to it (same format; a Mixxer file stays a Mixxer file). A file that
        changed on disk since it was opened or saved (or a Chimera result's target that was already there) is not
        replaced unless force. A scene: nothing to do (it saves as it goes)."""
        with self.lock:
            self.check_outside()
            gone = self._not_open(expect_doc, forced=force)
            if gone:
                return gone
            if self._linked_now():
                return self._refused(f"error: not saved: {LINKED}")
            if self.kind != "file" or not self.source:
                return {"ok": True, "message": f"the scene saves as you change it ({self.scene_path})",
                        "path": self.scene_path, "version": self.version, "key": self.key()}
            name = os.path.basename(self.source)
            if os.path.isdir(self.source):
                return {"ok": False, "message": f"error: {self.source} is a folder now: use Save As", "key": self.key()}
            again = False
            if force and seen is not None and seen != self._seen():
                force, again = False, True           # (the file changed since that question: ask about it as it is now)
            if self.source_conflict and not force:
                if again:
                    msg = (f"{name} changed on disk again since that question (an agent may still be writing it): "
                           f"replace it with this version?")
                elif self.source_conflict == "exists":
                    msg = f"{self.source} already exists (saved earlier): replace it with this version?"
                else:
                    msg = (f"{name} changed on disk since the Studio opened or saved it (an agent may have written "
                           f"it): replace it with this version?")
                return {"ok": False, "conflict": self.source_conflict, "path": self.source, "message": msg,
                        "version": self.version, "key": self.key(), "seen": self._seen(),
                        **({"again": True} if again else {})}
            res = self._export_to(self.source)
            res["key"] = self.key()
            if not res["ok"]:
                return res
            if not _same(res["path"], self.source):
                res["ok"] = False
                res["message"] += f". It was written as {res['path']}, not {name}: use Save As to pick the name"
                return res
            self._settle_save(res)
            self._mark_source_clean()
            _remember(self.source)
            self.version += 1
            self.notify({"type": "saved", "version": self.version, "path": self.source})
            res["version"] = self.version
            return res

    def _settle_save(self, res: Dict[str, Any]) -> None:
        """After a write of the document to its file: saved, unless the format left objects out (then no state of
        the Studio's matches the file, and closing or quitting still asks). Saved also when the Studio could not keep
        an undo copy of this state: the file holds the scene as it is now, until the next change."""
        try:
            self._ensure_current()
        except (OSError, C3DError):
            pass
        left = bool(res.get("left_out"))
        self._clean = None if left else self._current
        self._saved_now = not left and self._current is None
        self._update_dirty()

    def save_as(self, path: str, replace: bool = False, expect_doc: Optional[str] = None) -> Dict[str, Any]:
        """.c3d: a copy of the scene, which the Studio then edits. A model file: the scene written as that file,
        which the Studio then edits (Save writes to it). An existing file is only replaced with replace=True."""
        path = os.path.abspath(os.path.expanduser(str(path)))
        ext = os.path.splitext(path)[1].lower()
        if ext not in OPENABLE:
            return {"ok": False, "message": f"error: save as one of {' '.join(OPENABLE)}, not {ext or path}"}
        if os.path.isdir(path):
            return {"ok": False, "message": f"error: {path} is a folder: give a file name"}
        if not os.path.isdir(os.path.dirname(path)):
            return {"ok": False, "message": f"error: no folder {os.path.dirname(path)}"}
        with self.lock:
            self.check_outside()
            gone = self._not_open(expect_doc, forced=replace)
            if gone:
                return gone
            own_scene = _same(path, self.scene_path)
            own_source = self.kind == "file" and _same(path, self.source)
            if not (ext in SCENE_EXTS and own_scene):
                try:
                    self._ready_for_steps()          # (the Studio edits the new file next: check before writing)
                except (OSError, C3DError) as e:
                    return {"ok": False, "message": f"error: not saved: {e}"}
            if os.path.exists(path) and not replace and (not (own_scene or own_source)
                                                         or (own_source and self.source_conflict)):
                return {"ok": False, "exists": True, "path": path,
                        "message": f"{os.path.basename(path)} already exists in {os.path.dirname(path)}: "
                                   f"replace it?"}
            before, was = self.key(), list(self._was)
            try:
                if ext in SCENE_EXTS:
                    res = self._save_as_scene(path, own_scene)
                else:
                    res = self._save_as_model(path)
            except (OSError, C3DError) as e:
                return {"ok": False, "message": f"error: cannot write {path}: {getattr(e, 'strerror', None) or e}"}
            if res.get("ok") and self.key() != before:   # (the same document under its new name: was)
                self._was = [k for k in was if k != self.key()][-19:] + [before]
            return res

    def _save_as_scene(self, path: str, own: bool) -> Dict[str, Any]:
        if own:
            return {"ok": True, "message": f"this is the scene being edited ({path})", "path": path,
                    "version": self.version}
        Scene.load(self.scene_path)                  # (never copy a scene that cannot be read over a file)
        _copy(self.scene_path, path, nofollow=True)
        config.tidy_sidecars([path])
        try:
            res = self._open_scene(path, agents=False)
        except (OSError, C3DError) as e:
            res = {"ok": False, "message": f"error: {e}"}
        if not res["ok"]:
            return self._written_not_switched(path, res["message"])
        res["message"] = f"saved as {path}: the Studio now edits that scene"
        res["path"] = path
        res["version"] = self.version
        return res

    def _written_not_switched(self, path: str, why: str) -> Dict[str, Any]:
        return {"ok": False, "written": True, "path": path, "version": self.version,
                "message": f"saved as {path}, but the Studio could not switch to it ({why}): it still edits "
                           f"{os.path.basename(self.source or self.scene_path)}"}

    def _save_as_model(self, path: str) -> Dict[str, Any]:
        from_scene = self.kind != "file"
        came_from = self.scene_path
        what = "the agents' scene" if self.agents_scene else os.path.basename(came_from)
        keeps = (f"they are still in {what} ({came_from}): open it again and Save As .glb to keep everything"
                 if from_scene else "Save As .glb keeps them")
        res = self._export_to(path, keeps=keeps)
        if not res["ok"]:
            return res
        written = res["path"]
        moved = "" if _same(written, path) else f" (written as {written})"
        if self.kind != "file":
            # a scene saved as a model: from now on the Studio edits that model (in a working scene of its own),
            # never the scene it came from
            try:
                opened = self._open_model(written)
            except (OSError, C3DError) as e:
                opened = {"ok": False, "message": f"error: {e}"}
            if not opened["ok"]:
                return self._written_not_switched(written, opened["message"])
            res["message"] = (f"saved as {written}: the Studio now edits that file (Save writes to it)" + moved
                              + res.get("note", ""))
            res["version"] = self.version
            if res.get("left_out"):                  # (the file now open never held them: the scene still does)
                res["kept_in"] = came_from
                res["not_in_file"] = res.pop("left_out")
            return res
        self.source = written
        self._settle_save(res)
        self.origin = None
        self._mark_source_clean()
        _remember(written)
        self.version += 1
        self.notify({"type": "saved", "version": self.version, "path": written})
        res["message"] = f"saved as {written}: Save now writes to it" + moved + res.get("note", "")
        res["version"] = self.version
        return res

    def _export_to(self, path: str, keeps: str = "Save As .glb keeps them") -> Dict[str, Any]:
        """Writes the whole document to a model file. Hidden objects are part of the document, so they go in too
        (export leaves hidden objects out: here it runs on a copy with them shown; the scene is not changed)."""
        from ..cli import run_lines
        ext = os.path.splitext(path)[1].lower().lstrip(".")
        stem = os.path.splitext(os.path.basename(path))[0]
        target = "mixxer" if ext == "glb" and stem.endswith("__mesh") else "blender"   # (as export names them)
        line = f"export {quote(path)} {target} --format {ext}"
        hidden = self._hidden_objects()
        if hidden:
            try:
                temp = self._new_copy("save")
                _copy(self.scene_path, temp, nofollow=True)
            except (OSError, C3DError) as e:
                return {"ok": False, "message": f"error: not written: the Studio could not make the copy it writes "
                                                f"the hidden objects from ({getattr(e, 'strerror', None) or e}). Free "
                                                f"some space on the data drive", "path": path, "files": [],
                        "results": [], "left_out": []}
            shows = [f"show {quote(n)}" for n, _ in hidden]
            try:
                ok, results = run_lines(shows + [line], temp)
            finally:
                _remove_scene_files(temp)
            results = [r for r in results if r.get("command") not in shows] or results
        else:
            ok, results = run_lines([line], self.scene_path)
        self._record([line], ok, results, by="studio", kind="file")
        files = [f for r in results for f in (r.get("files") or [])]
        if files:
            config.tidy_sidecars(files)
        msg = results[-1]["message"] if results else ""
        if ok and files and not _same(files[0], path):
            msg += f" (written as {files[0]})"
        fmt = ((results[-1].get("data") or {}).get("format") if results else None) or ext
        kinds = FORMAT_KINDS.get(str(fmt).lower(), EXPORT_KINDS)
        try:
            every = [(o.name, o.kind) for o in self.scene().objects.values() if o.kind in EXPORT_KINDS]
        except Exception:  # noqa: BLE001
            every = []
        if target == "mixxer":                       # (Mixxer takes one mesh: clouds only when there is no mesh)
            kinds = ("mesh",) if any(k == "mesh" for _, k in every) else ("points", "splats")
        names = [n for n, k in hidden if k in kinds]
        note = (f" (hidden objects are in the file too: {', '.join(names[:5])}{' ...' if len(names) > 5 else ''})"
                if ok and names else "")
        left_out = [n for n, k in every if k not in kinds] if ok else []
        if left_out:
            if target == "mixxer":
                note += f" (not in the file: {_names(left_out)}: Mixxer takes one mesh; {keeps})"
            else:
                note += (f" (not in the file: {_names(left_out)}: a .{fmt} cannot hold "
                         f"{_kinds_word([k for n, k in every if n in left_out])}; {keeps})")
        return {"ok": ok, "message": msg + note, "note": note, "path": files[0] if files else path, "files": files,
                "results": results, "left_out": left_out}

    def _hidden_objects(self) -> List[Tuple[str, str]]:
        try:
            return [(o.name, o.kind) for o in self.scene().objects.values()
                    if not o.visible and o.kind in EXPORT_KINDS]
        except Exception:  # noqa: BLE001
            return []

    # ------------------------------------------------------------------ reading
    def scene(self) -> Scene:
        """The scene as it is in the file now (loaded again only when the file changed). Not through a link put in
        place of the scene file (LINKED)."""
        with self.lock:
            if self._linked_now():
                raise C3DError(LINKED)
            now = _stamp(self.scene_path)
            if self._scene is None or now != self._scene_stamp:
                sc = Scene.load(self.scene_path)
                self._scene, self._scene_stamp = sc, now
                self._prints = {n: fingerprint(o, sc) for n, o in sc.objects.items()
                                if o.kind in ("mesh", "points", "splats")}
                if self.last_problem and now == self._stamp:
                    self.last_problem = None
            return self._scene

    def prints(self) -> Dict[str, str]:
        self.scene()
        return dict(self._prints)

    def _record(self, lines: List[str], ok: bool, results: List[Dict[str, Any]], by: str, kind: str = "edit",
                changed: bool = False) -> int:
        """A history entry. line_ok[i]: that line ran and was kept (True), failed or was not kept (False), or never
        ran (None). Pages are told (event 'history')."""
        self._hist_seq += 1
        line_ok: List[Optional[bool]] = [None] * len(lines)
        i, save_failed = 0, False
        for r in results:
            if r.get("command") == "(save)":
                save_failed = save_failed or not r.get("ok")
                continue
            if i < len(lines) and r.get("command", lines[i]) == lines[i]:
                line_ok[i] = bool(r.get("ok"))
                i += 1
        if save_failed:                              # (nothing of the run was kept)
            line_ok = [False if v else v for v in line_ok]
        self.history.append({"id": self._hist_seq, "time": time.time(), "by": by, "lines": list(lines),
                             "ok": bool(ok), "messages": [r.get("message", "") for r in results],
                             "line_ok": line_ok, "changed": bool(changed), "undone": False, "kind": kind})
        if len(self.history) > HISTORY_KEEP:
            gone = self.history[:-HISTORY_KEEP]
            self.copy_cut = self.copy_cut or bool(replay_lines(gone))
            self._gone_undone.update(e["id"] for e in gone             # (Redo can still bring these back)
                                     if e.get("undone") and replay_lines([{**e, "undone": False}]))
            self.hist_dropped += len(gone)
            del self.history[:-HISTORY_KEEP]
        self.notify({"type": "history", "id": self._hist_seq, "version": self.version})
        return self._hist_seq

    def _entry(self, hid: int) -> Optional[Dict[str, Any]]:
        for e in reversed(self.history):
            if e["id"] == hid:
                return e
        return None

    def _set_undone(self, hids: Tuple[int, ...], undone: bool) -> None:
        for hid in hids:
            e = self._entry(hid)
            if e is not None:
                e["undone"] = undone
            elif not undone and hid in self._gone_undone:
                self.copy_cut = True                 # (redone, but its entry was dropped: Copy does not have its lines)

    def info(self) -> Dict[str, Any]:
        name = os.path.basename(self.source or self.scene_path)
        return {"kind": self.kind, "scene": self.scene_path, "source": self.source, "name": name,
                "agents_scene": self.agents_scene, "origin": self.origin, "dirty": self.dirty,
                "source_exists": bool(self.source and os.path.exists(self.source)), "version": self.version,
                "can_undo": bool(self._undo) or self._linked_now(), "can_redo": bool(self._redo),
                "problem": self.last_problem, "was": list(self._was),
                "source_conflict": self.source_conflict}


# ---------------------------------------------------------------------- helpers

def _unlink(path: Optional[str]) -> None:
    if path:
        try:
            os.remove(path)
        except OSError:
            pass


def _remove_scene_files(path: str) -> None:
    """A scene file and the undo copies c3d keeps beside it."""
    folder, base = os.path.split(path)
    for p in [path] + [os.path.join(folder, f".{base}.undo{i}") for i in range(1, 4)]:
        _unlink(p)


def _slug(text: str) -> str:
    out = "".join(c if c.isalnum() or c in "-_" else "_" for c in text).strip("_")
    return out[:60] or "model"


def _is_agents_scene(path: str) -> bool:
    """path is the agents' scene. When the agents' scene path is itself a link, only that path is (never the file the
    link points to)."""
    from ..cli import default_scene_path
    try:
        agents = default_scene_path()
        if os.path.islink(agents):
            return os.path.abspath(path) == os.path.abspath(agents)
        return _same(path, agents)
    except (OSError, C3DError):
        return False


_RUN_DIR = re.compile(r"^\.run(\d+)-[0-9a-f]{8}$")               # <data>/scenes/studio/.run<pid>-<id>/: one open's own
_WORKING = re.compile(r"-run(\d+)-[0-9a-f]{8}\.c3d$")             # (a build of 2026-12-07 kept them flat)
_OPENING = re.compile(r"^opening-[0-9a-f]{8}-(\d+)\.c3d$")         # (an earlier build's half-made opens)


def _run_dir(path: str) -> Optional[str]:
    """The .run<pid>-<id> folder a working scene sits in (directly in <data>/scenes/studio), or None."""
    folder = os.path.dirname(os.path.abspath(path))
    parent = os.path.dirname(folder)
    if _RUN_DIR.match(os.path.basename(folder)) and os.path.basename(parent) == "studio" \
            and os.path.basename(os.path.dirname(parent)) == "scenes":
        return folder
    return None


def _is_working_scene(path: str) -> bool:
    return _run_dir(path) is not None or bool(_WORKING.search(os.path.basename(path)))


def _remove_working_scene(path: str) -> None:
    """A model's working scene: its whole folder (c3d's undo copies beside it too)."""
    folder = _run_dir(path)
    if folder:
        shutil.rmtree(folder, ignore_errors=True)
    else:
        _remove_scene_files(path)


def _pid_alive(pid: int) -> bool:
    """Is that process still running? Any doubt counts as running."""
    if pid == os.getpid():
        return True
    if os.name == "nt":                             # (os.kill would end it there)
        try:
            import ctypes
            k32 = ctypes.windll.kernel32            # type: ignore[attr-defined]
            h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return k32.GetLastError() == 5       # (access denied: it exists)
            try:
                code = ctypes.c_ulong()
                if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
                    return True
                return code.value == 259             # STILL_ACTIVE
            finally:
                k32.CloseHandle(h)
        except Exception:  # noqa: BLE001
            return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True


def _running(pid: int, path: str = "") -> bool:
    return _pid_alive(pid)


def _sweep_working_scenes(folder: str, keep: Tuple[Optional[str], ...] = ()) -> None:
    """Working scenes of Studio runs that are no longer running (a crash, a killed app). Only what the Studio can
    prove is its own (a name with the pid of a run that has ended), and never a scene in keep."""
    try:
        names = os.listdir(folder)
    except OSError:
        return
    kept = [k for k in keep if k]

    def keeping(p: str) -> bool:
        return any(_same(p, k) or os.path.dirname(os.path.abspath(k)) == os.path.abspath(p) for k in kept)

    for name in names:
        path = os.path.join(folder, name)
        m = _RUN_DIR.match(name) or _WORKING.search(name) or _OPENING.match(name)
        if not m or _pid_alive(int(m.group(1))) or keeping(path):
            continue
        if _RUN_DIR.match(name):
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
        else:
            _remove_scene_files(path)


def replay_lines(history: List[Dict[str, Any]]) -> List[str]:
    """The lines History Copy copies: the person's (and harnesses') edits that changed the scene and are not undone,
    only the lines that ran and were kept, oldest first. Pasted into the terminal they redo the session's steps."""
    out: List[str] = []
    for e in history:
        if e.get("kind") != "edit" or not e.get("changed") or e.get("undone"):
            continue
        oks = e.get("line_ok") or []
        out.extend(ln for i, ln in enumerate(e.get("lines") or []) if i < len(oks) and oks[i] is True)
    return out


def _names(names: List[str], n: int = 5) -> str:
    return ", ".join(names[:n]) + (f" +{len(names) - n} more" if len(names) > n else "")


def _kinds_word(kinds: List[str]) -> str:
    words = {"camera": "cameras", "light": "lights", "points": "point clouds", "splats": "splats", "mesh": "meshes"}
    got = [words[k] for k in dict.fromkeys(kinds) if k in words]
    return " or ".join(got) if got else "them"


def _remove_stale_runs(base: str) -> None:
    """Undo folders of Studio runs that are no longer running (a crash, a killed app)."""
    try:
        entries = os.listdir(base)
    except OSError:
        return
    for name in entries:
        pid = name.split("-", 1)[0]
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        path = os.path.join(base, name)
        if not _running(int(pid), path):
            shutil.rmtree(path, ignore_errors=True)


RECENT_MAX = 20


def recent_path() -> str:
    return os.path.join(config.data_dir(), "scenes", "studio", "recent.txt")


def recent() -> List[str]:
    """Files opened or saved lately, newest first (only ones still there; a damaged list reads as what it can)."""
    try:
        with open(recent_path(), "r", encoding="utf-8", errors="replace") as fh:
            items = [ln.strip() for ln in fh]
    except (OSError, ValueError, config.DataDirError):
        return []
    hidden = os.sep + os.path.join("scenes", "studio", "from-chimera") + os.sep   # (the Studio's private copies)
    return [p for p in items if p and hidden not in p and os.path.exists(p)]


def _remember(path: str) -> None:
    try:
        items = [p for p in recent() if os.path.realpath(p) != os.path.realpath(path)]
        items.insert(0, path)
        rp = recent_path()
        os.makedirs(os.path.dirname(rp), exist_ok=True)
        tmp = rp + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write("\n".join(items[:RECENT_MAX]) + "\n")
        os.replace(tmp, rp)
        config.tidy_sidecars([rp])
    except (OSError, ValueError, config.DataDirError):
        pass


def prefs_path() -> str:
    return os.path.join(config.data_dir(), "scenes", "studio", "prefs.json")


def _finite_float(text: str) -> Optional[float]:
    """A JSON number as read: one too big for a float (1e400) reads as None (JSON.stringify writes Infinity as null)."""
    f = float(text)
    return f if math.isfinite(f) else None


def _depth(v: Any) -> int:
    """How deeply lists and objects nest in v (1 for a flat one), counted without recursion (it stops counting a
    little past PREFS_DEPTH)."""
    deepest, todo = 0, [(v, 1)]
    while todo:
        x, d = todo.pop()
        if not isinstance(x, (dict, list)):
            continue
        deepest = max(deepest, d)
        if d > PREFS_DEPTH:
            break
        todo.extend((y, d + 1) for y in (x.values() if isinstance(x, dict) else x))
    return deepest


def load_prefs() -> Dict[str, Any]:
    """The page's settings (panel sizes, view options ...), kept here so they do not depend on the port. NaN and
    Infinity (which JSON cannot carry to the page) read as null, as JSON.stringify makes them; settings nested deeper
    than save_prefs keeps (only a hand edit makes them) read as none, so what GET sends is always what POST took."""
    try:
        with open(prefs_path(), "r", encoding="utf-8") as fh:
            data = json.load(fh, parse_constant=lambda _name: None, parse_float=_finite_float)
    except (OSError, ValueError, RecursionError, config.DataDirError):
        return {}
    return data if isinstance(data, dict) and _depth(data) <= PREFS_DEPTH else {}


def _prefs_size(prefs: Dict[str, Any]) -> int:
    """UTF-8 bytes of the compact JSON, as the page measures it (a lone surrogate the page sent counts too)."""
    return len(json.dumps(prefs, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "surrogatepass"))


def save_prefs(prefs: Dict[str, Any]) -> int:
    """Keeps the page's settings. Over PREFS_MAX the oldest command-history lines go first (so the other settings
    are never stuck behind a long history); returns how many went. The file is ASCII-escaped JSON, always valid."""
    if _depth(prefs) > PREFS_DEPTH:
        raise C3DError(f"the settings are nested too deeply (over {PREFS_DEPTH} levels)")
    try:
        json.dumps(prefs, allow_nan=False)
    except ValueError:
        raise C3DError("the settings hold a number JSON cannot carry (NaN or Infinity)") from None
    trimmed = 0
    hist = prefs.get("cmd-history")
    if _prefs_size(prefs) > PREFS_MAX and isinstance(hist, list) and hist:
        prefs = dict(prefs)
        lo, hi = 0, len(hist)                       # the fewest oldest lines to drop
        while lo < hi:
            mid = (lo + hi) // 2
            if _prefs_size({**prefs, "cmd-history": hist[mid:]}) > PREFS_MAX:
                lo = mid + 1
            else:
                hi = mid
        prefs["cmd-history"] = hist[lo:]
        trimmed = lo
    if _prefs_size(prefs) > PREFS_MAX:
        raise C3DError(f"the settings are too big (over {PREFS_MAX // 1024} KB)")
    text = json.dumps(prefs, separators=(",", ":"))
    rp = prefs_path()
    os.makedirs(os.path.dirname(rp), exist_ok=True)
    tmp = f"{rp}.tmp-{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, rp)
    except BaseException:
        _unlink(tmp)
        raise
    config.tidy_sidecars([rp])
    return trimmed

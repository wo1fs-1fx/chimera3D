"""Where Chimera3D keeps big things (models, renders, exports, caches, the default scene).

Resolution order for the data folder:
  1. env CHIMERA3D_DATA
  2. "data_dir" in chimera3d.json next to the package (project root), then ~/.chimera3d/config.json
  3. ~/Chimera3D_data

Source code stays small and local; anything large goes under the data folder, which on the
user's main Mac is the external SSD (see chimera3d.json). A data folder on a drive that is not
plugged in is never swapped for a folder on the system disk: what needs it stops with a
DataDirError (a C3DError, and an OSError for code that skips optional folders) that says
"plug it in, or set CHIMERA3D_DATA=<folder>". So is a folder that cannot be made.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .scene import C3DError

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(PACKAGE_DIR)
_CFG_CACHE: Optional[Dict[str, Any]] = None


class DataDirError(C3DError, OSError):
    """The data folder is not there (its drive is unplugged) or cannot be made. A C3DError (commands show the
    message) and an OSError (code that only skips an optional folder, like the user recipes, keeps going)."""


def _read_json(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def settings() -> Dict[str, Any]:
    global _CFG_CACHE
    if _CFG_CACHE is None:
        cfg: Dict[str, Any] = {}
        cfg.update(_read_json(os.path.join(os.path.expanduser("~"), ".chimera3d", "config.json")))
        cfg.update(_read_json(os.path.join(PROJECT_DIR, "chimera3d.json")))
        _CFG_CACHE = cfg
    return _CFG_CACHE


def drive_root(path: str) -> Optional[str]:
    """The mount point of the removable drive a path is on: /Volumes/<name> (macOS), /media/<user>/<name>,
    /run/media/<user>/<name> or /mnt/<name> (Linux), or the drive letter (Windows); None for other paths."""
    p = os.path.abspath(os.path.expanduser(path))
    if os.name == "nt":
        drive = os.path.splitdrive(p)[0]
        return drive + "\\" if drive else None
    parts = p.split(os.sep)
    if len(parts) > 2 and parts[1] == "Volumes" and sys.platform == "darwin":
        return os.sep.join(parts[:3])
    if len(parts) > 3 and parts[1] == "media":
        return os.sep.join(parts[:4])
    if len(parts) > 4 and parts[1] == "run" and parts[2] == "media":
        return os.sep.join(parts[:5])
    if len(parts) > 2 and parts[1] == "mnt":
        return os.sep.join(parts[:3])
    return None


def drive_missing(path: str) -> Optional[str]:
    """The drive's mount point when the drive a path is on is not connected (on macOS a leftover folder in
    /Volumes that is no mount counts as not connected: writing there would fill the system disk), else None."""
    root = drive_root(path)
    if not root:
        return None
    if os.name == "nt":
        return None if os.path.isdir(root) else root
    if os.path.islink(root):                     # (/Volumes/Macintosh HD is a link to /)
        return None if os.path.isdir(root) else root
    if not os.path.isdir(root):
        return root
    if sys.platform == "darwin" and not os.path.ismount(root):
        return root
    return None


def data_dir() -> str:
    """The data folder (made if needed). Raises DataDirError when its drive is not connected or it cannot be
    made; never falls back to the system disk on its own."""
    env = os.environ.get("CHIMERA3D_DATA")
    if env:
        d, where = os.path.expanduser(env), "CHIMERA3D_DATA"
    else:
        d = settings().get("data_dir") or ""
        d, where = (os.path.expanduser(d), "chimera3d.json") if d else ("", "")
        if not d:
            d = os.path.join(os.path.expanduser("~"), "Chimera3D_data")
    fix = (f"plug it in, or set CHIMERA3D_DATA=<folder> (like ~/Chimera3D_data) to work without it"
           if where else "set CHIMERA3D_DATA=<a folder you can write>")
    gone = drive_missing(d)
    if gone:
        raise DataDirError(f"the data folder {d} ({where}) is not there: its drive {gone} is not connected. {fix}")
    try:
        os.makedirs(d, exist_ok=True)
    except OSError as e:
        raise DataDirError(f"the data folder {d}{f' ({where})' if where else ''} cannot be made "
                           f"({e.strerror or e}). {fix}") from None
    if not os.path.isdir(d):
        raise DataDirError(f"the data folder {d} is not a folder. {fix}")
    return d


def data_dir_problem() -> Optional[str]:
    """Why the data folder cannot be used right now, or None (for doctor)."""
    try:
        data_dir()
    except DataDirError as e:
        return str(e)
    return None


def sub(name: str) -> str:
    d = os.path.join(data_dir(), name)
    if not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)
        tidy_sidecars([d])                  # (a new folder on exFAT gets a '._' companion too)
    return d


def models_dir() -> str:
    return os.environ.get("CHIMERA3D_MODELS") or sub("models")


def renders_dir() -> str:
    return sub("renders")


def out_dir() -> str:
    return sub("out")


def cache_dir() -> str:
    return sub("cache")


def scratch_dir() -> str:
    return sub("scratch")


def temp_parent() -> Optional[str]:
    """Where Chimera3D's own temp folders and files go (Blender/Draco jobs, a .c3d being packed): scratch/ in
    the data folder (the SSD on the main Mac), so a big job or a killed run never fills the system disk; None
    (the system temp folder) when the data folder is not there."""
    try:
        return scratch_dir()
    except OSError:
        return None


def installed_models(root: Optional[str] = None) -> List[str]:
    """Depth models found in the models folder: the top folder name of each *.onnx (da3-small, moge2-vits);
    a model file lying in the folder itself is listed by its file name."""
    root = root or models_dir()
    found = set()
    try:
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if not x.startswith(".")]
            for f in files:
                if f.lower().endswith(".onnx") and not f.startswith("._"):
                    rel = os.path.relpath(os.path.join(d, f), root)
                    top = rel.split(os.sep, 1)[0]
                    found.add(top)
    except OSError:
        return []
    return sorted(found)


def blender_path() -> Optional[str]:
    """Locate a Blender executable (for optional high-quality renders / .blend export)."""
    cand = [os.environ.get("CHIMERA3D_BLENDER"), settings().get("blender"),
            "/Applications/Blender.app/Contents/MacOS/Blender", shutil.which("blender"),
            r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe",
            "/usr/bin/blender", "/snap/bin/blender"]
    for c in cand:
        if c and os.path.exists(c):
            return c
    return None


def setting(key: str, default: Any = None) -> Any:
    return settings().get(key, default)


# --------------------------------------------------------------------------
# macOS '._name' sidecars
# --------------------------------------------------------------------------
# On exFAT/FAT drives macOS keeps a file's extended attributes in an AppleDouble file
# '._<name>' next to it (one per file and folder; each takes a whole cluster, 1 MB on the SSD).
# They hold nothing Chimera3D needs, so files we write under the data folder lose theirs.

APPLEDOUBLE_MAGIC = b"\x00\x05\x16\x07"


def is_under(path: str, root: str) -> bool:
    try:
        p, r = os.path.realpath(path), os.path.realpath(root)
        return os.path.commonpath([p, r]) == r
    except (ValueError, OSError):
        return False


def is_sidecar(path: str) -> bool:
    """A real AppleDouble file (by its magic number), not just any name starting with '._'."""
    if not os.path.basename(path).startswith("._") or os.path.islink(path) or not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == APPLEDOUBLE_MAGIC
    except OSError:
        return False


def tidy_sidecars(paths: Iterable[str]) -> int:
    """Remove the '._<name>' companions of the given files and of their folders up to the data folder.
    Only paths under data_dir() are touched. Returns how many were removed; never raises."""
    try:
        root = os.path.realpath(data_dir())
    except OSError:
        return 0
    removed, seen = 0, set()
    for p in paths or []:
        if not p:
            continue
        try:
            cur = os.path.realpath(os.path.abspath(os.path.expanduser(str(p))))
        except (OSError, ValueError, TypeError):
            continue
        if not is_under(cur, root):
            continue
        while cur != root and is_under(cur, root):
            parent, base = os.path.split(cur)
            if not base or parent == cur:
                break
            side = os.path.join(parent, "._" + base)
            if side not in seen:
                seen.add(side)
                if is_sidecar(side):
                    try:
                        os.remove(side)
                        removed += 1
                    except OSError:
                        pass
            cur = parent
    return removed


def sidecars(root: Optional[str] = None, limit: int = 1_000_000) -> List[str]:
    """Every AppleDouble '._*' file under the data folder (or root)."""
    root = root or data_dir()
    found: List[str] = []
    for d, dirs, files in os.walk(root):
        for f in files:
            if f.startswith("._"):
                p = os.path.join(d, f)
                if is_sidecar(p):
                    found.append(p)
                    if len(found) >= limit:
                        return found
    return found


def disk_bytes(path: str) -> int:
    """Space a file takes on disk (whole clusters), or its size where that is unknown."""
    try:
        st = os.stat(path)
    except OSError:
        return 0
    blocks = getattr(st, "st_blocks", None)
    return int(blocks) * 512 if blocks else int(st.st_size)


def remove_sidecars(root: Optional[str] = None) -> Tuple[int, int]:
    """Delete every '._*' sidecar under the data folder -> (count, bytes freed)."""
    n, freed = 0, 0
    for p in sidecars(root):
        size = disk_bytes(p)
        try:
            os.remove(p)
        except OSError:
            continue
        n += 1
        freed += size
    return n, freed

"""Chimera's chat results, read-only: the 3D files Heads (and engines) returned in Chimera's chats.

Chimera keeps each chat in <Chimera data>/sessions/<chat>.json (messages[].files[] = {id, name, mime, bytes},
messages[].plugin = the Head) and the bytes in sessions/files/<chat>/<id> (no extension). Both are written whole, so
reading them is safe while Chimera runs; nothing here ever writes there. The Studio opens a COPY of a result; Save
then writes into Chimera3D's out folder under the same name, where the mesh-tweaks Head finds a model by name.
"""
from __future__ import annotations

import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

MODEL_EXTS = (".glb", ".gltf", ".obj", ".ply", ".stl", ".spz", ".splat")
_HEX = re.compile(r"^[0-9a-f]{6,64}$")
PREFIX = "chimera:"


def base_dir() -> str:
    """Where Chimera's data folder should be: $CHIMERA_DATA (the folder Chimera runs with as --data-dir, the one that
    holds sessions/), else the system's place for it. Not checked."""
    if os.environ.get("CHIMERA_DATA"):
        return os.path.expanduser(os.environ["CHIMERA_DATA"])
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/Chimera")
    if os.name == "nt":
        return os.path.join(os.environ.get("APPDATA", ""), "Chimera")
    return os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "Chimera")


def looked_in() -> str:
    """The folder the Studio looks in for Chimera's chats (said when it finds none)."""
    return os.path.join(base_dir(), "sessions")


def data_dir() -> Optional[str]:
    """Chimera's data folder (where its chats live), or None when Chimera is not on this computer."""
    base = base_dir()
    return base if os.path.isdir(os.path.join(base, "sessions")) else None


def _is_3d(name: str, mime: str) -> bool:
    return mime.startswith("model/") or os.path.splitext(name.lower())[1] in MODEL_EXTS


def results(limit: int = 60, chats: int = 80) -> List[Dict[str, Any]]:
    """The newest 3D files in Chimera's chats (newest first): {chat, file, name, mime, bytes, title, plugin, time,
    path, ref}. ref ('chimera:<chat>/<file>') is what /api/open takes."""
    base = data_dir()
    if not base:
        return []
    sessions = os.path.join(base, "sessions")
    try:
        names = [n for n in os.listdir(sessions) if n.endswith(".json") and _HEX.match(n[:-5])]
    except OSError:
        return []
    names.sort(key=lambda n: _mtime(os.path.join(sessions, n)), reverse=True)
    out: List[Dict[str, Any]] = []
    for n in names[:chats]:
        chat = n[:-5]
        try:
            with open(os.path.join(sessions, n), "r", encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict):
            continue
        title = str(d.get("title") or "")[:120]
        for m in d.get("messages") or []:
            if not isinstance(m, dict) or m.get("role") != "assistant":
                continue
            for f in m.get("files") or []:
                if not isinstance(f, dict):
                    continue
                fid, name, mime = str(f.get("id") or ""), str(f.get("name") or ""), str(f.get("mime") or "")
                if not _HEX.match(fid) or not name or not _is_3d(name, mime):
                    continue
                path = os.path.join(sessions, "files", chat, fid)
                if not os.path.isfile(path):
                    continue
                out.append({"chat": chat, "file": fid, "name": os.path.basename(name), "mime": mime,
                            "bytes": int(f.get("bytes") or _size(path)), "title": title,
                            "plugin": str(m.get("plugin") or ""), "time": _when(m.get("at")) or _mtime(path),
                            "path": path, "ref": f"{PREFIX}{chat}/{fid}"})
    out.sort(key=lambda r: -r["time"])
    return out[:limit]


def find(ref: str) -> Optional[Dict[str, Any]]:
    """The result a 'chimera:<chat>/<file>' reference names (only files Chimera lists in a chat), or None."""
    if not ref.startswith(PREFIX):
        return None
    chat, _, fid = ref[len(PREFIX):].partition("/")
    if not _HEX.match(chat) or not _HEX.match(fid):
        return None
    for r in results(limit=10_000, chats=10_000):
        if r["chat"] == chat and r["file"] == fid:
            return r
    return None


def safe_name(name: str) -> str:
    stem, ext = os.path.splitext(os.path.basename(name))
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "model"
    ext = ext.lower() if ext.lower() in MODEL_EXTS else ".glb"
    return stem[:80] + ext


def _mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def _size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _when(value: Any) -> float:
    """A message's 'at' (an ISO time or a number) as seconds since 1970, or 0."""
    if isinstance(value, (int, float)):
        return float(value) / (1000.0 if value > 1e11 else 1.0)
    if isinstance(value, str) and value:
        from datetime import datetime
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return 0.0
    return 0.0

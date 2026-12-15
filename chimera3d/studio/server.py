"""The Studio's local web server: the page (static/) and the JSON API it uses, which other harnesses can use too.

Safety: it listens on 127.0.0.1 only; every /api/ call needs the run's token (header X-C3D-Token; a GET may give
?token= where a browser cannot set headers: EventSource, <img>); the Host header must be this server (no DNS
rebinding); POSTs must be JSON with the token in the header (a web page elsewhere cannot send them without a CORS
preflight, which only --allow-origin origins pass). A request's body is always read (or the connection closed) before
it is answered, so no body is ever read as a request of its own. A request's line, headers and declared body must
arrive within HEAD_SECONDS (the work after that may take as long as it takes), and at MAX_CONNECTIONS open the oldest
connection that has not shown the token is dropped to make room: connections that showed it keep their place, so
nothing without the token can lock the page out. The API endpoints are listed in docs/STUDIO.md.
"""
from __future__ import annotations

import hmac
import json
import mimetypes
import os
import queue
import secrets
import socket
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlsplit

from .. import __version__, config
from ..scene import C3DError
from . import chimera
from . import document as D
from . import geometry as G

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
PICTURE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
                 ".gif": "image/gif"}
MAX_BODY = 1 << 20
HEAD_SECONDS = 20          # a request's line, headers and body must arrive within this (idle keep-alive included)
MAX_CONNECTIONS = 64       # open at once (each page holds its event stream and a few fetches)
SANDBOX = "default-src 'none'; sandbox"                 # (data the API serves is never a page)


class Studio:
    """One Studio run: the document, the token, the page's event streams."""

    def __init__(self, token: Optional[str] = None, allow_origins: Optional[List[str]] = None):
        self.token = token or secrets.token_urlsafe(24)
        self.allow_origins = [o.rstrip("/") for o in (allow_origins or []) if o]
        self.listeners: List["queue.Queue[Dict[str, Any]]"] = []
        self.listeners_lock = threading.Lock()
        self.doc = D.Document(notify=self.broadcast)
        self.produced: set = set()               # files this run wrote (renders, exports): /api/file serves them
        self.port = 0
        self.stopping = threading.Event()
        self.choices_cache: Optional[Dict[str, Any]] = None

    def broadcast(self, event: Dict[str, Any]) -> None:
        with self.listeners_lock:
            for q in list(self.listeners):
                try:
                    q.put_nowait(event)
                except queue.Full:
                    pass

    def watch(self) -> None:
        """Polls the scene file twice a second for changes made outside the Studio, and Chimera's chats every few
        seconds for new 3D results (the page offers to open them)."""
        seen = None
        tick = 0
        while not self.stopping.wait(0.5):
            try:
                self.doc.check_outside()
                if (self.doc.last_problem or "").startswith("watching the scene"):
                    self.doc.last_problem = None
                    self.broadcast({"type": "problem", "version": self.doc.version, "problem": None})
            except Exception as e:  # noqa: BLE001 - keep watching; the page shows the problem
                msg = f"watching the scene: {type(e).__name__}: {e}"
                if self.doc.last_problem != msg:
                    self.doc.last_problem = msg
                    self.broadcast({"type": "problem", "version": self.doc.version, "problem": msg})
            tick += 1
            if tick % 6:
                continue
            try:
                found = chimera.results(limit=8, chats=12)
            except Exception:  # noqa: BLE001 - Chimera's files are its own business: never stop for them
                continue
            refs = {r["ref"] for r in found}
            if seen is None:
                seen = refs                       # what was there when the Studio started is not news
                continue
            for r in found:
                if r["ref"] not in seen:
                    self.broadcast({"type": "chimera-result", "ref": r["ref"], "name": r["name"],
                                    "plugin": r["plugin"], "title": r["title"], "bytes": r["bytes"]})
            seen |= refs

    def choices(self) -> Dict[str, Any]:
        if self.choices_cache is not None:
            return self.choices_cache
        from ..cli import LOAD_ERRORS
        made = G.choices()
        if not LOAD_ERRORS:                      # (a registry that loaded only in part is asked again next time)
            self.choices_cache = made
        return made

    def state(self) -> Dict[str, Any]:
        doc = self.doc
        with doc.lock:
            info = doc.info()
            try:
                scene = G.summary(doc.scene(), doc.prints())
            except Exception as e:  # noqa: BLE001
                scene = None
                info["problem"] = f"cannot read the scene: {e}"
            return {"studio": __version__, "doc": info, "scene": scene, "choices": self.choices(),
                    "history": doc.history[-80:], "history_older": max(0, len(doc.history) - 80) + doc.hist_dropped,
                    "copy": {"lines": D.replay_lines(doc.history), "cut": doc.copy_cut},
                    "data_dir": _data_dir(), "recent": D.recent()[:12], "places": places(),
                    "chimera_looked": chimera.looked_in(), "embed_origins": list(self.allow_origins)}


def _data_dir() -> Optional[str]:
    try:
        return config.data_dir()
    except config.DataDirError:
        return None


def places() -> List[Dict[str, str]]:
    out = []
    d = _data_dir()
    if d:
        try:
            o = config.out_dir()                 # (made when missing: Save As offers it first)
        except OSError:
            o = os.path.join(d, "out")
        out.append({"key": "out", "label": "Chimera3D exports", "path": o})
    c = chimera.data_dir()
    if c:
        out.append({"key": "chimera", "label": "Chimera chats", "path": os.path.join(c, "sessions")})
    out.append({"key": "downloads", "label": "Downloads", "path": os.path.expanduser("~/Downloads")})
    out.append({"key": "home", "label": "Home", "path": os.path.expanduser("~")})
    return out


def list_files(folder: str, depth: int = 3, limit: int = 400) -> List[Dict[str, Any]]:
    """Scenes and model files under folder (newest first), skipping hidden files and macOS '._' companions."""
    found: List[Dict[str, Any]] = []

    def walk(path: str, left: int) -> None:
        try:
            entries = list(os.scandir(path))
        except OSError:
            return
        for e in entries:
            if e.name.startswith(".") or len(found) >= limit * 4:
                continue
            try:
                if e.is_dir(follow_symlinks=False):
                    if left > 1 and e.name not in ("node_modules", "__pycache__", ".git"):
                        walk(e.path, left - 1)
                elif os.path.splitext(e.name)[1].lower() in D.OPENABLE:
                    st = e.stat()
                    found.append({"path": e.path, "name": e.name, "size": st.st_size, "mtime": st.st_mtime,
                                  "folder": os.path.dirname(e.path)})
            except OSError:
                continue

    walk(folder, depth)
    found.sort(key=lambda f: -f["mtime"])
    return found[:limit]


# ---------------------------------------------------------------------- the HTTP side

class Handler(BaseHTTPRequestHandler):
    server_version = "Chimera3DStudio/" + __version__
    protocol_version = "HTTP/1.1"
    timeout = 30                            # any one read or write (the event stream pings every 15 s)
    studio: Studio = None  # type: ignore[assignment]   (set on the class made for each server)
    _body_pending = False                   # a declared body not read yet: the reply closes the connection
    _head_timer: Optional[threading.Timer] = None
    _gate: Optional[Dict[str, Any]] = None
    _late = False

    def handle_one_request(self) -> None:
        self._body_pending = False
        self._late = False
        # one deadline for everything a request sends before it runs: its line, its headers and a POST's body. The
        # gate settles the race between the timer and the request: a request that was in time always runs, and a
        # late one never does (the timer is handed its own gate, so it can never touch the next request).
        gate = {"lock": threading.Lock(), "in": False, "late": False}
        self._gate = gate
        timer = threading.Timer(HEAD_SECONDS, self._too_slow, args=(gate,))
        timer.daemon = True
        self._head_timer = timer
        mark = getattr(self.server, "mark", None)
        if mark is not None and mark(self.connection) is False:
            self.close_connection = True             # (dropped to make room: start nothing more on it)
            return
        timer.start()
        try:
            super().handle_one_request()
        finally:
            timer.cancel()

    def parse_request(self) -> bool:
        ok = super().parse_request()
        if ok:
            self._body_pending = bool(self.headers.get("Transfer-Encoding")) or self._length() != 0
            mark = getattr(self.server, "mark", None)
            if mark is not None and self._host_ok() and self._token_ok(parse_qs(urlsplit(self.path).query),
                                                                       header_only=self.command == "POST"):
                # it showed the token: it keeps its place when the server is full. Dropped just before (to make
                # room): its request never runs, so a client can safely send it again
                if mark(self.connection, trusted=True) is False:
                    self.close_connection = True
                    return False
        if not (ok and self.command == "POST" and self._body_pending):
            self._late = not self._arrived()        # (a POST's body is still to come: do_POST ends the deadline)
        return ok

    def _length(self) -> int:
        """The declared body length: 0 when none, -1 when it is not plain digits (a number too long to read, past the
        leading zeros, counts as too large)."""
        v = (self.headers.get("Content-Length") or "").strip()
        if not v:
            return 0
        if not (v.isascii() and v.isdigit()):
            return -1
        v = v.lstrip("0") or "0"
        return int(v) if len(v) <= 18 else MAX_BODY + 1

    def _arrived(self) -> bool:
        """The whole request is in: the deadline ends. False when it had already gone off."""
        gate = self._gate
        if gate is None:
            return True
        with gate["lock"]:
            if gate["late"]:
                return False
            gate["in"] = True
        if self._head_timer is not None:
            self._head_timer.cancel()
        return True

    def _too_slow(self, gate: Dict[str, Any]) -> None:
        with gate["lock"]:
            if gate["in"]:
                return
            gate["late"] = True
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet: the page shows what happened
        if os.environ.get("C3D_STUDIO_LOG"):
            sys.stderr.write("studio: " + (fmt % args) + "\n")

    # ---- checks
    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").lower()
        port = self.studio.port
        return host in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}")

    def _origin(self) -> Optional[str]:
        o = self.headers.get("Origin")
        return o.rstrip("/") if o else None

    def _origin_ok(self) -> bool:
        o = self._origin()
        if o is None:                     # not a browser (a harness, curl): the token is what counts
            return True
        port = self.studio.port
        return o in (f"http://127.0.0.1:{port}", f"http://localhost:{port}") or o in self.studio.allow_origins

    def _token_ok(self, query: Dict[str, List[str]], header_only: bool = False) -> bool:
        given = self.headers.get("X-C3D-Token") or ("" if header_only else (query.get("token") or [""])[0])
        return bool(given) and hmac.compare_digest(given.encode(), self.studio.token.encode())

    # ---- replies
    def _cors(self) -> None:
        o = self._origin()
        if o and o in self.studio.allow_origins:
            self.send_header("Access-Control-Allow-Origin", o)
            self.send_header("Vary", "Origin")

    def _send(self, status: int, body: bytes, ctype: str, extra: Optional[Dict[str, str]] = None) -> None:
        headers = {"Content-Type": ctype, "Content-Length": str(len(body)), "X-Content-Type-Options": "nosniff",
                   "Referrer-Policy": "no-referrer", **(extra or {})}
        if self._body_pending:
            headers["Connection"] = "close"
        for k, v in headers.items():                 # (checked before anything is sent)
            _header_value(v)
        self.send_response(status)
        for k, v in headers.items():
            self.send_header(k, v)
        self._cors()
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj, default=_jsonable, separators=(",", ":")).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8", {"Cache-Control": "no-store"})

    def _error(self, status: int, message: str) -> None:
        self._json({"ok": False, "message": f"error: {message}"}, status)

    # ---- methods
    def do_OPTIONS(self) -> None:  # CORS preflight, only for --allow-origin harnesses
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "wrong host")
        o = self._origin()
        if not o or o not in self.studio.allow_origins:
            return self._error(HTTPStatus.FORBIDDEN, "origin not allowed")
        self.send_response(HTTPStatus.NO_CONTENT)
        if self._body_pending:
            self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", o)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-C3D-Token")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Vary", "Origin")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "wrong host")
        url = urlsplit(self.path)
        path, query = unquote(url.path), parse_qs(url.query)
        if not path.startswith("/api/"):
            return self._static(path)
        if not self._token_ok(query):
            return self._error(HTTPStatus.UNAUTHORIZED, "missing or wrong token")
        try:
            if path == "/api/state":
                return self._json(self.studio.state())
            if path.startswith("/api/geometry/"):
                return self._geometry(path[len("/api/geometry/"):], query)
            if path.startswith("/api/image/"):
                return self._image(path[len("/api/image/"):])
            if path == "/api/file":
                return self._file((query.get("path") or [""])[0])
            if path == "/api/files":
                return self._files(query)
            if path == "/api/chimera":
                return self._json({"ok": True, "chimera": chimera.data_dir(),
                                   "results": [{k: v for k, v in r.items() if k != "path"} for r in chimera.results()]})
            if path == "/api/events":
                return self._events()
            if path == "/api/ping":
                return self._json({"ok": True, "studio": __version__, "version": self.studio.doc.version})
            if path == "/api/prefs":
                return self._json({"ok": True, "prefs": D.load_prefs()})
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as e:  # noqa: BLE001
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(e).__name__}: {e}")
        return self._error(HTTPStatus.NOT_FOUND, f"no {path}")

    def do_POST(self) -> None:
        if self._late:
            self.close_connection = True
            return
        # the body first, whatever the answer: a refused request must not leave it to be read as the next one
        if self.headers.get("Transfer-Encoding"):
            return self._error(HTTPStatus.NOT_IMPLEMENTED, "send the body with Content-Length")
        n = self._length()
        if n < 0:
            return self._error(HTTPStatus.BAD_REQUEST, "a bad Content-Length")
        if n > MAX_BODY:
            return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "body too large")
        raw = self.rfile.read(n) if n else b""
        if len(raw) < n or not self._arrived():               # (cut off, or in later than the deadline: never run)
            self.close_connection = True
            return
        self._body_pending = False
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "wrong host")
        if not self._origin_ok():
            return self._error(HTTPStatus.FORBIDDEN, "origin not allowed")
        url = urlsplit(self.path)
        path, query = unquote(url.path), parse_qs(url.query)
        if not self._token_ok(query, header_only=True):
            return self._error(HTTPStatus.UNAUTHORIZED, "missing or wrong token (POSTs need the X-C3D-Token header)")
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            return self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send JSON (Content-Type: application/json)")
        try:
            body = json.loads(raw or b"{}")
        except (ValueError, RecursionError):                    # (RecursionError: nested thousands deep)
            return self._error(HTTPStatus.BAD_REQUEST, "the body is not JSON")
        if not isinstance(body, dict):
            return self._error(HTTPStatus.BAD_REQUEST, "send a JSON object")
        doc = self.studio.doc
        try:
            if path == "/api/run":
                lines = body.get("lines")
                if isinstance(lines, str):
                    lines = [lines]
                if not isinstance(lines, list) or not all(isinstance(x, str) for x in lines) or len(lines) > 200:
                    return self._error(HTTPStatus.BAD_REQUEST, "give lines: a list of command lines")
                res = doc.run(lines, by=str(body.get("by") or "studio")[:20], force_source=body.get("force") is True,
                              expect_doc=_opt_str(body.get("doc")), seen=_opt_str(body.get("seen")),
                              answers=_opt_answers(body.get("answers")))
                self.studio.produced.update(res.get("files") or [])
                return self._reply(res)
            if path == "/api/undo":
                ids = body.get("ids")
                if ids is not None and not (isinstance(ids, list) and 0 < len(ids) <= D.UNDO_STEPS
                                            and all(_opt_int(i) is not None for i in ids)):
                    return self._error(HTTPStatus.BAD_REQUEST, "ids is a list of history ids")
                return self._reply(doc.undo(version=_opt_int(body.get("version")),
                                            steps=_opt_int(body.get("steps")) or 1, outside=body.get("outside") is True,
                                            ids=[_opt_int(i) for i in ids] if ids is not None else None,
                                            expect_doc=_opt_str(body.get("doc"))))
            if path == "/api/redo":
                return self._reply(doc.redo(version=_opt_int(body.get("version")),
                                            expect_doc=_opt_str(body.get("doc"))))
            if path == "/api/open":
                return self._reply(doc.open(str(body.get("path") or "")))
            if path == "/api/open-agents":
                return self._reply(doc.open_agents_scene())
            if path == "/api/save":
                return self._reply(doc.save(force=body.get("force") is True, expect_doc=_opt_str(body.get("doc")),
                                            seen=_opt_str(body.get("seen"))))
            if path == "/api/save-as":
                return self._reply(doc.save_as(str(body.get("path") or ""), replace=body.get("replace") is True,
                                               expect_doc=_opt_str(body.get("doc")), seen=_opt_str(body.get("seen"))))
            if path == "/api/prefs":
                prefs = body.get("prefs")
                if not isinstance(prefs, dict):
                    return self._error(HTTPStatus.BAD_REQUEST, "give prefs: a JSON object")
                try:
                    trimmed = D.save_prefs(prefs)
                except OSError as e:
                    return self._json({"ok": False, "message": f"error: cannot keep the settings: {e}"})
                return self._json({"ok": True, **({"trimmed": trimmed} if trimmed else {})})
            if path == "/api/export":
                return self._export(body)
            if path == "/api/render":
                return self._render(body)
            if path == "/api/reveal":
                return self._reveal(str(body.get("path") or ""))
            if path == "/api/shutdown":
                self._json({"ok": True, "message": "stopping"})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
        except (BrokenPipeError, ConnectionResetError):
            return
        except C3DError as e:
            return self._json({"ok": False, "message": f"error: {e}"})
        except Exception as e:  # noqa: BLE001
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(e).__name__}: {e}")
        return self._error(HTTPStatus.NOT_FOUND, f"no {path}")

    # ---- endpoints
    def _reply(self, res: Dict[str, Any]) -> None:
        out = dict(res)
        out["doc"] = self.studio.doc.info()
        out.setdefault("key", self.studio.doc.key())      # (run, undo, redo and save set it under the lock)
        self._json(out)

    def _static(self, path: str) -> None:
        if self.command not in ("GET", "HEAD"):
            return self._error(HTTPStatus.METHOD_NOT_ALLOWED, "GET only")
        rel = "index.html" if path in ("/", "/index.html") else path.lstrip("/")
        try:
            full = os.path.realpath(os.path.join(STATIC, rel))
            ok = full.startswith(os.path.realpath(STATIC) + os.sep) and os.path.isfile(full)
        except (ValueError, OSError):                 # (a NUL byte, a name too long ...)
            ok = False
        if not ok:
            return self._error(HTTPStatus.NOT_FOUND, "no such file")
        ctype = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
                 ".html": "text/html; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png"}.get(
            os.path.splitext(full)[1].lower(), mimetypes.guess_type(full)[0] or "application/octet-stream")
        with open(full, "rb") as fh:
            body = fh.read()
        extra = {"Cache-Control": "no-cache"}
        if full.endswith(".html"):
            frames = " ".join(["'self'"] + self.studio.allow_origins)
            extra["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data: blob:; connect-src 'self'; worker-src 'self' blob:; object-src 'none'; "
                f"base-uri 'none'; frame-ancestors {frames}")
        self._send(HTTPStatus.OK, body, ctype, extra)

    def _geometry(self, name: str, query: Dict[str, List[str]]) -> None:
        try:
            limit = max(1000, int((query.get("max") or ["0"])[0])) if (query.get("max") or [""])[0] else None
        except ValueError:
            limit = None
        doc = self.studio.doc
        with doc.lock:
            sc = doc.scene()
            o = sc.objects.get(name)
            if o is None:
                return self._error(HTTPStatus.NOT_FOUND, f"no object {name}")
            blob = G.encode(sc, o, doc.prints().get(name, ""), limit)
        self._send(HTTPStatus.OK, blob, "application/octet-stream",
                   {"Cache-Control": "no-store", "Content-Security-Policy": SANDBOX})

    def _image(self, name: str) -> None:
        doc = self.studio.doc
        with doc.lock:
            img = doc.scene().images.get(name)
        if img is None:
            return self._error(HTTPStatus.NOT_FOUND, f"no image {name}")
        data, _ = img                               # (the type a scene file claims is never sent as it is)
        self._send(HTTPStatus.OK, data, picture_type(data),
                   {"Cache-Control": "no-store", "Content-Security-Policy": SANDBOX,
                    "Content-Disposition": "attachment"})

    def _file(self, path: str) -> None:
        """A picture or file the Studio made, or one in the data folder's renders/ or out/ (to show renders)."""
        full = os.path.realpath(os.path.expanduser(path))
        allowed = full in {os.path.realpath(p) for p in self.studio.produced}
        d = _data_dir()
        if not allowed and d:
            for sub in ("renders", "out"):
                root = os.path.realpath(os.path.join(d, sub))
                if full.startswith(root + os.sep):
                    allowed = True
        if not allowed or not os.path.isfile(full):
            return self._error(HTTPStatus.NOT_FOUND, "not a file the Studio can show")
        ctype = PICTURE_TYPES.get(os.path.splitext(full)[1].lower(), "application/octet-stream")
        with open(full, "rb") as fh:
            body = fh.read()
        self._send(HTTPStatus.OK, body, ctype, {"Cache-Control": "no-store", "Content-Security-Policy": SANDBOX})

    def _files(self, query: Dict[str, List[str]]) -> None:
        where = (query.get("where") or ["recent"])[0]
        if (query.get("path") or [""])[0] and where in ("recent", "chimera"):
            where = "custom"                     # (a folder given: that folder)
        if where == "recent":
            items = []
            for p in D.recent():
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                items.append({"path": p, "name": os.path.basename(p), "size": st.st_size, "mtime": st.st_mtime,
                              "folder": os.path.dirname(p)})
            return self._json({"ok": True, "where": where, "folder": None, "files": items})
        if where == "chimera" and not (query.get("path") or [""])[0]:
            items = [{"path": r["ref"], "name": r["name"], "size": r["bytes"], "mtime": r["time"],
                      "folder": f"Chimera: {r['title'] or 'a chat'}" + (f" ({r['plugin']})" if r["plugin"] else "")}
                     for r in chimera.results()]
            return self._json({"ok": True, "where": where, "folder": None, "files": items})
        folder = (query.get("path") or [""])[0]
        if folder:
            folder = os.path.abspath(os.path.expanduser(folder))     # (as open and save-as read it)
        else:
            folder = {p["key"]: p["path"] for p in places()}.get(where, "")
        if not folder or not os.path.isdir(folder):
            return self._json({"ok": False, "message": f"error: no folder {folder or where}", "files": []})
        depth = 4 if where in ("out", "chimera") else 2
        return self._json({"ok": True, "where": where, "folder": folder, "files": list_files(folder, depth)})

    def _events(self) -> None:
        q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=200)
        with self.studio.listeners_lock:
            self.studio.listeners.append(q)
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self._cors()
            self.end_headers()
            self.close_connection = True
            doc = self.studio.doc
            with doc.lock:                          # (a stream that connects late learns what it would have missed)
                hello = {"type": "hello", "version": doc.version, "problem": doc.last_problem,
                         "source_conflict": doc.source_conflict}
            self.wfile.write(f"event: hello\ndata: {json.dumps(hello)}\n\n".encode())
            self.wfile.flush()
            last = time.time()
            while not self.studio.stopping.is_set():
                try:
                    ev = q.get(timeout=1.0)
                except queue.Empty:
                    if time.time() - last > 15:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        last = time.time()
                    continue
                self.wfile.write(f"event: {ev.get('type', 'changed')}\ndata: {json.dumps(ev)}\n\n".encode())
                self.wfile.flush()
                last = time.time()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            with self.studio.listeners_lock:
                if q in self.studio.listeners:
                    self.studio.listeners.remove(q)

    def _export(self, body: Dict[str, Any]) -> None:
        target = str(body.get("target") or "blender").lower()
        if target not in ("blender", "mixxer", "web"):
            return self._error(HTTPStatus.BAD_REQUEST, "target is blender, mixxer or web")
        parts = ["export"]
        if body.get("path"):
            parts.append(D.quote(os.path.abspath(os.path.expanduser(str(body["path"])))))
        parts += ["--target", target]          # (an option: an object named web or blender cannot take its place)
        if body.get("obj"):
            parts += ["--obj", D.quote(str(body["obj"]))]
        if body.get("format"):
            parts += ["--format", D.quote(str(body["format"]))]
        res = self.studio.doc.run([" ".join(parts)], force_source=body.get("force") is True,
                                  expect_doc=_opt_str(body.get("doc")), seen=_opt_str(body.get("seen")),
                                  answers=_opt_answers(body.get("answers")))
        self.studio.produced.update(res.get("files") or [])
        self._reply(res)

    def _render(self, body: Dict[str, Any]) -> None:
        parts = ["render"]
        if body.get("view"):
            parts += ["--view", D.quote(str(body["view"]))]
        try:
            size = int(body.get("size") or 0)
        except (TypeError, ValueError):
            size = 0
        if size:
            parts += ["--size", str(max(64, min(size, 4096)))]
        res = self.studio.doc.run([" ".join(parts)])
        self.studio.produced.update(res.get("files") or [])
        self._reply(res)

    def _reveal(self, path: str) -> None:
        full = os.path.abspath(os.path.expanduser(path))
        if not os.path.exists(full):
            return self._json({"ok": False, "message": f"error: no file {full}"})
        if sys.platform == "darwin":
            subprocess.run(["open", "-R", full], check=False)
        elif os.name == "nt":
            subprocess.run(["explorer", "/select,", full], check=False)
        else:
            subprocess.run(["xdg-open", os.path.dirname(full)], check=False)
        self._json({"ok": True, "message": f"showing {full}"})


def picture_type(data: bytes) -> str:
    """The type of a picture by its bytes (png, jpeg, webp, gif); anything else is plain bytes."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return "application/octet-stream"


def _header_value(v: Any) -> str:
    s = str(v)
    if "\r" in s or "\n" in s:
        raise ValueError("a header value with a line break")
    s.encode("latin-1")                     # (UnicodeEncodeError: not a header value)
    return s


def _opt_str(v: Any) -> Optional[str]:
    """A request's optional text field (anything else counts as not given)."""
    return v if isinstance(v, str) else None


def _opt_answers(v: Any) -> Optional[Dict[str, str]]:
    """A forced request's answers, {path: seen} (at most 64; anything else counts as not given)."""
    if not isinstance(v, dict) or len(v) > 64:
        return None
    out = {k: s for k, s in v.items() if isinstance(k, str) and isinstance(s, str) and len(k) <= 4096 and len(s) <= 100}
    return out or None


def _opt_int(v: Any) -> Optional[int]:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.strip().isdigit():
        return int(v.strip())
    return None


def _jsonable(o: Any) -> Any:
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


class StudioServer(ThreadingHTTPServer):
    """ThreadingHTTPServer with a cap on open connections. At the cap the oldest connection that has not shown the
    token is dropped to make room for the new one; a newcomer is refused only when every place belongs to a
    connection that showed the token. So nothing without the token can hold the places (and the threads and file
    handles) the page, the app and harnesses need."""
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, address, handler, max_connections: Optional[int] = None):
        self.max_connections = max_connections or MAX_CONNECTIONS
        self._conns: Dict[Any, List[Any]] = {}          # socket -> [waiting since, showed the token, dropped]
        self._conns_lock = threading.Lock()
        super().__init__(address, handler)

    def mark(self, sock, trusted: bool = False) -> bool:
        """A connection starts waiting for its next request (its time counts from now), or it showed the token.
        False when it was already dropped to make room (then it must not run anything)."""
        with self._conns_lock:
            c = self._conns.get(sock)
            if c is None:
                return True
            if c[2]:
                return False
            if trusted:
                c[1] = True
            else:
                c[0] = time.monotonic()
            return True

    def process_request(self, request, client_address) -> None:
        victim = None
        with self._conns_lock:
            active = [(s, c) for s, c in self._conns.items() if not c[2]]
            if len(active) >= self.max_connections:
                untrusted = [(c[0], s, c) for s, c in active if not c[1]]
                if not untrusted or len(self._conns) >= self.max_connections + 16:
                    victim = False                          # (every place belongs to a token holder)
                else:
                    _, victim, vc = min(untrusted, key=lambda x: x[0])
                    vc[2] = True
            if victim is not False:
                self._conns[request] = [time.monotonic(), False, False]
        if victim is False:
            self.shutdown_request(request)
            return
        if victim is not None:
            try:
                victim.shutdown(socket.SHUT_RDWR)       # (its thread ends and removes it)
            except OSError:
                pass
        try:
            super().process_request(request, client_address)
        except BaseException:
            with self._conns_lock:
                self._conns.pop(request, None)
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._conns_lock:
                self._conns.pop(request, None)

    def handle_error(self, request, client_address) -> None:
        """A browser dropping a kept-alive connection (or one we dropped) is not worth a traceback on stderr."""
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def make_server(studio: Studio, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    handler = type("StudioHandler", (Handler,), {"studio": studio})
    srv = StudioServer((host, port), handler)
    studio.port = srv.server_address[1]
    return srv

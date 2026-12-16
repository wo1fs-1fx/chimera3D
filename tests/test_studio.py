"""Chimera3D Studio's local server and document (chimera3d/studio), driven over HTTP the way the page and other
harnesses drive it.

Each test runs a Studio server in this process on a free port (serve_forever in a thread, stopped by the fixture),
with the data folder (conftest: CHIMERA3D_DATA), the agents' scene (C3D_SCENE), HOME and Chimera's folder
(CHIMERA_DATA) all inside the test's tmp_path: nothing here reads or writes the real data folder, ~ or Chimera.
A few tests start `python -m chimera3d.studio` itself, with the same environment.

Tests marked xfail(strict=True) show bugs found in the server or document; each reason says what is wrong.
When one is fixed its test passes, strict xfail turns that into a failure, and the mark should go.
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import queue
import re
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote, urlencode

import numpy as np
import pytest

from chimera3d.cli import run_lines
from chimera3d.io import load_file
from chimera3d.scene import Material, Mesh, Obj, Points, Scene, Splats
from chimera3d.studio import document as D
from chimera3d.studio import server as S

ROOT = Path(__file__).resolve().parents[1]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------------- helpers

def strict_json(data: bytes):
    """JSON as a browser's JSON.parse reads it (no NaN / Infinity)."""
    def refuse(name):
        raise AssertionError(f"not strict JSON: {name} (JSON.parse in the page refuses it)")
    return json.loads(data, parse_constant=refuse)


class Reply(SimpleNamespace):
    """status, headers (lower-case names), body (bytes)."""

    def json(self):
        return strict_json(self.body)


class Api:
    """Talks to one in-process Studio server over HTTP (http.client: raw paths, any Host, no proxies)."""

    def __init__(self, studio: S.Studio):
        self.studio = studio
        self.port = studio.port

    @property
    def doc(self) -> D.Document:
        return self.studio.doc

    def request(self, method, path, body=None, headers=None, token=True, host=None, timeout=60) -> Reply:
        h = {"Host": host if host is not None else f"127.0.0.1:{self.port}"}
        if token:
            h["X-C3D-Token"] = self.studio.token
        data = None
        if body is not None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        h.update(headers or {})
        h = {k: v for k, v in h.items() if v is not None}            # (a None value leaves a header out)
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request(method, path, body=data, headers=h)
            r = conn.getresponse()
            return Reply(status=r.status, headers={k.lower(): v for k, v in r.getheaders()}, body=r.read())
        finally:
            conn.close()

    def get(self, path, **kw) -> Reply:
        return self.request("GET", path, **kw)

    def post(self, path, body=None, **kw) -> Reply:
        return self.request("POST", path, body={} if body is None else body, **kw)

    def call(self, path, body=None) -> dict:
        """A POST that must answer 200 -> its JSON."""
        r = self.post(path, body)
        assert r.status == 200, (path, r.status, r.body[:400])
        return r.json()

    def run(self, *lines, by=None) -> dict:
        body = {"lines": list(lines)}
        if by:
            body["by"] = by
        return self.call("/api/run", body)

    def state(self) -> dict:
        r = self.get("/api/state")
        assert r.status == 200, r.body[:400]
        return r.json()

    def objects(self) -> dict:
        sc = self.state()["scene"]
        assert sc is not None, "the state has no scene"
        return {o["name"]: o for o in sc["objects"]}

    def blob(self, name):
        """GET /api/geometry/<name> -> (header, arrays, raw bytes), checked by parse_blob."""
        r = self.get("/api/geometry/" + quote(name, safe=""))
        assert r.status == 200, (name, r.status, r.body[:300])
        assert r.headers["content-type"] == "application/octet-stream"
        header, arrays = parse_blob(r.body)
        return header, arrays, r.body


def parse_blob(data: bytes):
    """Checks a C3DG geometry blob against the contract and returns (header, {buffer: (count, size) array})."""
    assert data[:4] == b"C3DG", data[:8]
    (n,) = struct.unpack("<I", data[4:8])
    assert n % 4 == 0 and 8 + n <= len(data)
    head = data[8:8 + n]
    text = head.rstrip(b" ")
    assert text.endswith(b"}") and len(head) - len(text) < 4, "the header is padded with spaces to a multiple of 4"
    header = strict_json(text)
    binary = data[8 + n:]
    assert header["bytes"] == len(binary), "'bytes' is the length of the binary part"
    dtypes = {"f32": np.dtype("<f4"), "u32": np.dtype("<u4"), "u16": np.dtype("<u2"), "u8": np.dtype("u1")}
    arrays, spans = {}, []
    for name, b in header["buffers"].items():
        dt = dtypes[b["type"]]
        length = dt.itemsize * b["size"] * b["count"]
        assert b["offset"] % 4 == 0, (name, b)
        assert b["offset"] + length <= len(binary), (name, b, len(binary))
        spans.append((b["offset"], b["offset"] + length, name))
        arrays[name] = np.frombuffer(binary, dt, count=b["size"] * b["count"],
                                     offset=b["offset"]).reshape(b["count"], b["size"])
    spans.sort()
    for (_, end, a), (start, _, b) in zip(spans, spans[1:]):
        assert end <= start, f"buffers {a} and {b} overlap"
    return header, arrays


def srgb(linear):
    c = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def msgs(res: dict) -> str:
    return res.get("message", "") + " | " + " | ".join(r.get("message", "") for r in res.get("results") or [])


def write_png(path: Path, rgb=(200, 60, 20), size=(8, 8)) -> Path:
    from PIL import Image
    Image.new("RGB", size, rgb).save(path)
    return path


def make_models(folder: Path) -> SimpleNamespace:
    """Model files made with c3d's own export, as an agent makes them: rock.glb (a cube and a sphere),
    thing__mesh.glb (a Mixxer export of the sphere) and dots.ply (a point cloud of 400 points)."""
    folder.mkdir(parents=True, exist_ok=True)
    src = folder / "made-by-an-agent.c3d"
    q = D.quote
    ok, res = run_lines(["add cube", "add sphere", "move sphere 2,0,0", f"export {q(folder / 'rock.glb')}",
                         f"export {q(folder / 'thing')} mixxer --obj sphere", "sample sphere 400"], str(src))
    assert ok, [r["message"] for r in res]
    pts = [n for n, o in Scene.load(str(src)).objects.items() if o.kind == "points"]
    ok, res = run_lines([f"export {q(folder / 'dots.ply')} --obj {pts[0]}"], str(src))
    assert ok, [r["message"] for r in res]
    os.remove(src)
    for p in folder.glob(f".{src.name}.undo*"):
        os.remove(p)
    m = SimpleNamespace(folder=folder, rock=folder / "rock.glb", mixxer=folder / "thing__mesh.glb",
                        dots=folder / "dots.ply")
    assert all(p.is_file() for p in (m.rock, m.mixxer, m.dots)), sorted(os.listdir(folder))
    return m


def rigged_model(path: Path, animations: int = 2, skins_key: str = '"skins"',
                 bones=("hips", "spine", "head")) -> Path:
    """A one-triangle mesh skinned to a 3-bone skeleton (bones: its joints' names; other names make another
    skeleton), with `animations` clips: a .glb, or a .gltf with its buffer inside (by path). skins_key: how the JSON
    spells the key (an escape in it still names skins)."""
    from chimera3d.io import gltf as G
    blob = bytearray()
    doc = {"asset": {"version": "2.0"}, "bufferViews": [], "accessors": [], "scenes": [{"nodes": [0, 1, 2, 3]}],
           "scene": 0}

    def acc(a, ct, typ):
        a = np.ascontiguousarray(a)
        blob.extend(b"\0" * (-len(blob) % 4))
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes})
        blob.extend(a.tobytes())
        doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "componentType": ct, "type": typ,
                                 "count": len(a)})
        return len(doc["accessors"]) - 1

    w = np.zeros((3, 4), np.float32)
    w[:, 0] = 1
    attrs = {"POSITION": acc(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), 5126, "VEC3"),
             "JOINTS_0": acc(np.zeros((3, 4), np.uint8), 5121, "VEC4"), "WEIGHTS_0": acc(w, 5126, "VEC4")}
    ib = acc(np.tile(np.eye(4, dtype=np.float32).reshape(1, 16), (3, 1)), 5126, "MAT4")
    doc["meshes"] = [{"name": "body", "primitives": [{"attributes": attrs}]}]
    doc["nodes"] = [{"name": bones[0]}, {"name": bones[1], "translation": [0, 1, 0]},
                    {"name": bones[2], "translation": [0, 2, 0]}, {"name": "body", "mesh": 0, "skin": 0}]
    doc["skins"] = [{"joints": [0, 1, 2], "inverseBindMatrices": ib}]
    if animations:
        t = acc(np.array([0.0, 1.0], np.float32), 5126, "SCALAR")
        r = acc(np.array([[0, 0, 0, 1], [0, 0, 0, 1]], np.float32), 5126, "VEC4")
        doc["animations"] = [{"name": f"clip{i}", "samplers": [{"input": t, "output": r}],
                              "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}]}
                             for i in range(animations)]
    blob.extend(b"\0" * (-len(blob) % 4))
    doc["buffers"] = [{"byteLength": len(blob)}]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gltf":
        doc["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64.b64encode(bytes(blob)).decode()
        path.write_text(json.dumps(doc).replace('"skins"', skins_key))
    else:
        path.write_bytes(G.glb_bytes(doc, bytes(blob)))
    return path


def gltf_skins(path: Path) -> int:
    """How many skins a .glb on disk holds (0 when Chimera3D wrote a static mesh there)."""
    data = path.read_bytes()
    n = struct.unpack_from("<I", data, 12)[0]
    return len(json.loads(data[20:20 + n]).get("skins") or [])


def symlink(target: Path, link: Path) -> bool:
    """A symbolic link, where the system lets us make one (Windows may not)."""
    try:
        os.symlink(target, link)
        return True
    except (OSError, NotImplementedError):
        return False


def wait_for(predicate, timeout=10.0, step=0.02):
    """Polls predicate() until it is true (bounded); -> its last value."""
    deadline = time.monotonic() + timeout
    while True:
        value = predicate()
        if value or time.monotonic() > deadline:
            return value
        time.sleep(step)


class EventStream:
    """GET /api/events on a raw socket; next(kind) -> the next event of that kind as (type, data)."""

    def __init__(self, port: int, token: str, timeout: float = 10.0):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        self.sock.sendall(f"GET /api/events?token={token} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                          f"Accept: text/event-stream\r\n\r\n".encode())
        self.buf = b""
        head = self._until(b"\r\n\r\n", timeout)
        self.status_line, _, rest = head.partition(b"\r\n")
        self.headers = {k.strip().lower(): v.strip() for k, _, v in
                        (ln.partition(b":") for ln in rest.split(b"\r\n") if ln)}

    def _until(self, mark: bytes, timeout: float) -> bytes:
        deadline = time.monotonic() + timeout
        while mark not in self.buf:
            left = deadline - time.monotonic()
            if left <= 0:
                raise AssertionError(f"nothing ending in {mark!r} within {timeout}s; got {self.buf[:300]!r}")
            self.sock.settimeout(left)
            chunk = self.sock.recv(65536)
            if not chunk:
                raise AssertionError(f"the event stream closed; got {self.buf[:300]!r}")
            self.buf += chunk
        block, _, self.buf = self.buf.partition(mark)
        return block

    def next(self, kind=None, timeout: float = 10.0):
        deadline = time.monotonic() + timeout
        while True:
            block = self._until(b"\n\n", max(0.01, deadline - time.monotonic()))
            fields = {}
            for ln in block.decode("utf-8").split("\n"):
                if ln.startswith(":") or ":" not in ln:          # comments (': ping') and blank lines
                    continue
                k, _, v = ln.partition(":")
                fields[k] = v.strip()
            if "event" not in fields:
                continue
            ev = (fields["event"], strict_json(fields.get("data", "null").encode()))
            if kind is None or ev[0] == kind:
                return ev

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def child_env(**extra) -> dict:
    """The environment for a child Python (this test's data folder, scene, HOME; no bytecode files)."""
    env = dict(os.environ)
    path = [str(ROOT)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=os.pathsep.join(path))
    env.pop("C3D_STUDIO_LOG", None)
    env.update(extra)
    return env


class StudioProcess:
    """`python -m chimera3d.studio ...` as Chimera3D Studio.app runs it; info = the CHIMERA3D_STUDIO line."""

    def __init__(self, args, cwd: Path, err: Path):
        self.err = err
        self.err_file = open(err, "wb")
        self.proc = subprocess.Popen([sys.executable, "-B", "-m", "chimera3d.studio", *args], cwd=str(cwd),
                                     env=child_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.err_file)
        lines: "queue.Queue[bytes]" = queue.Queue()
        threading.Thread(target=lambda: lines.put(self.proc.stdout.readline()), daemon=True).start()
        try:
            self.line = lines.get(timeout=60).decode("utf-8")
        except queue.Empty:
            self.line = ""
        self.info = None
        if self.line.startswith("CHIMERA3D_STUDIO "):
            self.info = json.loads(self.line.split(" ", 1)[1])

    def get(self, path):
        url = self.info["url"]
        port = int(url.rsplit(":", 1)[1].strip("/"))
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            conn.request("GET", path, headers={"X-C3D-Token": self.info["token"], "Host": f"127.0.0.1:{port}"})
            r = conn.getresponse()
            return r.status, r.read()
        finally:
            conn.close()

    def stop(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=10)
        for f in (self.proc.stdin, self.proc.stdout, self.err_file):
            try:
                f.close()
            except OSError:
                pass

    def stderr(self) -> str:
        try:
            return self.err.read_text(errors="replace")
        except OSError:
            return ""


# ---------------------------------------------------------------------- fixtures

@pytest.fixture
def env(tmp_path, monkeypatch, _isolated_data):
    """This test's folders: the data folder, the agents' scene, HOME, and no Chimera on this 'computer'."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("C3D_SCENE", str(tmp_path / "agents.c3d"))
    monkeypatch.setenv("CHIMERA_DATA", str(tmp_path / "chimera"))
    monkeypatch.delenv("C3D_STUDIO_LOG", raising=False)
    monkeypatch.chdir(tmp_path)
    return SimpleNamespace(tmp=tmp_path, data=Path(_isolated_data), home=home, scene=tmp_path / "agents.c3d",
                           chimera=tmp_path / "chimera")


@pytest.fixture
def studios(env):
    """make(allow_origins=None) -> Api: a Studio server on a free port, serving from a thread, on the agents'
    scene. Every one made is stopped (and its undo folder removed) after the test."""
    running = []

    def make(allow_origins=None) -> Api:
        st = S.Studio(allow_origins=allow_origins)
        res = st.doc.open_agents_scene()
        assert res["ok"], res
        srv = S.make_server(st)
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        th.start()
        running.append((st, srv, th))
        api = Api(st)
        api.thread = th
        assert api.get("/api/ping").status == 200            # (serving before the test starts)
        return api

    yield make
    for st, srv, th in running:
        st.stopping.set()                     # ends event streams and a watcher thread
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)
        st.doc.close()


@pytest.fixture
def api(studios) -> Api:
    return studios()


# ====================================================================== the HTTP side: who may call it

API_GETS = ["/api/state", "/api/ping", "/api/geometry/cube", "/api/image/x", "/api/file?path=/etc/hosts",
            "/api/files?where=home", "/api/chimera", "/api/events"]
API_POSTS = ["/api/run", "/api/undo", "/api/redo", "/api/open", "/api/open-agents", "/api/save", "/api/save-as",
             "/api/export", "/api/render", "/api/reveal", "/api/shutdown"]


def test_every_api_call_needs_the_token(api):
    api.run("add cube")
    version = api.doc.version
    bad = "x" * len(api.studio.token)
    for path in API_GETS:
        for token_header in (None, bad):
            r = api.get(path, token=False, headers={"X-C3D-Token": token_header}, timeout=10)
            assert r.status == 401, (path, r.status)
            assert r.json() == {"ok": False, "message": "error: missing or wrong token"}
        r = api.get(path + ("&" if "?" in path else "?") + "token=" + bad, token=False, timeout=10)
        assert r.status == 401, path
    for path in API_POSTS:
        body = {"lines": ["delete all"], "path": str(api.doc.scene_path), "target": "web"}
        assert api.post(path, body, token=False).status == 401, path
        assert api.post(path, body, headers={"X-C3D-Token": bad}).status == 401, path
    assert api.doc.version == version and "cube" in api.objects()          # nothing ran, still serving
    # the header, or ?token= where a browser cannot set headers (EventSource, <img>)
    assert api.get("/api/state").status == 200
    assert api.get("/api/state?token=" + api.studio.token, token=False).status == 200
    # the page itself needs no token
    r = api.get("/math.js", token=False)
    assert r.status == 200 and r.body.startswith(b"//")


def test_requests_for_another_host_are_refused(api):
    """DNS rebinding: a page on evil.example that resolves to 127.0.0.1 sends Host: evil.example:PORT."""
    port = api.port
    for host in (f"evil.example:{port}", "127.0.0.1", f"127.0.0.1:{port + 1}", f"127.0.0.1:{port}.evil.example",
                 f"localhost.evil.example:{port}", ""):
        for path in ("/api/state", "/math.js", "/"):
            r = api.get(path, host=host)
            assert r.status == 403 and r.json()["message"] == "error: wrong host", (host, path, r.status)
        r = api.post("/api/run", {"lines": ["add cube"]}, host=host)
        assert r.status == 403, host
    assert api.objects() == {}
    for host in (f"127.0.0.1:{port}", f"localhost:{port}", f"LOCALHOST:{port}", f"[::1]:{port}"):
        assert api.get("/api/ping", host=host).status == 200, host


def test_posts_from_other_web_pages_are_refused(api):
    port = api.port
    for origin in ("http://evil.example", "null", f"https://127.0.0.1:{port}", f"http://127.0.0.1:{port + 1}",
                   "http://localhost:5173"):
        r = api.post("/api/run", {"lines": ["add cube"]}, headers={"Origin": origin})
        assert r.status == 403 and r.json()["message"] == "error: origin not allowed", origin
        assert "access-control-allow-origin" not in r.headers
        r = api.request("OPTIONS", "/api/run", headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
        assert r.status == 403, origin
    assert api.objects() == {} and api.doc.history == []
    # a GET from elsewhere is answered (the token guards it) but never with CORS headers, so a browser hides it
    r = api.get("/api/state", headers={"Origin": "http://evil.example"})
    assert r.status == 200 and "access-control-allow-origin" not in r.headers
    # the page's own origin, and a harness that sends no Origin at all
    for origin in (f"http://127.0.0.1:{port}", f"http://localhost:{port}", None):
        r = api.post("/api/run", {"lines": ["add cube"]}, headers={"Origin": origin})
        assert r.status == 200 and r.json()["ok"], origin
    assert len(api.objects()) == 3


def test_an_allowed_origin_may_call_the_api_and_frame_the_page(studios, monkeypatch, tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("<!doctype html><title>Studio</title>")
    monkeypatch.setattr(S, "STATIC", str(site))
    api = studios(allow_origins=["http://localhost:5173/", "https://harness.example"])
    origin = "http://localhost:5173"
    assert api.state()["embed_origins"] == [origin, "https://harness.example"]     # (trailing '/' dropped)
    r = api.request("OPTIONS", "/api/run", token=False,
                    headers={"Origin": origin, "Access-Control-Request-Method": "POST",
                             "Access-Control-Request-Headers": "content-type, x-c3d-token"})
    assert r.status == 204
    assert r.headers["access-control-allow-origin"] == origin
    assert "POST" in r.headers["access-control-allow-methods"]
    assert "x-c3d-token" in r.headers["access-control-allow-headers"].lower()
    r = api.post("/api/run", {"lines": ["add cube"]}, headers={"Origin": origin})
    assert r.status == 200 and r.json()["ok"]
    assert r.headers["access-control-allow-origin"] == origin
    r = api.get("/api/state", headers={"Origin": origin})
    assert r.headers["access-control-allow-origin"] == origin
    # still refused: other origins
    r = api.post("/api/run", {"lines": ["add sphere"]}, headers={"Origin": "http://localhost:5174"})
    assert r.status == 403
    # the page may be framed by the allowed origins and itself, nobody else
    r = api.get("/", token=False)
    csp = r.headers["content-security-policy"]
    frames = re.search(r"frame-ancestors ([^;]+)", csp).group(1).split()
    assert sorted(frames) == sorted(["'self'", origin, "https://harness.example"])


def test_posts_must_be_json_and_small(api):
    version = api.doc.version

    def post(body: bytes, ctype, **headers):              # (ctype None: no Content-Type header at all)
        return api.request("POST", "/api/run", body=body, headers={"Content-Type": ctype, **headers})

    good = b'{"lines": ["add cube"]}'
    for ctype in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x", None):
        r = post(good, ctype)
        assert r.status == 415 and "Content-Type: application/json" in r.json()["message"], ctype
    for body in (b"not json", b"{'lines': ['add cube']}"):
        r = post(body, "application/json")
        assert r.status == 400 and r.json() == {"ok": False, "message": "error: the body is not JSON"}
    r = post(b'["add cube"]', "application/json")
    assert r.status == 400 and r.json()["message"] == "error: send a JSON object"
    for body in ({"lines": 5}, {"lines": [1, 2]}, {"lines": None}, {"lines": ["frob"] * 201}, {}):
        r = post(json.dumps(body).encode(), "application/json")
        assert r.status == 400 and "give lines" in r.json()["message"], body
    r = post(b"{}", "application/json", **{"Content-Length": str((1 << 20) + 1)})
    assert r.status == 413 and r.json()["message"] == "error: body too large"
    assert api.doc.version == version and api.doc.history == [] and api.objects() == {}
    # a charset, any case: still JSON
    r = post(b'{"lines": ["add cube"]}', "Application/JSON; charset=utf-8")
    assert r.status == 200 and r.json()["ok"]
    # unknown endpoints
    assert api.post("/api/nope", {}).status == 404
    assert api.get("/api/nope").status == 404


def test_static_files_are_served_and_paths_cannot_leave_the_folder(api):
    static = Path(S.STATIC)
    js = (static / "math.js").read_bytes()
    r = api.get("/math.js", token=False)
    assert r.status == 200 and r.body == js
    assert r.headers["content-type"].startswith("text/javascript")
    assert r.headers["x-content-type-options"] == "nosniff"
    r = api.request("HEAD", "/math.js", token=False)
    assert r.status == 200 and r.body == b"" and int(r.headers["content-length"]) == len(js)
    assert api.get("/math.js?v=2", token=False).body == js
    # raw paths that try to climb out of static/ to the server's own code (or anywhere else)
    server_py = (static.parent / "server.py").read_bytes()
    for path in ("/../server.py", "/%2e%2e/server.py", "/..%2fserver.py", "/%2e%2e%2fserver.py", "/.%2e/server.py",
                 "/..%2f..%2fstudio%2fserver.py", "/static/../../server.py", "//etc/passwd", "/../../../../etc/passwd",
                 "/%2F..%2Fserver.py", "/..\\server.py", "/math.js/../../server.py"):
        r = api.get(path, token=False)
        assert 400 <= r.status < 500, (path, r.status)
        assert r.body != server_py and b"class Studio" not in r.body and b"root:" not in r.body, path
    # /api/ routes are exact: no files through them either
    r = api.get("/api/../server.py")
    assert r.status == 404 and b"class Studio" not in r.body


def test_html_gets_the_csp_and_links_out_of_the_folder_are_refused(api, monkeypatch, tmp_path):
    site = tmp_path / "site"
    (site / "css").mkdir(parents=True)
    (site / "index.html").write_text("<!doctype html><title>Studio</title>")
    (site / "css" / "app.css").write_text("body { color: #d9dce1 }")
    secret = tmp_path / "secret.txt"
    secret.write_text("not for the page")
    symlink(secret, site / "link.txt")
    monkeypatch.setattr(S, "STATIC", str(site))
    for path in ("/", "/index.html"):
        r = api.get(path, token=False)
        assert r.status == 200 and r.headers["content-type"].startswith("text/html") and b"<title>Studio" in r.body
        csp = r.headers["content-security-policy"]
        for rule in ("default-src 'self'", "script-src 'self'", "connect-src 'self'", "frame-ancestors 'self'",
                     "object-src 'none'"):
            assert rule in csp, rule
        assert "unsafe-eval" not in csp and "script-src 'self' 'unsafe-inline'" not in csp
    r = api.get("/css/app.css", token=False)
    assert r.status == 200 and r.headers["content-type"].startswith("text/css")
    for path in ("/link.txt", "/../secret.txt", "/css/../../secret.txt", "/nope.js", "/css"):
        r = api.get(path, token=False)
        assert r.status == 404 and b"not for the page" not in r.body, path


def test_the_page_and_everything_it_loads_is_served(api):
    """index.html, its scripts and styles, and every module they import, all from static/ under the page's CSP
    (no inline scripts or inline event handlers: script-src 'self' blocks them)."""
    static = Path(S.STATIC)
    if not (static / "index.html").is_file():
        pytest.skip("static/index.html is not written yet")
    r = api.get("/", token=False)
    assert r.status == 200 and "content-security-policy" in r.headers
    html = r.body.decode("utf-8")
    for attrs, inner in re.findall(r"<script\b([^>]*)>(.*?)</script\s*>", html, flags=re.S | re.I):
        assert re.search(r"\bsrc\s*=", attrs), f"an inline <script> (blocked by the CSP): {inner[:80]!r}"
        assert not inner.strip()
    handlers = re.findall(r"<[a-zA-Z][^>]*\son[a-z]+\s*=", html)
    assert not handlers, f"inline event handlers (blocked by the CSP): {handlers[:3]}"
    refs = re.findall(r"""\b(?:src|href)\s*=\s*["']([^"'#?]+)""", html)
    todo = [u for u in refs if not re.match(r"^(?:[a-z]+:|//)", u, flags=re.I)]
    assert any(u.endswith(".js") for u in todo), "the page loads its script from static/"
    seen = set()
    while todo:
        ref = todo.pop()
        path = "/" + ref.lstrip("./").lstrip("/")
        if path in seen:
            continue
        seen.add(path)
        r = api.get(path, token=False)
        assert r.status == 200, f"{path} (loaded by the page) -> {r.status}"
        src = r.body.decode("utf-8", "replace")
        base = path.rsplit("/", 1)[0]
        if path.endswith(".js"):                       # follow the ES module imports
            for imp in re.findall(r"""(?:\bfrom\s*|\bimport\s*\(?\s*)["'](\.{1,2}/[^"']+)["']""", src):
                todo.append(os.path.normpath(base + "/" + imp))
        if path.endswith(".css"):                      # and files a style sheet uses
            for url in re.findall(r"""url\(\s*["']?([^"')]+)""", src):
                if not re.match(r"^(?:[a-z]+:|#)", url, flags=re.I):
                    todo.append(os.path.normpath(base + "/" + url))


def test_the_cut_panel_cuts_where_its_plane_is_shown(tmp_path):
    """The Cut panel's line ends in --force: a typed 'cut <obj> z <small value>' on a model under the floor is refused
    as 'meant from its bottom', and a plane on a slab's top moves just over it; a plane a person placed in the view is
    where it cuts."""
    src = (Path(S.STATIC) / "app.js").read_text(encoding="utf-8")
    line = next(ln for ln in src.splitlines() if ln.strip().startswith("cut: (n, axis, value, keep, cap) =>"))
    assert line.rstrip().endswith("${cap ? ' --cap' : ''} --force`,"), line
    sc = Scene()
    sc.add(Obj("box", "mesh", Mesh(positions=[[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)],
                                   faces=[[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7],
                                          [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])))
    path = str(tmp_path / "s.c3d")
    sc.save(path)
    ok, res = run_lines(["cut box z 0.03 above"], path)                  # typed: refused (it reads as 'from its bottom')
    assert not ok and "not cut" in res[-1]["message"]
    ok, res = run_lines(["cut box z 0.03 above --force"], path)          # as the panel writes it: cut where it is shown
    assert ok and "kept above, the top 47% of it" in res[-1]["message"], res[-1]["message"]


def test_a_nul_byte_in_the_path_gets_an_answer(api):
    r = api.get("/math.js%00.html", token=False)
    assert 400 <= r.status < 500


# ====================================================================== /api/state

def test_state_shape_on_an_empty_scene(api, env):
    st = api.state()
    for key in ("studio", "doc", "scene", "choices", "history", "data_dir", "recent", "places", "embed_origins"):
        assert key in st, key
    from chimera3d import __version__
    assert st["studio"] == __version__
    doc = st["doc"]
    assert doc["kind"] == "scene" and doc["scene"] == str(env.scene) and doc["source"] is None
    assert doc["name"] == "agents.c3d" and doc["agents_scene"] is True and doc["dirty"] is False
    assert doc["can_undo"] is False and doc["can_redo"] is False and doc["problem"] is None
    assert isinstance(doc["version"], int) and doc["version"] >= 1
    sc = st["scene"]
    assert sc["objects"] == [] and sc["materials"] == [] and sc["images"] == [] and sc["bounds"] is None
    assert set(sc["world"]) >= {"color", "hex", "strength"} and re.fullmatch(r"#[0-9a-f]{6}", sc["world"]["hex"])
    assert sc["fps"] == 24 and sc["frame_start"] <= sc["frame_end"] and sc["active_camera"] is None
    assert len(sc["resolution"]) == 2 and all(isinstance(x, int) and x > 0 for x in sc["resolution"])
    ch = st["choices"]
    assert ch["material_presets"][:2] == ["matte", "glossy"] and len(ch["material_presets"]) == 11
    assert {"glass", "metal", "chrome", "gold", "neon", "toon", "unlit", "emissive"} <= set(ch["material_presets"])
    assert {"studio", "soft", "rim", "club", "neon", "sunset", "dark", "off"} <= set(ch["light_rigs"])
    assert ch["light_kinds"] == ["sun", "point", "spot", "area"]
    assert {"front", "below", "above"} <= set(ch["light_sides"])
    assert {"cube", "sphere", "ico", "cylinder", "cone", "torus", "plane", "grid", "capsule", "pyramid"} \
        <= set(ch["shapes"])
    assert ch["export_targets"] == ["blender", "mixxer", "web"]
    assert ch["views"][0] == "three-quarter" and "camera" in ch["views"] and "photo" not in ch["views"]
    assert {"recalc", "flip", "smooth", "flat"} <= set(ch["normals_modes"])
    assert {"above", "below", "far", "box", "sphere"} <= set(ch["crop_regions"])
    from chimera3d import registry
    from chimera3d.cli import load_commands
    load_commands()
    assert ch["commands"] == sorted(registry.COMMANDS) and {"move", "cut", "agent", "undo"} <= set(ch["commands"])
    assert st["history"] == [] and st["embed_origins"] == []
    assert st["data_dir"] == str(env.data)
    assert st["recent"] == [str(env.scene)]
    places = {p["key"]: p for p in st["places"]}
    assert places["out"]["path"] == str(env.data / "out")
    assert places["downloads"]["path"] == str(env.home / "Downloads")
    assert places["home"]["path"] == str(env.home) and "chimera" not in places
    assert all(p["label"] for p in st["places"])


def test_state_describes_each_kind_of_object(api, env):
    pic = write_png(env.tmp / "pic.png")
    res = api.run("add cube", "text HI --size 0.5 --depth 0.1", "light spot", "camera", "add sphere --at 3,0,0",
                  "sample sphere 200", "color cube ff0000", "world 102030 --strength 0.5", f"texture sphere {pic}")
    assert res["ok"], msgs(res)
    st = api.state()
    sc = st["scene"]
    objs = {o["name"]: o for o in sc["objects"]}
    kinds = {o["kind"] for o in objs.values()}
    assert kinds == {"mesh", "points", "light", "camera"}
    for o in objs.values():
        for key in ("name", "kind", "location", "rotation", "scale", "parent", "visible", "materials", "fingerprint",
                    "counts", "bounds", "world_matrix"):
            assert key in o, (o["name"], key)
        assert all(len(o[k]) == 3 and all(isinstance(x, float) for x in o[k]) for k in ("location", "rotation",
                                                                                        "scale"))
        m = np.array(o["world_matrix"])
        assert m.shape == (4, 4) and np.allclose(m[3], [0, 0, 0, 1])
        assert np.allclose(m[:3, 3], o["location"]), "row-major: the translation is the last column"
        lo, hi = np.array(o["bounds"])
        assert (lo <= hi + 1e-9).all()
        if o["kind"] in ("mesh", "points"):
            assert re.fullmatch(r"[0-9a-f]{16}", o["fingerprint"]), o
        else:
            assert o["fingerprint"] == "" and o["counts"] == {}
    cube = objs["cube"]
    assert cube["counts"] == {"verts": 24, "faces": 12} and cube["materials"] == ["cube_mat"]
    assert cube["has_colors"] is False and isinstance(cube["smooth"], bool) and cube["visible"] is True
    assert np.allclose(cube["bounds"], [[-0.5, -0.5, 0.0], [0.5, 0.5, 1.0]])
    pts = [o for o in objs.values() if o["kind"] == "points"][0]
    assert pts["counts"] == {"points": 200}
    light = [o for o in objs.values() if o["kind"] == "light"][0]["light"]
    assert light["kind"] == "spot" and light["hex"] == "#ffffff"
    assert set(light) >= {"kind", "color", "power", "spot_angle", "spot_blend", "size", "hex"}
    cam = [o for o in objs.values() if o["kind"] == "camera"][0]
    assert set(cam["camera"]) >= {"lens_mm", "sensor_mm", "clip_start", "clip_end", "fov_deg", "frames", "preset"}
    assert 1 < cam["camera"]["fov_deg"] < 179 and sc["active_camera"] == cam["name"]
    assert "text" in objs["hi"] and objs["hi"]["text"]["size"] == 0.5 and objs["hi"]["text"]["depth"] == 0.1
    mats = {m["name"]: m for m in sc["materials"]}
    red = mats["cube_mat"]
    assert red["hex"] == "#ff0000" and np.allclose(red["color"], [1, 0, 0, 1])
    for key in ("metallic", "roughness", "emission", "emission_strength", "preset", "use_vertex_colors", "texture",
                "double_sided"):
        assert key in red, key
    assert red["preset"] in st["choices"]["material_presets"]
    textured = [m for m in mats.values() if m["texture"]]
    assert len(textured) == 1 and textured[0]["texture"] in sc["images"]
    assert sc["world"]["hex"] == "#102030" and sc["world"]["strength"] == 0.5
    lo, hi = np.array(sc["bounds"])
    assert lo[0] <= -0.5 and hi[0] >= 3.5
    assert st["history"][-1]["lines"][0] == "add cube" and st["history"][-1]["by"] == "studio"


def test_state_gives_the_words_of_a_text_object(api):
    assert api.run("text HI --size 0.5")["ok"]
    assert api.objects()["hi"]["text"].get("text") == "HI"


def test_state_of_a_damaged_scene_file_says_what_is_wrong(api, env):
    api.run("add cube")
    env.scene.write_bytes(b"this is not a scene")
    st = api.state()
    assert st["scene"] is None and "cannot read the scene" in st["doc"]["problem"]
    r = api.get("/api/geometry/cube")
    assert r.status >= 400 and r.json()["message"].startswith("error:")
    res = api.run("add sphere")                      # the command reports it, as c3d does
    assert res["ok"] is False and res["message"].startswith("error:")
    assert api.get("/api/ping").status == 200


def test_the_problem_goes_away_when_the_scene_can_be_read_again(api, env):
    api.run("add cube")
    env.scene.write_bytes(b"half a file")                 # (a writer that does not replace the file in one go)
    assert api.doc.check_outside() is False
    assert api.state()["doc"]["problem"]
    sc = Scene()
    sc.add(Obj(name="ico", kind="mesh", data=Mesh(positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]])))
    sc.save(str(env.scene))
    assert api.doc.check_outside() is True
    st = api.state()
    assert list(o["name"] for o in st["scene"]["objects"]) == ["ico"]
    assert st["doc"]["problem"] is None


def test_geometry_without_faces_or_points_does_not_hide_the_scene(api, env):
    path = env.tmp / "odd.c3d"
    sc = Scene()
    sc.add(Obj(name="tri", kind="mesh", data=Mesh(positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]])))
    sc.add(Obj(name="verts_only", kind="mesh", data=Mesh(positions=[[0, 0, 0], [0, 0, 1]],
                                                          faces=np.zeros((0, 3), np.int32))))
    sc.add(Obj(name="no_points", kind="points", data=Points(positions=np.zeros((0, 3), np.float32))))
    sc.save(str(path))
    assert api.call("/api/open", {"path": str(path)})["ok"]
    for _ in range(2):
        objs = api.objects()
        assert set(objs) == {"tri", "verts_only", "no_points"}
        header, _, _ = api.blob("tri")
        assert objs["tri"]["fingerprint"] and header["fingerprint"] == objs["tri"]["fingerprint"]
    header, _, _ = api.blob("verts_only")
    assert header["buffers"]["positions"]["count"] == 2 and header["buffers"]["indices"]["count"] == 0


# ====================================================================== run, undo, redo

def test_run_is_one_undo_step(api):
    v0 = api.doc.version
    res = api.run("add cube", "add sphere", "move cube 1,0,0")
    assert res["ok"] is True and res["changed"] is True and res["version"] == v0 + 1
    assert res["message"] == res["results"][-1]["message"] and "moved 1,0,0" in res["message"]
    assert [r["step"] for r in res["results"]] == [1, 2, 3]
    assert [r["command"] for r in res["results"]] == ["add cube", "add sphere", "move cube 1,0,0"]
    assert all(r["ok"] and r["files"] == [] for r in res["results"])
    assert res["files"] == [] and res["doc"]["version"] == v0 + 1 and res["doc"]["can_undo"] is True
    objs = api.objects()
    assert set(objs) == {"cube", "sphere"} and objs["cube"]["location"] == [1.0, 0.0, 0.5]
    hist = api.state()["history"]
    assert hist[-1]["lines"] == ["add cube", "add sphere", "move cube 1,0,0"] and hist[-1]["ok"] is True
    assert hist[-1]["by"] == "studio" and len(hist[-1]["messages"]) == 3 and isinstance(hist[-1]["time"], float)
    undo = api.call("/api/undo")
    assert undo["ok"] and undo["changed"] and undo["message"] == "undone" and undo["doc"]["can_redo"] is True
    assert api.objects() == {}, "all three lines are one step"
    assert undo["doc"]["can_undo"] is False
    redo = api.call("/api/redo")
    assert redo["ok"] and redo["message"] == "redone" and set(api.objects()) == {"cube", "sphere"}
    # a plain string is taken as one line; blank lines are skipped; nothing at all is an error
    assert api.call("/api/run", {"lines": "add cone"})["ok"] and "cone" in api.objects()
    res = api.run("  ", "")
    assert res["ok"] is False and res["message"] == "error: nothing to run"


def test_a_failing_line_stops_the_batch_and_keeps_the_lines_before_it(api):
    v0 = api.doc.version
    res = api.run("add cube", "frobnicate the cube", "add sphere")
    assert res["ok"] is False and res["changed"] is True and res["version"] == v0 + 1
    assert [r["ok"] for r in res["results"]] == [True, False]
    assert res["results"][1]["message"].startswith("error: unknown command 'frobnicate'")
    assert res["message"] == res["results"][1]["message"]
    assert set(api.objects()) == {"cube"}
    assert api.state()["history"][-1]["ok"] is False
    # a line that changes nothing: no undo step, no new version
    res = api.run("move nothing 1,0,0")
    assert res["ok"] is False and res["changed"] is False and res["version"] == v0 + 1
    assert api.call("/api/undo")["ok"] and api.objects() == {}
    r = api.call("/api/undo")
    assert r["ok"] is False and r["message"] == "nothing to undo"


def test_undo_redo_and_a_new_edit_clears_redo(api):
    api.run("add cube")
    api.run("add sphere")
    api.run("add cone")
    assert set(api.objects()) == {"cube", "sphere", "cone"}
    api.call("/api/undo")
    api.call("/api/undo")
    st = api.state()["doc"]
    assert set(api.objects()) == {"cube"} and st["can_undo"] and st["can_redo"]
    assert api.call("/api/redo")["ok"] and set(api.objects()) == {"cube", "sphere"}
    res = api.run("add torus")                                    # a new edit: the cone's redo is gone
    assert res["doc"]["can_redo"] is False
    r = api.call("/api/redo")
    assert r["ok"] is False and r["changed"] is False and r["message"] == "nothing to redo"
    assert set(api.objects()) == {"cube", "sphere", "torus"}
    for left in (["cube", "sphere"], ["cube"], []):
        assert api.call("/api/undo")["ok"] and sorted(api.objects()) == sorted(left)
    r = api.call("/api/undo")
    assert r["ok"] is False and r["message"] == "nothing to undo" and r["doc"]["can_undo"] is False
    for _ in range(3):
        assert api.call("/api/redo")["ok"]
    assert set(api.objects()) == {"cube", "sphere", "torus"}


def test_refused_commands_run_nothing(api):
    api.run("add cube")
    version, hist = api.doc.version, len(api.doc.history)
    for lines in (["agent make me a chair"], ["models fetch da3"], ["Models"], ["AGENT"],
                  ["add sphere", "agent tidy up"], ["add sphere", "models list"]):
        res = api.run(*lines)
        assert res["ok"] is False and res["results"] == [], lines
        assert res["message"].startswith("error: ") and "Terminal" in res["message"], lines
        assert res["doc"]["version"] == version
    assert set(api.objects()) == {"cube"} and api.doc.version == version and len(api.doc.history) == hist


def test_undo_typed_as_a_command_is_the_studio_undo(api):
    api.run("add cube")
    api.run("add sphere")
    res = api.run("undo")
    assert res["ok"] and res["message"] == "undone" and res["changed"] is True
    assert set(api.objects()) == {"cube"} and api.state()["doc"]["can_redo"]
    assert api.state()["history"][-1]["lines"] == ["(undo)"]
    assert api.run("UNDO")["ok"] and api.objects() == {}
    res = api.run("undo")
    assert res["ok"] is False and res["message"] == "nothing to undo"
    assert api.call("/api/redo")["ok"] and set(api.objects()) == {"cube"}


def test_undo_inside_a_batch_does_not_undo_an_earlier_step(api):
    api.run("add cube")
    api.run("add sphere", "undo")
    # either the lines run in order (a sphere added, then taken back) or the batch is refused: never the earlier
    # 'add cube' undone
    assert "cube" in api.objects()


def test_history_ids_stay_unique(api):
    for _ in range(205):
        api.doc.run(["frobnicate"])
    ids = [h["id"] for h in api.state()["history"]]
    assert len(ids) == 80
    assert len(set(ids)) == len(ids), ids[-6:]


def test_undo_copies_live_in_the_data_folder_scratch_and_are_capped(api, env, monkeypatch):
    monkeypatch.setattr(D, "UNDO_STEPS", 3)
    base = env.data / "scratch" / "studio"
    runs = [p for p in base.iterdir() if p.is_dir()]
    assert len(runs) == 1 and runs[0].name.startswith(f"{os.getpid()}-")
    work = runs[0]
    assert Path(api.doc.work_dir()) == work

    def copies():
        return sorted(p.name for p in work.iterdir())

    for shape in ("cube", "sphere", "cone", "torus", "ico", "plane"):
        assert api.run(f"add {shape}")["ok"]
    # 3 undo steps + the copy of the scene as it is now; the oldest copies were deleted
    assert len(copies()) == 4 and all(n.endswith(".c3d") for n in copies())
    counts = sorted(len(Scene.load(str(work / n)).objects) for n in copies())
    assert counts == [3, 4, 5, 6]
    for _ in range(3):
        assert api.call("/api/undo")["ok"]
    assert api.call("/api/undo")["ok"] is False                   # only 3 steps back
    assert len(api.objects()) == 3 and len(copies()) == 4
    assert api.call("/api/redo")["ok"]
    assert api.run("add capsule")["ok"]                           # the 2 redo copies are deleted
    assert len(copies()) == 3
    # nothing of the Studio's next to the scene (c3d's own three .agents.c3d.undoN are c3d's undo)
    beside = sorted(p.name for p in env.tmp.iterdir() if "agents" in p.name)
    assert set(beside) <= {"agents.c3d", ".agents.c3d.undo1", ".agents.c3d.undo2", ".agents.c3d.undo3"}
    api.doc.close()
    assert not work.exists()


@pytest.mark.skipif(os.name == "nt", reason="document._remove_stale_runs() checks a pid with os.kill(pid, 0), "
                    "which on Windows terminates that process: never run this there")
def test_undo_folders_of_studio_runs_that_died_are_removed(env):
    base = env.data / "scratch" / "studio"
    dead, alive, other = base / "999999-deadbeef", base / "1-cafef00d", base / "notes"
    for d in (dead, alive, other):
        d.mkdir(parents=True)
        (d / "00001-current.c3d").write_bytes(b"x")
    doc = D.Document()
    try:
        assert doc.open_agents_scene()["ok"]
        assert not dead.exists(), "pid 999999 is not running: its copies go"
        assert alive.exists() and other.exists(), "a running process (pid 1) keeps its folder"
    finally:
        doc.close()
    assert sorted(p.name for p in base.iterdir()) == ["1-cafef00d", "notes"]


# ====================================================================== changes made outside the Studio

def test_a_change_made_outside_becomes_an_undo_step(api, env):
    api.run("add cube")
    v = api.doc.version
    ok, res = run_lines(["add cone", "move cone 2,0,0"], str(env.scene))      # an agent, on the same scene file
    assert ok, res
    assert api.doc.check_outside() is True
    assert api.doc.check_outside() is False                     # seen once
    st = api.state()
    assert st["doc"]["version"] == v + 1 and st["doc"]["can_undo"] and st["doc"]["dirty"] is False
    assert set(o["name"] for o in st["scene"]["objects"]) == {"cube", "cone"}
    last = st["history"][-1]
    assert last["by"] == "outside" and last["lines"] == [] and last["ok"] is True and "outside" in last["messages"][0]
    assert api.call("/api/undo")["ok"] and set(api.objects()) == {"cube"}
    assert api.call("/api/redo")["ok"] and set(api.objects()) == {"cube", "cone"}
    # a Studio edit right after an outside one: both are steps, in order
    run_lines(["add torus"], str(env.scene))
    assert api.run("add sphere")["ok"]
    assert set(api.objects()) == {"cube", "cone", "torus", "sphere"}
    assert [h["by"] for h in api.state()["history"][-2:]] == ["outside", "studio"]
    api.call("/api/undo")
    assert set(api.objects()) == {"cube", "cone", "torus"}
    api.call("/api/undo")
    assert set(api.objects()) == {"cube", "cone"}


def test_the_watcher_thread_notices_another_process(api, env):
    watcher = threading.Thread(target=api.studio.watch, daemon=True)
    watcher.start()
    v = api.doc.version
    out = subprocess.run([sys.executable, "-B", "-m", "chimera3d", "--scene", str(env.scene), "add", "cone"],
                         env=child_env(), capture_output=True, timeout=120, cwd=str(env.tmp))
    assert out.returncode == 0, out.stderr.decode()[-500:]
    assert wait_for(lambda: api.doc.version > v, timeout=10), "the watcher polls twice a second"
    st = api.state()
    assert [o["name"] for o in st["scene"]["objects"]] == ["cone"] and st["history"][-1]["by"] == "outside"
    api.studio.stopping.set()
    watcher.join(timeout=5)
    assert not watcher.is_alive()


# ====================================================================== geometry blobs

def test_mesh_blob(api, env):
    """Positions, normals, sRGB vertex colours, uvs (a textured material) and indices grouped by material."""
    sc = Scene()
    sc.images["poster"] = (write_png(env.tmp / "poster.png").read_bytes(), "image/png")
    sc.materials["stone"] = Material(name="stone", texture="poster")
    sc.materials["moss"] = Material(name="moss", color=(0.1, 0.6, 0.1, 1.0))
    pos = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 1]], np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 1, 4], [1, 2, 4]], np.int32)
    cols = np.array([[1, 0, 0, 1], [0, 1, 0, 0.5], [0, 0, 1, 1], [0.5, 0.5, 0.5, 1], [0.2, 0.4, 0.8, 1]], np.float32)
    uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]], np.float32)
    mesh = Mesh(positions=pos, faces=faces, colors=cols, uvs=uvs, face_materials=[1, 0, 1, 0])
    sc.add(Obj(name="rock", kind="mesh", data=mesh, materials=["stone", "moss"], location=(1, 2, 3)))
    sc.add(Obj(name="plain", kind="mesh", data=Mesh(positions=pos, faces=faces)))
    path = env.tmp / "made.c3d"
    sc.save(str(path))
    res = api.call("/api/open", {"path": str(path)})
    assert res["ok"] and res["doc"]["kind"] == "scene" and res["doc"]["agents_scene"] is False
    objs = api.objects()
    header, a, _ = api.blob("rock")
    assert header["name"] == "rock" and header["kind"] == "mesh"
    assert header["fingerprint"] == objs["rock"]["fingerprint"] != ""
    assert header["verts"] == 5 and header["faces"] == 4 and isinstance(header["smooth"], bool)
    assert set(header["buffers"]) == {"positions", "normals", "colors", "uvs", "indices"}
    types = {k: (b["type"], b["size"], b["count"]) for k, b in header["buffers"].items()}
    assert types == {"positions": ("f32", 3, 5), "normals": ("f32", 3, 5), "colors": ("u8", 4, 5),
                     "uvs": ("f32", 2, 5), "indices": ("u32", 1, 12)}
    assert np.array_equal(a["positions"], pos), "object space: the summary's world_matrix places it"
    assert np.allclose(np.linalg.norm(a["normals"], axis=1), 1.0, atol=1e-4)
    assert np.array_equal(a["uvs"], uvs)
    expect = np.concatenate([srgb(cols[:, :3]), cols[:, 3:]], axis=1) * 255.0
    assert np.abs(a["colors"].astype(float) - expect).max() <= 1.0, "sRGB + alpha as bytes"
    # triangles grouped by material, start/count in indices, covering every triangle once
    tris = a["indices"].reshape(-1, 3)
    groups = header["groups"]
    assert [g["material"] for g in groups] == ["stone", "moss"]
    assert groups[0]["start"] == 0 and groups[0]["start"] + groups[0]["count"] == groups[1]["start"]
    assert groups[1]["start"] + groups[1]["count"] == len(a["indices"])
    for g, mat in zip(groups, (0, 1)):
        got = tris[g["start"] // 3:(g["start"] + g["count"]) // 3]
        want = faces[np.array([1, 0, 1, 0]) == mat]
        assert sorted(map(tuple, got.tolist())) == sorted(map(tuple, want.tolist()))
    # no vertex colours, no texture: no colors, no uvs; one group without a material
    header, a, _ = api.blob("plain")
    assert set(header["buffers"]) == {"positions", "normals", "indices"}
    assert header["groups"] == [{"start": 0, "count": 12, "material": None}]
    assert a["indices"].max() < 5


def test_points_and_splats_blobs(api, env):
    rng = np.random.default_rng(3)
    n = 500
    sc = Scene()
    cols = np.concatenate([rng.uniform(0, 1, (n, 3)), np.ones((n, 1))], axis=1)
    sc.add(Obj(name="cloud", kind="points", data=Points(positions=rng.normal(size=(n, 3)), colors=cols,
                                                        radii=np.full(n, 0.02), point_size=0.01)))
    sc.add(Obj(name="bare", kind="points", data=Points(positions=rng.normal(size=(10, 3)), point_size=0.05)))
    m = 300
    spl = Splats(positions=rng.normal(size=(m, 3)), scales=np.full((m, 3), 0.01),
                 rotations=np.tile([1.0, 0, 0, 0], (m, 1)), colors=rng.uniform(0, 1, (m, 3)),
                 opacities=np.full(m, 0.8))
    sc.add(Obj(name="gs", kind="splats", data=spl))
    sc.add(Obj(name="pivot", kind="empty", location=(1, 1, 1)))
    path = env.tmp / "clouds.c3d"
    sc.save(str(path))
    assert api.call("/api/open", {"path": str(path)})["ok"]
    objs = api.objects()
    assert objs["cloud"]["counts"] == {"points": n} and objs["gs"]["counts"] == {"splats": m}
    assert objs["pivot"]["kind"] == "empty" and objs["pivot"]["fingerprint"] == "" and objs["pivot"]["counts"] == {}
    header, _, _ = api.blob("pivot")
    assert header["kind"] == "empty" and header["buffers"] == {} and header["bytes"] == 0
    header, a, _ = api.blob("cloud")
    assert header["kind"] == "points" and header["points"] == n and header["fingerprint"] == objs["cloud"]["fingerprint"]
    types = {k: (b["type"], b["size"], b["count"]) for k, b in header["buffers"].items()}
    assert types == {"positions": ("f32", 3, n), "colors": ("u8", 4, n), "radii": ("f32", 1, n)}
    loaded = Scene.load(str(path)).objects["cloud"].data
    assert np.array_equal(a["positions"], loaded.positions)
    assert np.abs(a["colors"][:, :3].astype(float) - srgb(loaded.colors[:, :3]) * 255).max() <= 1.0
    assert np.allclose(a["radii"][:, 0], 0.02)
    header, a, _ = api.blob("bare")                     # no colours: white; no radii: the header's point_size
    assert set(header["buffers"]) == {"positions", "colors"} and header["point_size"] == pytest.approx(0.05)
    assert (a["colors"] == 255).all()
    header, a, _ = api.blob("gs")
    assert header["kind"] == "splats" and header["splats"] == m and header["fingerprint"] == objs["gs"]["fingerprint"]
    types = {k: (b["type"], b["size"], b["count"]) for k, b in header["buffers"].items()}
    assert types == {"positions": ("f32", 3, m), "scales": ("f32", 3, m), "rotations": ("f32", 4, m),
                     "colors": ("u8", 4, m)}
    loaded = Scene.load(str(path)).objects["gs"].data
    assert np.array_equal(a["positions"], loaded.positions) and np.allclose(a["scales"], 0.01)
    assert np.allclose(a["rotations"], [1, 0, 0, 0])
    assert np.abs(a["colors"][:, :3].astype(float) - loaded.colors * 255).max() <= 1.0, "splat colours are sRGB"
    assert (np.abs(a["colors"][:, 3].astype(float) - 0.8 * 255) <= 1).all(), "alpha = opacity"


def test_big_point_clouds_and_splats_are_thinned_for_the_view(api, env):
    """?max=N spreads N of a cloud's points (or splats) evenly over it for drawing; the scene keeps them all."""
    rng = np.random.default_rng(5)
    n, m = 5000, 3000
    sc = Scene()
    pos = rng.normal(size=(n, 3)).astype(np.float32)
    cols = np.concatenate([rng.uniform(0, 1, (n, 3)), np.ones((n, 1))], axis=1)
    sc.add(Obj(name="cloud", kind="points", data=Points(positions=pos, colors=cols, radii=np.full(n, 0.01))))
    sc.add(Obj(name="gs", kind="splats", data=Splats(
        positions=rng.normal(size=(m, 3)), scales=np.full((m, 3), 0.01), rotations=np.tile([1.0, 0, 0, 0], (m, 1)),
        colors=rng.uniform(0, 1, (m, 3)), opacities=np.full(m, 0.5))))
    sc.add(Obj(name="tri", kind="mesh", data=Mesh(positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]])))
    path = env.tmp / "big-cloud.c3d"
    sc.save(str(path))
    assert api.call("/api/open", {"path": str(path)})["ok"]

    def blob(query):
        r = api.get(query)
        assert r.status == 200, (query, r.body[:200])
        return parse_blob(r.body)

    header, a = blob("/api/geometry/cloud")                          # under the default limit: all of them
    assert header["shown"] == header["total"] == header["points"] == n and len(a["positions"]) == n
    header, a = blob("/api/geometry/cloud?max=1000")
    assert header["shown"] == 1000 and header["total"] == header["points"] == n
    assert {k: b["count"] for k, b in header["buffers"].items()} == {"positions": 1000, "colors": 1000, "radii": 1000}
    loaded = Scene.load(str(path)).objects["cloud"].data.positions
    assert np.array_equal(a["positions"][0], loaded[0]) and np.array_equal(a["positions"][-1], loaded[-1])
    assert len({tuple(p) for p in a["positions"].tolist()}) == 1000, "evenly spread, no repeats"
    assert blob("/api/geometry/cloud?max=1000")[1]["positions"].tobytes() == a["positions"].tobytes(), \
        "the same points every time (no flicker)"
    assert blob("/api/geometry/cloud?max=10")[0]["shown"] == 1000            # never fewer than 1000
    assert blob("/api/geometry/cloud?max=lots")[0]["shown"] == n             # not a number: no limit
    header, a = blob("/api/geometry/gs?max=1000")
    assert header["shown"] == 1000 and header["total"] == header["splats"] == m
    assert all(b["count"] == 1000 for b in header["buffers"].values())
    header, _ = blob("/api/geometry/tri?max=1000")                    # meshes are never thinned
    assert header["buffers"]["indices"]["count"] == 3
    assert api.objects()["cloud"]["counts"] == {"points": n}


def test_blobs_for_objects_without_geometry_and_names_that_need_encoding(api, env):
    res = api.run("light point", "camera", "add cube", "rename cube Fels.001-é")
    assert res["ok"], msgs(res)
    objs = api.objects()
    assert "Fels.001-é" in objs
    for o in objs.values():
        header, _, _ = api.blob(o["name"])
        assert header["name"] == o["name"] and header["kind"] == o["kind"]
        if o["kind"] in ("light", "camera"):
            assert header["buffers"] == {} and header["bytes"] == 0 and header["fingerprint"] == ""
    header, _, _ = api.blob("Fels.001-é")
    assert header["buffers"]["indices"]["count"] == 36
    for name in ("nope", "a b", "../server.py", "cube"):
        r = api.get("/api/geometry/" + quote(name, safe=""))
        assert r.status == 404 and r.json()["message"].startswith("error: no object"), name


def test_a_million_triangle_mesh(api, env):
    n = 708                                                  # 708 x 708 vertices: 999,698 triangles
    xs, ys = np.meshgrid(np.linspace(0, 10, n, dtype=np.float32), np.linspace(0, 10, n, dtype=np.float32))
    pos = np.stack([xs.ravel(), ys.ravel(), np.sin(xs.ravel()) * 0.1], axis=1).astype(np.float32)
    i = np.arange(n * n, dtype=np.int32).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    sc = Scene()
    sc.add(Obj(name="terrain", kind="mesh", data=Mesh(positions=pos, faces=faces)))
    path = env.tmp / "big.c3d"
    sc.save(str(path))
    assert api.call("/api/open", {"path": str(path)})["ok"]
    t0 = time.monotonic()
    objs = api.objects()
    assert objs["terrain"]["counts"] == {"verts": n * n, "faces": len(faces)} and len(faces) > 999_000
    header, arr, raw = api.blob("terrain")
    assert time.monotonic() - t0 < 20
    v, f = n * n, len(faces)
    assert len(raw) == 8 + struct.unpack("<I", raw[4:8])[0] + v * 12 * 2 + f * 3 * 4
    assert np.array_equal(arr["positions"], pos) and int(arr["indices"].max()) == v - 1
    assert api.run("move terrain 0,0,1")["changed"]
    assert api.objects()["terrain"]["fingerprint"] == header["fingerprint"]


def test_fingerprint_kept_by_transforms_and_changed_by_decimate(api):
    assert api.run("add sphere")["ok"]
    fp = api.objects()["sphere"]["fingerprint"]
    h0, _, raw0 = api.blob("sphere")
    assert h0["fingerprint"] == fp
    for line in ("move sphere 1,0,0", "rotate sphere z 30", "rotate sphere 1,1,0 45", "scale sphere 2",
                 "hide sphere", "show sphere", "ground sphere", "center sphere xy"):
        res = api.run(line)
        assert res["ok"], (line, msgs(res))
        o = api.objects()["sphere"]
        assert o["fingerprint"] == fp, line
        assert api.blob("sphere")[2] == raw0, f"{line}: same fingerprint, same blob"
    assert api.run("rename sphere ball")["ok"]
    assert api.objects()["ball"]["fingerprint"] == fp
    faces = api.objects()["ball"]["counts"]["faces"]
    assert api.run("decimate ball 50%")["ok"]
    o = api.objects()["ball"]
    assert o["fingerprint"] != fp and o["counts"]["faces"] < faces
    h, a, _ = api.blob("ball")
    assert h["fingerprint"] == o["fingerprint"] and h["faces"] == o["counts"]["faces"]
    assert len(a["indices"]) == 3 * o["counts"]["faces"] and len(a["positions"]) == o["counts"]["verts"]
    assert api.run("normals ball flat")["ok"]
    assert api.objects()["ball"]["fingerprint"] != o["fingerprint"]


def test_same_fingerprint_means_the_same_blob(api, env):
    pic = write_png(env.tmp / "pic.png")
    assert api.run("add cube")["ok"]
    for line in ("color cube ff0000", f"texture cube {pic} uv"):
        before = api.objects()["cube"]["fingerprint"], api.blob("cube")
        assert api.run(line)["ok"], line
        after = api.objects()["cube"]["fingerprint"], api.blob("cube")
        if after[0] == before[0]:
            assert after[1][2] == before[1][2], (line, before[1][0]["groups"], after[1][0]["groups"],
                                                 sorted(before[1][0]["buffers"]), sorted(after[1][0]["buffers"]))


def test_image_endpoint(api, env):
    pic = write_png(env.tmp / "pic.png")
    assert api.run("add cube", f"texture cube {pic}")["ok"]
    images = api.state()["scene"]["images"]
    assert len(images) == 1
    r = api.get("/api/image/" + quote(images[0], safe=""))
    assert r.status == 200 and r.headers["content-type"] == "image/png" and r.body.startswith(PNG_MAGIC)
    r = api.get(f"/api/image/{quote(images[0], safe='')}?token={api.studio.token}", token=False)   # as <img>
    assert r.status == 200 and r.body.startswith(PNG_MAGIC)
    assert api.get("/api/image/nope").status == 404


# ====================================================================== model files: open, edit, save

def test_open_a_model_file_edit_and_save_it_back(api, env):
    m = make_models(env.tmp / "models")
    before = sorted(os.listdir(m.folder))
    res = api.call("/api/open", {"path": str(m.rock)})
    assert res["ok"], res["message"]
    doc = res["doc"]
    assert doc["kind"] == "file" and doc["source"] == str(m.rock) and doc["name"] == "rock.glb"
    assert doc["dirty"] is False and doc["can_undo"] is False and doc["agents_scene"] is False
    assert doc["source_exists"] is True
    work = Path(doc["scene"])
    assert work.parent.parent == env.data / "scenes" / "studio" and work.parent.name.startswith(".run") and work.suffix == ".c3d"
    assert set(api.objects()) == {"cube", "sphere"}
    assert api.state()["history"][0]["lines"][0].startswith("open ")
    assert api.run("add cone --at 3,0,0")["doc"]["dirty"] is True
    old = m.rock.read_bytes()
    os.utime(m.rock, (1000, 1000))                     # (so a coarse file clock cannot hide the write)
    res = api.call("/api/save")
    assert res["ok"], res["message"]
    assert res["path"] == str(m.rock) and res["doc"]["dirty"] is False and res["doc"]["source"] == str(m.rock)
    assert m.rock.stat().st_mtime != 1000 and m.rock.read_bytes() != old
    assert sorted(os.listdir(m.folder)) == before
    assert m.rock.read_bytes()[:4] == b"glTF"
    assert len(load_file(str(m.rock)).objects) == 3
    res = api.call("/api/open", {"path": str(m.rock)})               # opened again: the cone is in the file
    assert res["ok"] and set(api.objects()) == {"cube", "sphere", "cone"}
    assert res["doc"]["dirty"] is False and res["doc"]["can_undo"] is False
    # a .c3d scene has nothing to save: it saves as it changes
    res = api.call("/api/open-agents")
    assert res["ok"] and res["doc"]["agents_scene"] is True and res["doc"]["scene"] == str(env.scene)
    res = api.call("/api/save")
    assert res["ok"] and res["path"] == str(env.scene) and "saves as you change it" in res["message"]


def test_save_keeps_hidden_objects_and_says_so(api, env):
    """Save writes the whole document: a hidden object is still part of it (export alone would leave it out)."""
    m = make_models(env.tmp / "models")
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    assert api.run("hide sphere")["ok"]
    res = api.call("/api/save")
    assert res["ok"] and "hidden objects are in the file too: sphere" in res["message"], res["message"]
    assert sorted(load_file(str(m.rock)).objects) == ["cube", "sphere"]
    assert [n for n, o in api.objects().items() if not o["visible"]] == ["sphere"]   # still hidden in the Studio
    assert api.run("show sphere")["ok"]
    res = api.call("/api/save")
    assert res["ok"] and "hidden" not in res["message"] and len(load_file(str(m.rock)).objects) == 2


def test_the_dirty_flag(api, env):
    m = make_models(env.tmp / "models")
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]

    def dirty():
        return api.state()["doc"]["dirty"]

    assert api.run("frobnicate")["ok"] is False and dirty() is False        # nothing changed
    assert api.run("move cube 0,0,1")["ok"] and dirty() is True
    assert api.call("/api/undo")["ok"] and dirty() is False                 # back where it was opened
    assert api.call("/api/redo")["ok"] and dirty() is True
    assert api.call("/api/save")["ok"] and dirty() is False
    run_lines(["move cube 0,0,1"], api.doc.scene_path)                       # an agent edits the working scene
    assert api.doc.check_outside() and dirty() is True
    # a scene document is never 'unsaved'
    assert api.call("/api/open-agents")["ok"]
    assert api.run("add cube")["ok"] and dirty() is False


def test_undo_after_save_marks_the_document_unsaved(api, env):
    m = make_models(env.tmp / "models")
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    assert api.run("add cone")["ok"]
    assert api.call("/api/save")["ok"]
    assert api.call("/api/undo")["ok"]
    assert set(api.objects()) == {"cube", "sphere"} and len(load_file(str(m.rock)).objects) == 3
    assert api.state()["doc"]["dirty"] is True


def test_a_point_cloud_ply_opens_and_saves_as_points(api, env):
    m = make_models(env.tmp / "models")
    assert api.call("/api/open", {"path": str(m.dots)})["ok"]
    (name, o), = api.objects().items()
    assert o["kind"] == "points" and o["counts"] == {"points": 400}
    res = api.run(f"downsample {name} 100")
    assert res["ok"], msgs(res)
    assert api.objects()[name]["counts"]["points"] <= 100
    res = api.call("/api/save")
    assert res["ok"] and res["path"] == str(m.dots), res["message"]
    assert m.dots.read_bytes()[:4] == b"ply\n"
    (saved,) = load_file(str(m.dots)).objects.values()
    assert saved.kind == "points" and saved.data.n_points == api.objects()[name]["counts"]["points"]
    # a .ply holds one kind of data: adding a mesh makes Save refuse (the file stays as it was)
    assert api.run("add cube")["ok"]
    data = m.dots.read_bytes()
    res = api.call("/api/save")
    assert res["ok"] is False and res["message"].startswith("error:")
    assert res["doc"]["dirty"] is True and m.dots.read_bytes() == data


def test_a_mixxer_file_stays_a_mixxer_export(api, env):
    m = make_models(env.tmp / "models")
    before = sorted(os.listdir(m.folder))
    res = api.call("/api/open", {"path": str(m.mixxer)})
    assert res["ok"] and res["doc"]["name"] == "thing__mesh.glb"
    (name, o), = api.objects().items()
    size = np.subtract(*np.array(o["bounds"])[::-1])
    assert api.run(f"scale {name} 2")["ok"]
    res = api.call("/api/save")
    assert res["ok"], res["message"]
    assert res["path"] == str(m.mixxer) and "for mixxer" in res["message"]
    assert api.state()["history"][-1]["lines"] == [f"export {D.quote(m.mixxer)} --target mixxer --format glb"]
    assert sorted(os.listdir(m.folder)) == before, "written in place: no thing__mesh__mesh.glb"
    sc = load_file(str(m.mixxer))
    (saved,) = sc.objects.values()                                          # Mixxer takes one mesh
    assert saved.kind == "mesh" and saved.data.n_verts <= 65535
    lo, hi = sc.bounds()
    assert np.allclose(np.asarray(hi) - np.asarray(lo), size * 2, rtol=0.02)


def crate_model(path: Path) -> bytes:
    """A prop as Chimera's shelf has them (Blender's exporter, images as WebP): node, mesh and material 'asset', a
    textured quad whose picture is a WebP through EXT_texture_webp, required. -> the WebP's bytes."""
    import io
    from PIL import Image, features
    from chimera3d.io import gltf as G
    if not features.check("webp"):
        pytest.skip("this Pillow cannot write WebP")
    px = np.random.default_rng(0).integers(0, 255, (96, 96, 3), dtype=np.uint8)       # (a PNG of it is ~27 KB)
    buf = io.BytesIO()
    Image.fromarray(px, "RGB").save(buf, format="WEBP", quality=80)
    webp = buf.getvalue()
    blobs = [np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32).tobytes(),
             np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32).tobytes(),
             np.array([0, 1, 2, 0, 2, 3], np.uint16).tobytes(), webp]
    views, binc = [], b""
    for b in blobs:
        views.append({"buffer": 0, "byteOffset": len(binc), "byteLength": len(b)})
        binc += b + b"\0" * (-len(b) % 4)
    doc = {"asset": {"version": "2.0", "generator": "Khronos glTF Blender I/O v5.2.40"}, "scene": 0,
           "scenes": [{"nodes": [0]}], "nodes": [{"name": "asset", "mesh": 0}],
           "meshes": [{"name": "asset", "primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2,
                                                         "material": 0}]}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                         {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"},
                         {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"}],
           "bufferViews": views, "buffers": [{"byteLength": len(binc)}],
           "materials": [{"name": "asset", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
           "textures": [{"sampler": 0, "extensions": {"EXT_texture_webp": {"source": 0}}}], "samplers": [{}],
           "images": [{"bufferView": 3, "mimeType": "image/webp"}],
           "extensionsUsed": ["EXT_texture_webp"], "extensionsRequired": ["EXT_texture_webp"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(G.glb_bytes(doc, binc))
    return webp


def test_a_chimera_prop_saves_back_as_it_came(api, env):
    """Studio findings: Chimera's props are called 'asset' and carry a WebP picture. The model document's object takes
    the file's name (crate; the state still says what the file calls it), a line that calls it asset still finds it,
    and Save writes it back as it came: node 'asset', the same WebP bytes (EXT_texture_webp, required), about the
    same size, and an answer that names no target."""
    path = env.tmp / "models" / "crate.glb"
    webp = crate_model(path)
    size = path.stat().st_size
    assert api.call("/api/open", {"path": str(path)})["ok"]
    objs = api.objects()
    assert list(objs) == ["crate"] and objs["crate"]["name_in_file"] == "asset"
    res = api.run("scale asset 2")
    assert res["ok"] and "scale crate x2" in msgs(res), msgs(res)
    res = api.call("/api/save")
    assert res["ok"] and res["message"].startswith("exported crate: glb") and "1 texture" in res["message"], res
    assert "for blender" not in res["message"]
    assert api.state()["history"][-1]["lines"] == [f"export {D.quote(path)} --format glb"]
    data = path.read_bytes()
    n = struct.unpack_from("<I", data, 12)[0]
    doc, binc = json.loads(data[20:20 + n]), data[28 + n:]
    assert [x["name"] for x in doc["nodes"]] == ["asset"] and doc["extensionsRequired"] == ["EXT_texture_webp"]
    bv = doc["bufferViews"][doc["images"][0]["bufferView"]]
    assert binc[bv["byteOffset"]:bv["byteOffset"] + bv["byteLength"]] == webp
    assert len(data) <= size + 1024
    assert api.call("/api/open", {"path": str(path)})["ok"] and list(api.objects()) == ["crate"]   # (and again)
    res = api.run("rename crate box")                                  # a typed name goes into the file from now on
    assert res["ok"] and "files you export now call it box, not asset" in msgs(res), msgs(res)
    assert "name_in_file" not in api.objects()["box"]


@pytest.mark.skipif(not shutil.which("node"), reason="needs node to run the page's script")
def test_an_embedding_pages_select_finds_names_as_command_lines_do():
    """Review finding: a page's select took a part's name in its file before an object's own name in another case
    ('asset' picked crate, while 'scale asset 2' changes Asset), and missed own names in another case. The page
    (app.js namesFromParent) looks names up in Scene.get's order: checked against Scene.get itself."""
    src = (Path(S.STATIC) / "app.js").read_text(encoding="utf-8")
    m = re.search(r"\nfunction namesFromParent\(names\) \{\n.*?\n\}\n", src, flags=re.S)
    assert m, "app.js has namesFromParent"
    crate = {"name": "crate", "name_in_file": "asset"}
    cases = [([{"name": "Asset"}, crate], "asset"), ([crate], "CRATE"), ([crate], "ASSET"), ([crate], "crate"),
             ([crate, {"name": "crate2", "name_in_file": "asset"}], "asset"),
             ([{"name": "rock"}, {"name": "Rock2", "name_in_file": "Rock"}], "Rock"),
             ([{"name": "Rock"}, {"name": "rock"}], "ROCK"), ([crate, {"name": "rock"}], "nope")]
    script = ("let S;\n" + m.group(0) + f"const CASES = {json.dumps(cases)};\n"
              "process.stdout.write(JSON.stringify(CASES.map(([objs, name]) => {\n"
              "  S = { objects: new Map(objs.map((o) => [o.name, o])) };\n"
              "  return namesFromParent([name])[0];\n})));\n")
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    tri = Mesh(np.eye(3), [[0, 1, 2]])
    for (objs, name), got in zip(cases, json.loads(out.stdout)):
        sc = Scene()
        for o in objs:
            sc.add(Obj(o["name"], "mesh", tri.copy(), meta={k: v for k, v in o.items() if k == "name_in_file"}))
        try:
            want = sc.get(name).name
        except Exception:                                              # (no such object: the name as it came)
            want = name
        assert got == want, (objs, name)


def test_open_errors_keep_the_document(api, env):
    m = make_models(env.tmp / "models")
    api.run("add cube")
    v = api.doc.version
    (env.tmp / "notes.txt").write_text("hello")
    (env.tmp / "broken.glb").write_bytes(b"glTF but not really")
    cases = [(env.tmp / "notes.txt", ".c3d"), (env.tmp / "missing.glb", "no file"), (env.tmp, "the Studio opens"),
             (env.tmp / "broken.glb", "error:"), ("", "error:")]
    for path, words in cases:
        res = api.call("/api/open", {"path": str(path)})
        assert res["ok"] is False and res["message"].startswith("error:") and words in res["message"], (path, res)
        assert res["doc"]["scene"] == str(env.scene) and res["doc"]["version"] == v
    assert set(api.objects()) == {"cube"}
    # '~' is the home folder
    shutil.copyfile(m.rock, env.home / "rock.glb")
    res = api.call("/api/open", {"path": "~/rock.glb"})
    assert res["ok"] and res["doc"]["source"] == str(env.home / "rock.glb")


def test_file_names_with_spaces_quotes_and_accents(api, env):
    """Paths go into command lines (open, export): they must be quoted, whatever the name."""
    m = make_models(env.tmp / "models")
    dq = "'" if os.name == "nt" else '"'                  # (Windows file names cannot have a double quote)
    folder = env.tmp / f"my models 'n' {dq}stuff{dq}"
    folder.mkdir()
    odd = folder / f"rock's {dq}best{dq} v2 é.glb"
    shutil.copyfile(m.rock, odd)
    res = api.call("/api/open", {"path": str(odd)})
    assert res["ok"], res["message"]
    assert res["doc"]["name"] == odd.name and res["doc"]["source"] == str(odd)
    work = Path(res["doc"]["scene"])
    assert work.parent.parent == env.data / "scenes" / "studio" and work.parent.name.startswith(".run") and re.fullmatch(r"[\w.-]+\.c3d", work.name)
    assert api.run("add cone")["ok"]
    res = api.call("/api/save")
    assert res["ok"] and res["path"] == str(odd), res["message"]
    assert len(load_file(str(odd)).objects) == 3 and sorted(os.listdir(folder)) == [odd.name]
    copy = folder / "it's a copy.c3d"
    res = api.call("/api/save-as", {"path": str(copy)})
    assert res["ok"] and res["doc"]["scene"] == str(copy) and len(Scene.load(str(copy)).objects) == 3
    web = folder / f"for the {dq}web{dq}.glb"
    res = api.call("/api/export", {"target": "web", "path": str(web)})
    assert res["ok"] and res["files"] == [str(web)], res["message"]


def test_a_failed_reopen_of_the_open_file_keeps_its_edits(api, env):
    m = make_models(env.tmp / "models")
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    assert api.run("add cone")["ok"]
    m.rock.write_bytes(b"glTF half")
    assert api.call("/api/open", {"path": str(m.rock)})["ok"] is False
    st = api.state()
    assert st["scene"] is not None and {o["name"] for o in st["scene"]["objects"]} == {"cube", "sphere", "cone"}


def test_save_as_c3d_then_glb(api, env):
    folder = env.tmp / "saved"
    folder.mkdir()
    assert api.run("add cube")["ok"]
    copy = folder / "copy.c3d"
    res = api.call("/api/save-as", {"path": str(copy)})
    assert res["ok"] and res["path"] == str(copy), res["message"]
    doc = res["doc"]
    assert doc["kind"] == "scene" and doc["scene"] == str(copy) and doc["agents_scene"] is False
    assert doc["name"] == "copy.c3d" and doc["dirty"] is False
    assert api.run("add sphere")["ok"]                                 # the Studio now edits the copy
    assert set(Scene.load(str(copy)).objects) == {"cube", "sphere"}
    assert set(Scene.load(str(env.scene)).objects) == {"cube"}, "the agents' scene is left alone"
    res = api.call("/api/save-as", {"path": str(copy)})
    assert res["ok"] and "being edited" in res["message"]
    glb = folder / "final.glb"
    res = api.call("/api/save-as", {"path": str(glb)})
    assert res["ok"] and res["path"] == str(glb), res["message"]
    doc = res["doc"]
    assert doc["kind"] == "file" and doc["source"] == str(glb) and doc["name"] == "final.glb"
    assert doc["dirty"] is False and doc["source_exists"] is True
    assert glb.read_bytes()[:4] == b"glTF" and len(load_file(str(glb)).objects) == 2
    assert api.run("add cone")["doc"]["dirty"] is True
    assert api.call("/api/save")["ok"] and len(load_file(str(glb)).objects) == 3
    assert api.state()["recent"][0] == str(glb)
    # refused: a folder that is not there, a type the Studio does not write; the document stays
    for path, words in ((env.tmp / "nope" / "x.glb", "no folder"), (folder / "x.txt", "save as one of")):
        res = api.call("/api/save-as", {"path": str(path)})
        assert res["ok"] is False and words in res["message"] and res["doc"]["source"] == str(glb)
    assert not (env.tmp / "nope").exists()


def test_export_targets_and_the_file_endpoint(api, env):
    out = env.data / "out"
    assert api.run("add cube", "add sphere --at 2,0,0")["ok"]
    files = {}
    for target in ("blender", "mixxer", "web"):
        res = api.call("/api/export", {"target": target})
        assert res["ok"], (target, res["message"])
        assert res["files"] and all(Path(f).parent == out and Path(f).is_file() for f in res["files"]), res["files"]
        files[target] = res["files"]
    assert files["mixxer"][0].endswith("__mesh.glb")
    elsewhere = env.tmp / "elsewhere"
    elsewhere.mkdir()
    res = api.call("/api/export", {"target": "web", "obj": "cube", "path": str(elsewhere / "just the cube.glb")})
    assert res["ok"] and res["files"] == [str(elsewhere / "just the cube.glb")], res
    assert list(load_file(res["files"][0]).objects) == ["cube"]
    r = api.post("/api/export", {"target": "printer"})
    assert r.status == 400 and r.json()["ok"] is False
    # /api/file shows what the Studio wrote, and pictures in <data>/out or <data>/renders; nothing else
    shown = res["files"][0]
    r = api.get("/api/file?" + urlencode({"path": shown}))
    assert r.status == 200 and r.body == Path(shown).read_bytes()
    assert r.headers["content-type"] == "application/octet-stream"
    write_png(out / "made-elsewhere.png")
    r = api.get("/api/file?" + urlencode({"path": str(out / "made-elsewhere.png"), "token": api.studio.token}),
                token=False)
    assert r.status == 200 and r.headers["content-type"] == "image/png" and r.body.startswith(PNG_MAGIC)
    secret = write_png(env.tmp / "secret.png")
    symlink(secret, out / "link.png")                     # (a link inside out/ to a file outside it)
    for path in (secret, out / "link.png", out / ".." / ".." / "secret.png", out, env.scene, "/etc/hosts",
                 elsewhere / "other.glb", ""):
        r = api.get("/api/file?" + urlencode({"path": str(path)}))
        assert r.status == 404 and r.json()["message"] == "error: not a file the Studio can show", path
    assert api.get("/api/file?" + urlencode({"path": shown}), token=False).status == 401
    # an empty scene has nothing to export: the command's own message, HTTP 200
    assert api.run("delete all")["ok"]
    res = api.call("/api/export", {"target": "blender"})
    assert res["ok"] is False and res["message"].startswith("error: nothing to export")


def test_render_and_show_the_picture(api, env):
    assert api.run("add cube")["ok"]
    res = api.call("/api/render", {"view": "front", "size": 10})            # (sizes are kept to 64..4096)
    assert res["ok"], res["message"]
    png = Path(res["files"][0])
    assert png.parent == env.data / "renders" and png.suffix == ".png" and png.read_bytes().startswith(PNG_MAGIC)
    from PIL import Image
    with Image.open(png) as im:
        assert max(im.size) == 64
    r = api.get("/api/file?" + urlencode({"path": str(png), "token": api.studio.token}), token=False)
    assert r.status == 200 and r.headers["content-type"] == "image/png" and r.body == png.read_bytes()
    assert api.state()["history"][-1]["lines"] == ["render --view front --size 64"]


def test_files_listing(api, env):
    m = make_models(env.tmp / "models")
    dl = env.home / "Downloads"
    (dl / "sub" / "deeper").mkdir(parents=True)
    (dl / "node_modules").mkdir()
    for name, when in (("old.glb", 1000), ("new.obj", 3000), ("mid.c3d", 2000), ("sub/inside.ply", 1500),
                       ("sub/deeper/too-deep.glb", 4000), (".hidden.glb", 5000), ("._rock.glb", 5000),
                       ("notes.txt", 5000), ("picture.png", 5000), ("node_modules/x.glb", 5000)):
        p = dl / name
        p.write_bytes(b"x")
        os.utime(p, (when, when))
    r = api.get("/api/files?where=downloads").json()
    assert r["ok"] and r["folder"] == str(dl)
    assert [f["name"] for f in r["files"]] == ["new.obj", "mid.c3d", "inside.ply", "old.glb"]
    f = r["files"][0]
    assert {k: f[k] for k in ("path", "name", "size", "mtime", "folder")} == {
        "path": str(dl / "new.obj"), "name": "new.obj", "size": 1, "mtime": 3000.0, "folder": str(dl)}
    r = api.get("/api/files?" + urlencode({"where": "folder", "path": str(m.folder)})).json()
    assert r["ok"] and {f["name"] for f in r["files"]} == {"rock.glb", "thing__mesh.glb", "dots.ply"}
    r = api.get("/api/files?where=home").json()
    assert r["ok"] and "new.obj" in {f["name"] for f in r["files"]}
    # recent: what was opened, newest first, only files that are still there
    for p in (m.rock, m.dots):
        assert api.call("/api/open", {"path": str(p)})["ok"]
    r = api.get("/api/files?where=recent").json()
    assert [f["path"] for f in r["files"]][:3] == [str(m.dots), str(m.rock), str(env.scene)]
    assert api.state()["recent"][:2] == [str(m.dots), str(m.rock)]
    os.remove(m.rock)
    assert str(m.rock) not in [f["path"] for f in api.get("/api/files?where=recent").json()["files"]]
    # exports
    assert api.call("/api/export", {"target": "blender"})["ok"]
    r = api.get("/api/files?where=out").json()
    assert r["ok"] and r["folder"] == str(env.data / "out") and r["files"]
    # no such place or folder
    for q in ("where=chimera&path=/no/such/folder", "where=bogus", "where=folder&path=" + quote(str(m.dots))):
        r = api.get("/api/files?" + q).json()
        assert r["ok"] is False and r["files"] == [], q
    r = api.get("/api/files?where=chimera").json()                       # Chimera is not on this 'computer'
    assert r["ok"] and r["files"] == []


def test_chimera_results_open_as_a_copy_and_save_into_out(studios, env):
    """A 3D file a Head returned in a Chimera chat: the Studio opens a copy, never writes Chimera's files, and Save
    writes <data>/out/<name> (where the mesh-tweaks Head finds models by name)."""
    m = make_models(env.tmp / "models")
    chat, fid = "a1b2c3d4e5f6a7b8", "0123456789abcdef"
    sessions = env.chimera / "sessions"
    (sessions / "files" / chat).mkdir(parents=True)
    blob = sessions / "files" / chat / fid
    shutil.copyfile(m.rock, blob)
    (sessions / f"{chat}.json").write_text(json.dumps({"title": "make me a rock", "messages": [
        {"role": "user", "text": "make me a rock"},
        {"role": "assistant", "plugin": "mesh-tweaks", "at": "2026-12-07T10:00:00Z",
         "files": [{"id": fid, "name": "rock.glb", "mime": "model/gltf-binary", "bytes": blob.stat().st_size},
                   {"id": "fedcba9876543210", "name": "notes.txt", "mime": "text/plain", "bytes": 3}]}]}))
    original = blob.read_bytes()
    api = studios()
    st = api.state()
    assert {p["key"]: p["path"] for p in st["places"]}["chimera"] == str(sessions)
    r = api.get("/api/chimera").json()
    assert r["ok"] and len(r["results"]) == 1
    res = r["results"][0]
    assert res["ref"] == f"chimera:{chat}/{fid}" and res["name"] == "rock.glb" and res["plugin"] == "mesh-tweaks"
    assert res["title"] == "make me a rock" and "path" not in res
    listed = api.get("/api/files?where=chimera").json()["files"]
    assert [f["path"] for f in listed] == [res["ref"]] and "make me a rock" in listed[0]["folder"]
    opened = api.call("/api/open", {"path": res["ref"]})
    assert opened["ok"], opened["message"]
    doc = opened["doc"]
    assert doc["kind"] == "file" and doc["source"] == str(env.data / "out" / "rock.glb")
    assert doc["origin"]["from"] == "chimera" and doc["origin"]["chat"] == chat and doc["source_exists"] is False
    assert set(api.objects()) == {"cube", "sphere"}
    assert api.run("add cone")["ok"]
    assert api.call("/api/save")["ok"]
    assert len(load_file(str(env.data / "out" / "rock.glb")).objects) == 3
    assert blob.read_bytes() == original and sorted(os.listdir(sessions / "files" / chat)) == [fid]
    for ref in (f"chimera:{chat}/ffffffffffffffff", "chimera:../../etc/passwd", "chimera:"):
        res = api.call("/api/open", {"path": ref})
        assert res["ok"] is False and res["message"].startswith("error:"), ref


def add_chimera_chat(sessions: Path, chat: str, fid: str, model: Path, title: str) -> str:
    """A Chimera chat whose reply carries a 3D file (as Chimera keeps them) -> its 'chimera:' reference."""
    (sessions / "files" / chat).mkdir(parents=True)
    shutil.copyfile(model, sessions / "files" / chat / fid)
    (sessions / f"{chat}.json").write_text(json.dumps({"title": title, "messages": [
        {"role": "assistant", "plugin": "mesh-tweaks", "at": time.time(),
         "files": [{"id": fid, "name": model.name, "mime": "model/gltf-binary", "bytes": model.stat().st_size}]}]}))
    return f"chimera:{chat}/{fid}"


def test_the_watcher_announces_new_chimera_results(api, env, monkeypatch):
    m = make_models(env.tmp / "models")
    sessions = env.chimera / "sessions"
    add_chimera_chat(sessions, "aaaaaaaaaaaa", "111111111111", m.rock, "an old chat")
    looks = []
    real = S.chimera.results
    monkeypatch.setattr(S.chimera, "results", lambda *a, **kw: looks.append(1) or real(*a, **kw))

    class FastTicks(threading.Event):             # the watcher's 0.5 s ticks, 50x faster
        def wait(self, timeout=None):
            return super().wait(0.01)

    api.studio.stopping = FastTicks()
    stream = EventStream(api.port, api.studio.token)
    try:
        stream.next("hello")
        watcher = threading.Thread(target=api.studio.watch, daemon=True)
        watcher.start()
        assert wait_for(lambda: looks, timeout=10), "the watcher looks at Chimera's chats"
        new = add_chimera_chat(sessions, "bbbbbbbbbbbb", "222222222222", m.mixxer, "a new chat")
        kind, data = stream.next("chimera-result", timeout=10)
        assert data["ref"] == new and data["name"] == "thing__mesh.glb" and data["title"] == "a new chat"
        assert data["plugin"] == "mesh-tweaks" and data["bytes"] == m.mixxer.stat().st_size
        api.studio.stopping.set()
        watcher.join(timeout=5)
    finally:
        stream.close()


def test_reveal_shows_files_only_and_never_runs_a_shell(api, env, monkeypatch):
    calls = []
    monkeypatch.setattr(S, "subprocess", SimpleNamespace(run=lambda args, **kw: calls.append(args)))
    res = api.call("/api/reveal", {"path": str(env.tmp / "nope.glb")})
    assert res["ok"] is False and res["message"].startswith("error: no file") and calls == []
    res = api.call("/api/reveal", {"path": str(env.scene)})
    assert res["ok"] is True and len(calls) == 1
    # an argument list (no shell) naming the file, or its folder where the system cannot select a file
    assert isinstance(calls[0], list) and ({str(env.scene), str(env.tmp)} & set(calls[0]))


def test_ping_and_shutdown(studios):
    api = studios()
    r = api.get("/api/ping").json()
    assert r["ok"] and r["studio"] and r["version"] == api.doc.version
    assert api.call("/api/shutdown") == {"ok": True, "message": "stopping"}
    api.thread.join(timeout=5)
    assert not api.thread.is_alive(), "serve_forever returned"


# ====================================================================== live sync: /api/events

def test_events_tell_the_page_what_changed(api, env):
    m = make_models(env.tmp / "models")
    one, two = EventStream(api.port, api.studio.token), EventStream(api.port, api.studio.token)
    try:
        assert b" 200 " in one.status_line and one.headers[b"content-type"] == b"text/event-stream"
        v = api.doc.version
        assert one.next() == ("hello", {"type": "hello", "version": v, "problem": None, "source_conflict": None})
        assert two.next("hello")[1]["version"] == v
        res = api.run("add cube")
        hid = api.doc.history[-1]["id"]
        assert one.next() == ("history", {"type": "history", "id": hid, "version": res["version"]})
        assert one.next() == ("changed", {"type": "changed", "version": res["version"], "by": "studio"})
        assert two.next("changed")[1]["version"] == res["version"]
        api.run("frobnicate")                                   # nothing changed: only its history entry
        assert one.next() == ("history", {"type": "history", "id": hid + 1, "version": res["version"]})
        res = api.run("add sphere", by="my-harness")
        assert one.next("changed") == ("changed", {"type": "changed", "version": res["version"], "by": "my-harness"})
        assert api.call("/api/undo")["ok"]
        assert one.next("changed") == ("changed", {"type": "changed", "version": api.doc.version, "by": "undo"})
        assert api.call("/api/redo")["ok"]
        assert one.next("changed") == ("changed", {"type": "changed", "version": api.doc.version, "by": "redo"})
        run_lines(["add cone"], str(env.scene))
        api.doc.check_outside()
        kind, data = one.next("changed")
        assert kind == "changed" and data["by"] == "outside" and data["version"] == api.doc.version
        res = api.call("/api/open", {"path": str(m.rock)})
        assert one.next("opened") == ("opened", {"type": "opened", "version": res["doc"]["version"] - 0})
        api.run("move cube 1,0,0")
        assert one.next("changed")[0] == "changed"
        res = api.call("/api/save")
        assert one.next("saved") == ("saved", {"type": "saved", "version": res["version"], "path": str(m.rock)})
    finally:
        one.close()
        two.close()
    r = api.get("/api/events", token=False)
    assert r.status == 401


# ====================================================================== the program: python -m chimera3d.studio

def scratch_runs(data: Path, pid: int):
    base = data / "scratch" / "studio"
    return sorted(p.name for p in base.glob(f"{pid}-*")) if base.is_dir() else []


def test_parent_pipe_stops_the_server_and_removes_its_undo_folder(env):
    """Chimera3D Studio.app runs the server with --parent-pipe: closing its stdin (the app quit) stops it."""
    s = StudioProcess(["--no-browser", "--port", "0", "--parent-pipe"], env.tmp, env.tmp / "studio-err.txt")
    try:
        assert s.info, f"no ready line: {s.line!r} {s.stderr()[-800:]}"
        assert re.fullmatch(r"http://127\.0\.0\.1:\d+/", s.info["url"]) and s.info["pid"] == s.proc.pid
        assert len(s.info["token"]) >= 24 and s.info["version"]
        status, body = s.get("/api/state")
        assert status == 200
        st = json.loads(body)
        assert st["doc"]["scene"] == str(env.scene) and st["doc"]["agents_scene"] is True
        assert st["data_dir"] == str(env.data)
        assert len(scratch_runs(env.data, s.proc.pid)) == 1, "its undo copies are in <data>/scratch/studio/<pid>-*"
        t0 = time.monotonic()
        s.proc.stdin.close()
        assert s.proc.wait(timeout=15) == 0, s.stderr()[-800:]
        assert time.monotonic() - t0 < 10
        assert scratch_runs(env.data, s.proc.pid) == [], "the undo folder goes with it"
        assert "Traceback" not in s.stderr()
    finally:
        s.stop()


@pytest.mark.skipif(os.name == "nt", reason="SIGTERM is a POSIX signal")
def test_sigterm_stops_the_server_cleanly(env):
    s = StudioProcess(["--no-browser", "--port", "0", "--token", "a-token-for-this-test-only-123",
                       "--allow-origin", "http://localhost:5173"], env.tmp, env.tmp / "studio-err.txt")
    try:
        assert s.info, f"no ready line: {s.line!r} {s.stderr()[-800:]}"
        assert s.info["token"] == "a-token-for-this-test-only-123"
        status, body = s.get("/api/state")
        assert status == 200 and json.loads(body)["embed_origins"] == ["http://localhost:5173"]
        assert scratch_runs(env.data, s.proc.pid)
        s.proc.send_signal(signal.SIGTERM)
        assert s.proc.wait(timeout=15) == 0, s.stderr()[-800:]
        assert scratch_runs(env.data, s.proc.pid) == []
    finally:
        s.stop()


def test_a_new_scene_path_is_not_swapped_for_the_agents_scene(env):
    new = env.tmp / "job" / "new.c3d"
    (env.tmp / "job").mkdir()
    s = StudioProcess(["--no-browser", "--port", "0", "--parent-pipe", "--scene", str(new)], env.tmp,
                      env.tmp / "studio-err.txt")
    try:
        if not s.info:                                       # refusing to start is fine too
            assert s.proc.wait(timeout=15) != 0
            return
        status, body = s.get("/api/state")
        assert status == 200
        assert json.loads(body)["doc"]["scene"] == str(new)
    finally:
        if s.proc.poll() is None:
            s.proc.stdin.close()
            try:
                s.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
        s.stop()


# ====================================================================== review fixes (2026-12-07)

def raw_exchange(port: int, data: bytes, want: int, timeout: float = 10.0) -> list:
    """Sends raw bytes on one connection and reads until `want` HTTP replies came (or it closed) -> status codes."""
    sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    try:
        sock.sendall(data)
        buf, codes = b"", []
        deadline = time.monotonic() + timeout
        while len(codes) < want and time.monotonic() < deadline:
            try:
                chunk = sock.recv(65536)
            except (socket.timeout, ConnectionResetError):
                break
            if not chunk:
                break
            buf += chunk
            codes = [int(m) for m in re.findall(rb"HTTP/1\.1 (\d{3}) ", buf)]
        return codes
    finally:
        sock.close()


def test_a_refused_body_is_never_read_as_a_request(api):
    """A refused POST's body is read (or the connection closed) before the answer, so a page elsewhere cannot hide a
    whole request in it, and an honest client's next request on that connection still works."""
    port, token = api.port, api.studio.token
    inner = (f"POST /api/run HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-C3D-Token: {token}\r\n"
             f"Content-Type: application/json\r\nContent-Length: 27\r\n\r\n" + '{"lines": ["add cube evil"]}'[:27])
    outer = (f"POST /api/run HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: http://evil.example\r\n"
             f"Content-Type: text/plain\r\nContent-Length: {len(inner)}\r\n\r\n{inner}")
    raw_exchange(port, outer.encode(), want=2, timeout=3)
    assert "evil" not in api.objects()
    body = b'{"lines": ["add cube"]}'
    wrong = (f"POST /api/run HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-C3D-Token: nope\r\n"
             f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n").encode() + body
    ping = f"GET /api/ping HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-C3D-Token: {token}\r\n\r\n".encode()
    assert raw_exchange(port, wrong + ping, want=2) == [401, 200]
    chunked = (f"POST /api/run HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-C3D-Token: {token}\r\n"
               f"Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n").encode()
    assert raw_exchange(port, chunked + b"0\r\n\r\n" + ping, want=2, timeout=3)[:1] == [501]
    r = api.post(f"/api/run?token={token}", {"lines": ["add cube q"]}, token=False)
    assert r.status == 401 and "q" not in api.objects()          # (a POST's token goes in the header only)


def test_slow_and_tokenless_connections_cannot_lock_the_studio_out(env, monkeypatch):
    """A request's line, headers and body must arrive in time, and at the cap the oldest connection that has not
    shown the token makes room: idle or trickling sockets without the token never keep the page (or a harness) out,
    and a connection that showed the token (the event stream) keeps its place."""
    monkeypatch.setattr(S, "HEAD_SECONDS", 0.6)
    st = S.Studio()
    assert st.doc.open_agents_scene()["ok"]
    srv = S.StudioServer(("127.0.0.1", 0), type("H", (S.Handler,), {"studio": st}), max_connections=3)
    st.port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    api = Api(st)
    try:
        idle = socket.create_connection(("127.0.0.1", st.port), timeout=5)
        idle.sendall(b"GET /api/ping HTTP/1.1\r\n")                  # ... and then nothing
        time.sleep(1.2)
        assert idle.recv(100) == b""                                 # dropped: its head never came
        idle.close()
        slow = socket.create_connection(("127.0.0.1", st.port), timeout=5)
        slow.sendall(f"POST /api/run HTTP/1.1\r\nHost: 127.0.0.1:{st.port}\r\nContent-Type: application/json\r\n"
                     f"Content-Length: 1000\r\n\r\n{{".encode())
        dropped = False
        for _ in range(10):                                          # a byte now and then: still dropped at the deadline
            time.sleep(0.2)
            try:
                slow.sendall(b" ")
            except OSError:
                dropped = True
                break
        if not dropped:
            try:
                dropped = slow.recv(100) == b""
            except OSError:
                dropped = True
        assert dropped, "a trickled body is dropped at the deadline"
        slow.close()
        stream = EventStream(st.port, st.token)                     # (it shows the token: it keeps its place)
        stream.next("hello")
        held = [socket.create_connection(("127.0.0.1", st.port), timeout=5) for _ in range(4)]
        t0 = time.monotonic()
        assert api.get("/api/ping", timeout=5).status == 200         # made room at once
        assert time.monotonic() - t0 < 0.5
        assert api.run("add cube")["ok"]
        assert stream.next("changed")[1]["by"] == "studio"           # the stream was never dropped
        for s_ in held:
            s_.close()
        stream.close()
    finally:
        st.stopping.set()
        srv.shutdown()
        srv.server_close()
        st.doc.shutdown()


def test_api_images_are_served_as_pictures_only(studios, env):
    """A scene's stored image type is never sent as it is: a scene someone sends cannot make the Studio serve a
    page (or extra headers) from its own origin."""
    sc = Scene()
    sc.images["page"] = (b"<html><script>alert(1)</script></html>", "text/html\r\nX-Evil: 1")
    sc.images["pic"] = (write_png(env.tmp / "p.png").read_bytes(), "text/html")
    sc.save(str(env.tmp / "sent.c3d"))
    api = studios()
    assert api.call("/api/open", {"path": str(env.tmp / "sent.c3d")})["ok"]
    r = api.get("/api/image/page")
    assert r.status == 200 and r.headers["content-type"] == "application/octet-stream" and "x-evil" not in r.headers
    assert "sandbox" in r.headers["content-security-policy"]
    r = api.get("/api/image/pic")
    assert r.headers["content-type"] == "image/png" and r.body.startswith(PNG_MAGIC)


def test_a_fixed_token_can_come_from_the_environment(env):
    s = StudioProcess.__new__(StudioProcess)
    err = env.tmp / "studio-err.txt"
    s.err, s.err_file = err, open(err, "wb")
    s.proc = subprocess.Popen([sys.executable, "-B", "-m", "chimera3d.studio", "--no-browser", "--port", "0",
                               "--parent-pipe"], cwd=str(env.tmp),
                              env=child_env(C3D_STUDIO_TOKEN="from-the-environment-0123456789"),
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=s.err_file)
    try:
        line = s.proc.stdout.readline().decode()
        assert json.loads(line.split(" ", 1)[1])["token"] == "from-the-environment-0123456789", line
    finally:
        s.proc.stdin.close()
        s.proc.wait(timeout=15)
        s.err_file.close()


def test_save_keeps_hidden_lights_and_cameras(studios, env):
    m = make_models(env.tmp / "models")
    api = studios()
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    assert api.run("light point lamp", "camera shot", "hide lamp", "hide shot")["ok"]
    res = api.call("/api/save")
    assert res["ok"], res["message"]
    kinds = sorted(o.kind for o in load_file(str(m.rock)).objects.values())
    assert "light" in kinds and "camera" in kinds, kinds
    assert {n: o["visible"] for n, o in api.objects().items() if n in ("lamp", "shot")} == {"lamp": False,
                                                                                            "shot": False}


def test_save_never_replaces_a_newer_file_without_asking(studios, env):
    m = make_models(env.tmp / "models")
    api = studios()
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    assert api.run("add cone")["ok"]
    os.utime(m.rock, (1000, 1000))                       # touched, same bytes: no conflict
    api.doc.check_outside()
    assert api.state()["doc"]["source_conflict"] is None
    agent = env.tmp / "agent.c3d"
    assert run_lines(["add torus", f"export {D.quote(m.rock)} --format glb"], str(agent))[0]
    newer = m.rock.read_bytes()
    api.doc.check_outside()
    assert api.state()["doc"]["source_conflict"] == "changed"
    res = api.call("/api/save")
    assert res["ok"] is False and res["conflict"] == "changed" and m.rock.read_bytes() == newer
    assert api.state()["doc"]["dirty"] is True
    res = api.call("/api/save", {"force": True})
    assert res["ok"] and isinstance(res["version"], int) and res["version"] == api.doc.version
    assert set(load_file(str(m.rock)).objects) >= {"cone"} and api.state()["doc"]["source_conflict"] is None


def test_chimera_results_keep_earlier_saves_and_recent_names_the_saved_file(studios, env):
    m = make_models(env.tmp / "models")
    ref = add_chimera_chat(env.chimera / "sessions", "a1b2c3d4e5f6", "0123456789abcdef", m.rock, "rocks")
    api = studios()
    assert api.call("/api/open", {"path": ref})["ok"]
    assert api.run("add cone")["ok"] and api.call("/api/save")["ok"]
    out = env.data / "out" / "rock.glb"
    recent = api.get("/api/files?where=recent").json()["files"]
    assert recent[0]["path"] == str(out) and not any("from-chimera" in f["path"] for f in recent)
    saved = out.read_bytes()
    res = api.call("/api/open", {"path": ref})                   # the same result again: Chimera's original
    assert res["ok"] and "already exists" in res["message"] and res["doc"]["source_conflict"] == "exists"
    res = api.call("/api/save")
    assert res["ok"] is False and res["conflict"] == "exists" and out.read_bytes() == saved
    assert api.call("/api/save", {"force": True})["ok"]


def test_save_writes_a_kept_skeleton_back_without_asking(studios, env):
    # Chimera3D keeps a rigged model's skeleton and animations (rig.py): Save writes them back, so writing over the
    # file loses nothing and nothing is asked, with or without changes
    model = rigged_model(env.tmp / "models" / "character.glb")
    api = studios()
    res = api.call("/api/open", {"path": str(model)})
    assert res["ok"] and res["rig"] == {"bones": 3, "animations": 2, "kept": {"bones": 3, "animations": 2}}, res
    assert "with its skeleton (3 bones) and 2 animations" in res["message"] and "asks" not in res["message"]
    res = api.call("/api/save")
    assert res["ok"] and "conflict" not in res, res
    assert gltf_skins(model) == 1
    assert api.run("fit body 2")["ok"]
    res = api.call("/api/save")
    assert res["ok"] and "conflict" not in res, res
    assert gltf_skins(model) == 1 and api.state()["doc"]["dirty"] is False
    lo, hi = load_file(str(model)).bounds()
    assert abs(float((hi - lo).max()) - 2.0) < 1e-5                    # (the size rides on the skeleton's root)


def test_a_rigged_models_bones_and_weights_are_edited_and_saved(studios, env):
    # the Rig section (chimera3d/rig_edit.py): the state lists the kept skeleton (Chimera's edit3d reads
    # scene.objects[].rig.bones to tell a Studio that keeps rigs), the geometry blob carries it, a bone and weights
    # edit run as commands, and Save writes the skeleton back with nothing to ask
    model = rigged_model(env.tmp / "models" / "character.glb")
    api = studios()
    assert api.call("/api/open", {"path": str(model)})["ok"]
    body = api.objects()["body"]
    assert body["rig"]["bones"] == ["hips", "spine", "head"] and body["rig"]["parents"] == [-1, -1, -1]
    assert [c["name"] for c in body["rig"]["clips"]] == ["clip0", "clip1"]
    assert body["rig"]["fitted"] == ["spine", "head"]               # (bound at the origin: identity bind matrices)
    header, arrays, _ = api.blob("body")
    assert header["buffers"]["joints"]["type"] == "u16" and arrays["joints"].shape == (3, 4)
    assert header["rig"]["nodes"] == ["hips", "spine", "head"] and len(header["rig"]["bind"]) == 3 * 16
    assert "bind_positions" not in arrays                         # (bound in its rest pose: its own vertices)
    before = body["fingerprint"]
    assert api.run("bone body spine move 0,0,0.1")["ok"]
    assert api.objects()["body"]["fingerprint"] != before         # (the bones moved, the vertices did not)
    assert api.run("bone body hips turn x 30")["ok"]
    body = api.objects()["body"]
    assert body["rig"]["fitted"] == ["hips", "spine", "head"]       # (three top joints: hips turned alone)
    header, arrays, _ = api.blob("body")
    assert "bind_positions" in arrays and np.allclose(arrays["bind_positions"], [[0, 0, 0], [1, 0, 0], [0, 0, 1]],
                                                          atol=1e-6)        # (the mesh as bound stays put)
    assert api.run("weights body paint spine --path \"0,0,0 1,0,0\" --radius 0.5 --strength 1")["ok"]
    res = api.call("/api/save")
    assert res["ok"] and "conflict" not in res, res
    assert gltf_skins(model) == 1 and api.state()["doc"]["dirty"] is False
    assert D._rig_at(str(model))[0]["bones"] == 3 and D._rig_at(str(model))[0]["animations"] == 2


def test_save_asks_before_writing_a_plain_mesh_over_a_rigged_file(studios, env):
    # a skeleton the document no longer has (unrig made it static) is lost for good when the file is written (the
    # Studio's Undo covers the scene, not the file), so Save asks first, and its Replace holds only for the file as
    # the question saw it
    model = rigged_model(env.tmp / "models" / "character.glb")
    api = studios()
    assert api.call("/api/open", {"path": str(model)})["ok"]
    assert api.run("unrig body")["ok"]
    before = model.read_bytes()
    asked = api.call("/api/save")
    assert asked["ok"] is False and asked["conflict"] == "rig", asked
    assert asked["rig"] == {"bones": 3, "animations": 2, "kept": None}
    assert asked["message"].startswith("character.glb has a skeleton (3 bones) and 2 animations, which this version "
                                       "does not have"), asked["message"]
    assert "plain mesh" in asked["message"] and asked["key"] == api.doc.key()
    assert asked["seen"] == D._seen_of(D._stamp(str(model))) and "again" not in asked
    assert model.read_bytes() == before and api.state()["doc"]["dirty"] is True
    res = api.call("/api/save", {"force": True})                         # (a force no question was behind)
    assert res["ok"] is False and res["conflict"] == "rig" and "again" not in res and model.read_bytes() == before
    res = api.call("/api/save", {"force": True, "seen": "1-2-3"})          # (not the file as it is now)
    assert res["ok"] is False and res["conflict"] == "rig" and res["again"] is True and model.read_bytes() == before
    res = api.call("/api/save", {"force": True, "seen": asked["seen"]})
    assert res["ok"], res["message"]
    assert gltf_skins(model) == 0 and D._rig_at(str(model))[0] is None
    assert api.run("add cone")["ok"]
    res = api.call("/api/save")                                          # a plain mesh now: nothing more to lose
    assert res["ok"] and "conflict" not in res, res["message"]
    assert api.state()["doc"]["dirty"] is False


def test_save_asks_when_the_file_has_animations_chimera3d_does_not_keep(studios, env, tmp_path):
    # a clip that moves morph targets is not kept (rig.py): writing the file loses it, so Save asks, and says the
    # skeleton and the other animations stay
    import rigkit
    model = rigkit.rigged_glb(env.tmp / "models" / "hero.glb", morph=True)
    api = studios()
    res = api.call("/api/open", {"path": str(model)})
    assert res["ok"] and res["rig"]["lost"] == 2 and res["rig"]["kept"] == {"bones": 3, "animations": 1}, res
    assert "Chimera3D keeps 1 of them whole" in res["message"] and "Save asks" in res["message"]
    asked = api.call("/api/save")
    assert asked["ok"] is False and asked["conflict"] == "rig", asked
    assert "it keeps the skeleton and 1 of the animations whole, and 2 lose what this version does not have" in \
        asked["message"]
    assert "plain mesh" not in asked["message"]
    res = api.call("/api/save", {"force": True, "seen": asked["seen"]})
    assert res["ok"] and gltf_skins(model) == 1


def test_save_asks_before_it_drops_shape_keys_or_what_rides_the_bones(studios, env):
    # Chimera3D keeps neither shape keys (morph targets) nor a mesh hung on a bone (it comes in still, at rest): a
    # write keeps the skeleton and every animation, but those are lost for good, so Save asks first and says what
    import rigkit
    keys = rigkit.shape_keys_glb(env.tmp / "models" / "keys.glb")
    api = studios()
    res = api.call("/api/open", {"path": str(keys)})
    assert res["ok"] and res["rig"] == {"bones": 3, "animations": 2, "morphs": 1,
                                        "kept": {"bones": 3, "animations": 2}}, res
    assert res["message"].endswith("It has a skeleton (3 bones) and 2 animations, and Chimera3D does not keep its "
                                   "shape keys (morph targets): Save asks before it writes over the file"), \
        res["message"]
    asked = api.call("/api/save")
    assert asked["ok"] is False and asked["conflict"] == "rig" and asked["rig"]["morphs"] == 1, asked
    assert asked["message"].startswith("keys.glb has a skeleton (3 bones) and 2 animations; written over, it keeps "
                                       "the skeleton and its animations, but its shape keys (morph targets) are lost "
                                       "(Save As another name keeps keys.glb as it is)"), asked["message"]
    assert "plain mesh" not in asked["message"] and gltf_skins(keys) == 1
    res = api.call("/api/save", {"force": True, "seen": asked["seen"]})
    assert res["ok"], res["message"]
    doc, _ = rigkit.read(keys)
    assert len(doc["skins"]) == 1 and not any(p.get("targets") for m in doc["meshes"] for p in m["primitives"])
    res = api.call("/api/save")                                  # (nothing more to lose there now)
    assert res["ok"] and "conflict" not in res, res
    prop = rigkit.prop_glb(env.tmp / "models" / "prop.glb")
    res = api.call("/api/open", {"path": str(prop)})
    assert res["ok"] and res["rig"]["props"] == 1 and res["rig"]["prop_names"] == ["sword"], res
    assert "Chimera3D does not keep sword on its bones (a still object here): Save asks" in res["message"]
    asked = api.call("/api/save")
    assert asked["ok"] is False and asked["conflict"] == "rig", asked
    assert "it keeps the skeleton and its animations, but sword no longer moves with its bones" in asked["message"]
    # an export over such a file from another document asks too (the bytes it writes hold neither)
    other = rigkit.prop_glb(env.tmp / "other" / "prop.glb")
    res = api.call("/api/run", {"lines": [f"export {D.quote(other)} --format glb"]})
    assert res["ok"] is False and res["conflict"] == "rig" and res["rig"]["props"] == 1, res
    assert "no longer moves with its bones" in res["message"] and res["message"].endswith(
        "Replace it with this export?"), res["message"]


def test_every_question_about_a_rigged_file_names_the_skeleton(studios, env):
    m = make_models(env.tmp / "models")
    api = studios()
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    assert api.run("add cone")["ok"]
    os.replace(rigged_model(env.tmp / "rigged.glb", animations=0), m.rock)     # an agent wrote a rigged model there
    api.doc.check_outside()
    res = api.call("/api/save")
    assert res["ok"] is False and res["conflict"] == "changed"
    assert res["rig"] == {"bones": 3, "animations": 0, "kept": None}, res
    assert "changed on disk" in res["message"] and "a skeleton (3 bones), which this version does not have" in \
        res["message"]
    assert "it is lost" in res["message"] and gltf_skins(m.rock) == 1
    line = f"export {D.quote(m.rock)} --format glb"                        # typed in the command box
    res = api.call("/api/run", {"lines": [line]})
    assert res["ok"] is False and res["conflict"] == "changed" and res["rig"]["bones"] == 3, res
    assert "skeleton" in res["message"] and res["message"].endswith("Replace it with this export?")
    res = api.call("/api/run", {"lines": [line], "force": True, "seen": res["seen"], "doc": api.doc.key()})
    assert res["ok"], res["message"]
    assert gltf_skins(m.rock) == 0
    # the open file itself, unchanged on disk: the export's question ('open') names what it would lose too, and a
    # skeleton the export writes back whole is nothing lost
    model = rigged_model(env.tmp / "models" / "character.glb")
    assert api.call("/api/open", {"path": str(model)})["ok"]
    res = api.call("/api/export", {"target": "blender", "path": str(model), "format": "glb"})
    assert res["ok"] is False and res["conflict"] == "open" and "rig" not in res, res
    assert "skeleton" not in res["message"] and gltf_skins(model) == 1
    assert api.run("unrig body")["ok"]
    res = api.call("/api/export", {"target": "blender", "path": str(model), "format": "glb"})
    assert res["ok"] is False and res["conflict"] == "open" and res["rig"]["kept"] is None, res
    assert "a skeleton (3 bones) and 2 animations, which this export does not have" in res["message"]
    assert gltf_skins(model) == 1


def test_save_as_onto_a_rigged_file_asks_even_after_a_save_panel_replace(studios, env):
    model = rigged_model(env.tmp / "models" / "character.glb")
    other = rigged_model(env.tmp / "models" / "other.gltf", animations=1)
    api = studios()
    assert api.call("/api/open", {"path": str(model)})["ok"]
    assert api.run("unrig body")["ok"]                                       # (a plain mesh now: it would lose it)
    before = model.read_bytes()
    res = api.call("/api/save-as", {"path": str(model), "replace": True})    # (the Mac save panel asked only that)
    assert res["ok"] is False and res["exists"] is True
    assert res["rig"] == {"bones": 3, "animations": 2, "kept": None}, res
    assert "already exists" in res["message"] and "skeleton" in res["message"] and model.read_bytes() == before
    res = api.call("/api/save-as", {"path": str(model), "replace": True, "seen": res["seen"]})
    assert res["ok"], res["message"]
    assert gltf_skins(model) == 0
    res = api.call("/api/save-as", {"path": str(other)})                     # asked without replace too
    assert res["ok"] is False and res["exists"] is True
    assert res["rig"] == {"bones": 3, "animations": 1, "kept": None}, res
    res = api.call("/api/save-as", {"path": str(other), "replace": True, "seen": "1-2-3"})
    assert res["ok"] is False and res["again"] is True and res["seen"] not in ("1-2-3", None)
    assert "changed on disk again" in res["message"]
    res = api.call("/api/save-as", {"path": str(other), "replace": True, "seen": res["seen"]})
    assert res["ok"], res["message"]
    assert D._rig_at(str(other))[0] is None and api.state()["doc"]["source"] == str(other)
    # a Replace holds only for the file its question saw: a newer one (with no skeleton) is asked about again
    third = rigged_model(env.tmp / "models" / "third.glb")
    asked = api.call("/api/save-as", {"path": str(third), "replace": True})
    m = make_models(env.tmp / "plain")
    os.replace(m.rock, third)                                                 # (an agent's plain model lands)
    newer = third.read_bytes()
    res = api.call("/api/save-as", {"path": str(third), "replace": True, "seen": asked["seen"]})
    assert res["ok"] is False and res["exists"] is True and res["again"] is True and "rig" not in res, res
    assert third.read_bytes() == newer
    # a plain file there: asked once, with a seen its Replace holds for
    res = api.call("/api/save-as", {"path": str(third)})
    assert res["ok"] is False and res["exists"] is True and res["seen"] == D._seen_of(D._stamp(str(third)))
    assert api.call("/api/save-as", {"path": str(third), "replace": True, "seen": res["seen"]})["ok"]


def test_save_as_over_a_file_of_the_same_skeleton_asks_only_that_it_exists(studios, env):
    # a document that keeps its skeleton, saved over another file of that skeleton with fewer animations: it loses
    # nothing there, so only the plain 'already exists' question (a save panel's Replace is enough)
    model = rigged_model(env.tmp / "models" / "character.glb")
    fewer = rigged_model(env.tmp / "models" / "fewer.gltf", animations=1)
    api = studios()
    assert api.call("/api/open", {"path": str(model)})["ok"]
    res = api.call("/api/save-as", {"path": str(fewer)})
    assert res["ok"] is False and res["exists"] is True and "rig" not in res, res
    res = api.call("/api/save-as", {"path": str(fewer), "replace": True})
    assert res["ok"], res["message"]
    assert D._rig_at(str(fewer))[0]["animations"] == 2


def test_a_rigged_chimera_result_saves_its_skeleton_into_out(studios, env):
    model = rigged_model(env.tmp / "character.glb")
    ref = add_chimera_chat(env.chimera / "sessions", "a1b2c3d4e5f6", "0123456789abcdef", model, "rigs")
    api = studios()
    res = api.call("/api/open", {"path": ref})
    assert res["ok"] and res["message"].endswith("It has a skeleton (3 bones) and 2 animations: Save keeps them"), \
        res["message"]
    assert res["rig"] == {"bones": 3, "animations": 2, "kept": {"bones": 3, "animations": 2}}
    res = api.call("/api/save")                       # (no file of that name in out: nothing there to lose)
    assert res["ok"], res["message"]
    assert gltf_skins(env.data / "out" / "character.glb") == 1
    assert gltf_skins(env.chimera / "sessions" / "files" / "a1b2c3d4e5f6" / "0123456789abcdef") == 1
    assert api.run("unrig body")["ok"]               # (a plain mesh now: the file in out would lose it)
    res = api.call("/api/save")
    assert res["ok"] is False and res["conflict"] == "rig" and res["rig"]["kept"] is None, res


def test_a_question_is_tied_to_the_file_it_describes(studios, env, monkeypatch):
    # Save looks at the file once: a rigged model landing while it looks is not covered by a question that did not
    # name it (the question's seen is the file it describes, so its Replace is asked about again)
    m = make_models(env.tmp / "models")
    api = studios()
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    assert run_lines(["add torus", f"export {D.quote(m.rock)} --format glb"], str(env.tmp / "agent.c3d"))[0]
    rigged = rigged_model(env.tmp / "rigged.glb")
    real = D._gltf_json

    def landing(fh):
        if rigged.exists():
            os.replace(rigged, m.rock)          # (another agent's write lands while Save reads the file)
        return real(fh)

    monkeypatch.setattr(D, "_gltf_json", landing)
    res = api.call("/api/save")
    monkeypatch.setattr(D, "_gltf_json", real)
    assert res["ok"] is False and res["conflict"] == "changed" and "rig" not in res, res
    res = api.call("/api/save", {"force": True, "seen": res["seen"]})
    assert res["ok"] is False and res["again"] is True and res["rig"]["bones"] == 3, res
    assert gltf_skins(m.rock) == 1


def test_save_never_writes_over_a_file_that_comes_while_it_is_written(studios, env, monkeypatch):
    import chimera3d.cli as cli
    m = make_models(env.tmp / "models")
    api = studios()
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    assert api.run("add cone")["ok"]
    real = cli.run_lines
    landed = []

    def landing(lines, *a, **k):
        if lines and str(lines[-1]).startswith("export ") and not landed:
            target = Path(shlex.split(str(lines[-1]))[1])
            os.replace(rigged_model(env.tmp / "landing.glb"), target)   # (an agent writes it after Save decided)
            landed.append(target)
        return real(lines, *a, **k)

    monkeypatch.setattr(cli, "run_lines", landing)
    res = api.call("/api/save")
    assert res["ok"] is False and res["conflict"] == "changed" and res["rig"]["bones"] == 3, res
    assert "while it was being saved" in res["message"] and gltf_skins(m.rock) == 1
    assert api.state()["doc"]["dirty"] is True
    landed.clear()
    res = api.call("/api/save-as", {"path": str(env.tmp / "models" / "new.glb")})   # (nothing there when asked)
    assert res["ok"] is False and res["exists"] is True and res["rig"]["bones"] == 3 and "again" not in res, res
    assert gltf_skins(env.tmp / "models" / "new.glb") == 1
    monkeypatch.setattr(cli, "run_lines", real)
    res = api.call("/api/save", {"force": True, "seen": api.call("/api/save")["seen"]})
    assert res["ok"], res["message"]
    assert gltf_skins(m.rock) == 0


def test_an_export_never_writes_over_another_rigged_file_unasked(studios, env):
    # in any document: an export's default name, or a path typed, that holds a rigged glTF the export would lose some
    # of is asked about first; one it writes back whole is not
    out = env.data / "out"
    body = rigged_model(out / "body.glb")
    api = studios()                                               # (the agents' scene)
    assert api.run(f"import {D.quote(body)}")["ok"]
    res = api.call("/api/export", {"target": "blender", "format": "glb", "doc": api.doc.key()})
    assert res["ok"], res                                         # (its own skeleton, written back whole)
    assert gltf_skins(body) == 1
    other = rigged_model(env.tmp / "other.glb", bones=("pelvis", "chest", "skull"))
    res = api.call("/api/run", {"lines": [f"export {D.quote(other)} --obj body --format glb"]})
    assert res["ok"] is False and res["conflict"] == "rig" and res["rig"]["kept"]["other"] is True, res
    assert "of its own; written over, it gets this export's skeleton instead" in res["message"]
    assert gltf_skins(other) == 1
    assert api.run("unrig body")["ok"]                            # (a plain mesh now: body.glb would lose it)
    res = api.call("/api/export", {"target": "blender", "format": "glb", "doc": api.doc.key()})
    assert res["ok"] is False and res["conflict"] == "rig" and res["path"].endswith("body.glb"), res
    assert res["rig"] == {"bones": 3, "animations": 2, "kept": None}
    assert res["message"].endswith("Replace it with this export?") and "plain mesh" in res["message"]
    assert gltf_skins(body) == 1
    res = api.call("/api/export", {"target": "blender", "format": "glb", "doc": api.doc.key(), "force": True,
                                   "seen": res["seen"]})
    assert res["ok"], res["message"]
    assert gltf_skins(body) == 0
    walk = rigged_model(env.tmp / "walk.glb")
    line = f"export {D.quote(walk)} --obj body --format glb"          # (a path typed in the command box)
    res = api.call("/api/run", {"lines": [line]})
    assert res["ok"] is False and res["conflict"] == "rig" and "again" not in res, res
    res = api.call("/api/run", {"lines": [line], "force": True})        # (a force no question was behind)
    assert res["ok"] is False and res["conflict"] == "rig" and "again" not in res and gltf_skins(walk) == 1
    res = api.call("/api/run", {"lines": [line], "force": True, "seen": "1-2-3"})      # (a lone seen of another state)
    assert res["ok"] is False and res["conflict"] == "rig" and "again" not in res
    res = api.call("/api/run", {"lines": [line], "force": True, "answers": {res["path"]: "1-2-3"}})
    assert res["ok"] is False and res["again"] is True and "changed on disk again" in res["message"]
    res = api.call("/api/run", {"lines": [line], "force": True, "seen": res["seen"]})
    assert res["ok"], res["message"]
    assert gltf_skins(walk) == 0


def test_one_command_over_several_protected_files_asks_about_each_once(studios, env):
    # each Replace answers its own question and keeps the ones before (the server gives them back, a file the command
    # already wrote over as it left it), so the command finishes; nothing is said to have 'changed again'
    model = rigged_model(env.tmp / "models" / "character.glb")
    walk = rigged_model(env.tmp / "models" / "walk.glb", bones=("pelvis", "chest", "skull"))   # (another skeleton)
    assert " " not in str(env.tmp)
    api = studios()
    assert api.call("/api/open", {"path": str(model)})["ok"]
    key = api.doc.key()
    line = f'ask "export {model} --format glb, export {walk} --format glb"'
    res = api.call("/api/run", {"lines": [line]})
    assert res["ok"] is False and res["conflict"] == "open" and res["path"] == str(model) and "again" not in res
    answers = {**res.get("answers", {}), res["path"]: res["seen"]}
    res = api.call("/api/run", {"lines": [line], "force": True, "seen": res["seen"], "answers": answers, "doc": key})
    assert res["ok"] is False and res["conflict"] == "rig" and res["path"] == str(walk) and "again" not in res, res
    assert gltf_skins(model) == 1 and D._rig_at(str(walk))[0]["names"][0] == {"pelvis", "chest", "skull"}
    answers = {**res["answers"], res["path"]: res["seen"]}             # (character.glb: as that run left it)
    res = api.call("/api/run", {"lines": [line], "force": True, "seen": res["seen"], "answers": answers, "doc": key})
    assert res["ok"], res["message"]
    assert D._rig_at(str(walk))[0]["names"][0] == {"hips", "spine", "head"}          # (this export's skeleton)


def test_answers_follow_a_file_under_another_spelling_of_its_path(studios, env):
    # (the open model reached through a linked folder: the command writes it by the link, the answer names it by its
    # own path; both are the same file, so the run's own write is no 'changed again')
    model = rigged_model(env.tmp / "real" / "character.glb")
    walk = rigged_model(env.tmp / "real" / "walk.glb", bones=("pelvis", "chest", "skull"))    # (another skeleton)
    if not symlink(env.tmp / "real", env.tmp / "linked"):
        pytest.skip("no symbolic links here")
    api = studios()
    assert api.call("/api/open", {"path": str(model)})["ok"]
    key = api.doc.key()
    line = f'ask "export {env.tmp / "linked" / "character.glb"} --format glb, export {walk} --format glb"'
    res = api.call("/api/run", {"lines": [line]})
    assert res["conflict"] == "open" and "rig" not in res, res          # (its skeleton, written back whole)
    answers = {**res.get("answers", {}), res["path"]: res["seen"]}
    res = api.call("/api/run", {"lines": [line], "force": True, "answers": answers, "doc": key})
    assert res["conflict"] == "rig" and "again" not in res, res
    answers = {**res["answers"], res["path"]: res["seen"]}
    res = api.call("/api/run", {"lines": [line], "force": True, "answers": answers, "doc": key})
    assert res["ok"], res["message"]


def test_save_as_a_scene_looks_again_right_before_it_replaces(studios, env, monkeypatch):
    target = env.tmp / "keep.c3d"
    assert run_lines(["add torus"], str(target))[0]
    api = studios()
    assert api.run("add cube")["ok"]
    asked = api.call("/api/save-as", {"path": str(target)})
    real = D.keep_mode
    landed = []

    def landing(fd, p):
        if not landed and os.path.basename(p) == "keep.c3d":
            landed.append(run_lines(["add cone"], str(target)))   # (an agent saves there while the copy is written)
        return real(fd, p)

    monkeypatch.setattr(D, "keep_mode", landing)
    res = api.call("/api/save-as", {"path": str(target), "replace": True, "seen": asked["seen"]})
    assert landed and res["ok"] is False and res["exists"] is True and res["again"] is True, res
    assert "cone" in Scene.load(str(target)).objects and not list(env.tmp.glob("*.studio-tmp"))


def test_a_check_reads_the_file_again_when_it_changed_while_it_was_read(studios, env, monkeypatch):
    src = rigged_model(env.tmp / "src" / "body.glb")
    api = studios()                                               # (the agents' scene)
    assert api.run(f"import {D.quote(src)}")["ok"]
    body = {"target": "blender", "format": "glb", "doc": api.doc.key()}
    assert api.call("/api/export", body)["ok"]                    # out/body.glb: written with its skeleton
    out = env.data / "out" / "body.glb"
    real = D._gltf_json
    late = rigged_model(env.tmp / "late.glb", bones=("pelvis", "chest", "skull"))   # (another skeleton: it loses it)

    def landing(fh):
        if late.exists():
            os.replace(late, out)               # (an agent's rigged file lands while the check reads the old one)
        return real(fh)

    monkeypatch.setattr(D, "_gltf_json", landing)
    res = api.call("/api/export", body)
    assert res["ok"] is False and res["conflict"] == "rig" and res["rig"]["bones"] == 3, res
    assert gltf_skins(out) == 1


def test_the_last_look_comes_right_before_the_file_is_replaced(studios, env, monkeypatch):
    import chimera3d.io as c3dio
    m = make_models(env.tmp / "models")
    api = studios()
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    assert api.run("add cone")["ok"]
    real = c3dio.keep_mode
    late = rigged_model(env.tmp / "late.glb")

    def landing(fd, p):
        if late.exists() and os.path.basename(p) == "rock.glb":
            os.replace(late, p)                 # (an agent's file lands while Save writes its temporary file)
        return real(fd, p)

    monkeypatch.setattr(c3dio, "keep_mode", landing)
    res = api.call("/api/save")
    assert res["ok"] is False and res["conflict"] == "changed" and res["rig"]["bones"] == 3, res
    assert gltf_skins(m.rock) == 1 and not list(m.folder.glob(".c3d_*.tmp"))
    late = rigged_model(env.tmp / "late.glb")
    res = api.call("/api/run", {"lines": [f"export {D.quote(m.rock)} --format glb"], "force": True,
                                "seen": res["seen"], "doc": api.doc.key()})          # (a Replace, then the same)
    assert res["ok"] is False and res["again"] is True and gltf_skins(m.rock) == 1, res


def test_save_as_a_scene_never_writes_over_one_that_comes_meanwhile(studios, env, monkeypatch):
    target = env.tmp / "keep.c3d"
    assert run_lines(["add torus"], str(target))[0]
    api = studios()
    assert api.run("add cube")["ok"]
    asked = api.call("/api/save-as", {"path": str(target)})
    assert asked["ok"] is False and asked["exists"] is True and asked["seen"]
    real = D.Scene.load
    landed = []

    def landing(path, *a, **k):
        if not landed and str(path) == api.doc.scene_path:
            landed.append(run_lines(["add cone"], str(target)))   # (an agent saves into keep.c3d meanwhile)
        return real(path, *a, **k)

    monkeypatch.setattr(D.Scene, "load", staticmethod(landing))
    res = api.call("/api/save-as", {"path": str(target), "replace": True, "seen": asked["seen"]})
    assert res["ok"] is False and res["exists"] is True and res["again"] is True, res
    assert "while it was being saved" in res["message"] and "cone" in real(str(target)).objects


def test_ask_naming_its_files_asks_the_write_check_first(tmp_path):
    # (ask --out renames the shrink recipe's file after the request's: a write over that name, as any export's)
    from chimera3d.ops import ask as A
    out = tmp_path / "out"
    out.mkdir()
    made, car = out / "body__mesh.glb", out / "car__mesh.glb"
    made.write_bytes(b"new")
    car.write_bytes(b"rigged")
    a = A._Runner.__new__(A._Runner)
    a.out, a.base = str(out), "car"
    asked = []

    def check(p):
        asked.append(p)
        raise D.C3DError("not written over")

    token = D.c3dio.WRITE_CHECK.set(check)
    try:
        with pytest.raises(D.C3DError):
            a._named(SimpleNamespace(text="recipe shrink body"), [str(made)])
    finally:
        D.c3dio.WRITE_CHECK.reset(token)
    assert asked == [str(car)] and car.read_bytes() == b"rigged" and made.exists()
    assert a._named(SimpleNamespace(text="recipe shrink body"), [str(made)]) == [str(car)]   # (no check: plain c3d)


def test_the_skeleton_is_read_from_the_file_itself(env, tmp_path):
    glb = rigged_model(tmp_path / "a.glb")
    rig, st = D._rig_at(str(glb))
    assert rig == {"bones": 3, "animations": 2, "names": ({"hips", "spine", "head"}, {"clip0", "clip1"})}
    assert st == D._stamp(str(glb))
    assert D._rig_at(str(rigged_model(tmp_path / "b.gltf", animations=0)))[0] == \
        {"bones": 3, "animations": 0, "names": ({"hips", "spine", "head"}, frozenset())}
    escaped = rigged_model(tmp_path / "c.gltf", skins_key='"sk\\u0069ns"')     # (JSON may escape any letter)
    assert b'"skins"' not in escaped.read_bytes() and D._rig_at(str(escaped))[0]["bones"] == 3
    m = make_models(tmp_path / "models")
    assert D._rig_at(str(m.rock)) == (None, D._stamp(str(m.rock)))             # a plain mesh
    assert D._rig_at(str(m.dots))[0] is None                                   # another format
    data = glb.read_bytes()
    cut = tmp_path / "cut.glb"
    cut.write_bytes(data[:data.index(b'"skins"') + 12])                        # damaged
    assert D._rig_at(str(cut))[0] is None
    assert D._rig_at(str(tmp_path / "none.glb")) == (None, None)
    (tmp_path / "folder.glb").mkdir()
    assert D._rig_at(str(tmp_path / "folder.glb"))[0] is None
    if symlink(glb, tmp_path / "link.glb"):
        assert D._rig_at(str(tmp_path / "link.glb"))[0] is None              # never read through a link


def test_a_skin_with_a_joint_out_of_range_reads_as_damaged(studios, env, monkeypatch):
    # A4: a joint index under 0 past the node count (-100) made rig_summary's bone names raise IndexError, so the
    # Studio failed to open the file (HTTP 500) while the CLI imported it ('a damaged skin was ignored'); -1 quietly
    # named the last node. Its bones are unnamed now, so Save asks before it writes over the file, as at 795de6a
    from chimera3d.io import gltf as G
    good = rigged_model(env.tmp / "models" / "good.glb")
    for bad in (-100, -1):
        model = env.tmp / "models" / f"neg{-bad}.glb"
        doc, binc = G.load_doc(good.read_bytes(), str(good))
        doc["skins"][0]["joints"].append(bad)
        model.write_bytes(G.glb_bytes(doc, binc))
        rig, _ = D._rig_at(str(model))
        assert rig["bones"] == 4 and rig["names"][0] is None, rig
        api = studios()
        res = api.call("/api/open", {"path": str(model)})
        assert res["ok"] and res["rig"]["kept"] is None and "Save asks" in res["message"], res
    # skins it cannot count at all (an error no check foresaw): read as a skeleton it would lose, never as none
    monkeypatch.setattr(D, "rig_summary", lambda *a, **k: [][1])
    assert D._rig_at(str(good))[0] == D.UNREADABLE_RIG and not D._covers({"bones": 9, "animations": 9},
                                                                       D.UNREADABLE_RIG)
    assert D._skeleton_in(good.read_bytes()) is None


def test_save_as_over_a_rigged_file_from_a_hand_edited_scene_asks(studios, env):
    # A6: a scene whose kept rig was edited by hand (an accessor type that is a list) made Save As over a rigged file
    # fail with an internal error (HTTP 500): the rig reads as damaged, so the write holds no skeleton and it asks
    import json
    from chimera3d import run
    model = rigged_model(env.tmp / "models" / "character.glb")
    scene = env.tmp / "hand.c3d"
    ok, _ = run(f"new; import {model} character", scene=str(scene))
    sc = Scene.load(str(scene))
    key = next(iter(sc.rigs))
    doc = json.loads(sc.rigs[key][0])
    doc["accessors"][0]["type"] = []
    sc.rigs[key] = (json.dumps(doc).encode(), sc.rigs[key][1])
    sc.save(str(scene))
    api = studios()
    assert ok and api.call("/api/open", {"path": str(scene)})["ok"]
    res = api.call("/api/save-as", {"path": str(model), "replace": True})
    assert res["ok"] is False and res["rig"] == {"bones": 3, "animations": 2, "kept": None}, res


def test_a_missing_data_folder_changes_nothing(studios, env, monkeypatch):
    api = studios()
    assert api.run("add cube")["ok"]
    before = api.state()["doc"]
    other = env.tmp / "other.c3d"
    Scene().save(str(other))
    (env.tmp / "a-file").write_text("x")
    monkeypatch.setenv("CHIMERA3D_DATA", str(env.tmp / "a-file" / "data"))     # (cannot be made)
    res = api.call("/api/open", {"path": str(other)})
    assert res["ok"] is False and res["doc"]["scene"] == before["scene"] and res["doc"]["can_undo"]
    res = api.run("add sphere")
    assert res["ok"] is False and "data folder" in res["message"]
    assert "sphere" not in Scene.load(str(env.scene)).objects
    monkeypatch.setenv("CHIMERA3D_DATA", str(env.data))
    assert api.call("/api/undo")["ok"] and api.objects() == {}


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs a folder this user cannot write")
def test_a_failed_undo_keeps_the_steps(api, env):
    assert api.run("add cube")["ok"] and api.run("add sphere")["ok"]
    os.chmod(env.tmp, 0o555)
    try:
        r = api.post("/api/undo")
        assert r.status == 200 and r.json()["ok"] is False and "cannot undo" in r.json()["message"]
        assert r.json()["doc"]["can_redo"] is False
        assert not [p for p in os.listdir(env.tmp) if ".studio-tmp" in p]
    finally:
        os.chmod(env.tmp, 0o755)
    assert api.call("/api/undo")["ok"] and set(api.objects()) == {"cube"}
    assert api.call("/api/redo")["ok"] and set(api.objects()) == {"cube", "sphere"}


def test_save_writes_the_named_file_or_says_so(studios, env):
    m = make_models(env.tmp / "models")
    odd = m.folder / "Thing__Mesh.glb"                   # (not a Mixxer name: export keeps __mesh exact)
    shutil.copyfile(m.rock, odd)
    api = studios()
    assert api.call("/api/open", {"path": str(odd)})["ok"]
    assert api.run("add cone")["ok"]
    res = api.call("/api/save")
    assert res["ok"], res["message"]
    assert not (m.folder / "Thing__Mesh__mesh.glb").exists() and api.state()["doc"]["dirty"] is False


def test_a_damaged_recent_list_is_read_as_far_as_it_goes(studios, env):
    rp = env.data / "scenes" / "studio" / "recent.txt"
    rp.parent.mkdir(parents=True, exist_ok=True)
    keep = env.tmp / "keep.c3d"
    Scene().save(str(keep))
    rp.write_bytes(str(keep).encode() + b"\n\xff\xfe broken \xc3\n")
    api = studios()
    assert api.get("/api/state").status == 200
    assert str(keep) in [f["path"] for f in api.get("/api/files?where=recent").json()["files"]]
    assert api.call("/api/open", {"path": str(keep)})["ok"]
    rp.read_text(encoding="utf-8")                       # (written again, clean)


def test_save_as_asks_before_replacing_a_file(api, env):
    assert api.run("add cube")["ok"]
    taken = env.home / "projects" / "taken.c3d"
    taken.parent.mkdir()
    Scene().save(str(taken))
    old = taken.read_bytes()
    res = api.call("/api/save-as", {"path": "~/projects/taken.c3d"})
    assert res["ok"] is False and res["exists"] is True and res["path"] == str(taken) and taken.read_bytes() == old
    res = api.call("/api/save-as", {"path": "~/projects/taken.c3d", "replace": True})
    assert res["ok"] and res["doc"]["scene"] == str(taken) and "cube" in Scene.load(str(taken)).objects
    (env.home / "projects" / "folder.c3d").mkdir()
    res = api.call("/api/save-as", {"path": str(env.home / "projects" / "folder.c3d"), "replace": True})
    assert res["ok"] is False and "folder" in res["message"]
    assert not [p for p in os.listdir(env.home / "projects") if ".studio-tmp" in p]
    listed = api.get("/api/files?path=" + quote("~/projects")).json()
    assert listed["ok"] and listed["folder"] == str(env.home / "projects")
    assert str(taken) in [f["path"] for f in listed["files"]]


def test_each_open_of_a_model_has_its_own_working_scene(studios, env):
    m = make_models(env.tmp / "models")
    one, two = studios(), studios()
    assert one.call("/api/open", {"path": str(m.rock)})["ok"] and one.run("add cone")["ok"]
    assert two.call("/api/open", {"path": str(m.rock)})["ok"]
    a, b = one.state()["doc"]["scene"], two.state()["doc"]["scene"]
    assert a != b and "cone" in Scene.load(a).objects                # (the second never replaced the first's)
    assert one.call("/api/open", {"path": str(m.dots)})["ok"]
    assert not os.path.exists(a)                                       # (the last model's working scene went)
    c = one.state()["doc"]["scene"]
    one.doc.shutdown()
    assert not os.path.exists(c) and os.path.exists(b)


def test_history_says_which_lines_ran_and_which_steps_are_undone(api):
    res = api.run("add cube", "frobnicate", "add sphere")
    assert res["ok"] is False and res["changed"] is True
    e = api.state()["history"][-1]
    assert e["kind"] == "edit" and e["line_ok"] == [True, False, None] and e["changed"] and not e["undone"]
    assert api.call("/api/undo")["ok"]
    assert [h for h in api.state()["history"] if h["id"] == e["id"]][0]["undone"] is True
    assert api.call("/api/redo")["ok"]
    assert [h for h in api.state()["history"] if h["id"] == e["id"]][0]["undone"] is False


def test_undo_can_be_tied_to_a_version_and_to_agents_changes(api, env):
    v = api.run("add cube")["version"]
    run_lines(["add cone"], str(env.scene))                 # an agent, not yet seen by the watcher
    res = api.call("/api/undo", {"version": v})
    assert res["ok"] is False and res["stale"] is True and set(api.objects()) == {"cube", "cone"}
    run_lines(["add torus"], str(env.scene))
    api.doc.check_outside()
    v = api.doc.version
    res = api.call("/api/undo", {"version": v, "steps": 3, "outside": True})     # (the cube is the Studio's)
    assert res["ok"] is False and set(api.objects()) == {"cube", "cone", "torus"}
    res = api.call("/api/undo", {"version": v, "steps": 2, "outside": True})
    assert res["ok"] and res["steps"] == 2 and set(api.objects()) == {"cube"}


def test_opening_the_open_scene_again_keeps_its_history(api, env):
    assert api.run("add cube")["ok"]
    res = api.call("/api/open-agents")
    assert res["ok"] and res["already"] is True and res["doc"]["can_undo"] is True
    res = api.call("/api/open", {"path": str(env.scene)})
    assert res["already"] is True and res["doc"]["agents_scene"] is True


def test_an_unreadable_scene_file_is_reported_once(api, env):
    stream = EventStream(api.port, api.studio.token)
    try:
        stream.next("hello")
        good = env.scene.read_bytes()
        env.scene.write_bytes(b"not a scene")
        api.doc.check_outside()
        api.doc.check_outside()
        kind, data = stream.next("problem")
        assert "cannot be read" in data["problem"] and api.state()["doc"]["problem"]
        env.scene.write_bytes(good)
        os.utime(env.scene, None)
        api.doc.check_outside()
        assert stream.next("changed")[1]["by"] == "outside" and api.state()["doc"]["problem"] is None
    finally:
        stream.close()


def test_export_for_a_target_with_an_object_of_that_name(api, env):
    assert api.run("add cube", "add sphere", "rename cube web")["ok"]
    res = api.call("/api/export", {"target": "web"})
    assert res["ok"], res["message"]
    assert "2 objects" in res["message"] and res["files"][0].endswith("__web.glb")


def test_prefs_are_kept_on_the_server(api, env):
    assert api.get("/api/prefs").json() == {"ok": True, "prefs": {}}
    assert api.call("/api/prefs", {"prefs": {"sizes": {"left": 240}, "view": {"grid": False}}})["ok"]
    assert api.get("/api/prefs").json()["prefs"] == {"sizes": {"left": 240}, "view": {"grid": False}}
    assert api.post("/api/prefs", {"prefs": [1, 2]}).status == 400
    res = api.call("/api/prefs", {"prefs": {"big": "x" * 70000}})
    assert res["ok"] is False and api.get("/api/prefs").json()["prefs"]["sizes"] == {"left": 240}


def test_state_tells_the_page_about_photo_colours_and_own_colour_looks(studios, env):
    rng = np.random.default_rng(3)
    sc = Scene()
    xyz = rng.random((500, 3)).astype(np.float32)
    sc.add(Obj(name="scan", kind="points", data=Points(positions=xyz, colors=np.c_[rng.random((500, 3)),
                                                                                    np.ones(500)])))
    sc.add(Obj(name="flat", kind="points", data=Points(positions=xyz, colors=np.tile([0.8, 0.1, 0.1, 1.0],
                                                                                      (500, 1)))))
    sc.add(Obj(name="bare", kind="points", data=Points(positions=xyz)))
    sc.save(str(env.tmp / "clouds.c3d"))
    api = studios()
    assert api.call("/api/open", {"path": str(env.tmp / "clouds.c3d")})["ok"]
    st = api.state()
    assert st["choices"]["material_presets_own_color"] == ["chrome", "gold"]
    objs = {o["name"]: o for o in st["scene"]["objects"]}
    assert [objs[n]["has_colors"] for n in ("scan", "flat", "bare")] == [True, False, False]


def test_a_look_with_its_own_colour_takes_a_texture_off(api, env):
    """R5: gold and chrome replace an image texture (the page's Look menu asks first); other looks keep it."""
    from PIL import Image
    Image.new("RGB", (8, 8), (150, 90, 40)).save(env.tmp / "wood.png")
    assert api.run("add cube crate", f'texture crate "{env.tmp / "wood.png"}"', "material crate glossy")["ok"]
    mats = {m["name"]: m for m in api.state()["scene"]["materials"]}
    assert mats["crate_mat"]["texture"] == "wood" and mats["crate_mat"]["preset"] == "glossy"
    res = api.run("material crate gold")
    assert res["ok"] and "texture removed" in json.dumps(res), res
    mats = {m["name"]: m for m in api.state()["scene"]["materials"]}
    assert mats["crate_mat"]["texture"] is None and mats["crate_mat"]["preset"] == "gold"


def test_the_out_folder_is_there_for_save_as(api, env):
    out = {p["key"]: p["path"] for p in api.state()["places"]}["out"]
    assert os.path.isdir(out)
    assert api.call("/api/save-as", {"path": os.path.join(out, "scene-copy.c3d")})["ok"]


def test_text_all_is_not_every_object(api):
    assert api.run("add cube", "text ALL")["ok"]
    names = set(api.objects())
    assert "all" not in names and "all2" in names
    assert api.run("delete all2")["ok"] and set(api.objects()) == {"cube"}
    assert api.run("rename cube and")["ok"] is False


def test_scale_along_its_own_axes_keeps_a_turned_object_in_place(api):
    assert api.run("add cone", "rotate cone 30,20,40", "move cone 1,2,0.5")["ok"]
    b0 = api.objects()["cone"]["bounds"]
    res = api.run("scale cone 1.001,1,1 --local")
    assert res["ok"], res["message"]
    o = api.objects()["cone"]
    assert o["scale"] == [1.001, 1.0, 1.0] and o["rotation"] == [30.0, 20.0, 40.0]
    c0 = (np.array(b0[0]) + np.array(b0[1])) / 2
    c1 = (np.array(o["bounds"][0]) + np.array(o["bounds"][1])) / 2
    assert np.abs(c1 - c0).max() < 1e-3


# ====================================================================== review fixes, round 2 (2026-12-08)

def test_state_has_the_whole_session_to_copy(api):
    for i in range(85):
        assert api.run(f"add cube c{i:02d}")["ok"]
    assert api.run("frobnicate")["ok"] is False
    st = api.state()
    assert len(st["history"]) == 80 and st["history_older"] >= 6
    assert st["copy"]["lines"][0] == "add cube c00" and len(st["copy"]["lines"]) == 85 and st["copy"]["cut"] is False
    assert api.call("/api/undo")["ok"]
    assert api.state()["copy"]["lines"][-1] == "add cube c83"


def test_agent_toast_undo_takes_back_exactly_its_own_steps(api, env):
    stream = EventStream(api.port, api.studio.token)
    try:
        stream.next("hello")
        run_lines(["add cube old"], str(env.scene))
        api.doc.check_outside()
        old_id = stream.next("changed")[1]["id"]
        run_lines(["add cube a_new"], str(env.scene))
        api.doc.check_outside()
        a_id = stream.next("changed")[1]["id"]
        assert api.call("/api/undo")["ok"]                          # the person's own Undo takes a_new back
        assert stream.next("changed")[1]["by"] == "undo"
        run_lines(["add cube b_new"], str(env.scene))
        api.doc.check_outside()
        b_id = stream.next("changed")[1]["id"]
        v = api.doc.version
        res = api.call("/api/undo", {"version": v, "outside": True, "ids": [a_id, b_id]})   # (a stale count)
        assert res["ok"] is False and res["stale"] is True and "old" in api.objects()
        res = api.call("/api/undo", {"version": v, "outside": True, "ids": [b_id]})
        assert res["ok"] and set(api.objects()) == {"old"} and old_id < b_id
    finally:
        stream.close()


def test_a_removed_scene_opened_again_keeps_its_undo(api, env):
    assert api.run("add cube", "add sphere ball", "move ball 2,0,0")["ok"]
    os.remove(env.scene)
    api.doc.check_outside()
    assert api.state()["doc"]["problem"]
    res = api.call("/api/open-agents")
    assert res["ok"] and res["already"] is True and res["doc"]["can_undo"] is True and api.objects() == {}
    assert api.call("/api/undo")["ok"]
    assert set(api.objects()) == {"cube", "ball"} and api.objects()["ball"]["location"][0] == 2.0


def test_a_format_that_drops_cameras_and_lights_leaves_the_document_unsaved(studios, env):
    folder = env.tmp / "m"
    folder.mkdir()
    src = env.tmp / "m.c3d"
    assert run_lines(["add cube box", f"export {D.quote(folder / 'box.obj')} --format obj"], str(src))[0]
    api = studios()
    assert api.call("/api/open", {"path": str(folder / "box.obj")})["ok"]
    assert api.run("light point key", "camera shot", "hide key")["ok"]
    res = api.call("/api/save")
    assert res["ok"] and sorted(res["left_out"]) == ["key", "shot"]
    assert "in the file too" not in res["message"] and "Save As .glb" in res["message"]
    assert api.state()["doc"]["dirty"] is True
    res = api.call("/api/save-as", {"path": str(folder / "box.glb")})
    assert res["ok"] and not res["left_out"] and api.state()["doc"]["dirty"] is False


def test_save_as_with_the_data_folder_gone_writes_nothing(studios, env, monkeypatch):
    api = studios()
    assert api.run("add cube")["ok"]
    keep = env.tmp / "keep.c3d"
    Scene().save(str(keep))
    before = keep.read_bytes()
    (env.tmp / "a-file").write_text("x")
    monkeypatch.setenv("CHIMERA3D_DATA", str(env.tmp / "a-file" / "data"))
    for target, body in ((keep, {"replace": True}), (env.tmp / "new.c3d", {}), (env.tmp / "new.glb", {})):
        res = api.call("/api/save-as", {"path": str(target), **body})
        assert res["ok"] is False and "data folder" in res["message"], res
    assert keep.read_bytes() == before and not (env.tmp / "new.c3d").exists() and not (env.tmp / "new.glb").exists()


def test_export_never_replaces_a_changed_model_file_without_asking(studios, env):
    out = env.data / "out"
    out.mkdir(parents=True, exist_ok=True)
    src = env.tmp / "made.c3d"
    assert run_lines(["add cube rock", f"export {D.quote(out / 'rock.glb')} --format glb"], str(src))[0]
    api = studios()
    assert api.call("/api/open", {"path": str(out / "rock.glb")})["ok"]
    assert api.run("move rock 1,0,0")["ok"]
    assert run_lines(["add torus", f"export {D.quote(out / 'rock.glb')} --format glb"], str(src))[0]   # an agent
    newer = (out / "rock.glb").read_bytes()
    api.doc.check_outside()
    assert api.call("/api/save")["conflict"] == "changed"
    res = api.call("/api/run", {"lines": [f"export {D.quote(out / 'rock.glb')} --format glb"]})
    assert res["ok"] is False and res["conflict"] == "changed" and (out / "rock.glb").read_bytes() == newer
    assert api.state()["doc"]["source_conflict"] == "changed"
    res = api.call("/api/export", {"target": "blender", "path": str(out / "rock.glb"), "force": True})
    assert res["ok"] and (out / "rock.glb").read_bytes() != newer


def test_export_and_render_names_stay_the_same_across_opens(studios, env):
    m = make_models(env.tmp / "models")
    names = []
    for _ in range(2):
        api = studios()
        assert api.call("/api/open", {"path": str(m.rock)})["ok"]
        res = api.call("/api/export", {"target": "mixxer"})
        assert res["ok"], res["message"]
        names.append(os.path.basename(res["files"][0]))
    assert names[0] == names[1] and "run" not in names[0]


def test_the_sweep_takes_only_the_studios_own_dead_files(studios, env):
    folder = env.data / "scenes" / "studio"
    folder.mkdir(parents=True, exist_ok=True)
    mine = folder / "castle-20261207.c3d"                    # (a person's own scene saved there)
    Scene().save(str(mine))
    dead = folder / ".run999999-deadbeef"
    dead.mkdir()
    (dead / "rock-12345678.c3d").write_text("x")
    m = make_models(env.tmp / "models")
    api = studios()
    assert api.call("/api/open", {"path": str(mine)})["ok"]
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    assert mine.exists() and not dead.exists()


def test_settings_with_long_non_latin_history_are_kept(api):
    hist = ["text " + "д" * 120 + f" {i}" for i in range(400)]
    res = api.call("/api/prefs", {"prefs": {"cmd-history": hist, "left-w": 333}})
    assert res["ok"] and res["trimmed"] > 0
    got = api.get("/api/prefs").json()["prefs"]
    assert got["left-w"] == 333 and got["cmd-history"][-1] == hist[-1]
    raw = b'{"prefs": {"cmd-history": ["\\ud83d"], "left-w": 1}}'
    r = api.post("/api/prefs", raw)
    assert r.status == 200 and r.json()["ok"]


def test_a_multi_step_undo_says_so_once(api):
    assert api.run("add cube a")["ok"] and api.run("add cube b")["ok"]
    assert api.call("/api/undo", {"steps": 2})["ok"]
    e = api.state()["history"][-1]
    assert e["lines"] == ["(undo)", "(undo)"] and [m for m in e["messages"] if m] == ["undone 2 steps"]


def test_loading_reserved_names_never_swaps_objects(tmp_path):
    from chimera3d.scene import Camera
    sc = Scene()
    sc.objects["all"] = Obj(name="all", kind="empty", data=None, location=(0, 0, 0))
    sc.objects["all2"] = Obj(name="all2", kind="empty", data=None, location=(5, 0, 0))
    sc.objects["kid"] = Obj(name="kid", kind="empty", data=None, location=(0, 0, 3), parent="all2")
    sc.objects["and"] = Obj(name="and", kind="camera", data=Camera(), location=(0, 0, 1))
    sc.objects["and2"] = Obj(name="and2", kind="camera", data=Camera(), location=(5, 0, 1))
    sc.active_camera = "and2"
    sc.save(str(tmp_path / "old.c3d"))
    got = Scene.load(str(tmp_path / "old.c3d"))
    assert got.objects["all2"].location[0] == 5 and got.objects["kid"].parent == "all2"
    assert got.active_camera == "and2" and "all" not in got.objects and "all3" in got.objects
    assert got.world_matrix("kid")[0][3] == 5


def test_scale_along_own_axes_under_an_uneven_parent_and_on_the_floor(studios, env):
    box = Mesh(positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32),
               faces=np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], np.uint32))
    sc = Scene()
    sc.add(Obj(name="rig", kind="empty", data=None, location=(0, 0, 2), scale=(2, 1, 1)))
    sc.add(Obj(name="kid", kind="mesh", data=box, location=(1, 0, 0), rotation=(0, 0, 45), parent="rig"))
    sc.save(str(env.tmp / "rig.c3d"))
    api = studios()
    assert api.call("/api/open", {"path": str(env.tmp / "rig.c3d")})["ok"]
    before = api.objects()["kid"]["fingerprint"]
    res = api.run("scale kid 1.5,1,1 --local")
    assert res["ok"], res["message"]
    o = api.objects()["kid"]
    assert np.allclose(o["scale"], [1.5, 1, 1], atol=1e-6) and np.allclose(o["rotation"], [0, 0, 45], atol=1e-6)
    assert o["fingerprint"] == before                                       # (nothing baked into the mesh)
    assert api.run("add cube rock", "move rock 0,0,-0.02", "rotate rock z 30")["ok"]
    b0 = api.objects()["rock"]["bounds"][0][2]
    assert api.run("scale rock 2,1,1 --local")["ok"]
    assert abs(api.objects()["rock"]["bounds"][0][2] - b0) < 1e-6        # (the bottom keeps its share, as plain scale)


def test_a_lens_edit_can_leave_the_render_camera_alone(api):
    assert api.run("camera wide --at 4,-4,2", "camera tele --at -4,-4,2")["ok"]
    assert api.state()["scene"]["active_camera"] == "tele"
    assert api.run("camera wide --lens 50 --keep-active")["ok"]
    st = api.state()["scene"]
    assert st["active_camera"] == "tele"
    assert [o for o in st["objects"] if o["name"] == "wide"][0]["camera"]["lens_mm"] == 50


def test_hello_tells_a_late_page_about_a_problem(api, env):
    env.scene.write_bytes(b"junk")
    api.doc.check_outside()
    stream = EventStream(api.port, api.studio.token)
    try:
        kind, data = stream.next("hello")
        assert data["problem"] and "cannot be read" in data["problem"]
    finally:
        stream.close()


def test_state_says_where_chimeras_chats_were_looked_for(api, env):
    assert api.state()["chimera_looked"] == str(env.chimera / "sessions")


# ====================================================================== review fixes, round 3 (2026-12-08)

def test_a_request_on_a_connection_the_cap_dropped_never_runs(env, monkeypatch):
    """A request held in the handler (head and body read, the token not yet seen) when the cap drops its connection
    must never run: a client may then send it again safely."""
    monkeypatch.setattr(S, "HEAD_SECONDS", 5)
    st = S.Studio()
    assert st.doc.open_agents_scene()["ok"]
    held, go = threading.Event(), threading.Event()

    class Held(S.Handler):
        studio = st

        def _host_ok(self):
            if "racy" in self.path and not held.is_set():
                held.set()
                go.wait(5)
            return super()._host_ok()

    srv = S.StudioServer(("127.0.0.1", 0), Held, max_connections=2)
    st.port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    try:
        body = json.dumps({"lines": ["add cube racy"]}).encode()
        c = socket.create_connection(("127.0.0.1", st.port), timeout=5)
        c.sendall((f"POST /api/run?racy HTTP/1.1\r\nHost: 127.0.0.1:{st.port}\r\nX-C3D-Token: {st.token}\r\n"
                   f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n").encode() + body)
        assert held.wait(5)
        others = [socket.create_connection(("127.0.0.1", st.port), timeout=5) for _ in range(2)]
        for _ in range(200):                                     # the cap drops the held (oldest tokenless) one
            with srv._conns_lock:
                if any(e[2] for e in srv._conns.values()):
                    break
            time.sleep(0.01)
        go.set()
        got = b""
        try:
            while True:
                d = c.recv(65536)
                if not d:
                    break
                got += d
        except OSError:
            pass
        time.sleep(0.2)
        with st.doc.lock:
            names = set(st.doc.scene().objects)
        assert "racy" not in names and got == b""
        for o in others:
            o.close()
    finally:
        go.set()
        st.stopping.set()
        srv.shutdown()
        srv.server_close()
        st.doc.shutdown()


def test_content_length_is_read_strictly(api):
    port, token = api.port, api.studio.token
    ping = f"GET /api/ping HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-C3D-Token: {token}\r\n\r\n".encode()
    zero = (f"POST /api/undo HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-C3D-Token: {token}\r\n"
            f"Content-Type: application/json\r\nContent-Length: 00\r\n\r\n").encode()
    assert raw_exchange(port, zero + ping, want=2) == [200, 200]
    signed = zero.replace(b"Content-Length: 00", b"Content-Length: +0")
    assert raw_exchange(port, signed, want=1)[:1] == [400]


def test_no_line_writes_the_open_model_file_unasked(studios, env):
    out = env.data / "out"
    out.mkdir(parents=True, exist_ok=True)
    src = env.tmp / "made.c3d"
    assert run_lines(["add cube rock", f"export {D.quote(out / 'rock.glb')} --format glb"], str(src))[0]
    api = studios()
    assert api.call("/api/open", {"path": str(out / "rock.glb")})["ok"]
    assert api.run("add sphere ball", "hide ball")["ok"]
    mine = (out / "rock.glb").read_bytes()
    res = api.call("/api/run", {"lines": ["move rock 1,0,0", f"export {D.quote(out / 'rock.glb')} --format glb"]})
    assert res["ok"] is False and res["conflict"] == "open" and (out / "rock.glb").read_bytes() == mine
    e = api.state()["history"][-1]
    assert e["line_ok"] == [True, False] and api.state()["copy"]["lines"][-1] == "move rock 1,0,0"
    assert run_lines(["add torus", f"export {D.quote(out / 'rock.glb')} --format glb"], str(src))[0]   # an agent
    newer = (out / "rock.glb").read_bytes()
    api.doc.check_outside()
    for line in (f"save {D.quote(out / 'rock.glb')}", f"save-as {D.quote(out / 'rock.glb')}",
                 f"SAVE_AS {D.quote(out / 'rock.glb')}", f"write {D.quote(out / 'rock.glb')} --format glb"):
        res = api.call("/api/run", {"lines": [line]})
        assert res["ok"] is False and res["conflict"] == "changed", (line, res["message"])
        assert (out / "rock.glb").read_bytes() == newer
    res = api.call("/api/export", {"target": "mixxer"})
    assert res["ok"], res["message"]                                   # (another file: no question)
    assert (out / "rock.glb").read_bytes() == newer and api.state()["doc"]["source_conflict"] == "changed"
    res = api.call("/api/export", {"target": "blender", "path": str(out / "rock.glb"), "force": True})
    assert res["ok"] and (out / "rock.glb").read_bytes() != newer
    doc = api.state()["doc"]
    assert doc["source_conflict"] is None and doc["dirty"] is True   # (the file holds the export, not the document)


def test_save_as_from_a_scene_to_a_lossy_format_says_where_the_rest_is(api, env):
    assert api.run("add cube box", "light point lamp")["ok"]
    res = api.call("/api/save-as", {"path": str(env.tmp / "box.obj")})
    assert res["ok"] and res["kept_in"] == str(env.scene) and res["not_in_file"] == ["lamp"]
    assert "left_out" not in res and "still in the agents' scene" in res["message"]
    assert api.state()["doc"]["dirty"] is False


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs a folder this user cannot write")
def test_a_step_without_an_undo_copy_says_so(api, env):
    assert api.run("add cube a")["ok"]
    run = api.doc.work_dir()
    os.chmod(run, 0o555)
    try:
        res = api.run("add cube b")
    finally:
        os.chmod(run, 0o755)
    assert res["ok"] and "Redo can bring it back only if" in res["note"]
    assert api.call("/api/undo")["ok"] and set(api.objects()) == {"a"}
    assert api.call("/api/redo")["ok"] and set(api.objects()) == {"a", "b"}


def test_settings_never_hold_numbers_json_cannot_carry(api, env):
    r = api.post("/api/prefs", b'{"prefs": {"left-w": NaN}}')
    assert r.status == 200 and r.json()["ok"] is False
    assert api.call("/api/prefs", {"prefs": {"left-w": 240, "view": {"grid": False}}})["ok"]
    pp = env.data / "scenes" / "studio" / "prefs.json"
    pp.write_text('{"left-w": NaN, "big": 1e400, "view": {"grid": false}}')
    got = strict_json(api.get("/api/prefs").body)["prefs"]
    assert got == {"left-w": None, "big": None, "view": {"grid": False}}


def test_a_removed_open_scene_can_be_opened_again_by_its_path(studios, env):
    job = env.tmp / "job.c3d"
    Scene().save(str(job))
    api = studios()
    assert api.call("/api/open", {"path": str(job)})["ok"]
    assert api.run("add cube")["ok"]
    os.remove(job)
    res = api.call("/api/open", {"path": str(job)})
    assert res["ok"] and res["already"] is True and api.objects() == {}
    assert api.call("/api/undo")["ok"] and set(api.objects()) == {"cube"}


def test_the_page_address_is_printed_in_every_mode(env):
    s = StudioProcess(["--no-browser", "--port", "0", "--parent-pipe"], env.tmp, env.tmp / "studio-err.txt")
    try:
        assert s.info
        for _ in range(50):
            if "#token=" in s.stderr():
                break
            time.sleep(0.05)
        assert f"Chimera3D Studio: {s.info['url']}#token={s.info['token']}" in s.stderr()
    finally:
        if s.proc.poll() is None:
            s.proc.stdin.close()
            s.proc.wait(timeout=15)
        s.stop()


def test_a_new_camera_with_keep_active_keeps_the_render_camera(studios, env):
    from chimera3d.scene import Camera
    sc = Scene()
    sc.add(Obj(name="zcam", kind="camera", data=Camera(), location=(0, -5, 1)))
    sc.active_camera = None
    sc.save(str(env.tmp / "cams.c3d"))
    api = studios()
    assert api.call("/api/open", {"path": str(env.tmp / "cams.c3d")})["ok"]
    assert api.run("camera newcam --keep-active --at 3,-3,1")["ok"]
    assert Scene.load(str(env.tmp / "cams.c3d")).active_camera is None
    assert api.run("camera other --at 2,-2,1")["ok"]
    assert api.state()["scene"]["active_camera"] == "other"


def test_long_names_stay_the_same_from_load_to_load(tmp_path):
    long = "x" * 48
    sc = Scene()
    for _ in range(2):
        sc.add(Obj(name=long, kind="empty", data=None))
    names = set(sc.objects)
    assert len(names) == 2
    p = str(tmp_path / "long.c3d")
    for _ in range(3):
        sc.save(p)
        sc = Scene.load(p)
        assert set(sc.objects) == names


def test_scale_along_own_axes_under_a_flat_parent(studios, env):
    box = Mesh(positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32),
               faces=np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], np.uint32))
    sc = Scene()
    sc.add(Obj(name="rig", kind="empty", data=None, location=(0, 0, 2), scale=(1, 1, 0)))
    sc.add(Obj(name="kid", kind="mesh", data=box, location=(1, 0, 0), rotation=(30, 0, 0), parent="rig"))
    sc.save(str(env.tmp / "flat.c3d"))
    api = studios()
    assert api.call("/api/open", {"path": str(env.tmp / "flat.c3d")})["ok"]
    assert api.run("scale kid 1,1.5,1 --local")["ok"]
    o = api.objects()["kid"]
    assert np.allclose(o["scale"], [1, 1.5, 1], atol=1e-6) and np.allclose(o["rotation"], [30, 0, 0], atol=1e-6)


def test_a_turned_empty_resized_along_a_world_axis_keeps_its_children_where_they_show(tmp_path):
    from chimera3d.ops.transform import about, transform_objects
    box = Mesh(positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32),
               faces=np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], np.uint32))
    sc = Scene()
    sc.add(Obj(name="pivot", kind="empty", data=None, location=(0, 0, 1), rotation=(0, 0, 30)))
    sc.add(Obj(name="kid", kind="mesh", data=box, location=(1, 0, 0), parent="pivot"))
    m = about(np.array([0.0, 0.0, 1.0]), np.diag([2.0, 1.0, 1.0]))
    want = m @ sc.world_matrix("kid") @ np.c_[box.positions, np.ones(4)].T
    transform_objects(sc, [sc.objects["pivot"]], m)
    got = sc.world_matrix("kid") @ np.c_[sc.objects["kid"].data.positions, np.ones(4)].T
    assert np.abs(got - want).max() < 1e-6


def test_obj_objects_without_a_material_keep_none(tmp_path):
    from chimera3d.io import load_file
    sc = Scene()
    red = Material(name="red_mat", color=(1, 0, 0, 1))
    sc.materials["red_mat"] = red
    cube = Mesh(positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), faces=np.array([[0, 1, 2]], np.uint32))
    sc.add(Obj(name="red", kind="mesh", data=cube, materials=["red_mat"]))
    sc.add(Obj(name="plain", kind="mesh", data=Mesh(positions=cube.positions.copy() + 2, faces=cube.faces.copy())))
    sp = str(tmp_path / "s.c3d")
    sc.save(sp)
    assert run_lines([f"export {D.quote(tmp_path / 'two.obj')} --format obj"], sp)[0]
    got = load_file(str(tmp_path / "two.obj"))
    assert got.objects["plain"].materials == [] and got.objects["red"].materials
    assert "usemtl (null)" in (tmp_path / "two.obj").read_text()


@pytest.mark.skipif(os.name == "nt", reason="Unix permissions (Windows has only a read-only flag)")
def test_copies_keep_the_mode_of_the_file_they_replace(tmp_path):
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"new")
    b.write_bytes(b"old")
    os.chmod(b, 0o640)
    D._copy(str(a), str(b))
    assert b.read_bytes() == b"new" and (os.stat(b).st_mode & 0o777) == 0o640
    c = tmp_path / "c.bin"
    D._copy(str(a), str(c))
    assert (os.stat(c).st_mode & 0o777) == 0o600
    assert not [p for p in os.listdir(tmp_path) if p.endswith(".studio-tmp")]


@pytest.mark.skipif(os.name == "nt", reason="Unix permissions (Windows has only a read-only flag)")
def test_copies_set_the_mode_on_the_open_file_and_never_copy_setuid(tmp_path, monkeypatch):
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"new")
    b.write_bytes(b"old")
    os.chmod(b, 0o4750)

    def by_name(*args, **kw):
        raise AssertionError("a mode set by name (a name in a shared folder can be swapped for a link)")
    monkeypatch.setattr(os, "chmod", by_name)
    D._copy(str(a), str(b))
    assert b.read_bytes() == b"new" and (os.stat(b).st_mode & 0o7777) == 0o750


@pytest.mark.skipif(os.name == "nt", reason="Unix permissions (Windows has only a read-only flag)")
def test_saves_and_exports_keep_the_permissions_of_the_file_they_replace(tmp_path):
    scene = tmp_path / "s.c3d"
    assert run_lines(["add cube box"], str(scene))[0]
    os.chmod(scene, 0o644)
    assert run_lines(["add sphere ball"], str(scene))[0]
    assert (os.stat(scene).st_mode & 0o777) == 0o644
    out = tmp_path / "box.glb"
    assert run_lines([f"export {D.quote(out)} --format glb"], str(scene))[0]
    assert (os.stat(out).st_mode & 0o777) == 0o600                # (a new file: yours only)
    os.chmod(out, 0o664)
    assert run_lines([f"export {D.quote(out)} --format glb"], str(scene))[0]
    assert (os.stat(out).st_mode & 0o777) == 0o664
    os.chmod(scene, 0o4755)
    assert run_lines(["add cone"], str(scene))[0]
    assert (os.stat(scene).st_mode & 0o7777) == 0o755               # (setuid never comes along)
    assert not [p for p in os.listdir(tmp_path) if p.endswith(".tmp")]


def test_a_very_long_content_length_is_answered(api):
    port, token = api.port, api.studio.token
    head = (f"POST /api/undo HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-C3D-Token: {token}\r\n"
            f"Content-Type: application/json\r\nContent-Length: ")
    assert raw_exchange(port, (head + "1" * 5000 + "\r\n\r\n").encode(), want=1)[:1] == [413]
    assert raw_exchange(port, (head + "0" * 4990 + "2\r\n\r\n{}").encode(), want=1)[:1] == [200]
    assert api.get("/api/ping").status == 200


def test_settings_nested_too_deeply_are_refused_and_never_break_reading(api, env):
    deep = "[" * 40 + "]" * 40
    r = api.post("/api/prefs", ('{"prefs": {"x": ' + deep + "}}").encode())
    assert r.status == 200 and r.json()["ok"] is False and "nested too deeply" in r.json()["message"]
    very = "[" * 100000 + "]" * 100000
    r = api.post("/api/prefs", ('{"prefs": {"x": ' + very + "}}").encode())
    assert r.status == 400
    assert api.call("/api/prefs", {"prefs": {"left-w": 240, "view": {"grid": False}}})["ok"]
    assert strict_json(api.get("/api/prefs").body)["prefs"] == {"left-w": 240, "view": {"grid": False}}
    pp = env.data / "scenes" / "studio" / "prefs.json"
    for text in ('{"x": ' + "[" * 2000 + "]" * 2000 + "}", '{"x": ' + "[" * 50000 + "]" * 50000 + "}"):
        pp.write_text(text)                                             # (a hand edit)
        r = api.get("/api/prefs")
        assert r.status == 200 and strict_json(r.body)["prefs"] == {}


def test_an_unsaved_chimera_result_can_be_exported_where_save_will_write_it(studios, env):
    m = make_models(env.tmp / "models")
    ref = add_chimera_chat(env.chimera / "sessions", "a1b2c3d4e5f6a7b8", "0123456789abcdef", m.rock, "a rock")
    api = studios()
    assert api.call("/api/open", {"path": ref})["ok"]
    target = env.data / "out" / "rock.glb"
    assert not target.exists()
    res = api.call("/api/export", {"target": "blender", "path": str(target)})
    assert res["ok"] and "conflict" not in res, res["message"]
    assert target.is_file() and api.state()["doc"]["dirty"] is True      # (the file holds the export: Save still asks)
    assert api.run("add cone")["ok"]
    assert api.call("/api/save")["ok"] and api.state()["doc"]["dirty"] is False
    assert len(load_file(str(target)).objects) == 3


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs a folder this user cannot write")
def test_a_save_without_an_undo_copy_leaves_the_model_saved(studios, env):
    m = make_models(env.tmp / "models")
    api = studios()
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    assert api.run("add cone")["ok"]
    run = api.doc.work_dir()
    os.chmod(run, 0o555)
    try:
        res = api.run("add torus")
        assert res["ok"] and "could not keep an undo copy" in res["note"]
        res = api.call("/api/save")
        assert res["ok"], res["message"]
        assert api.state()["doc"]["dirty"] is False
    finally:
        os.chmod(run, 0o755)
    assert api.state()["doc"]["dirty"] is False
    assert api.run("move cone 1,0,0")["ok"] and api.state()["doc"]["dirty"] is True
    assert api.call("/api/undo")["ok"] and api.state()["doc"]["dirty"] is False   # (back to what Save wrote)


def test_redoing_a_step_whose_history_entry_was_dropped_says_copy_lacks_it(api, monkeypatch):
    monkeypatch.setattr(D, "HISTORY_KEEP", 5)
    assert api.run("add cone mid")["ok"]
    assert api.call("/api/undo")["ok"]
    for _ in range(6):
        assert api.run("move nothing_here 1,0,0")["ok"] is False      # (steps that change nothing)
    assert api.state()["copy"] == {"lines": [], "cut": False}
    assert api.call("/api/redo")["ok"] and "mid" in api.objects()
    assert api.state()["copy"]["cut"] is True


def test_a_forced_request_about_another_document_does_nothing(studios, env):
    m = make_models(env.tmp / "models")
    api = studios()

    def page_key(d):                                   # (the page's docId: kind|scene|source, null for none)
        return f"{d['kind']}|{d['scene']}|{'null' if d['source'] is None else d['source']}"
    assert api.doc.key() == page_key(api.state()["doc"]) and api.doc.key().endswith("|null")
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    key = page_key(api.state()["doc"])
    assert api.doc.key() == key
    assert api.run("add cone")["ok"]
    res = api.call("/api/run", {"lines": [f"export {D.quote(m.rock)} --format glb"]})
    assert res["ok"] is False and res["conflict"] == "open"
    before = m.rock.read_bytes()
    assert api.call("/api/open", {"path": str(m.dots)})["ok"]            # (another client opens another document)
    for path, body in (("/api/run", {"lines": [f"export {D.quote(m.rock)} --format glb"], "force": True, "doc": key}),
                       ("/api/save", {"force": True, "doc": key}),
                       ("/api/export", {"target": "blender", "path": str(m.rock), "force": True, "doc": key}),
                       ("/api/save-as", {"path": str(m.rock), "replace": True, "doc": key})):
        res = api.call(path, body)
        assert res["ok"] is False and res.get("stale") is True, (path, res["message"])
    assert m.rock.read_bytes() == before and api.state()["doc"]["source"] == str(m.dots)
    assert api.call("/api/run", {"lines": ["add cube"], "doc": api.doc.key()})["ok"]


def test_undo_and_redo_about_another_document_do_nothing(studios, env):
    m = make_models(env.tmp / "models")
    api = studios()
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    old = api.doc.key()
    assert api.call("/api/open", {"path": str(m.dots)})["ok"]
    assert api.run("add cube extra")["ok"]
    for path, body in (("/api/run", {"lines": ["undo"], "doc": old}), ("/api/run", {"lines": ["  UNDO  "], "doc": old}),
                       ("/api/undo", {"doc": old})):
        res = api.call(path, body)
        assert res["ok"] is False and res.get("stale") is True, (path, res["message"])
        assert "extra" in api.objects()
    assert api.call("/api/undo", {"doc": api.doc.key()})["ok"] and "extra" not in api.objects()
    res = api.call("/api/redo", {"doc": old})
    assert res["ok"] is False and res.get("stale") is True and "extra" not in api.objects()
    assert api.call("/api/redo", {"doc": api.doc.key()})["ok"] and "extra" in api.objects()
    assert api.run("move extra 1,0,0")["key"] == api.doc.key()          # (replies name their document)


def test_a_forced_write_is_asked_again_when_the_file_changed_since_its_question(studios, env):
    m = make_models(env.tmp / "models")
    api = studios()
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    line = f"export {D.quote(m.rock)} --format glb"
    res = api.call("/api/run", {"lines": [line]})
    assert res["conflict"] == "open" and res["seen"] and res["key"] == api.doc.key()
    asked = res["seen"]
    agent = env.tmp / "agent.c3d"
    assert run_lines(["add torus agentmade", f"export {D.quote(m.rock)} --format glb"], str(agent))[0]
    newer = m.rock.read_bytes()
    res = api.call("/api/run", {"lines": [line], "force": True, "doc": api.doc.key(), "seen": asked})
    assert res["ok"] is False and res["conflict"] == "changed" and res["seen"] != asked, res["message"]
    assert m.rock.read_bytes() == newer
    res = api.call("/api/run", {"lines": [line], "force": True, "doc": api.doc.key(), "seen": res["seen"]})
    assert res["ok"] and m.rock.read_bytes() != newer                   # (answered for the file as it is: written)
    assert run_lines([f"export {D.quote(m.rock)} --format glb"], str(agent))[0]
    res = api.call("/api/save")
    assert res["conflict"] == "changed" and res["seen"] and res["key"] == api.doc.key()
    asked = res["seen"]
    assert run_lines(["add cone again", f"export {D.quote(m.rock)} --format glb"], str(agent))[0]
    newest = m.rock.read_bytes()
    res = api.call("/api/save", {"force": True, "seen": asked})
    assert res["ok"] is False and res["conflict"] == "changed" and m.rock.read_bytes() == newest
    assert api.call("/api/save", {"force": True, "seen": res["seen"]})["ok"] and m.rock.read_bytes() != newest


def test_a_run_that_makes_the_save_target_may_write_it_again(studios, env):
    m = make_models(env.tmp / "models")
    ref = add_chimera_chat(env.chimera / "sessions", "a1b2c3d4e5f6a7b8", "0123456789abcdef", m.rock, "a rock")
    api = studios()
    assert api.call("/api/open", {"path": ref})["ok"]
    target = env.data / "out" / "rock.glb"
    line = f"export {D.quote(target)} --format glb"
    res = api.call("/api/run", {"lines": [line, line]})
    assert res["ok"] and "nothing was written" not in res["message"], res["message"]
    doc = api.state()["doc"]
    assert target.is_file() and doc["dirty"] is True and doc["source_conflict"] is None
    assert api.call("/api/save")["ok"] and api.state()["doc"]["dirty"] is False


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs a folder this user cannot write")
def test_a_save_with_hidden_objects_and_no_room_for_its_copy_says_so(studios, env):
    m = make_models(env.tmp / "models")
    api = studios()
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    assert api.run("add cone", "hide cone")["ok"]
    before = m.rock.read_bytes()
    run = api.doc.work_dir()
    os.chmod(run, 0o555)
    try:
        r = api.post("/api/save")
    finally:
        os.chmod(run, 0o755)
    assert r.status == 200 and r.json()["ok"] is False and "could not make the copy" in r.json()["message"]
    assert m.rock.read_bytes() == before and api.state()["doc"]["dirty"] is True


@pytest.mark.skipif(os.name == "nt" or not hasattr(os, "O_NOFOLLOW"), reason="Unix links and permissions")
def test_undo_levels_never_go_through_links_and_never_copy_setuid(tmp_path):
    scene = tmp_path / "s.c3d"
    assert run_lines(["add cube box"], str(scene))[0]
    os.chmod(scene, 0o4755)
    assert run_lines(["add sphere ball"], str(scene))[0]
    lv = tmp_path / ".s.c3d.undo1"
    assert (os.stat(lv).st_mode & 0o7777) == 0o755 and (os.stat(scene).st_mode & 0o7777) == 0o755
    victim = tmp_path / "victim.txt"
    victim.write_text("KEY")
    os.chmod(victim, 0o600)
    planted = tmp_path / ".s.c3d.undo1.tmp"                  # (the name older c3d copied through)
    if not symlink(victim, planted):
        pytest.skip("no links here")
    assert run_lines(["add cone"], str(scene))[0]
    assert victim.read_text() == "KEY" and (os.stat(victim).st_mode & 0o777) == 0o600
    secret_dir = tmp_path / "private"
    secret_dir.mkdir()
    secret = secret_dir / "secret.c3d"
    assert run_lines(["add torus hidden_thing"], str(secret))[0]
    linked = tmp_path / "linked.c3d"
    assert symlink(secret, linked)
    held = secret.read_bytes()
    assert run_lines(["add cube"], str(linked))[0]
    assert not (tmp_path / ".linked.c3d.undo1").exists()     # (no copy of what a link points at)
    assert secret.read_bytes() == held
    assert not [p for p in os.listdir(tmp_path) if p.endswith(".tmp") and p != planted.name]


@pytest.mark.skipif(os.name == "nt", reason="Unix groups")
def test_a_replaced_file_keeps_its_group_or_gives_the_group_no_more_than_others(tmp_path, monkeypatch):
    folder_gid = os.stat(tmp_path).st_gid
    other = next((g for g in os.getgroups() if g != folder_gid), None)
    out = tmp_path / "box.glb"
    scene = tmp_path / "s.c3d"
    assert run_lines(["add cube box", f"export {D.quote(out)} --format glb"], str(scene))[0]
    os.chmod(out, 0o640)
    if other is not None:
        try:
            os.chown(out, -1, other)
        except OSError:
            other = None
    assert run_lines([f"export {D.quote(out)} --format glb"], str(scene))[0]
    st = os.stat(out)
    assert (st.st_mode & 0o777) == 0o640 and (other is None or st.st_gid == other)
    if other is None:
        return
    real = os.fchown

    def refused(*a, **k):
        raise PermissionError(1, "Operation not permitted")
    monkeypatch.setattr(os, "fchown", refused)
    assert run_lines([f"export {D.quote(out)} --format glb"], str(scene))[0]
    monkeypatch.setattr(os, "fchown", real)
    st = os.stat(out)
    assert st.st_gid == folder_gid and (st.st_mode & 0o777) == 0o600    # (the folder's group gets nothing)


def _agent_bytes(env, name="agentmade") -> bytes:
    """What an agent's export of another model looks like (bytes to drop in place of a model file)."""
    other = env.tmp / f"{name}.glb"
    assert run_lines([f"add torus {name}", f"export {D.quote(other)} --format glb"], str(env.tmp / f"{name}.c3d"))[0]
    return other.read_bytes()


def test_a_write_that_lands_during_a_run_is_asked_about_as_changed(studios, env, monkeypatch):
    import chimera3d.cli as cli
    m = make_models(env.tmp / "models")
    api = studios()
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    agent = _agent_bytes(env)
    real = cli.run_lines
    calls = []

    def agent_writes_first(lines, path):          # (an agent writes the open file while the Studio's run goes on)
        if not calls:
            m.rock.write_bytes(agent)
        calls.append(lines)
        return real(lines, path)
    monkeypatch.setattr(cli, "run_lines", agent_writes_first)
    line = f"export {D.quote(m.rock)} --format glb"
    res = api.call("/api/run", {"lines": ["add cone", line]})
    assert res["ok"] is False and res["conflict"] == "changed" and m.rock.read_bytes() == agent, res["message"]
    monkeypatch.setattr(cli, "run_lines", real)
    seen = api.call("/api/run", {"lines": [line]})["seen"]          # (asked about the agent's file, as it is now)
    newer = _agent_bytes(env, "newer")
    monkeypatch.setattr(cli, "run_lines", lambda lines, path: (m.rock.write_bytes(newer), real(lines, path))[1])
    res = api.call("/api/run", {"lines": [line], "force": True, "doc": api.doc.key(), "seen": seen})
    assert res["ok"] is False and res["conflict"] == "changed" and res.get("again") is True, res["message"]
    assert "again" in res["message"] and m.rock.read_bytes() == newer   # (a forced run checks at the write too)


def test_a_run_never_replaces_what_someone_else_wrote_between_its_own_writes(studios, env, monkeypatch):
    from chimera3d import io as c3dio
    m = make_models(env.tmp / "models")
    ref = add_chimera_chat(env.chimera / "sessions", "a1b2c3d4e5f6a7b8", "0123456789abcdef", m.rock, "a rock")
    api = studios()
    assert api.call("/api/open", {"path": ref})["ok"]
    target = env.data / "out" / "rock.glb"
    agent = _agent_bytes(env)
    real = c3dio._write_files
    n = []

    def then_an_agent(files, out_dir):
        paths = real(files, out_dir)
        if not n:
            n.append(1)
            target.write_bytes(agent)               # (an agent writes the Save target right after the run's first write)
        return paths
    monkeypatch.setattr(c3dio, "_write_files", then_an_agent)
    line = f"export {D.quote(target)} --format glb"
    res = api.call("/api/run", {"lines": [line, line]})
    assert res["ok"] is False and res["conflict"] == "changed" and target.read_bytes() == agent, res["message"]
    assert api.state()["doc"]["source_conflict"] == "changed"


def test_a_forced_write_that_lists_no_files_still_counts_as_the_studios_own(studios, env, monkeypatch):
    import chimera3d.cli as cli
    m = make_models(env.tmp / "models")
    api = studios()
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    assert api.call("/api/save")["ok"] and api.state()["doc"]["dirty"] is False
    line = f"export {D.quote(m.rock)} --format glb"
    seen = api.call("/api/run", {"lines": [line]})["seen"]
    real = cli.run_lines

    def stopped(lines, path):                      # (a recipe that wrote the file, then stopped: it lists no files)
        ok, results = real(lines, path)
        for r in results:
            r["files"] = []
        return False, results
    monkeypatch.setattr(cli, "run_lines", stopped)
    api.call("/api/run", {"lines": [line], "force": True, "doc": api.doc.key(), "seen": seen})
    doc = api.state()["doc"]
    assert doc["source_conflict"] is None and doc["dirty"] is True


def test_every_reply_names_its_document(studios, env):
    api = studios()
    assert api.run("add cube a")["ok"]
    key = api.doc.key()
    for body in ({"lines": ["undo"]}, {"lines": []}, {"lines": ["agent do it"]}, {"lines": ["undo", "add cube"]},
                 {"lines": ["add cube"], "doc": "scene|/nowhere.c3d|null"}):
        assert api.call("/api/run", body).get("key") == key, body
    assert api.call("/api/redo").get("key") == key and api.call("/api/save").get("key") == key


@pytest.mark.skipif(os.name == "nt", reason="links")
def test_a_link_put_in_place_of_the_scene_is_neither_read_nor_written_through(studios, env):
    job = env.tmp / "job.c3d"
    assert run_lines(["add cube mine"], str(job))[0]
    private = env.tmp / "private"
    private.mkdir()
    secret = private / "secret.c3d"
    assert run_lines(["add torus SECRET_PART"], str(secret))[0]
    held = secret.read_bytes()
    api = studios()
    assert api.call("/api/open", {"path": str(job)})["ok"]
    assert api.run("add sphere ball")["ok"]
    os.remove(job)
    if not symlink(secret, job):
        pytest.skip("no links here")
    api.doc.check_outside()
    assert "link" in (api.state()["doc"]["problem"] or "")
    res = api.run("add cone")
    assert res["ok"] is False and "link" in res["message"]
    assert secret.read_bytes() == held and os.path.islink(job)
    assert not [p for p in os.listdir(env.tmp) if p.startswith(".job.c3d.undo")
                and b"SECRET_PART" in (env.tmp / p).read_bytes()]
    assert api.state()["scene"] is None                # (the page is not shown the scene through the link either)
    assert api.call("/api/undo")["ok"]                 # (Undo puts the scene back in place of the link, edits kept)
    assert not os.path.islink(job) and set(api.objects()) == {"mine", "ball"} and secret.read_bytes() == held
    assert api.run("add cone")["ok"]


@pytest.mark.skipif(os.name == "nt", reason="links")
def test_c3d_undo_never_moves_a_link_into_the_scene(tmp_path):
    from chimera3d.cli import pop_undo
    scene = tmp_path / "s.c3d"
    assert run_lines(["add cube box"], str(scene))[0]
    held = scene.read_bytes()
    secret = tmp_path / "secret.c3d"
    assert run_lines(["add torus SECRET_PART"], str(secret))[0]
    level = tmp_path / ".s.c3d.undo1"
    if level.exists():
        os.remove(level)
    if not symlink(secret, level):
        pytest.skip("no links here")
    assert pop_undo(str(scene)) is False and scene.read_bytes() == held and os.path.islink(level)


def test_a_save_answered_for_a_file_that_changed_again_says_so(studios, env):
    m = make_models(env.tmp / "models")
    api = studios()
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    m.rock.write_bytes(_agent_bytes(env))
    res = api.call("/api/save")
    assert res["conflict"] == "changed"
    newer = _agent_bytes(env, "newer")
    m.rock.write_bytes(newer)
    res = api.call("/api/save", {"force": True, "seen": res["seen"], "doc": api.doc.key()})
    assert res["ok"] is False and res.get("again") is True and "again" in res["message"] and m.rock.read_bytes() == newer


@pytest.mark.skipif(os.name == "nt", reason="links")
def test_a_scene_reopened_through_a_link_is_edited_where_it_lives(studios, env):
    job = env.tmp / "job.c3d"
    assert run_lines(["add cube mine"], str(job))[0]
    private = env.tmp / "private"
    private.mkdir()
    secret = private / "secret.c3d"
    assert run_lines(["add torus SECRET_PART"], str(secret))[0]
    api = studios()
    assert api.call("/api/open", {"path": str(job)})["ok"]
    os.remove(job)
    if not symlink(secret, job):
        pytest.skip("no links here")
    assert api.call("/api/undo")["ok"] and not os.path.islink(job)   # (no step yet: still put back)
    assert set(api.objects()) == {"mine"}
    os.remove(job)
    assert symlink(secret, job)
    assert api.call("/api/open-agents")["ok"]
    assert api.call("/api/open", {"path": str(job)})["ok"]          # (opened again: the file the link points to)
    assert api.state()["doc"]["scene"] == os.path.realpath(secret)
    assert api.run("add sphere ball")["ok"]
    assert os.path.islink(job) and "ball" in Scene.load(str(secret)).objects   # (edited there, not copied here)


def test_a_replace_that_meets_another_write_leaves_the_document_unsaved(studios, env, monkeypatch):
    from chimera3d import io as c3dio
    m = make_models(env.tmp / "models")
    api = studios()
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    line = f"export {D.quote(m.rock)} --format glb"
    seen = api.call("/api/run", {"lines": [line]})["seen"]
    agent = _agent_bytes(env)
    real = c3dio._write_files

    def then_an_agent(files, out_dir):
        paths = real(files, out_dir)
        m.rock.write_bytes(agent)                   # (another program writes right after the Studio's write)
        return paths
    monkeypatch.setattr(c3dio, "_write_files", then_an_agent)
    res = api.call("/api/run", {"lines": [line, line], "force": True, "doc": api.doc.key(), "seen": seen})
    assert res["ok"] is False and res.get("again") is True and m.rock.read_bytes() == agent
    doc = api.state()["doc"]
    assert doc["dirty"] is True and doc["source_conflict"] == "changed"


@pytest.mark.skipif(os.name == "nt", reason="links")
def test_links_and_the_agents_scene(studios, env):
    api = studios()                                    # (the agents' scene is open)
    assert api.run("add cube agents_box")["ok"]
    mine = env.tmp / "mine.c3d"
    if not symlink(env.scene, mine):
        pytest.skip("no links here")
    assert api.call("/api/open-agents")["ok"]
    res = api.call("/api/open", {"path": str(mine)})      # (a link to the agents' scene: the agents' scene itself)
    assert res["ok"] and api.state()["doc"]["agents_scene"] is True and api.state()["doc"]["scene"] == str(env.scene)
    private = env.tmp / "private"
    private.mkdir()
    secret = private / "secret.c3d"
    assert run_lines(["add torus SECRET_PART"], str(secret))[0]
    held = secret.read_bytes()
    os.remove(env.scene)
    assert symlink(secret, env.scene)                 # (the agents' scene itself is a link now)
    st = api.state()
    assert st["scene"] is None and st["doc"]["can_undo"] is True          # (Undo, in the top bar too, puts it back)
    res = api.call("/api/undo", {"version": st["doc"]["version"]})
    assert res["ok"] is False and res.get("stale") is True and os.path.islink(env.scene)   # (an exact Undo: no)
    assert api.call("/api/undo")["ok"] and not os.path.islink(env.scene)
    assert "agents_box" in api.objects() and secret.read_bytes() == held
    os.remove(env.scene)
    assert symlink(secret, env.scene)
    job = env.tmp / "job.c3d"
    assert run_lines(["add cube j"], str(job))[0]
    assert api.call("/api/open", {"path": str(job)})["ok"]
    res = api.call("/api/open-agents")
    assert res["ok"] is False and "is a link now" in res["message"] and secret.read_bytes() == held


def test_your_own_save_as_keeps_naming_the_same_document(studios, env):
    m = make_models(env.tmp / "models")
    api = studios()
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    old = api.doc.key()
    assert api.run("add cone")["ok"]
    assert api.call("/api/save-as", {"path": str(env.tmp / "rock2.glb")})["ok"]
    doc = api.state()["doc"]
    assert doc["was"] == [old] and api.doc.key() != old
    assert api.run("move cone 1,0,0")["ok"]
    assert api.call("/api/save", {"doc": old})["ok"]                      # (your own Save As: the same document)
    res = api.call("/api/save", {"doc": old, "force": True})
    assert res["ok"] is False and res.get("stale") is True                # (a Replace is about that exact file)
    assert api.call("/api/open", {"path": str(m.rock)})["ok"]
    assert api.state()["doc"]["was"] == []                                # (another open: forgotten)
    res = api.call("/api/run", {"lines": ["add cube"], "doc": api.doc.key()})
    assert res["ok"]


def test_a_refusal_after_the_run_wrote_the_file_says_so(studios, env, monkeypatch):
    from chimera3d import io as c3dio
    m = make_models(env.tmp / "models")
    ref = add_chimera_chat(env.chimera / "sessions", "a1b2c3d4e5f6a7b8", "0123456789abcdef", m.rock, "a rock")
    api = studios()
    assert api.call("/api/open", {"path": ref})["ok"]
    target = env.data / "out" / "rock.glb"
    agent = _agent_bytes(env)
    real = c3dio._write_files
    n = []

    def then_an_agent(files, out_dir):
        paths = real(files, out_dir)
        if not n:
            n.append(1)
            target.write_bytes(agent)
        return paths
    monkeypatch.setattr(c3dio, "_write_files", then_an_agent)
    line = f"export {D.quote(target)} --format glb"
    res = api.call("/api/run", {"lines": [line, line]})
    assert res["conflict"] == "changed" and "nothing was written" not in res["message"]
    assert "an earlier step of this run wrote it" in res["message"] and api.state()["doc"]["dirty"] is True


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="links, and a folder this user cannot write")
def test_a_link_with_no_copy_of_the_last_step_goes_back_to_before_it(studios, env):
    job = env.tmp / "job.c3d"
    assert run_lines(["add cube mine"], str(job))[0]
    secret = env.tmp / "secret.c3d"
    assert run_lines(["add torus SECRET_PART"], str(secret))[0]
    api = studios()
    assert api.call("/api/open", {"path": str(job)})["ok"]
    run = api.doc.work_dir()
    os.chmod(run, 0o555)
    try:
        assert api.run("add sphere ball")["ok"]       # (no copy after this step)
    finally:
        os.chmod(run, 0o755)
    os.remove(job)
    if not symlink(secret, job):
        pytest.skip("no links here")
    assert api.call("/api/undo", {"steps": 2})["stale"] is True and os.path.islink(job)
    res = api.call("/api/undo")
    assert res["ok"] and res["put_back"] is True and "before your last step" in res["message"]
    assert not os.path.islink(job) and set(api.objects()) == {"mine"}
    assert api.call("/api/open", {"path": str(secret)})["ok"]          # (its target opens as itself)
    assert "SECRET_PART" in api.objects()


@pytest.mark.skipif(os.name == "nt", reason="links")
def test_a_model_opened_through_a_link_is_saved_where_it_lives(studios, env):
    m = make_models(env.tmp / "models")
    link = env.tmp / "shortcut.glb"
    if not symlink(m.rock, link):
        pytest.skip("no links here")
    api = studios()
    res = api.call("/api/open", {"path": str(link)})
    assert res["ok"] and api.state()["doc"]["source"] == os.path.realpath(m.rock)
    assert api.run("add cone")["ok"] and api.call("/api/save")["ok"]
    assert os.path.islink(link) and len(load_file(str(m.rock)).objects) == 3


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to load the page's modules")
def test_the_views_turn_pivot_and_floor_button_match_the_commands(tmp_path):
    """The view previews a turn about the point `rotate` turns one object about (viewer.js turnPivot mirrors
    transform.default_pivot: its origin when that lies on its box and is off its centre, else the box centre), so a
    released ring drag lands where it showed; the Floor button grounds a part resting on another too (--force)."""
    from chimera3d.ops import transform as T
    rng = np.random.default_rng(3)
    cases = []
    for _ in range(300):
        c = rng.normal(size=3) * 2
        d = np.abs(rng.normal(size=3)) + 0.01
        loc = c + (rng.random(3) - 0.5) * d * rng.choice([0.0, 0.9, 1.02, 1.3, 3.0])
        lo, hi = c - d / 2, c + d / 2
        pts = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) - loc
        sc = Scene()
        o = sc.add(Obj("m", "mesh", Mesh(positions=pts, faces=[[0, 1, 2]]), location=tuple(loc)))
        b = T.world_bounds(sc, [o])
        piv, _ = T.default_pivot(sc, [o], b)
        cases.append({"bounds": [b[0].tolist(), b[1].tolist()], "origin": [float(x) for x in loc],
                      "pivot": [float(x) for x in piv]})
    data = tmp_path / "cases.json"
    data.write_text(json.dumps(cases))
    static = Path(S.STATIC)
    script = tmp_path / "check.mjs"
    script.write_text(
        f"import {{ readFileSync }} from 'fs';\n"
        f"import {{ turnPivot }} from {json.dumps((static / 'viewer.js').as_uri())};\n"
        f"import {{ cmd }} from {json.dumps((static / 'app.js').as_uri())};\n"
        f"const cases = JSON.parse(readFileSync({json.dumps(str(data))}, 'utf8'));\n"
        "let bad = 0;\n"
        "for (const c of cases) {\n"
        "  const w = new Float64Array(16); w[0] = w[5] = w[10] = w[15] = 1;\n"
        "  w[12] = c.origin[0]; w[13] = c.origin[1]; w[14] = c.origin[2];\n"
        "  const p = turnPivot(c.bounds, w);\n"
        "  if (p.some((v, i) => Math.abs(v - c.pivot[i]) > 1e-9)) bad++;\n"
        "}\n"
        "console.log(JSON.stringify({ bad, n: cases.length, ground: cmd.ground('body 2') }));\n")
    out = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr[-2000:]
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got["bad"] == 0 and got["n"] == 300
    assert got["ground"] == "ground 'body 2' --force"
    assert sum(1 for c in cases if c["pivot"] == c["origin"]) > 50       # (the origin case is well covered)

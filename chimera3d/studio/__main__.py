"""python -m chimera3d.studio [FILE] [--scene PATH] [--port N] [--no-browser] [--token T] [--allow-origin URL]

Starts the Studio on 127.0.0.1 and prints one line a program can read:

    CHIMERA3D_STUDIO {"url": "http://127.0.0.1:PORT/", "token": "...", "pid": N, "version": "..."}

then opens the page in the browser (url + "#token=" + token) unless --no-browser. FILE (a .c3d scene or a model
file) is opened first; without it, --scene, else the agents' scene. --parent-pipe: stop when standard input closes
(Chimera3D Studio.app runs it that way, so the server never outlives the app). Ctrl-C stops it.

A fixed token: set C3D_STUDIO_TOKEN (only this user can read a process's environment); --token works too, but other
accounts on the computer can read it in the process list.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import tempfile
import threading
import webbrowser

from .. import __version__


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m chimera3d.studio", description="Chimera3D Studio: a window for "
                                 "people on Chimera3D scenes and models")
    ap.add_argument("file", nargs="?", help="a .c3d scene or a model file (.glb .gltf .obj .ply .stl .spz .splat)")
    ap.add_argument("--scene", help="a .c3d scene to edit (default: the agents' scene)")
    ap.add_argument("--port", type=int, default=0, help="port on 127.0.0.1 (default: any free one)")
    ap.add_argument("--token", help="the API token (default: $C3D_STUDIO_TOKEN, else a new random one). Other "
                                    "accounts can see it in the process list: prefer $C3D_STUDIO_TOKEN")
    ap.add_argument("--allow-origin", action="append", default=[],
                    help="a web origin (like http://localhost:5173) that may embed the page and call the API")
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    ap.add_argument("--parent-pipe", action="store_true", help="stop when standard input closes")
    a = ap.parse_args(argv)

    from ..scene import C3DError
    from .server import Studio, make_server
    _more_files()
    studio = Studio(token=a.token or os.environ.get("C3D_STUDIO_TOKEN") or None, allow_origins=a.allow_origin)
    start = a.file or a.scene
    if start and not start.startswith("chimera:"):
        start = os.path.abspath(os.path.expanduser(start))   # (before the chdir below)
    try:
        os.chdir(os.path.expanduser("~"))              # relative file names in commands start at home
    except OSError:
        pass
    try:
        res = studio.doc.open(start, create=bool(a.scene) and not a.file) if start else studio.doc.open_agents_scene()
    except (OSError, C3DError) as e:
        res = {"ok": False, "message": f"error: {e}"}
    if not res.get("ok"):                            # (never another scene than the one asked for)
        print(res.get("message"), file=sys.stderr)
        return 1
    try:
        srv = make_server(studio, "127.0.0.1", a.port)
    except OSError as e:
        print(f"error: cannot listen on 127.0.0.1:{a.port}: {e.strerror or e}", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{studio.port}/"
    print("CHIMERA3D_STUDIO " + json.dumps({"url": url, "token": studio.token, "pid": os.getpid(),
                                           "version": __version__}), flush=True)
    watcher = threading.Thread(target=studio.watch, name="studio-watch", daemon=True)
    watcher.start()

    def stop(*_):
        studio.stopping.set()
        threading.Thread(target=srv.shutdown, daemon=True).start()

    if a.parent_pipe:
        def wait_parent():
            try:                                    # os.read: no buffered-reader lock held at shutdown
                while os.read(0, 4096):
                    pass
            except OSError:
                pass
            stop()
        threading.Thread(target=wait_parent, name="studio-parent", daemon=True).start()
    try:
        signal.signal(signal.SIGTERM, stop)
    except ValueError:
        pass
    tidy_page = None
    print(f"Chimera3D Studio: {url}#token={studio.token}", file=sys.stderr, flush=True)   # (your own terminal)
    if not a.no_browser:
        tidy_page = _open_browser(url + "#token=" + studio.token)
    try:
        srv.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        studio.stopping.set()
        srv.server_close()
        studio.doc.shutdown()
        if tidy_page:
            tidy_page()
    return 0


def _more_files() -> None:
    """Apps start with 256 open files at most: raise that (the server, its pages and its file work share it)."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = 10240 if hard == resource.RLIM_INFINITY else min(hard, 10240)
        if soft != resource.RLIM_INFINITY and soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    except (ImportError, ValueError, OSError):
        pass


def _open_browser(url: str):
    """Opens the page without the address (and its token) ever going into a program's arguments, which other accounts
    can read. On a Mac without $BROWSER the address reaches the default browser through osascript's input. With
    $BROWSER set, if that fails, and on other systems, the browser opens a file only this user can read, which sends it
    on to the page. (main prints the address in every case.) Returns a tidy-up for that file (or None)."""
    if sys.platform == "darwin" and not os.environ.get("BROWSER"):
        try:
            if webbrowser.MacOSXOSAScript("default").open(url):     # (osascript reads the address on stdin)
                return None
        except Exception:  # noqa: BLE001 - then the file below
            pass
    try:
        folder = tempfile.mkdtemp(prefix="c3d-studio-", dir=os.path.expanduser("~"))
        page = os.path.join(folder, "open.html")
        fd = os.open(page, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write('<!DOCTYPE html><meta charset="utf-8"><title>Chimera3D Studio</title>'
                     f'<meta http-equiv="refresh" content="0;url={_html_attr(url)}">')
    except OSError:
        return None                                  # (the printed address works)

    def tidy():
        for p in (page, folder):
            try:
                os.remove(p) if p == page else os.rmdir(p)
            except OSError:
                pass

    # (a $BROWSER program may stay open until the browser quits: never hold up the server for it)
    threading.Thread(target=webbrowser.open, args=("file://" + page,), daemon=True).start()
    t = threading.Timer(30.0, tidy)
    t.daemon = True
    t.start()
    return tidy


def _html_attr(text: str) -> str:
    return text.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


if __name__ == "__main__":
    sys.exit(main())

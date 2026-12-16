"""The Chimera3D prompt (chimera3d/prompt.py) and the Mac app that opens it (tools/make_mac_app.py)."""
import importlib.util
import os
import plistlib
import shutil
import subprocess
import sys
import time

import pytest

from chimera3d import __version__
from chimera3d import prompt as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = P.command_names()


@pytest.mark.parametrize("line, want", [
    ("", ("nothing", None)),
    ("   # a note", ("nothing", None)),
    ("!", ("nothing", None)),
    ("exit", ("exit", None)),
    ("QUIT", ("exit", None)),
    ("version", ("c3d", ["version"])),
    ("c3d add cube", ("c3d", ["add", "cube"])),
    ("./c3d info", ("c3d", ["info"])),
    ("c3d", ("c3d", ["help"])),
    ('text "HELLO WORLD" --size 0.5', ("c3d", ["text", "HELLO WORLD", "--size", "0.5"])),
    ("color rock #ff0000", ("c3d", ["color", "rock", "#ff0000"])),
    ("add cube; render", ("c3d", ["do", "add cube; render"])),
    ('text "A; B"', ("c3d", ["text", "A; B"])),              # a ';' inside quotes is not a second command
    ("text Don't stop", ("c3d", ["do", "text Don't stop"])),  # (Chimera3D's own reading knows apostrophes)
    ("show cube", ("c3d", ["show", "cube"])),                # a command's name wins over the prompt's words
    ("see", ("see", [])),
    ("see out/x.png", ("see", ["out/x.png"])),
    ("cd", ("cd", "~")),
    ("cd /tmp", ("cd", "/tmp")),
    ("pwd", ("pwd", None)),
    ("!ls -la", ("shell", "ls -la")),
])
def test_plan(line, want):
    assert P.plan(line, NAMES) == want


def test_own_words_are_no_command_names():
    assert not set(P.OWN_WORDS) & NAMES


def _touch(path, when):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"x")
    os.utime(path, (when, when))


def test_newest_picture(tmp_path):
    data = str(tmp_path)
    now = time.time()
    assert P.newest_picture(data) is None
    _touch(os.path.join(data, "renders", "old.png"), now - 100)
    _touch(os.path.join(data, "out", "rock", "rock__preview.png"), now - 50)
    _touch(os.path.join(data, "out", "rock", "._rock__new.png"), now)             # macOS companions: skipped
    _touch(os.path.join(data, "out", "rock", "rock__mesh.glb"), now)              # not a picture
    _touch(os.path.join(data, "out", "a", "b", "c", "deep.png"), now)             # deeper than a job folder
    assert P.newest_picture(data) == os.path.join(data, "out", "rock", "rock__preview.png")
    _touch(os.path.join(data, "renders", "spin.gif"), now - 10)
    assert P.newest_picture(data) == os.path.join(data, "renders", "spin.gif")


def test_a_command_gets_ctrl_c_back():
    """The prompt ignores Ctrl-C while a command runs with a handler, not SIG_IGN, which a command would inherit
    (and then never stop)."""
    code = ("import signal, sys; "
            "sys.exit(0 if signal.getsignal(signal.SIGINT) is signal.default_int_handler else 3)")
    assert P._call([sys.executable, "-c", code]) == 0


def _fake_opener(folder):
    """An 'open' (and 'xdg-open') on the PATH that writes down what it was asked to open."""
    os.makedirs(folder, exist_ok=True)
    log = os.path.join(folder, "opened.txt")
    for name in ("open", "xdg-open"):
        path = os.path.join(folder, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(f'#!/bin/sh\necho "$*" >> "{log}"\n')
        os.chmod(path, 0o755)
    return log


@pytest.mark.skipif(os.name == "nt", reason="the fake opener is a shell script")
def test_piped_session(tmp_path, _isolated_data):
    home, fake = tmp_path / "home", tmp_path / "bin"
    home.mkdir()
    log = _fake_opener(str(fake))
    lines = ["version", "c3d add cube", "add cube; color cube hotpink; render", "see", "cd /", "pwd",
             "nosuchcommand", "exit", "version"]
    env = dict(os.environ, HOME=str(home), PATH=f"{fake}{os.pathsep}{os.environ.get('PATH', '')}",
               C3D_SCENE=str(tmp_path / "scene.c3d"), PYTHONPATH=ROOT, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-m", "chimera3d.prompt"], input="\n".join(lines) + "\n", text=True,
                       capture_output=True, env=env, cwd=str(tmp_path), timeout=120)
    out = r.stdout
    assert out.startswith(f"Chimera3D {__version__}: type commands"), out
    assert f"data folder: {_isolated_data}" in out
    assert out.count(f"Chimera3D {__version__}\n") == 1                 # 'version' once: nothing after 'exit' ran
    assert "added cube 'cube'" in out and "[2] color cube: #ff1493" in out
    render = os.path.join(str(_isolated_data), "renders", "scene_three-quarter.png")
    assert os.path.isfile(render)
    assert open(log, encoding="utf-8").read().split("\n")[0] == render
    assert f"opened {render}" in out
    assert "\n/\n" in out                                               # pwd after cd /
    assert "error: unknown command 'nosuchcommand'" in out
    assert r.returncode == 1                                            # (piped: the last command's status)
    assert not os.listdir(home)                                         # no history kept for piped lines


# ---------------------------------------------------------------------------------------------------------------
# tools/make_mac_app.py

def _mac_app():
    spec = importlib.util.spec_from_file_location("make_mac_app", os.path.join(ROOT, "tools", "make_mac_app.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_icon_draws():
    im = _mac_app().draw_icon(128)
    assert im.size == (128, 128) and im.mode == "RGBA"
    assert im.getpixel((0, 0))[3] == 0 and im.getpixel((64, 64))[3] == 255     # transparent corner, solid body


@pytest.mark.skipif(sys.platform != "darwin", reason="Chimera3D.app is a macOS app")
def test_mac_app(tmp_path, capsys):
    M = _mac_app()
    apps = tmp_path / "Apps"
    apps.mkdir()
    app = M.install(str(apps))
    assert app == str(apps / "Chimera3D.app")
    with open(os.path.join(app, "Contents", "Info.plist"), "rb") as fh:
        info = plistlib.load(fh)
    assert info["CFBundleIdentifier"] == M.BUNDLE_ID and info["CFBundleShortVersionString"] == __version__
    exe = os.path.join(app, "Contents", "MacOS", info["CFBundleExecutable"])
    res = os.path.join(app, "Contents", "Resources")
    command = os.path.join(res, "Chimera3D.command")
    assert os.access(exe, os.X_OK) and os.access(command, os.X_OK)
    assert open(os.path.join(res, "chimera3d_home.txt"), encoding="utf-8").read().strip() == ROOT
    with open(os.path.join(res, info["CFBundleIconFile"] + ".icns"), "rb") as fh:
        assert fh.read(4) == b"icns"
    assert subprocess.run(["plutil", "-lint", os.path.join(app, "Contents", "Info.plist")],
                          capture_output=True).returncode == 0

    # the app's program hands the Terminal script to Terminal, and nothing else
    log = _fake_opener(str(tmp_path / "bin"))
    subprocess.run([exe], env={"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin"}, check=True, timeout=30)
    assert open(log, encoding="utf-8").read().strip() == f"-a Terminal {command}"

    # the Terminal script runs the prompt from this folder, in the home folder
    home = tmp_path / "home"
    home.mkdir()
    env = dict(os.environ, HOME=str(home), PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([command], input="pwd\nversion\nexit\n", text=True, capture_output=True, env=env,
                       timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"\n{home}\nChimera3D {__version__}\n" in r.stdout

    # made again: replaced; a moved Chimera3D folder is named, not a traceback
    assert M.install(str(apps)) == app
    with open(os.path.join(res, "chimera3d_home.txt"), "w", encoding="utf-8") as fh:
        fh.write(str(tmp_path / "moved") + "\n")
    r = subprocess.run([command], input="", text=True, capture_output=True, env=env, timeout=60)
    assert r.returncode == 1 and f"its folder is not at {tmp_path / 'moved'} any more" in r.stdout

    # someone else's Chimera3D.app is never replaced
    shutil.rmtree(app)
    os.makedirs(os.path.join(app, "Contents"))
    with open(os.path.join(app, "Contents", "Info.plist"), "wb") as fh:
        plistlib.dump({"CFBundleIdentifier": "com.example.other"}, fh)
    with pytest.raises(SystemExit, match="was not made by this script"):
        M.install(str(apps))
    assert M.bundle_id(app) == "com.example.other"
    capsys.readouterr()


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("swiftc"), reason="the Studio app needs macOS and swiftc")
def test_studio_app(tmp_path, capsys):
    M = _mac_app()
    apps = tmp_path / "Apps"
    apps.mkdir()
    try:
        _check_studio_app(M, apps)
    finally:                                   # (macOS must never send chimera3d:// links or files to a test copy)
        for name in ("Chimera3D Studio.app", "Chimera3D.app"):
            subprocess.run([LSREGISTER, "-u", str(apps / name)], capture_output=True)
    capsys.readouterr()


LSREGISTER = ("/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/"
              "lsregister")


def _check_studio_app(M, apps):
    app = M.install(str(apps), which="studio")
    assert app == str(apps / "Chimera3D Studio.app")
    with open(os.path.join(app, "Contents", "Info.plist"), "rb") as fh:
        info = plistlib.load(fh)
    assert info["CFBundleIdentifier"] == M.STUDIO_ID and info["CFBundleShortVersionString"] == __version__
    assert info["CFBundleURLTypes"][0]["CFBundleURLSchemes"] == ["chimera3d"]
    utis = {u for d in info["CFBundleDocumentTypes"] for u in d["LSItemContentTypes"]}
    assert {"engineering.chimera.c3d", "org.khronos.glb", "public.polygon-file-format"} <= utis
    assert all(d["LSHandlerRank"] in ("Alternate", "Owner") for d in info["CFBundleDocumentTypes"])
    exe = os.path.join(app, "Contents", "MacOS", info["CFBundleExecutable"])
    with open(exe, "rb") as fh:
        assert fh.read(4) in (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe")          # a Mach-O program
    r = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and "Chimera3D Studio" in r.stdout
    res = os.path.join(app, "Contents", "Resources")
    assert open(os.path.join(res, "chimera3d_home.txt"), encoding="utf-8").read().strip() == ROOT
    with open(os.path.join(res, info["CFBundleIconFile"] + ".icns"), "rb") as fh:
        assert fh.read(4) == b"icns"
    assert subprocess.run(["codesign", "--verify", "--strict", app], capture_output=True).returncode == 0
    assert subprocess.run(["plutil", "-lint", os.path.join(app, "Contents", "Info.plist")],
                          capture_output=True).returncode == 0
    # made again: replaced; the prompt app beside it is a different app and is left alone
    prompt = M.install(str(apps), which="prompt")
    assert M.install(str(apps), which="studio") == app and os.path.isdir(prompt)
    assert M.bundle_id(prompt) == M.BUNDLE_ID and M.bundle_id(app) == M.STUDIO_ID


def test_dry_run_names_both_apps(capsys):
    M = _mac_app()
    assert M.main(["--dry-run", "--to", "/Applications"]) == 0
    out = capsys.readouterr().out
    assert "/Applications/Chimera3D.app" in out and "/Applications/Chimera3D Studio.app" in out


def test_studio_icon_draws():
    im = _mac_app().draw_icon(128, "studio")
    assert im.size == (128, 128) and im.getpixel((64, 64))[3] == 255


def test_icon_selects_all_three_blocks_round_the_axes():
    """Chimera3D's icon: all three blocks selected in the Studio's orange, with x/y/z arrows at their centre where
    the Studio's icon (one block selected) keeps its blue point."""
    M = _mac_app()

    def near(im, colour, tol):                       # pixels within tol of colour on every channel
        b = im.convert("RGB").tobytes()
        return sum(1 for i in range(0, len(b), 3) if all(abs(b[i + j] - colour[j]) <= tol for j in range(3)))

    icon, studio = M.draw_icon(256), M.draw_icon(256, "studio")
    assert all(near(icon, c, 40) > 20 for c in M.AXES)
    assert near(icon, M.SELECTED, 40) > 2 * near(studio, M.SELECTED, 40)        # three outlines, not one
    assert near(icon, M.BLUE, 25) * 4 < near(studio, M.BLUE, 25)                # no blue point

"""The Chimera3D prompt: type Chimera3D commands one after another, without 'c3d' in front.

    python -m chimera3d.prompt          (Chimera3D.app opens this in Terminal: tools/make_mac_app.py)

Every line runs as `c3d <line>` would, in a process of its own, so a command that fails, or that Ctrl-C stops,
never takes the prompt down; a line with ';' runs as `c3d do "<line>"`. 'c3d' or './c3d' in front of a line
(copied from a guide) is dropped. The prompt's own words, used only when no Chimera3D command has the name:

    exit, quit (or Ctrl-D)   leave
    see [file]               open the newest picture Chimera3D made (render, views, turntable, preview sheets)
    cd [folder], pwd         the folder that relative file names are read from and written to
    !<command>               run a shell command

At a terminal the prompt keeps a history (up and down arrows) in ~/.chimera3d/history and completes command
names and file names with Tab. Lines piped in run one after another, with no prompt and no history.
"""
from __future__ import annotations

import glob
import os
import shlex
import shutil
import signal
import subprocess
import sys
from typing import Any, Iterable, List, Optional, Set, Tuple

from . import __version__, config

PROMPT = "c3d> "
OWN_WORDS = ("exit", "quit", "see", "cd", "pwd")
PICTURES = (".png", ".jpg", ".jpeg", ".webp", ".gif")
APP_COLUMNS = 100              # the cheat sheet's widest line is under 100 characters


def history_path() -> str:
    return os.path.join(os.path.expanduser("~"), ".chimera3d", "history")


def command_names() -> Set[str]:
    """Every command name and alias (lower case)."""
    from . import registry
    from .cli import load_commands
    load_commands()
    return {n.lower() for n in list(registry.COMMANDS) + list(registry.ALIASES)}


def plan(line: str, names: Set[str]) -> Tuple[str, Any]:
    """What a typed line does: ('nothing', None), ('exit', None), ('shell', text), ('see', [file]),
    ('cd', folder), ('pwd', None) or ('c3d', argv)."""
    from .registry import split_script
    s = line.strip()
    if not s or s.startswith("#"):
        return "nothing", None
    if s.startswith("!"):
        return ("shell", s[1:].strip()) if s[1:].strip() else ("nothing", None)
    for pre in ("c3d", "./c3d"):
        if s == pre:
            return "c3d", ["help"]                  # (what 'c3d' alone prints)
        if s.startswith(pre + " "):
            s = s[len(pre):].strip()
            break
    if not s:
        return "nothing", None
    word = s.split(None, 1)[0].lower()
    if word in ("exit", "quit") and word not in names:
        return "exit", None
    if len(split_script(s)) > 1:                    # 'add cube; render' (Chimera3D's own reading of ';')
        return "c3d", ["do", s]
    try:
        argv = shlex.split(s)
    except ValueError:                              # an open quote or a lone apostrophe ("text Don't stop"):
        return "c3d", ["do", s]                     # Chimera3D's own reading, which knows apostrophes
    if not argv:
        return "nothing", None
    if word not in names:
        if word == "see":
            return "see", argv[1:]
        if word == "cd":
            return "cd", argv[1] if len(argv) > 1 else "~"
        if word == "pwd":
            return "pwd", None
    return "c3d", argv


def _walk(root: str, depth: int) -> Iterable[str]:
    """Files under root, at most `depth` folders down (1: root's own files)."""
    try:
        entries = list(os.scandir(root))
    except OSError:
        return
    for e in entries:
        if e.name.startswith("."):                  # (also macOS '._' companions on the SSD)
            continue
        try:
            if e.is_file():
                yield e.path
            elif depth > 1 and e.is_dir():
                yield from _walk(e.path, depth - 1)
        except OSError:
            continue


def newest_picture(data: str) -> Optional[str]:
    """The newest picture in <data>/renders (render, views, turntable, animate) or <data>/out/<job>/ (recipes and
    their preview sheets), or None."""
    best: Optional[Tuple[float, str]] = None
    for root, depth in ((os.path.join(data, "renders"), 2), (os.path.join(data, "out"), 2)):
        for path in _walk(root, depth):
            if not path.lower().endswith(PICTURES):
                continue
            try:
                when = os.path.getmtime(path)
            except OSError:
                continue
            if best is None or when > best[0]:
                best = (when, path)
    return best[1] if best else None


def _call(cmd: Any, **kw: Any) -> int:
    """Run a command to the end. Ctrl-C reaches it (it stops) but not the prompt."""
    old = signal.signal(signal.SIGINT, lambda *_: None)   # (a handler, not SIG_IGN: the command must not inherit it)
    try:
        return subprocess.call(cmd, **kw)
    except OSError as e:
        print(f"error: {e.strerror or e}")
        return 1
    finally:
        signal.signal(signal.SIGINT, old)


def run_c3d(argv: List[str]) -> int:
    env = dict(os.environ)
    parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    if config.PROJECT_DIR not in parts:
        env["PYTHONPATH"] = os.pathsep.join([config.PROJECT_DIR] + parts)
    return _call([sys.executable, "-m", "chimera3d", *argv], env=env)


def open_file(path: str) -> int:
    if sys.platform == "darwin":
        return _call(["open", path])
    if os.name == "nt":
        os.startfile(path)                          # type: ignore[attr-defined]  # noqa: S606
        return 0
    return _call(["xdg-open", path])


def see(args: List[str]) -> None:
    if args:
        path = os.path.abspath(os.path.expanduser(" ".join(args)))
        if not os.path.exists(path):
            print(f"error: no file {path}")
            return
    else:
        try:
            data = config.data_dir()
        except config.DataDirError as e:
            print(f"error: {e}")
            return
        path = newest_picture(data)
        if path is None:
            print("no pictures yet: 'render' makes one (or 'views', 'turntable', a recipe)")
            return
    if open_file(path) == 0:
        print(f"opened {path}")


def change_folder(folder: str) -> None:
    path = os.path.abspath(os.path.expanduser(folder))
    try:
        os.chdir(path)
    except OSError as e:
        print(f"error: cannot go to {path}: {e.strerror or e}")
        return
    print(os.getcwd())


def banner() -> str:
    lines = [f"Chimera3D {__version__}: type commands without 'c3d' in front. 'help' lists all "
             f"{_count_commands()}, 'help <command>' shows one, 'exit' leaves."]
    problem = config.data_dir_problem()
    if problem:
        lines.append(f"data folder: {problem}")
    else:
        lines.append(f"data folder: {config.data_dir()}")
        try:
            from .cli import default_scene_path
            lines.append(f"scene: {default_scene_path()} (saved after every command; 'undo' goes back)")
        except Exception:  # noqa: BLE001  (the banner never stops the prompt)
            pass
    lines.append('try: add cube; color cube hotpink; render   then: see   or: agent "make a neon logo that says DROP"')
    lines.append("also: see [file] opens the newest picture, cd <folder>, !<shell command>")
    return "\n".join(lines)


def _count_commands() -> int:
    from . import registry
    return len(registry.COMMANDS)


def _readline(names: Set[str]) -> Any:
    """Arrow-key history kept in ~/.chimera3d/history and Tab completion, or None (no readline)."""
    try:
        import readline
    except ImportError:
        return None
    path = history_path()
    try:
        if os.path.exists(path):
            readline.read_history_file(path)
    except OSError:
        pass
    readline.set_history_length(1000)
    words = sorted(names | set(OWN_WORDS))

    def complete(text: str, state: int) -> Optional[str]:
        try:
            before = readline.get_line_buffer()[:readline.get_begidx()]
            if not before.strip() or before.strip() in ("c3d", "./c3d"):
                options = [w + " " for w in words if w.startswith(text.lower())]
            else:                                   # later words: files and folders
                base = os.path.expanduser(text)
                options = [text + p[len(base):] + ("/" if os.path.isdir(p) else " ")
                           for p in sorted(glob.glob(glob.escape(base) + "*"))]
            return options[state] if state < len(options) else None
        except Exception:  # noqa: BLE001  (a completer that raises is silently dropped by readline)
            return None

    readline.set_completer_delims(" \t\n;")
    readline.set_completer(complete)
    if "libedit" in (readline.__doc__ or ""):       # (macOS Pythons)
        readline.parse_and_bind("bind ^I rl_complete")
    else:
        readline.parse_and_bind("tab: complete")
    return readline


def _save_history(rl: Any) -> None:
    if rl is None:
        return
    path = history_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        rl.write_history_file(path)
    except OSError:
        pass


def _app_window() -> None:
    """In Chimera3D.app's Terminal window: name it, make it wide enough for the cheat sheet, clear it."""
    out = sys.stdout
    cols, rows = shutil.get_terminal_size((80, 24))
    out.write("\033]0;Chimera3D\007")
    if cols < APP_COLUMNS:
        out.write(f"\033[8;{max(rows, 30)};{APP_COLUMNS}t")
    out.write("\033[H\033[2J\033[3J")
    out.flush()


def main(argv: Optional[List[str]] = None) -> int:
    """--app: started by Chimera3D.app (from the Chimera3D folder): work from the home folder, in a window
    named Chimera3D that is wide enough for the cheat sheet."""
    args = list(sys.argv[1:] if argv is None else argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)  # (the prompt's lines stay in order with the commands' output)
    interactive = sys.stdin.isatty()
    names = command_names()
    if "--app" in args:
        try:
            os.chdir(os.path.expanduser("~"))
        except OSError:
            pass
        if interactive and sys.stdout.isatty():
            _app_window()
    rl = _readline(names) if interactive else None
    print(banner())
    status = 0                                      # (piped lines: the last command's exit status, as sh does)
    while True:
        try:
            line = input(PROMPT if interactive else "")
        except EOFError:
            if interactive:
                print()
            return 0 if interactive else status
        except KeyboardInterrupt:                   # Ctrl-C at the prompt: a fresh line, as in a shell
            print()
            continue
        kind, value = plan(line, names)
        if kind == "nothing":
            continue
        if kind == "exit":
            _save_history(rl)
            return 0 if interactive else status
        if kind == "shell":
            status = _call(value, shell=True)
        elif kind == "see":
            see(value)
        elif kind == "cd":
            change_folder(value)
        elif kind == "pwd":
            print(os.getcwd())
        else:
            status = run_c3d(value)
        _save_history(rl)


if __name__ == "__main__":
    sys.exit(main())

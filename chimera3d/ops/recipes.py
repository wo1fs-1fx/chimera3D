"""Recipes: pre-made jobs built from commands.

    c3d recipes                              one line per recipe
    c3d recipes mixxer-ready                 its options and what it runs
    c3d recipe mixxer-ready rock.glb         run it: values in order ...
    c3d recipe logo DROP style=neon          ... or key=value (or --style neon)

The recipe command's values are a 'rest' arg: every word after the recipe's name reaches the recipe as
typed (a quoted path with spaces stays one value, --key value is the recipe's option, not the command's).

A recipe is a ``.c3d`` script (commands with ``{param}`` placeholders) or, when it needs logic, a
``.py`` module with ``run(r, p)``. Both start with the same header::

    # fix: repair a broken mesh, then export it
    # param: file  model file (.glb .obj .ply .stl) or a mesh in the scene
    # param: holes=100  biggest hole to fill, in edges (0 = any size)
    # param: look=chrome|neon|gold  a choice: the first is the default
    # example: recipe fix broken.obj

Built-in recipes live in chimera3d/recipes/; your own ``.c3d`` recipes can go in ``<data>/recipes/``
or a folder named in the env CHIMERA3D_RECIPES (a built-in name wins).

Placeholders the runner fills in besides the params:

* ``{obj}``: the objects a ``file`` param names: an object in the scene, or the objects imported from
  that file. A line with ``{obj}`` runs once per object. ``file`` left out = the scene's only object;
  ``file=all`` (when the recipe's default is all) = the whole scene, and ``{obj}`` is empty.
* ``{slug}``: the object's name as a file name (lower case, a-z 0-9 _ -).
* ``{name}``: a ``name`` param left at auto: a free object name made from the image or file name.
* ``{out}``: an ``out`` param left at auto: the data folder's out/ (made if missing).

The steps run in the current scene as one batch. A failing step stops the recipe and leaves the
scene as it was before it (files already written stay; the error lists them).
"""
from __future__ import annotations

import difflib
import importlib.util
import os
import re
import shlex
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..registry import (Arg, C3DError, Result, command, lookup, number, split_line, split_script)
from ..scene import GEOMETRY_KINDS

BUILTIN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "recipes")
ALL_WORDS = ("all", "*", "everything", "scene")
AUTO_WORDS = ("auto", "default", "")
MODEL_EXTS = (".glb", ".gltf", ".obj", ".ply", ".stl", ".splat", ".spz", ".c3d")
STEP_LINE_MAX = 118

_HEAD_RE = re.compile(r"^#\s*([a-z0-9][a-z0-9_-]*)\s*:\s*(.+?)\s*$", re.I)
_PARAM_RE = re.compile(r"^#\s*param\s*:\s*([a-z_][a-z0-9_]*)(?:=(\S*))?\s*(.*?)\s*$", re.I)
_EXAMPLE_RE = re.compile(r"^#\s*example\s*:\s*(.+?)\s*$", re.I)
_PLACE_RE = re.compile(r"\{([a-z_][a-z0-9_]*)\}")


# --------------------------------------------------------------------------
# recipe files
# --------------------------------------------------------------------------

@dataclass
class Param:
    name: str
    default: Optional[str]                 # None = must be given
    help: str = ""
    choices: List[str] = field(default_factory=list)

    @property
    def required(self) -> bool:
        return self.default is None

    @property
    def kind(self) -> str:
        """file (a model or an object), image, text (takes several words), out (a folder), name, choice,
        number or str."""
        if self.choices:
            return "choice"
        if self.name in ("file", "image", "text", "out", "name"):
            return self.name
        if self.default not in (None, "") and _is_number(self.default):
            return "number"
        return "str"

    def usage(self) -> str:
        if self.required:
            return f"<{self.name}>"
        if self.choices:
            return f"[{self.name}={'|'.join(self.choices)}]"
        return f"[{self.name}={self.default}]"


@dataclass
class Recipe:
    name: str
    summary: str
    params: List[Param]
    example: str
    path: str
    kind: str                               # 'c3d' or 'py'
    body: str = ""                          # .c3d: the script after the header

    def usage(self) -> str:
        return " ".join([self.name] + [p.usage() for p in self.params])

    def param(self, name: str) -> Optional[Param]:
        for p in self.params:
            if p.name == name:
                return p
        return None


def _is_number(tok: Any) -> bool:
    try:
        number(str(tok), "float")
        return True
    except (ValueError, OverflowError):
        return False


def parse_header(text: str, path: str, kind: str) -> Recipe:
    """The '# name: summary', '# param: ...' and '# example: ...' lines at the top of a recipe file."""
    name = summary = example = ""
    params: List[Param] = []
    body: List[str] = []
    in_head = True
    for raw in text.splitlines():
        line = raw.strip()
        if in_head and (not line or line.startswith("#")):
            if not line:
                continue
            m = _PARAM_RE.match(line)
            if m:
                pname, default, hlp = m.group(1).lower(), m.group(2), m.group(3)
                choices: List[str] = []
                if default is not None and "|" in default:
                    choices = [c for c in default.split("|") if c]
                    default = choices[0] if choices else ""
                params.append(Param(pname, default, hlp, choices))
                continue
            m = _EXAMPLE_RE.match(line)
            if m:
                example = m.group(1)
                continue
            m = _HEAD_RE.match(line)
            if m and not name:
                name, summary = m.group(1).lower(), m.group(2)
            continue
        in_head = False
        body.append(raw)
    if not name:
        name = os.path.splitext(os.path.basename(path))[0].replace("_", "-").lower()
    return Recipe(name=name, summary=summary or "(no summary)", params=params, example=example, path=path,
                  kind=kind, body="\n".join(body) if kind == "c3d" else "")


def recipe_dirs() -> List[Tuple[str, bool]]:
    """(folder, built in) in search order: the built-ins, then <data>/recipes, then $CHIMERA3D_RECIPES."""
    out = [(BUILTIN_DIR, True)]
    try:
        from .. import config
        d = os.path.join(config.data_dir(), "recipes")
        if os.path.isdir(d):
            out.append((d, False))
    except OSError:
        pass
    for d in (os.environ.get("CHIMERA3D_RECIPES") or "").split(os.pathsep):
        if d and os.path.isdir(os.path.expanduser(d)):
            out.append((os.path.expanduser(d), False))
    return out


def load_recipes() -> Dict[str, Recipe]:
    """Every recipe by name (the first found wins: built-ins first). Your own folders may hold .c3d recipes
    only (a .py recipe runs code, so only the built-in folder's are loaded)."""
    found: Dict[str, Recipe] = {}
    for folder, builtin in recipe_dirs():
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            continue
        for f in names:
            if f.startswith(("_", ".")):
                continue
            ext = os.path.splitext(f)[1].lower()
            if ext not in (".c3d", ".py") or (ext == ".py" and not builtin):
                continue
            path = os.path.join(folder, f)
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    text = fh.read()
            except (OSError, UnicodeDecodeError):
                continue
            if ext == ".c3d" and text[:2] == "PK":            # a saved scene (zip), not a recipe script
                continue
            r = parse_header(text, path, ext[1:])
            found.setdefault(r.name, r)
    return found


def get_recipe(name: str) -> Recipe:
    allr = load_recipes()
    key = str(name or "").strip().lower().replace("_", "-")
    if key.endswith((".c3d", ".py")):
        key = os.path.splitext(key)[0]
    if key in allr:
        return allr[key]
    close = difflib.get_close_matches(key, list(allr), n=3, cutoff=0.5)
    hint = f" did you mean {' or '.join(close)}?" if close else ""
    raise C3DError(f"no recipe named '{name}'.{hint} recipes: {', '.join(sorted(allr))}")


# --------------------------------------------------------------------------
# values -> params
# --------------------------------------------------------------------------

_OPTION_RE = re.compile(r"^(?:--[A-Za-z_]|-{0,2}[A-Za-z_][A-Za-z0-9_-]*=)")


_FILE_EXTS = MODEL_EXTS + (".png", ".jpg", ".jpeg", ".webp", ".gif", ".json", ".txt")
_COMPLETE_EXTS = (".png", ".jpg", ".jpeg", ".webp") + MODEL_EXTS     # tried after a name typed without one


def _own_value(tok: str) -> bool:
    """A word that is a value of its own, never a piece of an out= folder: a file or folder here, or a file name."""
    return os.path.exists(os.path.expanduser(tok)) or os.path.splitext(tok)[1].lower() in _FILE_EXTS


def _path_of(tok: str) -> str:
    """The path a word names: 'out=~/jobs' -> /Users/me/jobs."""
    return os.path.expanduser(tok.split("=", 1)[1] if re.match(r"^[a-z_]+=", tok) else tok)


def _exists(path: str) -> bool:
    """A file or folder at path, or (typed without an extension) a photo or model file with one of the
    extensions the recipes try: 'ph sp/cat' -> 'ph sp/cat.png'. The default test of bind()."""
    if os.path.exists(path):
        return True
    return not os.path.splitext(path)[1] and any(os.path.isfile(path + e) for e in _COMPLETE_EXTS)


def findable(session) -> Callable[[str], bool]:
    """bind()'s test for a run in a session: what _exists finds, or what the file commands would find (the
    scene's folder and out/ too, any case, an extension completed)."""
    def found(path: str) -> bool:
        if _exists(path):
            return True
        from .file_ops import find_input
        try:
            find_input(path, session, kind="any")
            return True
        except (C3DError, OSError, ValueError):
            return False
    return found


def _regroup_paths(toks: List[str], found: Callable[[str], bool] = _exists) -> List[str]:
    """Words typed without quotes ('c3d do "recipe photo-points /Volumes/Extreme SSD/cat"') arrive as several
    words. Words that only together name an existing file or folder (found(); a photo or model typed without
    its extension counts) are joined again; so are the words of an absolute out= folder up to the next option
    or the end (a new folder, maybe in new folders), but never a word that is a file of its own (cat.jpg). An
    option (detail=draft, --style) is never taken into a path, and a first word that is a path by itself
    stays alone unless the joined words name an existing one. (A quoted value is one word already: the
    recipe command's values are a 'rest' arg.)"""
    out: List[str] = []
    i = 0
    while i < len(toks):
        best = None
        stop = next((k for k in range(i + 1, len(toks)) if _OPTION_RE.match(toks[k])), len(toks))
        for j in range(min(stop, i + 8), i + 1, -1):
            cand = " ".join(toks[i:j])
            p = _path_of(cand)
            if found(p) or (cand.startswith("out=") and os.path.isabs(p)
                            and not any(_own_value(t) for t in toks[i + 1:j])
                            and (j == stop or os.path.isdir(os.path.dirname(p)))):
                best = j
                break
        if best is not None:
            whole = " ".join(toks[i:best])
            if found(_path_of(whole)) or not found(_path_of(toks[i])):
                out.append(whole)
                i = best
                continue
        out.append(toks[i])
        i += 1
    return out


def bind(recipe: Recipe, values: Optional[str] = None, given: Optional[Dict[str, Any]] = None,
         found: Optional[Callable[[str], bool]] = None) -> Tuple[Dict[str, str], List[str]]:
    """Values typed after the recipe's name -> {param: text}, notes.

    key=value (or --key value) sets a param by name (a near-miss key is read as the closest one, with a note);
    other words fill the params in order, leniently: a word that is exactly a choice of a choice param goes
    there, a number skips a name slot to the next number param, a colour word after the words of a text param
    goes to 'color', and a text param takes every word left from its place on. found(path) tells which
    unquoted words together name a file (default: _exists, relative to the current folder)."""
    params = {p.name: p for p in recipe.params}
    out: Dict[str, str] = {}
    notes: List[str] = []

    def key_of(k: str) -> str:
        k = k.strip().lower().lstrip("-").replace("-", "_")
        if k in params:
            return k
        close = difflib.get_close_matches(k, list(params), n=1, cutoff=0.6)
        if close:
            notes.append(f"read '{k}' as '{close[0]}'")
            return close[0]
        opts = ", ".join(params) or "none"
        raise C3DError(f"recipe {recipe.name}: no option '{k}'. its options: {opts}. example: "
                       f"{recipe.example or 'recipe ' + recipe.usage()}")

    for k, v in (given or {}).items():
        if v is None or str(v).strip() == "":
            continue
        out[key_of(str(k))] = str(v)
    toks = split_line(values) if values and str(values).strip() else []
    toks = _regroup_paths(toks, found or _exists)
    loose: List[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        m = re.match(r"^-{0,2}([A-Za-z_][A-Za-z0-9_-]*)=(.*)$", t)
        key = None
        if m and (len(m.group(1)) > 1 or m.group(1).lower() in params):    # (a one-letter 'E=MC2' is words)
            key = key_of(m.group(1))
            out[key] = m.group(2)
            i += 1
        elif t.startswith("--") and len(t) > 2:
            if i + 1 >= len(toks):
                raise C3DError(f"recipe {recipe.name}: {t} needs a value, like {key_of(t[2:])}=...")
            key = key_of(t[2:])
            out[key] = toks[i + 1]
            i += 2
        if key is not None:
            inner = re.match(r"^-{0,2}([A-Za-z_][A-Za-z0-9_-]*)=(.*)$", out[key])
            k2 = inner.group(1).lower().replace("-", "_") if inner else ""
            if k2 in params and k2 != key:                       # 'mb=target=mixxer': the option inside is meant
                notes.append(f"read '{key}={out[key]}' as {k2}={inner.group(2)}")
                del out[key]
                key = k2
                out[key] = inner.group(2)
            if i < len(toks) and _is_number(out[key]):           # 'mb=2 MB', '--tris 1500 triangles'
                after = _after_number(params[key], out[key], toks[i])
                if after is not None:
                    out[key] = after
                    i += 1
            continue
        loose.append(t)
        i += 1

    decl = [p.name for p in recipe.params]
    text_param = next((p for p in recipe.params if p.kind == "text" and p.name not in out), None)

    # a loose word that is one of a choice param's values goes there wherever it stands ('logo DROP neon');
    # when several name the same param, the last one does (the earlier ones are words)
    choice_at: Dict[int, Param] = {}
    seen: Dict[str, int] = {}
    for idx, t in enumerate(loose):
        low = t.strip().lower()
        hit = next((p for p in recipe.params if p.name not in out and p.kind == "choice"
                    and low in [c.lower() for c in p.choices]), None)
        if hit is not None:
            if hit.name in seen:
                del choice_at[seen[hit.name]]
            seen[hit.name] = idx
            choice_at[idx] = hit

    def place(choices: Dict[int, Param]) -> Tuple[Dict[str, str], List[str]]:
        got = dict(out)
        words: List[str] = []
        last: Optional[Param] = None                 # the param the word before went to, when it was a number
        for idx, t in enumerate(loose):
            if last is not None:
                prev, last = last, None
                after = _after_number(prev, got[prev.name], t)
                if after is not None:                # '2 mb', '128 bpm', '1500 tris': that number's unit or name
                    got[prev.name] = after
                    continue
            low = t.strip().lower()
            hit = choices.get(idx)
            if hit is not None:
                got[hit.name] = next(c for c in hit.choices if c.lower() == low)
                continue
            free = [p for p in recipe.params if p.name not in got and p is not text_param]
            nxt = free[0] if free else None
            color = next((p for p in free if p.name == "color"), None)
            if text_param is not None and words and color is not None and _color_word(t):
                got[color.name] = t                  # 'logo HELLO red': the words, then a colour
                continue
            text_next = text_param is not None and (nxt is None or decl.index(text_param.name) < decl.index(nxt.name))
            if text_next or (nxt is None and text_param is not None):
                words.append(t)                      # the words: every loose word from here on
                continue
            if nxt is None:
                raise C3DError(f"recipe {recipe.name}: too many values ('{t}'). usage: recipe {recipe.usage()}")
            dest = nxt
            if _is_number(t) and nxt.kind != "number":
                num = next((p for p in free if p.kind == "number"), None)
                if num is not None:                  # 'showcase 128': skips the move's slot for bpm
                    dest = num
            got[dest.name] = t
            if _is_number(t):
                last = dest
        return got, words

    got, text_words = place(choice_at)
    if text_param is not None and text_param.required and not text_words and choice_at:
        first = min(choice_at)                       # 'recipe logo GOLD': the only word is the text
        got, text_words = place({k: v for k, v in choice_at.items() if k != first})
    out = got
    if text_param is not None and text_words:
        out[text_param.name] = " ".join(text_words)

    for p in recipe.params:
        if p.name in out:
            v = out[p.name]
            if p.choices:
                low = v.strip().lower()
                exact = [c for c in p.choices if c.lower() == low]
                if exact:
                    out[p.name] = exact[0]
                else:
                    close = difflib.get_close_matches(low, [c.lower() for c in p.choices], n=1, cutoff=0.5)
                    if not close:
                        raise C3DError(f"recipe {recipe.name}: {p.name} '{v}' is not one of "
                                       f"{', '.join(p.choices)}. example: recipe {recipe.name} ... "
                                       f"{p.name}={p.choices[0]}")
                    out[p.name] = next(c for c in p.choices if c.lower() == close[0])
                    notes.append(f"read '{v}' as '{out[p.name]}'")
            continue
        if p.required and p.kind != "file":
            ex = recipe.example or f"recipe {recipe.usage()}"
            raise C3DError(f"recipe {recipe.name} needs <{p.name}> ({p.help}). example: {ex}")
        out[p.name] = "" if p.default is None else p.default
    return out, notes


# Words that name what a number counts ('1500 tris', '2 mb'): they add nothing to it. Size units the
# recipes read themselves ('500 kb' for mb) join it.
_NAME_WORDS = {
    "tris": ("tri", "tris", "triangle", "triangles", "face", "faces", "poly", "polys", "polygon", "polygons"),
    "mb": ("mb", "mib", "meg", "megs", "megabyte", "megabytes"),
    "verts": ("vert", "verts", "vertex", "vertices"),
    "holes": ("edge", "edges", "hole", "holes"),
    "points": ("point", "points", "pts"),
    "splats": ("splat", "splats"),
    "bars": ("bar", "bars"),
}
_JOIN_UNITS = {"mb": ("kb", "kib", "gb", "gib")}


def _after_number(p: Param, value: str, word: str) -> Optional[str]:
    """A word typed right after the number for param p: that number again when the word only names it or its
    unit ('1500 tris', '8 bars', '2 mb'), joined with a unit the number can carry ('2 m' -> 2m, '128 bpm',
    '500 kb' for mb); None when the word is a value of its own."""
    from ..registry import UNIT_WORDS
    w = str(word).strip().lower()
    if not w or not _is_number(value):
        return None
    names = {p.name, p.name.rstrip("s"), p.name + "s"} | set(_NAME_WORDS.get(p.name, ()))
    if w in names:
        return value
    if w in _JOIN_UNITS.get(p.name, ()):
        return value + w
    if UNIT_WORDS.get(w) not in (None, "k", "x") and _is_number(value + w):
        return value + w
    return None


def _color_word(tok: str) -> bool:
    from ..registry import _color_word as cw
    try:
        return bool(cw(tok))
    except Exception:  # noqa: BLE001 - a guess only
        return False


# --------------------------------------------------------------------------
# running
# --------------------------------------------------------------------------

class StepFailed(C3DError):
    def __init__(self, n: int, line: str, error: str):
        super().__init__(error)
        self.n, self.line, self.error = n, line, error


def q(v: Any) -> str:
    """A value quoted for a command line (an empty value stays empty)."""
    s = str(v)
    return shlex.quote(s) if s else ""


def slug(name: str) -> str:
    """An object name as a file name stem: what export uses (lower case a-z 0-9 _ -)."""
    from ..io import convert as cv
    return cv.slugify(name)


def photo_name(path: str) -> str:
    """The object name the photo command gives an image (its file name: letters, digits, _ and -)."""
    from ..io import convert as cv
    base = os.path.splitext(os.path.basename(str(path)))[0]
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", base.strip()).strip("_-")[:48] or "photo"
    return cv.safe_name(s, "photo")


class Runner:
    """What a recipe runs with: steps go through the session (one batch, saved once at the end)."""

    def __init__(self, session, recipe: Recipe, params: Dict[str, str]):
        self.session = session
        self.recipe = recipe
        self.p = params
        self.steps: List[Tuple[str, Result]] = []
        self.files: List[str] = []
        self.extra: List[str] = []                # lines added after the numbered steps
        self.made: List[str] = []                 # folders it made (their macOS '._' companions go too)
        self.changed = False
        self.t0 = time.time()

    @property
    def scene(self):
        return self.session.scene

    # ---- running commands
    def run(self, line: str) -> Result:
        """Run one command line in the session; a failure stops the recipe (StepFailed). A session that runs
        an agent has an 'agent_guard' (line -> why it may not run, or None): a recipe step obeys it too, so a
        recipe cannot start a download or another agent from inside the agent."""
        n = len(self.steps) + 1
        guard = getattr(self.session, "agent_guard", None)
        why = guard(line) if callable(guard) else None
        if why:
            raise StepFailed(n, line, why)
        try:
            res = self.session.run_line(line)
        except C3DError as e:
            raise StepFailed(n, line, str(e)) from None
        self.steps.append((line, res))
        for f in res.files or []:
            self.add_file(f)
        toks = split_line(line)
        cmd = lookup(toks[0]) if toks else None
        if (res.changed if res.changed is not None else bool(cmd and cmd.mutates)):
            self.changed = True
        return res

    def add_file(self, path: str) -> None:
        path = os.path.abspath(path)
        if path not in self.files:
            self.files.append(path)

    def note(self, text: str) -> None:
        self.extra.append(text)

    # ---- helpers for .py recipes
    def out_dir(self, sub: str = "") -> str:
        """The 'out' param as a folder (auto = the data folder's out/, plus sub), made if missing."""
        from .. import config
        v = str(self.p.get("out") or "").strip()
        if v.lower() in AUTO_WORDS:
            d = os.path.join(config.out_dir(), sub) if sub else config.out_dir()
        else:
            d = os.path.abspath(os.path.expanduser(v))
        if os.path.exists(d) and not os.path.isdir(d):
            raise C3DError(f"recipe {self.recipe.name}: out={v} is a file. give a folder: out=~/Desktop/job")
        new, up = [], d
        while up and not os.path.exists(up) and os.path.dirname(up) != up:
            new.append(up)
            up = os.path.dirname(up)
        try:
            os.makedirs(d, exist_ok=True)
            self.made += [x for x in reversed(new) if x not in self.made]
        except OSError as e:
            raise C3DError(f"recipe {self.recipe.name}: cannot make the folder {d} ({e.strerror or e}). "
                           f"give another: out=~/Desktop/job")
        return d

    def free_name(self, base: str) -> str:
        return self.scene.unique_name(base)

    def image(self, value: str) -> str:
        """An image path, found the way the photo command finds pictures (cwd, the scene's folder, out/; any
        case; 'cat' -> cat.png, cat.jpg, cat.jpeg, cat.webp)."""
        from .file_ops import find_input, used_note
        v = str(value or "").strip()
        if not v:
            raise C3DError(f"recipe {self.recipe.name} needs a photo. example: {self.recipe.example}")
        try:
            path = find_input(v, self.session, kind="picture")
        except C3DError as e:
            raise C3DError(f"recipe {self.recipe.name}: {e}") from None
        note = used_note(v, path)
        if note and note not in self.extra:
            self.note(note)
        return path

    def models(self, value: str, kinds: Sequence[str] = GEOMETRY_KINDS, allow_all: bool = False) -> List[str]:
        """A 'file' value -> object names: an object in the scene; a model file (imported now); left out: the
        scene's only object of these kinds; 'all' (allow_all): [] = the whole scene."""
        sc = self.scene
        v = str(value or "").strip()
        geo = [o for o in sc.objects.values() if o.kind in kinds]
        ex = self.recipe.example or f"recipe {self.recipe.usage()}"
        if allow_all and v.lower() in ALL_WORDS + ("",):
            return []
        if not v:
            if len(geo) == 1:
                return [geo[0].name]
            if not geo:
                raise C3DError(f"recipe {self.recipe.name} needs a model file. example: {ex}")
            raise C3DError(f"recipe {self.recipe.name}: which object? {', '.join(o.name for o in geo[:10])}. "
                           f"example: recipe {self.recipe.name} {geo[0].name}")
        low = {o.name.lower(): o for o in sc.objects.values()}
        if v.lower() in low:
            o = low[v.lower()]
            if o.kind not in kinds:
                raise C3DError(f"recipe {self.recipe.name}: {o.name} is a {o.kind}; it needs a "
                               f"{'/'.join(kinds)}. objects: {', '.join(x.name for x in geo) or 'none'}")
            return [o.name]
        if v.lower() in ALL_WORDS:
            if not geo:
                raise C3DError(f"recipe {self.recipe.name}: the scene has no {'/'.join(kinds)}. example: {ex}")
            return [o.name for o in geo]
        has_ext = os.path.splitext(v)[1].lower() in MODEL_EXTS
        if not has_ext and os.sep not in v and "/" not in v:
            close = difflib.get_close_matches(v.lower(), list(low), n=1, cutoff=0.6)
            if close:
                raise C3DError(f"recipe {self.recipe.name}: no object named '{v}'. did you mean "
                               f"{low[close[0]].name}? objects: {', '.join(o.name for o in sc.objects.values())}")
        from .file_ops import find_input
        try:
            path = find_input(v, self.session)
        except C3DError as e:
            have = f" objects: {', '.join(o.name for o in geo[:10])}." if geo else ""
            raise C3DError(f"recipe {self.recipe.name}: '{v}' is no object and no file ({e}).{have}") from None
        res = self.run(f"import {q(path)}")
        names = [n for n in (res.data or {}).get("objects", []) if n in sc.objects and sc.objects[n].kind in kinds]
        if not names:
            raise C3DError(f"recipe {self.recipe.name}: {os.path.basename(path)} has no {'/'.join(kinds)} in it")
        return names

    def write_text(self, path: str, text: str) -> str:
        path = os.path.abspath(path)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        except OSError as e:
            raise C3DError(f"recipe {self.recipe.name}: cannot write {path} ({e.strerror or e})")
        self.add_file(path)
        return path

    # ---- the report
    def report(self, title: str) -> Result:
        secs = time.time() - self.t0
        lines = [f"recipe {title}: {len(self.steps)} step{'' if len(self.steps) == 1 else 's'}, {secs:.1f}s"]
        for i, (line, res) in enumerate(self.steps, 1):
            msg = (res.message or "").splitlines() or [line]
            lines.append(f"{i:>2}. {_cut(msg[0])}")
            for extra in msg[1:]:
                s = extra.strip()
                if s.startswith("note:") or s.startswith("("):
                    lines.append(f"    {_cut(s)}")
        lines += self.extra
        data = {"recipe": self.recipe.name, "params": dict(self.p), "steps": [ln for ln, _ in self.steps],
                "files": list(self.files), "seconds": round(secs, 2)}
        return Result("\n".join(lines), data=data, files=list(self.files), changed=self.changed)


def tidy_written(paths: Sequence[str]) -> int:
    """Remove the macOS '._<name>' companions (real AppleDouble files only) of files and folders a recipe wrote,
    also outside the data folder (an out= folder on an exFAT drive): the folder a job ships stays clean. -> count"""
    from .. import config
    n = 0
    for p in paths or []:
        side = os.path.join(os.path.dirname(os.path.abspath(p)), "._" + os.path.basename(os.path.abspath(p)))
        if config.is_sidecar(side):
            try:
                os.remove(side)
                n += 1
            except OSError:
                pass
    return n


def _cut(s: str, n: int = STEP_LINE_MAX) -> str:
    s = " ".join(str(s).split())
    if len(s) <= n:
        return s
    cut = s[:n - 2].rsplit(" ", 1)[0]
    return cut + " .."


def _fill(line: str, values: Dict[str, str], recipe: Recipe) -> str:
    def rep(m):
        k = m.group(1)
        if k not in values:
            raise C3DError(f"recipe {recipe.name}: its script uses {{{k}}}, which is no param of it "
                           f"({recipe.path})")
        return q(values[k])
    return _PLACE_RE.sub(rep, line).strip()


def run_script(r: Runner) -> None:
    """Run a .c3d recipe: placeholders filled, lines with {obj}/{slug} once per object."""
    rec, p = r.recipe, dict(r.p)
    objs: List[str] = []
    if rec.param("image") is not None and str(p.get("image") or "").strip():
        p["image"] = r.image(p["image"])                     # 'cat' -> cat.jpg, found like the file commands do
    fparam = rec.param("file")
    if fparam is not None:
        allow_all = (fparam.default or "").lower() in ALL_WORDS
        objs = r.models(p.get("file", ""), allow_all=allow_all)
    out_p = rec.param("out")
    if out_p is not None:
        p["out"] = r.out_dir()
    name_p = rec.param("name")
    if name_p is not None and str(p.get("name", "")).strip().lower() in AUTO_WORDS:
        src = p.get("image") or p.get("file") or rec.name
        p["name"] = r.free_name(photo_name(src) if p.get("image") else slug(os.path.basename(str(src))) or rec.name)
    base = {k: str(v) for k, v in p.items()}
    if name_p is not None:
        base.setdefault("slug", slug(base["name"]))
    lines = split_script(rec.body)
    if not lines:
        raise C3DError(f"recipe {rec.name} has no steps ({rec.path})")
    for raw in lines:
        if _PLACE_RE.search(raw) and ({"obj", "slug"} & set(_PLACE_RE.findall(raw))) and fparam is not None:
            for o in objs or [""]:
                vals = dict(base, obj=o, slug=slug(o) if o else base.get("slug", "scene"))
                r.run(_fill(raw, vals, rec))
        else:
            vals = dict(base)
            vals.setdefault("obj", "")
            vals.setdefault("slug", base.get("slug", "scene"))
            r.run(_fill(raw, vals, rec))


def _load_py(rec: Recipe) -> Callable:
    mod_name = "chimera3d.recipes." + os.path.splitext(os.path.basename(rec.path))[0]
    spec = importlib.util.spec_from_file_location(mod_name, rec.path)
    if spec is None or spec.loader is None:
        raise C3DError(f"recipe {rec.name}: cannot load {rec.path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "run", None)
    if not callable(fn):
        raise C3DError(f"recipe {rec.name}: {rec.path} has no run(r, p)")
    return fn


def run_recipe(session, name: str, values: Optional[str] = None, given: Optional[Dict[str, Any]] = None) -> Result:
    """Run a recipe in a session (its steps join the session's batch)."""
    rec = get_recipe(name)
    params, notes = bind(rec, values, given, found=findable(session))
    r = Runner(session, rec, params)
    shown = " ".join(os.path.basename(v.rstrip("/")) if rec.param(k).kind in ("file", "image") else v
                     for k, v in params.items() if rec.param(k) and rec.param(k).required and v)
    try:
        if rec.kind == "py":
            _load_py(rec)(r, params)
        else:
            run_script(r)
    except StepFailed as e:
        tidy_written(r.files + r.made)
        done = f"; files written before it: {', '.join(os.path.basename(f) for f in r.files[:6])}" if r.files else ""
        raise C3DError(f"recipe {rec.name} stopped at step {e.n} ({_cut(e.line, 70)}): {e.error}\n"
                       f"(the scene is as it was before the recipe{done})") from None
    except C3DError as e:
        tidy_written(r.files + r.made)
        if not r.steps:
            raise
        done = f"; files written: {', '.join(os.path.basename(f) for f in r.files[:6])}" if r.files else ""
        raise C3DError(f"{e}\n(the scene is as it was before the recipe{done})") from None
    tidy_written(r.files + r.made)
    res = r.report(f"{rec.name} {shown}".strip())
    if notes:
        res.message += f"\n({'; '.join(notes)})"
    return res


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------

@command("recipe", group="recipe", summary="run a pre-made recipe: recipe mixxer-ready rock.glb",
         args=[Arg("recipe", "str", "recipe name (list them: recipes)", show="name"),
               Arg("values", "rest", "its values in order, or key=value like style=neon (--style neon works too)",
                   default=None, show="values")],
         example="recipe logo DROP style=neon")
def recipe_cmd(scene, recipe, values=None, session=None):
    if session is None:
        raise C3DError("recipe runs commands in a session. use: c3d recipe <name> ...")
    return run_recipe(session, recipe, values)


@command("recipes", group="recipe", summary="list recipes, or show one recipe's options",
         args=[Arg("recipe", "str", "a recipe name for its options and steps", default=None, show="name")],
         mutates=False, needs_scene=False, example="recipes mixxer-ready")
def recipes_cmd(recipe=None):
    if recipe:
        rec = get_recipe(recipe)
        lines = [f"recipe {rec.usage()}", f"  {rec.summary}"]
        for p in rec.params:
            d = "" if p.required else (f" (one of: {', '.join(p.choices)}; default {p.default})" if p.choices
                                       else f" (default {p.default})")
            if p.name == "file" and p.required:
                d = " (left out: the scene's only object)"
            lines.append(f"  {p.name}: {p.help}{d}")
        if rec.example:
            lines.append(f"  example: {rec.example}")
        if rec.kind == "c3d":
            steps = split_script(rec.body)
            lines.append("  runs: " + "; ".join(steps))
        return Result("\n".join(lines), data={"name": rec.name, "params": [p.name for p in rec.params],
                                             "kind": rec.kind, "path": rec.path})
    allr = load_recipes()
    rows = []
    for rec in sorted(allr.values(), key=lambda r: r.name):
        rows.append(f"{rec.usage()} - {rec.summary}")
    rows.append("run one: recipe <name> <values> (in order, key=value or --key value). details: recipes <name>")
    return Result("\n".join(rows), data={"recipes": sorted(allr)})

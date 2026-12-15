"""ask: plain words -> canonical command lines (chimera3d/words.py), printed, then run.

    c3d ask "half the triangles, 2 m tall, red, export for mixxer"
    c3d ask "turn it 90 degrees and stand it on the floor" --dry      # only print the lines
    c3d ask "gaussian splats, 100k points" --image cat.jpg --out ~/Desktop/cat
    c3d ask "make it red" --out /tmp/job --opts '{"format": "smallest"}'

The Chimera Heads (heads/) run `open <file>; ask <words> --out <folder> --opts <json>`, so the rules
that read words live in one place. With --out, every exported file goes into that folder and the run
always ends with an export (a plain GLB unless the words name another format). With --out the words never
write anywhere else: command lines in them ('c3d ...', 'views ~/x.png', 'recipe logo HI out=~/x') are read
like any words, so their pictures and files land in --out (a recipe's out= is --out), and a line that
downloads or runs other commands (models, agent, doctor) is not run. With --opts, a Head's
options (filled from the words by a small model) fill what the words left open; options a model
filled that the words never mention are dropped (words.filter_options). options.commands (a program's own
lines) run as written.

A clause runs as the command line it is only when every word is read exactly ('add club lights' reads club
as cube: the word rules make it 'lights club'). The result's data has the lines, the steps, the notes and
the clauses no rule understood ('unknown'): the Heads put the last two in their reply.
"""
from __future__ import annotations

import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

from .. import words as W
from ..registry import Arg, C3DError, Percent, Result, command, find_command, parse_ex, split_line, split_script

# commands that a clause of plain words never becomes as written (the word rules handle them, with the
# right folder, or they are not for requests at all: they write files, download, or run other commands)
NOT_LITERAL = {"ask", "export", "save", "open", "import", "new", "undo", "models", "doctor", "help", "tools",
               "version", "delete", "render", "turntable", "animate", "camexport", "depthmap", "photo", "views",
               "agent"}
LITERAL_FILLER = {"it", "its", "to", "the", "a", "an", "please", "make", "into", "of", "my", "this", "that", "so",
                  "and", "by", "with", "me", "for", "can", "you", "is", "be", "more", "less", "some", "i", "want",
                  "should", "would", "could", "then", "also", "bit", "little", "much", "times", "on", "around",
                  "about", "at", "in", "along", "over", "than", "as", "from", "degrees", "metres", "meters"}
# words in an object's place that name none: the word rules read which objects they mean (both: the two there are;
# them: the ones just named)
NOT_NAMES = {"both", "them", "they", "these", "those"}
HINT = ("try words like: half the triangles, 2 m tall, red, rotate 90 on z, stand it on the floor, "
        "export for mixxer. Or type a command (help)")


@command("ask", group="help", summary="plain words -> commands, printed and run",
         args=[Arg("words", "text", "what you want, e.g. half the triangles, 2 m tall, red, export for mixxer",
                   default=None),
               Arg("dry", "bool", "only print the commands it would run", default=False, flag=True),
               Arg("out", "path", "folder for exported files; the run ends with an export there", default=None,
                   flag=True, show="folder"),
               Arg("image", "path", "a photo to turn into 3D first (photo command)", default=None, flag=True),
               Arg("opts", "str", "Chimera Head options as JSON, e.g. {\"format\": \"glb\"}", default=None,
                   flag=True)],
         example='ask "half the triangles, 2 m tall, red, export for mixxer"')
def ask_cmd(scene, words=None, dry=False, out=None, image=None, opts=None, session=None):
    if session is None:
        raise C3DError("ask runs commands in a session. use: c3d ask make it red")
    words = str(words or "").strip()
    options = _options(opts)
    commands = options.pop("commands", None)
    if isinstance(commands, str):                       # one string of lines: "decimate rock 0.3; ground rock"
        commands = [commands]
    out_dir = os.path.abspath(os.path.expanduser(str(out))) if out else None
    image = os.path.abspath(os.path.expanduser(str(image))) if image else None
    if image and not os.path.isfile(image):
        raise C3DError(f"ask: no picture at {image}. give the photo's path: ask \"points\" --image cat.jpg")
    if not words and not options and not commands and not out_dir and not image:
        raise C3DError("ask needs words. example: ask half the triangles, 2 m tall, red")
    filtered = W.filter_options(options, words)
    now = W.View.of_scene(session.scene)
    objects = now.objects
    base = _base(session, image)
    if isinstance(commands, list) and any(str(c).strip() for c in commands):
        req = W.Request(words=words)
        for c in commands:
            for ln in split_script(str(c)):
                req.intents.append(W.Intent(op="raw", args={"line": ln}, clause=ln, stage=1,
                                            order=len(req.intents) + 1))
        if "format" in filtered:                       # the file type a program asked for
            fmt_req = W.parse("", objects, options=filtered)
            req.intents += [i for i in fmt_req.intents if i.op == "export"]
    else:
        # with --out (a Chimera Head) the words never write outside that folder: command lines in them are read
        # like other words, and a recipe line writes into --out
        req = W.parse(words, objects, image=image, options=filtered, literal_ok=_literal_checker(session, out_dir),
                      raw_ok=out_dir is None, base=base, slabs=now.slabs)
    needs_words = any(n.startswith("3D text needs its words") for n in req.notes) and not req.has("text")
    if needs_words and not any(k in W.GEOMETRY for _, k, _ in objects) and not image:
        raise C3DError('ask: 3D text needs its words. say what it says, like: 3D text that says "WRAITH" '
                       '(quotes keep them exact)')
    if out_dir:
        for it in req.intents:                          # a Head reads only the file it was given (or named)
            p = it.args.get("path") or it.args.get("image") if it.op in ("open", "import", "photo") else None
            if p and _has_folder(p) and not (image and os.path.abspath(os.path.expanduser(str(p))) == image):
                raise C3DError(f"ask: a Head reads only the file sent with the request, not {p}. attach the "
                               f"file, or name a model by its file name")
        for it in req.intents:                          # every file goes into --out: 'save it as ~/x/rock.glb'
            p = it.args.get("path") if it.op == "export" else None
            if p and os.path.dirname(p):
                it.args["path"] = os.path.basename(p)
                note = f"files go into the out folder: {it.args['path']}"
                if note not in req.notes:
                    req.notes.append(note)
    if out_dir and not any(i.op in ("export", "shrink") or (i.op == "raw" and i.args["line"].split()[:1] in
                                                             (["export"], ["recipe"])) for i in req.intents):
        if req.intents or not words:
            req.intents.append(W.default_export(req))
    if not req.intents:
        if req.question:
            raise C3DError(f"ask: '{words[:80]}' is a question, not a 3D edit. for facts about the scene type: info")
        said = f" ({'; '.join(req.notes)})" if req.notes else ""      # ('no base slab found on box: ...')
        raise C3DError(f"ask: no 3D edit found in '{words[:80]}'{said}. {HINT}")
    if out_dir and not dry:
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as e:
            raise C3DError(f"ask: cannot make the folder {out_dir}: {e.strerror or e}. give another --out")
    return _Runner(session, req, out_dir, base, dry).run()


# ----------------------------------------------------------------------------------------------

def _options(opts) -> Dict[str, Any]:
    if opts in (None, ""):
        return {}
    if isinstance(opts, dict):
        return dict(opts)
    try:
        d = json.loads(str(opts))
    except ValueError:
        raise C3DError('ask: --opts must be JSON like {"format": "glb"}')
    if not isinstance(d, dict):
        raise C3DError('ask: --opts must be a JSON object like {"format": "glb"}')
    return d


def _base(session, image: Optional[str]) -> str:
    stem = os.path.splitext(os.path.basename(session.scene_path))[0]
    if stem and stem.lower() not in ("scene", "") and not stem.startswith("."):
        return stem
    if image:
        return W.slug(os.path.splitext(os.path.basename(image))[0], "photo")
    return ""


def _literal_checker(session, out_dir: Optional[str] = None):
    """A clause that is a command line already runs as written: a known command (not one in NOT_LITERAL),
    no filler words, and every word read exactly ('add club lights' reads club as cube: that is for the word
    rules). With out_dir (a Head), a recipe line writes its files into out_dir."""
    def ok(line: str):
        toks = split_line(line)
        if not toks or toks[0].lower() in NOT_LITERAL:
            return False
        try:
            cmd = find_command(toks[0])
        except C3DError:
            return False
        if cmd.name in NOT_LITERAL or not cmd.needs_scene:
            return False
        if any(t.lower() in LITERAL_FILLER for t in toks[1:]):
            return False
        if out_dir and any(_has_folder(t) for t in toks[1:] if not re.match(r"(?i)^(?:--)?out=", t)):
            return False                               # a Head reads only its own files: the word rules decide
        kwargs, _given, notes = parse_ex(cmd, toks[1:], session.scene)
        if notes or not _exact_words(cmd, kwargs):
            return False                               # a guessed word: the word rules read it better
        if any((a.type == "obj" or a.name == "names") and str(kwargs.get(a.name) or "").strip().lower() in NOT_NAMES
               and str(kwargs.get(a.name)).strip() not in session.scene.objects for a in cmd.args):
            return False                               # ('color both red', 'move them up 1 m': the words say which)
        if cmd.name == "texture" and not _a_picture(kwargs.get("image"), session):
            return False                               # ('texture intact', 'texture stays': words, not a picture)
        if cmd.name == "recipe" and out_dir:
            return _recipe_into(toks, out_dir)
        return _canonical(cmd, kwargs, toks) or line
    return ok


def _a_picture(image, session) -> bool:
    """texture's image as typed names a picture (a path or a file name with a picture's ending, or a word the command
    finds a picture for: 'kitty' -> kitty.png) or takes the texture off (none, off): 'texture intact' and 'texture
    stays' are words about the texture, never a picture."""
    from .material import TEXTURE_OFF_WORDS   # noqa: PLC0415
    from .file_ops import find_input   # noqa: PLC0415
    word = str(image or "").strip()
    if not word:
        return False
    if word.lower() in TEXTURE_OFF_WORDS or _has_folder(word) or \
            os.path.splitext(word)[1].lower() in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tga", ".tif",
                                                  ".tiff"):
        return True
    try:
        return bool(find_input(word, session, kind="picture"))
    except (C3DError, OSError):
        return False


def _has_folder(path: str) -> bool:
    """A path with a folder in it ('~/x.glb', '/tmp/a.png', '..\\b.obj'), not a bare file name."""
    p = str(path).strip().strip("'\"")
    return p.startswith("~") or "/" in p or "\\" in p


def _exact_words(cmd, kwargs: Dict[str, Any]) -> bool:
    """False when the command would read a word by likeness: 'add club lights' (club -> cube)."""
    if cmd.name == "add":
        try:
            from .primitives import _resolve_shape   # noqa: PLC0415
            _shape, note = _resolve_shape(str(kwargs.get("shape", "")))
        except C3DError:
            return False
        return not note
    return True


def _recipe_into(toks: List[str], out_dir: str) -> str:
    """A recipe line from the words, run in a Head: its out= (if the recipe has one) is the run's folder."""
    from .recipes import get_recipe   # noqa: PLC0415
    try:
        rec = get_recipe(toks[1]) if len(toks) > 1 else None
    except C3DError:
        rec = None
    keep = [t for t in toks if not re.match(r"(?i)^(?:--)?out(?:=|$)", t)]
    if len(keep) < len(toks):                          # '--out x' as two words: drop the value too
        for i, t in enumerate(toks):
            if t.lower() == "--out" and i + 1 < len(toks) and toks[i + 1] in keep:
                keep.remove(toks[i + 1])
    if rec is not None and rec.param("out") is not None:
        keep.append("out=" + out_dir)
    return " ".join(W.quote(t) if " " in t or not t else t for t in keep)


def _canonical(cmd, kwargs: Dict[str, Any], toks: List[str]) -> Optional[str]:
    """The command's own name and every positional argument it was given or filled in (an object
    name the parser picked), in order: 'decimate 0.3' -> 'decimate rock 0.3'. None when unsure."""
    try:
        parts = [cmd.name]
        flags: List[str] = []
        skipped = False
        for a in cmd.args:
            v = kwargs.get(a.name, a.default)
            default = (not a.required) and (v is a.default or (v == a.default and type(v) is type(a.default)))
            if a.type == "bool":
                if v and not default:
                    flags.append(f"--{a.name}")
                continue
            if default or v is None:
                if not a.flag:
                    skipped = True
                continue
            if a.type == "obj" and str(v).lower() in ("everything", "*"):
                v = "all"
            if cmd.name in ("scale", "decimate", "lowpoly") and a.type == "text" and isinstance(v, str):
                v = _plain_number(v)
            if isinstance(v, (tuple, list)):
                val = ",".join(W.fmt(float(x)) for x in v)
            elif isinstance(v, float):               # (a percent stays one: 'cut rock bottom 10%' is a share)
                val = W.fmt(v * 100) + "%" if isinstance(v, Percent) else W.fmt(v)
            else:
                val = str(v)
            if a.type == "rest":                         # already one shell-quoted string (shlex.join)
                parts.append(val)
            elif a.flag or skipped:
                flags += [f"--{a.name}", W.quote(val)]
            elif a.type == "text":                       # free text takes the words after it: unquoted when last
                later = [b for b in cmd.args[cmd.args.index(a) + 1:] if not b.flag and b.type != "bool" and
                         kwargs.get(b.name, b.default) not in (None, b.default)]
                parts.append(val if len(val.split()) == 1 or not later else W.quote(val))
            else:
                parts.append(W.quote(val))
        return " ".join(parts + flags)
    except Exception:
        return None


class _Runner:
    """Plans each intent against the scene as it is at that moment, then runs (or, dry, only prints) it."""

    def __init__(self, session, req: W.Request, out_dir: Optional[str], base: str, dry: bool):
        self.ses = session
        self.req = req
        self.out = out_dir
        self.base = base
        self.dry = dry
        self.focus: Optional[List[str]] = None
        self.sim = list(W.View.of_scene(session.scene).objects)   # dry: what the scene would hold
        self.shadow = None                 # dry: a copy of the scene the lines so far ran on, for a height (_shadow)
        self.shadowed = 0                  # (how many of self.lines ran on it)
        self.photo_made = {o.name for o in session.scene.objects.values()
                           if o.kind == "mesh" and isinstance(o.meta, dict) and "photo" in o.meta}
        self.lines: List[str] = []
        self.steps: List[Dict[str, Any]] = []
        self.files: List[str] = []
        self.extra: List[str] = []
        self.changed = False

    def view(self, it: Optional[W.Intent] = None) -> W.View:
        """The scene as the next intent sees it; dry, its objects as the lines so far would leave them (sim), and for a
        height above the floor (lift: its lines read heights) their sizes too, from a copy the lines ran on, so a dry
        run prints the lines the run would ('make the crate 0.5 m tall and put its top at 2 m': up by 1.5)."""
        sh = self._shadow() if self.dry and it is not None and it.op == "lift" else None
        real = W.View.of_scene(sh if sh is not None else self.ses.scene, out=self.out, base=self.base, focus=self.focus)
        if self.dry:
            real.objects = list(self.sim)
        return real

    def _shadow(self):
        """Dry: a copy of the scene that the lines so far ran on (only the commands that place, size, turn, add or
        remove objects: SHADOW_CMDS), or None when the scene can not be copied."""
        if self.shadow is None:
            try:
                self.shadow = self.ses.scene.copy()
            except Exception:                           # (a dry run never fails for it: the scene as it is)
                return None
        for ln in self.lines[self.shadowed:]:
            _run_on(self.shadow, ln)
        self.shadowed = len(self.lines)
        return self.shadow

    def run(self) -> Result:
        planned = sum(1 for _ in self.req.intents)
        for n, it in enumerate(self.req.intents):
            try:
                lines = W.lines_for(it, self.view(it))
            except W.WordsError as e:
                ran = f" ran before it: {'; '.join(self.lines)}; the scene is as it was before ask" if \
                    self.lines and not self.dry else ""
                raise C3DError(f"ask: {e}.{ran}".replace("..", "."))
            note = None
            if not lines and it.op == "unrig":
                note = "static already: no mesh here has a skeleton"
            elif not lines and it.op == "glowoff":         # ('lamp is a light, not a glowing mesh: ...')
                note = W.glow_off_note(it, self.view())
            if note and note not in self.req.notes:
                self.req.notes.append(note)
            for j, ln in enumerate(lines):
                self._progress(n + j / max(len(lines), 1), planned, ln.text)
                self.lines.append(ln.text)
                if self.dry:
                    self._simulate(ln)
                    if ln.post == "photo_png" and self._names_in(ln.text) & self.photo_made:
                        self.extra.append("(+ the photo as <name>__photo.png beside the Mixxer file)")
                    continue
                self._execute(ln)
        return self._result()

    # -------------------------------------------------------------- one line
    def _execute(self, ln: W.Line) -> None:
        before = list(self.ses.scene.objects)
        try:
            res = self.ses.run_line(ln.text)
        except C3DError as e:
            # one ask is one step: the scene goes back to how it was before ask (files already written stay)
            ran = f" ran before it: {'; '.join(self.lines[:-1])}." if len(self.lines) > 1 else ""
            raise C3DError(f"ask stopped at `{ln.text}`: {e}.{ran} the scene is as it was before ask")
        try:
            cmd = find_command(split_line(ln.text)[0])
            if (cmd.mutates if res.changed is None else res.changed):
                self.changed = True
        except C3DError:
            self.changed = True
        after = list(self.ses.scene.objects)
        new = [n for n in after if n not in before and self.ses.scene.objects[n].kind in W.GEOMETRY]
        if ln.replaces:
            self.focus = None
        elif ln.creates and new:             # (a light or a camera does not change what 'it' is)
            self.focus = new
        step = {"command": ln.text, "message": res.message, "files": self._named(ln, list(res.files or []))}
        self.files += [f for f in step["files"] if f not in self.files]
        self.steps.append(step)          # (a Mixxer export writes <name>__photo.png itself, for Your Picture)

    def _named(self, ln: W.Line, files: List[str]) -> List[str]:
        """The shrink recipe names its file after the object ('Cube' in car.glb -> cube__mesh.glb); with --out
        (a Head) the files are named after the request's file like every other export: car__mesh.glb."""
        toks = split_line(ln.text)
        if not (self.out and self.base and toks[:2] == ["recipe", "shrink"] and len(toks) > 2):
            return files
        from ..io.convert import slugify   # noqa: PLC0415
        old, new = slugify(toks[2]), slugify(self.base)
        out = []
        for f in files:
            name = os.path.basename(f)
            if old != new and os.path.dirname(os.path.abspath(f)) == self.out and (
                    name.startswith(old + "__") or os.path.splitext(name)[0] == old):
                to = os.path.join(self.out, new + name[len(old):])
                from ..io import WRITE_CHECK   # noqa: PLC0415
                check = WRITE_CHECK.get()
                if check is not None:
                    check(to)                  # (a write over that file, as any export's: the Studio may ask first)
                try:
                    os.replace(f, to)
                    f = to
                except OSError:
                    pass
            out.append(f)
        return out

    def _simulate(self, ln: W.Line) -> None:
        if ln.replaces:
            self.sim = [(W.slug(os.path.splitext(os.path.basename(_path_of(ln.text)))[0]), "mesh", False)]
            self.focus = None
            return
        if ln.creates and ln.predicted:
            for name, kind in ln.predicted:
                self.sim.append((name, kind, ln.text.startswith("text ")))
                if ln.text.startswith("photo ") and kind == "mesh":
                    self.photo_made.add(name)
            geo = [n for n, k in ln.predicted if k in W.GEOMETRY]
            if geo:
                self.focus = geo

    def _names_in(self, line: str) -> set:
        toks = split_line(line)
        if "--obj" in toks and toks.index("--obj") + 1 < len(toks):
            return {toks[toks.index("--obj") + 1]}
        names = {n for n, _, _ in self.sim}
        hit = {t for t in toks[1:] if t in names}
        return hit or names

    def _progress(self, n: float, total: int, text: str) -> None:
        if not os.environ.get("C3D_PROGRESS"):
            return
        try:
            text = re.sub(r'"(?:[^"]*/)([^"/]+)"|(?<![\w"])/(?:[^\s"]*/)([^\s"/]+)', lambda m: m.group(1) or m.group(2),
                          text)
            sys.stderr.write("c3d-progress " + json.dumps({"fraction": round(n / max(total, 1), 3),
                                                           "message": text[:160]}) + "\n")
            sys.stderr.flush()
        except (OSError, ValueError):
            pass

    # -------------------------------------------------------------- the answer
    def _result(self) -> Result:
        notes = list(self.req.notes)
        if self.req.unknown:
            notes.append("skipped (not understood): " + " | ".join(u[:60] for u in self.req.unknown[:3]))
        if self.dry:
            body = [f"ask would run ({len(self.lines)} command{'s' if len(self.lines) != 1 else ''}, nothing changed):"]
            body += self.lines + self.extra
        else:
            body = [f"ask ran {len(self.lines)} command{'s' if len(self.lines) != 1 else ''}:"]
            for s in self.steps:
                body.append("> " + s["command"])
                body.append(s["message"])
        body += ["note: " + n for n in notes]
        return Result("\n".join(body), data={"lines": list(self.lines), "steps": self.steps, "notes": notes,
                                             "unknown": list(self.req.unknown), "dry": self.dry},
                      files=list(self.files), changed=self.changed and not self.dry)


# what a dry run's copy of the scene runs (_Runner._shadow): commands that place, size, turn, add or remove objects,
# all quick and in memory (never a file, a picture, a download or a long mesh edit)
SHADOW_CMDS = {"add", "text", "fit", "size", "scale", "rotate", "upaxis", "face", "ground", "move", "center",
               "duplicate", "delete", "rename", "apply", "mirror", "array", "join", "hide", "show"}


def _run_on(scene, line: str) -> None:
    """Run one line on a scene in memory, as a session would, when its command is one of SHADOW_CMDS; a line that
    fails or is another command leaves the scene as it is (a dry run only reads sizes from it)."""
    try:
        toks = split_line(line)
        cmd = find_command(toks[0], toks[1:], [])
        if cmd.name not in SHADOW_CMDS:
            return
        kwargs, given, _notes = parse_ex(cmd, toks[1:], scene)
        wants_session, wants_given = cmd.wants()
        if wants_session:
            return
        if wants_given:
            kwargs["given"] = given
        cmd.fn(scene, **kwargs)
    except Exception:                                   # noqa: BLE001  (dry: the copy is only read for sizes)
        return


def _plain_number(v: str) -> str:
    """'2x' -> '2', '50%' -> '0.5', '5k' -> '5000' (scale factors, decimate amounts); anything else as is."""
    t = v.strip().lower()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(x|%|k)", t) or re.fullmatch(r"x\s*(\d+(?:\.\d+)?)()", t)
    if not m:
        return v
    n = float(m.group(1))
    return W.fmt({"%": n / 100.0, "k": n * 1000.0}.get(m.group(2), n))


def _path_of(line: str) -> str:
    toks = split_line(line)
    return toks[1] if len(toks) > 1 else "model"

# Chimera3D: architecture and build contract

Chimera3D is a "quantized Blender": a small 3D workspace that small local models drive with
short commands (`c3d decimate rock 0.3`) instead of writing bpy code. It is pure Python
(numpy + Pillow; onnxruntime and fontTools for the photo and text features). It needs no GPU
and no Blender. It reads and writes files that Mixxer and Blender 5.2 open directly.

## Layout

```
Chimera3D/
  c3d                      launcher (uses .venv)
  chimera3d.json           local settings: data_dir (the SSD on the main Mac), blender path
  chimera3d/
    scene.py               DATA MODEL (the contract: read it first); colours, names, the .c3d reader/writer
    registry.py            command specs -> CLI parser, help, cheat sheet, tool schemas (see below)
    cli.py                 c3d entry point, sessions, do/run batches, rollback on error, undo, signals
    prompt.py              the Chimera3D prompt (python -m chimera3d.prompt; what Chimera3D.app opens): each
                           line runs as `c3d <line>` in its own process, plus see/cd/!shell
    studio/                Chimera3D Studio, the window for people (docs/STUDIO.md): server.py (127.0.0.1 HTTP +
                           JSON API, token, SSE), document.py (the scene or model being edited, undo/redo copies,
                           save back), geometry.py (scene summary + binary geometry for the page), chimera.py
                           (Chimera's chat results, read-only), static/ (the WebGL page: app.js, viewer.js, math.js)
    commands_core.py       help, tools, info, list, new, settings, undo, version, doctor
    config.py              data folders: models/, renders/, out/, cache/, scratch/, scenes/; '._' sidecar tidying
    plugins.py             loads plugins/*/c3d_plugin.py
    words.py               fixed-rule reader of plain requests -> c3d lines (used by `ask` and the Heads)
    agent.py               small-model Ollama loop behind `c3d agent` (<= 16 native tools)
    io/                    obj.py gltf.py ply.py splat.py stl.py  + __init__ (load_file/save_file/export_smallest)
                           + convert.py (axes, baking, colours, the shared tiny-triangle builder)
                           + thin.py (even point thinning, numpy only: the Blender extension copies it)
    ops/                   one module per command group (each registers its commands on import)
      file_ops.py          open import save export formats
      transform.py         move rotate scale fit center ground upaxis face apply duplicate delete rename hide show
                           join separate array
      edit.py              merge normals smooth subdivide fill-holes clean solidify cut noise mirror
      decimate.py          decimate lowpoly (the QEM / clustering backends live in chimera3d/simplify.py)
      primitives.py        add <shape>
      text3d.py            text
      material.py          color material gradient texture world
      light.py             light lights
      camera.py            camera cammove campresets camexport camclear
      points.py            downsample denoise crop sample pointsize points-to-mesh splat-tune to-points
      render_ops.py        render views turntable animate
      recipes.py           recipe recipes   (recipes themselves live in chimera3d/recipes/)
      ask.py               ask <words> [--dry]: plain words -> c3d lines (words.py), then runs them
      agent_ops.py         agent <request> [--model hydra:1.0]
    geom.py, text.py, mesh_utils.py, simplify.py   helpers owned by the modules above
    render/                raster.py (mesh), points.py, splats.py (EWA), views.py, shading.py (materials,
                           lights, shadows, tone mapping)
    cameras/               presets.py (the motion math), timing.py, blender_apply.py, and beatloop.py,
                           eduard.py, mixxer_helpers.py (copied verbatim from Mixxer, GPL-3.0-or-later)
    recipes/               *.c3d (command scripts with {params}) and *.py recipes
    assets/fonts/          Inter Regular/Bold/Black (OFL)
  plugins/splatgen/        photo -> depth -> points / splats / depth mesh: photo, depthmap, models
                           (pure core in splatgen/)
  blender/chimera_splat/   Blender 5.2.2 extension (vendors splatgen, blender_apply and io/thin.py at build time)
  blender/build_extension.py, blender/tests/   build the platform zips (to the SSD) and test them headless
  heads/                   Chimera Heads: mesh-tweaks/ (edit Head), splat-gen/ (photo Head),
                           c3d_headkit.py (shared stdlib runner), install.sh, tools/rank_heads.py
                           (Chimera's ranking), tools/gate_check.py (its helper-model gate, on Ollama)
                           (the edit Head is not called chimera3d: that id scores on every request
                           containing "chimera" or "3d")
  tools/                   eval_agent.py (small-model eval), gen_agents_md.py (regenerates docs/AGENTS.md),
                           make_mac_app.py (Chimera3D.app: the prompt in Terminal; Chimera3D Studio.app: the
                           Studio in a window, its program studio_app.swift; their icons)
  install.sh, install.ps1  set up .venv + chimera3d.json on another computer (offline with --wheels)
  tests/                   pytest, one file per module, plus test_e2e.py (the pipeline across simulated
                           Chimera computers, marked slow)
  docs/                    this file, research/, AGENTS.md (guide for models), RECIPES.md, agent-eval.md,
                           PIPELINE.md (the computers end to end), photo-validation.md
```

## Rules every module follows

1. **Read `chimera3d/scene.py` and `chimera3d/registry.py` first** (the registry section below sums
   up the parser). Do not change their public API. If you truly need a new helper there, add it
   without changing existing signatures, and say so in your report.
2. **Conventions:** meters, Z up, -Y is the front, Euler XYZ degrees, triangles only, LINEAR float
   RGBA vertex/point colors, splat colors sRGB (see the Conventions section below and scene.py).
3. **Commands** are registered with `@command(...)` in your `ops/*.py` module. Positional args
   first; short names; every optional arg has a default; summary <= 70 chars; give an `example`.
   An `obj` arg accepts an object name or `all` (use `scene.select(name, kinds)`), and may be
   omitted when the scene has one fitting object (the parser handles that). Parse numbers that
   arrive as text with `registry.number()`, never `float(s.rstrip('m'))`.
4. **Results** are one to three short lines with the numbers that matter, e.g.
   `decimate rock: 120,000 -> 36,000 tris (30%)`. Return `Result(message, data={...}, files=[...])`.
5. **Errors**: raise `C3DError("what went wrong. what to type instead")`. Never print tracebacks.
   Validate inputs early (ranges, kinds) with messages that name the allowed values.
6. **No new heavy dependencies.** Allowed: numpy, Pillow, fontTools(+brotli), onnxruntime.
   Optional accelerators must be optional (try-import, pure-numpy fallback).
   Code must work with numpy 1.26 and 2.x and Python 3.11-3.13 (Blender 5.2 bundles 3.13).
7. **Speed**: vectorize with numpy; no per-vertex Python loops on big meshes. Target: a 200k-tri
   mesh op finishes in a few seconds on a laptop.
8. **Big files** (renders, downloads, exports by default) go under `config.data_dir()` (the SSD
   on the main Mac). Never write big files into the source tree. Tests use `tmp_path`.
9. **Tests**: `tests/test_<module>.py`, run with `.venv/bin/python -m pytest tests/test_<module>.py -q`.
   Test through the public command layer too: `from chimera3d import run; ok, res = run("...", scene=str(tmp_path/'s.c3d'))`.
10. **Docs**: keep model-facing text plain and short. No marketing words.

## Conventions (scene.py has the details)

* **Object space.** Geometry is stored in object space: positions, normals, point `radii` /
  `point_size`, splat `scales` / `rotations`. The object's transform (and its parents') moves,
  rotates and scales all of them; a world point radius is the stored radius x the object's mean
  scale |det|^(1/3). The renderer, io bake and transform apply/join all read them this way.
  `pointsize` takes a world radius and stores it divided by that scale.
* **UVs** have their origin bottom-left, v up (Blender, OBJ). glTF's top-left v is flipped at the
  file boundary, never in memory.
* **Colour sources** of a mesh: material colour x vertex colours x texture. `use_vertex_colors=False`
  means the texture (or, without one, the colour) REPLACES the vertex colours; True with both present
  means they multiply. Viewers always multiply glTF COLOR_0 into the base colour, so the GLB writer
  leaves COLOR_0 off every primitive whose material ignores vertex colours (photo meshes would come
  out too dark otherwise). The mixxer profile bakes everything into COLOR_0 and drops the texture.
* **`Material.meta`**: small JSON extras saved with the material (.c3d and glTF): glTF `alphaMode`
  MASK + `alpha_cutoff`, BLEND at alpha 1, the file's own material `extras`.
* **Camera moves** (`CameraAnim`): frame i is scene frame `frame_start + i`. `params` frame numbers
  (`cuts`, `hits`, `beat_frames`) are scene frames counted with `params['frame_start']`; writers
  switch 0.25 frame before each cut (Mixxer's keys: no frame mixes two shots with motion blur).
  Import trims/pads at the same fps (frames keep their numbers) or re-times to the scene's fps, and
  the params follow. `params['recipe']` is never edited.
* **Render size**: `scene.meta['resolution'] = [w, h]` (ints); `Scene.resolution()` reads it with the
  Mixxer default 1920 x 1080.
* **Bounds** (`Scene.bounds`, describe/summary) skip rows with NaN/inf and are float64.

## Registry and parser (chimera3d/registry.py, cli.py)

One `@command(name, group, summary, args=[Arg...], mutates=True, example=, aliases=)` spec drives
the CLI parser, `help`, the cheat sheet (`c3d help`, docs/AGENTS.md) and the Ollama/OpenAI tool
schemas. `mutates=True` saves the scene afterwards and makes an undo point; a command that runs
other lines through the session (ask, recipe, agent) must be `mutates=True` so it is one undo step
and all-or-nothing.

**`Arg` fields:** `name`, `type` (obj str text float int vec3 color choice path bool rest), `help`,
`default` (`REQUIRED` = must be given; `None` = optional without a value), `choices`, `flag`
(only as `--name v` / `name=v`), `kinds` (obj: allowed object kinds), plus:
* `show`: the label of the value in usage, never the option itself (`show="WxH"` -> `[--res WxH]`; a whole
  option there reads twice, and the registry warns). Without it a flag with a None/REQUIRED default shows a
  type hint (N, x,y,z, color, file, name, text, words, a|b|c for <= 8 choices); bool flags show
  `[--name]`, or `[--no-name]` when they are on by default (`mirror ... [--no-merge]`).
* `synonyms`: `{word: choice}` matched case-insensitively with `-` = `_`, silently (no note). Tool
  schemas list only the real choices. A synonym pointing at a non-choice is a registry warning.
* `single`: a vec3 given one number: `'repeat'` (v,v,v), `'x'` (v,0,0 with a note: a step along x, like
  `array post 5 2`) or `'error'` ("give 3 numbers x,y,z"). Another value is a registry warning.
* `unit`: float lengths typed with a unit become metres; `'mm'` makes them millimetres (`--lens`).
* `accepts`: for a flag, `f(word) -> bool`: a bare word no positional takes that is plainly this
  flag's value goes to it (`settings 1080p` / `settings 4k` -> `--res`; a bare number never does).
  `registry.length_word` is a ready test for a size flag (a number with a length unit: `3m`, `50cm`).
* `modifiers`: for a choice positional, words that only qualify a choice: next to an exact choice of
  the arg they are dropped with a note (`material ball shiny chrome` and `... chrome shiny` -> chrome);
  alone they read as usual (`material ball shiny` -> glossy, a synonym).

**Type `rest`** (wrapper commands that pass their words on, like `recipe`): the last positional. It
takes every token after the positionals before it exactly as typed: `--flags` and `key=value` are
its words, not the wrapper's options (the wrapper's own flags are read only before the first rest
word), and the second reading leaves such lines alone. The command gets one str quoted with
`shlex.join`, so `split_line(value)` gives the same tokens back (a quoted value with spaces stays
one token; `recipe logo DROP --style neon` keeps `--style neon`). Tool schemas give it type string.
A free-text arg (type `text`) arrives as `registry.TextWords`: a str of the words joined by spaces whose
`.parts` are the tokens as typed, so a command can tell `text "BASS DROP" gold` (two tokens: the colour
is no letter) from `text BASS DROP gold`; `str(value)` is a plain str.
Positionals before it are read in order (no skipped object). A rest arg that is a flag or is not
the last positional is a registry warning.

**Parsing.** `parse_ex(cmd, tokens, scene) -> (kwargs, given, notes)`; `parse()` returns kwargs only.
Missing args get `Arg.default` itself (identity sentinels work). `given` is a frozenset of the arg
names the user typed (positionally, `--k v`, `--k=v`, `k=v`, or moved there by a lenient rule); an
object filled in because the scene has one fitting object, and typed `auto`/`default`, do not count.
`notes` holds "read 'midas' as 'da3'" for each fuzzy choice match (difflib cutoff 0.5). A command
receives `session=` and/or `given=` only when its function names those parameters
(`Command.wants()`, read from `inspect.signature`, cached). `lookup(name)` returns the exact command
or alias, or None; `REGISTRY_WARNINGS` lists duplicate names (the first registration wins; doctor
prints them and a test asserts there are none).

Reading order: strict first; lenient rules only where the strict reading fails; then one second
reading; if that fails too, the first error is raised. Always: `the`/`a`/`an`/`my` before an
object, shape, name or choice word are dropped (`delete the rock`, `add a cube`, `export the box ...`;
not in free text, not when an object has that name); `it`/`this`/`that` in an object slot are the one object that
fits (not `given`, as when it is left out); with several, the error names them and gives the line
(`color rock red`). Lenient rules, in order: a bool arg named by a word -> True (`--no-x` / `no-x`
-> False; a bool flag takes a following yes/no/on/off/1/0); `name value` word pairs; a token that
fails its slot moves to a later positional it fits exactly (number, vec3, colour, exact choice or
synonym); then a word that is an exact choice of one choice flag goes to it, also from a positional
choice slot (R8b: `export ball glb` -> `--format glb`, `photo cat.png da3` -> `--model da3`; a word
that is a real choice of the positional itself is taken there first), and so does a word a flag's
`accepts` takes; a unit word right after a bare number joins it (`fit rock 2 m`); a value typed
before its object moves the object first (`color red cube`); `z=0.5` splits into choice and value;
`auto`/`default` gives the default for any optional arg except free text; a second word naming the
same choice as a filled choice positional is absorbed (`photo cat.png point cloud`,
`... gaussian splats`); a flag's value that fails it but is an exact choice of one other choice flag
goes there with a note (`light ... --at left` -> `--side left`). With one fitting object, a first word
that only loosely fits the next slot (a str takes anything, a choice matches at 0.5) is read as a
wrong object name when a later word fits that slot exactly (`material text gold`: "no object named
'text' ... like: material bass_drop gold"). The second reading joins words that only together name a
colour (`dark grey` -> `darkgrey`, `light sea green`; commands with a colour arg), tries `36 frames` ->
`--frames 36`, `30fps` -> `--fps 30` and `W x H` / `--res W H` -> `WxH`, drops a `CONNECTORS` word
(for to as into from and in with) right before a word that plainly fits a choice or a colour
(`export box to mixxer`, `export box as glb`, `gradient logo from orange to yellow`; not a word that
is an option's name, a choice or an object), and with more positional words than slots moves a first
word naming an object to an untyped `--obj` flag (`export rock rock_mixxer mixxer` -> `--obj rock`).
Object errors name the objects and say how to put the object first; a number where the object goes
names it with the value ('decimate 10%' with two objects: "like: decimate all 10% (or decimate rock
10%)" when the arg takes all). A command's own "no object named 'chair'" (Scene.get), for a word in an
object slot that takes all while several objects fit and nothing is near it, gets the line with all
(`registry.object_hint`, added by the session: "for all of them: scale all 75%", a file imported as
parts).

**Unknown words.** `find_command(name, rest=None, notes=None)`: a name or alias; inside a session
(`notes` given) a `VERB_SYNONYMS` word runs its command with a note (`turn` -> rotate, `copy`/`clone`
-> duplicate, `reduce`/`optimize` -> decimate, `erase` -> delete, `grow`/`enlarge` -> scale ...);
a `VERB_HINTS` word is an error that gives the line to type from the rest of the line (`lift rock 1`
-> `move rock 0,0,1`, `shrink rock 2` -> `scale rock 0.5`, `flip`, `repair` -> `recipe fix rock`);
else the nearest names. An unknown option suggests the option it most likely means
(`OPTION_SYNONYMS`: `render --res` -> `--size`, `photo --width` -> `--size`, `--resolution` ->
`--res`, `text --thickness` -> `--depth`), else the nearest by spelling; `OPTION_HINTS` gives what to
type for an option with no counterpart (`text --lines 2`: "put | where a new line starts"). A time typed for a count says `--seconds N` when the command
has one (`cammove ... --bars 30s` -> "a length in seconds. use --seconds 30").

**Numbers:** `registry.number(tok, kind='float'|'int', unit='')` raises ValueError.
* float: mm/cm/m/km (metres; mm with `unit='mm'`), %, deg/degrees/°, 2x or x2, s/sec; bpm and px
  stripped. int: k = x1,000 and m = x1,000,000 (`50k`), px/fps/bpm/x stripped; % and lengths rejected.
* Thousands separators (`20,000`); float only: a decimal comma (`0,5`, `12,25`). nan/inf -> C3DError
  "size: 'nan' is not a number. use a number like 2, 0.5, 30%, 5cm".
* vec3: `x,y,z`, `x y z`, `(x,y,z)`, units per component, or three separate tokens.

**Colours** (`scene.parse_color`): a name in `NAMED_COLORS` (Chimera3D's own shades, every CSS
colour name, a few more models use; any case, spaces/`-`/`_` ignored: `Dark Blue` = `darkblue`;
dark grey is darker than grey, unlike CSS), hex (`#ff0044`, `#f04`, `#ff004480`), or r,g,b[,a]
(0-255, or 0-1 when no part is above 1; `rgb(...)` too). Anything else, a wrong part count, nan/inf,
a negative part or one above 255 is `C3DError("bad color '...'. use a name like red or gold, hex
like #ff0044, or r,g,b like 255,0,68")`, never an IndexError or a cut colour.

**Names** (`scene.unique_name(base, taken)`, used by `Scene.add`): the base is cleaned first
(`scene.clean_name`: letters of any script, digits, `_ . -`; a clean name is kept as it is, so
`C3D_CAM_hero` stays; other characters become `_`, ends are stripped, at most 48: `../../x` -> `x`,
`a;b` -> `a_b`); `Scene.rename` cleans names the same way. `Scene.load` renames only a stored name that
commands cannot type, a reserved word (`all`, `everything`, `and`, `with`) or a repeat, through
`unique_name` (a loaded scene's parents and active camera follow); a typeable name longer than 48
characters is kept, because `Scene.add` makes those (`<48-character base>2`). A taken base ending in a digit keeps all of it and gets `_2`, `_3` (`gray16` ->
`gray16_2`, `tiny_4x4` -> `tiny_4x4_2`); any other base gets `2`, `3` (`rock` -> `rock2`). `Scene.get`
reads `it`/`this`/`that` as the only object of the wanted kinds; a name that names nothing suggests
near names of the wanted kinds first ("did you mean"), else, when only some objects fit, names them
("points/splats here: photo_points, photo_splats"); an object of another kind is
`Scene.kind_error(o, kinds, verb)`: what it is, the objects that fit, and for points given to a mesh
command "for stray points: denoise <name>" (`transform.resolve` raises it too: clean, noise, smooth ...).

**Lines and scripts:** `split_line` / `split_script` treat an apostrophe inside a word (outside
quotes) as a letter (`text LET'S GO`), respect backslash escapes, and strip pasted prompts
(`c3d `, `./c3d `, `$ c3d `).

**Sessions and batches (cli.py):** `c3d do "a; b"` and `c3d run file` stop at the first error and
save once. Before a mutating step on a scene with unsaved changes the session snapshots it
(`Scene.copy()`); on any error the snapshot is restored (or the scene reloads from file), so a
failed step never saves half-done changes, while earlier steps are kept. Notes are appended to the
result as `(note; note)`. A command that puts a whole new scene in place (`Session.replace_scene`:
`open`/`load`) gets the note "replaced the scene: N objects gone, undo brings them back". An
unreadable scene file is a C3DError; a failed save puts the undo levels back. `--json` prints
`{ok, scene, results:[{step, ...}]}`, early errors included.

The scene is `--scene PATH`, else `$C3D_SCENE`, else `./scene.c3d` when the current folder has one
(older setups), else `<data>/scenes/scene.c3d` (`Session.scene_path` is worked out when first
needed, so `help` runs without a data folder). Undo levels are `.<scene>.undo1-3` beside it; a new
level is copied into a new `.c3d_<random>.tmp` file first (made new, written through its own descriptor),
so a stopped copy never becomes one and a link put beside the scene is never written through; the level
copy reads the scene only when it is a regular file (never through a link), the level gets its permissions
by `scene.copy_mode` (as `Scene.save` and `io._write_files` keep a replaced file's: only a file of this
user's, its group when the user may give it, never setuid), and `pop_undo` moves only regular files back
(never a link put at a level's name). Commands still load a scene path that is itself a link through it. In `main()`, SIGTERM
and SIGHUP unwind like Ctrl-C (exit 143 / 129): finally blocks run, so a save's temp file goes, a
Blender child is killed and temp folders are removed, and nothing is saved. A save removes
`.c3d_*.tmp` files (and `.<scene>.undo1.tmp`, which older versions used) older than 15 minutes left
beside the scene by a process that was killed outright.

**Scene files (`Scene.load`):** nothing is unpacked before the sizes are checked: the parts the
JSON names (counted once per reference) may unpack to at most max(64 MB, 100 x the file's size)
(our files are stored, not deflated), and an array header may not ask for more bytes than it
holds; each part is unpacked once. JSON of the wrong types (names, numbers, vectors, kinds) is
`C3DError("<path> is a damaged Chimera3D scene (why). ...")` at load, never an internal error in a
later command; a JSON null reads as the default.

**Data folder (config.py):** `data_dir()` never swaps a folder on an unplugged drive for one on the
system disk: a drive that is not connected (`/Volumes/<name>` that is no mount, `/media/...`,
`/mnt/...`, a missing drive letter) or a folder that cannot be made raises `DataDirError` (a
C3DError and an OSError): "the data folder ... is not there: its drive ... is not connected. plug
it in, or set CHIMERA3D_DATA=<folder> (like ~/Chimera3D_data) to work without it". Commands that
need it stop with that line; code that only skips an optional folder (user recipes, the font
index, '._' tidying) catches OSError and goes on; `doctor` shows it with `!!`, and also the scene's
path and the size of the scene and its undo copies. Temp folders and files of Chimera3D's own
(`c3d_blender_` / `c3d_decode_` / `c3d_draco_` folders, a .c3d being packed) go in `config.temp_parent()`:
the data folder's `scratch/` (the system temp folder only when the data folder is not there); a Blender
child gets `TMPDIR` inside its own temp folder, so a killed job never leaves files on the system disk.

**Settings and resolution:** `settings [--fps N] [--start N] [--end N] [--res WxH]` (alias
`timeline`). fps 1-240; `--end` also takes a length (30s, 2:15, 1.5min); `--res` takes WxH,
720p/1080p/4k/hd/fhd/qhd/uhd, square, vertical, a bare standard height or a:b (each side 16-16384,
at most 20:1); typed alone, `settings 1080p`, `settings 4k`, `settings 16:9`, `settings 30fps` and
`settings 30 fps` work too (`--res` has `accepts`; a bare a:b goes to `--res` only when it is a usual
aspect ratio, `commands_core.COMMON_ASPECTS`), and `settings 3:30` / `settings 30s` set `--end` (a song
length; `--end` has `accepts`). Resolution lives in `scene.meta['resolution'] = [w, h]`, read
with `Scene.resolution()` (default 1920x1080; `commands_core.scene_resolution` is that reading).
When `--start` moves, every camera move's params are renumbered (`io.convert.renumber_camera_params`)
so cuts, hits, beat_frames and frame_start/end stay scene frames. Changing fps while a camera holds
a move baked at another fps is refused ("run 'camclear X', change fps, then cammove again").

**Sidecars (exFAT):** macOS writes a `._name` AppleDouble file (1 MB on the SSD's 1 MB clusters)
beside every file it writes there. `config.tidy_sidecars(paths)` removes the ones next to paths
under the data folder (only real AppleDouble files, magic 00 05 16 07); the CLI runs it after every
written file and scene save. `doctor` counts what is left and `doctor --tidy` removes them all.

**Help and cheat sheet:** `help <words>` tries the hyphen-joined words, then the first word; an exact
command or alias wins over a group name and adds "more in [group]: ...". `cheat_sheet()` prints
`[group]` blocks of `name <pos> [pos] .. - summary` lines, each <= 100 characters, no word cut
(`sheet_line()` is public). docs/AGENTS.md is generated from it by `tools/gen_agents_md.py`.

## IO contract (chimera3d/io/__init__.py)

```python
load_file(path: str, name: str | None = None, **opts) -> Scene
    # .glb .gltf .obj(.mtl) .ply (mesh / points / 3DGS auto-detected) .splat .spz .stl .c3d
    # World transforms are baked into geometry on import (objects come in with identity TRS),
    # except cameras and lights, which keep their transforms. A skinned glTF mesh comes in static, in its rest
    # pose: Obj.meta["rig"] = {"bones", "animations"} says what its file had (info and the agent's scene summary
    # show it, export notes it), since Chimera3D keeps no skeleton, and no animations but camera moves
    # (animations: gltf.lost_animations, the ones that move anything else). Obj.rig_counts() reads it: a
    # hand-edited count that is not a whole number from 0 to 999,999,999 reads as 0 (left out of the wording),
    # never an error. The Studio asks before it writes over a glTF that has a skeleton (it reads the file's own
    # skins with gltf.rig_summary, counted as the reader counts them, not meta).
save_file(scene: Scene, path: str, objects: list[str] | None = None, fmt: str | None = None, **opts) -> dict
    # returns {"path", "format", "bytes" (main file), "files", "info", "total_bytes"}; fmt from the
    # extension when None
export_smallest(scene: Scene, out_base: str, objects: list[str] | None = None, target: str = "blender") -> dict
    # writes the smallest file that keeps the content for the target; returns
    # {"path", "format", "bytes", "candidates": [{"format", "bytes"}...], "files", "groups"}
```
Axis conversion at the file boundary:
* glTF and OBJ are Y-up: file (X, Y, Z) -> c3d (X, -Z, Y) and back. SPZ uses RUB, the same as glTF.
* PLY meshes and points, STL: Z-up, as-is.
* 3DGS PLY and .splat: the OpenCV frame by default (x right, y down, z forward): file (x, y, z) ->
  c3d (x, z, -y). A PLY `frame=` header comment (Chimera3D writes one) is honoured; `--frame zup`
  keeps the coordinates as-is.

## Command surface

76 commands (`c3d help` prints the live list, about 5,200 characters). Models do not get all of it:
docs/AGENTS.md (about 1,800 tokens) gives the 36 everyday commands with usage and lists the rest by
name, and `c3d agent` sends at most 16 tools per run (14 core verbs, up to 3 the request points at,
plus `c3d` and `recipe`). Recipes (`recipe <name>`) bundle common multi-step jobs.

## Facts from research (docs/research/*.md) that every builder must respect

* **Mixxer needs faces.** Its "Your Object" loader (`yours.py`) rejects vertex-only PLY, 3DGS PLY and
  glTF POINTS with "No surfaces in <file>". So the Mixxer deliverable is always a triangle mesh with
  vertex colours. A point cloud can be made Mixxer-safe as one tiny triangle per point (<= 21,845 points
  so the mesh stays <= 65,535 vertices). Mixxer has no Gaussian-splat support (splats are for Blender).
* **Mixxer-ready GLB profile** (`export --target mixxer`): glTF 2.0 binary with no required extensions;
  one triangle mesh; float32 POSITION; COLOR_0 as normalized UNSIGNED_SHORT VEC4 (glTF colours are linear and
  Blender keeps 8-bit sRGB: 16 bits land within 0.5/255, 8 bits banded dark photos);
  uint16 indices when <= 65,535 vertices (else uint32); no normals (smaller; Mixxer shades its own);
  Y-up in the file (comes out Z-up, front -Y in Blender); metres; node named `C3D_<slug>`;
  file `<slug>__mesh.glb` (a typed name gets `__mesh` too: `export rock_mixxer mixxer --obj rock` writes
  `rock_mixxer__mesh.glb`; another format asked for is written as GLB with a note); plain GLB, or a Draco GLB
  with `--draco` when Blender is on the computer (Mixxer loads through Blender's importer, which decodes it);
  aim <= 8 MB, never over 30 MB (Chimera's per-file limit is 32 MB). With meshes in the scene, `export
  mixxer` leaves points and splats out (named ones, or a scene with no mesh, become tiny triangles).
  Mixxer auto-fits size, but objects must be upright (Point Scan maps height to spectrum bands).
  COLOR_0 holds the photo/texture colours (no texture in the file). When an object came from a photo
  (`obj.meta['photo']['image']`) or has a texture, the picture is written beside the mesh as
  `<slug>__photo.png` (<= 2048 px) for Mixxer's "Your Picture" (Memory Scan takes both files).
* **Names:** never create objects/materials/nodes named starting with `MX_`, `MX `, `L_`, `CAM_`, `FX_` or
  `AUDIO_CTRL` (Mixxer reuses datablocks by those names). Exported node names use the `C3D_` prefix.
* **Colour encodings at the IO boundary:** glTF COLOR_0 linear; PLY uchar colours sRGB; OBJ `v x y z r g b`
  sRGB (Blender writes/reads it that way).
* **Blender 5.2.2 facts:** Python 3.13.13 + numpy 2.3.4, no Pillow/scipy. Render engines `BLENDER_EEVEE`,
  `CYCLES`, `BLENDER_WORKBENCH` (`BLENDER_EEVEE_NEXT` is an error). Vertex-only meshes render nothing;
  `bpy.data.pointclouds` renders in EEVEE/Cycles. glTF add-on 5.2.40 imports/exports Draco and meshopt and
  imports KHR_mesh_quantization. `Action.fcurves` is gone (use channelbags); GN modifier inputs via
  `mod.properties.inputs.Socket_N.value`; `use_auto_smooth` is gone. Mixxer renders EEVEE, AgX
  "Medium High Contrast", 24 fps, 1920x1080.
* **Chimera:** Heads run `run.py` under Chimera's own Python 3.9 with `-E -s` (stdlib only), in a sandbox:
  no network, no writes outside the run/cache/temp folders, SSD readable only when the probe lists it.
  Files <= 32 MB each, 64 MB per step. Chimera's chat 3D viewer shows plain GLB only (no Draco).
* **Depth models (Apache-2.0 / MIT only):** default Depth Anything 3 Small (metric-style depth +
  intrinsics), fallback Depth Anything V2 Small (relative disparity), quality option MoGe-2 ViT-S
  (point map + normals + mask). Weights live in `config.models_dir()` (SSD); they are never downloaded
  silently: only by an explicit `models fetch` command. CPU execution provider by default (measured faster
  than CoreML for these graphs on the M4 Pro).
* **Camera presets:** Mixxer's `bpmcams/beatloop.py` and `bpmcams/eduard.py` are pure Python and are copied
  verbatim (GPL-3.0-or-later) and verified against Mixxer's golden fixture. Default: no zoom/dolly pumps on
  the beat (the user's stated preference); lens punches are opt-in.

## Export targets and "smallest"

`export_smallest(..., target=)` only considers formats the destination can read:

| content | target `mixxer` | target `blender` (5.2.2 + our add-on) | target `web` (Chimera chat viewer) |
|---|---|---|---|
| mesh   | plain GLB (profile above), or Draco GLB with `--draco`; + `<slug>__photo.png` for photo/textured meshes | plain GLB, or Draco GLB with `--draco` when a Blender executable is available to encode it, or PLY | plain GLB (never Draco) |
| points | tiny-triangle mesh GLB (cap 21,845 pts, evenly thinned; the same builder as `points-to-mesh`) | PLY (binary, xyz float + rgb uchar + float radius), written as `<stem>__points.ply` beside other parts (no GLB POINTS: Blender's glTF import makes a vertex-only mesh that renders nothing; Chimera Splat's Import Point Cloud reads the PLY, and a GLB POINTS file too) | GLB POINTS (COLOR_0 16-bit when 8 bits would band the colours, + `_RADIUS`) |
| splats | convert to points -> tiny-triangle mesh | SPZ or 3DGS PLY, the smaller (`<stem>__splats` beside other parts; our add-on reads both; Blender 5.3 reads them natively) | GLB POINTS of splat centres |

The command prints every candidate it measured and why the winner won.

## Who owns what (parallel work: never edit a file you do not own)

Core files (scene.py, registry.py, cli.py, commands_core.py, config.py, plugins.py, tests/conftest.py)
belong to the lead unless a task hands them to you. If you need a core change, work around it in your
own module and describe the change you want in your final report.

# chimera3D

<p align="center">
  <img src="docs/images/chimera3d-icon.png" width="160" alt="Chimera3D icon: three silver triangles, all selected in orange, around red, green and blue axes, on a dark tile">
</p>

<p align="center"><strong>A 3D workspace that small local AI models drive with short commands, and a Studio for people to fix up what the models made.</strong></p>

Chimera3D is part of the Chimera family of apps,
[Chimera](https://chimera.engineering).

![Chimera3D Studio on the agents' scene: the CHIMERA logo selected with move arrows, a low-poly rock, a crate, a glass orb on a pedestal, a gold ring and a pink-to-blue point cloud. The objects are listed on the left, the logo's transform and chrome material are on the right, and History below lists an agent's change and then the hand edits, each as a c3d command](docs/images/studio.png)

<sub>The screenshots show a demo scene made with c3d commands.</sub>

A small 3D workspace that local AI models (2B-9B, through Ollama) and people drive with short commands
instead of Blender Python: `c3d decimate rock 0.3`, `c3d export rock mixxer`. It is pure Python (numpy and
Pillow; onnxruntime for photo -> 3D, fontTools for 3D text), needs no GPU and no Blender, and writes files
that Mixxer (the song -> audio-visualizer app built on Blender 5.2.2) and plain Blender 5.2 open directly.

It plugs into Chimera (the local-AI harness) three ways: its own agent loop (`c3d agent`), two Chimera
Heads (`heads/`), and a Blender extension (`blender/`).

**Chimera3D Studio** is the window for people (in a browser or as a Mac app): see what agents made as they
make it, then move, turn, resize, delete, recolour, light and save it, with every change shown as a
c3d command. It can also be embedded in other harnesses. See [docs/STUDIO.md](docs/STUDIO.md).

## Install

macOS and Linux (Python 3.11-3.13):

    ./install.sh                                         # data folder ~/Chimera3D_data
    ./install.sh --data-dir "/Volumes/Extreme SSD/Chimera3D_SSD"
    ./install.sh --dry-run                               # print the steps only

It finds Python 3.11+, makes `.venv` here (with copies instead of links on drives without links), installs
`requirements.txt` (numpy, Pillow, onnxruntime, fontTools, brotli; on a computer with no onnxruntime wheel it
installs the rest and says so: only photo -> 3D needs it), writes `chimera3d.json` with the data
folder (an existing one is kept; `--data-dir` changes only its `data_dir`), removes the macOS `._*` files an
exFAT drive leaves in `.venv`, and runs `c3d doctor`. Other options: `--python PATH`, `--wheels DIR`
(offline: `pip --no-index --find-links`), `--tests` (adds pytest), `--fresh` (new `.venv`).

Windows (PowerShell):

    powershell -ExecutionPolicy Bypass -File install.ps1 -DataDir D:\Chimera3D_data

Same steps (`-Python`, `-Wheels`, `-Tests`, `-Fresh`, `-DryRun`); it also writes `c3d.cmd`, the Windows
launcher. By hand: `python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt`.

Mac apps: `.venv/bin/python tools/make_mac_app.py` puts two apps in /Applications (`--only prompt|studio`,
`--to FOLDER`, `--dry-run`):

* **Chimera3D.app** opens the Chimera3D prompt in a Terminal window: commands without `c3d` in front
  (`add cube; color cube hotpink; render`), `see` opens the newest picture, `cd` sets the folder for file names,
  `exit` leaves. Elsewhere the same prompt is `python -m chimera3d.prompt` (with this folder on `PYTHONPATH`, as
  `c3d` sets it).
* **Chimera3D Studio.app** is the window for people: open what agents made (the agents' scene, a model file, or a
  3D result from a Chimera chat), see it in 3D and fix it by hand: move, turn, resize, delete a stray floor,
  recolour, materials, lights, then save it back or export it. Every change is a Chimera3D command, so agents and
  the Studio always agree. Elsewhere it is `python -m chimera3d.studio [FILE]` in a browser. `docs/STUDIO.md` has
  the details, and the API other harnesses can use to embed or drive it.

The apps keep only this folder's path: make them again after moving the folder.

Photo -> 3D needs a depth model once: `./c3d models fetch da3` (105 MB). The main Mac has all three on the SSD
(`models/da3-small`, `da2-small`, `moge2-vits`). `./c3d doctor` shows what this computer has.

## Quick start

    ./c3d help                                   # the cheat sheet: every command on one line
    ./c3d help decimate                          # one command's options
    ./c3d import rock.glb
    ./c3d decimate rock 5000
    ./c3d fit rock 2 height
    ./c3d export rock mixxer                     # -> <data>/out/rock__mesh.glb
    ./c3d do "text DROP --size 0.5; material drop neon hotpink; lights neon; render"
    ./c3d recipe photo-to-mixxer cat.jpg         # photo -> everything Mixxer and Blender need
    ./c3d agent "cut the rock to 5000 triangles and export it for mixxer"
    ./c3d undo                                   # up to 3 steps back

The scene lives in one file, `<data>/scenes/scene.c3d` (or `--scene PATH`, or `$C3D_SCENE`; a `scene.c3d`
already in the current folder is used as before), saved after every command (`do "a; b"` and
`run steps.txt` save once); `undo` goes back up to 3 saves. Results are one to three lines of facts; `--json`
prints them as JSON. Conventions: metres, Z up, the front faces -Y (as in Blender and Mixxer).

## Chimera3D Studio

Open the agents' scene, a model file or a 3D result from a Chimera chat, and fix it by hand. Select an object to
move, turn or resize it with handles, change its colour and material, or clean up a mesh. A point cloud gets its
own tools: point size, fewer points, strays removed, a crop. A rigged character gets a Rig section: play its
animations, fit its bones into the mesh, paint its skin weights, and straighten an A-pose into its T-pose. Render
makes a preview picture with the scene's own lights. History lists each change as its c3d command.
[docs/STUDIO.md](docs/STUDIO.md) has the rest.

![Chimera3D Studio with the point cloud selected: rotate rings around it, and on the right its point tools: point size, fewer points, strays and a crop](docs/images/studio-points.png)

![The Render a preview window over the Studio: the demo scene rendered from three-quarter view under the scene's pink and blue neon lights, with Show in Finder and Download below](docs/images/studio-render.png)

## The pipeline across Chimera computers

1. **A picture**: any computer with a picture Head makes one, or use a photo.
2. **Photo -> 3D**: `c3d recipe photo-to-mixxer photo.png` (or the `splat-gen` Head from any chat) runs a
   depth model and writes, in `<data>/out/<name>/`:
   `<name>__mesh.glb` (Mixxer's "Your Object": a coloured triangle mesh, Mixxer's GLB profile),
   `<name>__photo.png` (Mixxer's "Your Picture"), `<name>__points.ply` and `<name>__splat.spz` (Blender with
   the Chimera Splat extension; `splat=ply` for the standard 3DGS PLY, about 8x bigger),
   `<name>__load_in_mixxer.py` and a preview sheet. It prints the list with sizes. The Head ships
   `<name>__points.glb` and `<name>__splat.spz` instead (`as ply` in the words for PLY files).
3. **Refine**: commands (`decimate`, `fit`, `crop`, `denoise`, `color` ...), recipes (`shrink`, `lowpoly`,
   `fix`), the agent loop, or the `mesh-tweaks` Head from another computer.
4. **Mixxer**: run `<name>__load_in_mixxer.py` inside Mixxer with a song open (its Python console, or its MCP
   door `execute_blender_code`): it puts on Memory Scan (`CC_MEMORYSCAN`) and loads the mesh and the picture
   through Mixxer's agent kit (`mk.put_on`, `bpy.ops.mixxer.load_model`, `load_picture`), and packs the
   picture into the project. Or drop `__mesh.glb` on Mixxer's viewport with a "Your Object" Look on.
5. **Blender 5.2**: File > Import > glTF for the mesh GLBs; points (`__points.ply` or `__points.glb`) and
   splats (`__splat.spz` or `.ply`) with the Chimera Splat extension (Import Point Cloud, Import Splats:
   Blender's own PLY and glTF imports give loose vertices, which render nothing); camera moves from
   `c3d camexport` with the extension's Apply Camera JSON.

Big files stay on the data folder (the SSD on the main Mac); a recipe's folder is what you send.

## Commands

`c3d help` prints all 82; `docs/AGENTS.md` is the short guide written for models.

| group | commands |
|---|---|
| file | `import` `open` `export` `save` `info` `list` `new` `settings` `undo` `formats` |
| shapes, text | `add <shape>` (cube sphere ico cylinder cone torus plane ...), `text <words>` |
| edit | `move` `rotate` `scale` `fit` `size` `center` `ground` `upaxis` `face` `apply` `unrig` `duplicate` `array` `join` `separate` `delete` `rename` `hide` `show` |
| mesh | `decimate` `lowpoly` `clean` `merge` `normals` `fill-holes` `smooth` `subdivide` `solidify` `mirror` `cut` `noise` |
| rig (by hand) | `bones` `bone` (turn, move) `weights` (auto, paint, smooth, give, mirror, clean) `straighten`: a rigged character's bones and skin weights, as the Studio's Rig section edits them (not offered to the agent's models) |
| colour | `color` `gradient` `material` (matte glossy metal chrome gold glass neon toon unlit ...) `texture` `world` |
| light, camera | `light` `lights <rig>` `camera` `cammove <preset>` (62 beat-synced moves: all 52 of Mixxer's BPM, cameras-only and Eduard moves plus 10 basic ones; `campresets` lists the main 41, `campresets more` the other 21, `campresets every` all) `campresets` `camexport` `camclear` |
| points, splats | `sample` `downsample` `denoise` `crop` `pointsize` `points-to-mesh` `to-points` `splat-tune` |
| render | `render` `views` `turntable` `animate` (pure-numpy previews, no GPU) |
| photo | `photo <image> [mesh|points|splats|all]` `depthmap` `models` |
| recipes | `recipe <name> ...` `recipes` |
| help | `help` `ask` (words -> commands, used by the Heads) `agent` `doctor` `tools` `version` |

`export` writes the smallest file the target can read: `export rock` (Blender), `export rock mixxer`,
`export rock web` (Chimera's chat viewer). Errors say what to type instead.

## Recipes

Pre-made jobs of several commands (`c3d recipes`, details in `docs/RECIPES.md`):

| recipe | does |
|---|---|
| `mixxer-ready <file>` | clean, weld, normals, decimate under the Mixxer vertex budget, centre, ground, longest side 2 m (`size=`), export for Mixxer (`draco=yes`: a Draco GLB), preview sheet |
| `photo-to-mixxer <image>` | photo -> mesh + points + splats, clean, Mixxer GLB + photo PNG, points PLY, splats SPZ (`splat=ply`), Mixxer loader, ship list with sizes (`draco=yes`) |
| `photo-points <image>` | photo -> point cloud: PLY for Blender, a Mixxer mesh, preview |
| `photo-splats <image>` | photo -> Gaussian splats (SPZ, or `format=ply`), preview |
| `logo <text> [style=chrome|neon|gold|matte] [color=]` | 3D text, material, light rig, background, GLB, preview |
| `lowpoly <file> [tris]` | flat-shaded low-poly version, exported |
| `fix <file>` | clean, weld, fill holes, normals, exported as `<name>__fixed.glb` |
| `shrink <file> [mb=8]` | decimate (or thin points) until the export fits (MB of 1024 x 1024 bytes, as Chimera counts; `draco=yes`) |
| `preview [file]` | 2x2 views sheet and a turntable GIF |
| `showcase [preset] [bpm] [bars]` | light rig, camera move, animated preview, camera keys for Blender |

Values go in order, as key=value or as --key value: `c3d recipe logo DROP style=neon color=cyan`,
`c3d recipe logo DROP --style neon`; a quoted path with spaces is one value. Your own `.c3d` recipes can go in
`<data>/recipes/`.

## The agent loop

`c3d agent "<request>" [--model hydra:1.0] [--steps 12] [--host URL]` lets a local model
do a request with Chimera3D's commands as native Ollama tools (think off, temperature 0, 8K context): at most
16 tools made from the command registry (the everyday verbs, `c3d` for any other command line, `recipe`),
the same bytes every turn; a system prompt of short rules, the cheat sheet, the commands that fit the request
and the scene as it is; each result fed back as facts (with the command that fixes a wrong size, an object
under the floor, or a camera move calmer or faster than asked). Guards stop the circles small models go in:
a fit or scale the request does not ask for, a `normals flip` that would turn a closed mesh inside out, a
second `upaxis` (its refusal names the `-z` flip that still runs) and a fourth change by one command to one object
are not run, and a recipe keeps a size the run already set. `upaxis <obj> y` on a model the request says lies on
its face runs as `-y`, and `upaxis <obj> z` right after a result that says it looks upside down as `-z`. A request
for Mixxer gets a fact after each change while no Mixxer file is written (with the export line) and one reminder
if the model answers before it; an answer that names a line a result offered but no step ran is asked about once,
and run when the model names it again. It
stops when the model answers, after `--steps` commands, on the same error twice, or when the model repeats a
call that changed nothing or that a guard refused. The scene is saved once at the end (one undo step) and a
transcript is printed. Inside the agent, `undo`, `models` with anything but `list` (`models fetch` downloads,
in any spelling) and another `agent` are refused with a note to the model, also inside a recipe.

Measured with `tools/eval_agent.py` on the 33 requests in `tests/agent_tasks.json` (28 used while tuning,
5 held out; machine checks on the final scene and files), one model at a time on the M4 Pro: hydra:1.0
passes 33 of 33 (13 of 23 before tuning; about 6 s a request), qwen3.5:2b 33 of 33 (18 of 23 before, when
it also ran on to the step limit; about 2 s a request); both pass the 5 held-out requests.
`docs/agent-eval.md` has every run, what each change fixed and what is left. Any Ollama model with tool
support works; the tool definitions and the guide for models (`docs/AGENTS.md`) are made from the command
registry. Without `--host`, the agent uses `$OLLAMA_HOST` (as Ollama's own command line does), else
`http://localhost:11434`.

## Blender extension

`blender/chimera_splat`: photo -> depth mesh, point cloud and Gaussian splats inside Blender 5.2, splat and
point-cloud importers, Export for Mixxer, and Chimera3D camera moves. Build, install and use:
`blender/README.md`.

## Chimera Heads

`heads/splat-gen` (photo -> Mixxer files, points, splats) and `heads/mesh-tweaks` (decimate, resize, recolour
a model from words) let any computer in a Chimera pool use Chimera3D: `heads/README.md`
(`heads/install.sh`). Their words are read by the ask command (fixed rules, `chimera3d/words.py`): sizes, turns and
facing words, colours and looks, lights and light rigs, camera moves with their tempo and length, camexport,
repairs, "under N MB" (recipe shrink), 3D text (two lines: "NIGHT on top and SHIFT underneath"); mesh-tweaks
also reads `model-folders.txt` (see its README).

## Storage

The data folder holds everything big: `models/` (depth models), `out/` (exports, recipe folders), `renders/`,
`scenes/` (the scene and its undo copies), `cache/`, `scratch/`. It is `$CHIMERA3D_DATA`, else `data_dir` in
`chimera3d.json` (next to `c3d`, written by the installer) or `~/.chimera3d/config.json`, else
`~/Chimera3D_data`. A configured folder on a drive that is not plugged in is never swapped for one on the system
disk: commands that need it stop and say so (plug the drive in, or set `CHIMERA3D_DATA`), and `c3d doctor`
marks it with `!!`. `$CHIMERA3D_MODELS` points at another models folder.

On the main Mac the data folder is the external SSD, `/Volumes/Extreme SSD/Chimera3D_SSD` (exFAT, 1 MB
clusters: every file takes at least 1 MB). macOS adds a `._name` file beside every file written there;
Chimera3D removes the ones next to files it writes (recipes also in an `out=` folder elsewhere), and
`c3d doctor --tidy` removes the rest.

## Python

    from chimera3d import run
    ok, results = run("import rock.glb; decimate rock 0.3; export rock mixxer", scene="job.c3d")

## Tests

    .venv/bin/python -m pytest tests -q -p no:cacheprovider      # everything (uses temp folders)
    .venv/bin/python tools/eval_agent.py --report docs/agent-eval.md   # the agent on real models (Ollama)
    .venv/bin/python tools/gen_agents_md.py                       # refresh docs/AGENTS.md from the registry

## Licences

- Chimera3D: GPL-3.0-or-later (the full text is `LICENSE` in this folder), because the camera presets
  (`chimera3d/cameras/beatloop.py`, `eduard.py`, `mixxer_helpers.py`) are ported from Mixxer, which is
  GPL-3.0-or-later.
- Inter font (`chimera3d/assets/fonts/`): SIL Open Font License 1.1 (`OFL-1.1.txt` there).
- Depth models (downloaded by `c3d models fetch`, not part of this folder): Depth Anything 3 Small and Depth
  Anything V2 Small, Apache-2.0; MoGe-2 ViT-S, MIT.
- Python packages: numpy (BSD-3-Clause), Pillow (MIT-CMU), onnxruntime (MIT), fontTools (MIT), brotli (MIT).

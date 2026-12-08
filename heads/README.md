# Chimera3D as Chimera Heads

Two Heads (shared tools any computer in a Chimera pool can call) that run Chimera3D:

| Head | Takes | Gives back | For |
|---|---|---|---|
| [`splat-gen`](splat-gen/README.md) "Point cloud and splats from a photo" | one picture + words | `<name>__mesh.glb` (Mixxer's Your Object), `<name>__photo.png` (Your Picture), `<name>__points.glb`, `<name>__splat.spz` (`as ply`: the 3DGS PLY, about 8x bigger) | step 2 of the pipeline below |
| [`mesh-tweaks`](mesh-tweaks/README.md) "Mesh tweaks: decimate, resize, recolour" | a GLB/OBJ/PLY/STL + words, or words alone | the edited file: plain GLB, or OBJ/PLY/STL, the smallest, or `<name>__mesh.glb` for Mixxer | step 3; 3D text and simple shapes from words |

Other files: `c3d_headkit.py` (the shared Head runtime, standard library only), `install.sh`,
`tools/rank_heads.py` (routing simulator), `tools/gate_check.py` (replays Chimera's "should this Head handle
it?" check on local Ollama).

## The pipeline: "I want a visual for my EDM song with a Chimera"

1. **A picture.** Any computer with a picture Head (Z-Image) makes it: "a neon city at night, wide shot".
2. **Picture to 3D.** Right after the picture, say "turn it into a point cloud for my EDM visual"
   (Chimera's "picture above" sends the last picture to a Head that makes `model/*`), or attach a photo
   and say what you want. **splat-gen** runs on a computer that has it and the depth models. Words about a
   song, a visual or Mixxer make the Mixxer pair (`__mesh.glb` + `__photo.png`); "points" or "splats" make
   just those (the reply then says "For Mixxer, ask for the mesh"); no kind named makes all four files.
   Measured below: about 1 s for a 768 x 512 photo.
3. **Fix and refine.** splat-gen reads edit words in the same run ("a depth mesh for my EDM visual, 20k
   triangles, 3 metres wide" runs `photo`, `decimate ... 20000`, `fit ... 3 width`, the Mixxer export), so
   most refining needs no second step. For more, **mesh-tweaks** takes the GLB: from a program (a
   `run_plugin` step, below), from Settings > Heads > Try (its API accepts any file), from
   `chimera --plugin-test`, or by its name from a folder in its `model-folders.txt` ("decimate
   test_photo__mesh to 20k triangles and export for mixxer"). A chat can't attach a GLB to a Head and has no
   "model above" yet. A size limit ("under 8 MB for mixxer") runs the shrink recipe; lights and a camera move
   asked for ("with club lights and a slingshot camera move at 128 bpm") travel in the GLB.
4. **Ship to the main computer and render.** The chat keeps the files (`sessions/files/<chat>/`); the
   smallest Mixxer GLB is usually 0.3-2 MB. Mixxer's own Head takes songs, not meshes, so today you drop
   `<name>__mesh.glb` on Mixxer's viewport (Your Object: Point Cloud Scan, Memory Scan ...) and load
   `<name>__photo.png` as Your Picture, or use the kit call in `docs/research/mixxer-ingest.md` section 6.5.
   In plain Blender 5.2.2: File > Import > glTF 2.0 for `<name>__mesh.glb`; `<name>__points.glb` with Chimera
   Splat's Import Point Cloud (it keeps the points' colours and radii; Blender's glTF import makes a
   vertex-only mesh that renders nothing, or drops the colours) and the splat SPZ (or PLY) with its Import
   Splats (`blender/README.md`).

A program on the main computer can run steps 2-3 without a chat (the pattern Chimera's own game-asset
maker uses): `POST http://<hub>:7480/v1/steps` with `Authorization: Bearer <token from config.json>` and

    {"kind": "run_plugin", "plugin": "splat-gen", "private": true, "purpose": "visual for Wraith",
     "input": {"request": "a depth mesh for Mixxer, 20k triangles", "return": "files",
               "image": {"name": "city.png", "data_base64": "..."}}}

then read `GET /v1/steps/<id>/events` (SSE `file` events carry the files as base64) and send the GLB on
to `mesh-tweaks` the same way, with `"options": {"commands": ["decimate all 10000"], "format": "mixxer"}`
or plain words. Sending `options` means no model reads the words.

## Install (per computer)

    ~/Desktop/Chimera3D/heads/install.sh                    # both Heads into this computer's Chimera
    ~/Desktop/Chimera3D/heads/install.sh --cache-on "/Volumes/Extreme SSD/Chimera3D_SSD/cache"
    ~/Desktop/Chimera3D/heads/install.sh --data-dir /tmp/chimera-test --dry-run   # try it elsewhere first

It copies `plugin.json`, `run.py` and `README.md` into `<Chimera data>/plugins/<id>/` (and mesh-tweaks'
`model-folders.txt` when the copy there has none: your edits stay), writes this
Chimera3D folder into `chimera3d_home.txt` beside them, optionally links `<Chimera data>/plugin-cache/<id>`
to the SSD (writes through that link work inside the sandbox), runs the probe and asks a running Chimera to
rescan. Each computer needs its own Chimera3D with a `.venv`; splat-gen also needs a depth model
(`c3d models fetch da3`, 105 MB, once). Chimera can also find the Heads in place: add
`~/Desktop/Chimera3D/heads` to `CHIMERA_PLUGINS`.

**Lending.** With Settings > Heads' lending on, Chimera lends every Head whose `plugin.json` doesn't say
`"lend": false`, and it counts computers registered under other owner names as other people. splat-gen is
lent: it only reads the picture it is sent. mesh-tweaks says `"lend": false` (since 0.1.2), as Chimera's own
Heads that hand out files do: it can send back a model named from its `model-folders.txt` (`{data}/out` and
`~/Downloads`), and a name it can't find is answered with those folders and up to six file names in them.
Tick it in Settings > Heads to lend it anyway.

**The SSD.** With `--cache-on`, both Heads need that drive. Chimera 1.1.0 re-checks a Head every 10 minutes,
or when its `plugin.json` changes (install.sh touches it); a rescan alone doesn't. So for up to about 11
minutes after the SSD is unplugged, Chimera still offers the Heads, and a run fails with `mkdir <Chimera data>/plugin-cache/<id>:
file exists`, which means the drive is gone. After it is plugged in again, the Heads say "can't run here"
for up to 10 minutes. Settings > Heads > Try re-checks a Head at once (do it for each Head), and so does
running install.sh again. If the cache folder on a plugged-in drive was deleted, the probe says so and
`install.sh --cache-on <dir>` makes it again.

## How a run works

```
Chimera (/usr/bin/python3 -E -s run.py <out>, sandboxed)
  run.py            finds Chimera3D ($CHIMERA3D_HOME, chimera3d_home.txt, the folder it sits in, ~/Desktop/Chimera3D)
  c3d_headkit.py    reads stdin, saves the attached file into <out>/.work, then runs in Chimera3D's .venv:
      python -m chimera3d do 'open "<file>"; ask "<words>" --out <out>/.work/files --opts <options>' \
          --scene <out>/.work/<name>.c3d --json
  ask               words -> canonical command lines (chimera3d/words.py), run one by one; progress per line
  c3d_headkit.py    copies the files the commands wrote (<= 30 MB each, <= 60 MB in all) into <out>,
                    prints {"ok", "summary", "files"}; removes .work
```

* **The reply** (`summary`) says what each command did, the files with their sizes as Chimera's chat counts
  them (1024 bytes a KB, KB under 1 MB: `wraith.glb 23 KB`, `test_photo__mesh.glb 1.9 MB`), and what was not
  done: "Not done (not understood): add a slingshot camera move." for the parts no rule read, "Words not
  used: ..." for words left over, "Note: ..." for the rest (a Mixxer file holds no lights; give a size).
* **Words write only into the run.** With `--out` (always, in a Head) `ask` reads command lines in the words
  (`c3d ...`, `views ~/x.png`, `recipe logo HI out=~/x`) like other words: a picture, a camera JSON or a
  recipe's files land in the run's folder; `models fetch` (a download), `agent` and the like are not run.
  `options.commands` (a program's own lines, which Chimera's chat never fills) run as written.
* **Named models** (mesh-tweaks): with nothing attached, an edit that needs a model looks for the model the
  words name in the folders of `model-folders.txt` beside `run.py` (`{data}/out` and `~/Downloads` by
  default; five levels deep; one folder at a time, so macOS asks about Downloads only when it is needed).
  The probe lists those folders read-only; the reply ends "Used <file> from <folder>". Chimera never lets a
  Head read its own data folder, so files a chat received must be saved into one of these folders first.

* **Inside the sandbox** Chimera3D gets `CHIMERA3D_DATA=<CHIMERA_CACHE>/data` (never the SSD directly) and
  `CHIMERA3D_MODELS=<depth models folder>` (read-only). The probe lists in `sandbox.read`: the Chimera3D
  folder, its `.venv`, the `.venv`'s real base Python (the symlink chain and `pyvenv.cfg` home, e.g.
  `/opt/homebrew/Cellar/python@3.12/.../Versions/3.12`), the models folder and (mesh-tweaks) the model
  folders.
* **Probe**: `have:false` with the reason when Chimera3D, its `.venv` (numpy, Pillow; onnxruntime for
  splat-gen), a depth model (splat-gen) or the SSD behind a linked cache is missing.
* **Exit codes**: 0 done; 1 Chimera3D crashed (its log is `<cache>/last-job.log`); 2 the request or file
  can't be done (never retried: the error says what to ask instead); 3 can't run on this computer
  (`retryable: true`, Chimera tries another computer).
* **Progress**: one line per command as it starts, and a heartbeat after 8 s of quiet (Chimera wants one
  every 20 s). Stop (SIGTERM to the process group) ends the Chimera3D child too.
* **No network** (works on Chimera 0.10.0, which refuses `"network": "local-ports"`, and on 1.1.0). Files for
  the chat are plain GLB (no Draco), which its 3D viewer shows. `gpu` is false: the depth model runs on the
  CPU (measured faster than CoreML on the M4 Pro).
* **Options** a small model fills from the words only fill what the words left open, and only when the
  words mention them (`words.filter_options`). Checked with Chimera's own options prompt on this Mac's
  fastest model (qwen3.5:2b, 2026-12-06): it fills one edit per request and missed "in gold" and the second
  edit in "decimate to 5k and 2 metres tall", which the word rules read; 0.2-2 s a request. It also filled
  `op: shape` for "what is a polygon?" and `op: decimate` for "is this model too big?", so `op` (the edit
  itself) is kept only when the words ask for that kind of edit (`words.OP_SAYS`), and never for a question;
  and it filled `text: "my band logo"` and `"DJ Name"`, so text that only describes the letters is refused
  with "3D text needs its words".
* **Inputs**: GLB, glTF, OBJ, PLY (mesh, points or 3DGS), STL, SPZ, .splat, sniffed by their bytes. A Draco
  GLB is decoded by headless Blender inside the sandbox (tested: 0.7 s).
* **Cache**: what a run writes into `<cache>/data` goes after the run (another run of the same Head may be
  going on at once, so only this run's files and leftovers older than two hours are removed); the last
  run's log stays in `<cache>/last-job.log`.

## Names and routing

Chimera ranks Heads by words: a request word found in `name + id` scores 3, in tags 2.5, summary 1.5,
when_to_use 1, and -1.5 when found only in when_not_to_use outside brackets; matching is by substring. An
id like `chimera3d` scores +3 on every request with "chimera" or "3d" in it. So:

* the edit Head is **`mesh-tweaks`**; no routed field contains "chimera", and "3d" appears only in
  mesh-tweaks' `when_to_use` (1 point, below the 0.25 cut alone);
* "Songs, music videos, visualizers or visuals for a song" stand outside brackets in mesh-tweaks'
  `when_not_to_use`, so those words count against it;
* splat-gen keeps `visualizer` (a picture plus "a visualizer for my song" is its job, step 2) and dropped
  the `3dgs` tag (it gave every "3d" picture request +2.5). Its `when_to_use` names a visual for a song or
  track made from the picture, so "song" adds 1 point there; it is only a candidate when a picture comes with
  the words, so words alone about a song still go to Mixxer.
* splat-gen has `mixxer` in its tags (since 0.1.3). In a pool, Heads within 0.2 of the best match are reordered by
  their star ratings, so with "mixxer" only in its summary, "make a mesh of this for mixxer" (picture) went to
  FX2's better-rated hunyuan3d-glb-mac (0.50 against 0.67). With the tag it is 0.83, outside that band. Its
  `when_to_use` ends "or to put it in Mixxer. Not to add particles onto the picture itself.", so the gate says
  no to "add particles to this picture" and yes to "turn this photo into particles" and "put this in mixxer"
  (0.1.3 had only the particles sentence, and the gate then said no to "put this in mixxer").
* mesh-tweaks 0.1.2's `when_to_use` says a new low poly thing described in words is for a Head that makes 3D
  things. Its tags ("low poly", "polygons") rank it first for "make a low poly tree" (1.00), and before this
  sentence the gate said yes, so a request a 3D model or picture Head would have taken came back "That edit
  needs a 3D file". Its `when_not_to_use` also names album covers, posters, banners or flyers and anything to
  draw, so "make an album cover with the text WRAITH in chrome letters" ranks mesh-tweaks behind the picture
  Heads (Mixxer first, whose gate says no, then Z-Image) and "draw a red sphere on a table" doesn't rank it. The
  cost: any request naming an album cover, poster or banner leaves mesh-tweaks out, even "make 3d text for my
  album cover"; "3d text that says WRAITH" alone still reaches it.

`python3 heads/tools/rank_heads.py --markdown` (Chimera 1.1.0's ranking, without ratings or the gate) on
2026-12-06 with our Heads (mesh-tweaks 0.1.2, splat-gen 0.1.4), the Chimera repo's Heads and the Heads installed
on this Mac. In a pool, star ratings reorder Heads within 0.2 of the best match; the simulator leaves them out:

| Request | Input | Ranked Heads (relevance) | Expected |
|---|---|---|---|
| I want a visual for my EDM song with a Chimera | words | mixxer-visualizer 0.75 | not ours (Mixxer) |
| I want a 3d visual for my edm song with a Chimera | words | mixxer-visualizer 0.75 | not ours (Mixxer) |
| make a visual for my song | words | mixxer-visualizer 0.75 | not ours (Mixxer) |
| a music visualizer for Wraith with dark storm clouds | words | mixxer-visualizer 1.00, mixxer 0.75 | not ours (Mixxer) |
| render a visualizer for my track with chimera | words | mixxer-visualizer 0.67, comfyui-image 0.42, mixxer 0.42 | not ours (Mixxer) |
| what key is Wraith in? | words | mixxer 0.42 | not ours (Mixxer) |
| edit my song so it is shorter | words | none | not ours |
| make a picture of a dragon | words | zimage-mac 0.50, zimage-win 0.50, comfyui-image 0.42, mixxer-visualizer 0.25 | not ours (picture Head) |
| make a 3d model of a dragon | words | none | not ours (3D model Head or a chat) |
| what is a polygon? | words | **mesh-tweaks** 0.42 | not ours (the gate says no to questions; the Head refuses them too) |
| make 3d text that says WRAITH | words | **mesh-tweaks** 0.75, comfyui-image 0.42 | mesh-tweaks |
| 3d letters of my artist name in gold | words | **mesh-tweaks** 0.75, mixxer 0.25 | mesh-tweaks (asks for the words) |
| make a red sphere 2 metres wide | words | **mesh-tweaks** 0.75, mixxer 0.25 | mesh-tweaks |
| decimate this model to 5000 triangles | words | **mesh-tweaks** 0.67 | mesh-tweaks |
| make it half the triangles and 2 metres tall, red, export for mixxer | words | **mesh-tweaks** 1.00, mixxer 0.75, mixxer-visualizer 0.50 | mesh-tweaks |
| convert this glb to obj | words | **mesh-tweaks** 1.00 | mesh-tweaks |
| make rock low poly | words | **mesh-tweaks** 0.83 | mesh-tweaks |
| make a low poly tree | words | **mesh-tweaks** 1.00 | not ours (a 3D model or picture Head, or a chat: the gate says no) |
| make an album cover with the text WRAITH in chrome letters | words | mixxer 0.67, comfyui-image 0.42, zimage-mac 0.42, zimage-win 0.42 | not ours (picture Head) |
| draw a red sphere on a table | words | comfyui-image 0.83, zimage-mac 0.42, zimage-win 0.42, mixxer 0.25 | not ours (picture Head) |
| decimate it to 20k triangles | gltf-binary | **mesh-tweaks** 0.92 | mesh-tweaks |
| make it 2 metres tall and export for mixxer | gltf-binary | **mesh-tweaks** 0.67 | mesh-tweaks |
| export this for blender as the smallest file | gltf-binary | **mesh-tweaks** 0.33 | mesh-tweaks |
| make it smaller and red | gltf-binary | **mesh-tweaks** 0.25 | mesh-tweaks |
| render this model in mixxer for my song | gltf-binary | none | mesh-tweaks or nothing |
| make my logo in 3d letters | words | **mesh-tweaks** 0.58 | mesh-tweaks (asks for the words) |
| export my chat as a pdf | words | none | not ours |
| make a mixxer visual for my song | words | mixxer-visualizer 1.00, mixxer 0.67 | not ours (Mixxer) |
| turn this photo into a point cloud | png | **splat-gen** 1.00, hunyuan3d-mesh 0.25 | splat-gen |
| gaussian splats of this | png | **splat-gen** 0.92 | splat-gen |
| make a depth mesh of this for mixxer | png | **splat-gen** 1.00, hunyuan3d-glb-mac 0.50, hunyuan3d-mesh 0.50, hunyuan3d-mac 0.42 | splat-gen |
| make a mesh of this for mixxer | png | **splat-gen** 0.83, hunyuan3d-glb-mac 0.50, hunyuan3d-mesh 0.50, hunyuan3d-mac 0.42 | splat-gen (ahead of better-rated 3D model Heads) |
| add particles to this picture | png | **splat-gen** 0.42 | not ours (the gate says no) |
| make this into a visualizer for my edm song | png | **splat-gen** 0.58 | splat-gen (gate decides) |
| I want a visual for my EDM song with a Chimera | png | **splat-gen** 0.58 | splat-gen or nothing (gate decides) |
| make a 3d model of this | png | hunyuan3d-mac 1.00, sf3d-mac 1.00, hunyuan3d-mesh 0.92, hunyuan3d-win 0.92 | a 3D model Head, not splat-gen |
| turn this room into a 3D scene | png | room-3d 1.00, hunyuan3d-mesh 0.50, **splat-gen** 0.42 | room-3d |
| make a music video from this picture | png | none | not splat-gen |
| remove the background | png | perspective-shadow 0.42, room-3d 0.25 | not splat-gen |

Against the research template (id `chimera3d`, name "Chimera3D quick 3D edits") with only the Chimera
1.1.0 repo's Heads: "I want a visual for my EDM song with a Chimera" went to chimera3d 0.50 (alone),
"I want a 3d visual ..." to chimera3d 1.00, "render a visualizer for my track with chimera" to chimera3d
0.50 first, "make a 3d model of a dragon" to chimera3d 0.67. With mesh-tweaks and splat-gen: none of those
reach our Heads. Note that with only the repo's built-in `mixxer` Head (no `mixxer-visualizer`), "I want a
visual for my EDM song with a Chimera" reaches no Head at all: Mixxer's own `when_not_to_use` says
"songs" outside brackets (a fix for the Chimera repo, not for these Heads).

Re-run the simulator after any wording change: `python3 heads/tools/rank_heads.py`.

### The gate

The ranking only decides who is asked first. Chimera then asks a helper model (Hydra 1.0 when the pool has
it) "Should this tool handle the request?" with the Head's name, summary and `when_to_use`; it judges a
picture sent with words on the words alone. Words right after a picture reply are first offered, in an "edit
the picture" frame, to the best picture editor (Z-Image on this Mac, comfyui-image in the pool), unless they
hold a 3D hint (3d, mesh, model, glb, gltf, obj, sculpt, print, rig) or a video hint; only after its no is the
"3D model" frame asked of the first Head that makes 3D files. `python3 heads/tools/gate_check.py` replays the
picture case and that 3D frame on local Ollama (`--model qwen3.5:2b` for the fallback), with Chimera's
8192-token context (`ctxBucket`), for 42 requests; it doesn't replay the editor's frame (see Known limits). With splat-gen 0.1.1's `when_to_use` (point
clouds and splats only), hydra:1.0 said no to every music-visual wording sent with a picture: "I want a visual
for my edm song with a Chimera", "make a visualizer for my track with this", even "turn this into a 3D visual
for my EDM song", so those went to the next Head in the ranking (a 3D model Head) or to a chat model. 0.1.2
names a visual for a song or track made from the picture, whatever it shows. On 2026-12-06, after installing
the Heads on this Mac, a check found three more gate mistakes. hydra said yes to mesh-tweaks for "make a low
poly tree" and four like it (0.1.1), and yes to splat-gen for "add particles to this picture" (0.1.2). In the
pool, "make a mesh of this for mixxer" went to another Head (the stars above). A second check found that
0.1.3's particles sentence made the gate say no to "put this in mixxer" with a picture. With mesh-tweaks 0.1.2
and splat-gen 0.1.4: hydra:1.0 42 of 42 as expected; qwen3.5:2b 41 of 42 (it says yes to "what is this?" after
a picture, as before). Ten wordings were tried for mesh-tweaks' sentence on 21 low-poly, shape, text and
named-file cases: the old `when_to_use` had 5 misses on hydra and 1 on qwen; the one kept has 0 on hydra and 1
on qwen (no to "decimate test_photo__mesh to 20000 triangles and export for mixxer"). Wordings that named "a 3D
model Head" did as well on hydra, but put "model" in `when_to_use`, which made "make a 3d model of a dragon" a
mesh-tweaks candidate. Words with "video" or "animate" after a picture are asked about a video Head first; with none
installed, the 3D frame says yes for "animate it for my song" (0.1.1 did too) and, since 0.1.2, for "make a
music video from it", where splat-gen's files are the first step of a Mixxer video.

On 2026-12-06 (Ollama 0.40.15), while hydra:1.0 was loaded at 8192 tokens with a 15-minute keep-alive, every
request that needed another copy (hydra at another context size, or qwen3.5:2b) got no answer, though hydra
was idle, until hydra was unloaded (`ollama stop hydra:1.0`). gate_check.py asks for 8192 like Chimera, so it
uses the copy Chimera loads instead of asking for another.

## Tested

`chimera --plugin-test` (Chimera 1.1.0, its macOS sandbox), each run with a fresh scratch `--data-dir`, on this
Mac (M4 Pro, 24 GB), 2026-12-06 (third pass). Heads in place (`heads/<id>`), then installed with
`install.sh --data-dir <scratch> --cache-on <SSD scratch>`. Sizes as Chimera's chat counts them (1024 bytes a KB):

| Head | Input | Result |
|---|---|---|
| both | the probe | `have: true`; reads: Chimera3D, `.venv`, `.venv/bin`, the Homebrew python@3.12 chain, the SSD models folder; mesh-tweaks also its model folders |
| mesh-tweaks | words: `make 3d text that says "WRAITH" in gold, 2 metres wide` | `wraith.glb` 23,620 B (23 KB), 0.6 s |
| mesh-tweaks | rock.glb (81,920 tris) + `decimate it to 5k triangles, 2 metres tall, make it red and export for mixxer` | `rock__mesh.glb` 82,844 B: 81,920 -> 5,000 tris, 2 m tall, red; 0.9 s |
| mesh-tweaks | rock.glb + `options.commands: [decimate rock 0.3, rotate rock z 90, ground rock]` | `rock.glb` 546,768 B (534 KB), 0.9 s |
| mesh-tweaks | rock.glb + `decimate it to half and give me the smallest file`, `format: smallest` | `rock.glb` 908,688 B (887 KB), 0.8 s |
| mesh-tweaks | rock.glb + `make it red and convert it to obj` | `rock.obj` 4.8 MB + `rock.mtl` 178 bytes |
| mesh-tweaks | rock.glb + `make it under 500kb for mixxer` | `recipe shrink`: `rock__mesh.glb` 473,612 B (was 1.26 MB), 0.9 s |
| mesh-tweaks | car.glb (one object called Cube) + `make it smaller than 8 MB for mixxer` | `car__mesh.glb` 20 KB, already under; never scaled |
| mesh-tweaks | `make a red sphere and add a slingshot camera move` | `sphere.glb` 40,920 B with the camera and its animation, 0.6 s |
| mesh-tweaks | `make 3d text that says WRAITH in gold, 2 metres wide, with club lights and a slingshot camera move at 174 bpm` | `wraith.glb` 39,080 B: text, 5 lights (`KHR_lights_punctual`), the camera move |
| mesh-tweaks | broken.stl (open, inside out) + `broken.stl has a hole and is inside out. Repair it and save it for Blender.` | clean, weld, 1 hole filled (+96 tris), normals recalculated; `broken.glb` 22 KB |
| mesh-tweaks | rock.glb + `views /tmp/x/escaped_views.png`; + `c3d camera cam; camexport /tmp/x/escaped_cam.json` | `escaped_views.png` 314 KB / `rock__camera.json` 542 bytes in the reply; nothing in /tmp/x |
| mesh-tweaks | rock.glb + `c3d models fetch da3` | refused ("no 3D edit found"), nothing fetched |
| mesh-tweaks | a PNG | "Send a GLB, OBJ, PLY or STL file. A photo goes to splat-gen ..." |
| mesh-tweaks | rock.glb + `what is a polygon?` | "That is a question, not a 3D edit ..." |
| mesh-tweaks | `decimate it to 5000 triangles`, no file | "That edit needs a 3D file (GLB, OBJ, PLY or STL), and a chat can only send pictures ... Or name a model in <the model folders> (model-folders.txt beside this Head)" |
| mesh-tweaks, installed | `decimate test_photo__mesh to 20000 triangles and export for mixxer`, no file; `model-folders.txt` = one scratch folder | `test_photo__mesh.glb` 316 KB, "Used test_photo__mesh.glb from <folder>/sub", 0.8 s; the cache on the SSD has no `._` files |
| splat-gen | test_photo.png (768 x 512), no words | `test_photo__mesh.glb` 2,026,336 B (1.9 MB, 64,114 verts), `__photo.png` 334,790 B (327 KB, RGBA), `__points.glb` 3.8 MB (199,654 points), `__splat.spz` 1,323,060 B (1.3 MB, 199,654 splats; it was `__splat.ply` 10.7 MB before the sweep made SPZ the default, `as ply` still gives it); 7.3 MB in all (was 16.7 MB); 1.7 s |
| splat-gen | test_photo.png + `I want a visual for my EDM song with a Chimera` | `__mesh.glb` 1.9 MB + `__photo.png` 327 KB; 1.3 s; the reply has no "words not used" |
| splat-gen | + `make a point cloud of this` | `__points.glb` 3.8 MB, "For Mixxer, ask for the mesh."; 1.2 s |
| splat-gen | + `gaussian splats and a point cloud with 300k points, keep the background`, options `output: splats, points: 300000` | `__points.glb` 5.7 MB (299,490 points) + `__splat.spz` 1.5 MB (1,615,945 B, 249,696 splats: the cap is 250,000; the PLY was 13.3 MB); 1.7 s |
| splat-gen | + `a depth mesh for my EDM visual, 20k triangles, 3 metres wide` | `__mesh.glb` 345 KB (123,830 -> 20,000 tris, 3 m wide) + `__photo.png`; 1.7 s |
| splat-gen | + `a depth mesh for my EDM visual, under 1 MB` | `recipe shrink`: `__mesh.glb` 958 KB (was 1.93 MB) + `__photo.png`; 1.7 s |
| splat-gen | no picture | "Attach the photo or picture to turn into points, splats or a depth mesh." |

The mesh GLB is the Mixxer profile: triangles, COLOR_0, no normals, no required extensions, node `C3D_<name>`,
at most 65,535 vertices. `tests/test_heads.py` runs `run.py` directly with fake stdin JSON (probe,
words, GLB edits, commands, smallest, OBJ+MTL, bad inputs, too-big files, Stop, heartbeat, the photo with
transparent pixels dropped, the reply's "not done" part, lights and camera moves in the GLB, size limits,
words that name other folders, named models); `tests/test_words.py` covers the word rules with 190+
phrasings.

### Re-tested after the review (2026-12-06)

The independent review fixed the word rules and the Head kit (see `tests/test_words.py` and
`tests/test_heads.py`, section "review fixes"), then ran these again through `chimera --plugin-test`
(Chimera 1.1.0, sandboxed, scratch `--data-dir`), Heads in place and installed with the cache linked to the SSD:

| Head | Input | Before the review | After |
|---|---|---|---|
| mesh-tweaks | `make 3d text that says Hello` | `h.glb`: the letter H (mixed case was cut to its capitals) | `hello.glb`, "Hello", 0.3 s |
| mesh-tweaks | rock.glb + `is this model too big?`, options `op: decimate` (what qwen3.5:2b fills) | decimated to half | exit 2, "That is a question, not a 3D edit ..." |
| mesh-tweaks | `what is a polygon?`, options `op: shape` | made a cube | exit 2, the same refusal |
| mesh-tweaks | `make my logo in 3d letters` | "no 3D edit found ... Or type a command (help)" | exit 2, "3D text needs its words ... like: 3D text that says \"WRAITH\"" |
| mesh-tweaks | rock.glb + `grow it by 20% and save it as ~/Desktop/big_rock.glb` | (scaled to 20%) | `scale rock 1.2`; `big_rock.glb` in the reply (no write outside the run) |
| mesh-tweaks | splat-gen's `test_photo__mesh.glb` + `decimate to 20k triangles and export for mixxer` | `test_photo__mesh__mesh.glb` | `test_photo__mesh.glb` about 300 KB, 0.9 s |
| mesh-tweaks | rock.glb + options `commands: "decimate rock 0.3; ground rock"` (one string) | "That edit needs a 3D file" | `rock.glb`, 0.3 s |
| splat-gen, mesh-tweaks | installed, cache linked to an SSD folder | `._last-job.log`, `._data` (1 MB each) left in the cache | none left |

Also fixed: a word of 40 digits, dots, dashes or accented letters hung the word rules (an exponential
file-name pattern; 20 characters 0.05 s, 40 over 5 s); "the letters", "the text", "the logo" followed by
any word made new 3D text of it ("make the letters red" made the text "red"); "reduce the size by 30%"
decimated; the parser's own placeholder marks in the words crashed it.

## Known limits, and what would close them

* Right after a picture reply, words without a 3D hint go to the picture editor first, and Hydra says yes to
  it for "make it a point cloud", "make gaussian splats of it" or "turn it into particles", so splat-gen is
  never asked. These do reach splat-gen: "make a point cloud of it for mixxer", "make a depth map of it",
  "make a 3d point cloud of it", "turn it into a 3D visual for my EDM song", or the picture attached again.
  The fix is in Chimera: add point, cloud, splat, gaussian, particle and depth to the 3d use's hints
  (`pictureUses` in app/plugin_chat.go).
* When this Mac ranks Heads alone (not in a network, or the hub can't be reached), every Head has the same
  stars, and ties go by id. Then "paint a red cube" and lettering on a picture ("make a banner with the text
  FRIDAY NIGHT in neon letters", "make a logo with the text WRAITH") reach mesh-tweaks before Z-Image, and
  Hydra says yes: you get 3D letters or a cube instead of a picture. In the pool, Z-Image's rating puts it
  first.
* In the pool, "make a red cube" ties with FX4's comfyui-3d ("red" is inside its "textured" tag) and goes to
  it on its uses, so a GPU model makes the cube instead of mesh-tweaks; "make a red sphere 2 metres wide" still
  goes to mesh-tweaks (0.75). Shape names in mesh-tweaks' tags would fix it, but "sphere" holds "here" and "torus" holds
  "us", which would then score on unrelated requests.
* With no helper model to ask, Chimera runs the first Head without asking when its relevance is at least
  0.75: "make a low poly tree" (mesh-tweaks 1.00) would then get mesh-tweaks' "That edit needs a 3D file".
  Hydra is on every computer in this pool.
* `rank_heads.py` leaves out star ratings, which reorder Heads within 0.2 of the best match in a pool.

* A chat can attach only pictures to a Head, and there is no "model above": mesh-tweaks gets 3D files from
  programs, Try, `--plugin-test`, or by name from its model folders. A small Chimera change (a "model above"
  path like `song_above.go`) would let "now decimate it to 20k" follow a splat-gen reply.
* Mixxer's Head takes no mesh. A toolkit command such as `mixxer video <song> <look> --object x.glb
  --picture x.png` and a Head input for it would let a pool finish the visual without hands.
* The `mixxer` Head in the Chimera repo drops "a visual for my song" requests (its `when_not_to_use` has
  "songs" outside brackets).
* The word rules give one fixed reading to ambiguous words ("twice as wide" stretches the width only;
  "upside down" turns about the axis the model faces along); what they skip is listed in the reply.

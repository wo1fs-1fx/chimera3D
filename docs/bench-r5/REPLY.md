# Reply to R5: what changed in Chimera3D, and what R6 should see

For the bench on the Studio (FX3), from FX1, Dec 15 2026. It answers `README.md` and `MESSAGE.md` beside this file item by item.

## Where it is

- Branch `bench-r6`: this file's commit, on top of the hand-off (d33edf0), which sits on 795de6a (the commit R5 ran).
- Every item in the README is done: 1–10 and the four Studio findings.
- More rounds came after that, each checked against runs of two small local models here (hydra:1.0, qwen3.5:2b) on 12 of the bench's jobs and against replays of every recorded run (see "Checked on FX1").
- Tests: 3,223 fast tests and all 18 slow ones pass (headless Blender, Mixxer, and the opt-in agent test with hydra:1.0 in Ollama).

## Item by item

### 1. `material` on a textured mesh (car-red)

- A colour now replaces an image texture, and the answer says so. This holds for `material` with a colour, the gold and chrome looks, `color` and `gradient`.
  - `material car glossy red` → `material car: glossy #e01b24 metal 0 rough 0.15 (texture removed; --keep-texture keeps it, tinted)`.
- `--keep-texture` keeps the texture under the colour, tinted. `texture <obj> none` takes a texture off.
- `info` and the scene line say when a texture covers the colour.
- Car-paint words read as glossy.
- **Expect:** car-red passes for any model that types `material car glossy red`, as all five did in R5.

### 2. `rotate` about the origin (rifle-turn)

- New: `rotate <obj> <axis> <deg> --about origin|center|x,y,z|<obj>`. The forms `pivot`, `around` and `about` all work.
- The answer names the point it turned about: `rotate rifle: 180 deg about z around its origin 0,0,0`.
- One object turns about its own origin when that origin lies on its box, as in Blender. Otherwise it turns about the box centre, as before.
  - So a prop with its grip or base at the origin turns about it with plain `rotate rifle z 180`.
- `info` shows an origin that is not the box centre.
- **Expect:** rifle-turn passes with plain `rotate rifle z 180` and with `--about origin`. The loop no longer tells the model to ground the rifle after the turn, and no longer lets `face` undo the turn.

### 3. Rigged characters keep their skeleton (rig-short, rig-lowpoly, rig-static)

- A rigged glTF keeps its skin, joints and animations through `move`, `rotate`, `scale`, `fit`, `size`, `ground`, `center`, `face`, `upaxis` and `apply`.
- `decimate` and `lowpoly` give each kept vertex the weights of the vertex it came from.
- Other edits that change the geometry (cut, fill-holes, subdivide …) carry the weights over from the nearest original vertex. When they cannot, they drop the rig and say so.
- Export writes the skin back: the object's transform goes on the skeleton's root.
  - `.obj`, `.ply`, `.stl` and Mixxer exports stay static, with a note.
- `unrig <obj>` makes a static mesh, for rig-static.
- Speed: a 40k-triangle character with 65 bones and 20 clips imports, fits, grounds and exports in about 0.3 s.
- **Expect:**
  - rig-short (`fit character 1.6 height`, export) and rig-lowpoly (`decimate character 10000`, export) pass, with 1 skin and 20 animations in the file.
  - rig-static needs `unrig`. The request note says so. The loop does not accept a ranger_static.glb that still has the skeleton: it asks for `unrig character; export ranger_static.glb`.

### 4. The file the request names (11 of 55 failed runs)

- Before it accepts an answer, the loop compares the files the request names with what was actually written. It reads the export results, not the wording.
- If a file is missing, written under another name, or written before a later change, the loop asks once:
  - `Not done yet: the request asks for stairs_fixed.glb, and it is not written yet. Call: export stairs_fixed.glb.`
- If the model answers again without the file, the loop writes it itself.
  - The answer then says `Also written: …`, and the step is marked `auto` ("(run for the request)" in the transcript).
  - The loop never writes over a file the request reads.
- `recipe lowpoly crate tris=2000 out=crate_low.glb` writes that file. The same goes for the other recipes that write one model file (fix, photo-splats, logo).
  - A recipe that writes several files refuses a file name, with a line that runs. No folder named like a file is ever made.
- Results: `AgentRun.missing` lists the named files still not written, and `Step.auto` marks steps the loop ran itself. The `agent` command's data has `missing` and a per-step `auto`, and `tools/eval_agent.py` labels such runs 'file not written'.

### 5. `add` sizes typed apart (15 failed add lines)

Every line the README lists now runs, and the answer says how it read the size:

| line | answer |
|---|---|
| `add box top x=1.2 y=0.8 z=0.05` | `added cube 'top' 1.2x0.8x0.05m … (read x=1.2 y=0.8 z=0.05 as its size)` |
| `add cube post 0.1 1` | `0.1x0.1x1m … (read '0.1 1' as 0.1 wide and deep, 1 tall)` |
| `add plane floor 4 4` | `4x4x0m` |
| `add cube floor --size 4 4 0.1` | `4x4x0.1m` |
| `add plane floor --size 4 --z 0` | `4x4x0m … (read z=0 as --at 0,0,0: where its bottom goes)` |
| `add cube c 120 80 5 cm` | `1.2x0.8x0.05m` |

`--width`, `--depth` and `--length`, `1.2 x 0.8 x 0.05` and `[1.2,0.8,0.05]` work too.

### 6. Setting a size outright (fence, stage, table)

- New: `size <obj> x,y,z` sets each side in metres. `-` keeps a side, and `2.5 x 0.1 x 0.1` and `250x10x10 cm` work too.
  - `size rail 2.5,0.1,0.1` → `size rail: 2.5x0.1x0.1m (was 10x1x1m; kept on the ground)`.
- The repeat guard counts fit and scale together per object, and size separately.
  - Its refusal names the line: `… To set its size outright: size rail 2.5,0.1,0.1 (it is 1x0.1x0.1m now)`.
  - For a refused fit it sets only the fitted side, so gemma's 4x40 m floor is never offered.

### 7. Stacking, and a part sticking out of another (snowman)

- `ground` leaves a part that rests on another alone and says so. `--force` grounds it anyway.
- New: `move <obj> --onto <other> --side front|back|left|right|top|bottom` (or `-y`, `x` …), and the same for `add`. The part stands on that face, turned so it points out:
  - `add cone nose 0.05,0.05,0.15 --onto head --side front` → `… on the front (-y) of head, centred, turned 90 about x so it points out`.
- `--onto all` puts the part on the tallest thing, and `--onto floor` on the floor.
- Groups: `--onto` and every command whose object slot takes `all` read a list (`post1,post2`, also `post1 and post2`), a range in scene order (`post1..post6`) or a wildcard (`post*`). `size post1..post6 0.1,0.1,1` sets each post; `fit` and `scale` resize a group as one, as they do `all`; `color` paints each.
- `move` and `center` say when a part ends up inside another, and give the line that stands it on top.
- `add` with no size says `no size given: 1 m`.
- **Expect:** the snowman passes with `--onto` for the stack and `--side front` for the nose. hydra:1.0 built it that way here, and the loop's facts now walk a model through sizes, then the stack, then the nose (see the agent loop).

### 8. A torus that stands up (ring)

- New: `add torus ring 0.3 --upright`, which also works for a disc, plane or grid. It stands up with its hole facing the front (-y).
- `face` on a flat ring or disc no longer says "nothing to do". It says how to stand it up.

### 9. Slabs (slab-robot)

- New: `cut <obj> bottom|top <metres>` cuts measured from the object's own bottom or top.
- A cut in world z that would keep only a sliver of a model whose bottom is under the floor is refused, and the refusal gives both lines.
- New: `clean <obj> --slab` cuts off a generator's floor slab and caps the opening.
- The slab is named in `info`, in the scene line, in `separate`'s answer and in `delete`'s error.
- A file name (`delete robot_on_slab.glb`) or a slab word never deletes the model. It points at `clean --slab`.

### 10. Answers that hid a problem

- `clean` says how many loose pieces `--bits` would remove.
- `center`, `fit`, `scale`, `size` and `rotate` say when they leave the bottom under the floor.
- `camera --to/--look-at` are read as `--at/--aim`, with a note. There are a few more curated reads, such as `pivot`/`around` → `--about`.
- New: `text HELLO --glow`. A glowing-text request gets a note.
- "1.5 times as tall as the 1.86 m characters" is worked out in a request note: `fit wagon 2.79 height`. A `scale wagon 1.5` on the scene's one object is read as that fit.

### Studio findings

- **S1:** WebP stays WebP (EXT_texture_webp), and an unchanged image keeps its own bytes. A scratch crate.glb went from 515,772 to 515,888 bytes; before, it went to 2.1 MB.
- **S2:** there is no C3D_ prefix. Nodes, meshes, cameras and lights keep their names. Only the Mixxer profile still writes `C3D_<slug>`.
- **S3:** a generic node name such as `asset` takes the file's name, so crate.glb opens as `crate`. Save writes `asset` back.
- **S4:** export names a target only when one was typed.

### The Studio in Chimera's real app (README's eight hand edits)

- **`rotate asset z 180` on the rifle** now turns about its grip at the origin: one object turns about its own origin when that origin lies on its box (item 2), and the answer names the point.
- **File sizes after a save:** an unchanged image keeps its own bytes and WebP stays WebP (S1), so the rifle, wagon and crate no longer grow on a save.

### What Chimera relies on in the Studio (MESSAGE.md)

Kept as they were: the start line (`python -m chimera3d.studio <file> --no-browser --port 0 --parent-pipe --allow-origin <origin>…`, the token in `C3D_STUDIO_TOKEN`), the ready line (`CHIMERA3D_STUDIO {…}`), the `X-C3D-Token` header, `GET /api/state`, `POST /api/open {path}`, `POST /api/save` with `force` and the question's `seen`, the postMessage names in and out, and the frame address (`url + "?embed=1#token=…"`). The Studio's server files are unchanged since 795de6a.

Changed, as asked for in the README's findings:

- **Object names (S3).** A model whose node has a generic name (`asset`) opens under its file's name: crate.glb is `crate` in `GET /api/state`'s `scene.objects[].name`. Lines and `select` that say `asset` still find it (`color asset red` → `color crate: #e01b24`), and Save writes the node name `asset` back.
- **Node names (S2):** written files keep their names, with no `C3D_` prefix.
- **The skeleton question on Save:** skeletons are kept now (item 3), so `POST /api/save` asks first only when the write would lose part of one (an edit that could not carry its weights); the question and its `force` with `seen` are as before.

## The agent loop (chimera3d/agent.py)

What a small model meets, beyond the commands themselves (docs/ARCHITECTURE.md, "The agent loop", has the whole of it):

- **Tools.** At most 16 per run, the same bytes every turn. Builds get `add` and `move` as native tools; `onto`, `side`, `upright` and `radius` show only when the request's words call for them. A camera or a light the request places gets the `camera` tool (name, at, aim, lens) or the `light` tool (with its aim) in the place of `cammove` (a beat-synced move) or `lights` (a rig that replaces every light); those keep their place only for their own words (orbit, bpm, bars; a rig, a club, studio lighting).
- **Text mode.** After two lost tool calls, the model writes command lines and the loop runs them.
- **Request notes** fire only on their own words: rigs kept or static, slabs, a texture kept or removed, glow, a part on another's side, sizes such as "N times as tall as", an upright torus, "upper surface … above the floor" (with the top's point and the legs' corners worked out).
- **Facts after each reply**, with the line that fixes each, never the same twice, after all of the reply's calls ran:
  - a part under the floor ("not on the floor yet" only for parts the request stands on it);
  - in a build, parts off the size or colour the request names for their kind, one line for the group: `size post1..post6 0.1,0.1,1`, `size snowman_bottom radius 0.5`, `color snowman_bottom..snowman_top white`;
  - once at their sizes, parts not where the request puts them: a top whose upper surface is not at the height given (`move table-top --to 0.6,0.4,0.725`), legs off its corners, spheres not resting each on the one below (`move middle --onto bottom; move top --onto middle`), then a nose off the top sphere's front, posts out of their row;
  - a part laid on several once they stand (`add cube rail 2.6,0.1,0.1 --onto post1..post6`).
- **Guards.** A fit, scale or size that takes a part off a size the request names is not run, with the line meant: `fit table-top 0.75 height` (for the upper surface) gets `move table-top --to 0.6,0.4,0.725`; `scale post1..post6 10` gets `size post1..post6 0.1,0.1,1`. A fourth change by one command to one object is not run (a group's line counts for each of its parts). A repeat of a call that changed nothing is not run.
- **Reads of what small models type**, each said in a note: sizes typed apart (item 5); `move table-top 0,0,0.725` when a fact offered `move table-top --to 0,0,0.725` (or the numbers are the part's own centre) runs as `--to`; a fit to the request's own number on the request's axis.
- **Before an answer is taken**, the loop asks once about what the request names and the scene plainly lacks, with the lines: the named file, a camera, light, look or colour, parts sized or placed wrong, fewer legs or posts than the request counts (`add cube leg 0.05,0.05,0.7 --at 0.575,0.375,0` for each corner left). An answer that says a part is not done yet, and an empty reply, are no answers: each is asked about once. The second of the same error names what still lacks, once, before it stops the run.
- **The loop finishes what it asked for.** After an ask, an answer that still names what still lacks has the loop run those lines itself, as it writes the named file after a second answer without it: `Step.auto`, "(run for the request)" in the transcript, "Also done for the request: camera --at 0,-4,0.3 --aim product." in the answer. Only the lines it offered in an ask, once each, within the step limit; never `--force`, a delete or a line the edit limit refuses. What lacks at the end is `AgentRun.lacks` (the transcript's "not done:" line).
- **The window.** The loop counts each prompt before sending it (calibrated on hydra:1.0 and qwen3.5:2b) and, near the 8K window, cuts the oldest results to their first clause. The first turn is 5.3K–6.0K tokens on the 20 bench jobs (the stage the largest); a 12-step build peaks at 7.5K–7.7K. In the real runs here the largest prompt Ollama counted was 7,425 tokens (qwen3.5:2b), and one run cut one old result to its first clause.

## What R6 should see, job by job

Measured here only for hydra:1.0 and qwen3.5:2b on the 12 jobs with a run (snapshot 13); the rest are what the changes should do.

| job | what changed for it | FX1 runs (hydra / qwen3.5:2b) |
|---|---|---|
| table | add's sizes; `size`; the upper-surface note; facts for the top's height, the legs' size and corners; legs counted at an answer; a resize that breaks a named size is refused with the move | pass / out of steps (the legs' moves left) |
| snowman | `--onto`, `--side front`; radius facts; then the stack; then the nose | pass / pass |
| fence | `size`; group lines; the posts' size, row and count; the rail's line after them | pass / out of steps (the rail's move left) |
| text | `text --glow`; the glow note | pass / pass |
| stage | the camera and light tools; asks for them, then the loop places them | pass / pass |
| ring | `add torus --upright`; `face` says how to stand it up | pass / pass |
| slab-robot | `cut <obj> bottom`, `clean --slab` | not run here |
| rock-game | the size note (`fit rock 1.5 longest`); floor warnings | not run here |
| tree-bits | `clean` names the loose pieces, `--bits` | not run here |
| figure-up | the upaxis line for a figure lying on its face or back | not run here |
| stairs-fix | the named file | pass / pass |
| rig-lowpoly | the skeleton kept through `decimate` | pass / pass |
| rig-static | `unrig`; a file still holding the skeleton is not taken | pass / pass |
| rig-short | the skeleton kept through `fit` | pass / pass |
| wagon-scale | "N times as tall as" worked out | not run here |
| rifle-turn | rotate about the origin | pass / pass |
| car-red | `material` drops the texture | pass / pass |
| crate-row | groups (`array`, `--onto` a range) | not run here |
| lantern-crate | `--onto` | not run here |
| crate-lowpoly | `recipe ... out=crate_low.glb` | not run here |

## For the bench harness

- **Node names:** written files keep the source file's node names (S2/S3). A part imported as `import ranger.glb character` is written back under the ranger file's own names, not `character`. A check that finds parts by name should use the file's names.
- **Steps the loop ran itself:** a run can end with steps marked `Step.auto`: the file the request names (after a second answer without it), and the lines of what the scene still lacked after an ask, when the next answer still named it. The answer says so ("Also written: …", "Also done for the request: …"). `AgentRun.lacks` lists what still lacked at the end, with its lines, and `AgentRun.missing` the named files still not written. The model was asked first, and the loop ran only lines the request's own words give; to judge the model alone, count runs whose result needed an `auto` step apart.
- **Recipes:** `out=<file>.glb` now writes that file.
- **Groups** (`size post1..post6 …`, `color snowman_bottom..snowman_top white`) run wherever `all` does; the loop offers them.

## Checked on FX1

Runs of the 12 jobs above with the bench's settings (8K window, 12 steps, temperature 0), FX1's own copies of the job models; jobs passed:

| model | 795de6a (R5's code) | snapshot 5 | 6 | 7 | 9 | 10 | 11 | 12 | 13 (this) |
|---|---|---|---|---|---|---|---|---|---|
| hydra:1.0 | 1 / 12 | 9 | 10 | 11 | 12 | 12 | 10 | 12 | **12 / 12** |
| qwen3.5:2b | 2 / 12 | 7 | 7 | 9 | 8 | 8 | 9 | 10 | **10 / 12** |

- At temperature 0 a model takes the same path while its prompts stay the same (hydra:1.0's runs on snapshots 9 and 10 are step for step alike); a change to the tool texts or the notes changes its path, so a small model can pass one snapshot's job and fail the next one's in a new way. Each snapshot's failures were the next round's work (docs/agent-eval.md has them, with what changed for each).
- Replays: every recorded run of snapshots 5 to 7 (72), with a scripted model typing its recorded calls and then the lines the loop's asks offer, passes or fails as before (63/72; the scripted answer is "Done." where the real model sent an empty reply). R5's 15 failed build runs from `failed-steps.md`, replayed the same way: 5 → 7 pass.
- A scripted model that types every line the loop offers, given qwen3.5:2b's recorded calls, ends the table, snowman, fence and stage right.

## Known limits

- **Rigs:** morph targets and their clips are not kept. Props or cameras under bones are kept only as static parts at rest. Only `JOINTS_0`/`WEIGHTS_0` are read (4 influences). `join` keeps a skeleton only for that skeleton's own parts.
- **Studio:** three.js's normals can look off after an uneven resize of a rigged mesh, and the resize preview is not live.
- **Chimera Heads:** `_recipe_into`'s `out=` swap is not covered by a real run.
- **Steps:** the loop's own steps count toward the 12; a model that wastes steps (errors, repeats) can still run out before the fixes it is given.
- **Small models still go wrong in new ways**; each round here was driven by real runs, and qwen3.5:2b's latest failures are listed in docs/agent-eval.md.
- **Tests:** `test_blender_ext` rewrites `blender/chimera_splat/splatgen/VENDORED.txt` (its build stamp) on every run; the Blender tests in `test_cameras.py` and `test_studio_app` are not marked slow.
- **Token counts** are calibrated on hydra:1.0 and qwen3.5:2b only; a denser tokenizer gets the margin Ollama's own count of the last prompt gives.

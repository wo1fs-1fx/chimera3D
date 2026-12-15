# Agent eval

Chimera3D's agent loop (`c3d agent`, chimera3d/agent.py) on the user's local models, scored by `tools/eval_agent.py` on the requests in `tests/agent_tasks.json`: each task builds its scene, the model works on it through Ollama (native tools, think off, temperature 0, num_ctx 8192, at most 12 steps), then machine checks read the saved scene and the files. A task passes when every check passes. One model at a time on the M4 Pro (24 GB). Re-run: `.venv/bin/python tools/eval_agent.py --label <name> --report docs/agent-eval.md`. (The sweep2 row was added by hand: its results were in the sweep's scratch folder, `scratch/phase3/sweep/eval/sweep2__*.json`, removed in the final cleanup; with the draco recipe option listed in the recipe tool, hydra:1.0 failed the held-out spotlight task, so the recipe tool leaves draco out.)

## Pass rate by run

| run | what changed | hydra:1.0 | qwen3.5:2b |
|---|---|---|---|
| before | first tool set | **13/23** (57%), 1.5 steps, 6s a task | **18/23** (78%), 4.9 steps, 4s a task |
| v2 | nudge, c3d list, recipe input/options, repeat guard | **14/23** (61%), 1.1 steps, 6s a task | **15/23** (65%), 5.6 steps, 4s a task |
| v3-short | hints, json-text calls, no examples, css colours, floor facts, short done cue | **17/23** (74%), 1.2 steps, 5s a task | **17/23** (74%), 1.5 steps, 2s a task |
| v3-todo | as v3-short, done cue restates the request | **19/23** (83%), 1.3 steps, 6s a task | **20/23** (87%), 2.6 steps, 2s a task |
| v4 | v3-todo + plan nudge, recipe file fill, floor facts, export file help | **21/23** (91%), 1.3 steps, 6s a task | **22/23** (96%), 2.3 steps, 2s a task |
| v5 | v4 + per-request tools, recipe --flags, geometry-aware repeat guard | **22/23** (96%), 1.3 steps, 6s a task | **20/23** (87%), 3.0 steps, 4s a task |
| after | v5 + done cue puts answering first | **23/23** (100%), 1.3 steps, 5s a task | **21/23** (91%), 2.7 steps, 2s a task |
| review | review fixes: repeat guard lets an undone step run again, undo note, more call shapes, recipe values, mixxer-ready order; 5 held-out tasks added | **28/28** (100%), 1.3 steps, 6s a task | **26/28** (93%), 2.2 steps, 3s a task |
| review2 | review + the recipe a request names is pointed out, an option nested in another is read | **28/28** (100%), 1.3 steps, 6s a task | **26/28** (93%), 2.1 steps, 3s a task |
| review3 | review2 + one more chance after a reply Ollama cannot read (yup-upright also checks the height) | **28/28** (100%), 1.3 steps, 6s a task | **26/28** (93%), 2.2 steps, 3s a task |
| phase3 | phase 3: guards (unasked resize, inside-out flip, 4th edit, 2nd upaxis), fit on the request's axis, recipe keeps the run's size, light/denoise hints, calm/fast move facts, NAMED_COLORS; 5 new tasks | **33/33** (100%), 1.3 steps, 6s a task | **33/33** (100%), 1.8 steps, 2s a task |
| sweep2 | the recheck sweep: face/pose hints, upaxis -y for 'on its face' and -z after 'looks upside down', the Mixxer file fact and reminder, an answer naming an unrun offered line is asked about (and run when named again), photo recipes for a picture + points/splats/Mixxer, draco left out of the recipe tool | **33/33** (100%), 1.3 steps, 6s a task | **33/33** (100%), 1.8 steps, 3s a task |

## Tasks: before and phase3

Cells: pass (steps run), or the failure modes.

| task | hydra:1.0 before | hydra:1.0 phase3 | qwen3.5:2b before | qwen3.5:2b phase3 |
|---|---|---|---|---|
| decimate-fit-mixxer | FAIL: missing export/file | pass (3) | pass (12) | pass (4) |
| logo-neon | FAIL: wrong material, wrong colour | pass (1) | pass (12) | pass (2) |
| lights-cam-128 | pass (3) | pass (2) | pass (12) | pass (2) |
| fix-broken | pass (1) | pass (3) | pass (2) | pass (4) |
| recolor-red | pass (1) | pass (1) | pass (1) | pass (1) |
| yup-upright | pass (1) | pass (1) | pass (1) | pass (3) |
| photo-mixxer | pass (1) | pass (1) | FAIL: repeated a call, missing export/file | pass (5) |
| half-size | pass (1) | pass (1) | pass (1) | pass (1) |
| turn-90 | pass (1) | pass (1) | pass (1) | pass (1) |
| export-ply | pass (1) | pass (1) | pass (1) | pass (1) |
| gold-ring | pass (1) | pass (1) | pass (1) | pass (1) |
| text-two-lines | pass (1) | pass (1) | pass (12) | pass (1) |
| center-floor | FAIL: no tool call, not centred, not on the floor | pass (2) | FAIL: repeated a call, not on the floor | pass (2) |
| lowpoly-1000 | FAIL: command errors, not flat shaded | pass (1) | pass (2) | pass (1) |
| orbit-10s | pass (1) | pass (1) | pass (1) | pass (2) |
| shrink-1mb | FAIL: command errors, missing export/file | pass (1) | pass (5) | pass (3) |
| dark-blue-world | FAIL: wrong background | pass (1) | pass (2) | pass (1) |
| row-of-posts | FAIL: no tool call, too few copies, wrong spacing | pass (1) | FAIL: command errors, wrong spacing | pass (3) |
| import-fit | pass (2) | pass (2) | pass (2) | pass (2) |
| scatter-points | FAIL: no tool call, wrong point count | pass (1) | FAIL: same error twice, wrong point count | pass (1) |
| sunset-render | FAIL: missing export/file | pass (2) | pass (2) | pass (2) |
| gradient-tower | FAIL: wrong gradient | pass (1) | FAIL: ran out of steps, wrong gradient | pass (1) |
| mixxer-ready-file | pass (1) | pass (1) | pass (2) | pass (1) |
| copy-right (held out) | - | pass (1) | - | pass (1) |
| spotlight (held out) | - | pass (1) | - | pass (1) |
| web-export (held out) | - | pass (1) | - | pass (1) |
| glass-vase (held out) | - | pass (1) | - | pass (1) |
| lift-ball (held out) | - | pass (1) | - | pass (2) |
| wide-mixxer-smallest | - | pass (3) | - | pass (3) |
| dark-grey-rock | - | pass (1) | - | pass (1) |
| warm-key-light | - | pass (1) | - | pass (1) |
| stray-points | - | pass (1) | - | pass (1) |
| fast-cam-140 | - | pass (1) | - | pass (2) |

## Failure modes: before

- **hydra:1.0**: missing export/file (3), no tool call (3), command errors (2), wrong material (1), wrong colour (1), not centred (1), not on the floor (1), not flat shaded (1), wrong background (1), too few copies (1), wrong spacing (1), wrong point count (1), wrong gradient (1)
- **qwen3.5:2b**: repeated a call (2), missing export/file (1), not on the floor (1), command errors (1), wrong spacing (1), same error twice (1), wrong point count (1), ran out of steps (1), wrong gradient (1)

## Failure modes: phase3

- **hydra:1.0**: none
- **qwen3.5:2b**: none

## What the models ran (phase3)

### hydra:1.0

- decimate-fit-mixxer pass: `decimate rock 5000; fit rock 2 height; export --target mixxer --obj rock` (answered)
- logo-neon pass: `recipe logo text=DROP style=neon color=pink` (answered)
- lights-cam-128 pass: `lights club; cammove slingshot --bpm 128 --bars 8` (answered)
- fix-broken pass: `clean vase; fill-holes vase 100; normals vase recalc` (answered)
- recolor-red pass: `color box red` (answered)
- yup-upright pass: `upaxis statue y` (answered)
- photo-mixxer pass: `recipe photo-to-mixxer image=photo.png` (answered)
- half-size pass: `scale vase 0.5` (answered)
- turn-90 pass: `rotate bench z 90` (answered)
- export-ply pass: `export scan.ply blender` (answered)
- gold-ring pass: `material ring gold` (answered)
- text-two-lines pass: `text 'HELLO|WORLD' --size 0.5 --depth 0.2 --color white` (answered)
- center-floor pass: `center rock xyz; ground rock` (answered)
- lowpoly-1000 pass: `lowpoly rock 1000` (answered)
- orbit-10s pass: `cammove orbit --seconds 10` (answered)
- shrink-1mb pass: `recipe shrink file=rock mb=1 target=mixxer` (answered)
- dark-blue-world pass: `world darkblue --strength 1` (answered)
- row-of-posts pass: `array post 5 2,0,0` (answered)
- import-fit pass: `import boulder.glb boulder; fit boulder 3 longest` (answered)
- scatter-points pass: `sample rock 20000 --name rock_points` (answered)
- sunset-render pass: `lights sunset; render sunset_preview.png --view three-quarter --size 512 --samples 2` (answered)
- gradient-tower pass: `gradient tower blue pink --axis z` (answered)
- mixxer-ready-file pass: `recipe mixxer-ready statue.glb` (answered)
- copy-right pass: `duplicate chair chair2 --offset 2,0,0` (answered)
- spotlight pass: `light spot spotlight --color white --at 0,0,2` (answered)
- web-export pass: `export rock.web web` (answered)
- glass-vase pass: `material vase glass` (answered)
- lift-ball pass: `move ball 0,0,1` (answered)
- wide-mixxer-smallest pass: `fit slab 2 height; decimate slab 0.5; recipe mixxer-ready file=slab size=7.943` (answered)
- dark-grey-rock pass: `color rock darkgrey` (answered)
- warm-key-light pass: `light spot key --color orange --at -1,0.5,1` (answered)
- stray-points pass: `denoise all 1` (answered)
- fast-cam-140 pass: `cammove slingshot --bpm 140 --bars 16` (answered)

### qwen3.5:2b

- decimate-fit-mixxer pass: `decimate rock 5000; fit rock 2 height; ground rock; recipe mixxer-ready file=rock size=2` (answered)
- logo-neon pass: `text DROP --name logo --color ff00cc; material logo neon` (answered (empty reply))
- lights-cam-128 pass: `lights club; cammove slingshot --bpm 128 --bars 8` (answered (empty reply))
- fix-broken pass: `fill-holes vase 0; normals vase recalc; normals vase recalc; normals vase recalc` (answered)
- recolor-red pass: `color box red` (answered)
- yup-upright pass: `upaxis statue y; upaxis statue z; fit statue 1 longest` (repeating itself)
- photo-mixxer pass: `photo photo.png mesh --detail normal; photo-to-mixxer (error); recipe photo-to-mixxer photo.png; import photo2__mesh.glb photo2 (error); import photo2__mesh.glb photo2 (error)` (the same error twice)
- half-size pass: `scale vase 0.5` (answered)
- turn-90 pass: `rotate --axis z --degrees 90` (answered)
- export-ply pass: `export scan.ply blender` (answered)
- gold-ring pass: `material all gold` (answered)
- text-two-lines pass: `text 'HELLO|WORLD' --size 0.5 --color white` (answered (empty reply))
- center-floor pass: `center rock xy; ground rock` (answered)
- lowpoly-1000 pass: `lowpoly rock 1000` (answered)
- orbit-10s pass: `cammove orbit --target all --seconds 10; export orbit_10s.glb web` (answered)
- shrink-1mb pass: `recipe shrink rock mb=1; ground rock; export rock__mesh.glb mixxer` (answered)
- dark-blue-world pass: `world darkblue` (answered)
- row-of-posts pass: `array all 5 2,0,0 (error); array post 5 2,0,0; array post_5 1 2,0,0` (answered (empty reply))
- import-fit pass: `import boulder.glb boulder; fit boulder 3 longest` (answered)
- scatter-points pass: `sample rock 20000` (answered)
- sunset-render pass: `lights sunset; render scene` (answered)
- gradient-tower pass: `gradient tower blue pink` (answered)
- mixxer-ready-file pass: `recipe mixxer-ready statue.glb` (answered)
- copy-right pass: `duplicate chair chair_copy --offset 2,0,0` (answered (empty reply))
- spotlight pass: `light spot statue_spot` (answered)
- web-export pass: `export rock web` (answered)
- glass-vase pass: `material vase glass` (answered)
- lift-ball pass: `move ball 1 (error); move ball 'up 1'` (answered)
- wide-mixxer-smallest pass: `fit slab 2 height; decimate slab 0.5; recipe shrink slab mb=1` (answered)
- dark-grey-rock pass: `color rock darkgrey` (answered)
- warm-key-light pass: `light spot warm_left --color ffcc00 --at -5,0,0` (answered)
- stray-points pass: `denoise all 2` (answered)
- fast-cam-140 pass: `cammove orbit-whip --bpm 140 --bars 16; export --target web` (answered)

<!-- notes below are kept by tools/eval_agent.py -->
## Notes: what each change fixed (measured, 2026-12-06)

Every run is one sample per task at temperature 0. That is deterministic for one prompt, but any change
to the tool texts or the system prompt flips single answers both ways (as docs/research/chimera-agents.md
found), so a difference of one or two tasks between runs is noise; the trends below held across runs.

**Before** (first tool set: 14 core verbs + `c3d` + `recipe`, the full cheat sheet and the scene in the
system prompt, plain results):

- hydra:1.0 went quiet on every request whose command had no tool of its own (center, array, sample,
  render): it called a tool named after the command, and **Ollama drops a call to a tool that is not in
  the request** (checked by hand: 31 tokens generated, empty content, no tool_calls). It also skipped
  recipe options (a chrome logo for "neon pink"), copied numbers from the tool descriptions
  (`decimate rock 0.3` for "5000 triangles", from the example text) and picked `--format gltf` or `spz`
  for Mixxer when the export tool offered a format.
- qwen3.5:2b did the work but **never stopped**: after the last step it exported again for the web,
  repainted, or alternated `clean` and `export` until the step limit (4.9 steps a task for 1-3 needed).

**Changes, in the order they were measured** (the runs in the table above):

1. v2: a hint after an empty reply; the `c3d` tool lists the commands it runs; recipe calls take
   `input` + `options`; a repeated call on an unchanged scene is not run again. hydra +1; qwen worse
   (the new wording made it wander more).
2. v3: the commands a request's words point at are named in the system prompt; calls written as text
   (`{"command": ...}`, `<tool_call>`, command blocks) are run; tool descriptions without examples (the
   `0.3` was copied from one); CSS colour names (`darkblue`) mapped to hex; facts about the floor come back
   with the fix; `world` replaced `clean` as a core tool.
3. A done cue after each result, A/B: "If the request needs nothing more, answer now" (v3-short) ended
   qwen's loops but made both models stop one step early on two-step requests; restating the request and
   the steps done (v3-todo) kept the loops gone and the second steps done.
4. v4: a plan written instead of a call ("First, I will duplicate the post...") gets one "Do it now";
   a recipe called without its file uses the one file the request names; the export tool no longer shows
   `format` (a file name like `scan.ply` still sets it).
5. v5: up to three commands the request points at become real tools for that run, in the places of core
   verbs the request has no words for (the 16 tools are still the same bytes on every turn of a run); this
   fixed hydra's `array` and `sample` requests for good. Recipe options typed as `--key value` are read as
   `key=value`. The repeat guard now hashes the geometry: `normals vase flip` then `normals vase recalc`
   changes only the winding, which the scene summary does not show, so the first guard refused the last,
   needed call.
6. after: the done cue puts answering first ("If all of it is done, answer now in one sentence; call a tool
   only for a part not done yet"). On the A/B tasks it fixed hydra's last failure ("middle of the floor":
   `center rock xyz; ground rock`).

**What is left** (failure modes above): qwen3.5:2b sometimes does the work right and then keeps going and
undoes it (`normals recalc`, then flip / smooth / flat in a circle; extra `fit` calls after `upaxis`; arraying
the copies again). Core changes that would help are in the report to the lead: `center` keeping a grounded
object on the floor, `array` reading one number as the x step (2 -> 2,0,0, not 2,2,2), more colour names,
and `export --target mixxer` refusing formats other than GLB.

**Prompt size** (Ollama's prompt_eval_count, the whole conversation at its longest): hydra:1.0 4,225-4,877
tokens a task (system prompt about 2,100, the 16 tools about 2,100), qwen3.5:2b 5,061-6,467 (its template
renders tools larger); all within num_ctx 8192. The final run took 114 s for hydra's 23 tasks and 52 s for
qwen's, model load included. Raw results: `<data>/scratch/agent-eval/<run>__<model>.json`.

## Review (2026-12-06): what changed after "after", measured

An independent review read the loop and the recipes, ran both models, and fixed what it found. Runs
`review`, `review2` and `review3` above, one model at a time, same machine:

- **5 held-out tasks** (`held_out` in tests/agent_tasks.json: copy a chair 2 m to the right, a spotlight
  above a statue, export for the web, a glass vase, lift a ball 1 m) were added after the tuning, to see
  how the prompts do on requests they were not tuned on: both models passed all 5 in every review run.
- The repeat guard refused a step whose change had been undone since ("you already ran this and the scene
  has not changed since", which was false): `normals vase recalc`, `normals vase flip`, `normals vase
  recalc` lost the last, needed call. Now only a call that changed nothing is refused, and a step that
  puts the scene back as it was before an earlier step says so in its result.
- Odd replies no longer crash the loop (tool_calls as one object, entries that are not objects, token
  counts that are not numbers); `functions.decimate`-style names, a list of command lines for `c3d`,
  `{"x": 1, "z": 2}` offsets (missing axes are 0) and rotations given as `[0, 0, 90]` or `{"x": 90, "y": 45}`
  (-> `rotate rock 90,45,0`, the command's own XYZ Euler reading) are read. `models fetch` (a download) is
  refused inside the agent.
- review2: a recipe the request names word for word ("ready for Mixxer" -> mixxer-ready) is named in the
  system prompt, and recipe options nested in another (`mb=target=mixxer`, written twice by qwen3.5:2b,
  which then stopped on the same error twice) are read as meant. qwen3.5:2b's mixxer-ready-file task went
  from `recipe shrink` (an error) to `recipe mixxer-ready statue.glb` (pass).
- review3: in review2, Ollama itself rejected one of qwen3.5:2b's replies ("XML syntax error on line 14:
  unexpected EOF": a tool call cut off) and the run ended after one step. Such a reply now gets one more
  chance with a short note; the same task then passed (connection errors are not retried).

Result: hydra:1.0 28 of 28 in all three review runs. qwen3.5:2b 26, 26, then 27 of 28 in review3; the
yup-upright task then got a height check (the request does not ask for a resize, and qwen3.5:2b had scaled
the statue from 2 m to 2.5 m tall with extra `fit` calls after a correct `upaxis`), and the review3 run in the
table above is the re-run with it: 26 of 28 (review and review2 were scored without it; qwen3.5:2b's
yup-upright passes there resized the statue too). What is left, both qwen3.5:2b: it fixes the vase's normals
(`normals vase recalc`: "outward"), then keeps cycling flip / smooth / flat / recalc to the step limit and
ends inside out; and it resizes the upright statue with `fit` calls nobody asked for. One sample per task at
temperature 0: a change of one task between runs is noise.

## Phase 3 (2026-12-06): what changed, measured

Run `phase3` above, one model at a time (hydra:1.0, then qwen3.5:2b), on the final code. The task set grew from
28 to 33: five requests from the phase 3 small-model review (`phase3: true` in tests/agent_tasks.json; tuned on,
so not held out): a slab wider than tall made "2 metres tall" with "the smallest file for Mixxer", "a dark grey",
"a warm key light from the left", "remove the stray floating points", "a fast camera move for a 140 bpm track".
The 5 held-out tasks are unchanged.

What changed in the loop (chimera3d/agent.py), and the failure each one answers:

- **A recipe keeps the size the run set.** hydra:1.0 ended "make it 2 metres tall, cut the triangles in half,
  export the smallest file for mixxer" with `recipe mixxer-ready size=2`, whose fit sets the longest side: the
  wide photo mesh came out 1.02 m tall while the answer said 2 m. A recipe with `size` and `file` params run on an
  object this run already resized (fit, scale) now runs with `size=` that object's longest side, with a note
  (`recipe mixxer-ready file=test_photo size=3.92`): 3.92 x 2.00 x 2.00 m.
- **A fit to the request's own number takes the request's axis.** qwen3.5:2b ran `fit slab 2 longest` for
  "2 metres tall" (and ignored a note saying so); with one size in the request and the call's number equal to it,
  the fit runs on the request's axis (`fit slab 2 height`, "read as height"). After a scale, a size other than the
  request's comes back as a fact with the `fit` line that sets it.
- **Guards against circles** (qwen3.5:2b's two failure patterns): a `fit` or `scale` when the request names no size
  or size change is not run ("not run: the request asks for no size change"); a `normals flip` that would turn a
  closed mesh whose faces point outward inside out is not run unless the request says flip; the third change by
  one command to one object gets a note and a fourth is not run (a logo turned 11 times, 7 light rigs, 10 denoise
  passes). Two refused calls end the run ("repeating itself"), as two repeats did.
- **Hints and facts:** "a warm key light" (a, key, fill, rim, warm ... light) makes `light` a tool of the run;
  stray, floating, outlier or noisy points point at `denoise` (and "remove" then not at `delete`); the cammove
  tool says which moves are calm and which fast, and a calm move for a fast request (or the other way round)
  comes back as a fact naming the moves that fit.
- **Colours:** the agent's own CSS table is gone (it had CSS darkgray #a9a9a9, lighter than grey: in the review
  both models painted the rock that light grey for "dark grey"); scene.NAMED_COLORS has every CSS name, with dark
  grey #404040, and the parser reads them. Material presets in the tool schema are the material command's own
  choices.
- **Safety and robustness:** `models` runs only as `models list` (download, get, pull, install, action=fetch,
  --action=fetch and typos all parsed to fetch and started a 105 MB download); recipe steps obey the same rule.
  Ollama's protocol errors (IncompleteRead, BadStatusLine, LineTooLong) and JSON nested too deep are one-line
  errors, not internal errors that roll the run back. The printed answer drops hint text the model copied
  ("Done so far: ... call a tool only for a part not done yet.").
- **upaxis once per object:** in a first final run qwen3.5:2b passed every task but yup-upright: `upaxis statue y`
  and `upaxis statue z` by turns, three times (each `y` turns the statue again from where it is, so the statue it
  had stood up ended lying). A second upaxis on one object in one request is not run now (except `-z`, the
  upside-down fix the command itself offers); the re-run above is on that code.

Result (run `phase3`, the final code, one sample per task at temperature 0): **hydra:1.0 33 of 33** (1.3 steps,
about 6 s a task, 189 s for all, no call refused), **qwen3.5:2b 33 of 33** (1.8 steps, about 2 s a task, 83 s);
both pass the 5 held-out tasks. qwen3.5:2b's two failures of review3 pass: fix-broken (`fill-holes vase 0;
normals vase recalc`, the later recalcs change nothing) and yup-upright (`upaxis statue y`, then a second upaxis
and a `fit` not run: the statue stands 2 m tall). Development runs on the 7 new or changed tasks (dev1-dev3)
passed on both models except one qwen3.5:2b run of the wide slab before the fit-axis rule (`fit slab 2 longest`).
Prompt size, the whole conversation at its longest: hydra:1.0 4,294-4,960 tokens, qwen3.5:2b 5,096-6,345; the
16 tools are about 9.5 KB of JSON. Raw results of every run, the earlier ones copied, were in
`/Volumes/Extreme SSD/Chimera3D_SSD/scratch/phase3/fix-agent-docs/agent-eval/` (removed in the final cleanup; the
runs before phase 3 are still in `<data>/scratch/agent-eval/`).

What is left: a change of one task between runs is noise (one sample, temperature 0, and any change to the tool
texts moves single answers). qwen3.5:2b still adds steps nobody asked for that do no harm (an export for the web
after a camera move, a second `ground`), and a guard only refuses what would undo the request's own result; it
cannot tell a wrong first try from a right one (a first `upaxis` on the wrong axis is fixed only with `-z` or
`rotate`). The size and flip guards read the request's words; the edit limits do not, so a job that really
needs a fourth turn of one object or a second upaxis is done with `c3d` commands directly.

## Bench R5 (2026-12-15): what changed for the bench

The head-to-head with Blender (run R5: 20 jobs x 5 local models from 4B to 35B, an 8K window) showed where the
loop lost jobs. What it does now (chimera3d/agent.py; checked with the scripted model of tests/test_agent.py, not yet
measured on real models: the bench measures it again as R6):

- **The file the request names.** 11 of Chimera3D's 55 failed R5 runs ended without it ("Exporting as
  stairs_fixed.glb is the next step"). An answer given before that file is written (or after a later step changed
  the scene) is asked about once, with the line (`export stairs_fixed.glb`); answered again without it, the loop
  runs that export itself (the step's `auto`; the answer adds "Also written: ..."). It never writes over an input (a
  file the request reads, or the file an object came from), nor a static-mesh request's file while the mesh still
  has its skeleton. What is still not written is the run's `missing` (the agent command's `data['missing']`). A
  recipe call that types the file (`out=crate_low.glb`) keeps it, and lowpoly, fix, photo-splats and logo write
  the file `out=` names (a format Chimera3D cannot write, `out=crate_low.fbx`, as crate_low.glb, which the request's
  crate_low.fbx counts as written); the loop never adds the request's file to a recipe call.
- **add and move are native tools for builds** (move alone for stacking or a part on another's side), each in the
  place of a core verb the request has no words for: hydra:1.0 called them by name, and Ollama dropped the calls.
- **Text mode after two lost tool calls:** after a second reply whose calls Ollama dropped, the rest of the run
  sends no tools and runs the command lines the model writes in a ```c3d block.
- **The size guard names `size`:** fit, scale and size share one count per object; the refusal of a fourth change
  and the note after the third name the `size` line that sets the sides outright (`size rail 2.5,0.1,0.1`),
  which may still run, instead of only "Answer now".
- **A part on top of several** (RM7: hydra:1.0 made the fence's posts with array, then a 0.1 m cube for the rail,
  never sized or placed). The add and move tools say that `--onto` takes a list `a,b`, a range `first..last` or a
  wildcard `leg*` (on top of all of them, centred). A request that lays one part along, across or on top of several
  ('one rail, 0.1 m square, running along the tops of the posts') gets a note, and once the posts stand (as many as
  it says) a result gives the line with their real names and span: `add cube rail 2.6,0.1,0.1 --onto
  post..post_6`, or `size rail 2.6,0.1,0.1; move rail --onto post..post_6` for a rail made too short. A table's
  top (RM6) gets `add cube top 1.2,0.8,0.05 --onto leg1..leg4` only where the legs reach the height the request's
  numbers give (upper surface less thickness). An answer that says the fence or the rail is done while the rail is
  not on the posts is asked once, with that line. From the review of that pass: the part is a part that spans (a
  rail, a plank, a shelf, a deck, a seat, a top ...: never a camera, a light, a banner, a verb or an adverb before
  'over the crates'), never one its words hang or put between or under them; 'linking', 'joining' and 'connecting'
  need 'the tops of' or a placing verb. A table's part and sizes are its own words ('a seat 0.4 m long ...', never
  the legs' '0.05 m wide' said first), and a count is never read from a measurement ('six 1.2 m tall posts' is six).
  A part made under another name is the part: one on top of all of them is done ('board', 'tabletop', 'railing'),
  one of its size elsewhere gets the move. The line is never one the edit limit refuses (a rail placed three
  times gets the offset move, `move rail 0,0,0.15`), and the fact comes once per reply, after all of its lines
  (never a move the same call runs next).
- **One reading of 'no glow':** the loop reads a glow the request says no to as ask does (words.glow_off_says:
  'Nothing should glow', 'neon pink but not glowing'), and as before 'non-glowing'; "don't forget to make it glow"
  and 'do not forget to make it glow' stay a glow. 'neon pink but not glowing' gets the matte look ask writes:
  `material crate matte pink`; a look that glows in such a request ('fluorescent green but not glowing', 'an
  emissive pink look but not glowing') asks for no glow (no glow note, no glow argument, no glow asked for).
- **Answers in markdown:** an answer that names an offered line in bold or italics (`**upaxis statue -z**`) is
  read without them, and a wildcard's `*` stays (`move rail --onto leg*,post`); the Mixxer line names the object
  a group answer moved (`move rail: on top of post* ...` -> rail).
- **The run's data.** The agent command's `data` and tools/eval_agent.py's records carry, besides `missing` (the
  files the request names that the run did not write) and each step's `auto` (a step the loop ran itself, never
  'calls written as text'): `rigged`, the files it wrote with the skeleton a request for a static mesh drops, and
  `writes`, each missing or rigged file -> the lines that write it (again), as the transcript gives them
  ('unrig character; export ranger_static.glb'). A run that leaves a named file unwritten gets the failure mode
  'file not written', one that leaves it rigged 'file still rigged'.

## Real-model runs on snapshot 5 (2026-12-15): what the small models still failed

hydra:1.0 and qwen3.5:2b ran 12 of the bench jobs through the loop (Ollama, 8K window, 12 steps): 9/12 and 7/12.
What changed after (chimera3d/agent.py; checked by replaying their recorded calls with the scripted model: 17 -> 20
of the 24 runs pass the bench's checks; four are left: qwen3.5:2b's three builds of wrong parts, and hydra:1.0's stage
on its 4 x 0 m floor sliver, RR2, for the commands to fix):

- **The window (RR5).** qwen3.5:2b makes one call per turn, and its table, snowman and fence stopped at turn 9 ("the
  conversation filled the model's context", 7,898-8,190 tokens): every result ended with the whole reminder ("Done
  so far: ... Request: ..."), about 1K tokens of repeats by turn 9. The reminder is now on the newest result that ran
  only (taken out of the older one; Ollama keeps its cache for the messages before it), a step that changed nothing
  gets no facts, and a Mixxer fact comes again only when its line changes. Counting: one token per word, per
  digit and per other mark, plus 4 per message (`agent.prompt_tokens`), calibrated on the 24 recorded runs (their
  last turn's messages rebuilt by replaying them on the code they ran; Ollama's own counts at 7,898-8,190 taken as
  clipped, so lower bounds): qwen3.5:2b's real counts come 2-6% under it and its three clipped builds within 1%,
  hydra:1.0's about 20% under. Characters / 4, the old budget test's rate, said 6.6K for builds that took over 9K;
  a plain chars-per-token fit (qwen3.5:2b: 3.1 chars a token on the short runs, under 2.8 on the long builds) cannot
  fit both. 12-step builds with one call per turn now peak at 7.4-7.5K counted tokens (9.3-9.8K before), under 7,892
  (num_ctx - 300). Before each turn the loop counts the next prompt (raised by how far Ollama's own count of the last
  one came over it), cuts the oldest results to their first clause when it would pass num_ctx - 300, and stops only
  when even that does not fit.
- **A size the request names (RR1).** rig-static's character stayed 1.83 m tall for '1.8 m tall'. A size the
  request names to reach (in words that set one, or 'turn it into ...'; never one that says how things are: 'the 1 m
  tall crate', '(the crate is 1 m tall)', 'which is 1 m tall'; never a new part's: 'put a 2 m tall box next to the
  crate') for an object the scene has (the one its clause names, never as a place: 'standing on the floor (z=0), 1.8 m
  tall' is no floor's; or for 'it' the request's subject, '(object character)'; never a part being built, nor a size
  it keeps) that is more than 1% off gets a note ('character is 1.83 m tall now; the request asks 1.8 m: fit character
  1.8 height'; for a model lying down, its height once the upaxis stands it up, with the upaxis first: 'upaxis figure
  y; fit figure 1.8 height'), the same item
  before an answer is taken (for one stood up, once a step stood it up), and in the run's `lacks` (the transcript's
  'not done:', the agent command's `data['lacks']`, eval records' `lacks`). A repeat or a refusal that would stop the
  run names what the request still lacks once (the size, then the file's export), and the run goes on.
- **A light or camera where the request puts it (RR3).** 'a warm-coloured light above the sphere': hydra put its spot
  at 0,0,0, qwen3.5:2b beside the sphere. A light the request puts above or over a part that is not over its top,
  and a camera not N m in front of (or behind, above) it or not looking at it, get one ask with the line that re-places
  that one, aimed at the part (`light spot main --at 0,0,2.6 --aim product`; a move would keep its old turn). That one
  is the last this run made or set of the colour and kind the request gives it (warm: red over 1.4 x blue, as the
  bench checks), else its last, made that colour (`--color warm`); nothing is asked when such a light is there already,
  and a light the scene had is never re-placed: with none of the run's, the line adds one under a name no object has.
  Of several parts of the kind named (R5 qwen3:4b made the sphere twice), any one will do. The line for a light the
  scene lacks puts it above too.
- **A kept size is no size request (RR7).** 'keep its size', 'keep its shape and size', 'keeping its size and its
  texture', "keep the rifle's size", 'without changing its shape or size', 'its size should stay the same', 'leave its
  size as is', "don't resize it", "don't make it bigger or smaller" no longer open the size guard ('fit rifle 0.24
  longest' ran on rifle-turn); 'make it 2 m tall and keep its proportions' and 'make the two boxes the same size' still
  do, and 'half a turn' (a half-turn, half way round) is no size.
- **Steps that change nothing.** qwen3.5:2b's table spent four turns on 'apply <part>' of fresh parts. A step that
  changes nothing the scene shows (its world-space vertices, looks, lights and cameras) keeps the first line of the
  command's own words (they say why, and the line that goes on: 'face statue x', 'ground head --force') and adds
  'nothing in the scene changed'; the reply's last such step names what the request still lacks, with its lines, once
  the whole reply ran.
  It counts toward no stop (the recorded runs: four in a row with the table unfinished) and is left out of 'Done so
  far'.
- **size's own words in a tool call:** 'tall', 'high', 'wide', 'deep' and 'long' reach size's side flags, 'thickness'
  the side the object is thinnest along (they were dropped: "ignored 'thickness' (size takes: obj, dims)"); they
  never send the call to another command ({'name': 'rail', 'thick': 0.04} stays size).
- **Arguments only where they change something:** add's upright shows only for a shape add stands up (a torus, disc,
  plane or grid, and the words add reads as them: ring, circle, rectangle, a square it makes; never 'each 0.1 m
  square') the request stands up (it showed for any 'standing', and hydra typed `--upright` on the fence's cubes: 106
  bytes less for the fence), text's glow only for text the request makes (text, letters, lettering, a label, a name, a
  sign, type that reads, a number), and '(the front faces -Y)' points at no face (the snowman's
  prompt: 101 characters less, and the face calls the recorded runs made on its spheres and nose).

## Real-model runs on snapshot 6 (2026-12-15): the stage camera, parts built wrong

hydra:1.0 and qwen3.5:2b on 12 of the bench jobs on snapshot 6: 10/12 and 7/12. What changed after (chimera3d/agent.py;
checked by replaying the 48 recorded runs and R5's failed table, snowman, fence and stage runs with the scripted model,
which types its recorded calls and then the lines the loop offers):

- **A camera or a light the request places gets its tool (RS1).** The stage's 16 tools held `cammove` (a beat-synced
  move) and `lights` (a rig that replaces every light), kept by the words 'camera' and 'light', and no `camera`:
  hydra:1.0 placed no camera. A camera the request places now takes cammove's place (name, at, aim, lens), a light it
  places lights' (kind, name, power, color, at and now aim); cammove and lights keep their place only for their own
  words, read whole (orbit, bpm, bars, a camera move, fly, dolly; a rig, club, studio, sunset, lighting: 'lit' was in
  'split', 'little' and 'quality'). Every bench job's system prompt is as it was, and its tools too but the stage's
  (10,402 -> 10,543 bytes); of 98 requests (the bench's, tests' plain list and others) in two scenes, every system
  prompt is as it was and only the 14 that place a camera or a light (or name a lamp or a spotlight) get other tools.
- **An answer that says a part is not done** ('Camera not added yet', 'still needs', 'I will add', 'TODO', 'remaining:
  ...'; never in a question or an offer: 'If you want, I will add a floor') is no answer: once a run it hears what the
  request still lacks with its lines (hydra's second answer on the stage now gets the camera line again), or a short
  nudge when nothing is listed.
- **A resize that breaks a size the request names (RS2).** qwen3.5:2b's 'fit table-top 0.75 height' (it meant the top's
  upper surface at 0.75 m) made the top 18 x 12 x 0.75 m. In a build, a fit, scale or size that takes a part off a side
  it has as the request names it is not run, with the line meant: `move table-top --to 0.6,0.4,0.725` (or `--onto` the
  legs where they stand right), or for a part not at its sides yet its size line ('fit rail 2.6 longest' on a 0.1 m
  cube: `size rail 2.6,0.1,0.1`). Each such line is refused once without counting toward the repeat stop: qwen3.8's R5
  fence shapes its rail by scales, two of which now do not run, and still ends right.
- **Parts built at another size or colour (RS3).** The posts made 0.1 m cubes, the snowman's spheres red, the legs 0.75
  m tall: after the reply that made or changed such a part, one fact with the line for the group of that kind that is
  off ('post1..post6 are 0.1 m tall now; the request's posts are 1 m tall: size post1..post6 0.1,0.1,1', 'color
  snowman_bottom..snowman_top white'; R5 hydra's 0.5 m bottom sphere: `size snowman_bottom radius 0.5`), never a part a
  later call of the same reply finishes, never one the request names no size or colour for, never the same fact twice;
  the posts before the rail laid on them (the rail's line waits for them). The same items are asked before an answer
  that names the kind or the build is taken. The group lines need the command batch's group words (until they land the
  replay runs the per-part lines they stand for). 12-step peaks (AG4's count): table 7,344 -> 7,604, snowman 7,432 ->
  7,517, fence 7,524 -> 7,524 (under 7,892).
- **The slab stays the floor (F2).** After size's slab line (`delete floor; add cube floor 4,4,0.1 --at 0,0,-0.1`) the
  loop said and asked 'ground floor', which raised the slab into the ball; a part whose top is at the floor that is a
  wide flat slab or has parts resting on it is the floor itself now.
- **Smaller things.** An idle step never gives the same ask as the last idle step's (qwen3.5:2b's four applies in a
  row); a colour the request says for a part not made yet is never asked of another part (R5 qwen3:4b's snowman got
  'color body orange' for the nose); 'non-glowing' and "don't forget to make it glow" are read by words.glow_off_says
  alone (the same answers).

Replays (the scripted model typing the recorded calls, then the offered lines): the 48 runs 42 -> 42 (the six left are
qwen3.5:2b's three builds on both snapshots, whose recorded calls end where its old window filled); R5's 15 build runs
5 -> 5 here, 6 once the group lines run (gemma4's fence: its lying posts sized as a group). Of the 77 lines the loop
offered in them, the 17 that do not run here are group lines.

The review of these changes found eight places where they misread a request or an answer; fixed since:

- **Parts the scene had.** A part told by its shape (a sphere, a box, a cube) is one the run made (its steps'
  `Step.made`): 'Put a blue box on the crate.' asked 'color crate blue', a white moon got the red ball's colour, and a
  sphere the scene had kept the one the run made from its radius fact. Parts told by their names (post1, table-top) are
  as before.
- **Not-done answers, read on their own words.** 'Next, I will add the camera' (the plan check's 'Next, I' took its
  'I'), "hasn't been added yet", "I haven't added the camera yet" and a curly apostrophe were taken as answers with the
  camera missing; now they hear the camera line. 'There are no remaining steps', 'nothing still needs to be done',
  'Remaining: none', 'I could not complete it' are taken again, and the plan check ('Do it now') reads plan words only,
  as before.
- **No size note of another part's size.** On the stage, after the right 'fit product 0.6', the older size note read
  the floor's '4 m wide' as the sphere's ('a small product stage') and offered 'fit product 4 width', which the new
  gate then refused. In a build, a part whose size the request names for its kind gets the parts fact only.
- **The holders' own sizes.** 'six posts, 1 m tall and 0.2 m wide, and the rail, 0.05 m square' read the posts as
  0.05 m square (the rail's): the posts' words now end at the rail's word, however it is brought in, and their wide
  and deep come before a square.
- **A rail 'from the first post to the last'.** With no length given, any run from the first post's centre to the
  last's (several_line's reach and the bench's) up to their span is the request's; a 2.5 m rail is no longer told
  'the request's rail is 2.6 m long', and a shorter one hears 'runs from the first post to the last'.
- **'pan' and 'move the camera'** count as a camera move only with the camera ('pan the camera', 'a camera pan', 'move
  the camera around the car'): a camera placed in front of a frying pan gets the camera tool and its check again.
- **A colour for a part made as another shape.** 'Make a red ball' with 'add cube ball 1' is asked 'color ball red'
  again (as on 70cff60); a part not made yet still never passes its colour to another one.

Replays after them (the 72 recorded runs of snapshots 5 to 7, R5's 15 build runs): every run passes or fails as
before (63/72; R5 5/15, 6/15 with the group lines); R5 qwen3.8's fence (and gemma4's, once the group lines run) now
ends with nothing lacking. Every bench job's system prompt and tools are as above; of 119 requests in two scenes, only
the four that place a camera by a (frying) pan, two of them also moving it 'closer' or 'up', get other tools (camera in
cammove's place). 12-step peaks as above.

## Real-model runs on snapshots 7 and 9 (2026-12-15): empty replies, a described camera, parts placed wrong

hydra:1.0 and qwen3.5:2b on 12 of the bench jobs (spot runs, 8K window, 12 steps). On snapshot 7: 11/12 and 9/12. What
they still failed, and what changed after (chimera3d/agent.py):

- **An empty reply is no answer (RT1).** qwen3.5:2b's table and snowman ended 'answered (empty reply)' with the build
  half done (Ollama counted no words, so no lost-call hint). Once a run, an empty reply now hears what the request
  still lacks with its lines (the request's words as the answer, as an idle step reads it), or 'Your reply was empty.
  Call the tool for the next step, or answer in one sentence if all is done.'; a second ends the run as before.
- **The loop runs what an answer still names after the ask (RT2).** hydra:1.0's stage was asked for the camera and
  answered 'Add a camera at (0,-4,0.3) looking at the product (0,0,0). Use the c3d tool for this.': taken, no camera.
  As it writes a file the request names, the loop now runs the lines itself (`Step.auto`, '(run for the request)'
  in the transcript, 'Also done for the request: camera --at 0,-4,0.3 --aim product.' in the answer): only
  `lacking()`'s lines for what an ask was about, once each, never `--force`, a delete or a line the edit limit refuses.
  What lacks that no ask was about yet (R5 qwen3:4b's table: the three legs left once the one there had its size) is
  asked about first, once each. A run where the answer no longer names it ends with it in `AgentRun.lacks`.
- **Parts away from where the request puts them (RT3, RT4).** qwen3.5:2b's table left the top on the floor and stood
  the legs at the top's corner points; its snowman typed the radii as sizes and left the three spheres side by side.
  Once at their sizes (built_wrong's facts first), parts get the moves (`placed_off`, a fact after the reply and an
  item in `lacking()`): a top whose upper surface is not at the height given (`move table-top --to 0.6,0.4,0.725`,
  over the legs' middle once all stand), legs not under its corners once all stand at their size (each to the nearest
  corner, its height kept), spheres stacked bottom up that do not rest each on the one below (`move middle-sphere
  --onto bottom-sphere; move top-sphere --onto middle-sphere`), then a part set on the side of the top one (`move nose
  --onto top-sphere --side front`), and posts out of the row the request gives them ('in a row along x, 0.5 m apart';
  the rail's line waits for them). At an answer, fewer legs or posts than the request counts get the moves of those
  there and an add for each place left (R5 qwen3:4b: one leg, three posts on one spot).
- **Groups, read per object.** Group lines run since the command batch's groups (`size post1..post6 0.1,0.1,1`): a
  group's change counts toward each of its objects' edit limit, the answer's own `ground <group>` covers each object
  in the floor facts, and `center <group> z` on parts standing on the floor is refused as for one part.

A model that types every line the loop offers, given qwen3.5:2b's recorded table, snowman and fence calls, ends each of
them right (every bench check passes). Replays (the scripted model typing recorded calls, then the lines asks offer):
the 72 runs of snapshots 5 to 7 pass or fail as before (63/72: the scripted answer is 'Done.' where the real model sent
an empty reply), R5's 15 build runs 6 -> 7 (qwen3:4b's table: the legs it never made). 12-step peaks: table 7,604 ->
7,731, snowman 7,517 -> 7,619, fence 7,524 (under 7,892; nothing shortened).

On snapshot 9 hydra:1.0 passed all 12 (the stage now with its camera). qwen3.5:2b passed 8 (its snowman stacked right
and only its nose was off), and failed in three new ways, fixed for snapshot 10:

- **A point typed as an offset.** 'move table-top 0,0,0.725' three times after the fact offered `move table-top --to
  0,0,0.725` (the top went up to 2.2 m), and 'move snowman_nose 0,-0.38,1.95' after the result said 'center
  0,-0.38,1.95' (the nose left the head). A move by x,y,z whose numbers are the point a fact or an ask offered for that
  part, or its own centre, now runs as `--to`, with a note ('read as --to 0,0,0.725: the point offered for
  table-top').
- **A group resized as one.** 'scale post1..post6 10' made the row of 0.1 m posts 26 m wide (a group is resized as one,
  as 'all' is). The size gate now reads each part of a group, and refuses with the group's size line (`size
  post1..post6 0.1,0.1,1`).
- **A repeated error.** 'camera camera --at 2,-4' twice stopped the stage with no camera and no light. Once a run, the
  second of the same error now names what the request still lacks with its lines ('Not done yet: the scene has no
  camera; the scene has no light. Call: camera --at 0,-4,0.3 --aim sphere; light point key ...'), and the run goes on.

Replays on snapshot 10: as above (63/72, R5 7/15); qwen3.5:2b's snapshot-9 table, snowman, fence and stage calls, then
the offered lines: all four end right.

On snapshot 10 hydra:1.0 passed all 12 again. qwen3.5:2b passed 8: the repeated-error note worked (after
'camera camera --at 2,-4' twice it typed the camera line), and it failed in four more ways, fixed for snapshot 11:

- **Colour examples copied.** It added every snowman part with '--color ff0044', the add tool's own example, then spent
  steps painting them white. Colour arguments the tools show now give no hex ('the colour's name, as the request says
  it'); the move tool's offset says a point goes in to.
- **A refused line sent again.** 'scale post1..post6 10' four times after its refusal offered `size post1..post6
  0.1,0.1,1`: the fence stopped on the repeats. Sent again, a line the size gate refused runs the line its refusal
  offered, with a note ('read as size post1..post6 0.1,0.1,1: sent again after its refusal ...').
- **A refusal with nothing to type.** 'scale leg-2 0.7' on legs at their size got 'not run: ... as leg-2 is now.' four
  times over; such a refusal now names what the request still lacks with its lines (leg-1, made 0.05 m tall).
- **A light that did not read.** 'light spot warm_light --color warm --at 0,2.6' twice stopped the stage after the
  camera's note was spent: the note is once per command now, and a camera or a light line that errors gets the
  request's line for it with its first error.

Replays on snapshot 11: as before (63/72, R5 7/15); qwen3.5:2b's snapshot-10 table, snowman, fence and stage calls,
then the offered lines: all four end right.

On snapshot 11 qwen3.5:2b passed 9 (its snowman right this time) and hydra:1.0 10: the new tool texts changed its
path, and it failed in two new ways. Fixed for snapshot 12:

- **Legs on the top.** hydra added the table's legs '--at <corner> --onto top': `--onto` places a part and leaves
  `--at` out, so the legs stood on the top at the right corners, and the legs check read x and y only. Legs that do not
  stand on the floor now get the move to it (`move leg1 --to 0.575,0.375,0.35`).
- **An answer that was a command.** Its snowman 'answered' `move top --onto middle --side top`, the line the stack's
  fact had just offered, as text. A reply of nothing but whole command lines now runs as calls, in text mode or not
  (prose never runs).
- **The same add again** (qwen3.5:2b's stage: 'add cube --size 4 --at 0,0,0 --color black' ten times, ten cubes in one
  place, no camera or light made): an add line that ran already while what it made is still where it made it is not
  run, and counts as a repeat (the second names what the request still lacks).
- **The sphere off the plane's middle** ('resting on the middle of it'): `move sphere --onto plane`.

On snapshot 12 hydra:1.0 passed all 12 again and qwen3.5:2b 10, its best: its fence ran out of the 12 steps with the
loop's own last line (the rail's move) still to run, and its table spent its steps on resizes the size gate refused,
'scale leg-1 0.7' then 'scale leg-1 1.4'. Since then a second refused resize of the same part runs the line the
refusal offered, as the same line sent again does.

On snapshot 13: hydra:1.0 12/12, qwen3.5:2b 10/12 (its table now sized leg-1 through that read and ran out of steps on
the legs' moves; its fence as on snapshot 12). From 795de6a to snapshot 13 on these 12 jobs: hydra:1.0 1 -> 12,
qwen3.5:2b 2 -> 10. The largest prompt Ollama counted was 7,425 tokens; one run cut one old result to its first clause.

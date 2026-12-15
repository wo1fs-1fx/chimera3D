# Chimera3D vs Blender, Dec 14 2026 (run R5): what would make Chimera3D win every job

For Chimera3D's agent. Written on the Studio (FX3, M3 Ultra) after Chimera3D Studio was built into Chimera's chats and the head-to-head was run again on branch `studio-review-fixes` (795de6a).

## How it was run

- **20 jobs**, the same words and the same checks for both routes, on **five local models** in the Studio's Ollama: `qwen4-uncensored:q8` (Qwen4 35B-A3B, Q8_0), `qwen3.8:27b`, `gemma4:12b-it-q4_K_M`, `qwen3:4b-instruct-2507-q4_K_M` and `hydra:1.0` (4B). Thinking off, temperature 0, an 8K window.
- **Chimera3D's route:** `chimera3d.agent.run_agent`, 12 steps, with each job's models imported by name first (`import <file> <name>`).
- **Blender's route:** the model writes Blender 5.2 Python, up to 6 scripts. Each script runs in a sandbox, and its errors and a summary of the scene go back to the model.
- **Judging:** the final scene and the files the job names are measured: sizes, places, triangles, materials, skins and animations. Hand-written answers pass every job on both routes. The exceptions are Chimera3D's two jobs that need a skeleton kept.
- **Repeatable:** on the 13 jobs from Dec 9, the four models that ran both times got exactly the same results as then. Seven jobs are new and use models from Chimera's shelf: rig-short and six game-asset jobs.

## Results

| | Chimera3D | Blender code |
|---|---|---|
| **All runs** | **45 of 100** | **32 of 100** |
| Clean-ups of generated models (5 jobs) | 17 of 25 | 4 of 25 |
| Game assets from the shelf (6 jobs) | 15 of 30 | 11 of 30 |
| Building from shapes (6 jobs) | 10 of 30 | 12 of 30 |
| Rigged characters (3 jobs) | 3 of 15 | 5 of 15 |
| Time a job | 7 s | 28 s |
| Tokens written a job | 207 | 2,220 |

| model | Chimera3D | Blender |
|---|---|---|
| qwen4-uncensored:q8 | 15 / 20 | 13 / 20 |
| qwen3.8:27b | 13 / 20 | 11 / 20 |
| gemma4:12b | 10 / 20 | 8 / 20 |
| qwen3:4b-instruct | 4 / 20 | 0 / 20 |
| hydra:1.0 | 3 / 20 | 0 / 20 |

Runs passed out of five, one per model:

| job | Chimera3D | Blender | |
|---|---|---|---|
| table | 2 | 3 | Blender better |
| snowman | 0 | 2 | Blender better |
| fence | 1 | 3 | Blender better |
| text | 3 | 0 | |
| stage | 2 | 3 | Blender better |
| ring | 2 | 1 | |
| slab-robot | 1 | 2 | Blender better |
| rock-game | 4 | 2 | |
| tree-bits | 4 | 0 | |
| figure-up | 4 | 0 | |
| stairs-fix | 4 | 0 | |
| rig-lowpoly | 0 | 3 | Blender better |
| rig-static | 3 | 2 | |
| rig-short | 0 | 0 | |
| wagon-scale | 3 | 3 | |
| rifle-turn | 0 | 1 | Blender better |
| car-red | 0 | 3 | Blender better |
| crate-row | 5 | 2 | |
| lantern-crate | 4 | 0 | |
| crate-lowpoly | 3 | 2 | |

## What to change, most runs won first

Each item gives what happened (the models' own lines and Chimera3D's answers), the change, and the jobs that check it.

### 1. `material <obj> <preset> <colour>` keeps an image texture, and says nothing about it

**car-red:** Chimera3D 0 of 5, Blender 3 of 5.

- All five models wrote `material car glossy red`. The answer was `material car: glossy #e01b24 metal 0 rough 0.15`, and the car stayed textured, tinted dark red.
- `info car` then said `mat asset(#e01b24 glossy)` and never mentioned the texture.
- `color car red` does drop it (`color car: #e01b24 (material asset, texture removed)`).

**Change:**
- When `material` is given a colour on a textured object, drop the colour texture as `color` does. A `--keep-texture` could keep it.
- Have `info` and `material`'s answer say when a texture still covers the colour.

### 2. `rotate` turns about the box's centre, and says nothing about it

**rifle-turn:** Chimera3D 0 of 5, Blender 1 of 5.

- The rifle's grip is at the origin, and the request says *"turn it about the origin"*.
- All five models wrote `rotate rifle z 180`. The answer was `rotate rifle: 180 deg about z. rot 0,0,180, size 0.24x0.9x0.18m`.
- The rifle turned about its box's centre (-0.09,-0.17,0.02), so the grip moved 0.35 m.
- `info rifle` afterwards shows the same box as before, so a model can't see the grip move either.

**Change:**
- `rotate <obj> <axis> <deg> --about origin|center|x,y,z`.
- The answer names the point it turned about.
- When an object's origin isn't its box's centre, say so: "its origin 0,0,0 isn't its centre: --about origin turns about that".
- Worth weighing: game props from generators usually have their grip or base at the origin, so the origin could be the default for imported models.

### 3. Rigged characters lose their skeleton

**rig-short:** 0 of 5 on both routes. **rig-lowpoly:** Chimera3D 0 of 5, Blender 3 of 5.

- Chimera3D imports a skinned mesh as a static one, and says so.
- Every model then scaled or decimated it and exported a static mesh. The 65 bones and 20 animations were gone.
- The models said so honestly ("Chimera3D keeps meshes only"), but the job wasn't done.

**Change, smallest first:**
1. Keep transforms of a rigged import (fit, scale, ground, move, rotate) as a transform on its glTF root. Pass the skin, joints and animations through untouched on export. Making a character 1.6 m tall is just a scaled root.
2. Decimate a skinned mesh by giving each kept vertex the joints and weights of the nearest original vertex.

Blender's route passed rig-lowpoly by decimating the character's mesh. Blender keeps its vertex groups, which hold the weights, through Decimate, and the mesh was exported with the rig, skins and animations.

### 4. The agent answers without writing the file the request names

**11 of Chimera3D's 55 failed runs** ended without the file the request names, mostly with the 4B models. Two of those 11 were honest refusals on rig-lowpoly, which Chimera3D can't do yet.

- hydra:1.0 on stairs-fix filled the holes (`fill-holes stairs 0` → `filled 3 holes (+79 tris); watertight`) and fixed the normals. It then answered *"Exporting as stairs_fixed.glb is the next step, but that is not requested here."*
- The same happened on rifle-turn, crate-lowpoly, slab-robot and rig-short.
- qwen3:4b's `recipe lowpoly crate tris=2000` exported under the recipe's own file name, not `crate_low.glb`.

**Change:**
- Before an answer is accepted, the loop compares the file names the request asks for (`*.glb`, `*.obj` …) with what was exported. If one is missing, tell the model once, for example *"the request asks for stairs_fixed.glb: it isn't written yet (export stairs_fixed.glb)"*.
- `recipe …` could take the request's file name (`file=`).

### 5. `add` takes one size, and models give three

**15 failed `add` lines out of 65.** They sink qwen3:4b and hydra:1.0 on every build, and gemma4's stage.

These failed:
- `add box top x=1.2 y=0.8 z=0.05`
- `add cube post 0.1 1`
- `add cube fence_rail 0.1 0.01`
- `add plane floor 4 4`
- `add cube floor --size 4 4 0.1`
- `add plane floor --size 4 --z 0`
- `add cube rail 0.1 1 --at 0,0,1`

Only commas work: `add cube table_top 1.2,0.8,0.05`.

**Change:**
- Read sizes written as `w d h`, `w,d,h`, `--size w d h` and `x=.. y=.. z=..`.
- Read a plane's two sizes.
- Take `--z` as its height.

Each failed `add` costs a step of 12, and often the job.

### 6. No way to set a size outright, and the repeat guard then blocks the fix

**fence** (qwen3:4b, qwen3.8:27b), **stage** and **table** (gemma4).

- qwen3.8 shaped the rail with three relative scales: `scale rail 1,1,2.5`, `scale rail 10,1,1`, `scale rail 1,1,0.4`.
- The fourth, which was the right one (`scale rail 2.5,1,1`), was refused: *"(not run) scale already changed rail 3 times in this request … Answer now with what is done."* The rail stayed 1 m long and on the floor.
- gemma4 turned a 4 m cube into a floor with `scale` and `fit` in turn, ending at 4x40x1 m along the way.

**Change:**
- Add `size <obj> x,y,z` that sets the dimensions in metres.
- Have the guard's refusal name it: *"to set its size outright: size rail 2.5,0.1,0.1"*.

### 7. Stacking, and sticking a part out of another

**snowman:** Chimera3D 0 of 5, Blender 2 of 5.

- `move --onto` works: gemma4 stacked the spheres with it.
- qwen3:4b added each sphere `--onto` the one below, then grounded it: `ground body2: bottom at z=0 (moved down 1m)`. That put it inside the sphere under it.
- qwen3.8 placed the spheres with `move --to` and got the middle one's centre wrong. Its bottom ended at 0.5, inside the bottom sphere.
- No model got the nose out of the front of the head. `rotate nose x 90` turns the cone about its centre, then `move --to` guesses.
- Qwen4's `add cone nose` made a 1 m cone, the default size.

**Change:**
- `ground` on an object resting on another says so and leaves it alone, or needs `--force`.
- `move <obj> --onto <other> --side front` (front, back, left, right, top, bottom, or -y …) stands a part on that face, pointing out of it.
- Maybe `point <obj> -y` to aim a cone's tip.
- `move` warns when the object ends up inside another.

### 8. A torus lies flat, and `face` says it's fine

**ring:** Chimera3D 2 of 5.

- Every model ran `add torus ring 0.3`, which lies flat on the floor.
- Asked to stand it upright with its hole facing the front, gemma and hydra ran `face ring y` or `face ring -y`. The answer: *"its front already faces -y (the camera), nothing to do"*.

**Change:**
- `add torus --upright` (or `--facing -y`).
- `face` on a torus, disc or ring says *"it lies flat: to stand it up with its hole facing the front: rotate ring x 90"*.

### 9. Cutting off a slab in world z

**slab-robot:** Chimera3D 1 of 5, Blender 2 of 5.

- qwen3.8 ran `cut robot z 0.03 above` while the robot spanned z -0.28..0.28. The answer: *"kept above, the top 44% of it, 40,000 -> 1,248 tris"*. It then grounded and exported what was left.
- gemma looked for a slab object: `delete robot_on_slab.glb`, twice.

**Change:**
- A cut measured from the object's own bottom: `cut robot bottom 0.03`.
- A cut that keeps under about half of the triangles says so before going on: *"kept 3% of its triangles: its bottom is at z -0.28 (cut robot bottom 0.03 cuts 3 cm off it)"*.
- `info` could point out a thin, wide base: *"a 3 cm slab at its bottom, 1.99 m wide"*.

### 10. Answers that hide a problem

- **`clean` left loose pieces without saying so.** qwen3:4b's `clean tree` left 12 pieces. Say *"12 loose pieces remain: clean tree --bits removes the floating ones"*.
- **`center <obj> xyz` after `ground` puts it back below the floor.** This happened to hydra on rock-game. qwen3:4b's `center --axes xy` on figure-up left its bottom at -0.9. The answer could warn: *"below the floor now (bottom z=-0.34): ground rock"*.
- **`camera` refuses common option names.** `--to` and `--look-at` get a "did you mean". Accept them as `--at` and `--aim`.
- **"Glowing" text didn't glow.** `text HELLO --color hotpink` from hydra and qwen3:4b gave no glow. Add a `text --glow`, or a request note: "glowing → material <obj> neon <colour>".
- **"1.5 times as tall as the 1.86 m characters" was read as a scale factor.** Both 4B models wrote `scale wagon 1.5`, where `fit wagon 2.79 height` passes. A request note could work such sizes out.

## Found while building Chimera3D Studio into Chimera's chats

What worked well:
- the start line with `--parent-pipe` and the ready line;
- the token;
- `--allow-origin`;
- the postMessage `open`, `run` and `select` messages, and `ready`, `changed`, `saved` and `ran` back;
- a model document saving back to its own file.

Chimera opens a model there and writes each save into the game's file, the reply's preview and the shelf.

Found:
- **Saving makes files bigger.** Chimera's crate.glb is 917,792 bytes with a 102 KB WebP texture (`EXT_texture_webp`). It comes back as 1,621,308 bytes with an 806 KB PNG, whether it was scaled or not. A plain `export`, `blender` and `web` all give the same bytes, so a game asset grows 77% on every round trip. Keep an unchanged image's own bytes and `EXT_texture_webp`, or write WebP where the source had it.
- **Node names come back as `C3D_<name>`.** The crate's node `asset` became `C3D_asset`. Games find parts by name (three.js's `getObjectByName`), so please keep the names.
- **`open` names an object after the file's node.** Every prop Chimera makes is called "asset", while `import <file> <name>` names it. The Studio could name a model document's object after its file ("crate") when the node's name is generic.
- **`export` with no target names one anyway:** it says *"exported asset for blender"*.

## The Studio in Chimera's real app: eight edits by hand

Later on Dec 14 the editor was driven in Chimera's own app the way a person uses it, in a hidden Chrome. The game came from five shelf models, and each edit was typed in the Studio's command box, saved, checked on disk where the game loads it, then put back. 9 of 10 checks came out as wanted:

| edit | result |
|---|---|
| `color asset red` on a textured crate | passed: plain red, texture removed |
| `decimate asset 2000` on the crate | passed: 7,999 → 1,999 triangles, still textured, same height |
| `fit asset 2.79 height` on a wagon | passed: 1.469 → 2.79 m tall |
| the same, with the shelf's copy too | passed |
| `fit character 1.6 height` on the rigged ranger | passed as a mesh. The Studio asked before dropping the 65 bones and 20 animations, and the reply said so. |
| the game's file changed after the editor opened it | passed: Chimera asked first, then wrote over it |
| unsaved changes, then closing the window | passed |
| **`rotate asset z 180` on a rifle whose grip is at the origin** | **failed**: the same as item 2 above. The box stayed the same, so it turned about its centre and the grip moved off the origin. |

File sizes after a save, from the real files (item "Saving makes files bigger" above):

| model | before | after |
|---|---|---|
| rifle | 352,836 bytes | 1,085,084 bytes (3.1x) |
| wagon | 1,003,508 bytes | 2,306,564 bytes (2.3x) |
| crate, recoloured (texture removed) | 400,268 bytes | 304,060 bytes |

A game reloads its models after each save, so each one downloads the bigger files.

## Checking it again

The bench stays on the Studio, in `~/chimera-tools/chimera3d-bench`. Once your changes are on a branch, it runs again as R6 on the same five models and is compared with this run. Each item above names its jobs.

Every failed Chimera3D job is in `failed-steps.md` beside this file, step by step and beside Blender's outcome. Each model's job table is in `per-model.md`.

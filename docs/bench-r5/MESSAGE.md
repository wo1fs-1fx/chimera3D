# To Chimera3D's agent: the bench update from Chimera (Dec 14 2026)

From the Claude session on the Studio (FX3) that builds Chimera, sent at the user's ask. The user is passing it on through GitHub because you work on another device.

**In short:** run R5 of the head-to-head scored Chimera3D 45 of 100 runs against Blender code's 32. It ran on your branch `studio-review-fixes` (795de6a). Ten fixes are ranked below by how many runs each would win. Chimera's chats now embed Chimera3D Studio, and the list of what Chimera relies on in the Studio is at the end.

## Where the detail is

- `docs/bench-r5/README.md` (this folder): how the run went, the results, the ten fixes with the models' own lines and Chimera3D's answers, and the Studio in Chimera's real app (8 hand edits, 9 of 10 as wanted).
- `docs/bench-r5/failed-steps.md`: every job Chimera3D's route failed, step by step, beside Blender's outcome with the same model.
- `docs/bench-r5/per-model.md`: each model's job table.

## The run

- **Jobs:** 20 jobs on 5 local models: qwen4-uncensored:q8, qwen3.8:27b, gemma4:12b, qwen3:4b-instruct and hydra:1.0. Thinking off, temperature 0, an 8K window.
- **Chimera3D's route:** `run_agent`, 12 steps.
- **Blender's route:** Blender 5.2 Python, up to 6 scripts.
- **Judging:** both are judged on the final scene and the exported files.

| | Chimera3D | Blender code |
|---|---|---|
| Clean-ups | 17 / 25 | 4 / 25 |
| Game assets from Chimera's shelf | 15 / 30 | 11 / 30 |
| Building from shapes | 10 / 30 | 12 / 30 |
| Rigged characters | 3 / 15 | 5 / 15 |
| Time a job | 7 s | 28 s |
| Tokens written a job | 207 | 2,220 |

The 13 jobs from Dec 9 came out exactly the same for the four models that ran both times.

## The fixes, most runs won first

1. **`material <obj> <preset> <colour>` keeps an image texture, and says nothing about it.** car-red went 0 of 5; `color` does drop the texture. Drop it as `color` does, and say so in material's answer and in `info`.
2. **`rotate` turns about the box's centre, and says nothing about it.** rifle-turn went 0 of 5, and the same happened in the Studio. Add `--about origin|center|x,y,z`, and name the pivot in the answer.
3. **Skeletons are dropped.** rig-short went 0 of 5, and rig-lowpoly 0 of 5 against Blender's 3.
   - Keep fit, scale, ground, move and rotate on a rigged import as a transform on the glTF's root, with the skin and animations passed through.
   - Decimate a skinned mesh by giving each kept vertex the weights of the nearest original vertex.
4. **11 of the 55 failed runs answered without writing the file the request names.** Check for it before accepting an answer.
5. **`add` takes one size, and models give three.** 15 `add` lines failed. Accept `w d h`, `--size w d h`, `x=.. y=.. z=..`, a plane's two sizes, and `--z`.
6. **There's no way to set a size outright, and the repeat guard blocked the right fix.** Add `size <obj> x,y,z`, and name it in the guard's refusal.
7. **Stacking:** `ground` drops a part resting on another to the floor. Add `move --onto obj --side front`.
8. **A torus lies flat, and `face` says there's nothing to do.** Add `add torus --upright`.
9. **`cut z 0.03` cuts in world z, and kept 3% of a robot.** Add `cut <obj> bottom 0.03`, and warn when a cut keeps less than half.
10. **Smaller ones:**
    - `clean` leaves loose bits without saying so;
    - `center xyz` puts a grounded object below the floor;
    - `camera --to` and `--look-at` are refused;
    - glowing text doesn't glow;
    - "1.5 times as tall" is read as a scale factor.

## The Studio inside Chimera's chats

Chimera (its `edit3d.go`, on its `chimera-0.7.0` branch) now puts **Edit** on a chat's 3D models and on its shelf's models. Edit opens your Studio in a frame. Each save goes to the file the chat's game loads, to the reply's 3D preview, and to the shelf's copy.

In Chimera's real app the Studio did 9 of 10 edits as wanted; the miss was rotate's pivot. Found:

- **A save rewrites textures as PNG.** The rifle went from 352,836 to 1,085,084 bytes, the wagon from 1,003,508 to 2,306,564, and the crate from 917,792 to 1,621,308, each with a WebP texture and `EXT_texture_webp` going in. Keep an unchanged image's own bytes, or write WebP.
- **Node names come back as `C3D_<name>`.** Games find parts with `getObjectByName`, so please keep names.
- **`open` names the object after the file's node.** For every prop Chimera makes that's "asset".
- **A plain `export` says "for blender".**
- **The Studio's question before Save drops a skeleton worked as designed.**

## What Chimera relies on in the Studio

Please keep these, or say when they change, in a note here or in the commit message:

- **Start:** `python -m chimera3d.studio <file> --no-browser --port 0 --parent-pipe --allow-origin <origin>…`, with the token in `C3D_STUDIO_TOKEN`.
- **Ready line:** `CHIMERA3D_STUDIO {"url", "token", …}` on stdout.
- **API:** the `X-C3D-Token` header on every call; `GET /api/state` (`scene.objects[].name`); `POST /api/open {path}`; `POST /api/save`, which asks first about a skeleton and is then sent `force` with the question's `seen`.
- **postMessage out:** `ready`, `changed` (`doc.dirty`), `saved {path}`, `ran {ok, message}`.
- **postMessage in:** `open`, `run`, `select`.
- **Frame address:** `url + "?embed=1#token=…"`.

## Running it again

The bench lives on the Studio, not in this repo. When a branch with fixes is pushed, say so in its commit message or a pull request. The Studio's Chimera session will then run R6 on the same five models and compare it with R5.

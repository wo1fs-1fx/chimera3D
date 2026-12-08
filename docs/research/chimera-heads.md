# Chimera Heads: how they work, and how to ship Chimera3D and splat-gen as Heads

Research for the Chimera3D project, written 2026-12-06. This file is the source of truth for whoever
builds `heads/chimera3d/` and `heads/splat-gen/`: you should not need to re-read Chimera's code.

**Paths.** `REPO` = `/Volumes/Extreme SSD/Chimera3D_SSD/refs/chimera` (read-only clone). File references
are `REPO/<path>:<line>`. `MIXXER` = `/Volumes/Extreme SSD/Chimera3D_SSD/refs/Mixxer` (read-only clone);
the user's live Mixxer checkout is `~/Desktop/Mixxer` (it has `agent/toolkit`, which the GitHub clone lacks).

**How this was checked.** Every claim below comes from reading the code at the cited line, unless it is
marked *(verified)*: then it was also run on this Mac with the installed Chimera's own runner
(`chimera --plugin-test`, sandbox included). Things not verified are marked *(unverified)*.

---

## 0. The decision-relevant facts (TL;DR)

1. **A Head is a folder** with `plugin.json` + an entry script (`run.py`), installed per computer in
   `<data>/plugins/<id>/` (Mac: `~/Library/Application Support/Chimera/plugins/`). Code never travels over
   the network: only the manifest's words do. The pool routes each request to a computer that has the Head.
2. **The run contract is tiny**: JSON on stdin (`request`, optional `image` = *any* attached file as
   `{name, data_base64}`, optional `options`), output folder in `argv[1]`, progress JSON lines on stderr,
   one JSON result line on stdout, exit 0/1/2/3, plus `--probe`. Files back: ≤ 32 MB each, ≤ 64 MB per run.
   Input: ≤ 48 MB of JSON (base64 inflates by 4/3, so ≈ 35 MB of raw file).
3. **A chat can only hand a Head one picture** (PNG/JPEG/WebP ≤ 25 MB) or nothing. A GLB/OBJ/PLY/audio
   file cannot be attached to a Head in a chat in Chimera 1.1.0. Non-picture input reaches a Head only through
   (a) a `run_plugin` step submitted to the hub by code (how Chimera chains its own picture → 3D → rig Heads),
   (b) the local Try API, (c) `chimera --plugin-test`, or (d) the "song above" path (audio a Head just made).
   **There is no "3D model above" path**: after a Head returns a GLB, words like "decimate it" do not send
   that GLB anywhere.
4. **Heads cannot call Heads, cannot read another Head's folder, and have no internet.** Writes are allowed
   only in the run's output folder, the Head's cache (`<data>/plugin-cache/<id>`) and the temp folders.
   `/Users` and `/Volumes` are unreadable unless the probe names the folder. *(verified)*
5. **The Extreme SSD from inside a Head:** reading works if `--probe` lists the folder in `sandbox.read`;
   writing does not, except through the Head's cache when `<data>/plugin-cache/<id>` is a symlink to an SSD
   folder (Chimera adds the link's real path to the sandbox's write list). *(verified on Chimera 0.10.0)*
6. **Agents do not see Heads as tools.** Ollama chat models call no tools; engines (DeepSeek etc.) have
   file tools and `make_assets` but no "call a Head" tool; long tasks never call Heads (guide: "long tasks
   don't call Heads yet"). Routing is per message: the hub ranks Heads by word match, then the helper model
   (Hydra 1.0) answers *"should this tool handle the request?"* from the Head's `name`, `summary` and
   `when_to_use`. A small model on the Head's computer then fills `options` from the words.
7. **What a model later reads about a Head's work** is the Head's `summary` string, verbatim, inside a
   `[Chimera: this message went to <Head>, ... It made X and said: “<summary>”]` note. Keep summaries short.
8. **Version split in the pool.** The clone is v1.1.0; the installed app here is `chimera 0.10.0`
   (built 2026-12-05) and the user's own notes say all four pool computers run 0.10.0. 0.10.0 **rejects**
   `"network": "local-ports"` (the whole Head is skipped) *(verified)*. Our Heads need no network: leave
   `network` out and they run on both versions.
9. **Chimera's own interpreter on this Mac is `/usr/bin/python3` 3.9.6**, run with `-E -s`: no
   site-packages. `run.py` must be standard-library only and 3.9-compatible, and hand heavy work to
   Chimera3D's own Python (`.venv`) as a subprocess. *(verified)*
10. **Mixxer's Head takes no 3D model.** It takes a song (attached via code, or named in the words) and
    words for the look. The Mixxer *app* has a "Your Object" input (Point Cloud Scan look samples 90,000 dots
    from it), but it is UI-only, and it **requires faces**: a points-only PLY/GLB is rejected
    ("No surfaces in …"). So for Mixxer, splat-gen must ship a coloured *mesh* (depth mesh), not bare points.
11. **Chimera's in-chat 3D viewer shows GLB only**, via three.js `GLTFLoader` with no Draco/meshopt decoder.
    Ship plain GLB (no Draco) for anything a person should see in the chat; PLY downloads as a file.
12. **Naming trap:** routing matches request words as substrings of `name + " " + id`. The id `chimera3d`
    gives +3 (half the relevance needed) to any request containing "chimera" or "3d". Simulated: *"I want a
    visual for my edm song with a Chimera"* ranks **only** chimera3d (0.50); Mixxer scores 0.17 and is dropped
    because its own `when_not_to_use` contains "songs". See §6.5.
13. **Two tested templates** (`chimera3d`, `splat-gen`) are in §10. Both wrap the `c3d` CLI contract from
    `Chimera3D/docs/ARCHITECTURE.md` and passed `chimera --plugin-test` (sandboxed) against a stub of that CLI.

---

## 1. Sources and versions

| What | Where / value |
|---|---|
| Chimera clone | `REPO`, tag `v1.1.0`, shallow (one commit, `4d5b19b Screenshots retaken for 1.1.0`); `REPO/app/main.go:29` `const Version = "1.1.0"` |
| Installed Chimera here | `/Applications/Chimera.app` → `chimera --version` prints `chimera 0.10.0 built 2026-12-05T19:27:09Z` |
| Pool versions | `~/Desktop/Mixxer/agent/toolkit/MIXXER_IN_CHIMERA.md:4-6`: "Chimera 0.10.0 (all four pool computers run it)" |
| Chimera data folder here | `~/Library/Application Support/Chimera` (has `plugins/`, `plugin-cache/`, `plugin-runs/`, `sessions/` …) |
| Heads installed here today | `hunyuan3d-glb-mac`, `hunyuan3d-mac`, `mixxer-visualizer` (an older user-made Mixxer Head), `perspective-shadow`, `sf3d-mac`, `zimage-mac` |
| Blender | `/Applications/Blender.app` 5.2.2; bundled Python 3.13 with numpy 2.3.4 (`Contents/Resources/5.2/python/bin/python3.13`), no Pillow |
| Python Chimera uses for Heads here | `/usr/bin/python3` 3.9.6 (no `/opt/homebrew/bin/python3`; Xcode present). numpy/Pillow live in the user site (`~/Library/Python/3.9/...`), which `-E -s` hides *(verified: `python3 -s -E -c "import numpy"` fails)* |
| Chimera3D project venv | `/Users/fxfx/Desktop/Chimera3D/.venv` (Homebrew Python 3.12.13; numpy 2.5.5, Pillow 13.0.0, onnxruntime 1.32.0; 188 MB, 5,043 files) |

Files read: `heads/README.md`, `heads/MAKE-A-HEAD.md`, `heads/TEMPLATE/*`, `heads/room-3d/*`,
`heads/hunyuan3d-mesh/*`, `heads/hunyuan3d-mac/*`, `heads/comfyui-image/*`, `heads/rig-transfer/*`,
`heads/zimage-mac/plugin.json`, `app/headkit/run.py`, `app/heads/mixxer/*`, `app/builtin-heads/*`
(byte-identical copies of `heads/<id>`, enforced by `TestBuiltInHeadsMatchTheRepo`, `app/asset_tools_test.go:30`),
`app/plugins.go`, `app/hub_plugins.go`, `app/plugin_chat.go`, `app/headmaker.go`, `app/heads_builtin.go`,
`app/plugintest_cli.go`, `app/gpu_heads.go`, `app/hub.go` (steps), `app/node.go` (worker), `app/chat.go`,
`app/ollama_pictures.go`, `app/picture_above.go`, `app/song_above.go`, `app/assets_make.go`, `app/tools.go`,
`app/config.go`, `app/chat_notes.go`, `app/model_viewer.go` + `app/viewer3d.html`, `app/README.md`,
`docs/guide.md` (Heads, long tasks, files, limits), `tests/plugin-network/*`.

---

## 2. The mental model

```
 asker's computer                      hub (host)                         Head's computer
 ───────────────                       ──────────                         ───────────────
 chat message ──► GET /v1/plugins?q=words&accepts=<picture mime>  ──► ranks Heads advertised in heartbeats
              ◄── candidates (most relevant first)
 gate: "should this tool handle it?"  (helper model, on ANOTHER computer when the Head isn't the asker's own)
 input JSON {request, image?, return} ──► POST /v1/steps {kind:"run_plugin", plugin, input} ──► queue
                                                                   assign ──► worker polls, gets step
                                                                              reads options from words with
                                                                              ITS fastest shared model
                                                                              runs run.py in a sandbox
              ◄── SSE events: assigned, status(+fraction), note, file(base64), delta(summary), done
 saves files with the chat (sessions/files/<chat>/<id>)          ◄── POST /v1/steps/{id}/complete {files}
```

* The asker never runs the Head unless the Head is installed on the asker's own computer
  (`REPO/heads/README.md:171-174`).
* A Head step is charged by time: 2 credits a minute (`secs/30`), never more than the hub's own clock
  (`REPO/app/hub.go:2003-2011`); the owner gets a bonus of `max(0.1, 0.5 × charge)` per run for someone else
  and 1 credit per 4-5 star rating from someone else (`REPO/app/hub_plugins.go:20-24`, `hub.go:2020-2030`).
  Your own computers are free. Everyone starts with 1,000,000 test credits (`hub.go:30`).

---

## 3. (a) `plugin.json`, field by field

Parsed into `PluginManifest` (`REPO/app/plugins.go:63-107`) by `readManifest` (`plugins.go:215-265`).
Unknown fields are ignored (Go `json.Unmarshal`), so a 1.1.0 field like `lend` is harmless on 0.10.0.

| Field | Type (Go) | Default / validation | Meaning and who uses it |
|---|---|---|---|
| `chimera_plugin` | int (`Format`) | not checked | Format number; always `1` in every Head. |
| `id` | string | **required**; trimmed; must match `^[a-z0-9][a-z0-9-]{1,47}$` (`plugins.go:58,230-232`), so 2-48 chars, lowercase, digits, dashes | Routing key **across the whole pool**: two computers advertising the same id are one Head to the hub (it counts devices and keeps the info of the highest `version`, `hub_plugins.go:411-426`). The cache folder is `plugin-cache/<id>`. Folder name should equal the id (convention; Chimera reads the id from the file). |
| `name` | string | defaults to `id` (`plugins.go:233-235`) | Shown to people (Settings → Heads, chat "plugin" event, Library title, truncated to 120 chars `hub_plugins.go:148`). **Weighs most in routing (+3 per matching request word, substring match on `name + " " + id`).** Head maker caps it at 60 chars (`headmaker.go:178`). |
| `version` | string | none | `x.y.z`, compared numerically (`main.go:329-344`). Library entry is rewritten only when the same owner advertises a higher version; a verified entry goes back to "unverified" until its next successful run (`hub_plugins.go:157-166`). The maker bumps the patch number on each save (`headmaker.go:535-544`). |
| `summary` | string | none | One sentence: what it makes. Routing +1.5; shown in Settings → Heads; Library summary (truncated to 600 chars, `hub_plugins.go:149`); **put in the gate prompt and the options prompt** (§6.6). |
| `when_to_use` | string | none (maker requires it) | Cases in the words people use. Routing +1; **the gate model reads it** ("Use it when: …"). No length cap in code; keep it ≤ ~400 chars. |
| `when_not_to_use` | string | none | Library "Not for: …". A request word found **only** here (as a word, endings allowed) costs −1.5. Words inside round brackets are ignored, so use brackets to say who does it instead: "(a 3D model Head does those)" (`hub_plugins.go:275-300,307-324`). Never put your own job's words here. |
| `tags` | []string | none | Routing +2.5 (substring match on the joined tags + task_kinds). Library keeps the first 10 tags+kinds (`hub_plugins.go:88-98`). Maker: ≤ 16 tags, ≤ 40 chars each. |
| `task_kinds` | []string | none | Also matched as tags. Read by Chimera's game-asset maker: a Head with `produces` `model/gltf-binary`, `accepts` `image/png` and a kind/cap in {`mesh-generation`, `image-to-3d`, `mesh-gen`, `mesh`, `3d`, `3d-generation`, `image-to-mesh`} is used as a **game-prop mesh maker** (`assets_make.go:75-86`); `image-generation` + `produces image/png` marks a picture maker (`assets_make.go:65-72`). **Avoid those kinds in splat-gen** or game-asset jobs will be sent to it. |
| `accepts` | []string (MIME) | empty = words only | MIME types of the one input file. Wildcards `type/*` and `*/*` work (`hub_plugins.go:363-372`). With a picture attached only Heads accepting its type are candidates; with no file only Heads with empty `accepts` or `optional_input: true` (`hub_plugins.go:439-444`). Shown in the Library as "Takes". |
| `optional_input` | bool | false | Runs both with a file and from words alone (Z-Image, Mixxer). |
| `produces` | []string (MIME) | none | **The asker keeps only files whose sniffed type matches** (`plugin_chat.go:126-137`); others are dropped with a note "Left out X: <Head> says it makes …". Also decides which "picture above" uses a Head can serve (§5.3). Try shows them as "Left out" but still saves them. `--plugin-test` and code-submitted steps do not filter. |
| `entry` | string | **required**, must be inside the folder (`plugins.go:236-241`) | The script. |
| `interpreter` | string | `python3` | `""`, `python`, `python3` → Chimera's Python with `-E -s`; `sh` → `/bin/sh` (not on Windows) (`plugins.go:273-285`). Anything else = "needs Python 3 on this computer". |
| `network` | string | `""` = no network | `localhost`: servers on this computer (macOS still blocks the internet; Linux shares the whole network). `local-ports` (1.1.0 only): only the run's own port `CHIMERA_PORT` + `local_ports`, no Unix sockets (`plugins.go:246-263, 949-989`). Chimera's own ports 7470-7474 and the hub port are always denied (`plugins.go:1123-1141`). Any network Head gets `CHIMERA_PORT`. **0.10.0 rejects `local-ports`.** |
| `local_ports` | []int | only with `local-ports`; ≤ 8; 1-65535 | E.g. `[11434]` for Ollama. |
| `gpu` | bool | false | Needs most of the GPU. On a PC with its own graphics card the Head isn't offered or run while an engine holds the GPU, and an engine waits for running GPU Heads (`gpu_heads.go:8-59`); on Linux it also gets the NVIDIA device nodes. On a Mac it changes nothing (shared memory). |
| `lend` | *bool | absent = lent | `false`: not run for other people until the owner ticks Lend in Settings → Heads (1.1.0; `plugins.go:427-432`). Owner's own computers always may use it. |
| `env` | []string | names must match `^[A-Z_][A-Z0-9_]{0,63}$` and **not start with `CHIMERA_`** (`plugins.go:59,459-463`) | Environment variables passed through from the environment Chimera itself was started with. On a Mac app started from the Dock, set them with `launchctl setenv NAME value` before opening Chimera (`heads/README.md:76-77`). `CHIMERA3D_HOME` is fine (its prefix is `CHIMERA3`, not `CHIMERA_`). |
| `timeout_s` | int | ≤ 0 → 1800; clamped to 30…7200 (`plugins.go:242-245`) | Hard limit for one run. |
| `options` | JSON schema object | none | What a small model on the Head's computer fills from the words (§4.3). Only `type: object` with `properties` of type `boolean`, `number`, `integer`, `string` (≤ 200 chars), `array` (≤ 20 items, with `items`) survive; `enum`, `minimum`, `maximum` are enforced (numbers clamped, integers rounded); nested objects are dropped (`plugin_chat.go:650-659, 819-884`). Library lists the option names. |
| `pose_picture` | string | none | Rig Heads only: a picture of the template pose; its presence makes Chimera treat the Head as the rig Head (`assets_make.go:110-117`). |
| `maker` | JSON | absent for hand-written Heads | The Head maker's settings, read by `headkit/run.py` (§3.3). A Head without it can't be edited in the maker. |

What travels to the hub and other computers (`PluginInfo`, `plugins.go:137-158, 394-415`): id, name,
version, summary, when_to_use, when_not_to_use, task_kinds, tags, accepts, produces, the probe's `caps`,
options schema, `have` (probe OK and no error), note (what's missing), optional_input, gpu, not_lent.
**Not sent:** entry, interpreter, network, env, timeout, maker. A device advertises at most 32 Heads
(`hub_plugins.go:33`, `hub.go:688-690`); the hub keeps at most 200 Head library entries.

### 3.1 Real manifests (verbatim excerpts)

```json
// REPO/heads/room-3d/plugin.json (abridged)
{"chimera_plugin": 1, "id": "room-3d", "name": "3D scene from a photo", "version": "0.2.5",
 "summary": "Rebuilds the scene in a photo or render as a 3D scene: ... Rendered in Blender (EEVEE) and saved as one GLB.",
 "when_to_use": "Someone attaches a photo, render or painting of a scene (a room, an office, ...) and asks to turn it into a 3D scene, environment or game level, ...",
 "when_not_to_use": "A single object or a character on its own (a 3D model Head does those), new pictures or changes to a picture, rigging, anything that wants words back.",
 "tags": ["scene", "3d scene", "3d room", "room", ...], "task_kinds": ["scene-reconstruction"],
 "accepts": ["image/png", "image/jpeg", "image/webp"], "produces": ["model/gltf-binary", "image/jpeg"],
 "entry": "run.py", "interpreter": "python3", "network": "localhost", "gpu": true,
 "env": ["COMFYUI_URL", "OLLAMA_HOST", "ROOM3D_VISION", "ROOM3D_BLENDER", "ROOM3D_PYTHON"], "timeout_s": 7200,
 "options": {"type": "object", "properties": {
   "detail": {"type": "string", "enum": ["low", "mid", "high"], "description": "how many triangles each object keeps, for games: low, mid (default) or high"},
   "max_objects": {"type": "integer", "minimum": 1, "maximum": 24, "description": "the most objects to make, only when a number of objects is asked for (default 12)"},
   "seed": {"type": "integer", "minimum": 0, "maximum": 2147483647, "description": "a fixed seed to repeat a result"}}}}
```

```json
// REPO/app/heads/mixxer/plugin.json (abridged): no options schema, words parsed in run.py
{"id": "mixxer", "name": "Mixxer", "version": "1.0.0",
 "accepts": ["audio/wave", "audio/wav", "audio/x-wav", "audio/mpeg", "audio/aiff", "audio/x-aiff", "audio/flac", "audio/x-flac", "audio/mp4", "audio/x-m4a", "audio/ogg"],
 "optional_input": true,
 "produces": ["video/mp4", "image/png", "image/jpeg", "text/plain", "application/json", "audio/midi", "audio/mp4"],
 "network": "local-ports", "local_ports": [11434], "lend": false,
 "env": ["MIXXER_HOME", "MIXXER_APP", "MIXXER_DIRECTOR_EMBED", "OLLAMA_HOST"], "timeout_s": 7200}
```

Other patterns worth copying: `hunyuan3d-mac` has an option literally named `remove_background` — that name
switches on Chimera's pre-cut of plain-backdrop pictures (§5.3). `comfyui-image`/`zimage-mac` show
`"accepts": []` (words only) vs `"accepts": [images], "optional_input": true`.

### 3.2 The probe (`<entry> --probe`)

Run by `probePlugin` (`plugins.go:339-357`): **outside the sandbox, with your rights**, cwd = the Head's
folder, env = the bare Head environment without `CHIMERA_OUT/CACHE/STEP` (but with `CHIMERA_BLENDER`),
90 s timeout. Its last stdout line that starts with `{` is parsed:

```json
{"have": true, "caps": ["mesh-editing"], "missing": [], "sandbox": {"read": ["/abs/folder", ...]}}
```

* `have:false` → the Head is listed as *Can't run here: <missing joined with "; ">* and not offered.
  A probe that prints no JSON → error "its --probe didn't print JSON". Exit code is ignored.
* `caps` travel to the hub (candidates show them; `NeedCaps` steps require them, `hub.go:1029-1033`).
* `sandbox.read`: absolute, specific folders the run must read. Dropped silently (logged) when too broad:
  `/`, `/Users`, `/Volumes`, `/home`, `/root`, the home folder or anything above it, a direct child of
  `/Users` or `/home`, or anything inside Chimera's data folder other than the Head's own folder
  (`plugins.go:851-890`). `/Volumes/Extreme SSD/...` subfolders are allowed. The Head's own folder is always
  readable (`plugins.go:546`).
* Re-probe policy (`plugins.go:303-320`): a probe result is reused for 10 minutes (`pluginProbeEvery`) unless
  `plugin.json`'s modification time changes or the folder moves (or the last probe failed while Ollama was
  down and Ollama answers now). **Changing `run.py` alone does not re-probe**: touch `plugin.json`, or press
  Try (Try always re-probes, `headmaker.go:725`).
* Keep it cheap: it runs every 10 min per Head on every computer. A probe that lists `~/Downloads` makes
  macOS ask the person every time (Mixxer avoids it, `app/heads/mixxer/run.py:174`); a first look at an
  external volume may also raise a one-time macOS permission prompt for Chimera.

### 3.3 The Head maker's `maker` block (for no-code Heads)

`HeadSpec` (`headmaker.go:41-60`): `format` (1), `kind` (`program`|`server`), `input`
(`picture`|`words`|`either`), `output` (subset of `picture`, `model`, `video`, `sound`, `text`, `file` →
`image/*`, `model/*`+`application/x-blender`, `video/*`, `audio/*`, `text/*`+`application/json`, `*/*`,
`headmaker.go:104-114`), `command`, `command_no_input`, `url`, `method` (POST|GET|PUT), `body` (JSON template),
`upload_field`, `health_url`, `result_field` (e.g. `images.0`), `reads` (extra folders), `options`
(`HeadOption`: `name` `^[a-z][a-z0-9_]{0,31}$`, `type` number|integer|boolean|choice|text, `description`
≤ 300 chars, `default`, `min`, `max`, `choices` 2-30, `yes`/`no` text for booleans), `typical_s`.
Placeholders: program `{{prompt}} {{input}} {{name}} {{out}} {{cache}} {{blender}} {{seed}}` + settings;
server `{{prompt}} {{input_base64}} {{input_data_url}} {{name}} {{seed}}` + settings (`headmaker.go:98-101`).
A made Head's manifest always has `accepts: ["image/*"]` (or `[]` for words), `network: "localhost"` for
servers, and `run.py` = Chimera's own `headkit/run.py` (`headmaker.go:510-531`). The maker is for wrapping a
program or server around one picture; **Chimera3D needs a hand-written Head** (model input, our own parsing).

---

## 4. (b) The `run.py` contract

### 4.1 How it is started (`runPlugin`, `plugins.go:509-671`)

* Command: `<python> -E -s <head>/<entry> <out>` (or `/bin/sh <entry> <out>`), wrapped in the sandbox.
  `<python>` is Chimera's: Mac `/opt/homebrew/bin/python3`, then `/usr/local/bin/python3`, then
  `/usr/bin/python3` if Xcode tools exist (`tools.go:446-486`); Windows the `py` launcher (when `py -3`
  works), else `python3`/`python`, else uv's Python; Linux `python3`, else uv's.
* **cwd** = the run folder `<data>/plugin-runs/<id>-<random>/` (the parent of `out/`), deleted after the run.
* **argv[1]** = `<data>/plugin-runs/<id>-<random>/out` (also `CHIMERA_OUT`).
* **Environment** (`pluginEnv`, `plugins.go:452-482`): `LANG=en_US.UTF-8`, `PYTHONDONTWRITEBYTECODE=1`,
  `PYTHONNOUSERSITE=1`, `HOME=<real home>`, pass-through `PATH TMPDIR SYSTEMROOT SystemRoot WINDIR COMSPEC TEMP
  TMP USERPROFILE APPDATA LOCALAPPDATA PROGRAMDATA` when set, your manifest's `env` names when set, and
  `CHIMERA_OUT`, `CHIMERA_CACHE` (`<data>/plugin-cache/<id>`, kept between runs), `CHIMERA_BLENDER` (full
  path of the newest Blender found, e.g. `/Applications/Blender.app/Contents/MacOS/Blender`; rig-transfer also
  accepts a `.app` path), `CHIMERA_STEP`, and `CHIMERA_PORT` for network Heads. `PATH` is whatever Chimera
  got: from the Dock that is only `/usr/bin:/bin:/usr/sbin:/sbin`, so use absolute paths.
* `CHIMERA_STEP` values: hub step id (8 chars) for pool runs, `here-<gen>` for a chat run on the asker's
  own computer, `try-<id>` from Settings → Heads → Try, `plugin-test` from the CLI, `asset-<6>` for game
  assets, `<job>-<id>` for characters. room-3d uses `try-` to skip its "these words don't ask for 3D" check
  (`heads/room-3d/pipeline.py:569`).
* stdin = the input JSON (≤ 48 MB, `pluginInputMax`, `plugins.go:52`); stdin is closed after it.

### 4.2 What arrives on stdin, by caller

| Caller | JSON |
|---|---|
| Chat with a picture, or words-only routed to a Head (`plugin_chat.go:106-113`) | `{"request": words, "return": "files", "image"?: {"name", "data_base64"}}` → on the Head's computer `options` is added (read from the words; `{}` if the Head has no schema or no model) |
| Picture above (§5.3) | same, with the earlier picture as `image` (maybe pre-cut to a PNG) and possibly rewritten words |
| Song above | same, with the song as `image` (≤ 32 MB, `song_above.go:22`) |
| Settings → Heads → Try / `POST /api/heads/{id}/try` (`headmaker.go:681-745`) | `{"request", "return": "files", "image"?}` + `options` read from the words by a local model; the API accepts **any** base64 `image` (only the UI picker is `accept="image/*"`) |
| Pool step submitted by code (`assets_make.go:219-230`) | whatever the caller sent; Chimera's own callers send `{"request", "return": "files", "options": {...}, "image"?}`. **If `options` is present no model reads anything** (`plugin_chat.go:673-684`) |
| `chimera --plugin-test <dir>` (`plugintest_cli.go:19-81`) | exactly your stdin; **options are not read from words** |

So: `image` is "the attached file", any type (Mixxer even reads `req.get("image") or req.get("audio") or
req.get("file")`, `app/heads/mixxer/run.py:1438`). `options` may be missing: always use
`req.get("options") or {}`. `return` is always `"files"`.

### 4.3 Options: who fills them and how

* On the Head's computer, just before the run (`withPluginOptions`, `plugin_chat.go:691-707`), only if the
  input has no `options` key and the Head runs there. `readPluginOptions` (`plugin_chat.go:750-807`): needs a
  schema with properties and Ollama running; for someone else's request only the owner's **shared** models
  count; picks the "fastest chat model" (`fastestChatModel`, not the helper); thinking off; temperature 0;
  `num_ctx` sized to the prompt; `format` = your schema (structured output); 90 s timeout; a model loaded
  just for this is unloaded right after (`keep_alive 0s`).
* Prompt, verbatim (`plugin_chat.go:661-662, 768-771`):
  system: `You set the options of a tool from what a person asked for. Reply with JSON only, following the
  schema.\nInclude only the options the request asks for, in words or numbers; leave everything else out so
  the tool uses its defaults. An empty object {} is a fine answer.`
  user: `Tool: <name>. <summary>\nOptions (JSON schema): <your options JSON>\n\nRequest: <words>`
* The answer is cleaned (`cleanOptions`): unknown keys dropped; wrong types dropped; numbers clamped to
  min/max; integers rounded; enums enforced; strings ≤ 200 chars; arrays ≤ 20 items. The asker sees a note
  "Options from your request: size m 1.8, …" or "(Couldn't read options …)".
* Small models sometimes fill options nobody asked for. Convention (room-3d `pipeline.py:43-46`, rig-transfer
  `run.py:25-35`): a `SAYS` table of regexes, and keep a model-filled option only when the words mention it.
  The templates do this.
* Option names: `remove_background` has a side effect (§5.3). Option descriptions are the only instructions
  the model gets: say defaults and "only when a number is given".

### 4.4 Files back

* Write results into `argv[1]`. List them in the result's `files` (`{"path": "name.ext"}`, relative to the
  output folder; subfolders allowed). If the list is empty Chimera takes every top-level regular file whose
  name doesn't start with `.` (`plugins.go:675-693`). Put scratch work in `out/.work/` (dot-folder) and
  list your files explicitly.
* Each listed path must stay inside the output folder after resolving symlinks, be a regular file,
  ≤ 32 MB (`pluginFileMax`), all ≤ 64 MB (`pluginFilesMax`) (`plugins.go:49-51, 700-731`); a violation fails
  the whole run. Names are flattened to the base name. Size/sha256/width/height are recorded.
* Type = `sniffMIME(name, bytes)` (`plugins.go:735-773`): Go's `http.DetectContentType`, then by extension when
  that says octet-stream or text/plain: `.json` application/json, `.glb` model/gltf-binary, `.gltf`
  model/gltf+json, `.obj` model/obj, `.stl` model/stl, `.ply` model/ply, `.fbx` model/fbx, `.blend`
  application/x-blender, `.flac` audio/flac, `.aif*` audio/aiff, `.txt`/`.md` text/plain; `.usdz` zip →
  model/vnd.usdz+zip; `.m4a/.aac` → audio/mp4; ogg → audio/ogg. So `.mtl` is `text/plain; charset=utf-8`,
  `.splat` is application/octet-stream, `.spz` is application/x-gzip, `.zip` application/zip — add those to
  `produces` if you return them. *(verified: `.glb` → model/gltf-binary, ASCII `.ply` → model/ply)*
* Keep files ≤ 30-31 MB to be safe (room-3d `MAX_FILE = 30 << 20`; Mixxer `FILE_MAX = 31 MB`,
  `STEP_MAX = 62 MB`), and say so in the error when over (Mixxer shrinks videos with `avconvert`).

### 4.5 The result (last JSON line on stdout)

```json
{"ok": true, "summary": "One short paragraph of what was made, with the numbers.", "files": [{"path": "a.glb"}]}
{"ok": false, "error": "What went wrong and what to ask instead.", "retryable": false}
```

* Parsed from the last stdout line starting with `{` (`plugins.go:359-369, 646-671`). stdout is capped at
  96 MB (`pluginOutMax`); past that it stops being stored and the result line is lost. Don't print logs to
  stdout.
* Success needs `ok:true` **and** exit code 0. Otherwise the error is `error`, or "The <id> plugin stopped
  (exit code N). <last 300 chars of stderr>".
* `summary` becomes the chat reply text (empty → "<Name> made N files."). Later, every chat model in that
  chat reads it inside this note (`chat_notes.go:357-371`), verbatim:
  `[Chimera: this message went to <Name>, one of Chimera's tools (a Head), not to you. It made <file> (a 3D
  model) and said: “<summary>”]` → keep it ≤ ~300 chars, factual, numbers first (small models have 8-32K
  context). `error` is shown to the person: plain words, what to ask instead.

### 4.6 Progress (stderr)

* One JSON object per line: `{"event": "progress", "fraction": 0.4, "message": "…"}` (`plugins.go:606-630`).
  `fraction` optional (−1 → shown as 0 in chat); `message` truncated to 200 chars. Send one at least every
  20 s during long work (the asker's UI; the worker itself reports to the hub every ≤ 5 s regardless,
  `node.go:1036-1056`, so the hub's 30 s stall rule never trips on a quiet Head).
* Other stderr lines are kept as an error tail (last ~8-16 KB). **A single stderr line over 1 MB stops
  Chimera reading stderr** (`sc.Buffer(64 KB, 1 MB)`, `plugins.go:607`) and the Head can then block on a full
  pipe until it times out: keep library chatter out of stderr or capture it into a log file (hunyuan3d-mac
  writes the child's output to `job.log` and its own events to a pipe fd, `heads/hunyuan3d-mac/run.py:176-219`).
* Keep the last job's log in `CHIMERA_CACHE/last-job.log` (hunyuan3d-mac, Mixxer, rig-transfer
  `last-rig.log`): the run folder is deleted afterwards.

### 4.7 Exit codes and retries

| Exit | Meaning | Retry |
|---|---|---|
| 0 | done (with `ok:true`) | — |
| 1 | failed | only if the JSON says `retryable:true` |
| 2 | bad input | never (even without JSON) |
| 3 | can't run on this computer (not installed, server down) | always |

Exact rule: `retryable = po.Retryable || code == 3 || (no JSON && code != 2)` (`plugins.go:659`). A retryable
failure is re-queued on **another** computer (the failing one is excluded), at most 3 attempts in all
(`hub.go:35, 1906-1923`); if no other computer has the Head the step fails after 30 s ("No device that can
run this is lending right now", `hub.go:2076-2083`). So use `retryable:false` for "your words/file are wrong".

### 4.8 Timeouts and stopping

* `timeout_s` (30-7200) → on expiry, and on the asker's Stop, Chimera sends **SIGTERM to the Head's whole
  process group**, waits up to 20 s (`cmd.WaitDelay`), then SIGKILL; after `Wait` it SIGKILLs the group again
  (`plugins.go:581-632`, `exec_unix.go:20-41`). A timeout returns "The <id> plugin timed out after Ns."
  (retryable). Children started in their own session (`setsid`, `start_new_session=True`) **survive**: don't
  do that, or kill them yourself (Mixxer does, `run.py:782-820`).
* Other clocks: probe 90 s; options read 90 s; gate 45 s, and 8 s to be picked up elsewhere
  (`plugin_chat.go:557, 576`); hub: assigned-but-not-started 20 s, running-but-silent 30 s
  (`hub.go:33-34`), queued > 20 min fails (`hub.go:40`); finished steps (and their files) kept in hub memory
  10 min (`hub.go:2088-2090`). A hub restart loses running steps (MIXXER_IN_CHIMERA.md:78-79).

### 4.9 The sandbox (where a Head may read and write)

**macOS** (`macPluginSandboxProfile`, `plugins.go:991-1024`), via `sandbox-exec`, rules in this order (later
wins): allow default; network rules; **deny reading `/Users`, `/Volumes`, `/private/var/root`**; allow reading
the Head's folder, the probe's `sandbox.read`, the program's own install (`toolHome(interpreter)`) and the
write folders; deny reading Chimera's data folder; allow back the parts of it inside the read list; allow
`file-read-metadata` on every ancestor folder (so `realpath` and Metal work); **deny all writes**; allow
writes to the run folder, the cache, `/private/var/folders`, `/private/tmp`, `/dev/null`, ttys, `/dev/fd`;
then deny writes inside the data folder except run folder and cache. Every path is added both as written and
symlink-resolved (`existingPaths`, `plugins.go:892-912`).

**Linux**: `bwrap` (`plugins.go:1147-1184`): `/` read-only, `/home` `/root` `/tmp` and the real home empty,
reads bound back read-only, data folder hidden, writes (run folder, cache) bound read-write, `--unshare-all`
(no network) unless `network` set (`--share-net` = the whole network), NVIDIA nodes passed when `gpu: true`.
Without bwrap: an `unshare` namespace that hides homes and the data folder but leaves the rest writable.

**Windows**: no sandbox. Heads are off unless Settings → Heads → "Run Heads without a sandbox on this
computer" (`config.json` `unsandboxed_heads`); then they run with the owner's rights (`plugins.go:571-579`).

Verified on this Mac with Chimera 0.10.0 (a test Head reading/writing; all test files removed afterwards):

| Action inside the Head | not declared | folder in `sandbox.read` | + `plugin-cache/<id>` symlinked to the SSD |
|---|---|---|---|
| read `/Volumes/Extreme SSD/…/models/hello.txt` | denied | **OK** | OK |
| list the SSD folder above it | denied | denied | denied |
| write into `CHIMERA_CACHE` | OK (local disk) | OK | **OK, lands on the SSD** |
| write directly to the SSD | denied | denied | denied |
| write `/private/tmp/x` | OK | OK | OK |
| list `~/Desktop` | denied | denied | denied |

Also verified: a venv Python under `~/Desktop/Chimera3D/.venv` runs inside the sandbox once the probe lists the
venv and its base Python (Homebrew framework) — exactly what the templates' probes do. macOS created `._*`
sidecar files for everything written on the exFAT SSD (directories too).

### 4.10 Reference implementation patterns (copy these)

* **Stdlib front, heavy back.** `run.py` stays standard-library; the work runs in another Python:
  room-3d `os.execve`s into ComfyUI's venv (`heads/room-3d/run.py:178-187`); hunyuan3d-mac spawns
  `venv/bin/python job.py <event-fd>` with JSON on stdin and events on a pipe (`run.py:176-219`), and sets
  `HF_HUB_OFFLINE=1`, `HF_HOME`/`TORCH_HOME`/`XDG_CACHE_HOME`/`NUMBA_CACHE_DIR`/`MPLCONFIGDIR` under the cache
  (`run.py:89-103`); its probe lists the venv's symlink chain (`link_dirs`) so a uv/Homebrew base Python is
  readable.
* **Blender inside a Head** (room-3d `pipeline.py:460-497`, rig-transfer `run.py:163-185`):
  `blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python script.py -- args`, env
  `BLENDER_USER_RESOURCES=<cache>/blender`, `TMPDIR=<work>/tmp`; progress via a line prefix the script prints
  (`room3d:` / `PROGRESS f msg`). EEVEE on Metal works in the sandbox (1-3 s a view on the Studio).
* **Words decide when there is no schema** (Mixxer `pick_job`, `run.py:379-412`): regex scores; room-3d
  refuses a 20-minute job when the words don't ask for 3D (`WANTS_3D`, `pipeline.py:39-41`).
* **Caches by content** (room-3d keys runs by the photo's sha256; Mixxer keeps songs by hash) and **prune**
  (room-3d keeps 4 runs and 3 GB; Mixxer 8 renders, 12 analyses, 16 songs).
* **Locks** for one-at-a-time jobs (`fcntl.flock` on `<cache>/<name>.lock`, Mixxer `run.py:823-842`).

---

## 5. (c) Moving files between computers

### 5.1 The only channel: a step through the hub

There is no direct computer-to-computer file transfer and no shared drive. A file moves only inside a step:

1. Asker → hub: the input JSON (file as base64 in `image`), ≤ 48 MB JSON (`hub.go:1602-1625`).
2. Hub → worker: the step (in memory). Worker runs the Head.
3. Worker → hub: `POST /v1/steps/{id}/complete` with `files` (base64), ≤ 64 MB total (JSON ≤ 86 MB)
   (`hub.go:1460-1500`); the hub emits one `file` event per file and keeps them 10 minutes for replays.
4. Hub → asker: SSE `GET /v1/steps/{id}/events`: `assigned`, `status` (message, fraction), `note`,
   `file` (`StepFile{name, mime, bytes, sha256, width, height, data}`), `delta` (the summary), `done` |
   `error` | `cancelled` | `requeued` (`hub.go:174-190, 1850-1882`).

Where files land:

| Stage | Location |
|---|---|
| Worker, during the run | `<data>/plugin-runs/<id>-<rand>/out/` (deleted after) |
| Worker, kept | `<data>/plugin-cache/<id>/` (yours to manage) |
| Hub | memory, 10 minutes after the step ends |
| Asker, chat | `<data>/sessions/files/<chat id>/<random 8-char id>` (no extension), served at `/api/files/<chat>/<file>`: pictures and sound inline, video with Range (1.1.0), everything else as a download (`sessions.go:307-329`, `api.go:721-740`). GLBs also show in the 3D viewer. |
| Asker, Try | `<data>/head-tries/<id>/<name>` |
| Asker, `--plugin-test` | `--plugin-out` folder (default `./plugin-test-out`) |
| Asker, game assets | the chat's folder (`~/Documents/Chimera/<chat title>/…`) and the shelf `<data>/shelf` |

### 5.2 One Head's output feeding another computer's Head

* **Heads can't do it themselves**: "a Head can't run other Heads" (room-3d README:58) and "a Head can't read
  another Head's folder" (rig-transfer README:46). rig-transfer gets the 3D Head's scripts by Chimera copying
  them into its own `shape3d/` at install (`asset_tools.go:1189-1199`).
* **Chimera's own chaining (the pattern to copy)** — `assets_make.go:171-217`: the orchestrating computer
  submits `submitReq{Kind: "run_plugin", Plugin: head, Input: input, Target: <device id>, Purpose: "…"}`,
  follows the events, collects `file` events (deduplicated by name+sha256; reset on `requeued`), and feeds the
  bytes into the next step's input. Its inputs always include `options`, so no model is asked
  (`assetInput`, `assets_make.go:219-230`). That is how a picture made on one computer becomes a mesh on
  another and a rigged character on a third.
* **In a chat, the "above" paths** (words alone, Best available, right after a Head's reply):
  * *Picture above* (`plugin_chat.go:456-510`, `chat.go:1349-1381`): the last reply's PNG/JPEG/WebP goes to
    a Head for one of three uses, each confirmed by the gate: `edit` (Heads producing only pictures), `3d`
    (Heads producing `model/*`), `video` (Heads producing `video/*`). Hint words reorder them (`3d`, `mesh`,
    `model`, `glb`, `gltf`, `obj`, `sculpt`, `print`, `rig` → 3D first). **splat-gen qualifies for `3d`**
    because it produces `model/*`.
  * *Song above* (`song_above.go`): the last reply's audio goes to a Head that produces `audio/*`.
  * **No model above**: a reply with a 3D model or video blocks the picture-above path entirely
    (`headPicture`, `plugin_chat.go:327-349`), and nothing routes a GLB onward. A ~140-line Go change
    mirroring `song_above.go` ("model above": last reply's `model/*` file → a Head that accepts and produces
    `model/*`) would make *"decimate it to 20k"* after a splat work in chat. Not present in 1.1.0.
* **Programs outside Chimera** can drive the hub directly: `POST http://<hub>:7480/v1/steps` with header
  `Authorization: Bearer <token>` and body `{"kind": "run_plugin", "plugin": "<id>", "input": {...},
  "target": "<device id>", "private": true, "purpose": "..."}` → `{"id", "status"}`; then read
  `GET /v1/steps/<id>/events` (SSE). `GET /v1/plugins?q=<words>&accepts=<mime>&limit=10` lists candidates.
  `token`/`device_id`/`hub_address` are in `<data>/config.json` (`config.go:12-21`): treat the token as a
  password; never put it in a Head (Heads can't read the data folder anyway).
* **Same-computer shortcuts:** `POST http://127.0.0.1:7470/api/heads/<id>/try` (header `X-Chimera: 1`, body
  `{"request", "image"?}`, SSE `status`/`note`/`done` events; options read by a local model; results in
  `head-tries/<id>/`), or `chimera --plugin-test` (deterministic, options from your JSON).

### 5.3 What Chimera does to the picture first

For a picture-above `3d` use, if the chosen Head's options schema has a property named exactly
**`remove_background`** (`cutsItsOwn`, `picture_above.go:66-73`), Chimera cuts the picture out of its plain
backdrop (only when ≥ 90 % of the picture's edge is backdrop, `meshCutEdge = 0.9`, `picture_above.go:39`),
crops with 12 % margin and sends an RGBA PNG whose transparent pixels keep their colours
(`picture_above.go:198-205`). Scenes (edge 0.48-0.74 in Chimera's measurements) are never cut. splat-gen's
template names its option `remove_background` on purpose and must drop transparent pixels.

### 5.4 Consequences for the photo → splat → refine → Mixxer pipeline

| Option | How | Cost |
|---|---|---|
| A. One Head does the chain | splat-gen calls the same `c3d` engine for refine steps (decimate/scale/orient/export smallest) in one run, from options or words | No Chimera change; works in chat today (photo attached, or picture above) |
| B. "Model above" in Chimera | Go change mirroring `song_above.go` | Small PR to the user's own Chimera repo; needs all computers updated |
| C. Orchestrator script | a trusted script on the main computer submits `run_plugin` steps with `Target` and `options` (the `assets_make.go` pattern) | Needs the device token; full control; no chat |
| D. Hand-off by person | save the GLB from the chat, send it to Chimera3D/Mixxer by hand | Works now |

---

## 6. (d) Discovery, installation, enabling, and what people and models see

### 6.1 Where Heads live

* Data folder = `os.UserConfigDir()/Chimera` (`main.go:194-201`), or `--data-dir`:
  Mac `~/Library/Application Support/Chimera`, Windows `%AppData%\Chimera`, Linux `$XDG_CONFIG_HOME/Chimera`
  (`~/.config/Chimera`).
* Heads folder: `<data>/plugins/`, plus every entry of `CHIMERA_PLUGINS` (a PATH-style list of Head folders or
  folders of Heads) (`plugins.go:175-213`). A folder counts when it holds `plugin.json`; names starting with
  `.` are skipped; first id found wins (data folder first). The Head's own folder is readable in the sandbox
  wherever it is (so a Head folder may sit on the SSD via `CHIMERA_PLUGINS`; it is read-only to the Head).
* Settings → Heads → **Open heads folder** opens it (`api.go:254-262`).

### 6.2 Discovery and probing

* The tool scanner runs every 60 s or when kicked (`tools.go:55-64`): finds Blender, ComfyUI, ffmpeg,
  Python, then scans Heads (reusing probes per §3.2). Kick it: `curl -s -X POST -H 'X-Chimera: 1'
  http://127.0.0.1:7470/api/tools/rescan` (room-3d `install.sh:31`; port may be 7471-7474).
* Each Head that can run becomes the device tool `plugin:<id>` (label "Head", `tools.go:297-308`) and its
  `PluginInfo` goes out with every heartbeat.
* Built-in Heads: `app/heads/<id>` is embedded and installed at start when `builtinHeadsWanted[id]()` says
  so (only `mixxer`, Mac with a Mixxer checkout + built app, `heads_builtin.go:37-39, 232-271`); updated when
  unchanged since installed, left alone when edited, never reinstalled once deleted (`heads.json`). Files
  `song-folders.txt` and `settings.txt` are the person's and survive updates (`heads_builtin.go:33`).
  `app/builtin-heads/` (zimage, hunyuan3d, rig-transfer) are installed by Models → Browse → Picture and 3D
  tools (`asset_tools.go:1135-1186`), tracked in `plugins/.chimera-heads.json`.

### 6.3 Enabled and lent

A Head is offered to a request (`hub_plugins.go:393-427`, `hub.go:1018-1040`) only if the computer is online,
**Connected (lending)**, not draining, **its Ollama answers** (`d.ollamaOK`: lending needs Ollama running with
a shared model; the fastest shared model also reads options), the Head's probe says `have`, and either the
owner lends Heads (Settings → Heads → "Let the pool use my Heads", `config.json` `lend_plugins`, default on,
`config.go:47,115`) **and** this Head (per-Head Lend switch, `head_lending`, default from `plugin.json`
`lend`, `config.go:73-76`), or the request is the owner's own. GPU Heads are advertised as unavailable while
an engine holds a discrete GPU (`gpu_heads.go:71-84`). On Windows also "Run Heads without a sandbox".
"Run on" (one device) and "Only my devices" restrict candidates; Offline uses this computer's Heads only.

### 6.4 What people see

* Settings → Heads: per Head a status light, **name + version**, the **summary** (or *Can't run here:
  <missing>*), **Lend**, **Change** (maker Heads), **Try**; buttons Make a Head, Open heads folder
  (`app/web/app.js:881-885`).
* Chat: a "plugin" event with the Head's name, notes ("2 Heads could do this; X fits it best.", the options
  read, "Left out …"), a progress bar with your messages, then the summary and the files: pictures inline,
  **GLB in a 3D viewer** (three.js `GLTFLoader` only, plays animations, no Draco/meshopt decoder,
  `viewer3d.html:23-25,77`; `isModel` = `model/gltf-binary` or `.glb`, `app.js:1272`), video/audio players
  (1.1.0), everything else a download card.
* Library → a "Head" entry: title, summary, "When to use / Not for / Takes / Gives back / Options: names /
  Runs on the computers that have it installed. Attach a picture in a chat and ask for it." (`hub_plugins.go:101-130`),
  star ratings, uses, verified after its first successful run for someone that returned a file; flagged after
  ≥ 3 ratings averaging < 2 (then hidden from routing).

### 6.5 How a request picks a Head (exact algorithm)

1. **Terms** = request tokens: lower-cased words `[a-z0-9][a-z0-9_+#.-]*`, ≥ 2 chars, minus stop words
   (`the and for with that this from into your you are how what can use using make write create please some
   about have will should in of to on an is it at by or as be do if my me we so up all one new`,
   `library.go:156-176`). With a picture, also minus `picture(s) image(s) photo(s) photograph pic(s) file(s)
   add put give get need want like just it thing`; without, minus `it just thing like want need`
   (`hub_plugins.go:246-265`).
2. **Match** per term, first hit only: in `name + " " + id` **+3**; in tags+task_kinds **+2.5**; in summary
   **+1.5**; in when_to_use **+1**; else if it is a word (with an ending) of when_not_to_use outside brackets
   **−1.5**. All hits are **substring** tests (`strings.Contains`). `match = sum / 6`
   (`hub_plugins.go:275-300`). `relevance = round2(clamp(match, 0, 1))`.
3. **Filter**: relevance ≥ 0.25 when there are terms; type rules from §3; not flagged.
4. **Rank** (`hub_plugins.go:333-361`): by uncapped match; inside each band of 0.2 below its leader, by rating
   score `(stars + 3.5×2) / (ratings + 2)`, then match, uses, id. Default `limit` 10.
5. **Gate** (`plugin_chat.go:267-314, 550-611`): a picture with no words → the top Head runs. Otherwise the
   Heads are asked in order, **up to 3**, until one says yes; with no model reachable, only the first may run,
   and only if relevance ≥ 0.75. Picking a specific model in the composer skips Heads entirely.

Gate prompt, verbatim: system `You decide whether a request should be handled by a tool or by a conversational
AI model.\nSay yes only when the person is asking for the thing the tool makes or does — not when they are
asking a question about it, talking about it, or want text. Reply with JSON only: {"use": true} or {"use":
false}.`; user `Tool: <name>: <summary>\nUse it when: <when_to_use>\n\nRequest: <words>\n\nShould this tool
handle the request?`. It runs on Hydra 1.0 when the prompt is ≤ 7,000 tokens (`helper.go:24,54-59`), else the
fastest model; temperature 0; schema `{"use": bool}`; for someone else's Head never on the asker's computer.

**Simulated with the real manifests** (Appendix B script; a port of steps 1-3):

| Request (input) | Ranked Heads (relevance) |
|---|---|
| make 3d text that says WRAITH (words) | chimera3d 0.92; comfyui-image 0.42 |
| make a 3d model of a dragon (words) | chimera3d 0.67 → gate decides; not run without a gate (< 0.75) |
| I want a visual for my edm song with a Chimera (words) | **chimera3d 0.50 only** — Mixxer 0.17 is dropped ("song" hits Mixxer's `when_not_to_use` "songs") |
| a music visualizer for Wraith with dark storm clouds (words) | mixxer 0.75 |
| decimate this model to 5000 triangles (words) | chimera3d 1.00 (runs, then asks for a file: chat can't attach one) |
| turn this photo into a point cloud (picture) | splat-gen 1.00 |
| make a 3d model of this (picture) | hunyuan3d-mac 1.00; room-3d 0.50 (splat-gen 0.17, dropped) |
| make this into a visualizer for my edm song (picture) | splat-gen 0.42 → gate |
| gaussian splats of this (picture) | splat-gen 0.92 |
| turn this room into a 3D scene (picture) | room-3d 1.00; splat-gen 0.67 (outside the 0.2 band) |

### 6.6 What models see of a Head, and how long it may be

| Who | Sees | Limits |
|---|---|---|
| Gate (Hydra 1.0 / fastest) | `name: summary` + `Use it when: when_to_use` | helper if ≤ 7,000 tokens; practical: summary ≤ 300 chars, when_to_use ≤ 400 |
| Options model (fastest shared, thinking off) | `name. summary` + the options JSON schema + the words | 90 s; string answers ≤ 200 chars; ≤ ~8 properties, descriptions ≤ 120 chars |
| Chat models afterwards | the Head's result `summary` inside the `[Chimera: …]` note | every later turn pays for it: ≤ 300 chars |
| Library readers | title ≤ 120, summary ≤ 600, content (when/not/takes/gives/options) | — |
| Long tasks (Hydra planner/workers) | nothing (Head entries never reach long tasks, `hydra.go:319`) | — |
| Engines | no Head tool; `make_assets` (game assets via Chimera's picture/3D/rig Heads), `ask_computer` (words only), `run_script` (sandboxed Python 30 s / Blender 2 min, `-I`, no site-packages) | — |
| Ollama chat models | no tools at all | — |

---

## 7. (e) The Mixxer Head, end to end

Folder `REPO/app/heads/mixxer/` (README, plugin.json, run.py 1,528 lines, song-folders.txt).

* **Installed** automatically on a Mac with a checkout that has `agent/toolkit/mixxer` and `toolkit.py` in
  `$MIXXER_HOME`, `~/Desktop/Mixxer`, `~/Mixxer`, `~/Documents/Mixxer` or `~/Developer/Mixxer`, and a built
  `Mixxer.app` (checkout, `/Applications`, `~/Applications`) (`heads_builtin.go:232-271`). The GitHub clone
  `MIXXER` has **no** `agent/toolkit`; the user's `~/Desktop/Mixxer` does.
* **Manifest:** words parsed in `run.py`, no `options` schema; `network: local-ports` + `local_ports: [11434]`
  (so it needs Chimera 1.1.0); `lend: false`; no `gpu` flag; timeout 7200 s.
* **Input:** `att = req.get("image") or req.get("audio") or req.get("file")` (`run.py:1438`). An attached song
  (WAV/AIFF/FLAC/OGG/M4A/MP3, sniffed by bytes) is stored in `<cache>/songs/<sha256[:16]>/` (`run.py:211-230`).
  Without one, the song is found **by name in the words**: an absolute path inside the allowed folders, or a
  fuzzy filename match in Mixxer's `Demo/` and the folders in `song-folders.txt` (default `~/Music`,
  `~/Downloads`; 5 levels deep, ≤ 60,000 entries; `run.py:144-161, 249-376`). A chat never attaches audio to a
  Head (`chat.go:169-185`).
* **Probe:** reads = Mixxer folder, Mixxer.app, `~/Library/Application Support/Mixxer/runtime`,
  `~/Library/Caches/Mixxer/director`, song folders (+ realpaths); never lists Downloads (`run.py:164-186`).
* **Job choice** `pick_job` (`run.py:379-412`): strong words ×3, weak ×1, ties by `stems, envelopes, beats,
  still, analysis, video`; no job words → video. Jobs: `video`, `still`, `analysis`, `beats`, `envelopes`,
  `stems` (`Job` methods `run.py:1131-1424`).
* **Runs** `/bin/sh <home>/agent/toolkit/mixxer --home <cache>/home <args>` with env `HOME PATH TMPDIR LANG
  MIXXER_APP MIXXER_TOOLKIT_HOME MIXXER_TOOLKIT_PORT=$CHIMERA_PORT OLLAMA_HOST NUMBA_CACHE_DIR MPLCONFIGDIR
  XDG_CACHE_HOME [MIXXER_DIRECTOR_EMBED]`, cwd `<out>/.work` (`Toolkit`, `run.py:700-820`). Requires
  `CHIMERA_PORT` in 1024-65535, else exit 3 "update Chimera" (`run.py:1442-1449`). One render/stems job per Mac
  (`flock` on `<cache>/mixxer.lock`), one analysis at a time (`analysis.lock`).
* **Video** (`run.py:1321-1424`): look = the words minus the song name and render words
  (`style_prompt`, default "moody atmospheric glow"); plan from words: whole / "from A to B" / "N seconds" /
  HD / 4K / vertical / square / WxH / subtle / strong / transparent (refused: ProRes too big). Default clip
  20 s starting `max(0, drop − min(5, want/4))`. Time estimate `frames × max(spf[q], 0.9 × pixels / 518,400) +
  (frames/240 + 1) × 25 + 45` s with spf draft 0.9, hd 2.0, 4k 6.0 (`run.py:648-655`); cut to fit 2 h.
  Toolkit call `video <song> <look> [--whole | --start S --end E] [--size WxH | --quality q] --intensity i
  --out work/video.mp4`. Returns `<song> - Mixxer[ 0m40-1m05].mp4` (shrunk with `avconvert` if > 31 MB) and
  `<song> - Mixxer preview.png` (an 8 s, 12 fps, 480 px animated PNG loop).
* **Still / analysis / beats / envelopes / stems**: `still --song --look --size --at --out`;
  `analyze <song> --md report.md [--out json] [--full]`; `beats --format csv|midi|audacity|json`;
  `envelopes --fps N [--channels …] [--spectrum N]` (24 channels: kick, snare, hats, bass, …, energy, drop,
  build, beat_pulse, bar_pulse …); `stems --set fast|six|best|roformer [--only …] [--instrumental]`, delivered
  as AAC `.m4a` at a bitrate that fits 62 MB.
* **Stop:** SIGTERM/SIGINT raise `Stopped`; the toolkit stops its render and closes its Mixxer (~4 s), strays
  on the run's port are killed, all within Chimera's 20 s.
* **3D model input: none.** Neither the Head nor the toolkit (`~/Desktop/Mixxer/agent/toolkit/MIXXER_TOOLS.md`)
  takes a mesh. The Mixxer **app** has "Your Object" (`MIXXER/src/mixxer/yours.py`): a model dropped on the
  viewport (or loaded with a button) for Looks that have that input — e.g. **Point Cloud Scan**
  (`CC_POINTSCAN`, `MIXXER/src/mixxer/defaults_list.py:2127-2133`: `'Dot Size': 0.0016, 'Points': 90000`).
  Accepted: `.obj .fbx .glb .gltf .stl .ply .usd .usda .usdc .usdz .abc` (`yours.py:16`). Import merges all
  meshes with transforms applied and bakes per-corner colour into `mx_model_col` from: the active colour
  attribute (corner or point domain), else the material's image texture sampled at the UVs, else Base Color
  (`yours.py:132-180`). **Meshes without faces are skipped and a file with no faces raises
  "No surfaces in <file>"** (`yours.py:226, 235`). So: give Mixxer a coloured *surface* (depth mesh, or splats
  turned into small quads); Mixxer makes the dots itself.
* Routing caveat: Mixxer's `when_not_to_use` says "…without one of the person's songs…", so the word "song"
  counts **against** Mixxer (§6.5). Its own notes list more misses (MIXXER_IN_CHIMERA.md:20-23). Worth a fix in
  the Chimera repo (add `song`, `track`, `edm`, `visual` to tags/when_to_use; bracket "songs").

---

## 8. (f) Conventions

* **Naming:** id = folder name, lowercase-dashes, unique in the pool; platform suffix when the same tool
  differs per platform (`zimage-mac`/`zimage-win`, `hunyuan3d-mac`/`-win`): one id = one manifest everywhere.
  Remember the substring rule (§6.5) when picking `name` and `id`.
* **Versions:** `x.y.z`, bump on every change (the library only accepts a higher version from the same owner).
* **Docs tone** (all READMEs and messages): plain words, short sentences, second person, no marketing; real
  measurements with machine and date ("On the Studio (M3 Ultra, 96 GB) … about 3 minutes"); README sections
  *What it makes / How it works / Options (read from the words) / Needs / Install / Try it without Chimera /
  Known limits*. Errors say what to do next ("Attach a picture of the object …"). `when_not_to_use` names near
  misses and redirects in brackets.
* **Code:** stdlib `run.py` with a module docstring that restates the contract and env vars; functions
  `progress()`, `probe()`, `run(req, out_dir)` returning `(result, code)`, `main()` handling `--probe`, bad JSON
  (exit 2) and uncaught exceptions (exit 1); `SAYS` filter for model options; `.work/` inside `out`; log in the
  cache; SIGTERM handling; no network unless declared; no downloads at run time (`HF_HUB_OFFLINE=1`).
* **Install script** (room-3d `install.sh`): copy the files into `<data>/plugins/<id>/` (Mac/Linux path logic or
  `$CHIMERA_PLUGINS`), run `--probe`, POST `/api/tools/rescan`.
* **Testing ladder:** (1) `python3 -E -s run.py --probe`; (2) `echo '<json>' | python3 -E -s run.py /tmp/out`;
  (3) `chimera --plugin-test <folder> --plugin-out <dir> < input.json` — same sandbox as a worker
  (`heads/README.md:110-120`); add `--data-dir <scratch>` to keep the real data folder clean; (4) Settings →
  Heads → Try (reads options with the local model); (5) two computers, or the end-to-end harness in
  `REPO/tests/plugin-network/` (`run_it.py`: 27 checks with fake Ollama, demo Heads copied into B's
  `<data-dir>/plugins`; `heads_text_test.py`: words-only routing, 16 checks; `real_plugin_test.py`: a real Head
  through two local Chimeras with `CHIMERA_PLUGINS`, ports 7571/7572/7580/11555). Go unit tests cover the
  manifest, sandbox profile, file collection and ranking (`app/plugins_test.go`, `heads_builtin_test.go`).
* **Known security note** (guide): on macOS, `"network": "localhost"` didn't stop a Head reaching the
  internet in 0.10.0-era builds and opens Unix sockets (MIXXER_IN_CHIMERA.md:56-66); `local-ports` (1.1.0)
  closes that. Another reason to declare no network.

---

## 9. Recommendations for Chimera3D and splat-gen

1. **Architecture:** each Head = a thin stdlib `run.py` that runs `python -m chimera3d do "<lines>" --scene
   <work>/scene.c3d --json` in Chimera3D's own venv (as in the templates). One engine, three front-ends:
   the `c3d` CLI (agents), the Heads (pool), the Blender extension.
2. **Inside the sandbox, set `CHIMERA3D_DATA=<CHIMERA_CACHE>/data`.** `config.data_dir()` would otherwise try
   the SSD from `chimera3d.json` and fail to write. Pass `CHIMERA3D_MODELS` (read-only weights on the SSD) and
   list it in the probe's `sandbox.read`.
3. **Big caches on the SSD:** symlink `<data>/plugin-cache/chimera3d` and `…/splat-gen` to folders under
   `/Volumes/Extreme SSD/Chimera3D_SSD/cache/` (verified to work). Keep file counts low there (1 MB clusters,
   `._*` sidecars); never put a venv on exFAT (the 188 MB / 5,043-file venv would cost ~5 GB). If the SSD is
   unplugged the dangling link makes `MkdirAll` fail and the run fails *retryable* (goes to another computer):
   acceptable, or check it in the probe (it can derive the cache path as
   `dirname(dirname(head folder))/plugin-cache/<id>` when installed in the default folder).
4. **Network: none.** Works on 0.10.0 and 1.1.0; no localhost hole.
5. **`gpu`:** chimera3d `false` (CPU numpy); splat-gen `true` (depth model). Mac ignores it.
6. **Formats:** in chat, return GLB (no Draco/meshopt) so the viewer shows it; points as glTF `POINTS`
   (`mode: 0`, `COLOR_0` as normalized `UNSIGNED_BYTE` VEC4 — 4-byte aligned), meshes as triangles with
   `COLOR_0` (glTF colours are linear). Splats as 3DGS PLY (`model/ply`, downloads). **For Mixxer, the depth
   mesh** (faces + vertex colours). Keep each file ≤ 30 MB (≈ 300k points GLB ≈ 4.8 MB; 300k 3DGS splats ×
   68 B ≈ 20 MB).
7. **Words vs options:** keep the chat schema small and structured (`op` enum + numbers) and map it to `c3d`
   lines in the Head; accept exact `c3d` lines from programs via `options.commands` (not in the schema, so the
   chat model never fills it) or words prefixed `c3d `. Filter model options with `SAYS`.
8. **Pipeline in chat today:** attach the photo to splat-gen (or use "picture above" right after an image Head's
   picture: say "turn it into a point cloud" — splat-gen qualifies for the `3d` use). Let splat-gen do the
   refine steps itself (option A in §5.4) and return the smallest file. Propose "model above" (option B) to the
   Chimera repo later.
9. **Routing hygiene:** consider `optional_input: false` for chimera3d at first (it then never takes
   words-only chat requests; 3D text from words returns when routing is tuned), or rely on the gate. Keep
   "3D model" out of chimera3d's name/tags/summary (done in the template: 0.67 for "a 3d model of a dragon").
   Re-run Appendix B after any wording change.
10. **Mixxer hand-off:** Mixxer's Head can't take a mesh yet. Ask the Mixxer side for a toolkit command that sets
    "Your Object" (e.g. `mixxer video <song> <look> --object model.glb`) and a Head input path for it; until
    then the person drops the GLB on Mixxer's viewport.

---

## 10. Templates (tested)

Both were run through `chimera --plugin-test` (Chimera 0.10.0, macOS sandbox) with a stub of the `c3d` JSON
contract (Appendix A): probe, words-only, model input, `options.commands`, `format smallest`, bad input,
failing command, no-edit words, and picture-vs-model checks all behaved as intended. The `c3d` command syntax
(`open`, `export`, `fit`, `rotate`, `splat` …) is a placeholder: match it to `chimera3d/registry.py` and the
splatgen plugin by editing only the constants at the top (`OPEN`, `EXPORT`, `EXPORT_SMALLEST`, `OP_LINES`,
`SPLAT`). The Chimera side is fixed.

### 10.1 `heads/chimera3d/plugin.json`

```json
{
  "chimera_plugin": 1,
  "id": "chimera3d",
  "name": "Chimera3D quick 3D edits",
  "version": "0.1.0",
  "summary": "Quick, exact edits to a GLB, OBJ, PLY or STL file on this computer: decimate it, resize, turn or recolour it, stand it on the floor, or make 3D text or a simple shape, and give it back as the smallest GLB, OBJ or PLY.",
  "when_to_use": "Someone gives a 3D model (GLB, OBJ, PLY or STL) and asks to decimate it, cut its triangles or polygons, make the file lighter, resize or scale it, rotate or turn it, recolour it, centre it or stand it on the floor, or convert it to GLB, OBJ or PLY; or asks for 3D text of a word or a name, or a simple 3D shape.",
  "when_not_to_use": "Pictures or photos, 3D models of things from a description or a picture (a 3D model Head does those), rigging, music, anything that wants words back.",
  "tags": ["3d text", "decimate", "low poly", "triangles", "polygons", "resize", "scale", "rotate", "recolor", "recolour", "convert", "glb", "obj", "ply", "stl", "primitive"],
  "task_kinds": ["mesh-editing"],

  "accepts": ["model/gltf-binary", "model/obj", "model/ply", "model/stl"],
  "optional_input": true,
  "produces": ["model/gltf-binary", "model/obj", "model/ply", "model/stl", "text/plain", "image/png"],

  "entry": "run.py",
  "interpreter": "python3",
  "gpu": false,
  "env": ["CHIMERA3D_HOME", "CHIMERA3D_PYTHON", "CHIMERA3D_MODELS"],
  "timeout_s": 900,

  "options": {
    "type": "object",
    "properties": {
      "op": {"type": "string", "enum": ["decimate", "resize", "rotate", "recolor", "center", "text", "shape", "convert"], "description": "the one edit asked for"},
      "percent": {"type": "number", "minimum": 1, "maximum": 100, "description": "decimate: percent of the triangles to keep (50 for half)"},
      "triangles": {"type": "integer", "minimum": 100, "maximum": 5000000, "description": "decimate: how many triangles to keep, only when a number is given"},
      "size_m": {"type": "number", "minimum": 0.001, "maximum": 10000, "description": "resize: the longest side in metres"},
      "degrees": {"type": "number", "minimum": -360, "maximum": 360, "description": "rotate: how far"},
      "axis": {"type": "string", "enum": ["x", "y", "z"], "description": "rotate: around which axis (z is up)"},
      "color": {"type": "string", "description": "recolor: a colour name or #rrggbb"},
      "text": {"type": "string", "description": "text: the words to make in 3D, exactly as written"},
      "shape": {"type": "string", "enum": ["cube", "sphere", "cylinder", "cone", "torus", "plane"], "description": "shape: which one"},
      "format": {"type": "string", "enum": ["glb", "obj", "ply", "stl", "smallest"], "description": "file type to give back (default glb)"}
    }
  }
}
```

(`.mtl` comes back as `text/plain`, hence that entry; drop `image/png` if you never return a preview.
`optional_input: true` lets it make 3D text and shapes from words — see §9.9.)

### 10.2 `heads/chimera3d/run.py`

```python
#!/usr/bin/env python3
"""chimera3d: a Chimera Head. A 3D model (or nothing) and an edit in, a 3D model out.

It wraps the Chimera3D command line (`python -m chimera3d do "<lines>" --scene S --json`, see
Chimera3D/docs/ARCHITECTURE.md), which runs in Chimera3D's own Python (its .venv).

Chimera's contract (chimera/heads/README.md, chimera/app/plugins.go):
  --probe   print {"have", "caps", "missing", "sandbox": {"read": [absolute folders]}}, exit 0
  run       stdin:  {"request": words, "image": {"name", "data_base64"} (absent: words only),
                     "options": {...} (absent when run by `chimera --plugin-test` without them),
                     "return": "files"}      ("image" is Chimera's name for the attached file, any type)
            argv[1] or CHIMERA_OUT: the folder to write results into
            stderr: {"event": "progress", "fraction": 0..1, "message": "..."} lines
            stdout: last line {"ok": true, "summary", "files": [{"path"}]} or {"ok": false, "error", "retryable"}
            exit:   0 done, 1 failed, 2 bad input, 3 can't run on this computer
Chimera runs this file with its own Python 3 (-E -s: no site-packages; on a Mac without Homebrew
that is /usr/bin/python3 3.9), so it uses the standard library only and stays 3.9-compatible.

options.commands (a list of Chimera3D command lines) is for programs and agents that call the Head
directly (a run_plugin step, `chimera --plugin-test`): Chimera's chat never fills it. In a chat, a
small model on this computer fills the schema's other options from the words.
"""
import base64, json, os, re, shlex, shutil, signal, subprocess, sys, threading, time

MAX_FILE = 30 << 20          # Chimera carries 32 MB a file...
MAX_ALL = 60 << 20           # ...and 64 MB a step
MODEL_EXTS = (".glb", ".obj", ".ply", ".stl")
OUT_EXTS = (".glb", ".obj", ".mtl", ".ply", ".stl", ".png")
FORMATS = ("glb", "obj", "ply", "stl", "smallest")
TYPICAL_S = 20.0             # how long a job usually takes: drives the progress bar

# How each structured option becomes a Chimera3D command line. Adjust to chimera3d/registry.py.
OPEN = 'open "{path}"'
EXPORT = 'export "{path}"'                  # the format comes from the extension
EXPORT_SMALLEST = 'export "{base}" smallest'
OP_LINES = {
    "decimate": "decimate {ratio}",
    "resize": "fit {size_m}",
    "rotate": "rotate {axis}={degrees}",
    "recolor": 'color "{color}"',
    "center": "center; ground",
    "text": 'text "{text}"',
    "shape": "add {shape}",
}
# The words that ask for each option: a small model sometimes fills ones nobody asked for.
SAYS = {"triangles": r"\d", "percent": r"\d|half|quarter|third|percent|%", "size_m": r"\d",
        "degrees": r"\d", "color": r"#|colou?r|red|green|blue|yellow|orange|purple|pink|white|black|gr[ae]y|gold|silver",
        "text": r"\"|'|text|title|logo|word|name|letters", "format": r"glb|obj|ply|stl|smallest|lighter|small"}


_said = threading.Lock()   # the Beat thread writes progress too


def progress(fraction, message):
    with _said:
        sys.stderr.write(json.dumps({"event": "progress", "fraction": round(max(0.0, min(1.0, fraction)), 4),
                                     "message": message[:200]}) + "\n")
        sys.stderr.flush()


def finish(result, code):
    print(json.dumps(result))
    return code


def c3d_home():
    for d in (os.environ.get("CHIMERA3D_HOME"), "~/Desktop/Chimera3D", "~/Chimera3D", "~/chimera-tools/chimera3d"):
        if d:
            d = os.path.abspath(os.path.expanduser(d))
            if os.path.isfile(os.path.join(d, "chimera3d", "__main__.py")):
                return d
    return ""


def c3d_python(home):
    for p in (os.environ.get("CHIMERA3D_PYTHON"),
              home and os.path.join(home, ".venv", "bin", "python"),
              home and os.path.join(home, ".venv", "Scripts", "python.exe")):
        if p and os.path.isfile(p):
            return p
    return ""


def link_dirs(path):
    """The folders a chain of symlinks passes through, and the real Python install it ends in:
    a venv's python links to its base Python, which the sandbox must also let it read."""
    dirs, p = [], os.path.abspath(path)
    for _ in range(16):
        dirs.append(os.path.dirname(p))
        if not os.path.islink(p):
            break
        t = os.readlink(p)
        p = os.path.normpath(t if os.path.isabs(t) else os.path.join(os.path.dirname(p), t))
    real = os.path.realpath(path)
    dirs.append(os.path.dirname(os.path.dirname(real)))
    return dirs


def probe():
    missing, reads = [], []
    home = c3d_home()
    py = c3d_python(home)
    if not home:
        missing.append("Chimera3D isn't in ~/Desktop/Chimera3D, ~/Chimera3D or ~/chimera-tools/chimera3d (or set CHIMERA3D_HOME)")
    if not py:
        missing.append("Chimera3D has no Python of its own (.venv): make it with python3 -m venv .venv and install its requirements, or set CHIMERA3D_PYTHON")
    else:
        try:
            ok = subprocess.run([py, "-c", "import numpy, PIL"], capture_output=True, timeout=60).returncode == 0
        except Exception:
            ok = False
        if not ok:
            missing.append("%s lacks numpy or Pillow" % py)
    if home:
        reads += [home, os.path.realpath(home)]
    if py:
        reads += [os.path.dirname(os.path.dirname(os.path.abspath(py)))] + link_dirs(py)
    models = os.environ.get("CHIMERA3D_MODELS") or ""
    if models and os.path.isdir(models):
        reads.append(models)
    keep = []
    for r in reads:
        if r and os.path.isabs(r) and os.path.exists(r) and r not in keep:
            keep.append(r)
    caps = [] if missing else ["mesh-editing", "3d-text", "3d-convert"]
    return {"have": not missing, "caps": caps, "missing": missing, "sandbox": {"read": keep}}


def safe_stem(name, fallback):
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(os.path.basename(name or ""))[0]).strip("_")
    return s[:60] or fallback


def model_ext(name, data):
    """The model's extension, from its name or else its first bytes. "" when it isn't one."""
    ext = os.path.splitext(name or "")[1].lower()
    if ext in MODEL_EXTS:
        return ext
    head = data[:512]
    if head[:4] == b"glTF":
        return ".glb"
    if head[:4] == b"ply\n" or head[:5] == b"ply\r\n":
        return ".ply"
    if head.lstrip()[:6] == b"solid ":
        return ".stl"
    if len(data) > 84 and len(data) == 84 + 50 * int.from_bytes(data[80:84], "little"):
        return ".stl"
    if re.search(rb"(?m)^v\s+-?\d", head):
        return ".obj"
    return ""


def asked(opts, words):
    """The options the words ask for (all of them when there are no words: a caller's own)."""
    if not words.strip():
        return dict(opts)
    return {k: v for k, v in opts.items() if k not in SAYS or re.search(SAYS[k], words, re.I)}


def lines_from_options(opts):
    op = str(opts.get("op") or "")
    if op not in OP_LINES:
        return []
    v = {"axis": str(opts.get("axis") or "z"), "degrees": opts.get("degrees", 90), "color": opts.get("color", ""),
         "text": str(opts.get("text") or "").replace('"', "'"), "shape": opts.get("shape", "cube"),
         "size_m": opts.get("size_m", 1.0), "ratio": 0.5}
    if opts.get("percent"):
        v["ratio"] = round(float(opts["percent"]) / 100.0, 4)
    if opts.get("triangles"):
        v["ratio"] = "tris=%d" % int(opts["triangles"])
    if op == "recolor" and not v["color"] or op == "text" and not v["text"]:
        return []
    return [l.strip() for l in OP_LINES[op].format(**v).split(";")]


COLOURS = ("red", "green", "blue", "yellow", "orange", "purple", "pink", "white", "black", "grey", "gray", "gold",
           "silver", "cyan", "magenta", "teal", "brown")


def lines_from_words(words):
    """A few common asks read straight from the words, for when no model filled the options."""
    t = words.lower()
    opts = {}
    m = re.search(r"\b(\d[\d,.]*)\s*(k)?\s*(tris|triangles|polys|polygons|faces)\b", t)
    if m:
        opts = {"op": "decimate", "triangles": float(m.group(1).replace(",", "")) * (1000 if m.group(2) else 1)}
    elif re.search(r"\b(decimate|reduce|low[- ]?poly|fewer (tris|triangles|polygons)|lighter)\b", t):
        m = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%", t)
        opts = {"op": "decimate", "percent": float(m.group(1)) if m else (25 if "quarter" in t else 50)}
    elif re.search(r"\b(resize|scale|make it)\b.*?(\d+(?:\.\d+)?)\s*(m|cm|metres?|meters?)\b", t):
        m = re.search(r"(\d+(?:\.\d+)?)\s*(cm|m|metres?|meters?)\b", t)
        opts = {"op": "resize", "size_m": float(m.group(1)) / (100.0 if m.group(2) == "cm" else 1.0)}
    elif re.search(r"\b(rotate|turn|spin)\b", t):
        m = re.search(r"(-?\d+(?:\.\d+)?)\s*(°|deg|degrees)?", t)
        axis = re.search(r"\b([xyz])[- ]?axis\b|\baround\s+([xyz])\b", t)
        opts = {"op": "rotate", "degrees": float(m.group(1)) if m else 90,
                "axis": (axis.group(1) or axis.group(2)) if axis else "z"}
    elif re.search(r"#[0-9a-f]{6}\b", t) or re.search(r"\b(recolou?r|colou?r|paint|make it)\b", t) and \
            re.search(r"\b(%s)\b" % "|".join(COLOURS), t):
        m = re.search(r"#[0-9a-f]{6}\b", t) or re.search(r"\b(%s)\b" % "|".join(COLOURS), t)
        opts = {"op": "recolor", "color": m.group(0)}
    elif re.search(r"[\"“']([^\"”']{1,60})[\"”']", words) and re.search(r"\b(text|title|logo|word|name|letters)\b", t):
        opts = {"op": "text", "text": re.search(r"[\"“']([^\"”']{1,60})[\"”']", words).group(1)}
    else:
        m = re.search(r"\b(cube|sphere|cylinder|cone|torus|plane)\b", t)
        if m:
            opts = {"op": "shape", "shape": m.group(1)}
        elif re.search(r"\b(centre|center|floor|ground)\b", t):
            opts = {"op": "center"}
    return lines_from_options(opts)


FILLER = {"it", "its", "to", "the", "a", "an", "please", "make", "into", "of", "my", "this", "that", "so", "and",
          "by", "with", "me", "for", "can", "you", "down", "up", "is", "be", "more", "less", "some"}


def command_lines(text):
    """Words that are already Chimera3D command lines, an agent's: "c3d decimate 0.3; rotate z=90", or lines
    whose first word is a command and that hold no everyday words ("decimate it to 5k triangles" is words)."""
    t = text.strip()
    explicit = t.lower().startswith("c3d ")
    if explicit:
        t = t[4:]
    known = {"open", "decimate", "fit", "scale", "rotate", "move", "color", "center", "ground", "text", "add",
             "export", "material", "light", "camera", "render", "splat", "downsample"}
    out = []
    for line in [l.strip() for l in re.split(r"[;\n]+", t) if l.strip()]:
        try:
            toks = shlex.split(line)
        except ValueError:
            return []
        if not toks or toks[0].lower() not in known:
            return []
        if not explicit and (any(w.lower() in FILLER for w in toks[1:]) or "?" in line):
            return []
        out.append(line)
    return out


class Beat:
    """A progress line every few seconds while Chimera3D works (it prints its answer only at the end)."""

    def __init__(self, what, typical):
        self.what, self.typical, self.t0 = what, typical, time.time()
        self.done = threading.Event()
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while not self.done.wait(4):
            el = time.time() - self.t0
            progress(0.1 + 0.8 * min(1.0, el / self.typical), "%s… %ds" % (self.what, el))

    def stop(self):
        self.done.set()


def run(req, out_dir):
    words = (req.get("request") or "").strip()
    given = req.get("options") or {}
    home = c3d_home()
    py = c3d_python(home)
    if not home or not py:
        return {"ok": False, "error": "Chimera3D can't run on this computer: " + "; ".join(probe()["missing"]),
                "retryable": True}, 3
    work = os.path.join(out_dir, ".work")
    cache = os.environ.get("CHIMERA_CACHE") or os.path.join(work, "cache")
    for d in (work, cache):
        os.makedirs(d, exist_ok=True)

    lines, base = [], "chimera3d"
    att = req.get("image") or {}
    has_input = bool(att.get("data_base64"))
    if has_input:
        try:
            data = base64.b64decode(att["data_base64"])
        except Exception:
            return {"ok": False, "error": "The 3D file didn't arrive in one piece.", "retryable": False}, 2
        ext = model_ext(att.get("name"), data)
        if not ext:
            return {"ok": False, "error": "Send a GLB, OBJ, PLY or STL file (a picture goes to a picture or 3D model Head).",
                    "retryable": False}, 2
        base = safe_stem(att.get("name"), "model")
        src = os.path.join(work, "input" + ext)
        with open(src, "wb") as f:
            f.write(data)
        lines.append(OPEN.format(path=src))

    edits = []
    if isinstance(given.get("commands"), list) and given["commands"]:      # a program's or an agent's own lines
        edits = [str(c) for c in given["commands"] if str(c).strip()]
    elif words and command_lines(words):
        edits = command_lines(words)
    else:
        edits = lines_from_options(asked(given, words)) or lines_from_words(words)
    converting = not words or re.search(r"\b(convert|export|glb|obj|ply|stl|smallest|lighter|smaller)\b", words, re.I)
    if not edits and not (has_input and converting):
        return {"ok": False, "retryable": False, "error":
                "I didn't see an edit I make in those words. I decimate, resize, rotate, recolour, centre or convert a "
                "3D model you give me (GLB, OBJ, PLY or STL), and make 3D text or a simple shape from words."}, 2
    lines += edits
    if not has_input and edits:   # name what was made: text_WRAITH.glb, torus.glb
        m = re.match(r'text\s+"?([^"]+)"?', edits[0]) or re.match(r"add\s+(\w+)", edits[0])
        base = safe_stem(("text_" if edits[0].startswith("text") else "") + (m.group(1) if m else "model"), "model")

    said_fmt = re.search(r"\b(glb|obj|ply|stl|smallest)\b", words.lower())
    fmt = str(given.get("format") or (said_fmt.group(1) if said_fmt else "glb")).lower()
    fmt = fmt if fmt in FORMATS else "glb"
    if not any(l.lower().startswith("export") for l in lines):
        lines.append(EXPORT_SMALLEST.format(base=os.path.join(work, base)) if fmt == "smallest"
                     else EXPORT.format(path=os.path.join(work, "%s.%s" % (base, fmt))))

    env = dict(os.environ, PYTHONPATH=home, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               CHIMERA3D_DATA=os.path.join(cache, "data"))   # never the SSD from inside the sandbox
    cmd = [py, "-m", "chimera3d", "do", "; ".join(lines), "--scene", os.path.join(work, "scene.c3d"), "--json"]
    progress(0.05, "Chimera3D: " + ("; ".join(edits) or "converting to " + fmt)[:150])
    beat = Beat("Chimera3D is working", TYPICAL_S)
    t0 = time.time()
    try:
        done = subprocess.run(cmd, cwd=work, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    finally:
        beat.stop()
    try:
        with open(os.path.join(cache, "last-job.log"), "w") as f:
            f.write("$ %s\n%s\n%s" % (" ".join(cmd), done.stdout, done.stderr))
    except OSError:
        pass
    ans = None
    for ln in reversed(done.stdout.splitlines()):
        if ln.strip().startswith("{"):
            try:
                ans = json.loads(ln)
                break
            except ValueError:
                continue
    if not isinstance(ans, dict):
        tail = " ".join((done.stderr or done.stdout).strip().splitlines()[-3:])[:400]
        return {"ok": False, "error": "Chimera3D stopped (exit %d): %s" % (done.returncode, tail), "retryable": False}, 1
    steps = ans.get("results") or []
    if not ans.get("ok"):
        bad = next((s for s in steps if not s.get("ok")), {})
        return {"ok": False, "error": "Chimera3D couldn't do `%s`: %s" % (bad.get("command", "?"), bad.get("message", "it failed")),
                "retryable": False}, 2

    files, total = [], 0
    for s in steps:
        for p in s.get("files") or []:
            p = str(p) if os.path.isabs(str(p)) else os.path.join(work, str(p))
            if not os.path.isfile(p) or not p.lower().endswith(OUT_EXTS):
                continue
            size = os.path.getsize(p)
            if size > MAX_FILE:
                return {"ok": False, "error": "%s came out %.1f MB, more than Chimera carries (32 MB a file): ask for fewer "
                        "triangles, or format smallest." % (os.path.basename(p), size / 1e6), "retryable": False}, 2
            name = os.path.basename(p)
            if name in [f["path"] for f in files]:
                continue
            total += size
            if total > MAX_ALL:
                return {"ok": False, "error": "The files are more than Chimera carries in one reply (64 MB).",
                        "retryable": False}, 2
            shutil.copyfile(p, os.path.join(out_dir, name))
            files.append({"path": name})
    if not files:
        return {"ok": False, "error": "Chimera3D finished but exported no file.", "retryable": False}, 1
    said = "; ".join(str(s.get("message", "")).strip() for s in steps if s.get("ok") and s.get("message"))
    sizes = ", ".join("%s (%.1f MB)" % (f["path"], os.path.getsize(os.path.join(out_dir, f["path"])) / 1e6) for f in files)
    shutil.rmtree(work, ignore_errors=True)
    progress(1.0, "Done")
    return {"ok": True, "summary": ("Chimera3D: %s. Made %s in %ds." % (said[:300], sizes, time.time() - t0)).replace("..", "."),
            "files": files}, 0


def main():
    if sys.argv[1:2] == ["--probe"]:
        print(json.dumps(probe()))
        return 0
    signal.signal(signal.SIGTERM, lambda *_: os._exit(1))   # Chimera's Stop: the whole process group gets it
    out_dir = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CHIMERA_OUT", "."))
    os.makedirs(out_dir, exist_ok=True)
    try:
        req = json.load(sys.stdin)
    except Exception as e:
        return finish({"ok": False, "error": "bad input: %s" % e, "retryable": False}, 2)
    try:
        result, code = run(req, out_dir)
    except Exception as e:
        result, code = {"ok": False, "error": "%s: %s" % (type(e).__name__, e), "retryable": False}, 1
    return finish(result, code)


if __name__ == "__main__":
    sys.exit(main())
```

### 10.3 `heads/splat-gen/plugin.json`

```json
{
  "chimera_plugin": 1,
  "id": "splat-gen",
  "name": "Point cloud and splats from a photo",
  "version": "0.1.0",
  "summary": "Turns one photo or picture into a coloured point cloud, Gaussian splats or a coloured depth mesh (GLB or PLY) by estimating its depth on this computer, for music visuals in Mixxer or Blender.",
  "when_to_use": "Someone attaches a photo, render or picture and asks to turn it into a point cloud, points, dots, particles, Gaussian splats, a splat, a depth map or a 2.5D depth mesh, or into 3D dots for a music visualizer, VJ loop or Mixxer.",
  "when_not_to_use": "Solid 3D models of a single object or a character (a 3D model Head does those), new pictures or changes to a picture, rigging, anything without a picture, anything that wants words back.",
  "tags": ["point cloud", "points", "dots", "particles", "splat", "splats", "gaussian splat", "gaussian splatting", "3dgs", "depth", "depth map", "2.5d", "ply", "visualizer"],
  "task_kinds": ["point-cloud", "gaussian-splat", "depth-estimation"],

  "accepts": ["image/png", "image/jpeg", "image/webp"],
  "optional_input": false,
  "produces": ["model/gltf-binary", "model/ply", "image/png"],

  "entry": "run.py",
  "interpreter": "python3",
  "gpu": true,
  "env": ["CHIMERA3D_HOME", "CHIMERA3D_PYTHON", "CHIMERA3D_MODELS"],
  "timeout_s": 1800,

  "options": {
    "type": "object",
    "properties": {
      "output": {"type": "string", "enum": ["points", "splats", "mesh", "all"], "description": "points: a coloured point cloud (default); splats: Gaussian splats; mesh: a coloured depth mesh, what Mixxer's Your Object takes; all three"},
      "points": {"type": "integer", "minimum": 10000, "maximum": 1000000, "description": "the most points or splats to keep, only when a number is given (default 300000)"},
      "depth": {"type": "number", "minimum": 0.1, "maximum": 5, "description": "how deep the scene is against its width (default 1)"},
      "format": {"type": "string", "enum": ["glb", "ply", "smallest"], "description": "file type for points and mesh (default glb; splats are always PLY)"},
      "remove_background": {"type": "boolean", "description": "keep only the main subject, without its background (default no)"}
    }
  }
}
```

(`task_kinds` deliberately avoid `mesh-generation`/`image-to-3d`/`3d`, so Chimera's game-asset maker never
sends props here. `remove_background` deliberately turns on Chimera's plain-backdrop pre-cut, §5.3.)

### 10.4 `heads/splat-gen/run.py`

```python
#!/usr/bin/env python3
"""splat-gen: a Chimera Head. One picture in; a coloured point cloud, Gaussian splats or a coloured depth
mesh out (GLB / PLY). It wraps Chimera3D's splat command (plugins/splatgen) through the Chimera3D command
line, `python -m chimera3d do "<lines>" --scene S --json`, in Chimera3D's own Python (its .venv).

Chimera's contract: see the chimera3d Head's run.py (the same: stdin JSON, argv[1] output folder, progress
JSON lines on stderr, one JSON result line on stdout, exit 0/1/2/3, --probe). Standard library only,
Python 3.9 and newer: Chimera runs this file with its own Python 3 and -E -s.
"""
import base64, json, os, re, shutil, signal, subprocess, sys, threading, time

MAX_FILE = 30 << 20          # Chimera carries 32 MB a file...
MAX_ALL = 60 << 20           # ...and 64 MB a step
PICTURE_EXTS = {b"\x89PNG": ".png", b"\xff\xd8\xff": ".jpg", b"RIFF": ".webp"}
TYPICAL_S = 60.0

# The Chimera3D lines this Head runs. Adjust to the splat command's real syntax (plugins/splatgen).
SPLAT = 'splat "{path}" mode={mode} points={points} depth={depth}{cutout}'
EXPORT = 'export "{path}"'
EXPORT_SMALLEST = 'export "{base}" smallest'
OUTPUTS = {"points": ["points"], "splats": ["splats"], "mesh": ["mesh"], "all": ["points", "splats", "mesh"]}
SAYS = {"points": r"\d", "depth": r"deep|depth|flat|shallow", "format": r"glb|ply|small",
        "output": r"point|dot|particle|splat|gauss|mesh|surface|mixxer|object|all|both|every",
        "remove_background": r"background|subject|cut ?out|isolat|alone"}


_said = threading.Lock()   # the Beat thread writes progress too


def progress(fraction, message):
    with _said:
        sys.stderr.write(json.dumps({"event": "progress", "fraction": round(max(0.0, min(1.0, fraction)), 4),
                                     "message": message[:200]}) + "\n")
        sys.stderr.flush()


def c3d_home():
    for d in (os.environ.get("CHIMERA3D_HOME"), "~/Desktop/Chimera3D", "~/Chimera3D", "~/chimera-tools/chimera3d"):
        if d:
            d = os.path.abspath(os.path.expanduser(d))
            if os.path.isfile(os.path.join(d, "chimera3d", "__main__.py")):
                return d
    return ""


def c3d_python(home):
    for p in (os.environ.get("CHIMERA3D_PYTHON"),
              home and os.path.join(home, ".venv", "bin", "python"),
              home and os.path.join(home, ".venv", "Scripts", "python.exe")):
        if p and os.path.isfile(p):
            return p
    return ""


def link_dirs(path):
    dirs, p = [], os.path.abspath(path)
    for _ in range(16):
        dirs.append(os.path.dirname(p))
        if not os.path.islink(p):
            break
        t = os.readlink(p)
        p = os.path.normpath(t if os.path.isabs(t) else os.path.join(os.path.dirname(p), t))
    dirs.append(os.path.dirname(os.path.dirname(os.path.realpath(path))))
    return dirs


def models_dir(home):
    for d in (os.environ.get("CHIMERA3D_MODELS"), "/Volumes/Extreme SSD/Chimera3D_SSD/models",
              home and os.path.join(home, "models")):
        if d and os.path.isdir(d):
            return d
    return ""


def probe():
    missing, reads = [], []
    home = c3d_home()
    py = c3d_python(home)
    if not home:
        missing.append("Chimera3D isn't in ~/Desktop/Chimera3D, ~/Chimera3D or ~/chimera-tools/chimera3d (or set CHIMERA3D_HOME)")
    if not py:
        missing.append("Chimera3D has no Python of its own (.venv), or set CHIMERA3D_PYTHON")
    else:
        try:
            ok = subprocess.run([py, "-c", "import numpy, PIL"], capture_output=True, timeout=60).returncode == 0
        except Exception:
            ok = False
        if not ok:
            missing.append("%s lacks numpy or Pillow" % py)
    if home:
        reads += [home, os.path.realpath(home)]
    if py:
        reads += [os.path.dirname(os.path.dirname(os.path.abspath(py)))] + link_dirs(py)
    models = models_dir(home)
    caps = ["point-cloud", "gaussian-splat", "depth-mesh"]
    if models:
        reads.append(models)
        if any(n.lower().endswith(".onnx") for n in os.listdir(models)):
            caps.append("depth-model")
    keep = []
    for r in reads:
        if r and os.path.isabs(r) and os.path.exists(r) and r not in keep:
            keep.append(r)
    return {"have": not missing, "caps": caps if not missing else [], "missing": missing, "sandbox": {"read": keep}}


def asked(opts, words):
    if not words.strip():
        return dict(opts)
    return {k: v for k, v in opts.items() if k not in SAYS or re.search(SAYS[k], words, re.I)}


def from_words(words):
    """The output and point count read straight from the words, when no model filled the options."""
    t = words.lower()
    out = {}
    if re.search(r"\b(all three|everything|all of them|both)\b", t):
        out["output"] = "all"
    elif re.search(r"\b(splats?|gaussian)", t):
        out["output"] = "splats"
    elif re.search(r"\b(mesh|surface|mixxer|your object)\b", t):
        out["output"] = "mesh"
    m = re.search(r"(\d[\d,.]*)\s*(k|m|thousand|million)?\s*(points|dots|splats|particles)\b", t)
    if m:
        mult = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6}.get(m.group(2) or "", 1)
        out["points"] = int(float(m.group(1).replace(",", "")) * mult)
    if re.search(r"\b(no|without( the)?|remove( the)?|drop( the)?) background\b|\bcut ?out\b", t):
        out["remove_background"] = True
    said = re.search(r"\b(glb|ply|smallest)\b", t)
    if said:
        out["format"] = said.group(1)
    return out


class Beat:
    def __init__(self, what, typical):
        self.what, self.typical, self.t0 = what, typical, time.time()
        self.done = threading.Event()
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while not self.done.wait(4):
            el = time.time() - self.t0
            progress(0.1 + 0.8 * min(1.0, el / self.typical), "%s… %ds" % (self.what, el))

    def stop(self):
        self.done.set()


def run(req, out_dir):
    words = (req.get("request") or "").strip()
    att = req.get("image") or {}
    if not att.get("data_base64"):
        return {"ok": False, "error": "Attach the photo or picture to turn into points or splats.", "retryable": False}, 2
    home = c3d_home()
    py = c3d_python(home)
    if not home or not py:
        return {"ok": False, "error": "splat-gen can't run on this computer: " + "; ".join(probe()["missing"]),
                "retryable": True}, 3
    try:
        data = base64.b64decode(att["data_base64"])
    except Exception:
        return {"ok": False, "error": "The picture didn't arrive in one piece.", "retryable": False}, 2
    ext = next((e for sig, e in PICTURE_EXTS.items() if data.startswith(sig)), "")
    if not ext or (ext == ".webp" and data[8:12] != b"WEBP"):
        return {"ok": False, "error": "Send a PNG, JPEG or WebP picture.", "retryable": False}, 2

    work = os.path.join(out_dir, ".work")
    cache = os.environ.get("CHIMERA_CACHE") or os.path.join(work, "cache")
    for d in (work, cache):
        os.makedirs(d, exist_ok=True)
    src = os.path.join(work, "input" + ext)
    with open(src, "wb") as f:
        f.write(data)
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(os.path.basename(att.get("name") or ""))[0]).strip("_")[:60] or "picture"

    opts = dict(from_words(words))
    opts.update(asked(req.get("options") or {}, words))      # a model's (or a caller's) options win over the guess
    output = opts.get("output") if opts.get("output") in OUTPUTS else "points"
    points = max(10000, min(1000000, int(opts.get("points") or 300000)))
    depth = max(0.1, min(5.0, float(opts.get("depth") or 1.0)))
    fmt = opts.get("format") if opts.get("format") in ("glb", "ply", "smallest") else "glb"
    lines = [SPLAT.format(path=src, mode=output, points=points, depth=depth,
                          cutout=" cutout=yes" if opts.get("remove_background") else "")]
    for kind in OUTPUTS[output]:
        stem = os.path.join(work, "%s_%s" % (base, kind))
        if kind == "splats":
            lines.append(EXPORT.format(path=stem + ".ply"))          # 3DGS PLY: the splat format viewers read
        elif fmt == "smallest":
            lines.append(EXPORT_SMALLEST.format(base=stem))
        else:
            lines.append(EXPORT.format(path="%s.%s" % (stem, fmt)))

    env = dict(os.environ, PYTHONPATH=home, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               CHIMERA3D_DATA=os.path.join(cache, "data"))
    models = models_dir(home)
    if models:
        env["CHIMERA3D_MODELS"] = models
    cmd = [py, "-m", "chimera3d", "do", "; ".join(lines), "--scene", os.path.join(work, "scene.c3d"), "--json"]
    progress(0.05, "Estimating the picture's depth and making %s" % ("points, splats and a mesh" if output == "all" else output))
    beat = Beat("splat-gen is working", TYPICAL_S)
    t0 = time.time()
    try:
        done = subprocess.run(cmd, cwd=work, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    finally:
        beat.stop()
    try:
        with open(os.path.join(cache, "last-job.log"), "w") as f:
            f.write("$ %s\n%s\n%s" % (" ".join(cmd), done.stdout, done.stderr))
    except OSError:
        pass
    ans = None
    for ln in reversed(done.stdout.splitlines()):
        if ln.strip().startswith("{"):
            try:
                ans = json.loads(ln)
                break
            except ValueError:
                continue
    if not isinstance(ans, dict):
        tail = " ".join((done.stderr or done.stdout).strip().splitlines()[-3:])[:400]
        return {"ok": False, "error": "splat-gen stopped (exit %d): %s" % (done.returncode, tail), "retryable": False}, 1
    steps = ans.get("results") or []
    if not ans.get("ok"):
        bad = next((s for s in steps if not s.get("ok")), {})
        return {"ok": False, "error": "splat-gen couldn't do `%s`: %s" % (bad.get("command", "?")[:80], bad.get("message", "it failed")),
                "retryable": False}, 1

    files, total = [], 0
    for s in steps:
        for p in s.get("files") or []:
            p = str(p) if os.path.isabs(str(p)) else os.path.join(work, str(p))
            if not os.path.isfile(p) or not p.lower().endswith((".glb", ".ply", ".png")):
                continue
            size = os.path.getsize(p)
            total += size
            if size > MAX_FILE or total > MAX_ALL:
                return {"ok": False, "retryable": False, "error": "%s came out %.1f MB, more than Chimera carries (32 MB a file, "
                        "64 MB a reply): ask for fewer points, like \"100k points\"." % (os.path.basename(p), size / 1e6)}, 2
            name = os.path.basename(p)
            if name not in [f["path"] for f in files]:
                shutil.copyfile(p, os.path.join(out_dir, name))
                files.append({"path": name})
    if not files:
        return {"ok": False, "error": "splat-gen finished but made no file.", "retryable": False}, 1
    said = "; ".join(str(s.get("message", "")).strip() for s in steps if s.get("ok") and s.get("message"))
    sizes = ", ".join("%s (%.1f MB)" % (f["path"], os.path.getsize(os.path.join(out_dir, f["path"])) / 1e6) for f in files)
    shutil.rmtree(work, ignore_errors=True)
    progress(1.0, "Done")
    tip = " For Mixxer's Your Object, ask for the mesh." if output in ("points", "splats") else ""
    return {"ok": True, "summary": "splat-gen: %s. Made %s in %ds.%s" % (said[:300], sizes, time.time() - t0, tip),
            "files": files}, 0


def main():
    if sys.argv[1:2] == ["--probe"]:
        print(json.dumps(probe()))
        return 0
    signal.signal(signal.SIGTERM, lambda *_: os._exit(1))
    out_dir = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CHIMERA_OUT", "."))
    os.makedirs(out_dir, exist_ok=True)
    try:
        req = json.load(sys.stdin)
    except Exception as e:
        print(json.dumps({"ok": False, "error": "bad input: %s" % e, "retryable": False}))
        return 2
    try:
        result, code = run(req, out_dir)
    except Exception as e:
        result, code = {"ok": False, "error": "%s: %s" % (type(e).__name__, e), "retryable": False}, 1
    print(json.dumps(result))
    return code


if __name__ == "__main__":
    sys.exit(main())
```

### 10.5 `heads/<id>/install.sh` (Mac/Linux; copy beside each Head)

```bash
#!/usr/bin/env bash
# Installs this Head into Chimera's heads folder and asks Chimera to look again.
# HEAD_CACHE_ON=/Volumes/Extreme\ SSD/Chimera3D_SSD/cache  ./install.sh   keeps the Head's cache on the SSD.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"; id="$(basename "$src")"
if [ "$(uname)" = "Darwin" ]; then data="$HOME/Library/Application Support/Chimera"; else data="${XDG_CONFIG_HOME:-$HOME/.config}/Chimera"; fi
dest="${CHIMERA_PLUGINS:-$data/plugins}/$id"
mkdir -p "$dest"
cp "$src/plugin.json" "$src/run.py" "$dest/"
touch "$dest/plugin.json"                      # a new modification time makes Chimera probe it again
if [ -n "${HEAD_CACHE_ON:-}" ]; then
  mkdir -p "$HEAD_CACHE_ON/$id" "$data/plugin-cache"
  if [ ! -e "$data/plugin-cache/$id" ]; then ln -s "$HEAD_CACHE_ON/$id" "$data/plugin-cache/$id"; fi
fi
/usr/bin/env python3 -E -s "$dest/run.py" --probe
curl -s -X POST -H 'X-Chimera: 1' http://127.0.0.1:7470/api/tools/rescan >/dev/null \
  && echo "Chimera is looking at its Heads again." || echo "Chimera isn't running; it finds the Head when it starts."
```

Windows: copy the folder to `%AppData%\Chimera\plugins\<id>\` and turn on Settings → Heads → Run Heads
without a sandbox; the templates already look for `.venv\Scripts\python.exe` and hide child windows.

### 10.6 How the templates were tested (repeat this after building `c3d`)

```bash
cd /path/with/heads
export CHIMERA3D_HOME=~/Desktop/Chimera3D CHIMERA3D_PYTHON=~/Desktop/Chimera3D/.venv/bin/python
/usr/bin/python3 -E -s heads/chimera3d/run.py --probe
printf '{"request":"make 3d text that says \\"WRAITH\\""}' \
  | /Applications/Chimera.app/Contents/MacOS/chimera --data-dir /tmp/c3d-headtest --plugin-test heads/chimera3d --plugin-out /tmp/c3d-out
python3 -c 'import base64,json,sys;print(json.dumps({"request":"","image":{"name":"rock.glb","data_base64":base64.b64encode(open(sys.argv[1],"rb").read()).decode()},"options":{"commands":["decimate 0.3"],"format":"smallest"}}))' rock.glb \
  | /Applications/Chimera.app/Contents/MacOS/chimera --data-dir /tmp/c3d-headtest --plugin-test heads/chimera3d --plugin-out /tmp/c3d-out
```

Observed (stub CLI): `probe chimera3d 0.1.0: {"have":true,...}`, progress lines, `plugin chimera3d finished in
0.1s (sandboxed: no network, home folder hidden except the plugin's own folders)`, file `text_WRAITH.glb`
typed `model/gltf-binary`; `wraith.ply` typed `model/ply`; bad inputs returned `ok:false, retryable:false`.
Word parsing checked: "decimate it to 5k triangles" → `decimate tris=5000`; "make it red" → `color "red"`;
"rotate it 45 degrees around x" → `rotate x=45.0`; "resize it to 180 cm" → `fit 1.8`; "convert to ply" →
export `.ply`; "what is a polygon?" → helpful refusal (exit 2).

---

## 11. Open questions and things to verify

* `c3d` command names/syntax (`open`, `export … smallest`, `fit`, `rotate axis=deg`, `splat …`) — the templates'
  constants must follow `registry.py` once ops exist; `c3d do` splits on `;`, so text containing `;` breaks.
* Whether `c3d … --json` reports `files` as absolute paths (the templates accept both).
* Chimera 1.1.0 vs 0.10.0 differences beyond `local-ports` (only 0.10.0's runner was exercised here).
* macOS removable-volume permission prompts when a probe touches the SSD on other Macs.
* three.js `GLTFLoader` renders glTF `POINTS` as 1-px dots (`sizeAttenuation: false`) — standard behaviour,
  not checked in Chimera's viewer here.
* A "model above" path and a Mixxer "Your Object" toolkit command need changes in the user's Chimera and Mixxer
  repos (not done; research only).

---

## Appendix A. Stub of the `c3d` JSON contract (for testing a Head before `c3d` is built)

Put it at `<stub>/chimera3d/__main__.py` (+ empty `__init__.py`) and set `CHIMERA3D_HOME=<stub>`.

```python
"""STUB of the Chimera3D CLI contract (`c3d do "a; b" --scene S --json`), only to test Head plumbing."""
import json, os, shlex, struct, sys


def tiny_glb(path, n_points=0):
    pos = [(i * 0.01, (i % 7) * 0.01, 0.0) for i in range(n_points)] if n_points else [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    data = b"".join(struct.pack("<3f", *p) for p in pos)
    gltf = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "mode": 0 if n_points else 4}]}],
            "buffers": [{"byteLength": len(data)}], "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(data)}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
                           "min": [min(p[i] for p in pos) for i in range(3)], "max": [max(p[i] for p in pos) for i in range(3)]}]}
    js = json.dumps(gltf).encode()
    js += b" " * (-len(js) % 4)
    data += b"\0" * (-len(data) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(data)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(data), 0x004E4942) + data)


def main():
    argv = sys.argv[1:]
    scene = argv[argv.index("--scene") + 1] if "--scene" in argv else "scene.c3d"
    lines = [l.strip() for l in argv[1].split(";") if l.strip()] if argv[:1] == ["do"] else []
    if os.environ.get("CHIMERA3D_DATA"):
        os.makedirs(os.environ["CHIMERA3D_DATA"], exist_ok=True)
    current, points, results, ok = None, 0, [], True
    for i, line in enumerate(lines, 1):
        t = shlex.split(line)
        op, files, msg = t[0], [], ""
        if op == "open":
            current, msg = t[1], "opened %s" % os.path.basename(t[1])
        elif op == "splat":
            points, msg = 500, "splat %s: 500 points (stub)" % os.path.basename(t[1])
        elif op == "export":
            path = t[1] + (".glb" if len(t) > 2 and t[2] == "smallest" else "")
            if current and current.endswith(".glb") and path.endswith(".glb"):
                with open(current, "rb") as a, open(path, "wb") as b:
                    b.write(a.read())
            elif path.endswith(".glb"):
                tiny_glb(path, points)
            else:
                with open(path, "w") as f:
                    f.write("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n")
            files, msg = [os.path.abspath(path)], "export %s" % os.path.basename(path)
        elif op == "fail":
            ok, msg = False, "error: unknown command 'fail'. type: c3d help"
        else:
            msg = "%s ok (stub)" % op
        results.append({"step": i, "command": line, "ok": ok, "message": msg, "files": files})
        if not ok:
            break
    if "--json" in argv:
        print(json.dumps({"ok": ok, "scene": os.path.abspath(scene), "results": results}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
```

## Appendix B. Routing simulator (check wording before shipping)

A port of `pluginTerms` / `pluginMatch` / `relevanceOf` (`hub_plugins.go:246-304`), `tokenize`
(`library.go:156-176`) and `mentions` (`plugin_chat.go:409-441`). Run:
`python3 rank.py REPO/app/heads/mixxer/plugin.json REPO/heads/*/plugin.json heads/*/plugin.json`
(it skips ratings and the gate; results in §6.5).

```python
import json, re, sys
STOP = set("the and for with that this from into your you are how what can use using make write create please some about have will should in of to on an is it at by or as be do if my me we so up all one new".split())
WEAK = set("picture pictures image images photo photos photograph pic pics file files add put give get need want like just it thing".split())
ENDINGS = ["", "s", "es", "e", "d", "ed", "er", "ers", "ing", "ion", "ions", "able", "ped", "ping", "ged", "ging", "led", "ling", "ure", "or"]
def tokenize(s):
    out, seen = [], set()
    for w in re.findall(r"[a-z0-9][a-z0-9_+#.-]*", s.lower()):
        w = w.strip(".-")
        if len(w) >= 2 and w not in STOP and w not in seen:
            seen.add(w); out.append(w)
    return out
def terms(q, with_input):
    drop = WEAK if with_input else {"it", "just", "thing", "like", "want", "need"}
    return [t for t in tokenize(q) if t not in drop]
def word_byte(c): return "a" <= c <= "z" or "0" <= c <= "9"
def mentions(low, hint):
    i = 0
    while True:
        j = low.find(hint, i)
        if j < 0: return False
        end = j + len(hint)
        if j == 0 or not word_byte(low[j - 1]):
            rest = end
            while rest < len(low) and word_byte(low[rest]): rest += 1
            if low[end:rest] in ENDINGS: return True
        i = j + 1
def without_brackets(s):
    out, depth = [], 0
    for ch in s:
        if ch == "(":
            if depth == 0: out.append(" ")
            depth += 1
        elif ch == ")" and depth: depth -= 1
        elif depth == 0: out.append(ch)
    return "".join(out)
def match(ts, p):
    if not ts: return 0.0
    name = (p.get("name", "") + " " + p["id"]).lower()
    tags = " ".join((p.get("tags") or []) + (p.get("task_kinds") or [])).lower()
    summ, when = p.get("summary", "").lower(), p.get("when_to_use", "").lower()
    notf = without_brackets(p.get("when_not_to_use", "")).lower()
    s = 0.0
    for t in ts:
        if t in name: s += 3
        elif t in tags: s += 2.5
        elif t in summ: s += 1.5
        elif t in when: s += 1
        elif mentions(notf, t): s -= 1.5
    return s / 6
def accepts(acc, mime):
    return any(a == mime or a == "*/*" or (a.endswith("/*") and mime.startswith(a[:-1])) for a in acc)
heads = [json.load(open(p)) for p in sys.argv[1:]]
for q, mime in [("make 3d text that says WRAITH", ""), ("turn this photo into a point cloud", "image/png")]:
    ts, rows = terms(q, bool(mime)), []
    for p in heads:
        acc = p.get("accepts") or []
        if (mime and not accepts(acc, mime)) or (not mime and acc and not p.get("optional_input")): continue
        m = match(ts, p); rel = round(min(1, max(0, m)), 2)
        if not ts or rel >= 0.25: rows.append((-m, p["id"], rel))
    print(q, mime or "words", sorted(rows))
```

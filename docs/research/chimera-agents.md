# Chimera's agents, tool calls and 3D code: research for Chimera3D

Research only (Dec 6, 2026). Nothing in the cloned repos was changed. Written for the builder agents: every
contract below is quoted or pinned to a file and line so it can be implemented without re-reading the sources.

## 0. Sources, versions and this Mac

| What | Value |
|---|---|
| Chimera clone (read-only) | `/Volumes/Extreme SSD/Chimera3D_SSD/refs/chimera`, HEAD `4d5b19b` "Screenshots retaken for 1.1.0" (2026-12-05), Chimera **1.1.0** (`README.md:5`). The clone has one commit, so no history to mine. |
| Line numbers | All `file:line` references are to that commit. Paths are relative to the repo root unless absolute. |
| Chimera installed here | `/Applications/Chimera.app` **0.10.0** (Info.plist), data folder `~/Library/Application Support/Chimera`, Heads installed: `hunyuan3d-glb-mac`, `hunyuan3d-mac`, `mixxer-visualizer`, `perspective-shadow`, `sf3d-mac`, `zimage-mac`. The repo is one release ahead (1.1.0 adds the built-in Mixxer Head, `"network": "local-ports"`, per-Head Lend, skills-by-`/name`). The Head contract (`"chimera_plugin": 1`) is the same in both. |
| Ollama here | 0.40.15. Models: `hydra:1.0` (2.9 GB), `qwen3.5:2b` (3.1 GB), `frob/ternary-bonsai-2.5:latest` (8.3 GB, the "27B Q2"), `qwen3-embedding:0.6b`. |
| Blender here | `/Applications/Blender.app`, 5.2.2 (the only one; not on PATH). Chimera finds it there (`app/tools.go:341-396`). |
| Hardware | Apple M4 Pro, 24 GiB RAM. In the user's own notes this Mac is very likely "FX1" (the Mac with bonsai 27B and qwen3.5 2B: `~/Desktop/Mixxer/agent/toolkit/MIXXER_IN_CHIMERA.md`). |
| Also read (the user's own, outside the Chimera repo) | `~/Desktop/Mixxer/agent/toolkit/MIXXER_TOOLS.md`, `MIXXER_IN_CHIMERA.md`, `tests/model_check.py`. The GitHub clone `refs/Mixxer` (v56, `d4673bf`, Nov 30) has **no** `agent/toolkit/`; the local checkout `~/Desktop/Mixxer` does, and Chimera's built-in Mixxer Head requires it (`app/heads/mixxer/run.py:109-121`). Tell the Mixxer research agent. |
| Measured here | Four small probes of the three local models (section 1.10). Scripts and raw results: `/Users/fxfx/Desktop/Chimera3D/docs/research/probes/chimera-agents/`. |

---

## Summary of the answer

- **(a) Format.** Inside Chimera, Ollama models (all three of the user's models) **never get native tool calls**:
  Chimera sends only `role` and `content` (plus `images`) to Ollama (`app/ollama.go:62-75, 291-341, 405-470`). The
  ways a small model "acts" in Chimera are: (1) **JSON constrained by Ollama `format`** (the helper's plan,
  review and Head gate; a Head's options; the skill picker; the picture check), (2) a **fenced block with a
  custom info string** that Go code parses, today only ` ```chimera-assets ` and ` ```chimera-characters `
  (`app/assets.go:22,106-153`, `app/characters.go:28`), (3) **FIND/REPLACE edit blocks** for repairs, (4) the
  long-task **worker contract**: one python block plus a ` ```handoff ` block. Native OpenAI-style tool calling
  (`tools` / `tool_calls`) exists only for **engines** (big models outside Ollama, `app/engine_tools.go`).
  Heads (plugins) are Chimera's tool layer: picked by Chimera, not called by the model.
- **(b) Lessons.** Facts before opinions; real names, never remembered ones; edits instead of rewrites; small,
  flat, closed argument sets; lenient parsing of near-misses; numbers in, numbers out (models can't do
  rotations or arithmetic); thinking off for tool/option calls; hard output caps; errors that say what to do
  next; verification that claims little. Raw bpy written by models crashes most of the time even for 27B-120B
  models (1.5).
- **(c) Blender/3D today.** Chimera finds/installs Blender (5.0+; pins 5.2.5), runs it headless in a sandbox,
  prints a "names sheet", checks scripts, measures scenes, renders 512 px looks, makes 72-frame turntables and
  Draco/WebP web GLBs, finishes 3D props (decimate, unwrap, bake from the photo, size, pivot, face, GLB), rigs
  characters, and (room-3d Head) turns a photo into a scene through MoGe-2 depth with a strong decimation tool
  (`reduce_polys.py`). A tested "quantized Blender" precedent already exists: `tests/blender-machines/kit.py`
  (a small `k.*` API a model calls instead of bpy).
- **(d) Plug-in points.** Chimera3D should be **a command registry + CLI + its own agent loop**, exposed to
  Chimera as **two Heads** (photo → points/splats; and a words-driven fix/refine Head), with an optional
  docs-only **skill**, and designed so the user's planned "Tool Heads" (option B in `MIXXER_IN_CHIMERA.md`)
  can call the same commands later. Not as an engine tool set, not as Hydra worker steps.
- **(e) License.** The Chimera repo has **no LICENSE file** and no licence statement for its code. Components:
  Hydra 1.0 Apache-2.0, Archivo font OFL, rig template CC0, Blender GPL, Hunyuan3D community licence (excludes
  EU/UK/South Korea). Mixxer is GPL-3.0.

---

## 1. (a) How Chimera's models emit actions

### 1.1 Ollama models get no native tools

- `app/ollama.go:62-75`: `ChatMessage` is `{role, content, thinking?, images?}` (`images` = base64 JPEGs for
  models that see). An unexported `extra` field carries tool rounds **for engines only**.
- `chatWhole` (`app/ollama.go:291-341`, used by `ChatPlain`/`ChatJSON`) sends exactly:
  ```go
  body := map[string]any{"model": model, "stream": false, "think": false, "keep_alive": "5m", "messages": clean}
  // + "options" if given, + "format" if given; messages are only {"role","content"}
  ```
  It retries without `think` (or without `format`) when Ollama's error mentions them.
- `ChatStreamTurn` (`app/ollama.go:405-470`, used by chats, steps, Head options) sends
  `{"model", "messages": [{role, content, images}], "stream": true, "keep_alive", "options"?, "format"?,
  "think"?, "shift": false?}`. `think` is `false` for "off", a level string (`"low"`..), or omitted
  (`thinkValue`, `app/ollama.go:390-403`). `shift: false` ends a reply when its window is full instead of letting
  Ollama drop the start of the chat (a reply ran to 54,771 tokens in a 32K window without it, comment at
  `app/ollama.go:379-383`).
- There is no `"tools"` key in any Ollama request (grep of `app/*.go`: the only `"tools"` strings are model
  capability tags in `app/catalog.go` and a folder name).
- `app/skills.go:14-16`: "Ollama chats, which have no tools, get one picked for them with their message
  (skills_pick.go); engines get the list in their note and read_skill".
- The user's own audit agrees (`MIXXER_IN_CHIMERA.md`, "How Chimera 0.10 reaches outside programs"): "Heads are
  the only way", "Chat models call no tools", "Skills only add text", "A model can ask for Heads in one place"
  (the asset fences), and "A step-by-step tool loop needs a trigger of its own and a round limit in place of
  the once-per-message rule."

Consequence for Chimera3D: inside Chimera today, a local model reaches Chimera3D only through a Head (Chimera
picks it and a model fills its options), a new fenced block (needs Go changes in Chimera), or a long-task
Blender script (crash-prone, 1.5). Outside Chimera, Chimera3D is free to use Ollama's native tool calling, which
works well on the user's models (1.10).

### 1.2 Structured JSON through Ollama `format`

How every JSON reply is read (`extractJSON`, `app/library.go:710-721`; documented in
`helper-model/schemas/SOURCES.md:8-24`): `json.Unmarshal` of the whole trimmed reply, else of the text from the
first `{` to the last `}`. Go decoding: keys match case-insensitively, unknown keys are ignored, a missing key or
`null` gives the zero value, **a wrong type anywhere fails the whole decode**, integers must be integer literals
(`85`, not `85.0`), text around the object is tolerated (fences, "Here's the plan:"), a second object fails it.

Token estimate and context buckets used for every request:
```go
func estimateTokens(s string) int { return len(s)/3 + 64 }            // app/library.go:707 (per message)
func ctxBucket(need, max int) int { b := 8192                          // app/hub.go:1295-1309
    switch { case need > 65536: b = 131072; case need > 30000: b = 65536; case need > 7000: b = 32768 }
    if max > 0 && b > max { b = max }; return b }
```

#### The helper model's three jobs (Hydra 1.0)

`app/helper.go:3-11, 18-31`: `hydra:1.0` (Qwen3-4B-Instruct-2507 + LoRA, Q5_K_M, 2.9 GB, 8K context) does only
three jobs, each a JSON reply: the long-task **planner**, the looping **reviewer**, and the **Head gate**. It
"is never picked for anything else (chats, worker steps, combining, library jobs, reading a Head's options)".
`ModelInfo.ForChat()` excludes it (`app/ollama_monitor.go:89`). `helperMaxCtx = 7000` tokens (plans and gates),
`helperMaxReviewCtx = 3500` (reviews of about 5,800 characters of result). If its reply can't be read, Chimera
asks once more without it (`app/hydra.go:576-580, 888-892`).

Planner (`app/prompts.go:38-48`, request `app/hydra.go:819-822`: `Format: "json"`, `NeedCtx =
historyTokens + 2048`, `Prefer: largest`, `PreferModel: helperFor(...)`), verbatim:
```text
You are Hydra, the planner for Chimera: a small network of computers that each run local AI models. Several workers (14B to 120B models) will carry out your plan, often at the same time on different computers. Each worker sees only the project summary, the step titles and its own step, plus the outputs of steps it depends on.

Break the user's task into 2 to 7 steps. Make each step small enough that a mid-size model can do it well in one reply. Prefer steps that can run in parallel; use depends_on only when a step truly needs another step's output. Don't add steps for "review" or "combine everything": that happens automatically at the end.

Reply with JSON only:
{"title": "short project name",
 "kind": "code" | "writing" | "research" | "blender" | "general",
 "summary": "2 to 3 sentences describing the whole project and the finished result",
 "steps": [{"id": "s1", "title": "short title", "kind": "code" | "writing" | "research" | "blender" | "general",
            "instructions": "exactly what this worker should produce, including format and any names or interfaces other steps rely on",
            "depends_on": []}]}
```
Strict schema: `helper-model/schemas/planner.schema.json` (2-7 steps, ids `^s[1-7]$`, kinds enum,
`additionalProperties: false`). Chimera's repairs (`cleanPlan`, `SOURCES.md:36-47`): blank title → "Long task",
unknown kind → "general", 1 step runs alone, more than 8 → first 8, forward/unknown `depends_on` dropped silently.

A plan in that shape (the contract tests' plan, `worker-model/tests/contract_fixtures.py:10-26`, instructions
shortened):
```json
{"title": "Reading corner", "kind": "blender",
 "summary": "A small reading corner built by a Blender script: a floor, a side table and a lamp on the table. It saves the scene and renders a preview.",
 "steps": [
  {"id": "s1", "title": "Floor and material", "kind": "blender", "instructions": "Make a 4 x 4 m floor plane chimera_floor with a matte brown material chimera_floor_mat. Register it as ctx['objects']['floor']. ...", "depends_on": []},
  {"id": "s2", "title": "Side table", "kind": "blender", "instructions": "Build a side table chimera_table from boxes: a 0.6 x 0.6 m top at 0.55 m and four legs. ...", "depends_on": []},
  {"id": "s3", "title": "Lamp on the table", "kind": "blender", "instructions": "Put a lamp on s2's table: a base, a cone shade and a point light chimera_lamp_light inside the shade.", "depends_on": ["s2"]}]}
```

Reviewer (`app/prompts.go:50-59`, `app/hydra.go:911-912`: `Format: "json"`, `NeedCtx + 1024`): reply
`{"done": bool, "score": 0-100, "critique": "..."}`, e.g. `{"done": false, "score": 55, "critique": "The lamp
floats above the table; put its base on the table top."}` (illustrative); v2+ of the helper writes an optional
`"check"` field first (ignored by Chimera). A reply that doesn't decode **stops the loop as if done**
(`SOURCES.md:60-61`).

Head gate (`app/plugin_chat.go:550-612`), verbatim:
```go
const headGatePrompt = `You decide whether a request should be handled by a tool or by a conversational AI model.
Say yes only when the person is asking for the thing the tool makes or does — not when they are asking a question about it, talking about it, or want text. Reply with JSON only: {"use": true} or {"use": false}.`
var headGateSchema = json.RawMessage(`{"type":"object","properties":{"use":{"type":"boolean"}},"required":["use"]}`)
// user message:
"Tool: " + p.Name + ": " + p.Summary [+ "\nUse it when: " + p.WhenToUse] + "\n\nRequest: " + text + "\n\nShould this tool handle the request?"
// request: Format headGateSchema, Prefer "fastest", NeedCtx historyTokens+256, Options {"temperature": 0},
// PreferModel helperFor(...); 45 s overall, 8 s to be picked up when it runs elsewhere
```
Reply example: `{"use": true}`. A reply that doesn't decode means `use=false`. Hydra 1.0 scored 43/43 gate
pairs (`helper-model/README.md:5-7`). The gate never sees `when_not_to_use` or the chat history
(`SOURCES.md:97-99`).

#### A Head's options (the closest thing to a tool call a small model makes in Chimera)

`app/plugin_chat.go:650-807`. On the computer that runs the Head, just before it runs:
- Model: `fastestChatModel` of that computer (helper excluded; for someone else's request only the owner's
  shared models). With no model, or no `options` schema, the Head gets `{}` (its defaults).
- Messages, verbatim:
  ```go
  const optionsPrompt = `You set the options of a tool from what a person asked for. Reply with JSON only, following the schema.
  Include only the options the request asks for, in words or numbers; leave everything else out so the tool uses its defaults. An empty object {} is a fine answer.`
  // user: fmt.Sprintf("Tool: %s. %s\nOptions (JSON schema): %s\n\nRequest: %s", m.Name, m.Summary, string(m.Options), text)
  ```
- Request: `Format` = the Head's `options` schema; `Options {"temperature": 0, "num_ctx":
  ctxBucket(historyTokens(msgs)+1024, model.CtxMax)}`; thinking **off** (`ollamaThinkWith(..., "off")`; comment
  at `app/plugin_chat.go:778-783`: "Left as it was, qwen3.5:9b thought for 800 to 5,300 tokens before a ten-token
  answer, 5 to 90 s, and a third of the reads ran out of the time above (FX4, 4 Dec). Off, it took 2 to 3 s.");
  90 s timeout; `keep_alive "0s"` when the model wasn't already loaded (frees memory for the Head).
- `cleanOptions`/`cleanValue` (`app/plugin_chat.go:819-884`) keep only schema keys and allowed values:
  `boolean`; `number`/`integer` (NaN/Inf rejected, **clamped** to `minimum`/`maximum`, integers rounded, enum
  checked); `string` (≤ 200 chars, enum checked); `array` (≤ 20 items, each cleaned, empty → dropped). **Any
  other type (`object`, nested) is dropped.** So a Head's options schema must be flat.
- The note shown to the person: "Options from your request: triangles 5000, color red." (keys with `_` → space).
- The input the Head then gets: `{"request": "...", "return": "files", "image"?: {...}, "options": {...}}`.

The rig Head distrusts the result (`app/builtin-heads/rig-transfer/run.py:26-36`): "Chimera reads the options
with a small model, which sometimes fills in ones nobody asked for", so it keeps an option only when a regex
finds its words in the request (`SAYS = {"seed": r"\bseed\b", "octree_resolution":
r"\b(detail|detailed|resolution|octree)\b", ...}`). Section 1.10 reproduces the problem on this Mac.

#### Other JSON jobs a small model does

- Skill picker (`app/skills_pick.go:308-378`): `ChatJSON` with `{"temperature": 0, "num_predict": 80, "num_ctx":
  ...}`, format `{"skills": [enum of candidate names]}`, prompt at `skills_pick.go:345`; the picker must be a
  loaded chat model with `ParamsB >= 3` unless it is the chat's own model (so qwen3.5:2b is used only as the
  chat's own model).
- The picture check (`app/hydra_look.go:33-53`): `lookFormat =
  {"things":[{"name","visible"}],"blank":bool}` on `qwen3.8:` (measured: flagged 4 of 83 good scenes, caught 56
  of 64 bad; gemma4:12b flagged 9 of 77 good, so it isn't used: `hydra_look.go:7-14, 58-60`).

### 1.3 The fenced-block protocol (an Ollama chat asks Chimera to act)

The only way a chat model triggers Chimera code today. A skill tells the model to reply with one block and stop.
Verbatim from `app/skills/duo-3d/SKILL.md:16-31`:

````text
## The models: ask Chimera for them first
If this chat has no model files yet, reply with one or two sentences and one block like this, then STOP (no game code yet). ...

```chimera-assets
[{"name": "marine", "kind": "character", "look": "a marine in a green ghillie suit, combat boots, face paint"},
 {"name": "zombie", "kind": "character", "look": "a zombie with pale green skin, torn bloody shirt and ripped trousers, hollow eyes"},
 {"name": "rifle", "kind": "weapon", "look": "a black military assault rifle", "size": 0.9},
 {"name": "car", "kind": "vehicle", "look": "a rusty wrecked pickup truck", "size": 5},
 {"name": "crate", "kind": "object", "look": "a wooden military supply crate", "size": 1.1},
 {"name": "oak", "kind": "plant", "look": "a leafy oak tree", "size": 6},
 {"name": "ground", "kind": "ground", "look": "dry dirt with patches of grass and small stones"}]
```

- Kinds: character (...), weapon, vehicle, object, plant, ground.
- `size` is the longest side in metres (plants: the height). Pick looks that differ clearly.
- Chimera then answers with each file's path, size and facing. Only then write the game.
````

Parsing (lenient by design):
- `fencedBlock(content, lang)` (`app/assets.go:106-129`): the **last** fenced block (``` or ~~~, any fence
  length, closed by a line of the same fence) whose info string, lower-cased and trimmed, equals `lang`.
- `assetEntries` (`app/assets.go:158-189`): a JSON list, or an object `{"assets": [...]}` or keyed by kind
  (`{"characters": [...], "props": [...]}`; a single object per key is accepted).
- `assetsFrom` (`app/assets.go:193-227`): `kind` from `"kind"` or `"type"` through synonyms (`kindWords`,
  `app/assets.go:42-50`: "gun", "rifle" → weapon; "car", "tank" → vehicle; "prop", "crate", "rock" → object;
  "tree", "bush" → plant; "floor", "terrain" → ground; "skybox", "panorama" → sky; plural `s` stripped; unknown →
  object); `look` from `"look"` or `"description"` (≤ 400 runes); `name` from `"name"` else the kind,
  slugged, duplicates get `-2`, `-3`.
- `assetSize` (`app/assets.go:231-254`): a number or `"0.9 m"`, `"90 cm"`, `"3 ft"`; clamped to 0.05-60 m;
  missing → per-kind default (`assetDefaultSize`, `app/assets.go:54`: character 1.8, weapon 0.9, vehicle 4.2,
  object 1.0, plant 4.0, ground 4.0).
- Unreadable block → note, verbatim (`app/assets.go:133`): `The request for assets couldn't be read: it has to
  be a list like [{"name": "rifle", "kind": "weapon", "look": "…", "size": 0.9}].`

Gating (`app/assets_reply.go:23-60`): acted on only when the chat had a skill that asks for assets
(`charactersSkill`), only for a reply to the person's own message (never after Chimera's own follow-up: "a block
a model wrote unasked is only text"), not with Detail "off"; budgets per Detail (`app/assets.go:64-70`): low
2 characters/1 prop/0 flats, medium 2/3/3, high 3/6/5, max 4/12/8.

After the work Chimera writes the next message itself (`assetSheet`, `app/assets.go:426-451`), e.g. one line:
`assets/car.glb (vehicle "car": a rusty wrecked pickup truck): 5.00 m long (z), 2.10 wide, 1.80 high, front faces
+Z, stands on y = 0 at the origin, 15,000 triangles. Its wheels don't turn: it's scenery or cover.` and ends
with the instruction for the next step ("Now write the whole game with these files, as one complete HTML file
in a single ```html code block."). Files not made are listed so the model doesn't load them (a real 404 bug,
`assets_reply.go:73-75`).

### 1.4 Edits instead of rewrites (FIND/REPLACE)

`app/prompts.go:101-109`, verbatim:
```text
Reply only with edits, as many as you need, each exactly in this form:

<<<<<<< FIND
the exact lines to change, copied from the script, with their indentation
=======
the lines to put there instead
>>>>>>> END

To add lines, FIND the line they go after and put it back with them. If the lines you FIND appear more than once, include the lines around them to name the place you mean. Put nothing else in your reply.
```
- Parser `editRe` (`app/hydra_mend.go:26`): markers are whole lines, 5+ `<`/`=`/`>`; an edit without its end
  marker doesn't count; an edit that adds a code fence is dropped.
- Applier (`applyEdits`, `app/hydra_mend.go:80+`): lines match without trailing spaces, then without indent
  ("which is what models get wrong"); an edit matching several places changes all, unless it only adds lines.
- Why (`app/hydra_mend.go:3-8`): asked for the whole script back, "consecutive rounds kept 6-15% of their lines
  and most crashes were in lines nobody had meant to touch". `hydraMends = 8` repairs a round.
- Pages (`app/page_edit.go:3-22, 40-49`): measured on gemma4:e4b, a 12B and qwen3.8:27b: as edits "the 27B passed
  15 of 15 and the 12B 14 of 15, as many as whole pages did, at 10% and 4.5% of their output tokens". All or
  nothing; when edits don't fit, the whole page is asked for again.

### 1.5 Long-task workers: Blender scripts and the sub-agent contract

Today's worker rule for Blender (`app/prompts.go:65`), verbatim: `Write a Blender Python (bpy) script for your
piece only. It must run headless with blender -b --python on Blender 4.x or 5.x. Prefer bpy.data over bpy.ops,
name new objects with a "chimera_" prefix, and don't delete anything you didn't create. Put the whole script in
one python code block.` Requests carry no `format`, `temperature`, `num_predict` or `think`; `num_ctx =
ctxBucket(historyTokens + 4096)`, `keep_alive "15m"` (`worker-model/README.md:656-663`).

The approved contract (Nov 1; Go: `app/hydra_contract.go`, `app/hydra_piece.go`, `app/hydra_assemble.go`; "Real
tasks don't use it yet", `worker-model/README.md:218-230`). Blender mode, verbatim from
`worker-model/contract/texts.py:78-95` (`{sid}` = s2 etc.):
```text
Write one python code block for Blender 5.0 or newer, run headless with blender -b --python. At the top level put only imports, one dict SETTINGS_{sid} = {...} with the values a person might want to change, and def build_{sid}(ctx): holding all your step's work (helpers go inside it or are named _{sid}_…). End with if __name__ == "__main__": build_{sid}({"scene": bpy.context.scene, "collection": bpy.context.scene.collection, "objects": {}, "values": {}}). Chimera calls every step's build_ function in plan order in one script with one shared ctx: ... Name new objects, materials and collections chimera_…. Prefer bpy.data over bpy.ops. Don't open, load or save .blend files, render or quit: if your step says to, put the path or render settings in SETTINGS_{sid}["output"] and Chimera does it once, after the last step; ...
```
Handoff block, verbatim (`texts.py:57-63`):
````text
End with this block, one short line each ("none" if there's nothing):
```handoff
provides: what your piece makes that other steps or the result use, by exact name
uses: what you took from which step, by exact name
assumed: what you had to guess
```
````
A contract-shaped reply (abridged from the test fixture `worker-model/tests/contract_fixtures.py:28-62`, marked
"never training data"):
````text
The floor, with its material.

```python
import bpy

SETTINGS_s1 = {"size": 4.0, "color": (0.35, 0.22, 0.12, 1.0),
               "output": {"blend": "reading_corner.blend", "render": "reading_corner.png", "resolution": [64, 48]}}

def build_s1(ctx):
    s = SETTINGS_s1
    h = s["size"] / 2
    mesh = bpy.data.meshes.new("chimera_floor")
    mesh.from_pydata([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [], [(0, 1, 2, 3)])
    floor = bpy.data.objects.new("chimera_floor", mesh)
    ctx["collection"].objects.link(floor)
    ...
    ctx["objects"]["floor"] = floor

if __name__ == "__main__":
    build_s1({"scene": bpy.context.scene, "collection": bpy.context.scene.collection, "objects": {}})
```

```handoff
provides: chimera_floor as ctx["objects"]["floor"]; material chimera_floor_mat
uses: none
assumed: the floor lies at z = 0
```
````
Validator (`worker-model/README.md:287-345`): codes such as `no_python_block`, `syntax_error`, `no_settings`,
`no_build`, `top_level_code`, `saves_or_renders`, `deletes_scene`, `handoff_missing`; near-miss handoffs
(unlabelled fence, unfenced last lines, unclosed end, written twice) are **accepted with a warning** because
small models write them (qwen3:8b and qwen3:4b-instruct: 5 of 6 replies). Pieces are cut at 3,500 estimated
tokens (`too_long`), dependencies at 8,000 bytes, round-2 parts at 6,000 bytes.

Status: **Hydra Worker 1.0 is not trained** (`docs/guide.md:698`: "Nothing is trained yet"). Only `hydra:1.0`
(the helper) exists.

Measured (`docs/hydra-worker-plan.md:50-75`, quick subset, Blender 5.2.2 strict pass, untrained models):
qwen3:4b 12-13%, qwen3:8b 23-30%, qwen3:14b 23-30%, gemma4 12B 20-27%, qwen3.8:27b 50-57%, **gpt-oss:120b 38%**
("Even the teacher crashes on most traps"). The first real 3-computer Blender task never produced a working
script in 5 rounds (`docs/joint-task-oct31.md:19-33`). With the names sheet (3.3) crashes fell from 2.2 to 1.6 a
task and the kind it covers from 1.2 to 0.3 (`docs/joint-task-oct31.md:483-487`), but "The sheet stops crashes;
it doesn't teach anyone to model."

### 1.6 Engines: native OpenAI tools (not for the user's small models)

An engine is a model served outside Ollama by an OpenAI-compatible server (`app/engines.go:3-11`, e.g. DeepSeek
V4.1 Flash on InferSSD). Tools go the OpenAI way (`app/engine_tools.go:16-20`): the request's `"tools"`, the
reply's `"tool_calls"`; Chimera runs them and asks again until the model answers. Tool sets are fixed and only
ever appended, because "A chat sends the same bytes on every request: the model's template puts them in the
system prompt, so a change would make the server read the whole chat again" (`app/engine_tools.go:80-84`):

| Set | Tools added (`app/engine_tools.go:177-196`) |
|---|---|
| 1 (Nov 12) | `list_files`, `read_file`, `search_files`, `look_at` |
| 2 (Nov 27) | `write_file`, `run_script`, `check_page`, `ask_computer` |
| 3 | `read_skill` |
| 4 (Nov 29) | `edit_file` |
| 5 (Nov 30) | `make_assets`, `asset_status` |
| 6 (Dec 2) | `web_search`, `read_url` |

Example definition, verbatim (`app/engine_tools.go:97`):
```json
{"type":"function","function":{"name":"run_script","description":"Run a Python script from this chat's folder in a sandbox on this computer: in Blender (in the background, no window) when it imports bpy, else in Python. It runs in a copy of the folder with no internet: it reads the folder's files by their paths, and its writes stay in the copy, except the pictures, 3D models and text files it makes, which come back into the folder's runs/ folder. It gives the exit status, its errors and the end of what it printed. Python gets 30 seconds, Blender 2 minutes.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"The script's path in the chat's folder, like \"scripts/make_scene.py\"."},"args":{"type":"array","items":{"type":"string"},"description":"Arguments for the script, as sys.argv[1:] has them (for Blender, what comes after \"--\")."}},"required":["path"]}}}
```
Limits: `toolCallsMax = 60` calls per reply, `toolResultMax = 48_000` characters per result, `read_file` 400
lines default / 2,000 max, listings 400 lines, search 200 matches (`app/engine_tools.go:263-274`); `run_script`:
Python 30 s, Blender 120 s, script ≤ 2 MB, output 6,000 characters back, ≤ 40 files / 50 MB copied back to
`runs/<N>/` (`app/engine_tools_run.go:28-43`). Arguments are parsed leniently (`flexInt`: numbers as strings;
`flexBool`: "yes"/"no"/"1"/"0", `app/engine_tools.go:440-469`). Errors are sentences that say what to do
(`app/engine_tools.go:473-487`): `There's no tool called "x" here. The tools are a, b and c.`, `Not run: its
arguments couldn't be read (...). Give them as a JSON object.`, `Not run: this reply has made 60 tool calls, the
most one reply can. Answer with what you have.`

### 1.7 Heads: Chimera's tool layer

A Head is a folder with `plugin.json` + an entry script, installed by hand in the data folder's `plugins/` (or a
folder in `CHIMERA_PLUGINS`), never received over the network (`app/plugins.go:1-20`, `heads/README.md`).

Contract, verbatim (`app/plugins.go:12-20`):
```text
One run of a plugin:
  stdin   one JSON object, the step input (e.g. {"image": {...}, "options": {...}})
  argv[1] the output folder (also CHIMERA_OUT); finished files go there
  stdout  one JSON object: {"ok": true, "summary": "...", "files": [{"path": "a.png"}]}
          or {"ok": false, "error": "...", "retryable": true}
  stderr  progress, one JSON object per line: {"event": "progress", "fraction": 0.4, "message": "..."}
  exit    0 done, 1 failed, 2 bad input, 3 not installed on this computer
and "<entry> --probe", which prints {"have": true, "caps": [...], "missing": [...],
"sandbox": {"read": [...]}} so Chimera knows whether it can run here and what it reads.
```
Input fields (`heads/README.md:152`): `{"image": {"name", "data_base64"}, "options": {…}, "request": "the
words", "return": "files"}`; `image` is absent for a words-only request ("image" is just "an attached file":
the Mixxer Head takes a song in it from non-chat callers, `app/heads/mixxer/run.py:24-26`). Send progress at
least every 20 s (`heads/README.md:156`): the hub retries a step that is silent for 30 s on another device, 3
tries at most (`app/hub.go:34`, `app/README.md:58`).

Manifest (`app/plugins.go:64-108`, `heads/README.md:128-146`):

| Field | Rule |
|---|---|
| `chimera_plugin` | `1` |
| `id` | `^[a-z0-9][a-z0-9-]{1,47}$` (`plugins.go:57`) |
| `name`, `summary`, `when_to_use`, `tags`, `task_kinds` | matched against requests (below); `when_to_use` is also what the gate model reads |
| `when_not_to_use` | words found only here count against the Head; words in brackets don't count |
| `accepts` | MIME types of the input file; empty = words only |
| `optional_input` | works with a file and from words alone |
| `produces` | MIME types returned; the asker keeps only these |
| `entry`, `interpreter` | `python3` (default, run as `python3 -E -s`) or `sh` |
| `network` | omitted (none), `"localhost"`, or `"local-ports"` with `local_ports` (≤ 8, e.g. `[11434]`) |
| `gpu` | needs most of the GPU; takes turns with an engine |
| `lend` | `false` keeps it to the owner's devices until switched on |
| `options` | flat JSON schema (1.2) |
| `env` | variable names passed through (never `CHIMERA_*`) |
| `timeout_s` | clamped 30-7200, default 1800 (`plugins.go:242-245`) |

Environment a Head gets (`pluginEnv`, `app/plugins.go:452-485`): `LANG=en_US.UTF-8`,
`PYTHONDONTWRITEBYTECODE=1`, `PYTHONNOUSERSITE=1`, the real `HOME`, `PATH`, `TMPDIR` (and Windows' own
variables), the manifest's `env` names, `CHIMERA_OUT`, `CHIMERA_CACHE` (`<data>/plugin-cache/<id>`, kept between
runs), **`CHIMERA_BLENDER`** (the Blender Chimera found, e.g.
`/Applications/Blender.app/Contents/MacOS/Blender`), `CHIMERA_STEP`, and `CHIMERA_PORT` for network Heads.

Sandbox on a Mac (`macPluginSandboxProfile`, `app/plugins.go:991-1024`): reads of `/Users`, `/Volumes`,
`/private/var/root` denied, then allowed for the Head's folder, the probe's `sandbox.read` folders and the write
folders; Chimera's data folder hidden except the run folder and the Head's cache; **writes only** to the run
folder (`<data>/plugin-runs/<id>-*`, deleted after the run), the Head's cache, `/private/var/folders`,
`/private/tmp`, `/dev/null`, ttys. `pluginReadPaths` (`app/plugins.go:851-891`) refuses `/`, `/Users`,
`/Volumes`, a home folder, a direct child of `/Users`, and anything inside Chimera's data folder; a specific
folder such as `/Volumes/Extreme SSD/Chimera3D_SSD/exchange` is allowed (read-only). Paths are added both as
given and symlink-resolved (`existingPaths`, `plugins.go:893-918`).

Output collection (`app/plugins.go:690-733`): files listed in stdout's `files` (or found in the output folder),
inside the folder, regular files, **≤ 32 MB each, ≤ 64 MB per step** (else the step fails); input ≤ 48 MB of
JSON (`plugins.go:50-54`); MIME by `sniffMIME` (`plugins.go:735-773`): `.glb` → `model/gltf-binary`, `.gltf` →
`model/gltf+json`, `.obj` → `model/obj`, `.stl` → `model/stl`, `.ply` → `model/ply`, `.fbx` → `model/fbx`,
`.blend` → `application/x-blender`, `.usdz` → `model/vnd.usdz+zip`, `.json` → `application/json`.

How a request reaches a Head:
- Relevance (`pluginMatch`, `app/hub_plugins.go:275-301`): for each request word, the first field it is found in
  scores name/id 3, tags+task_kinds 2.5, summary 1.5, when_to_use 1, or −1.5 if found only in
  when_not_to_use; sum / 6, clamped to 0..1. Minimum 0.25 (`pluginMinRelevance`); ratings decide only within 0.2
  of the best (prior 3.5 stars weighted as 2 ratings). With a picture, words like "picture", "image", "file" are
  ignored (`pluginWeakWords`). A device advertises at most 32 Heads (`maxPluginsPerDevice`). (That is 1.1.0.
  The 0.10.0 installed here still sorts by stars first and asks the gate about the top Head only, so a rated Head
  such as Z-Image at 4.0 wins close requests: `MIXXER_IN_CHIMERA.md`, "Routing"; `CHANGELOG.md` 1.1.0 "Heads,
  better picked".)
- Words only, "Best available" (`headFor`, `app/plugin_chat.go:267-317`): Heads needing no file are ranked; the
  gate (1.2) is asked about up to 3 in order (`headGateHeads = 3`); with no model reachable only the first counts
  and only at relevance ≥ 0.75. Naming a model in the composer skips Heads.
- A chat sends a Head **only pictures**: one PNG/JPEG/WebP ≤ 25 MB per message (`decodeChatImage`,
  `app/chat.go:166-184`); other files go only to engines (`app/chat.go:197-205`: "pictures go with a message to
  any model; other files go to this computer's own models (like DeepSeek)"). A Head's 3D-model or video result
  is never "the picture above" for a follow-up (`headPicture`, `app/plugin_chat.go:327-366`). So today a GLB
  cannot be handed to a Head from a chat.
- Running one locally without the chat: `POST /api/heads/{id}/try` with `{"request", "image": {"name",
  "data_base64"}}` (any file, no type check; 127.0.0.1 only, `X-Chimera: 1` header; `app/headmaker.go:674-721`)
  or `chimera --plugin-test <folder> --plugin-out <dir>` with the input JSON on stdin (`heads/README.md:110-120`).
- Results show in the chat; GLBs open in a 3D viewer (`app/viewer3d.html`, three.js 0.170.0) that imports only
  `GLTFLoader` and `OrbitControls`: **no Draco or meshopt decoder**, so a Draco GLB from a Head won't preview
  there.

The Head maker (`heads/MAKE-A-HEAD.md`) turns a program into a Head with placeholders `{{input}}`, `{{prompt}}`,
`{{out}}`, `{{name}}`, `{{cache}}`, `{{blender}}`, `{{seed}}`, `{{your_setting}}`; its example Blender command is
`{{blender}} -b --python /Users/you/heads-scripts/shadow.py -- {{input}} {{out}} {{softness}}`.

### 1.8 Limits that bound a Chimera3D command surface

| Limit | Value | Where |
|---|---|---|
| Context Chimera asks Ollama for | 8,192 / 32,768 / 65,536 / 131,072 by `ctxBucket` (need ≤7,000 → 8K) | `app/hub.go:1295` |
| Token estimate | `bytes/3 + 64` per message | `app/library.go:707` |
| Helper input caps | 7,000 tokens (plan, gate); 3,500 (review) | `app/helper.go:24,31` |
| Helper reply cap | `num_predict 4096` (its Modelfile; `ollama show hydra:1.0`) | local |
| Head option strings / arrays | ≤ 200 chars / ≤ 20 items; flat schema only | `app/plugin_chat.go:833-884` |
| Heads per device | 32 | `app/hub_plugins.go:33` |
| Head files | 32 MB each, 64 MB a step; input 48 MB; stdout 96 MB | `app/plugins.go:50-54` |
| Head timeout | 30-7,200 s, default 1,800 | `app/plugins.go:242-245` |
| Heads asked by the gate per request | 3 | `app/plugin_chat.go:322` |
| Skills with one Ollama message | ≤ 2 skills, ≤ 48,000 characters of notes and templates | `app/skills_pick.go:26-31` |
| SKILL.md / description | ≤ 100,000 / ≤ 1,024 characters; engine index 60 chars each, 4,500 in all | `app/skills.go:42-47` |
| Engine tool calls | 60 per reply; result ≤ 48,000 characters | `app/engine_tools.go:264-265` |
| Long task | plan 2-7 steps (8 kept), ≤ 4 in parallel, ≤ 6 rounds, ≤ 8 repairs a round, stop on the same fault twice | `hydra1/README.md`, `app/hydra_mend.go:21`, `app/hydra_check.go:1004+` |
| Asset asks | once per person's message; Detail budgets | `app/assets_reply.go`, `app/assets.go:64` |
| Crash critique / scene critique / names line | 1,000 / 2,400 / 800 characters | `app/hydra_check.go:939-987, 729` |

### 1.9 The three models on this Mac (`ollama show`)

| Model | Facts |
|---|---|
| `hydra:1.0` | qwen3, 4.0B, Q5_K_M; capabilities `completion`, `tools` (no thinking); temperature 0.7, top_k 20, top_p 0.8, **num_predict 4096**; Apache-2.0. Trained only on Chimera's planner, reviewer and gate prompts (`helper-model/README.md:3-36`); inside Chimera it is never used for chats, steps or Head options. Its template carries the Qwen3 native tool format (below). |
| `qwen3.5:2b` | qwen3_5, 2.2B, mxfp8; `completion`, `vision`, `thinking` (default **on**, levels false/true), `tools`; temperature 1, presence_penalty 1.5; needs Ollama ≥ 0.19.0; Ollama's built-in `qwen3.5` renderer and parser. Chimera's catalog: "Tiny and quick. Good for routing, short answers and small machines", role `fast` (`app/catalog.go:45`). On this Mac it would be the "fastest chat model" that reads Head options. |
| `frob/ternary-bonsai-2.5:latest` | qwen35, 26.9B, Q2_0 (ternary), vision projector, `tools`, `thinking` (default on). Close to the catalog's `bonsai-2:27b` (8.3 GB, `app/catalog.go:65`). |

The raw tool-call format in hydra's template (Qwen3; Ollama parses it into `message.tool_calls`), verbatim:
```text
For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
```
Tool results go back as a `role: "tool"` message, which the template wraps as `<tool_response>…</tool_response>`
in a user turn. qwen3.5 and bonsai use Ollama's `qwen3.5` renderer/parser; through Ollama's API all three look
the same: `"tools": [...]` in, `message.tool_calls[].function.{name, arguments}` out.

### 1.10 Measured on this Mac: native tools vs JSON vs command lines

Probe scripts: `/Users/fxfx/Desktop/Chimera3D/docs/research/probes/chimera-agents/probe*.py` (stdlib; results
`*.json` beside them). One sample each, temperature 0, thinking off where the model has it, `num_ctx` 8192.
Indicative, not rates. Three requests: P1 "Make the car about 4 meters long, paint it red, and cut it down to
5000 triangles. Then save it as a GLB." (4 calls), P2 "Turn the statue 90 degrees around the vertical axis and
make it half as big." (2), P3 "Put the word DROP in gold above it and add a slow orbiting camera for 8 seconds."
(2). Eight commands: `decimate(triangles)`, `resize(meters)`, `scale(factor)`, `rotate(axis, degrees)`,
`color(color)`, `add_text(text, color, place)`, `camera(preset, seconds)`, `export(format)`. Scoring is exact
(a hex colour for "red" counts as a miss).

Probe 1, 8 commands, one turn (expected 8 calls):

| Model | A: native `tools` | B: JSON via `format` (`{"commands":[{"command","args"}]}`) | C: one command per line (`rotate z 90`) |
|---|---|---|---|
| qwen3.5:2b | **8/8**, 0 extra, 1.0-2.8 s | 5/8 exact (7/8 accepting hex colours); merged `scale` into `rotate`'s args | 6/8 exact (8/8 accepting hex); hallucinated `color DROP` |
| hydra:1.0 | **8/8**, 1 extra (`color gold`) | **8/8**, 0 extra | 6/8 exact (`resize 4,` trailing comma; extra colour) |
| bonsai 27B Q2 | 7/8 (left `export` for a later turn), 9.8-15 s | **8/8**, 5.6-8.5 s | **8/8**, 2.1-2.7 s |

Probe 2, the same with **32** commands (24 plausible extras: move, mirror, smooth, subdivide,
merge_by_distance, fill_holes, remesh, apply_transforms, set_origin, add_light, add_shape, metal, roughness,
render_preview, render_turntable, select, join, separate, bevel, extrude, delete, duplicate, background, undo),
5 requests, one turn (13 calls): **hydra:1.0 13/13**, 0 extra; **qwen3.5:2b 4/13**: it made one call per turn
and once a wrong one (`select("DROP")`). Prompt size for 32 short tools: 1,521-1,540 tokens (hydra's template),
2,208-2,227 (qwen3.5's renderer), i.e. roughly 45-65 tokens a tool.

Probe 3, 32 commands **in a loop** (tool results `{"ok": true, "did": name}` fed back, ≤ 6 rounds):
**qwen3.5:2b 13/13**, 0 extra, 3-5 rounds, 1.0-4.7 s per request; one out-of-range value (`smooth strength
10`). So the 2B is fine with a big surface if it gets one call per round and a loop.

Probe 4, **Chimera's own Head path** (optionsPrompt verbatim, flat 9-field schema `triangles, length_m, scale,
turn_deg, color, text, camera, seconds, format`, format = schema, temperature 0): both qwen3.5:2b and hydra:1.0
**missed `triangles: 5000` in P1 and `scale: 0.5` in P2**; qwen3.5:2b filled six unasked options in P3
(`triangles: 1000000`, `length_m: 1000`: the schema maxima) and three in P2; hydra added `seconds`/`format` in
P2 and `color` in P3. One flat schema is a weak fit for multi-step fix requests.

The user's own measurement (`~/Desktop/Mixxer/agent/toolkit/tests/model_check.py:1-12`, 2026-12-05 on FX1): 12
tasks answered as `mixxer` **command lines** from a written guide: qwen3.5:2b 9/12, hydra:1.0 12/12, bonsai
12/12; asked again without the earlier turn, 2, 3 and 2 of 4. Small wording changes in the guide moved single
answers both ways (`MIXXER_IN_CHIMERA.md`, "Tested so far").

Reading: native tools are the most reliable format for the 2B, JSON-with-schema and command lines are fine for
hydra and bonsai, and the Head-options route needs a regex check behind it (the rig Head's `asked()`).

---

## 2. (b) Design lessons for small models (stated or measured in the repo)

1. **Don't let small models write bpy.** Strict pass rates of 12-57% for 4B-27B and 38% for gpt-oss:120b
   (1.5); "about three in four" of 144 crashes in 37 real tasks were "a socket, attribute, enum or keyword that
   this Blender doesn't have" (`app/blender_names.go:3-8`). Pre-made commands are the fix Chimera3D is for.
2. **A small fixed API works.** `tests/blender-machines/kit.py` gives a model only `k.*` building blocks
   ("Use only these helpers. Don't import bpy, and don't make cameras, lights or ground",
   `tests/blender-machines/prompts.py:74`); the kit owns paint, ground, light, camera framing and render (3.8).
3. **Real names, printed by the Blender that runs it**, never remembered ones (names sheet, 3.3). And say what
   to do instead: with the list in front of it a model still spent 8 repairs on attributes that don't exist,
   because "The list says what's real, not what to do instead" (`docs/joint-task-oct31.md:202-204`).
4. **Errors as sentences with the real values and the fix.** `X has no Y. What it does have: a, b, …`
   (`app/hydra_check.go:742-772`, capped at 800 chars); the machine checker names the call and line and the call
   to make: `There's no cab: add one with k.cab.`, `k.block on line 7 (x 1.8 to 3.0, height 0.9 to 1.7) floats:
   the nearest part of the rest is …, 0.42 m away. Make them touch or overlap.`
   (`tests/blender-machines/check.py:120-224`); at most 10 problems, the weightiest first
   (`check.py:21, 226-237`). Engines: `There's no tool called "x" here. The tools are …` (1.6).
5. **Tolerate wrong extras instead of failing.** `k.<block>(**extra)` ignores unknown keywords with a warning
   (`kit.py:108-110`); a call that raises is "left out with a warning, not the whole machine" (`kit.py:59-80`);
   values are coerced (`abs(float(x))`, ranges sorted, `(x, z)` or `(x, y, z)` points); unknown colour →
   warning + default (`kit.py:97-106`).
6. **Clamp, don't reject.** Head options are clamped to min/max (`plugin_chat.go:833-866`); asset sizes to
   0.05-60 m; kinds through synonyms (`assets.go:42-50`). Probe 3 shows why (`smooth strength 10`).
7. **Read near-misses.** Handoff blocks without a fence or label are accepted (5 of 6 small-model replies,
   `worker-model/README.md:299-317`); JSON with text around it is accepted (`extractJSON`); a function's code
   is pulled out even when a small model wraps it in HTML (`tests/blender-machines/batch.py:73-91`); flexible
   ints and bools (1.6). Keep the **exact** form for training data only (`form_ok`).
8. **Flat, closed argument sets.** Enums and numbers with ranges; no nested objects (Head options drop them);
   strings ≤ 200 chars. Probe 1: qwen3.5:2b merged two commands' args when given a free `args` object (B).
9. **Fewer tools per turn, or a loop.** qwen3.5:2b did 8/8 with 8 tools in one turn but one call per turn with
   32; with a loop it finished 13/13 (1.10). hydra:1.0 coped with 32. Tool definitions cost about 45-65 tokens
   each in an 8K window.
10. **Numbers in, numbers out; never ask for rotations or arithmetic.** "a model can use numbers, but can't work
    out a rotation" (`app/runner.go:151-152`; the scene check computes a camera pose for the model); Hydra 1.0
    "doesn't redo arithmetic when it reviews" (`hydra1/README.md:28`). Give named orientations ("face the
    camera", "upright", "front to +Z") and let code do the maths.
11. **Facts before opinions.** Run, measure, then let a model judge (`app/hydra_check.go:1-13`,
    `app/hydra_scene.go:1-20`): crash → error as the next critique; scene measured (camera, objects in frame,
    empty objects, the leftover default cube); then a vision model on a small render; only then the reviewer.
12. **Claim little.** "a false alarm costs repairs that can damage a good scene" (`app/hydra_scene.go:5-12`);
    the look flags a scene only if it's blank or most named things can't be seen (`app/hydra_look.go:7-14`).
13. **Edits, not rewrites**, applied forgivingly, all or nothing (1.4).
14. **Thinking off for tool and option calls**; cap every reply. 5-90 s of thinking for a 10-token answer
    (`plugin_chat.go:778-783`); qwen3:4b-instruct wrote 73,000+ tokens on one case before being stopped; the
    plan gives the worker `num_predict 6144` as a runaway guard (`worker-model/README.md:665-685`); send
    `shift: false` so a reply stops at its window (`app/ollama.go:379-383`).
15. **Keep prompts small.** "The 8K bucket is too small for thinking workers": Gemma 4 ran out at 8,192 tokens in
    14-19% of replies; Qwen3 models shift context and lose the start of the prompt
    (`docs/hydra-worker-plan.md:65-68`).
16. **Fixed bytes for tool definitions within a session** (prompt cache), new tools only appended
    (`app/engine_tools.go:80-84`).
17. **One job per request, one answer object.** Heads: one JSON object on stdout; Mixxer's toolkit: "one JSON
    object with ok, error and often next, a hint. Never write JSON yourself." (`MIXXER_TOOLS.md:5-8`).
18. **Stop rules.** Same fault twice → stop (`hydra_check.go:1004-1012`); best-of-N with "three in a row don't
    improve" (`tests/blender-machines/batch.py:123-141`, 6 tries); 8 repairs a round.
19. **Distrust model-filled options**; check that the words ask for them (rig Head `SAYS`/`asked()`), or parse
    the words deterministically first (Mixxer Head's regex job picker, `app/heads/mixxer/run.py:376-412`:
    strong words count 3, weak 1, ties to a fixed order, no job words → default job).
20. **Name things so routing works.** Head words compete (relevance formula, 1.7); a word only in
    `when_not_to_use` costs 1.5; generic words ("picture") are ignored with a picture. Use the words people type
    in `when_to_use`, and send near misses to other Heads in brackets.
21. **Measure before shipping a prompt.** Chimera keeps eval sets, canaries, parity checks and baselines
    (`helper-model/`, `worker-model/`); the user's Mixxer guide has `tests/model_check.py` for the three local
    models. Chimera3D's guide/tool texts need the same (re-run after any wording change).
22. **No Claude text in training data** (`helper-model/README.md:94-106`). If Chimera3D ever fine-tunes a small
    driver, its data must come from another teacher.
23. **Chimera names what it creates `chimera_…`** (worker rules, turntable objects) and never deletes what it
    didn't create; the contract refuses scene wipes (`deletes_scene`).

---

## 3. (c) What Chimera already does with Blender and 3D assets

### 3.1 Finding, checking and installing Blender

- `findBlender` (`app/tools.go:337-396`): the `blender` on PATH if it says 5.0+ (a Homebrew-style launcher is
  followed to the `.app` binary, `launcherTarget`, `app/runner.go:883-908`); else the **newest** that reports a
  version among `/Applications/Blender*.app` and `~/Applications/Blender*.app` (side-by-side versions),
  `C:\Program Files\Blender Foundation\Blender*\blender.exe`, `/snap/bin`, `/usr/bin`, `/usr/local/bin`,
  `/opt/blender*`, `~/Downloads/blender-*-linux-*`, `~/chimera-tools/blender/blender-*`. Version from the app's
  `Info.plist` `CFBundleShortVersionString`, else `--version` (8 s, cached per binary).
- `blenderOldest = 5.0` (`app/asset_tools_blender.go:36`): older Blenders don't count ("the rig template holds
  Blender 5's animations").
- Install (`app/asset_tools_blender.go:33-58, 137-309`): pins **5.2.5** from
  `https://download.blender.org/release/Blender5.2` with SHA-256 checks; Mac: `.dmg` → `hdiutil attach
  -nobrowse -readonly -noautoopen -noverify` → `ditto` into `~/Applications/Blender.app` (or `Blender 5.2.5.app`
  beside an existing one); Linux/Windows: unpack into `~/chimera-tools/blender/`; then `blender --version` must
  print 5.2.5 (2 min), with missing Linux libraries mapped to Ubuntu packages.
- Never start Blender through a symlink: it crashes (`worker-model/tools/blenders.py:1-3`).

### 3.2 How Chimera runs Blender headless

| Use | Command line | Time limit | Where |
|---|---|---|---|
| Names sheet | `blender -b --factory-startup --python-expr <blenderNamesExpr> --` (no sandbox: fixed text) | 30 s | `app/blender_names.go:72-89` |
| Check a script (long tasks, `--check-result`) | `blender -b --factory-startup --python-exit-code 1 [--python-expr <stopAtRender+crashNames+sceneFacts>] --python script.py [--python-expr <measureScene>] --` | 120 s | `app/runner.go:557-571` |
| Look render | `blender -b --factory-startup --disable-autoexec chimera-look.blend --python-expr <blenderLook> --` | 60 s | `app/runner.go:674-717` |
| Finish a prop | `blender -b --factory-startup --python-exit-code 1 --python asset_finish.py -- job.json` | 10 min | `app/assets_finish.go:80` |
| Turntable / web GLB | `Blender -b --factory-startup --python-exit-code 1 --python turntable.py -- '<json>'` | 30 min / 10 min | `app/turntable.py:4-13`, `app/turntable.go:53`, `app/webglb.go:29` |
| Rig a character (inside the rig Head) | `blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python rig.py -- job.json`, env `BLENDER_USER_RESOURCES=<cache>/blender` | Head's 3,600 s | `app/builtin-heads/rig-transfer/run.py:163-185` |
| Build a rig template | `blender -b --factory-startup --disable-autoexec --python template.py -- hero.json <templates dir>` | — | rig README |
| room-3d assemble | `[BLENDER, "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1", "--python", "blender/assemble_scene.py", "--", job.dir, "--preset", detail, …]` | Head's 7,200 s | `heads/room-3d/pipeline.py:471-474` |
| Machine test renders | `/usr/bin/sandbox-exec -p <profile> BLENDER -b --factory-startup --python-exit-code 1 --python kit.py -- build.py out.png info.json [view]` | 420 s, one retry | `tests/blender-machines/render.py:16-63` |

Conventions in all of them: `-b` (no window), `--factory-startup` (no user add-ons or prefs; the Head maker
notes it turns add-ons off, `MAKE-A-HEAD.md`), `--python-exit-code 1` (a Python error exits 1),
`--disable-autoexec` when a `.blend` is opened, arguments after `--` read as
`sys.argv[sys.argv.index("--") + 1:]`, `bpy.ops.wm.read_factory_settings(use_empty=True)` at the start of a
finishing script, and a line protocol on stdout for progress:

| Script | Lines it prints | Files it writes |
|---|---|---|
| `app/asset_finish.py` | `chimera-asset: <text>` | GLB + `facts.json` |
| `app/turntable.py` | `chimera-turn: imported <s>`, `device <name>`, `info {json}`, `glb <bytes> <s>`, `frame <n> <s>`, `done <s>`, `error <why>` (then `os._exit(3)`) | frames, `poster.webp`, GLB |
| `rig.py` | `PROGRESS <0..1> <message>` | GLB, poses PNG, `result.json` |
| `app/runner.go` preludes | `chimera-check: stopped at the render`, `chimera-check: measuring the scene`, `chimera-check: scene {json}`, `chimera-check: names {json}` | `chimera-look.blend` |
| names sheet | between `chimera-names-start` and `chimera-names-end` | — |
| `tests/blender-machines/kit.py` | — | `info.json` (`ok`, `error`, `warnings` ≤ 12, `shape`, `parts`, `size`) |

Sandbox for scripts (`app/runner.go:1-12, 544-657, 787-875`): macOS `sandbox-exec` (no network, home hidden,
writes only in a throwaway folder, no forking, no other programs, no Apple Events), Linux `bwrap`; never run
unsandboxed ("This computer can't safely sandbox a test run, so it didn't run it."). A `/bin/sh` watchdog kills
the run's process group when Chimera goes away (`runner.go:72-88`). Output kept: the last 4,000 bytes (12,000
with the scene line) and 19,000 of stderr; paths are hidden in what's shown (`hidePaths`). A Blender run that
exits 0 but printed `Error:` is not OK ("Blender reported an error.", `runner.go:640-643`).

**GPU kernel cache and this SSD.** Under the sandbox, Cycles' Metal code "crashes on a cache folder whose path
has a space (an uncaught NSURL exception) or that lies under a folder the sandbox hides, as /Users is"
(`app/turntable.go:139-146`). Chimera therefore caches kernels in `$(getconf DARWIN_USER_CACHE_DIR)/
chimera-blender-kernels` and accepts only plain paths outside `/Users` and `/Volumes` made of `[A-Za-z0-9/._-]`
(`cacheSafe`, `turntable.go:168-185`); it also sets `prefs.kernel_optimization_level = 'OFF'` on Metal ("Blender
5.2.2 aborts" on scene-specialised kernels in the sandbox, `app/turntable.py:336-340`,
`tests/blender-machines/kit.py:741`). `/Volumes/Extreme SSD/Chimera3D_SSD` has a space and is under
`/Volumes`: **don't put Blender's GPU kernel cache there** (it's small anyway); renders and big outputs are fine
outside a sandbox.

### 3.3 The scripts Chimera runs around a model's Blender script (`app/runner.go`)

- `blenderNamesExpr` (`app/blender_names.go:29-66`): prints, from the Blender that will run the result: the
  enabled input socket names of `ShaderNodeBsdfPrincipled, Emission, BsdfGlass, TexNoise, TexVoronoi, TexBrick,
  TexWave, Bump, Mapping, Mix, MapRange`; the real enum values of `scene.render.engine`,
  `image_settings.file_format`, `image_settings.color_mode`, `TRACK_TO` `track_axis`/`up_axis` (read by
  setting `"?"` and parsing the `TypeError`); light properties shared and per type; the keywords of
  `bpy.ops.mesh.primitive_{cube,uv_sphere,cylinder,cone,plane,torus}_add` and
  `bmesh.ops.create_{uvsphere,icosphere,cone,cube,grid,circle}`. Added to Blender steps' prompts as "The exact
  names in the Blender this will run on, printed by that Blender. Use these, not ones you remember from other
  versions:" (`blender_names.go:110-119`). About 800 tokens a step. `chimera --blender-names` prints it.
- `blenderStopAtRender` (`runner.go:94-107`): a persistent `render_init` handler that measures the scene and
  `os._exit(0)` at the first render ("a check is about whether the script runs, and a render can take hours").
- `blenderSceneFacts` (`runner.go:148-349`): JSON after the script: camera (`name, at, ahead, lens, type,
  clip`), `filled` (share of a 64×36 ray grid that hits something), per object `name, at, size, frame, hits,
  cut`, counts `total, seen, out, cut, cameras`, `cube` (the untouched default cube), `empty`/`blank` objects,
  `animated`, `unseen` (volumes, point clouds…), `shown`/`hidden` name words, `span`, and a suggested camera
  `pose` (`at`, `rotation` XYZ Euler, `sees`) computed by rays. Object list ≤ 2,200 bytes. Also saves
  `chimera-look.blend` for the look render.
- `blenderCrashNames` (`runner.go:359-540`): on a crash on a wrong Blender name, prints the real attributes,
  collection keys or operator/bmesh keywords nearby (difflib), deny-by-default so it never runs the script's own
  code.
- `blenderLook` (`runner.go:118-134`): renders the saved scene from its camera: Cycles CPU, 16 samples, no
  adaptive sampling, no denoising, `time_limit 20`, 512 px on the longest side, PNG RGB.

### 3.4 Finishing a 3D prop: `app/asset_finish.py` (run by `app/assets_finish.go`)

Job JSON (`asset_finish.py:7-10`, `assets_finish.go:32-43`): `{"mesh": "...glb", "photo": "...png" (RGBA
cut-out), "kind": "weapon"|"vehicle"|"object", "size": metres (longest side), "facing": "right"|"left"|"up",
"grip": [u, v] or null, "triangles": max, "texture": pixels, "out": "...glb", "facts": "...json"}`. Defaults:
`triangles` 8,000 (weapon 8,000, vehicle 15,000, object 8,000: `assetTriangles`, `assets_finish.go:30`),
`texture` 1,024; 10 min; GLB ≤ 60 MB and must start with `glTF`.

Steps (`asset_finish.py:426-461`):
1. `load_mesh`: `import_scene.gltf`, keep meshes with faces, unparent keeping world matrices, delete the rest,
   `object.join`, `transform_apply(location, rotation, scale)`, rename `asset`.
2. `align`: a weapon's or vehicle's length onto X; find the view the photo was taken from by matching outlines
   (IoU on a 128-wide grid, 200,000 surface samples, coarse then ±8°/±4° fine search).
3. `thin`: one `DECIMATE` modifier, `ratio = most / tris`, applied with `object.modifier_apply`.
4. `unwrap`: remove UV maps, new `UVMap`, `uv.smart_project(angle_limit=radians(66), island_margin=0.004)`.
5. `paint`: project the photo's 8-px block colours (quantile 0.4) onto the faces it saw (mirrored for the far
   side of weapons/vehicles, turned half round for boxy things), spread colours over unseen parts (≤ 4,000
   passes, then 16 smoothing passes), bake `EMIT` with Cycles CPU, 4 samples, margin 8, into a
   `texture`×`texture` image; final material Principled, Metallic 0, Roughness 0.7, image into Base Color.
6. `place`: scale so the longest side is `size`; pivot = middle of the base (a weapon: its grip if found, else
   its centre); a weapon's or vehicle's front to **−Y** (glTF **+Z**), an object keeps the side the photo saw to
   −Y.
7. `export`: `export_scene.gltf(filepath, export_format="GLB", use_selection=True, export_yup=True,
   export_animations=False, export_image_format="WEBP", export_image_quality=88)`, falling back to JPEG 90 on a
   `TypeError`.
8. `facts.json`: `{"size": [x, y(up), z] as three.js sees it, "triangles", "grip", "turned", "outline" (IoU),
   "painted" (share)}`.

### 3.5 Rigging: `app/builtin-heads/rig-transfer/` (Head "Rigging and animations", v0.2.1)

Picture of a character standing like the template → Hunyuan3D bare shape → `rig.py` in Blender: thin to
**40,000** triangles (`MOST`), unwrap (66°, 0.004), smooth, place where the template stands, copy skin weights
from the template body (4 per vertex), paint from the picture (2,048 px, EMIT bake), export GLB with
`export_animation_mode="NLA_TRACKS"`, `export_skins=True`, JPEG 90; render a 6-pose sheet (Cycles CPU 16
samples, ortho camera, 3 suns, `view_transform "Standard"`). Template `open-male` (CC0, Quaternius) with 20
animations at 24 fps (`open-male.json`). Options `template`, `seed`, `octree_resolution` (128-512). Produces
`image/png`, `text/html` (three.js viewer), `model/gltf-binary`.

### 3.6 Turntables and web GLBs: `app/turntable.py`, `app/turntable.go`, `app/webglb.go`

- Import dispatcher (`turntable.py:43-93`): `.obj` → `wm.obj_import(filepath, forward_axis='NEGATIVE_Z',
  up_axis='Y')` (legacy `import_scene.obj` as fallback), `.glb/.gltf` → `import_scene.gltf`, `.fbx` →
  `import_scene.fbx`, `.stl` → `wm.stl_import`, `.ply` → `wm.ply_import`; add-ons enabled on demand; errors
  cleaned to one line ("Blender couldn't read it: …").
- Web GLB (`turntable.py:96-132`; `webglb.go:1-12`): OBJ/STL/PLY parts get rotation and scale applied into their
  data; `export_scene.gltf(export_format='GLB', export_apply=True, export_draco_mesh_compression_enable=True,
  export_draco_mesh_compression_level=6, export_image_format='WEBP', export_image_quality=85)`, retried without
  quality, then without format. Measured: a 15 MB OBJ → 1 MB GLB, 82 MB → 2.7 MB. Saved as `<name>-web.glb` with
  `.<name>-web.glb.json` recording the source hash (made again only when bytes change).
- Turntable (`turntable.go:46-57`, `turntable.py:134-385`): 72 frames (5°), 800 px, 48 samples, first frame
  turned 45°; model normalised to size 2 on a spin empty at its footprint centre; camera 70 mm lens / 36 mm
  sensor at 14° elevation, distance bisected so the whole spin fills ≤ 90% of the frame; 4 area lights (key
  `(-1.6s,-1.4s,2.2s)` size 2.2s energy 170s², fill `(1.8s,-1.2s,0.9s)` 2.5s 55s², rims 140s² and 110s²), world
  0.05 grey at 0.35, shadow-catcher floor; untextured parts get grey or their colour attribute; OBJ materials
  with roughness > 0.6 set to 0.42; Cycles GPU (METAL, OPTIX, CUDA, HIP, ONEAPI in that order) else CPU,
  denoise, 6 bounces, persistent data, transparent film, WebP 80 (poster 88) else PNG; AgX "Medium High
  Contrast" (Filmic fallback). One turntable at a time per computer.

### 3.7 room-3d Head: photo → scene, MoGe-2 depth, and the decimation tool

`heads/room-3d/` (Head "3D scene from a photo", v0.2.5, needs ComfyUI with MoGe-2, FLUX.2 klein, Pixal3D,
TRELLIS.2, Z-Image; Ollama vision model `qwen3.5:9b` else `qwen3.8:27b`; Blender 5.x). Relevant to part 2:

- **Depth** (`workflows/depth_api.json`): ComfyUI `LoadMoGeModel(moge_2_vitl_normal_fp16.safetensors)` →
  `MoGeInference(resolution_level 9, fov_x_degrees 0, force_projection true, apply_mask true, refine_steps 0)` →
  `MoGePointMapToMesh(decimation 2, discontinuity_threshold 0.04, texture true)` → `SaveGLB` (the photo as a 3D
  surface in metres, camera at the origin, UVs = pixels), plus `MoGeGeometryToFOV` horizontal/vertical and a
  coloured depth picture. 4 s on the Studio. `blender/assemble_scene.py` reads that GLB (`load_depth`), RANSAC
  planes (`ransac_plane`), floor/walls/ground, and fits objects to the measured depth.
- The Head talks to Ollama itself with a schema: `{"model", "stream": false, "think": false, "keep_alive": 0,
  "format": schema, ...}` (`pipeline.py:130-133`), `"network": "localhost"`.
- **`blender/reduce_polys.py`** (Blender 4.2-5.x), the best existing decimator, reusable as is:
  - CLI: `blender -b -P reduce_polys.py -- <src> <dst> [--tris N] [--preset low|mid|high] [--planar DEG]
    [--lods N] [--texture N] [--bake]`; src GLB/glTF/FBX/OBJ (or a folder), dst GLB (`reduce_polys.py:1-40,
    350+`).
  - Budget (`reduce_polys.py:48-68`): `tris = clamp(per_m × longest_side_m, lo, hi)` with
    `PRESETS = {"low": (2000, 300, 6000), "mid": (4000, 500, 12000), "high": (10000, 1500, 40000)}`; an object's
    `max_tris` custom property wins.
  - `reduce_object` (`:176-195`): weld (`remove_doubles`, dist = max(1e-7, 1e-5 × size); custom normals
    cleared) → planar dissolve (`DECIMATE` `DISSOLVE`, angle 1.5°, delimit UV/MATERIAL/SEAM/SHARP, no boundary
    dissolve) + `TRIANGULATE` BEAUTY → collapse (`DECIMATE` `COLLAPSE`, ratio = max(0.0005, target/n),
    triangulate, up to 3 passes until ≤ 1.03 × target) → smooth shading with edges over 40° sharp. Modifiers are
    applied **without operators** (`bpy.data.meshes.new_from_object` on the evaluated object), so it works in
    background mode in any context. Writes `tris_before`/`tris_after` custom props.
  - LODs `name_LOD1..` at ×0.5 per level (min 100 tris), texture shrink with `img.scale` + `pack`, and a bake mode
    (fresh smart-project UVs 66°/0.003, bake DIFFUSE colour + NORMAL selected-to-active, cage 2% of size, 8
    samples, GPU OPTIX→CUDA→HIP→METAL→ONEAPI).
  - Prints `reduce_polys: <file> <obj>: A -> B triangles (P% fewer)` and `reduce_polys: wrote <dst> in S s (M MB)`.

### 3.8 The quantized-API precedent: `tests/blender-machines/`

A model writes only `def build(k): ...` using a fixed kit; Chimera renders it in a sandbox, measures its shape,
and sends problems back to the same chat (`batch.py`).

- Conventions (`kit.py:84`): metres; the machine stands on z = 0, faces **+X**, width along Y, Z up. (Note: the
  asset pipeline uses front = −Y in Blender / +Z in glTF; Chimera3D should pick the asset convention, because its
  outputs go to three.js and Mixxer.)
- The API list the model sees, verbatim (`tests/blender-machines/prompts.py:42-56`):
  ```text
  Building blocks (use these for the machine's parts):
    k.wheels(x, radius, width, spread)  # a left and a right wheel with their axle, standing on the ground; x = where along the machine; spread = distance between the two wheel centres
    k.tracks(length, height, width, spread, x=0)  # two crawler tracks standing on the ground, joined by a frame; their tops are at z = height
    k.block(x0, x1, z0, z1, width, color=k.ORANGE, y=0)  # a solid from x0 to x1 and from height z0 to z1: frames, hoods, engine decks, counterweights
    k.cab(x0, x1, z0, height, width, y=0, open=False)  # a cab with windows, its floor at z0 (open=True: posts and a roof only)
    k.arm(points=[(x, z), ...], y=0, width=0.22, height=0.3)  # a jointed boom through these side-view points, with pins; returns the last point
    ...
  Plain shapes for details: k.box(size, at, color, tilt), k.beam(start, end, width, height, color), k.cylinder(start, end, radius, color), k.shape(points=[(x, z), ...], y, width, color).
  ```
  plus colours `k.ORANGE, k.DARK, k.BLACK, k.STEEL, k.GLASS`, real proportions, a spec sheet, a build order and
  one worked example of a different machine (`example.py`, 21 lines).
- Robustness (`kit.py:59-134`): `@part` records each top-level call (name, line in build.py, objects, facts);
  `ValueError/TypeError/ZeroDivisionError/IndexError/KeyError` inside a call → `k.<name> on line N left out:
  <error>`; `**extra` → `k.<name>: ignored a, b`; > 3,000 objects → error; `build.py` is `exec`'d with only
  `math` and `k` in scope (`kit.py:753-788`).
- Shape facts (`kit.py:600-693`): parts that touch (≤ 0.06 m, BVH overlap or containment) are grouped; floating
  groups get the nearest part and gap; bounds per part.
- Studio (`kit.py:696-750`): lifts the machine to the ground, frames it (65 mm lens, az 36°, el 13°, fills 88% ×
  86%), Cycles Metal GPU, 96 samples, denoise, 1280×832, AgX.
- Check (`check.py`): weighted problems (`missing 4, floating 3, facing 3, warning 2, wheels 2, buried 2, spec 2,
  size 1, ground 1`), score = sum (lower is better), feedback = top 10 as a bulleted list + "Keep what's right
  and fix these. Send the whole def build(k): again in one ```python block." (`check.py:226-237`).
- Loop (`batch.py:123-150`): up to 6 tries (`TRIES = 6`), stop at score 0 or after 3 tries without improvement;
  a crash goes back as `Running that in Blender failed: …This is Blender Python, not a web page. Fix it and send
  the whole def build(k): again in one ```python block, using only the helpers listed.`; default model
  `qwen3.5:9b`.

### 3.9 3D facts without Blender: `app/attach_facts.go`

Go parses attached models for text-only models (`attach_facts.go:31-48`): glTF/GLB (JSON chunk; node tree with
matrices; per-mesh boxes; triangle counts; joints; parts with sizes and parents, `gltfFacts`, `:943-1210`), OBJ
(`objFacts`, `:1527+`, with MTL maps), STL (binary/ascii, `:1737+`), PLY header (vertex and face counts, ascii or
binary, `:1800-1826`). Parts lists: numbered runs collapsed ("`leg_0` to `leg_3`"), biggest first, ≤ 40 entries
(`partsMax`, `:1209`), each with size and parent (`partsWords`, `:1390-1471`). A Chimera3D `inspect` command can
copy this compact style.

### 3.10 The game-asset pipeline (`app/assets*.go`)

`assets_make.go:20-120`: Chimera finds, across the network, computers with a picture Head (`task_kinds` or caps
`image-generation`, produces `image/png`), a mesh Head (`produces model/gltf-binary`, accepts images, kinds
`mesh-generation`, `image-to-3d`, `mesh-gen`, `mesh`, `3d`, `3d-generation`, `image-to-mesh`: `meshHead`,
`:75-87`) and the local rig Head; draws each asset with fixed prompt words (`assetPicture`, `assets.go:329-361`,
e.g. weapons "Side profile view of …, photographed exactly from the side, lying horizontal, the tip or muzzle
pointing to the right."), cuts it out by colour (`assets_cut.go`), meshes it on a 3D Head, and finishes it in
Blender on the asking computer (`finishProp`). Results go to `characters/<name>.glb` or `assets/<name>.glb|png`
and the shelf (`shelf.go`). Orientation promised to the model: characters face +Z, weapons point +Z with the grip
at the origin, vehicles and objects face +Z standing on y = 0, +Y up (`assets.go:385-423`).

**Watch out:** a Chimera3D splat/point-cloud Head that produces `model/gltf-binary`, accepts images and uses one
of those mesh kinds would be picked by this pipeline as a game-prop mesh maker. Give it distinct `task_kinds`.

### 3.11 What to reuse

| Need in Chimera3D | Reuse |
|---|---|
| Decimate | `heads/room-3d/blender/reduce_polys.py` whole (budget presets, LODs, texture shrink, bake). Simpler: `asset_finish.py thin()` |
| Import any of OBJ/GLB/glTF/FBX/STL/PLY | `turntable.py` dispatcher (with the OBJ axes) |
| Smallest GLB | `turntable.py` web-GLB export (Draco 6 + WebP 85, fallbacks); keep a plain GLB for Chimera's chat viewer |
| Size, pivot, facing, apply transforms | `asset_finish.py place()` and `load_mesh()` |
| Unwrap + bake colour | `asset_finish.py unwrap()/paint()`, `reduce_polys.bake_reduce()` |
| Preview render | `runner.go blenderLook` (512 px CPU) or `turntable.py` studio (lights, camera fit, AgX) |
| Verification facts | `runner.go blenderSceneFacts` (camera, framing, empties, default cube, pose suggestion) and `kit.py shape_facts` |
| Real names for anything model-written | `blender_names.go blenderNamesExpr` |
| Depth from a photo | room-3d `depth_api.json` (MoGe-2 via ComfyUI) and `assemble_scene.load_depth/ransac_plane` |
| Inspect without Blender | `attach_facts.go` (glTF/OBJ/STL/PLY facts, parts list style) |
| Finding Blender | `tools.go findBlender` rules; `CHIMERA_BLENDER` inside a Head |
| Head skeleton | `heads/TEMPLATE/`, rig Head's `asked()`, Mixxer Head's regex job picker and toolkit runner |

---

## 4. (d) Where Chimera3D should plug in

### 4.1 The options

| Route | Who can use it | Needs Chimera Go changes? | Fit |
|---|---|---|---|
| **Head(s)** | every computer in the pool, from any chat (words or a picture); also `chimera --plugin-test` and `POST /api/heads/{id}/try` locally | No | **Yes.** The only door to outside programs today. One request → one run → files back. |
| **Chimera3D's own CLI + agent loop** | local agents on any Mac, Chimera or not | No | **Yes.** Native tools work on all three local models (1.10); free to use the SSD; no sandbox limits. |
| **Skill** | Ollama chats (by `/name` in 1.1.0), engines via `read_skill` | No | Docs only: "they teach, they can't act". Useful for the words people use and for showing results on pages. |
| **Tool Heads** (user's option B: `tools` in `plugin.json` + a chat tool loop: native Ollama tools, a ```` ```chimera-tool ```` block for the rest, own trigger, round limit) | Ollama chats in the pool | Yes (~600-900 lines of Go, per `MIXXER_IN_CHIMERA.md`) | **Later.** Design Chimera3D so its commands drop straight in. |
| Engine tool set 7 | engine chats (big models outside Ollama), owner only | Yes (append-only set) | No: doesn't reach the user's small models. Engines can already run Chimera3D scripts with `run_script` (Blender, 2 min, sandbox). |
| Hydra long-task Blender steps | long tasks | Prompts (worker contract freezes once trained) | No: workers write bpy, the thing that fails. |
| New fenced block (` ```chimera-3d `) | Ollama chats with a skill | Yes (like `assets_reply.go`) | Possible later, but option B supersedes it. |
| "Asset tools" in Chimera's own sense: a one-click install on Models → Browse → Picture and 3D tools (`assetToolSpec`/`assetToolSpecs`, `app/asset_tools.go:121-139`: `{ID, Name, What, Head, License, From, SizeGB, Deps, Anywhere}`; Heads carried in `app/builtin-heads/` and put in place by the install) | anyone installing Chimera | Yes (embed the Head, add a spec and an installer) | **Later**, once the points Head and its depth model are stable: the way the rig Head, Hunyuan3D and Blender install today. |
| The game-asset pipeline (`make_assets` for engines, ` ```chimera-assets ` for Ollama chats, `assets_make.go`) | game skills | Yes (new kinds) | No for now: it makes game props from words; Chimera3D's job is fixing models. Keep the points Head out of it (3.10). |

### 4.2 Recommendation

1. **One command registry is the source of truth.** Each command: `name` (verb_noun, snake_case), one-line
   description (people's words), flat args (number with min/max and default, enum, short string, bool),
   what it returns (facts), and its Blender implementation. From it generate:
   - Ollama/OpenAI tool schemas (`{"type":"function","function":{name, description, parameters}}`) for
     Chimera3D's own loop now and Tool Heads later;
   - a CLI, `c3d <command> <args> [--flags]`, printing **one JSON object** `{"ok", "error", "next", ...facts}`
     with exit codes 0 done / 1 failed / 2 bad command line / 3 Blender not found / 130 stopped, matching the
     user's `mixxer` toolkit (`MIXXER_TOOLS.md:1-8`) so local agents learn one style;
   - a guide in the `MIXXER_TOOLS.md` shape ("I want … | Run" tables, Rules, One call does it, Step by step);
   - a flat `options` schema for the Head (a few fields only, 4.4);
   - optionally the fence grammar for a later ` ```chimera-tool ` fallback.
2. **Chimera3D's own agent loop** (outside Chimera): Ollama `/api/chat` with `tools`, `think: false`,
   `temperature: 0`, a reply cap (`num_predict` ≈ 512-1024), `num_ctx` 8192 by default; at most about 12-16
   tools visible per turn (group by the project's state: "import/inspect", "fix mesh", "look", "camera/motion",
   "export"), or the full set with one call per round; a round limit (8-12); each result fed back as short JSON
   facts (triangles, size in metres, bbox, materials, file size) plus `next`; stop on the same error twice;
   verify after each op from facts, and with a 512 px look render only at the end. Driver order on this Mac:
   qwen3.5:2b (fast, best with native tools) or hydra:1.0 (best with 32 tools; but it is a LoRA trained for
   three jobs, temperature 0.7 by default, replies capped at 4,096 tokens, and Chimera itself never uses it for
   tools), bonsai 27B Q2 for hard cases (slow: 6-15 s a call).
3. **Head A: photo → points/splats** (part 2). `accepts` image types; `produces` `["model/ply",
   "model/gltf-binary", "image/png"]`; `"gpu": true`; distinct `task_kinds` such as `["point-cloud",
   "gaussian-splat", "depth-mesh"]` (not `mesh-generation`/`3d`/`mesh`/`image-to-3d`, see 3.10); options e.g.
   `{"mode": enum points|splats|depth_mesh, "detail": enum low|mid|high, "max_mb": number 1-30, "format": enum
   ply|glb, "seed": integer}`; outputs ≤ 32 MB each (64 MB a step): pick point counts so the file fits, as the
   Mixxer Head's `shrink()` does; a PNG preview because the chat can't show PLY or Draco GLB; progress every
   ≤ 20 s. If the depth model runs in ComfyUI or Ollama on the same Mac, `"network": "local-ports"` with its
   port(s).
4. **Head B: `chimera3d` (fix/refine/render)**, words-driven: a chat can't attach a GLB to a Head, so follow the
   Mixxer Head's song pattern: a `model-folders.txt` beside `run.py` (e.g. the SSD exchange folder), models
   named in the words ("decimate rocket to 5000 triangles"), folders listed in the probe's `sandbox.read`
   (read-only). Parse the words deterministically first (regex job picker), then optionally run Chimera3D's
   own small-model loop inside the Head via Ollama on `"local_ports": [11434]`; if `options` are used, filter
   them with a "did the words ask for this?" check like the rig Head. `"lend": false` by default (it reads the
   owner's folders). Return the smallest GLB the request allows plus a plain (non-Draco) GLB or PNG for the chat.
5. **Skill (optional)**: `app/skills/chimera3d/SKILL.md` style (header `name`, `description` ≤ 1,024 chars,
   `metadata.keywords`), notes only (no HTML template → check status "none", still offered). Content: the
   guide, for engines and `/chimera3d` chats.
6. **Later, in Chimera** (with the user's option B): `tools` in `plugin.json`, a chat tool loop with native
   Ollama tools; accept `model/*` attachments for Heads that list them (`decodeChatImage`); let a Head's GLB be
   "the model above" for follow-ups; a pipeline like `assets_make.go` that chains picture Head → points Head →
   Chimera3D Head → Mixxer across computers. The Mixxer Head today accepts only audio and words, so it can't take
   a GLB yet.

### 4.3 Conventions to keep for compatibility

- Blender ≥ 5.0 (Chimera's rule), target 5.2.x (this Mac 5.2.2; Chimera installs 5.2.5); find it the way
  `findBlender` does; inside a Head use `CHIMERA_BLENDER` and list Blender's `.app` in `sandbox.read` (the rig
  Head's `blender_home`).
- Headless flags: `-b --factory-startup --python-exit-code 1 [--disable-autoexec] --python <script> -- <job>`.
- Orientation of exported models: Blender front −Y, Z up → glTF front +Z, Y up (`export_yup=True`); sizes in
  metres; objects stand on the ground at the origin (asset pipeline).
- Created objects `chimera_…` (or `c3d_…`), never delete what the command didn't create, apply modifiers without
  operators when possible.
- Progress: one marker-prefixed line protocol, e.g. `c3d: {"event":"progress","fraction":0.4,"message":"…"}`,
  and one result JSON (or file) at the end.
- File types: GLB first (single file; `model/gltf-binary`), PLY for points/splats (`model/ply`), OBJ only when
  asked (it needs MTL and textures beside it, which the asker drops unless `produces` lists them).

### 4.4 Draft manifests (to adapt; options deliberately few and flat)

```json
{
  "chimera_plugin": 1,
  "id": "chimera3d-points",
  "name": "Point cloud and splats from a photo",
  "version": "0.1.0",
  "summary": "Turns one photo into a 3D point cloud, Gaussian splats or a depth mesh (PLY or GLB) with a preview picture, small enough to send on.",
  "when_to_use": "Someone attaches a photo or render and asks for a point cloud, points, splats, Gaussian splats, a depth map or depth mesh, or a 3D version of the picture for a music visualizer.",
  "when_not_to_use": "A clean 3D model of one object (a 3D model Head does those), rigging, new pictures, questions about a picture.",
  "tags": ["point cloud", "points", "splat", "splats", "gaussian", "depth", "ply", "visualizer"],
  "task_kinds": ["point-cloud", "gaussian-splat", "depth-mesh"],
  "accepts": ["image/png", "image/jpeg", "image/webp"],
  "produces": ["model/ply", "model/gltf-binary", "image/png"],
  "entry": "run.py", "interpreter": "python3", "gpu": true, "timeout_s": 1800,
  "options": {"type": "object", "properties": {
    "mode": {"type": "string", "enum": ["points", "splats", "depth_mesh"], "description": "what to make, only when named"},
    "detail": {"type": "string", "enum": ["low", "mid", "high"], "description": "how many points"},
    "max_mb": {"type": "number", "minimum": 1, "maximum": 30, "description": "largest file size in MB, only when given"},
    "format": {"type": "string", "enum": ["ply", "glb"], "description": "the file type, only when named"},
    "seed": {"type": "integer", "minimum": 0, "maximum": 2147483647, "description": "a fixed seed to repeat a result"}}}
}
```
For the words-driven fix Head, prefer no `options` and parse the request in `run.py`: model-filled options miss
steps and invent values (probe 4). Speed is no longer the reason: under 0.10.0 option reading "costs the gate
about 90 s of option reading per request on FX1" (`MIXXER_IN_CHIMERA.md`), but 1.1.0 turns thinking off for it
(2-3 s for qwen3.5:9b on FX4, `app/plugin_chat.go:778-783`; about 1 s for qwen3.5:2b in probe 4).

### 4.5 The SSD under Chimera's sandbox

- Outside Chimera (Chimera3D's own CLI/loop): put projects, caches and renders on `/Volumes/Extreme
  SSD/Chimera3D_SSD`, but write few, large files (exFAT 1 MB clusters: frames as one video or one archive) and
  delete the `._*` files macOS adds; keep Blender's GPU kernel cache in `DARWIN_USER_CACHE_DIR` (3.2).
- Inside a Head: writes go only to the run folder and `CHIMERA_CACHE` (both in Chimera's data folder on the
  internal disk) and the temp folders; the SSD is readable only through folders named in the probe's
  `sandbox.read`. Keep Head outputs small and prune the cache (the Mixxer Head's `prune()`). A symlink from
  `<data>/plugin-cache/<id>` to the SSD should be allowed for writes because the sandbox adds symlink-resolved
  paths (`existingPaths`, `plugins.go:893-918`), but that is **untested**, and Blender's Metal cache must still
  not live behind it.

---

## 5. (e) License

- **The Chimera repo has no LICENSE file** (none at the root or under `app/`, `heads/`, `docs/`; the single
  commit has none) and its README states no licence. By default that means all rights reserved; the repo
  belongs to the user (`github.com/wo1fs-1fx/chimera`), so reusing its code in Chimera3D is the user's own
  decision. Recommendation: add a LICENSE to Chimera, and give Chimera3D a compatible one.
- Licences of parts, as the repo states them:

| Part | Licence | Where stated |
|---|---|---|
| Hydra 1.0 (`hydra:1.0`) | Apache License 2.0 (`LICENSE-hydra-1.0.txt` on the v0.7.0 release) | `docs/guide.md:274`; `ollama show hydra:1.0` |
| Base models (Qwen3-4B-Instruct-2507, Qwen3.5 0.8-9B, Qwen3.8 27B, gpt-oss-120b teacher) | Apache-2.0 | `helper-model/README.md:108-117` |
| Archivo font (UI) | SIL OFL | `app/web/fonts/Archivo-OFL.txt`, `app/README.md:38` |
| Rig template `open-male` (Quaternius) | CC0 1.0 | `app/builtin-heads/rig-transfer/templates/open-male/LICENSE.txt` |
| Blender | GNU GPL | `app/asset_tools_blender.go:58` |
| Z-Image Turbo | Apache-2.0 | `app/asset_tools.go:132` |
| Hunyuan3D 2.1 | Tencent community licence; excludes the EU, the UK and South Korea, outputs included | `app/asset_tools.go:135`, `heads/README.md:108` |
| Mixxer (separate repo) | GPL-3.0 | `refs/Mixxer/LICENSE` |

- Two consequences: code ported from Mixxer (camera presets) brings GPL-3.0 with it; and a Blender add-on or
  extension imports `bpy`, so it must be GPL-compatible (the extension manifest has a `license` field such as
  `SPDX:GPL-3.0-or-later`; confirm with the Blender-extension research).

---

## Appendix A. Verbatim texts worth copying

Heads README, the entry script's contract table (`heads/README.md:148-159`):
```text
| stdin | one JSON object: {"image": {"name", "data_base64"}, "options": {…}, "request": "the words", "return": "files"} — image is absent for a words-only request |
| argv[1] / CHIMERA_OUT | the output folder; write results there |
| CHIMERA_PORT | with network: a free port on this computer for this run alone, for a server the Head starts |
| stdout | the last JSON line: {"ok": true, "summary": "…", "files": [{"path": "a.png"}]} or {"ok": false, "error": "…", "retryable": true} |
| stderr | progress, one JSON line each: {"event": "progress", "fraction": 0.4, "message": "…"} (send one at least every 20 s during long work) |
| exit | 0 done, 1 failed, 2 bad input, 3 not installed on this computer |
| --probe | print {"have": true, "caps": [...], "missing": [...], "sandbox": {"read": [absolute folders it needs]}} |
| CHIMERA_CACHE | a folder kept between runs (models, analyses) |
```

The scene critique and crash critique openings (`app/hydra_check.go:939-987`):
```text
Running the script in Blender 5.2.2 (blender -b --factory-startup --python script.py: a fresh scene with only the default cube, camera and light, and no add-ons) stopped it at line 12:
    <the line>
<the exception>
Fix this so the whole script runs from start to finish without an error. Running stops at the first error, so also check the rest of the script against Blender 5.2.2's Python API, and keep the parts that already work as they are.
<names line, e.g. bsdf.inputs has no "Specular". What it does have: "Specular IOR Level", "Specular Tint", …>
```
```text
The script ran to the end in Blender 5.2.2, but measuring the scene it built found: <error>
<measurements>
Fix this and keep the parts that already work as they are.
```

Picture check (`app/hydra_look.go:35-39`):
```text
system: You check a rendered picture against what was asked for. Judge only what is visible in the picture. A rough, low-poly or oddly coloured shape still counts if you can tell what it is.
user: The request was: "<goal>" ... List the main physical objects the request names ... and for each say whether it can be seen in the picture. ... Also say whether the picture shows nothing useful (blank) ...
format: {"type":"object","properties":{"things":{"type":"array","items":{"type":"object","properties":{"name":{"type":"string"},"visible":{"type":"boolean"}},"required":["name","visible"]}},"blank":{"type":"boolean"}},"required":["things","blank"]}
```

Mixxer toolkit rules (the user's agent-facing style, `MIXXER_TOOLS.md:5-21`, abridged): one command, `mixxer`;
"You write only the command line; mixxer prints the answer (one JSON object with ok, error and often next, a
hint). Never write JSON yourself."; exit 0/1/2/3/130; "Do only what was asked: no extra settings, effects or
camera moves."; "Never run a command with <...> still in it."; "One command at a time. Read ok, error and next
before the next one."

## Appendix B. Probe files

`/Users/fxfx/Desktop/Chimera3D/docs/research/probes/chimera-agents/`: `probe.py` (8 tools, formats A/B/C),
`probe2.py` (32 tools, one turn), `probe3.py` (32 tools, loop), `probe4.py` (Chimera's Head-options path);
results `results_small.json` (qwen3.5:2b and hydra:1.0, probe 1), `results_bonsai.json`, `results32.json`,
`results_loop.json` (probe 4 printed only; numbers in 1.10). Run with `python3 -I probeN.py [model …]` while
Ollama runs; each unloads its model at the end (`keep_alive 0s`).

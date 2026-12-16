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
      transform.py         move rotate scale size fit center ground upaxis face apply unrig duplicate delete rename
                           hide show join separate array (turn pivot: default_pivot; parts on parts: stand_on,
                           held_by, inside_of)
      edit.py              merge normals smooth subdivide fill-holes clean solidify cut noise mirror
      decimate.py          decimate lowpoly (the QEM / clustering backends live in chimera3d/simplify.py)
      primitives.py        add <shape> (onto_base: --onto obj|all|floor|a list, shared with move --onto)
      text3d.py            text
      material.py          color material gradient texture world
      light.py             light lights
      camera.py            camera cammove campresets camexport camclear
      points.py            downsample denoise crop sample pointsize points-to-mesh splat-tune to-points
      render_ops.py        render views turntable animate
      recipes.py           recipe recipes   (recipes themselves live in chimera3d/recipes/)
      ask.py               ask <words> [--dry]: plain words -> c3d lines (words.py), then runs them
      agent_ops.py         agent <request> [--model hydra:1.0]
      rig_ops.py           bones bone weights straighten (a kept skeleton's bones and skin weights, by hand: the
                           Studio's Rig section; never offered to the agent's models, agent.HAND_GROUPS)
    geom.py, text.py, mesh_utils.py, simplify.py   helpers owned by the modules above
    rig.py                 kept skeletons (Rigs, below): the blob, inverse skinning, export plan, the check around
                           every command (before/after), unrig/join/duplicate rules
    rig_edit.py            a kept skeleton edited by hand (Rigs, below): the Rig tools' view of it, bone turns and
                           moves, straighten, skin weights (paint, smooth, give, mirror, bone heat)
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
   A command that writes files lists every one in `files` (export, save and recipe also in `data['files']`;
   export's `data['names']`: {object: node name} where a written glTF calls an object something else): check
   those, not the wording (`exported crate: glb 503.8 KB` names a target only when one was asked for).
   `agent` (ops/agent_ops.py) gives `files` (every file its steps wrote) and `data`: `model`, `answer`, `stop` (why
   it stopped: `answered`, `step limit (12)` ...), `turns`, `seconds`, `prompt_tokens`, `missing` (the files the
   request names that the run did not write) and `steps`, each `{tool, line, ok, message, auto}` (`auto`: a step the
   loop ran itself, the export of a file the request names after the model answered twice without it).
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
* **A colour replaces an image texture** (ops/material.py): `color`, `material` with a colour, the looks
  with a colour of their own (chrome, gold) and `gradient` take it off and say so; `--keep-texture`
  (color, material) keeps it with the colour tinting it; a look alone keeps it; `texture <obj> none`
  takes it off. `info` and the scene summary say when a texture still covers the colour
  (`Scene.look_words`: `mat crate_mat(textured glossy, tinted #e01b24)`; `Scene.material_text`); on a
  mesh of several materials a later slot that shows a picture is named too (`mat glass(#e01b24 glossy),
  body textured`), and `material`'s answer says `texture kept on body`.
  A 'no texture' option (`--no-texture`, `--remove-texture`) is answered that a colour takes it off
  already, never 'did you mean --keep-texture?'; a bare `--texture` (none or keep alike) is answered
  both ways. The words reader (words.py: `ask`, the Heads) gives `--keep-texture` only to the colour
  lines of the object a 'keep its texture', 'keep it textured', 'preserve the texture', 'leave the
  texture', 'tint the texture red' or 'don't lose the texture' is about (a colour line typed as it is
  too), reads 'remove the texture' as `texture <obj> none` (never a delete) and 'I don't want to keep the
  texture' as taking it off, and leaves 'texture detail' or 'no texture compression' alone. Of 'keep it
  under 5000 triangles with its textures' only 'keep' and 'with its textures' are the keep: the words
  between are read as the edit they are ('with all of its textures' too: 'all' there is no target). A
  picture's size ('no textures over 1024 px', "reduce the crate's textures to 512 px", 'texture size
  1024', 'make the texture smaller') takes nothing off and is no size, scale or count: ask says it did not
  understand it, with the verb that leads it. A number is a picture's size only with a picture's unit
  (px, 2k, 1080p, 1024x1024) or no other word after it: 'remove the texture of the 2 crates' takes it off.
  A texture taken off that names its size ("remove the crate's 4k textures", 'remove the textures over
  1024 px') still comes off. A 'not' in front of any keep ("it shouldn't stay textured") takes it off.
  'texture intact' is no picture called intact. `words.keeps_texture(words)` is the same reading for the
  agent's notes.
* **The words reader on rigs, pivots and sides** (words.py): 'make it a static mesh', 'no skeleton', 'remove the
  rig', 'without its bones', 'drop the animations and the skeleton' are `unrig <obj>` (the meshes that keep a skeleton
  when the words name none, or the one the words name: 'drop the animations and the skeleton of the hero' is the
  hero's alone; never a delete, a light rig or 'the rig lights'; 'make the X static' only for a model, never the
  lighting or the shot; animations alone are no unrig; a scene with no skeleton gets no unrig line, only a note; the
  unrig runs before the request's other edits). 'turn it 180 about the origin' and '... around its grip at
  the origin' are `rotate <obj> z 180 --about origin` ('about its centre' and 'in place': `--about center`; 'around the
  centre of the scene' and 'about zero': `--about 0,0,0`; 'about the point 1,2,0': `--about 1,2,0` ('around 1,0,0'
  with no axis named is the x axis, as a direction is written); 'around the centre
  of the table': `--about table`; a pivot named with no angle after a turn of the same object is that turn's pivot;
  'its base' or 'grip' alone is left to rotate's own pivot). A part put on another object's side with a placing word
  ('put a cone on the front of the head', 'a nose sticking out of the front of the head', 'put two horns on top of the
  head': one horn; 'move the nose onto the head': on top) is `add` or `move <obj> --onto <other> --side <side>`, and
  'add a cone and put it on ...' puts the new cone there; 'on the front of X' is no pose, and "onto the head's
  front" or 'onto the head at the front' is that side. A torus, disc or plane 'standing upright' or 'with its hole
  facing the front' is `add ... --upright` (one that is there and lies flat: `face <obj> z`); an upright word in a
  later clause about something else ('a light shining vertically down on it', 'a vertical pole') leaves it flat.
  A clause with no verb after a turn is one more turn only when it turns on its own ('45 on x', ', in place'): ',
  red' and ', 2 m tall' are a colour and a size, ', then 2 m to the left' a move (a distance with its way is never a
  fit); one that only adds what the turn left open (its direction, axis, pivot or angle: 'turn it half a turn,
  clockwise', 'rotate it 90 degrees, around the x axis', 'around the origin, 45 degrees', ', around its centre') is
  that turn, one line (`rotate <obj> z -180`), and a bare number carried on is the same object's turn, never `rotate
  all`; after a move, words only a turn says (', then half a turn', ', 45 degrees') are a turn. A turn of a camera, a
  light or the view ('turn the camera to the left') or a light switched ('turn off the light on the left') is no
  turn of the model; 'turn its front to the left' faces it left, as 'turn it to face left'. 'To the left of the
  table' (beside it) and 'from the top of the table' are no side to stand it on: the first
  is left unread with a note, the second says where it comes from ('move the lamp from the top of the table to the
  floor': `ground lamp --force`). 'Its grip is at the origin' alone is a fact, no move;
  with a verb before it ('move it so its centre is at the origin') it is `center <obj>`.
* **The words reader on sizes, cuts and glow** (words.py): sides named together ('2 m wide, 1 m deep and 0.5 m tall',
  '2 m long and 30 cm wide') are one `size <obj> 2,1,0.5` line (`-` keeps a side not named; a length is `size <obj>
  length 2 width 0.3`), never one fit after another (each in proportion: only the last held); a list ('2 by 1 by 0.5
  m', '2x1x0.5 m', 'size it 2,1,0.5') is `size` too, two numbers set its two long sides (a sign standing up: width and
  height; a table: its footprint), 'scale it 2,1,0.5' scales by those, and one number stays a fit or a scale. A height
  above the floor is a place, never a size (`Parser.height_of`, read before the clause's object, and `lift`): 'put
  the rock 1 m above the floor', 'lift it 1 m off the floor', 'with its bottom at 1 m', 'the rock bottom at z=1', 'at
  a height of 1 m', 'at height 1 m', 'at 1 m height', 'the bottom of the rock at 1 m' are `ground rock; move rock
  0,0,1` (`ground rock --force` for a part another holds: `View.held`), '2 m above the table' is `move rock --onto
  table; move rock 0,0,2`, a height said of its top ('with its top at 1 m', 'whose upper surface is 0.75 m above the
  floor') moves it up by the height less its own (`View.height`). The floor itself is never what goes up: a part
  called floor or ground, or a flat plane or slab half a metre across or more topped at z=0 (`View.floors`), is left
  out when 'it' or 'everything' means all ('put everything 1 m above the floor' with a floor plane: `ground
  rock,box; move rock,box 0,0,1`). The height runs after the request's size changes and turns (`LIFT_AFTER`: a fit
  keeps the centre), planned on the size they leave ('make the crate 0.5 m tall with its top at 2 m': `fit crate 0.5
  height; ground crate; move crate 0,0,1.5`); `ask --dry` reads those sizes from a copy of the scene the lines so far
  ran on (`ask._Runner._shadow`: only commands that place, size, turn, add or remove), so it prints the lines the run
  runs. A height said with a light, a lamp, a bulb or a camera (as the light and camera rules read them, never a part
  named lamp: `Parser.lit_said`) is theirs ('add a lamp 2 m above the product': `light point --side above --aim
  product`, no part moved), and one in a request to cut ('cut the rock 1 m above the floor') is no edit. For a part
  the scene does not have ('move the rock up, the bottom at 1 m', "put the shelf's base 1 m above the floor",
  'elevate the rock 1 m above the floor', 'put a shelf ...', 'hang a banner ...' with none) no edit, with the note
  that names the noun alone ('no banner in the scene', never 'no banner hangs across': `Parser.absent_noun`,
  `_noun_words`). A length followed by above, over, below, under or off is never a fit ('a light 2 m above the
  floor', 'a spot light 3 m above the rock'), unless a size word follows ('2 m over its longest side', '1 m over all':
  `_SIZE_AFTER`). 'Cut off the bottom 3 cm' and 'trim 3 cm from the top' are `cut <obj> bottom|top 0.03` (never a fit to 3 cm), and so is a
  second height after 'and' ('remove the bottom 3 cm and the top 5 cm'); 'remove the slab', 'cut the base off' are
  `clean <obj> --slab` only for a mesh that stands on one (`View.slabs`, passed to `parse`) and no object of that
  name; on a mesh with none the words are taken with a note ('no base slab found on box'), never a delete. Words that
  describe the slab ('which put it on a big flat floor slab about 3 cm thick') are no edit: no plane, no fit, and a
  comparison with no verb ('much wider than the robot') is no stretch. A delete never takes an object the words keep
  anywhere in the request ('so only the rock and the tree are left', 'but keep the rock'); 'remove everything except
  the rock' deletes each other object (so does 'make the rock red and delete everything else': the rock is named),
  'remove the tree and the bush' both, "don't remove the rock" none. '2,5 m' is 2.5 m. 'No glow', 'turn off the
  glow' and "it shouldn't glow" take the glow off what glows (`text --name <obj> --no-glow`, a mesh `material <obj>
  matte`), never `material <obj> emissive`; said with a neon look ('make it neon pink but not glowing') the look
  keeps its colour and glows not (`material <obj> matte pink`); a light or a camera has no glow to turn off (a note
  says so). 'Non-glowing' is no glow, a glow said in two words is one ('switch off the neon glow'), and a not said of
  forgetting asks for it ("don't forget to make it glow": `words._negation`, for every reading). `words.glow_off(words)`
  is that reading for the agent. 'Light' before a shade noun ('a light wood floor',
  'a light shade of blue': `lightblue`) is a colour word, never a lamp; before a colour it is a lamp only after add,
  put or place ('add a light red above it'), and a colour still with a colour word after it ('a light red colour').
* **The words reader on several objects** (words.py): objects named one after another for one edit ('make the crate
  and the barrel red', 'scale the crate, the barrel and the ball by 2', 'the crate and the barrel, make them red',
  'make the crate and the barrel stand on the floor') each get it, one line each in the order named (color, scale
  and rotate take one object; `join crate,barrel` takes the list); a clause after them with no object of its own
  ('2 m tall', 'then rotate them') is about all of them. A verb alone waits for the objects after it only while
  their words make no edit of another kind ('hide the crate, the barrel blue' is two edits). Each object keeps the
  amount said for it ('scale the crate by 2 and the barrel by 3'), and one named after an edit gets it too ('scale
  the crate by 2 and the barrel', '; the barrel too'). 'Both' is the two a list named last, or the scene's two
  objects (`delete` names each: never `delete all`; 'both objects' too); with three or more it names none (no line,
  a note naming them); before an axis or 'of its' it is no objects ('on both x and y'). 'Both' or 'them' typed as a
  command's object is read by these rules, never run as written. A clause whose object is not in the scene ('make
  the crate red and the barrel blue', 'make it red, then make the barrel blue', 'and barrel blue', 'and the floor
  grey' with no barrel or floor) is left out with a note, never given to the object meant before it; a word for its
  own look or a part that places it ('the edges smooth', 'the bottom on the floor') or a noun the request already
  used for it is still about it. Each export line writes the objects its own clause names right after the verb
  (export, output, write, save; never a send or a download), lights and cameras named or said ('with the lights',
  'and the camera') with them: 'export the crate and the barrel' -> `export crate,barrel`, 'save the crate as
  crate.glb and the barrel as barrel.glb' -> `export crate.glb --obj crate` and `export barrel.glb --obj barrel`
  (`_Parser.export_slot`, `export_objects`); all when a clause says it, everything or the scene, names every part
  or none, or when its file and target came from different clauses.
* **Where add put a part** (`Obj.meta['shape']['at']`, in add's record of its shape, so `info` reads as before): a
  part still there, with no turn or scale (`transform.as_added`), has nothing for `apply` to bake: "apply table-top:
  nothing to bake: it has no move, turn or scale", nothing changes (baking would only move its origin off it); a copy
  `array` or `duplicate` makes of one, moved only, is one too. A part moved, turned or resized since is baked as
  before, its origin at 0,0,0.
* **A plane's, grid's or disc's 0 side** (add and size read it alike: `primitives.zero_sides`): one 0 side is the
  other ("read '4,0,0' as 4x4: a plane's 0 side is taken as the other"; '0 4' typed apart), unless the number typed
  in its flat side's place is at least a quarter of that side: then that number is the side ('3,0,2': 3x2; `--upright`
  sizes as it stands: '4,3,0 --upright' and `size w 4,3,0` on a standing plane are 4 wide, 3 tall); a thinner one is
  a thickness, with the slab note or line ('4,0,0.1': 4x4 and `add cube floor 4,4,0.1`). Both sides 0: add takes the
  number as both ('0,0,4': 4x4), size keeps the sides it has, as '-,-,0.1' does. Its own flat side's 0 is no raised
  size. A decimal comma stays one number: '0,4' is 0.4 (a width of 0 first is a European decimal far more often
  than a line), '4,0' is 4 either way.
* **`Obj.meta['shape']`** (set by `add`): `{'kind': 'cone', 'axis': [0, 0, 1], 'at': [x, y, z]}` ('at': where add
  put it, above), the way its tip, hole or face
  points in its own space (`[0, -1, 0]` stood up with `--upright`): `--side` turns a part by it, `face` reads a flat
  or sideways ring by it (`lies_flat`: hole or face up or down, `face <obj> z` or `-z` stands it; `standing_way`:
  hole or face level along x, `face <obj> x` or `-x` turns it to the front, which `rotate` says too; turned in
  between, more than `FACE_TOL` (1 degree) off every way, the exact turn back, `rotate <obj> z -50`, never a face
  line; `face <obj> z` on one that stands turns nothing), and a mesh without it lies flat only when flat all over
  (its top fifth spreads over half its footprint and no slab is under it: never a model on a base slab or a joined
  build on a floor plane). Wherever a matrix is baked into the geometry (`apply`, the shear that an uneven scale
  after a turn bakes, `mirror --no-copy`) the axis turns with it (`transform.carry_axes`, with `meta['front']`; a
  torus's, disc's, plane's or grid's axis as a normal, so it stays square to the face); mirror's copy points both
  ways along its axis, so the pair keeps the part they share. `join`, and `array --join` of copies that point
  different ways, make a model: no record. Copies (`duplicate`, `array`) keep it.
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
and all-or-nothing. `missing=` (`Command.missing(arg name, kwargs read so far, given) -> message or None`)
words the command's own error for a needed positional left out, where the parser's usage and example would
lose what was typed: `rotate rock --about 0 0 0` -> "0 0 0 is the point to turn around; give the turn too, like:
rotate rock z 90 --about 0,0,0"; None keeps the parser's error. `unknown=` (`Command.unknown(key as typed, the
line's tokens, scene) -> words or None`) does the same after "unknown option --<key>" (after `OPTION_HINTS`,
before a close name): `size ball --thickness 0.1` -> "like: size ball 1,1,1 (its size now: change the numbers) or
one side: size ball z 0.1" (a side of 0 m or less is never offered; on a flat side, the line size's flat note
gives: a slab or `solidify`). `all_hint=False` keeps `object_hint`'s "for all of them" line off a command where all
gives every object the same absolute value (size). The usage and tool schemas do not change.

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
  Words typed after a value that names objects (an obj flag or `many`: add's `--onto head`) go to it first,
  never to a slot before it, up to three typed together (`add cone --onto head front`, `... the front`, `...
  front side` -> `--side`; a face typed before `--onto` fills its slot, for the command to read). An article
  typed as its value is dropped when the word after it is plainly its value (`--side the front`), and a 'side' or
  'face' typed after the value is part of it (`--side front side`; move reads it the same way).
  `registry.length_word` is a ready test for a size flag (a number with a length unit: `3m`, `50cm`).
* `modifiers`: for a choice positional, words that only qualify a choice: next to an exact choice of
  the arg they are dropped with a note (`material ball shiny chrome` and `... chrome shiny` -> chrome);
  alone they read as usual (`material ball shiny` -> glossy, a synonym).
* `numbers`: for a str/text arg the command reads itself (add's size, rotate's `--about`), or an obj arg that
  takes a point too (camera's `--aim 0 0 0.3`): up to N numbers typed
  apart become one value joined by spaces (`add cube post 0.1 1`, `--size 4 4 0.1`, `size=4 4 0.1`,
  `rotate rock --about 1 2 0 45`: the point, then the turn; one x/by/* between
  them is skipped, brackets and a trailing comma dropped, a length unit after two or more goes on each;
  `0,5` is a decimal and never joined). On another type it is a registry warning. A unit glued to the last
  number only (`120 80 5cm`, `120x80x5cm`) is the command's to read: add's size takes it for each number, as
  `size` does, and says so ("read '120 80 5cm' as cm each").
* `hidden`: a flag read like any other (`--x 1`, `x=1`) that usage, help, tool schemas, the cheat sheet,
  hints and bare words never show or set (add's x, y, z, width, depth, length: Blender habits). A hidden
  positional is a registry warning. Code that lists args for people or models must skip `a.hidden`.
* `many`: a flag that names objects and takes several (export's `--obj`, add's and move's `--onto`): a word
  naming objects after a trailing comma joins its value (`--onto leg, leg_2` -> `leg,leg_2`), and for an obj
  flag also the object names typed right after it (`--obj crate lantern` -> `crate,lantern`; never for
  `--onto`: `move hat --onto middle top` is the top face in a snowman of bottom, middle and top). Object names
  left over after such a value say "a list takes commas" with the line (a range too: `post post_2..post_6`; add
  and move say it for names in their size and offset: `move rail --onto post post_6` -> "move: a list takes
  commas: move rail --onto post,post_6"). On another arg it is a registry warning.
* `word_to`: a bool flag's word: a word typed right after it (or as its `=value`) that plainly is a value of
  the arg it names, when that arg is not set, goes there with a note (text's `--glow hotpink`, `--glow hot
  pink`, `--glow=hotpink` -> `--color hotpink`: "read 'hotpink' after --glow as --color hotpink"; a word in
  capitals is display text). On another arg, or naming no arg, it is a registry warning.

**Type `rest`** (wrapper commands that pass their words on, like `recipe`): the last positional. It
takes every token after the positionals before it exactly as typed: `--flags` and `key=value` are
its words, not the wrapper's options (the wrapper's own flags are read only before the first rest
word), and the second reading leaves such lines alone. The command gets one str quoted with
`shlex.join`, so `split_line(value)` gives the same tokens back (a quoted value with spaces stays
one token; `recipe logo DROP --style neon` keeps `--style neon`). Tool schemas give it type string.
A free-text arg (type `text`) arrives as `registry.TextWords`: a str of the words joined by spaces whose
`.parts` are the tokens as typed, so a command can tell `text "BASS DROP" gold` (two tokens: the colour
is no letter) from `text BASS DROP gold`; `str(value)` is a plain str.
A float typed as a percent (`10%`, `10 percent`) arrives as `registry.Percent`, the same float (0.1) to every
other use, so a command can read a percent its own way (`cut rock bottom 10%`: a tenth of its height); `ask`
writes it back as a percent when it rebuilds a line.
Positionals before it are read in order (no skipped object). A rest arg that is a flag or is not
the last positional is a registry warning.

**Parsing.** `parse_ex(cmd, tokens, scene) -> (kwargs, given, notes)`; `parse()` returns kwargs only.
Missing args get `Arg.default` itself (identity sentinels work). `given` is a frozenset of the arg
names the user typed (positionally, `--k v`, `--k=v`, `k=v`, or moved there by a lenient rule); an
object filled in because the scene has one fitting object, and typed `auto`/`default`, do not count.
`notes` holds "read 'midas' as 'da3'" for each fuzzy choice match (difflib cutoff 0.5); an object's name, or
a list, range or wildcard of objects, is never read as a near choice (`export x.glb lantern` is `--obj lantern`
by the second reading, not 'blender'), and a modifier only qualifies a choice typed as one (`car` read as glass, then `paint`, is an error,
not glass); a word that is
another arg's own choice is never read as a near word of a positional choice: `cut rock bottom 0.5 x` is an
error that says whose word it is and gives a line ("('x' is a word for axis, given as bottom). like: cut rock
bottom 0.5 above"), not a guess (before, `cut rock z 0.5 bottom` read keep `both`; bottom and top are keep's
own synonyms now, below and above). A command
receives `session=` and/or `given=` only when its function names those parameters
(`Command.wants()`, read from `inspect.signature`, cached). `lookup(name)` returns the exact command
or alias, or None; `REGISTRY_WARNINGS` lists duplicate names (the first registration wins; doctor
prints them and a test asserts there are none).

Reading order: strict first; lenient rules only where the strict reading fails; then one second
reading; if that fails too, the first error is raised. Always: `the`/`a`/`an`/`my` before an
object, shape, name or choice word are dropped (`delete the rock`, `add a cube`, `export the box ...`;
not in free text, not when an object has that name), and so is one typed as the value of a flag that names
objects (an obj flag or `many`: `--onto the table`, `--aim the ball`) or of a flag with `accepts` when the word
after it is plainly its value (`--side the front`); two words typed together that name one
choice are that choice (`material car car paint red`: glossy, never `car` read as a near word);
`it`/`this`/`that` in an object slot are the one object that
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
is an option's name, a choice or an object), moves the words naming objects (a name, or a list, range or
wildcard that reads whole) typed where export's file and target go to `--obj` as one list, after a typed
`--obj` value, when one stands where the target goes, a file name follows it, or more words were typed than
there are slots (`registry._objects_to_flag`: `export crate lantern` and `export both.glb crate lantern` ->
`--obj crate,lantern`, `export both.glb lantern --obj crate` too, `export rock rock_mixxer mixxer` -> `--obj
rock`; the first reading's error, seen only when this fails too, gives that line when it reads, else
"objects go after --obj, like --obj crate,lantern"), and moves a word naming a bool flag (not an object) to the end as that flag (`add torus ring upright 0.3`
-> `... 0.3 --upright`: in the middle it took the size's slot; at the end nothing after it is its yes/no).
Object errors name the objects and say how to put the object first; a number where the object goes
names it with the value ('decimate 10%' with two objects: "like: decimate all 10% (or decimate rock
10%)" when the arg takes all). A command's own "no object named 'chair'" (Scene.get), for a word in an
object slot that takes all while several objects fit and nothing is near it, gets the line with all
(`registry.object_hint`, added by the session: "for all of them: scale all 75%", a file imported as
parts; for the name of a file objects came from, only when every object that fits came from it: all is
every object, not the file's; never when another object value of the line names one of them: `move asset --onto
crate` would stand crate on itself; a word that is the name several parts had in their files says "'asset' is
what crate.glb and lantern.glb call their parts: say which: crate, lantern"). A camera or light word (camera, cam,
light, lamp, sun, spot, warm_light ...; key, fill and rim when the scene has a light: `registry._rig_word`) never
gets all: it names the camera or light there ("the camera is Camera", with the line for move and rotate: `move
Camera -4,0,0`), or for move and rotate the line that adds one at the point the move gives, named by the word ("no
camera yet; to add one there: camera --at -4,0,0 --aim ball", `light point light --at 0,0,2 --aim ball`); neither
when the word may name a part (`_mesh_meant`: a part's name holds it, as lamp_post, or the error's 'did you mean'
names a part close to it) or the move stands it on one (`--onto`): the error as it was. A needed object left out
when none or several fit says so: "and the scene is empty: add, text
or import something first", what the command works on, or "objects: post, rail. like: array post 6
0.5,0,0" (the first one put in; "(or all: color all <color>)" when the arg takes all). When another typed value
names objects (`move --onto head --side front`), the line puts in the last other object instead (`like: move
nose --onto head --side front`), or `<obj>`, with no all. A percent typed comes back as a percent in these lines
(`like: cut table bottom 10%`).

**Unknown words.** `find_command(name, rest=None, notes=None)`: a name or alias; inside a session
(`notes` given) a `VERB_SYNONYMS` word runs its command with a note (`turn` -> rotate, `copy`/`clone`
-> duplicate, `reduce`/`optimize` -> decimate, `erase` -> delete, `grow`/`enlarge` -> scale ...);
a `VERB_HINTS` word is an error that gives the line to type from the rest of the line (`lift rock 1`
-> `move rock 0,0,1`, `shrink rock 2` -> `scale rock 0.5`, `flip`, `repair` -> `recipe fix rock`);
else the nearest names. An unknown option suggests the option it most likely means
(`OPTION_SYNONYMS`: `render --res` -> `--size`, `photo --width` -> `--size`, `cammove --length` ->
`--seconds`), else the nearest by spelling; `OPTION_HINTS` gives what to
type for an option with no counterpart (`text --lines 2`: "put | where a new line starts").
`OPTION_READS`, a curated subset with one meaning everywhere, is read outright with a note ("read
--look-at as --aim": `camera --to`, `--look-at`, `--target`, `--location`, `--colour`, `--framerate`,
`text --thickness` -> `--depth`, `pivot`/`around` -> `--about` ...) when exactly one target is an arg
of the command, the key is none of its own, the target is not typed in the line too and the value
converts (a bare `key=value` only when the value plainly is one: `text to=be` keeps its words, and an
object arg takes an object, all or a point x,y,z: `camera look_at=0,0,1`); else the hint stays. A read
that filled a positional the line also types as a word (`light point key --type point`) is read again
without it (`_typed_twice`): the same value is that value, another gives the key's hint. Never width/height/res/px for a size (pixels in render, metres in add). A time typed for a count says `--seconds N` when the command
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
reads `it`/`this`/`that` as the only object of the wanted kinds; after the objects' own names (any case) it
tries the name an object had in its file (`Scene.file_names`: `obj.meta['name_in_file']`, when only one object
has it: `scale asset 2` after crate.glb opened as crate); a name that names nothing suggests
near names of the wanted kinds first ("did you mean"), else, when only some objects fit, names them
("points/splats here: photo_points, photo_splats"); an object of another kind is
`Scene.kind_error(o, kinds, verb)`: what it is, the objects that fit, and for points given to a mesh
command "for stray points: denoise <name>" (`transform.resolve` raises it too: clean, noise, smooth ...).
The name of the file objects came from (`Obj.meta['file']`, set by import and open; `Scene.from_file`)
says so instead: "no object named 'robot_on_slab.glb': that is the file robot came from" (the parser
never takes such a word as the next slot's value); on an empty scene: "the scene is empty. add, text
or import something first". `Scene.pick(text, kinds, skipped=None)` reads several objects for
commands that take a list (`export --obj`, `delete`, `join`): names (or what their files call them), lists
(`a,b`, `a and b`), ranges in scene order (`crate..crate_5`), wildcards (`crate*`) and `all`; a whole name wins;
get()'s errors. A range whose ends are one series of copies (`scene.series_stem`: array's `post..post_6`, add's
`rock..rock5`, `cube2..cube2_3`, Blender's `crate.001..crate.004`) takes only that series, so a rail added
between a post and its array copies is never swept in; other ends (`wall_a..roof`) take everything between. What
a range passed over goes into `skipped` as (name, range), and `scene.range_note` words it for the answer: "left
out rail: not one of post..post_6" (export, join), "kept rail: ..." (delete). `delete` and `join` keep their own
`all`; `delete` reads every word for a slab or a file's name first (below). `join` given a pattern takes only
what it can merge (meshes, points, splats), names what it took ("join: 6 meshes (post, post_2, ...) -> posts")
and says what it left out ("left out crate_lamp (light)"); a pattern that finds only lights or cameras says what
they are and what it can merge, never an internal error.
The object slot of every command that takes `all` (size, fit, scale, move, rotate, ground, center, color, material,
the mesh and point edits ...) takes those groups too, and reads one as `all` over those objects only: the parser
hands a list, range or wildcard whose every piece names objects to the command as a `scene.Group` (a str: the word
as it runs in one word, `scene.group_word`: a list typed with spaces, 'and', '+', '&' or ';', as a tool call may give
it, `post1 and post2`, is `post1,post2`, the objects' own names; `registry._groups_marked`; a list typed with a space
after each comma, `post1, post2`, is one list, as `--onto leg, leg_2`), `transform.is_all` is true for it,
`transform.resolve` / `Scene.select` / `material._targets` read it with `Scene.group` (what pick reads; a range or
wildcard sweeps in only the kinds `all` takes, a name typed whole is that object as alone), and answers name it where
they say `all` (`transform.all_word`: "size post1..post6: 6 objects, each 0.1x0.1x1m", "fit post* (6 objects): ...",
"move post1,post2 (2 objects): ..." for `post1 and post2`, and the lines they offer: "ground post1..post6 puts it on
the floor"), so a line an answer offers runs on those objects only. Words typed apart by spaces alone are a list only
when each names an object (`Scene.is_group`): 'the box' and 'red box' keep "no object named 'the box'. did you mean
box?". A group that names nothing (`Scene.names_any`) gets the error any word naming nothing gets; a piece that names
nothing is named ("no object named 'post9'"). A slot that takes one object (`array`, `rename`) reads it as before.

**Lines and scripts:** `split_line` / `split_script` treat an apostrophe inside a word (outside
quotes) as a letter (`text LET'S GO`), respect backslash escapes, and strip pasted prompts
(`c3d `, `./c3d `, `$ c3d `).

**Sessions and batches (cli.py):** `c3d do "a; b"` and `c3d run file` stop at the first error and
save once. Before a mutating step on a scene with unsaved changes the session snapshots it
(`Scene.copy()`); on any error the snapshot is restored (or the scene reloads from file), so a
failed step never saves half-done changes, while earlier steps are kept. Notes are appended to the
result as `(note; note)`. A command that puts a whole new scene in place (`Session.replace_scene`:
`open`/`load`) gets the note "replaced the scene: N objects gone, undo brings them back". Every mutating
step also runs between `rig.before` and `rig.after` (see Rigs below): a kept skeleton whose rows no longer fit
its mesh is carried over from the nearest original vertex, or dropped with a note, as is one the step skewed. An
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

## Mesh edits: slabs, cuts from the bottom, loose pieces (ops/edit.py, mesh_utils.py)

**Base slabs** (`mesh_utils.base_slab`): the thin layer a 3D generator leaves at a model's very bottom, much
wider than what stands on it (a pedestal or a round base reads the same). Found in world space on an
occupancy grid (32 x 32 footprint cells, 256 height bins) of the vertices the faces use plus 20,000 points
spread over the faces with a fixed seed; a shape whose upper 80% is about as wide as its footprint returns
at once (about 2 ms), and a flat sheet (a photo mesh's floor) is no slab. It gives the slab's top, thickness
and size, a `plane` just over its top (a cut there leaves none of it) and the size of what stands on it.
`slab_of(scene, o)` / `mesh_slab(mesh, matrix)` keep the answer on the Mesh (`_slab_memo`: the very
positions and faces arrays it came from and the world matrix's bytes; ops give a mesh new arrays and never
write into them), so the scene summary, which the agent reads and compares after every step, pays for it once
and reads the same every time. The scene line says `on a 3 cm slab 1.99x1.99m (part of the mesh)`, a fact
with no command; `info <obj>`, `separate`'s one-piece answer and `delete`'s no-object error name
`clean <obj> --slab`.

**Cuts:** `cut <obj> x|y|z <value>` cuts at a world value; `bottom`/`top` (`base` = bottom) measure metres in
from each object's own bottom or top (`top` keeps below unless keep is typed). A percent is a share of each
object's own size along the axis (`cut rock bottom 10%`, `cut rock z 50%` from its bottom). Where keep goes,
`bottom` and `top` mean below and above. The answer says which part stayed: `3 cm off its bottom ... kept
above`, but `3 cm up from its bottom ... kept below, only its bottom 3 cm` when the slice it measured is what
stays. Without `--force`, a horizontal cut that keeps the part above and lands on a slab's top surface (that
face would stay as a sheet; at most a quarter of its thickness and 1 cm under it, so a pedestal is cut where
typed) moves just over it and says so. One object is refused, with the lines to type, when it is cut at a
small world z that reads as metres from its own bottom (its bottom under the floor past ground's tolerance,
and the value like its slab's thickness, or under 10% of its height while keeping less than half), or when
it would keep the part below a plane under which there is little but its slab (under 10% of the model's
height over it: `cut robot bottom 0.03 below`, keep read as the side to remove). The agent cannot undo, and a
refusal changes nothing. The Studio's Cut panel sends `--force` (the plane it shows is where it cuts).
`clean <obj> --slab` cuts a slab off at its plane and caps the opening (again a margin higher, twice at most,
while a sheet as wide as the slab is left); a mesh without one is an error that changes nothing, the rest of
the line included, and names the line without `--slab` and what it would still do.

**Loose pieces:** plain `clean` counts, from the part labels its speck step already has, the small floating
pieces `clean <obj> --bits` would take and says so with that line; pieces that touch the model count as it.
On a slab, both measure pieces by their faces over its plane: the slab is never the main piece nor a bit, so
a model that is a piece of its own on a far wider slab is never taken for a bit.

**`delete <word>`** for a word that names no object but the file a model came from (`Obj.meta['file']`) or a
slab (`slab`, `floor`, `robot_on_slab` ...) never deletes the model: the error says what that is and names
`clean <obj> --slab`, `separate <obj>` or `cut <obj> bottom N`, whichever fits. Every word is read so before
any is looked up, so `delete robot's slab` gets that, not "did you mean robot?".

## Parts on parts: --onto and --side (ops/transform.py, ops/primitives.py)

`add` and `move` read `--onto` alike (`primitives.onto_base(scene, word, exclude, verb)` -> `Onto(obj, bounds,
label, note, objs, word)`): an object's name (always wins; `the table` is table), `all` (`*`, `everything`,
`scene`: on the tallest other visible thing, said: `table is the tallest`; the floor when there is none),
`floor`/`ground`/`the floor` (the floor: `move` keeps its x and y), or a list, range or wildcard read by
`Scene.pick` (`a,b`, `post..post_6`, `leg*`: `primitives._group`): on top of all of them together, centred over
their combined box, its bottom at the group's top, said with the group's extent ("on top of post..post_6 (6
objects, x -0.05..2.55), centred": a rail along fence posts, a top on four legs). What moves (and its children)
is never part of the group, and one object left is that object; `--side` other than top with a group is refused
with the line for one object of it (`primitives.one_of`). `--side front|back|left|right|bottom` (or `-y`, `x`,
`the front`, `front side` ...: a str option read by `transform.side_word`, never a choice, which the parser
would hand the bare words of `move left 2`) puts it on that face of the object
(`transform.stand_on`): centred, and turned by the smallest turn so the way it points looks out (its
`meta['shape']` axis, a text's or a faced model's front, else its own z; a cube, sphere or ico, or a panel already
facing out, is not turned); `bottom` hangs it under, turned half a turn about x only when its known tip or face
looks up into the object (an icicle cone under a roof points down; a cylinder, capsule, tube or torus looks the
same either way and hangs as it stands). Under a low roof or on a side of a low bench (centred on that face's
height) the answer says when the part ends under the floor ("0.20m under the floor now"). `add` builds the shape,
then places it so, and gives its size as it stands after the turn (`0.05x0.15x0.05m` for a nose turned to the front,
as `info` says; `data['size']` too); `transform.side_text` words both answers. The floor has only a top: another
`--side` there, or `--side` with no `--onto`, is an error with the line to type, and nothing is added or moved.
add's line names the part it goes on only when the scene makes it plain (`primitives._example_base`: the only
part, the part nearest `--at`, or what the last part sticks out of when that part is small next to it: after a
nose on a head, the head), else `--onto <obj>` with the parts to choose from ("(one of body, head)"); never a
part of the new part's own name. Every line add's errors offer keeps what else was typed (`--radius`,
`--height`, `--segments`, `--thickness`, `--upright`, `x=`/`width=` ..., `--at` when there is no `--onto`:
`primitives._typed_options`), so copying it never makes the 1 m default part; the `--onto` in them is the one
typed when it reads, else the name nearest it (`tabel` -> table, `primitives.onto_shown`), else another part:
never a line that fails on a typo (move's lines too). A size typed as `--side` (`add cube box --side 2`) says a
size goes after the name. Where a face word was typed decides: after `--onto`'s object it is `--side` (`add cone --onto head front`,
`add cone --radius 0.05 --onto head front`, `... the front`, `... front side`, as move reads them: the
registry hands it to `--side`'s `Arg.accepts` before any slot); before `--onto`, in the name slot with nothing
about the size typed (`add cone front --onto head`) it asks which is meant and gives both lines (top is no
question: that is where `--onto` puts it; a `--radius` or `x=` is a size too, and then it is the name), and in
the size slot it gives the line with `--side`. Object names typed after `--onto`'s object without commas are a
list (`add cube rail --onto post post_6`, `move rail --onto post post_6`): "a list takes commas: <the line>". `ground`
leaves a part that rests on, sits on the side of or hangs under another (`held_by`) unless `--force`; a plane or
slab whose top is at the floor is the floor (it holds nothing: a ball pushed through it is grounded), and nothing
hangs under one whose bottom is there. `scale`, `fit` and `size` keep such a part on what holds it (by the face
that touches it: "kept on bottom", "kept under board", "kept on head's front"; grown through the floor, a part hung
under another gets the two moves that raise both, "to raise both: move board 0,0,0.5; move lamp --onto board --side
bottom", any other `ground <part> --force`, as ground leaves it otherwise), and carry what rides on the top of the
one part they
resize up or down as far as that top moved, x and y kept (`_stack_on`, `_carry_stack`: a whole stack, with what
sits on its parts' sides or hangs under them: "middle, head and nose moved up 0.2m with it"); a part that rests on
parts that stay too is left on them ("table_top stays on leg2, leg3 and leg4 (leg1 now reaches 0.05m into it)").
A light (not a sun) or a camera whose point is in a part's box (its faces too; never a flat part's) says so when it
is added, re-placed or moved, with the line that puts it outside: "main is inside product (z 0..0.6): it lights it
from inside. above it: light spot main --at 0,0,2.6 --aim product" (2 m over its top; the line re-places the light
with the power for there, below), "Camera is inside product (z 0..0.6). to
frame it from outside: camera --at ... --aim product" (another camera than the render one: `camera cam2 ...
--keep-active`, which stays the render camera) (`light.box_around`, `light.inside_note`, `camera.inside_note`).
`move` (by metres, `--to` or `--onto`) keeps a light or a still camera aimed at what it was aimed at (`meta['aim']`
and `meta['aim_at']`, the point it last looked at: "move main: at 0,0,2.6 (moved 0,0,2.6), still aimed at 'product'
(0,0,0.3)"; a move by nothing that turns it is saved too); one turned away since keeps its turn ("its turn kept: it
points down"). A light whose power light picked on its own (`light.auto_share`: `auto_power` for how far it is from
where it was aimed, or its role's share: an auto-placed fill gets half) gets the power for its new distance whenever
it is re-placed or re-aimed (`light <kind> <name> --at/--aim`, `move`, `--to`, `--onto`: `light.repower`), as a
light added there would (a fill keeps its half): "light 'key': at 0,0,2.6, aimed at 'product' (0,0,0.3), 627W for
its new distance"; "move
key: ..., still aimed at 0,0,0.3, 627W for its new distance"; several things moved end with "; key 627W for its new
distance". A power that was typed, a rig's (`lights`) and a sun's stay. info's meta line leaves out the commands'
own bookkeeping (`commands_core.meta_keys`: `aim_at`, and a camera's `aim`).
`move`, `move --onto floor` and `center` say when a part ends up mostly inside another (`inside_of`: a book taken
off a table straight down is in the table's box); two parts with about the same box (a 1 m cone left at the origin
by a 1 m ball) only overlap: "it overlaps nose (about the same box)", with no line that stacks one on the other.

`size <obj> <dims>` also reads the option forms models bring from `add` as hidden flags (`--x 2.5 --y 0.1`,
`--width`, `--depth`, `--height`, `--length`, `--size 2.5,0.1,0.1`, `--dimensions`, `--radius 0.5` and
`--diameter` for a round part's sides across, as add reads a radius, and a leading `to`), as the same words in
dims; a side by name next to plain numbers (`size rail --x 2.5 0.1 0.1`) is refused with both lines. dims is
optional to the parser only so they can stand in for it (`_ShownNeeded` keeps `<dims>` in usage): a line with
neither gives the size line for the object now, and sides typed where the object goes (`size 2.5,0.1,0.1` with
several objects) say which objects there are, with the line, never `size all`. Side words typed without `--` read
as the options do (`size ball thickness 0.1` and `0.1 thick`: its thinnest side, never one another word of the line
names: 'width 2 thickness 0.1' on a panel thin along x is refused with `size panel x 0.1`; `radius 0.3`, `diameter
1`, on a part that is not round the not-round error with its size line, and with several objects the line names a
round one of them; height, tall, width, wide, depth, deep, length, long); an error quotes the words as typed. A flat
object's 0 sides read as add reads a plane's (`primitives.zero_sides`: `size floor 4,0,0`: 4x4; both 0 keep its
sides; two numbers typed apart are two sides, never a decimal comma); a 0 side with nothing to
take is refused with the line that keeps every 0 side (`size box -,-,4`). On a flat object a thickness asked
for is kept out with the line that gives it one (`_thick_line`): a plain plane or grid add made becomes a box in
its place ("for a slab: delete floor; add cube floor 4,4,0.1", with `--at` its bottom centre and `--color` when it
has them; under parts that rest on it, a floor plane at z=0 too, the slab goes down, its top where the plane was:
`--at 0,0,-0.1`); any other mesh (a disc, a gold or textured plane, a logo from a file) keeps its outline and look:
"solidify plate -0.05", growing away from the floor or what holds it (solidify measures world metres across the
surface, every face plane around a corner moved by the thickness, so a stretched one needs no `apply` first and a
box's walls are all the thickness asked); a point cloud gets no line. `array` refuses a step of 0,0,0 (every copy
in one place) with the line that steps by its width and a quarter, and gives where a row runs
along its step
("spanning x -0.05..2.55 (2.6 m)", `data['span']`), so a rail along the posts can be sized; a ring does not.

## IO contract (chimera3d/io/__init__.py)

```python
load_file(path: str, name: str | None = None, **opts) -> Scene
    # .glb .gltf .obj(.mtl) .ply (mesh / points / 3DGS auto-detected) .splat .spz .stl .c3d
    # World transforms are baked into geometry on import (objects come in with identity TRS),
    # except cameras and lights, which keep their transforms. A skinned glTF mesh comes in in its rest pose and
    # keeps its skeleton (see Rigs below): Mesh.joints/weights per vertex, the skeleton, skins and joint clips in
    # Scene.rigs, Obj.meta["rig"] = {"key", "skin", "inst", "bones", "animations", "lost"}. One it cannot keep
    # (a part without JOINTS_0/WEIGHTS_0) is static with meta["rig"] = {"bones", "animations"} (+ "dropped": the
    # command that dropped it since): info and the agent's scene summary say which. Obj.rig_counts() reads the
    # counts: a hand-edited count that is not a whole number from 0 to 999,999,999 reads as 0 (left out of the
    # wording), never an error. The Studio asks before it writes over a glTF whose skeleton, animations, shape keys
    # or things hung on its bones the written file would lose (it reads the file's own skins with
    # gltf.rig_summary(names=True), counted as the reader counts them, not meta).
    # Names: a file's names are made typeable (convert.safe_name: ASCII, at most 48, our older C3D_ prefix
    # dropped; no name Mixxer reserves), and a single object with a generic name ('mesh', 'Object_2', 'asset':
    # what Chimera calls every prop) takes the file's name. Obj.meta["name_in_file"] keeps a glTF node's own name
    # where the scene's differs ('Wheel FL' as Wheel_FL, 'asset' opened as crate; merge_into keeps a name an
    # import found taken, rock as rock2): written glTFs give it back (also after a name typed on import), `rename`
    # drops it, copies (duplicate, array) do not get it, and Scene.get finds the object by it last (the parser
    # and export's file slot count it as an object word). The glTFs we write mark their names as they are (asset.extras.c3d.names 'as-is'), so a
    # C3D_ there is not read as our older prefix.
save_file(scene: Scene, path: str, objects: list[str] | None = None, fmt: str | None = None, **opts) -> dict
    # returns {"path", "format", "bytes" (main file), "files", "info", "total_bytes"}; fmt from the
    # extension when None. glTF info["names"]: {object: node name} where a node is not called what its object is.
    # A glTF's nodes and meshes carry the object's name, or the name it had in its file (convert.export_names:
    # when only one written object had it and no other is called so); textures keep their own bytes (PNG, JPEG,
    # WebP through EXT_texture_webp, required; any other type as PNG, with a note). A scene holds only base-colour
    # textures: a file's normal and occlusion maps are not read, metal/rough and emission maps become values.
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

### Rigs (chimera3d/rig.py)

Chimera3D keeps a glTF skeleton as the file had it, so a rigged character can be fitted, grounded, decimated
and exported with its skins, joints and animations:

* **Kept:** per vertex `Mesh.joints` (N,4) uint16 and `Mesh.weights` (N,4) float32 (never in
  `mesh_utils.VERT_ATTRS`: edits that interpolate those must not blend bone indices); the skeleton as a glTF
  fragment in `Scene.rigs[key] = (JSON, binary)`: the skins' joints, their ancestors up to the scene root and
  their descendants (names and TRS verbatim, a node that only held a mesh, camera or light left out), the skins
  with their inverse bind matrices, and every animation's translation/rotation/scale channels on those nodes
  (float32 keys; morph-weights and pointer channels are not kept: `lost`). Skins under one scene root are one
  rig; the same file imported twice is two copies (`inst`). `meta["rig"]["root"]` (16 floats, only when it is
  not the axis change) maps rig space (the file's glTF world in its rest pose) to the object's local space.
  `Scene.rig_of(o)` says whether a rig is kept (key held, rows fit): everything asks it, so a damaged or
  hand-edited scene reads as static. A .c3d stores each rig named by an object as `rigs/NNN.json` (deflated)
  and `rigs/NNN.bin`.
* **Edits:** move/rotate/scale/size/fit/center/ground/face/upaxis change only the TRS, which the skeleton's root
  carries; `apply` and a baked shear fold their matrix into `root`. `take_vertices` (clean, separate),
  `points._mesh_keep_faces` (crop, decimate's loose triangles), `cut`'s own mesh (a cut point takes its kept
  end's rows, the cap its rim's), `concat_meshes` (every part rigged), `merge_vertex_groups` (shared rows kept,
  mixed ones: the 4 biggest summed weights) and `mesh_transformed` carry the rows by index; the simplifier's
  `keep_source` gives each output vertex its surviving wedge's source rows (decimate, lowpoly), and its wedges
  keep apart vertices on one spot with other bones (`simplify.bone_groups`; clustering keeps one wedge per piece
  in a cell). Every mutating command runs between `rig.before` and `rig.after`: a rig whose rows no longer fit
  keeps them by index for the old vertices an edit left as they were in front of the new ones (subdivide,
  fill-holes, solidify) and gives every other vertex the nearest original vertex's (world space) when 99% of its
  vertices lie within 5% of its bounding diagonal of one (subdivide --smooth, a thin solidify; mirror's copy only
  where it lies on the mesh, as a symmetric mesh mirrored onto itself: mirroring half a model drops it), else it
  is dropped with a note. Where original vertices share a spot on different bones (the split seam of a segmented
  character: a head piece's ring on the neck's; a spot holds what lies within a millionth of the mesh's size or a
  few float steps, `rig._spots`, since the reader skins each of the two rings by its own bone and most come in a
  step apart), a new vertex takes the one whose own faces lie nearest its new faces (`rig._by_faces`), so each
  piece keeps its bones. A command that skews a rigged mesh (an uneven scale in world axes after a turn, its own
  or a parent's: no skeleton root holds a shear) drops it too, with a note that names `undo` and
  `scale ... --local`; `fit` cannot take a skew out. `duplicate`/`array` copies get their own skeleton (`inst`);
  `separate` pieces and `cut ... both`'s piece below share theirs; `join` keeps it for one skeleton copy's own
  parts when their skins fit in one (one holds every other's joints with the same inverse bind matrices, as
  FBX2glTF's one skin per mesh; `rig.joinable` says so beforehand), else the mesh is static and the answer says
  why (`uses another skin of ...'s skeleton, which join cannot merge`; the skeleton it dropped counts its biggest
  skin among the parts, in any typed order); `array --join` never; `mirror --no-copy` mirrors a rigged mesh by its
  transform; `unrig` (alias `unskin`) drops it on purpose. describe/info say `rigged (65 bones, 20 animations)`
  for a kept one and `(static: <command> dropped its skeleton of ...)` for a dropped one; an export or save of
  such a mesh says `character is static: ...` (not for unrig's).
* **Export:** `.glb`/`.gltf` (targets blender and web; auto export picks GLB, no Draco): per (key, inst) the
  skeleton's nodes, skins (inverse bind matrices as they were) and one animation per clip (every copy in it,
  after the cameras' move), the root transform R = C2G4 @ W @ root of the group's first mesh on the skeleton's own
  single, unanimated, non-joint root node ('Armature': round trips never nest) or on an added `<name>_rig` node,
  each mesh in its bind pose (inverse skinning) at the scene root with no transform and faces turned where the
  object is mirrored. Every viewer that skins (Blender, three.js, Godot, Chimera3D's reader) shows the scene's
  rest pose; the clips play under R. A skewed R (a scene edited by hand: commands catch theirs) or an unreadable
  rig is written static with a note; .obj, .ply, .stl and Mixxer files are static with a note. The answer says
  `skeleton 65 bones, 20 animations` (`2 skeletons of 3 bones, ...` for copies; no count of 0). Copies of one
  animation that the import split over several skeletons (a file whose animation moves several copies of a
  character) are written back as one (`rig.clip_sets`: the same name and keys), so a round trip keeps its count.
  An automatic export of a kept rig (or an animated camera) offers no `--draco`: Blender would re-sample it.
* **Normals:** one rule, the inverse transposes. A skinned normal follows the blend of its joints' normal matrices
  (`rig.normal_mats`), as the Khronos glTF Sample Viewer shades it and Blender does (R, an object's transform
  there, shades by its inverse transpose): the reader skins normals so and `rig.bind_mesh` writes them so (a
  joint that only turns has itself as its normal matrix, so a usual rig's file is as before), and a round trip,
  an uneven resize included, gives the scene's normals back. Known limit: three.js (the web viewer) and engines
  that apply the joint matrices to normals as they are agree only while R scales evenly; after an uneven resize
  of a rigged character (`scale x 2,1,1`, `size` with other ratios: R holds that scale) they shade it up to
  ~35 degrees off. The other rule would fix those and put the error into Blender, the default target, instead.
* **Edited by hand** (chimera3d/rig_edit.py; `bones`, `bone`, `weights`, `straighten` in ops/rig_ops.py; the
  Studio's Rig section): `rig_edit.skeleton(scene, o)` is the kept skeleton as the Rig tools see it, in the mesh's
  own space (nodes parents first with their rest TRS, the mesh's skin's joints, each joint's bind frame
  `root @ inverse(IBM)`, the clips), and `bind_pose(scene, o)` the mesh as bound (its rest pose's skin undone; the
  vertices themselves where the bind pose is the rest pose, within float32's 6e-7). The edits keep this section's
  form: a bone turn (`bone <obj> <bone> turn <axis> <deg>`, fitting the skeleton into the mesh) changes only the
  skins' inverse bind matrices of that joint and every joint under it, in every skin of the copy; a joint move
  (`bone ... move x,y,z`) changes its node's translation and its clips' translation keys (in its parent's bind frame)
  and its bind frames, so the mesh as bound stays (`--alone`: the joints under it stay put); `straighten` sets every
  inverse bind matrix to its joint's rest pose's. The fragment is written again, compact, under the same key, or
  under a new one for this copy when a duplicate shares it (`rig_edit._install`), and every mesh of the copy (key,
  inst) is skinned again from its bind pose (`_reskin`: a vertex whose blended matrix did not change keeps its
  bytes), so a mesh's vertices stay its rest pose's skin, what is shown, exported and saved. Weights (paint, smooth,
  give, mirror, clean, and `auto`: bone heat, after Baran and Popovic 2007, a voxel solid for what a bone can see,
  conjugate gradients, only for the bones near the chosen one) work on the mesh as bound and change only that mesh's
  rows (`rig_edit.set_weights`; with fitted bones its rest pose follows them). Turns and moves take `--mirror`
  (hand_l and hand_r: names, then the skeleton's middle in x). The Studio gets the skeleton in each rigged mesh's
  geometry blob (`studio/geometry.rig_part`: joints, weights, the clips, and the mesh as bound when that is not its
  rest pose) and the summary's `rig` entry (bones, parents, mirror partners, clips, fitted bones, end markers).
* **Not kept (yet):** morph targets (shape keys) and the clips' weights channels; a mesh, camera or light hung on a
  bone (it comes in as its own static object, posed at rest, and stays there: the import says `sword hangs on
  its bones: it comes in on its own, at rest`); JOINTS_1/WEIGHTS_1 (only the first 4 influences are read); a
  character of several meshes is several objects sharing one skeleton (`character_body`, `character_hat`: move
  them together, or join them when their skins fit in one); a join of a rig with a static prop drops the rig.
  `gltf.rig_summary` counts what a file has of these (`lost` clips, `morphs`, `props`; a skin's joint out of
  range reads as unnamed), and the Studio asks before it writes over such a file (and over one whose skins it
  cannot count at all).

## Command surface

82 commands (`c3d help` prints the live list, about 5,800 characters). Models do not get all of it: the four
rig commands (bones, bone, weights, straighten) are for people in the Studio and are left out of everything the
agent shows a model (agent.HAND_GROUPS: its sheet, its c3d tool's list, reroutes) and of docs/AGENTS.md;
docs/AGENTS.md (about 1,800 tokens) gives the 38 everyday commands with usage and lists the rest by
name, and `c3d agent` sends at most 16 tools per run (agent.py `tool_specs`): the 14 core verbs; `add` and `move`
for a build (`move` alone for stacking or a part put on another's side) and up to 3 commands the request points at
(`request_hints`), each in the place of a core verb the request has no words for; plus `c3d` and `recipe`. After a
second reply whose tool calls were lost, the rest of the run sends no tools and reads command lines from a c3d block.
Recipes (`recipe <name>`) bundle common multi-step jobs.

## The agent loop (chimera3d/agent.py)

`run_agent` drives one Ollama model through a request with those tools (an 8K window, 12 steps; docs/agent-eval.md
measures it). What it keeps track of besides running the calls:

* **The window.** Before each turn the loop counts the next prompt (`agent.prompt_tokens`: a word, a digit or a mark a
  token, 4 a message, calibrated on recorded hydra:1.0 and qwen3.5:2b runs; raised by how far Ollama's own count of
  the last prompt came over it). The reminder ('Done so far: ... Request: ...') rides on the newest result that ran
  only. Near `num_ctx` the oldest results are cut to their first clause, oldest first (`AgentRun.shortened`); the run
  stops only when even that does not fit.
* **Idle steps.** A step that changed nothing the scene shows keeps the first line of the command's own words, adds
  'nothing in the scene changed', counts toward no stop and is left out of 'Done so far'; the reply's last such step
  names what the request still lacks, with its lines (never the same ask as the last idle step's).
* **What the scene lacks.** `lacking()` lists what the request names that the scene plainly lacks, each with the line
  that does it: a part under the floor, a size for an object the scene has, a camera or a light not where the request
  puts it, a rail not on its posts, in a build parts off the size or colour named for their kind, a look or a colour no
  mesh has. An answer hears it once ('Not done yet: ... Call: ...'); an answer that says a part is not done yet
  ('Camera not added yet', "hasn't been added yet", 'still needs', 'Next, I will add', 'TODO': `says_undone`, its
  own words apart from the plan check's) once more, or a nudge when nothing is listed; never one a negation makes
  none ('There are no remaining steps', 'Remaining: none') or a could-not. After that ask, an answer that still names
  what still lacks has the loop run those lines itself, as it writes a file the request names (`Step.auto`, '(run for
  the request)' in the transcript, 'Also done for the request: <line>.' in the answer): only `lacking()`'s lines for
  what an ask was about (`_lack_keys`: the camera, the rail, the posts), once each, never `--force`, a delete or a
  line the edit limit refuses; what lacks that no ask was about yet (the legs left once the one there is at its size)
  is asked about first, once each. What is left at the end is `AgentRun.lacks` (the agent command's `data['lacks']`,
  beside `missing`, `rigged` and `writes`; the transcript's 'not done:' line).
* **Empty replies.** An empty reply that is no lost tool call (Ollama counted nothing, or after the two lost-call
  hints) is no answer: once a run it hears what the request still lacks with its lines (the request's words as the
  answer, as an idle step reads it), or 'Your reply was empty. Call the tool for the next step, or answer in one
  sentence if all is done.'; a second ends the run 'answered (empty reply)'.
* **A camera or a light the request places** gets its own tool (camera: name, at, aim, lens; light with its aim) in
  the place of `cammove` (a beat-synced move) or `lights` (a rig that replaces every light), unless the request has
  their own words, read whole (orbit, bpm, bars, a camera move, 'pan the camera', 'move the camera around the car';
  never a frying pan or 'move the camera closer'; a rig, club, studio, sunset, lighting).
* **Parts the request names.** In a build, `parts_named` reads the size or colour a request gives each kind of part
  (`on_several`'s part and holders with their own sides, spheres with their radii, a colour said before a part's
  word). After each reply, the parts it made or changed that are off get one fact, after all of its calls ran, with
  one line for the group, in the group word `--onto` reads (`size post1..post6 0.1,0.1,1`, `color
  snowman_bottom..snowman_top white`: size, fit, scale, color, material, move, ground and delete read it as 'all' of
  them; never `all` itself, which a later reading would take for parts made since; a sphere its radius), the holders
  before the part laid on them. Parts told by their shape (spheres, a box) are the ones the run made (`Step.made`: a
  crate the scene had is no box of 'a blue box on the crate'); a rail the request gives no length is right anywhere
  from the first post's centre to the last's up to their span, and one short of them hears 'runs from the first post
  to the last', never a number the request does not give. Such parts get no size note of the request's one other
  size (the stage's '4 m wide' floor once read as the sphere's). A fit, scale or size that takes a part off a side it
  has as named is not run (`named_size_gate`), with the line the request means: 'fit table-top 0.75 height' for the
  top's upper surface gets `move table-top --to 0.6,0.4,0.725` (or `--onto` the legs where they stand right), a part
  not at its sides yet its size line; each such line is refused once without counting toward the repeat stop.
  Once at their sizes, parts not where the request puts them get the moves (`placed_off`, after `built_wrong`'s
  facts): a top whose upper surface is not at the height given gets `move table-top --to x,y,z` (over the middle of
  its legs once all stand, else where it is; `--onto` the legs where they stand right is `several_line`'s), legs not
  under its corners once all stand at their size get a move each to the nearest corner, their height kept; spheres the
  request stacks bottom up that do not rest each on the one below get `move middle --onto bottom; move top --onto
  middle` from the lowest that is off, and once they do, a part set on the side of one (a nose 'sticking out of the
  front of the top sphere') gets `move nose --onto top --side front`; posts the request stands in a row a step apart
  ('in a row along x, 0.5 m apart') get the moves to their places from the first one (the rail's line waits for
  them). At an answer, fewer legs or posts than the request counts get those moves and an add for each place left
  (`add cube leg 0.05,0.05,0.7 --at 0.575,0.375,0`: add names each anew).
* **Groups.** A line on a group (`size post1..post6 ...`, `move post* ...`) counts toward each of its objects' edit
  limit, and theirs toward its (`_member_keys`); the answer's own `ground <group>` covers each of them in the floor
  facts, and `center <group> z` on parts standing on the floor is refused as for one part. A fit or scale on a group
  (which resizes it as one) or a size (each part) that takes one of its parts off the size the request gives that kind
  is not run, with the group's size line (`scale post1..post6 10` made a row of 0.1 m posts 26 m wide).
* **A point typed as an offset.** `move X a,b,c` whose numbers are the point a fact or an ask offered for X (`move
  table-top --to 0,0,0.725`, typed three times without `--to`: the top went up to 2.2 m) or X's own centre (copied
  from the result before) runs as `move X --to a,b,c`, with a note (`offset_point`).
* **A repeated error.** The second of the same error stops the run, but once per command, while the request still
  lacks what a line does, it adds 'Not done yet: ... Call: ...' instead (qwen3.5:2b typed `camera camera --at 2,-4`
  twice); a camera or a light line that errors gets the request's own line for it with its first error.
* **A refused line sent again.** A line the size gate refused, sent again, or another resize of the same part, runs
  the line its refusal offered in its place, with a note (`gate_again`: `scale post1..post6 10` four times became
  `size post1..post6 0.1,0.1,1`; `scale leg-1 0.7`, then `scale leg-1 1.4`); a refusal that offers none ('as leg-2 is
  now') names what the request still lacks.
* **Tool texts** carry no number-like examples, colours included: the add tool's 'colour like red or ff0044' had
  qwen3.5:2b paint every part ff0044.
* **A reply that is a command.** A reply of nothing but whole command lines (a lower-case command word, every object
  it names in the scene) runs as calls, in text mode or not: hydra:1.0's snowman 'answered' with the line the stack's
  fact offered. Prose never runs.
* **The same add again.** An add (or text, duplicate) line that ran already in the run, while what it made is still
  where it made it, is not run and counts as a repeat (qwen3.5:2b added the same 4 m cube ten times in one place).
* **On the middle of another.** A part the request rests on the middle of another ('a red sphere ... resting on the
  middle of it') whose centre is off the other's, or that floats above it, gets `move <it> --onto <the other>`; legs
  that do not stand on the floor (hydra:1.0 added them `--at <corner> --onto top`) get their move to it.
* **The floor itself.** The floor facts and asks never ground a part whose top is at the floor and that is a wide,
  flat slab or has parts resting on it (size's slab line `delete floor; add cube floor 4,4,0.1 --at 0,0,-0.1` makes
  one under a ball).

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
  `AUDIO_CTRL` (Mixxer reuses datablocks by those names). Exported nodes carry the object's name (or the name it
  had in its file), with `c3d_` before a reserved one; the Mixxer profile's one node is `C3D_<slug>`.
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

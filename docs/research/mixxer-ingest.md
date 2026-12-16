# Mixxer ingest: how Chimera3D assets should reach Mixxer (and plain Blender)

Research step `mixxer-ingest`, 2026-12-06. Read-only: no repository was changed.

## Sources and how the facts were checked

| Abbreviation | What | Version |
|---|---|---|
| `MX/` | Mixxer clone, `/Volumes/Extreme SSD/Chimera3D_SSD/refs/Mixxer` | commit `d4673bf` "Mixxer v56: three new loops on the About page" (README build 28 Nov 2026) |
| `CH/` | Chimera clone, `/Volumes/Extreme SSD/Chimera3D_SSD/refs/chimera` | commit `4d5b19b` (Chimera 1.1.0) |
| `LOCAL/` | The user's own Mixxer working copy, `~/Desktop/Mixxer` (read-only here) | same commit `d4673bf` **plus uncommitted** `agent/director/`, `agent/toolkit/`, `agent/tests/director_e2e.py`, edits to `README.md` and `.mcp.json`; its built `Mixxer.app` is there too |

Verification: headless probes in `/Applications/Blender.app` (Blender 5.2.2 LTS, hash `d13f752e3b9c`, built
2026-09-15, the same build that `LOCAL/Mixxer.app/Contents/MacOS/Blender --version` reports). The probes ran
Mixxer's own `yours.py` (a verbatim copy in a scratch folder) and Mixxer's own `MX PointScan` node-group builder
(imported from the read-only clone with `sys.dont_write_bytecode = True`; no `__pycache__` was left in the clone).
Results are in section 1.5. The test files were synthetic (smooth gradients): real photo data compresses less
with Draco/JPEG; uncompressed sizes are exact for the given counts.

---

## 0. Decision summary

1. **Mixxer can take a custom 3D file today, but only a mesh with faces, and only inside a Look that has a
   "Your Object" input** (Point Scan / Point Cloud Scan, Memory Scan, Pixel Sort (Hand), Kaleido City with
   Pieces = 1). Formats: `.obj .fbx .glb .gltf .stl .ply .usd .usda .usdc .usdz .abc`. A file is merged into one
   mesh, its colours baked into the corner attribute `mx_model_col`, and the Look auto-fits it by its bounding box.
2. **Pure point clouds are refused**: a vertex-only PLY, a 3DGS splat PLY and a glTF POINTS file all fail with
   `ValueError: No surfaces in <file>` (verified). Even an object picked by hand falls back to the built-in bust
   when it has 0 faces (verified with Mixxer's node group).
3. **The natural Mixxer deliverable of the splat/point-cloud generator is the colored depth mesh**, not the
   cloud. Point Scan resamples any surface to 50k-90k coloured dots (verified: 90,025 dots from a 97k-triangle depth
   mesh, fitted to 0.42 m, centred, lifted to z = 0.25 m). The source photo itself can go into the "Your Picture"
   Looks (Memory Smear family, Projector Hologram, Hologram Corners/Loop), and **Memory Scan takes both the photo and
   the depth mesh** - a ready-made host for "photo -> depth mesh" output.
4. **No Gaussian-splat renderer exists anywhere in Mixxer.** Splats must be turned into a mesh (depth mesh, or one
   small triangle per splat) before Mixxer can use them.
5. Conventions Mixxer assumes: metres, Z up, the front faces -Y (the house camera sits at -Y looking +Y), engine
   EEVEE (`BLENDER_EEVEE`, Blender 5.2), 24 fps, AgX "Medium High Contrast", exposure -0.2. Origin and scale of a
   "Your Object" file do not matter (auto-fit); up axis and front do.
6. Agents drive Mixxer through (a) Blender's MCP add-on on port 9877 + `agent/mixxer_kit.py` (public repo),
   (b) `agent/render_song.py` for long renders (public), (c) the "Mixxer Director" MCP server for local models and
   (d) the `mixxer` toolkit CLI - (c) and (d) exist **only uncommitted in `~/Desktop/Mixxer`** - and (e) Chimera
   1.1.0's built-in `mixxer` Head, which calls the toolkit. **None of them has a call for loading a 3D model.**
   Chimera's Head takes one attachment, and it must be audio.
7. Mixxer's Blender: **5.2.2 LTS** (Mixxer.app is Blender 5.2.2 renamed; the add-on declares `"blender": (5, 2, 0)`).
8. Recommended Mixxer-ready file: one **core glTF 2.0 binary (GLB)**, one triangle mesh with faces, `POSITION`
   float32 + `COLOR_0` unsigned-byte normalized (linear), uint16 indices (<= 65,535 vertices), no normals, Y-up in
   the file (= Z-up, -Y front in Blender), metres. Measured 1.37 MB for a 256x192 depth grid (49,152 vertices,
   97,410 triangles) written with plain numpy, versus 2.05 MB PLY, 4.39 MB OBJ, 1.57-2.55 MB Blender's own
   exporter. Draco (needs Blender to encode) reaches 0.11-0.2 MB and Mixxer/Blender 5.2.2 decode it, but Chimera's
   chat 3D viewer cannot show Draco.
9. Smallest hook for later: a ~15-line `mixxer_kit.load_model(path)` wrapper around the existing operator
   `bpy.ops.mixxer.load_model`, then one toolkit/Director/Head command. Today, without touching Mixxer, an agent
   can already do it through `execute_blender_code` (section 6.5).

---

## 1. (a) Bringing a custom OBJ/GLB/PLY into a Mixxer scene today

### 1.1 The mechanism: "Your Object" (`MX/src/mixxer/yours.py`, added in v37)

Constants (`yours.py:16-21`):

```python
MODEL_EXTS = ('.obj', '.fbx', '.glb', '.gltf', '.stl', '.ply', '.usd', '.usda', '.usdc', '.usdz', '.abc')
PICTURE_EXTS = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.exr', '.hdr', '.webp', '.bmp', '.tga')
MODEL_INPUT = 'Your Object'
PICTURE_INPUT = 'Your Picture'
COLOUR_ATTR = 'mx_model_col'
FALLBACK = (0.72, 0.74, 0.78, 1.0)
```

Which visualizers take a model: every visualizer layer (an object in collection `MX_Visualizers` with custom
property `mx_style`, `MX/src/mixxer/viz/layers.py:6,115-118`) whose geometry-nodes modifier group (name starts
with `'MX '`, `layers.py:59-65`) has an input socket of type `NodeSocketObject` whose name **starts with**
`'Your Object'` (`yours.py:25-40`, `model_targets()`). Pictures: `NodeSocketImage` named `'Your Picture'...`
(`picture_targets()`, `yours.py:43-44`).

Three ways in (all end in the same `load_model()`):

1. **Drop the file** on the 3D viewport or the Properties editor. File handler `MIXXER_FH_model`
   (`yours.py:369-378`): `bl_import_operator = 'mixxer.load_model'`, `bl_file_extensions` = the list above;
   `poll_drop` is true only when `context.area.type in ('VIEW_3D', 'PROPERTIES')` **and** a Look with a
   "Your Object" input is on. (With no such Look, the drop does nothing for models.)
2. **The "Load a 3D Model..." button** drawn beside the "Your Object" field (`yours.py:381-405`, called from
   `MX/src/mixxer/ui.py:779-781` for every `NodeSocketObject`/`NodeSocketImage` input). It appears wherever a
   visualizer's inputs are drawn: Mixxer tab > Visualizers > **Shape & Motion**, Mixxer tab > **Preset Settings >
   Shape & Motion** (`adjust.py:723-734`), and the Studio Inspector (`logicui.py:3439,3450`). An "X" button next to
   it runs `mixxer.clear_model` (`yours.py:317-330`: sets the input to `None`, i.e. the Look's own shape).
3. **Pick any existing object** in the Object field (no colour baking, no merge; see 1.5 for what that means).

Operator `MIXXER_OT_load_model` (`yours.py:274-314`):

| Field | Value |
|---|---|
| `bl_idname` | `mixxer.load_model` (label "Load a 3D Model...", options `{'REGISTER', 'UNDO'}`) |
| `filepath` | `StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})` |
| `directory`, `files` | for drag and drop; the first file is used |
| `layer` | name of the visualizer object (e.g. `MX_Point Scan`); empty = the active layer, else the first target |
| `ident` | the socket identifier of the "Your Object" input; empty = any |
| `invoke` | runs `execute` directly when `filepath` (or `directory`+`files`) is set, else opens the file browser |
| `execute` | `_pick_target()` (`yours.py:47-61`) -> `load_model(path)` -> sets the input (`_set`, `yours.py:64-66`: `getattr(mod.properties.inputs, it.identifier).value = ob; mod.id_data.update_tag()`) -> reports `'<file> is now the Your Object of MX_<layer> (<n> faces)'` |
| failures | `'No 3D file chosen'` (WARNING), `'No Look here takes a 3D model: add Point Cloud Scan (or another Look with "Your Object") first'` (WARNING), `'Could not read <file>: <error>'` (ERROR) -> `{'CANCELLED'}` |

`load_model(path, context=None)` (`yours.py:206-258`), step by step:

1. Remember the active and selected objects, the set of objects and collections.
2. Import with Blender's own importer, **default options** (`_import`, `yours.py:182-203`):
   `.obj` -> `bpy.ops.wm.obj_import`, `.stl` -> `wm.stl_import`, `.ply` -> `wm.ply_import`, `.usd*` ->
   `wm.usd_import`, `.abc` -> `wm.alembic_import(as_background_job=False)`, `.fbx` -> `import_scene.fbx`,
   `.glb/.gltf` -> `import_scene.gltf` (the FBX/glTF add-ons are enabled if needed).
3. For every new object of type `MESH, CURVE, SURFACE, META, FONT` (others, including `POINTCLOUD`, `EMPTY`,
   armatures, are ignored): `bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True)`, then
   `me.transform(o.matrix_world)` (all object transforms baked in).
4. **Only meshes with polygons are kept** (`if len(me.polygons):`): their per-corner colours are computed
   (`corner_colours`, below), every existing colour attribute is removed, `mx_model_col` (`FLOAT_COLOR`,
   `CORNER`) is written, and the mesh is appended to one bmesh.
5. If the bmesh has no faces: `raise ValueError('No surfaces in %s' % basename)`.
6. The merged mesh is named `'MX Model · <file stem>'`; a new object of that name is created but **not linked to
   any collection** ("kept out of the scene: only the Look shows it"), with `ob['mx_model'] = <path>`.
7. All imported objects, their now-unused data and the collections the importer created are deleted; the
   selection is restored.

Colour rule (`corner_colours`, `yours.py:132-178`), per corner, linear RGBA:

1. The mesh's **active colour attribute** (else its first one) if its domain is `CORNER` or `POINT`
   (read with `foreach_get('color')`, i.e. scene-linear, whatever the storage type).
2. Else, per material slot: the material's Principled BSDF (or first node with a `Base Color`/`Color` input);
   if an **Image Texture** is found within 5 links upstream of that socket (`_material_colour`,
   `yours.py:100-129`) and the mesh has an active UV map, the picture is sampled **nearest-pixel** at each
   corner's UV (wrapped with `mod 1`), from a copy scaled to at most **1024 px** on its long side
   (`_image_pixels`, `yours.py:77-97`; sRGB 8-bit images are linearised, `yours.py:70-74`).
3. Else the socket's Base Color value (else `material.diffuse_color`).
4. Else `FALLBACK` (0.72, 0.74, 0.78). Alpha is forced to 1.

Consequences:

- **Colour detail is limited to the vertex density**: a texture finer than the mesh is reduced to one sample per
  corner. For Mixxer, vertex colours on a dense enough mesh are as good as a texture.
- The model mesh is stored **inside the .blend** (it is referenced by the modifier input), so a saved project
  renders on any Mac without the original file (also through `render_song.py`'s background Mixxers). Imported
  images end with 0 users and are dropped on save.
- My Looks (`MX/src/mixxer/presets.py`) store object inputs **by object name** (`presets.py:52-60`, applied at
  `presets.py:224-230` only if `bpy.data.objects.get(name)` exists): a My Look with a custom model, put on in
  another file, silently falls back to the Look's own shape.
- `load_picture` (`yours.py:333-366`) uses `bpy.data.images.load(path, check_existing=True)`: **the picture is
  linked by path, not packed**. A project moved to another Mac loses "Your Picture" unless the image is packed
  or copied to the same path.

### 1.2 Visualizers with a model input

| Look key (node group) | Input | Read as (`GeometryNodeObjectInfo.transform_space`) | Needs | Fit | Uses the model's colours | Presets (key - label) |
|---|---|---|---|---|---|---|
| `POINT_SCAN` (`MX PointScan`, `viz/groups_v36.py:1119-1265`) | `Your Object` (`:1130`) | `RELATIVE` (`:1202`) | Face Count > 0.5, else the built-in bust (`:1206`) | biggest bbox side -> 0.42 m x Scale, centred on the bbox centre, then lifted to z = 0.25 x Scale (`:1215-1219`) | **yes**: named attributes `Col`, `Color`, `mx_model_col` (last one found wins, so Mixxer's bake wins) else `Object Colour` (`:1221-1224`) | `CC_POINTSCAN` Point Cloud Scan (`defaults_list.py:2127`), `CC_POINTEMBERS` Rising Scan (`:2140`), `CC_MEMORYSCAN` Memory Scan = Point Scan + Memory Smear (`:2519`) |
| `PIXEL_SORT` / `PIXEL_HAND` (`MX PixelSort`, `viz/groups_v33b.py:752-...`) | `Your Object` (`:762`) | `ORIGINAL` (`:825`) | Face Count > 0.5, else a noisy icosphere "stone" (`:827-835`) | biggest side -> 2 x Size (Size 1.3 in Pixel Sort, 1.33 in Pixel Sort Hand), centred at the origin | no (streak colour by height `hc = clamp(z/(2.4 Size) + 0.5)`, by surface `SORT`) | `BN_PIXELHAND` Pixel Sort Hand (`defaults_list.py:215`, its Your Object pre-set to Mixxer's baked hand), `BN_MELTDOWN` Melt Down (`:260`), Melt Down HUD, Melt Down Scope, `WF_BLOODSORT` Blood Signal |
| `KALEIDO_CITY` (`MX KaleidoCity`, `viz/groups_v37.py:101-...`) | `Your Object` (`:129`), only with `Pieces` = 1 | `ORIGINAL` (`:71-74`) | **Point** Count > 0.5 (`:239-241`) | centred on its bbox, longest side -> 2.7, then x Monkey Size x (0.85 + 0.25 min(level,1)) (`:232-238`); copied `Copies` x `Monkeys` times, each copy cut to its wedge | no (surface `KALEIDO`) | `BN_PENTAGON` Monkey Pentagon (`defaults_list.py:47`), `BN_OCTAGON` Monkey Octagon (`:63`) |

Look framings (for checking a model in context): Point Scan `_cam(mode=2, radius=1.5, height=0.42, target_z=0.24,
lens=50.0, drift=0.08, shake=0.0, punch=0.02)` (`viz/looks_v36.py:126-137`, layer at the origin); Pixel Sort layer at
`(0, 0, 1.5)`, camera mode 1, radius 8.5, lens 35 (`viz/looks_v33b.py:102-115`); Pixel Sort Hand camera radius 4.0,
height 1.25, lens 50 (`viz/looks_v37.py:254-279`); Kaleido City from straight above (radius 1, height 14, lens 35;
`viz/looks_v37.py:81-93`).

Which presets exist depends on the build (the README counts 498 presets with the FX Playlist package; the local
toolkit guide reports 366 in `LOCAL/Mixxer.app`). Look them up at run time (`mk.presets('scan')`,
`mixxer search scan --kind preset`) or check `mk.inputs(viz)` for an input named `Your Object`.

### 1.3 Other routes for a mesh that is already in the scene

| Route | How it reads the object | Notes for Chimera3D assets |
|---|---|---|
| Plain **File > Import** (Mixxer is Blender) | an ordinary object, lit by the set (EEVEE) | not audio-reactive by itself; Mixxer's Audio Reactions only target visualizer layers, but StemSync-style drivers on `AUDIO_CTRL` work on any object (section 3.5) |
| **SDF Morph** Look (`MX SdfMorph`), inputs `Shape A` / `Shape B` (`groups_v37.py:425-426`) | `ORIGINAL`, scaled by `Size A`/`Size B` (default 1.0), **no fit**; `Mesh to SDF Grid` voxel 0.045 m, band 14 (`:429,461-462`); blended in a cube of half-size `Box` = 1.6 m round the origin (`:431`) | needs closed (watertight) meshes inside +-1.6 m; an open depth mesh gives a poor SDF. Not named "Your Object", so no drop/load button: pick the object. Preset `BN_MORPH` Morph Anything (`defaults_list.py:81`) |
| **Symbiote** Look, inputs `From` / `To` (`groups_v37.py:1229-1230`) | `From`: used if Face Count > 0.5, else a cube (`:1279-1281`); `To` scaled by `To Size` | goo grows from `From` to `To`; preset `BN_SYMBIOTE` (`defaults_list.py:166`) |
| **Logo / Spline** (`MX Spline`, input `Curve`, `groups_extra.py:126`) - "Use Selected Object" | curves/text, or a **mesh followed along its outline edges**; `Fit Width` 7 m, `Upright` | a depth mesh's outline is just its border: not useful |
| **Pyro & Smoke**, Emitters: Object (`Emitter Object`, `groups_extra.py:429,467`) | every vertex (or curve point) is a flame/smoke jet (`RELATIVE`) | only for a handful of points |
| **Kinetic** (bundled Sanctus add-on) > Sync to the Music: **Ball Action on the Music**, Glow on the Music, Material FX on the Music (`MX/src/mixxer/kinsync.py:119-170,444-480,554-570`) | the **selected** object (a model, a logo, a visualizer) becomes CC Ball Action balls; motion driven `'%.6f * clamp(r + a * c * g, 0, 1.5)'` with `mx_rest`/`mx_amount` knobs on the proxy | works with any imported mesh, UI only (no kit call) |

### 1.4 The picture route: "Your Picture"

The generated photo can feed Mixxer directly, with no 3D step:

- **Memory Smear** (`MX MemorySmear`, `viz/groups_v36.py:367-510`; input `Your Picture` at `:380`): a grid of
  `Columns` (480) x `rows` points, `rows = max(round(Columns / aspect), 8)` with `aspect = width / height` of the
  picture; **depth from brightness**: `R = clamp(0.9 - 0.8 x luminance)` (luminance = dot(rgb, (0.2126, 0.7152,
  0.0722))), distance `d = Near + R x (Far - Near)` (Near 4.0 m, Far 6.5 m: dark = far); pixels with **alpha < 0.5
  are cut** (`mxs_cut`); pulled into hanging curtains by `Pull` 2.5 x (1 + kick x `Kick Pull` 0.8); the camera
  lifted by `Lift` 0.35 + min(bass, 1.5) x `Bass Lift` 0.6. Presets: `CC_MEMORYSMEAR` Memory Smear
  (`defaults_list.py:2007`), `CC_MEMORYCRUMBLE` Crumbling Memory (`:2016`), `CC_SMEARTAPE` Taped Memory (`:2028`),
  `CC_SMEARCRT` Memory on CRT (`:2034`), `CC_SMEARRAYS` Memory Rays, `CC_SMEARKALEIDO` Memory Kaleidoscope
  (`:2046`), `CC_SMEARDITHER` Dithered Memory.
- **Projector Hologram** (`BN_HOLOGRAM`, `defaults_list.py:143`), **Hologram Corners** / **Hologram Loop**
  (`BN_HOLOCORNERS`, `BN_HOLOLOOP`, `:2410,2416`): the picture thrown as slices of light (input
  `Your Picture`, `groups_v37.py:1026`, `groups_v38.py:315`).
- **Memory Scan** (`CC_MEMORYSCAN`, `defaults_list.py:2519-2530`): `look='POINT_SCAN', plus=['MEMORY_SMEAR']`,
  layer inputs `Point Scan: Dot Size 0.0016, Points 90000` and `Memory Smear: Snare Dissolve 0.45, Near 3.0,
  Far 5.5, Photo Flash 0.2`, the smear placed at `(0.0, -1.5, 0.42)`. **The photo goes into Your Picture and the
  depth mesh made from the same photo into Your Object**: the best existing host for the Chimera pipeline.

Operator: `bpy.ops.mixxer.load_picture(filepath=..., layer=..., ident=...)` (`yours.py:333-366`), same target
rules as models. Remember it links the image by path (1.1).

### 1.5 Verified behaviour (Blender 5.2.2, Mixxer v56 code)

What Blender 5.2.2's importers produce with **default options** (what `load_model` calls):

| File | Object(s) after import | Colour attribute | Notes |
|---|---|---|---|
| PLY, vertex-only, `float x y z` + `uchar red green blue` (ASCII or binary) | MESH, 3000 verts, **0 faces** | `Col`, POINT, FLOAT_COLOR | PLY importer: forward Y, up Z (no axis change), `import_colors='SRGB'` (uchar read as sRGB), `import_attributes=True` |
| 3DGS PLY (`x y z nx ny nz f_dc_0..2 opacity scale_0..2 rot_0..3`) | MESH, **0 faces** | none | extra properties imported as POINT FLOAT attributes `f_dc_0..2, opacity, scale_0..2, rot_0..3` and `normal` (FLOAT_VECTOR) |
| PLY with faces (Blender's exporter: `uchar red green blue alpha`, `float s t`, `list uchar uint vertex_indices`) | MESH with faces | `Col`, POINT, FLOAT_COLOR | UV map `UVMap` from `s t` |
| OBJ with `v x y z r g b` | MESH, object rotated 90 deg about X (Y-up file -> Z-up) | `Color`, POINT, FLOAT_COLOR | OBJ importer default forward -Z, up Y; Blender writes these colours as **sRGB** floats (`v -1 0 0.2728 0.0000 0.0000 0.2510` for sRGB 0.25) |
| GLB with `COLOR_0` | MESH | `Color`, **CORNER**, BYTE_COLOR | stored 8-bit whatever the accessor type (ubyte or ushort); a material wired `Vertex Color -> Base Color` is created even when the file has none (`DefaultMaterial`) |
| GLB with `KHR_materials_unlit` + `COLOR_0` | MESH | `Color` | material = Emission(Vertex Color) mixed with Transparent by `Is Camera Ray`: shadeless in plain Blender |
| GLB written with `export_yup=False` | MESH lying on its back (bbox y -1.5..0, z -0.3..0.3) | | the importer always assumes Y-up: never write Z-up GLBs |
| glTF POINTS (Blender export with `use_mesh_vertices=True`) | MESH with 0 faces and `Color`, or with `import_point_as_pointcloud=True` a POINTCLOUD whose **colour is dropped** (only `position`) | | Blender's exporter does not Draco-compress POINTS (same 4,000,768 B with and without) |
| GLB with Draco (`KHR_draco_mesh_compression`) or meshopt (`EXT_meshopt_compression`) | MESH, colours intact | | both decode in Blender 5.2.2 |
| GLB with `KHR_mesh_quantization` (int16 normalized positions, node scale/translation) | MESH, correct world bbox | | the object comes in with the node's (non-uniform) scale and offset; `load_model` bakes it |

`load_model()` (Mixxer v56, verbatim copy) on the same files:

| Input | Result |
|---|---|
| vertex-only PLY (ASCII, binary), 3DGS PLY, glTF POINTS (default or Draco) | `ValueError: No surfaces in <file>` |
| point cloud written as **one small triangle per point** (PLY) | OK: 9,000 verts / 3,000 faces; 200k points -> 600,000 verts / 200,000 faces in 0.08 s |
| depth mesh as PLY / OBJ / GLB / GLB+Draco / GLB+meshopt / core GLB (numpy) / KHR_mesh_quantization GLB | OK, 97,410 faces, world bbox exact (Z-up kept), mean linear colour within 0.01 of the source |
| depth mesh, textured GLB (JPEG or WebP `baseColorTexture` + UV), textured OBJ+MTL+PNG | OK, colours sampled from the texture (mean linear 0.291-0.308 vs 0.310 from vertex colours) |
| merged object | not in the scene (`users_collection` 0), `mx_model` = the file path |
| time | 0.03-0.11 s for a 97k-triangle mesh, 0.19 s for 200k triangles (Draco) |

Mixxer's own `MX PointScan` group (built from the clone, `Points` 90000, `Dot Size` 0.0016 as in `CC_POINTSCAN`,
audio inputs empty):

| Your Object | Dots | Unflung dots' bbox size (x, y, z) m | Unflung centre (x, y, z) | Dot radius |
|---|---|---|---|---|
| none (the bust) | 90,000 | 0.400, 0.220, 0.675 | 0, 0, 0.077 | 0.00127-0.00188 |
| depth mesh 2.666 x 0.8 x 2.0 m, vertex colours, via `load_model` | 90,025 | **0.420**, 0.149, 0.315 | 0, 0.002, **0.250** | same |
| same, `Scale` 2 | 90,025 | 0.840, 0.298, 0.630 | 0, 0.003, 0.500 | same |
| 200k one-triangle-per-point cloud via `load_model` | 90,232 | 0.419, 0.125, 0.315 | 0, 0, 0.250 | same |
| faceless 200k PLY picked directly (no `load_model`) | 90,000 | identical to the bust | | |

Per-frame evaluation of `MX PointScan` (median of 12 frames, M4 Pro, plain Blender 5.2.2): bust 10.9 ms; 97k-tri
depth mesh 10.4 ms; 200k-tri cloud 10.6 ms; 500k quads 11.7 ms; 1M quads 13.4 ms. **Face count barely matters
for Point Scan**; file size and transfer matter more. (Kaleido City is different: it instances the model
`Copies` x `Monkeys` times, so keep models for it small, about 20k faces.)

Measured file sizes (depth grid 256 x 192 = 49,152 vertices, 97,410 triangles; synthetic smooth colours):

| Format | Bytes |
|---|---|
| OBJ, `v x y z r g b`, no UV/normals (Blender exporter) | 4,390,484 |
| GLB, Blender exporter, vertex colours + normals + UV | 2,551,712 |
| PLY binary, vertex colours + UV (Blender exporter) | 2,446,316 |
| PLY binary, vertex colours, no UV | 2,053,066 |
| GLB, Blender exporter, no normals | 1,961,740 |
| GLB, Blender exporter, no normals, no UV | 1,568,376 |
| **GLB core written with numpy: float32 POSITION, ubyte COLOR_0, uint16 indices** | **1,371,748** |
| GLB core, ushort COLOR_0 (Blender keeps 8-bit sRGB, but glTF colours are linear: 8-bit linear bands dark photos, 16 bits land within 0.5/255 in sRGB, so phase 3 chose this one) | 1,568,356 |
| GLB `KHR_mesh_quantization` (int16 positions), ubyte colours | 1,175,284 |
| GLB textured (1024x768 JPEG q75 + UV), Blender exporter | 2,205,088 |
| GLB meshopt, no normals/UV (Blender exporter) | 726,192 |
| GLB Draco, with normals + UV | 203,804 |
| GLB textured JPEG + Draco, no normals | 113,920 |
| GLB Draco, no normals/UV | 112,480 |
| GLB textured WebP + Draco | 92,956 |

Point clouds, 200,000 points: PLY binary xyz + uchar rgb 3,000,180 B (15 B/point); glTF POINTS 4,000,768 B;
one-triangle-per-point PLY 11,600,239 B; same as GLB Draco 3,063,124 B.

### 1.6 What works well (conclusions for (a))

- **Formats that work**: GLB (incl. Draco, meshopt, KHR_mesh_quantization, JPEG/WebP textures), PLY with faces,
  OBJ (+MTL/PNG), STL (no colour), FBX, USD, Alembic. GLB is also what Chimera's other 3D Heads produce
  (`model/gltf-binary`: `CH/heads/hunyuan3d-mac`, `hunyuan3d-mesh`, `room-3d`, `rig-transfer`) and the only 3D
  type Chimera's chat serves as a model (`CH/app/api_chat.go:611-616`).
- **Formats that fail**: anything without faces (point clouds, splats). STL carries no colour (grey fallback).
- **Polycount**: Point Scan always shows `Points` dots (50,000 by default, 90,000 in the presets) whatever the
  mesh, so 20k-130k triangles is plenty; above that only the file grows. The colour detail is one sample per
  corner, so for a photo-derived mesh about 30k-65k vertices (e.g. a 256 x 192 grid) matches 90k dots.
  Pixel Sort: streak count is per square metre after the fit, independent of the face count (Pixel Sort Hand's own
  hand is 69,756 faces, README v38). Kaleido City: <= 20k faces.
- **Size**: Chimera carries at most 32 MiB per file, 64 MiB per step, 48 MiB of step input
  (`CH/app/plugins.go:49-51`; the mixxer Head itself caps at 31 MiB / 62 MiB, `CH/app/heads/mixxer/run.py:57-58`).
  A 100k-triangle coloured depth mesh is 1.4 MB as core GLB.

---

## 2. (b) What Mixxer expects of an asset, and what renders well

| Topic | Mixxer's convention | Source |
|---|---|---|
| Units | metres (Blender default). House camera: radius 11 m, height 1.2 m, looks at z 0.4 m, lens 32 mm, clip 0.05-600 m, sensor 36 mm; floor (house sets) a 120 m plane at z = -1.6 centred at y = +10 | `viz/scene.py:271-289` (`CAM_KNOBS`), `:312`, `:180-195` |
| Up axis | **Z up** | stage, every Look |
| Front | **-Y**: the camera rig sits at y = -radius looking toward +Y (`drive(cam, 'location', ..., -R*(1-p*clamp(k*kg,0,1.2)-z*dp))` on Y); tunnel mode (3) looks down +Y; Point Scan's bust has its eyes and mouth at y < -0.06; Pixel Sort culls by normal.y (`Back Cull`) | `viz/scene.py:332-336`, `groups_v36.py:1185-1188`, `groups_v33b.py:846-847` |
| Origin / scale | irrelevant for "Your Object" (bbox fit, 1.2); relevant for plain imports and SDF Morph (object space, no fit, +-1.6 m box) | 1.2, 1.3 |
| Height mapping | Point Scan picks each dot's spectrum band by its **height share** in the model: band = h x (Bands - 1) x 0.6 (lows at the bottom); so a model must be upright | `groups_v36.py:1254-1256` |
| Colours | attribute colours are read scene-linear; Point Scan's surface "Scan Dots" is shadeless: emission = `mx_col` x `MX Scan Tint` (#dfe8ff) x `mx_glow` x `MX Glow` on a black BSDF, so **vertex colours show as they are** (an unlit photo's colours are right) | `viz/surfaces_v36.py:237-247` |
| Colour encodings in files | glTF `COLOR_0` = linear (spec; Blender reads it as linear); PLY `uchar red green blue` = sRGB (importer `import_colors='SRGB'`); OBJ `v x y z r g b` = sRGB floats | 1.5 |
| Materials | ignored for rendering inside a Look (the Look's own surface draws); used only as a colour source when the mesh has no colour attribute | `yours.py:132-178` |
| Normals / winding | not needed by Point Scan (dots on both sides). Pixel Sort roots need normal.y < `Back Cull` (0.25; 0.45 in the Hand) and normal.z > `Top Only` (-1; 0.22 in the Hand): **faces must face the camera (-Y)** or no streaks grow | `groups_v33b.py:843-847` |
| Topology | faces required; one merged mesh; extra objects/curves are merged too | `yours.py:221-238` |
| Naming | the result is `MX Model · <file stem>`, path in `ob['mx_model']`; file names should be short ASCII | `yours.py:236,257` |
| Reserved names | Mixxer finds its own data by name and reuses an existing datablock of that name: objects `MX_CamCtrl`, `MX_CamTarget`, `MX_CamPivot`, `CAM_Mixxer`, `MX_Floor`, `FX_Fog`, `AUDIO_CTRL`, `MX_DATA_Chan/Spec/Wave`, lights `L_Key_Top`, `L_Rim_Accent_L/R`, `L_Strobe`, `L_Kicker_Cool`; collections `MX_Visualizers`, `MX_Stage`, `MX_Camera`, `MX_Control`, `MX_Data`, `MX_Env`; materials starting `MX_Viz`/`MX_Label` get the chord colours keyed (`scenes.py:181-202`); any node group named `MX ...` on a modifier is taken for a visualizer (`layers.py:59-65`). **Chimera3D must never name a datablock `MX_*`, `MX *`, `L_*`, `CAM_*`, `FX_*` or `AUDIO_CTRL`** - use `C3D_` | `viz/scene.py`, `layers.py`, `scenes.py` |
| Engine | **EEVEE** (`r.engine = 'BLENDER_EEVEE'`), `taa_render_samples` 48, viewport 16, volumetrics tile 8 / 64 samples / end 120 m, ray tracing `SCREEN`, view transform **AgX**, look `AgX - Medium High Contrast`, exposure -0.2, compositor on (bloom 0.45 threshold 0.85, dispersion 0.014, vignette 0.5, grain) | `viz/scene.py:385-414,421-...` |
| Cycles | optional: Mixxer setting `out_engine` (EEVEE "fast" / Cycles "slow, finest"; Final = 64 samples EEVEE / 512 Cycles); FX Playlist simulation presets and the fisheye BPM cameras render in Cycles | `props.py:144-149`, README v20 |
| Output | 1920 x 1080 at 100 %, **24 fps**; MP4 H.264 + AAC 320 kbps 48 kHz into `~/Movies/Mixxer/<song>/<song>_`; the default **Transparent** set (`film_transparent`) switches to QuickTime ProRes 4444 + PCM with alpha | `output.py:40-72`, `viz/envs.py:350-359`, README "Quick start" 6 |

What makes a photo-derived asset look good in Mixxer (Point Scan / Memory Scan):

1. **Cut the rubber sheet.** A single-view depth mesh stretches triangles across depth jumps (foreground to
   background). Point Scan spreads dots by area, so those long triangles become streaks of dots in the air. Delete
   triangles whose depth step between corners exceeds a threshold, or whose normal is nearly perpendicular to the
   view ray.
2. **Crop to the subject** (use the photo's matte/alpha or a depth cut-off). The fit uses the biggest bounding-box
   side, so a wide background plane shrinks the subject to a fraction of 0.42 m.
3. **Keep the depth extent below the width/height** (compress depth if needed): a deep Y extent becomes the
   biggest side and shrinks everything.
4. **Upright, front toward -Y.** Height drives the spectrum mapping; the house camera, the Point Scan camera and
   Pixel Sort's culling all assume a -Y front.
5. **Unlit albedo colours** (the photo itself), linear in GLB. Shadeless dots show exactly these colours, tinted by
   #dfe8ff.
6. For Pixel Sort: consistent winding with normals toward -Y.
7. For Memory Smear ("Your Picture"): a PNG with **alpha** removes the background (alpha < 0.5 cut); brightness is
   used as depth (dark = far), so a photo with a bright subject on a dark background works best.

---

## 3. (c) Presets/visualizers that can host a point cloud or splat, and how audio drives objects

### 3.1 Point Scan (the point-cloud host)

`MX PointScan` inputs (group defaults; the Look `POINT_SCAN` and preset `CC_POINTSCAN` overrides in brackets):

| Panel | Input | Default | Range |
|---|---|---|---|
| Scan | Points | 50000 [Look 50000; CC_POINTSCAN 90000] | 100-1,000,000 |
| | Dot Size | 0.0034 [CC_POINTSCAN 0.0016] | 0.0001-0.1 |
| | Scale | 1.0 | 0.05-20 |
| | Your Object | none | object |
| | Object Colour | (0.72, 0.74, 0.78, 1) | colour, used when the object has no colours |
| Streaks | Stream Share | 0.35 [Look 0.22] | 0-1 |
| | Bass Share | 0.3 [0.25] | 0-2 |
| | Strength | 1.2 [0.35] | 0-20 |
| | Kick Fling | 0.8 [0.6] | 0-10 |
| | Noise Scale | 60 | 0.1-500 |
| | Mask Scale | 5 | 0.1-100 |
| | Mask Drift | 0.05 | 0-5 (per second) |
| | Snare Re-roll | 0.4 | 0-10 |
| | Direction | 0 | 0 sideways (+-X), 1 up (+Z), 2 toward the camera (-Y) |
| Light | Hit Glow 0.4, Snare Hits 0.7, Rest 1.0, Band Glow 0.3, Curve 1.8, Drop Glow 0.8 | | |
| Look | Material (surface `SCANDOTS`), Seed 0 | | |

How it consumes geometry (`groups_v36.py:1199-1229`): `ObjectInfo(RELATIVE)` -> Realize -> if Face Count > 0:
`Distribute Points on Faces (RANDOM)` with density `Points / max(sum of face areas, 1e-6)` (so about `Points`
dots, uniform per area) -> `pos' = (pos - bbox_centre) x fit + (0, 0, 0.25 x Scale)`, `fit = 0.42 x Scale /
max(dx, dy, dz)` -> colour `mx_col` = model colour x random(0.85..1.08) -> height share `mxs_h`.

How the music moves it (`groups_v36.py:1230-1263`):

```
bass  = mean of ch_bass at frame - q*FPS/8, q = 0..3          (half a second, _bass_avg)
kick  = min(smoothed ch_kick, 1.5)
share = clamp(min(bass, 1.5) * BassShare + StreamShare)
thr   = 0.32 + 0.36 * share
w     = 1.18 + t_seconds * MaskDrift + floor(floor(beat) * 0.5) * SnareReroll     (a new mask every other beat)
moves = noise4D(pos / Scale, scale MaskScale, detail 5, roughness 0.7, W = w).Fac < thr
amt   = (2 * noise(pos, NoiseScale, detail 2).Fac - 1) * Strength * (1 + KickFling * kick) * moves
offset = amt along +-X (Direction 0, both ways) | |amt| along +Z (1) | |amt| along -Y (2)
radius = random(0.27..0.40) * DotSize * 2.94
lvl   = min(max(spectrum(Source, frame, band = mxs_h * (Bands-1) * 0.6), 0) ^ Curve, 1.3)
hit   = clamp(smoothed ch_snare * SnareHits + React-To channel, 0, 1.5)
glow  = (lvl * BandGlow + Rest + hit * HitGlow) * (1 + smoothed ch_drop * DropGlow)
```

### 3.2 Other hosts

- **Memory Scan** (`CC_MEMORYSCAN`): Point Scan + Memory Smear in one preset; Your Object + Your Picture (1.4).
- **Memory Smear family, Projector Hologram, Hologram Corners/Loop**: the photo itself (1.4).
- **Pixel Sort / Pixel Sort Hand**: streaks hanging off any faced mesh (1.2); `Density` streaks per square metre
  (Pixel Sort Look 24, the Hand 26,000), lengths `Length + Band Length x level + Kick Melt x kick`.
- **Kaleido City (Pieces 1)**: the model kaleidoscoped (1.2).
- **SDF Morph, Symbiote, Kinetic Ball Action / Glow / Material FX**: object pickers or the selection (1.3).
- **Pyro & Smoke**: an object's vertices as jets (1.3).
- **No splat support**: nothing in `MX/src` reads 3DGS attributes or draws splats (searched for splat, gaussian,
  `f_dc`). The only point rendering is geometry-nodes point clouds (`Set Point Radius`), which EEVEE draws as
  round dots (Point Scan). A mesh without faces draws nothing (`MX/src/mixxer/bake.py:37-38` says so).

### 3.3 How audio reactivity reaches objects

1. **Inside visualizers (geometry nodes)**: the song is baked once into hidden data meshes `MX_DATA_Chan`
   (channels per frame), `MX_DATA_Spec` (64-band spectra per stem), `MX_DATA_Wave` (waveforms per stem,
   attributes `wave_<stem>`) in collection `MX_Data`; every visualizer group has inputs `Spec Data`, `Wave Data`,
   `Chan Data`, `Start Frame`, `FPS`, `Wave Rate` (8000), `Bands` (64) wired by `layers.wire_data()`
   (`layers.py:68-90`) and menus `Source`, `React To`, `Waveform`. Nothing runs in Python at render time.
2. **On objects, lights, materials (drivers)**: the empty `AUDIO_CTRL` (collection `MX_Control`, hidden) holds one
   custom property per channel, **keyed on every frame**, plus `<channel>_gain` (0-4, default 1). Mixxer's Audio
   Reactions (`viz/modulate.py`) add simple-expression drivers (no Auto Run needed):
   `value = b + a * c * g` with `c = AUDIO_CTRL["<ch>"]`, `g = AUDIO_CTRL["<ch>_gain"]`,
   `b = obj["mxm_<id>_b"]`, `a = obj["mxm_<id>_a"]` (`modulate.py:119-127`), on targets `input:<socket name>`,
   `mat:MX Glow` / `mat:MX Base Glow` / `mat:MX Gamma`, `obj:scale` / `obj:rot_z` / `obj:loc_z`
   (`modulate.py:14-16`); default amounts: rot_z 0.35 (0.25 for `*_acc`/`beat`), scale 0.15, loc_z 0.4
   (`modulate.py:81-89`). They apply to visualizer layers only, but the same driver works on any object.
   Lights: `W * (rest + re * clamp(ch * chg, 0, 1.5)) * (1 + 0.25 * drop)` (`viz/scene.py:253`).
3. **Channels** (StemSync contract, README "StemSync compatibility"): `kick, snare, hats, drums, bass, bass_hit,
   vocals, vocals_gate, other` (or `guitar`/`keys`) `+ _hit, mix, kick_acc, beat` (0 = bar 1), `beat_pulse,
   bar_pulse`; Mixxer adds `bar, drop, build, energy, section, bright, width, vocals_pitch, intensity` (0-1),
   `feel` (0.5/1/2), `feel_bar`; with Split Drums `toms, cymbals`; with only a full mix `kick, snare, hats, bass,
   mids, highs, level, mix`. Hits peak on the frame of the sound. `AUDIO_CTRL["mx_channels"]` lists them,
   `AUDIO_CTRL["mx_bpb"]` is beats per bar.

For the plain-Blender path: the same contract can be rebuilt without Mixxer from `mixxer envelopes <song> --fps 24
--out song.json` (local toolkit; 0..1 per frame per channel, plus beats, downbeats, sections) by keying an
`AUDIO_CTRL` empty and adding `b + a*ch*g` drivers on the asset.

---

## 4. (d) How an agent tells Mixxer what to do

### 4.1 Route 1 (public repo): Blender's MCP add-on + `mixxer_kit.py`

```
MCP client  <stdio>  agent/mcp/mixxer-mcp-server.sh  <TCP localhost:9877>  Blender Lab's MCP add-on inside Mixxer
```

- `Open Mixxer for Claude.command`: finds `Mixxer.app` (beside the folder, `/Applications`, `~/Applications`,
  `~/Desktop/Mixxer/Mixxer.app`), refuses if Mixxer is already open without the door, then runs
  `MIXXER_MCP_PORT=9877 Mixxer.app/Contents/MacOS/Mixxer --online-mode --python agent/mcp/mixxer_mcp.py`
  (line 30) and waits for the port. Log: `$TMPDIR/mixxer_for_claude.log`, lines start `MIXXER_MCP`.
- `agent/mcp/mixxer_mcp.py`: installs `blender_mcp_addon-1.0.3.zip` (Blender Lab "MCP", GPL-3.0-or-later) into
  Mixxer's own extensions folder (`bl_ext.user_default.mcp`), enables it for this session only, sets host
  `localhost`, port 9877 (or `$MIXXER_MCP_PORT`, or `-- --port N`), starts the server, writes
  `~/Library/Application Support/Mixxer/mcp_session.json` (port, pid, since). Refuses without
  `bpy.app.online_access`. Headless: `Mixxer --app-template Mixxer -b --online-mode --python mixxer_mcp.py
  --command blender_mcp --port 9877`. Also `--status`, `--install`, `--remove`.
- `agent/mcp/mixxer-mcp-server.sh`: exports `BLENDER_MCP_PORT=${MIXXER_MCP_PORT:-9877}`,
  `BLENDER_MCP_HOST=${MIXXER_MCP_HOST:-localhost}`, `BLENDER_PATH` = Mixxer's Blender; runs, first found:
  `$BLENDER_MCP_SERVER`; the bundled `agent/mcp/server` (blender-mcp 1.0.0, mcp 1.27.0) on Mixxer's Python 3.13;
  the Claude desktop Blender connector; `blender-mcp` on PATH. `MX/.mcp.json` registers it as server `mixxer`.
- MCP tools (26, from `agent/mcp/server/blmcp/tools/`): `execute_blender_code`, `execute_blender_code_for_cli`,
  `get_blendfile_summary_{datablocks, missing_files, of_linked_libraries, path_info, usage_guess}` (each also
  `_for_cli`), `get_object_detail_summary`, `get_objects_summary`, `get_python_api_docs`,
  `get_screenshot_of_area_as_image`, `get_screenshot_of_window_as_image`, `get_screenshot_of_window_as_json`,
  `jump_to_tab_by_name`, `jump_to_tab_by_space_type`, `jump_to_view3d_object_by_name`,
  `jump_to_view3d_object_data_by_name`, `render_thumbnail_to_path`, `render_viewport_to_path`, `search_api_docs`,
  `search_manual_docs`.

`agent/mixxer_kit.py` (v1.2, "Written for Mixxer v56"): loaded inside Mixxer through `execute_blender_code`:

```python
import sys, importlib
sys.path.insert(0, '/Users/<you>/Desktop/Mixxer/agent')
import mixxer_kit as mk; importlib.reload(mk)
result = mk.status()        # every call returns plain data; assign to `result`
```

| Group | Calls (file line) |
|---|---|
| where am I | `status()` (155), `songs(root=None)` (200), `moments()` (226), `help()` (145) |
| a song | `open_song(path)` (257, async: poll `status()['busy']`), `song_sources(folder)` (269), `relink_song(folder, search=(), write=False)` (282), `open_song_folder(folder)` (325) |
| whole scenes | `presets(search='', artist=None, limit=60)` (355), `preset(key)` (372), `put_on(key)` (396, needs a song), `looks()` (419), `put_look(key)` (424), `environments()` (437), `put_environment(key)` (442), `accents()` (451), `set_accent(key)` (461), `my_looks()` (470), `save_look(name, overwrite=False)` (476), `put_my_look(name)` (487) |
| Preset Settings | `controls(section=None, quiet=False, limit=400)` (591), `set_control(ref, value)` (640), `masters(hue, saturation, glow)` (679), `reset_colours()` (699) |
| one visualizer | `visualizers()` (707), `inputs(viz)` (729), `set_input(viz, name, value)` (777), `material(viz)` (796), `set_material(viz, knob, value)` (817) |
| music | `channels()` (838), `reactions(viz)` (843), `react(viz, target, channel, amount=None)` (862), `set_reaction(viz, id, base, amount, channel)` (877), `unreact(viz, id)` (894) |
| camera, grade | `camera()` (904), `set_camera(**knobs)` (922), `grade()` (949), `set_grade(**values)` (955; keys `exposure, look, bloom, threshold, saturation, vignette, grain, dispersion`) |
| time | `goto(seconds/frame/bar/section)` (967), `play(from_start=False)` (998), `stop()` (1003) |
| out | `shot(path=None, percent=50, frame=None)` (1041), `render_settings(width, height, percent, start, end, folder, samples)` (1074), `render_frame(path, frame, percent)` (1117), `save_project(path)` (1124), `long_render(out, name, start, end, percent, size, samples, chunk=240, min_free_gb, delete_frames, dry_run)` (1162), `long_render_status()` (1208), `stop_long_render()` (1241) |
| helpers | `_op(op, *args, **kw)` (79: runs an operator in the 3D view's context), `undo_push(message)` (88) |

There is **no kit call for "Your Object" or "Your Picture"**; `set_input(viz, 'Your Object', obj)` works if `obj`
is already a `bpy` object.

### 4.2 `agent/render_song.py` (public repo): long renders

```
python3 agent/render_song.py "/path/project.blend" [--out DIR] [--name NAME] [--start N] [--end M] [--chunk 240]
    [--percent P] [--size WxH] [--samples S] [--app PATH] [--min-free-gb 10] [--retries 1] [--stall-minutes 60]
    [--frames-only] [--encode-only] [--delete-frames] [--dry-run]
```

- Renders the **saved** .blend (never saves it) in chunks of `--chunk` frames, each by a fresh
  `Mixxer --app-template Mixxer -b <blend> --python render_song.py -- --mx-inner <probe|frames|encode> <job.json>`.
- Frames: `<out>/<name>_frames/f_%04d.png` (RGB 8-bit, or RGBA 16-bit when the project is transparent;
  compression 15; `use_overwrite=False`, so a rerun resumes). Free space checked before each chunk.
- Encode: an image strip over the project's own sound strips; MP4 H.264 (`constant_rate_factor='HIGH'`,
  `ffmpeg_preset='GOOD'`) + AAC 320k 48 kHz stereo, or QuickTime ProRes 4444 + PCM when transparent
  (`render_song.py:55-58`); checked (picture, sound, length).
- Files: `<out>/<name>.mp4|.mov`, `<name>_render.json` (state), `<name>_render.log`, `<name>_render.lock`
  (pid); prints `RENDER ...` lines; exit 0 done, 1 failed (rerun to resume), 130 stopped. Default `--out`: the
  project's output folder (`~/Movies/Mixxer/<song>/`).
- On this Mac: pass `--out "/Volumes/Extreme SSD/Chimera3D_SSD/renders/<job>"` and `--delete-frames` (a 4-minute
  song at 1080p is 10-20 GB of PNGs), then remove any `._*` files left there.

### 4.3 Route 2 (only in `LOCAL/`, uncommitted): Mixxer Director, an MCP server for local models

`LOCAL/agent/director/` (README dated 5 Dec 2026): `server.py` (MCP over stdio, or HTTP with
`mixxer-director.sh --http 8765`) talks to `director_inapp.py` inside Mixxer through the same door (port 9877;
`MIXXER_DIRECTOR_LAUNCH=gui|headless|never`), built on `mixxer_kit`. 19 tools: `make_visualizer(song_path,
prompt, intensity)`, `load_song`, `search_styles(query, kind)`, `apply_preset`, `add_effect`, `edit_effect`,
`remove_effect`, `adjust(setting, value)`, `describe_scene`, `preview(at, size)`, `render_video(quality)`,
`render_status`, `swap_part`, `song_info`, `undo`, `preset_controls`, `set_preset_control`, `save_look`,
`mixxer_status`; `MIXXER_DIRECTOR_TOOLS=lite` gives 10 of them. `local_agent.sh` lets an Ollama model drive it
(tested with qwen3.5:2b, hydra:1.0 (Qwen3 4B), frob/ternary-bonsai-2.5). `LOCAL/.mcp.json` registers it as
`mixxer-director`. No model-loading tool.

### 4.4 Route 3 (only in `LOCAL/`, uncommitted): the `mixxer` toolkit CLI

`LOCAL/agent/toolkit/mixxer` runs `toolkit.py` on Mixxer's own Python; every command prints one JSON object (`ok`,
`error`, `next`); exit 0/1/2/3/130. Commands: `start, stop, status, search, load, info, make, preset, swap, effect,
adjust, scene, preview, controls, control, undo, save-look, render, render-status, render-stop, camera, my-looks,
my-look, still, video, songs, analyze, beats, envelopes, stems, click, library, reference`. Sessions on port 9880
(`MIXXER_TOOLKIT_PORT`), `--home <folder>` / `MIXXER_TOOLKIT_HOME` isolates Mixxer's home (used by Chimera).
Guide for models: `LOCAL/agent/toolkit/MIXXER_TOOLS.md` (about 7,700 tokens; ask Ollama for `num_ctx` 16384).
No model-loading command.

### 4.5 Route 4 (Chimera 1.1.0): the built-in `mixxer` Head

Files: `CH/app/heads/mixxer/{README.md, plugin.json, run.py, song-folders.txt}`.

- `plugin.json`: `id "mixxer"`, `accepts` audio MIME types only (`audio/wave, audio/wav, audio/x-wav,
  audio/mpeg, audio/aiff, audio/x-aiff, audio/flac, audio/x-flac, audio/mp4, audio/x-m4a, audio/ogg`),
  `optional_input: true`, `produces` `video/mp4, image/png, image/jpeg, text/plain, application/json, audio/midi,
  audio/mp4`, `network: "local-ports"`, `local_ports: [11434]`, `lend: false`, `env: [MIXXER_HOME, MIXXER_APP,
  MIXXER_DIRECTOR_EMBED, OLLAMA_HOST]`, `timeout_s: 7200`.
- Input on stdin (`run.py:24-27`, Chimera contract `CH/heads/README.md:152-162`):
  `{"request": "the words", "image": {"name": "song.wav", "data_base64": "..."}, "options": {...},
  "return": "files"}`. `run()` takes `req.get("image") or req.get("audio") or req.get("file")`
  (`run.py:1438`). An attachment must sniff as WAV/AIFF/AIFC/FLAC/OGG/M4A/MP3 (`sniff_audio`, `run.py:189-203`),
  else error code 2; it is stored by content at `<CHIMERA_CACHE>/songs/<sha256[:16]>/<stem><ext>`
  (`save_song`, `run.py:211-230`). A chat attaches only pictures (`CH/app/plugin_chat.go:106-113` builds
  `in["image"]`), so in practice the song is **named in the words** and found in Mixxer's `Demo` folder and the
  folders of `song-folders.txt` (`~/Music`, `~/Downloads`; 5 levels deep).
- Job from the words (`pick_job`, `run.py:379-412`): `stems, envelopes, beats, still, analysis, video` (default
  video: a 20 s draft at 960 x 540 starting 5 s before the first drop).
- Each job runs `/bin/sh <Mixxer>/agent/toolkit/mixxer --home <cache>/home <args>` with `MIXXER_APP`,
  `MIXXER_TOOLKIT_HOME`, `MIXXER_TOOLKIT_PORT=$CHIMERA_PORT`, `OLLAMA_HOST` (`Toolkit`, `run.py:700-794`), copies
  results into the output folder and prints `{"ok": true, "summary": "...", "files": [{"path": "..."}]}`.
- `probe()` (`run.py:164-186`) needs the Mixxer folder **with `agent/toolkit/mixxer` and `toolkit.py`** (in
  `$MIXXER_HOME`, `~/Desktop/Mixxer`, `~/Mixxer`, `~/Documents/Mixxer`, `~/Developer/Mixxer`) and a built
  `Mixxer.app`; its `sandbox.read` lists the Mixxer folder, the app, `~/Library/Application Support/Mixxer/runtime`,
  `~/Library/Caches/Mixxer/director` and the song folders. **The public Mixxer repo at `d4673bf` has no
  `agent/toolkit/`, so this Head only works on a Mac with the user's local working copy.**
- Limits: 32 MiB per file, 64 MiB per step, 48 MiB input (`CH/app/plugins.go:49-51`).

### 4.6 What is missing for 3D assets

No route can load a model: no kit call, no Director tool, no toolkit command, no Head input. The operator exists
(`mixxer.load_model`), so the gap is a thin wrapper plus a way to get the file onto the rendering Mac.

---

## 5. (e) Mixxer's Blender version

**Blender 5.2.2 LTS** (build date 2026-09-15). Evidence: README "Inside it: Blender 5.2.2 with Mixxer ..." and
"`Mixxer.app` | Blender 5.2.2 renamed"; `build/build_app.py` copies `/Applications/Blender.app`;
`LOCAL/Mixxer.app/Contents/MacOS/Blender --version` -> `Blender 5.2.2 LTS, build date 2026-09-15`;
`Contents/Resources/5.2/python/bin/python3.13`; add-on `bl_info["blender"] = (5, 2, 0)`; the code uses 5.x APIs
(`mod.properties.inputs.<identifier>`, `scene.compositing_node_group`, `sequence_editor.strips`). Same build as
`/Applications/Blender.app` on this Mac, so a file that imports in that Blender imports in Mixxer.

---

## 6. Recommendations

### 6.1 Mixxer-ready export profile (`export_smallest(..., target="mixxer")`)

| Item | Rule |
|---|---|
| Format, first choice | **GLB, core glTF 2.0, no required extensions** (writable with numpy alone; three.js, Blender and Mixxer read it; Chimera's chat can preview it) |
| Geometry | one node, one mesh, one primitive, `mode` 4 (triangles), indexed; **must have faces** |
| Attributes | `POSITION` float32 VEC3; `COLOR_0` unsigned byte, `normalized: true`, VEC4, **linear** values (glTF spec), alpha 255; no `NORMAL` (saves ~25 %); `TEXCOORD_0` only in the textured variant |
| Indices | uint16 when vertices <= 65,535, else uint32 |
| Vertex budget | 30k-65k vertices for a single-photo depth mesh (e.g. 256 x 192 grid: 49,152 v, 97,410 tris, 1.37 MB); >= 5k faces; Kaleido City use <= 20k faces |
| Axes in the file | glTF Y-up: Chimera3D/Blender `(x, y, z)` -> glTF `(x, z, -y)`; result in Blender: **Z up, front -Y** |
| Winding | counter-clockwise seen from the front (-Y): `(b - a) x (c - a)` has negative Y in Blender space. For a grid with columns along +X and rows along +Z, use triangles `(a, b, c)` and `(a, c, d)` with `a=(i,j)`, `b=(i+1,j)`, `c=(i+1,j+1)`, `d=(i,j+1)` |
| Units, placement | metres; biggest side 1-3 m (2 m default); origin at the bottom centre (x, y centred on the footprint, lowest point z = 0); node TRS identity (no `translation/rotation/scale`) |
| Names | node and mesh `C3D_<slug>`; file `<slug>__mesh.glb`; `slug` = `[a-z0-9_-]{1,48}` (Mixxer shows `MX Model · <stem>`); never the reserved prefixes of section 2 |
| Material | optional; if present a single `C3D_<slug>` with `baseColorFactor` [1,1,1,1], `metallicFactor` 0, `roughnessFactor` 1; add `KHR_materials_unlit` for photo assets meant for plain Blender (shadeless there; Mixxer ignores it) |
| Clean-up before export | cut depth-jump triangles, crop to the subject, depth extent <= width/height, upright, front to -Y (section 2) |
| Size | target <= 8 MB; hard cap 31 MiB (Chimera per-file limit 32 MiB) |
| Second choice | PLY `binary_little_endian`: `float x y z`, `uchar red green blue` (**sRGB**), faces `list uchar uint vertex_indices`; Z-up as is (Blender's PLY importer: forward Y, up Z). 2.05 MB for the same mesh; no material, universal |
| Third choice | OBJ: `v x y z r g b` (sRGB floats), Y-up / -Z forward (Blender's OBJ defaults); 4.39 MB. Only if asked |
| Optional smaller | Draco GLB (`KHR_draco_mesh_compression`) when a Blender is configured (`chimera3d.json` `"blender"`): `blender -b --factory-startup --python` with `bpy.ops.export_scene.gltf(export_format='GLB', export_draco_mesh_compression_enable=True, export_normals=False, export_vertex_color='ACTIVE')`. Mixxer and Blender 5.2.2 decode it; **Chimera's chat viewer (`CH/app/viewer3d.html`, three.js 0.170 `GLTFLoader` without `DRACOLoader`) cannot**, so keep the core GLB as the preview. meshopt: decodable by Blender 5.2.2, also not by the chat viewer |
| Never for Mixxer | vertex-only PLY, 3DGS PLY, glTF POINTS: `load_model` refuses them |

Point clouds and splats aimed at Mixxer: send the depth mesh. If only a cloud exists, either mesh it, or write one
small triangle per point facing -Y (edge about 1.5x the point spacing), with at most 21,845 points so the
vertices stay <= 65,535 (uint16): Point Scan resamples it to ~90k dots anyway (verified, 1.5).

### 6.2 What to ship per job

| File | For | Notes |
|---|---|---|
| `<slug>__mesh.glb` | Mixxer "Your Object" (Point Cloud Scan, Memory Scan, Pixel Sort, Kaleido City); plain Blender | the profile above |
| `<slug>__photo.png` (or `.jpg`) | Mixxer "Your Picture" (Memory Smear family, Memory Scan, holograms) | PNG with alpha to drop the background (alpha < 0.5 cut); <= 2048 px; copy it to a stable folder on the rendering Mac before loading (linked, not packed) |
| `<slug>__points.ply` | plain Blender (our Blender extension), future Mixxer hook | `float x y z`, `uchar red green blue` sRGB, 15 B/point (3.0 MB per 200k) |
| `<slug>__splat.ply` | splat viewers, our Blender extension | standard 3DGS layout; Blender 5.2.2 imports its properties as POINT float attributes `f_dc_0..2, opacity, scale_0..2, rot_0..3`; not usable by Mixxer |
| `<slug>__c3d.json` (optional manifest) | the pipeline | e.g. `{"c3d_asset": 1, "slug", "units": "m", "up": "Z", "front": "-Y", "files": {...}, "verts", "faces", "bbox", "colors": "vertex", "photo", "mixxer": {"preset": "CC_MEMORYSCAN", "model_input": "Your Object", "picture_input": "Your Picture"}}` |

### 6.3 Pre-flight checks before shipping to Mixxer

Mirror `load_model` and the Point Scan fit in pure numpy so a file is never refused on the rendering Mac:

1. at least one triangle; finite coordinates; indices in range;
2. colours present (else Mixxer shows grey 0.72/0.74/0.78);
3. bbox: report the biggest side and its axis; warn when it is Y (depth) or when depth > 0.6 x max(width, height);
4. warn when more than ~2 % of triangles have an edge longer than 5x the median edge (rubber sheet);
5. mean face normal Y < 0 (front faces -Y) for Pixel Sort;
6. vertex count <= 65,535 for uint16 indices; file <= 31 MiB;
7. no datablock name with a reserved prefix.

### 6.4 Plain Blender on the main computer

- Import the same GLB with File > Import > glTF 2.0 (defaults): Blender builds `Vertex Color -> Principled Base
  Color` (or Emission with `KHR_materials_unlit`). Z-up, -Y front, metres: no fix needed.
- Points: import the PLY (mesh with `Col`), then geometry nodes `Mesh to Points` (radius) and a material reading
  the `Col` attribute; EEVEE draws point clouds as dots. Do not use glTF POINTS with
  `import_point_as_pointcloud=True`: Blender 5.2.2 drops the colours.
- Audio: use StemSync's `AUDIO_CTRL` contract (3.3), keyed from `mixxer envelopes` JSON, so the same drivers work
  in Mixxer and Blender.

### 6.5 Using a Chimera3D asset in Mixxer today (no Mixxer change)

Through the MCP door (`execute_blender_code`) with a song already open:

```python
import sys, importlib, bpy
sys.path.insert(0, '/Users/<you>/Desktop/Mixxer/agent')
import mixxer_kit as mk; importlib.reload(mk)
mk.put_on('CC_MEMORYSCAN')                      # or 'CC_POINTSCAN', 'BN_PIXELHAND', 'BN_PENTAGON'
r1 = mk._op(bpy.ops.mixxer.load_model, 'EXEC_DEFAULT', filepath='/path/<slug>__mesh.glb')
r2 = mk._op(bpy.ops.mixxer.load_picture, 'EXEC_DEFAULT', filepath='/path/<slug>__photo.png')
result = {'model': r1, 'picture': r2, 'viz': mk.visualizers()}
```

`EXEC_DEFAULT` skips the file browser; with `layer`/`ident` empty the active layer (else the first) that has the
input is used. Each call is one Undo step. Then `mk.save_project(path)` and `render_song.py` (or
`mk.long_render(...)`) render it; the mesh is embedded in the .blend, the picture is not.

### 6.6 The smallest hooks to add later (do not implement now)

Mixxer is GPL-3.0 (`MX/LICENSE`): describe the hooks, do not copy Mixxer code into Chimera3D.

1. **Kit wrapper (Mixxer, ~15 lines, `agent/mixxer_kit.py` after `unreact`, line ~901):**
   `load_model(path, viz=None)` and `load_picture(path, viz=None)`: find the target with
   `mixxer.yours.model_targets()` / `picture_targets()` (filter by `viz` name), run
   `_op(bpy.ops.mixxer.load_model, 'EXEC_DEFAULT', filepath=path, layer=o.name, ident=it.identifier)`, return
   `{'loaded': ..., 'visualizer': o.name, 'faces': len(ob.data.polygons), 'object': ob.name}`; and
   `model_inputs()` listing which visualizers take a model or picture.
2. **Agent surfaces (local only today):** a Director tool `use_model(path, picture=None)` (`director_inapp.py` +
   `server.py`, in the lite set) and a toolkit command `mixxer model <file> [--picture <png>] [--preset <name>]`
   (`toolkit_inapp.py` + `toolkit.py`).
3. **Getting the file to the rendering Mac through Chimera:** either let the `mixxer` Head accept
   `model/gltf-binary` attachments (Chimera must then pass non-picture attachments from chats and steps; today
   `plugin_chat.go` passes one picture), or add a `model-folders.txt` beside `song-folders.txt`, listed in the
   probe's `sandbox.read`, where the Chimera3D Head drops `<slug>__mesh.glb`/`__photo.png`, and a job
   "visualizer for <song> with <slug>" that calls the toolkit command.
4. **Raw point clouds in Point Scan (Mixxer, ~30 lines):** in `yours.load_model`, keep a mesh with vertices but
   no faces instead of raising (colours from `Col`/`Color`, or `0.5 + 0.28209479 x f_dc_*` for 3DGS, stored on the
   POINT domain); in `MX PointScan` (`groups_v36.py:1206-1212`), when Face Count == 0 and Point Count > 0, use
   the object's vertices (`Mesh to Points`, subsampled to `Points`) instead of `Distribute Points on Faces`,
   through the same fit and streak code. Then the 15 B/point PLY becomes the smallest Mixxer input.
5. **Chimera's chat viewer:** add `DRACOLoader` (decoder from the same jsdelivr three.js build) to
   `CH/app/viewer3d.html` if Draco GLBs should preview.

---

## 7. Caveats and open questions

- `CC_POINTSCAN` etc. exist in v56; the presets present in a given Mixxer build vary (FX Playlist package). Look
  them up at run time.
- The Point Scan probe ran the node group with empty audio inputs (no song), so only geometry, colours, fit and
  dot radii were verified, not the motion; motion formulas come from the code.
- Sizes were measured on synthetic data; real photos give larger Draco and JPEG files. Uncompressed GLB/PLY/OBJ
  sizes depend only on counts.
- The Director, the toolkit and Chimera's dependence on them live only in `~/Desktop/Mixxer` (uncommitted). If
  that copy changes, re-check section 4.3-4.5.
- `load_picture` links images by absolute path: a project moved between Macs needs the image packed or copied.
- My Looks keep a custom model by object name only; re-load the model on a new song.
- The kit's `_op` is an internal helper (leading underscore); a public `load_model` wrapper (6.6-1) is the clean
  fix.

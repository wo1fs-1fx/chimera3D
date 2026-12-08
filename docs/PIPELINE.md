# The pipeline across Chimera computers, run end to end

The user's example: "I want a visual for my EDM song with a Chimera". One computer makes a picture, the next turns
it into a point cloud, splats and a depth mesh, small local models fix and refine it in Chimera3D, and the smallest
GLB goes to the main computer, which renders the visual in Mixxer or Blender.

This page is the record of one run of that chain on the M4 Pro Mac (24 GB), 2026-12-06: Chimera 1.1.0, Blender
5.2.2, Mixxer v56 code (the read-only clone, commit d4673bf), Chimera3D 0.1.0 and the Chimera Splat zip built
06:55. Each "computer" had its own `CHIMERA3D_DATA` folder and only the shipped files passed between them.
`tests/test_e2e.py` repeats steps 2-5 (about 28 s; see the end of this page).

## The computers and what each needs

| Computer | Job | Needs |
|---|---|---|
| Picture computer | the picture | Chimera with a picture Head (Z-Image: `zimage-mac`), or a photo |
| B | photo -> 3D | Chimera + the `splat-gen` Head (`heads/install.sh splat-gen`); Chimera3D with its `.venv` (numpy, Pillow, onnxruntime); one depth model (`da3-small`, 105 MB; on the main Mac `/Volumes/Extreme SSD/Chimera3D_SSD/models`). No GPU. |
| C | refine | Chimera + the `mesh-tweaks` Head (`heads/install.sh mesh-tweaks`); Chimera3D `.venv` (numpy, Pillow). For `c3d agent`: Ollama with `hydra:1.0` (or `qwen3.5:2b`). For `recipe photo-to-mixxer`: a depth model too. |
| A (main) | Mixxer and Blender | Mixxer (Mixxer.app, plus the Mixxer folder with `agent/mixxer_kit.py` for the shipped loader script); Blender 5.2.2 with the Chimera Splat zip (`chimera_splat-0.1.0-macos_arm64.zip`, bundles onnxruntime 1.32); Chimera3D (or any computer) for `cammove` + `camexport` |

Chimera's per-file limit is 32 MB and 64 MB per step; the Heads keep to 30 MB a file and 60 MB a run.

## Step 1: the pictures

* `test_assets/test_photo.png`: a room (wall, floor, Suzanne on a pedestal, torus, sphere, box, icosahedron), 768 x 512.
* `test_assets/sky_figure.png`: an upright figure (red jacket, blue trousers), a rock and a tree under the sky, 768 x 512.

## Step 2: computer B, photo -> 3D (the splat-gen Head)

Each run: Chimera's sandboxed runner, a fresh data folder, the picture as Chimera's chat sends it (base64 in
`image`, no `options`: in a chat the computer that runs the Head fills them with its own model; `--plugin-test`
does not):

    python3 -c 'import base64,json,sys; print(json.dumps({"request": sys.argv[2], "return": "files",
        "image": {"name": "test_photo.png", "data_base64": base64.b64encode(open(sys.argv[1],"rb").read()).decode()}}))' \
        test_photo.png "turn this into a 3D visual for my EDM song" |
      /Applications/Chimera.app/Contents/MacOS/chimera --data-dir <a new folder> \
        --plugin-test ~/Desktop/Chimera3D/heads/splat-gen --plugin-out <out folder>

| Picture | Words | Files (bytes) | Run (Head) |
|---|---|---|---|
| room | turn this into a 3D visual for my EDM song | `test_photo__mesh.glb` 1,769,828 (64,114 verts, 123,830 tris) + `__photo.png` 334,790 | 1.11 s (0.9 s) |
| room | make a point cloud of this | `test_photo__points.glb` 3,195,260 (199,654 points); summary ends "For Mixxer, ask for the mesh." | 1.04 s (0.8 s) |
| room | (no words) | `__mesh.glb` 1,769,880, `__photo.png` 334,790, `__points.glb` 3,195,272, `__splat.ply` 11,181,083 (199,654 splats): 16,481,025 in all | 1.37 s (1.1 s) |
| figure | turn this into a 3D visual for my EDM song | `sky_figure__mesh.glb` 826,976 (30,327 verts, 56,786 tris) + `__photo.png` 317,102 | 1.01 s (0.8 s) |
| figure | make a point cloud of this | `sky_figure__points.glb` 1,415,588 (88,425 points) | 1.09 s (0.8 s) |
| figure | (no words) | mesh 827,024, photo 317,102, points 1,415,604, splat 4,952,258: 7,511,988 in all | 1.25 s (1.0 s) |
| figure | turn this into a 3D visual for my EDM song, make it 2 m tall and cut the triangles in half | `sky_figure__mesh.glb` 426,884 (28,392 tris, 4.04 x 2.02 x 2.00 m, on the floor) + `__photo.png` | 1.25 s (1.0 s) |
| room, 3072 x 2048 JPEG | gaussian splats, a point cloud with 1000000 points and a depth mesh for mixxer, keep the background (+ options `output: all, points: 1000000`) | mesh 1,769,744, photo 970,502, points 15,981,332 (998,784), splat 13,983,435 (249,696: the cap): 32,705,013 in all | 3.2 s (2.9 s) |

Checked on every file: at most 30 MB each and 60 MB a run (the largest run, at the manifest's maximum of
1,000,000 points, is 32.7 MB). Every `__mesh.glb` is Mixxer's profile: one node `C3D_<name>`, one triangle primitive,
float32 POSITION, COLOR_0 normalized unsigned byte VEC4 (unsigned short since phase 3: 8-bit linear colours banded
dark photos), uint16 indices, at most 65,535 vertices, no NORMAL, no required extensions, an identity node. Upright and front -Y, read back in Chimera3D's Z-up frame: the bottom at
z = 0.000 (the mesh-only runs) or +0.003 m (the no-words runs, where mesh, points and splats share one placement),
mean face normal Y -0.65 (room) and -0.38 (figure); in the figure the red jacket's vertices sit higher (mean z
0.325 m) than the blue trousers' (0.168 m). The splat PLY is 3DGS (`f_dc_*`, `opacity`, `scale_*`, `rot_*`) with a
`frame=OpenCV` comment. The photo PNG is RGBA, at most 2048 px; the figure's sky and hills are cut away (55.6 % of
the pixels transparent: DA3 removes far terrain with the sky, a known limit), the room keeps every pixel.

## Step 3: computer C, refine

C got only `test_photo__mesh.glb` + `__photo.png` (and the figure's pair). The request:
"make it 2 metres tall, cut the triangles in half, export the smallest file for mixxer".

    # the mesh-tweaks Head, exact lines (what a program sends) and the same request in words
    ... "options": {"commands": ["fit all 2 height", "decimate all 0.5"], "format": "mixxer"} ...
    ... "request": "make it 2 metres tall, cut the triangles in half, export the smallest file for mixxer" ...
      | chimera --data-dir <a new folder> --plugin-test ~/Desktop/Chimera3D/heads/mesh-tweaks --plugin-out <out>
    # Chimera3D on its own (CHIMERA3D_DATA=<C's folder>)
    c3d import test_photo__mesh.glb
    c3d ask "make it 2 metres tall, cut the triangles in half, export the smallest file for mixxer"
    c3d agent "make it 2 metres tall, cut the triangles in half, export the smallest file for mixxer" --model hydra:1.0
    c3d recipe mixxer-ready test_photo__mesh.glb
    c3d recipe photo-to-mixxer test_photo.png          # from the photo, with a depth model

| Way | Room: bytes, verts, tris, W x D x H (m), bottom z, faces toward | Figure: bytes, tris, W x D x H | Time |
|---|---|---|---|
| shipped by B | 1,769,880, 64,114, 123,830, 2.00 x 1.02 x 1.02, +0.003, -Y | 827,024, 56,786, 1.96 x 0.98 x 0.97 | |
| mesh-tweaks, `options.commands` | 897,668, 32,819, 61,915, 3.92 x 2.00 x **2.00**, **-0.488**, -Y | 426,892, 28,392, 4.04 x 2.02 x **2.00** (bottom -0.512) | 0.91 s / 0.67 s |
| mesh-tweaks, words | the same bytes as `options.commands` | the same bytes | 0.91 s / 0.68 s |
| `c3d ask` | the same bytes: `fit test_photo 2 height; decimate test_photo 0.5; export test_photo mixxer` | the same bytes | 0.63 s / 0.36 s |
| `c3d agent`, hydra:1.0 | 893,688, 32,626, 61,771, 2.00 x 1.02 x **1.02**, 0.000, **+Y** | 414,348, 27,996, 2.00 x 0.97 x **0.99**, +Y | 11.8 s / 8.5 s, 3 steps |
| `c3d agent`, qwen3.5:2b (once) | 897,672, 61,915 tris, 2.00 x 1.02 x **1.02** (`fit all 2 longest`, then `recipe shrink`) | | 11.7 s |
| `recipe mixxer-ready` | 1,611,260, 58,322, 112,844, 2.00 x 1.02 x 1.02, 0.000, **+Y** | 812,068, 56,293, 2.00 x 0.97 x 0.99, +Y | 1.13 s / 0.63 s |
| `recipe photo-to-mixxer` (from the photo) | `test_photo__mesh.glb` 1,765,816 (63,920 verts, 123,670 tris), `__photo.png`, `__points.ply` 2,885,039, `__splat.ply` 10,770,491, `__load_in_mixxer.py`, `__preview.png`: 15.1 MB | figure: 7.1 MB | 3.64 s / 2.24 s |

What this shows:

* The Head with exact lines, the Head with words and `c3d ask` agree byte for byte: the word rules read the request
  fully. "the smallest file for mixxer" is a GLB (Mixxer takes GLB), half the size of what B shipped.
* `fit` scaled the mesh about its middle: the shipped mesh stood 3 mm above the floor, which `fit` does not count as
  standing on it, so the 2 m mesh starts 0.49 m below the floor (scheduled fix K20).
* hydra:1.0 ran `fit all 2 height`, `decimate all 0.5`, then `recipe mixxer-ready size=2`, whose size refits the
  longest side to 2 m: the result is 1.02 m tall, and the model answered "The scene is now 2 m tall".
* `recipe mixxer-ready` (and so the agent's result) turns a photo depth mesh inside out: its `normals` step flips
  120,083 of 123,670 faces (56,251 of 56,293 for the figure). Mixxer's Point Scan and Memory Scan do not use normals,
  but Pixel Sort grows streaks only where normal.y < Cull and normal.z > Top Only: the area that can grow them falls
  from 100 % to 28.5 % (room; Pixel Sort Hand 42.3 % -> 2.3 %).

## Step 4: computer A, Mixxer

Mixxer set up the way its own tests run it (`tests/bl_v41.py`, `agent/tests/kit_test.py`): the source clone on
`sys.path`, `import mixxer; mixxer.register()`, nothing installed. Everything Mixxer writes went to throwaway folders:
`HOME=<scratch>/home` (as `tests/bl_cleanroom.py` does: `~/Music/Mixxer`, `~/Library/Application Support/Mixxer`,
`~/Movies/Mixxer` all land there), `BLENDER_USER_RESOURCES=<scratch>/user`, `MX_BUNDLED_RUNTIME=` (none),
`sys.dont_write_bytecode = True` first (Blender ignores `PYTHONDONTWRITEBYTECODE`; nothing was written into the clone).

    HOME=<scratch>/home BLENDER_USER_RESOURCES=<scratch>/user MIXXER_HOME=<Mixxer clone> MX_BUNDLED_RUNTIME= \
      /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python-exit-code 1 \
      --python mixxer_inside.py -- args.json        # (the script is MIXXER_INSIDE in tests/test_e2e.py)

The song: importing one in a fresh profile would download Mixxer's stem-separation models, so a 16 s synthetic loop
(`e2e drop 128bpm.wav`: kick on every beat, clap on 2 and 4, hats, A-minor bass and pad after 8 s; numpy, 2.8 MB)
was analysed by Mixxer's own `mixxer.engine.analyze.run([{'path': wav, 'role': 'MIX'}], song_dir, fps=24)` (no stems,
no Beat This!: 0.23 s): `analysis.json` + `arrays.npz`, 127.97 BPM, F minor, one section, 384 frames. Then, as
`docs/research/mixxer-ingest.md` section 6.5 says:

    r = mk.open_song_folder(song_dir)        # opened, frames 1-384, 0.6 s
    mk.put_on('CC_MEMORYSCAN')               # Memory Scan: MX_Point Scan + MX_Memory Smear
    mk._op(bpy.ops.mixxer.load_model, 'EXEC_DEFAULT', filepath='.../test_photo__mesh.glb')     # ['FINISHED']
    mk._op(bpy.ops.mixxer.load_picture, 'EXEC_DEFAULT', filepath='.../test_photo__photo.png')  # ['FINISHED']
    mk.shot(png, percent=25, frame=145)      # Mixxer's own settings at 25 %: 480 x 270

Result: `MX Model · test_photo__mesh` (64,114 verts, 123,830 faces, colour attribute `mx_model_col`, bounds z 0.003
to 1.021: Z up, on the floor) wired to MX_Point Scan's Your Object, the photo to MX_Memory Smear's Your Picture; the
scene is EEVEE, 1920 x 1080, 24 fps, AgX "Medium High Contrast", camera `CAM_Mixxer`. Load 1.78 s, the frame 3.08 s.

Render: `/Volumes/Extreme SSD/Chimera3D_SSD/renders/pipeline/mixxer_memoryscan_test_photo_f145.png`.
Looked at: the room stands upright in front of the smeared photo, as dots in the photo's colours (orange Suzanne on
the white pedestal, pink sphere, purple icosahedron, yellow box, blue-grey wall), under Mixxer's camcorder-tape
effect. The local Metal shader cache (`$(getconf DARWIN_USER_CACHE_DIR)org.blenderfoundation.blender`) was
40,153,848 KB before and 40,155,304 KB after (+1.4 MB); a second identical frame (the test's opt-in) added nothing.

The shipped loader: C's `recipe photo-to-mixxer` folder copied to A, C's own folder moved away so the loader's
`FOLDER` path does not exist, then `test_photo__load_in_mixxer.py` run with `__file__` set (as `--python` does) and
`MIXXER_HOME` pointing at the Mixxer folder. It found its files beside itself and returned
`{'preset': 'Memory Scan', 'model': ['FINISHED'], 'picture': ['FINISHED'], 'picture_packed': True}` in 1.75 s;
`mk.save_project` then wrote a 17.9 MB .blend with the mesh embedded and the picture packed.

## Step 5: computer A, Blender 5.2.2 + Chimera Splat

    BLENDER_USER_RESOURCES=<scratch>/user Blender --factory-startup --command extension install-file \
        -r user_default --enable chimera_splat-0.1.0-macos_arm64.zip          # "Installed", 1.8 s
    CHIMERA3D_DATA=<A's folder> c3d import test_photo__splat.ply
    c3d camera; c3d cammove orbit --bpm 128 --bars 4; c3d camexport cam_orbit.json   # 361 keys, frames 1-180
    BLENDER_USER_RESOURCES=<scratch>/user Blender -b --factory-startup --python-exit-code 1 --python blender_inside.py -- args.json

Inside (`addon_utils.enable('bl_ext.user_default.chimera_splat')`, since `--factory-startup` skips the saved
preferences): `bpy.ops.chimera_splat.import_splats` (199,654 splats, 0.17 s; `Col`, `opacity`, `scale`, `rot`,
the `C3D_Splats` modifier), `bpy.ops.chimera_splat.import_points` on `__points.ply` (`Col`, `radius`, 0.04 s),
`bpy.ops.import_scene.gltf` on `__mesh.glb`, `bpy.ops.chimera_splat.apply_camera` (keyed camera, cut markers,
fps 24, frame range grown to cover 1-180), Cycles on the CPU, 480 x 270, 16 samples, transparent bounces 64, frame 90
(mid-move; camera at 1.38, -3.04, 0.87). Each frame took 0.03-0.5 s.

Renders (all looked at: upright, in the photo's colours, the holes behind objects of a one-photo scene):
`/Volumes/Extreme SSD/Chimera3D_SSD/renders/pipeline/`
`room_orbit_splats_f090.png`, `room_orbit_points_ply_f090.png`, `room_orbit_mesh_glb_f090.png`,
`sky_orbit_splats_f090.png`, `sky_orbit_points_ply_f090.png`, `sky_orbit_mesh_glb_f090.png`;
`room_orbit-sway_*_f090.png` is the eduard `orbit-sway` move at its frame 90, from the side and behind the scene
(Mixxer's moves circle the target: for a one-photo scene a front arc such as `orbit`, `push-in` or `truck` shows it
best).

splat-gen's points come as `__points.glb`. At this run Chimera Splat's Import Point Cloud refused it ("is not a
PLY file"), Blender's glTF import made a vertex-only mesh that renders nothing, and with
`import_point_as_pointcloud=True` the colours were dropped (white points: `sky_orbit_points_glb_*_f090.png`). Since
phase 3, Import Point Cloud reads the GLB with its colours and radii (problem 3 below); the `__points.ply` that
`recipe photo-to-mixxer` writes imports too.

## Step 6: routing in Chimera 1.1.0

`heads/tools/rank_heads.py`'s ranking over our two manifests and the Heads installed on this Mac (read only:
hunyuan3d-glb-mac, hunyuan3d-mac, mixxer-visualizer, mixxer, perspective-shadow, sf3d-mac, zimage-mac). Then the gate
(`headGate`: "Should this tool handle the request?") replayed outside Chimera on hydra:1.0 (Ollama, temperature 0,
the JSON schema), which Chimera asks about up to 3 Heads in order:

| Request | Input | Ranked (relevance) | Gate on hydra:1.0 | Reaches |
|---|---|---|---|---|
| I want a visual for my edm song with a Chimera | words | mixxer-visualizer 0.75 | yes | mixxer-visualizer (it then wants a song) |
| I want a visual for my edm song with a Chimera | png | splat-gen 0.42 (0.58 since splat-gen 0.1.2) | no (yes since 0.1.2) | a chat model (splat-gen since 0.1.2) |
| turn this photo into a point cloud | png | splat-gen 1.00 | yes | splat-gen |
| turn this into a 3D visual for my EDM song | png | splat-gen 0.83, hunyuan3d-glb-mac / hunyuan3d-mac / sf3d-mac 0.50 | splat-gen no with 0.1.1, yes since 0.1.2 | splat-gen since 0.1.2 (before: the next Head asked) |
| turn it into a point cloud (right after a picture reply) | words + picture above | edit question first (no 3D hint word): zimage-mac yes, perspective-shadow no; then 3D: splat-gen yes | | Z-Image if it is the first editor asked, else splat-gen |
| turn it into a 3D visual for my EDM song (after a picture) | words + picture above | "3d" is a hint: the 3D question first | splat-gen yes | splat-gen |
| make it 2 m tall and export it for mixxer | words | mesh-tweaks 0.50, mixxer 0.50, mixxer-visualizer 0.50 (a tie: ratings, then uses, then the id decide) | mesh-tweaks yes, mixxer no, mixxer-visualizer no | mesh-tweaks, without the GLB: exit 2 "That edit needs a 3D file ..." |
| make it 2 m tall and export it for mixxer | GLB (program or Try) | mesh-tweaks 0.50 | | mesh-tweaks: 2 m tall, 0.54 s |

After this run (2026-12-06, lead check): with a picture, Chimera's gate judges the words alone, and splat-gen
0.1.1's `when_to_use` named only point clouds and splats, so hydra:1.0 said no to every music-visual wording.
splat-gen 0.1.2's `when_to_use` names a visual for a song or track made from the picture; replayed with
`heads/tools/gate_check.py`, hydra:1.0 now answers 32 of 32 as expected (the user's sentence included) and the
ranking above is otherwise unchanged (`heads/README.md`, "The gate").

Then both Heads were installed in this Mac's running Chimera (caches on the SSD) and Chimera Splat in its
Blender 5.2.2, and checked again there. That check found the following, fixed in mesh-tweaks 0.1.2, splat-gen
0.1.3 (0.1.4 after a second check) and Chimera Splat 0.1.1 (0.1.2):
* mesh-tweaks was lent to the pool's other owners, with `~/Downloads` among its model folders. It is now kept
  to this Mac.
* "make a low poly tree" went to mesh-tweaks, and "make a mesh of this for mixxer" in the pool went to a
  better-rated 3D model Head.
* The Blender add-on's models folder was fixed when Blender started.

The gate replay is now 42 cases: hydra:1.0 gets all 42, qwen3.5:2b 41 (`heads/README.md`: "Install",
"Names and routing", "The gate"; `blender/README.md`).

So from one conversation today: picture Head -> "turn it into a 3D visual for my EDM song, 2 m tall, half the
triangles" (splat-gen reads the edits in the same run: tested above, 1.25 s) -> save `__mesh.glb` and `__photo.png`
from the chat and load them in Mixxer by hand or with the kit call of step 4. A second edit, or the Mixxer render,
cannot follow in the same chat.

What would have to change, in the user's own repos (described here, not changed):

* Chimera (`refs/chimera/app`): a "model above" path like `song_above.go` / `picture_above.go`: when the reply just
  before was a Head's model file (`modelOrVideo`), words alone go to a Head that accepts `model/*` (mesh-tweaks) with
  that file, after the gate. Chat attachments of other types than pictures (`plugin_chat.go` passes one picture as
  `image`): a GLB, and a song. A step that carries several files (song + mesh + photo) to one Head. And
  `pictureUses`' 3D hints (`plugin_chat.go`) could include point, cloud, splat, gaussian, depth: today "turn it into a
  point cloud" after a picture asks the picture editors first, and hydra:1.0 says yes for Z-Image.
* Mixxer (`refs/Mixxer`): public kit calls `load_model(path)` / `load_picture(path)` (`agent/mixxer_kit.py`, section
  6.6-1 of the ingest notes) instead of `_op`; a toolkit command and a Head input that take `model/gltf-binary` and
  `image/png` with the song ("a visualizer for Wraith with this object": Memory Scan or Point Cloud Scan with the
  files as Your Object / Your Picture); the `mixxer-visualizer` / `mixxer` manifests then accepting those types.
* Chimera3D (ours): see the problems below.

## What was verified, and what was not

Verified: both Heads through Chimera 1.1.0's real sandbox (`--plugin-test`, fresh data folders); the files' limits
and Mixxer's GLB profile; the refine by Head (lines and words), `ask`, `agent`, two recipes; Mixxer's own analysis,
`open_song_folder`, Memory Scan, Your Object and Your Picture, the shipped loader, one EEVEE frame looked at; the
built extension zip installed headless, splat and point imports, Apply Camera JSON with a Chimera3D move, Cycles CPU
frames looked at; the ranking, and the gate's answers replayed on hydra:1.0.

Not verified: Mixxer.app itself (its app template, startup file, preferences and bundled runtime; the source clone ran
in plain Blender with `--factory-startup`); stem separation and Beat This! (downloads); audio reactivity over time and a
whole MP4 (one frame only); Mixxer's MCP door and its viewport drop; Chimera's chat itself (the gate inside the app
with hub ratings and uses, the options model on the Head's computer, file transfer between computers through a hub);
Windows and Linux; EEVEE splat rendering in Blender (covered by `blender/tests/run_ext_test.py`).

## Problems found

1. `recipe mixxer-ready` (its `normals` step) turns photo depth meshes inside out (faces +Y); Pixel Sort then grows
   almost no streaks.
2. `c3d agent` on hydra:1.0 finishes "export ... for mixxer" with `recipe mixxer-ready`, whose `size=2` undoes the
   requested height (and item 1 flips the faces); it then says the request was done.
3. splat-gen's points (`__points.glb`) could not reach Blender with their colours: the extension read `.ply` only
   and Blender's glTF import loses them (fixed in phase 3: Import Point Cloud reads the GLB).
4. `fit` sinks a mesh standing 3 mm above the floor by half its new height (K20, scheduled).
5. After a picture, "turn it into a point cloud" may go back to the picture Head (Chimera's 3D hint words).

## Since this run (phase 3 fixes, re-checked with `tests/test_e2e.py`)

* 1: `normals` (recalc) keeps the side an open surface faces, so `recipe mixxer-ready` leaves a photo mesh facing
  -Y (mean face normal Y -0.65 after clean, merge and normals).
* 2: the agent runs a recipe that would resize an object this run already sized with `size=` the object's longest
  side now (`recipe mixxer-ready file=test_photo size=3.92`, with a note to the model), and a `fit` to the request's
  own number on another axis is read on the request's axis ("2 metres tall": `fit slab 2 longest` runs as
  `fit slab 2 height`). hydra:1.0 on the refine request now gives 3.92 x 2.00 x 2.00 m, faces -Y (11.5 s, 3 steps);
  `test_c_agent_refine_on_hydra` (opt-in) passes.
* 3 and 4: fixed by the Heads / extension and core work of phase 3; their tests pass.
* `recipe photo-to-mixxer` ships splats as `__splat.spz` (1.2 MB for the room, against 10.3 MB as a 3DGS PLY;
  `splat=ply` still writes the PLY, and a run with the other format removes the earlier run's splat file), and its
  ship list sends points to Chimera Splat > Import Point Cloud (Blender's own PLY import gives loose vertices,
  which render nothing). The room's folder is about 7 MB instead of 15.1 MB.
* 5 is in the user's own Chimera repo: described above, not changed.

## Re-checked on the phase 3 code (2026-12-06, 09:36-10:00)

The same chain again on the fixed code, by hand where the test does not go, in fresh folders under
`scratch/phase3/recheck-pipeline`, since removed (Blender with the Chimera Splat zip built 09:35, the same bytes as
the sources):

* `tests/test_e2e.py` with both opt-ins: 14 passed in 35 s. The EEVEE frame (room, frame 145) matches the first run's
  within 2/255; the Metal shader cache stayed at 40,155,372 KB (its shaders were already compiled).
* splat-gen, eight runs through `chimera --plugin-test`: all exit 0, 1.05-2.73 s. The room's mesh is now 2,026,284
  bytes (16-bit COLOR_0) and its points GLB 3,994,024 (a `_RADIUS` attribute); the 3072 x 2048 JPEG at 1,000,000
  points is 36,956,729 bytes in all (points GLB 19,976,624). The figure with "2 m tall, half the triangles":
  4.04 x 2.02 x 2.00 m with its bottom at z = 0.000 (was -0.512).
* mesh-tweaks through the sandbox: `options.commands` and words give the same bytes for both pictures (room 1,028,888
  bytes, 61,914 tris, 3.92 x 2.00 x 2.00 m, bottom 0.000, faces -Y). `c3d ask` gives the same bytes; `c3d agent` on
  hydra:1.0 (9.8 s) and qwen3.5:2b (10.6 s) and `recipe mixxer-ready` leave the figure upright, on the floor, facing -Y.
* `recipe photo-to-mixxer`: room 7.1 MB in 3.3 s, figure 3.6 MB in 2.0 s. In Mixxer the figure's pair (kit) and
  its shipped loader, run from beside its files with C's folder moved away, put on Memory Scan with the mesh and the
  packed picture; `save_project` wrote 15.9 MB; nothing was written into the Mixxer clone.
* Blender: Import Splats on the recipe's `__splat.spz` (192,322 splats) and the Head's `__splat.ply`, Import Point
  Cloud on `__points.ply` and the Head's `__points.glb`, glTF import of `__mesh.glb`, Apply Camera JSON with c3d's
  `orbit` (128 BPM, 4 bars): the keyed camera is c3d's at every whole frame (within 1.4e-7 m and 0.04 degrees).
  Eight Cycles CPU frames looked at: upright, in the photos' colours, the holes of a one-photo scene.

New problems (`tests/test_e2e.py` keeps 6 and 7 as strict expected failures, `test_known_*`):

6. `denoise`, which `recipe photo-to-mixxer`, `photo-points` and `photo-splats` run, removes 3.7% of the room's points
   and splats (7,332 of 199,654). 7,290 go by its global rule: a depth grid's spacing is so even that the spread is
   floored at 0.12, so a point goes when its neighbours are more than 1.6 x the median spacing away: the far floor
   rows by the wall and the outlines of objects. In Blender the shipped points and splats show a dark seam between
   floor and wall that the Head's files (not denoised) do not. The local flying-pixel rule alone removes 42.
7. The points GLB (splat-gen's `__points.glb`, `export ... web`) keeps 8-bit linear COLOR_0: the room at night
   (sRGB x 0.22) comes out in 8-9 levels a channel (the PLY of the same points: 45-46) and shows colour rings on the
   wall in Blender. The Mixxer mesh went to 16 bits in phase 3 for this reason; the points did not.
8. The preview of `recipe photo-to-mixxer` renders the whole scene: run in a scene that already holds objects (an
   earlier run, without `new`), its shipped `__preview.png` shows them too. A second run of the same photo there
   names its files `<name>2__*` (in `out/<name>2/`), so the earlier run's splat file is removed only after `new`.
9. splat-gen still ships its splats as a 3DGS PLY (the room: 11,181,083 bytes; 13,983,435 at the 250,000 cap) where
   `recipe photo-to-mixxer` ships SPZ (1.2 MB) since phase 3: the Head's reply with no words is 17.5 MB instead of
   about 7.7 MB. "splats as spz" in the words, or mesh-tweaks with "the smallest file for blender" (`test_photo.spz`,
   1,323,057 bytes), gives the small file.

Fixed after the re-check (the sweep): 6, `denoise`'s spread floor is 0.2 (the room loses 645 points, 0.3%, mostly
flying pixels; a synthetic depth-grid room 0.02% instead of 5.35%); 7, point colours get 16-bit COLOR_0 whenever 8
bits of linear light would band them, as surfaces do (about +4 bytes a point); 8, the preview draws only the photo's
own objects (the others are hidden while it is drawn, with a note), and docs/RECIPES.md says a rerun replaces the
earlier files only after `new`; 9, splat-gen's default splat file is `<name>__splat.spz` (`as ply` in the words for
the PLY): through `chimera --plugin-test` the room's reply with no words is 7,678,226 bytes (splats 1,323,060) instead
of 17,536,249. Their `test_known_*` tests are plain tests now. (Bright photos' points keep 8-bit COLOR_0: the room's
points GLB is still 3,994,040 bytes; a dark photo's get 16 bits.)

## Re-run it

    .venv/bin/python -m pytest tests/test_e2e.py -q -p no:cacheprovider     # about 28 s

It skips what this computer lacks (Chimera, Blender, the Mixxer clone, the depth models, the SSD) and writes only
under `scratch/phase3/e2e-test/run_<time>_<pid>` on the SSD (removed at the end with its `._` files;
`C3D_E2E_KEEP=1` keeps it). `C3D_E2E_EEVEE=1` adds the Mixxer frame (EEVEE fills the shader cache on the local disk),
`C3D_E2E_AGENT=1` the hydra:1.0 refine. At the first run the problems above were expected failures (`test_known_*`):
10 passed, 3 xfailed in 24 s; with both opt-ins 10 passed, 4 xfailed in 36 s. After phase 3 their tests are plain
tests: 13 passed, 1 skipped (the agent opt-in) in 22 s; with `C3D_E2E_AGENT=1`, 14 passed in 34 s. With the re-check's
tests (the recipe's SPZ in Blender, the camera keys, problems 6 and 7): 14 passed, 1 skipped, 2 xfailed in 28 s;
with `C3D_E2E_AGENT=1`, 15 passed, 2 xfailed in 38 s.

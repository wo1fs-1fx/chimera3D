# Chimera Splat (Blender 5.2 extension)

One photo -> depth mesh, native point cloud and Gaussian splats inside Blender 5.2, plus importers for
3DGS `.ply` / `.splat` / `.spz` and point clouds (`.ply`, and the `.glb` points splat-gen's Head ships), an Export
for Mixxer (GLB in Mixxer's profile) and Chimera3D camera moves. Extension id `chimera_splat`, GPL-3.0-or-later,
Blender 5.2.0 or newer.

## Install

1. Get the zip for your platform from `<data>/dist/blender/` (on the main Mac:
   `/Volumes/Extreme SSD/Chimera3D_SSD/dist/blender/`):
   `chimera_splat-0.1.2-macos_arm64.zip` (Apple silicon), `-windows_x64.zip`, `-linux_x64.zip`.
   Each bundles onnxruntime 1.32 for that platform (plus protobuf and flatbuffers).
2. Blender: Edit > Preferences > Get Extensions > the menu at the top right > Install from Disk, pick the zip.
   Or headless: `blender --command extension install-file -r user_default --enable <zip>`.
3. Depth models: the add-on looks in its Models Folder (preferences). Empty, the default, means automatic,
   worked out each time it is needed: `$CHIMERA3D_MODELS`, else the Chimera3D SSD folder
   `/Volumes/Extreme SSD/Chimera3D_SSD/models` when it is connected, else the add-on's own user folder. So
   plugging the SSD in while Blender runs is enough (0.1.0 worked the default out once, when Blender started).
   The hint to plug the SSD in shows only on macOS in automatic mode; a folder written through
   `/Volumes/Macintosh HD` (a link to `/`) counts as present.
   If no model is there, press **Fetch Model** (DA3, 105 MB, once; progress in the status bar, Esc stops it and
   the next press resumes). A folder on a drive that isn't plugged in is reported as such, and nothing is
   fetched into it. Fetching is the only network use; it needs Preferences > System > Network > Allow Online Access, and
   files are checked by size and sha256. Fetch Model on an installed model only re-checks its files (no network).

No onnxruntime for your platform (for example an Intel Mac)? Set **External Python** in the preferences to
Chimera3D's Python (`Chimera3D/.venv/bin/python`, or any Python with numpy, onnxruntime and Pillow). The depth
model then runs there as `python -m splatgen photo ...` and the results are read back (point sizes are worked out
again exactly as in this Blender: radius 0.75 x the point spacing, never across a silhouette).

**Device** (preferences): CPU (default, writes nothing) or CoreML (macOS, opt-in; the first run compiles the model).
When the depth model runs in this Blender, macOS keeps CoreML's compiled copy (50-80 MB each Blender session that
uses it) in `~/Library/Caches/org.blenderfoundation.blender/com.apple.e5rt.e5bundlecache` on the system disk: delete
that folder to get the space back (the add-on does not move Blender's own caches). With External Python it goes to
a folder `.chimera_splat_coreml` in the models folder instead (the run's `CFFIXED_USER_HOME`), removed after each
run.

## Use (3D View > sidebar > Chimera tab)

**Photo to 3D**: pick a photo (.jpg .png .webp ...; an EXIF orientation is applied, as in Chimera3D, so phone
portraits come out upright, and an EXIF 35 mm focal length is the field-of-view hint for DA2 and MoGe), choose
Mesh / Points / Splats, Model (Auto = first installed of DA3, DA2, MoGe),
Detail (Draft, Normal, High; default from the preferences), Size (longest side, metres), Depth (1 = automatic
relief, 0.5 flatter, 2 deeper; Real = as measured, for orbiting), Keep Background, Photo Camera. The depth model
runs in the background: progress shows in the status bar, Esc cancels, Blender stays usable. One undo step.

It makes, in a new collection `C3D_<name>`:

| object | what |
|---|---|
| `C3D_<name>` | triangle mesh, colour attribute `Col` (active and render colour; what Mixxer reads first), UV map, unlit photo material (packed image `C3D_<name>_photo`) |
| `C3D_<name>_points` | native point cloud with `Col` and `radius` |
| `C3D_<name>_splats` | Gaussian splats: points with `Col`, `opacity`, `scale`, `rot`, drawn by the `C3D_Splats` geometry nodes (sorted back to front, realized quads, blended Gaussian material) |
| `C3D_<name>_cam` | the photo's camera (becomes the scene camera when there is none) |

All three line up: metres, Z up, front toward -Y, x/y centred, bottom at z = 0. Looking through the photo
camera shows the photo again. Colours are shown as emission: use the Standard view transform to see them as in
the photo (AgX changes them).

**Splat Display** (shown when a splat object is active): Size, Opacity, Brightness, Re-sort and Sort Camera are
the `C3D_Splats` modifier inputs. Re-sort sorts the splats back to front again whenever the sort camera moves
(clean blending; renders through that camera are exact); off keeps the stored order (back to front from the
photo camera, or for imports from the scene camera, else from the front) and skips the sorting. Sort Camera
empty (the default) means the scene camera, whichever it is: a camera switch, a timeline marker or a camera made
later (Apply Camera JSON) is followed. With no camera at all the stored order is drawn. Apply to Selected copies
the values to every selected splat object and, with Sort for Scene Camera on, empties Sort Camera.

**Import / Export**:
* Import Splats: 3DGS `.ply` (frame: the file's `frame=` comment, else OpenCV), `.splat`, `.spz` v1-3. Also
  File > Import, and drag and drop for `.splat` / `.spz`. View-dependent colour (higher SH) is not shown.
* Import Point Cloud: any `.ply` (sRGB byte colours, `radius` when present), or the points of a `.glb` / `.gltf`
  (glTF POINTS, what splat-gen's Head ships as `<name>__points.glb` and `c3d export ... web` writes: linear
  `COLOR_0`, Chimera3D's `_RADIUS` or its point size, node transforms, Y-up turned Z-up), as a native point cloud
  with `Col` and `radius`. Blender's own glTF import makes a vertex-only mesh of them (renders nothing) or, as a
  point cloud, drops the colours. Draco / meshopt compressed points are refused with a message.
* Apply Camera JSON: a `c3d camexport` file, keyed the way Mixxer keys cameras.
* Export for Mixxer: the active object -> `<name>__mesh.glb` (+ `<name>__photo.png`, at most 2048 px, when its
  material has a colour texture; a texture Blender cannot read is skipped and the material colour is used). Core
  glTF 2.0 binary: one node `C3D_<name>`, triangles, float positions, 16-bit normalized COLOR_0 (linear, as
  Chimera3D's own Mixxer GLB: 8 bits band dark colours), no normals, no UVs, no material, uint16 indices up to
  65,535 vertices, Y-up in the file (Z-up, front -Y back in Blender). Point clouds and splats become one small
  triangle per point (at most 21,845): exactly the points `c3d export <name> mixxer` keeps from the same cloud (its
  `chimera3d/io/thin.py`, copied in at build time). Draco is optional (much smaller, but a required extension that
  Chimera's chat viewer cannot show). Also File > Export.

From Python (scripts and tests; `wait=True` runs in place):

```python
bpy.ops.chimera_splat.photo_to_3d(filepath="/path/photo.jpg", model="DA3", detail="NORMAL", wait=True)
bpy.ops.chimera_splat.import_splats(filepath="/path/scene.spz")
bpy.ops.chimera_splat.splat_display(size=1.5, opacity=1.0, brightness=1.0, sort=True)
bpy.ops.chimera_splat.export_mixxer(directory="/path/out", draco=False)
bpy.ops.chimera_splat.apply_camera(filepath="/path/cam.json")
bpy.ops.chimera_splat.fetch_model(model="DA3", wait=True)
```

## Build

```
.venv/bin/python blender/build_extension.py            # -> <data>/dist/blender/chimera_splat-0.1.2-<platform>.zip
.venv/bin/python blender/build_extension.py --vendor-only
```

The build copies `plugins/splatgen/splatgen` into `blender/chimera_splat/splatgen/`, and
`chimera3d/cameras/blender_apply.py` and `chimera3d/io/thin.py` into `blender/chimera_splat/`, fresh every time (never
edit the copies; edit the sources; the single files may import only the standard library and numpy), copies the
wheels the manifest lists from `<data>/wheels/` into `blender/chimera_splat/wheels/`
for the build only, runs `blender --command extension validate` and `extension build --split-platforms`, checks
each zip and prints its size. Blender runs with a temporary `BLENDER_USER_RESOURCES`, never your own config.

## Test

```
.venv/bin/python blender/tests/run_ext_test.py         # build, install in a temporary Blender profile, run, remove
.venv/bin/python blender/tests/run_ext_test.py --engine cycles     # the same, check renders in Cycles (CPU)
.venv/bin/python -m pytest tests/test_blender_ext.py -q -p no:cacheprovider
```

`run_ext_test.py` installs the macOS zip into a fresh `BLENDER_USER_RESOURCES` under
`<data>/scratch/blender_ext/`, runs `blender/tests/inside_blender.py` headless with `--factory-startup` (Photo to 3D
with the real DA3 model, two 384x256 renders compared with the photo, splat display, imports of files written by
Chimera3D and of damaged files, Export for Mixxer and re-import, camexport, the external-Python runner against the
bundled one, Fetch Model checks, error paths, panel draw code), then removes the extension. Renders:
`ext_render_splats.png`, `ext_render_mesh.png` in that folder. They use EEVEE unless `--engine cycles`
(`C3D_EXT_ENGINE=cycles`); EEVEE compiles its shaders into a cache on the system disk, so the pytest run of this
test uses Cycles unless `C3D_EXT_EEVEE=1`.

## Limits

One view: camera moves reveal holes behind things. Splats are sorted for one camera (the scene camera, or their
Sort Camera), not for the viewport view: orbiting the viewport far from that camera can show blending-order
errors (renders through the camera are right). EEVEE draws splats
best (sorted, one sample); Cycles needs Light Paths > Transparent bounces raised (64+). Photos are read through
Blender's image loader; EXIF orientation and lens are read from JPEG, PNG and WebP files (not TIFF). SPZ version
4 (zstd) is not read yet.

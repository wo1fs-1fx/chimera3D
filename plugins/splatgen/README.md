# splatgen: one photo -> depth -> mesh, points, Gaussian splats

A Chimera3D plugin (group `photo`) and a small pure-numpy core that a Blender extension can vendor as is.

```
c3d photo cat.jpg                      # depth mesh (Mixxer-ready: faces, vertex colours, <= 65,535 verts)
c3d photo cat.jpg all --size 2         # mesh 'cat' + 'cat_points' + 'cat_splats', lined up exactly
c3d photo cat.png points --model moge --detail high
c3d photo cat.png points=50000         # 50,000 points (a count alone means points)
c3d photo cat.png cloud                # other words work too: cloud/point = points, gaussians/3dgs = splats
c3d photo cat.png "point cloud"        # a two-word name goes in quotes (or use one word)
c3d photo street.jpg splats --keep-background --depth 0.5
c3d photo room.jpg splats --depth real # the depth as measured (no squeeze), for orbiting in Blender
c3d depthmap cat.jpg cat_depth.png     # coloured depth picture (near = bright, transparent = black)
c3d models                             # installed / missing models, sizes, licences
c3d models fetch da3                   # the ONLY command that downloads (105 MB, once)
```

`photo <image> [mesh|points|splats|all] [--model auto|da3|da2|moge] [--detail draft|normal|high] [--size 2] [--depth 1] [--points auto] [--keep-background] [--name NAME]`

* `--size`: longest side in metres (0 or negative -> 2, at most 1000; units work: `50cm`; a word like `abc` is
  an error). The result sits upright with x/y centred and its bottom at z = 0, front toward -Y (the photo camera
  looks along +Y; image right = +X, image up = +Z).
* `--depth`: relief. 1 = automatic: depth is squeezed along the camera rays until the depth extent is at most
  the width and the height (Mixxer fits the biggest side), so the photo seen from the camera does not change.
  The squeeze is projective (1/z' = 1/z0 + k (1/z - 1/z0)): floors and walls stay flat, the subject keeps most
  of its relief and far parts shrink most; the result line says how much ("depth squeezed to 29%, near parts
  63%"). Other numbers scale the relief behind the nearest parts along the camera rays: 0.5 (or 50%) is
  flatter, 2 deeper, 0 a flat card. The photo seen from the camera still does not change, so far parts move in
  or out with their depth and the fit to `--size` rescales the whole: the depth `info` shows is not scaled by
  exactly that number (the room test photo: 0.5 gave 66% of the automatic depth, 2 gave 135%). `real` keeps
  the depth exactly as the model measured it (right angles stay right angles: use it for splats you orbit in
  Blender).
* `--points`: how many points or splats (and at most that many mesh vertices), e.g. 50000, 50k or
  `points=50,000`; `auto` = by `--detail`. Given without a kind, it makes points. Clamped to 100..1,000,000
  (splats stop at 250,000 so the 3DGS PLY stays under ~17 MB for Chimera, the mesh at 65,535 vertices for
  Mixxer). When a limit cuts the count you asked for, the result's last line says so ("splats capped at
  250,000 ..."; a mesh alone: "mesh capped at 65,535 vertices"); a photo with fewer pixels than the count
  gives one point per pixel cell, and the count shows it.
* The background is removed by default: transparent pixels (alpha < 0.5, e.g. Chimera's
  `remove_background` cut-outs), sky, and (DA3) far backdrops it is unsure of. `--keep-background` keeps
  everything and puts pixels without depth on a backdrop.
* Silhouettes: a step between neighbouring pixels steeper than ~86 deg (EDGE_SLOPE 15) that stands out from the
  steps around it is a depth jump. Pixels the network smeared across it snap to the near or the far side.
  The mesh keeps both sides and turns the triangles across the jump into edge skirts, pushed back to the
  far side: no gap (dark outline) from the photo camera, no rubber sheet from the side. Points and splats keep
  both sides too. Smooth grazing surfaces (a floor far away, water) are not cut: the mesh's extra tests for
  long or steep-diagonal triangles act only within 2 grid cells of a jump (SHEET_RADIUS), and steps next to
  removed sky count as unknown, like the picture border. `generate(..., edges="drop")` is the old rule (edge
  pixels removed).
* The mesh also gets a material whose texture is the photo (with the removed background at alpha 0), for
  GLB export and Mixxer's "Your Picture" (`<slug>__photo.png`). Its vertex colours stay on the mesh
  (Mixxer reads those first); the material sets `use_vertex_colors=False` so the photo is not applied twice.
* Every object's `meta["photo"]` records the source, model, kind (mesh, points or splats), camera position and
  field of view, and `image`: the cut-out photo in the scene's images (one picture per run, shared by its mesh,
  points and splats). So `export <points> mixxer` (tiny triangles) also writes `<slug>__photo.png`.
* Points are round dots with radius 0.75 x the point spacing on the surface (`build.POINT_RADIUS`): seen from
  the photo camera they cover the picture (a square grid needs at least 0.707; the old 0.6 left a grid of
  pinholes, docs/photo-validation.md).

## Depth models

| short | key | role | licence | size | gives |
|---|---|---|---|---|---|
| da3 | da3-small | default | Apache-2.0 | 105 MB | depth + camera + confidence |
| da2 | da2-small | fallback | Apache-2.0 | 99 MB | relative depth (camera guessed: 55 deg) |
| moge | moge2-vits | quality | MIT | 141 MB | 3D points + normals + sky mask (slower) |

Files are pinned to a repository revision and checked by size and sha256 (`splatgen/models.py`); they live
in `config.models_dir()` (`$CHIMERA3D_MODELS`, else `<data>/models`) as `<key>/<repo path>`, e.g.
`models/da3-small/onnx/model.onnx` + `model.onnx_data`. `auto` uses the first installed of da3, da2, moge.

Measured on Blender renders with exact depth (`docs/photo-validation.md`, M4 Pro CPU, 768x512 photo, normal
detail): AbsRel after median scaling da3 0.085, da2 0.165, moge 0.045; field of view da3 51.7, moge 57.1 deg
(true 54.4); 0.09 s, 0.08 s and 0.60 s per photo; peak memory 0.7, 0.6 and 1.6 GB. Every `c3d photo ... all`
run took 0.7-2 s.

onnxruntime runs on the CPU by default: CoreML (`CHIMERA3D_DEPTH_EP=coreml`, static input shapes) spends 13-15 s
compiling DA2/DA3 in every new process, then runs DA2 18% faster, DA3 slower and MoGe the same. ORT's CoreML
model cache cannot live on exFAT/FAT/SMB volumes (the SSD): macOS '._' files break its copy ("File exists") and
the half-written cache breaks later runs, so on such volumes CoreML compiles in a temporary folder, and a CoreML
session that cannot be built runs on the CPU. macOS also keeps CoreML's own compile cache (~80 MB a model) in
`~/Library/Caches/<app>/com.apple.e5rt.e5bundlecache` unless `CFFIXED_USER_HOME` points elsewhere, and that
cache is never reused (each new process compiles again) while each run adds 50-80 MB. The c3d commands set
`CFFIXED_USER_HOME=<data>/cache/coreml/home/<pid>` when CoreML is asked for and the variable is not set
(CoreFoundation reads it when CoreML first runs, so setting it inside the process works), remove that folder at
exit and remove folders of ended processes: nothing new under `~/Library/Caches`, nothing left on the SSD. Other
hosts (the Blender extension) choose their own place. CoreML prints `getattrlist failed ...` to stdout for cache
files on exFAT; `depth.quiet_stdout` hides it while CoreML runs.

Background rules (checked on real photos and on a render with a true sky mask): DA3 drops pixels with
confidence < 1.05 that are also farther than the middle of the inverse-depth range. DA3-Small has no sky head
and rates sky and far terrain (hills, dunes, a far lake) both at 1.00, so far terrain goes with the sky; use
`--model moge` (or da2) to keep a landscape's hills. DA2 drops disparity below 0.5% of its 99th percentile:
DA2 gives sky exactly 0, while a room's far wall sits at ~4% (the old 5% cut removed whole walls). Both rules
apply only where such a region reaches the image border, so a low-confidence patch inside the subject (a
zebra's chest in Apple's sample photo) stays. MoGe uses its own mask (sky IoU 0.996 on the render, DA2 0.996).
Afterwards, disconnected bits smaller than 0.5% of the kept pixels are dropped (0.1% with `--keep-background`).

DA2's disparity has an unknown shift, so its far/near ratio is a guess: 8 when the picture has sky, else 2
(measured: a room 3.0, a person at a wall 1.4, food from above 1.5, outdoor scenes 8 and more). The old fixed
1:8 made every flat picture deep.

## Core package (`splatgen/`, numpy only)

Never imports chimera3d; onnxruntime is imported only when a model runs; Pillow only in `image_io.py`.
Images are `(H, W, 3|4)` arrays, sRGB (uint8 or float 0..1), row 0 = top (Blender's `Image.pixels` are
bottom-up: flip them).

```python
import splatgen
gen = splatgen.generate(rgba, "all", model="auto", detail="normal", size=2.0, models_dir=folder)
gen.mesh.positions, gen.mesh.faces, gen.mesh.colors, gen.mesh.uvs   # linear RGBA; uv origin bottom-left
gen.points.positions, gen.points.colors, gen.points.radii         # linear RGBA; radii: point_radius= below
gen.splats.positions, .scales, .rotations, .colors, .opacities    # sigmas, (w,x,y,z), sRGB, 0..1
gen.photo, gen.camera, gen.fov, gen.depth                          # cut-out photo, photo camera, DepthResult
splatgen.estimate(rgb, backend=fn)    # depth only; fn(rgb) -> DepthResult | {"depth"|"disparity", "K"|"fx".., ...}
splatgen.depth.BACKEND_OVERRIDE = fn  # inject depth for every call (tests, other hosts)
```

`generate` area-reduces pictures larger than `max_side` (2048) first, with premultiplied alpha, in column bands:
a 48 MP float RGBA array from Blender needs about 1.4 GB instead of about 10 GB, and every output is capped far
below that resolution anyway. `depth` takes a number or `"real"`; `size` falls back to 2 when it is not a
positive number. A backend's unusable camera (fx 0, NaN) falls back to a 55 degree lens; array-likes are depth.
`point_radius` sets the point radius / spacing: `build.POINT_RADIUS` (0.75, what `c3d photo` passes) covers the
photo; `generate`'s default stays 0.6 (`POINT_RADIUS_LEGACY`) until the Blender extension's external runner, which
recomputes the radii from the grid with 0.6, uses `POINT_RADIUS` too (its two runners must agree).

`DepthResult`: depth (H, W) at the image resolution (OpenCV camera frame), fx, fy, cx, cy in pixels of that
resolution, valid, confidence, normals, sky, model, net_size, seconds, info (`provider`, DA2 `far_near`).
Splats are WonderWorld-style surfels: rotation from the tangent frame [u, v, n] (neighbours across a depth jump
left out), sigma = 0.7071 x pixel footprint (clamped 0.25-4x), thickness 0.1, opacity 0.95, at most 250,000
(checked against 0.5 / 1.0 and opacity 0.8 / 1.0: all cover the photo fully; 0.7071 keeps the WonderWorld
choice). The mesh has at most 65,535 vertices, skirt copies included (the grid shrinks until they fit).

Writers (`splatgen.formats`): points PLY (xyz float + rgb uchar sRGB, Z-up), mesh PLY (+ `list uchar uint`
triangles, Z-up), 3DGS PLY (SH0; log scales, logit opacity; `frame="opencv"` by default, the usual 3DGS
camera frame that SuperSplat and Blender 5.3's own splat import expect, or `"z-up"`; a `frame=...` header
comment says which, and Chimera3D's PLY reader honours it), SPZ v3 (gzip, RUB frame; 12 fractional bits,
fewer for scenes wider than +-2 km instead of an error), PNG. Readers for tests.

## Standalone

```
cd plugins/splatgen
python -m splatgen photo.jpg --out DIR --as all [--model da3] [--frame z-up] [--depth real]
python -m splatgen models | python -m splatgen fetch da3
```
Writes `<name>__mesh.ply`, `__points.ply`, `__splat.ply`, `__splat.spz`, `__photo.png`, `__depth.png`,
`__c3d.json` (camera, counts, frames). `CHIMERA3D_FAKE_DEPTH=sphere` runs the whole pipeline with an
analytic depth (no weights) to try a host.

## Limits

One view: nothing behind the subject (camera moves reveal holes; edge skirts only continue the background a
pixel under each silhouette). Thin parts (arms, poles, a few pixels wide) get depth between the subject and
the background from DA3 and DA2 and float behind the subject; MoGe keeps them closer. DA2 has no confidence,
so plain backdrops it does not call sky stay as a far wall (use DA3/MoGe or a cut-out PNG), and its depth is a
guess (far/near 2 without sky, 8 with); on a cut-out it spreads the subject over half its range (a test
cut-out came out 1.45 deep for 1.1-1.2 with DA3 / MoGe), so the result is deeper than with the other models.
DA3 removes far terrain along with the sky. Sky seen only through a hole (a window, an arch) does not reach the
border and stays. Ground seen at a very grazing angle (the last few rows before far hills, depth steps of 30-50%
per grid cell) still gets cut; its skirts can dip under the ground line there (with exact depth: by 0.3 m at
85 m typically, up to a few percent of their distance).

Tests: `.venv/bin/python -m pytest tests/test_splatgen.py tests/test_splatgen_real.py -q` (the real-model tests
skip without the weights and the SSD's `test_assets` renders). Validation tools (`tools/`): `validate_depth.py`
(accuracy vs a render with exact depth), `make_sky_render.py` (the Blender render with a sky and its depth),
`blender_check.py` (import the Mixxer GLB and the 3DGS PLY in Blender 5.2.2 and render them).

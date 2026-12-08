# Photo -> 3D with the real depth models: validation

Date: 2026-12-06. Machine: Apple M4 Pro (10P+4E), 24 GB, macOS 26.5, Python 3.12.13, onnxruntime 1.32.0,
numpy 2.5.5, Blender 5.2.2. Code: `plugins/splatgen` (core in `splatgen/`). Everything below was run for real
with the three downloaded models: no injected depth, no stubs.

## What was tested

| Picture | Where | Ground truth | Tests |
|---|---|---|---|
| test_photo (768x512) | SSD `test_assets/test_photo.png` | exact planar depth, fx = 746.67 (54.4 deg) | a room: wall, floor, floating torus and head, cylinder, cube, ball; no sky |
| sky_figure (768x512) | SSD `test_assets/sky_figure.png`, made by `plugins/splatgen/tools/make_sky_render.py` (Cycles CPU) | exact planar depth, 0 = sky (35%) | upright figure, tree, rock, hills at 150-250 m, sky |
| person_wall (3048x2031) | `/Applications/Keynote.app/.../DocumentResources/7a/a731...jpeg` | none (MoGe as reference) | person standing at a brick wall: a nearly flat picture |
| heron_dunes (1355x1355) | `/Applications/Keynote.app/.../DocumentResources/7a/c1b2...jpeg` | none | a heron flying over dunes, sky |
| food_topdown (1434x1669) | `/Applications/Keynote.app/.../DocumentResources/9a/a2cf...jpeg` | none | a bowl from above: a flat picture |
| aerial (3840x2160) | `/System/Library/Wallpapers/.default/DefaultAerial.jpg` | none | lake, rocks, far mountains, sky |

`/System/Library/Desktop Pictures` holds only HEIC files and 214x130 thumbnails (Pillow cannot read HEIC), so
the Keynote stock photos and the default aerial wallpaper were used. Nothing was downloaded.

## Depth accuracy (tools/validate_depth.py)

AbsRel and delta1 (share of pixels within 1.25x) after median scaling; LS = after least-squares scale + shift in
depth; LS inv = scale + shift in inverse depth (the fair test for DA2's relative disparity); 3D = mean point
error / distance with the model's own camera and median scale; fov = horizontal field of view; far/near =
98th / 2nd percentile of depth. Times are warm CPU runs including pre- and post-processing.

Room (test_photo, true fov 54.4 deg, true far/near 3.03):

| model | detail | net input | AbsRel | delta1 | LS | LS inv | 3D | fov | far/near | s |
|---|---|---|---|---|---|---|---|---|---|---|
| da3 | draft | 336x224 | 0.046 | 0.978 | 0.034 | 0.037 | 0.080 | 45.3 | 3.44 | 0.05 |
| da3 | normal | 504x336 | 0.085 | 0.880 | 0.026 | 0.031 | 0.091 | 51.7 | 4.06 | 0.09 |
| da3 | high | 756x504 | 0.052 | 0.981 | 0.025 | 0.027 | 0.060 | 51.3 | 3.62 | 0.27 |
| da2 | draft | 336x224 | 0.159 | 0.663 | 0.049 | 0.044 | 0.161 | 55.0* | 1.98 | 0.04 |
| da2 | normal | 518x350 | 0.165 | 0.628 | 0.039 | 0.031 | 0.167 | 55.0* | 1.98 | 0.08 |
| da2 | high | 770x518 | 0.172 | 0.616 | 0.041 | 0.024 | 0.175 | 55.0* | 1.98 | 0.24 |
| moge | draft | 594x396 | 0.061 | 0.996 | 0.021 | 0.019 | 0.066 | 56.9 | 3.56 | 0.38 |
| moge | normal | 727x485 | 0.045 | 0.997 | 0.017 | 0.016 | 0.051 | 57.1 | 3.42 | 0.60 |
| moge | high | 768x512 | 0.050 | 0.998 | 0.018 | 0.019 | 0.069 | 60.7 | 3.52 | 0.82 |

\* DA2 has no camera: 55 deg is assumed (or EXIF). Before this work DA2 scored AbsRel 0.258 / delta1 0.53 here,
with far/near 7.8 and 48% of the picture (the whole back wall) removed as sky.

Sky scene (sky_figure; true far/near 42: ground from 4 m to the hills at 250 m):

| model | detail | AbsRel | delta1 | LS inv | fov | far/near | sky IoU | non-sky removed | s |
|---|---|---|---|---|---|---|---|---|---|
| da3 | draft | 0.358 | 0.554 | 2.41 | 46.6 | 3.87 | 0.581 | 38.8% | 0.05 |
| da3 | normal | 0.283 | 0.673 | 0.160 | 53.2 | 7.09 | 0.628 | 31.8% | 0.10 |
| da3 | high | 0.345 | 0.539 | 0.188 | 54.6 | 5.75 | 0.588 | 37.7% | 0.28 |
| da2 | normal | 0.267 | 0.665 | 0.138 | 55.0* | 7.61 | 0.996 | 0.2% | 0.08 |
| da2 | high | 0.260 | 0.667 | 0.088 | 55.0* | 7.59 | 0.996 | 0.2% | 0.25 |
| moge | draft | 0.194 | 0.705 | n/a | 54.9 | 18.3 | 0.995 | 0.2% | 0.38 |
| moge | normal | 0.207 | 0.699 | n/a | 56.0 | 16.1 | 0.996 | 0.2% | 0.60 |
| moge | high | 0.210 | 0.691 | n/a | 59.8 | 16.2 | 0.997 | 0.2% | 0.85 |

(MoGe's LS inv is meaningless here: the fit sends the 250 m hills to infinity.)

Findings:
* All three models get the shape right (LS inv 0.016-0.031 in the room). MoGe is the most accurate (AbsRel 0.045,
  delta1 0.997) and 6x slower than DA3. Its field of view is 2.7 deg too wide at normal, 6.3 deg at high (more
  tokens give worse focal estimates): normal stays the default.
* DA3's camera is good at normal and high (2.7 and 3.1 deg narrow; sky scene 1.2 deg / 0.2 deg) and poor at draft
  (9 deg narrow). Its depth needs a shift: LS 0.026 vs median-scaled 0.085, far/near 4.1 vs 3.0.
* DA3-Small has no sky head. It rates sky and far terrain both at confidence 1.00 (near ground 2.7) and gives sky
  no consistent depth (median 1.26 vs hills 2.03), so its background rule removes the hills and far ground with
  the sky (non-sky removed 32%). No DA3 signal separates them; MoGe or DA2 keep the hills.

## Pre- and post-processing checked against the numbers

* Input layout: DA3 rank 5 (1, 1, 3, H, W), DA2 (1, 3, H, W), MoGe (1, 3, H, W) plus num_tokens int64: as the
  graphs declare. Normalisation: ImageNet mean/std for DA2/DA3, none for MoGe (the graph does it).
* Resize rounding: DA3 768x512 -> 504x336 (upper-bound resize, nearest multiple of 14, area filter) as DA3's
  InputProcessor. DA2 uses long side 518 (the "fast" variant of DPTImageProcessor); its output is
  14*floor(dim/14) and is resized back with masked area/linear resampling.
* Output meaning: DA3 `predicted_depth` correlates with depth (r 0.987), not inverse depth; DA2 output is
  disparity (r 0.991 with 1/z); MoGe points need the focal/shift solve, checked against MoGe's own formulas.
* Intrinsics: DA3's K is in network pixels (fx 519.67 at 504 px) and scales to 791.9 at 768 px; MoGe's
  normalised focal converts with fx = f/2 sqrt(1+a^2)/a W. Both match the fov the table reports.
* Camera frame (checked on the real outputs and in Blender): image top -> +Z, image right -> +X, nearer ->
  smaller Y (the wall has the largest Y), 99.7-99.9% of the room's mesh faces face -Y, bottom at z = 0.
* No bug in the pre-processing; the bugs were in the post-processing (next section).

## Bugs found by the real models, fixed

| Problem (measured) | Fix |
|---|---|
| DA2 removed a room's far wall as sky (48% of test_photo): the rule was disparity < 5% of its 99th percentile, the wall sat at 3.7% | DA2 gives sky exactly 0 (ReLU): cut at 0.5%. Sky IoU 0.996 on sky_figure, 0% removed in the room |
| DA2's fixed far/near 1:8 made flat pictures deep (room 7.8 vs 3.0; food from above 7.2 vs 1.5 by MoGe). Its shift is not predictable from its output (fitted shift / p99 ranged -1.6 to +0.1 on six pictures) | 8 when the picture has sky (>= 1%), else 2. AbsRel 0.258 -> 0.165 in the room |
| Removing depth-edge pixels dropped both sides of every silhouette: thick dark outlines from the photo camera (mesh covers 94.9% of the room photo) | Edge skirts (below). Mesh covers 99.7%, splats 100% |
| MoGe lost the floating torus: with its rim pixels removed it became an "island" under 2% of the kept pixels | Silhouette pixels are no longer removed; islands are only specks left by background removal (0.5%) |
| The linear relief squeeze z' = z0 + k (z - z0) bent planes: the floor curved up into the wall like a bowl | Projective squeeze 1/z' = 1/z0 + k (1/z - 1/z0): planes stay planes, near relief is kept (the note says "near parts 63%"), far depth shrinks most |
| MoGe marks sky as invalid depth, not as removed: its sky stayed opaque in the Mixxer photo PNG and "background removed" said 0% | Sky counts as removed for every model |
| CoreML could not run at all with the cache on the SSD: ORT's copy of the compiled model hits macOS '._' files on exFAT ("File exists"), and the half-written cache broke later runs ("Failed to read model package") | No model cache on exFAT/FAT/SMB volumes (checked with statfs); a CoreML session that cannot be built runs on the CPU (`DepthResult.info["provider"]` says so) |

## Silhouettes: edge skirts

* A link between neighbouring grid pixels is a depth jump when its log-depth step is steeper than EDGE_SLOPE 15
  (tan of the angle to the image plane, ~86 deg; tau = 15 / focal in grid pixels, so it holds at any resolution)
  and either more than 2x the smaller of the steps two links away on each side, or more than 4 tau and 1.5x
  both neighbouring steps. The flank tests keep smooth grazing surfaces (a floor far away has large steps
  everywhere) and cut silhouettes even when the network blurred them over a few pixels.
* Flying pixels (a jump to a nearer and a jump to a farther neighbour) snap to the near or far side of their
  7x7 window, whichever is closer in log depth.
* Mesh: triangles across a jump become skirts: their near corners move back along their rays to the depth of
  that triangle's far corner. From the photo camera they cover exactly the same pixels (no gap); from the side
  they sit on the background (no rubber sheet). Skirt vertices count in the 65,535 budget (the grid shrinks
  until they fit). A first version pushed corners to the farthest depth of the 3x3 window, which reached the
  wall from inside a ball's rim and made 333 long streaks; per-triangle far depth fixed it (0 sheets).
* Points and splats keep both sides of a silhouette; tangents and normals ignore neighbours across a jump.
* The mesh also treats a triangle as a sheet when it is longer than 8 pixel footprints (stretch test) or its
  diagonal steps more than tau x 1.41, but since the review only within 2 grid cells of a cut link
  (SHEET_RADIUS): those two tests have no flank test, and elsewhere they turned smooth far ground into a
  staircase of skirts (section "Independent review").
* Measured on all six pictures x three models (after the review): no mesh triangle spans a depth ratio over 1.5
  (camera space, depth real); in the room none over 1.07 for any model. Faces between 1.1 and 1.23 remain only
  on smooth surfaces seen at a grazing angle with depth real (aerial/MoGe 1,558 faces on the far water, heron/MoGe
  61, person/MoGe 4, food/DA2 2): they are far ground, not silhouettes (no cut link within 2 cells).
* Settings compared: slope 10 left more small fragments from cuts on depth noise (room/DA3: 38 fragments vs 12
  at 15, 2 at 20; sky/DA3: 172 / 98 / 63); 20 let more mild sheets through on the person photo.

## Speed and memory (one 768x512 photo, normal detail)

Each row is a fresh process (`bench_one.py`); first = session creation + first estimate; peak = peak RSS.

| model | provider | first | warm | peak memory |
|---|---|---|---|---|
| da3 | CPU | 0.28 s | 0.086 s | 0.70 GB |
| da3 | CoreML, empty Apple cache | 15.3 s | 0.125 s | 1.18 GB |
| da3 | CoreML, second process | 14.7 s | 0.124 s | 1.18 GB |
| da2 | CPU | 0.19-0.22 s | 0.078 s | 0.59 GB |
| da2 | CoreML, empty Apple cache | 13.5 s | 0.064 s | 0.74 GB |
| da2 | CoreML, second process | 13.5 s | 0.064 s | 0.77 GB |
| moge | CPU | 0.71 s | 0.55 s | 1.61 GB |
| moge | CoreML (few nodes go to CoreML) | 2.2-3.0 s | 0.56 s | 1.63 GB |
| da3 draft / high | CPU | 0.22 / 0.51 s | 0.043 / 0.25 s | 0.41 / 1.45 GB |
| moge draft / high | CPU | 0.50 / 0.96 s | 0.36 / 0.76 s | 1.21 / 2.08 GB |

CPU stays the default: CoreML pays 13-15 s in every new process (ORT converts and compiles the graph; its own
model cache cannot be on the exFAT SSD) and then is 18% faster for DA2, 45% slower for DA3, equal for MoGe.
Full `c3d photo ... all` runs (depth + mesh + 200k points + 200k splats) took 0.7-1.9 s.

CoreML caches: Apple's compile cache goes to `~/Library/Caches/<app id>/com.apple.e5rt.e5bundlecache`
(~95 MB for DA2) whatever ORT is told; HOME does not move it, `CFFIXED_USER_HOME=<folder>` does (used for these
runs: the local cache stayed at its 1.1 MB). CoreML's GPU path also appended 1.6 MB to Python's Metal function
cache under `/var/folders/.../C/org.python.python` (could not be redirected). The ~95 MB written to the local
disk by the first trial run was removed again. The review found that this cache is never reused (every process
compiles again) but grows with every CoreML run (+13 entries, +52 MB on the SSD per DA2 run). Since then the c3d
commands set `CFFIXED_USER_HOME` to `<data>/cache/coreml/home/<pid>` themselves when CoreML is asked for (setting
it inside the process before CoreML first runs works: `~/Library/Caches/org.python.python/com.apple.e5rt.e5bundlecache`
stayed at 732 KB), remove that folder at exit and the folders of ended processes, and hide the `getattrlist
failed ...` lines CoreML prints to stdout for cache files on exFAT.

## Every picture x model (c3d photo ... all, then exports)

Coverage = share of the kept photo pixels the mesh / splats cover when rendered from the photo camera.
Depth kept = depth extent after / before the automatic squeeze. Files in MB of 1,000,000 bytes (Chimera and c3d
count 1024 x 1024 bytes a MB, so the room's Mixxer GLB, 1,769,828 bytes, is 1.77 here and 1.7 MB there; divide by
1.049 to compare): Mixxer GLB (mesh alone, `export ... mixxer --obj <name>`; 8-bit COLOR_0 at this run, about 14%
more since the 16-bit profile of phase 3), Blender GLB (mesh with the photo texture), SPZ and 3DGS PLY (200k
splats), points PLY. All under 30 MB; meshes at most 65,450 vertices.

| picture | model | s | mesh verts / tris | points | removed | depth kept | size m | coverage mesh / splats | Mixxer GLB | Blender GLB | SPZ | 3DGS PLY | points PLY |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test_photo | da3 | 0.9 | 64,122 / 123,830 | 199,654 | 0% | 29% | 2.00 x 1.02 x 1.02 | 99.7% / 100.0% | 1.77 | 3.13 | 1.32 | 11.18 | 3.00 |
| test_photo | da2 | 0.8 | 63,927 / 124,236 | 199,655 | 0% | 100% | 2.00 x 0.97 x 1.01 | 99.7% / 100.0% | 1.77 | 3.13 | 1.19 | 11.18 | 3.00 |
| test_photo | moge | 1.4 | 63,886 / 122,816 | 199,655 | 0% | 42% | 2.00 x 1.01 x 1.00 | 99.2% / 100.0% | 1.76 | 3.12 | 1.22 | 11.18 | 3.00 |
| sky_figure | da3 | 0.8 | 30,314 / 56,786 | 88,425 | 56% | 15% | 2.00 x 0.98 x 0.98 | 96.5% / 98.7% | 0.83 | 1.63 | 0.69 | 4.95 | 1.33 |
| sky_figure | da2 | 0.7 | 44,615 / 83,855 | 129,488 | 35% | 14% | 2.00 x 0.94 x 0.96 | 99.5% / 100.0% | 1.22 | 2.25 | 0.85 | 7.25 | 1.94 |
| sky_figure | moge | 1.3 | 49,283 / 83,842 | 129,446 | 35% | 5% | 2.00 x 0.85 x 0.85 | 99.0% / 100.0% | 1.29 | 2.40 | 0.83 | 7.25 | 1.94 |
| person_wall | da3 | 1.4 | 63,843 / 125,256 | 199,108 | 0% | 100% | 2.00 x 0.54 x 1.20 | 99.2% / 100.0% | 1.77 | 8.88 | 1.71 | 11.15 | 2.99 |
| person_wall | da2 | 1.3 | 64,037 / 125,256 | 199,108 | 0% | 100% | 2.00 x 0.97 x 1.16 | 99.7% / 100.0% | 1.78 | 8.89 | 1.55 | 11.15 | 2.99 |
| person_wall | moge | 1.8 | 65,450 / 129,168 | 199,108 | 0% | 100% | 2.00 x 0.38 x 1.17 | 99.2% / 100.0% | 1.82 | 8.96 | 1.47 | 11.15 | 2.99 |
| heron_dunes | da3 | 1.0 | 29,467 / 52,905 | 82,993 | 58% | 44% | 2.00 x 1.35 x 1.35 | 94.3% / 96.1% | 0.79 | 4.34 | 0.93 | 4.65 | 1.25 |
| heron_dunes | da2 | 0.9 | 42,706 / 70,811 | 110,580 | 44% | 21% | 2.00 x 1.16 x 1.19 | 98.4% / 99.8% | 1.11 | 4.87 | 1.17 | 6.19 | 1.66 |
| heron_dunes | moge | 1.5 | 43,074 / 69,429 | 108,380 | 46% | 7% | 2.00 x 1.14 x 1.14 | 98.6% / 99.9% | 1.11 | 4.87 | 1.17 | 6.07 | 1.63 |
| food_topdown | da3 | 1.2 | 63,919 / 124,278 | 199,548 | 0% | 100% | 1.80 x 0.93 x 2.00 | 98.7% / 99.7% | 1.77 | 6.24 | 2.05 | 11.18 | 2.99 |
| food_topdown | da2 | 1.1 | 64,124 / 121,828 | 199,548 | 0% | 100% | 1.89 x 0.92 x 2.00 | 98.7% / 99.7% | 1.76 | 6.23 | 2.03 | 11.18 | 2.99 |
| food_topdown | moge | 1.7 | 64,008 / 122,286 | 199,548 | 0% | 100% | 1.71 x 0.80 x 2.00 | 99.3% / 100.0% | 1.76 | 6.23 | 1.84 | 11.18 | 2.99 |
| aerial | da3 | 1.1 | 21,661 / 41,178 | 64,239 | 68% | 6% | 2.00 x 0.39 x 0.39 | 96.7% / 98.7% | 0.59 | 4.48 | 0.50 | 3.60 | 0.96 |
| aerial | da2 | 1.1 | 39,222 / 72,403 | 112,405 | 44% | 8% | 2.00 x 0.67 x 0.67 | 99.3% / 100.0% | 1.06 | 5.22 | 0.88 | 6.30 | 1.69 |
| aerial | moge | 1.8 | 46,934 / 72,473 | 112,612 | 44% | 0.27% | 2.00 x 0.62 x 0.63 | 98.6% / 100.0% | 1.19 | 5.47 | 0.87 | 6.31 | 1.69 |

The lower DA3 coverage on sky pictures is the ragged edge of its far-backdrop cut. The table was measured before
the review fix (section "Independent review"): since then the MoGe landscapes carry fewer skirt copies (mesh
vertices sky_figure 46,642, heron_dunes 42,883, aerial 43,458), every other mesh is within 0.2% and every
coverage is unchanged. Note: `export ... mixxer`
with every object merges the mesh with the points' tiny triangles (129,616 vertices, uint32 indices); for
Mixxer export the mesh object alone.

## Blender 5.2.2 (tools/blender_check.py, headless, Cycles on the CPU)

The Mixxer GLB imports as one mesh `C3D_<name>` with faces and a `Color` corner attribute (BYTE_COLOR), bottom
at z = 0.0002-0.0034, size within 0.5% of Chimera3D's; 90-99.9% of faces face -Y (90% on the person photo,
whose pavement faces up). Rendered with its colour attribute as emission (how Mixxer's scan dots show colours)
from the photo camera it reproduces the photo. The 3DGS PLY imports with `forward_axis='Z', up_axis='NEGATIVE_Y'`
(OpenCV frame) with every 3DGS attribute; with the Geometry Nodes quad preview (research section 10.2) it lines
up with the mesh (bbox within 2 cm) and renders in 0.6-1.4 s at 480 px, 16 samples. No EEVEE renders were made
(Blender's Metal shader cache stayed at 40,153,688 KB).

## Defaults chosen

| Setting | Value | Why |
|---|---|---|
| model auto | da3, then da2, then moge | fastest with a camera; MoGe is the most accurate (use `--model moge` for landscapes and thin subjects) |
| detail normal | da3 504 px, da2 518 px, moge 1800 tokens | da3 draft's camera is 9 deg off; high costs 3x for little; moge high has the worst fov |
| EDGE_SLOPE | 15 (~86 deg) | fewer noise cuts than 10, fewer sheets than 20 (section above) |
| edge skirts | on | no outlines from the camera, no rubber sheets from the side |
| relief | projective squeeze to depth <= min(width, height) | flat floors and walls; near parts keep 25-72% of their relief (room: 63% DA3, 72% MoGe) where the linear squeeze kept 29% / 42% everywhere |
| DA2 far/near | 8 with sky, 2 without | measured 3.0 (room), 1.4 (person at a wall), 1.5 (food), 8-165 outdoors |
| DA2 sky | disparity < 0.5% of p99, border-connected | sky is exactly 0 in DA2; a room's far wall is ~4% |
| islands | < 0.5% of kept pixels (0.1% with --keep-background) | the old 2% deleted a floating torus |
| splats | sigma 0.7071 pixel footprint, thickness 0.1, opacity 0.95 | 0.5 / 1.0 and opacity 0.8 / 1.0 all cover the photo; 0.5 is slightly sharper from the camera (8-bit error 1.18 vs 1.47), no difference from the side: kept the WonderWorld value |
| mesh | <= 65,535 vertices with skirts, stretch test 8 footprints within 2 cells of a cut | Mixxer's uint16 profile; 1.8 MB GLB; elsewhere the stretch test made far ground a staircase (review) |
| provider | CPU | see speed table |
| point radius | 0.75 x the point spacing (`POINT_RADIUS`) | round dots cover the photo from its camera; 0.6 left pinholes (section "Phase 3 fixes") |

## Preview images (SSD: /Volumes/Extreme SSD/Chimera3D_SSD/scratch/photo_real/)

* Before (phase 1 code): `before/test_{da3,da2,moge}_mesh_preview.png` (photo camera + three side views),
  `before/test_{da3,da2,moge}_mesh_views.png` (`c3d views`), `before/masks_depth_sheet.png` (depth and removed
  background per model and picture).
* Before/after side by side: `before_after_test_photo_{da3,da2,moge}.png`.
* After, every picture x model: `matrix/<picture>_<model>/<picture>_<model>_{mesh,splats}_preview.png`,
  `..._views.png` (`c3d views`), the exported files, and `matrix/matrix.json`.
* Blender renders: `blender/<picture>_<model>_blender_sheet.png` (Mixxer GLB as imported, vertex colours from the
  photo camera and two sides, 3DGS PLY from the photo camera and the side) and `blender/blender_check.json`.
* Depth and masks after the fixes: `masks_depth_sheet_after.png`. Accuracy tables as JSON: `validation/`.

## Known limits

* One image cannot see behind objects: every side view shows holes (the shapes of the objects, cast away from
  the camera). Skirts continue the background only one grid cell under each silhouette.
* Thin parts (arms, poles, wings a few pixels wide): DA3 and DA2 give them depth between the subject and the
  background (DA3 put the figure's arm 28% behind its body; truth 2%), so they float behind the subject. MoGe
  keeps them close.
* DA3 removes far terrain (hills, dunes, a far lake) along with the sky; DA2's depth is a guess (far/near 2 or 8);
  MoGe's field of view errs by 3-6 deg; DA3's by 1-3 deg at normal detail.
* Far ground in landscapes is squeezed hard (aerial: 0.27% of the measured depth kept, near parts 41%). Ground
  seen at a very grazing angle (the last rows before far hills, depth steps of 30-50% per grid cell) is still
  cut, even with exact depth: a few thin lines from far to the side, and skirts there can dip under the ground
  line (exact depth, sky_figure: 0.3 m at 85 m typically, at most 1.9 m).
* Flat pictures still get the depth the model believes: DA3 and MoGe gave the food-from-above photo far/near
  1.4-1.5. DA2 on a cut-out spreads the subject over half its guessed range (far/near 1.45 for a test cut-out
  where DA3 / MoGe gave 1.10 / 1.17), so DA2 cut-outs come out deeper.
* A small subject alone in removed sky (a bird under 0.5% of the kept pixels) is dropped as an island.

## Independent review (2026-12-06)

Everything in this file was re-run by a second agent: the accuracy tables reproduce to the last digit
(`tools/validate_depth.py`), the c3d path ran per model with Mixxer and Blender exports, and `tools/blender_check.py`
rendered fresh results in Blender 5.2.2 (Cycles CPU). Checked against the renders' exact depth (as a backend,
depth real): ground at world z = 0.000 (median), UVs equal the photo-camera projection (0.0 px), every face toward
the photo camera, field of view exact, splat colours = photo sRGB, mesh colours linear. 20 bad inputs (3x3 and
1x400 px, 8x3000 strips, all / almost all transparent, black, white, 8/16-bit grey, CMYK, animated GIF, empty and
non-image files, folders, missing files, soft alpha ramps) x 3 models x 2 modes: no crash; errors say what to type.

Found and fixed:

| Problem (measured) | Fix |
|---|---|
| The mesh's stretch and diagonal tests have no flank test: on smooth far ground every cut triangle became a skirt, so the floor turned into a staircase of vertical risers (dark stripes from the side; synthetic floor with depth real: 86% of faces beyond 20 m were risers; MoGe: 6,878 skirt copies on sky_figure, 10,200 = 22% of the vertices on aerial) | they act only within 2 cells of a cut link (SHEET_RADIUS). Synthetic floor: 14% beyond 20 m (0% between 8 and 30 m in the test); skirt copies 4,237 / 6,724; coverage from the photo camera unchanged on all 18 runs (e.g. room 99.5 / 99.5 / 98.7%) |
| `link_cuts` read a step next to removed sky as 0, so every steep link within 2 rows of the horizon was cut | removed neighbours count as unknown (like the picture border); a real jump next to the sky is still cut |
| The mesh's vertex budget loop returned the first grid that fit, even after one shrink overshot (checkerboard test: 2,028 vertices for a 5,000 cap) | it searches back up toward the budget (now 4,758) |
| With `CHIMERA3D_DEPTH_EP=coreml` macOS wrote 50-80 MB to `~/Library/Caches` (the system disk) on every run, never reused, and CoreML's `getattrlist failed ...` text (no newline) was glued to the command's result line on stdout | c3d sets `CFFIXED_USER_HOME=<data>/cache/coreml/home/<pid>` itself and removes it at exit (and folders of ended processes); stdout (C buffers included) is hidden while CoreML runs |
| `--detail ultra` was read as normal; the "keep the background" tip broke on file names with spaces | ultra / hq / highest = high, lowest / rough = draft; the tip quotes such names |

Before/after renders: `/Volumes/Extreme SSD/Chimera3D_SSD/scratch/photo_review/renders/staircase_before_after.png`
(c3d renderer: aerial and sky_figure with MoGe, auto and real depth) and
`/Volumes/Extreme SSD/Chimera3D_SSD/scratch/photo_review/blender_after/blender_side_before_after.png` (Blender
5.2.2: the builder's sky_figure side views next to the fixed ones, and the fixed aerial).

## Phase 3 fixes (2026-12-06)

**Point radius.** Points had radius 0.6 x the point spacing. Round dots on a square grid cover it only from
1/sqrt(2) = 0.707 up, so seen from the photo camera every cloud showed a regular grid of pinholes (the room:
grid step 1.40 px, dot radius 0.86 px). Now `POINT_RADIUS` = 0.75 (a margin over 0.707: grids are not exactly
square, the spacing changes with depth inside a neighbourhood, renderers filter the edges). Mean colour error
against the photo, rendered from the photo camera at 768x512 (`c3d photo ... points`, `c3d render --view
camera`; pixels the render covers):

| picture | model | 0.6 (before) | 0.75 (now) |
|---|---|---|---|
| test_photo | da3 | 4.30/255, p90 28.3 | 0.96/255, p90 1.0 |
| test_photo | moge | 4.60/255, p90 30.0 | 1.08/255, p90 1.3 |
| sky_figure | da3 | 2.61/255, p90 4.7 | 2.57/255, p90 3.3 |
| sky_figure | moge | 1.81/255, p90 3.0 | 1.20/255, p90 1.0 |

The room with other factors (c3d renderer): 0.65 1.69, 0.707 0.90, 0.72 0.92, 0.75 0.96, 0.8 1.03, 0.9 1.19,
1.0 1.36 /255. Blender 5.2.2 (headless, Cycles CPU, 16 samples; a point cloud with these radii, emission from its
colours, the photo camera): 0.6 gave 1.83/255 (p90 4.3) with visible speckle, 0.75 gives 0.84/255 (p90 1.0). A
flat wall rendered by c3d at 1.4x to 8x its point grid: 0.6 left 6-25% of the pixels darker at 1.4x, 4x, 5x, 6x
and 8x (none at 2x, 2.5x and 3x, where the dots happen to meet on pixel centres), 0.75 none at any of these
(`test_photo_points_cover_the_photo_from_its_camera`). The c3d photo command
passes `POINT_RADIUS`; `generate()` keeps 0.6 by default until the Blender extension's external runner (it
recomputes radii from the grid with 0.6 in `pipeline.radii_from_grid`) uses `POINT_RADIUS` too, because the
extension's two runners must give the same radii. The Mixxer export of points is unchanged (its tiny triangles
are sized from the spacing, not the radii).

**Photo metadata on points and splats.** Photo points and splats now carry the `meta["photo"]` the mesh has,
`image` included (the cut-out photo in the scene's images, one per run, shared by its mesh, points and splats),
so `export <points> mixxer` also writes `<slug>__photo.png`. The first line of the result keeps its form (the
Heads read it).

**Counts cut by a limit** are said on the result's last line: `splats capped at 250,000 (keeps the PLY under
~17 MB for Chimera)`, `mesh capped at 65,535 vertices (Mixxer's limit)` (a mesh alone), `points capped at
1,000,000`, `count raised to 100 (the least)`. A photo with fewer pixels than a limit limits the count itself
(one point per pixel cell): no note then.

**`--depth` numbers** scale the relief behind the nearest parts along the camera rays. The photo seen from the
camera stays the same, so the fit to `--size` rescales the result: on the room photo `--depth 0.5` kept 66% of
the automatic depth (0.67 m against 1.02 m at 2 m wide) and `--depth 2` 135% (1.38 m). The README said "half as
deep"; it now says flatter / deeper and gives these numbers. It also said a `--size` that is not a number falls
back to 2: only `splatgen.generate()` does; `c3d photo --size abc` is a parser error (0 and negatives give 2,
the most is 1000).

## Reproduce

```
.venv/bin/python -m pytest tests/test_splatgen.py tests/test_splatgen_real.py -q -p no:cacheprovider
.venv/bin/python plugins/splatgen/tools/validate_depth.py            # the room table
BLENDER_USER_RESOURCES=<temp> /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
    --python-exit-code 1 --python plugins/splatgen/tools/make_sky_render.py -- <out folder>
BLENDER_USER_RESOURCES=<temp> ... --python plugins/splatgen/tools/blender_check.py -- jobs.json
```

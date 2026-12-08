# Depth -> point cloud / Gaussian splat generator: research (Chimera3D + Blender 5.2.2)

Date: 2026-12-06. Author: research agent (depth-splat step). Status: research only, nothing built.
Scope: single photo -> monocular depth (ONNX, numpy + Pillow + onnxruntime, no PyTorch) -> point cloud,
3D Gaussian splats (3DGS) and depth mesh, for the Chimera3D plugin and an extension for official Blender 5.2.2,
feeding Mixxer / Blender on the main computer.

Sibling research files (same folder) that overlap and should be read together:
`blender-522-probe.md` (Blender 5.2.2 APIs, extension manifest, GN splat rendering incl. the sorted-blend
recipe and 1 M-point timings), `mixxer-ingest.md` (Mixxer's "Your Object" import contract, Mixxer-ready GLB
profile), `mixxer-cameras.md`, `chimera-agents.md`. Nothing here contradicts them; where both cover a topic
this file cites theirs.

How facts were checked (tags used below):
- **[verified-local]** run on this Mac (Apple M4 Pro 10P+4E, 24 GB, macOS 26.5, Blender 5.2.2 LTS, the
  project venv `/Users/fxfx/Desktop/Chimera3D/.venv` = Python 3.12.13, onnxruntime 1.32.0, numpy 2.5.5,
  Pillow 13.0.0). No model weights were downloaded (downloads need the user's OK); model I/O contracts were
  read from the ONNX graph headers by in-memory HTTP range reads.
- **[verified-src]** read in the upstream source / model card / HF API (URL + line numbers given).
- **[estimate]** reasoned, not measured.

---------------------------------------------------------------------------------------------------------

## 0. Decisions and recommendations (read this first)

1. **Default depth model: Depth Anything 3 Small (DA3-Small), Apache-2.0**, ONNX from
   `onnx-community/depth-anything-v3-small` (fp32, 105 MB in two files) or the fp16 (53 MB) / int8 (29 MB)
   re-exports in `en970/depth-anything-v3-small-onnx` (Apache-2.0). Why: it outputs **metric-free but true
   depth (not disparity) + per-image intrinsics (FOV) + confidence**, so unprojection needs no near/far guess and
   no FOV guess - the two heuristics that make DA2 point clouds look stretched or flattened. Same ViT-S/14 cost
   as DA2-Small. Caveat: the ONNX export is community-made (Nov 2025, 809 downloads), input is rank-5.
2. **Fallback / "safe" model: Depth Anything V2 Small (DA2-Small), Apache-2.0**, `onnx-community/
   depth-anything-v2-small` `onnx/model.onnx` (99 MB fp32, opset 14, plain ops only; 156k downloads; also
   int8 27 MB). Outputs relative inverse depth (disparity): needs the disparity->depth and FOV heuristics of
   section 4. Drop-in alternative with the identical interface: Distill-Any-Depth-Small (MIT).
3. **Quality option (geometry + normals + sky mask): MoGe-2 ViT-S (MIT)**, `Ruicheng/moge-2-vits-normal-onnx`
   (141 MB fp32, author's own export). Outputs affine point map + normals + validity mask + metric scale; needs
   a small focal/shift solve ported to numpy (section 2.3, tested). Slower (more tokens) and only fp32.
4. **Not usable commercially / not suitable**: DA2 Base/Large/Giant (CC-BY-NC-4.0), DA3 Large/Giant/Nested
   (CC-BY-NC-4.0), Apple Depth Pro, Depth Pro 2 and SHARP (Apple ML Research Model licence = research only),
   UniDepth (CC-BY-NC-4.0), MoGe-3 (1.25B/370M params, no macOS). Details in section 2.6.
5. **Runtime on this M4 Pro: use the CPU execution provider by default.** A synthetic ViT-S/14 encoder at
   1,370 tokens (518x518) runs in **63 ms on ORT 1.32 CPU** vs 94 ms with the CoreML EP (which also costs
   ~1.2 s session load) [verified-local]. fp16 weights on the CPU EP are **3.7x slower** (231 ms): ship fp32
   (or int8) for CPU, fp16 only for CoreML/DirectML/CUDA. Expected full DA2-S/DA3-S at ~518x392: ~0.1-0.2 s
   per image on M4 Pro CPU [estimate from the benchmark]; x86 pool machines a few times slower [estimate].
6. **Splats from one image = one Gaussian surfel per kept depth pixel** (WonderWorld FLAGS-style init, no
   optimisation): position = unprojected depth; rotation = local frame [tangent_u, tangent_v, normal] from depth
   gradients; tangent sigma = 0.7071 x one-pixel footprint (accounts for slant), normal sigma = 0.1 x tangent;
   opacity 0.95; colour = pixel sRGB as SH DC. Drop depth-discontinuity pixels (`(max3x3-min3x3)/depth > 0.04`)
   and sky. Tested end to end in numpy and rendered in Blender 5.2.2 (section 5, 10).
7. **Files**: write splats as the **standard 3DGS PLY, SH degree 0** (`x y z nx ny nz f_dc_0..2 opacity
   scale_0..2 rot_0..3`, float32, binary_little_endian, OpenCV frame) - accepted by SuperSplat/PlayCanvas,
   antimatter15, gsplat.js, KIRI's Blender add-on, splat-transform (all verified in their code), and - per its
   release notes, untested here - Blender 5.3's native importer (section 6). Ship splats as **SPZ** (gzip v3 writer, stdlib only: ~6 B/splat vs 68 B/splat PLY, measured).
   For Mixxer, ship a **triangle depth mesh as GLB with Draco** (Mixxer refuses meshes without faces; Draco GLB
   was 25x smaller than the PLY on the test mesh).
8. **Blender 5.2.2 has no native Gaussian splats** (5.3, released 2026-11-10, does). The 5.2.2 extension must
   render splats itself: built-in `wm.ply_import` keeps every 3DGS field as a POINT float attribute, then a
   Geometry Nodes "Instance on Points" quad per splat + an emission/transparent material with a Gaussian alpha
   (tested recipe in section 10.2; sorted-blend upgrade in `blender-522-probe.md` section 5.6).
9. **Packaging**: onnxruntime 1.32.0 has cp311-cp314 wheels for macOS 14+ arm64 (22.5 MB, CoreML EP included),
   Windows x64/arm64 (16-17 MB), Linux x86_64/aarch64 (23-28 MB); no macOS x86_64. Blender 5.2.2 needs cp313
   wheels: onnxruntime + protobuf + flatbuffers (numpy 2.3.4 and packaging are bundled). Pillow is not bundled
   in Blender: use `bpy.data.images` / OpenImageIO there, or bundle Pillow (4.9 MB).

---------------------------------------------------------------------------------------------------------

## 1. Environment facts (verified-local, 2026-12-06)

| Item | Value |
|---|---|
| CPU / RAM | Apple M4 Pro (`hw.perflevel0.physicalcpu` 10, `perflevel1` 4), 25,769,803,776 B |
| OS | macOS-26.5-arm64 |
| Project venv | `/Users/fxfx/Desktop/Chimera3D/.venv`: Python 3.12.13 (Homebrew), onnxruntime 1.32.0 (85 MB on disk), numpy 2.5.5 (34 MB), Pillow 13.0.0 (13 MB), fonttools 4.69.1 (23 MB), protobuf 7.36.2, flatbuffers 25.12.19 |
| ORT providers (macOS wheel) | `['CoreMLExecutionProvider', 'AzureExecutionProvider', 'CPUExecutionProvider']`, `ort.get_device() == 'CPU'` |
| Blender | `/Applications/Blender.app`, **5.2.2 LTS** (hash d13f752e3b9c, built 2026-09-15), bundled **Python 3.13.13**, numpy **2.3.4**, **zstandard 0.25.0**, requests 2.32.3, OpenImageIO, PyOpenColorIO, MaterialX, Cython; **no** Pillow, scipy, cv2, torch, onnxruntime |
| Native splats in 5.2.2 | none: no "splat"/"gaussian" strings in the binary or `5.2/scripts`; no `GeometryNodeSetPointCloudType` / `GeometryNodeImportSPZ` node types (those are 5.3) |
| Local depth models already present | none (only a proprietary Red Giant ONNX in `/Library/Application Support/Red Giant/` - do not use) |
| SSD | `/Volumes/Extreme SSD/Chimera3D_SSD` (exFAT, 1 MB clusters). Put models, CoreML compile caches and renders there; never thousands of small files |

---------------------------------------------------------------------------------------------------------

## 2. Monocular depth models with ready-made ONNX

### 2.0 Survey table

Sizes are exact bytes from the HF tree API / GitHub release API (2026-12-06). "I/O" was read from the ONNX
graph itself (in-memory range read of the protobuf header/tail) [verified-src].

| Model | Params | Weights licence | Ready ONNX (repo / files, bytes) | I/O (name: dtype [shape]) | Output meaning | Verdict |
|---|---|---|---|---|---|---|
| **DA3-Small** | 0.08B per README (ONNX holds ~26M fp32 weights) | **Apache-2.0** (depth-anything/DA3-SMALL card + README table) | `onnx-community/depth-anything-v3-small`: `onnx/model.onnx` 640,691 + `onnx/model.onnx_data` 104,702,464 (fp32). `en970/depth-anything-v3-small-onnx`: `onnx/model_fp16.onnx` 52,973,639, `onnx/model_quantized.onnx` 28,941,058 | in `pixel_values: f32 [batch_size, num_images, 3, height, width]`; out `predicted_depth [B,N,H,W]`, `confidence [B,N,H,W]`, `extrinsics [B,N,3,4]`, `intrinsics [B,N,3,3]` | **depth** (head exponentiates log-depth; larger = farther), scale arbitrary but consistent with the predicted intrinsics | **Default** |
| **DA2-Small** | 24.8M | **Apache-2.0** (GitHub README line 180: "Depth-Anything-V2-Small model is under the Apache-2.0 license. Depth-Anything-V2-Base/Large/Giant models are under the CC-BY-NC-4.0 license.") | `onnx-community/depth-anything-v2-small` (`onnx/`): `model.onnx` 99,060,839; `model_fp16.onnx` 49,642,442; `model_int8.onnx` = `model_quantized.onnx` = `model_uint8.onnx` 27,258,801; `model_q4.onnx` 27,404,416; `model_q4f16.onnx` 19,126,267; `model_bnb4.onnx` 26,077,648 | in `pixel_values: f32 [batch_size, 3, height, width]`; out `predicted_depth: f32 [batch, 14*floor(height/14), 14*floor(width/14)]` | relative **inverse depth** (affine-invariant disparity, larger = nearer, ReLU'd so >= 0) | **Fallback** |
| Distill-Any-Depth-Small | 24.8M (DA2-S arch) | MIT (xingyang1/Distill-Any-Depth-Small-hf card; GitHub repo MIT) | `open-noodle/distill-any-depth-small`: `depth/model.onnx` 100,949,951 (fp32, opset 18), `depth/model_int8.onnx` 28,621,414 | in `pixel_values: f32 [1,3,height,width]`; out `predicted_depth: f32 [1,height,width]` | relative disparity (card: "Relative inverse depth (disparity): larger is nearer, with no fixed scale") | DA2 drop-in |
| **MoGe-2 ViT-S (normal)** | 35M | **MIT** (Ruicheng/moge-2-vits-normal card; repo MIT, DINOv2 code Apache-2.0) | `Ruicheng/moge-2-vits-normal-onnx`: `model.onnx` 140,852,051 (fp32 only); vitb: 419,411,850 | in `image: f32 [batch_size,3,height,width]` (RGB 0..1, normalised inside), `num_tokens: int64 []`; out `points [B,H,W,3]`, `normal [B,H,W,3]`, `mask [B,H,W]` (sigmoid), `scale [B]` | affine-invariant point map (z needs a shift) + unit normals + valid mask (sky/infinity = invalid) + metric scale | **Quality option** |
| MiDaS v2.1 small | ~17M (from ONNX size) | MIT (isl-org/MiDaS) | GitHub release `v2_1/model-small.onnx` 66,764,249 | in `0: f32 [1,3,256,256]` (RGB 0..1; normalisation baked in: Sub/Div at the graph start); out `797: f32 [1,256,256]` | relative inverse depth | Legacy fallback only (256x256 static, old quality) |
| Metric3D v2 ViT-S | ~38M (from ONNX size) | code BSD-2-Clause (repo); HF card says cc0-1.0 | `onnx-community/metric3d-vit-small`: `onnx/model.onnx` 150,739,433; `onnx/model_fp16.onnx` 75,778,144 (fp16 input!) | in `pixel_values [B,3,H,W]`; out `predicted_depth`, `predicted_normal [B,3,..]`, `normal_confidence`, at `4*floor(3.5*floor(H/14))` | metric depth in a canonical camera (focal 1000) -> rescale by real focal | Possible later; heavier, odd output size |
| Depth Pro (Apple) | ~0.95B (from ONNX size) | **apple-amlr = research only** (apple/DepthPro card); `onnx-community/DepthPro-ONNX` is labelled apple-ascl but the weights are AMLR | fp32 3.8 GB, fp16 1.9 GB, q4f16 600 MB | - | metric depth + focal | **Excluded** |
| Depth Pro 2 S/B/L/H (Apple, 2026-11) | 24M (S) | **apple-amlr research only** ("for research use only: non-commercial scientific research and academic development") | community `christianengel/DepthPro2-S-ONNX` 98 MB fp32 / 51 MB fp16 | - | metric depth (+ separate focal net) | **Excluded** (licence) |
| SHARP (Apple, 2025-12) | - | **apple-amlr research only** | none; `apple/Sharp` `sharp_2572gikvuh.pt` 2,809,738,232 | - | direct single-image 3DGS (OpenCV frame) | **Excluded** (licence, size) |
| UniDepth v2 ViT-S | - | **CC BY-NC 4.0** (repo LICENSE) | community `ibaiGorordo/unidepth-v2-vits14-onnx` 311,734,100 | - | metric depth + camera | **Excluded** |
| DA2-Base/Large | 97.5M/335M | **CC-BY-NC-4.0** | onnx-community repos | - | - | **Excluded** |
| DA3 Large/Giant/Nested (+ -1.1) | 0.35B-1.4B | **CC BY-NC 4.0** per README table (note: HF metadata of `DA3-LARGE-1.1` says apache-2.0 - conflicting, treat as NC) | various community | - | - | **Excluded** |
| DA3Mono-Large / DA3Metric-Large | 0.35B | Apache-2.0 | `Jens-Duttke/Depth-Anything-3-MONO-ONNX` fp16 688 MB / q4f16 352 MB | - | depth / metric depth (+ sky) | Too big for "light"; ok as an optional HQ download |
| DA2 metric (Hypersim/VKITTI) Small | 24.8M | HF cards carry **no licence**; trained on Hypersim / Virtual KITTI (VKITTI is CC BY-NC-SA) | `k-okada/depth-anything-v2-metric-small-onnx` 98,983,136 x2 | - | metric depth | **Avoid** (licence unclear) |
| MoGe-3 (2026-08-18) | 1.25B / 370M | MIT code | none official | - | - | **Excluded**: README "macOS is not supported: MoGe-3 depends on FlexGEMM ... Triton publishes no macOS wheels" |

Pinned revisions and checksums of the files to download (sha256 = HF LFS oid) [verified-src]:

| File (URL = `https://huggingface.co/<repo>/resolve/<commit>/<path>`) | Bytes | sha256 |
|---|---|---|
| `onnx-community/depth-anything-v3-small` @ `0b6a7f3bf5595f9950b91389e0da3a0de130324c` `onnx/model.onnx` | 640,691 | `396008798244a074297fd88e450433b1357fc687f534939375c804ded86e7b2a` |
| same repo `onnx/model.onnx_data` (must sit next to model.onnx) | 104,702,464 | `802bb24741e67f5bb2b369fc64d40afe11439cc895d676d658d65cfb75c9860f` |
| `en970/depth-anything-v3-small-onnx` @ `4cf0e2d05358b223ce873d1a696b3fb707c83c5d` `onnx/model_fp16.onnx` | 52,973,639 | `3270eaa0904b673fde73c38bd37cb048d6e055b905d94788a696fa4416cc6688` |
| same repo `onnx/model_quantized.onnx` (int8) | 28,941,058 | `b6eaf064414e1474c88ca58cdafe414771e058996b99ea58e694e256e8738b43` |
| `onnx-community/depth-anything-v2-small` @ `4472b7362082ad9968fee890ca0f1e5aca36b93d` `onnx/model.onnx` | 99,060,839 | `afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c` |
| same repo `onnx/model_fp16.onnx` | 49,642,442 | `2df6223f206b5164e21f664ace61dabeb9bb6a49b8b5a3e00510b4807d0f5b04` |
| same repo `onnx/model_int8.onnx` | 27,258,801 | `01aa7a23de3f4a0ee1a2bb9997e6918104c85a9f95dea46d27b9b3fb0c6b9001` |
| same repo `onnx/model_quantized.onnx` | 27,258,801 | `fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d` |
| same repo `onnx/model_q4f16.onnx` | 19,126,267 | `eca72971aea64216d767c70c534160de53b5435b588d362bac6dbd5a73f9bf1e` |
| `Ruicheng/moge-2-vits-normal-onnx` @ `e50ffda41565591092adea54c6ac83d6212e1e23` `model.onnx` | 140,852,051 | `24eacb5dc7a2c54c7bc98f7de085ffbed79ad006ea5b664c2c2cdc02ff3a52f0` |
| `open-noodle/distill-any-depth-small` @ `27f1d11ab96b74db0bcd7bf622dc93f978a58055` `depth/model.onnx` | 100,949,951 | `4d5099890a147bb4fd78eac10dc464eabc64504bd65cb8a3f2e4ef72964978d0` |
| same repo `depth/model_int8.onnx` | 28,621,414 | `1d39f3ec136bc868de2faee9fbf1f7d1fced198213457b6e18431cdf085d0485` |
| `https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx` | 66,764,249 | (GitHub asset; no LFS hash) |

Download note: these are plain HTTPS GETs (HF also accepts `/resolve/main/`). Store them on the SSD
(e.g. `/Volumes/Extreme SSD/Chimera3D_SSD/models/<name>/`), check size + sha256, and never fetch at run time
inside Chimera's Head sandbox (no network there, section 8.2). Downloading needs the user's approval.

### 2.1 Depth Anything V2 Small (fallback) - exact contract

Files: section 2.0. Two ONNX flavours exist on HF:
- `onnx-community/depth-anything-v2-small` (2024 export; ir_version 9, **opset 14**, producer pytorch 2.3.0):
  plain ops only - `Add 150, Mul 90, Gather 73, MatMul 72, ReduceMean 50, Concat 42, Transpose 42, Unsqueeze 41,
  Div 39, Conv 31, Reshape 30, Shape 26, Sub 25, Pow 25, Sqrt 25, Relu 17, Softmax 12, Erf 12, Slice 9,
  Resize 6, ConvTranspose 2, Equal/Where/Expand/Squeeze 1`. **Use this one** (works on CPU, CoreML, DirectML).
  `model_fp16.onnx`: same graph with fp16 weights and float32 I/O (keeps `pixel_values`/`predicted_depth`
  float32). `model_quantized/int8/uint8.onnx`: dynamic quantisation (`DynamicQuantizeLinear 79,
  MatMulInteger 48, ConvInteger 31`), CPU EP only. `model_q4f16.onnx`: `MatMulNBits` (com.microsoft), CPU/WebGPU.
- `onnx-community/depth-anything-v2-small-ONNX` (2026-04-14; ir 10, **opset 21 + com.microsoft**: fused
  `MultiHeadAttention 12, SkipLayerNormalization 23, Gelu 12`; external `.onnx_data`): faster on the ORT CPU EP
  / WebGPU but the contrib ops cannot go to CoreML. Sizes: model 127,382 + 98,798,080; fp16 180,471 +
  50,392,064; quantized 162,005 + 38,414,848; q4 159,342 + 27,466,240; q4f16 212,397 + 20,200,448.

Preprocessing (two equivalent references) [verified-src]:
- HF `preprocessor_config.json`: `DPTImageProcessor`, `size {height: 518, width: 518}`, `keep_aspect_ratio:
  true`, `ensure_multiple_of: 14`, `resample: 3` (bicubic), `do_rescale: true`, `rescale_factor:
  0.00392156862745098`, `do_normalize: true`, `image_mean [0.485, 0.456, 0.406]`, `image_std [0.229, 0.224,
  0.225]`, `do_pad: false`.
- Official repo `depth_anything_v2/dpt.py` lines 187-213 (`infer_image` / `image2tensor`): `Resize(width=518,
  height=518, resize_target=False, keep_aspect_ratio=True, ensure_multiple_of=14, resize_method='lower_bound',
  image_interpolation_method=cv2.INTER_CUBIC)`, `NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224,
  0.225])`, image = `cv2.cvtColor(raw, BGR2RGB) / 255.0`; output `F.relu(depth)` (line 182) then
  `F.interpolate(depth[:, None], (h, w), mode="bilinear", align_corners=True)` back to the photo size (line 192).
- Rule: **H and W must be multiples of 14** (output is `14*floor(dim/14)`). "lower_bound" = shorter side 518
  (e.g. 1024x768 -> 686x518 = 1,813 tokens); a "fast" variant uses longer side 518 (1024x768 -> 518x392 =
  1,036 tokens, ~1.8x cheaper). `net_size()` in section 10 implements both exactly (DA2 rounds to the nearest
  multiple of 14 and only ceils when below 518).
- Tensor: NCHW float32 = `(rgb/255 - mean) / std`, RGB order.

Postprocessing: output is affine-invariant disparity. Convert with section 4.1 (percentile-normalise, then
linear interpolation in inverse depth between `1/far` and `1/near`), intrinsics from an assumed FOV (4.2).
Reference unprojection in the official repo, `metric_depth/depth_to_pointcloud.py` lines 99-103 (metric
models): `x = (u - W/2) / fx * z; y = (v - H/2) / fy * z` with default `--focal-length-x 470.4`.

### 2.2 Depth Anything 3 Small (default) - exact contract

- Graph (onnx-community, ir 8, **opset 18**, producer pytorch 2.9.1), standard ops incl. `Einsum 26, Sin 26,
  Cos 26` (RoPE), `ScatterND 6`, `Tan 2` (FOV -> focal), `Range 43`, `LayerNormalization 48`, `Erf 12`,
  `Softmax 12`, `Conv 31`, `ConvTranspose 2`, `Resize 6`. No contrib ops. Same I/O in the en970 fp16 and int8
  files (int8 = `onnx.quantize` dynamic: `DynamicQuantizeLinear 82, MatMulInteger 53, ConvInteger 31`).
- Input: `pixel_values: float32 [batch_size, num_images, 3, H, W]` - feed `x[None]` of the NCHW tensor, i.e.
  shape `(1, 1, 3, H, W)`.
- Preprocessing = DA3 `InputProcessor` (`src/depth_anything_3/utils/io/input_processor.py`): `process_res=504`,
  `process_res_method="upper_bound_resize"` (lines 70-71): longest side -> 504 with `cv2.INTER_CUBIC` when
  upscaling else `cv2.INTER_AREA` (lines 324-334), then each side to the **nearest** multiple of 14 (ties go up;
  lines 365-382), then `T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])` (line 56).
  Examples: 1024x768 -> 504x378; 1920x1080 -> 504x280; 1344x768 -> 504x294. Pillow `BICUBIC` for upscale and
  `Image.reduce`/`BOX`-like for downscale is an adequate stand-in for INTER_CUBIC/INTER_AREA.
- Outputs:
  - `predicted_depth [B,N,H,W]`: **depth**. en970's implementation (`depth-realtime/src/lib/depth-worker.ts`
    lines 31-34): "V2 emits affine-invariant *inverse* depth: larger is nearer. V3 exponentiates log depth in
    its head, so it emits depth directly and larger is farther ... V3 also takes a rank-5 input".
  - `intrinsics [B,N,3,3]`: pixels of the **network input** size; from DA3 `model/utils/transform.py`
    lines 41-65: `fy = (H/2)/tan(fov_h/2)`, `fx = (W/2)/tan(fov_w/2)`, `cx = W/2`, `cy = H/2`. Scale `K[0]` by
    `W_out/W_net` and `K[1]` by `H_out/H_net` if the depth is resized.
  - `confidence [B,N,H,W]`: higher = more reliable (DA3's GLB export, `utils/export/glb.py` lines 36-62:
    base `conf_thresh=1.05`, clamped into `[P40, P90]` of the confidences; `num_max_points=1_000_000`).
  - `extrinsics [B,N,3,4]`: identity-ish for one image; ignore.
- DA3-Small has **no sky head** (README model table: "Sky Seg" only for Nested, Metric, Mono). Use confidence
  + a far-depth percentile cut (DA3 fills sky to the 98th percentile of non-sky depth: `sky_depth_def=98.0`,
  glb.py lines 28-33) - section 4.4.
- en970's fidelity/timing table for fp32 vs int8 at 322 px in the browser: Pearson r 0.9977/0.9902/0.9984;
  218->101, 171->113, 127->90 ms. Their notes: the fp16 file was converted with ORT's float16 converter
  ("onnxconverter_common" fails on the 81 int64->fp32 Cast nodes of the rotary embeddings), and "measured in
  the browser it runs at DA2's speed, not faster". V3 kept "179 distinct levels against V2's 10" in the far
  third of a deep portrait.

### 2.3 MoGe-2 ViT-S (quality option) - exact contract and numpy post-processing

- Docs `microsoft/MoGe/docs/onnx.md`: "The ONNX model only includes the raw forward() pass, which outputs
  intermediate predictions (affine point map, normal map, floating point mask, metric scale). You will need to
  implement any required post-processing steps separately". FP32, dynamic resolution, variable token count.
- Graph (ir 7, opset 14, pytorch 2.7.0): outputs are named `points, normal, mask, scale` (the docs' export
  snippet says `metric_scale`; the published file uses `scale`). One `If` node; `Constant 855`.
- Input `image`: RGB float32 in **[0,1]**, NCHW, **no normalisation** (done inside: `DINOv2Encoder.forward`
  resizes to `(rows*14, cols*14)` bilinear - **without antialias in ONNX mode** - and normalises with ImageNet
  mean/std; `moge/model/modules/dinov2_encoder.py`). Pre-shrink large photos with Pillow (antialiased) to about
  the internal size.
- `num_tokens` (int64 scalar): suggested 1200-2500 (README); `moge/model/v2.py` default
  `num_tokens_range = [1200, 3600]` and `num_tokens = int(min + resolution_level/9 * (max-min))` (line 275).
  Internal grid: `base_h = round(sqrt(num_tokens/aspect))`, `base_w = round(sqrt(num_tokens*aspect))`
  (lines 180-184). 1800 tokens on 4:3 -> 37x49 patches = 518x686 px.
- Raw outputs (`forward`, v2.py lines 175-230): `points` after `_remap_points` (positive z), `normal`
  L2-normalised, `mask = sigmoid(...)`, `scale = exp(...)`, all already at the input H x W.
- Post-processing = `MoGeModel.infer` (v2.py lines 283-321): `mask_binary = mask > 0.5`; `focal, shift =
  recover_focal_shift(points, mask_binary)` (or focal from a known FOV: `focal = a / sqrt(1+a^2) /
  tan(fov_x/2)`, a = W/H); `fx = focal/2 * sqrt(1+a^2)/a`, `fy = focal/2 * sqrt(1+a^2)` (normalised by W and H),
  `cx = cy = 0.5`; `points[...,2] += shift`; `mask &= z > 0`; `depth = z`; `points =
  depth_map_to_point_map(depth, K)` (force_projection); `points *= scale; depth *= scale`.
- `recover_focal_shift` (`moge/utils/geometry_torch.py` lines 118-175; numpy solver in
  `geometry_numpy.py` lines 82-115) solves `min_shift || f(shift) * xy/(z+shift) - uv ||^2` with `f` in closed
  form, on a 64x64 nearest-downsampled map, with `scipy.optimize.least_squares(method='lm', x0=0, ftol=1e-3)`.
  **Ported to numpy without scipy** (LM on one variable + a feasible coarse start) in section 10.1
  `recover_focal_shift`; recovers (focal, shift) exactly on synthetic maps in ~1 ms [verified-local].
- Mesh / edge cleaning in `moge/scripts/infer.py` lines 140-165: `mask_cleaned = mask &
  ~utils3d.np.depth_map_edge(depth, rtol=threshold)` with `--threshold` default **0.04** (the help string says
  0.01, the code says 0.04), `build_mesh_from_map(points, image/255, uv_map, normal, mask=mask_cleaned,
  tri=True)`, then **OpenGL export convention**: `vertices * [1, -1, -1]`, `uv * [1, -1] + [0, 1]`.

### 2.4 Distill-Any-Depth-Small

Same contract as DA2 (`pixel_values` -> `predicted_depth`, disparity, ImageNet mean/std, multiples of 14,
short side 518 per the open-noodle card). The open-noodle export "is the depth head's final resize, which
becomes a scale factor so height and width stay dynamic" (unmodified weights). Use as an alternative DA2
weight set if it looks better on the user's images.

### 2.5 MiDaS v2.1 small

`tf/run_onnx.py` (tag v2_1): `Resize(256, 256, resize_target=None, keep_aspect_ratio=False,
ensure_multiple_of=32, resize_method="upper_bound", image_interpolation_method=cv2.INTER_CUBIC)` +
`PrepareForNet()` only (no NormalizeImage - it is inside the graph), input RGB/255, output resized back with
INTER_CUBIC. Static 256x256 means low detail; keep only as an emergency fallback (66.8 MB, MIT).

### 2.6 Licence flags (summary)

- Apache-2.0 / MIT, OK to ship and use commercially: DA2-Small, DA3-Small, DA3-Base, DA3Mono-Large,
  DA3Metric-Large, Distill-Any-Depth (all sizes per their cards), MoGe-1/2 (MIT), MiDaS (MIT), Metric3D (BSD-2).
- **Non-commercial / research-only**: DA2 Base/Large/Giant, DA3 Large/Giant/Nested (+1.1), UniDepth,
  Apple Depth Pro, Depth Pro 2, SHARP (AMLR text: "Research Purposes ... does not include any commercial
  exploitation, product development or use in any commercial product or service").
- Unclear: DA2 metric Small checkpoints (no licence field; trained on NC data).

---------------------------------------------------------------------------------------------------------

## 3. Runtime: measurements, estimates and session setup

### 3.1 Measured on this Mac [verified-local]

Synthetic ViT-S/14 **encoder** (12 layers, dim 384, 6 heads, MLP 1536, random fp32 weights, built in memory
by `scratchpad/tools/vit_bench.py`, no download). Median of 5 runs after warm-up, ORT 1.32.0:

| Tokens (input) | GFLOP (encoder only) | CPU EP (default threads) | CoreML EP `MLProgram`/`ALL` | CoreML EP `CPUAndGPU` |
|---|---|---|---|---|
| 1,037 (518x392) | ~64 | **40 ms** | 64 ms (+1.23 s load) | 65 ms (+0.91 s load) |
| 1,370 (518x518) | ~93 | **63 ms** | 94 ms (+1.21 s) | 96 ms (+0.91 s) |
| 1,800 (518x686) | ~136 | **99 ms** | 126 ms (+1.24 s) | 120 ms (+0.94 s) |

- CPU EP threads at 1,370 tokens: 4 threads 75 ms, 2 threads 84 ms (the M4's matrix units do the work, so
  thread count matters little).
- **fp16 weights on the CPU EP: 231 ms (default threads) / 273 ms (4 threads)** = 3.7x slower than fp32.
- CoreML EP logged "number of partitions supported by CoreML: 24 ... nodes supported 192 of 216" for this
  graph: fragmentation erases the ANE/GPU advantage. Real DA2/DA3 graphs (Shape/Gather/Unsqueeze chains, Erf,
  Einsum, ScatterND) are likely to fragment too; ScatterND/Einsum/If/Range are not in ORT's MLProgram op list
  (ORT CoreML EP docs).
- **CoreML + dynamic shapes**: with symbolic input dims the ANE runtime prints `E5RT encountered an STL
  exception. msg = Input: pixel_values has unbounded dimension which is not supported` and falls back. Fix
  verified: `SessionOptions.add_free_dimension_override_by_name(name, value)` for every symbolic input dim
  (DA2: `batch_size`, `height`, `width`; DA3: + `num_images`; MoGe: `batch_size`, `height`, `width`) plus
  CoreML option `RequireStaticInputShapes='1'` -> no error; the session then reports fixed input shape
  `[1, 3, 392, 518]`.

Published reference points [verified-src]:
- Apple's Core ML DA2-Small (`apple/coreml-depth-anything-v2-small`, F16 49.8 MB, Apache-2.0), Neural Engine:
  MacBook Pro M1 Max 32.80 ms, M3 Max 24.58 ms, iPhone 15 Pro Max 33.90 ms, iPhone 12 Pro Max 31.10 ms (eval at
  518x396). That is the ceiling a perfectly converted graph could reach; ORT's CoreML EP does not get there.
- fabio-sim/Depth-Anything-ONNX: RTX 4080, CUDA EP, 518x518: ViT-S 13.3 ms, ViT-B 29.3 ms, ViT-L 83.2 ms.

### 3.2 Estimates for the real models [estimate]

- DA2-Small / DA3-Small at 518x392 on M4 Pro CPU EP: encoder ~40 ms + LayerNorm/GELU/attention overhead +
  DPT head -> **~0.08-0.2 s**; at 686x518 ~0.15-0.35 s. First session creation ~0.2-0.5 s (fp32 99-105 MB).
- MoGe-2 ViT-S: ~0.1-0.2 s at 1200 tokens, ~0.3-0.6 s at 2500-3600 tokens, + ~1 ms focal/shift solve.
- x86 pool machines (8-core AVX2, CPU EP fp32): 2-5x the Mac numbers; the int8 dynamic-quant files usually help
  on VNNI CPUs (measure). Windows GPUs: `onnxruntime-directml` (separate wheel, 25 MB, latest 1.24.4) with the
  fp16 file.
- Post-processing (numpy, section 10.1) at 518x392 (203k splats): unproject + edges + normals + splat params
  **0.052 s**, PLY write 0.005 s [verified-local].
- Measure the real models during the build: run each candidate 5x on 3 photos, CPU vs CoreML, fp32 vs int8.

### 3.3 Session setup (provider options) [verified-local + verified-src]

ORT CoreML EP provider options (onnxruntime.ai CoreML EP page): `ModelFormat` (`MLProgram` | `NeuralNetwork`,
default NeuralNetwork), `MLComputeUnits` (`CPUOnly` | `CPUAndNeuralEngine` | `CPUAndGPU` | `ALL`, default ALL),
`RequireStaticInputShapes` (`0`/`1`), `EnableOnSubgraphs` (`0`/`1`), `SpecializationStrategy` (`Default` |
`FastPrediction`), `ProfileComputePlan` (`0`/`1`), `AllowLowPrecisionAccumulationOnGPU` (`0`/`1`),
`ModelCacheDirectory` (path; empty = off; ORT does not invalidate it - put a `CACHE_KEY` in model metadata or
clear it when the model changes). Point the cache at the SSD
(`/Volumes/Extreme SSD/Chimera3D_SSD/cache/coreml/<model>`); one compiled model is one small directory.
The official macOS PyPI wheels include the CoreML EP; Windows/Linux wheels are CPU (+Azure) only.

Recommended policy: CPU EP by default everywhere; CoreML EP opt-in (`--ep coreml`) on Macs after a benchmark;
DirectML EP when `onnxruntime-directml` is installed; CUDA EP when `onnxruntime-gpu` is installed. Always set
`graph_optimization_level = ORT_ENABLE_ALL` and fix the symbolic dims to the actual input size (one session per
input size; cache sessions by `(model, H, W)`).

---------------------------------------------------------------------------------------------------------

## 4. From network output to 3D

### 4.1 Relative disparity -> plausible depth (DA2, Distill-Any-Depth, MiDaS)

These models predict `d = a * (1/z) + b` with unknown `a > 0, b` per image ("affine-invariant inverse depth").
Without metric data the cheapest plausible inverse is to fix the nearest and farthest planes:

```
lo, hi = percentile(d[valid], 1), percentile(d[valid], 99)
dn     = clip((d - lo) / (hi - lo), 0, 1)                 # 1 = nearest, 0 = farthest
z      = 1 / (dn * (1/near - 1/far) + 1/far)             # dn=1 -> near, dn=0 -> far, finite everywhere
```

i.e. linear interpolation in inverse depth (exactly the affine model with the shift chosen so the far
percentile lands on `far`). Defaults: `near = 1.0` (scene units = "metres-ish"), `far = near * ratio` with
`ratio = 8` for whole scenes/landscapes, `3` for a single object/portrait, `20` for vistas; expose `ratio` as
the one depth knob agents may turn ("depth_strength"). Large ratios stretch the background; small ratios
flatten it. Prefer DA3/MoGe when geometry matters: they remove this guess.

### 4.2 Camera intrinsics

- Pinhole, principal point at the image centre: `fx = fy = 0.5 * W / tan(fov_x / 2)`, `cx = W/2`, `cy = H/2`,
  pixel centres at `u + 0.5`. Unproject (OpenCV camera frame, x right, y down, z forward):
  `X = (u + 0.5 - cx) / fx * z`, `Y = (v + 0.5 - cy) / fy * z`, `Z = z`.
- DA2-family has no FOV: default **fov_x = 55 deg** (~35 mm-equivalent; DA2's own metric script default
  470.4 px at 640 px width = 68.5 deg); allow an override and, when available, read EXIF focal length.
- DA3: use its `intrinsics` (scaled to the depth map size). MoGe: use the recovered focal (2.3).
- Keep the camera (fov, W, H, near, far) in a JSON sidecar so Chimera3D/Mixxer can start the shot at the
  original viewpoint, where single-image splats look perfect, and bound camera moves (4.5).

### 4.3 Depth discontinuities ("flying pixels")

utils3d (`EasternJournalist/utils3d`, MIT) `utils3d/numpy/maps.py` lines 318-360 `depth_map_edge`:
`diff = maxpool3x3(depth) + maxpool3x3(-depth)` (= local max - local min), `edge |= diff / depth > rtol`;
MoGe uses `rtol = 0.04` (infer.py). Drop edge pixels from splats/points and from mesh quads (a quad is kept only
when all 4 corners are kept: `build_mesh_from_map`, maps.py lines 215-262). Optional normal-based edges:
`normal_map_edge(normals, tol_degrees)` (maps.py lines 391-427). MoGe also has
`depth_occlusion_edge_numpy` (geometry_numpy.py lines 149-164: fg/bg edges where `disp > (1+tol)*mean`, tol 0.1).
WonderWorld (arXiv 2406.09394) marks edges where `||grad D|| > T` (no T given).

### 4.4 Sky and background

- MoGe-2: `mask > 0.5` already excludes sky/infinity.
- DA3-Small: valid = `confidence >= clamp(1.05, P40(conf), P90(conf))` (DA3 GLB export) and `depth <=
  P98(depth)` (DA3 sets sky to P98); DA3Mono/Metric-Large have a sky head (`compute_sky_mask(sky, threshold=0.3)`
  = `sky < 0.3` is non-sky, `utils/alignment.py` lines 54-65).
- DA2-family: sky has disparity ~0 -> `dn < 0.02` after the 1/99 percentile normalisation (tunable `sky_cut`).
- What to do with it: (a) drop (default for meshes/points), or (b) **backdrop**: put sky pixels on a sphere /
  plane at `far * 1.2` with 2x larger sigmas and opacity 1 so camera moves never reveal black (good for
  Mixxer-style motion). DA3's GS export also trims a border of `int(8/256 * H)` / `int(8/256 * W)` pixels
  (`utils/gsply_helpers.py` lines 135-143) because border predictions are worse - optional.

### 4.5 Disocclusion (single-image limit)

A single view has no data behind foreground objects; any camera translation reveals holes (rendered test,
section 10.3). Mitigations, cheapest first: keep camera moves small and start at the source camera (store it);
the backdrop layer (4.4b); edge "skirts" (assign edge pixels the far-side depth `maxpool3x3(depth)` instead of
dropping them, so the background continues under the silhouette); proper fixes (inpainting a background layer,
WonderWorld's 3-layer FLAGS, multi-view generation) are out of scope for the light build.

---------------------------------------------------------------------------------------------------------

## 5. Splats from one image (how existing work does it, and the recipe used here)

### 5.1 Sources

- **WonderWorld (Yu et al., CVPR 2025, arXiv 2406.09394), FLAGS "Fast LAyered Gaussian Surfels"**, geometry-based
  init (no densification, 100 Adam iterations afterwards): position Eq. 6 `p = R^-1 (d K^-1 [u, v, 1]^T - T)`;
  orientation Eq. 7 `Qz = n, Qx = (u x n)/||u x n||, Qy = (n x Qx)/||n x Qx||` with up `u = [0,1,0]^T`;
  scale Eq. 8 `s_x = d / (k f_x cos(theta_x))`, `s_y = d / (k f_y cos(theta_y))` with **k = sqrt(2)**,
  "cos(theta_x) denotes the cosine between n and n_img after both being projected to the XoZ plane";
  covariance `Q diag(s_x^2, s_y^2, eps^2) Q^T` with tiny thickness eps; opacity init **0.1** (because they
  optimise afterwards); colour = pixel RGB; sky handled as a separate dome layer; depth from Marigold.
  The Nyquist argument: sampling interval `T_N = d/(f cos theta)`.
- **INRIA 3DGS init from a point cloud** (`scene/gaussian_model.py` lines 149-171): `scales = log(sqrt(dist2))`
  repeated x3 where `dist2` = mean squared distance to the 3 nearest neighbours (`simple_knn.distCUDA2`), rotation
  identity `[1,0,0,0]`, opacity `inverse_sigmoid(0.1)`, colour `RGB2SH(rgb) = (rgb - 0.5)/C0`.
- **DA3 GS export** (`utils/gsply_helpers.py`): writes **DC-only** PLYs by default (`save_sh_dc_only=True`),
  prunes border Gaussians and far depth percentiles (section 4.4).
- **MoGe** (2.3) and **utils3d** (4.3) for edge removal and grid meshes. **Apple SHARP** (research-only) is the
  learned version of the same idea (single image -> metric 3DGS, OpenCV frame, "less than a second on a
  standard GPU"), useful only as a quality reference.

### 5.2 Recipe implemented and tested here (section 10.1 `splat_params`)

Per kept pixel `(u, v)` with point `P(u,v)` (OpenCV frame) and unit normal `n` (facing the camera):

1. Normal: average of the 4 neighbour cross products (utils3d `point_map_to_normal_map`, maps.py lines
   429-482), flipped so `n . P < 0`. Accuracy on a synthetic plane: mean 0.0018 deg [verified-local].
2. Footprint vectors: `t_u = (P[v,u+1] - P[v,u-1])/2`, `t_v = (P[v+1,u] - P[v-1,u])/2` (one-sided at borders).
   They already contain WonderWorld's `d/(f cos theta)` per axis.
3. Frame: `e1 = normalize(t_u - (t_u.n) n)`, `e2 = n x e1`, `R = [e1 e2 n]` (columns; det = +1), quaternion
   `(w,x,y,z)` by Shepperd's method, sign so `w >= 0`.
4. Sigmas: `s1 = k * |t_u . e1|`, `s2 = k * |t_v . e2|` with **k = 0.7071** (= 1/sqrt(2), WonderWorld), clamped to
   `[0.25, 4] * k * z/fx` (kills edge blow-ups, keeps grazing surfaces covered), `s3 = 0.1 * min(s1, s2)`.
   Store `log(s)`. Measured on a slanted plane: s1 = 0.707 px-footprint, s2 = 0.845 (slant), s3 = 0.0707.
5. Opacity: `logit(0.95) = 2.944` (no optimisation follows, so near-opaque; lower, e.g. 0.6, gives a softer
   "dust" look). Colour: `f_dc = (rgb_srgb01 - 0.5) / 0.28209479177387814` (display sRGB, the 3DGS convention).
6. Density: one splat per network-resolution pixel (518x392 -> <=203k splats, 13.8 MB PLY, ~1-2 MB SPZ). For a
   lighter file subsample the keep-mask on a 2x2 grid and pass `stride=2` while computing footprints on the
   full map. Cap at ~250k splats for Chimera Head outputs (32 MB per file limit, section 8.2).

Rendered in Blender 5.2.2 from the source camera it reproduces the photo; from an offset camera it shows the
correct slanted plane, the object popping out and the expected disocclusion hole (section 10.3).

---------------------------------------------------------------------------------------------------------

## 6. File formats

### 6.1 Standard 3DGS PLY (INRIA layout) [verified-src]

`graphdeco-inria/gaussian-splatting` @ `54c035f7834b564019656c3e3fcc3646292f727d`, `scene/gaussian_model.py`:
- `construct_list_of_attributes` (lines 225-237): `['x','y','z','nx','ny','nz']`, then `f_dc_0..2`, then
  `f_rest_0..(3*(deg+1)^2-4)` (45 for degree 3), then `opacity`, `scale_0..2`, `rot_0..3`; all `'f4'`
  (`save_ply` lines 239-256; `normals = np.zeros_like(xyz)`; `PlyElement.describe(elements, 'vertex')` ->
  one element named `vertex`, binary little-endian via plyfile).
- f_rest order: `_features_rest` is `(N, 15, 3)`; `save_ply` does `transpose(1, 2).flatten(start_dim=1)` ->
  **channel-major**: `f_rest_0..14 = R` coefficients 1..15, `15..29 = G`, `30..44 = B` (lines 244-245;
  `load_ply` reshapes `(N, 3, (deg+1)^2 - 1)`, line 293).
- Activations (`setup_functions`, lines 32-47): `scaling_activation = torch.exp` (PLY stores **log sigma**),
  `opacity_activation = torch.sigmoid` (PLY stores the **logit**), `rotation_activation = normalize` (PLY stores
  an unnormalised quaternion), covariance `L = R S` with `S = diag(exp(scale))`, `Sigma = L L^T`.
- Quaternion order: `utils/general_utils.py` `build_rotation` (lines 78-99): `r = q[:,0]` (real part),
  `x = q[:,1], y = q[:,2], z = q[:,3]` -> **rot_0 = w, rot_1..3 = x,y,z**.
- Colour: `utils/sh_utils.py` `C0 = 0.28209479177387814` (line 26), `RGB2SH(rgb) = (rgb - 0.5)/C0` (line 114);
  render colour = `clamp(C0 * f_dc + higher bands + 0.5, 0, ...)`.
- `load_ply` (lines 263-310) asserts `len(f_rest) == 3*(max_sh_degree+1)^2 - 3`: the **INRIA trainer** wants
  `--sh_degree 0` for DC-only files; viewers do not care (6.2).

DC-only ("SH degree 0") files are normal: DA3 writes them by default; KIRI's importer comments "Higher-order
spherical-harmonic attributes (f_rest_*) are optional: degree-0 Gaussian splats contain only f_dc_*"
(`src/import_ply.py` lines 69-71).

Coordinate frame: 3DGS PLYs are conventionally in the **OpenCV/COLMAP camera frame (x right, y down, z
forward)** (SHARP: "We follow the OpenCV coordinate convention (x right, y down, z forward)"; Blender 5.3 notes:
"The typical convention for the coordinate system is Z as the Forward axis and -Y as the Up axis"; Spark's
loader example: "Re-orient from OpenCV to OpenGL coordinates" `splatMesh.quaternion.set(1, 0, 0, 0)` = 180 deg
about X). **Write splat PLYs in the OpenCV frame** and add a header comment saying so.

### 6.2 Who accepts what (SH0 files) [verified-src]

| Consumer | SH0 (no f_rest) | Other requirements found in code |
|---|---|---|
| PlayCanvas engine / SuperSplat (`src/scene/gsplat/gsplat-data.js` `get shBands()` lines 379-394; `src/framework/parsers/ply.js`) | yes: `shBands` = {9:1, 24:2, 45:3, 72:4}[count of f_rest] `?? 0` | **format must be `binary_little_endian`** ("Unsupported ply format"); header lines limited to `comment/format/element/property` (anything else -> "Unrecognized header value"); fast path when a single `vertex` element has all-`float` properties; `list` properties throw; also reads `opacity_linear` if present; `comment SplatRenderMode: mip` marks anti-aliased splats |
| antimatter15/splat viewer (`main.js` `processPlyBuffer` lines 474-627) | yes (never reads f_rest) | header must contain `end_header\n` and `element vertex N\n`; little-endian; if no `scale_0`: scale 0.01 and identity rot; if no `f_dc_0`: uses `red/green/blue`; if no `opacity`: alpha 255 |
| gsplat.js (`src/loaders/PLYLoader.ts`, MIT) | yes (reads f_dc, opacity, scale, rot only) | `end_header\n`, `element vertex N\n` |
| KIRI 3DGS Render add-on (Blender >= 5.1) | yes (comment in code, above) | needs `f_dc_0..2, opacity, scale_0..2, rot_0..3` after `bpy.ops.wm.ply_import` |
| splat-transform CLI (PlayCanvas, MIT) | yes | reads PLY/compressed PLY/SOG/SPZ(v2-4)/SPLAT/KSPLAT/LCC; writes PLY, compressed PLY, SOG, SPZ (`--spz-version 3|4`, default 4), GLB, HTML viewer; a PLY with `scale_0/1` but no `scale_2` is read as 2DGS |
| Spark (sparkjs.dev 2.x, three.js) | expected (reads the standard "gsplat" PLY; SH0 not stated in the docs) | PLY ("original gsplat", compressed, and plain x/y/z/r/g/b point clouds), SPZ, SPLAT/KSPLAT (by extension only), SOG/zip, RAD |
| Blender 5.3 native | expected (release notes: auto-detects 3DGS PLY "based on the geometry and attributes"; not tested here) | assumes Z forward / -Y up; SPZ <= v4 also |
| INRIA trainer/viewers | only with `--sh_degree 0` | asserts f_rest count |

### 6.3 antimatter15 `.splat` (32 bytes per splat, little-endian) [verified-src]

From `convert.py` lines 10-50 and `main.js` lines 307, 550-627, 376-399:

| Bytes | Field | Encoding |
|---|---|---|
| 0-11 | position x,y,z | float32 |
| 12-23 | scale x,y,z | float32 **linear** = `exp(scale_i)` |
| 24-27 | r,g,b,a | uint8: `clip((0.5 + C0*f_dc) * 255)`, `a = sigmoid(opacity) * 255` |
| 28-31 | quaternion | uint8: `clip(q/|q| * 128 + 128)`, order **(w, x, y, z)** (rot_0..3); decoded `(b - 128)/128` |

No header; count = `filesize / 32`. Files are sorted by `-(exp(s0+s1+s2) * sigmoid(opacity))` (largest first).
No SH beyond DC, no frame metadata. Readers: antimatter15, Spark (by extension), splat-transform (read only).

### 6.4 Niantic SPZ [verified-src]

`nianticlabs/spz` (MIT): README "File Format" + `src/cc/load-spz.cc`, `src/cc/splat-utils.h`.
- Canonical frame **RUB** (right, up, back = OpenGL/three.js); PLY is "typically RDF". Convert OpenCV (RDF)
  -> RUB by `(x, -y, -z)` and quaternion `(x, y, z, w) -> (x, -y, -z, w)` (conjugation by 180 deg about X; the
  library does the same with `flipP = flipQ = (1, -1, -1)`).
- **v4 (current, default writer)**: 32-byte plaintext header `struct NgspFileHeader { uint32 magic = 0x5053474e
  ("NGSP"); uint32 version = 4; uint32 numPoints; uint8 shDegree; uint8 fractionalBits; uint8 flags; uint8
  numStreams; uint32 tocByteOffset; uint8 reserved[12]; }`, then a TOC and one **zstd** frame per attribute
  stream (positions, alphas, colors, scales, rotations, SH). Python 3.13 has no stdlib zstd, but **Blender 5.2
  bundles `zstandard` 0.25.0**.
- **v1-3 (legacy, gzip of one stream)**: 16-byte header `<IIIBBBB>` = magic, version, numPoints, shDegree,
  fractionalBits, flags (0x1 antialiased, 0x2 extensions), reserved; then, in this order (`serializePackedGaussians`,
  load-spz.cc lines 615-638): positions, alphas, colors, scales, rotations, sh. Detection: bytes `1f 8b` = gzip
  legacy, `NGSP` = v4. The library still writes v1-3 when asked (`o.version < 4` -> "Legacy gzip path").
- Per-attribute encoding (packGaussians, lines 340-420; `colorScale = 0.15f`, splat-utils.h line 15):
  positions 24-bit signed fixed point per axis, `round(v * 2^fractionalBits)` (writer uses 12), little-endian
  3 bytes; scales `uint8 = round((log_sigma + 10) * 16)` (range -10 .. 5.94); alphas `uint8 =
  round(sigmoid(logit) * 255)`; colors `uint8 = round(f_dc * 0.15 * 255 + 127.5)`; rotations v3/v4 =
  "smallest three": index of the largest |component| in bits 30-31, then three 10-bit fields (sign bit + 9-bit
  magnitude `round(511 * |q_i| / sqrt(0.5))`), first written component in the highest bits; quaternion order
  inside SPZ is **(x, y, z, w)**; v2 stored 3 bytes `x,y,z` with `w >= 0`; SH: int8-like `round(x*128) + 128`,
  bucketed (5 bits for degree 1, 4 for higher), color channel fastest.
- Measured with the writer in section 10.1 (round-trip-decoded with a reader mirroring
  `unpackQuaternionSmallestThree`, splat-utils.h lines 86-112): **5.76 B/splat** on coherent synthetic depth
  splats, 18.2 B/splat on random data; errors at the format's quantisation limits (pos 1/8192, alpha 1/510,
  f_dc 0.013, log-scale 0.031, quaternion |dot| >= 0.999998).
- Readers: Blender 5.3 (<= v4), Spark, splat-transform (v2-4), Niantic web tool. Not antimatter15/gsplat.js.

### 6.5 glTF: `KHR_gaussian_splatting` [verified-src]

`KhronosGroup/glTF/extensions/2.0/Khronos/KHR_gaussian_splatting/README.md` - **Status: "Complete, Ratified by
the Khronos Group"** (added 2026-01-27, editorial review 2026-04-15, component types rebased 2026-10-13).
- Primitive `mode` MUST be `POINTS` (0); extension object: `kernel` (required; only `"ellipse"`), `colorSpace`
  (required; `"srgb_rec709_display"` or `"lin_rec709_display"`), `projection` (default `"perspective"`),
  `sortingMethod` (default `"cameraDistance"`). Material is ignored for splat rendering (used by fallback).
- Attributes: `POSITION` (VEC3); `KHR_gaussian_splatting:ROTATION` (VEC4 unit quaternion, **glTF order x,y,z,w**;
  float32/snorm8/snorm16); `KHR_gaussian_splatting:SCALE` (VEC3, **linear**, non-negative; float32, uint8/unorm8,
  uint16/unorm16); `KHR_gaussian_splatting:OPACITY` (SCALAR, **linear 0..1**; float32/unorm8/unorm16);
  `KHR_gaussian_splatting:SH_DEGREE_0_COEF_0` (VEC3 float32, required, the raw DC coefficient);
  `..._SH_DEGREE_1_COEF_[0-2]`, `_2_COEF_[0-4]`, `_3_COEF_[0-6]` (m from lowest to highest).
- Colour: `Color_diffuse = SH_0,0 * 0.2820947917738781 + 0.5`. Fallback `COLOR_0` = that, clamped, decoded to
  linear when `srgb_rec709_display`, alpha = opacity. 3-sigma cut-off; display-referred ("like
  KHR_materials_unlit"). Recommended to train/store in the glTF frame (+Y up), else rotate positions,
  quaternions and SH on load.
- SPZ-compressed variant `KHR_gaussian_splatting_compression_spz_2` is still an **open PR (#2531, updated
  2026-10-30)**.
- Known implementations listed in the spec: CesiumJS, Cesium Native, JSplat, 3dgs_ply2gltf. Blender 5.3 imports
  "glTF Gaussian Splats" (commit d73e2817bb). Blender 5.2.2's glTF importer turns a POINTS primitive into a
  mesh with 0 faces and a `Color` attribute (verified-local) - i.e. no splats.

### 6.6 Measured sizes (same 18,292-splat / 35,458-triangle synthetic scene) [verified-local]

| Output | Bytes | Per element |
|---|---|---|
| 3DGS PLY SH0 with nx,ny,nz (17 floats) | 1,244,340 | 68 B/splat (56 B without normals) |
| `.splat` | 585,344 | 32 B/splat |
| SPZ v3 (gzip) | 105,340 | **5.76 B/splat** |
| plain points PLY (xyz float + rgb uchar) | 274,559 | 15 B/point |
| depth mesh PLY (xyz + rgb + faces) | 735,571 | - |
| depth mesh GLB, Blender exporter, no Draco | 579,520 | - |
| depth mesh GLB, Draco level 6 (Chimera's setting) | **28,816** | 25x smaller than PLY |
| depth mesh GLB, Draco level 10, position q 12, colour q 8 | 23,116 | - |
| full-size run 700x518 net input: 362,600 splats | PLY 24.66 MB, SPZ 1.58 MB | - |

(Synthetic data is smoother than photos; expect Draco/SPZ gains of roughly 8-15x on real images [estimate].)

### 6.7 Frames per consumer (what to write) [verified-local]

| Output | Frame to write | Why |
|---|---|---|
| 3DGS PLY (splats) | OpenCV (x right, y down, z fwd) | de-facto 3DGS convention (6.1); Blender 5.3 expects it; import into 5.2 with `forward_axis='Z', up_axis='NEGATIVE_Y'` |
| SPZ | RUB (`(x,-y,-z)`, quat `(x,-y,-z,w)`) | SPZ canonical frame |
| GLB / glTF (mesh, points, KHR splats) | glTF/OpenGL: `(x, -y, -z)` from OpenCV (MoGe: `vertices * [1, -1, -1]`) | Blender's glTF importer bakes Y-up -> Z-up: `(x, y, z)_gltf -> (x, -z, y)_blender` |
| PLY mesh / points for Blender & Mixxer | Blender Z-up: `(x, z, -y)` from OpenCV | `wm.ply_import` defaults (`forward_axis='Y'`, `up_axis='Z'`) do no conversion |
| OBJ | glTF/OpenGL frame (Y up) | `wm.obj_import` defaults convert `-Z forward, Y up` |

All three conversions are proper rotations (det +1), so triangle winding stays valid: grid triangles
`(a=(r,c), b=(r+1,c), c=(r+1,c+1))` + `(a, c, d=(r,c+1))` face the camera (100% in the test).

---------------------------------------------------------------------------------------------------------

## 7. Blender

### 7.1 Blender 5.2.2 facts relevant to splats/points/meshes [verified-local]

`bpy.ops.wm.ply_import` properties (RNA dump): `global_scale` FLOAT 1.0, `use_scene_unit` False,
`forward_axis` 'Y', `up_axis` 'Z' (enum X, Y, Z, NEGATIVE_X, NEGATIVE_Y, NEGATIVE_Z), `merge_verts` False,
`import_colors` 'SRGB' (NONE, SRGB, LINEAR), `import_attributes` True.
`bpy.ops.wm.ply_export`: `forward_axis` 'Y', `up_axis` 'Z', `global_scale`, `apply_modifiers` True,
`export_selected_objects` False, `collection` '', `export_uv` True, `export_normals` False, `export_colors`
'SRGB', `export_attributes` True, `export_triangulated_mesh` False, `ascii_format` False.

Import behaviour (test files written with the section 10.1 writers):
- 3DGS PLY (with a `comment` line) -> **MESH, 0 faces**; POINT-domain FLOAT attributes `f_dc_0, f_dc_1,
  f_dc_2, opacity, scale_0, scale_1, scale_2, rot_0, rot_1, rot_2, rot_3` with the exact file values, plus
  `normal` (FLOAT_VECTOR) from `nx ny nz`. **No colour attribute.**
- The axis options are applied as the **object rotation**, vertex data untouched: `forward_axis='Z',
  up_axis='NEGATIVE_Y'` -> `rotation_euler == (-1.5708, 0, 0)`. Hence GN that reads the per-point quaternions in
  object space stays consistent with the positions. (World bbox of the OpenCV-frame splat PLY imported this way
  == world bbox of the same scene written directly in Blender frame.)
- `uchar red green blue [alpha]` -> `Col` FLOAT_COLOR, POINT, active; with `import_colors='SRGB'` 128 ->
  0.2159 (sRGB decoded to linear), with `'LINEAR'` 128 -> 0.502. So write plain sRGB bytes from the photo.
- PLY with `element face` + `property list uchar int vertex_indices` -> faces kept (+ `sharp_face`).
- glTF import (`bpy.ops.import_scene.gltf`): Y-up -> Z-up baked into vertices `(x, y, z) -> (x, -z, y)`;
  `COLOR_0` (UNSIGNED_BYTE normalized VEC4) -> `Color` **BYTE_COLOR**, CORNER domain for triangles, POINT for
  a POINTS primitive; a POINTS primitive becomes a MESH with 0 faces. `COLOR_0` is linear by the glTF spec.
- glTF export options that worked: `export_format='GLB'`, `export_vertex_color='ACTIVE'`, `export_normals=False`,
  `export_draco_mesh_compression_enable=True`, `export_draco_mesh_compression_level` (0-10),
  `export_draco_position_quantization`, `export_draco_color_quantization`; the Draco GLB re-imports with
  `Color` (BYTE_COLOR, CORNER). Chimera already exports this way (`app/turntable.py` lines 112-118: Draco on,
  level 6, `export_image_format='WEBP'`, quality 85).
- Node types present in 5.2.2 (created by name): `GeometryNodeImportPLY` (inputs `Path`; output **`Mesh`** -
  5.3 renames it `Geometry`), `GeometryNodeImportOBJ`, `GeometryNodeImportSTL`,
  `FunctionNodeQuaternionToRotation` (inputs W, X, Y, Z), `FunctionNodeRotationToQuaternion`,
  `FunctionNodeAlignRotationToVector`, `FunctionNodeAxesToRotation`, `FunctionNodeEulerToRotation`,
  `GeometryNodeInstanceOnPoints` (inputs Points, Selection, Instance, Pick Instance, Instance Index,
  **Rotation: NodeSocketRotation**, **Scale: NodeSocketVectorXYZ**), `GeometryNodeMeshToPoints`,
  `GeometryNodePointsToVertices`, `GeometryNodeSetPointRadius`, `GeometryNodeMeshGrid`, `GeometryNodeMeshCircle`,
  `GeometryNodeMeshIcoSphere`, `GeometryNodeRealizeInstances`, `GeometryNodeSetMaterial`,
  `GeometryNodeStoreNamedAttribute`, `GeometryNodeDistributePointsOnFaces`, `GeometryNodeMergeByDistance`,
  `GeometryNodeSampleNearest`, `GeometryNodePoints`. **Absent**: `GeometryNodeSetPointCloudType`,
  `GeometryNodeImportSPZ` (5.3).
- Attribute data types: FLOAT, INT, BOOLEAN, FLOAT_VECTOR, FLOAT_COLOR, **QUATERNION**, FLOAT4X4, STRING, INT8,
  INT16_2D, INT32_2D, FLOAT2, FLOAT4, BYTE_COLOR; Named Attribute supports all of them.
  `blender-522-probe.md` section 5.4: QUATERNION attributes are `(w, x, y, z)`; a FLOAT4 attribute read as
  QUATERNION works, a FLOAT_COLOR one does not.
- `Material.surface_render_method` in {`'DITHERED'`, `'BLENDED'`} (EEVEE Next); `blend_method` still exists but
  is deprecated. `bpy.data.pointclouds.new()` + `PointCloud.resize(n)` exist (native POINTCLOUD objects render
  in EEVEE/Cycles/Workbench - `blender-522-probe.md` section 4).

### 7.2 Blender add-ons that render 3DGS PLY [verified-src]

**3DGS Render by KIRI Engine** (`Kiri-Innovation/3dgs-render-blender-addon`, 1,284 stars, pushed 2026-11-11,
manifest `version = "5.1.0"`, `blender_version_min = "5.1.0"`, licence **GPL-2.0-or-later**; README: "Releasem
supporting blender 5.3 coming soon"; now community-maintained; Blender 5.2 compatibility contributed in PR #61).
- Import (`src/import_ply.py`): calls the built-in `bpy.ops.wm.ply_import(filepath=...)` (line 44), checks the
  required attributes `['f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1',
  'rot_2','rot_3']` (line 71; f_rest optional), builds `Col` and `KIRI_3DGS_Paint` FLOAT_COLOR POINT attributes =
  `(f_dc*SH_0 + 0.5, sigmoid(opacity))` per point (lines 107-175, a Python loop), then appends node groups from
  `assets/3DGS Render APPEND V5.blend`: `KIRI_3DGS_Render_GN`, `KIRI_3DGS_Sorter_GN`,
  `KIRI_3DGS_Adjust_Colour_And_Material` (lines 176-178); "Faces" import mode applies
  `KIRI_3DGS_Render_To_Faces_GN` (lines 98-102).
- Render mode: a real EWA splat rasteriser through Blender's `gpu` module (`assets/vert.glsl`, `frag.glsl`):
  SH up to degree 3 (constants `SH_C0 0.28209479177387814`, `SH_C1 0.4886025119029199`, ...), `computeCov2D`
  with the 3DGS `+0.3` low-pass on the 2D covariance diagonal, conic falloff `power = -0.5*(a x^2 + c y^2) - b x y`,
  `opacity = min(0.99, alpha * exp(power))`, `discard` below `0.00392`, depth-tested against Blender's depth
  texture; data in textures; sorting on the CPU (bundled wheels: scipy 1.17.1, open3d 0.19.0, plotly/dash/flask
  for its UI; all cp313).
- Takeaway: KIRI proves the "built-in PLY import + GN" path and accepts our SH0 files; GPL code - do not copy.

**ReshotAI gaussian-splatting-blender-addon** (594 stars, last push 2024-08-30, **no licence file = all rights
reserved**, README: "developed mostly as an experimentation, it is slow on large scenes, and not fully
accurate"): parses with plyfile, stores `opacity`, `scale`, `logscale`, `sh0..`, `quatxyz`, `quatw`,
`rot_euler` attributes; GN = Mesh to Points / `GeometryNodeMeshIcoSphere` (subdiv 1, radius 1) instanced with
`Scale = 2 * scale`, `Rotation = rot_euler`, Realize, Set Material; material = Principled BSDF with emission from
an SH evaluation + Gamma 2.2 and `Alpha = opacity * (normal . view)` falloff, `blend_method = "HASHED"`.
Do not copy; the idea is the same as below.

Others seen: `xy-gao/splatviz-blender` (MIT, 2024, CUDA/torch rasteriser), `xy-gao/DA3-blender` (no licence,
DA3 via torch), `PLAN8VR/blender-splat-exporter` (GPL-3.0, exports synthetic splats via splat-transform),
`mintdotgg/mint-blender-addon`, Verge3D 4.14 (commercial).

### 7.3 Native splats arrive in Blender 5.3, not in 5.2.2 [verified-src]

Blender 5.3 was released **2026-11-10** (developer.blender.org release notes). From "Blender 5.3: Rendering":
"Blender can now import them from PLY and SPZ files, store them in point clouds, process them with Geometry
Nodes, and render them with all render engines." Details:
- PointCloud data-block gets a **Type**: `Points` or `3D Gaussian Splats`; splat attributes: `scale` (Vector),
  `rotation` (Quaternion), `radiance:base` (4D: DC radiance followed by opacity), `radiance:sh_{index}`
  (Vector; order `<L=1 M=-1>, <L=1 M=0>, <L=1 M=1>, <L=2 M=-2> ...`).
- Import PLY (auto-detects 3DGS; "typical convention ... Z as the Forward axis and -Y as the Up axis") and
  SPZ ("all current versions ... (up to and including 4)", converts to Blender's axes); glTF Gaussian splats
  (Pipeline & I/O, commit d73e2817bb); USD `UsdVolParticleField3DGaussianSplat` (cfd6ba27e0). **No export.**
- GN: new Set Point Cloud Type node, new Import SPZ node, Import PLY outputs a point cloud for splat files
  (socket renamed `Geometry`).
- Rendering: Workbench, EEVEE and Cycles; default emissive shader; "rudimentary" relighting by swapping in a
  Diffuse BSDF. Limitations: performance "not ideal", assumes splats trained in sRGB while Cycles/EEVEE blend in
  linear, Apply Transform does not yet handle scale/rotation/SH.

Consequence: our SH0 OpenCV-frame PLY and SPZ files will open natively once the main computer moves to 5.3;
for the user's 5.2.2 the extension must import + render (7.4). Mixxer targets Blender 5.2
(`src/mixxer/__init__.py` `bl_info "blender": (5, 2, 0)`).

### 7.4 Recommended 5.2.2 splat preview (tested; code in section 10.2)

1. `bpy.ops.wm.ply_import(filepath, forward_axis='Z', up_axis='NEGATIVE_Y', import_attributes=True)`.
2. GN modifier: `Mesh Grid` 2x2 (Size 2x2, 2x2 vertices, spans [-1,1], local normal +Z) with its `UV Map`
   stored as FLOAT2 CORNER attribute `splat_uv` -> `Instance on Points` on the imported vertices with
   `Rotation = QuaternionToRotation(W=rot_0, X=rot_1, Y=rot_2, Z=rot_3)` and `Scale = 3 * exp(scale_i)`
   (quad half-size = 3 sigma) -> store `splat_rgb = 0.5 + C0 * f_dc` and `splat_alpha = sigmoid(opacity)` on the
   INSTANCE domain -> `Realize Instances` -> `Set Material`.
3. Material: `p = 2*splat_uv - 1`, `alpha = clamp(splat_alpha * exp(-4.5 * |p|^2))`, Emission(color =
   Gamma(splat_rgb, 2.2)) mixed with Transparent BSDF by alpha; `surface_render_method = 'DITHERED'`; view
   transform `Standard` reproduces the photo.
4. Better EEVEE quality per second: `blender-522-probe.md` section 5.6 - **Sort Elements back-to-front by
   distance to the camera + Realize + `BLENDED`** (1 sample matched 128 dithered samples, 15x faster). Cycles:
   raise `scene.cycles.transparent_max_bounces` (default 8) to 64+.
5. Measured: 362,600 splats -> GN eval 0.13 s, EEVEE 16 samples at 350x259 in 0.73 s on the M4 Pro.

For "point cloud" output in Blender use a native POINTCLOUD (`pointclouds.new`, `resize`, `position`, `radius`,
colour attribute) - 1 M points render in EEVEE in 0.27 s (`blender-522-probe.md` section 5.8).

---------------------------------------------------------------------------------------------------------

## 8. Pipeline integration (Chimera -> generator -> Chimera3D -> Mixxer/Blender)

### 8.1 Mixxer only takes meshes with faces [verified-src, and verified by `mixxer-ingest.md`]

`refs/Mixxer/src/mixxer/yours.py`:
- `MODEL_EXTS = ('.obj', '.fbx', '.glb', '.gltf', '.stl', '.ply', '.usd', '.usda', '.usdc', '.usdz', '.abc')`
  (line 16); `COLOUR_ATTR = 'mx_model_col'` (line 20).
- `_import` (lines 182-203) uses each importer with **default options** (`wm.ply_import(filepath=path)`,
  `import_scene.gltf(filepath=path)`, `wm.obj_import`, ...).
- `load_model` (lines 206-258): keeps only meshes with polygons (`if len(me.polygons):`, line 226) and raises
  `ValueError('No surfaces in %s' ...)` when there are none (lines 234-235). **A vertex-only PLY, a 3DGS PLY or a
  glTF POINTS file is refused.**
- `corner_colours` (lines 132-178): the active colour attribute (CORNER or POINT), else the material's image at
  the UVs, else Base Color.
- Point Cloud Scan GN (`src/mixxer/viz/groups_v36.py` lines 1120-1235): `Points` default 50,000 (`Dot Size`
  0.0034); distributes N points on the faces with density `N / sum(face area)` (lines 1206-1211); fits the largest
  bbox side to 0.42 m x Scale (lines 1212-1218); colour from named attributes `Col`, `Color`, `mx_model_col`
  (last found wins, lines 1221-1224).

So for Mixxer ship the **depth mesh** (grid triangles over kept pixels, vertex colours from the photo), as a
**Draco GLB** (smallest; `mixxer-ingest.md` section 6.1 gives the full Mixxer-ready profile) or a binary PLY in
Blender frame. Note the Point Cloud Scan samples by surface area, so far-away background (large triangles)
gets most dots: trim far depth (P90-P95) or down-weight the backdrop for "scan" looks.

### 8.2 Chimera Head (plugin) contract for the generator step [verified-src]

`refs/chimera/app/plugins.go` lines 1-20 and 62-106 (`PluginManifest`); template `refs/chimera/heads/TEMPLATE/
plugin.json`:
- A folder with `plugin.json` + entry script. Fields: `chimera_plugin: 1`, `id` (`^[a-z0-9][a-z0-9-]{1,47}$`),
  `name`, `version`, `summary`, `when_to_use`, `when_not_to_use`, `tags`, `task_kinds`, `accepts` (MIME, e.g.
  `image/png`, `image/jpeg`, `image/webp`), `optional_input`, `produces` (MIME: `model/gltf-binary`, `model/ply`
  (Chimera maps `.ply` to `model/ply`), ...), `entry`, `interpreter` (`python3` default), `network` (`""` = none),
  `gpu`, `env`, `timeout_s`, `options` (JSON schema), `lend`.
- Run: stdin = one JSON object (`{"image": {...}, "options": {...}}`), `argv[1]` = output folder (also
  `CHIMERA_OUT`), stdout = `{"ok": true, "summary": "...", "files": [{"path": "a.glb"}]}` or `{"ok": false,
  "error": "...", "retryable": true}`, stderr = progress lines `{"event": "progress", "fraction": 0.4,
  "message": "..."}`, exit 0/1/2/3 (3 = not installed here), and `--probe` prints `{"have": true, "caps": [...],
  "missing": [...], "sandbox": {"read": [...]}}`.
- Sandbox: **no network**, home hidden except declared reads, writes only to the output folder, the plugin
  cache (`CHIMERA_CACHE` = `<dataDir>/plugin-cache/<id>`, line 538) and temp. Env also gives `CHIMERA_BLENDER`
  (path of Blender, line 476 - use it for the Draco GLB export) and `CHIMERA_STEP`.
- Limits (lines 50-52): **32 MB per returned file**, 64 MB per step, 48 MB step input. A 362k-splat SH0 PLY is
  24.7 MB; cap splats (~250k) or return SPZ + GLB.
- Models must be installed beforehand (no network in runs): keep them on the SSD and declare the folder in
  `--probe` `sandbox.read`, or place them in `CHIMERA_CACHE` (local disk - small enough at 27-105 MB, but the
  user wants big files on the SSD).

### 8.3 What to produce per job (recommendation)

| Product | File(s) | Size for 518x392 input | Consumer |
|---|---|---|---|
| Depth mesh | `name.glb` (Draco, COLOR_0, glTF frame) + optional `name_mesh.ply` (Blender frame) | ~0.1-1 MB GLB [estimate] | Mixxer ("Your Object"), Blender, Chimera web GLB viewer |
| Splats | `name.spz` (v3 gzip, RUB) + `name_splat.ply` (SH0, OpenCV) when < 32 MB | ~1-2 MB SPZ, ~14 MB PLY | Chimera3D viewer, Blender ext (5.2) / native (5.3), SuperSplat, Spark |
| Points | `name_points.ply` (xyz float + rgb uchar, Blender frame) | ~3 MB | Blender native POINTCLOUD, Chimera3D |
| Sidecar | `name.json`: model, input size, fov_x/fov_y, K, near/far or DA3/MoGe scale, frame per file, counts, sha256s | <2 KB | everything |

"Ship whatever is smallest": GLB+Draco for meshes, SPZ for splats; fall back to PLY when the receiver can't
read the small format.

### 8.4 Interface for small local LLM agents (suggestion)

One command, few knobs, safe defaults: `make3d image=<path> kind=splat|points|mesh|all quality=fast|default|best
depth_strength=<ratio, default 8> max_splats=<default 250000> sky=drop|backdrop out=<dir>`; `quality` maps to
model + input size (fast = DA2-S int8 at long side 518; default = DA3-S fp32 at 504; best = MoGe-2-S fp32 at
2,500 tokens). Print one JSON line with output paths, counts, sizes and the camera.

---------------------------------------------------------------------------------------------------------

## 9. Python packages and wheels (PyPI JSON API, 2026-12-06) [verified-src]

| Package | Latest | Python | Wheels (size) | Notes |
|---|---|---|---|---|
| onnxruntime | 1.32.0 (2026-11-13), MIT | >=3.11 | cp311-cp314: `macosx_14_0_arm64` 22.51-22.52 MB; `manylinux_2_28_x86_64` 27.77-27.78 MB; `manylinux_2_28_aarch64` 23.20 MB; `win_amd64` 16.70 MB (cp314 17.12); `win_arm64` 16.03 MB; free-threaded cp313t/cp314t on Linux | **CoreML EP inside the macOS wheel** (verified); **no macOS x86_64** wheel; deps `flatbuffers`, `numpy>=1.21.6`, `packaging`, `protobuf>=4.25.8` |
| onnxruntime-directml | 1.24.4 (2026-03-17) | >=3.11 | `win_amd64` 25.11 MB (cp311-314) | replaces `onnxruntime` on Windows GPUs |
| onnxruntime-gpu | 1.32.0 | >=3.11 | `manylinux_2_28_x86_64` 251.4 MB, `win_amd64` 157.8 MB | CUDA; too big to bundle |
| numpy | 2.5.5 (2026-11-15) | **>=3.12** | cp312-314 `macosx_14_0_arm64` 5.51 MB (`macosx_11_0_arm64` 10.75 MB), `manylinux_2_27/2_28_x86_64` 15.72 MB, `win_amd64` 12.58 MB | last release with cp311 wheels: **2.4.6**; Blender 5.2.2 bundles 2.3.4 |
| pillow | 13.0.0 (2026-10-16), MIT-CMU | >=3.11 | cp311-314 `macosx_11_0_arm64` 4.85 MB, `manylinux_2_27/2_28_x86_64` 7.14 MB, `win_amd64` 7.28 MB | not bundled in Blender |
| fonttools | 4.69.1 (2026-11-25), MIT | >=3.11 | `macosx_*_universal2` 3.75 MB; manylinux x86_64 6.70-6.79 MB; aarch64 ~6.8 MB; `win_amd64` 1.86 MB (cp311) / 2.97 MB (cp312+); **pure `py3-none-any` 1.30 MB** | the pure wheel is enough (Cython parts are optional speed-ups) |
| mapbox_earcut | 2.1.0 (2026-09-08), ISC | >=3.9 | cp311-314 `macosx_11_0_arm64` 0.07 MB, `manylinux_2_27/2_28_x86_64` 0.08 MB, `manylinux_2_26/2_28_aarch64` 0.07 MB, `win_amd64` 0.28 MB, `win_arm64` 0.45 MB | source `skogler/mapbox_earcut_python` |
| protobuf | 7.36.2 | >=3.10 | abi3 (cp310+) `macosx_10_9_universal2` 0.46 MB, `manylinux2014_x86_64` 0.34 MB, `win_amd64` 0.46 MB; **`py3-none-any` 0.18 MB** | onnxruntime dep |
| flatbuffers | 25.12.19 | any | `py2.py3-none-any` 0.03 MB | onnxruntime dep |

Blender extension notes (Blender manual `advanced/extensions/python_wheels.rst`, bundled in
`refs/Mixxer/agent/mcp/server/blmcp/data/manual/`; full manifest schema in `blender-522-probe.md` section 2):
wheels go under `./wheels/`, listed in `blender_manifest.toml` `wheels = [...]` with forward slashes, must be
"bundled unmodified from Python's package index" and "include their dependencies"; download per platform with
`pip download <pkg> --dest ./wheels --only-binary=:all: --python-version=3.13 --platform=<tag>`; set
`platforms = ["macos-arm64", "windows-x64", "linux-x64"]` and build with `blender --command extension build
--split-platforms` (one zip per platform). For this extension: `onnxruntime-1.32.0-cp313-cp313-<plat>.whl` +
`protobuf-7.36.2-py3-none-any.whl` + `flatbuffers-25.12.19-py2.py3-none-any.whl` (numpy 2.3.4 and packaging 25.0
are bundled with Blender; onnxruntime only needs numpy>=1.21.6). Add Pillow only if image I/O is not done with
`bpy.data.images`/OpenImageIO. Do not ship model weights in the zip; download them on explicit user action
when `bpy.app.online_access` is True (declare `[permissions] network = "..."`) or point to an existing folder.
KIRI's manifest is a working example of per-platform cp313 wheels.

---------------------------------------------------------------------------------------------------------

## 10. Reference code (tested)

### 10.1 Core module: pre/post-processing, splats, writers, drivers (numpy + Pillow + onnxruntime)

Tested on this Mac with: synthetic geometry (plane + sphere: normals mean error 0.0018 deg, quaternion z-axis ==
normal to 1.8e-7, det(R) = 1, all mesh triangles facing the camera), MoGe focal/shift recovery (exact on 3
synthetic cases incl. shift 3.0; full `moge_postprocess` recovers fx 332.856 = truth, depth error 1e-6), SPZ
round trip, Blender 5.2.2 import of every writer's output, ORT sessions with hand-built stand-in models that
mimic the DA2/DA3/MoGe I/O names and ranks (plumbing only - **not yet run with the real weights**, which were not
downloaded). The one guess left for real outputs: MoGe normal orientation (handled by flipping toward the camera).

```python
"""Reference pre/post-processing for single image -> depth -> point cloud / 3DGS splats / depth mesh.
numpy + Pillow + onnxruntime only. Coordinates: OpenCV camera frame (x right, y down, z forward) unless noted.
"""
import math
import struct

import numpy as np

SH_C0 = 0.28209479177387814
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


# ----------------------------------------------------------------------------------------------- preprocessing
def _mult14(x, min_val=0):
    """DA2 util/transform.py Resize.constrain_to_multiple_of: round to a multiple of 14, ceil if below min_val."""
    y = int(round(x / 14.0)) * 14
    if y < min_val:
        y = int(math.ceil(x / 14.0)) * 14
    return max(14, y)


def net_size(w, h, target=518, bound='lower'):
    """Network input size (W, H), both multiples of 14.
    bound='lower': shorter side >= target (official DA2 Resize(..., resize_method='lower_bound', ensure_multiple_of=14)).
    bound='upper': longer side ~= target (DA3 InputProcessor 'upper_bound_resize', process_res=504)."""
    if bound == 'lower':
        s = target / min(w, h)
        return _mult14(w * s, target), _mult14(h * s, target)
    s = target / max(w, h)
    return _mult14(round(w * s)), _mult14(round(h * s))


def preprocess(img_rgb_u8, size_wh, normalize=True):
    """PIL-free core: HxWx3 uint8 -> 1x3xHxW float32 (ImageNet-normalized). Resize must be done by caller (PIL BICUBIC)."""
    x = img_rgb_u8.astype(np.float32) / 255.0
    if normalize:
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def load_and_resize(path, size_wh):
    from PIL import Image
    im = Image.open(path).convert('RGB')
    orig = np.asarray(im)
    net = np.asarray(im.resize(size_wh, Image.Resampling.BICUBIC))
    return orig, net


# ----------------------------------------------------------------------------------------------- onnxruntime
def make_session(model_path, fixed_dims=None, prefer_coreml=True, cache_dir=None, threads=0):
    """fixed_dims e.g. {'batch_size': 1, 'height': 392, 'width': 518} (DA2) or + {'num_images': 1} (DA3).
    Fixing symbolic dims avoids CoreML's 'unbounded dimension' fallback and lets ORT constant-fold shape ops."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        so.intra_op_num_threads = threads
    for k, v in (fixed_dims or {}).items():
        so.add_free_dimension_override_by_name(k, int(v))
    providers = []
    avail = ort.get_available_providers()
    if prefer_coreml and 'CoreMLExecutionProvider' in avail:
        opts = {'ModelFormat': 'MLProgram', 'MLComputeUnits': 'ALL',
                'RequireStaticInputShapes': '1' if fixed_dims else '0'}
        if cache_dir:
            opts['ModelCacheDirectory'] = cache_dir
        providers.append(('CoreMLExecutionProvider', opts))
    elif 'DmlExecutionProvider' in avail:          # onnxruntime-directml on Windows
        providers.append('DmlExecutionProvider')
    elif 'CUDAExecutionProvider' in avail:         # onnxruntime-gpu
        providers.append('CUDAExecutionProvider')
    providers.append('CPUExecutionProvider')
    return ort.InferenceSession(model_path, so, providers=providers)


# ----------------------------------------------------------------------------------------------- depth handling
def resize_map(m, w, h):
    """Bilinear resize of a float map with Pillow (mode 'F')."""
    from PIL import Image
    return np.asarray(Image.fromarray(m.astype(np.float32), mode='F').resize((w, h), Image.Resampling.BILINEAR))


def disparity_to_depth(disp, near=1.0, far=10.0, p_lo=1.0, p_hi=99.0, valid=None):
    """Affine-invariant disparity (DA2 / Distill-Any-Depth / MiDaS: larger = nearer) -> plausible depth.
    Normalise robustly to [0,1], then interpolate linearly in inverse depth between 1/far and 1/near:
        z = 1 / (dn * (1/near - 1/far) + 1/far)   (dn=1 -> near, dn=0 -> far; finite everywhere)."""
    sel = disp[valid] if valid is not None else disp.ravel()
    lo, hi = np.percentile(sel, [p_lo, p_hi])
    dn = np.clip((disp - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return 1.0 / (dn * (1.0 / near - 1.0 / far) + 1.0 / far), dn


def intrinsics_from_fov(w, h, fov_x_deg=55.0):
    fx = 0.5 * w / math.tan(math.radians(fov_x_deg) / 2)
    return np.array([[fx, 0, w / 2.0], [0, fx, h / 2.0], [0, 0, 1]], np.float64)


def scale_intrinsics(K, sx, sy):
    K = K.copy()
    K[0] *= sx
    K[1] *= sy
    return K


def unproject(depth, K):
    """depth HxW (z, OpenCV) -> points HxWx3; pixel centres at (u+0.5, v+0.5)."""
    h, w = depth.shape
    u = np.arange(w, dtype=np.float32) + 0.5
    v = np.arange(h, dtype=np.float32) + 0.5
    uu, vv = np.meshgrid(u, v)
    x = (uu - K[0, 2]) / K[0, 0] * depth
    y = (vv - K[1, 2]) / K[1, 1] * depth
    return np.stack([x, y, depth], -1).astype(np.float32)


def _pool(a, k, fn, fill):
    p = k // 2
    ap = np.pad(a, p, mode='constant', constant_values=fill)
    win = np.lib.stride_tricks.sliding_window_view(ap, (k, k))
    return fn(win, axis=(-2, -1))


def depth_edge_mask(depth, rtol=0.04, k=3, valid=None):
    """utils3d.numpy.depth_map_edge: (max - min over kxk) / depth > rtol (MoGe infer.py default rtol 0.04)."""
    d = np.where(valid, depth, np.nan) if valid is not None else depth
    mx = _pool(np.nan_to_num(d, nan=-np.inf), k, np.max, -np.inf)
    mn = _pool(np.nan_to_num(d, nan=np.inf), k, np.min, np.inf)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (mx - mn) / depth > rtol


def normals_from_points(P, valid=None):
    """Average of the 4 neighbour cross products (utils3d point_map_to_normal_map), OpenCV frame.
    Returns unit normals pointing toward the camera (n.z < 0)."""
    h, w, _ = P.shape
    pad = np.zeros((h + 2, w + 2, 3), np.float32)
    pad[1:-1, 1:-1] = P
    m = np.zeros((h + 2, w + 2), bool)
    m[1:-1, 1:-1] = True if valid is None else valid
    c = pad[1:-1, 1:-1]
    up, left = pad[:-2, 1:-1] - c, pad[1:-1, :-2] - c
    down, right = pad[2:, 1:-1] - c, pad[1:-1, 2:] - c
    ns = np.stack([np.cross(up, left), np.cross(left, down), np.cross(down, right), np.cross(right, up)])
    ns /= np.linalg.norm(ns, axis=-1, keepdims=True) + 1e-12
    ok = np.stack([m[:-2, 1:-1] & m[1:-1, :-2], m[1:-1, :-2] & m[2:, 1:-1],
                   m[2:, 1:-1] & m[1:-1, 2:], m[1:-1, 2:] & m[:-2, 1:-1]]) & m[None, 1:-1, 1:-1]
    n = (ns * ok[..., None]).sum(0)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    flip = (n * P).sum(-1) > 0                     # make n face the camera (opposite to the view ray)
    n[flip] *= -1
    return n.astype(np.float32)


# ----------------------------------------------------------------------------------------------- splat parameters
def rotmat_to_quat_wxyz(R):
    """R: (N,3,3) proper rotations (columns = local axes) -> (N,4) unit quaternions (w,x,y,z), w >= 0."""
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    q = np.empty((R.shape[0], 4), np.float64)
    tr = m00 + m11 + m22
    c0 = tr > 0
    c1 = (~c0) & (m00 >= m11) & (m00 >= m22)
    c2 = (~c0) & (~c1) & (m11 >= m22)
    c3 = ~(c0 | c1 | c2)
    s = np.sqrt(np.maximum(tr[c0] + 1.0, 1e-12)) * 2
    q[c0] = np.stack([0.25 * s, (m21 - m12)[c0] / s, (m02 - m20)[c0] / s, (m10 - m01)[c0] / s], -1)
    s = np.sqrt(np.maximum(1.0 + m00[c1] - m11[c1] - m22[c1], 1e-12)) * 2
    q[c1] = np.stack([(m21 - m12)[c1] / s, 0.25 * s, (m01 + m10)[c1] / s, (m02 + m20)[c1] / s], -1)
    s = np.sqrt(np.maximum(1.0 + m11[c2] - m00[c2] - m22[c2], 1e-12)) * 2
    q[c2] = np.stack([(m02 - m20)[c2] / s, (m01 + m10)[c2] / s, 0.25 * s, (m12 + m21)[c2] / s], -1)
    s = np.sqrt(np.maximum(1.0 + m22[c3] - m00[c3] - m11[c3], 1e-12)) * 2
    q[c3] = np.stack([(m10 - m01)[c3] / s, (m02 + m20)[c3] / s, (m12 + m21)[c3] / s, 0.25 * s], -1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 0] < 0] *= -1
    return q.astype(np.float32)


def quat_wxyz_to_rotmat(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def splat_params(P, n, rgb01, keep, K, k=0.7071, thickness=0.1, opacity=0.95, max_aniso=4.0, stride=1):
    """Per-pixel surfel Gaussians (WonderWorld FLAGS-style init, no optimisation).
    P: HxWx3 points, n: HxWx3 normals, rgb01: HxWx3 sRGB in [0,1], keep: HxW bool.
    Tangent footprint of one pixel step = central difference of P; sigma = k * |footprint| * stride
    (k = 1/sqrt(2), WonderWorld Eq.8); normal-axis sigma = thickness * min(tangent sigmas)."""
    h, w, _ = P.shape
    tu = np.zeros_like(P)
    tv = np.zeros_like(P)
    tu[:, 1:-1] = (P[:, 2:] - P[:, :-2]) * 0.5
    tu[:, 0], tu[:, -1] = P[:, 1] - P[:, 0], P[:, -1] - P[:, -2]
    tv[1:-1] = (P[2:] - P[:-2]) * 0.5
    tv[0], tv[-1] = P[1] - P[0], P[-1] - P[-2]
    idx = np.nonzero(keep.ravel())[0]
    Pk, nk = P.reshape(-1, 3)[idx], n.reshape(-1, 3)[idx]
    tuk, tvk = tu.reshape(-1, 3)[idx], tv.reshape(-1, 3)[idx]
    e1 = tuk - (tuk * nk).sum(1, keepdims=True) * nk          # tangent along image x, on the surface plane
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-12
    e2 = np.cross(nk, e1)                                      # right-handed frame [e1, e2, n]
    frontal = Pk[:, 2] / K[0, 0]                               # world size of one pixel facing the camera
    s1 = k * stride * np.minimum(np.abs((tuk * e1).sum(1)), max_aniso * frontal)
    s2 = k * stride * np.minimum(np.abs((tvk * e2).sum(1)), max_aniso * frontal)
    s1 = np.maximum(s1, 0.25 * k * stride * frontal)
    s2 = np.maximum(s2, 0.25 * k * stride * frontal)
    s3 = thickness * np.minimum(s1, s2)
    R = np.stack([e1, e2, nk], axis=2)                         # columns = local axes
    quat = rotmat_to_quat_wxyz(R.astype(np.float64))
    col = rgb01.reshape(-1, 3)[idx]
    f_dc = (col - 0.5) / SH_C0
    op = np.full(len(idx), math.log(opacity / (1 - opacity)), np.float32)
    log_s = np.log(np.stack([s1, s2, s3], 1).astype(np.float32))
    return dict(xyz=Pk.astype(np.float32), normal=nk.astype(np.float32), f_dc=f_dc.astype(np.float32),
                opacity=op, log_scale=log_s, rot=quat, index=idx)


# ----------------------------------------------------------------------------------------------- writers
def write_3dgs_ply(path, s, with_normals=True, comment='Chimera3D depth splat; frame=OpenCV (x right, y down, z fwd)'):
    """Standard 3DGS PLY, SH degree 0 (no f_rest_*), binary little endian, single 'vertex' element."""
    names = ['x', 'y', 'z'] + (['nx', 'ny', 'nz'] if with_normals else []) + \
        ['f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    cols = [s['xyz']] + ([s['normal']] if with_normals else []) + \
        [s['f_dc'], s['opacity'][:, None], s['log_scale'], s['rot']]
    data = np.ascontiguousarray(np.concatenate(cols, 1).astype('<f4'))
    hdr = 'ply\nformat binary_little_endian 1.0\n' + (f'comment {comment}\n' if comment else '') + \
        f'element vertex {data.shape[0]}\n' + ''.join(f'property float {nm}\n' for nm in names) + 'end_header\n'
    with open(path, 'wb') as f:
        f.write(hdr.encode('ascii'))
        f.write(data.tobytes())


def write_splat(path, s):
    """antimatter15 .splat: 32 B/splat = pos 3xf32, scale 3xf32 (linear), RGBA u8, quat u8 (w,x,y,z)*128+128.
    Sorted by -(exp(sum log scale) * sigmoid(opacity)) like convert.py."""
    sc = np.exp(s['log_scale'])
    a = 1 / (1 + np.exp(-s['opacity']))
    order = np.argsort(-(sc.prod(1) * a))
    rgba = np.concatenate([0.5 + SH_C0 * s['f_dc'], a[:, None]], 1)
    rec = np.zeros(len(order), dtype=[('p', '<f4', 3), ('s', '<f4', 3), ('c', 'u1', 4), ('r', 'u1', 4)])
    rec['p'] = s['xyz'][order]
    rec['s'] = sc[order]
    rec['c'] = np.clip(rgba[order] * 255, 0, 255).astype(np.uint8)
    q = s['rot'][order] / np.linalg.norm(s['rot'][order], axis=1, keepdims=True)
    rec['r'] = np.clip(q * 128 + 128, 0, 255).astype(np.uint8)
    rec.tofile(path)


def write_points_ply(path, xyz, rgb_u8):
    """Plain coloured point cloud (x y z red green blue) - read by Blender, MeshLab, Spark ('plain x/y/z/r/g/b')."""
    rec = np.zeros(len(xyz), dtype=[('p', '<f4', 3), ('c', 'u1', 3)])
    rec['p'], rec['c'] = xyz, rgb_u8
    hdr = ('ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\n'
           'property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n' % len(xyz))
    with open(path, 'wb') as f:
        f.write(hdr.encode('ascii'))
        f.write(rec.tobytes())


def grid_faces(keep):
    """Triangles over the pixel grid where all 4 quad corners are kept (utils3d build_mesh_from_map, tri=True).
    Returns (faces Mx3 int32 into compacted vertices, vertex_index_into_HW)."""
    h, w = keep.shape
    ids = np.arange(h * w).reshape(h, w)
    q = keep[:-1, :-1] & keep[1:, :-1] & keep[1:, 1:] & keep[:-1, 1:]
    a, b = ids[:-1, :-1][q], ids[1:, :-1][q]
    c, d = ids[1:, 1:][q], ids[:-1, 1:][q]
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])   # front face (CCW) faces the camera
    used = np.unique(faces)
    remap = np.full(h * w, -1, np.int64)
    remap[used] = np.arange(len(used))
    return remap[faces].astype(np.int32), used


def write_mesh_ply(path, verts, faces, rgb_u8):
    v = np.zeros(len(verts), dtype=[('p', '<f4', 3), ('c', 'u1', 3)])
    v['p'], v['c'] = verts, rgb_u8
    fc = np.zeros(len(faces), dtype=[('n', 'u1'), ('i', '<i4', 3)])
    fc['n'], fc['i'] = 3, faces
    hdr = ('ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\n'
           'property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n'
           'element face %d\nproperty list uchar int vertex_indices\nend_header\n' % (len(verts), len(faces)))
    with open(path, 'wb') as f:
        f.write(hdr.encode('ascii'))
        f.write(v.tobytes())
        f.write(fc.tobytes())


# ----------------------------------------------------------------------------------------------- frames
def cv_to_blender(p):
    """OpenCV camera frame -> Blender Z-up frame with the camera at origin looking +Y: (x, z, -y)."""
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


def cv_to_gltf(p):
    """OpenCV -> glTF/OpenGL (x right, y up, z toward viewer): (x, -y, -z) (MoGe infer.py: vertices * [1, -1, -1])."""
    return p * np.array([1, -1, -1], p.dtype)


# ----------------------------------------------------------------------------------------------- MoGe-2 post-processing
def normalized_view_plane_uv(w, h):
    """MoGe utils: uv spanning +-(w/diag, h/diag) at pixel centres."""
    a = w / h
    sx, sy = a / math.sqrt(1 + a * a), 1 / math.sqrt(1 + a * a)
    u = np.linspace(-sx * (w - 1) / w, sx * (w - 1) / w, w, dtype=np.float64)
    v = np.linspace(-sy * (h - 1) / h, sy * (h - 1) / h, h, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)
    return np.stack([uu, vv], -1)


def recover_focal_shift(points, mask=None, focal=None, lr_size=64, iters=30):
    """numpy port (no scipy) of MoGe recover_focal_shift: min_shift || focal * xy/(z+shift) - uv ||^2,
    focal solved in closed form per shift. Returns (focal relative to half-diagonal, shift)."""
    h, w, _ = points.shape
    uv = normalized_view_plane_uv(w, h)
    ys = (np.arange(lr_size) * h / lr_size).astype(int)
    xs = (np.arange(lr_size) * w / lr_size).astype(int)
    p = points[ys][:, xs].reshape(-1, 3).astype(np.float64)
    q = uv[ys][:, xs].reshape(-1, 2)
    if mask is not None:
        m = mask[ys][:, xs].reshape(-1)
        p, q = p[m], q[m]
    if len(p) < 2:
        return 1.0, 0.0
    xy, z = p[:, :2], p[:, 2]

    def resid(s):
        proj = xy / (z + s)[:, None]
        f = focal if focal is not None else (proj * q).sum() / max((proj * proj).sum(), 1e-12)
        return (f * proj - q).ravel(), f

    zmin, zrng = z.min(), max(z.max() - z.min(), 1e-6)
    s_feas = -zmin + 1e-3 * zrng                       # smallest shift keeping every depth positive
    cands = [s_feas + zrng * t for t in (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)]
    if zmin > 0:
        cands.append(0.0)                              # MoGe starts its LM solve at shift 0
    s = min(cands, key=lambda c: float((resid(c)[0] ** 2).sum()))
    lam = 1e-3
    r, f = resid(s)
    cost = (r * r).sum()
    for _ in range(iters):
        eps = 1e-4 * max(1.0, abs(s))
        J = (resid(s + eps)[0] - resid(s - eps)[0]) / (2 * eps)
        g, Hs = (J * r).sum(), (J * J).sum()
        step = -g / (Hs * (1 + lam) + 1e-12)
        s_new = s + step
        if zmin + s_new <= 1e-6:                      # keep all depths positive
            s_new = s + 0.5 * (1e-6 - zmin - s)
        r_new, f_new = resid(s_new)
        c_new = (r_new * r_new).sum()
        if c_new < cost:
            s, r, f, cost, lam = s_new, r_new, f_new, c_new, lam * 0.3
            if abs(step) < 1e-7 * max(1.0, abs(s)):
                break
        else:
            lam *= 10
    return float(f), float(s)


def moge_postprocess(points, mask_prob, metric_scale, fov_x_deg=None):
    """MoGe-2 ONNX outputs (points HxWx3 affine, mask HxW sigmoid, scale scalar) -> depth, K (pixels), points, mask."""
    h, w, _ = points.shape
    a = w / h
    mask = mask_prob > 0.5
    if fov_x_deg is None:
        focal, shift = recover_focal_shift(points, mask)
    else:
        focal = a / math.sqrt(1 + a * a) / math.tan(math.radians(fov_x_deg) / 2)
        _, shift = recover_focal_shift(points, mask, focal=focal)
    fx = focal / 2 * math.sqrt(1 + a * a) / a          # normalised by width
    fy = focal / 2 * math.sqrt(1 + a * a)              # normalised by height
    K = np.array([[fx * w, 0, 0.5 * w], [0, fy * h, 0.5 * h], [0, 0, 1]], np.float64)
    depth = points[..., 2] + shift
    mask &= depth > 0
    depth = depth * float(metric_scale)
    P = unproject(depth.astype(np.float32), K)          # force_projection=True
    return depth.astype(np.float32), K, P, mask


# ----------------------------------------------------------------------------------------------- SPZ (Niantic) v3 writer
def write_spz_v3(path, s, from_opencv=True):
    """Legacy gzip SPZ v3 (readable by spz>=v3 readers incl. Blender 5.3 native import, Spark, SuperSplat).
    Layout (load-spz.cc serializePackedGaussians): 16-byte header <IIIBBBB> then positions(9B/pt, int24 x,y,z,
    fractionalBits=12), alphas(1B), colors(3B), scales(3B), rotations(4B smallest-three), sh(0B for degree 0),
    the whole stream gzip-compressed. SPZ's canonical frame is RUB, so OpenCV (RDF) data is flipped (x,-y,-z)."""
    import gzip
    xyz = s['xyz'].astype(np.float64).copy()
    q = s['rot'].astype(np.float64)                          # (w,x,y,z)
    qx = np.stack([q[:, 1], q[:, 2], q[:, 3], q[:, 0]], 1)   # SPZ order (x,y,z,w)
    if from_opencv:
        xyz[:, 1:] *= -1
        qx[:, 1:3] *= -1                                     # conjugation by 180deg about X: (x,-y,-z,w)
    n = len(xyz)
    fixed = np.round(xyz * 4096.0).astype(np.int64)          # fractionalBits = 12
    if np.abs(fixed).max(initial=0) >= (1 << 23):
        raise ValueError('positions exceed +-2048 units at 12 fractional bits; rescale the scene')
    pos = np.empty((n, 3, 3), np.uint8)
    for b in range(3):
        pos[:, :, b] = (fixed >> (8 * b)) & 0xFF
    alpha = np.clip(np.round(255.0 / (1 + np.exp(-s['opacity'].astype(np.float64)))), 0, 255).astype(np.uint8)
    color = np.clip(np.round(s['f_dc'] * (0.15 * 255.0) + 127.5), 0, 255).astype(np.uint8)
    scale = np.clip(np.round((s['log_scale'].astype(np.float64) + 10.0) * 16.0), 0, 255).astype(np.uint8)
    qx /= np.linalg.norm(qx, axis=1, keepdims=True)
    il = np.argmax(np.abs(qx), axis=1)
    neg = qx[np.arange(n), il] < 0
    comp = il.astype(np.uint64)
    for i in range(4):
        sel = il != i
        negbit = ((qx[:, i] < 0) ^ neg).astype(np.uint64)
        mag = (511.0 * np.abs(qx[:, i]) / math.sqrt(0.5) + 0.5).astype(np.uint64)
        comp = np.where(sel, (comp << np.uint64(10)) | (negbit << np.uint64(9)) | mag, comp)
    rot = np.stack([(comp >> np.uint64(8 * b)) & np.uint64(0xFF) for b in range(4)], 1).astype(np.uint8)
    header = struct.pack('<IIIBBBB', 0x5053474E, 3, n, 0, 12, 0, 0)
    raw = header + pos.tobytes() + alpha.tobytes() + color.tobytes() + scale.tobytes() + rot.tobytes()
    with gzip.open(path, 'wb', compresslevel=9) as f:
        f.write(raw)


def read_spz_v3(path):
    """Minimal reader for the writer above (test helper). Returns xyz (RUB), alpha, f_dc, log_scale, quat (x,y,z,w)."""
    import gzip
    raw = gzip.open(path, 'rb').read()
    magic, ver, n, shd, fb, flags, _ = struct.unpack_from('<IIIBBBB', raw, 0)
    assert magic == 0x5053474E and ver in (2, 3) and shd == 0
    o = 16
    pos = np.frombuffer(raw, np.uint8, n * 9, o).reshape(n, 3, 3).astype(np.int64); o += n * 9
    v = pos[:, :, 0] | (pos[:, :, 1] << 8) | (pos[:, :, 2] << 16)
    v = np.where(v & 0x800000, v - (1 << 24), v)
    xyz = v / float(1 << fb)
    alpha = np.frombuffer(raw, np.uint8, n, o) / 255.0; o += n
    f_dc = (np.frombuffer(raw, np.uint8, n * 3, o).reshape(n, 3) / 255.0 - 0.5) / 0.15; o += n * 3
    log_s = np.frombuffer(raw, np.uint8, n * 3, o).reshape(n, 3) / 16.0 - 10.0; o += n * 3
    comp = np.frombuffer(raw, '<u4', n, o).astype(np.uint64)
    il = (comp >> np.uint64(30)).astype(int)
    q = np.zeros((n, 4))
    c = comp.copy()
    sq = np.zeros(n)
    for i in (3, 2, 1, 0):
        sel = il != i
        mag = (c & np.uint64(511)).astype(np.float64) / 511.0 * math.sqrt(0.5)
        negbit = ((c >> np.uint64(9)) & np.uint64(1)).astype(bool)
        val = np.where(negbit, -mag, mag)
        q[:, i] = np.where(sel, val, 0.0)
        sq += np.where(sel, val * val, 0.0)
        c = np.where(sel, c >> np.uint64(10), c)
    q[np.arange(n), il] = np.sqrt(np.maximum(1.0 - sq, 0.0))
    return xyz, alpha, f_dc, log_s, q


# ----------------------------------------------------------------------------------------------- model drivers
def run_da2(sess, net_u8):
    """DA2-Small / Distill-Any-Depth: returns disparity HxW at network size (larger = nearer)."""
    x = preprocess(net_u8, None)
    return sess.run(['predicted_depth'], {'pixel_values': x})[0][0]


def run_da3(sess, net_u8):
    """DA3-Small (onnx-community / en970): returns depth HxW, confidence HxW, K 3x3 (pixels of the net input)."""
    x = preprocess(net_u8, None)[None]                     # (1, 1, 3, H, W): batch, num_images, C, H, W
    depth, conf, _ext, K = sess.run(['predicted_depth', 'confidence', 'extrinsics', 'intrinsics'], {'pixel_values': x})
    return depth[0, 0], conf[0, 0], K[0, 0].astype(np.float64)


def run_moge(sess, img_u8, num_tokens=1800):
    """MoGe-2 ONNX: raw forward outputs at the input size (RGB 0..1, no normalisation)."""
    x = np.ascontiguousarray((img_u8.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
    pts, nrm, msk, scl = sess.run(['points', 'normal', 'mask', 'scale'],
                                  {'image': x, 'num_tokens': np.array(num_tokens, dtype=np.int64)})
    return pts[0], nrm[0], msk[0], float(np.asarray(scl).reshape(-1)[0])


def image_to_3d(photo, model, model_path, out_prefix, fov_x_deg=55.0, ratio=8.0, edge_rtol=0.04, sky_cut=0.02,
                conf_pct=20.0, far_pct=98.0, max_splats=250000, cache_dir=None, prefer_coreml=False):
    """photo -> dict of arrays + files: <prefix>_splat.ply, .spz, _points.ply, _mesh_blender.ply, .json."""
    import json
    import os
    from PIL import Image
    im = Image.open(photo).convert('RGB')
    W0, H0 = im.size
    if model == 'moge':
        s = math.sqrt(1800 * 14 * 14 / (W0 * H0))         # ~internal size for 1800 tokens
        w, h = max(14, int(W0 * min(s, 1.0))), max(14, int(H0 * min(s, 1.0)))
    elif model == 'da3':
        w, h = net_size(W0, H0, 504, 'upper')
    else:
        w, h = net_size(W0, H0, 518, 'upper')               # 'lower' for the official (slower) setting
    net = np.asarray(im.resize((w, h), Image.Resampling.BICUBIC))
    dims = {'batch_size': 1, 'height': h, 'width': w}
    if model == 'da3':
        dims['num_images'] = 1
    sess = make_session(model_path, fixed_dims=dims, prefer_coreml=prefer_coreml, cache_dir=cache_dir)
    normals = None
    if model == 'da3':
        depth, conf, K = run_da3(sess, net)
        valid = np.isfinite(depth) & (depth > 0)
        c_thr = min(max(1.05, np.percentile(conf[valid], conf_pct)), np.percentile(conf[valid], 90))
        valid &= (conf >= c_thr) & (depth <= np.percentile(depth[valid], far_pct))
    elif model == 'moge':
        pts, nrm, msk, scl = run_moge(sess, net)
        depth, K, P, valid = moge_postprocess(pts, msk, scl)
        normals = nrm.astype(np.float32)                  # OpenCV camera frame; orientation fixed below
    else:
        disp = run_da2(sess, net)
        depth, dn = disparity_to_depth(disp, near=1.0, far=ratio)
        valid = dn >= sky_cut
        K = intrinsics_from_fov(w, h, fov_x_deg)
    P = unproject(depth.astype(np.float32), K)
    keep = valid & ~depth_edge_mask(depth, edge_rtol, valid=valid)
    if normals is not None:                                # MoGe: predicted normals, made to face the camera
        n = normals / (np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-12)
        n[(n * P).sum(-1) > 0] *= -1
    else:
        n = normals_from_points(P, keep)
    if keep.sum() > max_splats:                            # uniform thinning on the pixel grid
        step = int(math.ceil(math.sqrt(keep.sum() / max_splats)))
        sub = np.zeros_like(keep)
        sub[::step, ::step] = True
        keep_s, stride = keep & sub, step
    else:
        keep_s, stride = keep, 1
    spl = splat_params(P, n, net / 255.0, keep_s, K, stride=stride)
    write_3dgs_ply(out_prefix + '_splat.ply', spl)
    write_spz_v3(out_prefix + '.spz', spl)
    rgb = net.reshape(-1, 3)
    write_points_ply(out_prefix + '_points.ply', cv_to_blender(spl['xyz']), rgb[spl['index']])
    faces, used = grid_faces(keep)
    write_mesh_ply(out_prefix + '_mesh_blender.ply', cv_to_blender(P.reshape(-1, 3)[used]), faces, rgb[used])
    meta = dict(model=model, net_size=[w, h], photo_size=[W0, H0], K=K.tolist(),
                fov_x_deg=math.degrees(2 * math.atan(w / 2 / K[0, 0])), fov_y_deg=math.degrees(2 * math.atan(h / 2 / K[1, 1])),
                splats=int(len(spl['xyz'])), mesh_faces=int(len(faces)),
                frames={'_splat.ply': 'opencv', '.spz': 'rub', '_points.ply': 'blender', '_mesh_blender.ply': 'blender'})
    with open(out_prefix + '.json', 'w') as f:
        json.dump(meta, f, indent=1)
    return meta
```

Usage sketch (CLI wrapper / Chimera Head `run.py` would call this):

```python
import depth_splat_core as C
meta = C.image_to_3d('photo.png', model='da3',
                     model_path='/Volumes/Extreme SSD/Chimera3D_SSD/models/da3-small/onnx/model.onnx',
                     out_prefix='/path/to/out/photo', max_splats=250000)
# -> photo_splat.ply (OpenCV), photo.spz (RUB), photo_points.ply + photo_mesh_blender.ply (Blender Z-up), photo.json
# Draco GLB for Mixxer: import photo_mesh_blender.ply in Blender ($CHIMERA_BLENDER -b --python ...) and
# bpy.ops.export_scene.gltf(filepath=..., export_format='GLB', export_vertex_color='ACTIVE',
#     export_draco_mesh_compression_enable=True, export_draco_mesh_compression_level=6)
```

### 10.2 Blender 5.2.2 splat import + preview (tested)

Run inside Blender: `obj = import_splat_ply(path); build_splat_preview(obj)`. Verified: imports the section-10.1
PLY (13 attributes), builds 1 quad per splat (362,600 splats: GN eval 0.13 s), EEVEE render reproduces the photo
from the source camera (camera at origin, `rotation_euler = (90 deg, 0, 0)`, horizontal sensor fit,
`angle = fov_x`).

```python
"""Blender 5.2 (no native splats): import a SH0 3DGS PLY and preview it as Gaussian surfels.
Usage inside Blender:  obj = import_splat_ply(path); build_splat_preview(obj)"""
import bpy

C0 = 0.28209479177387814


def import_splat_ply(path, opencv_frame=True):
    """Built-in C++ importer keeps every vertex property as a POINT float attribute (f_dc_0.., opacity, scale_*, rot_*).
    OpenCV-frame files (x right, y down, z forward) get the axis change as object rotation (-90 deg about X)."""
    before = set(bpy.data.objects)
    kw = dict(forward_axis='Z', up_axis='NEGATIVE_Y') if opencv_frame else {}
    bpy.ops.wm.ply_import(filepath=path, import_attributes=True, **kw)
    obj = next(o for o in bpy.data.objects if o not in before)
    need = ['f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    missing = [a for a in need if a not in obj.data.attributes]
    if missing:
        raise ValueError('not a 3DGS PLY, missing: ' + ', '.join(missing))
    return obj


def _splat_node_group(name='C3D_SplatSurfels', sigma_extent=3.0):
    ng = bpy.data.node_groups.get(name)
    if ng:
        return ng
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N, L = ng.nodes, ng.links
    gi, go = N.new('NodeGroupInput'), N.new('NodeGroupOutput')

    def named(nm, dtype='FLOAT'):
        n = N.new('GeometryNodeInputNamedAttribute')
        n.data_type = dtype
        n.inputs['Name'].default_value = nm
        return n.outputs['Attribute']

    def m(op, a, b=None):
        n = N.new('ShaderNodeMath')
        n.operation = op
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L.new(v, n.inputs[i])
        return n.outputs[0]

    grid = N.new('GeometryNodeMeshGrid')                     # 2x2 quad in local XY, spans [-1, 1]
    grid.inputs['Size X'].default_value = 2.0
    grid.inputs['Size Y'].default_value = 2.0
    grid.inputs['Vertices X'].default_value = 2
    grid.inputs['Vertices Y'].default_value = 2
    st_uv = N.new('GeometryNodeStoreNamedAttribute')
    st_uv.data_type, st_uv.domain = 'FLOAT2', 'CORNER'
    st_uv.inputs['Name'].default_value = 'splat_uv'
    L.new(grid.outputs['Mesh'], st_uv.inputs['Geometry'])
    L.new(grid.outputs['UV Map'], st_uv.inputs['Value'])

    q2r = N.new('FunctionNodeQuaternionToRotation')           # PLY rot_0..3 = (w, x, y, z)
    for sock, nm in zip(('W', 'X', 'Y', 'Z'), ('rot_0', 'rot_1', 'rot_2', 'rot_3')):
        L.new(named(nm), q2r.inputs[sock])
    sc = N.new('ShaderNodeCombineXYZ')                        # quad half-size = sigma_extent * exp(scale_i)
    for sock, nm in zip(('X', 'Y', 'Z'), ('scale_0', 'scale_1', 'scale_2')):
        L.new(m('MULTIPLY', m('EXPONENT', named(nm)), sigma_extent), sc.inputs[sock])
    inst = N.new('GeometryNodeInstanceOnPoints')
    L.new(gi.outputs['Geometry'], inst.inputs['Points'])
    L.new(st_uv.outputs['Geometry'], inst.inputs['Instance'])
    L.new(q2r.outputs['Rotation'], inst.inputs['Rotation'])
    L.new(sc.outputs['Vector'], inst.inputs['Scale'])

    col = N.new('ShaderNodeCombineXYZ')                       # display (sRGB) colour = 0.5 + C0 * f_dc
    for sock, nm in zip(('X', 'Y', 'Z'), ('f_dc_0', 'f_dc_1', 'f_dc_2')):
        L.new(m('ADD', m('MULTIPLY', named(nm), C0), 0.5), col.inputs[sock])
    st_c = N.new('GeometryNodeStoreNamedAttribute')
    st_c.data_type, st_c.domain = 'FLOAT_VECTOR', 'INSTANCE'
    st_c.inputs['Name'].default_value = 'splat_rgb'
    L.new(inst.outputs['Instances'], st_c.inputs['Geometry'])
    L.new(col.outputs['Vector'], st_c.inputs['Value'])
    alpha = m('DIVIDE', 1.0, m('ADD', 1.0, m('EXPONENT', m('MULTIPLY', named('opacity'), -1.0))))   # sigmoid
    st_a = N.new('GeometryNodeStoreNamedAttribute')
    st_a.data_type, st_a.domain = 'FLOAT', 'INSTANCE'
    st_a.inputs['Name'].default_value = 'splat_alpha'
    L.new(st_c.outputs['Geometry'], st_a.inputs['Geometry'])
    L.new(alpha, st_a.inputs['Value'])
    real = N.new('GeometryNodeRealizeInstances')
    L.new(st_a.outputs['Geometry'], real.inputs['Geometry'])
    setm = N.new('GeometryNodeSetMaterial')
    setm.name = 'C3D_SetSplatMaterial'
    L.new(real.outputs['Geometry'], setm.inputs['Geometry'])
    L.new(setm.outputs['Geometry'], go.inputs['Geometry'])
    return ng


def _splat_material(name='C3D_SplatMat', sigma_extent=3.0):
    mat = bpy.data.materials.get(name)
    if mat:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.surface_render_method = 'DITHERED'        # order-independent (EEVEE); 'BLENDED' sorts per object only
    nt = mat.node_tree
    nt.nodes.clear()
    N, L = nt.nodes, nt.links
    a_uv, a_rgb, a_a = (N.new('ShaderNodeAttribute') for _ in range(3))
    a_uv.attribute_name, a_rgb.attribute_name, a_a.attribute_name = 'splat_uv', 'splat_rgb', 'splat_alpha'
    p = N.new('ShaderNodeVectorMath'); p.operation = 'MULTIPLY_ADD'            # uv [0,1] -> p [-1,1]
    p.inputs[1].default_value = (2.0, 2.0, 0.0); p.inputs[2].default_value = (-1.0, -1.0, 0.0)
    L.new(a_uv.outputs['Vector'], p.inputs[0])
    r2 = N.new('ShaderNodeVectorMath'); r2.operation = 'DOT_PRODUCT'
    L.new(p.outputs[0], r2.inputs[0]); L.new(p.outputs[0], r2.inputs[1])
    g = N.new('ShaderNodeMath'); g.operation = 'MULTIPLY'; g.inputs[1].default_value = -0.5 * sigma_extent ** 2
    L.new(r2.outputs['Value'], g.inputs[0])
    e = N.new('ShaderNodeMath'); e.operation = 'EXPONENT'; L.new(g.outputs[0], e.inputs[0])
    al = N.new('ShaderNodeMath'); al.operation = 'MULTIPLY'; al.use_clamp = True
    L.new(e.outputs[0], al.inputs[0]); L.new(a_a.outputs['Fac'], al.inputs[1])
    lin = N.new('ShaderNodeGamma'); lin.inputs['Gamma'].default_value = 2.2       # display sRGB -> ~linear
    L.new(a_rgb.outputs['Vector'], lin.inputs['Color'])
    em = N.new('ShaderNodeEmission'); L.new(lin.outputs['Color'], em.inputs['Color'])
    tr = N.new('ShaderNodeBsdfTransparent')
    mix = N.new('ShaderNodeMixShader')
    L.new(al.outputs[0], mix.inputs['Fac']); L.new(tr.outputs[0], mix.inputs[1]); L.new(em.outputs[0], mix.inputs[2])
    out = N.new('ShaderNodeOutputMaterial'); L.new(mix.outputs[0], out.inputs['Surface'])
    return mat


def build_splat_preview(obj, sigma_extent=3.0):
    ng = _splat_node_group(sigma_extent=sigma_extent)
    ng.nodes['C3D_SetSplatMaterial'].inputs['Material'].default_value = _splat_material(sigma_extent=sigma_extent)
    mod = obj.modifiers.new('C3D_Splat', 'NODES')
    mod.node_group = ng
    return mod
```

### 10.3 Test log (verified-local, 2026-12-06)

| Test | Result |
|---|---|
| Plane normal accuracy (160x120, fov 60) | mean 0.0018 deg, max 0.0198 deg; 908 edge pixels around the sphere |
| Quaternion from frame | max abs(R_z - n) 1.83e-7; det 0.99999974 .. 1.0000002 |
| Footprint sigmas on a slanted plane | s1/pixel = 0.7071, s2/pixel = 0.8450 (slant), s3/pixel = 0.0707 |
| Mesh winding | 35,458 triangles, 100% facing the camera |
| `.splat` read-back | 18,292 rows; first quaternion bytes [168 249 128 128] -> (0.3125, 0.9453, 0, 0) |
| SPZ v3 round trip (5,000 random splats) | pos err 1.22e-4, alpha 1.96e-3, f_dc 0.0131, log-scale 0.0312, quat abs(dot) >= 0.999998; 18.24 B/splat |
| SPZ on coherent depth splats | 18,292 splats -> 105,340 B = 5.76 B/splat |
| MoGe focal/shift (numpy LM) | (1.6, 0.8), (2.4, -0.3), (1.1, 3.0) recovered exactly, ~1 ms each |
| Post-processing speed 518x392 | 0.052 s for 203,056 splats; PLY write 0.005 s (13.8 MB) |
| Blender 5.2.2 import | 3DGS PLY -> 13 attrs, rotation (-90 deg, 0, 0) with Z/-Y axes; mesh PLY -> `Col` + 35,458 faces; points PLY -> `Col`, 0 faces; bounding boxes agree |
| Blender render | front view == photo; offset view shows correct 3D + disocclusion hole behind the sphere |
| Draco GLB | 735,571 B PLY -> 28,816 B GLB (level 6); re-import keeps `Color` |
| ORT CoreML static dims | `add_free_dimension_override_by_name` + `RequireStaticInputShapes=1` removes the E5RT "unbounded dimension" fallback |

---------------------------------------------------------------------------------------------------------

## 11. Open questions and build checklist

1. **Benchmark the real models** (after the user approves the downloads, ~27-141 MB each): DA3-S fp32 / en970
   int8 / en970 fp16; DA2-S fp32 / int8; MoGe-2-S at 1200/1800/2500 tokens - CPU EP vs CoreML EP
   (`ProfileComputePlan=1` to see partitions), 3 photos each (AI-generated EDM-style scenes, a portrait, an
   object). Pick the default by look + speed; the estimate is ~0.1-0.2 s on M4 Pro CPU for DA2/DA3.
2. **DA3 ONNX semantics check on a real photo**: confirm `predicted_depth` is depth (en970 says yes),
   `intrinsics` are pixels at the net size, and the confidence range (DA3 head uses a `1 + exp` style
   activation; DA3's threshold base is 1.05).
3. **MoGe normal orientation** and whether `scale` is a 1-element vector (code handles both).
4. **Real-image tuning**: `edge_rtol` (0.03-0.05), `ratio` for DA2 (3-20), `sky_cut`, opacity (0.95 vs 0.6),
   thickness (0.1), whether to keep a backdrop layer for Mixxer camera moves.
5. **Blender 5.3 forward check** (not installed here): confirm it auto-detects our SH0 PLY and reads our SPZ v3.
6. **Windows/Linux pool**: confirm onnxruntime CPU speed; optional `onnxruntime-directml` with the fp16 file.
7. **Chimera Head packaging**: models on the SSD and declared in `--probe` `sandbox.read`; outputs under 32 MB
   each; use `CHIMERA_BLENDER` for Draco GLB.
8. **SPZ v4** (zstd) only where `zstandard` exists (Blender 5.2 bundles 0.25.0; Python 3.14 has
   `compression.zstd`); v3 gzip is readable everywhere that matters.

---------------------------------------------------------------------------------------------------------

## 12. Sources

Models and model cards (HF API JSON at `https://huggingface.co/api/models/<repo>` and `/tree/main`):
- https://huggingface.co/onnx-community/depth-anything-v2-small (+ `/raw/main/preprocessor_config.json`)
- https://huggingface.co/onnx-community/depth-anything-v2-small-ONNX
- https://huggingface.co/depth-anything/Depth-Anything-V2-Small , https://github.com/DepthAnything/Depth-Anything-V2
  (README line 180 licence; `depth_anything_v2/dpt.py` lines 182-213; `metric_depth/depth_to_pointcloud.py` lines 99-103)
- https://huggingface.co/onnx-community/depth-anything-v3-small , https://huggingface.co/en970/depth-anything-v3-small-onnx
- https://huggingface.co/depth-anything/DA3-SMALL , https://github.com/ByteDance-Seed/Depth-Anything-3 (README model
  table; `src/depth_anything_3/utils/io/input_processor.py`; `model/da3.py`; `model/utils/transform.py` lines
  41-65; `utils/export/glb.py` lines 28-62; `utils/gsply_helpers.py`; `utils/alignment.py` lines 54-65)
- https://github.com/en970/depth-realtime (`src/lib/depth-worker.ts` lines 10-75)
- https://huggingface.co/Ruicheng/moge-2-vits-normal-onnx , https://huggingface.co/Ruicheng/moge-2-vits-normal ,
  https://github.com/microsoft/MoGe (`docs/onnx.md`, README, `moge/model/v2.py` lines 159-321,
  `moge/model/modules/dinov2_encoder.py`, `moge/utils/geometry_torch.py` lines 43-175,
  `moge/utils/geometry_numpy.py` lines 33-164, `moge/scripts/infer.py` lines 31, 96-185)
- https://github.com/EasternJournalist/utils3d (`utils3d/numpy/maps.py` lines 40-80, 164-262, 318-482), MIT
- https://huggingface.co/open-noodle/distill-any-depth-small , https://huggingface.co/xingyang1/Distill-Any-Depth-Small-hf ,
  https://github.com/Westlake-AGI-Lab/Distill-Any-Depth
- https://github.com/isl-org/MiDaS/releases/tag/v2_1 (`tf/run_onnx.py` at tag v2_1)
- https://huggingface.co/onnx-community/metric3d-vit-small , https://github.com/YvanYin/Metric3D
- https://huggingface.co/apple/DepthPro , https://huggingface.co/onnx-community/DepthPro-ONNX ,
  https://huggingface.co/apple/DepthPro2-S (+ `/raw/main/LICENSE`), https://huggingface.co/apple/Sharp ,
  https://github.com/apple/ml-sharp
- https://github.com/lpiccinelli-eth/UniDepth (LICENSE: CC BY-NC 4.0)
- https://huggingface.co/apple/coreml-depth-anything-v2-small (Core ML latency table)
- https://github.com/fabio-sim/Depth-Anything-ONNX (CUDA latency table)

Runtime:
- https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html
- https://pypi.org/pypi/onnxruntime/json (and numpy, pillow, fonttools, mapbox_earcut, protobuf, flatbuffers,
  onnxruntime-directml, onnxruntime-gpu)

Splat formats and renderers:
- https://github.com/graphdeco-inria/gaussian-splatting (`scene/gaussian_model.py` lines 32-47, 149-171, 225-310;
  `utils/sh_utils.py` lines 26, 114; `utils/general_utils.py` lines 78-99) at commit 54c035f7
- https://github.com/antimatter15/splat (`convert.py` lines 10-50; `main.js` lines 307, 360-399, 474-627)
- https://github.com/playcanvas/engine (`src/scene/gsplat/gsplat-data.js` lines 20-60, 379-394;
  `src/framework/parsers/ply.js` lines 160-250, 495-560), https://github.com/playcanvas/splat-transform (README)
- https://github.com/huggingface/gsplat.js (`src/loaders/PLYLoader.ts`)
- https://github.com/nianticlabs/spz (README "File Format"; `src/cc/load-spz.cc` lines 53-60, 138-150, 236-300,
  340-420, 615-638, 960-1000; `src/cc/load-spz.h` lines 69-78; `src/cc/splat-utils.h` lines 15, 86-112;
  `src/cc/splat-types.h` lines 375-395)
- https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_gaussian_splatting (README);
  open PR https://github.com/KhronosGroup/glTF/pull/2531
- https://sparkjs.dev/docs/ , https://sparkjs.dev/docs/loading-splats/

Single-image splat methods:
- WonderWorld, arXiv 2406.09394 (https://arxiv.org/html/2406.09394), Eq. 4-8, FLAGS init

Blender:
- https://developer.blender.org/docs/release_notes/5.3/ , `/5.3/rendering/` , `/5.3/pipeline_io/`
- https://github.com/Kiri-Innovation/3dgs-render-blender-addon (`blender_manifest.toml`; `src/import_ply.py`
  lines 26-178; `assets/frag.glsl`; `assets/vert.glsl`)
- https://github.com/ReshotAI/gaussian-splatting-blender-addon (`blender-addon/__init__.py` lines 20-1050)
- Blender manual `advanced/extensions/python_wheels.rst` and `getting_started.rst` (copy in
  `refs/Mixxer/agent/mcp/server/blmcp/data/manual/advanced/extensions/`)
- Secondary coverage of 5.3 splats: radiancefields.com, 80.lv, creativebloq, digitalproduction (Sept-Nov 2026)

Local repos (read-only clones):
- `/Volumes/Extreme SSD/Chimera3D_SSD/refs/Mixxer/src/mixxer/yours.py` lines 16-20, 132-258;
  `src/mixxer/viz/groups_v36.py` lines 1120-1235; `src/mixxer/__init__.py` (bl_info blender (5, 2, 0))
- `/Volumes/Extreme SSD/Chimera3D_SSD/refs/chimera/app/plugins.go` lines 1-20, 50-52, 62-106, 455-481, 538;
  `app/turntable.py` lines 96-121; `app/webglb.go` lines 1-41; `heads/TEMPLATE/plugin.json`;
  `heads/hunyuan3d-mesh/plugin.json`

Scratch artefacts of this research (temporary, not part of the project): test scripts and outputs under
`/private/tmp/claude-501/s/675887753604/scratchpad/` (`tools/depth_splat_core.py`, `tools/c3d_blender_splat.py`,
`tools/vit_bench.py`, `tools/onnxmeta.py`, `tools/onnxrange.py`, `plytest/*.png`).

# Blender 5.2.2 capability probe (for Chimera3D + the splat/point-cloud plugin)

Verified on 2026-12-06 on this Mac (Apple M4 Pro, 20-core GPU, macOS Darwin 25.5) by running the installed
Blender headless:

```
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python <script.py> -- <args>
```

Every value in this file was printed by Blender itself, unless it is marked **(source)** (read from the
bundled Python sources inside `Blender.app`, with file:line) or **(not verified)**.
Probe scripts, raw JSON results, test assets and renders are on the SSD, see §13.

Short paths used below:

* `$RES` = `/Applications/Blender.app/Contents/Resources/5.2`
* `$GLTF` = `$RES/scripts/addons_core/io_scene_gltf2`
* `$PKG` = `$RES/scripts/addons_core/bl_pkg`
* `$PROBE` = `/Volumes/Extreme SSD/Chimera3D_SSD/scratch/blender_probe`

---

## 0. Decision summary

| Topic | Verified fact | What it means for the build |
|---|---|---|
| Version | `5.2.2 LTS`, hash `d13f752e3b9c`, `bpy.app.version_file == (5, 2, 45)`; Python `3.13.13`, numpy `2.3.4` | Bundled wheels must be `cp313` (or `abi3` / `py3-none-any`) for `macosx_*_arm64` |
| Headless start-up | `blender -b --factory-startup --python-expr "pass"` takes **0.42 s** (3 runs) | One Blender process per agent command is affordable |
| Error exit code | A Python exception still exits **0**; with `--python-exit-code 3` it exits **3** | Always pass `--python-exit-code 1` from Chimera |
| Render engines | `'BLENDER_EEVEE'`, `'CYCLES'`, `'BLENDER_WORKBENCH'`. `'BLENDER_EEVEE_NEXT'` raises `TypeError` | Use `BLENDER_EEVEE` (4.2+-era code that says `_NEXT` breaks) |
| GN modifier inputs | `mod["Socket_2"] = x` raises `TypeError`. Use `mod.properties.inputs.Socket_2.value = x` | Every GN-driving script must use the new API (§5.3) |
| Animation | `Action.fcurves` is gone. Use slots + channelbags (`bpy_extras.anim_utils.action_ensure_channelbag_for_slot`) | Camera presets must write F-curves through channelbags (§9.1) |
| Native point clouds | `bpy.data.pointclouds.new()` + `PointCloud.resize(n)` + `attributes[...].data.foreach_set()`; render in EEVEE, Cycles (CPU and Metal) and Workbench | The splat/point-cloud plugin can create real POINTCLOUD objects with numpy, fast (1 M points with colours: 0.015 s) |
| Vertex-only meshes | Loose vertices are **not rendered** by EEVEE or Cycles | Imported PLY/GLB point sets must become a POINTCLOUD (`object.convert(target='POINTCLOUD')`) or be instanced with GN |
| PLY import | `bpy.ops.wm.ply_import` -> MESH with verts only; colours -> attribute `Col` (`FLOAT_COLOR`, `POINT`), sRGB->linear by default; other vertex properties -> FLOAT attributes (`import_attributes=True`) | PLY carries 3DGS fields (`f_dc_*`, `opacity`, `scale_*`, `rot_*`) into Blender as plain float attributes |
| Splat rendering | GN "Instance on Points" quads + Gaussian alpha in the material works in EEVEE and Cycles. Best EEVEE quality per second: **Sort Elements (back-to-front) + Realize + `BLENDED`**: 1 sample has the same error as 128 dithered samples and is 15x faster | Use the sorted/blended recipe in §5.6 |
| glTF | Built-in Draco **and Meshopt** export + import (`EXT_` or `KHR_meshopt_compression`), `KHR_mesh_quantization` import, POINTS export (`use_mesh_vertices=True`), custom `_` attributes both ways | Ship triangle meshes as **Draco GLB** (11x smaller than plain GLB, 15x smaller than PLY); ship point clouds as **PLY + zstd** or **Meshopt GLB** |
| glTF bugs | Exporting a POINTCLOUD **without** a `radius` attribute crashes (`KeyError`). Importing points with `import_point_as_pointcloud=True` **drops COLOR_0** | Always add `radius` before export; import points as mesh, then convert |
| OBJ | `wm.obj_export/obj_import`; colours as `v x y z r g b`; the importer puts the axis change on the object (`rotation_euler == (90°, 0, 0)`) | Apply rotation after OBJ import |
| Shading | No `use_auto_smooth` (removed). Use `mesh.shade_smooth()`, `mesh.set_sharp_from_angle(angle=)`, `object.shade_smooth_by_angle`, `object.shade_auto_smooth` (adds the "Smooth by Angle" GN modifier; works headless) | |
| Video | `image_settings.file_format = 'FFMPEG'` raises unless `image_settings.media_type = 'VIDEO'` is set first | §9.4 |
| Disk | Blender's Metal shader cache on the **local** disk is **38 GB**: `$(getconf DARWIN_USER_CACHE_DIR)/org.blenderfoundation.blender` (`/var/folders/_r/.../C/org.blenderfoundation.blender`). The first Cycles-Metal render took 64 s (kernel compile) | See §12 |

---

## 1. Environment

### 1.1 Versions and paths (probe_env.py)

| Item | Value |
|---|---|
| `bpy.app.version_string` | `5.2.2 LTS` (build date 2026-09-15, branch `blender-v5.2-release`, hash `d13f752e3b9c`) |
| `bpy.app.version` / `version_file` | `(5, 2, 2)` / `(5, 2, 45)` |
| `bpy.app.binary_path` | `/Applications/Blender.app/Contents/MacOS/Blender` |
| `sys.version` | `3.13.13 (main, Apr 25 2025, 12:39:20) [Clang 21.0.0 (clang-2100.0.123.102)]` |
| `sys.executable` | `/Applications/Blender.app/Contents/Resources/5.2/python/bin/python3.13` (runs standalone too) |
| `sys.prefix` | `/Applications/Blender.app/Contents/Resources/5.2/python` |
| `platform.machine()` | `arm64` |
| numpy | `2.3.4` at `$RES/python/lib/python3.13/site-packages/numpy` |
| pip | `python -m pip --version` -> `pip 26.0.1 from .../site-packages/pip (python 3.13)`, rc 0. **Not used** (do not pip-install into Blender) |
| Other bundled modules (import OK) | zstandard 0.25.0, requests 2.32.3, OpenImageIO 3.1.13.1, PyOpenColorIO 2.5.0, MaterialX 1.39.4, pxr (USD), openvdb, tomllib, tomli_w 1.2.0, Cython 3.0.11, sqlite3, ssl, ctypes, multiprocessing, concurrent.futures |
| Not bundled | PIL, scipy, cv2, torch, onnxruntime (all `ModuleNotFoundError`) |
| `bpy.app.online_access` | `False` (factory startup) |
| User resource dir | `/Users/fxfx/Library/Application Support/Blender/5.2` (the user's real config, which has extensions installed; probes never wrote there) |
| `bpy.utils.user_resource('EXTENSIONS')` | `.../Blender/5.2/extensions` |
| `bpy.utils.resource_path('LOCAL')` | `/Applications/Blender.app/Contents/Resources/5.2` |

`sys.path` under `--factory-startup` **still contains the user's wheel dir**
`~/Library/Application Support/Blender/5.2/extensions/.local/lib/python3.13/site-packages`, placed *before*
the bundled `site-packages`. Wheels from the user's own extensions can therefore shadow modules even in
factory-startup runs. Isolate Chimera runs with `BLENDER_USER_RESOURCES` (§1.3).

In background mode the `gpu` module is not initialised (`gpu.platform.backend_type_get()` raises
`SystemError: GPU functions for drawing requires the gpu module to be initialized`). Render through
`bpy.ops.render.render`, not through `gpu.offscreen`.

### 1.2 Command line (verified)

```
blender -b --factory-startup --python-exit-code 1 --python script.py -- arg1 arg2   # args after "--" in sys.argv
blender -b --factory-startup --python-expr "import bpy; ..."
blender -b file.blend -E BLENDER_EEVEE -o /out/frame_ -F PNG -f 1                    # wrote /out/frame_0001.png (tested on the factory scene)
blender -b --factory-startup --python-expr "<set res>" -E BLENDER_WORKBENCH -o /out/cli_ -F FFMPEG -s 1 -e 2 -a
                                                                                     # wrote /out/cli_0001-0002.mkv
blender --factory-startup --command extension <subcommand> ...                       # implies --background
blender --factory-startup --command help                                             # lists: asset_listing, extension, maketx
```

* Arguments are processed in order, so a `--python-expr` before `-E/-o/-F/-a` can change the scene first.
* `-F FFMPEG` on the command line works (it sets the media type itself); with the factory scene the container
  was **MKV**. Set `scene.render.ffmpeg.format = 'MPEG4'` in Python when you want `.mp4`.
* Logging in 5.x: `--log "<category glob>"`, `--log-level`, `--log-file`, `--log-list-categories`.
  Render log lines look like `00:01.757  render           | Saved: '/path.png'`.
* Other useful flags from `--help`: `-t/--threads`, `-noaudio`, `-y/-Y` (auto-exec on/off), `--addons`.

### 1.3 Isolating Blender from the user's config

Environment variables (from `blender --help`): `BLENDER_USER_RESOURCES` (replaces all user dirs),
`BLENDER_USER_CONFIG`, `BLENDER_USER_SCRIPTS`, `BLENDER_USER_EXTENSIONS`, `BLENDER_USER_DATAFILES`,
`BLENDER_SYSTEM_EXTENSIONS` (system repo dir), `BLENDER_SYSTEM_SCRIPTS`, `BLENDER_SYSTEM_PYTHON`, `TMPDIR`.

Verified: with `BLENDER_USER_RESOURCES=<dir>`, `extension repo-list` shows
`blender_org` -> `<dir>/extensions/blender_org` (url `https://extensions.blender.org/api/v1/extensions/`),
`user_default` -> `<dir>/extensions/user_default` (source `USER`), `system` ->
`$RES/extensions/system` (source `SYSTEM`); installs write only `<dir>/config/userpref.blend`,
`<dir>/extensions/...`. Recommended: Chimera3D always launches Blender with its own
`BLENDER_USER_RESOURCES` on the local disk (small files; avoid exFAT, see §12).

---

## 2. Extension system (Blender 5.2, manifest schema 1.0.0)

### 2.1 `blender_manifest.toml` fields (source: `$PKG/cli/blender_ext.py`)

The parsed manifest is `class PkgManifest(NamedTuple)` (blender_ext.py:381-400); the field table that is
checked is `pkg_manifest_known_keys_and_types` (blender_ext.py:1965-1992). `build` and `validate` use
`strict=True`.

| Key | Required | TOML type | Rule (strict) |
|---|---|---|---|
| `schema_version` | yes | string | semver (`RE_MANIFEST_SEMVER`, :115). Use `"1.0.0"` |
| `id` | yes | string | `str.isidentifier()`, no `"__"`, must not start or end with `_` (:1517-1527) |
| `version` | yes | string | semver (`"0.1"` fails: `to be a semantic-version, found '0.1'`) |
| `name` | yes | string | non-empty, no leading/trailing spaces, no control chars |
| `tagline` | yes | string | at most **64** chars (`TERSE_DESCRIPTION_MAX_LENGTH`, :141); last char must be alphanumeric or `)` `]` `}` (no full stop) (:1529-1546) |
| `maintainer` | yes | string | non-empty, e.g. `"Name <email>"` |
| `type` | yes | string | `"add-on"` or `"theme"` (`PKG_MANIFEST_TYPE_SUPPORTED`, :76) |
| `license` | yes | array of strings | non-empty; SPDX style `"SPDX:GPL-3.0-or-later"` (the id itself is not checked) |
| `blender_version_min` | yes | string | digits separated by `.`; strict mode needs **exactly 3 parts** (`"5.2"` fails) |
| `blender_version_max` | no | string | same format; first unsupported version |
| `website` | no | string | non-empty |
| `copyright` | no | array of strings | each `"YEAR Name"` or `"YEAR-YEAR Name"` (`"Chimera Authors"` fails) (:1776-1800) |
| `permissions` | no | table `key = "reason"` | keys only `files`, `network`, `clipboard`, `camera`, `microphone`; each reason obeys the tagline rule (<= 64 chars, no trailing full stop) (:1803-1857) |
| `tags` | no | array of strings | checked against `$RES/scripts/modules/_bpy_internal/extensions/tags.py` unless `--valid-tags=""`. Add-on tags: All, 3D View, Add Curve, Add Mesh, Animation, Bake, Camera, Compositing, Development, Game Engine, Geometry Nodes, Grease Pencil, Import-Export, Lighting, Material, Mesh, Modeling, Node, Object, Paint, Physics, Pipeline, Render, Rigging, Scene, Sculpt, Sequencer, System, Text Editor, Tracking, User Interface, UV |
| `platforms` | no | array of strings | values used by Blender: `windows-x64`, `windows-arm64`, `macos-arm64`, `macos-x64`, `linux-x64` (`platform_from_this_system()` :2150 gives `macos-arm64` here) |
| `wheels` | no | array of strings | relative paths with `/`, no quotes, end in `.whl`, file name must split into 5 or 6 `-` parts: `{distribution}-{version}(-{build tag})?-{python tag}-{abi tag}-{platform tag}.whl` (`WHEEL_FILENAME_SPEC` :146, check :1900-1930) |
| `[build]` | no | table | `paths = [...]` **or** `paths_exclude_pattern = [...]` (not both) |
| `[build.generated]` | reserved | | written into the zip by `--split-platforms`; a source manifest that contains it is rejected |

Default build excludes when there is no `[build]` table (blender_ext.py:4659-4667):
`["__pycache__/", ".*", "/*.zip", "*.blend[1-9]"]`. The template comment in
`$RES/scripts/templates_toml/blender_manifest.toml` shows a different list (`__pycache__/`, `/.git/`,
`/*.zip`); the code above is what runs. `".*"` is what keeps macOS `._*` sidecars and `.DS_Store` out of the
zip (verified: building on the exFAT SSD packed no `._*` files). A custom `paths_exclude_pattern` must
repeat `".*"`. For `type = "add-on"` the build fails unless an `__init__.*` is present.

### 2.2 The probe extension (verified)

`$PROBE/hello_ext/blender_manifest.toml`:

```toml
schema_version = "1.0.0"

id = "chimera_hello"
version = "0.1.0"
name = "Chimera Hello"
tagline = "Minimal probe extension for Chimera3D"
maintainer = "Chimera <noreply@example.com>"
type = "add-on"
tags = ["Import-Export", "Pipeline"]

blender_version_min = "4.2.0"

license = [
  "SPDX:GPL-3.0-or-later",
]
copyright = [
  "2026 Chimera Authors",
]

platforms = ["macos-arm64", "windows-x64", "linux-x64"]

wheels = [
  "./wheels/chimera_dummy-0.1.0-py3-none-any.whl",
]

[permissions]
files = "Read photos and write point clouds to disk"
```

`$PROBE/hello_ext/__init__.py` registers `CHIMERA_OT_hello` (`bl_idname = "chimera.hello"`), whose
`execute()` does `import chimera_dummy` (module from the bundled wheel) and prints `__package__`.
The wheel was built by hand (zip with `chimera_dummy/__init__.py` + `.dist-info/{METADATA,WHEEL,RECORD}`).

### 2.3 Build / validate / install commands and their output (verbatim)

```
$ blender --factory-startup --command extension validate "$PROBE/hello_ext"
Success parsing TOML in "/Volumes/Extreme SSD/Chimera3D_SSD/scratch/blender_probe/hello_ext"
(rc 0)

$ blender --factory-startup --command extension build --source-dir "$PROBE/hello_ext" --output-dir "$PROBE" --verbose
building: chimera_hello-0.1.0.zip
add: blender_manifest.toml
add: wheels/chimera_dummy-0.1.0-py3-none-any.whl
add: __init__.py
complete
created: "/Volumes/Extreme SSD/Chimera3D_SSD/scratch/blender_probe/chimera_hello-0.1.0.zip", 2047
(rc 0)

$ blender --factory-startup --command extension validate "$PROBE/chimera_hello-0.1.0.zip"
Success parsing TOML in "/Volumes/Extreme SSD/Chimera3D_SSD/scratch/blender_probe/chimera_hello-0.1.0.zip"
(rc 0)
```

`build` options: `--source-dir` (default cwd), `--output-dir` (default cwd), `--output-filepath`
(default `{id}-{version}.zip`; not together with `--output-dir`), `--valid-tags <json>` (`""` disables),
`--split-platforms`, `--verbose`. Zip entries are stored at the archive root (no top folder);
`ZIP_DEFLATED`, level 9.

`--split-platforms` (needs `platforms`) wrote `chimera_hello-0.1.0-macos_arm64.zip`,
`...-windows_x64.zip`, `...-linux_x64.zip`; each manifest gets this appended:

```
# BEGIN GENERATED CONTENT.
# This must not be included in source manifests.
[build.generated]
platforms = ["macos-arm64"]
wheels = ["./wheels/chimera_dummy-0.1.0-py3-none-any.whl"]
# END GENERATED CONTENT.
```

Validation failure output (all errors listed, rc 1; `build` prints the same lines prefixed with
`FATAL_ERROR: Error parsing TOML "<path>"`):

```
Error parsing TOML "/.../badext/blender_manifest.toml"
key "id" invalid: Names must not end with a "_"
key "tagline" invalid: alphanumeric suffix expected, the string must not end with punctuation
key "version" invalid: to be a semantic-version, found '0.1'
key "blender_version_min" invalid: expected 3 numbers separated by ".", found "5.2"
key "copyright" invalid: at index 0 must be a number or two numbers separated by "-"
key "permissions" invalid: key "disk" must be one of ('files', 'microphone', 'camera', 'clipboard', 'network')
key "wheels" invalid: wheel filename must follow the spec "{distribution}-{version}(-{build tag})?-{python tag}-{abi tag}-{platform tag}.whl", found 'numpy.whl'
```

Headless install into an isolated user dir (never the real one):

```
$ BLENDER_USER_RESOURCES=<tmp> blender --factory-startup --command extension install-file -r user_default --enable "$PROBE/chimera_hello-0.1.0.zip"
STATUS Installed "chimera_hello"

$ BLENDER_USER_RESOURCES=<tmp> blender --background --python-expr "import bpy; print(bpy.ops.chimera.hello())"
chimera_hello OK, wheel says: hello from chimera_dummy wheel, package=bl_ext.user_default.chimera_hello
{'FINISHED'}

$ BLENDER_USER_RESOURCES=<tmp> blender --factory-startup --command extension remove user_default.chimera_hello
[Errno 2] No such file or directory: '<tmp>/extensions/blender_org'      (harmless)
STATUS Removed "chimera_hello"
```

* The second command leaves out `--factory-startup` on purpose: it must load `<tmp>/config/userpref.blend`,
  where the extension is enabled. `install-file` options: `-r/--repo`, `--enable`, `--no-prefs`
  (bl_extension_cli.py:705-729).
* Enabled module name: `bl_ext.user_default.chimera_hello` (= `__package__`). Use relative imports and
  `bl_idname = __package__` for `AddonPreferences`.

### 2.4 How wheels work (source + verified)

* At build time the wheel files are copied into the zip as listed (always included, even with `[build].paths`).
* On enable, Blender extracts the wheels that suit this platform and Python into
  `<user extensions>/.local/lib/python3.13/site-packages/` (`addon_utils._extension_sync_wheels`,
  addon_utils.py:1384-1420) and inserts that dir into `sys.path` **before** the bundled site-packages
  (`_initialize_extensions_site_packages`, addon_utils.py:1782-1830). Verified: `chimera_dummy/` and
  `chimera_dummy-0.1.0.dist-info/` appeared there; `extension remove` deleted them again.
* Filter (bl_extension_ops.py:944-): platform tag must be `any`, equal to `sysconfig.get_platform()`, or for
  macOS any `macosx_*_arm64` / `*_universal2`; Python version comes from the python/abi tags
  (`python_versions_from_wheels`, bl_extension_utils.py:845). All extensions share one site-packages, so two
  extensions that ship different versions of one package can clash.
* For a depth model (onnxruntime etc.) the wheel must be `cp313`/`abi3` + `macosx_*_arm64` and must work with
  numpy 2.3.4. Large wheels can be split per platform with `--split-platforms`.

---

## 3. PLY import / export (probe_ply_pointcloud.py)

### 3.1 Operators (from the dumped RNA, `$PROBE/ops_signatures.json`)

```
bpy.ops.wm.ply_import(filepath='', directory='', files=[...], global_scale=1.0 (1e-6..1e6),
    use_scene_unit=False, forward_axis='Y', up_axis='Z', merge_verts=False,
    import_colors='SRGB'  # 'NONE' | 'SRGB' | 'LINEAR'
    import_attributes=True)
bpy.ops.wm.ply_export(filepath='', forward_axis='Y', up_axis='Z', global_scale=1.0 (1e-4..1e4),
    apply_modifiers=True, export_selected_objects=False, export_uv=True, export_normals=False,
    export_colors='SRGB'  # 'NONE' | 'SRGB' | 'LINEAR'
    export_attributes=True, export_triangulated_mesh=False, ascii_format=False)
```

Axis enums everywhere: `'X','Y','Z','NEGATIVE_X','NEGATIVE_Y','NEGATIVE_Z'`. With the PLY defaults the
imported object has location (0,0,0) and rotation (0,0,0) (identity), and is selected and active.

### 3.2 Vertices + colours only (binary_little_endian, `x y z` float + `red green blue alpha` uchar, 1000 verts)

Test file writer (numpy, verified):

```python
dt = np.dtype([("x","<f4"),("y","<f4"),("z","<f4"),("red","u1"),("green","u1"),("blue","u1"),("alpha","u1")])
hdr = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n +
       "".join("property %s %s\n" % (t, nm) for nm, t in [("x","float"),("y","float"),("z","float"),
               ("red","uchar"),("green","uchar"),("blue","uchar"),("alpha","uchar")]) + "end_header\n")
open(path, "wb").write(hdr.encode("ascii") + data.tobytes())
```

Result of `bpy.ops.wm.ply_import(filepath=...)` (0.3 ms for 1000 verts):

* Object `type == 'MESH'`, name = file stem (`pc_rgba_uchar`), data `bpy.types.Mesh`, 1000 verts, 0 edges, 0 faces.
* Attributes: `position` (POINT, FLOAT_VECTOR), **`Col` (POINT, FLOAT_COLOR)**, `sharp_face` (FACE, BOOLEAN),
  plus internal `.edge_verts` (EDGE, INT32_2D), `.corner_vert`, `.corner_edge` (CORNER, INT).
* `mesh.color_attributes == [Col]`, `attributes.active_color_name == 'Col'`, `default_color_name == 'Col'`,
  `render_color_index == 0`.
* Values for source uchar `(130, 242, 36, 200)`:

| `import_colors` | `Col.data[0].color` (linear) | `.color_srgb` |
|---|---|---|
| `'SRGB'` (default) | `(0.22323, 0.88792, 0.01764, 0.78431)` (sRGB->linear on RGB, alpha = 200/255 as is) | `(0.50978, 0.94898, 0.14118, 0.78431)` |
| `'LINEAR'` | `(0.5098, 0.94902, 0.14118, 0.78431)` (byte/255, no conversion) | `(0.74176, 0.97721, 0.41164, 0.78431)` |
| `'NONE'` | no colour attribute at all | |

* Float colours (`property float red/green/blue`, values in 0..1) are treated the same way: source 0.51182
  became 0.22515 with the default `'SRGB'`; with no alpha property, alpha = 1.0.

### 3.3 3D-Gaussian-Splatting layout PLY (INRIA field names, all float)

Fields `x y z nx ny nz f_dc_0..2 f_rest_0..8 opacity scale_0..2 rot_0..3` imported as a MESH with:
`position`, **`normal`** (POINT, FLOAT_VECTOR, from nx/ny/nz) and one **FLOAT POINT attribute per property**
with the exact PLY name (`f_dc_0`, `f_rest_5`, `opacity`, `scale_1`, `rot_3`, ...). Values are unchanged
(`opacity[0] == 2.0` as written). `import_attributes=False` leaves only `position`.
No colour attribute is made from `f_dc_*` (convert yourself, §5.8).

### 3.4 PLY export of a vertices-only mesh with colour + custom attributes

Header written by `wm.ply_export(export_colors='SRGB', export_attributes=True, export_normals=False, export_uv=False)`:

```
ply
format binary_little_endian 1.0
comment Created in Blender version 5.2.2 LTS
element vertex 1000
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
property uchar alpha
property float splat_scale_x
property float splat_scale_y
property float splat_scale_z
property float opacity
end_header
```

Vector attributes are split into `<name>_x/_y/_z` floats (they come back as three FLOAT attributes on
re-import, not one vector). Size: 1000 verts = 32,354 bytes.

---

## 4. Native PointCloud datablock + render engines (probe_ply_pointcloud.py)

### 4.1 Creating a point cloud (verified code)

```python
import bpy, numpy as np
pc = bpy.data.pointclouds.new("ChimeraPC")        # 0 points, no attributes
pc.resize(n)                                       # now has 'position' (POINT, FLOAT_VECTOR) only
pc.attributes["position"].data.foreach_set("vector", pos.astype(np.float32).ravel())
rad = pc.attributes.new("radius", 'FLOAT', 'POINT');            rad.data.foreach_set("value", radii)
col = pc.attributes.new("Col", 'FLOAT_COLOR', 'POINT');         col.data.foreach_set("color", rgba.ravel())
sc  = pc.attributes.new("scale", 'FLOAT_VECTOR', 'POINT');      sc.data.foreach_set("vector", s.ravel())
q   = pc.attributes.new("rot", 'QUATERNION', 'POINT');          q.data.foreach_set("value", wxyz.ravel())
op  = pc.attributes.new("opacity", 'FLOAT', 'POINT');           op.data.foreach_set("value", a)
ob = bpy.data.objects.new("ChimeraPC", pc)         # ob.type == 'POINTCLOUD'
bpy.context.scene.collection.objects.link(ob)
pc.materials.append(mat)
```

* `PointCloud` RNA: props `attributes`, `color_attributes`, `materials`, `points`; function `resize(size)`.
  `pc.points[i]` has `co`, `radius`, `index`. `pc.resize(m)` keeps existing attributes.
* With no `radius` attribute the radius is **0.01** (`pc.points[0].radius` after removing the attribute).
* `AttributeGroupPointCloud.new(name, type, domain)`; also `remove`, `get`, `find`, `foreach_get/foreach_set`,
  `domain_size`, `active`, `active_index`.
* Attribute `data_type` enum: `FLOAT, INT, BOOLEAN, FLOAT_VECTOR, FLOAT_COLOR, QUATERNION, FLOAT4X4, STRING,
  INT8, INT16_2D, INT32_2D, FLOAT2, FLOAT4, BYTE_COLOR`. `domain` enum: `POINT, EDGE, FACE, CORNER, CURVE,
  INSTANCE, LAYER`.
* `foreach_get/set` property names (verified): FLOAT/INT/BOOLEAN -> `value`; FLOAT_VECTOR -> `vector`;
  FLOAT_COLOR/BYTE_COLOR -> `color` (linear) and `color_srgb`; **QUATERNION -> `value`, order (w, x, y, z)**;
  **FLOAT4 -> `vector`**; FLOAT4X4 -> `value` (16 floats). UV layers: `mesh.uv_layers[i].uv` with `vector`.
* Speed: 4000 points with 5 attributes 0.1 ms; **1,000,000 points position + colour: 0.015 s**.
* `bpy.ops.object.pointcloud_random_add(align, location, rotation)` exists (random point cloud);
  edit-mode operators `pointcloud.attribute_set/delete/duplicate/select_all/select_random/separate` exist.
  There is no experimental flag any more.
* Reading evaluated geometry: `gs = bpy.types.GeometrySet.from_evaluated_object(ob.evaluated_get(depsgraph))`
  -> `gs.pointcloud`, `gs.mesh`, `gs.curves`, `gs.volume`, `gs.grease_pencil`, `gs.mesh_base`, `gs.name`, and
  **methods** `gs.instances_pointcloud()` (instance attributes incl. `instance_transform` FLOAT4X4,
  `.reference_index`) and `gs.instance_references()`.

### 4.2 Conversions (verified)

* `bpy.ops.object.convert(target='POINTCLOUD')` on a vertices-only mesh -> POINTCLOUD with all point
  attributes kept (`Color` BYTE_COLOR, `_OPACITY` FLOAT, plus `.selection`). `convert(target='MESH')` goes
  back (attributes kept). `target` enum: `'CURVE','MESH','POINTCLOUD','CURVES','GREASEPENCIL'`.
* GN modifiers on POINTCLOUD objects can be applied: Merge by Distance (Mode `'All'`, Distance 0.05) on
  100,000 random points -> 26,934 points, colour kept, applied with
  `with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob], selected_editable_objects=[ob]): bpy.ops.object.modifier_apply(modifier="Thin")`.
* A vertices-only MESH renders **nothing** in EEVEE and Cycles (verified, 0 lit pixels). Point data must be a
  POINTCLOUD or be instanced.

### 4.3 Render engines

`RenderSettings.engine` accepts exactly `('BLENDER_EEVEE', 'BLENDER_WORKBENCH', 'CYCLES')` (the error text
for an unknown id lists them). `BLENDER_EEVEE_NEXT` and `HYDRA_STORM` raise `TypeError`. The static RNA
enum only lists `BLENDER_EEVEE` (the others register at runtime), so test by assignment.
Default engine of a new scene: `BLENDER_EEVEE`. Default view transform: `AgX`.

Point cloud (4000 points, radius 0.03, material = Principled with Base Color and Emission from an Attribute
node `Col`), 128x128 renders:

| Engine | Setup | Time | Result |
|---|---|---|---|
| `BLENDER_EEVEE` | `scene.eevee.taa_render_samples = 16` | 1.29 s (first EEVEE render of the process, includes shader compile) | coloured spheres, OK |
| `CYCLES` CPU | `scene.cycles.device='CPU'; samples=16; use_denoising=False` | 0.04 s | OK |
| `CYCLES` Metal | prefs `compute_device_type='METAL'`, `get_devices()`, all `use=True`; `scene.cycles.device='GPU'` | **64.2 s** first time (kernel compile; same image as CPU) | OK |
| `BLENDER_WORKBENCH` | default | 0.03 s | grey dots: Workbench showed no point-cloud colours with `shading.color_type` MATERIAL, VERTEX or OBJECT |

Cycles device list here: `('Apple M4 Pro', 'CPU')`, `('Apple M4 Pro (GPU - 20 cores)', 'METAL')`.

Material reading a point attribute: `ShaderNodeAttribute` with `attribute_type = 'GEOMETRY'`,
`attribute_name = "Col"` (types: `GEOMETRY, OBJECT, INSTANCER, VIEW_LAYER`; outputs `Color`, `Vector`,
`Fac` (UI label "Factor"), `Alpha`). New materials and worlds already contain node trees
(`ShaderNodeBsdfPrincipled` + `ShaderNodeOutputMaterial`; `ShaderNodeBackground` + `ShaderNodeOutputWorld`);
`Material.use_nodes` / `World.use_nodes` print `DeprecationWarning: ... expected to be removed in Blender 6.0`.

Principled BSDF input names (5.2): Base Color, Metallic, Roughness, IOR, Alpha, Thin Wall, Normal, Weight,
Diffuse Roughness, Subsurface Weight, Subsurface Radius, Subsurface Scale, Subsurface IOR, Subsurface
Anisotropy, Specular IOR Level, Specular Tint, Anisotropic, Anisotropic Rotation, Tangent, Transmission
Weight, Coat Weight, Coat Roughness, Coat IOR, Coat Tint, Coat Normal, Sheen Weight, Sheen Roughness,
Sheen Tint, **Emission Color**, Emission Strength, Thin Film Thickness, Thin Film IOR.

---

## 5. Geometry Nodes splats (probe_gn_splats.py, probe_splat_quality_perf.py)

### 5.1 Graph (verified, renders in EEVEE and Cycles)

```
Group Input.Geometry ──────────────► Instance on Points.Points
Grid(1x1, 2x2 verts).Mesh ─► Store Named Attribute(FLOAT2, CORNER, "splat_uv").Geometry ─► Instance on Points.Instance
Grid.UV Map ──────────────► Store Named Attribute.Value
Named Attribute(QUATERNION, "rot").Attribute ─► Instance on Points.Rotation
Named Attribute(FLOAT_VECTOR, "scale").Attribute ─► Vector Math(SCALE).Vector ; Group Input."Splat Size" ─► Vector Math.Scale
Vector Math.Vector ─► Instance on Points.Scale
Instance on Points.Instances ─► [Realize Instances] ─► Set Material(Material = Group Input.Material) ─► Group Output.Geometry
```

Point attributes are copied to the instance domain by Instance on Points
(`instances_pointcloud()` attributes: `position`, `.reference_index`, `instance_transform` FLOAT4X4,
`Col`, `scale`, `rot`, `opacity`). Realize Instances turns them into point attributes of the realized mesh
(3000 splats -> 12,000 verts, 3000 faces; `splat_uv` stays CORNER FLOAT2). The same group works on a
vertices-only MESH source (e.g. straight from `ply_import`).

Builder code (verified):

```python
ng = bpy.data.node_groups.new("ChimeraSplats", 'GeometryNodeTree')
ng.is_modifier = True
ng.interface.new_socket(name="Geometry", in_out='INPUT',  socket_type='NodeSocketGeometry')   # Socket_0
ng.interface.new_socket(name="Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')   # Socket_1
s = ng.interface.new_socket(name="Splat Size", in_out='INPUT', socket_type='NodeSocketFloat')  # Socket_2
s.default_value = 1.0; s.min_value = 0.0
ng.interface.new_socket(name="Material", in_out='INPUT', socket_type='NodeSocketMaterial')     # Socket_3
N, L = ng.nodes, ng.links
gi = N.new("NodeGroupInput"); go = N.new("NodeGroupOutput")
grid = N.new("GeometryNodeMeshGrid")
grid.inputs["Size X"].default_value = 1.0; grid.inputs["Size Y"].default_value = 1.0
grid.inputs["Vertices X"].default_value = 2; grid.inputs["Vertices Y"].default_value = 2
st = N.new("GeometryNodeStoreNamedAttribute"); st.data_type = 'FLOAT2'; st.domain = 'CORNER'
st.inputs["Name"].default_value = "splat_uv"
na_s = N.new("GeometryNodeInputNamedAttribute"); na_s.data_type = 'FLOAT_VECTOR'; na_s.inputs["Name"].default_value = "scale"
na_r = N.new("GeometryNodeInputNamedAttribute"); na_r.data_type = 'QUATERNION';   na_r.inputs["Name"].default_value = "rot"
vm = N.new("ShaderNodeVectorMath"); vm.operation = 'SCALE'
iop = N.new("GeometryNodeInstanceOnPoints")
real = N.new("GeometryNodeRealizeInstances")
sm = N.new("GeometryNodeSetMaterial")
L.new(grid.outputs["Mesh"], st.inputs["Geometry"]); L.new(grid.outputs["UV Map"], st.inputs["Value"])
L.new(gi.outputs["Geometry"], iop.inputs["Points"]); L.new(st.outputs["Geometry"], iop.inputs["Instance"])
L.new(na_r.outputs["Attribute"], iop.inputs["Rotation"])
L.new(na_s.outputs["Attribute"], vm.inputs[0]); L.new(gi.outputs["Splat Size"], vm.inputs["Scale"])
L.new(vm.outputs["Vector"], iop.inputs["Scale"])
L.new(iop.outputs["Instances"], real.inputs["Geometry"]); L.new(real.outputs["Geometry"], sm.inputs["Geometry"])
L.new(gi.outputs["Material"], sm.inputs["Material"]); L.new(sm.outputs["Geometry"], go.inputs["Geometry"])
```

### 5.2 Node identifiers and socket names used (5.2, enabled sockets only; name = identifier unless shown)

| Node (`bl_idname`) | Inputs | Outputs | Properties |
|---|---|---|---|
| `NodeGroupInput` / `NodeGroupOutput` | – / `Geometry` (`Socket_1`) | `Geometry` (`Socket_0`), `Splat Size` (`Socket_2`), `Material` (`Socket_3`) | |
| `GeometryNodeMeshGrid` | `Size X`, `Size Y` (FloatDistance), `Vertices X`, `Vertices Y` (Int) | `Mesh`, `UV Map` (Vector) | |
| `GeometryNodeStoreNamedAttribute` | `Geometry`, `Selection`, `Name`, `Value` | `Geometry` | `data_type` (14 types as §4.1), `domain` (`POINT,EDGE,FACE,CORNER,CURVE,INSTANCE,LAYER`) |
| `GeometryNodeInputNamedAttribute` | `Name` | `Attribute` (type follows `data_type`: Rotation for QUATERNION), `Exists` | `data_type` |
| `ShaderNodeVectorMath` (in GN) | `Vector`, `Scale` (op SCALE); `Vector`, `Vector_001` (SUBTRACT/DISTANCE) | `Vector` or `Value` (DOT_PRODUCT, DISTANCE, LENGTH) | `operation`: ADD SUBTRACT MULTIPLY DIVIDE MULTIPLY_ADD CROSS_PRODUCT PROJECT REFLECT REFRACT FACEFORWARD DOT_PRODUCT DISTANCE LENGTH SCALE NORMALIZE ABSOLUTE POWER SIGN MINIMUM MAXIMUM ROUND FLOOR CEIL FRACTION MODULO WRAP SNAP SINE COSINE TANGENT |
| `GeometryNodeInstanceOnPoints` | `Points`, `Selection`, `Instance`, `Pick Instance`, `Instance Index`, `Rotation` (Rotation socket), `Scale` (VectorXYZ) | `Instances` | |
| `GeometryNodeRealizeInstances` | `Geometry`, `Selection`, `Realize All`, `Depth` | `Geometry` | |
| `GeometryNodeSetMaterial` | `Geometry`, `Selection`, `Material` | `Geometry` | |
| `GeometryNodeSortElements` | `Geometry`, `Selection`, `Group ID`, **`Sort Weight`** | `Geometry` | `domain`: POINT EDGE FACE CURVE INSTANCE |
| `GeometryNodeObjectInfo` | `Object`, `As Instance` | `Transform`, `Location`, `Rotation`, `Scale`, `Geometry` | `transform_space`: ORIGINAL, RELATIVE |
| `GeometryNodeInputPosition` | – | `Position` | |
| `FunctionNodeAlignRotationToVector` | `Rotation`, `Factor`, `Vector` | `Rotation` | `axis`: X Y Z; `pivot_axis`: AUTO X Y Z |
| `FunctionNodeRotateRotation` | `Rotation`, `Rotate By` | `Rotation` | `rotation_space`: GLOBAL, LOCAL |
| `FunctionNodeQuaternionToRotation` | `W`, `X`, `Y`, `Z` | `Rotation` | |
| `FunctionNodeRotationToQuaternion` | `Rotation` | `W`, `X`, `Y`, `Z` | |
| `FunctionNodeEulerToRotation` | `Euler` | `Rotation` | |
| `FunctionNodeAxesToRotation` | `Primary Axis`, `Secondary Axis` | `Rotation` | `primary_axis`, `secondary_axis`: X Y Z |
| `GeometryNodeMeshToPoints` | `Mesh`, `Selection`, `Position`, `Radius` | `Points` | `mode`: VERTICES EDGES FACES CORNERS |
| `GeometryNodePointsToVertices` | `Points`, `Selection` | `Mesh` | |
| `GeometryNodeSetPointRadius` | `Points`, `Selection`, `Radius` | `Points` | |
| `GeometryNodeMergeByDistance` | `Geometry`, `Selection`, **`Mode` (menu socket: `'All'`, `'Connected'`)**, `Distance` | `Geometry` | (no `mode` property any more) |
| `GeometryNodeDistributePointsOnFaces` | `Mesh`, `Selection`, `Density`, `Seed` | `Points`, `Normal`, `Rotation` | `distribute_method`: RANDOM POISSON |
| `GeometryNodeImageTexture` | `Image`, `Vector`, `Frame` | `Color`, `Alpha` | `interpolation`: Linear Closest Cubic; `extension`: REPEAT EXTEND CLIP MIRROR |
| `GeometryNodeCameraInfo` | `Camera` | `Projection Matrix`, `Focal Length`, `Sensor`, `Shift`, `Clip Start`, `Clip End`, `Focus Distance`, `Is Orthographic`, `Orthographic Scale` | |
| `GeometryNodeInputActiveCamera` | – | `Active Camera` | |
| `GeometryNodeRaycast` | `Target Geometry`, `Attribute`, `Interpolation`, `Source Position`, `Ray Direction`, `Ray Length` | `Is Hit`, `Hit Position`, `Hit Normal`, `Hit Distance`, `Attribute` | `data_type` |
| `GeometryNodeSwitch` / `GeometryNodeMenuSwitch` | `Switch`,`False`,`True` / `Menu`,`A`,`B` | `Output` | `input_type` / `data_type` (incl. ROTATION, MATRIX, BUNDLE, CLOSURE, ...) |

Menu sockets take the item **name** string: `node.inputs["Mode"].default_value = 'Connected'`
(`'CONNECTED'` raises `TypeError ... not found in ('All', 'Connected')`). Same pattern for the compositor
Glare node (§9.6). Socket lookups by identifier work, e.g. `outputs["Fac"]` although the UI shows "Factor".

### 5.3 Setting modifier inputs in 5.2 (changed API)

```python
mod = ob.modifiers.new("ChimeraSplats", 'NODES'); mod.node_group = ng
ident = {it.name: it.identifier for it in ng.interface.items_tree
         if it.item_type == 'SOCKET' and it.in_out == 'INPUT'}      # {'Geometry':'Socket_0','Splat Size':'Socket_2','Material':'Socket_3'}
getattr(mod.properties.inputs, ident["Splat Size"]).value = 1.0
getattr(mod.properties.inputs, ident["Material"]).value = mat       # pointer sockets: datablock or None
sock = getattr(mod.properties.inputs, ident["Offset"])              # (vector socket of a test group with Set Position)
sock.type = 'ATTRIBUTE'; sock.attribute_name = "myoffs"              # enum: 'VALUE', 'ATTRIBUTE' (fields only)
sock.keyframe_insert("value", frame=1)                               # F-curve data path:
# 'modifiers["GN"].properties.inputs.Socket_2.value'
```

* `mod["Socket_2"]`, `mod.keys()`, `mod.properties["Socket_2"]` all raise
  `TypeError: ... id properties not supported for this type`.
* `mod.properties` is `GeometryNodesModifierInterface` (`inputs`, `outputs`, `panels`);
  `mod.properties.inputs` is `GeometryNodesInterfaceInputs` with one RNA pointer per socket identifier.
  Each item has `value`, `type`, `name`, and `attribute_name` for field-capable sockets
  (geometry sockets only have `name`, `type == 'FALLBACK'`).
* `NodesModifier` also has `bake_directory`, `bake_target`, `bakes`, `node_warnings`, `is_input_used()`,
  `is_input_visible()`.
* Verified effect: a Set Position offset socket set to `(0, 0, 5)` moved the cube's evaluated z range to 4..6.

### 5.4 Quaternion convention (verified)

QUATERNION attributes are `(w, x, y, z)` in `foreach_set("value", ...)`. A quaternion that rotates +Z onto a
normal `n`: `q = normalize(w = 1 + n.z, xyz = cross((0,0,1), n))` (use `(0,1,0,0)` when `n = -Z`). Instances
built from it have local +Z exactly equal to `n` (checked on 3 instances), and the instance scale equals
the `scale` attribute (`(0.12, 0.06, 1.0)`).

Implicit conversion: a **FLOAT4** attribute read by Named Attribute (QUATERNION) works; a **FLOAT_COLOR**
attribute does **not** (all splats got identity rotation). glTF import brings any VEC4 float attribute in as
FLOAT_COLOR (§6.6), so convert after import:

```python
v = np.empty(len(a.data) * 4, np.float32); a.data.foreach_get("color", v)
geom.attributes.remove(a); b = geom.attributes.new(name, 'QUATERNION', 'POINT'); b.data.foreach_set("value", v)
```

### 5.5 Gaussian splat material (verified)

Formula (quad = 1x1 Grid scaled by the `scale` attribute, UV 0..1 across the quad, edge at 3 sigma):

```
d     = splat_uv - (0.5, 0.5)
alpha = clamp(opacity * exp(-18 * dot(d, d)), 0, 1)      # 18 = 1 / (2 * (1/6)^2); sigma_uv = 1/6
                                                         # edge: e^-4.5 = 0.011, corner: e^-9
surface = mix(Transparent BSDF, Emission(Col, 1.0), alpha)   # unlit, like 3DGS
```

So the GN `scale` attribute is the full quad size = 6 sigma per axis (= `6 * exp(scale_i)` for 3DGS data).

```python
def make_splat_material(name, render_method='BLENDED', attr_type='GEOMETRY'):
    # attr_type 'GEOMETRY' after Realize Instances; 'INSTANCER' when the instances are NOT realized
    mat = bpy.data.materials.new(name); nt = mat.node_tree
    for nd in list(nt.nodes): nt.nodes.remove(nd)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    uv  = nt.nodes.new("ShaderNodeAttribute"); uv.attribute_type = 'GEOMETRY'; uv.attribute_name = "splat_uv"
    col = nt.nodes.new("ShaderNodeAttribute"); col.attribute_type = attr_type; col.attribute_name = "Col"
    opa = nt.nodes.new("ShaderNodeAttribute"); opa.attribute_type = attr_type; opa.attribute_name = "opacity"
    sub = nt.nodes.new("ShaderNodeVectorMath"); sub.operation = 'SUBTRACT'; sub.inputs[1].default_value = (0.5, 0.5, 0.0)
    dot = nt.nodes.new("ShaderNodeVectorMath"); dot.operation = 'DOT_PRODUCT'
    k   = nt.nodes.new("ShaderNodeMath"); k.operation = 'MULTIPLY'; k.inputs[1].default_value = -18.0
    ex  = nt.nodes.new("ShaderNodeMath"); ex.operation = 'EXPONENT'
    mo  = nt.nodes.new("ShaderNodeMath"); mo.operation = 'MULTIPLY'; mo.use_clamp = True
    em  = nt.nodes.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = 1.0
    tr  = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    l = nt.links
    l.new(uv.outputs["Vector"], sub.inputs[0]); l.new(sub.outputs["Vector"], dot.inputs[0]); l.new(sub.outputs["Vector"], dot.inputs[1])
    l.new(dot.outputs["Value"], k.inputs[0]); l.new(k.outputs["Value"], ex.inputs[0])
    l.new(ex.outputs["Value"], mo.inputs[0]); l.new(opa.outputs["Fac"], mo.inputs[1])
    l.new(col.outputs["Color"], em.inputs["Color"])
    l.new(mo.outputs["Value"], mix.inputs["Fac"]); l.new(tr.outputs["BSDF"], mix.inputs[1]); l.new(em.outputs["Emission"], mix.inputs[2])
    l.new(mix.outputs["Shader"], out.inputs["Surface"])
    mat.surface_render_method = render_method      # 'DITHERED' (default) | 'BLENDED'
    mat.use_transparency_overlap = True
    mat.use_backface_culling = False
    return mat
```

Shader socket names: `ShaderNodeOutputMaterial` in: Surface, Volume, Displacement, Thickness;
`ShaderNodeMath` in `Value`, `Value_001` out `Value` (operations incl. `EXPONENT`, `MULTIPLY`, ... 40 ops);
`ShaderNodeVectorMath` in `Vector`, `Vector_001`; `ShaderNodeEmission` in Color, Strength out Emission;
`ShaderNodeBsdfTransparent` in Color out BSDF; `ShaderNodeMixShader` in `Fac` (UI "Factor"), `Shader`,
`Shader_001` out `Shader`.

Which attribute type works (renders checked):

| Geometry | `attribute_type` for `Col`/`opacity` | EEVEE | Cycles |
|---|---|---|---|
| Instances (not realized) | `'INSTANCER'` | OK | OK |
| Instances (not realized) | `'GEOMETRY'` | black (attribute not found) | black |
| Realized | `'GEOMETRY'` | OK (same image as instancer) | OK |

The close-up render (`renders/splats_closeup_eevee.png`) shows soft elliptical blobs with the right
anisotropy and rotation.

### 5.6 EEVEE / Cycles settings and the sorted-blend recipe

Material (EEVEE) properties in 5.2: `surface_render_method` (`'DITHERED'` default, `'BLENDED'`),
`use_transparency_overlap` (default True), `use_backface_culling`, `use_backface_culling_shadow`,
`use_transparent_shadow`, `alpha_threshold` (0.5), `use_raytrace_refraction`, `thickness_mode`
(`SPHERE`/`SLAB`), `displacement_method`, `volume_intersection_method`, `max_vertex_displacement`.
Deprecated (still present): `blend_method` (`OPAQUE, CLIP, HASHED, BLEND`), `show_transparent_back`,
`use_screen_refraction`, `use_sss_translucency`. Gone: `shadow_method`.

EEVEE scene settings (`scene.eevee`): `taa_render_samples` (default 64), `taa_samples`, `use_raytracing`
(False), `ray_tracing_method`, `ray_tracing_options`, `use_shadows` (True), `shadow_ray_count`,
`shadow_step_count`, `shadow_resolution_scale`, `shadow_pool_size`, `use_fast_gi` (True), `fast_gi_*`,
`volumetric_*`, `motion_blur_*`, `bokeh_*`, `use_overscan`, `clamp_surface_*`, `light_threshold`,
`gi_*`. (No `use_bloom`, `use_ssr`, `use_gtao`: bloom is now a compositor Glare node, §9.6.)

Cycles (`scene.cycles`): `samples` (default 4096), `device` (`'CPU'` default / `'GPU'`), `use_denoising`
(True), `denoiser` (`OPENIMAGEDENOISE`), `use_adaptive_sampling`, `adaptive_threshold` (0.01),
**`transparent_max_bounces` (default 8: raise to 64+ for overlapping splats)**, `max_bounces` (12),
`use_light_tree`, `*_bounces`.

Quality test: 20,000 overlapping splats (size 0.09, opacity 0.6) in a 1.2 m cube, 128x128, RMSE against
Cycles CPU 256 spp (`transparent_max_bounces = 1024`, 0.69 s):

| EEVEE variant (realized geometry) | samples | time | RMSE |
|---|---|---|---|
| DITHERED | 16 | 0.18 s | 0.0268 |
| DITHERED | 128 | 0.60 s | 0.0126 |
| BLENDED, unsorted | 1 | 0.27 s | 0.0642 (wrong order) |
| **BLENDED, sorted back-to-front** | **1** | **0.04 s** | **0.0128** |
| BLENDED, sorted back-to-front | 16 | 0.13 s | 0.0086 |

Sort recipe (insert before Instance on Points; keep Realize Instances so face order = draw order):

```python
sort = N.new("GeometryNodeSortElements"); sort.domain = 'POINT'
posn = N.new("GeometryNodeInputPosition")
cami = N.new("GeometryNodeObjectInfo"); cami.transform_space = 'ORIGINAL'; cami.inputs["Object"].default_value = cam
dist = N.new("ShaderNodeVectorMath"); dist.operation = 'DISTANCE'
neg  = N.new("ShaderNodeMath"); neg.operation = 'MULTIPLY'; neg.inputs[1].default_value = -1.0
L.new(posn.outputs["Position"], dist.inputs[0]); L.new(cami.outputs["Location"], dist.inputs[1])
L.new(dist.outputs["Value"], neg.inputs[0]); L.new(neg.outputs["Value"], sort.inputs["Sort Weight"])
L.new(gi.outputs["Geometry"], sort.inputs["Geometry"]); L.new(sort.outputs["Geometry"], iop.inputs["Points"])
```

Object Info on the camera makes the modifier depend on the camera transform, so the order should be
recomputed on every frame of a camera animation (expected depsgraph behaviour; **not verified** with an
animated camera, and the per-frame sort was not timed at 1 M points).

### 5.7 Camera-facing billboards (verified)

`Object Info(camera).Location - Position` -> `Align Rotation to Vector(axis='Z').Vector` ->
`Instance on Points.Rotation` gives quads whose +Z points at the camera (3 instances checked: z-axis equals
direction to camera to 3 decimals). Combine with a per-splat spin through `FunctionNodeRotateRotation`
(`Rotation`, `Rotate By`) if needed.

### 5.8 Scale and performance (512x512, 8 samples, 1,000,000 points)

| Path | Time |
|---|---|
| Fill 5 attributes for 1 M points (numpy -> foreach_set) | 0.012 s |
| GN quads, **instances** (not realized), EEVEE, INSTANCER attrs | **6.29 s** |
| GN quads, **realized**, EEVEE | **0.45 s** |
| GN quads, realized, Cycles CPU | 1.82 s |
| Native POINTCLOUD (spheres, radius 0.004), EEVEE | 0.27 s |
| Native POINTCLOUD, Cycles CPU | 0.13 s |

Peak RSS of that whole Blender process: 5.3 GB. Realize the instances for EEVEE.

3DGS field conversion (standard formulas of the INRIA 3DGS reference code, not a Blender API; apply in numpy
after PLY import): `SH_C0 = 0.28209479177387814`; `rgb = clip(0.5 + SH_C0 * f_dc, 0, 1)`;
`opacity = 1 / (1 + exp(-opacity_logit))`; `sigma_i = exp(scale_i)`; rotation `(w, x, y, z) =
normalize(rot_0, rot_1, rot_2, rot_3)`.

---

## 6. glTF 2.0 (probe_gltf_obj.py; add-on `io_scene_gltf2`, `bl_info["version"] == (5, 2, 40)`)

### 6.1 Export options that matter (source: `$GLTF/__init__.py`, defaults verified via RNA)

```
bpy.ops.export_scene.gltf(filepath, export_format='GLB',   # dynamic enum (:139-157): 'GLB', 'GLTF_SEPARATE'
                                                         # ('GLTF_EMBEDDED' only if prefs.allow_embedded_format)
    use_selection=False, use_visible=False, use_renderable=False, use_active_collection=False, collection='',
    export_apply=False,                  # :679 apply modifiers (not armature)
    export_yup=True,                     # :673
    export_normals=True, export_texcoords=True, export_tangents=False,
    export_materials='EXPORT',           # :522 'EXPORT' | 'PLACEHOLDER' | 'VIEWPORT' | 'NONE'
    export_vertex_color='MATERIAL',      # :553 'MATERIAL' | 'ACTIVE' | 'NAME' | 'NONE'
    export_vertex_color_name='Color',    # :568 used with 'NAME'
    export_all_vertex_colors=True,       # :574
    export_active_vertex_color_when_no_material=True,   # :584
    export_attributes=False,             # :590 attributes whose name starts with "_" (or "KHR_")
    use_mesh_edges=False,                # :596 loose edges -> LINES
    use_mesh_vertices=False,             # :604 loose points -> POINTS  (also gates POINTCLOUD objects)
    export_draco_mesh_compression_enable=False,   # :462
    export_draco_mesh_compression_level=6,        # :468  0..10 (6 = max supported)
    export_draco_position_quantization=14,        # :476  0..30 bits (0 = off)
    export_draco_normal_quantization=10, export_draco_texcoord_quantization=12,
    export_draco_color_quantization=10, export_draco_generic_quantization=12,
    export_meshopt_compression_enable=False,      # :442
    export_meshopt_extension='EXT_meshopt_compression',   # :448 | 'KHR_meshopt_compression'
    export_gn_mesh=False,                # :436 "Geometry Nodes Instances (Experimental)"
    export_gpu_instances=False,          # EXT_mesh_gpu_instancing
    export_use_gltfpack=False, export_gltfpack_vp=14, export_gltfpack_vt=12, export_gltfpack_vn=8,
    export_gltfpack_vc=8, export_gltfpack_vpi='Integer', export_gltfpack_noq=True, export_gltfpack_si=1.0, ...
    export_animations=True, export_cameras=False, export_lights=False, export_extras=False,
    export_image_format='AUTO')          # 'AUTO' | 'JPEG' | 'WEBP' | 'NONE'
```

(110 operator properties in total; full dump in `$PROBE/ops_signatures.json`.)

* Draco and Meshopt need the bundled libraries `$GLTF/libbf_intern_draco_bridge.dylib` and
  `libbf_intern_meshopt_bridge.dylib` (both present).
* The gltfpack options are **post-processing with an external `gltfpack` binary** (path in add-on prefs
  `gltfpack_path_ui`, empty here); with `export_use_gltfpack=True` the export raised and left an empty
  `gltfpacked/` folder next to the file (blender/exp/export.py:426-490). So the exporter itself does **not**
  write `KHR_mesh_quantization`.
* Meshopt export (io/exp/meshopt.py) keeps float accessors and uses the EXPONENTIAL filter (12 bits) on
  POSITION/NORMAL/TANGENT/SCALE and the QUATERNION filter (8 bits) on ROTATION (:16-19, :186-195): lossy, no
  quantized types.
* Draco is applied only to TRIANGLES primitives (io/exp/draco.py:108-110): points stay uncompressed, silently.
* Enabling Draco and Meshopt together writes both extensions as required (115,328 bytes, no gain); the code
  has `# TODO: Make sure we can't enable both` (:1683).

### 6.2 Measured export results (81,920-triangle icosphere, 40,962 verts, FLOAT_COLOR `Col` on POINT)

| Export | Size | Primitive attributes |
|---|---|---|
| defaults + `use_selection=True` (material uses `Col`) | 11,797,736 B | POSITION f32, NORMAL f32, TEXCOORD_0 f32, **COLOR_0 VEC3 f32**; 245,760 verts (flat normals + UV split) |
| `export_vertex_color='ACTIVE', export_attributes=True, export_texcoords=False` | 13,763,980 B | `_OPACITY` SCALAR f32, `_ROT` VEC4 f32, POSITION, NORMAL, **COLOR_0 VEC4 u16 normalized** |
| `ACTIVE`, no normals/UVs/materials | 1,311,600 B | POSITION f32, COLOR_0 VEC4 u16 norm; 40,962 verts |
| + Draco (level 6, pos 14 bit, colour 8 bit) | **115,200 B** | `KHR_draco_mesh_compression` used + required |
| + Meshopt `EXT_meshopt_compression` | 656,992 B | used + required |
| + Meshopt `KHR_meshopt_compression` | 637,872 B | used + required |
| PLY binary (pos + rgba uchar + faces) | 1,720,656 B | |
| OBJ (v + rgb, f) | 3,681,302 B | |

Draco log line: `DracoEncoder | Encoded 40962 vertices, 245760 indices, raw size: 1310760, encoded size: 114345, compression ratio: 11.46`.

* `export_vertex_color='MATERIAL'` exported COLOR_0 as VEC3 float (no alpha); `'ACTIVE'` exports VEC4
  unsigned-short normalized.
* Custom mesh attributes are written **upper-cased**: `_opacity` -> `_OPACITY`, `_rot` -> `_ROT`
  (blender/exp/primitive_extract.py:219 `keep_attribute.attr_name.upper()`). Attributes without `_` (e.g.
  `noexport`) are skipped (:182). QUATERNION is written as VEC4 float.

### 6.3 Points (vertices-only mesh, 50,000 verts, `Col` + `_opacity` + `_scale`)

| Export | Result |
|---|---|
| `use_mesh_vertices=False` (default) | **0 primitives** (176-byte GLB, one empty node) |
| `use_mesh_vertices=True, export_vertex_color='ACTIVE', export_attributes=True, export_materials='NONE'` | `mode 0` (POINTS): `POSITION` f32, `COLOR_0` VEC4 u16 norm, `_OPACITY` f32, `_SCALE` VEC3 f32; 1,801,060 B |
| same + Meshopt | 770,460 B |
| same + Draco | 1,801,060 B (Draco skipped for points) |
| PLY (xyz f32 + rgba u8) | 800,245 B |

Grid-like 199,809-point cloud, position + colour only:
GLB 3,996,872 B; **Meshopt GLB 2,038,068 B**; PLY binary 3,197,190 B; OBJ 10,289,535 B;
**PLY + zlib level 9: 1,247,265 B** (zstandard 0.25 is bundled in Blender's Python as well).

### 6.4 POINTCLOUD objects (blender/exp/pointcloud.py, new in this exporter)

* Exported only when `use_mesh_vertices=True` (`export_settings['gltf_loose_points']`).
* Writes one POINTS primitive: `POSITION`, `_RADIUS` (from `radius`) and every POINT attribute whose name
  starts with `_` **with its case kept** (`_color` stays `_color`). A `Col` attribute is **not** exported
  (no COLOR_0 for point clouds).
* **Bug:** without a `radius` attribute the export fails:
  `KeyError: 'bpy_prop_collection[key]: key "radius" not found'` at pointcloud.py:32
  (`blender_pointcloud.attributes['radius']`). Add `radius` before exporting.
* Verified: with `radius`: 32,876 B for 1000 points, attributes `_color` VEC4 f32, POSITION, `_RADIUS`.

### 6.5 Import options

```
bpy.ops.import_scene.gltf(filepath, files=[...], loglevel=0, import_pack_images=True,
    merge_vertices=False,                 # :1930
    import_shading='NORMALS',             # :1942 'NORMALS' | 'FLAT' | 'SMOOTH'
    bone_heuristic='BLENDER', guess_original_bind_pose=True, import_webp_texture=False,
    import_unused_materials=False, import_select_created_objects=True, import_scene_extras=True,
    import_scene_as_collection=True, import_merge_material_slots=True,
    import_point_as_pointcloud=False,     # :2032 mesh with only POINTS primitives -> POINTCLOUD object
    export_import_convert_lighting_mode='SPEC')
```

### 6.6 What import brings back (verified)

| Input | Result |
|---|---|
| Triangles with COLOR_0 + `_OPACITY` + `_ROT` | MESH; `Color` (CORNER, **BYTE_COLOR**); `_OPACITY` (POINT, FLOAT); **`_ROT` (POINT, FLOAT_COLOR, also listed as a colour attribute)**; `custom_normal` (CORNER, INT16_2D), `sharp_edge`, `sharp_face`, `material_index` |
| Draco GLB / Meshopt GLB | decoded fine (`DracoDecoder | Decoded 40962 vertices, 245760 indices`); 0.03 s |
| POINTS, default | MESH with 50,000 verts, 0 edges/faces; `Color` (**POINT**, BYTE_COLOR), `_OPACITY`, `_SCALE` (FLOAT_VECTOR) |
| POINTS, `import_point_as_pointcloud=True` | POINTCLOUD; `position`, `_OPACITY`, `_SCALE` **only: COLOR_0 is dropped** (blender/imp/mesh.py:79-160 reads only POSITION and names starting `_`/`KHR_`, :116) |
| POINTCLOUD export re-imported as pointcloud | `position`, `_color` FLOAT_COLOR, `_RADIUS` FLOAT (radius not mapped back to `radius`) |

Custom attribute type mapping on import (blender/com/conversion.py:160-185): SCALAR f32 -> FLOAT,
SCALAR u8 -> INT, VEC2 f32 -> FLOAT2, VEC3 f32 -> FLOAT_VECTOR, VEC4 f32 -> FLOAT_COLOR, VEC4 u8/u16 ->
BYTE_COLOR, MAT4 f32 -> FLOAT4X4; anything else (e.g. i16 scalars) is skipped. Names are kept as written.

Supported/declared extensions on import (io/imp/gltf2_io_gltf.py:41-63): KHR_materials_pbrSpecularGlossiness,
KHR_lights_punctual, KHR_materials_unlit, KHR_texture_transform, KHR_materials_clearcoat,
**KHR_mesh_quantization**, **EXT_meshopt_compression**, **KHR_meshopt_compression**, EXT_mesh_gpu_instancing,
KHR_draco_mesh_compression, KHR_materials_variants, KHR_materials_emissive_strength,
KHR_materials_transmission, KHR_materials_specular, KHR_materials_sheen, KHR_materials_ior,
KHR_animation_pointer, KHR_materials_volume, EXT_texture_webp, KHR_materials_anisotropy,
KHR_materials_dispersion, KHR_materials_iridescence. A file whose `extensionsRequired` lists anything else
fails: `ImportError("Extension %s is not available on this addon version")` (:93-101).

* Meshopt decode: `BinaryData.get_buffer_view` routes bufferViews with `EXT_`/`KHR_meshopt_compression` to
  `MeshoptDecoder` (io/imp/gltf2_io_binary.py:51-55).
* Normalized integer accessors are divided by 127 / 255 / 32767 / 65535 (:207-217).
* **KHR_mesh_quantization verified** with a hand-made GLB (`assets/quantized_khr.glb`): POSITION VEC3 int16
  normalized (byteStride 8), COLOR_0 VEC4 uint8 normalized, node scale 2, extension in used+required. Import
  OK: local vertices `(-1,0,-1), (1,0,-1), (0,0,1)` (glTF Y-up converted to Blender Z-up: `(x, y, z)` ->
  `(x, -z, y)`), object scale `(2, 2, 2)`, colours `Color` CORNER BYTE_COLOR `(1,0,0,1) (0,1,0,1) (0,0,1,1)`.
* glTF import changes coordinates in the data (no object rotation), unlike OBJ.

---

## 7. OBJ (probe_gltf_obj.py)

```
bpy.ops.wm.obj_export(filepath, export_animation=False, start_frame, end_frame,
    forward_axis='NEGATIVE_Z', up_axis='Y', global_scale=1.0, apply_modifiers=True, apply_transform=True,
    export_eval_mode='DAG_EVAL_VIEWPORT',   # | 'DAG_EVAL_RENDER'
    export_selected_objects=False, export_uv=True, export_normals=True, export_colors=False,
    export_materials=True, export_pbr_extensions=False,
    path_mode='AUTO',                        # 'AUTO','ABSOLUTE','RELATIVE','MATCH','STRIP','COPY'
    export_triangulated_mesh=False, export_curves_as_nurbs=False, export_object_groups=False,
    export_material_groups=False, export_vertex_groups=False, export_smooth_groups=False, smooth_group_bitflags=False)
bpy.ops.wm.obj_import(filepath, directory, files, global_scale=1.0, clamp_size=0.0,
    forward_axis='NEGATIVE_Z', up_axis='Y', use_split_objects=True, use_split_groups=False,
    import_vertex_groups=False, validate_meshes=True, close_spline_loops=True, collection_separator='',
    mtl_name_collision_mode='MAKE_UNIQUE')   # | 'REFERENCE_EXISTING'
```

Verified (bevelled, rotated, scaled cube with BYTE_COLOR `Col = (1, 0.5, 0, 1)`):

* `export_colors=True` writes colours on the vertex line, sRGB-encoded, 4 decimals:
  `v -0.920306 -0.810677 1.672076 1.0000 0.7372 0.0000`. Header lines: `# Blender 5.2.2 LTS`,
  `# www.blender.org`, `mtllib cube.mtl`, `o Cube`. `apply_modifiers=True` baked the bevel (24 v, 26 f).
  A `cube.mtl` is written when `export_materials=True`.
* Import: object `Cube`, colour attribute **`Color` (POINT, FLOAT_COLOR)** = `(1.0, 0.5028, 0.0, 1.0)`
  (linear, round trip OK), plus `UVMap`, `custom_normal` (CORNER, INT16_2D), `sharp_edge`, `sharp_face`,
  `material_index`. **`rotation_euler == (1.5708, 0, 0)`**: the axis conversion is put on the object.
  Run `bpy.ops.object.transform_apply(rotation=True)` if clean transforms are needed.
* A vertices-only mesh (100 verts + colours) survives an OBJ round trip (100 verts, 0 faces, `Color`).

---

## 8. Mesh editing, shading, 3D text (probe_mesh_text_anim.py)

### 8.1 Decimate modifier

```python
mod = ob.modifiers.new("Decimate", 'DECIMATE')
mod.decimate_type = 'COLLAPSE'   # 'COLLAPSE' | 'UNSUBDIV' | 'DISSOLVE' (planar)
mod.ratio = 0.25                 # COLLAPSE
mod.use_collapse_triangulate = True
mod.use_symmetry = False; mod.symmetry_axis = 'X'          # 'X','Y','Z'
mod.vertex_group = ""; mod.invert_vertex_group = False; mod.vertex_group_factor = 1.0
mod.iterations = 0               # UNSUBDIV
mod.angle_limit = 0.0872664600610733   # DISSOLVE (radians, default 5 deg)
mod.use_dissolve_boundaries = False
mod.delimit = {'NORMAL'}         # set of 'NORMAL','MATERIAL','SEAM','SHARP','UV' (default empty set)
mod.face_count                   # read-only, filled after evaluation
bpy.context.view_layer.objects.active = ob
bpy.ops.object.modifier_apply(modifier="Decimate")         # hidden args: report, single_user, all_keyframes, use_selected_objects
```

Results: UV sphere 64x32 (1986 v / 2048 f) COLLAPSE 0.25 + triangulate -> 498 v / 992 f (`face_count`
992), colour attribute kept. DISSOLVE 5 deg with delimit NORMAL on a 384-face subdivided cube -> 8 v / 6 f.
UNSUBDIV `iterations=2` on a 2x simple-subdivided cube (96 f) -> 26 v / 24 f (one level removed).
Operator-free apply (no context needed):

```python
dg = bpy.context.evaluated_depsgraph_get()
new = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
old = ob.data; ob.modifiers.clear(); ob.data = new; bpy.data.meshes.remove(old)
```

(ratio 0.1 on the 64x32 sphere -> 200 v / 381 f). Point clouds have no faces; thin them with GN Merge by
Distance (§4.2) or numpy.

### 8.2 Edit-mode operators (work headless)

```python
bpy.context.view_layer.objects.active = ob
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.mesh.remove_doubles(threshold=0.0001, use_centroid=True, use_unselected=False, use_sharp_edge_from_normals=False)  # "Merge by Distance"
bpy.ops.mesh.normals_make_consistent(inside=False)           # recalc normals outside
bpy.ops.mesh.quads_convert_to_tris(quad_method='BEAUTY', ngon_method='BEAUTY')
bpy.ops.mesh.decimate(ratio=0.5)                              # also: use_vertex_group, vertex_group_factor, invert_vertex_group, use_symmetry, symmetry_axis
bpy.ops.mesh.dissolve_limited(angle_limit=0.0872664600610733, use_dissolve_boundaries=False, delimit={'NORMAL'})
bpy.ops.object.mode_set(mode='OBJECT')
```

Two coincident joined cubes (16 v / 12 f) -> remove_doubles reported `Removed 8 vertices` (duplicate faces
merged too) -> 8 v / 18 e / 12 tris after triangulation. Other operator signatures (verified RNA):
`mesh.delete_loose(use_verts=True, use_edges=True, use_faces=False)`, `mesh.fill_holes(sides=4)`,
`mesh.dissolve_degenerate(threshold=1e-4)`, `mesh.separate(type='SELECTED'|'MATERIAL'|'LOOSE')`,
`mesh.subdivide(number_cuts=1, smoothness=0.0, ...)`, `mesh.flip_normals(only_clnors=False)`,
`mesh.symmetrize(direction='NEGATIVE_X', threshold=1e-4)`, `mesh.vertices_smooth(factor=0.0, repeat=1, xaxis/yaxis/zaxis=True)`,
`mesh.bevel(offset_type='OFFSET', offset=0.0, segments=1, affect='EDGES', ...)`,
`mesh.inset(thickness=0.0, depth=0.0, use_even_offset=True, ...)`, `mesh.delete(type='VERT'|'EDGE'|'FACE'|'EDGE_FACE'|'ONLY_FACE')`.
Enum spelling differs between tools: operator/modifier triangulation uses
`'BEAUTY','FIXED','FIXED_ALTERNATE','SHORTEST_DIAGONAL','LONGEST_DIAGONAL'` and `'BEAUTY','CLIP'`.

### 8.3 bmesh equivalents (no context, preferred for scripts)

```python
bm = bmesh.new(); bm.from_mesh(me)
bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-4)          # also use_connected=False
bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method='BEAUTY', ngon_method='BEAUTY')
#   quad_method: 'BEAUTY','FIXED','ALTERNATE','SHORT_EDGE','LONG_EDGE'; ngon_method: 'BEAUTY','EAR_CLIP'  (all verified)
bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(5), use_dissolve_boundaries=False,
                         verts=bm.verts[:], edges=bm.edges[:], delimit={'NORMAL'})
bm.to_mesh(me); bm.free(); me.update()
```

Duplicated icosphere: remove_doubles 324 -> 162 verts and 640 -> 320 faces; after recalc all 320 faces point
outward (10 faces had been flipped).
Modifier alternatives: `WELD` (`merge_threshold` 0.001, `mode` `'ALL'|'CONNECTED'`) merged a doubled cube to
8 v / 6 f; `TRIANGULATE` (`quad_method`, `ngon_method` as the operator, `min_vertices` 4,
`keep_custom_normals` False).

### 8.4 Smooth shading in 5.2

* `Mesh` has **no** `use_auto_smooth`, `auto_smooth_angle`, `calc_normals_split`.
* `me.shade_smooth()` -> `normals_domain == 'POINT'`; `me.shade_flat()` -> `'FACE'`;
  `me.set_sharp_from_angle(angle=math.radians(30))` -> adds `sharp_edge`, `normals_domain == 'CORNER'`.
* `bpy.ops.object.shade_smooth(keep_sharp_edges=True)`, `bpy.ops.object.shade_flat(keep_sharp_edges=True)`,
  `bpy.ops.object.shade_smooth_by_angle(angle=0.5236, keep_sharp_edges=True)`.
* `bpy.ops.object.shade_auto_smooth(use_auto_smooth=True, angle=0.5236)` works headless and adds a NODES
  modifier **"Smooth by Angle"** (node group "Smooth by Angle", inputs `Mesh` `Input_0`, `Angle` `Input_1`,
  `Ignore Sharpness` `Socket_1`; output `Mesh` `Output_2`).
* Normals: `me.corner_normals[i].vector`, `me.vertex_normals`, `me.polygon_normals`, `me.normals_domain`.

### 8.5 3D text

```python
cu = bpy.data.curves.new("ChimeraText", type='FONT')
cu.body = "CHIMERA 3D"
cu.extrude = 0.08; cu.bevel_depth = 0.01; cu.bevel_resolution = 2
cu.align_x = 'CENTER'; cu.align_y = 'CENTER'; cu.size = 1.0; cu.resolution_u = 6
cu.font = bpy.data.fonts.load("/System/Library/Fonts/Supplemental/Arial Bold.ttf", check_existing=True)
ob = bpy.data.objects.new("ChimeraText", cu); bpy.context.scene.collection.objects.link(ob)   # ob.type == 'FONT'
dg = bpy.context.evaluated_depsgraph_get()
me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))      # text -> mesh without operators
```

* Defaults: `size` 1.0, `extrude` 0.0, `bevel_depth` 0.0, `bevel_resolution` 4, `offset` 0.0,
  `resolution_u` 12, `space_character/space_word/space_line` 1.0, `align_x` `'LEFT'`, `align_y`
  `'TOP_BASELINE'`, `shear` 0.0, `fill_mode` `'BOTH'`, `offset_x/offset_y` 0.0, `bevel_mode` `'ROUND'`.
  `align_x`: LEFT CENTER RIGHT JUSTIFY FLUSH; `align_y`: TOP TOP_BASELINE CENTER BOTTOM_BASELINE BOTTOM;
  `fill_mode` on a FONT curve accepts `'NONE','BACK','FRONT','BOTH'` (assignment tested; the static RNA
  list shows the 3D-curve items FULL/BACK/FRONT/HALF, which a FONT curve rejects).
* Built-in font: `cu.font.name == 'Bfont Regular'`, `filepath == '<builtin>'`. Loaded OK: Arial Bold.ttf,
  Arial.ttf (`Supplemental/`), `Helvetica.ttc` (`Helvetica Regular`), `Avenir Next.ttc` (`Avenir Next Bold`:
  a `.ttc` loads one face).
* "CHIMERA 3D" with the settings above: built-in font -> 2610 v / 2325 f, dimensions `(5.69, 0.72, 0.18)`;
  Avenir Next Bold via `bpy.ops.object.convert(target='MESH')` -> 6440 v / 5772 f (object type becomes MESH).
* `bpy.ops.object.text_add(radius=1.0, align='WORLD', location=(0,0,2))` works headless (object `Text`, type
  FONT, then set `ob.data.body`).

### 8.6 Primitives, lights, transforms (RNA signatures)

`mesh.primitive_cube_add(size=2.0, calc_uvs=True, align='WORLD', location, rotation)`,
`primitive_uv_sphere_add(segments=32, ring_count=16, radius=1.0, ...)`,
`primitive_ico_sphere_add(subdivisions, radius)` (subdivisions 7 = 81,920 faces),
`primitive_cylinder_add(vertices=32, radius=1.0, depth=2.0, end_fill_type='NGON'|'NOTHING'|'TRIFAN')`,
`primitive_cone_add`, `primitive_torus_add(major_segments=48, minor_segments=12, major_radius=1.0, minor_radius=0.25, ...)`,
`primitive_plane_add(size=2.0)`, `primitive_circle_add`, `primitive_grid_add`, `primitive_monkey_add`;
`object.light_add(type='POINT'|'SUN'|'SPOT'|'AREA', radius=1.0, ...)`, `object.camera_add(location, rotation)`,
`object.empty_add(type='PLAIN_AXES'|'ARROWS'|'SINGLE_ARROW'|'CIRCLE'|'CUBE'|'SPHERE'|'CONE'|'IMAGE')`,
`object.transform_apply(location=True, rotation=True, scale=True, properties=True, corrective_flip_normals=True)`,
`object.origin_set(type='GEOMETRY_ORIGIN'|'ORIGIN_GEOMETRY'|'ORIGIN_CURSOR'|'ORIGIN_CENTER_OF_MASS'|'ORIGIN_CENTER_OF_VOLUME', center='MEDIAN'|'BOUNDS')`,
`object.join()`, `object.duplicate(linked=False)`, `object.delete()`,
`geometry.color_attribute_add(name, domain='POINT'|'CORNER', data_type='FLOAT_COLOR'|'BYTE_COLOR', color=(0,0,0,1))`,
`geometry.attribute_add(name, domain, data_type)`.

Fast mesh building (512x512 depth grid, 262,144 v / 261,121 quads + UVs: **0.082 s**, `validate()` found
nothing to fix):

```python
me.vertices.add(len(verts)); me.vertices.foreach_set("co", verts.ravel())
me.loops.add(quads.size);    me.loops.foreach_set("vertex_index", quads.ravel().astype(np.int32))
me.polygons.add(len(quads)); me.polygons.foreach_set("loop_start", np.arange(len(quads), dtype=np.int32) * 4)
me.update(calc_edges=True)
uv = me.uv_layers.new(name="UVMap"); uv.uv.foreach_set("vector", uvs_per_corner.ravel())
```

(`from_pydata` on a 256x256 grid: 0.041 s.) `bpy.data.images.new(...)` 2048x2048 `pixels.foreach_get`: 0.001 s.

---

## 9. Other verified 5.2 APIs (camera animation, lights, output, audio, compositor)

### 9.1 Layered actions (camera keys)

```python
cam.keyframe_insert(data_path="location", frame=f)       # still works; creates action "CamAction", slot "OBCam"
ad = cam.animation_data; act = ad.action
hasattr(act, "fcurves")                                  # False in 5.2
act.is_action_layered                                    # True; len(act.layers) == 1, len(act.slots) == 1
from bpy_extras.anim_utils import action_get_channelbag_for_slot, action_ensure_channelbag_for_slot
cb = action_get_channelbag_for_slot(act, ad.action_slot) # ActionChannelbag: fcurves, groups, slot, slot_handle
# writing F-curves directly (no keyframe_insert):
ad2 = obj.animation_data_create()
act2 = bpy.data.actions.new("ShakeAction"); ad2.action = act2
slot = act2.slots.new(id_type='OBJECT', name=obj.name); ad2.action_slot = slot
fc = action_ensure_channelbag_for_slot(act2, slot).fcurves.new("rotation_euler", index=2)
fc.keyframe_points.add(2); fc.keyframe_points.foreach_set("co", np.array([1, 0, 48, math.pi], np.float32))
fc.keyframe_points.foreach_set("interpolation", np.array([1, 1], np.int32))   # enum index 1 == 'LINEAR'
fc.update()
fc.keyframe_points.insert(frame=12, value=1.0, options={'FAST'})
nz = fc.modifiers.new('NOISE')    # scale 1.0, strength 1.0, phase 1.0, offset 0.0, depth 0, lacunarity 2.0, roughness 0.5,
                                  # blend_type 'REPLACE', use_restricted_range, frame_start/end, blend_in/out, influence, use_legacy_noise False
```

Helper source: `$RES/scripts/modules/bpy_extras/anim_utils.py:91` (`action_get_channelbag_for_slot`),
`:119` (`action_get_first_suitable_slot`), `:144` (`action_ensure_channelbag_for_slot`), `:169`
(`animdata_get_channelbag_for_assigned_slot`). Mixxer already uses this pattern
(`refs/Mixxer/src/mixxer/bake.py:87-114`). Interpolation enum: CONSTANT LINEAR BEZIER SINE QUAD CUBIC QUART
QUINT EXPO CIRC BACK BOUNCE ELASTIC (default from `keyframe_insert`: BEZIER); easing: AUTO EASE_IN EASE_OUT
EASE_IN_OUT. `fc.evaluate(24)` matched the object value after `scene.frame_set(24)`.

Constraints: `cam.constraints.new('TRACK_TO')`, `target`, `track_axis='TRACK_NEGATIVE_Z'`
(TRACK_X/Y/Z/NEGATIVE_X/Y/Z), `up_axis='UP_Y'` (UP_X/Y/Z). Also available: DAMPED_TRACK, LOCKED_TRACK,
FOLLOW_PATH, CHILD_OF, COPY_LOCATION, LIMIT_DISTANCE, PIVOT. Camera data defaults: `lens` 50, `sensor_width`
36, `clip_start` 0.1, `clip_end` 1000, `type 'PERSP'`, `lens_unit 'MILLIMETERS'`, `dof.use_dof` False,
`dof.focus_distance` 10, `dof.aperture_fstop` 2.8.

### 9.2 Lights (`bpy.data.lights.new(name, type)`)

Types `POINT, SUN, SPOT, AREA`; defaults for a new light: `energy` 10.0, `color` (1,1,1),
`shadow_soft_size` 0.0, `use_shadow` True, `exposure` 0.0; SUN `angle` 0.00918; SPOT `spot_size` 0.7854,
`spot_blend` 0.15; AREA `size` 0.25, `shape` 'SQUARE' (+ `size_y`, `spread`). Common props in 5.2:
`temperature`, `use_temperature`, `normalize`, `use_soft_falloff`, `shadow_filter_radius`,
`shadow_jitter_overblur`, `use_shadow_jitter`, `shadow_maximum_resolution`, `diffuse_factor`,
`specular_factor`, `transmission_factor`, `volume_factor`, `cutoff_distance`, `use_custom_distance`,
`use_nodes`; SUN adds `shadow_cascade_*`.

### 9.3 Colour management

`view_transform` items: Standard, ACES 1.3, ACES 2.0, Khronos PBR Neutral, AgX (default), Filmic, Filmic
Log, False Color, Raw. `look`: None, AgX - Punchy, AgX - Greyscale, AgX - Very High Contrast, AgX - High
Contrast, AgX - Medium High Contrast, AgX - Base Contrast, AgX - Medium Low Contrast, AgX - Low Contrast,
AgX - Very Low Contrast. `display_device`: sRGB, Display P3, Rec.1886, Rec.2020, Rec.2100-PQ, Rec.2100-HLG.
(These are dynamic enums: RNA `enum_items` only shows `NONE`; read them from the assignment error.)
New scene defaults: 1920x1080 at 100 %, 24 fps, frames 1-250.

### 9.4 Image and video output

* `image_settings.media_type`: `'IMAGE'` (default), `'MULTI_LAYER_IMAGE'`, `'VIDEO'`.
  `file_format` items (IMAGE): AVIF, JPEG, OPEN_EXR, PNG, WEBP, BMP, CINEON, DPX, IRIS, JPEG2000, HDR, TARGA,
  TARGA_RAW, TIFF, (OPEN_EXR_MULTILAYER, FFMPEG for the other media types).
* `image_settings.file_format = 'FFMPEG'` with media type IMAGE raises `TypeError ... enum "FFMPEG" not found`.
  Working sequence (verified, 12 frames 96x64 Workbench -> `anim_probe_0001-0012.mp4`, 16,223 B, has
  `avc1` video and `mp4a` audio tracks):

```python
r = scene.render
r.image_settings.media_type = 'VIDEO'
r.image_settings.file_format = 'FFMPEG'
r.ffmpeg.format = 'MPEG4'            # MPEG4 MKV WEBM AVI DV FLASH MPEG1 MPEG2 OGG QUICKTIME
r.ffmpeg.codec = 'H264'              # NONE AV1 H264 H265 WEBM DNXHD DV FFV1 FLASH HUFFYUV MPEG1 MPEG2 MPEG4 PNG PRORES QTRLE THEORA
r.ffmpeg.constant_rate_factor = 'MEDIUM'   # NONE LOSSLESS PERC_LOSSLESS HIGH MEDIUM LOW VERYLOW LOWEST CUSTOM
r.ffmpeg.ffmpeg_preset = 'GOOD'
r.ffmpeg.audio_codec = 'AAC'         # NONE AAC AC3 FLAC MP2 MP3 OPUS PCM VORBIS (default NONE)
r.filepath = "/out/anim_"            # -> /out/anim_0001-0012.mp4 ; r.frame_path(frame=1) gives the name
bpy.ops.render.render(animation=True)
```

`render.render` args: `animation`, `write_still`, `use_viewport`, `use_sequencer_scene`, `layer`, `scene`,
`frame_start`, `frame_end`.

### 9.5 Sequencer audio (5.x names)

```python
se = scene.sequence_editor_create()
strip = se.strips.new_sound(name="song", filepath=wav, channel=1, frame_start=1)   # StripsTopLevel.new_sound(name, filepath, channel, frame_start, stream=0)
```

`SequenceEditor` has `strips`, `strips_all`, `active_strip`, `channels`, `meta_stack` (no `sequences`).
`SoundStrip.frame_final_duration` prints `DeprecationWarning ... removed in Blender 6.0`; use `duration`,
`left_handle`, `right_handle`, `content_start`, `content_end`, `frame_start`, `volume`, `pan`, `sound`.

### 9.6 Compositor bloom (EEVEE has no bloom setting)

```python
ng = bpy.data.node_groups.new("Comp", 'CompositorNodeTree')
ng.interface.new_socket(name="Image", in_out='OUTPUT', socket_type='NodeSocketColor')
rl = ng.nodes.new("CompositorNodeRLayers"); gl = ng.nodes.new("CompositorNodeGlare"); go = ng.nodes.new("NodeGroupOutput")
gl.inputs["Type"].default_value = 'Bloom'   # menu: 'Bloom','Ghosts','Streaks','Fog Glow','Simple Star','Sun Beams','Kernel'
gl.inputs["Quality"].default_value = 'High' # 'High','Medium','Low'
gl.inputs["Threshold"].default_value = 1.0; gl.inputs["Strength"].default_value = 1.0; gl.inputs["Size"].default_value = 0.6
ng.links.new(rl.outputs["Image"], gl.inputs["Image"]); ng.links.new(gl.outputs["Image"], go.inputs["Image"])
scene.compositing_node_group = ng           # None disables compositing
```

Verified: an emissive sphere went from 10.8 % lit pixels to 100 % with the glow. There is no
`CompositorNodeComposite` node type in 5.2 (output = Group Output). Glare outputs: `Image`, `Glare`,
`Highlights`; inputs include Threshold, Smoothness, Clamp, Maximum, Strength, Saturation, Tint, Size,
Streaks, Streaks Angle, Iterations, Fade, Color Modulation, Diagonal, Sun Position, Jitter.

### 9.7 Workbench

`scene.display.shading.color_type`: MATERIAL (default), OBJECT, RANDOM, **VERTEX** (shows a mesh's colour
attribute: verified), TEXTURE, SINGLE; `light`: STUDIO (default), MATCAP, FLAT. Point clouds stay grey.

---

## 10. API differences from Blender 4.x seen in this probe

| Area | Blender 4.x | Blender 5.2.2 (verified) |
|---|---|---|
| EEVEE engine id | `'BLENDER_EEVEE_NEXT'` (4.2 and later 4.x) | `'BLENDER_EEVEE'`; `_NEXT` raises TypeError |
| GN modifier inputs | `mod["Socket_2"]`, `mod["Socket_2_use_attribute"]`, `mod["Socket_2_attribute_name"]` | `mod.properties.inputs.Socket_2.value / .type ('VALUE'/'ATTRIBUTE') / .attribute_name`; ID-property access raises TypeError; F-curve path `modifiers["GN"].properties.inputs.Socket_2.value` |
| Actions | `action.fcurves`, `action.groups` | removed; `action.layers/.slots`, `strip.channelbag(slot)`, `bpy_extras.anim_utils` helpers; `Action.is_action_layered`, `is_action_legacy` |
| Material/World nodes | `use_nodes = True` needed | always node based; `use_nodes` deprecated (warning, removal in 6.0) |
| Transparency | `blend_method`, `shadow_method`, `show_transparent_back` | `surface_render_method`, `use_transparency_overlap`; `blend_method`/`show_transparent_back` deprecated, `shadow_method` gone (since 4.2) |
| Video output | `file_format = 'FFMPEG'` | set `image_settings.media_type = 'VIDEO'` first |
| Sequencer | `sequence_editor.sequences`, `sequences_all`, `frame_final_duration` | `strips`, `strips_all`; `frame_final_duration` deprecated (`duration`, handles, content range) |
| Compositor | `scene.use_nodes`, `scene.node_tree`, Composite node | `scene.compositing_node_group` = a `CompositorNodeTree` with Group Output; no `CompositorNodeComposite` |
| Node enums | e.g. Merge by Distance `mode` property, Glare `glare_type` | menu input sockets (`inputs["Mode"]`, `inputs["Type"]`, `inputs["Quality"]`) using item names (`'All'`, `'Bloom'`) |
| Point clouds | partly experimental in earlier releases (4.x behaviour not re-checked here) | regular feature, no flag in `preferences.experimental`: `object.pointcloud_random_add`, `pointcloud.*` edit ops, `PointCloud.resize()`, `object.convert(target='POINTCLOUD')`, glTF POINTCLOUD export/import |
| GeometrySet API | (4.x form not re-checked) | `instances_pointcloud()` and `instance_references()` are **methods**, not properties |
| Auto smooth | `mesh.use_auto_smooth`, `auto_smooth_angle`, `calc_normals_split()` (<= 4.0) | removed (since 4.1): `shade_smooth()`, `set_sharp_from_angle()`, `shade_auto_smooth` modifier, `corner_normals`, `normals_domain` |
| glTF exporter | `export_colors` (<= 4.1) | `export_vertex_color` + `_name`, `export_all_vertex_colors`, `export_active_vertex_color_when_no_material`; new Meshopt options, `export_gn_mesh`, gltfpack options; importer `import_point_as_pointcloud`, Meshopt decode |
| Attribute types | QUATERNION (4.0+), FLOAT4X4 (4.2+) | 5.2 enum also lists `FLOAT4` (foreach key `vector`; implicitly converts to rotation, FLOAT_COLOR does not), `INT16_2D`, `INT32_2D`, `STRING` (which of these are new since 4.x was not re-checked) |
| Python | 3.11 (4.x) | 3.13.13, numpy 2.3.4 |

---

## 11. Recommendations for the builders

1. **Run Blender per command, isolated**: `BLENDER_USER_RESOURCES=<chimera dir on local disk> blender -b
   --factory-startup --python-exit-code 1 --python <cmd>.py -- <json args>` (0.42 s start-up).
   Never rely on the user's own Blender config.
2. **Canonical point attributes** (one name everywhere): position; colour **`Col`** (FLOAT_COLOR POINT, what
   `ply_import` makes); splat fields `scale` (FLOAT_VECTOR = quad size = 6 sigma), `rot` (QUATERNION w,x,y,z),
   `opacity` (FLOAT 0..1); `radius` for native point clouds. On import, normalize the aliases
   `Color` (glTF/OBJ), `_COLOR`, `_OPACITY`, `_SCALE`, `_ROT` back to these, and turn FLOAT_COLOR rotations into
   QUATERNION (§5.4).
3. **Shipping**: triangle meshes -> GLB with Draco (`export_draco_mesh_compression_enable=True`,
   `export_vertex_color='ACTIVE'`, `export_normals=False`, `export_texcoords=False` unless textured,
   `export_materials='NONE'` when the receiver re-shades). Point clouds -> binary PLY with uchar colours plus
   zstd/zlib for the transfer (smallest measured), or a Meshopt GLB with `use_mesh_vertices=True` when one
   standard file is needed. Mixxer's importer (`refs/Mixxer/src/mixxer/yours.py:182-202`) uses the
   default `import_scene.gltf`/`ply_import`, which keep colours for POINTS-as-mesh.
4. **Point rendering**: on receipt, `object.convert(target='POINTCLOUD')` (simple dots, fastest) or the GN
   splat group with Sort Elements + Realize + BLENDED material (best looking). Do not leave point sets as a
   vertices-only mesh (invisible in renders).
5. **Before glTF export of a POINTCLOUD**, ensure a `radius` attribute exists (5.2.40 exporter bug).
6. **GN-driving code** must use `mod.properties.inputs.<identifier>.value`; resolve identifiers from
   `ng.interface.items_tree` by name at run time.
7. **Camera presets**: write keys through channelbags (Mixxer's `bake._fcurves` pattern), F-curve NOISE for
   shake, TRACK_TO to an empty for aim.
8. **Avoid `.blend1` files and exFAT clutter**: set `bpy.context.preferences.filepaths.save_version = 0`
   before `save_as_mainfile` (a second save created `gn_splats_probe.blend1`); unreferenced datablocks are
   dropped on save unless `use_fake_user = True`.
9. **Extension**: the splat/point-cloud plugin for official Blender should use the manifest in §2.2
   (tagline <= 64 chars, no full stop; `blender_version_min = "5.2.0"`), relative imports, `__package__`,
   and validate with `blender --command extension validate` in CI. Wheels for a depth model must be cp313
   arm64; consider `--split-platforms`.

---

## 12. Disk and cache findings (this machine)

* **Metal shader cache on the local disk: 38 GB** at
  `/var/folders/_r/j3nc38h14w15sdbl64d43xr80000gn/C/org.blenderfoundation.blender`
  (`com.apple.gpuarchiver` with about 17,700 subfolders, `com.apple.metal` 11 GB). It grows with new EEVEE
  shader variants and Cycles-Metal kernels. Files modified there since the probe started total 826 MB, mostly
  two pre-existing archives that were updated (`com.apple.metal/.../functions.data` 457 MB,
  `.../libraries.data` 343 MB), so the net growth is smaller (other Blender runs on this machine may also
  have contributed). Nothing was deleted. macOS picks this location per app bundle; no Blender option moves
  it (none found). Clearing it is safe for Blender (caches rebuild; the first renders get slow again, e.g. the
  64 s Cycles-Metal compile) and is left to the user. Moving it to the exFAT SSD would cost 1 MB per file
  (roughly 17 GB of slack): not advised.
* A folder `.../C/chimera-blender-kernels/cycles/kernels` (65 MB, dated 2026-12-04) already exists from
  earlier Chimera work.
* `~/Library/Caches/Blender` is 2.8 MB.
* exFAT SSD: every file costs 1 MB and macOS writes `._name` sidecars next to new files and folders. The probe
  deleted its `._*` files; extension builds skip them thanks to the default `".*"` exclude.

---

## 13. Probe artifacts (all on the SSD)

`$PROBE` = `/Volumes/Extreme SSD/Chimera3D_SSD/scratch/blender_probe/`

| File | What it is |
|---|---|
| `probe_env.py` | §1 environment probe |
| `probe_ops_dump.py` -> `ops_signatures.json` | RNA dump (name, type, default, enum items, hidden) of 83 operators used above |
| `probe_ply_pointcloud.py` -> `result_ply_pointcloud.json` | §3, §4 (PLY variants, PointCloud, renders, Metal) |
| `probe_gn_splats.py` -> `result_gn_splats.json`, `result_gn_splats_closeup.json` | §5.1-5.5, 5.7 |
| `probe_splat_quality_perf.py` -> `result_splat_quality_perf.json` | §5.6, 5.8, mesh build speed |
| `probe_gltf_obj.py` -> `result_gltf_obj.json` | §6, §7 |
| `probe_mesh_text_anim.py` -> `result_mesh_text_anim.json` | §8, §9 |
| `hello_ext/` (+ `wheels/chimera_dummy-0.1.0-py3-none-any.whl`), `chimera_hello-0.1.0.zip` | §2 extension |
| `assets/pc_rgba_uchar.ply`, `assets/gs_3dgs_layout.ply` | PLY test inputs |
| `assets/pointcloud_probe.blend`, `assets/gn_splats_probe.blend` | point cloud scene; splat GN group + 3 splat materials (3000-splat sphere) |
| `assets/hi_draco.glb`, `assets/hi_meshopt.glb`, `assets/pts.glb`, `assets/pts_meshopt.glb`, `assets/quantized_khr.glb` | glTF samples (Draco, Meshopt, POINTS, KHR_mesh_quantization) |
| `renders/pointcloud_{eevee,cycles,workbench}.png` | §4.3 |
| `renders/splats_eevee_dithered_instancer.png`, `splats_closeup_eevee.png`, `splats_billboard_eevee.png` | §5 |
| `renders/q_ref_cycles_256spp.png`, `q_eevee_dithered_16.png`, `q_eevee_blended_unsorted_1.png`, `q_eevee_blended_sorted_1.png` | §5.6 quality comparison |
| `renders/glow_bloom.png`, `renders/anim_probe_0001-0012.mp4` | §9.6, §9.4 |

Re-run any probe with:
`/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python "$PROBE/<probe>.py" -- "$PROBE"`
(`probe_ops_dump.py` takes the output JSON path instead; `probe_splat_quality_perf.py` needs
`assets/gn_splats_probe.blend` from `probe_gn_splats.py`).

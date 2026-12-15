# Recipes

A recipe is a pre-made job: several commands run as one step on the current scene.

    c3d recipes                               one line each
    c3d recipes photo-to-mixxer               its options and what it runs
    c3d recipe photo-to-mixxer cat.jpg        values in order ...
    c3d recipe logo DROP style=neon           ... or key=value
    c3d recipe logo DROP --style neon         ... or --key value

The steps run in the scene's session as one batch: the scene is saved once at the end (one undo step), and
the recipe prints a numbered list of what it did, then the files it wrote. If a step fails, the recipe stops
and the scene stays as it was before the recipe (files already written stay; the error lists them).

## The recipes

All exports go to the data folder's `out/` unless you give `out=<folder>` (made if missing, new folders
with spaces too: `out=/Volumes/Extreme SSD/jobs/cat one`); previews go to `renders/`. On an exFAT drive
the recipe removes the macOS `._` files of what it wrote, so the folder you send holds only the job.

A recipe that writes one model file (lowpoly, fix, photo-splats, logo) also takes that file's name for `out=` (a
name ending in .glb .gltf .obj .ply .stl .splat or .spz that is no folder there):
`recipe lowpoly rock out=rock_low.glb` writes `out/rock_low.glb` (a bare name goes in the out folder, as `export`
puts it), and `out=~/jobs/a/rock_low.glb` writes that file (its folder is made if missing; a path with spaces may be
typed without quotes: `out=/Volumes/Extreme SSD/jobs/rock_low.glb`). A format Chimera3D cannot write is written as
the recipe's own, as `export` swaps it: `out=rock_low.fbx` writes `out/rock_low.glb`, with a note. The file holds
every object the recipe worked on (a file of several parts gives one file); the preview still goes to `renders/`,
and the answer names the file it wrote (`wrote .../out/rock_low.glb`). A folder that is there under that name stays
a folder (`out=old.glb` when `out/old.glb` is a folder: the recipe's own file goes into it, with a note). The other
recipes write several files or Mixxer's own names, so `out=` is a folder for them: a file name is refused before
anything runs, with the line that writes it ("recipe photo-points cat.jpg out=cat.ply" -> "recipe photo-points:
out= takes a folder here (it writes several files), and cat.ply is a file name. give a folder like
out=~/Desktop/job, then: export cat.ply --obj cat"). A folder is never made with a file's name (`out=cat.ply`,
`out=shot.png`, `out=crate.fbx`).

### mixxer-ready `<file>` [size=2] [verts=60000] [out=] [draco=no|yes]

What `docs/research/mixxer-ingest.md` asks of a model for Mixxer's "Your Object" Looks:
`import` (when given a file; a file with several meshes is joined, as Mixxer would, and named after the file:
`statue_on_base.glb` -> `statue_on_base__mesh.glb`) -> `clean` -> `merge`
(weld) -> `normals` -> `decimate` until the mesh has at most `verts` vertices (uint16 indices go to 65,535) ->
`center xy` -> `ground --force` (on the floor even when it rested on another object) -> `fit <size>` (longest
side; this resizes a model you sized before: give `size=`) ->
`export ... mixxer` (`<name>__mesh.glb`, plus `<name>__photo.png` for a photo or textured mesh) -> `views`
(2x2 preview sheet). Decimating moves vertices, so it comes before the placing: the file's size and floor are
exact. Points and splats skip the mesh steps; the Mixxer export turns them into small triangles. `file` can be
an object in the scene, or left out when the scene has one object. `draco=yes` writes a Draco-compressed GLB when
it is smaller (Mixxer loads through Blender's importer, which reads Draco; Blender must be on this computer to
make it).

    c3d recipe mixxer-ready statue.glb
    c3d recipe mixxer-ready rock size=3 verts=30000

### photo-to-mixxer `<image>` [size=2] [detail=normal|draft|high] [splat=spz|ply] [out=] [draco=no|yes]

One photo -> every file a job ships, in `out/<name>/`:

| file | for |
|---|---|
| `<name>__mesh.glb` | Mixxer "Your Object" (Memory Scan, Point Cloud Scan); Blender import glTF |
| `<name>__photo.png` | Mixxer "Your Picture" (Memory Scan, Memory Smear, holograms); at most 2048 px |
| `<name>__points.ply` | Blender: Chimera Splat > Import Point Cloud (Blender's own PLY import gives loose vertices, which render nothing) |
| `<name>__splat.spz` (or `.ply`) | Blender with the Chimera Splat extension (Import Splats reads both); splat viewers. SPZ is about 8x smaller; `splat=ply` writes the standard 3DGS PLY |
| `<name>__load_in_mixxer.py` | run inside Mixxer with a song open |
| `<name>__preview.png` | a 2x2 picture sheet to check the result: only this photo's objects (other objects in the scene are left out of it, with a note) |

Steps: `photo <image> all` (mesh, points and splats from one depth pass) -> `clean` the mesh -> `denoise` the
points and splats -> `decimate` only if the mesh has more than 65,535 vertices -> the exports -> the loader ->
`views`. It ends with the ship list and sizes. Run again after `new` (the scene without the earlier run's
objects) with the other `splat=` format, it removes the earlier run's splat file of that photo, so the folder
holds one; other files of an earlier run that it did not write are named after the list (they are not sent unless
you send the whole folder). Without `new` the earlier objects keep their names, so the second run's objects and
files are `<name>2` (in `out/<name>2/`). `draco=yes`: the Mixxer mesh as a Draco GLB when that is smaller.

The loader is a Python file for Mixxer's Python console or its MCP door (`execute_blender_code`). It finds
Mixxer's agent kit (`agent/mixxer_kit.py` in `$MIXXER_HOME`, `~/Desktop/Mixxer`, `~/Mixxer`,
`~/Documents/Mixxer` or `~/Developer/Mixxer`), puts on Memory Scan (`mk.put_on('CC_MEMORYSCAN')`), loads the
mesh (`bpy.ops.mixxer.load_model`) and the picture (`bpy.ops.mixxer.load_picture`, then packs it, because
Mixxer links pictures by path) and returns `result` with what happened. The file paths are written into it
(`FOLDER`); a copy run from beside the files finds them too. A song must be open first (`put_on` needs one).

    c3d recipe photo-to-mixxer cat.jpg
    c3d recipe photo-to-mixxer "/Volumes/Extreme SSD/photos/cat.jpg" detail=high splat=ply

### photo-points `<image>` [points=auto] [detail=normal] [name=auto] [out=]

`photo <image> points` -> `denoise` -> `<name>__points.ply` (Blender) -> `export ... mixxer` (the points as small
triangles, at most 21,845, in `<name>__mesh.glb`) -> `views`.

### photo-splats `<image>` [splats=auto] [detail=normal] [format=spz|ply] [name=auto] [out=]

`photo <image> splats` -> `denoise` -> `<name>__splat.spz` (about 8x smaller) or `.ply` (`format=ply`: the
standard 3DGS file), or the file `out=` names (`out=cat.spz`; its extension sets the format) -> `views`. Splats
are for Blender (the Chimera Splat extension reads both) and splat
viewers; Mixxer has no splat renderer (`export <name> mixxer` turns them into tiny triangles).

### logo `<text>` [style=chrome|neon|gold|matte] [color=auto] [size=0.5] [out=]

`text` (letter height `size`, depth and bevel by style) -> `material` -> `lights` -> `world` -> `<name>.glb` (or
the file `out=` names: `recipe logo DROP neon out=sign.glb`) -> `views`. Styles: chrome (chrome, studio rig, bevel),
neon (neon, hot pink unless `color`, neon rig, dark background), gold (gold, studio rig, bevel), matte (white matte,
soft rig). Running it again edits the same text object `logo`. A colour word after the words is read as `color`:
`recipe logo HELLO WORLD neon cyan`.

### lowpoly `<file>` [tris=auto] [out=]

`clean` -> `lowpoly` (decimate to the budget, flat shading; auto = 2,000 per metre of the longest side) ->
`<name>__lowpoly.glb` (or the file `out=` names: `recipe lowpoly rock 1500 out=rock_low.glb`) -> `views`.

### fix `<file>` [holes=100] [out=]

`clean` -> `merge` -> `fill-holes` (holes up to `holes` edges; 0 = any size) -> `normals recalc` ->
`<name>__fixed.glb` (or the file `out=` names: `recipe fix rock out=rock_fixed.glb`) -> `views`.

### shrink `<file>` [mb=8] [target=mixxer|blender|web] [out=] [draco=no|yes]

Export; while the file is over `mb` (MiB: 1024 x 1024 bytes, as Chimera counts its 32 MB a file; `mb=500kb` and
`recipe shrink rock 2 mb` work too), keep
limit / size x 0.92 of the triangles (`decimate`) or of the points and splats (`downsample`) and export again,
at most 8 rounds. It stops with an error when the object cannot get smaller. A file that came in as parts is
joined and named after the file. `draco=yes` also tries a Draco GLB for mixxer and blender (never for web:
Chimera's chat viewer shows plain GLB only).

### preview [file=all]

`views` (front, right, top, three-quarter sheet) and `turntable` (a GIF) of the whole scene, or framed on one
object.

### showcase [preset=orbit] [bpm=120] [bars=8] [lights=club|studio|soft|rim|neon|sunset|dark]

`lights` -> `cammove <preset> --bpm --bars` (it adds a camera when there is none; `c3d campresets` lists the 41
main moves, `campresets more` the other 21, `campresets fast` the high-motion ones) -> `animate` (a GIF through
the camera) -> `camexport` (camera keys as JSON for Blender).

    c3d recipe showcase slingshot 128 8

## Values

- In order: `recipe showcase slingshot 128 8` fills preset, bpm, bars.
- key=value anywhere: `recipe shrink rock mb=2`. A near-miss key is read as the closest one, with a note
  (`colour=red` -> color).
- A word that is one of a choice param's values goes there wherever it stands (`recipe logo DROP neon`);
  when it is the only word for a needed text, it is the text (`recipe logo GOLD` writes GOLD).
- A number skips a name slot to the next number param (`recipe showcase 128` sets bpm).
- A word after a number that names it or its unit stays with it: `recipe lowpoly rock 1500 tris`,
  `recipe showcase slingshot 128 bpm 8 bars`, `recipe shrink rock 2 mb`, `recipe mixxer-ready rock 3 m`.
- A text param (logo's words) takes every word left over.
- `file` params take an object in the scene or a model file (imported; several objects run the steps for each
  one); left out, the scene's only object. `image` params take a photo; a missing extension is tried as .png,
  .jpg, .jpeg, .webp. Paths with spaces work, quoted or not, with or without the extension (an option after a
  path, like `detail=draft`, is never taken into it).
- `--key value` works as key=value does: every word after the recipe's name is the recipe's (the recipe command
  has no options of its own), so `c3d recipe logo DROP --style neon` is `recipe logo DROP style=neon`.
- A needed value left out gives the line to type with the options as typed, then the recipe's example: "recipe
  logo style=gold size=0.3" -> "recipe logo needs <text>: ..., like: recipe logo <text> style=gold size=0.3. for a
  shape, not words: add <shape> <name>, then material <name> gold. example: recipe logo DROP style=neon
  color=cyan" (with nothing typed, only the example: a line of placeholders is no line to copy).

## Writing your own

A `.c3d` recipe is a command script with a header. Put it in `<data>/recipes/` (or a folder named in
`$CHIMERA3D_RECIPES`); a built-in name wins over yours. Your own folders may hold `.c3d` recipes only (a `.py`
recipe runs code, so only the built-in ones are loaded).

    # red-box: a red box of a given size, on the floor, exported
    # param: size=1  box size in metres
    # param: look=matte|glossy|metal  the material
    # param: name=auto  object name (auto = a free one: red-box, red-box2 ...)
    # example: recipe red-box 2 glossy
    add cube {name} {size} --color red
    material {name} {look}
    export {name}

Use `{name}` (a `name` param left at auto) for the object a recipe makes: a fixed name collides when the recipe
runs again in the same scene (the second `add cube box` makes `box2`, and `material box` / `export box` would
work on the first box).

Header lines: `# <name>: <summary>`, `# param: <name>[=<default>]  <help>` (no default = needed; `a|b|c` = a
choice, the first is the default), `# example: ...`. The script: one command per line, `{param}` placeholders
(values are quoted for you). A recipe with an `out` param and one `export {out}/...` line (no Mixxer export)
writes one model file: `out=<file>` makes that line write the file (with every object of the `file` param) and
`{out}` its folder. The runner also fills in:

| placeholder | value |
|---|---|
| `{obj}` | the objects a `file` param names (an object, or the ones imported from the file); a line with `{obj}` runs once per object; with `file=all` as the default, `all` (or nothing) means the whole scene and `{obj}` is empty |
| `{slug}` | the object's name as a file stem (lower case a-z 0-9 _ -), what `export` names files with |
| `{name}` | a `name` param left at auto: a free object name from the image or file name |
| `{out}` | an `out` param left at auto: the out folder (made if missing); with `out=<file>`, that file's folder |

A `.py` recipe (built in, `chimera3d/recipes/`) has the same header as `#` comments and a `run(r, p)` function:
`p` is the params as text; `r` runs commands and helps. One that writes one model file says `# writes: one file`
in its header and asks `r.out_file(name)` for its path, so `out=<file>` names that file (logo); the others say what
they write instead (`# writes: several files`), and the refusal of a file name says it:

| `r.` | does |
|---|---|
| `run(line)` | run a command in the session; a failure stops the recipe |
| `models(value)` | a `file` value -> object names (imports a file) |
| `image(value)` | a photo path, found like the file commands find files |
| `out_dir(sub="")` | the `out` param as a folder (a name like a file is refused, never made a folder) |
| `out_file(name)` | the path of the one model file it writes: the file `out=` names, else `name` in the out folder |
| `free_name(base)` | an object name not taken yet |
| `write_text(path, text)` | write a file and list it with the recipe's files |
| `note(text)` | a line after the numbered steps |
| `scene` | the scene now |

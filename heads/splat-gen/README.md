# splat-gen: point cloud, splats and a depth mesh from one photo (a Chimera Head)

Attach a photo or picture and say what you want; it estimates the depth on this computer (Depth Anything 3
Small by default) and gives back 3D files named after the picture.

## What it makes

| File | For | When |
|---|---|---|
| `cat__mesh.glb` | Mixxer "Your Object" (and Blender, and the chat's 3D viewer) | mesh, Mixxer, a song, a visual, or nothing named |
| `cat__photo.png` | Mixxer "Your Picture": the photo with its background cut away (alpha) | with the mesh |
| `cat__points.glb` | coloured points; the chat shows them in its 3D viewer | points, dots, particles, or nothing named |
| `cat__splat.spz` | Gaussian splats (SPZ) for Blender (Chimera Splat > Import Splats) and splat viewers | splats, Gaussian, or nothing named |

Nothing named makes all four. "points as ply" gives `cat__points.ply`; "splats as ply" gives the standard 3DGS
`cat__splat.ply` (about 8x bigger than the SPZ); "smallest" picks the smaller of each. In Blender the points
GLB and the splats come in through the Chimera Splat extension (Import Point Cloud, Import Splats): Blender's
own glTF import makes a vertex-only mesh of points, which renders nothing.

## How it works

`run.py` (standard library, Chimera's own Python) finds Chimera3D and runs, in Chimera3D's `.venv`:

    python -m chimera3d do 'ask "<words>" --image <picture> --out <folder>' --scene <name>.c3d --json

`ask` reads the words with fixed rules (`chimera3d/words.py`) and runs Chimera3D's photo command and one
export per kind, e.g. `photo cat.png all --name cat`, `export cat__mesh.glb mixxer --obj cat`,
`export cat__points.glb web --obj cat_points`, `export cat__splat.spz --obj cat_splats`. Edit words in the
same request run on the result ("20k triangles, 3 metres wide"); a size limit ("under 1 MB") runs the shrink
recipe on the mesh. The reply lists what was not done ("Not done (not understood): ...").
Transparent pixels are dropped (Chimera cuts plain backdrops away first because this Head has an option
named `remove_background`); sky and plain backdrops are also removed unless the words say "keep the
background". The depth models are read from the SSD (`CHIMERA3D_MODELS`, read-only); nothing is
downloaded.

## Options (read from the words)

`output` (all, mesh, points, splats), `points` (a count), `depth` (1 automatic, 0.5 flatter, 2 deeper),
`size_m`, `format` (glb, ply, smallest: points GLB and splats SPZ unless given), `remove_background`. The
words win; options only fill what the
words left open, and an option whose words are not in the request is dropped. Programs can send exact
lines: `"options": {"commands": ["photo {input} splats --points 100000", "export {out}/cat.ply"]}`.

## Needs

Chimera3D with its `.venv` (numpy, Pillow, onnxruntime) and at least one depth model in
`<data_dir>/models` (`c3d models fetch da3` once, 105 MB) or `$CHIMERA3D_MODELS`. Without a model the probe
says "Can't run here" and a run exits 3, so Chimera tries another computer. No network.

## Install

    ~/Desktop/Chimera3D/heads/install.sh splat-gen
    # cache on the SSD:
    ~/Desktop/Chimera3D/heads/install.sh splat-gen --cache-on "/Volumes/Extreme SSD/Chimera3D_SSD/cache"

## Try it without Chimera's chat

    python3 -c 'import base64,json,sys;print(json.dumps({"request":"a visual for my song","image":{"name":"cat.png","data_base64":base64.b64encode(open(sys.argv[1],"rb").read()).decode()}}))' cat.png | \
      /Applications/Chimera.app/Contents/MacOS/chimera --data-dir /tmp/c3d-test --plugin-test ~/Desktop/Chimera3D/heads/splat-gen --plugin-out /tmp/c3d-out

On this Mac (M4 Pro, 24 GB, 2026-12-06), 768 x 512 test photo, inside the sandbox: 1.2-1.7 s for all four
files (mesh GLB 1.9 MB, photo PNG 327 KB, points GLB 3.8 MB, splat SPZ 1.3 MB: 7.3 MB in all; the 3DGS PLY that
"as ply" gives is 10.7 MB; sizes as Chimera's chat counts them, 1024 bytes a KB). "I want a visual for my EDM
song" gives the Mixxer pair in 1.3 s.

## Known limits

- One view: nothing behind the subject; camera moves reveal holes.
- Splats stop at 250,000 and the Mixxer mesh at 65,535 vertices; files stay under 30 MB (ask for fewer
  points if one would not).
- Mixxer's own Head can't take a mesh yet: save `cat__mesh.glb` and `cat__photo.png` from the chat and drop
  them on Mixxer's viewport (see heads/README.md).

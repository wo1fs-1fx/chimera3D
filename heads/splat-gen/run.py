#!/usr/bin/env python3
"""splat-gen: a Chimera Head. One picture and words in; Gaussian splats (SPZ), a coloured point cloud
(GLB) and a coloured depth mesh (GLB ready for Mixxer, with the cut-out photo as PNG) out. The work is
Chimera3D's photo command (plugins/splatgen): this file finds the Chimera3D folder and hands the run to
<Chimera3D>/heads/c3d_headkit.py, which runs

    <Chimera3D>/.venv/bin/python -m chimera3d do 'ask "<words>" --image <picture> --out <folder>' --scene S --json

in Chimera3D's own Python. `ask` turns the words into Chimera3D command lines (chimera3d/words.py):
`photo <picture> all --name <name>`, then one export per kind:
  <name>__mesh.glb   depth mesh for Mixxer's Your Object (faces, vertex colours, <= 65,535 vertices)
  <name>__photo.png  the photo with its background cut away, for Mixxer's Your Picture
  <name>__splat.spz  Gaussian splats (SPZ, about 8x smaller than the 3DGS PLY; 'as ply' in the words for
                     that) for Blender (Chimera Splat > Import Splats) and splat viewers
  <name>__points.glb coloured points, which Chimera's chat shows in its 3D viewer
Transparent pixels (Chimera's remove_background pre-cut) are dropped; sky and plain backdrops are cut
away unless the words ask to keep the background.

Chimera's contract (see c3d_headkit.py): --probe; JSON on stdin {"request", "image", "options", "return"};
results in argv[1]; progress JSON lines on stderr; one JSON result line on stdout; exit 0 done, 1 failed,
2 bad input, 3 can't run on this computer (no Chimera3D or no depth model: Chimera tries another computer).
Standard library only: Chimera runs this with its own Python 3 (3.9 on a Mac without Homebrew) and -E -s.

Where Chimera3D is: $CHIMERA3D_HOME, else the folder named in chimera3d_home.txt beside this file
(heads/install.sh writes it), else the folder this Head sits in (heads/<id> inside Chimera3D), else
~/Desktop/Chimera3D, ~/Chimera3D or ~/chimera-tools/chimera3d. The depth models: $CHIMERA3D_MODELS, else
<data_dir>/models from Chimera3D's chimera3d.json (read-only).
"""
import json
import os
import sys

SPEC = {
    "id": "splat-gen",
    "name": "splat-gen",
    "kind": "photo",
    "caps": ["point-cloud", "gaussian-splat", "depth-mesh"],
    "needs_models": True,
    "typical_s": 20.0,
    "fallback_name": "photo",
    "idle_words": "making a depth mesh, points and splats",
    "working": "Estimating depth and building the 3D",
    "out_exts": (".glb", ".ply", ".png", ".spz", ".splat"),
    "wrong_input": "Send a PNG, JPEG or WebP picture. A 3D file goes to mesh-tweaks.",
    "no_input": "Attach the photo or picture to turn into points, splats or a depth mesh.",
    "no_words": "Attach the photo or picture to turn into points, splats or a depth mesh.",
    "needs_file": "Attach the photo or picture to turn into points, splats or a depth mesh.",
    "too_big": "ask for fewer points, like \"100k points\", or for format smallest.",
    "no_file": "Ask for points, splats or a mesh.",
}


def c3d_home():
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.environ.get("CHIMERA3D_HOME")]
    try:
        with open(os.path.join(here, "chimera3d_home.txt")) as fh:
            cands.append(fh.read().strip())
    except OSError:
        pass
    cands += [os.path.dirname(os.path.dirname(here)), "~/Desktop/Chimera3D", "~/Chimera3D", "~/chimera-tools/chimera3d"]
    for d in cands:
        if d:
            d = os.path.abspath(os.path.expanduser(d))
            if os.path.isfile(os.path.join(d, "chimera3d", "__main__.py")) and \
                    os.path.isfile(os.path.join(d, "heads", "c3d_headkit.py")):
                return d
    return ""


def main():
    home = c3d_home()
    if not home:
        msg = ("Chimera3D isn't on this computer (looked in $CHIMERA3D_HOME, ~/Desktop/Chimera3D, ~/Chimera3D): "
               "copy it there, or run heads/install.sh from it again")
        if sys.argv[1:2] == ["--probe"]:
            print(json.dumps({"have": False, "caps": [], "missing": [msg], "sandbox": {"read": []}}))
            return 0
        print(json.dumps({"ok": False, "error": SPEC["id"] + " can't run here: " + msg, "retryable": True}))
        return 3
    sys.dont_write_bytecode = True                # no __pycache__ in the Chimera3D folder (-E ignores the env var)
    sys.path.insert(0, os.path.join(home, "heads"))
    import c3d_headkit  # noqa: E402  (stdlib only; it lives in the Chimera3D folder)
    return c3d_headkit.main(SPEC, home)


if __name__ == "__main__":
    sys.exit(main())

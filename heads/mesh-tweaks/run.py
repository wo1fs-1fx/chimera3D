#!/usr/bin/env python3
"""mesh-tweaks: a Chimera Head. A 3D model (GLB, OBJ, PLY or STL) and words in; the edited model out.
From words alone it makes 3D text and simple shapes, or edits a model the words name from the folders in
model-folders.txt beside this file (a chat attaches only pictures). The work is Chimera3D's: this file finds the
Chimera3D folder and hands the run to <Chimera3D>/heads/c3d_headkit.py, which runs

    <Chimera3D>/.venv/bin/python -m chimera3d do 'open "<file>"; ask "<words>" --out <folder>' --scene S --json

in Chimera3D's own Python. `ask` turns the words into Chimera3D command lines (chimera3d/words.py).

Chimera's contract (see c3d_headkit.py): --probe; JSON on stdin {"request", "image" (the attached file,
any type), "options", "return"}; results in argv[1]; progress JSON lines on stderr; one JSON result line
on stdout; exit 0 done, 1 failed, 2 bad input, 3 can't run on this computer. Standard library only:
Chimera runs this with its own Python 3 (3.9 on a Mac without Homebrew) and -E -s.

Where Chimera3D is: $CHIMERA3D_HOME, else the folder named in chimera3d_home.txt beside this file
(heads/install.sh writes it), else the folder this Head sits in (heads/<id> inside Chimera3D), else
~/Desktop/Chimera3D, ~/Chimera3D or ~/chimera-tools/chimera3d.
"""
import json
import os
import sys

SPEC = {
    "id": "mesh-tweaks",
    "name": "Mesh tweaks",
    "kind": "edit",
    "caps": ["mesh-editing", "3d-text", "3d-convert"],
    "needs_models": False,
    "model_folders": True,         # a model named in the words, from the folders in model-folders.txt
    "typical_s": 15.0,
    "fallback_name": "model",
    "idle_words": "converting to GLB",
    "working": "Chimera3D is working",
    "out_exts": (".glb", ".gltf", ".obj", ".mtl", ".ply", ".stl", ".png", ".jpg", ".jpeg", ".webp", ".spz",
                 ".splat", ".gif", ".json"),
    "wrong_input": "Send a GLB, OBJ, PLY or STL file. A photo goes to splat-gen (points, splats, depth mesh) "
                   "or to a 3D model Head.",
    "no_input": "",
    "no_words": "Say what to do, like \"decimate it to 20k triangles\" or \"3D text that says WRAITH\", and "
                "attach the GLB, OBJ, PLY or STL file to edit.",
    "needs_file": "That edit needs a 3D file (GLB, OBJ, PLY or STL), and a chat can only send pictures: send "
                  "the file from a program instead. From words alone I make 3D text and simple shapes, like "
                  "\"3D text that says WRAITH\" or \"a red sphere 2 m wide\"; a new model of something (a low "
                  "poly tree, a car) is a job for a Head that makes 3D models.",
    "too_big": "ask for fewer triangles, or for format smallest.",
    "no_file": "Ask for an edit like decimate to 20k triangles, 2 m tall, red, or convert to GLB.",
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

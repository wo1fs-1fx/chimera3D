# mesh-tweaks: exact edits to a 3D file (a Chimera Head)

The Chimera3D Head. Give it a GLB, OBJ, PLY or STL file and say what to change; it gives back the
edited file. From words alone it makes 3D text and simple shapes, or edits a model the words name from
the folders in `model-folders.txt`.

## What it makes

- `rock.glb`: a plain GLB (no Draco, so Chimera's chat shows it in its 3D viewer), unless the words name
  another type: `rock.obj` + `rock.mtl`, `rock.ply`, `rock.stl`, or the smallest that keeps everything.
  Lights and a camera move the words add travel in it (glTF lights, the camera's animation).
- `rock__mesh.glb` when the words say Mixxer (or a song, a visual, a VJ loop): one triangle mesh with
  vertex colours, Y-up, no normals, the profile Mixxer's "Your Object" loads. A mesh that came from a
  photo also gets `rock__photo.png` for Mixxer's "Your Picture". A Mixxer file holds the mesh only (Mixxer
  has its own lights and camera moves); the reply says so when the words asked for lights.
- A size limit in KB or MB ("smaller than 8 MB for mixxer", "under 500kb") runs the shrink recipe: it
  decimates until the file fits. File words without a number ("the file is too big") give the smallest
  file; they never shrink the model itself.
- `wraith.glb` for "3D text that says WRAITH"; `sphere.glb` for "a red sphere 2 m wide";
  `rock__camera.json` for "export the camera move for Blender"; `rock_preview.png`, `rock_views.png`,
  `rock_turntable.gif` for a render, a views sheet or a turntable.

## How it works

`run.py` (standard library, Chimera's own Python) finds Chimera3D and runs, in Chimera3D's `.venv`:

    python -m chimera3d do 'open "<file>"; ask "<words>" --out <folder> --opts <options>' --scene <name>.c3d --json

`ask` reads the words with fixed rules (`chimera3d/words.py`, no AI) and runs plain Chimera3D commands:
"decimate it to 5k triangles, 2 metres tall, red, export for mixxer" becomes `decimate rock 5000`,
`fit rock 2 height`, `color rock red`, `export rock__mesh.glb mixxer --obj rock`. Progress lines show
each command as it runs. Inside Chimera's sandbox Chimera3D writes only into the run folder and this
Head's cache (`CHIMERA3D_DATA=<cache>/data`). Command lines in the words (`c3d ...`, `views ~/x.png`,
`recipe logo HI out=~/x`) are read like other words: their files land in the run folder, and lines that
download or run other commands (`models fetch`, `agent`) are not run.

The reply says what each command did, the files with their sizes (1024 bytes a KB, as Chimera's chat
counts), and what was not done: "Not done (not understood): ..." for the parts of the request no rule
read, "Words not used: ..." for words left over, and the notes (a Mixxer file without the lights, a size
limit to give).

## Naming a model instead of attaching it

A chat attaches only pictures to a Head. When nothing is attached and the edit needs a model, the Head looks
for a model named in the words in the folders listed in `model-folders.txt` beside `run.py` (one folder a
line; `{data}` is Chimera3D's data folder, `~` your home; five levels deep; default: `{data}/out` and
`~/Downloads`). "decimate test_photo__mesh to 20k triangles and export for mixxer" then edits
`test_photo__mesh.glb` from one of them, and the reply ends with "Used test_photo__mesh.glb from <folder>".
The probe lists these folders in `sandbox.read` (read-only). Chimera keeps this Head to your own computers
(`"lend": false` in `plugin.json`) until you tick it in Settings > Heads. Once it is lent, anyone it is lent
to can ask for a model from these folders by name and get the edited copy back, and a name that isn't found
is answered with these folders and up to six file names in them: list only folders you are happy to share
from, or delete the lines. Chimera's own chat files live in Chimera's data folder, which Chimera never lets a Head
read: save a splat-gen result into one of the folders first. `heads/install.sh` keeps an edited
`model-folders.txt`.

## Options (read from the words)

A small model on this computer may fill `op`, `triangles`, `percent`, `size_m`, `degrees`, `axis`,
`color`, `text`, `shape`, `format` from the words. The words win: options only fill what the words left
open, and an option whose words are not in the request is dropped (small models fill options nobody
asked for). `op` is used only when the words ask for that kind of edit, and never for a question.
Programs can send exact Chimera3D lines instead: `"options": {"commands": ["decimate rock 0.3",
"ground rock"], "format": "smallest"}` (one string with `;` between lines works too; `{input}` and `{out}`
are replaced by the file and the result folder).

## Needs

Chimera3D in `~/Desktop/Chimera3D` (or `$CHIMERA3D_HOME`, or where `heads/install.sh` ran) with its
`.venv` (numpy, Pillow). No network, no GPU, no models. The probe lists Chimera3D, its `.venv`, the
`.venv`'s real base Python and the model folders in `sandbox.read`.

## Install

    ~/Desktop/Chimera3D/heads/install.sh mesh-tweaks

## Try it without Chimera's chat

    printf '%s' '{"request":"make 3d text that says \"WRAITH\" in gold"}' | \
      /Applications/Chimera.app/Contents/MacOS/chimera --data-dir /tmp/c3d-test --plugin-test ~/Desktop/Chimera3D/heads/mesh-tweaks --plugin-out /tmp/c3d-out

(`printf '%s'` prints the JSON as written in bash, sh and zsh; a JSON string as printf's format loses its
`\"` in bash.) On this Mac (M4 Pro, 24 GB, 2026-12-06): 0.3 s for text, a 16k-triangle decimate + resize +
colour + Mixxer export, or an OBJ conversion, inside the sandbox.

## Known limits

- Chimera 1.1.0's chat can attach only pictures to a Head, so a GLB reaches this Head from a program (a
  `run_plugin` step), Settings > Heads > Try, `chimera --plugin-test`, or by its name from the model
  folders. From a chat it can still make 3D text and shapes.
- One request is one run: there is no "the model above" in Chimera yet, so "now make it blue" after a reply
  does not send the last GLB back here (name the file instead, once it is in a model folder).
- The word rules give one fixed reading to ambiguous words: "twice as wide" stretches the width only,
  "twice as big" all three sides; "upside down" turns it about the axis it faces along; a request with no
  edit at all is refused with the words it does understand.

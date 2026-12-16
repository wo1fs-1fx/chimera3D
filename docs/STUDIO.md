# Chimera3D Studio

The Studio is the window for **people**: open what agents made with Chimera3D (a scene, or a model file from Chimera's
chat), look at it in 3D, and fix the small things by hand: turn a model the right way up, delete a stray floor, recolour,
change a material, set the lights, then save it back or export it for Mixxer and Blender.

Agents keep using the terminal (`c3d`, Chimera3D.app, the Heads). The Studio never changes anything agents see: every
change it makes is an ordinary Chimera3D command line, run by the same code (`chimera3d.cli.run_lines`), so a scene
edited by hand is exactly what an agent would have made with those commands. The History panel lists the lines.

## Starting it

| how | what you get |
|---|---|
| **Chimera3D Studio.app** (`.venv/bin/python tools/make_mac_app.py`) | its own window; Open With for .c3d .glb .gltf .obj .ply .stl .spz .splat; drop files on it; `chimera3d://open?file=<path>` |
| `python -m chimera3d.studio [FILE]` (from this folder, with `PYTHONPATH=.` or the .venv) | the same page in your browser |

Without a file it opens the **agents' scene** (`<data>/scenes/scene.c3d`, the one `c3d` and Chimera3D.app use), and
shows what an agent does there as it happens. Options: `--scene PATH`, `--port N` (default: any free port),
`--no-browser` (does not open the browser), `--allow-origin URL` (embedding, below), `--parent-pipe` (stop when stdin
closes), `--token T`.

The page needs the run's key (token), a new random one each run. To choose it yourself set `C3D_STUDIO_TOKEN`
(`--token T` works too, but other accounts on the computer can read a program's arguments in the process list). The
key never goes into a program's arguments when the browser opens: on a Mac without `$BROWSER`, the address reaches your
default browser through osascript's input; with `$BROWSER` set (or if that fails) and on other systems, the browser
opens a file only you can read (removed after 30 s) that leads to the page. In every mode the page's address with its
key is also printed in the terminal (`Chimera3D Studio: <url>#token=<key>`), to open it in another browser.

**In the app**, View > Reload loads the page again. If the app's server stops (it crashed, or was told to stop), the
window shows its log and offers to start it again; Reload does the same. A server that has not started after 90
seconds (a big agents' scene on a slow drive) is still waited for: the window says so and opens the page when it is
ready, and from then on Reload starts a new one instead (before 90 seconds Reload waits for it too). The app is started by Finder or the Dock, so it does not see variables set
in a shell (`CHIMERA_DATA`, `CHIMERA3D_DATA`, `C3D_SCENE` ...). To give it one, run for example
`launchctl setenv CHIMERA_DATA "<Chimera's data folder>"`, then quit and reopen Chimera3D Studio (it lasts until you
log out).

## Documents

* **A scene** (`.c3d`, such as the agents' scene): changes save as you make them, like agents' commands.
* **A model file** (`.glb .gltf .obj .ply .stl .spz .splat`): it opens into a working scene of the Studio's own
  (`<data>/scenes/studio/.run<pid>-<id>/<name>-<hash>.c3d`, removed when another document opens or the Studio stops;
  one a crash left behind goes the next time a model opens). **Save** writes your changes back to the file in the same
  format (a Mixxer file, `<name>__mesh.glb`, stays a Mixxer file). Until then the title shows it unsaved (in the app,
  a dot in the window's close button), and the page or the app asks before you leave it, close the window or quit.
  * Save keeps the names a game finds its parts by: each part is written under the name it had in the file (a part
    called something generic, like the `asset` of Chimera's props, opens under the file's name, `crate`, and is
    written back as `asset`). A renamed part is written under its new name, and a copy (duplicate, array) under its
    own. Names stay unique in a file: parts that would share one (four `Wheel`s in the file, or an imported `rock`
    beside a `rock` of yours) are written under the scene's names (`Wheel`, `Wheel2` ...).
  * The base-colour picture keeps its own bytes (a WebP stays WebP, so the file does not grow). Save does not keep
    everything a game file can hold: normal and occlusion maps are left out, metal/rough and emission maps become
    single values, and pictures are written with smooth, repeating sampling (pixel-art and clamped pictures change).
  * The answer names no target (`exported crate: glb 503.8 KB`) unless it is a Mixxer file (`for mixxer`).
  * If the format cannot hold some objects (a light or a camera in .obj .stl .ply .spz, points in .stl), Save says
    which are not in the file and the document stays unsaved: Save As .glb keeps everything.
  * If the file changed on disk since it was opened or saved (an agent wrote it), Save asks before replacing it. It
    looks at the file again right before it replaces it: one that changed after Save looked is not written over, and
    Save asks about it. Nothing else writes the open file unasked: an Export, or a line typed in the command box, that would write over it
    asks first (or is stopped before it writes, and says why), even when nothing changed on disk, because it would
    write only what it exports (Save writes the whole document). A model that has no file yet (a Chimera result before
    its first Save) has nothing to write over: an export there just makes the file, and the document stays unsaved.
    An answer applies only to the document it was asked about. When another document opens (by you, another client,
    or an embedding page), a question about the one before closes as if cancelled, one still waiting is never shown,
    and a toast about it goes; the page says so once. Every request that answers a question (Replace it, Save's and
    Export's Replace, Save As and its Replace, the Mac save panel's answer) names its document, and the server writes
    nothing when another one is open by then. The Replace of Save, of Export and of the command box also answers the
    file as its question saw it: if the file changed on disk again before the answer (even while the run that asked
    was still going), nothing is written and the question comes back titled "<name> changed on disk again" (the
    command box's toast says so too). So does Save As's Replace. Only the Mac save panel's own Replace, which comes
    before any question of the Studio's, replaces whatever is at the path you chose (except a glTF with a skeleton:
    below), unless the file changes while it is being written.
    Your own Save As does not count as another document: what was made for the document before it (a colour, a look,
    a question, a second Save As started meanwhile, the quit question's Save) carries on in it under its new name,
    until another document is opened (reopening the document you saved from counts: from then on, what is made for it
    is for it alone). A Replace stays tied to the exact file it was asked about, so after a Save As it does nothing.
  * A rigged model (a .glb or .gltf with a skeleton) opens in its rest pose and keeps its skeleton and animations
    (docs/ARCHITECTURE.md, Rigs): moving, fitting, grounding or decimating it keeps them, and Save writes them back,
    so Save asks nothing more than for any model ("opened hero.glb: Save writes your changes back to it, with its
    skeleton (65 bones) and 20 animations"). It asks only when writing over the file would lose some of its skeleton:
    the document no longer has it (after `unrig`, or an edit that dropped it: "Replace <name> with a plain mesh?"),
    the file has what Chimera3D does not keep ("Replace <name>?", saying what is lost: animations that move morph
    targets, saying how many keep whole; shape keys (morph targets) even when no animation moves them; a mesh,
    camera or light hung on a bone, such as a sword in a hand, which opens as a still object), or the document holds
    another skeleton. Such a loss is for good (the Studio's Undo covers the scene, not the
    file), so it asks even with no changes; Save As keeps the file as it is and saves your work under another name.
    Every other question about writing over such a file (it changed on disk, an Export or a command-box line over
    it, Save As onto it, the Mac save panel's Replace included) says so too, and its Replace holds only for the file
    as that question saw it. The same goes for any other rigged glTF the Studio would write over, in any document:
    an Export whose name is taken by one it would lose some of (an export is named after its object, so a rigged
    file imported into a scene, made static and exported again lands on itself) asks first ("Write a plain mesh
    over <name>?", or "Write over <name>?" when the export has a skeleton of its own); cancel and export under
    another name to keep it. A line typed in the command box that would write over one is stopped before it writes,
    and its message says why, with Replace it. One command that would write over several such files asks about
    each in turn: each Replace answers its own question and keeps the answers given before. (Whether the written
    file holds the skeleton is read from what is being written: its bone names and animation names, or counts where
    they have none.) (An animated model without a skeleton is not asked about, nor are the shape keys of one.)
  * An .obj gives an object without a material `usemtl (null)` (a plain grey), so it never takes the material of the
    object written before it.
* **From Chimera**: Open > Chimera chats (in the app: File > Open from Chimera…) lists the 3D results Heads returned in
  Chimera's chats, newest first. The Studio opens a copy (it never writes into Chimera's folder); **Save** writes it to
  `<data>/out/<name>`, where the mesh-tweaks Head finds a model by its name ("decimate goblin to 20k triangles for
  mixxer"). If that file is already there (you saved this result before), Save asks before replacing it: open it from
  Open > Chimera3D exports to go on with those changes. While the Studio is open, a new 3D result in any Chimera chat
  pops up with an Open button. When the Studio finds no Chimera chats, Open from Chimera says where it looked (see the
  end of this page).
* **Save As** writes a copy under another name or format (`.c3d`: the whole scene; a model format: a model file), which
  the Studio then edits. It asks once before replacing a file that is there (and, for a glTF whose skeleton or
  animations it would lose, says what would be lost, even after the Mac save panel's own Replace). If the file was written but the Studio could
  not open it next (its data drive went away), it says so and goes on editing the document it had. Saved from a scene
  into a format that cannot hold everything (a light in an .obj), it says which objects are not in the file and that
  the scene you saved from still has them, with a way to open that scene again.

The Studio writes its files in one go (a temporary copy, then a rename), as c3d does: a crash can leave a
`.<name>.<random>.studio-tmp` or `.c3d_<random>.tmp` file beside one, which is safe to delete. A file it replaces
keeps its permissions when it is yours (Save, Save As, edits, Undo, and c3d's own undo levels beside a scene alike),
and its group when you belong to that group; when you do not, the group gets no more than everyone else. A new file,
or one that belonged to another account, is readable by you only (0600). Setuid and setgid bits never come along,
and nothing is written through a link put beside a scene. If the open scene file itself is replaced by a link from
outside the Studio, the Studio neither reads nor writes through it: it says so, shows and runs nothing, and Undo (the
button too) puts the scene back as the Studio last saw it, your edits kept (if the link came right after a step,
before the Studio could keep a copy of it: as it was before that step); an Undo of one exact step is refused then. The
Studio never opens a file through a link: a scene or model you open through a link is opened as the file it points to,
and edited and saved there; a link to the agents' scene opens the agents' scene itself; and when the agents' scene has
become a link, the Studio does not open it, and a start with no file (the app's) stops with that message: remove the
link (the next c3d command makes a real scene there), then start again. On Windows only the read-only flag
exists, and the new file is always writable.

Undo and redo go back up to 40 steps (copies kept in `<data>/scratch/studio/`, removed when the Studio closes); a
change an agent makes while you watch is a step too. These are the Studio's own copies, not c3d's `.undoN` levels, so
`c3d undo` in the terminal goes back over c3d's own saves only. Opening another document starts a new history; opening
the scene that is already open (the Agents' scene button, or Open with its path) keeps it, and if its file was removed
meanwhile, it becomes an empty scene again and Undo brings back what it held. If the Studio cannot keep an undo copy
after a step (its data drive is full), it says so: Undo still takes that step back, but Redo can bring it back only if
the Studio can write its copies again by then.

**Quitting the app** with unsaved changes to a model file (or logging out, restarting, shutting down) asks Save, Don't
Save or Cancel. It first waits for anything still on its way (an edit made while a Save, Export or Render ran); if that
takes more than 15 seconds it says the Studio is not answering (Cancel or Quit Anyway), and goes on by itself if the
command ends while that question is open (also after the window is reloaded or its page crashes; not if the Studio
server itself stops). Save keeps the quit (or the logout) waiting until the file is written, checks
once more for a change made meanwhile, and then goes on; when it is not saved (you cancelled a question, the format
left objects out, or it failed) the app stays open and says why. If writing takes more than a minute, or Save's own
question (a file that changed on disk, or "Replace the file? Some or all of its rig would be lost") waits that long for your answer, the quit
(or the logout) is called off so the Mac is not held up, and the window's title says it is still saving (or waiting for
your answer): once the file is written the app quits, asking first if you changed something meanwhile (a quit you
started since decides instead). If
the window is reloaded while a quit waits for a Save, the server takes the Save over (asking first if the file changed
on disk or has a skeleton it would lose: Replace It replaces only the file as that question saw it; if the file changes again the app asks again, and
if another document was opened meanwhile nothing is saved and the quit is called off) and otherwise the quit goes on;
after the minute, a Reload saves nothing more, and the app quits only if the file had
already been written (asking first if you changed something). If the page has a question of its own open (for example
"Replace its own colours?"), the quit is called off so you can answer it first. While the app waits to quit, the
window stays usable: the page answers once everything on its way has run, including changes made after you chose
Quit (an edit, Undo or Duplicate from the menu, a value typed in a field). A colour waiting for its turn is waited for
too; the quit is called off only when a question is on screen to answer, and a long wait shows the app's 'not
answering' sheet, which goes on by itself once the page answers; if you quit again while the first check is still
waiting (after Cancel on 'not answering'), the second quit gets the same answer when it comes. The quit question's Save writes only the document
it named: if another document was opened meanwhile, nothing is saved, and the app stays open and says so. If the
window's page went away during the Save and another document is open by then (not counting your own Save As, which
keeps naming the same document), the app cannot tell whether your changes were saved first: within the minute it says
so, names the document that is open now, and stays open; after it, it just stays open. Closing the
window while a quit waits only brings the window forward.

The page's settings (panel sizes, view options, the command box's history and the like) are kept by the server in
`<data>/scenes/studio/prefs.json`, so they come back in the app and in any browser (the app keeps no web data of its
own between launches). Numbers JSON cannot carry (NaN, Infinity) are refused there.

## What you can do

* **Look**: orbit (drag), pan (right- or middle-drag, or Shift-drag), zoom (wheel or pinch); F frames the selection,
  Home or A frames everything; 1 3 7 front, right, top (Ctrl: back, left, bottom), 5 perspective/orthographic, 0
  through the camera.
* **Select**: click in the view or the outliner (Shift adds); Esc clears.
* **Move, turn, resize**: drag the gizmo's arrows, rings or handles (Cmd/Ctrl snaps to 0.1 m, 15 degrees, 0.1x; Shift is
  finer), or type numbers in the Transform fields, or press G, R or S in the view then X, Y or Z to keep to one axis
  (Shift+X: the other two; type a number for an exact amount; click or Enter to finish, Esc to cancel). Turning and
  resizing keep an object that stands on the floor on the floor, as the commands do. A turn goes around the object's
  origin when that lies on it (an imported prop's grip or base, as in Blender), else around its middle, as `rotate`
  does; the move and turn gizmos sit there, the resize gizmo in the middle of its box. Typed into the Scale field, a
  turned object resizes along its own axes (`scale <obj> x,y,z --local`). The gizmo's handles and S then X, Y or Z
  resize along the world axes they show (`scale <obj> x,y,z`): on a turned object that slants it, and the slant is
  baked into its shape, as the preview shows. To stretch a turned object along its own sides, use the Scale field. An
  even resize (the gizmo's ring, or S with no axis) never slants anything.
* **Fix**: delete (Delete key), duplicate (Cmd/Ctrl+D), rename, hide; put on the floor (`ground --force`: a part
  resting on another goes down too), centre, fit to a size; cut away a floor or a slab with a plane (Cut: pick the
  axis, slide the plane, keep above or below; it cuts exactly where the plane is shown, `cut ... --force`, without
  the checks a typed cut gets); split loose parts;
  clean, weld, fill holes, smooth, fix normals, decimate; for points: point size, thin, denoise, crop.
* **Look and light**: colour (replaces the colours of a photo mesh, point cloud or splats: the Studio asks first. A
  colour or look applies to the objects selected when you picked it, in that document; if it has to wait, because a
  question is open or the colour before it is still being applied, it is decided when its turn comes, from what those
  objects then show. Objects removed meanwhile are left out, and if none is left the page says so),
  material presets (matte glossy plastic metal chrome gold glass emissive neon toon unlit; chrome and gold bring their
  own colour, so the Studio asks first on a mesh with colours of its own: they remove an image texture and turn vertex
  colours off; the other looks keep a texture), world colour and strength, light rigs
  (studio soft rim club neon sunset dark), lights (add, power, colour, size, angle), a camera's lens (the camera renders
  use stays the same: `camera <name> --lens <mm> --keep-active`).
* **Rig** (a rigged mesh, with the skeleton, weights and animations it keeps: chimera3d/rig.py; the edits:
  chimera3d/rig_edit.py): the Rig section has four views. **Look** is the plain view: the mesh as it is kept, exported
  and saved (its rest pose). **Pose** plays an animation (or shows the rest pose, the T-pose they start from), skinned
  in the page. **Bones** shows the skeleton and the mesh as it was bound to it: drag a joint and the bone above it
  swings about its own joint (Turn), or the joint itself moves (Move joint: the pivot moves, the mesh stays), each a
  `bone` command; with a bone picked, R or G does the same from the keyboard (X, Y, Z keep to an axis, click or Enter
  keeps it, Esc cancels), and the panel's buttons turn by 5 degrees or move by 1 cm. A turned bone fits the skeleton
  into the mesh: the animations stay as they are, and the rest pose (Look, Pose) bends the mesh to the bones. **Weights**
  colours the mesh as bound by the picked bone's weights and paints them (a drag paints; Shift-click picks a joint; each
  stroke is one `weights ... paint` command), works them out from the bones (`weights auto`: bone heat), smooths them,
  gives a bone's weights to its parent or takes its children's (a mitten hand), and copies one side onto the other.
  **Both sides** mirrors every bone edit and stroke (hand_l and hand_r). **Straighten into the rest pose** binds the
  mesh in the T-pose the fitted bones bend it into (an A-pose character: fit the arm bones down onto the arms, weights
  from bones, straighten). Save writes the rigged file back (skeleton, weights, animations, node names), fitted or
  straightened. Every mesh of one character (one skeleton) changes with a bone edit. The bone and weights commands
  are for people: the agent's models are not offered them.
* **Add**: shapes, 3D text, lights, a camera.
* **Out**: Export the whole scene (or only the selected object) for Blender, Mixxer or the web, into `<data>/out` (in
  the app, File > Export exports the whole scene); an export that would write over the model file you have open asks
  first. Render a preview with Chimera3D's own renderer; Show in Finder.
* **Type**: the command box at the bottom runs any `c3d` line on the open scene (not `agent` or `models`: those stay in
  the terminal). A line that would write over the model file you have open is stopped before it writes, and says why.

## For other harnesses

The Studio is a small local web app: start the server, read its ready line, then show the page and/or call the API.

```
python -m chimera3d.studio [FILE] --no-browser --port 0 [--parent-pipe] [--allow-origin http://localhost:5173]
-> CHIMERA3D_STUDIO {"url": "http://127.0.0.1:52817/", "token": "...", "pid": 4242, "version": "0.1.0"}
```

(Set `C3D_STUDIO_TOKEN` in its environment to choose the token.)

* **Show it**: in a browser tab or a WebView, load `url + "#token=" + token`. In an `<iframe>`, load
  `url + "?embed=1#token=" + token` and start the server with `--allow-origin <your page's origin>` (which lets that
  origin frame the page and also lets its own API calls through CORS).
* **Drive it**: every `/api/` call needs the token in the header `X-C3D-Token: <token>`. A GET may give `?token=`
  instead where a header cannot be set (EventSource, `<img>`); a POST takes it only in the header, with a JSON body
  (`Content-Type: application/json`, a `Content-Length` of plain digits: `+0` is refused with 400). The server listens
  on 127.0.0.1 only and checks the Host header. A request's line, headers and POST body must arrive within 20 s, and
  any single read or write within 30 s; with 64 connections open, the oldest one that has not shown the token is closed
  to make room (connections that showed it keep their place; a newcomer is turned away only when all of them have). A
  request on a connection closed that way never runs, so it is safe to send again.

| call | does |
|---|---|
| `GET /api/state` | the document (`doc`: kind, name, source, scene, dirty, version, can_undo, can_redo, problem, source_conflict, was (its keys before your own Save As, newest last; cleared when another document opens) ...), the scene summary (objects with transforms, bounds, world matrices, materials, lights, cameras; `name_in_file`: what the file it came from calls an object, where that differs, and what a written glTF calls it; `rig` on a mesh whose skeleton is kept: `{bones, parents, mirror, clips: [{name, start, end}], fitted, leaves}`, its skin's bone names, each bone's parent and other side as bone numbers, the animations, the bones fitted since it was bound and the end markers: a harness can tell from `rig.bones` that the Studio keeps the skeleton), menus, `history` (below), `copy`, `places`, `chimera_looked` |
| `GET /api/geometry/<object>[?max=N]` | one object's geometry: a small binary format (`chimera3d/studio/geometry.py` describes it; a rigged mesh's also carries its skin, skeleton and animations for the Rig section, and the mesh as bound when that is not its rest pose) |
| `GET /api/image/<name>` | one of the scene's pictures (textures), typed by its bytes (png, jpeg, webp, gif; else `application/octet-stream`) |
| `GET /api/file?path=` | a file this run wrote, or one under `<data>/renders` or `<data>/out` (to show a render) |
| `GET /api/files?where=recent\|out\|chimera\|downloads\|home` | scenes and models to open; `?path=<folder>` lists that folder (`~` works; the reply's `folder` is absolute) |
| `GET /api/chimera` | Chimera's data folder and the 3D results in its chats |
| `GET /api/events?token=` | Server-Sent Events (below) |
| `GET /api/ping` | the server's version and the document's version |
| `GET /api/prefs`, `POST /api/prefs {"prefs": {...}}` | the page's settings: one JSON object that POST replaces, up to 64 KB as UTF-8 JSON (over that the oldest `cmd-history` lines go first; the reply's `trimmed` says how many). NaN and Infinity are refused (GET never returns them: null instead), and so are settings nested more than 32 levels deep (GET reads a hand-edited file nested deeper as `{}`). The object belongs to the page: send it back as you got it, or `{"prefs": {}}` to reset the page's settings |
| `POST /api/run {"lines": ["rotate rock x 90", "ground rock"], "by"?, "force"?, "doc"?, "seen"?, "answers"?}` | run command lines (one undo step); returns each line's result. For a model document, a line that would write over the open model file (export, save with a model extension, a recipe ...) is stopped before it writes: `{ok: false, conflict: "changed" \| "exists" \| "open", path, message}` (`open`: nothing changed on disk, but it would write only part of the document over it; a model with no file yet is not stopped); `force: true` lets it, and the document then stays unsaved. Such a refusal also carries `seen` (the file on disk as it was then): `force` sent with that `seen` holds only while the file is still so; otherwise nothing is written and the reply is the conflict as it is now, with a new `seen` (so a Replace given for one question never covers a newer file an agent wrote since). `doc` (`kind\|scene\|source` from `state.doc`, `null` for no source): run only while that document is the open one (a key it had before your own Save As, listed in `state.doc.was`, still names it, except for a forced request), else `{ok: false, stale: true}` and nothing runs (the page sends `doc` with Save, Save As, Export, Colour and Look, and with every forced request together with the refusal's `seen`, so a Replace never lands on a document another client opened meanwhile). Every reply carries `key`, the key of the document it ran on (also a refusal, and a lone `undo` line's), and a refusal of a forced request whose answer was about that very file (it changed again since the question) carries `again: true`. A refusal about a glTF with a skeleton that the written file would lose some of (its bones or animations, by name, or by count where they have none; or animations Chimera3D does not keep) carries `rig: {bones, animations, lost?, morphs?, props?, prop_names?, kept}` (`morphs`: meshes with shape keys, `props`/`prop_names`: meshes, cameras or lights hung on its bones, which no write keeps; `kept`: what the write keeps of it: `null` for a plain mesh, `{bones, animations}` for the same skeleton with these of its animations whole, `{bones, animations, other: true}` for another skeleton), and its message says so; `force` with no `seen` (and no `answers`) replaces anything but such a skeleton (the reply is the question about it). In any document, a line that would write over another glTF whose skeleton it would lose some of (an export's default name, a path typed) is stopped the same way: `{ok: false, conflict: "rig", path, seen, rig, message}`, and `force` with that `seen` writes it (changed since: refused again, with `again: true`); one it writes back whole is written without a question. One command that writes several such files is refused once per file: `answers` (`{path: seen}`, at most 64) answers all of them at once. A refusal of a forced request carries `answers` too: the ones sent, with each file the run already wrote over at its new state; the next Replace sends those (or the earlier ones when the reply has none) plus the refusal's own `path` and `seen`. A lone `seen` (no `answers`) answers the open model file's question, or another file's only when it is that file's state, so a command over several such files needs `answers`. Every check looks at the file again right before it is replaced. A reply may carry `note` (for example: the Studio could not keep an undo copy after this step) |
| `POST /api/undo {"version"?, "steps"?, "outside"?, "ids"?, "doc"?}` | undo. With `version`: only if the document is still at that version (else `{ok: false, stale: true}`); `doc` as for run. While the scene file is a link (`doc.problem` says so), a plain Undo (no `version`, `ids` or `outside`, `steps` 1) puts the scene back instead (`put_back: true`; nothing else is undone), and `version`, `ids`, `outside` or more `steps` are refused with `stale: true`; `steps` (1-40) undoes several; `outside: true` only changes made outside the Studio; `ids` (history ids, oldest first) exactly the newest steps that have those ids (else `stale`) |
| `POST /api/redo {"version"?, "doc"?}` | redo (`version` and `doc` as for undo) |
| `POST /api/open {"path": "/abs/file.glb"}` | open a scene or model (or a Chimera result, below); the scene already open keeps its history (`already: true`), also when its file was removed meanwhile (an empty scene, as an undo step). A glTF with a skeleton: `rig: {bones, animations, lost?, morphs?, props?, prop_names?, kept}` (`animations`: those that move the skeleton or anything Chimera3D does not keep; `lost`: those it does not keep whole, such as morph-target clips; `morphs`, `props` and `kept` as for run), and the message says what Save does with it: it writes the skeleton back ("with its skeleton (65 bones) and 20 animations"), or, when it would lose some, it asks before it writes over the file; for a Chimera result, Save keeps them in out (Chimera's own file is never written) |
| `POST /api/open-agents` | open the agents' scene |
| `POST /api/save {"force"?, "doc"?, "seen"?}` | write the model back. When the file on disk is not the one opened or last saved: `{ok: false, conflict: "changed" \| "exists", path, message}`; when it is, but it is a glTF with a skeleton the written file would lose some of (the document is static now, the file has animations, shape keys or things hung on its bones that Chimera3D does not keep, or another skeleton): `conflict: "rig"`; `force: true` replaces it (such a skeleton only with the reply's `seen`). Every conflict reply about a file with a skeleton it would lose carries `rig: {bones, animations, lost?, morphs?, props?, prop_names?, kept}`. The conflict reply also carries `seen` (the file as the question describes it) and `key`, and `force` with `seen` holds only as for run. Save looks at the file again right before it replaces it: one that changed after Save looked is not written over, and the reply is the question about it as it is then (with `again: true` for a forced save). `left_out: [names]`: the format cannot hold those objects; the file is written but the document stays unsaved. `doc` as for run |
| `POST /api/save-as {"path", "replace"?, "doc"?, "seen"?}` | save under another name or format; a file that is there is replaced only with `replace: true` (else `{ok: false, exists: true, path, seen, message}`). `replace` sent with that `seen` holds only while the file is still so (changed since: refused again with `again: true` and a new `seen`); `replace` alone (a save panel's own Replace) replaces whatever is there, except a glTF with a skeleton the written file would lose some of, which is replaced only with `replace: true` and the `seen` of the refusal about it, `{ok: false, exists: true, rig: {bones, animations, lost?, morphs?, props?, prop_names?, kept}, seen, path, message}`. A file that changed after Save As looked at it (it looks again right before it writes) is not written over: `{ok: false, exists: true, seen, ...}` (with `again: true` when `replace` was sent). `{ok: false, written: true, path}`: the file was written but the Studio could not open it, and goes on with the document it had. `left_out` as for save. From a scene into a format that cannot hold everything: `not_in_file: [names]` and `kept_in` (the scene that still holds them) instead of `left_out`; the Studio now edits the written file, which is saved. `doc` as for run |
| `POST /api/export {"target": "mixxer", "obj"?, "path"?, "format"?, "force"?, "doc"?, "seen"?, "answers"?}` | export into `<data>/out`: runs `export [path] --target T [--obj O] [--format F]` (whole scene without `obj`). For a model document, an export that would write over the open model file is stopped before it writes there: `{ok: false, conflict: "changed" \| "exists" \| "open", path, message}` (and `rig`) as for run (files the export wrote before that one stay); `force: true` with the refusal's `seen` lets it replace the file, and the document then stays unsaved. In any document, an export that would write over another glTF whose skeleton it would lose some of is stopped as for run (`conflict: "rig"`), and `force: true` with that refusal's `seen` lets it. `doc`, `seen`, `answers` and the reply's `key` as for run |
| `POST /api/render {"view": "front", "size": 1024}` | a preview picture (`files[0]`), shown with `GET /api/file?path=` |
| `POST /api/reveal {"path"}` | show a file in Finder (or the system's file manager) |
| `POST /api/shutdown` | stop the server |

Replies to run, undo, redo, open, save, save-as, export and render carry `doc` (the document after the call); Save and
Save As replies also carry `version`, the document's version right after the save. A Chimera result opens with
`{"path": "chimera:<chat>/<file>"}`, the `path` `GET /api/files?where=chimera` lists. The page changes a camera's lens
with `camera <name> --lens <mm> --keep-active`, which leaves the camera renders use as it is (a new camera made with
`--keep-active` does not become it either, unless the scene had no camera).

* **Events** (`GET /api/events?token=`): `hello` {version, problem, source_conflict}; `changed` {version, by: studio,
  outside, undo, redo, or the `by` a `/api/run` call gave; with `outside`, also `id`, that step's history id};
  `opened` {version}; `saved` {version, path}; `history` {id, version} after every history entry; `problem` {version,
  problem} when the scene file cannot be read or is gone (problem null: it is fine again), and {version, problem,
  source_conflict} when the model file on disk stops or starts matching the document; `chimera-result` {ref, name,
  plugin, title, bytes} for a new 3D result in a Chimera chat. A stream that (re)connects cannot know what changed
  while it was away: read `/api/state` after every `hello`.
* **History**: `state.history` is the last 80 entries, newest last (`history_older` says how many older ones the server
  still has or has dropped; it keeps the last 2000). An entry is `{id, time, by, kind, lines, line_ok, ok, messages,
  changed, undone}`. kind: `edit` (Studio or API lines), `outside` (an agent's change; no lines), `undo`, `redo`,
  `file` (open, save, export; a removed scene made again). line_ok, per line: true (ran and kept), false (failed, a
  write stopped over the open model file included, or not kept because saving failed), null (never ran). changed: it changed the scene (an undo step); undone: that step is undone now. An undo of
  several steps has one line per step and its message on the last. `state.copy` is `{lines, cut}`: every line of this
  session the History panel's Copy copies (the edits that changed the scene and are not undone, only the lines that ran
  and were kept, oldest first), over all the entries the server keeps; cut: some were dropped (more than 2000 entries).
* **In an iframe** loaded with `?embed=1`, the page talks to its parent with `postMessage`. It sends
  `{source: "chimera3d-studio", type, ...}`: `ready` and `changed` {version, doc}, `selected` {names, name},
  `saved` {path}, and `ran` {ok, message} (the answer to a `run`). It takes `{type: "open", path}`,
  `{type: "run", lines}` and `{type: "select", name}` from the parent window only, and only when the parent's origin
  was given with `--allow-origin`. A `select` finds names as a `run` line does: an object's own name (in any case),
  else a part as its file names it (`asset` for a crate.glb whose object is `crate`: the one object with that
  `name_in_file`).
* **On a Mac**, `open "chimera3d://open?file=/path/to/model.glb"` opens a file in Chimera3D Studio.app.

The Studio reads Chimera's chats read-only, from `<Chimera data>/sessions`. `<Chimera data>` is
`~/Library/Application Support/Chimera` on a Mac (`%APPDATA%\Chimera` on Windows, `~/.config/Chimera` on Linux), or
`$CHIMERA_DATA` when it is set: the folder Chimera runs with (its `--data-dir`), the one that holds `sessions/`, not
`sessions` itself. When it finds no chats there, `state.chimera_looked` names the folder it looked in. Chimera3D
Studio.app does not see shell variables: use `launchctl setenv CHIMERA_DATA "<that folder>"` (above). Chimera itself
needs no change.

# photo-to-mixxer: photo -> Mixxer mesh + photo, points and splats for Blender, a Mixxer loader
# param: image  photo file: .jpg .png .webp
# param: size=2  longest side in metres
# param: detail=normal|draft|high  draft is fast, high is dense
# param: splat=spz|ply  splat file: spz = small (about 8x), ply = the standard 3DGS file
# param: out=auto  folder for the files (auto = out/<photo name>/)
# param: draco=no|yes  yes: a Draco-compressed Mixxer mesh (smaller; Blender must be on this computer)
# example: recipe photo-to-mixxer cat.jpg
# writes: several files
"""photo-to-mixxer: one photo -> everything a job ships (docs/research/mixxer-ingest.md 6.2):

  <slug>__mesh.glb            Mixxer "Your Object" (Memory Scan, Point Cloud Scan); plain Blender too
  <slug>__photo.png           Mixxer "Your Picture" (Memory Scan, Memory Smear, holograms)
  <slug>__points.ply          Blender: Chimera Splat > Import Point Cloud (Blender's own PLY import gives
                              loose vertices, which render nothing)
  <slug>__splat.spz / .ply    Blender with the Chimera Splat extension (reads both), splat viewers; SPZ is
                              the default: about 8x smaller (splat=ply for the standard 3DGS file)
  <slug>__load_in_mixxer.py   run inside Mixxer (a song open): puts on Memory Scan, loads the two files
  <slug>__preview.png         a 2x2 picture sheet to check the result

Run again with the other splat format, the old splat file of this photo goes (the folder is what you send);
other files of an earlier run that this run did not write are named after the ship list.
"""
import os

from chimera3d.ops.recipes import photo_name, q, slug, tidy_written
from chimera3d.registry import C3DError

MIXXER_MAX_VERTS = 65535
BUDGET = 60000
CHIMERA_FILE_MAX = 31 * 1024 * 1024        # Chimera carries files up to 32 MiB each (keep a margin)

PURPOSE = {
    "mesh": "Mixxer Your Object (Memory Scan, Point Cloud Scan); Blender: import glTF",
    "photo": "Mixxer Your Picture (Memory Scan)",
    "points": "Blender: Chimera Splat > Import Point Cloud (Blender's own PLY import gives loose vertices, "
              "which render nothing)",
    "splat": "Blender: Chimera Splat > Import Splats; splat viewers",
    "loader": "run in Mixxer with a song open (Python console or MCP execute_blender_code)",
    "preview": "check picture: front, right, top, three-quarter",
}

LOADER = '''"""Load {slug} into Mixxer: Memory Scan with the depth mesh as Your Object and the photo as Your Picture.

Run it inside Mixxer with a song open: paste it into Mixxer's Python console, or send it through Mixxer's
MCP door (execute_blender_code). It uses Mixxer's agent kit (agent/mixxer_kit.py in your Mixxer folder).
Made by Chimera3D (recipe photo-to-mixxer). Moved the files? Change FOLDER (a copy of this file run
from beside them finds them too).
"""
import importlib
import os
import sys

import bpy

FOLDER = {folder!r}
MODEL = {mesh!r}            # Your Object
PICTURE = {photo!r}         # Your Picture
PRESET = 'CC_MEMORYSCAN'    # Memory Scan takes both; 'CC_POINTSCAN' takes the model only


def _folder():
    if os.path.isdir(FOLDER):
        return FOLDER
    here = globals().get('__file__')
    if here and os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(here)), MODEL)):
        return os.path.dirname(os.path.abspath(here))
    return FOLDER


def _kit():
    roots = [os.environ.get('MIXXER_HOME', '')] + [os.path.expanduser(p) for p in (
        '~/Desktop/Mixxer', '~/Mixxer', '~/Documents/Mixxer', '~/Developer/Mixxer')]
    for root in roots:
        agent = os.path.join(root, 'agent') if root else ''
        if agent and os.path.isfile(os.path.join(agent, 'mixxer_kit.py')):
            if agent not in sys.path:
                sys.path.insert(0, agent)
            import mixxer_kit
            return importlib.reload(mixxer_kit)
    raise RuntimeError('mixxer_kit.py not found: set MIXXER_HOME to your Mixxer folder (the one with agent/)')


def _image(path):
    """The image loaded from this file (by its path: an older picture may already have its name)."""
    want = os.path.normcase(os.path.abspath(path))
    hits = [im for im in bpy.data.images if im.filepath and
            os.path.normcase(os.path.abspath(bpy.path.abspath(im.filepath))) == want]
    return hits[-1] if hits else None


def load():
    folder = _folder()
    model, picture = os.path.join(folder, MODEL), os.path.join(folder, PICTURE)
    for f in (model, picture):
        if not os.path.isfile(f):
            return {{'error': f + ' is missing: copy the files to this Mac and set FOLDER'}}
    mk = _kit()
    on = mk.put_on(PRESET)
    if not on.get('put_on'):
        return {{'error': on.get('why') or ('could not put on ' + PRESET), 'preset': on}}
    out = {{'preset': on.get('label'),
           'model': mk._op(bpy.ops.mixxer.load_model, 'EXEC_DEFAULT', filepath=model),
           'picture': mk._op(bpy.ops.mixxer.load_picture, 'EXEC_DEFAULT', filepath=picture)}}
    img = _image(picture)
    if img is not None:
        if img.packed_file is None:
            try:
                img.pack()      # Mixxer links pictures by path: packed, a saved project keeps it
            except RuntimeError:
                pass
        out['picture_packed'] = img.packed_file is not None
    out['visualizers'] = [v.get('name') for v in mk.visualizers()]
    return out


result = load()
print(result)
'''


OTHER_SPLAT = {"ply": "spz", "spz": "ply"}


def _our_splat(path, fmt):
    """A splat file an earlier run wrote: a PLY with Chimera3D's header comment, or an SPZ (gzip)."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(512)
    except OSError:
        return False
    if fmt == "ply":
        return head.startswith(b"ply") and b"Created by Chimera3D" in head
    return head[:2] == b"\x1f\x8b"


def _size(n):
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n / (1024 * 1024):.1f} MB"


def run(r, p):
    image = r.image(p["image"])
    name = r.free_name(photo_name(image))
    res = r.run(f"photo {q(image)} all --name {q(name)} --detail {q(p['detail'])} --size {q(p['size'])}")
    d = res.data or {}
    mesh, points, splats = d.get("mesh"), d.get("points"), d.get("splats")
    if not mesh:
        raise C3DError(f"recipe photo-to-mixxer: the photo gave no mesh (too few pixels kept). try: "
                       f"recipe photo-to-mixxer {os.path.basename(image)} detail=high")
    s = slug(mesh)
    out = r.out_dir(s)
    r.run(f"clean {q(mesh)}")
    for o in (points, splats):
        if o:
            r.run(f"denoise {q(o)}")
    m = r.scene.objects[mesh].data
    if m.n_verts > MIXXER_MAX_VERTS:
        r.run(f"decimate {q(mesh)} {max(int(m.n_faces * BUDGET / m.n_verts * 0.97), 100)}")
    ship = []                                  # (file, what) in the order to send them
    exp = r.run(f"export {q(out)}/ mixxer --obj {q(mesh)}" + (" --draco" if p.get("draco") == "yes" else ""))
    for f in exp.files:
        base = os.path.basename(f)
        ship.append((f, "photo" if base.endswith("__photo.png") else "mesh"))
    if points:
        exp = r.run(f"export {q(os.path.join(out, s + '__points.ply'))} --obj {q(points)}")
        ship += [(f, "points") for f in exp.files]
    if splats:
        exp = r.run(f"export {q(os.path.join(out, s + '__splat.' + p['splat']))} --obj {q(splats)}")
        ship += [(f, "splat") for f in exp.files]
        old = os.path.join(out, f"{s}__splat.{OTHER_SPLAT[p['splat']]}")
        if os.path.isfile(old) and _our_splat(old, OTHER_SPLAT[p['splat']]):
            try:                               # an earlier run's other format: the folder is what you send
                os.remove(old)
                tidy_written([old])
                r.note(f"removed {os.path.basename(old)} of an earlier run (this run wrote .{p['splat']})")
            except OSError:
                pass
    names = {kind: os.path.basename(f) for f, kind in ship}
    if "mesh" in names and "photo" in names:
        text = LOADER.format(slug=s, folder=out, mesh=names["mesh"], photo=names["photo"])
        path = r.write_text(os.path.join(out, f"{s}__load_in_mixxer.py"), text)
        ship.append((path, "loader"))
        r.note(f"wrote {os.path.basename(path)}: puts on Memory Scan and loads the mesh and the photo")
    else:
        r.note("no Mixxer loader: the Mixxer export wrote no photo")
    # the check picture shows what the folder holds: other objects in the scene (an earlier run, an agent's own
    # objects) are hidden while it is drawn, then shown again
    mine = {n for n in (mesh, points, splats) if n}
    others = [o for o in r.scene.objects.values() if o.visible and o.name not in mine and
              o.kind in ("mesh", "points", "splats")]
    for o in others:
        o.visible = False
    try:
        prev = r.run(f"views {q(os.path.join(out, s + '__preview.png'))}")
    finally:
        for o in others:
            o.visible = True
    if others:
        r.note(f"the preview shows {s}'s files only ({len(others)} other object"
               f"{'' if len(others) == 1 else 's'} in the scene left out of it)")
    ship += [(f, "preview") for f in prev.files]
    total = sum(os.path.getsize(f) for f, _ in ship if os.path.isfile(f))
    r.note(f"ship ({_size(total)}, folder {out}):")
    for f, kind in ship:
        n = os.path.getsize(f) if os.path.isfile(f) else 0
        big = "  (over Chimera's 32 MB a file: try detail=draft)" if n > CHIMERA_FILE_MAX else ""
        r.note(f"  {os.path.basename(f)}  {_size(n)}  {PURPOSE[kind]}{big}")
    shipped = {os.path.abspath(f) for f, _ in ship}
    try:
        older = sorted(n for n in os.listdir(out) if n.startswith(s + "__") and
                       os.path.isfile(os.path.join(out, n)) and os.path.abspath(os.path.join(out, n)) not in shipped)
    except OSError:
        older = []
    if older:
        r.note("also in the folder, from an earlier run (not in the list above): " +
               ", ".join(f"{n} ({_size(os.path.getsize(os.path.join(out, n)))})" for n in older[:6]))

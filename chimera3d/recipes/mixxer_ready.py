# mixxer-ready: clean a model, fit it to 2 m (size=), export it for Mixxer, preview sheet
# param: file  model file (.glb .obj .ply .stl) or an object in the scene
# param: size=2  longest side in metres
# param: verts=60000  most vertices in the Mixxer file (uint16 indices go to 65,535)
# param: out=auto  folder for the files (auto = the out folder)
# param: draco=no|yes  yes: a Draco-compressed Mixxer mesh (smaller; Blender must be on this computer)
# example: recipe mixxer-ready rock.glb
# writes: Mixxer's own file names, like <name>__mesh.glb
"""mixxer-ready: what docs/research/mixxer-ingest.md asks of a "Your Object" model.

clean, weld, normals (meshes) -> decimate under the vertex budget -> centre on x/y -> bottom on the
floor -> longest side 2 m -> export --target mixxer (<slug>__mesh.glb, plus <slug>__photo.png for a
photo or textured mesh) -> a 2x2 preview sheet. Decimating moves vertices, so it comes before the
placing: the file's size and floor are exact. Points and splats skip the mesh steps; the Mixxer export
turns them into tiny triangles.
"""
from chimera3d.ops.recipes import photo_name, q
from chimera3d.registry import C3DError, number

MIXXER_MAX_VERTS = 65535


def run(r, p):
    try:
        budget = int(number(p["verts"], "int"))
    except (ValueError, OverflowError):
        raise C3DError(f"recipe mixxer-ready: verts={p['verts']} is not a number. example: verts=60000")
    if not 1000 <= budget <= MIXXER_MAX_VERTS:
        raise C3DError(f"recipe mixxer-ready: verts must be 1,000-{MIXXER_MAX_VERTS:,} (Mixxer reads up to "
                       f"65,535 fast), like verts=60000")
    was = {o.name.lower() for o in r.scene.objects.values()}
    names = r.models(p["file"])
    sc = r.scene
    meshes = [n for n in names if sc.objects[n].kind == "mesh"]
    v = str(p["file"] or "").strip()
    # a file that came in as parts is named after the file (statue_on_base.glb -> statue_on_base, not 'base')
    whole = photo_name(v) if v and v.lower() not in was and v.lower() not in ("all", "*", "everything") \
        else meshes[0] if meshes else None
    if len(meshes) > 1:                         # Mixxer merges a file into one mesh: do it here, visibly
        res = r.run("join " + " ".join(q(n) for n in meshes) + f" --name {q(whole)}")
        names = [res.data.get("name", meshes[0])]
    elif meshes:
        names = meshes
    o = names[0]
    if r.scene.objects[o].kind == "mesh":
        r.run(f"clean {q(o)}")
        r.run(f"merge {q(o)}")
        r.run(f"normals {q(o)}")
        obj = r.scene.objects[o]
        for _ in range(3):                      # decimate keeps fewer verts than tris; usually one pass
            m = obj.data
            if m.n_verts <= budget:
                break
            target = max(int(m.n_faces * budget / m.n_verts * 0.97), 100)
            r.run(f"decimate {q(o)} {target}")
            obj = r.scene.objects[o]
        if obj.data.n_verts > budget:
            raise C3DError(f"recipe mixxer-ready: {o} still has {obj.data.n_verts:,} verts after 3 decimate "
                           f"passes. try: decimate {o} 0.3, then recipe mixxer-ready {o}")
    r.run(f"center {q(o)} xy")
    r.run(f"ground {q(o)} --force")             # on z=0 even when it rested on another object
    r.run(f"fit {q(o)} {q(p['size'])}")
    out = r.out_dir()
    r.run(f"export {q(out)} mixxer --obj {q(o)}" + (" --draco" if p.get("draco") == "yes" else ""))
    r.run(f"views {q(o)}")

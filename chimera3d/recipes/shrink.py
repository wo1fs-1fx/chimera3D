# shrink: make the export smaller than mb MB: decimates or thins points until it fits
# param: file  model file (.glb .obj .ply .stl .splat .spz) or an object in the scene
# param: mb=8  largest file size in MB (Mixxer works best under 8, Chimera carries 32)
# param: target=mixxer|blender|web  who opens the file
# param: out=auto  folder for the file (auto = the out folder)
# param: draco=no|yes  yes: also try a Draco GLB (Mixxer and Blender read it; Blender must be on this computer)
# example: recipe shrink rock.glb mb=2
# writes: the target's own file names, like <name>__mesh.glb for mixxer
"""shrink: export -> too big? -> keep (limit / size x 0.92) of the triangles or points -> export again,
at most 8 rounds. Meshes are decimated, points and splats thinned with downsample."""
import re

from chimera3d.ops.recipes import photo_name, q
from chimera3d.registry import C3DError, number

ROUNDS = 8
_SIZE_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*([a-z]*)\s*$")
_PER_MB = {"": 1.0, "m": 1.0, "mb": 1.0, "mib": 1.0, "meg": 1.0, "megs": 1.0, "megabyte": 1.0, "megabytes": 1.0,
           "k": 1 / 1024, "kb": 1 / 1024, "kib": 1 / 1024, "kilobyte": 1 / 1024, "kilobytes": 1 / 1024,
           "g": 1024.0, "gb": 1024.0, "gib": 1024.0, "gigabyte": 1024.0, "gigabytes": 1024.0}


def megabytes(text):
    """'2', '2mb', '2 MB', '500kb', '1.5gb' -> MB (MiB); ValueError for anything else."""
    m = _SIZE_RE.match(str(text).strip().lower())
    if not m or m.group(2) not in _PER_MB:
        return float(number(text))              # (raises ValueError for words)
    return float(m.group(1)) * _PER_MB[m.group(2)]


def _mb(n):
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.2f} MB"


def _count(obj):
    d = obj.data
    return {"mesh": lambda: d.n_faces, "points": lambda: d.n_points, "splats": lambda: d.n_splats}[obj.kind]()


def run(r, p):
    try:
        mb = megabytes(p["mb"])
    except (ValueError, OverflowError):
        raise C3DError(f"recipe shrink: mb={p['mb']} is not a size. example: recipe shrink rock mb=2 (or mb=500kb)")
    if not 0.01 <= mb <= 2048:
        raise C3DError("recipe shrink: mb must be 0.01-2048, like mb=8")
    limit = int(mb * 1024 * 1024)
    was = {o.name.lower() for o in r.scene.objects.values()}
    names = r.models(p["file"])
    sc = r.scene
    meshes = [n for n in names if sc.objects[n].kind == "mesh"]
    v = str(p["file"] or "").strip()
    # a file that came in as parts is named after the file (statue_on_base.glb -> statue_on_base, not 'base')
    whole = photo_name(v) if v and v.lower() not in was and v.lower() not in ("all", "*", "everything") \
        else meshes[0] if meshes else None
    if len(meshes) > 1:
        res = r.run("join " + " ".join(q(n) for n in meshes) + f" --name {q(whole)}")
        names = [res.data.get("name", meshes[0])]
    o = names[0]
    out = r.out_dir()
    start = None
    for _ in range(ROUNDS):
        draco = " --draco" if p.get("draco") == "yes" and p["target"] != "web" else ""   # (web: plain GLB only)
        res = r.run(f"export {q(out)} {p['target']} --obj {q(o)}{draco}")
        size = int((res.data or {}).get("bytes") or 0)
        start = size if start is None else start
        if size <= limit:
            r.note(f"done: {_mb(size)} (was {_mb(start)}), under {_mb(limit)} for {p['target']}")
            return
        obj = r.scene.objects[o]
        before = _count(obj)
        keep = max(0.05, min(0.9, limit / max(size, 1) * 0.92))
        if obj.kind == "mesh":
            r.run(f"decimate {q(o)} {keep:.3f}")
        else:
            r.run(f"downsample {q(o)} {max(int(before * keep), 100)}")
        if _count(r.scene.objects[o]) >= before:
            break
    twice = f"{round(limit * 2 / 1024)}kb" if limit * 2 < 1024 * 1024 else f"{mb * 2:g}"
    raise C3DError(f"recipe shrink: {o} is still {_mb(size)}, over {_mb(limit)}, and cannot get much smaller "
                   f"this way. allow more: recipe shrink {o} mb={twice}, or another target")

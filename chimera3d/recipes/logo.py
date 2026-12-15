# logo: 3D text logo with a look (material, lights, background), GLB, preview
# param: text  the words to make in 3D ('|' starts a new line)
# param: style=chrome|neon|gold|matte  the look
# param: color=auto  colour like hotpink or #ff0044 (auto = the style's own)
# param: size=0.5  letter height in metres
# param: out=auto  folder for the GLB, or the GLB itself like sign.glb (auto = the out folder)
# example: recipe logo DROP style=neon color=cyan
# writes: one file
"""logo: text -> material preset -> light rig -> background -> GLB for Blender -> preview sheet.

Run it again with the same scene to change the words or the style: it edits the text object 'logo'."""
from chimera3d.ops.recipes import q, slug
from chimera3d.registry import C3DError, number

STYLES = {   # material preset, its colour, light rig, background, bevel and depth (x the letter height)
    "chrome": {"preset": "chrome", "color": "", "lights": "studio", "world": "#0c0c10", "bevel": 0.06, "depth": 0.4},
    "neon": {"preset": "neon", "color": "hotpink", "lights": "neon", "world": "#05050a", "bevel": 0.0, "depth": 0.2},
    "gold": {"preset": "gold", "color": "", "lights": "studio", "world": "#0b0a08", "bevel": 0.06, "depth": 0.4},
    "matte": {"preset": "matte", "color": "white", "lights": "soft", "world": "#1a1a1e", "bevel": 0.02, "depth": 0.4},
}


def run(r, p):
    text = " ".join(str(p["text"]).split())
    if not text:
        raise C3DError("recipe logo needs words. example: recipe logo DROP style=neon")
    st = STYLES[p["style"]]
    try:
        size = float(number(p["size"]))
    except (ValueError, OverflowError):
        raise C3DError(f"recipe logo: size={p['size']} is not a number. example: size=0.5")
    if not 0.01 <= size <= 100:
        raise C3DError("recipe logo: size must be 0.01-100 m, like size=0.5")
    sc = r.scene
    name = "logo"
    o = sc.objects.get(name)
    if o is not None and not (o.kind == "mesh" and "text" in (o.meta or {})):
        name = r.free_name("logo")              # 'logo' is taken by something that is not a text: a new one
    r.run(f"text {q(text)} --name {q(name)} --size {size:g} --depth {st['depth'] * size:.4g} "
          f"--bevel {st['bevel'] * size:.4g}")
    color = str(p["color"] or "").strip()
    if color.lower() in ("", "auto", "default"):
        color = st["color"]
    r.run(f"material {q(name)} {st['preset']} {q(color)}".strip())
    r.run(f"lights {st['lights']}")
    r.run(f"world {st['world']}")
    r.run(f"export {q(r.out_file(slug(name) + '.glb'))} --obj {q(name)}")    # (out=sign.glb: that file)
    r.run(f"views {q(name)}")

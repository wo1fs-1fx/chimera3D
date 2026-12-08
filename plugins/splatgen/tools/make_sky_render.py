"""Blender 5.2.2 headless: an upright figure on grass under a sky, with exact planar depth (0 = sky).
Writes sky_figure.png, sky_figure_depth.npy, sky_figure_meta.json into OUT (argv after --). Cycles on the CPU
(no Metal shader cache), ~2 s render + 1 s of ray casts for the depth:

    BLENDER_USER_RESOURCES=<temp dir> Blender -b --factory-startup --python-exit-code 1 \
        --python plugins/splatgen/tools/make_sky_render.py -- <out folder>
"""
import bpy, math, sys, json, time, os
import numpy as np
from mathutils import Vector, Matrix

OUT = sys.argv[sys.argv.index("--") + 1]
W, H = 768, 512
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = 48
sc.cycles.use_denoising = True
try:
    sc.cycles.denoising_use_gpu = False
except AttributeError:
    pass
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
sc.view_settings.view_transform = "AgX"
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"

def mat(name, rgb, rough=0.6, noise=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    if noise:
        tex = nt.nodes.new("ShaderNodeTexNoise"); tex.inputs["Scale"].default_value = noise[0]
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (*[c * noise[1] for c in rgb], 1)
        ramp.color_ramp.elements[1].color = (*rgb, 1)
        nt.links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return m

def add(obj_fn, mat_, **kw):
    obj_fn(**kw)
    o = bpy.context.active_object
    o.data.materials.append(mat_)
    bpy.ops.object.shade_smooth()
    return o

grass = mat("grass", (0.10, 0.28, 0.06), 0.9, (6.0, 0.55))
hill = mat("hill", (0.16, 0.30, 0.12), 0.9, (2.0, 0.6))
skin = mat("skin", (0.80, 0.52, 0.38), 0.5)
shirt = mat("shirt", (0.75, 0.12, 0.10), 0.7, (12.0, 0.8))
pants = mat("pants", (0.08, 0.12, 0.35), 0.8)
bark = mat("bark", (0.25, 0.15, 0.07), 0.9, (20.0, 0.6))
leaf = mat("leaf", (0.05, 0.25, 0.05), 0.8, (8.0, 0.5))
rock = mat("rock", (0.45, 0.43, 0.40), 0.8, (5.0, 0.5))

bpy.ops.mesh.primitive_plane_add(size=600, location=(0, 250, 0)); g = bpy.context.active_object; g.data.materials.append(grass)
# the figure, 1.8 m tall, 5 m in front of the camera, facing it (-Y)
fx0, fy0 = 0.0, 5.5
for sx in (-0.12, 0.12):
    add(bpy.ops.mesh.primitive_cylinder_add, pants, radius=0.09, depth=0.85, location=(fx0 + sx, fy0, 0.425))
add(bpy.ops.mesh.primitive_cylinder_add, shirt, radius=0.21, depth=0.62, location=(fx0, fy0, 1.16))
add(bpy.ops.mesh.primitive_uv_sphere_add, shirt, radius=0.215, location=(fx0, fy0, 1.47), segments=32, ring_count=16)
for sx, rz in ((-0.30, -12), (0.30, 12)):
    a = add(bpy.ops.mesh.primitive_cylinder_add, shirt, radius=0.06, depth=0.62, location=(fx0 + sx, fy0, 1.17))
    a.rotation_euler = (0, math.radians(rz), 0)
add(bpy.ops.mesh.primitive_uv_sphere_add, skin, radius=0.13, location=(fx0, fy0 - 0.01, 1.70), segments=32, ring_count=16)
# a tree at 12 m on the right, a rock on the left at 8 m
add(bpy.ops.mesh.primitive_cylinder_add, bark, radius=0.18, depth=2.4, location=(3.2, 12.0, 1.2))
add(bpy.ops.mesh.primitive_cone_add, leaf, radius1=1.6, depth=4.0, location=(3.2, 12.0, 4.0))
r = add(bpy.ops.mesh.primitive_ico_sphere_add, rock, radius=0.7, subdivisions=2, location=(-2.6, 8.0, 0.25))
r.scale = (1.2, 1.0, 0.6)
# distant hills
for x, y, rad in ((-60, 160, 45), (30, 210, 60), (120, 260, 80), (-160, 240, 70)):
    hh = add(bpy.ops.mesh.primitive_uv_sphere_add, hill, radius=rad, location=(x, y, -rad * 0.55), segments=48, ring_count=24)
    hh.scale = (1.6, 1.0, 1.0)
# sky
world = bpy.data.worlds.new("sky"); sc.world = world; world.use_nodes = True
nt = world.node_tree
sky = nt.nodes.new("ShaderNodeTexSky")
types = [i.identifier for i in sky.bl_rna.properties["sky_type"].enum_items]
for t in ("NISHITA", "MULTIPLE_SCATTERING", "SINGLE_SCATTERING", "HOSEK_WILKIE", "PREETHAM"):
    if t in types:
        sky.sky_type = t
        break
for attr, val in (("sun_elevation", math.radians(28)), ("sun_rotation", math.radians(200)), ("altitude", 100.0), ("sun_disc", False)):
    if hasattr(sky, attr):
        setattr(sky, attr, val)
bg = nt.nodes["Background"]
bg.inputs["Strength"].default_value = 0.06
nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
sun = bpy.data.lights.new("sun", "SUN"); sun.energy = 2.2
so = bpy.data.objects.new("sun", sun); sc.collection.objects.link(so)
so.rotation_euler = (math.radians(55), 0, math.radians(200))
# camera: 35 mm on a 36 mm sensor, 1.5 m high, looking along +Y, pitched up 4 degrees
camd = bpy.data.cameras.new("cam"); camd.lens = 35.0; camd.sensor_width = 36.0; camd.sensor_fit = "HORIZONTAL"
cam = bpy.data.objects.new("cam", camd); sc.collection.objects.link(cam); sc.camera = cam
cam.location = (0.25, -0.2, 1.5)
cam.rotation_euler = (math.radians(90 + 2), 0, 0)
bpy.context.view_layer.update()
t = time.time()
sc.render.filepath = os.path.join(OUT, "sky_figure.png")
bpy.ops.render.render(write_still=True)
print("render", round(time.time() - t, 1), "s, sky type", sky.sky_type)
# exact planar depth by ray casting through pixel centres
fx = camd.lens / camd.sensor_width * W
fy = fx
cx, cy = W / 2.0, H / 2.0
M3 = cam.matrix_world.to_3x3()
right, up, back = M3.col[0], M3.col[1], M3.col[2]
fwd = -back
dg = bpy.context.evaluated_depsgraph_get()
origin = cam.matrix_world.translation.copy()
depth = np.zeros((H, W), np.float32)
t = time.time()
for v in range(H):
    for u in range(W):
        d = fwd + right * ((u + 0.5 - cx) / fx) + up * (-(v + 0.5 - cy) / fy)
        hit, loc, *_ = sc.ray_cast(dg, origin, d.normalized())
        if hit:
            depth[v, u] = (loc - origin).dot(fwd)
print("raycast", round(time.time() - t, 1), "s; sky share", float((depth == 0).mean()))
np.save(os.path.join(OUT, "sky_figure_depth.npy"), depth)
json.dump({"width": W, "height": H, "fx": fx, "fy": fy, "cx": cx, "cy": cy, "lens_mm": 35, "sensor_mm": 36,
           "camera_location": list(origin), "pitch_deg": 2, "depth": "planar camera-space depth in metres (0 = no hit: sky)"},
          open(os.path.join(OUT, "sky_figure_meta.json"), "w"), indent=1)

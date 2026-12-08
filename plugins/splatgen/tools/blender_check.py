"""Blender 5.2.2 headless check of photo outputs: import the Mixxer GLB (faces, vertex count, colour attribute,
upright bbox, faces toward -Y) and the 3DGS PLY (attributes, a Geometry Nodes splat preview), render both from
the photo camera and from the side with Cycles on the CPU (no Metal shader cache). Args after --: jobs.json,
a list of {"tag", "glb", "splat_ply", "camera": [x, y, z], "fov_x", "aspect", "out_dir"} (camera and fov from
the object's meta["photo"]). Writes <tag>_blender_*.png and blender_check.json into out_dir.

    BLENDER_USER_RESOURCES=<temp dir> Blender -b --factory-startup --python-exit-code 1 \
        --python plugins/splatgen/tools/blender_check.py -- jobs.json
"""
import bpy, sys, json, math, time, os
from mathutils import Vector

jobs = json.load(open(sys.argv[sys.argv.index("--") + 1]))
C0 = 0.28209479177387814
report = []


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 16
    sc.cycles.use_denoising = False
    sc.cycles.transparent_max_bounces = 128
    sc.cycles.max_bounces = 4
    sc.view_settings.view_transform = "Standard"
    sc.render.film_transparent = True          # composited on a dark backdrop afterwards
    sc.render.image_settings.color_mode = "RGBA"
    w = bpy.data.worlds.new("w"); sc.world = w
    w.color = (0.8, 0.8, 0.8)                  # even white light for the as-imported (lit) material
    if not w.node_tree:
        w.use_nodes = True
    bgn = next((n for n in w.node_tree.nodes if n.bl_idname == "ShaderNodeBackground"), None)
    if bgn is None:
        bgn = w.node_tree.nodes.new("ShaderNodeBackground")
        out = next(n for n in w.node_tree.nodes if n.bl_idname == "ShaderNodeOutputWorld")
        w.node_tree.links.new(bgn.outputs[0], out.inputs["Surface"])
    bgn.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bgn.inputs["Strength"].default_value = 1.0
    return sc


def emission_from_attribute(obj, attr_name, gamma=None):
    """Shadeless material showing a colour attribute (what Mixxer's scan dots do: colours as they are)."""
    m = bpy.data.materials.new("C3D_check_emit")
    nt = m.node_tree if m.node_tree else None
    if nt is None:
        m.use_nodes = True
        nt = m.node_tree
    nt.nodes.clear()
    a = nt.nodes.new("ShaderNodeAttribute"); a.attribute_name = attr_name
    em = nt.nodes.new("ShaderNodeEmission")
    src = a.outputs["Color"]
    if gamma:
        g = nt.nodes.new("ShaderNodeGamma"); g.inputs["Gamma"].default_value = gamma
        nt.links.new(src, g.inputs["Color"]); src = g.outputs["Color"]
    nt.links.new(src, em.inputs["Color"])
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    obj.data.materials.clear()
    obj.data.materials.append(m)


def splat_setup(obj, sigma_extent=3.0):
    """Research section 10.2 recipe: a quad per splat (GN), Gaussian alpha, emission colour."""
    ng = bpy.data.node_groups.new("C3D_SplatSurfels", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")

    def named(nm):
        n = N.new("GeometryNodeInputNamedAttribute"); n.data_type = "FLOAT"; n.inputs["Name"].default_value = nm
        return n.outputs["Attribute"]

    def m(op, a, b=None):
        n = N.new("ShaderNodeMath"); n.operation = op
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L.new(v, n.inputs[i])
        return n.outputs[0]
    grid = N.new("GeometryNodeMeshGrid")
    grid.inputs["Size X"].default_value = 2.0; grid.inputs["Size Y"].default_value = 2.0
    grid.inputs["Vertices X"].default_value = 2; grid.inputs["Vertices Y"].default_value = 2
    st_uv = N.new("GeometryNodeStoreNamedAttribute"); st_uv.data_type, st_uv.domain = "FLOAT2", "CORNER"
    st_uv.inputs["Name"].default_value = "splat_uv"
    L.new(grid.outputs["Mesh"], st_uv.inputs["Geometry"]); L.new(grid.outputs["UV Map"], st_uv.inputs["Value"])
    q2r = N.new("FunctionNodeQuaternionToRotation")
    for sock, nm in zip(("W", "X", "Y", "Z"), ("rot_0", "rot_1", "rot_2", "rot_3")):
        L.new(named(nm), q2r.inputs[sock])
    sc_ = N.new("ShaderNodeCombineXYZ")
    for sock, nm in zip(("X", "Y", "Z"), ("scale_0", "scale_1", "scale_2")):
        L.new(m("MULTIPLY", m("EXPONENT", named(nm)), sigma_extent), sc_.inputs[sock])
    inst = N.new("GeometryNodeInstanceOnPoints")
    L.new(gi.outputs["Geometry"], inst.inputs["Points"]); L.new(st_uv.outputs["Geometry"], inst.inputs["Instance"])
    L.new(q2r.outputs["Rotation"], inst.inputs["Rotation"]); L.new(sc_.outputs["Vector"], inst.inputs["Scale"])
    col = N.new("ShaderNodeCombineXYZ")
    for sock, nm in zip(("X", "Y", "Z"), ("f_dc_0", "f_dc_1", "f_dc_2")):
        L.new(m("ADD", m("MULTIPLY", named(nm), C0), 0.5), col.inputs[sock])
    st_c = N.new("GeometryNodeStoreNamedAttribute"); st_c.data_type, st_c.domain = "FLOAT_VECTOR", "INSTANCE"
    st_c.inputs["Name"].default_value = "splat_rgb"
    L.new(inst.outputs["Instances"], st_c.inputs["Geometry"]); L.new(col.outputs["Vector"], st_c.inputs["Value"])
    alpha = m("DIVIDE", 1.0, m("ADD", 1.0, m("EXPONENT", m("MULTIPLY", named("opacity"), -1.0))))
    st_a = N.new("GeometryNodeStoreNamedAttribute"); st_a.data_type, st_a.domain = "FLOAT", "INSTANCE"
    st_a.inputs["Name"].default_value = "splat_alpha"
    L.new(st_c.outputs["Geometry"], st_a.inputs["Geometry"]); L.new(alpha, st_a.inputs["Value"])
    real = N.new("GeometryNodeRealizeInstances"); L.new(st_a.outputs["Geometry"], real.inputs["Geometry"])
    setm = N.new("GeometryNodeSetMaterial"); L.new(real.outputs["Geometry"], setm.inputs["Geometry"])
    L.new(setm.outputs["Geometry"], go.inputs["Geometry"])
    mat = bpy.data.materials.new("C3D_SplatMat")
    if not mat.node_tree:
        mat.use_nodes = True
    mat.surface_render_method = "DITHERED"
    nt = mat.node_tree; nt.nodes.clear()
    au, ac, aa = (nt.nodes.new("ShaderNodeAttribute") for _ in range(3))
    au.attribute_name, ac.attribute_name, aa.attribute_name = "splat_uv", "splat_rgb", "splat_alpha"
    p = nt.nodes.new("ShaderNodeVectorMath"); p.operation = "MULTIPLY_ADD"
    p.inputs[1].default_value = (2.0, 2.0, 0.0); p.inputs[2].default_value = (-1.0, -1.0, 0.0)
    nt.links.new(au.outputs["Vector"], p.inputs[0])
    r2 = nt.nodes.new("ShaderNodeVectorMath"); r2.operation = "DOT_PRODUCT"
    nt.links.new(p.outputs[0], r2.inputs[0]); nt.links.new(p.outputs[0], r2.inputs[1])
    g = nt.nodes.new("ShaderNodeMath"); g.operation = "MULTIPLY"; g.inputs[1].default_value = -0.5 * sigma_extent ** 2
    nt.links.new(r2.outputs["Value"], g.inputs[0])
    e = nt.nodes.new("ShaderNodeMath"); e.operation = "EXPONENT"; nt.links.new(g.outputs[0], e.inputs[0])
    al = nt.nodes.new("ShaderNodeMath"); al.operation = "MULTIPLY"; al.use_clamp = True
    nt.links.new(e.outputs[0], al.inputs[0]); nt.links.new(aa.outputs["Fac"], al.inputs[1])
    lin = nt.nodes.new("ShaderNodeGamma"); lin.inputs["Gamma"].default_value = 2.2
    nt.links.new(ac.outputs["Vector"], lin.inputs["Color"])
    em = nt.nodes.new("ShaderNodeEmission"); nt.links.new(lin.outputs["Color"], em.inputs["Color"])
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(al.outputs[0], mix.inputs["Fac"]); nt.links.new(tr.outputs[0], mix.inputs[1]); nt.links.new(em.outputs[0], mix.inputs[2])
    out = nt.nodes.new("ShaderNodeOutputMaterial"); nt.links.new(mix.outputs[0], out.inputs["Surface"])
    setm.inputs["Material"].default_value = mat
    mod = obj.modifiers.new("C3D_Splat", "NODES"); mod.node_group = ng


def add_camera(sc, loc, rot_deg, fov_x, w, h):
    cd = bpy.data.cameras.new("C3D_check_cam"); cd.sensor_fit = "HORIZONTAL"; cd.sensor_width = 36.0
    cd.lens = 18.0 / math.tan(math.radians(fov_x) / 2); cd.clip_start = 0.001; cd.clip_end = 1000
    cam = bpy.data.objects.new("C3D_check_cam", cd); sc.collection.objects.link(cam)
    cam.location = loc; cam.rotation_euler = [math.radians(a) for a in rot_deg]
    sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y = w, h
    return cam


def side_camera(sc, center, radius, az, el, w, h):
    a, e = math.radians(az), math.radians(el)
    d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    dist = radius / math.tan(math.radians(20)) * 1.05
    loc = Vector(center) + d * dist
    cam = add_camera(sc, loc, (0, 0, 0), 40.0, w, h)
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()


def render(sc, path):
    t = time.time()
    sc.render.filepath = path
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    bpy.ops.render.render(write_still=True)
    return round(time.time() - t, 1)


def bbox(objs):
    lo, hi = Vector((1e9,) * 3), Vector((-1e9,) * 3)
    for o in objs:
        for c in o.bound_box:
            p = o.matrix_world @ Vector(c)
            lo = Vector(map(min, lo, p)); hi = Vector(map(max, hi, p))
    return lo, hi


for job in jobs:
    W = 480; H = int(round(W / job["aspect"]))
    rec = {"tag": job["tag"]}
    # ---- Mixxer GLB as imported
    sc = reset()
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=job["glb"])
    objs = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    me = objs[0].data
    lo, hi = bbox(objs)
    rec.update(glb_objects=[o.name for o in objs], verts=len(me.vertices), faces=len(me.polygons),
               color_attrs=[a.name for a in me.color_attributes], uv=len(me.uv_layers),
               materials=[m.name for m in me.materials if m], bbox_min=[round(v, 4) for v in lo],
               bbox_max=[round(v, 4) for v in hi])
    # facing: share of faces whose normal points to -Y (toward the house camera)
    ny = [p.normal.y for p in me.polygons]
    rec["faces_toward_minus_y"] = round(sum(1 for v in ny if v < 0) / max(len(ny), 1), 4)
    cam_loc = job["camera"]
    add_camera(sc, cam_loc, (90, 0, 0), job["fov_x"], W, H)
    rec["t_glb_photo"] = render(sc, os.path.join(job["out_dir"], f"{job['tag']}_blender_glb_photo.png"))
    center = (lo + hi) / 2; radius = (hi - lo).length / 2
    side_camera(sc, center, radius, 40, 12, W, H)
    rec["t_glb_side"] = render(sc, os.path.join(job["out_dir"], f"{job['tag']}_blender_glb_side.png"))
    # ---- vertex colours shown as they are (Mixxer reads the colour attribute)
    if me.color_attributes:
        emission_from_attribute(objs[0], me.color_attributes[0].name)
        add_camera(sc, cam_loc, (90, 0, 0), job["fov_x"], W, H)
        rec["t_vcol_photo"] = render(sc, os.path.join(job["out_dir"], f"{job['tag']}_blender_vcol_photo.png"))
        side_camera(sc, center, radius, 40, 12, W, H)
        rec["t_vcol_side"] = render(sc, os.path.join(job["out_dir"], f"{job['tag']}_blender_vcol_side.png"))
        side_camera(sc, center, radius, -40, 25, W, H)
        rec["t_vcol_side2"] = render(sc, os.path.join(job["out_dir"], f"{job['tag']}_blender_vcol_side2.png"))
    # ---- 3DGS PLY with the GN splat preview
    sc = reset()
    before = set(bpy.data.objects)
    bpy.ops.wm.ply_import(filepath=job["splat_ply"], forward_axis="Z", up_axis="NEGATIVE_Y", import_attributes=True)
    so = [o for o in bpy.data.objects if o not in before][0]
    rec["splat_points"] = len(so.data.vertices)
    rec["splat_attrs"] = sorted(a.name for a in so.data.attributes if a.name in ("f_dc_0", "opacity", "scale_0", "rot_0"))
    splat_setup(so)
    bpy.context.view_layer.update()
    slo, shi = bbox([so])
    rec["splat_bbox_min"], rec["splat_bbox_max"] = [round(v, 4) for v in slo], [round(v, 4) for v in shi]
    add_camera(sc, cam_loc, (90, 0, 0), job["fov_x"], W, H)
    rec["t_splat_photo"] = render(sc, os.path.join(job["out_dir"], f"{job['tag']}_blender_splat_photo.png"))
    side_camera(sc, center, radius, 40, 12, W, H)
    rec["t_splat_side"] = render(sc, os.path.join(job["out_dir"], f"{job['tag']}_blender_splat_side.png"))
    report.append(rec)
    print("C3DCHECK " + json.dumps(rec), flush=True)
json.dump(report, open(os.path.join(jobs[0]["out_dir"], "blender_check.json"), "w"), indent=1)

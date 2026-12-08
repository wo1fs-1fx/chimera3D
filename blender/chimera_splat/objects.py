"""Blender objects from numpy arrays (main thread only).

* depth mesh: triangles, colour attribute 'Col' (linear, POINT, active and render colour), UV map 'UVMap', an
  unlit photo material (Emission of the photo texture behind Light Path 'Is Camera Ray': Blender's own form of
  glTF KHR_materials_unlit, so the stock glTF exporter writes it as unlit).
* point cloud: a native POINTCLOUD with 'Col' (linear RGBA) and 'radius', emission material.
* splats: a vertices-only mesh with 'Col' (linear), 'opacity' (0..1), 'scale' (quad size = 6 sigma per axis)
  and 'rot' (QUATERNION w, x, y, z), drawn by the geometry-nodes group C3D_Splats: Sort Elements back to front
  from a camera, a 1 x 1 quad per splat (Instance on Points), Realize Instances, and a BLENDED material with a
  Gaussian alpha and emission colour (docs/research/blender-522-probe.md 5.1-5.6). Display inputs on the
  modifier (5.x API: mod.properties.inputs.<identifier>.value): Splat Size, Opacity, Brightness, Sort, Camera.
  The sort camera is the Camera input, or the scene's active camera when that input is empty (so the order
  follows a camera switch, timeline markers and a camera made later, e.g. by Apply Camera JSON). With no camera
  at all the stored order is kept (Photo to 3D stores it back to front from the photo camera).
"""
import json
import math

import bpy
import numpy as np

SPLAT_GROUP = "C3D_Splats"
SPLAT_GROUP_VERSION = 2
SPLAT_MATERIAL = "C3D_SplatMat"
POINT_MATERIAL = "C3D_PointColor"
MODIFIER_NAME = "C3D_Splats"
SPLAT_INPUTS = ("Splat Size", "Opacity", "Brightness", "Sort", "Camera", "Material")


# --------------------------------------------------------------------------------------------- generic
def f32(a, cols=None) -> np.ndarray:
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    return a.reshape(-1, cols) if cols else a.reshape(-1)


def new_collection(context, name: str):
    parent = context.scene.collection
    try:
        alc = context.view_layer.active_layer_collection
        if alc is not None and not alc.exclude:
            parent = alc.collection
    except AttributeError:
        pass
    col = bpy.data.collections.new(name)
    parent.children.link(col)
    return col


def select_only(context, objects, active=None):
    # (None: an object removed since Blender last synced the list; select_set may sync it: loop over a copy)
    for o in [o for o in context.view_layer.objects if o is not None]:
        if o.select_get():
            o.select_set(False)
    for o in objects:
        try:
            o.select_set(True)
        except RuntimeError:                                     # not in this view layer
            pass
    if active is not None or objects:
        context.view_layer.objects.active = active or objects[0]


def set_meta(obj, kind: str, meta: dict):
    obj["c3d_kind"] = kind
    obj["c3d_meta"] = json.dumps(meta, separators=(",", ":"), default=str)


def new_mesh(name: str, positions, faces=None):
    """Mesh datablock from (N, 3) positions and optional (F, 3) triangles (no Python loops)."""
    me = bpy.data.meshes.new(name)
    pos = f32(positions, 3)
    me.vertices.add(len(pos))
    me.vertices.foreach_set("co", pos.ravel())
    if faces is not None and len(faces):
        f = np.ascontiguousarray(np.asarray(faces, dtype=np.int32).reshape(-1, 3))
        me.loops.add(f.size)
        me.loops.foreach_set("vertex_index", f.ravel())
        me.polygons.add(len(f))
        me.polygons.foreach_set("loop_start", np.arange(0, f.size, 3, dtype=np.int32))
        me.update(calc_edges=True)
    else:
        me.update()
    return me


def set_color_attribute(me, colors, name: str = "Col", domain: str = "POINT", dtype: str = "FLOAT_COLOR"):
    """Colour attribute (linear RGBA), made the active and the render colour (what Mixxer reads first)."""
    attr = me.color_attributes.new(name, dtype, domain)
    c = f32(colors, 4) if np.asarray(colors).shape[-1] == 4 else \
        np.concatenate([f32(colors, 3), np.ones((len(colors), 1), np.float32)], axis=1)
    attr.data.foreach_set("color", np.ascontiguousarray(c).ravel())
    ca = me.color_attributes
    try:
        ca.active_color = attr
    except (AttributeError, TypeError):
        ca.active_color_name = attr.name
    try:
        ca.render_color_index = list(ca).index(attr)
    except (AttributeError, ValueError, TypeError):
        pass
    try:
        ca.default_color_name = attr.name
    except (AttributeError, TypeError):
        pass
    return attr


def set_uvs(me, uvs, faces, name: str = "UVMap"):
    uv = me.uv_layers.new(name=name)
    per_corner = f32(uvs, 2)[np.asarray(faces, dtype=np.int64).reshape(-1)]
    uv.uv.foreach_set("vector", np.ascontiguousarray(per_corner).ravel())
    return uv


def image_from_rgba(name: str, rgba_u8):
    """A packed RGBA image (straight alpha, sRGB) from an (H, W, 4) uint8 array, row 0 = top."""
    a = np.asarray(rgba_u8)
    if a.dtype != np.uint8:
        a = np.clip(np.round(np.nan_to_num(a.astype(np.float32)) * 255.0), 0, 255).astype(np.uint8)
    if a.ndim == 3 and a.shape[2] == 3:
        a = np.concatenate([a, np.full(a.shape[:2] + (1,), 255, np.uint8)], axis=2)
    h, w = a.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=True)
    img.pixels.foreach_set((a[::-1].astype(np.float32) / 255.0).ravel())
    img.alpha_mode = "STRAIGHT"
    img.pack()
    return img


def image_pixels(img):
    """(H, W, 4) array, row 0 = top, straight alpha: uint8 sRGB for byte images (the file's own bytes);
    float32 sRGB 0..1 for float images (16-bit PNG, EXR, HDR), which Blender keeps scene-linear and
    premultiplied whatever their colour-space field says (only 'data' colour spaces are raw)."""
    w, h = int(img.size[0]), int(img.size[1])
    ch = int(img.channels) or 4
    if w < 1 or h < 1:
        raise ValueError(f"{img.name} has no pixels (missing or unreadable file)")
    buf = np.empty(w * h * ch, np.float32)
    img.pixels.foreach_get(buf)
    a = buf.reshape(h, w, ch)[::-1]
    if ch < 3:
        a = np.concatenate([np.repeat(a[..., :1], 3, axis=2), a[..., 1:2] if ch == 2 else np.ones((h, w, 1), np.float32)],
                           axis=2)
    if a.shape[2] == 3:
        a = np.concatenate([a, np.ones((h, w, 1), np.float32)], axis=2)
    mode = getattr(img, "alpha_mode", "STRAIGHT")
    premul = img.is_float or mode == "PREMUL"
    if mode in ("NONE", "CHANNEL_PACKED") and not img.is_float:
        premul = False
    out = np.array(a[..., :4], dtype=np.float32)
    if mode == "NONE":
        out[..., 3] = 1.0
    if premul:
        alpha = out[..., 3:4]
        out[..., :3] = np.where(alpha > 1e-6, out[..., :3] / np.maximum(alpha, 1e-6), out[..., :3])
    if not img.is_float:
        return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    if not getattr(img.colorspace_settings, "is_data", False):
        from .splat_io import linear_to_srgb
        out[..., :3] = linear_to_srgb(out[..., :3])
    return np.clip(np.nan_to_num(out), 0.0, 1.0)


# --------------------------------------------------------------------------------------------- materials
def _clear(nt):
    for n in list(nt.nodes):
        nt.nodes.remove(n)


def photo_material(name: str, image):
    """Unlit photo: Emission(texture) for camera rays, Transparent for the rest (no shadows, no light spill)."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    _clear(nt)
    N, L = nt.nodes, nt.links
    out = N.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    tex = N.new("ShaderNodeTexImage")
    tex.location = (-400, 0)
    tex.image = image
    tex.interpolation = "Linear"
    tex.extension = "EXTEND"
    em = N.new("ShaderNodeEmission")
    em.location = (0, -60)
    em.inputs["Strength"].default_value = 1.0
    lp = N.new("ShaderNodeLightPath")
    lp.location = (0, 300)
    tr = N.new("ShaderNodeBsdfTransparent")
    tr.location = (0, 80)
    mix = N.new("ShaderNodeMixShader")
    mix.location = (300, 0)
    L.new(tex.outputs["Color"], em.inputs["Color"])
    L.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
    L.new(tr.outputs["BSDF"], mix.inputs[1])
    L.new(em.outputs["Emission"], mix.inputs[2])
    L.new(mix.outputs["Shader"], out.inputs["Surface"])
    mat.use_backface_culling = False
    mat.diffuse_color = (0.8, 0.8, 0.8, 1.0)
    return mat


def point_material():
    mat = bpy.data.materials.get(POINT_MATERIAL)
    if mat is not None and mat.get("c3d_version") == 1:
        return mat
    mat = mat or bpy.data.materials.new(POINT_MATERIAL)
    nt = mat.node_tree
    _clear(nt)
    N, L = nt.nodes, nt.links
    out = N.new("ShaderNodeOutputMaterial")
    out.location = (300, 0)
    at = N.new("ShaderNodeAttribute")
    at.location = (-300, 0)
    at.attribute_type = "GEOMETRY"
    at.attribute_name = "Col"
    em = N.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    L.new(at.outputs["Color"], em.inputs["Color"])
    L.new(em.outputs["Emission"], out.inputs["Surface"])
    mat["c3d_version"] = 1
    return mat


def splat_material():
    """Gaussian splat quad: alpha = clamp(c3d_alpha * exp(-18 |uv - 0.5|^2)) (edge at 3 sigma), colour =
    emission of c3d_col, BLENDED (sorted back to front by the node group: one sample is enough in EEVEE)."""
    mat = bpy.data.materials.get(SPLAT_MATERIAL)
    if mat is not None and mat.get("c3d_version") == 1:
        return mat
    mat = mat or bpy.data.materials.new(SPLAT_MATERIAL)
    nt = mat.node_tree
    _clear(nt)
    N, L = nt.nodes, nt.links
    out = N.new("ShaderNodeOutputMaterial")
    out.location = (700, 0)

    def attr(name, y):
        a = N.new("ShaderNodeAttribute")
        a.attribute_type = "GEOMETRY"
        a.attribute_name = name
        a.location = (-700, y)
        return a

    uv, col, alp = attr("splat_uv", 200), attr("c3d_col", -200), attr("c3d_alpha", 0)
    sub = N.new("ShaderNodeVectorMath")
    sub.operation = "SUBTRACT"
    sub.inputs[1].default_value = (0.5, 0.5, 0.0)
    dot = N.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    k = N.new("ShaderNodeMath")
    k.operation = "MULTIPLY"
    k.inputs[1].default_value = -18.0
    ex = N.new("ShaderNodeMath")
    ex.operation = "EXPONENT"
    mo = N.new("ShaderNodeMath")
    mo.operation = "MULTIPLY"
    mo.use_clamp = True
    em = N.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    tr = N.new("ShaderNodeBsdfTransparent")
    mix = N.new("ShaderNodeMixShader")
    for i, n in enumerate((sub, dot, k, ex, mo)):
        n.location = (-450 + 180 * i, 150)
    em.location, tr.location, mix.location = (250, -200), (250, 0), (480, 0)
    L.new(uv.outputs["Vector"], sub.inputs[0])
    L.new(sub.outputs["Vector"], dot.inputs[0])
    L.new(sub.outputs["Vector"], dot.inputs[1])
    L.new(dot.outputs["Value"], k.inputs[0])
    L.new(k.outputs["Value"], ex.inputs[0])
    L.new(ex.outputs["Value"], mo.inputs[0])
    L.new(alp.outputs["Fac"], mo.inputs[1])
    L.new(col.outputs["Color"], em.inputs["Color"])
    L.new(mo.outputs["Value"], mix.inputs[0])
    L.new(tr.outputs["BSDF"], mix.inputs[1])
    L.new(em.outputs["Emission"], mix.inputs[2])
    L.new(mix.outputs["Shader"], out.inputs["Surface"])
    mat.surface_render_method = "BLENDED"
    mat.use_transparency_overlap = True
    mat.use_backface_culling = False
    try:
        mat.use_transparent_shadow = True
    except AttributeError:
        pass
    mat["c3d_version"] = 1
    return mat


# --------------------------------------------------------------------------------------------- splat node group
# (name, socket type, in_out, default, min, max, description)
SPLAT_SOCKETS = (
    ("Geometry", "NodeSocketGeometry", "INPUT", None, None, None, ""),
    ("Geometry", "NodeSocketGeometry", "OUTPUT", None, None, None, ""),
    ("Splat Size", "NodeSocketFloat", "INPUT", 1.0, 0.0, 10.0, "Multiplies every splat's size"),
    ("Opacity", "NodeSocketFloat", "INPUT", 1.0, 0.0, 5.0, "Multiplies every splat's opacity"),
    ("Brightness", "NodeSocketFloat", "INPUT", 1.0, 0.0, 10.0, "Multiplies the colours"),
    ("Sort", "NodeSocketBool", "INPUT", True, None, None,
     "Re-sort back to front whenever the camera moves (needed for clean blending)"),
    ("Camera", "NodeSocketObject", "INPUT", None, None, None,
     "Sort for this camera. Empty: the scene camera (follows camera switches and markers)"),
    ("Material", "NodeSocketMaterial", "INPUT", None, None, None, ""),
)


def _socket_items(ng):
    return [it for it in ng.interface.items_tree if getattr(it, "item_type", "") == "SOCKET"]


def _interface_matches(ng) -> bool:
    have = [(it.name, it.socket_type, it.in_out) for it in _socket_items(ng)]
    return sorted(have) == sorted((n, t, io) for n, t, io, *_ in SPLAT_SOCKETS)


def _splat_interface(ng):
    """The group's sockets. An older group with the same sockets keeps them (so every modifier keeps its
    values); otherwise they are made again and the modifiers' values are carried over by name."""
    keep = _interface_matches(ng)
    saved = []
    if not keep:
        for ob in bpy.data.objects:
            for m in getattr(ob, "modifiers", []):
                if m.type == "NODES" and m.node_group == ng:
                    vals = {}
                    for name, ident in input_identifiers(ng).items():
                        try:
                            vals[name] = getattr(m.properties.inputs, ident).value
                        except AttributeError:
                            pass
                    saved.append((m, vals))
        ng.interface.clear()
        for name, stype, io, *_ in SPLAT_SOCKETS:
            ng.interface.new_socket(name, in_out=io, socket_type=stype)
    for it in _socket_items(ng):
        spec = next((s for s in SPLAT_SOCKETS if s[0] == it.name and s[2] == it.in_out), None)
        if spec is None:
            continue
        _, _, _, default, lo, hi, desc = spec
        it.description = desc
        if default is not None and not keep:
            it.default_value = default
        if lo is not None:
            it.min_value, it.max_value = lo, hi
    for m, vals in saved:
        for name, v in vals.items():
            try:
                modifier_input(m, name).value = v
            except (KeyError, AttributeError, TypeError):
                pass


def splat_node_group():
    """C3D_Splats (built once per file; an older version is rebuilt in place, keeping the modifiers' values)."""
    ng = bpy.data.node_groups.get(SPLAT_GROUP)
    if ng is not None and ng.bl_idname == "GeometryNodeTree" and ng.get("c3d_version") == SPLAT_GROUP_VERSION:
        return ng
    if ng is None or ng.bl_idname != "GeometryNodeTree":
        ng = bpy.data.node_groups.new(SPLAT_GROUP, "GeometryNodeTree")
    ng.is_modifier = True
    _splat_interface(ng)
    ng.nodes.clear()
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    gi.location, go.location = (-1600, 0), (1000, 0)

    def node(kind, x, y, **props):
        n = N.new(kind)
        n.location = (x, y)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def named(name, dtype, x, y):
        n = node("GeometryNodeInputNamedAttribute", x, y, data_type=dtype)
        n.inputs["Name"].default_value = name
        return n.outputs["Attribute"]

    def is_set(info, x, y):
        """Object Info of no object gives scale 0: length(scale) > 0 means 'an object is set'."""
        ln = node("ShaderNodeVectorMath", x, y, operation="LENGTH")
        L.new(info.outputs["Scale"], ln.inputs[0])
        cmp = node("FunctionNodeCompare", x + 160, y, data_type="FLOAT", operation="GREATER_THAN")
        cmp.inputs[1].default_value = 0.0
        L.new(ln.outputs["Value"], cmp.inputs[0])
        return cmp.outputs["Result"]

    # the sort camera: the Camera input, else the scene's active camera (in this object's space: 'Relative')
    cam = node("GeometryNodeObjectInfo", -1400, -400, transform_space="RELATIVE")
    act = node("GeometryNodeInputActiveCamera", -1600, -650)
    scene_cam = node("GeometryNodeObjectInfo", -1400, -650, transform_space="RELATIVE")
    L.new(gi.outputs["Camera"], cam.inputs["Object"])
    L.new(act.outputs["Active Camera"], scene_cam.inputs["Object"])
    has_in, has_scene = is_set(cam, -1200, -850), is_set(scene_cam, -1200, -1000)
    eye = node("GeometryNodeSwitch", -1000, -450, input_type="VECTOR")
    L.new(has_in, eye.inputs["Switch"])
    L.new(scene_cam.outputs["Location"], eye.inputs["False"])
    L.new(cam.outputs["Location"], eye.inputs["True"])
    any_cam = node("FunctionNodeBooleanMath", -850, -850, operation="OR")
    L.new(has_in, any_cam.inputs[0])
    L.new(has_scene, any_cam.inputs[1])
    do_sort = node("FunctionNodeBooleanMath", -650, -700, operation="AND")
    L.new(gi.outputs["Sort"], do_sort.inputs[0])
    L.new(any_cam.outputs["Boolean"], do_sort.inputs[1])
    # back-to-front order from that camera; no camera at all: the stored order stays
    pos = node("GeometryNodeInputPosition", -1000, -250)
    dist = node("ShaderNodeVectorMath", -820, -300, operation="DISTANCE")
    neg = node("ShaderNodeMath", -650, -300, operation="MULTIPLY")
    neg.inputs[1].default_value = -1.0
    sort = node("GeometryNodeSortElements", -650, -150, domain="POINT")
    sw = node("GeometryNodeSwitch", -450, 0, input_type="GEOMETRY")
    L.new(pos.outputs["Position"], dist.inputs[0])
    L.new(eye.outputs["Output"], dist.inputs[1])
    L.new(dist.outputs["Value"], neg.inputs[0])
    L.new(neg.outputs["Value"], sort.inputs["Sort Weight"])
    L.new(gi.outputs["Geometry"], sort.inputs["Geometry"])
    L.new(do_sort.outputs["Boolean"], sw.inputs["Switch"])
    L.new(gi.outputs["Geometry"], sw.inputs["False"])
    L.new(sort.outputs["Geometry"], sw.inputs["True"])
    # display colour and alpha for the material
    bright = node("ShaderNodeVectorMath", -450, -500, operation="SCALE")
    L.new(named("Col", "FLOAT_COLOR", -650, -500), bright.inputs[0])
    L.new(gi.outputs["Brightness"], bright.inputs["Scale"])
    st_c = node("GeometryNodeStoreNamedAttribute", -250, 0, data_type="FLOAT_COLOR", domain="POINT")
    st_c.inputs["Name"].default_value = "c3d_col"
    L.new(sw.outputs["Output"], st_c.inputs["Geometry"])
    L.new(bright.outputs["Vector"], st_c.inputs["Value"])
    alpha = node("ShaderNodeMath", -250, -500, operation="MULTIPLY", use_clamp=True)
    L.new(named("opacity", "FLOAT", -450, -650), alpha.inputs[0])
    L.new(gi.outputs["Opacity"], alpha.inputs[1])
    st_a = node("GeometryNodeStoreNamedAttribute", -50, 0, data_type="FLOAT", domain="POINT")
    st_a.inputs["Name"].default_value = "c3d_alpha"
    L.new(st_c.outputs["Geometry"], st_a.inputs["Geometry"])
    L.new(alpha.outputs["Value"], st_a.inputs["Value"])
    # one 1 x 1 quad per splat, UV 0..1 across it
    grid = node("GeometryNodeMeshGrid", -250, 300)
    grid.inputs["Size X"].default_value = 1.0
    grid.inputs["Size Y"].default_value = 1.0
    grid.inputs["Vertices X"].default_value = 2
    grid.inputs["Vertices Y"].default_value = 2
    st_uv = node("GeometryNodeStoreNamedAttribute", -50, 300, data_type="FLOAT2", domain="CORNER")
    st_uv.inputs["Name"].default_value = "splat_uv"
    L.new(grid.outputs["Mesh"], st_uv.inputs["Geometry"])
    L.new(grid.outputs["UV Map"], st_uv.inputs["Value"])
    size = node("ShaderNodeVectorMath", -50, -300, operation="SCALE")
    L.new(named("scale", "FLOAT_VECTOR", -250, -300), size.inputs[0])
    L.new(gi.outputs["Splat Size"], size.inputs["Scale"])
    iop = node("GeometryNodeInstanceOnPoints", 200, 0)
    L.new(st_a.outputs["Geometry"], iop.inputs["Points"])
    L.new(st_uv.outputs["Geometry"], iop.inputs["Instance"])
    L.new(named("rot", "QUATERNION", -50, -150), iop.inputs["Rotation"])
    L.new(size.outputs["Vector"], iop.inputs["Scale"])
    real = node("GeometryNodeRealizeInstances", 450, 0)
    setm = node("GeometryNodeSetMaterial", 700, 0)
    L.new(iop.outputs["Instances"], real.inputs["Geometry"])
    L.new(real.outputs["Geometry"], setm.inputs["Geometry"])
    L.new(gi.outputs["Material"], setm.inputs["Material"])
    L.new(setm.outputs["Geometry"], go.inputs["Geometry"])
    ng["c3d_version"] = SPLAT_GROUP_VERSION
    return ng


def input_identifiers(ng) -> dict:
    return {it.name: it.identifier for it in ng.interface.items_tree
            if getattr(it, "item_type", "") == "SOCKET" and it.in_out == "INPUT"}


def splat_modifier(obj):
    """Our splat modifier on obj, or None."""
    if obj is None:
        return None
    for m in obj.modifiers:
        if m.type == "NODES" and m.node_group is not None and m.node_group.name.startswith(SPLAT_GROUP):
            return m
    return None


def modifier_input(mod, name: str):
    """The 5.x modifier input item for a group input name (has .value)."""
    ident = input_identifiers(mod.node_group).get(name)
    if ident is None:
        raise KeyError(f"{mod.node_group.name} has no input '{name}'")
    return getattr(mod.properties.inputs, ident)


def set_splat_inputs(mod, **values):
    keys = {"size": "Splat Size", "opacity": "Opacity", "brightness": "Brightness", "sort": "Sort",
            "camera": "Camera", "material": "Material"}
    for k, v in values.items():
        if v is None and k not in ("camera",):
            continue
        modifier_input(mod, keys.get(k, k)).value = v
    mod.id_data.update_tag()


def add_splat_modifier(obj, camera=None):
    """camera None: sort for the scene camera, whichever it is at the time."""
    mod = obj.modifiers.new(MODIFIER_NAME, "NODES")
    mod.node_group = splat_node_group()
    set_splat_inputs(mod, material=splat_material(), camera=camera)
    return mod


# --------------------------------------------------------------------------------------------- objects
def mesh_object(name: str, positions, faces, colors=None, uvs=None, material=None, collection=None):
    me = new_mesh(name, positions, faces)
    if colors is not None:
        set_color_attribute(me, colors, "Col", "POINT")
    if uvs is not None and faces is not None and len(faces):
        set_uvs(me, uvs, faces)
    if material is not None:
        me.materials.append(material)
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob


def pointcloud_object(name: str, positions, colors=None, radii=None, collection=None):
    pos = f32(positions, 3)
    n = len(pos)
    pc = bpy.data.pointclouds.new(name)
    if n:
        pc.resize(n)
        pc.attributes["position"].data.foreach_set("vector", pos.ravel())
        rad = pc.attributes.get("radius") or pc.attributes.new("radius", "FLOAT", "POINT")
        r = np.full(n, 0.01, np.float32) if radii is None else f32(radii)
        rad.data.foreach_set("value", np.ascontiguousarray(r))
        if colors is not None:
            col = pc.attributes.new("Col", "FLOAT_COLOR", "POINT")
            c = f32(colors, 4) if np.asarray(colors).shape[-1] == 4 else \
                np.concatenate([f32(colors, 3), np.ones((n, 1), np.float32)], axis=1)
            col.data.foreach_set("color", np.ascontiguousarray(c).ravel())
    pc.materials.append(point_material())
    ob = bpy.data.objects.new(name, pc)
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob


def splat_object(name: str, attrs: dict, camera=None, collection=None):
    """attrs from splat_io.splat_quad_attributes (positions, Col, opacity, scale, rot)."""
    me = new_mesh(name, attrs["positions"])
    for key, dtype, prop in (("Col", "FLOAT_COLOR", "color"), ("opacity", "FLOAT", "value"),
                             ("scale", "FLOAT_VECTOR", "vector"), ("rot", "QUATERNION", "value")):
        a = me.attributes.new(key, dtype, "POINT")
        a.data.foreach_set(prop, np.ascontiguousarray(attrs[key], np.float32).ravel())
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    add_splat_modifier(ob, camera)
    return ob


def photo_camera(name: str, location, fov_x_deg: float, collection=None):
    """A camera where the photo was taken, looking along +Y with the photo's horizontal field of view."""
    cd = bpy.data.cameras.new(name)
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = 36.0
    fov = min(max(float(fov_x_deg), 1.0), 170.0)
    cd.lens = 18.0 / math.tan(math.radians(fov) / 2.0)
    cd.clip_start = 0.01
    cd.clip_end = 1000.0
    ob = bpy.data.objects.new(name, cd)
    ob.location = tuple(float(v) for v in location)
    ob.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob

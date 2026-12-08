"""Export for Mixxer: the active mesh (or a point cloud / splat object as one small triangle per point, at most
21,845 points) as <slug>__mesh.glb in the Mixxer-ready profile (docs/research/mixxer-ingest.md 6.1), plus
<slug>__photo.png when the mesh has a photo texture (Mixxer's "Your Picture").

Profile: core glTF 2.0 binary, one node and one mesh named C3D_<slug> with identity transform, triangles,
POSITION float32, COLOR_0 normalized unsigned short (16-bit linear, as Blender's exporter writes it and as
Chimera3D's own Mixxer GLB has it: 8 bits of linear light would band dark colours), no normals, no UVs, no
material, uint16 indices up to 65,535 vertices, Y-up in the file (Z-up, front -Y back in Blender). Draco is
optional (it becomes a required extension). Written with bpy.ops.export_scene.gltf (Blender 5.2 option names).
Point clouds keep exactly the points Chimera3D's 'export --target mixxer' keeps (mixxer.points_to_triangles).
"""
import os

import bpy
import numpy as np
from bpy.props import BoolProperty, IntProperty, StringProperty
from mathutils import Matrix

from . import mixxer, objects, splat_io
from . import splatgen as sg

FALLBACK = (0.72, 0.74, 0.78, 1.0)                    # Mixxer's own grey for meshes without colour


def _ensure_gltf():
    """Blender's glTF add-on, enabled for this session only when the user turned it off (prefs untouched)."""
    if not hasattr(bpy.ops.export_scene, "gltf"):
        import addon_utils
        addon_utils.enable("io_scene_gltf2", default_set=False, persistent=False)


COLOR_INPUTS = ("Base Color", "Color", "Emission Color", "Color1", "Color2", "A", "B", "Shader")
PHOTO_MAX_SIDE = 2048                                 # the profile's <slug>__photo.png limit


def material_sources(ob):
    """(image, base_rgba) of the first material that has an image texture feeding its colour (within 6 links
    of the output; only colour and shader inputs are followed, so a roughness or normal map is never taken
    for the photo) or a base colour."""
    for slot in getattr(ob, "material_slots", []):
        mat = slot.material
        if mat is None:
            continue
        nt = mat.node_tree
        base = tuple(mat.diffuse_color)
        if nt is None:
            return None, base
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None) or \
            next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
        frontier, seen = ([out] if out else []), set()
        for _ in range(7):
            nxt = []
            for node in frontier:
                if node is None or node.name in seen:
                    continue
                seen.add(node.name)
                if node.type == "TEX_IMAGE" and node.image is not None:
                    return node.image, base
                if node.type == "BSDF_PRINCIPLED":
                    sock = node.inputs.get("Base Color")
                    if sock is not None and not sock.is_linked:
                        base = tuple(sock.default_value)
                socks = [s for s in node.inputs if s.is_linked and s.enabled and
                         (s.type in ("RGBA", "SHADER") or node.type == "GROUP")]
                socks.sort(key=lambda s: COLOR_INPUTS.index(s.name) if s.name in COLOR_INPUTS else len(COLOR_INPUTS))
                for s in socks:
                    for link in s.links:
                        nxt.append(link.from_node)
            frontier = nxt
        return None, base
    return None, None


def readable_pixels(image):
    """image_pixels(image), or None when Blender cannot read it (a missing file, a broken texture)."""
    try:
        return objects.image_pixels(image)
    except (ValueError, RuntimeError):
        return None


def _point_colors(geo, n: int):
    """Linear RGBA per point from 'Col' / 'Color' / the active colour / 3DGS f_dc, or None."""
    attrs = geo.attributes
    cands = []
    ca = getattr(geo, "color_attributes", None)
    if ca is not None:
        try:
            if ca.active_color is not None:
                cands.append(ca.active_color.name)
        except AttributeError:
            pass
    cands += ["Col", "Color", "mx_model_col"]
    for name in cands:
        a = attrs.get(name)
        if a is not None and a.domain == "POINT" and a.data_type in ("FLOAT_COLOR", "BYTE_COLOR") and len(a.data) == n:
            buf = np.empty(n * 4, np.float32)
            a.data.foreach_get("color", buf)
            return buf.reshape(n, 4)
    if all(attrs.get(f"f_dc_{i}") is not None for i in range(3)):
        dc = np.empty((3, n), np.float32)
        for i in range(3):
            attrs[f"f_dc_{i}"].data.foreach_get("value", dc[i])
        rgb = np.clip(0.5 + splat_io.SH_C0 * dc.T, 0.0, 1.0)
        return np.concatenate([splat_io.srgb_to_linear(rgb), np.ones((n, 1), np.float32)], axis=1)
    return None


def point_radius(ob, default: float = 0.01) -> float:
    """Median world radius of a point cloud's 'radius' attribute (default without one): the triangle size for a
    cloud whose points have no spacing (one point, or all on one spot)."""
    a = ob.data.attributes.get("radius") if ob.type == "POINTCLOUD" else None
    if a is None or a.data_type != "FLOAT" or not len(a.data):
        return default
    r = np.empty(len(a.data), np.float32)
    a.data.foreach_get("value", r)
    r = np.abs(r[np.isfinite(r)])
    scale = abs(float(np.linalg.det(np.array(ob.matrix_world, np.float64)[:3, :3]))) ** (1.0 / 3.0)
    med = float(np.median(r)) * scale if len(r) else 0.0
    return med if med > 0 else default


def points_of(ob):
    """World positions and linear colours of a point cloud, or of a mesh's vertices (splat objects)."""
    geo = ob.data
    if ob.type == "POINTCLOUD":
        n = len(geo.points)
        pos = np.empty(n * 3, np.float32)
        geo.attributes["position"].data.foreach_get("vector", pos)
    else:
        n = len(geo.vertices)
        pos = np.empty(n * 3, np.float32)
        geo.vertices.foreach_get("co", pos)
    pos = pos.reshape(n, 3).astype(np.float64)
    M = np.array(ob.matrix_world, dtype=np.float64)
    pos = pos @ M[:3, :3].T + M[:3, 3]
    return pos, _point_colors(geo, n)


def bake_colors(me, ob):
    """A colour attribute for a mesh that has none: its photo texture at the UVs (nearest pixel, what Mixxer
    itself would sample), else the material colour, else Mixxer's grey."""
    image, base = material_sources(ob)
    uv = me.uv_layers.active
    px = readable_pixels(image) if image is not None and uv is not None and len(me.loops) else None
    if px is not None:
        rgb = px[..., :3].astype(np.float32) / (255.0 if px.dtype == np.uint8 else 1.0)
        lin = splat_io.srgb_to_linear(rgb)
        h, w = lin.shape[:2]
        uvs = np.empty(len(me.loops) * 2, np.float32)
        uv.uv.foreach_get("vector", uvs)
        uvs = uvs.reshape(-1, 2)
        x = np.clip((np.mod(uvs[:, 0], 1.0) * w).astype(np.int64), 0, w - 1)
        y = np.clip(((1.0 - np.mod(uvs[:, 1], 1.0)) * h).astype(np.int64), 0, h - 1)
        cols = np.concatenate([lin[y, x], np.ones((len(x), 1), np.float32)], axis=1)
        objects.set_color_attribute(me, cols, "Col", "CORNER", "BYTE_COLOR")
        return "texture"
    rgba = np.asarray(base if base is not None else FALLBACK, np.float32)
    objects.set_color_attribute(me, np.tile(rgba, (len(me.vertices), 1)), "Col", "POINT", "FLOAT_COLOR")
    what = "material colour" if base is not None else "grey (no colour found)"
    if image is not None and px is None:
        what += f" (texture {image.name} cannot be read)"
    return what


def write_photo(image, path: str) -> str:
    """<slug>__photo.png from a texture, at most PHOTO_MAX_SIDE px (area-reduced). -> path, or '' when Blender
    cannot read the texture."""
    px = readable_pixels(image)
    if px is None:
        return ""
    if max(px.shape[:2]) > PHOTO_MAX_SIDE:
        px = sg.geometry.reduce_image(px, PHOTO_MAX_SIDE)
    sg.formats.write_png(path, px)
    return path


def _has_color(me) -> bool:
    """True when the mesh has a POINT or CORNER colour attribute (made the active one if none is)."""
    cands = [a for a in me.color_attributes if a.domain in ("POINT", "CORNER")]
    if not cands:
        return False
    ca = me.color_attributes
    try:
        active = ca.active_color
    except AttributeError:
        active = None
    if active is None or active.domain not in ("POINT", "CORNER"):
        pick = next((a for a in cands if a.name in ("Col", "Color")), cands[0])
        try:
            ca.active_color = pick
        except (AttributeError, TypeError):
            ca.active_color_name = pick.name
    return True


def _resolve_folder(folder: str) -> str:
    f = (folder or "").strip()
    if not f:
        raise ValueError("choose an export folder (the Folder field, or the file browser)")
    if f.startswith("//") and not bpy.data.filepath:
        raise ValueError(f"'{f}' is relative to the .blend, which is not saved yet. save it or choose a full path")
    return os.path.abspath(bpy.path.abspath(f))


def _tri_count(me) -> int:
    n = len(me.polygons)
    if not n:
        return 0
    tot = np.empty(n, np.int32)
    me.polygons.foreach_get("loop_total", tot)
    return int((tot - 2).sum())


def export_mixxer(context, ob, folder: str, slug: str = "", draco: bool = False, center: bool = True,
                  max_points: int = mixxer.MAX_POINTS, photo: bool = True) -> dict:
    if ob is None or ob.type not in ("MESH", "POINTCLOUD"):
        raise ValueError("select a mesh, a point cloud or a splat object first")
    folder = _resolve_folder(folder)
    sg.models.ensure_dir(folder)
    slug = mixxer.slugify(slug or ob.name)
    node = "C3D_" + slug
    glb = os.path.join(folder, f"{slug}__mesh.glb")
    info = {"path": glb, "slug": slug, "node": node, "draco": bool(draco)}
    dg = context.evaluated_depsgraph_get()
    me = None
    points_mode = ob.type == "POINTCLOUD" or (objects.splat_modifier(ob) is not None) or not len(ob.data.polygons)
    try:
        if not points_mode:
            ev = ob.evaluated_get(dg)
            me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
            if not len(me.polygons):
                bpy.data.meshes.remove(me)
                me, points_mode = None, True
        if points_mode:
            pos, cols = points_of(ob)
            if not len(pos):
                raise ValueError(f"{ob.name} has no points")
            if cols is None:
                cols = np.tile(np.float32(FALLBACK), (len(pos), 1))
                info["colors"] = "grey (no colour found)"
            # (the points 'export --target mixxer' keeps from the same cloud: mixxer.points_to_triangles)
            verts, faces, vcols, tri = mixxer.points_to_triangles(pos, cols, max_points, point_size=point_radius(ob))
            if not len(faces):
                raise ValueError(f"{ob.name} has no points with finite coordinates")
            if center:
                verts = mixxer.place_on_floor(verts)
            me = objects.new_mesh(node, verts, faces)
            objects.set_color_attribute(me, vcols, "Col", "POINT", "FLOAT_COLOR")
            info.update(mode="points", points_in=tri["points_in"], points=tri["points"],
                        downsampled=tri["downsampled"], edge=tri["edge"])
        else:
            me.transform(ob.matrix_world)
            if ob.matrix_world.determinant() < 0:
                try:
                    me.flip_normals()
                except AttributeError:
                    pass
            if center and len(me.vertices):
                co = np.empty(len(me.vertices) * 3, np.float32)
                me.vertices.foreach_get("co", co)
                co = co.reshape(-1, 3)
                lo, hi = co.min(axis=0), co.max(axis=0)
                me.transform(Matrix.Translation((-(lo[0] + hi[0]) / 2.0, -(lo[1] + hi[1]) / 2.0, -lo[2])))
            if not _has_color(me):
                info["colors"] = bake_colors(me, ob)
            me.materials.clear()
            info["mode"] = "mesh"
    except BaseException:
        if me is not None and me.users == 0:              # (no orphan mesh left behind by a failed export)
            bpy.data.meshes.remove(me)
        raise
    vl = context.view_layer
    prev_sel = [o for o in vl.objects if o is not None and o.select_get()]
    prev_active = vl.objects.active
    held = []
    tmp = None
    try:
        for coll in (bpy.data.objects, bpy.data.meshes):
            ex = coll.get(node)
            if ex is not None and ex is not me:
                ex.name = node + "__c3d_hold"
                held.append(ex)
        me.name = node
        tmp = bpy.data.objects.new(node, me)
        context.scene.collection.objects.link(tmp)
        objects.select_only(context, [tmp], tmp)
        _ensure_gltf()
        res = bpy.ops.export_scene.gltf(
            filepath=glb, check_existing=False, export_format="GLB", use_selection=True, use_visible=False,
            use_renderable=False, use_active_collection=False, export_apply=False, export_yup=True,
            export_normals=False, export_texcoords=False, export_tangents=False, export_materials="NONE",
            export_vertex_color="ACTIVE", export_all_vertex_colors=False,
            export_active_vertex_color_when_no_material=True, export_attributes=False, export_animations=False,
            export_cameras=False, export_lights=False, export_extras=False, export_skins=False, export_morph=False,
            use_mesh_edges=False, use_mesh_vertices=False, export_draco_mesh_compression_enable=bool(draco),
            export_draco_mesh_compression_level=6, export_draco_position_quantization=14,
            export_draco_color_quantization=8)
        if "FINISHED" not in res:
            raise RuntimeError("the glTF exporter did not finish")
        info["verts"], info["tris"] = len(me.vertices), _tri_count(me)
    finally:
        # the selection first: after bpy.data.objects.remove the view layer lists a removed object as None
        # until Blender syncs it again (select_set may sync it: loop over a copy of the list)
        for o in [o for o in vl.objects if o is not None and o != tmp]:
            o.select_set(o in prev_sel)
        vl.objects.active = prev_active
        if tmp is not None:
            bpy.data.objects.remove(tmp, do_unlink=True)
        if me is not None and me.users == 0:
            bpy.data.meshes.remove(me)
        for ex in held:
            ex.name = node
    sg.models.tidy_sidecar(glb)                       # (COLOR_0 stays 16-bit, as the exporter wrote it)
    info["bytes"] = os.path.getsize(glb)
    summ = mixxer.glb_summary(glb)
    prims = summ["primitives"]
    if len(prims) == 1 and "POSITION" in prims[0]["attributes"] and prims[0]["indices"]:
        info["verts"] = int(prims[0]["attributes"]["POSITION"]["count"])      # as written (corner splits)
        info["tris"] = int(prims[0]["indices"]["count"]) // 3
    if len(prims) == 1 and "COLOR_0" in prims[0]["attributes"]:
        info["color_type"] = prims[0]["attributes"]["COLOR_0"]["componentType"]   # 5123 = 16-bit
    info["glb"] = summ
    if photo and info["mode"] == "mesh":
        image, _ = material_sources(ob)
        if image is not None:
            png = write_photo(image, os.path.join(folder, f"{slug}__photo.png"))
            if png:
                info["photo"] = png
            else:
                info["photo_skipped"] = f"texture {image.name} cannot be read"
    return info


class CHIMERA_SPLAT_OT_export_mixxer(bpy.types.Operator):
    bl_idname = "chimera_splat.export_mixxer"
    bl_label = "Export for Mixxer"
    bl_description = ("Write the active mesh as <name>__mesh.glb for Mixxer's Your Object (point clouds and splats "
                      "become one small triangle per point), plus <name>__photo.png when it has a photo texture")
    bl_options = {"REGISTER"}

    directory: StringProperty(name="Folder", subtype="DIR_PATH", default="", options={"SKIP_SAVE"})
    filter_folder: BoolProperty(default=True, options={"HIDDEN", "SKIP_SAVE"})
    slug: StringProperty(name="Name", default="", options={"SKIP_SAVE"},
                         description="File name stem (default: the object's name without C3D_)")
    draco: BoolProperty(name="Draco", default=False,
                        description="Much smaller; Mixxer and Blender read it, Chimera's chat viewer cannot")
    center: BoolProperty(name="Place on Floor", default=True,
                         description="Centre x/y and put the lowest point at z = 0 (the profile's placement)")
    max_points: IntProperty(name="Max Points", default=mixxer.MAX_POINTS, min=100, max=mixxer.MAX_POINTS,
                            description="Point clouds: at most this many triangles (65,535 vertices)")
    photo: BoolProperty(name="Photo PNG", default=True, description="Also write <name>__photo.png for Your Picture")

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.type in ("MESH", "POINTCLOUD")

    def invoke(self, context, event):
        if self.directory:
            return self.execute(context)
        s = getattr(context.scene, "chimera_splat", None)
        if s is not None and s.export_dir:
            self.directory = s.export_dir
            self.draco = s.export_draco
            return self.execute(context)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        ob = context.active_object
        try:
            info = export_mixxer(context, ob, self.directory, self.slug, self.draco, self.center, self.max_points,
                                 self.photo)
        except (ValueError, RuntimeError, OSError) as e:
            self.report({"ERROR"}, f"Export for Mixxer: {e}")
            return {"CANCELLED"}
        mb = info["bytes"] / 1e6
        msg = f"Mixxer GLB {info['path']} ({info['verts']:,} verts, {info['tris']:,} tris, {mb:.2f} MB)"
        if info.get("downsampled"):
            msg += f"; {info['points_in']:,} points thinned to {info['points']:,}"
        if info.get("colors"):
            msg += f"; colours from {info['colors']}"
        if info.get("photo"):
            msg += f"; photo {os.path.basename(info['photo'])}"
        elif info.get("photo_skipped"):
            msg += f"; no photo PNG ({info['photo_skipped']})"
        level = {"INFO"}
        if info["bytes"] > mixxer.HARD_LIMIT:
            level, msg = {"WARNING"}, msg + ". over 31 MB: Chimera cannot carry it. decimate it or turn on Draco"
        elif info["bytes"] > mixxer.SOFT_LIMIT:
            msg += ". over 8 MB: consider Draco or a lighter mesh"
        self.report(level, msg)
        return {"FINISHED"}


def menu_export(self, context):
    self.layout.operator(CHIMERA_SPLAT_OT_export_mixxer.bl_idname, text="Mixxer GLB (.glb)")


CLASSES = (CHIMERA_SPLAT_OT_export_mixxer,)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.TOPBAR_MT_file_export.append(menu_export)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(menu_export)
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)

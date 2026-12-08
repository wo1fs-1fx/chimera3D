"""3D View sidebar, tab 'Chimera': Photo to 3D, splat display, files (import / Mixxer export / camera), models."""
import bpy

from . import jobs, objects, pipeline, prefs


def _photo_op(layout, s, text="Photo to 3D"):
    op = layout.operator("chimera_splat.photo_to_3d", text=text, icon="IMAGE_DATA")
    op.filepath = s.image_path
    op.use_mesh, op.use_points, op.use_splats = s.make_mesh, s.make_points, s.make_splats
    op.model, op.detail, op.size = s.model, s.detail, s.size
    op.depth, op.real_depth = s.depth, s.real_depth
    op.keep_background, op.add_camera = s.keep_background, s.add_camera
    return op


class CHIMERA_SPLAT_PT_main(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Chimera"
    bl_label = "Photo to 3D"
    bl_idname = "CHIMERA_SPLAT_PT_main"

    def draw(self, context):
        layout = self.layout
        s = context.scene.chimera_splat
        job = jobs.running()
        if job is not None:
            box = layout.box()
            box.label(text=jobs.progress_text("Working", job), icon="TIME")
        col = layout.column()
        col.prop(s, "image_path", text="")
        row = col.row(align=True)
        row.prop(s, "make_mesh", toggle=True, text="Mesh")
        row.prop(s, "make_points", toggle=True, text="Points")
        row.prop(s, "make_splats", toggle=True, text="Splats")
        col.prop(s, "model")
        col.prop(s, "detail")
        col.prop(s, "size")
        row = col.row(align=True)
        sub = row.row(align=True)
        sub.enabled = not s.real_depth
        sub.prop(s, "depth")
        row.prop(s, "real_depth", text="Real", toggle=True)
        col.prop(s, "keep_background")
        col.prop(s, "add_camera")
        row = col.row()
        row.scale_y = 1.4
        row.enabled = jobs.running("chimera_splat.photo_to_3d") is None
        _photo_op(row, s)
        p = prefs.addon_prefs(context)
        folder = prefs.models_dir(p)
        rows = prefs.model_rows(folder)
        if not any(r["installed"] for r in rows):
            box = layout.box()
            gone = prefs.drive_missing(folder)
            if gone:
                box.label(text=f"Models folder's drive {gone} isn't plugged in", icon="ERROR")
            else:
                box.label(text="No depth model yet", icon="ERROR")
                if prefs.ssd_would_help(p):
                    box.label(text=f"{prefs.SSD_MODELS} isn't there: plug in that drive", icon="INFO")
                op = box.operator("chimera_splat.fetch_model", text="Fetch Model (DA3, 105 MB)", icon="IMPORT")
                op.model = "DA3"
        ok, ver = pipeline.onnxruntime_status()
        if not ok:
            runner = getattr(p, "runner", "AUTO")
            ext = getattr(p, "external_python", "")
            box = layout.box()
            if runner != "BLENDER" and ext and not pipeline.external_python_problem(ext):
                box.label(text="Depth runs in the external Python", icon="INFO")
            else:
                box.label(text="onnxruntime is missing here:", icon="ERROR")
                box.label(text="install the build for your platform,")
                box.label(text="or set External Python in preferences")


class CHIMERA_SPLAT_PT_display(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Chimera"
    bl_label = "Splat Display"
    bl_idname = "CHIMERA_SPLAT_PT_display"

    @classmethod
    def poll(cls, context):
        return objects.splat_modifier(context.active_object) is not None

    def draw(self, context):
        layout = self.layout
        mod = objects.splat_modifier(context.active_object)
        col = layout.column()
        for name, label in (("Splat Size", "Size"), ("Opacity", "Opacity"), ("Brightness", "Brightness"),
                            ("Sort", "Re-sort"), ("Camera", "Sort Camera")):
            try:
                col.prop(objects.modifier_input(mod, name), "value", text=label)
            except (KeyError, AttributeError):
                pass
        try:
            if objects.modifier_input(mod, "Camera").value is None:
                cam = context.scene.camera
                col.label(text=f"Sorted for the scene camera ({cam.name})" if cam is not None else
                          "No camera: drawn in the stored order", icon="CAMERA_DATA")
        except (KeyError, AttributeError):
            pass
        op = col.operator("chimera_splat.splat_display", text="Apply to Selected", icon="RESTRICT_SELECT_OFF")
        try:
            op.size = objects.modifier_input(mod, "Splat Size").value
            op.opacity = objects.modifier_input(mod, "Opacity").value
            op.brightness = objects.modifier_input(mod, "Brightness").value
            op.sort = objects.modifier_input(mod, "Sort").value
            op.scene_camera = objects.modifier_input(mod, "Camera").value is None   # (an own Sort Camera is kept)
        except (KeyError, AttributeError):
            pass
        n = len(context.active_object.data.vertices) if context.active_object.type == "MESH" else 0
        col.label(text=f"{n:,} splats", icon="INFO")


class CHIMERA_SPLAT_PT_files(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Chimera"
    bl_label = "Import / Export"
    bl_idname = "CHIMERA_SPLAT_PT_files"

    def draw(self, context):
        layout = self.layout
        s = context.scene.chimera_splat
        col = layout.column(align=True)
        col.operator("chimera_splat.import_splats", text="Import Splats", icon="IMPORT")
        col.operator("chimera_splat.import_points", text="Import Point Cloud", icon="IMPORT")
        col.operator("chimera_splat.apply_camera", text="Apply Camera JSON", icon="CAMERA_DATA")
        box = layout.box()
        box.label(text="Export for Mixxer", icon="EXPORT")
        box.prop(s, "export_dir")
        box.prop(s, "export_draco")
        row = box.row()
        ob = context.active_object
        row.enabled = ob is not None and ob.type in ("MESH", "POINTCLOUD")
        op = row.operator("chimera_splat.export_mixxer", text="Export Active Object", icon="EXPORT")
        op.directory = s.export_dir
        op.draco = s.export_draco


class CHIMERA_SPLAT_PT_models(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Chimera"
    bl_label = "Depth Models"
    bl_idname = "CHIMERA_SPLAT_PT_models"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        s = context.scene.chimera_splat
        folder = prefs.models_dir()
        layout.label(text=folder, icon="FILE_FOLDER")
        prefs.draw_models(layout, folder, fetch=False)
        if not prefs.drive_missing(folder):              # (draw_models says the drive is missing)
            row = layout.row(align=True)
            row.prop(s, "fetch_model", text="")
            op = row.operator("chimera_splat.fetch_model", text="Fetch Model", icon="IMPORT")
            op.model = s.fetch_model
            if not bpy.app.online_access:
                layout.label(text="Fetch needs Allow Online Access", icon="INFO")
        ok, ver = pipeline.onnxruntime_status()
        layout.label(text=f"onnxruntime: {ver}", icon="CHECKMARK" if ok else "ERROR")


CLASSES = (CHIMERA_SPLAT_PT_main, CHIMERA_SPLAT_PT_display, CHIMERA_SPLAT_PT_files, CHIMERA_SPLAT_PT_models)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)

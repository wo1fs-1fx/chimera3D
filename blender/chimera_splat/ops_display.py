"""Splat display: size, opacity, brightness and re-sort on the C3D_Splats modifier inputs (5.x API), for the
selected splat objects at once. The panel also edits the inputs of the active one directly."""
import bpy
from bpy.props import BoolProperty, FloatProperty

from . import objects


def splat_targets(context):
    sel = [o for o in context.selected_objects if objects.splat_modifier(o) is not None]
    act = context.active_object
    if act is not None and objects.splat_modifier(act) is not None and act not in sel:
        sel.append(act)
    return sel


class CHIMERA_SPLAT_OT_splat_display(bpy.types.Operator):
    bl_idname = "chimera_splat.splat_display"
    bl_label = "Splat Display"
    bl_description = "Set size, opacity, brightness and re-sorting of the selected splat objects"
    bl_options = {"REGISTER", "UNDO"}

    size: FloatProperty(name="Size", default=1.0, min=0.0, max=10.0, description="Multiplies every splat's size")
    opacity: FloatProperty(name="Opacity", default=1.0, min=0.0, max=5.0, description="Multiplies the opacity")
    brightness: FloatProperty(name="Brightness", default=1.0, min=0.0, max=10.0, description="Multiplies the colours")
    sort: BoolProperty(name="Re-sort", default=True,
                       description="Re-sort back to front whenever the camera moves (clean blending; costs time)")
    scene_camera: BoolProperty(name="Sort for Scene Camera", default=True,
                               description="Sort for the scene's active camera, whichever it is (clears Sort "
                                           "Camera). Off: keep each object's Sort Camera")

    @classmethod
    def poll(cls, context):
        return bool(splat_targets(context))

    def execute(self, context):
        targets = splat_targets(context)
        if not targets:
            self.report({"ERROR"}, "select a splat object (made by Photo to 3D or Import Splats)")
            return {"CANCELLED"}
        for ob in targets:
            vals = dict(size=self.size, opacity=self.opacity, brightness=self.brightness, sort=self.sort)
            if self.scene_camera:
                vals["camera"] = None                       # empty Camera input = the scene camera
            objects.set_splat_inputs(objects.splat_modifier(ob), **vals)
        self.report({"INFO"}, f"splat display set on {len(targets)} object(s)")
        return {"FINISHED"}


CLASSES = (CHIMERA_SPLAT_OT_splat_display,)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)

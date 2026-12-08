"""Apply a Chimera3D camera move (the JSON from `c3d camexport`) with the vendored blender_apply module."""
import os

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from . import blender_apply


class CHIMERA_SPLAT_OT_apply_camera(bpy.types.Operator, ImportHelper):
    bl_idname = "chimera_splat.apply_camera"
    bl_label = "Apply Camera JSON"
    bl_description = ("Key a camera from a Chimera3D camexport JSON the way Mixxer keys its cameras "
                      "(plain keys, quaternions, cuts held)")
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
    target: EnumProperty(name="Camera", default="JSON",
                         items=[("JSON", "From the File", "The camera named in the JSON (made when missing)"),
                                ("ACTIVE", "Active Camera", "The active object, which must be a camera")])
    set_scene: BoolProperty(name="Scene Settings", default=True,
                            description="Also set fps, frame range, active camera, motion blur and cut markers")

    def invoke(self, context, event):
        if self.properties.is_property_set("filepath") and self.filepath:   # (not the last run's ghost path)
            return self.execute(context)
        return ImportHelper.invoke(self, context, event)

    def execute(self, context):
        path = os.path.abspath(bpy.path.abspath(self.filepath)) if self.filepath else ""
        if not path or not os.path.isfile(path):
            self.report({"ERROR"}, f"no camera JSON at '{self.filepath}'. make one with: c3d camexport cam.json")
            return {"CANCELLED"}
        cam = None
        if self.target == "ACTIVE":
            cam = context.active_object
            if cam is None or cam.type != "CAMERA":
                self.report({"ERROR"}, "the active object is not a camera. select one, or use Camera: From the File")
                return {"CANCELLED"}
        name = os.path.basename(path)
        try:
            res = blender_apply.apply(path, cam, context.scene, set_scene=self.set_scene)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
            if isinstance(e, OSError):
                why = e.strerror or str(e)
            elif isinstance(e, KeyError):
                why = f"an entry without '{e.args[0] if e.args else '?'}'"
            elif isinstance(e, (AttributeError, IndexError)):
                why = "not a Chimera3D camera export"
            else:
                why = str(e).replace(path, name)
            hint = "" if "camexport" in why else ". make it again with: c3d camexport cam.json"
            self.report({"ERROR"}, (why if why.startswith(name) else f"{name}: {why}") + hint)
            return {"CANCELLED"}
        self.report({"INFO"}, f"camera {res['camera']}: {res['keys']} keys ({res.get('preset') or 'camera'}), "
                              f"frames {res['frame_start']}-{res['frame_end']}, {res['cuts']} cuts")
        return {"FINISHED"}


CLASSES = (CHIMERA_SPLAT_OT_apply_camera,)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)

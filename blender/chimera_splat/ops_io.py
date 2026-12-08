"""Import Gaussian splats (.ply 3DGS, .splat, .spz) as a sorted GN splat object, and point clouds (.ply, and the
glTF POINTS .glb / .gltf that splat-gen's Head and 'c3d export ... web' write) as native point clouds with their
colours. File > Import entries and drag and drop for .splat / .spz."""
import os

import bpy
import numpy as np
from bpy.props import CollectionProperty, EnumProperty, FloatProperty, StringProperty
from bpy.types import OperatorFileListElement
from bpy_extras.io_utils import ImportHelper

from . import mixxer, objects, splat_io

READ_ERRORS = (splat_io.ReadError, OSError, ValueError)


def read_failure(path: str, e: BaseException) -> str:
    """The report for a file the readers could not take: their own message, or (anything unforeseen in a damaged
    file) its kind, never a traceback."""
    name = os.path.basename(path)
    if isinstance(e, READ_ERRORS):
        msg = str(e)
        return msg if msg.startswith(name) else f"{name}: {msg}"
    return f"{name}: could not read it ({type(e).__name__}: {str(e)[:160]}). is it damaged? export it again"


FRAME_ITEMS = [("AUTO", "Auto", "PLY: the file's own frame comment, else OpenCV. .splat: OpenCV. .spz: its RUB frame"),
               ("OPENCV", "OpenCV", "x right, y down, z forward: the usual 3DGS frame"),
               ("ZUP", "Z-up", "As is (Blender axes: Z up, front -Y)")]


def _paths(op) -> list:
    if op.files and op.directory:
        out = [os.path.join(op.directory, f.name) for f in op.files if f.name]
        if out:
            return out
    return [op.filepath] if op.filepath else []


def given_a_file(op) -> bool:
    """True when the caller passed a file (drag and drop, a script). A path Blender restored from the last run
    is a 'ghost' value that is_property_set() does not count: then the file browser opens as usual."""
    props = op.properties
    return any(props.is_property_set(k) for k in ("filepath", "files", "directory")) and bool(_paths(op))


def splat_object_from_file(context, path: str, frame: str = "AUTO", collection=None):
    s = splat_io.read_splats(path, frame.lower())
    cam = context.scene.camera
    # a good stored order: back to front for the scene camera, else as seen from the front (-Y). It is what
    # draws while no camera exists; with one, the modifier re-sorts for the scene camera (Camera input empty).
    eye = cam.matrix_world.translation if cam is not None else splat_io.front_eye(s.positions)
    order = splat_io.back_to_front(s.positions, eye)
    s = splat_io.SplatArrays(positions=s.positions[order], scales=s.scales[order], rotations=s.rotations[order],
                             colors=s.colors[order], opacities=s.opacities[order], frame=s.frame, notes=s.notes)
    stem = mixxer.safe_name(os.path.splitext(os.path.basename(path))[0], "splats")
    ob = objects.splat_object(f"C3D_{stem}", splat_io.splat_quad_attributes(s), camera=None,
                              collection=collection or context.collection)
    objects.set_meta(ob, "splats", {"source": path, "frame": s.frame, "count": s.n})
    return ob, s


class CHIMERA_SPLAT_OT_import_splats(bpy.types.Operator, ImportHelper):
    bl_idname = "chimera_splat.import_splats"
    bl_label = "Import Gaussian Splats"
    bl_description = "Import 3DGS .ply, .splat or .spz files as splat objects (sorted, blended quads)"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".ply"
    filter_glob: StringProperty(default="*.ply;*.splat;*.spz", options={"HIDDEN"})
    files: CollectionProperty(type=OperatorFileListElement, options={"HIDDEN", "SKIP_SAVE"})
    directory: StringProperty(subtype="DIR_PATH", options={"HIDDEN", "SKIP_SAVE"})
    frame: EnumProperty(name="Frame", items=FRAME_ITEMS, default="AUTO")

    def invoke(self, context, event):
        if given_a_file(self):                           # drag and drop, or a script with a path
            return self.execute(context)
        return ImportHelper.invoke(self, context, event)

    def execute(self, context):
        paths = _paths(self)
        if not paths:
            self.report({"ERROR"}, "choose a .ply, .splat or .spz file")
            return {"CANCELLED"}
        made, lines = [], []
        for p in paths:
            try:
                ob, s = splat_object_from_file(context, p, self.frame)
            except Exception as e:  # noqa: BLE001 - a damaged file is reported, never a traceback
                self.report({"ERROR"}, read_failure(p, e))
                continue
            made.append(ob)
            note = f" ({'; '.join(s.notes)})" if s.notes else ""
            lines.append(f"{ob.name}: {s.n:,} splats{note}")
        if not made:
            return {"CANCELLED"}
        objects.select_only(context, made, made[0])
        self.report({"INFO"}, "imported " + ", ".join(lines))
        return {"FINISHED"}


class CHIMERA_SPLAT_OT_import_points(bpy.types.Operator, ImportHelper):
    bl_idname = "chimera_splat.import_points"
    bl_label = "Import Point Cloud"
    bl_description = ("Import a .ply, or the points of a .glb / .gltf (splat-gen's __points.glb), as a native point "
                      "cloud with its colours, and its radius when the file has one")
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".ply"
    filter_glob: StringProperty(default="*.ply;*.glb;*.gltf", options={"HIDDEN"})
    files: CollectionProperty(type=OperatorFileListElement, options={"HIDDEN", "SKIP_SAVE"})
    directory: StringProperty(subtype="DIR_PATH", options={"HIDDEN", "SKIP_SAVE"})
    point_size: FloatProperty(name="Point Size", default=0.0, min=0.0, soft_max=0.1, unit="LENGTH", precision=4,
                              description="Point radius in metres. 0: the file's radius, else automatic")

    def invoke(self, context, event):
        if given_a_file(self):
            return self.execute(context)
        return ImportHelper.invoke(self, context, event)

    def execute(self, context):
        paths = _paths(self)
        if not paths:
            self.report({"ERROR"}, "choose a .ply, .glb or .gltf file")
            return {"CANCELLED"}
        made, lines = [], []
        for path in paths:
            try:
                p = splat_io.read_points(path)
            except Exception as e:  # noqa: BLE001 - a damaged file is reported, never a traceback
                self.report({"ERROR"}, read_failure(path, e))
                continue
            if p.n == 0:
                self.report({"ERROR"}, f"{os.path.basename(path)} has no points")
                continue
            if self.point_size > 0:
                radii = np.full(p.n, self.point_size, np.float32)
            elif p.radii is not None:
                radii = p.radii
            else:
                radii = np.full(p.n, splat_io.spread_radius(p.positions), np.float32)
            cols = p.colors if p.colors is not None else np.tile(np.float32([0.6, 0.6, 0.6, 1.0]), (p.n, 1))
            stem = mixxer.safe_name(os.path.splitext(os.path.basename(path))[0], "points")
            ob = objects.pointcloud_object(f"C3D_{stem}", p.positions, cols, radii, context.collection)
            objects.set_meta(ob, "points", {"source": path, "count": p.n})
            made.append(ob)
            note = f" ({'; '.join(p.notes)})" if p.notes else ""
            lines.append(f"{ob.name}: {p.n:,} points, radius {float(np.median(radii)):.4f} m{note}")
        if not made:
            return {"CANCELLED"}
        objects.select_only(context, made, made[0])
        self.report({"INFO"}, "imported " + ", ".join(lines))
        return {"FINISHED"}


class CHIMERA_SPLAT_FH_splats(bpy.types.FileHandler):
    bl_idname = "CHIMERA_SPLAT_FH_splats"
    bl_label = "Gaussian splats"
    bl_import_operator = "chimera_splat.import_splats"
    bl_file_extensions = ".splat;.spz"

    @classmethod
    def poll_drop(cls, context):
        return context.area is not None and context.area.type == "VIEW_3D"


def menu_import(self, context):
    self.layout.operator(CHIMERA_SPLAT_OT_import_splats.bl_idname, text="Gaussian Splats (.ply .splat .spz)")
    self.layout.operator(CHIMERA_SPLAT_OT_import_points.bl_idname, text="Point Cloud as Points (.ply .glb .gltf)")


CLASSES = (CHIMERA_SPLAT_OT_import_splats, CHIMERA_SPLAT_OT_import_points, CHIMERA_SPLAT_FH_splats)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.TOPBAR_MT_file_import.append(menu_import)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_import)
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)

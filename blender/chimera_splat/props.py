"""Per-scene panel settings (scene.chimera_splat)."""
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty

from .prefs import DETAIL_ITEMS, FETCH_ITEMS, MODEL_ITEMS

DETAIL_DEFAULT_ITEMS = [("DEFAULT", "Default", "The default detail from the add-on preferences")] + DETAIL_ITEMS


class ChimeraSplatSettings(bpy.types.PropertyGroup):
    image_path: StringProperty(name="Photo", subtype="FILE_PATH", default="",
                               description="Photo to turn into 3D (.jpg .png .webp .tif .exr ...)")
    make_mesh: BoolProperty(name="Depth Mesh", default=True,
                            description="Triangle mesh with the photo's colours (Mixxer takes meshes)")
    make_points: BoolProperty(name="Point Cloud", default=True, description="Native point cloud, one point per pixel cell")
    make_splats: BoolProperty(name="Splats", default=True, description="Gaussian splats (Blender only, not Mixxer)")
    model: EnumProperty(name="Model", items=MODEL_ITEMS, default="AUTO")
    detail: EnumProperty(name="Detail", items=DETAIL_DEFAULT_ITEMS, default="DEFAULT")
    size: FloatProperty(name="Size", default=2.0, min=0.01, soft_max=20.0, unit="LENGTH",
                        description="Longest side in metres")
    depth: FloatProperty(name="Depth", default=1.0, min=0.0, max=5.0, step=10,
                         description="Relief: 1 = automatic (no deeper than wide), 0.5 flatter, 2 deeper, 0 flat")
    real_depth: BoolProperty(name="Real Depth", default=False,
                             description="Keep the depth as the model measured it (no squeeze), for orbiting")
    keep_background: BoolProperty(name="Keep Background", default=False,
                                  description="Keep sky and backdrop instead of removing them")
    add_camera: BoolProperty(name="Photo Camera", default=True,
                             description="Add a camera where the photo was taken (scene camera when there is none)")
    fetch_model: EnumProperty(name="Model", items=FETCH_ITEMS, default="DA3")
    export_dir: StringProperty(name="Folder", subtype="DIR_PATH", default="",
                               description="Where Export for Mixxer writes <name>__mesh.glb (and __photo.png)")
    export_draco: BoolProperty(name="Draco", default=False,
                               description="Draco-compressed GLB: much smaller; Mixxer and Blender read it, but it "
                                           "adds a required extension and Chimera's chat viewer cannot show it")


def register():
    bpy.utils.register_class(ChimeraSplatSettings)
    bpy.types.Scene.chimera_splat = PointerProperty(type=ChimeraSplatSettings)


def unregister():
    del bpy.types.Scene.chimera_splat
    bpy.utils.unregister_class(ChimeraSplatSettings)

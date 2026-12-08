"""Add-on preferences: models folder, where the depth model runs, default detail."""
import os
import sys
import time

import bpy
from bpy.props import EnumProperty, StringProperty

from . import pipeline
from . import splatgen as sg

SSD_MODELS = "/Volumes/Extreme SSD/Chimera3D_SSD/models"      # Chimera3D's data drive on the main Mac
ENV_MODELS = "CHIMERA3D_MODELS"

DETAIL_ITEMS = [("DRAFT", "Draft", "Fast, fewer points (60k points / splats, 20k mesh vertices)"),
                ("NORMAL", "Normal", "200k points and splats, 65k mesh vertices"),
                ("HIGH", "High", "500k points, 250k splats, a sharper depth model input")]
MODEL_ITEMS = [("AUTO", "Auto", "The first installed of DA3, DA2, MoGe"),
               ("DA3", "DA3", "Depth Anything 3 Small: depth + camera, fast (default)"),
               ("DA2", "DA2", "Depth Anything V2 Small: relative depth, camera guessed"),
               ("MOGE", "MoGe", "MoGe-2 ViT-S: 3D points + normals + sky mask, slower")]
COREML_DESCRIPTION = (
    "Apple CoreML (macOS only; the first run compiles the model). When the depth model runs in this Blender, macOS "
    "keeps CoreML's compiled copy (50-80 MB each Blender session that uses it) in "
    "~/Library/Caches/org.blenderfoundation.blender/com.apple.e5rt.e5bundlecache on the system disk: delete that "
    "folder to free the space. With Depth Runs In: External Python it goes to a folder in the models folder that is "
    "removed after each run. CPU writes nothing")
FETCH_ITEMS = [("DA3", "DA3 (105 MB)", "Depth Anything 3 Small, Apache-2.0 (default)"),
               ("DA2", "DA2 (99 MB)", "Depth Anything V2 Small, Apache-2.0"),
               ("MOGE", "MoGe (141 MB)", "MoGe-2 ViT-S, MIT")]


def addon_prefs(context=None):
    context = context or bpy.context
    a = context.preferences.addons.get(__package__)
    return a.preferences if a is not None else None


def default_models_dir() -> str:
    """$CHIMERA3D_MODELS, else the Chimera3D SSD folder when it is connected, else this extension's own user
    folder. Worked out at every call, so plugging the SSD in while Blender runs is enough (the preference's
    empty default means this)."""
    env = os.environ.get(ENV_MODELS, "").strip()
    if env:
        return os.path.abspath(os.path.expanduser(env))
    if os.path.isdir(SSD_MODELS):
        return SSD_MODELS
    return own_models_dir()


def _own_models_path() -> str:
    try:
        return bpy.utils.extension_path_user(__package__, path="models")
    except ValueError:                                   # (not loaded as an extension)
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def _make_dir(path: str) -> bool:
    try:
        os.makedirs(path, exist_ok=True)
        return True
    except OSError:
        return False


def own_models_dir() -> str:
    """This add-on's own models folder, made when it can be. Never '': Blender's create=True returns '' when the
    folder can't be made, and the depth code would then fall back to ~/.cache/splatgen/models without a word;
    a folder that can't be made is named in the messages and refused by Fetch Model instead."""
    own = _own_models_path()
    _make_dir(own)
    return own


def models_dir(prefs=None) -> str:
    """The Models Folder preference (an empty field, the default, means default_models_dir(), checked now)."""
    prefs = prefs if prefs is not None else addon_prefs()
    p = (getattr(prefs, "models_dir", "") or "").strip()
    if p:
        return os.path.abspath(bpy.path.abspath(p))
    return default_models_dir()


def _drive_root(path: str) -> str:
    """The mount point of the drive a path is on: /Volumes/<name> (macOS), /media/<user>/<name>,
    /run/media/<user>/<name> or /mnt/<name> (Linux), the drive letter (Windows); '' for other paths (the rule of
    Chimera3D's config.drive_root)."""
    p = os.path.abspath(os.path.expanduser(path))
    if os.name == "nt":
        drive = os.path.splitdrive(p)[0]
        return drive + "\\" if drive else ""
    parts = p.split(os.sep)
    if len(parts) > 2 and parts[1] == "Volumes" and sys.platform == "darwin":
        return os.sep.join(parts[:3])
    if len(parts) > 3 and parts[1] == "media":
        return os.sep.join(parts[:4])
    if len(parts) > 4 and parts[1] == "run" and parts[2] == "media":
        return os.sep.join(parts[:5])
    if len(parts) > 2 and parts[1] == "mnt":
        return os.sep.join(parts[:3])
    return ""


def drive_missing(path: str) -> str:
    """The drive's mount point when the drive path is on isn't connected, else ''. /Volumes/Macintosh HD is a link
    to / (present); a leftover folder in /Volumes that is no mount counts as not connected (writing there would fill
    the system disk)."""
    root = _drive_root(path)
    if not root:
        return ""
    if os.name == "nt" or os.path.islink(root):
        return "" if os.path.isdir(root) else root
    if not os.path.isdir(root) or (sys.platform == "darwin" and not os.path.ismount(root)):
        return root
    return ""


def ssd_would_help(p=None) -> bool:
    """Plugging the Chimera3D SSD in would change the models folder in use: macOS, automatic mode (an empty Models
    Folder and no $CHIMERA3D_MODELS), and the SSD's drive isn't connected."""
    p = p if p is not None else addon_prefs()
    return (sys.platform == "darwin" and not (getattr(p, "models_dir", "") or "").strip()
            and not os.environ.get(ENV_MODELS, "").strip() and bool(drive_missing(SSD_MODELS)))


def no_model_message(folder: str, short: str = "DA3") -> str:
    """Why folder has no depth model and what to press. A folder on a drive that isn't plugged in says so (Fetch
    Model can't write there), and the add-on's own folder says that the SSD folder isn't there before it offers a
    download onto this disk."""
    gone = drive_missing(folder)
    if gone:
        return f"the models folder {folder} isn't there: is the drive {gone} plugged in?"
    msg = f"no depth model in {folder}"
    if os.path.abspath(folder) == os.path.abspath(_own_models_path()) and ssd_would_help():
        msg += f" (this add-on's own folder, used because {SSD_MODELS} isn't there: plug that drive in to use it)"
    return msg + (f". press Fetch Model ({short}, 105 MB, once) in the Chimera tab, or set the models folder in the "
                  "add-on preferences")


def coreml_cache_dir() -> str:
    return bpy.utils.extension_path_user(__package__, path="coreml_cache", create=True)


_STATUS = {"t": 0.0, "key": None, "rows": []}


def model_rows(folder: str, max_age: float = 2.0):
    """splatgen.models.list_models(folder), cached for a moment (panels redraw often)."""
    now = time.time()
    if _STATUS["key"] != folder or now - _STATUS["t"] > max_age:
        try:
            _STATUS["rows"] = sg.models.list_models(folder)
        except OSError:
            _STATUS["rows"] = []
        _STATUS["t"], _STATUS["key"] = now, folder
    return _STATUS["rows"]


def forget_model_rows():
    _STATUS["t"] = 0.0


def draw_models(layout, folder: str, fetch: bool = True):
    rows = model_rows(folder)
    col = layout.column(align=True)
    gone = drive_missing(folder)
    if gone:
        col.label(text=f"Models folder's drive {gone} isn't plugged in", icon="ERROR")
    for r in rows:
        row = col.row(align=True)
        ok = r["installed"]
        row.label(text=f"{r['short'].upper()}  {r['bytes'] / 1e6:.0f} MB  {r['licence']}",
                  icon="CHECKMARK" if ok else "X")
        if fetch and not ok and not gone:
            op = row.operator("chimera_splat.fetch_model", text="Fetch", icon="IMPORT")
            op.model = r["short"].upper()
    return rows


class ChimeraSplatPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    models_dir: StringProperty(
        name="Models Folder", subtype="DIR_PATH", default="",
        description="Folder with the depth models (da3-small, da2-small, moge2-vits). Empty (the default): "
                    "automatic, checked each time: $CHIMERA3D_MODELS, else the Chimera3D SSD folder when it is "
                    "connected, else this add-on's own data folder")
    runner: EnumProperty(
        name="Depth Runs In", default="AUTO",
        items=[("AUTO", "Auto", "This Blender when onnxruntime is bundled, else the external Python"),
               ("BLENDER", "This Blender", "The onnxruntime bundled with this add-on"),
               ("EXTERNAL", "External Python", "Chimera3D's Python runs python -m splatgen")])
    provider: EnumProperty(
        name="Device", default="CPU",
        items=[("CPU", "CPU", "onnxruntime on the CPU (measured fastest for these models on Apple silicon)"),
               ("COREML", "CoreML", COREML_DESCRIPTION)])
    detail: EnumProperty(name="Default Detail", items=DETAIL_ITEMS, default="NORMAL")
    external_python: StringProperty(
        name="External Python", subtype="FILE_PATH", default="",
        description="Chimera3D's Python, e.g. Chimera3D/.venv/bin/python (needs numpy, onnxruntime, Pillow). "
                    "Used when onnxruntime is missing in this Blender")

    def draw(self, context):
        layout = self.layout
        folder = models_dir(self)
        box = layout.box()
        box.prop(self, "models_dir")
        box.label(text=f"In use: {folder}", icon="FILE_FOLDER")
        draw_models(box, folder)
        if not bpy.app.online_access:
            box.label(text="Fetch needs Allow Online Access (System > Network)", icon="INFO")
        col = layout.column()
        col.prop(self, "detail")
        col.prop(self, "runner")
        col.prop(self, "provider")
        col.prop(self, "external_python")
        ok, ver = pipeline.onnxruntime_status()
        col.label(text=f"onnxruntime in this Blender: {ver}", icon="CHECKMARK" if ok else "ERROR")
        if self.external_python:
            prob = pipeline.external_python_problem(self.external_python)
            col.label(text=prob or "External Python found", icon="ERROR" if prob else "CHECKMARK")


def register():
    sg.models.FETCH_HINT = "Fetch Model ({short}) in the Chimera tab"
    bpy.utils.register_class(ChimeraSplatPreferences)


def unregister():
    bpy.utils.unregister_class(ChimeraSplatPreferences)

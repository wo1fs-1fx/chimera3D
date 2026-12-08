"""Photo to 3D: one photo -> depth mesh (Mixxer-ready), native point cloud and Gaussian splats, all C3D_*."""
import os

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty

from . import exif, jobs, mixxer, objects, pipeline, prefs, splat_io
from . import splatgen as sg
from .props import DETAIL_DEFAULT_ITEMS

RUNNER_ITEMS = [("PREFS", "Preferences", "As set in the add-on preferences"),
                ("BLENDER", "This Blender", "The bundled onnxruntime"),
                ("EXTERNAL", "External Python", "python -m splatgen in the external Python")]


def choose_runner(pref: str, python: str) -> str:
    """'blender' or 'external' for the preference AUTO | BLENDER | EXTERNAL; PipelineError says what to do."""
    if pref == "EXTERNAL":
        prob = pipeline.external_python_problem(python)
        if prob:
            raise pipeline.PipelineError(f"{prob}. set External Python in the add-on preferences "
                                         "(e.g. Chimera3D/.venv/bin/python)")
        return "external"
    ok, _ = pipeline.onnxruntime_status()
    if ok:
        try:
            pipeline.check_onnxruntime()
            return "blender"
        except pipeline.PipelineError:
            if pref == "BLENDER" or pipeline.external_python_problem(python):
                raise
            return "external"
    if pref != "BLENDER" and python and not pipeline.external_python_problem(python):
        return "external"
    raise pipeline.PipelineError(pipeline.missing_runtime_message())


def check_models(model: str, folder: str):
    """PipelineError naming what to press when the depth model is not in the folder."""
    M = sg.models
    if os.environ.get(pipeline.ENV_FAKE, "").strip().lower() not in ("", "0", "no", "off", "false"):
        return                                           # synthetic depth (tests): no weights needed
    gone = prefs.drive_missing(folder)
    if gone:
        raise pipeline.PipelineError(prefs.no_model_message(folder))
    if model in ("", "auto"):
        if M.first_installed(folder) is None:
            raise pipeline.PipelineError(prefs.no_model_message(folder))
        return
    key = M.resolve_key(model)
    if not M.installed(key, folder):
        others = [M.short_name(k).upper() for k in M.ORDER if M.installed(k, folder)]
        alt = f", or choose Model: Auto ({others[0]} is installed)" if others else ""
        raise pipeline.PipelineError(f"{M.short_name(key).upper()} is not installed in {folder}. press Fetch Model "
                                     f"with {M.short_name(key).upper()} selected{alt}")


def build_photo_objects(context, res: pipeline.PhotoResult, slug: str, add_camera: bool, source: str,
                        extra: dict = None) -> dict:
    """Blender objects from a PhotoResult, in a new collection C3D_<slug>. Main thread only. extra: more
    entries for the objects' c3d_meta."""
    scene = context.scene
    col = objects.new_collection(context, f"C3D_{slug}")
    meta = {"source": source, "model": res.model, "runner": res.runner,
            "camera": [round(float(v), 5) for v in res.camera], "camera_looks": "+Y",
            "fov_deg": [round(float(v), 3) for v in res.fov], "size": [round(float(v), 4) for v in res.size],
            "relief": res.relief, "removed_background": round(float(res.removed), 4)}
    meta.update(extra or {})
    made, info = [], {"collection": col.name}
    cam = None
    if add_camera:
        cam = objects.photo_camera(f"C3D_{slug}_cam", res.camera, res.fov[0], col)
        if scene.camera is None:
            scene.camera = cam
        info["camera"] = cam.name
    m = res.mesh
    if m is not None:
        img = None
        if res.photo is not None:
            img = objects.image_from_rgba(f"C3D_{slug}_photo", res.photo)
        elif res.photo_path:
            src = bpy.data.images.load(res.photo_path)
            try:
                img = objects.image_from_rgba(f"C3D_{slug}_photo", objects.image_pixels(src))
            finally:
                bpy.data.images.remove(src)
        mat = objects.photo_material(f"C3D_{slug}_photo", img) if img is not None else None
        ob = objects.mesh_object(f"C3D_{slug}", m["positions"], m["faces"], m["colors"], m["uvs"], mat, col)
        objects.set_meta(ob, "mesh", meta)
        made.append(ob)
        info.update(mesh=ob.name, mesh_verts=len(m["positions"]), mesh_tris=len(m["faces"]))
    p = res.points
    if p is not None:
        ob = objects.pointcloud_object(f"C3D_{slug}_points", p["positions"], p["colors"], p["radii"], col)
        objects.set_meta(ob, "points", meta)
        made.append(ob)
        info.update(points=ob.name, point_count=len(p["positions"]))
    s = res.splats
    if s is not None:
        order = splat_io.back_to_front(s["positions"], res.camera)     # right order seen from the photo camera
        arr = splat_io.SplatArrays(positions=np.asarray(s["positions"])[order], scales=np.asarray(s["scales"])[order],
                                   rotations=np.asarray(s["rotations"])[order], colors=np.asarray(s["colors"])[order],
                                   opacities=np.asarray(s["opacities"])[order])
        # (Camera input empty: the splats re-sort for whatever the scene camera is, now or later)
        ob = objects.splat_object(f"C3D_{slug}_splats", splat_io.splat_quad_attributes(arr), camera=None,
                                  collection=col)
        objects.set_meta(ob, "splats", meta)
        made.append(ob)
        info.update(splats=ob.name, splat_count=arr.n)
    if made:
        objects.select_only(context, made, made[0])
    return info


class CHIMERA_SPLAT_OT_photo_to_3d(jobs.JobOperator, bpy.types.Operator):
    bl_idname = "chimera_splat.photo_to_3d"
    bl_label = "Photo to 3D"
    bl_description = ("Make a depth mesh, a point cloud and Gaussian splats from one photo with a depth model. "
                      "Runs in the background: Esc cancels")
    bl_options = {"UNDO"}
    job_label = "Photo to 3D"

    filepath: StringProperty(name="Photo", subtype="FILE_PATH", default="", options={"SKIP_SAVE"})
    filter_image: BoolProperty(default=True, options={"HIDDEN", "SKIP_SAVE"})
    filter_folder: BoolProperty(default=True, options={"HIDDEN", "SKIP_SAVE"})
    image: StringProperty(name="Image", default="", options={"SKIP_SAVE"},
                          description="An image already in this file, by name (instead of a file)")
    use_mesh: BoolProperty(name="Depth Mesh", default=True)
    use_points: BoolProperty(name="Point Cloud", default=True)
    use_splats: BoolProperty(name="Splats", default=True)
    model: EnumProperty(name="Model", items=prefs.MODEL_ITEMS, default="AUTO")
    detail: EnumProperty(name="Detail", items=DETAIL_DEFAULT_ITEMS, default="DEFAULT")
    size: FloatProperty(name="Size", default=2.0, min=0.01, soft_max=20.0, unit="LENGTH")
    depth: FloatProperty(name="Depth", default=1.0, min=0.0, max=5.0)
    real_depth: BoolProperty(name="Real Depth", default=False)
    keep_background: BoolProperty(name="Keep Background", default=False)
    add_camera: BoolProperty(name="Photo Camera", default=True)
    name: StringProperty(name="Name", default="", options={"SKIP_SAVE"},
                         description="Object name (default: the photo's file name)")
    wait: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"},
                       description="Run here and return when done (scripts)")
    runner: EnumProperty(items=RUNNER_ITEMS, default="PREFS", options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return jobs.running(cls.bl_idname) is None

    def draw(self, context):                             # shown in the file browser
        layout = self.layout
        row = layout.row(align=True)
        row.prop(self, "use_mesh", toggle=True)
        row.prop(self, "use_points", toggle=True)
        row.prop(self, "use_splats", toggle=True)
        layout.prop(self, "model")
        layout.prop(self, "detail")
        layout.prop(self, "size")
        row = layout.row(align=True)
        sub = row.row(align=True)
        sub.enabled = not self.real_depth
        sub.prop(self, "depth")
        row.prop(self, "real_depth", text="Real", toggle=True)
        layout.prop(self, "keep_background")
        layout.prop(self, "add_camera")

    def invoke(self, context, event):
        if not self.filepath and not self.image:
            context.window_manager.fileselect_add(self)
            return {"RUNNING_MODAL"}
        return self.execute(context)

    # ------------------------------------------------------------------ main thread: before the job
    def _pixels(self):
        """-> (RGBA array, row 0 = top, turned upright by its EXIF orientation; source path; name stem;
        {'orientation', 'focal_35mm'} from the file's EXIF)."""
        created = False
        exif_src = None
        if self.image:
            img = bpy.data.images.get(self.image)
            if img is None:
                raise pipeline.PipelineError(f"no image named '{self.image}' in this file")
            path = bpy.path.abspath(img.filepath) if img.filepath and not img.packed_file else ""
            stem = os.path.splitext(img.name)[0]
            if img.packed_file is not None:
                try:
                    exif_src = bytes(img.packed_file.data)
                except (AttributeError, TypeError, ValueError):
                    exif_src = None
            elif path and os.path.isfile(path):
                exif_src = path
        else:
            path = os.path.abspath(bpy.path.abspath(self.filepath)) if self.filepath else ""
            if not path:
                raise pipeline.PipelineError("choose a photo first (the Photo field, or the file browser)")
            if os.path.isdir(path):
                raise pipeline.PipelineError(f"{path} is a folder. choose an image file (.jpg .png .webp)")
            if not os.path.isfile(path):
                raise pipeline.PipelineError(f"no file at {path}. choose an existing photo")
            n0 = len(bpy.data.images)
            try:
                img = bpy.data.images.load(path, check_existing=True)
            except RuntimeError as e:
                raise pipeline.PipelineError(f"Blender cannot read {os.path.basename(path)} "
                                             f"({str(e).splitlines()[0][:100]}). use a .jpg, .png or .webp picture")
            created = len(bpy.data.images) > n0
            stem = os.path.splitext(os.path.basename(path))[0]
            exif_src = path
        try:
            w, h = int(img.size[0]), int(img.size[1])
            if w < 1 or h < 1:
                raise pipeline.PipelineError(f"Blender cannot read {os.path.basename(path) or img.name} (no "
                                             "pixels). use a .jpg, .png or .webp picture")
            big = max(w, h)
            if created and big > 2 * pipeline.PHOTO_MAX_SIDE:     # our own copy: shrink it in C before reading
                s = pipeline.PHOTO_MAX_SIDE / float(big)            # (a 48 MP photo would be 0.8 GB of floats)
                img.scale(max(1, round(w * s)), max(1, round(h * s)))
            rgba = objects.image_pixels(img)
        except ValueError as e:
            raise pipeline.PipelineError(str(e))
        finally:
            if created:
                bpy.data.images.remove(img)
        meta = exif.read_photo_exif(exif_src) if exif_src else {"orientation": 1, "focal_35mm": None}
        if meta["orientation"] != 1:                     # Blender ignores EXIF: turn it upright like Chimera3D
            rgba = np.ascontiguousarray(exif.apply_orientation(rgba, meta["orientation"]))
        if min(rgba.shape[:2]) < 32:
            raise pipeline.PipelineError(f"the picture is too small ({rgba.shape[1]}x{rgba.shape[0]} px). "
                                         "use a photo at least 32 px wide")
        return rgba, path, stem, meta

    def _options(self, context, source: str) -> pipeline.PhotoOptions:
        p = prefs.addon_prefs(context)
        outs = tuple(o for o, on in (("mesh", self.use_mesh), ("points", self.use_points),
                                     ("splats", self.use_splats)) if on)
        if not outs:
            raise pipeline.PipelineError("choose at least one output: Depth Mesh, Point Cloud or Splats")
        detail = (getattr(p, "detail", "NORMAL") if self.detail == "DEFAULT" else self.detail).lower()
        model = self.model.lower()
        folder = prefs.models_dir(p)
        python = getattr(p, "external_python", "") or ""
        runner = choose_runner(self.runner if self.runner != "PREFS" else getattr(p, "runner", "AUTO"), python)
        check_models(model, folder)
        provider = getattr(p, "provider", "CPU").lower()
        return pipeline.PhotoOptions(
            outputs=outs, model=model, detail=detail, size=float(self.size),
            depth="real" if self.real_depth else float(self.depth), keep_background=bool(self.keep_background),
            models_dir=folder, provider=provider, cache_dir=prefs.coreml_cache_dir() if provider == "coreml" else None,
            runner=runner, python=python, image_path=source)

    def execute(self, context):
        try:
            rgba, source, stem, meta = self._pixels()
            opts = self._options(context, source)
        except (pipeline.PipelineError, sg.SplatgenError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        opts.focal_35mm = meta.get("focal_35mm")         # the lens as a field-of-view hint (DA2, MoGe)
        opts.fov_x = exif.fov_x_from_35mm(opts.focal_35mm, rgba.shape[1], rgba.shape[0])
        opts.orientation = int(meta.get("orientation", 1))
        if self.filepath and not self.image:
            try:
                context.scene.chimera_splat.image_path = self.filepath
            except AttributeError:
                pass
        self._slug = mixxer.safe_name(self.name or stem)
        self._source = source or self.image
        self._opts = opts
        return self.start_job(context, pipeline.Job(pipeline.run_photo, rgba, opts, name="photo"), self.wait)

    # ------------------------------------------------------------------ main thread: after the job
    def finish_job(self, context, job):
        if job.error is not None:
            return self.job_failed(job)
        res = job.result
        o = self._opts
        extra = {}
        if o.orientation != 1:
            extra["exif_orientation"] = o.orientation               # turned upright before the depth model
        if o.fov_x:
            extra["fov_hint_deg"] = round(o.fov_x, 3)               # from the EXIF 35 mm focal length
        try:
            info = build_photo_objects(context, res, self._slug, self.add_camera, self._source, extra)
        except (RuntimeError, ValueError, TypeError, MemoryError) as e:     # (Blender refused a datablock)
            import traceback
            traceback.print_exception(e)
            self.report({"ERROR"}, f"Photo to 3D could not make the objects ({type(e).__name__}: {str(e)[:160]}). "
                                   "details are in the system console")
            return {"CANCELLED"}
        finally:
            res.cleanup()
        parts = []
        if "mesh" in info:
            parts.append(f"mesh {info['mesh_verts']:,} verts / {info['mesh_tris']:,} tris")
        if "points" in info:
            parts.append(f"{info['point_count']:,} points")
        if "splats" in info:
            parts.append(f"{info['splat_count']:,} splats")
        skipped = [o for o in self._opts.outputs if o not in info]
        sz = res.size
        msg = (f"Photo to 3D {self._slug}: " + (", ".join(parts) or "nothing") +
               f"; {sz[0]:.2f} x {sz[1]:.2f} x {sz[2]:.2f} m ({sg.models.short_name(res.model)}, "
               f"depth {float(res.seconds.get('depth', 0)):.1f} s, total {job.elapsed():.1f} s)")
        kept = float(res.relief.get("k", 1.0) or 1.0)
        if not res.relief.get("real") and abs(float(res.relief.get("depth", 1.0)) - 1.0) < 1e-9 and kept < 0.995:
            msg += f"; depth squeezed to {max(round(100 * kept), 1)}% (Real Depth keeps it)"
        if res.removed >= 0.01:
            msg += f"; background removed {round(100 * res.removed)}%"
        if skipped:
            msg += "; no " + ", ".join(skipped) + " left (try Keep Background or Detail: High)"
        if res.notes:
            msg += "; " + "; ".join(res.notes)
        self.report({"INFO"}, msg)
        self.last_info = info
        return {"FINISHED"}


CLASSES = (CHIMERA_SPLAT_OT_photo_to_3d,)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)

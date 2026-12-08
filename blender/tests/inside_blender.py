"""Chimera Splat end-to-end checks, run INSIDE an isolated headless Blender 5.2 with the extension installed:

    BLENDER_USER_RESOURCES=<tmp> blender -b --factory-startup --python-exit-code 1 --python inside_blender.py -- <args.json>

run_ext_test.py writes args.json (photo, folders, files made by Chimera3D, the external Python). Every step
records named checks; the report goes to args['result'] and the script exits 1 when any check failed.
Steps: extension + bundled onnxruntime, Photo to 3D with the real DA3 model (objects, counts, attributes,
colours vs the photo, placement), two 384x256 renders compared with the photo (args['engine']: EEVEE, the
default, or CYCLES on the CPU, which leaves no shader cache on the system disk), splat display controls, imports
of 3DGS .ply / .splat / .spz and point .ply / .glb written by Chimera3D (and damaged files: a clear error, never a
traceback), Export for Mixxer (+ Draco, + a point cloud: Chimera3D's points, 16-bit colours) and re-import,
camexport JSON, the external-Python runner against the in-Blender one, Fetch Model (verify only: no network),
error paths, and every panel's draw code against a recording layout.
"""
import importlib
import json
import math
import os
import sys
import threading
import time
import traceback

import bpy
import numpy as np

A = json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8"))
EXT = "bl_ext.user_default.chimera_splat"
FAKE = "CHIMERA3D_FAKE_DEPTH"
R = {"checks": {}, "failed": [], "numbers": {}, "renders": {}, "files": {}}
ext = None


def check(name, cond, detail=""):
    R["checks"][name] = {"ok": bool(cond), "detail": str(detail)[:400]}
    if not cond:
        R["failed"].append(name)
    return bool(cond)


def num(name, value):
    R["numbers"][name] = value if not isinstance(value, (np.floating, np.integer)) else value.item()
    return value


STEPS = []


def step(fn):
    STEPS.append(fn)
    return fn


def run_steps():
    for fn in STEPS:
        t0 = time.time()
        try:
            fn()
        except Exception:  # noqa: BLE001 - recorded as a failure, the next step still runs
            tb = traceback.format_exc()
            R["checks"][fn.__name__ + ":exception"] = {"ok": False, "detail": tb[-1500:]}
            R["failed"].append(fn.__name__ + ":exception")
            print(tb)
        num(f"seconds_{fn.__name__}", round(time.time() - t0, 2))


# ------------------------------------------------------------------------------------------------ helpers
def srgb_to_linear(c):
    c = np.clip(np.asarray(c, np.float64), 0, None)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def load_rgba(path):
    """(H, W, 4) float 0..1 as stored (sRGB for PNGs), row 0 = top."""
    img = bpy.data.images.load(path, check_existing=False)
    try:
        w, h = img.size
        a = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(a)
        return a.reshape(h, w, 4)[::-1].copy()
    finally:
        bpy.data.images.remove(img)


def attr_array(geo, name, prop, width):
    a = geo.attributes[name]
    buf = np.empty(len(a.data) * width, np.float32)
    a.data.foreach_get(prop, buf)
    return buf.reshape(-1, width) if width > 1 else buf


def mesh_arrays(me):
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    me.calc_loop_triangles()
    tris = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tris)
    return co.reshape(-1, 3).astype(np.float64), tris.reshape(-1, 3)


def world_mesh(ob):
    co, tris = mesh_arrays(ob.data)
    M = np.array(ob.matrix_world, np.float64)
    return co @ M[:3, :3].T + M[:3, 3], tris


def face_normal_y(co, tris):
    n = np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]])
    area = np.linalg.norm(n, axis=1)
    return float(n[:, 1].sum() / max(area.sum(), 1e-30))       # area-weighted mean normal y


def covariance(scales, quats):
    S = ext.splat_io
    R_ = S.quat_to_mat(quats)
    s2 = np.asarray(scales, np.float64) ** 2
    return np.einsum("nij,nj,nkj->nik", R_, s2, R_)


def select_active(ob):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob


def prefs():
    return bpy.context.preferences.addons[EXT].preferences


def expect_error(op, **kw):
    """Run an operator that should refuse: -> (result set, message). Scripts get its ERROR report as a
    RuntimeError; the operator itself returns CANCELLED."""
    try:
        return op(**kw), ""
    except RuntimeError as e:
        return {"CANCELLED"}, str(e)


def clear_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)


def quad_centres(ob):
    """World centres of the realized splat quads, in draw order."""
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    co = np.empty(len(ev.vertices) * 3, np.float32)
    ev.vertices.foreach_get("co", co)
    M = np.array(ob.matrix_world, np.float64)
    return co.reshape(-1, 4, 3).mean(axis=1) @ M[:3, :3].T + M[:3, 3]


def back_to_front(centres, eye):
    d = np.linalg.norm(np.asarray(centres, np.float64) - np.asarray(eye, np.float64), axis=1)
    return bool((np.diff(d) <= 1e-5).all()) and d[0] > d[-1]


def nearest(pos, ref):
    """Index of the nearest row of ref for every row of pos, and the largest of those distances."""
    pos, ref = np.asarray(pos, np.float64), np.asarray(ref, np.float64)
    idx = np.empty(len(pos), np.int64)
    worst = 0.0
    for i in range(0, len(pos), 256):
        d = ((pos[i:i + 256, None, :] - ref[None]) ** 2).sum(axis=2)
        j = d.argmin(axis=1)
        idx[i:i + 256] = j
        worst = max(worst, float(np.sqrt(d[np.arange(len(j)), j].max())))
    return idx, worst


def mesh_dims(ob):
    co, _ = world_mesh(ob)
    return co.max(axis=0) - co.min(axis=0), len(co)


# ------------------------------------------------------------------------------------------------ steps
@step
def extension_loaded():
    global ext
    if EXT not in bpy.context.preferences.addons:          # (--factory-startup reads no saved preferences)
        import addon_utils
        addon_utils.enable(EXT, default_set=True)
    check("addon_enabled", EXT in bpy.context.preferences.addons, list(bpy.context.preferences.addons.keys()))
    ext = importlib.import_module(EXT)
    for op in ("photo_to_3d", "import_splats", "import_points", "splat_display", "export_mixxer", "apply_camera",
               "fetch_model"):
        check(f"operator_{op}", hasattr(bpy.ops.chimera_splat, op))
    import onnxruntime
    user = os.environ.get("BLENDER_USER_RESOURCES", "")
    check("onnxruntime_from_wheel", user and os.path.abspath(onnxruntime.__file__).startswith(os.path.abspath(user)),
          onnxruntime.__file__)
    num("onnxruntime", onnxruntime.__version__)
    check("vendored_splatgen", hasattr(ext.splatgen, "generate") and os.path.isfile(
        os.path.join(os.path.dirname(ext.splatgen.__file__), "VENDORED.txt")))
    ssd = "/Volumes/Extreme SSD/Chimera3D_SSD/models"
    check("models_dir_default", prefs().models_dir == "" and os.path.isdir(ext.prefs.models_dir()) and
          (ext.prefs.models_dir() == ssd or not os.path.isdir(ssd)), (prefs().models_dir, ext.prefs.models_dir()))
    # the SSD plugged in after Blender started: the empty field follows it at once (no restart, no fetch)
    keep = ext.prefs.SSD_MODELS
    try:
        ext.prefs.SSD_MODELS = "/Volumes/No Such Drive c3d test/models"
        own = ext.prefs.models_dir()
        ext.prefs.SSD_MODELS = keep
        check("models_dir_follows_the_drive", own != ssd and (ext.prefs.models_dir() == ssd or not os.path.isdir(ssd)),
              (own, ext.prefs.models_dir()))
        ext.prefs.SSD_MODELS = "/Volumes/No Such Drive c3d test/models"
        msg = ext.prefs.no_model_message(own)
        check("no_model_message_names_the_missing_folder", "No Such Drive c3d test/models isn't there" in msg and
              "Fetch Model" in msg, msg)
        msg = ext.prefs.no_model_message("/Volumes/No Such Drive c3d test/models")
        check("no_model_message_asks_for_the_drive", "is the drive /Volumes/No Such Drive c3d test plugged in?" in msg
              and "Fetch" not in msg, msg)
        # the add-on's own folder can't be made (a full disk, a managed profile): still a named folder, never ''
        make = ext.prefs._make_dir
        ext.prefs._make_dir = lambda path: False
        try:
            stuck = ext.prefs.models_dir()
        finally:
            ext.prefs._make_dir = make
        check("models_dir_never_empty", stuck == own and stuck in ext.prefs.no_model_message(stuck), stuck)
        check("ssd_hint_in_automatic_mode", ext.prefs.ssd_would_help() == (sys.platform == "darwin"))
        p = prefs()
        p.models_dir = A["work_dir"]                     # an explicit folder: plugging the SSD in changes nothing
        try:
            check("no_ssd_hint_for_an_explicit_folder", not ext.prefs.ssd_would_help(p))
        finally:
            p.models_dir = ""
        os.environ["CHIMERA3D_MODELS"] = A["work_dir"]
        try:
            check("no_ssd_hint_with_chimera3d_models", not ext.prefs.ssd_would_help(p))
        finally:
            del os.environ["CHIMERA3D_MODELS"]
    finally:
        ext.prefs.SSD_MODELS = keep
    # /Volumes/Macintosh HD is a link to /: a folder written through it is there, not on an unplugged drive
    mhd = "/Volumes/Macintosh HD"
    if os.path.islink(mhd) and os.path.isdir(mhd):
        check("macintosh_hd_link_is_present", ext.prefs.drive_missing(mhd + ssd) == "", ext.prefs.drive_missing(mhd + ssd))
        if os.path.isdir(ssd):
            try:
                ext.ops_photo.check_models("auto", mhd + ssd)
                ok = True
            except Exception as e:                       # noqa: BLE001 (the check must pass)
                ok = repr(e)
            check("macintosh_hd_models_folder_works", ok is True, ok)
    num("models_dir", ext.prefs.models_dir())
    # CoreML in this Blender leaves its compile cache in ~/Library/Caches: the preference says so plainly
    desc = prefs().bl_rna.properties["provider"].enum_items["COREML"].description
    check("coreml_preference_names_the_cache", "~/Library/Caches" in desc and "External Python" in desc, desc)


@step
def photo_to_3d():
    clear_scene()
    sc = bpy.context.scene
    t0 = time.time()
    r = bpy.ops.chimera_splat.photo_to_3d(filepath=A["photo"], model="DA3", detail="NORMAL", wait=True)
    num("photo_to_3d_seconds", round(time.time() - t0, 2))
    check("photo_finished", r == {"FINISHED"}, r)
    names = ("C3D_test_photo", "C3D_test_photo_points", "C3D_test_photo_splats", "C3D_test_photo_cam")
    obs = {n: bpy.data.objects.get(n) for n in names}
    check("photo_objects", all(obs.values()), {n: bool(o) for n, o in obs.items()})
    me_ob, pc_ob, sp_ob, cam = (obs[n] for n in names)
    col = bpy.data.collections.get("C3D_test_photo")
    check("photo_collection", col is not None and {o.name for o in col.objects} == set(names))
    check("photo_types", (me_ob.type, pc_ob.type, sp_ob.type, cam.type) == ("MESH", "POINTCLOUD", "MESH", "CAMERA"))
    check("scene_camera_is_photo_camera", sc.camera == cam)
    # mesh
    me = me_ob.data
    co, tris = world_mesh(me_ob)
    num("mesh_verts", len(co))
    num("mesh_tris", len(tris))
    check("mesh_counts", 10000 < len(co) <= 65535 and len(tris) > 20000, (len(co), len(tris)))
    ca = me.color_attributes
    check("mesh_color_attribute", "Col" in ca and ca["Col"].domain == "POINT" and ca["Col"].data_type == "FLOAT_COLOR"
          and ca.active_color is not None and ca.active_color.name == "Col")
    check("mesh_uvs", "UVMap" in me.uv_layers)
    mat = me.materials[0] if len(me.materials) else None
    tex = [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE"] if mat else []
    check("mesh_photo_material", mat is not None and mat.name == "C3D_test_photo_photo" and tex and
          tex[0].image is not None and tex[0].image.packed_file is not None)
    check("mesh_material_unlit_form", mat is not None and any(n.type == "LIGHT_PATH" for n in mat.node_tree.nodes)
          and any(n.type == "EMISSION" for n in mat.node_tree.nodes))
    lo, hi = co.min(axis=0), co.max(axis=0)
    dims = hi - lo
    num("mesh_dims", [round(float(v), 4) for v in dims])
    check("mesh_size_2m", abs(float(dims.max()) - 2.0) < 0.02, dims)
    allp = [co, np.array(world_mesh(sp_ob)[0])]
    pcp = np.empty(len(pc_ob.data.points) * 3, np.float32)
    pc_ob.data.attributes["position"].data.foreach_get("vector", pcp)
    allp = np.concatenate(allp + [pcp.reshape(-1, 3)], axis=0)
    ulo, uhi = allp.min(axis=0), allp.max(axis=0)
    check("all_on_floor_centred", abs(float(ulo[2])) < 1e-4 and abs(float(ulo[0] + uhi[0])) < 1e-3 and
          abs(float(ulo[1] + uhi[1])) < 1e-3 and abs(float((uhi - ulo).max()) - 2.0) < 1e-3, (ulo, uhi))
    ny = face_normal_y(co, tris)
    num("mesh_front_normal_y", round(ny, 3))
    check("mesh_faces_front_minus_y", ny < -0.3, ny)
    # vertex colours = the photo at the UVs (orientation and colour space of the image path)
    vcol = attr_array(me, "Col", "color", 4)[:, :3]
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers["UVMap"].uv.foreach_get("vector", uv)
    vidx = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", vidx)
    per_vert_uv = np.zeros((len(me.vertices), 2))
    per_vert_uv[vidx] = uv.reshape(-1, 2)
    photo = load_rgba(A["photo"])
    H, W = photo.shape[:2]
    x = np.clip((per_vert_uv[:, 0] * W).astype(int), 0, W - 1)
    y = np.clip(((1 - per_vert_uv[:, 1]) * H).astype(int), 0, H - 1)
    diff = np.abs(srgb_to_linear(photo[y, x, :3]) - vcol)
    num("mesh_color_vs_photo_mae", round(float(diff.mean()), 4))
    check("mesh_colors_match_photo", float(diff.mean()) < 0.03, diff.mean())
    # point cloud
    pc = pc_ob.data
    n_pts = len(pc.points)
    num("points", n_pts)
    check("points_count", n_pts > 50000)
    rad = attr_array(pc, "radius", "value", 1)
    pcol = attr_array(pc, "Col", "color", 4)
    num("points_radius_median", round(float(np.median(rad)), 5))
    check("points_radius", np.isfinite(rad).all() and float(rad.min()) > 0 and float(np.median(rad)) < 0.05)
    check("points_colors", pcol.shape == (n_pts, 4) and 0.02 < float(pcol[:, :3].mean()) < 0.9)
    check("points_material", len(pc.materials) and pc.materials[0].name == "C3D_PointColor")
    # splats
    sme = sp_ob.data
    n_spl = len(sme.vertices)
    num("splats", n_spl)
    check("splats_count", 50000 < n_spl <= 250000 and len(sme.polygons) == 0)
    for nm, dt in (("Col", "FLOAT_COLOR"), ("opacity", "FLOAT"), ("scale", "FLOAT_VECTOR"), ("rot", "QUATERNION")):
        a = sme.attributes.get(nm)
        check(f"splat_attr_{nm}", a is not None and a.data_type == dt and a.domain == "POINT")
    mod = ext.objects.splat_modifier(sp_ob)
    check("splat_modifier", mod is not None and mod.node_group.name == "C3D_Splats")
    # (an empty Camera input sorts for the scene camera, whichever it is later: here the photo camera)
    check("splat_sort_camera_is_scene_camera", ext.objects.modifier_input(mod, "Camera").value is None and
          sc.camera == cam)
    sm = bpy.data.materials.get("C3D_SplatMat")
    check("splat_material_blended", sm is not None and sm.surface_render_method == "BLENDED")
    dg = bpy.context.evaluated_depsgraph_get()
    ev = sp_ob.evaluated_get(dg).data
    check("splat_quads_realized", len(ev.vertices) == 4 * n_spl and len(ev.polygons) == n_spl,
          (len(ev.vertices), len(ev.polygons)))
    for nm in ("c3d_col", "c3d_alpha", "splat_uv"):
        check(f"splat_eval_attr_{nm}", nm in ev.attributes)
    evco = np.empty(len(ev.vertices) * 3, np.float32)
    ev.vertices.foreach_get("co", evco)
    centres = evco.reshape(-1, 4, 3).mean(axis=1)
    dist = np.linalg.norm(centres - np.array(cam.location), axis=1)
    check("splats_drawn_back_to_front", bool((np.diff(dist) <= 1e-5).all()) and dist[0] > dist[-1],
          (dist[:3], dist[-3:]))
    shift = np.array(cam.location) + np.array([1.5, 0.0, 0.0])      # move the camera: the order follows it
    cam.location = shift
    ev2 = sp_ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    evco2 = np.empty(len(ev2.vertices) * 3, np.float32)
    ev2.vertices.foreach_get("co", evco2)
    d2 = np.linalg.norm(evco2.reshape(-1, 4, 3).mean(axis=1) - shift, axis=1)
    check("splats_resorted_when_camera_moves", bool((np.diff(d2) <= 1e-5).all()))
    cam.location = shift - np.array([1.5, 0.0, 0.0])
    sp_ob.location, sp_ob.rotation_euler = (0.4, 0.9, 0.2), (0.0, 0.3, 0.8)   # a moved, turned splat object
    bpy.context.view_layer.update()
    ev3 = sp_ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    evco3 = np.empty(len(ev3.vertices) * 3, np.float32)
    ev3.vertices.foreach_get("co", evco3)
    M = np.array(sp_ob.matrix_world, np.float64)
    wc = evco3.reshape(-1, 4, 3).mean(axis=1) @ M[:3, :3].T + M[:3, 3]
    d3 = np.linalg.norm(wc - np.array(cam.location), axis=1)
    check("splats_sorted_in_world_space", bool((np.diff(d3) <= 1e-5).all()))
    sp_ob.location, sp_ob.rotation_euler = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    sc_attr = attr_array(sme, "scale", "vector", 3)
    check("splat_scale_order", bool((sc_attr[:, 0] >= sc_attr[:, 1] - 1e-9).all() and
                                    (sc_attr[:, 1] >= sc_attr[:, 2] - 1e-9).all()))
    meta = json.loads(me_ob["c3d_meta"])
    check("camera_at_photo_viewpoint", np.allclose(np.array(cam.location), meta["camera"], atol=1e-4) and
          abs(cam.rotation_euler[0] - math.pi / 2) < 1e-6)
    fov = 2 * math.degrees(math.atan(18.0 / cam.data.lens))
    check("camera_fov", abs(fov - meta["fov_deg"][0]) < 0.01, (fov, meta["fov_deg"]))
    num("photo_meta", meta)


@step
def renders():
    sc = bpy.context.scene
    cam = bpy.data.objects["C3D_test_photo_cam"]
    sc.camera = cam
    r = sc.render
    engine = str(A.get("engine") or "EEVEE").upper()
    r.engine = "CYCLES" if engine == "CYCLES" else "BLENDER_EEVEE"
    num("render_engine", r.engine)
    if r.engine == "CYCLES":                         # (CPU, few samples; blended splats need transparent bounces)
        sc.cycles.device = "CPU"
        sc.cycles.use_denoising = False
        sc.cycles.transparent_max_bounces = 256
        sc.render.use_motion_blur = False
    r.resolution_x, r.resolution_y, r.resolution_percentage = 384, 256, 100
    r.film_transparent = True
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    photo = load_rgba(A["photo"])
    small = photo[:, :, :3].reshape(256, 2, 384, 2, 3).mean(axis=(1, 3))
    for key, name, samples in (("splats", "C3D_test_photo_splats", 4), ("mesh", "C3D_test_photo", 16)):
        for o in bpy.data.objects:
            o.hide_render = o.type != "CAMERA" and o.name != name
        sc.eevee.taa_render_samples = samples
        sc.cycles.samples = {"splats": 16, "mesh": 4}[key]     # (Cycles: blended splats are noisy at 4)
        path = os.path.join(A["out_dir"], f"ext_render_{key}.png")
        r.filepath = path
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        num(f"render_{key}_seconds", round(time.time() - t0, 2))
        img = load_rgba(path)
        cover = img[..., 3] > 0.5
        mae = float(np.abs(img[..., :3] - small)[cover].mean()) if cover.any() else 1.0
        flipped = float(np.abs(img[::-1, :, :3] - small)[cover[::-1]].mean()) if cover.any() else 1.0
        R["renders"][key] = path
        num(f"render_{key}_coverage", round(float(cover.mean()), 3))
        num(f"render_{key}_mae", round(mae, 4))
        num(f"render_{key}_mae_flipped", round(flipped, 4))
        check(f"render_{key}_matches_photo", cover.mean() > 0.6 and mae < 0.06 and flipped > 2 * mae,
              (cover.mean(), mae, flipped))
    for o in bpy.data.objects:
        o.hide_render = False


@step
def splat_display():
    sp = bpy.data.objects["C3D_test_photo_splats"]
    mod = ext.objects.splat_modifier(sp)
    select_active(sp)
    dg = bpy.context.evaluated_depsgraph_get()

    def quad_edge():
        ev = sp.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        co = np.empty(len(ev.vertices) * 3, np.float32)
        ev.vertices.foreach_get("co", co)
        q = co.reshape(-1, 4, 3)[:2000]
        return float(np.linalg.norm(q[:, 1] - q[:, 0], axis=1).mean() + np.linalg.norm(q[:, 2] - q[:, 0], axis=1).mean())

    def alpha_mean():
        ev = sp.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        return float(attr_array(ev, "c3d_alpha", "value", 1).mean())

    e0, a0 = quad_edge(), alpha_mean()
    r = bpy.ops.chimera_splat.splat_display(size=2.0, opacity=0.5, brightness=1.5, sort=False, scene_camera=True)
    check("display_finished", r == {"FINISHED"})
    vals = {k: ext.objects.modifier_input(mod, k).value for k in ("Splat Size", "Opacity", "Brightness", "Sort")}
    check("display_inputs_set", vals == {"Splat Size": 2.0, "Opacity": 0.5, "Brightness": 1.5, "Sort": False}, vals)
    e1, a1 = quad_edge(), alpha_mean()
    num("display_edge_ratio", round(e1 / e0, 4))
    num("display_alpha_ratio", round(a1 / a0, 4))
    check("display_size_doubles_quads", abs(e1 / e0 - 2.0) < 1e-3, e1 / e0)
    check("display_opacity_halves_alpha", abs(a1 / a0 - 0.5) < 1e-3, a1 / a0)
    bpy.ops.chimera_splat.splat_display(size=1.0, opacity=1.0, brightness=1.0, sort=True, scene_camera=True)
    check("display_reset", ext.objects.modifier_input(mod, "Sort").value is True and abs(quad_edge() - e0) < 1e-6)
    del dg


@step
def import_files():
    sc = bpy.context.scene
    saved_cam = sc.camera
    sc.camera = None                                       # no camera: stored back to front as seen from the front
    exp = np.load(A["splats_expected"])
    cov_ref = covariance(exp["scales"], exp["rotations"])
    for ext_name, tol_pos, tol_col, tol_cov in ((".ply", 2e-5, 1e-4, 1e-4), (".splat", 2e-5, 6e-3, 0.08),
                                                (".spz", 4e-4, 0.03, 0.15)):
        path = A["splats_" + ext_name[1:]]
        n_before = len(bpy.data.objects)
        r = bpy.ops.chimera_splat.import_splats(filepath=path)
        check(f"import{ext_name}_finished", r == {"FINISHED"} and len(bpy.data.objects) == n_before + 1, r)
        ob = bpy.context.view_layer.objects.active
        me = ob.data
        pos = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", pos)
        pos = pos.reshape(-1, 3)
        order = np.arange(len(pos))
        ref_order, worst = nearest(pos, exp["positions"])  # the stored order is the draw order: match by position
        check(f"import{ext_name}_one_to_one", len(np.unique(ref_order)) == len(pos), len(np.unique(ref_order)))
        eye = ext.splat_io.front_eye(pos)
        check(f"import{ext_name}_stored_back_to_front", back_to_front(pos, eye) and
              np.allclose(quad_centres(ob), pos, atol=1e-5), "no camera: the stored order must be drawn")
        pe = np.abs(pos[order] - exp["positions"][ref_order]).max()
        num(f"import{ext_name}_pos_err", float(pe))
        check(f"import{ext_name}_positions_zup", len(pos) == len(exp["positions"]) and pe < tol_pos, pe)
        col = attr_array(me, "Col", "color", 4)[order, :3]
        ce = np.abs(col - srgb_to_linear(exp["colors"][ref_order])).max()
        num(f"import{ext_name}_color_err", float(ce))
        check(f"import{ext_name}_colors_linear", ce < tol_col, ce)
        op = attr_array(me, "opacity", "value", 1)[order]
        oe = np.abs(op - exp["opacities"][ref_order]).max()
        check(f"import{ext_name}_opacity", oe < (1e-5 if ext_name == ".ply" else 3e-3), oe)
        cov = covariance(attr_array(me, "scale", "vector", 3)[order] / 6.0, attr_array(me, "rot", "value", 4)[order])
        rel = np.abs(cov - cov_ref[ref_order]).max(axis=(1, 2)) / np.abs(cov_ref[ref_order]).max(axis=(1, 2))
        num(f"import{ext_name}_cov_err_p95", float(np.percentile(rel, 95)))
        check(f"import{ext_name}_same_gaussians", float(np.percentile(rel, 95)) < tol_cov, np.percentile(rel, 95))
        check(f"import{ext_name}_drawn", ext.objects.splat_modifier(ob) is not None)
    # point cloud .ply
    pexp = np.load(A["points_expected"])
    r = bpy.ops.chimera_splat.import_points(filepath=A["points_ply"])
    ob = bpy.context.view_layer.objects.active
    check("import_points_finished", r == {"FINISHED"} and ob.type == "POINTCLOUD")
    pc = ob.data
    pos = attr_array(pc, "position", "vector", 3)
    check("import_points_positions", np.abs(pos - pexp["positions"]).max() < 1e-5)
    col = attr_array(pc, "Col", "color", 4)[:, :3]
    ce = np.abs(col - pexp["colors"][:, :3]).max()
    num("import_points_color_err", float(ce))
    check("import_points_colors", ce < 0.01, ce)
    rad = attr_array(pc, "radius", "value", 1)
    check("import_points_radius", float(rad.min()) > 0)
    # a points PLY is not a splat file: a clear error, nothing made
    n_before = len(bpy.data.objects)
    r, msg = expect_error(bpy.ops.chimera_splat.import_splats, filepath=A["points_ply"])
    check("import_splats_refuses_points", r == {"CANCELLED"} and len(bpy.data.objects) == n_before and
          "Import Point Cloud" in msg, msg)
    # the points splat-gen's Head ships: a .glb with glTF POINTS, COLOR_0 (linear) and Chimera3D's _RADIUS
    gexp = np.load(A["points_glb_expected"])
    n_before = len(bpy.data.objects)
    r = bpy.ops.chimera_splat.import_points(filepath=A["points_glb"])
    ob = bpy.context.view_layer.objects.active
    ok = r == {"FINISHED"} and ob is not None and ob.type == "POINTCLOUD" and len(bpy.data.objects) == n_before + 1
    check("import_points_glb_finished", ok, r)
    if ok:
        pc = ob.data
        pos = attr_array(pc, "position", "vector", 3)
        pe = float(np.abs(pos - gexp["positions"]).max()) if pos.shape == gexp["positions"].shape else 1.0
        check("import_points_glb_positions_zup", pe < 1e-5, pe)
        ce = float(np.abs(attr_array(pc, "Col", "color", 4)[:, :3] - gexp["colors"][:, :3]).max()) \
            if "Col" in pc.attributes else 1.0
        num("import_points_glb_color_err", ce)
        check("import_points_glb_colors", ce < 0.004, ce)
        re_ = float(np.abs(attr_array(pc, "radius", "value", 1) - gexp["radii"]).max())
        check("import_points_glb_radius", re_ < 1e-6, re_)
        bpy.data.objects.remove(ob, do_unlink=True)
    # damaged files: a short error, nothing made, never a Python traceback
    for key, op, words in (("ply_red_only", bpy.ops.chimera_splat.import_splats, "a colour is missing"),
                           ("spz_bomb", bpy.ops.chimera_splat.import_splats, "more data than"),
                           ("glb_truncated", bpy.ops.chimera_splat.import_points, "truncated")):
        n_before = len(bpy.data.objects)
        r, msg = expect_error(op, filepath=A[key])
        check(f"import_damaged_{key}", r == {"CANCELLED"} and len(bpy.data.objects) == n_before and words in msg
              and "Traceback" not in msg, msg)
    sc.camera = saved_cam


@step
def export_mixxer():
    X = ext.mixxer
    out = os.path.join(A["work_dir"], "export")
    me_ob = bpy.data.objects["C3D_test_photo"]
    select_active(me_ob)
    # an object selected and removed just before: Blender lists it as None in the view layer until it syncs again
    junk = bpy.data.objects.new("C3D_junk", None)
    bpy.context.scene.collection.objects.link(junk)
    junk.select_set(True)
    bpy.data.objects.remove(junk, do_unlink=True)
    num("view_layer_listed_a_removed_object_as_none", None in list(bpy.context.view_layer.objects))  # (Blender 5.2)
    r = bpy.ops.chimera_splat.export_mixxer(directory=out)
    glb = os.path.join(out, "test_photo__mesh.glb")
    png = os.path.join(out, "test_photo__photo.png")
    check("export_finished", r == {"FINISHED"} and os.path.isfile(glb) and os.path.isfile(png))
    s = X.glb_summary(glb)
    R["files"]["mixxer_glb"] = s
    p = s["primitives"][0] if s["primitives"] else {}
    attrs = p.get("attributes", {})
    check("glb_one_node_c3d_name", [n["name"] for n in s["nodes"]] == ["C3D_test_photo"] and not s["nodes"][0]["trs"],
          s["nodes"])
    check("glb_one_triangle_primitive", len(s["primitives"]) == 1 and p.get("mode") == 4 and p.get("mesh") ==
          "C3D_test_photo", s["primitives"])
    check("glb_position_float", attrs.get("POSITION", {}).get("componentType") == 5126)
    c0 = attrs.get("COLOR_0", {})
    check("glb_color_ushort_normalized", c0.get("componentType") == 5123 and c0.get("normalized") and
          c0.get("type") == "VEC4", c0)                 # 16-bit linear, as Chimera3D's own Mixxer GLB
    check("glb_no_normals_uvs", "NORMAL" not in attrs and "TEXCOORD_0" not in attrs, list(attrs))
    nv = attrs.get("POSITION", {}).get("count", 0)
    check("glb_uint16_indices", nv <= 65535 and p.get("indices", {}).get("componentType") == 5123, p.get("indices"))
    check("glb_no_required_extensions", s["extensionsRequired"] == [] and s["materials"] == 0, s)
    num("glb_bytes", s["bytes"])
    check("glb_under_8mb", s["bytes"] < 8 * 1024 * 1024)
    w, h = load_rgba(png).shape[1::-1]
    check("photo_png", (w, h) == (768, 512), (w, h))
    # re-import: faces, colours, Z-up, front -Y, same size
    src_co, src_tris = world_mesh(me_ob)
    src_col = attr_array(me_ob.data, "Col", "color", 4)[:, :3].mean(axis=0)
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=glb)
    new = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    check("reimport_one_mesh", len(new) == 1, [o.name for o in new])
    ob = new[0]
    co, tris = world_mesh(ob)
    check("reimport_faces", len(tris) == len(src_tris) and len(tris) > 0, (len(tris), len(src_tris)))
    cattr = ob.data.color_attributes
    check("reimport_color_attribute", len(cattr) > 0)
    if len(cattr):
        a = cattr[0]
        c = np.empty(len(a.data) * 4, np.float32)
        a.data.foreach_get("color", c)
        ce = np.abs(c.reshape(-1, 4)[:, :3].mean(axis=0) - src_col).max()
        num("reimport_mean_color_err", float(ce))
        check("reimport_colors_kept", ce < 0.01, ce)
    d0, d1 = src_co.max(0) - src_co.min(0), co.max(0) - co.min(0)
    check("reimport_z_up_same_size", np.abs(d0 - d1).max() < 1e-3 and abs(co[:, 2].min()) < 1e-3, (d0, d1))
    ny = face_normal_y(co, tris)
    check("reimport_front_minus_y", ny < -0.3, ny)
    for o in [o for o in bpy.data.objects if o not in before]:
        bpy.data.objects.remove(o, do_unlink=True)
    # Draco
    select_active(me_ob)
    r = bpy.ops.chimera_splat.export_mixxer(directory=out, slug="test_photo_draco", draco=True, photo=False)
    gd = os.path.join(out, "test_photo_draco__mesh.glb")
    sd = X.glb_summary(gd)
    num("glb_draco_bytes", sd["bytes"])
    check("draco_export", r == {"FINISHED"} and "KHR_draco_mesh_compression" in sd["extensionsRequired"] and
          sd["bytes"] < s["bytes"], (sd["extensionsRequired"], sd["bytes"]))
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=gd)
    new = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    check("draco_reimport", len(new) == 1 and len(new[0].data.polygons) == len(src_tris) and
          len(new[0].data.color_attributes) > 0)
    for o in [o for o in bpy.data.objects if o not in before]:
        bpy.data.objects.remove(o, do_unlink=True)
    # a point cloud: one small triangle per point, at most 21,845
    pc_ob = bpy.data.objects["C3D_test_photo_points"]
    select_active(pc_ob)
    r = bpy.ops.chimera_splat.export_mixxer(directory=out, slug="test_points")
    check("export_restores_selection", bpy.context.view_layer.objects.active == pc_ob and pc_ob.select_get())
    gp = os.path.join(out, "test_points__mesh.glb")
    sp = X.glb_summary(gp)
    pp = sp["primitives"][0]
    nv = pp["attributes"]["POSITION"]["count"]
    num("glb_points_verts", nv)
    check("points_export_capped", r == {"FINISHED"} and nv % 3 == 0 and nv == 3 * X.MAX_POINTS and
          pp["indices"]["count"] == nv and pp["indices"]["componentType"] == 5123 and
          pp["attributes"]["COLOR_0"]["componentType"] == 5123, pp)
    # the points Chimera3D's 'export --target mixxer' keeps from the same cloud (its thin.py, vendored): exactly the
    # cap, thin.stratified_indices of the world positions, then the whole cloud placed on the floor
    doc, binary = X.read_glb(gp)
    prim = doc["meshes"][0]["primitives"][0]
    v = X._accessor_array(doc, binary, prim["attributes"]["POSITION"]).astype(np.float64)
    tri = X._accessor_array(doc, binary, prim["indices"]).reshape(-1, 3).astype(np.int64)
    got = v[tri].mean(axis=1) @ np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]).T        # Y-up -> Z-up
    wpos = attr_array(pc_ob.data, "position", "vector", 3).astype(np.float64)
    M = np.array(pc_ob.matrix_world, np.float64)
    wpos = wpos @ M[:3, :3].T + M[:3, 3]
    want = wpos[ext.thin.stratified_indices(wpos, X.MAX_POINTS)]
    same = len(got) == len(want)
    if same:
        got = got - (got.mean(axis=0) - want.mean(axis=0))          # (Place on Floor moved the whole cloud)
        got, want = got[np.lexsort(got.T[::-1])], want[np.lexsort(want.T[::-1])]
        err = float(np.abs(got - want).max())
    num("points_export_vs_thin_err", err if same else None)
    check("points_export_keeps_chimera3d_points", same and err < 1e-5, (len(got), len(want), err if same else None))
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=gp)
    new = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    if check("points_reimport_faces", len(new) == 1 and len(new[0].data.polygons) == nv // 3):
        co, tris = world_mesh(new[0])
        check("points_triangles_face_minus_y", face_normal_y(co, tris) < -0.99)
    for o in [o for o in bpy.data.objects if o not in before]:
        bpy.data.objects.remove(o, do_unlink=True)
    check("export_left_no_temp_objects", not [o for o in bpy.data.objects if o.name.startswith("C3D_test_points")]
          and "C3D_test_photo" in bpy.data.objects)

    def reimported_color(glb):
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=glb)
        new = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
        cols = None
        if new and len(new[0].data.color_attributes):
            a = new[0].data.color_attributes[0]
            c = np.empty(len(a.data) * 4, np.float32)
            a.data.foreach_get("color", c)
            cols = c.reshape(-1, 4)
        for o in [o for o in bpy.data.objects if o not in before]:
            bpy.data.objects.remove(o, do_unlink=True)
        return cols

    # a mesh without colours: the material colour is baked (Mixxer would show grey otherwise)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(3, 0, 0))
    cube = bpy.context.active_object
    mat = bpy.data.materials.new("C3D_red")
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.1, 0.05, 1.0)
    cube.data.materials.append(mat)
    r = bpy.ops.chimera_splat.export_mixxer(directory=out, slug="cube")
    cols = reimported_color(os.path.join(out, "cube__mesh.glb"))
    check("export_bakes_material_colour", r == {"FINISHED"} and cols is not None and
          np.abs(cols[:, :3].mean(0) - [0.8, 0.1, 0.05]).max() < 0.01, None if cols is None else cols[:, :3].mean(0))
    bpy.data.objects.remove(cube, do_unlink=True)
    # the depth mesh without its colour attribute: colours come from the photo texture at the UVs
    dup = me_ob.copy()
    dup.data = me_ob.data.copy()
    bpy.context.scene.collection.objects.link(dup)
    dup.data.color_attributes.remove(dup.data.color_attributes["Col"])
    select_active(dup)
    r = bpy.ops.chimera_splat.export_mixxer(directory=out, slug="from_texture", photo=False)
    cols = reimported_color(os.path.join(out, "from_texture__mesh.glb"))
    ok = r == {"FINISHED"} and cols is not None
    err = float(np.abs(cols[:, :3].mean(0) - src_col).max()) if ok else 1.0
    num("export_texture_bake_mean_err", err)
    check("export_bakes_photo_texture", ok and err < 0.02, err)
    bpy.data.objects.remove(dup, do_unlink=True)
    # a splat object: its centres become small triangles with the splat colours
    sp = bpy.data.objects["C3D_test_photo_splats"]
    select_active(sp)
    r = bpy.ops.chimera_splat.export_mixxer(directory=out, slug="splats")
    s3 = X.glb_summary(os.path.join(out, "splats__mesh.glb"))
    cols = reimported_color(os.path.join(out, "splats__mesh.glb"))
    spc = attr_array(sp.data, "Col", "color", 4)[:, :3].mean(0)
    check("export_splats_as_triangles", r == {"FINISHED"} and s3["primitives"][0]["attributes"]["POSITION"]["count"]
          <= 65535 and cols is not None and np.abs(cols[:, :3].mean(0) - spc).max() < 0.03,
          None if cols is None else (cols[:, :3].mean(0), spc))

    def textured_plane(name, image, rough=None):
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(5, 0, 0))
        ob = bpy.context.active_object
        ob.name = name
        mat = bpy.data.materials.new(name)
        nt = mat.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        if rough is not None:                              # a roughness map, linked first and nearer the output
            tr = nt.nodes.new("ShaderNodeTexImage")
            tr.image = rough
            nt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        tc = nt.nodes.new("ShaderNodeTexImage")
        tc.image = image
        nt.links.new(tc.outputs["Color"], next(s for s in mix.inputs if s.name == "A" and s.type == "RGBA"))
        nt.links.new(next(s for s in mix.outputs if s.type == "RGBA"), bsdf.inputs["Base Color"])
        ob.data.materials.append(mat)
        return ob

    # a 3000 x 2000 texture: the photo PNG is cut to the profile's 2048 px; a roughness map is never taken for it
    big = bpy.data.images.new("C3D_big_texture", 3000, 2000)
    big.generated_color = (0.9, 0.2, 0.1, 1.0)
    rough = bpy.data.images.new("C3D_rough_map", 64, 64)
    rough.generated_color = (0.5, 0.5, 0.5, 1.0)
    pl = textured_plane("C3D_bigtex", big, rough)
    r = bpy.ops.chimera_splat.export_mixxer(directory=out, slug="bigtex")
    png = os.path.join(out, "bigtex__photo.png")
    ok = r == {"FINISHED"} and os.path.isfile(png)
    wh = load_rgba(png).shape[1::-1] if ok else None
    check("export_photo_png_at_most_2048", ok and tuple(wh) == (2048, 1365), wh)
    check("export_texture_not_roughness_map", ext.ops_export.material_sources(pl)[0] == big)
    cols = reimported_color(os.path.join(out, "bigtex__mesh.glb"))
    want = srgb_to_linear(ext.objects.image_pixels(big)[0, 0, :3] / 255.0)
    check("export_bakes_colour_texture", cols is not None and np.abs(cols[:, :3].mean(0) - want).max() < 0.02,
          None if cols is None else (cols[:, :3].mean(0), want))
    bpy.data.objects.remove(pl, do_unlink=True)
    # a texture whose file is gone: the GLB is still written (material colour), no photo PNG, no orphan mesh
    gone = bpy.data.images.load(A["photo"], check_existing=False)
    gone.filepath = os.path.join(A["work_dir"], "gone", "photo.png")
    gone.reload()
    pl = textured_plane("C3D_gonetex", gone)
    meshes = len(bpy.data.meshes)
    r = bpy.ops.chimera_splat.export_mixxer(directory=out, slug="gonetex")
    check("export_survives_missing_texture", r == {"FINISHED"} and os.path.isfile(os.path.join(out, "gonetex__mesh.glb"))
          and not os.path.exists(os.path.join(out, "gonetex__photo.png")) and len(bpy.data.meshes) == meshes)
    bpy.data.objects.remove(pl, do_unlink=True)


@step
def camera_json():
    sc = bpy.context.scene
    d = json.load(open(A["cam_json"], encoding="utf-8"))
    r = bpy.ops.chimera_splat.apply_camera(filepath=A["cam_json"])
    cam = bpy.data.objects.get(d["camera"])
    check("camera_finished", r == {"FINISHED"} and cam is not None and cam.type == "CAMERA")
    from bpy_extras.anim_utils import action_get_channelbag_for_slot
    ad = cam.animation_data
    cb = action_get_channelbag_for_slot(ad.action, ad.action_slot)
    paths = sorted({(fc.data_path, fc.array_index) for fc in cb.fcurves})
    check("camera_fcurves", ("location", 2) in paths and ("rotation_quaternion", 3) in paths, paths)
    nkeys = len(cb.fcurves.find("location", index=0).keyframe_points)
    check("camera_keys", nkeys == len(d["keys"]), (nkeys, len(d["keys"])))
    check("camera_scene", sc.camera == cam and sc.frame_end >= d["frame_end"] and sc.render.fps == d["fps"])
    k = d["keys"][len(d["keys"]) // 2]
    sc.frame_set(int(k["frame"]), subframe=float(k["frame"]) % 1.0)
    check("camera_pose", np.abs(np.array(cam.matrix_world.translation) - k["location"]).max() < 1e-4)
    # the photo's splats now render through the new camera: they must be sorted for it, on every frame
    sp = bpy.data.objects["C3D_test_photo_splats"]
    ok = []
    for f in (int(d["keys"][0]["frame"]), int(k["frame"]), int(d["keys"][-1]["frame"])):
        sc.frame_set(f)
        ok.append(back_to_front(quad_centres(sp), cam.matrix_world.translation))
    check("splats_sorted_for_the_new_scene_camera", all(ok), ok)
    # a JSON file that is not a camexport: a short error, no Python traceback
    r, msg = expect_error(bpy.ops.chimera_splat.apply_camera, filepath=A["cam_list"])
    check("camera_json_refuses_other_json", r == {"CANCELLED"} and "not a Chimera3D camera export" in msg and
          "Traceback" not in msg, msg)
    sc.frame_set(1)
    sc.camera = bpy.data.objects["C3D_test_photo_cam"]


@step
def external_runner():
    p = prefs()
    p.external_python = A["external_python"]
    os.environ[FAKE] = "sphere"
    try:
        res = {}
        for runner, name in (("BLENDER", "fake_in"), ("EXTERNAL", "fake_ext")):
            t0 = time.time()
            r = bpy.ops.chimera_splat.photo_to_3d(filepath=A["photo"], runner=runner, name=name, add_camera=False,
                                                  wait=True)
            num(f"runner_{runner.lower()}_seconds", round(time.time() - t0, 2))
            check(f"runner_{runner.lower()}_finished", r == {"FINISHED"}, r)
            res[name] = {k: bpy.data.objects.get(f"C3D_{name}{k}") for k in ("", "_points", "_splats")}
        a, b = res["fake_in"], res["fake_ext"]
        ca, ta = mesh_arrays(a[""].data)
        cb, tb = mesh_arrays(b[""].data)
        check("external_mesh_same", ca.shape == cb.shape and np.abs(ca - cb).max() < 1e-4 and (ta == tb).all())
        ce = np.abs(attr_array(a[""].data, "Col", "color", 4) - attr_array(b[""].data, "Col", "color", 4)).max()
        check("external_mesh_colors", ce < 0.01, ce)

        def uvs(me):
            u = np.empty(len(me.loops) * 2, np.float32)
            me.uv_layers["UVMap"].uv.foreach_get("vector", u)
            return u

        ue = np.abs(uvs(a[""].data) - uvs(b[""].data)).max()
        num("external_uv_err", float(ue))
        check("external_uvs_from_camera", ue < 2e-4, ue)
        pa, pb = a["_points"].data, b["_points"].data
        check("external_points_same", np.abs(attr_array(pa, "position", "vector", 3) -
                                             attr_array(pb, "position", "vector", 3)).max() < 1e-4)
        ra, rb = attr_array(pa, "radius", "value", 1), attr_array(pb, "radius", "value", 1)
        rel = np.abs(ra - rb) / ra
        num("external_radius_rel_err_median", float(np.median(rel)))
        num("external_radius_share_off", float((rel > 1e-3).mean()))
        # (the footprints stop at silhouettes in both runners: the external one finds the depth jumps again)
        check("external_radii_from_grid", float(np.median(rel)) < 1e-4 and float((rel > 1e-3).mean()) < 1e-3,
              (np.median(rel), (rel > 1e-3).mean()))
        sa, sb = a["_splats"].data, b["_splats"].data
        pa_, pb_ = attr_array(sa, "position", "vector", 3), attr_array(sb, "position", "vector", 3)
        oa, ob_ = np.lexsort(pa_.T[::-1]), np.lexsort(pb_.T[::-1])
        cov_a = covariance(attr_array(sa, "scale", "vector", 3)[oa], attr_array(sa, "rot", "value", 4)[oa])
        cov_b = covariance(attr_array(sb, "scale", "vector", 3)[ob_], attr_array(sb, "rot", "value", 4)[ob_])
        same = len(pa_) == len(pb_) and np.abs(pa_[oa] - pb_[ob_]).max() < 1e-6
        cerr = float(np.abs(cov_a - cov_b).max() / np.abs(cov_a).max()) if same else 1.0
        oerr = float(np.abs(attr_array(sa, "opacity", "value", 1)[oa] - attr_array(sb, "opacity", "value", 1)[ob_])
                     .max()) if same else 1.0
        num("external_splat_cov_err", cerr)
        check("external_splats_same", same and cerr < 1e-4 and oerr < 1e-5, (same, cerr, oerr))
        for objs in (a, b):
            for o in objs.values():
                if o is not None:
                    bpy.data.objects.remove(o, do_unlink=True)
    finally:
        os.environ.pop(FAKE, None)
        p.external_python = ""


@step
def fetch_and_errors():
    p = prefs()
    r = bpy.ops.chimera_splat.fetch_model(model="DA3", wait=True)
    check("fetch_verifies_installed_model", r == {"FINISHED"}, r)
    empty = os.path.join(A["work_dir"], "no_models")
    os.makedirs(empty, exist_ok=True)
    p.models_dir = empty
    try:
        check("online_access_off", bpy.app.online_access is False)
        r, msg = expect_error(bpy.ops.chimera_splat.fetch_model, model="DA2", wait=True)
        check("fetch_refuses_offline", r == {"CANCELLED"} and os.listdir(empty) == [] and "online access" in msg,
              msg)
        r, msg = expect_error(bpy.ops.chimera_splat.photo_to_3d, filepath=A["photo"], wait=True)
        check("photo_needs_model", r == {"CANCELLED"} and "Fetch Model" in msg, msg)
    finally:
        p.models_dir = ""
    n = len(bpy.data.objects)
    r, msg = expect_error(bpy.ops.chimera_splat.photo_to_3d, filepath=A["photo"], use_mesh=False, use_points=False,
                          use_splats=False, wait=True)
    check("photo_needs_an_output", r == {"CANCELLED"} and len(bpy.data.objects) == n and "output" in msg, msg)
    r, msg = expect_error(bpy.ops.chimera_splat.photo_to_3d, filepath=os.path.join(A["work_dir"], "missing.png"),
                          wait=True)
    check("photo_missing_file", r == {"CANCELLED"} and len(bpy.data.objects) == n and "no file" in msg, msg)
    imgs = len(bpy.data.images)
    r = bpy.ops.chimera_splat.photo_to_3d(filepath=A["photo"], use_points=False, use_splats=False, detail="DRAFT",
                                          name="again", add_camera=False, wait=True)
    check("photo_mesh_only", r == {"FINISHED"} and "C3D_again" in bpy.data.objects and
          "C3D_again_points" not in bpy.data.objects and len(bpy.data.images) == imgs + 1)


@step
def exif_photos():
    """Phones store portrait shots on their side with an EXIF orientation, which Blender ignores: the add-on must
    turn the picture upright (as Chimera3D does) and pass the EXIF lens on as a field-of-view hint."""
    got = {}
    for key in ("jpg_upright", "jpg_exif6"):
        name = key[4:]
        r = bpy.ops.chimera_splat.photo_to_3d(filepath=A[key], model="DA3", detail="DRAFT", use_points=False,
                                              use_splats=False, add_camera=False, name=name, wait=True)
        ob = bpy.data.objects.get(f"C3D_{name}")
        if not check(f"exif_{name}_finished", r == {"FINISHED"} and ob is not None, r):
            return
        dims, n = mesh_dims(ob)
        got[name] = (dims, n, json.loads(ob["c3d_meta"]))
        bpy.data.objects.remove(ob, do_unlink=True)
    (d0, n0, m0), (d1, n1, m1) = got["upright"], got["exif6"]
    num("exif6_dims", [round(float(v), 3) for v in d1])
    check("exif_sideways_photo_comes_out_upright", np.abs(d0 - d1).max() < 0.03 and abs(n0 - n1) < 0.02 * n0 and
          abs(m0["fov_deg"][0] - m1["fov_deg"][0]) < 1.0 and m1.get("exif_orientation") == 6,
          (d0, d1, n0, n1, m0["fov_deg"], m1["fov_deg"]))
    # the lens: DA2 guesses no camera, so the 26 mm (35 mm equivalent) EXIF focal length sets its field of view,
    # in this Blender and in the external runner alike
    want = ext.exif.fov_x_from_35mm(26, 768, 512)
    p = prefs()
    p.external_python = A["external_python"]
    try:
        for runner in ("BLENDER", "EXTERNAL"):
            name = f"lens_{runner.lower()}"
            r = bpy.ops.chimera_splat.photo_to_3d(filepath=A["jpg_lens26"], model="DA2", detail="DRAFT",
                                                  use_points=False, use_splats=False, add_camera=False, name=name,
                                                  runner=runner, wait=True)
            ob = bpy.data.objects.get(f"C3D_{name}")
            fov = json.loads(ob["c3d_meta"])["fov_deg"][0] if ob is not None else None
            num(f"lens_fov_{runner.lower()}", fov)
            check(f"exif_lens_hint_{runner.lower()}", r == {"FINISHED"} and fov is not None and abs(fov - want) < 0.05,
                  (fov, want))
            if ob is not None:
                bpy.data.objects.remove(ob, do_unlink=True)
    finally:
        p.external_python = ""


@step
def invoke_routes():
    """Import Splats, Import Point Cloud, Apply Camera JSON: a path Blender restored from the last run (a 'ghost'
    value, which is_property_set() does not count) must open the file browser, not re-run the last file; a path
    given by drag and drop or a script runs at once. (invoke never runs in -b, so it is driven by hand.)"""
    class Props:
        def __init__(self, names):
            self.names = set(names)

        def is_property_set(self, k):
            return k in self.names

    class WM:
        def __init__(self):
            self.browsers = []

        def fileselect_add(self, op):
            self.browsers.append(op)

    class Ctx:
        def __init__(self):
            self.window_manager = WM()

    class Op:
        def __init__(self, set_names, path):
            self.filepath, self.files, self.directory, self.properties = path, [], "", Props(set_names)

        def execute(self, context):
            return {"EXECUTED"}

    for cls, path in ((ext.ops_io.CHIMERA_SPLAT_OT_import_splats, A["splats_ply"]),
                      (ext.ops_io.CHIMERA_SPLAT_OT_import_points, A["points_ply"]),
                      (ext.ops_camera.CHIMERA_SPLAT_OT_apply_camera, A["cam_json"])):
        ghost, given = Ctx(), Ctx()
        r_ghost = cls.invoke(Op((), path), ghost, None)
        r_given = cls.invoke(Op(("filepath",), path), given, None)
        check(f"invoke_{cls.__name__}", r_ghost == {"RUNNING_MODAL"} and len(ghost.window_manager.browsers) == 1 and
              r_given == {"EXECUTED"} and not given.window_manager.browsers, (r_ghost, r_given))


@step
def splat_group_upgrade():
    """A file made with an older C3D_Splats keeps every modifier's values when the group is rebuilt, and with
    no camera at all the stored order is drawn."""
    O = ext.objects
    sc = bpy.context.scene
    sp = bpy.data.objects["C3D_test_photo_splats"]
    mod = O.splat_modifier(sp)
    ng = mod.node_group
    mat = O.modifier_input(mod, "Material").value
    O.set_splat_inputs(mod, size=1.7, opacity=0.6)
    ng["c3d_version"] = 1
    ng2 = O.splat_node_group()
    vals = (O.modifier_input(mod, "Splat Size").value, O.modifier_input(mod, "Opacity").value,
            O.modifier_input(mod, "Material").value)
    check("group_upgrade_keeps_values", ng2 == ng and ng2.get("c3d_version") == O.SPLAT_GROUP_VERSION and
          abs(vals[0] - 1.7) < 1e-6 and abs(vals[1] - 0.6) < 1e-6 and vals[2] == mat and mat is not None, vals)
    ng.interface.remove(next(it for it in ng.interface.items_tree if getattr(it, "name", "") == "Brightness"))
    ng["c3d_version"] = 1                                 # an older group with other sockets: made again
    O.splat_node_group()
    names = sorted(O.input_identifiers(ng))
    check("group_rebuild_carries_values", names == sorted(n for n, _, io, *_ in O.SPLAT_SOCKETS if io == "INPUT")
          and abs(O.modifier_input(mod, "Splat Size").value - 1.7) < 1e-6 and
          O.modifier_input(mod, "Material").value == mat and
          back_to_front(quad_centres(sp), sc.camera.matrix_world.translation), names)
    O.set_splat_inputs(mod, size=1.0, opacity=1.0, brightness=1.0)
    saved = sc.camera
    sc.camera = None
    co = np.empty(len(sp.data.vertices) * 3, np.float32)
    sp.data.vertices.foreach_get("co", co)
    check("no_camera_draws_stored_order", np.allclose(quad_centres(sp), co.reshape(-1, 3), atol=1e-5))
    sc.camera = saved


@step
def float_images():
    """16-bit PNG: Blender keeps it scene-linear and premultiplied; the add-on must hand splatgen the file's own
    straight sRGB values. Then Photo to 3D on it (synthetic depth: no model needed)."""
    v = np.load(A["png16_expected"]).astype(np.float64) / 65535.0
    img = bpy.data.images.load(A["png16"])
    try:
        check("png16_is_float", img.is_float)
        px = ext.objects.image_pixels(img)
    finally:
        bpy.data.images.remove(img)
    err = float(np.abs(px[..., :3] - v[..., :3]).max())
    num("png16_max_err", err)
    check("png16_straight_srgb", px.dtype == np.float32 and err < 2e-3 and np.abs(px[..., 3] - v[..., 3]).max() < 1e-4,
          err)
    os.environ[FAKE] = "plane"
    try:
        r = bpy.ops.chimera_splat.photo_to_3d(filepath=A["png16"], use_points=False, use_splats=False,
                                              add_camera=False, name="ramp16", wait=True)
    finally:
        os.environ.pop(FAKE, None)
    ob = bpy.data.objects.get("C3D_ramp16")
    check("png16_photo_to_3d", r == {"FINISHED"} and ob is not None and len(ob.data.polygons) > 100)
    if ob is not None:
        col = attr_array(ob.data, "Col", "color", 4)[:, :3]
        check("png16_colors_not_dark", 0.08 < float(col.mean()) < 0.6, col.mean())
        bpy.data.objects.remove(ob, do_unlink=True)


class _Ops:
    """Operator properties returned by the fake layout: setting an unknown property fails like Blender."""

    def __init__(self, idname):
        mod, name = idname.split(".")
        self._props = getattr(getattr(bpy.ops, mod), name).get_rna_type().properties

    def __setattr__(self, k, v):
        if k.startswith("_"):
            return object.__setattr__(self, k, v)
        if k not in self._props:
            raise AttributeError(f"operator has no property {k}")
        object.__setattr__(self, k, v)


class FakeLayout:
    """Records draw calls and checks property names, operator ids and icons like UILayout would."""
    ICONS = set(bpy.types.UILayout.bl_rna.functions["label"].parameters["icon"].enum_items.keys())

    def __init__(self, log):
        object.__setattr__(self, "log", log)
        object.__setattr__(self, "enabled", True)

    def __setattr__(self, k, v):
        if k not in ("enabled", "active", "alert", "scale_x", "scale_y", "use_property_split",
                     "use_property_decorate", "alignment", "emboss"):
            raise AttributeError(f"UILayout has no attribute {k}")
        object.__setattr__(self, k, v)

    def _icon(self, icon):
        if icon not in self.ICONS:
            raise ValueError(f"unknown icon {icon}")

    def _sub(self, *a, **k):
        return FakeLayout(self.log)

    row = column = box = split = column_flow = grid_flow = _sub

    def label(self, text="", icon="NONE", **k):
        self._icon(icon)
        self.log.append(("label", text))

    def separator(self, **k):
        pass

    def prop(self, data, prop, text=None, icon="NONE", **k):
        self._icon(icon)
        if prop not in data.bl_rna.properties:
            raise AttributeError(f"{data.bl_rna.identifier} has no property {prop}")
        self.log.append(("prop", prop))

    def operator(self, idname, text="", icon="NONE", **k):
        self._icon(icon)
        self.log.append(("operator", idname))
        return _Ops(idname)


class _Panel:
    def __init__(self, log):
        self.layout = FakeLayout(log)


class _PrefsSelf:
    def __init__(self, real, log):
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "layout", FakeLayout(log))

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, "_real"), k)


@step
def ui_draw():
    log = []
    ctx = bpy.context
    select_active(bpy.data.objects["C3D_test_photo_splats"])
    for cls in ext.ui.CLASSES:
        if hasattr(cls, "poll") and not cls.poll(ctx):
            check(f"ui_poll_{cls.__name__}", False, "poll False with a splat object active")
            continue
        cls.draw(_Panel(log), ctx)
    ext.prefs.ChimeraSplatPreferences.draw(_PrefsSelf(prefs(), log), ctx)
    ops = {x[1] for x in log if x[0] == "operator"}
    check("ui_panels_draw", {"chimera_splat.photo_to_3d", "chimera_splat.splat_display", "chimera_splat.export_mixxer",
                             "chimera_splat.import_splats", "chimera_splat.fetch_model"} <= ops, sorted(ops))
    num("ui_draw_calls", len(log))
    # a Models Folder on a drive that isn't plugged in: every panel says so and none offers Fetch Model
    p = prefs()
    p.models_dir = "/Volumes/No Such Drive c3d test/models"
    try:
        log = []
        for cls in (ext.ui.CHIMERA_SPLAT_PT_main, ext.ui.CHIMERA_SPLAT_PT_models):
            cls.draw(_Panel(log), ctx)
        ext.prefs.ChimeraSplatPreferences.draw(_PrefsSelf(p, log), ctx)
        fetch = [x for x in log if x[0] == "operator" and x[1] == "chimera_splat.fetch_model"]
        said = [x[1] for x in log if x[0] == "label" and "isn't plugged in" in str(x[1])]
        check("ui_no_fetch_when_the_drive_is_missing", not fetch and len(said) >= 3, (fetch, said))
    finally:
        p.models_dir = ""
    sel = bpy.data.objects["C3D_test_photo"]
    select_active(sel)
    check("ui_display_panel_hidden_for_mesh", not ext.ui.CHIMERA_SPLAT_PT_display.poll(ctx))


class _FakeWM:
    def __init__(self):
        self.timers, self.handlers, self.windows = [], [], []

    def event_timer_add(self, step, window=None):
        t = object()
        self.timers.append(t)
        return t

    def event_timer_remove(self, t):
        self.timers.remove(t)

    def modal_handler_add(self, op):
        self.handlers.append(op)


class _FakeWorkspace:
    def __init__(self):
        self.texts = []

    def status_text_set(self, text):
        self.texts.append(text)


class _Ctx:
    def __init__(self):
        self.window, self.window_manager, self.workspace = object(), _FakeWM(), _FakeWorkspace()


class _Ev:
    def __init__(self, kind, value="NOTHING"):
        self.type, self.value = kind, value


@step
def modal_job_flow():
    """The window-build path (worker thread + modal timer) driven by hand with fake events: timer and handler
    added, events passed through, status text while it runs, finish on the timer after the job ends, Esc and
    Blender's own cancel stop the job, nothing left behind."""
    J, P = ext.jobs, ext.pipeline

    class FakeOp(J.JobOperator):
        bl_idname = "chimera_splat.fake_job"
        job_label = "Fake job"

        def __init__(self):
            self.reports, self.finished = [], None

        def use_modal(self, context, wait):
            return True

        def report(self, kind, msg):
            self.reports.append((kind, msg))

        def finish_job(self, context, job):
            self.finished = job
            return {"FINISHED"} if job.error is None else self.job_failed(job)

    gate = threading.Event()

    def work(job):
        job.set("step", 0.5, "working")
        gate.wait(5)
        return 42

    ctx, op = _Ctx(), FakeOp()
    r = op.start_job(ctx, P.Job(work, name="fake"))
    check("modal_started", r == {"RUNNING_MODAL"} and len(ctx.window_manager.timers) == 1 and
          ctx.window_manager.handlers == [op] and J.running("chimera_splat.fake_job") is not None)
    check("modal_passes_events_through", op.modal(ctx, _Ev("MOUSEMOVE")) == {"PASS_THROUGH"})
    for _ in range(100):
        if op._job.detail == "working":
            break
        time.sleep(0.01)
    r = op.modal(ctx, _Ev("TIMER"))
    check("modal_status_while_running", r == {"PASS_THROUGH"} and ctx.workspace.texts and
          "working" in ctx.workspace.texts[-1] and "Esc cancels" in ctx.workspace.texts[-1], ctx.workspace.texts[-1:])
    gate.set()
    op._job.done_event.wait(5)
    r = op.modal(ctx, _Ev("TIMER"))
    check("modal_finishes_on_timer", r == {"FINISHED"} and op.finished is not None and op.finished.result == 42 and
          not ctx.window_manager.timers and ctx.workspace.texts[-1] is None and
          J.running("chimera_splat.fake_job") is None)

    def slow(job):
        while not job.cancelled:
            time.sleep(0.01)
        raise P.Cancelled()

    ctx2, op2 = _Ctx(), FakeOp()
    op2.start_job(ctx2, P.Job(slow, name="slow"))
    r = op2.modal(ctx2, _Ev("ESC", "PRESS"))
    stopped = op2._job.done_event.wait(5)
    check("modal_esc_cancels", r == {"CANCELLED"} and stopped and isinstance(op2._job.error, P.Cancelled) and
          not ctx2.window_manager.timers and ctx2.workspace.texts[-1] is None and
          any(k == {"WARNING"} for k, _ in op2.reports) and J.running("chimera_splat.fake_job") is None)
    ctx3, op3 = _Ctx(), FakeOp()
    op3.start_job(ctx3, P.Job(slow, name="slow"))
    op3.cancel(ctx3)                                       # Blender stops the modal (file load, quit)
    check("modal_cancel_callback", op3._job.done_event.wait(5) and op3._job.cancelled and
          not ctx3.window_manager.timers and J.running("chimera_splat.fake_job") is None)


@step
def disable_enable():
    """Unregister and register again (Preferences checkbox): nothing left behind, everything back."""
    import addon_utils
    names = ("CHIMERA_SPLAT_OT_photo_to_3d", "CHIMERA_SPLAT_PT_main", "CHIMERA_SPLAT_FH_splats")
    addon_utils.disable(EXT, default_set=True)
    check("disabled_clean", not any(hasattr(bpy.types, n) for n in names) and
          not hasattr(bpy.types.Scene, "chimera_splat"))
    addon_utils.enable(EXT, default_set=True)
    check("enabled_again", all(hasattr(bpy.types, n) for n in names) and hasattr(bpy.context.scene, "chimera_splat"))
    sp = bpy.data.objects["C3D_test_photo_splats"]
    select_active(sp)
    check("works_after_reenable", bpy.ops.chimera_splat.splat_display(size=1.0) == {"FINISHED"})


run_steps()
R["ok"] = not R["failed"]
with open(A["result"], "w", encoding="utf-8") as fh:
    json.dump(R, fh, indent=1, default=str)
print("CHIMERA_SPLAT_TEST", "PASS" if R["ok"] else "FAIL", len(R["checks"]), "checks;", "failed:", R["failed"])
if R["failed"]:
    sys.exit(1)

"""Chimera Splat: one photo -> depth mesh, native point cloud and Gaussian splats inside Blender 5.2, plus
importers for 3DGS .ply / .splat / .spz and point-cloud .ply, an Export for Mixxer (GLB in Mixxer's profile)
and Chimera3D camera moves.

The depth models run with the vendored splatgen package (copied from Chimera3D's plugins/splatgen at build
time) and the onnxruntime wheel bundled per platform, in a worker thread so Blender stays responsive.
bpy is imported only by register(), so the pure modules (splat_io, mixxer, pipeline, splatgen) also load
outside Blender for tests.
"""

_MODULES = ()


def _modules():
    from . import ops_camera, ops_display, ops_export, ops_fetch, ops_io, ops_photo, prefs, props, ui
    return (prefs, props, ops_photo, ops_fetch, ops_io, ops_display, ops_export, ops_camera, ui)


def register():
    global _MODULES
    _MODULES = _modules()
    for m in _MODULES:
        m.register()


def unregister():
    from . import jobs
    jobs.cancel_all()                                  # (a running depth job must not outlive its operator)
    for m in reversed(_MODULES or _modules()):
        m.unregister()

"""splatgen: one photo -> monocular depth -> coloured point cloud, Gaussian splats and a depth mesh.

The core imports numpy and the standard library only (onnxruntime lazily, when a depth model runs; Pillow
only in ``splatgen.image_io``). It never imports chimera3d, so a Blender extension can vendor this folder as is.

    import splatgen
    gen = splatgen.generate(rgba_uint8, outputs="all", model="auto", detail="normal", size=2.0)
    gen.mesh.positions, gen.mesh.faces, gen.mesh.colors      # linear RGBA vertex colours, uvs in gen.mesh.uvs
    gen.points.positions, gen.points.colors                  # linear RGBA
    gen.splats.positions, .scales, .rotations, .colors       # sigmas, (w, x, y, z), sRGB
    gen.photo                                                # (H, W, 4) uint8, background alpha = 0

Output frame: Chimera3D / Blender (metres, Z up, front -Y): the photo camera looks along +Y from gen.camera,
image right = +X, image up = +Z; x/y centred, bottom at z = 0, longest side = size.
Models: splatgen.models (registry, fetch). Writers: splatgen.formats. Command line: python -m splatgen.
"""
from . import build, depth, formats, geometry, models
from .build import (DETAIL, Generated, MeshData, NothingLeft, PointData, SplatData, generate, make_depth_mesh,
                    make_photo, make_points, make_splats, prepare, sidecar)
from .depth import DepthResult, estimate, synthetic_depth
from .models import FetchError, ModelMissing, SplatgenError, fetch, list_models, model_path

__version__ = "0.1.0"

__all__ = ["build", "depth", "formats", "geometry", "models", "DETAIL", "Generated", "MeshData", "NothingLeft",
           "PointData", "SplatData", "generate", "make_depth_mesh", "make_photo", "make_points", "make_splats",
           "prepare", "sidecar", "DepthResult", "estimate", "synthetic_depth", "FetchError", "ModelMissing",
           "SplatgenError", "fetch", "list_models", "model_path", "__version__"]

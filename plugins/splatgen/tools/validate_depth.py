"""Depth accuracy of the installed models against a Blender render with exact depth (docs/photo-validation.md).

    .venv/bin/python plugins/splatgen/tools/validate_depth.py [photo.png depth.npy meta.json [out.json]]

Defaults to the SSD's test_assets/test_photo*. For each model and detail: AbsRel and delta < 1.25 after median
scaling, after least-squares scale + shift in depth and in inverse depth (the fair test for DA2's relative
disparity), the 3D error with the model's own camera, the horizontal field of view vs the true one, far/near
(98th / 2nd percentile), the sky mask vs the true sky (depth 0), and the warm time on this machine's CPU.
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from splatgen import depth as D  # noqa: E402
from splatgen import geometry as G  # noqa: E402
from splatgen import image_io  # noqa: E402

SSD = "/Volumes/Extreme SSD/Chimera3D_SSD"
MODELS = os.environ.get("CHIMERA3D_MODELS") or f"{SSD}/models"


def metrics(pred, gt):
    ratio = np.maximum(pred / gt, gt / pred)
    return float(np.mean(np.abs(pred - gt) / gt)), float(np.mean(ratio < 1.25))


def main(argv):
    photo = argv[0] if argv else f"{SSD}/test_assets/test_photo.png"
    gt = np.load(argv[1] if len(argv) > 1 else f"{SSD}/test_assets/test_photo_depth.npy").astype(np.float64)
    meta = json.load(open(argv[2] if len(argv) > 2 else f"{SSD}/test_assets/test_photo_meta.json"))
    img, _ = image_io.load_image(photo)
    H, W = gt.shape
    fov_true = math.degrees(2 * math.atan(W / 2 / meta["fx"]))
    rows = []
    for model in ("da3", "da2", "moge"):
        for detail in ("draft", "normal", "high"):
            try:
                D.estimate(img, model=model, detail=detail, models_dir=MODELS)
            except D.SplatgenError as e:
                print(f"{model}: {e}")
                break
            t = time.time()
            res = D.estimate(img, model=model, detail=detail, models_dir=MODELS)
            warm = time.time() - t
            m = res.valid & (gt > 0) & (res.depth > 0)
            p, g = res.depth[m].astype(np.float64), gt[m]
            s = np.median(g) / np.median(p)
            med = metrics(p * s, g)
            (a, b), *_ = np.linalg.lstsq(np.stack([p, np.ones_like(p)], 1), g, rcond=None)
            lsd = metrics(np.maximum(a * p + b, 1e-3), g)
            (a2, b2), *_ = np.linalg.lstsq(np.stack([1 / p, np.ones_like(p)], 1), 1 / g, rcond=None)
            lsi = metrics(1 / np.maximum(a2 / p + b2, 1e-6), g)
            Pp = G.unproject(np.where(m, res.depth * s, 0), res.fx, res.fy, res.cx, res.cy)[m]
            Pg = G.unproject(np.where(m, gt, 0), meta["fx"], meta["fy"], meta["cx"], meta["cy"])[m]
            e3 = float(np.mean(np.linalg.norm(Pp - Pg, axis=1) / np.linalg.norm(Pg, axis=1)))
            sky_p = (res.sky if res.sky is not None else np.zeros(gt.shape, bool)) | ~res.valid
            sky_t = gt <= 0
            iou = float((sky_p & sky_t).sum() / max((sky_p | sky_t).sum(), 1)) if sky_t.any() else None
            cut = float((sky_p & ~sky_t).sum() / max((~sky_t).sum(), 1))
            q = lambda v: float(np.percentile(v, 98) / np.percentile(v, 2))  # noqa: E731
            row = dict(model=model, detail=detail, net=list(res.net_size), absrel=med[0], d1=med[1],
                       absrel_ls=lsd[0], d1_ls=lsd[1], absrel_ls_inv=lsi[0], d1_ls_inv=lsi[1], err3d=e3,
                       fx=res.fx, fov=res.fov()[0], fov_true=fov_true, far_near=q(p), far_near_true=q(g),
                       sky_iou=iou, non_sky_removed=cut, seconds=warm)
            rows.append(row)
            print(f"{model:5}{detail:7}{res.net_size[0]}x{res.net_size[1]}  AbsRel {med[0]:.3f} d1 {med[1]:.3f} | "
                  f"LS {lsd[0]:.3f} | LS inv {lsi[0]:.3f} | 3D {e3:.3f} | fov {row['fov']:.1f} (true {fov_true:.1f}) | "
                  f"far/near {row['far_near']:.2f} (true {row['far_near_true']:.2f}) | sky IoU "
                  f"{'-' if iou is None else f'{iou:.3f}'} cut {cut:.3f} | {warm:.2f}s", flush=True)
    if len(argv) > 3:
        json.dump(rows, open(argv[3], "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])

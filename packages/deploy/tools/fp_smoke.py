"""FoundationPose smoke test: register on the first frame, track the rest, report the rate and GPU memory.

    cd packages/deploy
    pixi run -e pose python tools/fp_smoke.py                       # the mustard demo (third_party/.../demo_data)
    pixi run -e pose python tools/fp_smoke.py --frames 300 --track-iter 1

Input: a FoundationPose-style scene folder (rgb/*.png, depth/*.png in mm, masks/*.png for frame 0, cam_K.txt) and a
mesh in metres. Writes overlays (the posed 3D box) for a few frames to <repo>/raw_data/fp_smoke/ and prints
register time, per-frame track times (median / p90) and peak VRAM. Headless (no window).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

FP_ROOT = Path(os.environ.get("FP_ROOT", Path(__file__).resolve().parents[3] / "third_party" / "FoundationPose")).resolve()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default=str(FP_ROOT / "demo_data" / "mustard0"))
    ap.add_argument("--mesh", default=None, help="default: <scene>/mesh/textured_simple.obj")
    ap.add_argument("--frames", type=int, default=200, help="frames to track after the registration")
    ap.add_argument("--reg-iter", type=int, default=5)
    ap.add_argument("--track-iter", type=int, default=2)
    ap.add_argument("--save-every", type=int, default=50)
    args = ap.parse_args()

    sys.path.insert(0, str(FP_ROOT))
    os.chdir(FP_ROOT)                      # FoundationPose resolves some paths from the working directory
    import cv2
    import torch
    import trimesh
    from datareader import YcbineoatReader
    from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor, dr, set_seed
    from Utils import draw_posed_3d_box   # (draw_xyz_axis trips an OpenCV 5 assert)

    set_seed(0)
    out = FP_ROOT.parents[1] / "raw_data" / "fp_smoke"
    out.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(args.mesh or f"{args.scene}/mesh/textured_simple.obj", force="mesh")
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)
    print(f"GPU {torch.cuda.get_device_name(0)}, mesh {len(mesh.vertices)} vertices, extents {np.round(extents, 3)} m")

    t = time.perf_counter()
    est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                         scorer=ScorePredictor(), refiner=PoseRefinePredictor(), glctx=dr.RasterizeCudaContext(),
                         debug=0, debug_dir=str(out / "debug"))
    print(f"models loaded in {time.perf_counter() - t:.1f} s")
    reader = YcbineoatReader(video_dir=args.scene, shorter_side=None, zfar=np.inf)
    n = min(len(reader.color_files), args.frames + 1)
    h, w = reader.get_color(0).shape[:2]
    print(f"scene {args.scene}: {len(reader.color_files)} frames {w}x{h}, using {n}")

    def save(i, color, pose):
        c = pose @ np.linalg.inv(to_origin)
        vis = draw_posed_3d_box(reader.K, img=color, ob_in_cam=c, bbox=bbox)
        cv2.imwrite(str(out / f"frame_{i:04d}.png"), vis[..., ::-1])

    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(n):
        color, depth = reader.get_color(i), reader.get_depth(i)
        torch.cuda.synchronize()
        t = time.perf_counter()
        if i == 0:
            pose = est.register(K=reader.K, rgb=color, depth=depth, ob_mask=reader.get_mask(0).astype(bool),
                                iteration=args.reg_iter)
        else:
            pose = est.track_one(rgb=color, depth=depth, K=reader.K, iteration=args.track_iter)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        if i == 0:
            print(f"register: {dt:.2f} s, pose t = {np.round(pose[:3, 3], 3)} m")
        else:
            times.append(dt)
        if i % args.save_every == 0 or i == n - 1:
            save(i, color, pose)

    ms = 1e3 * np.array(times[5:] or times)          # skip the first few (CUDA warm-up)
    print(f"track ({args.track_iter} iter): median {np.median(ms):.1f} ms ({1e3 / np.median(ms):.1f} Hz), "
          f"p90 {np.percentile(ms, 90):.1f} ms over {len(ms)} frames")
    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB allocated, "
          f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved")
    print(f"overlays in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

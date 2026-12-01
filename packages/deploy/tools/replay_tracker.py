"""Replay a recorded in-scene clip through the live object tracker and compare with the offline pipeline.

Needs torch (pixi `vision` env, or the repo's uv env: `uv run python packages/deploy/tools/replay_tracker.py`)
and the clip's offline output (scene_process.py on the aina branch: <stem>_aina.npz), which says which frame of
each camera was used (stride 3 = 10 Hz) and holds its tracks, masks and fused 3D points.

    replay_tracker.py raw_data/scene/rubiks_insc_nov29_2 --check-wrapper   # CoTrackerStream vs offline tracks
    replay_tracker.py raw_data/scene/rubiks_insc_nov29_2                    # full live pipeline vs offline points
Options: --speculative-every N (0 = commit-only), --amp bf16|fp16|none, --cameras oak (single view),
--no-cross, --sam-backend ultralytics (uv env), --frames N.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "packages" / "deploy"), str(REPO / "packages" / "common")]

from deploy.vision.camera_model import CameraModel  # noqa: E402
from deploy.vision.cotracker_stream import CoTrackerStream, load_model  # noqa: E402
from deploy.vision.stream import StreamingObjectTracker  # noqa: E402


def decode(path, idxs, fmt):
    """Frames of a packed recording (color.mp4: rgb24, depth.mkv: gray16le) at the sorted indices idxs."""
    import av

    want, out = list(idxs), {}
    with av.open(str(path)) as c:
        for i, fr in enumerate(c.decode(video=0)):
            if i > want[-1]:
                break
            if i in want:
                out[i] = fr.to_ndarray(format=fmt)
    return [out[i] for i in want]


def load_clip(rec, npz, cams, n_frames, size):
    frames = {}
    for c in cams:
        ci = list(npz["cameras"]).index(c)
        idx = npz["frame_idx"][ci][:n_frames]
        rgb = decode(rec / c / "color.mp4", idx, "rgb24")
        dep = decode(rec / c / "depth.mkv", idx, "gray16le")
        if size:
            rgb = [cv2.resize(x, size, interpolation=cv2.INTER_AREA) for x in rgb]
            dep = [cv2.resize(x, size, interpolation=cv2.INTER_NEAREST) for x in dep]
        frames[c] = (rgb, dep)
    return frames


def check_wrapper(args, npz, rec):
    """CoTrackerStream seeded with the offline queries must reproduce the offline tracks (same frames)."""
    cams = args.cameras or list(npz["cameras"])
    frames = load_clip(rec, npz, cams, args.frames, None)
    T = len(frames[cams[0]][0])
    for c in cams:
        ci = list(npz["cameras"]).index(c)
        sel = npz["point_cam"] == ci
        ref, ref_vis = npz["tracks"][:T, sel], npz["vis"][:T, sel]
        tr = CoTrackerStream(load_model(device=args.device), args.device, speculative_every=args.speculative_every,
                             amp=args.amp)
        tr.start(frames[c][0][0], ref[0])
        errs, t0 = [], time.perf_counter()
        for t in range(1, T):
            res = tr.push(frames[c][0][t])
            if res is None:
                continue
            uv, vis = res
            ok = vis & ref_vis[t]
            errs.append((t, float(np.median(np.linalg.norm(uv[ok] - ref[t, ok], axis=1))) if ok.any() else np.nan,
                         float(np.mean(vis == ref_vis[t]))))
        dt = (time.perf_counter() - t0) / max(1, T - 1)
        e = np.array([x[1] for x in errs])
        print(f"{c}: {sel.sum()} points, {len(errs)} estimates over {T - 1} frames, {dt * 1e3:.0f} ms/frame; "
              f"median px error vs offline {np.nanmedian(e):.2f} (p90 {np.nanpercentile(e, 90):.2f}, 1920x1080 px), "
              f"visibility agreement {np.mean([x[2] for x in errs]):.0%}")


def full(args, npz, rec):
    from deploy.vision.segment import Segmenter

    cams = args.cameras or list(npz["cameras"])
    size = (960, 540)
    calib = json.loads((REPO / str(npz["calib_file"])).read_text()) if (REPO / str(npz["calib_file"])).exists() else \
        json.loads((REPO / "packages/deploy/config/cameras/calib.json").read_text())
    models = {c: CameraModel.from_calib(c, calib, size) for c in cams}
    frames = load_clip(rec, npz, cams, args.frames, size)
    T = len(frames[cams[0]][0])
    prompts, n_points = ["rubiks cube", "cardboard box"], [250, 450]
    t0 = time.perf_counter()
    seg = Segmenter(args.device, sam_backend=args.sam_backend,
                    sam_model=str(REPO / "sam2.1_l.pt") if args.sam_backend == "ultralytics" else "facebook/sam2.1-hiera-large")
    print(f"segmenter loaded in {time.perf_counter() - t0:.1f} s")
    tracker = StreamingObjectTracker(models, seg, lambda c: CoTrackerStream(load_model(device=args.device), args.device,
                                                                          speculative_every=args.speculative_every,
                                                                          amp=args.amp),
                                     prompts, n_points, cross_camera=not args.no_cross)
    t0 = time.perf_counter()
    report = tracker.init({c: (frames[c][0][0], frames[c][1][0]) for c in cams})
    print(f"init {time.perf_counter() - t0:.1f} s: {report['filled']} slots filled, {report['two_view']} tracked in 2 views")
    for k, p in enumerate(prompts):
        print(f"  {p}: " + ", ".join(f"{c} mask {v['mask_px']} px, {v['sampled']} sampled, {v['cross']} cross"
                                     for c, v in report["objects"][k]["per_camera"].items()))
    # mask agreement with the offline SAM masks (downscaled)
    for c in cams:
        off = npz[f"masks0_{c}"]
        for k, m in enumerate(tracker.masks[c]):
            if m is None or k >= len(off):
                continue
            o = cv2.resize(off[k].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
            print(f"  mask IoU {c} {prompts[k]}: {(m & o).sum() / max(1, (m | o).sum()):.2f}")
    T_bw = np.asarray(calib["T_base_world"])
    ref = npz["points_world"][:T] @ T_bw[:3, :3].T + T_bw[:3, 3]
    obj_ref = npz["obj_id"]
    rows, lat = [], []
    for t in range(1, T):
        s = time.perf_counter()
        for c in cams:
            tracker.update(c, frames[c][0][t], frames[c][1][t], t * 0.1)
        out = tracker.output()
        lat.append(time.perf_counter() - s)
        if out is None or out.t < t * 0.1 - 1e-9:      # no estimate for this frame yet (commit-only: every 8th)
            continue
        r = [t]
        for k in range(len(prompts)):
            mine = out.xyz[(out.obj_id == k) & np.isfinite(out.xyz).all(1)]
            theirs = ref[t][(obj_ref == k) & np.isfinite(ref[t]).all(1)]
            if len(mine) and len(theirs):
                d = np.linalg.norm(mine[:, None] - theirs[None], axis=2)
                r += [np.linalg.norm(mine.mean(0) - theirs.mean(0)), 0.5 * (d.min(1).mean() + d.min(0).mean()),
                      len(mine) / n_points[k]]
            else:
                r += [np.nan, np.nan, len(mine) / n_points[k]]
        r.append(out.stats["two_view"])
        rows.append(r)
    R = np.array(rows, dtype=float)
    print(f"{T - 1} frames, {len(rows)} with fresh points, {np.mean(lat) * 1e3:.0f} ms per frame on average "
          f"(both cameras, track + lift + fuse; max {np.max(lat) * 1e3:.0f} ms)")
    for k, p in enumerate(prompts):
        c = 1 + 3 * k
        print(f"  {p}: centroid vs offline {np.nanmedian(R[:, c]) * 100:.1f} cm median (max {np.nanmax(R[:, c]) * 100:.1f}), "
              f"chamfer {np.nanmedian(R[:, c + 1]) * 100:.1f} cm, valid {np.mean(R[:, c + 2]):.0%} of slots")
    print(f"  slots tracked in two views: {np.mean(R[:, -1]):.0f} on average")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording")
    ap.add_argument("--npz", help="offline output, default output/scene/<name>/<name>_aina.npz")
    ap.add_argument("--check-wrapper", action="store_true")
    ap.add_argument("--speculative-every", type=int, default=0)
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--no-cross", action="store_true", help="no cross-camera queries (each camera its own points)")
    ap.add_argument("--cameras", nargs="+")
    ap.add_argument("--frames", type=int, default=80)
    ap.add_argument("--sam-backend", choices=["ultralytics", "transformers"],
                    help="default: ultralytics if installed (uv env, local sam2.1_l.pt), else transformers (pixi)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.sam_backend is None:
        import importlib.util
        args.sam_backend = "ultralytics" if importlib.util.find_spec("ultralytics") else "transformers"
    rec = Path(args.recording)
    if not rec.is_absolute():
        rec = (Path.cwd() / rec).resolve()
    npz_path = Path(args.npz) if args.npz else REPO / "output" / "scene" / rec.name / f"{rec.name}_aina.npz"
    npz = np.load(npz_path, allow_pickle=True)
    (check_wrapper if args.check_wrapper else full)(args, npz, rec)


if __name__ == "__main__":
    main()

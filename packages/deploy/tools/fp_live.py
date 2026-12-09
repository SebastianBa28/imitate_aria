"""FoundationPose live on one or two OAKs: segment the objects (Grounding DINO + SAM 2), register their meshes, then
track every new frame in every camera, fuse the poses in the robot base frame and draw them, in real time.

    cd packages/deploy
    pixi run --as-is -e pose python tools/fp_live.py                          # oak_1 only, cube + tray
    pixi run --as-is -e pose python tools/fp_live.py --cameras oak_1 oak      # both cameras, fused
    pixi run --as-is -e pose python tools/fp_live.py --prompts "rubiks cube" "tray" --objects cube tray --track-iter 1

oak_node (and anything else using the cameras) must NOT be running. Keys, in the window or typed in the terminal
followed by Enter (Enter alone = space):
    space    segment + register now (objects in view, uncovered), then track
    r        re-register (segment again): after tracking was lost
    q        quit

Registration runs once per object, in the first camera of --cameras (the other cameras if the first can't find it);
the other cameras' trackers start from that pose carried through the calibration (world_base_calib.json +
cam_world_calib.json), so every camera tracks the same object frame (a cube's symmetry can't swap faces between
views). Every frame each camera tracks each object, and the pose is scored against that camera's depth: the mesh
rendered at the pose vs the measured depth, fit = the share of the rendered object with measured depth within
--fit-tol (something in front, like a hand, or a wrong pose lowers it). Fusion, in the robot base frame:
  - cameras with fit >= --fit-min count as good;
  - good cameras that agree (within --agree-mm and --agree-deg) are averaged, weighted by fit;
  - otherwise the best fit wins (the weakest camera is still used when none is good, marked "weak");
  - every camera that isn't part of the fused pose restarts from it on the next frame (no drift while hidden).
The window shows each camera with the fused pose (box) and the per-camera fit; the terminal prints the rate,
the fits and the disagreement between cameras every 2 s.
Meshes: config/meshes/<object>.obj (tools/make_box_meshes.py) unless --mesh name=path.
"""
import argparse
import select
import sys
import time

import cv2
import numpy as np

from deploy import config as cfg

sys.path.insert(0, str(cfg.DEPLOY_ROOT / "tools"))
import fp_capture  # noqa: E402
import fp_scene  # noqa: E402


# --- fusion (numpy only) -------------------------------------------------------------------------------------
def pose_diff(A, B):
    """Translation (mm) and rotation (deg) between two 4x4 poses."""
    dt = 1e3 * np.linalg.norm(A[:3, 3] - B[:3, 3])
    c = (np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2
    return float(dt), float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def average_poses(poses, weights):
    """Weighted mean of 4x4 poses: translations averaged, rotations by the weighted quaternion mean."""
    from scipy.spatial.transform import Rotation
    w = np.asarray(weights, np.float64)
    w = w / w.sum()
    out = np.eye(4)
    out[:3, 3] = np.einsum("i,ij->j", w, np.stack([P[:3, 3] for P in poses]))
    out[:3, :3] = Rotation.from_matrix(np.stack([P[:3, :3] for P in poses])).mean(weights=w).as_matrix()
    return out


def fuse(P_base, fit, fit_min, agree_mm, agree_deg):
    """P_base, fit: {camera: 4x4 object pose in the base frame / fit 0..1}.
    -> (fused 4x4, cameras used, state: 'fused' | 'single' | 'best' | 'weak')."""
    cams = sorted(P_base, key=lambda c: -fit[c])
    best = cams[0]
    good = [c for c in cams if fit[c] >= fit_min]
    if not good:
        return P_base[best], [best], "weak"
    agree = [c for c in good if all(a <= b for a, b in zip(pose_diff(P_base[c], P_base[best]), (agree_mm, agree_deg)))]
    if len(agree) == 1:
        return P_base[best], [best], "single" if len(good) == 1 else "best"
    return average_poses([P_base[c] for c in agree], [fit[c] for c in agree]), agree, "fused"


# --- live ------------------------------------------------------------------------------------------------------
def main():
    from kinematics import contract

    conf = cfg.load()
    cc, vc = conf["cameras"], conf["vision"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cameras", nargs="+", default=["oak_1"], choices=contract.CAMERAS,
                    help="the first one registers (default: oak_1)")
    ap.add_argument("--prompts", nargs="+", default=["rubiks cube", "tray"], help="Grounding DINO prompt per object")
    ap.add_argument("--objects", nargs="+", default=["cube", "tray"], help="mesh name per prompt (config/meshes/)")
    ap.add_argument("--mesh", nargs="*", default=[], help="name=path.obj overrides")
    ap.add_argument("--reg-iter", type=int, default=5)
    ap.add_argument("--track-iter", type=int, default=2)
    ap.add_argument("--fit-tol", type=float, default=0.015, help="depth agreement for the fit (m)")
    ap.add_argument("--fit-min", type=float, default=0.5, help="fit for a camera to count as good")
    ap.add_argument("--agree-mm", type=float, default=15.0)
    ap.add_argument("--agree-deg", type=float, default=10.0)
    ap.add_argument("--scale", type=float, default=None, help="window scale (default: 1 for one camera, 0.7 for two)")
    args = ap.parse_args()
    if len(args.objects) != len(args.prompts):
        sys.exit(f"--objects {args.objects} and --prompts {args.prompts} must have the same length")
    if len(set(args.cameras)) != len(args.cameras):
        sys.exit(f"--cameras {args.cameras}: each camera once")
    names, cams = list(args.objects), list(args.cameras)
    multi = len(cams) > 1

    import torch
    from deploy.vision.camera_model import load_cameras
    try:
        models = load_cameras(cfg.resolve(cc["cam_world_calib"]), cfg.resolve(cc["world_base_calib"]), cams,
                              (cc["width"], cc["height"]))
        T_base_cam = {c: np.asarray(models[c].T_base_cam, np.float64) for c in cams}
    except Exception as e:  # noqa: BLE001
        if multi:
            sys.exit(f"two cameras need the calibration (camera -> robot base): {e!r}")
        print(f"no camera -> base transform ({e!r}): positions in the camera frame")
        T_base_cam = {cams[0]: np.eye(4)}
    frame_name = "base" if multi or not np.allclose(T_base_cam[cams[0]], np.eye(4)) else "cam"

    print("loading models ...", flush=True)
    t = time.perf_counter()
    seg = fp_capture.make_segmenter(vc)
    gpu = seg.device

    def seg_on(device):
        """Grounding DINO + SAM 2 live on the CPU and visit the GPU only to segment: with them resident, the
        registration (~5 GB at 960x720) runs out of memory on an 8 GB GPU."""
        seg.device = torch.device(device)
        seg.dino.to(seg.device)
        if hasattr(seg.sam, "to"):
            seg.sam.to(seg.device)
        if seg.device.type == "cpu":
            torch.cuda.empty_cache()

    seg_on("cpu")
    # one estimator per object serves every camera: the tracking state is pose_last, swapped per camera
    est, boxes = fp_scene.load_estimators(names, fp_scene.default_meshes(names, args.mesh),
                                          cfg.DEPLOY_ROOT.parents[1] / "raw_data" / "fp_live_debug")
    _, Utils = fp_scene.import_fp()
    syms = fp_scene.load_symmetries(names, fp_scene.default_meshes(names, args.mesh))
    to_c = {n: est[n].get_tf_to_centered_mesh() for n in names}              # mesh -> centred mesh (torch, cuda)
    from_c = {n: torch.linalg.inv(to_c[n]) for n in names}
    print(f"models loaded in {time.perf_counter() - t:.1f} s")

    cam, K, corr = {}, {}, {}
    try:
        for c in cams:
            cam[c], K[c], corr[c], _, _ = fp_capture.open_camera(c, cc)
    except Exception:
        for o in cam.values():
            o.close()
        raise

    def newest(c):
        """The newest synced colour + depth group of camera c (older queued ones dropped) -> (bgr, depth m, dropped)."""
        groups = cam[c].queue.tryGetAll() or [cam[c].queue.get()]
        g = groups[-1]
        depth = fp_capture.corrected_depth_mm(g["depth"].getFrame(), corr[c]).astype(np.float64) / 1e3
        depth[depth < 0.001] = 0
        return cam[c].bgr(g["rgb"]), depth, len(groups) - 1

    def key():
        k = cv2.waitKey(1) & 0xFF
        if k != 0xFF:
            return chr(k)
        if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline().strip()
            return line[:1] if line else " "
        return None

    # tracking state: last[(camera, object)] = pose_last (torch 4x4, centred mesh, that camera's frame)
    last = {}

    def seed(c, n, P_cam):
        """Start camera c's tracker of object n at P_cam (4x4 mesh pose in camera c)."""
        last[(c, n)] = torch.as_tensor(P_cam, dtype=torch.float, device="cuda") @ from_c[n]

    def fit_of(c, n, depth_t):
        """Share of object n rendered at camera c's tracked pose that c's measured depth confirms (within fit_tol);
        0 if it is (nearly) out of view."""
        h, w = depth_t.shape
        _, d_r, _ = Utils.nvdiffrast_render(K=K[c], H=h, W=w, ob_in_cams=last[(c, n)].reshape(1, 4, 4), glctx=est[n].glctx,
                                            mesh_tensors=est[n].mesh_tensors)
        d_r = d_r[0]
        vis = d_r > 0
        nv = int(vis.sum())
        if nv < 50:
            return 0.0
        ok = vis & (depth_t > 0) & ((depth_t - d_r).abs() < args.fit_tol)
        return float(ok.sum()) / nv

    def register(frames, prev):
        """Segment + register every object (first camera first), make symmetric objects z-up (closest to `prev`,
        the poses before a re-registration), seed every camera -> {object: base pose}."""
        fused = {}
        seg_on(gpu)
        try:
            masks = {}
            for c in cams:
                todo = [i for i, n in enumerate(names) if n not in fused and n not in masks]
                if not todo:
                    break
                print(f"segmenting {c} ...", flush=True)
                found = seg.segment(cv2.cvtColor(frames[c][0], cv2.COLOR_BGR2RGB), [args.prompts[i] for i in todo])
                for i, m in zip(todo, found):
                    if m is not None:
                        masks[names[i]] = (c, m)
        finally:
            seg_on("cpu")
        for n in names:
            if n not in masks:
                print(f"  {n} ({args.prompts[names.index(n)]!r}): not found in {cams}")
                continue
            c, m = masks[n]
            bgr, depth, _ = frames[c]
            t0 = time.perf_counter()
            P = np.asarray(est[n].register(K=K[c], rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth=depth, ob_mask=m,
                                           iteration=args.reg_iter), np.float64).reshape(4, 4)
            torch.cuda.empty_cache()
            fused[n] = T_base_cam[c] @ P
            if len(syms[n]) > 1 and frame_name == "base":
                fused[n] = fp_scene.canonical_pose(fused[n], syms[n], prev.get(n))
            for c2 in cams:
                seed(c2, n, np.linalg.inv(T_base_cam[c2]) @ fused[n])
            p = fused[n][:3, 3]
            print(f"  {n}: registered in {c} in {time.perf_counter() - t0:.2f} s, {frame_name} "
                  f"[{p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}]")
        return fused

    def view(c, bgr, fused, fits, states):
        Pc = {n: np.linalg.inv(T_base_cam[c]) @ fused[n] for n in fused}
        vis = fp_scene.draw(bgr, K[c], names, Pc, boxes, c)
        for i, n in enumerate(fused):
            col = fp_scene.COLOURS[names.index(n) % len(fp_scene.COLOURS)]
            s = f"{n} fit {fits.get((c, n), 0):.2f}" + (f"  [{states[n]}]" if multi else "")
            cv2.putText(vis, s, (12, 64 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)
        return vis

    print(f"cameras {cams}; space/Enter = segment + register, r = re-register, q = quit")
    fused, fits, states, used = {}, {}, {}, {}
    n_frames, n_dropped, t_track, t_last, diffs = 0, 0, [], time.time(), {n: [] for n in names}
    scale = args.scale or (0.7 if multi else 1.0)
    try:
        while True:
            frames = {c: newest(c) for c in cams}
            k = key()
            if k == "q":
                break
            if k in (" ", "r"):
                fused, fits, states, used = register(frames, fused), {}, {}, {}
                n_frames, n_dropped, t_track, t_last = 0, 0, [], time.time()
                diffs = {n: [] for n in names}
                continue
            status = "space / Enter: segment + register"
            if fused:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                P_base = {n: {} for n in fused}
                for c in cams:
                    bgr, depth, dropped = frames[c]
                    n_dropped += dropped
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    depth_t = torch.as_tensor(depth, dtype=torch.float, device="cuda")
                    for n in fused:
                        est[n].pose_last = last[(c, n)]
                        P = np.asarray(est[n].track_one(rgb=rgb, depth=depth, K=K[c], iteration=args.track_iter),
                                       np.float64).reshape(4, 4)
                        last[(c, n)] = est[n].pose_last
                        fits[(c, n)] = fit_of(c, n, depth_t)
                        P_base[n][c] = T_base_cam[c] @ P
                for n in fused:
                    fused[n], used[n], states[n] = fuse(P_base[n], {c: fits[(c, n)] for c in cams}, args.fit_min,
                                                        args.agree_mm, args.agree_deg)
                    if multi:
                        diffs[n].append(pose_diff(P_base[n][cams[0]], P_base[n][cams[1]]))
                    for c in cams:
                        if c not in used[n]:          # restart the cameras that weren't used from the fused pose
                            seed(c, n, np.linalg.inv(T_base_cam[c]) @ fused[n])
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                t_track.append(dt)
                n_frames += 1
                status = f"{1e3 * dt:.0f} ms/frame   r: re-register   q: quit"
            tiles = [view(c, frames[c][0], fused, fits, states) for c in cams]
            img = np.hstack(tiles) if multi else tiles[0]
            for i, n in enumerate(fused):
                p = fused[n][:3, 3]
                cv2.putText(img, f"{n} {frame_name} [{p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}]  {status if i == 0 else ''}",
                            (12, img.shape[0] - 16 - 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            fp_scene.COLOURS[names.index(n) % len(fp_scene.COLOURS)], 2, cv2.LINE_AA)
            if not fused:
                cv2.putText(img, status, (12, img.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2,
                            cv2.LINE_AA)
            if scale != 1.0:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.imshow("fp_live", img)
            if fused and t_track and time.time() - t_last > 2.0:
                ms = 1e3 * np.array(t_track[-60:])
                line = (f"  {n_frames / (time.time() - t_last):.1f} Hz, {np.median(ms):.0f} ms median "
                        f"({np.percentile(ms, 90):.0f} p90), {n_dropped} camera frames skipped")
                for n in fused:
                    f = " ".join(f"{c} {fits.get((c, n), 0):.2f}" for c in cams)
                    line += f" | {n}: fit {f}"
                    if multi and diffs[n]:
                        d = np.array(diffs[n])
                        line += f", cams differ {np.median(d[:, 0]):.1f} mm / {np.median(d[:, 1]):.1f} deg, {states[n]}"
                print(line, flush=True)
                n_frames, n_dropped, t_last, diffs = 0, 0, time.time(), {n: [] for n in names}
    finally:
        cv2.destroyAllWindows()
        for o in cam.values():
            o.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

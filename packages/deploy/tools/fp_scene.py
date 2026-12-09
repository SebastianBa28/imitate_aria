"""Run FoundationPose on a scene recorded by tools/fp_capture.py: register every segmented object on frame 0,
track it through the clip, report the speed and how steady the poses are, and write an overlay video.

    cd packages/deploy
    pixi run -e pose python tools/fp_scene.py ../../raw_data/fp_scenes/<dir> [--show] [--track-iter 2] [--reg-iter 5]

Objects: the masks_<name>/ folders in the scene; meshes from config/meshes/<name>.obj (metres, from
tools/make_box_meshes.py) unless --mesh name=path. Writes into the scene folder: track.mp4 (the posed boxes on
the colour), poses_<name>.npy (N x 4 x 4, object in camera), fp_scene.json (timings, jitter).
--show: a window with the tracking as it runs (q stops). Live from the camera instead: tools/fp_live.py.
Jitter: frame-to-frame change of each pose (mm, deg); on a clip where an object doesn't move this is the noise.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

DEPLOY = Path(__file__).resolve().parents[1]
FP_ROOT = Path(os.environ.get("FP_ROOT", DEPLOY.parents[1] / "third_party" / "FoundationPose")).resolve()
COLOURS = [(0, 255, 0), (0, 128, 255), (255, 128, 0), (255, 0, 255)]   # BGR: cube green, tray orange, ...


_FP = []


def import_fp():
    """FoundationPose's modules (it resolves some paths from the working directory, so this chdirs there once)."""
    if not _FP:
        sys.path.insert(0, str(FP_ROOT))
        os.chdir(FP_ROOT)
        import estimater
        import Utils
        estimater.set_seed(0)
        _FP.extend([estimater, Utils])
    return _FP[0], _FP[1]


def load_estimators(names, meshes, debug_dir):
    """{name: FoundationPose} sharing one scorer, refiner and CUDA rasterizer; {name: (to_origin, bbox)}."""
    import trimesh
    estimater, _ = import_fp()
    scorer, refiner, glctx = estimater.ScorePredictor(), estimater.PoseRefinePredictor(), estimater.dr.RasterizeCudaContext()
    est, boxes = {}, {}
    for n in names:
        mesh = trimesh.load(meshes[n], force="mesh")
        to_origin, ext = trimesh.bounds.oriented_bounds(mesh)
        boxes[n] = (to_origin, np.stack([-ext / 2, ext / 2]).reshape(2, 3))
        est[n] = estimater.FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                                          scorer=scorer, refiner=refiner, glctx=glctx, debug=0, debug_dir=str(debug_dir))
        print(f"  {n}: {Path(meshes[n]).name}, {len(mesh.vertices)} vertices, extents {np.round(mesh.extents * 1e3, 1)} mm")
    return est, boxes


def default_meshes(names, overrides=()):
    meshes = {n: DEPLOY / "config" / "meshes" / f"{n}.obj" for n in names}
    meshes.update({k: Path(v).resolve() for k, v in (m.split("=", 1) for m in overrides)})
    return meshes


_POINTS = {}


def object_points(name):
    """config/meshes/<name>_points.npy (the sampled slots, mesh frame) or None; cached."""
    if name not in _POINTS:
        f = DEPLOY / "config" / "meshes" / f"{name}_points.npy"
        _POINTS[name] = np.load(f).astype(np.float64) if f.exists() else None
    return _POINTS[name]


def draw(bgr, K, names, poses, boxes, text=None, points=True):
    """bgr with each object's posed box (poses: {name: 4x4 or None}), its sampled points (config/meshes/
    <name>_points.npy, if any: filled = on the camera's side of the object's centre, hollow = the far side) and a
    status line."""
    import cv2
    _, Utils = import_fp()
    vis = bgr.copy()
    for k, n in enumerate(names):
        if poses.get(n) is None:
            continue
        to_origin, bbox = boxes[n]
        col = COLOURS[k % len(COLOURS)]
        vis = Utils.draw_posed_3d_box(K, img=vis, ob_in_cam=poses[n] @ np.linalg.inv(to_origin), bbox=bbox,
                                      line_color=col, linewidth=1 if points else 2)
        pts = object_points(n) if points else None
        if pts is not None:
            Pc = pts @ poses[n][:3, :3].T + poses[n][:3, 3]
            centre_z = (poses[n] @ np.append(np.linalg.inv(to_origin)[:3, 3], 1))[2]
            uv = Pc @ K.T
            uv = uv[:, :2] / uv[:, 2:3]
            for (u, v), z in zip(uv, Pc[:, 2]):
                if 0 <= u < vis.shape[1] and 0 <= v < vis.shape[0]:
                    cv2.circle(vis, (int(u), int(v)), 2, col, -1 if z <= centre_z else 1, cv2.LINE_AA)
        p = K @ poses[n][:3, 3]
        org = p[:2] / p[2]
        cv2.putText(vis, n, (int(org[0]) + 6, int(org[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    if text:
        cv2.putText(vis, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)
    return vis


def symmetries(mesh, tol=None, n=20000, seed=0):
    """The rotations that map the mesh onto itself, among the 24 rotations of a cube (90 deg steps), about the
    centre of its bounding box, as 4x4 transforms in the mesh frame (identity first). An untextured cube has all
    24, a rectangular open tray 2 (identity and 180 deg about z). Test: a dense surface sample, rotated, must land
    on the original sample (99 % of the rotated points within `tol` of one, default 3x the sample spacing;
    a wrong rotation leaves whole faces with nothing under them)."""
    import itertools
    import trimesh
    from scipy.spatial import cKDTree
    c = mesh.bounds.mean(axis=0)
    P, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    tree = cKDTree(P)
    if tol is None:
        tol = 3 * float(np.median(tree.query(P, k=2)[0][:, 1]))
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            R[range(3), perm] = signs
            if np.linalg.det(R) < 0:
                continue
            S = np.eye(4)
            S[:3, :3], S[:3, 3] = R, c - R @ c
            if np.percentile(tree.query(P @ R.T + S[:3, 3])[0], 99) < tol:
                out.append(S)
    out.sort(key=lambda S: -np.trace(S[:3, :3]))            # identity first
    return out


def canonical_pose(P_base, syms, prev=None, up_tol=0.05):
    """The symmetric version of a mesh pose (4x4, robot base frame) to keep after a registration: the mesh's z axis
    as close to straight up (+z of the base) as any version allows, and among those (within up_tol of the best) the
    one closest in rotation to `prev` (the pose before a re-registration), else the one closest to P_base itself.
    An untextured cube can register in any of its 24 orientations; this makes its mesh bottom the face it stands on
    and keeps the sampled points (the slots) on the same faces from one registration to the next."""
    cands = [P_base @ S for S in syms]
    up = np.array([C[2, 2] for C in cands])                  # mesh z axis . base z
    near = [C for C, u in zip(cands, up) if u >= up.max() - up_tol]
    ref = (prev if prev is not None else P_base)[:3, :3]
    return min(near, key=lambda C: np.arccos(np.clip((np.trace(ref.T @ C[:3, :3]) - 1) / 2, -1, 1)))


def load_symmetries(names, meshes):
    """{name: [4x4 symmetry transforms]} (see symmetries)."""
    import trimesh
    out = {}
    for n in names:
        out[n] = symmetries(trimesh.load(meshes[n], force="mesh"))
        print(f"  {n}: {len(out[n])} symmetric orientation(s)")
    return out


def scene_T_base_cam(scene):
    """T_base_cam (4x4) of the camera a fp_capture.py scene was recorded with (meta.json), or None."""
    try:
        sys.path.insert(0, str(DEPLOY))
        from deploy import config as cfg
        from deploy.vision.camera_model import load_cameras
        meta = json.loads((Path(scene) / "meta.json").read_text())
        cc = cfg.load()["cameras"]
        cam = load_cameras(cfg.resolve(cc["cam_world_calib"]), cfg.resolve(cc["world_base_calib"]), [meta["camera"]],
                           tuple(meta["size"]))[meta["camera"]]
        return np.asarray(cam.T_base_cam, np.float64)
    except Exception as e:  # noqa: BLE001
        print(f"  ({e!r})")
        return None


def set_tracked_pose(est, P_cam):
    """Make FoundationPose continue tracking from P_cam (4x4 mesh pose in the camera frame)."""
    import torch
    T = torch.as_tensor(P_cam, dtype=torch.float, device="cuda")
    est.pose_last = T @ torch.linalg.inv(est.get_tf_to_centered_mesh())


def jitter(P):
    """Frame-to-frame translation (mm) and rotation (deg) steps of a pose sequence (N x 4 x 4)."""
    dp = 1e3 * np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1)
    R = np.einsum("nji,njk->nik", P[:-1, :3, :3], P[1:, :3, :3])
    da = np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    return dp, da


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene")
    ap.add_argument("--reg-iter", type=int, default=5)
    ap.add_argument("--track-iter", type=int, default=2)
    ap.add_argument("--mesh", nargs="*", default=[], help="name=path.obj overrides")
    ap.add_argument("--show", action="store_true", help="show the tracking in a window as it runs (q stops)")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    scene = Path(args.scene).resolve()
    names = sorted(p.name[len("masks_"):] for p in scene.glob("masks_*") if (p / "000000.png").exists())
    if not names:
        sys.exit(f"no masks_<object>/000000.png in {scene} (was frame 0 segmented? see segment.png)")
    meshes = default_meshes(names, args.mesh)

    import cv2
    import torch
    K = np.loadtxt(scene / "cam_K.txt").reshape(3, 3)
    rgb_files = sorted((scene / "rgb").glob("*.png"))
    print(f"{scene.name}: {len(rgb_files)} frames, objects {names}, GPU {torch.cuda.get_device_name(0)}")
    t = time.perf_counter()
    est, boxes = load_estimators(names, meshes, scene / "fp_debug")
    syms = load_symmetries(names, meshes)
    T_base_cam = scene_T_base_cam(scene)
    if T_base_cam is None:
        print("  no camera -> base transform for this scene: symmetric objects are not made z-up")
    print(f"models loaded in {time.perf_counter() - t:.1f} s")

    def load(i):
        f = rgb_files[i]
        bgr = cv2.imread(str(f))
        depth = cv2.imread(str(scene / "depth" / f.name), -1).astype(np.float64) / 1e3
        depth[depth < 0.001] = 0
        return bgr, depth

    video = None
    if not args.no_video:
        h, w = load(0)[0].shape[:2]
        video = cv2.VideoWriter(str(scene / "track.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))

    poses = {n: [] for n in names}
    t_frame, t_reg = [], {}
    torch.cuda.reset_peak_memory_stats()
    for i in range(len(rgb_files)):
        bgr, depth = load(i)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for n in names:
            if i == 0:
                mask = cv2.imread(str(scene / f"masks_{n}" / "000000.png"), -1) > 0
                p = est[n].register(K=K, rgb=rgb, depth=depth, ob_mask=mask, iteration=args.reg_iter)
                if T_base_cam is not None and len(syms[n]) > 1:
                    p = np.linalg.inv(T_base_cam) @ canonical_pose(T_base_cam @ p, syms[n])
                    set_tracked_pose(est[n], p)
                torch.cuda.synchronize()
                t_reg[n] = time.perf_counter() - t0 - sum(t_reg.values())
                print(f"  {n}: registered in {t_reg[n]:.2f} s, at {np.round(p[:3, 3], 3)} m (camera frame)")
            else:
                p = est[n].track_one(rgb=rgb, depth=depth, K=K, iteration=args.track_iter)
            poses[n].append(np.asarray(p, np.float64).reshape(4, 4))
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if i:
            t_frame.append(dt)
        if video is not None or args.show:
            vis = draw(bgr, K, names, {n: poses[n][-1] for n in names},
                       boxes, f"frame {i}/{len(rgb_files) - 1}  {1e3 * dt:.0f} ms" if i else "frame 0: registered")
            if video is not None:
                video.write(vis)
            if args.show:
                cv2.imshow("fp_scene", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print(f"stopped at frame {i}")
                    break
    if video is not None:
        video.release()
    if args.show:
        cv2.destroyAllWindows()

    ms = 1e3 * np.array(t_frame[5:] or t_frame)
    res = {"frames": len(poses[names[0]]), "objects": names, "register_s": t_reg, "track_iter": args.track_iter,
           "track_ms_all_objects": {"median": float(np.median(ms)), "p90": float(np.percentile(ms, 90))} if len(ms) else None,
           "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30, "jitter": {}}
    if len(ms):
        print(f"tracking {len(names)} object(s): median {np.median(ms):.1f} ms/frame ({1e3 / np.median(ms):.1f} Hz), "
              f"p90 {np.percentile(ms, 90):.1f} ms; peak VRAM {res['peak_vram_gib']:.2f} GiB")
    for n in names:
        P = np.stack(poses[n])
        np.save(scene / f"poses_{n}.npy", P)
        if len(P) < 2:
            continue
        dp, da = jitter(P)
        drift = 1e3 * np.linalg.norm(P[-1, :3, 3] - P[0, :3, 3])
        res["jitter"][n] = {"step_mm_median": float(np.median(dp)), "step_mm_p95": float(np.percentile(dp, 95)),
                            "step_deg_median": float(np.median(da)), "step_deg_p95": float(np.percentile(da, 95)),
                            "first_to_last_mm": float(drift)}
        print(f"  {n}: frame-to-frame step median {np.median(dp):.2f} mm / {np.median(da):.2f} deg, "
              f"p95 {np.percentile(dp, 95):.2f} mm / {np.percentile(da, 95):.2f} deg; first->last {drift:.1f} mm")
    (scene / "fp_scene.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {'track.mp4, ' if video is not None else ''}poses_*.npy, fp_scene.json in {scene}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

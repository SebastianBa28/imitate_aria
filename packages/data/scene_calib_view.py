#!/usr/bin/env python3
"""
Visual check of a scene_calib.py calibration: every camera's sensor depth fused in the table frame.

    uv run python packages/data/scene_calib_view.py raw_data/scene/calib_screen_nov29 [--frame 0] [--ply]

Uses one frame of the calibration clip (default 0: board flat on the table). Writes into the clip folder:

    calib_3d.png       3D views of the fused clouds (coloured by camera) with the camera frusta, the board
                       outline and the world axes: raw depth, depth / per-camera bias, side view (table
                       edge-on); and a histogram of point heights near the board (table should be at z = 0)
    cross_reproj.jpg   each camera's image with the other camera's depth points drawn on it (coloured by height)
    calib_fused_{bycam,rgb}.ply   with --ply: the raw fused cloud for an interactive viewer

Depth bias: OAK stereo depth reads a few % far. "Corrected" views use the camera's depth_correction from
cam_world_calib.json (scene_calib.py, fitted on the board corners) when present, else the ratio sensor depth / calibrated
depth measured on the table plane (world z = 0) away from the board, divided out. The table ratio is printed
for the raw and the corrected depth (corrected ~1.000 = the stored correction also fits the table). A bias explains a per-camera table offset below
z = 0 in the raw view; an offset left after correction, or clouds that do not overlap, is calibration error.
Also printed: nearest-neighbour distance and residual ICP shift between the first two cameras' clouds.
"""
import argparse
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aina.geometry import inv, transform
from aina.scene_io import SceneRecording, correct_depth, load_calib
import scene_calib as sc

PALETTE = [(0.12, 0.47, 0.71), (1.0, 0.5, 0.05), (0.17, 0.63, 0.17), (0.84, 0.15, 0.16)]


def table_bias(cam, P, T_world_cam, board_c, board_r):
    """Median sensor depth / depth where the pixel ray meets world z = 0, on table pixels away from the board."""
    W, H = cam.size
    us, vs = np.meshgrid(np.arange(20, W - 20, 8), np.arange(20, H - 20, 8))
    z = P[vs, us, 2].ravel()
    n = cam.rays()[vs, us].reshape(-1, 2)
    d = np.c_[n, np.ones(len(n))] @ T_world_cam[:3, :3].T
    o = T_world_cam[:3, 3]
    s = -o[2] / d[:, 2]                                   # z_cam of the table point (rays have unit z)
    Pt = o + s[:, None] * d
    ok = np.isfinite(z) & (s > 0.2) & (s < 2.5) & (np.linalg.norm(Pt[:, :2] - board_c, axis=1) > board_r)
    r = z[ok] / s[ok]
    r = r[np.abs(r - 1) < 0.25]                           # drop floor, walls, people
    return float(np.median(r)) if len(r) > 100 else 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip", help="calibration clip folder with cam_world_calib.json (scene_calib.py)")
    ap.add_argument("--frame", type=int, default=0, help="frame of the clip to use (default 0, board flat)")
    ap.add_argument("--out", default=None, help="output folder (default: the clip folder)")
    ap.add_argument("--ply", action="store_true", help="also write the fused clouds as .ply (~17 MB each)")
    args = ap.parse_args()
    out = args.out or args.clip
    os.makedirs(out, exist_ok=True)

    rec = SceneRecording(args.clip)
    cal = load_calib(args.clip, with_base=False)
    spec = cal["board"]
    cam_ids = [c for c in rec.cams if c in cal["cameras"]]
    col = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(cam_ids)}
    sx, sy, sq = spec["squares_x"], spec["squares_y"], spec["square_mm"] / 1000
    T_flat = sc.t_world_board(spec)
    outline = transform(T_flat, np.array([[0, 0, 0], [sx, 0, 0], [sx, sy, 0], [0, sy, 0], [0, 0, 0]]) * sq - [sq, sq, 0])
    board_c = outline[:4, :2].mean(0)
    board_r = np.linalg.norm(outline[0, :2] - outline[2, :2]) / 2 + 0.1   # board half-diagonal + 10 cm
    lo, hi = board_c - 0.6, board_c + 0.6

    raw, clouds, cclouds, bias, corr_txt = {}, {}, {}, {}, {}
    for c in cam_ids:
        cam, T = rec.cams[c], cal["cameras"][c]["T_world_cam"]
        P = cam.depth_to_points(next(cam.depths([args.frame])), z_range=(0.2, 2.5))
        rgb = cam.color(args.frame)
        bias[c] = table_bias(cam, P, T, board_c, board_r)
        corr = cal["cameras"][c].get("depth_correction")
        if corr:
            Pc = P * (correct_depth(P[..., 2], corr) / P[..., 2])[..., None]
            corr_txt[c] = f"{c} stored fit"
            print(f"{c}: table depth ratio raw {bias[c]:.3f}, with the stored correction "
                  f"{table_bias(cam, Pc, T, board_c, board_r):.3f}")
        else:
            Pc = P / bias[c]
            corr_txt[c] = f"{c} /{bias[c]:.3f}"
        raw[c] = (P, rgb, Pc)
        ok = np.isfinite(P).all(-1)
        ok[::2] = False
        ok[:, ::2] = False                                   # subsample 4x
        for dst, Q in ((clouds, P), (cclouds, Pc)):
            Pw = transform(T, Q[ok])
            keep = (np.abs(Pw[:, :2] - board_c) < 1.2).all(1) & (Pw[:, 2] > -0.3) & (Pw[:, 2] < 0.8)
            dst[c] = (Pw[keep], rgb[ok][keep] / 255.0)
    print("depth bias (sensor / calibrated, on the table): " + ", ".join(f"{c} {b:.3f}" for c, b in bias.items()))

    fig = plt.figure(figsize=(18, 12))
    rng = np.random.default_rng(0)

    def frustum(ax, c, s=0.12):
        T, cam = cal["cameras"][c]["T_world_cam"], rec.cams[c]
        W, H = cam.size
        px = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
        pw = transform(T, np.c_[(px - cam.K[:2, 2]) / [cam.K[0, 0], cam.K[1, 1]], np.ones(4)] * s)
        o = T[:3, 3]
        for p in pw:
            ax.plot(*zip(o, p), color=col[c], lw=1.5)
        ax.plot(*np.r_[pw, pw[:1]].T, color=col[c], lw=1.5)
        ax.text(*o + [0, 0, 0.05], c, color=col[c], fontsize=10, weight="bold")

    def cloud_panel(pos, cl, title, view):
        ax = fig.add_subplot(2, 2, pos, projection="3d")
        for c, (P, _) in cl.items():
            i = rng.choice(len(P), min(len(P), 25000), replace=False)
            ax.scatter(*P[i].T, s=0.3, c=[col[c]], alpha=0.5)
            frustum(ax, c)
        ax.plot(*outline.T, color="k", lw=2)
        for a, cc in zip(np.eye(3) * 0.15, "rgb"):
            ax.plot(*zip([0, 0, 0], a), color=cc, lw=3)
        ax.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)", title=title)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(-0.2, 0.7)
        ax.set_box_aspect((1.2, 1.2, 0.9))
        ax.view_init(*view)

    cloud_panel(1, clouds, "raw sensor depth, coloured by camera", (25, -60))
    cloud_panel(2, cclouds, "corrected depth (" + ", ".join(corr_txt.values()) + ")", (25, -60))
    cloud_panel(3, cclouds, "corrected, side view along y (table edge-on)", (0, -90))

    ax = fig.add_subplot(2, 2, 4)
    bins = np.arange(-100, 102, 2)
    for cl, ls, tag in ((clouds, "-", "raw"), (cclouds, "--", "corrected")):
        for c, (P, _) in cl.items():
            m = (np.abs(P[:, :2] - board_c) < 0.5).all(1) & (np.abs(P[:, 2]) < 0.1)
            h, _ = np.histogram(P[m, 2] * 1000, bins)
            ax.hist(P[m, 2] * 1000, bins=bins, histtype="step", lw=2, ls=ls, color=col[c],
                    label=f"{c} {tag}: mode {bins[h.argmax()] + 1:.0f} mm")
    ax.axvline(0, color="k", ls="--", label="table (z = 0)")
    ax.axvline(spec.get("z_mm", 0), color="gray", ls=":", label="board surface")
    ax.set(xlabel="height of depth points above the table (mm)", ylabel="points",
           title="points within 0.5 m of the board centre")
    ax.legend(fontsize=9)
    fig.suptitle(f"{rec.name} frame {args.frame}: calibration check (black = board outline, axes = world/table frame)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "calib_3d.png"), dpi=110)

    if len(cam_ids) >= 2:
        import open3d as o3d
        a, b = cam_ids[:2]
        for tag, cl in (("raw", clouds), ("corrected", cclouds)):
            pc = {}
            for c in (a, b):
                P = cl[c][0]
                m = (np.abs(P[:, :2] - board_c) < 0.4).all(1) & (P[:, 2] > -0.1) & (P[:, 2] < 0.3)
                pc[c] = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[m]))
            d = np.asarray(pc[b].compute_point_cloud_distance(pc[a])) * 1000
            reg = o3d.pipelines.registration.registration_icp(
                pc[b], pc[a], 0.03, np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPoint())
            R = reg.transformation[:3, :3]
            print(f"{tag}: {b}->{a} nearest-point distance median {np.median(d):.1f} mm, p90 {np.percentile(d, 90):.1f} mm;"
                  f" residual ICP shift {np.round(reg.transformation[:3, 3] * 1000, 1).tolist()} mm, "
                  f"{np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))):.2f} deg")

        tiles = []
        for c_img, c_pts in ((a, b), (b, a)):
            img = cv2.cvtColor(raw[c_img][1], cv2.COLOR_RGB2BGR)
            P = raw[c_pts][2]
            ok = np.isfinite(P).all(-1)
            ok[np.arange(ok.shape[0]) % 3 != 0] = False
            ok[:, np.arange(ok.shape[1]) % 3 != 0] = False
            Pw = transform(cal["cameras"][c_pts]["T_world_cam"], P[ok])
            Pw = Pw[(np.abs(Pw[:, :2] - board_c) < 1.0).all(1) & (Pw[:, 2] > -0.05) & (Pw[:, 2] < 0.5)]
            uv = rec.cams[c_img].project(transform(inv(cal["cameras"][c_img]["T_world_cam"]), Pw))
            cc = cv2.applyColorMap(np.clip(Pw[:, 2] / 0.3 * 255, 0, 255).astype(np.uint8).reshape(-1, 1),
                                   cv2.COLORMAP_TURBO).reshape(-1, 3)
            W, H = rec.cams[c_img].size
            for (u, v), k in zip(uv, cc):
                if np.isfinite(u) and 0 <= u < W and 0 <= v < H:
                    cv2.circle(img, (int(u), int(v)), 1, tuple(int(x) for x in k), -1)
            cv2.putText(img, f"{c_img} image + {c_pts} depth points (bias-corrected), colour = height 0..30 cm",
                        (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
            tiles.append(cv2.resize(img, (960, 540)))
        cv2.imwrite(os.path.join(out, "cross_reproj.jpg"), np.hstack(tiles))

    if args.ply:
        import open3d as o3d
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(np.concatenate([P for P, _ in clouds.values()]))
        pc.colors = o3d.utility.Vector3dVector(np.concatenate([np.tile(col[c], (len(P), 1)) for c, (P, _) in clouds.items()]))
        o3d.io.write_point_cloud(os.path.join(out, "calib_fused_bycam.ply"), pc)
        pc.colors = o3d.utility.Vector3dVector(np.concatenate([rgb for _, rgb in clouds.values()]))
        o3d.io.write_point_cloud(os.path.join(out, "calib_fused_rgb.ply"), pc)
    print(f"wrote calib_3d.png{', cross_reproj.jpg' if len(cam_ids) >= 2 else ''}{', .ply' if args.ply else ''} into {out}")


if __name__ == "__main__":
    main()

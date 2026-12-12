"""Touch snapshots: the index pad's real gap to the table, measured in each camera's depth image (no hand-eye).

For every captures_touch/<test>_<k>.npz (taken 1.5 s into the 2 s press) and each camera:
  1. the sim's kinematics at the snapshot's measured arm + hand joints give the index fingertip's mesh vertices in the
     base frame; through the calibration (T_base_world @ T_world_cam) they land near the fingertip in the image (the
     hand-eye error, ~8 mm, only moves this region of interest)
  2. the table plane is fitted (RANSAC + least squares) to the depth points 5-15 cm around the fingertip, in the camera
     frame; the robot's points are excluded by the RANSAC (they are above the table)
  3. the fingertip's points (depth points within 2.5 cm of the predicted pad, above the plane) give the gap: the
     lowest robust height (5th percentile) of the fingertip points above the fitted plane = an upper bound of the pad's
     gap (the pad's very bottom may be hidden), in mm
  4. the plane is also put in the table (world) frame through T_world_cam (board calibration, not the hand-eye): its
     height at the spot vs the calibrated table there

    cd packages/deploy
    env IMITATE_DEPLOY_CONFIG=config/s2r/station.yaml IMITATE_DEPLOY_OVERRIDES=config/sim_s2r.yaml \\
        uv run --no-project --with mujoco --with numpy --with pyyaml --with scipy --with opencv-python-headless \\
        python ../sim/sim2real/touch_depth.py ../sim/sim2real/logs/dec12/captures_touch [--crops DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / p) for p in ("common", "deploy", "sim")] + [str(HERE), str(HERE / "station")]

from compare import PadKinematics  # noqa: E402
from deploy.vision.camera_model import CameraModel  # noqa: E402


def fit_plane_ransac(P, iters=400, tol=0.003, seed=0):
    """(N,3) -> (n, d) with n.p + d = 0, n pointing towards the camera (n.z < 0 in the camera frame), inlier mask."""
    rng = np.random.default_rng(seed)
    best, best_in = None, None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs(P @ n - a @ n) < tol
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = n, inl
    Q = P[best_in]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c, full_matrices=False)[2][-1]
    if n[2] > 0:
        n = -n
    inl = np.abs((P - c) @ n) < tol
    return n, -n @ c, inl


def measure(cam, depth, pad_base, tip_base):
    P = cam.depth_to_points(depth).reshape(-1, 3)
    ok = np.isfinite(P).all(1)
    P = P[ok]
    pad_c = cam.from_base(pad_base[None])[0]
    # region in a frame tied to the table: distances in the plane ~ distances in 3D (the finger is ~cm above it)
    dist = np.linalg.norm(P - pad_c, axis=1)
    ring = P[(dist > 0.05) & (dist < 0.15)]
    if len(ring) < 500:
        return None
    n, d, _ = fit_plane_ransac(ring)
    h = P @ n + d                                     # height above the plane (m), towards the camera
    resid = np.abs(h[(dist > 0.05) & (dist < 0.15)])
    resid = resid[resid < 0.003]
    near = (dist < 0.025)
    finger = near & (h > 0.0015)
    plane_near = near & (np.abs(h) <= 0.0015)
    out = {"n_ring": int(len(ring)), "plane_rms_mm": float(np.sqrt(np.mean(resid ** 2)) * 1e3),
           "n_tip": int(finger.sum()), "n_table_near": int(plane_near.sum())}
    if finger.sum() >= 20:
        out["gap_p5_mm"] = float(np.percentile(h[finger], 5) * 1e3)
        out["gap_p50_mm"] = float(np.median(h[finger]) * 1e3)
    # the model's pad (via the hand-eye) above this plane: compare with the measured gap -> hand-eye + arm model error
    out["model_pad_above_plane_mm"] = float((pad_c @ n + d) * 1e3)
    out["_plane"] = (n, d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("captures")
    ap.add_argument("--crops", help="write colour crops around the fingertip (with the predicted pad) here")
    a = ap.parse_args()
    kin = PadKinematics()
    cdir = HERE.parents[1] / "deploy" / "config" / "s2r"              # the station's calibration (sync_station.py)
    cw = json.loads((cdir / "cam_world_calib.json").read_text())
    wb = json.loads((cdir / "world_base_calib.json").read_text())
    calib = {**cw, "T_base_world": wb["T_base_world"]}
    T_base_world = np.asarray(wb["T_base_world"])
    plan = np.load(HERE / "plans" / "touch.npz")
    spots = json.loads(str(plan["notes"]))["touch_spots"]
    rows = []
    for f in sorted(Path(a.captures).glob("*.npz")):
        D = dict(np.load(f, allow_pickle=False))
        meta = json.loads(str(D["meta"]))
        trial = int(meta["trial"])
        sp = spots[[s["trial"] for s in spots].index(trial)]
        m, d = kin.st.m, kin.d
        z_pad = kin.pad_z(D["arm_q"], D["hand_q"])        # sets d at these joints
        V = []
        for g in kin.geoms:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            V.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
        V = np.concatenate(V)
        pad = V[np.argmin(V[:, 2])]
        tip = V.mean(0)
        res = {"spot": trial + 1, "xy": sp["spot"], "model_pad_vs_calib_table_mm": (z_pad - sp["table_z"]) * 1e3}
        for name in ("oak", "oak_1"):
            if f"{name}_depth" not in D:
                continue
            cam = CameraModel.from_calib(name, calib, size=tuple(D[f"{name}_size"]))
            r = measure(cam, D[f"{name}_depth"], pad, tip)
            if r is None:
                res[name] = None
                continue
            n, dd = r.pop("_plane")
            # the fitted plane in the table frame (world): z of the plane at the spot's world xy
            T_world_cam = np.asarray(cw["cameras"][name]["T_world_cam"])
            nw = T_world_cam[:3, :3] @ n
            pw = T_world_cam[:3, :3] @ (-dd * n) + T_world_cam[:3, 3]           # a point on the plane, world
            spot_w = np.linalg.inv(T_base_world) @ np.r_[sp["spot"], sp["table_z"], 1.0]
            z_w = pw[2] - (nw[0] * (spot_w[0] - pw[0]) + nw[1] * (spot_w[1] - pw[1])) / nw[2]
            r["plane_vs_calib_table_mm"] = float((z_w - spot_w[2]) * 1e3)
            r["plane_tilt_deg"] = float(np.degrees(np.arccos(abs(nw[2]))))
            res[name] = r
            if a.crops:
                import cv2
                out = Path(a.crops)
                out.mkdir(parents=True, exist_ok=True)
                uv = cam.project(cam.from_base(pad[None]))[0]
                img = D[f"{name}_color"][..., ::-1].copy()
                u, v = int(round(uv[0])), int(round(uv[1]))
                cv2.circle(img, (u, v), 4, (0, 0, 255), 1)
                y0, x0 = max(v - 120, 0), max(u - 160, 0)
                crop = img[y0:v + 120, x0:u + 160]
                cv2.imwrite(str(out / f"spot{trial + 1}_{name}.png"), cv2.resize(crop, None, fx=1.5, fy=1.5))
        rows.append(res)
    print("spot  model pad vs calib table | per camera: measured gap p5/p50 (n pts), model pad above fitted plane, "
          "fitted plane vs calib table, plane rms")
    for r in rows:
        s = f"{r['spot']} {r['xy']}  model {r['model_pad_vs_calib_table_mm']:+5.1f} |"
        for name in ("oak", "oak_1"):
            c = r.get(name)
            if not c:
                s += f" {name}: -- |"
                continue
            g = f"{c['gap_p5_mm']:4.1f}/{c['gap_p50_mm']:4.1f} ({c['n_tip']})" if "gap_p5_mm" in c else f"no tip ({c['n_tip']})"
            s += (f" {name}: gap {g}, model {c['model_pad_above_plane_mm']:+5.1f}, plane {c['plane_vs_calib_table_mm']:+5.1f}"
                  f" tilt {c['plane_tilt_deg']:.2f} rms {c['plane_rms_mm']:.1f} |")
        print(s)
    summary = anchor_gaps(rows, Path(a.captures).parent / "touch_observed.json")
    out = Path(a.captures).parent / "touch_depth.json"
    out.write_text(json.dumps({"spots": rows, "fit": summary}, indent=1, default=float))
    print(f"-> {out}")


def anchor_gaps(rows, observed_path):
    """The real gaps, anchored on the spots that touched (touch_observed.json).

    The direct estimate (gap_p5) sits at the depth noise floor (~1.5 mm everywhere): useless. Instead, per spot, the
    model pad's height above the fitted plane (camera frame, both cameras averaged) = real gap - c, with c the same at
    every spot (the hand-eye + hand-model error, a rigid offset). The touched spots have gap 0 -> c -> every real gap.
    Then the real table vs the calibrated plane in the base frame = (model pad vs calibrated table) - real gap."""
    if not observed_path.exists():
        return None
    touched = np.array(json.loads(observed_path.read_text())["touched"], bool)
    ok = [r for r in rows if r.get("oak") and r.get("oak_1")]
    m = np.array([np.mean([r[c]["model_pad_above_plane_mm"] for c in ("oak", "oak_1")]) for r in ok])
    t = np.array([touched[r["spot"] - 1] for r in ok])
    c = float(m[t].mean())
    gap = m - c
    base = np.array([r["model_pad_vs_calib_table_mm"] for r in ok])
    table = base - gap
    xy = np.array([r["xy"] for r in ok])
    A = np.c_[np.ones(len(ok)), xy]
    p = np.linalg.lstsq(A, table, rcond=None)[0]
    print(f"model pad below the real pad (camera frame, from the touched spots): {-c:.1f} mm")
    for r, g, tb in zip(ok, gap, table):
        print(f"spot {r['spot']} {r['xy']}: real gap {g:+5.1f} mm, real table vs calibrated (base) {tb:+5.1f} mm")
    print(f"table offset {table.mean():+.1f} mm (rms {table.std():.1f}); with tilt: {p[0]:+.1f} {p[1]:+.1f}*x "
          f"{p[2]:+.1f}*y mm (rms {np.sqrt(np.mean((table - A @ p) ** 2)):.1f})")
    return {"chain_offset_mm": -c, "real_gap_mm": gap.tolist(), "table_vs_calib_mm": table.tolist(),
            "table_offset_mm": float(table.mean()), "table_offset_rms_mm": float(table.std()),
            "plane_mm_a_bx_cy": p.tolist()}


if __name__ == "__main__":
    main()

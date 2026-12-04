#!/usr/bin/env python3
"""
Hand-eye calibration of the in-scene setup: robot base <- table (world) frame, T_base_world, from hand-eye
capture sessions (record_cams handeye mode: a marker plate on the flange, the robot still at each pose,
the end-effector pose from ROS + a few frames per camera).

    uv run python packages/data/scene_handeye.py raw_data/scene/handeye_nov29_1 raw_data/scene/handeye_nov29_2
        [--calib raw_data/scene/calib_screen_nov29] [--tag-mm 80] [--dry-run]

Every session must be from the same camera setup as the calibration clip (the cameras' T_world_cam from
scene_calib.py put every tag observation into the table frame), so sessions seen by different cameras can be
solved together. Unknowns: X = T_base_world and Y = T_ee_tag (one per session with --mount-per-session, if
the plate was re-mounted in between). Per observation (pose i, camera c):

    T_base_ee[i] @ Y = X @ T_world_cam[c] @ T_cam_tag[i, c]

Initial guess: cv2.calibrateRobotWorldHandEye on (T_base_ee, T_world_tag) per pose; then one least-squares
fit of the tag-corner reprojection error over all observations (Huber loss). Reported per pose: reprojection
RMS (px) and the gap between the tag pose seen by the camera and the one predicted from the robot (mm, deg).

Scale check: the robot's motions are metric, so the fit is repeated with a free scale factor s on the camera
translations (T_world_cam). s far from 1 means the calibration board's square size was off: rerun
scene_calib.py with --square-mm <square * s> (needs a known tag size: measure the printed tag, --tag-mm).

Writes world_base_calib.json next to the calibration's cam_world_calib.json: T_base_world (4x4, table -> robot
base, metres), a "handeye" block (T_ee_tag, residuals, scale check, sessions) and the sha256 of the camera-world
file it was solved against. Re-running scene_calib.py changes that file, and the old world_base_calib.json is
then refused when loaded: run this again after it.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from aina.geometry import inv
from aina.scene_io import calib_file, file_sha256, find_calib, load_calib, world_base_file

MIN_FRAMES = 3          # of the frames_per_pose frames, the tag must be found in at least this many


def rt_to_T(rvec, tvec):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3))[0]
    T[:3, 3] = np.asarray(tvec, np.float64).reshape(3)
    return T


def T_to_rt(T):
    return cv2.Rodrigues(T[:3, :3])[0].reshape(3), T[:3, 3].copy()


def pose_to_T(position, quat_xyzw):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    T[:3, 3] = position
    return T


def tag_object_points(size_m):
    """Tag corners in the tag frame (z out of the tag), in OpenCV's detection order TL, TR, BR, BL."""
    h = size_m / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)


def rot_deg(T):
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(T[:3, :3])[0])))


# ----------------------------------------------------------------------------- detection
class CamModel:
    def __init__(self, K, dist):
        self.K, self.dist = np.asarray(K, np.float64), np.asarray(dist, np.float64)


def detect_session(folder, cams, dictionary, tag_id, obj):
    """-> (session info, list of observations dicts: session, pose index, cam, uv (4,2) median corners,
    T_cam_tag, T_base_ee, n frames)."""
    with open(os.path.join(folder, "session.json")) as f:
        session = json.load(f)
    with open(os.path.join(folder, "poses.json")) as f:
        poses = json.load(f)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), params)
    name = os.path.basename(os.path.normpath(folder))
    obs = []
    for p in poses:
        T_base_ee = pose_to_T(p["ee"]["position"], p["ee"]["quat_xyzw"])
        for c, info in p["cams"].items():
            if c not in cams:
                continue
            found = []
            for fn in info["files"]:
                img = cv2.imread(os.path.join(folder, c, "color", fn), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                corners, ids, _ = det.detectMarkers(img)
                if ids is not None and tag_id in ids.ravel():
                    found.append(corners[list(ids.ravel()).index(tag_id)].reshape(4, 2))
            if len(found) < MIN_FRAMES:
                continue
            uv = np.median(np.stack(found), 0).astype(np.float64)
            K, dist = cams[c].K, cams[c].dist
            ok, rvec, tvec = cv2.solvePnP(obj, uv, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            rvec, tvec = cv2.solvePnPRefineLM(obj, uv, K, dist, rvec, tvec)
            obs.append({"session": name, "pose": int(p["index"]), "cam": c, "uv": uv,
                        "T_cam_tag": rt_to_T(rvec, tvec), "T_base_ee": T_base_ee, "n_frames": len(found),
                        "spread_mm": p["ee"].get("spread_mm")})
    return session, poses, obs


# ----------------------------------------------------------------------------- solver
def initial_guess(obs, T_world_cam):
    """cv2.calibrateRobotWorldHandEye. Its equation cTw @ wTb = cTg @ gTb, with its 'camera' = our tag
    (rigid on the flange), 'world' = our table frame, 'gripper' = our end effector."""
    R_tw, t_tw, R_eb, t_eb = [], [], [], []
    for o in obs:
        T_tag_world = inv(T_world_cam[o["cam"]] @ o["T_cam_tag"])
        T_ee_base = inv(o["T_base_ee"])
        R_tw.append(T_tag_world[:3, :3]); t_tw.append(T_tag_world[:3, 3:].copy())
        R_eb.append(T_ee_base[:3, :3]); t_eb.append(T_ee_base[:3, 3:].copy())
    R_wb, t_wb, R_te, t_te = cv2.calibrateRobotWorldHandEye(R_tw, t_tw, R_eb, t_eb,
                                                            method=cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH)
    T_world_base = np.eye(4); T_world_base[:3, :3] = R_wb; T_world_base[:3, 3] = t_wb.ravel()
    T_tag_ee = np.eye(4); T_tag_ee[:3, :3] = R_te; T_tag_ee[:3, 3] = t_te.ravel()
    return inv(T_world_base), inv(T_tag_ee)


def refine(obs, cams, T_world_cam, X0, Y0, obj, mounts, fit_scale=False):
    """Least squares on the tag-corner reprojection. mounts: list of mount keys (one Y each), obs[i]['mount'].
    Returns X, {mount: Y}, s, per-observation residuals (4,2)."""
    mi = {m: i for i, m in enumerate(mounts)}

    def unpack(x):
        X = rt_to_T(x[0:3], x[3:6])
        Ys = {m: rt_to_T(x[6 + 6 * i:9 + 6 * i], x[9 + 6 * i:12 + 6 * i]) for m, i in mi.items()}
        s = float(np.exp(x[-1])) if fit_scale else 1.0
        return X, Ys, s

    def predict(x):
        X, Ys, s = unpack(x)
        X_inv = inv(X)
        out = []
        for o in obs:
            T_wc = T_world_cam[o["cam"]].copy()
            T_wc[:3, 3] *= s
            T_cam_tag = inv(T_wc) @ X_inv @ o["T_base_ee"] @ Ys[o["mount"]]
            rvec, tvec = T_to_rt(T_cam_tag)
            proj, _ = cv2.projectPoints(obj, rvec, tvec, cams[o["cam"]].K, cams[o["cam"]].dist)
            out.append(proj.reshape(4, 2) - o["uv"])
        return out

    x0 = list(np.r_[T_to_rt(X0)])
    for m in mounts:
        x0 += list(np.r_[T_to_rt(Y0[m] if isinstance(Y0, dict) else Y0)])
    if fit_scale:
        x0.append(0.0)
    sol = least_squares(lambda x: np.concatenate(predict(x)).ravel(), np.array(x0), loss="huber", f_scale=2.0,
                        x_scale="jac", max_nfev=500)
    X, Ys, s = unpack(sol.x)
    return X, Ys, s, predict(sol.x)


def report(obs, T_world_cam, X, Ys, res):
    """Per observation: reprojection RMS px, and tag pose from the camera vs from the robot chain."""
    rows = []
    X_inv = inv(X)
    for o, r in zip(obs, res):
        T_cam = T_world_cam[o["cam"]] @ o["T_cam_tag"]
        T_rob = X_inv @ o["T_base_ee"] @ Ys[o["mount"]]
        d = inv(T_rob) @ T_cam
        rows.append({"session": o["session"], "pose": o["pose"], "cam": o["cam"],
                     "rms_px": round(float(np.sqrt(np.mean(np.sum(r ** 2, 1)))), 2),
                     "pos_mm": round(float(np.linalg.norm(T_cam[:3, 3] - T_rob[:3, 3]) * 1000), 1),
                     "rot_deg": round(rot_deg(d), 2)})
    return rows


def summary(rows):
    a = lambda k: np.array([r[k] for r in rows])
    return {"n": len(rows), "rms_px": round(float(np.sqrt(np.mean(a("rms_px") ** 2))), 2),
            "pos_mm_median": round(float(np.median(a("pos_mm"))), 1), "pos_mm_max": round(float(a("pos_mm").max()), 1),
            "rot_deg_median": round(float(np.median(a("rot_deg"))), 2), "rot_deg_max": round(float(a("rot_deg").max()), 2)}


def solve(obs, cams, T_world_cam, obj, mounts, fit_scale=False):
    X0, Y0 = initial_guess(obs, T_world_cam)
    X, Ys, s, res = refine(obs, cams, T_world_cam, X0, {m: Y0 for m in mounts}, obj, mounts, fit_scale)
    return X, Ys, s, res


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+", help="hand-eye capture folders (session.json + poses.json)")
    ap.add_argument("--calib", default=None,
                    help="calibration clip folder or its cam_world_calib.json (default: the same day's calibration clip)")
    ap.add_argument("--tag-mm", type=float, default=None,
                    help="printed tag size, black square edge (default: from the session note, else 80)")
    ap.add_argument("--tag-id", type=int, default=0)
    ap.add_argument("--dictionary", default="DICT_APRILTAG_36h11")
    ap.add_argument("--mount-per-session", action="store_true",
                    help="solve one flange->tag transform per session (plate re-mounted in between)")
    ap.add_argument("--max-pos-mm", type=float, default=15.0,
                    help="drop observations whose camera/robot tag position gap exceeds this after a first fit, "
                         "then refit (default 15)")
    ap.add_argument("--dry-run", action="store_true", help="do not write world_base_calib.json")
    args = ap.parse_args()

    calib_path = calib_file(args.calib) if args.calib else find_calib(args.sessions[0])
    if calib_path is None:
        sys.exit("no calibration found (a solved calib* clip of the same day next to the sessions): pass --calib")
    calib = load_calib(calib_path, with_base=False)
    cams = {c: CamModel(v["K"], v["dist"]) for c, v in calib["cameras"].items()}
    T_world_cam = {c: v["T_world_cam"] for c, v in calib["cameras"].items()}
    print(f"calibration: {calib_path}")

    obs, sessions, frame_ids = [], [], set()
    tag_mm = args.tag_mm
    for folder in args.sessions:
        with open(os.path.join(folder, "session.json")) as f:
            sess = json.load(f)
        if tag_mm is None:
            import re
            m = re.search(r"(\d+(?:\.\d+)?)\s*mm", sess.get("note", ""))
            tag_mm = float(m.group(1)) if m else 80.0
        for c, serial in sess.get("serials", {}).items():
            cal_serial = calib["cameras"].get(c, {}).get("serial")
            if cal_serial and cal_serial != serial:
                sys.exit(f"{folder}: camera {c} is serial {serial}, the calibration's {c} is {cal_serial}")
        sessions.append(folder)
    obj = tag_object_points(tag_mm / 1000.0)
    print(f"tag: {args.dictionary} id {args.tag_id}, {tag_mm} mm")
    for folder in args.sessions:
        sess, poses, o = detect_session(folder, cams, args.dictionary, args.tag_id, obj)
        frame_ids |= {p["ee"].get("frame_id") for p in poses}
        name = os.path.basename(os.path.normpath(folder))
        for x in o:
            x["mount"] = name if args.mount_per_session else "shared"
        per_cam = {c: sum(1 for x in o if x["cam"] == c) for c in cams}
        print(f"  {name}: {len(poses)} poses, tag found {per_cam}")
        obs += o
    mounts = sorted({o["mount"] for o in obs})
    if len({(o["session"], o["pose"]) for o in obs}) < 6:
        sys.exit(f"only {len(obs)} observations: need at least 6 poses with the tag visible")

    X, Ys, _, res = solve(obs, cams, T_world_cam, obj, mounts)
    rows = report(obs, T_world_cam, X, Ys, res)
    bad = [i for i, r in enumerate(rows) if r["pos_mm"] > args.max_pos_mm]
    if bad and len(obs) - len(bad) >= 6:
        print(f"  dropping {len(bad)} outlier observations (> {args.max_pos_mm} mm): "
              + ", ".join(f"{rows[i]['session']}#{rows[i]['pose']}/{rows[i]['cam']} {rows[i]['pos_mm']} mm" for i in bad))
        obs = [o for i, o in enumerate(obs) if i not in bad]
        X, Ys, _, res = solve(obs, cams, T_world_cam, obj, mounts)
        rows = report(obs, T_world_cam, X, Ys, res)

    print("\n  session          pose cam    rms px   pos mm  rot deg")
    for r in rows:
        print(f"  {r['session']:<16} {r['pose']:>4} {r['cam']:<6} {r['rms_px']:>6.2f} {r['pos_mm']:>8.1f} {r['rot_deg']:>8.2f}")
    summ = summary(rows)
    by_session = {s: summary([r for r in rows if r["session"] == s]) for s in sorted({r["session"] for r in rows})}
    print(f"\n  all: {summ}")
    for s, v in by_session.items():
        print(f"  {s}: {v}")

    # scale check: free scale on the camera translations
    Xs, Yss, s, res_s = solve(obs, cams, T_world_cam, obj, mounts, fit_scale=True)
    rows_s = report(obs, {c: np.r_[np.c_[T[:3, :3], T[:3, 3:] * s], [[0, 0, 0, 1]]] for c, T in T_world_cam.items()},
                    Xs, Yss, res_s)
    summ_s = summary(rows_s)
    sq = calib["board"]["square_mm"]
    print(f"\n  scale check (free scale on the camera calibration): s = {s:.4f} -> board square {sq * s:.2f} mm "
          f"instead of {sq} mm; residuals {summ_s} (fixed scale: {summ})")
    print("  (s depends on --tag-mm too: only trust it with a measured tag size)")
    if len({o["cam"] for o in obs}) < 2:
        print("  NOTE: the tag was seen by one camera only: s is not observable (X absorbs it), ignore it")
    else:
        print("  NOTE: s also absorbs any camera<->camera calibration error: compare with per-session solves")

    X_base_world = X
    p = inv(X_base_world)[:3, 3]
    print(f"\n  T_base_world: table origin in the robot base frame {np.round(X_base_world[:3, 3], 4).tolist()} m, "
          f"robot base in the table frame {np.round(p, 4).tolist()} m")
    for m, Y in Ys.items():
        print(f"  T_ee_tag[{m}]: tag {np.round(Y[:3, 3] * 1000, 1).tolist()} mm from the end-effector frame, "
              f"rotated {rot_deg(Y):.1f} deg")
    if summ["pos_mm_median"] > 5:
        print("  WARNING: median camera/robot gap > 5 mm: check the tag size, the pose topic, and that the cameras "
              "did not move since the calibration clip")

    if args.dry_run:
        return
    out_path = world_base_file(calib_path)
    wb = {
        "cam_world_calib": os.path.basename(calib_path),
        "cam_world_sha256": file_sha256(calib_path),
        "T_base_world": X_base_world.tolist(),
    }
    wb["handeye"] = {
        "base_frame": sorted(f for f in frame_ids if f),
        "sessions": [os.path.basename(os.path.normpath(s)) for s in sessions],
        "tag": {"dictionary": args.dictionary, "id": args.tag_id, "size_mm": tag_mm},
        "T_ee_tag": {m: Y.tolist() for m, Y in Ys.items()},
        "residuals": summ, "residuals_by_session": by_session, "per_observation": rows,
        "scale_check": {"s": round(s, 5), "square_mm_implied": round(sq * s, 3), "residuals": summ_s},
    }
    with open(out_path, "w") as f:
        json.dump(wb, f, indent=1)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

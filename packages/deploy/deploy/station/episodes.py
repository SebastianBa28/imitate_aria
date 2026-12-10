"""Training-episode layouts for the station GUI (no Qt, no ROS): reproduce a demo's start on the table.

data/episodes.npz comes from tools/export_episodes.py (the policy's training dataset, robot base frame): per
episode the object points at the first frame training uses (cube + box/tray, NaN = not seen), the hand's 8
keypoints there (5 tips, wrist, index and pinky knuckle; kinematics.hand_points order) and the whole keypoint path.

offsets() compares the live scene with an episode: per object the centroid of the live tracked points vs the
episode's, and the robot's wrist keypoint vs the demo hand's. The live view sees each object from one side (oak_1),
the demos from the Aria glasses, so the object centroids can differ by ~1-2 cm even when the layout matches:
check the camera overlay too.
"""
from dataclasses import dataclass

import numpy as np

from kinematics.hand_points import WRIST


@dataclass
class Episode:
    index: int
    name: str
    split: str                 # train | val | drop (recovery demos, not trained on)
    frames: int                # used frames at 10 Hz
    obj: np.ndarray            # (700, 3) start object points, NaN = not seen
    obj_id: np.ndarray         # (700,) object index (station.yaml vision.prompts order)
    kp_start: np.ndarray       # (8, 3) hand keypoints at the start
    kp_path: np.ndarray        # (T, 8, 3) hand keypoints over the episode (NaN = hand not seen)
    cube_path: np.ndarray      # (T, 3) object 0's centroid over the episode

    @property
    def label(self):
        return f"{self.index:2d} · {self.name} · {self.split}, {self.frames / 10:.1f} s"

    def centroid(self, k):
        P = self.obj[self.obj_id == k]
        P = P[np.isfinite(P).all(1)]
        return P.mean(0) if len(P) else None


def load_episodes(path):
    """[Episode] from tools/export_episodes.py's npz, in episode order."""
    d = np.load(path)
    out = []
    for i, e in enumerate(d["episodes"]):
        out.append(Episode(int(e), str(d["names"][i]), str(d["split"][i]), int(d["frames"][i]), d[f"ep{e}_obj"],
                           d["obj_id"].astype(int), d[f"ep{e}_kp_start"], d[f"ep{e}_kp_path"],
                           d[f"ep{e}_cube_path"]))
    return out


def live_centroids(objects):
    """{object index: (centroid (3,), n tracked)} from the bridge's latest_objects() tuple (None -> {})."""
    if objects is None:
        return {}
    xyz, ids = np.asarray(objects[2], float), np.asarray(objects[3], int)
    ok = np.isfinite(xyz).all(1)
    return {int(k): (xyz[ok & (ids == k)].mean(0), int((ok & (ids == k)).sum()))
            for k in np.unique(ids) if (ok & (ids == k)).any()}


def offsets(ep, objects, kp_live):
    """{name: move (3,) m | None}: how far to move each thing so the live scene matches the episode's start
    (episode - live). Names: object indices (int) and "wrist". kp_live: (8, 3) robot keypoints or None."""
    out = {}
    live = live_centroids(objects)
    for k in np.unique(ep.obj_id):
        c = ep.centroid(int(k))
        out[int(k)] = None if c is None or int(k) not in live else c - live[int(k)][0]
    w = ep.kp_start[WRIST]
    out["wrist"] = None if kp_live is None or not np.isfinite(w).all() else w - np.asarray(kp_live)[WRIST]
    return out


def demo_start_target(conf, ep):
    """(flange_pos (3,), flange_quat (4,), hand_q (17,), info) that put the ORCA where the demo hand starts, with the
    policy's retargeting (PointTrackPolicy: RobotHand.solve with the fixed wrist policy.retarget.wrist_deg, the
    hand scaler and IK posture weight), the flange clipped into arm.workspace. info: outside_mm (how far the
    unclipped flange is outside the workspace), outside (which bounds), tip_err_mm."""
    from kinematics import hand
    from kinematics.hand_ik import HandIK
    from kinematics.hand_points import HandScaler, RobotHand
    pc, ac = conf["policy"], conf["arm"]
    rc, hs = pc.get("retarget") or {}, pc.get("hand_scale") or {}
    scaler = HandScaler(hs.get("s_palm", 1.0), hs.get("s_finger", [1.0] * 5))
    wrist = rc.get("wrist_deg")
    robot = RobotHand(ac["T_flange_mount"], scaler=scaler, ik=HandIK(posture_weight=rc.get("ik_posture_weight", 0.0)),
                      wrist_q=None if wrist is None else np.radians(wrist))
    kp = np.asarray(ep.kp_start, np.float64)
    if not np.isfinite(kp).all():
        raise ValueError("the demo hand is not fully tracked at the start")
    pos, quat, q, tip_err = robot.solve(kp, hand.NEUTRAL_RAD)
    ws = ac["workspace"]
    lo = np.array([ws["x"][0], ws["y"][0], ws["z"][0]])
    hi = np.array([ws["x"][1], ws["y"][1], ws["z"][1]])
    clipped = np.clip(pos, lo, hi)
    outside = [f"{a} {v:.3f} {'<' if v < l else '>'} {l if v < l else h:.2f}"
               for a, v, l, h in zip("xyz", pos, lo, hi) if v < l or v > h]
    info = {"outside_mm": float(np.linalg.norm(pos - clipped) * 1e3), "outside": ", ".join(outside),
            "tip_err_mm": float(np.nanmax(tip_err) * 1e3), "unclipped": pos}
    return clipped, quat, hand.clamp_rad(q), info

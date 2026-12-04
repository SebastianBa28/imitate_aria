"""ORCA hand v2 (right) kinematics: the same 8 points the policy uses, Jacobians, IK, and the human mapping.

Points: 0-4 fingertips thumb..pinky, 5 wrist, 6 index knuckle, 7 pinky knuckle. Frame "palm" = the carpals link of
orca_core. Angles in radians inside this repo; orca_core wants degrees (to_orca / from_orca).

Reads the kinematics yaml of orca_core (pip install -e path/to/orca_core, or set ORCA_CORE=path/to/orca_core).

    python packages/deploy/orca_kin.py calibrate     # human -> ORCA scale per finger, from the pre-grasp frames
    python packages/deploy/orca_kin.py check         # how well ORCA can reach the mapped demos
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.append(str(Path(__file__).resolve().parents[1] / "data"))
sys.path.append(str(Path(__file__).resolve().parents[1] / "policy"))

FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
CALIB = Path(__file__).parent / "human_to_orca.json"
SENSOR_MODEL = {"thumb": "thumb", "index": "finger", "middle": "finger", "ring": "finger", "pinky": "pinky"}


def orca_dir() -> Path:
    if os.environ.get("ORCA_CORE"):
        return Path(os.environ["ORCA_CORE"]) / "orca_core"
    spec = importlib.util.find_spec("orca_core")          # finds it without running its hardware imports
    if spec is None:
        sys.exit("orca_core not found: pip install -e path/to/orca_core, or set ORCA_CORE=path/to/orca_core")
    return Path(list(spec.submodule_search_locations)[0])


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def rotvec(v):
    """(...,3) rotation vectors -> (...,3,3)."""
    v = np.asarray(v, float)
    a = np.linalg.norm(v, axis=-1)[..., None, None]
    x, y, z = np.moveaxis(v, -1, 0)
    o = np.zeros_like(x)
    K = np.stack([np.stack([o, -z, y], -1), np.stack([z, o, -x], -1), np.stack([-y, x, o], -1)], -2)
    s = np.sinc(a / np.pi)                                 # sin(a)/a
    c = 0.5 * np.sinc(a / (2 * np.pi)) ** 2                # (1-cos a)/a^2
    return np.eye(3) + s * K + c * (K @ K)


class OrcaKin:
    def __init__(self, hand="right"):
        root = orca_dir()
        kin = yaml.safe_load(open(root / "kinematics/data/v2_kinematics.yaml"))[hand]
        cfg = yaml.safe_load(open(root / f"models/v2/orcahand-{hand}/config.yaml"))
        self.chains = []
        self.joints = []                                   # 16 finger joints, thumb..pinky, base to tip
        for f in FINGERS:
            chain = [(len(self.joints) + k, rpy(*e["rpy"]), np.array(e["xyz"]),
                      e.get("sign", 1) * np.array(e["axis"])) for k, e in enumerate(kin["chains"]["fingers"][f])]
            self.joints += [e["joint"] for e in kin["chains"]["fingers"][f]]
            self.chains.append(chain)
        self.limits = np.radians([cfg["joint_roms"][j] for j in self.joints])      # (16,2)
        self.neutral = np.radians([cfg["neutral_position"][j] for j in self.joints])
        # contact point of each fingertip in its last link: the outer half of the touch sensor surface
        self.tip = []
        for f in FINGERS:
            m = kin["sensor_mounts"][f]
            xyz = yaml.safe_load(open(root / f"hardware/sensing/models/touch-sensor-{SENSOR_MODEL[f]}/config.yaml"))
            xyz = np.array([[c["x"], c["y"], c["z"]] for c in xyz["coordinates"]]) / 1000
            pad = xyz[xyz[:, 1] >= np.median(xyz[:, 1])].mean(0)
            self.tip.append(rpy(*m["rpy"]) @ pad + np.array(m["xyz"]))
        self.base_chain = [(e.get("joint"), rpy(*e["rpy"]), np.array(e["xyz"]),
                            e.get("sign", 1) * np.array(e.get("axis", [0, 0, 0]))) for e in kin["chains"]["base_chain"]]
        q0 = np.zeros((1, 16))
        knuckles = self._fk(q0)[2][0]                      # origin of every joint at the zero pose
        self.palm_points = np.array([np.zeros(3), knuckles[self.joints.index("index_mcp")],
                                     knuckles[self.joints.index("pinky_mcp")]])

    def _fk(self, q):
        """q (T,16) -> tips (T,5,3), axes (T,16,3), origins (T,16,3), all in the palm frame."""
        T = len(q)
        tips, axes, orig = np.zeros((T, 5, 3)), np.zeros((T, 16, 3)), np.zeros((T, 16, 3))
        for f, chain in enumerate(self.chains):
            R, p = np.broadcast_to(np.eye(3), (T, 3, 3)), np.zeros((T, 3))
            for j, R0, x0, axis in chain:
                p = p + R @ x0
                R = R @ R0
                orig[:, j], axes[:, j] = p, R @ axis
                R = R @ rotvec(axis * q[:, j, None])
            tips[:, f] = p + R @ self.tip[f]
        return tips, axes, orig

    def palm_in_base(self, wrist):
        """(4,4) palm frame in the ORCA base frame, at this wrist angle (rad)."""
        T = np.eye(4)
        for joint, R0, x0, axis in self.base_chain:
            E = np.eye(4)
            E[:3, :3] = R0 @ (rotvec(axis * wrist) if joint else np.eye(3))
            E[:3, 3] = x0
            T = T @ E
        return T

    def tips(self, q):
        """(T,16) -> (T,5,3) fingertips in the palm frame."""
        return self._fk(np.atleast_2d(q))[0]

    def points(self, q):
        """(T,16) -> (T,8,3) the 8 hand points in the palm frame."""
        t = self.tips(q)
        return np.concatenate([t, np.broadcast_to(self.palm_points, (len(t), 3, 3))], 1)

    def jacobian(self, q):
        """(T,16) -> tips (T,5,3), J (T,5,3,16) in the palm frame (m/rad)."""
        tips, axes, orig = self._fk(np.atleast_2d(q))
        J = np.zeros((len(tips), 5, 3, 16))
        for f, chain in enumerate(self.chains):
            for j, *_ in chain:
                J[:, f, :, j] = np.cross(axes[:, j], tips[:, f] - orig[:, j])
        return tips, J

    def ik(self, target, q0=None, iters=60, damping=1e-3, rest=2e-3, q_rest=None):
        """Finger IK with the palm fixed. target (T,5,3) in the palm frame -> q (T,16), within the joint limits.
        Joints at a limit are frozen while they push outwards. rest (m/rad): weak pull to q_rest."""
        target = np.asarray(target).reshape(-1, 5, 3)
        T = len(target)
        rest_q = self.neutral if q_rest is None else q_rest
        q = np.tile(self.neutral, (T, 1)) if q0 is None else np.array(np.broadcast_to(q0, (T, 16)), float)
        lo, hi = self.limits.T
        q = np.clip(q, lo, hi)
        for _ in range(iters):
            tips, J = self.jacobian(q)
            e = (target - tips).reshape(T, 15)
            J = J.reshape(T, 15, 16)
            g = np.einsum("tij,ti->tj", J, e) + rest ** 2 * (rest_q - q)
            free = ~(((q <= lo + 1e-9) & (g < 0)) | ((q >= hi - 1e-9) & (g > 0)))
            H = np.einsum("tij,tik->tjk", J, J) + (rest ** 2 + damping ** 2) * np.eye(16)
            H = H * free[:, :, None] * free[:, None] + np.eye(16) * ~free[:, None]
            dq = np.linalg.solve(H, (g * free)[..., None])[..., 0]
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
        return q

    def floating_ik(self, target, w_tip, w_palm, iters=150):
        """Hand pose AND fingers. target (T,8,3) world; w_tip (T,5) and w_palm (T,) weights of the points.
        -> R (T,3,3), p (T,3), q (T,16). Contact tips pull hard, so the wrist gives way, not the contact."""
        T = len(target)
        q = np.tile(self.neutral, (T, 1))
        R, p = fit_pose(np.broadcast_to(self.palm_points, (T, 3, 3)), target[:, 5:])
        lo, hi = self.limits.T
        w = np.concatenate([np.repeat(w_tip, 3, 1), np.repeat(np.repeat(w_palm[:, None], 3, 1), 3, 1)], 1)   # (T,24)
        for _ in range(iters):
            tips, Jq = self.jacobian(q)
            pts = np.concatenate([tips, np.broadcast_to(self.palm_points, (T, 3, 3))], 1)         # (T,8,3)
            wp = pts @ np.swapaxes(R, 1, 2)                                                       # rotated only
            e = (target - wp - p[:, None]).reshape(T, 24)
            J = np.zeros((T, 24, 22))
            J[:, :15, :16] = (R[:, None] @ Jq).reshape(T, 15, 16)
            J[:, :, 16:19] = np.tile(np.eye(3), (8, 1))
            x, y, z = np.moveaxis(wp, -1, 0)
            o = np.zeros_like(x)                                                # d(w x r) = -[r]x dw
            J[:, :, 19:] = np.stack([np.stack([o, z, -y], -1), np.stack([-z, o, x], -1),
                                     np.stack([y, -x, o], -1)], -2).reshape(T, 24, 3)
            g = np.einsum("tij,ti->tj", J, w * e)
            g[:, :16] += 1e-5 * (self.neutral - q)
            free = np.ones((T, 22), bool)
            free[:, :16] = ~(((q <= lo + 1e-9) & (g[:, :16] < 0)) | ((q >= hi - 1e-9) & (g[:, :16] > 0)))
            H = np.einsum("tij,ti,tik->tjk", J, w, J) + 1e-5 * np.eye(22)
            H = H * free[:, :, None] * free[:, None] + np.eye(22) * ~free[:, None]
            d = np.linalg.solve(H, (g * free)[..., None])[..., 0]
            q = np.clip(q + np.clip(d[:, :16], -0.2, 0.2), lo, hi)
            p = p + np.clip(d[:, 16:19], -0.03, 0.03)
            R = rotvec(np.clip(d[:, 19:], -0.2, 0.2)) @ R
        return R, p, q

    def to_orca(self, q):
        """radians (16,) -> {joint: degrees} for OrcaHand.set_joint_positions."""
        return {j: float(np.degrees(v)) for j, v in zip(self.joints, q)}

    def from_orca(self, pos):
        """{joint: degrees} (OrcaHand.get_joint_position().as_dict()) -> radians (16,)."""
        return np.radians([pos[j] for j in self.joints])


def fit_pose(a, b):
    """Rigid R, p with b ~ a @ R.T + p, batched (T,N,3)."""
    ca, cb = a.mean(1, keepdims=True), b.mean(1, keepdims=True)
    U, _, Vt = np.linalg.svd(np.swapaxes(a - ca, 1, 2) @ (b - cb))
    V = np.swapaxes(Vt, 1, 2)
    D = np.tile(np.eye(3), (len(a), 1, 1))
    D[:, 2, 2] = np.sign(np.linalg.det(V @ np.swapaxes(U, 1, 2)))
    R = V @ D @ np.swapaxes(U, 1, 2)
    return R, cb[:, 0] - (R @ ca[:, 0, :, None])[..., 0]


# ---------------- human -> ORCA ----------------

def to_palm(hand, kin):
    """Human points (T,8,3) in the ORCA palm frame placed on the human wrist + knuckles."""
    R, p = fit_pose(np.broadcast_to(kin.palm_points, (len(hand), 3, 3)), hand[:, 5:])
    return (hand - p[:, None]) @ R, R, p


def icp_scale(human, robot, iters=30, limits=(0.7, 1.4)):
    """Scale + shift that puts the human cloud (N,3) of one fingertip inside the robot cloud (M,3).
    Starts from matching reach (98th percentile distance to the palm origin): the demo cloud covers only a part of
    the workspace, so nearest neighbours alone would accept any scale that shrinks it inside."""
    from scipy.spatial import cKDTree
    tree = cKDTree(robot)
    reach = lambda x: np.percentile(np.linalg.norm(x, axis=1), 98)
    s = float(np.clip(reach(robot) / reach(human), *limits))
    b = np.zeros(3)
    for _ in range(iters):
        d, i = tree.query(s * human + b)
        keep = d <= np.percentile(d, 90)
        h, r = human[keep], robot[i[keep]]
        hc, rc = h - h.mean(0), r - r.mean(0)
        s = float(np.clip((hc * rc).sum() / (hc * hc).sum(), *limits))
        b = r.mean(0) - s * h.mean(0)
    d, _ = tree.query(s * human + b)
    return s, b, d


def map_points(hand, contact, calib, kin):
    """Human points (T,8,3) + contact (T,5) -> the points ORCA reaches for them (T,8,3), and q (T,16).

    Free fingers: scaled per finger in the palm frame. Contact fingers: stay where they are in the world (scaling
    would move them off the cube). Then floating IK -> FK, so every point is one the robot can report itself."""
    rel, R, p = to_palm(hand, kin)
    s, b = np.array(calib["scale"]), np.array(calib["shift"])
    free = (rel[:, :5] * s[None, :, None] + b) @ np.swapaxes(R, 1, 2) + p[:, None]
    c = contact[..., None]
    target = np.concatenate([(1 - c) * free + c * hand[:, :5], hand[:, 5:]], 1)
    Rw, pw, q = kin.floating_ik(target, 1 + 9 * contact, 1 - 0.9 * contact.max(1))
    return kin.points(q) @ np.swapaxes(Rw, 1, 2) + pw[:, None], q, target


def map_episode(e, kin=None, calib=None):
    """Episode dict of load_aligned(contact=True) with "tips" replaced by the points of the ORCA hand.
    Frames without a hand stay NaN."""
    kin = kin or OrcaKin()
    if calib is None:
        if not CALIB.exists():
            sys.exit(f"{CALIB} missing: run  python packages/deploy/orca_kin.py calibrate")
        calib = json.loads(CALIB.read_text())
    ok = np.isfinite(e["tips"]).all((1, 2))
    tips = np.full_like(e["tips"], np.nan)
    if ok.any():
        tips[ok] = map_points(e["tips"][ok].astype(float), e["contact"][ok], calib, kin)[0]
    return {**e, "tips": tips}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["calibrate", "check"])
    ap.add_argument("--samples", type=int, default=20000, help="random ORCA poses for its fingertip clouds")
    ap.add_argument("--free-motion", default=None, help=".npz with 'tips' (T,8,3): a recording of free hand motion")
    args = ap.parse_args()
    kin = OrcaKin()
    if args.free_motion and args.what == "calibrate":
        free = np.load(args.free_motion)["tips"].reshape(-1, 8, 3)
        free = free[np.isfinite(free).all((1, 2))]
    else:
        from dataset import load_aligned
        episodes = load_aligned(contact=True)
        free = np.concatenate([e["tips"][(e["contact"].max(1) == 0) & np.isfinite(e["tips"]).all((1, 2))]
                               for e in episodes.values()])
        if args.what == "calibrate":
            print("no --free-motion recording: using the demo frames without contact. They cover little of the hand's"
                  " range, so the result is only a rough scale. Record ~1 min of free finger motion for a real one.")
    if args.what == "calibrate":
        rel = to_palm(free, kin)[0]
        rng = np.random.default_rng(0)
        robot = kin.tips(rng.uniform(*kin.limits.T, (args.samples, 16)))
        out = {"scale": [], "shift": []}
        for f, name in enumerate(FINGERS):
            s, b, d = icp_scale(rel[:, f], robot[:, f])
            out["scale"].append(s)
            out["shift"].append(b.tolist())
            print(f"{name:7} scale {s:.2f}  shift {np.round(100 * b, 1)} cm  "
                  f"distance to ORCA cloud median {1000 * np.median(d):.1f} mm, 95% {1000 * np.percentile(d, 95):.1f} mm")
        CALIB.write_text(json.dumps(out, indent=1))
        print("saved", CALIB)
        return
    calib = json.loads(CALIB.read_text())
    errs = {"free": [], "contact": []}
    for e in episodes.values():
        ok = np.isfinite(e["tips"]).all((1, 2))
        pts, _, target = map_points(e["tips"][ok].astype(float), e["contact"][ok], calib, kin)
        d = 100 * np.linalg.norm(pts - target, axis=-1)[:, :5]
        on = e["contact"][ok].max(1) > 0.5
        errs["contact"].append(d[on])
        errs["free"].append(d[~on])
    for k, v in errs.items():
        v = np.concatenate(v)
        print(f"{k:8} fingertip target vs reachable point (cm), median per finger {np.round(np.median(v, 0), 2)}, "
              f"95% {np.round(np.percentile(v, 95, 0), 2)}")


if __name__ == "__main__":
    main()

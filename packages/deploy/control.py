"""Closed loop on the robot: AINA policy with contact head -> Franka palm pose + ORCA fingers + grip force offset.

    arm, hand, camera = ...                              # your drivers, see Arm / Hand / Camera below
    Deployer(policy("policies/aina_best.pt"), arm, hand, camera, Config(...)).run()

Every control step (10 Hz, as in the demos):
  1. policy: next 30 hand point sets + contact probability per finger
  2. palm pose from the predicted wrist + knuckles -> flange pose to the Cartesian impedance controller
     (it does the arm IK); finger IK with that palm pose fixed, so the arm can't absorb finger offsets
  3. contact fingers: dq = K^-1 J^T (F n), n = surface normal of the live cube into the cube
  4. send q + dq to the hand (current_based_position mode with a current limit)
  5. observe: the hand points are the FK of the MEASURED joints. Squeezing stops them at the cube surface

Everything is in the robot frame of the dataset (metres, radians). Numbers marked MEASURE are None until you set them.

    python packages/deploy/control.py identify forces.npz   # joint stiffness K from load cell data -> stiffness.json
"""
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "data"))
sys.path.append(str(Path(__file__).resolve().parents[1] / "policy"))

from contact import FIT_TOL, MIN_POINTS, SIDE, first_box, robust_fit   # noqa: F401
from orca_kin import OrcaKin, fit_pose

STIFFNESS = Path(__file__).parent / "stiffness.json"
G = 9.81


@dataclass
class Config:
    # --- grip force ---
    mass: float | None = None        # kg, cube. MEASURE
    mu: float | None = None          # friction fingertip on cube. MEASURE (tilt test), be pessimistic
    safety: float = 2.0              # s in F = s m g / (2 mu). Tune with the smallest value that holds
    max_force: float = 5.0           # N per finger, hard limit
    max_dq: float = np.radians(25)   # rad, limit of the joint offset
    stiffness: np.ndarray | None = None   # (16,) Nm/rad in OrcaKin.joints order. From `identify`
    # --- when a finger presses ---
    on: float = 0.6                  # probability to start / stop (hysteresis)
    off: float = 0.4
    near_cube: float = 0.02          # m: the robot fingertip must really be this close to the cube
    oppose: float = -0.3             # thumb and finger normals must point against each other: dot below this
    ramp: int = 3                    # steps to reach the full force
    # --- cube surface ---
    normal_points: int = 12          # nearest cube points for the PCA normal
    normal_radius: float = 0.015     # m: they must be this close to the fingertip, else the box is used
    # --- motion ---
    step: int = 1                    # which predicted step to go to (0 = 0.1 s ahead)
    rate: float = 10.0               # Hz, the policy was trained at 10 Hz
    max_palm_step: float = 0.04      # m per control step
    max_palm_turn: float = 0.25      # rad per control step
    max_joint_step: float = 0.35     # rad per control step, finger IK only (the force offset has its own ramp)
    max_current: float = 250.0       # mA, set before starting. CHECK for your motors
    wrist_deg: float = -20.0         # ORCA wrist joint, held fixed (its neutral)
    flange_to_base: np.ndarray | None = None   # (4,4) pose of the ORCA base frame in the Franka flange. MEASURE


class Arm(Protocol):
    def flange_pose(self) -> np.ndarray: ...             # (4,4) measured, robot frame
    def send_flange_pose(self, T: np.ndarray) -> None: ...   # to the Cartesian impedance controller


class Hand(Protocol):                                    # orca_core.OrcaHand
    def get_joint_position(self): ...
    def set_joint_positions(self, pos: dict) -> None: ...
    def set_max_current(self, mA: float) -> None: ...


class Camera(Protocol):
    def object_points(self) -> np.ndarray: ...           # (500,3) tracked points, NaN = not visible, same order always
    cube: np.ndarray                                     # (500,) bool: which of them are on the cube


# ---------------- cube ----------------

class Cube:
    """Live cube: visible points + box. A hidden box keeps its last pose, or moves with the palm while held."""

    def __init__(self, points):
        vis = np.isfinite(points).all(1)
        if vis.sum() < 50:
            raise RuntimeError(f"only {vis.sum()} cube points visible at the start (need 50)")
        idx = np.where(vis)[0]
        ok, self.c, yaw = first_box(points[idx])
        c, s = np.cos(yaw), np.sin(yaw)
        self.Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        self.idx, self.tmpl, self.c0 = idx[ok], points[idx[ok]], self.c
        self.R, self.cloud, self.rel = self.Rz, points[vis], None

    def update(self, points, palm_R, palm_p, held):
        p = points[self.idx]
        v = np.isfinite(p).all(1)
        fit = robust_fit(self.tmpl[v], p[v])
        if fit:
            self.R, self.c = fit[0] @ self.Rz, fit[0] @ self.c0 + fit[1]
        elif held and self.rel:                          # hidden in the hand: glued to the palm
            self.R, self.c = palm_R @ self.rel[0], palm_R @ self.rel[1] + palm_p
        self.rel = (palm_R.T @ self.R, palm_R.T @ (self.c - palm_p))
        allv = points[np.isfinite(points).all(1)]
        q = np.abs((allv - self.c) @ self.R)             # only points on this box: outliers give wrong normals
        self.cloud = allv[(q < SIDE / 2 + FIT_TOL).all(1)]

    def surface(self, tip, cfg):
        """-> (distance to the cube, unit normal INTO the cube) at a fingertip."""
        local = (tip - self.c) @ self.R
        out = np.maximum(np.abs(local) - SIDE / 2, 0)
        dist = float(np.linalg.norm(out))
        axis = int(np.argmax(np.abs(local)))             # face of the box the tip is at
        n = -np.sign(local[axis]) * self.R[:, axis]
        if len(self.cloud) >= cfg.normal_points:
            d = np.linalg.norm(self.cloud - tip, axis=1)
            near = np.argsort(d)[:cfg.normal_points]
            if d[near[-1]] < cfg.normal_radius:
                P = self.cloud[near] - self.cloud[near].mean(0)
                ev, V = np.linalg.eigh(P.T @ P)
                if ev[0] < 0.1 * ev[1]:                  # really a plane, not an edge or a line
                    n = V[:, 0] * np.sign((self.c - tip) @ V[:, 0])
        return dist, n


# ---------------- force ----------------

class GripForce:
    """Contact probabilities -> joint offset. Remembers hysteresis, ramps and the last normals."""

    def __init__(self, cfg: Config, kin: OrcaKin):
        missing = [n for n in ("mass", "mu", "stiffness") if getattr(cfg, n) is None]
        if missing:
            raise ValueError(f"grip force needs {missing}: measure them (see Config), nothing is guessed here")
        self.K = np.asarray(cfg.stiffness, float)
        if self.K.shape != (16,) or not (self.K > 0).all():
            raise ValueError("stiffness must be 16 positive numbers (Nm/rad)")
        self.cfg, self.kin = cfg, kin
        self.F = cfg.safety * cfg.mass * G / (2 * cfg.mu)
        self.want, self.ramp, self.n = np.zeros(5, bool), np.zeros(5), np.zeros((5, 3))
        self.share = np.zeros(5)

    @property
    def held(self):
        return bool(self.ramp[0] > 0)

    def update(self, prob, tips, cube: Cube, palm_R, q):
        """prob (5,), tips (5,3) measured world, q (16,) IK solution -> dq (16,)."""
        cfg = self.cfg
        self.want = np.where(self.want, prob > cfg.off, prob > cfg.on)
        surf = [cube.surface(t, cfg) for t in tips]
        active = self.want & np.array([d < cfg.near_cube for d, _ in surf])
        n = np.array([v for _, v in surf])
        fingers = active.copy()
        fingers[0] = False
        fingers &= n @ n[0] < cfg.oppose                 # a finger counts only against the thumb
        active = fingers.copy()
        active[0] = fingers.any() and self.want[0] and surf[0][0] < cfg.near_cube
        if not active[0]:                                # no opposition: nobody presses
            active[:] = False
        self.n[active] = n[active]
        if active[0]:                                    # the fingers together push as hard as the thumb,
            self.share[:] = np.where(active, 1 / max(fingers.sum(), 1), self.share)   # else the cube is pushed away
            self.share[0] = 1
        self.ramp = np.clip(self.ramp + np.where(active, 1, -1) / cfg.ramp, 0, 1)
        f = np.minimum(self.F * self.share, cfg.max_force) * self.ramp           # N per finger
        J = palm_R @ self.kin.jacobian(q)[1][0]                                  # (5,3,16) world
        tau = np.einsum("fcj,fc->j", J, f[:, None] * self.n)
        return np.clip(tau / self.K, -cfg.max_dq, cfg.max_dq), f


# ---------------- loop ----------------

def policy(path):
    from metrics import load_predictor
    return load_predictor(path, "aina", contact=True)


def limit_pose(R0, p0, R1, p1, max_step, max_turn):
    """Move from pose 0 towards pose 1, at most this far."""
    d = p1 - p0
    p = p0 + d * min(1, max_step / max(np.linalg.norm(d), 1e-9))
    from scipy.spatial.transform import Rotation
    v = Rotation.from_matrix(R1 @ R0.T).as_rotvec()
    v = v * min(1, max_turn / max(np.linalg.norm(v), 1e-9))
    return Rotation.from_rotvec(v).as_matrix() @ R0, p


class Deployer:
    def __init__(self, predict, arm: Arm, hand: Hand, camera: Camera, cfg: Config, log="contact_log.csv"):
        if cfg.flange_to_base is None:
            raise ValueError("flange_to_base: measure how the ORCA is mounted on the flange")
        self.predict, self.arm, self.hand, self.camera, self.cfg = predict, arm, hand, camera, cfg
        self.kin = OrcaKin()
        self.grip = GripForce(cfg, self.kin)
        self.palm = np.asarray(cfg.flange_to_base) @ self.kin.palm_in_base(np.radians(cfg.wrist_deg))   # palm in flange
        self.hist_hand, self.hist_obj, self.q_cmd, self.cube, self.last_obj = [], [], None, None, None
        self.log_file = open(log, "w", newline="") if log else None
        if self.log_file:
            self.log = csv.writer(self.log_file)
            self.log.writerow(["t"] + [f"{k}_{f}" for k in ("prob", "force_N", "dist_m", "stall_rad")
                                       for f in ("thumb", "index", "middle", "ring", "pinky")])
        hand.set_max_current(cfg.max_current)

    def observe(self):
        T = self.arm.flange_pose() @ self.palm
        q = self.kin.from_orca(self.hand.get_joint_position().as_dict())
        points = self.kin.points(q)[0] @ T[:3, :3].T + T[:3, 3]
        raw = self.camera.object_points()
        seen = np.isfinite(raw).all(1)
        if self.last_obj is None and not seen.all():
            raise RuntimeError("every object point must be visible in the first frame")
        obj = raw if self.last_obj is None else np.where(seen[:, None], raw, self.last_obj)   # forward fill, as trained
        self.last_obj = obj
        if not self.hist_hand:                           # training repeats the first frame too
            self.hist_hand, self.hist_obj = [points] * 10, [obj] * 10
        self.hist_hand = (self.hist_hand + [points])[-10:]
        self.hist_obj = (self.hist_obj + [obj])[-10:]
        return T, q, points, raw[self.camera.cube]

    def step(self):
        cfg = self.cfg
        T, q, points, cube_pts = self.observe()
        if self.cube is None:
            self.cube = Cube(cube_pts)
        else:
            self.cube.update(cube_pts, T[:3, :3], T[:3, 3], self.grip.held)
        y, prob = self.predict(np.stack(self.hist_hand)[None].astype(np.float32),
                               np.stack(self.hist_obj)[None].astype(np.float32))
        target, prob = y[0, cfg.step].astype(float), prob[0, cfg.step]

        # 1. arm: palm pose from wrist + knuckles
        R, p = fit_pose(self.kin.palm_points[None], target[None, 5:])
        R, p = limit_pose(T[:3, :3], T[:3, 3], R[0], p[0], cfg.max_palm_step, cfg.max_palm_turn)
        # 2. fingers, palm fixed
        q0 = q if self.q_cmd is None else self.q_cmd
        q_ik = self.kin.ik((target[:5] - p) @ R, q0)[0]
        q_ik = q0 + np.clip(q_ik - q0, -cfg.max_joint_step, cfg.max_joint_step)
        self.q_cmd = q_ik
        # 3. force, with the normals at the measured fingertips
        dq, force = self.grip.update(prob, points[:5], self.cube, T[:3, :3], q_ik)
        # 4. commands
        Tp = np.eye(4)
        Tp[:3, :3], Tp[:3, 3] = R, p
        self.arm.send_flange_pose(Tp @ np.linalg.inv(self.palm))
        lo, hi = self.kin.limits.T
        cmd = np.clip(q_ik + dq, lo, hi)
        self.hand.set_joint_positions({**self.kin.to_orca(cmd), "wrist": cfg.wrist_deg})
        if self.log_file:
            stall = [np.abs(cmd - q)[[j for j, *_ in c]].max() for c in self.kin.chains]   # commanded but not reached
            dist = [self.cube.surface(t, cfg)[0] for t in points[:5]]
            self.log.writerow([f"{time.time():.3f}"] + [f"{v:.4f}" for v in (*prob, *force, *dist, *stall)])
        return dict(target=target, prob=prob, force=force, dq=dq, q=cmd, palm=Tp)

    def run(self, seconds=20):
        end = time.time() + seconds
        while time.time() < end:
            t = time.time()
            self.step()
            time.sleep(max(0, 1 / self.cfg.rate - (time.time() - t)))
        if self.log_file:
            self.log_file.flush()


# ---------------- stiffness ----------------

def identify(q_cmd, q_meas, force, normal, kin):
    """Joint stiffness (16,) from pressing against a fixed block with a load cell.
    q_cmd, q_meas (N,16) rad; force (N,5) N per finger (0 = not measured); normal (N,5,3) unit, into the block,
    palm frame. Per joint: least squares of  (J^T F n)_j = K_j (q_cmd - q_meas)_j."""
    J = kin.jacobian(q_meas)[1]                                                  # (N,5,3,16)
    tau = np.einsum("nfcj,nfc->nj", J, force[..., None] * normal)
    used = np.zeros((len(force), 16), bool)
    for f, chain in enumerate(kin.chains):
        for j, *_ in chain:
            used[:, j] = force[:, f] > 0
    d = (q_cmd - q_meas) * used
    K = (tau * d).sum(0) / np.maximum((d * d).sum(0), 1e-12)
    K[(d * d).sum(0) < 1e-6] = np.nan                                            # never loaded: unknown
    return K


def main():
    if len(sys.argv) != 3 or sys.argv[1] != "identify":
        sys.exit(__doc__)
    d, kin = np.load(sys.argv[2]), OrcaKin()
    K = identify(d["q_cmd"], d["q_meas"], d["force"], d["normal"], kin)
    for j, k in zip(kin.joints, K):
        print(f"{j:12} {k:7.3f} Nm/rad" + ("" if k > 0 else "   <- not identified (move this joint against the block)"))
    if np.isfinite(K).all() and (K > 0).all():
        STIFFNESS.write_text(json.dumps(K.tolist()))
        print("saved", STIFFNESS)
    else:
        sys.exit("not saved: every joint needs a positive stiffness")


if __name__ == "__main__":
    main()

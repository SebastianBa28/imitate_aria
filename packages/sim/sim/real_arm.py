"""The real arm's controller in MuJoCo, fitted to recordings of the robot (robot_id/fit_dynamics.py).

command --delay--> the NUC MPC's reference model (read from the live controller: wn 8, zeta 1.48, max 3.5 m/s^2 /
20 rad/s^2) --> Cartesian spring-damper on the flange --> joint torques --> the arm, with Coulomb friction in every
joint (MuJoCo frictionloss). The friction is what makes the real arm stop short of its target and drag its orientation
along when it translates. The MPC itself is not reproduced: this is the simplest torque law that tracks like it.

Same interface as robot.CartesianImpedance (reset, set_target, compute, pose, target)."""
import json
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

from imitate_common import contract
from imitate_common.transforms import quat_to_matrix

PARAMS_PATH = Path(__file__).parent / "real_arm_params.json"
REFERENCE = {"wn": 8.0, "zeta": 1.48, "a_max": 3.5, "a_max_rot": 20.0}


def _log(R):
    """Rotation matrix -> rotation vector."""
    c = np.clip((R[0, 0] + R[1, 1] + R[2, 2] - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v * (0.5 if th < 1e-6 else th / (2 * np.sin(th)))


def _exp(w):
    th = np.sqrt(w @ w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def load_params(path=PARAMS_PATH):
    return json.loads(Path(path).read_text())


class RealArmController:
    def __init__(self, m, d, params=None, site="flange"):
        self.m, self.d = m, d
        self.p = params or load_params()
        self.ref = REFERENCE
        self.site = m.site(site).id
        self.dofs = np.array([m.joint(n).dofadr[0] for n in contract.ARM_JOINT_NAMES])
        self.acts = np.array([m.actuator(f"arm_{n}").id for n in contract.ARM_JOINT_NAMES])
        self.jacp, self.jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self.apply_params()
        self.target = None

    def apply_params(self):
        p = self.p
        self.m.dof_frictionloss[self.dofs] = p["friction"]
        self.m.dof_armature[self.dofs] = [p["armature_big"]] * 4 + [p["armature_wrist"]] * 3
        self.m.dof_damping[self.dofs] = p["joint_damping"]
        self.kp = np.r_[p["kp_pos"], p["kp_rot"]]
        self.kd = 2 * np.r_[[p["zeta_pos"]] * 3, [p["zeta_rot"]] * 3] * np.sqrt(self.kp)
        self.force = np.asarray(p["force_offset"], float)
        # constant moment on the flange (base frame, N m): e.g. a payload mass/CoM the real controller compensates
        # wrongly (sim2real fit, Dec 12); absent = 0, as in the Dec 10 fit
        self.torque = np.asarray(p.get("torque_offset", [0.0, 0.0, 0.0]), float)

    def pose(self):
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def reset(self):
        pos, R = self.pose()
        self.target = (pos, R)
        self.q_null = self.d.qpos[self.dofs].copy()
        self.R0 = R
        self.r = np.r_[pos, 0.0, 0.0, 0.0]                  # reference: position, rotation vector from R0
        self.rv = np.zeros(6)
        self.history = deque([(-np.inf, self.r.copy())])    # (sim time, command as 6-vector)

    def set_target(self, pos, quat_xyzw):
        R = quat_to_matrix(quat_xyzw)
        self.target = (np.asarray(pos, float), R)
        self.history.append((self.d.time, np.r_[pos, _log(R @ self.R0.T)]))

    def compute(self):
        dt = self.m.opt.timestep
        h, t = self.history, self.d.time - self.p["delay"]
        while len(h) > 1 and h[1][0] <= t:
            h.popleft()
        u = h[0][1]
        wn, z = self.ref["wn"], self.ref["zeta"]
        ra = wn * wn * (u - self.r) - 2 * z * wn * self.rv
        np.clip(ra[:3], -self.ref["a_max"], self.ref["a_max"], out=ra[:3])
        np.clip(ra[3:], -self.ref["a_max_rot"], self.ref["a_max_rot"], out=ra[3:])
        self.rv += ra * dt
        self.r += self.rv * dt

        pos, R = self.pose()
        mujoco.mj_jacSite(self.m, self.d, self.jacp, self.jacr, self.site)
        J = np.vstack([self.jacp[:, self.dofs], self.jacr[:, self.dofs]])
        q, dq = self.d.qpos[self.dofs], self.d.qvel[self.dofs]
        R_ref = _exp(self.r[3:]) @ self.R0
        e = np.r_[self.r[:3] - pos, _log(R_ref @ R.T)]
        wrench = self.kp * e + self.kd * (self.rv - J @ dq)
        wrench[:3] += self.force
        wrench[3:] += self.torque
        # null space: hold the start posture (damped pseudo-inverse of J^T)
        JJ = J @ J.T + 1e-6 * np.eye(6)
        kn = self.p["k_null"]
        tn = kn * (self.q_null - q) - 2 * np.sqrt(kn) * dq
        tn -= J.T @ np.linalg.solve(JJ, J @ tn)
        tau = J.T @ wrench + tn + self.d.qfrc_bias[self.dofs]
        lo, hi = self.m.actuator_ctrlrange[self.acts].T
        self.d.ctrl[self.acts] = np.minimum(np.maximum(tau, lo), hi)

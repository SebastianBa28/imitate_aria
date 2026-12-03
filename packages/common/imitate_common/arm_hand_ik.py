"""Whole-body IK for the Panda + ORCA: the 5 fingertips are the end effector (numpy only).

AINA (arXiv 2511.16661, Sec. III-C2) turns predicted fingertips into joint angles with "a custom full arm-hand
inverse kinematics (IK) module": J^{t+1} = I(F^{t+1}, J^t), fingertips as the only targets, arm and hand solved
together because moving them separately "often leads to infeasible configurations". This is that module for our
robot: 24 joints (7 arm, contract.ARM_JOINT_NAMES order, then the 17 hand joints, hand.JOINT_NAMES order, ORCA wrist
included), 5 fingertip targets in the robot base frame (15 equations). The arm's redundancy and the hand's are
resolved by a posture cost towards q_rest (default: the warm start), so a stream of targets gives smooth motion.

Levenberg-Marquardt on sum_f |tip_f(q) - target_f|^2 + posture, joints clamped to the arm limits / hand ROMs (a joint
that sits at a limit and is pushed past it is held there and the step re-solved for the others, as in HandIK).

Jacobian: arm columns from the geometric flange Jacobian (tip velocity = v + w x (tip - flange)), finger columns
from OrcaHand.finger_fk in the palm frame rotated into the base frame, the ORCA wrist column by finite difference of
the flange -> palm transform.

On the robot the arm is commanded by flange pose: send `flange_pose(q)` of the solution (arm FK), the hand joints as
they are. The Cartesian controller then picks its own arm posture; the fingertips land where the IK put them as long
as the flange pose is reached.
"""
from dataclasses import dataclass

import numpy as np

from . import hand
from .arm_kinematics import Panda
from .hand_points import flange_to_palm
from .orca_kinematics import FINGERS, OrcaHand
from .transforms import matrix_to_quat

N_ARM = 7
N = N_ARM + hand.NUM_JOINTS
WRIST = N_ARM + hand.JOINT_NAMES.index("wrist")


@dataclass
class ArmHandIKResult:
    q: np.ndarray            # (24,) rad: 7 arm joints, then the 17 hand joints
    error: np.ndarray        # (5,) m, distance of each fingertip to its target
    iters: int

    @property
    def arm_q(self):
        return self.q[:N_ARM]

    @property
    def hand_q(self):
        return self.q[N_ARM:]


class ArmHandIK:
    def __init__(self, T_flange_mount, panda=None, orca=None, damping=1e-6, max_iters=50, tol=2e-4, max_step=0.2,
                 posture_weight=1e-5, hand_posture_weight=None):
        """T_flange_mount: station.yaml arm.T_flange_mount. damping: LM term (m^2 per rad^2). tol: stop when every
        fingertip is closer than this (m). max_step: largest joint change per iteration (rad).
        posture_weight: cost (m^2 per rad^2) of moving away from q_rest, for every joint (number or (24,));
        hand_posture_weight overrides it for the 17 hand joints. 1e-5: 1 rad costs like ~3 mm of fingertip error."""
        self.panda = panda or Panda()
        self.orca = orca or OrcaHand()
        self.T_flange_mount = list(T_flange_mount)
        self.damping, self.max_iters, self.tol, self.max_step = damping, max_iters, tol, max_step
        w = np.broadcast_to(np.asarray(posture_weight, dtype=np.float64), (N,)).copy()
        if hand_posture_weight is not None:
            w[N_ARM:] = hand_posture_weight
        self.w = w
        self.lower = np.concatenate([self.panda.lower, hand.LOWER_RAD])
        self.upper = np.concatenate([self.panda.upper, hand.UPPER_RAD])
        self._palm_cache = {}

    # --- kinematics -----------------------------------------------------------------------------
    def _flange_to_palm(self, wrist):
        key = round(float(wrist), 9)
        if key not in self._palm_cache:
            if len(self._palm_cache) > 512:
                self._palm_cache.clear()
            self._palm_cache[key] = flange_to_palm(self.T_flange_mount, key, self.orca)
        return self._palm_cache[key]

    def flange_pose(self, q):
        """(pos (3,), quat (x, y, z, w)) of the flange for the 24-joint vector q: what the arm controller gets."""
        T = self.panda.fk(np.asarray(q)[:N_ARM])
        return T[:3, 3].copy(), matrix_to_quat(T[:3, :3])

    def palm_pose(self, q):
        q = np.asarray(q, dtype=np.float64)
        return self.panda.fk(q[:N_ARM]) @ self._flange_to_palm(q[WRIST])

    def fingertips(self, q):
        """(5, 3) fingertip positions in the base frame (FINGERS order) for q (24,)."""
        q = np.asarray(q, dtype=np.float64)
        T = self.palm_pose(q)
        return self.orca.fingertips(q[N_ARM:]) @ T[:3, :3].T + T[:3, 3]

    def _tips_and_jacobian(self, q):
        """Fingertips (5, 3) and the stacked Jacobian (15, 24) in the base frame."""
        J_arm, T_wf = self.panda.jacobian(q[:N_ARM])
        T_fp = self._flange_to_palm(q[WRIST])
        T_wp = T_wf @ T_fp
        R = T_wp[:3, :3]
        qh = q[N_ARM:]
        tips = np.zeros((5, 3))
        J = np.zeros((15, N))
        # wrist column: finite difference of the palm pose
        h = 1e-6
        T_wp2 = T_wf @ self._flange_to_palm(q[WRIST] + h)
        for i, f in enumerate(FINGERS):
            idx = self.orca.finger_idx[f]
            p_palm, Jf = self.orca.finger_fk(f, qh[idx], jacobian=True)
            p = R @ p_palm + T_wp[:3, 3]
            tips[i] = p
            rows = slice(3 * i, 3 * i + 3)
            r = p - T_wf[:3, 3]
            J[rows, :N_ARM] = J_arm[:3] + np.cross(J_arm[3:].T, r).T
            keep = idx != hand.JOINT_NAMES.index("wrist")
            J[rows, N_ARM + idx[keep]] = (R @ Jf)[:, keep]
            p2 = T_wp2[:3, :3] @ p_palm + T_wp2[:3, 3]
            J[rows, WRIST] += (p2 - p) / h
        return tips, J

    # --- solve ----------------------------------------------------------------------------------
    def solve(self, targets, q_start, q_rest=None, lock=None):
        """targets: (5, 3) fingertips in the base frame (FINGERS order). q_start: (24,) warm start (normally the
        last solution or the measured joints). q_rest: posture the cost pulls towards (default q_start).
        lock: {index in the 24-vector: angle} joints held fixed (e.g. {WRIST: 0.0})."""
        targets = np.asarray(targets, dtype=np.float64)
        if targets.shape != (5, 3):
            raise ValueError(f"targets must be (5, 3), got {targets.shape}")
        lower, upper = self.lower.copy(), self.upper.copy()
        for i, v in (lock or {}).items():
            lower[i] = upper[i] = np.clip(v, self.lower[i], self.upper[i])
        q = np.clip(np.asarray(q_start, dtype=np.float64), lower, upper)
        q_rest = q.copy() if q_rest is None else np.asarray(q_rest, dtype=np.float64)
        e = None
        for it in range(1, self.max_iters + 1):
            tips, J = self._tips_and_jacobian(q)
            e = targets - tips
            if np.max(np.linalg.norm(e, axis=1)) < self.tol:
                return ArmHandIKResult(q, np.linalg.norm(e, axis=1), it - 1)
            q_new = np.clip(q + self._step(J, e.reshape(-1), q, lower, upper, q_rest), lower, upper)
            step = np.max(np.abs(q_new - q))
            q = q_new
            if step < 1e-7:
                break
        return ArmHandIKResult(q, np.linalg.norm(targets - self.fingertips(q), axis=1), it)

    def _step(self, J, e, q, lo, hi, q_rest):
        free = lo < hi
        dq = np.zeros(N)
        for _ in range(N):
            dq = np.zeros(N)
            Jf = J[:, free]
            w = self.w[free]
            rhs = Jf.T @ e + (self.w * (q_rest - q))[free]
            dq[free] = np.linalg.solve(Jf.T @ Jf + np.diag(self.damping + w), rhs)
            big = np.max(np.abs(dq))
            if big > self.max_step:
                dq *= self.max_step / big
            pinned = free & (((q <= lo) & (dq < 0)) | ((q >= hi) & (dq > 0)))
            if not pinned.any():
                return dq
            free &= ~pinned
            if not free.any():
                return np.zeros(N)
        return dq

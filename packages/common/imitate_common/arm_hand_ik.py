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
from .hand_ik import HandIK
from .hand_points import flange_to_palm, palm_alignment, palm_from_keypoints
from .orca_kinematics import FINGERS, OrcaHand
from .transforms import matrix_to_quat
from .urdf import axis_angle_matrix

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


# --- 8 keypoints, weighted ------------------------------------------------------------------------
KEYPOINTS = ("thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip", "wrist", "index_knuckle",
             "pinky_knuckle")   # hand_points.KEYPOINT_NAMES: the policy's output order
PALM_POINTS = (5, 6, 7)
TIP_POINTS = (0, 1, 2, 3, 4)
# where each keypoint sits on the ORCA (hand_points.orca_keypoints): (finger, index along OrcaHand.finger_points);
# fingertips are the end of their chain, the wrist is the palm origin, a knuckle is the finger's MCP joint
_POINT_ON_CHAIN = {0: ("thumb", -1), 1: ("index", -1), 2: ("middle", -1), 3: ("ring", -1), 4: ("pinky", -1),
                   5: (None, None), 6: ("index", 1), 7: ("pinky", 1)}


def grasp_blend(targets, open_m=0.08, closed_m=0.04):
    """0 (hand open) .. 1 (grasping) from the predicted keypoints: thumb tip to the nearest other fingertip,
    smoothstep between open_m and closed_m. AINA treats "thumb within 5 cm of another finger" as a grasp."""
    t = np.asarray(targets, dtype=np.float64)
    d = float(np.min(np.linalg.norm(t[1:5] - t[0], axis=1)))
    u = np.clip((open_m - d) / (open_m - closed_m), 0.0, 1.0)
    return float(u * u * (3 - 2 * u))


def keypoint_weights(blend, palm_free=1.0, palm_grasp=0.3, tips_free=0.3, tips_grasp=1.0):
    """(8,) target weights: moving = the palm points (wrist, knuckles) lead, the arm follows them and the fingers
    shape around the palm; grasping = the fingertips lead and the palm gives way a little so the whole hand (arm,
    palm, fingers) gets the fingertips onto the object."""
    w = np.empty(8)
    w[list(TIP_POINTS)] = (1 - blend) * tips_free + blend * tips_grasp
    w[list(PALM_POINTS)] = (1 - blend) * palm_free + blend * palm_grasp
    return w


class KeypointIK(ArmHandIK):
    """Whole-body IK on the policy's 8 keypoints (5 fingertips, wrist, index/pinky knuckle), one weight each.

    The palm points (wrist + 2 knuckles) pin the palm pose, so they act as the arm's end effector: with them weighted
    high, closing the fingers does not move the arm. The fingertips pull the fingers, and the arm/palm as much as
    their weights allow. Each knuckle is matched to the ORCA's actual MCP joint (it moves with abduction, which the
    IK accounts for; RobotHand.solve's palm frame did not).

    Costs, besides the weighted targets: posture towards q_rest (ArmHandIK weights; give the ORCA wrist a high one
    so the arm takes the pitch) and a joint-limit penalty that pushes the 7 arm joints out of the last `limit_margin`
    rad of their range, so the arm doesn't run into a limit and then jump to another configuration (the fingers may
    sit at their limits: a fist does)."""

    def __init__(self, T_flange_mount, limit_margin=0.15, limit_weight=1e-3, posture_weight=1e-5,
                 hand_posture_weight=1e-6, wrist_weight=1e-3, **kwargs):
        """Posture weights (m^2 per rad^2): arm 1e-5, fingers 1e-6 (lower, or closing the hand drags the arm;
        1e-7 is unstable), ORCA wrist 1e-3 (the arm takes the pitch). Tuned in the sim: closing the hand over 1 s
        with the palm points fixed moves the flange < 0.2 mm."""
        super().__init__(T_flange_mount, posture_weight=posture_weight, hand_posture_weight=hand_posture_weight,
                         **kwargs)
        self.w[WRIST] = wrist_weight
        self.limit_margin, self.limit_weight = limit_margin, limit_weight
        self.hand_ik = HandIK(self.orca)
        self.R_palm_wf = palm_alignment(self.orca)

    def seed_fingers(self, targets, q):
        """q with its finger joints from HandIK (per finger, restarts from fixed seeds when stuck), the fingertip
        targets taken into the palm frame built from the palm targets (RobotHand.solve's split step). The whole-body
        LM alone stalls where a finger is straight (singular: the thumb when the hand opens), so it starts here."""
        try:
            T = palm_from_keypoints(targets, self.R_palm_wf)
        except ValueError:   # NaN or degenerate palm targets: keep the warm start
            return q
        tips = (targets[:5] - T[:3, 3]) @ T[:3, :3]
        q = q.copy()
        res = self.hand_ik.solve(tips, q_start=q[N_ARM:], wrist_q=q[WRIST])
        q[N_ARM:] = res.q
        return q

    def keypoints(self, q):
        """(8, 3) keypoints in the base frame for q (24,), KEYPOINTS order."""
        q = np.asarray(q, dtype=np.float64)
        T = self.palm_pose(q)
        out = np.zeros((8, 3))
        for k, (finger, i) in _POINT_ON_CHAIN.items():
            p = np.zeros(3) if finger is None else self.orca.finger_points(finger, q[N_ARM:])[i]
            out[k] = T[:3, :3] @ p + T[:3, 3]
        return out

    def _chain_point(self, finger, qh, i):
        """Point i along `finger`'s chain (OrcaHand.finger_points order) in the palm frame, and its Jacobian
        (3, n joints of that finger) in the palm frame."""
        chain = self.orca.chain[finger]
        n = len(chain) if i == -1 else i + 1
        T, origins, axes, cols = np.eye(4), [], [], []
        for k, j in enumerate(chain[:n]):
            T = T @ j.origin
            if k == n - 1:
                break
            if j.type == "revolute":
                origins.append(T[:3, 3].copy())
                axes.append(T[:3, :3] @ j.axis)
                cols.append(self.orca.joint_index[j.name])
                R = np.eye(4)
                R[:3, :3] = axis_angle_matrix(j.axis, qh[self.orca.joint_index[j.name]])
                T = T @ R
        p = T[:3, 3].copy()
        J = np.stack([np.cross(a, p - o) for a, o in zip(axes, origins)], axis=1) if cols else np.zeros((3, 0))
        return p, J, np.array(cols, dtype=int)

    def _points_and_jacobian(self, q):
        J_arm, T_wf = self.panda.jacobian(q[:N_ARM])
        T_wp = T_wf @ self._flange_to_palm(q[WRIST])
        h = 1e-6
        T_wp2 = T_wf @ self._flange_to_palm(q[WRIST] + h)
        R, qh = T_wp[:3, :3], q[N_ARM:]
        pts, J = np.zeros((8, 3)), np.zeros((24, N))
        for k, (finger, i) in _POINT_ON_CHAIN.items():
            if finger is None:
                p_palm, Jf, cols = np.zeros(3), np.zeros((3, 0)), np.zeros(0, dtype=int)
            else:
                p_palm, Jf, cols = self._chain_point(finger, qh, i)
            p = R @ p_palm + T_wp[:3, 3]
            pts[k] = p
            rows = slice(3 * k, 3 * k + 3)
            J[rows, :N_ARM] = J_arm[:3] + np.cross(J_arm[3:].T, p - T_wf[:3, 3]).T
            if len(cols):
                J[rows, N_ARM + cols] = R @ Jf
            J[rows, WRIST] += (T_wp2[:3, :3] @ p_palm + T_wp2[:3, 3] - p) / h
        return pts, J

    def solve_keypoints(self, targets, weights, q_start, q_rest=None, lock=None, seed_fingers=True):
        """targets: (8, 3) keypoints in the base frame (KEYPOINTS order; a NaN row is ignored). weights: (8,).
        seed_fingers: start the finger joints from HandIK in the palm frame of the targets (see seed_fingers).
        Returns ArmHandIKResult with error = (8,) distance of each keypoint to its target."""
        targets = np.asarray(targets, dtype=np.float64)
        if targets.shape != (8, 3):
            raise ValueError(f"targets must be (8, 3), got {targets.shape}")
        w = np.where(np.isfinite(targets).all(1), np.asarray(weights, dtype=np.float64), 0.0)
        tg = np.where(np.isfinite(targets), targets, 0.0)
        sw = np.repeat(np.sqrt(w), 3)
        lower, upper = self.lower.copy(), self.upper.copy()
        for i, v in (lock or {}).items():
            lower[i] = upper[i] = np.clip(v, self.lower[i], self.upper[i])
        q = np.clip(np.asarray(q_start, dtype=np.float64), lower, upper)
        q_rest = q.copy() if q_rest is None else np.asarray(q_rest, dtype=np.float64)
        if seed_fingers and np.isfinite(targets).all():
            q = np.clip(self.seed_fingers(targets, q), lower, upper)
        it = 0
        for it in range(1, self.max_iters + 1):
            pts, J = self._points_and_jacobian(q)
            e = (tg - pts).reshape(-1)
            if np.max(np.linalg.norm((tg - pts)[w > 0], axis=1), initial=0.0) < self.tol:
                break
            # joint-limit penalty as extra residual rows: push arm joints out of the last limit_margin of their range
            lo_gap, hi_gap = q - lower, upper - q
            push = np.where(lo_gap < self.limit_margin, self.limit_margin - lo_gap, 0.0) \
                - np.where(hi_gap < self.limit_margin, self.limit_margin - hi_gap, 0.0)
            push[lower == upper] = 0.0
            push[N_ARM:] = 0.0
            sl = np.sqrt(self.limit_weight)
            Jx = np.vstack([J * sw[:, None], sl * np.eye(N)[push != 0]])
            ex = np.concatenate([e * sw, sl * push[push != 0]])
            q_new = np.clip(q + self._step(Jx, ex, q, lower, upper, q_rest), lower, upper)
            step = np.max(np.abs(q_new - q))
            q = q_new
            if step < 1e-7:
                break
        return ArmHandIKResult(q, np.linalg.norm(targets - self.keypoints(q), axis=1), it)

"""The robot hand's keypoints and keypoint targets -> robot commands (numpy only).

Keypoints are the hand points of the training data, in its order (dataset HAND_JOINTS = Aria landmarks
0-4, 5, 8, 17): 5 fingertips (thumb..pinky), wrist, index knuckle, pinky knuckle. On the ORCA: fingertip = the
URDF `<finger>_fingertip` point, wrist = the palm origin (the wrist joint), knuckle = the finger's MCP joint.
A 5-keypoint policy uses the first five.

Frames: the controller commands the flange (arm_kinematics.FLANGE, frame contract.ARM_FRAME = robot base); the
ORCA hangs off it through the adapter plate (station.yaml arm.T_flange_mount) and its forearm:
    T_base_palm = T_base_flange @ flange_to_palm(T_flange_mount, wrist)
Ported from the tele-op branch (arm_retarget.py, retarget.py), where the 45 deg plate yaw was confirmed by eye
at the robot. That the URDF's joint signs/zeros match orca_core's is still unverified (CLAUDE.md).
"""
import numpy as np

from . import hand
from .hand_ik import HandIK
from .orca_kinematics import FINGERS, URDF_PATH, OrcaHand
from .transforms import matrix_to_quat, pose_to_matrix, wrist_frame
from .urdf import load_joints, rpy_matrix

KEYPOINT_NAMES = ("thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip", "wrist", "index_knuckle",
                  "pinky_knuckle")
WRIST, INDEX_KNUCKLE, PINKY_KNUCKLE = 5, 6, 7
# the knuckle (MCP) along OrcaHand.finger_points (thumb: cmc, abd, mcp, dip, tip; others: abd, mcp, pip, tip)
_KNUCKLE = {"thumb": 2, "index": 1, "middle": 1, "ring": 1, "pinky": 1}
_WRIST_I = hand.JOINT_NAMES.index("wrist")


def orca_mount_to_palm(model=None, wrist=0.0):
    """T_mount_palm (4x4): the palm frame seen from the ORCA's mount face (URDF link `mount`, centre of the
    forearm's flat bottom face) with the wrist joint at `wrist` (rad). At 0: palm origin 150.3 mm along the
    finger axis, axes aligned with the mount."""
    model = model or OrcaHand()
    T_root_mount = next(j.origin for j in load_joints(URDF_PATH) if j.child == "mount")
    q = np.zeros(hand.NUM_JOINTS)
    q[_WRIST_I] = wrist
    return np.linalg.inv(T_root_mount) @ model.transform("hand_root", "palm", q)


def flange_to_palm(T_flange_mount, wrist=0.0, model=None):
    """T_flange_palm (4x4) from station.yaml arm.T_flange_mount = [x, y, z, roll, pitch, yaw] (m, deg)."""
    v = np.asarray(T_flange_mount, dtype=np.float64)
    if v.shape != (6,):
        raise ValueError(f"T_flange_mount must be [x, y, z, roll, pitch, yaw], got {T_flange_mount!r}")
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(*np.deg2rad(v[3:]))
    T[:3, 3] = v[:3]
    return T @ orca_mount_to_palm(model, wrist)


def orca_keypoints(q, model=None, palm_fixed_knuckles=False):
    """(8, 3) keypoints in the palm frame for joint vector q (17,), KEYPOINT_NAMES order.

    The ORCA's MCP joints sit after its abduction joints, so its knuckles move (and the palm frame built from them
    tilts) when the index or pinky spreads; a human's don't. palm_fixed_knuckles: take them at zero abduction (fixed
    in the palm), as retarget.orca_to_human does."""
    model = model or OrcaHand()
    pts = np.zeros((8, 3))
    for i, f in enumerate(FINGERS):
        pts[i] = model.finger_points(f, q)[-1]
    qk = np.zeros(hand.NUM_JOINTS) if palm_fixed_knuckles else q
    pts[INDEX_KNUCKLE] = model.finger_points("index", qk)[_KNUCKLE["index"]]
    pts[PINKY_KNUCKLE] = model.finger_points("pinky", qk)[_KNUCKLE["pinky"]]
    return pts


def palm_alignment(model=None):
    """R_palm_wf (3x3): the wrist frame built from the ORCA's own wrist and index/pinky knuckles
    (transforms.wrist_frame, the construction used on human landmarks), in the palm frame, at q = 0. A few
    degrees from identity; palm_from_keypoints undoes it so human keypoints give ORCA palm axes."""
    k = orca_keypoints(np.zeros(hand.NUM_JOINTS), model)
    return wrist_frame(k[WRIST], k[INDEX_KNUCKLE], k[PINKY_KNUCKLE])[:3, :3]


def palm_from_keypoints(pts, R_palm_wf):
    """T_ref_palm (4x4) from (8, 3) keypoints in frame ref: origin at the wrist keypoint, ORCA palm axes."""
    T = wrist_frame(pts[WRIST], pts[INDEX_KNUCKLE], pts[PINKY_KNUCKLE])
    T[:3, :3] = T[:3, :3] @ R_palm_wf.T
    return T


def transform_points(T, P):
    P = np.asarray(P, dtype=np.float64)
    return P @ T[:3, :3].T + T[:3, 3]


class HandScaler:
    """Human <-> ORCA hand size, in the palm frame (linear and exactly invertible).

    human knuckle = s_palm * ORCA knuckle (about the wrist); human tip of finger f = H_f + s_f * (ORCA tip - K_f),
    K_f = the ORCA's knuckle of f at q = 0, H_f = the human's knuckle of f in the palm frame (default s_palm * K_f;
    retarget.fit_scaler measures it: human knuckles don't sit where the scaled ORCA's do, and anchoring a finger at
    the wrong knuckle makes the ORCA straighten or over-curl it to reach the tip). All scales 1 (the default) =
    identity. The palm axes built from scaled keypoints are unchanged (uniform scale about the wrist)."""

    def __init__(self, s_palm=1.0, s_finger=(1.0,) * 5, model=None, knuckles_human=None):
        self.s_palm = float(s_palm)
        self.s_finger = np.asarray(s_finger, dtype=np.float64).reshape(5)
        model = model or OrcaHand()
        q0 = np.zeros(hand.NUM_JOINTS)
        self.K = np.array([model.finger_points(f, q0)[_KNUCKLE[f]] for f in FINGERS])
        self.H = self.s_palm * self.K if knuckles_human is None else np.asarray(knuckles_human, dtype=np.float64).reshape(5, 3)

    @property
    def identity(self):
        return self.s_palm == 1.0 and np.all(self.s_finger == 1.0) and np.allclose(self.H, self.K)

    def orca_to_human(self, pts):
        pts = np.array(pts, dtype=np.float64)
        n = len(pts)
        pts[:5] = self.H + self.s_finger[:, None] * (pts[:5] - self.K)
        if n > 5:
            pts[5:] = self.s_palm * pts[5:]
        return pts

    def human_to_orca(self, pts):
        pts = np.array(pts, dtype=np.float64)
        n = len(pts)
        pts[:5] = self.K + (pts[:5] - self.H) / self.s_finger[:, None]
        if n > 5:
            pts[5:] = pts[5:] / self.s_palm
        return pts


class RobotHand:
    """The mounted ORCA: its keypoints from the measured state, and keypoint targets -> commands."""

    def __init__(self, T_flange_mount, scaler=None, ik=None, wrist_q=0.0, palm_offset=None, model=None):
        """T_flange_mount: station.yaml arm.T_flange_mount. wrist_q: the ORCA wrist angle to command (rad).
        palm_offset: optional 4x4 applied to the palm pose built from target keypoints (human wrist landmark
        vs the ORCA wrist joint)."""
        self.model = model or OrcaHand()
        self.T_flange_mount = list(T_flange_mount)
        self.scaler = scaler or HandScaler(model=self.model)
        self.ik = ik or HandIK(self.model)
        self.wrist_q = float(wrist_q)
        self.palm_offset = np.eye(4) if palm_offset is None else np.asarray(palm_offset, dtype=np.float64)
        self.R_palm_wf = palm_alignment(self.model)
        self._T_flange_palm = {}

    def flange_to_palm(self, wrist):
        key = round(float(wrist), 6)
        if key not in self._T_flange_palm:
            if len(self._T_flange_palm) > 256:
                self._T_flange_palm.clear()
            self._T_flange_palm[key] = flange_to_palm(self.T_flange_mount, key, self.model)
        return self._T_flange_palm[key]

    def palm_pose(self, flange_pos, flange_quat, q):
        """T_base_palm (4x4) from the flange pose and the measured joints (uses the measured wrist angle)."""
        return pose_to_matrix(flange_pos, flange_quat) @ self.flange_to_palm(q[_WRIST_I])

    def keypoints(self, flange_pos, flange_quat, q, human=True):
        """(8, 3) keypoints in the robot base frame. human: through HandScaler.orca_to_human (what a policy
        trained on human hands should see)."""
        pts = orca_keypoints(q, self.model)
        if human:
            pts = self.scaler.orca_to_human(pts)
        return transform_points(self.palm_pose(flange_pos, flange_quat, q), pts)

    def solve(self, targets, q_prev, T_base_palm=None):
        """Keypoint targets (K, 3) in the base frame -> (flange_pos, flange_quat, hand_q (17,), tip errors (5,) m).

        K = 8: the palm pose comes from the targets' wrist and knuckles. K = 5 (fingertips only): pass
        T_base_palm (e.g. the current palm pose: the arm holds, only the fingers move). Fingertips are moved into
        that palm frame, scaled to the ORCA (HandScaler.human_to_orca) and solved with HandIK (warm start
        q_prev). The flange follows the palm through the mount at the commanded wrist angle."""
        targets = np.asarray(targets, dtype=np.float64)
        if len(targets) >= 8:
            T_base_palm = palm_from_keypoints(targets, self.R_palm_wf) @ self.palm_offset
        elif T_base_palm is None:
            raise ValueError("fingertip-only targets need T_base_palm (the palm pose to keep)")
        pts_palm = self.scaler.human_to_orca(transform_points(np.linalg.inv(T_base_palm), targets[:8]))
        res = self.ik.solve(pts_palm[:5], q_start=q_prev, wrist_q=self.wrist_q)
        T_base_flange = T_base_palm @ np.linalg.inv(self.flange_to_palm(self.wrist_q))
        return T_base_flange[:3, 3].copy(), matrix_to_quat(T_base_flange[:3, :3]), res.q, res.error


class PalmTriangleHand:
    """The arm + ORCA forearm + palm as one rigid body, the fingers apart (no weights, no whole-body IK).

    The body's control frame is the palm triangle: origin at the centroid of the wrist and the index/pinky knuckle
    keypoints, axes from transforms.wrist_frame on those three points (the palm axes: +z towards the knuckles, +x
    index -> pinky, +y out of the palm). The ORCA wrist joint is held at `wrist_deg` (default -65: with the forearm
    angled down, the palm hangs level), so the flange follows the triangle rigidly. Each finger is solved on its own
    from its fingertip target in the palm frame (HandIK).

    On the ORCA the triangle is taken at q = 0 (knuckles at zero abduction), so it is fixed in the palm.

    Pitch split (`split_pitch`): the ORCA wrist turns the palm about its own index-pinky axis (`pitch_axis`, in the
    triangle frame; + = fingertips towards the palm side). A pitch about that axis goes to the wrist first, as far
    as its range allows; the rest stays in the triangle orientation, so the flange pose (`flange_for` at that wrist
    angle) makes the arm take it. At -65 deg the wrist is at its lower limit: fingertips-towards-palm pitch has
    100 deg of wrist, the other way is all arm.
    """

    def __init__(self, T_flange_mount, wrist_deg=-65.0, scaler=None, ik=None, model=None):
        self.model = model or OrcaHand()
        self.wrist_q = float(np.deg2rad(wrist_deg))
        self.scaler = scaler or HandScaler(model=self.model)
        self.ik = ik or HandIK(self.model)
        k = orca_keypoints(np.zeros(hand.NUM_JOINTS), self.model)
        self.T_palm_tri = wrist_frame(k[WRIST], k[INDEX_KNUCKLE], k[PINKY_KNUCKLE])
        self.T_palm_tri[:3, 3] = k[[WRIST, INDEX_KNUCKLE, PINKY_KNUCKLE]].mean(0)
        self.T_flange_mount = list(T_flange_mount)
        self.T_flange_palm = flange_to_palm(T_flange_mount, self.wrist_q, self.model)
        self.T_flange_tri = self.T_flange_palm @ self.T_palm_tri
        self.wrist_lo, self.wrist_hi = (float(np.deg2rad(v)) for v in hand.ROM_DEG["wrist"])
        # the wrist's rotation axis in the triangle frame: R_flange_palm(w + d) = R_flange_palm(w) @ Rot(a, d)
        d = 1e-6
        R0 = flange_to_palm(T_flange_mount, 0.0, self.model)[:3, :3]
        R = R0.T @ flange_to_palm(T_flange_mount, d, self.model)[:3, :3]
        a = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * d)
        self.pitch_axis = self.T_palm_tri[:3, :3].T @ (a / np.linalg.norm(a))
        self._tri = {}

    def T_flange_tri_at(self, wrist_q):
        key = round(float(wrist_q), 9)
        if key not in self._tri:
            if len(self._tri) > 512:
                self._tri.clear()
            self._tri[key] = flange_to_palm(self.T_flange_mount, key, self.model) @ self.T_palm_tri
        return self._tri[key]

    def split_pitch(self, pitch):
        """pitch (rad, about pitch_axis, from the held wrist angle) -> (wrist angle to command, pitch left for the
        arm): the wrist takes what its range of motion allows."""
        w = float(np.clip(self.wrist_q + pitch, self.wrist_lo, self.wrist_hi))
        return w, pitch - (w - self.wrist_q)

    @staticmethod
    def triangle_pose(pts):
        """T_ref_tri (4x4) from (>= 8, 3) keypoints in frame ref."""
        T = wrist_frame(pts[WRIST], pts[INDEX_KNUCKLE], pts[PINKY_KNUCKLE])
        T[:3, 3] = pts[[WRIST, INDEX_KNUCKLE, PINKY_KNUCKLE]].mean(0)
        return T

    def flange_for(self, T_base_tri, wrist_q=None):
        """Flange (pos, quat (x, y, z, w)) that puts the palm triangle at T_base_tri, the ORCA wrist at wrist_q
        (default: the held angle)."""
        T_ft = self.T_flange_tri if wrist_q is None else self.T_flange_tri_at(wrist_q)
        T = T_base_tri @ np.linalg.inv(T_ft)
        return T[:3, 3].copy(), matrix_to_quat(T[:3, :3])

    def triangle_from_flange(self, flange_pos, flange_quat):
        return pose_to_matrix(flange_pos, flange_quat) @ self.T_flange_tri

    def solve_fingers(self, tips_base, T_base_tri, q_prev, wrist_q=None):
        """Fingertip targets (5, 3) in the base frame, the palm at T_base_tri -> (hand q (17,), tip errors (5,) m).
        Human-sized targets go through HandScaler.human_to_orca (identity by default)."""
        T_base_palm = T_base_tri @ np.linalg.inv(self.T_palm_tri)
        tips = transform_points(np.linalg.inv(T_base_palm), tips_base)
        tips = self.scaler.human_to_orca(tips)[:5]
        res = self.ik.solve(tips, q_start=q_prev, wrist_q=self.wrist_q if wrist_q is None else wrist_q)
        return res.q, res.error

    def pitch_from_triangle(self, T_base_tri):
        """The palm's pitch (rad) relative to level: how far its knuckle direction (triangle +z, towards the
        fingers) points below the horizontal (+ = fingertips down, the wrist's flexion direction). The base frame's
        z is up (the Franka's base, gravity-aligned)."""
        return float(np.arcsin(np.clip(-T_base_tri[2, 2], -1.0, 1.0)))

    def solve(self, targets, q_prev, split_pitch=True):
        """8 keypoint targets in the base frame -> (flange_pos, flange_quat, hand q (17,), tip errors (5,) m).

        The palm triangle comes from the wrist and knuckle targets and the arm holds it rigidly; split_pitch: the
        palm's pitch below level (pitch_from_triangle) goes to the ORCA wrist first (from the held wrist angle, within
        its range) and the arm takes the rest; off: the wrist stays at the held angle. Either way the triangle lands
        on the targets (the flange pose accounts for the wrist angle)."""
        targets = np.asarray(targets, dtype=np.float64)
        T = self.triangle_pose(targets)
        wrist = self.split_pitch(self.pitch_from_triangle(T))[0] if split_pitch else self.wrist_q
        pos, quat = self.flange_for(T, wrist)
        q, err = self.solve_fingers(targets[:5], T, q_prev, wrist_q=wrist)
        return pos, quat, q, err

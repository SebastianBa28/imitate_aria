"""The robot hand's keypoints and keypoint targets -> robot commands (numpy only).

Keypoints are the hand points of the training data, in its order (dataset HAND_JOINTS = Aria landmarks
0-4, 5, 8, 17): 5 fingertips (thumb..pinky), wrist, index knuckle, pinky knuckle. On the ORCA: fingertip = the
URDF `<finger>_fingertip` point, wrist = the palm origin (the wrist joint), knuckle = the finger's MCP joint.
A 5-keypoint policy uses the first five.

Keypoint targets -> commands (RobotHand.solve, ported from the simulation branch's PalmTriangleHand): the arm, the
ORCA forearm and the palm move as one rigid body whose control frame is the palm triangle (centroid of the wrist and
index/pinky knuckle keypoints, wrist_frame axes); each finger is solved on its own from its fingertip (HandIK). The ORCA
wrist is held at -65 deg (palm level with the forearm angled down) and takes the palm's pitch first, the arm the rest.
On the 54 robot-frame demos that makes 74 % of the implied flange poses reachable by the Panda (41 % at wrist 0).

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
from .transforms import matrix_to_quat, pose_to_matrix, quat_to_matrix, wrist_frame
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


def mount_matrix(T_flange_mount):
    """T_flange_mount (4x4) from station.yaml arm.T_flange_mount = [x, y, z, roll, pitch, yaw] (m, deg, URDF rpy)."""
    v = np.asarray(T_flange_mount, dtype=np.float64)
    if v.shape != (6,):
        raise ValueError(f"T_flange_mount must be [x, y, z, roll, pitch, yaw], got {T_flange_mount!r}")
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(*np.deg2rad(v[3:]))
    T[:3, 3] = v[:3]
    return T


def flange_to_palm(T_flange_mount, wrist=0.0, model=None):
    """T_flange_palm (4x4) from station.yaml arm.T_flange_mount = [x, y, z, roll, pitch, yaw] (m, deg)."""
    return mount_matrix(T_flange_mount) @ orca_mount_to_palm(model, wrist)


def orca_keypoints(q, model=None):
    """(8, 3) keypoints in the palm frame for joint vector q (17,), KEYPOINT_NAMES order."""
    model = model or OrcaHand()
    pts = np.zeros((8, 3))
    for i, f in enumerate(FINGERS):
        pts[i] = model.finger_points(f, q)[-1]
    pts[INDEX_KNUCKLE] = model.finger_points("index", q)[_KNUCKLE["index"]]
    pts[PINKY_KNUCKLE] = model.finger_points("pinky", q)[_KNUCKLE["pinky"]]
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

    human knuckle = s_palm * ORCA knuckle (about the wrist); human tip of finger f = s_palm * K_f + s_f * (ORCA tip
    - K_f), K_f = the ORCA's knuckle of f at q = 0. All scales 1 (the default) = identity. The palm axes built
    from scaled keypoints are unchanged (uniform scale about the wrist)."""

    def __init__(self, s_palm=1.0, s_finger=(1.0,) * 5, model=None):
        self.s_palm = float(s_palm)
        self.s_finger = np.asarray(s_finger, dtype=np.float64).reshape(5)
        model = model or OrcaHand()
        q0 = np.zeros(hand.NUM_JOINTS)
        self.K = np.array([model.finger_points(f, q0)[_KNUCKLE[f]] for f in FINGERS])

    @property
    def identity(self):
        return self.s_palm == 1.0 and np.all(self.s_finger == 1.0)

    def orca_to_human(self, pts):
        pts = np.array(pts, dtype=np.float64)
        n = len(pts)
        pts[:5] = self.s_palm * self.K + self.s_finger[:, None] * (pts[:5] - self.K)
        if n > 5:
            pts[5:] = self.s_palm * pts[5:]
        return pts

    def human_to_orca(self, pts):
        pts = np.array(pts, dtype=np.float64)
        n = len(pts)
        pts[:5] = self.K + (pts[:5] - self.s_palm * self.K) / self.s_finger[:, None]
        if n > 5:
            pts[5:] = pts[5:] / self.s_palm
        return pts


def _kabsch(A, B):
    """(R, t) minimising sum |R a + t - b|^2 over corresponding rows of A, B (N, 3)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


class RobotHand:
    """The mounted ORCA: its keypoints from the measured state, and keypoint targets -> commands.

    Fixed wrist: the policy never moves the ORCA wrist; it is commanded at wrist_q (hand.NEUTRAL, the middle of its
    range) and the arm takes the palm's whole orientation, pitch included. The flange pose is derived from the target
    palm pose through arm.T_flange_mount (bracket + adapter) and the wrist at its actual (measured) angle."""

    def __init__(self, T_flange_mount, scaler=None, ik=None, wrist_q=None, palm_offset=None, model=None,
                 free_wrist_ref=None):
        """T_flange_mount: station.yaml arm.T_flange_mount. wrist_q: the fixed ORCA wrist angle (rad, default
        hand.NEUTRAL). palm_offset: optional 4x4 applied to the palm pose built from target keypoints (human wrist
        landmark vs the ORCA wrist joint). free_wrist_ref: None = fixed wrist (always wrist_q); a flange quaternion
        (x, y, z, w; e.g. arm.home's) = free wrist: solve() picks, within the wrist's ROM, the angle that keeps the
        flange orientation closest to this one (at that reference pose: wrist_q), so the wrist takes palm rotation
        before the arm does. No state: the same targets always give the same wrist."""
        self.model = model or OrcaHand()
        self.T_flange_mount = list(T_flange_mount)
        self.scaler = scaler or HandScaler(model=self.model)
        self.ik = ik or HandIK(self.model)
        self.wrist_q = float(hand.NEUTRAL_RAD[_WRIST_I] if wrist_q is None else wrist_q)
        self.wrist_index = _WRIST_I
        self.palm_offset = np.eye(4) if palm_offset is None else np.asarray(palm_offset, dtype=np.float64)
        self.R_palm_wf = palm_alignment(self.model)
        # the palm triangle in the palm frame, at q = 0 (knuckles at zero abduction: fixed in the palm)
        self.T_palm_tri = self.triangle_pose(orca_keypoints(np.zeros(hand.NUM_JOINTS), self.model))
        self._T_flange_palm = {}
        self.R_flange_ref = None if free_wrist_ref is None else quat_to_matrix(np.asarray(free_wrist_ref, np.float64))
        self._wrist_grid = None

    def flange_to_palm(self, wrist):
        key = round(float(wrist), 6)
        if key not in self._T_flange_palm:
            if len(self._T_flange_palm) > 256:
                self._T_flange_palm.clear()
            self._T_flange_palm[key] = flange_to_palm(self.T_flange_mount, key, self.model)
        return self._T_flange_palm[key]

    def free_wrist(self, R_base_palm):
        """The wrist angle (rad, within its ROM, 0.25 deg grid) whose flange orientation for this palm orientation
        is closest to the reference (free_wrist_ref). R_flange = R_palm R_flange_palm(w)^T; closeness =
        trace(R_ref^T R_flange) = sum((R_ref^T R_palm) * R_flange_palm(w))."""
        if self._wrist_grid is None:
            lo, hi = np.deg2rad(hand.ROM_DEG["wrist"])
            ws = np.arange(lo, hi + 1e-9, np.deg2rad(0.25))
            self._wrist_grid = (ws, np.stack([flange_to_palm(self.T_flange_mount, w, self.model)[:3, :3] for w in ws]))
        ws, R_fp = self._wrist_grid
        M = self.R_flange_ref.T @ R_base_palm
        return float(ws[np.argmax(np.einsum("ij,nij->n", M, R_fp))])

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

    @staticmethod
    def triangle_pose(pts):
        """T_ref_tri (4x4) from (>= 8, 3) keypoints in frame ref: wrist_frame axes (+z towards the knuckles, +x
        index -> pinky, +y out of the palm), origin at the centroid of the wrist and index/pinky knuckles."""
        T = wrist_frame(pts[WRIST], pts[INDEX_KNUCKLE], pts[PINKY_KNUCKLE])
        T[:3, 3] = np.asarray(pts, dtype=np.float64)[[WRIST, INDEX_KNUCKLE, PINKY_KNUCKLE]].mean(0)
        return T

    def solve(self, targets, q_prev, T_base_palm=None, wrist_meas=None):
        """Keypoint targets (K, 3) in the base frame -> (flange_pos, flange_quat, hand_q (17,), tip errors (5,) m).

        K = 8: the palm pose comes from the wrist and knuckle targets (the palm triangle), its whole orientation
        included; the flange pose puts the palm there through arm.T_flange_mount at the wrist's actual angle
        (wrist_meas, the measured wrist, else the fixed wrist_q), so the arm takes all of the pitch; with a free
        wrist (free_wrist_ref) the wrist is commanded at free_wrist(palm) and the flange placed for that angle. K = 5 (fingertips
        only): pass T_base_palm (e.g. the current palm pose: the arm holds, only the fingers move). Either way the
        wrist is commanded at the fixed wrist_q. Fingertips are moved into the palm frame, scaled to the ORCA
        (HandScaler.human_to_orca) and solved finger by finger with HandIK (warm start q_prev)."""
        targets = np.asarray(targets, dtype=np.float64)
        if len(targets) >= 8:
            # the triangle in the palm frame at the current finger abduction (the knuckles move a little with it)
            q_ref = np.asarray(q_prev, dtype=np.float64) if q_prev is not None and np.isfinite(q_prev).all() else None
            T_palm_tri = self.T_palm_tri if q_ref is None else self.triangle_pose(orca_keypoints(q_ref, self.model))
            T_base_palm = self.triangle_pose(targets) @ np.linalg.inv(T_palm_tri) @ self.palm_offset
        elif T_base_palm is None:
            raise ValueError("fingertip-only targets need T_base_palm (the palm pose to keep)")
        wrist_cmd = self.wrist_q
        wrist_geom = self.wrist_q if wrist_meas is None or not np.isfinite(wrist_meas) else float(wrist_meas)
        if self.R_flange_ref is not None and len(targets) >= 8:
            # free wrist: the flange is placed for the commanded wrist angle (where the wrist is going)
            wrist_cmd = wrist_geom = self.free_wrist(T_base_palm[:3, :3])
        pts_palm = self.scaler.human_to_orca(transform_points(np.linalg.inv(T_base_palm), targets[:8]))
        res = self.ik.solve(pts_palm[:5], q_start=q_prev, wrist_q=wrist_cmd)
        T_base_flange = T_base_palm @ np.linalg.inv(self.flange_to_palm(wrist_geom))
        return T_base_flange[:3, 3].copy(), matrix_to_quat(T_base_flange[:3, :3]), res.q, res.error

    def solve_tips(self, targets, q_prev, T_base_palm_init, wrist_meas=None, iters=3, tol=1e-4):
        """Fingertip-only retargeting: the flange pose AND the finger joints from the 5 fingertip targets alone
        (targets (>= 5, 3), base frame; rows 5+ (wrist, knuckles) are ignored). -> (flange_pos, flange_quat,
        hand_q (17,), tip errors (5,) m, T_base_palm).

        From T_base_palm_init (the starting palm pose: PointTrackPolicy passes the palm the wrist/knuckle targets
        give, fresh every tick, so nothing carries over between ticks): solve the fingers for the targets in that
        palm frame (HandIK, warm start q_prev), then alternate (a) the rigid palm pose that best puts the ORCA
        fingertips at those joints onto the targets (Kabsch, 5 points) and (b) the fingers again in the new palm
        frame, until the palm moves less than tol (m, at the fingertips) or `iters` rounds. Fingertips only decide
        the fit; the start only picks which of the (many) palm + finger combinations matching them is found.
        The wrist is commanded at the fixed wrist_q; the flange goes through arm.T_flange_mount at wrist_meas."""
        tgt = np.asarray(targets, dtype=np.float64)[:5]
        if not np.isfinite(tgt).all():
            raise ValueError("fingertip targets contain NaN")
        q = np.asarray(q_prev if q_prev is not None else hand.NEUTRAL_RAD, dtype=np.float64).copy()
        q[_WRIST_I] = self.wrist_q
        T = np.asarray(T_base_palm_init, dtype=np.float64).copy()

        def fingers(T, q):
            return self.ik.solve(self.scaler.human_to_orca(transform_points(np.linalg.inv(T), tgt)), q_start=q,
                                 wrist_q=self.wrist_q)
        res = fingers(T, q)
        q = res.q
        for _ in range(max(0, iters)):
            tgt_base = transform_points(T, self.scaler.human_to_orca(transform_points(np.linalg.inv(T), tgt)))
            tips = orca_keypoints(q, self.model)[:5]                  # palm frame, current fingers
            R, t = _kabsch(tips, tgt_base)
            T_new = np.eye(4)
            T_new[:3, :3], T_new[:3, 3] = R, t
            moved = np.abs(transform_points(T_new, tips) - transform_points(T, tips)).max()
            T = T_new
            res = fingers(T, q)
            q = res.q
            if moved < tol:
                break
        wrist_geom = self.wrist_q if wrist_meas is None or not np.isfinite(wrist_meas) else float(wrist_meas)
        T_base_flange = T @ np.linalg.inv(self.flange_to_palm(wrist_geom))
        return T_base_flange[:3, 3].copy(), matrix_to_quat(T_base_flange[:3, :3]), q, res.error, T

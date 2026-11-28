"""Operator's wrist (Aria landmarks) -> Franka flange target (numpy only).

The arm takes the wrist, the ORCA takes the fingers: the ORCA's own wrist joint stays at 0, the operator's palm
pose becomes the ORCA palm pose, and the flange follows through the fixed hand mount:
    T_world_flange = T_world_palm @ inv(T_flange_palm),   T_flange_palm = T_flange_mount @ T_mount_palm
(T_mount_palm from the ORCA URDF, wrist joint 0; T_flange_mount from the adapter's CAD, station.yaml
arm.T_flange_mount). The controller's end-effector pose is the flange (arm_kinematics).

Teleop is relative (Clutch): the glasses' odometry frame has an arbitrary origin and heading each session, so
at Start the operator's palm pose and the arm's flange pose are stored, and the arm then moves by the
operator's motion since Start. Odometry and robot world are both gravity-aligned (Z up), so only a heading is
unknown: robot +x = the horizontal direction the operator's fingers point at Start (+ heading_deg).
Modes: "position" (the flange keeps its Start orientation: then the hand mount does not matter, palm and flange
translate together) and "pose" (orientation too; needs T_flange_mount).
"""
import numpy as np

from . import hand
from .orca_kinematics import URDF_PATH, OrcaHand
from .retarget import INDEX_MCP, PINKY_MCP, WRIST, Retargeter
from .transforms import pose_to_matrix, quat_normalize, wrist_frame
from .urdf import axis_angle_matrix, load_joints, rpy_matrix


def orca_mount_to_palm(model=None, wrist=0.0):
    """T_mount_palm (4x4): the ORCA palm frame seen from its mount face (centre of the forearm's flat bottom face,
    URDF link `mount`), with the ORCA wrist joint at `wrist` (rad). At 0, for this model: the palm origin 150.3 mm
    along the finger axis, axes aligned with the mount. The wrist joint sits at the palm origin, so turning it
    rotates the palm about that point."""
    model = model or OrcaHand()
    T_root_mount = next(j.origin for j in load_joints(URDF_PATH) if j.child == "mount")
    q = np.zeros(hand.NUM_JOINTS)
    q[hand.JOINT_NAMES.index("wrist")] = wrist
    return np.linalg.inv(T_root_mount) @ model.transform("hand_root", "palm", q)


def flange_to_palm(T_flange_mount, wrist=0.0, model=None):
    """T_flange_palm (4x4) from station.yaml arm.T_flange_mount = [x, y, z, roll, pitch, yaw] (m, deg): the ORCA
    mount face in the flange frame (adapter plate), with the ORCA wrist joint at `wrist` (rad)."""
    v = np.asarray(T_flange_mount, dtype=np.float64)
    if v.shape != (6,):
        raise ValueError(f"T_flange_mount must be [x, y, z, roll, pitch, yaw], got {T_flange_mount!r}")
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(*np.deg2rad(v[3:]))
    T[:3, 3] = v[:3]
    return T @ orca_mount_to_palm(model, wrist)


def orca_wrist_axis(model=None):
    """Unit axis (3,) in the palm frame about which a positive ORCA wrist angle turns the palm (this model:
    -x, the knuckle line; + bends the fingers towards the palm side)."""
    R0, R1 = (orca_mount_to_palm(model, w)[:3, :3] for w in (0.0, 1e-3))
    dR = R0.T @ R1
    a = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
    return a / np.linalg.norm(a)


def twist_angle(R, axis):
    """Angle (rad, in (-pi, pi]) of the rotation R's twist about the unit axis (swing-twist decomposition): the
    part of R that is a rotation about that axis."""
    q = matrix_to_quat(R)
    return float(2.0 * np.arctan2(q[:3] @ axis, q[3])) if abs(q[3]) > 1e-12 or abs(q[:3] @ axis) > 1e-12 else 0.0


class OrcaWrist:
    """The ORCA wrist joint for Clutch: takes the operator's bend about its axis (clamped to its range), the arm
    takes the rest. T_flange_mount: station.yaml arm.T_flange_mount; lower/upper (rad): the joint's ROM."""

    def __init__(self, T_flange_mount, lower, upper, model=None):
        self.model = model or OrcaHand()
        self.T_flange_mount, self.lower, self.upper = T_flange_mount, lower, upper
        self.axis = orca_wrist_axis(self.model)

    def flange_to_palm(self, wrist):
        return flange_to_palm(self.T_flange_mount, wrist, self.model)


def palm_pose(landmarks, R_palm_wf):
    """T_ref_palm (4x4) of the operator's hand from (21, 3) landmarks in frame ref: origin at the wrist
    landmark, axes of the ORCA palm frame (the wrist frame from landmarks 5/8/17, turned by R_palm_wf =
    Retargeter.R_palm_wf so an ORCA-shaped hand matches the ORCA exactly). Raises ValueError on NaN/degenerate."""
    lm = np.asarray(landmarks, dtype=np.float64)
    T_ref_wf = wrist_frame(lm[WRIST], lm[INDEX_MCP], lm[PINKY_MCP])
    T = np.eye(4)
    T[:3, :3] = T_ref_wf[:3, :3] @ R_palm_wf.T
    T[:3, 3] = lm[WRIST]
    return T


def matrix_to_quat(R):
    """Rotation matrix -> quaternion (x, y, z, w)."""
    t = np.trace(R)
    if t > 0:
        s = 2 * np.sqrt(1 + t)
        q = np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4])
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = np.zeros(4)
        q[i] = s / 4
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
        q[3] = (R[k, j] - R[j, k]) / s
    return quat_normalize(q)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def heading_alignment(T_odom_palm, heading_deg=0.0):
    """R_world_odom: the rotation about Z that turns the horizontal direction of the palm's +z (the fingers) at
    this pose onto robot +x, then by heading_deg. Raises ValueError if the fingers point (nearly) straight up/down."""
    f = T_odom_palm[:3, 2]
    if np.hypot(f[0], f[1]) < 0.2:
        raise ValueError("fingers point straight up or down: point them towards the robot (horizontally) at Start")
    return rot_z(np.deg2rad(heading_deg) - np.arctan2(f[1], f[0]))


class Clutch:
    def __init__(self, mode="position", scale=1.0, heading_deg=0.0, T_flange_palm=None, orca_wrist=None):
        """mode: "position" or "pose". scale: operator translation -> robot translation. heading_deg: robot +x
        relative to where the fingers point at Start. T_flange_palm (4x4): hand mount (needed for "pose").
        orca_wrist (OrcaWrist): the operator's bend about the ORCA wrist axis (since Start) goes to the ORCA wrist
        joint (self.wrist, clamped to its range; any excess goes to the arm), the arm does the rest. Without it
        the ORCA wrist stays where it was and the arm does all of the rotation (pose mode)."""
        if mode not in ("position", "pose"):
            raise ValueError(f"mode must be position or pose, got {mode!r}")
        if mode == "pose" and T_flange_palm is None and orca_wrist is None:
            raise ValueError("pose mode needs the hand mount transform (station.yaml arm.T_flange_mount)")
        self.mode, self.scale, self.heading_deg, self.orca_wrist = mode, scale, heading_deg, orca_wrist
        self.T_flange_palm = np.eye(4) if T_flange_palm is None else np.asarray(T_flange_palm, dtype=np.float64)
        self.wrist = None      # ORCA wrist angle (rad) for the last target, with orca_wrist
        self.started = False

    def start(self, T_odom_palm, flange_pos, flange_quat, wrist0=0.0):
        """Store the operator's palm pose, the arm's flange pose and the ORCA wrist angle (rad) at Start."""
        self.R_wo = heading_alignment(T_odom_palm, self.heading_deg)
        self.T_odom_palm0 = np.asarray(T_odom_palm, dtype=np.float64).copy()
        self.T_world_flange0 = pose_to_matrix(np.asarray(flange_pos, dtype=np.float64), quat_normalize(flange_quat))
        if self.orca_wrist is not None:
            self.wrist0 = float(np.clip(wrist0, self.orca_wrist.lower, self.orca_wrist.upper))
            self.T_flange_palm = self.orca_wrist.flange_to_palm(self.wrist0)
            self.wrist = self.wrist0
        self.T_world_palm0 = self.T_world_flange0 @ self.T_flange_palm
        self.started = True

    def target(self, T_odom_palm):
        """Flange target (position (3,), quat (x, y, z, w)) for the operator's palm pose now; with orca_wrist the
        matching ORCA wrist angle is in self.wrist."""
        if not self.started:
            raise RuntimeError("Clutch.start first")
        dp = self.R_wo @ (T_odom_palm[:3, 3] - self.T_odom_palm0[:3, 3]) * self.scale
        R_odom = T_odom_palm[:3, :3]
        T_flange_palm, bend = self.T_flange_palm, 0.0
        if self.orca_wrist is not None:
            # the operator's wrist bend, measured in their own palm frame (a bend is a bend whichever way the hand
            # and the robot hand point), goes to the ORCA wrist; the rest of the rotation (swing) to the arm
            a = self.orca_wrist.axis
            d_body = self.T_odom_palm0[:3, :3].T @ R_odom
            bend = twist_angle(d_body, a)
            R_odom = self.T_odom_palm0[:3, :3] @ d_body @ axis_angle_matrix(a, -bend)   # bend removed
            self.wrist = float(np.clip(self.wrist0 + bend, self.orca_wrist.lower, self.orca_wrist.upper))
            T_flange_palm = self.orca_wrist.flange_to_palm(self.wrist)
        # the (remaining) rotation since Start, in world directions, applied to the ORCA palm; then the bend, in the
        # palm's own frame (whatever the ORCA wrist could not take stays with the arm)
        dR = self.R_wo @ (R_odom @ self.T_odom_palm0[:3, :3].T) @ self.R_wo.T
        R_palm = dR @ self.T_world_palm0[:3, :3]
        if self.orca_wrist is not None:
            R_palm = R_palm @ axis_angle_matrix(self.orca_wrist.axis, bend)
        if self.mode == "position":       # flange orientation fixed: palm (wrist joint) and flange translate together
            return self.T_world_flange0[:3, 3] + dp, matrix_to_quat(self.T_world_flange0[:3, :3])
        T_world_palm = np.eye(4)
        T_world_palm[:3, :3] = R_palm
        T_world_palm[:3, 3] = self.T_world_palm0[:3, 3] + dp
        T = T_world_palm @ np.linalg.inv(T_flange_palm)
        return T[:3, 3], matrix_to_quat(T[:3, :3])


def default_palm_alignment():
    """Retargeter.R_palm_wf of the default ORCA model (cached per process by the caller if needed)."""
    return Retargeter().R_palm_wf

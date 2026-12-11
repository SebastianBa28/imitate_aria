"""Shared by the station tools (policy plugin, capture, bag extraction) and the sim side: numpy only.

Plans (.npz, built by packages/sim/sim2real/plans.py in the sim env, played on the robot by s2r_policy.PlanPlayer):
    arm_pos (T, 3), arm_quat (T, 4) x y z w   flange target per policy tick, robot base frame; NaN row = hold
    hand_q (T, 17) rad, hand.JOINT_NAMES order;                                          NaN row = hold
    seg (T,) int (index into seg_names), trial (T,) int (-1 = none), capture (T,) int (0 = none, k = snapshot k)
    cube_rel (T,) bool: this tick's arm target is given for the cube at cube_nominal and is moved with the cube
        as the tracker sees it at the start of the tick's trial (grasp test)
    hz, test, seg_names, home (7), T_flange_mount (6), station_sha (sha256 of the station.yaml the plan was made
        for), cube_nominal (x, y, yaw rad), cube_tol (m, rad), notes

Logs (.npz, the same keys from the robot's bag (extract.py) and from the sim (sim_run.py)): see LOG_KEYS.
"""
import hashlib
from pathlib import Path

import numpy as np

# one log = one run of a plan. Every t_* is seconds from the run's first policy tick (Start)
LOG_KEYS = {
    "t_arm_cmd": "(N,) arm command times", "arm_cmd": "(N, 7) flange command x y z qx qy qz qw",
    "t_hand_cmd": "(N,)", "hand_cmd": "(N, 17) rad",
    "t_arm": "(N,)", "arm_pose": "(N, 7) measured flange pose",
    "t_arm_q": "(N,)", "arm_q": "(N, 7) rad, right_joint1..7",
    "t_hand": "(N,)", "hand_q": "(N, 17) rad", "hand_qd": "(N, 17) rad/s", "hand_effort": "(N, 17) mA (sim: N m)",
    "t_tick": "(N,) policy ticks", "tick": "(N,) plan row", "seg": "(N,)", "trial": "(N,)", "capture": "(N,)",
    "t_franka": "(N,)", "o_f_ext": "(N, 6) external wrench at the flange, base frame (N, N m)",
    "robot_mode": "(N,) franka_msgs ROBOT_MODE_*",
    "t_obj": "(N,)", "cube_pose": "(N, 7) cube centre + quat from the object points (NaN = none)",
    "tray_pose": "(N, 7)",
    "fit_cube": "(N,) FoundationPose fit (robot only)",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- quaternions (x, y, z, w) ---------------------------------------------------------------------------------
def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def quat_to_mat(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = 2 * np.sqrt(t + 1)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0] * 4
        q[i] = s / 4
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
        q[3] = (R[k, j] - R[j, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q) * (1 if q[3] >= 0 else -1)


def rotvec_to_quat(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return np.r_[np.sin(th / 2) * np.asarray(w) / th, np.cos(th / 2)]


def quat_angle_deg(a, b):
    return float(np.degrees(2 * np.arccos(np.clip(abs(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)), 0, 1))))


def slerp(a, b, s):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.dot(a, b) < 0:
        b = -b
    d = np.clip(np.dot(a, b), -1, 1)
    if d > 0.9995:
        q = a + s * (b - a)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - s) * th) * a + np.sin(s * th) * b) / np.sin(th)


def rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# --- objects from the tracker's slots --------------------------------------------------------------------------
def kabsch(P, Q):
    """R, t with Q ~ R P + t (rows = points)."""
    cp, cq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - cp).T @ (Q - cq))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cq - R @ cp


def object_pose(xyz, mesh_points, height):
    """FoundationPose's slots (the mesh points moved by its pose; NaN = none) -> (centre (3,), R (3, 3)) of the
    object, or None. The meshes' origin is the centre of their bottom face: centre = origin + R [0, 0, height / 2]."""
    ok = np.all(np.isfinite(xyz), axis=1)
    if ok.sum() < 10:
        return None
    R, t = kabsch(mesh_points[ok], xyz[ok])
    return t + R @ [0.0, 0.0, height / 2], R


def yaw_mod(R, period=np.pi / 2, ref=0.0):
    """The yaw of R's x axis about base z, taken modulo `period` (a cube: 90 deg) closest to ref."""
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return ref + (yaw - ref + period / 2) % period - period / 2

import numpy as np
import pytest

from imitate_common import hand
from imitate_common.arm_retarget import Clutch, matrix_to_quat, palm_pose, rot_z
from imitate_common.retarget import Retargeter, landmarks_from_orca
from imitate_common.transforms import pose_to_matrix, quat_angle, quat_to_matrix

R_PALM_WF = Retargeter().R_palm_wf
FLANGE0 = (np.array([0.45, 0.0, 0.30]), np.array([1.0, 0.0, 0.0, 0.0]))   # rwr start pose: gripper down


def operator_palm(yaw=0.0, pos=(0.4, 0.0, 1.2)):
    """T_odom_palm: fingers horizontal, pointing at yaw (rad) from odometry +x, palm facing sideways."""
    R0 = np.array([[0.0, 0, 1], [0, -1, 0], [1, 0, 0]])   # fingers (palm z) -> +x
    T = np.eye(4)
    T[:3, :3] = rot_z(yaw) @ R0
    T[:3, 3] = pos
    return T


def landmarks_at(T_odom_palm, q=None):
    q = np.zeros(hand.NUM_JOINTS) if q is None else q
    return landmarks_from_orca(q, scale=1.2, T_ref_palm=T_odom_palm)


def test_palm_pose_recovers_where_the_hand_is():
    T = operator_palm(yaw=0.7, pos=(0.1, 0.2, 1.3))
    q = np.zeros(hand.NUM_JOINTS)
    q[[6, 7, 9, 10]] = 0.6                       # curled fingers do not change the palm pose
    assert np.allclose(palm_pose(landmarks_at(T, q), R_PALM_WF), T, atol=1e-9)


def test_forward_along_the_fingers_moves_the_arm_along_plus_x_whatever_the_heading():
    for yaw in (0.0, 1.0, -2.5):                  # the operator may face any way in the glasses' frame
        c = Clutch("position", scale=1.0)
        T0 = operator_palm(yaw)
        c.start(palm_pose(landmarks_at(T0), R_PALM_WF), *FLANGE0)
        T1 = T0.copy()
        T1[:3, 3] += 0.05 * T0[:3, 2] + np.array([0, 0, 0.02])   # 5 cm along the fingers, 2 cm up
        pos, quat = c.target(palm_pose(landmarks_at(T1), R_PALM_WF))
        assert np.allclose(pos - FLANGE0[0], [0.05, 0.0, 0.02], atol=1e-9)
        assert quat_angle(quat, FLANGE0[1]) < 1e-9          # position mode: orientation stays


def test_scale_and_heading_offset():
    c = Clutch("position", scale=0.5, heading_deg=90.0)
    T0 = operator_palm(0.0)
    c.start(T0, *FLANGE0)
    T1 = T0.copy()
    T1[:3, 3] += [0.10, 0, 0]                    # 10 cm along the fingers
    pos, _ = c.target(T1)
    assert np.allclose(pos - FLANGE0[0], [0.0, 0.05, 0.0], atol=1e-9)   # half as far, turned by 90 deg


def test_pose_mode_turns_the_orca_palm_in_place():
    # a mount with an offset and a turn: the palm sits 12 cm out from the flange, rotated 45 deg about it
    T_flange_palm = pose_to_matrix(np.array([0.0, 0.03, 0.12]), np.array([0.0, 0.0, np.sin(np.pi / 8), np.cos(np.pi / 8)]))
    c = Clutch("pose", T_flange_palm=T_flange_palm)
    T0 = operator_palm(0.3)
    c.start(T0, *FLANGE0)
    pos, quat = c.target(T0)                      # no motion: the flange stays
    assert np.allclose(pos, FLANGE0[0], atol=1e-9) and quat_angle(quat, FLANGE0[1]) < 1e-9
    T1 = T0.copy()
    T1[:3, :3] = rot_z(np.deg2rad(30)) @ T0[:3, :3]   # operator turns the hand 30 deg about the vertical
    pos, quat = c.target(T1)
    T_world_palm = pose_to_matrix(pos, quat) @ T_flange_palm
    T_world_palm0 = pose_to_matrix(*FLANGE0) @ T_flange_palm
    assert np.allclose(T_world_palm[:3, 3], T_world_palm0[:3, 3], atol=1e-9)        # the palm stays put
    assert np.allclose(T_world_palm[:3, :3], rot_z(np.deg2rad(30)) @ T_world_palm0[:3, :3], atol=1e-9)


def test_refusals():
    with pytest.raises(ValueError):
        Clutch("pose")                            # no hand mount yet
    with pytest.raises(ValueError):
        Clutch("teleport")
    T = np.eye(4)                                 # palm z = fingers straight up
    with pytest.raises(ValueError):
        Clutch().start(T, *FLANGE0)
    with pytest.raises(RuntimeError):
        Clutch().target(operator_palm())


def test_matrix_to_quat_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        assert quat_angle(matrix_to_quat(quat_to_matrix(q)), q) < 1e-9


def test_hand_mount_matches_what_was_seen_at_the_robot():
    from imitate_common.arm_retarget import flange_to_palm, orca_mount_to_palm
    assert np.allclose(orca_mount_to_palm()[:3, 3], [0, 0, 0.1503], atol=1e-4)    # forearm face -> wrist joint
    T_flange_palm = flange_to_palm([0.0, 0.0, 0.008, 0.0, 0.0, 45.0])           # station.yaml arm.T_flange_mount
    T_world_palm = pose_to_matrix(*FLANGE0) @ T_flange_palm                      # gripper-down home
    palm_normal, fingers = T_world_palm[:3, 1], T_world_palm[:3, 2]
    assert np.allclose(fingers, [0, 0, -1], atol=1e-9)                           # hanging down
    assert np.allclose(palm_normal, [-1 / np.sqrt(2), -1 / np.sqrt(2), 0], atol=1e-9)  # towards the base, 45 deg right
    assert np.isclose(T_world_palm[2, 3], FLANGE0[0][2] - 0.1583, atol=1e-4)     # 8 mm plate + 150.3 mm forearm


MOUNT = [0.0, 0.0, 0.008, 0.0, 0.0, 45.0]                     # station.yaml arm.T_flange_mount


def _wrist_clutch(mode="pose"):
    from imitate_common.arm_retarget import OrcaWrist
    w = OrcaWrist(MOUNT, np.deg2rad(-65), np.deg2rad(35))     # hand.py wrist ROM
    return Clutch(mode, orca_wrist=w), w


def _rotated(T, axis_palm, deg):
    """The operator's palm T turned by deg about an axis given in its own (palm) frame, about the wrist point."""
    a = np.asarray(axis_palm, dtype=float) / np.linalg.norm(axis_palm)
    th = np.deg2rad(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
    T2 = T.copy()
    T2[:3, :3] = T[:3, :3] @ R
    return T2


def test_a_wrist_bend_goes_to_the_orca_wrist_and_the_arm_stays():
    c, w = _wrist_clutch()
    T0 = operator_palm(0.4)
    c.start(T0, *FLANGE0, wrist0=np.deg2rad(-20))             # ORCA wrist at its neutral
    pos, quat = c.target(_rotated(T0, w.axis, 30))            # bend 30 deg about the ORCA wrist axis
    assert np.isclose(np.degrees(c.wrist), 10.0, atol=1e-6)   # -20 + 30
    assert np.allclose(pos, FLANGE0[0], atol=1e-9) and quat_angle(quat, FLANGE0[1]) < 1e-9   # arm does not move


def test_beyond_the_orca_wrist_range_the_arm_takes_the_rest():
    c, w = _wrist_clutch()
    T0 = operator_palm(0.4)
    c.start(T0, *FLANGE0, wrist0=np.deg2rad(-20))
    target = _rotated(T0, w.axis, 70)                         # -20 + 70 = 50 > 35: 15 deg too far
    pos, quat = c.target(target)
    assert np.isclose(np.degrees(c.wrist), 35.0, atol=1e-6)
    # the ORCA palm still ends up exactly where the operator's motion puts it
    T_world_palm = pose_to_matrix(pos, quat) @ w.flange_to_palm(c.wrist)
    T_world_palm0 = pose_to_matrix(*FLANGE0) @ w.flange_to_palm(np.deg2rad(-20))
    expect_R = T_world_palm0[:3, :3] @ _rotated(np.eye(4), w.axis, 70)[:3, :3]
    assert np.allclose(T_world_palm[:3, :3], expect_R, atol=1e-9)
    assert np.allclose(T_world_palm[:3, 3], T_world_palm0[:3, 3], atol=1e-9)   # turning about the ORCA wrist point


def test_other_rotations_stay_with_the_arm():
    c, w = _wrist_clutch()
    T0 = operator_palm(0.4)
    c.start(T0, *FLANGE0, wrist0=0.0)
    pos, quat = c.target(_rotated(T0, [0, 0, 1], 25))         # twist about the fingers: the ORCA wrist cannot
    assert abs(c.wrist) < 1e-9
    assert quat_angle(quat, FLANGE0[1]) > np.deg2rad(20)      # the flange turns instead


def test_position_mode_also_bends_the_orca_wrist():
    c, w = _wrist_clutch("position")
    T0 = operator_palm(0.0)
    c.start(T0, *FLANGE0, wrist0=0.0)
    pos, quat = c.target(_rotated(T0, w.axis, -40))
    assert np.isclose(np.degrees(c.wrist), -40.0, atol=1e-6)
    assert quat_angle(quat, FLANGE0[1]) < 1e-9                # flange orientation still locked

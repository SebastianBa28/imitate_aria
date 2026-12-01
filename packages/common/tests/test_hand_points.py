import numpy as np

from imitate_common import hand
from imitate_common.hand_points import (HandScaler, RobotHand, flange_to_palm, orca_keypoints, orca_mount_to_palm,
                                        palm_alignment, palm_from_keypoints, transform_points)
from imitate_common.orca_kinematics import OrcaHand
from imitate_common.transforms import matrix_to_quat, pose_to_matrix, quat_angle, quat_to_matrix

MODEL = OrcaHand()
MOUNT = [0.0, 0.0, 0.008, 0.0, 0.0, 45.0]                    # station.yaml arm.T_flange_mount
FLANGE0 = (np.array([0.45, 0.0, 0.5]), np.array([1.0, 0.0, 0.0, 0.0]))   # gripper down
WRIST = hand.JOINT_NAMES.index("wrist")


def _random_q(rng, wrist=0.0):
    q = rng.uniform(hand.LOWER_RAD, hand.UPPER_RAD)
    q[WRIST] = wrist
    return q


def test_keypoints_are_the_fingertips_wrist_and_knuckles():
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = _random_q(rng)
        k = orca_keypoints(q, MODEL)
        assert np.allclose(k[:5], MODEL.fingertips(q), atol=1e-12)
        assert np.allclose(k[5], 0.0)                          # wrist = palm origin
        assert k[7, 0] > k[6, 0]                               # pinky knuckle on the +x side of the index one


def test_palm_from_the_orcas_own_keypoints_is_the_palm():
    R = palm_alignment(MODEL)
    angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    assert angle < 10                                          # a small, constant offset
    T = palm_from_keypoints(orca_keypoints(np.zeros(hand.NUM_JOINTS), MODEL), R)
    assert np.allclose(T, np.eye(4), atol=1e-9)


def test_hand_mount_matches_what_was_seen_at_the_robot():
    assert np.allclose(orca_mount_to_palm(MODEL)[:3, 3], [0, 0, 0.1503], atol=1e-4)
    T_world_palm = pose_to_matrix(*FLANGE0) @ flange_to_palm(MOUNT, 0.0, MODEL)
    assert np.allclose(T_world_palm[:3, 2], [0, 0, -1], atol=1e-9)                       # fingers hang down
    assert np.allclose(T_world_palm[:3, 1], [-1 / np.sqrt(2), -1 / np.sqrt(2), 0], atol=1e-9)
    assert np.isclose(T_world_palm[2, 3], FLANGE0[0][2] - 0.1583, atol=1e-4)


def test_matrix_to_quat_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        assert quat_angle(matrix_to_quat(quat_to_matrix(q)), q) < 1e-6


def test_scaler_round_trip_and_identity():
    pts = orca_keypoints(_random_q(np.random.default_rng(2)), MODEL)
    assert np.allclose(HandScaler(model=MODEL).orca_to_human(pts), pts)
    s = HandScaler(1.1, [1.05, 1.12, 1.08, 1.1, 0.95], MODEL)
    assert np.allclose(s.human_to_orca(s.orca_to_human(pts)), pts, atol=1e-12)
    assert np.allclose(s.human_to_orca(s.orca_to_human(pts[:5])), pts[:5], atol=1e-12)
    # uniform about the wrist: the palm axes don't change
    R = palm_alignment(MODEL)
    assert np.allclose(palm_from_keypoints(s.orca_to_human(pts), R)[:3, :3], palm_from_keypoints(pts, R)[:3, :3])


def test_predicting_where_the_hand_is_holds_still():
    """Keypoints read from the robot, fed back as targets, give the same flange pose and fingertips."""
    robot = RobotHand(MOUNT, scaler=HandScaler(1.1, [1.05, 1.1, 1.1, 1.1, 1.0], MODEL), model=MODEL)
    rng = np.random.default_rng(3)
    for _ in range(5):
        q = _random_q(rng, wrist=0.0)
        q[robot.model.joint_index["index_abd"]] = 0.0          # knuckles move with abduction: keep the palm exact
        q[robot.model.joint_index["pinky_abd"]] = 0.0
        pts = robot.keypoints(*FLANGE0, q)
        pos, quat, q_out, err = robot.solve(pts, q_prev=q)
        assert np.allclose(pos, FLANGE0[0], atol=1e-9)
        assert quat_angle(quat, FLANGE0[1]) < 1e-6
        assert np.nanmax(err) < 1e-3
        tips = transform_points(robot.palm_pose(pos, quat, q_out), MODEL.fingertips(q_out))
        assert np.allclose(tips, transform_points(robot.palm_pose(*FLANGE0, q), MODEL.fingertips(q)), atol=1e-3)


def test_fingertip_only_targets_keep_the_given_palm():
    robot = RobotHand(MOUNT, model=MODEL)
    q = _random_q(np.random.default_rng(4))
    T_palm = robot.palm_pose(*FLANGE0, q)
    pos, quat, _, err = robot.solve(robot.keypoints(*FLANGE0, q)[:5], q_prev=None, T_base_palm=T_palm)
    assert np.allclose(pos, FLANGE0[0], atol=1e-9) and quat_angle(quat, FLANGE0[1]) < 1e-6
    assert np.nanmax(err) < 2e-3

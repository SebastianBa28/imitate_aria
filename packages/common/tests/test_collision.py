import numpy as np

from imitate_common import hand
from imitate_common.arm_kinematics import READY_Q
from imitate_common.collision import CollisionModel, segment_distance

MOUNT = [0.0, 0.0, 0.008, 0.0, 0.0, 45.0]
TABLE_Z = -0.019


def test_segment_distance():
    a, b = np.zeros(3), np.array([1.0, 0, 0])
    assert np.isclose(segment_distance(a, b, np.array([0.5, 1, 0]), np.array([0.5, 2, 0])), 1.0)   # perpendicular
    assert np.isclose(segment_distance(a, b, np.array([2.0, 0, 0]), np.array([3.0, 0, 0])), 1.0)   # collinear
    assert np.isclose(segment_distance(a, b, np.array([0.2, 0, 0.5]), np.array([0.8, 0, 0.5])), 0.5)  # parallel
    assert np.isclose(segment_distance(a, a, b, b), 1.0)                                              # points


def test_rest_poses_are_clear():
    cm = CollisionModel(MOUNT, table_z=TABLE_Z)
    q_start = cm.panda.ik([0.45, 0.0, 0.40], [1.0, 0.0, 0.0, 0.0], iters=300)[0]
    for qa in (READY_Q, q_start):
        for qh in (hand.NEUTRAL_RAD, np.zeros(hand.NUM_JOINTS)):
            assert cm.slack(qa, qh)[0] >= 0.0


def test_hand_into_table_and_arm_folded_are_caught():
    cm = CollisionModel(MOUNT, table_z=TABLE_Z)
    # flange pointing down, low enough that the open hand reaches below the table top
    q_low = cm.panda.ik([0.45, 0.0, 0.25], [1.0, 0.0, 0.0, 0.0], iters=300)[0]
    d, what = cm.clearance(q_low, np.zeros(hand.NUM_JOINTS))
    assert d < 0 and what.endswith("/ table")
    # the hand folded back onto the forearm (the pose that made the sim's hand hit right_link4)
    q = READY_Q.copy()
    q[1], q[3], q[5] = 1.7, -0.3, 0.1
    d, what = cm.clearance(q, hand.NEUTRAL_RAD)
    assert d < cm.margin and "right_link" in what


def test_predict_arm_q_reaches_a_nearby_pose():
    cm = CollisionModel(MOUNT)
    q = READY_Q.copy()
    T = cm.panda.fk(q)
    target = T[:3, 3] + [0.01, -0.005, -0.01]
    from imitate_common.transforms import matrix_to_quat
    q2 = cm.predict_arm_q(q, target, matrix_to_quat(T[:3, :3]))
    assert np.linalg.norm(cm.panda.fk(q2)[:3, 3] - target) < 1e-3

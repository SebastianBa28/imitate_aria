import numpy as np

from imitate_common import hand
from imitate_common.arm_kinematics import Panda
from imitate_common.hand_points import PalmTriangleHand, RobotHand
from imitate_common.transforms import matrix_to_quat

MOUNT = [0.0, 0.0, 0.008, 0.0, 0.0, 45.0]
ABD = [hand.JOINT_NAMES.index(f"{f}_abd") for f in ("index", "middle", "ring", "pinky")]


def test_round_trip_holds_flange_and_fingertips():
    """The robot's own keypoints (wrist held at -65, no abduction) give back its flange pose and fingertips."""
    ph, rh, panda, rng = PalmTriangleHand(MOUNT), RobotHand(MOUNT), Panda(), np.random.default_rng(0)
    for _ in range(30):
        T = panda.fk(rng.uniform(panda.lower, panda.upper))
        pos, quat = T[:3, 3], matrix_to_quat(T[:3, :3])
        q = rng.uniform(hand.LOWER_RAD, hand.UPPER_RAD)
        q[0], q[ABD] = ph.wrist_q, 0.0
        p2, _, q2, err = ph.solve(rh.keypoints(pos, quat, q, human=False), hand.NEUTRAL_RAD, split_pitch=False)
        assert np.linalg.norm(p2 - pos) < 1e-6
        assert np.median(err) < 1e-3
        assert q2[0] == ph.wrist_q


def test_triangle_is_the_pivot():
    """Rotating the triangle target about its own centre keeps the measured triangle centre in place."""
    ph, rh = PalmTriangleHand(MOUNT), RobotHand(MOUNT)
    q = hand.NEUTRAL_RAD.copy()
    q[0], q[ABD] = ph.wrist_q, 0.0
    T = np.eye(4)
    T[:3, 3] = [0.5, 0.0, 0.2]
    c, s = np.cos(0.5), np.sin(0.5)
    T2 = T.copy()
    T2[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    for Tt in (T, T2):
        pos, quat = ph.flange_for(Tt)
        kp = rh.keypoints(pos, quat, q, human=False)
        np.testing.assert_allclose(ph.triangle_pose(kp)[:3, 3], Tt[:3, 3], atol=1e-9)


def test_pitch_goes_to_the_wrist_first():
    """Pitch about the wrist axis: the wrist takes it within its range (flange orientation unchanged), the arm the rest."""
    ph = PalmTriangleHand(MOUNT)
    T = np.eye(4)
    T[:3, 3] = [0.5, 0.0, 0.2]
    _, quat0 = ph.flange_for(T)
    for pitch_deg, wrist_deg, arm_deg in ((40, -25, 0), (100, 35, 0), (130, 35, 30), (-30, -65, -30)):
        w, rest = ph.split_pitch(np.deg2rad(pitch_deg))
        assert np.isclose(np.rad2deg(w), wrist_deg) and np.isclose(np.rad2deg(rest), arm_deg)
        a = np.deg2rad(pitch_deg)
        x, y, z = ph.pitch_axis
        c, s, C = np.cos(a), np.sin(a), 1 - np.cos(a)
        R = np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                      [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                      [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])
        Tp = T.copy()
        Tp[:3, :3] = R
        _, quat = ph.flange_for(Tp, w)
        flange_turn = 2 * np.rad2deg(np.arccos(min(1.0, abs(float(np.dot(quat, quat0))))))
        assert np.isclose(flange_turn, abs(arm_deg), atol=1e-4)


def test_solve_splits_pitch_and_lands_the_triangle():
    """From keypoints alone: a level palm keeps the wrist at -65; a palm pitched fingertips-down by 40 deg gets the
    wrist at -25 and the same flange orientation; either way the robot's keypoints match the targets."""
    ph, rh = PalmTriangleHand(MOUNT), RobotHand(MOUNT)
    level = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # palm down, fingers +x
    q = hand.NEUTRAL_RAD.copy()
    q[ABD] = 0.0
    quats = []
    for pitch_deg, wrist_deg in ((0, -65), (40, -25), (-20, -65)):
        a = np.deg2rad(pitch_deg)
        x, y, z = ph.pitch_axis
        c, s, C = np.cos(a), np.sin(a), 1 - np.cos(a)
        Rp = np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                       [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                       [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = level @ Rp, [0.55, 0.0, 0.2]
        q[0] = ph.split_pitch(a)[0]
        pos, quat = ph.flange_for(T, q[0])
        targets = rh.keypoints(pos, quat, q, human=False)          # what a policy would predict for that hand
        assert np.isclose(np.rad2deg(ph.pitch_from_triangle(ph.triangle_pose(targets))), pitch_deg, atol=1.0)
        p2, q2_quat, q2, _ = ph.solve(targets, hand.NEUTRAL_RAD)
        assert np.isclose(np.rad2deg(q2[0]), wrist_deg, atol=1.0)
        np.testing.assert_allclose(rh.keypoints(p2, q2_quat, q2, human=False)[5:], targets[5:], atol=1e-6)
        quats.append(q2_quat)
    assert abs(abs(float(np.dot(quats[0], quats[1]))) - 1.0) < 1e-4      # wrist took the 40 deg: flange unchanged

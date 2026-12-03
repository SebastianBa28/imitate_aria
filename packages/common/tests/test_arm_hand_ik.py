import numpy as np

from imitate_common import hand
from imitate_common.arm_hand_ik import N, N_ARM, ArmHandIK, KeypointIK, grasp_blend, keypoint_weights
from imitate_common.hand_points import RobotHand

MOUNT = [0.0, 0.0, 0.008, 0.0, 0.0, 45.0]


def _random_q(ik, rng, margin=0.3):
    return np.concatenate([rng.uniform(ik.panda.lower + margin, ik.panda.upper - margin),
                           rng.uniform(hand.LOWER_RAD, hand.UPPER_RAD)])


def test_fingertips_match_robot_hand():
    ik, rh, rng = ArmHandIK(MOUNT), RobotHand(MOUNT), np.random.default_rng(0)
    for _ in range(20):
        q = _random_q(ik, rng)
        pos, quat = ik.flange_pose(q)
        np.testing.assert_allclose(ik.fingertips(q), rh.keypoints(pos, quat, q[N_ARM:], human=False)[:5], atol=1e-7)


def test_jacobian_matches_finite_differences():
    ik, rng = ArmHandIK(MOUNT), np.random.default_rng(1)
    q = _random_q(ik, rng)
    tips, J = ik._tips_and_jacobian(q)
    for k in range(N):
        d = np.zeros(N)
        d[k] = 1e-6
        np.testing.assert_allclose(J[:, k], (ik.fingertips(q + d) - tips).reshape(-1) / 1e-6, atol=1e-5)


def test_warm_started_round_trip():
    ik, rng = ArmHandIK(MOUNT, posture_weight=0.0), np.random.default_rng(2)
    errs = []
    for _ in range(30):
        q_true = _random_q(ik, rng)
        q0 = np.clip(q_true + rng.normal(size=N) * 0.1, ik.lower, ik.upper)
        errs.append(ik.solve(ik.fingertips(q_true), q0).error.max())
    assert np.median(errs) < 1e-4 and np.percentile(errs, 90) < 1e-3


def test_locked_joint_and_limits():
    ik, rng = ArmHandIK(MOUNT), np.random.default_rng(3)
    q = _random_q(ik, rng)
    res = ik.solve(ik.fingertips(q) + [0.0, 0.0, 0.02], q, lock={N_ARM: 0.0})
    assert res.q[N_ARM] == 0.0
    assert np.all(res.q >= ik.lower - 1e-12) and np.all(res.q <= ik.upper + 1e-12)


def _start_q(ik):
    """Flange pointing down at (0.45, 0, 0.40), open hand, wrist 0."""
    q_arm = ik.panda.ik([0.45, 0.0, 0.40], [1.0, 0.0, 0.0, 0.0], iters=300)[0]
    q_hand = hand.NEUTRAL_RAD.copy()
    q_hand[hand.JOINT_NAMES.index("wrist")] = 0.0
    for f in ("index", "middle", "ring", "pinky"):
        q_hand[hand.JOINT_NAMES.index(f"{f}_mcp")] = q_hand[hand.JOINT_NAMES.index(f"{f}_pip")] = 0.0
    return np.concatenate([q_arm, q_hand])


def test_keypoints_and_jacobian():
    ik, rh, rng = KeypointIK(MOUNT), RobotHand(MOUNT), np.random.default_rng(4)
    q = _random_q(ik, rng)
    pos, quat = ik.flange_pose(q)
    np.testing.assert_allclose(ik.keypoints(q), rh.keypoints(pos, quat, q[N_ARM:], human=False), atol=1e-7)
    pts, J = ik._points_and_jacobian(q)
    for k in range(N):
        d = np.zeros(N)
        d[k] = 1e-6
        np.testing.assert_allclose(J[:, k], (ik.keypoints(q + d) - pts).reshape(-1) / 1e-6, atol=1e-5)


def test_closing_the_hand_keeps_the_arm():
    """Palm points fixed, fingers closing over 10 ticks: the flange stays put (the decoupling the 8 targets give)."""
    ik = KeypointIK(MOUNT)
    q0 = _start_q(ik)
    q_fist = q0.copy()
    for f in ("index", "middle", "ring", "pinky"):
        q_fist[N_ARM + hand.JOINT_NAMES.index(f"{f}_mcp")] = q_fist[N_ARM + hand.JOINT_NAMES.index(f"{f}_pip")] = 1.5
    q, f0 = q0.copy(), ik.flange_pose(q0)[0]
    for lam in np.linspace(0, 1, 11)[1:]:
        tg = ik.keypoints((1 - lam) * q0 + lam * q_fist)
        q = ik.solve_keypoints(tg, keypoint_weights(grasp_blend(tg)), q).q
        assert np.linalg.norm(ik.flange_pose(q)[0] - f0) < 1e-3


def test_grasp_weights_let_the_arm_help():
    """Fingertips 2 cm past straight fingers: grasp weights move the arm to reach them, free weights mostly don't."""
    ik = KeypointIK(MOUNT)
    q0 = _start_q(ik)
    tg = ik.keypoints(q0)
    tg[:5] += 0.02 * ik.palm_pose(q0)[:3, 2]
    free = ik.solve_keypoints(tg, keypoint_weights(0.0), q0)
    grasp = ik.solve_keypoints(tg, keypoint_weights(1.0), q0)
    assert grasp.error[:5].mean() < 0.5 * free.error[:5].mean()
    assert free.error[5:].mean() < grasp.error[5:].mean()

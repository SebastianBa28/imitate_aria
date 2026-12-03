import numpy as np

from imitate_common import hand
from imitate_common.arm_hand_ik import N, N_ARM, ArmHandIK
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

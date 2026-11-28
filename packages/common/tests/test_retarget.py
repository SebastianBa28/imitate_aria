import numpy as np
import pytest

from imitate_common import hand
from imitate_common.hand_ik import HandIK
from imitate_common.orca_kinematics import FINGERS, OrcaHand
from imitate_common.retarget import Retargeter, landmarks_from_orca

MODEL = OrcaHand()
ABD = [hand.JOINT_NAMES.index(j) for j in hand.JOINT_NAMES if j.endswith("_abd") and not j.startswith("thumb")]


def some_device_pose(seed=0):
    """A hand ~40 cm in front of and below the glasses, turned arbitrarily."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(3, 3))
    Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Q, [0.05, -0.25, 0.35]
    return T


def random_q(rng, abd_zero=True):
    q = rng.uniform(hand.LOWER_RAD, hand.UPPER_RAD)
    q[0] = 0.0                       # wrist: the arm takes it
    if abd_zero:
        q[ABD] = 0.0
    return q


@pytest.mark.parametrize("scale", [1.0, 1.25, 0.9])
def test_an_orca_shaped_hand_maps_onto_the_orcas_fingertips(scale):
    rng = np.random.default_rng(1)
    for k in range(5):
        q = random_q(rng)
        lm = landmarks_from_orca(q, scale=scale, T_ref_palm=some_device_pose(k))
        targets = Retargeter()(lm)
        assert np.allclose(targets, MODEL.fingertips(q), atol=1e-9)


def test_abduction_keeps_the_error_small():
    rng = np.random.default_rng(2)
    for k in range(10):
        q = random_q(rng, abd_zero=False)
        targets = Retargeter()(landmarks_from_orca(q, scale=1.2, T_ref_palm=some_device_pose(k)))
        assert np.max(np.linalg.norm(targets - MODEL.fingertips(q), axis=1)) < 0.015   # knuckles move with abd


def test_the_full_chain_recovers_the_joint_angles_through_ik():
    rng = np.random.default_rng(3)
    q = random_q(rng)
    lm = landmarks_from_orca(q, scale=1.15, T_ref_palm=some_device_pose(7))
    res = HandIK().solve(Retargeter()(lm), q_start=hand.NEUTRAL_RAD)
    assert np.max(res.error) < 2e-3
    assert np.allclose(MODEL.fingertips(res.q), MODEL.fingertips(q), atol=2e-3)


def test_finger_scales_converge_to_the_hand_size():
    rt = Retargeter(length_alpha=0.2)
    rng = np.random.default_rng(4)
    for k in range(40):
        rt(landmarks_from_orca(random_q(rng), scale=1.3, T_ref_palm=some_device_pose(k)))
    assert all(abs(v - 1 / 1.3) < 1e-6 for v in rt.scales().values())


def test_missing_or_degenerate_landmarks_raise():
    lm = landmarks_from_orca(np.zeros(hand.NUM_JOINTS))
    bad = lm.copy()
    bad[9] = np.nan
    with pytest.raises(ValueError):
        Retargeter()(bad)
    with pytest.raises(ValueError):
        Retargeter()(np.zeros((21, 3)))
    with pytest.raises(ValueError):
        Retargeter()(lm[:20])


def test_smoothing_lags_behind_a_step():
    rt = Retargeter(smoothing=0.5)
    a = landmarks_from_orca(np.zeros(hand.NUM_JOINTS))
    q = np.zeros(hand.NUM_JOINTS)
    q[[6, 7]] = 1.0                                   # curl the index
    b = landmarks_from_orca(q)
    t0 = rt(a)
    t1 = rt(b)
    expected = 0.5 * t0[1] + 0.5 * MODEL.fingertips(q)[1]
    assert np.allclose(t1[1], expected, atol=1e-9)
    assert FINGERS[1] == "index"


def test_mapped_landmarks_put_an_orca_shaped_hand_onto_the_orca():
    q = np.zeros(hand.NUM_JOINTS)
    q[[6, 7]] = 0.8
    rt = Retargeter()
    rt(landmarks_from_orca(q, scale=1.3, T_ref_palm=some_device_pose(3)))
    assert np.allclose(rt.mapped_landmarks(), landmarks_from_orca(q), atol=1e-9)

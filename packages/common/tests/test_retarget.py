import numpy as np

from imitate_common import hand
from imitate_common.hand_points import HandScaler, orca_keypoints
from imitate_common.human_hand import ANGLE_JOINTS, AngleMap, CHAINS_21, finger_lengths
from imitate_common.orca_kinematics import FINGERS, OrcaHand
from imitate_common.hand_ik import HandIK
from imitate_common.retarget import (HUMAN_LOWER_RAD, HUMAN_UPPER_RAD, REST_RAD, HumanToOrca, OneEuro, ThumbPrior, Weights,
                                     fit_scaler, orca_to_human)

MODEL = OrcaHand()
_J = {n: i for i, n in enumerate(hand.JOINT_NAMES)}


def orca_landmarks(q):
    """21 Aria-style landmarks on the ORCA at q (palm frame): its joints, the DIP halfway along the tip segment."""
    L = np.full((21, 3), np.nan)
    L[5] = 0.0
    th = MODEL.finger_points("thumb", q)          # cmc, abd, mcp, dip, tip
    L[6], L[7], L[0] = th[2], th[3], th[4]
    for k, f in enumerate(FINGERS[1:], start=1):
        p = MODEL.finger_points(f, q)             # abd, mcp, pip, tip
        m, pip, d, tip = CHAINS_21[f]
        L[m], L[pip], L[d], L[tip] = p[1], p[2], (p[2] + p[3]) / 2, p[3]
    L[20] = L[[5, 8, 17]].mean(0)
    return L


def natural_q(rng):
    q = REST_RAD + rng.normal(0, np.deg2rad(15), hand.NUM_JOINTS)
    q[0] = 0.0
    return np.clip(q, HUMAN_LOWER_RAD + 0.05, HUMAN_UPPER_RAD - 0.05)


def test_scaler_with_human_knuckles_is_invertible():
    rng = np.random.default_rng(0)
    s = HandScaler(0.9, rng.uniform(0.8, 1.1, 5), knuckles_human=rng.normal(0, 0.05, (5, 3)))
    pts = rng.normal(0, 0.1, (8, 3))
    assert np.allclose(s.human_to_orca(s.orca_to_human(pts)), pts)
    assert not s.identity and HandScaler().identity


def test_round_trip_through_human_keypoints():
    """orca_to_human then HumanToOrca gives back a natural pose: tips within a mm, finger joints within a few degrees
    (not the thumb: its spare joint is set by the rest pull, any of its solutions reaches the tip)."""
    rng = np.random.default_rng(1)
    scaler = HandScaler(0.92, (0.85, 0.93, 1.0, 0.96, 0.96))
    rt = HumanToOrca(scaler, Weights(smooth=0.0))
    for _ in range(20):
        q = natural_q(rng)
        rt.reset()
        res = rt(orca_to_human(q, scaler))
        assert np.all(res.tip_error < 1e-3)
        fingers = [_J[j] for f in FINGERS[1:] for j in ANGLE_JOINTS[f]]
        assert np.max(np.abs(res.q - q)[fingers]) < np.deg2rad(6)


def test_solution_stays_in_the_human_range():
    rng = np.random.default_rng(2)
    rt = HumanToOrca()
    for _ in range(20):
        kp = orca_keypoints(rng.uniform(hand.LOWER_RAD, hand.UPPER_RAD), palm_fixed_knuckles=True)  # odd poses too
        res = rt(kp)
        assert np.all(res.q[1:] >= HUMAN_LOWER_RAD[1:] - 1e-9) and np.all(res.q[1:] <= HUMAN_UPPER_RAD[1:] + 1e-9)


def test_curled_finger_past_reach_does_not_splay():
    """A fingertip curled further than the ORCA's PIP allows: the knuckle-bent spread stays near rest instead of
    swinging sideways to shave off tip error."""
    q = REST_RAD.copy()
    q[[_J["middle_mcp"], _J["middle_pip"]]] = np.deg2rad([85, 107])
    kp = orca_keypoints(q, palm_fixed_knuckles=True)
    kp[2] += np.array([0.0, 0.0, -0.025])         # tip pulled further into the palm than the finger can curl
    rt = HumanToOrca()
    rt.q_prev = q.copy()
    res = rt(kp)
    assert abs(res.q[_J["middle_abd"]] - REST_RAD[_J["middle_abd"]]) < np.deg2rad(6)


def test_angle_map_recovers_orca_joints():
    am = AngleMap()
    assert max(am.residual_deg.values()) < 4
    rng = np.random.default_rng(3)
    for _ in range(10):
        q = natural_q(rng)
        q[[_J[f"{f}_mcp"] for f in FINGERS[1:]]] = np.clip(q[[_J[f"{f}_mcp"] for f in FINGERS[1:]]], -0.2, 0.8)
        qh, w = am.human_q(orca_landmarks(q))
        for f in FINGERS[1:]:
            for j in ANGLE_JOINTS[f]:
                assert abs(qh[_J[j]] - q[_J[j]]) < np.deg2rad(8), j
        assert np.isnan(qh[_J["thumb_cmc"]]) and w[_J["thumb_cmc"]] == 0


def test_fit_scaler_recovers_a_known_hand_size():
    rng = np.random.default_rng(4)
    L = np.array([orca_landmarks(natural_q(rng)) for _ in range(30)])
    s = fit_scaler(L * 0.9)
    assert abs(s.s_palm - 0.9) < 0.01
    # the landmark DIP sits on the straight tip segment, so bone lengths are the ORCA's: scale 0.9
    assert np.allclose(s.s_finger, 0.9 * finger_lengths(L[0]) / finger_lengths(L[0]), atol=0.02)


def test_one_euro_passes_constants_and_smooths_noise():
    f = OneEuro()
    rng = np.random.default_rng(5)
    x = np.ones((21, 3))
    out = [f(x + rng.normal(0, 0.002, x.shape), t / 30) for t in range(60)]
    assert np.std(np.array(out[30:]) - 1) < 0.002
    f2 = OneEuro()
    assert np.allclose([f2(x, t / 30) for t in range(5)][-1], x)


def test_thumb_bone_targets_aim_the_bones():
    """HandIK bone targets (e) turn the thumb's spare joint while the tip stays on target."""
    model = OrcaHand()
    ik = HandIK(model, restart_tol=0.01)
    q0 = hand.NEUTRAL_RAD.copy()
    q_goal = q0.copy()
    for j, v in (("thumb_cmc", -0.3), ("thumb_mcp", 0.6), ("thumb_dip", 0.2)):
        q_goal[hand.JOINT_NAMES.index(j)] = v
    tips = model.fingertips(q_goal)
    P = model.finger_points("thumb", q_goal)
    aux = {"thumb": [((2, 3), P[3] - P[2], 1.0), ((3, 4), P[4] - P[3], 1.0)]}
    res = ik.solve(tips, q_start=q0, aux=aux)
    Q = model.finger_points("thumb", res.q)
    assert res.error[0] < 1e-3
    assert np.linalg.norm((Q[3] - Q[2]) - (P[3] - P[2])) < 2e-3


def test_thumb_prior_reproduces_its_samples():
    tips = np.array([[0.0, 0.0, 0.1], [0.05, 0.0, 0.1]])
    q = np.array([[0.1, 0.2, 0.3, 0.4], [-0.1, 0.0, 0.5, 0.1]])
    prior = ThumbPrior(tips, q, bandwidth=0.005)
    qp, conf = prior(tips[1])
    assert np.allclose(qp, q[1], atol=1e-6) and conf == 1.0
    assert prior(np.array([1.0, 1.0, 1.0]))[1] < 1e-6

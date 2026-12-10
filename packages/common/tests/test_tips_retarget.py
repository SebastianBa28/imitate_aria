import numpy as np

from imitate_common.retarget import REST_RAD
from imitate_common.tips_retarget import TipsToOrca, kabsch

HOME = [0.3318, -0.0211, 0.4313, 0.9119, -0.393, 0.1183, -0.0093]   # origin/control arm.home
MOUNT = [0.0, 0.0, 0.008, 0.0, 0.0, 45.0]


def test_kabsch_recovers_a_rigid_motion():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(5, 3))
    th = 0.7
    T = np.eye(4)
    T[:3, :3] = [[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]]
    T[:3, 3] = [0.1, -0.2, 0.3]
    assert np.allclose(kabsch(A, A @ T[:3, :3].T + T[:3, 3]), T)


def test_own_fingertips_hold_the_hand_still():
    """The hand's own (human-sized) fingertips as targets: same palm, flange at home, wrist -53, no tip error."""
    r = TipsToOrca(MOUNT, wrist_ref_quat=HOME[3:])
    q = REST_RAD.copy()
    q[0] = np.deg2rad(-53.0)
    T = r.palm_pose(HOME[:3], HOME[3:], q[0])
    out = r(r.tips_human(T, q))
    assert np.abs(out["T_palm"] - T).max() < 1e-6
    assert np.allclose(out["flange_pos"], HOME[:3], atol=1e-6)
    assert abs(np.degrees(out["wrist"]) + 53.0) < 0.25
    assert out["tip_err"].max() < 1e-4


def test_shifted_fingertips_move_the_palm():
    r = TipsToOrca(MOUNT, wrist_ref_quat=HOME[3:])
    q = REST_RAD.copy()
    q[0] = np.deg2rad(-53.0)
    T = r.palm_pose(HOME[:3], HOME[3:], q[0])
    r(r.tips_human(T, q))
    shift = np.array([0.05, -0.03, 0.02])
    out = r(r.tips_human(T, q) + shift)
    assert np.allclose(out["T_palm"][:3, 3] - T[:3, 3], shift, atol=0.005)
    assert out["tip_err"].max() < 0.005


def test_palm_rotation_is_rate_and_tilt_limited():
    """Fingertips turned 90 deg about the fingers (palm sideways): one call turns the palm at most 10 deg; many calls
    stop at the 40 deg tilt limit instead of flipping it."""
    from imitate_common.tips_retarget import _exp
    r = TipsToOrca(MOUNT, wrist_ref_quat=HOME[3:])
    q = REST_RAD.copy()
    q[0] = np.deg2rad(-53.0)
    T = r.palm_pose(HOME[:3], HOME[3:], q[0])
    r.reset(T)
    tips = r.tips_human(T, q)
    c = tips.mean(0)
    turned = (tips - c) @ _exp(T[:3, 2] * np.pi / 2).T + c
    out = r(turned)
    ang = np.degrees(np.arccos(np.clip((np.trace(out["T_palm"][:3, :3] @ T[:3, :3].T) - 1) / 2, -1, 1)))
    assert ang <= 10.0 + 1e-6
    for _ in range(30):
        out = r(turned)
    tilt = np.degrees(np.arccos(-out["T_palm"][2, 1]))
    assert tilt <= 40.0 + 1e-6

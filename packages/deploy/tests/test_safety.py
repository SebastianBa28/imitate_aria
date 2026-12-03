"""deploy/safety.py: the action filter policy_node and the simulator share (no ROS)."""
import copy

import numpy as np

from deploy import config as cfg
from deploy.safety import ActionFilter
from imitate_common import hand
from imitate_common.arm_kinematics import Panda

DOWN = np.array([1.0, 0.0, 0.0, 0.0])


def _conf(guard):
    conf = copy.deepcopy(cfg.load())
    conf["safety"] = {"collision": {"enabled": guard, "table_z": -0.019, "table_from_calibration": False}}
    return conf


def _state(z):
    q = Panda().ik([0.45, 0.0, z], DOWN, iters=300)[0]
    return q, Panda().fk(q)[:3, 3]


def test_without_guard_nothing_changes():
    """Guard off (or no joints given): the filter does exactly what it did before the guard existed."""
    q, pos = _state(0.40)
    f, g = ActionFilter(_conf(False)), ActionFilter(_conf(True))
    for x in (f, g):
        x.reset(hand.NEUTRAL_RAD, (pos, DOWN))
    target = (pos + [0.0, 0.0, -0.3], DOWN)
    a = f.apply(hand.NEUTRAL_RAD, target, True, (pos, DOWN))
    b = g.apply(hand.NEUTRAL_RAD, target, True, (pos, DOWN))   # no arm_q: guard skipped
    np.testing.assert_allclose(a[1][0], b[1][0])
    assert g.guard_reason == ""


def test_guard_stops_the_hand_above_the_table():
    """Commanding the flange down into the table: the guard shortens the steps and never lets the hand reach it."""
    f = ActionFilter(_conf(True))
    q, pos = _state(0.40)
    f.reset(hand.NEUTRAL_RAD, (pos, DOWN))
    clipped = False
    for _ in range(40):   # the arm follows the command exactly (an ideal controller)
        _, (cmd, quat), _, _ = f.apply(hand.NEUTRAL_RAD, (pos + [0.0, 0.0, -0.5], DOWN), True, (pos, DOWN),
                                       arm_q=q, hand_q=hand.NEUTRAL_RAD)
        clipped |= bool(f.guard_reason)
        q = f.guard.predict_arm_q(q, cmd, quat)
        pos = cmd
    assert clipped
    assert f.guard.slack(q, hand.NEUTRAL_RAD)[0] > -1e-3      # still outside the table margin
    assert pos[2] > 0.25                                       # stopped well above where it was sent


def test_guard_allows_moving_away():
    f = ActionFilter(_conf(True))
    q, pos = _state(0.40)
    f.reset(hand.NEUTRAL_RAD, (pos, DOWN))
    _, (cmd, _), _, _ = f.apply(hand.NEUTRAL_RAD, (pos + [0.0, 0.0, 0.01], DOWN), True, (pos, DOWN),
                                arm_q=q, hand_q=hand.NEUTRAL_RAD)
    assert f.guard_reason == "" and np.isclose(cmd[2], pos[2] + 0.01)


def _warn_conf():
    conf = copy.deepcopy(cfg.load())
    conf["safety"] = {"collision": {"mode": "warn", "table_z": -0.019, "table_from_calibration": False}}
    return conf


def test_warn_mode_changes_nothing_and_reports():
    """warn: the command goes through as without the check; out-of-reach and self-colliding commands are reported."""
    q, pos = _state(0.40)
    f, plain = ActionFilter(_warn_conf()), ActionFilter(_conf(False))
    for x in (f, plain):
        x.reset(hand.NEUTRAL_RAD, (pos, DOWN))
    target = (pos + [0.0, 0.0, -0.3], DOWN)          # into the table: allowed (grasping), not reported
    a = f.apply(hand.NEUTRAL_RAD, target, True, (pos, DOWN), arm_q=q, hand_q=hand.NEUTRAL_RAD)
    b = plain.apply(hand.NEUTRAL_RAD, target, True, (pos, DOWN))
    np.testing.assert_allclose(a[1][0], b[1][0])
    assert f.guard_reason == "" and f.warnings == []
    # out of reach: 1.5 m away
    assert any("out of reach" in w for w in f.check(q, (np.array([1.5, 0.0, 0.4]), DOWN), hand.NEUTRAL_RAD))
    # self-collision: the hand folded back onto the forearm
    from imitate_common.arm_kinematics import READY_Q
    qf = READY_Q.copy()
    qf[1], qf[3], qf[5] = 1.7, -0.3, 0.1
    T = Panda().fk(qf)
    from imitate_common.transforms import matrix_to_quat
    assert any("self-collision" in w for w in f.check(qf, (T[:3, 3], matrix_to_quat(T[:3, :3])), hand.NEUTRAL_RAD))

"""Aria teleop without ROS running: datagram parsing, the mock hand, and AriaTeleopPolicy end to end."""
import json

import numpy as np
import pytest

from deploy import config as cfg
from deploy.nodes.aria_node import MOCK_SCALE, mock_landmarks, parse_datagram
from deploy.policies.aria_teleop import AriaTeleopPolicy
from deploy.policies.base import Observation
from imitate_common import contract, hand
from imitate_common.arm_retarget import rot_z
from imitate_common.orca_kinematics import OrcaHand
from imitate_common.retarget import landmarks_from_orca

_CONF = cfg.load()
# hand-only teleop unless a test turns the arm on: independent of aria.arm in station.yaml
CONF = {**_CONF, "aria": {**_CONF["aria"], "arm": "off"}}
MODEL = OrcaHand()


def obs(landmarks, age=0.01, q=None, frame=contract.ARIA_FRAME, arm=None):
    return Observation(t=0.0, hand_q=hand.NEUTRAL_RAD.copy() if q is None else q,
                       arm_pos=None if arm is None else arm[0], arm_quat=None if arm is None else arm[1],
                       aria_hand=landmarks, aria_age=age, aria_frame=frame)


def test_datagrams_from_the_streamer():
    lm = np.arange(63, dtype=float).reshape(21, 3) / 100
    got, frame = parse_datagram(json.dumps({"t": 1.0, "right": lm.tolist(), "confidence": 0.9}))
    assert np.allclose(got, lm) and frame == contract.ARIA_FRAME          # no head pose: device frame
    T = np.eye(4)
    T[:3, :3] = rot_z(0.5)
    T[:3, 3] = [1.0, 2.0, 0.5]
    got, frame = parse_datagram(json.dumps({"right": lm.tolist(), "T_odom_device": T.ravel().tolist()}))
    assert frame == contract.ARIA_ODOM_FRAME and np.allclose(got, lm @ T[:3, :3].T + T[:3, 3])
    assert parse_datagram(json.dumps({"t": 1.0, "right": None, "confidence": None}))[0] is None
    with pytest.raises(ValueError):
        parse_datagram(json.dumps({"right": [[0, 0, 0]] * 20}))
    with pytest.raises(json.JSONDecodeError):
        parse_datagram(b"not json")


def test_mock_hand_moves_and_drops_out():
    T = np.eye(4)
    a, b = mock_landmarks(0.0, T), mock_landmarks(2.0, T)          # open, then curled half a period later
    assert a.shape == (21, 3) and not np.allclose(a, b)
    assert mock_landmarks(7.5, T) is None                            # simulated tracking gap
    ratio = np.linalg.norm(a[11] - a[5]) / np.linalg.norm(landmarks_from_orca(np.zeros(17))[11])
    assert abs(ratio - MOCK_SCALE) < 1e-3                            # (the spread knuckles move a little)


def test_teleop_follows_a_hand_and_holds_when_tracking_is_lost():
    p = AriaTeleopPolicy(None, CONF)
    p.reset(obs(None))
    q_target = hand.NEUTRAL_RAD.copy()
    q_target[0] = 0.0
    q_target[[i for i, n in enumerate(hand.JOINT_NAMES) if n.endswith("_abd") and n != "thumb_abd"]] = 0.0
    q_target[[6, 7, 9, 10]] += 0.4             # curl index and middle (abduction 0: the mapping is exact then)
    lm = landmarks_from_orca(q_target, scale=1.2)
    for _ in range(10):                                               # the IK warm start converges over ticks
        a = p.act(obs(lm))
    assert a.info["tracked"] == 1.0 and a.info["ik_err_max_mm"] < 3.0
    assert np.allclose(MODEL.fingertips(a.hand_q), MODEL.fingertips(q_target), atol=3e-3)
    assert abs(a.info["scale_index"] - 1 / 1.2) < 0.05
    held = p.act(obs(None))                                           # hand left the view
    assert held.hand_q is None and held.info["tracked"] == 0.0
    stale = p.act(obs(lm, age=CONF["aria"]["hold_s"] + 0.1))          # old data: hold too
    assert stale.hand_q is None


def test_teleop_is_fast_enough_for_30_hz():
    """Continuous motion (the mock hand, like a real operator): ticks well inside the 33 ms budget. Random
    pose jumps every tick are a worse case (solver restarts) and must still fit one tick."""
    import time
    p = AriaTeleopPolicy(None, CONF)
    p.reset(obs(None))
    T, times = np.eye(4), []
    for k in range(240):
        lm = mock_landmarks(k / 30, T)
        t0 = time.perf_counter()
        p.act(obs(lm))
        times.append(time.perf_counter() - t0)
    p95 = np.percentile(times, 95)
    assert p95 < 1 / 30 / 2, f"95th percentile tick {p95 * 1e3:.1f} ms"
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(30):
        q = rng.uniform(hand.LOWER_RAD, hand.UPPER_RAD)
        q[0] = 0.0
        t0 = time.perf_counter()
        p.act(obs(landmarks_from_orca(q, scale=1.1)))
        worst = max(worst, time.perf_counter() - t0)
    assert worst < 1 / 30, f"slowest tick after a random jump {worst * 1e3:.1f} ms"


def test_teleop_moves_smoothly_on_the_mock_hand():
    """Regression: a curled finger's abduction used to swing limit to limit (60 deg per tick)."""
    from deploy.nodes.aria_node import MOCK_GAP_EVERY_S, MOCK_GAP_S
    p = AriaTeleopPolicy(None, CONF)
    p.reset(obs(None))
    T, q, since_gap, worst = np.eye(4), None, 0, 0.0
    for k in range(int(2 * MOCK_GAP_EVERY_S * 30)):
        t = k / 30
        a = p.act(obs(mock_landmarks(t, T)))
        if a.hand_q is None:
            since_gap = 0
            continue
        since_gap += 1
        if q is not None and since_gap > 10:          # right after a gap the hand really did move
            worst = max(worst, float(np.degrees(np.max(np.abs(a.hand_q - q)))))
        q = a.hand_q
    assert worst < 8.0, f"largest joint step per tick {worst:.1f} deg"
    assert MOCK_GAP_S < MOCK_GAP_EVERY_S


def _bend_thumb_ip_only(direct):
    """Operator bends only the thumb IP 0 -> 70 deg; returns (ORCA thumb_dip, other thumb joints) at the end,
    and the starting thumb joints."""
    conf = {**CONF, "aria": {**CONF["aria"], "thumb_ip_direct": direct, "smoothing": 0.0}}
    p = AriaTeleopPolicy(None, conf)
    q = hand.NEUTRAL_RAD.copy()
    q[0] = 0.0
    q[[i for i, n in enumerate(hand.JOINT_NAMES) if n.endswith("_abd") and n != "thumb_abd"]] = 0.0
    thumb = [hand.JOINT_NAMES.index(n) for n in ("thumb_cmc", "thumb_abd", "thumb_mcp")]
    dip = hand.JOINT_NAMES.index("thumb_dip")
    q[dip] = 0.0
    p.reset(obs(None, q=q.copy()))
    start = None
    for deg in np.linspace(0, 70, 36):
        qh = q.copy()
        qh[dip] = np.radians(deg)
        a = p.act(obs(landmarks_from_orca(qh, scale=1.2)))
        if start is None:
            start = a.hand_q[thumb].copy()
    return np.degrees(a.hand_q[dip]), np.degrees(np.abs(a.hand_q[thumb] - start)).max()


def test_bending_only_the_thumb_ip_bends_the_orca_thumb_ip():
    dip, others_moved = _bend_thumb_ip_only(direct=True)
    assert abs(dip - 70) < 3, f"ORCA thumb_dip {dip:.1f} deg, operator 70"
    assert others_moved < 10, f"other thumb joints moved {others_moved:.1f} deg"


ARM0 = (np.array([0.45, 0.0, 0.30]), np.array([1.0, 0.0, 0.0, 0.0]))


def arm_policy(mode="position", scale=1.0):
    return AriaTeleopPolicy(None, {**CONF, "aria": {**CONF["aria"], "arm": mode, "arm_scale": scale,
                                                     "arm_heading_deg": 0.0}})


def test_arm_follows_the_wrist_relative_to_start_and_holds_without_head_pose():
    from deploy.nodes.aria_node import mock_palm_pose
    p = arm_policy(scale=1.0)
    T0 = np.eye(4)
    T0[:3, :3] = np.array([[0.0, 0, 1], [0, -1, 0], [1, 0, 0]])   # fingers along odometry +x
    T0[:3, 3] = [0.4, 0.0, 1.2]
    odom = contract.ARIA_ODOM_FRAME
    p.reset(obs(mock_landmarks(0.0, mock_palm_pose(0.0, T0)), frame=odom, arm=ARM0))
    t = 3.0                                                         # a quarter of the mock circle later
    a = p.act(obs(mock_landmarks(t, mock_palm_pose(t, T0)), frame=odom, arm=ARM0))
    expect = mock_palm_pose(t, T0)[:3, 3] - T0[:3, 3]               # fingers along +x: odometry axes = robot axes
    # 0.1 mm: the mock spreads its fingers while it moves, which shifts the knuckle landmarks the wrist frame
    # (and so the heading taken at Start) is built from, by a few hundredths of a mm here
    assert np.allclose(a.arm_pos - ARM0[0], expect, atol=1e-4) and np.allclose(a.arm_quat, ARM0[1])
    assert a.info["head_tracked"] == 1.0 and abs(a.info["arm_dist_mm"] - np.linalg.norm(expect) * 1e3) < 0.1
    no_head = p.act(obs(mock_landmarks(t, mock_palm_pose(t, T0)), frame=contract.ARIA_FRAME, arm=ARM0))
    assert no_head.arm_pos is None and no_head.hand_q is not None   # fingers go on, arm holds


def test_start_is_refused_without_a_usable_wrist():
    p = arm_policy()
    lm = landmarks_from_orca(np.zeros(17), T_ref_palm=np.eye(4))
    with pytest.raises(ValueError, match="in view"):
        p.reset(obs(None, frame=contract.ARIA_ODOM_FRAME, arm=ARM0))
    with pytest.raises(ValueError, match="head pose"):
        p.reset(obs(lm, frame=contract.ARIA_FRAME, arm=ARM0))
    no_mount = {**CONF, "arm": {**CONF["arm"], "T_flange_mount": None}, "aria": {**CONF["aria"], "arm": "pose"}}
    with pytest.raises(ValueError, match="T_flange_mount"):
        AriaTeleopPolicy(None, no_mount)                          # pose mode needs the hand mount
    assert arm_policy("pose").clutch.mode == "pose"               # with it (station.yaml) pose mode is available


def test_wrist_bend_drives_the_orca_wrist_not_the_arm():
    from imitate_common.arm_retarget import orca_wrist_axis
    from imitate_common.urdf import axis_angle_matrix
    conf = {**CONF, "aria": {**CONF["aria"], "arm": "pose", "wrist": "orca", "arm_scale": 1.0, "smoothing": 0.0}}
    p = AriaTeleopPolicy(None, conf)
    T0 = np.eye(4)
    T0[:3, :3] = np.array([[0.0, 0, 1], [0, -1, 0], [1, 0, 0]])   # fingers along odometry +x
    T0[:3, 3] = [0.4, 0.0, 1.2]
    odom, iw = contract.ARIA_ODOM_FRAME, hand.JOINT_NAMES.index("wrist")
    q0 = hand.NEUTRAL_RAD.copy()                                    # ORCA wrist at its neutral
    p.reset(obs(landmarks_from_orca(np.zeros(17), T_ref_palm=T0), frame=odom, arm=ARM0, q=q0))
    T1 = T0.copy()
    T1[:3, :3] = T0[:3, :3] @ axis_angle_matrix(orca_wrist_axis(), np.deg2rad(25))   # bend the wrist 25 deg
    a = p.act(obs(landmarks_from_orca(np.zeros(17), T_ref_palm=T1), frame=odom, arm=ARM0, q=q0))
    w0 = hand.NEUTRAL_DEG["wrist"]
    assert abs(np.degrees(a.hand_q[iw]) - (w0 + 25)) < 0.5 and abs(a.info["orca_wrist_deg"] - (w0 + 25)) < 0.5
    assert np.linalg.norm(a.arm_pos - ARM0[0]) < 1e-3                # the arm does not move for a pure bend

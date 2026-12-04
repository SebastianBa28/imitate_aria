"""PalmTrackPolicy's chunk execution (policy.chunk.execute_steps): one model call per played chunk, then wait for the
robot to reach the last step (fake core, no torch)."""
import numpy as np

from deploy.policies.palm_track import PalmTrackPolicy
from imitate_common.hand_points import transform_points
from test_point_track import HoldCore, conf, objects, obs


class OffsetCore(HoldCore):
    """Predicts every keypoint 5 cm above where it was last seen (a target the test robot, which never moves, misses)."""

    def predict(self, hand_hist, obj_hist):
        return super().predict(hand_hist, obj_hist) + [0.0, 0.0, 0.05]


def _policy(core, **chunk):
    c = conf(chunk={"window_s": 1.0, "k": 0.5, "lookahead_s": 0.1, **chunk})
    p = PalmTrackPolicy(None, c, core=core)
    core.calls.clear()                                    # the warm-up calls
    p.reset(obs(0.0))
    return p


def test_one_prediction_per_chunk_when_the_robot_keeps_up():
    core = HoldCore()
    p = _policy(core, execute_steps=30)
    infos = [p.act(obs(0.1 * (i + 1))).info for i in range(61)]
    assert len(core.calls) == 3                          # ticks 0, 30, 60: the robot is already at each chunk's end
    assert [i for i, x in enumerate(infos) if x["replanned"]] == [0, 30, 60]


def test_waits_for_the_robot_then_gives_up_after_the_timeout():
    core = OffsetCore()
    p = _policy(core, execute_steps=5, reach_tol_m=0.01, reach_timeout_s=1.0)
    infos = [p.act(obs(0.1 * (i + 1))).info for i in range(30)]
    replans = [i for i, x in enumerate(infos) if x["replanned"]]
    assert replans[0] == 0 and 14 <= replans[1] <= 16  # 5 steps played, then ~1 s of waiting (5 cm off, never reached)
    assert infos[7]["reach_err_mm"] > 40


def test_default_still_blends_a_chunk_every_tick():
    core = HoldCore()
    p = _policy(core)
    for i in range(5):
        p.act(obs(0.1 * (i + 1)))
    assert len(core.calls) == 5


def test_anchoring_starts_each_plan_at_the_measured_hand():
    """OffsetCore's plans start 5 cm above the hand: anchored, the first target is the hand itself and the offset
    fades out over anchor_steps; plan_jump_mm reports the unanchored 5 cm."""
    core = OffsetCore()
    p = _policy(core, execute_steps=10, anchor_steps=5)
    targets, infos = [], []
    for i in range(10):
        a = p.act(obs(0.1 * (i + 1)))
        targets.append(a.keypoints)
        infos.append(a.info)
    measured = p._keypoints(obs(0.0))
    np.testing.assert_allclose(targets[0], measured, atol=1e-9)              # step 0 = the hand
    np.testing.assert_allclose(targets[2], measured + [0, 0, 0.05 * 2 / 5], atol=1e-9)
    np.testing.assert_allclose(targets[6], measured + [0, 0, 0.05], atol=1e-9)   # past anchor_steps: the model's plan
    assert abs(infos[0]["plan_jump_mm"] - 50.0) < 1e-6


def test_no_anchoring_by_default():
    core = OffsetCore()
    p = _policy(core, execute_steps=10)
    a = p.act(obs(0.1))
    np.testing.assert_allclose(a.keypoints, p._keypoints(obs(0.0)) + [0, 0, 0.05], atol=1e-9)


class RampCore(HoldCore):
    """Each call predicts a plan 1 cm higher than the last one (so consecutive plans disagree by 1 cm)."""

    def predict(self, hand_hist, obj_hist):
        out = super().predict(hand_hist, obj_hist) + [0.0, 0.0, 0.01 * len(self.calls)]
        return out


def test_crossfade_predicts_every_execute_steps_and_blends_the_seam():
    core = RampCore()
    p = _policy(core, execute_steps=5, crossfade_steps=3, anchor_steps=0)
    z = []
    infos = []
    for i in range(16):
        a = p.act(obs(0.1 * (i + 1)))
        z.append(a.keypoints[0, 2])
        infos.append(a.info)
    assert [i for i, x in enumerate(infos) if x["replanned"]] == [0, 5, 10, 15]   # no waiting between plans
    dz = np.diff(z)
    assert np.abs(dz).max() < 0.01 * 0.5 + 1e-9          # a 1 cm plan change is spread over the overlap, no 1 cm step
    assert abs(z[9] - z[0] - 0.01) < 1e-9                 # after the overlap: the second plan
    assert abs(infos[5]["plan_seam_mm"] - 10.0) < 1e-6


def test_slowdown_stretches_each_plan_from_the_hand():
    core = OffsetCore()                                   # plans 5 cm above the hand, constant
    p = _policy(core, execute_steps=4, slowdown=2.0)
    z0 = p._keypoints(obs(0.0))[0, 2]
    z = [p.act(obs(0.1 * (i + 1))).keypoints[0, 2] - z0 for i in range(8)]
    np.testing.assert_allclose(z, [0.025, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05], atol=1e-9)
    assert len(core.calls) == 1                           # 4 model steps played over 8 ticks


def test_scripted_grasp_moves_the_palm_only_and_closes_at_the_cube():
    """Palm-only control: the fingers stay open (the policy's fingertips ignored) until the cube is at the grasp point,
    then close over close_s; the model's history shows the fingertips where it asked them to be."""
    core = OffsetCore()                                   # the policy asks for everything 5 cm higher
    c = conf(chunk={"window_s": 1.0, "k": 0.5, "lookahead_s": 0.1},
             scripted_grasp={"enabled": True, "radius_m": 0.05, "close_s": 1.0})
    p = PalmTrackPolicy(None, c, core=core)
    p.reset(obs(0.0))
    a = p.act(obs(0.1))
    np.testing.assert_allclose(a.hand_q[1:], p.open_q[1:])            # open: far from the test cube
    assert p.phase == "reach" and a.info["grasp_gap_mm"] > 50
    # the cube right at the grasp point of the (unmoved) hand: the hand closes over 1 s
    here = p._keypoints(obs(0.0))
    gp = transform_points(p.ctrl.triangle_pose(here), p.grasp_point[None])[0]
    o = objects()
    o.xyz[o.obj_id == 0] = gp
    for i in range(12):
        a = p.act(obs(0.2 + 0.1 * i, objs=o))
    assert p.phase == "grasp" and p.grip == 1.0
    np.testing.assert_allclose(a.hand_q[1:], p.closed_q[1:])
    hist = p.hand_hist[-1]                                # fingertips as last asked, moved with the measured palm
    np.testing.assert_allclose(hist[:5] - hist[5:].mean(0), p.last_target[:5] - p.last_target[5:].mean(0), atol=1e-9)


def test_set_chunk_changes_how_plans_are_played():
    core = HoldCore()
    p = _policy(core)
    assert p.set_chunk({"execute_steps": 10, "crossfade_steps": 25}) == {
        "execute_steps": 10, "anchor_steps": 0, "crossfade_steps": 20, "slowdown": 1.0}   # cross-fade capped at 30 - 10
    for i in range(21):
        p.act(obs(0.1 * (i + 1)))
    assert len(core.calls) == 3                          # one plan per 10 ticks
    import pytest
    with pytest.raises(ValueError):
        p.set_chunk({"steps": 5})

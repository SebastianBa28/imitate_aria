"""PalmTrackPolicy's chunk execution (policy.chunk.execute_steps): one model call per played chunk, then wait for the
robot to reach the last step (fake core, no torch)."""
import numpy as np

from deploy.policies.palm_track import PalmTrackPolicy
from test_point_track import HoldCore, conf, obs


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

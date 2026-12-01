"""PointTrackPolicy, chunk blending and the model core. The policy tests use a fake core (no torch); the core
tests run only where torch is installed (pixi `vision` env, or the repo's uv env)."""
import numpy as np
import pytest

from deploy.policies.base import ObjectPoints, Observation
from deploy.policies.chunking import TemporalEnsembler
from deploy.policies.point_track import PointTrackPolicy
from imitate_common import hand
from imitate_common.transforms import quat_angle

MOUNT = [0.0, 0.0, 0.008, 0.0, 0.0, 45.0]
FLANGE = (np.array([0.45, 0.0, 0.45]), np.array([1.0, 0.0, 0.0, 0.0]))


def conf(keypoints=8, **policy):
    p = {"hz": 10, "uses_arm": True, "min_valid": [5, 5],
         "model": {"keypoints": keypoints, "t_in": 10, "t_out": 30, "n_obj_points": 20, "frame": "robot"},
         "chunk": {"window_s": 1.0, "k": 0.5, "lookahead_s": 0.1}}
    p.update(policy)
    return {"arm": {"T_flange_mount": MOUNT}, "policy": p}


class HoldCore:
    """Predicts that every keypoint stays where it was last seen; remembers its inputs."""

    def __init__(self, t_out=30):
        self.t_out, self.calls = t_out, []

    def predict(self, hand_hist, obj_hist):
        self.calls.append((hand_hist.copy(), obj_hist.copy()))
        return np.repeat(hand_hist[-1:], self.t_out, axis=0)


def objects(n_cube=30, n_box=30, t=0.0, seed=0):
    rng = np.random.default_rng(seed)
    xyz = np.concatenate([rng.normal([0.5, 0.0, 0.03], 0.01, (n_cube, 3)), rng.normal([0.5, 0.2, 0.05], 0.03, (n_box, 3))])
    return ObjectPoints(xyz=xyz, obj_id=np.r_[np.zeros(n_cube, int), np.ones(n_box, int)], t=t)


def obs(t, q=None, objs=None):
    q = hand.NEUTRAL_RAD.copy() if q is None else q
    q[hand.JOINT_NAMES.index("wrist")] = 0.0
    return Observation(t=t, hand_q=q, arm_pos=FLANGE[0].copy(), arm_quat=FLANGE[1].copy(),
                       objects=objects() if objs is None else objs)


# --- chunk blending ----------------------------------------------------------------------
def test_constant_chunks_give_that_constant():
    e = TemporalEnsembler(window_s=1.0, k=0.5)
    c = np.ones((30, 8, 3)) * 0.3
    for i in range(5):
        e.add(i * 0.1, c, 0.1)
    assert np.allclose(e.query(0.5), 0.3) and e.spread(0.5) == 0.0


def test_one_chunk_is_interpolated_in_time():
    e = TemporalEnsembler()
    c = np.arange(30, dtype=float)[:, None, None] * np.ones((30, 1, 3))   # step i at t0 + (i+1) dt -> value i
    e.add(0.0, c, 0.1)
    assert np.allclose(e.query(0.1), 0.0) and np.allclose(e.query(0.25), 1.5) and e.query(3.5) is None


def test_old_chunks_leave_the_window():
    e = TemporalEnsembler(window_s=0.3)
    for i in range(10):
        e.add(i * 0.1, np.full((30, 1, 3), float(i)), 0.1)
    assert len(e.chunks) == 4 and np.all(e.query(1.0) > 5)


# --- policy ------------------------------------------------------------------------------
def test_predicting_where_the_hand_is_holds_the_robot_still():
    core = HoldCore()
    pol = PointTrackPolicy(None, conf(), core=core)
    rng = np.random.default_rng(0)
    q = hand.NEUTRAL_RAD.copy()
    q[1:] += rng.uniform(-0.1, 0.1, hand.NUM_JOINTS - 1)
    q = hand.clamp_rad(q)
    for j in ("index_abd", "pinky_abd"):                      # the palm is built from the knuckles
        q[hand.JOINT_NAMES.index(j)] = 0.0
    pol.reset(obs(0.0, q.copy()))
    for i in range(1, 4):
        a = pol.act(obs(i * 0.1, q.copy()))
        assert np.allclose(a.arm_pos, FLANGE[0], atol=1e-9) and quat_angle(a.arm_quat, FLANGE[1]) < 1e-6
        assert a.info["ik_err_mm"] < 1.0 and a.info["target_move_mm"] < 1.0
    hand_hist, obj_hist = core.calls[0]
    assert hand_hist.shape == (10, 8, 3) and obj_hist.shape == (10, 20, 3)
    assert np.allclose(hand_hist[0], hand_hist[-1])           # history starts as the first frame, repeated


def test_start_needs_enough_tracked_points():
    pol = PointTrackPolicy(None, conf(min_valid=[5, 5]), core=HoldCore())
    with pytest.raises(RuntimeError, match="start tracking"):
        pol.reset(Observation(t=0, hand_q=hand.NEUTRAL_RAD.copy(), arm_pos=FLANGE[0], arm_quat=FLANGE[1]))
    o = objects()
    o.xyz[30:] = np.nan                                       # box lost
    with pytest.raises(RuntimeError, match="object 1"):
        pol.reset(obs(0.0, objs=o))


def test_lost_points_keep_their_last_position():
    core = HoldCore()
    pol = PointTrackPolicy(None, conf(), core=core)
    o = objects()
    pol.reset(obs(0.0, objs=o))
    lost = objects()
    lost.xyz[:] = np.nan
    a = pol.act(obs(0.1, objs=lost))
    assert np.isfinite(core.calls[-1][1]).all()                # forward-filled, never NaN into the model
    assert np.allclose(core.calls[-1][1][-1], o.xyz[pol.slots])
    assert a.info["obj_tracked"] == 0


def test_fingertip_models_move_only_the_hand():
    pol = PointTrackPolicy(None, conf(keypoints=5), core=HoldCore())
    pol.reset(obs(0.0))
    a = pol.act(obs(0.1))
    assert a.arm_pos is None and a.arm_quat is None and a.hand_q.shape == (17,)


def test_only_the_robot_frame_is_supported():
    c = conf()
    c["policy"]["model"]["frame"] = "anchor"
    with pytest.raises(ValueError, match="robot"):
        PointTrackPolicy(None, c, core=HoldCore())


# --- model core (torch) --------------------------------------------------------------------
def test_core_loads_train_py_checkpoints_and_applies_stats(tmp_path):
    torch = pytest.importorskip("torch")
    from deploy.policies.core import PolicyCore
    from deploy.policies.models.vn_transformer import Policy

    torch.manual_seed(0)
    m = Policy(n_hand=8)
    torch.save(m.state_dict(), tmp_path / "policy.pt")                         # bare state_dict
    torch.save({"model": m.state_dict(), "epoch": 3}, tmp_path / "last.pt")    # train.py's resume format
    torch.save({"mean": torch.tensor([0.1, 0.0, 0.2]), "std": torch.tensor([0.2, 0.3, 0.1])}, tmp_path / "stats.pt")
    mc = {"keypoints": 8, "t_in": 10, "t_out": 30}
    h, o = np.random.default_rng(0).normal(size=(10, 8, 3)), np.random.default_rng(1).normal(size=(10, 50, 3))
    a = PolicyCore(mc, tmp_path / "policy.pt", "cpu").predict(h, o)
    b = PolicyCore(mc, tmp_path / "last.pt", "cpu").predict(h, o)
    assert a.shape == (30, 8, 3) and np.allclose(a, b)
    with torch.no_grad():
        ref = m.eval()(torch.tensor(h, dtype=torch.float32)[None], torch.tensor(o, dtype=torch.float32)[None])[0].numpy()
    assert np.allclose(a, ref, atol=1e-5)
    mean, std = np.array([0.1, 0.0, 0.2]), np.array([0.2, 0.3, 0.1])
    c = PolicyCore(dict(mc, stats=str(tmp_path / "stats.pt")), tmp_path / "policy.pt", "cpu").predict(h, o)
    with torch.no_grad():
        n = m((torch.tensor((h - mean) / std, dtype=torch.float32))[None], torch.tensor((o - mean) / std, dtype=torch.float32)[None])
    assert np.allclose(c, n[0].numpy() * std + mean, atol=1e-5)


def test_core_refuses_a_checkpoint_with_other_shapes(tmp_path):
    torch = pytest.importorskip("torch")
    from deploy.policies.core import PolicyCore
    from deploy.policies.models.vn_transformer import Policy

    torch.save(Policy(n_hand=5).state_dict(), tmp_path / "p5.pt")
    with pytest.raises(ValueError, match="keypoints = 8"):
        PolicyCore({"keypoints": 8}, tmp_path / "p5.pt", "cpu")


def test_core_runs_aina_checkpoints_with_their_embedded_stats(tmp_path):
    torch = pytest.importorskip("torch")
    from deploy.policies.core import PolicyCore
    from deploy.policies.models.aina import AinaPolicy

    torch.manual_seed(0)
    m = AinaPolicy(n_hand=8).eval()
    mean, std = torch.tensor([0.4, 0.0, 0.1]), torch.tensor([0.2, 0.2, 0.05])
    torch.save({"model": m.state_dict(), "mean": mean, "std": std}, tmp_path / "aina.pt")   # aina_fit.py's format
    mc = {"keypoints": 8, "module": "deploy.policies.models.aina:AinaPolicy", "n_obj_points": 500}
    core = PolicyCore(mc, tmp_path / "aina.pt", "cpu")
    assert core.normalised
    rng = np.random.default_rng(0)
    h, o = rng.normal(size=(10, 8, 3)) * 0.1, rng.normal(size=(10, 500, 3)) * 0.1
    got = core.predict(h, o)
    with torch.no_grad():   # aina_fit.make_batch: objects first, hands last, normalised; predict_action un-normalised
        inp = (torch.cat([torch.tensor(o, dtype=torch.float32), torch.tensor(h, dtype=torch.float32)], 1)[None] - mean) / std
        ref = (m.predict_action(inp) * std + mean)[0].numpy()
    assert got.shape == (30, 8, 3) and np.allclose(got, ref, atol=1e-5)
    with pytest.raises(ValueError, match="n_obj_points"):
        PolicyCore(dict(mc, n_obj_points=400), tmp_path / "aina.pt", "cpu")

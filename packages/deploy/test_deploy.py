"""Checks without a robot:  uv run --with pytest pytest packages/deploy/test_deploy.py   (needs orca_core)"""
import sys
from pathlib import Path

import numpy as np
import pytest

for d in ("data", "policy", "deploy"):
    sys.path.append(str(Path(__file__).resolve().parents[1] / d))

import contact as C
import control
from control import Config, Cube, Deployer, GripForce, identify
from orca_kin import OrcaKin, fit_pose, rotvec

KIN = OrcaKin()
K = np.full(16, 1.5)
S = C.SIDE


def cube_points(n=250, seed=0, centre=(0.5, 0.0, S / 2)):
    """Random points on the top and the 4 sides of a cube at rest."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(-S / 2, S / 2, (n, 3))
    face = rng.integers(0, 5, n)
    for k, (ax, sg) in enumerate([(2, 1), (0, 1), (0, -1), (1, 1), (1, -1)]):
        p[face == k, ax] = sg * S / 2
    return p + centre


def cfg(**kw):
    return Config(mass=0.1, mu=0.5, stiffness=K, flange_to_base=np.eye(4), **kw)


# ---------- labels ----------

def grasp_demo(offset=(0, 0, 0), hide=None):
    """Synthetic demo: hand comes (0-2 s), grasps, lifts and carries 2.0-4.0 s, opens, leaves. Tips 1 cm inside faces."""
    T, pts0 = 60, cube_points()
    move = np.zeros((T, 3))
    for t in range(T):
        u = np.clip((t - 20) / 20, 0, 1)
        move[t] = [0, 0.3 * u, 0.12 * np.sin(np.pi * u)]
    cube = pts0[None] + move[:, None]
    c = np.array([0.5, 0, S / 2])
    grip = np.array([[-S / 2, 0, 0], [S / 2, 0.01, 0], [S / 2, 0, 0], [S / 2, -0.01, 0], [S / 2, -0.02, 0],
                     [0, -0.02, 0.15], [0.03, 0, 0.07], [-0.03, 0, 0.07]])
    tips = np.zeros((T, 8, 3))
    for t in range(T):
        far = max(0, 18 - t) / 18 + max(0, t - 42) / 18                # 0 = at the cube
        h = grip.copy()
        h[0, 0] -= 0.08 * min(far * 4, 1)                              # opens before leaving
        h[1:5, 0] += 0.04 * min(far * 4, 1)
        tips[t] = c + move[t] + h + [0, 0, 0.3 * far] + np.asarray(offset) * 1.0
    if hide:
        cube = cube.copy()
        cube[hide[0]:hide[1]] = np.nan
    return tips, cube


@pytest.mark.parametrize("offset", [(0, 0, 0), (-0.04, 0.01, 0.02)])    # the labels must survive a hand-cube offset
@pytest.mark.parametrize("hide", [None, (19, 38)])                      # and a cube that is hidden while carried
def test_labels(offset, hide):
    tips, cube = grasp_demo(offset, hide)
    y, valid, x = C.label_episode(tips, cube, details=True)
    if hide:                                                            # bridged, but hardly seen moving: not trusted
        assert not valid[20:39].any() or y[25:35, 0].min() > 0.5
        return
    assert (y[24:38, 0] > 0.5).all() and (y[24:38, 1:].max(1) > 0.5).all()
    assert y[:15].max() == 0 and y[48:].max() == 0
    assert valid.all()


def test_hover_is_not_contact():
    """Hand closes near a cube that never moves: no contact, and nothing is claimed about the episode."""
    tips, cube = grasp_demo()
    cube[:] = cube[0]
    y, valid = C.label_episode(tips, cube)
    assert y.max() == 0 and not valid.any()


def test_hidden_cube_pose():
    tips, cube = grasp_demo(hide=(22, 37))
    _, c, seen = C.track_cube(tips, cube)
    _, full, _ = C.track_cube(*grasp_demo())
    assert not seen[22:37].any() and np.isfinite(c).all()
    assert np.linalg.norm(c - full, axis=1).max() < 0.02


# ---------- kinematics ----------

def test_jacobian_and_ik():
    q = np.random.default_rng(1).uniform(*KIN.limits.T, (20, 16))
    tips, J = KIN.jacobian(q)
    for j in range(16):
        d = np.zeros(16)
        d[j] = 1e-6
        assert np.allclose((KIN.tips(q + d) - KIN.tips(q - d)) / 2e-6, J[..., j], atol=1e-6)
    s = KIN.ik(tips)
    assert np.linalg.norm(KIN.tips(s) - tips, axis=-1).max() < 0.005
    assert (s >= KIN.limits[:, 0] - 1e-9).all() and (s <= KIN.limits[:, 1] + 1e-9).all()


def test_floating_ik_recovers_pose():
    rng = np.random.default_rng(2)
    q = KIN.neutral + rng.uniform(0, 0.4, (5, 16))
    q = np.clip(q, *KIN.limits.T)
    R, p = rotvec(rng.uniform(-0.5, 0.5, (5, 3))), rng.uniform(-0.3, 0.3, (5, 3))
    target = KIN.points(q) @ np.swapaxes(R, 1, 2) + p[:, None]
    R2, p2, q2 = KIN.floating_ik(target, np.ones((5, 5)), np.ones(5))
    got = KIN.points(q2) @ np.swapaxes(R2, 1, 2) + p2[:, None]
    assert np.linalg.norm(got - target, axis=-1).max() < 0.002


# ---------- force ----------

def test_surface_normals():
    cube = Cube(cube_points(2000))
    c = np.array([0.5, 0, S / 2])
    for d in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]):
        d = np.array(d, float)
        dist, n = cube.surface(c + d * (S / 2 + 0.005), cfg())
        assert abs(dist - 0.005) < 0.003 and n @ -d > 0.97              # into the cube
    cube.cloud = np.zeros((0, 3))                                       # everything hidden: the box answers
    assert cube.surface(c + [S / 2 + 0.005, 0, 0], cfg())[1] @ [-1, 0, 0] > 0.97


def pinch():
    """Cube between the ORCA thumb and index. -> q, cube, tips, palm rotation."""
    R = np.eye(3)
    q = KIN.neutral.copy()
    for _ in range(40):                                                 # close thumb and index to the cube size
        t = KIN.tips(q)[0]
        mid, u = (t[0] + t[1]) / 2, (t[1] - t[0]) / np.linalg.norm(t[1] - t[0])
        goal = t.copy()
        goal[0], goal[1] = mid - u * S / 2, mid + u * S / 2
        goal[2:] = t[2:]
        q = KIN.ik(goal, q)[0]
    t = KIN.tips(q)[0]
    u = (t[1] - t[0]) / np.linalg.norm(t[1] - t[0])
    cube = Cube(cube_points())
    v = np.cross(u, [0.3, 0.8, 0.5])
    v /= np.linalg.norm(v)
    cube.R, cube.c, cube.cloud = np.stack([u, v, np.cross(u, v)], 1), (t[0] + t[1]) / 2, np.zeros((0, 3))
    return q, cube, t, R


def test_force_direction_and_size():
    q, cube, tips, R = pinch()
    g = GripForce(cfg(), KIN)
    prob = np.array([0.9, 0.9, 0, 0, 0])
    first = g.update(prob, tips, cube, R, q)[1]
    for _ in range(5):
        dq, f = g.update(prob, tips, cube, R, q)
    F = 2.0 * 0.1 * 9.81 / (2 * 0.5)
    assert np.allclose(f, [F, F, 0, 0, 0]) and np.allclose(first[:2], F / 3)   # ramped
    J = KIN.jacobian(q)[1][0]
    for k in (0, 1):                                                    # both tips are pushed into the cube
        assert (J[k] @ dq) @ (cube.c - tips[k]) > 0
        chain = [j for j, *_ in KIN.chains[k]]                          # quasi-static: K dq = J^T F n
        n = cube.surface(tips[k], cfg())[1]
        assert np.allclose((K * dq)[chain], (J[k].T @ (F * n))[chain])
    assert not dq[[j for c in KIN.chains[2:] for j, *_ in c]].any()


def test_no_force_without_opposition_or_far_away():
    q, cube, tips, R = pinch()
    for prob, t in [([0.9, 0, 0, 0, 0], tips), ([0, 0.9, 0.9, 0.9, 0.9], tips), ([0.9] * 5, tips + [0, 0, 0.2]),
                    ([0.5] * 5, tips)]:
        g = GripForce(cfg(), KIN)
        for _ in range(5):
            dq, f = g.update(np.array(prob), t, cube, R, q)
        assert not f.any() and not dq.any(), prob


def test_release_ramps_down():
    q, cube, tips, R = pinch()
    g = GripForce(cfg(), KIN)
    for p in [0.9] * 5:
        g.update(np.array([p, p, 0, 0, 0]), tips, cube, R, q)
    f = [g.update(np.zeros(5), tips, cube, R, q)[1][0] for _ in range(4)]
    assert f[0] > f[1] > f[2] - 1e-9 and f[-1] == 0


def test_refuses_to_guess():
    for k in ("mass", "mu", "stiffness"):
        c = cfg()
        setattr(c, k, None)
        with pytest.raises(ValueError, match=k):
            GripForce(c, KIN)


def test_identify_recovers_stiffness():
    rng = np.random.default_rng(3)
    true = rng.uniform(0.5, 3, 16)
    q = rng.uniform(*KIN.limits.T, (200, 16)) * 0.6
    f = rng.uniform(1, 5, (200, 5))
    n = rng.normal(size=(200, 5, 3))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    tau = np.einsum("nfcj,nfc->nj", KIN.jacobian(q)[1], f[..., None] * n)
    assert np.allclose(identify(q + tau / true, q, f, n, KIN), true, rtol=1e-6)


# ---------- whole loop on a fake robot ----------

class Pos(dict):
    def as_dict(self):
        return dict(self)


def test_loop_closes_on_targets(tmp_path):
    pts = np.concatenate([cube_points(200), np.random.default_rng(0).uniform([0.6, -.1, 0], [0.8, .1, .02], (300, 3))])

    class Camera:
        cube = np.arange(500) < 200

        def object_points(self):
            return pts.copy()

    class Hand:
        q = Pos(KIN.to_orca(KIN.neutral))

        def get_joint_position(self):
            return self.q

        def set_joint_positions(self, pos):
            self.q = Pos(pos)

        def set_max_current(self, mA):
            self.mA = mA

    class Arm:
        T = np.eye(4)

        def flange_pose(self):
            return self.T

        def send_flange_pose(self, T):
            self.T = T

    q = np.clip(KIN.neutral + 0.3, *KIN.limits.T)
    goal = KIN.points(q)[0] @ rotvec(np.array([0.1, 0.2, 0.4])).T + [0.2, 0.1, 0.1]
    arm, hand = Arm(), Hand()
    d = Deployer(lambda t, o: (np.tile(goal, (1, 30, 1, 1)), np.zeros((1, 30, 5))), arm, hand, Camera(),
                 cfg(), log=str(tmp_path / "log.csv"))
    first = d.step()
    assert np.linalg.norm(first["palm"][:3, 3] - (np.eye(4) @ d.palm)[:3, 3]) <= 0.04 + 1e-9    # speed limit
    for _ in range(60):
        d.step()
    assert np.linalg.norm(d.observe()[2] - goal, axis=1).max() < 0.005
    assert hand.mA == 250.0 and hand.q["wrist"] == -20.0
    assert fit_pose is not None and control.G > 9

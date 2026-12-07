"""The sim's virtual camera (packages/sim/sim/camera.py): points only where it sees, hidden ones invisible."""
import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sim"))
from sim.camera import SimCamera, footprint  # noqa: E402

H = 0.03
SCENE = f"""
<mujoco>
  <worldbody>
    <geom name="table" type="box" size="1 1 0.01" pos="0 0 -0.01"/>
    <body name="cube" pos="0 0 {H}"><freejoint/><geom type="box" size="{H} {H} {H}"/></body>
    <body name="wall" pos="0 2 0.2"><freejoint/><geom type="box" size="0.01 0.2 0.2"/></body>
  </worldbody>
</mujoco>"""


def scene():
    m = mujoco.MjModel.from_xml_string(SCENE)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d, m.body("cube").id, m.body("wall").id


def move(m, d, body, pos, yaw_deg=0.0):
    qa = m.jnt_qposadr[m.body_jntadr[body]]
    d.qpos[qa:qa + 3] = pos
    d.qpos[qa + 3:qa + 7] = np.cos(np.deg2rad(yaw_deg) / 2), 0, 0, np.sin(np.deg2rad(yaw_deg) / 2)
    mujoco.mj_forward(m, d)


def world(d, b, P):
    return d.xpos[b] + P @ d.xmat[b].reshape(3, 3).T


def test_samples_only_the_faces_it_sees():
    m, d, cube, _ = scene()
    cam = SimCamera([0.5, 0.0, 0.5], [0.0, 0.0], 60.0)          # in front (+x) and above
    s = cam.sample(m, d, [cube], [200])
    assert s.report["objects"][0]["sampled"] == 200
    S = s.surface[s.body == cube]
    assert np.all((S[:, 0] > H - 1e-3) | (S[:, 2] > H - 1e-3))   # the +x face and the top only
    assert np.all(cam.visible(m, d, world(d, cube, S), s.body[s.body == cube]))


def test_hidden_points_are_not_seen():
    m, d, cube, wall = scene()
    cam = SimCamera([0.5, 0.0, 0.5], [0.0, 0.0], 60.0)
    s = cam.sample(m, d, [cube], [100])
    S, b = s.surface[s.body == cube], s.body[s.body == cube]
    move(m, d, wall, [0.25, 0.0, 0.2])                           # a wall between the camera and the cube
    assert not cam.visible(m, d, world(d, cube, S), b).any()
    move(m, d, wall, [0.0, 2.0, 0.2])
    move(m, d, cube, [0.0, 0.0, H], yaw_deg=180)                 # turned: the sampled side faces away
    side = (S[:, 0] > H - 1e-3) & (S[:, 2] < H - 5e-3)         # +x face, off its top edge (the edge is still seen)
    top = S[:, 2] > H - 1e-3
    vis = cam.visible(m, d, world(d, cube, S), b)
    assert side.any() and not vis[side].any() and vis[top].all()


def test_footprint_straight_down():
    fp = footprint([0.0, 0.0, 1.0], [0.0, 0.0, 0.0], 90.0, 0.0, size=(960, 540))
    np.testing.assert_allclose(np.abs(fp[:, :2]).max(0), [540 / 960, 1.0], atol=0.01)   # image width along y
    np.testing.assert_allclose(fp[:, 2], 0.0, atol=1e-9)

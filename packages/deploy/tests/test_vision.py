"""Object tracking geometry on a synthetic scene: the station's two calibrated cameras (config/cameras/calib.json,
at 960x540) looking at a ray-traced cube on the table. No ROS, no torch."""
import json

import numpy as np
import pytest

from deploy import config as cfg
from deploy.vision.camera_model import CameraModel, correct_depth, scale_intrinsics
from deploy.vision.fusion import fuse
from deploy.vision.queries import init_queries
from deploy.vision.stream import StreamingObjectTracker

CALIB = json.loads((cfg.DEPLOY_ROOT / "config" / "cameras" / "calib.json").read_text())
SIZE = (960, 540)
NAMES = ("oak", "oak_1")
CUBE = 0.057


def cameras(**kw):
    return {n: CameraModel.from_calib(n, CALIB, SIZE, depth_correction=False, **kw) for n in NAMES}


def scene_center(cams):
    """Point on the table (world z = 0) nearest to both optical axes, in the table frame."""
    T_wb = np.linalg.inv(np.asarray(CALIB["T_base_world"]))
    o, d = [], []
    for c in cams.values():
        T = T_wb @ c.T_base_cam
        o.append(T[:3, 3])
        d.append(T[:3, 2])
    # closest points of two lines
    w0 = o[0] - o[1]
    a, b, cc, dd, e = d[0] @ d[0], d[0] @ d[1], d[1] @ d[1], d[0] @ w0, d[1] @ w0
    s = (b * e - cc * dd) / (a * cc - b * b)
    t = (a * e - b * dd) / (a * cc - b * b)
    p = (o[0] + s * d[0] + o[1] + t * d[1]) / 2
    return np.array([p[0], p[1], 0.0])


def render(cam, boxes):
    """Depth (mm, uint16) and label image (-1 = table/background, k = box k) of axis-aligned boxes
    [(lo, hi), ...] given in the table frame, standing on the table plane z = 0."""
    T_wc = np.linalg.inv(np.asarray(CALIB["T_base_world"])) @ cam.T_base_cam
    r = cam.rays()
    d_cam = np.concatenate([r, np.ones(r.shape[:2] + (1,))], -1)     # z = 1: ray parameter = camera z
    d = d_cam @ T_wc[:3, :3].T
    o = T_wc[:3, 3]
    t_best = np.full(r.shape[:2], np.inf)
    label = np.full(r.shape[:2], -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_plane = -o[2] / d[..., 2]
        hit = t_plane > 0
        t_best[hit] = t_plane[hit]
        for k, (lo, hi) in enumerate(boxes):
            t1, t2 = (np.asarray(lo) - o) / d, (np.asarray(hi) - o) / d
            tn = np.nanmax(np.minimum(t1, t2), -1)
            tf = np.nanmin(np.maximum(t1, t2), -1)
            hit = (tn <= tf) & (tn > 0) & (tn < t_best)
            t_best[hit], label[hit] = tn[hit], k
    depth = np.where(np.isfinite(t_best), np.round(t_best * 1000), 0).astype(np.uint16)
    return depth, label


def cube_box(center, size=CUBE, dx=0.0):
    lo = center + np.array([dx - size / 2, -size / 2, 0.0])
    return lo, lo + np.array([size, size, size])


def dist_to_box(P_world, lo, hi):
    """Distance of points to the surface of an axis-aligned box (outside or inside)."""
    q = np.maximum(lo - P_world, P_world - hi)
    outside = np.linalg.norm(np.maximum(q, 0), axis=1)
    inside = np.minimum(np.max(q, axis=1), 0)
    return np.abs(outside + inside)


def to_world(P_base):
    T = np.linalg.inv(np.asarray(CALIB["T_base_world"]))
    return P_base @ T[:3, :3].T + T[:3, 3]


def test_intrinsics_scale_and_projection_round_trip():
    K = np.asarray(CALIB["cameras"]["oak"]["K"])
    K2 = scale_intrinsics(K, (1920, 1080), SIZE)
    assert np.isclose(K2[0, 0], K[0, 0] / 2) and np.isclose(K2[0, 2], (K[0, 2] + 0.5) / 2 - 0.5)
    cam = cameras()["oak"]
    uv = np.array([[100.0, 80.0], [480.0, 270.0], [900.0, 500.0]])
    P = np.concatenate([cam.undistort_px(uv), np.ones((3, 1))], 1) * 0.8
    assert np.allclose(cam.project(P), uv, atol=0.05)
    assert np.isclose(correct_depth(0.8, {"a": 1.0, "b": 0.0}), 0.8)


def test_the_scene_is_seen_by_both_cameras():
    cams = cameras()
    box = cube_box(scene_center(cams))
    for c in cams.values():
        _, label = render(c, [box])
        assert (label == 0).sum() > 200, f"{c.name} does not see the test cube"


def test_queries_sample_both_cameras_and_cross_where_visible():
    cams = cameras()
    box = cube_box(scene_center(cams))
    depth, masks = {}, {}
    for n, c in cams.items():
        depth[n], label = render(c, [box])
        masks[n] = [label == 0]
    table = init_queries(cams, depth, masks, [100], np.random.default_rng(0))
    assert table.report["filled"] == 100
    assert set(table.primary.tolist()) == {0, 1}                    # half sampled in each camera
    assert np.all(dist_to_box(to_world(table.P0), *box) < 0.004)   # on the cube's surface
    # queries land on the cube in their camera (cross-camera ones are accepted within the mask dilated by 3 px)
    for n in NAMES:
        ui = np.round(table.uv[n]).astype(int)
        assert np.mean(masks[n][0][ui[:, 1], ui[:, 0]]) > 0.95
    assert table.report["two_view"] > 20


def test_occluded_points_get_no_query_in_the_occluded_camera():
    cams = cameras()
    center = scene_center(cams)
    box = cube_box(center)
    # a tall wall right next to the cube, between it and oak_1's side
    o1 = (np.linalg.inv(np.asarray(CALIB["T_base_world"])) @ cams["oak_1"].T_base_cam)[:3, 3]
    toward = (o1[:2] - center[:2]) / np.linalg.norm(o1[:2] - center[:2])
    wc = center + np.r_[toward * 0.08, 0.0]
    wall = (wc - np.array([0.12, 0.12, 0.0]), wc + np.array([0.12, 0.12, 0.6]))
    depth, masks = {}, {}
    for n, c in cams.items():
        depth[n], label = render(c, [box, wall])
        masks[n] = [label == 0]
    table = init_queries(cams, depth, masks, [60], np.random.default_rng(0))
    # whatever each camera sees of the cube, no query lands on the wall
    for n, c in cams.items():
        if len(table.uv[n]):
            _, label = render(c, [box, wall])
            ui = np.round(table.uv[n]).astype(int)
            assert np.mean(label[ui[:, 1], ui[:, 0]] == 0) > 0.95


def test_fusion_rules():
    primary = np.array([0, 1, 0, -1])
    a = (np.array([0, 1, 2]), np.array([[0, 0, 1.0], [1, 0, 0], [0, 0, 0]]), np.array([0.5, 0.5, 0.5]))
    b = (np.array([0, 1, 2]), np.array([[0, 0, 1.01], [1, 0.5, 0], [np.nan] * 3]), np.array([1.0, 1.0, 1.0]))
    xyz, st = fuse(4, [a, b], primary, gate_m=0.02)
    assert np.isclose(xyz[0, 2], (1.0 * 4 + 1.01 * 1) / 5)          # agree: 1/z^2 weighted mean
    assert np.allclose(xyz[1], [1, 0.5, 0])                         # disagree: primary (camera 1) wins
    assert np.allclose(xyz[2], [0, 0, 0])                           # one view
    assert np.isnan(xyz[3]).all()                                   # empty slot
    assert st["disagree"] == 1 and st["n_views"].tolist() == [2, 2, 1, 0]


class _Segmenter:
    def __init__(self, masks):
        self.masks = masks
        self.calls = 0

    def segment(self, rgb, prompts):
        name = NAMES[self.calls % len(NAMES)]
        self.calls += 1
        return self.masks[name]


class _StaticTracker:
    """A static scene: every query stays where it was queried; camera 'hide' reports nothing visible."""

    def __init__(self, hide=False):
        self.hide = hide

    def start(self, rgb, uv):
        self.uv = np.asarray(uv)

    def push(self, rgb):
        return self.uv, np.full(len(self.uv), not self.hide)


def test_stream_fuses_both_cameras_and_falls_back_to_one():
    cams = cameras()
    box = cube_box(scene_center(cams))
    depth, masks, frames = {}, {}, {}
    for n, c in cams.items():
        depth[n], label = render(c, [box])
        masks[n] = [label == 0, None]
        frames[n] = (np.zeros(SIZE[::-1] + (3,), np.uint8), depth[n])
    tr = StreamingObjectTracker(cams, _Segmenter(masks), lambda c: _StaticTracker(), ["cube", "box"], [80, 40])
    report = tr.init(frames)
    assert report["filled"] == 80 and report["objects"][1]["per_camera"]["oak"]["sampled"] == 0
    for n in NAMES:
        tr.update(n, *frames[n], t=1.0)
    out = tr.output()
    assert out.xyz.shape == (120, 3) and out.stats["valid"] == {"cube": 80, "box": 0}
    err = dist_to_box(to_world(out.xyz[:80]), *box)
    assert np.median(err) < 0.001 and err.max() < 0.005              # fused points stay on the cube
    assert out.stats["two_view"] > 20
    assert np.isnan(out.xyz[80:]).all()                              # box slots stay empty
    # oak_1 loses sight: slots it sampled fall back to oak's estimate where oak tracks them too
    tr.trackers["oak_1"].hide = True
    tr.update("oak_1", *frames["oak_1"], t=1.05)
    out2 = tr.output()
    assert out2.stats["valid"]["cube"] == int(np.isin(np.arange(80), tr.table.slot["oak"]).sum())
    # a stale camera is left out
    tr.update("oak", *frames["oak"], t=2.0)
    assert tr.output().stats["used"] == ["oak"]


def test_stream_refuses_when_nothing_is_found():
    cams = cameras()
    frames = {n: (np.zeros(SIZE[::-1] + (3,), np.uint8), np.zeros(SIZE[::-1], np.uint16)) for n in NAMES}
    tr = StreamingObjectTracker(cams, _Segmenter({n: [None] for n in NAMES}), lambda c: _StaticTracker(),
                                ["cube"], [10])
    with pytest.raises(RuntimeError):
        tr.init(frames)

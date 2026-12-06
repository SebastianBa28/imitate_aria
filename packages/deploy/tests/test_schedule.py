"""deploy.vision.schedule.TickScheduler against simulated 30 fps cameras and a worker blocked by window calls.

    pixi run -e hw pytest -q tests/test_schedule.py
"""
import numpy as np

from deploy.vision.schedule import TickScheduler

FPS_CAM, DELIVERY = 30.0, 0.065          # camera rate; capture -> received in tracker_node (measured: ~65 ms)


def simulate(cams, fps, window_s, duration=20.0, offsets=None, missing=None, max_lag_s=0.6):
    """Worker loop on a simulated clock. window_s: blocking time of the window call per camera (every 8th tick);
    other ticks cost 2 ms per camera. missing(cam, t) -> True drops that camera frame. Returns the ticks
    [(t_tick, {cam: t_frame}, info)]."""
    offsets = offsets or {c: 0.01 * i for i, c in enumerate(cams)}
    sched = TickScheduler(cams, 1.0 / fps, max_lag_s=max_lag_s)
    frames = sorted((k / FPS_CAM + offsets[c], c) for c in cams for k in range(int(duration * FPS_CAM)))
    frames = [(t, c) for t, c in frames if not (missing and missing(c, t))]
    i, now, ticks = 0, 1.0, []
    sched.start({c: next(t for t, cc in frames if cc == c and t >= 0.9) for c in cams})
    while now < duration:
        while i < len(frames) and frames[i][0] + DELIVERY <= now:
            sched.add(frames[i][1], frames[i][0], None)
            i += 1
        r = sched.next(now)
        if r is None:
            now += 0.005
            continue
        t_tick, picks, info = r
        ticks.append((t_tick, {c: t for c, (t, _) in picks.items()}, info))
        now += sum(window_s if len(ticks) % 8 == 0 else 0.002 for _ in picks)
    return ticks


def frame_times(ticks, cam):
    return np.array([p[cam] for _, p, _ in ticks if cam in p])


def test_one_camera_keeps_10hz_despite_window_calls():
    ticks = simulate(["oak"], 10, window_s=0.55)
    t = frame_times(ticks, "oak")
    assert ticks[-1][2]["dropped"] == 0
    dt = np.diff(t)
    assert abs(np.median(dt) - 0.1) < 0.01 and dt.max() < 0.1 + 1 / FPS_CAM + 1e-6   # steady, nothing skipped
    assert len(t) / (t[-1] - t[0]) > 9.8


def test_two_cameras_share_every_tick():
    ticks = simulate(["oak", "oak_1"], 10, window_s=0.3)
    assert all(set(p) == {"oak", "oak_1"} for _, p, _ in ticks)
    spread = [abs(p["oak"] - p["oak_1"]) for _, p, _ in ticks]
    assert max(spread) < 0.02                        # the same instant (cameras 10 ms apart)
    assert ticks[-1][2]["dropped"] == 0


def test_over_budget_drops_ticks_and_bounds_the_lag():
    # two cameras at 0.45 s per window call = 0.9 s of work per 0.8 s of frames: can't keep up
    ticks = simulate(["oak", "oak_1"], 10, window_s=0.45, duration=30.0)
    assert ticks[-1][2]["dropped"] > 0
    lags = [info["lag"] for _, _, info in ticks]
    assert max(lags) < 0.6 + 0.9 + 0.1               # max_lag + one window cycle of work + slack
    assert all(set(p) == {"oak", "oak_1"} for _, p, _ in ticks)


def test_30hz_request_cannot_be_met_but_stays_bounded():
    ticks = simulate(["oak"], 30, window_s=0.35, duration=20.0)
    t = frame_times(ticks, "oak")
    assert ticks[-1][2]["dropped"] > 0
    assert max(info["lag"] for _, _, info in ticks) < 0.6 + 0.35 + 0.1


def test_stalled_camera_is_left_out_then_rejoins():
    gone = lambda c, t: c == "oak_1" and 5.0 < t < 8.0   # noqa: E731
    ticks = simulate(["oak", "oak_1"], 10, window_s=0.2, missing=gone)
    alone = [tt for tt, p, info in ticks if set(p) == {"oak"}]
    assert alone and min(alone) > 5.0 and max(alone) < 8.2                 # only while oak_1 was gone (+ stall_s)
    assert set(ticks[-1][1]) == {"oak", "oak_1"}                            # back in lockstep
    t = frame_times(ticks, "oak")
    assert np.diff(t).max() < 1.2                                           # oak waited at most ~stall_s


def test_a_lost_frame_takes_the_next_one():
    lost = lambda c, t: c == "oak_1" and abs(t - (10.0 + 0.01)) < 0.01      # noqa: E731
    ticks = simulate(["oak", "oak_1"], 10, window_s=0.2, missing=lost)
    assert all(set(p) == {"oak", "oak_1"} for _, p, _ in ticks)
    assert max(abs(p["oak"] - p["oak_1"]) for _, p, _ in ticks) < 0.05

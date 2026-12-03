"""Runs a policy against the simulated station exactly the way policy_node does on the robot:

every 1/policy.hz s: observation -> policy.act -> deploy.safety.ActionFilter (ROMs, workspace, step limits, Live
max lead from the measured pose) -> hand joint targets + flange pose target to the simulated hardware.

Logs per tick (commands, measurements, clips, the policy's info and target keypoints) and can record a video
or show the passive MuJoCo viewer in real time. Markers: green = the policy's target keypoints, orange = the
commanded flange, blue = measured keypoints.
"""
import time

import mujoco
import numpy as np

from deploy.safety import ActionFilter


class Recorder:
    """Offscreen frames of some cameras, side by side, at `fps`."""

    def __init__(self, m, cameras=("overview", "oak"), size=(480, 640), fps=30):
        self.r = mujoco.Renderer(m, *size)
        self.cameras, self.fps, self.frames = cameras, fps, []

    def capture(self, d, markers):
        imgs = []
        for cam in self.cameras:
            self.r.update_scene(d, camera=cam)
            add_markers(self.r.scene, markers)
            imgs.append(self.r.render())
        self.frames.append(np.concatenate(imgs, axis=1))

    def save(self, path):
        import imageio

        imageio.mimwrite(path, self.frames, fps=self.fps, quality=7, macro_block_size=8)


def add_markers(scn, markers):
    for pos, size, rgba in markers:
        if scn.ngeom >= scn.maxgeom:
            return
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [size, 0, 0], np.asarray(pos, float),
                            np.eye(3).reshape(9), np.asarray(rgba, np.float32))
        scn.ngeom += 1


def run(station, policy, conf, seconds, live=True, settle_s=0.5, recorder=None, viewer=None, realtime=False,
        verbose=True):
    """Returns a dict of per-tick arrays (see `log` below)."""
    hz = conf["policy"]["hz"]
    dt = 1.0 / hz
    station.step(settle_s)
    filt = ActionFilter(conf)
    needs_obj = bool(getattr(policy, "needs_object_points", False))
    obs = station.observation(objects=needs_obj)
    filt.reset(obs.hand_q, (obs.arm_pos, obs.arm_quat))
    policy.reset(obs)

    log = {k: [] for k in ("t", "arm_cmd", "arm_meas", "arm_raw", "quat_cmd", "quat_meas", "hand_cmd", "hand_meas",
                           "hand_raw", "hand_clip_deg", "arm_clip_mm", "kp_meas", "kp_target", "latency_ms", "objects")}
    infos = []
    n_ticks = int(round(seconds * hz))
    frame_dt = None if recorder is None else 1.0 / recorder.fps
    next_frame = station.t
    markers = []
    wall0, sim0 = time.perf_counter(), station.t
    for k in range(n_ticks):
        obs = station.observation(objects=needs_obj)
        t0 = time.perf_counter()
        action = policy.act(obs)
        latency = (time.perf_counter() - t0) * 1e3
        arm_t = None if action.arm_pos is None else (action.arm_pos, action.arm_quat)
        last_hand, last_arm, hand_clip, arm_clip = filt.apply(action.hand_q, arm_t, live, (obs.arm_pos, obs.arm_quat),
                                                              arm_q=station.arm_q(), hand_q=obs.hand_q)
        if live:
            station.command_hand(last_hand)
            if last_arm is not None:
                station.command_arm(*last_arm)

        target = getattr(policy, "last_target", None)
        log["t"].append(obs.t)
        log["arm_cmd"].append(np.full(3, np.nan) if last_arm is None else last_arm[0])
        log["quat_cmd"].append(np.full(4, np.nan) if last_arm is None else last_arm[1])
        log["arm_raw"].append(np.full(3, np.nan) if action.arm_pos is None else action.arm_pos)
        log["arm_meas"].append(obs.arm_pos)
        log["quat_meas"].append(obs.arm_quat)
        log["hand_cmd"].append(last_hand)
        log["hand_raw"].append(np.full(17, np.nan) if action.hand_q is None else action.hand_q)
        log["hand_meas"].append(obs.hand_q)
        log["hand_clip_deg"].append(hand_clip)
        log["arm_clip_mm"].append(arm_clip)
        log["kp_meas"].append(station.keypoints())
        log["kp_target"].append(np.full((8, 3), np.nan) if target is None else np.asarray(target)[:8])
        log["latency_ms"].append(latency)
        log["objects"].append(np.concatenate([p for p, _ in station.object_poses()] or [np.zeros(0)]))
        infos.append(action.info)

        markers = [(p, 0.006, (0.1, 0.9, 0.2, 0.8)) for p in ([] if target is None else np.asarray(target))]
        if last_arm is not None:
            markers.append((last_arm[0], 0.012, (1.0, 0.5, 0.1, 0.8)))

        # physics until the next tick, frames and viewer on the way
        t_next = obs.t + dt
        while station.t < t_next - 1e-9:
            h = min(t_next - station.t, frame_dt or dt)
            if recorder is not None:
                h = min(h, max(next_frame - station.t, station.m.opt.timestep))
            station.step(h)
            if recorder is not None and station.t >= next_frame - 1e-9:
                recorder.capture(station.d, markers + [(p, 0.005, (0.2, 0.4, 1.0, 0.9)) for p in station.keypoints()])
                next_frame += frame_dt
        if viewer is not None:
            if not viewer.is_running():
                break
            with viewer.lock():
                viewer.user_scn.ngeom = 0
                add_markers(viewer.user_scn, markers)
            viewer.sync()
        if realtime:   # keep sim time in step with the wall clock
            sleep = wall0 + (station.t - sim0) - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)

    out = {k: np.asarray(v) for k, v in log.items()}
    for key in sorted({k for i in infos for k in i}):
        out[f"info.{key}"] = np.array([i.get(key, np.nan) for i in infos], dtype=np.float64)
    if verbose:
        print(summary(out))
    return out


def summary(log):
    """Short text report: tracking, clipping, IK and keypoint errors."""
    lines = []
    arm_lag = np.linalg.norm(log["arm_cmd"] - log["arm_meas"], axis=1) * 1e3
    if np.isfinite(arm_lag).any():
        lines.append(f"arm: commanded vs measured flange (next tick's observation lags one tick) median "
                     f"{np.nanmedian(arm_lag):.1f} mm, max {np.nanmax(arm_lag):.1f} mm; "
                     f"clipped (workspace/step/lead) median {np.median(log['arm_clip_mm']):.1f} mm, max "
                     f"{np.max(log['arm_clip_mm']):.1f} mm, {np.mean(log['arm_clip_mm'] > 1):.0%} of ticks > 1 mm")
    hand_err = np.rad2deg(np.abs(log["hand_cmd"][:-1] - log["hand_meas"][1:]))
    lines.append(f"hand: commanded vs reached one tick later median {np.median(hand_err):.1f} deg, p95 "
                 f"{np.percentile(hand_err, 95):.1f} deg; ROM clip max {np.max(log['hand_clip_deg']):.1f} deg")
    kp_err = np.linalg.norm(log["kp_target"][:-1] - log["kp_meas"][1:], axis=2) * 1e3
    if np.isfinite(kp_err).any():
        lines.append(f"keypoints: policy target vs reached one tick later, median {np.nanmedian(kp_err):.1f} mm, "
                     f"p90 {np.nanpercentile(kp_err, 90):.1f} mm (tips {np.nanmedian(kp_err[:, :5]):.1f}, "
                     f"wrist/knuckles {np.nanmedian(kp_err[:, 5:]):.1f})")
    if "info.ik_err_mm" in log:
        lines.append(f"hand IK error median {np.nanmedian(log['info.ik_err_mm']):.1f} mm, max "
                     f"{np.nanmax(log['info.ik_err_mm']):.1f} mm")
    lines.append(f"policy latency median {np.median(log['latency_ms']):.1f} ms")
    return "\n".join(lines)

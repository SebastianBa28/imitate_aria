"""How fast the Franka controller follows commanded end-effector poses: command test trajectories, record the
measured pose, and measure dead time, lag vs speed, deadband and overshoot.

    cd packages/deploy
    ROS_DOMAIN_ID=7 pixi run -e hw python tools/arm_response.py steps --axis z --sizes 0.01        # first try
    ROS_DOMAIN_ID=7 pixi run -e hw python tools/arm_response.py steps [--axis x|y|z|all] [--sizes 0.005 0.01 0.02 0.05]
    ROS_DOMAIN_ID=7 pixi run -e hw python tools/arm_response.py sine  [--axis ...] [--amp 0.03] [--freqs 0.1 0.2 0.5 1.0]
    ROS_DOMAIN_ID=7 pixi run -e hw python tools/arm_response.py ramp  [--axis ...] [--speeds 0.02 0.05 0.1 0.2] [--length 0.10]
        common: [--rate 10] [--label NAME] [--yes]
    pixi run -e hw python tools/arm_response.py --analyze ../../raw_data/arm_response/<dir> [--plot]

THIS MOVES THE ARM. Run it with policy_node stopped (the script refuses if anything else publishes arm commands),
the arm in free space and the E-stop in hand. If the arm doesn't move at all, check robot_mode on the NUC first
(2 = Move, 4 = Reflex: a Reflex freezes the arm while its pose keeps streaming).

Modes (each around the pose measured at start, orientation held; every target must lie inside arm.workspace,
otherwise the test is refused, not clipped):
- steps: per size, a step of +size along the axis, hold 2 s, step back, hold 2 s -> dead time (first move > 1 mm),
  10-90 % rise time, settling time (within max(2 mm, 2 %)), overshoot, steady-state error to the commanded target (the controller's deadband).
- sine: per frequency, amp * sin(2 pi f t) along the axis (2 s amplitude ramp in and out), --cycles steady cycles ->
  delay (fitted phase and cross-correlation), amplitude ratio, RMS error. A pure transport delay gives the same
  delay at every frequency; a filter/speed limit gives a delay and an amplitude loss that grow with frequency.
- ramp: per speed, constant-speed moves over --length (centred on the start pose) and back, 1 s holds at the ends ->
  following distance at constant speed, equivalent delay = distance / speed, achieved speed, overshoot at the end.
  A deadband adds deadband / speed to that delay, so it grows at low speeds. Moves under 1 s are marked "short":
  the arm may not reach the commanded speed in them (raise --length for fast speeds).
The policy streams targets at policy.hz (10 Hz); --rate sets the command rate here (default 10).

Recorded in <repo>/raw_data/arm_response/<label>_<mon><day>[_N]/: cmd.csv (t_send, x, y, z, qx, qy, qz, qw),
pose.csv (t_rx, t_stamp, x, y, z, qx, qy, qz, qw), joints.csv (t_rx, right_joint1..7), meta.json (mode, args,
start pose, segments). Times are the laptop's clock (time.time()) at send / receive, so the delays include DDS
transport; t_stamp is the controller's header stamp (the NUC clock, maybe offset). --analyze prints the results and
writes summary.json (+ response.png with --plot, needs matplotlib).
"""
import argparse
import csv
import datetime
import json
import select
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
AXES = {"x": 0, "y": 1, "z": 2}
HOLD_STEP_S, HOLD_RAMP_S, RAMP_SINE_S, HOLD_SINE_S = 2.0, 1.0, 2.0, 1.0
REPOSITION_SPEED = 0.02          # m/s, moves between tests (ramp mode: to the start of the range and back)


# --- trajectories (no ROS) ------------------------------------------------------------------------------------------
class Builder:
    """Command samples at `rate` Hz: offsets (m) from the start position, plus segment records for the analysis."""

    def __init__(self, rate):
        self.dt = 1.0 / rate
        self.t, self.off, self.segments = [], [], []
        self.now, self.cur = 0.0, np.zeros(3)

    def _emit(self, n, f):
        for k in range(1, n + 1):
            self.now += self.dt
            self.cur = f(k / n)
            self.t.append(self.now)
            self.off.append(self.cur.copy())

    def hold(self, s):
        p = self.cur.copy()
        self._emit(max(1, round(s / self.dt)), lambda _: p)

    def jump(self, to):
        """One sample at the new position (a step)."""
        to = np.asarray(to, dtype=np.float64)
        self._emit(1, lambda _: to)

    def path(self, offsets):
        """Explicit samples, one per tick."""
        for o in offsets:
            self.now += self.dt
            self.cur = np.asarray(o, dtype=np.float64)
            self.t.append(self.now)
            self.off.append(self.cur.copy())

    def line(self, to, speed):
        to = np.asarray(to, dtype=np.float64)
        a = self.cur.copy()
        n = max(1, round(np.linalg.norm(to - a) / speed / self.dt))
        self._emit(n, lambda u: a + u * (to - a))

    def arrays(self):
        return np.array(self.t), np.array(self.off)


def unit(axis):
    e = np.zeros(3)
    e[AXES[axis]] = 1.0
    return e


def build(mode, args):
    """-> (t (N,), offsets (N, 3), segments [dict]). t: s after the start of the test."""
    b = Builder(args.rate)
    axes = ["x", "y", "z"] if args.axis == "all" else [args.axis]
    b.hold(1.0)
    for ax in axes:
        e = unit(ax)
        if mode == "steps":
            for s in args.sizes:
                for to in (s * e, np.zeros(3)):
                    fr = b.cur.copy()
                    b.jump(to)
                    b.segments.append({"kind": "step", "axis": ax, "t": b.now, "from": fr.tolist(), "to": to.tolist(),
                                       "size": float(np.dot(to - fr, e)), "t_end": b.now + HOLD_STEP_S})
                    b.hold(HOLD_STEP_S)
        elif mode == "sine":
            for f in args.freqs:
                n_ramp, n_steady = round(RAMP_SINE_S / b.dt), round(args.cycles / f / b.dt)
                n = 2 * n_ramp + n_steady
                tt = b.dt * np.arange(1, n + 1)                  # time since the sine's phase 0
                env = np.ones(n)
                env[:n_ramp] = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, n_ramp + 1) / n_ramp)
                env[n_ramp + n_steady:] = env[:n_ramp][::-1]
                t_phase0 = b.now
                b.path(args.amp * (env * np.sin(2 * np.pi * f * tt))[:, None] * e)
                b.segments.append({"kind": "sine", "axis": ax, "freq": f, "amp": args.amp, "t_phase0": t_phase0,
                                   "t": t_phase0 + b.dt * n_ramp, "t_end": t_phase0 + b.dt * (n_ramp + n_steady)})
                b.path([np.zeros(3)])
                b.hold(HOLD_SINE_S)
        elif mode == "ramp":
            lo, hi = -args.length / 2 * e, args.length / 2 * e
            b.line(lo, REPOSITION_SPEED)
            b.hold(HOLD_RAMP_S)
            for v in args.speeds:
                for to in (hi, lo):
                    fr = b.cur.copy()
                    ts = b.now
                    b.line(to, v)
                    b.segments.append({"kind": "ramp", "axis": ax, "speed": v, "t": ts, "t_end": b.now,
                                       "from": fr.tolist(), "to": to.tolist(), "t_hold_end": b.now + HOLD_RAMP_S})
                    b.hold(HOLD_RAMP_S)
            b.line(np.zeros(3), REPOSITION_SPEED)
            b.hold(HOLD_RAMP_S)
    b.hold(1.0)
    t, off = b.arrays()
    return t, off, b.segments


def check_workspace(start, off, ws):
    P = start + off
    lo = np.array([ws["x"][0], ws["y"][0], ws["z"][0]])
    hi = np.array([ws["x"][1], ws["y"][1], ws["z"][1]])
    bad = ~((P >= lo) & (P <= hi)).all(1)
    if bad.any():
        p = P[np.argmax(bad)]
        return f"target {np.round(p, 3).tolist()} is outside arm.workspace {ws}: move the arm or shrink the test"
    return None


# --- recording (ROS) --------------------------------------------------------------------------------------------------
def run_dir(label):
    base = REPO_ROOT / "raw_data" / "arm_response"
    stem = f"{label}_{datetime.date.today().strftime('%b%d').lower()}"
    d, n = base / stem, 1
    while d.exists():
        d, n = base / f"{stem}_{n}", n + 1
    d.mkdir(parents=True)
    return d


def quit_requested():
    if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.readline().strip().lower() == "q"
    return False


def record(mode, args):
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    from deploy import config as cfg
    from deploy.ros_util import pose_from_msg, pose_msg, stamp_to_sec
    from kinematics import contract

    conf = cfg.load()
    ws = conf["arm"]["workspace"]
    t_rel, off, segments = build(mode, args)

    class Rec(Node):
        def __init__(self):
            super().__init__("arm_response")
            self.lock = threading.Lock()
            self.poses, self.joints, self.frame = [], [], None
            self.pub = self.create_publisher(PoseStamped, contract.ARM_POSE_CMD, 10)
            self.create_subscription(PoseStamped, contract.ARM_POSE, self.on_pose, 50)
            self.create_subscription(JointState, contract.ARM_JOINT_STATE, self.on_joints, 50)

        def on_pose(self, msg):
            t = time.time()
            p, q = pose_from_msg(msg)
            with self.lock:
                self.frame = msg.header.frame_id
                self.poses.append((t, stamp_to_sec(msg.header.stamp), *p, *q))

        def on_joints(self, msg):
            t = time.time()
            idx = {n: i for i, n in enumerate(msg.name)}
            if all(n in idx for n in contract.ARM_JOINT_NAMES):
                with self.lock:
                    self.joints.append((t, *(msg.position[idx[n]] for n in contract.ARM_JOINT_NAMES)))

        def latest(self):
            with self.lock:
                return self.poses[-1] if self.poses else None

        def send(self, p, q):
            self.pub.publish(pose_msg(self.get_clock().now().to_msg(), contract.ARM_FRAME, p, q))

    rclpy.init()
    node = Rec()
    spin = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin.start()
    cmds = []
    try:
        t_wait = time.time()
        while node.latest() is None:
            if time.time() - t_wait > 5.0:
                sys.exit(f"no {contract.ARM_POSE} in 5 s (Franka controller running? ROS_DOMAIN_ID=7?)")
            time.sleep(0.05)
        if node.frame != contract.ARM_FRAME:
            sys.exit(f"arm pose in frame {node.frame!r}, expected {contract.ARM_FRAME!r}")
        time.sleep(1.0)        # discovery: let the controller's subscription and other publishers show up
        others = [i.node_name for i in node.get_publishers_info_by_topic(contract.ARM_POSE_CMD)
                  if i.node_name != node.get_name()]
        if others:
            sys.exit(f"{contract.ARM_POSE_CMD} already has publishers {others}: stop policy_node first")
        if not node.get_subscriptions_info_by_topic(contract.ARM_POSE_CMD):
            sys.exit(f"nothing subscribes to {contract.ARM_POSE_CMD} (is the Franka controller running?)")
        last = node.latest()
        start_p, start_q = np.array(last[2:5]), np.array(last[5:9])
        err = check_workspace(start_p, off, ws)
        if err:
            sys.exit(err)
        ext = off.min(0), off.max(0)
        print(f"{mode}: axis {args.axis}, {len(t_rel)} commands at {args.rate:g} Hz, {t_rel[-1]:.0f} s")
        print(f"  start position {np.round(start_p, 3).tolist()} m, orientation held at {np.round(start_q, 3).tolist()}")
        print(f"  excursion x {1e3 * ext[0][0]:+.0f}..{1e3 * ext[1][0]:+.0f}, y {1e3 * ext[0][1]:+.0f}..{1e3 * ext[1][1]:+.0f}, "
              f"z {1e3 * ext[0][2]:+.0f}..{1e3 * ext[1][2]:+.0f} mm")
        if not args.yes:
            input("Enter = start (q + Enter or Ctrl+C stops and holds the measured pose) ")
        print("running ...", flush=True)
        t0 = time.monotonic()
        for k in range(len(t_rel)):
            while time.monotonic() - t0 < t_rel[k]:
                time.sleep(0.001)
            if quit_requested():
                raise KeyboardInterrupt
            lp = node.latest()
            if time.time() - lp[0] > 0.5:
                print(f"\n{contract.ARM_POSE} stopped: aborting")
                raise KeyboardInterrupt
            p = start_p + off[k]
            node.send(p, start_q)
            cmds.append((time.time(), *p, *start_q))
        time.sleep(1.0)        # the tail of the response
        print("done")
    except KeyboardInterrupt:
        lp = node.latest()
        if lp is not None and cmds:
            for _ in range(3):  # hold where the arm is
                node.send(np.array(lp[2:5]), np.array(lp[5:9]))
                cmds.append((time.time(), *lp[2:9]))
                time.sleep(0.05)
        print("stopped: holding the measured pose")
    finally:
        with node.lock:
            poses, joints = list(node.poses), list(node.joints)
        rclpy.try_shutdown()           # stop spinning before the node goes (destroying it under spin crashes)
        spin.join(timeout=2.0)
        node.destroy_node()
    if not cmds:
        return
    d = run_dir(args.label or f"{mode}_{args.axis}")
    t_cmd0 = cmds[0][0] - t_rel[0]       # wall time of the trajectory's t = 0
    write_csv(d / "cmd.csv", ["t_send", "x", "y", "z", "qx", "qy", "qz", "qw"], cmds)
    write_csv(d / "pose.csv", ["t_rx", "t_stamp", "x", "y", "z", "qx", "qy", "qz", "qw"], poses)
    write_csv(d / "joints.csv", ["t_rx", *contract.ARM_JOINT_NAMES], joints)
    for s in segments:          # segment times on the wall clock
        for k in [k for k in s if k == "t" or k.startswith("t_")]:
            s[k] += t_cmd0
    meta = {"mode": mode, "args": {k: v for k, v in vars(args).items() if k != "analyze"},
            "start_pos": start_p.tolist(), "start_quat": start_q.tolist(), "workspace": ws, "segments": segments,
            "completed": len(cmds) >= len(t_rel), "git": git_rev()}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"recorded {len(cmds)} commands, {len(poses)} poses -> {d}")
    analyze(d, plot=args.plot)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def git_rev():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=REPO_ROOT).stdout.strip()
    except OSError:
        return None


# --- analysis (no ROS) -----------------------------------------------------------------------------------------------
def load_csv(path):
    return np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)


def cmd_at(tc, pc, t):
    """The command in force at times t (zero-order hold: the controller keeps the last command)."""
    i = np.searchsorted(tc, t, side="right") - 1
    return pc[np.clip(i, 0, len(tc) - 1)]


def interp(t_src, P, t):
    return np.stack([np.interp(t, t_src, P[:, k]) for k in range(P.shape[1])], 1)


def quat_angle_deg(q, q0):
    d = np.abs(q @ q0) / (np.linalg.norm(q, axis=1) * np.linalg.norm(q0))
    return np.degrees(2 * np.arccos(np.clip(d, -1, 1)))


def analyze_steps(segs, tm, pm, start):
    """Per step: progress from where the arm was (p0) towards the commanded target (start + to)."""
    out = []
    for s in segs:
        k = AXES[s["axis"]]
        t0, t1, size = s["t"], s["t_end"], s["size"]
        target = start[k] + s["to"][k]
        before = (tm > t0 - 0.3) & (tm <= t0)
        win = (tm > t0) & (tm <= t1)
        if before.sum() < 2 or win.sum() < 5:
            continue
        p0 = pm[before, k].mean()
        x = (pm[win, k] - p0) * np.sign(size)      # progress towards the target, m
        t = tm[win] - t0
        a = (target - p0) * np.sign(size)          # distance to go (= |size| unless the last step stopped short)
        moved = np.nonzero(x > min(1e-3, 0.2 * a))[0]
        cross = lambda frac: t[np.argmax(x >= frac * a)] if (x >= frac * a).any() else np.nan   # noqa: E731
        outside = np.nonzero(np.abs(x - a) > max(2e-3, 0.02 * a))[0]   # the last sample outside the band
        if not len(outside):
            settle = t[0]
        elif outside[-1] + 1 < len(t):
            settle = t[outside[-1] + 1]
        else:
            settle = np.nan                                              # never settled within the hold
        out.append({"axis": s["axis"], "size_mm": 1e3 * size,
                    "dead_ms": 1e3 * t[moved[0]] if len(moved) else np.nan,
                    "rise_ms": 1e3 * (cross(0.9) - cross(0.1)),
                    "settle_ms": 1e3 * settle,
                    "overshoot_mm": 1e3 * max(0.0, x.max() - a),
                    "ss_err_mm": 1e3 * (a - x[t > t[-1] - 0.5].mean())})
    return out


def fit_sine(t, y, f):
    A = np.stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones_like(t)], 1)
    a, b, _ = np.linalg.lstsq(A, y, rcond=None)[0]
    return np.hypot(a, b), np.arctan2(b, a)


def xcorr_delay(tc, pc, tm, pm, k, t0, t1, max_lag=2.0):
    """Delay (s) that best aligns the measured axis with the command on [t0, t1] (1 ms grid)."""
    g = np.arange(t0, t1, 0.001)
    c = cmd_at(tc, pc, g)[:, k]
    m = np.interp(g, tm, pm[:, k])
    c, m = c - c.mean(), m - m.mean()
    lags = np.arange(0, int(max_lag * 1000))
    n = len(g)
    score = [np.dot(c[:n - L], m[L:]) / max(1, n - L) for L in lags]
    return 1e-3 * lags[int(np.argmax(score))]


def analyze_sine(segs, tc, pc, tm, pm):
    out = []
    for s in segs:
        k, f = AXES[s["axis"]], s["freq"]
        t0, t1 = s["t"], s["t_end"]
        win = (tm >= t0) & (tm <= t1)
        if win.sum() < 10:
            continue
        g = np.arange(t0, t1, 0.002)
        c = cmd_at(tc, pc, g)[:, k]
        Ac, phc = fit_sine(g - s["t_phase0"], c, f)
        Am, phm = fit_sine(tm[win] - s["t_phase0"], pm[win, k], f)
        dphi = (phc - phm) % (2 * np.pi)
        m = np.interp(g, tm, pm[:, k])
        out.append({"axis": s["axis"], "freq_hz": f, "peak_speed_mm_s": 1e3 * 2 * np.pi * f * s["amp"],
                    "delay_phase_ms": 1e3 * dphi / (2 * np.pi * f),
                    "delay_xcorr_ms": 1e3 * xcorr_delay(tc, pc, tm, pm, k, t0, t1, max_lag=min(2.0, 0.9 / f)),
                    "amp_ratio": Am / Ac, "rms_err_mm": 1e3 * np.sqrt(np.mean((m - c) ** 2))})
    return out


def analyze_ramps(segs, tc, pc, tm, pm):
    out = []
    for s in segs:
        k, v = AXES[s["axis"]], s["speed"]
        fr, to = np.array(s["from"]), np.array(s["to"])   # offsets from the start pose
        sgn = np.sign(to[k] - fr[k])
        t0, t1 = s["t"], s["t_end"]
        row = {"axis": s["axis"], "dir": "+" if sgn > 0 else "-", "speed_mm_s": 1e3 * v,
               # shorter than ~1 s: the arm may not reach constant speed (follow/delay underestimated)
               "note": "short" if t1 - t0 < 1.0 else ""}
        mid = (tm >= t0 + 0.5 * (t1 - t0)) & (tm <= t1)       # second half: past the start transient
        if mid.sum() < 3:
            out.append(row)                                   # too short at this speed / pose rate
            continue
        lag = (cmd_at(tc, pc, tm[mid])[:, k] - pm[mid, k]) * sgn
        hold = (tm > t1) & (tm <= s["t_hold_end"])
        end_cmd = cmd_at(tc, pc, np.array([t1]))[0, k]
        row.update(follow_mm=1e3 * np.median(lag), delay_ms=1e3 * np.median(lag) / v,
                   achieved_mm_s=1e3 * np.polyfit(tm[mid], pm[mid, k], 1)[0] * sgn,
                   overshoot_mm=1e3 * max(0.0, ((pm[hold, k] - end_cmd) * sgn).max()) if hold.any() else np.nan)
        out.append(row)
    return out


def fmt_table(rows, cols):
    if not rows:
        return "  (none)"
    head = "  " + "  ".join(f"{c:>{max(len(c), 8)}}" for c in cols)
    lines = [head]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c)
            w = max(len(c), 8)
            cells.append(f"{v:>{w}}" if isinstance(v, str) else f"{v:>{w}.1f}" if v is not None and np.isfinite(v)
                         else f"{'-':>{w}}")
        lines.append("  " + "  ".join(cells))
    return "\n".join(lines)


def analyze(d, plot=False):
    d = Path(d)
    meta = json.loads((d / "meta.json").read_text())
    C, M = load_csv(d / "cmd.csv"), load_csv(d / "pose.csv")
    tc, pc = C[:, 0], C[:, 1:4]
    tm, ts, pm, qm = M[:, 0], M[:, 1], M[:, 2:5], M[:, 5:9]
    keep = (tm >= tc[0] - 1.0) & (tm <= tc[-1] + 1.5)
    tm, ts, pm, qm = tm[keep], ts[keep], pm[keep], qm[keep]
    segs = meta["segments"]
    dt = np.diff(tm)
    summary = {"dir": str(d), "mode": meta["mode"], "completed": meta.get("completed", True),
               "pose_hz": float(1 / np.median(dt)), "pose_dt_p95_ms": float(1e3 * np.percentile(dt, 95)),
               "pose_dt_max_ms": float(1e3 * dt.max()),
               "rx_minus_stamp_ms": {"median": float(1e3 * np.median(tm - ts)), "std": float(1e3 * np.std(tm - ts))}}
    start = np.array(meta["start_pos"])
    # how far the arm strays off the test axis / from the held orientation
    axes_used = {AXES[s["axis"]] for s in segs}
    off_axis = [k for k in range(3) if k not in axes_used]
    summary["off_axis_max_mm"] = float(1e3 * np.abs(pm[:, off_axis] - start[off_axis]).max()) if off_axis else None
    ang = quat_angle_deg(qm, np.array(meta["start_quat"]))
    summary["orientation_err_deg"] = {"median": float(np.median(ang)), "max": float(ang.max())}
    mode = meta["mode"]
    print(f"\n{d.name}: {mode}{'' if summary['completed'] else ' (stopped early)'}")
    print(f"  pose stream {summary['pose_hz']:.1f} Hz, dt p95 {summary['pose_dt_p95_ms']:.0f} ms, "
          f"max {summary['pose_dt_max_ms']:.0f} ms; receive - stamp {summary['rx_minus_stamp_ms']['median']:+.1f} ms "
          f"(std {summary['rx_minus_stamp_ms']['std']:.1f}; includes any NUC clock offset)")
    if summary["off_axis_max_mm"] is not None:
        print(f"  off-axis drift max {summary['off_axis_max_mm']:.1f} mm; orientation error median "
              f"{summary['orientation_err_deg']['median']:.2f} deg, max {summary['orientation_err_deg']['max']:.2f} deg")
    if mode == "steps":
        rows = analyze_steps(segs, tm, pm, start)
        print("  steps (times after the command was sent; settle = within max(2 mm, 2 %)):")
        print(fmt_table(rows, ["axis", "size_mm", "dead_ms", "rise_ms", "settle_ms", "overshoot_mm", "ss_err_mm"]))
    elif mode == "sine":
        rows = analyze_sine(segs, tc, pc, tm, pm)
        print("  sines (delay: measured behind command):")
        print(fmt_table(rows, ["axis", "freq_hz", "peak_speed_mm_s", "delay_phase_ms", "delay_xcorr_ms", "amp_ratio",
                               "rms_err_mm"]))
    else:
        rows = analyze_ramps(segs, tc, pc, tm, pm)
        print("  constant-speed moves (follow = command - measured over the second half of each move):")
        print(fmt_table(rows, ["axis", "dir", "speed_mm_s", "follow_mm", "delay_ms", "achieved_mm_s", "overshoot_mm", "note"]))
    summary["results"] = [{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
                          for r in rows]
    (d / "summary.json").write_text(json.dumps(summary, indent=1))
    if plot:
        save_plot(d, tc, pc, tm, pm, axes_used)
    return summary


def save_plot(d, tc, pc, tm, pm, axes_used):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (no matplotlib in this env: no plot)")
        return
    ks = sorted(axes_used)
    fig, axs = plt.subplots(len(ks), 1, figsize=(14, 3.2 * len(ks)), sharex=True, squeeze=False)
    for a, k in zip(axs[:, 0], ks):
        a.step(tc - tc[0], 1e3 * pc[:, k], where="post", label="command")
        a.plot(tm - tc[0], 1e3 * pm[:, k], label="measured")
        a.set_ylabel(f"{'xyz'[k]} (mm)")
        a.grid(alpha=0.3)
        a.legend(loc="upper right")
    axs[-1, 0].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(d / "response.png", dpi=110)
    print(f"  plot -> {d / 'response.png'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", nargs="?", choices=["steps", "sine", "ramp"])
    ap.add_argument("--analyze", metavar="DIR", help="analyse a recorded run (no ROS, moves nothing)")
    ap.add_argument("--axis", choices=["x", "y", "z", "all"], default="z")
    ap.add_argument("--sizes", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.05], help="steps: m")
    ap.add_argument("--amp", type=float, default=0.03, help="sine: amplitude, m")
    ap.add_argument("--freqs", type=float, nargs="+", default=[0.1, 0.2, 0.5, 1.0], help="sine: Hz")
    ap.add_argument("--cycles", type=float, default=4, help="sine: steady cycles per frequency")
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2], help="ramp: m/s")
    ap.add_argument("--length", type=float, default=0.10, help="ramp: travel, m (centred on the start pose)")
    ap.add_argument("--rate", type=float, default=10.0, help="command rate, Hz (policy.hz = 10)")
    ap.add_argument("--label")
    ap.add_argument("--yes", action="store_true", help="start without asking")
    ap.add_argument("--plot", action="store_true", help="also save response.png (needs matplotlib)")
    args = ap.parse_args()
    if args.analyze:
        analyze(args.analyze, plot=args.plot)
    elif args.mode:
        record(args.mode, args)
    else:
        ap.error("give a mode (steps, sine, ramp) or --analyze DIR")


if __name__ == "__main__":
    main()

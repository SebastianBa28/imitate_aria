"""Record how the live tracker performs (one run = one configuration), and compare runs. Subscribes only.

    cd packages/deploy
    # terminal 1: cameras            ROS_DOMAIN_ID=7 pixi run -e hw python -m deploy.nodes.oak_node
    # terminal 2: tracker, per run   ROS_DOMAIN_ID=7 pixi run -e station python -m deploy.nodes.tracker_node \\
    #                                    --ros-args -p cameras:="[oak]" -p fps:=10      # or "[oak, oak_1]", 30
    # terminal 3: send init, wait until it says "tracking", then record (scene STILL for the jitter numbers):
    ROS_DOMAIN_ID=7 pixi run -e hw python tools/bench_tracker.py --label 1cam_10hz --duration 60
    # after all runs:
    pixi run -e hw python tools/bench_tracker.py --compare ../../raw_data/bench/*

Recorded per run in <repo>/raw_data/bench/<label>_<mon><day>[_N]/:
- metrics.jsonl: tracker_node's per-tick TRACKER_METRICS (frame capture times, compute per camera, new estimate)
  + the receive time;
- points.npz: every OBJECT_POINTS (receive time, stamp, xyz (T,N,3) float32, obj_id);
- gpu.csv: nvidia-smi every 200 ms (utilisation %, memory MiB, power W, SM clock MHz);
- proc.csv: the tracker_node process (CPU % of one core, RSS MiB) every 500 ms;
- summary.json: the numbers printed at the end.

Summary:
- tick rate: frames tracked per camera per second, vs the requested fps (lower = the GPU can't keep up and the
  node skips frames); tick compute p50/p95 per camera; tick duty = time busy / time.
- output rate: OBJECT_POINTS per second (commit-only CoTracker: one per 8 ticks).
- latency: receive time - stamp (stamp = capture of the newest frame used), i.e. capture -> published.
- age @10Hz: the age of the newest cloud a 10 Hz policy would see at each of its ticks (latency + waiting for the
  next cloud): what the policy actually gets.
- valid / two-view / disagree points; jitter = per-slot std of the position over the run, median over the slots
  that were valid in >= 80 % of the clouds (only meaningful with a still scene).
- GPU / process load.
"""
import argparse
import datetime
import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]


def run_dir(label):
    base = REPO_ROOT / "raw_data" / "bench"
    stem = f"{label}_{datetime.date.today().strftime('%b%d').lower()}"
    d, n = base / stem, 1
    while d.exists():
        d, n = base / f"{stem}_{n}", n + 1
    d.mkdir(parents=True)
    return d


class GpuSampler(threading.Thread):
    FIELDS = "utilization.gpu,memory.used,power.draw,clocks.sm"

    def __init__(self, path, period_ms=200):
        super().__init__(daemon=True)
        self.path, self.period_ms = path, period_ms
        self.proc = None

    def run(self):
        self.proc = subprocess.Popen(["nvidia-smi", f"--query-gpu={self.FIELDS}", "--format=csv,noheader,nounits",
                                      f"--loop-ms={self.period_ms}"], stdout=subprocess.PIPE, text=True)
        with open(self.path, "w") as f:
            f.write("t,util_pct,mem_mib,power_w,sm_mhz\n")
            for line in self.proc.stdout:
                f.write(f"{time.time():.3f},{line.strip().replace(' ', '')}\n")
                f.flush()

    def stop(self):
        if self.proc:
            self.proc.terminate()
            self.proc.wait(2)


class ProcSampler(threading.Thread):
    """CPU and RSS of the tracker_node process (found by its command line)."""

    def __init__(self, path, period_s=0.5):
        super().__init__(daemon=True)
        self.path, self.period_s, self.running = path, period_s, True
        self.pid = None

    def find(self):
        import psutil
        for p in psutil.process_iter(["cmdline"]):
            cmd = p.info["cmdline"] or []
            if "deploy.nodes.tracker_node" in cmd and "python" in Path(cmd[0]).name:
                return p
        return None

    def run(self):
        p = self.find()
        if p is None:
            print("tracker_node process not found: no CPU/RSS samples")
            return
        self.pid = p.pid
        p.cpu_percent(None)
        with open(self.path, "w") as f:
            f.write("t,cpu_pct,rss_mib\n")
            while self.running:
                time.sleep(self.period_s)
                try:
                    f.write(f"{time.time():.3f},{p.cpu_percent(None):.1f},{p.memory_info().rss / 2**20:.1f}\n")
                    f.flush()
                except Exception:  # noqa: BLE001  (process ended)
                    return


def record(args):
    import rclpy
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import String

    from deploy.ros_util import points_from_msg, stamp_to_sec
    from kinematics import contract

    root = run_dir(args.label)
    rclpy.init()
    node = rclpy.create_node("bench_tracker")
    lock = threading.Lock()
    metrics, clouds = [], []
    mfile = open(root / "metrics.jsonl", "w")

    def on_metrics(msg):
        m = json.loads(msg.data)
        m["t_rx"] = time.time()
        with lock:
            metrics.append(m)
            mfile.write(json.dumps(m) + "\n")

    def on_points(msg):
        t_rx = time.time()
        xyz, oid = points_from_msg(msg)
        with lock:
            clouds.append((t_rx, stamp_to_sec(msg.header.stamp), xyz.astype(np.float32), oid))

    node.create_subscription(String, contract.TRACKER_METRICS, on_metrics, 100)
    node.create_subscription(PointCloud2, contract.OBJECT_POINTS, on_points, 20)
    gpu, proc = GpuSampler(root / "gpu.csv"), ProcSampler(root / "proc.csv")
    gpu.start()
    proc.start()
    print(f"recording {args.duration:.0f} s into {root} (keep the scene still for the jitter numbers)")
    t_end = time.time() + args.duration
    try:
        while time.time() < t_end and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        print("stopped early")
    gpu.stop()
    proc.running = False
    proc.join(1.0)
    mfile.close()
    node.destroy_node()
    rclpy.try_shutdown()
    if not clouds or not metrics:
        print(f"got {len(metrics)} metrics and {len(clouds)} clouds: is tracker_node tracking (init sent)? "
              "Metrics need the updated tracker_node.")
    if clouds:
        np.savez_compressed(root / "points.npz", t_rx=np.array([c[0] for c in clouds]),
                            stamp=np.array([c[1] for c in clouds]), xyz=np.stack([c[2] for c in clouds]),
                            obj_id=clouds[-1][3])
    s = summarize(root, args.policy_hz)
    (root / "summary.json").write_text(json.dumps(s, indent=1))
    print_table([s])


def pct(a, q):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if len(a) else float("nan")


def read_csv(path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        return np.genfromtxt(path, delimiter=",", names=True)
    except Exception:  # noqa: BLE001
        return None


def summarize(root, policy_hz=10.0):
    root = Path(root)
    s = {"run": root.name}
    ms = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines() if line.strip()] \
        if (root / "metrics.jsonl").exists() else []
    if ms:
        cams = ms[-1]["cameras"]
        span = ms[-1]["t_end"] - ms[0]["t_start"]
        s.update(cameras=cams, fps_requested=ms[-1]["fps"], duration_s=round(span, 1))
        s["tick_hz"] = round((len(ms) - 1) / span, 2) if span > 0 else None
        busy = sum(m["t_end"] - m["t_start"] for m in ms)
        s["tick_duty"] = round(busy / span, 2) if span > 0 else None
        for c in cams:
            comp = [m["compute"][c] * 1e3 for m in ms if c in m["compute"]]
            comp_new = [m["compute"][c] * 1e3 for m in ms if m.get("new", {}).get(c)]
            s[f"compute_ms_{c}"] = {"p50": round(pct(comp, 50), 1), "p95": round(pct(comp, 95), 1),
                                    "window_p50": round(pct(comp_new, 50), 1)}
        spread = [max(m["t_frame"].values()) - min(m["t_frame"].values()) for m in ms if len(m["t_frame"]) > 1]
        if spread:
            s["frame_spread_ms_p95"] = round(pct(spread, 95) * 1e3, 1)
        # capture -> tick start: how stale the frames already are when tracking starts on them
        s["queue_ms_p50"] = round(pct([m["t_start"] - max(m["t_frame"].values()) for m in ms], 50) * 1e3, 1)
        if "dropped" in ms[-1]:          # tracker_node with the tick scheduler
            s["dropped"] = ms[-1]["dropped"] - ms[0]["dropped"]
            s["lag_ms"] = {"p50": round(pct([m["lag"] for m in ms], 50) * 1e3, 0),
                           "max": round(max(m["lag"] for m in ms) * 1e3, 0)}
        pub = [m for m in ms if m.get("published")]
        if pub:
            s["two_view_p50"] = pct([m["two_view"] for m in pub], 50)
            s["disagree_p50"] = pct([m["disagree"] for m in pub], 50)
            s["used_both_frac"] = round(np.mean([len(m["used"]) == len(cams) for m in pub]), 2)
    p = root / "points.npz"
    if p.exists():
        z = np.load(p)
        t_rx, stamp, xyz, oid = z["t_rx"], z["stamp"], z["xyz"], z["obj_id"]
        lat = (t_rx - stamp) * 1e3
        s["out_hz"] = round((len(t_rx) - 1) / (t_rx[-1] - t_rx[0]), 2) if len(t_rx) > 1 else None
        s["latency_ms"] = {"p50": round(pct(lat, 50), 0), "p95": round(pct(lat, 95), 0)}
        if len(t_rx) > 1:
            ticks = np.arange(t_rx[0], t_rx[-1], 1.0 / policy_hz)
            k = np.searchsorted(t_rx, ticks, side="right") - 1
            age = (ticks - stamp[k]) * 1e3
            s[f"age_at_{policy_hz:g}hz_ms"] = {"p50": round(pct(age, 50), 0), "p95": round(pct(age, 95), 0),
                                               "max": round(float(age.max()), 0)}
        valid = np.isfinite(xyz).all(2)
        s["valid_p50"] = {int(k): pct(valid[:, oid == k].sum(1), 50) for k in np.unique(oid)}
        steady = valid.mean(0) >= 0.8
        if steady.any() and len(xyz) > 2:
            sd = np.nanstd(np.where(valid[..., None], xyz, np.nan)[:, steady], axis=0)   # (N_steady, 3)
            jit = np.linalg.norm(sd, axis=1) * 1e3
            s["jitter_mm"] = {"p50": round(pct(jit, 50), 2), "p95": round(pct(jit, 95), 2),
                              "slots": int(steady.sum())}
    g = read_csv(root / "gpu.csv")
    if g is not None and g.size:
        g = np.atleast_1d(g)
        s["gpu"] = {"util_pct_mean": round(float(np.nanmean(g["util_pct"])), 0),
                    "util_pct_p95": round(pct(g["util_pct"], 95), 0),
                    "mem_mib_max": round(float(np.nanmax(g["mem_mib"])), 0),
                    "power_w_mean": round(float(np.nanmean(g["power_w"])), 1)}
    q = read_csv(root / "proc.csv")
    if q is not None and q.size:
        q = np.atleast_1d(q)
        s["proc"] = {"cpu_pct_mean": round(float(np.nanmean(q["cpu_pct"])), 0),
                     "rss_mib_max": round(float(np.nanmax(q["rss_mib"])), 0)}
    return s


ROWS = [
    ("cameras", lambda s: ",".join(s.get("cameras", []))),
    ("fps requested", lambda s: s.get("fps_requested")),
    ("tick Hz (achieved)", lambda s: s.get("tick_hz")),
    ("tick duty", lambda s: s.get("tick_duty")),
    ("compute ms p50/p95 per cam", lambda s: " ".join(f"{v['p50']}/{v['p95']}" for k, v in s.items()
                                                      if k.startswith("compute_ms_"))),
    ("window call ms p50 per cam", lambda s: " ".join(str(v["window_p50"]) for k, v in s.items()
                                                      if k.startswith("compute_ms_"))),
    ("frame queue ms p50", lambda s: s.get("queue_ms_p50")),
    ("ticks dropped", lambda s: s.get("dropped")),
    ("worker lag ms p50/max", lambda s: "{p50:.0f}/{max:.0f}".format(**s["lag_ms"]) if "lag_ms" in s else ""),
    ("output Hz", lambda s: s.get("out_hz")),
    ("latency ms p50/p95", lambda s: "{p50:.0f}/{p95:.0f}".format(**s["latency_ms"]) if "latency_ms" in s else ""),
    ("age @policy ms p50/p95/max", lambda s: next(("{p50:.0f}/{p95:.0f}/{max:.0f}".format(**v)
                                                   for k, v in s.items() if k.startswith("age_at_")), "")),
    ("valid p50 per object", lambda s: " ".join(f"{v:.0f}" for v in s.get("valid_p50", {}).values())),
    ("two-view / disagree p50", lambda s: f"{s.get('two_view_p50', '')} / {s.get('disagree_p50', '')}"),
    ("both cams fused (frac)", lambda s: s.get("used_both_frac")),
    ("jitter mm p50/p95", lambda s: "{p50}/{p95}".format(**s["jitter_mm"]) if "jitter_mm" in s else ""),
    ("GPU util % mean/p95", lambda s: "{util_pct_mean:.0f}/{util_pct_p95:.0f}".format(**s["gpu"]) if "gpu" in s
     else ""),
    ("GPU mem MiB max", lambda s: s.get("gpu", {}).get("mem_mib_max")),
    ("GPU power W mean", lambda s: s.get("gpu", {}).get("power_w_mean")),
    ("tracker CPU % (1 core=100)", lambda s: s.get("proc", {}).get("cpu_pct_mean")),
    ("tracker RSS MiB max", lambda s: s.get("proc", {}).get("rss_mib_max")),
]


def print_table(summaries):
    w0 = max(len(r[0]) for r in ROWS)
    cols = [[str(s["run"])] + [str(f(s)) if f(s) is not None else "" for _, f in ROWS] for s in summaries]
    widths = [max(len(x) for x in c) for c in cols]
    for i, name in enumerate(["run"] + [r[0] for r in ROWS]):
        print(name.ljust(w0) + "  " + "  ".join(c[i].ljust(w) for c, w in zip(cols, widths)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", help="run name, e.g. 2cam_30hz")
    ap.add_argument("--duration", type=float, default=60.0, help="seconds to record")
    ap.add_argument("--policy-hz", type=float, default=10.0, help="rate of the consumer for the age numbers")
    ap.add_argument("--compare", nargs="+", metavar="RUN_DIR", help="summarise saved runs side by side")
    args = ap.parse_args()
    if args.compare:
        print_table([summarize(d, args.policy_hz) for d in sorted(args.compare)])
        return
    if not args.label:
        ap.error("--label is needed to record")
    record(args)


if __name__ == "__main__":
    main()

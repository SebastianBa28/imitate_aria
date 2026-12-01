"""Live object points for the policy: segment once, track online in every camera, lift with depth, fuse.

On `init` (TRACKER_COMMAND, the dashboard's "Track objects"): Grounding DINO + SAM 2 on the latest frame of
every camera (vision.prompts), sample vision.n_points per object inside the masks (each camera its share,
then cross-camera queries where the other camera sees the same point), start one CoTracker3 online per camera.
Then every camera frame (decimated to vision.tracker.fps, 10 = the rate the training data was tracked at) is
tracked, lifted with that camera's depth (calib.json: depth correction, intrinsics, T_base_world @ T_world_cam)
and fused per slot (deploy/vision/*). Publishes OBJECT_POINTS (robot base frame, fixed slots, NaN = not tracked
now) whenever a camera has a new estimate, TRACKER_METRICS with it, and TRACKER_STATE (latched).
`stop` stops tracking. Needs torch (pixi `vision` feature) and a GPU.

    python -m deploy.nodes.tracker_node
"""
import json
import queue
import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import String

from deploy import config as cfg
from deploy.ros_util import LATCHED_QOS, SENSOR_QOS, image_to_numpy, points_msg, stamp_to_sec
from deploy.vision.camera_model import load_cameras
from deploy.vision.stream import StreamingObjectTracker
from imitate_common import contract


class TrackerNode(Node):
    def __init__(self):
        super().__init__("tracker_node")
        conf = cfg.load()
        vc, cc = conf["vision"], conf["cameras"]
        self.names = [c for c in (vc.get("cameras") or contract.CAMERAS)]
        self.cams = load_cameras(cfg.resolve(cc["calibration"]), self.names, (cc["width"], cc["height"]),
                                 vc.get("depth_correction", True), tuple(vc.get("z_range_m", (0.15, 1.5))))
        tc, sc, qc, fc = vc.get("tracker") or {}, vc.get("segment") or {}, vc.get("queries") or {}, vc.get("fusion") or {}
        self.period = 1.0 / float(tc.get("fps", 10))
        self.lost_s = float(vc.get("lost_s", 2.0))
        self.prompts = list(vc["prompts"])
        device = vc.get("device", "cuda")

        import torch  # noqa: F401  (fail here, with a clear message, outside the vision env)
        from deploy.vision.cotracker_stream import CoTrackerStream, load_model
        from deploy.vision.segment import Segmenter

        t0 = time.monotonic()
        segmenter = Segmenter(device, sc.get("dino_model", "IDEA-Research/grounding-dino-base"),
                              sc.get("sam_backend", "transformers"), sc.get("sam_model", "facebook/sam2.1-hiera-large"),
                              sc.get("box_thr", 0.25), sc.get("box_max_area"))
        models = {c: load_model(tc.get("hub_dir", "~/.cache/torch/hub/facebookresearch_co-tracker_main"), device)
                  for c in self.names}
        self.get_logger().info(f"models loaded in {time.monotonic() - t0:.1f} s")
        make = lambda c: CoTrackerStream(models[c], device, tc.get("max_side", 512),  # noqa: E731
                                         tc.get("speculative_every", 0), tc.get("amp", "bf16"))
        self.tracker = StreamingObjectTracker(
            self.cams, segmenter, make, self.prompts, vc["n_points"], qc.get("cross_camera", True),
            qc.get("depth_tol_m", 0.008), qc.get("depth_tol_rel", 0.01), qc.get("mask_dilate_px", 3),
            vc.get("lift_radius_px", 4), fc.get("gate_m", 0.02), fc.get("max_dt_s", 0.1), vc.get("seed", 0))

        self.lock = threading.Lock()
        self.color, self.depth = {c: {} for c in self.names}, {c: {} for c in self.names}   # stamp -> msg
        self.latest = {}              # cam -> (t, color msg, depth msg), newest complete pair
        self.last_done = {c: 0.0 for c in self.names}
        self.commands = queue.Queue()
        self.status, self.message, self.report = "idle", "send init to start tracking", None
        self.last_pub_t, self.last_seen = 0.0, {}

        for c in self.names:
            self.create_subscription(Image, contract.camera_color(c), self.on_image(c, "color"), SENSOR_QOS)
            self.create_subscription(Image, contract.camera_depth(c), self.on_image(c, "depth"), SENSOR_QOS)
        self.create_subscription(String, contract.TRACKER_COMMAND, self.on_command, 10)
        self.points_pub = self.create_publisher(PointCloud2, contract.OBJECT_POINTS, 5)
        self.metrics_pub = self.create_publisher(String, contract.TRACKER_METRICS, 10)
        self.state_pub = self.create_publisher(String, contract.TRACKER_STATE, LATCHED_QOS)
        self.create_timer(1.0, self.publish_state)
        self.publish_state()
        self.running = True
        self.worker = threading.Thread(target=self.work, daemon=True)
        self.worker.start()

    # --- inputs (ROS thread) ----------------------------------------------------------------
    def on_image(self, cam, kind):
        def cb(msg):
            t = stamp_to_sec(msg.header.stamp)
            with self.lock:
                mine, other = (self.color, self.depth) if kind == "color" else (self.depth, self.color)
                mine[cam][t] = msg
                if t in other[cam]:                            # oak_node stamps colour and depth alike
                    c, d = (msg, other[cam][t]) if kind == "color" else (other[cam][t], msg)
                    self.latest[cam] = (t, c, d)
                for buf in (self.color[cam], self.depth[cam]):  # keep the last few unmatched
                    for k in sorted(buf)[:-4]:
                        del buf[k]
        return cb

    def on_command(self, msg):
        cmd = msg.data.strip().lower()
        if cmd in ("init", "stop"):
            self.commands.put(cmd)
        else:
            self.get_logger().warning(f"unknown tracker command {cmd!r}")

    # --- worker thread (all GPU work) -------------------------------------------------------
    def frame(self, cam):
        with self.lock:
            e = self.latest.get(cam)
        if e is None:
            return None
        t, c, d = e
        return t, image_to_numpy(c), image_to_numpy(d)

    def work(self):
        while self.running and rclpy.ok():
            try:
                cmd = self.commands.get_nowait()
            except queue.Empty:
                cmd = None
            if cmd == "init":
                self.do_init()
            elif cmd == "stop":
                self.tracker.stop()
                self.set_status("idle", "stopped")
            if not self.tracker.tracking:
                time.sleep(0.02)
                continue
            did = False
            for c in self.names:
                f = self.frame(c)
                if f is None or f[0] - self.last_done[c] < self.period * 0.9:
                    continue
                self.last_done[c] = f[0]
                t0 = time.perf_counter()
                self.tracker.update(c, f[1], f[2], f[0])
                did = True
                self.publish(time.perf_counter() - t0)
            if not did:
                time.sleep(0.005)

    def do_init(self):
        self.set_status("initializing", "segmenting")
        frames, ts = {}, []
        for c in self.names:
            f = self.frame(c)
            if f is None:
                self.set_status("idle", f"init: no frames from {c} (is oak_node running?)")
                return
            frames[c] = (f[1], f[2])
            ts.append(f[0])
        if max(ts) - min(ts) > 0.1:
            self.get_logger().warning(f"init frames {1e3 * (max(ts) - min(ts)):.0f} ms apart")
        try:
            t0 = time.perf_counter()
            self.report = self.tracker.init(frames)
        except Exception as e:  # noqa: BLE001
            self.set_status("idle", f"init failed: {e}")
            return
        for c in self.names:
            self.last_done[c] = 0.0
        self.last_pub_t, self.last_seen = 0.0, {}
        parts = []
        for k, p in enumerate(self.prompts):
            per = self.report["objects"][k]["per_camera"]
            parts.append(f"{p}: " + ", ".join(f"{c} {v['sampled']}+{v['cross']}" for c, v in per.items()))
        msg = (f"tracking {self.report['filled']} points ({self.report['two_view']} in two views) after "
               f"{time.perf_counter() - t0:.1f} s; " + "; ".join(parts))
        self.get_logger().info(msg)
        self.set_status("tracking", msg)

    def publish(self, latency_s):
        out = self.tracker.output()
        if out is None or out.t <= self.last_pub_t:
            return
        self.last_pub_t = out.t
        stamp = Time(nanoseconds=int(out.t * 1e9)).to_msg()
        self.points_pub.publish(points_msg(stamp, contract.ARM_FRAME, out.xyz, out.obj_id))
        now = time.time()
        lost = []
        for p, n in out.stats["valid"].items():
            if n > 0:
                self.last_seen[p] = now
            elif now - self.last_seen.setdefault(p, now) > self.lost_s:
                lost.append(p)
        if lost and self.status == "tracking":
            self.set_status("lost", f"no tracked points on {', '.join(lost)} for {self.lost_s:.0f} s: send init again")
        elif not lost and self.status == "lost":
            self.set_status("tracking", "points back")
        m = {"t": now, "latency_ms": latency_s * 1e3, "age_ms": (now - out.t) * 1e3,
             "two_view": out.stats["two_view"], "disagree": out.stats["disagree"]}
        for p, n in out.stats["valid"].items():
            m[f"valid.{p.replace(' ', '_')}"] = n
        for c, v in out.stats["vis"].items():
            m[f"vis.{c}"] = v
        self.metrics_pub.publish(String(data=json.dumps(m)))

    # --- state ------------------------------------------------------------------------------
    def set_status(self, status, message):
        self.status, self.message = status, message
        if status in ("idle",) and message:
            self.get_logger().info(message)
        self.publish_state()

    def publish_state(self):
        st = {"status": self.status, "message": self.message, "cameras": self.names, "prompts": self.prompts,
              "report": self.report}
        self.state_pub.publish(String(data=json.dumps(st)))

    def stop(self):
        self.running = False
        self.worker.join(timeout=2.0)


def main():
    rclpy.init()
    node = TrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

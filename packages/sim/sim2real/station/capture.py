"""Snapshots for the sim-to-real tests: both cameras' colour + depth + intrinsics, with the robot state and the
object points at that moment. Read-only (subscribes, never publishes).

    ROS_DOMAIN_ID=7 pixi run --as-is -e hw python $S2R/station/capture.py $REC/captures            # plan-driven
    ROS_DOMAIN_ID=7 pixi run --as-is -e hw python $S2R/station/capture.py $REC/captures --manual   # Enter = one

Plan-driven: a snapshot each time the running plan's policy.capture (on /policy/metrics) turns to a new number k
(the plan sets it 1-2 s into a hold, after the arm has settled) -> captures/<test>_<k:03d>.npz. --manual: on Enter
(perception layouts, no plan) -> captures/manual_<n:03d>.npz. Ctrl-C to stop.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2
from std_msgs.msg import String

from deploy import config as cfg
from kinematics import contract, hand


def _img(msg):
    dt = {"rgb8": (np.uint8, 3), "bgr8": (np.uint8, 3), "16UC1": (np.uint16, 1), "mono16": (np.uint16, 1)}
    t, c = dt[msg.encoding]
    a = np.frombuffer(msg.data, dtype=t).reshape(msg.height, msg.step // np.dtype(t).itemsize)[:, :msg.width * c]
    a = a.reshape(msg.height, msg.width, c) if c > 1 else a.reshape(msg.height, msg.width)
    return a[..., ::-1].copy() if msg.encoding == "bgr8" else a.copy()


def _stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class Capture(Node):
    def __init__(self, out, manual):
        super().__init__("s2r_capture")
        conf = cfg.load()
        self.out, self.manual = Path(out), manual
        self.out.mkdir(parents=True, exist_ok=True)
        self.cams = list((conf.get("cameras") or {}).get("use") or contract.CAMERAS)
        self.latest, self.lock = {}, threading.Lock()
        self.saved, self.n_manual, self.test = set(), 0, (conf.get("policy") or {}).get("s2r", {}).get("test", "plan")
        for cam in self.cams:
            self.create_subscription(Image, contract.camera_color(cam), self._keep(f"{cam}.color"), qos_profile_sensor_data)
            self.create_subscription(Image, contract.camera_depth(cam), self._keep(f"{cam}.depth"), qos_profile_sensor_data)
            self.create_subscription(CameraInfo, contract.camera_info(cam), self._keep(f"{cam}.info"),
                                     QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))   # latched
        self.create_subscription(JointState, contract.HAND_STATE, self._keep("hand"), 10)
        self.create_subscription(PoseStamped, contract.ARM_POSE, self._keep("arm"), 10)
        self.create_subscription(JointState, contract.ARM_JOINT_STATE, self._keep("arm_q"), 10)
        self.create_subscription(PointCloud2, contract.OBJECT_POINTS, self._keep("objects"), 5)
        self.create_subscription(String, contract.POLICY_METRICS, self.on_metrics, 10)
        self.get_logger().info(f"cameras {self.cams} -> {self.out} ({'manual: Enter' if manual else 'plan-driven'})")

    def _keep(self, key):
        def cb(msg):
            with self.lock:
                self.latest[key] = (time.time(), msg)
        return cb

    def on_metrics(self, msg):
        if self.manual:
            return
        d = json.loads(msg.data)
        k = int(d.get("policy.capture", 0) or 0)
        if k > 0 and k not in self.saved and d.get("status") == "running":
            self.saved.add(k)
            self.save(f"{self.test}_{k:03d}", {"capture": k, "tick": d.get("policy.tick"), "seg": d.get("policy.seg"),
                                               "trial": d.get("policy.trial")})

    def save(self, name, meta):
        with self.lock:
            L = dict(self.latest)
        now = time.time()
        out = {"meta": json.dumps({**meta, "wall": now})}
        for cam in self.cams:
            for kind in ("color", "depth"):
                if f"{cam}.{kind}" in L:
                    t, m = L[f"{cam}.{kind}"]
                    out[f"{cam}_{kind}"], out[f"{cam}_{kind}_stamp"], out[f"{cam}_{kind}_age"] = _img(m), _stamp(m), now - t
            if f"{cam}.info" in L:
                m = L[f"{cam}.info"][1]
                out[f"{cam}_K"], out[f"{cam}_D"] = np.array(m.k).reshape(3, 3), np.array(m.d)
                out[f"{cam}_size"] = np.array([m.width, m.height])
        if "hand" in L:
            m = L["hand"][1]
            out["hand_q"] = hand.reorder(m.name, m.position)
            if len(m.effort):
                out["hand_effort"] = hand.reorder(m.name, m.effort)
        if "arm" in L:
            p, q = L["arm"][1].pose.position, L["arm"][1].pose.orientation
            out["arm_pose"] = np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
        if "arm_q" in L:
            m = L["arm_q"][1]
            if all(n in m.name for n in contract.ARM_JOINT_NAMES):
                out["arm_q"] = np.array([m.position[list(m.name).index(n)] for n in contract.ARM_JOINT_NAMES])
        if "objects" in L:
            from sensor_msgs_py import point_cloud2
            m = L["objects"][1]
            pts = point_cloud2.read_points(m, field_names=("x", "y", "z", "obj_id"), skip_nans=False)
            out["obj_xyz"] = np.stack([pts["x"], pts["y"], pts["z"]], 1).astype(float)
            out["obj_id"] = np.asarray(pts["obj_id"])
            out["obj_age"] = now - L["objects"][0]
        missing = [f"{c}_{k}" for c in self.cams for k in ("color", "depth") if f"{c}_{k}" not in out]
        np.savez_compressed(self.out / f"{name}.npz", **out)
        self.get_logger().info(f"saved {name}" + (f" (missing {missing})" if missing else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--manual", action="store_true")
    a = ap.parse_args()
    rclpy.init()
    node = Capture(a.out, a.manual)
    if a.manual:
        def keys():
            while rclpy.ok():
                try:
                    note = input("Enter (optional note first) = snapshot, Ctrl-C = quit: ")
                except EOFError:
                    return
                node.n_manual += 1
                node.save(f"manual_{node.n_manual:03d}", {"note": note})
        threading.Thread(target=keys, daemon=True).start()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())

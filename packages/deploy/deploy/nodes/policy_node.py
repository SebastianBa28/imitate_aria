"""Runs a policy at policy.hz and is the only node that sends policy commands to the robot.

Commands (std_msgs/String on POLICY_COMMAND): start, stop, reset, home, live, preview.
- preview (default at startup): actions are published on /policy/action_* only, the robot does not move.
- live: actions also go to HAND_COMMAND / ARM_POSE_CMD. Mode can only change while idle.
Safety, applied to every action in both modes (so preview shows what live would send):
hand targets clamped to the ROMs and stepped by at most hand.max_step_deg per tick from the last
target; arm targets clipped to arm.workspace and stepped by arm.max_step_m / max_step_deg per tick.
Stale observations (older than *.stale_s; object points: vision.stale_s, when the policy needs them) or a
policy exception stop the run with status "fault".
Live only: an arm command is never more than arm.max_lead_m ahead of the measured pose (a stalled or
lagging arm cannot wind up commands, as in rwr_system's arm init), and start/home refuse when no
arm controller subscribes to ARM_POSE_CMD or the arm reports its pose in a frame other than ARM_FRAME.

Collision check (safety.collision in station.yaml, deploy/safety.py; mode warn by default): the node also needs the
measured arm joints (ARM_JOINT_STATE, /paco/joint_states; missing or stale joints stop the run like a stale pose) and
logs a warning when a command would make the robot hit itself or is out of reach (at most once a second per message).

Publishes POLICY_STATE (latched JSON) and POLICY_METRICS (JSON per tick):
latency_ms, loop_hz, obs_age_ms.{hand,arm,arm_joints,<camera>,objects}, hand_clip_deg, arm_clip_mm, guard (what the
collision guard clipped, "" = nothing), policy.<info keys>.

    python -m deploy.nodes.policy_node
"""
import importlib
import json
import time
from dataclasses import replace

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2
from std_msgs.msg import String

from deploy import config as cfg
from deploy.policies.base import CameraFrame, ObjectPoints, Observation
from deploy.safety import ActionFilter
from deploy.ros_util import (LATCHED_QOS, LATEST_QOS, SENSOR_QOS, image_to_numpy, joint_state_msg, points_from_msg,
                             points_msg, pose_from_msg, pose_msg, stamp_to_sec)
from imitate_common import contract, hand


def load_policy(conf):
    module, cls = conf["policy"]["plugin"].split(":")
    return getattr(importlib.import_module(module), cls)(conf["policy"].get("checkpoint"), conf)


class PolicyNode(Node):
    def __init__(self):
        super().__init__("policy_node")
        self.conf = cfg.load()
        pc, ac = self.conf["policy"], self.conf["arm"]
        self.policy = load_policy(self.conf)
        self.uses_arm = bool(pc.get("uses_arm", True))
        self.filter = ActionFilter(self.conf)   # clamps, step limits, max lead (shared with the simulator)
        self.home = None if ac.get("home") is None else np.asarray(ac["home"], dtype=np.float64)
        self.hand_stale, self.arm_stale = pc["stale_s"], ac["stale_s"]
        self.arm_frame = None

        self.status, self.mode, self.message, self.steps = "idle", "preview", "", 0
        self.hand_q = self.arm = None
        self.t_hand = self.t_arm = None
        self.arm_q, self.t_arm_q = None, None
        self._warned = {}
        self.needs_arm_q = self.filter.guard is not None and self.uses_arm
        self.cams = {cam: CameraFrame() for cam in contract.CAMERAS} if self.policy.needs_images else {}
        self.needs_objects = bool(getattr(self.policy, "needs_object_points", False))
        self.objects, self.t_objects = None, None
        self.obj_stale = float((self.conf.get("vision") or {}).get("stale_s", 2.0))
        self.last_tick = None

        # state topics: only the newest message matters. A deeper queue makes a node that falls behind (rclpy
        # dispatches slowly; the hand alone is 100 Hz) work through a backlog of old states (seen in the sim: every
        # observation 100 ms old, the stale check faulted)
        self.create_subscription(JointState, contract.HAND_STATE, self.on_hand, LATEST_QOS)
        self.create_subscription(PoseStamped, contract.ARM_POSE, self.on_arm, LATEST_QOS)
        if self.needs_arm_q:
            self.create_subscription(JointState, contract.ARM_JOINT_STATE, self.on_arm_joints, LATEST_QOS)
        if self.policy.needs_images:
            for cam, frame in self.cams.items():
                self.create_subscription(Image, contract.camera_color(cam), self.on_color(frame), SENSOR_QOS)
                self.create_subscription(Image, contract.camera_depth(cam), self.on_depth(frame), SENSOR_QOS)
                self.create_subscription(CameraInfo, contract.camera_info(cam), self.on_info(frame), LATCHED_QOS)
        if self.needs_objects:
            self.create_subscription(PointCloud2, contract.OBJECT_POINTS, self.on_objects, 5)
        self.create_subscription(String, contract.POLICY_COMMAND, self.on_command, 10)
        self.create_subscription(String, contract.POLICY_CHUNK, self.on_chunk, 10)
        self.action_hand_pub = self.create_publisher(JointState, contract.POLICY_ACTION_HAND, 10)
        self.action_arm_pub = self.create_publisher(PoseStamped, contract.POLICY_ACTION_ARM, 10)
        self.keypoints_pub = self.create_publisher(PointCloud2, contract.POLICY_KEYPOINTS, 5)
        self.hand_cmd_pub = self.create_publisher(JointState, contract.HAND_COMMAND, 10)
        self.arm_cmd_pub = self.create_publisher(PoseStamped, contract.ARM_POSE_CMD, 10)
        self.metrics_pub = self.create_publisher(String, contract.POLICY_METRICS, 10)
        self.state_pub = self.create_publisher(String, contract.POLICY_STATE, LATCHED_QOS)
        self.create_timer(1.0 / pc["hz"], self.tick)
        self.create_timer(1.0, self.publish_state)
        self.publish_state()
        self.get_logger().info(f"policy {pc['plugin']} at {pc['hz']} Hz, mode preview"
                               + (f", checkpoint {pc['checkpoint']}" if pc.get("checkpoint") else ""))

    # --- inputs ---------------------------------------------------------------------------
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_hand(self, msg):
        self.hand_q, self.t_hand = hand.reorder(msg.name, msg.position), self.now()

    def on_arm(self, msg):
        self.arm, self.t_arm = pose_from_msg(msg), self.now()
        self.arm_frame = msg.header.frame_id

    def on_arm_joints(self, msg):
        index = {n: i for i, n in enumerate(msg.name)}   # match by name: other joint_states topics use other orders
        if all(n in index for n in contract.ARM_JOINT_NAMES):
            self.arm_q = np.array([msg.position[index[n]] for n in contract.ARM_JOINT_NAMES])
            self.t_arm_q = self.now()

    def on_color(self, frame):
        def cb(msg):
            frame.color, frame.t = image_to_numpy(msg), self.now()
        return cb

    def on_depth(self, frame):
        def cb(msg):
            frame.depth = image_to_numpy(msg)
        return cb

    def on_info(self, frame):
        def cb(msg):
            frame.k = np.array(msg.k).reshape(3, 3)
        return cb

    def on_objects(self, msg):
        xyz, obj_id = points_from_msg(msg)
        t = stamp_to_sec(msg.header.stamp)             # capture time of the newest camera frame used
        self.objects, self.t_objects = ObjectPoints(xyz=xyz, obj_id=obj_id, t=t), t

    def age(self, t):
        return None if t is None else self.now() - t

    def stale_reason(self):
        a = self.age(self.t_hand)
        if a is None or a > self.hand_stale:
            return "hand state missing or stale"
        if np.isnan(self.hand_q).any():
            return "hand state has unknown joints"
        if self.uses_arm:
            a = self.age(self.t_arm)
            if a is None or a > self.arm_stale:
                return "arm pose missing or stale"
            if self.arm_frame != contract.ARM_FRAME:
                return f"arm pose is in frame {self.arm_frame!r}, commands use {contract.ARM_FRAME!r}"
        if self.needs_arm_q:
            a = self.age(self.t_arm_q)
            if a is None or a > self.arm_stale:
                return f"arm joints ({contract.ARM_JOINT_STATE}) missing or stale: the collision guard needs them"
        if self.needs_objects:
            a = self.age(self.t_objects)
            if a is None or a > self.obj_stale:
                return "object points missing or stale (is tracker_node tracking?)"
        return None

    def arm_controller_reason(self):
        """Live only: someone other than the dashboard station must listen to arm commands."""
        if self.mode != "live" or not self.uses_arm:
            return None
        listeners = [i for i in self.get_subscriptions_info_by_topic(contract.ARM_POSE_CMD) if i.node_name != "station"]
        if not listeners:
            return f"no arm controller subscribed to {contract.ARM_POSE_CMD} (is the Franka controller running?)"
        return None

    def observation(self):
        return Observation(t=self.now(), hand_q=self.hand_q.copy(),
                           arm_pos=self.arm[0].copy() if self.uses_arm else None,
                           arm_quat=self.arm[1].copy() if self.uses_arm else None,
                           cameras={cam: replace(f) for cam, f in self.cams.items()},
                           objects=self.objects)

    # --- commands -------------------------------------------------------------------------
    def on_command(self, msg):
        cmd = msg.data.strip().lower()
        ok, why = self.run_command(cmd)
        self.message = f"{cmd}: {'ok' if ok else why}"
        if ok:  # rclpy forbids one call site logging at two severities
            self.get_logger().info(self.message)
        else:
            self.get_logger().warning(self.message)
        self.publish_state()

    def on_chunk(self, msg):
        """POLICY_CHUNK: new chunk settings for a policy that has set_chunk (palm_track.py), only while idle."""
        if not hasattr(self.policy, "set_chunk"):
            self.message = f"chunk: {type(self.policy).__name__} has no chunk settings"
        elif self.status != "idle":
            self.message = "chunk: stop first: chunk settings only change while idle"
        else:
            try:
                self.message = f"chunk: {self.policy.set_chunk(json.loads(msg.data))}"
            except (ValueError, TypeError) as e:
                self.message = f"chunk: {e}"
        self.get_logger().info(self.message)
        self.publish_state()

    def run_command(self, cmd):
        if cmd == "stop":
            self.status = "idle"
            return True, ""
        if cmd == "reset":
            self.status, self.steps = "idle", 0
            return True, ""
        if cmd in ("live", "preview"):
            if self.status != "idle":
                return False, "stop first: mode only changes while idle"
            self.mode = cmd
            return True, ""
        if cmd in ("start", "home"):
            if self.status not in ("idle", "fault"):
                return False, f"already {self.status}"
            reason = self.stale_reason() or self.arm_controller_reason()
            if reason:
                return False, reason
            self.filter.reset(self.hand_q, self.arm if self.uses_arm else None)
            if cmd == "start":
                try:
                    self.policy.reset(self.observation())
                except Exception as e:
                    return False, f"policy reset failed: {e}"
                self.steps = 0
            self.status = "running" if cmd == "start" else "homing"
            return True, ""
        return False, "unknown command"

    def log_warnings(self, warnings):
        """Each distinct warning at most once a second (the kind before the colon counts as the message)."""
        now = time.monotonic()
        for w in warnings:
            key = w.split(":")[0].split("(")[0].strip()
            if now - self._warned.get(key, -1e9) >= 1.0:
                self._warned[key] = now
                self.get_logger().warning(w)

    def fault(self, why):
        self.status, self.message = "fault", why
        self.get_logger().error(why)
        self.publish_state()

    # --- loop -----------------------------------------------------------------------------
    def tick(self):
        now = time.perf_counter()
        loop_hz = None if self.last_tick is None else 1.0 / max(now - self.last_tick, 1e-6)
        self.last_tick = now
        if self.status not in ("running", "homing"):
            return
        reason = self.stale_reason()
        if reason:
            return self.fault(reason)

        info, latency_ms = {}, 0.0
        if self.status == "running":
            t0 = time.perf_counter()
            try:
                action = self.policy.act(self.observation())
            except Exception as e:
                return self.fault(f"policy error: {e!r}")
            latency_ms = (time.perf_counter() - t0) * 1e3
            hand_t, arm_t = action.hand_q, (None if action.arm_pos is None else (action.arm_pos, action.arm_quat))
            if action.keypoints is not None:
                kp = np.asarray(action.keypoints, dtype=np.float64)
                self.keypoints_pub.publish(points_msg(self.get_clock().now().to_msg(), contract.ARM_FRAME, kp,
                                                      np.arange(len(kp))))
            info = {f"policy.{k}": float(v) for k, v in action.info.items()}
            self.steps += 1
        else:  # homing
            hand_t = hand.NEUTRAL_RAD
            arm_t = None if self.home is None or not self.uses_arm else (self.home[:3], self.home[3:])

        last_hand, last_arm, hand_clip, arm_clip = self.filter.apply(
            hand_t, arm_t, self.mode == "live", self.arm, arm_q=self.arm_q, hand_q=self.hand_q)
        self.log_warnings(self.filter.warnings)

        stamp = self.get_clock().now().to_msg()
        hand_msg = joint_state_msg(stamp, hand.JOINT_NAMES, last_hand)
        self.action_hand_pub.publish(hand_msg)
        if self.mode == "live":
            self.hand_cmd_pub.publish(hand_msg)
        if last_arm is not None:
            arm_msg = pose_msg(stamp, contract.ARM_FRAME, *last_arm)
            self.action_arm_pub.publish(arm_msg)
            if self.mode == "live":
                self.arm_cmd_pub.publish(arm_msg)

        if self.status == "homing":
            done_hand = np.max(np.abs(self.hand_q - hand.NEUTRAL_RAD)) < np.deg2rad(2)
            done_arm = arm_t is None or np.linalg.norm(self.arm[0] - arm_t[0]) < 0.005
            if self.mode == "preview" or (done_hand and done_arm):
                self.status, self.message = "idle", "home: reached" if self.mode == "live" else "home: preview only"
                self.publish_state()

        ages = {"hand": self.age(self.t_hand), "arm": self.age(self.t_arm),
                **({"arm_joints": self.age(self.t_arm_q)} if self.needs_arm_q else {}),
                **{cam: self.age(f.t) for cam, f in self.cams.items()},
                **({"objects": self.age(self.t_objects)} if self.needs_objects else {})}
        metrics = {"t": self.now(), "status": self.status, "latency_ms": latency_ms, "loop_hz": loop_hz,
                   "obs_age_ms": {k: None if v is None else v * 1e3 for k, v in ages.items()},
                   "hand_clip_deg": hand_clip, "arm_clip_mm": arm_clip, "guard": self.filter.guard_reason,
                   "warnings": self.filter.warnings, **info}
        self.metrics_pub.publish(String(data=json.dumps(metrics)))

    def publish_state(self):
        state = {"status": self.status, "mode": self.mode, "message": self.message, "steps": self.steps,
                 "plugin": self.conf["policy"]["plugin"], "uses_arm": self.uses_arm,
                 "home_configured": self.home is not None}
        if hasattr(self.policy, "chunk_settings"):
            state["chunk"] = self.policy.chunk_settings()
        self.state_pub.publish(String(data=json.dumps(state)))


def main():
    rclpy.init()
    node = PolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

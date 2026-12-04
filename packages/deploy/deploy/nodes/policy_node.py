"""Runs a policy at policy.hz and is the only node that sends policy commands to the robot.

Commands (std_msgs/String on POLICY_COMMAND): start, stop, reset, home. While running, every action goes to
HAND_COMMAND / ARM_POSE_CMD (there is no preview mode: start moves the robot).
Safety, applied to every action: hand targets clamped to the ROMs and stepped by at most hand.max_step_deg per
tick from the last target; arm targets clipped to arm.workspace, stepped by arm.max_step_m / max_step_deg per
tick, and never more than arm.max_lead_m ahead of the measured pose (a stalled or lagging arm cannot wind up
commands, as in rwr_system's arm init). Start/home refuse when no arm controller subscribes to ARM_POSE_CMD or
the arm reports its pose in a frame other than ARM_FRAME. Stale observations (older than *.stale_s; object
points: vision.stale_s, when the policy needs them) or a policy exception stop the run with status "fault".

    python -m deploy.nodes.policy_node
"""
import importlib

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import String

from deploy import config as cfg
from deploy.policies.base import ObjectPoints, Observation
from deploy.ros_util import joint_state_msg, points_from_msg, pose_from_msg, pose_msg, stamp_to_sec
from imitate_common import contract, hand
from imitate_common.transforms import quat_normalize, step_pose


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
        hs = self.conf["hand"].get("max_step_deg")
        self.hand_step = None if hs is None else np.deg2rad(hs)  # None: no per-tick limit
        self.arm_step_m, self.arm_step_rad = ac["max_step_m"], np.deg2rad(ac["max_step_deg"])
        ws = ac["workspace"]
        self.ws_lo = np.array([ws["x"][0], ws["y"][0], ws["z"][0]])
        self.ws_hi = np.array([ws["x"][1], ws["y"][1], ws["z"][1]])
        self.home = None if ac.get("home") is None else np.asarray(ac["home"], dtype=np.float64)
        self.hand_stale, self.arm_stale = pc["stale_s"], ac["stale_s"]
        self.arm_max_lead = ac.get("max_lead_m", 0.02)
        self.arm_frame = None

        self.status = "idle"
        self.hand_q = self.arm = None
        self.t_hand = self.t_arm = None
        self.needs_objects = bool(getattr(self.policy, "needs_object_points", False))
        self.objects, self.t_objects = None, None
        self.obj_stale = float((self.conf.get("vision") or {}).get("stale_s", 2.0))
        self.last_hand = self.last_arm = None

        self.create_subscription(JointState, contract.HAND_STATE, self.on_hand, 10)
        self.create_subscription(PoseStamped, contract.ARM_POSE, self.on_arm, 10)
        if self.needs_objects:
            self.create_subscription(PointCloud2, contract.OBJECT_POINTS, self.on_objects, 5)
        self.create_subscription(String, contract.POLICY_COMMAND, self.on_command, 10)
        self.hand_cmd_pub = self.create_publisher(JointState, contract.HAND_COMMAND, 10)
        self.arm_cmd_pub = self.create_publisher(PoseStamped, contract.ARM_POSE_CMD, 10)
        self.create_timer(1.0 / pc["hz"], self.tick)
        self.get_logger().info(f"policy {pc['plugin']} at {pc['hz']} Hz, idle")

    # --- inputs ---------------------------------------------------------------------------
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_hand(self, msg):
        self.hand_q, self.t_hand = hand.reorder(msg.name, msg.position), self.now()

    def on_arm(self, msg):
        self.arm, self.t_arm = pose_from_msg(msg), self.now()
        self.arm_frame = msg.header.frame_id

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
        if self.needs_objects:
            a = self.age(self.t_objects)
            if a is None or a > self.obj_stale:
                return "object points missing or stale (is tracker_node tracking?)"
        return None

    def arm_controller_reason(self):
        """Someone must listen to arm commands before the arm is driven."""
        if not self.uses_arm:
            return None
        if not self.get_subscriptions_info_by_topic(contract.ARM_POSE_CMD):
            return f"no arm controller subscribed to {contract.ARM_POSE_CMD} (is the Franka controller running?)"
        return None

    def observation(self):
        return Observation(t=self.now(), hand_q=self.hand_q.copy(),
                           arm_pos=self.arm[0].copy() if self.uses_arm else None,
                           arm_quat=self.arm[1].copy() if self.uses_arm else None,
                           objects=self.objects)

    # --- commands -------------------------------------------------------------------------
    def on_command(self, msg):
        cmd = msg.data.strip().lower()
        ok, why = self.run_command(cmd)
        if ok:  # rclpy forbids one call site logging at two severities
            self.get_logger().info(f"{cmd}: ok, status {self.status}")
        else:
            self.get_logger().warning(f"{cmd}: {why}")

    def run_command(self, cmd):
        if cmd in ("stop", "reset"):
            self.status = "idle"
            return True, ""
        if cmd in ("start", "home"):
            if self.status not in ("idle", "fault"):
                return False, f"already {self.status}"
            reason = self.stale_reason() or self.arm_controller_reason()
            if reason:
                return False, reason
            self.last_hand = self.hand_q.copy()
            self.last_arm = (self.arm[0].copy(), self.arm[1].copy()) if self.uses_arm else None
            if cmd == "start":
                try:
                    self.policy.reset(self.observation())
                except Exception as e:
                    return False, f"policy reset failed: {e}"
            self.status = "running" if cmd == "start" else "homing"
            return True, ""
        return False, "unknown command"

    def fault(self, why):
        self.status = "fault"
        self.get_logger().error(why)

    # --- loop -----------------------------------------------------------------------------
    def tick(self):
        if self.status not in ("running", "homing"):
            return
        reason = self.stale_reason()
        if reason:
            return self.fault(reason)

        if self.status == "running":
            try:
                action = self.policy.act(self.observation())
            except Exception as e:
                return self.fault(f"policy error: {e!r}")
            hand_t, arm_t = action.hand_q, (None if action.arm_pos is None else (action.arm_pos, action.arm_quat))
        else:  # homing
            hand_t = hand.NEUTRAL_RAD
            arm_t = None if self.home is None or not self.uses_arm else (self.home[:3], self.home[3:])

        if hand_t is not None:
            raw = np.asarray(hand_t, dtype=np.float64)
            self.last_hand = hand.step_limit(self.last_hand, hand.clamp_rad(raw), self.hand_step)
        if arm_t is not None and self.last_arm is not None:
            target = np.clip(np.asarray(arm_t[0], dtype=np.float64), self.ws_lo, self.ws_hi)
            pos, quat = step_pose(*self.last_arm, target, quat_normalize(arm_t[1]), self.arm_step_m, self.arm_step_rad)
            lead = pos - self.arm[0]   # no wind-up: stay within max_lead of where the arm actually is
            dist = float(np.linalg.norm(lead))
            if dist > self.arm_max_lead:
                pos = self.arm[0] + lead * (self.arm_max_lead / dist)
            self.last_arm = (pos, quat)

        stamp = self.get_clock().now().to_msg()
        self.hand_cmd_pub.publish(joint_state_msg(stamp, hand.JOINT_NAMES, self.last_hand))
        if self.last_arm is not None:
            self.arm_cmd_pub.publish(pose_msg(stamp, contract.ARM_FRAME, *self.last_arm))

        if self.status == "homing":
            done_hand = np.max(np.abs(self.hand_q - hand.NEUTRAL_RAD)) < np.deg2rad(2)
            done_arm = arm_t is None or np.linalg.norm(self.arm[0] - arm_t[0]) < 0.005
            if done_hand and done_arm:
                self.status = "idle"
                self.get_logger().info("home: reached")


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

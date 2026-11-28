"""Publishes the right hand's 21 Aria landmarks (contract.ARIA_HAND_RIGHT) for teleop.

    python -m deploy.nodes.aria_node --ros-args -p source:=udp    # from packages/data/aria_stream.py (real glasses)
    python -m deploy.nodes.aria_node --ros-args -p source:=mock   # synthetic hand opening and closing

source:=udp: the Aria SDK lives in the uv env (packages/data), not in this pixi env, so the glasses are read by
aria_stream.py, which sends one JSON datagram per hand-tracking result to 127.0.0.1:aria.udp_port:
    {"t": <device time s>, "right": [[x, y, z] * 21] | null, "confidence": <float> | null,
     "T_odom_device": [16, row-major] | null, ...}
Landmarks in metres in the glasses' device frame; with T_odom_device they are published in the odometry frame
(contract.ARIA_ODOM_FRAME), else in the device frame (ARIA_FRAME). Each datagram becomes one message, stamped on
arrival.

source:=mock: an ORCA-shaped hand 1.15x the ORCA's size (imitate_common.retarget.landmarks_from_orca), in the
odometry frame, curling and spreading its fingers while its wrist moves on a slow 5 cm circle (so arm teleop has
something to follow), at aria.mock_hz. Every 8 s it "loses tracking" for 1 s, to exercise the hold.
"""
import json
import socket
import threading

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray
from rclpy.node import Node

from deploy import config as cfg
from imitate_common import contract, hand
from imitate_common.retarget import landmarks_from_orca

MOCK_SCALE = 1.15
MOCK_PERIOD_S, MOCK_GAP_EVERY_S, MOCK_GAP_S = 4.0, 8.0, 1.0
MOCK_CIRCLE_M, MOCK_CIRCLE_S = 0.05, 12.0     # wrist path radius and period (odometry frame, horizontal)


def landmarks_msg(stamp, landmarks, frame=contract.ARIA_FRAME):
    msg = PoseArray()
    msg.header.stamp = stamp
    msg.header.frame_id = frame
    if landmarks is not None:
        for x, y, z in landmarks:
            p = Pose()
            p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
            p.orientation.w = 1.0
            msg.poses.append(p)
    return msg


def parse_datagram(data):
    """JSON datagram from aria_stream.py -> (landmarks (21, 3) or None if the hand is not tracked, frame).
    With a head pose (T_odom_device) the landmarks come back in the odometry frame. Raises ValueError."""
    d = json.loads(data)
    right = d.get("right")
    if right is None:
        return None, contract.ARIA_FRAME
    lm = np.asarray(right, dtype=np.float64)
    if lm.shape != (21, 3):
        raise ValueError(f"expected 21x3 landmarks, got {lm.shape}")
    T = d.get("T_odom_device")
    if T is None:
        return lm, contract.ARIA_FRAME
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    return lm @ T[:3, :3].T + T[:3, 3], contract.ARIA_ODOM_FRAME


def mock_palm_pose(t, T0):
    """T_odom_palm of the mock hand at time t: T0 moved on a horizontal circle (starts at T0, Z up)."""
    a = 2 * np.pi * t / MOCK_CIRCLE_S
    T = T0.copy()
    T[:3, 3] += MOCK_CIRCLE_M * np.array([np.cos(a) - 1, np.sin(a), 0.0])
    return T


def mock_landmarks(t, T_dev_palm):
    """Synthetic right hand at time t (s), or None during the simulated tracking gaps."""
    if t % MOCK_GAP_EVERY_S > MOCK_GAP_EVERY_S - MOCK_GAP_S:
        return None
    a = 0.5 * (1 - np.cos(2 * np.pi * t / MOCK_PERIOD_S))           # 0 open .. 1 curled
    q = hand.NEUTRAL_RAD.copy()
    q[0] = 0.0
    lo, hi = hand.LOWER_RAD, hand.UPPER_RAD
    for i, name in enumerate(hand.JOINT_NAMES):
        if name.endswith(("_mcp", "_pip", "_dip")):
            q[i] = lo[i] + (0.15 + 0.6 * a) * (hi[i] - lo[i])
        elif name.endswith("_abd") and not name.startswith("thumb"):
            q[i] = 0.5 * (lo[i] + hi[i]) + 0.3 * (hi[i] - lo[i]) * (0.5 - a)   # spread when open
    return landmarks_from_orca(q, scale=MOCK_SCALE, T_ref_palm=T_dev_palm)


class AriaNode(Node):
    def __init__(self):
        super().__init__("aria_node")
        conf = cfg.load()["aria"]
        self.source = self.declare_parameter("source", "udp").value
        self.pub = self.create_publisher(PoseArray, contract.ARIA_HAND_RIGHT, 10)
        if self.source == "mock":
            # odometry frame (Z up): hand ~1.2 m up, fingers pointing along +x
            T = np.eye(4)
            T[:3, :3] = np.array([[0.0, 0, 1], [0, -1, 0], [1, 0, 0]])   # palm axes: fingers (z) -> +x, palm (y) -> -y
            T[:3, 3] = [0.4, 0.0, 1.2]
            self.T_odom_palm0 = T
            self.t0 = self.get_clock().now().nanoseconds * 1e-9
            self.create_timer(1.0 / conf["mock_hz"], self.mock_tick)
            self.get_logger().info(f"mock hand at {conf['mock_hz']} Hz on {contract.ARIA_HAND_RIGHT}")
        elif self.source == "udp":
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.bind(("127.0.0.1", conf["udp_port"]))
            self.sock.settimeout(0.5)
            self.running = True
            threading.Thread(target=self.receive, daemon=True).start()
            self.get_logger().info(f"waiting for aria_stream.py on udp 127.0.0.1:{conf['udp_port']}")
        else:
            raise ValueError(f"source must be mock or udp, got {self.source!r}")

    def mock_tick(self):
        t = self.get_clock().now().nanoseconds * 1e-9 - self.t0
        lm = mock_landmarks(t, mock_palm_pose(t, self.T_odom_palm0))
        self.pub.publish(landmarks_msg(self.get_clock().now().to_msg(), lm, contract.ARIA_ODOM_FRAME))

    def receive(self):
        first = True
        while self.running and rclpy.ok():
            try:
                data, _ = self.sock.recvfrom(65536)
            except socket.timeout:
                continue
            except OSError:
                return   # socket closed on shutdown
            try:
                lm, frame = parse_datagram(data)
            except (ValueError, json.JSONDecodeError) as e:
                self.get_logger().warning(f"bad datagram: {e}", throttle_duration_sec=2.0)
                continue
            if first:
                self.get_logger().info("receiving hand tracking from the glasses")
                first = False
            if lm is not None and frame != contract.ARIA_ODOM_FRAME:
                self.get_logger().warning("no head pose (VIO) with the landmarks: fingers only, the arm cannot follow",
                                          throttle_duration_sec=5.0)
            self.pub.publish(landmarks_msg(self.get_clock().now().to_msg(), lm, frame))

    def destroy_node(self):
        if self.source == "udp":
            self.running = False
            self.sock.close()
        super().destroy_node()


def main():
    rclpy.init()
    node = AriaNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

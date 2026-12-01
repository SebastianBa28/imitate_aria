"""The station's OAK-D Pro cameras (contract.CAMERAS), all opened by this one process.

One process for all of them because an OAK that one process has opened disappears from depthai's list of
available devices: separate nodes could not apply the naming rule (n-th name = n-th OAK in MxId order,
deploy.hw.oak.assign) without racing each other. Per camera <cam>, publishes colour (rgb8), depth aligned to
the colour (16UC1, mm) and the colour CameraInfo on contract.camera_*(<cam>), at cameras.width x height
(station.yaml). Stamps are the capture time. If any camera fails to open, the node stops.

    python -m deploy.nodes.oak_node
"""
import signal
import threading
import time

import cv2
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image

from deploy import config as cfg
from deploy.hw.oak import OakCamera, assign, check_size, connected_mxids
from deploy.ros_util import LATCHED_QOS, SENSOR_QOS, camera_info_msg, image_msg
from imitate_common import contract


class OakNode(Node):
    def __init__(self):
        super().__init__("oak_node")
        conf = cfg.load()["cameras"]
        w, h, fps = conf["width"], conf["height"], conf["fps"]
        check_size(w, h)
        mxids = assign(contract.CAMERAS, conf.get("mxid"), connected_mxids())
        self.wall_minus_mono = time.time() - time.monotonic()   # depthai timestamps are host steady_clock
        self.cams, self.threads, self.running = {}, [], True
        try:
            for name in contract.CAMERAS:
                self.cams[name] = OakCamera(mxids[name], w, h, fps, conf.get("ir_projector_ma", 0))
        except Exception:
            self.stop()
            raise
        for name, cam in self.cams.items():
            frame = f"{name}_color_optical_frame"
            color_pub = self.create_publisher(Image, contract.camera_color(name), SENSOR_QOS)
            depth_pub = self.create_publisher(Image, contract.camera_depth(name), SENSOR_QOS)
            info_pub = self.create_publisher(CameraInfo, contract.camera_info(name), LATCHED_QOS)
            K = cam.K
            info_pub.publish(camera_info_msg(self.get_clock().now().to_msg(), frame, w, h, K[0][0], K[1][1],
                                             K[0][2], K[1][2], cam.coeffs, model="rational_polynomial"))
            if cam.usb not in ("SUPER", "SUPER_PLUS"):
                self.get_logger().warn(f"{name} on USB {cam.usb}: use a USB 3 port/cable, or frames will drop")
            self.get_logger().info(f"{name}: {cam.product} {cam.mxid}, colour {w}x{h} @ {fps} fps, depth aligned "
                                   f"to colour, USB {cam.usb}, lens {cam.lens}")
            t = threading.Thread(target=self.loop, args=(name, cam, frame, color_pub, depth_pub), daemon=True)
            t.start()
            self.threads.append(t)

    def loop(self, name, cam, frame, color_pub, depth_pub):
        last = time.monotonic()
        while self.running and rclpy.ok():
            try:
                group = cam.queue.tryGet()
            except RuntimeError as e:   # device gone (unplugged, or closing)
                if self.running:
                    self.get_logger().error(f"{name} stopped delivering: {e}")
                return
            if group is None:
                if time.monotonic() - last > 2.0:
                    self.get_logger().warn(f"no frames from {name} for 2 s", throttle_duration_sec=2.0)
                time.sleep(0.002)
                continue
            last = time.monotonic()
            c, d = group["rgb"], group["depth"]
            t = c.getTimestamp().total_seconds() + self.wall_minus_mono
            stamp = Time(nanoseconds=int(t * 1e9)).to_msg()
            rgb = cv2.cvtColor(c.getCvFrame(), cv2.COLOR_BGR2RGB)
            color_pub.publish(image_msg(stamp, frame, rgb, "rgb8"))
            depth_pub.publish(image_msg(stamp, frame, d.getFrame(), "16UC1"))

    def stop(self):
        self.running = False
        for t in self.threads:
            t.join(timeout=2.0)
        for cam in self.cams.values():
            cam.close()


def main():
    rclpy.init()
    node = OakNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # closing a device takes ~1 s: a second Ctrl+C (ros2 launch forwards one) must not cut it short
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.stop()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

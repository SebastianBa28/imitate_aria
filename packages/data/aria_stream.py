#!/usr/bin/env python3
"""Stream the Aria Gen2 glasses' on-device hand tracking over USB and forward it to the robot station.

    uv run python packages/data/aria_stream.py            # glasses on USB, paired (uv run aria_gen2 auth pair)
    uv run python packages/data/aria_stream.py --print    # also print the rate and the right hand's confidence

The Aria SDK lives in this uv env, ROS in the pixi env (packages/deploy), so this script only reads the glasses
and sends each hand-tracking result as one JSON datagram to 127.0.0.1:<port> (station.yaml aria.udp_port),
where deploy/nodes/aria_node.py (source:=udp) publishes it on ROS:
    {"t": <device time s>, "right": [[x, y, z] * 21] | null, "confidence": <float> | null,
     "T_odom_device": [16 floats, row-major 4x4] | null, "vio_dt": <s> | null}
Landmarks in metres in the glasses' device frame, Aria layout (0-4 tips, 5 wrist, ..., 20 palm centre).
T_odom_device: the glasses' pose in their VIO odometry frame (gravity-aligned, Z up, fixed for the session) from
the VIO sample closest in time (vio_dt = VIO time - hand time); aria_node uses it to put the landmarks in that
frame, so moving the head does not move the arm in teleop.

Uses streaming profile profile9: hand tracking at 30 Hz (the SDK's default mp_streaming_demo gives 10 Hz).
Follows the SDK's own sample, aria/gen2_samples/device_streaming.py in the uv env (start_streaming before the
receiver, aria.stream_receiver.StreamReceiver); landmark order checked against projectaria_tools HandLandmark.
Ctrl+C stops streaming and disconnects.
"""
import argparse
import bisect
import collections
import json
import socket
import sys
import threading
import time

DEFAULT_PORT = 5815          # station.yaml aria.udp_port
PROFILE = "profile9"         # 30 Hz hand tracking


def landmarks(side):
    """One hand of a HandTrackingResult -> 21x3 list (device frame, m), or None if not tracked."""
    if side is None:
        return None
    pts = getattr(side, "landmark_positions_device", None)
    if pts is None or len(pts) != 21:
        return None
    return [[float(p[0]), float(p[1]), float(p[2])] for p in pts]


def seconds(ts):
    """tracking_timestamp may be a datetime.timedelta or a number of microseconds/nanoseconds."""
    if ts is None:
        return None
    if hasattr(ts, "total_seconds"):
        return ts.total_seconds()
    return float(ts) * 1e-6


class Forwarder:
    VIO_KEEP = 2000   # recent head poses kept for matching (~2.5 s of 800 Hz VIO)
    VIO_MAX_DT = 0.1  # no head pose sent when the closest VIO sample is further than this from the hand result

    def __init__(self, port, verbose):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addr = ("127.0.0.1", port)
        self.verbose = verbose
        self.count, self.tracked, self.last_conf = 0, 0, None
        self.vio = collections.deque(maxlen=self.VIO_KEEP)   # (device time s, row-major 4x4 list)
        self.vio_count, self.gravity = 0, None
        self.lock = threading.Lock()

    def _add_vio(self, t, T, gravity):
        if t is None:
            return
        with self.lock:
            if self.vio and t <= self.vio[-1][0]:
                return   # out of order / duplicate
            self.vio.append((t, [float(x) for x in T.reshape(-1)]))
            self.vio_count += 1
            if gravity is not None:
                self.gravity = [round(float(g), 3) for g in gravity]

    def on_vio_high_frequency(self, vio_data, *_):
        """SDK callback: OpenLoopTrajectoryPose (high-rate VIO) -> head pose T_odometry_device."""
        import numpy as np
        T = np.asarray(vio_data.transform_odometry_device.to_matrix())
        self._add_vio(seconds(vio_data.tracking_timestamp), T, getattr(vio_data, "gravity_odometry", None))

    def on_vio(self, frontend_output, *_):
        """SDK callback: FrontendOutput (VIO at the profile's rate); used when no high-rate VIO arrives."""
        import numpy as np
        T = (np.asarray(frontend_output.transform_odometry_bodyimu.to_matrix())
             @ np.asarray(frontend_output.transform_bodyimu_device.to_matrix()))
        self._add_vio(frontend_output.capture_timestamp_ns * 1e-9, T, getattr(frontend_output, "gravity_in_odometry", None))

    def head_pose_at(self, t):
        """(row-major T_odom_device, vio_dt) of the VIO sample closest to device time t, or (None, None)."""
        if t is None:
            return None, None
        with self.lock:
            times = [v[0] for v in self.vio]
            if not times:
                return None, None
            i = bisect.bisect_left(times, t)
            best = min((j for j in (i - 1, i) if 0 <= j < len(times)), key=lambda j: abs(times[j] - t))
            dt = times[best] - t
            return (self.vio[best][1], dt) if abs(dt) <= self.VIO_MAX_DT else (None, dt)

    def on_hand_pose(self, hand_pose_data, *_):
        """SDK callback (its receive thread): keep it fast."""
        right = getattr(hand_pose_data, "right_hand", None)
        lm = landmarks(right)
        conf = None if right is None else getattr(right, "confidence", None)
        t = seconds(getattr(hand_pose_data, "tracking_timestamp", None))
        T, dt = self.head_pose_at(t)
        msg = {"t": t, "right": lm, "confidence": None if conf is None else float(conf),
               "T_odom_device": T, "vio_dt": dt}
        self.sock.sendto(json.dumps(msg).encode(), self.addr)
        with self.lock:
            self.count += 1
            self.tracked += lm is not None
            self.last_conf = msg["confidence"]

    def report(self):
        with self.lock:
            n, k, c, v, g = self.count, self.tracked, self.last_conf, self.vio_count, self.gravity
            self.count = self.tracked = self.vio_count = 0
        return n, k, c, v, g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"station udp port (default {DEFAULT_PORT})")
    ap.add_argument("--profile", default=PROFILE, help=f"streaming profile (default {PROFILE}: 30 Hz hand tracking)")
    ap.add_argument("--serial", default=None, help="glasses serial, if several are connected")
    ap.add_argument("--print", dest="verbose", action="store_true", help="print rate and tracking once a second")
    args = ap.parse_args()

    try:
        import aria.sdk_gen2 as sdk_gen2
    except ImportError:
        sys.exit("aria.sdk_gen2 not found: run this in the uv env (bash scripts/setup.sh, then uv run python ...)")

    import aria.stream_receiver as receiver

    fwd = Forwarder(args.port, args.verbose)

    # Same order as the SDK sample (aria/gen2_samples/device_streaming.py): start streaming on the glasses FIRST.
    # start_streaming() generates the TLS certificates (~/.aria/streaming-certs) that the receiving server
    # below needs; creating the server before it fails with "No streaming certificates found".
    client = sdk_gen2.DeviceClient()
    client.set_client_config(sdk_gen2.DeviceClientConfig())
    device = client.connect(sdk_gen2.DeviceTarget(serial=args.serial or ""))   # "": first connected device
    streaming_config = sdk_gen2.HttpStreamingConfig()
    streaming_config.profile_name = args.profile
    streaming_config.streaming_interface = sdk_gen2.StreamingInterface.USB_NCM
    device.set_streaming_config(streaming_config)
    device.start_streaming()
    print(f"glasses streaming {args.profile} over USB; forwarding the right hand to udp 127.0.0.1:{args.port}")

    # receiving side: the glasses push to an HTTP server on this machine (must listen on 0.0.0.0)
    server_config = sdk_gen2.HttpServerConfig()
    server_config.address = "0.0.0.0"
    server_config.port = 6768
    stream = receiver.StreamReceiver(enable_image_decoding=False)   # hand tracking only: no image decoding
    stream.set_server_config(server_config)
    stream.register_hand_pose_callback(fwd.on_hand_pose)
    stream.register_vio_high_frequency_callback(fwd.on_vio_high_frequency)   # head pose for the arm (teleop)
    stream.register_vio_callback(fwd.on_vio)
    stream.start_server()
    try:
        while True:
            time.sleep(1.0)
            n, k, c, v, g = fwd.report()
            if args.verbose or n == 0:
                print(f"hand tracking {n} Hz, right hand in {k} of them, confidence {c}; head pose (VIO) {v} Hz, "
                      f"gravity in odometry {g}"
                      + ("  (nothing received yet: is the stream reaching this machine?)" if n == 0 else "")
                      + ("  (no VIO: the arm cannot follow)" if n and not v else ""),
                      flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        print("stopping")
        for step in (device.stop_streaming, stream.stop_server, lambda: client.disconnect(device)):
            try:
                step()
            except Exception as e:   # keep shutting down
                print(f"  {e}")


if __name__ == "__main__":
    main()

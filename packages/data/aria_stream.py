#!/usr/bin/env python3
"""Stream the Aria Gen2 glasses' on-device hand tracking over USB and forward it to the robot station.

    uv run python packages/data/aria_stream.py            # glasses on USB, paired (uv run aria_gen2 auth pair)
    uv run python packages/data/aria_stream.py --print    # also print the rate and the right hand's confidence
    uv run python packages/data/aria_stream.py --normals  # print the wrist/palm normal angles 5x a second (see below)

The Aria SDK lives in this uv env, ROS in the pixi env (packages/deploy), so this script only reads the glasses
and sends each hand-tracking result as one JSON datagram to 127.0.0.1:<port> (station.yaml aria.udp_port),
where deploy/nodes/aria_node.py (source:=udp) publishes it on ROS:
    {"t": <device time s>, "right": [[x, y, z] * 21] | null, "confidence": <float> | null,
     "T_odom_device": [16 floats, row-major 4x4] | null, "vio_dt": <s> | null,
     "wrist_normal": [x, y, z] | null, "palm_normal": [x, y, z] | null}
Landmarks in metres in the glasses' device frame, Aria layout (0-4 tips, 5 wrist, ..., 20 palm centre).
T_odom_device: the glasses' pose in their VIO odometry frame (gravity-aligned, Z up, fixed for the session) from
the VIO sample closest in time (vio_dt = VIO time - hand time); aria_node uses it to put the landmarks in that
frame, so moving the head does not move the arm in teleop.

Uses streaming profile profile9: hand tracking at 30 Hz (the SDK's default mp_streaming_demo gives 10 Hz).
Follows the SDK's own sample, aria/gen2_samples/device_streaming.py in the uv env (start_streaming before the
receiver, aria.stream_receiver.StreamReceiver); landmark order checked against projectaria_tools HandLandmark.
--normals: does the tracker's wrist normal follow the forearm? (The SDK gives a wrist and a palm normal per hand,
undocumented how the wrist one is derived.) Prints, for the right hand:
    bend   signed angle from the wrist normal to the palm normal about the knuckle line (index->pinky MCP), deg
    raw    plain angle between the two normals, deg (bend, raw and palm~lm are all relative: if the wrist normal
           is rigidly tied to the palm they stay constant however the hand moves; that is the "palm-based" result)
    palm~lm  angle between the SDK palm normal and the palm normal from landmarks 5/8/17 (sanity: ~0 or ~180)
Rest the forearm on the table and bend the wrist: if `bend` swings with it, the wrist normal is forearm-side.
Angles between vectors do not depend on the frame, so this works without a head pose.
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


def normals(side):
    """(wrist_normal, palm_normal) of one hand in the device frame as lists, or (None, None)."""
    n = None if side is None else getattr(side, "wrist_and_palm_normal_device", None)
    if n is None:
        return None, None
    vec = lambda v: None if v is None else [float(v[0]), float(v[1]), float(v[2])]
    return vec(getattr(n, "wrist_normal_device", None)), vec(getattr(n, "palm_normal_device", None))


def normal_angles(lm, wrist_n, palm_n):
    """(bend, raw, palm_vs_landmarks) in degrees, see the module docstring; None where not computable."""
    import numpy as np
    if wrist_n is None or palm_n is None:
        return None, None, None
    w, p = np.asarray(wrist_n, float), np.asarray(palm_n, float)
    if np.linalg.norm(w) < 1e-9 or np.linalg.norm(p) < 1e-9:
        return None, None, None
    w, p = w / np.linalg.norm(w), p / np.linalg.norm(p)
    raw = float(np.degrees(np.arccos(np.clip(w @ p, -1.0, 1.0))))
    if lm is None:
        return None, raw, None
    L = np.asarray(lm, float)
    a = L[17] - L[8]                                   # knuckle line, index -> pinky (the ORCA wrist axis up to sign)
    z = (L[8] + L[17]) / 2 - L[5]                      # wrist -> knuckles
    if np.linalg.norm(a) < 1e-6 or np.linalg.norm(z) < 1e-6:
        return None, raw, None
    a = a / np.linalg.norm(a)
    wp, pp = w - (w @ a) * a, p - (p @ a) * a          # project onto the plane perpendicular to the knuckle line
    bend = None
    if np.linalg.norm(wp) > 1e-3 and np.linalg.norm(pp) > 1e-3:
        bend = float(np.degrees(np.arctan2(np.cross(wp, pp) @ a, wp @ pp)))
    x = a                                              # landmark palm frame, as transforms.wrist_frame
    zz = z - (z @ x) * x
    y = np.cross(zz / np.linalg.norm(zz), x)           # out of the palm for a right hand
    palm_lm = float(np.degrees(np.arccos(np.clip(y @ p, -1.0, 1.0))))
    return bend, raw, palm_lm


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

    def __init__(self, port, verbose, show_normals=False):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addr = ("127.0.0.1", port)
        self.verbose, self.show_normals = verbose, show_normals
        self.last_normals = None   # (landmarks, wrist_normal, palm_normal) of the latest right-hand result
        self.last_normals_time = None   # time.monotonic() when it arrived
        self.normals_count = 0          # right-hand results since the last --normals print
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
        wn, pn = normals(right)
        msg = {"t": t, "right": lm, "confidence": None if conf is None else float(conf),
               "T_odom_device": T, "vio_dt": dt, "wrist_normal": wn, "palm_normal": pn}
        self.sock.sendto(json.dumps(msg).encode(), self.addr)
        with self.lock:
            self.count += 1
            self.tracked += lm is not None
            self.last_conf = msg["confidence"]
            self.last_normals = (lm, wn, pn) if right is not None else None
            self.last_normals_time = time.monotonic()
            self.normals_count += right is not None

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
    ap.add_argument("--normals", action="store_true",
                    help="print the right hand's wrist/palm normal angles 5x a second (does the wrist normal follow the forearm?)")
    args = ap.parse_args()

    try:
        import aria.sdk_gen2 as sdk_gen2
    except ImportError:
        sys.exit("aria.sdk_gen2 not found: run this in the uv env (bash scripts/setup.sh, then uv run python ...)")

    import aria.stream_receiver as receiver

    fwd = Forwarder(args.port, args.verbose, args.normals)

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
        tick = 0
        while True:
            time.sleep(0.2)
            tick += 1
            if args.normals:
                with fwd.lock:
                    last, t_last, fresh = fwd.last_normals, fwd.last_normals_time, fwd.normals_count
                    fwd.normals_count = 0
                age = "never" if t_last is None else f"{(time.monotonic() - t_last) * 1e3:4.0f} ms"
                if last is None:
                    print(f"normals: right hand not tracked   (last result {age} ago)", flush=True)
                else:
                    lm, wn, pn = last
                    bend, raw, palm_lm = normal_angles(lm, wn, pn)
                    f = lambda v: "  n/a" if v is None else f"{v:+6.1f}"
                    v3 = lambda v: "n/a" if v is None else "[" + " ".join(f"{x:+.2f}" for x in v) + "]"
                    # absolute values (device frame) to see that data is live: they change whenever the hand moves
                    print(f"normals: bend {f(bend)}  raw {f(raw)}  palm~lm {f(palm_lm)} deg | "
                          f"wrist_n {v3(wn)} palm_n {v3(pn)} wrist_pos {v3(lm[5] if lm else None)} | "
                          f"{fresh} new, last {age} ago"
                          + ("   (no normals in this result)" if wn is None or pn is None else ""), flush=True)
            if tick % 5:
                continue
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

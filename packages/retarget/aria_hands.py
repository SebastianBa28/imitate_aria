"""Right-hand Aria landmarks from a recording or the glasses, for the retargeting tools.

    uv run python packages/retarget/aria_hands.py --vrs raw_data/demo.vrs [--rate 1] [--loop]   # JSON lines
    uv run python packages/retarget/aria_hands.py --vrs raw_data/demo.vrs --save out.npz        # array file
    uv run python packages/retarget/aria_hands.py --live [--interface usb|wifi_sta|wifi_sap]     # JSON lines

JSON lines on stdout, one per hand-tracking sample: {"t": s, "lm": 21x3 list in the device frame (m) or null,
"conf": c}. Every other message goes to stderr, so retarget_viz.py can read stdout as a pipe. --save writes
t (T,), landmarks (T, 21, 3) (NaN where the right hand is lost), conf (T,).

Live streaming (the aria_gen2 SDK's StreamReceiver) needs the glasses connected and authenticated (`aria_gen2 auth
pair` once); the server listens on 0.0.0.0:6768 like Meta's device_streaming.py sample.
"""
import argparse
import json
import sys
import threading
import time

import numpy as np


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def _right(hand_tracking_result):
    h = hand_tracking_result.right_hand
    if h is None:
        return None, 0.0
    lm = np.asarray(h.landmark_positions_device, dtype=np.float64).reshape(21, 3)
    return lm, float(h.confidence)


def read_vrs(path):
    """(t (T,) s from the first sample, landmarks (T, 21, 3) device frame, NaN where lost, conf (T,))."""
    from projectaria_tools.core import data_provider

    dp = data_provider.create_vrs_data_provider(str(path))
    sid = dp.get_stream_id_from_label("handtracking")
    if sid is None:
        raise SystemExit(f"{path}: no handtracking stream (record with on-device hand tracking on)")
    n = dp.get_num_data(sid)
    t, lms, conf = np.zeros(n), np.full((n, 21, 3), np.nan), np.zeros(n)
    for i in range(n):
        r = dp.get_hand_pose_data_by_index(sid, i)
        t[i] = r.tracking_timestamp.total_seconds()
        lm, c = _right(r)
        if lm is not None:
            lms[i], conf[i] = lm, c
    t -= t[0] if n else 0.0
    log(f"{path}: {n} samples over {t[-1] if n else 0:.1f} s, right hand in {np.isfinite(lms[:, 0, 0]).mean():.0%}")
    return t, lms, conf


def emit(t, lm, conf):
    lm = None if lm is None or not np.all(np.isfinite(lm)) else np.round(lm, 5).tolist()
    sys.stdout.write(json.dumps({"t": round(float(t), 4), "lm": lm, "conf": round(conf, 3)}) + "\n")
    sys.stdout.flush()


def replay(path, rate, loop):
    t, lms, conf = read_vrs(path)
    while True:
        start = time.monotonic()
        for i in range(len(t)):
            wait = start + t[i] / rate - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            emit(t[i], lms[i], conf[i])
        if not loop:
            return


def live(interface, profile):
    import aria.sdk_gen2 as sdk_gen2
    import aria.stream_receiver as receiver

    interfaces = {"usb": sdk_gen2.StreamingInterface.USB_NCM, "wifi_sta": sdk_gen2.StreamingInterface.WIFI_STA,
                  "wifi_sap": sdk_gen2.StreamingInterface.WIFI_SAP}
    client = sdk_gen2.DeviceClient()
    client.set_client_config(sdk_gen2.DeviceClientConfig())
    device = client.connect(sdk_gen2.DeviceTarget(serial=""))
    cfg = sdk_gen2.HttpStreamingConfig()
    cfg.profile_name = profile
    cfg.streaming_interface = interfaces[interface]
    device.set_streaming_config(cfg)
    device.start_streaming()

    server = sdk_gen2.HttpServerConfig()
    server.address, server.port = "0.0.0.0", 6768
    rx = receiver.StreamReceiver(enable_image_decoding=False)
    rx.set_server_config(server)
    lock = threading.Lock()

    def on_hands(r):
        lm, c = _right(r)
        with lock:
            emit(r.tracking_timestamp.total_seconds(), lm, c)

    rx.register_hand_pose_callback(on_hands)
    rx.start_server()
    log(f"streaming ({interface}, {profile}); Ctrl-C stops")
    try:
        while True:
            time.sleep(0.5)
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        device.stop_streaming()
        time.sleep(1)
        rx.stop_server()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--vrs", help="a recording with the handtracking stream")
    src.add_argument("--live", action="store_true", help="stream from the connected glasses")
    ap.add_argument("--save", help="--vrs: write an .npz instead of streaming")
    ap.add_argument("--rate", type=float, default=1.0, help="--vrs: playback speed")
    ap.add_argument("--loop", action="store_true", help="--vrs: start over at the end")
    ap.add_argument("--interface", choices=["usb", "wifi_sta", "wifi_sap"], default="usb")
    ap.add_argument("--profile", default="profile9", help="--live: aria_gen2 streaming profile")
    a = ap.parse_args()
    try:
        if a.live:
            live(a.interface, a.profile)
        elif a.save:
            t, lms, conf = read_vrs(a.vrs)
            np.savez_compressed(a.save, t=t, landmarks=lms, conf=conf)
            log(f"wrote {a.save}")
        else:
            replay(a.vrs, a.rate, a.loop)
    except (KeyboardInterrupt, BrokenPipeError):
        pass


if __name__ == "__main__":
    main()

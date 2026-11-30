#!/usr/bin/env python3
"""Record a hand-eye (eye-to-hand) calibration: a marker fixed on the Franka flange, seen by the fixed OAKs at
10-15 arm poses. Per pose: a few still frames from every camera + the end-effector pose (and joint states, if
published) from ROS, averaged over the same time window. Listens only; never commands the arm.

The solver (branch `aina`) finds T_base_cam per camera and T_flange_marker from these poses, so the marker does
not need to be centred, only rigidly fixed. Move the arm yourself (Desk guiding mode, or the dashboard jog) and
press ENTER at each pose; the capture waits until the arm is still.

    cd packages/deploy
    pixi run -e hw record-handeye                                   # ROS_DOMAIN_ID=7 (the NUC), preview on
    pixi run -e hw record-handeye --dict DICT_5X5_100 --note "60 mm ArUco on a plate"

Commands (type + ENTER in this terminal):  ENTER capture a pose | d delete the last pose | q finish

Good poses: spread over the workspace, rotations of about +-30 deg about all three axes (pure translations
leave the marker offset unsolvable), the marker seen by as many cameras as possible, the same Desk end-effector
setting throughout. The cameras must be free (stop oak_node / record_cams first) and must not move between this
capture and the calibration clip it is used with.

Output: <data-dir>/<name>_<mon><day>[_N]/
    session.json                     cameras, topics, ROS domain, stillness thresholds, note
    poses.json                       one entry per pose (rewritten after every capture), see POSE_DOC
    <cam>/meta.json                  device, intrinsics (same mode and format as record_cams)
    <cam>/color/pNN_F.png            lossless colour, frame F of pose NN
    <cam>/depth/pNN_F.png            uint16 mm aligned to colour, 0 = none
"""
import argparse
import collections
import datetime
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_cams import OAK_IR_MA, REPO_ROOT, depth_to_color_size, discover, open_oak, out_dir  # noqa: E402

POSE_DOC = {
    "index": "pose number NN in the file names (not reused after a delete)",
    "t_host_s": "host wall-clock time of the capture window [start, end]",
    "ee": "end-effector pose from pose_topic averaged over the window: position (m), quat_xyzw, frame_id; "
          "spread_mm / spread_deg = largest deviation during the window; n_msgs; stamp_s = message stamps (controller clock)",
    "joints": "joint states from joints_topic averaged over the window (names, position rad, n_msgs), or null",
    "cams": "per camera: files (colour/depth pairs), t_capture_s, seq, markers = ArUco ids seen in the first frame "
            "(preview dictionary, informational only)",
}
PREVIEW_W = 960


class OakReader(threading.Thread):
    """Keeps the newest frames of one OAK; collect() returns the next n frames captured after a time."""

    def __init__(self, cam_id, info, fps, ir_ma):
        super().__init__(daemon=True, name=cam_id)
        self.cam_id = cam_id
        self.device, self.queue, self.meta, self.summary = open_oak(info, fps, ir_ma)
        self.clock_offset = time.time() - time.monotonic()   # depthai timestamps are host steady_clock
        self.frames = collections.deque(maxlen=60)            # (t_capture, seq, bgr, depth)
        self.cond = threading.Condition()
        self.running, self.error = True, None

    def run(self):
        try:
            while self.running:
                group = self.queue.tryGet()
                if group is None:
                    time.sleep(0.002)
                    continue
                c, d = group["rgb"], group["depth"]
                t = c.getTimestamp().total_seconds() + self.clock_offset
                bgr = c.getCvFrame()
                with self.cond:
                    self.frames.append((t, c.getSequenceNum(), bgr, d.getFrame()))
                    self.cond.notify_all()
        except Exception as e:  # noqa: BLE001  (unplugged)
            self.error = f"{type(e).__name__}: {e}"

    def latest(self):
        with self.cond:
            return self.frames[-1] if self.frames else None

    def collect(self, after, n, timeout=5.0):
        end = time.time() + timeout
        with self.cond:
            while True:
                got = [f for f in self.frames if f[0] >= after]
                if len(got) >= n:
                    return got[:n]
                left = end - time.time()
                if left <= 0 or self.error:
                    raise RuntimeError(f"{self.cam_id}: only {len(got)}/{n} frames in {timeout} s ({self.error or 'timeout'})")
                self.cond.wait(left)

    def close(self):
        self.running = False
        self.join(2.0)
        try:
            self.device.close()
        except Exception:  # noqa: BLE001
            pass


class ArmListener:
    """Buffers the end-effector pose and (optional) joint states with host receive times. Subscribes only."""

    def __init__(self, pose_topic, joints_topic):
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from sensor_msgs.msg import JointState

        from deploy.ros_util import pose_from_msg, stamp_to_sec

        rclpy.init()
        self.rclpy = rclpy
        self.node = rclpy.create_node("record_handeye")
        self.poses = collections.deque(maxlen=600)    # (t_host, stamp, pos, quat, frame_id)
        self.joints = collections.deque(maxlen=3000)  # (t_host, names, position)
        self.lock = threading.Lock()

        def on_pose(msg):
            pos, quat = pose_from_msg(msg)
            with self.lock:
                self.poses.append((time.time(), stamp_to_sec(msg.header.stamp), pos, quat, msg.header.frame_id))

        def on_joints(msg):
            with self.lock:
                self.joints.append((time.time(), tuple(msg.name), np.array(msg.position, dtype=float)))

        self.node.create_subscription(PoseStamped, pose_topic, on_pose, 50)
        if joints_topic:
            self.node.create_subscription(JointState, joints_topic, on_joints, 50)
        self.executor = rclpy.executors.SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()

    def window(self, t0, t1):
        with self.lock:
            return ([p for p in self.poses if t0 <= p[0] <= t1], [j for j in self.joints if t0 <= j[0] <= t1])

    def last_pose(self):
        with self.lock:
            return self.poses[-1] if self.poses else None

    def pose_rate(self, span=1.0):
        now = time.time()
        with self.lock:
            return sum(1 for p in self.poses if p[0] >= now - span) / span

    def has_joints(self):
        with self.lock:
            return bool(self.joints)

    def close(self):
        # context first: spin() returns once the context is shut down; executor.shutdown() without a timeout
        # can wait forever for the spinning thread
        self.rclpy.try_shutdown()
        self.executor.shutdown(timeout_sec=1.0)
        self.thread.join(1.0)
        self.node.destroy_node()


def quat_mean(quats):
    """Average of nearby unit quaternions (x, y, z, w): sign-aligned to the first, normalised mean."""
    q = np.array(quats, dtype=float)
    q[np.sum(q * q[0], axis=1) < 0] *= -1
    m = q.mean(0)
    return m / np.linalg.norm(m)


def quat_angle_deg(a, b):
    return float(np.degrees(2 * np.arccos(np.clip(abs(np.dot(a, b)), -1.0, 1.0))))


def pose_stats(samples):
    """(mean position, mean quat, largest deviation mm, largest deviation deg) of buffered pose samples."""
    pos = np.array([s[2] for s in samples])
    quats = [s[3] for s in samples]
    p, q = pos.mean(0), quat_mean(quats)
    return p, q, float(np.max(np.linalg.norm(pos - p, axis=1)) * 1000), max(quat_angle_deg(q, x) for x in quats)


def still(arm, args):
    """(is_still, text) from the last --still-s of poses."""
    last = arm.last_pose()
    if last is None:
        return False, "no arm pose"
    age = time.time() - last[0]
    if age > 0.5:
        return False, f"arm pose stale ({age:.1f} s)"
    now = time.time()
    samples, _ = arm.window(now - args.still_s, now)
    if len(samples) < 3:
        return False, "too few arm poses"
    _, _, mm, deg = pose_stats(samples)
    if mm > args.still_mm or deg > args.still_deg:
        return False, f"arm moving ({mm:.1f} mm, {deg:.2f} deg)"
    return True, f"arm still ({mm:.2f} mm, {deg:.3f} deg)"


class Markers:
    """ArUco detection for the preview and the per-pose summary (the solver detects again itself)."""

    def __init__(self, name):
        self.det = None
        if name.lower() != "none":
            if not hasattr(cv2.aruco, name):
                sys.exit(f"unknown --dict {name}: use an OpenCV name like DICT_4X4_50, DICT_5X5_100, or none")
            self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name)))

    def find(self, bgr):
        if self.det is None:
            return [], None
        corners, ids, _ = self.det.detectMarkers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        return ([] if ids is None else sorted(int(i) for i in ids.ravel())), (corners, ids)


def main():
    from imitate_common import contract

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="handeye")
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "raw_data" / "scene"))
    ap.add_argument("--frames", type=int, default=5, help="frames per camera per pose (default 5)")
    ap.add_argument("--pose-topic", default=contract.ARM_POSE)
    ap.add_argument("--joints-topic", default="/joint_states", help="sensor_msgs/JointState topic, '' = none")
    ap.add_argument("--still-mm", type=float, default=0.5, help="arm counts as still below this spread (default 0.5)")
    ap.add_argument("--still-deg", type=float, default=0.2)
    ap.add_argument("--still-s", type=float, default=0.5, help="over this many seconds (default 0.5)")
    ap.add_argument("--wait-still-s", type=float, default=15.0, help="give up a capture if not still by then")
    ap.add_argument("--dict", default="DICT_4X4_50", help="ArUco dictionary for the preview, or none")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--oak-ir-ma", type=int, default=OAK_IR_MA, help=f"IR dot projector mA (default {OAK_IR_MA}, 0 = off)")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--note", default="", help="free text for session.json: marker type and size, mounting...")
    args = ap.parse_args()

    found = discover({"oak"})
    if not found:
        sys.exit("no OAK found (plugged in? open in oak_node or record_cams?)")
    markers = Markers(args.dict)
    domain = os.environ.get("ROS_DOMAIN_ID", "0")
    print(f"Listening on ROS_DOMAIN_ID={domain}: {args.pose_topic}" + (f", {args.joints_topic}" if args.joints_topic else ""))
    arm = ArmListener(args.pose_topic, args.joints_topic)

    cams, counts = [], {}
    try:
        for kind, info in found:   # same ids as record_cams (oak, oak_1, ... in serial order)
            n = counts.get(kind, 0)
            counts[kind] = n + 1
            cams.append(OakReader(kind if n == 0 else f"{kind}_{n}", info, args.fps, args.oak_ir_ma))
    except BaseException:
        for c in cams:
            c.close()
        arm.close()
        raise
    for c in cams:
        c.start()

    root = out_dir(Path(args.data_dir), args.name)
    for c in cams:
        (root / c.cam_id / "color").mkdir(parents=True)
        (root / c.cam_id / "depth").mkdir()
        (root / c.cam_id / "meta.json").write_text(json.dumps({"camera": c.cam_id, "kind": "oak", **c.meta}, indent=2))
        print(f"  {c.cam_id}: {c.summary}, serial {c.meta['device']['serial']}")
    session = {
        "name": args.name, "kind": "handeye", "note": args.note,
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "cameras": [c.cam_id for c in cams], "serials": {c.cam_id: c.meta["device"]["serial"] for c in cams},
        "ros_domain_id": domain, "pose_topic": args.pose_topic, "joints_topic": args.joints_topic or None,
        "frames_per_pose": args.frames, "still": {"mm": args.still_mm, "deg": args.still_deg, "s": args.still_s},
        "preview_dict": args.dict, "pose_fields": POSE_DOC,
    }
    (root / "session.json").write_text(json.dumps(session, indent=2))
    poses, next_index = [], 0

    def save_poses():
        tmp = root / "poses.json.tmp"
        tmp.write_text(json.dumps(poses, indent=2))
        tmp.replace(root / "poses.json")

    save_poses()

    def capture():
        nonlocal next_index
        deadline = time.time() + args.wait_still_s
        while True:
            ok, text = still(arm, args)
            if ok:
                break
            if time.time() > deadline:
                print(f"  not captured: {text} for {args.wait_still_s:.0f} s")
                return
            time.sleep(0.05)
        t0 = time.time()
        try:
            grabbed = {c.cam_id: c.collect(t0, args.frames) for c in cams}
        except RuntimeError as e:
            print(f"  not captured: {e}")
            return
        t1 = time.time()
        samples, joints = arm.window(t0 - 0.05, t1 + 0.05)
        if len(samples) < 3:
            print(f"  not captured: only {len(samples)} arm poses during the capture")
            return
        p, q, mm, deg = pose_stats(samples)
        if mm > args.still_mm or deg > args.still_deg:
            print(f"  not captured: the arm moved during the capture ({mm:.2f} mm, {deg:.3f} deg); hold still and retry")
            return
        frames_ok = [s[4] for s in samples]
        k = next_index
        entry = {"index": k, "t_host_s": [round(t0, 6), round(t1, 6)],
                 "ee": {"frame_id": frames_ok[-1], "position": p.round(6).tolist(), "quat_xyzw": q.round(8).tolist(),
                        "spread_mm": round(mm, 3), "spread_deg": round(deg, 4), "n_msgs": len(samples),
                        "stamp_s": [round(samples[0][1], 6), round(samples[-1][1], 6)]},
                 "joints": None, "cams": {}}
        if joints:
            names = joints[-1][1]
            same = [j[2] for j in joints if j[1] == names]
            entry["joints"] = {"names": list(names), "position": np.mean(same, 0).round(6).tolist(), "n_msgs": len(same)}
        seen = []
        for c in cams:
            files, ts, seqs = [], [], []
            for j, (t, seq, bgr, depth) in enumerate(grabbed[c.cam_id]):
                stem = f"p{k:02d}_{j}.png"
                cv2.imwrite(str(root / c.cam_id / "color" / stem), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                cv2.imwrite(str(root / c.cam_id / "depth" / stem), depth_to_color_size(bgr, depth), [cv2.IMWRITE_PNG_COMPRESSION, 1])
                files.append(stem)
                ts.append(round(t, 6))
                seqs.append(int(seq))
            ids, _ = markers.find(grabbed[c.cam_id][0][2])
            entry["cams"][c.cam_id] = {"files": files, "t_capture_s": ts, "seq": seqs, "markers": ids}
            seen.append(f"{c.cam_id} {len(ids)} markers" if markers.det else c.cam_id)
        poses.append(entry)
        next_index += 1
        save_poses()
        print(f"  pose {k:02d} saved ({len(poses)} total): xyz {np.round(p, 3).tolist()}, still {mm:.2f} mm / {deg:.3f} deg, "
              + ", ".join(seen) + ("" if entry["joints"] else ", no joint states"))
        if frames_ok[-1] != contract.ARM_FRAME:
            print(f"  WARNING: pose frame is {frames_ok[-1]!r}, expected {contract.ARM_FRAME!r}")
        if markers.det and not any(entry["cams"][c]["markers"] for c in entry["cams"]):
            print("  WARNING: no camera sees a marker at this pose (d deletes it)")

    def delete_last():
        if not poses:
            print("  nothing to delete")
            return
        e = poses.pop()
        for cam, v in e["cams"].items():
            for f in v["files"]:
                for sub in ("color", "depth"):
                    (root / cam / sub / f).unlink(missing_ok=True)
        save_poses()
        print(f"  pose {e['index']:02d} deleted ({len(poses)} left)")

    cmds = queue.Queue()

    def read_input():
        while True:
            try:
                line = input()
            except EOFError:
                cmds.put("q")
                return
            cmds.put(line.strip().lower())

    threading.Thread(target=read_input, daemon=True).start()

    t_start = time.time()
    while arm.last_pose() is None and time.time() - t_start < 5:
        time.sleep(0.1)
    if arm.last_pose() is None:
        print(f"WARNING: no message on {args.pose_topic} yet (ROS_DOMAIN_ID={domain}): is the controller on the NUC "
              "running? Captures wait for it.")
    else:
        print(f"Arm pose: {arm.pose_rate():.0f} Hz, frame {arm.last_pose()[4]!r}")
    if args.joints_topic and not arm.has_joints():
        print(f"Note: nothing on {args.joints_topic} yet; poses are saved without joint states until it arrives.")
    print(f"Saving to {root}\nENTER = capture pose | d = delete last | q = finish", flush=True)

    try:
        while True:
            try:
                cmd = cmds.get(timeout=0.03)
            except queue.Empty:
                cmd = None
            if cmd == "q":
                break
            if cmd == "d":
                delete_last()
            elif cmd == "":
                print(f"Capturing pose {next_index:02d}...", flush=True)
                capture()
            elif cmd is not None:
                print("  ENTER = capture | d = delete last | q = finish")
            for c in cams:
                if c.error:
                    raise SystemExit(f"{c.cam_id} failed: {c.error}")
            if not args.no_preview:
                _, status = still(arm, args)
                for c in cams:
                    f = c.latest()
                    if f is None:
                        continue
                    img = cv2.resize(f[2], (PREVIEW_W, PREVIEW_W * f[2].shape[0] // f[2].shape[1]))
                    ids, det = markers.find(img)
                    if det and det[1] is not None:
                        cv2.aruco.drawDetectedMarkers(img, det[0], det[1])
                    txt = f"{c.cam_id}: {len(ids)} markers | {status} | {len(poses)} poses"
                    cv2.putText(img, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                    cv2.putText(img, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.imshow(f"{c.cam_id} (commands in the terminal)", img)
                cv2.waitKey(1)
    except KeyboardInterrupt:
        pass
    finally:
        # every pose is already on disk: never let a stuck driver/ROS/Qt cleanup keep the process alive
        print(f"{len(poses)} poses saved to {root}", flush=True)
        if len(poses) < 10:
            print("Note: 10-15 poses with varied rotations are recommended for the solver.", flush=True)
        watchdog = threading.Timer(10.0, lambda: (print("cleanup stuck, exiting anyway", flush=True), os._exit(0)))
        watchdog.daemon = True
        watchdog.start()
        if not args.no_preview:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        for c in cams:
            c.close()
        arm.close()
        print("closed", flush=True)
    os._exit(0)   # skip interpreter teardown (depthai / rclpy / Qt atexit hooks)


if __name__ == "__main__":
    main()

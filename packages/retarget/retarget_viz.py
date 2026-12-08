"""Aria hand tracking -> retarget.HumanToOrca -> the ORCA in RViz, live or from a recording.

Run in an activated ROS 2 Jazzy env with rclpy, tf2_ros and rviz2 (e.g. the micromamba `ros_env`; its bare python
is not enough, rviz2 needs the activation); the Aria side runs in this repo's uv env as a child process
(aria_hands.py), so `uv` must be on PATH for --vrs/--live. From the repo root:

    micromamba run -n ros_env python packages/retarget/retarget_viz.py --vrs raw_data/demo.vrs --loop
    micromamba run -n ros_env python packages/retarget/retarget_viz.py --live
    micromamba run -n ros_env python packages/retarget/retarget_viz.py --npz hands.npz --baseline --angles

RViz (fixed frame = the ORCA palm: the hand stays put, the human's wrist pose is factored out) shows the ORCA,
the human hand's 21 landmarks in the same palm frame, drawn beside it (orange), the fingertip targets after scaling
on the ORCA (green) and a
line of per-finger tip error (ORCA mm) and the joints at a limit. --baseline adds the plain fingertip IK (full ORCA
ROMs, no posture terms) as a second, grey hand to the side for comparison. Ctrl-C prints the statistics
(retarget.RetargetStats).

ROS_DOMAIN_ID defaults to 43; domain 7 (the real robot) is refused. Nothing here commands a robot.
"""
import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "packages" / "common"))
from imitate_common import hand  # noqa: E402
from imitate_common.hand_points import HandScaler, transform_points  # noqa: E402
from imitate_common.human_hand import BONES_21, keypoints8  # noqa: E402
from imitate_common.orca_kinematics import FINGERS, ORCA_VISUALS, URDF_PATH, OrcaHand  # noqa: E402
from imitate_common.retarget import HumanToOrca, OneEuro, RetargetStats, Weights, fit_scaler  # noqa: E402
from imitate_common.transforms import matrix_to_quat  # noqa: E402
from imitate_common.urdf import axis_angle_matrix, load_joints  # noqa: E402

HERE = Path(__file__).resolve().parent
MESHES = REPO / "packages" / "sim" / "sim" / "assets" / "meshes" / "orca"
DEFAULT_SCALE = HERE / "hand_scale.json"
BASELINE_OFFSET = np.array([0.22, 0.0, 0.0])    # the baseline hand, beside the main one (palm frame, m)
HUMAN_OFFSET = np.array([-0.22, 0.0, 0.0])      # the human hand's landmarks, on the other side


def visual_urdf(rgba="0.92 0.92 0.9 1"):
    """The kinematics URDF with the ORCA's meshes added (file:// paths, for RViz), in one colour."""
    import xml.etree.ElementTree as ET

    tree = ET.parse(URDF_PATH)
    mat = ET.SubElement(tree.getroot(), "material", name="shell")
    ET.SubElement(mat, "color", rgba=rgba)
    for link in tree.getroot().iter("link"):
        name = link.get("name")
        if name not in ORCA_VISUALS:
            continue
        mesh, xyz = ORCA_VISUALS[name]
        vis = ET.SubElement(link, "visual")
        ET.SubElement(vis, "origin", xyz=" ".join(map(str, xyz)), rpy="0 0 0")
        geom = ET.SubElement(vis, "geometry")
        ET.SubElement(geom, "mesh", filename=f"file://{MESHES / (mesh + '.stl')}", scale="0.001 0.001 0.001")
        ET.SubElement(vis, "material", name="shell")
    return ET.tostring(tree.getroot(), encoding="unicode")


def load_scaler(path):
    d = json.loads(Path(path).read_text())
    return HandScaler(d["s_palm"], d["s_finger"], knuckles_human=d.get("knuckles_human"))


def source_process(a):
    cmd = ["uv", "run", "--offline", "python", str(HERE / "aria_hands.py")]
    cmd += ["--live", "--interface", a.interface] if a.live else ["--vrs", a.vrs, "--rate", str(a.rate)]
    if a.loop:
        cmd.append("--loop")
    return subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, text=True, bufsize=1, start_new_session=True)


def npz_samples(path, rate, loop):
    d = np.load(path)
    t, lms = d["t"], d["landmarks"]
    while True:
        start = time.monotonic()
        for i in range(len(t)):
            wait = start + t[i] / rate - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            yield float(t[i]), (lms[i] if np.all(np.isfinite(lms[i])) else None)
        if not loop:
            return


def reader(a, out, stop):
    """Puts (t, landmarks (21, 3) or None) into `out`; None at the end of the stream."""
    if a.npz:
        for s in npz_samples(a.npz, a.rate, a.loop):
            if stop.is_set():
                break
            out.put(s)
        out.put(None)
        return
    proc = source_process(a)
    reader.proc = proc
    for line in proc.stdout:
        if stop.is_set():
            break
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        out.put((d["t"], None if d["lm"] is None else np.array(d["lm"], dtype=np.float64)))
    out.put(None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--vrs", help="replay a recording (its handtracking stream)")
    src.add_argument("--npz", help="replay aria_hands.py --save output (no uv needed)")
    src.add_argument("--live", action="store_true", help="stream from the glasses")
    ap.add_argument("--rate", type=float, default=1.0, help="replay speed")
    ap.add_argument("--loop", action="store_true", help="replay: start over at the end")
    ap.add_argument("--interface", choices=["usb", "wifi_sta", "wifi_sap"], default="usb")
    ap.add_argument("--scale", default=str(DEFAULT_SCALE), help="hand scale json (report.py --save-scale)")
    ap.add_argument("--fit", action="store_true", help="fit the hand scale on the first 2 s of hand data instead")
    ap.add_argument("--angles", action="store_true", help="also pull towards the 21-landmark joint angles (d)")
    ap.add_argument("--no-filter", action="store_true", help="no one-euro filter on the landmarks")
    ap.add_argument("--baseline", action="store_true", help="also show the plain fingertip IK, beside")
    ap.add_argument("--no-rviz", action="store_true", help="don't start rviz2 (e.g. it is already open)")
    a = ap.parse_args()

    os.environ.setdefault("ROS_DOMAIN_ID", "43")
    if os.environ["ROS_DOMAIN_ID"] == "7":
        sys.exit("ROS_DOMAIN_ID=7 is the real robot's domain: use another one for this visualisation")

    import rclpy
    from geometry_msgs.msg import Point, TransformStamped
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from sensor_msgs.msg import JointState
    from std_msgs.msg import ColorRGBA, String
    from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
    from visualization_msgs.msg import Marker, MarkerArray

    model = OrcaHand()
    joints = load_joints(URDF_PATH)
    scaler = None if a.fit else load_scaler(a.scale)
    weights = Weights() if a.angles else Weights(angles=0.0)
    rt = HumanToOrca(scaler, weights, model=model) if scaler else None
    base_rt = None
    stats = RetargetStats()
    filt = None if a.no_filter else OneEuro()

    rclpy.init()
    node = rclpy.create_node("retarget_viz")
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    desc = visual_urdf()
    node.create_publisher(String, "/robot_description", latched).publish(String(data=desc))
    if a.baseline:
        node.create_publisher(String, "/baseline/robot_description", latched).publish(
            String(data=visual_urdf("0.55 0.55 0.6 1")))
    pub_js = node.create_publisher(JointState, "/joint_states", 10)
    pub_mk = node.create_publisher(MarkerArray, "/retarget/markers", 10)
    tf = TransformBroadcaster(node)
    static_tf = StaticTransformBroadcaster(node)

    def tf_msg(parent, child, T, stamp):
        m = TransformStamped()
        m.header.stamp, m.header.frame_id, m.child_frame_id = stamp, parent, child
        m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = map(float, T[:3, 3])
        x, y, z, w = matrix_to_quat(T[:3, :3])
        m.transform.rotation.x, m.transform.rotation.y, m.transform.rotation.z, m.transform.rotation.w = x, y, z, w
        return m

    def joint_tfs(q, stamp, prefix=""):
        out = []
        for j in joints:
            T = j.origin.copy()
            if j.type == "revolute":
                R = np.eye(4)
                R[:3, :3] = axis_angle_matrix(j.axis, q[hand.JOINT_NAMES.index(j.name)])
                T = T @ R
            out.append(tf_msg(prefix + j.parent, prefix + j.child, T, stamp))
        return out

    if a.baseline:   # palm -> baseline/hand_root, so the baseline palm sits BASELINE_OFFSET from the main one
        T_root_palm = model.transform("hand_root", "palm", np.zeros(hand.NUM_JOINTS))
        T = np.eye(4)
        T[:3, 3] = BASELINE_OFFSET
        static_tf.sendTransform(tf_msg("palm", "baseline/hand_root", T @ np.linalg.inv(T_root_palm),
                                       node.get_clock().now().to_msg()))

    def color(r, g, b, alpha=1.0):
        return ColorRGBA(r=float(r), g=float(g), b=float(b), a=float(alpha))

    def marker(mid, mtype, scale, col, pts=None, ns="retarget"):
        m = Marker()
        m.header.frame_id, m.ns, m.id, m.type, m.action = "palm", ns, mid, mtype, Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = scale
        m.color = col
        m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in (pts if pts is not None else [])]
        return m

    def publish(res, lm_palm, base_res, hz, lost):
        stamp = node.get_clock().now().to_msg()
        js = JointState()
        js.header.stamp, js.name, js.position = stamp, list(hand.JOINT_NAMES), [float(v) for v in res.q]
        pub_js.publish(js)
        tfs = joint_tfs(res.q, stamp)
        if base_res is not None:
            tfs += joint_tfs(base_res.q, stamp, "baseline/")
        tf.sendTransform(tfs)

        ms = MarkerArray()
        human = lm_palm + HUMAN_OFFSET
        bones = np.array([human[i] for b in BONES_21 for i in b])
        ms.markers.append(marker(0, Marker.LINE_LIST, 0.004, color(1.0, 0.55, 0.1, 0.35 if lost else 1.0), bones))
        ms.markers.append(marker(1, Marker.SPHERE_LIST, 0.009, color(1.0, 0.55, 0.1, 1.0), human))
        ms.markers.append(marker(2, Marker.SPHERE_LIST, 0.010, color(0.1, 0.9, 0.2, 0.9), res.targets_palm))
        t0 = marker(5, Marker.TEXT_VIEW_FACING, 0.012, color(1.0, 0.55, 0.1))
        t0.pose.position.x, t0.pose.position.z = float(HUMAN_OFFSET[0]), 0.23
        t0.text = "human (Aria, palm frame)"
        ms.markers.append(t0)
        txt = marker(3, Marker.TEXT_VIEW_FACING, 0.012, color(1, 1, 1))
        txt.pose.position.z = 0.25
        limits = [hand.JOINT_NAMES[i] for i in np.flatnonzero(res.at_limit)]
        err = " ".join(f"{f[0].upper()}{1000 * e:.0f}" for f, e in zip(FINGERS, res.tip_error))
        txt.text = (("TRACKING LOST  " if lost else "") + f"{hz:4.1f} Hz  tip err mm: {err}\n"
                    + ("at limit: " + ", ".join(limits) if limits else "no joint at a limit"))
        ms.markers.append(txt)
        if base_res is not None:
            t2 = marker(4, Marker.TEXT_VIEW_FACING, 0.012, color(0.7, 0.7, 0.7))
            t2.pose.position.x, t2.pose.position.z = float(BASELINE_OFFSET[0]), 0.23
            t2.text = "baseline: plain fingertip IK"
            ms.markers.append(t2)
        pub_mk.publish(ms)

    rviz = None
    if not a.no_rviz:
        rviz = subprocess.Popen(["rviz2", "-d", str(HERE / ("retarget_baseline.rviz" if a.baseline else "retarget.rviz"))],
                                start_new_session=True)

    samples, stop = queue.Queue(), threading.Event()
    th = threading.Thread(target=reader, args=(a, samples, stop), daemon=True)
    th.start()
    fit_buf, last, times = [], None, []
    node.get_logger().info(f"domain {os.environ['ROS_DOMAIN_ID']}, waiting for hand data")
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        while rclpy.ok():
            if rviz is not None and rviz.poll() is not None:
                break                       # RViz closed: stop
            try:
                s = samples.get(timeout=0.1)
            except queue.Empty:
                rclpy.spin_once(node, timeout_sec=0)
                continue
            if s is None:
                break
            while not samples.empty():      # live: drop samples we are behind on
                nxt = samples.get_nowait()
                if nxt is None:
                    stop.set()
                    break
                s = nxt
            t, lm = s
            if lm is not None and filt is not None:
                lm = filt(lm, t)
            if rt is None:                  # --fit: collect 2 s of hands first
                if lm is not None:
                    fit_buf.append(lm)
                if len(fit_buf) >= 40:
                    scaler = fit_scaler(np.array(fit_buf), model)
                    node.get_logger().info(f"fitted hand scale: palm {scaler.s_palm:.3f}, fingers {scaler.s_finger.round(3)}")
                    rt = HumanToOrca(scaler, weights, model=model)
                continue
            if a.baseline and base_rt is None:
                base_rt = HumanToOrca(rt.scaler, Weights(0, 0, 0, 0, 0, 0, 0), human_rom=False, model=model)
            lost = lm is None
            if lost:
                if last is None:
                    continue
                res, lm_palm, base_res = last  # hold the last pose
                if filt is not None:
                    filt.x = None
            else:
                try:
                    res = rt(keypoints8(lm), lm if a.angles else None)
                except ValueError:
                    continue
                lm_palm = transform_points(np.linalg.inv(res.T_ref_palm), lm)
                base_res = base_rt(keypoints8(lm)) if base_rt else None
                stats.add(res, scale=rt.scaler.s_finger)
                last = (res, lm_palm, base_res)
            now = time.monotonic()
            times = [x for x in times if now - x < 1.0] + [now]
            publish(res, lm_palm, base_res, len(times), lost)
            rclpy.spin_once(node, timeout_sec=0)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        proc = getattr(reader, "proc", None)
        for p in (proc, rviz):
            if p is not None and p.poll() is None:
                os.killpg(p.pid, signal.SIGINT)
        if stats.err:
            print(json.dumps(stats.summary(), indent=1))
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

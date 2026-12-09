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
from imitate_common.retarget import (HumanToOrca, OneEuro, RetargetStats, ThumbCurl, ThumbPrior, Weights,  # noqa: E402
                                     fit_scaler)
from imitate_common.transforms import matrix_to_quat  # noqa: E402
from imitate_common.urdf import axis_angle_matrix, load_joints  # noqa: E402

HERE = Path(__file__).resolve().parent
MESHES = REPO / "packages" / "sim" / "sim" / "assets" / "meshes" / "orca"
DEFAULT_SCALE = HERE / "hand_scale.json"
DEFAULT_THUMB_PRIOR = HERE / "thumb_prior.json"
BASELINE_OFFSET = np.array([0.22, 0.0, 0.0])    # the first extra hand, beside the main one (palm frame, m); more
                                                # extra hands continue in steps of it
HUMAN_OFFSET = np.array([-0.22, 0.0, 0.0])      # the human hand's landmarks, on the other side


METHOD_LABELS = {
    "plain": "plain fingertip IK",
    "none": "human ranges, no thumb prior",
    "prior": "A: thumb data prior",
    "penalty": "B: curl penalty",
    "synergy": "C: curl synergy (locked)",
    "prior+curl": "A+B: prior on base, curl penalty (50 deg)",
    "21": "all 21 landmarks",
}
METHODS = list(METHOD_LABELS)


def make_method(name, scaler, model, weights, prior):
    """HumanToOrca for one METHOD_LABELS entry; (rt, needs the 21 landmarks)."""
    if name == "plain":
        return HumanToOrca(scaler, Weights.none(), human_rom=False, model=model), False
    if name == "none":
        return HumanToOrca(scaler, weights, model=model), False
    if name == "prior":
        return HumanToOrca(scaler, weights, model=model, thumb_prior=prior), False
    if name == "penalty":
        return HumanToOrca(scaler, weights, model=model, thumb_curl=ThumbCurl("pull", closed=(40, 40))), False
    if name == "synergy":
        return HumanToOrca(scaler, weights, model=model, thumb_curl=ThumbCurl("lock", closed=(30, 30))), False
    if name == "prior+curl":
        w = Weights(**{**weights.__dict__, "thumb_prior": 1e-3})
        return HumanToOrca(scaler, w, model=model, thumb_prior=prior, thumb_curl=ThumbCurl("pull")), False
    if name == "21":
        return HumanToOrca(scaler, weights, model=model), True
    raise ValueError(name)


def rviz_config(n_extra):
    """retarget_baseline.rviz with one RobotModel display per extra hand (TF prefix cmp<k>)."""
    text = (HERE / "retarget_baseline.rviz").read_text()
    start = text.index("    - Alpha: 0.6\n")
    end = text.index("    - Class: rviz_default_plugins/MarkerArray")
    block = text[start:end]
    blocks = "".join(block.replace("/baseline/robot_description", f"/cmp{k}/robot_description")
                     .replace('TF Prefix: "baseline"', f'TF Prefix: "cmp{k}"')
                     .replace("Name: Baseline (plain IK)", f"Name: Hand {k + 2}") for k in range(n_extra))
    text = text[:start] + blocks + text[end:]
    return text.replace("Distance: 0.85", f"Distance: {0.85 + 0.25 * max(0, n_extra - 1):.2f}")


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
    ap.add_argument("--use21", action="store_true",
                    help="retarget with all 21 landmarks (thumb bones aimed along the human's, (e)) instead of the "
                         "policy's 8 keypoints + the thumb prior (f)")
    ap.add_argument("--thumb-prior", default=str(DEFAULT_THUMB_PRIOR), help="thumb_prior.py output; '' = none")
    ap.add_argument("--no-filter", action="store_true", help="no one-euro filter on the landmarks")
    ap.add_argument("--baseline", nargs="?", const="plain", choices=list(METHODS),
                    help="also show a second hand, beside (grey); default plain (the old fingertip IK)")
    ap.add_argument("--compare", nargs="+", choices=list(METHODS), metavar="METHOD",
                    help="one hand per method, side by side, the first as the main one: " + ", ".join(
                        f"{k} ({v})" for k, v in METHOD_LABELS.items()))
    ap.add_argument("--no-rviz", action="store_true", help="don't start rviz2 (e.g. it is already open)")
    ap.add_argument("--record", help="save the raw landmarks to this .npz on exit (replay with --npz; "
                                     "thumb_prior.py and report-style scripts read it too)")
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
    prior = ThumbPrior.load(a.thumb_prior) if a.thumb_prior and Path(a.thumb_prior).exists() else None
    names = a.compare or [("21" if a.use21 or a.angles else "prior+curl")] + ([a.baseline] if a.baseline else [])
    extra_names = names[1:]

    def make_all(scaler):
        out = [make_method(n, scaler, model, weights, prior) for n in names]
        return out[0], out[1:]

    (rt, use21), extras = make_all(scaler) if scaler else ((None, False), [])
    stats = RetargetStats()
    filt = None if a.no_filter else OneEuro()

    rclpy.init()
    node = rclpy.create_node("retarget_viz")
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    desc = visual_urdf()
    node.create_publisher(String, "/robot_description", latched).publish(String(data=desc))
    greys = ["0.55 0.55 0.6 1", "0.45 0.6 0.85 1", "0.85 0.6 0.45 1", "0.6 0.8 0.55 1", "0.8 0.55 0.8 1"]
    for k in range(len(extra_names)):
        node.create_publisher(String, f"/cmp{k}/robot_description", latched).publish(
            String(data=visual_urdf(greys[k % len(greys)])))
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

    # palm -> cmp<k>/hand_root, so extra hand k's palm sits (k + 1) * BASELINE_OFFSET from the main one
    T_root_palm = model.transform("hand_root", "palm", np.zeros(hand.NUM_JOINTS))
    statics = []
    for k in range(len(extra_names)):
        T = np.eye(4)
        T[:3, 3] = (k + 1) * BASELINE_OFFSET
        statics.append(tf_msg("palm", f"cmp{k}/hand_root", T @ np.linalg.inv(T_root_palm),
                              node.get_clock().now().to_msg()))
    if statics:
        static_tf.sendTransform(statics)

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

    def publish(res, lm_palm, extra_res, hz, lost):
        stamp = node.get_clock().now().to_msg()
        js = JointState()
        js.header.stamp, js.name, js.position = stamp, list(hand.JOINT_NAMES), [float(v) for v in res.q]
        pub_js.publish(js)
        tfs = joint_tfs(res.q, stamp)
        for k, r in enumerate(extra_res):
            tfs += joint_tfs(r.q, stamp, f"cmp{k}/")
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
        tm = marker(4, Marker.TEXT_VIEW_FACING, 0.012, color(1, 1, 1))
        tm.pose.position.z = 0.21
        tm.text = METHOD_LABELS[names[0]]
        ms.markers.append(tm)
        for k, r in enumerate(extra_res):
            t2 = marker(10 + k, Marker.TEXT_VIEW_FACING, 0.012, color(0.8, 0.8, 0.8))
            t2.pose.position.x, t2.pose.position.z = float((k + 1) * BASELINE_OFFSET[0]), 0.21
            err = " ".join(f"{f[0].upper()}{1000 * e:.0f}" for f, e in zip(FINGERS, r.tip_error))
            lim = [hand.JOINT_NAMES[i] for i in np.flatnonzero(r.at_limit) if hand.JOINT_NAMES[i].startswith("thumb")]
            t2.text = f"{METHOD_LABELS[extra_names[k]]}\nerr mm: {err}" + (f"\nlimit: {', '.join(lim)}" if lim else "")
            ms.markers.append(t2)
        pub_mk.publish(ms)

    rviz = None
    if not a.no_rviz:
        cfg = HERE / "retarget.rviz"
        if extra_names:
            import tempfile
            cfg = Path(tempfile.mkstemp(suffix=".rviz")[1])
            cfg.write_text(rviz_config(len(extra_names)))
        rviz = subprocess.Popen(["rviz2", "-d", str(cfg)], start_new_session=True)

    samples, stop = queue.Queue(), threading.Event()
    th = threading.Thread(target=reader, args=(a, samples, stop), daemon=True)
    th.start()
    fit_buf, last, times, rec = [], None, [], []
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
            if a.record:
                rec.append((t, np.full((21, 3), np.nan) if lm is None else lm.copy()))
            if lm is not None and filt is not None:
                lm = filt(lm, t)
            if rt is None:                  # --fit: collect 2 s of hands first
                if lm is not None:
                    fit_buf.append(lm)
                if len(fit_buf) >= 40:
                    scaler = fit_scaler(np.array(fit_buf), model)
                    node.get_logger().info(f"fitted hand scale: palm {scaler.s_palm:.3f}, fingers {scaler.s_finger.round(3)}")
                    (rt, use21), extras = make_all(scaler)
                continue
            lost = lm is None
            if lost:
                if last is None:
                    continue
                res, lm_palm, extra_res = last  # hold the last pose
                if filt is not None:
                    filt.x = None
            else:
                try:
                    res = rt(keypoints8(lm), lm if use21 else None)
                except ValueError:
                    continue
                lm_palm = transform_points(np.linalg.inv(res.T_ref_palm), lm)
                extra_res = [x(keypoints8(lm), lm if u21 else None) for x, u21 in extras]
                stats.add(res, scale=rt.scaler.s_finger)
                last = (res, lm_palm, extra_res)
            now = time.monotonic()
            times = [x for x in times if now - x < 1.0] + [now]
            publish(res, lm_palm, extra_res, len(times), lost)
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
        if a.record and rec:
            t = np.array([r[0] for r in rec])
            np.savez_compressed(a.record, t=t - t[0], landmarks=np.array([r[1] for r in rec]),
                                conf=np.isfinite(np.array([r[1][0, 0] for r in rec])).astype(float))
            print(f"recorded {len(rec)} samples to {a.record}", file=sys.stderr)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

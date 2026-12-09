"""Online check of the camera -> robot base transforms, while tracker_node runs. Subscribes only (commands nothing).

    cd packages/deploy
    ROS_DOMAIN_ID=7 pixi run -e hw python tools/check_frames.py [--cams oak_1]   # default: station.yaml vision.cameras

Shows both camera images with, drawn from the ROBOT frame back into each image through the station calibration
(cam_world_calib.json + world_base_calib.json, the same CameraModel the tracker lifts with):
- the tracked object points (contract.OBJECT_POINTS, robot base frame), one colour per object;
- the measured end-effector pose (contract.ARM_POSE, from the Franka controller, independent of the cameras)
  as a dot + 5 cm axes (x red, y green, z blue), and the robot base origin;
- the arm.workspace box (station.yaml) and the table plane height.
If the transforms are right, the object dots sit on the objects in BOTH images, and the end-effector dot sits on
the flange (the hand's mount) wherever the arm is. A wrong T_base_world shifts both the same way in both views;
a wrong T_world_cam of one camera shows only in that camera.

- while policy_node runs or previews (POLICY_DEBUG): the robot's current keypoints (white, wrist-knuckle triangle),
  the policy's predicted chunk as a path per keypoint (fading: yellow = soon, purple = 3 s ahead), the blended
  target keypoints (green) and the flange command as axes labelled "cmd" (next to the measured "ee").
Text (window + terminal every 2 s): per object the number of valid slots, centroid, z range (the bottom should be
near the table, z_table = world z 0 in the base frame), and the end effector's offset to each centroid (put the
flange right above an object: dx, dy should be ~0). Quit with q in the window or q + Enter in the terminal.
"""
import argparse
import json
import threading
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState, PointCloud2
from std_msgs.msg import String

from calibrate import live
from deploy import config as cfg
from deploy.ros_util import SENSOR_QOS, image_to_numpy, points_from_msg, pose_from_msg, stamp_to_sec
from deploy.vision.camera_model import load_cameras
from kinematics import contract, hand
from kinematics.hand_points import RobotHand

COLOURS = [(0, 200, 255), (255, 120, 0), (0, 255, 0), (255, 0, 255)]   # BGR per obj_id
SCALE = 0.75                                                           # display scale of each camera view


def quat_to_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Listener(Node):
    def __init__(self, names):
        super().__init__("check_frames")
        self.lock = threading.Lock()
        self.images, self.points, self.pose, self.policy, self.hand_q = {}, None, None, None, None
        for c in names:
            self.create_subscription(Image, contract.camera_color(c), self.on_image(c), SENSOR_QOS)
        self.create_subscription(PointCloud2, contract.OBJECT_POINTS, self.on_points, 5)
        self.create_subscription(PoseStamped, contract.ARM_POSE, self.on_pose, 10)
        self.create_subscription(String, contract.POLICY_DEBUG, self.on_policy, 5)
        self.create_subscription(JointState, contract.HAND_STATE, self.on_hand, 5)

    def on_image(self, cam):
        def cb(msg):
            with self.lock:
                self.images[cam] = msg
        return cb

    def on_points(self, msg):
        xyz, oid = points_from_msg(msg)
        with self.lock:
            self.points = (time.time(), stamp_to_sec(msg.header.stamp), msg.header.frame_id, xyz, oid)

    def on_pose(self, msg):
        p, q = pose_from_msg(msg)
        with self.lock:
            self.pose = (time.time(), msg.header.frame_id, p, q)

    def on_policy(self, msg):
        d = json.loads(msg.data)
        with self.lock:
            self.policy = (time.time(), d)

    def on_hand(self, msg):
        q = hand.reorder(msg.name, msg.position)
        with self.lock:
            self.hand_q = q

    def snapshot(self):
        with self.lock:
            return dict(self.images), self.points, self.pose, self.policy, self.hand_q


def draw_points(img, cam, P, colour, r=2):
    uv = cam.project(cam.from_base(P)) * SCALE
    for u, v in uv[np.isfinite(uv).all(1)]:
        cv2.circle(img, (int(u), int(v)), r, colour, -1, cv2.LINE_AA)
    return uv


def draw_line(img, cam, a, b, colour, thick=1):
    """Line between two base-frame points (sampled, so lens distortion bends it like the image does)."""
    P = np.linspace(a, b, 20)
    uv = cam.project(cam.from_base(P)) * SCALE
    ok = np.isfinite(uv).all(1)
    if ok.sum() >= 2:
        cv2.polylines(img, [uv[ok].astype(np.int32)], False, colour, thick, cv2.LINE_AA)


def draw_axes(img, cam, origin, R, length, label=None):
    for k, col in enumerate([(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
        draw_line(img, cam, origin, origin + R[:, k] * length, col, 2)
    uv = draw_points(img, cam, origin[None], (255, 255, 255), 5)[0]
    if label and np.isfinite(uv).all():
        cv2.putText(img, label, (int(uv[0]) + 8, int(uv[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)


def draw_box(img, cam, ws, colour):
    (x0, x1), (y0, y1), (z0, z1) = ws["x"], ws["y"], ws["z"]
    c = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    for i in range(8):
        for j in range(i + 1, 8):
            if np.sum(c[i] != c[j]) == 1:
                draw_line(img, cam, c[i], c[j], colour)


def draw_policy(img, cam, d):
    """The policy's output (POLICY_DEBUG dict) in one camera view."""
    if "chunk" in d:
        C = np.asarray(d["chunk"])                      # (t_out, K, 3)
        n = len(C)
        for k in range(C.shape[1]):
            uv = cam.project(cam.from_base(C[:, k])) * SCALE
            for i in range(n - 1):
                if np.isfinite(uv[i:i + 2]).all():
                    a = i / max(1, n - 2)                # 0 = next tick, 1 = end of the chunk
                    col = (int(255 * a), int(255 * (1 - a)), int(255 * (1 - a) + 128 * a))   # BGR yellow -> purple
                    cv2.line(img, tuple(uv[i].astype(int)), tuple(uv[i + 1].astype(int)), col,
                             2 if k >= 5 else 1, cv2.LINE_AA)
    if "keypoints_now" in d:
        P = np.asarray(d["keypoints_now"])
        draw_points(img, cam, P, (255, 255, 255), 4)
        if len(P) >= 8:
            for a, b in ((5, 6), (6, 7), (7, 5)):
                draw_line(img, cam, P[a], P[b], (255, 255, 255), 1)
    if "target" in d:
        draw_points(img, cam, np.asarray(d["target"]), (0, 255, 0), 4)
    if "cmd_pos" in d:
        draw_axes(img, cam, np.asarray(d["cmd_pos"]), quat_to_R(d["cmd_quat"]), 0.05, "cmd")


def policy_lines(policy):
    if policy is None:
        return [f"no {contract.POLICY_DEBUG} (policy_node running? send preview on {contract.POLICY_COMMAND})"]
    t_rx, d = policy
    s = f"policy: {d.get('status')}, {time.time() - t_rx:.1f} s old"
    if "infer_ms" in d:
        s += f", inference {d['infer_ms']:.0f} ms, {d.get('n_obj_valid', 0):.0f} object slots valid"
    if "obj_age_s" in d:
        s += f", object points {d['obj_age_s']:.2f} s old"
    lines = [s]
    if "step_mm" in d:
        s = (f"  flange command: step {d['step_mm']:.0f} mm / {d['step_deg']:.1f} deg from the measured flange"
             + (", CLIPPED to arm.workspace" if d.get("clipped") else ""))
        if "wrist_deg" in d:
            s += f", ORCA wrist {d['wrist_deg']:+.0f} deg"
        lines.append(s)
    if "tip_err_mm" in d:
        lines.append("  fingertip IK error (thumb..pinky) " + " ".join(f"{e:.0f}" for e in d["tip_err_mm"]) + " mm")
    if "chunk" in d and "keypoints_now" in d:
        C, P = np.asarray(d["chunk"]), np.asarray(d["keypoints_now"])
        lines.append(f"  predicted wrist travel over the chunk {100 * np.linalg.norm(C[-1, 5] - P[5]):.1f} cm, "
                     f"first step {1000 * np.linalg.norm(C[0, 5] - P[5]):.0f} mm")
    return lines


def start_lines(robot, pose, hand_q):
    """How well the arm + ORCA pose matches what the policy's arm/wrist split expects at a start: the palm level with
    the ORCA wrist at the held angle. A mismatch makes the first policy command rotate the flange by about that much."""
    if pose is None or hand_q is None or np.isnan(hand_q).any():
        return [f"start check: needs {contract.ARM_POSE} and {contract.HAND_STATE} (hand_node)"]
    _, _, p, q = pose
    T = robot.triangle_pose(robot.keypoints(p, q, hand_q, human=False))
    pitch = np.degrees(robot.pitch_from_triangle(T))
    w_meas = np.degrees(hand_q[robot.wrist_index])
    w_split = np.degrees(robot.split_pitch(np.deg2rad(pitch))[0])
    ok = abs(w_meas - w_split) < 5
    return [f"start check: palm {pitch:+.0f} deg below level (fingertips down +), ORCA wrist {w_meas:+.0f} deg, the split "
            f"wants {w_split:+.0f} deg -> {'OK' if ok else f'mismatch {w_split - w_meas:+.0f} deg: tilt the hand until the palm is level'}"
            + f", palm at {np.round(T[:3, 3], 3).tolist()} m"]


def summary(points, pose, prompts, z_table):
    lines = []
    now = time.time()
    if points is None:
        lines.append(f"no {contract.OBJECT_POINTS} yet (tracker_node running + init sent?)")
    else:
        t_rx, _, frame, xyz, oid = points
        lines.append(f"object points: frame '{frame}', {now - t_rx:.1f} s old")
        for k, name in enumerate(prompts):
            m = (oid == k)
            P = xyz[m & np.isfinite(xyz).all(1)]
            if not len(P):
                lines.append(f"  {name}: 0/{m.sum()} valid")
                continue
            c = np.median(P, 0)
            lo, hi = np.percentile(P[:, 2], [5, 95])
            ext = np.percentile(P, 95, 0) - np.percentile(P, 5, 0)
            s = (f"  {name}: {len(P)}/{m.sum()} valid, centre [{c[0]:+.3f} {c[1]:+.3f} {c[2]:+.3f}] m, "
                 f"z {lo:+.3f}..{hi:+.3f} (bottom {100 * (lo - z_table):+.1f} cm above table), "
                 f"extent {np.round(100 * ext, 1).tolist()} cm")
            if pose is not None:
                d = pose[2] - c
                s += f", ee - centre [{100 * d[0]:+.1f} {100 * d[1]:+.1f} {100 * d[2]:+.1f}] cm"
            lines.append(s)
    if pose is None:
        lines.append(f"no {contract.ARM_POSE} (Franka controller on domain 7?)")
    else:
        t_rx, frame, p, _ = pose
        lines.append(f"end effector: frame '{frame}', [{p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}] m, {now - t_rx:.1f} s old"
                     + ("" if frame == contract.ARM_FRAME else f"  WARNING frame != {contract.ARM_FRAME}"))
    return lines


def main():
    ap = argparse.ArgumentParser(description="camera views with the robot-frame overlays")
    ap.add_argument("--cams", nargs="+", choices=contract.CAMERAS, help="cameras to show (default: vision.cameras)")
    args = ap.parse_args()
    conf = cfg.load()
    vc, cc = conf["vision"], conf["cameras"]
    names = list(args.cams or vc.get("cameras") or contract.CAMERAS)
    size = (cc["width"], cc["height"])
    try:
        cams = load_cameras(cfg.resolve(cc["cam_world_calib"]), cfg.resolve(cc["world_base_calib"]), names, size,
                            vc.get("depth_correction", True), tuple(vc.get("z_range_m", (0.15, 1.5))))
    except ValueError as e:      # calibration for another sensor mode: show the plain images, no robot-frame overlays
        print(f"WARNING: {e}\n  -> showing the camera images without the robot-frame overlays")
        cams = {}
    T_base_world = np.array(json.loads(cfg.resolve(cc["world_base_calib"]).read_text())["T_base_world"])
    z_table = float(T_base_world[2, 3])        # world z = 0 (the table, board surface - z_mm) in the base frame
    prompts = list(vc["prompts"])
    robot = RobotHand(conf["arm"]["T_flange_mount"], wrist_q=np.deg2rad(conf["policy"]["retarget"]["wrist_deg"]))
    ws = conf["arm"]["workspace"]
    for n, c in cams.items():
        print(f"{n}: camera at {np.round(c.T_base_cam[:3, 3], 3).tolist()} m in the base frame")
    print(f"table plane at z = {z_table:+.3f} m in the base frame")

    rclpy.init()
    node = Listener(names)
    spin = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin.start()
    last_print = 0.0
    W, H = int(size[0] * SCALE), int(size[1] * SCALE)
    try:
        while rclpy.ok():
            images, points, pose, policy, hand_q = node.snapshot()
            tiles = []
            for n in names:
                msg = images.get(n)
                if msg is None:
                    img = np.zeros((H, W, 3), np.uint8)
                    cv2.putText(img, f"{n}: no image (oak_node?)", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (255, 255, 255), 2, cv2.LINE_AA)
                    tiles.append(img)
                    continue
                rgb = image_to_numpy(msg)
                img = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (W, H))
                cam = cams.get(n)
                if cam is None:
                    cv2.putText(img, f"{n}: NOT CALIBRATED for {size[0]}x{size[1]}: no overlays (run calib-cams)",
                                (15, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                    cv2.putText(img, n, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
                    tiles.append(img)
                    continue
                draw_box(img, cam, ws, (160, 160, 160))
                draw_axes(img, cam, np.zeros(3), np.eye(3), 0.1, "base")
                if points is not None:
                    _, _, _, xyz, oid = points
                    for k in np.unique(oid):
                        P = xyz[(oid == k) & np.isfinite(xyz).all(1)]
                        if len(P):
                            draw_points(img, cam, P, COLOURS[int(k) % len(COLOURS)])
                if pose is not None:
                    draw_axes(img, cam, pose[2], quat_to_R(pose[3]), 0.05, "ee")
                if policy is not None and time.time() - policy[0] < 2.0:
                    draw_policy(img, cam, policy[1])
                cv2.putText(img, n, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
                tiles.append(img)
            view = np.hstack(tiles)
            lines = summary(points, pose, prompts, z_table) + start_lines(robot, pose, hand_q) + policy_lines(policy)
            band = np.zeros((22 * len(lines) + 12, view.shape[1], 3), np.uint8)
            for i, s in enumerate(lines):
                cv2.putText(band, s, (10, 22 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                            cv2.LINE_AA)
            cv2.imshow("check frames (robot base frame -> images)", np.vstack([view, band]))
            if time.time() - last_print > 2.0:
                last_print = time.time()
                print("\n".join(lines) + "\n", flush=True)
            if live.read_key() == "quit":
                break
            time.sleep(0.03)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

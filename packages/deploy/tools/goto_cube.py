"""Move the hand above the tracked cube and stop there (through policy_node's `goto`, like Home).

Track the objects in the station GUI first ("Track objects"). Then:

    cd packages/deploy
    ROS_DOMAIN_ID=7 pixi run --as-is -e station python tools/goto_cube.py              # asks before moving
    ROS_DOMAIN_ID=7 pixi run --as-is -e station python tools/goto_cube.py --dry-run    # only print the target

The target keeps the current flange orientation and finger joints and moves the flange so that the fingertips'
mean is above the cube's centroid (object 0 = vision.prompts[0]) with the lowest fingertip --hover m above the
cube's top. Its keypoints come from the same RobotHand model as the policy (arm.T_flange_mount). The flange must be
inside arm.workspace (policy_node refuses otherwise). Afterwards it prints how far the arm stayed from the target
and each Panda joint's distance to its limit.

The cube centroid is from one camera's side of the cube: expect it ~1-2 cm towards the camera.
"""
import argparse
import json
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import String

from deploy import config as cfg
from deploy.ros_util import LATCHED_QOS, points_from_msg, pose_from_msg
from kinematics import contract, hand
from kinematics.hand_points import RobotHand

LIM_DEG = np.array([[-166, 166], [-101, 101], [-166, 166], [-176, -4], [-166, 166], [-1, 215], [-166, 166]])


class Probe(Node):
    def __init__(self):
        super().__init__("goto_cube")
        self.arm = self.hand_q = self.objects = None
        self.state, self.joints = {}, {}
        self.create_subscription(PoseStamped, contract.ARM_POSE, lambda m: setattr(self, "arm", pose_from_msg(m)), 10)
        self.create_subscription(JointState, contract.HAND_STATE,
                                 lambda m: setattr(self, "hand_q", hand.reorder(m.name, m.position)), 10)
        self.create_subscription(PointCloud2, contract.OBJECT_POINTS,
                                 lambda m: setattr(self, "objects", points_from_msg(m)), 5)
        self.create_subscription(String, contract.POLICY_STATE, lambda m: self.state.update(json.loads(m.data)),
                                 LATCHED_QOS)
        self.create_subscription(JointState, contract.ARM_JOINT_STATE,
                                 lambda m: self.joints.update(dict(zip(m.name, m.position))), 10)
        self.cmd = self.create_publisher(String, contract.POLICY_COMMAND, 10)

    def spin_for(self, s, until=None):
        t = time.time()
        while time.time() - t < s:
            rclpy.spin_once(self, timeout_sec=0.05)
            if until is not None and until():
                return True
        return False


def joint_report(joints):
    q = [joints.get(f"right_joint{i}") for i in range(1, 8)]
    if None in q:
        return "  (no arm joint states)"
    q = np.degrees(q)
    lines = []
    for i, v in enumerate(q):
        m = min(v - LIM_DEG[i, 0], LIM_DEG[i, 1] - v)
        lines.append(f"  joint {i + 1}: {v:7.1f} deg, {m:5.1f} deg from its limit" + ("   <-- near limit" if m < 10 else ""))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hover", type=float, default=0.05, help="lowest fingertip this far above the cube's top (m)")
    ap.add_argument("--min-z", type=float, default=0.10,
                    help="the lowest fingertip never goes below this height in the base frame (m), whatever the "
                         "tracker says (the cube is ~5.7 cm tall)")
    ap.add_argument("--object", type=int, default=0, help="object index (vision.prompts order), default 0 = cube")
    ap.add_argument("--dry-run", action="store_true", help="print the target, send nothing")
    ap.add_argument("--yes", action="store_true", help="don't ask before moving")
    ap.add_argument("--timeout", type=float, default=30.0)
    a = ap.parse_args()

    conf = cfg.load()
    ac = conf["arm"]
    robot = RobotHand(ac["T_flange_mount"])
    ws = ac["workspace"]
    lo = np.array([ws["x"][0], ws["y"][0], ws["z"][0]])
    hi = np.array([ws["x"][1], ws["y"][1], ws["z"][1]])

    rclpy.init()
    n = Probe()
    ok = n.spin_for(5, lambda: n.arm is not None and n.hand_q is not None and n.objects is not None and n.state)
    if not ok:
        missing = [k for k, v in (("arm pose", n.arm), ("hand joints", n.hand_q), ("object points", n.objects),
                                  ("policy_node state", n.state or None)) if v is None]
        raise SystemExit(f"no {', '.join(missing)} after 5 s (is the station running, objects tracked?)")

    xyz, ids = n.objects
    P = xyz[(ids == a.object) & np.isfinite(xyz).all(1)]
    names = (conf.get("vision") or {}).get("prompts") or []
    name = names[a.object] if a.object < len(names) else f"object {a.object}"
    if len(P) < 10:
        raise SystemExit(f"{name}: only {len(P)} tracked points")
    centroid, top = P.mean(0), np.percentile(P[:, 2], 95)

    pos, quat = n.arm
    kp = robot.keypoints(pos, quat, n.hand_q, human=False)
    tips = kp[:5]
    # move the flange by the same vector the fingertips must move (orientation and fingers unchanged)
    want_mean_xy = centroid[:2]
    want_low_z = max(top + a.hover, a.min_z)
    if top < -0.01 or top > 0.15:
        print(f"WARNING: the tracked {name} top is at z = {top:.3f} m (a cube on the table: ~0.057 m): the tracking or "
              f"depth is off. Re-run Track objects. The fingertips stay at z >= {a.min_z:.2f} m.")
    shift = np.array([want_mean_xy[0] - tips[:, 0].mean(), want_mean_xy[1] - tips[:, 1].mean(),
                      want_low_z - tips[:, 2].min()])
    target = pos + shift
    inside = bool(np.all(target >= lo) and np.all(target <= hi))

    print(f"{name}: {len(P)} points, centroid {np.round(centroid, 3)} m, top z {top:.3f} m")
    print(f"flange now    {np.round(pos, 3)}  ->  target {np.round(target, 3)}  (move {1e3 * np.linalg.norm(shift):.0f} mm, "
          f"orientation and fingers unchanged)")
    print(f"fingertips' mean will be above the {name} centroid, lowest fingertip at z = {want_low_z:.3f} m "
          f"({1e2 * (want_low_z - top):.1f} cm above the tracked top)")
    print("joints now:\n" + joint_report(n.joints))
    if not inside:
        raise SystemExit(f"target outside arm.workspace (x {ws['x']}, y {ws['y']}, z {ws['z']}): not sending")
    if a.dry_run:
        return
    if n.state.get("status") not in ("idle", "fault"):
        raise SystemExit(f"policy_node is {n.state.get('status')}: Stop it first")
    if not a.yes and input("Move the robot there? [y/N] ").strip().lower() != "y":
        print("not sent")
        return

    q = hand.clamp_rad(np.asarray(n.hand_q, dtype=np.float64))
    n.state.clear()
    n.cmd.publish(String(data="goto " + json.dumps({"pos": np.round(target, 5).tolist(),
                                                   "quat": np.round(quat, 6).tolist(),
                                                   "hand_q": np.round(q, 5).tolist()})))
    n.spin_for(2, lambda: n.state.get("message", "").startswith("goto"))
    msg = n.state.get("message", "")
    if not msg.startswith("goto: ok") and "reached" not in msg:
        raise SystemExit(f"policy_node: {msg or 'no answer'}")
    print("moving ...")
    reached = n.spin_for(a.timeout, lambda: "reached" in n.state.get("message", ""))
    n.spin_for(0.5)
    err = 1e3 * np.linalg.norm(n.arm[0] - target)
    print(("reached" if reached else f"NOT reached after {a.timeout:.0f} s (policy_node still homing: press Stop)") +
          f": flange {err:.1f} mm from the target")
    kp = robot.keypoints(*n.arm, n.hand_q, human=False)
    print(f"fingertips' mean {np.round(kp[:5].mean(0), 3)}, lowest fingertip {kp[:5, 2].min():.3f} m "
          f"({1e2 * (kp[:5, 2].min() - top):.1f} cm above the {name} top)")
    print("joints:\n" + joint_report(n.joints))
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

"""Record a hand posture (and where the tracked cube sits in the palm) for the scripted grasp. Listens only.

Shape the hand by hand (Torque off in the station GUI) or put the object in it, then:

    cd packages/deploy
    ROS_DOMAIN_ID=7 pixi run --as-is -e station python tools/read_hand_pose.py --name grasp
    ROS_DOMAIN_ID=7 pixi run --as-is -e station python tools/read_hand_pose.py --name open

Averages the hand joints over --seconds and writes them (deg, kinematics.hand.JOINT_NAMES order) under `name` in
config/grasp_poses.yaml (other entries kept). If the arm pose and the tracker's object points are there too, it also
stores the tracked object's centroid in the palm frame (palm frame: +z along the fingers, +x index -> pinky, +y out
of the palm), i.e. where the object sits relative to the hand in this posture.
"""
import argparse
import time

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState, PointCloud2

from deploy import config as cfg
from deploy.ros_util import points_from_msg, pose_from_msg
from kinematics import contract, hand
from kinematics.hand_points import RobotHand, transform_points


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True, help="posture name, e.g. grasp or open")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--object", type=int, default=0, help="object index (vision.prompts order), default 0 = cube")
    ap.add_argument("--out", default="config/grasp_poses.yaml")
    ap.add_argument("--dry-run", action="store_true", help="print only, don't write the file")
    a = ap.parse_args()

    rclpy.init()
    n = Node("read_hand_pose")
    Q, s = [], {}
    n.create_subscription(JointState, contract.HAND_STATE, lambda m: Q.append(hand.reorder(m.name, m.position)), 50)
    n.create_subscription(PoseStamped, contract.ARM_POSE, lambda m: s.update(arm=pose_from_msg(m)), 10)
    n.create_subscription(PointCloud2, contract.OBJECT_POINTS, lambda m: s.update(obj=points_from_msg(m)), 5)
    t = time.time()
    while time.time() - t < a.seconds:
        rclpy.spin_once(n, timeout_sec=0.02)
    if not Q:
        raise SystemExit("no hand joint states: is hand_node running (and ROS_DOMAIN_ID right)?")
    Q = np.array(Q)
    q = np.nanmean(Q, 0)
    spread = np.degrees(np.nanmax(Q, 0) - np.nanmin(Q, 0))
    entry = {"joints_deg": {j: round(float(np.degrees(v)), 2) for j, v in zip(hand.JOINT_NAMES, q)}}
    print(f"{len(Q)} hand samples over {a.seconds:.1f} s")
    for j, v, sp in zip(hand.JOINT_NAMES, np.degrees(q), spread):
        print(f"  {j:12s} {v:7.1f} deg" + (f"   (moved {sp:.1f} deg while reading)" if sp > 2 else ""))

    conf = cfg.load()
    if "arm" in s and "obj" in s:
        robot = RobotHand(conf["arm"]["T_flange_mount"])
        T_base_palm = robot.palm_pose(*s["arm"], q)
        xyz, ids = s["obj"]
        P = xyz[(ids == a.object) & np.isfinite(xyz).all(1)]
        if len(P) >= 10:
            c_palm = transform_points(np.linalg.inv(T_base_palm), P.mean(0)[None])[0]
            entry["object_in_palm_m"] = [round(float(v), 4) for v in c_palm]
            entry["object_points"] = int(len(P))
            kp = robot.keypoints(*s["arm"], q, human=False)
            print(f"tracked object {a.object}: {len(P)} points, centroid in the palm frame {np.round(c_palm, 3)} m "
                  f"(+z along the fingers, +x index->pinky, +y out of the palm); "
                  f"fingertips' mean {1e3 * np.linalg.norm(kp[:5].mean(0) - P.mean(0)):.0f} mm from it")
        else:
            print(f"object {a.object}: only {len(P)} tracked points: no object position stored")
    else:
        print("no arm pose or object points: joints only")

    if a.dry_run:
        return
    path = cfg.resolve(a.out)
    data = yaml.safe_load(path.read_text()) if path.exists() else None
    data = data or {}
    data[a.name] = entry
    path.write_text("# hand postures for the scripted grasp (tools/read_hand_pose.py), deg, kinematics.hand.JOINT_NAMES\n"
                    + yaml.safe_dump(data, sort_keys=False))
    print(f"saved '{a.name}' to {path}")


if __name__ == "__main__":
    main()

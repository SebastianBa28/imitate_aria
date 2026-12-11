"""Run the policy of a running ROS sim (pixi run -e sim-policy sim-dec9-*) from demo starts and report what it does,
the way the setup window's Load demo start + Run policy would: objects and arm at the demo's start (/sim/objects,
/sim/setup), the camera sampled again (/sim/camera, tagged), then reset / live / start, --seconds of policy.

Per start: whether the policy started, how close the hand got to the cube (the flange, and the nearest fingertip
target of the policy, which the arm tracks to ~1 mm, to the cube's true centre), the
first contact of the hand with the cube, how high the cube went, and where it ended relative to the tray (the true
centres, sim_node /sim/state "objects").

    cd packages/deploy
    ROS_DOMAIN_ID=42 pixi run -e sim-policy python ../sim/experiments/eval_starts.py --episodes 4 14 24 34 44
"""
import argparse
import json
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rcl_interfaces.msg import Log
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String

from deploy import config as cfg
from deploy.ros_util import LATCHED_QOS, points_from_msg
from imitate_common import contract


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, nargs="+", default=[4, 14, 24, 34, 44])
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--chunk", help='chunk settings sent before each start (POLICY_CHUNK), e.g. \'{"execute_steps": 30}\'')
    ap.add_argument("--out", help="append the results (JSON lines) here")
    a = ap.parse_args()

    conf = cfg.load()
    demos = {e["episode"]: e for e in json.loads(cfg.resolve(conf["sim"]["demo_layouts"]).read_text())["episodes"]}
    from deploy.sim_controls import palm_rpy
    from imitate_common.transforms import quat_to_matrix
    from sim.camera import SimCamera
    T_bw = np.array(json.loads(cfg.resolve(conf["cameras"]["calibration"]).read_text())["T_base_world"])
    cam = SimCamera.from_conf(conf, T_bw[2, 3])
    side = {"on": True, "pos": cam.pos.tolist(), "target": cam.target[:2].tolist(), "hfov_deg": cam.hfov}

    rclpy.init()
    n = rclpy.create_node("eval_starts")
    sim, logs, arm = {}, [], {"p": None}
    n.create_subscription(String, "/sim/state", lambda m: sim.update(json.loads(m.data)), LATCHED_QOS)
    n.create_subscription(Log, "/rosout", lambda m: logs.append((time.time(), m.name, m.msg))
                          if m.name in ("policy_node", "sim_node") else None, 100)
    n.create_subscription(PoseStamped, contract.ARM_POSE,
                          lambda m: arm.__setitem__("p", np.array([m.pose.position.x, m.pose.position.y,
                                                                   m.pose.position.z])), 10)
    kp = {"tips": None}
    n.create_subscription(PointCloud2, contract.POLICY_KEYPOINTS,
                          lambda m: kp.__setitem__("tips", (lambda x: x[0][x[1] < 5])(points_from_msg(m))), 10)
    cmd = n.create_publisher(String, contract.POLICY_COMMAND, 10)
    chunk_pub = n.create_publisher(String, contract.POLICY_CHUNK, 10)
    pub = {k: n.create_publisher(String, f"/sim/{k}", 10) for k in ("objects", "setup", "camera")}

    def spin(s):
        end = time.time() + s
        while time.time() < end:
            rclpy.spin_once(n, timeout_sec=0.02)

    spin(1.0)
    policy = conf["policy"]["checkpoint"]
    for ep in a.episodes:
        e = demos[ep]
        cmd.publish(String(data="stop"))
        spin(0.5)
        objs = [[*e["cube"]["xy"], e["cube"]["yaw"]], [*e["tray"]["xy"], e["tray"]["yaw"]]]
        rpy = palm_rpy(quat_to_matrix(e["palm_start_quat"]))
        pub["objects"].publish(String(data=json.dumps(objs)))
        pub["setup"].publish(String(data=json.dumps({"palm": e["palm_start"], "rpy": rpy})))
        spin(2.5)
        tag = f"eval {ep} {time.time():.3f}"
        pub["camera"].publish(String(data=json.dumps({**side, "id": tag})))
        t0 = time.time()
        while sim.get("camera_done") != tag and time.time() - t0 < 30:
            spin(0.1)
        cube0 = np.array(sim["objects"][0])
        tray0 = np.array(sim["objects"][1])
        n_logs = len(logs)
        cmd.publish(String(data="reset"))
        spin(0.3)
        if a.chunk:
            chunk_pub.publish(String(data=a.chunk))
            spin(0.3)
        for c in ("live", "start"):
            cmd.publish(String(data=c))
            spin(0.3)
        t_start = time.time()
        started = None
        dmin, tmin, zmax, touch, trace = 9.0, 9.0, cube0[2], None, []
        while time.time() - t_start < a.seconds:
            spin(0.2)
            for t, name, msg in logs[n_logs:]:
                if started is None and name == "policy_node" and msg.startswith("start:"):
                    started = msg
                if touch is None and name == "sim_node" and msg.startswith("contact:") and "rubiks cube" in msg \
                        and "table" not in msg:
                    touch = (round(t - t_start, 1), msg[len("contact: "):])
            n_logs = len(logs)
            cube = np.array(sim["objects"][0])
            zmax = max(zmax, cube[2])
            if arm["p"] is not None:
                dmin = min(dmin, float(np.linalg.norm(arm["p"] - cube)))
            if kp["tips"] is not None and len(kp["tips"]):
                tmin = min(tmin, float(np.linalg.norm(kp["tips"] - cube, axis=1).min()))
                trace.append(np.round(arm["p"], 3).tolist())
        cmd.publish(String(data="stop"))
        spin(0.5)
        cube1 = np.array(sim["objects"][0])
        r = {"policy": policy, "chunk": a.chunk, "episode": ep, "stem": e["stem"], "started": started,
             "flange_min_to_cube_cm": round(dmin * 100, 1), "fingertip_target_min_to_cube_cm": round(tmin * 100, 1), "first_cube_contact": touch,
             "cube_lift_cm": round((zmax - cube0[2]) * 100, 1),
             "cube_moved_cm": round(float(np.linalg.norm((cube1 - cube0)[:2])) * 100, 1),
             "cube_end_to_tray_cm": round(float(np.linalg.norm((cube1 - tray0)[:2])) * 100, 1),
             "flange_start": trace[0] if trace else None, "flange_end": trace[-1] if trace else None}
        print(json.dumps(r), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
    rclpy.shutdown()


if __name__ == "__main__":
    main()

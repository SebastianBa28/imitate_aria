"""Bag of a scripted excitation (ROBOT_RECORDING.md) -> <recording>/arm.npz, cut into the Start..Stop runs.
Needs rosbag2_py (any station pixi env):  python extract.py ../recordings/arm_dec10"""
import json
import sys

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

rec = sys.argv[1].rstrip("/")
r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=f"{rec}/bag", storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
want = ("/right/arm/end_effector_pose_cmd", "/right/arm/end_effector_pose", "/paco/joint_states", "/policy/metrics")
types = {t.name: get_message(t.type) for t in r.get_all_topics_and_types() if t.name in want}
D = {k: [] for k in want}
while r.has_next():
    n, raw, t = r.read_next()
    if n in types:
        D[n].append((t * 1e-9, deserialize_message(raw, types[n])))
t0 = min(v[0][0] for v in D.values())


def poses(key):
    out = []
    for t, m in D[key]:
        p, q = m.pose.position, m.pose.orientation
        out.append([t - t0, p.x, p.y, p.z, q.x, q.y, q.z, q.w])
    return np.array(out)


names = [f"right_joint{i}" for i in range(1, 8)]
joints = np.array([[t - t0, *[m.position[list(m.name).index(n)] for n in names]]
                   for t, m in D["/paco/joint_states"] if all(n in m.name for n in names)])
met = [(t - t0, json.loads(m.data)) for t, m in D["/policy/metrics"]]
runs, cur = [], None
for t, d in met:
    if d["status"] == "running":
        cur = cur or []
        cur.append((t, d.get("policy.seg", -1), d.get("policy.progress", 0)))
    elif cur:
        runs.append(np.array(cur))
        cur = None
if cur:
    runs.append(np.array(cur))
out = {"cmd": poses(want[0]), "pose": poses(want[1]), "joints": joints}
for i, run in enumerate(runs):
    out[f"run{i}"] = run                  # (t, segment, progress) per policy tick
np.savez(f"{rec}/arm.npz", **out)
print({k: v.shape for k, v in out.items()}, [(round(x[0, 0], 1), round(x[-1, 0], 1)) for x in runs])

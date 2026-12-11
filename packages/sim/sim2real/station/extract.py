"""A test session's bag -> one log per run (Start .. end of the plan or Stop), in s2r_common.LOG_KEYS.

    cd ~/imitate_aria/packages/deploy
    pixi run --as-is -e pose bash -c "source $S2R/station/franka_env.sh && python $S2R/station/extract.py $REC/bag_<name> <test>"
    # -> $REC/<name>_real[_k].npz (franka_env.sh: without it the Franka state can't be decoded)

Times are seconds from the run's first policy tick. The cube / tray poses come from the tracker's slots (Kabsch onto
config/meshes/<obj>_points.npy), when the bag has /tracker/object_points.
"""
import json
import sys
from pathlib import Path

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s2r_common import mat_to_quat, object_pose  # noqa: E402

from kinematics import contract, hand  # noqa: E402

bag, test = Path(sys.argv[1]), sys.argv[2]
r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
types = {}
for t in r.get_all_topics_and_types():
    try:
        types[t.name] = get_message(t.type)
    except (ModuleNotFoundError, AttributeError, ValueError):
        print(f"skipping {t.name}: type {t.type} not available in this env")
D = {k: [] for k in types}
while r.has_next():
    n, raw, t = r.read_next()
    if n in types:
        D[n].append((t * 1e-9, deserialize_message(raw, types[n])))


def poses(topic):
    return (np.array([t for t, _ in D.get(topic, [])]),
            np.array([[m.pose.position.x, m.pose.position.y, m.pose.position.z, m.pose.orientation.x,
                       m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w] for _, m in D.get(topic, [])]))


def joints(topic, field="position"):
    out_t, out = [], []
    for t, m in D.get(topic, []):
        v = getattr(m, field)
        if len(v) == len(m.name):
            out_t.append(t)
            out.append(hand.reorder(m.name, v))
    return np.array(out_t), np.array(out)


ta, arm_cmd = poses(contract.ARM_POSE_CMD)
tp, arm_pose = poses(contract.ARM_POSE)
th_cmd, hand_cmd = joints(contract.HAND_COMMAND)
th, hand_q = joints(contract.HAND_STATE)
_, hand_qd = joints(contract.HAND_STATE, "velocity")
th_e, hand_effort = joints(contract.HAND_STATE, "effort")
if len(th_e) != len(th):
    hand_effort = np.full_like(hand_q, np.nan)
tq, arm_q = [], []
for t, m in D.get(contract.ARM_JOINT_STATE, []):
    if all(n in m.name for n in contract.ARM_JOINT_NAMES):
        tq.append(t)
        arm_q.append([m.position[list(m.name).index(n)] for n in contract.ARM_JOINT_NAMES])
tf, fext, mode = [], [], []
for t, m in D.get(contract.ARM_ROBOT_STATE, []):
    tf.append(t)
    fext.append(np.array(m.o_f_ext_hat_k))
    mode.append(m.robot_mode)
ticks = []
for t, m in D.get(contract.POLICY_METRICS, []):
    d = json.loads(m.data)
    ticks.append((t, d))

# objects: cube / tray pose per tracker message
cube, tray, to = [], [], []
if contract.OBJECT_POINTS in D:
    from sensor_msgs_py import point_cloud2
    mesh = Path("config/meshes")
    mp = [np.load(mesh / f"{n}_points.npy").astype(float) for n in ("cube", "tray")]
    heights = (0.0575, 0.075)
    for t, m in D[contract.OBJECT_POINTS]:
        pts = point_cloud2.read_points(m, field_names=("x", "y", "z", "obj_id"), skip_nans=False)
        xyz = np.stack([pts["x"], pts["y"], pts["z"]], 1).astype(float)
        oid = np.asarray(pts["obj_id"])
        row = []
        for k in (0, 1):
            pose = object_pose(xyz[oid == k][: len(mp[k])], mp[k], heights[k])
            row.append(np.full(7, np.nan) if pose is None else np.r_[pose[0], mat_to_quat(pose[1])])
        to.append(t)
        cube.append(row[0])
        tray.append(row[1])
fit_t, fit = [], []
for t, m in D.get(contract.TRACKER_METRICS, []):
    d = json.loads(m.data)
    v = next((d[k] for k in d if k.startswith("fit.") and "cube" in k), None)
    if v is not None:
        fit_t.append(t)
        fit.append(float(v))

# runs: consecutive ticks with status running
runs, cur = [], None
for t, d in ticks:
    if d.get("status") == "running" and "policy.tick" in d:
        cur = cur or []
        cur.append((t, d))
    elif cur:
        runs.append(cur)
        cur = None
if cur:
    runs.append(cur)
if not runs:
    sys.exit("no running ticks in this bag (was the plan Started?)")


def cut(t, arr, a, b):
    t = np.asarray(t)
    if len(t) == 0:
        return np.zeros(0), np.asarray(arr)
    k = (t >= a) & (t <= b)
    return t[k] - a, np.asarray(arr)[k]


for i, run in enumerate(runs):
    # after the plan's last row it holds (policy.done = 1) until Stop: keep 2 s of that hold
    k_done = next((k for k, (_, d) in enumerate(run) if d.get("policy.done", 0)), None)
    if k_done is not None:
        run = [x for x in run if x[0] <= run[k_done][0] + 2.0]
    a, b = run[0][0], run[-1][0] + 1.0
    out = {}
    for name, (t, arr) in {"arm_cmd": (ta, arm_cmd), "arm_pose": (tp, arm_pose), "hand_cmd": (th_cmd, hand_cmd),
                           "hand_q": (th, hand_q), "arm_q": (tq, arm_q), "o_f_ext": (tf, fext),
                           "robot_mode": (tf, mode), "cube_pose": (to, cube), "tray_pose": (to, tray),
                           "fit_cube": (fit_t, fit)}.items():
        tt, vv = cut(t, arr, a - 0.5, b)
        tt = tt - 0.5
        key = {"arm_cmd": "t_arm_cmd", "arm_pose": "t_arm", "hand_cmd": "t_hand_cmd", "hand_q": "t_hand",
               "arm_q": "t_arm_q", "o_f_ext": "t_franka", "robot_mode": "t_franka", "cube_pose": "t_obj",
               "tray_pose": "t_obj", "fit_cube": "t_fit"}[name]
        out[key], out[name] = tt, vv
    _, out["hand_qd"] = cut(th, hand_qd, a - 0.5, b)
    _, out["hand_effort"] = cut(th, hand_effort, a - 0.5, b)
    # the policy started at the first tick; commands before it (homing) are dropped
    for tk, v in (("t_arm_cmd", "arm_cmd"), ("t_hand_cmd", "hand_cmd")):
        k = out[tk] >= -1e-3
        out[tk], out[v] = out[tk][k], out[v][k]
    out["t_tick"] = np.array([t - a for t, _ in run])
    for k in ("tick", "seg", "trial", "capture"):
        out[k] = np.array([d.get(f"policy.{k}", -1) for _, d in run], dtype=float).astype(int)
    out["test"] = np.array(test)
    # named after the bag folder (bag_touch2 -> touch2_real.npz), so a repeated session never overwrites the first;
    # the test (which plan) is stored inside
    stem = bag.name[4:] if bag.name.startswith("bag_") else test
    name = f"{stem}_real" + (f"_{i}" if len(runs) > 1 else "") + ".npz"
    np.savez(bag.parent / name, **out)
    done = run[-1][1].get("policy.done", 0)
    print(f"{bag.parent / name}: {out['t_tick'][-1]:.0f} s, {len(run)} ticks, plan {'finished' if done else 'stopped early'}"
          f"; arm {len(out['t_arm'])}, hand {len(out['t_hand'])} (currents {'yes' if np.isfinite(out['hand_effort']).any() else 'no'}),"
          f" franka state {len(out['t_franka'])}, objects {len(out['t_obj'])}")

"""Run a policy on the simulated station (MuJoCo: Panda + ORCA v2, table, cube, tray, the two calibrated OAKs).

Policies (--policy):
  demo        deploy.policies.demo:DemoPolicy (the station's default: finger curl + 3 cm arm circle)
  pick        scripted pick-and-place in keypoint space, through RobotHand.solve (sim.policies.ScriptedKeypoints)
  hover       no policy, no objects: palm horizontal (facing the table, fingers forward), straight down to hover
              --clearance above the table, close the hand, straight back up (sim.trajectories)
  replay      a dataset episode's recorded keypoints, through RobotHand.solve (sim.policies.KeypointReplay); the
              objects are placed where that episode had them

No trained model here (FK/IK and the control path only). Every action goes through the same safety filter as policy_node (deploy/safety.py). --preview: the filter runs, the
robot does not move (what Preview shows on the dashboard).

    uv run python packages/sim/run_sim.py --policy pick --video out.mp4
    uv run python packages/sim/run_sim.py --policy replay --episode 20 --viewer
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

if "--viewer" not in sys.argv:   # offscreen rendering (video) needs EGL; the viewer needs the default GLFW
    os.environ.setdefault("MUJOCO_GL", "egl")

import sim  # noqa: F401  (sys.path)
from deploy import config as cfg
from sim.robot import SimStation
from sim.runner import Recorder, run

HF_DATASET = Path.home() / ".cache/huggingface/hub/datasets--SebastianBa28--imitate-aria/snapshots"
ROBOT_FRAME_REVISION = "292209e1305df2758aaf1f8075c99ff6e317a2e8"   # the robot-frame push (CLAUDE.md)


def dataset_root(path):
    if path:
        return Path(path)
    local = sim.REPO / "datasets" / "imitate-aria"
    if local.exists():
        return local
    snap = HF_DATASET / ROBOT_FRAME_REVISION
    if snap.exists():
        return snap
    raise SystemExit("no dataset: pass --dataset (a LeRobot dataset folder in the robot frame)")


def load_episode(root, episode):
    sys.path.insert(0, str(sim.REPO / "packages" / "deploy" / "tools"))
    from replay_policy import load_dataset

    eps = load_dataset(root)
    if episode not in eps:
        raise SystemExit(f"episode {episode} not in {root} (have {min(eps)}..{max(eps)})")
    return eps[episode]


def place_objects(station, obj, n_points):
    """Put the sim's objects where an episode's first complete frame has their points (xy centroid, yaw by PCA)."""
    import mujoco

    first = obj[np.argmax(np.isfinite(obj).all(2).any(1))]
    bounds = np.cumsum([0, *n_points])
    for k, b in enumerate(station.obj_bodies):
        P = first[bounds[k]:bounds[k + 1]]
        P = P[np.isfinite(P).all(1)]
        if len(P) < 10:
            continue
        xy = P[:, :2].mean(0)
        C = np.cov((P[:, :2] - xy).T)
        w, V = np.linalg.eigh(C)
        yaw = np.arctan2(V[1, -1], V[0, -1])
        jnt = station.m.body_jntadr[b]
        adr = station.m.jnt_qposadr[jnt]
        station.d.qpos[adr:adr + 2] = xy
        station.d.qpos[adr + 3:adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(station.m, station.d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=["demo", "pick", "hover", "replay"], default="pick")
    ap.add_argument("--seconds", type=float, help="default: the policy's own length, else 12 s")
    ap.add_argument("--preview", action="store_true", help="filter actions but do not move the robot")
    ap.add_argument("--episode", type=int, default=20)
    ap.add_argument("--dataset")
    ap.add_argument("--xy", type=float, nargs=2, default=[0.55, 0.0], help="hover: palm position over the table (m)")
    ap.add_argument("--clearance", type=float, default=0.02, help="hover: lowest robot point above the table (m)")
    ap.add_argument("--start", type=float, nargs=3, default=[0.45, 0.0, 0.40], help="start flange position (m)")
    ap.add_argument("--video", help="write an mp4 (overview + oak camera)")
    ap.add_argument("--cameras", nargs="+", default=["overview", "oak"])
    ap.add_argument("--viewer", action="store_true", help="interactive MuJoCo viewer, real time")
    ap.add_argument("--log", help="save the per-tick log (.npz)")
    args = ap.parse_args()

    conf = cfg.load()
    sim_conf = {"objects": []} if args.policy in ("hover", "demo") else None
    station = SimStation(conf, sim_conf=sim_conf, start_flange=args.start)
    seconds = args.seconds

    if args.policy == "demo":
        from deploy.policies.demo import DemoPolicy
        policy = DemoPolicy(None, conf)
    elif args.policy == "hover":
        from sim.trajectories import PalmSequence, plan_hover_grip
        from sim.trajectories import OPEN
        q_start, waypoints, rep = plan_hover_grip(station, conf, xy=args.xy, clearance=args.clearance)
        station.reset(hand_q=OPEN, q_arm=q_start)
        policy = PalmSequence(None, conf, waypoints)
        lo = conf["arm"]["workspace"]
        print(f"table top z {rep['z_table']:.3f} m; hover: palm {np.round(rep['palm_hover'], 3).tolist()}, flange "
              f"{np.round(rep['flange_hover'], 3).tolist()} quat {np.round(rep['flange_quat'], 3).tolist()}; lowest "
              f"point open {rep['lowest_open'][0]:.3f} ({rep['lowest_open'][1]}), closed {rep['lowest_closed'][0]:.3f} "
              f"({rep['lowest_closed'][1]}) at z0; arm.workspace z >= {lo['z'][0]}\n"
              f"start arm joints {np.round(rep['q_start'], 2).tolist()}, joint-limit margin at start "
              f"{rep['start_margin']:.2f} rad, along the path down {rep['path_margin']:.2f} rad")
    elif args.policy == "pick":
        from sim.policies import ScriptedKeypoints
        policy = ScriptedKeypoints(None, conf)
    else:
        from sim.policies import KeypointReplay
        ep = load_episode(dataset_root(args.dataset), args.episode)
        place_objects(station, ep["obj"], (conf.get("vision") or {}).get("n_points", [250, 450]))
        policy = KeypointReplay(None, conf, ep["state"])
        seconds = seconds or policy.duration

    if seconds is None:
        policy_len = getattr(policy, "duration", None)
        seconds = (policy_len + 1.0) if policy_len else 12.0
    recorder = Recorder(station.m, tuple(args.cameras)) if args.video else None
    viewer = None
    if args.viewer:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(station.m, station.d)

    log = run(station, policy, conf, seconds, live=not args.preview, recorder=recorder, viewer=viewer,
              realtime=args.viewer)

    if len(station.obj_bodies) < 2:
        print(f"robot contacts with the scene during the run: {station.contacts or 'none'}")
    else:
        cube, tray = station.object_poses()[:2]
        print(f"objects at the end: obj_0 {np.round(cube[0], 3).tolist()}, obj_1 {np.round(tray[0], 3).tolist()}; "
              f"obj_0 inside obj_1's footprint: {in_tray(station)}")
    if recorder is not None:
        recorder.save(args.video)
        print(f"wrote {args.video} ({len(recorder.frames)} frames)")
    if args.log:
        np.savez_compressed(args.log, **log)
        print(f"wrote {args.log}")
    if viewer is not None:
        viewer.close()


def in_tray(station):
    """obj_0's centre inside obj_1's walls (in obj_1's frame) and below their top."""
    m, d = station.m, station.d
    b0, b1 = station.obj_bodies[:2]
    p = d.xmat[b1].reshape(3, 3).T @ (d.xpos[b0] - d.xpos[b1])
    half = station.info["sim_conf"]["objects"][1]["half"]
    return bool(abs(p[0]) < half[0] and abs(p[1]) < half[1] and p[2] < half[2])


if __name__ == "__main__":
    main()

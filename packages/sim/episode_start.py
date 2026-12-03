"""Write a demo episode's first frame as the ROS sim's start (packages/deploy/config/sim_episode.yaml).

The objects go where the episode's first complete frame has their points (xy centroid, yaw by PCA, as run_sim.py
--policy replay places them) and the palm triangle (wrist + index/pinky knuckle) where the human hand started, so a
trained model sees a start it was trained on. The pixi tasks sim-ours / sim-aina load that file.

    uv run python packages/sim/episode_start.py --episode 5     # from the repo root

Episode 5 (a training episode: cube left, tray in front, hand on the right) is one whose start the arm can reach.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

import run_sim
import sim

sys.path.insert(0, str(sim.REPO / "packages" / "common"))
from imitate_common.hand_points import PalmTriangleHand  # noqa: E402
from imitate_common.transforms import matrix_to_quat  # noqa: E402

OUT = sim.REPO / "packages" / "deploy" / "config" / "sim_episode.yaml"
N_POINTS = [250, 450]   # station.yaml vision.n_points: the dataset's slots per object


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", type=int, default=5)
    ap.add_argument("--dataset", help="LeRobot dataset folder (default: the robot-frame dataset)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    ep = run_sim.load_episode(run_sim.dataset_root(a.dataset), a.episode)
    s, o = ep["state"], ep["obj"]
    f = int(np.argmax(np.isfinite(s).all((1, 2)) & np.isfinite(o).all(2).any(1)))
    T = PalmTriangleHand.triangle_pose(s[f])
    objects, bounds = [], np.cumsum([0, *N_POINTS])
    for k in range(len(N_POINTS)):
        P = o[f, bounds[k]:bounds[k + 1]]
        P = P[np.isfinite(P).all(1)]
        xy = P[:, :2].mean(0)
        V = np.linalg.eigh(np.cov((P[:, :2] - xy).T))[1]
        objects.append({"xy": [round(float(v), 4) for v in xy],
                        "yaw": round(float(np.rad2deg(np.arctan2(V[1, -1], V[0, -1]))), 1)})
    lines = [f"# Start of episode {a.episode} (frame {f}), written by packages/sim/episode_start.py: objects where they were,",
             "# the palm triangle where the human hand started. Merged over config/sim.yaml by the sim-ours / sim-aina tasks.",
             "sim:",
             f"  palm_start: {[round(float(v), 4) for v in T[:3, 3]]}",
             f"  palm_start_quat: {[round(float(v), 5) for v in matrix_to_quat(T[:3, :3])]}   # x, y, z, w",
             "  objects:                          # vision.prompts order (cube, box)"]
    lines += [f"    - {{xy: {ob['xy']}, yaw: {ob['yaw']}}}" for ob in objects]
    a.out.write_text("\n".join(lines) + "\n")
    print(a.out.read_text())


if __name__ == "__main__":
    main()

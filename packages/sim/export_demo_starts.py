"""The training demos' start layouts (wrist, fingertips, cube, tray) from a FoundationPose LeRobot dataset, for
tips_sim.py's "start layout vs demos" check and map.

    uv run python packages/sim/export_demo_starts.py <dataset dir> packages/deploy/config/demo_layouts/fp_final_starts.json

<dataset dir> holds data/chunk-*/file-*.parquet (e.g. the cluster's imitate-data-fp/datasets/rubiks-fp-final; only
data/ and meta/ are needed). Per episode: the first frame with a valid hand (wrist = keypoint 5 of the 8 in
observation.state, tips = the 5 fingertips' mean, knuckles = index and pinky knuckle: with the wrist they give the
hand's orientation) and the first frame with all 500 object points valid; the cube and tray poses are fitted (Kabsch) from their slots to the mesh points (packages/deploy/config/meshes/*_points.npy;
cube 200 + tray 300). Yaw in degrees; the tray's is also given modulo 180 (it is symmetric, FoundationPose picks
either way round).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MESHES = Path(__file__).resolve().parents[1] / "deploy" / "config" / "meshes"


def fit(P, M):
    """Pose (yaw deg, translation (3,)) of mesh points M that best matches the measured points P."""
    ca, cb = M.mean(0), P.mean(0)
    U, _, Vt = np.linalg.svd((M - ca).T @ (P - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), cb - R @ ca


def main(src, out):
    df = pd.concat([pd.read_parquet(f) for f in sorted(Path(src).glob("data/chunk-*/*.parquet"))])
    cube, tray = np.load(MESHES / "cube_points.npy"), np.load(MESHES / "tray_points.npy")
    eps = []
    for ep, e in df.groupby("episode_index"):
        e = e.sort_values("frame_index")
        hand = e[e["observation.state_valid"].astype(bool)]
        objs = e[[bool(np.all(v)) for v in e["observation.object_points_valid"]]]
        if hand.empty or objs.empty:
            continue
        kp = np.stack(hand.iloc[0]["observation.state"]).astype(float).reshape(-1, 3)
        O = np.stack(objs.iloc[0]["observation.object_points"]).astype(float).reshape(-1, 3)
        cy, cp = fit(O[:len(cube)], cube)
        ty, tp = fit(O[len(cube):], tray)
        eps.append({"episode": int(ep), "wrist": np.round(kp[5], 4).tolist(), "tips": np.round(kp[:5].mean(0), 4).tolist(),
                    "knuckles": np.round(kp[6:8], 4).tolist(),
                    "cube": {"xy": np.round(cp[:2], 4).tolist(), "yaw": round(cy, 1)},
                    "tray": {"xy": np.round(tp[:2], 4).tolist(), "yaw": round(ty, 1), "yaw180": round(ty % 180, 1)}})
    Path(out).write_text(json.dumps({"source": str(src), "episodes": eps}, indent=1))
    print(f"{len(eps)} episodes -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])

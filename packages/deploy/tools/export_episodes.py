"""Export the training episodes' layouts for the station GUI's "Training layout" panel.

Reads the Hugging Face dataset the policy was trained on (robot frame, already aligned by imitate-data's align.py +
T_base_world: 8 hand keypoints = 5 tips, wrist, index and pinky knuckle; object points per meta/objects.json, e.g.
200 cube + 300 box) and writes, per episode, what the GUI needs to
reproduce its start: the object points and hand keypoints at the first frame training uses
(the same trim as packages/data/load_dataset.py first_stable: after the last blank object frame among the first
5), plus the whole hand keypoint path and the cube centroid path (drawn faintly).

Needs pyarrow + huggingface_hub (not in the pixi envs); run it with uv, isolated from the system Python:

    cd packages/deploy
    uv run --no-project --isolated --with pyarrow --with huggingface_hub --with numpy python -I tools/export_episodes.py

Output: data/episodes.npz (gitignored; station.yaml station.episodes points at it).
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

REPO_ID = "RWR-Imitate/Rubiks-Pick-and-Place"   # Dec 9, robot frame, 200 + 300 object points (the dec9_* checkpoints)
REVISION = "4c4fa7ebb5"
N_HAND = 8
DEPLOY = Path(__file__).resolve().parents[1]


def col(t, name):
    return np.asarray(t[name].to_pylist(), dtype=np.float32)


def first_stable(obj):
    count = np.isfinite(obj).all(axis=2).sum(axis=1)
    empty = np.where(count[:5] == 0)[0]
    return int(empty[-1] + 1) if len(empty) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO_ID)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--out", default=str(DEPLOY / "data" / "episodes.npz"))
    a = ap.parse_args()

    root = Path(snapshot_download(a.repo, repo_type="dataset", revision=a.revision,
                                  allow_patterns=["meta/*", "data/*"]))
    tables = [pq.read_table(f) for f in sorted(root.glob("data/**/*.parquet"))]
    t = pa.concat_tables([x for x in tables if x.schema.field("observation.state").type.list_size == 3 * N_HAND])
    meta = json.loads((root / "meta" / "objects.json").read_text())
    names = json.loads((root / "meta" / "sources.json").read_text())
    obj_id = np.asarray(meta["point_object_id"], dtype=np.int8)

    ep, frame = col(t, "episode_index").astype(int), col(t, "frame_index").astype(int)
    kp = col(t, "observation.state").reshape(-1, N_HAND, 3)
    kp[col(t, "observation.state_valid") <= 0.5] = np.nan
    obj = col(t, "observation.object_points")
    obj[col(t, "observation.object_points_valid") <= 0.5] = np.nan

    out = {"names": [], "split": [], "frames": [], "start": []}
    arrays = {}
    for e in np.unique(ep):
        rows = np.where(ep == e)[0]
        rows = rows[np.argsort(frame[rows])]
        k, o = kp[rows], obj[rows]
        s = first_stable(o)
        ok = np.where(np.isfinite(k[s:]).all(axis=(1, 2)))[0]
        hs = s + int(ok[0]) if len(ok) else s
        cube = o[:, obj_id == 0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cube_path = np.nanmean(cube, axis=1)                         # (T, 3), NaN where none tracked
        arrays[f"ep{e}_obj"] = o[s]                                      # (700, 3) start layout, NaN = not seen
        arrays[f"ep{e}_kp_start"] = k[hs]                                # (8, 3)
        arrays[f"ep{e}_kp_path"] = k[s:]                                 # (T, 8, 3)
        arrays[f"ep{e}_cube_path"] = cube_path[s:]
        out["names"].append(names[e] if e < len(names) else f"episode {e}")
        out["split"].append("drop" if "drop" in out["names"][-1] else "insc" if "insc" in out["names"][-1] else "demo")
        out["frames"].append(len(rows) - s)
        out["start"].append(s)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, episodes=np.unique(ep), names=np.array(out["names"]), split=np.array(out["split"]),
                        frames=np.array(out["frames"]), obj_id=obj_id,
                        object_names=np.array(meta["object_names"]), repo=np.array(a.repo),
                        revision=np.array(a.revision), **arrays)
    counts = ", ".join(f"{out['split'].count(k)} {k}" for k in ("demo", "insc", "drop"))
    print(f"{a.repo}@{a.revision}: {len(out['names'])} episodes "
          f"({counts}), "
          f"{len(obj_id)} object points -> {a.out}")


if __name__ == "__main__":
    main()

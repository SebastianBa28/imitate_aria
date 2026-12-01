"""Replay dataset episodes (robot frame) through the deployment chain, without the robot.

Retargeting (no torch): every frame's human keypoints (observation.state: 5 tips, wrist, index/pinky knuckle)
go through PointTrackPolicy's command step (imitate_common.hand_points.RobotHand.solve): palm pose from wrist +
knuckles -> flange pose through the hand mount, fingertips -> HandIK. Reports how closely the ORCA can follow
(fingertip error after IK: mostly the human vs ORCA hand size, see policy.hand_scale) and whether the flange
poses the demos imply stay inside arm.workspace.

Model (torch, --checkpoint): the model's prediction on dataset windows (same windows as training's
dataset.make_samples: 10 past ticks clamped at the episode start, the episode's 500 points picked once) vs the
real future, in cm, next to the "stay still" baseline (as the training branch's evaluate.py).

    uv run python packages/deploy/tools/replay_policy.py --episodes 0 1 2
    uv run python packages/deploy/tools/replay_policy.py --checkpoint policy.pt --stats stats.pt --keypoints 8
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "packages" / "deploy"), str(REPO / "packages" / "common")]

from deploy import config as cfg  # noqa: E402
from imitate_common import hand  # noqa: E402
from imitate_common.hand_ik import HandIK  # noqa: E402
from imitate_common.hand_points import HandScaler, RobotHand  # noqa: E402


def load_dataset(root):
    import pyarrow.parquet as pq

    cols = ["observation.state", "observation.state_valid", "observation.object_points",
            "observation.object_points_valid", "episode_index", "frame_index"]
    tabs = [pq.read_table(f, columns=cols) for f in sorted(glob.glob(str(Path(root) / "data" / "**" / "*.parquet"),
                                                                  recursive=True))]
    out = {}
    for t in tabs:
        ep = t["episode_index"].to_numpy()
        fr = t["frame_index"].to_numpy()
        st = np.stack(t["observation.state"].to_numpy(zero_copy_only=False)).astype(np.float64).reshape(-1, 8, 3)
        sv = t["observation.state_valid"].to_numpy()
        obj = np.stack([np.stack(r) for r in t["observation.object_points"].to_numpy(zero_copy_only=False)]).astype(np.float64)
        ov = np.stack(t["observation.object_points_valid"].to_numpy(zero_copy_only=False))
        st[sv <= 0.5] = np.nan
        obj[ov <= 0.5] = np.nan
        for e in np.unique(ep):
            m = ep == e
            o = np.argsort(fr[m])
            d = out.setdefault(int(e), {"state": [], "obj": []})
            d["state"].append(st[m][o])
            d["obj"].append(obj[m][o])
    return {e: {"state": np.concatenate(d["state"]), "obj": np.concatenate(d["obj"])} for e, d in sorted(out.items())}


def retarget(episodes, conf):
    pc = conf["policy"]
    hs, rc = pc.get("hand_scale") or {}, pc.get("retarget") or {}
    robot = RobotHand(conf["arm"]["T_flange_mount"], HandScaler(hs.get("s_palm", 1.0), hs.get("s_finger", [1.0] * 5)),
                      HandIK(posture_weight=rc.get("ik_posture_weight", 0.0)), np.deg2rad(rc.get("wrist_deg", 0.0)))
    ws = conf["arm"]["workspace"]
    lo, hi = np.array([ws["x"][0], ws["y"][0], ws["z"][0]]), np.array([ws["x"][1], ws["y"][1], ws["z"][1]])
    all_err, all_out = [], []
    for e, d in episodes.items():
        q, errs, flange = hand.NEUTRAL_RAD.copy(), [], []
        for kp in d["state"]:
            if not np.isfinite(kp).all():
                continue
            pos, quat, q, err = robot.solve(kp, q)
            errs.append(err)
            flange.append(pos)
        if not errs:
            continue
        errs, flange = np.array(errs) * 1e3, np.array(flange)
        out = ~np.all((flange >= lo) & (flange <= hi), axis=1)
        all_err.append(errs)
        all_out.append(out)
        print(f"episode {e:3d}: {len(errs):4d} frames, fingertip IK error median {np.median(errs):5.1f} mm "
              f"(p90 {np.percentile(errs, 90):5.1f}, per finger {np.round(np.median(errs, 0), 1).tolist()}), "
              f"flange outside arm.workspace {out.mean():4.0%}, flange z {flange[:, 2].min():.2f}..{flange[:, 2].max():.2f} m")
    if all_err:
        E, O = np.concatenate(all_err), np.concatenate(all_out)
        print(f"all: fingertip IK error median {np.median(E):.1f} mm, p90 {np.percentile(E, 90):.1f} mm, "
              f"per finger {np.round(np.median(E, 0), 1).tolist()} (thumb..pinky); flange outside workspace {O.mean():.0%}")


def evaluate(episodes, args, conf):
    from deploy.policies.core import PolicyCore

    mc = dict(conf["policy"].get("model") or {})
    mc.update({k: v for k, v in (("keypoints", args.keypoints), ("stats", args.stats)) if v is not None})
    core = PolicyCore(mc, args.checkpoint, args.device)
    K, T_in, T_out, M = core.k, core.t_in, core.t_out, int(mc.get("n_obj_points", 500))
    rng = np.random.default_rng(0)
    errs, still = [], []
    for e, d in episodes.items():
        kp, obj = d["state"][:, :K], d["obj"]
        good = np.nonzero(np.isfinite(obj).all(2).all(0))[0]       # finite in every frame (forward-fill aside)
        if len(good) == 0:
            continue
        pts = rng.choice(good, M, replace=len(good) < M)
        T = len(kp)
        for t in range(T):
            past = [max(0, t - i) for i in range(T_in - 1, -1, -1)]
            fut = [min(T - 1, t + i) for i in range(1, T_out + 1)]
            x, y = kp[past], kp[fut]
            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                continue
            pred = core.predict(x, obj[past][:, pts])
            errs.append(np.linalg.norm(pred - y, axis=-1).mean(-1))            # (T_out,) mean over keypoints
            still.append(np.linalg.norm(x[-1][None] - y, axis=-1).mean(-1))
    if not errs:
        print("no complete windows")
        return
    E, S = np.array(errs) * 100, np.array(still) * 100
    print(f"{len(E)} windows: model error {E.mean():.2f} cm (step 1 {E[:, 0].mean():.2f}, last {E[:, -1].mean():.2f}); "
          f"stay-still baseline {S.mean():.2f} cm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(REPO / "datasets" / "imitate-aria"))
    ap.add_argument("--episodes", type=int, nargs="*", help="default: all")
    ap.add_argument("--checkpoint", help="evaluate this model on the episodes (torch)")
    ap.add_argument("--stats")
    ap.add_argument("--keypoints", type=int)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    for k in ("checkpoint", "stats"):            # paths given here are relative to the current folder
        if getattr(args, k):
            setattr(args, k, str(Path(getattr(args, k)).resolve()))
    conf = cfg.load()
    eps = load_dataset(args.dataset)
    if args.episodes:
        eps = {e: eps[e] for e in args.episodes}
    print(f"{len(eps)} episodes from {args.dataset}")
    if args.checkpoint:
        evaluate(eps, args, conf)
    else:
        retarget(eps, conf)


if __name__ == "__main__":
    main()

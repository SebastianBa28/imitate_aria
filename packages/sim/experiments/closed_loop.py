"""Test 3: do training starts succeed in closed loop where held-out starts fail? (model only, no sim)

From every demo's first complete frame (the human hand where it started, the objects' tracked points), the model
plans, its plan is executed perfectly (the next keypoints are the plan's), and it plans again: 5 steps per plan
anchored to the hand (the sim's anchor preset) or whole 3 s chunks. The objects stay put (nothing grasps).
Per episode: the closest the fingertip centre comes to the cube's centre in 8 s, the human's own closest in the demo,
and how far the rollout is from the human's path after 1 / 2 / 3 s. Training starts working and held-out ones not
= memorised demos (data); both failing = the closed loop / the model itself.

    uv run python packages/sim/experiments/closed_loop.py ours best ep300           # from the repo root
    uv run python packages/sim/experiments/closed_loop.py aina ep200 -v              # + one line per episode

The MuJoCo version (floating ORCA hand, scripted grasp, physics): scan_pick.py ... --episodes all.
"""
import argparse
import os

import numpy as np

from cube_shift import HELD, N_CUBE, R, Episode


def rollout(core, h0, obj, steps, anchor=True, seconds=8.0):
    """Centre of the 5 fingertips per tick; h0 (8, 3) the start keypoints, obj (500, 3)."""
    hist, plan, path = [h0] * 10, [], []
    obs = np.repeat(obj[None], 10, 0)
    for _ in range(int(seconds * 10)):
        if not plan:
            c = core.predict(np.stack(hist), obs)[:steps].copy()
            if anchor and steps < 30:                              # anchor: step 0 on the hand, fading out
                c += np.clip(1 - np.arange(steps) / steps, 0, 1)[:, None, None] * (hist[-1] - c[0])[None]
            plan = list(c)
        kp = plan.pop(0)
        hist = hist[1:] + [kp]
        path.append(kp[:5].mean(0))
    return np.array(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=["ours", "aina"])
    ap.add_argument("checkpoints", nargs="+", help="names as for checkpoint:= (ep300, best, last)")
    ap.add_argument("--steps", default="5,30", help="steps executed per plan, comma-separated (30 = whole chunks)")
    ap.add_argument("--no-anchor", action="store_true", help="execute the plans as predicted")
    ap.add_argument("-v", action="store_true", help="one line per episode")
    a = ap.parse_args()
    os.chdir(os.path.join(R, "packages/deploy"))
    os.environ["IMITATE_DEPLOY_OVERRIDES"] = f"config/sim.yaml:config/sim_{a.model}.yaml"
    import run_sim
    from replay_policy import load_dataset

    from deploy import config as cfg
    from deploy.policies.core import PolicyCore

    conf = cfg.load()
    raw = load_dataset(run_sim.dataset_root(None))
    rng = np.random.default_rng(0)
    starts = {}
    for e in sorted(raw):
        if e < 2:
            continue
        ep = Episode(raw[e], rng)
        s, o = raw[e]["state"], raw[e]["obj"]
        f = int(np.argmax(np.isfinite(s).all((1, 2)) & np.isfinite(o[:, :N_CUBE]).all(2).any(1)))
        cube = np.nanmean(o[f, :N_CUBE], 0)
        human = s[:, :5].mean(1)
        with np.errstate(all="ignore"):
            hd = np.linalg.norm(human - np.nanmean(o[:, :N_CUBE], 1), axis=1)
        starts[e] = (s[f], ep.o[f, ep.slots], cube, np.nanmin(hd[f:]), human[f:])
    print(f"{len(starts)} demo starts ({sum(e in HELD for e in starts)} held out); 'reached' = fingertip centre within "
          f"5 cm of the cube's centre in 8 s")
    for name in a.checkpoints:
        core = PolicyCore(conf["policy"]["model"], cfg.resolve(cfg.checkpoint_path(name, conf)), None)
        for steps in map(int, a.steps.split(",")):
            label = "whole 3 s chunks" if steps >= 30 else f"{steps} steps{'' if a.no_anchor else ', anchored'}"
            rows = []
            for e, (h0, obj, cube, hum_close, hum) in starts.items():
                path = rollout(core, h0, obj, steps, not a.no_anchor)
                close = np.min(np.linalg.norm(path - cube, axis=1))
                dev = [np.linalg.norm(path[k - 1] - hum[k]) if k < len(hum) and np.isfinite(hum[k]).all() else np.nan
                       for k in (10, 20, 30)]
                rows.append((e, e in HELD, close, hum_close, dev))
                if a.v:
                    print(f"    ep{e:<3d}{'*' if e in HELD else ' '} closest {close * 100:5.1f} cm (human {hum_close * 100:4.1f})"
                          f"  off the human's path at 1/2/3 s: " + " / ".join(f"{v * 100:4.1f}" for v in dev))
            print(f"{a.model} {name}, {label}:")
            for held in (False, True):
                rs = [r for r in rows if r[1] == held]
                c = np.array([r[2] for r in rs])
                dev = np.nanmedian(np.array([r[4] for r in rs]), axis=0)
                print(f"   {'held-out' if held else 'training'} ({len(rs):2d}): reached {np.sum(c < 0.05):2d}/{len(rs)}  "
                      f"closest median {np.median(c) * 100:5.1f} cm (human {np.median([r[3] for r in rs]) * 100:.1f})  "
                      f"off the human's path at 1/2/3 s: {dev[0] * 100:4.1f} / {dev[1] * 100:4.1f} / {dev[2] * 100:4.1f} cm",
                      flush=True)


if __name__ == "__main__":
    main()

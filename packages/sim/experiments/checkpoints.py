"""Compare checkpoints offline on the robot-frame dataset (no sim): held-out error (open loop, 3 s chunk, the 5
held-out episodes) and closed-loop rollouts with perfect execution (14 demo starts, 5 steps per plan, anchored;
the closest the fingertips get to the cube).

    uv run python packages/sim/experiments/checkpoints.py ours ep100 ep200 best      # from the repo root
    uv run python packages/sim/experiments/checkpoints.py aina all        # ep0 ... ep1900, best, last

Names as for checkpoint:= (deploy/config.py checkpoint_path). 2026-12-04: ours ep100 / ep200 / best = 12.9 / 12.7 /
11.9 cm held-out, but 8.8 / 11.5 / 16.2 cm closest in rollouts; AINA 13.5 / 13.3 / 12.7 cm, rollouts 12.9 / 8.7 /
24.4 cm: the later checkpoints fit the demos better and drift more on their own.
"""
import os, sys, numpy as np
R = os.getcwd()
for p in ("packages/sim", "packages/deploy", "packages/deploy/tools", "packages/common"):
    sys.path.insert(0, os.path.join(R, p))
os.chdir("packages/deploy")
import run_sim
from replay_policy import load_dataset
from deploy import config as cfg
from deploy.policies.core import PolicyCore
which = sys.argv[1]
os.environ["IMITATE_DEPLOY_OVERRIDES"] = f"config/sim.yaml:config/sim_{which}.yaml"
conf = cfg.load(); mc = conf["policy"]["model"]
eps = load_dataset(run_sim.dataset_root(None))
HELD = [18, 19, 40, 45, 52]; ROLL = [4, 8, 12, 16, 20, 24, 30, 36, 44, 18, 19, 40, 45, 52]
names = [f"ep{e}" for e in range(0, 2000, 100)] + ["best", "last"] if sys.argv[2:] == ["all"] else sys.argv[2:]
def fill(o):
    """Lost points keep their last (else first) tracked position, as the live runner forward-fills."""
    o = o.copy()
    for t in range(1, len(o)):
        bad = ~np.isfinite(o[t]).all(1); o[t, bad] = o[t - 1, bad]
    for t in range(len(o) - 2, -1, -1):
        bad = ~np.isfinite(o[t]).all(1); o[t, bad] = o[t + 1, bad]
    return o
def points(o, rng):
    good = np.nonzero(np.isfinite(o).all(2).all(0))[0]
    return rng.choice(good, 500, replace=len(good) < 500)
for name in names:
    core = PolicyCore(mc, cfg.resolve(cfg.checkpoint_path(name, conf)), None)
    rng = np.random.default_rng(0); errs, step1 = [], []
    for e in HELD:
        s, o = eps[e]["state"], fill(eps[e]["obj"]); sl = points(o, rng); T = len(s)
        for t in range(0, T, 2):
            past = [max(0, t - i) for i in range(9, -1, -1)]; fut = [min(T - 1, t + i) for i in range(1, 31)]
            x, y = s[past], s[fut]
            if not (np.isfinite(x).all() and np.isfinite(y).all()): continue
            ob = o[past][:, sl]
            if not np.isfinite(ob).all(): continue
            p = core.predict(x, ob)
            d = np.linalg.norm(p - y, axis=2)
            errs.append(d.mean()); step1.append(d[0].mean())
    close = []
    for e in ROLL:
        s, o = eps[e]["state"], eps[e]["obj"]
        f = int(np.argmax(np.isfinite(s).all((1, 2)) & (np.isfinite(o).all(2).sum(1) > 400)))
        cube = np.nanmean(o[f, :250], 0); good = np.nonzero(np.isfinite(o[f]).all(1))[0]
        obj = o[f, np.random.default_rng(0).choice(good, 500)]
        hh = [s[f]] * 10; best = 9.0; plan = []
        for i in range(80):                     # 5 steps per plan, anchored (as in the sim's anchor preset)
            if not plan:
                c = core.predict(np.stack(hh), np.repeat(obj[None], 10, 0))[:5].copy()
                c += np.clip(1 - np.arange(5) / 5, 0, 1)[:, None, None] * (hh[-1] - c[0])[None]
                plan = list(c)
            kp = plan.pop(0); hh = hh[1:] + [kp]
            best = min(best, np.linalg.norm(kp[:5].mean(0) - cube))
        close.append(best)
    print(f"{which} {name:7s}: held-out 3 s error {np.mean(errs)*100:5.1f} cm (step 1 {np.mean(step1)*100:4.1f} cm) | "
          f"rollouts: closest fingertips->cube median {np.median(close)*100:5.1f} cm, within 5 cm in {np.sum(np.array(close) < 0.05)}/{len(close)}", flush=True)

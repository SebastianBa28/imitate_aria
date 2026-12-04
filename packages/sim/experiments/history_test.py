"""Test 2: does the model plan from the scene, or does it mostly continue the hand's past motion?

Same queries as cube_shift.py (the demos' own inputs, 1 s and 2 s before the hand reaches the cube), the hand's
past 1 s fed three ways; the current frame and the objects are always the real ones:
  real      the recorded past
  still     the current frame repeated 10 times (the hand looks as if it had been standing still)
  sideways  the past path turned by +-90 deg about the vertical through the current hand (same shape and speed,
            it just arrived from the side); only queries where the hand moved > 3 cm in that second
A plan that comes from the scene barely changes; a plan that continues the motion stalls (still) or heads off
along the fake direction (sideways).

    uv run python packages/sim/experiments/history_test.py ours best ep300           # from the repo root
    uv run python packages/sim/experiments/history_test.py aina ep200 --show 8       # + the window with a history switch

Columns: closest = the plan's closest approach to the cube (fingertip centre to cube centre); err 3 s = mean distance
to what the human really did next; 1 s travel = how far the plan moves in its first second (human: the same for the
real future); cube = the cube-shift response of cube_shift.py (10 cm); start dir = cosine between the plan's first
0.5 s and (fake past direction | human's real next 0.5 s), sideways only.
"""
import argparse
import os

import numpy as np

from cube_shift import HELD, R, Episode, shifted, show


def centre(h):
    return h[:, :5].mean(1)


def still(h):
    return np.repeat(h[-1:], len(h), 0)


def turned(deg):
    a = np.deg2rad(deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])

    def f(h):
        d = centre(h) - centre(h)[-1]                      # each past frame's offset from the current hand
        return h + (d @ Rz.T - d)[:, None, :]               # move it along the turned path, shape kept
    return f


MODES = {"real": lambda h: h, "still": still, "sideways +90": turned(90), "sideways -90": turned(-90)}


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else v * 0


def scan(core, episodes):
    rows = {}
    for e, ep in episodes.items():
        for t in (ep.g - 20, ep.g - 10):
            x = ep.inputs(t) if t >= 0 else None
            if x is None:
                continue
            h_real, ob = x
            c0, now = ob[-1, ep.cube].mean(0), centre(h_real)[-1]
            fut = centre(ep.future(t))
            moved = np.linalg.norm(centre(h_real)[-1] - centre(h_real)[0]) > 0.03
            for mode, f in MODES.items():
                if mode.startswith("sideways") and not moved:
                    continue
                key = (mode.split()[0], e in HELD)
                h = f(h_real)
                P = centre(core.predict(h, ob))
                k = int(np.argmin(np.linalg.norm(P - c0, axis=1)))
                resp = []
                for v in (np.array([.1, 0, 0]), np.array([-.1, 0, 0]), np.array([0, .1, 0]), np.array([0, -.1, 0])):
                    resp.append((centre(core.predict(*shifted(h, ob, ep.cube, "cube", v)))[k] - P[k]) @ v / 0.01)
                r = dict(closest=np.linalg.norm(P[k] - c0), err=np.nanmean(np.linalg.norm(P - fut, axis=1)),   # NaN = hand lost
                         travel=np.linalg.norm(P[9] - now), human=np.linalg.norm(fut[9] - now), cube=np.median(resp))
                if mode.startswith("sideways"):
                    r["fake"] = unit(P[4] - now) @ unit(centre(h)[-1] - centre(h)[-6])
                    r["true"] = unit(P[4] - now) @ unit(fut[4] - now)
                rows.setdefault(key, []).append(r)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=["ours", "aina"])
    ap.add_argument("checkpoints", nargs="+", help="names as for checkpoint:= (ep300, best, last)")
    ap.add_argument("--show", type=int, metavar="EP", help="open the interactive window for this episode")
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
    episodes = {e: Episode(raw[e], rng) for e in raw if e >= 2}
    if a.show is not None:
        name = a.checkpoints[0]
        core = PolicyCore(conf["policy"]["model"], cfg.resolve(cfg.checkpoint_path(name, conf)), None)
        show(core, episodes[a.show], f"{a.model} {name}, episode {a.show}{' (held out)' if a.show in HELD else ''}",
             history=MODES)
        return
    for name in a.checkpoints:
        core = PolicyCore(conf["policy"]["model"], cfg.resolve(cfg.checkpoint_path(name, conf)), None)
        rows = scan(core, episodes)
        print(f"\n{a.model} {name}          closest   err 3 s   1 s travel (human)   cube   start dir (fake|true)   n")
        for mode in ("real", "still", "sideways"):
            for held in (False, True):
                rs = rows.get((mode, held), [])
                if not rs:
                    continue
                m = {k: np.median([r[k] for r in rs]) for k in rs[0]}
                d = f"{m['fake']:5.2f} | {m['true']:5.2f}" if "fake" in m else "      -      "
                print(f"  {mode:8s} {'held-out' if held else 'train   '}  {m['closest'] * 100:5.1f} cm  {m['err'] * 100:5.1f} cm"
                      f"   {m['travel'] * 100:5.1f} cm ({m['human'] * 100:4.1f})   {m['cube']:5.2f}   {d}         {len(rs)}",
                      flush=True)


if __name__ == "__main__":
    main()

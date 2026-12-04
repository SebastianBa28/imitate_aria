"""Does the model read the objects? Move the cube in the model's input and see whether the predicted reach follows.

Offline, no sim: the demo's own human keypoints and tracked object points (the training distribution), at 1 s and
2 s before the hand reaches the cube. The cube's points (slots < 250) are shifted by +-5 / +-10 cm in x and in y,
the hand history and the tray stay where they were, and the 3 s plan is predicted again. Response = how far the
plan's fingertip centre moved at the step where the unshifted plan comes closest to the cube, divided by the
cube's shift (along the shift): 1 = the reach follows the cube, 0 = the model ignores the cube.
Two controls: the tray alone shifted (should be ~0 before the grasp), and the whole scene (hand history + both
objects) shifted together (1 = the model works anywhere on the table, 0 = it is tied to absolute positions).

    uv run python packages/sim/experiments/cube_shift.py ours best ep300           # from the repo root
    uv run python packages/sim/experiments/cube_shift.py aina ep200 --show 8       # + an interactive window

--show EP opens a window for that episode (first checkpoint): top and side views, sliders for the time and the
cube's shift; red = cube (shifted), grey = tray, blue = the hand's past 1 s, black dashed = what the human did
next, light green = the plan with the cube where it really was, green = the plan with the cube shifted.
"""
import argparse
import os
import sys

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))    # repo root, whatever the cwd
for p in ("packages/sim", "packages/deploy", "packages/deploy/tools", "packages/common"):
    sys.path.insert(0, os.path.join(R, p))

HELD = [18, 19, 40, 45, 52]
SHIFTS = [0.05, 0.10]
N_CUBE = 250


def fill(o):
    """Lost points keep their last (else first) tracked position, as the live runner forward-fills."""
    o = o.copy()
    for t in range(1, len(o)):
        bad = ~np.isfinite(o[t]).all(1)
        o[t, bad] = o[t - 1, bad]
    for t in range(len(o) - 2, -1, -1):
        bad = ~np.isfinite(o[t]).all(1)
        o[t, bad] = o[t + 1, bad]
    return o


def reach_frame(s, o):
    """First frame the fingertip centre is within 5 cm of the cube's centre (else the closest one)."""
    d = np.linalg.norm(s[:, :5].mean(1) - np.nanmean(o[:, :N_CUBE], 1), axis=1)
    d[~np.isfinite(d)] = 9.0
    near = np.nonzero(d < 0.05)[0]
    return int(near[0]) if len(near) else int(np.argmin(d))


class Episode:
    def __init__(self, ep, rng):
        self.s, self.o = ep["state"], fill(ep["obj"])
        good = np.nonzero(np.isfinite(self.o).all(2).all(0))[0]
        self.slots = np.sort(rng.choice(good, 500, replace=len(good) < 500))
        self.cube = self.slots < N_CUBE                           # which of the 500 slots are cube points
        self.g = reach_frame(self.s, self.o)

    def inputs(self, t):
        past = [max(0, t - i) for i in range(9, -1, -1)]
        h, ob = self.s[past], self.o[past][:, self.slots]
        return (h, ob) if np.isfinite(h).all() and np.isfinite(ob).all() else None

    def future(self, t):
        return self.s[[min(len(self.s) - 1, t + i) for i in range(1, 31)]]


def shifted(h, ob, cube, what, v):
    h, ob = h.copy(), ob.copy()
    if what == "cube":
        ob[:, cube] += v
    elif what == "tray":
        ob[:, ~cube] += v
    else:                                                          # the whole scene
        h += v
        ob += v
    return h, ob


def scan(core, episodes):
    """Median response per (what, shift size), over queries and the 4 directions; + the closest approach."""
    res, close = {}, {"none": [], "cube 10cm": []}
    for e, ep in episodes.items():
        for t in (ep.g - 20, ep.g - 10):
            x = ep.inputs(t) if t >= 0 else None
            if x is None:
                continue
            h, ob = x
            c0 = ob[-1, ep.cube].mean(0)
            P0 = core.predict(h, ob)[:, :5].mean(1)
            k = int(np.argmin(np.linalg.norm(P0 - c0, axis=1)))
            close["none"].append(np.linalg.norm(P0[k] - c0))
            for what in ("cube", "tray", "scene"):
                for a in SHIFTS:
                    for v in (np.array([a, 0, 0]), np.array([-a, 0, 0]), np.array([0, a, 0]), np.array([0, -a, 0])):
                        P = core.predict(*shifted(h, ob, ep.cube, what, v))[:, :5].mean(1)
                        res.setdefault((what, a, e in HELD), []).append((P[k] - P0[k]) @ v / (a * a))
                        if what == "cube" and a == 0.10:
                            close["cube 10cm"].append(np.min(np.linalg.norm(P - (c0 + v), axis=1)))
    return res, close


def show(core, ep, title, history=None):
    """history: {name: f(h) -> h} to pick how the hand's past is fed (history_test.py); None = the real one."""
    import matplotlib.pyplot as plt
    from matplotlib.widgets import RadioButtons, Slider

    fig, (top, side) = plt.subplots(1, 2, figsize=(13, 6.5))
    fig.subplots_adjust(bottom=0.25, left=0.16 if history else 0.08)
    fig.suptitle(title)
    lo, hi = 9, len(ep.s) - 1
    s_t = Slider(fig.add_axes([0.16, 0.13, 0.72, 0.03]), "time (frame)", lo, hi, valinit=max(lo, ep.g - 20), valstep=1)
    s_x = Slider(fig.add_axes([0.16, 0.08, 0.72, 0.03]), "cube dx (cm)", -15, 15, valinit=0, valstep=0.5)
    s_y = Slider(fig.add_axes([0.16, 0.03, 0.72, 0.03]), "cube dy (cm)", -15, 15, valinit=0, valstep=0.5)
    radio = RadioButtons(fig.add_axes([0.01, 0.4, 0.1, 0.2]), list(history)) if history else None

    def draw(_=None):
        t, v = int(s_t.val), np.array([s_x.val, s_y.val, 0.0]) / 100
        x = ep.inputs(t)
        if x is not None and radio is not None:
            x = (history[radio.value_selected](x[0]), x[1])
        for ax, (i, j), name in ((top, (0, 1), "top (x forward, y left)"), (side, (0, 2), "side (x, z)")):
            ax.clear()
            ax.set_title(name)
            ax.set_aspect("equal")
            if x is None:
                ax.text(0.5, 0.5, "missing data at this frame", transform=ax.transAxes, ha="center")
                continue
            h, ob = x
            hs, obs = shifted(h, ob, ep.cube, "cube", v)
            P0 = core.predict(h, ob)[:, :5].mean(1)
            P = core.predict(hs, obs)[:, :5].mean(1)
            fut = ep.future(t)[:, :5].mean(1)
            ax.scatter(obs[-1, ~ep.cube, i], obs[-1, ~ep.cube, j], s=2, c="0.7")
            ax.scatter(obs[-1, ep.cube, i], obs[-1, ep.cube, j], s=3, c="tab:red")
            ax.plot(h[:, :5].mean(1)[:, i], h[:, :5].mean(1)[:, j], "-o", c="tab:blue", ms=3, label="hand, past 1 s (as fed)")
            ax.plot(fut[:, i], fut[:, j], "--", c="k", lw=1, label="human's next 3 s")
            ax.plot(P0[:, i], P0[:, j], "-", c="tab:green", alpha=0.3, lw=3, label="plan, cube not moved")
            ax.plot(P[:, i], P[:, j], "-o", c="tab:green", ms=3, label="plan, cube moved")
            ax.scatter(*P[-1, [i, j]], marker="x", c="tab:green", s=60)
            if ax is top:
                c = obs[-1, ep.cube].mean(0)
                d = np.min(np.linalg.norm(P - c, axis=1))
                ax.set_xlabel(f"frame {t} (reach at {ep.g}); plan's closest approach to the cube {d * 100:.1f} cm")
                ax.legend(loc="upper left", fontsize=8)
        fig.canvas.draw_idle()

    for s in (s_t, s_x, s_y):
        s.on_changed(draw)
    if radio is not None:
        radio.on_clicked(draw)
    draw()
    plt.show()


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
    episodes = {e: Episode(raw[e], rng) for e in raw if e >= 2}   # 0 and 1 are recovery demos, not in training
    if a.show is not None:
        name = a.checkpoints[0]
        core = PolicyCore(conf["policy"]["model"], cfg.resolve(cfg.checkpoint_path(name, conf)), None)
        show(core, episodes[a.show], f"{a.model} {name}, episode {a.show}{' (held out)' if a.show in HELD else ''}")
        return
    print("response = how far the reach moves / how far the input moved (1 = follows, 0 = ignores); "
          "median over queries 1 s and 2 s before the reach, 4 directions; train | held-out episodes")
    for name in a.checkpoints:
        core = PolicyCore(conf["policy"]["model"], cfg.resolve(cfg.checkpoint_path(name, conf)), None)
        res, close = scan(core, episodes)
        cols = []
        for what in ("cube", "tray", "scene"):
            for s in SHIFTS:
                tr, he = np.median(res[(what, s, False)]), np.median(res[(what, s, True)])
                cols.append(f"{what} {s * 100:.0f}cm {tr:5.2f}|{he:5.2f}")
        print(f"{a.model} {name:6s}  " + "   ".join(cols) + f"   closest to cube: {np.median(close['none']) * 100:.1f} cm, "
              f"cube moved 10 cm {np.median(close['cube 10cm']) * 100:.1f} cm", flush=True)


if __name__ == "__main__":
    main()

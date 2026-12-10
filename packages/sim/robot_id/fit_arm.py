"""Fits sim/arm_model.py to a recording of the real arm and reports how well it does on data it was not fitted to.

    python fit_arm.py ../recordings/arm_dec10        (after extract.py; numpy + scipy)

Fit: run 0 without its "random" segment. Tests: run 0's random segment, and the whole of run 1.
Writes sim/arm_params.json and <recording>/fit.npz (real vs models, for plots)."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
from arm_model import AXES, DT, PARAMS_PATH, REFERENCE, quat_to_rotvec, simulate_axis  # noqa: E402

RANDOM = 5
rec = Path(sys.argv[1])
D = np.load(rec / "arm.npz")
cmd, pose = D["cmd"], D["pose"]


def six(rows, q0):
    """(t, xyz, quat) rows -> (N, 6): position + rotation vector from q0."""
    return np.array([np.r_[r[1:4], quat_to_rotvec(r[4:8], q0)] for r in rows])


def load_run(k):
    run = D[f"run{k}"]
    a, b = run[0, 0], run[-1, 0]
    t = np.arange(a, b, DT)
    c = cmd[(cmd[:, 0] >= a - 0.05) & (cmd[:, 0] <= b)]
    p = pose[(pose[:, 0] >= a - 1) & (pose[:, 0] <= b + 1)]
    q0 = p[np.searchsorted(p[:, 0], a), 4:8]
    C, P = six(c, q0), six(p, q0)
    i = np.clip(np.searchsorted(c[:, 0], t, side="right") - 1, 0, len(c) - 1)      # zero-order hold
    u = C[i]
    y = np.stack([np.interp(t, p[:, 0], P[:, j]) for j in range(6)], 1)
    seg = run[np.clip(np.searchsorted(run[:, 0], t, side="right") - 1, 0, len(run) - 1), 1].astype(int)
    return {"t": t, "u": u, "y": y, "seg": seg}


runs = [load_run(0), load_run(1)]
train = runs[0]["seg"] != RANDOM
SAMPLE = 8                                       # compare every 8th step (16 ms)


def sim_axis(run, j, p):
    return simulate_axis(run["u"][:, j], p, REFERENCE, REFERENCE["a_max" if j < 3 else "a_max_rot"], y0=run["y"][0, j])


def as_params(x):
    return dict(zip(("delay", "w", "z", "f", "bias"), x))


params = {}
for j, name in enumerate(AXES):
    rot = j >= 3
    lo = [0.0, 3.0, 0.05, 0.0, -0.05 if rot else -0.02]
    hi = [0.30, 80.0, 5.0, 8.0 if rot else 1.5, 0.05 if rot else 0.02]
    x0s = [[0.08, 15.0, 1.0, 0.3 if rot else 0.1, 0.0], [0.05, 8.0, 0.5, 0.05, 0.0]]

    def res(x):
        return (sim_axis(runs[0], j, as_params(x)) - runs[0]["y"][:, j])[train][::SAMPLE]

    best = min((least_squares(res, x0, bounds=(lo, hi), loss="soft_l1", f_scale=0.01 if rot else 0.003,
                              diff_step=[0.05, 0.03, 0.05, 0.05, 0.05] if True else None,
                              x_scale=[0.03, 5.0, 0.3, 0.2, 0.005]) for x0 in x0s), key=lambda r: r.cost)
    params[name] = {k: round(float(v), 5) for k, v in as_params(best.x).items()}
    p = params[name]
    unit, s = ("deg", 180 / np.pi) if rot else ("mm", 1000)
    print(f"{name:2s}: delay {p['delay'] * 1e3:5.1f} ms, arm w {p['w']:5.1f} rad/s, zeta {p['z']:.2f}, friction stops it "
          f"{p['f'] / p['w'] ** 2 * s:.2f} {unit} short, bias {p['bias'] * s:+.2f} {unit}", flush=True)

PARAMS_PATH.write_text(json.dumps({"recording": rec.name, "reference": REFERENCE, "axes": params}, indent=2) + "\n")


# --- how good: against simpler models and against the real arm's own repeatability ---------------------------------
def lag_model(run, j, delay, tau):
    """Delay + first-order lag (what tips_sim.py's sliders did)."""
    u = run["u"][np.clip(np.arange(len(run["t"])) - int(delay / DT), 0, None), j]
    a = 1 - np.exp(-DT / max(tau, 1e-4))
    out, y = np.empty(len(u)), run["y"][0, j]
    for i, v in enumerate(u):
        y += a * (v - y)
        out[i] = y
    return out


lag = []
for j in range(6):
    r = least_squares(lambda x: (lag_model(runs[0], j, *x) - runs[0]["y"][:, j])[train][::SAMPLE], [0.1, 0.2],
                      bounds=([0, 0.01], [0.4, 1.0]), diff_step=0.05)
    lag.append(r.x)


def predict(run, kind):
    if kind == "perfect tracking":
        return run["u"]
    if kind == "MPC reference only":
        return np.stack([sim_axis(run, j, {"delay": 0, "w": 200.0, "z": 1.0, "f": 0.0, "bias": 0.0})
                         for j in range(6)], 1)
    if kind == "delay + lag (fitted)":
        return np.stack([lag_model(run, j, *lag[j]) for j in range(6)], 1)
    return np.stack([sim_axis(run, j, params[n]) for j, n in enumerate(AXES)], 1)


def errors(real, sim, mask):
    e = (sim - real)[mask]
    return (np.sqrt(np.mean(np.sum(e[:, :3] ** 2, 1))) * 1e3, np.percentile(np.linalg.norm(e[:, :3], axis=1), 95) * 1e3,
            np.degrees(np.sqrt(np.mean(np.sum(e[:, 3:] ** 2, 1)))))


tests = {"run 2 (unseen)": (runs[1], np.ones(len(runs[1]["t"]), bool)),
         "random path, run 1 (unseen)": (runs[0], runs[0]["seg"] == RANDOM)}
store = {}
for title, (run, mask) in tests.items():
    print(f"\n{title}: position RMS / p95 (mm), rotation RMS (deg)")
    for kind in ("perfect tracking", "MPC reference only", "delay + lag (fitted)", "fitted arm model"):
        sim = predict(run, kind)
        rms, p95, rot = errors(run["y"], sim, mask)
        print(f"  {kind:22s} {rms:6.2f} {p95:6.2f} {rot:6.2f}")
        if run is runs[1]:
            store[kind.replace(" ", "_")] = sim[::SAMPLE]
# the floor: the real arm's two runs of the same script against each other
n = int(170 / DT)
a, b = (r["y"][:n] for r in runs)
rms, p95, rot = errors(a, b, np.ones(n, bool))
print(f"\nreal arm run 1 vs run 2 (nothing can do better): {rms:.2f} {p95:.2f} {rot:.2f}")
np.savez(rec / "fit.npz", t=runs[1]["t"][::SAMPLE] - runs[1]["t"][0], real=runs[1]["y"][::SAMPLE],
         cmd=runs[1]["u"][::SAMPLE], seg=runs[1]["seg"][::SAMPLE], **store)

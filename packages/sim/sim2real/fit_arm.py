"""Refit the real-arm controller model (sim/real_arm.py) on the Dec 11 sim2real logs (the whole workspace).

The Dec 10 fit (robot_id/fit_dynamics.py) only saw ~home. Here: the grid run (90 poses, 13.4 min) is cut into windows
of WIN poses; each window is replayed from the robot's measured joints at its start, with the controller already
pulling towards the command it had then (so the friction "stretch" starts as on the robot). Fit on the even windows,
test on the odd ones and on touch2 / kin (never fitted). Residual: flange position (/4 mm), rotation (/1 deg),
joints (/1.5 deg), sampled at 10 Hz.

    cd packages/deploy
    env IMITATE_DEPLOY_CONFIG=config/s2r/station.yaml IMITATE_DEPLOY_OVERRIDES=config/sim_s2r.yaml \\
        uv run --no-project --with mujoco --with numpy --with pyyaml --with scipy \\
        python ../sim/sim2real/fit_arm.py [--iters 30] [--workers 30] [--start dec10|FILE] [--eval-only FILE]
-> sim/real_arm_params_dec12.json (select it with sim.arm_params in sim_s2r.yaml) + logs/dec12/fit_arm.json
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PACKAGES = HERE.parents[1]
sys.path[:0] = [str(PACKAGES / "common"), str(PACKAGES / "deploy"), str(PACKAGES / "sim"), str(HERE),
                str(HERE / "station")]

LOGS = HERE / "logs" / "dec12"
OUT = PACKAGES / "sim" / "sim" / "real_arm_params_dec12.json"
WIN = 4                 # grid poses per window
DT_SAMPLE = 0.1
# name, start (Dec 10 fit is used instead when --start dec10), low, high, log scale
SPEC = [("delay", 0.06, 0.0, 0.2, False),
        *[(f"kp_pos{i}", 1000.0, 50.0, 8000.0, True) for i in range(3)],
        *[(f"kp_rot{i}", 30.0, 2.0, 600.0, True) for i in range(3)],
        ("zeta_pos", 1.0, 0.2, 3.0, True), ("zeta_rot", 0.5, 0.1, 3.0, True),
        *[(f"friction{i}", f, 0.02, 8.0, True) for i, f in enumerate([0.3, 2.0, 1.2, 0.5, 0.7, 1.4, 1.1])],
        ("armature_big", 0.2, 0.02, 2.0, True), ("armature_wrist", 0.4, 0.01, 2.0, True),
        ("joint_damping", 0.05, 0.005, 10.0, True), ("k_null", 10.0, 0.05, 100.0, True),
        *[(f"force_offset{i}", 0.0, -40.0, 40.0, False) for i in range(3)],
        *[(f"torque_offset{i}", 0.0, -4.0, 4.0, False) for i in range(3)]]


def to_params(x):
    v = {s[0]: float(np.exp(xi) if s[4] else xi) for s, xi in zip(SPEC, x)}
    return {"delay": v["delay"], "kp_pos": [v[f"kp_pos{i}"] for i in range(3)],
            "kp_rot": [v[f"kp_rot{i}"] for i in range(3)], "zeta_pos": v["zeta_pos"], "zeta_rot": v["zeta_rot"],
            "friction": [v[f"friction{i}"] for i in range(7)], "armature_big": v["armature_big"],
            "armature_wrist": v["armature_wrist"], "joint_damping": v["joint_damping"], "k_null": v["k_null"],
            "force_offset": [v[f"force_offset{i}"] for i in range(3)],
            "torque_offset": [v[f"torque_offset{i}"] for i in range(3)]}


def from_params(p):
    flat = {"delay": p["delay"], "zeta_pos": p["zeta_pos"], "zeta_rot": p["zeta_rot"],
            "armature_big": p["armature_big"], "armature_wrist": p["armature_wrist"],
            "joint_damping": p["joint_damping"], "k_null": p["k_null"]}
    for k, n in (("kp_pos", 3), ("kp_rot", 3), ("friction", 7), ("force_offset", 3), ("torque_offset", 3)):
        vals = p.get(k, [0.0] * n)
        flat.update({f"{k}{i}": vals[i] for i in range(n)})
    out = []
    for s in SPEC:
        v = float(np.clip(flat[s[0]], s[2], s[3]))
        out.append(np.log(v) if s[4] else v)
    return np.array(out)


def windows():
    """[(log name, t_start, t_end, set)] set = fit | test."""
    out = []
    L = np.load(LOGS / "grid_real.npz")
    tr, tt = L["trial"], L["t_tick"]
    trials = sorted(set(tr[tr >= 0]))
    for w, k in enumerate(range(0, len(trials), WIN)):
        ks = trials[k:k + WIN]
        a = float(tt[tr == ks[0]][0])
        b = float(tt[tr == ks[-1]][-1])
        out.append(("grid", a, b, "fit" if w % 2 == 0 else "test"))
    # touch (first run) is fitted too: near-table postures the grid doesn't cover; touch2 (its repeat) and kin test
    for name, use in (("touch", "fit"), ("touch2", "test"), ("kin", "test")):
        L = np.load(LOGS / f"{name}_real.npz")
        tr, tt = L["trial"], L["t_tick"]
        trials = sorted(set(tr[tr >= 0]))
        for k in range(0, len(trials), 3):                  # windows of 3 spots / poses
            ks = trials[k:k + 3]
            out.append((name, float(tt[tr == ks[0]][0]), float(tt[tr == ks[-1]][-1]), use))
    return out


class Replayer:
    def __init__(self):
        import mujoco
        from imitate_common import contract
        from sim_run import make_station, clear_table
        self.mj = mujoco
        self.st = make_station()
        clear_table(self.st)
        m = self.st.m
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)   # arm only: the grid keeps >= 4 cm clearance
        self.arm_qadr = np.array([m.joint(n).qposadr[0] for n in contract.ARM_JOINT_NAMES])
        self.logs = {}

    def log(self, name):
        if name not in self.logs:
            self.logs[name] = dict(np.load(LOGS / f"{name}_real.npz", allow_pickle=False))
        return self.logs[name]

    def __call__(self, params, win):
        from sim.real_arm import RealArmController, _log
        from s2r_common import quat_to_mat
        mj, st = self.mj, self.st
        m, d = st.m, st.d
        name, a, b, _ = win
        L = self.log(name)
        q0 = np.array([np.interp(a, L["t_arm_q"], L["arm_q"][:, j]) for j in range(7)])
        h0 = np.array([np.interp(a, L["t_hand"], L["hand_q"][:, j]) for j in range(17)])
        mj.mj_resetData(m, d)
        from sim_run import clear_table
        clear_table(st)
        d.qpos[self.arm_qadr] = q0
        d.qpos[st.hand_qadr] = h0
        d.ctrl[st.hand_acts] = h0
        d.qvel[:] = 0
        mj.mj_forward(m, d)
        ctl = RealArmController(m, d, params)
        ctl.reset()
        # the controller already pulls towards the last command before the window (the arm sits off it)
        ic = int(np.searchsorted(L["t_arm_cmd"], a, side="right")) - 1
        if ic >= 0:
            c = L["arm_cmd"][ic]
            u = np.r_[c[:3], _log(quat_to_mat(c[3:]) @ ctl.R0.T)]
            ctl.r, ctl.rv = u.copy(), np.zeros(6)
            ctl.history.clear()
            ctl.history.append((-np.inf, u))
            ctl.target = (c[:3], quat_to_mat(c[3:]))
        ic += 1
        ih = int(np.searchsorted(L["t_hand_cmd"], a, side="right"))
        ts = np.arange(a + DT_SAMPLE, b, DT_SAMPLE)
        pos, rot, q = np.zeros((len(ts), 3)), np.zeros((len(ts), 3)), np.zeros((len(ts), 7))
        t0 = d.time
        for n, t in enumerate(ts):
            while d.time - t0 + a < t - 1e-9:
                tn = d.time - t0 + a
                while ic < len(L["t_arm_cmd"]) and L["t_arm_cmd"][ic] <= tn:
                    c = L["arm_cmd"][ic]
                    ctl.set_target(c[:3], c[3:])
                    ic += 1
                while ih < len(L["t_hand_cmd"]) and L["t_hand_cmd"][ih] <= tn:
                    d.ctrl[st.hand_acts] = L["hand_cmd"][ih]
                    ih += 1
                ctl.compute()
                mj.mj_step(m, d)
            mj.mj_kinematics(m, d)
            p, R = ctl.pose()
            pos[n], q[n] = p, d.qpos[self.arm_qadr]
            rot[n] = _log(R @ self._real_R(L, t).T)
        real_p = np.stack([np.interp(ts, L["t_arm"], L["arm_pose"][:, j]) for j in range(3)], 1)
        real_q = np.stack([np.interp(ts, L["t_arm_q"], L["arm_q"][:, j]) for j in range(7)], 1)
        cmd = L["arm_cmd"][np.clip(np.searchsorted(L["t_arm_cmd"], ts, side="right") - 1, 0, None)]
        return {"t": ts, "pos": pos, "real_pos": real_p, "rot": rot, "q": q, "real_q": real_q, "cmd": cmd}

    @staticmethod
    def _real_R(L, t):
        from s2r_common import quat_to_mat
        i = int(np.clip(np.searchsorted(L["t_arm"], t), 0, len(L["t_arm"]) - 1))
        return quat_to_mat(L["arm_pose"][i, 3:])


REP = None


def _init():
    global REP
    REP = Replayer()


def _run(args):
    x, win = args
    try:
        return REP(to_params(x), win)
    except Exception as e:                          # unstable parameters: a large residual instead of a crash
        return {"error": repr(e)}


def residual_of(r, n_expected):
    if "error" in r:
        return np.full(n_expected, 50.0)
    res = np.concatenate([((r["pos"] - r["real_pos"]) / 0.004).ravel(), (r["rot"] / np.radians(1.0)).ravel(),
                          ((r["q"] - r["real_q"]) / np.radians(1.5) * np.sqrt(3 / 7)).ravel()])
    return np.where(np.isfinite(res), np.clip(res, -50, 50), 50.0)


def settled_mask(r):
    """Samples in the last 0.5 s of each hold: the command has not changed for >= 1.5 s."""
    c = r["cmd"][:, :3]
    still = np.r_[True, np.linalg.norm(np.diff(c, axis=0), axis=1) < 1e-6]
    run = np.zeros(len(c))
    for i in range(1, len(c)):
        run[i] = run[i - 1] + DT_SAMPLE if still[i] else 0.0
    return run >= 1.5


def summarize(rs, wins):
    out = {}
    for group in ("fit", "test", "touch", "touch2", "kin"):
        sel = [r for r, w in zip(rs, wins) if "error" not in r and
               ((w[0] == "grid" and w[3] == group) or w[0] == group)]
        if not sel:
            continue
        ep = np.concatenate([np.linalg.norm(r["pos"] - r["real_pos"], axis=1) for r in sel]) * 1e3
        er = np.degrees(np.concatenate([np.linalg.norm(r["rot"], axis=1) for r in sel]))
        eq = np.degrees(np.sqrt(np.mean(np.concatenate([(r["q"] - r["real_q"]) ** 2 for r in sel]))))
        st = [settled_mask(r) for r in sel]
        sp = np.concatenate([np.linalg.norm(r["pos"] - r["real_pos"], axis=1)[m] for r, m in zip(sel, st)]) * 1e3
        sr = np.degrees(np.concatenate([np.linalg.norm(r["rot"], axis=1)[m] for r, m in zip(sel, st)]))
        out[group] = {"pos_rms_mm": float(np.sqrt(np.mean(ep ** 2))), "rot_rms_deg": float(np.sqrt(np.mean(er ** 2))),
                      "joints_rms_deg": float(eq),
                      "settled_pos_median_mm": float(np.median(sp)) if len(sp) else None,
                      "settled_pos_p90_mm": float(np.percentile(sp, 90)) if len(sp) else None,
                      "settled_rot_median_deg": float(np.median(sr)) if len(sr) else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--start", default="dec10", help="dec10 (sim/real_arm_params.json) | a params json | spec")
    ap.add_argument("--eval-only", help="only evaluate this params json (or 'dec10')")
    a = ap.parse_args()
    wins = windows()
    fit_w = [w for w in wins if w[3] == "fit"]
    pool = mp.get_context("spawn").Pool(a.workers, initializer=_init)

    def load(spec):
        p = PACKAGES / "sim" / "sim" / "real_arm_params.json" if spec == "dec10" else Path(spec)
        return from_params(json.loads(p.read_text()))

    def evaluate(x, label):
        rs = pool.map(_run, [(x, w) for w in wins], chunksize=1)
        s = summarize(rs, wins)
        print(f"== {label}")
        for g, v in s.items():
            print(f"  {g:6s} pos RMS {v['pos_rms_mm']:5.1f} mm, rot RMS {v['rot_rms_deg']:4.1f} deg, joints RMS "
                  f"{v['joints_rms_deg']:4.1f} deg | settled pos median {v['settled_pos_median_mm']:5.1f} / p90 "
                  f"{v['settled_pos_p90_mm']:5.1f} mm, rot median {v['settled_rot_median_deg']:4.1f} deg", flush=True)
        return s, rs

    if a.eval_only:
        evaluate(load(a.eval_only), a.eval_only)
        return
    x0 = load(a.start) if a.start != "spec" else np.array([np.log(s[1]) if s[4] else s[1] for s in SPEC])
    lo = np.array([np.log(s[2]) if s[4] else s[2] for s in SPEC])
    hi = np.array([np.log(s[3]) if s[4] else s[3] for s in SPEC])
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
    before, _ = evaluate(x0, f"start ({a.start})")
    step = np.array([0.08 if s[4] else (0.008 if s[0] == "delay" else (0.1 if s[0].startswith("torque") else 0.8))
                     for s in SPEC])
    n_res = [len(np.arange(w[1] + DT_SAMPLE, w[2], DT_SAMPLE)) * 13 for w in fit_w]   # samples x (3 + 3 + 7)
    it, t_start = [0], time.time()

    def resid(rs):
        out = []
        for k, r in enumerate(rs):
            out.append(residual_of(r, n_res[k]))
        return np.concatenate(out)

    def fun(x):
        return resid(pool.map(_run, [(x, w) for w in fit_w], chunksize=1))

    def jac(x):
        h = np.where(x + step > hi, -step, step)
        xs = [x] + [x + h * np.eye(len(x))[i] for i in range(len(x))]
        rs = pool.map(_run, [(xi, w) for xi in xs for w in fit_w], chunksize=1)
        R = [resid(rs[i * len(fit_w):(i + 1) * len(fit_w)]) for i in range(len(xs))]
        it[0] += 1
        print(f"iteration {it[0]} ({time.time() - t_start:.0f} s): rms residual {np.sqrt(np.mean(R[0] ** 2)):.3f}",
              flush=True)
        OUT.write_text(json.dumps({"recording": "sim2real dec12 (in progress)", **to_params(x), "x": x.tolist()},
                                  indent=1) + "\n")
        return np.stack([(r - R[0]) / h[i] for i, r in enumerate(R[1:])], 1)

    from scipy.optimize import least_squares
    sol = least_squares(fun, x0, jac=jac, bounds=(lo, hi), loss="soft_l1", f_scale=1.5, x_scale=step * 4,
                        max_nfev=a.iters)
    params = to_params(sol.x)
    OUT.write_text(json.dumps({"recording": "sim2real dec12: grid even windows + touch (run 1)", **params, "x": sol.x.tolist()},
                              indent=1) + "\n")
    print(json.dumps({k: np.round(v, 3).tolist() for k, v in params.items()}))
    after, _ = evaluate(sol.x, "fitted (dec12)")
    (LOGS / "fit_arm.json").write_text(json.dumps({"before_dec10": before, "after_dec12": after, "params": params},
                                                  indent=1))
    print(f"-> {OUT}, {LOGS / 'fit_arm.json'}")
    pool.close()


if __name__ == "__main__":
    main()

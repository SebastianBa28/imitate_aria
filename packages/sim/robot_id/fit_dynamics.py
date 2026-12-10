"""Fits sim/real_arm.py (the real arm's controller in MuJoCo) to a recording, and tests it on data not fitted to.

    PYTHONPATH=../../common:../../deploy:.. python fit_dynamics.py ../recordings/arm_dec10 [--iters 25] [--workers 12]
(after extract.py; mujoco, numpy, scipy, pyyaml)

Fit: run 1 without its "random" segment, against the flange pose and the 7 joint angles. Tests: that random segment
and the whole of run 2. Writes sim/real_arm_params.json and <recording>/fit_dynamics.npz."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from deploy import config as cfg
from imitate_common import contract
from sim.real_arm import PARAMS_PATH, RealArmController, _log
from sim.robot import SimStation
from imitate_common.transforms import quat_to_matrix

TIMESTEP = 0.002
RANDOM = 5
TABLE_Z = -0.015
# name, start, low, high, log scale
SPEC = [("delay", 0.04, 0.0, 0.2, False),
        *[(f"kp_pos{i}", 600.0, 50.0, 5000.0, True) for i in range(3)],
        *[(f"kp_rot{i}", 25.0, 2.0, 400.0, True) for i in range(3)],
        ("zeta_pos", 1.0, 0.2, 3.0, True), ("zeta_rot", 1.0, 0.1, 3.0, True),
        *[(f"friction{i}", f, 0.02, 8.0, True) for i, f in enumerate([1.5, 1.5, 1.0, 1.0, 0.5, 0.4, 0.3])],
        ("armature_big", 0.2, 0.02, 2.0, True), ("armature_wrist", 0.1, 0.01, 1.0, True),
        ("joint_damping", 0.5, 0.01, 10.0, True), ("k_null", 5.0, 0.05, 100.0, True),
        *[(f"force_offset{i}", 0.0, -15.0, 15.0, False) for i in range(3)]]


def to_params(x):
    v = {s[0]: float(np.exp(xi) if s[4] else xi) for s, xi in zip(SPEC, x)}
    return {"delay": v["delay"], "kp_pos": [v[f"kp_pos{i}"] for i in range(3)],
            "kp_rot": [v[f"kp_rot{i}"] for i in range(3)], "zeta_pos": v["zeta_pos"], "zeta_rot": v["zeta_rot"],
            "friction": [v[f"friction{i}"] for i in range(7)], "armature_big": v["armature_big"],
            "armature_wrist": v["armature_wrist"], "joint_damping": v["joint_damping"], "k_null": v["k_null"],
            "force_offset": [v[f"force_offset{i}"] for i in range(3)]}


def enc(s, v):
    return np.log(v) if s[4] else v


class Replay:
    """One recorded run, replayed through the sim arm."""

    def __init__(self, rec):
        D = np.load(rec / "arm.npz")
        self.cmd, pose, J = D["cmd"], D["pose"], D["joints"]
        conf = cfg.load(rec / "station.yaml")
        home = conf["arm"]["home"]
        self.st = SimStation(conf, sim_conf={"objects": [], "table": {"z": TABLE_Z}, "timestep": TIMESTEP},
                             start_flange=home[:3], start_quat=home[3:])
        self.st.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        self.arm_qadr = np.array([self.st.m.joint(n).qposadr[0] for n in contract.ARM_JOINT_NAMES])
        self.runs = []
        for k in (0, 1):
            run = D[f"run{k}"]
            a, b = run[0, 0], run[-1, 0]
            t = np.arange(a + 0.034, b, 1 / 30)
            p = np.stack([np.interp(t, pose[:, 0], pose[:, j]) for j in (1, 2, 3)], 1)
            quat = pose[np.clip(np.searchsorted(pose[:, 0], t), 0, len(pose) - 1), 4:8]
            q = np.stack([np.interp(t, J[:, 0], J[:, j]) for j in range(1, 8)], 1)
            q0 = np.array([np.interp(a, J[:, 0], J[:, j]) for j in range(1, 8)])
            seg = run[np.clip(np.searchsorted(run[:, 0], t, side="right") - 1, 0, len(run) - 1), 1].astype(int)
            self.runs.append({"a": a, "t": t, "pos": p, "R": np.array([quat_to_matrix(x) for x in quat]), "q": q,
                              "q0": q0, "seg": seg})

    def __call__(self, params, k, until=None):
        """-> (pos (N, 3), rotation error vectors vs real (N, 3), joints (N, 7)) at the run's sample times."""
        st, run = self.st, self.runs[k]
        m, d = st.m, st.d
        mujoco.mj_resetData(m, d)
        d.qpos[self.arm_qadr] = run["q0"]
        from imitate_common import hand
        d.qpos[st.hand_qadr] = hand.NEUTRAL_RAD
        d.ctrl[st.hand_acts] = hand.NEUTRAL_RAD
        mujoco.mj_forward(m, d)
        ctl = RealArmController(m, d, params)
        ctl.reset()
        cmd = self.cmd
        i = np.searchsorted(cmd[:, 0], run["a"] - 0.05)
        t = run["t"] if until is None else run["t"][run["t"] < run["a"] + until]
        pos, rot, q = np.zeros((len(t), 3)), np.zeros((len(t), 3)), np.zeros((len(t), 7))
        for n, ts in enumerate(t):
            while d.time < ts - run["a"] - 1e-9:
                while i < len(cmd) and cmd[i, 0] - run["a"] <= d.time:
                    ctl.set_target(cmd[i, 1:4], cmd[i, 4:8])
                    i += 1
                ctl.compute()
                mujoco.mj_step(m, d)
            mujoco.mj_kinematics(m, d)
            p, R = ctl.pose()
            pos[n], rot[n], q[n] = p, _log(R @ run["R"][n].T), d.qpos[self.arm_qadr]
        return pos, rot, q


REPLAY = None


def init(rec):
    global REPLAY
    REPLAY = Replay(rec)


def residual(x):
    run = REPLAY.runs[0]
    pos, rot, q = REPLAY(to_params(x), 0)
    use = run["seg"] != RANDOM
    r = np.concatenate([((pos - run["pos"]) / 0.004)[use].ravel(), (rot / np.deg2rad(1.0))[use].ravel(),
                        ((q - run["q"]) / np.deg2rad(1.5) * np.sqrt(3 / 7))[use].ravel()])
    r = np.where(np.isfinite(r), r, 100.0)
    return r


def metrics(pos, rot, q, run, mask):
    e = np.linalg.norm(pos - run["pos"], axis=1)[mask]
    return (np.sqrt(np.mean(e ** 2)) * 1e3, np.percentile(e, 95) * 1e3,
            np.degrees(np.sqrt(np.mean(np.sum(rot[mask] ** 2, 1)))),
            np.degrees(np.sqrt(np.mean((q - run["q"])[mask] ** 2))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--resume", action="store_true", help="start from the saved parameters")
    a = ap.parse_args()
    rec = Path(a.recording).resolve()
    x0 = np.array([enc(s, s[1]) for s in SPEC])
    if a.resume and PARAMS_PATH.exists():
        x0 = np.array(json.loads(PARAMS_PATH.read_text())["x"])
    lo = np.array([enc(s, s[2]) for s in SPEC])
    hi = np.array([enc(s, s[3]) for s in SPEC])
    step = np.array([0.08 if s[4] else (0.008 if s[0] == "delay" else 0.4) for s in SPEC])
    pool = mp.get_context("spawn").Pool(a.workers, initializer=init, initargs=(rec,))
    it = [0]

    def fun(x):
        r = pool.apply(residual, (x,))
        return r

    def jac(x):
        h = np.where(x + step > hi, -step, step)
        rs = pool.map(residual, [x] + [x + h * np.eye(len(x))[i] for i in range(len(x))], chunksize=1)
        it[0] += 1
        print(f"iteration {it[0]}: rms residual {np.sqrt(np.mean(rs[0] ** 2)):.3f}", flush=True)
        J = np.stack([(r - rs[0]) / h[i] for i, r in enumerate(rs[1:])], 1)
        PARAMS_PATH.write_text(json.dumps({"recording": rec.name, **to_params(x), "x": x.tolist()}, indent=1) + "\n")
        return J

    sol = least_squares(fun, np.clip(x0, lo + 1e-6, hi - 1e-6), jac=jac, bounds=(lo, hi), loss="soft_l1", f_scale=1.5,
                        x_scale=step * 4, max_nfev=a.iters)
    params = to_params(sol.x)
    PARAMS_PATH.write_text(json.dumps({"recording": rec.name, **params, "x": sol.x.tolist()}, indent=1) + "\n")
    print(json.dumps({k: np.round(v, 3).tolist() for k, v in params.items()}))

    init(rec)
    out = {}
    tests = [("fitted data (run 1 without random)", 0, REPLAY.runs[0]["seg"] != RANDOM),
             ("UNSEEN random path (run 1)", 0, REPLAY.runs[0]["seg"] == RANDOM),
             ("UNSEEN run 2", 1, np.ones(len(REPLAY.runs[1]["t"]), bool))]
    sims = [REPLAY(params, 0), REPLAY(params, 1)]
    for title, k, mask in tests:
        rms, p95, rot, joint = metrics(*sims[k], REPLAY.runs[k], mask)
        print(f"{title}: position RMS {rms:.2f} mm, p95 {p95:.2f} mm, rotation RMS {rot:.2f} deg, joints RMS {joint:.2f} deg")
    run = REPLAY.runs[1]
    np.savez(rec / "fit_dynamics.npz", t=run["t"] - run["a"], real_pos=run["pos"], sim_pos=sims[1][0],
             rot_err=sims[1][1], real_q=run["q"], sim_q=sims[1][2], seg=run["seg"])
    pool.close()

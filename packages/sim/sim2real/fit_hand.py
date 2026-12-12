"""Fit the ORCA's servo response per joint from the `hand` test's steps (logs/dec12/hand_real.npz).

Model per joint (MuJoCo's position actuator on a joint whose inertia is dominated by its armature): the command,
delayed by `delay`, drives a 2nd-order system theta'' = wn^2 (u - theta) - 2 zeta wn theta', with a speed limit vmax
(the servo's profile velocity). Fitted on every step of that joint in the `steps` segment (1 s after each step),
skipping steps that end against a measured range end (the joint is blocked there).

Converted to MuJoCo with the joint's actual inertia I (the mass matrix diagonal at neutral): kp = wn^2 I,
kv = 2 zeta wn I - damping. The speed limit is not a MuJoCo actuator property; it is reported (the fit says how much
it matters).

    cd packages/deploy
    env IMITATE_DEPLOY_CONFIG=config/s2r/station.yaml IMITATE_DEPLOY_OVERRIDES=config/sim_s2r.yaml \\
        uv run --no-project --with mujoco --with numpy --with pyyaml --with scipy python ../sim/sim2real/fit_hand.py
-> logs/dec12/fit_hand.json (+ the sim_s2r.yaml block to paste, printed)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / p) for p in ("common", "deploy", "sim")] + [str(HERE), str(HERE / "station")]

LOGS = HERE / "logs" / "dec12"
DT = 0.001


def step_events(L, names):
    """{joint: [(t0, q_before, q_cmd, t, q)]} for each commanded step >= 5 deg in the `steps` segment."""
    s = names.index("steps")
    m = L["seg"] == s
    a, b = L["t_tick"][m][0], L["t_tick"][m][-1]
    tc, qc = L["t_hand_cmd"], L["hand_cmd"]
    k = np.where((tc >= a) & (tc <= b))[0]
    out = {}
    for i in k[1:]:
        d = qc[i] - qc[i - 1]
        j = int(np.argmax(np.abs(d)))
        if abs(d[j]) < np.radians(5):
            continue
        t0 = tc[i]
        w = (L["t_hand"] >= t0 - 0.05) & (L["t_hand"] <= t0 + 1.0)
        q_start = float(np.interp(t0, L["t_hand"], L["hand_q"][:, j]))
        out.setdefault(j, []).append((t0, q_start, float(qc[i, j]), L["t_hand"][w] - t0, L["hand_q"][w, j]))
    return out


def simulate(p, q0, u, t):
    delay, wn, zeta, vmax = p
    n = int(np.ceil((t[-1] + 0.01) / DT)) + 1
    tt = np.arange(n) * DT
    th, v = q0, 0.0
    out = np.empty(n)
    for i in range(n):
        uu = q0 if tt[i] < delay else u
        acc = wn * wn * (uu - th) - 2 * zeta * wn * v
        v = float(np.clip(v + acc * DT, -vmax, vmax))
        th += v * DT
        out[i] = th
    return np.interp(t, tt, out)


def fit_joint(events):
    """Delay by a grid scan (the residual is piecewise constant in it at this time step), wn and zeta by least
    squares at each delay. No speed limit: the steps never reach one (peak ~110 deg/s for the 15 deg steps)."""
    def res(x, delay):
        p = (delay, np.exp(x[0]), np.exp(x[1]), 1e3)
        return np.concatenate([(simulate(p, q0, u, t) - q) / np.radians(0.5) for _, q0, u, t, q in events])
    lo, hi = np.log([3.0, 0.3]), np.log([300.0, 5.0])
    best = None
    for delay in np.arange(0.02, 0.121, 0.005):
        sol = least_squares(res, np.log([25.0, 1.0]), bounds=(lo, hi), loss="soft_l1", f_scale=2.0, args=(delay,))
        if best is None or sol.cost < best[0]:
            best = (sol.cost, delay, sol.x)
    _, delay, x = best
    rms = float(np.sqrt(np.mean((res(x, delay) * 0.5) ** 2)))           # deg
    return (float(delay), float(np.exp(x[0])), float(np.exp(x[1])), np.inf), rms


def main():
    import mujoco
    from imitate_common import hand
    from sim_run import make_station
    P = np.load(HERE / "plans" / "hand.npz")
    names = [str(n) for n in P["seg_names"]]
    L = dict(np.load(LOGS / "hand_real.npz", allow_pickle=False))
    ev = step_events(L, names)
    # measured range ends (the compare report's ROM rows): steps ending beyond them are blocked -> skipped
    rom = json.loads((LOGS / "hand_rom_measured.json").read_text())["rom_deg"]
    st = make_station()
    m, d = st.m, st.d
    d.qpos[st.hand_qadr] = hand.NEUTRAL_RAD
    mujoco.mj_forward(m, d)
    Mdiag = np.zeros(m.nv)                                          # mass matrix diagonal at this (neutral) pose
    for i in range(m.nv):
        e = np.zeros(m.nv)
        e[i] = 1.0
        out_ = np.zeros(m.nv)
        mujoco.mj_mulM(m, d, out_, e)
        Mdiag[i] = out_[i]
    dofs = [m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in st.hand_acts]
    damping = m.dof_damping[dofs]
    out = {}
    for j, n in enumerate(hand.JOINT_NAMES):
        lo, hi = rom.get(n, [-1e9, 1e9])
        use = [e for e in ev.get(j, []) if lo + 1.0 < np.degrees(e[2]) < hi - 1.0]
        if not use:
            continue
        (delay, wn, zeta, vmax), rms = fit_joint(use)
        I = float(Mdiag[dofs[j]])
        kp, kv = wn * wn * I, max(2 * zeta * wn * I - float(damping[j]), 0.0)
        out[n] = {"delay_s": delay, "wn": wn, "zeta": zeta, "vmax_deg_s": float(np.degrees(vmax)), "inertia": I,
                  "kp": kp, "kv": kv, "fit_rms_deg": rms, "n_steps": len(use)}
        print(f"{n:11s} n={len(use)} delay {delay * 1e3:5.1f} ms  wn {wn:6.1f}  zeta {zeta:4.2f}  vmax "
              f"{np.degrees(vmax):6.0f} deg/s | I {I:.4f} -> kp {kp:.3f} kv {kv:.4f} | fit rms {rms:.2f} deg")
    (LOGS / "fit_hand.json").write_text(json.dumps(out, indent=1))
    print(f"-> {LOGS / 'fit_hand.json'}")


if __name__ == "__main__":
    main()

"""Gap report for one test: the robot's log vs the sim's replay of the same commands (sim_run.py replay).

    uv run --no-project --with numpy --with matplotlib python packages/sim/sim2real/compare.py \\
        logs/<session>/<test>_real.npz logs/<session>/<test>_sim.npz [--out logs/<session>/report_<test>]

Writes report.md (table: metric, robot, sim, gap, threshold, pass) + plots, and prints the table. Metrics per test
(README.md has the thresholds and why):
  every test  arm: flange position / rotation, sim vs robot over the run; arm joints; hand joints
  hand        ROM ends reached, step responses (delay, rise time, overshoot, steady-state error), rest currents
  grid        settled pose error vs command at each grid pose, robot vs sim; joints at each pose; reflexes
  touch       where contact starts (fingertip command height above the calibrated table), press force
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import sys  # noqa: E402
sys.path.insert(0, str(HERE / "station"))
from s2r_common import quat_angle_deg  # noqa: E402

JOINTS = ["wrist", "thumb_cmc", "thumb_abd", "thumb_mcp", "thumb_dip", "index_abd", "index_mcp", "index_pip",
          "middle_abd", "middle_mcp", "middle_pip", "ring_abd", "ring_mcp", "ring_pip", "pinky_abd", "pinky_mcp",
          "pinky_pip"]

THRESH = {   # metric -> (threshold, unit); pass = gap <= threshold
    "flange position RMS": (3.0, "mm"), "flange rotation RMS": (1.5, "deg"), "arm joints RMS": (3.0, "deg"),
    "hand joints RMS": (3.0, "deg"), "ROM end": (3.0, "deg"), "step delay": (0.02, "s"), "step rise time": (0.2, "rel"),
    "step overshoot": (3.0, "deg"), "step steady-state": (2.0, "deg"), "grid settled position": (3.0, "mm"),
    "grid settled rotation": (1.5, "deg"), "grid joints": (3.0, "deg"), "touch contact height": (3.0, "mm"),
}


def interp(t_src, x_src, t):
    x_src = np.asarray(x_src, float)
    if x_src.ndim == 1:
        return np.interp(t, t_src, x_src)
    return np.stack([np.interp(t, t_src, x_src[:, k]) for k in range(x_src.shape[1])], 1)


def rows_for(R, S, rows, name, real, sim, thr_key=None, unit=""):
    thr = THRESH.get(thr_key or name)
    gap = abs(sim - real) if thr is None or thr[1] != "rel" else abs(sim - real) / max(abs(real), 1e-9)
    ok = None if thr is None else bool(gap <= thr[0])
    rows.append((name, real, sim, gap, None if thr is None else thr[0], ok, unit or (thr[1] if thr else "")))


def common(R, S, rows, figs):
    t = R["t_arm"]
    t = t[(t >= 0) & (t <= min(R["t_arm"][-1], S["t_arm"][-1]))]
    if len(t) and len(S["t_arm"]):
        pr, ps = interp(R["t_arm"], R["arm_pose"][:, :3], t), interp(S["t_arm"], S["arm_pose"][:, :3], t)
        qr, qs = interp(R["t_arm"], R["arm_pose"][:, 3:], t), interp(S["t_arm"], S["arm_pose"][:, 3:], t)
        dp = np.linalg.norm(pr - ps, axis=1) * 1e3
        dr = np.array([quat_angle_deg(a, b) for a, b in zip(qr, qs)])
        rows.append(("flange position RMS", None, None, float(np.sqrt(np.mean(dp ** 2))), 3.0,
                     bool(np.sqrt(np.mean(dp ** 2)) <= 3.0), "mm (sim vs robot)"))
        rows.append(("flange rotation RMS", None, None, float(np.sqrt(np.mean(dr ** 2))), 1.5,
                     bool(np.sqrt(np.mean(dr ** 2)) <= 1.5), "deg"))
        figs["arm"] = (t, pr, ps, dp)
    if len(R.get("t_arm_q", [])) and len(S["t_arm_q"]):
        t = R["t_arm_q"]
        t = t[(t >= 0) & (t <= S["t_arm_q"][-1])]
        d = np.degrees(interp(R["t_arm_q"], R["arm_q"], t) - interp(S["t_arm_q"], S["arm_q"], t))
        v = float(np.sqrt(np.mean(d ** 2)))
        rows.append(("arm joints RMS", None, None, v, 3.0, bool(v <= 3.0), "deg"))
    t = R["t_hand"]
    t = t[(t >= 0) & (t <= S["t_hand"][-1])]
    if len(t):
        d = np.degrees(interp(R["t_hand"], R["hand_q"], t) - interp(S["t_hand"], S["hand_q"], t))
        per = np.sqrt(np.mean(d ** 2, axis=0))
        v = float(np.sqrt(np.mean(d ** 2)))
        rows.append(("hand joints RMS", None, None, v, 3.0, bool(v <= 3.0), "deg"))
        worst = np.argsort(per)[::-1][:3]
        rows.append(("  worst hand joints", None, None, None, None, None,
                     ", ".join(f"{JOINTS[k]} {per[k]:.1f}" for k in worst)))
        figs["hand"] = (t, interp(R["t_hand"], R["hand_q"], t), interp(S["t_hand"], S["hand_q"], t),
                        interp(R["t_hand_cmd"], R["hand_cmd"], t) if len(R["t_hand_cmd"]) else None)


def seg_spans(L, names, prefix):
    """{seg name: [(t_start, t_end), ...]} for segments whose name starts with prefix."""
    out, seg, t = {}, L["seg"], L["t_tick"]
    k = 0
    while k < len(seg):
        j = k
        while j + 1 < len(seg) and seg[j + 1] == seg[k]:
            j += 1
        n = names[int(seg[k])] if 0 <= int(seg[k]) < len(names) else str(seg[k])
        if n.startswith(prefix):
            out.setdefault(n, []).append((t[k], t[j] + 0.1))
        k = j + 1
    return out


def hand_test(R, S, names, rows):
    """ROM ends: the joint's angle over the last 0.5 s of each hold at an end; steps: response metrics."""
    for L, who in ((R, "robot"), (S, "sim")):
        L["_rom"] = {}
    spans = seg_spans(R, names, "rom_")
    end_gaps = []
    for seg, ((a, b),) in spans.items():
        j = JOINTS.index(seg[4:])
        vals = []
        for L in (R, S):
            # holds at the two ends: the two longest stretches where the command is constant
            tc, qc = L["t_hand_cmd"], L["hand_cmd"][:, j]
            k = (tc >= a) & (tc <= b)
            tc, qc = tc[k], qc[k]
            ends = [np.max(qc), np.min(qc)]
            got = []
            for e in ends:
                th = tc[np.abs(qc - e) < 1e-6]
                if not len(th):
                    got.append(np.nan)
                    continue
                m = (L["t_hand"] >= th[-1] - 0.5) & (L["t_hand"] <= th[-1])
                got.append(float(np.degrees(np.median(L["hand_q"][m, j]))))
            vals.append(got)
        for e, name in ((0, "upper"), (1, "lower")):
            gap = abs(vals[0][e] - vals[1][e])
            end_gaps.append(gap)
            rows.append((f"ROM {seg[4:]} {name}", vals[0][e], vals[1][e], gap, 3.0, bool(gap <= 3.0), "deg"))
    steps = step_metrics(R, names), step_metrics(S, names)
    for j in sorted(set(steps[0]) & set(steps[1])):
        for key, thr_key in (("delay", "step delay"), ("rise", "step rise time"), ("overshoot", "step overshoot"),
                             ("sse", "step steady-state")):
            r, s = np.nanmedian(steps[0][j][key]), np.nanmedian(steps[1][j][key])
            thr = THRESH[thr_key]
            gap = abs(s - r) / max(abs(r), 1e-9) if thr[1] == "rel" else abs(s - r)
            rows.append((f"step {JOINTS[j]} {key}", r, s, gap, thr[0], bool(gap <= thr[0]), thr[1]))
    if np.isfinite(R.get("hand_effort", np.array([np.nan]))).any():
        for seg, sp in seg_spans(R, names, "rest").items():
            for a, b in sp:
                m = (R["t_hand"] > b - 0.8) & (R["t_hand"] < b)
                cur = np.nanmedian(R["hand_effort"][m], axis=0)
                rows.append((f"rest current {seg} t={a:.0f}s", None, None, None, None, None,
                             "max |I| " + f"{np.nanmax(np.abs(cur)):.0f} mA ({JOINTS[int(np.nanargmax(np.abs(cur)))]})"))


def step_metrics(L, names):
    """Per joint: lists of delay (s, to 10 %), rise (10-90 %, s), overshoot (deg), steady-state error (deg)."""
    out = {}
    spans = seg_spans(L, names, "steps")
    for a, b in spans.get("steps", []):
        tc, qc = L["t_hand_cmd"], L["hand_cmd"]
        k = np.where((tc >= a) & (tc <= b))[0]
        for i in k[1:]:
            d = qc[i] - qc[i - 1]
            j = int(np.argmax(np.abs(d)))
            if abs(d[j]) < np.radians(5):
                continue
            t0, q0, q1 = tc[i], qc[i - 1, j], qc[i, j]
            m = (L["t_hand"] >= t0) & (L["t_hand"] <= t0 + 1.0)
            tt, y = L["t_hand"][m] - t0, (L["hand_q"][m, j] - q0) / (q1 - q0)
            if len(tt) < 5:
                continue
            r = out.setdefault(j, {"delay": [], "rise": [], "overshoot": [], "sse": []})
            i10 = np.argmax(y >= 0.1) if (y >= 0.1).any() else None
            i90 = np.argmax(y >= 0.9) if (y >= 0.9).any() else None
            r["delay"].append(tt[i10] if i10 is not None else np.nan)
            r["rise"].append(tt[i90] - tt[i10] if i10 is not None and i90 is not None else np.nan)
            r["overshoot"].append(float(np.degrees(max(0.0, (y.max() - 1)) * abs(q1 - q0))))
            r["sse"].append(float(np.degrees(abs(1 - np.median(y[tt > 0.7])) * abs(q1 - q0))))
    return out


def grid_test(R, S, names, rows):
    gp, gr, gj = [], [], []
    for trial in sorted(set(R["trial"][R["trial"] >= 0])):
        t_hold = R["t_tick"][R["trial"] == trial]
        a, b = t_hold[-1] - 0.5, t_hold[-1]
        out = []
        for L in (R, S):
            m = (L["t_arm"] >= a) & (L["t_arm"] <= b)
            mc = (L["t_arm_cmd"] >= a) & (L["t_arm_cmd"] <= b)
            if not m.any() or not mc.any():
                out.append(None)
                continue
            p, c = np.median(L["arm_pose"][m, :3], 0), L["arm_cmd"][mc][-1]
            q = L["arm_pose"][m][-1, 3:]
            mq = (L["t_arm_q"] >= a) & (L["t_arm_q"] <= b)
            out.append((np.linalg.norm(p - c[:3]) * 1e3, quat_angle_deg(q, c[3:]), p,
                        np.median(L["arm_q"][mq], 0) if mq.any() else None))
        if None in out:
            continue
        gp.append(np.linalg.norm(out[0][2] - out[1][2]) * 1e3)
        gr.append(abs(out[0][1] - out[1][1]))
        if out[0][3] is not None and out[1][3] is not None:
            gj.append(float(np.degrees(np.sqrt(np.mean((out[0][3] - out[1][3]) ** 2)))))
        rows.append((f"grid pose {trial}: settled error vs command", out[0][0], out[1][0], gp[-1], 3.0,
                     bool(gp[-1] <= 3.0), "mm (gap = sim vs robot)"))
    for name, v, thr, unit in (("grid settled position", gp, 3.0, "mm"), ("grid settled rotation", gr, 1.5, "deg"),
                               ("grid joints", gj, 3.0, "deg")):
        if v:
            rows.append((f"{name} (median / p90)", None, float(np.percentile(v, 90)), float(np.median(v)), thr,
                         bool(np.median(v) <= thr and np.percentile(v, 90) <= 2 * thr), unit))
    modes = R.get("robot_mode", np.array([]))
    n_reflex = int(np.sum(np.diff((np.asarray(modes) == 4).astype(int)) == 1)) if len(modes) else 0
    rows.append(("robot reflexes during the run", float(n_reflex), 0.0, None, None, n_reflex == 0, "count"))


class PadKinematics:
    """The lowest vertex of the index fingertip pad (base z) at measured arm + hand joints, with the sim's model.
    Needs IMITATE_DEPLOY_CONFIG / IMITATE_DEPLOY_OVERRIDES as for sim_run.py (the sim's table comes from them)."""

    def __init__(self):
        import mujoco
        sys.path[:0] = [str(HERE.parents[1] / p) for p in ("common", "deploy", "sim")] + [str(HERE)]
        from sim_run import make_station
        from imitate_common import contract
        self.mj = mujoco
        self.st = make_station()
        m = self.st.m
        self.d = mujoco.MjData(m)
        self.arm_qadr = [m.joint(n).qposadr[0] for n in contract.ARM_JOINT_NAMES]
        self.geoms = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                      and m.body(m.geom_bodyid[g]).name.startswith("index_fingertip")]

    def pad_z(self, q_arm, q_hand):
        m, d = self.st.m, self.d
        d.qpos[:] = self.st.d.qpos
        d.qpos[self.arm_qadr] = q_arm
        d.qpos[self.st.hand_qadr] = q_hand
        self.mj.mj_kinematics(m, d)
        z = np.inf
        for g in self.geoms:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            z = min(z, float((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min()))
        return z

    def sim_table_z(self, x, y):
        """The sim's table top at (x, y) (after a table fit this differs from the calibrated plane)."""
        g = self.st.m.geom("table").id
        Rg = self.st.d.geom_xmat[g].reshape(3, 3)
        n, top = Rg[:, 2], self.st.d.geom_xpos[g] + self.st.m.geom_size[g][2] * Rg[:, 2]
        return float(top[2] - (n[0] * (x - top[0]) + n[1] * (y - top[1])) / n[2])


def _seg_times(L, names, trial, seg):
    m = L["trial"] == trial
    tt, sg = L["t_tick"][m], L["seg"][m]
    k = [i for i, n in enumerate(names) if n == seg]
    return tt[np.isin(sg, k)]


def _median_in(L, key, tkey, a, b):
    k = (L[tkey] >= a) & (L[tkey] <= b)
    return np.median(L[key][k], 0) if k.any() else None


def touch_test(R, S, names, rows, plan_notes, observed=None):
    """Per spot, at the end of the 2 s press (last 0.6 s), geometric (the Franka's force estimate is useless for this
    light contact: HANDOVER finding 2):
      pad height   the index pad's lowest vertex above the calibrated table, from the measured arm + hand joints
                   (robot and sim through the same kinematics: gap = how differently the arm/finger settled)
      contact      robot: what the user saw (touch_observed.json next to the log); sim: index-table contact in the
                   press. Pass = same answer.
      sim force    the sim's contact force in the press (robot: not measurable)
    """
    try:
        kin = PadKinematics()
    except Exception as e:                     # no mujoco / station config: skip the geometric part
        rows.append(("touch: pad kinematics unavailable", None, None, None, None, None, repr(e)[:80]))
        return
    spots = {s.get("trial", k): s for k, s in enumerate(plan_notes.get("touch_spots", []))}
    obs = (observed or {}).get("touched")
    agree = []
    for trial in sorted(set(R["trial"][R["trial"] >= 0])):
        sp = spots.get(int(trial), {})
        x, y = sp.get("spot", [np.nan, np.nan])
        z_cal = sp.get("table_z", np.nan)
        res = []
        for L in (R, S):
            pr = _seg_times(L, names, trial, "press")
            if not len(pr):
                res.append(None)
                continue
            a, b = pr[-1] - 0.6, pr[-1] + 0.1
            qa, qh = _median_in(L, "arm_q", "t_arm_q", a, b), _median_in(L, "hand_q", "t_hand", a, b)
            res.append(None if qa is None or qh is None else (kin.pad_z(qa, qh) - z_cal) * 1e3)
        if None in res:
            continue
        rows.append((f"touch spot {int(trial) + 1} [{x:.2f}, {y:+.2f}]: pad above calibrated table at press",
                     res[0], res[1], abs(res[0] - res[1]), 3.0, bool(abs(res[0] - res[1]) <= 3.0), "mm"))
        # sim contact + force over the press
        pr = _seg_times(S, names, trial, "press")
        m = (S["t_hand"] >= pr[0]) & (S["t_hand"] <= pr[-1] + 0.1)
        c_sim = bool(any("index" in c and "table" in c for c in S["contacts"][m])) if "contacts" in S else None
        f_sim = float(np.median(S["o_f_ext"][m & (S["t_hand"] >= pr[-1] - 0.6), 2])) if "o_f_ext" in S else np.nan
        c_real = bool(obs[int(trial)]) if obs is not None and int(trial) < len(obs) else None
        ok = None if c_real is None or c_sim is None else (c_real == c_sim)
        if ok is not None:
            agree.append(ok)
        rows.append((f"touch spot {int(trial) + 1}: contact (robot: observed)",
                     None if c_real is None else float(c_real), None if c_sim is None else float(c_sim), None, None,
                     ok, f"1 = touched; sim table here {(kin.sim_table_z(x, y) - z_cal) * 1e3:+.1f} mm vs calibrated; "
                         f"sim force {f_sim:.1f} N"))
    if agree:
        rows.append(("touch: contact agrees (spots)", None, None, float(sum(agree)), float(len(agree)),
                     all(agree), "count"))


def touch_test_force(R, S, names, rows, plan_notes):
    """(Old metric, kept for reference: unreliable on the robot, see touch_test.) Contact onset per spot: the first
    time the vertical contact force exceeds 2 N above its value at the start of the descent (robot: the Franka's
    o_f_ext estimate; sim: contact forces), as the commanded fingertip height above the calibrated table there. The
    plan descends at 3 mm/s from +10 mm to -4 mm."""
    spots = {s.get("trial", k): s for k, s in enumerate(plan_notes.get("touch_spots", []))}
    for trial in sorted(set(R["trial"][R["trial"] >= 0])):
        res = []
        for L in (R, S):
            tt = L["t_tick"][(L["trial"] == trial)]
            segs = L["seg"][(L["trial"] == trial)]
            ds = [k for k, n in enumerate(names) if n in ("descent", "press")]
            td = tt[np.isin(segs, ds)]
            if not len(td) or not len(L["t_franka"]):
                res.append(None)
                continue
            a, b = td[0], td[-1]
            m = (L["t_franka"] >= a - 0.3) & (L["t_franka"] <= b)
            f = np.abs(L["o_f_ext"][m, 2])
            base = np.median(f[:5]) if len(f) >= 5 else 0.0
            on = np.where(f > base + 2.0)[0]
            if not len(on):
                res.append((np.nan, float(f.max() - base)))
                continue
            t_on = L["t_franka"][m][on[0]]
            h = 10.0 - (t_on - a) * 3.0                     # mm above the table, from the descent profile
            res.append((h, float(np.median(f[-10:]) - base)))
        if None in res:
            continue
        gap = abs(res[0][0] - res[1][0])
        sp = spots.get(int(trial), {}).get("spot")
        rows.append((f"touch spot {trial} {sp}: contact at tip height", res[0][0], res[1][0], gap, 3.0,
                     bool(gap <= 3.0), "mm above calibrated table"))
        rows.append((f"touch spot {trial}: press force", res[0][1], res[1][1], abs(res[0][1] - res[1][1]), None,
                     None, "N"))


def plots(figs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if "arm" in figs:
        t, pr, ps, dp = figs["arm"]
        fig, ax = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
        for k, n in enumerate("xyz"):
            ax[k].plot(t, pr[:, k], label="robot")
            ax[k].plot(t, ps[:, k], label="sim", alpha=0.8)
            ax[k].set_ylabel(f"flange {n} (m)")
        ax[3].plot(t, dp)
        ax[3].set_ylabel("sim - robot (mm)")
        ax[0].legend()
        fig.tight_layout()
        fig.savefig(out / "arm.png", dpi=90)
        plt.close(fig)
    if "hand" in figs:
        t, qr, qs, qc = figs["hand"]
        fig, ax = plt.subplots(6, 3, figsize=(15, 14), sharex=True)
        for j, n in enumerate(JOINTS):
            a = ax.flat[j]
            if qc is not None:
                a.plot(t, np.degrees(qc[:, j]), "k:", lw=0.8, label="command")
            a.plot(t, np.degrees(qr[:, j]), label="robot")
            a.plot(t, np.degrees(qs[:, j]), label="sim", alpha=0.8)
            a.set_title(n, fontsize=9)
        ax.flat[0].legend(fontsize=7)
        ax.flat[-1].axis("off")
        fig.tight_layout()
        fig.savefig(out / "hand.png", dpi=80)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("real")
    ap.add_argument("sim")
    ap.add_argument("--plan", help="the plan .npz (default: plans/<test>.npz)")
    ap.add_argument("--out")
    a = ap.parse_args()
    R, S = dict(np.load(a.real, allow_pickle=False)), dict(np.load(a.sim, allow_pickle=False))
    test = str(R.get("test", Path(a.real).stem.split("_")[0]))
    P = np.load(a.plan or HERE / "plans" / f"{test}.npz")
    names = [str(n) for n in P["seg_names"]]
    notes = json.loads(str(P["notes"]))
    out = Path(a.out or Path(a.real).with_name(f"report_{Path(a.real).stem}"))
    out.mkdir(parents=True, exist_ok=True)
    obs_file = Path(a.real).with_name(f"{test}_observed.json")
    observed = json.loads(obs_file.read_text()) if obs_file.exists() else None
    rows, figs = [], {}
    common(R, S, rows, figs)
    {"hand": lambda: hand_test(R, S, names, rows), "grid": lambda: grid_test(R, S, names, rows),
     "touch": lambda: touch_test(R, S, names, rows, notes, observed)}.get(test, lambda: None)()
    plots(figs, out)

    def f(v):
        return "" if v is None else (f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v))
    lines = [f"# {test}: robot vs sim ({Path(a.real).name} / {Path(a.sim).name})", "",
             "| metric | robot | sim | gap | threshold | pass | unit |", "|---|---|---|---|---|---|---|"]
    for name, r, s, g, thr, ok, unit in rows:
        lines.append(f"| {name} | {f(r)} | {f(s)} | {f(g)} | {f(thr)} | "
                     f"{'' if ok is None else ('yes' if ok else '**no**')} | {unit} |")
    n_ok = sum(1 for r in rows if r[5] is True)
    n_all = sum(1 for r in rows if r[5] is not None)
    lines += ["", f"{n_ok} / {n_all} checks pass.", "", "![arm](arm.png)", "", "![hand](hand.png)"]
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines[:-4]))
    print(f"-> {out / 'report.md'}")


if __name__ == "__main__":
    main()

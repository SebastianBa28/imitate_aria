"""Run a test in the sim and log it in the robot's log format (station/s2r_common.LOG_KEYS).

  plan   a plan .npz, played like policy_node plays it on the robot (10 Hz, ROM clamp, workspace clip)
  replay a robot log (extract.py): the commands the robot got, at their recorded times, from the robot's measured
         start state (arm joints, hand, cube): what the sim does with exactly the robot's inputs

    cd packages/deploy
    S2R="IMITATE_DEPLOY_CONFIG=config/s2r/station.yaml IMITATE_DEPLOY_OVERRIDES=config/sim_s2r.yaml"
    UV="uv run --no-project --with mujoco --with numpy --with pyyaml --with scipy --with imageio[ffmpeg]"
    env $S2R $UV python ../sim/sim2real/sim_run.py plan ../sim/sim2real/plans/touch.npz --video touch.mp4
    env $S2R $UV python ../sim/sim2real/sim_run.py replay ../sim/sim2real/logs/touch_real.npz    # -> touch_sim.npz
Add --sim-params FILE (json, see fit.py) to run with fitted sim parameters.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGES = HERE.parents[1]
sys.path[:0] = [str(PACKAGES / "common"), str(PACKAGES / "deploy"), str(PACKAGES / "sim"), str(HERE / "station")]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from imitate_common import hand  # noqa: E402
from imitate_common.arm_kinematics import Panda  # noqa: E402
from s2r_common import mat_to_quat, quat_mul, rot_z, rotvec_to_quat  # noqa: E402

LOG_DT = 0.01          # s: the sim logs everything at 100 Hz (the robot: arm 30 Hz, hand 100 Hz)


class Logger:
    def __init__(self, st):
        self.st = st
        self.L = {k: [] for k in ("t", "arm_pose", "arm_q", "hand_q", "hand_qd", "hand_effort", "o_f_ext", "cube_pose",
                                  "tray_pose", "contacts")}
        self.cmd = {"t_arm_cmd": [], "arm_cmd": [], "t_hand_cmd": [], "hand_cmd": []}
        self.ticks = {"t_tick": [], "tick": [], "seg": [], "trial": [], "capture": []}
        self.cube_b = st.obj_bodies[0] if st.obj_bodies else None
        self.tray_b = st.obj_bodies[1] if len(st.obj_bodies) > 1 else None
        self.hand_dofs = [st.m.jnt_dofadr[st.m.actuator_trnid[a, 0]] for a in st.hand_acts]
        self.names = ["cube", "tray"]

    def _body_pose(self, b):
        if b is None:
            return np.full(7, np.nan)
        return np.r_[self.st.d.xpos[b], mat_to_quat(self.st.d.xmat[b].reshape(3, 3))]

    def sample(self, t):
        st, d = self.st, self.st.d
        p, q = st.flange_pose()
        L = self.L
        L["t"].append(t)
        L["arm_pose"].append(np.r_[p, q])
        L["arm_q"].append(st.arm_q())
        L["hand_q"].append(st.hand_q())
        L["hand_qd"].append(d.qvel[self.hand_dofs].copy())
        L["hand_effort"].append(d.actuator_force[st.hand_acts].copy())
        L["o_f_ext"].append(self._external_wrench())
        L["cube_pose"].append(self._body_pose(self.cube_b))
        L["tray_pose"].append(self._body_pose(self.tray_b))
        L["contacts"].append(sorted(f"{a}|{b}" for a, b in st.active_contacts(self.names)))

    def _external_wrench(self):
        """Sum of contact forces on the robot from the scene (table, objects), as a force in the base frame (N),
        the analogue of the Franka's o_f_ext_hat_k (which is also the force the robot exerts... sign: on the robot)."""
        st, m, d = self.st, self.st.m, self.st.d
        from sim import model as sim_model
        F = np.zeros(6)
        f6 = np.zeros(6)
        for i, c in enumerate(d.contact[:d.ncon]):
            r1 = m.geom_contype[c.geom1] == sim_model.ROBOT_CONTYPE
            r2 = m.geom_contype[c.geom2] == sim_model.ROBOT_CONTYPE
            if r1 == r2:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            fw = c.frame.reshape(3, 3).T @ f6[:3]          # force on geom2 from geom1, world frame
            F[:3] += fw if r2 else -fw
        return F

    def arrays(self):
        L, out = self.L, {}
        t = np.array(L["t"])
        for k in ("arm_pose", "arm_q", "hand_q", "hand_qd", "hand_effort", "o_f_ext", "cube_pose", "tray_pose"):
            out[k] = np.array(L[k])
        out["t_arm"] = out["t_arm_q"] = out["t_hand"] = out["t_franka"] = out["t_obj"] = t
        out["robot_mode"] = np.full(len(t), 2)
        out["contacts"] = np.array(["; ".join(c) for c in L["contacts"]])
        for k, v in {**self.cmd, **self.ticks}.items():
            out[k] = np.array(v)
        return out


def _monitor_init():
    return {"min_margin_deg": np.inf, "self": {}, "scene": {}, "min_clear_m": np.inf, "clear_at": None,
            "max_force_n": 0.0, "max_track_mm": 0.0, "clipped_rows": 0}


def run_plan(st, P, q_arm0=None, hand_q0=None, video=None, settle_s=1.0, monitor=None, cube_xyyaw=None):
    """Play plan P (dict of the plan npz) like policy_node; returns the log dict (also P's monitor stats in
    log['_monitor'] when monitor is a dict)."""
    from plans import table_clearance
    home = P["home"]
    st.reset(flange_pos=home[:3], flange_quat=home[3:], q_arm=q_arm0, hand_q=hand_q0)
    if cube_xyyaw is not None:
        _place_cube(st, *cube_xyyaw)
    elif not np.asarray(P["cube_rel"]).any():
        clear_table(st)                  # tests without objects run on a cleared table, at the robot too
    st.step(settle_s)
    log = Logger(st)
    conf = st.conf
    ws = conf["arm"]["workspace"]
    lo = np.array([ws["x"][0], ws["y"][0], ws["z"][0]])
    hi = np.array([ws["x"][1], ws["y"][1], ws["z"][1]])
    hz = float(P["hz"])
    T = len(P["seg"])
    mon = monitor if monitor is not None else _monitor_init()
    panda = Panda()
    t0 = st.t
    touch_rows = set()
    for a, b in np.asarray(P.get("touch_rows", np.zeros((0, 2), int))).reshape(-1, 2):
        touch_rows.update(range(int(a), int(b) + 1))
    trial, delta = None, (np.zeros(3), 0.0)
    rec = _Video(st, video) if video else None
    sub = int(round(1.0 / hz / LOG_DT))
    for i in range(T):
        t = st.t - t0
        pos, quat, q = P["arm_pos"][i], P["arm_quat"][i], P["hand_q"][i]
        if P["cube_rel"][i] and int(P["trial"][i]) != trial:
            trial = int(P["trial"][i])
            delta = _sim_cube_delta(st, P)
        if np.all(np.isfinite(pos)):
            if P["cube_rel"][i]:
                c0 = np.array([*P["cube_nominal"][:2], 0.0])
                pos = rot_z(delta[1]) @ (pos - c0) + c0 + delta[0]
                quat = quat_mul(rotvec_to_quat([0, 0, delta[1]]), quat)
            pc = np.clip(pos, lo, hi)
            if np.linalg.norm(pc - pos) > 1e-6:
                mon["clipped_rows"] += 1
            st.command_arm(pc, quat)
            log.cmd["t_arm_cmd"].append(t)
            log.cmd["arm_cmd"].append(np.r_[pc, quat])
        if np.all(np.isfinite(q)):
            qc = hand.clamp_rad(q)
            st.command_hand(qc)
            log.cmd["t_hand_cmd"].append(t)
            log.cmd["hand_cmd"].append(qc)
        for k, key in (("tick", i), ("seg", P["seg"][i]), ("trial", P["trial"][i]), ("capture", P["capture"][i])):
            log.ticks[k].append(key)
        log.ticks["t_tick"].append(t)
        for s in range(sub):
            st.step(LOG_DT)
            log.sample(st.t - t0)
            _monitor_step(st, mon, i in touch_rows, panda)
        if i % 2 == 0 or i in touch_rows:
            ok_touch = i in touch_rows
            if not ok_touch and st.arm_q() is not None:
                c = table_clearance(st, st.d)
                if c[0] < mon["min_clear_m"]:
                    mon["min_clear_m"], mon["clear_at"] = c[0], (i, c[1])
        if rec:
            rec.frame()
        if np.all(np.isfinite(P["arm_pos"][i])):
            p, _ = st.flange_pose()
            mon["max_track_mm"] = max(mon["max_track_mm"], float(np.linalg.norm(p - np.clip(pos, lo, hi)) * 1e3))
    if rec:
        rec.close()
    out = log.arrays()
    out["_monitor"] = np.array(json.dumps(mon, default=_jsonable))
    return out


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _monitor_step(st, mon, touch_ok, panda):
    q = st.arm_q()
    if q is not None:
        mon["min_margin_deg"] = min(mon["min_margin_deg"],
                                    float(np.degrees(np.min(np.minimum(q - panda.lower, panda.upper - q)))))
    for a, b in st.active_contacts(["cube", "tray"]):
        if b in ("table", "cube", "tray", "floor") or b.startswith("obj_"):
            allowed = touch_ok and a.startswith("index_") and b == "table"
            if not allowed:
                mon["scene"].setdefault(f"{a}|{b}", round(st.t, 2))
        else:
            mon["self"].setdefault(f"{a}|{b}", round(st.t, 2))
    mon["max_force_n"] = max(mon["max_force_n"], float(st.max_contact_n))


def check_run(st, P, log, conf, allow_touch=(), min_margin_deg=8.0, min_clear_m=0.03):
    mon = json.loads(str(log["_monitor"]))
    problems = []
    if mon["min_margin_deg"] < min_margin_deg:
        problems.append(f"an arm joint came {mon['min_margin_deg']:.1f} deg from its limit (< {min_margin_deg})")
    if mon["self"]:
        problems.append(f"self-collision: {mon['self']}")
    if mon["scene"]:
        problems.append(f"unplanned contact: {mon['scene']}")
    if mon["min_clear_m"] < min_clear_m:
        problems.append(f"the robot came {mon['min_clear_m'] * 100:.1f} cm from the table (row, body "
                        f"{mon['clear_at']}; < {min_clear_m * 100:.0f} cm)")
    if mon["clipped_rows"]:
        problems.append(f"{mon['clipped_rows']} arm targets outside arm.workspace (clipped)")
    summary = (f"joint margin >= {mon['min_margin_deg']:.1f} deg, table clearance >= {mon['min_clear_m'] * 100:.1f} cm "
               f"(outside touches), tracking <= {mon['max_track_mm']:.0f} mm, contact force <= {mon['max_force_n']:.1f} N")
    return problems, summary


def clear_table(st):
    """Put the objects far off the table (on the floor, out of reach)."""
    for k, b in enumerate(st.obj_bodies):
        j = st.m.body_jntadr[b]
        qa, va = st.m.jnt_qposadr[j], st.m.jnt_dofadr[j]
        st.d.qpos[qa:qa + 3] = [2.0 + 0.5 * k, 2.0, 0.0]
        st.d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
        st.d.qvel[va:va + 6] = 0
    mujoco.mj_forward(st.m, st.d)


def _place_cube(st, x, y, yaw, z=None):
    from plans import table_z
    b = st.obj_bodies[0]
    j = st.m.body_jntadr[b]
    qa, va = st.m.jnt_qposadr[j], st.m.jnt_dofadr[j]
    half = float(st.m.geom_size[[g for g in range(st.m.ngeom) if st.m.geom_bodyid[g] == b][0]][2])
    st.d.qpos[qa:qa + 3] = [x, y, (table_z(st, x, y) + half + 1e-4) if z is None else z]
    st.d.qpos[qa + 3:qa + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    st.d.qvel[va:va + 6] = 0
    mujoco.mj_forward(st.m, st.d)


def _sim_cube_delta(st, P):
    from s2r_common import yaw_mod
    b = st.obj_bodies[0]
    c, R = st.d.xpos[b], st.d.xmat[b].reshape(3, 3)
    x0, y0, yaw0 = P["cube_nominal"]
    return np.array([c[0] - x0, c[1] - y0, 0.0]), float(yaw_mod(R, ref=yaw0) - yaw0)


def replay(st, R, video=None):
    """Replay a robot log's commands (at their times) from its measured start state; returns the sim's log."""
    st.reset(flange_pos=R["arm_pose"][0, :3], flange_quat=R["arm_pose"][0, 3:], q_arm=R["arm_q"][0],
             hand_q=R["hand_q"][0])
    if "cube_pose" in R and len(R["cube_pose"]) and np.all(np.isfinite(R["cube_pose"][0])):
        c = R["cube_pose"][0]
        from s2r_common import quat_to_mat, yaw_mod
        _place_cube(st, c[0], c[1], yaw_mod(quat_to_mat(c[3:]), ref=0.0))
    else:
        clear_table(st)              # no tracked objects in the log: the robot's table was empty (as in run_plan)
    st.command_hand(R["hand_q"][0])
    log = Logger(st)
    rec = _Video(st, video) if video else None
    ia = ih = it = 0
    t_end = float(max(R["t_arm_cmd"][-1] if len(R["t_arm_cmd"]) else 0, R["t_hand_cmd"][-1] if len(R["t_hand_cmd"]) else 0)) + 2.0
    t0 = st.t
    n = 0
    while st.t - t0 < t_end:
        t = st.t - t0
        while ia < len(R["t_arm_cmd"]) and R["t_arm_cmd"][ia] <= t:
            c = R["arm_cmd"][ia]
            st.command_arm(c[:3], c[3:])
            log.cmd["t_arm_cmd"].append(R["t_arm_cmd"][ia])
            log.cmd["arm_cmd"].append(c)
            ia += 1
        while ih < len(R["t_hand_cmd"]) and R["t_hand_cmd"][ih] <= t:
            st.command_hand(R["hand_cmd"][ih])
            log.cmd["t_hand_cmd"].append(R["t_hand_cmd"][ih])
            log.cmd["hand_cmd"].append(R["hand_cmd"][ih])
            ih += 1
        while it < len(R["t_tick"]) and R["t_tick"][it] <= t:
            for k in ("t_tick", "tick", "seg", "trial", "capture"):
                log.ticks[k].append(R[k][it])
            it += 1
        st.step(LOG_DT)
        log.sample(st.t - t0)
        n += 1
        if rec and n % 10 == 0:
            rec.frame()
    if rec:
        rec.close()
    return log.arrays()


class _Video:
    def __init__(self, st, path, cams=("oak_1", "overview"), size=(640, 480)):
        import imageio.v2 as imageio
        self.st, self.cams = st, [c for c in cams if mujoco.mj_name2id(st.m, mujoco.mjtObj.mjOBJ_CAMERA, c) >= 0]
        self.r = mujoco.Renderer(st.m, size[1], size[0])
        self.w = imageio.get_writer(path, fps=10, quality=7, macro_block_size=8)

    def frame(self):
        imgs = []
        for c in self.cams:
            self.r.update_scene(self.st.d, camera=c)
            imgs.append(self.r.render())
        self.w.append_data(np.concatenate(imgs, axis=1))

    def close(self):
        self.w.close()


def make_station(sim_params=None):
    from deploy import config as cfg
    from sim.robot import SimStation
    conf = cfg.load()
    home = conf["arm"]["home"]
    st = SimStation(conf, conf.get("sim"), start_flange=home[:3], start_quat=home[3:])
    if sim_params:
        from fit import apply_params
        apply_params(st, json.loads(Path(sim_params).read_text()))
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plan", "replay"])
    ap.add_argument("path")
    ap.add_argument("--out", help="log .npz (default: next to the input, *_sim.npz)")
    ap.add_argument("--video", help="mp4 of the oak_1 and overview cameras")
    ap.add_argument("--sim-params", help="fitted sim parameters (fit.py)")
    a = ap.parse_args()
    st = make_station(a.sim_params)
    src = Path(a.path)
    D = dict(np.load(src, allow_pickle=False))
    if a.mode == "plan":
        q0 = np.radians(st.conf["arm"].get("home_joints_deg") or [2.8, -8.8, -6.9, -144.8, -3.7, 74.5, -1.4])
        log = run_plan(st, D, q_arm0=q0, video=a.video)
        problems, summary = check_run(st, D, log, st.conf)
        print(summary, *problems, sep="\n")
    else:
        log = replay(st, D, video=a.video)
    out = Path(a.out or src.with_name(src.stem.replace("_real", "") + "_sim.npz"))
    np.savez(out, **log)
    print(f"-> {out}")


if __name__ == "__main__":
    main()

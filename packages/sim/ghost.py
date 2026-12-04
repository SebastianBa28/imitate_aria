"""The trained policy alone, without the arm: a "ghost hand" of 8 keypoints that is always exactly where the policy
asked (perfect execution), next to the sim's table, cube and tray. Shows what the policy wants, independent of what
the robot can do.

--hand: a real ORCA hand instead (pixi run -e sim-policy hand): no Franka and no arm controller; the hand hangs from a
mocap body that is put exactly on the flange pose the policy's palm asks for (perfect arm tracking, sim.floating), its
fingers are physical joints driven like the real hand's, and the cube and tray are physical: the hand can push, grasp
and carry them. The policy sees the measured hand (as on the robot). "scripted grasp" (window / --grasp): the policy
moves the palm only and the fingers close on the cube (palm_track.py scripted_grasp), a closed hand holds the cube
(sim.sticky_grasp); off: the policy moves the fingers too and grasping is physical.

    cd packages/deploy
    pixi run -e sim-policy ghost                 # our model
    pixi run -e sim-policy ghost --model aina --chunk long --run    # preset: blend (default), anchor, crossfade, long
    pixi run -e sim-policy ghost --steps 10 --anchor 5 --crossfade 3 --slowdown 2   # any combination
    pixi run -e sim-policy hand --start config/sim_ep45.yaml    # a demo's start (episode_start.py --episode 45 --out ...)

Each tick (10 Hz, `speed` x real time) the runner (deploy/policies/palm_track.py:PalmTrackPolicy, the one the robot
uses) gets the ghost's 8 keypoints as the measured hand and the objects' ground-truth points, and its target becomes
the ghost's next pose. The objects do not move (nothing grasps them): only the reach and the hand closing are
meaningful.

Viewer: the ghost hand (green fingertips, blue wrist + knuckles, lines between them), its fingertip trail (yellow) and
the plan being played (small white dots). The robot is hidden.
Window: drag the cube / tray / palm start on the map (wheel turns an object), palm height and roll/pitch/yaw,
the four chunk settings of palm_track.py, combinable freely: steps played per 30-step plan (0 = blend: predict every
tick and blend, as PointTrackPolicy, the original; the others then do nothing), anchor steps, cross-fade steps,
slowdown; preset buttons fill them (blend, and config/sim_chunk_{anchor,crossfade,long}.yaml); speed; Place hand puts the ghost at the start pose (an open ORCA hand), Run / Pause.
The status line: time, plans predicted, fingertips to the cube, how closed the hand is (fingertip spread around
their mean; ~2 cm = closed on the cube in the demos).
"""
import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
MODES = ("blend", "anchor", "crossfade", "long")
CHUNK_ARGS = (("steps", "steps of each 30-step plan played before the next prediction, 0 = blend"),
              ("anchor", "anchor steps"), ("crossfade", "cross-fade steps"), ("slowdown", "slowdown factor"))
N_STATUS = 9          # t, plans, tips->cube, spread, running, tips x, tips y, cube lift, grasp phase (-1 = off)
TRAIL = 300


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["ours", "aina"], default="ours")
    ap.add_argument("--chunk", choices=MODES, default="blend", help="preset (blend = the original: predict every tick)")
    for k, h in CHUNK_ARGS:
        ap.add_argument(f"--{k}", type=float, help=f"{h} (default: the preset's)")
    ap.add_argument("--run", action="store_true", help="start running at once")
    ap.add_argument("--hand", action="store_true", help="a physical floating hand instead of the ghost keypoints")
    ap.add_argument("--grasp", action="store_true", help="--hand: start with the scripted grasp on")
    ap.add_argument("--checkpoint", help="a path, or ep100 / ep200 / best / last (default: the config's, best)")
    ap.add_argument("--start", help="a start file over config/sim.yaml, e.g. config/sim_episode.yaml (episode_start.py)")
    a = ap.parse_args()

    os.chdir(DEPLOY)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    os.environ["IMITATE_DEPLOY_OVERRIDES"] = f"config/sim.yaml:config/sim_{a.model}.yaml" + (f":{a.start}" if a.start else "")
    if a.checkpoint:
        os.environ["IMITATE_POLICY_CHECKPOINT"] = a.checkpoint
    import mujoco
    import mujoco.viewer
    import yaml

    from deploy import config as cfg
    from deploy.policies.base import Observation
    from deploy.policies.palm_track import PalmTrackPolicy
    from deploy.policies.sliders import OPEN
    from deploy.sim_controls import palm_rotation, palm_rpy
    from imitate_common import hand
    from imitate_common.transforms import quat_to_matrix
    from imitate_common.hand_points import PalmTriangleHand, orca_keypoints, transform_points
    from sim.model import DEFAULTS, VISUAL_GROUP
    from sim.robot import SimStation

    conf = cfg.load()
    sc = conf["sim"]
    # the scripted grasp's parts exist always; the window switches them on (pol.scripted, st.sticky) at Run
    conf["policy"]["scripted_grasp"] = {"enabled": True, **(conf["policy"].get("scripted_grasp") or {})}
    sc["sticky_grasp"] = {**(sc.get("sticky_grasp") or {}), "enabled": False}
    st = SimStation(conf, sim_conf={"objects": [dict(d, **o) for d, o in zip(DEFAULTS["objects"], sc["objects"])],
                                    "floating": a.hand})
    m, d = st.m, st.d
    if not a.hand:
        robot = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name not in
                 ("world", *(f"obj_{k}" for k in range(2))) and m.geom(g).name not in ("table", "floor")]
        m.geom_rgba[robot, 3] = 0.0                               # the ghost has no arm
    print(f"loading {conf['policy']['checkpoint']} ...", flush=True)
    pol = PalmTrackPolicy(cfg.resolve(conf["policy"]["checkpoint"]), conf)
    pol.scripted = False
    ph = PalmTriangleHand(conf["arm"]["T_flange_mount"], wrist_deg=-65.0)
    chunks = {k: yaml.safe_load(open(f"config/sim_chunk_{k}.yaml"))["policy"]["chunk"] for k in MODES[1:]}

    def place_objects(objs):
        for b, (x, y, yaw) in zip(st.obj_bodies, objs):
            j = m.body_jntadr[b]
            qa = m.jnt_qposadr[j]
            d.qpos[qa:qa + 3] = x, y, m.qpos0[qa + 2]              # on the table, at rest
            d.qpos[qa + 3:qa + 7] = np.cos(np.deg2rad(yaw) / 2), 0.0, 0.0, np.sin(np.deg2rad(yaw) / 2)
            d.qvel[m.jnt_dofadr[j]:m.jnt_dofadr[j] + 6] = 0.0
        mujoco.mj_forward(m, d)

    def place_hand(palm):
        """--hand: the hand open at the start palm pose (the wrist as the palm controller sets it), the objects back."""
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = palm_rotation(*palm[3:]), palm[:3]
        wrist = ph.split_pitch(ph.pitch_from_triangle(T))[0]
        q = OPEN.copy()
        q[0] = wrist
        st.reset(*ph.flange_for(T, wrist), hand_q=q)
        place_objects([list(sh["objs"][3 * k:3 * k + 3]) for k in range(2)])

    def start_keypoints(palm):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = palm_rotation(*palm[3:]), palm[:3]
        return transform_points(T @ np.linalg.inv(ph.T_palm_tri), orca_keypoints(OPEN, ph.model))

    def set_chunk(steps, anchor, crossfade, slowdown):
        """palm_track.py's chunk settings; steps 0 = blend every tick (PointTrackPolicy), the rest then unused."""
        pol.execute = int(steps)
        pol.anchor, pol.slowdown = (int(anchor), max(1.0, slowdown)) if steps else (0, 1.0)
        pol.crossfade = min(int(crossfade), 30 - int(steps)) if steps else 0       # a plan is 30 steps long
        print("chunk: " + (f"{pol.execute} steps per plan, anchor {pol.anchor}, crossfade {pol.crossfade}, slowdown "
                           f"{pol.slowdown}" if steps else "blend (predict every tick)"), flush=True)

    presets = {"blend": [0, 0, 0, 1.0], **{k: [c.get("execute_steps", 0), c.get("anchor_steps", 0),
                                               c.get("crossfade_steps", 0), c.get("slowdown", 1.0)]
                                           for k, c in chunks.items()}}
    chunk0 = [float(v if getattr(a, k) is None else getattr(a, k))
              for v, (k, _) in zip(presets[a.chunk], CHUNK_ARGS)]
    # shared with the window (its own process: Tk next to the MuJoCo viewer segfaults X11)
    ctx = mp.get_context("spawn")
    objs0 = [[float(o["xy"][0]), float(o["xy"][1]), float(o.get("yaw", 0))] for o in sc["objects"]]
    palm0 = [*sc["palm_start"], *(palm_rpy(quat_to_matrix(sc["palm_start_quat"])) if sc.get("palm_start_quat")
                                  else sc.get("palm_start_rpy", [0.0, 0.0, 0.0]))]
    sh = {"objs": ctx.Array("d", sum(objs0, [])), "palm": ctx.Array("d", palm0),
          "chunk": ctx.Array("d", chunk0), "speed": ctx.Value("d", 1.0),
          "cmd": ctx.Array("i", [1, 1] if a.run else [0, 0]), "status": ctx.Array("d", N_STATUS),
          "grasp": ctx.Value("i", int(a.grasp)), "hand": ctx.Value("i", int(a.hand))}
    table = {"size": list(st.info["sim_conf"]["table"]["size"]), "center": list(st.info["sim_conf"]["table"]["center"])}
    halves = [list(o["half"][:2]) for o in st.info["sim_conf"]["objects"]]
    ctx.Process(target=window, args=(sh, table, halves, a.model, presets), daemon=True).start()

    kp = start_keypoints(palm0)
    place_objects(objs0)
    if a.hand:
        place_hand(palm0)
    trail, running, t, plans, seq, last_objs, last_palm = [], False, 0.0, 0, 0, None, list(palm0)
    viewer = mujoco.viewer.launch_passive(m, d)
    if not a.hand:
        viewer.opt.geomgroup[VISUAL_GROUP] = 0                      # the ghost: robot meshes off
    next_tick = time.perf_counter()
    try:
        while viewer.is_running():
            objs = [list(sh["objs"][3 * k:3 * k + 3]) for k in range(2)]
            if objs != last_objs:
                place_objects(objs)
                last_objs = objs
            if sh["cmd"][1] != seq:
                seq, code = sh["cmd"][1], sh["cmd"][0]
                if code == 1 and not running and a.hand:          # run the physical hand
                    if t == 0.0:
                        set_chunk(*sh["chunk"][:])
                        pol.scripted = st.sticky = bool(sh["grasp"].value)
                        print(f"scripted grasp {'on' if pol.scripted else 'off'}", flush=True)
                        pol.reset(st.observation())
                        plans = 0
                    running = True
                elif code == 1 and not running:                   # run (from where the ghost is)
                    if t == 0.0:
                        set_chunk(*sh["chunk"][:])
                        pol._keypoints = lambda obs: transform_points(pol.T_model_base, kp_now[0])
                        kp_now = [kp]
                        q0 = hand.NEUTRAL_RAD.copy()
                        q0[0] = ph.wrist_q
                        pol.reset(Observation(t=0.0, hand_q=q0, arm_pos=None, arm_quat=None, objects=st.object_points()))
                        plans = 0
                    running = True
                elif code == 2:
                    running = False
                elif code == 3:                                    # place hand: back to the start, ready to run
                    running, t, trail, plans = False, 0.0, [], 0
                    kp = start_keypoints(list(sh["palm"][:]))
                    pol.plan, pol.target = [], None
                    if a.hand:
                        place_hand(list(sh["palm"][:]))
            now = time.perf_counter()
            if running and now >= next_tick:
                if a.hand:                                         # the physical hand: command, then 0.1 s of physics
                    act = pol.act(st.observation())
                    st.command_arm(act.arm_pos, act.arm_quat)
                    st.command_hand(act.hand_q)
                    st.step(0.1)
                else:                                              # the ghost: it is where the policy asked
                    kp_now = [kp]
                    act = pol.act(Observation(t=t, hand_q=pol.q_cmd, arm_pos=None, arm_quat=None,
                                              objects=st.object_points()))
                kp = np.asarray(act.keypoints, dtype=np.float64)
                plans += int(act.info.get("replanned", 1.0 if pol.execute == 0 else 0.0))
                t += 0.1
                hand_kp = st.keypoints() if a.hand else kp
                trail = (trail + [hand_kp[:5].mean(0)])[-TRAIL:]
                if round(t, 1) % 1.0 < 1e-6:
                    tips = hand_kp[:5].mean(0)
                    cube = st.object_poses()[0][0]
                    extra = (f" | cube lifted {(cube[2] - m.qpos0[m.jnt_qposadr[m.body_jntadr[st.obj_bodies[0]]] + 2]) * 100:4.1f}"
                             f" cm{', held' if st.held is not None else ''}{', grasp ' + pol.phase if pol.scripted else ''}"
                             if a.hand else "")
                    print(f"t={t:5.1f}s plans {plans:3d} | fingertips {np.round(tips, 3)} -> cube "
                          f"{np.linalg.norm(tips - cube) * 100:5.1f} cm, spread "
                          f"{np.linalg.norm(hand_kp[:5] - tips, axis=1).mean() * 100:4.1f} cm{extra}", flush=True)
                next_tick = now + 0.1 / max(sh["speed"].value, 0.05)
            elif not running:
                next_tick = now
                if t == 0.0:
                    kp = start_keypoints(list(sh["palm"][:]))      # follow the start pose while it is edited
                    if a.hand and list(sh["palm"][:]) != last_palm:
                        last_palm = list(sh["palm"][:])
                        place_hand(last_palm)
            cube = st.object_poses()[0][0]
            real = st.keypoints() if a.hand else kp
            tips = real[:5].mean(0)
            z0 = m.qpos0[m.jnt_qposadr[m.body_jntadr[st.obj_bodies[0]]] + 2]
            sh["status"][:] = [t, plans, np.linalg.norm(tips - cube), np.linalg.norm(real[:5] - tips, axis=1).mean(),
                               float(running), tips[0], tips[1], cube[2] - z0,
                               ("reach", "grasp", "release").index(pol.phase) if a.hand and pol.scripted and t > 0 else -1]
            with viewer.lock():
                draw(viewer.user_scn, kp, trail, pol.plan if running or t > 0 else [], mujoco)
            viewer.sync()
            time.sleep(0.01)
    finally:
        viewer.close()


EDGES = [(5, 6), (6, 7), (7, 5), (5, 0), (6, 1), (6, 2), (7, 3), (7, 4)]   # wrist-knuckles triangle, fingers


def draw(scn, kp, trail, plan, mujoco):
    scn.ngeom = 0

    def add(kind, size, pos, rgba, frm=None, to=None):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        if frm is None:
            mujoco.mjv_initGeom(g, kind, size, np.asarray(pos, float), np.eye(3).reshape(9), np.asarray(rgba, np.float32))
        else:
            mujoco.mjv_initGeom(g, kind, np.zeros(3), np.zeros(3), np.eye(3).reshape(9), np.asarray(rgba, np.float32))
            mujoco.mjv_connector(g, kind, size[0], np.asarray(frm, float), np.asarray(to, float))
        scn.ngeom += 1

    for i, j in EDGES:
        add(mujoco.mjtGeom.mjGEOM_CAPSULE, [0.003], None, (0.8, 0.8, 0.8, 0.7), kp[i], kp[j])
    for i, p in enumerate(kp):
        add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.008, 0, 0], p, (0.1, 0.9, 0.2, 1) if i < 5 else (0.2, 0.4, 1.0, 1))
    for p in trail[::2]:
        add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.003, 0, 0], p, (1.0, 0.85, 0.1, 0.8))
    for step in plan:
        add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.004, 0, 0], np.asarray(step)[:5].mean(0), (1, 1, 1, 0.6))


def window(sh, table, halves, model, presets):
    """Tk: map (drag cube / tray / palm start, wheel turns objects), palm sliders, mode, speed, buttons."""
    import tkinter as tk

    (tw, th), (tcx, tcy) = table["size"], table["center"]
    root = tk.Tk()
    root.title(f"{'Floating hand' if sh['hand'].value else 'Ghost hand'} ({model}): the policy alone, no arm")
    S, PAD = 480.0, 20
    W, H = int(th * S) + 2 * PAD, int((tcx + tw / 2 + 0.08) * S) + 2 * PAD
    cv = tk.Canvas(root, width=W, height=H, bg="#2b2b2b", highlightthickness=0)
    cv.grid(row=0, column=0, rowspan=30, padx=8, pady=8)
    to_px = lambda x, y: (PAD + (tcy + th / 2 - y) * S, H - PAD - (x + 0.08) * S)          # noqa: E731
    to_m = lambda u, v: ((H - PAD - v) / S - 0.08, tcy + th / 2 - (u - PAD) / S)          # noqa: E731
    trail = []

    def obj(k):
        return list(sh["objs"][3 * k:3 * k + 3])

    def corners(x, y, yaw, half):
        c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
        return [(x + c * a - s * b, y + s * a + c * b) for a, b in
                ((half[0], half[1]), (-half[0], half[1]), (-half[0], -half[1]), (half[0], -half[1]))]

    def draw_map():
        cv.delete("all")
        cv.create_rectangle(*to_px(tcx + tw / 2, tcy + th / 2), *to_px(tcx - tw / 2, tcy - th / 2), fill="#c9a77c",
                            outline="")
        u, v = to_px(0, 0)
        cv.create_oval(u - 14, v - 14, u + 14, v + 14, fill="#999", outline="")
        for k, colour in ((1, "#b8864b"), (0, "#d33")):
            cv.create_polygon(*[c for p in corners(*obj(k), halves[k]) for c in to_px(*p)], fill=colour,
                              outline="black")
        if len(trail) > 1:
            cv.create_line(*[c for p in trail for c in to_px(*p)], fill="#fd2", width=2)
        px, py, yaw = sh["palm"][0], sh["palm"][1], np.deg2rad(sh["palm"][5])
        u, v = to_px(px, py)
        u2, v2 = to_px(px + 0.08 * np.cos(yaw), py + 0.08 * np.sin(yaw))
        cv.create_line(u, v, u2, v2, fill="#4af", width=3, arrow="last")
        cv.create_oval(u - 7, v - 7, u + 7, v + 7, fill="#4af", outline="white")

    drag = {"what": None}

    def hit(x, y):
        if np.hypot(sh["palm"][0] - x, sh["palm"][1] - y) < 0.025:
            return "palm"
        for k in (0, 1):
            ox, oy, yaw = obj(k)
            c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
            if abs(c * (x - ox) + s * (y - oy)) <= halves[k][0] + 0.01 and \
                    abs(-s * (x - ox) + c * (y - oy)) <= halves[k][1] + 0.01:
                return k
        return None

    def press(e):
        drag["what"] = hit(*to_m(e.x, e.y))

    def motion(e):
        x, y = to_m(e.x, e.y)
        if drag["what"] == "palm":
            sh["palm"][0], sh["palm"][1] = x, y
        elif drag["what"] is not None:
            k = drag["what"]
            sh["objs"][3 * k], sh["objs"][3 * k + 1] = x, y

    def wheel(e, step):
        k = hit(*to_m(e.x, e.y))
        if isinstance(k, int):
            sh["objs"][3 * k + 2] = (sh["objs"][3 * k + 2] + step + 180) % 360 - 180

    cv.bind("<ButtonPress-1>", press)
    cv.bind("<B1-Motion>", motion)
    cv.bind("<ButtonRelease-1>", lambda e: drag.__setitem__("what", None))
    cv.bind("<Button-4>", lambda e: wheel(e, 5))
    cv.bind("<Button-5>", lambda e: wheel(e, -5))
    cv.bind("<MouseWheel>", lambda e: wheel(e, 5 if e.delta > 0 else -5))

    tk.Label(root, text="Palm start (drag the blue marker for x, y)", font=("sans", 10, "bold")).grid(
        row=0, column=1, columnspan=2, sticky="w")
    for r, (i, label, lo, hi, res) in enumerate(((2, "z (m)", 0.0, 0.55, 0.005), (3, "roll (deg)", -90, 90, 1),
                                                 (4, "pitch (deg, + = fingertips down)", -60, 90, 1),
                                                 (5, "yaw (deg)", -120, 120, 1))):
        tk.Label(root, text=label).grid(row=r + 1, column=1, sticky="w")
        s = tk.Scale(root, from_=lo, to=hi, resolution=res, orient="horizontal", length=240,
                     command=lambda v, i=i: sh["palm"].__setitem__(i, float(v)))
        s.set(sh["palm"][i])
        s.grid(row=r + 1, column=2, padx=8)
    tk.Label(root, text="Chunk settings (combine freely; apply at Place hand + Run)", font=("sans", 10, "bold")).grid(
        row=6, column=1, columnspan=2, sticky="w", pady=(8, 0))
    chunk_sliders = []
    for r, (label, hi, res) in enumerate((("steps played per plan (of 30; 0 = blend every tick)", 30, 1),
                                          ("anchor: fade from the hand over (steps)", 15, 1),
                                          ("cross-fade overlap (steps)", 15, 1), ("slowdown (x)", 5.0, 0.5))):
        tk.Label(root, text=label).grid(row=7 + r, column=1, sticky="w")
        s = tk.Scale(root, from_=1.0 if r == 3 else 0, to=hi, resolution=res, orient="horizontal", length=240,
                     command=lambda v, r=r: sh["chunk"].__setitem__(r, float(v)))
        s.set(sh["chunk"][r])
        s.grid(row=7 + r, column=2, padx=8)
        chunk_sliders.append(s)
    pre = tk.Frame(root)
    pre.grid(row=11, column=1, columnspan=2, sticky="w")
    tk.Label(pre, text="presets:").pack(side="left")
    for name, values in presets.items():
        tk.Button(pre, text=name, command=lambda v=values: [s.set(x) for s, x in zip(chunk_sliders, v)]).pack(
            side="left", padx=2)
    grasp = tk.IntVar(value=sh["grasp"].value)
    if sh["hand"].value:
        tk.Checkbutton(root, text="scripted grasp: the policy moves the palm, the fingers close on the cube\n"
                                  "(applies at Place hand + Run)", variable=grasp, justify="left",
                       command=lambda: setattr(sh["grasp"], "value", grasp.get())).grid(row=15, column=1,
                                                                                       columnspan=2, sticky="w")
    tk.Label(root, text="speed (x real time)").grid(row=12, column=1, sticky="w")
    sp = tk.Scale(root, from_=0.1, to=3.0, resolution=0.1, orient="horizontal", length=240,
                  command=lambda v: setattr(sh["speed"], "value", float(v)))
    sp.set(1.0)
    sp.grid(row=12, column=2, padx=8)

    def send(code):
        sh["cmd"][0], sh["cmd"][1] = code, sh["cmd"][1] + 1
        if code == 3:
            trail.clear()

    bar = tk.Frame(root)
    bar.grid(row=13, column=1, columnspan=2, pady=8)
    tk.Button(bar, text="Place hand", command=lambda: send(3)).pack(side="left", padx=3)
    tk.Button(bar, text="Run", command=lambda: send(1), bg="#3a7").pack(side="left", padx=3)
    tk.Button(bar, text="Pause", command=lambda: send(2), bg="#c55").pack(side="left", padx=3)
    label = tk.Label(root, font=("monospace", 9), justify="left")
    label.grid(row=14, column=1, columnspan=2, sticky="w")

    def poll():
        t, plans, dist, spread, running, tx, ty, lift, phase = sh["status"][:]
        if running and (not trail or np.hypot(trail[-1][0] - tx, trail[-1][1] - ty) > 0.003):
            trail.append((tx, ty))
        label.config(text=(f"{'running' if running else 'paused'}  t = {t:5.1f} s, {int(plans)} plans\n"
                           f"fingertips -> cube {dist * 100:5.1f} cm\n"
                           f"fingertip spread {spread * 100:4.1f} cm (closed on the cube ~2)"
                           + (f"\ncube lifted {lift * 100:4.1f} cm"
                              + (f", scripted grasp: {('reach', 'grasp', 'release')[int(phase)]}" if phase >= 0 else "")
                              if sh["hand"].value else "")))
        draw_map()
        root.after(50, poll)

    poll()
    root.mainloop()


if __name__ == "__main__":
    main()

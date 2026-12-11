"""Which checkpoint picks the cube and puts it in the tray? The floating ORCA hand (no arm, perfect tracking) with the
scripted grasp (the policy moves the palm, the fingers close on the cube, a closed hand holds it, it opens over the
tray), headless, from real demo starts (objects where they were, the palm where the human hand started) and the
sim's default start.

    uv run python packages/sim/experiments/scan_pick.py ours best ep100 ep200      # from the repo root
    uv run python packages/sim/experiments/scan_pick.py aina all --chunk crossfade --seconds 40
    uv run python packages/sim/experiments/scan_pick.py ours ep300 --episodes all --chunk long   # training vs held-out
    uv run python packages/sim/experiments/scan_pick.py aina ep200 --episodes all --hand-start near  # same objects, near hand
    uv run python packages/sim/experiments/scan_pick.py aina ep200 --episodes all --camera back       # points from a camera
    uv run python packages/sim/experiments/scan_pick.py aina ep200 --camera 0.6,0.5,0.6,0.5,0,60     # x,y,z,aim x,aim y,FOV

Per run: the closest the grasp point came to the cube, whether the grasp triggered, whether the cube was lifted
(> 3 cm), whether it ended in the tray (centre inside the tray's walls, resting, after being held and lifted: a pushed
cube does not count). The tray is enlarged to the real
box's size here (half 0.15 x 0.13 x 0.05 m; the tracked box points span ~34 x 31 x 11 cm), the sim default is
0.12 x 0.09 x 0.035.
--camera: the object points come from a virtual camera (sim/camera.py; sampled like the station's tracker at each
start, NaN while hidden) instead of every surface: a calibrated camera (back / side) or x,y,z,aim x,aim y,FOV.
"""
import argparse
import os
import sys
import time

import numpy as np

R = os.getcwd()
for p in ("packages/sim", "packages/deploy", "packages/deploy/tools", "packages/common"):
    sys.path.insert(0, os.path.join(R, p))

EPISODES = list(range(49))
HELD = (4, 14, 24, 34, 44)
# training demos by how the hand starts: low and ~20 cm from the cube (reach in 1-2 s) or high and 30-45 cm away
DONORS = {"near": [], "far": []}
TRAY_HALF = [0.15, 0.13, 0.05]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=["ours", "aina"])
    ap.add_argument("checkpoints", nargs="+", help="names as for checkpoint:= (ep100, best, last), or all")
    ap.add_argument("--chunk", default="anchor", help="blend, whole (30 steps per plan), or a config/sim_chunk_<name>.yaml preset")
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--episodes", default=",".join(map(str, EPISODES)),
                    help="demo starts, comma-separated, or all (every episode from 2 on)")
    ap.add_argument("--hand-start", choices=["demo", "near", "far"], default="demo",
                    help="the demo's own hand start, or one borrowed from a near/low (2-28) or far/high (29-53) training "
                         "demo with the most similar cube -> tray layout, moved with the cube")
    ap.add_argument("--camera", help="object points from a virtual camera: back / side (the calibrated OAKs) or "
                                     "x,y,z,aim_x,aim_y,hfov_deg (default: every surface, always seen)")
    ap.add_argument("-v", action="store_true", help="one entry per scene")
    a = ap.parse_args()
    os.chdir("packages/deploy")
    extra = "" if a.chunk in ("blend", "whole") else f":config/sim_chunk_{a.chunk}.yaml"
    os.environ["IMITATE_DEPLOY_OVERRIDES"] = f"config/sim.yaml:config/sim_{a.model}.yaml{extra}:config/sim_grasp.yaml:config/sim_500pts.yaml"
    import run_sim
    from replay_policy import load_dataset

    from deploy import config as cfg
    from deploy.policies.palm_track import PalmTrackPolicy
    from deploy.policies.sliders import OPEN
    from deploy.sim_controls import palm_rotation
    from imitate_common.hand_points import PalmTriangleHand
    from sim.model import DEFAULTS
    from sim.robot import SimStation

    conf = cfg.load()
    if a.chunk == "blend":
        conf["policy"]["chunk"] = {"execute_steps": 0}
    elif a.chunk == "whole":                     # every 3 s plan executed to its end, as predicted
        conf["policy"]["chunk"] = {**conf["policy"]["chunk"], "execute_steps": 30, "anchor_steps": 0, "crossfade_steps": 0}
    sc = conf["sim"]
    ph = PalmTriangleHand(conf["arm"]["T_flange_mount"], wrist_deg=-65.0)
    objects = [dict(DEFAULTS["objects"][0]), dict(DEFAULTS["objects"][1], half=TRAY_HALF)]
    st = SimStation(conf, sim_conf={"objects": objects, "floating": True})
    m, d = st.m, st.d
    if a.camera:
        from sim.camera import SimCamera, calib_presets

        presets = {k.split()[0].lower(): v for k, v in calib_presets(conf, st.info["z_table"]).items()}
        c = presets.get(a.camera.lower()) or [float(v) for v in a.camera.split(",")]
        st.set_camera(SimCamera(c[:3], c[3:5], c[5], st.info["z_table"]))
        print(f"camera at {np.round(c[:3], 3).tolist()}, aim {np.round(c[3:5], 3).tolist()}, FOV {c[5]:.0f} deg")

    # scenes: (name, [(x, y, yaw deg) cube, tray], palm triangle pose 4x4)
    scenes = []
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = palm_rotation(*sc["palm_start_rpy"]), sc["palm_start"]
    scenes.append(("default", [tuple(o["xy"]) + (o.get("yaw", 0.0),) for o in sc["objects"]], T))
    Tu = np.eye(4); Tu[:3, :3], Tu[:3, 3] = palm_rotation(0.0, 19.0, 1.0), [0.235, -0.15, 0.30]
    scenes.append(("yours", [(0.545, 0.125, 0.0), (0.62, -0.23, 0.0)], Tu))
    scenes.append(("yours_swap", [(0.62, -0.23, 0.0), (0.545, 0.125, 0.0)], Tu))
    eps = load_dataset("/tmp/claude-1000/-home-zia-kr-Documents-ETH-RWR-Imitate-imitate-il/065ed10d-c759-4ef1-b486-e8868050510e/scratchpad/ds/raw")
    starts = {}                                   # every demo's start: objects (x, y, yaw) and palm triangle pose
    for e in sorted(eps):
        s, o = eps[e]["state"], eps[e]["obj"]
        f = int(np.argmax(np.isfinite(s).all((1, 2)) & np.isfinite(o).all(2).any(1)))
        objs = []
        for lo, hi in ((0, 200), (200, 500)):
            P = o[f, lo:hi]
            P = P[np.isfinite(P).all(1)][:, :2]
            xy = P.mean(0)
            V = np.linalg.eigh(np.cov((P - xy).T))[1]
            objs.append((float(xy[0]), float(xy[1]), float(np.rad2deg(np.arctan2(V[1, -1], V[0, -1])))))
        starts[e] = (objs, ph.triangle_pose(s[f]))
    for e in (sorted(starts) if a.episodes == "all" else map(int, a.episodes.split(","))):
        objs, T = starts[e]
        if a.hand_start != "demo":                # the hand where a near (or far) demo had it relative to its cube
            donors = [k for k in DONORS[a.hand_start] if k != e]
            layout = lambda k: np.subtract(starts[k][0][1][:2], starts[k][0][0][:2])      # cube -> tray
            k = min(donors, key=lambda k: np.linalg.norm(layout(k) - layout(e)))
            T = starts[k][1].copy()
            T[:2, 3] += np.subtract(objs[0][:2], starts[k][0][0][:2])
        scenes.append((f"ep{e}{'*' if e in HELD else ''}", objs, T))

    def place(objs):
        for b, (x, y, yaw) in zip(st.obj_bodies, objs):
            j = m.body_jntadr[b]
            qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]
            d.qpos[qa:qa + 3] = x, y, m.qpos0[qa + 2]
            d.qpos[qa + 3:qa + 7] = np.cos(np.deg2rad(yaw) / 2), 0.0, 0.0, np.sin(np.deg2rad(yaw) / 2)
            d.qvel[va:va + 6] = 0.0

    def in_tray(cube, tray_pos, tray_quat):
        yaw = 2 * np.arctan2(tray_quat[3], tray_quat[0])
        c, s_ = np.cos(yaw), np.sin(yaw)
        dx, dy = cube[0] - tray_pos[0], cube[1] - tray_pos[1]
        u, v = c * dx + s_ * dy, -s_ * dx + c * dy
        return abs(u) < TRAY_HALF[0] - 0.01 and abs(v) < TRAY_HALF[1] - 0.01 and cube[2] < tray_pos[2] + 0.06

    names = [f"ep{e}" for e in range(0, 2000, 100)] + ["best", "last"] if a.checkpoints == ["all"] else a.checkpoints
    z0 = m.qpos0[m.jnt_qposadr[m.body_jntadr[st.obj_bodies[0]]] + 2]
    print(f"{a.model}, chunk {a.chunk}, {a.seconds:.0f} s per run, scenes: {', '.join(n for n, *_ in scenes)}")
    for name in names:
        conf["policy"]["checkpoint"] = cfg.checkpoint_path(name, conf)
        pol = PalmTrackPolicy(cfg.resolve(conf["policy"]["checkpoint"]), conf)
        t0, rows, seen = time.time(), [], []
        for scene, objs, T in scenes:
            wrist = ph.split_pitch(ph.pitch_from_triangle(T))[0]
            q = OPEN.copy()
            q[0] = wrist
            st.reset(*ph.flange_for(T, wrist), hand_q=q)
            place(objs)
            st.sticky = True
            st.step(0.3)
            if st.camera is not None:                                      # the tracker's init at each start
                rep = st.sample_camera()
                seen.append([o["sampled"] for o in rep["objects"]])
            pol.reset(st.observation())
            gap, grasped, lift, held = 9.0, False, 0.0, 0.0
            first = None
            for _ in range(int(a.seconds * 10)):
                act = pol.act(st.observation())
                st.command_arm(act.arm_pos, act.arm_quat)
                st.command_hand(act.hand_q)
                st.step(0.1)
                gap = min(gap, act.info["grasp_gap_mm"] / 1e3)
                (cp, _), (tp, _) = st.object_poses()
                if first is None:
                    dc, dt = np.linalg.norm(act.arm_pos[:2] - cp[:2]), np.linalg.norm(act.arm_pos[:2] - tp[:2])
                    first = "C" if gap < 0.06 else ("T" if dt < 0.12 and dt < dc else None)
                grasped |= pol.phase != "reach"
                held += 0.1 if st.held is not None else 0.0
                lift = max(lift, st.object_poses()[0][0][2] - z0)
            st.step(1.0)                                                   # let a released cube settle
            (cube, _), (tray_pos, tray_quat) = st.object_poses()
            ok = in_tray(cube, tray_pos, tray_quat) and st.held is None and held > 0 and lift > 0.03   # carried, not pushed
            rows.append((scene, gap, grasped, held, lift, ok, first or "-"))
        print(f"{name} [{time.time() - t0:.0f} s]" + (f", camera slots sampled (median): cube {np.median([v[0] for v in seen]):.0f}"
                                                       f", tray {np.median([v[1] for v in seen]):.0f}" if seen else ""))
        groups_by_start = {"near/low demos 2-28": lambda n: n.startswith("ep") and int(n[2:].rstrip("*")) <= 28,
                           "far/high demos 29-53": lambda n: n.startswith("ep") and int(n[2:].rstrip("*")) > 28}
        groups = {"default": lambda n: n == "default", "training": lambda n: n.startswith("ep") and "*" not in n,
                  "held-out": lambda n: "*" in n}
        for group, member in {**groups, **groups_by_start}.items():
            rs = [r for r in rows if member(r[0])]
            if not rs:
                continue
            print(f"   {group:20s} ({len(rs):2d}): held {sum(r[2] and r[3] > 0 for r in rs):2d}  lifted "
                  f"{sum(r[4] > 0.03 for r in rs):2d}  IN TRAY {sum(r[5] for r in rs):2d}  "
                  f"median closest {np.median([r[1] for r in rs]) * 100:4.1f} cm  first to cube {sum(r[6] == 'C' for r in rs):2d}  first to tray {sum(r[6] == 'T' for r in rs):2d}", flush=True)
        if a.v or len(rows) <= 8:
            print("   " + "  ".join(f"{sc_}:{g * 100:.0f}cm{'G' if gr and h > 0 else ''}{'L' if l > 0.03 else ''}"
                                    f"{'T' if ok else ''}>{fi}" for sc_, g, gr, h, l, ok, fi in rows), flush=True)
    print("per scene: closest grasp-point-to-cube distance; G = cube held, L = lifted > 3 cm, T = ended in the tray")


if __name__ == "__main__":
    main()

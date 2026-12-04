"""The trained policy with the scripted grasp (config/sim_grasp.yaml) in the robot sim, headless, closed loop through
the same ActionFilter as policy_node: does the policy's palm path pick the cube and bring it to the tray?

    cd packages/deploy
    pixi run -e sim-policy python ../sim/experiments/grasp_run.py ours anchor 40        # model, preset, seconds
    IMITATE_POLICY_CHECKPOINT=ep100 pixi run -e sim-policy python ../sim/experiments/grasp_run.py aina blend 40
    TRACE=1 ...                                                                          # print every 2 s
    ... grasp_run.py ours anchor 40 0.35,-0.1,0.25                                      # another palm start

preset: blend (predict every tick) or anchor / crossfade / long (config/sim_chunk_*.yaml). Prints the closest
distance of the grasp point to the cube, when the grasp triggered, how long the cube was held, where it ended.
2026-12-04, default start: only ours best + anchor grasped (at 4.6 s) and carried the cube to 2.6 cm outside the tray.
"""
import os, sys, numpy as np
sys.path.insert(0, os.path.abspath("../sim"))
which, preset, secs = sys.argv[1], sys.argv[2], float(sys.argv[3])
extra = "" if preset == "blend" else f":config/sim_chunk_{preset}.yaml"
os.environ["IMITATE_DEPLOY_OVERRIDES"] = f"config/sim.yaml:config/sim_{which}.yaml{extra}:config/sim_grasp.yaml"
from deploy import config as cfg
from deploy.safety import ActionFilter
from deploy.policies.palm_track import PalmTrackPolicy
from deploy.sim_controls import palm_rotation
from imitate_common import hand
from imitate_common.collision import CollisionModel
from imitate_common.hand_points import PalmTriangleHand
from sim.model import DEFAULTS
from sim.robot import SimStation, arm_ik_natural
np.set_printoptions(precision=3, suppress=True)
conf = cfg.load(); sc = conf["sim"]
if preset == "blend":
    conf["policy"]["chunk"] = {"execute_steps": 0}
palm = [float(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else sc["palm_start"]
st = SimStation(conf, sim_conf={"objects": [dict(d, **o) for d, o in zip(DEFAULTS["objects"], sc["objects"])]})
ph = PalmTriangleHand(conf["arm"]["T_flange_mount"], wrist_deg=-65)
T = np.eye(4); T[:3, :3] = palm_rotation(*sc["palm_start_rpy"]); T[:3, 3] = palm
w = ph.split_pitch(ph.pitch_from_triangle(T))[0]; qh = hand.NEUTRAL_RAD.copy(); qh[0] = w
qa, *_ = arm_ik_natural(*ph.flange_for(T, w), CollisionModel(conf["arm"]["T_flange_mount"], table_z=st.info["z_table"]), qh)
st.reset(hand_q=qh, q_arm=qa); st.step(0.3)
pol = PalmTrackPolicy(cfg.resolve(conf["policy"]["checkpoint"]), conf)
filt = ActionFilter(conf); filt.mode = "off"
obs = st.observation(); pol.reset(obs); filt.reset(obs.hand_q, (obs.arm_pos, obs.arm_quat))
cube0, tray = st.object_poses()[0][0].copy(), st.object_poses()[1][0].copy()
best, first_grasp, held_t = 9.0, None, 0.0
for i in range(int(secs * 10)):
    obs = st.observation(); a = pol.act(obs)
    hq, (cmd, cq), *_ = filt.apply(a.hand_q, (a.arm_pos, a.arm_quat), True, (obs.arm_pos, obs.arm_quat))
    st.command_hand(hq); st.command_arm(cmd, cq); st.step(0.1)
    best = min(best, a.info["grasp_gap_mm"] / 10)
    if pol.phase != "reach" and first_grasp is None: first_grasp = i / 10
    held_t += 0.1 if st.held is not None else 0
    if os.environ.get("TRACE") and i % 20 == 0: print(f"  t={i/10:4.1f} {pol.phase:7s} grip {pol.grip:.1f} gap {a.info['grasp_gap_mm']/10:5.1f} cm held {st.held is not None} cube {st.object_poses()[0][0]} palm {st.keypoints()[5:].mean(0)}", flush=True)
end = st.object_poses()[0][0]
in_tray = np.linalg.norm(end[:2] - tray[:2]) < 0.09 and end[2] < 0.06
print(f"{which} {preset}: closest gap {best:.1f} cm, grasp triggered at {first_grasp}, cube held {held_t:.1f} s, cube moved {np.linalg.norm(end[:2]-cube0[:2])*100:.0f} cm, end {end} -> {'IN TRAY' if in_tray else 'not in tray'}")

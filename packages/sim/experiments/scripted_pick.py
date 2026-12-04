"""Scripted pick and place in the robot sim, no policy: can the ORCA lift the cube and drop it in the tray?

    cd packages/deploy
    pixi run -e sim-policy python ../sim/experiments/scripted_pick.py              # physical grasp only
    pixi run -e sim-policy python ../sim/experiments/scripted_pick.py fist sticky  # one posture, with sim.sticky_grasp

Places the palm over the cube (level-ish pitch 20 and tilted 60 deg), lowers it, closes (fist / wrap / pinch), lifts
15 cm, carries over the tray, opens. 2026-12-03: physically no posture lifts the cube (at pitch 20 the arm cannot
lower the hand onto it; at 60 the fingers push it away); with the sticky grasp the cube ends in the tray.
"""
import os, sys, numpy as np
sys.path.insert(0, os.path.abspath("../sim"))
os.environ["IMITATE_DEPLOY_OVERRIDES"] = "config/sim.yaml"
from deploy import config as cfg
from deploy.policies.sliders import OPEN, _posture, FINGERS4
from deploy.sim_controls import palm_rotation
from imitate_common import hand
from imitate_common.collision import CollisionModel
from imitate_common.hand_points import PalmTriangleHand, orca_keypoints, transform_points
from sim.model import DEFAULTS
from sim.robot import SimStation, arm_ik_natural
np.set_printoptions(precision=3, suppress=True)
conf = cfg.load(); sc = conf["sim"]; sc["sticky_grasp"] = {"enabled": len(sys.argv) > 2}
ph = PalmTriangleHand(conf["arm"]["T_flange_mount"], wrist_deg=-65)
ONLY = sys.argv[1:]
postures = {
  "fist":  _posture(thumb_cmc=0, thumb_abd=30, thumb_mcp=70, thumb_dip=70, **{f"{f}_mcp": 90 for f in FINGERS4}, **{f"{f}_pip": 90 for f in FINGERS4}),
  "wrap":  _posture(thumb_cmc=40, thumb_abd=60, thumb_mcp=40, thumb_dip=40, **{f"{f}_mcp": 70 for f in FINGERS4}, **{f"{f}_pip": 70 for f in FINGERS4}),
  "pinch": _posture(thumb_cmc=60, thumb_abd=70, thumb_mcp=30, thumb_dip=30, **{f"{f}_mcp": 50 for f in FINGERS4}, **{f"{f}_pip": 60 for f in FINGERS4}),
}
for name, closed in postures.items():
    if ONLY and name not in ONLY: continue
    for pitch in (20.0, 60.0):
        st = SimStation(conf, sim_conf={"objects": [dict(d, **o) for d, o in zip(DEFAULTS["objects"], sc["objects"])]})
        half = 0.5 * OPEN + 0.5 * closed
        gp_palm = orca_keypoints(half, ph.model)[:5].mean(0)               # where half-closed fingertips meet (palm frame)
        gp_tri = transform_points(np.linalg.inv(ph.T_palm_tri), gp_palm[None])[0]
        cube0 = st.object_poses()[0][0].copy(); tray = st.object_poses()[1][0].copy()
        R = palm_rotation(0, pitch, 0)
        def palm_at(gp_world):                                             # triangle pose putting the grasp point there
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = gp_world - R @ gp_tri; return T
        def cmd(T, q_f):
            w = ph.split_pitch(ph.pitch_from_triangle(T))[0]
            q = q_f.copy(); q[0] = w
            st.command_arm(*ph.flange_for(T, w)); st.command_hand(q)
        T = palm_at(cube0 + [0, 0, 0.12]); w = ph.split_pitch(ph.pitch_from_triangle(T))[0]; qh = OPEN.copy(); qh[0] = w
        qa, *_ = arm_ik_natural(*ph.flange_for(T, w), CollisionModel(conf["arm"]["T_flange_mount"], table_z=st.info["z_table"]), qh)
        if qa is None: print(name, pitch, "start unreachable"); continue
        st.reset(hand_q=qh, q_arm=qa); st.step(0.5)
        for z in np.linspace(0.12, 0.0, 20): cmd(palm_at(cube0 + [0, 0, z]), OPEN); st.step(0.1)
        st.step(0.5)
        kp = st.keypoints(); T_now = ph.triangle_pose(kp)
        print(f"  {name} {pitch}: before closing: grasp point now {transform_points(T_now, gp_tri[None])[0]}, cube {cube0}, tips z {kp[:5,2]}, table z {st.info['z_table']:.3f}")
        for g in np.linspace(0, 1, 15): cmd(palm_at(cube0), (1 - g) * OPEN + g * closed); st.step(0.1)
        st.step(0.5)
        kp = st.keypoints()
        print("  closed: tips", np.round(kp[:5], 3).tolist(), "contacts", sorted(st.contacts)[:12])
        for z in np.linspace(0, 0.15, 20): cmd(palm_at(cube0 + [0, 0, z]), closed); st.step(0.1)
        st.step(0.5); lift = st.object_poses()[0][0][2] - cube0[2]
        for s in np.linspace(0, 1, 30): cmd(palm_at(cube0 + s * (tray - cube0) * [1, 1, 0] + [0, 0, 0.15]), closed); st.step(0.1)
        st.step(0.5); carried = st.object_poses()[0][0].copy()
        for g in np.linspace(1, 0, 10): cmd(palm_at(tray * [1, 1, 0] + [0, 0, cube0[2] + 0.15]), (1 - g) * OPEN + g * closed); st.step(0.1)
        st.step(1.5); end = st.object_poses()[0][0]
        in_tray = np.linalg.norm(end[:2] - tray[:2]) < 0.08
        print(f"{name:5s} pitch {pitch:2.0f}: lift {lift*100:5.1f} cm, carried to {carried} (tray {tray[:2]}), end {end} -> {'IN TRAY' if in_tray else 'not in tray'}", flush=True)

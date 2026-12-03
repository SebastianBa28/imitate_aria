"""Checks the MuJoCo model against the deploy side's kinematics (no physics):

1. arm: flange site == imitate_common Panda.fk for random joint angles
2. hand: the 8 keypoint sites == RobotHand.keypoints(flange pose, q) (the policy's own view of the robot), random q
   (this includes the glue: palm == flange pose @ hand_points.flange_to_palm(T_flange_mount, wrist))
3. hand IK round trip: keypoints read from MuJoCo -> RobotHand.solve (the policy's command step) -> flange pose and
   joints that put MuJoCo's keypoints back on the targets (ORCA wrist at the commanded 0). Exact with the finger
   abductions at 0; with them free the palm frame (built from the index/pinky knuckles = MCP joints, which move
   with abduction on the ORCA) tilts and the flange lands a few mm off: reported, not a failure.
4. arm IK: Panda.ik to a flange pose -> MuJoCo's flange there (offline reachability tool, not used for control)

    uv run python packages/sim/check_model.py [--xml scene.xml]   # --xml also saves the compiled scene
"""
import argparse

import mujoco
import numpy as np

import sim  # noqa: F401  (sys.path)
from deploy import config as cfg
from imitate_common import contract, hand
from imitate_common.arm_kinematics import Panda
from imitate_common.hand_points import RobotHand
from imitate_common.transforms import matrix_to_quat
from sim.model import build


def rotvec_matrix(v):
    R = np.zeros(9)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, v / max(np.linalg.norm(v), 1e-12), np.linalg.norm(v))
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", help="write the scene as MJCF here")
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    conf = cfg.load()
    spec, info = build(conf)
    m = spec.compile()
    d = mujoco.MjData(m)
    print(f"compiled: {m.nbody} bodies, {m.njnt} joints, {m.nu} actuators, {m.nmesh} meshes; "
          f"table top z = {info['z_table'] * 100:.1f} cm; cameras {[m.camera(i).name for i in range(m.ncam)]}")
    if args.xml:
        open(args.xml, "w").write(spec.to_xml())
        print(f"wrote {args.xml}")

    panda, robot = Panda(), RobotHand(conf["arm"]["T_flange_mount"])
    arm_adr = [m.joint(n).qposadr[0] for n in contract.ARM_JOINT_NAMES]
    hand_adr = [m.joint(n).qposadr[0] for n in hand.JOINT_NAMES]
    sites = [m.site(n).id for n in ("thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip", "palm",
                                     "index_knuckle", "pinky_knuckle")]
    flange = m.site("flange").id
    rng = np.random.default_rng(0)
    e_arm, e_rot, e_kp = [], [], []
    for _ in range(args.n):
        qa = rng.uniform(panda.lower, panda.upper)
        qh = rng.uniform(hand.LOWER_RAD, hand.UPPER_RAD)
        d.qpos[arm_adr], d.qpos[hand_adr] = qa, qh
        mujoco.mj_kinematics(m, d)
        T = panda.fk(qa)
        R = d.site_xmat[flange].reshape(3, 3)
        e_arm.append(np.linalg.norm(d.site_xpos[flange] - T[:3, 3]))
        e_rot.append(np.linalg.norm(R - T[:3, :3]))
        kp = robot.keypoints(d.site_xpos[flange], matrix_to_quat(R), qh, human=False)
        e_kp.append(np.linalg.norm(d.site_xpos[sites] - kp, axis=1).max())
    print(f"1. arm flange vs Panda.fk: max {max(e_arm) * 1e6:.2f} um, rotation {max(e_rot):.1e}")
    print(f"2. hand keypoints vs RobotHand.keypoints: max {max(e_kp) * 1e6:.2f} um")
    ok = max(e_arm) < 1e-6 and max(e_rot) < 1e-6 and max(e_kp) < 1e-6

    # 3. targets = MuJoCo keypoints of a random pose (wrist 0, inside the ROMs), solved from the neutral hand
    wrist = hand.JOINT_NAMES.index("wrist")
    abd = [hand.JOINT_NAMES.index(f"{f}_abd") for f in ("index", "middle", "ring", "pinky")]
    for free_abd in (False, True):
        e_tip, e_flange, e_wrist = [], [], []
        for _ in range(args.n):
            qa = rng.uniform(panda.lower, panda.upper)
            qh = rng.uniform(hand.LOWER_RAD, hand.UPPER_RAD)
            qh[wrist] = 0.0
            if not free_abd:
                qh[abd] = 0.0
            d.qpos[arm_adr], d.qpos[hand_adr] = qa, qh
            mujoco.mj_kinematics(m, d)
            targets = d.site_xpos[sites].copy()
            flange_t = d.site_xpos[flange].copy()
            pos, quat, q, err = robot.solve(targets, hand.NEUTRAL_RAD)
            # put MuJoCo's flange exactly where solve says (its pose set directly through the arm's FK chain)
            d.qpos[arm_adr] = panda.ik(pos, quat, q_start=qa, tol=1e-9, iters=200)[0]
            d.qpos[hand_adr] = q
            mujoco.mj_kinematics(m, d)
            e_flange.append(np.linalg.norm(pos - flange_t))
            e_tip.append(np.linalg.norm(d.site_xpos[sites[:5]] - targets[:5], axis=1).max())
            e_wrist.append(np.linalg.norm(d.site_xpos[sites[5:]] - targets[5:], axis=1).max())
        e_tip, e_flange, e_wrist = (np.array(v) * 1e3 for v in (e_tip, e_flange, e_wrist))
        print(f"3. hand IK round trip ({'free abduction' if free_abd else 'abduction 0'}): flange "
              f"{np.median(e_flange):.2f} mm median (max {e_flange.max():.2f}), wrist/knuckles median "
              f"{np.median(e_wrist):.2f} mm, fingertips median {np.median(e_tip):.2f} mm, p95 {np.percentile(e_tip, 95):.2f}")
        if not free_abd:
            ok &= e_flange.max() < 0.01 and np.percentile(e_tip, 95) < 1.0

    # 4. arm IK to flange poses in the workspace
    ws = conf["arm"]["workspace"]
    e_ik = []
    for _ in range(args.n):
        p = rng.uniform([ws["x"][0], ws["y"][0], ws["z"][0]], [ws["x"][1], ws["y"][1], ws["z"][1]])
        R = rotvec_matrix(rng.normal(size=3) * np.deg2rad(15)) @ np.diag([1.0, -1.0, -1.0])
        q, err = panda.ik(p, matrix_to_quat(R))
        if err > 1e-3:
            continue
        d.qpos[arm_adr] = q
        mujoco.mj_kinematics(m, d)
        e_ik.append(np.linalg.norm(d.site_xpos[flange] - p))
    print(f"4. arm IK (Panda.ik, single seed, palm down +-15 deg): {len(e_ik)}/{args.n} random workspace poses "
          f"within 1 mm, MuJoCo flange there median {np.median(e_ik) * 1e3:.2f} mm off the goal")
    print("OK" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

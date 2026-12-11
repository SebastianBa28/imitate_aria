"""Plays a sim-to-real test plan (a .npz from packages/sim/sim2real/plans.py, already run and checked in the sim) in
the station's own policy_node, so every station guarantee applies: Preview first, ROM clamp, workspace clip, stale
data -> fault, Stop at any time.

    policy.plugin: s2r_policy:PlanPlayer          (this folder on PYTHONPATH; make_config.py writes the config)
    policy.s2r: {plan: /abs/path/plan.npz, station_sha: ...}

Start is refused (reset raises, policy_node reports it) unless:
  - the flange is within START_TOL of arm.home (press Home first),
  - station.yaml's arm.home and arm.T_flange_mount are the ones the plan was made for,
  - for a grasp plan: the cube is tracked and within cube_tol of where the plan expects it.
Grasp plans re-read the cube at the start of every trial and move that trial's arm targets with it (x, y, yaw); a
cube outside cube_tol then raises (policy_node faults: the arm holds where it is).

Each tick Action.info carries tick, seg, trial, capture, progress (on /policy/metrics as policy.<key>): extract.py and
capture.py cut the recording with them. After the last row the plan holds its last pose (info done = 1).
Only numpy and deploy.policies.base: runs on the control-fp station as it is."""
from pathlib import Path

import numpy as np

from deploy.policies.base import Action, Policy

from s2r_common import object_pose, quat_angle_deg, quat_mul, rot_z, rotvec_to_quat, yaw_mod

START_TOL = (0.03, 10.0)          # m, deg from arm.home


class PlanPlayer(Policy):
    def __init__(self, checkpoint, conf):
        super().__init__(checkpoint, conf)
        sc = (conf.get("policy") or {}).get("s2r") or {}
        path = Path(sc["plan"])
        P = np.load(path, allow_pickle=False)
        self.P = {k: P[k] for k in P.files}
        self.T = len(self.P["seg"])
        self.name = str(self.P["test"])
        hz = float((conf.get("policy") or {}).get("hz", 10))
        if abs(float(self.P["hz"]) - hz) > 1e-6:
            raise ValueError(f"{path}: made for {float(self.P['hz'])} Hz, policy.hz is {hz}")
        home = np.asarray(conf["arm"]["home"], float)
        if np.abs(home - self.P["home"]).max() > 1e-6:
            raise ValueError(f"{path}: made for arm.home {self.P['home'].round(4).tolist()}, station.yaml has "
                             f"{home.round(4).tolist()}: re-sync and rebuild the plan (sync_station.py, plans.py)")
        if np.abs(np.asarray(conf["arm"]["T_flange_mount"], float) - self.P["T_flange_mount"]).max() > 1e-6:
            raise ValueError(f"{path}: made for another arm.T_flange_mount: re-sync and rebuild the plan")
        self.home = home
        self.needs_object_points = bool(self.P["cube_rel"].any())
        if self.needs_object_points:
            vc = conf.get("vision") or {}
            fp = vc.get("fp") or {}
            from deploy import config as cfg
            mesh_dir = cfg.resolve(fp.get("mesh_dir", "config/meshes"))
            self.cube_points = np.load(mesh_dir / f"{fp.get('objects', ['cube'])[0]}_points.npy").astype(float)
            self.cube_height = float(self.P["cube_height"])
            self.n_cube = int(vc["n_points"][0])
        self.tick, self.trial, self.delta = 0, None, (np.zeros(3), 0.0)

    # --- cube -----------------------------------------------------------------------------------------------
    def _cube_delta(self, obs):
        """(shift (3,), dyaw) taking the plan's nominal cube to the tracked one; raises when out of tolerance."""
        o = obs.objects
        if o is None:
            raise RuntimeError("no object points: start the tracker (Track objects) first")
        xyz = np.asarray(o.xyz, float)[np.asarray(o.obj_id) == 0][: self.n_cube]
        pose = object_pose(xyz, self.cube_points, self.cube_height)
        if pose is None:
            raise RuntimeError("the cube is not tracked")
        c, R = pose
        x0, y0, yaw0 = self.P["cube_nominal"]
        yaw = yaw_mod(R, ref=yaw0)
        dxy = np.hypot(c[0] - x0, c[1] - y0)
        tol_m, tol_rad = self.P["cube_tol"]
        if dxy > tol_m or abs(yaw - yaw0) > tol_rad:
            raise RuntimeError(f"cube at ({c[0]:.3f}, {c[1]:.3f}) yaw {np.degrees(yaw):.0f} deg: the plan expects "
                               f"({x0:.3f}, {y0:.3f}) yaw {np.degrees(yaw0):.0f} within {tol_m * 100:.0f} cm / "
                               f"{np.degrees(tol_rad):.0f} deg; move it back to the mark")
        return np.array([c[0] - x0, c[1] - y0, 0.0]), float(yaw - yaw0)

    def _moved(self, pos, quat):
        shift, dyaw = self.delta
        c0 = np.array([*self.P["cube_nominal"][:2], 0.0])
        p = rot_z(dyaw) @ (pos - c0) + c0 + shift
        return p, quat_mul(rotvec_to_quat([0.0, 0.0, dyaw]), quat)

    # --- Policy ---------------------------------------------------------------------------------------------
    def reset(self, obs):
        d = np.linalg.norm(np.asarray(obs.arm_pos) - self.home[:3])
        a = quat_angle_deg(obs.arm_quat, self.home[3:])
        if d > START_TOL[0] or a > START_TOL[1]:
            raise RuntimeError(f"arm is {d * 100:.1f} cm / {a:.0f} deg from arm.home: press Home first")
        self.tick, self.trial, self.delta = 0, None, (np.zeros(3), 0.0)
        if self.needs_object_points:
            self._cube_delta(obs)              # refuse Start now rather than at the first trial

    def act(self, obs):
        i = min(self.tick, self.T - 1)
        done = self.tick >= self.T
        P = self.P
        tr = int(P["trial"][i])
        if not done and P["cube_rel"][i] and tr != self.trial:
            self.delta = self._cube_delta(obs)
            self.trial = tr
        pos, quat, hq = P["arm_pos"][i], P["arm_quat"][i], P["hand_q"][i]
        arm_ok = bool(np.all(np.isfinite(pos)))
        if arm_ok and P["cube_rel"][i]:
            pos, quat = self._moved(pos, quat)
        info = {"tick": float(i), "seg": float(P["seg"][i]), "trial": float(tr),
                "capture": 0.0 if done else float(P["capture"][i]), "progress": min(1.0, self.tick / self.T),
                "done": float(done), "cube_dx": float(self.delta[0][0]), "cube_dy": float(self.delta[0][1]),
                "cube_dyaw_deg": float(np.degrees(self.delta[1]))}
        self.tick += 1
        return Action(hand_q=hq.copy() if np.all(np.isfinite(hq)) else None,
                      arm_pos=pos.copy() if arm_ok else None, arm_quat=quat.copy() if arm_ok else None, info=info)

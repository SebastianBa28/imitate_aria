"""The simulated station: physics, the arm controller, the hand servos, and observations in policy_node's format.

Arm: the real controller (multipanda_ros2 on the NUC) takes flange pose targets (`/right/arm/end_effector_pose_cmd`)
and runs a Cartesian impedance law. CartesianImpedance below is the franka_example_controllers one:
    tau = J^T (K e - D J dq) + N (K_null (q_null - q) - D_null dq) + bias (gravity + Coriolis)
Its gains are guesses (the NUC's are not known yet): tune them against recorded arm responses.

Hand: one position servo per joint (MuJoCo position actuators, force-limited), standing in for the Feetech motors in
current-based position mode. Targets are hand.JOINT_NAMES order, rad.

Observations: what policy_node builds from the topics: hand_q (17,), flange pose (pos, quat (x, y, z, w)) in the base
frame, ground-truth object points (fixed slots, tracker layout) and the sim time.
"""
from dataclasses import dataclass

import mujoco
import numpy as np

from deploy.policies.base import ObjectPoints, Observation
from imitate_common import contract, hand
from imitate_common.arm_kinematics import READY_Q, Panda
from imitate_common.transforms import matrix_to_quat, quat_to_matrix

from . import model as sim_model


def arm_ik(pos, quat, q_start=None, seeds=20, seed=0):
    """Panda.ik from several starts (q_start, ready, random within the limits): (q, error m) of the best.
    For planning and the start pose only; the arm is controlled in Cartesian space."""
    panda = Panda()
    rng = np.random.default_rng(seed)
    starts = [s for s in (q_start, READY_Q) if s is not None]
    starts += [rng.uniform(panda.lower, panda.upper) for _ in range(seeds)]
    best = (None, np.inf)
    for q0 in starts:
        q, err = panda.ik(pos, quat, q_start=q0, iters=300)
        if err < best[1]:
            best = (q, err)
        if err < 1e-5:
            break
    return best


def joint_margin(q):
    """Smallest distance (rad) of the 7 arm joints to their limits."""
    panda = Panda()
    return float(np.min(np.minimum(q - panda.lower, panda.upper - q)))


def arm_ik_comfortable(pos, quat, seeds=200, seed=0, tol=2e-3):
    """Of many Panda.ik solutions from random starts, the one furthest from the joint limits: (q, error, margin)."""
    panda = Panda()
    rng = np.random.default_rng(seed)
    best = (None, np.inf, -np.inf)
    for _ in range(seeds):
        q, err = panda.ik(pos, quat, q_start=rng.uniform(panda.lower, panda.upper), iters=300)
        if err < tol and joint_margin(q) > best[2]:
            best = (q, err, joint_margin(q))
    return best


def arm_ik_clear(pos, quat, guard, hand_q, min_margin=0.2, seeds=300, seed=0, tol=2e-3):
    """Of many Panda.ik solutions, among those at least min_margin rad from the joint limits, the one with the most
    collision clearance (imitate_common.collision: arm links, hand vs arm, table). The posture furthest from the joint
    limits alone can hang the elbow low or fold the arm onto itself. Returns (q, error, joint margin, clearance m)."""
    panda = Panda()
    rng = np.random.default_rng(seed)
    best, fallback = None, None
    for _ in range(seeds):
        q, err = panda.ik(pos, quat, q_start=rng.uniform(panda.lower, panda.upper), iters=300)
        if err >= tol:
            continue
        m, c = joint_margin(q), guard.clearance(q, hand_q)[0]
        cand = (q, err, m, c)
        if m >= min_margin and (best is None or c > best[3]):
            best = cand
        if fallback is None or m > fallback[2]:
            fallback = cand
    return best or fallback or (None, np.inf, -np.inf, -np.inf)


def arm_ik_natural(pos, quat, guard, hand_q, min_margin=0.25, min_clear=0.02, seeds=40, seed=0, tol=2e-3):
    """A natural posture for this flange pose: of the IK solutions at least min_margin rad from the joint limits and
    min_clear m from any collision, the one closest to Franka's ready pose (READY_Q, tried first). Falls back to
    arm_ik_clear (most clearance). Returns (q, error, joint margin, clearance m)."""
    panda = Panda()
    rng = np.random.default_rng(seed)
    best = None
    for i in range(seeds):
        q, err = panda.ik(pos, quat, q_start=READY_Q if i == 0 else rng.uniform(panda.lower, panda.upper), iters=300)
        if err >= tol:
            continue
        m, c = joint_margin(q), guard.clearance(q, hand_q)[0]
        d = float(np.linalg.norm(q - READY_Q))
        if m >= min_margin and c >= min_clear and (best is None or d < best[0]):
            best = (d, q, err, m, c)
    return best[1:] if best else arm_ik_clear(pos, quat, guard, hand_q, seeds=seeds, seed=seed, tol=tol)


@dataclass
class ImpedanceGains:
    k_trans: float = 400.0     # N/m
    k_rot: float = 30.0        # Nm/rad
    k_null: float = 10.0       # Nm/rad, pulls towards the start posture in the null space
    max_tau_rate: float = 1.0  # Nm per ms, as franka_example_controllers' delta_tau_max


class CartesianImpedance:
    def __init__(self, m, d, site="flange", gains=None):
        self.m, self.d = m, d
        self.gains = gains or ImpedanceGains()
        self.site = m.site(site).id
        self.dofs = np.array([m.joint(n).dofadr[0] for n in contract.ARM_JOINT_NAMES])
        self.acts = np.array([m.actuator(f"arm_{n}").id for n in contract.ARM_JOINT_NAMES])
        self.jacp, self.jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self.target = None
        self.q_null = None
        self.tau = np.zeros(7)

    def reset(self):
        pos, R = self.pose()
        self.target = (pos, R)
        self.q_null = self.d.qpos[self.dofs].copy()   # arm joints are the first hinges: qpos index = dof index
        self.tau = np.zeros(7)

    def pose(self):
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def set_target(self, pos, quat_xyzw):
        self.target = (np.asarray(pos, dtype=np.float64), quat_to_matrix(quat_xyzw))

    def compute(self):
        g = self.gains
        pos, R = self.pose()
        p_t, R_t = self.target
        mujoco.mj_jacSite(self.m, self.d, self.jacp, self.jacr, self.site)
        J = np.vstack([self.jacp[:, self.dofs], self.jacr[:, self.dofs]])
        dq = self.d.qvel[self.dofs]
        q = self.d.qpos[self.dofs]
        # pose error (target - current), rotation as a world-frame rotation vector
        e_rot = np.zeros(3)
        q_err = np.zeros(4)
        mujoco.mju_mat2Quat(q_err, (R_t @ R.T).reshape(9))
        mujoco.mju_quat2Vel(e_rot, q_err, 1.0)
        e = np.concatenate([p_t - pos, e_rot])
        K = np.diag([g.k_trans] * 3 + [g.k_rot] * 3)
        D = 2.0 * np.sqrt(K)
        tau_task = J.T @ (K @ e - D @ (J @ dq))
        J_pinv = np.linalg.pinv(J.T)   # (6, 7): pseudo-inverse of J^T
        N = np.eye(7) - J.T @ J_pinv
        tau_null = N @ (g.k_null * (self.q_null - q) - 2.0 * np.sqrt(g.k_null) * dq)
        tau = tau_task + tau_null + self.d.qfrc_bias[self.dofs]
        # torque rate limit, as on the real controller
        step = g.max_tau_rate * self.m.opt.timestep * 1e3
        self.tau = self.tau + np.clip(tau - self.tau, -step, step)
        lo, hi = self.m.actuator_ctrlrange[self.acts].T
        self.d.ctrl[self.acts] = np.clip(self.tau, lo, hi)


class JointImpedance:
    """Joint-space impedance (franka_example_controllers' joint_impedance gains):
        tau = K (q_target - q) - D dq + bias (gravity + Coriolis)
    Sim-only: the real arm is driven through Cartesian pose targets (CartesianImpedance)."""

    K = np.array([600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0])   # Nm/rad
    D = np.array([50.0, 50.0, 50.0, 20.0, 20.0, 20.0, 10.0])         # Nm s/rad

    def __init__(self, m, d):
        self.m, self.d = m, d
        self.dofs = np.array([m.joint(n).dofadr[0] for n in contract.ARM_JOINT_NAMES])
        self.acts = np.array([m.actuator(f"arm_{n}").id for n in contract.ARM_JOINT_NAMES])
        self.target = None

    def reset(self):
        self.target = self.d.qpos[self.dofs].copy()

    def compute(self):
        q, dq = self.d.qpos[self.dofs], self.d.qvel[self.dofs]
        tau = self.K * (self.target - q) - self.D * dq + self.d.qfrc_bias[self.dofs]
        lo, hi = self.m.actuator_ctrlrange[self.acts].T
        self.d.ctrl[self.acts] = np.clip(tau, lo, hi)


class SimStation:
    """One MuJoCo scene with the robot driven like the real one: flange pose targets + hand joint targets."""

    def __init__(self, conf, sim_conf=None, gains=None, start_flange=(0.45, 0.0, 0.40), start_quat=(1.0, 0.0, 0.0, 0.0),
                 n_points=None, seed=0):
        self.conf = conf
        self.spec, self.info = sim_model.build(conf, sim_conf)
        self.m = self.spec.compile()
        self.d = mujoco.MjData(self.m)
        self.arm = CartesianImpedance(self.m, self.d, gains=gains)
        self.arm_joints = JointImpedance(self.m, self.d)
        # reflexes like libfranka's: self-collision, contact force, joint position / velocity limits (Panda datasheet).
        # Off by default: the sim reports contacts and unreachable poses instead of stopping (sim_node logs them)
        self.reflexes = False
        self.reflex_limits = {"contact_n": 60.0, "joint_limit_rad": 0.005}
        self._arm_lo, self._arm_hi = Panda().lower, Panda().upper
        self._arm_vmax = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
        self.arm_mode = "cartesian"   # command_arm -> "cartesian", command_arm_joints -> "joint"
        self.hand_qadr = np.array([self.m.joint(n).qposadr[0] for n in hand.JOINT_NAMES])
        self.hand_acts = np.array([self.m.actuator(f"hand_{n}").id for n in hand.JOINT_NAMES])
        self.site = {n: self.m.site(n).id for n in ("flange", "palm", "index_knuckle", "pinky_knuckle")}
        self.tip_sites = [self.m.site(f"{f}_tip").id for f in ("thumb", "index", "middle", "ring", "pinky")]
        n_points = n_points or (self.conf.get("vision") or {}).get("n_points", [250, 450])
        self._sample_object_points(n_points, seed)
        self.reset(start_flange, start_quat)

    # --- setup ----------------------------------------------------------------------------
    def _sample_object_points(self, n_points, seed):
        """Fixed surface points per object (body frame), the tracker's slot layout: obj_id = object index."""
        rng = np.random.default_rng(seed)
        self.obj_bodies, pts, ids = [], [], []
        for k, n in enumerate(n_points):
            name = f"obj_{k}"
            if mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name) < 0:
                break
            b = self.m.body(name).id
            self.obj_bodies.append(b)
            P = []
            geoms = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == b]
            area = np.array([self._box_area(self.m.geom_size[g]) for g in geoms])
            for g in rng.choice(geoms, n, p=area / area.sum()):
                P.append(self.m.geom_pos[g] + self._box_surface_point(self.m.geom_size[g], rng))
            pts.append(np.array(P))
            ids.append(np.full(n, k))
        self.obj_local, self.obj_id = pts, (np.concatenate(ids) if ids else np.zeros(0, int))

    @staticmethod
    def _box_area(h):
        return 8 * (h[0] * h[1] + h[1] * h[2] + h[0] * h[2])

    @staticmethod
    def _box_surface_point(h, rng):
        faces = np.array([h[1] * h[2], h[1] * h[2], h[0] * h[2], h[0] * h[2], h[0] * h[1], h[0] * h[1]])
        f = rng.choice(6, p=faces / faces.sum())
        p = rng.uniform(-h, h)
        p[f // 2] = h[f // 2] * (1 if f % 2 else -1)
        return p

    def lowest_point(self, flange_pos, flange_quat, hand_q):
        """Lowest robot mesh vertex (z, body name) with the flange at this pose and the hand at hand_q (17,).

        Kinematics only, on a scratch copy of the state (arm joints from Panda.ik); used to plan heights above the
        table. Every robot mesh counts (arm links, ORCA), so a low wrist is caught too, but only vertices over the
        table (the arm's base stands beside it)."""
        if not hasattr(self, "_mesh_geoms"):
            self._mesh_geoms = [g for g in range(self.m.ngeom)
                                if self.m.geom_dataid[g] >= 0 and self.m.geom_group[g] == sim_model.VISUAL_GROUP]
            self._scratch = mujoco.MjData(self.m)
        d = self._scratch
        q_arm, err = arm_ik(flange_pos, flange_quat, self.arm_q())
        if err > 5e-3:   # Panda.ik leaves ~1-2 mm near some orientations: irrelevant for height planning
            raise ValueError(f"flange pose {np.round(flange_pos, 3)} is not reachable (IK error {err * 1e3:.1f} mm)")
        d.qpos[:] = self.d.qpos
        d.qpos[[self.m.joint(n).qposadr[0] for n in contract.ARM_JOINT_NAMES]] = q_arm
        d.qpos[self.hand_qadr] = hand_q
        mujoco.mj_kinematics(self.m, d)
        best = (np.inf, None)
        table = self.m.geom("table")
        lo, hi = table.pos[:2] - table.size[:2], table.pos[:2] + table.size[:2]
        for g in self._mesh_geoms:
            mid = self.m.geom_dataid[g]
            v = self.m.mesh_vert[self.m.mesh_vertadr[mid]:self.m.mesh_vertadr[mid] + self.m.mesh_vertnum[mid]]
            w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            w = w[np.all((w[:, :2] >= lo) & (w[:, :2] <= hi), axis=1)]
            z = w[:, 2].min() if len(w) else np.inf
            if z < best[0]:
                best = (float(z), self.m.body(self.m.geom_bodyid[g]).name)
        return best

    def reset(self, flange_pos=None, flange_quat=None, hand_q=None, q_arm=None):
        """Arm joints = q_arm, or by IK to the flange pose; hand at hand_q (default neutral); objects at their start;
        at rest. The arm controller holds the resulting flange pose with this posture as its null-space target."""
        mujoco.mj_resetData(self.m, self.d)
        if q_arm is None:
            q_arm, err = arm_ik(flange_pos, flange_quat)
            if err > 1e-3:
                raise ValueError(f"start flange pose {flange_pos} is not reachable (IK error {err * 1e3:.1f} mm)")
        for n, v in zip(contract.ARM_JOINT_NAMES, q_arm):
            self.d.qpos[self.m.joint(n).qposadr[0]] = v
        q_hand = hand.NEUTRAL_RAD if hand_q is None else np.asarray(hand_q, dtype=np.float64)
        self.d.qpos[self.hand_qadr] = q_hand
        self.d.ctrl[self.hand_acts] = q_hand
        mujoco.mj_forward(self.m, self.d)
        self.arm.reset()
        self.arm_joints.reset()
        self.arm_mode = "cartesian"
        self.contacts, self.self_contacts, self.max_contact_n = {}, {}, 0.0
        self.reflex, self._reflex_armed_at = None, self.t

    # --- commands (what policy_node sends in Live) -------------------------------------------
    def command_arm(self, pos, quat_xyzw):
        if self.reflex:
            return
        if self.arm_mode != "cartesian":
            self.arm.reset()
            self.arm_mode = "cartesian"
        self.arm.set_target(pos, quat_xyzw)

    def command_arm_joints(self, q):
        """Arm joint targets (7,) rad, clamped to the joint limits (sim only, see JointImpedance)."""
        if self.reflex:
            return
        panda = Panda()
        self.arm_joints.target = np.clip(np.asarray(q, dtype=np.float64), panda.lower, panda.upper)
        self.arm_mode = "joint"

    def command_hand(self, q):
        self.d.ctrl[self.hand_acts] = hand.clamp_rad(q)

    def step(self, seconds):
        for _ in range(max(1, int(round(seconds / self.m.opt.timestep)))):
            (self.arm_joints if self.arm_mode == "joint" else self.arm).compute()
            mujoco.mj_step(self.m, self.d)
            self._record_contacts()
            if self.reflexes and self.reflex is None:
                why = self._reflex_reason()
                if why:
                    self.trigger_reflex(why)

    def _body(self, g):
        return self.m.body(self.m.geom_bodyid[g]).name

    def _record_contacts(self):
        """Contacts so far: robot vs scene in self.contacts, robot vs robot in self.self_contacts,
        {(body, other): first sim time}; the largest robot contact force this step in self.max_contact_n."""
        self.max_contact_n = 0.0
        f6 = np.zeros(6)
        for i, c in enumerate(self.d.contact[:self.d.ncon]):
            r1 = self.m.geom_contype[c.geom1] == sim_model.ROBOT_CONTYPE
            r2 = self.m.geom_contype[c.geom2] == sim_model.ROBOT_CONTYPE
            if not (r1 or r2):
                continue
            mujoco.mj_contactForce(self.m, self.d, i, f6)
            self.max_contact_n = max(self.max_contact_n, abs(float(f6[0])))
            if r1 and r2:
                key = tuple(sorted((self._body(c.geom1), self._body(c.geom2))))
                self.self_contacts.setdefault(key, round(self.t, 2))
                continue
            g = (c.geom1, c.geom2) if r1 else (c.geom2, c.geom1)
            other = self.m.geom(g[1]).name or self._body(g[1])
            self.contacts.setdefault((self._body(g[0]), other), round(self.t, 2))

    def active_contacts(self, names=None):
        """Robot contacts right now: {(robot body, other)}; other = another robot body (self-collision), "table",
        or an object's name (names: obj index -> name, e.g. station.yaml vision.prompts)."""
        out = set()
        for c in self.d.contact[:self.d.ncon]:
            r1 = self.m.geom_contype[c.geom1] == sim_model.ROBOT_CONTYPE
            r2 = self.m.geom_contype[c.geom2] == sim_model.ROBOT_CONTYPE
            if not (r1 or r2):
                continue
            if r1 and r2:
                out.add(tuple(sorted((self._body(c.geom1), self._body(c.geom2)))))
                continue
            g, o = (c.geom1, c.geom2) if r1 else (c.geom2, c.geom1)
            other = self.m.geom(o).name or self._body(o)
            if other.startswith("obj_") and names:
                k = int(other.split("_")[1])
                other = names[k] if k < len(names) else other
            out.add((self._body(g), other))
        return out

    # --- reflexes (what libfranka does on the real arm: stop and stay stopped until recovered) ------------------
    def _reflex_reason(self):
        new_self = [k for k, t in self.self_contacts.items() if t >= self._reflex_armed_at]
        if new_self:
            return f"self-collision {new_self[0][0]} / {new_self[0][1]}"
        if self.max_contact_n > self.reflex_limits["contact_n"]:
            return f"contact force {self.max_contact_n:.0f} N > {self.reflex_limits['contact_n']:.0f} N"
        q, dq = self.arm_q(), self.d.qvel[self.arm.dofs]
        near = np.minimum(q - self._arm_lo, self._arm_hi - q)
        if np.any(near < self.reflex_limits["joint_limit_rad"]):
            i = int(np.argmin(near))
            return f"joint {i + 1} at its position limit"
        over = np.abs(dq) > self._arm_vmax
        if np.any(over):
            i = int(np.argmax(np.abs(dq) / self._arm_vmax))
            return f"joint {i + 1} velocity {abs(dq[i]):.2f} rad/s > {self._arm_vmax[i]:.2f}"
        return None

    def trigger_reflex(self, why):
        """Stop the arm where it is (joint hold) and ignore arm commands until recover()."""
        self.reflex = why
        self.arm_joints.target = self.arm_q()
        self.arm_mode = "joint"

    def recover(self):
        """Like "recover" on the real arm: accept commands again, holding the current pose."""
        self.reflex = None
        self._reflex_armed_at = self.t + self.m.opt.timestep
        self.arm.reset()
        self.arm_mode = "cartesian"

    # --- observations -------------------------------------------------------------------------
    @property
    def t(self):
        return float(self.d.time)

    def flange_pose(self):
        """(pos (3,), quat (x, y, z, w)): what /right/arm/end_effector_pose reports."""
        i = self.site["flange"]
        return self.d.site_xpos[i].copy(), matrix_to_quat(self.d.site_xmat[i].reshape(3, 3))

    def hand_q(self):
        return self.d.qpos[self.hand_qadr].copy()

    def arm_q(self):
        return np.array([self.d.qpos[self.m.joint(n).qposadr[0]] for n in contract.ARM_JOINT_NAMES])

    def keypoints(self):
        """(8, 3) ORCA keypoints in the base frame straight from MuJoCo (hand_points.KEYPOINT_NAMES order)."""
        s = self.d.site_xpos
        palm = [self.site["palm"], self.site["index_knuckle"], self.site["pinky_knuckle"]]
        return np.vstack([s[self.tip_sites], s[palm]])

    def object_points(self):
        """Ground-truth ObjectPoints in the base frame (what tracker_node publishes, with perfect tracking)."""
        xyz = [self.d.xpos[b] + P @ self.d.xmat[b].reshape(3, 3).T for b, P in zip(self.obj_bodies, self.obj_local)]
        return ObjectPoints(xyz=np.concatenate(xyz), obj_id=self.obj_id.copy(), t=self.t)

    def object_poses(self):
        return [(self.d.xpos[b].copy(), self.d.xquat[b].copy()) for b in self.obj_bodies]

    def observation(self, objects=True):
        pos, quat = self.flange_pose()
        return Observation(t=self.t, hand_q=self.hand_q(), arm_pos=pos, arm_quat=quat,
                           objects=self.object_points() if objects else None)

"""The safety rules every policy action goes through (ROS-free: policy_node and the simulator share it).

hand targets clamped to the ROMs and stepped by at most hand.max_step_deg per tick from the last target;
arm targets clipped to arm.workspace and stepped by arm.max_step_m / max_step_deg per tick.
Live only: an arm command is never more than arm.max_lead_m ahead of the measured pose (a stalled or lagging
arm cannot wind up commands, as in rwr_system's arm init).

Collision check (safety.collision.mode, needs the measured arm joints):
- "warn" (default): nothing is changed, but each tick the command is checked and `warnings` says what is wrong:
  the robot would hit itself (arm links, hand vs arm) or the pose is out of reach (a joint at its limit, or the arm
  cannot get there from its current posture). Contact with objects and the table is allowed: that is grasping.
- "guard": as warn, and the command is also shortened, as described below. Off by default: it kept the hand from
  objects and the table, which grasping needs; the real arm stops on contact by itself (a libfranka reflex).
- "off": no check.
Guard: the real arm does not avoid its own links, it only stops on contact (a libfranka reflex). Each tick the commanded flange pose is turned into arm joints near the measured
ones (one IK step) and checked with the capsule model (imitate_common.collision): arm links against each other, the
hand against the arm, everything against the table top. A step that would bring two robot parts closer than
safety.collision.margin_m, or the robot closer to the table than table_margin_m (and closer than they are now), is
shortened, arm and hand together, to the largest safe fraction (0 = hold the previous command); moving away from a
collision is always allowed. Braking: each new command may close at most 30 % of the gap left to the margin at the
previous command, so the commands slow down smoothly as they get near and the arm follows with only a few mm of
overshoot (inside the margin). The reference is always the previous command, never the measured pose: braking against
the measured pose let commands (up to 2 cm ahead of the arm) arrive at full speed, and once the measured hand was
inside a margin "no worse than measured" let commands ratchet down after the lagging arm into the table (both seen
in the sim).
"""
import numpy as np

from imitate_common import hand
from imitate_common.transforms import quat_normalize, slerp, step_pose


BRAKE = 0.7   # collision guard: a new command keeps at least this share of the gap left at the previous command


class ActionFilter:
    def __init__(self, conf):
        ac = conf["arm"]
        hs = conf["hand"].get("max_step_deg")
        self.hand_step = None if hs is None else np.deg2rad(hs)  # None: no per-tick limit
        self.arm_step_m, self.arm_step_rad = ac["max_step_m"], np.deg2rad(ac["max_step_deg"])
        ws = ac["workspace"]
        self.ws_lo = np.array([ws["x"][0], ws["y"][0], ws["z"][0]])
        self.ws_hi = np.array([ws["x"][1], ws["y"][1], ws["z"][1]])
        self.arm_max_lead = ac.get("max_lead_m", 0.02)
        self.last_hand = self.last_arm = None
        self.guard = None
        self.guard_reason = ""
        self.warnings = []
        sc = (conf.get("safety") or {}).get("collision") or {}
        self.mode = sc.get("mode", "guard" if sc.get("enabled") else "off")
        if self.mode not in ("off", "warn", "guard"):
            raise ValueError(f"safety.collision.mode {self.mode!r}: off, warn or guard")
        if self.mode != "off":
            from imitate_common.collision import CollisionModel, table_height

            table_z = sc.get("table_z")
            if table_z is None and sc.get("table_from_calibration", True):
                calib = _load_calibration(conf)
                table_z = None if calib is None else table_height(calib)
            self.guard = CollisionModel(ac["T_flange_mount"], table_z=table_z,
                                        table_x_min=sc.get("table_x_min", 0.15), margin=sc.get("margin_m", 0.02),
                                        table_margin=sc.get("table_margin_m", 0.01))

    def reset(self, hand_q, arm=None):
        """Start from the measured state: hand_q (17,), arm = (pos, quat) or None (arm not used)."""
        self.last_hand = np.asarray(hand_q, dtype=np.float64).copy()
        self.last_arm = None if arm is None else (np.asarray(arm[0], dtype=np.float64).copy(),
                                                  np.asarray(arm[1], dtype=np.float64).copy())

    def apply(self, hand_t, arm_t, live, arm_measured=None, arm_q=None, hand_q=None):
        """hand_t (17,) or None (hold), arm_t = (pos, quat) or None (hold); arm_measured = (pos, quat) (live);
        arm_q (7,) / hand_q (17,): measured joints, for the collision guard (skipped when either is missing).

        Updates and returns (last_hand, last_arm, hand_clip_deg, arm_clip_mm): the targets to send.
        self.guard_reason says what the collision guard clipped this tick ("" = nothing)."""
        prev_hand = None if self.last_hand is None else self.last_hand.copy()
        prev_arm = None if self.last_arm is None else (self.last_arm[0].copy(), self.last_arm[1].copy())
        hand_clip = arm_clip = 0.0
        if hand_t is not None:
            raw = np.asarray(hand_t, dtype=np.float64)
            self.last_hand = hand.step_limit(self.last_hand, hand.clamp_rad(raw), self.hand_step)
            hand_clip = float(np.rad2deg(np.nanmax(np.abs(raw - self.last_hand))))
        if arm_t is not None and self.last_arm is not None:
            raw_pos = np.asarray(arm_t[0], dtype=np.float64)
            target = np.clip(raw_pos, self.ws_lo, self.ws_hi)
            pos, quat = step_pose(*self.last_arm, target, quat_normalize(arm_t[1]), self.arm_step_m, self.arm_step_rad)
            if live:  # no wind-up: stay within max_lead of where the arm actually is
                lead = pos - arm_measured[0]
                dist = float(np.linalg.norm(lead))
                if dist > self.arm_max_lead:
                    pos = arm_measured[0] + lead * (self.arm_max_lead / dist)
            self.last_arm = (pos, quat)
            arm_clip = float(np.linalg.norm(raw_pos - pos) * 1e3)
        self.guard_reason = ""
        self.warnings = []
        if (self.mode == "guard" and arm_q is not None and hand_q is not None and self.last_arm is not None
                and prev_arm is not None and prev_hand is not None):
            f = self._guard_fraction(prev_arm, prev_hand, np.asarray(arm_q, dtype=np.float64),
                                     np.asarray(hand_q, dtype=np.float64))
            if f < 1.0:
                self.last_arm = (prev_arm[0] + f * (self.last_arm[0] - prev_arm[0]),
                                 slerp(prev_arm[1], self.last_arm[1], f))
                self.last_hand = prev_hand + f * (self.last_hand - prev_hand)
                if arm_t is not None:
                    arm_clip = float(np.linalg.norm(np.asarray(arm_t[0]) - self.last_arm[0]) * 1e3)
                if hand_t is not None:
                    hand_clip = float(np.rad2deg(np.nanmax(np.abs(np.asarray(hand_t) - self.last_hand))))
        if self.guard is not None and arm_q is not None and self.last_arm is not None and self.last_hand is not None:
            self.warnings = self.check(np.asarray(arm_q, dtype=np.float64), self.last_arm, self.last_hand)
        return self.last_hand, self.last_arm, hand_clip, arm_clip

    def check(self, arm_q, arm_cmd, hand_cmd, pos_tol=0.01, rot_tol_deg=5.0, limit_rad=0.01):
        """What is wrong with sending this command from the measured arm joints (messages, [] = nothing):
        self-collision of the robot, or a pose out of reach. Objects and the table are not checked (grasping)."""
        from imitate_common.transforms import quat_angle, matrix_to_quat

        out = []
        q = self.guard.predict_arm_q(arm_q, *arm_cmd, iters=5)
        T = self.guard.panda.fk(q)
        pos_err = float(np.linalg.norm(T[:3, 3] - arm_cmd[0]))
        rot_err = float(np.rad2deg(quat_angle(matrix_to_quat(T[:3, :3]), arm_cmd[1])))
        near = np.minimum(q - self.guard.panda.lower, self.guard.panda.upper - q)
        at_limit = [f"joint {i + 1}" for i in np.nonzero(near < limit_rad)[0]]
        if pos_err > pos_tol or rot_err > rot_tol_deg or at_limit:
            why = ", ".join(at_limit) + " at its limit" if at_limit else "not reachable from the current posture"
            out.append(f"pose out of reach ({why}; {pos_err * 1e3:.0f} mm / {rot_err:.0f} deg off)")
        names, d = self.guard.slacks(q, hand_cmd, with_margins=False)
        hits = [(x, n) for n, x in zip(names, d) if not n.endswith("/ table") and x < 0]
        if hits:
            x, n = min(hits)
            out.append(f"self-collision: {n} ({-x * 1e3:.0f} mm into each other)")
        return out

    def _violation(self, arm_q, arm_cmd, hand_cmd, floor):
        """(worst amount (m) any pair would end below its floor, its name) for this command; <= 0 = fine."""
        q = self.guard.predict_arm_q(arm_q, *arm_cmd)
        names, d = self.guard.slacks(q, hand_cmd)
        with np.errstate(invalid="ignore"):
            short = np.where(np.isfinite(d), floor - d, 0.0)     # inf = a link not over the table: nothing to check
        i = int(np.argmax(short))
        return float(short[i]), names[i], float(d[i])

    def _guard_fraction(self, prev_arm, prev_hand, arm_q, hand_q):
        """Largest fraction of this tick's step (prev -> new command) that, for every checked pair on its own, closes
        at most 1 - BRAKE of the gap left to its margin at the previous command, or doesn't shrink that gap when it is
        already inside the margin (some pairs sit inside it in normal postures: they must not hide the others).
        1 = the step is fine."""
        _, now = self.guard.slacks(self.guard.predict_arm_q(arm_q, *prev_arm), prev_hand)   # at the previous command
        with np.errstate(invalid="ignore"):
            # inf = a link not over the table yet: once it gets there it must simply stay outside the margin
            floor = np.where(np.isinf(now), 0.0, np.where(now > 0, BRAKE * now, now - 1e-4))

        def cmd(f):
            arm = (prev_arm[0] + f * (self.last_arm[0] - prev_arm[0]), slerp(prev_arm[1], self.last_arm[1], f))
            return arm, prev_hand + f * (self.last_hand - prev_hand)

        short, what, d = self._violation(arm_q, *cmd(1.0), floor)
        if short <= 0:
            return 1.0
        lo, hi = 0.0, 1.0
        for _ in range(5):
            mid = (lo + hi) / 2
            if self._violation(arm_q, *cmd(mid), floor)[0] <= 0:
                lo = mid
            else:
                hi = mid
        where = f"{-d * 100:.1f} cm inside its margin" if d < 0 else f"{d * 100:.1f} cm from its margin"
        self.guard_reason = f"{what}: {where}, step x{lo:.2f}"
        return lo


def _load_calibration(conf):
    import json

    from deploy import config as cfg

    path = (conf.get("cameras") or {}).get("calibration")
    if not path:
        return None
    path = cfg.resolve(path)
    return json.loads(path.read_text()) if path.exists() else None

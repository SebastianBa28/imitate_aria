"""How the real arm answers a flange pose command, fitted to recordings of the robot (robot_id/fit_arm.py).

Per axis (3 translations in m, 3 rotations as a rotation vector from the first pose, base frame):

    command --delay--> reference model --> arm --> measured flange pose
    reference model: the NUC's MPC (multipanda_ros2 panda_mpc_controller.reference_model, read from the live
        controller): r'' = wn^2 (u - r) - 2 zeta wn r', |r''| <= a_max.  wn 8, zeta 1.48, a_max 3.5 / 20 (rot).
    arm: y'' = w^2 (r + bias - y) - 2 z w y' - friction, friction = Coulomb: it opposes the motion with a constant
        deceleration f and holds the arm still while the controller's pull is below f. So a move stops f / w^2 short
        of its target, from whichever side it came (what the real arm does: a 3 cm step ends ~5 mm short).

Only numpy. The state is stepped at DT whatever the caller's step."""
import json
from collections import deque
from pathlib import Path

import numpy as np

DT = 0.002
PARAMS_PATH = Path(__file__).parent / "arm_params.json"
REFERENCE = {"wn": 8.0, "zeta": 1.48, "a_max": 3.5, "a_max_rot": 20.0}
AXES = ("x", "y", "z", "rx", "ry", "rz")


def simulate_axis(u, p, ref, a_max, dt=DT, y0=0.0):
    """One axis. u: the command sampled every dt (not yet delayed). p: {delay, w, z, f, bias}. -> y, same length."""
    n = len(u)
    d = p["delay"] / dt
    k0, frac = int(d), d - int(d)
    ud = np.empty(n)
    idx = np.clip(np.arange(n) - k0, 0, n - 1)
    ud[:] = (1 - frac) * u[idx] + frac * u[np.clip(idx - 1, 0, n - 1)]
    ul = ud.tolist()
    wr2, cr = ref["wn"] ** 2, 2 * ref["zeta"] * ref["wn"]
    w2, c, f, b = p["w"] ** 2, 2 * p["z"] * p["w"], p["f"], p["bias"]
    r, rv, y, v = y0 - b, 0.0, y0, 0.0
    out = [0.0] * n
    for i in range(n):
        ra = wr2 * (ul[i] - r) - cr * rv
        ra = a_max if ra > a_max else (-a_max if ra < -a_max else ra)
        rv += ra * dt
        r += rv * dt
        pull = w2 * (r + b - y)
        if v == 0.0:
            if pull > f:
                v = (pull - f) * dt
            elif pull < -f:
                v = (pull + f) * dt
        else:
            s = 1.0 if v > 0 else -1.0
            nv = (v + (pull - s * f) * dt) / (1.0 + c * dt)      # damping implicit: stable for any c
            v = 0.0 if nv * s < 0 else nv
        y += v * dt
        out[i] = y
    return np.array(out)


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def quat_to_rotvec(q, q_ref):
    """Rotation vector (base frame) taking q_ref to q; quaternions (x, y, z, w)."""
    d = quat_mul(q, q_ref * [-1, -1, -1, 1])
    if d[3] < 0:
        d = -d
    s = np.linalg.norm(d[:3])
    return 2 * d[:3] if s < 1e-9 else d[:3] / s * 2 * np.arctan2(s, d[3])


def rotvec_to_quat(w, q_ref):
    th = np.linalg.norm(w)
    d = np.r_[0.0, 0.0, 0.0, 1.0] if th < 1e-12 else np.r_[np.sin(th / 2) * w / th, np.cos(th / 2)]
    q = quat_mul(d, q_ref)
    return q / np.linalg.norm(q)


class ArmModel:
    """The fitted arm, stepped online: command(pos, quat) whenever one arrives, step(seconds) -> (pos, quat)."""

    def __init__(self, params=None):
        params = params or json.loads(PARAMS_PATH.read_text())
        self.ref = params.get("reference", REFERENCE)
        ax = [params["axes"][a] for a in AXES]
        self.delay = np.array([p["delay"] for p in ax])
        self.w2 = np.array([p["w"] ** 2 for p in ax])
        self.c = np.array([2 * p["z"] * p["w"] for p in ax])
        self.f = np.array([p["f"] for p in ax])
        self.bias = np.array([p["bias"] for p in ax])
        self.a_max = np.array([self.ref["a_max"]] * 3 + [self.ref["a_max_rot"]] * 3)
        self.t = 0.0

    def reset(self, pos, quat):
        """At rest at this measured pose, holding it."""
        self.q0 = np.asarray(quat, float) / np.linalg.norm(quat)
        self.y = np.r_[np.asarray(pos, float), 0.0, 0.0, 0.0]
        self.v = np.zeros(6)
        self.r, self.rv = self.y - self.bias, np.zeros(6)
        self.t, self._left = 0.0, 0.0
        self.history = deque([(-1.0, self.y - self.bias)])       # (time, command as 6-vector)

    def command(self, pos, quat):
        self.history.append((self.t, np.r_[np.asarray(pos, float),
                                           quat_to_rotvec(np.asarray(quat, float), self.q0)]))

    def _delayed(self):
        while len(self.history) > 1 and self.history[1][0] <= self.t - self.delay.max():
            self.history.popleft()
        u = np.empty(6)
        for i in range(6):
            t = self.t - self.delay[i]
            val = self.history[0][1][i]
            for th, c in self.history:
                if th > t:
                    break
                val = c[i]
            u[i] = val
        return u

    def step(self, seconds):
        self._left += seconds
        while self._left >= DT - 1e-12:
            self._left -= DT
            u = self._delayed()
            ra = np.clip(self.ref["wn"] ** 2 * (u - self.r) - 2 * self.ref["zeta"] * self.ref["wn"] * self.rv,
                         -self.a_max, self.a_max)
            self.rv += ra * DT
            self.r += self.rv * DT
            pull = self.w2 * (self.r + self.bias - self.y)
            stuck = self.v == 0.0
            start = np.sign(pull) * np.maximum(np.abs(pull) - self.f, 0.0) * DT
            s = np.sign(self.v)
            slide = (self.v + (pull - s * self.f) * DT) / (1.0 + self.c * DT)
            slide = np.where(slide * s < 0, 0.0, slide)
            self.v = np.where(stuck, start, slide)
            self.y = self.y + self.v * DT
            self.t += DT
        return self.pose()

    def pose(self):
        return self.y[:3].copy(), rotvec_to_quat(self.y[3:], self.q0)

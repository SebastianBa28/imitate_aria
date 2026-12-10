"""A scripted arm motion for identifying the real Franka controller (system identification for the sim), run by
policy_node like any policy, so the station's own guarantees apply (Preview first, workspace clip, stale -> fault).

Plug in (ROBOT_RECORDING.md does this): policy.plugin = "excite_policy:ExcitePolicy" with this folder on PYTHONPATH.
Only numpy and deploy.policies.base: runs on the `control` branch station as it is.

Everything is relative to the flange pose at Start, which must be within START_TOL of arm.home (reset() refuses
otherwise: policy_node then refuses Start). The hand is never commanded (holds). Segments, each with holds around it:
  steps        +-3 cm along base x, y, z (the command jumps; 3 s to settle)
  rot_steps    +-8 deg about base x, y, z, around the start orientation
  sweeps       sine sweep 0.1 -> 1.5 Hz, 2 cm amplitude, 15 s per axis (x, y, z), faded in and out
  ramps        constant speed 5 and 10 cm/s over 5 cm along x and y, and back
  random       a smooth random path within +-2.5 cm / +-4 deg, 25 s, seed 0 (the same every run): kept for validation
then it holds the start pose ("done"). ~150 s in all. Every tick Action.info carries "seg" (segment number, SEGMENTS
order), "t_seg" and the commanded offset, which policy_node publishes on /policy/metrics: the recording can be cut
into segments from that.

Size limits (MAX_OFFSET_M, MAX_ROT_DEG) are checked on the whole plan when the class loads: nothing larger can be sent.
Joint 4 (elbow) is the tight one: at control's arm.home (2026-12-09) it is 15.5 deg from its -176 deg limit; in the
MuJoCo arm this plan keeps it >= ~10 deg away (the random path was smaller than +-4 cm / 6 deg for that reason).
"""
import numpy as np

from deploy.policies.base import Action, Policy

DT = 0.1                         # s: policy.hz 10 (each segment is defined in seconds; the plan is sampled at 1/hz)
START_TOL = (0.03, 10.0)         # m, deg: start must be this close to arm.home
MAX_OFFSET_M, MAX_ROT_DEG = 0.05, 10.0
SEGMENTS = ("hold", "steps", "rot_steps", "sweeps", "ramps", "random", "done")


def _rotvec_to_quat(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return np.concatenate([np.sin(th / 2) * w / th, [np.cos(th / 2)]])      # x, y, z, w


def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def _angle_deg(qa, qb):
    return float(np.degrees(2 * np.arccos(np.clip(abs(np.dot(qa, qb)), -1.0, 1.0))))


def build_plan(hz=10.0):
    """-> (offsets (T, 3) m, rotvecs (T, 3) rad, seg (T,) int, t_seg (T,) s): the whole motion at hz, base frame,
    relative to the start pose."""
    dt = 1.0 / hz
    pos, rot, seg, tseg = [], [], [], []

    def add(duration, fp=lambda t: np.zeros(3), fr=lambda t: np.zeros(3), s=0):
        for k in range(int(round(duration / dt))):
            t = k * dt
            pos.append(fp(t))
            rot.append(fr(t))
            seg.append(s)
            tseg.append(t)

    S = {n: i for i, n in enumerate(SEGMENTS)}
    add(3.0, s=S["hold"])
    for ax in range(3):                                    # position steps
        for sign in (1, -1):
            e = np.eye(3)[ax] * 0.03 * sign
            add(3.0, fp=lambda t, e=e: e, s=S["steps"])
            add(3.0, s=S["steps"])
    for ax in range(3):                                    # rotation steps
        for sign in (1, -1):
            e = np.eye(3)[ax] * np.deg2rad(8.0) * sign
            add(3.0, fr=lambda t, e=e: e, s=S["rot_steps"])
            add(3.0, s=S["rot_steps"])
    T_sw, f0, f1 = 15.0, 0.1, 1.5                           # sine sweeps (linear chirp), faded in / out over 1 s
    for ax in range(3):
        def sweep(t, ax=ax):
            ph = 2 * np.pi * (f0 * t + (f1 - f0) * t * t / (2 * T_sw))
            fade = min(1.0, t / 1.0, (T_sw - t) / 1.0)
            return np.eye(3)[ax] * 0.02 * np.sin(ph) * max(fade, 0.0)
        add(T_sw, fp=sweep, s=S["sweeps"])
        add(2.0, s=S["sweeps"])
    for ax in (0, 1):                                      # constant-speed ramps out and back
        for v in (0.05, 0.10):
            d, T = 0.05, 0.05 / v
            add(T, fp=lambda t, ax=ax, T=T: np.eye(3)[ax] * d * t / T, s=S["ramps"])
            add(2.0, fp=lambda t, ax=ax: np.eye(3)[ax] * d, s=S["ramps"])
            add(T, fp=lambda t, ax=ax, T=T: np.eye(3)[ax] * d * (1 - t / T), s=S["ramps"])
            add(2.0, s=S["ramps"])
    rng = np.random.default_rng(0)                         # smooth random path: a few sines per axis, seeded
    T_r = 25.0
    comps = [(rng.uniform(0.1, 0.8, 3), rng.uniform(0, 2 * np.pi, 3)) for _ in range(6)]

    def rand(t, lo, hi, amp):
        fade = max(min(1.0, t / 2.0, (T_r - t) / 2.0), 0.0)
        out = np.array([sum(np.sin(2 * np.pi * f[i] * t + p[i]) for f, p in comps[lo:hi]) for i in range(3)])
        return amp * fade * out / (hi - lo)
    add(T_r, fp=lambda t: rand(t, 0, 3, 0.025), fr=lambda t: rand(t, 3, 6, np.deg2rad(4.0)), s=S["random"])
    add(3.0, s=S["done"])
    return np.array(pos), np.array(rot), np.array(seg), np.array(tseg)


_P, _R, _, _ = build_plan()
assert np.abs(_P).max() <= MAX_OFFSET_M + 1e-9, "excitation plan larger than MAX_OFFSET_M"
assert np.degrees(np.linalg.norm(_R, axis=1)).max() <= MAX_ROT_DEG + 1e-9, "excitation plan larger than MAX_ROT_DEG"


class ExcitePolicy(Policy):
    def __init__(self, checkpoint, conf):
        super().__init__(checkpoint, conf)
        self.hz = float(conf["policy"]["hz"])
        self.home = conf["arm"].get("home")
        self.plan = build_plan(self.hz)
        self.start = None
        self.k = 0

    def reset(self, obs):
        """Refuses (raises: policy_node refuses Start) unless the arm is at arm.home."""
        if obs.arm_pos is None:
            raise RuntimeError("no arm pose")
        if self.home is None:
            raise RuntimeError("arm.home is not set: Home the arm first (the plan is relative to it)")
        d = float(np.linalg.norm(np.asarray(obs.arm_pos) - self.home[:3]))
        a = _angle_deg(np.asarray(obs.arm_quat), np.asarray(self.home[3:7]))
        if d > START_TOL[0] or a > START_TOL[1]:
            raise RuntimeError(f"arm is {d * 100:.1f} cm / {a:.0f} deg from arm.home: press Home first")
        self.start = (np.asarray(obs.arm_pos, float).copy(), np.asarray(obs.arm_quat, float).copy())
        self.k = 0

    def act(self, obs):
        P, R, seg, tseg = self.plan
        k = min(self.k, len(P) - 1)
        self.k += 1
        pos = self.start[0] + P[k]
        quat = _quat_mul(_rotvec_to_quat(R[k]), self.start[1])          # base-frame rotation of the start pose
        quat /= np.linalg.norm(quat)
        return Action(hand_q=None, arm_pos=pos, arm_quat=quat,
                      info={"seg": float(seg[k]), "t_seg": float(tseg[k]), "dx": float(P[k][0]),
                            "dy": float(P[k][1]), "dz": float(P[k][2]),
                            "rot_deg": float(np.degrees(np.linalg.norm(R[k]))),
                            "progress": float(min(1.0, self.k / len(P)))})

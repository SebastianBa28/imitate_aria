"""A scripted hand motion to identify the real ORCA hand's servos for the sim, run by policy_node like any policy
(Preview first, ROM clamp, stale -> fault). The arm is not moved (it holds its pose at Start).

policy.plugin = "excite_hand:ExciteHand" with this folder on PYTHONPATH.

Relative to the hand pose at Start (press Home first: neutral). One joint at a time: a step out and back, then a
sine sweep 0.2 -> 2 Hz; then all four fingers close and open together at three speeds. ~2.5 min. Offsets are small
(fingers flex at most +40 deg, abduction +-8 deg, thumb +-15 deg); the wrist is not moved. Take everything out of the
hand's reach."""
import numpy as np

from deploy.policies.base import Action, Policy
from kinematics import hand

FINGERS = ("index", "middle", "ring", "pinky")
# joint -> offset in deg (the sign is the direction away from neutral that has room)
AMP = {**{f"{f}_mcp": 40.0 for f in FINGERS}, **{f"{f}_pip": 40.0 for f in FINGERS},
       **{f"{f}_abd": 8.0 for f in FINGERS},
       "thumb_cmc": 15.0, "thumb_abd": -15.0, "thumb_mcp": 20.0, "thumb_dip": 25.0}


def build_plan(hz):
    """-> offsets (T, 17) rad from the start pose."""
    dt, rows = 1.0 / hz, []

    def add(duration, f=lambda t: {}):
        for k in range(int(round(duration * hz))):
            q = np.zeros(hand.NUM_JOINTS)
            for name, deg in f(k * dt).items():
                q[hand.JOINT_NAMES.index(name)] = np.deg2rad(deg)
            rows.append(q)

    add(2.0)
    for j, a in AMP.items():
        add(1.2, lambda t: {j: a})
        add(1.2)

        def sweep(t, j=j, a=a, T=5.0):
            phase = 2 * np.pi * (0.2 * t + 1.8 * t * t / (2 * T))
            return {j: a * 0.5 * (1 - np.cos(phase)) * min(1.0, (T - t) / 0.5)}
        add(5.0, sweep)
        add(0.5)
    flex = [f"{f}_{k}" for f in FINGERS for k in ("mcp", "pip")]
    for period in (4.0, 2.0, 1.0):
        add(2 * period, lambda t, p=period: {j: 20.0 * (1 - np.cos(2 * np.pi * t / p)) for j in flex})
        add(1.0)
    return np.array(rows)


class ExciteHand(Policy):
    def __init__(self, checkpoint, conf):
        super().__init__(checkpoint, conf)
        self.plan = build_plan(float(conf["policy"]["hz"]))
        self.start, self.k = None, 0

    def reset(self, obs):
        off = np.degrees(np.abs(obs.hand_q - hand.NEUTRAL_RAD))
        off[0] = 0.0
        if off.max() > 20.0:
            raise RuntimeError(f"hand is {off.max():.0f} deg from neutral: press Home first")
        self.start, self.k = hand.NEUTRAL_RAD.copy(), 0
        self.start[0] = obs.hand_q[0]

    def act(self, obs):
        k = min(self.k, len(self.plan) - 1)
        self.k += 1
        return Action(hand_q=self.start + self.plan[k], info={"progress": min(1.0, self.k / len(self.plan))})

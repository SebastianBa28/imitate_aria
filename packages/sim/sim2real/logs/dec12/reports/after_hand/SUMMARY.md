# After steps 1 (table) + 3 (arm) + 2 (hand servos): sim vs robot, 2026-12-11 logs

On top of `../after_arm/SUMMARY.md` (table offset, arm refit), `config/sim_s2r.yaml` `sim.hand`:
- `delay_s: 0.05`: every hand command acts 50 ms late. The step fits (`fit_hand.py`) give 55-80 ms dead time from the
  robot's logged command to its logged joint angle; 50 ms in the sim reproduces the measured 10 % delay (80 ms) at
  the replay's 10 ms command grid (part of the robot's lag is in reading the joints, not in the motors).
- `joints: {name: {kp, kv}}`: per-joint servo gains from the step fits (2nd order, ~critically damped; converted with
  each joint's inertia); ring_abd = mean of index/pinky abd (one usable step); wrist unchanged (no steps recorded).
- `stops_deg`: joints the real hand cannot move past (current at the 900+ mA limit), from `hand_rom_measured.json`:
  wrist [-49, 37], thumb_mcp [-25, 83], middle_abd [-7.8, 6.0], ring_abd [-3.2, 9.5], ring_mcp [-20.6, 100]. Only
  the joint range changes; commands keep the station's ROM. Not finger collisions: the finger meshes/capsules don't
  predict these stops (they overlap at neutral or never meet), so they are the hand's own mechanical/calibration limits.
- New in `sim/model.py` (`stops_deg`, `joints`) and `sim/robot.py` (command delay queue).

Hand test: 62 -> **90 / 102** checks pass; hand joints RMS 2.6 -> 1.5 deg. Steps (median over 16 joints), robot / sim
before -> sim now: delay 80 / 30 -> 80 ms (11/16 pass), rise 0.13 / 0.06 -> 0.14 s (14/16), overshoot 0 / 2.3 ->
0.03 deg (16/16), steady state 0.7 / 0.06 -> 0.09 deg (16/16). ROM ends: all 5 blocked joints now match; still off
by 3-3.6 deg (unblocked, not at the current limit): index_abd lower, index_pip lower, pinky_pip upper.

| test | flange pos RMS (mm) | flange rot RMS (deg) | hand joints RMS (deg) | checks pass |
|---|---|---|---|---|
| hand | 4.8 | 2.3 | 1.5 | 90 / 102 |
| grid | 5.7 | 2.5 | 0.7 | 18 / 98 |
| kin | 4.1 | 1.7 | 1.7 | 1 / 4 |
| touch | 5.3 | 1.9 | 1.1 | 10 / 17 (contact 5/6) |
| touch2 | 5.4 | 1.8 | 1.1 | 11 / 17 (contact 5/6) |

Not modelled (hand):
- **Index blocked by the thumb in a fist**: commanded fist (mcp/pip 90, thumb mcp/dip 70), the real index stops at
  mcp 64 / pip 80.5 at the current limit; every other finger closes. The sim has no contacts inside the hand, so its
  index closes fully (index_mcp is the worst joint, 3.9 deg RMS, all of it in the fist/close-open segments). The
  meshes' convex hulls would block it at ~42 deg (too early): needs thin finger collision shapes (contact step).
- Steady-state errors up to ~1.5 deg on some joints (index_pip, ring_abd): the real servos stop short (deadband /
  friction); the sim's do not.
- Grip force: the real currents saturate at ~1000 mA; the sim's finger force limit (1 N m) is not fitted (no force
  data; needs a grasp/press test).
- Wrist dynamics: no wrist steps in the test.

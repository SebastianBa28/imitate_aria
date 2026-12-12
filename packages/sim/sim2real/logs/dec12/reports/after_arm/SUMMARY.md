# After steps 1 (table) + 3 (arm): sim vs robot, 2026-12-11 logs

Changes vs the baseline (`../before/SUMMARY.md`), all sim-side (`config/sim_s2r.yaml`):
- `sim.table.offset_m: -0.0035`: the real table is a flat 3.5 mm below the calibrated plane (rms 0.9 mm, no
  significant tilt), from the touch snapshots' depth anchored on the two spots that touched (`touch_depth.py`).
- `sim.arm_params: real_arm_params_dec12.json`: the real-arm controller model refitted on the grid run (even windows)
  + the first touch run (`fit_arm.py`), with a new constant flange torque term. Dec 10 params kept as
  `real_arm_params.json`.

| test | flange pos RMS (mm) | flange rot RMS (deg) | arm joints RMS (deg) | checks pass (before -> after) |
|---|---|---|---|---|
| hand | 2.8 -> **4.8** | 0.7 -> **2.3** | 0.2 -> 0.8 | 64 -> 62 / 102 |
| grid | 7.9 -> 5.7 | 4.3 -> 2.5 | 4.2 -> 3.6 | 9 -> 18 / 98 |
| kin | 6.0 -> 4.1 | 4.5 -> 1.7 | 3.8 -> 3.2 | 1 -> 1 / 4 |
| touch | 6.1 -> 5.3 | 3.7 -> 1.9 | 4.4 -> 4.1 | 6 -> 11 / 17 |
| touch2 | 6.1 -> 5.4 | 3.6 -> 1.8 | 4.1 -> 3.8 | 7 -> 11 / 17 |

Grid settled pose, sim vs robot (median / p90): position 7.0 / 11.8 -> 4.4 / 7.8 mm, rotation 2.2 / 4.5 -> 0.8 / 1.9
deg (passes). Windowed fit check (`fit_arm.py --eval-only`), settled median on data NOT fitted: grid odd windows
7.4 -> 4.6 mm, 3.9 -> 2.3 deg; touch2 6.1 -> 6.7 mm, 4.3 -> 1.9 deg; kin 2.2 -> 3.4 mm, 2.4 -> 0.6 deg.

Touch contact (robot: observed): agrees at 2/6 (baseline) -> 3/6 (table) -> 5/6 (table + arm), on both runs. The
sim now reproduces the direction-dependent roll (touch2 roll about x, robot / sim: -5.7/-5.2, +6.7/+6.7, +1.6/+0.1,
-5.4/-4.2, +6.6/+5.7, +6.6/+6.0 deg). Spot 3 still touches in the sim (0.9 N): its pad collision shape reaches the
table at a visual-pad height of -1.5 mm while the table is at -3.5 mm (~2 mm of collision padding): fix in the contact
step.

Still not modelled / open:
- The constant part of the arm error is only partly captured (touch: robot x error -8..-11 mm, sim ~-3): a constant
  base-frame force/torque cannot represent a payload error (its gravity moment turns with the hand). A payload term
  (extra mass at an offset in the flange frame) is the physical model to try; or Sebastian fixes the payload.
- Holding still at home (hand test) got worse: 2.8 -> 4.8 mm (the Dec 10 fit was made there).
- Hand servos (step 2), joint signs (4), camera kinematics (5), contact (6) not done yet.

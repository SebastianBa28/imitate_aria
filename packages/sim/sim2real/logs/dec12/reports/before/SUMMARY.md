# Baseline ("before"): current sim vs robot, 2026-12-11 logs

Sim: branch `sim2real` at e6a3796 + two fixes: `sim_run.py replay` clears the table when the log has no tracked
objects (before, the default cube sat on the table and the hand landed on it at touch spot 4), and `compare.py`'s touch
metric is now geometric (pad height from the measured joints + the user's observed contacts in
`touch_observed.json`); the Franka-force version is kept as `touch_test_force`. Per-test tables: `<test>/report.md`.

| test | flange pos RMS (mm) | flange rot RMS (deg) | arm joints RMS (deg) | hand joints RMS (deg) | checks pass |
|---|---|---|---|---|---|
| hand | 2.8 | 0.7 | 0.2 | 2.6 | 64 / 102 |
| grid | 7.9 | 4.3 | 4.2 | 0.7 | 9 / 98 |
| kin | 6.0 | 4.5 | 3.8 | 1.9 | 1 / 4 |
| touch | 6.1 | 3.7 | 4.4 | 1.2 | 6 / 17 |
| touch2 | 6.1 | 3.6 | 4.1 | 1.2 | 7 / 17 |
| threshold | 3 | 1.5 | 3 | 3 | |

Grid settled pose, sim vs robot: position 7.0 mm median / 11.8 p90, rotation 2.2 / 4.5 deg, joints 3.7 / 5.6 deg.

What fails:
- **Arm** (grid, kin, touch): the sim does not reproduce the real arm's settled errors. On the robot they depend on the
  direction of the previous move (touch: roll about x +6.6..+7.9 deg after a +y move, -3.9..-5.7 deg at the start or
  after a -y move), which swings the index pad by ~6-8 mm and explains which spots touched (1 and 4: the first of each
  row). The sim settles the pad at +1.5 mm at every spot and touches at all 6 (3-10 N); the robot touched at 2 of 6.
- **Hand ROM ends**: middle_abd / ring_abd reach only +6/-8 and +9/-3 deg on the robot vs +-26 in the sim (fingers
  blocked by their neighbours, or a ROM/calibration difference); thumb_mcp upper 83 vs 99 deg; wrist lower -49 vs -55.
- **Hand steps**: robot delay ~80 ms on most joints (sim 20-30 ms), rise 0.1-0.3 s (sim 0.06 s), no overshoot (sim
  ~2.3 deg), steady-state errors up to 1.5 deg (sim ~0).
- Hand joints over the hand test pass on RMS (2.6 deg); worst index_mcp 4.9, index_pip 3.9.

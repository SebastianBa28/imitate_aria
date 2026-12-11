# Handover: sim-to-real gap measurement (read this first)

You are picking up a task started on the station laptop on 2026-12-11. Everything you need is on branch `sim2real`
(this folder), including all robot recordings. **You do not need the robot, ROS or the station laptop** to continue:
the work from here is offline (MuJoCo + numpy, via `uv`).

## The task (the user's words, condensed)

Measure how close the MuJoCo sim is to the real station (Franka Panda + ORCA v2 hand + 2 OAK-D Pro cameras), then fix
the sim until the gaps are small. The sim will later be used to repair the dataset and fine-tune the policy, so it
must be right about what the robot can and cannot do. Matched tests run the same commands on the robot and in the sim;
a compare script reports the gaps (table + plots); then fix the sim (geometry, contact/friction, actuator models,
limits, controller gains, latency), re-run, report before/after numbers, and say honestly what is still not modelled.

Rules the user set:
- **The sim follows the station, never the other way round.** Don't change `station.yaml`, the calibration or the
  policy models. Sim-only settings go in `packages/deploy/config/sim_*.yaml` (here: `sim_s2r.yaml`).
- Never run anything on ROS domain 7 (the live robot). Never kill processes you didn't start.
- The ORCA wrist is fixed at -37 deg, as in deployment (the old sim's -65 came from an outdated prompt; ignore it).
- The user wants short, on-point answers.

## Where things are

| what | where |
|---|---|
| procedure, metrics, thresholds of every test | `README.md` (this folder) |
| test plans (10 Hz command sequences, sim-checked) | `plans/<test>.npz` + `.json` (report: grid reach, touch spots); built by `plans.py` |
| the robot's recordings, 2026-12-11 evening | `logs/dec12/` |
| ... converted logs (what you work with) | `logs/dec12/<test>_real.npz` (keys: `station/s2r_common.py` LOG_KEYS) |
| ... raw bags (mcap) | `logs/dec12/bag_<test>/` |
| ... camera snapshots | `logs/dec12/captures_<test>/<test>_<k>.npz`: `oak_color/depth/K/D`, `oak_1_...` (960x720, depth uint16 mm aligned to colour), `hand_q`, `hand_effort`, `arm_pose`, `arm_q`, `obj_xyz` |
| ... the station config each session ran | `logs/dec12/station_<test>.yaml` |
| the station's settings + Dec 11 calibration the sim is built from | `packages/deploy/config/s2r/` (copied by `sync_station.py` from the station checkout, branch `control-fp`) |
| sim-only settings | `packages/deploy/config/sim_s2r.yaml` |
| sim runner (plan or replay) -> log in the robot's format | `sim_run.py` |
| gap report | `compare.py` |
| station-side tools (ran on the robot; you don't need them unless re-recording) | `station/` (plugin `s2r_policy.PlanPlayer`, `make_config.py`, `capture.py`, `extract.py`) |
| the hand-current patch for `control-fp` (hand_node publishes motor currents in JointState.effort, mA) | `hand_current_control-fp.patch` (applied only during recordings, reverted since) |
| the sim itself | `packages/sim/sim/` (`model.py` scene, `robot.py` SimStation, `real_arm.py` fitted arm controller), kinematics `packages/common/imitate_common/` |
| the earlier arm identification (Dec 10, around home) | `packages/sim/recordings/arm_dec10/`, `packages/sim/robot_id/`, params `packages/sim/sim/real_arm_params.json` |

The station's own up-to-date docs (hardware, frames, controller, calibration) are in the station branch's CLAUDE.md:
`git show origin/control-fp:CLAUDE.md`. This branch's root CLAUDE.md is older (it predates the L bracket, the
FoundationPose tracker and the `kinematics` package rename; here the package is still `imitate_common`).

## Setup on a new machine

```bash
git clone https://github.com/SebastianBa28/imitate_aria.git && cd imitate_aria && git checkout sim2real
cd packages/deploy
export IMITATE_DEPLOY_CONFIG=config/s2r/station.yaml IMITATE_DEPLOY_OVERRIDES=config/sim_s2r.yaml
UV="uv run --no-project --with mujoco --with numpy --with pyyaml --with scipy --with imageio[ffmpeg] --with matplotlib"
$UV python ../sim/sim2real/sim_run.py replay ../sim/sim2real/logs/dec12/touch_real.npz      # -> touch_sim.npz
$UV python ../sim/sim2real/compare.py ../sim/sim2real/logs/dec12/touch_real.npz ../sim/sim2real/logs/dec12/touch_sim.npz
```
(uv only; no pixi/ROS needed. To re-read a bag without ROS: `uv run --with rosbags ...`; the converted logs already
hold everything the bags have.) Pipeline self-test done on the station: a sim run fed back as if it were the robot
replays within 1.4 mm / 0.8 deg and every check passes, so the tools add no gap of their own.

## What was recorded (2026-12-11, ~20:25-21:10, all four complete)

| test | plan | what the robot did | data |
|---|---|---|---|
| `hand` | 4210 ticks, 7.0 min | arm still at home; each hand joint to both ROM ends (snapshot at each), steps of 15/7.5 deg, chirps 0.2-3 Hz on 5 joints, open/fist at 1.0/0.5/0.2 s, rest postures | complete, currents, 38 snapshots |
| `grid` | 8067 ticks, 13.4 min | palm at 90 poses (positions x 5 orientations), 2.5 s hold each | complete, currents |
| `kin` | 895 ticks, 1.5 min | 4 arm poses x 3 hand postures, held | complete, 12 snapshots |
| `touch` | 1870 ticks, 3.1 min | index fingertip pad lowered at 3 mm/s to 4 mm below the calibrated table plane at 6 spots, 2 s press | complete, 6 snapshots |

Rates: arm pose ~29-30 Hz, arm joints ~30 Hz, hand 100 Hz, no gap > 37 ms; commands 10 Hz.

**Missing in these four bags: `/paco/franka_robot_state_broadcaster/robot_state`** (FrankaState: external wrench,
robot mode). The NUC does publish it, but rosbag2 could not resolve the type: the locally built `franka_msgs`
(`packages/deploy/ros_msgs/install`) is not on the pixi env's AMENT_PREFIX_PATH, and colcon's setup script does not
add it there. Fixed 2026-12-11 with `station/franka_env.sh` (sourced before `ros2 bag record` and `extract.py`;
checked on a test domain: 30 Hz recorded). For these four logs: detect contact from the arm stopping short of its
command, the finger deflection and the motor currents. **A repeat of `touch` with the force (`bag_touch2` ->
`logs/dec12/touch2_real.npz`) may have been recorded after the handover was written: use it if it is there.**

## Findings from the health check (the starting point of the gap analysis)

1. **Touch: the Dec 11 calibrated table plane is wrong by up to ~1 cm.** At the 2 s press, from the measured joints
   (arm + hand) and the sim's kinematics, the lowest point of the index pad relative to the calibrated plane:

   | spot | x, y (m) | pad vs calibrated table | observed by the user |
   |---|---|---|---|
   | 1 | 0.38, -0.12 | -2.6 mm | touched |
   | 2 | 0.38, +0.10 | +5.9 mm | ~1 cm gap |
   | 3 | 0.46, -0.02 | +1.2 mm | ~1 cm gap |
   | 4 | 0.54, -0.14 | -3.5 mm | touched |
   | 5 | 0.54, +0.10 | +4.6 mm | ~1 cm gap |
   | 6 | 0.46, +0.20 | +3.8 mm | ~1 cm gap |

   So the real table is lower than the calibrated plane by ~5-10 mm at y >= 0 and less at y ~ -0.13: a tilt about the
   x axis (+ an offset), consistent with the hand-eye calibration's rotation error (median 1.65 deg; residuals 8.2 mm
   median, 12.9 max, in `config/s2r/world_base_calib.json`). The touch snapshots' depth images (fingertip above the
   table) can measure the gaps at spots 2, 3, 5, 6; the contact spots give upper bounds. Fit the sim's table plane
   (`sim_s2r.yaml` sim.table) from these; don't edit the calibration files. The user also noted: the robot base stands
   on a 1.5 cm plate (only the base; table, cube, tray are not on it). The calibration measures the table relative to
   the robot base directly, so this only changes the drawn pedestal in the sim (`model.py`: pedestal), not geometry.
2. **The real arm settles far from its command (friction).** Holding still at home: 5-12 mm / 3-7 deg off, depending
   on where it came from (hysteresis). Over the grid: median 11.9 mm, p90 15.3, max 18.7 mm; rotation median 7.4 deg,
   max 11.6 deg after 2.5 s, still shrinking slowly (pose 40: 17.3 -> 15.2 mm over the hold). In the touch presses
   the flange stayed 2.7-4.1 mm above the command in z at every spot (contact or not). The Dec 10 fit
   (`real_arm.py`, Coulomb friction per joint + MPC reference model; 2.5 mm on an unseen run around home) has to be
   checked/refit on `grid` (the whole workspace): this is the biggest arm effect.
3. **Hand currents at rest are large** (wrist ~-640 mA holding the hand, fingers 100-500 mA in neutral; 6.5 mA
   resolution, limit 900 mA): read contact/grasp as a change from the same posture's rest current (`hand` test
   `rest` segments give the baselines).
4. hand_node at startup: "Motors did not settle within 5 s (still short of goal: [1, 6, 7])" (motor ids): some joints
   stop short of neutral; the `hand` ROM/step data will show which joints stop short of commands.

## What's next (in this order)

1. Replay all four logs in the sim (`sim_run.py replay`), run `compare.py`, write the "before" table.
2. `hand`: fit the hand servo model per joint group (kp, damping, force limit, delay, deadband/stop-short) in
   `sim_s2r.yaml` (`model.py` reads `sim.hand`... add what is missing as sim-only keys); check ROM ends and joint
   signs (the URDF signs vs orca_core were never verified: use the ROM-end snapshots, see 4.).
3. `grid` (+ `hand`, `kin`, `touch` arm parts): refit the arm controller (`packages/sim/robot_id/fit_dynamics.py`
   style) on the grid data, keep the Dec 10 run as a check; report settled-error gaps.
4. `kin`: draw the robot model (meshes in `packages/sim/sim/assets/meshes`, bracket/adapter) into both cameras with
   the Dec 11 calibration at the measured joints; compare to depth + silhouette; fit one rigid offset per pose (takes
   out the hand-eye error) -> fingertip/link residuals; same on the `hand` ROM-end snapshots for the joint signs.
5. `touch`: fit the table plane; then the contact (pad stiffness, finger compliance) from the two contact spots.
6. Fix the sim's grasping (cube not lifted without `sim.sticky_grasp`), then build the `grasp` plans (cube-relative;
   `s2r_policy.PlanPlayer` already supports `cube_rel` rows and re-reads the cube per trial) for a later session; and
   the perception session (README) was not recorded yet.
7. Report before/after per test, and what is still not modelled.

## Things that bit us (save time)

- The station's GUI needs the pixi `pose` (or `station`) env; `hw` has no pyqtgraph.
- `ros2 topic pub --once` can exit before discovery: use `-w 1`.
- `pgrep -f`/`pkill -f` patterns match the calling shell's own command line.
- The sim branch changed `imitate_common/hand.py` wrist ROM to the station's (-56.5..37, neutral -37): old sim
  experiments asking for -65 are clamped now, as on the real hand.
- In plans, heights near the table are for the fingertip *pad's lowest vertex*, not the `*_tip` site (2 mm inside the
  pad in the touch posture); the sim arm (friction) lags ~8 mm on slow moves near the table, so plans keep 3 cm
  clearance outside intended contact.
- Object meshes (FoundationPose): origin at the bottom face centre; cube 57.5 mm, tray 295 x 195 x 75 mm (4 mm walls).
  Masses unknown (no scale): cube 90 g, tray 250 g assumed.

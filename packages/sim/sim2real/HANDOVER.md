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

## What was recorded (2026-12-11 evening, all five runs complete)

| test | plan | what the robot did | data |
|---|---|---|---|
| `hand` | 4210 ticks, 7.0 min | arm still at home; each hand joint to both ROM ends (snapshot at each), steps of 15/7.5 deg, chirps 0.2-3 Hz on 5 joints, open/fist at 1.0/0.5/0.2 s, rest postures | complete, currents, 38 snapshots |
| `grid` | 8067 ticks, 13.4 min | palm at 90 poses (positions x 5 orientations), 2.5 s hold each | complete, currents |
| `kin` | 895 ticks, 1.5 min | 4 arm poses x 3 hand postures, held | complete, 12 snapshots |
| `touch` | 1870 ticks, 3.1 min | index fingertip pad lowered at 3 mm/s to 4 mm below the calibrated table plane at 6 spots, 2 s press | complete, 6 snapshots |
| `touch2` | same plan as `touch` | repeat of `touch` with the Franka state recorded (`bag_touch2` -> `touch2_real.npz`, test name `touch` inside) | complete, currents, FrankaState 29 Hz (robot_mode 2 = move throughout), no snapshots |

Rates: arm pose ~29-30 Hz, arm joints ~30 Hz, hand 100 Hz, no gap > 37 ms; commands 10 Hz.


**The Franka state** (`/paco/franka_robot_state_broadcaster/robot_state`: external wrench `o_f_ext_hat_k`, robot
mode) is missing in the first four bags: rosbag2 could not resolve the locally built `franka_msgs`
(`packages/deploy/ros_msgs/install` is not on the pixi env's AMENT_PREFIX_PATH; colcon's own setup script does not
add it). Fixed with `station/franka_env.sh` (sourced before `ros2 bag record` and `extract.py`); `touch2` has it.

## Findings from the data (the starting point of the gap analysis)

1. **Touch: the Dec 11 calibrated table plane is wrong by up to ~1 cm; the measurement repeats to ~1 mm.** At the 2 s
   press, the lowest point of the index pad relative to the calibrated plane, from the measured joints (arm + hand)
   and the sim's kinematics:

   | spot | x, y (m) | `touch` | `touch2` | user saw |
   |---|---|---|---|---|
   | 1 | 0.38, -0.12 | -2.6 mm | -2.6 mm | touched |
   | 2 | 0.38, +0.10 | +5.9 mm | +4.9 mm | ~1 cm gap |
   | 3 | 0.46, -0.02 | +1.2 mm | -0.0 mm | ~1 cm gap |
   | 4 | 0.54, -0.14 | -3.5 mm | -3.6 mm | touched |
   | 5 | 0.54, +0.10 | +4.6 mm | +4.2 mm | ~1 cm gap |
   | 6 | 0.46, +0.20 | +3.8 mm | +3.7 mm | ~1 cm gap |

   Where the pad (by the model) is at or above the calibrated plane, the user saw a ~1 cm gap: the real table there is
   ~1 cm below the pad, i.e. ~0.5-1.4 cm below the calibrated plane; where the model puts the pad 2.6-3.6 mm into the
   plane it touched (real table within ~0-4 mm of the plane). A tilt about the base x axis (lower towards +y) plus an
   offset, consistent with the hand-eye's rotation error (median 1.65 deg; residuals 8.2 mm median, 12.9 max). The
   touch snapshots (`captures_touch`, at each press) show the fingertip and the table in both depth images: measure the
   gaps at spots 2, 3, 5, 6 there (pad vs table plane fitted to the depth around it, in the camera frame: independent
   of the hand-eye). The robot base stands on a 1.5 cm plate (user): the calibration measures the table relative to the
   base directly, so this only moves the drawn pedestal in the sim, not the table.
   **This error is in the station's calibration, so it also affects deployment** (FoundationPose object points are
   put in the robot frame through the same T_base_world): tell the user; recalibrating the hand-eye is their call. The
   sim must follow the station as it is, so the sim gets the *real* table (fitted), and the station keeps its file.
2. **The Franka force estimate is useless for light contact.** In `touch2` it changes by -1.4 to -2.5 N in z between
   hovering 5 cm up and pressing, at *every* spot, also where the finger never touched: a pose-dependent bias of the
   estimate, larger than the contact force. Contact in these presses was light (the arm stopped 3-4 mm short of its
   command; no measurable finger deflection: index mcp/pip 15.0/13.6 deg measured for 15/15 commanded at every spot).
   Use the Franka state for robot mode / reflexes; read contact from geometry, finger deflection and currents.
3. **The real arm settles far from its command (friction).** Holding still at home: 5-12 mm / 3-7 deg off, depending
   on where it came from (hysteresis). Over the grid: median 11.9 mm, p90 15.3, max 18.7 mm; rotation median 7.4 deg,
   max 11.6 deg after 2.5 s, still shrinking slowly (pose 40: 17.3 -> 15.2 mm over the hold). In the touch presses the
   flange stayed 2.7-4.1 mm above the command in z. The Dec 10 fit (`sim/real_arm.py`: delay + MPC reference model +
   Cartesian spring-damper + Coulomb friction per joint; 2.5 mm RMS on an unseen run around home) must be refit on
   `grid` (+ the arm parts of the other logs): this is the biggest arm effect.
4. **Hand currents at rest are large** (wrist ~-640 mA holding the hand, fingers 100-500 mA in neutral; 6.5 mA
   resolution, limit 900 mA): contact/grasp = change from the same posture's rest current (`hand` test `rest`
   segments: neutral, open, fist).
5. hand_node at startup: "Motors did not settle within 5 s (still short of goal: [1, 6, 7])" (motor ids): some joints
   stop short of their targets; the `hand` ROM/step data shows which and by how much.

## Apply the findings in the sim (offline, in this order)

Everything sim-side goes in `packages/deploy/config/sim_s2r.yaml` (new keys read by `sim/model.py` / `sim/robot.py`
/ `sim/real_arm.py`) or new parameter files next to them; never in `config/s2r/` (the station's copy) or `station.yaml`.
After each step: `sim_run.py replay` the affected logs, `compare.py`, keep the report (before/after table per test in
`logs/dec12/reports/`).

0. **Baseline.** Replay all five logs with the current sim, run `compare.py`, save the reports as "before". Note
   `compare.py`'s touch metric uses `o_f_ext` (finding 2: useless): change it to the geometric one (pad height at
   contact onset = where the arm stops following the command / the finger deflects), and add the kin analysis (5.).
1. **Table plane** (touch + touch2 + `captures_touch` depth): fit a plane (height + tilt about x and y) to: pad heights
   at the contact spots (1, 4: table at or slightly above the pad's lowest point), and the gaps measured in the depth
   images at 2, 3, 5, 6. Add `sim.table: {plane: [a, b, c]}` (z = a + b x + c y, base frame) to `model.py` (it takes
   precedence over `tilt_from_calibration`) and set it in `sim_s2r.yaml`. Also `plans.table_z` uses the sim's table, so
   later plans (grasp) automatically use the fitted table. Check: replayed touch logs touch at 1, 4 and not at 2, 3,
   5, 6, as on the robot. Draw the 1.5 cm base plate under the robot (cosmetic).
2. **Hand servos** (`hand`): per joint (or per group: wrist, thumb, abduction, flexion) fit kp, kv/damping, force limit,
   a command delay and any stop-short (deadband / static friction: the real joints stop short, e.g. index 15/15 deg
   commanded -> 15.0/13.6 measured) so that ROM ends, steps (delay, rise, overshoot, steady-state) and the chirps match;
   gravity on the wrist (it carries the hand: -640 mA at rest). Fit a mA <-> N m scale per joint from the rest
   currents and the sim's actuator forces (the same postures). Today `model.py` has one `hand` block (kp 1.5, kv 0.03,
   force 1 N m, wrist kp 30 / force 6): make it per joint from `sim_s2r.yaml`.
3. **Arm controller** (`grid`, plus hand/kin/touch arm data; check on `recordings/arm_dec10`): refit `real_arm_params`
   with `robot_id/fit_dynamics.py` (adapt it to these logs: same replay, more poses) so the settled errors and their
   hysteresis (finding 3) match. Store as a new params file (e.g. `sim/real_arm_params_dec12.json`) selected from
   `sim_s2r.yaml`; keep the Dec 10 one. Report settled-error gaps per grid pose, joint gaps (the controller's
   redundancy choice), and the tracking during moves.
4. **Joint signs / zeros of the ORCA** (`captures_hand`: a snapshot at both ends of every joint's range): project the
   sim's hand at the measured joints into both cameras (Dec 11 K + `T_base_world @ T_world_cam`, colour 960x720) and
   compare with the real images/depth: each joint must move its finger the same way (URDF signs vs orca_core were never
   verified). A wrong sign or zero is a fix in `imitate_common` (kinematics) and must be reported to the user (the
   station's kinematics package on `control-fp` would have the same error).
5. **Kinematics** (`captures_kin`, 12 poses): render the robot (meshes incl. bracket/adapter) at the measured joints into
   both depth images, ICP one rigid offset per pose (absorbs the hand-eye error), then per-fingertip / per-link residuals
   (pass: <= 5 mm median, <= 10 mm p90). The fitted offsets across poses also tell whether the hand-eye error is a
   fixed transform (then: the sim's cameras and table are corrected with it).
6. **Contact** (touch contact spots + later grasp): pad/finger friction and softness (`solref`/`solimp`, condim) for
   the hand capsules; then the cube grasp (next section).
7. Report: before/after per test, what is still not modelled, size of the remaining gaps.

## Before session 5 (grasping + perception at the station)

Session 5 = `grasp` (cube from 3 approach yaws x 2 heights x 3 grasps: pinch, power, the station's `policy.grasp`
open/closed postures; lift 10 cm, hold 3 s, set down, release; 2 repeats) + the perception layouts (README). To prepare,
offline:

1. Steps 1 (table), 2 (hand) and 6 (contact) above: the grasp plans' heights and the hand closure depend on them.
2. **Make the sim grasp physically** without `sticky_grasp`: the cube must be lifted by friction (MuJoCo: `condim` 4-6,
   elliptic cones / `impratio`, `noslip_iterations`, finger capsule friction, servo force limits from step 2). Check it
   lifts with the cube at 80 and 100 g (mass unknown) and both results agree; else ask the user to weigh it.
3. **Build `grasp` in `plans.py`**: rows with `cube_rel = True` (the arm targets are given for the cube at
   `cube_nominal` = (x, y, yaw) and `PlanPlayer` moves each trial's targets with the cube FoundationPose reports at the
   trial's start; `cube_tol` = how far the cube may be from the mark, e.g. 3 cm / 15 deg). Each trial: from home to
   10 cm above the cube (open), down at 2-3 cm/s to the grasp height, 1 s hold (rest-current baseline), close over
   1.5 s, hold 1 s, lift 10 cm at 3 cm/s, hold 3 s (snapshot), set down, open, up, home. Validate in the sim for every
   cube pose in the tolerance box (corners + yaw ends): joint margins, no unintended contact (allow hand-cube and
   hand-table only during the grasp segments: extend `check_run`'s `allow_touch` to name bodies), table clearance
   outside the grasp, and that the sim lifts the cube. Put `cube_nominal` where the user can mark it on the table
   (front-middle, reachable from all 3 yaws), and write the mark's coordinates in the README.
4. **Station procedure for session 5** (add it to the README next to the other sessions): the hand-current patch;
   station `pixi run --as-is -e pose real` with the grasp config (`make_config.py grasp` sets `vision.enabled: true`:
   the FoundationPose tracker starts, needs the `pose` env); **Track objects** in the GUI before Start (PlanPlayer
   refuses Start without a tracked cube, or with the cube off the mark); the bag with `franka_env.sh` and the topics
   incl. `/tracker/object_points /tracker/metrics`; `capture.py` for the snapshots; `extract.py` (also with
   `franka_env.sh`) gives cube/tray poses per tracker message (Kabsch on the slots). Between trials the user puts the
   cube back on the mark only if it fell off (the plan re-reads it).
5. Dry-run the whole session-5 chain on a test domain (as on Dec 11, with `tools/fake_station.py` + a fake arm that
   follows its commands; the fake tracker's cube must be on the mark).
6. Perception: nothing to build; the README procedure is ready. The analysis (tracker pose vs the sim's rendering of
   the same layout, depth residual on the table) needs the table fit (1.) first.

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

## Progress 2026-12-12 (offline, sim side)

Reports: `logs/dec12/reports/{before,after_arm,after_hand}/SUMMARY.md` (before/after tables, what is still not
modelled). Sim replay logs (`*_sim.npz`) are not committed: regenerate with `sim_run.py replay`.

- Fixes in the tools: `sim_run.py replay` clears the table when the log has no tracked objects (the default cube sat
  where touch spot 4 pressed); `compare.py`'s touch metric is geometric (pad height from the measured joints +
  `touch_observed.json`), the Franka-force version kept as `touch_test_force`.
- **Table** (`touch_depth.py`): the touch pattern (spots 1, 4 touch; 2, 3, 5, 6 miss) is the arm, not a tilted table.
  The real arm ends up rolled +-6 deg about x depending on the previous sideways move (friction hysteresis), which
  moves the index pad +-4.5 mm. Real gaps from the depth snapshots, anchored on the touched spots: 0, 8.4, 3.6, 0, 8.6,
  8.9 mm; the table is a flat 3.5 mm below the calibrated plane (rms 0.9 mm) -> `sim.table.offset_m: -0.0035`.
  Through the cameras the model's pad sits ~9.4 mm below the real one (hand-eye or hand-model chain): not resolved.
- **Arm** (`fit_arm.py` -> `sim/real_arm_params_dec12.json`, selected by `sim.arm_params`; Dec 10 file kept): refit on
  the grid's even windows + touch run 1, new constant flange torque term. Grid settled gap 7.0 -> 4.4 mm median,
  rotation 2.2 -> 0.8 deg; touch contact agrees at 5/6 spots (was 2/6). Open: the constant part of the real arm's
  error (touch: x -8..-11 mm, z +2.5..+5 at every spot, independent of direction) is only partly captured; suspected
  payload (EE load) configuration on the controller. Holding at home got worse (2.8 -> 4.8 mm).
- **Hand** (`fit_hand.py`, `hand_rom_measured.json`): `sim.hand.delay_s` 0.05, per-joint `sim.hand.joints` kp/kv,
  `sim.hand.stops_deg` for the 5 joints blocked at the current limit (middle/ring abd, thumb_mcp, wrist lower,
  ring_mcp lower). Hand test 64 -> 90 / 102 checks. Open: in a fist the index is blocked by the thumb (mcp 64 vs 90)
  and the sim has no contacts inside the hand.
- Next: steps 4 (joint signs), 5 (kin camera check; also separates the hand-eye vs hand-model part of the 9 mm), 6
  (contact, finger collision shapes, grasp).

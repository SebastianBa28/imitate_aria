# Sim-to-real tests: what the real station does vs what the sim does

**Status 2026-12-11: `hand`, `grid`, `kin`, `touch` recorded on the robot (`logs/dec12/`); next steps, findings and
setup for a new machine in [HANDOVER.md](HANDOVER.md).**

Branch `sim2real` (from `sim/fp-tips-policy`), worktree `~/imitate_aria_rec`. The sim follows the station, never the
other way round: `sync_station.py` copies the station's `station.yaml` and its Dec 11 calibration from the station
checkout (`~/imitate_aria`, branch `control-fp`) into `packages/deploy/config/s2r/`, and the sim is built from that
(`config/sim_s2r.yaml` holds only the sim's own settings).

Every test is a **plan**: a fixed command sequence at 10 Hz (flange pose + 17 hand joints), built by `plans.py`, run
in the sim first and only written if the sim run is safe. On the robot the same plan is played by the station's own
policy_node (`station/s2r_policy.py:PlanPlayer`), so Preview, the ROM clamp, the workspace clip, the stale-data fault
and Stop all work as usual. The robot's bag becomes a log (`station/extract.py`); the sim then replays exactly the
commands the robot got, from the robot's measured start (`sim_run.py replay`); `compare.py` writes the gap report.

| test | what | robot time | snapshots | status |
|---|---|---|---|---|
| `hand` | arm still at home; every hand joint to both ends of its range, step responses, sine sweeps, close/open at 3 speeds, rest postures (current baseline) | 7.0 min | 38 | ready |
| `grid` | the palm at 90 poses (4 x 4 positions x 2 heights x 5 orientations, the ones the sim reaches with >= 10 deg joint margin and >= 4 cm table clearance), 2.5 s hold at each | 13.4 min | 0 | ready |
| `kin` | 4 arm poses x 3 hand postures held still in view of both cameras | 1.5 min | 12 | ready |
| `touch` | index fingertip lowered at 3 mm/s onto the bare table at 6 spots, to 4 mm below the calibrated plane, 2 s press | 3.1 min | 6 | ready |
| perception | cube + tray in ~6 layouts, tracker on, no robot motion (manual snapshots) | ~10 min | ~6-12 | ready (capture only) |
| `grasp` | cube from 3 approach yaws x 2 heights x 3 grasps, lift 10 cm, hold 3 s | ~15 min | yes | after the sim's grasp physics is fixed (next step) |

## At the station: what to run, in order

Everything stays on the station laptop: the recordings go into `~/imitate_aria_rec/packages/sim/sim2real/logs/`, where
I read them. Nothing on `control-fp` is committed or changed for good: the only code change (the hand's motor
currents) is applied before the sessions and taken out after.

### Once, before the first session

```bash
export S2R=~/imitate_aria_rec/packages/sim/sim2real
export REC=$S2R/logs/dec12                  # one folder per day: dec12, dec13, ...
mkdir -p $REC
cd ~/imitate_aria
git apply $S2R/hand_current_control-fp.patch     # hand_node publishes the motor currents (effort, mA)
```

Then start the Franka as always (Desk: brakes + FCI; NUC controller).

### Each test session (`T` = `hand`, then `grid`, `kin`, `touch`)

Set `S2R` and `REC` (above) in every terminal, and `T` for the session (e.g. `export T=hand`).

**Terminal 1: the station, with the test's config** (from `~/imitate_aria/packages/deploy`):
```bash
pixi run --as-is -e hw python $S2R/station/make_config.py $T $REC/station_$T.yaml
IMITATE_DEPLOY_CONFIG=$REC/station_$T.yaml PYTHONPATH=$S2R/station pixi run --as-is -e pose real   # pose: has the GUI (hw does not)
```
policy_node's log must say **`policy s2r_policy:PlanPlayer at 10 Hz, idle`**. If it names another policy, or fails to
import `s2r_policy`, stop: the config or `PYTHONPATH` didn't get through. (`make_config.py` refuses if today's
station.yaml has another home, mount or workspace than the plans were built for: tell me, I rebuild them.)

**Terminal 2: the recording** (from `~/imitate_aria/packages/deploy`):
```bash
ROS_DOMAIN_ID=7 pixi run --as-is -e pose bash -c "source $S2R/station/franka_env.sh && ros2 bag record -s mcap -o $REC/bag_$T \
  /right/arm/end_effector_pose_cmd /right/arm/end_effector_pose /paco/joint_states \
  /paco/franka_robot_state_broadcaster/robot_state /right/hand/command /right/hand/joint_states \
  /policy/state /policy/command /policy/metrics /tracker/object_points /tracker/metrics"
```
`franka_env.sh` makes the locally built `franka_msgs` visible to rosbag2: without it the Franka state (external
force, robot mode) is silently dropped ("unknown type"), as in the first four Dec 11 bags.

**Terminal 3: the camera snapshots** (`hand`, `kin`, `touch`; not needed for `grid`):
```bash
IMITATE_DEPLOY_CONFIG=$REC/station_$T.yaml ROS_DOMAIN_ID=7 pixi run --as-is -e hw python $S2R/station/capture.py $REC/captures_$T
```

**In the GUI:**
1. **Home**, wait until idle.
2. **Preview** ~10 s: the arm and hand must NOT move (the GUI shows the targets). **Stop**.
3. **Home**, then **Start**. The plan runs (`policy.progress` 0 → 1; terminal 3 prints `saved <T>_<k>`), then holds
   still (`policy.done` = 1). **Stop**.
4. Ctrl-C in terminals 2 and 3, then convert the bag:
   ```bash
   pixi run --as-is -e pose bash -c "source $S2R/station/franka_env.sh && python $S2R/station/extract.py $REC/bag_$T $T"
   ```
   -> `$REC/<T>_real.npz` (named after the bag folder: a repeat recorded as `bag_touch2` gives `touch2_real.npz`;
   pass the plan's test name, e.g. `touch`, as the second argument).
   It prints the run's length, whether the plan finished, and whether currents and the Franka state were recorded.

Start is refused (message in the GUI / Events) when the arm is more than 3 cm / 10 deg from `arm.home`: press Home.
If the arm stops (Franka reflex), note the time, recover as usual, keep the bag, and write it in `$REC/notes.md`.

**What to expect, and what to clear:**
- `hand`: the arm stays at home; the fingers go to their full range one joint at a time, then the wrist sweeps -55 to
  +36 deg (the whole hand turns: keep ~25 cm around the hand clear). The fingers may touch each other at the ends of
  the abduction ranges, as during calibration.
- `grid`: the arm moves the hand around the table at <= 5 cm/s, between 4 cm (fingertips) and ~35 cm above it,
  x 0.28-0.58 m, y -0.25..+0.20 m, turning up to 30 deg. **Table empty.** Hand on the E-stop.
- `kin`: four poses over the middle of the table, three hand postures each. **Table empty.**
- `touch`: **table empty, nothing on the board where the finger lands.** The index finger points down and is lowered
  very slowly (3 mm/s) until 4 mm "into" the table, i.e. it presses lightly (the sim predicts ~10 N) for 2 s, then
  rises. 6 spots. If the table is much higher than calibrated the press gets harder: watch the first spot, E-stop if
  the finger bends visibly.

### Perception session (no plan, robot still)

Station as you run it for deployment (`pixi run --as-is -e pose real-fp`), tracker on. Then:
```bash
ROS_DOMAIN_ID=7 pixi run --as-is -e hw python $S2R/station/capture.py $REC/captures_perception --manual
```
For each layout: place the cube and the tray, **Track objects**, wait until the tracker says tracking, type a short note
(e.g. `cube front-left, tray right`) and Enter. ~6 layouts across the table, cube in different orientations; then 2-3
with the hand held over the cube (Home pose is fine). Also record a bag of `/tracker/object_points /tracker/metrics`
during it (terminal 2 with `-o $REC/bag_perception` and only those topics).

### After the last session

```bash
cd ~/imitate_aria && git apply -R $S2R/hand_current_control-fp.patch    # control-fp back as it was
git status                                                                # only your friend's changes again
```
and tell me the folder (`$REC`). I take it from there.

## Sim side (what I run with the logs)

```bash
cd ~/imitate_aria_rec/packages/deploy
S2R_ENV="IMITATE_DEPLOY_CONFIG=config/s2r/station.yaml IMITATE_DEPLOY_OVERRIDES=config/sim_s2r.yaml"
UV="uv run --no-project --with mujoco --with numpy --with pyyaml --with scipy --with imageio[ffmpeg] --with matplotlib"
env $S2R_ENV $UV python ../sim/sim2real/sync_station.py               # after the station's config/calibration change
env $S2R_ENV $UV python ../sim/sim2real/plans.py hand grid kin touch   # rebuild + sim-check the plans
env $S2R_ENV $UV python ../sim/sim2real/sim_run.py plan ../sim/sim2real/plans/touch.npz --video touch.mp4   # preview
env $S2R_ENV $UV python ../sim/sim2real/sim_run.py replay $REC/touch_real.npz        # -> $REC/touch_sim.npz
$UV python ../sim/sim2real/compare.py $REC/touch_real.npz $REC/touch_sim.npz       # -> $REC/report_touch_real/
```

## Metrics and pass thresholds (gap = |sim - robot| on the same commands)

| test | metric | pass |
|---|---|---|
| all | flange position / rotation over the run (RMS) | <= 3 mm / 1.5 deg |
| all | arm joints (RMS) | <= 3 deg |
| all | hand joints (RMS, per joint listed) | <= 3 deg |
| hand | angle reached at each ROM end (the real hand may stop short: tendons, the stops) | <= 3 deg |
| hand | joint signs: the fingertip moves the same way in the camera as in the sim (`kin` analysis on the ROM snapshots) | all 17 |
| hand | step: delay / rise time / overshoot / steady-state error | 20 ms / 20 % / 3 deg / 2 deg |
| hand | rest currents per posture (robot only: the sim's servos are in N m; the scale is fitted) | reported |
| grid | settled pose error vs command, robot vs sim (median / p90) | <= 3 mm and 1.5 deg / <= 6 mm |
| grid | joints at each settled pose (the controller's redundancy choice) | <= 3 deg RMS |
| grid | reflexes / joint-limit stops | same poses in both (expected: none) |
| kin | fingertips and links: the robot model drawn into both cameras at the measured joints vs the real depth and silhouette, after one rigid fit per pose (takes out the 8 mm hand-eye error) | <= 5 mm median, <= 10 mm p90 per fingertip |
| touch | where contact starts (command height of the pad above the calibrated table) | <= 3 mm |
| touch | press force (Franka estimate vs sim) | reported, fitted |
| perception | cube pose: tracker vs the sim's rendering of the same layout, depth residual on the table | <= 5 mm / 5 deg; <= 3 mm |

## Known limits (so far)

- The arm controller in the sim is the fit to the Dec 10 recording (`sim/real_arm.py`, 2.5 mm / 1.1 deg on an unseen
  run around home); the grid run tests it over the workspace.
- The hand servos (`sim/model.py` `hand`: kp 1.5, force 1 N m) are guesses: `hand` is what fits them.
- Grasping in the sim does not lift the cube yet without the sticky grasp: fixing that comes before the grasp session.
- The sim's table is the calibrated board plane (tilted 0.57 deg); the hand-eye calibration's own error is ~8 mm
  median, which limits every absolute (camera vs robot) comparison.
- Object masses are estimates (cube 90 g, tray 250 g); the grasp tests run the sim at 80 and 100 g to see if it matters.

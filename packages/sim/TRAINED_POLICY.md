# Trained policies in the simulation

Running our two trained models (our VN-transformer and AINA's network) in the MuJoCo simulation of the station, with
perfect object tracking: first through the same ROS nodes, safety filter and controller as the real robot, then on
a floating ORCA hand with no arm at all. Branch `simulation`, state of 2026-12-04.

- **Part 1, User guide**: how to run every test, what we did, what we found, what changed.
- **Part 2, Agent guide**: the context a coding agent needs to continue (give it this file).

**Bottom line so far:** the policies move in roughly the right direction (down toward the cube, then toward the
tray) but are not precise enough to pick the cube, even on a floating hand that is always exactly where they ask.
How the plans are played (anchoring, cross-fade, slowdown) makes the motion smooth but does not change that. The
problem is the models; the next step is retraining (see "What we think should change in training").

The rest of the simulation (MuJoCo model, slider teleop, collision model, ROS sim) is in [README.md](README.md).

---

# Part 1: User guide

## One-time setup

```bash
cd packages/deploy
pixi install -e sim-policy        # ROS 2 Jazzy + MuJoCo + CUDA torch (a few GB, once)
```

The checkpoints are **not in git** (`*.pt` is gitignored). Copy them from whoever trained them into
`packages/policy/policies/`:

| File | What it is |
|---|---|
| `policy_best.pt`, `policy_ep0.pt` ... `policy_ep1900.pt` (every 100 epochs), `last.pt` | Ours (`train.py` on branch `imitation_learning_force`, Dec 1, robot frame, not normalised). `last.pt` = end of training (epoch 1950, with the optimizer state); `best` was saved around epoch 900-1000 |
| `aina_best.pt`, `aina_ep0.pt` ... `aina_ep1900.pt`, `aina_last.pt` | AINA (`aina_fit.py`, same branch, robot frame, mean/std inside); `best` ~ epoch 1900 |

Do **not** use `packages/policy/policies/aina vs our/` (the Nov 30 models, Aria frame). No need to merge
`imitation_learning_force`: the network code is ported (`packages/deploy/deploy/policies/models/`).

All commands below run from `packages/deploy` unless said otherwise. Tests (no ROS, no GPU):

```bash
pixi run -e sim-policy pytest -q tests ../common/tests       # 93 passed on 2026-12-04
```

## The three ways to run a policy

| Command | What moves the hand | Use it to see |
|---|---|---|
| `pixi run -e sim-policy sim-ours` / `sim-aina` | The full robot: Franka + ORCA, through policy_node, the safety filter and the sim's arm controller, over ROS (domain 42) | What would happen on the real robot |
| `pixi run -e sim-policy hand` | A **floating ORCA hand**, no Franka: placed exactly where the policy's palm asks every tick; fingers are physical joints; cube and tray physical | Whether the policy works with perfect arm tracking |
| `pixi run -e sim-policy ghost` | 8 keypoint balls, always exactly where the policy asked, nothing physical | What the policy *wants*, independent of any hand |

### 1. Full robot sim (`sim-ours`, `sim-aina`)

```bash
pixi run -e sim-policy sim-ours
pixi run -e sim-policy sim-ours chunk:=anchor grasp:=true checkpoint:=ep100
```

Launch options (combinable):

| Option | Effect |
|---|---|
| `chunk:=anchor` / `crossfade` / `long` | How plans are played (see "Chunk settings"); default: `config/sim_ours.yaml`'s (cross-fade) |
| `grasp:=true` | **Scripted grasp**: the policy moves the palm only, the fingers close when the cube is between them and open over the tray, and the model is shown its fingers obeying; a closed hand holds the cube (sticky grasp) |
| `checkpoint:=ep100` | Another checkpoint: `ep0` ... `ep1900`, `best`, `last`, or a path |
| `viewer:=false`, `controls:=false`, `station:=false` | No MuJoCo window / setup window / dashboard |

Wait 10-20 s (model load + GPU warm-up). The **"Sim setup" window**:

- **Map** (top view, robot at the bottom, forward = up): drag the cube / tray (they move at once), mouse wheel turns
  one; drag the blue **palm start** marker. Sliders for everything.
- **Move arm**: the arm to the palm start pose (a natural posture, or "cannot be reached"). **Default arm**: palm at
  (0.50, 0, 0.30), fingertips 20 deg down.
- **Chunk settings**: four sliders + preset buttons (see below), sent to the policy at **Run policy**.
- **Run policy** (= Reset, chunk settings, Live, Start), **Stop**. To try other settings: Stop, change, Run.
- Status line: policy state, steps, the chunk settings in use, the scripted grasp (`grasp mode: reach / grasp /
  release`, distance of the grasp point to the cube, how closed the hand is), the arm posture, contacts.

The dashboard (http://127.0.0.1:8001, open it yourself) has the same Live/Start/Stop and the metrics charts.
Without any window, from a second terminal:

```bash
ROS_DOMAIN_ID=42 pixi run -e sim-policy ros2 topic pub --once /policy/command std_msgs/msg/String "{data: live}"
ROS_DOMAIN_ID=42 pixi run -e sim-policy ros2 topic pub --once /policy/command std_msgs/msg/String "{data: start}"
ROS_DOMAIN_ID=42 pixi run -e sim-policy ros2 topic pub --once /policy/chunk std_msgs/msg/String '{data: "{\"execute_steps\": 10}"}'
```

### 2. Floating hand (`hand`)

```bash
pixi run -e sim-policy hand
pixi run -e sim-policy hand --model aina --grasp --chunk anchor --checkpoint ep200 --run
pixi run -e sim-policy hand --steps 10 --anchor 5 --crossfade 3 --slowdown 2 --run
```

No ROS. The window has the map, the palm start (height, roll/pitch/yaw sliders), the four chunk sliders + presets,
a **scripted grasp** checkbox (as `grasp:=true` above), speed (0.1-3x real time), **Place hand** (back to the start),
**Run**, **Pause**. Settings apply at Place hand + Run. The viewer shows the ORCA hand, the policy's target keypoints
(green/blue balls) and the fingertip trail (yellow). The terminal prints once a second: fingertips, distance to the
cube, fingertip spread (closed on the cube ~2 cm), cube lift, grasp phase.

### 3. Ghost (`ghost`)

```bash
pixi run -e sim-policy ghost
pixi run -e sim-policy ghost --chunk long --checkpoint ep100 --run
```

Same window and flags as `hand` (no grasp checkbox). The objects never move (nothing can grasp them), so only the
reach and the hand closing are meaningful. White dots = the plan being played.

### Chunk settings (all three)

The model predicts 30 steps (3 s) of the 8 keypoints. How they are played (`deploy/policies/palm_track.py`):

| Setting | Meaning |
|---|---|
| **steps played per plan** (`execute_steps`) | 0 = the original: predict every tick (0.1 s), blend the last 1 s of plans, take the next step. N = play N steps of each plan, then wait until the hand has reached the last one (max 1 s), then predict again |
| **anchor** (`anchor_steps`) | Each new plan is shifted so its first step is exactly where the hand is (per keypoint), the shift fading out linearly over this many steps (5 = 100, 80, 60, 40, 20 %, then the model's own plan). Removes the jump at each new plan |
| **cross-fade** (`crossfade_steps`) | The next plan is predicted this many steps before the current one ends, and those steps are blended (old plan fading out): no pause between plans |
| **slowdown** | Each plan is played N times slower (keeps the arm within its 10 cm/s step limit) |

Presets (`config/sim_chunk_*.yaml`): blend (0, 0, 0, 1), anchor (5, 5, 0, 1), crossfade (5, 5, 3, 1),
long (15, 5, 0, 3). They combine freely.

### Experiments (rerun the numbers below)

```bash
uv run python packages/sim/experiments/checkpoints.py ours ep100 ep200 best        # repo root, no sim
cd packages/deploy
pixi run -e sim-policy python ../sim/experiments/grasp_run.py ours anchor 40      # policy + scripted grasp, headless
pixi run -e sim-policy python ../sim/experiments/scripted_pick.py fist sticky     # scripted pick and place, no policy
```

Each file's docstring says what it measures and what it gave.

## What we did, step by step, and what we found

1. **Ran both models.** They load and run in 15-30 ms per step. The first GPU call was slow enough to fault
   policy_node ("hand state missing or stale"): the model is now warmed up when it loads.
2. **Our palm controller.** `PalmTrackPolicy` = the existing `PointTrackPolicy` but the 8 predicted keypoints go to
   the palm controller tested with the sliders (wrist + knuckles move arm + forearm + palm as one body, ORCA wrist at
   -65 deg, pitch to the wrist first, each finger from its fingertip). The model is untouched.
3. **Both models went to the tray, not the cube.** Controlled inputs on 12 demo episodes (closest the predicted
   fingertips get to the cube in 3 s): real demo 6.5 / 5.9 cm (ours / AINA); real hand + the sim's object points
   6.3 / 8.6; the ORCA hand at the demo's start 6.2 / 6.1; the sim's start hand + real points 16 / 16 cm, going to
   the box. So the frame, the object points and the hand shape are fine; **the start pose decides the task phase the
   model infers**: every demo starts with the hand *behind* the objects; a hand *past* them only occurs after the drop.
4. **The arm and the safety filter are not the problem.** The arm tracks the policy within ~5 mm; removing every
   limit gives the same run.
5. **Re-predicting every tick makes the models drift.** With perfect execution from 14 demo starts, the human's
   fingertips got within 3 cm of the cube; the policy (original runner) 19 cm (ours) / 31 cm (AINA). Playing more of
   each plan: 5 steps 16 / 29 cm, 10 steps 9 / 15, 30 steps 6 / 7.
6. **Chunk execution, anchoring, cross-fade, slowdown** (built, see "Chunk settings"). The model's first step is
   only ~1.5 cm off the hand, but the finger IK turned that into 24 deg (up to 70 deg) finger snaps and 33 mm arm
   steps at each new plan; anchoring brings them to 3 deg and 10 mm (a normal tick: 8 deg, 9 mm). Cross-fade gives the
   smoothest arm (5 mm). None changed the outcome in the sim: ours stops 7-9 cm from the cube, AINA 32-34 cm.
7. **Ghost: the policy alone.** The ghost goes down to the table and closes its hand (spread 1.5 cm), but ~19 cm past
   the cube (x 0.59 vs 0.40). Long plans replay a whole demo (reach, close, carry, release in mid-air) and loop,
   because the ghost's cube never moves; short plans slide past the cube and settle there.
8. **Scripted grasp.** The sim's physical grasp cannot lift the cube (`scripted_pick.py`); a "sticky" grasp holds it
   once a closed hand touches it, and a scripted pick and place then works. With the policy moving only the palm
   (`grasp:=true`, `grasp_run.py`), default start: **ours best + anchor grasped the cube at 4.6 s and carried it 32 cm,
   to 2.6 cm outside the sim tray** (24 x 18 cm; the real box's points span ~34 x 31 cm), without lifting it;
   blend / long missed by 6-7 cm; AINA never came within 9 cm.
9. **Checkpoints.** `best` is not the validation minimum seen in W&B (around epoch 100). Offline
   (`checkpoints.py`): ep100 / ep200 / best = 12.9 / 12.7 / 11.9 cm held-out error (ours) but 8.8 / 11.5 / 16.2 cm
   closest to the cube in rollouts; AINA 13.5 / 13.3 / 12.7 cm and 12.9 / 8.7 / 24.4 cm. The later checkpoints fit the
   demos better and drift more on their own. In the full sim from the default start, though, only `best` grasped;
   ours `last` (epoch 1950) drifted 30-37 cm away.
10. **Floating hand.** With perfect arm tracking and physical fingers (`hand`): ours best + anchor goes down, closes
    and settles ~20 cm from the cube; with the scripted grasp the hand closes ~5 cm above the cube (fingertips at
    z 0.08, cube top 0.04) and carries nothing. **So it is the policy, not the arm or its controller.**

## What we think should change in training

In order of expected effect (discussion of 2026-12-04):

1. **Hand-relative coordinates**: object points relative to the hand, outputs as shifts from the current hand. Today
   everything is absolute in the robot base frame, and the model must learn "cube minus hand" from 54 demos: it gets
   it wrong by a consistent 10-20 cm.
2. **Less hand history** (t_in 1-3 instead of 10) and noise on it during training: the model copies its own recent
   motion (2.7 cm error at 0.1 s, 12 cm at 3 s), slides past the cube and settles.
3. **Cube / tray labels and a fixed point split** (e.g. 200 + 300): today the 500 points are an anonymous set,
   randomly split per episode.
4. **Augmentation**: shift the whole scene (hand + objects) randomly during training.
5. **Choose checkpoints by closed-loop success** (the floating-hand sim), not by validation loss.
6. **More, more varied demos** (100+): a grid of cube/tray positions, hand starts the robot can reach (behind the
   objects, from the robot's side).
7. **Retarget to the ORCA's size** before training (grasp precision, once the reach works).
8. Check whether the cube's tracked points follow the hand during the grasp in the demos (they may be lost under the
   hand and forward-filled).

## Everything we changed (since commit `7acb240`)

| File | Change |
|---|---|
| `packages/deploy/deploy/policies/palm_track.py` | `PalmTrackPolicy`: `PointTrackPolicy` + palm controller + GPU warm-up + chunk execution (`execute_steps`, wait until reached, `anchor_steps`, `crossfade_steps`, `slowdown`, `set_chunk`) + scripted grasp (`policy.scripted_grasp`) |
| `packages/deploy/deploy/sim_controls.py` | The "Sim setup" window (map, drag, arm start, chunk sliders + presets, Run/Stop, grasp status) |
| `packages/deploy/deploy/nodes/sim_node.py` | `/sim/setup`, `/sim/objects`, start layout from the config, `controls` parameter, natural start posture, chunk presets for the window |
| `packages/deploy/deploy/nodes/policy_node.py` | `/policy/chunk` (chunk settings while idle; in the state), checkpoint in the startup log |
| `packages/common/imitate_common/contract.py` | `POLICY_CHUNK` |
| `packages/sim/sim/robot.py` | `arm_ik_natural`; sticky grasp (`sim.sticky_grasp`); floating mode (mocap flange) |
| `packages/sim/sim/model.py` | Bigger table; `floating` (no Panda, the hand on a mocap body) |
| `packages/sim/ghost.py` (new) | Ghost and floating-hand tools with their window |
| `packages/sim/episode_start.py` (new) | A demo episode's first frame as the sim's start |
| `packages/sim/experiments/` (new) | `checkpoints.py`, `grasp_run.py`, `scripted_pick.py` |
| `packages/deploy/config/sim_ours.yaml`, `sim_aina.yaml`, `sim_chunk_{anchor,crossfade,long}.yaml`, `sim_grasp.yaml`, `sim_episode.yaml` (new); `sim.yaml` | Model + chunk defaults, chunk presets, scripted grasp, demo start; default start pose and objects |
| `packages/deploy/deploy/config.py` | Several override files; `$IMITATE_POLICY_CHECKPOINT` + `checkpoint_path` (short names) |
| `packages/deploy/launch/robot.launch.py`, `deploy/components.py` | `controls:=`, `chunk:=`, `grasp:=`, `checkpoint:=` |
| `packages/deploy/pixi.toml`, `pixi.lock` | Env `sim-policy`; tasks `sim-ours`, `sim-aina`, `ghost`, `hand` |
| `packages/deploy/tests/test_palm_track.py` (new) | Chunk execution, anchoring, cross-fade, slowdown, `set_chunk`, scripted grasp (fake model) |

Unchanged on purpose: the models and their weights, `point_track.py`, `core.py`, `station.yaml` (the real station
still runs `PointTrackPolicy` with the original behaviour).

---

# Part 2: Agent guide

Context for a coding agent continuing this work. Read the repo's `CLAUDE.md` first (sections "Deploy
architecture", "Simulation", "ROS networking", "Testing without disturbing a running station").

## Safety rules (hard)

- **Never use ROS domain 7** (the real Franka). The sim tasks use 42; the launch file refuses `sim:=true` on 7.
- The user often has a sim on **domain 42** / dashboard **8001**, and `ghost` / `hand` windows open. Before testing:
  `ps -eo pid,lstart,args | grep -E "deploy\.(nodes|station)|ghost.py"`. Test ROS things on another domain without the
  dashboard, or your commands reach the user's policy (this happened once):
  ```bash
  cd packages/deploy
  export ROS_DOMAIN_ID=43 IMITATE_DEPLOY_OVERRIDES=config/sim.yaml:config/sim_ours.yaml
  (setsid bash -c "echo \$\$ > /tmp/pgid; exec pixi run -e sim-policy ros2 launch launch/robot.launch.py sim:=true viewer:=false controls:=false station:=false" > /tmp/launch.log 2>&1 &)
  # ... test ... then
  kill -INT -- -$(cat /tmp/pgid)
  ```
  Do not pass `ROS_DOMAIN_ID` to the `sim-ours` task (its env sets 42 and wins); launch arguments
  (`chunk:=`, `grasp:=`, `checkpoint:=`) work with the task and with `ros2 launch`.
- `controls:=true`, `ghost` and `hand` open windows on the user's display. `ghost` / `hand` have no ROS, so they
  cannot disturb a sim; prefer the headless `experiments/` scripts for measurements.
- Never kill processes you did not start; afterwards check none of yours is left.
- `rclpy` + Tk + MuJoCo viewer in one process segfaults X11: windows run in `mp.get_context("spawn")` processes.
- KeyboardInterrupt tracebacks in launch logs after `kill -INT` are normal.

## Data flow per tick (10 Hz)

1. Robot sim: `sim_node` publishes the hardware's topics (arm pose 30 Hz, `/paco/joint_states`, hand joints 100 Hz,
   `/tracker/object_points` 10 Hz: 250 cube + 450 tray ground-truth surface points, the dataset's slot layout).
   `ghost.py` (ghost / `--hand`) calls the same runner directly, no ROS.
2. `PalmTrackPolicy.act(obs)`:
   - `_keypoints(obs)`: measured flange pose + hand q -> FK -> 8 keypoints (5 tips, wrist, index/pinky knuckle; robot
     base frame), 10-tick history. With the scripted grasp the fingertips are replaced by the last target's (moved
     with the measured palm). The ghost overrides `_keypoints` with its own last target.
   - `_objects(obs)`: 500 slots picked at Start (forward-filled), 10-tick history.
   - `execute_steps == 0`: predict every tick, `TemporalEnsembler` blend. Else `_next_target`: pop the next plan
     step; cross-fade: at `crossfade_steps` left predict and blend (`_crossfade_plan`); otherwise, when the plan is
     empty, wait until reached (`reach_tol_m`, `reach_timeout_s`) and predict (`_new_plan`). New plans go through
     `_shape` (anchor, then slowdown).
   - `PalmTriangleHand.solve` (palm pose -> flange, fingertips -> finger IK), or `_scripted_hand` (palm pose ->
     flange; fingers open/close by phase reach -> grasp (cube within `radius_m` of a half-closed hand's fingertip
     meeting point) -> release (cube over the tray's 10-90 % point box)).
3. Robot sim: `ActionFilter` (ROMs, workspace, 1 cm / 3 deg per tick, 2 cm lead in Live, collision warnings) ->
   `/right/arm/end_effector_pose_cmd`, `/right/hand/command`. `--hand`: `st.command_arm` sets the mocap flange
   directly, `st.command_hand` the finger servos, 0.1 s of physics.

Model: `deploy/policies/core.py:PolicyCore` (`models/vn_transformer.py:Policy` or `models/aina.py:AinaPolicy`, strict
state dict; accepts a raw state dict or `{"model": ...}`). Input `(10, 8, 3)` hand + `(10, 500, 3)` objects, output
`(30, 8, 3)`, metres, robot frame. The object points carry no cube/tray label: each is an anonymous token.

## Interfaces added

| Where | What |
|---|---|
| `/policy/chunk` (`contract.POLICY_CHUNK`) | JSON `{execute_steps, anchor_steps, crossfade_steps, slowdown}`; policy_node applies it while idle (`PalmTrackPolicy.set_chunk`), refuses while running; `POLICY_STATE` has `"chunk"` |
| `/sim/objects` | JSON `[[x, y, yaw_deg], ...]`: objects moved at once, at rest |
| `/sim/setup` | JSON `{"palm": [x,y,z], "rpy": [r,p,y], "objects": optional}`: arm to a natural posture holding that palm pose (`arm_ik_natural`) |
| `/sim/state` | latched JSON, includes `"setup"` |
| `policy.scripted_grasp` | `{enabled, radius_m, close_s}` (`config/sim_grasp.yaml`); metrics `policy.phase` (0/1/2), `policy.grip`, `policy.grasp_gap_mm` |
| `sim.sticky_grasp` | `{enabled, radius_m, close_deg, open_deg}`: a closed hand (mean index-pinky flexion > close_deg) holds an object within radius_m of the fingertips' mean or touched by >= 2 hand parts |
| `sim.floating` (sim_conf) | No Panda; body `right_link8` is a mocap body, `SimStation.command_arm` sets it, `arm_q()` is None |
| `$IMITATE_POLICY_CHECKPOINT`, `config.checkpoint_path` | Short names `ep100` / `best` / `last` -> `../policy/policies/<policy|aina>_<name>.pt` (falls back to `<name>.pt`: ours `last.pt`) |
| Launch | `chunk:=`, `grasp:=true`, `checkpoint:=`, `controls:=true` (all add env for every node) |

Palm orientation convention (`sim_controls.palm_rotation`): `Rz(yaw) Ry(pitch) Rx(roll) @ R_LEVEL` (palm down,
fingers +x); pitch + = fingertips down; `palm_rpy` is its inverse.

## Findings to rely on (numbers in Part 1)

- Frame, object points and hand shape are fine; the start pose sets the task phase the model infers.
- The arm, its controller and the safety filter are not what blocks the task (also shown by the floating hand).
- Re-predicting every tick drifts; longer plans help offline; anchoring / cross-fade remove the replan jumps; none
  produced a pick and place.
- Lower validation error did not mean better closed-loop behaviour (checkpoints).
- The sim's physical grasp cannot lift the cube; use the sticky grasp to test the policy's logic.
- The sim tray (24 x 18 x 7 cm) is smaller than the real box (tracked points span ~34 x 31 x 11 cm).

## Open tasks

1. Retraining (on `imitation_learning_force`), per "What we think should change in training". Whatever changes in the
   model's inputs must be mirrored in `PalmTrackPolicy` / `PolicyCore` (frames, history length, point selection and
   labels) and in the dataset's point layout (`vision.n_points`).
2. Use `experiments/grasp_run.py` and `ghost.py --hand` as the closed-loop benchmark for new checkpoints (several
   starts and layouts, not only the default start).
3. Optional sim work: tray at the real box's size; a physical grasp that can lift the cube.

Keep the models, `point_track.py` and `station.yaml` unchanged unless asked; put sim-only settings in `config/sim_*.yaml`.

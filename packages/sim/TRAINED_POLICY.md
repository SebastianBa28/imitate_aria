# Trained policies in the simulation

Running our two trained models (our VN-transformer and AINA's network) in the MuJoCo simulation of the station,
through the same ROS nodes, safety filter and controller as the real robot, with perfect object tracking. Branch
`simulation`, state of 2026-12-03.

- **Part 1, User guide**: how to run it, what we did, what we found, what changed, the open problem.
- **Part 2, Agent guide**: the context a coding agent needs to work on this safely (give it this file).

The rest of the simulation (MuJoCo model, slider teleop, collision model, ROS sim) is described in
[README.md](README.md).

---

# Part 1: User guide

## One-time setup

```bash
cd packages/deploy
pixi install -e sim-policy        # ROS 2 Jazzy + MuJoCo + CUDA torch (a few GB, once)
```

The checkpoints are **not in git** (`*.pt` is gitignored). They must be at:

| Model | File | What it is |
|---|---|---|
| Ours (VN-transformer) | `packages/policy/policies/policy_best.pt` | `train.py` on branch `imitation_learning_force`, Dec 1, robot frame, not normalised |
| AINA | `packages/policy/policies/aina_best.pt` | `aina_fit.py`, same branch, Dec 1, robot frame, mean/std inside |

Copy them from whoever trained them. Do **not** use the files in `packages/policy/policies/aina vs our/`: those are
the Nov 30 models, trained in the Aria frame.

You do **not** need to merge `imitation_learning_force`: the network code is already ported here
(`packages/deploy/deploy/policies/models/`), only the weights are needed.

## Run

From `packages/deploy` (stop any sim already running first, Ctrl-C):

```bash
pixi run -e sim-policy sim-ours   # our model
pixi run -e sim-policy sim-aina   # AINA's model
```

Wait 10 to 20 s (the model loads and warms up the GPU). Three things open:

1. **MuJoCo viewer**: robot, table, red cube, tray. Green/blue balls = the 8 hand keypoints the policy is asking for.
2. **"Sim setup" window**:
   - **Map** (top view, robot at the bottom, forward = up, left = left): drag the cube or the tray, the mouse wheel
     over one rotates it; they move in the sim **at once**. Their sliders do the same.
   - Drag the blue **palm start** marker (the arrow = where the fingers point) to choose where the hand starts; the
     height and roll/pitch/yaw are sliders (pitch + = fingertips down). Press **Move arm** to put the arm there: it
     picks the posture closest to Franka's "ready" pose; the status line says how comfortable it is or that the pose
     cannot be reached.
   - **Default arm**: back to the default start (palm at x 0.50, y 0, z 0.30, fingertips 20 deg down).
   - **Run policy** (= Reset, Live, Start), **Stop**.
   - Status line: policy state and step count, the arm's posture, what the hand touches.
3. **Dashboard** at http://127.0.0.1:8001 (open it in a browser yourself). Its **Policy** card has the same Live /
   Start / Stop; the metrics charts show `policy.replanned`, `policy.plan_left`, `policy.reach_err_mm`,
   `policy.ik_err_mm`.

Everything runs on ROS domain 42, never 7 (7 is the real Franka's).

Without the window, from a second terminal in `packages/deploy` while the sim runs:

```bash
ROS_DOMAIN_ID=42 pixi run -e sim-policy ros2 topic pub --once /policy/command std_msgs/msg/String "{data: live}"
ROS_DOMAIN_ID=42 pixi run -e sim-policy ros2 topic pub --once /policy/command std_msgs/msg/String "{data: start}"
ROS_DOMAIN_ID=42 pixi run -e sim-policy ros2 topic pub --once /policy/command std_msgs/msg/String "{data: stop}"
```

(`Waiting for at least 1 matching subscription(s)...` means no sim is running.)

The slider sim (no trained model, sliders produce the 8 keypoints) is still `pixi run -e sim sim`.

## Settings you will want to change

| What | Where | Now |
|---|---|---|
| How many steps of each 3 s plan are played before predicting again | `config/sim_ours.yaml`, `config/sim_aina.yaml`: `policy.chunk.execute_steps` | 5 (0 = old behaviour: predict every tick and blend) |
| How close the hand must get before the next prediction / how long to wait at most | same files: `reach_tol_m`, `reach_timeout_s` | 1.5 cm, 1 s |
| Default arm start, default object positions | `config/sim.yaml`: `sim.palm_start`, `sim.palm_start_rpy`, `sim.objects` | palm (0.50, 0, 0.30), 20 deg down; cube (0.40, 0.20), tray (0.62, -0.10) |
| Table size | `packages/sim/sim/model.py` `DEFAULTS["table"]` | 85 x 110 cm (x 0.15 to 1.0, y +-0.55) |

These are read at startup: restart the sim after editing.

To start from a recorded demo instead (objects where they were, the palm where the human hand started):

```bash
uv run python packages/sim/episode_start.py --episode 5        # repo root: writes packages/deploy/config/sim_episode.yaml
cd packages/deploy
ROS_DOMAIN_ID=42 IMITATE_DEPLOY_OVERRIDES=config/sim.yaml:config/sim_episode.yaml:config/sim_ours.yaml \
  pixi run -e sim-policy ros2 launch launch/robot.launch.py sim:=true controls:=true
```

(Episode 5 is reachable, but only just: the arm starts folded with joint 2 at its limit.)

Tests (no ROS, no GPU needed for most):

```bash
cd packages/deploy
pixi run -e sim-policy pytest -q tests ../common/tests       # 87 passed on 2026-12-03
```

## What we did, step by step, and what we found

1. **Ran both models as they are.** They load and run on the GPU in 15 to 30 ms per step. A first fault ("hand state
   missing or stale") came from the slow first GPU call: fixed by warming the model up when it loads.
2. **Used our palm controller instead of the old one.** The existing runner (`PointTrackPolicy`) sends the 8
   predicted keypoints to the old controller (ORCA wrist at 0 deg). We made our own copy, `PalmTrackPolicy`, which
   sends them to the palm controller tested with the sliders (wrist + knuckles triangle moves arm + forearm + palm
   as one body, ORCA wrist at -65 deg = palm level, pitch to the wrist first, each finger solved from its
   fingertip). The model is untouched.
3. **Both models went to the tray, not the cube.** We tested what causes it by feeding the model controlled inputs
   on 12 demo episodes (closest the predicted fingertips get to the cube in 3 s):

   | Input | Ours | AINA |
   |---|---|---|
   | Real demo | 6.5 cm | 5.9 cm |
   | Real hand + the sim's object points | 6.3 cm | 8.6 cm |
   | The ORCA hand placed at the demo's start | 6.2 cm | 6.1 cm |
   | The sim's start hand + real points | 16 cm, goes to the box | 16 cm, goes to the box |

   So the frame, the object points and the hand shape are fine; **the start pose was the cause**. Every demo is
   "pick the cube, put it in the box" with the hand starting *behind* the objects; the sim started the hand *past*
   them, where demos only are after the drop, so the model "thought" the task was done and went to the box.
4. **Built the setup window** (map, drag objects, arm start, natural default pose, bigger table) so starts can be
   tried quickly.
5. **Still no grasp. Is it the arm or the safety filter?** No. Logged tick by tick: the arm reaches what the policy
   asks within ~5 mm, and removing every limit (workspace, 1 cm/tick, 2 cm lead) gives the same run to the mm. The
   policy itself stops ~2 cm above table height and beside the cube.
6. **Is it the policy?** Yes. With *perfect execution* (no arm: the hand is exactly where the policy asked) and the
   real object points, from 14 demo starts (training ones included): the human's fingertips got within **3 cm** of
   the cube; the policy, re-predicting every tick, no closer than **19 cm (ours) / 31 cm (AINA)**, and never closed
   the hand.
7. **How the chunks are used matters.** The model predicts 30 steps (3 s); the old runner predicted every 0.1 s,
   blended the plans and used only the next step, so the model's input history was built from its own hesitant
   one-step moves, unlike the human motion it was trained on, and it drifted. Playing more of each plan before
   predicting again (same 14 demos, perfect execution):

   | Steps played per prediction | Ours | AINA |
   |---|---|---|
   | 1 (old) | 19 cm | 31 cm |
   | 5 | 16 cm | 29 cm |
   | 10 | 9 cm | 15 cm |
   | 30 (whole plan) | 6 cm | 7 cm |

8. **Built "chunk execution"** in `PalmTrackPolicy`: predict, play `execute_steps` steps with no model call, hold the
   last one until the hand has reached it (or 1 s passed), then predict again from the measured pose. In the sim from
   the default start: closest 15 cm (ours) / 10 cm (AINA), no grasp. With 30 steps the motion was too fast for the
   arm's 10 cm/s step limit and kept correcting; with 10 it got closer; now 5.

## The last problem, and how we are trying to fix it

**What you see:** the hand gets close to the cube but every time the policy predicts, the hand **jumps**, and it
never closes on the cube.

**What the policy runs on:** the robot's *measured* state, not its old predictions. Each tick, the measured flange
pose (on the robot: from the Franka's joint encoders) and the 17 measured ORCA joint angles go through forward
kinematics to the 8 keypoints of where the robot hand really is; the model sees the last 10 ticks (1 s) of those
plus the 500 object points.

**Why it jumps:** each new 3 s plan starts at the model's *guess* of where the hand should be 0.1 s later, not at
where the hand is:

1. The model's first step is ~2.7 cm off on held-out demos (AINA ~5 cm), so each new plan can begin a few cm away.
2. The model learned *human* hands: it sees the ORCA's keypoints (knuckles 7.3 cm apart vs ~5.6 cm on a human) and
   answers with human-like finger positions; the finger IK follows them, so the fingers snap at each new plan.
3. The old plan ends at its step 5 and the new plan starts wherever the model now thinks; the two need not meet. Fewer
   steps per plan = more plan switches = more jumps.

**The fix we are about to try (not built yet):** *anchor each new plan to the current pose*. When a plan arrives,
take the offset between the measured keypoints and the plan's first step, add it to the plan and fade it out over
the first few steps (e.g. 5). The hand then starts every plan exactly where it is and blends into the model's
motion. ~10 lines in `palm_track.py`; the model is untouched. Before building it, measure the jump at each replan
(hand vs the plan's first step, old plan's end vs new plan's start) to confirm it is the cause.

If the hand then reaches the cube smoothly but still does not close, the remaining problem is the models (they
overfit the 54 demos: ~2 cm error on training data, ~12 cm held out), which means more demos or training changes.

## Everything we changed (since commit `7acb240`)

| File | Change |
|---|---|
| `packages/deploy/deploy/policies/palm_track.py` (new) | `PalmTrackPolicy`: `PointTrackPolicy` + the palm controller + GPU warm-up + chunk execution (`execute_steps`, wait until reached) |
| `packages/deploy/deploy/sim_controls.py` (new) | The "Sim setup" window (map, drag, sliders, Move arm, Default arm, Run, Stop) |
| `packages/deploy/deploy/nodes/sim_node.py` | `/sim/setup` (arm to a palm pose), `/sim/objects` (instant object moves), `sim.objects` / `palm_start_rpy` / `palm_start_quat` in the config, `/sim/reset` keeps the placement, `controls` parameter opens the window, natural start posture |
| `packages/sim/sim/robot.py` | `arm_ik_natural`: the posture closest to Franka's ready pose with margin and clearance |
| `packages/sim/sim/model.py` | Bigger table |
| `packages/sim/episode_start.py` (new) | Writes a demo episode's first frame as the sim's start |
| `packages/deploy/config/sim_ours.yaml`, `sim_aina.yaml` (new) | Which model/checkpoint, wrist -65, chunk execution settings |
| `packages/deploy/config/sim_episode.yaml` (new) | Episode 5's start (only used when passed explicitly) |
| `packages/deploy/config/sim.yaml` | Default start pose and object layout |
| `packages/deploy/deploy/config.py` | `IMITATE_DEPLOY_OVERRIDES` takes several files (`a.yaml:b.yaml`) |
| `packages/deploy/launch/robot.launch.py`, `deploy/components.py` | `controls:=true` launch option |
| `packages/deploy/pixi.toml`, `pixi.lock` | Env `sim-policy` (sim + torch), tasks `sim-ours`, `sim-aina` |
| `packages/deploy/tests/test_palm_track.py` (new) | Chunk execution tests (fake model) |
| `packages/sim/README.md` | Trained-model section |

Unchanged on purpose: the models and their weights, `point_track.py`, `core.py`, `station.yaml` (the real station
still runs `PointTrackPolicy` with the old behaviour).

---

# Part 2: Agent guide

Context for a coding agent working on the trained policy in the simulation. Read the repo's `CLAUDE.md` first
(sections "Deploy architecture", "Simulation", "ROS networking", "Testing without disturbing a running station").

## Safety rules (hard)

- **Never use ROS domain 7** (the real Franka listens there). The sim tasks use 42. The launch file refuses
  `sim:=true` on 7.
- The user often has a sim running on **domain 42** and the dashboard on **port 8001**. Before testing, check
  `ps -eo pid,lstart,args | grep -E "deploy\.(nodes|station)"`. If anything runs, test on another domain
  **and** without the dashboard, or your commands reach the user's policy (this happened once):
  ```bash
  cd packages/deploy
  export ROS_DOMAIN_ID=43 IMITATE_DEPLOY_OVERRIDES=config/sim.yaml:config/sim_ours.yaml
  (setsid bash -c "echo \$\$ > /tmp/pgid; exec pixi run -e sim-policy ros2 launch launch/robot.launch.py sim:=true viewer:=false controls:=false station:=false" > /tmp/launch.log 2>&1 &)
  # ... test ...
  kill -INT -- -$(cat /tmp/pgid)
  ```
  Do not pass `ROS_DOMAIN_ID` to the `sim-ours` task: the task's own env sets 42 and wins.
- `controls:=true` opens a Tk window on the user's display; use `controls:=false` for headless tests.
- Never kill processes you did not start. Afterwards check that none of yours is left.
- `rclpy` + Tk + MuJoCo viewer in one process segfaults X11: windows run in `mp.get_context("spawn")` processes.

## Data flow per tick (10 Hz, `policy_node`)

1. `sim_node` publishes what the hardware would: arm pose (`/right/arm/end_effector_pose`, 30 Hz), arm joints
   (`/paco/joint_states`), hand joints (`/right/hand/joint_states`, 100 Hz), object points
   (`/tracker/object_points`, 10 Hz: 250 cube + 450 tray ground-truth surface points, the dataset's slot layout,
   `vision.n_points`).
2. `PalmTrackPolicy.act(obs)` (`deploy/policies/palm_track.py`):
   - `_keypoints(obs)`: measured flange pose + measured hand q -> `RobotHand.keypoints` (FK) -> 8 keypoints (5 tips,
     wrist, index knuckle, pinky knuckle; robot base frame). Appended to a 10-tick history.
   - `_objects(obs)`: the 500 slots picked at Start (forward-filled when NaN). Appended to a 10-tick history.
   - `execute_steps == 0`: `core.predict` every tick, `TemporalEnsembler` blend (as `PointTrackPolicy`).
     `execute_steps > 0`: `_next_target`: pop the next step of the current plan; when the plan is empty, hold the
     last target until the mean keypoint error < `reach_tol_m` or `reach_timeout_s`, then predict a new plan
     (first `execute_steps` steps of the 30).
   - `PalmTriangleHand.solve(target, q_prev)` (`imitate_common/hand_points.py`): triangle pose from wrist + knuckles
     -> flange pose (wrist from -65 deg takes the pitch first), fingertips -> per-finger IK -> 17 joints.
   - Returns `Action(hand_q, arm_pos, arm_quat, keypoints=target, info=...)`.
3. `ActionFilter` (`deploy/safety.py`): hand ROM clamp; arm workspace box, 1 cm / 3 deg per tick, Live: never more
   than 2 cm from the measured pose; collision check in `warn` mode (messages only).
4. Live: commands to `/right/arm/end_effector_pose_cmd` and `/right/hand/command`; `/policy/keypoints` drawn in the
   viewer.

Model: `deploy/policies/core.py:PolicyCore` loads `models/vn_transformer.py:Policy` or `models/aina.py:AinaPolicy`
(strict state dict). Input `(t_in=10, 8, 3)` hand + `(10, 500, 3)` objects, output `(30, 8, 3)`, metres, robot
frame. Both ports reproduce the training branch's models to < 1 um.

## sim_node interface added here

| Topic / param | Type | Effect |
|---|---|---|
| `/sim/objects` | `std_msgs/String`, JSON `[[x, y, yaw_deg], ...]` (cube, tray) | Objects moved at once, at rest; kept on `/sim/reset` |
| `/sim/setup` | `std_msgs/String`, JSON `{"palm": [x, y, z], "rpy": [r, p, y], "objects": optional}` | Arm reset to a natural posture holding that palm pose (`arm_ik_natural`, ~1 to 2 s) or a message that it is unreachable; becomes the `/sim/reset` pose |
| `/sim/state` | latched JSON | adds `"setup"`: the last setup result |
| param `controls` | bool | opens `deploy/sim_controls.py:window` |
| `sim.objects`, `sim.palm_start`, `sim.palm_start_rpy` / `palm_start_quat` | config | start layout |

Palm orientation convention (`sim_controls.palm_rotation`): `Rz(yaw) Ry(pitch) Rx(roll) @ R_LEVEL`, `R_LEVEL` =
triangle frame with palm down and fingers +x; pitch + = fingertips down. `palm_rpy` is its inverse.

## Findings to rely on (numbers in Part 1)

- Frame, object points and the ORCA hand shape are not the problem (controlled-input test on 12 episodes).
- The start pose decides the task phase the model infers: hand past the objects -> it goes to the tray.
- The arm and the safety filter are not limiting the policy when it re-predicts every tick (5 mm tracking, relaxed
  limits identical). With whole 3 s chunks the 1 cm/tick step limit does bind (human-speed motion), but relaxing it
  did not produce a grasp either.
- Re-predicting every tick makes both models drift (perfect-execution rollouts from demo starts: 19 / 31 cm vs the
  human's 3 cm); playing longer chunks helps (30 steps: 6 / 7 cm).
- No grasp has been observed in any sim run so far.
- The analysis scripts were ad hoc (not committed); the controlled-input and rollout tests load the dataset with
  `packages/deploy/tools/replay_policy.py:load_dataset` from `run_sim.dataset_root(None)` (the robot-frame dataset,
  HF revision `292209e130`) and call `PolicyCore.predict` directly in the uv env.

## The open task: anchor each new plan to the current pose

Symptom: at every replan the hand jumps. Hypothesis: the plan's first step is the model's guess, 3 to 5 cm off the
measured keypoints, and human-like finger positions differ from the ORCA's.

1. **Measure first.** In `_next_target`, when a plan is predicted, compute
   `jump = mean ||plan[0] - measured keypoints||` and `seam = mean ||plan[0] - previous target||`, put both in `info`
   (`plan_jump_mm`, `plan_seam_mm`) so the dashboard charts them; confirm they are several cm.
2. **Anchor.** With `offset = measured_keypoints - plan[0]` (8 x 3), add `offset * w_i` to step i, with `w_i` going
   from 1 to 0 over `chunk.anchor_steps` steps (config, default 0 = off; try 5). Per keypoint, so the fingers also
   start where they are.
3. Unit test with the fake cores in `tests/test_palm_track.py` (`OffsetCore` predicts +5 cm: with anchoring the
   first target must equal the measured keypoints).
4. Run in the sim (domain 43 if the user's sim is up), log the closest fingertip-to-cube distance, the fingertip
   spread near the cube (closed hand ~2 cm) and whether the cube moves.

Keep the model, `point_track.py` and `station.yaml` unchanged unless asked; put sim-only settings in
`config/sim_ours.yaml` / `sim_aina.yaml`.

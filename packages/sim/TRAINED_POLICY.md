# Trained policies in the simulation

Running our two trained models (our VN-transformer and AINA's network) in the MuJoCo simulation of the station, with
perfect object tracking: first through the same ROS nodes, safety filter and controller as the real robot, then on
a floating ORCA hand with no arm at all. Branch `simulation`, state of 2026-12-04.

- **Part 1, User guide**: how to run every test, what we did, what we found, what changed.
- **Part 2, Agent guide**: the context a coding agent needs to continue (give it this file).

**Bottom line so far:** with the default checkpoints (`best`) the policies move roughly the right way but miss the
cube, even on a floating hand that is always exactly where they ask. **Early checkpoints do much better** (use
`checkpoint:=ep300` for ours, `ep200` for AINA). **Where the hand starts decides success**: on the floating hand with
the scripted grasp, over all 52 demo layouts, a start low and ~20 cm from the cube (like demos 2-28) gives a pick and
place in 13-14 of 52 layouts, while a high, far start (like demos 29-53, and the sim's default) almost never works,
even on layouts the model was trained on (item 12). The models read the cube but follow it only ~60 %, and they
cannot chain plans over a long approach. How the plans are played (anchoring, cross-fade) makes the motion smooth
but matters little for success. The models still need retraining (see "What we think should change in training").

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

### Virtual camera (all three, and `scan_pick.py --camera`)

By default the sim gives the policy points on **every surface** of the cube and tray, always seen. With the camera
on, the points come from **one virtual depth camera** (`packages/sim/sim/camera.py`), the way the station's tracker
gets them: it ray-casts the camera's depth and segmentation images, samples each object's slots inside its mask
with the tracker's own `deploy/vision/queries.init_queries` (and its depth-window lift), and then each point is NaN
in any tick where the camera cannot see it (out of the image, behind the hand, the other object or the object's own
front side), as CoTracker's "not visible" makes it NaN on the robot. Points are re-sampled when the camera, the
objects or the start change, and at Run (the tracker's init). Not modelled: lens distortion, depth noise, CoTracker
drift, camera roll.

- `hand` / `ghost` window: tick "points from the camera"; drag the purple square (camera) and cross (where it
  aims, on the table) on the map; sliders for its height and horizontal field of view; presets "Back OAK" / "Side
  OAK" = the calibrated station cameras (`config/cameras/calib.json`). The picture under the map is the camera's
  view (yellow = the points the policy gets now); the status shows slots sampled / seen now.
- `sim-ours` / `sim-aina` with `controls:=true`: the same in the "Sim setup" window (sliders for x, y, z, aim, FOV);
  sent to sim_node on `/sim/camera`. The MuJoCo viewer draws the camera, its view and the points (cube yellow, tray
  cyan). `sim.camera` in `config/sim.yaml` (`enabled`, `preset`, or `pos` / `target` / `hfov_deg`) sets the start.
- Headless benchmark: `scan_pick.py ... --camera back|side|x,y,z,aim_x,aim_y,fov` (a value starting with `-` needs
  `--camera=...`).

First check (2026-12-07, AINA ep200, anchor, 30 s, episodes 5, 8, held-out 18, cube into the tray): every surface
3/3; Back OAK 0/3 (3-10 cm closest); Side OAK 1/3; a head-like camera behind the robot (-0.15, 0, 0.65) aiming at
(0.5, 0) 2/3. Only 3 scenes, but where the camera sits clearly matters: the demos' points came from the head.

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
uv run python packages/sim/experiments/checkpoints.py ours all                     # repo root, no sim: every epoch
uv run python packages/sim/experiments/scan_pick.py aina ep200 best --chunk anchor  # floating hand + scripted grasp
uv run python packages/sim/experiments/scan_pick.py aina ep200 --episodes all --hand-start near -v   # item 12
uv run python packages/sim/experiments/cube_shift.py ours best ep300 [--show 8]     # test 1: does it read the cube?
uv run python packages/sim/experiments/history_test.py ours best [--show 8]         # test 2: does it copy its motion?
uv run python packages/sim/experiments/closed_loop.py ours best --steps 1,5,10,30   # test 3: model-only rollouts
cd packages/deploy
pixi run -e sim-policy python ../sim/experiments/grasp_run.py ours anchor 40      # policy + scripted grasp, headless
pixi run -e sim-policy python ../sim/experiments/scripted_pick.py fist sticky     # scripted pick and place, no policy
```

Each file's docstring says what it measures and what it gave. `--show EP` opens a window (top and side views,
sliders for the time and the cube's shift; `history_test.py` adds a switch real / still / sideways history). To watch a
demo's start in the floating-hand sim:

```bash
uv run python packages/sim/episode_start.py --episode 40 --out packages/deploy/config/sim_ep40.yaml   # repo root
cd packages/deploy && pixi run -e sim-policy hand --model aina --checkpoint ep200 --chunk anchor --grasp --start config/sim_ep40.yaml
```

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
11. **Checkpoint scan, pick and place** (2026-12-04, `checkpoints.py all`, then `scan_pick.py`). Offline, every
    saved epoch: the rollouts get closest to the cube at ours epochs 100-500 (7.7-8.8 cm median) and AINA 200 / 400
    (8.7 / 11.3 cm); from epoch ~600-1000 on both drift (16-28 cm), while the held-out error keeps improving slightly
    (ours 12.9 -> 11.9 cm). Then the shortlisted checkpoints on the **floating hand with the scripted grasp**, tray at
    the real box's size, 7 scenes (the default start + the first frames of episodes 5, 8, 12, 20 and held-out 18, 45),
    40 s each; cube **in the tray** (anchor / cross-fade):

    | Checkpoint | Ours | AINA |
    |---|---|---|
    | ep100 | 0 / 0 | 0 / 0 |
    | ep200 | 1 / 0 | **3 / 3** (episodes 5, 8, held-out 18) |
    | ep300 | **2 / 2** (episode 8, held-out 45) | - |
    | ep400 | 0 / 0 | 0 / 0 |
    | ep500 | 2 / 0 | - |
    | ep900 | 0 / 0 | - |
    | best | 0 / 0 | 1 / 1 |

    Every successful run lifted the cube and carried it into the tray. No checkpoint succeeds from the sim's default
    start (the hand starts in front of the objects, never seen in the demos). Picking checkpoints by validation
    loss chose some of the worst ones.
12. **Diagnosis: what limits the models** (2026-12-04, before deciding what to retrain). Four tests, the first three
    offline on the demos' own inputs (human hand, tracked points: the training distribution), the last in the sim:
    - **Test 1, does the model read the cube?** (`cube_shift.py`) 1 s and 2 s before the human reaches the cube, the
      cube's points are moved +-5 / +-10 cm in the input, nothing else. The predicted reach moves **~0.6x** the cube's
      shift (ours 0.54-0.70, AINA 0.46-0.63; training and held-out alike): it reads the cube, but only partly. Moving
      the whole scene (hand + objects) moves the plan 1.0x for both models: they already work anywhere on the table,
      so hand-relative coordinates would add little. Moving only the tray moves AINA's reach 0.25-0.4x before any
      grasp (ours <= 0.2): AINA partly confuses the two objects. Even with the cube in place the plan's fingertip
      centre gets only ~4.5 cm from the cube's centre (human: ~1.8 cm).
    - **Test 2, does it copy its own motion?** (`history_test.py`) Same moments, the hand's past 1 s replaced by a
      still hand (the current frame x10) or by the same path turned 90 deg. Still: the plan barely changes (closest
      4.3 -> 4.6 cm, it still moves 17-19 of the human's 21 cm in the first second). Sideways: the plan still starts
      in the human's real direction (cosine 0.97-0.99) and not the fake one (-0.06-0.40). **The models plan from the
      current pose and the objects, not from the history**; shortening the history would change little.
    - **Test 3, memorised demos?** (`closed_loop.py`, `scan_pick.py --episodes all`) From every demo start: in the
      MuJoCo floating-hand pick and place, held-out starts succeed about as often as training ones (AINA ep200
      anchor 10/47 vs 1/5, ours ep300 7/47 vs 1/5), and even training starts fail ~80 %. Model only (perfect
      execution, no physics), the more often it replans the worse, even on training starts: ours best reaches within
      5 cm of the cube in 4 / 10 / 15 / 23 of 47 training starts replanning every 1 / 5 / 10 / 30 steps. **The split is
      the start, not training vs held-out**: demos 2-28 start low (hand z 0.05-0.2 m) ~20 cm from the cube and reach it
      in 0.8-2.6 s (inside the first 3 s plan); demos 29-53 start high (z 0.3-0.38 m) 30-44 cm away and reach in
      2.3-9.4 s, several plans that start from the model's own imperfect positions. Episodes 30, 33, 34, 46-49 are a
      second layout (cube far out at x 0.6-0.76 m, tray in front of it).
    - **Near-start test** (`scan_pick.py --hand-start near|far`): same objects, only the hand's start replaced by
      that of a near/low or far/high training demo with the most similar cube -> tray layout, moved with the cube.
      Cube carried into the tray (stricter count: grasped and lifted > 3 cm first), floating hand, scripted grasp,
      anchor:

      | | Near layouts (27), own start | Near layouts, far start | Far layouts (25), own start | Far layouts, near start |
      |---|---|---|---|---|
      | AINA ep200 | 10 | 1 | 0 | 5 |
      | ours ep300 | 6 | 0 | 1 | 4 |

      With near starts everywhere: AINA 13/52 (held-out 2/5), ours 14/52 (2/5). **The start causes it**: the models
      do the last ~20 cm, the grasp and the carry, not a long approach from high up. The second layout still fails
      with a near start (too few demos of it). The sim's default start (palm z 0.30) is a far start.
    - Also checked: AINA's official code (github.com/facebookresearch/AINA, commit 8ed2604) predicts the 30 future
      fingertip positions as absolute points (normalised), MSE with reduction "sum" on the hand tokens only, all
      steps weighted equally; no deltas, no grasp output. Our `aina_fit.py` copies that recipe.

## What we think should change in training

In order of expected effect (re-ranked after item 12, 2026-12-04):

0. **Without retraining, at the robot**: start the hand low (~10-15 cm above the table) and ~20 cm from the cube,
   like demos 2-28, and use ours ep300 / AINA ep200.
1. **More, more varied demos** (100+): long approaches from high and far starts, each object layout recorded many
   times (the second layout has 7 demos), a grid of cube/tray positions, starts the robot can reach. Demos that
   recover from imperfect positions (DAgger-style) would fix the chaining of plans.
2. **Choose checkpoints by closed-loop success**: `scan_pick.py --episodes all` (the floating hand, all 52 layouts),
   not validation loss.
3. **Weight the loss** toward the frames near the cube (precision: plans end ~4.5 cm off) and toward the first
   steps (only 5-15 of the 30 are executed). Optionally a grasp-phase output.
4. **Augmentation that moves the cube relative to the tray and the hand** (the cube is followed only ~0.6x).
5. **Cube / tray labels and a fixed point split** (e.g. 200 + 300), mainly for AINA (it moves its reach with the
   tray).
6. **Retarget to the ORCA's size** before training (grasp precision, once the reach works).
7. Tested and **not** expected to help much: hand-relative coordinates (the models already follow a whole-scene
   shift 1:1) and less hand history (a still or turned history barely changes the plans). Relative outputs (shifts
   from the current hand) would remove the replan jumps, which anchoring already does at runtime.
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
| `packages/sim/ghost.py` (new) | Ghost and floating-hand tools with their window; `--start FILE` (a demo's start) |
| `packages/sim/episode_start.py` (new) | A demo episode's first frame as the sim's start |
| `packages/sim/experiments/` (new) | `checkpoints.py` (all epochs offline), `scan_pick.py` (floating-hand pick and place per checkpoint; `--episodes all`, `--hand-start`, `--chunk whole`), `cube_shift.py`, `history_test.py`, `closed_loop.py` (diagnosis tests 1-3), `grasp_run.py`, `scripted_pick.py` |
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
| `/sim/camera` | JSON `{"on", "pos": [x,y,z], "target": [x,y], "hfov_deg"}`: object points from that virtual camera, sampled again now; `/sim/state` `"camera"` reports slots sampled / seen |
| `sim.camera`, `SimStation.set_camera` / `sample_camera` | `sim/camera.py:SimCamera` (ray cast, `init_queries`, per-tick visibility); `object_points()` returns the camera's slots when one is set |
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
- Lower validation error did not mean better closed-loop behaviour. Best closed-loop checkpoints so far: AINA ep200,
  ours ep300.
- The hand's start decides success (item 12): near/low starts 13-14/52 pick and place on the floating hand, far/high
  starts ~0, on training layouts too. The models read the cube (~0.6x), are translation-equivariant (1.0x), barely
  use the motion history, and degrade the more often they replan.
- The sim's physical grasp cannot lift the cube; use the sticky grasp to test the policy's logic.
- The sim tray (24 x 18 x 7 cm) is smaller than the real box (tracked points span ~34 x 31 x 11 cm).

## Open tasks

1. Retraining (on `imitation_learning_force`), per "What we think should change in training". Whatever changes in the
   model's inputs must be mirrored in `PalmTrackPolicy` / `PolicyCore` (frames, history length, point selection and
   labels) and in the dataset's point layout (`vision.n_points`).
2. Use `experiments/scan_pick.py --episodes all` (and `ghost.py --hand --start ...` to watch) as the closed-loop
   benchmark for new checkpoints, reported by near/low vs far/high starts; save checkpoints often in training
   (every 100 epochs worked) and select with it. Rerun `cube_shift.py` / `history_test.py` on new models.
4. A near/low default start for the sim (`sim.palm_start` in `config/sim.yaml` is a far/high start today).
3. Optional sim work: tray at the real box's size; a physical grasp that can lift the cube.

Keep the models, `point_track.py` and `station.yaml` unchanged unless asked; put sim-only settings in `config/sim_*.yaml`.

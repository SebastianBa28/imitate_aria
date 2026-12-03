# Simulation (MuJoCo): Panda + ORCA v2

The robot station in MuJoCo, to test FK, IK and the control path without the robot. It runs in the uv env
(`uv sync` installs `mujoco`) and imports the deploy side's own code (`imitate_common`, `deploy.safety`,
`deploy.policies`), so what is tested is what runs on the robot.

```bash
uv run python packages/sim/teleop.py                              # viewer + sliders: flange x/y/z, ORCA wrist, open/close
uv run python packages/sim/teleop.py --joints                     # same, one slider per Franka joint (sim-only joint control)
uv run python packages/sim/teleop.py --ik                         # fingertips as the end effector: whole arm+hand IK
uv run python packages/sim/teleop.py --ik8                        # the policy's 8 keypoints: palm leads, fingertips during grasps
uv run python packages/sim/teleop.py --palm                       # rigid arm+forearm+palm moved by the palm triangle, fingers apart
uv run python packages/sim/check_model.py                         # kinematics checks (no physics), prints OK
uv run python packages/sim/run_sim.py --policy pick --viewer       # interactive viewer, real time
uv run python packages/sim/run_sim.py --policy demo --video demo.mp4
uv run python packages/sim/run_sim.py --policy replay --episode 20 --video ep20.mp4   # a demo's keypoints
```

## Recommended IK for the policy: palm triangle (`--palm`, `PalmTriangleHand`)

This is the inverse kinematics we plan to use with the trained policy. It takes the policy's 8 keypoints directly:
the wrist and index/pinky knuckle give the palm triangle, which the arm + ORCA forearm + palm follow as one rigid body
(Cartesian flange pose, as the real controller takes); the 5 fingertips go to the fingers, each solved on its own.
The ORCA wrist is held at -65 deg (palm level) and takes hand pitch first, the arm the rest. No weights to tune.
It also makes far more of the recorded demos reachable (74 % vs 41 % at wrist 0, see below). Try it with
`python3 packages/sim/teleop.py --palm`. Not yet wired into `PointTrackPolicy` (that still uses `RobotHand.solve`).

## Teleoperation (`teleop.py`)

Opens the MuJoCo viewer and a slider window (a separate process: Tk and the viewer in one process crash X11).
From the repo root with the `.venv` active (or `uv run python ...`). Closing either window quits.

| Mode | Command | Sliders | How the robot is driven |
|---|---|---|---|
| Cartesian (normal) | `python3 packages/sim/teleop.py` | flange x, y, z (pointing down), ORCA wrist, open/close | Like the real station: 10 Hz flange pose targets through `deploy.safety.ActionFilter` (workspace, 1 cm / 3 deg per tick, 2 cm max lead) to the Cartesian impedance controller; hand postures set directly. No IK. |
| Joints | `python3 packages/sim/teleop.py --joints` | the 7 Franka joints, ORCA wrist, open/close | Joint impedance controller (sim only: the real arm takes Cartesian poses), sliders rate-limited to 30 deg/s. |
| Fingertip IK | `python3 packages/sim/teleop.py --ik` | centre of the 5 fingertips x, y, z + roll, pitch, yaw; open/close | Whole-body IK (`imitate_common/arm_hand_ik.py`, AINA-style): the 5 fingertips are the only targets, all 24 joints solved together, solution sent as joint targets. Underdetermined on the ORCA: the arm moves when the hand closes, and arm and ORCA wrist share the pitch. |

| 8-keypoint IK | `python3 packages/sim/teleop.py --ik8` | palm x, y, z + roll, pitch, yaw; open/close; fingertip extra reach (cm); palm weight when grasping | Whole-body IK on the policy's 8 keypoints (`KeypointIK`): wrist + index/pinky knuckle pin the palm (the arm's end effector), fingertips pull the fingers. Weights follow the grasp blend (thumb to nearest fingertip, AINA's 5 cm rule): moving = palm leads, the arm holds while the hand opens/closes (< 1 mm); grasping = fingertips lead and arm + palm give way (with "extra reach" 2 cm: the arm moves ~12 mm at palm weight 0.3, ~4 mm at 1.0). Flange pose through `ActionFilter` to the Cartesian controller, as on the robot. |
| Palm triangle | `python3 packages/sim/teleop.py --palm` | palm-triangle centre x, y, z + roll, pitch, yaw (relative to a level palm); open/close | Arm + ORCA forearm + palm as one rigid body (`PalmTriangleHand`), no weights: the control point is the centroid of wrist + index/pinky knuckle, the ORCA wrist is held at -65 deg (palm level with the forearm angled down), the flange pose follows rigidly through `ActionFilter` to the Cartesian controller. Each finger solved on its own from its fingertip target (`HandIK`). Starts with the palm level at (0.55, 0, 0.20). Pitch (about the palm's index-pinky axis, + = fingertips down) goes to the ORCA wrist first and to the arm past the wrist's range: from level, fingertips down 0..+100 deg is all wrist (the flange does not turn), fingertips up is all arm (-65 is the wrist's limit). |

Markers: orange = slider target, yellow = command sent this tick (Cartesian); green = fingertip targets (IK modes);
blue = palm targets (`--ik8`).

## What is in the scene (`sim/model.py`)

- Panda and ORCA built joint by joint from `imitate_common/assets/{panda_right,orcahand_v2_right}.urdf` (the URDFs
  the IK and the dashboard use). Meshes: copies of rwr_system's `src/viz/models` (`sim/assets/meshes`).
- Glue: flange `right_link8` -> adapter plate (`station.yaml arm.T_flange_mount`, 8 mm, 45 deg yaw) -> ORCA `mount`.
- Sites: `flange`, `palm`, `<finger>_tip`, `index_knuckle`, `pinky_knuckle` (= the policy's 8 keypoints).
- Table top at the calibrated board plane, cameras `oak`/`oak_1` from `calib.json`, plus `overview`.
- A cube (`obj_0`) and an open tray (`obj_1`), free bodies, in `vision.prompts` order. Sizes are guesses.

## Control (`sim/robot.py`, `sim/runner.py`)

- Arm: Cartesian impedance on the flange pose target, like the Franka controller (`/right/arm/end_effector_pose_cmd`).
  The gains (400 N/m, 30 Nm/rad) are guesses: the NUC's are unknown.
- Hand: one force-limited position servo per joint (stand-in for the Feetech motors).
- Loop = policy_node's: policy at `policy.hz` -> `deploy.safety.ActionFilter` (ROMs, workspace, step limits,
  2 cm max lead from the measured pose in Live) -> commands. `--preview` filters without moving.

## Whole-body IK (`imitate_common/arm_hand_ik.py`)

AINA's "full arm-hand IK": the 5 fingertips (base frame) are the only targets, all 24 joints (7 arm + 17 ORCA, wrist
included) are solved together (Levenberg-Marquardt, limits, posture cost towards `q_rest`, warm start). Checked: FK
equals `RobotHand.keypoints`, analytic Jacobian equals finite differences, warm-started round trips < 0.1 mm in a few
iterations (~1-10 ms); cold starts far away can end in a local minimum. Tests: `packages/common/tests/test_arm_hand_ik.py`.
`teleop.py --ik` drives it with sliders (fingertip-group centre + roll/pitch/yaw, open/close) and sends the solution
as joint targets; on the robot the arm would get `flange_pose(q)` instead. `RobotHand.solve` (palm from wrist +
knuckles, fingers separately) is still what `PointTrackPolicy` uses.

## 8-keypoint IK (`imitate_common/arm_hand_ik.py`, `KeypointIK`)

The same 24-joint solver with the policy's 8 keypoints as targets, one weight each (`keypoint_weights(grasp_blend)`).
Knuckles are matched to the ORCA's MCP joints, which move with abduction (handled; `RobotHand.solve`'s palm frame
was not). Posture costs: arm 1e-5, fingers 1e-6 (higher drags the arm when the hand closes, 1e-7 is unstable), ORCA
wrist 1e-3 (the arm takes the pitch); a penalty keeps the arm joints out of the last 0.15 rad of their range. The
fingers are seeded with `HandIK` in the palm frame of the targets: the whole-body solve alone stalls on a straight
(singular) finger, e.g. the thumb when the hand opens. Tests in `test_arm_hand_ik.py` (closing keeps the flange
within 1 mm, grasp weights let the arm reach fingertips the fingers cannot). Not yet used by `PointTrackPolicy`.

## Palm triangle (`imitate_common/hand_points.py`, `PalmTriangleHand`)

The split approach with the palm triangle as the arm's control frame: centroid of the wrist and index/pinky knuckle
keypoints, axes from `transforms.wrist_frame` on them; on the ORCA taken at zero abduction, so fixed in the palm.
`solve(8 keypoints)` -> flange pose that holds the triangle there (ORCA wrist fixed at `wrist_deg`, default -65) +
each finger by `HandIK` in that palm frame. Round trip exact without abduction, ~1 mm flange offset with free
abduction (the wrist-origin frame of `RobotHand.solve`: ~4 mm). Tests: `packages/common/tests/test_palm_triangle.py`.

Pitch split (`split_pitch`, `flange_for(T, wrist_q)`): the ORCA wrist turns the palm about its own index-pinky axis, so a pitch about that axis goes to the wrist as far as its range allows (-65..+35 deg) and the rest stays in the flange pose for the arm; tested in the sim: +40 / +100 deg = wrist only (flange turns 0.0 deg), -30 deg = arm only (flange turns 30 deg).

Why -65 deg: a level palm is 0.3-0.7 rad from the Panda's joint limits over most of the table at -65, at or past the
limits at 0. On the 54 robot-frame demos (300 random frames), the flange the demo implies is inside `arm.workspace`
26 % / 34 % / 56 % and reachable by the Panda 41 % / 48 % / 74 % at wrist 0 / -30 / -65 deg.

The sim's ORCA wrist servo is stiffer than the fingers' (it carries the palm and fingers on a lever; with the finger
gains it sagged ~10 deg).

## Checks (`check_model.py`)

1. MuJoCo flange == `Panda.fk` (exact). 2. MuJoCo keypoints == `RobotHand.keypoints` (< 0.1 um).
3. IK round trip: keypoints -> `RobotHand.solve` -> same flange and fingertips. Exact with finger abduction at 0.
   With free abduction the flange lands ~4 mm off (max ~15 mm): the palm frame comes from the index/pinky knuckles
   (MCP joints), which move with abduction on the ORCA. That is a property of `hand_points`, not of the sim.
4. `Panda.ik` reach over the workspace (single seed, palm down +-15 deg): ~75 % of random poses.

## Known so far

- `pick` (scripted keypoints through `RobotHand.solve`) reaches the cube and moves over the tray. Grasping is not
  tuned: the cube is not held yet.
- `replay` shows the reachability problem from CLAUDE.md: demo keypoints imply a horizontal hand with the flange
  behind it, outside `arm.workspace`. The filter clips, and the arm stalls at the 2 cm max lead.

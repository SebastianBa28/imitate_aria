# Simulation (MuJoCo): Panda + ORCA v2

The robot station in MuJoCo, to test FK, IK and the control path without the robot. It runs in the uv env
(`uv sync` installs `mujoco`) and imports the deploy side's own code (`imitate_common`, `deploy.safety`,
`deploy.policies`), so what is tested is what runs on the robot.

```bash
uv run python packages/sim/teleop.py                              # viewer + sliders: flange x/y/z, ORCA wrist, open/close
uv run python packages/sim/teleop.py --joints                     # same, one slider per Franka joint (sim-only joint control)
uv run python packages/sim/teleop.py --ik                         # fingertips as the end effector: whole arm+hand IK
uv run python packages/sim/check_model.py                         # kinematics checks (no physics), prints OK
uv run python packages/sim/run_sim.py --policy pick --viewer       # interactive viewer, real time
uv run python packages/sim/run_sim.py --policy demo --video demo.mp4
uv run python packages/sim/run_sim.py --policy replay --episode 20 --video ep20.mp4   # a demo's keypoints
```

## Teleoperation (`teleop.py`)

Opens the MuJoCo viewer and a slider window (a separate process: Tk and the viewer in one process crash X11).
From the repo root with the `.venv` active (or `uv run python ...`). Closing either window quits.

| Mode | Command | Sliders | How the robot is driven |
|---|---|---|---|
| Cartesian (normal) | `python3 packages/sim/teleop.py` | flange x, y, z (pointing down), ORCA wrist, open/close | Like the real station: 10 Hz flange pose targets through `deploy.safety.ActionFilter` (workspace, 1 cm / 3 deg per tick, 2 cm max lead) to the Cartesian impedance controller; hand postures set directly. No IK. |
| Joints | `python3 packages/sim/teleop.py --joints` | the 7 Franka joints, ORCA wrist, open/close | Joint impedance controller (sim only: the real arm takes Cartesian poses), sliders rate-limited to 30 deg/s. |
| Fingertip IK | `python3 packages/sim/teleop.py --ik` | centre of the 5 fingertips x, y, z + roll, pitch, yaw; open/close | Whole-body IK (`imitate_common/arm_hand_ik.py`, AINA-style): the 5 fingertips are the only targets, all 24 joints solved together, solution sent as joint targets. Underdetermined on the ORCA: the arm moves when the hand closes, and arm and ORCA wrist share the pitch. |

Markers: orange = slider target, yellow = command sent this tick (Cartesian); green = fingertip targets (IK).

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

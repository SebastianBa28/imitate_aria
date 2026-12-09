# Human ↔ ORCA retargeting

The policy is trained on human keypoints only; retargeting sits at its edges at deploy time. The code is in
`packages/common/imitate_common/` (numpy only, usable from deploy):

- `retarget.py`: `HumanToOrca` (8 human keypoints → 17 ORCA joints, human-like postures), `orca_to_human`
  (ORCA joints → the 8 keypoints at human size), `fit_scaler`, `OneEuro`, `RetargetStats`.
- `human_hand.py`: Aria's 21 landmarks → our 8 keypoints, finger lengths, and the human's joint angles in ORCA
  conventions (`AngleMap`).
- `hand_points.HandScaler` now also takes the human's knuckle positions (`knuckles_human`); `hand_ik.HandIK` takes
  custom limits and a per-call posture reference (both backwards compatible).

This folder has the tools:

| file | run with | what |
|---|---|---|
| `aria_hands.py` | `uv run python …` | right-hand landmarks from a `.vrs` or the glasses (`--live`) as JSON lines, or `--save x.npz` |
| `retarget_viz.py` | `micromamba run -n ros_env python …` | live/replay → retarget → ORCA in RViz (domain 43, refuses 7) |
| `report.py` | `uv run python …` | fingertip error, joint limits, naturalness on recordings |
| `hand_scale.json` | | the operator's fitted hand scale (default for `retarget_viz.py`) |
| `thumb_prior.py` | `uv run python …` | builds `thumb_prior.json` (the thumb lookup, below) from recordings with 21 landmarks; `--eval` checks it |
| `thumb_prior.json` | | tip target → thumb posture, from the Nov 20 demos, `ziad_batch` and two live sessions (Dec 9) |

```bash
# from the repo root
micromamba run -n ros_env python packages/retarget/retarget_viz.py --live                       # glasses on
micromamba run -n ros_env python packages/retarget/retarget_viz.py --live --compare prior+curl penalty synergy --record raw_data/retarget/x.npz
micromamba run -n ros_env python packages/retarget/retarget_viz.py --vrs raw_data/demo.vrs --loop --baseline
uv run python packages/retarget/report.py raw_data/*.vrs --save-scale packages/retarget/hand_scale.json
```

In RViz (fixed frame = ORCA palm) the human hand is drawn beside the ORCA (orange), the scaled fingertip targets on
it (green), and a line shows per-finger tip error and the joints at a limit. `--baseline` adds the old plain
fingertip IK as a grey hand. `--angles` adds the 21-landmark angle pull (d). `--fit` refits the hand scale on the
first 2 s (another person's hand). Closing RViz stops everything; Ctrl-C prints the statistics.

## How HumanToOrca keeps postures human

1. **Palm frame** from wrist + index/pinky knuckles (as before), so the wrist pose is the arm's business.
2. **Knuckle-anchored scaling**: each fingertip is mapped relative to the *human's own* knuckle (median position in
   the palm frame, fitted from the 21 landmarks) onto the ORCA's knuckle, scaled by finger length. This was the
   biggest fix: anchoring at the scaled ORCA knuckle (old `HandScaler`) put index targets too far (ORCA straightened
   its PIP: median 3° vs the human's 35°) and middle/ring targets too close (knuckles bent backwards).
3. **Human ranges** (`HUMAN_ROM_DEG`) inside the ORCA's: no backwards PIP, knuckles ≤15° hyperextended, the spread
   a human hand shows (1st–99th percentile of the operator's angles + margin).
4. **Posture pulls** added into HandIK's posture term: towards a relaxed rest (`REST_DEG`, the operator's medians),
   a strong pull of a *bent* finger's spread to rest (a curled finger past the ORCA's 107° PIP otherwise swings
   sideways to shave off tip error: the pinky went to −19° where the human was at +14°), towards the previous frame
   (smoothness), and optionally towards the human's measured angles (d).

Only (d) needs the 21 landmarks; the deploy path (policy output = 8 keypoints) uses 1–4.

## The thumb (Dec 9)

The ORCA thumb has 4 joints for a 3-D tip, so the tip alone leaves its posture open. Two findings:

- **Aria's thumb skeleton is nearly flat**: MCP 8–18°, IP ~10° flexed wherever the tip is, in every recording. Aria
  also fits one fixed hand skeleton (palm 83.5 mm, identical finger lengths in the Nov 20 demos, `ziad_batch` and the
  54 HF episodes), so `hand_scale.json` fits everyone; only postures differ.
- Copying the human thumb (aiming the ORCA's phalanges along landmarks 6 → 7 → 0, `Weights.thumb_bones`, used
  whenever 21 landmarks are given) keeps `thumb_cmc` off its −45° stop but gives a flat thumb, which presses its pad
  flat on a cube. Matching joint *positions* instead fails (the ORCA's thumb proportions differ).

What runs on 8 keypoints (`retarget_viz.py` default, method `prior+curl` = "A+B"):
`HumanToOrca(scaler, Weights(thumb_prior=1e-3), thumb_prior=ThumbPrior.load(...), thumb_curl=ThumbCurl())`:
the lookup (`ThumbPrior`, Gaussian-kernel average over recorded tip targets) holds `thumb_cmc`/`thumb_abd`, and
`ThumbCurl` pulls `thumb_mcp`/`thumb_dip` towards 50° as the tip moves in front of the palm (opposition = tip y from
55 to 85 mm). `thumb_abd`'s range is the ORCA's full −18..55° (−10 stopped a grasping thumb in 7 % of live frames).

Yannick's 54 HF episodes (3036 frames), thumb only:

| method (`--compare` name) | tip error p50 / p90 | curl when opposing (mcp / dip) | `thumb_cmc` at −45° |
|---|---|---|---|
| no prior (`none`) | 0.7 / 4.7 mm | 10° / 8° | 25 % |
| A: data lookup only (`prior`) | 2.2 / 5.4 mm | 19° / 1° (flat) | 13 % |
| B: curl penalty only (`penalty`, 40°) | 5.5 / 9.2 mm | 30° / 30° | 31 % |
| C: curl locked, base reaches the tip (`synergy`, 30°) | 6.5 / 16.8 mm | 30° / 29° (locked) | 24 % |
| **A+B** (`prior+curl`) | 5.8 / 10.4 mm | 30° / 34° | 4 % |

A curled thumb is shorter than Aria's flat one, so it can't reach the policy's thumb target exactly: B swings the
base onto its stop to try, C misses; A+B keeps the base and accepts ~6 mm. `ThumbCurl.closed` trades curl for tip
error (40°: 24/28° curl, 5.0 mm).

## Report (6 Aria demos, Nov 20, 1636 frames with a right hand)

`report.py` on `taskx/imitate-task-x/aria/data/demo{8,9,11,12,13,14}*.vrs` with `hand_scale.json`
(palm 0.92, fingers 0.85/0.93/1.02/0.96/0.96 of the ORCA's). Tip errors in human mm. "vs human" = median
|ORCA joint − the human's own angle| (fingers; the thumb can't be measured from Aria's landmarks).

| | baseline (old IK, old scaling) | baseline (old IK, new scaling) | human (8 kp) | human + 21 lm (before the thumb fix) |
|---|---|---|---|---|
| tip error median (T/I/M/R/P) | 9.1/2.1/0.0/0.0/0.0 | 0/0/0/0/0 | 0.1/0.1/0.0/0.0/0.1 | 0.1/0.1/0.1/0.1/0.2 |
| tip error p90 | 11/10/13/4/5 | 0.1/7.3/12.7/5.3/4.1 | 0.5/7.5/13.5/7.5/6.3 | 0.6/7.5/13.5/7.4/6.3 |
| vs human, abd / mcp / pip (°) | 7.2 / 8.5 / 14.7 | 4.2 / 1.1 / 2.4 | 4.0 / 1.1 / 2.4 | 4.0 / 1.1 / 2.2 |
| spread joints at a limit | 10–21 % each | 11–16 % each (ORCA ROM) | 0.1–1.2 % | 0.1–0.9 % |
| frames with any joint at a limit | 65 % | 24 % | 30 % | 36 % |
| hyperextended knuckle/PIP (< −3°) | 62 % | 31 % | 31 % | 31 % (human itself: 30 %) |
| mean joint step per frame | 1.14° | 1.21° | 1.05° | 1.05° |

Remaining limit hits are the ORCA's hardware, not the human range: PIP at 107° in tight fists (11–15 % per finger,
the human curls to ~120–145°; tip error p90 there is 7–14 mm) and thumb CMC at its −45° minimum (8 %).
The thumb CMC (its base joint) moves the tip most per degree, so the solver used to swing it first and park it on a
−35° stop (17 % of frames), popping off it; its range is now the ORCA's full −45° and `Weights.thumb_base_smooth`
damps it. Pulling it to rest as well (`thumb_base_rest`) made the upper thumb joints bend backwards instead. With the
fingers' 3 joints for a 3-D tip, a good fingertip fit already fixes the posture once the targets are anchored right;
the pulls matter where the tip can't be reached (fists), for the thumb's spare joint, and for jitter.

## Not done / open

- The thumb's curl is imposed (Aria doesn't see it); check it on the real hand grasping the cube.
- `--live` is written against Meta's `device_streaming.py` sample but not tried with the glasses yet.
- The deploy side (`RobotHand`, sim keypoint sites, `PalmTriangleHand`) still uses the old `HandScaler` anchoring and
  knuckles that move with abduction (`orca_keypoints(palm_fixed_knuckles=False)`). Switching them to
  `retarget.HumanToOrca` / `orca_to_human` changes what the trained policy sees in the sim: not done without a check.
- Thumb naturalness is only judged by eye (no CMC landmark); `HUMAN_ROM_DEG` thumb values are trimmed ORCA ranges.
- `hand_scale.json` is the Nov 20 demos' operator; the policy's training data (robot-frame dataset) should use the
  scale of whoever recorded it.

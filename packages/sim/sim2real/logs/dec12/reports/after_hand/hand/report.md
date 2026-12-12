# hand: robot vs sim (hand_real.npz / hand_sim.npz)

| metric | robot | sim | gap | threshold | pass | unit |
|---|---|---|---|---|---|---|
| flange position RMS |  |  | 4.81 | 3.00 | **no** | mm (sim vs robot) |
| flange rotation RMS |  |  | 2.28 | 1.50 | **no** | deg |
| arm joints RMS |  |  | 0.83 | 3.00 | yes | deg |
| hand joints RMS |  |  | 1.47 | 3.00 | yes | deg |
|   worst hand joints |  |  |  |  |  | index_mcp 3.9, index_pip 2.3, middle_mcp 1.6 |
| ROM thumb_cmc upper | 30.25 | 31.61 | 1.36 | 3.00 | yes | deg |
| ROM thumb_cmc lower | -42.25 | -43.61 | 1.36 | 3.00 | yes | deg |
| ROM thumb_abd upper | 52.79 | 53.53 | 0.73 | 3.00 | yes | deg |
| ROM thumb_abd lower | -15.58 | -16.89 | 1.31 | 3.00 | yes | deg |
| ROM thumb_mcp upper | 83.01 | 83.14 | 0.14 | 3.00 | yes | deg |
| ROM thumb_mcp lower | -21.94 | -23.95 | 2.02 | 3.00 | yes | deg |
| ROM thumb_dip upper | 104.11 | 106.00 | 1.89 | 3.00 | yes | deg |
| ROM thumb_dip lower | -13.22 | -14.00 | 0.78 | 3.00 | yes | deg |
| ROM index_abd upper | 28.80 | 28.85 | 0.04 | 3.00 | yes | deg |
| ROM index_abd lower | -20.22 | -23.82 | 3.61 | 3.00 | **no** | deg |
| ROM index_mcp upper | 97.05 | 98.77 | 1.71 | 3.00 | yes | deg |
| ROM index_mcp lower | -21.25 | -23.53 | 2.28 | 3.00 | yes | deg |
| ROM index_pip upper | 103.31 | 106.00 | 2.69 | 3.00 | yes | deg |
| ROM index_pip lower | -11.00 | -14.00 | 3.00 | 3.00 | **no** | deg |
| ROM middle_abd upper | 5.99 | 6.55 | 0.56 | 3.00 | yes | deg |
| ROM middle_abd lower | -7.76 | -8.35 | 0.59 | 3.00 | yes | deg |
| ROM middle_mcp upper | 97.35 | 98.81 | 1.46 | 3.00 | yes | deg |
| ROM middle_mcp lower | -20.85 | -23.62 | 2.77 | 3.00 | yes | deg |
| ROM middle_pip upper | 103.11 | 106.00 | 2.89 | 3.00 | yes | deg |
| ROM middle_pip lower | -11.65 | -14.00 | 2.35 | 3.00 | yes | deg |
| ROM ring_abd upper | 9.49 | 9.70 | 0.21 | 3.00 | yes | deg |
| ROM ring_abd lower | -3.16 | -3.47 | 0.31 | 3.00 | yes | deg |
| ROM ring_mcp upper | 96.26 | 98.86 | 2.60 | 3.00 | yes | deg |
| ROM ring_mcp lower | -20.59 | -20.65 | 0.06 | 3.00 | yes | deg |
| ROM ring_pip upper | 104.72 | 106.00 | 1.28 | 3.00 | yes | deg |
| ROM ring_pip lower | -11.69 | -14.00 | 2.31 | 3.00 | yes | deg |
| ROM pinky_abd upper | 27.01 | 28.91 | 1.90 | 3.00 | yes | deg |
| ROM pinky_abd lower | -27.01 | -28.89 | 1.88 | 3.00 | yes | deg |
| ROM pinky_mcp upper | 98.22 | 98.83 | 0.62 | 3.00 | yes | deg |
| ROM pinky_mcp lower | -21.63 | -23.69 | 2.06 | 3.00 | yes | deg |
| ROM pinky_pip upper | 102.51 | 106.00 | 3.49 | 3.00 | **no** | deg |
| ROM pinky_pip lower | -12.70 | -14.00 | 1.30 | 3.00 | yes | deg |
| ROM wrist upper | 34.87 | 35.91 | 1.04 | 3.00 | yes | deg |
| ROM wrist lower | -49.02 | -49.72 | 0.70 | 3.00 | yes | deg |
| step thumb_cmc delay | 0.08 | 0.09 | 0.01 | 0.02 | yes | s |
| step thumb_cmc rise | 0.09 | 0.10 | 0.11 | 0.20 | yes | rel |
| step thumb_cmc overshoot | 0.06 | 0.05 | 0.01 | 3.00 | yes | deg |
| step thumb_cmc sse | 0.05 | 0.07 | 0.02 | 2.00 | yes | deg |
| step thumb_abd delay | 0.08 | 0.08 | 0.00 | 0.02 | yes | s |
| step thumb_abd rise | 0.13 | 0.15 | 0.15 | 0.20 | yes | rel |
| step thumb_abd overshoot | 0.00 | 0.18 | 0.18 | 3.00 | yes | deg |
| step thumb_abd sse | 0.79 | 0.43 | 0.36 | 2.00 | yes | deg |
| step thumb_mcp delay | 0.08 | 0.08 | 0.00 | 0.02 | yes | s |
| step thumb_mcp rise | 0.11 | 0.13 | 0.18 | 0.20 | yes | rel |
| step thumb_mcp overshoot | 0.00 | 0.11 | 0.11 | 3.00 | yes | deg |
| step thumb_mcp sse | 0.23 | 0.19 | 0.04 | 2.00 | yes | deg |
| step thumb_dip delay | 0.08 | 0.09 | 0.01 | 0.02 | yes | s |
| step thumb_dip rise | 0.11 | 0.12 | 0.09 | 0.20 | yes | rel |
| step thumb_dip overshoot | 0.00 | 0.00 | 0.00 | 3.00 | yes | deg |
| step thumb_dip sse | 0.35 | 0.00 | 0.35 | 2.00 | yes | deg |
| step index_abd delay | 0.09 | 0.09 | 0.00 | 0.02 | yes | s |
| step index_abd rise | 0.11 | 0.12 | 0.09 | 0.20 | yes | rel |
| step index_abd overshoot | 0.00 | 0.08 | 0.08 | 3.00 | yes | deg |
| step index_abd sse | 0.13 | 0.09 | 0.03 | 2.00 | yes | deg |
| step index_mcp delay | 0.09 | 0.09 | 0.00 | 0.02 | yes | s |
| step index_mcp rise | 0.12 | 0.14 | 0.12 | 0.20 | yes | rel |
| step index_mcp overshoot | 0.00 | 0.21 | 0.21 | 3.00 | yes | deg |
| step index_mcp sse | 0.28 | 0.41 | 0.14 | 2.00 | yes | deg |
| step index_pip delay | 0.01 | 0.08 | 0.08 | 0.02 | **no** | s |
| step index_pip rise | 0.33 | 0.34 | 0.03 | 0.20 | yes | rel |
| step index_pip overshoot | 0.00 | 0.00 | 0.00 | 3.00 | yes | deg |
| step index_pip sse | 1.48 | 0.08 | 1.41 | 2.00 | yes | deg |
| step middle_abd delay | 0.04 | 0.08 | 0.04 | 0.02 | **no** | s |
| step middle_abd rise | 0.19 | 0.17 | 0.13 | 0.20 | yes | rel |
| step middle_abd overshoot | 0.00 | 0.00 | 0.00 | 3.00 | yes | deg |
| step middle_abd sse | 1.00 | 0.01 | 0.99 | 2.00 | yes | deg |
| step middle_mcp delay | 0.08 | 0.08 | 0.00 | 0.02 | yes | s |
| step middle_mcp rise | 0.15 | 0.16 | 0.10 | 0.20 | yes | rel |
| step middle_mcp overshoot | 0.00 | 0.15 | 0.15 | 3.00 | yes | deg |
| step middle_mcp sse | 0.79 | 0.34 | 0.46 | 2.00 | yes | deg |
| step middle_pip delay | 0.04 | 0.08 | 0.04 | 0.02 | **no** | s |
| step middle_pip rise | 0.24 | 0.23 | 0.06 | 0.20 | yes | rel |
| step middle_pip overshoot | 0.00 | 0.00 | 0.00 | 3.00 | yes | deg |
| step middle_pip sse | 1.33 | 0.01 | 1.33 | 2.00 | yes | deg |
| step ring_abd delay | 0.01 | 0.08 | 0.07 | 0.02 | **no** | s |
| step ring_abd rise | 0.22 | 0.13 | 0.41 | 0.20 | **no** | rel |
| step ring_abd overshoot | 0.00 | 0.00 | 0.00 | 3.00 | yes | deg |
| step ring_abd sse | 1.51 | 0.49 | 1.02 | 2.00 | yes | deg |
| step ring_mcp delay | 0.08 | 0.08 | 0.00 | 0.02 | yes | s |
| step ring_mcp rise | 0.16 | 0.19 | 0.21 | 0.20 | **no** | rel |
| step ring_mcp overshoot | 0.00 | 0.11 | 0.11 | 3.00 | yes | deg |
| step ring_mcp sse | 1.01 | 0.25 | 0.76 | 2.00 | yes | deg |
| step ring_pip delay | 0.08 | 0.09 | 0.01 | 0.02 | yes | s |
| step ring_pip rise | 0.12 | 0.14 | 0.16 | 0.20 | yes | rel |
| step ring_pip overshoot | 0.00 | 0.00 | 0.00 | 3.00 | yes | deg |
| step ring_pip sse | 0.59 | 0.00 | 0.59 | 2.00 | yes | deg |
| step pinky_abd delay | 0.08 | 0.08 | 0.01 | 0.02 | yes | s |
| step pinky_abd rise | 0.13 | 0.13 | 0.04 | 0.20 | yes | rel |
| step pinky_abd overshoot | 0.00 | 0.01 | 0.01 | 3.00 | yes | deg |
| step pinky_abd sse | 0.66 | 0.06 | 0.60 | 2.00 | yes | deg |
| step pinky_mcp delay | 0.08 | 0.08 | 0.00 | 0.02 | yes | s |
| step pinky_mcp rise | 0.12 | 0.12 | 0.00 | 0.20 | yes | rel |
| step pinky_mcp overshoot | 0.01 | 0.14 | 0.13 | 3.00 | yes | deg |
| step pinky_mcp sse | 0.32 | 0.28 | 0.04 | 2.00 | yes | deg |
| step pinky_pip delay | 0.03 | 0.08 | 0.05 | 0.02 | **no** | s |
| step pinky_pip rise | 0.19 | 0.18 | 0.05 | 0.20 | yes | rel |
| step pinky_pip overshoot | 0.00 | 0.00 | 0.00 | 3.00 | yes | deg |
| step pinky_pip sse | 0.93 | 0.00 | 0.93 | 2.00 | yes | deg |
| rest current rest t=0s |  |  |  |  |  | max |I| 702 mA (wrist) |

90 / 102 checks pass.

![arm](arm.png)

![hand](hand.png)
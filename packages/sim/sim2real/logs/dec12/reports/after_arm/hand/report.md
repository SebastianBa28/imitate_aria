# hand: robot vs sim (hand_real.npz / hand_sim.npz)

| metric | robot | sim | gap | threshold | pass | unit |
|---|---|---|---|---|---|---|
| flange position RMS |  |  | 4.81 | 3.00 | **no** | mm (sim vs robot) |
| flange rotation RMS |  |  | 2.28 | 1.50 | **no** | deg |
| arm joints RMS |  |  | 0.83 | 3.00 | yes | deg |
| hand joints RMS |  |  | 2.59 | 3.00 | yes | deg |
|   worst hand joints |  |  |  |  |  | index_mcp 4.9, index_pip 3.9, middle_mcp 3.4 |
| ROM thumb_cmc upper | 30.25 | 31.65 | 1.41 | 3.00 | yes | deg |
| ROM thumb_cmc lower | -42.25 | -43.66 | 1.41 | 3.00 | yes | deg |
| ROM thumb_abd upper | 52.79 | 53.47 | 0.68 | 3.00 | yes | deg |
| ROM thumb_abd lower | -15.58 | -16.87 | 1.29 | 3.00 | yes | deg |
| ROM thumb_mcp upper | 83.01 | 98.86 | 15.85 | 3.00 | **no** | deg |
| ROM thumb_mcp lower | -21.94 | -23.97 | 2.04 | 3.00 | yes | deg |
| ROM thumb_dip upper | 104.11 | 106.00 | 1.89 | 3.00 | yes | deg |
| ROM thumb_dip lower | -13.22 | -14.00 | 0.78 | 3.00 | yes | deg |
| ROM index_abd upper | 28.80 | 28.90 | 0.10 | 3.00 | yes | deg |
| ROM index_abd lower | -20.22 | -23.89 | 3.67 | 3.00 | **no** | deg |
| ROM index_mcp upper | 97.05 | 98.86 | 1.81 | 3.00 | yes | deg |
| ROM index_mcp lower | -21.25 | -23.73 | 2.48 | 3.00 | yes | deg |
| ROM index_pip upper | 103.31 | 106.00 | 2.69 | 3.00 | yes | deg |
| ROM index_pip lower | -11.00 | -14.00 | 3.00 | 3.00 | **no** | deg |
| ROM middle_abd upper | 5.99 | 25.91 | 19.92 | 3.00 | **no** | deg |
| ROM middle_abd lower | -7.76 | -25.88 | 18.12 | 3.00 | **no** | deg |
| ROM middle_mcp upper | 97.35 | 98.85 | 1.50 | 3.00 | yes | deg |
| ROM middle_mcp lower | -20.85 | -23.70 | 2.85 | 3.00 | yes | deg |
| ROM middle_pip upper | 103.11 | 106.00 | 2.89 | 3.00 | yes | deg |
| ROM middle_pip lower | -11.65 | -14.00 | 2.35 | 3.00 | yes | deg |
| ROM ring_abd upper | 9.49 | 25.90 | 16.41 | 3.00 | **no** | deg |
| ROM ring_abd lower | -3.16 | -25.88 | 22.72 | 3.00 | **no** | deg |
| ROM ring_mcp upper | 96.26 | 98.85 | 2.59 | 3.00 | yes | deg |
| ROM ring_mcp lower | -20.59 | -23.70 | 3.11 | 3.00 | **no** | deg |
| ROM ring_pip upper | 104.72 | 106.00 | 1.28 | 3.00 | yes | deg |
| ROM ring_pip lower | -11.69 | -14.00 | 2.31 | 3.00 | yes | deg |
| ROM pinky_abd upper | 27.01 | 28.90 | 1.89 | 3.00 | yes | deg |
| ROM pinky_abd lower | -27.01 | -28.88 | 1.87 | 3.00 | yes | deg |
| ROM pinky_mcp upper | 98.22 | 98.88 | 0.66 | 3.00 | yes | deg |
| ROM pinky_mcp lower | -21.63 | -23.77 | 2.14 | 3.00 | yes | deg |
| ROM pinky_pip upper | 102.51 | 106.00 | 3.49 | 3.00 | **no** | deg |
| ROM pinky_pip lower | -12.70 | -14.00 | 1.30 | 3.00 | yes | deg |
| ROM wrist upper | 34.87 | 35.91 | 1.04 | 3.00 | yes | deg |
| ROM wrist lower | -49.02 | -55.00 | 5.98 | 3.00 | **no** | deg |
| step thumb_cmc delay | 0.08 | 0.03 | 0.05 | 0.02 | **no** | s |
| step thumb_cmc rise | 0.09 | 0.06 | 0.33 | 0.20 | **no** | rel |
| step thumb_cmc overshoot | 0.06 | 1.55 | 1.50 | 3.00 | yes | deg |
| step thumb_cmc sse | 0.05 | 0.06 | 0.01 | 2.00 | yes | deg |
| step thumb_abd delay | 0.08 | 0.03 | 0.05 | 0.02 | **no** | s |
| step thumb_abd rise | 0.13 | 0.06 | 0.54 | 0.20 | **no** | rel |
| step thumb_abd overshoot | 0.00 | 2.35 | 2.35 | 3.00 | yes | deg |
| step thumb_abd sse | 0.79 | 0.48 | 0.30 | 2.00 | yes | deg |
| step thumb_mcp delay | 0.08 | 0.02 | 0.06 | 0.02 | **no** | s |
| step thumb_mcp rise | 0.11 | 0.06 | 0.45 | 0.20 | **no** | rel |
| step thumb_mcp overshoot | 0.00 | 2.29 | 2.29 | 3.00 | yes | deg |
| step thumb_mcp sse | 0.23 | 0.12 | 0.11 | 2.00 | yes | deg |
| step thumb_dip delay | 0.08 | 0.03 | 0.05 | 0.02 | **no** | s |
| step thumb_dip rise | 0.11 | 0.06 | 0.45 | 0.20 | **no** | rel |
| step thumb_dip overshoot | 0.00 | 2.28 | 2.28 | 3.00 | yes | deg |
| step thumb_dip sse | 0.35 | 0.00 | 0.35 | 2.00 | yes | deg |
| step index_abd delay | 0.09 | 0.03 | 0.06 | 0.02 | **no** | s |
| step index_abd rise | 0.11 | 0.06 | 0.45 | 0.20 | **no** | rel |
| step index_abd overshoot | 0.00 | 2.35 | 2.35 | 3.00 | yes | deg |
| step index_abd sse | 0.13 | 0.06 | 0.07 | 2.00 | yes | deg |
| step index_mcp delay | 0.09 | 0.03 | 0.06 | 0.02 | **no** | s |
| step index_mcp rise | 0.12 | 0.06 | 0.52 | 0.20 | **no** | rel |
| step index_mcp overshoot | 0.00 | 2.31 | 2.31 | 3.00 | yes | deg |
| step index_mcp sse | 0.28 | 0.24 | 0.03 | 2.00 | yes | deg |
| step index_pip delay | 0.01 | 0.02 | 0.02 | 0.02 | yes | s |
| step index_pip rise | 0.33 | 0.06 | 0.82 | 0.20 | **no** | rel |
| step index_pip overshoot | 0.00 | 2.28 | 2.28 | 3.00 | yes | deg |
| step index_pip sse | 1.48 | 0.00 | 1.48 | 2.00 | yes | deg |
| step middle_abd delay | 0.04 | 0.03 | 0.01 | 0.02 | yes | s |
| step middle_abd rise | 0.19 | 0.06 | 0.69 | 0.20 | **no** | rel |
| step middle_abd overshoot | 0.00 | 2.36 | 2.36 | 3.00 | yes | deg |
| step middle_abd sse | 1.00 | 0.03 | 0.97 | 2.00 | yes | deg |
| step middle_mcp delay | 0.08 | 0.02 | 0.06 | 0.02 | **no** | s |
| step middle_mcp rise | 0.15 | 0.06 | 0.60 | 0.20 | **no** | rel |
| step middle_mcp overshoot | 0.00 | 2.31 | 2.31 | 3.00 | yes | deg |
| step middle_mcp sse | 0.79 | 0.26 | 0.53 | 2.00 | yes | deg |
| step middle_pip delay | 0.04 | 0.03 | 0.01 | 0.02 | yes | s |
| step middle_pip rise | 0.24 | 0.06 | 0.75 | 0.20 | **no** | rel |
| step middle_pip overshoot | 0.00 | 2.28 | 2.28 | 3.00 | yes | deg |
| step middle_pip sse | 1.33 | 0.00 | 1.33 | 2.00 | yes | deg |
| step ring_abd delay | 0.01 | 0.03 | 0.02 | 0.02 | **no** | s |
| step ring_abd rise | 0.22 | 0.06 | 0.73 | 0.20 | **no** | rel |
| step ring_abd overshoot | 0.00 | 2.36 | 2.36 | 3.00 | yes | deg |
| step ring_abd sse | 1.51 | 0.03 | 1.48 | 2.00 | yes | deg |
| step ring_mcp delay | 0.08 | 0.03 | 0.05 | 0.02 | **no** | s |
| step ring_mcp rise | 0.16 | 0.06 | 0.63 | 0.20 | **no** | rel |
| step ring_mcp overshoot | 0.00 | 2.31 | 2.31 | 3.00 | yes | deg |
| step ring_mcp sse | 1.01 | 0.27 | 0.74 | 2.00 | yes | deg |
| step ring_pip delay | 0.08 | 0.03 | 0.05 | 0.02 | **no** | s |
| step ring_pip rise | 0.12 | 0.06 | 0.50 | 0.20 | **no** | rel |
| step ring_pip overshoot | 0.00 | 2.28 | 2.28 | 3.00 | yes | deg |
| step ring_pip sse | 0.59 | 0.00 | 0.59 | 2.00 | yes | deg |
| step pinky_abd delay | 0.08 | 0.02 | 0.06 | 0.02 | **no** | s |
| step pinky_abd rise | 0.13 | 0.06 | 0.52 | 0.20 | **no** | rel |
| step pinky_abd overshoot | 0.00 | 2.34 | 2.34 | 3.00 | yes | deg |
| step pinky_abd sse | 0.66 | 0.06 | 0.60 | 2.00 | yes | deg |
| step pinky_mcp delay | 0.08 | 0.03 | 0.05 | 0.02 | **no** | s |
| step pinky_mcp rise | 0.12 | 0.06 | 0.52 | 0.20 | **no** | rel |
| step pinky_mcp overshoot | 0.01 | 2.30 | 2.29 | 3.00 | yes | deg |
| step pinky_mcp sse | 0.32 | 0.21 | 0.11 | 2.00 | yes | deg |
| step pinky_pip delay | 0.03 | 0.03 | 0.00 | 0.02 | yes | s |
| step pinky_pip rise | 0.19 | 0.06 | 0.68 | 0.20 | **no** | rel |
| step pinky_pip overshoot | 0.00 | 2.28 | 2.28 | 3.00 | yes | deg |
| step pinky_pip sse | 0.93 | 0.00 | 0.93 | 2.00 | yes | deg |
| rest current rest t=0s |  |  |  |  |  | max |I| 702 mA (wrist) |

62 / 102 checks pass.

![arm](arm.png)

![hand](hand.png)
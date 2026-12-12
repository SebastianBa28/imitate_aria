# touch: robot vs sim (touch_real.npz / touch_sim.npz)

| metric | robot | sim | gap | threshold | pass | unit |
|---|---|---|---|---|---|---|
| flange position RMS |  |  | 6.09 | 3.00 | **no** | mm (sim vs robot) |
| flange rotation RMS |  |  | 3.72 | 1.50 | **no** | deg |
| arm joints RMS |  |  | 4.37 | 3.00 | **no** | deg |
| hand joints RMS |  |  | 1.17 | 3.00 | yes | deg |
|   worst hand joints |  |  |  |  |  | ring_abd 2.2, index_pip 2.0, ring_mcp 1.6 |
| touch spot 1 [0.38, -0.12]: pad above calibrated table at press | -2.75 | 1.53 | 4.28 | 3.00 | **no** | mm |
| touch spot 1: contact (robot: observed) | 1.00 | 1.00 |  |  | yes | 1 = touched; sim table here +0.0 mm vs calibrated; sim force 9.9 N |
| touch spot 2 [0.38, +0.10]: pad above calibrated table at press | 5.68 | 1.97 | 3.71 | 3.00 | **no** | mm |
| touch spot 2: contact (robot: observed) | 0.00 | 1.00 |  |  | **no** | 1 = touched; sim table here +0.0 mm vs calibrated; sim force 3.3 N |
| touch spot 3 [0.46, -0.02]: pad above calibrated table at press | 1.12 | 1.63 | 0.51 | 3.00 | yes | mm |
| touch spot 3: contact (robot: observed) | 0.00 | 1.00 |  |  | **no** | 1 = touched; sim table here +0.0 mm vs calibrated; sim force 8.7 N |
| touch spot 4 [0.54, -0.14]: pad above calibrated table at press | -3.70 | 1.56 | 5.26 | 3.00 | **no** | mm |
| touch spot 4: contact (robot: observed) | 1.00 | 1.00 |  |  | yes | 1 = touched; sim table here +0.0 mm vs calibrated; sim force 10.3 N |
| touch spot 5 [0.54, +0.10]: pad above calibrated table at press | 4.33 | 1.75 | 2.58 | 3.00 | yes | mm |
| touch spot 5: contact (robot: observed) | 0.00 | 1.00 |  |  | **no** | 1 = touched; sim table here +0.0 mm vs calibrated; sim force 5.8 N |
| touch spot 6 [0.46, +0.20]: pad above calibrated table at press | 3.72 | 1.63 | 2.09 | 3.00 | yes | mm |
| touch spot 6: contact (robot: observed) | 0.00 | 1.00 |  |  | **no** | 1 = touched; sim table here +0.0 mm vs calibrated; sim force 7.0 N |
| touch: contact agrees (spots) |  |  | 2.00 | 6.00 | **no** | count |

6 / 17 checks pass.

![arm](arm.png)

![hand](hand.png)
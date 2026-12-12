# touch: robot vs sim (touch_real.npz / touch_sim.npz)

| metric | robot | sim | gap | threshold | pass | unit |
|---|---|---|---|---|---|---|
| flange position RMS |  |  | 5.26 | 3.00 | **no** | mm (sim vs robot) |
| flange rotation RMS |  |  | 1.88 | 1.50 | **no** | deg |
| arm joints RMS |  |  | 4.08 | 3.00 | **no** | deg |
| hand joints RMS |  |  | 1.10 | 3.00 | yes | deg |
|   worst hand joints |  |  |  |  |  | ring_abd 2.2, ring_mcp 1.6, index_pip 1.5 |
| touch spot 1 [0.38, -0.12]: pad above calibrated table at press | -2.75 | -1.79 | 0.96 | 3.00 | yes | mm |
| touch spot 1: contact (robot: observed) | 1.00 | 1.00 |  |  | yes | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 2.5 N |
| touch spot 2 [0.38, +0.10]: pad above calibrated table at press | 5.68 | 3.87 | 1.81 | 3.00 | yes | mm |
| touch spot 2: contact (robot: observed) | 0.00 | 0.00 |  |  | yes | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 0.0 N |
| touch spot 3 [0.46, -0.02]: pad above calibrated table at press | 1.12 | -1.51 | 2.63 | 3.00 | yes | mm |
| touch spot 3: contact (robot: observed) | 0.00 | 1.00 |  |  | **no** | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 0.9 N |
| touch spot 4 [0.54, -0.14]: pad above calibrated table at press | -3.70 | -1.80 | 1.90 | 3.00 | yes | mm |
| touch spot 4: contact (robot: observed) | 1.00 | 1.00 |  |  | yes | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 3.4 N |
| touch spot 5 [0.54, +0.10]: pad above calibrated table at press | 4.33 | 1.39 | 2.94 | 3.00 | yes | mm |
| touch spot 5: contact (robot: observed) | 0.00 | 0.00 |  |  | yes | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 0.0 N |
| touch spot 6 [0.46, +0.20]: pad above calibrated table at press | 3.72 | 0.40 | 3.32 | 3.00 | **no** | mm |
| touch spot 6: contact (robot: observed) | 0.00 | 0.00 |  |  | yes | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 0.0 N |
| touch: contact agrees (spots) |  |  | 5.00 | 6.00 | **no** | count |

11 / 17 checks pass.

![arm](arm.png)

![hand](hand.png)
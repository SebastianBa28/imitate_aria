# touch: robot vs sim (touch_real.npz / touch_sim_table.npz)

| metric | robot | sim | gap | threshold | pass | unit |
|---|---|---|---|---|---|---|
| flange position RMS |  |  | 6.13 | 3.00 | **no** | mm (sim vs robot) |
| flange rotation RMS |  |  | 3.73 | 1.50 | **no** | deg |
| arm joints RMS |  |  | 4.38 | 3.00 | **no** | deg |
| hand joints RMS |  |  | 1.12 | 3.00 | yes | deg |
|   worst hand joints |  |  |  |  |  | ring_abd 2.2, index_pip 1.7, ring_mcp 1.6 |
| touch spot 1 [0.38, -0.12]: pad above calibrated table at press | -2.75 | -1.89 | 0.87 | 3.00 | yes | mm |
| touch spot 1: contact (robot: observed) | 1.00 | 1.00 |  |  | yes | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 6.4 N |
| touch spot 2 [0.38, +0.10]: pad above calibrated table at press | 5.68 | -0.48 | 6.16 | 3.00 | **no** | mm |
| touch spot 2: contact (robot: observed) | 0.00 | 0.00 |  |  | yes | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 0.0 N |
| touch spot 3 [0.46, -0.02]: pad above calibrated table at press | 1.12 | -1.73 | 2.85 | 3.00 | yes | mm |
| touch spot 3: contact (robot: observed) | 0.00 | 1.00 |  |  | **no** | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 4.9 N |
| touch spot 4 [0.54, -0.14]: pad above calibrated table at press | -3.70 | -1.89 | 1.81 | 3.00 | yes | mm |
| touch spot 4: contact (robot: observed) | 1.00 | 1.00 |  |  | yes | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 7.1 N |
| touch spot 5 [0.54, +0.10]: pad above calibrated table at press | 4.33 | -1.42 | 5.74 | 3.00 | **no** | mm |
| touch spot 5: contact (robot: observed) | 0.00 | 1.00 |  |  | **no** | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 1.6 N |
| touch spot 6 [0.46, +0.20]: pad above calibrated table at press | 3.72 | -1.57 | 5.29 | 3.00 | **no** | mm |
| touch spot 6: contact (robot: observed) | 0.00 | 1.00 |  |  | **no** | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 2.6 N |
| touch: contact agrees (spots) |  |  | 3.00 | 6.00 | **no** | count |

7 / 17 checks pass.

![arm](arm.png)

![hand](hand.png)
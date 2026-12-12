# touch: robot vs sim (touch2_real.npz / touch2_sim_table.npz)

| metric | robot | sim | gap | threshold | pass | unit |
|---|---|---|---|---|---|---|
| flange position RMS |  |  | 6.16 | 3.00 | **no** | mm (sim vs robot) |
| flange rotation RMS |  |  | 3.57 | 1.50 | **no** | deg |
| arm joints RMS |  |  | 4.13 | 3.00 | **no** | deg |
| hand joints RMS |  |  | 1.14 | 3.00 | yes | deg |
|   worst hand joints |  |  |  |  |  | ring_abd 2.3, index_pip 1.8, ring_mcp 1.5 |
| touch spot 1 [0.38, -0.12]: pad above calibrated table at press | -2.93 | -1.89 | 1.04 | 3.00 | yes | mm |
| touch spot 1: contact (robot: observed) | 1.00 | 1.00 |  |  | yes | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 6.5 N |
| touch spot 2 [0.38, +0.10]: pad above calibrated table at press | 4.60 | -0.45 | 5.06 | 3.00 | **no** | mm |
| touch spot 2: contact (robot: observed) | 0.00 | 0.00 |  |  | yes | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 0.0 N |
| touch spot 3 [0.46, -0.02]: pad above calibrated table at press | -0.20 | -1.72 | 1.52 | 3.00 | yes | mm |
| touch spot 3: contact (robot: observed) | 0.00 | 1.00 |  |  | **no** | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 4.8 N |
| touch spot 4 [0.54, -0.14]: pad above calibrated table at press | -3.86 | -1.89 | 1.97 | 3.00 | yes | mm |
| touch spot 4: contact (robot: observed) | 1.00 | 1.00 |  |  | yes | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 7.1 N |
| touch spot 5 [0.54, +0.10]: pad above calibrated table at press | 3.82 | -1.41 | 5.23 | 3.00 | **no** | mm |
| touch spot 5: contact (robot: observed) | 0.00 | 1.00 |  |  | **no** | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 1.6 N |
| touch spot 6 [0.46, +0.20]: pad above calibrated table at press | 3.66 | -1.57 | 5.23 | 3.00 | **no** | mm |
| touch spot 6: contact (robot: observed) | 0.00 | 1.00 |  |  | **no** | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 2.5 N |
| touch: contact agrees (spots) |  |  | 3.00 | 6.00 | **no** | count |

7 / 17 checks pass.

![arm](arm.png)

![hand](hand.png)
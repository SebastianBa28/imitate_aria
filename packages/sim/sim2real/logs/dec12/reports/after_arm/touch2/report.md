# touch: robot vs sim (touch2_real.npz / touch2_sim.npz)

| metric | robot | sim | gap | threshold | pass | unit |
|---|---|---|---|---|---|---|
| flange position RMS |  |  | 5.40 | 3.00 | **no** | mm (sim vs robot) |
| flange rotation RMS |  |  | 1.82 | 1.50 | **no** | deg |
| arm joints RMS |  |  | 3.83 | 3.00 | **no** | deg |
| hand joints RMS |  |  | 1.13 | 3.00 | yes | deg |
|   worst hand joints |  |  |  |  |  | ring_abd 2.3, index_pip 1.6, ring_mcp 1.5 |
| touch spot 1 [0.38, -0.12]: pad above calibrated table at press | -2.93 | -1.78 | 1.14 | 3.00 | yes | mm |
| touch spot 1: contact (robot: observed) | 1.00 | 1.00 |  |  | yes | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 2.4 N |
| touch spot 2 [0.38, +0.10]: pad above calibrated table at press | 4.60 | 3.90 | 0.70 | 3.00 | yes | mm |
| touch spot 2: contact (robot: observed) | 0.00 | 0.00 |  |  | yes | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 0.0 N |
| touch spot 3 [0.46, -0.02]: pad above calibrated table at press | -0.20 | -1.51 | 1.31 | 3.00 | yes | mm |
| touch spot 3: contact (robot: observed) | 0.00 | 1.00 |  |  | **no** | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 0.9 N |
| touch spot 4 [0.54, -0.14]: pad above calibrated table at press | -3.86 | -1.79 | 2.06 | 3.00 | yes | mm |
| touch spot 4: contact (robot: observed) | 1.00 | 1.00 |  |  | yes | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 3.4 N |
| touch spot 5 [0.54, +0.10]: pad above calibrated table at press | 3.82 | 1.33 | 2.49 | 3.00 | yes | mm |
| touch spot 5: contact (robot: observed) | 0.00 | 0.00 |  |  | yes | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 0.0 N |
| touch spot 6 [0.46, +0.20]: pad above calibrated table at press | 3.66 | 0.43 | 3.24 | 3.00 | **no** | mm |
| touch spot 6: contact (robot: observed) | 0.00 | 0.00 |  |  | yes | 1 = touched; sim table here -3.5 mm vs calibrated; sim force 0.0 N |
| touch: contact agrees (spots) |  |  | 5.00 | 6.00 | **no** | count |

11 / 17 checks pass.

![arm](arm.png)

![hand](hand.png)
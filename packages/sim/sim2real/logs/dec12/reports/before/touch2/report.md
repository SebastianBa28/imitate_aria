# touch: robot vs sim (touch2_real.npz / touch2_sim.npz)

| metric | robot | sim | gap | threshold | pass | unit |
|---|---|---|---|---|---|---|
| flange position RMS |  |  | 6.13 | 3.00 | **no** | mm (sim vs robot) |
| flange rotation RMS |  |  | 3.56 | 1.50 | **no** | deg |
| arm joints RMS |  |  | 4.12 | 3.00 | **no** | deg |
| hand joints RMS |  |  | 1.19 | 3.00 | yes | deg |
|   worst hand joints |  |  |  |  |  | ring_abd 2.3, index_pip 2.1, ring_mcp 1.5 |
| touch spot 1 [0.38, -0.12]: pad above calibrated table at press | -2.93 | 1.53 | 4.46 | 3.00 | **no** | mm |
| touch spot 1: contact (robot: observed) | 1.00 | 1.00 |  |  | yes | 1 = touched; sim table here +0.0 mm vs calibrated; sim force 10.0 N |
| touch spot 2 [0.38, +0.10]: pad above calibrated table at press | 4.60 | 1.97 | 2.63 | 3.00 | yes | mm |
| touch spot 2: contact (robot: observed) | 0.00 | 1.00 |  |  | **no** | 1 = touched; sim table here +0.0 mm vs calibrated; sim force 3.2 N |
| touch spot 3 [0.46, -0.02]: pad above calibrated table at press | -0.20 | 1.64 | 1.83 | 3.00 | yes | mm |
| touch spot 3: contact (robot: observed) | 0.00 | 1.00 |  |  | **no** | 1 = touched; sim table here +0.0 mm vs calibrated; sim force 8.6 N |
| touch spot 4 [0.54, -0.14]: pad above calibrated table at press | -3.86 | 1.56 | 5.42 | 3.00 | **no** | mm |
| touch spot 4: contact (robot: observed) | 1.00 | 1.00 |  |  | yes | 1 = touched; sim table here +0.0 mm vs calibrated; sim force 10.3 N |
| touch spot 5 [0.54, +0.10]: pad above calibrated table at press | 3.82 | 1.76 | 2.06 | 3.00 | yes | mm |
| touch spot 5: contact (robot: observed) | 0.00 | 1.00 |  |  | **no** | 1 = touched; sim table here +0.0 mm vs calibrated; sim force 5.8 N |
| touch spot 6 [0.46, +0.20]: pad above calibrated table at press | 3.66 | 1.63 | 2.03 | 3.00 | yes | mm |
| touch spot 6: contact (robot: observed) | 0.00 | 1.00 |  |  | **no** | 1 = touched; sim table here +0.0 mm vs calibrated; sim force 7.0 N |
| touch: contact agrees (spots) |  |  | 2.00 | 6.00 | **no** | count |

7 / 17 checks pass.

![arm](arm.png)

![hand](hand.png)
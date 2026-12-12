# kin: robot vs sim (kin_real.npz / kin_sim.npz)

| metric | robot | sim | gap | threshold | pass | unit |
|---|---|---|---|---|---|---|
| flange position RMS |  |  | 4.12 | 3.00 | **no** | mm (sim vs robot) |
| flange rotation RMS |  |  | 1.69 | 1.50 | **no** | deg |
| arm joints RMS |  |  | 3.16 | 3.00 | **no** | deg |
| hand joints RMS |  |  | 1.69 | 3.00 | yes | deg |
|   worst hand joints |  |  |  |  |  | index_mcp 4.3, thumb_mcp 2.9, thumb_abd 2.7 |

1 / 4 checks pass.

![arm](arm.png)

![hand](hand.png)
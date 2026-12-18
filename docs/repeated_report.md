## outputs/train/repeated/checkpoints/003000/pretrained_model

| Test | Episodes | Success (95% CI) | Gap | Color matching | Placement | Left on the table | Time (s) | Follows the test |
|---|---|---|---|---|---|---|---|---|
| in_distribution | 50 | 4.0% [1.1, 13.5] | - | 44.4% (64/144) | 96.0% (144/150) | - | 31.0 | yes |
| same_color_2 | 50 | 2.0% [0.4, 10.5] | +2.0 pt | 36.1% (53/147) | 98.0% (147/150) | - | 25.3 | yes |
| same_color_1 | 50 | 2.0% [0.4, 10.5] | +2.0 pt | 28.5% (41/144) | 96.0% (144/150) | - | 28.0 | yes |

Failed episodes by cause:

| Test | wrong box | placement error | drop during transport | timeout | grasp failure |
|---|---|---|---|---|---|
| in_distribution | 46 | 0 | 0 | 1 | 1 |
| same_color_2 | 49 | 0 | 0 | 0 | 0 |
| same_color_1 | 47 | 1 | 0 | 0 | 1 |

Color matching per block color (chance with three boxes: 33%):

| Test | Color | Color matching |
|---|---|---|
| in_distribution | blue | 51.7% (15/29) |
| in_distribution | green | 53.3% (16/30) |
| in_distribution | purple | 25.0% (7/28) |
| in_distribution | red | 50.0% (14/28) |
| in_distribution | yellow | 41.4% (12/29) |
| same_color_2 | blue | 23.3% (7/30) |
| same_color_2 | green | 58.1% (18/31) |
| same_color_2 | purple | 33.3% (10/30) |
| same_color_2 | red | 25.0% (7/28) |
| same_color_2 | yellow | 39.3% (11/28) |
| same_color_1 | blue | 10.3% (3/29) |
| same_color_1 | green | 41.4% (12/29) |
| same_color_1 | purple | 46.4% (13/28) |
| same_color_1 | red | 20.7% (6/29) |
| same_color_1 | yellow | 24.1% (7/29) |

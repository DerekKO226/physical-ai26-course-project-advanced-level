## outputs/train/vision/checkpoints/003000/pretrained_model

| Test | Episodes | Success (95% CI) | Gap | Color matching | Placement | Left on the table | Time (s) | Follows the test |
|---|---|---|---|---|---|---|---|---|
| in_distribution | 50 | 20.0% [11.2, 33.0] | - | 56.6% (82/145) | 96.7% (145/150) | - | 26.4 | yes |

Failed episodes by cause:

| Test | wrong box | placement error | drop during transport | timeout | grasp failure |
|---|---|---|---|---|---|
| in_distribution | 39 | 0 | 0 | 0 | 1 |

Color matching per block color (chance with three boxes: 33%):

| Test | Color | Color matching |
|---|---|---|
| in_distribution | blue | 46.7% (14/30) |
| in_distribution | green | 66.7% (18/27) |
| in_distribution | purple | 60.0% (18/30) |
| in_distribution | red | 50.0% (15/30) |
| in_distribution | yellow | 60.7% (17/28) |

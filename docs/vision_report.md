## outputs/train/vision/checkpoints/003000/pretrained_model

| Test | Episodes | Success (95% CI) | Gap | Color matching | Placement | Left on the table | Time (s) | Follows the test |
|---|---|---|---|---|---|---|---|---|
| in_distribution | 50 | 24.0% [14.3, 37.4] | - | 56.3% (80/142) | 94.7% (142/150) | - | 26.2 | yes |

Failed episodes by cause:

| Test | wrong box | placement error | drop during transport | timeout | grasp failure |
|---|---|---|---|---|---|
| in_distribution | 37 | 0 | 0 | 1 | 0 |

Color matching per block color (chance with three boxes: 33%):

| Test | Color | Color matching |
|---|---|---|
| in_distribution | blue | 58.6% (17/29) |
| in_distribution | green | 59.3% (16/27) |
| in_distribution | purple | 56.7% (17/30) |
| in_distribution | red | 53.6% (15/28) |
| in_distribution | yellow | 53.6% (15/28) |

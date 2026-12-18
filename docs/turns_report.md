## outputs/train/turns/checkpoints/012000/pretrained_model

| Test | Episodes | Success (95% CI) | Gap | Color matching | Placement | Left on the table | Time (s) | Follows the test |
|---|---|---|---|---|---|---|---|---|
| in_distribution | 50 | 42.0% [29.4, 55.8] | - | 71.2% (104/146) | 97.3% (146/150) | - | 26.3 | yes |

Failed episodes by cause:

| Test | wrong box | placement error | drop during transport | timeout | grasp failure |
|---|---|---|---|---|---|
| in_distribution | 26 | 0 | 0 | 2 | 1 |

Color matching per block color (chance with three boxes: 33%):

| Test | Color | Color matching |
|---|---|---|
| in_distribution | blue | 65.5% (19/29) |
| in_distribution | green | 73.3% (22/30) |
| in_distribution | purple | 75.0% (21/28) |
| in_distribution | red | 73.3% (22/30) |
| in_distribution | yellow | 69.0% (20/29) |

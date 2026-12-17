## outputs/train/smolvla_r2/checkpoints/015000/pretrained_model

| Test | Episodes | Success (95% CI) | Gap | Color matching | Placement | Left on the table | Time (s) | Follows the test |
|---|---|---|---|---|---|---|---|---|
| in_distribution | 50 | 98.0% [89.5, 99.6] | - | 99.3% (149/150) | 100.0% (150/150) | - | 25.8 | yes |
| ood_color | 50 | 98.0% [89.5, 99.6] | +0.0 pt | 100.0% (149/149) | 99.3% (149/150) | - | 25.8 | yes |
| same_color_2 | 50 | 98.0% [89.5, 99.6] | +0.0 pt | 100.0% (150/150) | 100.0% (150/150) | - | 25.8 | yes |
| same_color_1 | 50 | 94.0% [83.8, 97.9] | +4.0 pt | 100.0% (150/150) | 100.0% (150/150) | - | 25.9 | yes |
| unmatched_1 | 50 | 48.0% [34.8, 61.5] | +50.0 pt | 100.0% (69/69) | 69.0% (69/100) | 100.0% (50/50) | 60.0 | yes |
| unmatched_3 | 50 | 78.0% [64.8, 87.2] | +20.0 pt | 0.0% (0/11) | - | 92.7% (139/150) | 60.0 | yes |

Failed episodes by cause:

| Test | wrong box | placement error | drop during transport | timeout | grasp failure |
|---|---|---|---|---|---|
| in_distribution | 1 | 0 | 0 | 0 | 0 |
| ood_color | 0 | 0 | 0 | 0 | 1 |
| same_color_2 | 0 | 1 | 0 | 0 | 0 |
| same_color_1 | 0 | 3 | 0 | 0 | 0 |
| unmatched_1 | 0 | 0 | 0 | 0 | 26 |
| unmatched_3 | 11 | 0 | 0 | 0 | 0 |

Color matching per block color (chance with three boxes: 33%):

| Test | Color | Color matching |
|---|---|---|
| in_distribution | blue | 96.7% (29/30) |
| in_distribution | green | 100.0% (30/30) |
| in_distribution | purple | 100.0% (30/30) |
| in_distribution | red | 100.0% (30/30) |
| in_distribution | yellow | 100.0% (30/30) |
| ood_color | brown | 100.0% (30/30) |
| ood_color | cyan | 100.0% (30/30) |
| ood_color | orange | 100.0% (29/29) |
| ood_color | pink | 100.0% (30/30) |
| ood_color | white | 100.0% (30/30) |
| same_color_2 | blue | 100.0% (30/30) |
| same_color_2 | green | 100.0% (32/32) |
| same_color_2 | purple | 100.0% (31/31) |
| same_color_2 | red | 100.0% (29/29) |
| same_color_2 | yellow | 100.0% (28/28) |
| same_color_1 | blue | 100.0% (30/30) |
| same_color_1 | green | 100.0% (30/30) |
| same_color_1 | purple | 100.0% (30/30) |
| same_color_1 | red | 100.0% (30/30) |
| same_color_1 | yellow | 100.0% (30/30) |
| unmatched_1 | blue | 100.0% (12/12) |
| unmatched_1 | green | 100.0% (14/14) |
| unmatched_1 | purple | 100.0% (14/14) |
| unmatched_1 | red | 100.0% (15/15) |
| unmatched_1 | yellow | 100.0% (14/14) |
| unmatched_3 | blue | - |
| unmatched_3 | green | - |
| unmatched_3 | purple | - |
| unmatched_3 | red | - |
| unmatched_3 | yellow | 0.0% (0/11) |

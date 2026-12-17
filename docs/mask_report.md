## outputs/train/smolvla_r2/checkpoints/015000/pretrained_model

| Test | Episodes | Success (95% CI) | Gap | Color matching | Placement | Left on the table | Time (s) | Follows the test |
|---|---|---|---|---|---|---|---|---|
| in_distribution | 50 | 100.0% [92.9, 100.0] | - | 100.0% (150/150) | 100.0% (150/150) | - | 25.8 | yes |
| ood_color | 50 | 96.0% [86.5, 98.9] | +4.0 pt | 100.0% (148/148) | 98.7% (148/150) | - | 25.8 | yes |
| same_color_2 | 50 | 98.0% [89.5, 99.6] | +2.0 pt | 100.0% (150/150) | 100.0% (150/150) | - | 25.8 | yes |
| same_color_1 | 50 | 92.0% [81.2, 96.8] | +8.0 pt | 100.0% (149/149) | 99.3% (149/150) | - | 25.9 | yes |
| unmatched_1 | 50 | 50.0% [36.6, 63.4] | +50.0 pt | 100.0% (74/74) | 74.0% (74/100) | 100.0% (50/50) | 60.0 | yes |
| unmatched_3 | 50 | 76.0% [62.6, 85.7] | +24.0 pt | 0.0% (0/12) | - | 92.0% (138/150) | 60.0 | yes |

Failed episodes by cause:

| Test | wrong box | placement error | drop during transport | timeout | grasp failure |
|---|---|---|---|---|---|
| in_distribution | 0 | 0 | 0 | 0 | 0 |
| ood_color | 0 | 0 | 0 | 0 | 2 |
| same_color_2 | 0 | 1 | 0 | 0 | 0 |
| same_color_1 | 0 | 3 | 0 | 0 | 1 |
| unmatched_1 | 0 | 0 | 0 | 0 | 25 |
| unmatched_3 | 12 | 0 | 0 | 0 | 0 |

Color matching per block color (chance with three boxes: 33%):

| Test | Color | Color matching |
|---|---|---|
| in_distribution | blue | 100.0% (30/30) |
| in_distribution | green | 100.0% (30/30) |
| in_distribution | purple | 100.0% (30/30) |
| in_distribution | red | 100.0% (30/30) |
| in_distribution | yellow | 100.0% (30/30) |
| ood_color | brown | 100.0% (30/30) |
| ood_color | cyan | 100.0% (30/30) |
| ood_color | orange | 100.0% (30/30) |
| ood_color | pink | 100.0% (29/29) |
| ood_color | white | 100.0% (29/29) |
| same_color_2 | blue | 100.0% (30/30) |
| same_color_2 | green | 100.0% (32/32) |
| same_color_2 | purple | 100.0% (31/31) |
| same_color_2 | red | 100.0% (29/29) |
| same_color_2 | yellow | 100.0% (28/28) |
| same_color_1 | blue | 100.0% (29/29) |
| same_color_1 | green | 100.0% (30/30) |
| same_color_1 | purple | 100.0% (30/30) |
| same_color_1 | red | 100.0% (30/30) |
| same_color_1 | yellow | 100.0% (30/30) |
| unmatched_1 | blue | 100.0% (15/15) |
| unmatched_1 | green | 100.0% (16/16) |
| unmatched_1 | purple | 100.0% (13/13) |
| unmatched_1 | red | 100.0% (15/15) |
| unmatched_1 | yellow | 100.0% (15/15) |
| unmatched_3 | blue | - |
| unmatched_3 | green | - |
| unmatched_3 | purple | - |
| unmatched_3 | red | - |
| unmatched_3 | yellow | 0.0% (0/12) |

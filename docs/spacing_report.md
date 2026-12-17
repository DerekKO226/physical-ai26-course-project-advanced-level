## outputs/train/smolvla_r2/checkpoints/015000/pretrained_model

| Test | Episodes | Success (95% CI) | Gap | Color matching | Placement | Left on the table | Time (s) | Follows the test |
|---|---|---|---|---|---|---|---|---|
| in_distribution | 50 | 98.0% [89.5, 99.6] | - | 100.0% (149/149) | 99.3% (149/150) | - | 25.8 | yes |
| ood_color | 50 | 98.0% [89.5, 99.6] | +0.0 pt | 100.0% (149/149) | 99.3% (149/150) | - | 25.8 | yes |
| same_color_2 | 50 | 98.0% [89.5, 99.6] | +0.0 pt | 100.0% (150/150) | 100.0% (150/150) | - | 25.8 | yes |
| same_color_1 | 50 | 98.0% [89.5, 99.6] | +0.0 pt | 100.0% (150/150) | 100.0% (150/150) | - | 25.9 | yes |
| unmatched_1 | 50 | 0.0% [0.0, 7.1] | +98.0 pt | 66.4% (99/149) | 99.0% (99/100) | 0.0% (0/50) | - | yes |
| unmatched_3 | 50 | 0.0% [0.0, 7.1] | +98.0 pt | 0.0% (0/147) | - | 2.0% (3/150) | - | yes |

Failed episodes by cause:

| Test | wrong box | placement error | drop during transport | timeout | grasp failure |
|---|---|---|---|---|---|
| in_distribution | 0 | 0 | 0 | 0 | 1 |
| ood_color | 0 | 0 | 0 | 0 | 1 |
| same_color_2 | 0 | 1 | 0 | 0 | 0 |
| same_color_1 | 0 | 1 | 0 | 0 | 0 |
| unmatched_1 | 50 | 0 | 0 | 0 | 0 |
| unmatched_3 | 50 | 0 | 0 | 0 | 0 |

Color matching per block color (chance with three boxes: 33%):

| Test | Color | Color matching |
|---|---|---|
| in_distribution | blue | 100.0% (30/30) |
| in_distribution | green | 100.0% (30/30) |
| in_distribution | purple | 100.0% (29/29) |
| in_distribution | red | 100.0% (30/30) |
| in_distribution | yellow | 100.0% (30/30) |
| ood_color | brown | 100.0% (29/29) |
| ood_color | cyan | 100.0% (30/30) |
| ood_color | orange | 100.0% (30/30) |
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
| unmatched_1 | blue | 66.7% (20/30) |
| unmatched_1 | green | 70.0% (21/30) |
| unmatched_1 | purple | 66.7% (20/30) |
| unmatched_1 | red | 62.1% (18/29) |
| unmatched_1 | yellow | 66.7% (20/30) |
| unmatched_3 | blue | 0.0% (0/30) |
| unmatched_3 | green | 0.0% (0/29) |
| unmatched_3 | purple | 0.0% (0/30) |
| unmatched_3 | red | 0.0% (0/28) |
| unmatched_3 | yellow | 0.0% (0/30) |

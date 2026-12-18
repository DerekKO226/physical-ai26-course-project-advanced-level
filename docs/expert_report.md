## outputs/train/smolvla_aligned/checkpoints/030000/pretrained_model

| Test | Episodes | Success (95% CI) | Gap | Color matching | Placement | Left on the table | Time (s) | Follows the test |
|---|---|---|---|---|---|---|---|---|
| in_distribution | 50 | 48.0% [34.8, 61.5] | - | 72.6% (106/146) | 97.3% (146/150) | - | 26.3 | yes |
| ood_color | 50 | 20.0% [11.2, 33.0] | +28.0 pt | 55.7% (68/122) | 81.3% (122/150) | - | 27.2 | yes |
| same_color_2 | 50 | 0.0% [0.0, 7.1] | +48.0 pt | 46.9% (67/143) | 95.3% (143/150) | - | - | yes |
| same_color_1 | 50 | 0.0% [0.0, 7.1] | +48.0 pt | 38.1% (53/139) | 92.7% (139/150) | - | - | yes |
| unmatched_1 | 50 | 2.0% [0.4, 10.5] | +46.0 pt | 40.0% (54/135) | 90.0% (90/100) | 10.0% (5/50) | 60.0 | yes |
| unmatched_3 | 50 | 0.0% [0.0, 7.1] | +48.0 pt | 0.0% (0/140) | - | 5.3% (8/150) | - | yes |

Failed episodes by cause:

| Test | wrong box | placement error | drop during transport | timeout | grasp failure |
|---|---|---|---|---|---|
| in_distribution | 25 | 0 | 0 | 0 | 1 |
| ood_color | 33 | 0 | 0 | 2 | 5 |
| same_color_2 | 50 | 0 | 0 | 0 | 0 |
| same_color_1 | 47 | 0 | 0 | 0 | 3 |
| unmatched_1 | 49 | 0 | 0 | 0 | 0 |
| unmatched_3 | 50 | 0 | 0 | 0 | 0 |

Color matching per block color (chance with three boxes: 33%):

| Test | Color | Color matching |
|---|---|---|
| in_distribution | blue | 73.3% (22/30) |
| in_distribution | green | 70.0% (21/30) |
| in_distribution | purple | 72.4% (21/29) |
| in_distribution | red | 82.1% (23/28) |
| in_distribution | yellow | 65.5% (19/29) |
| ood_color | brown | 54.2% (13/24) |
| ood_color | cyan | 68.0% (17/25) |
| ood_color | orange | 58.3% (14/24) |
| ood_color | pink | 64.0% (16/25) |
| ood_color | white | 33.3% (8/24) |
| same_color_2 | blue | 50.0% (14/28) |
| same_color_2 | green | 41.9% (13/31) |
| same_color_2 | purple | 46.7% (14/30) |
| same_color_2 | red | 50.0% (14/28) |
| same_color_2 | yellow | 46.2% (12/26) |
| same_color_1 | blue | 50.0% (15/30) |
| same_color_1 | green | 52.2% (12/23) |
| same_color_1 | purple | 30.0% (9/30) |
| same_color_1 | red | 29.6% (8/27) |
| same_color_1 | yellow | 31.0% (9/29) |
| unmatched_1 | blue | 40.7% (11/27) |
| unmatched_1 | green | 40.7% (11/27) |
| unmatched_1 | purple | 34.6% (9/26) |
| unmatched_1 | red | 42.9% (12/28) |
| unmatched_1 | yellow | 40.7% (11/27) |
| unmatched_3 | blue | 0.0% (0/28) |
| unmatched_3 | green | 0.0% (0/29) |
| unmatched_3 | purple | 0.0% (0/28) |
| unmatched_3 | red | 0.0% (0/26) |
| unmatched_3 | yellow | 0.0% (0/29) |

## outputs/train/turns/checkpoints/012000/pretrained_model

| Test | Episodes | Success (95% CI) | Gap | Color matching | Placement | Left on the table | Time (s) | Follows the test |
|---|---|---|---|---|---|---|---|---|
| in_distribution | 50 | 42.0% [29.4, 55.8] | - | 71.2% (104/146) | 97.3% (146/150) | - | 26.3 | yes |
| ood_color | 50 | 18.0% [9.8, 30.8] | +24.0 pt | 55.6% (75/135) | 90.0% (135/150) | - | 28.1 | yes |
| same_color_2 | 50 | 2.0% [0.4, 10.5] | +40.0 pt | 54.1% (80/148) | 98.7% (148/150) | - | 26.2 | yes |
| same_color_1 | 50 | 0.0% [0.0, 7.1] | +42.0 pt | 29.9% (43/144) | 96.0% (144/150) | - | - | yes |
| unmatched_1 | 50 | 2.0% [0.4, 10.5] | +40.0 pt | 38.2% (50/131) | 90.0% (90/100) | 16.0% (8/50) | 60.0 | yes |
| unmatched_3 | 50 | 2.0% [0.4, 10.5] | +40.0 pt | 0.0% (0/134) | - | 7.3% (11/150) | 60.0 | yes |

Failed episodes by cause:

| Test | wrong box | placement error | drop during transport | timeout | grasp failure |
|---|---|---|---|---|---|
| in_distribution | 26 | 0 | 0 | 2 | 1 |
| ood_color | 36 | 0 | 0 | 2 | 3 |
| same_color_2 | 48 | 0 | 0 | 1 | 0 |
| same_color_1 | 50 | 0 | 0 | 0 | 0 |
| unmatched_1 | 47 | 0 | 0 | 0 | 2 |
| unmatched_3 | 49 | 0 | 0 | 0 | 0 |

Color matching per block color (chance with three boxes: 33%):

| Test | Color | Color matching |
|---|---|---|
| in_distribution | blue | 65.5% (19/29) |
| in_distribution | green | 73.3% (22/30) |
| in_distribution | purple | 75.0% (21/28) |
| in_distribution | red | 73.3% (22/30) |
| in_distribution | yellow | 69.0% (20/29) |
| ood_color | brown | 44.4% (12/27) |
| ood_color | cyan | 65.5% (19/29) |
| ood_color | orange | 65.4% (17/26) |
| ood_color | pink | 76.0% (19/25) |
| ood_color | white | 28.6% (8/28) |
| same_color_2 | blue | 53.3% (16/30) |
| same_color_2 | green | 59.4% (19/32) |
| same_color_2 | purple | 45.2% (14/31) |
| same_color_2 | red | 55.6% (15/27) |
| same_color_2 | yellow | 57.1% (16/28) |
| same_color_1 | blue | 28.6% (8/28) |
| same_color_1 | green | 32.1% (9/28) |
| same_color_1 | purple | 27.6% (8/29) |
| same_color_1 | red | 33.3% (10/30) |
| same_color_1 | yellow | 27.6% (8/29) |
| unmatched_1 | blue | 38.5% (10/26) |
| unmatched_1 | green | 46.2% (12/26) |
| unmatched_1 | purple | 30.8% (8/26) |
| unmatched_1 | red | 37.0% (10/27) |
| unmatched_1 | yellow | 38.5% (10/26) |
| unmatched_3 | blue | 0.0% (0/25) |
| unmatched_3 | green | 0.0% (0/27) |
| unmatched_3 | purple | 0.0% (0/27) |
| unmatched_3 | red | 0.0% (0/27) |
| unmatched_3 | yellow | 0.0% (0/28) |

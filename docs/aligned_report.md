## outputs/train/smolvla_aligned/checkpoints/030000/pretrained_model

| Test | Episodes | Success (95% CI) | Gap | Color matching | Placement | Left on the table | Time (s) | Follows the test |
|---|---|---|---|---|---|---|---|---|
| in_distribution | 50 | 38.0% [25.9, 51.8] | - | 67.6% (96/142) | 94.7% (142/150) | - | 26.9 | yes |

Failed episodes by cause:

| Test | wrong box | placement error | drop during transport | timeout | grasp failure |
|---|---|---|---|---|---|
| in_distribution | 29 | 0 | 0 | 1 | 1 |

Color matching per block color (chance with three boxes: 33%):

| Test | Color | Color matching |
|---|---|---|
| in_distribution | blue | 60.0% (18/30) |
| in_distribution | green | 66.7% (18/27) |
| in_distribution | purple | 77.8% (21/27) |
| in_distribution | red | 70.0% (21/30) |
| in_distribution | yellow | 64.3% (18/28) |

## Box choice: outputs/train/smolvla_aligned/checkpoints/030000/pretrained_model, in_distribution

Blocks in the box of their color, of those in a box, per block (the pick order):

| Block | In its box |
|---|---|
| bridge_block | 74.0% (37/50) |
| cylinder_block | 56.5% (26/46) |
| triangle_block | 71.7% (33/46) |

Per position of the box of the block's color (rows) and the box it went into (columns):

| Box of its color | In its box | left | center | right |
|---|---|---|---|---|
| left | 78.7% (37/47) | 37 | 9 | 1 |
| center | 55.1% (27/49) | 12 | 27 | 10 |
| right | 69.6% (32/46) | 2 | 12 | 32 |

Episodes by assignment:

| all right | two swapped | three shifted | two in one box | not all in a box |
|---|---|---|---|---|
| 19 | 13 | 0 | 10 | 8 |

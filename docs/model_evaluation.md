# Model Evaluation: ACT and SmolVLA

Results of four policies run through the six evaluation tests of [evaluation.md](evaluation.md): ACT and SmolVLA
trained on the round 1 dataset (the task's blocks: bridge, cylinder, triangle), and ACT and SmolVLA trained on its
all-bridge ablation (a bridge in every slot). Every policy ran on both block shape sets. The round 1 policies ran on
2026-12-15 and 2026-12-16 on the task's blocks, and the rest ran on 2026-12-17 and 2026-12-18.

**In short.**

- **Round 1.** ACT succeeds in 46% of the `in_distribution` episodes and SmolVLA in 36%. Both drop to at most 4% as
  soon as two blocks share a color or a block has no box of its color. Nearly every failure is a block in the wrong
  box: both policies put one block in each box, and match colors only in part.
- **All-bridge ablation.** On the shapes it was trained on, all-bridge ACT succeeds in 36% and all-bridge SmolVLA in
  56%. Neither change from round 1 is significant, and they go in opposite directions: making the blocks look alike
  apart from their color neither helps nor hurts color matching in a way that 50 episodes can show. The other tests
  fail as in round 1.
- **Across shape sets.** Every policy fails on the shape set it was not trained on (0% to 6% in `in_distribution`).
  The main cause is grasping: in a slot whose block shape changed, 22% to 78% of the blocks are never grasped. The
  grasp is learned per slot together with the shape that slot had in training. SmolVLA also matches colors about
  20 points worse on those shapes; ACT does not.
- The [summary of the ablation](#summary-of-the-all-bridge-ablation) answers its two questions.

## Tests

Each test fixes the colors of the blocks and the boxes; [evaluation.md](evaluation.md) defines them in full. A
distractor is a box whose color no block has. The training data has neither distractors nor blocks without a box.

| Test | Block colors | Boxes | Expected result |
|---|---|---|---|
| `in_distribution` | 3 different training colors | One per block color | Each block in the box of its color |
| `ood_color` | 3 different colors never used in training | One per block color | Each block in the box of its color |
| `same_color_2` | 2 training colors, two blocks share one | One per block color, 1 distractor | The two blocks of one color in the same box |
| `same_color_1` | 1 training color for all three blocks | One for the block color, 2 distractors | All three blocks in the same box |
| `unmatched_1` | 3 different training colors | None for one block color, 1 distractor | The block without a box on the table, the others in their boxes |
| `unmatched_3` | 3 different training colors | None for any block color: the 2 other training colors and 1 OOD color, 3 distractors | All three blocks on the table |

Each test has two eval files: `eval/color_matching_<test>_eval.py` with the task's blocks (`mixed`) and
`eval/color_matching_all_bridge_<test>_eval.py` with a bridge in every slot (`all_bridge`). Episode *i* of a test has
the same block colors, box colors, block start positions and light in both files; only the block shapes differ.

Every result below comes from the current design of each test. The round 1 policies first ran `unmatched_3` in an
earlier design, before commit `07b3032` (blocks of 2 training colors, two sharing one, and boxes of the 3 other
training colors). They ran the current design on 2026-12-18. Those results replace the earlier ones, which
were 0% (ACT) and 2% (SmolVLA).

## How outcomes are judged

Every judgement below comes from the simulator state, never from the camera images. The eval file
(`packages/simulator/src/color_matching/tasks/toy_blocks_color_matching/eval_env_cfg.py`) writes it to the outcome log
at the step an episode ends. The success condition and the geometry are in `toy_blocks_color_matching_env_cfg.py`,
and the metrics are in `packages/data_verification/src/color_verification/evaluation/__init__.py`.

### Colors: which box is the right one

- Each episode's plan (`color_matching/evaluation.py`, `eval_plan`) gives every block and every box a color by name,
  for example `red`. The scene paints them with that color's fixed linear RGB value from `layout.py` (training colors:
  red, blue, green, yellow, purple; OOD colors: orange, cyan, pink, brown, white).
- **The box of a block's color** is the box whose color name is the same as the block's. The two sets of
  names do not overlap, and the three boxes of an episode always have different colors, so a block has at most one
  such box. There is no tolerance and no perception: the names decide, not how the colors look.
- In the `unmatched` tests some block colors have no box. Such a block has no target box (`target_box` = -1); it
  belongs on the table.

### Positions: in a box, inside a box, lifted

All positions are of the block's root, which is its center (blocks spawn at half their height). They are taken
relative to the box's root, the center of its underside. A box is 20 cm (x) by 14 cm (y) by 8 cm (z) outside, with
0.5 cm walls. Its open top, the rim, is 8 cm above its underside.

| Term | Rule on the block's offset from the box (dx, dy, dz) | Used for |
|---|---|---|
| **Inside** a box (strict) | \|dx\| < 8.5 cm and \|dy\| < 5.5 cm (the inner walls moved in by a 1 cm margin), and 0.5 cm < dz < 8 cm (above the floor, below the rim) | Success, and the block outcome `correct` |
| **In** a box (loose) | \|dx\| < 10 cm and \|dy\| < 7 cm (within the outer walls), and dz < 13 cm (no more than 5 cm above the rim) | The block outcomes `placement_error` and `wrong_box`; a block resting on a wall or rim counts as in that box |
| **Lifted** | The block's root more than 2 cm above its resting height (half its height: 2.4 cm for a bridge, 1.8 cm for a cylinder, 2.5 cm for a triangle) | `held`, `dropped`, and the table rule below |

### When an episode succeeds

The success condition is checked at every control step. It needs every block to be where it belongs:

- A block whose color has a box must be **inside** that box (strict rule).
- A block whose color has no box must be **in no box** (loose rule) and **not lifted**.

An episode in which every block has a box ends as soon as all three are inside their boxes, and its time is recorded.
An episode with a block without a box is judged only when its 60 s run out, so that a block cannot count as left on
the table while the arm is still moving it; it never ends early. Every other episode fails at 60 s.

### Block outcomes

At the end of an episode (success or the 60 s limit) every block gets one outcome, decided in this order:

| Block | Checked in this order | Outcome |
|---|---|---|
| Its color has a box | 1. **Inside** the box of its color | `correct` |
| | 2. **In** the box of its color, but not inside it (within 1 cm of a wall, or above the rim) | `placement_error` |
| | 3. **In** any other box | `wrong_box` |
| | 4. Lifted now | `held` |
| | 5. Lifted at some step of the episode, now outside every box | `dropped` |
| | 6. Never lifted, outside every box | `not_grasped` |
| Its color has no box | 1. **In** any box | `wrong_box` |
| | 2. Lifted now | `held` |
| | 3. Otherwise | `on_table` |

`on_table` does not ask whether the block was ever lifted. A block that the policy never touched counts as left on
the table, just like one it chose to leave there. This matters when a policy fails to grasp (see finding 8).

### Metrics

| Metric | Formula | Chance or ideal |
|---|---|---|
| **Success** | Successful episodes / 50, with the 95% Wilson interval | |
| **Gap** | Success of `in_distribution` minus the success of the test, in percentage points | |
| **Color matching** | (`correct` + `placement_error`) / (`correct` + `placement_error` + `wrong_box`): of the blocks in a box, the share in the box of their color. Blocks of every color count, so a block without a box that ends in a box counts as wrong. The report also gives it per block color | 33% if a policy picks one of the three boxes at random |
| **Placement** | Blocks in any box / blocks whose color has a box | 100% |
| **Left on the table** | `on_table` / blocks whose color has no box (`unmatched` tests only) | 100% |
| **Time** | Mean time to success of the successful episodes. An `unmatched` episode succeeds only at 60 s | |
| **Failure cause** | A failed episode counts under the first of these that one of its blocks has: wrong box, placement error, drop during transport (`dropped`), timeout (`held`), grasp failure (`not_grasped`) | |

Color matching leaves out the blocks that never reach a box. It measures which box a policy chooses once it has
placed a block, apart from whether it can grasp the block. A placement error counts as a match: the block is in the
right box, but not well inside it. Placement errors are rare: 7 of the 7,200 blocks in the 48 logs, and only one
failed episode has one as its cause.

## Models

Each policy's two checkpoints were trained with the same settings and seed (1000); only the dataset differs.

| | ACT round 1 | ACT all-bridge | SmolVLA round 1 | SmolVLA all-bridge |
|---|---|---|---|---|
| Hub repo | [act-toy-blocks-color-matching-01](https://huggingface.co/taica-physical-ai-2026fw/act-toy-blocks-color-matching-01) | [act-toy-blocks-color-matching-01-all-bridge](https://huggingface.co/taica-physical-ai-2026fw/act-toy-blocks-color-matching-01-all-bridge) | [smolvla-toy-blocks-color-matching-01](https://huggingface.co/taica-physical-ai-2026fw/smolvla-toy-blocks-color-matching-01) | [smolvla-toy-blocks-color-matching-01-all-bridge](https://huggingface.co/taica-physical-ai-2026fw/smolvla-toy-blocks-color-matching-01-all-bridge) |
| Revision | `e25af97` | `599d74e` | `e50c231` | `79e7788` |
| Training data, all 120 episodes | `toy-blocks-color-matching-01` | `toy-blocks-color-matching-01-all-bridge` | `toy-blocks-color-matching-01` | `toy-blocks-color-matching-01-all-bridge` |
| Training | 200,000 steps, batch 8, lr 1e-5 | the same | 30,000 steps, batch 32, lr 1e-4, from `smolvla_base_colormatching` | the same |
| Action chunk | 100 steps, all executed | the same | 50 steps, all executed | the same |
| Inputs | joint state (9), front and wrist images (480 x 640) | the same | the same, plus the task text | the same |
| Output | joint position targets and gripper (8) | the same | the same | the same |

The two datasets are in the `taica-physical-ai-2026fw` organization. The all-bridge dataset repeats the scenes of
round 1 episode by episode ([data_design.md](data_design.md)). The task text is the environment's: "pick up each block
and place it into the box of the same color."

## How it was run

Every test, model and shape set ran once with the course project's `scripts/rollout.py` (commits `af0789e` to
`ff549d6`, which differ only in docs; Isaac Sim 5.1, LeRobot 0.4.4) in the simulator, headless with camera
rendering, from the root of this folder. The round 1 runs on the task's blocks, but for `unmatched_3`, were started by
hand:

```bash
python $COURSE_ROOT/scripts/rollout.py --task eval/color_matching_<setting>_eval.py \
    --policy_type lerobot-<act or smolvla> \
    --policy_checkpoint_path $COURSE_ROOT/checkpoints/<act or smolvla>-toy-blocks-color-matching-01 \
    --device cuda --enable_cameras --headless --seed 42 --eval_rounds 50 --num_envs 10
```

and the others with `scripts/run_eval.sh`, which runs the same command for each test:

```bash
scripts/run_eval.sh --policy_type lerobot-<act or smolvla> \
    --checkpoint $COURSE_ROOT/checkpoints/<repo name> --shapes <mixed or all_bridge>
```

- 50 episodes per test, seed 42, at most 60 s each. Every model saw the same scenes, on both shape sets.
- `--num_envs 10` runs 10 episodes per round. It changes neither the scenes nor the results. On one RTX 4090 it was
  the fastest per episode: 29.8 s, against 34.5 s with 15 and 43 s with 25 (measured on `unmatched_1`), and 4 was
  1.8 times slower. Each test took 23 to 29 minutes; the 38 runs of the ablation took 16 hours.
- The report comes from `python scripts/eval_report.py <the 48 outcome logs>` (step 3 of evaluation.md).

**Checks.** All 48 outcome logs (4 models, 2 shape sets, 6 tests) pass the spec check of `eval/evaluation.ttl`: seed,
time limit, 50 episodes, colors and even combinations. Their episode outcomes match the course's rollout logs in all
2,400 episodes.

## Results: round 1 policies on the task's blocks

Success rate over 50 episodes, with the 95% Wilson interval:

| Test | ACT | SmolVLA |
|---|---|---|
| `in_distribution` | **46.0%** [33.0, 59.6] | 36.0% [24.1, 49.9] |
| `ood_color` | **34.0%** [22.4, 47.8] | 16.0% [8.3, 28.5] |
| `same_color_2` | 2.0% [0.4, 10.5] | 4.0% [1.1, 13.5] |
| `same_color_1` | 0.0% [0.0, 7.1] | 0.0% [0.0, 7.1] |
| `unmatched_1` | 0.0% [0.0, 7.1] | 2.0% [0.4, 10.5] |
| `unmatched_3` | 0.0% [0.0, 7.1] | 0.0% [0.0, 7.1] |

The other metrics:

| Test | Model | Color matching | Placement | Left on the table | Time (s) |
|---|---|---|---|---|---|
| `in_distribution` | ACT | 61.1% (91/149) | 99.3% (149/150) | - | 27.6 |
| | SmolVLA | 65.0% (89/137) | 91.3% (137/150) | - | 27.1 |
| `ood_color` | ACT | 52.0% (77/148) | 98.7% (148/150) | - | 26.3 |
| | SmolVLA | 50.0% (54/108) | 72.0% (108/150) | - | 26.7 |
| `same_color_2` | ACT | 43.0% (64/149) | 99.3% (149/150) | - | 26.5 |
| | SmolVLA | 43.1% (62/144) | 96.0% (144/150) | - | 30.4 |
| `same_color_1` | ACT | 32.0% (48/150) | 100.0% (150/150) | - | - |
| | SmolVLA | 31.2% (40/128) | 85.3% (128/150) | - | - |
| `unmatched_1` | ACT | 34.7% (52/150) | 100.0% (100/100) | 0.0% (0/50) | - |
| | SmolVLA | 41.6% (57/137) | 93.0% (93/100) | 8.0% (4/50) | 60.0 |
| `unmatched_3` | ACT | 0.0% (0/150) | - | 0.0% (0/150) | - |
| | SmolVLA | 0.0% (0/136) | - | 8.0% (12/150) | - |

Color matching in `unmatched_3` is 0% by definition: no block has a box of its color, so every block in a box is in a
wrong one.

Failed episodes by cause:

| Test | Model | Wrong box | Timeout | Grasp failure |
|---|---|---|---|---|
| `in_distribution` | ACT | 27 | 0 | 0 |
| | SmolVLA | 29 | 1 | 2 |
| `ood_color` | ACT | 33 | 0 | 0 |
| | SmolVLA | 33 | 2 | 7 |
| `same_color_2` | ACT | 49 | 0 | 0 |
| | SmolVLA | 48 | 0 | 0 |
| `same_color_1` | ACT | 50 | 0 | 0 |
| | SmolVLA | 46 | 0 | 4 |
| `unmatched_1` | ACT | 50 | 0 | 0 |
| | SmolVLA | 47 | 0 | 2 |
| `unmatched_3` | ACT | 50 | 0 | 0 |
| | SmolVLA | 50 | 0 | 0 |

No episode failed by a placement error or a drop during transport.

Color matching per block color, chance 33%:

| Test | Model | Red | Blue | Green | Yellow | Purple |
|---|---|---|---|---|---|---|
| `in_distribution` | ACT | 63.3% | 62.1% | 56.7% | 73.3% | 50.0% |
| | SmolVLA | 60.7% | 66.7% | 61.5% | 68.0% | 67.9% |

| Test | Model | Orange | Cyan | Pink | Brown | White |
|---|---|---|---|---|---|---|
| `ood_color` | ACT | 53.3% | 46.7% | 56.7% | 41.4% | 62.1% |
| | SmolVLA | 55.0% | 72.7% | 63.6% | 32.0% | 26.3% |

Each cell covers 19 to 30 blocks; the report lists the counts and the other tests.

## Results: all-bridge ablation

### Each policy on the shapes it was trained on

Round 1 policies on the task's blocks, all-bridge policies on the all-bridge blocks. Success rate:

| Test | ACT round 1 | ACT all-bridge | SmolVLA round 1 | SmolVLA all-bridge |
|---|---|---|---|---|
| `in_distribution` | **46.0%** [33.0, 59.6] | 36.0% [24.1, 49.9] | 36.0% [24.1, 49.9] | **56.0%** [42.3, 68.8] |
| `ood_color` | **34.0%** [22.4, 47.8] | 22.0% [12.8, 35.2] | 16.0% [8.3, 28.5] | 24.0% [14.3, 37.4] |
| `same_color_2` | 2.0% [0.4, 10.5] | 2.0% [0.4, 10.5] | 4.0% [1.1, 13.5] | 2.0% [0.4, 10.5] |
| `same_color_1` | 0.0% [0.0, 7.1] | 0.0% [0.0, 7.1] | 0.0% [0.0, 7.1] | 4.0% [1.1, 13.5] |
| `unmatched_1` | 0.0% [0.0, 7.1] | 0.0% [0.0, 7.1] | 2.0% [0.4, 10.5] | 0.0% [0.0, 7.1] |
| `unmatched_3` | 0.0% [0.0, 7.1] | 0.0% [0.0, 7.1] | 0.0% [0.0, 7.1] | 2.0% [0.4, 10.5] |

Color matching (chance 33%) and placement:

| Test | Metric | ACT round 1 | ACT all-bridge | SmolVLA round 1 | SmolVLA all-bridge |
|---|---|---|---|---|---|
| `in_distribution` | Color matching | 61.1% (91/149) | 57.5% (84/146) | 65.0% (89/137) | 73.8% (107/145) |
| | Placement | 99.3% | 97.3% | 91.3% | 96.7% |
| `ood_color` | Color matching | 52.0% (77/148) | 52.7% (68/129) | 50.0% (54/108) | 56.6% (69/122) |
| | Placement | 98.7% | 86.0% | 72.0% | 81.3% |
| `same_color_2` | Color matching | 43.0% (64/149) | 49.0% (70/143) | 43.1% (62/144) | 50.4% (67/133) |
| `same_color_1` | Color matching | 32.0% (48/150) | 35.5% (50/141) | 31.2% (40/128) | 34.2% (38/111) |
| `unmatched_1` | Color matching | 34.7% (52/150) | 34.9% (51/146) | 41.6% (57/137) | 36.3% (53/146) |
| | Left on the table | 0.0% (0/50) | 0.0% (0/50) | 8.0% (4/50) | 4.0% (2/50) |
| `unmatched_3` | Left on the table | 0.0% (0/150) | 4.0% (6/150) | 8.0% (12/150) | 9.3% (14/150) |

The scenes are paired: episode *i* of a test is the same scene on both shape sets. An exact McNemar test on the
episodes that only one of the two policies solved:

| Test | Policy | Solved by both | Only round 1 | Only all-bridge | p |
|---|---|---|---|---|---|
| `in_distribution` | ACT | 15 | 8 | 3 | 0.23 |
| | SmolVLA | 11 | 7 | 17 | 0.06 |
| `ood_color` | ACT | 5 | 12 | 6 | 0.24 |
| | SmolVLA | 3 | 5 | 9 | 0.42 |

Failed episodes of the all-bridge policies by cause (wrong box / drop / timeout / grasp failure):

| Test | ACT all-bridge | SmolVLA all-bridge |
|---|---|---|
| `in_distribution` | 31 / 0 / 0 / 1 | 21 / 0 / 0 / 1 |
| `ood_color` | 32 / 5 / 0 / 2 | 34 / 0 / 0 / 4 |
| `same_color_2` | 47 / 2 / 0 / 0 | 44 / 0 / 0 / 5 |
| `same_color_1` | 47 / 1 / 0 / 2 | 40 / 0 / 0 / 8 |
| `unmatched_1` | 49 / 0 / 1 / 0 | 49 / 0 / 0 / 1 |
| `unmatched_3` | 50 / 0 / 0 / 0 | 49 / 0 / 0 / 0 |

Color matching of the all-bridge policies per block color, chance 33%:

| Test | Model | Red | Blue | Green | Yellow | Purple |
|---|---|---|---|---|---|---|
| `in_distribution` | ACT all-bridge | 56.7% | 62.1% | 53.3% | 66.7% | 50.0% |
| | SmolVLA all-bridge | 76.7% | 73.3% | 74.1% | 72.4% | 72.4% |

| Test | Model | Orange | Cyan | Pink | Brown | White |
|---|---|---|---|---|---|---|
| `ood_color` | ACT all-bridge | 53.6% | 39.3% | 73.1% | 50.0% | 48.0% |
| | SmolVLA all-bridge | 54.5% | 73.1% | 65.4% | 46.2% | 40.9% |

### Each policy on the other shape set

Success rate. The first column of each policy repeats its own shape set:

| Test | ACT round 1: task / all-bridge blocks | ACT all-bridge: all-bridge / task blocks | SmolVLA round 1: task / all-bridge blocks | SmolVLA all-bridge: all-bridge / task blocks |
|---|---|---|---|---|
| `in_distribution` | 46.0% / **6.0%** | 36.0% / **0.0%** | 36.0% / **0.0%** | 56.0% / **2.0%** |
| `ood_color` | 34.0% / 6.0% | 22.0% / 0.0% | 16.0% / 0.0% | 24.0% / 4.0% |
| `same_color_2` | 2.0% / 2.0% | 2.0% / 0.0% | 4.0% / 4.0% | 2.0% / 2.0% |
| `same_color_1` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 4.0% / 2.0% |
| `unmatched_1` | 0.0% / 2.0% | 0.0% / 0.0% | 2.0% / 2.0% | 0.0% / 0.0% |
| `unmatched_3` | 0.0% / 6.0% | 0.0% / 0.0% | 0.0% / 2.0% | 2.0% / 0.0% |

The other metrics on the other shape set:

| Test | Metric | ACT round 1 on all-bridge | ACT all-bridge on task | SmolVLA round 1 on all-bridge | SmolVLA all-bridge on task |
|---|---|---|---|---|---|
| `in_distribution` | Placement | 55.3% (83/150) | 43.3% (65/150) | 83.3% (125/150) | 57.3% (86/150) |
| | Color matching | 54.2% (45/83) | 53.8% (35/65) | 42.4% (53/125) | 53.5% (46/86) |
| | Episodes failed by grasp failure | 13 | 18 | 7 | 20 |
| `ood_color` | Placement | 56.0% (84/150) | 37.3% (56/150) | 66.7% (100/150) | 51.3% (77/150) |
| | Color matching | 53.6% (45/84) | 62.5% (35/56) | 45.0% (45/100) | 36.4% (28/77) |
| `unmatched_3` | Left on the table | 30.7% (46/150) | 45.3% (68/150) | 34.0% (51/150) | 38.7% (58/150) |

### Outcomes per slot

`in_distribution`, 50 blocks per slot. The slot at y = +0.2 m always holds a bridge; the other two hold a cylinder and
a triangle in the task and a bridge in the ablation. "Not grasped" is the outcome `not_grasped`; color matching is per
slot.

| Policy | Blocks | Not grasped: bridge slot / middle / right | Color matching: bridge slot / middle / right |
|---|---|---|---|
| ACT round 1 | task (trained) | 0 / 0 / 0 | 31/50 / 31/49 / 29/50 |
| | all-bridge | 0 / **29** / **33** | 23/46 / 11/20 / 11/17 |
| ACT all-bridge | all-bridge (trained) | 0 / 0 / 2 | 27/50 / 30/48 / 27/48 |
| | task | 0 / **27** / **39** | 29/49 / 3/9 / 3/7 |
| SmolVLA round 1 | task (trained) | 0 / 0 / 7 | 30/48 / 27/46 / 32/43 |
| | all-bridge | 0 / **11** / **14** | 31/50 / 9/39 / 13/36 |
| SmolVLA all-bridge | all-bridge (trained) | 1 / 1 / 1 | 40/48 / 30/49 / 37/48 |
| | task | 0 / **29** / **34** | 33/50 / 6/21 / 7/15 |

## Findings

### Round 1

**1. The policies move the blocks well; the colors are the problem.** ACT puts 99% of the blocks of the trained
colors into a box and misses one grasp in all 900 blocks. SmolVLA misses more blocks, most of them with the new
colors (`ood_color`: 72% placed, 7 grasp failures). In both, almost every failed episode has a block in the wrong box.

**2. Both policies put one block in each box.** Blocks placed correctly per episode:

| Test | Model | 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|
| `in_distribution` | ACT | 7 | 18 | 2 | 23 |
| | SmolVLA | 5 | 19 | 8 | 18 |
| `same_color_2` | ACT | 9 | 19 | 21 | 1 |
| | SmolVLA | 11 | 19 | 18 | 2 |
| `same_color_1` | ACT | 5 | 42 | 3 | 0 |
| | SmolVLA | 14 | 32 | 4 | 0 |

- **`in_distribution`.** When every block takes a box of its own, one wrong block means two wrong blocks, so exactly
  2 correct cannot happen. ACT has it in 2 of 50 episodes: it fills the three boxes in an order that is right (3),
  partly right (1) or wrong (0).
- **`same_color_1`.** All three blocks belong in one box. ACT gets exactly one right in 42 of 50 episodes and its
  color matching is at chance (32%). It still spreads the blocks over the three boxes.
- **`same_color_2`.** At most 2 blocks can be right when the blocks fill all three boxes, and 2 is the most common
  result for both policies.

The training data shows this pattern in every episode: the three boxes always have the three block colors, one each
(see [the box color limitation](data_collection.md#limitation-box-colors)). The policies learned that pattern better
than they learned to match colors.

**3. A block without a box of its color still goes into a box.** ACT leaves none of these blocks on the table. SmolVLA
leaves 8% of them; its single success in `unmatched_1` is such an episode. Neither solves `unmatched_3`.

**4. New colors cost SmolVLA more than ACT.** From `in_distribution` to `ood_color`, ACT drops 12 points and SmolVLA
20. SmolVLA's color matching stays at 50%, but it places fewer blocks (72%). It matches white (26%) and brown (32%)
at chance and cyan (73%) better than any trained color. The intervals of the two models overlap, so 50 episodes do not
show which one generalizes better.

### All-bridge ablation

**5. Blocks that differ only in color neither help nor hurt color matching measurably.** On its own shapes ACT
drops from 46% to 36% and SmolVLA rises from 36% to 56%. The paired McNemar test finds neither change significant
(p = 0.23 and 0.06), and the two policies move in opposite directions. Color matching follows the same pattern
(ACT 61% to 58%, SmolVLA 65% to 74%). The SmolVLA gain is the largest change in the ablation. It also covers every
training color evenly (72% to 77%, against 61% to 68% in round 1), but it would need more episodes or seeds to
confirm. The shapes therefore do not look like a cue that the round 1 policies leaned on, nor like a distraction
that kept them from the colors.

**6. The other tests fail as in round 1, in the same way.** Without shape differences, both all-bridge policies still
fail `same_color_2`, `same_color_1` and the `unmatched` tests (0% to 4%), and nearly every failure is a wrong box.
All-bridge ACT still puts one block in each box: in `same_color_1` it gets exactly one block right in 44 of 50
episodes (round 1: 42), at chance color matching (35.5%). Blocks without a box still go into a box (left on the
table: 0% to 9%). New colors still cost SmolVLA more than ACT (32 points against 14). These failures come from the
training data, whose boxes always match the blocks one to one, not from the block shapes.

Blocks placed correctly per episode, all-bridge policies on all-bridge blocks:

| Test | Model | 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|
| `in_distribution` | ACT all-bridge | 8 | 18 | 6 | 18 |
| | SmolVLA all-bridge | 4 | 13 | 5 | 28 |
| `same_color_2` | ACT all-bridge | 6 | 20 | 23 | 1 |
| | SmolVLA all-bridge | 9 | 16 | 24 | 1 |
| `same_color_1` | ACT all-bridge | 3 | 44 | 3 | 0 |
| | SmolVLA all-bridge | 23 | 18 | 7 | 2 |

**7. Every policy fails on the other shape set, because it cannot grasp the blocks.** `in_distribution` falls to 0%
to 6% on the other shapes. The table of outcomes per slot shows why. The bridge slot, whose block is a bridge in
both shape sets, is never missed. In the two slots whose shape changed, ACT and all-bridge SmolVLA never grasp 27 to
39 of 50 blocks, and round 1 SmolVLA misses 11 to 14 and puts most of the rest into the wrong box (color matching 9/39
and 13/36, near chance). Even round 1 ACT, which grasps a bridge in its own slot every time, misses a bridge in 29 and
33 of 50 cases when it sits in the cylinder's or the triangle's slot. Each policy therefore learned a grasp per slot,
tied to the shape that slot had in training, rather than a grasp per shape. Of the blocks that reach a box, ACT still
matches about as well as on its own shapes (`in_distribution`: 54% against 61% and 58%). SmolVLA matches worse
(42% against 65%, and 54% against 74%); round 1 SmolVLA is near chance in the two changed slots. The results on the
other shape set therefore measure mostly the transfer of the grasp to new shapes, and for SmolVLA also a loss of color
matching on unfamiliar shapes.

Color matching on the own and the other shape set, with the 95% interval of the difference. The interval comes from
10,000 bootstrap samples drawn by episode, since the three blocks of one episode are not independent:

| Policy | Test | Own shapes | Other shapes | Difference (95% interval) |
|---|---|---|---|---|
| ACT round 1 | `in_distribution` | 61.1% | 54.2% | +6.9 [-8.2, +22.0] |
| | `ood_color` | 52.0% | 53.6% | -1.6 [-18.3, +14.6] |
| ACT all-bridge | `in_distribution` | 57.5% | 53.8% | +3.7 [-12.7, +19.0] |
| | `ood_color` | 52.7% | 62.5% | -9.8 [-26.2, +6.6] |
| SmolVLA round 1 | `in_distribution` | 65.0% | 42.4% | **+22.6** [+10.3, +34.8] |
| | `ood_color` | 50.0% | 45.0% | +5.0 [-9.0, +19.2] |
| SmolVLA all-bridge | `in_distribution` | 73.8% | 53.5% | **+20.3** [+6.4, +33.4] |
| | `ood_color` | 56.6% | 36.4% | **+20.2** [+4.5, +35.4] |

On the other shapes ACT places only 7 to 20 blocks in each changed slot, so its intervals are wide.

**8. "Left on the table" on the other shape set comes from failed grasps.** On the other shapes, 31% to 45% of the
`unmatched_3` blocks are left on the table, against 0% to 9% on the trained shapes. The rule for `on_table` does not
ask whether a block was ever lifted ([block outcomes](#block-outcomes)), so a block the policy could not grasp counts
as left on the table. The few successes of `unmatched_1` and `unmatched_3` on the other shapes (1 to 3 per test) are
most likely such episodes; the outcome log does not record whether a block that ends on the table was lifted.

## Summary of the all-bridge ablation

The ablation ([data_design.md](data_design.md#ablation-all-bridge)) asks two questions. Both datasets have the same
120 scenes, and each policy trains the same way on both; only the block shapes differ.

**Question 1: does a policy match by color, or lean on the block shapes?** It matches by color as far as it matches
at all. Without shape differences, color matching on the trained shapes stays where it was (findings 5 and 6).
The hard tests fail the same way with or without shapes, with one block in each box. That pattern comes from the
training data, whose boxes always match the blocks one to one. The shapes matter for the grasp: each policy learned
a grasp per slot with the shape it had there, and fails on blocks of another shape (finding 7). ACT's color matching
of the blocks it does place is unchanged on unfamiliar shapes. SmolVLA's drops by about 20 points, so unfamiliar
shapes also disturb its choice of box.

**Question 2: with the data fixed at 120 episodes, does giving the three blocks different shapes change how well a
policy puts each block into the box of its color?** No effect could be measured. On the trained shapes:

| Policy | Success: different shapes → one shape | Color matching: different shapes → one shape | Paired test on success |
|---|---|---|---|
| ACT | 46% → 36% | 61% → 58% | p = 0.23 |
| SmolVLA | 36% → 56% | 65% → 74% | p = 0.06 |

The two policies move in opposite directions, and neither change is significant. The variety of shapes also brings no
transfer to other shapes: both directions fail alike (0% to 6% in `in_distribution`).

**What the results cannot show.**

- With 50 episodes per test and one checkpoint per dataset and policy, only differences of about 25 points show.
  The SmolVLA gain of 20 points (p = 0.06) needs more episodes or training seeds to confirm or rule out.
- In the current datasets the shape is tied to the slot: the bridge is always at y = +0.2 m, the cylinder at 0 and
  the triangle at -0.2 m, so each slot has only one shape in either dataset. The variety tested is that the three
  blocks look different from each other, not that one slot shows several shapes. The answer to question 2 holds for
  this kind of variety only. Variety within a slot needs a dataset that puts several shapes in each slot.

## Limitations

- Each test and model ran once with seed 42. With 50 episodes, an interval spans about 25 points around 40% success.
- The training data has no distractor box. In `same_color_2`, `same_color_1` and the `unmatched` tests, the effect of
  the repeated or boxless colors cannot be told apart from that of the distractor boxes
  ([evaluation.md](evaluation.md#limitation-box-colors)).
- ACT and SmolVLA differ in training steps, batch size and learning rate, so the comparison between them is of the
  checkpoints, not of the two architectures. Within one policy the round 1 and all-bridge checkpoints differ only in
  the dataset.
- Each dataset trained one checkpoint per policy, with one seed. Finding 5 compares two checkpoints, not two
  training distributions.
- The outcome log records whether a block is in the wrong box, not which box. Findings 2 and 6 rest on the counts of
  correct blocks per episode.
- The outcome `on_table` does not record whether the block was ever lifted, so a block left on purpose and a block
  that was never grasped look the same (finding 8).

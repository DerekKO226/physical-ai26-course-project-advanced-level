# Model Evaluation: ACT and SmolVLA, Round 1

Results of the two policies trained on the round 1 dataset, run through the six evaluation tests of
[evaluation.md](evaluation.md). Run on 2026-12-15 and 2026-12-16.

**In short.** ACT succeeds in 46% of the `in_distribution` episodes and SmolVLA in 36%. Both drop to at most 4% as
soon as two blocks share a color or a block has no box of its color. Nearly every failure is a block in the wrong box:
both policies put one block in each box, and match colors only in part.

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

"On the table" means in no box and not held when the 60 s run out.

**`unmatched_3` ran in its earlier design.** The models ran before commit `07b3032` changed the test. Then it gave the
blocks 2 training colors, two blocks sharing one, and the boxes the 3 other training colors. Its results below are of
that design. Its logs fail the spec check of the current test, which the models have not run yet.

## Models

| | ACT | SmolVLA |
|---|---|---|
| Hub repo | [act-toy-blocks-color-matching-01](https://huggingface.co/taica-physical-ai-2026fw/act-toy-blocks-color-matching-01) | [smolvla-toy-blocks-color-matching-01](https://huggingface.co/taica-physical-ai-2026fw/smolvla-toy-blocks-color-matching-01) |
| Revision | `e25af97` | `e50c231` |
| Training data | `taica-physical-ai-2026fw/toy-blocks-color-matching-01`, all 120 episodes | the same |
| Training | 200,000 steps, batch 8, lr 1e-5 | 30,000 steps, batch 32, lr 1e-4 |
| Action chunk | 100 steps, all executed | 50 steps, all executed |
| Inputs | joint state (9), front and wrist images (480 x 640) | the same, plus the task text |
| Output | joint position targets and gripper (8) | the same |

The task text is the environment's: "pick up each block and place it into the box of the same color."

## How it was run

Every test and model ran once with the course project's `scripts/rollout.py` (commit `af0789e`, Isaac Sim 4.5,
LeRobot 0.4.4) in the simulator, headless with camera rendering, from the root of this folder:

```bash
python $COURSE_ROOT/scripts/rollout.py --task eval/color_matching_<setting>_eval.py \
    --policy_type lerobot-<act or smolvla> \
    --policy_checkpoint_path $COURSE_ROOT/checkpoints/<act or smolvla>-toy-blocks-color-matching-01 \
    --device cuda --enable_cameras --headless --seed 42 --eval_rounds 50 --num_envs 10
```

- 50 episodes per test, seed 42, at most 60 s each. Both models saw the same scenes.
- The task's blocks (bridge, cylinder, triangle) in training and in every test. The all-bridge ablation
  ([evaluation.md](evaluation.md#ablation-all-bridge)) has its dataset, but no model has been evaluated on it yet.
- `--num_envs 10` runs 10 episodes per round. It changes neither the scenes nor the results. It ran about 1.8 times
  faster per episode than 4. Each test took 23 to 29 minutes on one RTX 4090; all 12 took about 5 hours.
- The report comes from `python scripts/eval_report.py outputs/eval/*.jsonl` (step 3 of evaluation.md).

**Checks.** All 12 outcome logs passed the spec check of `eval/evaluation.ttl` at the time they were run: seed, time
limit, 50 episodes, colors and even combinations. Their episode outcomes match the course's rollout logs in all 600
episodes.

## Results

Success rate over 50 episodes, with the 95% Wilson interval:

| Test | ACT | SmolVLA |
|---|---|---|
| `in_distribution` | **46.0%** [33.0, 59.6] | 36.0% [24.1, 49.9] |
| `ood_color` | **34.0%** [22.4, 47.8] | 16.0% [8.3, 28.5] |
| `same_color_2` | 2.0% [0.4, 10.5] | 4.0% [1.1, 13.5] |
| `same_color_1` | 0.0% [0.0, 7.1] | 0.0% [0.0, 7.1] |
| `unmatched_1` | 0.0% [0.0, 7.1] | 2.0% [0.4, 10.5] |
| `unmatched_3` (earlier design) | 0.0% [0.0, 7.1] | 2.0% [0.4, 10.5] |

The other metrics, as defined in [evaluation.md](evaluation.md#3-report):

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
| `unmatched_3` | ACT | 0.0% (0/148) | - | 0.0% (0/150) | - |
| | SmolVLA | 0.0% (0/137) | - | 8.0% (12/150) | 60.0 |

Chance for color matching is 33% with three boxes. An `unmatched` episode can succeed only when its time runs out, so
its time is always 60 s.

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
| | SmolVLA | 49 | 0 | 0 |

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

## Findings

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
leaves 8% of them; its single successes in `unmatched_1` and `unmatched_3` are such episodes.

**4. New colors cost SmolVLA more than ACT.** From `in_distribution` to `ood_color`, ACT drops 12 points and SmolVLA
20. SmolVLA's color matching stays at 50%, but it places fewer blocks (72%). It matches white (26%) and brown (32%)
at chance and cyan (73%) better than any trained color. The intervals of the two models overlap, so 50 episodes do not
show which one generalizes better.

## Limitations

- Each test and model ran once with seed 42. With 50 episodes, an interval spans about 25 points around 40% success.
- The training data has no distractor box. In `same_color_2`, `same_color_1` and the `unmatched` tests, the effect of
  the repeated or boxless colors cannot be told apart from that of the distractor boxes
  ([evaluation.md](evaluation.md#limitation-box-colors)).
- The two models differ in training steps, batch size and learning rate, so the comparison is of the two checkpoints,
  not of the two architectures.
- The outcome log records whether a block is in the wrong box, not which box. Finding 2 rests on the counts of correct
  blocks per episode.

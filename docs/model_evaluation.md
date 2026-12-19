# Model Evaluation: ACT and SmolVLA

Results of the two policies trained on the round 1 dataset, run through the six evaluation tests of
[evaluation.md](evaluation.md). Run on 2026-12-15 and 2026-12-16. Two new models are trained on version 2 of the
dataset: see [Training on dataset version 2](#training-on-dataset-version-2) and
[Results on dataset version 2](#results-on-dataset-version-2). The sections before those two are about round 1.

**In short, round 1.** ACT succeeds in 46% of the `in_distribution` episodes and SmolVLA in 36%. Both drop to at most
4% as soon as two blocks share a color or a block has no box of its color. Nearly every failure is a block in the wrong
box: both policies put one block in each box, and match colors only in part.

**In short, version 2.** SmolVLA rises from 36% to 82% in `in_distribution`, because it matches the colors better. ACT
stays the same there (48%). Both fail every episode in which blocks share a color or a block has no box of its color.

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
that design, and its logs fail the spec check of the current test. Both models ran the current test on 2026-12-18 and
succeeded in 0 of 50 episodes; the comparison with version 2 uses those runs.

## Models

| | ACT | SmolVLA |
|---|---|---|
| Hub repo | [act-toy-blocks-color-matching-01](https://huggingface.co/taica-physical-ai-2026fw/act-toy-blocks-color-matching-01) | [smolvla-toy-blocks-color-matching-01](https://huggingface.co/taica-physical-ai-2026fw/smolvla-toy-blocks-color-matching-01) |
| Revision | `e25af97` (tag `v1`) | `e50c231` (tag `v1`) |
| Training data | `taica-physical-ai-2026fw/toy-blocks-color-matching-01`, all 120 episodes | the same |
| Training | 200,000 steps, batch 8, lr 1e-5 | 30,000 steps, batch 32, lr 1e-4 |
| Action chunk | 100 steps, all executed | 50 steps, all executed |
| Inputs | joint state (9), front and wrist images (480 x 640) | the same, plus the task text |
| Output | joint position targets and gripper (8) | the same |

The task text is the environment's: "pick up each block and place it into the box of the same color."

## How it was run

Every test and model ran once with the course project's `scripts/rollout.py` (commit `af0789e`, Isaac Sim 5.1,
LeRobot 0.4.4) in the simulator, headless with camera rendering, from the root of this folder:

```bash
python $COURSE_ROOT/scripts/rollout.py --task eval/color_matching_<setting>_eval.py \
    --policy_type lerobot-<act or smolvla> \
    --policy_checkpoint_path $COURSE_ROOT/checkpoints/<act or smolvla>-toy-blocks-color-matching-01 \
    --device cuda --enable_cameras --headless --seed 42 --eval_rounds 50 --num_envs 10
```

- 50 episodes per test, seed 42, at most 60 s each. Both models saw the same scenes.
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

## Training on dataset version 2

Version 2 of `taica-physical-ai-2026fw/toy-blocks-color-matching-01` (Hub commit `e1e111e`) has 360 episodes and
581,400 frames. Episodes 0 to 119 are version 1, unchanged; the 240 new ones bring every color case from 2 to 6
episodes and fill the box orders that version 1 lacked. Its dataset card has the details.

Both models train on all 360 episodes with the round 1 settings. Only the number of steps changes: the data is three
times as large, so three times the steps keep the number of epochs of round 1.

The new weights go to the Hub repos of round 1, as the dataset keeps its name across versions. The tag `v1` marks the
round 1 weights and `v2` the new ones; `main` follows the latest. Download each version into a folder of its own,
because `scripts/run_eval.sh` names its logs after the folder.

| | ACT | SmolVLA |
|---|---|---|
| Run name | `act_cm_r2` | `smolvla_cm_r2` |
| Hub repo | the round 1 repo, tag `v2` (commit `f870c07`) | the round 1 repo, tag `v2` (commit `55a7ccf`) |
| Training data | version 2, all 360 episodes | the same |
| Steps | 600,000 (round 1: 200,000) | 90,000 (round 1: 30,000) |
| Epochs | about 8.3, as in round 1 | about 5.0, as in round 1 |
| Batch | 8 | 32 |
| Learning rate | 1e-5, constant, backbone included | 1e-4 after 1,000 warmup steps, cosine decay to 2.5e-6 at step 90,000 |
| Checkpoint every | 60,000 steps | 30,000 steps |
| Status | done: 14.1 h on one RTX 5090, final training loss 0.0114 (round 1: 0.0179) | done on 2026-12-18: 11.7 h on one RTX 5090, final training loss 0.0010 (round 1: 0.0018) |

The rest is as in round 1: seed 1000, 8 data workers, no image augmentation, LeRobot 0.4.4. ACT uses the defaults of
LeRobot with an action chunk of 100. SmolVLA starts from the weights of `lerobot/smolvla_base`
(`models/smolvla_base_colormatching` holds them with this task's inputs and outputs). Its vision encoder is frozen and
only the action expert trains, with an action chunk of 50.

The commands, in the general shell from the root of this folder:

```bash
DS="--dataset.repo_id=taica-physical-ai-2026fw/toy-blocks-color-matching-01 --dataset.root=datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01-v2"
COMMON="--policy.device=cuda --policy.push_to_hub=false --seed=1000 --num_workers=8 --log_freq=200 --wandb.enable=true --wandb.project=26fw-physical-ai-course"

lerobot-train $DS $COMMON \
  --policy.path=models/smolvla_base_colormatching \
  --policy.scheduler_decay_steps=90000 \
  --steps=90000 --batch_size=32 --save_freq=30000 \
  --output_dir=outputs/train/smolvla_cm_r2 --job_name=smolvla_cm_r2

lerobot-train $DS $COMMON \
  --policy.type=act --policy.chunk_size=100 --policy.n_action_steps=100 \
  --policy.optimizer_lr=1e-5 --policy.optimizer_lr_backbone=1e-5 \
  --steps=600000 --batch_size=8 --save_freq=60000 \
  --output_dir=outputs/train/act_cm_r2 --job_name=act_cm_r2
```

The dataset folder comes from
`hf download taica-physical-ai-2026fw/toy-blocks-color-matching-01 --repo-type dataset --revision e1e111e51c9714f3916faf9767e6ecd762d15859 --local-dir datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01-v2`.

**SmolVLA needs `--policy.scheduler_decay_steps`.** LeRobot shortens the cosine schedule when training is shorter than
the decay steps, but does not lengthen it. Without the flag, the learning rate would reach 2.5e-6 at step 30,000 and
stay there for the last 60,000 steps.

## Results on dataset version 2

Run on 2026-12-18 with the `v2` weights, as in [How it was run](#how-it-was-run): the same seed, scenes, 10
environments, `rollout.py` and RTX 4090. Only the checkpoint folders differ
(`checkpoints/<act or smolvla>-toy-blocks-color-matching-01-v2`). The 12 tests ran one after another in about 5 hours.

**Checks.** All 12 outcome logs pass the spec check of `eval/evaluation.ttl`, and their outcomes match the course's
rollout logs in all 600 episodes. The colors and block positions are those of the round 1 runs in every episode, so the
runs can be compared in pairs.

Success rate over 50 episodes, with the 95% Wilson interval:

| Test | ACT, round 1 | ACT, version 2 | SmolVLA, round 1 | SmolVLA, version 2 |
|---|---|---|---|---|
| `in_distribution` | 46.0% | 48.0% [34.8, 61.5] | 36.0% | **82.0%** [69.2, 90.2] |
| `ood_color` | 34.0% | **50.0%** [36.6, 63.4] | 16.0% | 30.0% [19.1, 43.8] |
| `same_color_2` | 2.0% | 0.0% [0.0, 7.1] | 4.0% | 0.0% [0.0, 7.1] |
| `same_color_1` | 0.0% | 0.0% [0.0, 7.1] | 0.0% | 0.0% [0.0, 7.1] |
| `unmatched_1` | 0.0% | 0.0% [0.0, 7.1] | 2.0% | 0.0% [0.0, 7.1] |
| `unmatched_3` (current design) | 0.0% | 0.0% [0.0, 7.1] | 0.0% | 0.0% [0.0, 7.1] |

Exact McNemar test over the paired episodes (`scripts/eval_report.py --compare`):

| Test | A | B | Only A succeeds | Only B succeeds | p |
|---|---|---|---|---|---|
| `in_distribution` | ACT, round 1 | ACT, version 2 | 11 | 12 | 1 |
| | SmolVLA, round 1 | SmolVLA, version 2 | 3 | 26 | < 0.001 |
| | ACT, version 2 | SmolVLA, version 2 | 3 | 20 | < 0.001 |
| `ood_color` | ACT, round 1 | ACT, version 2 | 10 | 18 | 0.19 |
| | SmolVLA, round 1 | SmolVLA, version 2 | 5 | 12 | 0.14 |
| | ACT, version 2 | SmolVLA, version 2 | 17 | 7 | 0.06 |

The other metrics of version 2:

| Test | Model | Color matching | Placement | Left on the table | Time (s) |
|---|---|---|---|---|---|
| `in_distribution` | ACT | 61.3% (92/150) | 100.0% (150/150) | - | 26.0 |
| | SmolVLA | 87.9% (131/149) | 99.3% (149/150) | - | 26.2 |
| `ood_color` | ACT | 65.5% (97/148) | 98.7% (148/150) | - | 26.0 |
| | SmolVLA | 62.9% (83/132) | 88.0% (132/150) | - | 26.1 |
| `same_color_2` | ACT | 44.6% (66/148) | 98.7% (148/150) | - | - |
| | SmolVLA | 55.4% (82/148) | 98.7% (148/150) | - | - |
| `same_color_1` | ACT | 33.1% (49/148) | 98.7% (148/150) | - | - |
| | SmolVLA | 36.1% (52/144) | 96.0% (144/150) | - | - |
| `unmatched_1` | ACT | 38.5% (57/148) | 98.0% (98/100) | 0.0% (0/50) | - |
| | SmolVLA | 44.8% (65/145) | 96.0% (96/100) | 2.0% (1/50) | - |
| `unmatched_3` | ACT | 0.0% (0/148) | - | 0.7% (1/150) | - |
| | SmolVLA | 0.0% (0/144) | - | 4.0% (6/150) | - |

Every failed episode has a block in the wrong box, except 2 grasp failures of SmolVLA in `ood_color`.

The outcome logs now record the box of every block. Episodes by the number of different boxes the blocks ended in:

| Test | Model | 3 boxes | 2 boxes | 1 box | None |
|---|---|---|---|---|---|
| `same_color_2` | ACT | 41 | 9 | 0 | 0 |
| | SmolVLA | 37 | 13 | 0 | 0 |
| `same_color_1` | ACT | 43 | 7 | 0 | 0 |
| | SmolVLA | 32 | 16 | 2 | 0 |

**1. SmolVLA learned to match the trained colors.** Its color matching in `in_distribution` rises from 65% to 88%, and
each of the five colors is at 86% or more. It also places more blocks (91% to 99%).

**2. ACT did not.** It places every block, but its color matching stays at 61%. Of its 26 failed episodes, 12 swap two
blocks and 10 shift all three. It is right most often for the left box (74%) and least for the center one (50%).

**3. A gain on new colors is not shown.** Both models do better in `ood_color`, but 50 episodes are too few to tell
(p = 0.19 and 0.14). SmolVLA now drops 52 points from `in_distribution`; it misses 18 of 150 blocks and matches white at
chance (36%).

**4. Both still put one block in each box.** In `same_color_1` all three blocks belong in one box, but they end in three
different boxes in 43 (ACT) and 32 (SmolVLA) of 50 episodes. Version 2 has no repeated colors, distractors or blocks
without a box either, so it gives no example of these tests.

**Limitations.** Version 2 has three times the episodes and the models trained for three times the steps, so the gain of
SmolVLA cannot be put down to one of them. The [limitations](#limitations) of round 1 also apply, except the last one.

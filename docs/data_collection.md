# Data Collection

Goal: 180 episodes in one LeRobot v3 dataset, evenly spread over the 60 color cases, all recorded by the state machine
(the proposal planned about 10% from the keyboard; we dropped that). Steps 1, 2 and 3 run in the simulator shell,
steps 4 and 5 in the general shell.

```bash
export REPO_ID=<hf_user>/toy-blocks-color-matching
```

## 1. Check the scene

```bash
python scripts/preview_colors.py --enable_cameras --headless
python tests/sim/check_success.py --enable_cameras --headless
```

The first command saves images of all ten colors from both cameras, at the corners of the light range, in
`outputs/preview/`. If two colors look alike, change their RGB values in `color_matching/layout.py` and, for training
colors, in `specs/toy_blocks_color_matching/visual_task_object.ttl`. **Do this before recording**; the values are
fixed from then on. The second command places blocks by hand in right and wrong boxes and checks the success
condition.

## 2. Round 1: 120 episodes

```bash
python scripts/datagen/generate.py --enable_cameras --headless --round 1 --repo_id $REPO_ID
```

The script reads the dataset at start, prints how many episodes are missing, and continues from there. It stops when
every case has its 2 episodes. Run one recording script at a time: they write the same dataset.

| Option | Meaning |
|---|---|
| `--repo_id` | Dataset under `datasets/`, created or continued. Without it nothing is saved (dry run). |
| `--round` | `1`: 2 episodes per case. `2`: 3 episodes per case, counting those of round 1. |
| `--num_demos` | Stop after this many saved episodes. Default: when the round is complete. |
| `--num_envs` | `generate.py` only: environments that record in parallel. |
| `--seed` | Seed of colors, positions and light. Default: the current time. |

Stop with Ctrl+C: the dataset is closed and the next run continues. A process ended with `kill -9` leaves a dataset that
cannot be loaded.

**Keyboard.** `scripts/teleop.py` takes the same options except `--num_envs`; no episode of our dataset uses it. It
prints the key table. **B** starts an episode, **N** saves it, **R** discards it. **N** is refused while a block is not
in the box of its color; press **B** to go on. An episode is discarded after 60 seconds.

## 3. Round 2: 60 more episodes

Only after round 1 is verified (step 4) and the models are trained on it. Episodes 0 to 119 stay round 1.

```bash
python scripts/datagen/generate.py --enable_cameras --headless --round 2 --repo_id $REPO_ID
```

## 4. Verify the coverage

After each round, in the general shell:

```bash
python scripts/store.py ingest --dataset datasets/$REPO_ID
python scripts/store.py verify --store stores/toy-blocks-color-matching --spec specs/toy_blocks_color_matching/*.ttl
```

| Spec | Requirement |
|---|---|
| `visual_task_object.ttl` | At least 2 episodes for each of the 60 color-to-shape assignments. In every episode the three blocks have different colors, the three boxes have different colors, and every block has a box of its color. |
| `object_pose.ttl` | Each block's 10 cm x 10 cm start area in 3 x 3 cells, at least 5 episodes per cell |
| `image_augmentation.ttl` | Light intensity 4500 to 5500 in 3 bins, color temperature 5300 to 5900 K in 2 bins, at least 2 episodes per cell |

Every line must say `RESULT: coverage spec met`. The missing color cases alone:

```bash
python scripts/store.py query --store stores/toy-blocks-color-matching --query-file queries/missing_assignments.rq
```

## 5. Split and publish

Every tenth episode goes to validation, so both rounds are represented. This writes `${REPO_ID}_train` and
`${REPO_ID}_val` next to the full dataset:

```bash
SPLITS=$(python -c "
import json; n = 180
val = list(range(5, n, 10))
print(json.dumps({'train': [i for i in range(n) if i not in val], 'val': val}))")
lerobot-edit-dataset --repo_id $REPO_ID --operation.type split --operation.splits "$SPLITS"
```

For round 1 alone use `n = 120`. Publish the full dataset on the Hugging Face Hub when collection is complete:

```bash
hf upload $REPO_ID datasets/$REPO_ID --repo-type dataset
```

## How an episode is set up

- **Colors.** `planner.py` queues the cases that the dataset still misses, in random order. The box colors are the same
  three colors in a random order. A failed or discarded episode is not saved, and its case is queued again.
  See [Limitation: box colors](#limitation-box-colors).
- **Block positions.** Each block starts in one of its grid cells with the fewest episodes so far, at a random point in
  the cell. Round 2 therefore fills the gaps of round 1.
- **Light.** One disk light above the table. Intensity and color temperature are uniform in the recorded ranges.
- **Success.** The center of every block is in the box of its color, at least 1 cm away from the inner walls, above the
  floor and below the rim.

## Limitation: box colors

A case says which color each block shape gets (5 x 4 x 3 = 60); the boxes are not part of it.

- **Box colors.** The three boxes always have the three block colors. The dataset never has a box whose color no
  block has (a distractor).
- **Box order.** Each episode draws the left-to-right order of the boxes at random. Neither the planner nor the coverage
  spec balances it. With 2 episodes per case, a case cannot show all 6 orders.

In the 120 episodes of round 1:

| What | Episodes |
|---|---|
| Each of the 6 box orders | 14 to 26 |
| Box of each block shape on the left, center or right | 34 to 46 |
| Each color on the left, center or right box | 16 to 30 (purple on the right: 16) |
| Cases whose 2 episodes have the same box order | 14 of 60 cases |

The random order keeps a policy from linking a block shape to a box position, but how evenly the orders are spread is
left to chance. The evaluation tests with a distractor box are affected by the first point, see
[evaluation.md](evaluation.md#limitation-box-colors).

## Dataset columns

60 frames per second. The task text is the same in every episode:
`pick up each block and place it into the box of the same color.`

| Column | Shape | Content |
|---|---|---|
| `observation.images.front`, `observation.images.wrist` | 480 x 640 x 3 | Camera images |
| `observation.state` | 9 | 7 arm joints, 2 gripper joints |
| `action` | 8 | 7 joint targets, gripper (1 open, -1 closed) |
| `object_position.<block>` | 3 | Block position (m), robot base at the origin |
| `object_color.<block or box>` | 3 | Linear RGB of `bridge_block`, `cylinder_block`, `triangle_block`, `box_left`, `box_center`, `box_right` |
| `lighting.light` | 2 | Intensity, color temperature (K) |

`meta/collection_log.jsonl` lists the method (`state_machine` or `teleop`), round and seed of every episode. Both
recording scripts print the count per method at start.

## Ablation: all bridge

A second dataset where a bridge block sits in every slot, so the three blocks differ only in color. It is recorded
episode by episode from the scenes of the task's dataset: episode *i* has the block colors, the box order, the block
start positions and the light (intensity, color temperature) of episode *i* there. Only the block shapes differ, and
with them the block height (4.8 cm) and the grasp height of the state machine.

In the simulator shell, after the task's round 1 is complete:

```bash
python scripts/datagen/generate.py --enable_cameras --headless --round 1 --shapes all_bridge \
    --replay_from datasets/$REPO_ID --repo_id ${REPO_ID}-all-bridge
```

| Option | Meaning |
|---|---|
| `--shapes` | `mixed` (default): bridge, cylinder, triangle. `all_bridge`: a bridge in every slot (environment `HCIS-ToyBlocksColorMatching-AllBridge-SingleArm-v0`). |
| `--replay_from` | Dataset whose scenes to repeat, in its episode order. Round 1 repeats its first 120 episodes, round 2 its first 180. Needs `--num_envs 1`. |

- **Continuing.** As for the task, a second run continues after the episodes already saved.
- **Failures.** A failed attempt is tried again with the same scene. After 3 failures of one scene the run stops and
  closes the dataset rather than skip it, so that the episodes stay paired; it says which source episode failed.
- **Columns.** The dataset has the same columns. The block names are slots: `object_position.cylinder_block` is the
  bridge in the middle slot (y = 0), which the cylinder holds in the task.
- **Log.** `meta/collection_log.jsonl` also has `shapes` and `source_episode` for every episode.
- **Verify.** Step 4 applies unchanged. In addition, the first frame of every episode should match the source episode
  of the same index: colors and light exactly, block positions to within 2 mm. The blocks of the first episode of every
  run settle up to 1.5 mm away from where they were placed; the other episodes match to a few micrometres.

## Differences from the course project

- The scene is rendered 60 extra times after a reset, not 5. The renderer blends successive images, so with 5 the first
  frames of an episode still show the colors of the previous one. Rollouts of this environment get the same setting.

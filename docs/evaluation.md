# Evaluation

The proposal's three tests (section 6) as four settings, and two more where some block colors have no box, each of 50
episodes, seed 42. Every model sees the same scenes.
The course project's `scripts/rollout.py` runs them unchanged and reports the success rate; the eval files also write
an outcome log with what the proposal's other metrics need. Steps 1 and 2 run in the simulator shell, step 3 in the
general shell.

| Setting | Eval file | Block colors per episode | Combinations |
|---|---|---|---|
| `in_distribution` | `eval/color_matching_in_distribution_eval.py` | 3 different training colors | 10, 5 episodes each |
| `ood_color` | `eval/color_matching_ood_color_eval.py` | 3 different colors never used in training | 10, 5 episodes each |
| `same_color_2` | `eval/color_matching_same_color_2_eval.py` | 2 training colors, two blocks share one | 20, 2 or 3 episodes each |
| `same_color_1` | `eval/color_matching_same_color_1_eval.py` | 1 training color for all three blocks | 5, 10 episodes each |
| `unmatched_1` | `eval/color_matching_unmatched_1_eval.py` | 3 different training colors; no box has one of them | 30, 1 or 2 episodes each |
| `unmatched_3` | `eval/color_matching_unmatched_3_eval.py` | 3 different training colors; no box has any of them | 10, 5 episodes each |

In every setting the three boxes have different colors from the same palette, including every block color but the
ones of the `unmatched` settings; a box whose color no block has is a distractor. In `unmatched_3` the palette has
only 2 colors left for the boxes, so the third box takes a random OOD color. A block whose color no box has
belongs on the table: it must end in no box and not lifted. An episode with such a block succeeds when its time runs
out with every block where it belongs, so it never ends early. In a combination the colors without a box count too:
in `unmatched_1` "blue-green-red without red" and "blue-green-red without blue" are two. Everything else is as in
training: block positions within +-5 cm of their reference points (new samples), the box positions, the light ranges,
the task text and the 60 s limit.

## Ablation: all bridge

For the all-bridge ablation ([data_collection.md](data_collection.md#ablation-all-bridge)) each test has a second eval
file, `eval/color_matching_all_bridge_<setting>_eval.py`, with a bridge block in every slot. The scenes do not depend
on the shapes, so episode *i* of a test has the same colors, positions and light in both files. Run the models of
both datasets on both files to compare them ([step 1](#1-run-the-tests) shows the four runs per policy). The
weights of either dataset run with the same command; only the checkpoint and the shapes change. The outcome log
records `"shapes": "all_bridge"` in its header, and the report shows those logs in a section of their own per
checkpoint, `<checkpoint> (shapes: all_bridge)`.

## Limitation: box colors

The training data never has a distractor box: its three boxes always have the three block colors
([data_collection.md](data_collection.md#limitation-box-colors)). Some tests have one:

| Setting | Distractor boxes |
|---|---|
| `in_distribution`, `ood_color` | 0 |
| `same_color_2`, `unmatched_1` | 1 |
| `same_color_1` | 2 |
| `unmatched_3` | 3: the 2 other training colors and 1 OOD color |

A drop in `same_color_2`, `same_color_1` and the `unmatched` settings therefore cannot be told apart between their
block colors and the distractor boxes, which are both new to the policy. Only `in_distribution` and `ood_color` show
the boxes as in training. Like the training data, every test draws the box order at random and does not balance it.

## 1. Run the tests

`scripts/run_eval.sh` runs the six tests for one checkpoint and one shape set, one after the other:

```bash
scripts/run_eval.sh --policy_type lerobot-act --checkpoint <checkpoint>/pretrained_model --shapes mixed
```

| Option | Meaning |
|---|---|
| `--policy_type` | `lerobot-act` or `lerobot-smolvla` |
| `--checkpoint` | The weights, of a model trained on either dataset |
| `--shapes` | `mixed` (default): `eval/color_matching_<setting>_eval.py`. `all_bridge`: `eval/color_matching_all_bridge_<setting>_eval.py` |
| `--settings` | Some of the tests, e.g. `"in_distribution ood_color"`. Default: all six |
| `--num_envs` | Environments in parallel, default 10 |
| `--dry_run` | Print the commands only |
| `-- <args>` | More `rollout.py` flags, passed last; `-- --eval_rounds 2` makes a short check that the spec check rejects |

For the all-bridge ablation, run each policy's two checkpoints on both shape sets:

```bash
scripts/run_eval.sh --policy_type lerobot-act --checkpoint <ACT trained on -01> --shapes mixed
scripts/run_eval.sh --policy_type lerobot-act --checkpoint <ACT trained on -01> --shapes all_bridge
scripts/run_eval.sh --policy_type lerobot-act --checkpoint <ACT trained on -01-all-bridge> --shapes mixed
scripts/run_eval.sh --policy_type lerobot-act --checkpoint <ACT trained on -01-all-bridge> --shapes all_bridge
```

A failed test does not stop the others. The console output of each test goes to
`outputs/eval_runs/<checkpoint name>_<shapes>_<setting>.log`. The summary, with each test's exit status, outcome log
and success rate, goes to `outputs/eval_runs/<checkpoint name>_<shapes>_summary.txt`. At the end the script prints the
`eval_report.py` command for those outcome logs.

Each test is one run of the course's `rollout.py`, which you can also start by hand from the root of this folder:

```bash
python $COURSE_ROOT/scripts/rollout.py --task eval/color_matching_in_distribution_eval.py \
    --policy_type lerobot-act --policy_checkpoint_path <checkpoint>/pretrained_model \
    --device cuda --enable_cameras --headless --seed 42 --eval_rounds 50 --num_envs 10
```

The course's [rollout guide](../../physical-ai26-course-project/docs/rollout.md) describes the other flags. Keep
`--seed 42`, `--eval_rounds 50` and the default 60 s episodes (no `--episode_length_s`): the spec check requires them.

**How the scenes stay the same.** `color_matching/evaluation.py` derives the scene of an episode (block colors, box
colors, block positions) from the setting, the seed and the episode id that rollout counts. The light comes from the
course's randomization, keyed the same way. `--num_envs` only changes which environment runs an episode, and an
episode that succeeds early and restarts gets its own scene again.

Each run writes two logs:

| Log | Written by | Content |
|---|---|---|
| `outputs/rollout/<time>.jsonl` | `rollout.py` | Status, start positions and light of every episode; the official success rate |
| `outputs/eval/<time>.jsonl` | the eval file's `outcome_log` term | The same, plus the colors (`factors.object_color`), every block's outcome, the completion time, the rollout command, the block shapes (`shapes`) and the training dataset (`train_dataset`) |

Both are written at the step an episode ends, so they agree episode by episode. Like rollout, the outcome log leaves
out the episodes past `--eval_rounds` that the extra environments of the last round run.

`train_dataset` is `dataset.repo_id` of the checkpoint's `train_config.json`, which LeRobot writes next to the weights
(for example `taica-physical-ai-2026fw/toy-blocks-color-matching-01`). It is `null` when there is none.

## 2. Check a test without a model (optional)

```bash
python tests/sim/check_eval_settings.py --enable_cameras --headless --task eval/color_matching_same_color_1_eval.py
```

Runs the state machine in the setting the way rollout runs a policy, checks the outcome log against what the episodes
did, and saves the first front image of every episode to `outputs/eval_check/`. The state machine puts every block in
the middle of its box, so in `same_color_1` the third block often lands on the other two: a placement error, not a
wrong box. The box holds three blocks side by side (`tests/sim/check_success.py`).

## 3. Report

```bash
python scripts/eval_report.py outputs/eval/<in_distribution>.jsonl outputs/eval/<ood_color>.jsonl ... --out report.md
```

Pass one log per setting and model; the model is the logged `--policy_checkpoint_path`. The report first checks every
log against [eval/evaluation.ttl](../eval/evaluation.ttl) with SHACL (`color_verification/evaluation/shapes.ttl`):

- the log is of a known setting, with seed 42, the 60 s time limit and 50 counted episodes;
- every block and box color belongs to the setting's palette (a box may also take an OOD color in `unmatched_3`),
  the blocks have the setting's number of different colors,
  the three boxes have different colors, and the number of block colors no box has is the setting's (0 but in the
  `unmatched` settings);
- the color combinations of the setting have episode counts that differ by at most one.

A log that breaks a rule is reported and marked "no" under *Follows the test*. Then it prints, per model, under a
line "Trained on" with a link to the training dataset's Hub page. For logs written before `train_dataset` existed,
the report reads the training dataset from the checkpoint; it shows "unknown" when the checkpoint is not there:

| Metric | Definition |
|---|---|
| Success | Episodes in which every block ends in the box of its color, with the 95% Wilson interval |
| Gap | Success of `in_distribution` minus the success of the setting, in percentage points |
| Color matching | Of the blocks in a box, the share in the box of their color (chance: 33% with three boxes); also per block color. A block whose color no box has is never in the box of its color |
| Placement | Of the blocks whose color a box has, the share in a box |
| Left on the table | Of the blocks whose color no box has, the share left on the table (`unmatched` settings) |
| Time | Mean time of the successful episodes |
| Failures | Failed episodes by cause, see below |

The coverage of the training data is the `store.py verify` report ([data_collection.md](data_collection.md), step 4).

**Block outcomes and failure causes.** At the end of an episode every block gets one outcome. "In a box" means its
root is within the outer walls of a box and less than 5 cm above the rim.

| Block outcome | Meaning | Failure cause |
|---|---|---|
| `correct` | Inside the box of its color, as the success term checks (1 cm from the inner walls, below the rim) | - |
| `on_table` | No box has its color, and it ends in no box and not lifted | - |
| `wrong_box` | In a box of another color, or in any box when no box has its color | wrong box |
| `placement_error` | In the box of its color, but not inside the 1 cm margin or not below the rim | placement error |
| `dropped` | Was lifted 2 cm above its resting height, ended outside the boxes | drop during transport |
| `held` | Lifted when the time ran out | timeout |
| `not_grasped` | Never lifted, outside the boxes | grasp failure |

A failed episode counts under the first cause in the order of this table that one of its blocks has.

## 4. Compare with the training data

The outcome log has the colors, so the color axis can compare it with the dataset; the course's rollout log cannot be
used here, because it has no colors:

```bash
python scripts/store.py compare --store stores/toy-blocks-color-matching \
    --spec specs/toy_blocks_color_matching/visual_task_object.ttl --rollout-log outputs/eval/<time>.jsonl
```

For every color assignment of the runs it shows the dataset's episodes of it, whether that meets the spec's minimum
("seen") and the success rate. All `in_distribution` assignments are seen; those of the other settings are not.
The other two specs compare the start positions and the light the same way.

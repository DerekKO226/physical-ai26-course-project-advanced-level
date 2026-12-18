# Same-Color Block Sorting Without Color Names in the Instruction

[中文研究報告：SmolVLA 實驗方法、結果與限制](report.md)

Group 4, advanced level project. A single Franka arm in Isaac Sim puts three blocks into the boxes of the same color,
while the task text names no color. This folder covers the **data collection** and the **evaluation tests** of the
proposal: the task environment, the state machine that records every episode, a keyboard teleoperation script (not
used for the dataset), the coverage check of the recorded dataset, and the six test settings that the course's
`rollout.py` runs, with their outcome log, spec check and metrics.

This branch adds the [SmolVLA research schedule and results](docs/smolvla_schedule.md),
the [three-shape control](docs/smolvla_control.md) and a separate
[hybrid matching experiment](docs/smolvla_audit.md). The hybrid's RGB
algorithm selects the destination. Its scores measure the complete system.

## Pure SmolVLA results

Both runs use 360 demonstrations covering all ordered three-color layouts.
Each cell counts episodes satisfying the full task on seed 42. Evaluation
uses the course simulator and a [queued-action runner](scripts/rollout_cached.py).
It skips unused observation conversions while SmolVLA executes queued actions.

| Test | [Aligned360](docs/expert_report.md) | [Turns360](docs/turns_report.md) |
|---|---:|---:|
| in_distribution | 24/50 | 21/50 |
| ood_color | 10/50 | 9/50 |
| same_color_2 | 0/50 | 1/50 |
| same_color_1 | 0/50 | 0/50 |
| unmatched_1 | 1/50 | 1/50 |
| unmatched_3 | 0/50 | 1/50 |

The [additional supervised pilot](docs/repeated_report.md) used repeated-color
demonstrations and lost 22 previously successful training-color episodes.
See the [full report](report.md) for error counts and the limits of the comparison.

## SmolVLA with RGB matching and release spacing

On seed 42 the combined system cleared the 40/50 threshold in each of
the four proposal settings. It failed both additional no-match diagnostics.
See the [team verifier report](docs/spacing_report.md) and
[episode logs](docs/results_spacing/).

| Test | RGB pilot | RGB + spaced releases |
|---|---:|---:|
| in_distribution | 50/50 | 49/50 |
| ood_color | 50/50 | 49/50 |
| same_color_2 | 50/50 | 49/50 |
| same_color_1 | 30/50 | 49/50 |
| unmatched_1 (diagnostic) | 0/50 | 0/50 |
| unmatched_3 (4882f4c) | untested | 0/50 |

The RGB frontend always chooses a box. A block without a matching box
should stay on the table, so this is a systematic limitation. For matching
scenes the spacing correction moves later releases along the box's long
axis when estimated destinations repeat. This uses an explicit kinematic
action correction in addition to SmolVLA. The four failures were two
triangle grasp failures and two cylinder placement errors. The fixed
benchmark informed the design. It is not an independent blind test.
The pilot ran one environment for the four main settings and the new
run used ten, so the change does not isolate a causal effect.

Run details are in the [research schedule](docs/smolvla_schedule.md).
The original 120 demonstrations cover all 60 ordered assignments twice.
There are six possible box orders per assignment and 106 of 360 joint
layouts appeared. The four proposal settings always offer a match.
Repeated colors share a destination and unused boxes are distractors.

> [!NOTE]
> **Known limitation: box colors.** The 60 color cases fix only the colors of the blocks. The boxes always have the
> three block colors, in a random order that nothing balances, so the training data has no distractor box. The tests
> `same_color_2`, `same_color_1` and the `unmatched` settings do have distractors, so a drop there may come from the
> block colors or from the distractors. See [docs/data_collection.md](docs/data_collection.md#limitation-box-colors)
> and [docs/evaluation.md](docs/evaluation.md#limitation-box-colors).

## Dataset

The dataset is public on the Hugging Face Hub:
[taica-physical-ai-2026fw/toy-blocks-color-matching-01](https://huggingface.co/datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01).

> [!IMPORTANT]
> **Pushing to the dataset requires permission.** Downloading needs no account, but uploading episodes or files needs
> write access to the `taica-physical-ai-2026fw` organization. Request that access before you push.

| Item | Value |
|---|---|
| Round | 1 of 2 |
| Episodes | 120: 2 for each of the 60 color cases, all recorded by the state machine |
| Frames | 193,800 at 60 fps |
| Format | LeRobot v3.0 |

Download it into `datasets/`, where the scripts look for it:

```bash
hf download taica-physical-ai-2026fw/toy-blocks-color-matching-01 --repo-type dataset \
    --local-dir datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01
```

## Evaluation results
### Definition of test
| Test | Condition |
|---|---|
| `in_distribution` | 3 training colors, one box each |
| `ood_color` | 3 colors never used in training, one box each |
| `same_color_2` | Two blocks share a color; 1 distractor box |
| `same_color_1` | All three blocks share a color; 2 distractor boxes |
| `unmatched_1` | One block has no box of its color and belongs on the table |
| `unmatched_3` | No block has a box of its color; all belong on the table |

> A distractor is a box whose color no block has.

### Table of results
ACT and SmolVLA, trained on round 1, ran through the six tests: ACT succeeds in 46% of the `in_distribution` episodes,
SmolVLA in 36%, and both in at most 4% once blocks share a color or a block has no box. See
[docs/model_evaluation.md](docs/model_evaluation.md).

| Test | ACT | SmolVLA |
|---|---|---|
| `in_distribution` | **46.0%** [33.0, 59.6] | 36.0% [24.1, 49.9] |
| `ood_color` | **34.0%** [22.4, 47.8] | 16.0% [8.3, 28.5] |
| `same_color_2` | 2.0% [0.4, 10.5] | 4.0% [1.1, 13.5] |
| `same_color_1` | 0.0% [0.0, 7.1] | 0.0% [0.0, 7.1] |
| `unmatched_1` | 0.0% [0.0, 7.1] | 2.0% [0.4, 10.5] |
| `unmatched_3` (legacy two-color setup) | 0.0% [0.0, 7.1] | 2.0% [0.4, 10.5] |

### Next experiments
Why do the policies choose the wrong box even in `in_distribution`? [docs/improvement_plan.md](docs/improvement_plan.md)
plans a diagnosis and a test of the action horizon at inference, without retraining, to run on an Nvidia Brev VM.

## How it relates to the course project

The folder has the layout of `physical-ai26-course-project` and runs on top of it. The course project provides the
two Python environments, the single-arm Franka template, the LeRobot recorder, the keyboard device and the
verification store. Only what this task adds is here. The USD files are our own; none come from the Entry Level.

| Path | Content |
|---|---|
| `packages/simulator/src/color_matching/layout.py` | Colors (RGB), block and box sizes, start positions |
| `packages/simulator/src/color_matching/planner.py` | Which colors and positions each episode gets, so that a round ends evenly covered |
| `packages/simulator/src/color_matching/tasks/` | Environment `HCIS-ToyBlocksColorMatching-SingleArm-v0` and its success condition |
| `packages/simulator/src/color_matching/datagen/state_machine/` | State machine: bridge, cylinder, triangle |
| `packages/simulator/assets/objects/` | USD files, written by `scripts/make_assets.py` |
| `packages/data_verification/src/color_verification/` | New axis Visual Task Object: color combinations (ontology, SHACL, counts) |
| `packages/simulator/src/color_matching/evaluation.py` | The scenes of the six evaluation tests, one per episode id |
| `packages/data_verification/src/color_verification/evaluation/` | Spec check (ontology, SHACL) and metrics of the evaluation logs |
| `specs/toy_blocks_color_matching/` | Coverage requirements of the three axes |
| `eval/` | Eval files of the six tests for `rollout.py`, and `evaluation.ttl`, the tests as a spec |
| `scripts/` | `preview_colors.py`, `datagen/generate.py`, `teleop.py`, `store.py`, `eval_report.py` |
| `datasets/`, `stores/`, `outputs/` | Written at run time, not in git |

## Setup

1. Put the course project (commit `60e3e6e` or later) next to this folder, or set `COURSE_ROOT` to its path. Install
   its two environments there, as in its `docs/getting_started.md`: `make install-gen` (or `make install-dev` for the
   tests) and `make install-sim`.
2. In this folder, use one shell per environment:

   | Shell | Command | Used for |
   |---|---|---|
   | Simulator | `source scripts/sim_env.sh` | preview, recording, rollout |
   | General | `source scripts/gen_env.sh` | verification, evaluation report, `make test`, LeRobot tools |

Then follow [docs/data_collection.md](docs/data_collection.md) and [docs/evaluation.md](docs/evaluation.md).
[docs/data_design.md](docs/data_design.md) lists the colors, the color sets, the scene and the tests.

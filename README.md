# Same-Color Block Sorting Without Color Names in the Instruction

Group 4, advanced level project. A single Franka arm in Isaac Sim puts three blocks into the boxes of the same color,
while the task text names no color. This folder covers the **data collection** and the **evaluation tests** of the
proposal: the task environment, the state machine that records every episode, a keyboard teleoperation script (not
used for the dataset), the coverage check of the recorded dataset, and the six test settings that the course's
`rollout.py` runs, with their outcome log, spec check and metrics.

Training is not part of it yet.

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
| `unmatched_3` | 3 training colors and no box of any of them (the 2 other training colors and 1 OOD color); all belong on the table |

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
| `unmatched_3` | 0.0% [0.0, 7.1] | 0.0% [0.0, 7.1] |

The same policies trained on the all-bridge ablation (below) succeed in 36% (ACT) and 56% (SmolVLA) of the
`in_distribution` episodes on all-bridge blocks, a change from round 1 that 50 episodes do not show to be significant,
and fail the other tests the same way. Every policy fails on the block shapes it was not trained on, because it cannot
grasp them. [docs/model_evaluation.md](docs/model_evaluation.md) defines how every outcome is judged and has all the
results.

### Ablation test
**Ablation: all bridge.** A second dataset with a bridge block in every slot repeats the scenes of this one episode by
episode, so the blocks differ only in color. Each evaluation test has an all-bridge eval file too. The dataset is
[taica-physical-ai-2026fw/toy-blocks-color-matching-01-all-bridge](https://huggingface.co/datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01-all-bridge), 120 episodes paired with
those of round 1; the table above does not include its results. Download it next to the first:

```bash
hf download taica-physical-ai-2026fw/toy-blocks-color-matching-01-all-bridge --repo-type dataset \
    --local-dir datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01-all-bridge
```

See
[docs/data_design.md](docs/data_design.md#ablation-all-bridge),
[docs/data_collection.md](docs/data_collection.md#ablation-all-bridge) and
[docs/evaluation.md](docs/evaluation.md#ablation-all-bridge).

## Project page

The page in `site/` presents the Advanced Level report on GitHub Pages:
https://derekko226.github.io/physical-ai26-course-project-advanced-level/. The workflow
`.github/workflows/pages.yml` publishes it on every push to `main` that changes `site/` or `report/figures/`. It
needs **Settings → Pages → Source: GitHub Actions** once. The page takes its figures from `report/figures/`; the
numbers of its results chart are copied by hand from Tables 8 and 9 of the report into `site/assets/script.js`.

To preview it locally:

```bash
make site && python3 -m http.server 8765 --directory _site
```

## How it relates to the course project

The folder has the layout of `physical-ai26-course-project` and runs on top of it. The course project provides the
two Python environments, the single-arm Franka template, the LeRobot recorder, the keyboard device and the
verification store. Only what this task adds is here. The USD files are our own; none come from the Entry Level.

| Path | Content |
|---|---|
| `packages/simulator/src/color_matching/layout.py` | Colors (RGB), block and box sizes, start positions, the shape in each block slot (`mixed` or `all_bridge`) |
| `packages/simulator/src/color_matching/planner.py` | Which colors and positions each episode gets, so that a round ends evenly covered; the replay of a dataset's scenes for the ablation |
| `packages/simulator/src/color_matching/tasks/` | Environments `HCIS-ToyBlocksColorMatching-SingleArm-v0` and `HCIS-ToyBlocksColorMatching-AllBridge-SingleArm-v0`, and their success condition |
| `packages/simulator/src/color_matching/datagen/state_machine/` | State machine: bridge, cylinder, triangle; grasp height by shape |
| `packages/simulator/assets/objects/` | USD files, written by `scripts/make_assets.py` |
| `packages/data_verification/src/color_verification/` | New axis Visual Task Object: color combinations (ontology, SHACL, counts) |
| `packages/simulator/src/color_matching/evaluation.py` | The scenes of the six evaluation tests, one per episode id |
| `packages/data_verification/src/color_verification/evaluation/` | Spec check (ontology, SHACL) and metrics of the evaluation logs |
| `specs/toy_blocks_color_matching/` | Coverage requirements of the three axes |
| `eval/` | Eval files of the six tests for `rollout.py`, an all-bridge copy of each, and `evaluation.ttl`, the tests as a spec |
| `scripts/` | `preview_colors.py`, `datagen/generate.py`, `teleop.py`, `store.py`, `run_eval.sh` (the six tests of one checkpoint), `eval_report.py` |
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
[docs/data_design.md](docs/data_design.md) lists the colors, the color sets, the scene, the tests and the all-bridge
ablation.

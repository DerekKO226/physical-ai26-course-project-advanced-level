# Same-Color Block Sorting Without Color Names in the Instruction

Group 4, advanced level project. A single Franka arm in Isaac Sim puts three blocks into the boxes of the same color,
while the task text names no color. This folder covers the **data collection** part of the proposal: the task
environment, the state machine that records every episode, a keyboard teleoperation script (not used for
the dataset), and the coverage check of the recorded dataset.

Training, rollouts and the three evaluation tests are not part of it yet.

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
| `specs/toy_blocks_color_matching/` | Coverage requirements of the three axes |
| `scripts/` | `preview_colors.py`, `datagen/generate.py`, `teleop.py`, `store.py` |
| `datasets/`, `stores/`, `outputs/` | Written at run time, not in git |

## Setup

1. Put the course project (commit `60e3e6e` or later) next to this folder, or set `COURSE_ROOT` to its path. Install
   its two environments there, as in its `docs/getting_started.md`: `make install-gen` (or `make install-dev` for the
   tests) and `make install-sim`.
2. In this folder, use one shell per environment:

   | Shell | Command | Used for |
   |---|---|---|
   | Simulator | `source scripts/sim_env.sh` | preview, recording |
   | General | `source scripts/gen_env.sh` | verification, `make test`, LeRobot tools |

Then follow [docs/data_collection.md](docs/data_collection.md).

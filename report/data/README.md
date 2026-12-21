# Data behind the report

The report only collects what the three studies recorded. No model was trained, run or evaluated again.

| Study | Branch | Commit read | Records used |
|---|---|---|---|
| Direction 2, dataset features | `feat/all-bridge-ablation` | `cbb2b44` | `docs/model_evaluation.md`, `docs/data_design.md`, `docs/data_collection.md`, `docs/evaluation.md` |
| Direction 2, version 2 | `main_b0e4114_ko` | `343687d` | `docs/model_evaluation.md` ("Training on dataset version 2" and "Results on dataset version 2"), dataset card `e1e111e` on the Hub |
| Direction 1, ACT + BlockMatcher | `ACT_Eric` | `df1b012` | `notes/act/report_draft.md`, `notes/act/REPRODUCE_advanced.md`, `notes/act/experiment_log.md` (sections 12.26 to 12.30) |
| Direction 1, SmolVLA + RGB matcher | `smolVLA_advance` | `252ab5b` | `report.md`, `docs/*_report.md`, `docs/smolvla_audit.md`, `docs/smolvla_schedule.md`, `docs/pure_errors.csv`, `docs/comparisons/*.jsonl` |

`results.json` holds the numbers of Figure 9. The paired comparisons (exact McNemar) of version 2 with round 1 are in
`docs/model_evaluation.md`. The one with Aligned360 was computed from the recorded outcome logs of both studies; those of
version 2 are local and gitignored (`outputs/eval/20261218-*.jsonl`).

| Figure file | Source |
|---|---|
| `fig_tests.png` | `outputs/eval_check/*.png` (first front image of state machine episodes, shared environment), cut and labeled by `make_figures.py` |
| `fig_demo.png` | `outputs/videos/episode_000.mp4` (episode 0 of the round 1 dataset), frames picked by `make_figures.py` |
| `advanced_wrist_front.png` | Screenshot of episode 0 of `toy-blocks-color-matching-01` in the LeRobot dataset visualizer, taken by hand on 2026-12-19 |
| `fig_coverage.png` | `stores/toy-blocks-color-matching/figures/*.png` (`store.py verify`, round 1), put side by side |
| `fig_loss_b.png`, `fig_rollout_same1_b.jpg`, `fig_rollout_novel_b.jpg` | `notes/act/figures/` of branch `ACT_Eric`, unchanged |
| `fig_loss_a.png` | `loss_a.csv` |
| `fig_ablation.png` | `results.json` |
| `fig_architectures.png` | Drawn by `make_figures.py` from the descriptions in the records of both studies of Direction 1 |

`loss_a.csv` holds every logged `train/loss` value of the plain policies (one per 200 steps), exported on 2026-12-19 from the private
W&B project `26fw-physical-ai-course`. Runs and their ids: `act_cm_r1` (`lk5m5dcf`), `act_cm_r2` (`8ow3bp0n`), `act_cm_r1_all_bridge` (`0qamgnwt`), `smolvla_cm_r1` (`38xabosn`), `smolvla_cm_r2` (`b6ya6ai8`), `smolvla_cm_r1_all_bridge` (`2xr3ttsr`).

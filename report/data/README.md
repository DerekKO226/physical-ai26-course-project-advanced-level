# Data behind the report

The report only collects what the three experiment lines recorded. No model was trained, run or evaluated again.

| Line | Branch | Commit read | Records used |
|---|---|---|---|
| A | `feat/all-bridge-ablation` | `cbb2b44` | `docs/model_evaluation.md`, `docs/data_design.md`, `docs/data_collection.md`, `docs/evaluation.md` |
| B | `ACT_Eric` | `715fa2f` | `notes/act/report_draft.md`, `notes/act/REPRODUCE_advanced.md`, `notes/act/experiment_log.md` (sections 12.26 to 12.29) |
| C | `smolVLA_advance` | `667fb07` | `report.md`, `docs/*_report.md`, `docs/smolvla_audit.md`, `docs/smolvla_schedule.md` |

`results.json` holds the numbers of Figure 6.

| Figure file | Source |
|---|---|
| `fig_tests.png` | `outputs/eval_check/*.png` (first front image of state machine episodes, line A), cut and labeled by `make_figures.py` |
| `fig_demo.png` | `outputs/videos/episode_000.mp4` (episode 0 of the round 1 dataset), frames picked by `make_figures.py` |
| `fig_coverage.png` | `stores/toy-blocks-color-matching/figures/*.png` (`store.py verify`, line A), put side by side |
| `fig_architecture_b.png`, `fig_loss_b.png`, `fig_rollout_same1_b.jpg`, `fig_rollout_novel_b.jpg` | `notes/act/figures/` of branch `ACT_Eric`, unchanged |
| `fig_success.png` | `results.json` |

# Group 4 SmolVLA research schedule

Dates use Taipei time. This branch covers the original three shapes. The
all-bridge geometry ablation is a separate team experiment. See the
[control design](smolvla_control.md) and [team protocol](data_design.md).

## 20 小時研究時限（台北時間，12 月 17 日 22:58 至 18 日 18:58）

| 台北時間 | 工作 | 進度與驗證方式 |
|---|---|---|
| 12/17 23:15 | 手指遮罩版六組 | 完成，純模型接續使用 GPU 0 |
| 12/17 23:57 | Vision120 | 完成，12/50 |
| 12/18 06:27 | 360 條示範 | 已驗證 360 種配置，共 581,400 幀 |
| 12/18 07:10 | Vision360 | 完成，10/50 |
| 12/18 08:48 | Turns360 | 訓練色 21/50 |
| 12/18 13:36 | Aligned360 四組 | 完成，24、10、0、0 回合成功 |
| 12/18 14:54 | Turns360 四組 | 完成，21、9、1、0 回合成功 |
| 12/18 15:46 | Aligned360 缺箱診斷 | 完成，1 和 0 回合成功 |
| 12/18 17:17 | 優先完成同色監督實驗 | 24 條示範、3K 微調，兩色和全同色各 1/50 |
| 12/18 18:09 | Turns360 缺箱診斷 | 完成，兩組各 1/50 |
| 12/18 18:37 前 | Repeated24 訓練色與 Aligned360 離線檢查 | 原三色 2/50，離線檢查 180 次抓取，GPU 工作已結束 |

只使用 GPU 0，工作依序取得共用鎖。收集開四個環境，限制影像佇列最多 128 張，保留原解析度與幀率。Aligned360 使用四個資料載入程序，30K 訓練耗時 3 小時 3 分鐘。原 Aligned 使用兩個，耗時約 5 小時。兩次資料量、機器負載及並行設定不同。

研究用 [rollout_cached.py](../scripts/rollout_cached.py) 呼叫課程主程式。SmolVLA 預測 50 個動作後，佇列未空時跳過不參與推論的影像轉換。每次啟動先以原路徑核對第一批 49 步排隊動作，要求所有環境的動作逐值相等。未改評分、重置、動作長度或觀測內容。這是局部等價檢查，未驗證全程軌跡完全相同。原版可用 STRIDE=0 CACHE_ACTIONS=0 執行 run_matching.sh。

## Milestones

| Date | Work | Evidence or decision |
|---|---|---|
| Dec 16, 2026 | Confirm 120 demonstrations, run a plain pilot and diagnose box choice | R1 stopped after 11 failures. Of 42 objects, 40 entered boxes but only 26 matched. |
| Dec 16–17 | Evaluate the RGB-assisted R2 policy on five settings | Check episode IDs, placements and status against the team logger. Record failures and timeouts. |
| Dec 17 | Replicate the three-shape SmolVLA control using all 120 demos | Train for 30k steps, save every 10k. Start after R2 releases GPU 0. Allow about five hours for training plus queue time. |
| Dec 17–18 | Diagnose the plain policy | Check the 30k model at horizon 50 first. Compare 25 and 10 on paired development scenes with the same weights. Separate wrong boxes, missed grasps and drops. |
| Dec 18–19 | Evaluate the selected approach and compare geometry | Lock the configuration before testing. Compare with the team's all-bridge run only when data assignments, model inputs, timing and inference settings agree. Flag differences in the report. |
| Dec 19–20 | Recheck generalization and archive evidence | Use a new seed as a secondary robustness check, separate from seed 42. Record model revision, environment, per-setting intervals and failure cases. |

These are estimates. A single shared GPU runs one job at a time. At the
observed speed a 50-episode setting takes about 1.6 hours with successful
placements and up to roughly four hours with timeouts. The control is a
local retraining because the published checkpoint was inaccessible on the
experiment host. The team's original measurements remain the reference.

## Evidence at the first checkpoint

| Setting | Team SmolVLA 30k | R1 plain 15k | R2 hybrid 15k |
|---|---:|---:|---:|
| in_distribution | 18/50 | 3/14 stopped | 50/50 |
| ood_color | 8/50 | — | 50/50 |
| same_color_2 | 2/50 | — | 50/50 |
| same_color_1 | 0/50 | — | 30/50 |
| unmatched_1 | 1/50 | — | 0/50 |

Sources are the [team results](model_evaluation.md) and the
[per-episode pilot outcomes](smolvla_pilot.csv). Completed R2 settings
have Wilson 95% intervals of 92.9%–100% at 50/50, 46.2%–72.4% at
30/50 and 0%–7.1% at 0/50. All 20 same_color_1 failures were placement
errors on the triangle with both earlier blocks correct. R2 did not
meet the four-setting gate. The ID pilot
ended early and should not be treated as a full 50-episode estimate.
The simulator logged discarded frames. Episode IDs and outcomes were
cross-checked with the team log for all rows in the CSV.

The four proposal settings must each reach 40/50. Do not average settings
to qualify. A development run stops after 11 ID failures. Report unmatched_1
separately at the full 60-second limit. R2 always picks a nearest box and
has no explicit abstention action. It cannot establish learned matching by
SmolVLA. See the [audit](smolvla_audit.md) before interpreting its scores.

All 250 scene plans match main_b0e4114_ko at 859c95d. The pilots ran on
b0e4114 with the original 120-episode dataset at revision
4bb6eb152fbba9d6bb0fcf6944e8bea62f5853bb, 108 demos used for training.
The plain pilot uses 9 joint inputs. The hybrid uses 17 state inputs.
Both execute overlapping 50-step chunks refreshed every 10 steps.
Neither pilot is the team's 30k control.

## Running the experiments

Use the course environments described in the repository, an adapted
9-state, 8-action SmolVLA base at BASE_MODEL, and the dataset under
datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01.
Set COURSE_ROOT to the course checkout. Run from this repository's root.
The launch scripts expect the shared lock directory ~/pai_jobs to exist.
They refuse a busy GPU by default. GPU0_RESIDENT_PID may identify the
known root-owned resident on the shared host.

```bash
bash scripts/train_smolvla_aligned.sh
STRIDE=0 bash scripts/run_matching.sh outputs/train/smolvla_aligned/checkpoints/030000/pretrained_model outputs/control
```

With STRIDE=0 and no frontend the launcher calls course rollout.py
directly with 10 environments and completes all 50 ID trials before
checking the gate. The course checkout on the experiment host is 60e3e6e;
the team reported af0789e. The historical hybrid used one environment for the four gates and ten for
unmatched_1. The development runner
stops after 11 ID failures. See [the team instructions](evaluation.md).
To reproduce the exploratory variants in separate, fresh output directories:

```bash
bash scripts/train_round1.sh
bash scripts/run_matching.sh outputs/train/smolvla_r1/checkpoints/015000/pretrained_model outputs/r1_eval
FRONT_FEATURES=1 bash scripts/train_round1.sh
FRONT_FEATURES=1 bash scripts/run_matching.sh outputs/train/smolvla_r2/checkpoints/015000/pretrained_model outputs/r2_eval
```

The corrected dataset builder changes normalization relative to the
historical R2 run. Use a fresh dataset folder and report the revision.

## Follow-up experiments

The [spacing report](spacing_report.md) uses the team verifier on all
250 logged episodes. All five settings passed the scene checks. The
first four scored 49/50 each. Unmatched_1 scored 0/50. Logs under
results_spacing are sorted by episode with the checkpoint path made
relative. The team logger records the course arguments after the wrapper
has consumed its own flags. The run used FRONT_FEATURES=1, SPACE_RELEASES=1,
MATCHING_ENVS=10, STRIDE=10 and no neural matcher. The historical R2
model.safetensors SHA-256 was
`e25f3f3b71fc39e59bb977994e89d19b7ce9fd29843488bcea7e3f7e28f8cf0e`.
Use `python scripts/eval_report.py docs/results_spacing/*.jsonl` to check
the published logs in the general shell. The spec checks scene compliance,
not whether a hybrid policy is permitted as a plain-model submission.

Keep the 15k hybrid weights fixed. Compare release spacing separately
from learned box selection. Both follow-ups use 10 environments per
batch. Batch size can change stochastic action samples. Compare the same
scene IDs and report this difference. The fixed test has informed the
spacing design and is a development benchmark, not a blind replication.

* Spacing counts earlier predicted destinations from RGB. Around release
  it offsets the second and third placements in a shared box by −48 mm
  and +52 mm along X using a Panda kinematic correction on the predicted
  arm action. The gripper output and success criteria stay unchanged.
* The neural scorer replaces nearest-color matching with a shared
  6–32–16–1 network trained on pairs of RGB samples. Recorded training
  colors provide labels. No simulator object metadata goes into inference.
  A CPU check gave 324/324 choices on 108 training scenes and 36/36 on
  12 held-out demonstration scenes. This measures color selection on
  familiar colors only. Both variants retain segmentation, fixed camera
  regions and the phase clock. Neither includes a no-match class.

```bash
FRONT_FEATURES=1 SPACE_RELEASES=1 MATCHING_ENVS=10 bash scripts/run_matching.sh "$R2_MODEL" outputs/spacing_eval
python scripts/train_matcher.py datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01 outputs/matcher.pt
FRONT_FEATURES=1 MATCHER=outputs/matcher.pt MATCHING_ENVS=10 bash scripts/run_matching.sh "$R2_MODEL" outputs/net_eval
```

### Rejection follow-up

The RGB spacing experiment is the negative control for unmatched_1.
Calibrate an optional rejection threshold using only the 108 training
demonstrations. Compare each block with its correct box and separately
with the nearest of the two wrong boxes. The midpoint between the maximum
positive and minimum negative distance was 0.2421374952741837. On 12
held-out ID demonstrations all 36 correct pairs were accepted and all 36
synthetic missing-match cases were rejected. Removing the matching candidate
does not simulate a physical rollout or the third distractor.

At inference a rejected block gets the sentinel -1. The gripper stays
open during its pick stage, with a neutral center destination for the arm.
This is an explicit action override. Test it on every setting, especially
OOD, to measure false rejection. It is independent of the neural scorer.

```bash
python scripts/calibrate_rejection.py datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01
export REJECT_THRESHOLD=$(python -c 'import json; print(json.load(open("outputs/rejection.json"))["threshold"])')
FRONT_FEATURES=1 SPACE_RELEASES=1 MATCHING_ENVS=10 bash scripts/run_matching.sh "$R2_MODEL" outputs/reject_eval
unset REJECT_THRESHOLD
```

### Staged rollout on one shared GPU

The queued neural run also sets SPACE_RELEASES=1 so its comparison with
the 98% run changes the scorer while retaining placement correction.
Use EVAL_STAGE=colors for ID and OOD, then EVAL_STAGE=remaining for
the two repeated-color tests and unmatched_1. Between them run the
separate rejection policy with EVAL_STAGE=absence, followed later by
EVAL_STAGE=matched for its four matching settings. Reuse the same
output directory within each policy only. The default all runs every
setting sequentially. No stage changes the seed or episode count.

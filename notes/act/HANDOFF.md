# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間報給使用者 (WSL 的 `date` 就是臺灣時間)。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-18 15:10，第 29 次對話結束)

**這次**：v3 停住的原因找到 (§12.29 後半)：v3 從靜止的起始姿勢不會動 (起始姿勢的靜止幀約是起步幀的 55 倍)；第一輪會動只是模擬器啟動暫態 (第 1 步手臂被推 0.09 rad，trace `outputs/trace/trace3_v3_same2_s7`)。方案 A (前 20 步不動) 無效；B = `train_act_match.py --static_keep 10` 寫好；C (選箱模組困難反例) 離線修好 unmatched3 但 novel 會掉，**不用**。使用者 15:10 決定：現有數據夠，(b)(c) 取消；unmatched 是額外項目，做得出來最好。`act-v3` 已 merge 進 `act`。v2 seed 123 seen 50/50。

**正在跑 (不要停)**：`chain_1218e.sh` (背景；log `/c/pai/adv/chain_1218e.log`；複本 `notes/act/raw/advanced/`，執行的是 `/tmp/claude-1000/s/743218092313/scratchpad/` 的副本，它還會呼叫同處的 `chain_1218a.sh`)。`pgrep -af chain_1218e` 看在不在。順序：等 `cm_match2_novel_s123` (約 15:35) -> 練 `act_cm_match_v3b` (log `outputs/train_act_cm_match_v3b.log`，約 17:00) -> v3b seed 7 開發檢查 same2 / unmatched1 / unmatched3 (`cm_match3b_*_s7`，完成時 log 出現 `v3b development check done`，約 17:45) -> (a) `cm_match2_{same2,same1}_s123` -> `cm_match2_{unmatched1,unmatched3}_s42` (約 21:15) -> v3b same2 與 unmatched1 都 >= 8/12 才跑 `cm_match3b_*_s42` 六項 (約 02:15) -> `chain_1218e finished`。

**12-18 18:00 更新**：v3b 開發檢查沒過 (§12.29)；使用者同意試 v3c (`--static_keep 0`)。`chain_1218f.sh` (log `/c/pai/adv/chain_1218f.log`，執行的是 `/tmp/claude-1000/s/005063866197/scratchpad/` 的副本) 等 `chain_1218e` 跑完 (約 21:15) 才開始：訓練約 22:40 完、開發檢查 `cm_match3c_*_s7` 約 23:40 完，過了跑 seed 42 六項。v2 seed 123 seen / novel 都 50/50 (§12.30)。

**接下來**：
1. 開發檢查一完成 (約 17:45)：`collect_result.sh cm_match3b_same2_s7 cm_match3b_unmatched1_s7 cm_match3b_unmatched3_s7`，看每集 `max_idle_s`、`lift_m`、`placed_in`、`matcher_target_right`，第 2、3 輪 (ep 4-11) 才算數；影片 `/c/pai/physical-ai26-course-project/outputs/video/cm_match3b_*`。寫 §12.29、push、報告使用者
2. 沒過：分析後提下一版 (例如 `--static_keep` 改 0、或加重 skip 示範)，主線跑完 (約 21:15) GPU 空出來就能練；改動前先跟使用者講
3. 每項主線結果出來 (novel/same2/same1 s123、v2 unmatched)：收結果、寫 §12.30 (新節：v2 換場景、v2 unmatched、計畫修改)、重跑 `report_figures.py results`、更新報告素材、push

**要使用者決定**：組員資料集上的測試 (看組員回覆)；v3b 沒過時下一版怎麼改

**陷阱**：不要改正在跑的鏈；要插隊就只停鏈的 bash (sim 會跑完)，再用新腳本接續 (跑完的項目會 skip)。鏈只在開頭 `pull.sh`，之後 commit 不會到 Windows。GPU 不能訓練和 rollout 同時跑。push 只推 `git push advanced act:ACT_Eric`；`docs/Group4_advanced_proposal.pdf` 不要 commit。

## 計畫全貌

### 目標與時程
- NYCU Physical AI 期末專題 (spec `../docs/Course Project Spec.pdf`；Advanced 要求在 §2.2 Requirements 1-6，沒有成功率門檻；評分看設計理由、實驗與失敗分析、前後對比、限制)。**12-19 中午前把 ACT 數據和講解 push 給組員寫報告**；報告 12-22 截止
- 分工：報告、SmolVLA、海報由組員做；我們交出 ACT 的數據和講解 (`REPORT_GUIDE.md`、`report_draft.md`、`REPRODUCE_advanced.md`)
- Entry 已完成：act_v6 + te k 0.01，4 seed 200/200 (§12.14)；HF `Eric-Hong/*`

### 設定 (color matching)
- 三種積木依序夾 (bridge -> cylinder -> triangle) 放進同色箱；訓練 5 色 (紅藍綠黃紫)、新顏色 5 色 (橘青粉紅棕白)；成功 = 箱內各邊縮 1 cm、低於箱口、60 秒內。180 集示範 (`matching_v1`)，每集三個目標都不同
- 測試 (proposal §6)：seen / novel / same2 / same1，各 50 集、seed 42、4 env、te k 0.01，附 Wilson CI。unmatched1 / unmatched3 (組員加的，沒有同色箱的積木要留在桌上) 是額外項目

| 組 | 在測什麼 | seen / novel / same2 / same1 (各 50) |
|---|---|---|
| act_cm_plain_v1 | 一般 ACT，同資料同增強，200k | 39 / 34 / 0 / 0 |
| act_cm_match_v1 | BlockMatcher 逐積木選箱 + ACT，200k | 50 / 49 / 1 / 0 |
| act_cm_match_v1x | v1 + 40k，不加 v2 的兩個改動 | - / - / 0 / 0 |
| **act_cm_match_v2** (主模型) | v1 + 40k，`--decouple 0.8 --counterfactual 0.5` | **50 / 48 / 50 / 50**；seed 123 場景：seen、novel、same2 都 50/50，same1 在跑 (§12.30) |
| act_cm_match_v3 | v2 + 40k + 96 集 skip 示範，選箱多「都不對」 | 從靜止起始姿勢不動，停用 (§12.29) |
| act_cm_match_v3b | v3 的設定 + `--static_keep 10` (靜止段只取前 10 幀) | 開發檢查沒過：第 2、3 輪 same2 2/8、unmatched1 0/8 (整集不動)，停用 (§12.29) |

- 出處：`notes/act/raw/advanced/rollouts/cm_*.jsonl`，`proposal_metrics.py` 重算；McNemar `paired_stats.py`
- 重點 (§12.28)：一般 ACT 600 個積木全進箱，127 集失敗全是放錯箱；v1、v1x、一般 ACT 在同色都把積木分到不同箱子；v1x loss 最低 (0.0234) 卻 0/50

### 流程 (<- 現在位置)
1. 環境、示範、v1、v2、一般 ACT 對照、v1x ✔ (已 push)
2. v3 ✔ 診斷完 -> **v3b 訓練與開發檢查 <- 現在** -> 過了跑 seed 42 六項；沒過再修 (unmatched 是額外的，不行就寫成限制)
3. **(a) v2 換場景 seed 123 四項 (進行中)、v2 unmatched1/3 seed 42 (排隊)** -> 寫 §12.30、更新報告素材
4. (等組員回覆) 在組員的資料集和環境上測
- 取消 (12-18 使用者同意)：(b) 兩個改動分開測、(c)(d) 換訓練 seed、120 vs 180 集比較，都寫成限制

### v3 診斷結論 (§12.29)
- 不是殘影 (方案 A 無效)；trace：第一輪第 1 步手臂被模擬器暫態推離起始姿勢 0.091 rad，之後幾輪從起始姿勢開始就整集不動。所有 rollout 第一輪都有這個暫態；v1/v2/一般 ACT 不受影響
- 選箱模組 v3：開發影像 unmatched3 36/60 (訓練色配到相近新顏色)。C (困難反例) 可到 60/60 但 novel 掉到 53-57 且不穩，不用

### 講解時要守住的說法
- v2 是看到 v1 seed 42 same2 失敗後才設計，同色不是盲測 (seed 123 是新場景)；兩個改動沒分開測；一個訓練 seed；「只是多練 40k」已被 v1x 排除
- 「一般 ACT 選箱接近亂猜」只講舊 6 色任務 (12/50)；現在一般 ACT 有部分配對 (新顏色 79-85%)
- 可說「沒錄同色示範、沒看過同色畫面」；不能說「訓練時沒有同箱目標」(反事實增強會改出來)
- v3 / v3b 是知道弱點後才設計；unmatched 不在 proposal 四項；環境和組員不同，不能同表比較
- 不說 ACT 完全沒學到顏色，不說已證明 causal confusion

### 組員的 advanced repo (§12.28)
- `git fetch advanced` 看 `advanced/<分支>`；main `4882f4c` 的 unmatched_3 和我們的相同；「留在桌上」判定已和他們一樣算到箱外壁
- 他們 (in / ood / same2 / same1)：一般 ACT 46 / 34 / 2 / 0%、SmolVLA 36 / 16 / 4 / 0%

### 決定 (仍有效)
- 12-17：推 `advanced` 的 `ACT_Eric`；v2 是主模型；組員做 visualizer 截圖和分工百分比
- 12-18：v3b 不用 C；(b)(c)(d) 取消；新的訓練或測試先跟使用者講再開始
- commit 不加 co-author；一次只改一個變因；GPU 不要閒置

### 工具與陷阱
- `/c/pai/adv/sim.sh <log名> '<參數>'` 跑一次 Windows sim；`/c/pai/adv/pull.sh` 同步 Windows clone (先 commit)；`rollout.py --hold_start_steps N`、`--trace_dir` (多記 `extra_state`)
- 分析：`collect_result.sh`、`proposal_metrics.py`、`paired_stats.py`、`compare_factors.py`、`report_figures.py` (CPU，有新結果重跑 `results`)；`matcher_dev.py eval|fit` (選箱模組離線)
- 不要加 `--headless`；reset 後約 10 步內畫面有前一集殘影，讀顏色用第 20 步以後
- 離線工具前加 `CUDA_VISIBLE_DEVICES=""`，CPU 用 `OMP_NUM_THREADS=4 nice`；`CM_*` 常數要和 env cfg 一致；checkpoint、資料集不進 git

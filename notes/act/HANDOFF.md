# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間報給使用者 (WSL 的 `date` 就是臺灣時間)。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-18 19:05，第 30 次對話)

**這次**：v2 seed 123 (沒用過的場景) 四項都 50/50 (§12.30)。v3b 開發檢查沒過 (第 2、3 輪 same2 2/8、unmatched1 0/8 整集不動；unmatched3 9/12 是手臂沒動湊出來的，不算，§12.29)。使用者 18:55 決定：**unmatched 不再研究，v3c 取消**，v3 / v3b 寫成限制；但 v2 的 unmatched1 / unmatched3 (seed 42) 照跑，「就算知道是 0 也要有真實數據」。`chain_1218e`、`chain_1218f` 已停。

**正在跑**：`chain_1218g.sh` (背景；log `/c/pai/adv/chain_1218g.log`；複本 `notes/act/raw/advanced/`；執行的是 `/tmp/claude-1000/s/005063866197/scratchpad/` 的副本)：`cm_match2_unmatched1_s42` -> `cm_match2_unmatched3_s42` -> `chain_1218g finished` (約 21:00)。`pgrep -af chain_1218g` 看在不在。

**接下來**：
1. 每項出來：`raw/advanced/collect_result.sh cm_match2_unmatched1_s42` (sorting_breakdown 會因為目標箱是 None 報錯，看下面的逐集列表就好)，看沒有同色箱的積木被放到哪、選箱模組有沒有答「沒有箱子」以外的；寫進 §12.30，jsonl 複本放 `raw/advanced/rollouts/`，更新 `report_draft.md` (seed 123 那句後面或限制段)、`REPORT_GUIDE.md`，push，報告使用者
2. 之後沒有排定的訓練或測試；新的實驗先問使用者

**要使用者決定**：組員資料集上的測試 (看組員回覆)

**陷阱**：push 只推 `git push advanced act:ACT_Eric`；`docs/Group4_advanced_proposal.pdf` 不要 commit。GPU 不能訓練和 rollout 同時跑。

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
| **act_cm_match_v2** (主模型) | v1 + 40k，`--decouple 0.8 --counterfactual 0.5` | **50 / 48 / 50 / 50**；seed 123 場景：四項都 50/50 (§12.30) |
| act_cm_match_v3 | v2 + 40k + 96 集 skip 示範，選箱多「都不對」 | 從靜止起始姿勢不動，停用 (§12.29) |
| act_cm_match_v3b | v3 的設定 + `--static_keep 10` (靜止段只取前 10 幀) | 開發檢查沒過，12-18 18:55 unmatched 停止研究：第 2、3 輪 same2 2/8、unmatched1 0/8 (整集不動)，停用 (§12.29) |

- 出處：`notes/act/raw/advanced/rollouts/cm_*.jsonl`，`proposal_metrics.py` 重算；McNemar `paired_stats.py`
- 重點 (§12.28)：一般 ACT 600 個積木全進箱，127 集失敗全是放錯箱；v1、v1x、一般 ACT 在同色都把積木分到不同箱子；v1x loss 最低 (0.0234) 卻 0/50

### 流程 (<- 現在位置)
1. 環境、示範、v1、v2、一般 ACT 對照、v1x ✔ (已 push)
2. v3 ✔、v3b ✔ 開發檢查沒過 -> 12-18 18:55 使用者決定停止 (寫成限制)
3. (a) v2 seed 123 四項 ✔ (都 50/50) -> **v2 unmatched1/3 seed 42 <- 現在** -> 寫 §12.30、更新報告素材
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

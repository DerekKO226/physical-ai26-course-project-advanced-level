# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間報給使用者 (WSL 的 `date` 就是臺灣時間)。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-18 15:05，第 29 次對話)

**狀態**：使用者 13:00 同意 12-18 的排法 (§12.29 最後幾條)。v3 原因已找到：v3 從靜止的起始姿勢不會動 (靜止幀約 55 倍多於起步幀)，第一輪會動是模擬器啟動暫態 (trace)。方案 A 無效；B 寫好 (`--static_keep`)；C 離線試過，unmatched3 修好但 novel 會掉，**v3b 正式測試不用 C** (待使用者確認)。`act-v3` 已 merge 進 `act`，Windows clone 跟 `act`。

**正在跑** (背景，依序；log 在 `/c/pai/adv/`，複本在 `notes/act/raw/advanced/`)：
1. `chain_1218a` ((a) v2 seed 123 四項 -> v2 unmatched1/3 seed 42)，seen_s123 50/50，約 19:00 完
2. `chain_1218b` ((b) v2d、v2c 各練 40k，測 same2/same1)，約 01:00 完
3. `chain_1218c` (v3b 練 40k -> seed 7 開發檢查 same2/unmatched1/unmatched3，same2 與 unmatched1 >= 8/12 才跑 seed 42 六項)，約 08:00 完
4. `chain_1218d` ((c) 訓練 seed 2000 從頭重練 v1s -> v2s，測四項)，約 12-19 19:00 完；可以取消

**接下來**：每條鏈結束就 `collect_result.sh` 取結果、寫 experiment_log (v2 seed 123 和 unmatched 寫新節 §12.30，(b) 和 (c) 也寫 §12.30，v3b 寫 §12.29)，重跑 `report_figures.py results`，commit 並 push `advanced act:ACT_Eric`；告訴使用者 (臺灣時間)。12-19 中午前要能給組員寫報告

**要使用者決定**：v3b 用不用 C 的選箱模組 (我建議不用)；(c) 是否保留 (中午後才完成)；組員資料集上的測試 (看組員回覆)

**馬上會踩到的陷阱**：
- 鏈跑的是 scratchpad 的複本，不要改正在跑的鏈；要插隊就停掉鏈的 bash (sim 會跑完)，再用新腳本接續 (已跑完的項目會 skip)
- 不要在鏈跑的時候 commit 後又期待 Windows clone 自己更新：只有鏈開頭的 `pull.sh` 會同步
- 離線工具前加 `CUDA_VISIBLE_DEVICES=""`，CPU 用 `OMP_NUM_THREADS=4 nice`；push 只推 `advanced` 的 `ACT_Eric`；`docs/Group4_advanced_proposal.pdf` 不要 commit
- 所有 rollout 的第一輪都有啟動暫態 (手臂第 1 步被推 0.09 rad)，v3 類「在起始姿勢該停」的模型第一輪結果不能代表其他輪

## 計畫全貌

### 目標與時程
- NYCU Physical AI 期末專題 (spec `docs/Course Project Spec.pdf` 在上一層目錄；Advanced 要求在 §2.2 Requirements 1-6，沒有成功率門檻)。**12-19 中午前大致完成並 push，組員開始寫報告**；報告 12-22 截止
- 分工：報告、SmolVLA、海報由組員做；我們交出 ACT 的數據和講解 (`REPORT_GUIDE.md`、`report_draft.md`、`REPRODUCE_advanced.md`)
- Entry 已完成：act_v6 + te k 0.01，4 seed 200/200 (§12.14)；HF `Eric-Hong/act-toyblocks-entry`、`Eric-Hong/toyblocks-collection-act-v6`

### 設定 (color matching)
- 三種積木依序夾 (bridge → cylinder → triangle)，放進同色箱；箱 14 x 20 x 8 cm；訓練 5 色 (紅藍綠黃紫)、新顏色 5 色 (橘青粉紅棕白)；任務文字固定；成功 = 箱內各邊縮 1 cm、低於箱口、60 秒內
- 180 集 = 60 種配色 x 3，每集三個目標都不同 (`matching.py`)；和 proposal 的差異在報告 §2.3
- 測試 (proposal §6)：seen / novel / same2 / same1，各 50 集、seed 42、4 env、te k 0.01；附 Wilson CI，分開報配對正確率和放置率

| 組 | 在測什麼 | seen / novel / same2 / same1 (各 50 集) |
|---|---|---|
| act_cm_plain_v1 | 一般 ACT，同資料、同增強、200k | 39 / 34 / 0 / 0 |
| act_cm_match_v1 | BlockMatcher 逐積木選箱 + ACT，從頭 200k | 50 / 49 / 1 / 0 |
| act_cm_match_v1x | v1 + 40k 步，不加 v2 的兩個改動 | - / - / 0 / 0 |
| **act_cm_match_v2** (主模型) | v1 + 40k 步，`--decouple 0.8 --counterfactual 0.5` | **50 / 48 / 50 / 50** |
| act_cm_match_v3 | v2 + 40k 步 + 96 集「沒有同色箱就留在桌上」示範 (`matching_skip_v1`)，選箱多一個「都不對」 | 開發檢查 unmatched1 0/12，停 (§12.29) |

- 出處：`notes/act/raw/advanced/rollouts/cm_*_s42.jsonl`，`proposal_metrics.py` 重算；McNemar 用 `paired_stats.py`，場景相同已用 `compare_factors.py` 確認
- 重點 (§12.28)：一般 ACT 600 個積木全進箱，127 集失敗全是放錯箱；seen 不是背排列 (示範過的排列 24/30、沒示範過的 15/20)；v1、v1x、一般 ACT 在同色都把積木分到不同箱子；v1x 的 loss 最低 (0.0234) 卻 0/50
- v2 開發檢查 seed 7 same2 / same1 各 12/12

### 流程 (← 現在位置)
1. 環境、示範、v1、v2 ✔ → 一般 ACT 對照 ✔ → v1x ✔ (素材已 push)
2. v3：程式 ✔ → 錄製 96/96 ✔ → 訓練 ✔ → **開發檢查沒過 ← 診斷中** → (使用者決定) 修正或寫成限制
3. (等組員回覆) 在組員的資料集和環境上測我們的方法
4. (等使用者選) 可做的後續，依建議順序：(a) v2 換場景 seed 123 四項，2.5 h；(b) `--decouple`、`--counterfactual` 各自單獨 40k，測 same2/same1，5 h；(c) v2 換訓練 seed (`--seed`，現在 1000) 從頭重練並測四項，10-10.5 h；(d) 一般 ACT 換訓練 seed，9.5-10 h
- 不做：120 集和 180 集比較

### 講解時要守住的說法
- v2 是看到 v1 在 seed 42 same2 失敗後才設計，同色不是盲測；兩個改動沒有分開測；一個訓練 seed。「只是多練 40k 步」已被 v1x 排除
- 「一般 ACT 選箱子接近亂猜」只講舊的 6 色任務 (12/50)；現在的任務一般 ACT 有部分配對、也能部分用到新顏色 (79-85%)
- 可以說「沒有錄同色示範、沒看過同色畫面」；不能說「訓練時沒有同箱的目標」(反事實增強會改出來)
- v1 的同色失敗：示範沒出現過的目標組合，ACT 不照各積木自己的目標走 (same2 42/49 分到不同箱子，same1 15/41)
- v3 是知道弱點後才設計，不是盲測；`unmatched` 不在 proposal 四項裡；環境和組員不同，不能同表比較
- 不說 ACT 完全沒學到顏色，不說已證明 causal confusion

### 組員的 advanced repo (不能直接比；§12.28)
- `git fetch advanced` 後看 `advanced/<分支>` (`adv/*` 是舊的)。main `4882f4c`：只改了 `unmatched_3`，我們的版本相同；我們的「留在桌上」判定已改成和他們一樣算到箱子外壁 (`act-v3` `5befe44`)
- 他們的成績 (in / ood / same2 / same1)：一般 ACT 46 / 34 / 2 / 0%、SmolVLA 36 / 16 / 4 / 0%；`unmatched_3` 的數字是舊版測試

### 舊設定 (color sorting，6 色) 的結果
- seen s42：端到端 ACT 12、成對資料 17、輔助 loss 17、手寫辨色 + ACT 46、結構化 50、給真值目標 50 (§12.14、12.18、12.24)

### 決定 (仍有效)
- 2026-12-17：推 `advanced` 的 `ACT_Eric`；HF 已上傳；v2 是主模型；組員自己做 visualizer 截圖和分工百分比
- 2026-12-18：後續實驗和 v3 的做法要等使用者選，選之前不要開始
- commit 不加 co-author；一次只改一個變因；GPU 不要閒置 (但上面兩項要先問)

### 工具與陷阱
- `/c/pai/adv/sim.sh <log名> '<腳本與參數>'` 跑一次 Windows sim；`/c/pai/adv/pull.sh` 同步 Windows clone (要先 commit)；鏈的複本在 `notes/act/raw/advanced/`；`watch_cm.sh` 是三條 chain_cm 鏈的監測，新鏈要另寫
- 分析：`collect_result.sh`、`proposal_metrics.py`、`one_per_box.py`、`paired_stats.py`、`compare_factors.py`、`seen_layouts.py`、`report_figures.py` (CPU，每次有新結果重跑 `results`)
- 不要加 `--headless`；reset 後前 2-18 步畫面有前一集殘影，讀顏色用第 20 步以後
- `color_matcher.py` 的 `CM_*` 常數必須和 env cfg 一致；checkpoint、資料集、stores 不進 git

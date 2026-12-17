# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間報給使用者 (WSL 的 `date` 就是臺灣時間)。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-17 18:20，第 25 次對話結束)

**狀態**：v2 四項正式測試完成，**seen 50、novel 48、same2 50、same1 50 (各 50 集)**，同色問題解決。資料集和 v2 已公開上傳 Hugging Face。使用者在線上 (離開模式已關)。細節 experiment_log §12.27-12.28。

**這次做的**：
- v1 的 same2 1/50、same1 0/50 (matcher 全讀對，是 ACT 不照目標走)；v2 同場景配對贏 49:0、50:0
- 對照 v1x 排進鏈；v1 / v2 的逐集 jsonl 放進 `notes/act/raw/advanced/rollouts/`；`store.py compare` 做完；README 最上面有 advanced 成績表
- HF 公開：`Eric-Hong/toyblocks-color-matching-v1` (資料集)、`Eric-Hong/act-toyblocks-color-matching` (v2)，sha256 核對過
- 組員的 advanced repo 有自己的環境、120 集資料集、六項測試，和我們的不同，成績不能直接比 (§12.28)

**正在跑** (setsid，不要停；`pgrep -af '^/bin/bash /c/pai/adv/chain_cm'` 應有兩條)：
1. `chain_cm_v2.sh` (log `/c/pai/adv/chain_cm_v2.log`，完成 = `chain_cm_v2 finished`)：一般 ACT 對照 `act_cm_plain_v1` 訓練中 (17:52 開始，200k，估 00:20-00:45，log `outputs/train_act_cm_plain_v1.log`) → `cm_plain_{seen,novel,same2,same1}_s42` (估 12-18 03:00-04:30)
2. `chain_cm_v1x.sh` (log `/c/pai/adv/chain_cm_v1x.log`，完成 = `chain_cm_v1x finished`)：等上一條結束 → `act_cm_match_v1x` 40k 步 (約 80 分) → `cm_match1x_{same2,same1}_s42` (估 12-18 08:00 左右)

**接下來**：
1. 重新接上背景監測 (舊 session 的不會通知新的)：等 `train act_cm_plain_v1 exit`，再等各個 `end cm_plain_*`
2. 給組員的素材已完成 (第 26 次對話)：`REPORT_GUIDE.md` (中文總覽)、`REPRODUCE_advanced.md`、`figures/`。對照組測完要改：重跑 `report_figures.py`、補 `REPORT_GUIDE.md` 和草稿的「待補」/ `[TBD]`。visualizer 截圖和分工由組員做
3. `cm_plain_*` 每項測完：`collect_result.sh <名>`、`proposal_metrics.py`、`one_per_box.py`，和 v2 做 `paired_stats.py`；jsonl 複製到 `raw/advanced/rollouts/`；更新 §12.28、報告 §4.4、README 表格
4. v1x 測完同樣處理，回答「v2 的改善是不是只因為多練 40k 步」
5. 有結果就 commit，`git push advanced act:ACT_Eric`

**要使用者決定的 (已問兩次，還沒回答，不要自己開始)**：要不要用組員的 120 集資料集和環境，再訓練、測試一次 v2 的方法 (proposal 四項)。我建議做，才能和組員的 ACT / SmolVLA 同表比較。估訓練 8 小時 + 測試 2-3 小時，接在一般 ACT 對照之後、v1x 之前，12-18 傍晚完成。未驗證的風險：組員環境沒在我們電腦跑過；他們的示範可能沒有固定放置位置，same1 可能互卡；matcher 的相機常數要改。

**也要使用者決定**：spec §7 要求用到的 HF 資料集公開連結，Entry 的 `datasets/local/toyblocks_v6_merged` (2.8 GB) 還沒上傳，同意後才傳。

**馬上會踩到的陷阱**：
- 訓練或 rollout 時不要另外開 sim；離線工具前加 `CUDA_VISIBLE_DEVICES=""`，CPU 用 `OMP_NUM_THREADS=4 nice`
- 正在跑的 .sh 不要改；`train_act_match.py` 還會被 plain 和 v1x 讀到，改動要保持相容
- push 只推 `advanced` 的 `ACT_Eric`；`docs/Group4_advanced_proposal.pdf` 有組員學號，不要 commit

## 計畫全貌

### 目標與時程
- NYCU Physical AI 期末專題 (spec `docs/Course Project Spec.pdf` 在上一層目錄；Advanced 要求在 §2.2 Requirements 1-6，沒有成功率門檻)。**12-19 中午前大致完成並 push，組員開始寫報告**；報告 12-22 截止
- 分工：最後的 report、SmolVLA 比較、海報由組員做；我們做 ACT 的實作，交出整理好的數據和講解。proposal 已通過審核
- Entry 已完成：act_v6 + te k 0.01，4 seed 200/200 (§12.14)；權重 HF `Eric-Hong/act-toyblocks-entry`

### 設定 (color matching) 的設計
- 三種積木依序夾 (bridge → cylinder → triangle)，放進同色箱；箱 14 x 20 x 8 cm 三個並排；訓練 5 色 (紅藍綠黃紫)，新顏色 5 色 (橘青粉紅棕白)；任務文字固定；成功 = 箱內各邊縮 1 cm、低於箱口、60 秒內
- 180 集 = 60 種配色 x 3，箱子位置平衡，每集三個目標都不同 (`tasks/toy_blocks_color_matching/matching.py`)；驗證三軸都 met (§12.26)
- 和 proposal 不同處 (報告 §2.3 有表)：沒有遙控、沒有第二輪、沒切 90/10、積木區距基座 56-66 cm、每種形狀在箱內有固定位置；靜止門檻 30 → 40 幀
- 測試 (proposal §6)：seen / novel / same2 / same1，各 50 集、seed 42、4 env、te k 0.01；附 Wilson CI，分開報配對正確率和放置完成率。proposal 目標：分布內 50%

| 組 | 在測什麼 | 結果 (seen / novel / same2 / same1，各 50 集) |
|---|---|---|
| act_cm_match_v1 | BlockMatcher 逐積木選箱 + ACT，從頭訓練 200k | 50 / 49 / 1 / 0 |
| **act_cm_match_v2** (主模型，定案) | v1 + 40k 步，`--decouple 0.8 --counterfactual 0.5`：ACT 只聽手上積木自己的目標 | **50 / 48 / 50 / 50** |
| act_cm_plain_v1 | 一般 ACT，同資料、同增強、200k；差別只有配對結構 | 訓練中 |
| act_cm_match_v1x | v1 + 40k 步，不加 v2 的兩個改動；排除「只是多練」 | 排隊中 (只測 same2 / same1) |

- 數字出處：`notes/act/raw/advanced/rollouts/cm_match{,2}_*_s42.jsonl`，用 `proposal_metrics.py` 重算；v2 開發檢查 seed 7 same2 / same1 各 12/12
- matcher 四項全對的集數 v1、v2 都是 50 / 48 / 50 / 50；novel 的錯都是白色積木 (ep 8、16)，不為此調模型
- 離線照目標走的比例 (持有積木和別人同箱)：v1 64 / 53 / 36%，v2 10k 步時 135/135 三種都是 (`target_obedience.py`，訓練集畫面)

### 流程 (← 現在位置)
1. 環境、腳本示範、錄 180 集、驗證 ✔
2. v1 訓練和四項測試 ✔ → v2 訓練和四項測試 ✔
3. 一般 ACT 對照 ← 訓練中 → 四項測試 → v1x 訓練和兩項測試
4. (等使用者決定) 在組員的資料集和環境上訓練、測試我們的方法
5. 整理素材給組員、push ← 同步進行，12-19 中午前完成
- 不做：120 集和 180 集比較 (時程)；「沒有同色箱」的測試 (模組一定會選一個箱子，列為限制)

### 講解時要守住的說法
- v2 是看到 v1 在 seed 42 same2 失敗後才設計，同色成績不是盲測；兩個改動沒有分開測；一個訓練 seed
- 可以說「沒有錄任何同色示範、沒看過同色畫面」；不能說「訓練時沒有同箱的目標」：反事實增強會改出同箱的目標數值，動作換自別集
- v1 的失敗不是單純「一箱一個」：same2 42/49 是，same1 只有 15/41；準確說法是示範沒出現過的目標組合，ACT 不照各積木自己的目標走
- 選箱模組：固定視窗是空間先驗、訓練用顏色標籤、開頭第 20-40 步讀一次後固定；新顏色 = 示範沒出現過，不是像素上沒看過類似色相
- 不說 ACT 完全沒學到顏色，不說已證明 causal confusion

### 組員的 advanced repo (不同環境，不能直接比；§12.28)
- 資料集 `taica-physical-ai-2026fw/toy-blocks-color-matching-01` (120 集)，本機看 `git show adv/<分支>:<檔>` (remote-tracking `adv/*`)
- in / ood / same2 / same1：一般 ACT 46 / 34 / 2 / 0%；SmolVLA 36 / 16 / 4 / 0%；SmolVLA + RGB 選箱 + 放置修正 49 / 49 / 49 / 49 (各 50 集，分支 `smolVLA_advance`)

### 舊設定 (color sorting，6 色、13 cm 箱) 的結果，報告的基本難度 (jsonl 在 `outputs/rollout/fix/`，50 集)
- seen s42：端到端 ACT 12、成對資料 17、加輔助 loss 17、手寫辨色 + ACT 46、**結構化 act_match_ft_v1 50** (s123 seen 50 / heldout 50)、給真值目標 50 (§12.14、12.18、12.24)
- 發現：動作沒問題，一般 ACT 比不出顏色，缺的是配對結構，不是影像骨幹 (§12.21-12.22)

### 決定 (仍有效)
- 2026-12-17：`ACT-Eric` (舊 repo) 維持現狀不退回；之後推新 repo `advanced` 的 `ACT_Eric`；HF 上傳已同意並完成
- commit 不加 co-author；一次只改一個變因；GPU 不要閒置

### 工具與陷阱
- `/c/pai/adv/sim.sh <log名> '<腳本與參數>'` 跑一次 Windows sim；`/c/pai/adv/pull.sh` 同步 Windows clone (要先 commit)；鏈的複本在 `notes/act/raw/advanced/`
- 分析：`collect_result.sh`、`proposal_metrics.py`、`episodes_brief.py`、`one_per_box.py`、`paired_stats.py` (McNemar)、`compare_factors.py` (場景是否相同)、`report_photos.py` (照片圖)
- 不要加 `--headless`；reset 後前 2-18 步畫面有前一集殘影，讀顏色用第 20 步以後
- `color_matcher.py` 的相機和積木位置常數 (`CM_*`) 必須和 env cfg 一致
- 用 LeRobotDataset 解碼後再 fork DataLoader，要清 `_default_decoder_cache`
- checkpoint、資料集、stores 不進 git

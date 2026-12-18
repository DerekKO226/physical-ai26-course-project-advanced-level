# HANDOFF: ACT x Toy Blocks

規則：本檔分兩段，每次交接都整塊改寫 (不往上疊)。新對話先只讀「最新」；要做決定、講計畫、引用數字時再讀「計畫全貌」。
實驗結果寫進 [experiment_log.md](experiment_log.md) (只增不改，advanced 在 §12)；環境、指令、陷阱在 [runbook.md](runbook.md)。
時間一律用臺灣時間報給使用者 (WSL 的 `date` 就是臺灣時間)。回覆用繁體中文，不用 em dash。

## 最新 (2026-12-17 20:30，第 27 次對話結束)

**狀態**：v2 是主模型，已定案 (seen 50、novel 48、same2 50、same1 50，各 50 集)。兩個對照和 v3 都在背景排隊。報告素材已 push (`802fbae`)；之後的 commit 還沒 push。使用者在線上。

**這次做的**：組員提議讓模型學會「沒有同色箱的積木留在原位」(他們的 `unmatched_1` / `unmatched_3`)，使用者 20:14 同意。v3 的程式寫好並排進佇列，設計和檢查在 experiment_log §12.29。**模擬器部分 (場景、錄製、判定) 還沒實際跑過**，單元測試和 CPU 試跑有過。

**正在跑** (setsid，不要停；`pgrep -af '^/bin/bash /c/pai/adv/chain_cm'` 應有三條；log 都是 `/c/pai/adv/<鏈名>.log`，完成 = `<鏈名> finished`)：
1. `chain_cm_v2`：一般 ACT `act_cm_plain_v1` 訓練，20:25 到 58k / 200k，約 5.8 步/秒 (使用者的遊戲共用 GPU；log `outputs/train_act_cm_plain_v1.log`)，估 12-18 03:15 練完 → `cm_plain_{seen,novel,same2,same1}_s42`，估 06:00-07:30
2. `chain_cm_v1x`：`act_cm_match_v1x` 40k 步 → `cm_match1x_{same2,same1}_s42`，估 09:00-11:00
3. `chain_cm_v3`：開發影像 → 錄 96 集 (`matching_skip_v1`) → 檢查、合併 → `act_cm_match_v3` 40k 步 → seed 7 各 12 集 → `cm_match3_{unmatched1,unmatched3}_s42` (估 13:00-17:00) → 原本四項 (估 15:30-19:30) → v2 的 unmatched 兩項 (再 2 小時，可省略)。檢查沒過或 seed 7 低於 8/12 會自己停
- 時間是估的，先看 log 重新算

**接下來**：
1. 重新接上監測 (舊 session 的不會通知新的)：背景執行 `notes/act/raw/advanced/watch_cm.sh <三個鏈 log 已看過的行數>` (交接時是 `41 1 1`)。有里程碑、錯誤、鏈中斷或 15 分鐘沒有 log 就結束並印出下一次的行數，再接著跑
2. `cm_plain_*` 每項測完：`collect_result.sh <名>` → jsonl 從 `outputs/rollout/fix/` 複製到 `notes/act/raw/advanced/rollouts/` → `proposal_metrics.py`、`one_per_box.py`，和 v2 做 `paired_stats.py` (先用 `compare_factors.py` 確認場景相同)
3. 有新結果要改：`report_figures.py` 重跑、experiment_log (對照寫 §12.28，v3 寫 §12.29)、`report_draft.md` 的 `[TBD]` (§3.2、§4.4、loss 圖說)、`REPORT_GUIDE.md` 的「待補」、README 表格、本檔結果表
4. v1x 同樣處理，回答「v2 的改善是不是只因為多練 40k 步」
5. v3 開錄後看 `gen_cm_skip.log` 的成功數和畫面；出錯就修 `../pai-v3` (分支 `act-v3`)、commit、重啟 `chain_cm_v3.sh` (做完的步驟會跳過)
6. commit 後 `git push advanced act:ACT_Eric`

**等使用者選 (12-18 02:50 提的，使用者說明天再選；選之前不要開始或排隊)**：v3 之後 (估 12-18 16:00-18:00) GPU 空出來可做的四項，建議順序：
1. v2 換新場景 seed 123，四項各 50 集，約 2.5 小時 (v2 的同色成績不是盲測)
2. `--decouple 0.8` 和 `--counterfactual 0.5` 各自單獨練 40k 步，測 same2 / same1，約 5 小時
3. v2 換訓練 seed (`--seed`，現在是 1000) 從頭練 200k + 40k，測四項，約 10-10.5 小時
4. 一般 ACT 換訓練 seed，測四項，約 9.5-10 小時
- 新的鏈要在 v3「結束或自己停下」後都能開始；組員環境若要做，插在第 3 項前

**等組員回覆 (使用者：看組員說要不要跑，不要自己開始，也不用再問)**：用組員的 120 集資料集和環境訓練、測試 v2 的方法。訓練約 8 小時 + 測試 2-3 小時；風險見計畫全貌。

**馬上會踩到的陷阱**：
- **v1x 練完前不要把 `act-v3` merge 回 `act`** (v1x 會讀主目錄的 `train_act_match.py`)，也不要動 Windows clone。v3 的鏈會自己把 Windows clone 拉到 `act-v3`；之後要先 merge 回 `act`，`pull.sh` 才能 fast-forward
- v3 的 rollout 用 `../pai-v3` 版的 `proposal_metrics.py` (多了「留在桌上」一欄)；`one_per_box.py` 等舊工具沒有為「沒有箱子」(target 是 None) 檢查過
- 訓練或 rollout 時不要另外開 sim；離線工具前加 `CUDA_VISIBLE_DEVICES=""`，CPU 用 `OMP_NUM_THREADS=4 nice`
- 正在跑的 .sh 不要改
- push 只推 `advanced` 的 `ACT_Eric`；`docs/Group4_advanced_proposal.pdf` 有組員學號，不要 commit

## 計畫全貌

### 目標與時程
- NYCU Physical AI 期末專題 (spec `docs/Course Project Spec.pdf` 在上一層目錄；Advanced 要求在 §2.2 Requirements 1-6，沒有成功率門檻)。**12-19 中午前大致完成並 push，組員開始寫報告**；報告 12-22 截止
- 分工：最後的 report、SmolVLA 比較、海報由組員做；我們做 ACT 的實作，交出整理好的數據和講解。proposal 已通過審核
- Entry 已完成：act_v6 + te k 0.01，4 seed 200/200 (§12.14)；權重 HF `Eric-Hong/act-toyblocks-entry`，資料集 HF `Eric-Hong/toyblocks-collection-act-v6`

### 設定 (color matching) 的設計
- 三種積木依序夾 (bridge → cylinder → triangle)，放進同色箱；箱 14 x 20 x 8 cm 三個並排；訓練 5 色 (紅藍綠黃紫)，新顏色 5 色 (橘青粉紅棕白)；任務文字固定；成功 = 箱內各邊縮 1 cm、低於箱口、60 秒內
- 180 集 = 60 種配色 x 3，箱子位置平衡，每集三個目標都不同 (`tasks/toy_blocks_color_matching/matching.py`)；驗證三軸都 met (§12.26)
- 和 proposal 不同處 (報告 §2.3 有表)：沒有遙控、沒有第二輪、沒切 90/10、積木區距基座 56-66 cm、每種形狀在箱內有固定位置；靜止門檻 30 → 40 幀
- 測試 (proposal §6)：seen / novel / same2 / same1，各 50 集、seed 42、4 env、te k 0.01；附 Wilson CI，分開報配對正確率和放置完成率。proposal 目標：分布內 50%

| 組 | 在測什麼 | 結果 (seen / novel / same2 / same1，各 50 集) |
|---|---|---|
| act_cm_match_v1 | BlockMatcher 逐積木選箱 + ACT，從頭訓練 200k | 50 / 49 / 1 / 0 |
| **act_cm_match_v2** (主模型，定案) | v1 + 40k 步，`--decouple 0.8 --counterfactual 0.5`：ACT 只聽手上積木自己的目標 | **50 / 48 / 50 / 50** |
| act_cm_plain_v1 | 一般 ACT，同資料、同增強、200k；差別只有配對結構 | **39 / 34 / 0 / 0** (§12.28) |
| act_cm_match_v1x | v1 + 40k 步，不加 v2 的兩個改動；排除「只是多練」 | same2 **0** / same1 **0** |
| act_cm_match_v3 | v2 + 40k 步，加 96 集「跳過沒有同色箱的積木」示範，選箱多一個「都不對」；測 unmatched 兩項，並重測四項看有沒有退步 | 排隊中 (§12.29) |

- 數字出處：`notes/act/raw/advanced/rollouts/cm_match{,2}_*_s42.jsonl`，用 `proposal_metrics.py` 重算；v2 開發檢查 seed 7 same2 / same1 各 12/12
- matcher 四項全對的集數 v1、v2 都是 50 / 48 / 50 / 50；novel 的錯都是白色積木 (ep 8、16)，不為此調模型
- 離線照目標走的比例 (持有積木和別人同箱)：v1 64 / 53 / 36%，v2 10k 步時 135/135 三種都是 (`target_obedience.py`，訓練集畫面)

### 流程 (← 現在位置)
1. 環境、腳本示範、錄 180 集、驗證 ✔
2. v1 訓練和四項測試 ✔ → v2 訓練和四項測試 ✔
3. 一般 ACT 對照 ← 訓練中 → 四項測試 → v1x 訓練和兩項測試
4. v3 (沒有同色箱就留在桌上)：程式 ✔ → 錄製 → 訓練 → 六項測試 (排隊中；失敗也不影響報告主線)
5. (等組員回覆) 在組員的資料集和環境上訓練、測試我們的方法。未驗證的風險：他們的環境沒在我們電腦跑過；示範可能沒有固定放置位置，same1 可能互卡；matcher 的相機常數要改
6. 素材給組員 ✔ (已 push)；對照組成績補進去後再 push，12-19 中午前完成
- 不做：120 集和 180 集比較 (時程)；v2 不處理「沒有同色箱」(模組一定會選一個箱子，列為限制；由 v3 補)

### 講解時要守住的說法
- v2 是看到 v1 在 seed 42 same2 失敗後才設計，同色成績不是盲測；兩個改動沒有分開測；一個訓練 seed
- 可以說「沒有錄任何同色示範、沒看過同色畫面」；不能說「訓練時沒有同箱的目標」：反事實增強會改出同箱的目標數值，動作換自別集
- v1 的失敗不是單純「一箱一個」：same2 42/49 是，same1 只有 15/41；準確說法是示範沒出現過的目標組合，ACT 不照各積木自己的目標走
- 選箱模組：固定視窗是空間先驗、訓練用顏色標籤、開頭第 20-40 步讀一次後固定；新顏色 = 示範沒出現過，不是像素上沒看過類似色相
- v3 是知道弱點後才設計，不是盲測；`unmatched` 不在 proposal 四項裡；判定和組員相同，但環境不同，不能同表比較
- 不說 ACT 完全沒學到顏色，不說已證明 causal confusion

### 組員的 advanced repo (不同環境，不能直接比；§12.28)
- 資料集 `taica-physical-ai-2026fw/toy-blocks-color-matching-01` (120 集)，本機看 `git fetch advanced` 後的 `git show advanced/<分支>:<檔>` (`adv/*` 是舊的，不會更新)
- 12-17 組員的 main 更新到 `4882f4c`：只有 `unmatched_3` 換新版，我們的 v3 已經是同一版 (§12.29)。之後在他們的環境測試，要用這版或更新的 main；他們表上的 `unmatched_3` 是舊版成績，不能引用成新版
- in / ood / same2 / same1：一般 ACT 46 / 34 / 2 / 0%；SmolVLA 36 / 16 / 4 / 0%；SmolVLA + RGB 選箱 + 放置修正 49 / 49 / 49 / 49 (各 50 集，分支 `smolVLA_advance`)

### 舊設定 (color sorting，6 色、13 cm 箱) 的結果，報告的基本難度 (jsonl 在 `outputs/rollout/fix/`，50 集)
- seen s42：端到端 ACT 12、成對資料 17、加輔助 loss 17、手寫辨色 + ACT 46、**結構化 act_match_ft_v1 50** (s123 seen 50 / heldout 50)、給真值目標 50 (§12.14、12.18、12.24)
- 發現：動作沒問題，一般 ACT 比不出顏色，缺的是配對結構，不是影像骨幹 (§12.21-12.22)

### 決定 (仍有效)
- 2026-12-17：`ACT-Eric` (舊 repo) 維持現狀不退回；之後推新 repo `advanced` 的 `ACT_Eric`；HF 上傳已同意並完成
- 2026-12-17：v3 照 §12.29 的規劃做，v2 維持主模型；組員自己做 visualizer 截圖和分工百分比
- commit 不加 co-author；一次只改一個變因；GPU 不要閒置

### 工具與陷阱
- `/c/pai/adv/sim.sh <log名> '<腳本與參數>'` 跑一次 Windows sim；`/c/pai/adv/pull.sh` 同步 Windows clone (要先 commit)；鏈的複本在 `notes/act/raw/advanced/`
- 分析：`collect_result.sh`、`proposal_metrics.py`、`episodes_brief.py`、`one_per_box.py`、`paired_stats.py` (McNemar)、`compare_factors.py` (場景是否相同)、`report_photos.py` (照片圖)、`report_figures.py` (其他報告圖)
- 不要加 `--headless`；reset 後前 2-18 步畫面有前一集殘影，讀顏色用第 20 步以後
- `color_matcher.py` 的相機和積木位置常數 (`CM_*`) 必須和 env cfg 一致
- 用 LeRobotDataset 解碼後再 fork DataLoader，要清 `_default_decoder_cache`
- checkpoint、資料集、stores 不進 git

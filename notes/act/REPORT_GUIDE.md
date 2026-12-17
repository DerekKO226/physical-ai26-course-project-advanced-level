# 寫報告用的素材清單 (ACT 部分)

給寫 report 的組員。英文草稿在 [report_draft.md](report_draft.md)，章節順序和 spec §6.3 相同，可以直接剪貼或改寫。這份文件說明每一節用哪張圖、重點是什麼、哪些話不能說。
更新時間：2026-12-18 02:45。標「待補」的測試正在跑，預計 12-18 上午補齊。

## 一句話版本

- **Entry**：一般 ACT，模型設定沒有改，只改示範資料和推論方式，從 0/50 做到 200/200。
- **Advanced**：積木放進同色的箱子，指令不說顏色。我們在 ACT 前面加一個小模組負責「哪個積木配哪個箱子」，再用反事實目標訓練，讓 ACT 照著這個答案走。四項測試是 50、48、50、50 (各 50 集)，其中 5 種新顏色和同色積木都沒有示範過。

## 主要成績 (Advanced，各 50 集，seed 42，所有模型面對同樣的場景)

| 模型 | seen 見過的顏色 | novel 新顏色 | same2 兩個同色 | same1 三個同色 |
|---|---|---|---|---|
| v1：選箱模組 + ACT | 50 | 49 | 1 | 0 |
| **v2：v1 + 反事實目標訓練 (最終模型)** | **50** | **48** | **50** | **50** |
| v1x：v1 多練同樣步數，不加反事實目標 (對照) | 不測 | 不測 | 待補 | 待補 |
| 一般 ACT (對照) | 39 | 待補 | 待補 | 待補 |

成功的條件：60 秒內三個積木都在自己顏色的箱子裡。一個放錯，整集就算失敗。

## 每一節用什麼

| spec §6.3 的要求 | 草稿 | 圖表 (`notes/act/figures/`) | 狀態 |
|---|---|---|---|
| 1 任務、動機 | §1 | `test_scenes.jpg` | 完成 |
| 2 集數、收集方式比例 | §2.1 | 草稿的表 | 完成 |
| 2 用工具看資料 | §2.3 | `matching_episode.jpg`，加一張 visualizer 截圖 | **請幫忙截圖** (見下) |
| 2 和 Entry 的差別、和 proposal 的差別 | §2.3 | 草稿的表 | 完成 |
| 3 模型架構、訓練設定 | §3 | `architecture.png` (`.svg` 可以編輯) | 完成 |
| 4 泛化軸、需求、驗證結果、覆蓋圖 | §4.1 | `coverage_*.png` (4 張) | 完成 |
| 4 覆蓋範圍內外的成功率 | §4.1、§4.4 | `compare_*.png` | 完成 |
| 4 loss 曲線 | §3.2、§4.2 | `training_loss_entry.png`、`training_loss.png` | 只差 v1x 曲線 |
| 4 成功率 | §4.2、§4.4 | `results.png` | 對照組待補 |
| 4 rollout 截圖 | §4.2、§4.4 | `rollout_entry.jpg`、`rollout_same1.jpg`、`rollout_novel.jpg` | 完成 |
| 4 Advanced 評估設計和理由、驗證工具的效果 | §4.3、§4.4 | | 完成 |
| 5 討論 | §5 | | 完成 |
| 6 分工和百分比 (加起來 100%) | §6 | | **全組決定** |
| 7 公開連結 | §7 | | 完成 |

要人手動做的：
1. **visualizer 截圖**：開 https://huggingface.co/spaces/lerobot/visualize_dataset?dataset=Eric-Hong/toyblocks-color-matching-v1&episode=0 ，截一張有兩個相機和動作曲線的畫面。
2. 第 6 節的分工百分比。
3. 全文 15 頁以內，含參考文獻和附錄。超過的話，先縮 §4.4 的失敗分析和 §5。

## 怎麼講解

**為什麼一般 ACT 不夠** (§3.2 開頭)：在比較簡單的前一版任務 (6 色)，一般 ACT 抓放幾乎全對，但選箱子接近亂猜，12/50。直接告訴它正確的箱子就 50/50。所以缺的是「比較顏色」這一步，不是動作。注意：這是前一版任務的結果。在現在的任務，一般 ACT 的 seen 是 39/50，配對 85%，不是亂猜；v2 在同樣場景是 50/50 (McNemar p = 0.001)。

**選箱模組做什麼** (`architecture.png` 橘色部分)：開頭看一次前視角畫面，取出 3 個積木和 3 個箱子各自的特徵，用同一個函式比較，每個積木得到三個箱子的機率。這 9 個數字接在關節角後面交給 ACT。每個積木各選各的，所以兩個積木可以選同一個箱子。

**v1 為什麼同色會失敗** (`rollout_same1.jpg` 上排)：same2 和 same1 的 100 個場景，模組全部讀對，但 ACT 沒有照著走。示範裡三個積木永遠去三個不同的箱子，ACT 沒有機會學到「每個積木只看自己的目標」。

**v2 改了什麼** (下排)：只改訓練，沒有錄新示範。(a) 把不是手上那塊的目標隨機換掉；(b) 把手上那塊的目標也換成隨機的箱子，同時把動作換成另一集真的走去那個箱子的動作。結果 same2 從 1 變 50，same1 從 0 變 50。同場景逐集比較，49 比 0 和 50 比 0，McNemar p < 0.001。

**loss 看不出好壞** (`training_loss_entry.png`)：Entry 的 act_v6 在每一步 loss 都比 v0、v1 高，成功率卻是 200/200，v0、v1 是 0/50 和 5/50。要看 rollout。

**驗證工具的用處和極限**：Entry v0 訓練前就看得出位置覆蓋是 0/4，後來果然 0/50。但覆蓋率 100% 的 v1 也只有 5/50。覆蓋是必要條件，不是充分條件。

## 不能這樣說

| 不要寫 | 原因 | 可以寫 |
|---|---|---|
| v2 的同色成績是盲測 | v2 是看到 v1 在同一批 same2 場景失敗後才設計的 | 四項測試在訓練前就定好；v1 是盲測，v2 的同色測試不是 |
| 訓練時沒有兩個積木同箱的情況 | (a)(b) 會改出同箱的目標數值 | 沒有錄同色示範，也沒有看過同色的畫面 |
| 改善來自 (b) 反事實動作 | 兩個改動沒有分開測，v2 還多練 40k 步 | 這一套訓練方法有效；多練的影響看 v1x (待補) |
| v1 失敗是因為「一個箱子只放一個」 | same2 有 42/49 集是這樣，same1 只有 15/41 | 示範沒出現過的目標組合，ACT 不照各積木自己的目標走 |
| 一般 ACT 在我們的 Advanced 任務選箱子接近亂猜 | 那是前一版 6 色任務 (12/50)；現在的 seen 是 39/50 | 一般 ACT 學到一部分見過顏色的配對，但 11 集放錯箱，v2 全部放對 |
| 模型完全沒看過新顏色 | 增強會旋轉色相 | 新顏色沒有出現在任何示範 |
| 和組員 `main` 分支的 ACT / SmolVLA 直接比高低 | 環境、資料、測試場景都不同 | 分開列表，註明設定不同 |

其他要寫的限制：每個模型只有一個訓練 seed；選箱模組用固定的視窗，相機和箱子位置不能變；只在模擬裡測過。

## 連結

- 程式：分支 `ACT_Eric`。重現步驟：[REPRODUCE_advanced.md](REPRODUCE_advanced.md)
- Entry 模型：https://huggingface.co/Eric-Hong/act-toyblocks-entry
- Entry 資料集：https://huggingface.co/datasets/Eric-Hong/toyblocks-collection-act-v6
- Advanced 資料集：https://huggingface.co/datasets/Eric-Hong/toyblocks-color-matching-v1
- Advanced 模型 (v2)：https://huggingface.co/Eric-Hong/act-toyblocks-color-matching
- 每一集的紀錄：`notes/act/raw/advanced/rollouts/`。所有數字的來源和過程：[experiment_log.md](experiment_log.md) (中文，Advanced 在 §12)

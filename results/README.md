# results

每次訓練留下的設定、測試結果和訓練曲線。模型權重不在 git 裡，用 `python -m tools.fetch_weights` 從 Hugging Face Hub 下載到同樣的路徑。

| 路徑 | 內容 |
|---|---|
| `<日期>-<名稱>/` | 早期的單次訓練（Exp 006–015）：`config.json`、`results.md` / `results.json`（測試成績）、`curves.png`、`hf_test.json`（60 張 HF 測試譜）、`select25.json`（用 25 張驗證譜重挑的 checkpoint） |
| `20261101-0021-pool120/` | README 引用的老師：上面那些，加上 26 張真實測試譜的 `replays/`（都經過 osu!lazer 重新判定） |
| `experiments/<id>/seed<N>/` | 用 `state/run.py` 跑的假設（Exp 015 起）：`summary.json`（挑到的 checkpoint、驗證分數、測試成績、完整設定） |
| `experiments/019-*` 到 `026-*` | 只看畫面的學生（模擬器）：`summary.json`、每輪的紀錄 |
| `experiments/027-*` 到 `031-*` | 真實遊戲階段的訓練紀錄（程式沒有公開，見 [最終報告](../report/REPORT.md)） |
| `real-game/student-cycle31.pt` | 最強的學生：自我訓練迴圈第 31 輪的最終模型（權重在 Hugging Face，`python -m tools.fetch_weights --only champion`）。請勿當作外掛使用 |
| `history/` | 最早的 baseline 和 120 Hz 比較 |

實驗的假設和判讀都在 [docs/RESEARCH.md](../docs/RESEARCH.md)，設定檔在 [experiments/](../experiments/)。

> [!IMPORTANT]
> **研究用程式。請勿把這裡的程式或公開的模型當作外掛使用。** 測試模式只會在本機自己編譯、打過補丁的 osu!lazer 裡打，而且遊戲必須登出，所以不會送出任何東西。不要在官方 osu! 伺服器、多人遊戲或任何會送出成績的地方用 bot：這違反規則、會被封號，也對自己打譜的玩家不公平。在真實遊戲裡做的自我訓練迴圈沒有公開。

![osu-rl：會打 osu! 的神經網路，14 首沒看過的譜 99.10%](docs/banner.png)

# osu-rl

**教神經網路只看畫面打 osu!：先訓練一個讀譜面的 RL 老師，再讓一個只看螢幕的學生向它學。**

<p>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/Vision-PyTorch-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Stable-Baselines3 PPO" src="https://img.shields.io/badge/RL-Stable--Baselines3%20PPO-5A67D8">
  <img alt="Gymnasium" src="https://img.shields.io/badge/Env-Gymnasium-0081A5">
  <img alt="Checked against osu!lazer" src="https://img.shields.io/badge/osu!lazer-99.95%25%20match-FF66AA">
  <a href="https://huggingface.co/SQL1024/osu-rl"><img alt="Weights on Hugging Face" src="https://img.shields.io/badge/Weights-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-22C55E"></a>
</p>

[English](README.md) · 繁體中文

- **跟真實遊戲一致的模擬器。** 用 Python 照 osu!lazer 的判定規則重寫，再交給 lazer 本身重新判定：82,149 個判定裡 **99.95%** 完全一致。
- **讀譜面的 RL 老師。** PPO，用隨機譜和真實譜訓練，在 26 張沒看過的 ranked 譜上 **99.0%**（12 張 FC、6 張 SS），另外 60 張 **99.4%**。
- **只看畫面的學生。** 卷積網路只拿 160×120 的灰階畫面，用 DAgger 模仿老師。經過真實遊戲裡的自我訓練迴圈之後，在 14 首沒練過的 6.5–8.9★ 譜上平均 **99.10%**，跟老師（99.05%）打平。

## 實際打譜

最強的學生在 osu!lazer 裡只看畫面打 LIFE [Loneliness]（5.95★、172 BPM，ranked）。它從沒練過這首，這一局打出 100.00%（SS、全連）。右下角是學生當下那一刻的場面簡化重畫（譜面的狀態，不是它實際收到的 160×120 畫面）。有音樂的完整一局在 [YouTube](https://youtu.be/xtN1P6LRDNE)（無聲版在 [Hugging Face](https://huggingface.co/SQL1024/osu-rl/blob/main/media/life-loneliness.mp4)）：

[![視覺學生只看畫面，在 osu!lazer 裡打 LIFE Loneliness](docs/realgame-life.gif)](https://youtu.be/xtN1P6LRDNE)

老師在模擬器裡打 Renatus [Insane]（左），右邊是同一刻的學生視角，跟測試模式給 OBS 的畫面一樣（學生實際收到的是 160×120 灰階畫面）：

![RL 老師在模擬器裡打譜，旁邊是學生視角](docs/demo-view.gif)

## 做法

強化學習要幾千萬步，真實遊戲只能照真實時間跑。所以照 *Learning by Cheating* 的想法把問題拆成兩半：老師在快速的模擬器裡學「怎麼打」，可以直接看譜面答案；學生只看畫面，學「看出老師知道的事」。

| 階段 | 輸入 | 在哪裡訓練 | 結果 | 程式 |
|---|---|---|---|---|
| 1. 老師（[`state/`](state/)） | 接下來 3 個物件的位置和時間 | 模擬器，PPO | 26 張沒看過的 ranked 譜 99.0% | ✅ |
| 2. 學生（[`vision/`](vision/)） | 160×120 灰階畫面 + 游標 | 模擬器，向老師 DAgger | 約 82%：只靠模擬器不夠 | ✅ |
| 3. 自我訓練迴圈 | 真實遊戲的畫面 | 真的 osu!lazer：打、讓老師標註、再練、晉升 | 14 首沒練過的 6.5–8.9★ 譜 99.10% | 模型 ✅、迴圈 ❌（[原因](#倫理)） |

[測試模式](docs/USAGE.md#test-mode)可以讓學生在本機編譯的 osu!lazer 裡離線打譜，並顯示成績。最強的學生（第 3 階段的最終模型）有公開，就是為了這個用途（`python -m tools.fetch_weights --only champion`），但訓練它的迴圈沒有公開。

完整經過和每個失敗的實驗都在 [最終報告](report/REPORT.md) 和 [研究紀錄](docs/RESEARCH.md)。

## 結果

**老師，在模擬器裡**（測試譜都沒在訓練裡出現過，依 beatmapset 切分；[細節](results/20261101-0021-pool120/results.md)）：

| 測試集 | acc（平均 / 中位數） | FC | autoplay |
|---|---|---|---|
| 26 張 ranked 譜（CS 3–9、AR 2–9.6、OD 2–9.2） | **99.0% / 99.5%** | 12 / 26 | 100% |
| Hugging Face 資料集的 60 張 ranked 譜 | **99.4% / 99.6%** | 26 / 60 | 99.99% |
| 50 張隨機譜 | 97.3% / 98.1% | 15 / 50 | 99.96% |

這 26 張的 replay 在 [`results/20261101-0021-pool120/replays/`](results/20261101-0021-pool120/replays)，可以直接用 osu! 打開看。

**學生，在真實遊戲裡**（自我訓練迴圈的最終模型，考試歌都沒練過）：

| 難度 | 學生（真實遊戲，只看畫面） | 老師（模擬器，讀譜面） |
|---|---|---|
| 6.5–7★（4 首） | **99.71%** | 98.61% |
| 7–7.5★（3 首） | 98.22% | 99.49% |
| 7.5–8★（3 首） | **99.47%** | 99.07% |
| 8–9★（4 首） | 98.85% | 99.14% |

## 快速開始

需要 Python 3.11 以上。先裝 [PyTorch](https://pytorch.org/get-started/locally/)（只跑老師用 CPU 版就夠），再：

```bash
pip install -r requirements.txt
```

訓練好的模型放在 Hugging Face Hub 的 [SQL1024/osu-rl](https://huggingface.co/SQL1024/osu-rl)，這個指令會把它們下載到程式預設的位置：

```bash
python -m tools.fetch_weights
```

讓老師打一張譜，輸出可以用 osu! 打開的 replay：

```bash
python -m state.play path/to/map.osu --out replay.osr
```

訓練、評估、視覺學生、用 lazer 驗證模擬器，以及測試模式（學生離線打真實遊戲），見 [docs/USAGE.md](docs/USAGE.md)（英文）。模擬器涵蓋哪些機制、怎麼驗證、老師的觀察和獎勵，見 [docs/SIMULATOR.md](docs/SIMULATOR.md)（英文）。

## 專案結構

| 路徑 | 內容 |
|---|---|
| [`core/`](core/) | `.osu` 解析、slider 路徑、stacking、隨機譜；`.osr` 寫入 |
| [`state/`](state/) | 老師：模擬器環境、PPO 訓練、挑 checkpoint、評估、lazer 驗證 |
| [`vision/`](vision/) | 學生：CPU / GPU 畫面繪製、DAgger 訓練 |
| [`testmode/`](testmode/) | 測試模式：在網頁上挑譜，讓學生在打過補丁的 lazer 裡離線打，即時看數據和每局分析；學生用的 skin；給 OBS 用的學生視角 |
| [`tools/`](tools/) | 收集譜面、下載權重、橫幅和示範 GIF、訓練曲線、實驗排程 |
| [`experiments/`](experiments/) | 每個假設一個設定檔，任何 seed 都能重跑 |
| [`results/`](results/README.md) | 每次訓練的設定、測試結果、訓練曲線、lazer 判定過的 replay |
| [`lazer/`](lazer/) | 放進 ppy/osu 的 headless 測試、遊戲內的「RL Bot」mod，以及編譯測試模式專用版本的補丁（[`lazer/bridge/`](lazer/bridge/README.md)） |
| [`report/`](report/REPORT.md)、[`docs/`](docs/) | 最終報告、研究紀錄、使用說明、模擬器說明 |

## 倫理

不要在官方 osu! 伺服器用 bot 打譜：這違反規則、帳號會被封鎖，對其他玩家也不公平。這個 repo 有兩個部分會碰到遊戲。模擬器產生的 replay 不會送出任何成績。測試模式打的是在本機編譯、打過補丁、有自己資料夾的 lazer，而且只要登入就拒絕開打，所以不會連到 osu! 伺服器。第 3 階段透過虛擬繪圖板打真實遊戲的自我訓練迴圈刻意沒有公開。它的最終模型有公開，讓人可以研究、在測試模式裡觀看。**請勿把它當作外掛使用。**譜面的版權屬於原作者，不收錄在 repo 裡，工具只會下載到本機做研究。

## 授權

[MIT](LICENSE)（第三方聲明見 [NOTICE](NOTICE)）。`lazer/` 的 C# 以 [ppy/osu](https://github.com/ppy/osu)（MIT）為基礎，模擬器的判定規則照 ppy/osu 的原始碼重寫。

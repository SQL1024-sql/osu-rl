# osu-rl

**An osu!standard player trained with reinforcement learning, in a Python simulator whose judgement follows osu!lazer's own code; then a vision-only student that imitates it from rendered frames.**

- A PPO teacher that reads the beatmap reaches **99.0%** accuracy on 26 unseen ranked maps; its replays, re-judged by osu!lazer, agree with the simulator on **99.95%** of judgements.
- A convolutional student that only sees the screen learns from the teacher with DAgger. The [final report](report/REPORT.md) covers the whole study, including a real-game phase whose code is not published here (see [Ethics](#倫理)).

> 文件以繁體中文為主。研究的完整經過在 [最終報告（暫定）](report/REPORT.md) 和 [研究紀錄](docs/RESEARCH.md)。

## 結果

### 讀譜面的 RL 老師（state/）

模型用隨機生成的譜，加上 5082 張 Hugging Face 上的真實 ranked 譜訓練。測試譜都沒在訓練裡出現過（依 beatmapset 切分），最佳 checkpoint 用另外的驗證集挑選，詳見 [results](results/20261101-0021-pool120/results.md)。

| 測試集 | acc（平均 / 中位數） | FC | 平均 miss | autoplay |
|---|---|---|---|---|
| 26 張真實 ranked 譜（CS 3–9、AR 2–9.6、OD 2–9.2） | **99.0% / 99.5%** | **12 / 26** | 0.7 | 100% |
| 60 張 HF 測試譜（另一批沒看過的 ranked 譜） | **99.4% / 99.6%** | **26 / 60**（15 張 SS） | 0.4 | 99.99% |
| 50 張沒看過的隨機譜 | 97.3% / 98.1% | 15 / 50 | 1.1 | 99.96% |

- 26 張真實譜裡有 6 張 SS；BAKENOHANA（AR9.6 OD9.2）FC 97.77%；801165 的 1612 個物件 combo 2359 / 2359。
- 這 26 張的 replay 在 [results/20261101-0021-pool120/replays/](results/20261101-0021-pool120/replays)，都經過 osu!lazer 重新判定，27394 / 27409（99.95%）個判定和模擬器完全一致。
- 弱點：CS9 的譜（88%，超出訓練範圍）；跳和 slider 頭的時機偶爾偏到 100。
- 換 seed 檢查：acc 大約有 ±0.4% 的差異，FC 數的差異更大。改用 25 張驗證譜挑 checkpoint（H6）之後，seed 之間的差距從最多 3.5% 縮小到 0.3–0.7%。

![training curves](results/20261101-0021-pool120/curves.png)

### 只看畫面的學生（vision/）

學生輸入 160×120 灰階畫面加一張以游標為中心的小圖，輸出游標移動和按鍵，用 DAgger 模仿老師。只在模擬器裡練時，學生停在 **約 82%**，主要卡在判斷什麼時候該點（Exp 019–026）。之後搬進真實 osu!lazer 自我訓練的結果（14 首沒練過的 6.5–8.9★ 譜平均 99.10%）見 [最終報告](report/REPORT.md)。

## 這個專案在做什麼

1. **模擬器**（[state/env.py](state/env.py)、[core/beatmap.py](core/beatmap.py)）：Gymnasium 環境，120 Hz，整數 ms 時鐘，讀真正的 `.osu` 檔：
   - circle / slider / spinner；slider 的 L / P / B / C 四種曲線、SV、tick / repeat / tail
   - follow circle 追蹤、stacking、K1 / K2 雙鍵
   - classic note lock（`LegacyHitPolicy`）、OD 判定窗口、房間規則（不開 Classic）
2. **老師**（[state/train.py](state/train.py)）：PPO。觀察是游標、按鍵和接下來 3 個物件；動作是游標 dx、dy 和兩個鍵。
3. **評估**（[state/evaluate.py](state/evaluate.py)、[state/select_ckpt.py](state/select_ckpt.py)）：用驗證譜挑 checkpoint，在測試譜上和腳本寫的完美玩家（autoplay）對照。
4. **驗證**（[state/verify.py](state/verify.py)、[lazer/tests/TestSceneOsuRLReplay.cs](lazer/tests/TestSceneOsuRLReplay.cs)）：模擬器打一次寫出 `.osr`，osu!lazer 在 headless 模式重播，逐個物件比對兩邊的判定。
5. **學生**（[vision/student.py](vision/student.py)、[vision/gpu_render.py](vision/gpu_render.py)）：GPU 批次畫出 lazer 會顯示的畫面，學生只看畫面模仿老師。

### 模擬器有多準

用腳本玩家加上不同程度的雜訊去打譜，故意製造 miss、斷追蹤、亂按，再和 lazer 逐項比對：

| 驗證 | 一致的判定 |
|---|---|
| 30 張 fuzz 隨機譜 × 3 種雜訊 | 11264 / 11268（99.96%） |
| 26 張真實譜 × 3 種雜訊（autoplay） | 82112 / 82149（99.95%） |
| 26 張真實譜（訓練出的模型） | 27391 / 27409（99.93%） |

剩下的差異來自 lazer 在 replay 兩幀之間的更新時間不固定：同一個 replay 重播兩次，結果也可能不同。過程中抓到的差異（判定窗口取整 `floor(w) − 0.5`、兩幀之間用上一幀的按鍵更新、slider 子物件的判定順序等）都記在 [研究紀錄](docs/RESEARCH.md)。

### 觀察 / 動作 / 獎勵

- **觀察（38 維）**：游標位置、兩個鍵、圓半徑、50 判定窗口；接下來 3 個物件的相對位置、距離打點時間、種類；進行中 slider 的追蹤狀態和球未來 3 個時間點的位置；進行中 spinner 的完成度。
- **動作（4 維）**：游標 dx、dy（上限 4.8 px/ms），K1、K2（> 0 為按住）。
- **獎勵**：300 = +1、100 = +0.4、50 = +0.1、miss = −1；slider tick +0.1 / −0.3；spinner 依完成度；空點 −0.05；朝目標靠近的距離 shaping。

## 安裝

需要 Python 3.11 以上。先照 [pytorch.org](https://pytorch.org/get-started/locally/) 裝 PyTorch（只跑 state/ 用 CPU 版就夠；vision/ 和 `--device hybrid` 要 CUDA 版），再裝其他套件：

```bash
pip install -r requirements.txt
```

訓練好的模型放在 Hugging Face Hub，不在 git 裡。這個指令會把它們下載到程式預設的路徑（`results/...`、`lazer/mod/`）：

```bash
python -m tools.fetch_weights
```

所有指令都在 repo 根目錄執行。

### 譜面

譜面的版權屬於原作者，repo 不收錄任何 `.osu` 檔。

- **測試譜**（`maps/test/`）：從 ppy/osu 的測試資源收集 25 張；第 26 張 BAKENOHANA [What Has Been Lost] 要自己從 osu! 下載，存成 `maps/test/bakenohana.osu`。

  ```bash
  git clone https://github.com/ppy/osu ../ppy-osu
  ```

  ```bash
  python -m tools.get_maps
  ```

- **訓練譜**（`maps/hf/`）：從 Hugging Face 的 [project-riz/osu-beatmaps](https://huggingface.co/datasets/project-riz/osu-beatmaps) 串流一個分片（約 1 GB），只留下 osu!standard 的 `.osu`，音檔不會寫進硬碟，依 beatmapset 切成 train / val / test。這些譜只能自己留著做研究。

  ```bash
  curl -sL https://huggingface.co/datasets/project-riz/osu-beatmaps/resolve/main/compressed/data-000000.tar | python -m tools.get_hf_maps -
  ```

  要補高星數的譜，可以用 `python -m tools.get_mirror_maps --min-stars 8 --max-stars 9`。

## 使用方式

模擬器自我檢查（需要 `maps/test/bakenohana.osu`）：

```bash
python -m state.test_env
```

用訓練好的老師打一張譜，輸出 replay（`--hz` 要和訓練時相同），`.osr` 可以直接拖進 osu! 觀看：

```bash
python -m state.play path/to/map.osu --model results/20261101-0021-pool120/best_model.zip --hz 120 --out replay.osr
```

給一個 `.osz`，幫每個 osu!standard 難度產生 replay；加 `--open` 會用本機 build 的 osu!lazer 匯入譜面和 replay：

```bash
python -m state.watch "path/to/map.osz" --out replays/my_map --diff Hard
```

### 訓練老師

20M 步在 Windows 純 CPU 約 1.5 小時；Linux / WSL2 加 `--device hybrid` 約 1 小時：

```bash
python -m state.train --steps 20e6 --hz 120 --gamma 0.995 --diff wide --timing 0.3 --spin-shaping --spin-free-press --pool maps/hf/train --pool-frac 0.5 --device hybrid --name pool120 --eval-map maps/test/renatus_insane.osu
```

```bash
python -m state.evaluate runs/<run> --hz 120
```

```bash
python -m state.analyze results/<run>/best_model.zip maps/test/*.osu --hz 120
```

```bash
python -m state.eval_hf results/<run> --hz 120
```

### 重跑一個假設

每個假設都是 [experiments/](experiments/) 裡的一個設定檔，內容有假設本身、訓練參數和可以自動檢查的成功標準（參數說明見 [experiments/README.md](experiments/README.md)）。任何人都可以用沒跑過的 seed 重跑：

```bash
python -m state.run experiments/015-tail-miss.json --seed 2
```

它會訓練、用 25 張驗證譜挑 checkpoint、打 26 張真實測試譜和 60 張 HF 測試譜，結果寫進 `results/experiments/<id>/seed<N>/`。成功與否看多個 seed 的平均；加 `--dry-run` 只印出指令。要排隊跑好幾個，用 [tools/queue_runs.py](tools/queue_runs.py)。

### 訓練只看畫面的學生

需要 NVIDIA GPU 和 CUDA 版 PyTorch。在 Linux / WSL2 上，GPU 繪圖會用 Triton（要裝跟 Python 同版本的開發標頭檔，例如 `sudo apt install python3.12-dev`）；沒有 Triton 時退回純 PyTorch 繪圖。

```bash
python -m vision.student --smoke   # 寫到 runs/smoke/
```

```bash
mkdir -p runs && nohup python -m vision.student --seed 0 > runs/019-s0.log 2>&1 &
```

模擬器程序數自動設成可用 CPU 核心數減 2；同一台跑好幾個 seed 時加 `--share N` 平分核心。RTX 4060 筆電一個 seed 約 2 小時。結果在 `results/experiments/019-student/seed<N>/summary.json`。

### 用 osu!lazer 驗證模擬器

需要 ppy/osu 的 clone 和 .NET 10 SDK：

```bash
cp lazer/tests/TestSceneOsuRLReplay.cs ../ppy-osu/osu.Game.Rulesets.Osu.Tests/
```

```bash
python -m state.verify --fuzz 30 --noise 0 0.3 1.0 --hz 120 --out runs/verify/fuzz
```

`state/verify.py` 用 `DOTNET_ROOT` 找 .NET 10（沒設定時用 Windows 的 `%LOCALAPPDATA%\Microsoft\dotnet10`），用 `OSU_REPO` 找 ppy/osu clone（預設 `../ppy-osu`）。

[lazer/mod/](lazer/mod/README.md) 是一個實驗性的 lazer「RL Bot」mod：把老師的權重匯出成純 C# 推論，像 Autoplay 一樣在遊戲裡離線播放。

## 專案結構

| 路徑 | 內容 |
|---|---|
| [core/](core/) | `.osu` 解析、slider 路徑、stacking、隨機譜生成（`beatmap.py`），`.osr` 寫入（`replay.py`） |
| [state/](state/) | 讀譜面的 RL 老師：模擬器環境、訓練、挑 checkpoint、評估、lazer 驗證、錯誤分析 |
| [vision/](vision/) | 只看畫面的學生：CPU / GPU 畫面繪製、DAgger 訓練 |
| [tools/](tools/) | 收集譜面、下載權重、畫訓練曲線、區網進度頁、實驗排程 |
| [experiments/](experiments/) | 每個假設的設定檔 |
| [results/](results/README.md) | 每次訓練的設定、測試結果、訓練曲線、lazer 判定過的 replay |
| [lazer/](lazer/) | 放進 ppy/osu 的 headless 測試（`tests/`）和 RL Bot mod（`mod/`） |
| [report/](report/REPORT.md) | 最終報告（暫定）、圖和畫圖程式 |
| [docs/RESEARCH.md](docs/RESEARCH.md) | 研究紀錄：每個實驗的假設、設定、結果、觀察（Exp 000–026） |

## 限制

- 沒有 HP / 失敗：replay 播放時不會中途失敗，但真的玩會失敗。
- 只學過不開 mod 的譜（HR / DT / HD …）。模擬器只算判定、acc、combo，不算 lazer 分數。
- lazer 在 replay 兩幀之間的更新時間不固定。落在一幀最後 1 ms 內的事件，模擬器無法完全對齊；這類事件很少見。

## 倫理

不要在官方 osu! 伺服器用 bot 打譜：這違反 osu! 的規則，帳號會被封鎖，對其他玩家也不公平。這個 repo 只放模擬器裡的研究程式：老師和學生都只在模擬器裡打，產生的 replay 不會送出任何成績。研究後段那些在真實遊戲裡擷取畫面、送出輸入的程式刻意沒有公開。

## 授權

[MIT](LICENSE)。`lazer/` 的 C# 程式以 [ppy/osu](https://github.com/ppy/osu)（MIT）為基礎，模擬器的判定規則照 ppy/osu 的原始碼重寫。

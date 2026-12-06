# Usage

Every command runs from the repository root. Paths such as `maps/`, `results/` and `runs/` are relative to it.

## Install

Python 3.11+. Install [PyTorch](https://pytorch.org/get-started/locally/) first: the CPU build is enough for the teacher (`state/`); the vision student (`vision/`) and `--device hybrid` need the CUDA build. Then:

```bash
pip install -r requirements.txt
```

The trained models are on the Hugging Face Hub at [SQL1024/osu-rl](https://huggingface.co/SQL1024/osu-rl), not in git. This puts them where the code expects them (`results/...`, `lazer/mod/`):

```bash
python -m tools.fetch_weights                 # everything
python -m tools.fetch_weights --only teacher  # just the teachers and the C# mod's weights
```

## Beatmaps

Beatmaps belong to their mappers, so none are committed. Keep the ones below on your own machine, for research only.

**Test maps** (`maps/test/`, 26 maps): 25 come from ppy/osu's test resources. Download the 26th, BAKENOHANA [What Has Been Lost], from osu! yourself and save it as `maps/test/bakenohana.osu`.

```bash
git clone https://github.com/ppy/osu ../ppy-osu
python -m tools.get_maps
```

**Training maps** (`maps/hf/`): streams one shard (~1 GB) of [project-riz/osu-beatmaps](https://huggingface.co/datasets/project-riz/osu-beatmaps), keeps only the osu!standard `.osu` files (audio never touches the disk), and splits them by beatmapset into train / val / test. Maps that share a set with `maps/test/` are dropped.

```bash
curl -sL https://huggingface.co/datasets/project-riz/osu-beatmaps/resolve/main/compressed/data-000000.tar | python -m tools.get_hf_maps -
```

To add ranked maps in a star range the dataset lacks: `python -m tools.get_mirror_maps --min-stars 8 --max-stars 9`.

## Play

The teacher plays a map and writes a `.osr` replay (open it in osu! once the map is in your game):

```bash
python -m state.play path/to/map.osu --out replay.osr
```

`--model` and `--hz` default to the final teacher (`results/20261101-0021-pool120/best_model.zip`, 120 Hz); `--hz` must match the model's training.

Replays for every osu!standard difficulty of a `.osz`; `--open` imports the map and the replays into a local osu!lazer build:

```bash
python -m state.watch "path/to/map.osz" --out replays/my_map --diff Hard
```

The demo GIF in the README:

```bash
python -m tools.make_demo maps/test/renatus_insane.osu --start 30 --seconds 8
```

And the banner:

```bash
python -m tools.make_banner maps/test/801165.osu --at 71
```

## Train the teacher

Self-check of the simulator (needs `maps/test/bakenohana.osu`):

```bash
python -m state.test_env
```

20M steps take about 1.5 h on CPU under Windows, about 1 h on Linux / WSL2 with `--device hybrid` (rollouts on CPU, updates on GPU):

```bash
python -m state.train --steps 20e6 --hz 120 --gamma 0.995 --diff wide --timing 0.3 --spin-shaping --spin-free-press --pool maps/hf/train --pool-frac 0.5 --device hybrid --name pool120 --eval-map maps/test/renatus_insane.osu
```

Evaluate a run (picks the checkpoint on validation maps, plays the test sets, writes `results/<run>/`), break down its errors, and score it on the 60 HF test maps:

```bash
python -m state.evaluate runs/<run> --hz 120
python -m state.analyze results/<run>/best_model.zip maps/test/*.osu --hz 120
python -m state.eval_hf results/<run> --hz 120
```

`python -m tools.plot runs/<run>` draws the training curves; `python -m tools.dashboard` serves a LAN page with the progress of running jobs.

## Rerun a hypothesis

Each hypothesis is a config in [`experiments/`](../experiments/) with the hypothesis itself, its training arguments and success criteria that are checked automatically ([parameters](../experiments/README.md)). Anyone can rerun one with a seed nobody has run yet:

```bash
python -m state.run experiments/015-tail-miss.json --seed 2
```

It trains, picks the checkpoint on 25 validation maps, plays the 26 real and 60 HF test maps, and writes `results/experiments/<id>/seed<N>/summary.json`. Judge the criteria on the mean over seeds, not on one seed. `--dry-run` only prints the training command. To queue several:

```bash
python -m tools.queue_runs experiments/016-lookahead.json --seeds 1 2 3
```

## Train the vision student

Needs an NVIDIA GPU and the CUDA build of PyTorch, plus `maps/hf/` and `maps/test/`. On Linux / WSL2 the GPU renderer uses Triton, which needs the Python headers of your Python version (for example `sudo apt install python3.12-dev`); without Triton it falls back to plain PyTorch, which is much slower.

A smoke test (a few minutes with Triton; it writes to `runs/smoke/`, and near-zero accuracy is expected):

```bash
python -m vision.student --smoke
```

A full run. The number of simulator processes defaults to the usable CPU cores minus 2; with several runs on one machine, add `--share N` to split the cores:

```bash
mkdir -p runs && nohup python -m vision.student --seed 0 > runs/019-s0.log 2>&1 &
```

One seed takes about 2 h on an RTX 4060 laptop. The results go to `results/experiments/019-student/seed<N>/`: one model per round and `summary.json` (the picked round, validation accuracy per round, real / HF test accuracy, lazer accuracy with 20 ms of latency).

## Check the simulator against osu!lazer

Needs the ppy/osu clone and the .NET 10 SDK. Add the headless test to the clone:

```bash
cp lazer/tests/TestSceneOsuRLReplay.cs ../ppy-osu/osu.Game.Rulesets.Osu.Tests/
```

Then let a scripted player with noise play random maps, have lazer re-judge every replay, and compare judgement by judgement:

```bash
python -m state.verify --fuzz 30 --noise 0 0.3 1.0 --hz 120 --out runs/verify/fuzz
python -m state.verify maps/test/*.osu --model results/20261101-0021-pool120/best_model.zip --hz 120 --out runs/verify/model
```

`state/verify.py` finds .NET 10 through `DOTNET_ROOT` (default: `%LOCALAPPDATA%\Microsoft\dotnet10` on Windows) and the clone through `OSU_REPO` (default: `../ppy-osu`).

## The RL Bot mod

[`lazer/mod/`](../lazer/mod/README.md) runs the teacher inside osu!lazer as an Automation mod, like Autoplay: the weights are exported to a plain binary (`python -m state.export_weights`) and evaluated in C#, offline.

## Test mode

Test mode is a web page that lets a vision student play maps in the real osu!lazer, offline, and shows what it scored. It runs on Windows only.

1. Build the osu-rl research build of lazer: see [`lazer/bridge/`](../lazer/bridge/README.md). It is a patch on ppy/osu with its own data folder, so it never touches an installed lazer.
2. Install the Windows screen capture package (`pip install -r requirements.txt` already does this on Windows), and fetch the students with `python -m tools.fetch_weights --only student`. A CUDA GPU is strongly recommended: the student steps at 120 Hz.
3. Start test mode, then open http://127.0.0.1:8780/:

```bash
python -m testmode
```

Test mode starts the game if it is not running. The game must stay **logged out**: the build refuses to play while logged in. Plays are never submitted.

The page lets you:

- **Pick maps:** the 26 test maps, maps downloaded earlier, maps from the Hugging Face library, or any osu.ppy.sh link or beatmap id. For a link or id, the whole set, with its music, is downloaded from a mirror; set `OSU_RL_MIRROR_*` to use another mirror.
- **Pick a model and mods,** and how many times to play each map.
- **Watch** the game window, or what the student sees, with live accuracy and judgements taken from the game's own judge events.
- **Read the results.** Every play is saved to `runs/testmode/results.jsonl`, with:
  - lazer's accuracy, next to the teacher's accuracy on the same map in the simulator;
  - misses by kind: no click, cursor off the circle, or cursor on it but still a miss;
  - hit error and unstable rate, missed slider ends, and step speed;
  - averages per map and per model.

The game plays in a borderless window and is captured even when other windows cover it. The display has to stay on, because Windows Graphics Capture slows to a few frames per second without one. Test mode keeps the display awake while it runs.

What to expect:

- **Test mode picks the strongest student by default:** `results/real-game/student-cycle31.pt`, the final model of the self-training loop, which averaged 99.10% on 14 unseen 6.5–8.9★ maps. `--only champion` downloads just this one. Its `.aim.json` holds the cursor offset measured for it in the game, and the code reads it automatically. **Do not use it as a cheat:** test mode only plays the patched build, logged out.
- **The students in `results/experiments/` were trained in the simulator only,** and they do much worse in the real game. For example, the best of them (`020-student`) scored 68% on a map where the strongest student scored 99.86–100%.
- **The skin matters.** By default, test mode builds the student's own skin, "osu-rl student" ([`testmode/skin.py`](../testmode/skin.py)), and plays with it. That skin draws gameplay the way the simulator's renderer does ([docs/SIMULATOR.md](SIMULATOR.md#what-the-vision-renderer-imitates)): grey circles with a white rim, small light numbers, a thin spinner ring and a dot for the cursor. With it, the strongest student plays as well as with the study's own skin: 100.00% and 98.52% on two maps where it scored 99.86% and 97.36% with the study's skin. With lazer's default skin it plays far worse. `--skin other.osk` plays with another skin, and `--skin current` keeps whatever skin the game has. `python -m testmode.skin` writes the .osk alone (`runs/testmode/osu-rl student.osk`), if you want to open it in your own lazer.

**Recording or streaming it with OBS:** test mode also serves the student's view for a corner of the video at http://127.0.0.1:8770/ ([`testmode/obs_view.py`](../testmode/obs_view.py)). In OBS, add a Browser source with that URL, 640 x 480, and drag it into a corner. By default it is the map drawn plain from the game state (white circles, grey approach circles, transparent black, so the game shows through); `--obs-view-style input` shows the frames the model actually got, with its moves and keys.

Other options:

| Option | What |
|---|---|
| `--port` | The page's port (default 8780) |
| `--obs-view PORT` | The student's view for OBS (default 8770; 0: off) |
| `--obs-view-style` | `neuro` (default): the map drawn plain from the game state; `input`: the model's own frames |
| `--mute` | Leave the game's volume alone in the Windows mixer |
| `--host 0.0.0.0` | Open the page from other devices on the network; needs `OSU_RL_TESTMODE_TOKEN` (16+ characters), and `?token=<it>` once in the address |

| Environment variable | What |
|---|---|
| `OSU_RL_FORK_EXE` | The built `osu!.exe`, if it is not in `../ppy-osu` |
| `OSU_RL_INSTANCE=N` | Run a second copy beside the first, with its own data folder and bridge port |

`python -m testmode.bridge launch|status|menu` starts the game, prints its state, or sends it back to the main menu.

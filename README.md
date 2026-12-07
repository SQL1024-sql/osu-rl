> [!IMPORTANT]
> **Research code. Do not use it, or the published models, as a cheat.** Test mode plays only a locally built, patched osu!lazer while it is logged out, so it submits nothing. Never use a bot on the official osu! servers, in multiplayer, or anywhere scores are submitted: it breaks the rules, gets accounts banned, and is unfair to everyone who plays the game themselves. The self-training loop that played the real game is not published.

![osu-rl: a neural network that plays osu!, 99.10% accuracy on 14 unseen maps](docs/banner.png)

# osu-rl

**Teaching a neural network to play osu! from pixels: first an RL teacher that reads the beatmap, then a vision-only student that learns to play from the screen alone.**

<p>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/Vision-PyTorch-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Stable-Baselines3 PPO" src="https://img.shields.io/badge/RL-Stable--Baselines3%20PPO-5A67D8">
  <img alt="Gymnasium" src="https://img.shields.io/badge/Env-Gymnasium-0081A5">
  <img alt="Checked against osu!lazer" src="https://img.shields.io/badge/osu!lazer-99.95%25%20match-FF66AA">
  <a href="https://huggingface.co/SQL1024/osu-rl"><img alt="Weights on Hugging Face" src="https://img.shields.io/badge/Weights-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-22C55E"></a>
</p>

English · [繁體中文](README.zh-TW.md)

- **A simulator that matches the real game.** osu!lazer's judgement rules are re-implemented in Python and checked against lazer itself: re-judged replays agree on **99.95%** of 82,149 judgements.
- **An RL teacher that reads the beatmap.** PPO, trained on random and real maps, scores **99.0%** accuracy on 26 unseen ranked maps (12 full combos, 6 SS) and **99.4%** on 60 more.
- **A student that only sees the screen.** A CNN gets a 160×120 grayscale frame and imitates the teacher with DAgger. After a self-training loop in the real game, it averaged **99.10%** on 14 unseen 6.5–8.9★ maps, level with its teacher (99.05%).

## See it play

The strongest student playing LIFE [Loneliness] (5.95★, 172 BPM, ranked) in osu!lazer, from the screen alone. It never trained on this map, and played it at 100.00% (SS, full combo). In the bottom right corner is a plain redraw of the playfield at the student's moment (the map as it stands, not its actual 160×120 input). Watch the full play with music [on YouTube](https://youtu.be/xtN1P6LRDNE) (a silent copy is [on Hugging Face](https://huggingface.co/SQL1024/osu-rl/blob/main/media/life-loneliness.mp4)):

[![The vision student playing LIFE Loneliness in osu!lazer from the screen alone](docs/realgame-life.gif)](https://youtu.be/xtN1P6LRDNE)

The teacher playing Renatus [Insane] in the simulator (left), next to the student's view at the same moment as test mode shows it for OBS (right; the student itself gets a 160×120 grayscale frame):

![The RL teacher playing in the simulator, next to the student's view](docs/demo-view.gif)

## How it works

Reinforcement learning needs tens of millions of steps, which the real game can only run in real time. So the study splits the problem in two, in the spirit of *Learning by Cheating*: a teacher learns *how to play* in a fast simulator where it may read the answers, and a student learns *to see* what the teacher knows, from pixels.

| Stage | Input | Trained in | Result | Code |
|---|---|---|---|---|
| 1. Teacher ([`state/`](state/)) | the next 3 objects' positions and timing | the simulator, PPO | 99.0% on 26 unseen ranked maps | ✅ |
| 2. Student ([`vision/`](vision/)) | 160×120 grayscale frames + cursor | the simulator, DAgger from the teacher | ~82%: the simulator alone was not enough | ✅ |
| 3. Self-training loop | the real game's screen | real osu!lazer: play, label with the teacher, retrain, promote | 99.10% on 14 unseen 6.5–8.9★ maps | model ✅, loop ❌ ([why](#ethics)) |

[Test mode](docs/USAGE.md#test-mode) lets the students play maps in a locally built osu!lazer, offline, and shows what they scored. The strongest student, the final model of stage 3, is published for that (`python -m tools.fetch_weights --only champion`), but the loop that trained it is not.

The full story, with every failed experiment, is in the [final report](report/REPORT.md) and the [research log](docs/RESEARCH.md) (both in Traditional Chinese).

## Results

**Teacher, in the simulator** (maps never seen in training, split by beatmapset; [details](results/20261101-0021-pool120/results.md)):

| Test set | Accuracy (mean / median) | Full combos | Autoplay |
|---|---|---|---|
| 26 ranked maps (CS 3–9, AR 2–9.6, OD 2–9.2) | **99.0% / 99.5%** | 12 / 26 | 100% |
| 60 ranked maps from the Hugging Face set | **99.4% / 99.6%** | 26 / 60 | 99.99% |
| 50 random maps | 97.3% / 98.1% | 15 / 50 | 99.96% |

Its replays for the 26 maps are in [`results/20261101-0021-pool120/replays/`](results/20261101-0021-pool120/replays): open them in osu! to watch.

**Student, in the real game** (final model of the self-training loop, maps it never trained on):

| Map difficulty | Student (real game, pixels only) | Teacher (simulator, reads the map) |
|---|---|---|
| 6.5–7★ (4 maps) | **99.71%** | 98.61% |
| 7–7.5★ (3 maps) | 98.22% | 99.49% |
| 7.5–8★ (3 maps) | **99.47%** | 99.07% |
| 8–9★ (4 maps) | 98.85% | 99.14% |

## Quick start

Python 3.11+. Install [PyTorch](https://pytorch.org/get-started/locally/) first (CPU is enough for the teacher), then:

```bash
pip install -r requirements.txt
```

The trained models are on the Hugging Face Hub at [SQL1024/osu-rl](https://huggingface.co/SQL1024/osu-rl); this downloads them to where the code expects them:

```bash
python -m tools.fetch_weights
```

Let the teacher play a map and write a replay you can open in osu!:

```bash
python -m state.play path/to/map.osu --out replay.osr
```

Training, evaluation, the vision student, checking the simulator against lazer, and test mode (a student playing the real game, offline) are in [docs/USAGE.md](docs/USAGE.md). What the simulator models, how it was validated, and the teacher's observations and rewards are in [docs/SIMULATOR.md](docs/SIMULATOR.md).

## Repository layout

| Path | What |
|---|---|
| [`core/`](core/) | `.osu` parsing, slider paths, stacking, random maps; `.osr` writing |
| [`state/`](state/) | The teacher: simulator environment, PPO training, checkpoint selection, evaluation, lazer verification |
| [`vision/`](vision/) | The student: CPU/GPU frame rendering, DAgger training |
| [`testmode/`](testmode/) | Test mode: a web page where a student plays maps in the patched lazer, offline, with live and per-play statistics; the student's skin; the student's view for OBS |
| [`tools/`](tools/) | Map collection, weight download, banner and demo GIF, training curves, run queue |
| [`experiments/`](experiments/) | One config per hypothesis, rerunnable with any seed |
| [`results/`](results/README.md) | Configs, test results, curves and lazer-checked replays of every run |
| [`lazer/`](lazer/) | Headless tests to drop into ppy/osu, an in-game "RL Bot" mod, and the patch that builds test mode's research build ([`lazer/bridge/`](lazer/bridge/README.md)) |
| [`report/`](report/REPORT.md), [`docs/`](docs/) | Final report, research log, usage and simulator notes |

## Ethics

Never use a bot on the official osu! servers: it breaks the rules, gets the account banned, and is unfair to other players. Two parts of this repository touch the game. The simulator's replays submit no scores. Test mode plays a patched lazer, built locally with its own data folder, and that build refuses to play while logged in, so its plays never reach the osu! servers. The stage 3 self-training loop, which played the real game through a virtual tablet, is deliberately left out. Its final model is published so that it can be studied and watched in test mode. **Do not use it as a cheat.** Beatmaps belong to their mappers and are not included: the tools fetch them for local research use.

## License

[MIT](LICENSE) (third-party notices in [NOTICE](NOTICE)). The C# in `lazer/` builds on [ppy/osu](https://github.com/ppy/osu) (MIT), and the simulator's judgement rules are re-implemented from its source.

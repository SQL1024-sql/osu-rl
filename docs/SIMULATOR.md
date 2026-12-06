# The simulator and the teacher

## What the simulator models

[`state/env.py`](../state/env.py) is a Gymnasium environment with an integer-millisecond clock, stepped at 120 Hz. It reads real `.osu` files through [`core/beatmap.py`](../core/beatmap.py) and follows osu!lazer's judgement code rule by rule:

- hit circles, sliders and spinners;
- slider curves of all four kinds (linear, perfect circle, Bézier with red anchors, Catmull), cut to their length;
- slider velocity, ticks, repeats and tails; the follow circle;
- stacking, and two keys (K1 / K2);
- classic note lock (`LegacyHitPolicy`), the OD hit windows, and online room rules (no Classic mod: slider heads are judged on timing).

Training mixes random maps (40 objects, from `core.beatmap.random_osu`, across a wide difficulty range) with real ranked maps from `maps/hf/train`.

## How well it matches osu!lazer

Every play can be written as a `.osr` replay. [`state/verify.py`](../state/verify.py) has osu!lazer replay it headlessly through its own judgement engine ([`lazer/tests/TestSceneOsuRLReplay.cs`](../lazer/tests/TestSceneOsuRLReplay.cs)) and compares the two, object by object. To cover misses, broken slider tracking and stray presses, a scripted player plays with several levels of noise:

| Check | Matching judgements |
|---|---|
| 30 random fuzz maps × 3 noise levels | 11,264 / 11,268 (99.96%) |
| 26 real maps × 3 noise levels (scripted player) | 82,112 / 82,149 (99.95%) |
| 26 real maps (the trained teacher) | 27,391 / 27,409 (99.93%) |

The rest comes from lazer updating the game at uneven times between two replay frames: the same replay re-judged twice by lazer can differ too. Differences found and fixed along the way include:

- lazer rounds hit windows as `floor(w) − 0.5`;
- between two replay frames, lazer updates the game with the previous frame's keys;
- the order in which slider sub-objects are judged;
- the 400 ms miss boundary is strict;
- before beatmap format v8, tick spacing ignores slider velocity.

Each one is written up in the [research log](RESEARCH.md) (Exp 003–005, in Traditional Chinese).

## The teacher

PPO ([Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)), trained by [`state/train.py`](../state/train.py).

**Observation (38 numbers):**

- cursor position, both keys, circle radius, the 50 hit window;
- for each of the next 3 objects: relative position, time until its hit, whether it exists, whether it is a slider or a spinner;
- the slider in progress: whether it is tracked, time left, the ball's relative position at 3 future moments;
- the spinner in progress: completion, time left, the cursor's position relative to its centre.

**Action (4 numbers):** cursor dx and dy (at most 4.8 px/ms), K1 and K2 (held when > 0).

**Reward:**

- 300 = +1, 100 = +0.4, 50 = +0.1, miss = −1;
- slider tick +0.1, missed tick −0.3;
- spinners by completion;
- a press that hits nothing −0.05;
- distance shaping toward the next target, and a bonus for hitting closer to the perfect time.

Checkpoints are picked on a validation set of 5 random maps plus 20 real map sections (H6): with random maps alone, picks were noisy enough that seeds differed by up to 3.5%; with the larger set, by 0.3–0.7%.

## Limits

- No HP or failing: replays never fail midway, but a real play can.
- Only maps without mods (HR, DT, HD …) were trained on. The simulator computes judgements, accuracy and combo, not lazer's score.
- Events in the last millisecond of a lazer frame cannot always be lined up, because of lazer's uneven update times; they are rare.

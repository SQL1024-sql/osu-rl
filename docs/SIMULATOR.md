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

## What the vision renderer imitates

The student's frames come from [`vision/render.py`](../vision/render.py) (CPU) and [`vision/gpu_render.py`](../vision/gpu_render.py) (GPU, same parameters), not from the game. They imitate one particular osu!lazer screen, the one the student later played on in the real game. Its frames only transfer to lazer if the game shows the same thing, so these are assumptions the renderer makes, not options.

**Game settings** (lazer's `game.ini` and `framework.ini`):

| Setting | Value | Why |
|---|---|---|
| Background dim / blur (`DimLevel`, `BlurLevel`) | 100% / 100% | the renderer draws on pure black |
| Lighten during breaks (`LightenDuringBreaks`) | off | the background would flash grey between sections |
| Storyboard (`ShowStoryboard`) | off | the renderer draws hit objects only |
| Hit lighting (`HitLighting`) | off | no glow when an object is hit |
| Beatmap skins and colours (`BeatmapSkins`, `BeatmapColours`) | off | every map looks the same, whatever its mapper chose |
| Leaderboard, health bar, star fountains | off | nothing but the playfield on screen |
| Window mode | borderless | the frame is the 4:3 middle of a 16:9 screen |

**Skin.** A plain skin whose brightnesses are the renderer's (fractions of white on black, `FILL`, `RIM`, … in `render.py`; fitted to 14 lazer screenshots):

- hit circles: dark grey fill (0.15) with a white rim (0.95, 12% of the radius wide). The renderer puts a small dot (0.6) in the middle where the combo number would be; the skin in the game showed the digits at the same brightness;
- approach circles: grey rings (0.4, 10% of the radius wide);
- sliders: a nearly black body (0.05) with a light border (0.85); the ball looks like a hit circle;
- spinners: a grey ring (0.5);
- the cursor: a small dot. The renderer does not draw it; the student gets the cursor's position as a separate input;
- nothing else on the playfield: no judgements, follow points, reverse arrows, slider ticks, follow circle or cursor trail; hit objects vanish within 60 ms of being hit.

The playfield fills 80% of the screen's height and sits 8 osu! pixels lower than centre, as in lazer. A frame is 160×120 grayscale and spans 640×480 osu! pixels (0.25 frame pixels per osu! pixel); with `--fovea`, a sharper close-up around the cursor (0.75 frame pixels per osu! pixel) is added. [`testmode/skin.py`](../testmode/skin.py) builds a lazer skin that draws gameplay this way, so the real game looks like these frames. The study's own skin file is not included, because it was derived from another author's skin. Its gameplay images were the same, except for the combo digits and the spinner's small icons, which `skin.py` draws itself.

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

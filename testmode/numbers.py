"""The numbers of a play: lazer's accuracy and counts from the game's judgements, misses by kind, and the teacher's
accuracy on the same map in the simulator (what the student is measured against).
"""
import ctypes
import json
import os

import numpy as np

# lazer's accuracy (ScoreProcessor, standard, non-classic): base score over its maximum
BASE = {"Great": 300, "Ok": 100, "Meh": 50, "Miss": 0}


def live_stats(judgements):
    """Accuracy, combo and counts from the game's judge events so far ({t, start, kind, result, offset, hit})."""
    got = top = 0
    combo = max_combo = 0
    counts = dict(great=0, ok=0, meh=0, miss=0, tail_miss=0, tick_miss=0)
    offsets = []
    for j in judgements:
        kind, res = j.get("kind"), j.get("result")
        if kind in ("HitCircle", "SliderHeadCircle", "Spinner"):
            got, top = got + BASE.get(res, 0), top + 300
            counts[{"Great": "great", "Ok": "ok", "Meh": "meh"}.get(res, "miss")] += 1
            if res in ("Great", "Ok", "Meh") and kind != "Spinner" and j.get("offset") is not None:
                offsets.append(float(j["offset"]))
        elif kind == "SliderTailCircle":
            got, top = got + 150 * (res == "SliderTailHit"), top + 150
            counts["tail_miss"] += res != "SliderTailHit"
        elif kind in ("SliderTick", "SliderRepeat"):
            got, top = got + 30 * (res == "LargeTickHit"), top + 30
            counts["tick_miss"] += res != "LargeTickHit"
        else:
            continue
        if res in ("Miss", "LargeTickMiss"):  # a missed slider end does not break the combo in lazer
            combo = 0
        else:
            combo += 1
            max_combo = max(max_combo, combo)
    o = np.array(offsets) if offsets else None
    return dict(accuracy=got / top if top else None, combo=combo, max_combo=max_combo, **counts,
                mean_offset=float(o.mean()) if o is not None else None,
                ur=float(o.std() * 10) if o is not None and len(o) > 1 else None, judged=len(judgements))


def classify(lazer_path, map_path):
    """Each circle / slider head miss's kind: 'no click' (no key went down within the 50 window), 'off' (keys went
    down but the cursor was never on the circle at one of them) or 'on' (it was, and it still missed: the click went
    to another object, or note lock)."""
    from core.beatmap import radius
    import vision.student as S
    d = json.load(open(lazer_path, encoding="utf-8"))
    bm = S.load(map_path)
    r, w50 = radius(bm.cs), bm.windows[2]
    fr = np.array(d["frames"], float)
    t, xy, b = fr[:, 0], fr[:, 1:3], fr[:, 3].astype(int)
    down = np.nonzero(b[1:] & ~b[:-1])[0] + 1  # frames where some key went down
    c = dict(no_click=0, off=0, on=0, spin_miss=0)
    for start, kind, result, *_rest, x, y, _hit in d["judgements"]:
        if kind in ("HitCircle", "SliderHeadCircle") and result == "Miss":
            k = down[(t[down] >= start - w50) & (t[down] <= start + w50)]
            if not len(k):
                c["no_click"] += 1
            elif np.any(np.hypot(*(xy[k] - (x, y)).T) <= r):
                c["on"] += 1
            else:
                c["off"] += 1
        elif kind == "Spinner" and result == "Miss":
            c["spin_miss"] += 1
    return c


def play_numbers(lazer_path, map_path):
    """What one finished play's game record (-lazer.json) says: counts, hit error, misses by kind."""
    d = json.load(open(lazer_path, encoding="utf-8"))
    cols = d.get("judgement_cols") or ["start", "kind", "result", "offset", "time", "x", "y", "hit"]
    s = live_stats([dict(zip(cols, j)) for j in d["judgements"]])
    s["max_combo"] = d.get("max_combo", s["max_combo"])
    try:
        s.update(classify(lazer_path, map_path))
    except Exception as e:  # noqa: BLE001 - the counts above still hold
        s["classify_error"] = f"{type(e).__name__}: {e}"
    s.pop("combo", None)
    return s


def teacher_acc(path):
    """The teacher's lazer accuracy on the map in the simulator (the student's teacher, playing as in its training).
    Runs in a low-priority process of its own: the student may be playing meanwhile."""
    if os.name == "nt":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # BELOW_NORMAL
    import torch
    torch.set_num_threads(1)
    import vision.student as S
    from state.env import OsuEnv
    from state.evaluate import model_policy
    model = S.teacher("cpu")
    env = OsuEnv(S.load(path), hz=S.HZ, k=model_policy(model).k, classic=False)
    obs, _ = env.reset(seed=0)
    done = False
    while not done:
        obs, _, done, _, _ = env.step(model.predict(obs, deterministic=True)[0])
    return env.lazer_accuracy()

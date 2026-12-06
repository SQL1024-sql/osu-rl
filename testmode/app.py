"""Test mode: a web page to pick maps for the vision student, watch it play them in the osu-rl build of osu!lazer, and
read the numbers. The plays are offline: the game must be logged out, and nothing is submitted anywhere.

    python -m testmode                  # http://127.0.0.1:8780/
    python -m testmode --skin my.osk    # another skin (default: the student's own, testmode/skin.py)
    python -m testmode --host 0.0.0.0   # from another device: needs OSU_RL_TESTMODE_TOKEN, and ?token=<it> once

The page:
- maps: the 26 test maps (maps/test), the Hugging Face library (maps/hf/index.csv), maps downloaded before, and any
  osu.ppy.sh link or beatmap id (the whole set fetched from a mirror, with its music);
- models: the students under results/real-game and results/experiments (python -m tools.fetch_weights --only student),
  or any path;
- the queue: add (n times, with mods), remove, move, clear; skip the map being played; pause after it;
- the play: the game's window, what the student sees, live accuracy and judgements from the game's judge events;
- results: every play (runs/testmode/results.jsonl) with accuracy, the teacher's accuracy on the same map in the
  simulator, misses by kind, hit error and unstable rate, slider ends, step speed; per map and model averages; one
  play's hit errors over time and their histogram.
"""
import argparse
import csv
import glob
import hashlib
import http.cookies
import http.server
import json
import os
import re
import socketserver
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor

from testmode.game import Game, keep_awake
from testmode.numbers import live_stats, play_numbers, teacher_acc
from testmode.player import PLAYER

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join("runs", "testmode")
RESULTS = os.path.join(DIR, "results.jsonl")
QUEUE = os.path.join(DIR, "queue.json")
TEACHER = os.path.join(DIR, "teacher.json")
DOWNLOADS = os.path.join(DIR, "downloads.json")
MAPS = os.path.join(DIR, "maps")
VOLUME = os.path.join(DIR, "volume.json")
FLOW = os.path.join(DIR, "flow.json")
FLOW_DEFAULT = dict(results_s=6.0, select_s=5.0)  # seconds on the results, then on song select, before the next map
RATE = {"DT": 1.5, "NC": 1.5, "HT": 0.75}  # game time per real time with these mods
MODS = ["NF", "HD", "HR", "DT", "HT", "EZ"]
# the strongest student (fine-tuned in the real game; python -m tools.fetch_weights --only champion), else the best
# one trained in the simulator only
CHAMPION = "results/real-game/student-cycle31.pt"
DEFAULT_MODEL = CHAMPION if os.path.exists(CHAMPION) else "results/experiments/020-student/seed0/round6.pt"
# a beatmap mirror (osu.ppy.sh itself needs a login to download): one difficulty, a set with its difficulties, a set's .osz
LOOKUP = os.environ.get("OSU_RL_MIRROR_LOOKUP", "https://catboy.best/api/v2/b/{id}")
SET_LOOKUP = os.environ.get("OSU_RL_MIRROR_SET", "https://catboy.best/api/v2/s/{id}")
DOWNLOAD = os.environ.get("OSU_RL_MIRROR_DOWNLOAD", "https://catboy.best/d/{set}n")


def now_str():
    return time.strftime("%H:%M:%S")


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------- the mirror
def fetch(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "osu-rl-testmode/1.0"})  # the mirror wants a name
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        raise ValueError("no such map on the mirror" if e.code == 404 else f"the mirror answered {e.code}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise ValueError(f"cannot reach the mirror ({e})") from e


def lookup(beatmap_id):
    """The mirror's record of one difficulty: {id, set, md5, stars, length}."""
    try:
        b = json.loads(fetch(LOOKUP.format(id=int(beatmap_id)), timeout=20))
    except json.JSONDecodeError as e:
        raise ValueError("the mirror's answer is not JSON") from e
    if not isinstance(b, dict) or not b.get("beatmapset_id"):
        raise ValueError("no such map on the mirror")
    if b.get("mode_int", 0) != 0:
        raise ValueError("only osu!standard maps")
    return dict(id=int(b["id"]), set=int(b["beatmapset_id"]), md5=str(b.get("checksum") or ""),
                stars=float(b.get("difficulty_rating") or 0), length=int(b.get("total_length") or 0))


def osu_meta(path):
    meta = {}
    try:
        with open(path, encoding="utf-8-sig", errors="replace") as f:
            for line in f:
                m = re.match(r"^(Artist|Title|Version|BeatmapID|CircleSize|ApproachRate):(.*?)\s*$", line)
                if m:
                    meta[m.group(1)] = m.group(2)
                if line.startswith("[HitObjects]"):
                    break
    except OSError:
        pass
    return meta


def title_of(path):
    m = osu_meta(path)
    if "Title" not in m:  # the test maps carry no metadata: their file name (the beatmap id) is the title
        return os.path.basename(path)[:-4]
    return f"{m.get('Artist', '?')} - {m['Title']} [{m.get('Version', '?')}]"


def fetch_map(beatmap_id, set_id, md5):
    """Downloads the set (once, with its music) and keeps this difficulty's .osu: -> (osz path, osu path)."""
    os.makedirs(MAPS, exist_ok=True)
    osz = os.path.join(MAPS, f"{set_id}.osz")
    if not os.path.exists(osz):
        data = fetch(DOWNLOAD.format(set=set_id), timeout=120)
        if not data.startswith(b"PK"):
            raise ValueError("the mirror did not send a beatmap set")
        with open(osz + ".tmp", "wb") as f:
            f.write(data)
        os.replace(osz + ".tmp", osz)
    with zipfile.ZipFile(osz) as z:
        for name in z.namelist():
            if name.lower().endswith(".osu"):
                data = z.read(name)
                if hashlib.md5(data).hexdigest() == md5 or (not md5 and re.search(rb"^BeatmapID:\s*%d\s*$" % beatmap_id, data, re.M)):
                    path = os.path.join(MAPS, f"{beatmap_id}.osu")
                    with open(path, "wb") as f:
                        f.write(data)
                    return osz, path
    raise ValueError("this difficulty is not in the set the mirror sent (an older version?)")


# ----------------------------------------------------------------------------------------------- maps and models
def library():
    """Every map the page offers: [{path, title, group, stars, seconds, cs, ar, beatmap_id, osz}]."""
    rows, seen = [], set()

    def add(path, **kw):
        p = os.path.normpath(path)
        if p in seen or not os.path.exists(p):
            return
        seen.add(p)
        rows.append(dict(path=p.replace("\\", "/"), **kw))

    def num(m, k):
        return float(m.get(k, 0) or 0) or None

    for f in sorted(glob.glob("maps/test/*.osu")):
        m = osu_meta(f)
        add(f, title=title_of(f), group="26 test maps", stars=None, seconds=None, cs=num(m, "CircleSize"), ar=num(m, "ApproachRate"))
    downloaded = sorted(glob.glob(os.path.join(MAPS, "*.osu")))
    known = downloads_meta(downloaded)
    for f in downloaded:
        m, d = osu_meta(f), known.get(os.path.normpath(f).replace("\\", "/"), {})
        add(f, title=title_of(f), group="downloaded", stars=d.get("stars"), seconds=d.get("seconds"), beatmap_id=m.get("BeatmapID"),
            cs=num(m, "CircleSize"), ar=num(m, "ApproachRate"), osz=d.get("osz") if d.get("osz") and os.path.exists(d["osz"]) else None)
    if os.path.exists("maps/hf/index.csv"):
        for r in csv.DictReader(open("maps/hf/index.csv", encoding="utf-8")):
            add(f"maps/hf/{r['split']}/{r['beatmap_id']}.osu", title=f"{r['artist']} - {r['title']} [{r['version']}]",
                group=f"HF {r['split']}", stars=round(float(r["stars"]), 2), seconds=float(r["hit_length"]),
                cs=float(r["cs"]), ar=float(r["ar"]), beatmap_id=r["beatmap_id"])
    return rows


def downloads_meta(paths):
    """Stars, length and set file of downloaded maps ({path: {stars, seconds, set, osz}}); a map without them is
    looked up once on the mirror."""
    try:
        meta = json.load(open(DOWNLOADS, encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    changed = False
    for f in paths:
        key = os.path.normpath(f).replace("\\", "/")
        bid = osu_meta(f).get("BeatmapID")
        if meta.get(key, {}).get("stars") is not None or not bid or not bid.isdigit() or int(bid) <= 0:
            continue
        try:
            info = lookup(int(bid))
        except ValueError as e:  # offline: no stars this time
            print(f"no stars for {f}: {e}", flush=True)
            continue
        meta[key] = dict(stars=round(info["stars"], 2), seconds=info["length"], set=info["set"],
                         osz=os.path.join(os.path.dirname(f), f"{info['set']}.osz").replace("\\", "/"))
        changed = True
    if changed:
        save_json(DOWNLOADS, meta)
    return meta


def ckpt_label(path):
    p = path.replace("\\", "/")
    if p.endswith(CHAMPION):
        return "strongest (real game, cycle 31)"
    m = re.search(r"experiments/([^/]+)/(seed\d+)/([^/]+)\.pt$", p)
    return f"{m.group(1)} {m.group(2)} {m.group(3)}" if m else "/".join(p.split("/")[-3:])


def models():
    """[{path, label}]: the students under results/real-game and results/experiments, the default first."""
    found = sorted(glob.glob("results/real-game/*.pt")) + sorted(glob.glob("results/experiments/*/seed*/*.pt"))
    found.sort(key=lambda p: os.path.normpath(p) != os.path.normpath(DEFAULT_MODEL))
    return [dict(path=p.replace("\\", "/"), label=ckpt_label(p)) for p in found]


def default_model():
    m = models()
    return m[0]["path"] if m else ""


class Teacher:
    """The teacher's simulator accuracy per map (md5), worked out once in a background process and kept."""

    def __init__(self):
        self.lock = threading.Lock()
        try:
            self.cache = json.load(open(TEACHER, encoding="utf-8"))
        except (OSError, ValueError):
            self.cache = {}
        self.pending = set()
        self.ex = ProcessPoolExecutor(max_workers=1)

    def get(self, path):
        try:
            md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
        except OSError:
            return None
        with self.lock:
            if md5 in self.cache:
                return self.cache[md5]
            if md5 not in self.pending:
                self.pending.add(md5)
                self.ex.submit(teacher_acc, path).add_done_callback(lambda f: self._done(md5, f))
        return None

    def _done(self, md5, f):
        try:
            acc = float(f.result())
        except Exception as e:  # noqa: BLE001
            print(f"the teacher failed on {md5}: {e}", flush=True)
            acc = None
        with self.lock:
            self.pending.discard(md5)
            self.cache[md5] = acc
            save_json(TEACHER, self.cache)


# ----------------------------------------------------------------------------------------------- the runner
class Tester:
    """The queue and the thread that plays it."""

    def __init__(self, skin=None, sound=True, view=None):
        self.view = view  # testmode.obs_view.View for OBS, or None
        self.skin, self.sound = skin, sound
        self.sound_pid = None  # the game process whose sound was last turned on and set
        self.mixer = Mixer()
        self.volume = load_volume()
        self.lock = threading.Lock()
        self.queue, self.next_id = [], 1
        self.now = None  # the item being played, with "phase"
        self.paused = False
        self.skip = threading.Event()
        self.wake = threading.Event()
        self.log = []
        self.game = None
        self.imported = set()  # downloaded sets imported into the game this run
        self.sets = {}  # set id -> its difficulties (find_set)
        self._live_key, self._live = None, None
        self.flow = load_flow()
        self.last_end = None  # when the last play ended on its results screen
        self.old_game_said = False
        self.state = "starting"
        self.lib = library()
        self.lib_by_path = {r["path"]: r for r in self.lib}
        self.teacher = Teacher()
        self.results = []
        if os.path.exists(RESULTS):
            for line in open(RESULTS, encoding="utf-8"):
                try:
                    self.results.append(json.loads(line))
                except ValueError:
                    pass
        try:
            s = json.load(open(QUEUE, encoding="utf-8"))
            self.queue, self.next_id = s["queue"], s["next_id"]
        except (OSError, KeyError, ValueError):
            pass
        self.paused = bool(self.queue)  # a queue left from last time waits for "Resume"

    def say(self, text):
        line = f"[{now_str()}] {text}"
        print(line, flush=True)
        with self.lock:
            self.log = (self.log + [line])[-200:]

    def save_queue(self):
        save_json(QUEUE, dict(queue=self.queue, next_id=self.next_id))

    # ------------------------------------------------------------- the queue
    def add(self, paths, model, mods, repeat=1, front=False):
        mods = [m for m in MODS if m in (mods or [])]
        if "NF" not in mods:
            mods = ["NF"] + mods  # the student never learnt to fail: a failed play is not a score
        model = model or default_model()
        if not os.path.exists(model):
            raise ValueError(f"no model at {model}")
        items = []
        for p in paths:
            p = p.replace("\\", "/")
            if not os.path.exists(p):
                raise ValueError(f"no map at {p}")
            r = self.lib_by_path.get(p) or dict(path=p, title=os.path.basename(p), group="?", stars=None)
            for _ in range(max(1, min(50, int(repeat)))):
                items.append(dict(id=0, path=p, title=r["title"], group=r.get("group"), stars=r.get("stars"),
                                  osz=r.get("osz"), model=model.replace("\\", "/"), model_label=ckpt_label(model),
                                  mods=mods, added=time.time()))
        with self.lock:
            for it in items:
                it["id"] = self.next_id
                self.next_id += 1
            self.queue = items + self.queue if front else self.queue + items
            self.save_queue()
        for it in items:
            if mods == ["NF"]:
                self.teacher.get(it["path"])  # start working it out now if it is not known
        self.wake.set()
        return items

    def find_set(self, text):
        """An osu.ppy.sh link (a set, or one of its difficulties) or an id -> the set's osu!standard difficulties, from
        the mirror: {set_id, artist, title, creator, chosen, diffs: [{id, version, stars, length, cs, ar, od, bpm, md5}]}"""
        t = text.strip()
        m = re.search(r"beatmapsets/(\d+)(?:[^#]*#\w+/(\d+))?", t)
        if m:
            set_id, chosen = int(m.group(1)), int(m.group(2)) if m.group(2) else None
        else:
            m = re.search(r"/(?:b|beatmaps)/(\d+)", t) or re.match(r"^(\d+)$", t)
            if not m:
                raise ValueError("paste an osu.ppy.sh beatmap link or a beatmap id")
            try:  # a bare number is a difficulty's id first, a set's id if no difficulty has it
                chosen = int(m.group(1))
                set_id = lookup(chosen)["set"]
            except ValueError:
                if "/" in t:
                    raise
                set_id, chosen = int(m.group(1)), None
        try:
            d = json.loads(fetch(SET_LOOKUP.format(id=set_id), timeout=20))
        except json.JSONDecodeError as e:
            raise ValueError("the mirror's answer is not JSON") from e
        diffs = [dict(id=int(b["id"]), version=b.get("version") or "?", stars=round(float(b.get("difficulty_rating") or 0), 2),
                      length=int(b.get("total_length") or 0), cs=b.get("cs"), ar=b.get("ar"), od=b.get("accuracy"),
                      bpm=b.get("bpm"), md5=str(b.get("checksum") or ""))
                 for b in d.get("beatmaps") or [] if b.get("mode_int", 0) == 0]
        if not diffs:
            raise ValueError("this set has no osu!standard difficulty")
        diffs.sort(key=lambda x: x["stars"])
        self.sets[set_id] = diffs
        return dict(set_id=set_id, artist=d.get("artist"), title=d.get("title"), creator=d.get("creator"),
                    status=d.get("status"), chosen=chosen, diffs=diffs)

    def add_beatmaps(self, set_id, ids, model, mods, repeat=1):
        """Difficulties of a set found by find_set: the set is downloaded once (with its music) and each is queued."""
        diffs = {x["id"]: x for x in self.sets.get(int(set_id)) or self.find_set(str(set_id))["diffs"]}
        paths = []
        for bid in ids:
            x = diffs.get(int(bid))
            if x is None:
                raise ValueError(f"no difficulty {bid} in this set")
            if x["length"] > 900:
                raise ValueError(f"{x['version']} is longer than 15 minutes")
            osz, path = fetch_map(x["id"], int(set_id), x["md5"])
            path, osz = path.replace("\\", "/"), osz.replace("\\", "/")
            self.lib_by_path[path] = r = dict(path=path, title=title_of(path), group="downloaded", stars=x["stars"],
                                              seconds=x["length"], cs=x["cs"], ar=x["ar"], osz=osz, beatmap_id=x["id"])
            meta = downloads_meta([])
            meta[path] = dict(stars=x["stars"], seconds=x["length"], set=int(set_id), osz=osz)
            save_json(DOWNLOADS, meta)
            if not any(y["path"] == path for y in self.lib):
                self.lib.append(r)
            paths.append(path)
        return self.add(paths, model, mods, repeat)

    def remove(self, item_id):
        with self.lock:
            n = len(self.queue)
            self.queue = [q for q in self.queue if q["id"] != item_id]
            self.save_queue()
            return n != len(self.queue)

    def move(self, item_id, step):
        with self.lock:
            i = next((k for k, q in enumerate(self.queue) if q["id"] == item_id), None)
            if i is None:
                return False
            j = 0 if step == "top" else max(0, min(len(self.queue) - 1, i + int(step)))
            self.queue.insert(j, self.queue.pop(i))
            self.save_queue()
            return True

    def clear(self):
        with self.lock:
            n = len(self.queue)
            self.queue = []
            self.save_queue()
            return n

    def set_paused(self, paused):
        self.paused = bool(paused)
        self.wake.set()

    def skip_now(self):
        if self.now is None:
            return False
        self.skip.set()
        return True

    # ------------------------------------------------------------- playing
    def run(self):
        keep_awake(True)
        while True:
            try:
                self.step()
            except Exception as e:  # noqa: BLE001 - keep serving the page
                self.say(f"error: {type(e).__name__}: {e}")
                traceback.print_exc()
                self.state = "error"
                time.sleep(5)

    def step(self):
        with self.lock:
            item = self.queue[0] if self.queue and not self.paused else None
        if item is None:
            self.state = "paused" if self.paused and self.queue else "idle"
            self.wake.wait(1.0)
            self.wake.clear()
            return
        with self.lock:
            if not self.queue or self.queue[0]["id"] != item["id"]:
                return
            self.queue.pop(0)
            self.save_queue()
            self.now = dict(item, phase="getting ready", started=time.time())
        self.skip.clear()
        try:
            row = self.play(item)
        except Exception as e:  # noqa: BLE001 - e.g. the game crashed mid-map: kept as a play without a score
            traceback.print_exc()
            row = dict(self.row_of(item), accuracy=None, error=f"{type(e).__name__}: {e}")
            g = self.game
            if g is not None and g.clock is not None and not g.clock.connected:
                g.clock = None  # the next map starts the game again
            if g is not None and g.clock is not None:
                try:
                    g.clock.call(cmd="menu", timeout=10)
                except Exception:  # noqa: BLE001
                    g.clock = None
        finally:
            with self.lock:
                self.now = None
        if row is None:  # not played (the game may not play now): nothing to keep
            return
        self.results.append(row)
        os.makedirs(DIR, exist_ok=True)
        with open(RESULTS, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        acc = row.get("accuracy")
        self.say(f"#{row['no']} {item['title']}: " + (f"{acc:.2%}" if acc is not None else f"no score ({row.get('error')})"))

    def game_pid(self):
        g = self.game
        if g is not None and g.clock is not None and g.clock.connected:
            return g.pid
        return None

    def apply_sound(self):
        """The game's sound in the Windows volume mixer, once per game process: unmuted (Windows keeps a program's
        mute between runs) and at the slider's volume."""
        if not self.sound:
            return
        pid = self.game_pid()
        if not pid or pid == self.sound_pid:
            return
        if self.mixer.mute(pid, False) is None:
            return  # no audio session yet: again before the next map
        self.mixer.set(pid, self.mix())
        self.sound_pid = pid
        self.say(f"game sound on, volume {self.volume['level']:.0%}")

    def set_volume(self, level):
        level = max(0.0, min(1.0, float(level)))
        self.volume["level"] = level
        save_json(VOLUME, self.volume)
        pid = self.game_pid()
        r = self.mixer.set(pid, self.mix()) if pid else None
        if r is not None and self.sound and pid != self.sound_pid:
            self.mixer.mute(pid, False)
            self.sound_pid = pid
        return dict(level=level, applied=r is not None)

    def mix(self):
        """The mixer's volume for the slider's: the slider is the loudness (game volume x mixer volume)."""
        g = game_volume() or 1.0
        return min(1.0, self.volume["level"] / g) if g > 0 else 1.0

    def volume_state(self):
        g = game_volume()
        return dict(level=self.volume["level"], max=g if g is not None and g < 1.0 else 1.0)

    def restart_game(self):
        """Closes the game (between maps only) so that it starts again at full game volume with the next map."""
        if self.now is not None:
            raise ValueError("a map is being played: restart after it")
        if self.game is not None:
            self.game.restart()
        self.sound_pid = None
        self.last_end = None  # no results screen to wait on: the game starts at its menu
        full_game_volume()
        self.say("the game is closed: the next map starts it again at full game volume")
        return dict(ok=True)

    def pause_for(self, seconds, phase):
        """Waits on a screen between two maps, the page counting down. -> False if the map was skipped meanwhile."""
        until = time.time() + max(0.0, seconds)
        self.now["phase"], self.now["phase_until"] = phase, until
        while time.time() < until:
            if self.skip.is_set():
                return False
            time.sleep(0.05)
        self.now.pop("phase_until", None)
        return not self.skip.is_set()

    def walk_to(self, g, item):
        """The way a person goes from one map to the next: a while on the results of the last one, then song select
        with this map chosen (the carousel scrolls to it), a while there, and only then the play. -> False if the map
        was skipped on the way."""
        from testmode.bridge import md5_of
        if self.last_end is not None:
            if not self.pause_for(self.flow["results_s"] - (time.time() - self.last_end), "results"):
                return False
        md5 = md5_of(item["path"])
        r = g.clock.call(cmd="select", md5=md5, timeout=30) or {}
        if not r.get("ok") and "no beatmap" in str(r.get("error")):
            self.now["phase"] = "importing the map"
            if item.get("osz") and os.path.exists(item["osz"]):
                self.say(f"importing {os.path.basename(item['osz'])}: {g.clock.import_files(item['osz'])}")
                self.imported.add(item["osz"])
            else:
                self.say(f"importing {os.path.basename(item['path'])}: {g.clock.import_osu(item['path'])}")
            r = g.clock.call(cmd="select", md5=md5, timeout=30) or {}
        if not r.get("ok"):
            self.say(f"song select failed: {r.get('error')} (starting the map directly)")
            return not self.skip.is_set()
        return self.pause_for(self.flow["select_s"], "song select")

    def set_flow(self, b):
        for k in ("results_s", "select_s"):
            if k in b:
                self.flow[k] = max(0.0, min(60.0, float(b[k])))
        save_json(FLOW, self.flow)
        return dict(self.flow)

    def row_of(self, item):
        return dict(no=len(self.results) + 1, id=item["id"], time=time.strftime("%Y-%m-%d %H:%M:%S"), path=item["path"],
                    title=item["title"], group=item.get("group"), stars=item.get("stars"), model=item["model"],
                    model_label=item["model_label"], mods=item["mods"])

    def play(self, item):
        import vision.student as S
        row = self.row_of(item)
        self.state = "loading"
        if self.game is None:
            self.now["phase"] = "loading the model"
            self.say(f"loading the student {item['model_label']}")
            self.game = Game(item["model"], os.path.join(DIR, "plays"), skin=self.skin, say=self.say, **PLAYER)
            self.game.player.obs_view = self.view
            self.game.stop = self.skip.is_set
        elif os.path.normpath(self.game.player.ckpt) != os.path.normpath(item["model"]):
            self.now["phase"] = "changing the model"
            self.say(f"changing the model: {item['model_label']}")
            self.game.player.load(item["model"])
        g = self.game
        self.now["phase"] = "connecting to the game"
        if g.clock is None or not g.clock.connected:
            full_game_volume()  # the game may start now: at full game volume (the slider sets the mixer)
        g.connect()
        self.apply_sound()
        try:  # the capture from now on, not only from the play: the page's game video shows results and song select too
            g.player.attach(g.pid)
        except Exception as e:  # noqa: BLE001 - Game.play attaches again
            self.say(f"cannot capture the game window yet: {e}")
        problem = g.problem()
        if problem:
            self.paused = True
            with self.lock:  # back to the front of the queue, to be played once that is fixed
                self.queue.insert(0, item)
                self.save_queue()
            self.say(f"not played: {problem} (paused, the map is back at the front of the queue)")
            return None
        if item.get("osz") and os.path.exists(item["osz"]) and item["osz"] not in self.imported:
            # the set with its music, once a run (lazer keeps one copy of a set however often it is imported)
            self.now["phase"] = "importing the map"
            self.say(f"importing {os.path.basename(item['osz'])}: {g.clock.import_files(item['osz'])}")
            self.imported.add(item["osz"])
        if not self.walk_to(g, item):
            row.update(accuracy=None, error="skipped", skipped=True)
            self.last_end = None
            return row
        try:
            sc = S.scene(item["path"])
            self.now["length_ms"] = float(sc.end.max())
        except Exception:  # noqa: BLE001
            self.now["length_ms"] = None
        self.now["phase"] = "playing"
        self.state = "playing"
        r = g.play(item["path"], item["mods"])
        # a play to its end leaves the game on its results screen: the next map waits there first
        self.last_end = time.time() if r.get("accuracy") is not None else None
        g.housekeeping(r)
        row.update({k: r.get(k) for k in ("accuracy", "statistics", "error", "skipped", "capture_fps", "step_hz",
                                           "frame_age_ms", "clicks", "lazer", "out", "game_mb")})
        if r.get("lazer") and os.path.exists(r["lazer"]):
            try:
                row["numbers"] = play_numbers(r["lazer"], item["path"])
            except Exception as e:  # noqa: BLE001
                row["numbers_error"] = f"{type(e).__name__}: {e}"
        if item["mods"] == ["NF"]:
            row["teacher"] = self.teacher.get(item["path"])
        return row

    # ------------------------------------------------------------- for the page
    def snapshot(self):
        with self.lock:
            now = dict(self.now) if self.now else None
            queue = [dict(q) for q in self.queue]
            log = self.log[-60:]
        g = self.game
        if now is not None and g is not None and g.clock is not None and now.get("phase") == "playing":
            now["live"] = (self.live_now() or {}).get("live")
            if g.clock.samples:
                now["game_ms"] = float(g.clock.samples[-1][1])
        if now is not None:
            now["rate"] = next((RATE[m] for m in now["mods"] if m in RATE), 1.0)
            if now.get("phase_until"):
                now["phase_left"] = max(0.0, now["phase_until"] - time.time())
            if now["mods"] == ["NF"]:
                now["teacher"] = self.teacher.get(now["path"])
        last = None
        if self.results:
            r = self.results[-1]
            last = {k: r.get(k) for k in ("no", "title", "model_label", "mods", "accuracy", "error", "skipped", "stars")}
            last["teacher"] = self.teacher.get(r["path"]) if r.get("mods") == ["NF"] else None
            last["miss"] = (r.get("numbers") or {}).get("miss")
        cap = g.player.cap if g is not None else None
        for q in queue:
            if q["mods"] == ["NF"]:
                q["teacher"] = self.teacher.get(q["path"])
        return dict(state=self.state, paused=self.paused, now=now, queue=queue, log=log,
                    model=g.player.ckpt.replace("\\", "/") if g else None,
                    results=len(self.results), teacher_pending=len(self.teacher.pending), last=last,
                    video=bool(cap is not None and cap.is_alive()))

    def live_now(self):
        """The play's numbers as of its last judgement ({id, live, game_ms}), or None between plays."""
        now, g = self.now, self.game
        if now is None or now.get("phase") != "playing" or g is None or g.clock is None:
            return None
        clock = g.clock
        js = list(clock.judgements)
        key = (now["id"], now.get("started"), len(js))
        if self._live_key != key:
            self._live_key, self._live = key, live_stats(js)
        return dict(id=now["id"], live=self._live, game_ms=float(clock.samples[-1][1]) if clock.samples else None)

    def live_stream(self, handler):
        """Server-sent events: the play's numbers the moment each judgement comes in (checked every 5 ms)."""
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Cache-Control", "no-store")
        handler.end_headers()
        last, beat = None, time.time()
        try:
            while True:
                snap = self.live_now()
                key = (snap["id"], snap["live"].get("judged")) if snap else None
                if key != last:
                    last = key
                    handler.wfile.write(b"data: " + json.dumps(snap).encode() + b"\n\n")
                    handler.wfile.flush()
                    beat = time.time()
                elif time.time() - beat > 5:
                    handler.wfile.write(b": ping\n\n")  # keeps the connection (and finds a closed page)
                    handler.wfile.flush()
                    beat = time.time()
                time.sleep(0.005)
        except (OSError, ValueError):
            pass  # the page went away

    def result_rows(self):
        out = []
        for r in self.results:
            r = dict(r)
            if r.get("teacher") is None and r.get("mods") == ["NF"] and r.get("accuracy") is not None:
                r["teacher"] = self.teacher.get(r["path"])  # worked out after the play
            out.append(r)
        return out

    def play_detail(self, no):
        r = next((x for x in self.results if x.get("no") == no), None)
        if r is None or not r.get("lazer") or not os.path.exists(r["lazer"]):
            return None
        d = json.load(open(r["lazer"], encoding="utf-8"))
        cols = d.get("judgement_cols")
        js = []
        for j in d["judgements"]:
            j = dict(zip(cols, j))
            if j["kind"] in ("HitCircle", "SliderHeadCircle", "SliderTailCircle", "SliderTick", "SliderRepeat", "Spinner"):
                js.append([round(j["start"]), j["kind"], j["result"], round(j["offset"], 1) if j.get("offset") is not None else None])
        return dict(row=r, judgements=js)


# ----------------------------------------------------------------------------------------------- settings
def load_flow():
    f = dict(FLOW_DEFAULT)
    try:
        f.update({k: max(0.0, min(60.0, float(v))) for k, v in json.load(open(FLOW, encoding="utf-8")).items() if k in f})
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return f


def load_volume():
    try:
        return dict(level=max(0.0, min(1.0, float(json.load(open(VOLUME, encoding="utf-8"))["level"]))))
    except (OSError, KeyError, ValueError, TypeError):
        return dict(level=None)


def framework_ini():
    from testmode.bridge import DATA
    return os.path.join(DATA, "framework.ini")


def game_volume():
    """The game's own master volume (framework.ini VolumeUniversal), or None."""
    try:
        for line in open(framework_ini(), encoding="utf-8"):
            k, _, v = line.partition("=")
            if k.strip() == "VolumeUniversal":
                return float(v)
    except (OSError, ValueError):
        pass
    return None


def full_game_volume():
    """Before the game starts: its own master volume to 100%, so that the slider (the Windows mixer, 0-100% of it)
    covers the whole range. Only while the game is not running: lazer reads the file at start and writes it back when
    it closes."""
    g = game_volume()
    if g is not None and g < 1.0:
        from testmode.bridge import ini_defaults
        ini_defaults(framework_ini(), {"VolumeUniversal": "1"})


class Mixer:
    """One program's volume in the Windows volume mixer (testmode/volume.ps1, kept running: a PowerShell start takes a
    second). set / mute -> the volume after it, or None when the program has no audio session."""

    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None

    def call(self, line):
        with self.lock:
            for _ in range(2):
                if self.proc is None or self.proc.poll() is not None:
                    self.proc = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                                  os.path.join(HERE, "volume.ps1")],
                                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    if self.proc.stdout.readline().strip() != "ready":
                        self.proc = None
                        continue
                try:
                    self.proc.stdin.write(line + "\n")
                    self.proc.stdin.flush()
                    out = self.proc.stdout.readline().strip()
                except OSError:
                    self.proc = None
                    continue
                return float(out.split()[1]) if out.startswith("ok ") else None
        return None

    def set(self, pid, level):
        return self.call(f"set {int(pid)} {level:.4f}")

    def mute(self, pid, on):
        return self.call(f"mute {int(pid)} {1 if on else 0}")


# ----------------------------------------------------------------------------------------------- the page
class Video:
    """MJPEG for the page, encoded only while someone watches: the game's window, from the student's own window capture
    (no second capture), and what the student sees (its newest input frame, 4x, with its cursor and keys)."""

    def __init__(self, tester, fps=30, quality=72):
        self.tester, self.fps, self.quality = tester, fps, quality
        self.streams = {"game": [threading.Condition(), None, 0, 0], "view": [threading.Condition(), None, 0, 0]}
        threading.Thread(target=self.run, daemon=True).start()

    def put(self, name, img):
        import cv2
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok:
            s = self.streams[name]
            with s[0]:
                s[1], s[2] = buf.tobytes(), s[2] + 1
                s[0].notify_all()

    def run(self):
        import cv2
        last_game = last_view = None
        while True:
            time.sleep(1 / self.fps)
            g = self.tester.game
            if g is None:
                continue
            cap, player = g.player.cap, g.player
            if self.streams["game"][3] and cap is not None and cap.is_alive():
                cap.want_color = True
                col = cap.color
                if col is not None and col is not last_game:
                    last_game = col
                    self.put("game", col[1])
            if self.streams["view"][3]:
                player.want_view = True
                v = player.view
                if v is not None and v is not last_view:
                    last_view = v
                    frame, cur, held, fire = v
                    img = cv2.cvtColor(cv2.resize(frame, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
                    for k, on in enumerate(held):
                        cv2.putText(img, f"K{k + 1}", (8 + 40 * k, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                    (80, 220, 80) if on else (70, 70, 70), 2)
                    if fire:
                        from vision.render import PX, X0, Y0
                        c = (int((cur[0] - X0) * PX * 4), int((cur[1] - Y0) * PX * 4))
                        cv2.circle(img, c, 18, (80, 80, 255), 2)
                    self.put("view", img)

    def stream(self, name, handler):
        s = self.streams[name]
        handler.send_response(200)
        handler.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        handler.send_header("Cache-Control", "no-store")
        handler.end_headers()
        s[3] += 1
        seen = -1
        try:
            while True:
                with s[0]:
                    s[0].wait_for(lambda: s[2] != seen, timeout=2.0)
                    jpg, seq = s[1], s[2]
                if jpg is None or seq == seen:
                    continue
                seen = seq
                handler.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode()
                                    + b"\r\n\r\n" + jpg + b"\r\n")
        except (OSError, ValueError):
            pass  # the page went away
        finally:
            s[3] -= 1


def serve(tester, host, port, token):
    video = Video(tester)
    local = host in ("127.0.0.1", "localhost", "::1")
    page = os.path.join(HERE, "page.html")

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, code, data, ctype="application/json; charset=utf-8", extra=()):
            body = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def allowed(self, query):
            if local:
                return True, ()
            if query.get("token", [""])[0] == token:
                return True, (("Set-Cookie", f"osu_rl_test={token}; HttpOnly; SameSite=Strict; Path=/"),)
            c = http.cookies.SimpleCookie(self.headers.get("Cookie", ""))
            if self.headers.get("Authorization") == f"Bearer {token}" or ("osu_rl_test" in c and c["osu_rl_test"].value == token):
                return True, ()
            return False, ()

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            ok, extra = self.allowed(urllib.parse.parse_qs(u.query))
            if not ok:
                return self.reply(401, b"open this page once with ?token=<OSU_RL_TESTMODE_TOKEN>", "text/plain; charset=utf-8")
            if u.path in ("/", "/index.html"):
                return self.reply(200, open(page, "rb").read(), "text/html; charset=utf-8", extra)
            if u.path == "/api/state":
                return self.reply(200, tester.snapshot())
            if u.path == "/video.mjpg":
                return video.stream("game", self)
            if u.path == "/view.mjpg":
                return video.stream("view", self)
            if u.path == "/api/live":
                return tester.live_stream(self)
            if u.path == "/api/library":
                return self.reply(200, dict(maps=tester.lib, mods=MODS))
            if u.path == "/api/volume":
                return self.reply(200, tester.volume_state())
            if u.path == "/api/flow":
                return self.reply(200, tester.flow)
            if u.path == "/api/models":
                return self.reply(200, dict(models=models()))
            if u.path == "/api/results":
                return self.reply(200, dict(results=tester.result_rows()))
            m = re.match(r"^/api/play/(\d+)$", u.path)
            if m:
                d = tester.play_detail(int(m.group(1)))
                return self.reply(200 if d else 404, d or {"error": "no game record for this play"})
            self.reply(404, {"error": "not found"})

        def do_POST(self):
            u = urllib.parse.urlparse(self.path)
            ok, _ = self.allowed(urllib.parse.parse_qs(u.query))
            if not ok:
                return self.reply(401, {"error": "unauthorized"})
            if self.headers.get("Origin") and urllib.parse.urlparse(self.headers["Origin"]).netloc != self.headers.get("Host"):
                return self.reply(403, {"error": "cross-site"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                b = json.loads(self.rfile.read(n) or b"{}") if n else {}
            except ValueError:
                return self.reply(400, {"error": "bad request"})
            try:
                p = u.path
                if p == "/api/queue":
                    if b.get("set_id"):
                        items = tester.add_beatmaps(b["set_id"], b.get("beatmaps") or [], b.get("model"), b.get("mods"), b.get("repeat", 1))
                    else:
                        items = tester.add(b.get("paths") or [], b.get("model"), b.get("mods"), b.get("repeat", 1), bool(b.get("front")))
                    return self.reply(200, dict(added=len(items)))
                if p == "/api/volume":
                    return self.reply(200, tester.set_volume(b.get("level", 0.5)))
                if p == "/api/flow":
                    return self.reply(200, tester.set_flow(b))
                if p == "/api/restart_game":
                    return self.reply(200, tester.restart_game())
                if p == "/api/set":
                    return self.reply(200, tester.find_set(str(b.get("q") or "")))
                if p == "/api/remove":
                    return self.reply(200, dict(ok=tester.remove(int(b["id"]))))
                if p == "/api/move":
                    return self.reply(200, dict(ok=tester.move(int(b["id"]), b.get("step", -1))))
                if p == "/api/clear":
                    return self.reply(200, dict(cleared=tester.clear()))
                if p == "/api/skip":
                    return self.reply(200, dict(skipped=tester.skip_now()))
                if p == "/api/pause":
                    tester.set_paused(b.get("paused", True))
                    return self.reply(200, dict(paused=tester.paused))
            except Exception as e:  # noqa: BLE001 - one bad request never stops the tester
                return self.reply(400, {"error": str(e) or type(e).__name__})
            self.reply(404, {"error": "not found"})

    class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    server = Server((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--port", type=int, default=8780)
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0: from other devices (needs OSU_RL_TESTMODE_TOKEN)")
    p.add_argument("--skin", help="an .osk the game plays with (imported once); default: the student's skin "
                                  "(testmode/skin.py, built on start); 'current': whatever skin the game has")
    p.add_argument("--mute", action="store_true", help="leave the game's sound as it is in the Windows mixer")
    p.add_argument("--obs-view", type=int, default=8770, metavar="PORT",
                   help="the student's view for OBS at http://127.0.0.1:PORT/ (testmode/obs_view.py); 0: off")
    p.add_argument("--obs-view-style", choices=["neuro", "input"], default="neuro",
                   help="neuro: the map drawn plain from the game state; input: the frames the model got")
    a = p.parse_args()
    token = ""
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        token = os.environ.get("OSU_RL_TESTMODE_TOKEN", "")
        if len(token) < 16:
            raise SystemExit("--host other than 127.0.0.1 needs OSU_RL_TESTMODE_TOKEN (16+ characters)")
    if a.skin is None:  # the student's own skin, drawn like its training frames
        from testmode.skin import build
        a.skin = build()
    elif a.skin == "current":
        a.skin = None
    elif not os.path.exists(a.skin):
        raise SystemExit(f"no skin at {a.skin}")
    os.makedirs(DIR, exist_ok=True)
    view = None
    if a.obs_view:  # up from the start, so an OBS source finds its page before the first map
        from testmode.obs_view import View
        view = View(a.obs_view, style=a.obs_view_style)
    tester = Tester(skin=a.skin, sound=not a.mute, view=view)
    if tester.volume.get("level") is None:  # the first run: as loud as the game was
        tester.volume["level"] = game_volume() if game_volume() is not None else 0.3
        save_json(VOLUME, tester.volume)
    serve(tester, a.host, a.port, token)
    print(f"test mode on http://{'127.0.0.1' if a.host == '0.0.0.0' else a.host}:{a.port}/ "
          f"({len(tester.lib)} maps, {len(models())} models, {len(tester.queue)} waiting, {len(tester.results)} plays so far)"
          + (f"; the student's view for OBS on {view.url}" if view else ""), flush=True)
    try:
        tester.run()
    except KeyboardInterrupt:
        print("stopped", flush=True)
    finally:
        if tester.game is not None:
            tester.game.player.close()
        os._exit(0)  # the teacher's process pool and the capture threads

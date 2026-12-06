"""Adds ranked osu!standard charts in a star range to maps/hf/ (the same index and splits as get_hf_maps.py), for tiers
the HF shards barely cover (2026-12-01: 14 sets at 8-9 stars there, 300+ ranked).

    python -m tools.get_mirror_maps --min-stars 8 --max-stars 9

Finds them with the beatmap mirror's search (catboy.best) and takes each chart's .osu text from
osu.ppy.sh/osu/<id> (no audio, no login). Filters: ranked/approved, AR <= max, CS >= 3, drain
<= max. Sets already in the index or sharing a set with maps/test/ are skipped; the split is get_hf_maps.split_of,
by beatmapset, so a gate split (val/test) never shares a song's set with train.
"""
import argparse
import csv
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request

from tools.get_hf_maps import OUT, split_of, test_set_keys

AGENT = "osu_rl/1.0"
SEARCH = "https://catboy.best/api/v2/search"
OSU = "https://osu.ppy.sh/osu/{id}"


def fetch(url, timeout=30):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=timeout).read()


def search(lo, hi):
    out = []
    for off in range(0, 5000, 100):
        q = urllib.parse.urlencode(dict(query=f"stars>{lo} stars<{hi}", mode=0, status=1, amount=100, offset=off))
        page = json.loads(fetch(f"{SEARCH}?{q}"))
        out += page
        if len(page) < 100:
            return out
        time.sleep(1)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--min-stars", type=float, required=True)
    p.add_argument("--max-stars", type=float, required=True)
    p.add_argument("--max-ar", type=float, default=10.0)
    p.add_argument("--max-len", type=float, default=300)
    p.add_argument("--dry", action="store_true", help="only count")
    a = p.parse_args()
    md5s, ids, sets = test_set_keys()
    index_path = os.path.join(OUT, "index.csv")
    have = {r["beatmapset_id"] for r in csv.DictReader(open(index_path, encoding="utf-8"))}
    want = []
    for s in search(a.min_stars, a.max_stars):
        if s["status"] not in ("ranked", "approved") or str(s["id"]) in have or s["id"] in sets:
            continue
        for d in s["beatmaps"]:
            if (d["mode_int"] == 0 and a.min_stars <= d["difficulty_rating"] <= a.max_stars and d["ar"] <= a.max_ar
                    and d["cs"] >= 3 and d["hit_length"] <= a.max_len and d["id"] not in ids):
                want.append((s, d))
    print(f"{len(want)} charts in {len({s['id'] for s, _ in want})} new sets", flush=True)
    if a.dry:
        raise SystemExit
    w = csv.writer(open(index_path, "a", newline="", encoding="utf-8"))
    kept = failed = 0
    for s, d in want:
        split = split_of(s["id"])
        path = os.path.join(OUT, split, f"{d['id']}.osu")
        try:
            data = fetch(OSU.format(id=d["id"]))
        except Exception as e:
            print(f"  {d['id']}: {e}", flush=True)
            failed += 1
            continue
        text = data.decode("utf-8-sig", "ignore")
        if "[HitObjects]" not in text or hashlib.md5(data).hexdigest() in md5s:  # mode: the search's mode_int
            failed += 1
            continue
        open(path, "wb").write(data)
        w.writerow([d["id"], s["id"], split, d["cs"], d["ar"], d["accuracy"], d["difficulty_rating"], d["bpm"], d["hit_length"],
                    d.get("max_combo") or "", 1 if s["status"] == "ranked" else 2, s["artist"], s["title"], d["version"]])
        kept += 1
        time.sleep(1)  # polite to osu.ppy.sh
    print(f"kept {kept}, failed {failed}", flush=True)

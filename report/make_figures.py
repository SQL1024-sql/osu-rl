"""Figures for report/REPORT.md.

    python report/make_figures.py --extract   # read runs/ (gate plays, cycles.jsonl, pools) -> report/data.json
    python report/make_figures.py             # draw report/figures/*.png from report/data.json

runs/ is not in git, so the numbers the figures need are kept in report/data.json. The numbers from before the loop
(the teacher, the student in the simulator, the first real-game split) are copied from RESEARCH.md, as noted in "source".
"""
import argparse, glob, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data.json")
FIG = os.path.join(HERE, "figures")

# From RESEARCH.md (the sections named in each "source").
FIXED = {
    "teacher": {
        "source": "RESEARCH.md Exp 006-018; accuracy on the 26 real test maps (simulator, Exp 018: lazer room rules, 2 seeds)",
        "rows": [["Exp 006", "全部機制", 93.2], ["Exp 007", "擴大難度範圍", 97.2], ["Exp 008", "32 env（否決）", 95.6],
                 ["Exp 009", "時機獎勵", 97.8], ["Exp 010", "轉盤 shaping（否決）", 97.2], ["Exp 011", "轉盤不扣空點", 98.3],
                 ["Exp 012", "一半真實譜", 99.0], ["Exp 018", "房間規則", 98.69]],
    },
    "student_sim": {
        "source": "RESEARCH.md Exp 019-023; vision student in the simulator, 26 real test maps (seed 0; Exp 020 = 2 seeds)",
        "teacher": 98.99, "target": 96.99,
        "rows": [["Exp 019", "DAgger 基線", 76.92, "不成立"], ["Exp 020", "隨機 CS/AR、8 輪", 81.98, "成立"],
                 ["Exp 021", "輔助頭：下一個物件", 78.4, "不成立"], ["Exp 022", "畫面拉長時間跨度", 79.46, "不成立"],
                 ["Exp 023", "游標小圖", 77.99, "不成立"]],
    },
    "split": {
        "source": "RESEARCH.md Exp 032 (2026-11-18): real lazer, 6 maps 5.1-5.9 stars, 18 plays per condition",
        "rows": [["學生自己打", 81.05], ["學生瞄 + 完美按", 87.86], ["完美瞄 + 學生按", 88.13], ["兩者都完美", 100.0]],
    },
    "tier9_teacher": {  # runs/maps/tier9/pool.json is partial (two make_pool runs at once); RESEARCH.md 12-01
        "Levitator_Extreme": [99.16, 8.36], "Nasty_feat": [99.40, 8.20], "PANAGIA": [98.77, 8.64], "stresstest": [99.24, 8.91]},
    "events": {"18": "big8 + FastStep", "26": "滑條 pull 1.5", "31": "滑條 pull 1.0", "pre10": "每 500 步換錄影"},
}
TIER_STARS = {2: "4.5–5", 3: "5–5.5", 4: "5.5–6", 5: "6–6.5", 6: "6.5–7", 7: "7–7.5", 8: "7.5–8", 9: "8–9"}
FINAL = r"runs\cycle\c031\train2\best_cal.pt"


def extract():
    sys.path.insert(0, os.getcwd())
    import importlib.util
    spec = importlib.util.spec_from_file_location("cr", "analysis/cycle_report.py")
    cr = importlib.util.module_from_spec(spec); spec.loader.exec_module(cr)
    T = cr.teacher()
    cycles, all_folders, collected = [], set(), 0
    for line in open("runs/cycle/cycles.jsonl", encoding="utf-8"):
        r = json.loads(line)
        collected += r["collected"] if isinstance(r.get("collected"), int) else 0
        gf = r.get("gate_folder"); gf = [gf] if isinstance(gf, str) else (gf or [])
        if r.get("confirm_folder"): gf.append(r["confirm_folder"])
        gf = [f for f in gf if os.path.isdir(f)]
        all_folders.update(gf)
        res = r.get("confirm") or r.get("gate") or {}
        row = {"cycle": str(r["cycle"]), "end": r.get("end"), "promoted": bool(r.get("promoted")),
               "cands": [[cr.short(c), *v] for c, v in res.items()] if isinstance(res, dict) else []}
        if gf:
            acc = cr.plays(gf); old = cr.norm(r["current"])
            ms = sorted({m for k, m in acc if k == old})
            tiers = {}
            for m in ms:
                tiers.setdefault(m.split("_")[0], []).append(float(np.mean(acc[(old, m)])))
            row.update(mean=float(np.mean([x for v in tiers.values() for x in v])),
                       tiers={t: float(np.mean(v)) for t, v in sorted(tiers.items())})
        cycles.append(row)
    # the final champion over every gate it played (cycle 31 as a candidate, cycle 32 as the champion)
    fin = cr.norm(FINAL)
    late = [f for f in glob.glob("runs/ablate/2026*") if os.path.basename(f) >= "20261201-144817"]  # c032 is not in cycles.jsonl
    acc = cr.plays(sorted(late))
    final = []
    for (ck, m), xs in sorted(acc.items()):
        if ck != fin:
            continue
        t, st = T.get(m, (None, None))
        for key, (tt, ss) in FIXED["tier9_teacher"].items():
            if key in m:
                t, st = tt, ss
        final.append({"map": m, "name": re.sub(r"_\d+_?\.osu$", "", m.split("_-_")[1]).replace("_", " "), "tier": m.split("_")[0],
                      "stars": st, "acc": float(np.mean(xs)), "plays": len(xs), "teacher": t})
    loss = open("runs/ablate/20261201-144817/report.md", encoding="utf-8").read().split("\n\n")[0]
    n_gate = sum(sum(1 for _ in open(f, encoding="utf-8")) for f in glob.glob("runs/ablate/*/r*-*/*/plays.jsonl"))
    out = dict(FIXED, cycles=cycles, final=final, loss_table=loss, gate_plays=n_gate, collected=collected)
    json.dump(out, open(DATA, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"-> {DATA}: {len(cycles)} cycles, {len(final)} final maps, {n_gate} gate plays, {collected} collected")


# ---------- drawing ----------
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MUTED = "#b9b8b2"


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ("C:/Windows/Fonts/msjh.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if os.path.exists(f):
            font_manager.fontManager.addfont(f)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
            break
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                         "axes.titlesize": 13, "axes.titlelocation": "left", "font.size": 10.5,
                         "axes.axisbelow": True, "legend.frameon": False, "axes.unicode_minus": False})
    return plt


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), dpi=160, bbox_inches="tight")
    print("->", os.path.join("report", "figures", name))


def fig_teacher(plt, d):
    rows = d["teacher"]["rows"]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    x = np.arange(len(rows)); y = [r[2] for r in rows]
    rejected = ["否決" in r[1] for r in rows]
    ax.bar(x, [v - 90 for v in y], bottom=90, width=0.6, color=[MUTED if rj else SERIES[0] for rj in rejected])
    for i, v in enumerate(y):
        ax.text(i, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_xticks(x, [f"{r[0]}\n{r[1]}" for r in rows], fontsize=8.5)
    ax.set_ylim(90, 100.5); ax.set_ylabel("26 張真實譜準確率 (%)")
    ax.set_title("第一階段：讀譜面的 RL 老師（模擬器）")
    ax.grid(axis="x", visible=False)
    save(fig, "1_teacher.png"); plt.close(fig)


def fig_student_sim(plt, d):
    s = d["student_sim"]; rows = s["rows"]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    x = np.arange(len(rows)); y = [r[2] for r in rows]
    ax.bar(x, y, width=0.6, color=[SERIES[0] if r[3] == "成立" else MUTED for r in rows])
    for i, r in enumerate(rows):
        ax.text(i, r[2] + 0.6, f"{r[2]:.1f}", ha="center", va="bottom", fontsize=9.5)
    ax.axhline(s["teacher"], color=INK2, lw=1.5, ls="--")
    ax.text(len(rows) - 0.5, s["teacher"] + 0.3, f"老師 {s['teacher']:.2f}%", ha="right", va="bottom", color=INK2, fontsize=9)
    ax.axhline(s["target"], color=SERIES[1], lw=1.5, ls=":")
    ax.text(len(rows) - 0.5, s["target"] - 0.8, f"預先登記標準 {s['target']:.2f}%", ha="right", va="top", color=INK2, fontsize=9)
    ax.set_xticks(x, [f"{r[0]}\n{r[1]}" for r in rows], fontsize=8.5)
    ax.set_ylim(60, 102.5); ax.set_ylabel("26 張真實譜準確率 (%)")
    ax.set_title("第二階段：只看畫面的學生（模擬器）")
    ax.grid(axis="x", visible=False)
    save(fig, "2_student_sim.png"); plt.close(fig)


def fig_split(plt, d):
    rows = d["split"]["rows"]
    fig, ax = plt.subplots(figsize=(8.6, 2.9))
    y = np.arange(len(rows))[::-1]
    cols = [SERIES[1], SERIES[0], SERIES[0], MUTED]
    ax.barh(y, [r[1] - 75 for r in rows], left=75, height=0.55, color=cols)
    for yi, r in zip(y, rows):
        ax.text(r[1] + 0.3, yi, f"{r[1]:.2f}%", va="center", fontsize=9.5)
    ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(75, 103)
    ax.set_xlabel("真實遊戲準確率 (%)，6 首 5.1–5.9★")
    ax.set_title("真實遊戲的第一次拆解（Exp 032）：瞄準和按鍵各輸約 7 分")
    ax.grid(axis="y", visible=False)
    save(fig, "3_split.png"); plt.close(fig)


def fig_loop(plt, d):
    cyc = [c for c in d["cycles"] if "mean" in c]
    labels = [c["cycle"] for c in cyc]; x = np.arange(len(cyc))
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    tiers = sorted({t for c in cyc for t in c["tiers"]}, key=lambda t: int(t[4:]))
    for t in tiers:
        n = int(t[4:]); col = SERIES[(n - 2) % 8]
        ys = [c["tiers"].get(t, np.nan) for c in cyc]
        ax.plot(x, ys, color=col, lw=2, marker="o", ms=4.5, label=f"第 {n} 級 {TIER_STARS[n]}★")
    ax.plot(x, [c["mean"] for c in cyc], color=INK, lw=2.4, label="考試平均")
    for i, c in enumerate(cyc):
        if c["promoted"]:
            ax.axvline(i, color=SERIES[2], lw=1, alpha=0.35, zorder=0)
    for j, (k, txt) in enumerate(sorted(d["events"].items(), key=lambda kv: labels.index(kv[0]) if kv[0] in labels else 0)):
        if k in labels:
            i = labels.index(k)
            right = i > len(cyc) - 4
            ax.text(i + (-0.15 if right else 0.15), 85.5 + 1.0 * (j % 2), txt, fontsize=8.8, color=INK2,
                    ha="right" if right else "left")
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylim(85, 100.3); ax.set_ylabel("冠軍在考試歌的準確率 (%)")
    ax.set_xlabel("迴圈輪數（綠線 = 晉升；考試歌隨著升級換成更難的）")
    ax.set_title("第三階段：真實遊戲的自動訓練迴圈（11-18 → 12-01）")
    ax.legend(ncol=4, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.grid(axis="x", visible=False)
    save(fig, "4_loop.png"); plt.close(fig)


def fig_gate(plt, d):
    cyc = [c for c in d["cycles"] if c["cands"]]
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    labels = []
    for i, c in enumerate(cyc):
        best = max(c["cands"], key=lambda v: v[1])
        col = SERIES[2] if c["promoted"] else (SERIES[0] if best[1] > 0 else MUTED)
        ax.errorbar(i, best[1], yerr=2 * best[2], fmt="o", color=col, ms=6, capsize=3, lw=1.5)
        labels.append(c["cycle"])
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(len(cyc)), labels, fontsize=8.5)
    ax.set_ylabel("最好候選比冠軍多（分）"); ax.set_xlabel("迴圈輪數")
    ax.set_title("每輪考試：最好的候選比冠軍多幾分（誤差棒 = ±2 SE，綠 = 晉升）")
    ax.grid(axis="x", visible=False)
    save(fig, "5_gate.png"); plt.close(fig)


def fig_final(plt, d):
    rows = sorted([r for r in d["final"] if r["teacher"]], key=lambda r: -r["stars"])
    fig, ax = plt.subplots(figsize=(9, 5.6))
    y = np.arange(len(rows))
    for yi, r in zip(y, rows):
        ax.plot([r["teacher"], r["acc"]], [yi, yi], color=GRID, lw=3, zorder=1, solid_capstyle="round")
    ax.scatter([r["teacher"] for r in rows], y, s=70, color=MUTED, zorder=2, label="老師（模擬器，讀譜面）",
               edgecolors=SURF, linewidths=2)
    ax.scatter([r["acc"] for r in rows], y, s=70, color=SERIES[0], zorder=3, label="模型（真實遊戲，只看畫面）",
               edgecolors=SURF, linewidths=2)
    for yi, r in zip(y, rows):
        ax.text(max(r["acc"], r["teacher"]) + 0.12, yi, f"{r['acc']:.2f}%（{r['plays']} 局）", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, [f"{r['name'][:30]}  {r['stars']:.2f}★" for r in rows], fontsize=8.8)
    ax.set_xlim(95, 101.2); ax.set_xlabel("準確率 (%)")
    ax.set_title(f"最終模型 vs 老師：{len(rows)} 首考試歌（6.5–8.9★，從沒訓練過）")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", visible=False)
    save(fig, "6_final.png"); plt.close(fig)


def draw():
    d = json.load(open(DATA, encoding="utf-8"))
    plt = style()
    for f in (fig_teacher, fig_student_sim, fig_split, fig_loop, fig_gate, fig_final):
        f(plt, d)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--extract", action="store_true")
    a = p.parse_args()
    extract() if a.extract else draw()

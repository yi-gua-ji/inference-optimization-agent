"""Generate a compact G-02 figure from real 180-run results.

Reads experiments/figures/g02_data.json (extracted from
agent-runs/g02-real/G02_RESULTS.json) and writes
experiments/figures/g02_results.png (~912 x 348 px, <60 KB).

Panel A: four arms, pass rate (45 cells) and Pass@3 / Pass^3 (15 tasks)
with exact counts on every bar.
Panel B: paired vs base mean raw-score delta with task-clustered
bootstrap CI95 error bars and a vertical zero line.

All numbers are descriptive; no significance or causal claim is made.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "g02_data.json").read_text(encoding="utf-8"))
OUT = HERE / "g02_results.png"

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})

BLUE, GREEN, ORANGE, GREY = "#2563eb", "#16a34a", "#f59e0b", "#64748b"
ARMS = ["base", "memory_only", "skills_only", "full"]
LABELS = ["base", "memory_only", "skills_only", "full"]

fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), dpi=120)

# Panel A: arm outcomes with exact counts
ax = axes[0]
x = np.arange(len(ARMS))
w = 0.24
step = 0.27
series = [
    ("Pass rate (45 cells)", "pass_rate_pct", "passed", "cells", BLUE, 1.2),
    ("Pass@3 (15 tasks)", "pass_at_3_pct", "pass_at_3_count", "tasks", GREEN, 4.0),
    ("Pass³ (15 tasks)", "pass_3_pct", "pass_3_count", "tasks", ORANGE, 1.2),
]
for i, (label, pct_key, cnt_key, den_key, color, offset) in enumerate(series):
    vals, counts = [], []
    for arm in ARMS:
        a = DATA["arms"][arm]
        pct = a["pass_rate_pct"] if pct_key == "pass_rate_pct" else 100 * a[pct_key[:-4]]
        vals.append(pct)
        counts.append(f"{a[cnt_key]}/{a[den_key]}")
    bars = ax.bar(x + (i - 1) * step, vals, w, label=label, color=color)
    for bar, val, cnt in zip(bars, vals, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, val + offset, cnt,
                ha="center", va="bottom", fontsize=5.8)
ax.set_xticks(x)
ax.set_xticklabels(LABELS, fontsize=7.5)
ax.set_ylabel("Percent (%)", fontsize=8)
ax.set_ylim(0, 105)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_title("(A) Four arms: pass rate, Pass@3, Pass³", pad=24)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3,
          frameon=False, fontsize=6.3, handlelength=1.0, columnspacing=0.8)

# Panel B: paired raw-score delta with clustered bootstrap CI95
ax = axes[1]
pairs = ["memory_only", "skills_only", "full"]
means = [DATA["pairs_vs_base"][p]["score_delta_mean"] for p in pairs]
lo = [DATA["pairs_vs_base"][p]["ci95_mean"][0] for p in pairs]
hi = [DATA["pairs_vs_base"][p]["ci95_mean"][1] for p in pairs]
xerr = [np.array(means) - np.array(lo), np.array(hi) - np.array(means)]
colors = [BLUE, ORANGE, GREEN]
y = np.arange(len(pairs))[::-1]
ax.axvline(0, color=GREY, linewidth=0.9, linestyle="--", zorder=1)
ax.errorbar(means, y, xerr=xerr, fmt="o", linestyle="none", capsize=3,
            elinewidth=1.2, markersize=4.2, ecolor=GREY, zorder=3)
# recolor markers while keeping grey CI bars
for yy, m, color in zip(y, means, colors):
    ax.plot(m, yy, "o", color=color, markersize=4.8, zorder=4)
for p, yy, m, upper in zip(pairs, y, means, hi):
    d = DATA["pairs_vs_base"][p]
    ax.text(upper + 0.6, yy, f"{m:+.2f} ({d['gained_cells']}+/{d['lost_cells']}-)",
            ha="left", va="center", fontsize=6.4)
ax.set_yticks(y)
ax.set_yticklabels(pairs, fontsize=7.5)
ax.set_xlim(-8.5, 20.5)
ax.set_xticks([-8, -4, 0, 4, 8, 12, 16, 20])
ax.set_xlabel("Paired Δ raw score vs base (points)", fontsize=8)
ax.grid(axis="y", visible=False)
ax.set_title("(B) Paired vs base: Δ raw score (CI95)", pad=24)

plt.tight_layout(pad=0.8, rect=(0, 0.08, 1, 1))
fig.text(0.99, 0.015,
         "CI95: task-clustered bootstrap (15 clusters; 4,000 resamples), descriptive only",
         ha="right", va="bottom", fontsize=6.0, color=GREY)
fig.savefig(OUT, dpi=120)
print("WROTE", OUT, OUT.stat().st_size, "bytes")

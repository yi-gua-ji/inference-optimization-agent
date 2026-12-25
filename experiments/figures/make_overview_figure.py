"""Generate a compact overview figure from real archived experiment data.

Reads experiments/figures/overview_data.json (extracted from chunge artifacts)
and writes experiments/figures/project_overview.png (~7.6 x 2.9 in, <100 KB).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "overview_data.json").read_text(encoding="utf-8"))
OUT = HERE / "project_overview.png"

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

fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), dpi=120)
BLUE, GREEN, ORANGE, RED, GREY = "#2563eb", "#16a34a", "#f59e0b", "#dc2626", "#64748b"

# Left: D1 local gain with registered noise bands
ax = axes[0]
l3 = DATA["l3_local"]
colors = [GREEN if s == "S7-D" else (ORANGE if s == "S8-M" else BLUE)
          for s in l3["scenarios"]]
bars = ax.bar(l3["scenarios"], l3["improvement_pct"], color=colors, width=0.62)
ax.axhline(l3["noise_bands"]["S7-D"], color=GREEN, linestyle=":", linewidth=1,
           label="S7-D band 4.27%")
ax.axhline(l3["noise_bands"]["S8-M"], color=ORANGE, linestyle=":", linewidth=1,
           label="S8-M band 3.18%")
for bar, val in zip(bars, l3["improvement_pct"]):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.15, f"{val:+.1f}",
            ha="center", va="bottom", fontsize=7)
ax.set_title("D1 local gain (L3, 3 AB/BA pairs)")
ax.set_ylabel("Median improvement (%)")
ax.set_ylim(-1.5, 7.6)
ax.legend(loc="upper left", frameon=False, fontsize=7)

# Right: D1 E2E per-load tradeoff
ax = axes[1]
l4 = DATA["l4_e2e"]
x = np.arange(len(l4["loads"]))
w = 0.26
for i, (key, label, color) in enumerate((
        ("output_throughput", "Output throughput", BLUE),
        ("p50_ttft_ms", "p50 TTFT", GREEN),
        ("p99_ttft_ms", "p99 TTFT", ORANGE))):
    bars = ax.bar(x + (i - 1) * w, l4[key], w, label=label, color=color)
    for bar, val in zip(bars, l4[key]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                val + (0.08 if val >= 0 else -0.12), f"{val:+.1f}",
                ha="center", va="bottom" if val >= 0 else "top", fontsize=6.5)
ax.axhline(0, color=GREY, linewidth=0.7)
ax.axhline(-l4["soft_tolerance_pct"], color=RED, linestyle="--", linewidth=1,
           label="-1% soft tol.")
ax.axhline(l4["hard_tolerance_pct"], color=RED, linestyle=":", linewidth=1,
           label="+5% min gain")
ax.set_xticks(x)
ax.set_xticklabels(["128x1", "128x2", "512x1", "512x2"])
ax.set_title("D1 E2E (24 arms) - SOFT_REGRESSION", fontsize=9)
ax.set_ylim(-2.3, 4.5)
ax.legend(loc="upper right", frameon=False, fontsize=6.5, ncol=1)

plt.tight_layout(pad=0.8)
fig.savefig(OUT, dpi=120)
print("WROTE", OUT, OUT.stat().st_size, "bytes")

"""Generate the project overview figure from real archived experiment data.

Reads experiments/figures/overview_data.json (extracted from chunge artifacts)
and writes experiments/figures/project_overview.png. stdlib + matplotlib only.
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
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})

fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)
BLUE, GREEN, ORANGE, RED, GREY = "#2563eb", "#16a34a", "#f59e0b", "#dc2626", "#64748b"

# --- A: detector sensitivity ---
ax = axes[0, 0]
cal = DATA["serial_calibration"]
colors = [RED if v == "REGRESSION" else BLUE for v in cal["verdicts"]]
bars = ax.bar(cal["labels"], cal["medians"], color=colors, width=0.58)
ax.axhline(-cal["tolerance_pct"], color=RED, linestyle="--", linewidth=1.2,
           label=f"regression tolerance -{cal['tolerance_pct']}%")
ax.axhline(0, color=GREY, linewidth=0.8)
for bar, val in zip(bars, cal["medians"]):
    ax.text(bar.get_x() + bar.get_width() / 2, val - 0.6, f"{val:+.2f}%",
            ha="center", va="top", fontsize=9, fontweight="bold")
ax.set_title("A. Detector sensitivity: CPU serial fault injection (S4, 10 pairs)")
ax.set_ylabel("Median improvement (%)")
ax.set_ylim(-19, 2)
ax.legend(loc="lower left", frameon=False, fontsize=9)

# --- B: D1 local microbenchmark gain ---
ax = axes[0, 1]
l3 = DATA["l3_local"]
colors = [GREEN if s == "S7-D" else (ORANGE if s == "S8-M" else BLUE)
          for s in l3["scenarios"]]
bars = ax.bar(l3["scenarios"], l3["improvement_pct"], color=colors, width=0.62)
ax.axhline(l3["noise_bands"]["S7-D"], color=GREEN, linestyle=":", linewidth=1.2,
           label="S7-D noise band 4.27%")
ax.axhline(l3["noise_bands"]["S8-M"], color=ORANGE, linestyle=":", linewidth=1.2,
           label="S8-M noise band 3.18%")
for bar, val in zip(bars, l3["improvement_pct"]):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.16, f"{val:+.2f}",
            ha="center", va="bottom", fontsize=8.5)
ax.set_title("B. D1 local gain: L3 scheduler microbenchmark (3 AB/BA pairs)")
ax.set_ylabel("Median improvement (%)")
ax.set_ylim(-1.5, 7.5)
ax.legend(loc="upper left", frameon=False, fontsize=9)

# --- C: D1 end-to-end per-load ---
ax = axes[1, 0]
l4 = DATA["l4_e2e"]
x = np.arange(len(l4["loads"]))
w = 0.26
series = [("output_throughput", "Output throughput", BLUE),
          ("p50_ttft_ms", "p50 TTFT", GREEN),
          ("p99_ttft_ms", "p99 TTFT", ORANGE)]
for i, (key, label, color) in enumerate(series):
    vals = l4[key]
    bars = ax.bar(x + (i - 1) * w, vals, w, label=label, color=color)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                val + (0.08 if val >= 0 else -0.14), f"{val:+.2f}",
                ha="center", va="bottom" if val >= 0 else "top", fontsize=7.5)
ax.axhline(0, color=GREY, linewidth=0.8)
ax.axhline(-l4["soft_tolerance_pct"], color=RED, linestyle="--", linewidth=1.1,
           label="-1% soft tolerance")
ax.axhline(l4["hard_tolerance_pct"], color=RED, linestyle=":", linewidth=1.1,
           label="+5% min E2E gain")
ax.set_xticks(x)
ax.set_xticklabels(l4["loads"])
ax.set_title("C. D1 end-to-end: 4 loads x 3 pairs (24 identity-bound arms)")
ax.set_ylabel("Signed per-pair median improvement (%)")
ax.set_ylim(-2.4, 4.5)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False,
          fontsize=7.8, ncol=3)
ax.text(0.01, 0.03, "Engine verdict: PERFORMANCE_TRADEOFF / SOFT_REGRESSION",
        transform=ax.transAxes, fontsize=8.5, color=RED, fontweight="bold")

# --- D: S7-D / S8-M confirmation A/A vs A/B ---
ax = axes[1, 1]
conf = DATA["s7_s8_confirm"]
sc_list = ["S7-D", "S8-M"]
for i, sc in enumerate(sc_list):
    c = conf[sc]
    aa_lo, aa_hi = c["aa_ci"]
    ab_lo, ab_hi = c["ab_ci"]
    ax.errorbar(i - 0.16, c["aa_median"],
                yerr=[[c["aa_median"] - aa_lo], [aa_hi - c["aa_median"]]],
                fmt="o", color=GREY, capsize=5, markersize=8, label="A/A (10 pairs)" if i == 0 else None)
    ax.errorbar(i + 0.16, c["ab_median"],
                yerr=[[c["ab_median"] - ab_lo], [ab_hi - c["ab_median"]]],
                fmt="o", color=GREEN, capsize=5, markersize=8, label="D1 A/B (10 pairs)" if i == 0 else None)
    ax.axhline(c["noise_band"], color=ORANGE, linestyle="--", linewidth=1.0,
               label=f"noise band {sc} ({c['noise_band']:.2f}%)")
    ax.text(i + 0.28, c["ab_median"] + 0.15, f"{c['ab_median']:+.2f}% (10/10)",
            ha="left", fontsize=8.5, fontweight="bold", color=GREEN)
    ax.text(i - 0.16, c["aa_median"] + 0.35, f"{c['aa_median']:+.2f}%",
            ha="center", fontsize=8.5, color=GREY)
ax.set_xticks(range(2))
ax.set_xticklabels(sc_list)
ax.set_title("D. S7-D / S8-M confirmation: A/A vs A/B (10 pairs, 95% CI)")
ax.set_ylabel("Median improvement (%)")
ax.set_ylim(-1.2, 10.2)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False,
          fontsize=7.8, ncol=2)

fig.suptitle("Inference Optimization Agent — Verified Experimental Evidence (vLLM 0.10.2, Qwen3-8B, RTX 4090)",
             fontsize=14, fontweight="bold", y=0.995)
fig.text(0.5, 0.01,
         "All values from real chunge runs; per-pair median statistics and verdicts by unified AcceptanceEngine "
         "(policy v2-frozen-20261224). Details: experiments/phase-f/RESULTS.md",
         ha="center", fontsize=8.5, color=GREY)
plt.tight_layout(rect=[0, 0.03, 1, 0.975])
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=150)
print("WROTE", OUT, OUT.stat().st_size, "bytes")

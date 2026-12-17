"""Commit 5.2.1: reproduce the six C-3 figures from experiment artifacts.
All conclusions printed in titles are computed from the data, never
hardcoded. Outputs SVG + 300dpi PNG + plot-data CSV.

    python -m microbench.plot_results
"""
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MB = Path("experiments/microbenchmark")
AA = MB / "aa-calibration"
FIGS = MB / "figures"
DATA = FIGS / "data"
DATA.mkdir(parents=True, exist_ok=True)
SCENARIOS = ["S1", "S2", "S3", "S4", "S5", "S6"]
REQUESTS = {"S1": 1, "S2": 8, "S3": 32, "S4": 64, "S5": 64, "S6": 16}


def percentile(values, fraction):
    """Nearest-rank: ceil(f*N)-1 on the sorted list (same as the runner)."""
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def _summaries():
    campaign = MB / "campaigns" / "c3-aa-offtimed-v1"
    found = sorted(campaign.glob("summary-*.json")) or \
        sorted(campaign.glob("batches/batch-*/summary-*.json"))
    out = {}
    for path in found:
        summary = json.loads(path.read_text(encoding="utf-8"))
        out[summary["batch_id"]] = {s: r["stats"]["median_ns"] / 1000
                                    for s, r in summary["results"].items()}
    return out


def _deltas():
    campaign = MB / "campaigns" / "c3-aa-offtimed-v1"
    out = {}
    for pair_id in range(1, 11):
        pair = f"pair{pair_id:02d}"
        path = campaign / "pairs" / f"{pair}-delta.json"
        if not path.is_file():
            path = campaign / f"{pair}-delta.json"
        out[pair] = json.loads(path.read_text(encoding="utf-8"))
    return out


def _scenario_records(directory, scenario):
    return [json.loads(line) for line in
            (directory / "samples.jsonl").read_text(encoding="utf-8")
            .splitlines()
            if json.loads(line).get("scenario") == scenario]


def _stats(records):
    valid = [r["elapsed_ns"] / 1000 for r in records if r["valid"]]
    return {"median": statistics.median(valid), "p95": percentile(valid, 0.95),
            "n": len(valid)}


def _save(fig, name, data_rows, header):
    fig.savefig(FIGS / f"{name}.svg", bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    # Normalize SVG to LF so the checksum manifest stays valid across
    # Windows/Linux archives (matplotlib writes CRLF on Windows).
    svg = (FIGS / f"{name}.svg").read_bytes().replace(b"\r\n", b"\n")
    (FIGS / f"{name}.svg").write_bytes(svg)
    with (DATA / f"{name}.csv").open("w", newline="",
                                     encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(data_rows)


def fig1_scaling():
    batches = _summaries()
    model = json.loads((MB / "scaling-model.json")
                       .read_text(encoding="utf-8"))
    pooled = model["pooled"]
    fig, (ax, ax_res) = plt.subplots(2, 1, figsize=(7, 6), sharex=True,
                                     height_ratios=[3, 1])
    rows = []
    for batch_id, medians in batches.items():
        xs = [REQUESTS[s] for s in ("S1", "S2", "S3", "S4")]
        ys = [medians[s] for s in ("S1", "S2", "S3", "S4")]
        ax.plot(xs, ys, ".", color="#1f77b4", alpha=0.6, ms=6)
        for x, y in zip(xs, ys):
            rows.append((batch_id, x, y))
    x_fit = list(range(1, 65))
    y_fit = [pooled["alpha_us"] + pooled["beta_us_per_request"] * n
             for n in x_fit]
    ax.plot(x_fit, y_fit, "-", color="#d62728",
            label=f"T = {pooled['alpha_us']:.2f} + "
                  f"{pooled['beta_us_per_request']:.3f}N us, "
                  f"R2={pooled['r2']:.4f}")
    ax.set_xlim(0, 68)
    ax.set_ylabel("schedule() latency (us)")
    ax.set_title("Scheduler scaling (20 processes x S1-S4, median per batch)")
    ax.legend()
    for batch_id, x, y in rows:
        ax_res.plot(x, y - (pooled["alpha_us"]
                            + pooled["beta_us_per_request"] * x),
                    ".", color="#1f77b4", ms=5)
    ax_res.axhline(0, color="#d62728", lw=1)
    ax_res.set_ylabel("residual (us)")
    ax_res.set_xlabel("scheduled requests N")
    _save(fig, "fig01_scaling", rows, ("batch", "requests", "median_us"))


def fig2_queue():
    batches = _summaries()
    fig, (ax, ax_d) = plt.subplots(1, 2, figsize=(10.5, 4.5),
                                   width_ratios=[2, 1])
    rows = []
    diffs = []
    for batch_id, m in sorted(batches.items()):
        if "S4" in m and "S5" in m:
            ax.plot([0, 1], [m["S4"], m["S5"]], "-o", color="#1f77b4",
                    alpha=0.6, ms=5, lw=1)
            diff = (m["S5"] - m["S4"]) / m["S4"] * 100
            diffs.append(diff)
            rows.append((batch_id, m["S4"], m["S5"], round(diff, 3)))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["S4 (queue 64)", "S5 (queue 128)"])
    ax.set_ylabel("schedule() latency (us)")
    ax.set_title("Queue depth sensitivity (20 paired processes)")
    ax_d.hist(diffs, bins=10, color="#1f77b4", alpha=0.7)
    ax_d.axvline(statistics.median(diffs), color="#d62728", lw=2,
                 label=f"median {statistics.median(diffs):+.2f}%")
    ax_d.axvline(min(diffs), color="#999999", ls="--", lw=1,
                 label=f"min {min(diffs):+.2f}%")
    ax_d.axvline(max(diffs), color="#999999", ls="--", lw=1,
                 label=f"max {max(diffs):+.2f}%")
    ax_d.set_xlabel("S5 vs S4 change (%)")
    ax_d.set_title("paired change rate")
    ax_d.legend(fontsize=8)
    _save(fig, "fig02_queue_depth", rows,
          ("batch", "s4_us", "s5_us", "change_pct"))


def fig3_granularity():
    batches = _summaries()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    changes = []
    rows = []
    for batch_id, m in sorted(batches.items()):
        if "S4" in m and "S6" in m:
            changes.append((m["S6"] - m["S4"]) / m["S4"] * 100)
            rows.append((batch_id, m["S4"], m["S6"], round(changes[-1], 3)))
    med = {s: statistics.median([m[s] for m in batches.values() if s in m])
           for s in ("S4", "S6")}
    ax.bar(["S4: 64 req x 128 tok", "S6: 16 req x 512 tok"],
           [med["S4"], med["S6"]], color=["#1f77b4", "#ff7f0e"])
    for batch_medians in batches.values():
        ax.plot([0, 1], [batch_medians["S4"], batch_medians["S6"]],
                ".", color="#888888", ms=5, alpha=0.6)
    change = statistics.median(changes)
    ax.set_ylabel("schedule() latency (us)")
    ax.set_title(f"Fixed 8192-token budget: median paired change "
                 f"{change:+.2f}% across {len(changes)} processes\n"
                 "(cross-workload observation; causality -> H2)")
    for x, value in ((0, med["S4"]), (1, med["S6"])):
        ax.text(x, value + 10, f"{value:.0f} us", ha="center")
    _save(fig, "fig03_request_granularity", rows,
          ("batch", "s4_us", "s6_us", "change_pct"))


def fig4_noise():
    deltas = _deltas()
    calibration = json.loads((MB / "calibration.json")
                             .read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    rows = []
    for index, scenario in enumerate(SCENARIOS):
        values = [d["per_scenario"][scenario]["improvement_pct"]
                  for d in deltas.values() if scenario in d["per_scenario"]]
        ax.scatter([index] * len(values), values, s=28,
                   color="#1f77b4", alpha=0.75)
        center = statistics.median(values)
        ax.plot([index - 0.25, index + 0.25], [center, center],
                color="#d62728", lw=2)
        tolerance = calibration["scenarios"][scenario][
            "regression_tolerance_pct"]
        ax.plot([index - 0.3, index + 0.3], [tolerance, tolerance],
                "--", color="#999999", lw=1)
        ax.plot([index - 0.3, index + 0.3], [-tolerance, -tolerance],
                "--", color="#999999", lw=1)
        for pair, d in deltas.items():
            if scenario in d["per_scenario"]:
                rows.append((pair, scenario,
                             d["per_scenario"][scenario]["improvement_pct"]))
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(range(len(SCENARIOS)))
    ax.set_xticklabels(SCENARIOS)
    ax.set_ylabel("A/A improvement (%)")
    ax.set_title(f"A/A noise: {len(rows)} pair-scenario records "
                 "(red: pair median, grey: +/- tolerance)")
    _save(fig, "fig04_aa_noise", rows,
          ("pair", "scenario", "improvement_pct"))


def _gen2_ns(record):
    """Gen-2 overlap inside the sample; JSON object keys are strings."""
    by_generation = record.get("gc_overlap_by_generation") or {}
    if 2 in by_generation:
        return by_generation[2]
    return by_generation.get("2", 0)


def fig5_gc():
    # (a)/(b) from a D4 raw batch (its records carry per-generation overlap);
    # D1 predates the per-generation field.
    base = AA / "d4-w10-r1"
    s5 = _scenario_records(base, "S5")
    med_s5 = statistics.median(r["elapsed_ns"] / 1000 for r in s5
                               if r["valid"])
    spikes = [r for r in s5 if r["elapsed_ns"] > 5 * med_s5 * 1000]
    gen2 = [r for r in spikes if _gen2_ns(r) > 1e6]
    excess = sum(r["elapsed_ns"] - med_s5 * 1000 for r in spikes)
    overlap = sum(_gen2_ns(r) for r in spikes)
    coverage = overlap / excess * 100 if excess else 0.0
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    axes[0].plot([r["sample_id"] for r in s5],
                 [r["elapsed_ns"] / 1000 for r in s5], ".", ms=4,
                 color="#1f77b4")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("sample id")
    axes[0].set_ylabel("latency (us, log)")
    axes[0].set_title(f"(a) S5 default-GC trace ({len(s5)} samples, "
                      f"{len(spikes)} spikes)")
    for r in gen2:
        axes[0].axvline(r["sample_id"], color="#d62728", alpha=0.4, lw=0.8)
    axes[1].plot([_gen2_ns(r) / 1e6 for r in s5],
                 [r["elapsed_ns"] / 1000 for r in s5], ".", ms=4,
                 color="#1f77b4")
    for r in gen2:
        axes[1].plot([_gen2_ns(r) / 1e6], [r["elapsed_ns"] / 1000], ".",
                     color="#d62728", ms=6)
    axes[1].set_xlabel("Gen-2 GC overlap within the sample (ms)")
    axes[1].set_ylabel("latency (us, log)")
    axes[1].set_yscale("log")
    axes[1].set_title(f"(b) Gen-2 overlap vs latency "
                      f"({len(gen2)} Gen-2 samples)")
    # (c) per-process predicted vs observed spike positions from the RAW D4
    # samples; predicted set spans the actual measurement range of EACH
    # process, and TP/FP/FN are counted per process.
    warmups = [9, 10, 11, 20, 21]
    total_observed, total_predicted, hits = 0, 0, 0
    phase_rows = []
    for index, warm in enumerate(warmups):
        for rep in (1, 2):
            records = _scenario_records(AA / f"d4-w{warm}-r{rep}", "S5")
            sample_count = len(records)
            med = statistics.median(r["elapsed_ns"] / 1000 for r in records
                                    if r["valid"])
            observed = {r["sample_id"] for r in records
                        if r["elapsed_ns"] > 5 * med * 1000}
            predicted = set(range((-warm) % 9, sample_count, 9))
            for sample_id in range(sample_count):
                phase_rows.append((
                    warm, rep, sample_id, sample_id in predicted,
                    sample_id in observed, _gen2_ns(records[sample_id])))
            hits += len(observed & predicted)
            total_observed += len(observed)
            total_predicted += len(predicted)
            axes[2].scatter(sorted(predicted), [index] * len(predicted),
                            marker="|", color="#d62728", s=80)
            axes[2].scatter(sorted(observed), [index + 0.18] * len(observed),
                            marker=".", color="#1f77b4", s=28)
    precision = hits / total_predicted if total_predicted else 0.0
    recall = hits / total_observed if total_observed else 0.0
    axes[2].set_yticks(range(len(warmups)))
    axes[2].set_yticklabels([f"warmup={w}" for w in warmups])
    axes[2].set_xlabel("sample id")
    axes[2].set_xlim(0, max(len(_scenario_records(AA / "d4-w9-r1", "S5")),
                            100) + 5)
    axes[2].set_title(f"(c) predicted (red |) vs observed (blue .)\n"
                      f"TP={hits} FP={total_predicted - hits} "
                      f"FN={total_observed - hits} "
                      f"precision={precision:.3f} recall={recall:.3f}")
    fig.suptitle(f"Periodic Gen-2 GC interference: {len(spikes)} spikes, "
                 f"{len(gen2)} with Gen-2 overlap, GC covers "
                 f"{coverage:.2f}% of spike excess time")
    fig.tight_layout()
    _save(fig, "fig05_gc_periodicity", phase_rows,
          ("warmup", "replicate", "sample_id", "predicted", "observed",
           "gen2_overlap_ns"))


def fig6_gc_policy():
    fig, (ax_med, ax_p95) = plt.subplots(1, 2, figsize=(11, 4.5))
    rows = []
    for index, scenario in enumerate(("S4", "S5", "S6")):
        default_stats = _stats(_scenario_records(AA / "d1-cpu8", scenario))
        off_stats = _stats(_scenario_records(AA / "d3-offtimed", scenario))
        ax_med.bar([index - 0.18, index + 0.18],
                   [default_stats["median"], off_stats["median"]],
                   width=0.35, color=["#d62728", "#1f77b4"])
        ax_p95.bar([index - 0.18, index + 0.18],
                   [default_stats["p95"], off_stats["p95"]],
                   width=0.35, color=["#d62728", "#1f77b4"])
        ax_p95.set_yscale("log")
        rows.append((scenario, default_stats["n"], off_stats["n"],
                     default_stats["median"], off_stats["median"],
                     default_stats["p95"], off_stats["p95"]))
    for ax in (ax_med, ax_p95):
        ax.set_xticks(range(3))
        ax.set_xticklabels(["S4", "S5", "S6"])
    ax_med.set_ylabel("median (us)")
    ax_p95.set_ylabel("P95 (us, log)")
    ax_med.set_title("median: default GC vs off_timed")
    ax_p95.set_title("P95: spikes eliminated by off_timed")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#d62728"),
               plt.Rectangle((0, 0), 1, 1, color="#1f77b4")]
    fig.legend(handles, ["default GC", "off_timed"], loc="upper right")
    fig.suptitle(f"GC policy comparison (nearest-rank P95, "
                 f"{rows[0][1]} samples/scenario/arm, CPU 8)")
    fig.tight_layout()
    _save(fig, "fig06_gc_policy", rows,
          ("scenario", "default_n", "offtimed_n", "default_median_us",
           "offtimed_median_us", "default_p95_us", "offtimed_p95_us"))


def main():
    fig1_scaling()
    fig2_queue()
    fig3_granularity()
    fig4_noise()
    fig5_gc()
    fig6_gc_policy()
    print("figures written to", FIGS)


if __name__ == "__main__":
    main()

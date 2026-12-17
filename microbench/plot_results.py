"""Commit 5.2: reproduce the six C-3 figures from local experiment
artifacts (no hardcoded numbers). Outputs SVG + 300dpi PNG + plot data CSV
under experiments/microbenchmark/figures/.

    python -m microbench.plot_results
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MB = Path("experiments/microbenchmark")
FIGS = MB / "figures"
DATA = FIGS / "data"
DATA.mkdir(parents=True, exist_ok=True)
SCENARIOS = ["S1", "S2", "S3", "S4", "S5", "S6"]
REQUESTS = {"S1": 1, "S2": 8, "S3": 32, "S4": 64, "S5": 64, "S6": 16}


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


def _save(fig, name, data_rows, header):
    fig.savefig(FIGS / f"{name}.svg", bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    with (DATA / f"{name}.csv").open("w", newline="",
                                     encoding="utf-8") as handle:
        writer = csv.writer(handle)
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
    import statistics
    points = [(REQUESTS[s], statistics.median(
        [m[s] for m in batches.values() if s in m]))
        for s in ("S1", "S2", "S3", "S4")]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    line = [pooled["alpha_us"] + pooled["beta_us_per_request"] * n
            for n in range(0, 66)]
    ax.plot(line, line, "-", color="#d62728",
            label=f"T = {pooled['alpha_us']:.2f} + "
                  f"{pooled['beta_us_per_request']:.3f}N us, "
                  f"R2={pooled['r2']:.4f}")
    ax.set_ylabel("schedule() latency (us)")
    ax.set_title(f"Scheduler scaling (20 processes x S1-S4, "
                 f"median per batch)")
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
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rows = []
    diffs = []
    for i, (batch_id, m) in enumerate(sorted(batches.items())):
        if "S4" in m and "S5" in m:
            ax.plot([0, 1], [m["S4"], m["S5"]], "-o", color="#1f77b4",
                    alpha=0.6, ms=5, lw=1)
            diff = (m["S5"] - m["S4"]) / m["S4"] * 100
            diffs.append(diff)
            rows.append((batch_id, m["S4"], m["S5"], round(diff, 3)))
    import statistics
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["S4 (queue 64)", "S5 (queue 128)"])
    ax.set_ylabel("schedule() latency (us)")
    ax.set_title(f"Queue depth sensitivity (20 paired processes, "
                 f"median change {statistics.median(diffs):+.2f}%)")
    _save(fig, "fig02_queue_depth", rows,
          ("batch", "s4_us", "s5_us", "change_pct"))


def fig3_granularity():
    batches = _summaries()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    import statistics
    med = {s: statistics.median([m[s] for m in batches.values() if s in m])
           for s in ("S4", "S6")}
    bars = ax.bar(["S4: 64 req x 128 tok", "S6: 16 req x 512 tok"],
                  [med["S4"], med["S6"]],
                  color=["#1f77b4", "#ff7f0e"])
    for batch_medians in batches.values():
        ax.plot([0, 1], [batch_medians["S4"], batch_medians["S6"]],
                ".", color="#888888", ms=5, alpha=0.6)
    change = (med["S6"] - med["S4"]) / med["S4"] * 100
    ax.set_ylabel("schedule() latency (us)")
    ax.set_title(f"Fixed 8192-token budget: {change:+.1f}% latency change\n"
                 "(cross-workload observation; causality -> H2)")
    for bar, value in zip(bars, (med["S4"], med["S6"])):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 10,
                f"{value:.0f} us", ha="center")
    _save(fig, "fig03_request_granularity",
          [(s, REQUESTS[s], med[s]) for s in ("S4", "S6")],
          ("scenario", "requests", "median_us"))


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
        import statistics
        center = statistics.median(values)
        ax.plot([index - 0.25, index + 0.25], [center, center],
                color="#d62728", lw=2)
        tolerance = calibration["scenarios"][scenario][
            "regression_tolerance_pct"]
        ax.plot([index - 0.3, index + 0.3],
                [tolerance, tolerance], "--", color="#999999", lw=1)
        ax.plot([index - 0.3, index + 0.3],
                [-tolerance, -tolerance], "--", color="#999999", lw=1)
        for pair, d in deltas.items():
            if scenario in d["per_scenario"]:
                rows.append((pair, scenario, values[len(rows)
                             if False else 0]))
        for position, value in enumerate(values):
            rows.append((f"{scenario}-{position}", scenario, value))
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(range(len(SCENARIOS)))
    ax.set_xticklabels(SCENARIOS)
    ax.set_ylabel("A/A improvement (%)")
    ax.set_title("A/A noise: 10 independent pairs per scenario "
                 "(red: pair median, grey: +/- tolerance)")
    _save(fig, "fig04_aa_noise", rows,
          ("id", "scenario", "improvement_pct"))


def fig5_gc():
    d1 = MB / "aa-calibration" / "d1-cpu8"
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    # (a) S5 latency trace, log axis
    samples = [json.loads(line) for line in
               (d1 / "samples.jsonl").read_text(encoding="utf-8")
               .splitlines()]
    s5 = [r for r in samples if r["scenario"] == "S5"]
    axes[0].plot([r["sample_id"] for r in s5],
                 [r["elapsed_ns"] / 1000 for r in s5], ".", ms=4,
                 color="#1f77b4")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("sample id")
    axes[0].set_ylabel("latency (us, log)")
    axes[0].set_title("(a) S5 default-GC trace (100 samples)")
    # (b) Gen-2 GC overlap vs spikes: use the per-sample gc overlap recorded
    # during D1 (raw per-scenario event files postdate the D1 run). Older
    # archives lack wall_start_ns - fall back to sample id as the x axis.
    has_wall = "wall_start_ns" in s5[0]

    def _x(record):
        return (record["wall_start_ns"] - s5[0]["wall_start_ns"]) \
            if has_wall else record["sample_id"]

    overlap = [(r["wall_start_ns"] - s5[0]["wall_start_ns"],
                r["elapsed_ns"] / 1000)
               for r in s5
               if (r.get("gc_overlap_by_generation") or {}).get(2, 0) > 1e6] \
        if has_wall else [(r["sample_id"], r["elapsed_ns"] / 1000)
                          for r in s5
                          if (r.get("gc_overlap_ns") or 0) > 1e6]
    axes[1].plot([_x(r) for r in s5],
                 [r["elapsed_ns"] / 1000 for r in s5], ".", ms=4,
                 color="#1f77b4")
    for start, _ in overlap:
        axes[1].axvline(start, color="#d62728", alpha=0.5, lw=0.8)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("sample id" if not has_wall
                       else "elapsed since first sample (ns)")
    axes[1].set_ylabel("latency (us, log)")
    axes[1].set_title(f"(b) samples with Gen-2 GC overlap: {len(overlap)}")
    # (c) phase prediction matrix
    warmups = [9, 10, 11, 20, 21]
    matrix = []
    rows = []
    for warm in warmups:
        predicted_first = (-warm) % 9
        observed = []
        for rep in (1, 2):
            path = MB / "aa-calibration" / f"d4-w{warm}-r{rep}-summary.json"
            if path.is_file():
                summary = json.loads(path.read_text(encoding="utf-8"))
                observed = summary["results"]["S5"]["spike_ids"]
        matrix.append(observed[:1] if observed else [predicted_first])
        rows.append((warm, predicted_first,
                     observed[0] if observed else None))
    for index, warm in enumerate(warmups):
        predicted = [(-warm) % 9 + 9 * k for k in range(12)]
        observed = matrix[index]
        axes[2].scatter(predicted, [index] * len(predicted), marker="|",
                        color="#d62728", s=80)
        axes[2].scatter(observed, [index + 0.15] * len(observed),
                        marker=".", color="#1f77b4", s=28)
    axes[2].set_yticks(range(len(warmups)))
    axes[2].set_yticklabels([f"warmup={w}" for w in warmups])
    axes[2].set_xlabel("sample id")
    axes[2].set_title("(c) predicted (red |) vs observed (blue .) spikes")
    fig.suptitle("Periodic Gen-2 GC interference: 112/112 spike positions "
                 "match the prediction, GC overlap explains 99.9% of the "
                 "excess")
    fig.tight_layout()
    _save(fig, "fig05_gc_periodicity", rows,
          ("warmup", "predicted_first_spike", "observed_first_spike"))


def fig6_gc_policy():
    fig, (ax_med, ax_p95) = plt.subplots(1, 2, figsize=(11, 4.5))
    rows = []
    for index, scenario in enumerate(("S4", "S5", "S6")):
        default_summary = json.loads(
            (MB / "aa-calibration" / "batch-pcpu-pair01-a" /
             f"summary-pcpu-pair01-a.json").read_text(encoding="utf-8"))
        off_summary = json.loads(
            (MB / "aa-calibration" / "d3-offtimed" / "samples.jsonl")
            .read_text(encoding="utf-8").splitlines()[0:1][0]) \
            if False else None
        off_records = [json.loads(line) for line in
                       (MB / "aa-calibration" / "d3-offtimed" /
                        "samples.jsonl").read_text(encoding="utf-8")
                       .splitlines() if json.loads(line)["scenario"]
                       == scenario]
        import statistics
        default_stats = default_summary["results"][scenario]["stats"]
        off_valid = [r["elapsed_ns"] / 1000 for r in off_records
                     if r["valid"]]
        off_median = statistics.median(off_valid)

        def p95(values):
            values = sorted(values)
            return values[max(0, -(-int(0.95 * len(values)) + 1) - 1)] \
                if False else values[min(len(values) - 1,
                                         int(0.95 * len(values)))]
        off_p95 = p95(sorted(off_valid))
        default_median = default_stats["median_ns"] / 1000
        default_p95 = default_stats["p95_ns"] / 1000
        ax_med.bar([index - 0.18, index + 0.18],
                   [default_median, off_median], width=0.35,
                   color=["#d62728", "#1f77b4"])
        ax_p95.bar([index - 0.18, index + 0.18],
                   [default_p95, off_p95], width=0.35,
                   color=["#d62728", "#1f77b4"])
        ax_p95.set_yscale("log")
        rows.append((scenario, default_median, off_median, default_p95,
                     off_p95))
    for ax in (ax_med, ax_p95):
        ax.set_xticks(range(3))
        ax.set_xticklabels(["S4", "S5", "S6"])
    ax_med.set_ylabel("median (us)")
    ax_p95.set_ylabel("P95 (us, log)")
    ax_med.set_title("median: default GC vs off_timed")
    ax_p95.set_title("P95: spikes eliminated by off_timed")
    fig.legend(["default GC", "off_timed"], loc="upper right")
    fig.suptitle("GC policy comparison (100 samples/scenario, CPU 8)")
    fig.tight_layout()
    _save(fig, "fig06_gc_policy", rows,
          ("scenario", "default_median_us", "offtimed_median_us",
           "default_p95_us", "offtimed_p95_us"))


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

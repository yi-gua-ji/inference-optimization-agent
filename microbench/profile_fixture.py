"""Function-level CPU profile of schedule() under cProfile. Diagnostic
only - NEVER mixed with formal timing data.

    python -m microbench.profile_fixture --worktree /tmp/micro-src \
        --scenarios S4,H2-05 --iterations 200 --out profile
"""
import argparse
import cProfile
import csv
import io
import json
import pstats
from pathlib import Path

from microbench import workloads as workload_table
from microbench.benchmark_scheduler import config_fingerprint
from microbench.scheduler_fixture import build_state


def profile_scenario(worktree, scenario, iterations, warmup):
    workload = workload_table.load([scenario])[scenario]
    scheduler = build_state(worktree, workload)
    for _ in range(warmup):
        output = scheduler.schedule()
        del output
    profiler = cProfile.Profile()
    profiler.enable()
    for _ in range(iterations):
        output = scheduler.schedule()
        del output
    profiler.disable()
    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream)
    stats.sort_stats("tottime").print_stats(40)
    return stats, stream.getvalue()


def write_csv(stats, path):
    rows = []
    for func, (cc, nc, tt, ct, callers) in stats.stats.items():
        rows.append((tt, ct, nc, cc,
                     f"{func[0]}:{func[1]}({func[2]})"))
    rows.sort(reverse=True)
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("tottime_s", "cumtime_s", "ncalls", "callers",
                         "location"))
        for row in rows:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", required=True)
    parser.add_argument("--scenarios", default="S4,H2-05")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--out", default="profile")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for scenario in args.scenarios.split(","):
        stats, text = profile_scenario(args.worktree, scenario,
                                       args.iterations, args.warmup)
        write_csv(stats, out / f"{scenario}_tottime.csv")
        (out / f"{scenario}_full.txt").write_text(text, encoding="utf-8")
        rows = sorted(stats.stats.items(), key=lambda kv:
                      -kv[1][2])[:10]
        total = sum(v[2] for v in stats.stats.values())
        summary[scenario] = {
            "total_tottime_s": round(total, 3),
            "iterations": args.iterations,
            "top": [{"location": f"{f[0]}:{f[1]}({f[2]})",
                     "tottime_s": round(v[2], 4),
                     "pct": round(v[2] / total * 100, 1) if total else 0,
                     "ncalls": v[1]}
                    for f, v in rows]}
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = ["# CPU Function-level Hotspots (cProfile, diagnostic)", ""]
    for scenario, data in summary.items():
        lines.append(f"## {scenario} ({data['iterations']} iterations, "
                     f"total {data['total_tottime_s']}s)")
        for item in data["top"][:8]:
            lines.append(f"- {item['pct']:5.1f}%  {item['location']} "
                         f"(ncalls {item['ncalls']})")
        lines.append("")
    (out / "HOTSPOTS.md").write_text("\n".join(lines) + "\n",
                                     encoding="utf-8")
    print("profile written to", out)


if __name__ == "__main__":
    main()

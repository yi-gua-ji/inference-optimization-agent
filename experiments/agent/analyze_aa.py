"""Aggregate A/A stability pairs into per-metric noise statistics.

Usage: python3 analyze_aa.py <runs_dir> <cutoff_utc_prefix> <output.json>

Scan <runs_dir> for benchmark directories created at or after <cutoff_utc_prefix>
(for example 20261215T0735), group them by (input_len, concurrency) from their
manifests, pair consecutive runs, and report per-metric effect statistics with
95% order-statistic intervals over the independent pairs.
"""
import json
import sys
from pathlib import Path

from ioa.compare import load_measurements
from ioa.performance_comparison import compare_experiments

SPECS = ((128, 1), (128, 2), (512, 1), (512, 2))


def discover(runs_dir, cutoff):
    groups = {spec: [] for spec in SPECS}
    for path in sorted(runs_dir.iterdir()):
        if not path.is_dir() or path.name < cutoff:
            continue
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file() or not (path / "median.json").is_file():
            continue
        config = json.loads(manifest_path.read_text(encoding="utf8"))["config"]
        spec = (config["input_len"], config["concurrency"])
        if spec in groups:
            groups[spec].append(path)
    return groups


def main():
    runs_dir, cutoff, output = (Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
    groups = discover(runs_dir, cutoff)
    report = {"cutoff": cutoff, "runs_per_config": {}, "configs": {}}
    for spec, paths in groups.items():
        name = f"input{spec[0]}_conc{spec[1]}"
        report["runs_per_config"][name] = [p.name for p in paths]
        if len(paths) < 2:
            report["configs"][name] = {"error": "insufficient runs"}
            continue
        pairs = [(paths[i], paths[i + 1]) for i in range(0, len(paths) - 1, 2)]
        result = compare_experiments(pairs, independent_pairs=True, confidence=0.95)
        summary = {"pairs": len(pairs), "metrics": {}}
        for metric, row in result["metrics"].items():
            summary["metrics"][metric] = {
                "effects_pct": row["improvement_pct"]["values"],
                "median_pct": row["improvement_pct"]["median"],
                "mad_pct": row["improvement_pct"]["mad"],
                "min_pct": row["improvement_pct"]["min"],
                "max_pct": row["improvement_pct"]["max"],
                "ci95_pct": row["confidence_interval_pct"],
            }
        report["configs"][name] = summary
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    print(json.dumps(report["runs_per_config"], indent=2))


if __name__ == "__main__":
    main()

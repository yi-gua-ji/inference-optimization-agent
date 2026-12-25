"""Compare benchmark batches and quantify paired uncertainty when eligible."""
import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from uuid import uuid4

from ioa.agent_runtime import ROOT, Trace
from ioa.compare import METRICS, compare, load_measurements


def describe(values):
    center = statistics.median(values)
    return {"values": values, "median": center, "min": min(values), "max": max(values),
            "mad": statistics.median(abs(value - center) for value in values)}


def median_interval(values, confidence):
    """Two-sided order-statistic interval for a median of independent pairs."""
    ordered = sorted(values)
    n = len(ordered)
    result = None
    for rank in range(1, (n + 1) // 2 + 1):
        coverage = 1 - 2 * sum(math.comb(n, j) for j in range(rank)) / 2**n
        if coverage < confidence:
            break
        result = {"lower": ordered[rank - 1], "upper": ordered[-rank], "coverage": coverage}
    return result


def compare_experiments(pairs, *, independent_pairs=False, confidence=0.95):
    if not pairs or not 0 < confidence < 1:
        raise ValueError("Supply at least one pair and a confidence level between 0 and 1")
    seen, loaded = set(), []
    for baseline, candidate in pairs:
        records = []
        for folder in (baseline.resolve(), candidate.resolve()):
            if folder in seen:
                raise ValueError(f"Benchmark directory reused in comparison: {folder}")
            seen.add(folder)
            meta, medians, rows = load_measurements(folder)
            workload = meta.get("workload")
            if not workload:
                raise ValueError(f"Frozen workload is required: {folder}")
            files = [folder / "manifest.json", folder / "workload.jsonl"]
            files.extend(folder / f"run-{i}.json" for i in range(1, len(rows) + 1))
            hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
            records.append((meta, medians, rows, {
                "directory": str(folder), "vllm": meta["vllm"], "input_tokens": meta["input_tokens"],
                "workload_sha256": workload["sha256"], "file_sha256": hashes,
                "rounds": len(rows),
            }))
        compare(records[0][:2], records[1][:2])
        if loaded:
            for previous, record in zip(loaded[0], records, strict=True):
                compare(previous[:2], record[:2])
                if previous[0]["vllm"] != record[0]["vllm"]:
                    raise ValueError("vLLM version differs across batches in the same arm")
        loaded.append(records)
    if independent_pairs:
        hashes = [tuple(sorted(arm[3]["file_sha256"][f"run-{i}.json"] for i in range(1, len(arm[2]) + 1)))
                  for pair in loaded for arm in pair]
        if len(set(hashes)) != len(hashes):
            raise ValueError("Repeated raw measurements cannot form independent pairs")
    metrics = {}
    for metric in METRICS:
        throughput = metric.endswith("throughput")
        direction = 1 if throughput else -1
        effects = [direction * 100 * (b[1][metric] / a[1][metric] - 1) for a, b in loaded]
        metrics[metric] = {
            "better": "higher" if throughput else "lower",
            "improvement_pct": describe(effects),
            "confidence_interval_pct": median_interval(effects, confidence) if independent_pairs else None,
            "batches": [{"baseline": describe([r[metric] for r in a[2]]),
                         "candidate": describe([r[metric] for r in b[2]])} for a, b in loaded],
        }
    interval_status = (
        "not_requested" if not independent_pairs else
        "available" if metrics[METRICS[0]]["confidence_interval_pct"] else "insufficient_pairs"
    )
    return {"pairs": [{"baseline": a[3], "candidate": b[3]} for a, b in loaded],
            "independent_pairs_declared": independent_pairs, "requested_confidence": confidence,
            "interval_status": interval_status, "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, nargs=2, action="append", required=True,
                        metavar=("BASELINE", "CANDIDATE"))
    parser.add_argument("--independent-pairs", action="store_true",
                        help="Declare independently executed matched batch pairs")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--output", type=Path, default=ROOT / "agent-runs")
    args = parser.parse_args()
    folder = args.output.resolve() / uuid4().hex
    folder.mkdir(parents=True)
    trace = Trace(folder)
    start = time.monotonic()
    trace.record("Evaluate", "tool_started", tool="compare_experiments",
                 pairs=[[str(p.resolve()) for p in pair] for pair in args.pair],
                 independent_pairs=args.independent_pairs, confidence=args.confidence)
    try:
        report = compare_experiments(args.pair, independent_pairs=args.independent_pairs,
                                     confidence=args.confidence)
        path = folder / "comparison.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        trace.record("Evaluate", "tool_finished", tool="compare_experiments", status="failed",
                     failure=str(exc), duration_seconds=round(time.monotonic() - start, 3))
        parser.exit(1, f"{folder}: {exc}\n")
    trace.record("Evaluate", "tool_finished", tool="compare_experiments", status="succeeded",
                 result=path.name, duration_seconds=round(time.monotonic() - start, 3))
    print(path)


if __name__ == "__main__":
    main()

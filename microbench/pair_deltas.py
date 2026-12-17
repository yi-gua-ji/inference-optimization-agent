"""Write per-pair delta files from an already-run campaign of batch
summaries (batch-pNN-a / batch-pNN-ap directories), independent of the
aa_driver campaign format.

    python -m microbench.pair_deltas --campaign <dir> --pairs 3
"""
import argparse
import json
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--pairs", type=int, required=True)
    args = parser.parse_args()
    campaign = Path(args.campaign)
    summaries = {}
    for path in sorted(campaign.glob("batches/batch-*/summary-*.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        summaries[summary["batch_id"]] = summary
    pairs_dir = campaign / "pairs"
    pairs_dir.mkdir(exist_ok=True)
    scenarios = sorted(next(iter(summaries.values()))["results"])
    overall = {}
    for pair_id in range(1, args.pairs + 1):
        pair = f"pair{pair_id:02d}"
        per_scenario = {}
        for scenario in scenarios:
            a = summaries[f"{pair}-a"]["results"][scenario]["stats"][
                "median_ns"]
            ap = summaries[f"{pair}-ap"]["results"][scenario]["stats"][
                "median_ns"]
            change = round((ap - a) / a * 100, 3)
            per_scenario[scenario] = {
                "latency_change_pct": change,
                "improvement_pct": round(-change, 3),
                "baseline_median_ns": a, "candidate_median_ns": ap}
            overall.setdefault(scenario, []).append(
                per_scenario[scenario]["improvement_pct"])
        (pairs_dir / f"{pair}-delta.json").write_text(
            json.dumps({"pair": pair, "per_scenario": per_scenario},
                       indent=2) + "\n", encoding="utf-8")
    for scenario, values in sorted(overall.items()):
        print(f"{scenario}: median {statistics.median(values):+.3f}% "
              f"over {len(values)} pairs")


if __name__ == "__main__":
    main()

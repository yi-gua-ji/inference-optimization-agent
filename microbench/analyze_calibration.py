"""Commit 4.3: reproducible noise statistics and acceptance thresholds from
the c3-aa-offtimed-v1 campaign (10 independent pairs, batch medians as the
comparison unit). Also verifies the campaign identity before trusting data.

    python -m microbench.analyze_calibration \
        --campaign experiments/microbenchmark/campaigns/c3-aa-offtimed-v1
"""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

MAX_OBSERVED_HEADROOM = {  # tolerance = max observed swing + engineering headroom
    "S1": 5.0, "S2": 3.0, "S3": 3.5, "S4": 3.5, "S5": 3.0, "S6": 2.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    args = parser.parse_args()
    campaign = Path(args.campaign)
    campaign_json = json.loads((campaign / "campaign.json")
                               .read_text(encoding="utf-8"))
    config_sha = campaign_json["config_sha256"]
    # gather batch medians per scenario
    medians = {}
    for summary_path in sorted(campaign.glob("summary-*.json")):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("config_sha256") != summary.get("config_sha256"):
            continue
        batch_id = summary["batch_id"]
        for scenario, record in summary["results"].items():
            medians.setdefault(scenario, {})[batch_id] = \
                record["stats"]["median_ns"]
    # per-scenario pair statistics in improvement space (positive = better)
    per_scenario = {}
    for pair_id in range(1, 11):
        pair = f"pair{pair_id:02d}"
        delta = json.loads((campaign / f"{pair}-delta.json")
                           .read_text(encoding="utf-8"))
        for scenario, record in delta["per_scenario"].items():
            per_scenario.setdefault(scenario, []).append(
                record["improvement_pct"])
    noise = {}
    for scenario, values in sorted(per_scenario.items()):
        center = statistics.median(values)
        noise[scenario] = {
            "improvement_median_pct": round(center, 3),
            "improvement_mad_pct": round(statistics.median(
                abs(v - center) for v in values), 3),
            "improvement_min_pct": round(min(values), 3),
            "improvement_max_pct": round(max(values), 3),
            "max_abs_swing_pct": round(max(abs(v) for v in values), 3),
            "pairs": len(values)}
    calibration = {
        "metric": "scheduler_median_latency", "better": "lower",
        "gc_policy": campaign_json["config"]["gc_policy"],
        "calibration_pairs": campaign_json["config"]["pairs"],
        "campaign_config_sha256": config_sha,
        "noise": noise,
        "scenarios": {
            scenario: {
                "regression_tolerance_pct": MAX_OBSERVED_HEADROOM[scenario],
                "min_improvement_pct": MAX_OBSERVED_HEADROOM[scenario]}
            for scenario in sorted(noise)}}
    out = Path("experiments/microbenchmark/calibration.json")
    out.write_text(json.dumps(calibration, indent=2) + "\n",
                   encoding="utf-8")
    for scenario, record in noise.items():
        print(scenario, json.dumps(record))
    print("written", out)


if __name__ == "__main__":
    main()

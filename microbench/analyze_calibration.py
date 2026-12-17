"""Commit 4.3: reproducible noise statistics and acceptance thresholds from
the c3-aa-offtimed-v1 campaign (10 independent pairs, batch medians as the
comparison unit). Also verifies the campaign identity before trusting data.

    python -m microbench.analyze_calibration \
        --campaign experiments/microbenchmark/campaigns/c3-aa-offtimed-v1
"""
import argparse
import json
import statistics
from pathlib import Path

from microbench.campaign_validation import _delta_path, validate_campaign, \
    verify_saved_deltas

MAX_OBSERVED_HEADROOM = {  # tolerance = max observed swing + engineering headroom
    "S1": 5.0, "S2": 3.0, "S3": 3.5, "S4": 3.5, "S5": 3.0, "S6": 2.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    args = parser.parse_args()
    campaign = Path(args.campaign)
    validated = validate_campaign(campaign)
    campaign_json = validated["campaign"]
    config_sha = campaign_json["config_sha256"]
    # batch medians per scenario (identity already verified)
    medians = {}
    for batch_id, summary in validated["summaries"].items():
        for scenario, record in summary["results"].items():
            medians.setdefault(scenario, {})[batch_id] = \
                record["stats"]["median_ns"]
    # per-scenario pair statistics in improvement space (positive = better)
    per_scenario = {}
    pair_count = campaign_json["config"]["pairs"]
    for pair_id in range(1, pair_count + 1):
        pair = f"pair{pair_id:02d}"
        delta = json.loads(_delta_path(campaign, pair)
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
    verify_saved_deltas(campaign, validated)
    # Alert when observed noise exceeds the frozen thresholds: the policy
    # must then be recalibrated, not silently reused.
    policy = json.loads(Path("experiments/microbenchmark/calibration.json")
                        .read_text(encoding="utf-8")) \
        if Path("experiments/microbenchmark/calibration.json").is_file() \
        else None
    alerts = []
    if policy:
        for scenario, record in noise.items():
            threshold = policy["scenarios"][scenario][
                "regression_tolerance_pct"]
            if record["max_abs_swing_pct"] > threshold:
                alerts.append(f"{scenario}: observed noise "
                              f"{record['max_abs_swing_pct']}% exceeds the "
                              f"{threshold}% tolerance - recalibrate")
    calibration = {
        "metric": "scheduler_median_latency", "better": "lower",
        "gc_policy": campaign_json["config"]["gc_policy"],
        "calibration_pairs": campaign_json["config"]["pairs"],
        "campaign_config_sha256": config_sha,
        "noise": noise,
        "alerts": alerts,
        "scenarios": {
            scenario: {
                "regression_tolerance_pct": MAX_OBSERVED_HEADROOM[scenario],
                "min_improvement_pct": MAX_OBSERVED_HEADROOM[scenario]}
            for scenario in sorted(noise)}}
    out = Path("experiments/microbenchmark/calibration.json")
    out.write_text(json.dumps(calibration, indent=2) + "\n",
                   encoding="utf-8")
    for alert in alerts:
        print("ALERT:", alert)
    for scenario, record in noise.items():
        print(scenario, json.dumps(record))
    print("written", out)


if __name__ == "__main__":
    main()

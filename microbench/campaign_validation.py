"""Unified campaign validation (Commit 5.0). Both analysis scripts and any
future consumer must verify identity and completeness before trusting the
data:
- campaign.json exists and matches the runner fingerprint for its config;
- every batch summary carries that fingerprint (a summary with a different
  one is a foreign experiment and is REJECTED, not silently skipped);
- batch ids cover exactly pairs*2 processes with no duplicates;
- saved per-pair deltas must match improvements recomputed from medians.
"""
import hashlib
import json
from pathlib import Path

from microbench.benchmark_scheduler import config_fingerprint


def validate_campaign(campaign_dir):
    campaign = Path(campaign_dir)
    meta = json.loads((campaign / "campaign.json").read_text(
        encoding="utf-8"))
    config = meta["config"]
    golden_sha = config["golden_manifest_sha256"]
    expected = config_fingerprint(config["samples"], config["warmup"],
                                  config["scenarios"], config["gc_policy"],
                                  golden_sha)["config_sha256"]
    summaries = {}
    for path in sorted(campaign.glob("summary-*.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("config_sha256") != expected:
            raise ValueError(f"foreign batch rejected (config fingerprint "
                             f"mismatch): {path.name}")
        batch_id = summary.get("batch_id")
        if batch_id in summaries:
            raise ValueError(f"duplicate batch id: {batch_id}")
        summaries[batch_id] = summary
    expected_count = config["pairs"] * 2
    if len(summaries) != expected_count:
        raise ValueError(f"expected {expected_count} batches, found "
                         f"{len(summaries)}")
    for pair_id in range(1, config["pairs"] + 1):
        for variant in ("a", "ap"):
            batch_id = f"pair{pair_id:02d}-{variant}"
            if batch_id not in summaries:
                raise ValueError(f"missing batch: {batch_id}")
    return {"config_sha256": expected, "campaign": meta,
            "summaries": summaries}


def verify_saved_deltas(campaign_dir, validated):
    """Recompute improvements from medians and compare with the saved
    pair deltas."""
    campaign = Path(campaign_dir)
    config = validated["campaign"]["config"]
    problems = []
    for pair_id in range(1, config["pairs"] + 1):
        pair = f"pair{pair_id:02d}"
        saved = json.loads((campaign / "pairs" / f"{pair}-delta.json")
                           .read_text(encoding="utf-8"))
        for scenario, record in saved["per_scenario"].items():
            a = validated["summaries"][f"{pair}-a"]["results"][scenario]\
                ["stats"]["median_ns"]
            ap = validated["summaries"][f"{pair}-ap"]["results"][scenario]\
                ["stats"]["median_ns"]
            recomputed = round((ap - a) / a * 100, 3)
            if abs(recomputed - record["latency_change_pct"]) > 0.001:
                problems.append(f"{pair}/{scenario}: saved "
                                f"{record['latency_change_pct']} != "
                                f"recomputed {recomputed}")
    if problems:
        raise ValueError("saved deltas do not match raw medians: "
                         + "; ".join(problems))
    return True

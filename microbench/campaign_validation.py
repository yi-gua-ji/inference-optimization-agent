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
import math
from pathlib import Path

from microbench.benchmark_scheduler import config_fingerprint


def _summaries(campaign):
    """Both layouts: flat (summaries next to campaign.json, as archived on
    the Windows side) and layered (batches/, as written by the driver on
    the server)."""
    found = sorted(campaign.glob("summary-*.json"))
    if not found:
        found = sorted(campaign.glob("batches/batch-*/summary-*.json"))
    return found


def _delta_path(campaign, pair):
    layered = campaign / "pairs" / f"{pair}-delta.json"
    if layered.is_file():
        return layered
    return campaign / f"{pair}-delta.json"


def validate_campaign(campaign_dir, mode="historical",
                      require_current_runner=False):
    """Three validation modes (Commit 5.1.5-D3):
    - "init":      a freshly created campaign may have zero batches; only
                   the campaign identity is checked;
    - "execution": resume mode - zero or partial batches are allowed, the
                   existing batches must be consistent (and must match the
                   CURRENT runner when require_current_runner=True);
    - "historical": the campaign must be COMPLETE, its metadata must bind
                   to the archived batch configs, and (optionally) the
                   current runner."""
    campaign = Path(campaign_dir)
    meta = json.loads((campaign / "campaign.json").read_text(
        encoding="utf-8"))
    config = meta["config"]
    golden_sha = config["golden_manifest_sha256"]
    runner_fingerprint = config_fingerprint(
        config["samples"], config["warmup"], config["scenarios"],
        config["gc_policy"], golden_sha)["config_sha256"]
    summaries = {}
    batch_fingerprints = set()
    for path in _summaries(campaign):
        summary = json.loads(path.read_text(encoding="utf-8"))
        batch_sha = summary.get("config_sha256")
        if not batch_sha:
            raise ValueError(f"batch without config fingerprint: {path.name}")
        batch_fingerprints.add(batch_sha)
        if len(batch_fingerprints) > 1:
            raise ValueError("campaign contains batches from different "
                             "runner configurations")
        batch_id = summary.get("batch_id")
        if batch_id in summaries:
            raise ValueError(f"duplicate batch id: {batch_id}")
        summaries[batch_id] = summary
    if not summaries:
        if mode == "historical":
            raise ValueError("campaign has no batches")
        # Execution mode on a fresh campaign: the driver's identity check
        # compares against the CURRENT runner fingerprint, so return that
        # instead of None (a fresh campaign is by definition current).
        identity = runner_fingerprint if require_current_runner else None
        return {"config_sha256": identity, "campaign": meta,
                "summaries": {}}
    batch_sha = batch_fingerprints.pop()
    # Metadata binding: EVERY archived batch config payload must agree with
    # what the campaign declares (the runner fingerprint itself is frozen
    # with the archive - the runner source may have evolved since).
    binding_keys = ("samples", "warmup", "gc_policy", "scenarios",
                    "golden_manifest_sha256")
    for summary in summaries.values():
        payload = summary.get("config") or {}
        for key in binding_keys:
            if config.get(key) != payload.get(key):
                raise ValueError(f"campaign metadata {key!r} does not match "
                                 f"batch {summary.get('batch_id')!r}")
    if mode == "historical":
        expected_count = config["pairs"] * 2
        if len(summaries) != expected_count:
            raise ValueError(f"expected {expected_count} batches, found "
                             f"{len(summaries)}")
        for pair_id in range(1, config["pairs"] + 1):
            for variant in ("a", "ap"):
                batch_id = f"pair{pair_id:02d}-{variant}"
                if batch_id not in summaries:
                    raise ValueError(f"missing batch: {batch_id}")
    if require_current_runner and batch_sha != runner_fingerprint:
        raise ValueError(
            "campaign batches were produced by a different runner version "
            f"({batch_sha[:12]}... vs current {runner_fingerprint[:12]}...) - "
            "start a new campaign for new experiments")
    return {"config_sha256": batch_sha, "campaign": meta,
            "summaries": summaries}


def verify_saved_deltas(campaign_dir, validated):
    """Recompute improvements from medians and compare with the saved pair
    deltas. BOTH saved fields are validated: latency_change_pct against the
    recomputation and improvement_pct == -latency_change_pct, so a tampered
    improvement value cannot pass."""
    campaign = Path(campaign_dir)
    config = validated["campaign"]["config"]
    problems = []
    scenarios = set(next(iter(validated["summaries"].values()))["results"])
    for pair_id in range(1, config["pairs"] + 1):
        pair = f"pair{pair_id:02d}"
        saved = json.loads(_delta_path(campaign, pair)
                           .read_text(encoding="utf-8"))
        missing = scenarios - set(saved["per_scenario"])
        if missing:
            problems.append(f"{pair}: delta missing scenarios "
                            f"{sorted(missing)}")
        for scenario, record in saved["per_scenario"].items():
            a = validated["summaries"][f"{pair}-a"]["results"][scenario]\
                ["stats"]["median_ns"]
            ap = validated["summaries"][f"{pair}-ap"]["results"][scenario]\
                ["stats"]["median_ns"]
            if not isinstance(record["latency_change_pct"], (int, float)) \
                    or not math.isfinite(record["latency_change_pct"]) \
                    or not isinstance(record["improvement_pct"], (int, float)) \
                    or not math.isfinite(record["improvement_pct"]):
                problems.append(f"{pair}/{scenario}: non-finite delta values")
                continue
            recomputed = round((ap - a) / a * 100, 3)
            if abs(recomputed - record["latency_change_pct"]) > 0.001:
                problems.append(f"{pair}/{scenario}: saved latency_change "
                                f"{record['latency_change_pct']} != "
                                f"recomputed {recomputed}")
            expected_improvement = round(-recomputed, 3)
            if abs(record["improvement_pct"] - expected_improvement) > 0.001:
                problems.append(f"{pair}/{scenario}: saved improvement "
                                f"{record['improvement_pct']} != expected "
                                f"{expected_improvement}")
    if problems:
        raise ValueError("saved deltas do not match raw medians: "
                         + "; ".join(problems))
    return True

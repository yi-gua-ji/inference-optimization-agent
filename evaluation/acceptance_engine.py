"""Commit C4-01: the independent acceptance engine. Pure judgment over
recorded evidence - no GPU calls, no measurements of its own. Level
priority is fixed:

    L1 build/unit -> L2 correctness -> L3 microbenchmark -> L4 e2e

L1 failure stops acceptance; L2 failure forbids any performance win;
a micro win without L4 evidence is INCONCLUSIVE (L4 was not measured, so
"no e2e gain" cannot be claimed either); hard-metric regressions beyond
tolerance are PERFORMANCE_REGRESSION, soft-metric regressions with gains
are PERFORMANCE_TRADEOFF.
"""
import math

from evaluation.acceptance_policy import AcceptancePolicy
from evaluation.acceptance_schema import CandidateManifest, \
    evidence_matches_candidate


def _finite_positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _improvement_valid(value):
    return type(value) in (int, float) and math.isfinite(value)


def judge(evidence, manifest, policy):
    """Return one of the eight optimization states for the recorded
    evidence of `manifest`."""
    if not evidence_matches_candidate(evidence, manifest):
        return "INCONCLUSIVE"
    if not evidence.get("build", {}).get("passed"):
        return "BUILD_FAILURE"
    if not evidence.get("unit_tests", {}).get("passed"):
        return "UNIT_TEST_FAILURE"
    correctness = evidence.get("correctness") or {}
    if not correctness.get("golden_passed") \
            or not correctness.get("model_output_passed"):
        return "CORRECTNESS_FAILURE"
    micro = evidence.get("microbenchmark") or {}
    for scenario, record in (micro.get("results") or {}).items():
        improvement = record.get("improvement_pct")
        if not _improvement_valid(improvement) \
                or not _finite_positive(record.get("median_ns")):
            return "INCONCLUSIVE"
    micro_wins = {scenario: record["improvement_pct"]
                  >= policy.micro_thresholds.get(scenario, 3.5)
                  for scenario, record in (micro.get("results")
                                           or {}).items()}
    micro_win = bool(micro_wins) and any(micro_wins.values())
    micro_regressions = [
        (scenario, record["improvement_pct"])
        for scenario, record in (micro.get("results") or {}).items()
        if record["improvement_pct"] <= -policy.micro_thresholds.get(
            scenario, 3.5)]
    e2e = evidence.get("e2e") or {}
    if not e2e:
        # L4 not measured yet: no SUCCESS, and NO claim that the local gain
        # failed to transfer - it was never tested.
        if micro_regressions:
            return "PERFORMANCE_REGRESSION"
        if micro_win:
            return "INCONCLUSIVE"
        return "INCONCLUSIVE"
    baseline, candidate = e2e.get("baseline") or {}, e2e.get("candidate") or {}
    if set(baseline) != set(candidate) or not candidate:
        return "INCONCLUSIVE"
    for metric in candidate:
        base_value, cand_value = baseline[metric], candidate[metric]
        if not _finite_positive(base_value) or not _finite_positive(cand_value):
            return "INCONCLUSIVE"
    deltas = {}
    for metric in candidate:
        base_value, cand_value = baseline[metric], candidate[metric]
        # Direction-aware: throughput-like soft metrics improve when they
        # increase; every other metric is latency-like (lower is better).
        if metric in policy.higher_better_metrics:
            deltas[metric] = (cand_value - base_value) / base_value * 100
        else:
            deltas[metric] = (base_value - cand_value) / base_value * 100
        if metric in policy.hard_regression_metrics \
                and deltas[metric] <= -policy.min_e2e_gain_pct:
            return "PERFORMANCE_REGRESSION"
    hard_gains = [deltas[m] for m in deltas
                  if m in policy.hard_regression_metrics]
    main_gain = max(hard_gains) if hard_gains else 0.0
    soft_regressions = [m for m in deltas
                        if m in policy.soft_metrics and deltas[m] < 0]
    if micro_regressions:
        return "PERFORMANCE_REGRESSION"
    if main_gain >= policy.min_e2e_gain_pct and soft_regressions:
        return "PERFORMANCE_TRADEOFF"
    if main_gain >= policy.min_e2e_gain_pct:
        if micro_win:
            return "SUCCESS"
        # L3 did not win but e2e did: contradictory evidence.
        return "INCONCLUSIVE"
    if soft_regressions and (main_gain > 0 or micro_win):
        return "PERFORMANCE_TRADEOFF"
    if micro_win:
        return "MICROBENCHMARK_WIN_NO_E2E_GAIN"
    return "INCONCLUSIVE"


def status_triplet(optimization_status, executed, evaluation_passed):
    """Three-dimensional result kept from C-1."""
    execution = {True: "executed", False: "rolled_back"}.get(
        executed, "not_executed") if optimization_status in (
        "SUCCESS", "PERFORMANCE_REGRESSION") else "executed"
    return {"execution_status": execution,
            "evaluation_status": "passed" if evaluation_passed else "failed",
            "optimization_status": optimization_status}

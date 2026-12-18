"""Commit C4-02.5: the independent acceptance engine, hardened.

Evidence contract (per level):
    {"candidate_identity_sha256": <manifest identity>, "attempt": <int>,
     "execution_status": "succeeded"|"failed"|"not_run"|"missing",
     "workload_sha256": <str, L2/L3/L4>, ...level payload...}

Judgment semantics:
- a level record whose identity/attempt does not match the manifest, whose
  execution_status is not "succeeded", or whose payload is malformed, is
  treated as NOT VALID EVIDENCE -> INCONCLUSIVE (missing evidence is never
  conflated with an executed failure);
- only a genuinely executed failure produces BUILD/UNIT/CORRECTNESS
  failure verdicts; `passed` fields must be real booleans;
- metric names follow the REAL benchmark artifacts (output_throughput,
  p99_ttft_ms, p99_e2el_ms, ...); required metrics absent -> INCONCLUSIVE;
- L2/L3/L4 baseline and candidate arms must share one workload_sha256;
- L3 evidence must come from a formal (paired) run - exploratory presets
  are rejected; only registered scenarios are consumed.
Level priority stays fixed: L1 -> L2 -> L3 -> L4.
"""
import math

from evaluation.acceptance_schema import CandidateManifest

# Metrics of the real vllm bench serve artifacts, with their direction.
HIGHER_BETTER = {"output_throughput", "request_throughput"}
REQUIRED_E2E_METRICS = ("output_throughput", "p99_ttft_ms", "p99_e2el_ms")


def _finite_positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _valid_level(record, manifest, identity):
    """A level record is valid evidence only when it was executed under the
    SAME candidate identity + attempt and finished successfully."""
    if not isinstance(record, dict):
        return False
    if record.get("candidate_identity_sha256") != identity:
        return False
    if record.get("attempt") != manifest.attempt:
        return False
    return record.get("execution_status") == "succeeded"


def _passed(record):
    """True only for a genuinely executed, boolean-passed check."""
    return isinstance(record, dict) and record.get("passed") is True


def judge(evidence, manifest, policy):
    """Return one of the eight optimization states for the recorded
    evidence of `manifest`."""
    identity = manifest.identity_sha256()
    if evidence.get("candidate_identity_sha256") != identity \
            or evidence.get("attempt") != manifest.attempt:
        return "INCONCLUSIVE"
    build = evidence.get("build")
    if not _valid_level(build, manifest, identity):
        return "INCONCLUSIVE" if build is None or not isinstance(
            build, dict) else (
            "INCONCLUSIVE" if build.get("execution_status") != "failed"
            else "BUILD_FAILURE")
    if not _passed(build):
        return "INCONCLUSIVE"
    unit = evidence.get("unit_tests")
    if not _valid_level(unit, manifest, identity):
        return "INCONCLUSIVE" if unit is None or not isinstance(
            unit, dict) else (
            "INCONCLUSIVE" if unit.get("execution_status") != "failed"
            else "UNIT_TEST_FAILURE")
    if not _passed(unit):
        return "INCONCLUSIVE"
    correctness = evidence.get("correctness")
    if not _valid_level(correctness, manifest, identity):
        return "INCONCLUSIVE" if correctness is None or not isinstance(
            correctness, dict) else (
            "INCONCLUSIVE" if correctness.get("execution_status") != "failed"
            else "CORRECTNESS_FAILURE")
    if not (isinstance(correctness.get("golden_passed"), bool)
            and isinstance(correctness.get("model_output_passed"), bool)):
        return "INCONCLUSIVE"
    if not correctness["golden_passed"] \
            or not correctness["model_output_passed"]:
        return "CORRECTNESS_FAILURE"
    micro = evidence.get("microbenchmark")
    micro_results = {}
    if micro is not None:
        if not _valid_level(micro, manifest, identity):
            if isinstance(micro, dict) \
                    and micro.get("execution_status") == "failed":
                return "CORRECTNESS_FAILURE" \
                    if not micro.get("golden_passed", True) \
                    else "INCONCLUSIVE"
            return "INCONCLUSIVE"
        if micro.get("preset") != "formal":
            return "INCONCLUSIVE"  # exploratory runs cannot justify verdicts
        workload = micro.get("workload_sha256")
        if not isinstance(workload, str) or not workload:
            return "INCONCLUSIVE"
        results = micro.get("results") or {}
        for scenario, record in results.items():
            if scenario not in policy.registered_scenarios \
                    or not isinstance(record, dict):
                return "INCONCLUSIVE"
            improvement = record.get("improvement_pct")
            if not isinstance(improvement, (int, float)) \
                    or isinstance(improvement, bool) \
                    or not math.isfinite(improvement) \
                    or not _finite_positive(record.get("median_ns")):
                return "INCONCLUSIVE"
            micro_results[scenario] = record
    micro_wins = {scenario: record["improvement_pct"]
                  >= policy.micro_thresholds.get(scenario, 3.5)
                  for scenario, record in micro_results.items()}
    micro_win = bool(micro_wins) and any(micro_wins.values())
    micro_regressions = [scenario for scenario, record
                         in micro_results.items()
                         if record["improvement_pct"]
                         <= -policy.micro_thresholds.get(scenario, 3.5)]
    e2e = evidence.get("e2e")
    if e2e is None or not isinstance(e2e, dict) or not e2e:
        if micro_regressions:
            return "PERFORMANCE_REGRESSION"
        return "INCONCLUSIVE"
    if not _valid_level(e2e, manifest, identity):
        return "INCONCLUSIVE"
    if e2e.get("reused"):
        # A dedup-reused result is not an independent measurement pair.
        return "INCONCLUSIVE"
    loads = e2e.get("loads")
    if loads:
        # Per-load judgment (C4-06): each load validates its OWN workload
        # identity (a vs ap must match; different loads may differ). A gain
        # must hold in EVERY load (min across loads); a regression in ANY
        # load is a regression.
        per_load = []
        for _load_name, rec in sorted(loads.items()):
            if not isinstance(rec, dict):
                return "INCONCLUSIVE"
            base = rec.get("baseline") or {}
            cand = rec.get("candidate") or {}
            if not isinstance(base, dict) or not isinstance(cand, dict) \
                    or set(base) != set(cand) or not cand:
                return "INCONCLUSIVE"
            for metric in REQUIRED_E2E_METRICS:
                if metric not in cand:
                    return "INCONCLUSIVE"
            wl_b = rec.get("baseline_workload_sha256")
            wl_c = rec.get("candidate_workload_sha256")
            if not isinstance(wl_b, str) or not wl_b \
                    or not isinstance(wl_c, str) or not wl_c or wl_b != wl_c:
                return "INCONCLUSIVE"
            load_deltas = {}
            for metric in cand:
                base_value, cand_value = base[metric], cand[metric]
                if not _finite_positive(base_value) \
                        or not _finite_positive(cand_value):
                    return "INCONCLUSIVE"
                if metric in policy.higher_better_metrics:
                    load_deltas[metric] = \
                        (cand_value - base_value) / base_value * 100
                else:
                    load_deltas[metric] = \
                        (base_value - cand_value) / base_value * 100
                if metric in policy.hard_regression_metrics \
                        and load_deltas[metric] \
                        <= -policy.e2e_regression_tolerance_pct:
                    return "PERFORMANCE_REGRESSION"
            per_load.append(load_deltas)
        if not per_load:
            return "INCONCLUSIVE"
        deltas = {metric: min(d[metric] for d in per_load)
                  for metric in per_load[0]}
    else:
        baseline, candidate = e2e.get("baseline") or {}, \
            e2e.get("candidate") or {}
        if not isinstance(baseline, dict) or not isinstance(candidate, dict):
            return "INCONCLUSIVE"
        if set(baseline) != set(candidate) or not candidate:
            return "INCONCLUSIVE"
        for metric in REQUIRED_E2E_METRICS:
            if metric not in candidate:
                return "INCONCLUSIVE"
        # Workload identity is MANDATORY on both arms and must be identical.
        base_wl = e2e.get("baseline_workload_sha256")
        cand_wl = e2e.get("candidate_workload_sha256")
        if not isinstance(base_wl, str) or not base_wl \
                or not isinstance(cand_wl, str) or not cand_wl \
                or base_wl != cand_wl:
            return "INCONCLUSIVE"
        deltas = {}
        for metric in candidate:
            base_value, cand_value = baseline[metric], candidate[metric]
            if not _finite_positive(base_value) \
                    or not _finite_positive(cand_value):
                return "INCONCLUSIVE"
            if metric in policy.higher_better_metrics:
                deltas[metric] = (cand_value - base_value) / base_value * 100
            else:
                deltas[metric] = (base_value - cand_value) / base_value * 100
            # Regression tolerance is INDEPENDENT of the gain threshold.
            if metric in policy.hard_regression_metrics \
                    and deltas[metric] \
                    <= -policy.e2e_regression_tolerance_pct:
                return "PERFORMANCE_REGRESSION"
    hard_gains = [deltas[m] for m in deltas
                  if m in policy.hard_regression_metrics]
    main_gain = max(hard_gains) if hard_gains else 0.0
    soft_regressions = [m for m in deltas
                        if m in policy.soft_metrics and deltas[m] < 0]
    if micro_regressions:
        verdict = "PERFORMANCE_REGRESSION"
    elif main_gain >= policy.min_e2e_gain_pct and soft_regressions:
        verdict = "PERFORMANCE_TRADEOFF"
    elif main_gain >= policy.min_e2e_gain_pct:
        verdict = "SUCCESS" if micro_win else "INCONCLUSIVE"
    elif soft_regressions and (main_gain > 0 or micro_win):
        verdict = "PERFORMANCE_TRADEOFF"
    elif micro_win:
        verdict = "MICROBENCHMARK_WIN_NO_E2E_GAIN"
    else:
        verdict = "INCONCLUSIVE"
    # A/A reference runs can never justify a win; force INCONCLUSIVE while
    # the full judgment still runs for false-positive statistics.
    if evidence.get("reference_run") is True and verdict in (
            "SUCCESS", "MICROBENCHMARK_WIN_NO_E2E_GAIN",
            "PERFORMANCE_TRADEOFF"):
        return "INCONCLUSIVE"
    return verdict


def status_triplet(optimization_status, executed, evaluation_passed):
    """Three-dimensional result kept from C-1 (lowercase protocol)."""
    execution = {True: "executed", False: "rolled_back"}.get(
        executed, "not_executed") if optimization_status in (
        "SUCCESS", "PERFORMANCE_REGRESSION") else "executed"
    return {"execution_status": execution,
            "evaluation_status": "passed" if evaluation_passed else "failed",
            "optimization_status": optimization_status.lower()}

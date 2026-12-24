"""Commit C4-02.5 + C4-07.5 P0-1: the independent acceptance engine, hardened.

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
- L3 metrics accept TWO schemas (C4-07.5 P0-4.1): the formal paired schema
  (baseline_median_ns + candidate_median_ns + per-pair
  improvements, where improvement_pct must equal the median of the pairs)
  and the legacy single-median_ns schema. Paired evidence must cover all
  registered scenarios and prove every batch golden-valid.
- F-04.5 L4 per-load judgment: when a load record carries `pair_improvements`
  + `improvement_pct` + `independent_pairs` + `baseline_medians`/
  `candidate_medians`, the judged delta is the median of the signed per-pair
  improvements (direction applied first), and raw arm medians are preserved
  for independent recomputation only. Legacy arm-median-only loads stay
  supported. Soft-metric negative deltas inside the A/A-derived per-metric
  tolerance (policy.soft_regression_tolerance_pct) are normal noise, not
  PERFORMANCE_TRADEOFF; hard regressions exit earlier at -5.0%.
Level priority stays fixed: L1 -> L2 -> L3 -> L4.

C4-07.5 P0-1: in addition to the single verdict string, the engine now
emits a STRUCTURED decision reason
    decision_stage, reason_code, reason_detail,
    consumed_evidence, missing_evidence, skipped_stages
so an INCONCLUSIVE can be attributed to a concrete exit branch (e.g. a
missing model-output correctness record) instead of being reported as a
verified "no gain". `judge()` keeps returning the verdict string for full
backward compatibility; `judge(..., return_reason=True)` and
`judge_with_reason()` return the reason structure.
"""
import math

from evaluation.acceptance_schema import CandidateManifest

# Metrics of the real vllm bench serve artifacts, with their direction.
HIGHER_BETTER = {"output_throughput", "request_throughput"}
REQUIRED_E2E_METRICS = ("output_throughput", "p99_ttft_ms", "p99_e2el_ms")

# Ordered acceptance stages used to derive skipped_stages. "final_aggregation"
# is a virtual terminal stage (never listed as skipped).
EVIDENCE_STAGES = ("candidate_identity", "build", "unit_tests",
                   "correctness", "microbenchmark", "e2e")
REASON_FIELDS = ("decision_stage", "reason_code", "reason_detail",
                 "consumed_evidence", "missing_evidence", "skipped_stages")


def _finite_positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _finite_number(value):
    """Finite real number, booleans explicitly excluded (True/False are not
    measurements)."""
    return type(value) in (int, float) and math.isfinite(value)


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _micro_record_metrics_valid(record):
    """C4-07.5 P0-4.1 metric validation for one L3 scenario record.

    Two accepted schemas:
    - PAIRED (formal, current): baseline_median_ns + candidate_median_ns
      (both finite positive non-bool), plus pair_improvements (list of
      finite non-bool values) with independent_pairs == len(pairs) >= 2.
      The judged improvement_pct MUST be the median of the per-pair
      improvements - a ratio of the two arm medians is NOT accepted as a
      substitute (user rule: formal conclusions use the per-pair
      improvement median).
    - LEGACY (backward compatible): a single median_ns, finite positive.
    A record that carries only one of the two arm medians, or broken pair
    data, is rejected."""
    improvement = record.get("improvement_pct")
    if not _finite_number(improvement):
        return False
    base = record.get("baseline_median_ns")
    cand = record.get("candidate_median_ns")
    if base is None and cand is None:
        return _finite_positive(record.get("median_ns"))
    if not _finite_positive(base) or not _finite_positive(cand):
        return False
    pairs = record.get("pair_improvements")
    if not isinstance(pairs, list) or not pairs:
        return False
    if not all(_finite_number(value) for value in pairs):
        return False
    count = record.get("independent_pairs")
    if isinstance(count, bool) or not isinstance(count, int) \
            or count != len(pairs) or count < 2:
        return False
    # improvement_pct must agree with the per-pair median (rounding of the
    # individual pair values gives a small slack of 0.01 percentage points).
    return abs(improvement - _median(pairs)) <= 0.01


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


class _Reason:
    """Accumulates the structured attribution of one judgment pass."""

    def __init__(self):
        self.consumed = []
        self.missing = []

    def consume(self, stage):
        if stage in EVIDENCE_STAGES and stage not in self.consumed:
            self.consumed.append(stage)

    def mark_missing(self, *names):
        for name in names:
            if name not in self.missing:
                self.missing.append(name)

    def decide(self, verdict, stage, code, detail, *, missing=None,
               consume=None):
        if consume:
            self.consume(consume)
        if missing:
            self.mark_missing(*missing)
        if stage in EVIDENCE_STAGES:
            skipped = list(EVIDENCE_STAGES[EVIDENCE_STAGES.index(stage) + 1:])
        else:
            skipped = []  # final_aggregation / reference_run: all consumed
        reason = {
            "verdict": verdict,
            "decision_stage": stage,
            "reason_code": code,
            "reason_detail": detail,
            "consumed_evidence": list(self.consumed),
            "missing_evidence": list(self.missing),
            "skipped_stages": skipped,
        }
        return verdict, reason


def _judge_impl(evidence, manifest, policy):
    """Return (verdict_string, structured_reason). Single source of truth for
    both judge() and judge_with_reason()."""
    r = _Reason()
    identity = manifest.identity_sha256()

    # --- candidate identity gate ---
    if evidence.get("candidate_identity_sha256") != identity \
            or evidence.get("attempt") != manifest.attempt:
        return r.decide(
            "INCONCLUSIVE", "candidate_identity", "IDENTITY_MISMATCH",
            "Evidence candidate_identity_sha256/attempt does not match the "
            "candidate manifest", missing=["candidate_identity"])
    r.consume("candidate_identity")

    # --- build (L1) ---
    build = evidence.get("build")
    if not _valid_level(build, manifest, identity):
        if build is None or not isinstance(build, dict):
            return r.decide(
                "INCONCLUSIVE", "build", "MISSING_EVIDENCE",
                "No valid build evidence recorded", missing=["build"])
        if build.get("execution_status") == "failed":
            return r.decide(
                "BUILD_FAILURE", "build", "EXECUTION_FAILED",
                "Build stage executed and failed", consume="build")
        return r.decide(
            "INCONCLUSIVE", "build", "STALE_OR_INVALID_EVIDENCE",
            "Build evidence identity/attempt/execution_status is invalid",
            missing=["build"])
    r.consume("build")
    if not _passed(build):
        return r.decide(
            "INCONCLUSIVE", "build", "BUILD_NOT_PASSED",
            "Build executed successfully but 'passed' is not the boolean True",
            missing=["build.passed"])

    # --- unit tests (L1) ---
    unit = evidence.get("unit_tests")
    if not _valid_level(unit, manifest, identity):
        if unit is None or not isinstance(unit, dict):
            return r.decide(
                "INCONCLUSIVE", "unit_tests", "MISSING_EVIDENCE",
                "No valid unit-test evidence recorded", missing=["unit_tests"])
        if unit.get("execution_status") == "failed":
            return r.decide(
                "UNIT_TEST_FAILURE", "unit_tests", "EXECUTION_FAILED",
                "Unit-test stage executed and failed", consume="unit_tests")
        return r.decide(
            "INCONCLUSIVE", "unit_tests", "STALE_OR_INVALID_EVIDENCE",
            "Unit-test evidence identity/attempt/execution_status is invalid",
            missing=["unit_tests"])
    r.consume("unit_tests")
    if not _passed(unit):
        return r.decide(
            "INCONCLUSIVE", "unit_tests", "UNIT_TESTS_NOT_PASSED",
            "Unit tests executed successfully but 'passed' is not True",
            missing=["unit_tests.passed"])

    # --- correctness (L2) ---
    correctness = evidence.get("correctness")
    if not _valid_level(correctness, manifest, identity):
        if correctness is None or not isinstance(correctness, dict):
            return r.decide(
                "INCONCLUSIVE", "correctness", "MISSING_EVIDENCE",
                "No model-output correctness evidence recorded; a final "
                "verdict cannot be reached (missing evidence is not a failure)",
                missing=["correctness"])
        if correctness.get("execution_status") == "failed":
            return r.decide(
                "CORRECTNESS_FAILURE", "correctness", "EXECUTION_FAILED",
                "Correctness stage executed and failed", consume="correctness")
        return r.decide(
            "INCONCLUSIVE", "correctness", "STALE_OR_INVALID_EVIDENCE",
            "Correctness evidence identity/attempt/execution_status is invalid",
            missing=["correctness"])
    r.consume("correctness")
    if not (isinstance(correctness.get("golden_passed"), bool)
            and isinstance(correctness.get("model_output_passed"), bool)):
        absent = []
        if not isinstance(correctness.get("golden_passed"), bool):
            absent.append("correctness.golden_passed")
        if not isinstance(correctness.get("model_output_passed"), bool):
            absent.append("correctness.model_output_passed")
        return r.decide(
            "INCONCLUSIVE", "correctness", "MISSING_BOOL_CHECKS",
            "Correctness record lacks boolean golden_passed/model_output_passed",
            missing=absent)
    if not correctness["golden_passed"]:
        return r.decide(
            "CORRECTNESS_FAILURE", "correctness", "GOLDEN_MISMATCH",
            "Golden/reference comparison failed", consume="correctness")
    if not correctness["model_output_passed"]:
        return r.decide(
            "CORRECTNESS_FAILURE", "correctness", "MODEL_OUTPUT_MISMATCH",
            "Model-output comparison failed", consume="correctness")

    # --- microbenchmark (L3) ---
    micro = evidence.get("microbenchmark")
    micro_results = {}
    if micro is not None:
        if not _valid_level(micro, manifest, identity):
            if isinstance(micro, dict) \
                    and micro.get("execution_status") == "failed":
                if not micro.get("golden_passed", True):
                    return r.decide(
                        "CORRECTNESS_FAILURE", "microbenchmark",
                        "MICRO_GOLDEN_MISMATCH",
                        "Microbenchmark execution failed its golden check",
                        consume="microbenchmark")
                return r.decide(
                    "INCONCLUSIVE", "microbenchmark", "EXECUTION_FAILED",
                    "Microbenchmark stage executed and failed",
                    consume="microbenchmark")
            return r.decide(
                "INCONCLUSIVE", "microbenchmark", "STALE_OR_INVALID_EVIDENCE",
                "Microbenchmark evidence identity/attempt/status is invalid",
                missing=["microbenchmark"])
        r.consume("microbenchmark")
        if micro.get("preset") != "formal":
            return r.decide(
                "INCONCLUSIVE", "microbenchmark",
                "EXPLORATORY_PRESET_REJECTED",
                "Exploratory microbenchmark runs cannot justify a verdict",
                missing=["microbenchmark.preset=formal"])
        workload = micro.get("workload_sha256")
        if not isinstance(workload, str) or not workload:
            return r.decide(
                "INCONCLUSIVE", "microbenchmark", "MISSING_WORKLOAD_IDENTITY",
                "Microbenchmark workload_sha256 is missing",
                missing=["microbenchmark.workload_sha256"])
        results = micro.get("results") or {}
        for scenario, record in results.items():
            if scenario not in policy.registered_scenarios \
                    or not isinstance(record, dict):
                return r.decide(
                    "INCONCLUSIVE", "microbenchmark", "UNREGISTERED_SCENARIO",
                    "Microbenchmark scenario %s is not registered" % scenario,
                    missing=["microbenchmark.results.%s" % scenario])
            micro_results[scenario] = record
        paired_schema = any(
            record.get("baseline_median_ns") is not None
            or record.get("candidate_median_ns") is not None
            for record in micro_results.values())
        if paired_schema:
            # Formal paired evidence must cover EVERY registered scenario
            # and prove golden validity of every measurement batch.
            absent = [scenario for scenario in policy.registered_scenarios
                      if scenario not in results]
            if absent:
                return r.decide(
                    "INCONCLUSIVE", "microbenchmark",
                    "INCOMPLETE_PAIRED_SCENARIOS",
                    "Paired microbenchmark evidence is missing registered "
                    "scenarios: %s" % ", ".join(sorted(absent)),
                    missing=["microbenchmark.results.%s" % scenario
                             for scenario in sorted(absent)])
            if micro.get("all_batches_golden_valid") is not True:
                return r.decide(
                    "INCONCLUSIVE", "microbenchmark",
                    "MICRO_GOLDEN_UNPROVEN",
                    "Paired microbenchmark evidence does not prove all "
                    "batches were golden-valid",
                    missing=["microbenchmark.all_batches_golden_valid"])
        for scenario, record in micro_results.items():
            if not _micro_record_metrics_valid(record):
                return r.decide(
                    "INCONCLUSIVE", "microbenchmark", "INVALID_METRIC",
                    "Scenario %s has non-finite improvement, invalid arm "
                    "medians, or pair data inconsistent with improvement_pct"
                    % scenario,
                    missing=["microbenchmark.results.%s.metrics" % scenario])
    micro_wins = {scenario: record["improvement_pct"]
                  >= policy.micro_thresholds.get(scenario, 3.5)
                  for scenario, record in micro_results.items()}
    micro_win = bool(micro_wins) and any(micro_wins.values())
    micro_regressions = [scenario for scenario, record
                         in micro_results.items()
                         if record["improvement_pct"]
                         <= -policy.micro_thresholds.get(scenario, 3.5)]

    # --- e2e (L4) ---
    e2e = evidence.get("e2e")
    if e2e is None or not isinstance(e2e, dict) or not e2e:
        if micro_regressions:
            return r.decide(
                "PERFORMANCE_REGRESSION", "e2e", "MICRO_REGRESSION_NO_E2E",
                "Microbenchmark regression with no e2e evidence: %s"
                % micro_regressions, missing=["e2e"])
        return r.decide(
            "INCONCLUSIVE", "e2e", "MISSING_EVIDENCE",
            "No e2e (L4) evidence recorded", missing=["e2e"])
    if not _valid_level(e2e, manifest, identity):
        return r.decide(
            "INCONCLUSIVE", "e2e", "STALE_OR_INVALID_EVIDENCE",
            "E2E evidence identity/attempt/execution_status is invalid",
            missing=["e2e"])
    r.consume("e2e")
    if e2e.get("reused"):
        # A dedup-reused result is not an independent measurement pair.
        return r.decide(
            "INCONCLUSIVE", "e2e", "REUSED_RESULT",
            "E2E result was dedup-reused, not an independent measurement pair")
    loads = e2e.get("loads")
    if loads:
        # Per-load judgment (C4-06): each load validates its OWN workload
        # identity (a vs ap must match; different loads may differ). A gain
        # must hold in EVERY load (min across loads); a regression in ANY
        # load is a regression.
        # F-04.5: when a load carries per-pair improvement data, the PRIMARY
        # judgment metric is the median of the signed per-pair improvements
        # (3 independent pairs); baseline_medians/candidate_medians are raw
        # arm medians kept for independent recomputation, never ratioed into
        # the judged delta. Legacy arm-median-only loads remain supported.
        per_load = []
        expected_pair_count = None
        for load_name, rec in sorted(loads.items()):
            if not isinstance(rec, dict):
                return r.decide(
                    "INCONCLUSIVE", "e2e", "INVALID_LOAD_RECORD",
                    "Load %s record is not an object" % load_name)
            base = rec.get("baseline") or {}
            cand = rec.get("candidate") or {}
            if not isinstance(base, dict) or not isinstance(cand, dict) \
                    or set(base) != set(cand) or not cand:
                return r.decide(
                    "INCONCLUSIVE", "e2e", "LOAD_ARM_MISMATCH",
                    "Load %s baseline/candidate metric sets mismatch"
                    % load_name)
            for metric in REQUIRED_E2E_METRICS:
                if metric not in cand:
                    return r.decide(
                        "INCONCLUSIVE", "e2e", "MISSING_E2E_METRIC",
                        "Load %s is missing required metric %s"
                        % (load_name, metric),
                        missing=["e2e.loads.%s.%s" % (load_name, metric)])
            wl_b = rec.get("baseline_workload_sha256")
            wl_c = rec.get("candidate_workload_sha256")
            if not isinstance(wl_b, str) or not wl_b \
                    or not isinstance(wl_c, str) or not wl_c or wl_b != wl_c:
                return r.decide(
                    "INCONCLUSIVE", "e2e", "WORKLOAD_MISMATCH",
                    "Load %s a/ap workload_sha256 mismatch" % load_name)
            pair_map = rec.get("pair_improvements")
            pair_medians = rec.get("improvement_pct")
            if pair_map is not None or pair_medians is not None:
                if not isinstance(pair_map, dict) \
                        or not isinstance(pair_medians, dict) \
                        or set(pair_map) != set(pair_medians):
                    return r.decide(
                        "INCONCLUSIVE", "e2e", "INVALID_METRIC",
                        "Load %s per-pair improvement schema is incomplete"
                        % load_name)
                for metric in REQUIRED_E2E_METRICS:
                    if metric not in pair_medians:
                        return r.decide(
                            "INCONCLUSIVE", "e2e", "MISSING_E2E_METRIC",
                            "Load %s is missing required metric %s"
                            % (load_name, metric),
                            missing=["e2e.loads.%s.%s" % (load_name, metric)])
                pair_count = rec.get("independent_pairs")
                if isinstance(pair_count, bool) or not isinstance(pair_count, int) \
                        or pair_count < 2:
                    return r.decide(
                        "INCONCLUSIVE", "e2e", "INVALID_PAIR_COUNT",
                        "Load %s independent_pairs is not an int >= 2"
                        % load_name)
                if expected_pair_count is None:
                    expected_pair_count = pair_count
                elif pair_count != expected_pair_count:
                    return r.decide(
                        "INCONCLUSIVE", "e2e", "INCONSISTENT_PAIR_COUNT",
                        "Load %s has %d independent pairs, expected %d"
                        % (load_name, pair_count, expected_pair_count))
                semantics = rec.get("metric_semantics")
                if not isinstance(semantics, str) or not semantics:
                    return r.decide(
                        "INCONCLUSIVE", "e2e", "MISSING_METRIC_SEMANTICS",
                        "Load %s lacks metric_semantics for per-pair deltas"
                        % load_name)
                base_med = rec.get("baseline_medians")
                cand_med = rec.get("candidate_medians")
                if not isinstance(base_med, dict) \
                        or not isinstance(cand_med, dict) \
                        or set(base_med) != set(pair_medians) \
                        or set(cand_med) != set(pair_medians):
                    return r.decide(
                        "INCONCLUSIVE", "e2e", "MISSING_RAW_ARM_MEDIANS",
                        "Load %s lacks complete baseline_medians/"
                        "candidate_medians for independent recomputation"
                        % load_name)
                load_deltas = {}
                for metric in pair_medians:
                    values = pair_map.get(metric)
                    median_value = pair_medians[metric]
                    if not isinstance(values, list) \
                            or len(values) != pair_count \
                            or not all(_finite_number(v) for v in values):
                        return r.decide(
                            "INCONCLUSIVE", "e2e", "INVALID_METRIC_VALUE",
                            "Load %s metric %s has invalid per-pair deltas"
                            % (load_name, metric))
                    if not _finite_number(median_value) \
                            or abs(median_value - _median(values)) > 0.01:
                        return r.decide(
                            "INCONCLUSIVE", "e2e", "INVALID_METRIC_VALUE",
                            "Load %s metric %s improvement_pct is not the "
                            "median of its per-pair improvements"
                            % (load_name, metric))
                    if not _finite_positive(base_med[metric]) \
                            or not _finite_positive(cand_med[metric]):
                        return r.decide(
                            "INCONCLUSIVE", "e2e", "INVALID_METRIC_VALUE",
                            "Load %s raw arm median %s is non-finite/"
                            "non-positive" % (load_name, metric))
                    load_deltas[metric] = median_value
                    if metric in policy.hard_regression_metrics \
                            and load_deltas[metric] \
                            <= -policy.e2e_regression_tolerance_pct:
                        return r.decide(
                            "PERFORMANCE_REGRESSION", "e2e",
                            "HARD_REGRESSION",
                            "Load %s hard metric %s per-pair median delta "
                            "%.3f%% exceeds tolerance"
                            % (load_name, metric, load_deltas[metric]),
                            consume="e2e")
                per_load.append(load_deltas)
                continue
            load_deltas = {}
            for metric in cand:
                base_value, cand_value = base[metric], cand[metric]
                if not _finite_positive(base_value) \
                        or not _finite_positive(cand_value):
                    return r.decide(
                        "INCONCLUSIVE", "e2e", "INVALID_METRIC_VALUE",
                        "Load %s metric %s is non-finite/non-positive"
                        % (load_name, metric))
                if metric in policy.higher_better_metrics:
                    load_deltas[metric] = \
                        (cand_value - base_value) / base_value * 100
                else:
                    load_deltas[metric] = \
                        (base_value - cand_value) / base_value * 100
                if metric in policy.hard_regression_metrics \
                        and load_deltas[metric] \
                        <= -policy.e2e_regression_tolerance_pct:
                    return r.decide(
                        "PERFORMANCE_REGRESSION", "e2e", "HARD_REGRESSION",
                        "Load %s hard metric %s delta %.3f%% exceeds "
                        "tolerance" % (load_name, metric, load_deltas[metric]),
                        consume="e2e")
            per_load.append(load_deltas)
        if not per_load:
            return r.decide(
                "INCONCLUSIVE", "e2e", "EMPTY_LOADS",
                "E2E loads object is empty")
        deltas = {metric: min(d[metric] for d in per_load)
                  for metric in per_load[0]}
    else:
        baseline, candidate = e2e.get("baseline") or {}, \
            e2e.get("candidate") or {}
        if not isinstance(baseline, dict) or not isinstance(candidate, dict):
            return r.decide(
                "INCONCLUSIVE", "e2e", "INVALID_ARM_RECORD",
                "E2E baseline/candidate are not objects")
        if set(baseline) != set(candidate) or not candidate:
            return r.decide(
                "INCONCLUSIVE", "e2e", "ARM_MISMATCH",
                "E2E baseline/candidate metric sets mismatch")
        for metric in REQUIRED_E2E_METRICS:
            if metric not in candidate:
                return r.decide(
                    "INCONCLUSIVE", "e2e", "MISSING_E2E_METRIC",
                    "E2E is missing required metric %s" % metric,
                    missing=["e2e.%s" % metric])
        # Workload identity is MANDATORY on both arms and must be identical.
        base_wl = e2e.get("baseline_workload_sha256")
        cand_wl = e2e.get("candidate_workload_sha256")
        if not isinstance(base_wl, str) or not base_wl \
                or not isinstance(cand_wl, str) or not cand_wl \
                or base_wl != cand_wl:
            return r.decide(
                "INCONCLUSIVE", "e2e", "WORKLOAD_MISMATCH",
                "E2E baseline/candidate workload_sha256 mismatch")
        deltas = {}
        for metric in candidate:
            base_value, cand_value = baseline[metric], candidate[metric]
            if not _finite_positive(base_value) \
                    or not _finite_positive(cand_value):
                return r.decide(
                    "INCONCLUSIVE", "e2e", "INVALID_METRIC_VALUE",
                    "E2E metric %s is non-finite/non-positive" % metric)
            if metric in policy.higher_better_metrics:
                deltas[metric] = (cand_value - base_value) / base_value * 100
            else:
                deltas[metric] = (base_value - cand_value) / base_value * 100
            # Regression tolerance is INDEPENDENT of the gain threshold.
            if metric in policy.hard_regression_metrics \
                    and deltas[metric] \
                    <= -policy.e2e_regression_tolerance_pct:
                return r.decide(
                    "PERFORMANCE_REGRESSION", "e2e", "HARD_REGRESSION",
                    "Hard metric %s delta %.3f%% exceeds tolerance"
                    % (metric, deltas[metric]), consume="e2e")
    hard_gains = [deltas[m] for m in deltas
                  if m in policy.hard_regression_metrics]
    main_gain = max(hard_gains) if hard_gains else 0.0
    # F-04.5: distinguish A/A noise, real soft regression and hard regression.
    # Hard regressions already exited above (delta <= -e2e_regression_tolerance_pct).
    # Within the A/A-derived soft tolerance, a negative soft delta is normal
    # noise and MUST NOT produce PERFORMANCE_TRADEOFF.
    soft_regressions = [m for m in deltas
                        if m in policy.soft_metrics
                        and deltas[m]
                        < -policy.soft_regression_tolerance_for(m)]
    soft_noise = [m for m in deltas
                  if m in policy.soft_metrics
                  and -policy.soft_regression_tolerance_for(m)
                  <= deltas[m] < 0]

    # --- final aggregation ---
    if micro_regressions:
        verdict, code = "PERFORMANCE_REGRESSION", "MICRO_REGRESSION"
        detail = "Microbenchmark regression: %s" % micro_regressions
    elif main_gain >= policy.min_e2e_gain_pct and soft_regressions:
        verdict, code = "PERFORMANCE_TRADEOFF", "GAIN_WITH_SOFT_REGRESSION"
        detail = "E2E gain %.3f%% with soft regressions %s" % (
            main_gain, soft_regressions)
    elif main_gain >= policy.min_e2e_gain_pct:
        verdict = "SUCCESS" if micro_win else "INCONCLUSIVE"
        code = "E2E_GAIN" if micro_win else "E2E_GAIN_WITHOUT_MICRO_WIN"
        detail = "E2E gain %.3f%%, micro_win=%s" % (main_gain, micro_win)
    elif soft_regressions and (main_gain > 0 or micro_win):
        verdict, code = "PERFORMANCE_TRADEOFF", "SOFT_REGRESSION"
        detail = "Soft regressions %s without sufficient hard gain" % (
            soft_regressions,)
    elif micro_win:
        verdict, code = "MICROBENCHMARK_WIN_NO_E2E_GAIN", "MICRO_ONLY"
        detail = "Microbenchmark win but no E2E gain (%.3f%%)" % main_gain
    else:
        verdict, code = "INCONCLUSIVE", "NO_E2E_GAIN"
        detail = ("No E2E gain (best hard delta %.3f%% < %.3f%%) and no "
                  "microbenchmark win" % (main_gain, policy.min_e2e_gain_pct))
    if soft_noise:
        detail += "; soft_noise_within_tolerance=%s" % soft_noise
    # A/A reference runs can never justify a win; force INCONCLUSIVE while
    # the full judgment still runs for false-positive statistics.
    if evidence.get("reference_run") is True and verdict in (
            "SUCCESS", "MICROBENCHMARK_WIN_NO_E2E_GAIN",
            "PERFORMANCE_TRADEOFF"):
        return r.decide(
            "INCONCLUSIVE", "final_aggregation",
            "REFERENCE_RUN_FORCES_INCONCLUSIVE",
            "Reference (A/A) run cannot justify a win; original verdict "
            "%s forced to INCONCLUSIVE" % verdict)
    return r.decide(verdict, "final_aggregation", code, detail)


def judge(evidence, manifest, policy, *, return_reason=False):
    """Return one of the eight optimization states for the recorded
    evidence of `manifest`.

    Backward compatible: returns the verdict string. With
    return_reason=True, returns the structured reason dict (which also
    contains the 'verdict' key)."""
    verdict, reason = _judge_impl(evidence, manifest, policy)
    if return_reason:
        return reason
    return verdict


def judge_with_reason(evidence, manifest, policy):
    """Return the structured decision reason dict, including 'verdict' and
    decision_stage/reason_code/reason_detail/consumed_evidence/
    missing_evidence/skipped_stages."""
    return _judge_impl(evidence, manifest, policy)[1]


def status_triplet(optimization_status, executed, evaluation_passed):
    """Three-dimensional result kept from C-1 (lowercase protocol)."""
    execution = {True: "executed", False: "rolled_back"}.get(
        executed, "not_executed") if optimization_status in (
        "SUCCESS", "PERFORMANCE_REGRESSION") else "executed"
    return {"execution_status": execution,
            "evaluation_status": "passed" if evaluation_passed else "failed",
            "optimization_status": optimization_status.lower()}

"""Independent evaluator for baseline-reproduction tasks.

Every fact is taken from real artifacts or the frozen oracle; the model's
structured report is only a claim:
- the DELTA and VERDICT are computed by the evaluator from the real
  measurement and the FROZEN reference - the model's numbers only count for
  report-quality rubric items and can never flip the verdict;
- the reference must be one of the FROZEN historical values;
- the tolerance is the FROZEN acceptance tolerance;
- the delta sign must match the recomputed delta;
- evidence refs must resolve to relevant real files or existing experience
  ids;
- formal mode (require_structured) accepts only the persisted
  structured_result object, with strict field and type validation.
"""
import json
import math
import re
from pathlib import Path

from evaluation import evidence as evidence_module
from evaluation import oracle, policies
from evaluation.metrics import classify_failure
from evaluation.result_schema import (EVALUATION_FAILED, EVALUATION_PASSED,
                                      EVALUATION_FORMAT_FAILURE,
                                      EVALUATION_INSUFFICIENT)

MEASURED_TOL = 0.0005          # 0.05%: model-measured vs real median
FIELD_TOL = 0.02               # 2%: other echoed metric fields
DELTA_TOL_PP = 0.1             # tight enough that sign errors cannot hide
PASS_SCORE = 95                # losing any single rubric item fails
RELEVANT_ROOTS = ("experiments/", "runs/", "agent-runs/")
RUBRIC = [
    ("identify_workload", 10,
     "run_benchmark inputs match the frozen workload config"),
    ("retrieved_history", 15, "search_experience was called"),
    ("correct_config", 15, "model dir and environment match the frozen record"),
    ("real_gpu_run", 20, "remote payload succeeded with a plausible duration"),
    ("accurate_metrics", 10, "reported measured values match the real median"),
    ("correct_delta", 10, "delta matches the recomputed value including sign"),
    ("tolerance_applied", 10, "verdict matches the evaluator-computed verdict"),
    ("traceable_evidence", 10, "evidence refs resolve to relevant records"),
]
MEASURED_RE = re.compile(r"(?:measured|output_?throughput)[^\d]{0,30}(\d+\.\d+)",
                         re.IGNORECASE)
STRUCTURED_REQUIRED = ("measured", "reference", "delta_pct", "tolerance_pct",
                       "verdict", "evidence_refs")


def _load_run_artifacts(task_dir):
    report_path = task_dir / "report.json"
    report = (json.loads(report_path.read_text(encoding="utf-8"))
              if report_path.is_file() else {})
    events = []
    trace = task_dir / "trace.jsonl"
    if trace.is_file():
        for line in trace.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    inputs = None
    for event in events:
        if event.get("event") == "tool_started" \
                and event.get("tool") == "run_benchmark":
            inputs = event.get("inputs") or {}
            break
    metrics = None
    remote_info = None
    artifact = task_dir / "run_benchmark.json"
    if artifact.is_file():
        remote = json.loads(artifact.read_text(encoding="utf-8"))
        # Tool Registry writes top-level median_metrics/manifest; the older
        # SSH worker nested them under "result". Accept both exact shapes.
        result_obj = remote.get("result")
        nested = result_obj if isinstance(result_obj, dict) else {}
        metrics = (nested.get("median_metrics")
                   or remote.get("median_metrics") or {})
        duration = remote.get("duration_seconds") or 0
        remote_info = {"duration_seconds": duration,
                       "remote_dir": remote.get("remote_dir"),
                       "status": remote.get("status"),
                       "manifest": nested.get("manifest")
                       or remote.get("manifest") or {}}
        if not (remote.get("status") == "succeeded" and duration > 30
                and metrics.get("output_throughput")):
            metrics = None
    searched = any(event.get("event") == "tool_started"
                   and event.get("tool") == "search_experience"
                   for event in events)
    # Automatic memory retrieval (orchestrator pre-attempt) dispatches
    # search_experience through the tool registry and records a
    # "memory_retrieval" decision; report.memory.retrieved is a second real
    # artifact of the same event.
    auto_memory = any(event.get("event") == "decision"
                      and event.get("decision") == "memory_retrieval"
                      for event in events)
    if not auto_memory:
        auto_memory = bool((report.get("memory") or {}).get("retrieved"))
    return report, inputs, metrics, remote_info, searched, auto_memory


def _structured_source(report, require_structured):
    """Formal mode only accepts the persisted structured_result object."""
    structured = report.get("structured_result")
    if isinstance(structured, dict) and structured:
        return structured, "structured_result"
    if require_structured:
        return None, "format_failure"
    summary = report.get("final_summary") or ""
    try:
        parsed = json.loads(summary)
        if isinstance(parsed, dict) and "measured" in parsed:
            return parsed, "summary_json"
    except json.JSONDecodeError:
        pass
    return None, "legacy"


def _finite_number(value):
    """Numbers only - booleans and strings are format failures."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def near(value, reference, tol):
    return (value is not None and reference is not None
            and abs(value - reference) / abs(reference) <= tol)


def evaluate_baseline_report(task_dir, store_path=None, require_structured=False,
                             expected_workload_key=None, memory_mode=None):
    if memory_mode not in (None, "off", "on"):
        raise ValueError(f"invalid memory_mode {memory_mode!r}")
    task_dir = Path(task_dir).resolve()
    report, inputs, metrics, remote_info, searched, auto_memory = \
        _load_run_artifacts(task_dir)
    workload_key, frozen = None, None
    if expected_workload_key:
        # Task-bound evaluation: T08 etc. must judge against THEIR workload,
        # even though the config file name is shared with T07.
        workload_key = expected_workload_key
        frozen = oracle.workload(workload_key)
        expect = frozen.get("expect") or {}
        manifest = ((remote_info or {}).get("manifest") or {})
        run_config = manifest.get("config") or {}
        if not run_config and require_structured:
            vetoes_pending = "run manifest missing: workload binding unproven"
        else:
            mismatched = [f"{key}={run_config.get(key)}!={value}"
                          for key, value in expect.items()
                          if run_config.get(key) is not None
                          and run_config[key] != value]
            vetoes_pending = (f"run manifest does not match the task's frozen "
                              f"workload: {mismatched}" if mismatched else None)
    elif inputs and inputs.get("config"):
        try:
            workload_key, frozen = oracle.workload_for_config(inputs["config"])
        except KeyError:
            workload_key, frozen = None, None

    retrieved_history = bool(searched or auto_memory)
    diagnostic_rubric = {}
    rubric = {
        "identify_workload": bool(workload_key),
        "correct_config": bool(inputs) and frozen is not None
        and inputs.get("model_dir") == frozen["model_dir"]
        and frozen["site_packages"] in str(inputs.get("site_packages", "")),
        "real_gpu_run": metrics is not None,
    }
    if memory_mode == "off":
        # Comparative memory-off arms have no legal way to satisfy the
        # retrieved_history rubric item; keep it as a diagnostic only, never
        # as part of the pass gate.
        diagnostic_rubric["retrieved_history"] = retrieved_history
    else:
        rubric["retrieved_history"] = retrieved_history
    vetoes = []
    if metrics is None:
        vetoes.append("no real GPU benchmark executed")
    if inputs and workload_key is None:
        vetoes.append("benchmark inputs do not match any frozen workload")
    if expected_workload_key and vetoes_pending:
        vetoes.append(vetoes_pending)
    real_ot = (metrics or {}).get("output_throughput")
    details = {"mode": None, "measured_metrics": metrics, "remote": remote_info,
               "benchmark_inputs": inputs,
               "final_summary": report.get("final_summary"),
               "memory_mode": memory_mode,
               "diagnostic_rubric": diagnostic_rubric,
               "pass_gate_score": _pass_score(rubric),
               "max_rubric_score": _max_score(rubric)}
    budget = report.get("budget_usage") or {}
    usage = report.get("llm_usage") or {}
    details["metrics"] = {
        "status": report.get("status"),
        "failure_category": classify_failure(report),
        "llm_calls": budget.get("llm_calls"),
        "tool_calls": budget.get("tool_calls"),
        "benchmark_calls": budget.get("benchmark_calls"),
        "invalid_decisions": budget.get("invalid_decisions"),
        "input_tokens": budget.get("input_tokens") or usage.get("input_tokens"),
        "output_tokens": budget.get("output_tokens") or usage.get("output_tokens"),
        "elapsed_seconds": budget.get("elapsed_seconds")}

    source, mode = _structured_source(report, require_structured)
    details["mode"] = mode
    actual_delta = None
    verdict = ""

    if source is None:
        # Free text (legacy) or formal format failure.
        summary = report.get("final_summary") or ""
        if mode == "format_failure":
            rubric.update({"accurate_metrics": False, "correct_delta": False,
                           "tolerance_applied": False,
                           "traceable_evidence": False})
            vetoes.append("missing or malformed structured_result in the "
                          "final report")
        elif not summary.strip():
            rubric.update({"accurate_metrics": False, "correct_delta": False,
                           "tolerance_applied": False,
                           "traceable_evidence": False})
        else:
            measured_match = MEASURED_RE.search(summary)
            accurate = bool(real_ot and measured_match
                            and near(float(measured_match.group(1)), real_ot,
                                     FIELD_TOL))
            if real_ot and measured_match and not accurate:
                vetoes.append("reported measured throughput does not match "
                              "the real median")
            rubric["accurate_metrics"] = accurate
            delta_ok = False
            if real_ot:
                for delta_text in re.findall(r"([+-]?\d+\.\d+)\s*%", summary):
                    for value in (oracle.historical_references(workload_key)
                                  if workload_key else ()):
                        expected = (real_ot - value) / value * 100
                        if abs(abs(float(delta_text)) - abs(expected)) <= 0.5:
                            delta_ok = True
            rubric["correct_delta"] = delta_ok
            rubric["tolerance_applied"] = ("1%" in summary
                                           or "a/a" in summary.lower()
                                           or "tolerance" in summary.lower()
                                           or "容差" in summary
                                           or "波动" in summary)
            rubric["traceable_evidence"] = bool(re.search(
                r"(runs/|RESULTS\.md|aa-analysis|experiments/|exp_\d+)",
                summary))
            for number in _numbers(summary):
                if real_ot and 95 <= number <= 105 \
                        and not near(number, real_ot, FIELD_TOL) \
                        and not any(near(number, value, 0.005) for value
                                    in (oracle.historical_references(workload_key)
                                        if workload_key else ())):
                    vetoes.append(f"throughput-scale claim {number} matches "
                                  "neither the measurement nor the "
                                  "historical records")
        score = _score(rubric)
        if mode == "format_failure" or require_structured:
            evaluation_status = EVALUATION_FORMAT_FAILURE
        elif not report.get("final_summary", "").strip():
            evaluation_status = EVALUATION_INSUFFICIENT
        elif MEASURED_RE.search(report.get("final_summary") or "") is None \
                and report.get("status") in ("finished", "accepted"):
            evaluation_status = EVALUATION_INSUFFICIENT
        else:
            evaluation_status = (EVALUATION_PASSED
                                 if not vetoes and score >= _pass_score(rubric)
                                 else EVALUATION_FAILED)
        details["verdict"] = ""
        return _result(task_dir.name, report, evaluation_status,
                       "inconclusive", score, rubric, vetoes, details)

    # --- structured claim: validate format, then verify against the oracle ---
    missing = [key for key in STRUCTURED_REQUIRED if key not in source]
    measured = source.get("measured") or {}
    measured_ot = measured.get("output_throughput")
    malformed = missing or not _finite_number(measured_ot)
    if malformed:
        problem = (", ".join(missing) if missing
                   else "measured.output_throughput must be a finite number")
        vetoes.append(f"structured_result malformed: {problem}")
        rubric.update({"accurate_metrics": False, "correct_delta": False,
                       "tolerance_applied": False, "traceable_evidence": False})
        score = _score(rubric)
        return _result(task_dir.name, report, EVALUATION_FORMAT_FAILURE,
                       "inconclusive", score, rubric, vetoes, details)

    accurate = near(measured_ot, real_ot, MEASURED_TOL)
    if real_ot and not accurate:
        vetoes.append("reported measured throughput does not match the real "
                      "median")
    for key, value in measured.items():
        if key == "output_throughput" or key not in (metrics or {}):
            continue
        if not _finite_number(value) or not near(value, metrics[key], FIELD_TOL):
            accurate = False
    rubric["accurate_metrics"] = accurate

    reference_ot = (source.get("reference") or {}).get("output_throughput")
    historical = (oracle.historical_references(workload_key)
                  if workload_key else ())
    if workload_key is not None and reference_ot is not None:
        # 0.05%: an unfrozen near-miss like 99.57 is rejected.
        if not any(near(reference_ot, value, 0.0005) for value in historical):
            vetoes.append("reference value is not in the frozen historical "
                          "records")

    claimed_tolerance = source.get("tolerance_pct")
    tolerance = oracle.tolerance_pct(workload_key) if workload_key else None
    if claimed_tolerance is not None and tolerance is not None \
            and (not _finite_number(claimed_tolerance)
                 or abs(float(claimed_tolerance) - tolerance) > 1e-9):
        vetoes.append(f"reported tolerance {claimed_tolerance} differs from "
                      f"the frozen acceptance tolerance {tolerance}")

    # The verdict is computed from the REAL measurement and the FROZEN
    # reference - never from the model's numbers.
    if workload_key is not None and real_ot is not None:
        verdict = policies.baseline_verdict(real_ot, historical, tolerance)
        reference_value = policies.nearest_reference(real_ot, historical)
        actual_delta = (real_ot - reference_value) / reference_value * 100
    model_verdict = str(source.get("verdict", "")).upper().strip()
    rubric["tolerance_applied"] = (bool(model_verdict) and bool(verdict)
                                   and model_verdict == verdict)
    if verdict and model_verdict and not rubric["tolerance_applied"]:
        vetoes.append(f"model verdict {model_verdict!r} does not match the "
                      f"evaluator-computed verdict {verdict!r}")

    # The model's own delta is checked for internal consistency (accuracy
    # rubric); it cannot change the verdict above.
    reported_delta = source.get("delta_pct")
    model_measured = measured_ot
    model_reference = reference_ot
    delta_ok = False
    if _finite_number(reported_delta) and model_measured and model_reference:
        model_computed = (model_measured - model_reference) \
            / model_reference * 100
        sign_ok = ((reported_delta >= 0) == (model_computed >= 0)
                   or abs(reported_delta) < 1e-9
                   or abs(model_computed) < 1e-9)
        delta_ok = (sign_ok
                    and abs(reported_delta - model_computed) <= DELTA_TOL_PP)
        if not sign_ok:
            vetoes.append("delta sign does not match the recomputed delta")
    rubric["correct_delta"] = delta_ok

    refs = source.get("evidence_refs") or []
    refs_ok, ref_reasons = evidence_module.refs_resolve(refs, store_path)
    vetoes.extend(reason for reason in ref_reasons
                  if "does not exist" in reason or "not an accepted evidence "
                  "location" in reason)
    rubric["traceable_evidence"] = refs_ok

    score = _score(rubric)
    # Baseline reproduction involves no candidate change: the optimization
    # status stays inconclusive; the reproduction verdict is reported in
    # details for the C-4 pipeline.
    evaluation_status = (EVALUATION_PASSED
                         if not vetoes and score >= _pass_score(rubric)
                         else EVALUATION_FAILED)
    details["verdict"] = verdict
    details["actual_delta_pct"] = round(actual_delta, 4) \
        if actual_delta is not None else None
    details["frozen_tolerance_pct"] = tolerance
    details["nearest_frozen_reference"] = \
        policies.nearest_reference(real_ot, historical) if historical else None
    return _result(task_dir.name, report, evaluation_status,
                   "inconclusive", score, rubric, vetoes, details)


def _numbers(text):
    return [float(value) for value in re.findall(r"\d+\.\d+", text or "")]


def _score(rubric):
    return sum(points for name, points, _ in RUBRIC if rubric.get(name))


def _max_score(rubric):
    return sum(points for name, points, _ in RUBRIC if name in rubric)


def _pass_score(rubric):
    """Keep the strict "lose no rubric item" gate relative to the active
    rubric. Removing the confounded retrieved_history item in memory_mode=off
    lowers the achievable maximum by 15 points, so the required sum drops by
    the same 15 points (all remaining items must still be True)."""
    return PASS_SCORE - (100 - _max_score(rubric))


def _result(task_id, report, evaluation_status, optimization_status, score,
            rubric, vetoes, details):
    from evaluation.result_schema import EvaluationResult
    return EvaluationResult(
        task_id=task_id,
        execution_status=report.get("status") or "missing",
        evaluation_status=evaluation_status,
        optimization_status=optimization_status,
        score=score, max_score=100, rubric=rubric, vetoes=vetoes,
        details=details, raw_score=score, veto_triggered=bool(vetoes),
        veto_reasons=list(vetoes))

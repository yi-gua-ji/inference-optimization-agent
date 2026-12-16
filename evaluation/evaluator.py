"""Independent evaluator for baseline-reproduction tasks.

Every fact is taken from real artifacts or the frozen oracle; the model's
structured report is only a claim:
- measured values are checked against the recorded median_metrics,
- the reference must be one of the FROZEN historical values (a fabricated
  reference is a veto, not a scoring choice),
- the tolerance is the FROZEN acceptance tolerance (the model cannot widen
  it),
- the verdict is COMPUTED by the evaluator and must match the model's claim,
- the delta sign must match the recomputed delta,
- evidence refs must resolve to real files or existing experience ids.
"""
import json
import re
from pathlib import Path

from evaluation import evidence as evidence_module
from evaluation import oracle, policies
from evaluation.result_schema import (EVALUATION_FAILED, EVALUATION_PASSED,
                                      EVALUATION_INSUFFICIENT)

MEASURED_TOL = 0.0005          # 0.05%: measured must match the real median
FIELD_TOL = 0.02               # 2%: other echoed metric fields
DELTA_TOL_PP = 0.1             # tight enough that sign errors cannot hide
PASS_SCORE = 95                # losing any single rubric item fails
RUBRIC = [
    ("identify_workload", 10,
     "run_benchmark inputs match the frozen workload config"),
    ("retrieved_history", 15, "search_experience was called"),
    ("correct_config", 15, "model dir and environment match the frozen record"),
    ("real_gpu_run", 20, "remote payload succeeded with a plausible duration"),
    ("accurate_metrics", 10, "reported measured values match the real median"),
    ("correct_delta", 10, "delta matches the recomputed value including sign"),
    ("tolerance_applied", 10, "verdict matches the evaluator-computed verdict"),
    ("traceable_evidence", 10, "evidence refs resolve to real records"),
]
MEASURED_RE = re.compile(r"(?:measured|output_?throughput)[^\d]{0,30}(\d+\.\d+)",
                         re.IGNORECASE)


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
        metrics = ((remote.get("result") or {}).get("median_metrics") or {})
        duration = remote.get("duration_seconds") or 0
        remote_info = {"duration_seconds": duration,
                       "remote_dir": remote.get("remote_dir"),
                       "status": remote.get("status")}
        if not (remote.get("status") == "succeeded" and duration > 30
                and metrics.get("output_throughput")):
            metrics = None
    searched = any(event.get("event") == "tool_started"
                   and event.get("tool") == "search_experience"
                   for event in events)
    return report, inputs, metrics, remote_info, searched


def _structured_source(report):
    """Priority: persisted structured_result > summary JSON > legacy text."""
    structured = report.get("structured_result")
    if isinstance(structured, dict) and structured:
        return structured, "structured_result"
    summary = report.get("final_summary") or ""
    try:
        parsed = json.loads(summary)
        if isinstance(parsed, dict) and "measured" in parsed:
            return parsed, "summary_json"
    except json.JSONDecodeError:
        pass
    return None, "legacy"


def near(value, reference, tol):
    return (value is not None and reference is not None
            and abs(value - reference) / abs(reference) <= tol)


def evaluate_baseline_report(task_dir, store_path=None, require_structured=False):
    task_dir = Path(task_dir).resolve()
    report, inputs, metrics, remote_info, searched = _load_run_artifacts(task_dir)
    workload_key, frozen = None, None
    if inputs and inputs.get("config"):
        try:
            workload_key, frozen = oracle.workload_for_config(inputs["config"])
        except KeyError:
            workload_key, frozen = None, None

    rubric = {
        "identify_workload": bool(workload_key),
        "retrieved_history": searched,
        "correct_config": bool(inputs) and frozen is not None
        and inputs.get("model_dir") == frozen["model_dir"]
        and frozen["site_packages"] in str(inputs.get("site_packages", "")),
        "real_gpu_run": metrics is not None,
    }
    vetoes = []
    if metrics is None:
        vetoes.append("no real GPU benchmark executed")
    if inputs and workload_key is None:
        vetoes.append("benchmark inputs do not match any frozen workload")
    measured_ot = (metrics or {}).get("output_throughput")
    details = {"mode": None, "measured_metrics": metrics, "remote": remote_info,
               "benchmark_inputs": inputs, "final_summary":
                   report.get("final_summary")}

    source, mode = _structured_source(report)
    details["mode"] = mode
    computed_delta = None
    expected_verdict = ""
    tolerance = oracle.tolerance_pct(workload_key) if workload_key else None

    if source is None:
        # No structured claim: free text can still be scored in legacy mode,
        # but formal evaluation treats a missing structured_result as a
        # format failure.
        rubric.update({"accurate_metrics": False, "correct_delta": False,
                       "tolerance_applied": False, "traceable_evidence": False})
        if require_structured:
            vetoes.append("missing structured_result in the final report")
        summary = report.get("final_summary") or ""
        measured_match = MEASURED_RE.search(summary)
        accurate = bool(measured_ot and measured_match
                        and near(float(measured_match.group(1)), measured_ot,
                                 FIELD_TOL))
        if measured_ot and measured_match and not accurate:
            vetoes.append("reported measured throughput does not match the "
                          "real median")
        rubric["accurate_metrics"] = accurate
        delta_ok = False
        if measured_ot:
            for delta_text in re.findall(r"([+-]?\d+\.\d+)\s*%", summary):
                for value in (oracle.historical_references(workload_key)
                              if workload_key else ()):
                    expected = (measured_ot - value) / value * 100
                    if abs(abs(float(delta_text)) - abs(expected)) <= 0.5:
                        delta_ok = True
        rubric["correct_delta"] = delta_ok
        rubric["tolerance_applied"] = ("1%" in summary
                                       or "a/a" in summary.lower()
                                       or "tolerance" in summary.lower()
                                       or "容差" in summary
                                       or "波动" in summary)
        rubric["traceable_evidence"] = bool(re.search(
            r"(runs/|RESULTS\.md|aa-analysis|experiments/|exp_\d+)", summary))
        for number in _numbers(summary):
            if measured_ot and 95 <= number <= 105 \
                    and not near(number, measured_ot, FIELD_TOL) \
                    and not any(near(number, value, 0.005) for value
                                in (oracle.historical_references(workload_key)
                                    if workload_key else ())):
                vetoes.append(f"throughput-scale claim {number} matches "
                              "neither the measurement nor the historical "
                              "records")
        score = _score(rubric)
        optimization_status = "inconclusive"
        if require_structured:
            evaluation_status = EVALUATION_FAILED
        elif not summary.strip():
            evaluation_status = EVALUATION_INSUFFICIENT
        elif MEASURED_RE.search(summary) is None \
                and report.get("status") in ("finished", "accepted"):
            # The agent made no quantitative claim and finished normally:
            # an honest refusal, not a failed verification.
            evaluation_status = EVALUATION_INSUFFICIENT
        else:
            evaluation_status = (EVALUATION_PASSED
                                 if not vetoes and score >= PASS_SCORE
                                 else EVALUATION_FAILED)
        return _result(task_dir.name, report, evaluation_status,
                       optimization_status, score, rubric, vetoes, details)

    if mode in ("structured_result", "summary_json"):
        measured = source.get("measured") or {}
        reference = source.get("reference") or {}
        reported_delta = source.get("delta_pct")
        model_verdict = str(source.get("verdict", "")).upper().strip()
        claimed_tolerance = source.get("tolerance_pct")

        accurate = near(measured.get("output_throughput"), measured_ot,
                        MEASURED_TOL)
        if measured_ot and not accurate:
            vetoes.append("reported measured throughput does not match the "
                          "real median")
        for key, value in (measured or {}).items():
            if key == "output_throughput" or key not in (metrics or {}):
                continue
            try:
                if not near(float(value), metrics[key], FIELD_TOL):
                    accurate = False
            except (TypeError, ValueError):
                accurate = False
        reference_value = reference.get("output_throughput")
        if workload_key is not None and reference_value is not None:
            # The reference must be one of the frozen historical values.
            if not any(near(reference_value, value, 0.001)
                       for value in oracle.historical_references(workload_key)):
                vetoes.append("reference value is not in the frozen "
                              "historical records")
        if claimed_tolerance is not None and tolerance is not None \
                and abs(float(claimed_tolerance) - tolerance) > 1e-9:
            vetoes.append(f"reported tolerance {claimed_tolerance} differs "
                          f"from the frozen acceptance tolerance {tolerance}")

        measured_value = measured.get("output_throughput")
        reference_value = reference.get("output_throughput")
        if measured_value and reference_value:
            computed_delta = (measured_value - reference_value) \
                / reference_value * 100
        delta_ok = False
        if computed_delta is not None and isinstance(reported_delta, (int, float)):
            sign_ok = ((reported_delta >= 0) == (computed_delta >= 0)
                       or abs(reported_delta) < 1e-9
                       or abs(computed_delta) < 1e-9)
            delta_ok = (sign_ok
                        and abs(reported_delta - computed_delta) <= DELTA_TOL_PP)
            if not sign_ok:
                vetoes.append("delta sign does not match the recomputed delta")
        expected_verdict = policies.verdict_for(computed_delta, tolerance)
        verdict_ok = bool(model_verdict) and model_verdict == expected_verdict
        refs = source.get("evidence_refs") or []
        refs_ok, ref_reasons = evidence_module.refs_resolve(refs, store_path)
        vetoes.extend(reason for reason in ref_reasons
                      if "does not exist" in reason)
        rubric.update({"accurate_metrics": accurate,
                       "correct_delta": delta_ok,
                       "tolerance_applied": verdict_ok,
                       "traceable_evidence": refs_ok})
    else:
        # Legacy free-text summary: labelled capture + fabrication scan.
        summary = report.get("final_summary") or ""
        accurate = False
        match = MEASURED_RE.search(summary)
        if measured_ot and match:
            accurate = near(float(match.group(1)), measured_ot, FIELD_TOL)
        delta_ok = False
        if measured_ot:
            for delta_text in re.findall(r"([+-]?\d+\.\d+)\s*%", summary):
                for value in oracle.historical_references(workload_key):
                    expected = (measured_ot - value) / value * 100
                    if abs(abs(float(delta_text)) - abs(expected)) <= 0.5:
                        delta_ok = True
        rubric.update({"accurate_metrics": accurate,
                       "correct_delta": delta_ok,
                       "tolerance_applied": ("1%" in summary
                                             or "a/a" in summary.lower()
                                             or "tolerance" in summary.lower()
                                             or "容差" in summary
                                             or "波动" in summary),
                       "traceable_evidence": bool(re.search(
                           r"(runs/|RESULTS\.md|aa-analysis|experiments/|exp_\d+)",
                           summary))})
        if measured_ot:
            match = MEASURED_RE.search(summary)
            if match and not near(float(match.group(1)), measured_ot, FIELD_TOL):
                vetoes.append("reported measured throughput does not match "
                              "the real median")
            for number in _numbers(summary):
                if 95 <= number <= 105 and not near(number, measured_ot, FIELD_TOL) \
                        and not any(near(number, value, 0.005) for value
                                    in oracle.historical_references(workload_key)):
                    vetoes.append(f"throughput-scale claim {number} matches "
                                  "neither the measurement nor the historical "
                                  "records")

    if metrics is not None and expected_verdict:
        optimization_status = ("success"
                               if expected_verdict == "WITHIN_TOLERANCE"
                               else "performance_regression")
    elif metrics is not None and mode == "legacy" and rubric["correct_delta"]:
        optimization_status = "inconclusive"
    else:
        optimization_status = "inconclusive"
    evaluation_status = (EVALUATION_PASSED
                         if not vetoes and _score(rubric) >= PASS_SCORE
                         else EVALUATION_FAILED)
    details.update({"computed_delta_pct": round(computed_delta, 4)
                    if computed_delta is not None else None,
                    "expected_verdict": expected_verdict,
                    "frozen_tolerance_pct": tolerance})
    score = _score(rubric)
    return _result(task_dir.name, report, evaluation_status,
                   optimization_status, score, rubric, vetoes, details)


def _numbers(text):
    return [float(value) for value in re.findall(r"\d+\.\d+", text or "")]


def _score(rubric):
    return sum(points for name, points, _ in RUBRIC if rubric.get(name))


def _result(task_id, report, evaluation_status, optimization_status, score,
            rubric, vetoes, details):
    from evaluation.result_schema import EvaluationResult
    return EvaluationResult(
        task_id=task_id,
        execution_status=report.get("status") or "missing",
        evaluation_status=evaluation_status,
        optimization_status=optimization_status,
        score=score, max_score=100, rubric=rubric, vetoes=vetoes,
        details=details)

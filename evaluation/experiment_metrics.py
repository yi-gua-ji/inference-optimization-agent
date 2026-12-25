"""Seven-category classification metrics from real run artifacts.

Every value is derived from persisted ``report.json``, ``trace.jsonl`` and the
independent ``EvaluationResult`` (or its ``evaluation.json`` dict form).
Categories that do not apply to a task are ``None`` with an explicit reason;
no value is invented or inferred from an arm label.
"""
import json
from pathlib import Path

CATEGORIES = ("tool_execution_success", "task_success", "evidence_grounding",
              "numerical_accuracy", "format_compliance", "verdict_accuracy",
              "recovery_rate")
TASKS_PATH = Path(__file__).resolve().parent / "tasks.json"


def _field(result, name, default=None):
    if isinstance(result, dict):
        return result.get(name, default)
    return getattr(result, name, default)


def _read_json(path):
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _read_events(path):
    events = []
    if not path.is_file():
        return events
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def _task_index():
    try:
        tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8-sig"))["tasks"]
        return {t["task_id"]: t["kind"] for t in tasks}
    except (OSError, json.JSONDecodeError, KeyError):
        return {}


def _expected_tool_failures(task_id):
    """Oracle-expected rejections (e.g. T10 incompatible comparison) are not
    tool execution failures."""
    try:
        from evaluation.evaluators import task_oracle
        return task_oracle(task_id).get("expected_tool_outcomes") or {}
    except (KeyError, OSError, json.JSONDecodeError, ImportError):
        return {}


def compute_category_metrics(task_dir, evaluation_result):
    """Return ``{"metrics": {category: bool|None}, "reasons": {category: str}}``.

    ``task_dir`` is a single task run directory containing ``report.json`` and
    ``trace.jsonl``. ``evaluation_result`` is an ``EvaluationResult`` or its
    ``evaluation`` dict from ``evaluation.json``.
    """
    task_dir = Path(task_dir)
    report = _read_json(task_dir / "report.json")
    events = _read_events(task_dir / "trace.jsonl")
    rubric = _field(evaluation_result, "rubric") or {}
    vetoes = _field(evaluation_result, "vetoes") or []
    eval_status = _field(evaluation_result, "evaluation_status")
    structured = report.get("structured_result")
    known = _task_index()
    parent_id = task_dir.parent.name
    task_id = (parent_id if parent_id in known
               else (_field(evaluation_result, "task_id") or parent_id))
    kind = (_field(evaluation_result, "kind")
            or (_field(evaluation_result, "details") or {}).get("kind")
            or report.get("kind") or known.get(task_id))

    metrics, reasons = {}, {}

    # 1. tool_execution_success: all trace tool_finished events succeeded,
    #    except rejections explicitly required by the task oracle.
    finished = [e for e in events if e.get("event") == "tool_finished"]
    expected = _expected_tool_failures(task_id)
    unexpected = []
    for event in finished:
        tool, status = event.get("tool"), event.get("status")
        failure = event.get("failure") or ""
        exp = expected.get(tool) or {}
        if (status == exp.get("status")
                and (exp.get("failure_contains") is None
                     or exp["failure_contains"] in failure)):
            continue
        if status != "succeeded":
            unexpected.append(f"{tool}:{status}")
    metrics["tool_execution_success"] = bool(finished) and not unexpected
    reasons["tool_execution_success"] = (
        f"tool_finished={len(finished)}, unexpected_failures={unexpected}"
        if finished else "no tool_finished events in trace.jsonl")

    # 2. task_success: independent evaluator verdict.
    metrics["task_success"] = eval_status == "passed"
    reasons["task_success"] = (f"evaluation_status={eval_status}, "
                               f"raw_score={_field(evaluation_result, 'raw_score')}")

    # 3. evidence_grounding: evaluator's traceable_evidence rubric item.
    if "traceable_evidence" in rubric:
        metrics["evidence_grounding"] = bool(rubric["traceable_evidence"])
        reasons["evidence_grounding"] = (
            f"rubric.traceable_evidence={rubric['traceable_evidence']}")
    else:
        refs = (structured.get("evidence_refs") if isinstance(structured, dict)
                else None) or []
        metrics["evidence_grounding"] = bool(refs)
        reasons["evidence_grounding"] = (
            f"no traceable_evidence rubric item; structured_result.evidence_refs"
            f"={len(refs)}")

    # 4. numerical_accuracy: numeric rubric items when the task has them.
    numeric_keys = [k for k in ("accurate_metrics", "correct_delta")
                    if k in rubric]
    if numeric_keys:
        metrics["numerical_accuracy"] = all(bool(rubric[k])
                                            for k in numeric_keys)
        reasons["numerical_accuracy"] = ", ".join(
            f"{k}={rubric[k]}" for k in numeric_keys)
    else:
        metrics["numerical_accuracy"] = None
        reasons["numerical_accuracy"] = "not applicable: no numeric rubric items"

    # 5. format_compliance: structured_result present and no format_failure.
    has_structured = isinstance(structured, dict) and bool(structured)
    metrics["format_compliance"] = (eval_status != "format_failure"
                                    and has_structured)
    reasons["format_compliance"] = (
        f"evaluation_status={eval_status}, structured_result_present="
        f"{has_structured}")

    # 6. verdict_accuracy: oracle-correct conclusion / evaluator-computed
    #    verdict, never the agent's bare claim.
    verdict = None
    reason = ""
    oracle_correct = None
    try:
        from evaluation.evaluators import load_task_oracles
        oracle_correct = load_task_oracles().get(task_id, {}).get("correct")
    except (OSError, json.JSONDecodeError, ImportError):
        pass
    if oracle_correct is not None:
        conclusion = (structured.get("conclusion")
                      if isinstance(structured, dict) else None)
        verdict = conclusion == oracle_correct
        reason = (f"oracle_correct={oracle_correct!r}, "
                  f"structured_result.conclusion={conclusion!r}")
    elif "conclusion_matches_artifact" in rubric:
        verdict = bool(rubric["conclusion_matches_artifact"])
        reason = (f"rubric.conclusion_matches_artifact="
                  f"{rubric['conclusion_matches_artifact']}")
    elif "tolerance_applied" in rubric:
        verdict = bool(rubric["tolerance_applied"])
        reason = (f"rubric.tolerance_applied={rubric['tolerance_applied']}, "
                  f"vetoes={len(vetoes)}")
    else:
        reason = "not applicable: no verdict-bearing rubric or oracle item"
    metrics["verdict_accuracy"] = verdict
    reasons["verdict_accuracy"] = reason

    # 7. recovery_rate: defined only over tasks of kind "recovery".
    if kind == "recovery":
        metrics["recovery_rate"] = eval_status == "passed"
        reasons["recovery_rate"] = (f"kind=recovery, "
                                    f"evaluation_status={eval_status}")
    else:
        metrics["recovery_rate"] = None
        reasons["recovery_rate"] = (f"not applicable: task kind={kind!r} "
                                    "is not recovery")

    assert set(metrics) == set(CATEGORIES)
    return {"metrics": metrics, "reasons": reasons}

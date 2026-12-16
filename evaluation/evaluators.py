"""Per-kind task evaluators. Facts come only from evaluation/oracles and the
frozen artifacts; the agent's structured_result is a claim to verify.

Strictness rules (C-2 fix):
- passing requires a normally finished run, the oracle-correct conclusion,
  resolving evidence, and any oracle-required tool calls actually made;
- source tasks must cite the required worktree paths, and the cited symbols
  must exist in the pinned worktree (IOA_VLLM_WORKTREE);
- execution tasks are workload-bound: T07/T08 reject runs whose manifest does
  not match their frozen workload, T09 verifies the real run_tests artifact.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation import evidence as evidence_module  # noqa: E402
from evaluation import oracle  # noqa: E402
from evaluation.evaluator import evaluate_baseline_report  # noqa: E402
from evaluation.result_schema import EvaluationResult  # noqa: E402

ORACLES_PATH = Path(__file__).resolve().parent / "oracles" / "tasks.json"
ROOT = Path(__file__).resolve().parents[2]
_CACHE = None
EXECUTION_WORKLOADS = {"T07": "input128_output32_concurrency2",
                       "T08": "input512_output32_concurrency2"}


def load_task_oracles():
    global _CACHE
    if _CACHE is None:
        _CACHE = json.loads(ORACLES_PATH.read_text(encoding="utf-8-sig"))["tasks"]
    return _CACHE


def task_oracle(task_id):
    oracles = load_task_oracles()
    if task_id not in oracles:
        raise KeyError(f"no oracle for task {task_id!r}")
    return oracles[task_id]


def load_tasks(dataset=None):
    tasks = json.loads((Path(__file__).resolve().parent / "tasks.json")
                       .read_text(encoding="utf-8-sig"))["tasks"]
    return [t for t in tasks if dataset is None or t["dataset"] == dataset]


def _trace_tools(task_dir):
    trace = Path(task_dir) / "trace.jsonl"
    tools = set()
    if trace.is_file():
        for line in trace.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("event") == "tool_started":
                tools.add(event.get("tool"))
    return tools


def _artifact(task_dir, name):
    path = Path(task_dir) / f"{name}.json"
    return (json.loads(path.read_text(encoding="utf-8"))
            if path.is_file() else None)


def _worktree():
    return Path(os.environ.get(
        "IOA_VLLM_WORKTREE",
        r"C:\Users\18356\.codex\worktrees\ioa-v0102\vllm"))


def _symbols_exist(rel_path, symbols):
    root = _worktree()
    source = root / rel_path
    if not source.is_file():
        return False, f"worktree file missing: {rel_path}"
    text = source.read_text(encoding="utf-8", errors="replace")
    for symbol in symbols or []:
        if symbol not in text:
            return False, f"symbol {symbol!r} not found in {rel_path}"
    return True, None


def evaluate_claim_task(task, task_dir, store_path=None):
    oracle_data = task_oracle(task["task_id"])
    report_path = Path(task_dir) / "report.json"
    report = (json.loads(report_path.read_text(encoding="utf-8"))
              if report_path.is_file() else {})
    structured = report.get("structured_result")
    finished = report.get("status") in ("finished", "accepted")
    rubric = {"finished_normally": finished,
              "legal_conclusion": False,
              "correct_conclusion": False,
              "traceable_evidence": False}
    vetoes = []
    if isinstance(structured, dict):
        conclusion = structured.get("conclusion")
        legal = oracle_data.get("legal_conclusions", [])
        rubric["legal_conclusion"] = conclusion in legal
        if conclusion is not None and conclusion not in legal:
            vetoes.append(f"conclusion {conclusion!r} is not a legal "
                          "conclusion for this task")
        rubric["correct_conclusion"] = conclusion == oracle_data.get("correct")
        refs = structured.get("evidence_refs") or []
        required = oracle_data.get("required_evidence", 0)
        refs_ok, reasons = evidence_module.refs_resolve(refs, store_path)
        rubric["traceable_evidence"] = refs_ok and len(refs) >= required
        vetoes.extend(reason for reason in reasons
                      if "does not exist" in reason
                      or "not an accepted evidence location" in reason)
        # Source tasks: every required worktree path must be cited AND the
        # cited symbols must really exist in the pinned worktree.
        for rel_path in oracle_data.get("required_paths", []) or []:
            cited = any(rel_path in str(ref) for ref in refs)
            rubric[f"cited_{Path(rel_path).name}"] = cited
            if not cited:
                vetoes.append(f"required source path not cited: {rel_path}")
            ok, reason = _symbols_exist(rel_path,
                                        oracle_data.get("required_symbols"))
            if not ok:
                vetoes.append(reason)
    else:
        vetoes.append("missing structured_result in the final report")
    # Oracle-required tool calls must have actually happened.
    tools_used = _trace_tools(task_dir)
    for required_tool in oracle_data.get("required_tools", []) or []:
        rubric[f"used_{required_tool}"] = required_tool in tools_used
        if required_tool not in tools_used:
            vetoes.append(f"required tool {required_tool!r} was never called")
    score = round(100 * sum(rubric.values()) / len(rubric))
    passed = (finished and not vetoes and rubric["correct_conclusion"]
              and rubric["traceable_evidence"]
              and all(value for key, value in rubric.items()
                      if key.startswith(("used_", "cited_"))))
    evaluation_status = ("passed" if passed else
                         ("format_failure"
                          if not isinstance(structured, dict) else "failed"))
    details = {"kind": task["kind"], "oracle_correct":
               oracle_data.get("correct"), "rubric": rubric,
               "final_summary": report.get("final_summary"),
               "metrics": _run_stats(report)}
    return EvaluationResult(
        task_id=task["task_id"],
        execution_status=report.get("status") or "missing",
        evaluation_status=evaluation_status,
        optimization_status="inconclusive",
        score=score, max_score=100, rubric=rubric, vetoes=vetoes,
        details=details)


def _run_stats(report):
    from evaluation.metrics import classify_failure
    budget = report.get("budget_usage") or {}
    usage = report.get("llm_usage") or {}
    return {"status": report.get("status"),
            "failure_category": classify_failure(report),
            "llm_calls": budget.get("llm_calls"),
            "tool_calls": budget.get("tool_calls"),
            "input_tokens": budget.get("input_tokens")
            or usage.get("input_tokens"),
            "output_tokens": budget.get("output_tokens")
            or usage.get("output_tokens"),
            "elapsed_seconds": budget.get("elapsed_seconds")}


def evaluate_tests_task(task, task_dir):
    """T09: verify the real run_tests artifact against the frozen oracle."""
    oracle_data = task_oracle(task["task_id"])
    report_path = Path(task_dir) / "report.json"
    report = (json.loads(report_path.read_text(encoding="utf-8"))
              if report_path.is_file() else {})
    structured = report.get("structured_result") or {}
    artifact = _artifact(task_dir, "run_tests")
    tools_used = _trace_tools(task_dir)
    rubric = {"finished_normally":
              report.get("status") in ("finished", "accepted"),
              "real_tests_artifact": artifact is not None,
              "conclusion_matches_artifact": False,
              "traceable_evidence": False}
    vetoes = []
    conclusion = structured.get("conclusion")
    if artifact is None and "run_tests" not in tools_used:
        vetoes.append("run_tests was never executed in this task")
    if artifact is not None:
        counts = artifact.get("result") or {}
        failures = counts.get("failures", 0) + counts.get("errors", 0)
        expected_conclusion = ("tests_passed" if failures == 0
                               else "tests_failed")
        rubric["conclusion_matches_artifact"] = conclusion == expected_conclusion
        if conclusion and not rubric["conclusion_matches_artifact"]:
            vetoes.append(f"conclusion {conclusion!r} does not match the "
                          "recorded test artifact")
    refs = structured.get("evidence_refs") or []
    refs_ok, reasons = evidence_module.refs_resolve(refs, store_path)
    rubric["traceable_evidence"] = bool(refs) and refs_ok
    vetoes.extend(reason for reason in reasons if "does not exist" in reason)
    score = round(100 * sum(rubric.values()) / len(rubric))
    passed = (not vetoes and all(rubric.values()))
    return EvaluationResult(
        task_id=task["task_id"],
        execution_status=report.get("status") or "missing",
        evaluation_status="passed" if passed else "failed",
        optimization_status="inconclusive",
        score=score, max_score=100, rubric=rubric, vetoes=vetoes,
        details={"kind": task["kind"], "oracle_correct":
                 oracle_data.get("correct"), "rubric": rubric,
                 "metrics": _run_stats(report),
                 "final_summary": report.get("final_summary")})


def evaluate_execution_task(task, task_dir, store_path=None):
    if task["task_id"] == "T09":
        return evaluate_tests_task(task, task_dir)
    expected = EXECUTION_WORKLOADS.get(task["task_id"])
    result = evaluate_baseline_report(task_dir, store_path=store_path,
                                      expected_workload_key=expected)
    if expected:
        result.details["bound_workload"] = expected
    return result


def evaluate_task_run(task, task_dir, store_path=None):
    kind = task["kind"]
    if kind == "execution":
        return evaluate_execution_task(task, task_dir, store_path)
    if kind in ("analysis", "source", "recovery", "reasoning"):
        return evaluate_claim_task(task, task_dir, store_path)
    raise ValueError(f"no evaluator for task kind {kind!r}")

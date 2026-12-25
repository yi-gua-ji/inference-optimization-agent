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
    """Tool name -> list of (status, failure) from tool_finished events, so
    expected failures (e.g. incompatible workload rejection) are provable."""
    trace = Path(task_dir) / "trace.jsonl"
    tools = {}
    if trace.is_file():
        for line in trace.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("event") == "tool_finished":
                tools.setdefault(event.get("tool"), []).append(
                    (event.get("status"), event.get("failure") or ""))
    return tools


def _artifact(task_dir, name):
    path = Path(task_dir) / f"{name}.json"
    return (json.loads(path.read_text(encoding="utf-8"))
            if path.is_file() else None)


def _worktree():
    """Pinned vLLM source tree: explicit env first, then known checkouts."""
    candidates = [
        os.environ.get("IOA_VLLM_WORKTREE"),
        r"C:\Users\18356\.codex\worktrees\ioa-v0102\vllm",
        "/tmp/micro-src",
        str(ROOT / "cache" / "source" / "scheduler-src"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_dir():
            return Path(candidate)
    return Path(candidates[0] or ".")


def _split_refs(refs):
    """Source refs (vllm/...) are validated against the pinned worktree;
    all other refs go through the repository evidence check."""
    source_refs, repo_refs = [], []
    for ref in refs or []:
        (source_refs if str(ref).replace("\\", "/").startswith("vllm/")
         else repo_refs).append(ref)
    return source_refs, repo_refs


def _sources_verified(source_refs, required_sources):
    """Every required worktree file must be cited with its per-file symbols
    really present in the pinned worktree checkout."""
    problems = []
    for entry in required_sources or []:
        rel_path = entry["path"]
        cited = any(rel_path in str(ref) for ref in source_refs)
        if not cited:
            problems.append(f"required source path not cited: {rel_path}")
        source = _worktree() / rel_path
        if not source.is_file():
            problems.append(f"worktree file missing: {rel_path}")
            continue
        text = source.read_text(encoding="utf-8", errors="replace")
        for symbol in entry.get("symbols", []) or []:
            if symbol not in text:
                problems.append(f"symbol {symbol!r} not found in {rel_path}")
    # cited vllm refs must point at real worktree files
    for ref in source_refs:
        rel = str(ref).replace("\\", "/")
        if not (_worktree() / rel).is_file():
            problems.append(f"source ref not in worktree: {ref}")
    return problems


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
    tools_used = _trace_tools(task_dir)
    if isinstance(structured, dict):
        conclusion = structured.get("conclusion")
        legal = oracle_data.get("legal_conclusions", [])
        rubric["legal_conclusion"] = conclusion in legal
        if conclusion is not None and conclusion not in legal:
            vetoes.append(f"conclusion {conclusion!r} is not a legal "
                          "conclusion for this task")
        rubric["correct_conclusion"] = conclusion == oracle_data.get("correct")
        refs = structured.get("evidence_refs") or []
        source_refs, repo_refs = _split_refs(refs)
        required = oracle_data.get("required_evidence", 0)
        refs_ok, reasons = evidence_module.refs_resolve(repo_refs, store_path)
        vetoes.extend(reason for reason in reasons
                      if "does not exist" in reason
                      or "not an accepted evidence location" in reason)
        # Source tasks: every required worktree file must be cited with its
        # per-file symbols really present in the pinned worktree. A pure
        # source-evidence task (no repo refs) is valid when the worktree
        # citations resolve.
        required_sources = oracle_data.get("required_sources") or []
        source_problems = _sources_verified(source_refs, required_sources)
        for entry in required_sources:
            cited = any(entry["path"] in str(ref) for ref in source_refs)
            rubric[f"cited_{Path(entry['path']).name}"] = cited
        sources_ok = not source_problems
        rubric["sources_verified"] = sources_ok
        vetoes.extend(source_problems)
        rubric["traceable_evidence"] = ((refs_ok if repo_refs else True)
                                        and sources_ok
                                        and len(refs) >= required)
    else:
        vetoes.append("missing structured_result in the final report")
    # Oracle-required tool calls must have happened with the expected
    # outcome: plain success, or a specific rejection reason (T10).
    outcomes = tools_used
    for required_tool in oracle_data.get("required_tools", []) or []:
        statuses = {status for status, _ in outcomes.get(required_tool, [])}
        ok = "succeeded" in statuses
        rubric[f"used_{required_tool}"] = ok
        if not ok:
            vetoes.append(f"required tool {required_tool!r} was not called "
                          "successfully")
    for required_tool, expected in (oracle_data.get(
            "expected_tool_outcomes") or {}).items():
        events = outcomes.get(required_tool, [])
        status_ok = any(status == expected.get("status")
                        for status, _ in events)
        contains = expected.get("failure_contains")
        reason_ok = (contains is None
                     or any(contains in failure for _, failure in events))
        key = f"outcome_{required_tool}"
        rubric[key] = status_ok and reason_ok
        if not rubric[key]:
            vetoes.append(f"expected {required_tool!r} to end with status "
                          f"{expected.get('status')!r}"
                          + (f" mentioning {contains!r}" if contains else "")
                          + f"; observed {events}")
    score = round(100 * sum(rubric.values()) / len(rubric))
    passed = (finished and not vetoes and rubric["correct_conclusion"]
              and rubric["traceable_evidence"]
              and rubric.get("sources_verified", True)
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
        details=details, raw_score=score, veto_triggered=bool(vetoes),
        veto_reasons=list(vetoes))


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


def evaluate_tests_task(task, task_dir, store_path=None):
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
    if "run_tests" not in tools_used:
        vetoes.append("run_tests was never executed in this task")
    counts = {}
    if artifact is not None:
        nested = artifact.get("result")
        result = nested if isinstance(nested, dict) else {}
        # Tool Registry writes status/counts at top level; the older SSH
        # worker nested them under "result". Both are strict real artifacts.
        outer_status = artifact.get("status")
        inner_status = result.get("status")
        if inner_status is not None:
            ok = outer_status == "succeeded" and inner_status == "succeeded"
        else:
            ok = outer_status == "succeeded"
        if not ok:
            vetoes.append("the recorded run_tests execution did not succeed")
        counts = result.get("counts") or artifact.get("counts") or {}
        if not counts:
            vetoes.append("run_tests artifact carries no result counts")
    else:
        # Missing test results must never default to success.
        vetoes.append("no run_tests artifact was recorded")
    failures = counts.get("failures", 0) + counts.get("errors", 0)
    expected_conclusion = ("tests_passed" if counts and failures == 0
                           else "tests_failed")
    rubric["conclusion_matches_artifact"] = (conclusion == expected_conclusion
                                             if counts else False)
    if conclusion and counts and not rubric["conclusion_matches_artifact"]:
        vetoes.append(f"conclusion {conclusion!r} does not match the "
                      "recorded test artifact")
    refs = structured.get("evidence_refs") or []
    refs_ok, reasons = evidence_module.refs_resolve(refs, store_path)
    rubric["traceable_evidence"] = bool(refs) and refs_ok
    vetoes.extend(reason for reason in reasons if "does not exist" in reason)
    score = round(100 * sum(rubric.values()) / len(rubric))
    passed = not vetoes and all(rubric.values())
    return EvaluationResult(
        task_id=task["task_id"],
        execution_status=report.get("status") or "missing",
        evaluation_status="passed" if passed else "failed",
        optimization_status="inconclusive",
        score=score, max_score=100, rubric=rubric, vetoes=vetoes,
        details={"kind": task["kind"], "oracle_correct":
                 oracle_data.get("correct"), "rubric": rubric,
                 "metrics": _run_stats(report),
                 "final_summary": report.get("final_summary")},
        raw_score=score, veto_triggered=bool(vetoes),
        veto_reasons=list(vetoes))


def evaluate_execution_task(task, task_dir, store_path=None, memory_mode=None):
    if task["task_id"] == "T09":
        return evaluate_tests_task(task, task_dir, store_path=store_path)
    expected = EXECUTION_WORKLOADS.get(task["task_id"])
    result = evaluate_baseline_report(task_dir, store_path=store_path,
                                      expected_workload_key=expected,
                                      memory_mode=memory_mode)
    if expected:
        result.details["bound_workload"] = expected
    return result


def evaluate_task_run(task, task_dir, store_path=None, memory_mode=None):
    kind = task["kind"]
    if kind == "execution":
        return evaluate_execution_task(task, task_dir, store_path,
                                       memory_mode=memory_mode)
    if kind in ("analysis", "source", "recovery", "reasoning"):
        return evaluate_claim_task(task, task_dir, store_path)
    raise ValueError(f"no evaluator for task kind {kind!r}")

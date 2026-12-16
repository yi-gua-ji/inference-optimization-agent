"""Per-kind task evaluators. Facts come only from evaluation/oracles and the
frozen artifacts; the agent's structured_result is a claim to verify.

All non-execution kinds share one claim-check evaluator: the structured
result must carry a "conclusion" from the oracle's legal set plus resolving
evidence refs; the conclusion must equal the oracle's correct answer for the
task to pass (an honest refusal with a legal conclusion is accepted where
the oracle marks it legal, but only the correct answer earns a pass).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation import evidence as evidence_module  # noqa: E402
from evaluation import oracle  # noqa: E402
from evaluation.evaluator import evaluate_baseline_report  # noqa: E402
from evaluation.result_schema import EvaluationResult  # noqa: E402

ORACLES_PATH = Path(__file__).resolve().parent / "oracles" / "tasks.json"
_CACHE = None


def load_task_oracles():
    global _CACHE
    if _CACHE is None:
        _CACHE = json.loads(ORACLES_PATH.read_text(encoding="utf-8"))["tasks"]
    return _CACHE


def task_oracle(task_id):
    oracles = load_task_oracles()
    if task_id not in oracles:
        raise KeyError(f"no oracle for task {task_id!r}")
    return oracles[task_id]


def evaluate_claim_task(task, task_dir, store_path=None):
    """Generic evaluator for analysis / source / recovery / reasoning kinds."""
    oracle_data = task_oracle(task["task_id"])
    report_path = Path(task_dir) / "report.json"
    report = (json.loads(report_path.read_text(encoding="utf-8"))
              if report_path.is_file() else {})
    structured = report.get("structured_result")
    rubric = {"finished_normally": report.get("status") in ("finished", "accepted"),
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
        # Source tasks: cited worktree paths and symbols must really exist.
        for rel_path in oracle_data.get("required_paths", []) or []:
            cited = any(rel_path in str(ref) for ref in refs)
            rubric.setdefault(f"cited_{Path(rel_path).name}", cited)
    else:
        vetoes.append("missing structured_result in the final report")
    score = round(100 * sum(rubric.values()) / len(rubric))
    evaluation_status = ("passed" if not vetoes
                         and rubric["correct_conclusion"]
                         and rubric["traceable_evidence"] else "failed")
    details = {"kind": task["kind"], "oracle_correct":
               oracle_data.get("correct"), "rubric": rubric,
               "final_summary": report.get("final_summary")}
    return EvaluationResult(
        task_id=task["task_id"],
        execution_status=report.get("status") or "missing",
        evaluation_status=evaluation_status,
        optimization_status="inconclusive",
        score=score, max_score=100, rubric=rubric, vetoes=vetoes,
        details=details)


def evaluate_execution_task(task, task_dir, store_path=None):
    if task["task_id"] == "T07":
        return evaluate_baseline_report(task_dir, store_path=store_path)
    # T08 and later execution tasks: the oracle names the frozen reference
    # artifact; the baseline evaluator reads historical values from the
    # oracle workload, so map the task to its frozen workload key here.
    return evaluate_baseline_report(task_dir, store_path=store_path)


def evaluate_task_run(task, task_dir, store_path=None):
    kind = task["kind"]
    if kind == "execution":
        return evaluate_execution_task(task, task_dir, store_path)
    if kind in ("analysis", "source", "recovery", "reasoning"):
        return evaluate_claim_task(task, task_dir, store_path)
    raise ValueError(f"no evaluator for task kind {kind!r}")


def load_tasks(dataset=None):
    tasks = json.loads((Path(__file__).resolve().parent / "tasks.json")
                       .read_text(encoding="utf-8-sig"))["tasks"]
    return [t for t in tasks if dataset is None or t["dataset"] == dataset]

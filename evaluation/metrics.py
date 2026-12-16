"""Campaign metrics: outcome, efficiency, cost and failure classification."""
import json
from pathlib import Path

FAILURE_CATEGORIES = {
    "llm_response_failure": ("LLMTimeout", "LLMResponseError", "empty content",
                             "not valid JSON"),
    "invalid_decision": ("invalid_decisions", "decision_rejected"),
    "tool_failure": ("rejected: ValueError", "rejected: FileNotFoundError",
                     "tool budget exhausted"),
    "budget_exhaustion": ("budget_exhausted",),
    "infrastructure_failure": ("transport failure", "SSL", "IncompleteRead"),
}


def classify_failure(report):
    """Coarse failure taxonomy from the persisted report fields."""
    if report.get("status") in ("finished", "accepted", "rolled_back"):
        return None
    haystack = json.dumps({"status": report.get("status"),
                           "failure": report.get("failure", ""),
                           "budget": report.get("budget_usage", {})})
    for category, markers in FAILURE_CATEGORIES.items():
        if any(marker in haystack for marker in markers):
            return category
    return "other"


def run_metrics(report):
    budget = report.get("budget_usage") or {}
    usage = report.get("llm_usage") or {}
    return {"status": report.get("status"),
            "failure": report.get("failure"),
            "failure_category": classify_failure(report),
            "llm_calls": budget.get("llm_calls"),
            "tool_calls": budget.get("tool_calls"),
            "benchmark_calls": budget.get("benchmark_calls"),
            "invalid_decisions": budget.get("invalid_decisions"),
            "input_tokens": budget.get("input_tokens"),
            "output_tokens": budget.get("output_tokens") or usage.get("output_tokens"),
            "elapsed_seconds": budget.get("elapsed_seconds"),
            "final_summary": report.get("final_summary"),
            "structured_result": report.get("structured_result")}


def summarize(results):
    """Aggregate EvaluationResult dicts + run metrics into campaign stats."""
    total = len(results)
    passed = sum(1 for r in results
                 if r.get("evaluation_status") == "passed")
    by_execution = {}
    by_failure = {}
    for r in results:
        by_execution[r.get("execution_status")] = \
            by_execution.get(r.get("execution_status"), 0) + 1
        category = (r.get("details", {}).get("metrics", {})
                    .get("failure_category"))
        if category:
            by_failure[category] = by_failure.get(category, 0) + 1
    tokens_in = sum(r.get("details", {}).get("metrics", {}).get("input_tokens")
                    or 0 for r in results)
    tokens_out = sum(r.get("details", {}).get("metrics", {}).get("output_tokens")
                     or 0 for r in results)
    return {"tasks": total, "evaluation_passed": passed,
            "success_rate": round(passed / total, 3) if total else None,
            "execution_status_counts": by_execution,
            "failure_categories": by_failure,
            "input_tokens": tokens_in, "output_tokens": tokens_out}


def write_results(results, path):
    Path(path).write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")

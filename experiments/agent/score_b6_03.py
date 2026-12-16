"""Score a B6-03 baseline-reproduction run - thin CLI wrapper around the
independent evaluator (evaluation/evaluator.py).

The evaluation facts come only from real artifacts and the frozen oracle
(see evaluation/ground_truth.json); the model's report is a claim to be
verified. This wrapper keeps the historical result shape (results/details/
score/veto/passed) used by earlier records and adds the three independent
statuses (execution / evaluation / optimization).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.evaluator import evaluate_baseline_report  # noqa: E402


def score(task_dir, require_structured=False):
    result = evaluate_baseline_report(Path(task_dir).resolve(),
                                      require_structured=require_structured)
    data = result.to_dict()
    return {"task_id": data["task_id"],
            "mode": data["details"].get("mode"),
            "results": data["rubric"],
            "details": data["details"],
            "score": data["score"], "max_score": data["max_score"],
            "veto": "; ".join(data["vetoes"]) or None,
            "vetoes": data["vetoes"],
            "passed": data["evaluation_status"] == "passed",
            "execution_status": data["execution_status"],
            "evaluation_status": data["evaluation_status"],
            "optimization_status": data["optimization_status"],
            "status": data["execution_status"],
            "summary_excerpt": (data["details"].get("final_summary")
                                or "")[:600]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_dir", type=Path)
    parser.add_argument("--require-structured", action="store_true",
                        help="formal mode: a missing structured_result is a "
                        "format failure")
    args = parser.parse_args()
    print(json.dumps(score(args.task_dir, args.require_structured),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())

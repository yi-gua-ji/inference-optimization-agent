"""Commit C4-01: acceptance report rendering (evidence + verdict + the
three-dimensional C-1 status triple) as a serializable record."""
import json
from pathlib import Path

from evaluation.acceptance_evidence import sanitize
from evaluation.acceptance_engine import judge_with_reason


def build_report(evidence, manifest, policy, *, executed=True,
                 evaluation_passed=True):
    reason = sanitize(judge_with_reason(evidence, manifest, policy))
    verdict = reason["verdict"]
    triplet = {"execution_status":
               "rolled_back" if (not executed and verdict
                                 == "PERFORMANCE_REGRESSION")
               else "executed",
               "evaluation_status":
               "passed" if evaluation_passed else "failed",
               "optimization_status": verdict.lower()}
    return {"verdict": verdict.lower(), "candidate": manifest.to_dict(),
            "status": triplet, "evidence": sanitize(evidence),
            "decision_reason": reason,
            "note": "verdict computed by evaluation.acceptance_engine "
                    "(independent of the agent's own claim)"}


def write_report(report, path):
    Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")

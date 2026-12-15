"""Acceptance rules and hard execution constraints for agent tasks.

Every threshold lives in AcceptancePolicy so no acceptance rule is hard-coded
into an agent prompt (项目书.md requires configurable acceptance thresholds).

Enforced constraints:
- Unit test failure blocks entering Correctness/Benchmark (性能验收).
- A correctness failure blocks benchmarking and always refuses acceptance.
- A metric regressing beyond max_regression_pct forces a rollback.
- An optimization may only be accepted with a passed correctness check.
"""
from dataclasses import dataclass

ACCEPT = "accept"
ROLLBACK = "rollback"
ITERATE = "iterate"
INCONCLUSIVE = "inconclusive"


class BlockedTransition(ValueError):
    """A plan step violated an acceptance constraint and was refused."""


@dataclass(frozen=True)
class AcceptancePolicy:
    primary_metric: str = "output_throughput"
    min_improvement_pct: float = 0.0
    max_regression_pct: float = 1.0


def _tool_result(evidence, state, tool):
    return evidence.get(state, {}).get(tool)


def _tests_passed(result):
    counts = result.get("counts")
    return (result.get("status") == "succeeded" and bool(counts)
            and counts.get("passed", 0) > 0
            and not counts.get("failures") and not counts.get("errors"))


class SafetyGuard:
    """Checks semantic preconditions for transitions and verdicts for Evaluate."""

    def __init__(self, policy=None):
        self.policy = policy or AcceptancePolicy()

    def check_transition(self, machine, to, evidence):
        """Raise BlockedTransition when a transition violates a constraint."""
        if to in ("Correctness", "Benchmark"):
            tests = _tool_result(evidence, "Test", "run_tests")
            if tests is not None and not _tests_passed(tests):
                raise BlockedTransition(
                    "Unit tests failed; performance acceptance is blocked")
        if to == "Benchmark":
            correctness = _tool_result(evidence, "Correctness", "run_correctness")
            if correctness is not None and not correctness.get("passed"):
                raise BlockedTransition(
                    "Correctness failed; the change may not be benchmarked")
        if to == "Hypothesis" and machine.state == "Evaluate":
            if machine.iteration >= machine.max_iterations:
                raise BlockedTransition(
                    "Iteration limit reached; write the report instead")

    def evaluate(self, evidence):
        """Decide accept/rollback/iterate/inconclusive from recorded evidence."""
        tests = _tool_result(evidence, "Test", "run_tests")
        correctness = _tool_result(evidence, "Correctness", "run_correctness")
        comparison = _tool_result(evidence, "Benchmark", "compare_experiments")
        if tests is not None and not _tests_passed(tests):
            return {"decision": INCONCLUSIVE,
                    "reason": "unit tests failed; the evaluation is void"}
        if correctness is not None and not correctness.get("passed"):
            return {"decision": ROLLBACK, "reason": "correctness regression detected"}
        if comparison is None:
            return {"decision": INCONCLUSIVE,
                    "reason": "no benchmark comparison evidence to evaluate"}
        metrics = comparison.get("metrics", {})
        if self.policy.primary_metric not in metrics:
            raise ValueError(f"comparison report lacks {self.policy.primary_metric}")
        regressions = sorted(
            name for name, row in metrics.items()
            if row["improvement_pct"]["median"] < -self.policy.max_regression_pct)
        if regressions:
            return {"decision": ROLLBACK,
                    "reason": f"metrics regressed beyond tolerance: {regressions}"}
        gain = metrics[self.policy.primary_metric]["improvement_pct"]["median"]
        if gain >= self.policy.min_improvement_pct:
            if correctness is not None and correctness.get("passed"):
                return {"decision": ACCEPT, "improvement_pct": gain,
                        "reason": f"{self.policy.primary_metric} improved by {gain:+.3f}%"}
            return {"decision": ITERATE,
                    "reason": "gain achieved but correctness verification is missing"}
        return {"decision": ITERATE,
                "reason": (f"{self.policy.primary_metric} gain {gain:+.3f}% is below "
                           f"the {self.policy.min_improvement_pct}% threshold")}

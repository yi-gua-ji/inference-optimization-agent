"""Acceptance rules and hard execution constraints for agent tasks.

Every threshold lives in AcceptancePolicy so no acceptance rule is hard-coded
into an agent prompt (项目书.md requires configurable acceptance thresholds).

Enforced constraints:
- Unit test failure blocks entering Correctness/Benchmark (性能验收).
- A correctness failure blocks benchmarking and always refuses acceptance.
- A metric regressing beyond its tolerance (per-metric regression_tolerances
  with max_regression_pct as the fallback) forces a rollback.
- An optimization may only be accepted with a passed correctness check.
- Strict mode additionally refuses acceptance when unit-test or correctness
  evidence is missing entirely.
"""
from dataclasses import dataclass, field

ACCEPT = "accept"
ROLLBACK = "rollback"
ITERATE = "iterate"
INCONCLUSIVE = "inconclusive"


class BlockedTransition(ValueError):
    """A plan step violated an acceptance constraint and was refused."""


@dataclass(frozen=True)
class AcceptancePolicy:
    """Acceptance thresholds.

    The default regression tolerances come from the 2026-12-15 A/A stability
    experiment (48 runs, four workload configurations, see
    experiments/agent/RESULTS.md): each tolerance covers the worst observed
    same-config rerun noise with headroom. p50 TTFT under concurrency is
    dominated by quantile quantization noise (up to ~20%), so acceptance must
    lean on p95/p99 rather than p50.
    """

    primary_metric: str = "output_throughput"
    min_improvement_pct: float = 0.0
    max_regression_pct: float = 1.0
    regression_tolerances: dict = field(default_factory=lambda: {
        "request_throughput": 1.0,
        "output_throughput": 1.0,
        "p50_ttft_ms": 25.0,
        "p95_ttft_ms": 3.0,
        "p99_ttft_ms": 12.0,
        "p50_tpot_ms": 3.5,
        "p95_tpot_ms": 0.5,
        "p99_tpot_ms": 0.5,
        "p50_e2el_ms": 0.5,
        "p95_e2el_ms": 0.5,
        "p99_e2el_ms": 0.75,
    })
    strict: bool = False

    def tolerance_for(self, metric):
        return self.regression_tolerances.get(metric, self.max_regression_pct)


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
        if self.policy.strict and to in ("Correctness", "Benchmark", "Evaluate"):
            if _tool_result(evidence, "Test", "run_tests") is None:
                raise BlockedTransition(
                    f"Strict acceptance requires recorded unit tests before {to}")
        if self.policy.strict and to in ("Benchmark", "Evaluate"):
            if _tool_result(evidence, "Correctness", "run_correctness") is None:
                raise BlockedTransition(
                    f"Strict acceptance requires a correctness check before {to}")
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
            if machine.iteration >= machine.max_iterations - 1:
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
        if self.policy.strict and (tests is None or correctness is None):
            return {"decision": ITERATE,
                    "reason": "strict acceptance requires unit-test and correctness "
                              "evidence for the current candidate"}
        metrics = comparison.get("metrics", {})
        if self.policy.primary_metric not in metrics:
            raise ValueError(f"comparison report lacks {self.policy.primary_metric}")
        regressions = []
        for name in sorted(metrics):
            median = metrics[name]["improvement_pct"]["median"]
            tolerance = self.policy.tolerance_for(name)
            if median < -tolerance:
                regressions.append(f"{name} ({median:+.3f}%, tolerance -{tolerance}%)")
        if regressions:
            return {"decision": ROLLBACK,
                    "reason": "metrics regressed beyond tolerance: " + "; ".join(regressions)}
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

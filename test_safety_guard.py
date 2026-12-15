import unittest

from agent.safety_guard import (ACCEPT, INCONCLUSIVE, ITERATE, ROLLBACK,
                                AcceptancePolicy, SafetyGuard)
from agent.state_machine import TaskStateMachine

PASSING_TESTS = {"status": "succeeded",
                 "counts": {"tests": 2, "passed": 2, "failures": 0, "errors": 0}}
FAILING_TESTS = {"status": "succeeded",
                 "counts": {"tests": 2, "passed": 1, "failures": 1, "errors": 0}}
PASSING_CORRECTNESS = {"passed": True, "samples": 2}
FAILING_CORRECTNESS = {"passed": False, "samples": 2}


def comparison(**metrics):
    return {"metrics": {name: {"better": "higher",
                               "improvement_pct": {"median": value}}
                        for name, value in metrics.items()}}


GOOD = comparison(output_throughput=5.0, p95_ttft_ms=1.0)
REGRESSED = comparison(output_throughput=-5.0)
NO_GAIN = comparison(output_throughput=0.1)


class SafetyGuardTests(unittest.TestCase):
    def setUp(self):
        self.guard = SafetyGuard()

    def test_accept_requires_tests_correctness_and_gain(self):
        evidence = {"Test": {"run_tests": PASSING_TESTS},
                    "Correctness": {"run_correctness": PASSING_CORRECTNESS},
                    "Benchmark": {"compare_experiments": GOOD}}
        verdict = self.guard.evaluate(evidence)
        self.assertEqual(verdict["decision"], ACCEPT)

    def test_gain_without_correctness_cannot_be_accepted(self):
        evidence = {"Test": {"run_tests": PASSING_TESTS},
                    "Benchmark": {"compare_experiments": GOOD}}
        self.assertEqual(self.guard.evaluate(evidence)["decision"], ITERATE)

    def test_correctness_failure_rolls_back(self):
        evidence = {"Test": {"run_tests": PASSING_TESTS},
                    "Correctness": {"run_correctness": FAILING_CORRECTNESS},
                    "Benchmark": {"compare_experiments": GOOD}}
        self.assertEqual(self.guard.evaluate(evidence)["decision"], ROLLBACK)

    def test_regression_beyond_tolerance_rolls_back(self):
        guard = SafetyGuard(AcceptancePolicy(max_regression_pct=1.0))
        evidence = {"Benchmark": {"compare_experiments": REGRESSED}}
        self.assertEqual(guard.evaluate(evidence)["decision"], ROLLBACK)

    def test_gain_below_threshold_iterates(self):
        guard = SafetyGuard(AcceptancePolicy(min_improvement_pct=1.0))
        evidence = {"Test": {"run_tests": PASSING_TESTS},
                    "Correctness": {"run_correctness": PASSING_CORRECTNESS},
                    "Benchmark": {"compare_experiments": NO_GAIN}}
        self.assertEqual(guard.evaluate(evidence)["decision"], ITERATE)

    def test_per_metric_tolerances_override_the_fallback(self):
        policy = AcceptancePolicy(regression_tolerances={"custom_metric_ms": 2.5})
        report = comparison(output_throughput=5.0, custom_metric_ms=-1.5)
        evidence = {"Test": {"run_tests": PASSING_TESTS},
                    "Correctness": {"run_correctness": PASSING_CORRECTNESS},
                    "Benchmark": {"compare_experiments": report}}
        self.assertEqual(SafetyGuard(policy).evaluate(evidence)["decision"], ACCEPT)
        verdict = SafetyGuard().evaluate(evidence)
        self.assertEqual(verdict["decision"], ROLLBACK)
        self.assertIn("custom_metric_ms", verdict["reason"])

    def test_calibrated_tolerances_absorb_recorded_a_a_noise(self):
        # Worst same-config rerun noise recorded by the A/A experiment must not
        # trigger a rollback on an otherwise clean candidate.
        noise = {"p50_ttft_ms": -19.7, "p95_ttft_ms": -2.13, "p99_ttft_ms": -9.29,
                 "p50_tpot_ms": -2.82, "p95_tpot_ms": -0.25, "p99_tpot_ms": -0.27,
                 "p50_e2el_ms": -0.27, "p95_e2el_ms": -0.28, "p99_e2el_ms": -0.48}
        metrics = dict(noise)
        metrics["output_throughput"] = 5.0
        evidence = {"Test": {"run_tests": PASSING_TESTS},
                    "Correctness": {"run_correctness": PASSING_CORRECTNESS},
                    "Benchmark": {"compare_experiments": comparison(**metrics)}}
        self.assertEqual(SafetyGuard().evaluate(evidence)["decision"], ACCEPT)

    def test_strict_mode_refuses_missing_test_evidence(self):
        machine = TaskStateMachine()
        for state in ("Plan", "Inspect", "Baseline", "Hypothesis", "Test",
                      "Correctness"):
            machine.transition(state)
        guard = SafetyGuard(AcceptancePolicy(strict=True))
        with self.assertRaises(ValueError):
            guard.check_transition(machine, "Benchmark", {})

    def test_strict_mode_refuses_acceptance_without_correctness(self):
        guard = SafetyGuard(AcceptancePolicy(strict=True))
        evidence = {"Test": {"run_tests": PASSING_TESTS},
                    "Benchmark": {"compare_experiments": GOOD}}
        self.assertEqual(guard.evaluate(evidence)["decision"], ITERATE)

    def test_missing_comparison_is_inconclusive(self):
        self.assertEqual(self.guard.evaluate({})["decision"], INCONCLUSIVE)
        evidence = {"Test": {"run_tests": PASSING_TESTS}}
        self.assertEqual(self.guard.evaluate(evidence)["decision"], INCONCLUSIVE)

    def test_failed_tests_block_correctness_and_benchmark(self):
        machine = TaskStateMachine()
        for state in ("Plan", "Inspect", "Baseline", "Hypothesis", "Test"):
            machine.transition(state)
        evidence = {"Test": {"run_tests": FAILING_TESTS}}
        for target in ("Correctness", "Benchmark"):
            with self.assertRaises(ValueError):
                self.guard.check_transition(machine, target, evidence)

    def test_failed_correctness_blocks_benchmark(self):
        machine = TaskStateMachine()
        for state in ("Plan", "Inspect", "Baseline", "Hypothesis", "Test",
                      "Correctness"):
            machine.transition(state)
        evidence = {"Correctness": {"run_correctness": FAILING_CORRECTNESS}}
        with self.assertRaises(ValueError):
            self.guard.check_transition(machine, "Benchmark", evidence)

    def test_absent_tests_do_not_block_a_config_study(self):
        machine = TaskStateMachine()
        for state in ("Plan", "Inspect", "Baseline", "Hypothesis", "Test",
                      "Benchmark"):
            machine.transition(state)
        self.guard.check_transition(machine, "Evaluate", {})

    def test_evaluate_requires_iteration_budget_to_loop(self):
        machine = TaskStateMachine(max_iterations=1)
        for state in ("Plan", "Inspect", "Baseline"):
            machine.transition(state)
        machine.transition("Hypothesis")
        machine.transition("Test")
        machine.transition("Benchmark")
        machine.transition("Evaluate")
        self.guard.check_transition(machine, "Hypothesis", {})
        machine.transition("Hypothesis")
        machine.transition("Test")
        machine.transition("Benchmark")
        machine.transition("Evaluate")
        with self.assertRaises(ValueError):
            self.guard.check_transition(machine, "Hypothesis", {})


if __name__ == "__main__":
    unittest.main()

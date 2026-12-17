import unittest

from agent.budget import Budget
from microbench.calibration_policy import verdict


class CommitFiveTests(unittest.TestCase):
    def test_policy_rejects_non_finite_improvements(self):
        policy = {"scenarios": {"S4": {"regression_tolerance_pct": 3.5,
                                       "min_improvement_pct": 3.5}}}
        with self.assertRaises(ValueError):
            verdict("S4", float("inf"), policy)
        with self.assertRaises(ValueError):
            verdict("S4", float("nan"), policy)
        with self.assertRaises(ValueError):
            verdict("S4", float("-inf"), policy)
        with self.assertRaises(ValueError):
            verdict("S4", "0.5", policy)
        self.assertEqual(verdict("S4", 1.0, policy), "WITHIN_TOLERANCE")

    def test_microbenchmark_budget_limits_calls_and_samples(self):
        budget = Budget(max_microbenchmark_calls=2,
                        max_microbenchmark_samples=100)
        budget.plan_microbenchmark(50)
        self.assertTrue(budget.reserve_tool("run_microbenchmark"))
        budget.note_microbenchmark(50)
        budget.plan_microbenchmark(50)
        self.assertTrue(budget.reserve_tool("run_microbenchmark"))
        budget.note_microbenchmark(50)
        budget.plan_microbenchmark(50)
        self.assertFalse(budget.reserve_tool("run_microbenchmark"))
        budget.plan_microbenchmark(200)
        self.assertFalse(budget.reserve_tool("run_microbenchmark"))


if __name__ == "__main__":
    unittest.main()

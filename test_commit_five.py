import json
import unittest
from pathlib import Path

from agent.budget import Budget
from microbench.calibration_policy import verdict
from microbench.campaign_validation import validate_campaign, \
    verify_saved_deltas
from microbench.presets import clean_scenarios, preset_samples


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

    def test_scenarios_validated_against_S1_S6(self):
        self.assertEqual(clean_scenarios(["S4", "S4", "S1"]), ["S4", "S1"])
        with self.assertRaises(ValueError):
            clean_scenarios([])
        with self.assertRaises(ValueError):
            clean_scenarios(["S7"])
        with self.assertRaises(ValueError):
            clean_scenarios(["S1", "S1", "S9"])

    def test_preset_samples_are_program_controlled(self):
        self.assertEqual(preset_samples("formal"), 500)
        with self.assertRaises(ValueError):
            preset_samples("unlimited")

    def test_microbenchmark_budget_limits_calls_and_samples(self):
        # Budget accounts for ALL scenarios in a run: smoke x 6 = 180.
        budget = Budget(max_microbenchmark_calls=3,
                        max_microbenchmark_samples=300)
        self.assertTrue(budget.reserve_tool(
            "run_microbenchmark", plan={"preset": "smoke"}))
        self.assertEqual(budget.microbenchmark_samples, 180)
        self.assertFalse(budget.reserve_tool(
            "run_microbenchmark", plan={"preset": "smoke"}))
        self.assertTrue(budget.reserve_tool(
            "run_microbenchmark", plan={"preset": "smoke",
                                        "scenarios": ["S4"]}))
        self.assertEqual(budget.microbenchmark_samples, 210)
        self.assertFalse(budget.reserve_tool(
            "run_microbenchmark", plan={"preset": "standard"}))

    def test_budget_rejects_unknown_preset_and_empty_scenarios(self):
        budget = Budget()
        self.assertFalse(budget.reserve_tool(
            "run_microbenchmark", plan={"preset": "unlimited"}))
        self.assertFalse(budget.reserve_tool(
            "run_microbenchmark", plan={"preset": "smoke", "scenarios": []}))
        self.assertEqual(budget.microbenchmark_calls, 0)

    def test_reserve_tool_charges_atomically_from_preset(self):
        """Real call chain: the controller passes only the model's inputs;
        the sample count is computed from the preset inside reserve_tool
        and pre-charged even when the execution later fails."""
        budget = Budget(max_microbenchmark_calls=1,
                        max_microbenchmark_samples=600)
        self.assertTrue(budget.reserve_tool(
            "run_microbenchmark", plan={"preset": "standard"}))
        self.assertEqual(budget.microbenchmark_calls, 1)
        self.assertEqual(budget.microbenchmark_samples, 600)
        # failed execution does not refund; second call must be rejected
        self.assertFalse(budget.reserve_tool(
            "run_microbenchmark", plan={"preset": "formal"}))
        self.assertEqual(budget.microbenchmark_calls, 1)

    def test_validate_campaign_rejects_foreign_batch(self):
        import shutil
        import tempfile
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        campaign = {"config_sha256": "deadbeef",
                    "config": {"pairs": 1, "samples": 2, "warmup": 1,
                               "gc_policy": "off_timed",
                               "scenarios": ["S1"],
                               "golden_manifest_sha256": "g"}}
        (campaign_path := Path(tmp) / "campaign.json").write_text(
            json.dumps(campaign), encoding="utf-8")
        summary = {"batch_id": "pair01-a", "config_sha256": "deadbeef",
                   "results": {}}
        (Path(tmp) / "summary-pair01-a.json").write_text(
            json.dumps(summary), encoding="utf-8")
        foreign = dict(summary, config_sha256="foreign")
        (Path(tmp) / "summary-pair01-ap.json").write_text(
            json.dumps(foreign), encoding="utf-8")
        with self.assertRaises(ValueError):
            validate_campaign(Path(tmp))


if __name__ == "__main__":
    unittest.main()

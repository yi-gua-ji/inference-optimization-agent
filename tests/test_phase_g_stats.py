"""Phase G-01.5 Commit 2 counter-example tests for strict cost & identity stats.

Covers strict version/pairing validation, multi-repeat cost aggregation from
per-run evaluation.json (never ARM_RESULTS.json), missing cost fields,
INVALID_EXPERIMENT quarantine, task-clustered bootstrap, Pass@3 / Pass^3 /
Cost per Successful Task and the descriptive 2x2 factorial decomposition.
"""
import json
import random
import statistics
import tempfile
import unittest
from pathlib import Path

from experiments.agent import compare_c6_arms as compare
from experiments.agent import phase_g_stats as stats

ROOT = Path(__file__).resolve().parent.parent
ARMS = ("base", "memory_only", "skills_only", "full")
VERSION = "g01-formal-20261225"
COMMIT = "0123456789abcdef"
HASHES = {arm: f"hash-{arm}" for arm in ARMS}
MISSING = object()


class FixtureMixin:
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "runs"
        self.root.mkdir()
        self.task_index = {
            "T01": {"task_id": "T01", "dataset": "dev", "kind": "analysis"},
            "T02": {"task_id": "T02", "dataset": "dev", "kind": "analysis"},
            "T03": {"task_id": "T03", "dataset": "held_out", "kind": "analysis"},
        }
        self.manifest = {
            "campaign_version": VERSION,
            "git_commit": COMMIT,
            "arms": {arm: {"arm_config_sha256": HASHES[arm]} for arm in ARMS},
            "snapshot_sha256": "snap-AAA",
            "skills_context_sha256": "skills-AAA",
        }

    def write_run(self, arm, task_id, repeat, *, formal=True,
                  status="passed", score=100, cost=None, overrides=None):
        task_dir = self.root / arm / task_id / f"r{repeat:02d}"
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / "report.json").write_text(
            json.dumps({"status": "finished",
                        "structured_result": {"conclusion": "done",
                                              "evidence_refs": ["experiments/agent/RESULTS.md"]}}),
            encoding="utf-8")
        (task_dir / "trace.jsonl").write_text(
            json.dumps({"event": "tool_finished", "tool": "read_experiment",
                        "status": "succeeded"}) + "\n", encoding="utf-8")
        payload = {
            "arm": arm,
            "run_id": f"{arm}/{task_id}/r{repeat:02d}",
            "task_id": task_id,
            "repeat": repeat,
            "dataset": self.task_index[task_id]["dataset"],
            "kind": self.task_index[task_id]["kind"],
            "condition": arm,
            "experiment_audit": {"valid": True, "condition": arm,
                                 "violations": [], "evidence": {}},
            "campaign_version": VERSION if formal else None,
            "arm_config_sha256": HASHES[arm] if formal else None,
            "git_commit": COMMIT if formal else None,
            "memory_snapshot_sha256": "snap-AAA" if formal else None,
            "skills_context_sha256": "skills-AAA" if formal else None,
            "wall_seconds": 10.0 + repeat,
            "cost": {
                "input_tokens": 100 * repeat,
                "output_tokens": 20 * repeat,
                "llm_calls": 3 * repeat,
                "tool_calls": 2 * repeat,
                "benchmark_calls": 1,
                "gpu_benchmark_calls": 1,
                "actual_cost_usd": 0.01 * repeat,
            },
            "evaluation": {
                "task_id": task_id,
                "execution_status": "finished",
                "evaluation_status": status,
                "optimization_status": "inconclusive",
                "score": score,
                "raw_score": score,
                "veto_triggered": False,
                "veto_reasons": [],
                "vetoes": [],
                "rubric": {},
                "details": {},
            },
        }
        if cost is not None:
            for key, value in cost.items():
                if value is MISSING:
                    payload["cost"].pop(key, None)
                else:
                    payload["cost"][key] = value
        for key, value in (overrides or {}).items():
            if value is MISSING:
                payload.pop(key, None)
            else:
                payload[key] = value
        path = task_dir / "evaluation.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def write_matrix(self, arms=ARMS, repeats=3, task_index=None, **kwargs):
        task_index = task_index or self.task_index
        for arm in arms:
            for task_id in task_index:
                for repeat in range(1, repeats + 1):
                    self.write_run(arm, task_id, repeat, **kwargs)

    def compare(self, arms=ARMS, repeats=3, task_index=None, **kwargs):
        return compare.build_comparison(
            arms, repeats=repeats, out_root=self.root,
            task_index=task_index or self.task_index, **kwargs)


class VersionIdentityCounterExamples(FixtureMixin, unittest.TestCase):
    def test_formal_rejects_null_campaign_version_and_arm_config_sha256(self):
        self.write_matrix(formal=False)
        with self.assertRaises(compare.ComparisonError) as ctx:
            self.compare(formal=True)
        issues = ctx.exception.issues
        self.assertIn("version_identity", issues["base"])
        self.assertEqual(issues["base"]["version_identity"][0]["reason"],
                         stats.LEGACY_VERSION_STATUS)
        data = stats.load_arm_data("base", repeats=3, out_root=self.root,
                                   task_index=self.task_index)
        self.assertEqual(data["version_check"], stats.LEGACY_VERSION_STATUS)
        self.assertNotEqual(data["version_check"], "clean")
        # Legacy analysis requires explicit --allow-legacy and is not formal.
        report = self.compare(formal=True, allow_legacy=True)
        self.assertFalse(report["formal_comparison"])
        self.assertEqual(report["legacy_note"], stats.LEGACY_VERSION_STATUS)
        self.assertEqual(report["validation"]["version_check"],
                         stats.LEGACY_VERSION_STATUS)

    def test_formal_rejects_mixed_git_commit(self):
        self.write_matrix()
        self.write_run("base", "T02", 2, overrides={
            "git_commit": "ffffffffffffffff",
            "arm_config_sha256": HASHES["base"]})
        with self.assertRaises(compare.ComparisonError) as ctx:
            self.compare(formal=True, manifest=self.manifest)
        self.assertIn("git_commit_mismatch", ctx.exception.issues["_campaign"])
        self.assertIn("contamination", ctx.exception.issues["base"])

    def test_formal_rejects_memory_snapshot_change(self):
        self.write_matrix()
        bad = self.write_run("memory_only", "T02", 2, overrides={
            "memory_snapshot_sha256": "snap-CHANGED",
            "arm_config_sha256": "hash-changed-memory"})
        with self.assertRaises(compare.ComparisonError) as ctx:
            self.compare(formal=True, manifest=self.manifest)
        mismatches = ctx.exception.issues["memory_only"]["manifest_mismatch"]
        self.assertTrue(any(m["field"] == "memory_snapshot_sha256"
                            and m["expected"] == "snap-AAA"
                            for m in mismatches))
        self.assertIn("contamination", ctx.exception.issues["memory_only"])
        self.assertTrue(bad.is_file())

    def test_formal_rejects_skills_content_change(self):
        self.write_matrix()
        self.write_run("skills_only", "T03", 1, overrides={
            "skills_context_sha256": "skills-CHANGED",
            "arm_config_sha256": "hash-changed-skills"})
        with self.assertRaises(compare.ComparisonError) as ctx:
            self.compare(formal=True, manifest=self.manifest)
        mismatches = ctx.exception.issues["skills_only"]["manifest_mismatch"]
        self.assertTrue(any(m["field"] == "skills_context_sha256"
                            and m["expected"] == "skills-AAA"
                            for m in mismatches))

    def test_missing_experiment_audit_is_never_valid(self):
        self.write_matrix()
        self.write_run("base", "T01", 1,
                       overrides={"experiment_audit": MISSING})
        self.write_run("base", "T02", 1, overrides={
            "experiment_audit": {"valid": False, "violations": ["x"]}})
        with self.assertRaises(compare.ComparisonError) as ctx:
            self.compare(formal=True, manifest=self.manifest)
        self.assertEqual(ctx.exception.issues["base"]["missing_cells"],
                         [{"task_id": "T01", "repeat": 1,
                           "reason": "quarantined INVALID_EXPERIMENT / audit invalid"},
                          {"task_id": "T02", "repeat": 1,
                           "reason": "quarantined INVALID_EXPERIMENT / audit invalid"}])
        # Non-formal inspection never marks unaudited rows valid either.
        data = stats.load_arm_data("base", repeats=3, out_root=self.root,
                                   task_index=self.task_index)
        unaudited = {(r["task_id"], r["repeat"]) for r in data["unaudited_rows"]}
        self.assertEqual(unaudited, {("T01", 1)})
        quarantined = {(r["task_id"], r["repeat"])
                       for r in data["invalid_rows"]}
        self.assertEqual(quarantined, {("T02", 1)})
        for row in data["rows"]:
            if (row["task_id"], row["repeat"]) in unaudited:
                self.assertFalse(row["audit_valid"])


class StrictPairingCounterExamples(FixtureMixin, unittest.TestCase):
    def test_extra_repeat_T07_r04_rejected(self):
        self.task_index["T07"] = {"task_id": "T07", "dataset": "dev",
                                  "kind": "execution"}
        self.write_matrix()
        for arm in ARMS:
            self.write_run(arm, "T07", 4)
        with self.assertRaises(compare.ComparisonError) as ctx:
            self.compare()
        for arm in ARMS:
            self.assertIn({"task_id": "T07", "repeat": 4},
                          ctx.exception.issues[arm]["extra_cells"])

    def test_same_task_repeat_overwrite_rejected(self):
        self.write_matrix()
        # Simulate r02 being overwritten by the r01 record instead of a new run.
        self.write_run("base", "T01", 2, overrides={
            "repeat": 1, "run_id": "base/T01/r01"})
        with self.assertRaises(compare.ComparisonError) as ctx:
            self.compare()
        issues = ctx.exception.issues["base"]
        self.assertTrue(issues["duplicates"])
        self.assertTrue(issues["path_mismatches"])
        self.assertIn({"task_id": "T01", "repeat": 2,
                       "reason": "no valid evaluation.json"},
                      issues["missing_cells"])

    def test_path_task_repeat_arm_mismatch_rejected(self):
        self.write_matrix()
        self.write_run("base", "T01", 1, overrides={"task_id": "T02"})
        self.write_run("base", "T02", 1, overrides={"repeat": 3})
        self.write_run("base", "T03", 1, overrides={
            "arm": "full", "condition": "full",
            "arm_config_sha256": HASHES["full"]})
        with self.assertRaises(compare.ComparisonError) as ctx:
            self.compare()
        issues = ctx.exception.issues["base"]["path_mismatches"]
        joined = " ".join(" ".join(item["issues"]) for item in issues)
        self.assertIn("path task_id", joined)
        self.assertIn("path repeat", joined)
        self.assertIn("entry arm", joined)

    def test_invalid_experiment_quarantined_and_reported(self):
        self.write_matrix()
        self.write_run("base", "T03", 3, overrides={
            "condition": "INVALID_EXPERIMENT",
            "experiment_audit": {"valid": False,
                                 "condition": "INVALID_EXPERIMENT",
                                 "violations": ["memory_off_forbidden_tool_events"]}},
            cost={"actual_cost_usd": 999.0})
        # Claiming the complete 3-task experiment must fail, not silently drop.
        with self.assertRaises(compare.ComparisonError) as ctx:
            self.compare()
        self.assertIn({"task_id": "T03", "repeat": 3,
                       "reason": "quarantined INVALID_EXPERIMENT / audit invalid"},
                      ctx.exception.issues["base"]["missing_cells"])
        # Declared subset excluding that cell still reports the quarantine.
        subset = {"T01": self.task_index["T01"],
                  "T02": self.task_index["T02"]}
        report = self.compare(task_index=subset)
        quarantined = report["invalid_experiment_runs"]["base"]
        self.assertEqual(len(quarantined), 1)
        self.assertEqual(quarantined[0]["task_id"], "T03")
        self.assertEqual(quarantined[0]["repeat"], 3)
        self.assertEqual(report["invalid_count"], 1)
        self.assertEqual(report["official_cells"], 4 * 2 * 3)
        base_arm = report["arms"]["base"]
        self.assertEqual(base_arm["official_cells"], 6)
        self.assertEqual(base_arm["invalid_count"], 1)
        self.assertNotIn(999.0,
                         [v for v in [base_arm["cost"]["fields"]["actual_cost_usd"]["sum"]]])


class CostAggregationCounterExamples(FixtureMixin, unittest.TestCase):
    def test_three_repeats_distinct_costs_aggregated_not_last_only(self):
        c1, c2, c3 = 0.11, 0.23, 0.47
        t1, t2, t3 = 1000, 2000, 4000
        for repeat, usd, tokens in ((1, c1, t1), (2, c2, t2), (3, c3, t3)):
            self.write_run("base", "T01", repeat,
                           cost={"actual_cost_usd": usd, "input_tokens": tokens})
            self.write_run("memory_only", "T01", repeat,
                           cost={"actual_cost_usd": usd * 2,
                                 "input_tokens": tokens + 10})
        # ARM_RESULTS.json is a derived report with deliberately wrong cost.
        (self.root / "base" / "ARM_RESULTS.json").write_text(
            json.dumps({"cost": {"actual_cost_usd": {"sum": 999.0},
                                 "input_tokens": {"sum": 999999}}}),
            encoding="utf-8")
        one_task = {"T01": self.task_index["T01"]}
        rows = stats.load_run_rows(["base", "memory_only"], repeats=3,
                                   out_root=self.root,
                                   task_index=one_task, formal=True,
                                   manifest=self.manifest)
        required = set(stats.COST_FIELDS) | {
            "campaign_version", "arm_config_sha256", "condition",
            "experiment_audit", "repeat", "task_id", "arm"}
        for row in rows:
            self.assertTrue(required.issubset(row))
        base_rows = [r for r in rows if r["arm"] == "base"]
        self.assertEqual([r["actual_cost_usd"] for r in base_rows],
                         [c1, c2, c3])
        agg = stats.aggregate_cost(base_rows)
        self.assertEqual(agg["fields"]["actual_cost_usd"]["sum"],
                         round(c1 + c2 + c3, 6))
        self.assertEqual(agg["fields"]["input_tokens"]["sum"], t1 + t2 + t3)
        self.assertFalse(agg["cost_unknown"])
        self.assertEqual(agg["total_cost_usd"], round(c1 + c2 + c3, 6))
        report = self.compare(arms=("base", "memory_only"),
                              task_index=one_task, formal=True,
                              manifest=self.manifest)
        arm = report["arms"]["base"]
        self.assertEqual(arm["cost"]["fields"]["actual_cost_usd"]["sum"],
                         round(c1 + c2 + c3, 6))
        self.assertEqual(arm["cost"]["fields"]["input_tokens"]["sum"],
                         t1 + t2 + t3)
        self.assertEqual(arm["reported_summary"]["cost"]["actual_cost_usd"]["sum"],
                         999.0)
        self.assertEqual(arm["cost_per_successful_task"],
                         round((c1 + c2 + c3) / 3, 6))
        paired = report["pairs_vs_base"]["memory_only"]["cost_deltas"]["fields"]
        self.assertEqual(paired["actual_cost_usd"]["total_delta"],
                         round(c1 + c2 + c3, 6))
        self.assertEqual(paired["input_tokens"]["total_delta"], 30)

    def test_missing_cost_field_is_none_not_zero(self):
        self.write_matrix()
        self.write_run("base", "T01", 1,
                       cost={"input_tokens": MISSING,
                             "actual_cost_usd": MISSING})
        self.write_run("base", "T01", 2,
                       cost={"input_tokens": 500, "actual_cost_usd": 0.2})
        self.write_run("base", "T01", 3,
                       cost={"input_tokens": 700, "actual_cost_usd": 0.3})
        rows = stats.load_run_rows(["base", "full"], repeats=3,
                                   out_root=self.root,
                                   task_index=self.task_index, formal=True,
                                   manifest=self.manifest)
        missing = [r for r in rows
                   if r["arm"] == "base" and r["repeat"] == 1][0]
        self.assertIsNone(missing["input_tokens"])
        self.assertIsNone(missing["cost"]["input_tokens"])
        self.assertIsNone(missing["actual_cost_usd"])
        self.assertTrue(missing["cost_unknown"])
        self.assertIn("input_tokens", missing["missing_cost_fields"])
        self.assertIn("actual_cost_usd", missing["missing_cost_fields"])
        self.assertEqual(missing["llm_calls"], 3)
        base_rows = [r for r in rows if r["arm"] == "base"]
        agg = stats.aggregate_cost(base_rows)
        expected_tokens = sum(r["cost"]["input_tokens"] for r in base_rows
                              if r["cost"]["input_tokens"] is not None)
        expected_calls = sum(r["cost"]["llm_calls"] for r in base_rows)
        self.assertEqual(agg["fields"]["input_tokens"]["sum"], expected_tokens)
        self.assertEqual(agg["fields"]["input_tokens"]["missing"], 1)
        self.assertIn("input_tokens", agg["missing_cost_fields"])
        self.assertTrue(agg["cost_unknown"])
        self.assertIsNone(agg["total_cost_usd"])
        self.assertEqual(agg["fields"]["llm_calls"]["sum"], expected_calls)
        report = self.compare(formal=True, manifest=self.manifest)
        self.assertTrue(report["cost_unknown"])
        self.assertIn("input_tokens", report["missing_cost_fields"])
        self.assertIsNone(report["arms"]["base"]["cost_per_successful_task"])


class StatisticalDesignCounterExamples(FixtureMixin, unittest.TestCase):
    def test_clustered_bootstrap_keeps_all_repeats_of_task_together(self):
        values_by_task = {
            "T01": {"base": [10.0, 10.0], "full": [10.0, 10.0]},
            "T02": {"base": [0.0, 0.0], "full": [0.0, 0.0]},
            "T03": {"base": [0.0, 0.0], "full": [0.0, 0.0]},
        }
        ci = stats.clustered_bootstrap_ci(values_by_task, n=4000, seed=42)
        rng = random.Random(42)
        keys = list(values_by_task)
        expected_mean, expected_median = [], []
        for _ in range(4000):
            pool = [v for key in rng.choices(keys, k=len(keys))
                    for vals in values_by_task[key].values() for v in vals]
            expected_mean.append(statistics.mean(pool))
            expected_median.append(statistics.median(pool))
        expected_mean.sort()
        expected_median.sort()
        self.assertEqual(ci["mean_ci95"],
                         [round(expected_mean[100], 6),
                          round(expected_mean[3900], 6)])
        self.assertEqual(ci["median_ci95"],
                         [round(expected_median[100], 6),
                          round(expected_median[3900], 6)])
        self.assertEqual(ci["clusters"], 3)
        # Row-level resampling of the same 12 numbers would give a narrower
        # upper bound; cluster resampling keeps all arms/repeats together.
        flat = [v for payload in values_by_task.values()
                for vals in payload.values() for v in vals]
        row_rng = random.Random(42)
        row_means = sorted(statistics.mean(
            row_rng.choices(flat, k=len(flat))) for _ in range(4000))
        row_mean_ci = [round(row_means[100], 6), round(row_means[3900], 6)]
        self.assertNotEqual(ci["mean_ci95"], row_mean_ci)
        self.assertGreater(ci["mean_ci95"][1], row_mean_ci[1])

    def test_pass_at_3_pass_3_cost_per_successful_task_and_factorial_interaction(self):
        # Controlled outcomes across 3 tasks x 3 repeats x 4 arms.
        outcomes = {
            "T01": {"base": 3, "memory_only": 2, "skills_only": 1, "full": 0},
            "T02": {"base": 0, "memory_only": 1, "skills_only": 2, "full": 3},
            "T03": {"base": 3, "memory_only": 3, "skills_only": 3, "full": 3},
        }
        for task_id, arms in outcomes.items():
            for arm, n_pass in arms.items():
                for repeat in (1, 2, 3):
                    status = "passed" if repeat <= n_pass else "failed"
                    self.write_run(
                        arm, task_id, repeat, status=status,
                        score=100 if status == "passed" else 0,
                        cost={"actual_cost_usd": 0.5})
        report = self.compare()
        base = report["arms"]["base"]
        # T01/T03 have >=1 pass; T02 has none -> 2/3.
        self.assertEqual(base["pass_at_3"], round(2 / 3, 6))
        # T01/T03 pass all 3; T02 passes none -> 2/3.
        self.assertEqual(base["pass_3"], round(2 / 3, 6))
        # 9 runs * 0.5 USD / 6 successful runs = 0.75.
        self.assertEqual(base["cost_per_successful_task"], 0.75)
        rows = stats.load_run_rows(["base"], 3, self.root, self.task_index,
                                   formal=True, manifest=self.manifest)
        self.assertEqual(stats.pass_at_3(rows, repeats=3), base["pass_at_3"])
        self.assertEqual(stats.pass_3(rows, repeats=3), base["pass_3"])
        # 2x2 factorial from four arm means: M main=15, S main=25, MxS=10.
        factorial = stats.factorial_2x2({
            "base": 10.0, "memory_only": 20.0,
            "skills_only": 30.0, "full": 50.0})
        self.assertEqual(factorial["main_effect_memory"], 15.0)
        self.assertEqual(factorial["main_effect_skills"], 25.0)
        self.assertEqual(factorial["interaction_memory_x_skills"], 10.0)
        self.assertIn("Descriptive-only", factorial["caveat"])
        # Report's factorial_2x2 is recomputed from official arm means.
        means = {arm: report["arms"][arm]["raw_score_mean"] for arm in ARMS}
        self.assertEqual(report["factorial_2x2"],
                         stats.factorial_2x2(means))
        self.assertIn("clusters", report["clustered_bootstrap_ci"])
        self.assertIn("NOT a true untouched retention set",
                      report["dataset_split_note"])


if __name__ == "__main__":
    unittest.main()

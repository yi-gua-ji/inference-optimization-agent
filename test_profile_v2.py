"""Windows-host tests for Phase F-01 Profiling V2.

No vllm/GPU is available here: microbench.profile_v2.build_state is replaced
by a fake scheduler that reproduces the waiting -> running -> decode
transition, so profiler boundaries, Golden validation, CSV/prof outputs and
caller-chain extraction can be asserted with the real cProfile/pstats stack.
"""
import cProfile
import csv
import json
import pstats
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from microbench import profile_v2


class FakeRequest:
    def __init__(self, request_id, num_prompt_tokens=128, max_tokens=16):
        self.request_id = request_id
        self.num_prompt_tokens = num_prompt_tokens
        self.num_computed_tokens = 0
        self.output_token_ids = []
        self.spec_token_ids = []
        self.max_tokens = max_tokens

    @property
    def num_tokens_with_spec(self):
        # Mirrors vLLM: prompt + accumulated output + pending spec tokens.
        return (self.num_prompt_tokens + len(self.output_token_ids)
                + len(self.spec_token_ids))

    def append_output_token_ids(self, token_ids):
        self.output_token_ids.extend(token_ids)


class FakeOutput:
    def __init__(self, scheduled):
        self.num_scheduled_tokens = scheduled
        self.total_num_scheduled_tokens = sum(scheduled.values())
        self.preempted_req_ids = set()


def allocate_slots():
    """Leaf in the fake caller chain: schedule -> token_budget -> allocate_slots."""
    return True


def token_budget():
    return allocate_slots()


class FakeScheduler:
    schedule_calls = 0

    def __init__(self, workload):
        self.waiting = [FakeRequest(f"req-{index}")
                        for index in range(workload["queued_requests"])]
        self.running = []
        self.finished_req_ids = set()
        self.workload = workload

    def schedule(self):
        type(self).schedule_calls += 1
        token_budget()
        budget = self.workload["max_num_batched_tokens"]
        scheduled = {}
        # vLLM prioritizes already-RUNNING requests over new WAITING ones.
        for request in self.running:
            count = min(request.num_tokens_with_spec -
                        request.num_computed_tokens, budget)
            if count <= 0:
                continue
            budget -= count
            scheduled[request.request_id] = count
            request.num_computed_tokens += count
            request.spec_token_ids.clear()
        for request in list(self.waiting)[:self.workload["max_num_seqs"]]:
            count = min(request.num_tokens_with_spec -
                        request.num_computed_tokens, budget)
            if count <= 0:
                break
            budget -= count
            scheduled[request.request_id] = count
            self.waiting.remove(request)
            request.num_computed_tokens += count
            request.spec_token_ids.clear()
            self.running.append(request)
        return FakeOutput(scheduled)


# Explicit expectations for the fake workload (S4: 64x128; S5: 128x128).
GOLDENS = {
    "prefill": {"scheduled_requests": 64, "scheduled_tokens": 8192},
    "decode": {"scheduled_requests": 64, "scheduled_tokens": 64},
    # 64 decode tokens + 64 waiting prefills (the last one chunked to 64
    # tokens) = 8192 tokens in the fake scheduler's budget loop.
    "mixed": {"scheduled_requests": 128, "scheduled_tokens": 8192},
}


class ProfileV2Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        FakeScheduler.schedule_calls = 0
        self.build = mock.patch.object(
            profile_v2, "build_state",
            side_effect=lambda worktree, workload: FakeScheduler(workload))
        self.build_mock = self.build.start()
        self.addCleanup(self.build.stop)

    def run_one(self, scenario="prefill", iterations=1, warmup=0, golden=None,
                profiler_factory=None, strict=True):
        return profile_v2.run_scenario(
            "fake-worktree", scenario, iterations, warmup,
            GOLDENS[scenario] if golden is None else golden,
            self.out, profiler_factory=profiler_factory, strict=strict)

    def test_build_state_called_for_every_iteration(self):
        summary = self.run_one("prefill", iterations=3, warmup=0)
        self.assertEqual(self.build_mock.call_count, 3)
        self.assertEqual(summary["validation"]["valid_iterations"], 3)
        self.assertEqual(summary["validation"]["invalid_iterations"], [])

    def test_build_state_called_for_warmup_too(self):
        self.run_one("prefill", iterations=2, warmup=3)
        self.assertEqual(self.build_mock.call_count, 5)

    def test_profiler_bracket_only_covers_schedule(self):
        events = []
        active = {"enabled": False}

        class SpyProfiler(cProfile.Profile):
            def enable(self):
                self.assert_clean = True
                events.append(("enable", FakeScheduler.schedule_calls))
                active["enabled"] = True
                super().enable()

            def disable(self):
                events.append(("disable", FakeScheduler.schedule_calls))
                active["enabled"] = False
                super().disable()

        original_summarize = profile_v2.summarize_state
        original_validate = profile_v2.validate_output

        def guarded_summarize(*args, **kwargs):
            self.assertFalse(active["enabled"],
                             "summarize_state ran while cProfile was enabled")
            return original_summarize(*args, **kwargs)

        def guarded_validate(*args, **kwargs):
            self.assertFalse(active["enabled"],
                             "validate_output ran while cProfile was enabled")
            return original_validate(*args, **kwargs)

        with mock.patch.object(profile_v2, "summarize_state", guarded_summarize), \
                mock.patch.object(profile_v2, "validate_output", guarded_validate):
            self.run_one("prefill", iterations=3, warmup=0,
                         profiler_factory=SpyProfiler)

        # pstats may call disable() idempotently while consolidating stats;
        # no further enable() is allowed outside the three measured brackets.
        self.assertEqual(events[:6], [("enable", 0), ("disable", 1),
                                      ("enable", 1), ("disable", 2),
                                      ("enable", 2), ("disable", 3)])
        self.assertEqual([event for event in events if event[0] == "enable"],
                         [("enable", 0), ("enable", 1), ("enable", 2)])
        self.assertFalse(active["enabled"])

    def test_invalid_iterations_are_recorded_and_raise(self):
        bad_golden = {"scheduled_requests": 999, "scheduled_tokens": 999}
        with self.assertRaises(profile_v2.ProfileValidationError):
            self.run_one("prefill", iterations=2, golden=bad_golden)
        validation = json.loads(
            (self.out / "prefill" / "validation.json").read_text(encoding="utf-8"))
        self.assertEqual(len(validation["records"]), 2)
        self.assertEqual([record["valid"] for record in validation["records"]],
                         [False, False])
        self.assertTrue(all(record["reasons"] for record in validation["records"]))
        self.assertEqual(validation["golden"], bad_golden)
        # Non-strict mode records the same invalidity without aborting.
        summary = self.run_one("prefill", iterations=1, golden=bad_golden,
                               strict=False)
        self.assertEqual(summary["validation"]["invalid_iterations"], [0])

    def test_csv_fields_are_complete(self):
        self.run_one("prefill", iterations=2)
        with (self.out / "prefill" / "stats.csv").open(
                newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = tuple(next(reader))
            rows = list(reader)
        self.assertEqual(header, profile_v2.CSV_FIELDS)
        for required in ("function_name", "source_file", "line_number", "ncalls",
                         "tottime_s", "cumtime_s", "callers", "caller_chain",
                         "time_per_call_s", "time_per_request_s",
                         "pct_of_schedule_time"):
            self.assertIn(required, header)
        self.assertTrue(rows)

    def test_raw_prof_files_written_for_all_three_scenarios(self):
        golden_profile = self.out / "golden-profile.json"
        golden_profile.write_text(json.dumps(GOLDENS), encoding="utf-8")
        profile_v2.run_all("fake-worktree", iterations=1, warmup=0,
                           out_dir=self.out / "all",
                           golden_profile=str(golden_profile),
                           simulated_tokens=1, strict=True)
        for name in ("prefill", "decode", "mixed"):
            prof = self.out / "all" / name / "raw.prof"
            self.assertTrue(prof.is_file(), name)
            stats = pstats.Stats(str(prof))
            self.assertTrue(stats.stats)
            self.assertTrue((self.out / "all" / name / "stats.csv").is_file())
        payload = json.loads((self.out / "all" / "summary.json")
                             .read_text(encoding="utf-8"))
        self.assertEqual(set(payload["scenarios"]),
                         {"prefill", "decode", "mixed"})
        self.assertIn("cprofile_overhead", payload["notes"])

    def test_caller_chain_extraction(self):
        summary = self.run_one("prefill", iterations=2)
        with (self.out / "prefill" / "stats.csv").open(
                newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        allocate_rows = [row for row in rows
                         if row["function_name"] == "allocate_slots"]
        self.assertEqual(len(allocate_rows), 1)
        row = allocate_rows[0]
        chain = [item["function_name"]
                 for item in json.loads(row["caller_chain"])]
        self.assertEqual(chain, ["schedule", "token_budget", "allocate_slots"])
        callers = json.loads(row["callers"])
        self.assertEqual([caller["function_name"] for caller in callers],
                         ["token_budget"])
        self.assertEqual(row["scenario"], "prefill")
        self.assertEqual(row["label"], "F01-P")
        self.assertTrue(summary["watchlist"]["token budget calculation"]["observed"])
        self.assertTrue(summary["watchlist"]["Scheduler.schedule"]["observed"])

    def test_decode_transition_is_valid_and_marked(self):
        summary = self.run_one("decode", iterations=1)
        transition = summary["simulation"]["transition_records"]
        self.assertEqual(len(transition), 64)
        self.assertTrue(all(item["num_computed_tokens_before"] == 128
                            and item["num_computed_tokens_after"] == 129
                            and item["simulated_output_tokens"] == 1
                            for item in transition))
        self.assertIn("Boundary", summary["simulation"]["boundary_note"])
        split = summary["prefill_decode_split"]
        self.assertEqual(split["decode_requests"], 64)
        self.assertEqual(split["prefill_requests"], 0)
        self.assertEqual(split["decode_ratio"], 1.0)
        self.assertEqual(summary["scheduled_tokens"], 64)

    def test_mixed_records_both_prefill_and_decode(self):
        summary = self.run_one("mixed", iterations=1)
        split = summary["prefill_decode_split"]
        self.assertEqual(split["decode_requests"], 64)
        self.assertEqual(split["prefill_requests"], 64)
        self.assertEqual(summary["scheduled_requests"], 128)
        self.assertEqual(summary["scheduled_tokens"], 8192)
        self.assertGreater(split["decode_ratio"], 0)
        self.assertGreater(split["prefill_ratio"], 0)

    def test_validate_output_strict_raises(self):
        state = {"scheduled_request_ids": ["a", "b"],
                 "total_num_scheduled_tokens": 8}
        with self.assertRaises(profile_v2.ProfileValidationError):
            profile_v2.validate_output(
                state, {"scheduled_requests": 3}, strict=True)
        result = profile_v2.validate_output(
            state, {"scheduled_requests": 2, "scheduled_tokens": 8},
            strict=True)
        self.assertTrue(result["valid"])


if __name__ == "__main__":
    unittest.main()

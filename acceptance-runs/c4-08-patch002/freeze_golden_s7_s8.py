"""F-03 Step 4: append frozen S7-D / S8-M Golden entries from the ORIGINAL
pinned vLLM source (/tmp/micro-src) without modifying any pinned source file.

The frozen digests are cross-checked against the independent profiling-v2
validation digests (decode 82b16f..., mixed dd6650...) and against f03 §5.3
semantic invariants. Existing S1-S6 entries are preserved verbatim.

Run on the server from the project root:
    .venv/bin/python acceptance-runs/c4-08-patch002/freeze_golden_s7_s8.py
"""
import hashlib
import json
from pathlib import Path

from microbench import workloads as workload_table
from microbench.benchmark_scheduler import advance_running_requests
from microbench.scheduler_fixture import build_state, summarize_state

BASE = Path("/tmp/micro-src")
MANIFEST = Path("experiments/microbenchmark/golden/manifest.json")
EXPECTED = {
    "S7-D": "82b16f917d0a8e661468bd564345cbe3ac0d2e9fc4a208b28ee1d046658d8bbd",
    "S8-M": "dd665042734849ea99d0e2def2bcd2fbb48332b610b6deee0c7dcd53df7991b2",
}


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    before = {k: dict(v) for k, v in manifest["scenarios"].items()}
    for name in ("S7-D", "S8-M"):
        workload = workload_table.load([name])[name]
        scheduler = build_state(str(BASE), workload)
        warm_output = scheduler.schedule()
        warm_running = {req.request_id for req in scheduler.running}
        transition = advance_running_requests(
            scheduler, warm_output, simulated_tokens=1)
        del warm_output
        output = scheduler.schedule()
        state, digest = summarize_state(scheduler, output)
        del output, scheduler
        assert transition and len(transition) == 64, (name, len(transition))
        budget = workload["max_num_batched_tokens"]
        assert state["total_num_scheduled_tokens"] <= budget, name
        assert state["scheduled_request_ids"] == sorted(
            state["scheduled_request_ids"]), name
        assert state["preemptions"] == 0, name
        assert state["total_num_scheduled_tokens"] > 0, name
        # profile_v2.split_scheduled semantics: decode = scheduled requests
        # that were already RUNNING before the unprofiled warm schedule.
        decode_requests = sum(1 for rid in state["scheduled_request_ids"]
                              if rid in warm_running)
        prefill_requests = len(state["scheduled_request_ids"]) - decode_requests
        if name == "S7-D":
            assert state["total_num_scheduled_tokens"] == 64, name
            assert prefill_requests == 0, name
        else:
            assert decode_requests == 64, name
            assert prefill_requests == 64, name
        assert digest == EXPECTED[name], (
            f"{name}: digest {digest} != profiling-v2 {EXPECTED[name]}")
        manifest["scenarios"][name] = {
            "output_sha256": digest, "expected_state": state}
        manifest["verified"][name] = {
            "budget_respected": True, "ids_sorted": True,
            "no_preemption": True, "non_empty": True,
            "decode_requests": decode_requests,
            "prefill_requests": prefill_requests,
            "simulated_tokens": 1,
            "cross_checked_profiling_v2_sha256": EXPECTED[name],
            "frozen_from_worktree": str(BASE),
            "scheduler_py_sha256": hashlib.sha256(
                (BASE / "vllm/v1/core/sched/scheduler.py").read_bytes()
            ).hexdigest(),
            "kv_cache_manager_py_sha256": hashlib.sha256(
                (BASE / "vllm/v1/core/kv_cache_manager.py").read_bytes()
            ).hexdigest(),
            "workload_table_sha256": workload_table.fingerprint(),
        }
        print(name, digest, "requests", len(state["scheduled_request_ids"]),
              "tokens", state["total_num_scheduled_tokens"],
              "decode", decode_requests, "prefill", prefill_requests,
              flush=True)
    # Verify no pre-existing scenario changed.
    for key, value in before.items():
        assert manifest["scenarios"][key] == value, f"modified existing {key}"
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n",
                        encoding="utf-8")
    sha = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    print("GOLDEN-APPEND-OK", MANIFEST, "sha256", sha)


if __name__ == "__main__":
    main()

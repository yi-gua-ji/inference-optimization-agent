"""Import the project's recorded experiments as the first seed experiences.

Every seed entry cites concrete evidence files; their SHA-256 digests are
computed at import time. Missing evidence is recorded with exists=0 and the
experience stays 'observed'. Nothing here is an 'optimization attempt' result,
so no seed is ever marked 'verified' — historical observations must not be
promoted automatically.
"""
import argparse
import hashlib
from pathlib import Path

from agent.memory.store import ExperienceStore

AA = "experiments/agent/aa-analysis.json"
AGENT_RESULTS = "experiments/agent/RESULTS.md"
CORRECTNESS_RESULTS = "experiments/correctness/RESULTS.md"
COMPARISON_RESULTS = "experiments/comparison/RESULTS.md"
PROFILING_RESULTS = "experiments/profiling/RESULTS.md"
README = "README.md"

COMMON = {"hardware": "RTX 4090", "model": "Qwen3-8B", "vllm_version": "0.10.2"}

SEED_EXPERIENCES = (
    {
        "task_id": "aa-stability-4090", "attempt_id": 0,
        "experience_type": "performance", "task_type": "baseline_measurement",
        "workload": {"input_tokens": 128, "concurrency": 2, "requests": 16,
                     "output_tokens": 32},
        "symptom": "Need to know how repeatable throughput measurements are",
        "hypothesis": "Same-config reruns should reproduce throughput medians",
        "action": "48 identical benchmark runs across four workload configurations",
        "verdict": "observed_stable",
        "lesson": ("Same-config reruns of Qwen3-8B on the RTX 4090 reproduce output "
                   "throughput within 0.31%; throughput medians are reliable "
                   "acceptance evidence."),
        "tags": ["benchmark", "throughput", "stability", "qwen3-8b", "rtx-4090"],
        "metrics": [{"name": "throughput_noise_max", "value": 0.31, "unit": "pct",
                     "source": AA}],
        "evidence": [{"path": AGENT_RESULTS}, {"path": AA}],
    },
    {
        "task_id": "multi-load-baseline-4090", "attempt_id": 0,
        "experience_type": "performance", "task_type": "sensitivity_study",
        "workload": {"input_tokens": 128, "concurrency": 2, "requests": 16},
        "symptom": "Effect of concurrency on throughput was unknown",
        "hypothesis": "Higher concurrency raises throughput",
        "action": "Compared recorded 128-token runs at concurrency 1 and 2",
        "verdict": "observed_gain",
        "lesson": ("Raising concurrency from 1 to 2 lifts Qwen3-8B output throughput "
                   "from about 54 to about 99 token/s at 128-token input on the 4090."),
        "tags": ["benchmark", "throughput", "concurrency", "qwen3-8b"],
        "metrics": [{"name": "output_throughput_c1", "value": 54.27, "unit": "token/s",
                     "source": README},
                    {"name": "output_throughput_c2", "value": 99.49, "unit": "token/s",
                     "source": README}],
        "evidence": [{"path": README}],
    },
    {
        "task_id": "multi-load-baseline-4090", "attempt_id": 0,
        "experience_type": "performance", "task_type": "sensitivity_study",
        "workload": {"input_tokens": 512, "concurrency": 2, "requests": 16},
        "symptom": "Effect of input length on throughput was unknown",
        "hypothesis": "Longer inputs reduce throughput",
        "action": "Compared recorded 512-token and 128-token runs at concurrency 2",
        "verdict": "observed_cost",
        "lesson": ("Growing the input from 128 to 512 tokens lowers output throughput "
                   "from about 99 to about 89 token/s at concurrency 2 on the 4090."),
        "tags": ["benchmark", "throughput", "input-length", "qwen3-8b"],
        "metrics": [{"name": "output_throughput_512", "value": 89.01, "unit": "token/s",
                     "source": README}],
        "evidence": [{"path": README}],
    },
    {
        "task_id": "correctness-baseline-4090", "attempt_id": 0,
        "experience_type": "correctness", "task_type": "correctness_regression",
        "symptom": "Batched greedy decoding produced differing outputs between rounds",
        "hypothesis": "Batched execution is not bitwise-stable for regression use",
        "action": "Collected six 100-case rounds; batched and serial captures compared",
        "verdict": "observed_nondeterminism",
        "lesson": ("Batched (batch<=10) captures of the same engine differ between "
                   "rounds: 7-19 token-mismatch requests, max logprob delta 0.189. "
                   "Do not use batched captures as a strict correctness reference."),
        "tags": ["correctness", "batching", "nondeterminism", "qwen3-8b"],
        "metrics": [{"name": "token_mismatch_requests_max", "value": 19, "source": CORRECTNESS_RESULTS},
                    {"name": "max_matched_logprob_delta", "value": 0.1891, "source": CORRECTNESS_RESULTS}],
        "evidence": [{"path": CORRECTNESS_RESULTS}],
    },
    {
        "task_id": "correctness-baseline-4090", "attempt_id": 0,
        "experience_type": "correctness", "task_type": "correctness_regression",
        "symptom": "A strict correctness reference was needed",
        "hypothesis": "Serial capture is deterministic",
        "action": "Three serial 100-case captures compared pairwise; registry re-run confirmed",
        "verdict": "observed_deterministic",
        "lesson": ("Serial captures are a strict correctness reference: three rounds and "
                   "the registry re-verification all show 0 token mismatches and 0 "
                   "logprob delta. Use --serial for acceptance-grade captures."),
        "tags": ["correctness", "serial", "deterministic", "qwen3-8b"],
        "evidence": [{"path": CORRECTNESS_RESULTS}, {"path": AGENT_RESULTS}],
    },
    {
        "task_id": "profiling-4090", "attempt_id": 0,
        "experience_type": "performance", "task_type": "profiling",
        "workload": {"input_tokens": 128, "concurrency": 2, "requests": 16},
        "symptom": "Dominant GPU work during the benchmark was unidentified",
        "hypothesis": "A few kernel families dominate cumulative kernel time",
        "action": "Nsight Systems trace of the measured NVTX window, kernel-time union",
        "verdict": "observed_gemm_dominant",
        "lesson": ("GEMM/GEMV kernels account for 92.5-93.0% of cumulative CUDA kernel "
                   "time in the measured window; a single CUTLASS BF16 GEMM dominates. "
                   "This is an observation only: no SM/bandwidth counters were taken, "
                   "so compute-boundedness is NOT established."),
        "tags": ["profiling", "gemm", "kernel", "nsight", "qwen3-8b"],
        "metrics": [{"name": "gemm_share_128", "value": 93.0, "unit": "pct",
                     "source": PROFILING_RESULTS},
                    {"name": "gemm_share_512", "value": 92.5, "unit": "pct",
                     "source": PROFILING_RESULTS}],
        "evidence": [{"path": PROFILING_RESULTS}],
    },
    {
        "task_id": "aa-stability-4090", "attempt_id": 0,
        "experience_type": "performance", "task_type": "acceptance_calibration",
        "workload": {"input_tokens": 128, "concurrency": 2, "requests": 16},
        "symptom": "A same-config rerun was rolled back as a p50 TTFT regression",
        "hypothesis": "p50 TTFT is dominated by quantile quantization noise at small samples",
        "action": "A/A experiment: measured per-metric rerun noise across four configs",
        "verdict": "observed_noise",
        "lesson": ("Small-sample p50 TTFT is unstable: same-config reruns swing up to "
                   "19.7% under concurrency. Acceptance must lean on throughput and "
                   "p95 TTFT, never on p50 TTFT."),
        "tags": ["ttft", "noise", "acceptance", "calibration", "p50", "qwen3-8b"],
        "metrics": [{"name": "p50_ttft_noise_max", "value": 19.7, "unit": "pct", "source": AA}],
        "evidence": [{"path": AGENT_RESULTS}, {"path": AA}],
    },
    {
        "task_id": "aa-stability-4090", "attempt_id": 0,
        "experience_type": "performance", "task_type": "acceptance_calibration",
        "symptom": "Acceptance thresholds needed an evidence base",
        "hypothesis": "Throughput tolerances can be calibrated from A/A noise",
        "action": "Set per-metric regression tolerances from the measured noise table",
        "verdict": "observed_calibrated",
        "lesson": ("Output throughput noise is <=0.31%, so a 1% rollback tolerance is "
                   "safe; the calibrated per-metric tolerances live in AcceptancePolicy "
                   "and must be re-calibrated whenever the workload changes."),
        "tags": ["throughput", "acceptance", "calibration", "stability", "tolerance"],
        "evidence": [{"path": AGENT_RESULTS}, {"path": AA}],
    },
    {
        "task_id": "aa-stability-4090", "attempt_id": 0,
        "experience_type": "environment", "task_type": "environment_fault",
        "symptom": "Benchmark rounds failed instantly with 'Address already in use'",
        "hypothesis": "The previous run's vLLM server outlives its benchmark and holds the port",
        "action": "Diagnosed 20 failed rounds during the first A/A pass",
        "verdict": "observed_fault",
        "lesson": ("A previous vLLM server can hold the benchmark port for a while after "
                   "its run ends; port-conflict failures arrive within seconds of startup "
                   "and must not be treated as performance results."),
        "tags": ["port", "benchmark", "failure", "startup", "environment"],
        "evidence": [{"path": AGENT_RESULTS}],
    },
    {
        "task_id": "aa-stability-4090", "attempt_id": 0,
        "experience_type": "environment", "task_type": "environment_fault",
        "symptom": "Needed reliable recovery from port conflicts",
        "hypothesis": "Waiting for the port before binding removes the failure mode",
        "action": "bench.py now waits up to 60s for the port; resume script completed all gaps",
        "verdict": "observed_fix",
        "lesson": ("bench.py waits up to 60 seconds for the port before binding; after "
                   "this fix the resume pass completed all remaining rounds without a "
                   "single failure. Prefer waiting over retrying manually."),
        "tags": ["port", "benchmark", "recovery", "retry", "fix"],
        "evidence": [{"path": AGENT_RESULTS}],
    },
    {
        "task_id": "gpu-integration-registry", "attempt_id": 0,
        "experience_type": "environment", "task_type": "runtime_check",
        "symptom": "Timeout handling and container cleanup were unproven via the registry",
        "hypothesis": "A one-second budget exercises the timed_out path cleanly",
        "action": "Intentional one-second benchmark budget through the tool registry",
        "verdict": "observed_cleanup_ok",
        "lesson": ("A benchmark that exceeds its budget ends as timed_out and leaves no "
                   "ioa-* container behind; check docker ps after any timeout failure."),
        "tags": ["docker", "timeout", "cleanup", "container", "registry"],
        "evidence": [{"path": AGENT_RESULTS}],
    },
    {
        "task_id": "comparison-validation", "attempt_id": 0,
        "experience_type": "environment", "task_type": "experiment_policy",
        "symptom": "Whether runs with different workloads may be compared directly",
        "hypothesis": "Comparing different workloads produces meaningless percentages",
        "action": "compare.py/performance_comparison.py reject incompatible runs",
        "verdict": "observed_policy",
        "lesson": ("Comparisons refuse mismatched frozen workloads, config, GPU, server, "
                   "client or token counts. Never compare runs whose manifest differs; "
                   "run a matched pair instead."),
        "tags": ["comparison", "workload", "validation", "experiment-policy"],
        "evidence": [{"path": COMPARISON_RESULTS}],
    },
)


def _hash_file(path, root):
    resolved = (root / path).resolve()
    if not resolved.is_file():
        return {"path": path, "sha256": None, "exists": False}
    digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
    return {"path": path, "sha256": digest, "exists": True}


def import_experiences(db_path=None, root=None):
    """Import all seed experiences; identical content is skipped by the store."""
    from ioa.agent_runtime import ROOT
    root = Path(root) if root else ROOT
    store = ExperienceStore(db_path or root / "data" / "memory" / "experiences.sqlite3")
    imported, skipped = [], []
    try:
        for seed in SEED_EXPERIENCES:
            record = {**COMMON, **seed}
            record["evidence"] = [_hash_file(item["path"], root)
                                  for item in seed.get("evidence", [])]
            missing = [item["path"] for item in record["evidence"] if not item["exists"]]
            if missing:
                record["verification_status"] = "observed"
                record["failure_reason"] = "missing evidence: " + ", ".join(missing)
            result = store.save(record)
            (imported if result["created"] else skipped).append(result["experience_id"])
        total = store.count()
    finally:
        store.close()
    return {"imported": len(imported), "skipped": len(skipped),
            "total": total, "experience_ids": sorted(set(imported) | set(skipped))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", help="Override the database path")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show how many experiences would be created")
    args = parser.parse_args()
    if args.dry_run:
        print({"seed_experiences": len(SEED_EXPERIENCES),
               "unique_contents": len({(s["task_id"], s["lesson"]) for s in SEED_EXPERIENCES})})
        return
    print(import_experiences(db_path=args.db))


if __name__ == "__main__":
    main()

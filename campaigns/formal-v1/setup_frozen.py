"""Create the frozen identity/config record for c4-07-noop-formal-v1.

Run once on the server BEFORE the campaign is launched. Copies the frozen
golden manifest and the already-validated serving wrapper into the campaign,
and writes frozen.json binding every path, hash, policy and runner version.
The old acceptance-runs/c4-07-noop tree is never written to.
"""
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path("/home/ycg/experiments/inference-optimization-agent")
os.chdir(str(ROOT))
sys.path.insert(0, str(ROOT))

from evaluation.candidate_workspace import load_manifest, source_root_of  # noqa: E402
from evaluation.acceptance_policy import AcceptancePolicy  # noqa: E402

ACC = ROOT / "acceptance-runs" / "c4-07-noop-formal-v1"
NOOP = ROOT / "candidate-workspaces" / "noop" / "attempt-0003"
BASE = ROOT / "candidate-workspaces" / "baseline" / "attempt-0005"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as exc:  # noqa: BLE001 - informational only
        return "unavailable: %s" % exc


def main():
    ACC.mkdir(parents=True, exist_ok=True)

    noop_m, noop_rec = load_manifest(NOOP)
    base_m, base_rec = load_manifest(BASE)
    noop_src = source_root_of(NOOP)
    base_src = source_root_of(BASE)

    # --- frozen golden (copied, never regenerated) ---
    golden_src = ROOT / "experiments" / "microbenchmark" / "golden" / "manifest.json"
    gdir = ACC / "golden"
    gdir.mkdir(exist_ok=True)
    shutil.copyfile(str(golden_src), str(gdir / "manifest.json"))
    golden_m = json.loads(golden_src.read_text(encoding="utf-8"))

    # --- serving wrapper (mechanism proven in P0-3 identity smoke) ---
    wrap_src = ROOT / "acceptance-runs" / "c4-07-noop" / "p0-3-identity"
    wrap = ACC / "serving-wrapper"
    wrap.mkdir(exist_ok=True)
    for name in ("vllm", "sitecustomize.py"):
        shutil.copyfile(str(wrap_src / name), str(wrap / name))
    os.chmod(str(wrap / "vllm"), 0o755)

    # --- patch actually applied to the noop candidate ---
    patch_text = (NOOP / "patch.diff").read_text(encoding="utf-8")

    # --- L1 fresh-archive source proof (the OLD cached archive is NOT used) ---
    noop_sched = noop_src / "vllm" / "v1" / "core" / "sched" / "scheduler.py"
    base_sched = base_src / "vllm" / "v1" / "core" / "sched" / "scheduler.py"

    policy = AcceptancePolicy.from_files(
        ROOT / "experiments" / "microbenchmark" / "calibration.json")
    calibration = json.loads((ROOT / "experiments" / "microbenchmark" /
                              "calibration.json").read_text(encoding="utf-8"))
    dataset = ROOT / "experiments" / "correctness" / "cases.jsonl"
    model_dir = ROOT / "models" / "Qwen3-8B"

    # Runner hashes: campaign scripts (already copied) + core tools.
    runner = {}
    for path in sorted(ACC.glob("*.py")) + sorted(ACC.glob("*.sh")):
        runner[path.relative_to(ACC).as_posix()] = sha(path)
    for rel in (
        "ioa/correctness.py",
        "ioa/scheduler_tests.py",
        "ioa/bench.py",
        "microbench/benchmark_scheduler.py",
        "microbench/freeze_golden.py",
        "microbench/scheduler_fixture.py",
        "microbench/workloads.py",
        "evaluation/acceptance_engine.py",
        "evaluation/acceptance_policy.py",
        "evaluation/acceptance_schema.py",
        "evaluation/acceptance_report.py",
        "evaluation/build_combined_evidence.py",
        "evaluation/candidate_workspace.py",
        "evaluation/source_identity.py",
    ):
        runner[rel] = sha(ROOT / rel)

    frozen = {
        "campaign_id": "c4-07-noop-formal-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": "Formal four-level acceptance (L1/L2/L3/L4) of the noop "
                   "candidate; independent new campaign, old c4-07-noop is "
                   "left untouched as historical evidence.",
        "old_campaign_untouched": "acceptance-runs/c4-07-noop",
        "candidate": {
            "candidate_id": noop_m.candidate_id,
            "attempt": noop_m.attempt,
            "candidate_type": noop_m.candidate_type,
            "candidate_identity_sha256": noop_m.identity_sha256(),
            "workspace_path": str(NOOP),
            "workspace_source_path": str(noop_src),
            "source_sha256": noop_m.source_sha256,
            "resulting_source_sha256": noop_m.resulting_source_sha256,
            "patch_sha256": noop_m.patch_sha256,
            "patch_diff_sha256": hashlib.sha256(patch_text.encode("utf-8")).hexdigest(),
            "patch_diff": patch_text,
            "loaded_scheduler_path": str(noop_sched),
            "loaded_scheduler_sha256": sha(noop_sched),
            "manifest": noop_rec,
        },
        "baseline": {
            "candidate_id": base_m.candidate_id,
            "attempt": base_m.attempt,
            "candidate_type": base_m.candidate_type,
            "workspace_path": str(BASE),
            "workspace_source_path": str(base_src),
            "source_sha256": base_m.source_sha256,
            "resulting_source_sha256": base_m.resulting_source_sha256,
            "loaded_scheduler_path": str(base_sched),
            "loaded_scheduler_sha256": sha(base_sched),
            "wheel_scheduler_sha256_note": "wheel 2bd28fc3... is the CRLF/LF "
                "variant of the same caafaae5... content (verified in P0-3).",
            "manifest": base_rec,
        },
        "source_commit": {
            "golden_manifest_source_commit": golden_m.get("source_commit"),
            "golden_scheduler_py_sha256": golden_m.get("provenance", {}).get(
                "scheduler_py_sha256"),
            "base_worktree": "/tmp/micro-src",
            "note": "All workspaces are git archives of the pinned vllm "
                    "0.10.2 revision; scheduler revision tag recorded in "
                    "scheduler_tests.REVISION.",
        },
        "scheduler_tests_revision": "01efc7ef781391e744ed08c3292817a773d654e6",
        "source_identity": {
            "l2_model_probe": "acceptance-runs/c4-07-noop/l2-model/source_probe.json",
            "l2_model_scheduler_sha256": "3041a6e3a25902141063cdd3157523844d4eab8d9a235f03a50805dcd2c02744",
            "expected_noop_scheduler_sha256": noop_m.resulting_source_sha256,
            "probe_compatibility_rule": "probe.scheduler_sha256 == noop "
                "resulting_source_sha256 AND probe.source_root resolves to "
                "the frozen noop workspace source",
        },
        "model_identity": {
            "model": "Qwen3-8B",
            "model_path": str(model_dir),
            "config_sha256": sha(model_dir / "config.json") if (model_dir / "config.json").is_file() else None,
            "dtype": "bfloat16",
            "max_model_len": 2048,
            "seed": 42,
        },
        "environment_identity": {
            "python_version": platform.python_version(),
            "vllm_version": version("vllm"),
            "torch_version": version("torch"),
            "uname": sh("uname -a"),
            "gpu": sh("nvidia-smi --query-gpu=name,memory.total,driver_version "
                      "--format=csv,noheader"),
            "hf_offline": True,
            "transformers_offline": True,
            "hf_hub_cache": "cache/test-fixtures",
        },
        "acceptance_policy": {
            "source": "experiments/microbenchmark/calibration.json",
            "calibration_sha256": sha(ROOT / "experiments" / "microbenchmark" /
                                      "calibration.json"),
            "min_e2e_gain_pct": policy.min_e2e_gain_pct,
            "e2e_regression_tolerance_pct": policy.e2e_regression_tolerance_pct,
            "hard_regression_metrics": sorted(policy.hard_regression_metrics),
            "soft_metrics": sorted(policy.soft_metrics),
            "higher_better_metrics": sorted(policy.higher_better_metrics),
            "registered_scenarios": sorted(policy.registered_scenarios),
            "micro_thresholds": policy.micro_thresholds,
            "model_output_strictness": {
                "max_logprob_delta": 0.0,
                "max_token_mismatches": 0,
                "checks": ["prompt_token_ids", "token_ids", "text",
                           "finish_reason", "stop_reason", "logprobs",
                           "sample_ids"],
            },
        },
        "experiment_matrix": {
            "L1": {
                "real_import_probe": True,
                "upstream_scheduler_tests": 46,
                "suite": "core",
                "junit_xml": True,
                "source_archive": "freshly rebuilt from frozen noop source "
                                  "(NOT cache/source/scheduler-source.tar.gz)",
            },
            "L2-Golden": {
                "scenarios": ["S1", "S2", "S3", "S4", "S5", "S6"],
                "samples_per_scenario": 500,
                "warmup": 50,
                "gc_policy": "off_timed",
                "golden": "frozen copy at golden/manifest.json",
                "abort_on_any_mismatch": True,
            },
            "L2-Model": {
                "collected_dir": "acceptance-runs/c4-07-noop/l2-model",
                "references": [
                    "acceptance-runs/weekend-20261218/correctness/ref-1",
                    "acceptance-runs/weekend-20261218/correctness/ref-2",
                    "acceptance-runs/weekend-20261218/correctness/ref-3",
                ],
                "comparisons": 3,
                "max_logprob_delta": 0.0,
                "max_token_mismatches": 0,
            },
            "L3": {
                "preset": "formal",
                "scenarios": ["S1", "S2", "S3", "S4", "S5", "S6"],
                "samples_per_scenario": 500,
                "warmup": 50,
                "gc_policy": "off_timed",
                "cpu_affinity": 8,
                "pilot": {"samples": 40, "pairs": 1,
                          "anomaly_threshold_pct": 15.0,
                          "scenarios_watched": ["S1", "S2"]},
                "pairs": 5,
                "arms": {"a": "candidate-workspaces/baseline/attempt-0005/source",
                         "ap": "candidate-workspaces/noop/attempt-0003/source"},
                "order": "alternating AB/BA",
                "raw_samples": True,
            },
            "L4": {
                "loads": [
                    {"id": "E1", "input_len": 128, "output_len": 32, "concurrency": 1},
                    {"id": "E2", "input_len": 128, "output_len": 32, "concurrency": 2},
                    {"id": "E3", "input_len": 512, "output_len": 32, "concurrency": 1},
                    {"id": "E4", "input_len": 512, "output_len": 32, "concurrency": 2},
                ],
                "pairs": 3,
                "arms_per_pair": 2,
                "total_arms": 24,
                "requests_per_arm": 16,
                "repeats_per_arm": 3,
                "resource_monitor_interval_s": 10,
                "arm_source_env": {
                    "a": "candidate-workspaces/baseline/attempt-0005/source",
                    "ap": "candidate-workspaces/noop/attempt-0003/source",
                },
                "serving_wrapper": "serving-wrapper/vllm + sitecustomize.py "
                                   "(P0-3 mechanism, IOA_CANDIDATE_SOURCE)",
            },
        },
        "golden_manifest": {
            "path": "golden/manifest.json",
            "sha256": sha(golden_src),
            "source_sha256": sha(golden_src),
            "scenarios": sorted(golden_m.get("scenarios", {})),
        },
        "correctness_dataset": {
            "path": "experiments/correctness/cases.jsonl",
            "sha256": sha(dataset),
            "cases": 100,
        },
        "runner_hashes": runner,
    }
    (ACC / "frozen.json").write_text(
        json.dumps(frozen, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "campaign": "c4-07-noop-formal-v1",
        "identity": noop_m.identity_sha256(),
        "golden_sha256": sha(golden_src),
        "dataset_sha256": sha(dataset),
        "runner_files_hashed": len(runner),
    }, indent=2))


if __name__ == "__main__":
    main()

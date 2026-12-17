"""Resume-capable, identity-checked paired A/A calibration driver
(Commit 4.2). Campaign layout isolates every experiment configuration:

    <base>/campaigns/<campaign_id>/
        campaign.json     frozen config fingerprint (identity)
        state.json        atomic progress (tmp + os.replace)
        batches/batch-<pairNN>-<a|ap>/
        pairs/pairNN-delta.json

A completed batch may only be SKIPPED when its summary exists, its
config_sha256 matches the campaign fingerprint, and its correctness record
shows zero invalid samples - otherwise it is re-executed (the identity check
prevents reuse of batches from a different configuration, which is how the
unpinned-CPU pair01 was accidentally pulled into a later run).

    nohup python -m microbench.aa_driver --campaign c3-aa-offtimed-v1 \
        --base experiments/microbenchmark --worktree /tmp/micro-src \
        --golden experiments/microbenchmark/golden --gc-policy off_timed \
        --cpu 8 --pairs 10 --samples 500 --warmup 50 > aa.log 2>&1 &
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

from microbench import workloads as workload_table
from microbench.campaign_validation import validate_campaign
from microbench.benchmark_scheduler import config_fingerprint as \
    runner_config_fingerprint

ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
       "OPENBLAS_NUM_THREADS": "1", "PYTHONHASHSEED": "42",
       "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
       "HF_HUB_CACHE": "cache/test-fixtures"}


def atomic_write_json(path, payload):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_state(state_path):
    if state_path.is_file():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return {"completed_batches": [], "failed_batches": [],
            "computed_deltas": [], "pairs": {}}


def _samples_file_valid(batch_dir, batch_id, expected_samples,
                        expected_scenarios, expected_digests=None):
    """Content validation, not just line count: every line parses as JSON,
    sample ids are 0..N-1 per scenario without duplicates, batch_id matches,
    latencies are finite and positive, and every sample's digest matches the
    batch's golden reference."""
    samples_path = batch_dir / "samples.jsonl"
    if not samples_path.is_file():
        return False
    counts = {}
    seen_ids = {}
    try:
        for line in samples_path.open(encoding="utf-8"):
            record = json.loads(line)
            scenario = record.get("scenario")
            if scenario not in expected_scenarios \
                    or record.get("batch_id") != batch_id:
                return False
            elapsed = record.get("elapsed_ns")
            if not isinstance(elapsed, (int, float)) \
                    or not math.isfinite(elapsed) or elapsed <= 0:
                return False
            sample_id = record.get("sample_id")
            if not isinstance(sample_id, int) or sample_id < 0:
                return False
            if expected_digests is not None \
                    and record.get("output_sha256") \
                    != expected_digests.get(scenario):
                return False
            if not record.get("valid"):
                return False
            ids = seen_ids.setdefault(scenario, set())
            if sample_id in ids or sample_id >= expected_samples:
                return False
            ids.add(sample_id)
            counts[scenario] = counts.get(scenario, 0) + 1
    except (json.JSONDecodeError, OSError):
        return False
    return all(counts.get(s) == expected_samples
               for s in expected_scenarios)


def batch_is_complete(batch_dir, batch_id, expected_sha, expected_samples=None,
                      expected_scenarios=None, expected_digests=None):
    """Identity-checked completion: summary + runner fingerprint + zero
    invalid samples + raw sample file content integrity."""
    summary_path = batch_dir / f"summary-{batch_id}.json"
    if not summary_path.is_file():
        return False
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("config_sha256") != expected_sha:
        return False
    if any(record["invalid_sample_ids"]
           for record in summary.get("correctness", {}).values()):
        return False
    samples_path = batch_dir / "samples.jsonl"
    if not samples_path.is_file():
        return False
    if expected_samples is not None and expected_scenarios is not None:
        digests = {scenario: record["reference_sha256"] for scenario, record
                   in summary.get("correctness", {}).items()} \
            if expected_digests is None else expected_digests
        if not _samples_file_valid(batch_dir, batch_id, expected_samples,
                                   expected_scenarios, digests):
            return False
    return True


def runner_fingerprint(args, golden_manifest_sha):
    """The fingerprint the runner stamps into every summary; the driver
    verifies batches against THIS, not against the campaign identity."""
    return runner_config_fingerprint(
        args.samples, args.warmup, args.scenarios.split(","),
        args.gc_policy, golden_manifest_sha)["config_sha256"]


def run_batch(campaign_dir, args, batch_id, expected_sha):
    batch_dir = campaign_dir / "batches" / f"batch-{batch_id}"
    if batch_is_complete(batch_dir, batch_id, expected_sha,
                         args.samples, args.scenarios.split(",")):
        print(f"[aa] {batch_id} already completed (identity verified)",
              flush=True)
        return True
    command = ["python", "-m", "microbench.benchmark_scheduler",
               "--worktree", args.worktree, "--golden", args.golden,
               "--gc-policy", args.gc_policy,
               "--scenarios", *args.scenarios.split(","),
               "--samples", str(args.samples),
               "--warmup", str(args.warmup),
               "--batch-id", batch_id, "--output", str(batch_dir)]
    if args.cpu is not None:
        command = ["taskset", "-c", str(args.cpu), *command]
    print(f"[aa] running {batch_id} (samples={args.samples})", flush=True)
    completed = subprocess.run(command, env={**os.environ, **ENV},
                               capture_output=True, text=True, timeout=14400)
    if completed.returncode != 0:
        print(f"[aa] {batch_id} FAILED:\n{completed.stderr[-800:]}",
              flush=True)
        return False
    if not batch_is_complete(batch_dir, batch_id, expected_sha,
                             args.samples, args.scenarios.split(",")):
        print(f"[aa] {batch_id} finished but failed the identity/integrity "
              "check", flush=True)
        return False
    print(f"[aa] {batch_id} done", flush=True)
    return True


def pair_delta(campaign_dir, args, pair_id, expected_sha):
    pair = f"pair{pair_id:02d}"
    summaries = {}
    for variant in ("a", "ap"):
        batch_id = f"{pair}-{variant}"
        path = (campaign_dir / "batches" / f"batch-{batch_id}" /
                f"summary-{batch_id}.json")
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("config_sha256") != expected_sha:
            raise SystemExit(f"{batch_id}: config fingerprint mismatch - "
                             "refusing to mix experiment identities")
        summaries[variant] = summary
    deltas = {}
    for scenario in summaries["a"]["results"]:
        a = summaries["a"]["results"][scenario]["stats"]["median_ns"]
        ap = summaries["ap"]["results"][scenario]["stats"]["median_ns"]
        deltas[scenario] = {
            "median_a_ns": a, "median_ap_ns": ap,
            "latency_change_pct": round((ap - a) / a * 100, 3),
            "improvement_pct": round((a - ap) / a * 100, 3), "better": "lower"}
    payload = {"pair": pair, "gc_policy": args.gc_policy,
               "note": "A/A of the same frozen version: deltas measure noise",
               "per_scenario": deltas}
    atomic_write_json(campaign_dir / "pairs" / f"{pair}-delta.json", payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--worktree", required=True)
    parser.add_argument("--golden", required=True)
    parser.add_argument("--gc-policy", choices=["default", "off_timed"],
                        default="off_timed")
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--scenarios", default="S1,S2,S3,S4,S5,S6")
    parser.add_argument("--cpu", type=int, default=None)
    args = parser.parse_args()
    campaign_dir = Path(args.base) / "campaigns" / args.campaign
    (campaign_dir / "batches").mkdir(parents=True, exist_ok=True)
    (campaign_dir / "pairs").mkdir(exist_ok=True)
    golden_manifest_sha = hashlib.sha256(
        (Path(args.golden) / "manifest.json").read_bytes()).hexdigest()
    runner_sha = runner_fingerprint(args, golden_manifest_sha)
    fingerprint = hashlib.sha256(json.dumps({
        "campaign_id": args.campaign, "cpu_affinity": [args.cpu],
        "gc_policy": args.gc_policy, "warmup": args.warmup,
        "samples": args.samples, "pairs": args.pairs,
        "scenarios": args.scenarios.split(","),
        "runner_config_sha256": runner_sha,
        "golden_manifest_sha256": golden_manifest_sha,
        "workload_table_sha256": workload_table.fingerprint(),
        "driver_sha256": hashlib.sha256(
            Path(__file__).read_bytes()).hexdigest()},
        sort_keys=True).encode()).hexdigest()
    campaign_json = campaign_dir / "campaign.json"
    if campaign_json.is_file():
        existing = json.loads(campaign_json.read_text(encoding="utf-8"))
        if existing["config_sha256"] != fingerprint:
            raise SystemExit(
                f"campaign {args.campaign} exists with a DIFFERENT "
                "configuration - use a new campaign id (identity check)")
    else:
        atomic_write_json(campaign_json, {
            "campaign_id": args.campaign, "config_sha256": fingerprint,
            "config": {"cpu_affinity": [args.cpu], "gc_policy": args.gc_policy,
                       "warmup": args.warmup, "samples": args.samples,
                       "pairs": args.pairs,
                       "scenarios": args.scenarios.split(","),
                       "golden_manifest_sha256": golden_manifest_sha},
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                         time.gmtime())})
    state_path = campaign_dir / "state.json"
    state = load_state(state_path)
    # Execution/resume mode: batches must match the CURRENT runner exactly.
    validated = validate_campaign(campaign_dir, require_current_runner=True,
                                  check_coverage=False)
    if validated["config_sha256"] != runner_sha:
        raise SystemExit("campaign batches do not match the current runner")
    for pair_id in range(1, args.pairs + 1):
        pair = f"pair{pair_id:02d}"
        # Balanced order: alternate which variant runs first so a time trend
        # does not systematically favour one side (A/B readiness).
        variants = ("a", "ap") if pair_id % 2 else ("ap", "a")
        for variant in variants:
            batch_id = f"{pair}-{variant}"
            if batch_id in state["completed_batches"] and batch_is_complete(
                    campaign_dir / "batches" / f"batch-{batch_id}",
                    batch_id, runner_sha, args.samples,
                    args.scenarios.split(",")):
                print(f"[aa] {batch_id} already completed, skipping",
                      flush=True)
                continue
            ok = run_batch(campaign_dir, args, batch_id, runner_sha)
            if not ok:
                if batch_id not in state["failed_batches"]:
                    state["failed_batches"].append(batch_id)
                    atomic_write_json(state_path, state)
                print("[aa] stopping; rerun the same command to resume",
                      flush=True)
                return
            if batch_id not in state["completed_batches"]:
                state["completed_batches"].append(batch_id)
                atomic_write_json(state_path, state)
        delta_id = f"{pair}-delta"
        if delta_id in state["computed_deltas"]:
            payload = state["pairs"][pair]
        else:
            payload = pair_delta(campaign_dir, args, pair_id, runner_sha)
            state["pairs"][pair] = payload
            state["computed_deltas"].append(delta_id)
            atomic_write_json(state_path, state)
        deltas = [v["latency_change_pct"]
                  for v in payload["per_scenario"].values()]
        print(f"[aa] {pair} latency change: {min(deltas):+.2f}% .. "
              f"{max(deltas):+.2f}%", flush=True)
    print("[aa] all pairs complete", flush=True)


if __name__ == "__main__":
    main()

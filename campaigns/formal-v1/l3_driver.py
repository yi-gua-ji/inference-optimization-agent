"""L3 formal paired microbenchmark driver: baseline(a) vs noop(ap).

Runs microbench.benchmark_scheduler with the FROZEN golden manifest,
--gc-policy off_timed, taskset -c 8, S1..S6, 500 samples/scenario, 5
independent alternating AB/BA pairs. Each arm is a separate process and keeps
its raw samples.jsonl. All batches are golden-checked per sample; any invalid
sample aborts immediately and preserves the scene (no silent dropping).

Usage: python l3_driver.py pilot|formal
"""
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/ycg/experiments/inference-optimization-agent")
os.chdir(str(ROOT))
sys.path.insert(0, str(ROOT))

from microbench import workloads as workload_table  # noqa: E402

ACC = ROOT / "acceptance-runs" / "c4-07-noop-formal-v1"
GOLDEN = ACC / "golden"
BASE_SRC = ROOT / "candidate-workspaces" / "baseline" / "attempt-0005" / "source"
NOOP_SRC = ROOT / "candidate-workspaces" / "noop" / "attempt-0003" / "source"
SCENARIOS = ["S1", "S2", "S3", "S4", "S5", "S6"]
CPU = 8
ENV = dict(os.environ)
ENV.update({
    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1", "PYTHONHASHSEED": "42",
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_CACHE": "cache/test-fixtures",
})


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def batch_dir(outroot, batch_id):
    return outroot / "batches" / ("batch-" + batch_id)


def run_batch(outroot, batch_id, worktree, samples, warmup):
    bd = batch_dir(outroot, batch_id)
    summary_path = bd / ("summary-" + batch_id + ".json")
    samples_path = bd / "samples.jsonl"
    # Identity-checked resume: summary + raw samples + zero invalid samples.
    if summary_path.is_file() and samples_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            cor = summary.get("correctness") or {}
            if (len(cor) == len(SCENARIOS)
                    and all(not r.get("invalid_sample_ids") for r in cor.values())):
                print("[l3] %s already complete (identity verified)" % batch_id,
                      flush=True)
                return True, "resumed", summary
        except (OSError, ValueError):
            pass
    if bd.exists():
        shutil.rmtree(str(bd))
    # benchmark_scheduler creates out_dir itself; pre-creating it causes FileExistsError
    (outroot / "logs").mkdir(exist_ok=True)
    cmd = [
        "taskset", "-c", str(CPU), sys.executable, "-m",
        "microbench.benchmark_scheduler",
        "--worktree", str(worktree),
        "--golden", str(GOLDEN),
        "--gc-policy", "off_timed",
        "--scenarios", *SCENARIOS,
        "--samples", str(samples), "--warmup", str(warmup),
        "--batch-id", batch_id, "--output", str(bd),
    ]
    log = outroot / "logs" / (batch_id + ".log")
    started = time.time()
    with log.open("w", encoding="utf-8") as fh:
        fh.write("command: %s\n" % " ".join(cmd))
        fh.flush()
        proc = subprocess.run(cmd, env=ENV, stdout=fh,
                              stderr=subprocess.STDOUT, timeout=14400)
    duration = round(time.time() - started, 1)
    if proc.returncode != 0 or not summary_path.is_file():
        (outroot / "logs" / (batch_id + ".FAILED")).write_text(
            "rc=%d duration=%s\n" % (proc.returncode, duration), encoding="utf-8")
        return False, "rc=%d" % proc.returncode, None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cor = summary.get("correctness") or {}
    invalid = {name: rec.get("invalid_sample_ids")
               for name, rec in cor.items() if rec.get("invalid_sample_ids")}
    if len(cor) != len(SCENARIOS) or invalid:
        (outroot / "logs" / (batch_id + ".INVALID")).write_text(
            json.dumps(invalid, indent=2), encoding="utf-8")
        return False, "invalid_samples=%s" % invalid, summary
    return True, "executed", summary


def expected_fingerprint(samples, warmup):
    from microbench.benchmark_scheduler import config_fingerprint
    golden_sha = sha(GOLDEN / "manifest.json")
    return config_fingerprint(samples, warmup, SCENARIOS, "off_timed", golden_sha)


def pair_delta(outroot, pair_id):
    pair = "pair%02d" % pair_id
    summaries = {}
    for variant in ("a", "ap"):
        bid = "%s-%s" % (pair, variant)
        summaries[variant] = json.loads(
            (batch_dir(outroot, bid) / ("summary-" + bid + ".json")).read_text(
                encoding="utf-8"))
    per = {}
    for scenario in SCENARIOS:
        a = summaries["a"]["results"][scenario]["stats"]["median_ns"]
        ap = summaries["ap"]["results"][scenario]["stats"]["median_ns"]
        valid_a = summaries["a"]["results"][scenario]["stats"]["valid_samples"]
        valid_ap = summaries["ap"]["results"][scenario]["stats"]["valid_samples"]
        if not a or not ap or valid_a == 0 or valid_ap == 0:
            raise RuntimeError("non-positive/zero-valid median for %s" % scenario)
        per[scenario] = {
            "median_a_ns": a, "median_ap_ns": ap,
            "valid_samples_a": valid_a, "valid_samples_ap": valid_ap,
            "improvement_pct": round((a - ap) / a * 100, 3),
            "latency_change_pct": round((ap - a) / a * 100, 3),
        }
    payload = {
        "pair": pair, "preset": "formal", "gc_policy": "off_timed",
        "per_scenario": per,
        "workload_sha256": sha(ROOT / "microbench" / "workloads.py"),
        "golden_manifest_sha256": sha(GOLDEN / "manifest.json"),
        "fingerprint": expected_fingerprint(
            int(json.loads((outroot / "config.json").read_text())["samples"]),
            int(json.loads((outroot / "config.json").read_text())["warmup"])),
    }
    (outroot / "pairs").mkdir(exist_ok=True)
    (outroot / "pairs" / (pair + "-delta.json")).write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("pilot", "formal"):
        raise SystemExit("usage: l3_driver.py pilot|formal")
    mode = sys.argv[1]
    if mode == "pilot":
        outroot, samples, warmup, pairs = ACC / "l3-pilot", 40, 10, 1
    else:
        outroot, samples, warmup, pairs = ACC / "l3", 500, 50, 5
    outroot.mkdir(parents=True, exist_ok=True)
    config = {
        "mode": mode, "preset": "formal", "scenarios": SCENARIOS,
        "samples": samples, "warmup": warmup, "pairs": pairs,
        "gc_policy": "off_timed", "cpu_affinity": CPU,
        "arm_a_worktree": str(BASE_SRC), "arm_ap_worktree": str(NOOP_SRC),
        "golden_manifest_sha256": sha(GOLDEN / "manifest.json"),
        "workload_table_sha256": workload_table.fingerprint(),
        "fingerprint": expected_fingerprint(samples, warmup),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (outroot / "config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    anomalies = []
    for pair_id in range(1, pairs + 1):
        order = ("a", "ap") if pair_id % 2 else ("ap", "a")
        for variant in order:
            worktree = BASE_SRC if variant == "a" else NOOP_SRC
            batch_id = "pair%02d-%s" % (pair_id, variant)
            ok, how, _summary = run_batch(outroot, batch_id, worktree,
                                          samples, warmup)
            print("[l3] %s %s -> %s" % (batch_id, how, "OK" if ok else "FAIL"),
                  flush=True)
            if not ok:
                (outroot / "ABORT.json").write_text(json.dumps({
                    "pair": pair_id, "variant": variant, "reason": how,
                    "preserved_batch": str(batch_dir(outroot, batch_id)),
                    "note": "stopped on golden mismatch / failure; scene kept",
                }, indent=2) + "\n", encoding="utf-8")
                print("[l3] ABORT: %s" % how, flush=True)
                return 3
        delta = pair_delta(outroot, pair_id)
        if mode == "pilot":
            for scenario in ("S1", "S2"):
                imp = delta["per_scenario"][scenario]["improvement_pct"]
                if abs(imp) > 15.0:
                    anomalies.append({"scenario": scenario,
                                      "improvement_pct": imp})
        print("[l3] %s done: %s" % (
            "pair%02d" % pair_id,
            ", ".join("%s %+.3f%%" % (s, r["improvement_pct"])
                      for s, r in delta["per_scenario"].items())), flush=True)

    if mode == "pilot":
        payload = {
            "pilot": True, "samples": samples, "pairs": pairs,
            "scenarios_watched": ["S1", "S2"],
            "anomaly_threshold_pct": 15.0,
            "anomalies": anomalies,
            "anomaly_detected": bool(anomalies),
            "note": "Pilot presence check only; a huge S1/S2 delta on a "
                    "no-semantic noop candidate is treated as contamination "
                    "and must be preserved/reported, never silently removed.",
        }
        (outroot / "pilot_result.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8")
        print(json.dumps(payload, indent=2), flush=True)
        return 0

    # Aggregate median improvement over the 5 independent pairs per scenario.
    deltas = {}
    for pair_id in range(1, pairs + 1):
        pair = "pair%02d" % pair_id
        deltas[pair] = json.loads(
            (outroot / "pairs" / (pair + "-delta.json")).read_text(
                encoding="utf-8"))
    aggregate = {}
    for scenario in SCENARIOS:
        imps = [deltas["pair%02d" % i]["per_scenario"][scenario]["improvement_pct"]
                for i in range(1, pairs + 1)]
        med_a = [deltas["pair%02d" % i]["per_scenario"][scenario]["median_a_ns"]
                 for i in range(1, pairs + 1)]
        med_ap = [deltas["pair%02d" % i]["per_scenario"][scenario]["median_ap_ns"]
                  for i in range(1, pairs + 1)]
        aggregate[scenario] = {
            "improvement_pct": round(statistics.median(imps), 3),
            "pair_improvements": imps,
            "baseline_median_ns": round(statistics.median(med_a), 1),
            "candidate_median_ns": round(statistics.median(med_ap), 1),
            "independent_pairs": len(imps),
        }
    out = {
        "preset": "formal", "scenarios": SCENARIOS, "pairs": pairs,
        "samples": samples, "warmup": warmup, "gc_policy": "off_timed",
        "results": aggregate,
        "workload_sha256": sha(ROOT / "microbench" / "workloads.py"),
        "golden_manifest_sha256": sha(GOLDEN / "manifest.json"),
        "all_batches_golden_valid": True,
        "raw_samples_preserved": True,
    }
    (outroot / "aggregate.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "L3_COMPLETE", "results": aggregate}, indent=2),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

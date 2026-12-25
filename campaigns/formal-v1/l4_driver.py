"""L4 GPU E2E driver: 4 loads x 3 pairs x 2 arms = 24 independent arms.

Each arm binds a frozen worktree through the P0-3 identity-bound serving
wrapper (IOA_CANDIDATE_SOURCE), records arm identity / candidate manifest /
loaded scheduler path+SHA / EngineCore probe proof / workload SHA / model
identity / run_id / pair_id, and samples GPU resources every 10s.
Per-pair improvement_pct is computed then aggregated per load.
Failed arms are preserved and retried once (never silently dropped).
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

from evaluation.candidate_workspace import load_manifest  # noqa: E402

ACC = ROOT / "acceptance-runs" / "c4-07-noop-formal-v1"
WRAP = ACC / "serving-wrapper"
BASE = ROOT / "candidate-workspaces" / "baseline" / "attempt-0005"
NOOP = ROOT / "candidate-workspaces" / "noop" / "attempt-0003"
BASE_SRC = BASE / "source"
NOOP_SRC = NOOP / "source"
MODEL = ROOT / "models" / "Qwen3-8B"
OUT = ACC / "l4"
LOADS = [
    {"id": "E1", "label": "128x1", "input_len": 128, "output_len": 32, "concurrency": 1},
    {"id": "E2", "label": "128x2", "input_len": 128, "output_len": 32, "concurrency": 2},
    {"id": "E3", "label": "512x1", "input_len": 512, "output_len": 32, "concurrency": 1},
    {"id": "E4", "label": "512x2", "input_len": 512, "output_len": 32, "concurrency": 2},
]
PAIRS = 3
REQUESTS = 16
REPEATS = 3
SEED = 42
METRICS = ("output_throughput", "request_throughput", "p50_ttft_ms",
           "p95_ttft_ms", "p99_ttft_ms", "p50_tpot_ms", "p95_tpot_ms",
           "p99_tpot_ms", "p50_e2el_ms", "p95_e2el_ms", "p99_e2el_ms")
HIGHER = {"output_throughput", "request_throughput"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_identity():
    base_m, base_rec = load_manifest(BASE)
    noop_m, noop_rec = load_manifest(NOOP)
    return {
        "a": {"manifest": base_rec,
              "identity_sha256": base_m.identity_sha256(),
              "source": str(BASE_SRC),
              "expected_scheduler_sha256": base_m.resulting_source_sha256},
        "ap": {"manifest": noop_rec,
               "identity_sha256": noop_m.identity_sha256(),
               "source": str(NOOP_SRC),
               "expected_scheduler_sha256": noop_m.resulting_source_sha256},
    }


def write_config(path, port, load):
    cfg = {
        "model": str(MODEL), "seed": SEED,
        "input_len": load["input_len"], "output_len": load["output_len"],
        "concurrency": load["concurrency"], "requests": REQUESTS,
        "repeats": REPEATS, "port": port, "gpu_memory_utilization": 0.85,
    }
    path.write_text(json.dumps(cfg, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def context_probes(probe_dir):
    probes = []
    for path in sorted(probe_dir.glob("probe-*.json")):
        try:
            probes.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    errors = []
    for path in sorted(probe_dir.glob("probe-error-*.json")):
        try:
            errors.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            errors.append({"file": path.name, "unreadable": True})
    pids = {p.get("pid") for p in probes if p.get("pid") is not None}
    engine_core = [p for p in probes
                   if p.get("ppid") in pids and p.get("pid") != p.get("ppid")]
    return probes, engine_core, errors


def parse_run_dir(log_path):
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("runs/"):
            return line.strip()
    return None


def run_arm(port, load, pair, variant, identities, model_sha):
    arm_id = "%s-pair%02d-%s" % (load["id"], pair, variant)
    armdir = OUT / "arms" / arm_id
    armdir.mkdir(parents=True, exist_ok=True)
    identity_path = armdir / "arm_identity.json"
    if identity_path.is_file():
        prev = json.loads(identity_path.read_text(encoding="utf-8"))
        if (prev.get("returncode") == 0 and prev.get("identity_ok")
                and prev.get("medians")):
            print("[l4] %s already complete (resumed)" % arm_id, flush=True)
            return prev

    cfg = armdir / "config.json"
    write_config(cfg, port, load)
    probe_dir = armdir / "probes"
    shutil.rmtree(str(probe_dir), ignore_errors=True)
    probe_dir.mkdir(parents=True)

    env = dict(os.environ)
    ident = identities[variant]
    env.update({
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_CACHE": "cache/test-fixtures",
        "IOA_REAL_VLLM": str((ROOT / ".venv" / "bin" / "vllm").resolve()),
        "IOA_SITECUSTOMIZE_DIR": str(WRAP),
        "IOA_IDENTITY_PROBE_DIR": str(probe_dir),
        "IOA_ARM": variant,
        "IOA_RUN_ID": "c4form-%s-p%02d-%s" % (load["id"], pair, variant),
        "IOA_CANDIDATE_SOURCE": ident["source"],
        "PATH": str(WRAP) + os.pathsep + env.get("PATH", ""),
    })

    log = armdir / "bench.log"
    res = armdir / "resource-10s.csv"
    start_iso = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    t0 = time.time()
    rc = -1
    attempts = []
    monitor = None
    res_fh = res.open("w", encoding="utf-8")
    monitor = subprocess.Popen(
        ["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu,"
         "temperature.gpu,power.draw", "--format=csv", "-lms", "10000"],
        stdout=res_fh, stderr=subprocess.DEVNULL)
    try:
        for attempt in (1, 2):
            with log.open("a", encoding="utf-8") as fh:
                fh.write("\n===== attempt %d %s =====\n" % (attempt, start_iso))
                fh.flush()
                proc = subprocess.run(
                    [sys.executable, "-m", "ioa.bench", "--config", str(cfg)],
                    env=env, stdout=fh, stderr=subprocess.STDOUT,
                    timeout=3600)
            rc = proc.returncode
            run_dir = parse_run_dir(log)
            attempts.append({"attempt": attempt, "returncode": rc,
                             "run_dir": run_dir})
            if rc == 0 and run_dir:
                break
            print("[l4] %s attempt %d failed rc=%d" % (arm_id, attempt, rc),
                  flush=True)
    finally:
        if monitor is not None and monitor.poll() is None:
            monitor.terminate()
            try:
                monitor.wait(15)
            except subprocess.TimeoutExpired:
                monitor.kill()
        res_fh.close()

    duration = round(time.time() - t0, 1)
    run_dir = parse_run_dir(log)
    probes, engine_core, probe_errors = context_probes(probe_dir)
    shas = sorted({p.get("scheduler_sha256") for p in probes
                   if p.get("scheduler_sha256")})
    files = sorted({p.get("scheduler_file") for p in probes
                    if p.get("scheduler_file")})
    expected = ident["expected_scheduler_sha256"]
    identity_ok = bool(rc == 0 and run_dir and not probe_errors
                       and len(shas) == 1 and shas[0] == expected
                       and engine_core)

    medians = None
    workload_sha = None
    if run_dir and (ROOT / run_dir / "median.json").is_file():
        medians = json.loads((ROOT / run_dir / "median.json").read_text(
            encoding="utf-8"))
        wl = ROOT / run_dir / "workload.jsonl"
        if wl.is_file():
            workload_sha = sha(wl)

    record = {
        "arm_id": arm_id, "load": load["id"], "load_label": load["label"],
        "input_len": load["input_len"], "output_len": load["output_len"],
        "concurrency": load["concurrency"],
        "pair": pair, "pair_id": pair, "variant": variant,
        "run_id": env["IOA_RUN_ID"],
        "candidate_manifest": ident["manifest"],
        "candidate_identity_sha256": ident["identity_sha256"],
        "candidate_source_env": env["IOA_CANDIDATE_SOURCE"],
        "expected_scheduler_sha256": expected,
        "loaded_scheduler_files": files,
        "loaded_scheduler_sha256s": shas,
        "engine_core_probes": engine_core,
        "all_probes": probes,
        "probe_errors": probe_errors,
        "identity_ok": identity_ok,
        "model_identity": {"model": "Qwen3-8B", "path": str(MODEL),
                           "config_sha256": model_sha},
        "run_dir": run_dir,
        "workload_sha256": workload_sha,
        "medians": medians,
        "attempts": attempts,
        "returncode": rc,
        "duration_s": duration,
        "start_utc": start_iso,
        "resource_monitor": str(res),
        "log": str(log),
    }
    identity_path.write_text(
        json.dumps(record, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8")

    label = load["label"]
    with (OUT / "gpu.log").open("a", encoding="utf-8") as g:
        g.write("L4 %s pair%d %s start %s\n" %
                (label, pair, variant, start_iso))
        if run_dir:
            g.write(run_dir + "\n")
        else:
            g.write("FAILED %s rc=%d\n" % (arm_id, rc))
    print("[l4] %s identity_ok=%s rc=%d run=%s" %
          (arm_id, identity_ok, rc, run_dir), flush=True)
    return record


def aggregate(identities):
    records = {}
    for path in sorted((OUT / "arms").glob("*/arm_identity.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("medians"):
            records[(rec["load"], rec["pair"], rec["variant"])] = rec
    pair_deltas = {}
    for load in LOADS:
        for pair in range(1, PAIRS + 1):
            a = records.get((load["id"], pair, "a"))
            ap = records.get((load["id"], pair, "ap"))
            if not a or not ap:
                continue
            key = "%s-pair%d" % (load["label"], pair)
            if a["workload_sha256"] != ap["workload_sha256"]:
                pair_deltas[key] = {"workload_mismatch": True,
                                    "baseline_workload_sha256": a["workload_sha256"],
                                    "candidate_workload_sha256": ap["workload_sha256"]}
                continue
            deltas = {}
            for metric in METRICS:
                if metric not in a["medians"] or metric not in ap["medians"]:
                    continue
                b, c = a["medians"][metric], ap["medians"][metric]
                if not b or not c:
                    continue
                direction = 1 if metric in HIGHER else -1
                deltas[metric] = round(direction * (c - b) / b * 100, 3)
            pair_deltas[key] = {
                "per_metric_improvement_pct": deltas,
                "baseline_workload_sha256": a["workload_sha256"],
                "candidate_workload_sha256": ap["workload_sha256"],
                "baseline_identity_sha256": a["candidate_identity_sha256"],
                "candidate_identity_sha256": ap["candidate_identity_sha256"],
            }
    (OUT / "pair_deltas.json").write_text(
        json.dumps(pair_deltas, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8")

    per_load = {}
    for load in LOADS:
        keys = [k for k in pair_deltas
                if k.startswith(load["label"] + "-pair")
                and "per_metric_improvement_pct" in pair_deltas[k]]
        if not keys:
            continue
        metrics = list(pair_deltas[keys[0]]["per_metric_improvement_pct"])
        per_load[load["id"]] = {
            "load_label": load["label"],
            "improvement_pct": {
                m: round(statistics.median(
                    [pair_deltas[k]["per_metric_improvement_pct"][m] for k in keys]), 3)
                for m in metrics},
            "pairs": len(keys),
        }
    (OUT / "aggregate.json").write_text(
        json.dumps({"pairs": PAIRS, "total_arms": 24,
                    "per_load": per_load}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps({"status": "L4_COMPLETE", "per_load": per_load}, indent=2),
          flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    identities = load_identity()
    model_sha = sha(MODEL / "config.json")
    summary = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "loads": LOADS, "pairs": PAIRS, "requests": REQUESTS,
        "repeats": REPEATS, "identities": identities,
        "serving_wrapper": str(WRAP),
    }
    (OUT / "config.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8")
    seq = 0
    for load in LOADS:
        for pair in range(1, PAIRS + 1):
            order = ("a", "ap") if pair % 2 else ("ap", "a")
            for variant in order:
                run_arm(8200 + seq, load, pair, variant, identities, model_sha)
                seq += 1
    aggregate(identities)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

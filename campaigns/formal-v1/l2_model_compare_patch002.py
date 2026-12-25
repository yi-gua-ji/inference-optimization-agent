"""C4-08 D1 L2 model-output correctness: real 100-sample collection + strict
comparison against Ref1/Ref2/Ref3.

Runs ON THE SERVER (chunge) with the same identity-bound serving wrapper used
by the D1 L4 campaign:

    IOA_CANDIDATE_SOURCE=candidate-workspaces/scheduler-patch-002/attempt-0001/source
    PYTHONPATH=acceptance-runs/c4-08-patch002-l4/serving-wrapper

The collector inherits PYTHONPATH, so sitecustomize.py forces the frozen
candidate source (including the patched kv_cache_manager.py and scheduler.py)
to be the vllm actually imported by every collector process, and writes real
probe records. compare_formal.json / compare-refN-formal.json are consumed by
build_d1_verdict.py; `all_passed` and `recollect_required` are computed from
the real artifacts and never hand-written.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/ycg/experiments/inference-optimization-agent")
os.chdir(str(ROOT))
sys.path.insert(0, str(ROOT))

from ioa.correctness import run_correctness  # noqa: E402
from evaluation.candidate_workspace import load_manifest, source_root_of  # noqa: E402
from evaluation.source_identity import verify_identity  # noqa: E402

CAND = ROOT / "candidate-workspaces" / "scheduler-patch-002" / "attempt-0001"
ACC = ROOT / "acceptance-runs" / "c4-08-patch002-l4"
OUT = ACC / "l2-model"
WRAP = ACC / "serving-wrapper"
DATASET = ROOT / "experiments" / "correctness" / "cases.jsonl"
MODEL = ROOT / "models" / "Qwen3-8B"
REFROOT = ROOT / "acceptance-runs" / "weekend-20261218" / "correctness"
ROLE = "l2-model-correctness"
EXTRA_MODULES = "vllm.v1.core.kv_cache_manager,vllm.v1.core.sched.scheduler"
MANAGER_MOD = "vllm.v1.core.kv_cache_manager"
MANAGER_REL = "vllm/v1/core/kv_cache_manager.py"
MAX_LOGPROB_DELTA = 0.0
MAX_TOKEN_MISMATCHES = 0
SAMPLES = 100


def jload(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def dump(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8")


def collect(manifest, source):
    """Run the unmodified correctness.py collector under the identity wrapper."""
    OUT.mkdir(parents=True, exist_ok=True)
    probe_dir = OUT / "probes"
    probe_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_CACHE": "cache/test-fixtures",
        "IOA_CANDIDATE_SOURCE": str(source),
        "IOA_SITECUSTOMIZE_DIR": str(WRAP),
        "IOA_IDENTITY_PROBE_DIR": str(probe_dir),
        "IOA_IDENTITY_ROLE": ROLE,
        "IOA_EXTRA_MODULES": EXTRA_MODULES,
        "IOA_ARM": "candidate",
        "IOA_RUN_ID": "c4patch002-l2-model-correctness",
        "PYTHONPATH": str(WRAP) + os.pathsep + env.get("PYTHONPATH", ""),
    })
    cmd = [sys.executable, "-m", "ioa.correctness", "collect",
           "--dataset", str(DATASET), "--output", str(OUT),
           "--model", str(MODEL), "--serial"]
    log = OUT / "collect.log"
    with log.open("ab") as fh:
        fh.write(("\n===== collect %s =====\n" %
                  subprocess.list2cmdline(cmd)).encode("utf-8"))
        fh.flush()
        proc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    return {"command": cmd, "returncode": proc.returncode,
            "log": str(log), "candidate_source_env": str(source)}


def normalize_probe(probe, source):
    """Map the sitecustomize probe onto the source_identity probe schema."""
    extra = probe.get("extra_modules") or {}
    manager = extra.get(MANAGER_MOD) or {}
    sched = extra.get("vllm.v1.core.sched.scheduler") or {}
    return {
        "sys_executable": probe.get("sys_executable"),
        "python_version": probe.get("python_version"),
        "vllm_file": probe.get("vllm_file"),
        "scheduler_file": probe.get("scheduler_file"),
        "scheduler_sha256": probe.get("scheduler_sha256"),
        "source_root": probe.get("candidate_source_env") or str(source),
        "vllm_version": probe.get("vllm_version"),
        "pid": probe.get("pid"),
        "ppid": probe.get("ppid"),
        "role": probe.get("role"),
        "vllm_available": bool(probe.get("vllm_file")
                               and probe.get("scheduler_sha256")),
        "candidate_source_env": probe.get("candidate_source_env"),
        "extra_modules": extra,
        "manager_sha256": manager.get("sha256"),
        "manager_file": manager.get("file"),
        "extra_scheduler_sha256": sched.get("sha256"),
    }


def main():
    recollect = "--recollect" in sys.argv
    manifest, _record = load_manifest(CAND)
    identity = manifest.identity_sha256()
    source = source_root_of(CAND)
    expected_scheduler = manifest.resulting_source_sha256
    expected_manager = manifest.modified_files_sha256[MANAGER_REL]

    have_data = (OUT / "manifest.json").is_file() \
        and (OUT / "requests.jsonl").is_file()
    existing_rows = 0
    if have_data:
        existing_rows = sum(1 for line in
                            (OUT / "requests.jsonl").read_text(
                                encoding="utf-8").splitlines() if line.strip())
    if recollect or not have_data or existing_rows != SAMPLES:
        collection = collect(manifest, source)
    else:
        collection = {"reused_existing_collection": True,
                      "returncode": 0,
                      "rows": existing_rows,
                      "candidate_source_env": str(source)}

    probe_dir = OUT / "probes"
    probes = [jload(p, {}) for p in sorted(probe_dir.glob("probe-*.json"))]
    errors = [jload(p, {}) for p in sorted(probe_dir.glob("probe-error-*.json"))]
    normalized = [normalize_probe(p, source) for p in probes]
    verify_ok, verify_error = True, None
    if normalized:
        try:
            verify_identity(normalized[0], manifest, ROLE)
        except Exception as exc:  # noqa: BLE001 - recorded honestly
            verify_ok, verify_error = False, repr(exc)
    else:
        verify_ok, verify_error = False, "no identity probe produced"

    path_ok = all(
        p.get("candidate_source_env")
        and Path(p["candidate_source_env"]).resolve() == source.resolve()
        for p in normalized)
    sha_ok = all(p.get("scheduler_sha256") == expected_scheduler
                 and p.get("extra_scheduler_sha256") == expected_scheduler
                 for p in normalized)
    manager_ok = all(p.get("manager_sha256") == expected_manager
                     for p in normalized)
    collected_manifest = jload(OUT / "manifest.json", {})
    rows = sum(1 for line in (OUT / "requests.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()) \
        if (OUT / "requests.jsonl").is_file() else 0
    dataset_ok = (collected_manifest.get("dataset_sha256")
                  == hashlib.sha256(DATASET.read_bytes()).hexdigest()
                  and rows == SAMPLES
                  and len(collected_manifest.get("case_ids") or []) == SAMPLES
                  and collected_manifest.get("engine", {}).get("max_num_seqs") == 1)
    compatible = bool(collection.get("returncode") == 0 and not errors
                      and normalized and verify_ok and path_ok and sha_ok
                      and manager_ok and dataset_ok)
    compat = {
        "probe_scheduler_sha256": normalized[0].get("scheduler_sha256")
        if normalized else None,
        "expected_scheduler_sha256": expected_scheduler,
        "probe_manager_sha256": normalized[0].get("manager_sha256")
        if normalized else None,
        "expected_manager_sha256": expected_manager,
        "probe_source_root": normalized[0].get("candidate_source_env")
        if normalized else None,
        "expected_source_root": str(source),
        "path_compatible": path_ok,
        "sha_compatible": sha_ok,
        "manager_compatible": manager_ok,
        "verify_identity_ok": verify_ok,
        "verify_error": verify_error,
        "vllm_available": bool(normalized and normalized[0].get("vllm_available")),
        "collector_returncode": collection.get("returncode"),
        "probe_errors": errors,
        "probe_count": len(normalized),
        "dataset_manifest_ok": dataset_ok,
        "collected_samples": rows,
        "overall_compatible": compatible,
        "recollect_required": not compatible,
    }
    if normalized:
        dump(OUT / "source_probe.json", normalized[0])
    dump(OUT / "collection.json", {"collection": collection,
                                   "identity_compatibility": compat})

    out = {
        "candidate_identity_sha256": identity,
        "attempt": manifest.attempt,
        "candidate_dir": str(OUT),
        "reference_dirs": [str(REFROOT / ("ref-%d" % n)) for n in (1, 2, 3)],
        "policy": {
            "max_logprob_delta": MAX_LOGPROB_DELTA,
            "max_token_mismatches": MAX_TOKEN_MISMATCHES,
            "checks": ["prompt_token_ids", "category", "max_tokens",
                       "token_ids", "text", "finish_reason", "stop_reason",
                       "logprobs", "sample_ids/unexpected/missing"],
        },
        "identity_compatibility": compat,
        "comparisons": {},
        "all_passed": False,
    }
    if not compatible:
        out["status"] = "IDENTITY_INCOMPATIBLE_RECOLLECT_REQUIRED"
        dump(OUT / "compare_formal.json", out)
        print(json.dumps({"status": out["status"],
                          "compatibility": compat}, indent=2))
        return 2

    all_passed = True
    for n in (1, 2, 3):
        ref = REFROOT / ("ref-%d" % n)
        report_path = OUT / ("compare-ref%d-formal.json" % n)
        try:
            result = run_correctness(ref, OUT, MAX_LOGPROB_DELTA,
                                     MAX_TOKEN_MISMATCHES)
            passed = bool(result.get("passed")) \
                and not result.get("token_differences")
            payload = {
                "reference": str(ref),
                "candidate": str(OUT),
                "passed": passed,
                "result": result,
                "computed_by": "correctness.run_correctness",
            }
        except Exception as exc:  # noqa: BLE001 - executed failure, honest
            passed = False
            payload = {
                "reference": str(ref),
                "candidate": str(OUT),
                "passed": False,
                "error": repr(exc),
                "computed_by": "correctness.run_correctness",
            }
        payload["candidate_identity_sha256"] = identity
        payload["attempt"] = manifest.attempt
        dump(report_path, payload)
        out["comparisons"]["ref%d" % n] = {
            "report": str(report_path),
            "passed": passed,
            "samples": (payload.get("result") or {}).get("samples"),
            "token_mismatch_requests": (payload.get("result") or {}).get(
                "token_mismatch_requests"),
            "max_matched_logprob_delta": (payload.get("result") or {}).get(
                "max_matched_logprob_delta"),
            "error": payload.get("error"),
        }
        all_passed = all_passed and passed
        print("[l2-model] ref%d passed=%s" % (n, passed), flush=True)

    out["all_passed"] = bool(all_passed)
    out["status"] = "PASS" if all_passed else "MODEL_OUTPUT_MISMATCH"
    dump(OUT / "compare_formal.json", out)
    print(json.dumps({"status": out["status"],
                      "all_passed": out["all_passed"],
                      "compatibility": compat}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

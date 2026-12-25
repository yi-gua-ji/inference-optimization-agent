"""L2 model-output correctness: 3 REAL correctness.run_correctness comparisons.

Compares the already-collected noop l2-model output against the three frozen
references (Ref1/2/3) with strict token_ids/logprobs/finish_reason/sample-ID
settings. The real 'passed' booleans are written into compare reports and
consumed by the verdict builder (never hand-written True).
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path("/home/ycg/experiments/inference-optimization-agent")
os.chdir(str(ROOT))
sys.path.insert(0, str(ROOT))

from ioa.correctness import run_correctness  # noqa: E402
from evaluation.candidate_workspace import load_manifest, source_root_of  # noqa: E402
from evaluation.source_identity import verify_identity  # noqa: E402

ACC = ROOT / "acceptance-runs" / "c4-07-noop-formal-v1"
NOOP = ROOT / "candidate-workspaces" / "noop" / "attempt-0003"
L2 = ROOT / "acceptance-runs" / "c4-07-noop" / "l2-model"   # read-only collected data
REPORTS = ACC / "l2-model"                                   # new campaign artifacts
REFROOT = ROOT / "acceptance-runs" / "weekend-20261218" / "correctness"
MAX_LOGPROB_DELTA = 0.0
MAX_TOKEN_MISMATCHES = 0


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    manifest, _record = load_manifest(NOOP)
    source = source_root_of(NOOP)
    probe = json.loads((L2 / "source_probe.json").read_text(encoding="utf-8"))
    probe_role = probe.get("role") or "p0-1-noop-model-correctness"

    # --- identity compatibility gate (re-collect would be required if false) ---
    path_ok = False
    try:
        path_ok = (Path(probe.get("source_root", "")).resolve() == source.resolve())
    except Exception:  # noqa: BLE001
        path_ok = False
    sha_ok = probe.get("scheduler_sha256") == manifest.resulting_source_sha256
    verify_ok = True
    verify_error = None
    try:
        verify_identity({**probe, "role": probe_role}, manifest, probe_role)
    except Exception as exc:  # noqa: BLE001 - recorded honestly
        verify_ok, verify_error = False, repr(exc)
    compatible = bool(path_ok and sha_ok and verify_ok and probe.get("vllm_available"))
    compat = {
        "probe_scheduler_sha256": probe.get("scheduler_sha256"),
        "expected_noop_scheduler_sha256": manifest.resulting_source_sha256,
        "probe_source_root": probe.get("source_root"),
        "expected_source_root": str(source),
        "path_compatible": path_ok,
        "sha_compatible": sha_ok,
        "verify_identity_ok": verify_ok,
        "verify_error": verify_error,
        "vllm_available": probe.get("vllm_available"),
        "overall_compatible": compatible,
        "recollect_required": not compatible,
    }

    out = {
        "candidate_identity_sha256": manifest.identity_sha256(),
        "attempt": manifest.attempt,
        "candidate_dir": str(L2),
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
        (REPORTS / "compare_formal.json").write_text(
            json.dumps(out, indent=2, allow_nan=False, default=str) + "\n",
            encoding="utf-8")
        print(json.dumps({"status": out["status"], "compatibility": compat},
                         indent=2))
        return 2

    all_passed = True
    for n in (1, 2, 3):
        ref = REFROOT / ("ref-%d" % n)
        report_path = REPORTS / ("compare-ref%d-formal.json" % n)
        try:
            result = run_correctness(ref, L2, MAX_LOGPROB_DELTA,
                                     MAX_TOKEN_MISMATCHES)
            passed = bool(result.get("passed")) and not result.get("token_differences")
            payload = {
                "reference": str(ref),
                "candidate": str(L2),
                "passed": passed,
                "result": result,
                "computed_by": "correctness.run_correctness",
            }
        except Exception as exc:  # noqa: BLE001 - executed failure, honest
            passed = False
            payload = {
                "reference": str(ref),
                "candidate": str(L2),
                "passed": False,
                "error": repr(exc),
                "computed_by": "correctness.run_correctness",
            }
        payload["candidate_identity_sha256"] = manifest.identity_sha256()
        payload["attempt"] = manifest.attempt
        report_path.write_text(
            json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n",
            encoding="utf-8")
        out["comparisons"]["ref%d" % n] = {
            "report": str(report_path),
            "passed": passed,
            "samples": (result.get("samples") if passed else None),
            "token_mismatch_requests": (result.get("token_mismatch_requests")
                                        if passed else None),
            "max_matched_logprob_delta": (result.get("max_matched_logprob_delta")
                                          if passed else None),
        }
        all_passed = all_passed and passed
        print("[l2-model] ref%d passed=%s" % (n, passed), flush=True)

    out["all_passed"] = bool(all_passed)
    out["status"] = "PASS" if all_passed else "MODEL_OUTPUT_MISMATCH"
    (REPORTS / "compare_formal.json").write_text(
        json.dumps(out, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8")
    print(json.dumps({"status": out["status"],
                      "all_passed": out["all_passed"]}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

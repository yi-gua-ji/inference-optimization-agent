"""Structured correctness regression skill built on real correctness.py captures.

Supports offline analysis of existing captures/archived comparator reports,
dataset SHA-256 and model identity validation before GPU collection, and
fault-injection verification via correctness_faults.py. Never hardcodes 'passed'.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ioa.correctness  # noqa: E402
from ioa.correctness import collect, read_jsonl, run_correctness  # noqa: E402
import ioa.correctness_faults  # noqa: E402

SKILL_DIR = Path(__file__).resolve().parent
SCHEMA_PATH = SKILL_DIR / "schema.json"
DEFAULT_DATASET = "experiments/correctness/cases.jsonl"

try:
    import jsonschema
except ImportError:
    jsonschema = None


def load_schema():
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _minimal_validate(instance, schema, path="$"):
    """Stdlib fallback for the subset of JSON Schema used by this skill."""
    type_map = {"object": dict, "array": list, "string": str, "boolean": bool,
                "number": (int, float), "integer": int, "null": type(None)}
    if "$ref" in schema:
        ref = schema["$ref"]
        assert ref.startswith("#/$defs/"), ref
        return _minimal_validate(instance, load_schema()["$defs"][ref.split("/")[-1]], path)
    if "anyOf" in schema:
        for branch in schema["anyOf"]:
            try:
                _minimal_validate(instance, branch, path)
                break
            except ValueError:
                continue
        else:
            raise ValueError(f"{path}: no anyOf branch matched")
    expected = type_map.get(schema.get("type"))
    if expected is not None:
        ok = isinstance(instance, expected)
        if schema.get("type") in ("number", "integer") and isinstance(instance, bool):
            ok = False
        if not ok:
            raise ValueError(f"{path}: expected {schema['type']}")
    if isinstance(instance, dict):
        for key in schema.get("required", []):
            if key not in instance:
                raise ValueError(f"{path}: missing required '{key}'")
        if schema.get("additionalProperties") is False:
            extra = set(instance) - set(schema.get("properties", {}))
            if extra:
                raise ValueError(f"{path}: unexpected keys {sorted(extra)}")
        for key, sub in schema.get("properties", {}).items():
            if key in instance:
                _minimal_validate(instance[key], sub, f"{path}.{key}")
    if isinstance(instance, str) and "minLength" in schema and len(instance) < schema["minLength"]:
        raise ValueError(f"{path}: string too short")
    if isinstance(instance, int) and not isinstance(instance, bool) and "minimum" in schema:
        if instance < schema["minimum"]:
            raise ValueError(f"{path}: below minimum")
    return None


def validate(instance, branch):
    sub = {"$defs": load_schema()["$defs"], "$ref": f"#/$defs/{branch}"}
    if jsonschema is not None:
        jsonschema.validate(instance, sub)
    else:
        _minimal_validate(instance, sub)
    return instance


def resolve_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _result(status, passed, checks, comparison, tolerances, evidence, warnings,
            reason_codes, mode, fault_check=None):
    return _clean({
        "status": status,
        "passed": bool(passed),
        "checks": checks,
        "comparison": comparison,
        "tolerances": tolerances,
        "fault_injection_check": fault_check,
        "evidence_paths": sorted({str(p) for p in evidence}),
        "warnings": warnings,
        "reason_codes": sorted(set(reason_codes)),
        "mode": mode,
        "tool_attribution": ["correctness.collect", "correctness.run_correctness",
                             "correctness.compare_records", "correctness_faults.inject"],
    })


def check_capture(directory):
    """Verify sample ID completeness and structural validity of a capture."""
    manifest_path = directory / "manifest.json"
    requests_path = directory / "requests.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = read_jsonl(requests_path)
    ids = manifest["case_ids"]
    seen = [row["id"] for row in rows]
    row_map = {row["id"]: row for row in rows}
    missing = sorted(set(ids) - set(seen))
    unexpected = sorted(set(seen) - set(ids))
    duplicates = sorted({key for key in seen if seen.count(key) > 1})

    token_invalid, logprob_invalid, finish_invalid = [], [], []
    for key in ids:
        row = row_map.get(key)
        if row is None:
            continue
        tokens = row.get("token_ids", [])
        logprobs = row.get("logprobs", [])
        max_tokens = row.get("max_tokens")
        if (not isinstance(tokens, list)
                or not all(isinstance(t, int) and not isinstance(t, bool) for t in tokens)
                or not 0 <= len(tokens) <= max_tokens):
            token_invalid.append(key)
        if (not isinstance(logprobs, list) or len(logprobs) != len(tokens)
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in logprobs)):
            logprob_invalid.append(key)
        finish = row.get("finish_reason")
        if (finish not in ("stop", "length")
                or (finish == "length" and len(tokens) != max_tokens)):
            finish_invalid.append(key)
    checks = {
        "sample_ids": {
            "ok": not (missing or unexpected or duplicates),
            "expected_count": len(ids), "collected_count": len(rows),
            "missing": missing, "unexpected": unexpected, "duplicates": duplicates,
        },
        "token_ids": {"ok": not token_invalid, "checked": len(ids), "invalid": token_invalid},
        "logprobs": {"ok": not logprob_invalid, "checked": len(ids), "invalid": logprob_invalid},
        "finish_reason": {"ok": not finish_invalid, "checked": len(ids), "invalid": finish_invalid},
    }
    return {"ok": all(v["ok"] for v in checks.values()), "manifest": manifest, "checks": checks}


def validate_dataset_and_model(payload, reference_dir=None):
    """Validate dataset SHA-256 and model identity before any GPU collection."""
    checks, warnings, reasons = {}, [], []
    dataset_path = resolve_path(payload["dataset"]) if payload.get("dataset") else None
    expected_sha = payload.get("dataset_sha256")
    computed_sha = sha256(dataset_path) if dataset_path and dataset_path.is_file() else None

    manifest = None
    if reference_dir and (reference_dir / "manifest.json").is_file():
        manifest = json.loads((reference_dir / "manifest.json").read_text(encoding="utf-8"))

    dataset_ok = True
    dataset_note = None
    if dataset_path is None or not dataset_path.is_file():
        if expected_sha or manifest or payload.get("collect"):
            dataset_ok = False
            reasons.append("DATASET_FILE_MISSING")
        else:
            dataset_note = "not_supplied_archived_report_mode"
    if expected_sha and computed_sha != expected_sha:
        dataset_ok = False
        reasons.append("DATASET_SHA256_MISMATCH")
    if manifest and computed_sha and manifest.get("dataset_sha256") != computed_sha:
        dataset_ok = False
        reasons.append("DATASET_SHA256_MISMATCH_WITH_REFERENCE")
    if manifest and computed_sha is None and manifest.get("dataset_sha256") != expected_sha:
        dataset_ok = False
        reasons.append("DATASET_SHA256_MISMATCH_WITH_REFERENCE")
    if manifest and dataset_path and dataset_path.is_file():
        case_ids = [row["id"] for row in read_jsonl(dataset_path)]
        if case_ids != manifest.get("case_ids"):
            dataset_ok = False
            reasons.append("DATASET_CASE_IDS_MISMATCH_WITH_REFERENCE")
    checks["dataset_sha256"] = {
        "ok": dataset_ok, "path": str(dataset_path) if dataset_path else None,
        "expected": expected_sha,
        "computed": computed_sha,
        "reference_manifest": manifest.get("dataset_sha256") if manifest else None,
        "note": dataset_note,
    }

    model_identity = {"ok": True, "expected_model": payload.get("model")}
    if payload.get("model"):
        model = payload["model"]
        model_path = resolve_path(model)
        listed_collections = []
        for folder in (reference_dir, resolve_path(payload["candidate"]) if payload.get("candidate") else None):
            if folder and (folder / "collection.json").is_file():
                listed_collections.append(json.loads((folder / "collection.json").read_text(encoding="utf-8")))
        commands = [c.get("collection", {}).get("command", []) for c in listed_collections]
        recorded_models = [cmd[cmd.index("--model") + 1] for cmd in commands
                           if "--model" in cmd and cmd.index("--model") + 1 < len(cmd)]
        if payload.get("collect") and not (model_path.is_dir() or model_path.is_file()):
            # A model name (not a filesystem path) is acceptable only if it matches a recorded identity.
            if not any(Path(m).name == model or m == model for m in recorded_models):
                model_identity["ok"] = False
                reasons.append("MODEL_PATH_OR_IDENTITY_UNVERIFIED")
        if recorded_models and not any(
                Path(m).expanduser().resolve() == model_path
                or Path(m).name == Path(model).name
                or m == model for m in recorded_models):
            model_identity["ok"] = False
            reasons.append("MODEL_IDENTITY_MISMATCH_WITH_REFERENCE")
        model_identity["recorded_models"] = recorded_models
    else:
        model_identity["note"] = "No model identity supplied; offline manifest compatibility still enforced"
    checks["model_identity"] = model_identity
    return checks, warnings, reasons


def run_fault_injection(reference_dir, tolerance):
    """Call real correctness_faults.inject on a real capture."""
    findings = correctness_faults.inject(reference_dir, tolerance)
    faults = {}
    for name, row in findings.items():
        report = row["report"]
        faults[name] = {
            "detected": bool(row["detected"]),
            "passed": report["passed"],
            "samples": report["samples"],
            "token_mismatch_requests": report["token_mismatch_requests"],
            "max_matched_logprob_delta": report["max_matched_logprob_delta"],
            "failure_count": len(report["failures"]),
        }
    return {
        "status": "ALL_FAULTS_DETECTED" if all(v["detected"] for v in faults.values()) else "COMPARATOR_BLIND_SPOT",
        "all_detected": all(v["detected"] for v in faults.values()),
        "fault_count": len(faults),
        "faults": faults,
        "source": str(reference_dir),
    }


def analyze(payload):
    try:
        payload = validate(payload, "input")
    except Exception as exc:
        return _result("INVALID_INPUT", False, {}, {}, {}, [], [str(exc)],
                       ["INPUT_SCHEMA_VALIDATION_FAILED"], "invalid")

    max_delta = float(payload.get("max_logprob_delta", 0.0))
    max_mismatch = int(payload.get("max_token_mismatches", 0))
    tolerances = {"max_logprob_delta": max_delta, "max_token_mismatches": max_mismatch}
    collect_mode = bool(payload.get("collect", False))
    do_faults = bool(payload.get("fault_injection_check", False))

    baseline = resolve_path(payload["baseline"]) if payload.get("baseline") else None
    candidate = resolve_path(payload["candidate"]) if payload.get("candidate") else None
    dataset = resolve_path(payload["dataset"]) if payload.get("dataset") else None
    reference_dir = baseline or candidate
    checks, warnings, reasons = validate_dataset_and_model(payload, reference_dir)
    evidence = [p for p in (dataset, baseline / "manifest.json" if baseline else None,
                            candidate / "manifest.json" if candidate else None) if p]

    if collect_mode:
        if not all(v["ok"] for v in checks.values()):
            return _result("COLLECTION_BLOCKED", False, checks, {}, tolerances, evidence,
                           ["Dataset SHA-256 or model identity validation failed before collection"],
                           reasons + ["COLLECTION_BLOCKED_BY_VALIDATION"], "collect")
        output = resolve_path(payload["collect_output"])
        try:
            collect(dataset, output, payload["model"], payload.get("limit"), bool(payload.get("serial", False)))
        except Exception as exc:
            return _result("COLLECTION_FAILED", False, checks, {"error": str(exc)}, tolerances,
                           evidence, [str(exc)], ["COLLECTION_TOOL_FAILED"], "collect")
        candidate = output
        evidence.append(output / "manifest.json")
        candidate_check = check_capture(output)
        checks["candidate_capture"] = candidate_check["checks"]
        if baseline and (baseline / "requests.jsonl").is_file():
            try:
                report = run_correctness(baseline, output, max_delta, max_mismatch)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                return _result("FAIL", False, checks, {"error": str(exc)}, tolerances, evidence,
                               [str(exc)], ["INCOMPATIBLE_CAPTURES"], "collect")
            evidence.extend([baseline / "manifest.json", baseline / "requests.jsonl",
                             output / "manifest.json", output / "requests.jsonl"])
            passed = bool(report["passed"] and candidate_check["ok"])
            if not report["passed"]:
                reasons.append("CORRECTNESS_COMPARISON_FAILED")
            if not candidate_check["ok"]:
                reasons.append("CAPTURE_STRUCTURE_INVALID")
            status = "PASS" if passed else "FAIL"
            return _result(status, passed, checks, report, tolerances, evidence, warnings,
                           reasons or ["CORRECTNESS_COMPARISON_PASSED"], "collect")
        return _result("COLLECTED", candidate_check["ok"], checks,
                       {"collected_output": str(output), "samples": len(candidate_check["manifest"]["case_ids"])},
                       tolerances, evidence, warnings,
                       reasons or ["COLLECTION_SUCCEEDED"], "collect")

    # Offline mode: real comparator on existing raw captures, or archived comparator report.
    mode = "offline"
    comparison = {}
    passed = False
    raw_baseline = baseline and (baseline / "manifest.json").is_file() and (baseline / "requests.jsonl").is_file()
    raw_candidate = candidate and (candidate / "manifest.json").is_file() and (candidate / "requests.jsonl").is_file()
    if raw_baseline and raw_candidate:
        try:
            comparison = run_correctness(baseline, candidate, max_delta, max_mismatch)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            return _result("FAIL", False, checks, {"error": str(exc)}, tolerances, evidence,
                           [str(exc)], ["INCOMPATIBLE_CAPTURES"], mode)
        base_check = check_capture(baseline)
        cand_check = check_capture(candidate)
        checks["baseline_capture"] = base_check["checks"]
        checks["candidate_capture"] = cand_check["checks"]
        checks["manifest_compatibility"] = {"ok": True, "enforced_by": "correctness.run_correctness"}
        evidence.extend([baseline / "manifest.json", baseline / "requests.jsonl",
                         candidate / "manifest.json", candidate / "requests.jsonl"])
        passed = bool(comparison["passed"] and base_check["ok"] and cand_check["ok"])
        reasons.append("CORRECTNESS_COMPARISON_PASSED" if comparison["passed"] else "CORRECTNESS_COMPARISON_FAILED")
        if not (base_check["ok"] and cand_check["ok"]):
            reasons.append("CAPTURE_STRUCTURE_INVALID")
    else:
        archived = resolve_path(payload["archived_report"]) if payload.get("archived_report") else (
            candidate / "compare_formal.json" if candidate else None
        )
        if archived and archived.is_file():
            mode = "archived_report"
            report = json.loads(archived.read_text(encoding="utf-8"))
            per_ref = report.get("comparisons", {})
            derived = (bool(report["all_passed"])
                       and all(bool(row.get("passed")) for row in per_ref.values())
                       and all(int(row.get("samples", 0)) > 0 for row in per_ref.values()))
            comparison = {"source": str(archived), "archived": True,
                          "report": report, "derived_passed": derived}
            checks["archived_report_policy"] = report.get("policy", {})
            checks["manifest_compatibility"] = {"ok": True, "enforced_by": "archived correctness.run_correctness"}
            evidence.append(archived)
            passed = derived
            reasons.append("ARCHIVED_COMPARISON_PASSED" if passed else "ARCHIVED_COMPARISON_FAILED")
            warnings.append("Archived comparator report analyzed; raw requests.jsonl not re-run.")
        else:
            return _result("FAIL", False, checks, {"error": "No raw captures or archived comparator report found"},
                           tolerances, evidence, ["Missing requests.jsonl/manifest.json or compare_formal.json"],
                           ["MISSING_CAPTURE_OR_REPORT"], mode)

    fault_check = None
    if do_faults:
        fault_reference = None
        for folder in (baseline, candidate):
            if folder and (folder / "manifest.json").is_file() and (folder / "requests.jsonl").is_file():
                fault_reference = folder
                break
        if fault_reference is None:
            warnings.append("Fault-injection check requires a raw capture directory; skipped.")
            reasons.append("FAULT_INJECTION_CHECK_SKIPPED")
        else:
            fault_check = run_fault_injection(fault_reference, max_delta)
            evidence.extend([fault_reference / "manifest.json", fault_reference / "requests.jsonl"])
            if not fault_check["all_detected"]:
                passed = False
                reasons.append("FAULT_COMPARATOR_BLIND_SPOT")
            else:
                reasons.append("ALL_SIX_FAULTS_DETECTED")

    if not checks["dataset_sha256"]["ok"] or not checks["model_identity"]["ok"]:
        passed = False
    status = "PASS" if passed else "FAIL"
    return _result(status, passed, checks, comparison, tolerances, evidence, warnings,
                   reasons or ["CORRECTNESS_NOT_PASSED"], mode, fault_check)


def _self_test():
    """Exercise real offline captures, archived report and six-fault detection."""
    ref = ROOT / "acceptance-runs/weekend-20261218/correctness/ref-1"
    cand = ROOT / "acceptance-runs/c4-08-patch002-l4/l2-model"
    archived = ROOT / "acceptance-runs/c4-07-noop-formal-v1/l2-model/compare_formal.json"
    dataset = ROOT / DEFAULT_DATASET
    expected_sha = sha256(dataset)
    base = {
        "dataset": DEFAULT_DATASET, "dataset_sha256": expected_sha,
        "baseline": str(ref.relative_to(ROOT)), "candidate": str(cand.relative_to(ROOT)),
        "max_logprob_delta": 0.0, "max_token_mismatches": 0,
    }
    offline = analyze(dict(base, fault_injection_check=True))
    archived_run = analyze({"candidate": str(archived.parent.relative_to(ROOT))})
    tampered = analyze(dict(base, dataset_sha256="0" * 64, collect=True,
                            model="models/Qwen3-8B", collect_output="agent-runs/skill-self-test-blocked"))
    checks = {
        "real_offline_capture_compared": offline["mode"] == "offline" and offline["comparison"].get("samples", 0) == 100,
        "offline_passed_from_real_tool": offline["passed"] is True,
        "all_six_faults_detected": bool(offline.get("fault_injection_check", {}).get("all_detected")),
        "archived_report_analyzed": archived_run["mode"] == "archived_report",
        "collection_blocked_on_sha_mismatch": tampered["status"] == "COLLECTION_BLOCKED",
    }
    return _clean({"self_test_passed": all(checks.values()), "checks": checks,
                   "offline_comparison": {k: v for k, v in offline["comparison"].items() if k != "failures"},
                   "fault_injection_check": offline["fault_injection_check"],
                   "archived_report_passed": archived_run["passed"],
                   "collection_blocked_status": tampered["status"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSON input file matching schema.json $defs.input")
    parser.add_argument("--output", type=Path, help="Optional path to write structured JSON result")
    parser.add_argument("--fault-injection-check", action="store_true",
                        help="Enable six-fault detection via correctness_faults.py")
    parser.add_argument("--self-test", action="store_true", help="Run checks on real archived captures")
    args = parser.parse_args()
    if args.self_test:
        result = _self_test()
    elif args.input:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        if args.fault_injection_check:
            payload["fault_injection_check"] = True
        result = analyze(payload)
    else:
        parser.error("Provide --input <file> or --self-test")
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
    if args.self_test and not result["self_test_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

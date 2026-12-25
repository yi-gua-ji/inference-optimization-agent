"""Interpret real benchmark result directories with the existing comparison tools.

Calls compare.py (load_run / compare) and performance_comparison.py
(compare_experiments), optionally reads evaluation/acceptance_policy_v2.json,
and emits a structured JSON interpretation. No GPU and no GPU-result synthesis.
"""
import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ioa.compare import METRICS, compare, load_run  # noqa: E402
from ioa.performance_comparison import compare_experiments  # noqa: E402

SKILL_DIR = Path(__file__).resolve().parent
SCHEMA_PATH = SKILL_DIR / "schema.json"
DEFAULT_POLICY = "evaluation/acceptance_policy_v2.json"
DEFAULT_MIN_SAMPLES = 128
FLOW_CHECK_REQUESTS = 16
NOISE_METRICS = ("output_throughput", "p99_tpot_ms")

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
        target = load_schema()["$defs"][ref.split("/")[-1]]
        return _minimal_validate(instance, target, path)
    if "not" in schema:
        try:
            _minimal_validate(instance, schema["not"], path)
        except ValueError:
            return
        raise ValueError(f"{path}: forbidden shape present")
    if "anyOf" in schema:
        errors = []
        for branch in schema["anyOf"]:
            try:
                _minimal_validate(instance, branch, path)
                break
            except ValueError as exc:
                errors.append(str(exc))
        else:
            raise ValueError(f"{path}: no anyOf branch matched ({errors})")
    expected = type_map.get(schema.get("type"))
    if expected is not None:
        ok = isinstance(instance, expected)
        if schema.get("type") == "number" and isinstance(instance, bool):
            ok = False
        if schema.get("type") == "integer" and isinstance(instance, bool):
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
    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            raise ValueError(f"{path}: too few items")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            raise ValueError(f"{path}: too many items")
        if "items" in schema:
            for i, item in enumerate(instance):
                _minimal_validate(item, schema["items"], f"{path}[{i}]")
    if isinstance(instance, str) and "minLength" in schema and len(instance) < schema["minLength"]:
        raise ValueError(f"{path}: string too short")
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            raise ValueError(f"{path}: below minimum")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            raise ValueError(f"{path}: must exceed exclusiveMinimum")
        if "exclusiveMaximum" in schema and instance >= schema["exclusiveMaximum"]:
            raise ValueError(f"{path}: must be below exclusiveMaximum")
    return None


def validate(instance, branch):
    schema = load_schema()
    sub = {"$defs": schema["$defs"], "$ref": f"#/$defs/{branch}"}
    if jsonschema is not None:
        jsonschema.validate(instance, sub)
    else:
        _minimal_validate(instance, sub)
    return instance


def resolve_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def _clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _load_policy(policy_path):
    path = resolve_path(policy_path)
    return path, json.loads(path.read_text(encoding="utf-8"))


def _load_bands(policy):
    """Return frozen A/A MAD noise bands keyed by load id."""
    weekend = policy.get("aa_basis", {}).get("weekend_e2e_aa", {})
    return {
        "output_throughput": weekend.get("output_throughput_mad_pct", {}),
        "p99_tpot_ms": weekend.get("p99_tpot_ms_mad_pct", {}),
    }


def _load_id(config):
    return f"{config.get('input_len')}x{config.get('concurrency')}"


def _load_key(config):
    length, conc = config.get("input_len"), config.get("concurrency")
    return {(128, 1): "l1", (128, 2): "l2", (512, 1): "l3", (512, 2): "l4"}.get((length, conc))


def evidence_paths_for(pairs, policy_path):
    paths = {resolve_path(policy_path)}
    for baseline, candidate in pairs:
        for folder in (baseline, candidate):
            meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            paths.add(folder / "manifest.json")
            if meta.get("workload"):
                paths.add(folder / "workload.jsonl")
            for i in range(1, meta["config"]["repeats"] + 1):
                paths.add(folder / f"run-{i}.json")
    return sorted(str(p) for p in paths)


def _invalid(status, reason_codes, warnings, confidence=None):
    return _clean({
        "status": status,
        "direction": {"convention": "signed_improvement_pct > 0 means candidate better"},
        "metric_deltas": {},
        "noise_band_check": {"status": "not_evaluated"},
        "significance": {"claimed": False, "status": "NOT_EVALUATED"},
        "sample_adequacy": {"status": "not_evaluated"},
        "confidence": confidence,
        "evidence_paths": [],
        "warnings": warnings,
        "reason_codes": reason_codes,
        "pairs": [],
        "policy_version": None,
        "tool_attribution": [],
    })


def interpret(payload):
    """Interpret benchmark run dirs; never fabricates or invents hardware results."""
    try:
        payload = validate(payload, "input")
    except Exception as exc:
        return _invalid("INVALID_INPUT", ["INPUT_SCHEMA_VALIDATION_FAILED"], [str(exc)])

    confidence = payload.get("confidence", 0.95)
    independent = bool(payload.get("independent_pairs", False))
    policy_path = payload.get("policy_path", DEFAULT_POLICY)
    min_samples = payload.get("min_samples_per_round", DEFAULT_MIN_SAMPLES)

    raw_pairs = payload.get("pairs")
    if raw_pairs is None:
        raw_pairs = [[payload["baseline"], payload["candidate"]]]
    try:
        pairs = [(resolve_path(a), resolve_path(b)) for a, b in raw_pairs]
    except Exception as exc:
        return _invalid("INVALID_INPUT", ["INVALID_PAIR_PATHS"], [str(exc)], confidence)

    try:
        policy_path_resolved, policy = _load_policy(policy_path)
    except Exception as exc:
        return _invalid("INVALID_INPUT", ["POLICY_LOAD_FAILED"], [str(exc)], confidence)

    higher_better = set(policy.get("higher_better_metrics", ["output_throughput", "request_throughput"]))
    soft_tol = policy.get("soft_regression_tolerance_pct", {})
    hard_tol = float(policy.get("e2e_regression_tolerance_pct", 5.0))
    min_gain = float(policy.get("min_e2e_gain_pct", 5.0))
    hard_metrics = set(policy.get("hard_regression_metrics", ["p99_ttft_ms", "p99_e2el_ms", "output_throughput"]))
    bands = _load_bands(policy)

    try:
        # Real tool calls: enforces frozen workload, config/GPU/server/client/torch/python,
        # no reused raw measurements, no vLLM version drift within an arm.
        batch = compare_experiments(pairs, independent_pairs=independent, confidence=confidence)
        base_run, cand_run = load_run(pairs[0][0]), load_run(pairs[0][1])
        first_deltas = compare(base_run[:2], cand_run[:2])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        msg = str(exc)
        code = "INCOMPATIBLE_WORKLOAD" if "workload" in msg.lower() else "INCOMPATIBLE_BENCHMARK_INPUT"
        if "reused" in msg.lower():
            code = "REUSED_RAW_MEASUREMENTS"
        elif "version differs" in msg.lower():
            code = "VERSION_DRIFT_WITHIN_ARM"
        elif "independent pairs" in msg.lower():
            code = "INDEPENDENT_PAIRS_REJECTED"
        return _invalid("INCOMPATIBLE_INPUT", [code], [msg], confidence)

    evidence = evidence_paths_for(pairs, policy_path_resolved)
    warnings, reason_codes = [], []

    metric_deltas = {}
    for metric in METRICS:
        direction = "higher" if metric in higher_better else "lower"
        # performance_comparison.compare_experiments already applies the direction
        # sign: positive means candidate better for every metric.
        signed = batch["metrics"][metric]["improvement_pct"]["median"]
        raw_delta = first_deltas[metric] if len(pairs) == 1 else None
        metric_deltas[metric] = {
            "direction": direction,
            "baseline_median": base_run[1][metric],
            "candidate_median": cand_run[1][metric],
            "raw_change_pct": raw_delta,
            "signed_improvement_pct": signed,
            "per_pair_signed_improvement_pct": batch["metrics"][metric]["improvement_pct"]["values"],
            "mad_pct": batch["metrics"][metric]["improvement_pct"]["mad"],
            "confidence_interval_pct": batch["metrics"][metric]["confidence_interval_pct"],
            "classification": (
                "improvement" if signed > 0 else "regression" if signed < 0 else "no_change"
            ),
            "hard_metric": metric in hard_metrics,
        }

    config = base_run[0]["config"]
    load_key = _load_key(config)
    noise_band = {
        "status": "evaluated",
        "load_id": load_key,
        "load_label": _load_id(config),
        "band_definition": "abs(signed_improvement_pct) <= 3 * frozen_weekend_aa_mad_pct",
        "source": str(policy_path_resolved),
        "metrics": {},
    }
    for metric in NOISE_METRICS:
        by_load = bands.get(metric, {})
        mad = by_load.get(load_key) if load_key else None
        mad_values = list(by_load.values())
        frozen_range = [min(mad_values), max(mad_values)] if mad_values else None
        improvement = metric_deltas[metric]["signed_improvement_pct"]
        band = round(3 * mad, 6) if mad is not None else None
        classification = (
            "no_frozen_band_for_load" if band is None else
            "within_noise_band" if abs(improvement) <= band else "outside_noise_band"
        )
        noise_band["metrics"][metric] = {
            "signed_improvement_pct": improvement,
            "frozen_aa_mad_pct": mad,
            "frozen_aa_mad_range_pct": frozen_range,
            "three_mad_band_pct": band,
            "classification": classification,
        }
        if classification == "within_noise_band":
            reason_codes.append(f"WITHIN_AA_NOISE_BAND:{metric}")
    noise_band["all_within_noise_band"] = all(
        row["classification"] == "within_noise_band" for row in noise_band["metrics"].values()
    )

    # Sample adequacy: 16-request runs are flow checks by project convention.
    sample_counts = []
    for baseline, candidate in pairs:
        for folder in (baseline, candidate):
            sample_counts.append(int(load_run(folder)[0]["config"]["requests"]))
    min_requests = min(sample_counts)
    if min_requests <= FLOW_CHECK_REQUESTS:
        sample_adequacy = {
            "status": "FLOW_CHECK_ONLY",
            "adequate_for_performance_claim": False,
            "requests_per_round": sample_counts,
            "min_requests_per_round": min_requests,
            "min_samples_per_round": min_samples,
            "flow_check_threshold_requests": FLOW_CHECK_REQUESTS,
        }
        reason_codes.append("FLOW_CHECK_ONLY_NOT_PERFORMANCE_CLAIM")
        warnings.append(
            f"Flow-check runs ({min_requests} requests/round) cannot support performance claims; "
            "interpret deltas as correctness/flow checks only."
        )
    elif min_requests < min_samples:
        sample_adequacy = {
            "status": "BELOW_MIN_SAMPLES",
            "adequate_for_performance_claim": False,
            "requests_per_round": sample_counts,
            "min_requests_per_round": min_requests,
            "min_samples_per_round": min_samples,
            "flow_check_threshold_requests": FLOW_CHECK_REQUESTS,
        }
        reason_codes.append("SAMPLE_COUNT_BELOW_CONFIGURED_MINIMUM")
        warnings.append(f"Requests/round {min_requests} < configured minimum {min_samples}.")
    else:
        sample_adequacy = {
            "status": "ADEQUATE",
            "adequate_for_performance_claim": True,
            "requests_per_round": sample_counts,
            "min_requests_per_round": min_requests,
            "min_samples_per_round": min_samples,
            "flow_check_threshold_requests": FLOW_CHECK_REQUESTS,
        }

    # Significance: never claim without declared independent pairs.
    interval_status = batch["interval_status"]
    main_metric = "output_throughput"
    main_ci = batch["metrics"][main_metric]["confidence_interval_pct"]
    if not independent:
        significance = {
            "claimed": False,
            "status": "NOT_ASSESSED_NO_INDEPENDENT_PAIRS",
            "interval_status": interval_status,
            "main_metric": main_metric,
            "main_metric_interval_pct": None,
            "formal_hypothesis_test": False,
        }
        reason_codes.append("NO_INDEPENDENT_PAIRS_FOR_SIGNIFICANCE")
        warnings.append("Significance is never claimed without independently executed pairs.")
    elif main_ci is None or main_ci["lower"] <= 0 <= main_ci["upper"]:
        significance = {
            "claimed": False,
            "status": "INTERVAL_INCLUDES_ZERO" if main_ci else "INSUFFICIENT_INDEPENDENT_PAIRS",
            "interval_status": interval_status,
            "main_metric": main_metric,
            "main_metric_interval_pct": main_ci,
            "formal_hypothesis_test": False,
        }
        reason_codes.append("SIGNIFICANCE_NOT_ESTABLISHED")
    else:
        significance = {
            "claimed": True,
            "status": "ORDER_STATISTIC_INTERVAL_EXCLUDES_ZERO",
            "interval_status": interval_status,
            "main_metric": main_metric,
            "main_metric_interval_pct": main_ci,
            "formal_hypothesis_test": False,
            "caveat": "Order-statistic median interval only; not a formal hypothesis test.",
        }
        reason_codes.append("INDEPENDENT_PAIRS_INTERVAL_EXCLUDES_ZERO")

    # Status classification (policy thresholds are read from policy, never hardcoded here).
    hard_regressions = [
        m for m, row in metric_deltas.items()
        if row["hard_metric"] and row["signed_improvement_pct"] <= -hard_tol
    ]
    soft_regressions = [
        m for m, row in metric_deltas.items()
        if m in soft_tol and -hard_tol < row["signed_improvement_pct"] < -float(soft_tol[m])
    ]
    best_gain = max(row["signed_improvement_pct"] for row in metric_deltas.values())
    if hard_regressions:
        reason_codes.append("HARD_REGRESSION_DETECTED")
        warnings.append(f"Hard regression beyond -{hard_tol}%: {hard_regressions}")
    if soft_regressions:
        reason_codes.append("SOFT_REGRESSION_DETECTED")
        warnings.append(f"Soft regression beyond configured tolerance: {soft_regressions}")
    if best_gain >= min_gain:
        reason_codes.append("MIN_E2E_GAIN_MET")

    if sample_adequacy["status"] == "FLOW_CHECK_ONLY":
        status = "FLOW_CHECK_ONLY_NOT_PERFORMANCE_CLAIM"
    elif sample_adequacy["status"] == "BELOW_MIN_SAMPLES":
        status = "INSUFFICIENT_SAMPLES"
    elif hard_regressions:
        status = "HARD_REGRESSION"
    elif soft_regressions:
        status = "SOFT_REGRESSION"
    elif best_gain >= min_gain:
        status = "PERFORMANCE_GAIN"
    elif noise_band["all_within_noise_band"]:
        status = "WITHIN_NOISE_BAND"
    else:
        status = "INCONCLUSIVE"

    return _clean({
        "status": status,
        "direction": {
            "convention": "signed_improvement_pct > 0 means candidate better",
            "higher_better_metrics": sorted(higher_better),
            "lower_better_metrics": sorted(set(METRICS) - higher_better),
        },
        "metric_deltas": metric_deltas,
        "noise_band_check": noise_band,
        "significance": significance,
        "sample_adequacy": sample_adequacy,
        "confidence": confidence,
        "evidence_paths": evidence,
        "warnings": warnings,
        "reason_codes": sorted(set(reason_codes)),
        "pairs": [{"baseline": str(a), "candidate": str(b)} for a, b in pairs],
        "policy_version": policy.get("policy_version"),
        "tool_attribution": [
            "compare.load_run", "compare.compare",
            "performance_comparison.compare_experiments",
        ],
    })


def _self_test():
    """Run structural checks against real archived runs/ data; no fabricated results."""
    summary = json.loads((ROOT / "weekend/aa_weekend_summary.json").read_text(encoding="utf-8"))
    pair_spec = summary["loads"]["l1"]["pairs"][0]
    aa_pair = [pair_spec["arm_a_run_dir"], pair_spec["arm_ap_run_dir"]]
    aa = interpret({"pairs": [aa_pair], "independent_pairs": False})
    checks = {
        "real_aa_pair_loaded": bool(aa["evidence_paths"]),
        "flow_check_flag_present": "FLOW_CHECK_ONLY_NOT_PERFORMANCE_CLAIM" in aa["reason_codes"],
        "significance_not_claimed": aa["significance"]["claimed"] is False,
        "noise_band_evaluated": aa["noise_band_check"]["status"] == "evaluated",
    }
    # Find a real compatible pair whose observed throughput delta exceeds 3*MAD.
    policy = json.loads((ROOT / DEFAULT_POLICY).read_text(encoding="utf-8"))
    mad = _load_bands(policy)["output_throughput"]
    candidates = []
    for folder in sorted((ROOT / "runs").iterdir()):
        if not (folder / "manifest.json").exists():
            continue
        try:
            meta, medians = load_run(folder)
        except (OSError, KeyError, ValueError):
            continue
        if meta.get("workload") and medians.get("output_throughput"):
            candidates.append((folder, meta, medians))
    outside = None
    for i, (left, lm, lmed) in enumerate(candidates):
        key = _load_key(lm["config"])
        if key not in mad:
            continue
        for right, rm, rmed in candidates[i + 1:]:
            try:
                d = compare((lm, lmed), (rm, rmed))
            except ValueError:
                continue
            signed = d["output_throughput"] if "output_throughput" in higher_better(policy) else -d["output_throughput"]
            if abs(signed) > 3 * mad[key]:
                outside = {
                    "pair": [str(left.relative_to(ROOT)), str(right.relative_to(ROOT))],
                    "signed_improvement_pct": signed,
                    "three_mad_band_pct": 3 * mad[key],
                }
                break
        if outside:
            break
    checks["outside_noise_pair_found_in_archived_runs"] = outside is not None
    # Incompatible workload refusal.
    l3 = summary["loads"]["l3"]["pairs"][0]
    bad = interpret({"pairs": [[aa_pair[0], l3["arm_a_run_dir"]]]})
    checks["incompatible_workload_refused"] = bad["status"] == "INCOMPATIBLE_INPUT"
    passed = all(checks.values())
    return _clean({
        "self_test_passed": passed,
        "checks": checks,
        "real_aa_interpretation": aa,
        "outside_noise_example": outside,
        "incompatible_refusal": {"status": bad["status"], "reason_codes": bad["reason_codes"]},
    })


def higher_better(policy):
    return set(policy.get("higher_better_metrics", ["output_throughput", "request_throughput"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSON input file matching schema.json $defs.input")
    parser.add_argument("--output", type=Path, help="Optional path to write structured JSON result")
    parser.add_argument("--self-test", action="store_true", help="Run structural checks on real archived runs/")
    args = parser.parse_args()
    if args.self_test:
        result = _self_test()
    elif args.input:
        result = interpret(json.loads(args.input.read_text(encoding="utf-8")))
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

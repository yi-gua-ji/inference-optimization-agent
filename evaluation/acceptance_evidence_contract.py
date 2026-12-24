"""F-04.5: strict, reusable evidence contracts for formal acceptance.

Two independent guards live here so that D1 and C1 verdict builders cannot
drift in their statistical口径 or silently skip bad measurement pairs:

1. `validate_l4_pairs()` - exact per-load / per-pair / per-variant coverage
   (3 independent (a, ap) pairs per load), workload_sha256 agreement,
   candidate source identity, successful execution, and complete finite
   non-bool raw metrics. Any duplicate, missing, stale or malformed arm
   explicitly invalidates the L4 record and is reported as contamination.
   The emitted `loads` payload uses the MEDIAN OF THE SIGNED PER-PAIR
   IMPROVEMENTS as the primary metric while preserving
   `baseline_medians` / `candidate_medians` for independent recomputation.

2. `validate_l3_metadata()` - formal preset, CPU affinity, gc policy,
   samples/warmup, scenarios and golden validity are read ONLY from the
   actual run's campaign config/manifest and batch `summary-*.json` /
   `config` / `correctness.json`, never inferred from run_aa_ab.sh text.
   Missing fields explicitly mark the L3 record invalid.
"""
import json
import statistics
from pathlib import Path

E2E_METRICS = ("output_throughput", "request_throughput", "p50_ttft_ms",
               "p95_ttft_ms", "p99_ttft_ms", "p50_tpot_ms", "p95_tpot_ms",
               "p99_tpot_ms", "p50_e2el_ms", "p95_e2el_ms", "p99_e2el_ms")
LOADS = ("E1", "E2", "E3", "E4")
PAIRS_PER_LOAD = 3
L3_SCENARIOS = ("S1", "S2", "S3", "S4", "S5", "S6", "S7-D", "S8-M")

METRIC_SEMANTICS = (
    "L4 per-load main metric = median of the 3 signed per-pair improvement "
    "percentages (direction applied first: higher_better=(ap-a)/a*100, "
    "lower_better=(a-ap)/a*100; positive = candidate better). "
    "baseline_medians / candidate_medians are raw 3-arm medians preserved "
    "for independent recomputation and are NOT ratioed into the judged delta.")


def jload(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def finite_number(value):
    """Finite real number, booleans explicitly excluded."""
    return type(value) in (int, float) and value == value \
        and abs(value) != float("inf")


def finite_positive(value):
    return finite_number(value) and value > 0


def direction_of(metric, policy):
    return "higher_better" if metric in policy.higher_better_metrics \
        else "lower_better"


def signed_improvement(metric, baseline, candidate, policy):
    """Signed improvement %: + means candidate better, - means worse."""
    if direction_of(metric, policy) == "higher_better":
        return (candidate - baseline) / baseline * 100.0
    return (baseline - candidate) / baseline * 100.0


def _pair_key(value):
    """Normalize pair numbers recorded as int or numeric string."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def validate_l4_pairs(arm_records, manifest, *, loads=LOADS,
                      pairs_per_load=PAIRS_PER_LOAD, metrics=E2E_METRICS,
                      policy=None):
    """Validate exact 3-pair (a, ap) coverage per load and build L4 loads.

    Returns a dict with:
      valid, loads, checks, failures, arm_count, failed_arms,
      source_sha256 ({"a": ..., "ap": ...}), metric_semantics
    """
    failures = []
    expected_arm_count = len(loads) * pairs_per_load * 2
    checks = {
        "arm_count_exact": len(arm_records) == expected_arm_count,
        "unique_load_pair_variant": True,
        "unique_arm_id": True,
        "load_known": True,
        "pair_range": True,
        "variant_known": True,
        "all_pairs_present_per_load": True,
        "arms_executed_and_identity_ok": True,
        "source_sha256_match": True,
        "workload_sha256_consistent": True,
        "raw_metrics_complete_finite": True,
    }
    if not checks["arm_count_exact"]:
        failures.append("L4 arm count %d != expected %d (%d loads x %d "
                        "pairs x 2 variants)" % (
                            len(arm_records), expected_arm_count,
                            len(loads), pairs_per_load))
    by_key = {}
    arm_ids = set()
    failed_arms = []
    base_sha = manifest.base_source_sha256 or manifest.source_sha256
    cand_sha = manifest.resulting_source_sha256 or manifest.source_sha256
    identity = manifest.identity_sha256()
    expected_sha = {"a": base_sha, "ap": cand_sha}

    for rec in arm_records:
        if not isinstance(rec, dict):
            checks["unique_load_pair_variant"] = False
            failures.append("L4 non-dict arm record")
            continue
        arm_id = rec.get("arm_id")
        if arm_id in arm_ids:
            checks["unique_arm_id"] = False
            failures.append("L4 duplicate arm_id %s" % arm_id)
        arm_ids.add(arm_id)
        key = (rec.get("load"), _pair_key(rec.get("pair")),
               rec.get("variant"))
        if key in by_key:
            checks["unique_load_pair_variant"] = False
            failures.append("L4 duplicate (load, pair, variant) %s (%s)"
                            % (key, arm_id))
        by_key[key] = rec
        if key[0] not in loads:
            checks["load_known"] = False
            failures.append("L4 unknown load %s (%s)" % (key[0], arm_id))
        if key[1] is None or not (1 <= key[1] <= pairs_per_load):
            checks["pair_range"] = False
            failures.append("L4 invalid pair %s (%s)" % (rec.get("pair"),
                                                         arm_id))
        if _pair_key(rec.get("pair_id")) != key[1]:
            checks["pair_range"] = False
            failures.append("L4 pair/pair_id mismatch %s (%s)" % (
                arm_id, rec.get("pair_id")))
        if key[2] not in ("a", "ap"):
            checks["variant_known"] = False
            failures.append("L4 unknown variant %s (%s)" % (key[2], arm_id))
        if rec.get("returncode") != 0 or rec.get("identity_ok") is not True:
            checks["arms_executed_and_identity_ok"] = False
            failed_arms.append({"arm_id": arm_id,
                                "returncode": rec.get("returncode"),
                                "identity_ok": rec.get("identity_ok")})
            failures.append("L4 failed arm %s (rc=%s identity_ok=%s)" % (
                arm_id, rec.get("returncode"), rec.get("identity_ok")))
        # Source identity: expected scheduler SHA, loaded scheduler SHA(s),
        # loaded extra modules and candidate manifest must all agree.
        want_sha = expected_sha.get(key[2])
        manifest_dict = rec.get("candidate_manifest") or {}
        got_expected = rec.get("expected_scheduler_sha256")
        loaded_sched = rec.get("loaded_scheduler_sha256s")
        extra_expected = rec.get("expected_extra_module_sha256s") or {}
        extra_loaded = rec.get("loaded_extra_module_sha256s") or {}
        cm_sha = (manifest_dict.get("resulting_source_sha256")
                  if key[2] == "ap" else manifest_dict.get("source_sha256"))
        source_ok = bool(
            want_sha and got_expected == want_sha
            and isinstance(loaded_sched, list) and len(loaded_sched) == 1
            and loaded_sched[0] == want_sha
            and cm_sha == want_sha
            and isinstance(extra_expected, dict)
            and isinstance(extra_loaded, dict)
            and set(extra_expected.values()) == set(extra_loaded.values()))
        if key[2] == "ap" and rec.get("candidate_identity_sha256") != identity:
            source_ok = False
        if key[2] == "a" and manifest_dict.get("candidate_type") != "baseline":
            source_ok = False
        if not source_ok:
            checks["source_sha256_match"] = False
            failures.append("L4 source identity mismatch on %s "
                            "(want=%s expected=%s loaded=%s manifest=%s)"
                            % (arm_id, want_sha, got_expected,
                               loaded_sched, cm_sha))
        medians = rec.get("medians")
        if not isinstance(medians, dict) or not all(
                finite_positive(medians.get(m)) for m in metrics):
            checks["raw_metrics_complete_finite"] = False
            failures.append("L4 raw metrics incomplete/non-finite/non-bool "
                            "on %s" % arm_id)

    expected_pairs = set(range(1, pairs_per_load + 1))
    for load in loads:
        a_pairs = {k[1] for k in by_key if k[0] == load and k[2] == "a"}
        ap_pairs = {k[1] for k in by_key if k[0] == load and k[2] == "ap"}
        if a_pairs != expected_pairs or ap_pairs != expected_pairs:
            checks["all_pairs_present_per_load"] = False
            failures.append("L4 load %s pair coverage incomplete: a=%s "
                            "ap=%s expected=%s" % (
                                load, sorted(x for x in a_pairs if x),
                                sorted(x for x in ap_pairs if x),
                                sorted(expected_pairs)))
        wl = {by_key[k].get("workload_sha256") for k in by_key
              if k[0] == load}
        if len(wl) != 1 or not isinstance(next(iter(wl)), str) \
                or not next(iter(wl)):
            checks["workload_sha256_consistent"] = False
            failures.append("L4 load %s workload_sha256 inconsistent: %s"
                            % (load, sorted(str(x) for x in wl)))

    # Build the unified per-pair median payload only when every structural
    # check passed; an invalid run carries an explicit failure record and
    # must never be consumed as a valid L4 judgment.
    loads_payload = {}
    if all(checks.values()) and policy is not None:
        for load in loads:
            a_by_pair = {k[1]: by_key[k] for k in by_key
                         if k[0] == load and k[2] == "a"}
            ap_by_pair = {k[1]: by_key[k] for k in by_key
                          if k[0] == load and k[2] == "ap"}
            pair_improvements = {m: [] for m in metrics}
            for pair_num in sorted(expected_pairs):
                a_med = a_by_pair[pair_num]["medians"]
                ap_med = ap_by_pair[pair_num]["medians"]
                for metric in metrics:
                    pair_improvements[metric].append(round(
                        signed_improvement(metric, a_med[metric],
                                           ap_med[metric], policy), 6))
            improvement_pct = {m: round(statistics.median(values), 6)
                               for m, values in pair_improvements.items()}
            baseline_medians = {m: round(statistics.median(
                [a_by_pair[p]["medians"][m] for p in sorted(expected_pairs)]),
                6) for m in metrics}
            candidate_medians = {m: round(statistics.median(
                [ap_by_pair[p]["medians"][m] for p in sorted(expected_pairs)]),
                6) for m in metrics}
            wl = a_by_pair[1]["workload_sha256"]
            loads_payload[load] = {
                "baseline": baseline_medians,
                "candidate": candidate_medians,
                "baseline_medians": baseline_medians,
                "candidate_medians": candidate_medians,
                "pair_improvements": pair_improvements,
                "improvement_pct": improvement_pct,
                "independent_pairs": pairs_per_load,
                "baseline_workload_sha256": wl,
                "candidate_workload_sha256": wl,
                "pairs": pairs_per_load,
                "metric_semantics": METRIC_SEMANTICS,
            }
    return {
        "valid": all(checks.values()),
        "loads": loads_payload,
        "checks": checks,
        "failures": failures,
        "arm_count": len(arm_records),
        "failed_arms": failed_arms,
        "source_sha256": expected_sha,
        "metric_semantics": METRIC_SEMANTICS,
    }


def validate_l3_metadata(campaign_dir, *, expected_scenarios=L3_SCENARIOS,
                         expected_samples=500, expected_warmup=50,
                         expected_gc_policy="off_timed",
                         expected_preset="formal",
                         expected_cpu_affinity=8,
                         expected_workload_table_sha256=None,
                         expected_golden_manifest_sha256=None):
    """Validate L3 formal run from campaign manifest + batch summaries ONLY.

    Never parses shell scripts. `preset` and `cpu_affinity` must come from
    the actual campaign config/manifest or batch summary `config`; if they
    are absent the L3 record is explicitly invalid.
    """
    campaign_dir = Path(campaign_dir)
    manifest_path = None
    for name in ("config.json", "manifest.json"):
        candidate = campaign_dir / name
        if candidate.is_file():
            manifest_path = candidate
            break
    manifest = jload(manifest_path, {}) if manifest_path else {}
    batch_summaries = sorted((campaign_dir / "batches").glob(
        "batch-*/summary-*.json"))
    summaries = [(p, jload(p, {})) for p in batch_summaries]
    missing_fields = []
    checks = {}

    # Metadata identity: prefer campaign manifest; fall back to batch config.
    first_config = (summaries[0][1].get("config") or {}) if summaries else {}

    def _meta(field, expected):
        values = set()
        if field in manifest:
            values.add(manifest[field])
        for _p, summary in summaries:
            cfg = summary.get("config") or {}
            if field in cfg:
                values.add(cfg[field])
        if field in first_config:
            values.add(first_config[field])
        if not values:
            missing_fields.append(field)
            checks["meta_%s" % field] = False
            return None
        ok = len(values) == 1 and next(iter(values)) == expected
        checks["meta_%s" % field] = ok
        return next(iter(values)) if len(values) == 1 else sorted(values)

    preset = _meta("preset", expected_preset)
    cpu_affinity = _meta("cpu_affinity", expected_cpu_affinity)
    checks["meta_gc_policy"] = bool(summaries) and all(
        (s.get("config") or {}).get("gc_policy") == expected_gc_policy
        for _p, s in summaries)
    checks["meta_samples"] = bool(summaries) and all(
        (s.get("config") or {}).get("samples") == expected_samples
        for _p, s in summaries)
    checks["meta_warmup"] = bool(summaries) and all(
        (s.get("config") or {}).get("warmup") == expected_warmup
        for _p, s in summaries)
    checks["meta_scenarios"] = bool(summaries) and all(
        set(expected_scenarios).issubset(
            set((s.get("config") or {}).get("scenarios") or []))
        for _p, s in summaries)
    if expected_workload_table_sha256 is not None:
        checks["meta_workload_table_sha256"] = bool(summaries) and all(
            s.get("workload_table_sha256") == expected_workload_table_sha256
            and (s.get("config") or {}).get("workload_table_sha256")
            == expected_workload_table_sha256
            for _p, s in summaries)
    if expected_golden_manifest_sha256 is not None:
        checks["meta_golden_manifest_sha256"] = bool(summaries) and all(
            (s.get("config") or {}).get("golden_manifest_sha256")
            == expected_golden_manifest_sha256
            for _p, s in summaries)
    checks["batch_config_sha256_consistent"] = bool(summaries) and (
        len({s.get("config_sha256") for _p, s in summaries}) == 1)
    if manifest.get("fingerprint") and manifest["fingerprint"].get(
            "config_sha256"):
        checks["batch_config_sha256_matches_manifest"] = all(
            s.get("config_sha256")
            == manifest["fingerprint"]["config_sha256"]
            for _p, s in summaries)

    # Golden validity from every batch's results + correctness record.
    golden_valid = bool(summaries)
    golden_failures = []
    for path, summary in summaries:
        results = summary.get("results") or {}
        cor = summary.get("correctness") or jload(
            path.parent / "correctness.json", {})
        for scenario in expected_scenarios:
            res = results.get(scenario) or {}
            stats = res.get("stats") or {}
            cor_sc = cor.get(scenario) or {}
            ok = bool(
                stats.get("valid_samples") == expected_samples
                and stats.get("invalid_samples") == 0
                and not stats.get("invalid_sample_ids")
                and not cor_sc.get("invalid_sample_ids")
                and isinstance(res.get("output_sha256"), str)
                and cor_sc.get("reference_sha256")
                == res.get("output_sha256"))
            if not ok:
                golden_valid = False
                golden_failures.append("%s/%s" % (path.parent.name, scenario))
    checks["all_batches_golden_valid"] = golden_valid
    if golden_failures:
        missing_fields.append("golden_valid:%s" % ",".join(golden_failures[:8]))
    checks["manifest_or_batch_metadata_present"] = bool(
        manifest_path or summaries)
    for field in ("preset", "cpu_affinity"):
        if field in missing_fields and field not in checks:
            checks["meta_%s" % field] = False
    valid = all(checks.values()) and not missing_fields
    return {
        "valid": valid,
        "checks": checks,
        "missing_fields": missing_fields,
        "manifest_path": str(manifest_path) if manifest_path else None,
        "batch_count": len(summaries),
        "preset": preset,
        "cpu_affinity": cpu_affinity,
        "gc_policy": first_config.get("gc_policy"),
        "samples": first_config.get("samples"),
        "warmup": first_config.get("warmup"),
        "scenarios": first_config.get("scenarios"),
        "all_batches_golden_valid": golden_valid,
    }

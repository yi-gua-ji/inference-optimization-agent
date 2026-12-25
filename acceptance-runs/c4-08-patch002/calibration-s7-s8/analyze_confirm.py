#!/usr/bin/env python3
"""F-04.5 Part 3: fingerprint, per-arm verification and confirmation statistics.

All statistics are derived from the confirmation campaign's raw per-pair
improvement rates; exploratory data are read only for side-by-side comparison
and are NEVER merged into the estimates. No D1 verdict is produced here.
"""
import argparse
import copy
import hashlib
import json
import math
import random
import statistics
import sys
from datetime import datetime
from pathlib import Path


SCENARIOS = ("S7-D", "S8-M")
KINDS = ("aa", "ab")
T_TCRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
              6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
              19: 2.093, 29: 2.045}


def r3(value):
    return round(float(value), 3)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def tree_digest(worktree):
    """Stable SHA256 over every .py file in the worktree (excluding caches)."""
    root = Path(worktree)
    files = sorted(p for p in root.rglob("*.py")
                   if "__pycache__" not in p.parts and ".venv" not in p.parts)
    entries = {str(p.relative_to(root)).replace("\\", "/"): sha256_file(p)
               for p in files}
    payload = json.dumps(entries, sort_keys=True).encode()
    return {"file_count": len(entries), "tree_sha256": hashlib.sha256(payload).hexdigest(),
            "key_files": {k: v for k, v in entries.items()
                          if k.endswith(("sched/scheduler.py", "kv_cache_manager.py",
                                        "sched/utils.py"))}}


def build_matrix(campaign_dir, base, patch, samples, warmup):
    arms = []
    for pair in range(1, 11):
        for kind in KINDS:
            scenario_order = list(SCENARIOS) if pair % 2 == 1 else list(reversed(SCENARIOS))
            sides = ("a", "ap") if pair % 2 == 1 else ("ap", "a")
            for scenario in scenario_order:
                for order, side in enumerate(sides, 1):
                    worktree = base if side == "a" else (base if kind == "aa" else patch)
                    tag = f"{kind}-p{pair:02d}-{scenario}-{side}"
                    arms.append({
                        "tag": tag, "kind": kind, "pair": f"p{pair:02d}",
                        "pair_index": pair, "scenario": scenario, "side": side,
                        "order": order, "worktree": worktree,
                        "samples": samples, "warmup": warmup,
                        "gc_policy": "off_timed", "cpu": 8, "preset": "formal",
                    })
    write_json(campaign_dir / "task_matrix.json", {
        "experiment_class": "confirmation",
        "arm_count": len(arms),
        "pairs_per_kind_per_scenario": 10,
        "balance_rule": "odd pair a->ap, even pair ap->a",
        "scenario_order_rule": "odd pair S7-D then S8-M, even pair S8-M then S7-D",
        "arms": arms,
    })
    tsv = campaign_dir / "task_matrix.tsv"
    tsv.write_text("".join(
        "\t".join([a["tag"], a["kind"], a["pair"], a["scenario"], a["side"],
                   a["worktree"], str(a["order"])]) + "\n" for a in arms),
        encoding="utf-8")
    return arms


def write_fingerprint(args):
    campaign_dir = Path(args.campaign_dir)
    root = Path(args.root)
    golden = Path(args.golden)
    sys.path.insert(0, str(root))
    from microbench import workloads
    from microbench.benchmark_scheduler import config_fingerprint

    golden_manifest = golden / "manifest.json"
    golden_sha = sha256_file(golden_manifest)
    manifest = load_json(golden_manifest)
    golden_digests = {name: rec["output_sha256"]
                      for name, rec in manifest["scenarios"].items()}
    workload_sha = workloads.fingerprint()
    runner_sha = sha256_file(root / "microbench/benchmark_scheduler.py")
    runner_config = config_fingerprint(args.samples, args.warmup, list(SCENARIOS),
                                       args.gc_policy, golden_sha)
    per_scenario_config = {
        sc: config_fingerprint(args.samples, args.warmup, [sc],
                               args.gc_policy, golden_sha)
        for sc in SCENARIOS
    }
    arms = build_matrix(campaign_dir, args.base, args.patch, args.samples, args.warmup)

    exploratory = Path(args.exploratory_dir)
    exploratory_configs = {}
    for rel in ("aa-s7d-s8m/batches/batch-pair01-a/summary-pair01-a.json",
                "ab-patch002/batches/batch-pair01-a/summary-pair01-a.json"):
        p = exploratory / rel
        if p.exists():
            s = load_json(p)
            exploratory_configs[rel] = {
                "config_sha256": s.get("config_sha256"),
                "samples": s.get("config", {}).get("samples"),
                "warmup": s.get("config", {}).get("warmup"),
                "gc_policy": s.get("config", {}).get("gc_policy"),
            }
    payload = {
        "schema_version": "1.0",
        "campaign_id": args.campaign_id,
        "experiment_class": "confirmation",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "isolated_from_exploratory": True,
        "exploratory_reference": {
            "class": "exploratory",
            "merged_into_confirmation_statistics": False,
            "files": ["aa_noise.json", "ab_summary.json"],
            "batch_dirs": ["aa-s7d-s8m", "ab-patch002"],
            "config_sha256_by_batch": exploratory_configs,
        },
        "preset": args.preset,
        "samples": args.samples,
        "warmup": args.warmup,
        "gc_policy": args.gc_policy,
        "scenarios": list(SCENARIOS),
        "cpu_affinity": args.cpu,
        "python": sys.executable,
        "environment": {
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_CACHE": "cache/test-fixtures", "PYTHONHASHSEED": "42",
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        },
        "lock": "/tmp/weekend-gpu.lock",
        "sources": {
            "baseline_a": {"path": args.base, **tree_digest(args.base)},
            "candidate_ap": {"path": args.patch, **tree_digest(args.patch)},
        },
        "golden": {"path": str(golden), "manifest_sha256": golden_sha,
                   "scenario_output_sha256": golden_digests},
        "runner_config": runner_config,
        "per_scenario_config_sha256": {
            sc: d["config_sha256"] for sc, d in per_scenario_config.items()},
        "workload_table_sha256": workload_sha,
        "runner_sha256": runner_sha,
        "arm_count": len(arms),
        "task_matrix": arms,
    }
    payload["campaign_fingerprint_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    write_json(campaign_dir / "config_fingerprint.json", payload)
    print(json.dumps({
        "campaign_id": args.campaign_id,
        "campaign_fingerprint_sha256": payload["campaign_fingerprint_sha256"],
        "runner_config_sha256": runner_config["config_sha256"],
        "arm_count": len(arms),
    }, sort_keys=True))


def verify_arm(args):
    cfg = load_json(args.config)
    tag = args.tag
    batch_dir = Path(args.batch_dir)
    errors = []
    warnings = []
    expected = next((a for a in cfg["task_matrix"] if a["tag"] == tag), None)
    if expected is None:
        errors.append(f"tag {tag} not in campaign task matrix")
        expected = {}
    scenario = expected.get("scenario")
    samples = expected.get("samples", cfg["samples"])
    sys.path.insert(0, str(Path(args.root).resolve()))
    from microbench.benchmark_scheduler import config_fingerprint
    expected_runner_cfg = config_fingerprint(
        samples, expected.get("warmup", cfg["warmup"]), [scenario],
        expected.get("gc_policy", cfg["gc_policy"]), cfg["golden"]["manifest_sha256"])
    run_cfg = expected_runner_cfg["config"]
    manifest = load_json(Path(args.golden) / "manifest.json")
    golden_digest = manifest["scenarios"][scenario]["output_sha256"] if scenario in manifest["scenarios"] else None

    summary_path = batch_dir / f"summary-{tag}.json"
    for name in ("samples.jsonl", "correctness.json", summary_path.name):
        if not (batch_dir / name).is_file():
            errors.append(f"missing {name}")
    if not errors:
        summary = load_json(summary_path)
        correctness = load_json(batch_dir / "correctness.json")
        if summary.get("batch_id") != tag:
            errors.append(f"batch_id mismatch: {summary.get('batch_id')}")
        if summary.get("config_sha256") != expected_runner_cfg["config_sha256"]:
            errors.append("runner config_sha256 mismatch")
        if summary.get("config") != run_cfg:
            errors.append("runner config dict mismatch")
        if summary.get("golden_manifest_sha256") not in (None, cfg["golden"]["manifest_sha256"]):
            errors.append("golden manifest sha256 mismatch")
        if summary.get("workload_table_sha256") != cfg["workload_table_sha256"]:
            errors.append("workload table sha256 mismatch")
        if run_cfg.get("runner_sha256") != cfg["runner_sha256"]:
            errors.append("runner sha256 mismatch")
        if sorted(summary.get("results", {})) != [scenario]:
            errors.append(f"scenario set mismatch: {sorted(summary.get('results', {}))}")
        stats = summary.get("results", {}).get(scenario, {}).get("stats", {})
        if stats.get("valid_samples") != samples:
            errors.append(f"valid_samples {stats.get('valid_samples')} != {samples}")
        if stats.get("invalid_samples") != 0:
            errors.append(f"invalid_samples {stats.get('invalid_samples')} != 0")
        if stats.get("median_ns") is None:
            errors.append("median_ns is None")
        if summary["results"].get(scenario, {}).get("output_sha256") != golden_digest:
            errors.append("summary output_sha256 != golden digest")
        if sorted(correctness) != [scenario]:
            errors.append(f"correctness scenario set mismatch: {sorted(correctness)}")
        else:
            if correctness[scenario].get("reference_sha256") != golden_digest:
                errors.append("correctness reference_sha256 != golden digest")
            if correctness[scenario].get("invalid_sample_ids"):
                errors.append("correctness has invalid_sample_ids")
        lines = (batch_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines()
        if len(lines) != samples:
            errors.append(f"samples.jsonl lines {len(lines)} != {samples}")
        else:
            seen_ids = []
            for idx, line in enumerate(lines):
                rec = json.loads(line)
                seen_ids.append(rec.get("sample_id"))
                if rec.get("valid") is not True:
                    errors.append(f"sample {idx} Golden invalid")
                    break
                if rec.get("output_sha256") != golden_digest:
                    errors.append(f"sample {idx} output_sha256 != golden digest")
                    break
                if rec.get("batch_id") != tag or rec.get("scenario") != scenario:
                    errors.append(f"sample {idx} batch/scenario mismatch")
                    break
                if not isinstance(rec.get("elapsed_ns"), int) or rec["elapsed_ns"] <= 0:
                    errors.append(f"sample {idx} bad elapsed_ns")
                    break
            if seen_ids != list(range(samples)):
                errors.append("sample_id sequence mismatch")
    env_reports = {}
    for label, path in (("pre", args.env_pre), ("post", args.env_post)):
        if path and Path(path).is_file():
            env_reports[label] = load_json(path)
            aff = env_reports[label].get("cpu_affinity")
            if aff != [cfg["cpu_affinity"]]:
                warnings.append(f"{label} cpu_affinity {aff} != [{cfg['cpu_affinity']}]")
            if not env_reports[label].get("smt_sibling_status"):
                warnings.append(f"{label} missing smt_sibling_status")
        else:
            warnings.append(f"{label} env probe missing")
    if args.env_post and Path(args.env_post).is_file() and args.env_pre and Path(args.env_pre).is_file():
        pre, post = env_reports["pre"], env_reports["post"]
        if pre.get("governor") != post.get("governor"):
            warnings.append(f"governor changed {pre.get('governor')} -> {post.get('governor')}")
    record = {
        "tag": tag, "scenario": scenario, "kind": expected.get("kind"),
        "pair": expected.get("pair"), "side": expected.get("side"),
        "order": expected.get("order"), "worktree": expected.get("worktree"),
        "batch_dir": str(batch_dir), "ok": not errors,
        "errors": errors, "warnings": warnings,
        "samples": samples, "golden_digest": golden_digest,
        "env": env_reports,
        "verified_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    if not errors and not args.skip_summary_alias:
        alias = batch_dir / "summary.json"
        if not alias.exists():
            alias.write_text(summary_path.read_text(encoding="utf-8"), encoding="utf-8")
    report_dir = Path(args.campaign_dir) / "verification"
    write_json(report_dir / f"{tag}.json", record)
    if errors:
        write_json(Path(args.campaign_dir) / "failure_report.json", {
            "tag": tag, "errors": errors, "warnings": warnings,
            "scene_preserved": str(batch_dir),
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        })
        print(json.dumps({"tag": tag, "ok": False, "errors": errors}, ensure_ascii=False))
        return 1
    print(json.dumps({"tag": tag, "ok": True, "warnings": warnings}, ensure_ascii=False))
    return 0


def bootstrap_ci(values, iterations, seed):
    n = len(values)
    rng = random.Random(seed)
    meds = []
    for _ in range(iterations):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        meds.append(statistics.median(sample))
    meds.sort()
    lo = meds[max(0, math.floor(0.025 * iterations) - 1)]
    hi = meds[min(iterations - 1, math.ceil(0.975 * iterations) - 1)]
    return r3(lo), r3(hi)


def summarize(values, iterations, seed, label):
    n = len(values)
    med = statistics.median(values)
    mad = statistics.median(abs(v - med) for v in values)
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if n > 1 else 0.0
    boot_lo, boot_hi = bootstrap_ci(values, iterations, seed)
    tcrit = T_TCRIT_95.get(n - 1)
    t_lo = t_hi = None
    if tcrit is not None and sd > 0:
        half = tcrit * sd / math.sqrt(n)
        t_lo, t_hi = r3(mean - half), r3(mean + half)
    pos = sum(1 for v in values if v > 0)
    return {
        "label": label,
        "pairs": n,
        "median_pct": r3(med),
        "mad_pct": r3(mad),
        "mean_pct": r3(mean),
        "sd_pct": r3(sd),
        "min_pct": r3(min(values)),
        "max_pct": r3(max(values)),
        "max_abs_swing_pct": r3(max(abs(v) for v in values)),
        "positive_pairs": pos,
        "positive_fraction": round(pos / n, 3),
        "bootstrap_ci95_pct": [boot_lo, boot_hi],
        "bootstrap_iterations": iterations,
        "bootstrap_seed": seed,
        "t_ci95_pct": [t_lo, t_hi] if t_lo is not None else None,
        "paired_values_pct": [r3(v) for v in values],
    }


def expected_config_sha(cfg, scenario):
    """Scenario-specific runner config_sha256 (fallback to legacy runner config)."""
    return cfg.get("per_scenario_config_sha256", {}).get(
        scenario, cfg["runner_config"]["config_sha256"])


def collect_completeness(campaign_dir, cfg, matrix, summary_override=None):
    """Strict per-arm completeness, config and golden digest validation.

    `summary_override` optionally maps arm tag -> summary dict to validate in
    place of the on-disk summary; the read-only self-check uses it to prove
    tampering is rejected without modifying any raw batch/verification file.
    """
    campaign_dir = Path(campaign_dir)
    summary_override = summary_override or {}
    problems = []
    verified = {}
    for arm in matrix["arms"]:
        tag = arm["tag"]
        vpath = campaign_dir / "verification" / f"{tag}.json"
        if not vpath.is_file():
            problems.append(f"missing verification record for {tag}")
            continue
        rec = load_json(vpath)
        verified[tag] = rec
        if not rec["ok"]:
            problems.append(f"{tag}: {rec['errors']}")
        bdir = Path(rec["batch_dir"])
        for name in ("samples.jsonl", "correctness.json", "summary.json", f"summary-{tag}.json"):
            if not (bdir / name).is_file():
                problems.append(f"{tag}: missing {name}")
        marker = campaign_dir / "tasks" / f"{tag}.exit"
        if not marker.is_file() or marker.read_text(encoding="utf-8").strip() != "0":
            problems.append(f"{tag}: task marker missing or non-zero")

    samples_total = 0
    invalid_total = 0
    config_shas = set()
    golden_digests = set()
    governor_counts = {}
    affinity_counts = {}
    loadavg_start = loadavg_end = None
    smt_nonidle = []
    raw_within_arm = {}
    for tag, rec in verified.items():
        env = rec.get("env", {})
        pre = env.get("pre", {})
        post = env.get("post", {})
        if pre:
            governor_counts[pre.get("governor")] = governor_counts.get(pre.get("governor"), 0) + 1
            affinity_counts[str(pre.get("cpu_affinity"))] = affinity_counts.get(str(pre.get("cpu_affinity")), 0) + 1
            loadavg_start = loadavg_start or pre.get("loadavg_raw")
            for s in pre.get("smt_sibling_status", []):
                if not s["is_target"]:
                    smt_nonidle.append(s["last_executed_nonidle_count"])
        if post:
            loadavg_end = post.get("loadavg_raw")
        summary = summary_override.get(tag) or load_json(Path(rec["batch_dir"]) / f"summary-{tag}.json")
        scenario = rec["scenario"]
        actual_cfg_sha = summary.get("config_sha256")
        expected_cfg_sha = expected_config_sha(cfg, scenario)
        config_shas.add(actual_cfg_sha)
        if actual_cfg_sha != expected_cfg_sha:
            problems.append(f"{tag}: config_sha256 {actual_cfg_sha} != {expected_cfg_sha} for {scenario}")
        result = summary.get("results", {}).get(scenario, {})
        actual_golden = result.get("output_sha256")
        expected_golden = cfg["golden"]["scenario_output_sha256"][scenario]
        golden_digests.add(actual_golden)
        if actual_golden != expected_golden:
            problems.append(f"{tag}: golden digest {actual_golden} != {expected_golden} for {scenario}")
        stats = result["stats"]
        if stats["valid_samples"] != cfg["samples"]:
            problems.append(f"{tag}: valid_samples {stats['valid_samples']} != {cfg['samples']}")
        if stats["invalid_samples"] != 0:
            problems.append(f"{tag}: invalid_samples {stats['invalid_samples']} != 0")
        samples_total += stats["valid_samples"]
        invalid_total += stats["invalid_samples"]
        med = stats["median_ns"]
        raw_within_arm.setdefault(scenario, []).append({
            "tag": tag, "kind": rec["kind"], "median_ns": med,
            "mad_rel_pct": r3(stats["mad_ns"] / med * 100),
            "p95_minus_median_rel_pct": r3((stats["p95_ns"] - med) / med * 100),
        })
    expected_samples = len(matrix["arms"]) * cfg["samples"]
    if samples_total != expected_samples:
        problems.append(f"raw sample total {samples_total} != {expected_samples}")
    return {
        "problems": problems, "verified": verified, "samples_total": samples_total,
        "invalid_total": invalid_total, "config_shas": config_shas,
        "golden_digests": golden_digests, "governor_counts": governor_counts,
        "affinity_counts": affinity_counts, "loadavg_start": loadavg_start,
        "loadavg_end": loadavg_end, "smt_nonidle": smt_nonidle,
        "raw_within_arm": raw_within_arm, "expected_samples": expected_samples,
    }


def self_check(args):
    """Read-only regression check: real 80 arms pass, tampering is rejected."""
    campaign_dir = Path(args.campaign_dir)
    cfg = load_json(campaign_dir / "config_fingerprint.json")
    matrix = load_json(campaign_dir / "task_matrix.json")
    real = collect_completeness(campaign_dir, cfg, matrix)
    tag = next(a["tag"] for a in matrix["arms"] if a["scenario"] == "S7-D")
    rec = real["verified"][tag]
    scenario = rec["scenario"]
    summary = load_json(Path(rec["batch_dir"]) / f"summary-{tag}.json")

    golden_bad = copy.deepcopy(summary)
    golden_bad["results"][scenario]["output_sha256"] = "0" * 64
    golden_res = collect_completeness(campaign_dir, cfg, matrix, {tag: golden_bad})

    config_bad = copy.deepcopy(summary)
    config_bad["config_sha256"] = "1" * 64
    config_res = collect_completeness(campaign_dir, cfg, matrix, {tag: config_bad})

    samples_bad = copy.deepcopy(summary)
    samples_bad["results"][scenario]["stats"]["valid_samples"] -= 1
    samples_bad["results"][scenario]["stats"]["invalid_samples"] = 1
    samples_res = collect_completeness(campaign_dir, cfg, matrix, {tag: samples_bad})

    checks = {
        "real_dataset_passes": not real["problems"],
        "tampered_golden_rejected": any(f"{tag}: golden digest" in p for p in golden_res["problems"]),
        "tampered_config_sha_rejected": any(f"{tag}: config_sha256" in p for p in config_res["problems"]),
        "tampered_samples_rejected": (
            any(f"{tag}: valid_samples" in p for p in samples_res["problems"])
            and any(f"{tag}: invalid_samples" in p for p in samples_res["problems"])),
    }
    print(json.dumps({
        "ok": all(checks.values()), "checks": checks, "tag": tag,
        "real_problems": real["problems"],
        "tampered_golden_problems": golden_res["problems"],
        "tampered_config_problems": config_res["problems"],
        "tampered_samples_problems": samples_res["problems"],
    }, indent=2, sort_keys=True))
    return 0 if all(checks.values()) else 1


def analyze(args):
    campaign_dir = Path(args.campaign_dir)
    cfg = load_json(campaign_dir / "config_fingerprint.json")
    matrix = load_json(campaign_dir / "task_matrix.json")
    exploratory_dir = Path(args.exploratory_dir)

    # 1. Completeness and config consistency over all 80 arms.
    comp = collect_completeness(campaign_dir, cfg, matrix)
    problems = comp["problems"]
    verified = comp["verified"]
    samples_total = comp["samples_total"]
    invalid_total = comp["invalid_total"]
    config_shas = comp["config_shas"]
    golden_digests = comp["golden_digests"]
    governor_counts = comp["governor_counts"]
    affinity_counts = comp["affinity_counts"]
    loadavg_start = comp["loadavg_start"]
    loadavg_end = comp["loadavg_end"]
    smt_nonidle = comp["smt_nonidle"]
    raw_within_arm = comp["raw_within_arm"]
    expected_samples = comp["expected_samples"]

    # 2. Per-pair improvement rates (from medians of paired arms).
    pair_results = {kind: {s: [] for s in SCENARIOS} for kind in KINDS}
    pair_details = {kind: {s: [] for s in SCENARIOS} for kind in KINDS}
    order_balance = {kind: {s: {"a_first": 0, "ap_first": 0} for s in SCENARIOS}
                     for kind in KINDS}
    for arm in matrix["arms"]:
        if arm["side"] != "a":
            continue
        kind, pair, scenario = arm["kind"], arm["pair"], arm["scenario"]
        a_tag = f"{kind}-{pair}-{scenario}-a"
        ap_tag = f"{kind}-{pair}-{scenario}-ap"
        a_sum = load_json(Path(verified[a_tag]["batch_dir"]) / f"summary-{a_tag}.json")
        ap_sum = load_json(Path(verified[ap_tag]["batch_dir"]) / f"summary-{ap_tag}.json")
        a_med = a_sum["results"][scenario]["stats"]["median_ns"]
        ap_med = ap_sum["results"][scenario]["stats"]["median_ns"]
        imp = r3((a_med - ap_med) / a_med * 100)
        pair_results[kind][scenario].append(imp)
        pair_details[kind][scenario].append({
            "pair": pair, "a_tag": a_tag, "ap_tag": ap_tag,
            "a_order": arm["order"], "ap_order": verified[ap_tag]["order"],
            "a_median_ns": a_med, "ap_median_ns": ap_med,
            "improvement_pct": imp,
        })
        order_balance[kind][scenario]["a_first" if arm["order"] == 1 else "ap_first"] += 1

    stats = {}
    for kind in KINDS:
        stats[kind] = {}
        for idx, scenario in enumerate(SCENARIOS):
            stats[kind][scenario] = summarize(
                pair_results[kind][scenario], args.bootstrap_iterations,
                args.seed + idx + (100 if kind == "ab" else 0),
                f"{kind}:{scenario}")

    # 3. Raw sample completeness / dispersion summary.
    raw_dispersion = {}
    for scenario in SCENARIOS:
        entries = raw_within_arm.get(scenario, [])
        raw_dispersion[scenario] = {
            "arms": len(entries),
            "median_of_arm_mad_rel_pct": r3(statistics.median(e["mad_rel_pct"] for e in entries)),
            "median_of_arm_p95_spread_rel_pct": r3(statistics.median(e["p95_minus_median_rel_pct"] for e in entries)),
            "max_of_arm_mad_rel_pct": r3(max(e["mad_rel_pct"] for e in entries)),
        }

    # 4. Exploratory comparison (reference only, never merged).
    exploratory = {
        "merged_into_confirmation_statistics": False,
        "files": {},
        "comparison": {},
    }
    aa_noise_path = exploratory_dir / "aa_noise.json"
    ab_summary_path = exploratory_dir / "ab_summary.json"
    if aa_noise_path.is_file():
        exploratory["files"]["aa_noise.json"] = load_json(aa_noise_path)
    if ab_summary_path.is_file():
        exploratory["files"]["ab_summary.json"] = load_json(ab_summary_path)
    for scenario in SCENARIOS:
        comp = {}
        if aa_noise_path.is_file():
            old = load_json(aa_noise_path).get(scenario, {})
            new = stats["aa"][scenario]
            comp["aa_median_pct"] = {
                "exploratory": old.get("median_pct"),
                "confirmation": new["median_pct"],
                "delta": r3(new["median_pct"] - old["median_pct"]) if old.get("median_pct") is not None else None,
            }
            comp["aa_max_abs_swing_pct"] = {
                "exploratory": old.get("max_abs_swing_pct"),
                "confirmation": new["max_abs_swing_pct"],
            }
        if ab_summary_path.is_file():
            old = load_json(ab_summary_path).get(scenario, {}).get("aggregate", {})
            new = stats["ab"][scenario]
            comp["ab_median_pct"] = {
                "exploratory": old.get("median_pct"),
                "confirmation": new["median_pct"],
                "delta": r3(new["median_pct"] - old["median_pct"]) if old.get("median_pct") is not None else None,
            }
        exploratory["comparison"][scenario] = comp

    # 5. Data-derived noise bandwidth recommendation for policy/calibration.
    bandwidth = {}
    for scenario in SCENARIOS:
        aa = stats["aa"][scenario]
        ab = stats["ab"][scenario]
        ci_abs = max(abs(x) for x in aa["bootstrap_ci95_pct"])
        band = r3(max(aa["max_abs_swing_pct"], 3 * aa["mad_pct"], ci_abs))
        bandwidth[scenario] = {
            "noise_band_pct": band,
            "calibration_tolerance_pct": band,
            "min_gain_threshold_pct": band,
            "recommended_positive_pair_fraction": 0.8,
            "formula": "max(aa.max_abs_swing_pct, 3*aa.mad_pct, abs(aa.bootstrap_ci95_pct))",
            "basis": {
                "aa_pairs": aa["pairs"],
                "aa_median_pct": aa["median_pct"],
                "aa_mad_pct": aa["mad_pct"],
                "aa_max_abs_swing_pct": aa["max_abs_swing_pct"],
                "aa_bootstrap_ci95_pct": aa["bootstrap_ci95_pct"],
                "raw_within_arm_mad_rel_pct": raw_dispersion[scenario]["median_of_arm_mad_rel_pct"],
            },
            "ab_descriptive_only": {
                "median_pct": ab["median_pct"],
                "mad_pct": ab["mad_pct"],
                "bootstrap_ci95_pct": ab["bootstrap_ci95_pct"],
                "positive_fraction": ab["positive_fraction"],
                "max_abs_swing_pct": ab["max_abs_swing_pct"],
                "note": "descriptive statistics only; no D1 verdict is issued by this task",
            },
        }
    global_band = r3(max(v["noise_band_pct"] for v in bandwidth.values()))
    noise_doc = {
        "schema_version": "1.0",
        "campaign_id": cfg["campaign_id"],
        "campaign_fingerprint_sha256": cfg["campaign_fingerprint_sha256"],
        "experiment_class": "confirmation",
        "derived_from": "confirm_summary.json: paired A/A improvement medians (n=10 pairs per scenario)",
        "exploratory_data_merged": False,
        "policy_registration": {
            "source": "confirmation A/A",
            "preset": cfg["preset"],
            "scenarios": bandwidth,
            "global": {
                "noise_band_pct": global_band,
                "rule": "paired median improvement > scenario noise_band_pct and positive pair fraction >= 0.8",
                "note": "bandwidths are for future policy/calibration registration; this task does not modify policy/calibration.json or build a D1 verdict",
            },
        },
        "calibration_registration": {
            "tolerance_pct_by_scenario": {k: v["calibration_tolerance_pct"] for k, v in bandwidth.items()},
            "global_tolerance_pct": global_band,
            "measurement_conditions": {
                "cpu_affinity": cfg["cpu_affinity"],
                "gc_policy": cfg["gc_policy"],
                "samples": cfg["samples"],
                "warmup": cfg["warmup"],
                "preset": cfg["preset"],
            },
        },
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }

    summary = {
        "schema_version": "1.0",
        "campaign_id": cfg["campaign_id"],
        "campaign_fingerprint_sha256": cfg["campaign_fingerprint_sha256"],
        "experiment_class": "confirmation",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "completeness": {
            "expected_arms": len(matrix["arms"]),
            "verified_arms": len(verified),
            "expected_raw_samples": expected_samples,
            "actual_raw_samples": samples_total,
            "invalid_samples": invalid_total,
            "problems": problems,
            "ok": not problems,
            "runner_config_sha256s": sorted(config_shas),
            "golden_digests": sorted(golden_digests),
            "order_balance": order_balance,
            "environment": {
                "governor_counts": governor_counts,
                "cpu_affinity_counts": affinity_counts,
                "loadavg_first_arm": loadavg_start,
                "loadavg_last_arm": loadavg_end,
                "smt_sibling_nonidle_max": max(smt_nonidle) if smt_nonidle else None,
                "smt_sibling_nonidle_mean": r3(statistics.mean(smt_nonidle)) if smt_nonidle else None,
                "smt_siblings_list": cfg["cpu_affinity"] and [8, 9],
            },
        },
        "raw_sample_dispersion": raw_dispersion,
        "statistics": {"aa": stats["aa"], "ab": stats["ab"]},
        "pair_details": pair_details,
        "exploratory_reference": exploratory,
        "noise_bandwidth_recommendation": noise_doc,
        "scope_notice": "Pure CPU8 microbenchmark; no GPU run, no policy/calibration.json edit, no D1 verdict.",
    }
    write_json(campaign_dir / "confirm_summary.json", summary)
    write_json(campaign_dir / "noise_bandwidth.json", noise_doc)
    write_markdown(campaign_dir / "CONFIRM_RESULTS.md", summary)
    print(json.dumps({
        "ok": not problems, "arms": len(verified), "raw_samples": samples_total,
        "problems": problems[:5],
        "aa": {s: {"median_pct": stats["aa"][s]["median_pct"],
                   "band_pct": bandwidth[s]["noise_band_pct"]} for s in SCENARIOS},
        "ab": {s: stats["ab"][s]["median_pct"] for s in SCENARIOS},
    }, sort_keys=True))
    return 0 if not problems else 1


def write_markdown(path, summary):
    comp = summary["completeness"]
    stats = summary["statistics"]
    exp = summary["exploratory_reference"]
    lines = [
        "# F-04.5 Part 3: S7-D/S8-M Confirmation Calibration Results",
        "",
        f"- campaign_id: `{summary['campaign_id']}`",
        f"- campaign_fingerprint_sha256: `{summary['campaign_fingerprint_sha256']}`",
        f"- generated_at: {summary['generated_at']}",
        "- experiment_class: **confirmation** (independent of historical exploratory runs; NOT merged)",
        "- scope: pure CPU8 microbenchmark; no GPU, no `policy/calibration.json` edit, no D1 verdict",
        "",
        "## 1. Completeness and Configuration Consistency",
        "",
        f"- arms verified: {comp['verified_arms']}/{comp['expected_arms']}; "
        f"raw samples: {comp['actual_raw_samples']}/{comp['expected_raw_samples']}; "
        f"invalid samples: {comp['invalid_samples']}; problems: {len(comp['problems'])}",
        f"- runner config_sha256: `{', '.join(comp['runner_config_sha256s'])}`",
        f"- golden digests: `{', '.join(comp['golden_digests'])}`",
        "- AB/BA balance: " + "; ".join(
            f"{kind}/{sc} a_first={comp['order_balance'][kind][sc]['a_first']} "
            f"ap_first={comp['order_balance'][kind][sc]['ap_first']}"
            for kind in KINDS for sc in SCENARIOS),
        "- environment: " + json.dumps(comp["environment"], sort_keys=True),
        "",
        "## 2. Paired Improvement Statistics (n=10 pairs per scenario)",
        "",
        "| kind | scenario | median % | MAD % | positive % | bootstrap 95% CI % | t 95% CI % | max |swing| % |",
        "|---|---|---:|---:|---:|---|---|---:|",
    ]
    for kind in KINDS:
        for sc in SCENARIOS:
            s = stats[kind][sc]
            lines.append(
                f"| {kind} | {sc} | {s['median_pct']:+.3f} | {s['mad_pct']:.3f} | "
                f"{s['positive_fraction']*100:.1f}% ({s['positive_pairs']}/{s['pairs']}) | "
                f"[{s['bootstrap_ci95_pct'][0]:+.3f}, {s['bootstrap_ci95_pct'][1]:+.3f}] | "
                f"[{s['t_ci95_pct'][0]:+.3f}, {s['t_ci95_pct'][1]:+.3f}] | "
                f"{s['max_abs_swing_pct']:.3f} |")
    lines += [
        "",
        "Raw within-arm dispersion (median of per-arm MAD relative to median_ns): "
        + json.dumps(summary["raw_sample_dispersion"], sort_keys=True),
        "",
        "## 3. Exploratory Reference (comparison only, merged=false)",
        "",
        "| scenario | A/A exploratory median % | A/A confirmation median % | A/B exploratory median % | A/B confirmation median % |",
        "|---|---:|---:|---:|---:|",
    ]
    for sc in SCENARIOS:
        c = exp["comparison"].get(sc, {})
        aa = c.get("aa_median_pct", {})
        ab = c.get("ab_median_pct", {})
        lines.append(f"| {sc} | {aa.get('exploratory')} | {aa.get('confirmation')} | "
                     f"{ab.get('exploratory')} | {ab.get('confirmation')} |")
    lines += [
        "",
        "## 4. Noise Bandwidth Recommendation (`noise_bandwidth.json`)",
        "",
        "Formula: `max(aa.max_abs_swing_pct, 3*aa.mad_pct, abs(aa.bootstrap_ci95_pct))`; "
        "A/B numbers are descriptive only.",
        "",
        "| scenario | noise_band_pct | A/B median % | A/B bootstrap 95% CI % | A/B positive fraction |",
        "|---|---:|---:|---|---:|",
    ]
    bw = summary["noise_bandwidth_recommendation"]["policy_registration"]["scenarios"]
    for sc in SCENARIOS:
        b = bw[sc]
        ab = b["ab_descriptive_only"]
        lines.append(
            f"| {sc} | {b['noise_band_pct']:.3f} | {ab['median_pct']:+.3f} | "
            f"[{ab['bootstrap_ci95_pct'][0]:+.3f}, {ab['bootstrap_ci95_pct'][1]:+.3f}] | "
            f"{ab['positive_fraction']*100:.1f}% |")
    lines += [
        "",
        f"Global recommended noise_band_pct: "
        f"{summary['noise_bandwidth_recommendation']['policy_registration']['global']['noise_band_pct']:.3f}",
        "",
        "Full per-pair data: `confirm_summary.json`; environment probes: `env/` and per-batch `arm_env.json`.",
        "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_fp = sub.add_parser("write-fingerprint")
    p_fp.add_argument("--campaign-dir", required=True)
    p_fp.add_argument("--root", required=True)
    p_fp.add_argument("--golden", required=True)
    p_fp.add_argument("--base", required=True)
    p_fp.add_argument("--patch", required=True)
    p_fp.add_argument("--exploratory-dir", required=True)
    p_fp.add_argument("--campaign-id", required=True)
    p_fp.add_argument("--samples", type=int, default=500)
    p_fp.add_argument("--warmup", type=int, default=50)
    p_fp.add_argument("--gc-policy", default="off_timed")
    p_fp.add_argument("--cpu", type=int, default=8)
    p_fp.add_argument("--preset", default="formal")
    p_fp.set_defaults(func=write_fingerprint)
    p_v = sub.add_parser("verify-arm")
    p_v.add_argument("--campaign-dir", required=True)
    p_v.add_argument("--tag", required=True)
    p_v.add_argument("--batch-dir", required=True)
    p_v.add_argument("--config", required=True)
    p_v.add_argument("--golden", required=True)
    p_v.add_argument("--env-pre", required=True)
    p_v.add_argument("--env-post", required=True)
    p_v.add_argument("--root", default=".")
    p_v.add_argument("--skip-summary-alias", action="store_true")
    p_v.set_defaults(func=verify_arm)
    p_a = sub.add_parser("analyze")
    p_a.add_argument("--campaign-dir", required=True)
    p_a.add_argument("--exploratory-dir", required=True)
    p_a.add_argument("--bootstrap-iterations", type=int, default=10000)
    p_a.add_argument("--seed", type=int, default=42)
    p_a.set_defaults(func=analyze)
    p_sc = sub.add_parser("self-check", help="read-only tampering regression check")
    p_sc.add_argument("--campaign-dir", required=True)
    p_sc.set_defaults(func=self_check)
    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()

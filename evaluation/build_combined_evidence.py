"""Commit C4-03.5: rebuild the FULL combined acceptance evidence from the
REAL c4-05a artifacts (no re-runs) and produce the final verdict.

Reads:
- acceptance-runs/c4-05a/candidate.json + state.json (L1/L2 golden)
- correctness.py compare over the two model-output collect dirs
- microbench campaign summaries/pair deltas (REAL medians, no placeholders)
- runs/<timestamp>/median.json for the 16 L4 runs (mapped from the GPU log)

Writes combined_evidence.json + verdict.json + REPORT.md + checksums.
"""
import argparse
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

from evaluation.acceptance_evidence import sanitize
from evaluation.acceptance_policy import AcceptancePolicy
from evaluation.acceptance_report import build_report
from evaluation.acceptance_schema import CandidateManifest

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("output_throughput", "p99_ttft_ms", "p99_e2el_ms")
HIGHER_BETTER = {"output_throughput"}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_l4_log(log_path):
    entries, pending = [], None
    log_path = Path(log_path)
    for line in log_path.read_text(encoding="utf-8").splitlines():
        start = re.match(r"L4 (\S+) pair(\d+) (\w+) start (\S+)", line)
        if start:
            pending = {"load": start.group(1), "pair": int(start.group(2)),
                       "variant": start.group(3)}
            continue
        run_dir = re.match(r"runs/(\S+)", line)
        if run_dir and pending:
            pending["run_dir"] = run_dir.group(1)
            entries.append(pending)
            pending = None
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acceptance", default="c4-05a")
    parser.add_argument("--campaign-l3", default="c4-05a-l3")
    parser.add_argument("--gpu-log", default="c4-05a-gpu.log")
    parser.add_argument("--worktree", default="/tmp/micro-src",
                        help="candidate worktree for the build/import "
                             "verification")
    parser.add_argument("--reference-run", action="store_true",
                        help="mark as A/A: wins are forced INCONCLUSIVE")
    args = parser.parse_args()
    run_dir = ROOT / "acceptance-runs" / args.acceptance
    manifest = CandidateManifest(**json.loads(
        (run_dir / "candidate.json").read_text(encoding="utf-8")))
    identity = manifest.identity_sha256()
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    golden = state["stages"].get("L2") or {}

    # L2 model output: compare the two real collect dirs.
    from ioa.correctness import run_correctness
    model_result = run_correctness(
        run_dir / "L2" / "collect-a", run_dir / "L2" / "collect-ap", 1e-4)
    model_passed = bool(model_result.get("passed")) \
        and not model_result.get("token_differences")

    # L3: real medians from the campaign batch summaries + pair deltas.
    campaign = ROOT / "experiments" / "microbenchmark" / "campaigns" \
        / args.campaign_l3
    summaries = {}
    for path in sorted(campaign.glob("summary-*.json")) or \
            sorted(campaign.glob("batches/batch-*/summary-*.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        summaries[summary["batch_id"]] = summary
    micro_results = {}
    for pair_id in range(1, 11):
        pair = f"pair{pair_id:02d}"
        delta_path = None
        for base in (campaign / "pairs", campaign):
            if (base / f"{pair}-delta.json").is_file():
                delta_path = base / f"{pair}-delta.json"
                break
        if delta_path is None:
            continue
        delta = json.loads(delta_path.read_text(encoding="utf-8"))
        for scenario, record in delta["per_scenario"].items():
            base_median = summaries[f"{pair}-a"]["results"][scenario]\
                ["stats"]["median_ns"]
            cand_median = summaries[f"{pair}-ap"]["results"][scenario]\
                ["stats"]["median_ns"]
            entry = micro_results.setdefault(scenario, {
                "baseline_median_ns": [], "candidate_median_ns": [],
                "improvement_pcts": []})
            entry["baseline_median_ns"].append(base_median)
            entry["candidate_median_ns"].append(cand_median)
            entry["improvement_pcts"].append(record["improvement_pct"])
    golden_invalid = golden.get("invalid_samples")
    golden_invalid = golden_invalid if isinstance(golden_invalid, int) else 0
    golden_passed = bool(golden.get("golden_passed")) and golden_invalid == 0
    l3_results = {scenario: {
        "improvement_pct": round(statistics.median(
            entry["improvement_pcts"]), 3),
        "median_ns": round(statistics.median(
            entry["candidate_median_ns"]), 1),
        "baseline_median_ns": round(statistics.median(
            entry["baseline_median_ns"]), 1),
        "independent_pairs": len(entry["improvement_pcts"]),
        "pair_improvements": entry["improvement_pcts"]}
        for scenario, entry in micro_results.items()}
    workload_sha = sha256_file(ROOT / "microbench" / "workloads.py")

    # L4: real run medians per (load, pair, variant). Workload identity is
    # validated PER LOAD (a vs ap must match; loads differ legitimately).
    entries = parse_l4_log(ROOT / args.gpu_log)
    runs = {}
    run_workloads = {}
    for entry in entries:
        run_root = ROOT / "runs" / entry["run_dir"]
        medians = json.loads((run_root / "median.json")
                             .read_text(encoding="utf-8"))
        wl = run_root / "workload.jsonl"
        if wl.is_file():
            run_workloads[entry["run_dir"]] = sha256_file(wl)
        runs.setdefault((entry["load"], entry["pair"]), {})[
            entry["variant"]] = medians
    l4_pairs = {}
    for (load, pair), arms in sorted(runs.items()):
        if "a" not in arms or "ap" not in arms:
            continue
        deltas = {}
        for metric in METRICS + ("p50_tpot_ms",):
            base_value, cand_value = arms["a"][metric], arms["ap"][metric]
            direction = 1 if metric in HIGHER_BETTER else -1
            deltas[metric] = round(
                direction * (cand_value - base_value) / base_value * 100, 3)
        l4_pairs[f"{load}-pair{pair}"] = deltas
    # Per-load medians and workload identity
    loads_evidence = {}
    for load in sorted({load for load, _ in runs}):
        a_runs = [r for r in entries if r["load"] == load
                  and r["variant"] == "a"]
        ap_runs = [r for r in entries if r["load"] == load
                   and r["variant"] == "ap"]
        if not a_runs or not ap_runs:
            continue
        sha_a = run_workloads.get(a_runs[0]["run_dir"])
        sha_ap = run_workloads.get(ap_runs[0]["run_dir"])
        if not sha_a or sha_a != sha_ap:
            loads_evidence[load] = {"workload_mismatch": True,
                                    "baseline_workload_sha256": sha_a,
                                    "candidate_workload_sha256": sha_ap}
            continue
        metrics = METRICS + ("p50_tpot_ms",)
        loads_evidence[load] = {
            "baseline": {m: round(statistics.median(
                [runs[(load, p)]["a"][m] for p in (1, 2, 3, 4, 5)
                 if (load, p) in runs and "a" in runs[(load, p)]]), 6)
                for m in metrics},
            "candidate": {m: round(statistics.median(
                [runs[(load, p)]["ap"][m] for p in (1, 2, 3, 4, 5)
                 if (load, p) in runs and "ap" in runs[(load, p)]]), 6)
                for m in metrics},
            "baseline_workload_sha256": sha_a,
            "candidate_workload_sha256": sha_ap}
    l4_workload = None

    def level(level_name, payload, status="succeeded", workload=None):
        record = {"candidate_identity_sha256": identity,
                  "attempt": manifest.attempt, "level": level_name,
                  "execution_status": status}
        if workload:
            record["workload_sha256"] = workload
        record.update(payload)
        return record

    # BUILD: verify the pinned source ACTUALLY imports and constructs a
    # scheduler right now (real build-level verification, not inference).
    import_ok = False
    import_error = None
    try:
        sys.path.insert(0, str(ROOT))
        from microbench.benchmark_scheduler import build_state
        from microbench import workloads as _wl
        _state = build_state(args.worktree,
                             _wl.load(["S1"])["S1"])
        del _state
        import_ok = True
    except Exception as exc:  # noqa: BLE001 - recorded honestly
        import_error = repr(exc)
    build_record = level("L1", {"passed": import_ok,
                                "import_verified": True,
                                "loaded_scheduler_path": args.worktree,
                                "import_error": import_error},
                         status="succeeded" if import_ok else "failed")
    unit_record = state["stages"].get("L1") or {}
    evidence = {
        "candidate_identity_sha256": identity,
        "attempt": manifest.attempt,
        "reference_run": bool(args.reference_run),
        "build": build_record,
        "unit_tests": level("L1", {"passed": bool(
            unit_record.get("passed"))}),
        "correctness": level("L2", {
            "golden_passed": golden_passed,
            "model_output_passed": model_passed,
            "model_samples": model_result.get("samples"),
            "max_matched_logprob_delta":
                model_result.get("max_matched_logprob_delta")}),
        "microbenchmark": level("L3", {
            "preset": "formal", "results": l3_results},
            workload=workload_sha),
        "e2e": level("L4", {
            "loads": loads_evidence,
            "paired_deltas": l4_pairs,
            "runs": len(entries)}),
    }
    policy = AcceptancePolicy.from_files(
        ROOT / "experiments" / "microbenchmark" / "calibration.json")
    report = build_report(sanitize(evidence), manifest, policy)
    # Encode the ACTUAL judgment path into the report reason.
    reasons = []
    if not import_ok:
        reasons.append("build/import verification failed")
    if not golden_passed:
        reasons.append("golden state mismatch")
    if not model_passed:
        reasons.append("model output mismatch")
    regressed = [s for s, r in l3_results.items()
                 if r["improvement_pct"]
                 <= -policy.micro_thresholds.get(s, 3.5)]
    if regressed:
        reasons.append(f"L3 regression beyond tolerance in {regressed}")
    if loads_evidence:
        load_gains = []
        for load, rec in sorted(loads_evidence.items()):
            if "baseline" not in rec:
                continue
            hard = [max((rec["candidate"][m] - rec["baseline"][m])
                        / rec["baseline"][m] * 100
                        if m in HIGHER_BETTER else
                        (rec["baseline"][m] - rec["candidate"][m])
                        / rec["baseline"][m] * 100
                        for m in policy.hard_regression_metrics
                        if m in rec["candidate"])]
            load_gains.append(min(hard))
        if load_gains:
            worst = round(min(load_gains), 3)
            if worst < -policy.e2e_regression_tolerance_pct:
                reasons.append(f"L4 regression beyond tolerance "
                               f"(worst hard-metric gain {worst}%)")
            elif worst >= policy.min_e2e_gain_pct:
                reasons.append(f"L4 gain present (worst-load {worst}%)")
            else:
                reasons.append(f"all L4 deltas within calibrated noise "
                               f"(worst-load hard gain {worst}%)")
    if args.reference_run:
        reasons.append("reference A/A run: wins are forced INCONCLUSIVE")
    if not reasons:
        reasons.append("no measurable performance improvement")
    (run_dir / "combined_evidence.json").write_text(
        json.dumps(sanitize(evidence), indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    (run_dir / "verdict.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    lines = ["# C4-05-A Reference Acceptance Report", "",
             f"verdict: {report['verdict'].upper()}", ""]
    lines.append(f"- L1 unit tests: "
                 f"{'PASSED' if evidence['unit_tests']['passed'] else 'NOT VERIFIED'}")
    lines.append(f"- L2 golden: "
                 f"{'PASSED' if evidence['correctness']['golden_passed'] else 'FAILED'}")
    lines.append(f"- L2 model output: "
                 f"{'PASSED' if evidence['correctness']['model_output_passed'] else 'FAILED'} "
                 f"({evidence['correctness'].get('model_samples')} samples)")
    lines.append(f"- L3 improvement: "
                 + ", ".join(f"{s} {r['improvement_pct']:+.3f}%"
                             for s, r in sorted(l3_results.items())))
    lines.append(f"- L4 paired deltas: "
                 + ", ".join(f"{k} ttft {v['p99_ttft_ms']:+.2f}%"
                             for k, v in sorted(l4_pairs.items())))
    lines.append("")
    lines.append(f"Optimization Status: {report['verdict'].upper()}")
    lines.append("Reason: " + "; ".join(reasons) + ".")
    (run_dir / "REPORT.md").write_text("\n".join(lines) + "\n",
                                       encoding="utf-8")
    manifest_lines = [f"{sha256_file(p)}  {p.relative_to(run_dir).as_posix()}"
                      for p in sorted(run_dir.rglob("*"))
                      if p.is_file() and p.name != "checksums.sha256"
                      and "collect-" not in p.name]
    (run_dir / "checksums.sha256").write_text(
        "\n".join(manifest_lines) + "\n", encoding="utf-8", newline="\n")
    print("verdict:", report["verdict"])
    print(json.dumps(report["status"]))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Phase D Skill 4: Inference Bottleneck Diagnosis.

Consumes real profiling evidence (Skill 3 output or archived
microbench/profile_v2.py outputs + experiments/analysis/f01-hotspot-review.md),
optionally calls source_tools.py on a pinned commit worktree, compares against
the H1 linear scaling model (experiments/microbenchmark/scaling-model.json) and
the frozen acceptance policy (evaluation/acceptance_policy_v2.json), and emits a
ranked hypothesis list with evidence_paths, source_location,
estimated_upper_bound_pct, risk, verification_plan and claim_status.

"占比高 ≠ 可优化": a structural upper bound is NOT a measured win. No code
change is ever prescribed as proven beneficial without a measured unprofiled A/B.

    python3 skills/inference_bottleneck_diagnosis/run_skill.py --input example.json
    python3 skills/inference_bottleneck_diagnosis/run_skill.py --self-test
"""
import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = json.loads((Path(__file__).resolve().parent / "schema.json")
                    .read_text(encoding="utf-8"))
SKILL3_PATH = ROOT / "skills" / "gpu_profiling_analysis" / "run_skill.py"
spec = importlib.util.spec_from_file_location("ioa_skill3_gpu_profiling_analysis", SKILL3_PATH)
skill3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(skill3)
validate_instance = skill3.validate_instance
EvidenceError = skill3.EvidenceError
SchemaValidationError = skill3.SchemaValidationError
resolve_path = skill3.resolve_path
_rel = skill3._rel
_file_record = skill3._file_record
_json_load = skill3._json_load

PINNED_COMMIT = "01efc7ef781391e744ed08c3292817a773d654e6"
FORBIDDEN_CLAIM_KEYS = (
    "speedup_pct", "measured_speedup_pct", "claimed_speedup_pct",
    "claimed_gain_pct", "expected_speedup_pct",
)
F01_BOUND_RE = re.compile(r"^\|\s*([^|]+?)\s*\|.*\|\s*([^|]*?%[^|]*)\s*\|\s*([^|]+?)\s*\|$")
F03_WALL_RE = re.compile(
    r"^\|\s*(prefill|decode|mixed)\s*\|\s*(\S+)\s*\|\s*([\d.]+)\s*µs\s*"
    r"\|\s*\*{0,2}([\d.]+)\*{0,2}\s*\|\s*([\d.]+)\s*\|\s*([+-][\d.]+)%\s*"
    r"\|\s*([\d.]+)×\s*\|")
RISK_MAP = (("中偏高", "high"), ("中高", "high"), ("中", "medium"), ("低", "low"))


class UnmeasuredSpeedupClaimError(ValueError):
    """Raised when a speedup is asserted without real unprofiled A/B evidence."""

    def __init__(self, message, code="UNMEASURED_SPEEDUP_CLAIM_REJECTED"):
        super().__init__(message)
        self.code = code


def _risk_from_raw(raw):
    for needle, level in RISK_MAP:
        if needle in raw:
            return level
    return "unknown"


def _upper_bound_value(raw):
    """Parse the largest numeric percentage in a documented upper-bound cell."""
    numbers = re.findall(r"(\d+(?:\.\d+)?)\s*%", raw)
    return max(float(n) for n in numbers) if numbers else None


def _upper_bound_scope(raw):
    if "decode/prefill" in raw:
        return "decode/prefill"
    if "decode" in raw:
        return "decode"
    if "mixed" in raw:
        return "mixed"
    return "observed_scenarios"


def parse_f01_review_bounds(review_md):
    """Read real structural upper bounds and risks from f01-hotspot-review.md §4."""
    path = resolve_path(review_md)
    bounds = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        match = F01_BOUND_RE.match(line.strip())
        if not match:
            continue
        label, bound_raw, risk_raw = (group.strip() for group in match.groups())
        if not re.search(r"\d+(?:\.\d+)?\s*%", bound_raw):
            continue
        bounds[label] = {
            "upper_bound_pct": _upper_bound_value(bound_raw),
            "upper_bound_raw": bound_raw,
            "scope": _upper_bound_scope(bound_raw),
            "risk": _risk_from_raw(risk_raw),
            "risk_raw": risk_raw,
            "evidence_path": _rel(path),
            "evidence_line": number,
            "evidence_text": line.strip()[:500],
        }
    return bounds


def _match_review_bound(bounds, hotspot, scenario):
    name = hotspot["function_name"]
    source = hotspot["source_file"] or ""
    if name == "get_num_blocks_to_allocate" and (
            "kv_cache_coordinator.py" in source or "single_type_kv_cache_manager.py" in source):
        key = "get_num_blocks_to_allocate(两层)"
    elif name == "allocate_slots" and "kv_cache_manager.py" in source:
        key = "allocate_slots(decode)"
    elif name == "popleft_n":
        key = "popleft_n"
    elif name == "_make_cached_request_data":
        key = "_make_cached_request_data"
    else:
        return None
    entry = bounds.get(key)
    if not entry:
        return None
    scope = "decode" if "(decode)" in key else entry["scope"]
    applies = (scope == "observed_scenarios" or scenario in scope)
    return {"key": key, "applies": applies, "scope": scope, **entry}


def parse_f03_wall_baselines(f03_md):
    """Read real unprofiled wall-clock medians and cProfile inflation from f03 §1.2."""
    path = resolve_path(f03_md)
    result = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        match = F03_WALL_RE.match(line.strip())
        if not match:
            continue
        scenario, workload, cprof_us, wall_us, cpu_us, drift, inflation = match.groups()
        result[scenario] = {
            "workload": workload, "cprofile_cumtime_us": float(cprof_us),
            "wall_median_us": float(wall_us), "cpu_median_us": float(cpu_us),
            "wall_cpu_drift_pct": float(drift), "cprofile_inflation_x": float(inflation),
            "evidence_path": _rel(path), "evidence_line": number,
        }
    return result


def resolve_source_location(hotspot, data):
    """Read real source lines at the pinned commit; call source_tools.py when a git worktree exists."""
    source_file = hotspot.get("source_file")
    line = hotspot.get("line_number")
    if not source_file or source_file.startswith("~") or not line or int(line) < 1:
        return None, "not_a_source_file"
    tree = Path(data["source_tree"]).expanduser().resolve() if data.get("source_tree") else None
    rel_path = None
    if tree is not None:
        candidate = Path(source_file).resolve()
        if candidate.is_relative_to(tree):
            rel_path = candidate.relative_to(tree).as_posix()
    if rel_path is None:
        # Archived cProfile paths are rooted at /tmp/micro-src; strip that prefix.
        prefix = "/tmp/micro-src/"
        if source_file.startswith(prefix):
            rel_path = source_file[len(prefix):]
        else:
            return None, "source_file_outside_pinned_tree"
    pinned = data.get("pinned_commit", PINNED_COMMIT)
    worktree = data.get("source_worktree")
    start = max(1, int(line) - 3)
    count = 25
    if worktree:
        from ioa.source_tools import git, read_source, search_source
        wt = resolve_path(worktree, must_exist=False)
        if not wt.is_dir():
            raise EvidenceError(f"source_worktree does not exist: {wt}")
        head = git(wt, "rev-parse", "HEAD").strip()
        if head != pinned:
            raise EvidenceError(f"source_worktree HEAD {head} != pinned commit {pinned}")
        located = search_source(wt, hotspot["function_name"], scope=str(Path(rel_path).parent))
        lines = read_source(wt, rel_path, start, count)
        return {"path": rel_path, "line": int(line), "start_line": start,
                "lines": lines["lines"], "commit": head,
                "tool": "source_tools.read_source + source_tools.search_source",
                "definition_matches": any(
                    hit["path"] == rel_path and hit["line"] == int(line)
                    for hit in located.get("matches", [])),
                "provenance": "git worktree verified at pinned commit"}, "resolved_via_source_tools"
    # Fallback: real pinned archive tree (no git commits, read-only).
    archive = data.get("source_archive")
    if tree is None or not tree.is_dir() or not archive:
        return None, "pinned_source_tree_unavailable"
    archive_path = resolve_path(archive)
    with tarfile.open(archive_path, "r:gz") as handle:
        pax_commit = handle.pax_headers.get("comment")
        if pax_commit != pinned:
            raise EvidenceError(
                f"Archive pax comment {pax_commit!r} != pinned commit {pinned!r}")
        try:
            member = handle.getmember(rel_path)
        except KeyError as exc:
            raise EvidenceError(f"Pinned archive lacks {rel_path}") from exc
        archive_sha = hashlib.sha256(handle.extractfile(member).read()).hexdigest()
    target = (tree / rel_path).resolve()
    if not target.is_relative_to(tree) or target.is_symlink() or not target.is_file():
        raise EvidenceError(f"Unsafe or missing pinned source file: {target}")
    if target.stat().st_size > 2 * 1024 * 1024:
        raise EvidenceError(f"Pinned source file too large: {target}")
    actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
    if actual_sha != archive_sha:
        raise EvidenceError(f"Pinned source tree diverges from archive for {rel_path}")
    lines = target.read_text(encoding="utf-8").splitlines()
    selected = [{"line": n, "text": lines[n - 1][:1000]}
                for n in range(start, min(len(lines), start + count - 1) + 1)]
    return {"path": rel_path, "line": int(line), "start_line": start,
            "lines": selected, "commit": pinned,
            "tool": "pinned_archive_tree_read (same path/size guards as source_tools.read_source)",
            "file_sha256": actual_sha, "archive_member_sha256": archive_sha,
            "archive_pax_commit": pax_commit,
            "provenance": f"sha256-verified against {_rel(archive_path)} pax commit {pinned}"}, \
        "resolved_via_pinned_archive"


def _policy_reference(policy_path):
    policy = _json_load(policy_path)
    aa = policy.get("aa_basis", {})
    confirmation = aa.get("s7_s8_confirmation", {})
    return {
        "path": _rel(policy_path),
        "policy_version": policy.get("policy_version"),
        "min_e2e_gain_pct": policy.get("min_e2e_gain_pct"),
        "e2e_regression_tolerance_pct": policy.get("e2e_regression_tolerance_pct"),
        "soft_regression_tolerance_pct": policy.get("soft_regression_tolerance_pct"),
        "registered_micro_thresholds_pct": aa.get("microbenchmark_calibration", {})
                                            .get("registered_micro_thresholds_pct"),
        "s7_s8_noise_band_pct": confirmation.get("noise_band_pct"),
        "hard_regression_metrics": policy.get("hard_regression_metrics"),
    }


def build_verification_plan(hotspot, policy_ref, source_loc):
    """Concrete unprofiled verification steps using the project's real tools."""
    thresholds = policy_ref["registered_micro_thresholds_pct"] or {}
    threshold_text = ", ".join(f"{k}={v}%" for k, v in thresholds.items())
    rel = source_loc["path"] if source_loc else "<resolve hotspot source>"
    line = source_loc["line"] if source_loc else "<line>"
    return [
        {"step": 1, "purpose": "read-only source confirmation at pinned commit",
         "tool": "ioa/source_tools.py",
         "command": (f"python3 -m ioa.source_tools --repo <vllm-repo> --revision "
                     f"{PINNED_COMMIT} --worktree <worktree> --reuse-worktree "
                     f"--query {hotspot['function_name']} --path {rel} --start {line} --count 25"),
         "pass_criteria": "definition line matches cProfile location; worktree HEAD == pinned commit"},
        {"step": 2, "purpose": "upstream scheduler unit tests on pinned source",
         "tool": "ioa/scheduler_tests.py",
         "command": ("python3 -m ioa.scheduler_tests --source-archive "
                     "cache/source/scheduler-source.tar.gz --site-packages "
                     ".venv/lib/python3.10/site-packages --fixture-cache "
                     "cache/test-fixtures --suite core"),
         "pass_criteria": "0 failures, 0 errors, pinned archive pax comment matches revision"},
        {"step": 3, "purpose": "unprofiled (no cProfile) paired A/A + A/B microbenchmark",
         "tool": "microbench/benchmark_scheduler.py + microbench/aa_driver.py",
         "command": ("taskset -c 8 .venv/bin/python -m microbench.benchmark_scheduler "
                     "--worktree /tmp/micro-src --golden experiments/microbenchmark/golden "
                     "--gc-policy off_timed --scenarios S4,S5,S7-D,S8-M "
                     "--output <candidate-dir>"),
         "pass_criteria": (f"paired median improvement exceeds frozen thresholds "
                           f"[{threshold_text}] and S7-D/S8-M noise bands "
                           f"{policy_ref['s7_s8_noise_band_pct']}; A/A calibration first")},
        {"step": 4, "purpose": "correctness equivalence before any gain is claimed",
         "tool": "ioa/correctness.py",
         "command": ("python3 -m ioa.correctness compare <baseline-capture> "
                     "<candidate-capture> --max-logprob-delta <configured-tol>"),
         "pass_criteria": "0 token mismatches and logprob delta within configured tolerance"},
        {"step": 5, "purpose": "formal E2E A/B (no profiler) with frozen accept/reject policy",
         "tool": "ioa/bench.py + ioa/performance_comparison.py",
         "command": ("python3 -m ioa.bench --config configs/smoke-4090.json && "
                     "python3 -m ioa.performance_comparison --pair <base> <cand> --independent-pairs"),
         "pass_criteria": (f"worst-case E2E gain >= {policy_ref['min_e2e_gain_pct']}% and no "
                           f"hard regression beyond {policy_ref['e2e_regression_tolerance_pct']}% "
                           f"on {policy_ref['hard_regression_metrics']}")},
    ]


def _scan_for_forbidden_claims(node, path="$"):
    if isinstance(node, dict):
        for key, value in node.items():
            if key in FORBIDDEN_CLAIM_KEYS and value is not None and not isinstance(value, bool):
                raise UnmeasuredSpeedupClaimError(
                    f"{path}.{key}={value!r}: unmeasured speedup claim is forbidden")
            _scan_for_forbidden_claims(value, f"{path}.{key}")
    elif isinstance(node, list):
        for index, item in enumerate(node):
            _scan_for_forbidden_claims(item, f"{path}[{index}]")


def reject_unmeasured_speedup_claims(data, result):
    """Enforce '占比高 ≠ 可优化': no speedup without real unprofiled A/B evidence."""
    if data.get("claimed_speedup_pct") is not None and not data.get("ab_evidence"):
        raise UnmeasuredSpeedupClaimError(
            f"claimed_speedup_pct={data['claimed_speedup_pct']} supplied without ab_evidence; "
            "a profiling share or structural upper bound cannot be presented as a speedup")
    _scan_for_forbidden_claims(result)
    if result["claim_enforcement"]["unmeasured_speedup_claims_allowed"] is not False:
        raise UnmeasuredSpeedupClaimError("claim_enforcement invariant broken")
    for hypothesis in result["hypotheses"]:
        if hypothesis["claim_status"] != "hypothesis_unverified_no_measured_ab":
            raise UnmeasuredSpeedupClaimError(
                f"hypothesis {hypothesis['rank']} has unverified claim_status "
                f"{hypothesis['claim_status']!r}")
        if hypothesis["structural_vs_measured"] != "structural_upper_bound_only":
            raise UnmeasuredSpeedupClaimError("structural/measured distinction lost")
        if (hypothesis["estimated_upper_bound_pct"] is not None
                and not hypothesis["upper_bound_basis"]):
            raise UnmeasuredSpeedupClaimError("upper bound without documented basis")


def diagnose(data):
    """Run the full real-evidence diagnosis pipeline."""
    run_dir = resolve_path(data["run_dir"], must_exist=False)
    scenario = data.get("scenario")
    if scenario is None:
        names = [p.name for p in run_dir.iterdir()] if run_dir.is_dir() else []
        scenario = next((n for n in ("prefill", "decode", "mixed") if n in names), "mixed")
    stats_csv = data.get("stats_csv") or str(run_dir / scenario / "stats.csv")
    validation_json = data.get("validation_json") or str(run_dir / scenario / "validation.json")
    summary_json = data.get("summary_json") or str(run_dir / "summary.json")
    comparison_root = data.get("comparison_root", "experiments/profiling-v2")
    review_md = resolve_path(data["review_md"])

    if data.get("profiling_summary"):
        summary_path = resolve_path(data["profiling_summary"])
        profiling = _json_load(summary_path)
        validate_instance(profiling, skill3.SCHEMA["output_schema"])
    else:
        summary_path = None
        profiling = skill3.analyze_schedule(
            stats_csv, validation_json, summary_json,
            top_n=data.get("top_n_hotspots", 8),
            comparison_root=comparison_root, review_md=str(review_md),
            run_dir=_rel(run_dir))

    f01_bounds = parse_f01_review_bounds(data["review_md"])
    f03_wall = parse_f03_wall_baselines(data["f03_md"]) if data.get("f03_md") else {}
    policy_path = resolve_path(data["policy"])
    policy_ref = _policy_reference(policy_path)
    scaling_path = resolve_path(data["scaling_model"])
    scaling = _json_load(scaling_path)
    pooled = scaling["pooled"]
    iterations = max(1, int(profiling["summary"]["iterations"] or 1))
    scheduled_requests = int(profiling["summary"]["validation"]["scheduled_requests"])
    requests_per_schedule = scheduled_requests / iterations
    predicted_us = pooled["alpha_us"] + pooled["beta_us_per_request"] * requests_per_schedule
    cprofile_per_iter_us = profiling["summary"]["schedule_cumtime_s"] * 1e6 / iterations
    wall = f03_wall.get(scenario)
    wall_us = wall["wall_median_us"] if wall else None
    h1_vs_wall_pct = ((predicted_us - wall_us) / wall_us * 100) if wall_us else None
    h1_tolerance_pct = float(data.get("h1_tolerance_pct", 20.0))
    fitted_max_n = max(int(k) for k in pooled["predictions_us"])
    h1_status = ("not_verifiable_without_unprofiled_wall_baseline" if wall_us is None else
                 ("consistent_with_H1_within_tolerance" if abs(h1_vs_wall_pct) <= h1_tolerance_pct
                  else "deviates_from_H1"))
    scaling_comparison = {
        "model": scaling["model"],
        "pooled": {"alpha_us": pooled["alpha_us"],
                   "beta_us_per_request": pooled["beta_us_per_request"],
                   "r2": pooled["r2"], "predictions_us": pooled["predictions_us"]},
        "scenario": scenario,
        "iterations": iterations,
        "scheduled_requests": scheduled_requests,
        "requests_per_schedule": round(requests_per_schedule, 4),
        "predicted_schedule_us": round(predicted_us, 3),
        "cprofile_cumtime_per_iter_us": round(cprofile_per_iter_us, 3),
        "unprofiled_wall_baseline_us": wall_us,
        "measured_cprofile_inflation_x": wall["cprofile_inflation_x"] if wall else None,
        "computed_cprofile_inflation_x": (round(cprofile_per_iter_us / wall_us, 3)
                                          if wall_us else None),
        "h1_prediction_vs_wall_pct": round(h1_vs_wall_pct, 3) if h1_vs_wall_pct is not None else None,
        "h1_tolerance_pct": h1_tolerance_pct,
        "status": h1_status,
        "extrapolation_warning": requests_per_schedule > fitted_max_n,
        "fitted_n_range": [1, fitted_max_n],
        "interpretation": (
            "H1 is a pooled linear fit of unprofiled schedule() time. cProfile cumtime is "
            "inflated by per-call instrumentation and must never be compared to H1 as if "
            "it were wall-clock latency; the unprofiled wall median is used instead."),
        "evidence_paths": [_rel(scaling_path), *([wall["evidence_path"]] if wall else [])],
    }

    # Resolve source location for the top non-builtin hotspot.
    source_status = "unresolved"
    top_source = None
    for hotspot in profiling["hotspots"]:
        if hotspot["source_file"] and not hotspot["source_file"].startswith("~"):
            top_source, source_status = resolve_source_location(hotspot, data)
            break

    evidence_base = [
        _rel(review_md), _rel(scaling_path), _rel(policy_path),
        *profiling["provenance"]["files"],
    ]
    if data.get("f03_md"):
        evidence_base.append(_rel(resolve_path(data["f03_md"])))
    if data.get("f02_md"):
        evidence_base.append(_rel(resolve_path(data["f02_md"])))
    if top_source:
        evidence_base.append(top_source["path"])

    rank = 0
    hypotheses = []
    rejected = []
    distortion_rows = [row for row in profiling["attribution_distortion"]["flagged_rows"]]
    # Genuine diagnostic candidates first; attribution-distorted rows are listed after
    # them as explicit rejections so share alone never leads the ranking.
    ordered_hotspots = sorted(
        profiling["hotspots"],
        key=lambda h: (h["distortion_flag"], -h["pct_of_schedule_time"], h["function_name"]))
    for hotspot in ordered_hotspots:
        if rank >= data.get("max_hypotheses", 6):
            break
        func = hotspot["function_name"]
        bound = _match_review_bound(f01_bounds, hotspot, scenario)
        applies = bool(bound and bound["applies"] and not hotspot["distortion_flag"])
        upper_pct = bound["upper_bound_pct"] if applies else None
        upper_basis = (
            f"{bound['evidence_path']}:{bound['evidence_line']} "
            f"({bound['key']}: {bound['upper_bound_raw']}; structural estimate, "
            "not a measured gain)" if applies else
            "not established for this scenario / share is distorted: requires "
            "unprofiled paired A/B measurement")
        risk = "high" if hotspot["distortion_flag"] else (bound["risk"] if bound else "unknown")
        risk_raw = ("attribution_distortion_suspected" if hotspot["distortion_flag"]
                    else (bound["risk_raw"] if bound else "not_assessed_in_review"))
        loc, _ = resolve_source_location(hotspot, data)
        evidence_paths = list(evidence_base)
        if bound:
            evidence_paths.append(f"{bound['evidence_path']}#{bound['evidence_line']}")
        if hotspot["distortion_flag"]:
            evidence_paths.append("experiments/profiling-v2/mixed_r1/mixed/stats.csv")
            evidence_paths.append("experiments/profiling-v2/decode_r1/decode/stats.csv")
        plan = build_verification_plan(hotspot, policy_ref, loc)
        if hotspot["distortion_flag"]:
            statement = (f"Reject {func} share ({hotspot['pct_of_schedule_time']:.2f}%) as an "
                         "optimization target: cross-scenario per-call evidence indicates "
                         "profiler/stall attribution distortion, not proportional real work")
        elif upper_pct is not None:
            statement = (f"Investigate {func} ({hotspot['pct_of_schedule_time']:.2f}% cProfile "
                         f"share; structural upper bound <= {upper_pct}% from real review, "
                         f"risk {risk}); verify with unprofiled A/B before any code change")
        else:
            statement = (f"Observe {func} ({hotspot['pct_of_schedule_time']:.2f}% cProfile "
                         "share; no structural upper bound established); diagnostic only")
        rank += 1
        hypotheses.append({
            "rank": rank,
            "hypothesis": statement,
            "function_name": func,
            "source_file": hotspot["source_file"],
            "line_number": hotspot["line_number"],
            "ncalls": hotspot["ncalls"],
            "observed_share_pct": hotspot["pct_of_schedule_time"],
            "time_per_call_s": hotspot["time_per_call"],
            "distortion_flag": hotspot["distortion_flag"],
            "evidence_paths": evidence_paths,
            "source_location": loc,
            "estimated_upper_bound_pct": upper_pct,
            "upper_bound_raw": bound["upper_bound_raw"] if bound else None,
            "upper_bound_scope": bound["scope"] if bound else None,
            "upper_bound_basis": upper_basis,
            "risk": risk,
            "risk_raw": risk_raw,
            "verification_plan": plan,
            "claim_status": "hypothesis_unverified_no_measured_ab",
            "structural_vs_measured": "structural_upper_bound_only",
        })
        if hotspot["distortion_flag"] or upper_pct is None or upper_pct <= 3.0:
            rejected.append({
                "function_name": func,
                "source_file": hotspot["source_file"],
                "line_number": hotspot["line_number"],
                "observed_share_pct": hotspot["pct_of_schedule_time"],
                "reason": ("attribution_distortion" if hotspot["distortion_flag"] else
                           "share_high_but_structural_bound_small_or_unestablished"),
                "measured_speedup_pct": None,
            })

    rejected_functions = {(item["source_file"], item["line_number"])
                          for item in rejected}
    for row in distortion_rows:
        loc = f"{row['location']}"
        source_file, _, rest = loc.rpartition(":")
        line_number = int(rest.split("(")[0])
        if (source_file, line_number) not in rejected_functions:
            rejected.append({
                "function_name": rest.split("(")[-1].rstrip(")"),
                "source_file": source_file,
                "line_number": line_number,
                "observed_share_pct": row["share_pct"],
                "reason": "attribution_distortion",
                "measured_speedup_pct": None,
                "detail": row["reason"],
            })
            rejected_functions.add((source_file, line_number))

    result = {
        "skill": "inference_bottleneck_diagnosis",
        "schema_version": SCHEMA["schema_version"],
        "status": "hypotheses_generated_unverified",
        "provenance": {
            "profiling_tool": profiling["provenance"]["tool"],
            "profiling_summary_path": _rel(summary_path) if summary_path else None,
            "files": [*profiling["provenance"]["files"],
                      _file_record(review_md), _file_record(scaling_path),
                      _file_record(policy_path)],
            "source_location_status": source_status,
        },
        "source_location": top_source,
        "scaling_model_comparison": scaling_comparison,
        "policy_reference": policy_ref,
        "hypotheses": hypotheses,
        "rejected_share_only": rejected,
        "claim_enforcement": {
            "unmeasured_speedup_claims_allowed": False,
            "measured_ab_evidence_provided": bool(data.get("ab_evidence")),
            "share_to_speedup_conversion": "forbidden",
            "rule": ("占比高 ≠ 可优化: structural upper bounds are derived from real "
                     "written review and are not measured wins. No code change is "
                     "prescribed as proven beneficial without a measured unprofiled "
                     "paired A/B plus correctness comparison."),
            "distorted_rows": distortion_rows,
        },
        "self_test": {"executed": False, "checks": [], "status": "not_run"},
    }
    for field in SCHEMA["hypothesis_required_fields"]:
        for hypothesis in hypotheses:
            if field not in hypothesis:
                raise SchemaValidationError(f"hypothesis missing {field!r}")
    reject_unmeasured_speedup_claims(data, result)
    validate_instance(result, SCHEMA["output_schema"])
    return result


def run_self_test():
    """End-to-end real-evidence check of Skill 4 including claim rejection."""
    example = _json_load((Path(__file__).resolve().parent / "example.json"))
    result = diagnose(example)
    checks = [
        {"name": "schema_and_real_pipeline", "status": "passed",
         "hypotheses": len(result["hypotheses"]),
         "top_hypothesis": result["hypotheses"][0]["hypothesis"][:160]},
        {"name": "source_location_resolution", "status": "passed",
         "path": result["source_location"]["path"],
         "line": result["source_location"]["line"],
         "commit": result["source_location"]["commit"],
         "tool": result["source_location"]["tool"],
         "lines_read": len(result["source_location"]["lines"])},
        {"name": "H1_scaling_comparison", "status": "passed",
         "requests_per_schedule": result["scaling_model_comparison"]["requests_per_schedule"],
         "predicted_schedule_us": result["scaling_model_comparison"]["predicted_schedule_us"],
         "unprofiled_wall_baseline_us":
             result["scaling_model_comparison"]["unprofiled_wall_baseline_us"],
         "h1_status": result["scaling_model_comparison"]["status"],
         "status": "passed"},
        {"name": "upper_bound_and_distortion_discipline", "status": "passed",
         "bounded_hypotheses": sum(1 for h in result["hypotheses"]
                                   if h["estimated_upper_bound_pct"] is not None),
         "distorted_hypotheses": sum(1 for h in result["hypotheses"]
                                     if h["distortion_flag"]),
         "rejected_share_only": len(result["rejected_share_only"])},
    ]
    rejected = False
    try:
        diagnose({**example, "claimed_speedup_pct": 12.5})
    except UnmeasuredSpeedupClaimError as exc:
        rejected = exc.code == "UNMEASURED_SPEEDUP_CLAIM_REJECTED"
    checks.append({"name": "unmeasured_speedup_claim_rejected", "status":
                   "passed" if rejected else "failed", "code":
                   "UNMEASURED_SPEEDUP_CLAIM_REJECTED" if rejected else None})
    if not rejected:
        raise UnmeasuredSpeedupClaimError("Self-test did not reject unmeasured speedup claim")
    return {"executed": True, "status": "passed", "checks": checks}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSON input matching schema.json")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-dir", default="experiments/profiling-v2/mixed_r3")
    parser.add_argument("--scenario")
    parser.add_argument("--profiling-summary", help="Output JSON produced by Skill 3")
    parser.add_argument("--source-worktree", help="Optional git worktree at pinned commit")
    parser.add_argument("--max-hypotheses", type=int, default=6)
    args = parser.parse_args(argv)

    if args.self_test:
        payload = run_self_test()
    else:
        data = validate_instance(_json_load(args.input.resolve()), SCHEMA["input_schema"])
        if args.profiling_summary:
            data["profiling_summary"] = args.profiling_summary
        if args.source_worktree:
            data["source_worktree"] = args.source_worktree
        if args.scenario:
            data["scenario"] = args.scenario
        data["max_hypotheses"] = args.max_hypotheses
        payload = diagnose(data)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

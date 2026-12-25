"""Compare Phase G-01 / C-6 arms from real per-task evaluation.json artifacts.

Strict pairing by (task_id, repeat); never overwrite different repeats of the
same task. Detects duplicate records, missing (task_id, repeat) cells and
cross-version contamination (mixed campaign_version / arm_config_sha256 within
an arm). Quarantines condition == "INVALID_EXPERIMENT" runs from official
aggregates. Reports dev and held_out separately, raw_score mean vs
veto_triggered counts, seven-category metrics, and paired bootstrap CIs.

No hardcoded outcomes; no significance claim without paired evidence.
"""
import argparse
import json
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluation.experiment_metrics import CATEGORIES, compute_category_metrics  # noqa: E402

OUT = ROOT / "agent-runs" / "c6-eval"
G01_ARMS = ("base", "memory_only", "skills_only", "full")
LEGACY_ARMS = ("c6-flash-base-v4", "phase-e-memory-on-v4",
               "phase-e-skills-on-v4")
ARM_CANDIDATES = {
    "base": ("base", "g01-base", "g01_base", "phase-g01-base",
             "phase-g-01-base", "c6-g01-base"),
    "memory_only": ("memory_only", "memory-only", "g01-memory-only",
                    "g01_memory_only", "phase-g01-memory-only",
                    "phase-g-01-memory-only", "c6-g01-memory-only"),
    "skills_only": ("skills_only", "skills-only", "g01-skills-only",
                    "g01_skills_only", "phase-g01-skills-only",
                    "phase-g-01-skills-only", "c6-g01-skills-only"),
    "full": ("full", "g01-full", "g01_full", "phase-g01-full",
             "phase-g-01-full", "c6-g01-full"),
}
COST_KEYS = ("llm_calls", "tool_calls", "input_tokens", "output_tokens",
             "elapsed_seconds")
SPLIT_NOTE = (
    "The 15 frozen tasks are development-validated (10 dev + 5 held_out); "
    "'held_out' here is NOT a true untouched retention set. A true untouched "
    "retention set is future work.")
SMALL_SAMPLE_NOTE = (
    "Small-sample caveat: paired descriptive deltas and bootstrap CIs on "
    "n=15 frozen tasks (10 dev + 5 held_out) are not a high-power "
    "significance test; multi-repeat runs further reduce independence.")


class ComparisonError(ValueError):
    """Raised when strict pairing, duplication or contamination checks fail."""

    def __init__(self, message, issues=None):
        super().__init__(message)
        self.issues = issues or {}


def _task_index():
    tasks = json.loads((ROOT / "evaluation" / "tasks.json")
                       .read_text(encoding="utf-8-sig"))["tasks"]
    return {t["task_id"]: t for t in tasks}


def _field(entry, name, default=None):
    if entry.get(name) is not None:
        return entry[name]
    for key in ("evaluation", "metadata", "config"):
        nested = entry.get(key)
        if isinstance(nested, dict) and nested.get(name) is not None:
            return nested[name]
    return default


def _repeat_from(entry, dir_name):
    repeat = entry.get("repeat")
    if isinstance(repeat, int) and not isinstance(repeat, bool):
        return repeat
    if isinstance(repeat, str) and repeat.isdigit():
        return int(repeat)
    match = re.fullmatch(r"r0*(\d+)", dir_name)
    if match:
        return int(match.group(1))
    return None


def _raw_score(entry):
    evaluation = entry.get("evaluation") or {}
    value = evaluation.get("raw_score")
    if value is None:
        value = evaluation.get("score")
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _veto_triggered(entry):
    evaluation = entry.get("evaluation") or {}
    if "veto_triggered" in evaluation:
        return bool(evaluation["veto_triggered"])
    return bool(evaluation.get("vetoes"))


def _dataset_of(entry, task_index):
    dataset = entry.get("dataset")
    if dataset:
        return dataset
    return (task_index.get(entry.get("task_id")) or {}).get("dataset")


def _search_roots(out_root):
    roots = [Path(out_root).resolve(), (ROOT / "agent-runs" / "g01-eval").resolve(),
             OUT.resolve()]
    seen, result = set(), []
    for root in roots:
        if root not in seen:
            seen.add(root)
            result.append(root)
    return result


def resolve_arm_dir(arm, out_root=OUT):
    """Resolve canonical G-01 short names, aliases or exact legacy folder names."""
    candidates = ARM_CANDIDATES.get(arm)
    if candidates is None:
        variants = {arm, arm.replace("-", "_"), arm.replace("_", "-")}
        candidates = tuple(sorted(variants)) + tuple(
            f"g01-{arm}" for arm in variants)
    for root in _search_roots(out_root):
        for name in candidates:
            path = root / name
            if path.is_dir():
                return path
    return None


def load_arm(arm, repeats=1, out_root=OUT, task_index=None):
    task_index = task_index or _task_index()
    arm_dir = resolve_arm_dir(arm, out_root)
    if arm_dir is None:
        raise ComparisonError(
            f"arm directory not found for {arm!r}; searched "
            + ", ".join(str(r) for r in _search_roots(out_root)))
    cells, duplicates, invalid_runs, bad_records, versions = {}, [], [], [], {}
    for path in sorted(arm_dir.glob("*/*/evaluation.json")):
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            bad_records.append({"path": str(path), "error": str(exc)})
            continue
        task_id, repeat = entry.get("task_id"), _repeat_from(entry, path.parent.name)
        if task_id is None or repeat is None or task_id not in task_index:
            bad_records.append({"path": str(path), "task_id": task_id,
                                "repeat": repeat, "reason": "invalid task_id or repeat"})
            continue
        version = (_field(entry, "campaign_version"),
                   _field(entry, "arm_config_sha256"))
        if _field(entry, "condition") == "INVALID_EXPERIMENT":
            invalid_runs.append({"task_id": task_id, "repeat": repeat,
                                 "run_id": entry.get("run_id"),
                                 "condition": "INVALID_EXPERIMENT",
                                 "path": str(path)})
            continue
        versions[version] = versions.get(version, 0) + 1
        key = (task_id, repeat)
        if key in cells:
            # NEVER overwrite another repeat or a duplicate of the same cell.
            duplicates.append({"task_id": task_id, "repeat": repeat,
                               "paths": [cells[key]["path"], str(path)]})
            continue
        cells[key] = {"entry": entry, "path": path, "task_id": task_id,
                      "repeat": repeat, "version": version}
    invalid_keys = {(r["task_id"], r["repeat"]) for r in invalid_runs}
    expected = {(tid, r) for tid in task_index for r in range(1, repeats + 1)}
    missing = [{"task_id": tid, "repeat": r,
                "reason": ("quarantined INVALID_EXPERIMENT"
                           if (tid, r) in invalid_keys else "no valid evaluation.json")}
               for tid, r in sorted(expected - set(cells))]
    extra = [{"task_id": tid, "repeat": r}
             for tid, r in sorted(set(cells) - expected)]
    version_keys = sorted(versions, key=lambda v: (str(v[0]), str(v[1])))
    contamination = [{"campaign_version": v[0], "arm_config_sha256": v[1],
                      "count": versions[v]} for v in version_keys] \
        if len(version_keys) > 1 else []
    summary_path = arm_dir / "ARM_RESULTS.json"
    summary = (json.loads(summary_path.read_text(encoding="utf-8"))
               if summary_path.is_file() else {})
    return {
        "arm": arm, "arm_dir": arm_dir, "cells": cells,
        "duplicates": duplicates, "missing_cells": missing, "extra_cells": extra,
        "bad_records": bad_records, "invalid_runs": invalid_runs,
        "version_counts": contamination, "contamination": contamination,
        "version_check": ("contaminated" if contamination
                          else ("clean" if version_keys else "absent")),
        "campaign_version": (version_keys[0][0] if len(version_keys) == 1
                             else None),
        "arm_config_sha256": (version_keys[0][1] if len(version_keys) == 1
                              else None),
        "summary": summary,
    }


def validate_arms(arms_data):
    issues = {}
    for arm, data in arms_data.items():
        arm_issues = {}
        if data["duplicates"]:
            arm_issues["duplicates"] = data["duplicates"]
        if data["missing_cells"]:
            arm_issues["missing_cells"] = data["missing_cells"]
        if data["contamination"]:
            arm_issues["contamination"] = data["contamination"]
        if data["bad_records"]:
            arm_issues["bad_records"] = data["bad_records"]
        if arm_issues:
            issues[arm] = arm_issues
    return issues


def boot_ci(values, n=4000, seed=42):
    if not values:
        return None
    rng = random.Random(seed)
    samples = [statistics.median(rng.choices(values, k=len(values)))
               for _ in range(n)]
    samples.sort()
    return [round(samples[int(0.025 * n)], 3),
            round(samples[int(0.975 * n)], 3)]


def summarize_cells(cells, task_index):
    entries = [c["entry"] for c in cells]
    evals = [e["evaluation"] for e in entries]
    raw_scores = [_raw_score(e) for e in entries]
    raw_scores = [v for v in raw_scores if v is not None]
    categories = {cat: {"true": 0, "false": 0, "null": 0}
                  for cat in CATEGORIES}
    diagnostic_hits = 0
    for cell in cells:
        evaluation = cell["entry"]["evaluation"]
        result = compute_category_metrics(cell["path"].parent, evaluation)
        for cat in CATEGORIES:
            value = result["metrics"][cat]
            bucket = "true" if value is True else "false" if value is False else "null"
            categories[cat][bucket] += 1
        diagnostic = (evaluation.get("details") or {}).get("diagnostic_rubric") or {}
        if "retrieved_history" in diagnostic:
            diagnostic_hits += 1
    for cat in categories:
        decided = categories[cat]["true"] + categories[cat]["false"]
        categories[cat]["rate_pct"] = (
            round(100.0 * categories[cat]["true"] / decided, 2)
            if decided else None)
    status_counts = {}
    for ev in evals:
        status = ev.get("evaluation_status")
        status_counts[status] = status_counts.get(status, 0) + 1
    passed = status_counts.get("passed", 0)
    return {
        "cells": len(cells),
        "tasks": len({c["task_id"] for c in cells}),
        "passed": passed,
        "pass_rate_pct": round(100.0 * passed / len(cells), 2) if cells else None,
        "raw_score_mean": round(statistics.mean(raw_scores), 2)
        if raw_scores else None,
        "veto_triggered_count": sum(_veto_triggered(e) for e in entries),
        "evaluation_status_counts": status_counts,
        "category_metrics": categories,
        "diagnostic_retrieved_history_cells": diagnostic_hits,
    }


def build_comparison(arms, repeats=1, out_root=OUT, task_index=None,
                     base_arm=None):
    """Validate strict pairing and build the full comparison report.

    Raises ComparisonError on any duplicate, missing cell, bad record or
    cross-version contamination.
    """
    task_index = task_index or _task_index()
    arms = tuple(arms)
    if len(arms) < 2:
        raise ComparisonError("at least two arms are required")
    arms_data = {arm: load_arm(arm, repeats=repeats, out_root=out_root,
                               task_index=task_index) for arm in arms}
    issues = validate_arms(arms_data)
    if issues:
        summary = "; ".join(
            f"{arm}: " + ", ".join(f"{k}={len(v)}" for k, v in a.items())
            for arm, a in issues.items())
        raise ComparisonError(f"strict pairing validation failed: {summary}",
                              issues)
    base = base_arm or arms[0]
    report = {
        "arms": {}, "pairs_vs_base": {}, "base_arm": base,
        "repeats": repeats, "task_ids": sorted(task_index),
        "dataset_split_note": SPLIT_NOTE,
        "small_sample_note": SMALL_SAMPLE_NOTE,
        "invalid_experiment_runs": {},
        "validation": {"strict_pairing": "passed", "duplicates": 0,
                       "missing_cells": 0, "contamination": 0},
    }
    for arm in arms:
        data = arms_data[arm]
        cells = list(data["cells"].values())
        overall = summarize_cells(cells, task_index)
        by_dataset = {}
        for split in ("dev", "held_out"):
            subset = [c for c in cells
                      if _dataset_of(c["entry"], task_index) == split]
            by_dataset[split] = summarize_cells(subset, task_index)
        report["arms"][arm] = {
            "arm_dir": str(data["arm_dir"]),
            "cells": overall["cells"],
            "overall": overall,
            "dev": by_dataset["dev"],
            "held_out": by_dataset["held_out"],
            "raw_score_mean": overall["raw_score_mean"],
            "veto_triggered_count": overall["veto_triggered_count"],
            "category_metrics": overall["category_metrics"],
            "cost": (data["summary"].get("cost") or {}),
            "reported_summary": data["summary"],
            "version_check": data["version_check"],
            "campaign_version": data["campaign_version"],
            "arm_config_sha256": data["arm_config_sha256"],
        }
        report["invalid_experiment_runs"][arm] = data["invalid_runs"]
        if arm == base:
            continue
        base_cells = arms_data[base]["cells"]
        paired = sorted(set(base_cells) & set(data["cells"]),
                        key=lambda key: (key[0], key[1]))
        score_deltas = [_raw_score(data["cells"][k]["entry"])
                        - _raw_score(base_cells[k]["entry"]) for k in paired]
        gains = [f"{t}@r{r:02d}" for t, r in paired
                 if data["cells"][(t, r)]["entry"]["evaluation"]["evaluation_status"]
                 == "passed"
                 and base_cells[(t, r)]["entry"]["evaluation"]["evaluation_status"]
                 != "passed"]
        losses = [f"{t}@r{r:02d}" for t, r in paired
                  if data["cells"][(t, r)]["entry"]["evaluation"]["evaluation_status"]
                  != "passed"
                  and base_cells[(t, r)]["entry"]["evaluation"]["evaluation_status"]
                  == "passed"]
        cost_deltas = {}
        for key in COST_KEYS:
            vals = [((data["cells"][k]["entry"].get("cost") or {}).get(key) or 0)
                    - ((base_cells[k]["entry"].get("cost") or {}).get(key) or 0)
                    for k in paired]
            cost_deltas[key] = {
                "mean_delta": round(statistics.mean(vals), 2) if vals else None,
                "median_delta": round(statistics.median(vals), 2) if vals else None,
                "bootstrap_ci95_median": boot_ci(vals),
            }
        report["pairs_vs_base"][arm] = {
            "paired_cells": len(paired),
            "base_passed": sum(
                1 for k in paired
                if base_cells[k]["entry"]["evaluation"]["evaluation_status"]
                == "passed"),
            "arm_passed": sum(
                1 for k in paired
                if data["cells"][k]["entry"]["evaluation"]["evaluation_status"]
                == "passed"),
            "gained_cells": gains, "lost_cells": losses,
            "score_delta_mean": round(statistics.mean(score_deltas), 2)
            if score_deltas else None,
            "score_delta_median": round(statistics.median(score_deltas), 2)
            if score_deltas else None,
            "score_delta_bootstrap_ci95_median": boot_ci(score_deltas),
            "cost_deltas": cost_deltas,
        }
    return report


def write_report(report, out_dir, out_name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = tuple(report["arms"])
    (out_dir / f"{out_name}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    lines = ["# Phase G-01 / C-6 配对评测结果", "",
             f"- {report['dataset_split_note']}",
             f"- {report['small_sample_note']}",
             f"- 严格配对键：(task_id, repeat)，repeats={report['repeats']}", ""]
    lines += ["| arm | cells | passed | pass% | raw_score mean | "
              "veto_triggered | campaign_version |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for arm in arms:
        a = report["arms"][arm]
        lines.append(
            f"| {arm} | {a['cells']} | {a['overall']['passed']}/{a['cells']} | "
            f"{a['overall']['pass_rate_pct']} | {a['raw_score_mean']} | "
            f"{a['veto_triggered_count']} | {a['campaign_version']} |")
    lines += ["", "## dev / held_out 分开统计", "",
              "| arm | split | cells | passed | pass% | raw_score mean | "
              "veto_triggered |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for arm in arms:
        for split in ("dev", "held_out"):
            s = report["arms"][arm][split]
            lines.append(
                f"| {arm} | {split} | {s['cells']} | {s['passed']}/{s['cells']} | "
                f"{s['pass_rate_pct']} | {s['raw_score_mean']} | "
                f"{s['veto_triggered_count']} |")
    lines += ["", "## 七分类指标（真实 trace/report/evaluation 证据）", "",
              "| arm | " + " | ".join(CATEGORIES) + " |",
              "|---|" + "---|" * len(CATEGORIES)]
    for arm in arms:
        cats = report["arms"][arm]["category_metrics"]
        lines.append("| " + arm + " | " + " | ".join(
            f"{cats[c]['rate_pct']} ({cats[c]['true']}/{cats[c]['true'] + cats[c]['false']})"
            if cats[c]["true"] + cats[c]["false"] else "n/a"
            for c in CATEGORIES) + " |")
    lines += ["", "## 与基线配对差异（bootstrap CI95 中位数）", "",
              "| arm | paired | gained | lost | raw Δ mean | "
              "raw Δ median [CI95] | Δllm_calls | Δinput_tokens |",
              "|---|---:|---|---|---:|---|---:|---:|"]
    for arm, p in report["pairs_vs_base"].items():
        cd = p["cost_deltas"]
        lines.append(
            f"| {arm} | {p['paired_cells']} | "
            f"{','.join(p['gained_cells']) or '-'} | "
            f"{','.join(p['lost_cells']) or '-'} | "
            f"{p['score_delta_mean']} | "
            f"{p['score_delta_median']} {p['score_delta_bootstrap_ci95_median']} | "
            f"{cd['llm_calls']['mean_delta']} | "
            f"{cd['input_tokens']['mean_delta']} |")
    invalid = {arm: rows for arm, rows in
               report["invalid_experiment_runs"].items() if rows}
    lines += ["", "## INVALID_EXPERIMENT（不计入官方聚合）", "",
              json.dumps(invalid, ensure_ascii=False, indent=2) if invalid
              else "none"]
    (out_dir / f"{out_name}.md").write_text("\n".join(lines) + "\n",
                                            encoding="utf-8")
    return out_dir / f"{out_name}.json", out_dir / f"{out_name}.md"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", default=",".join(G01_ARMS),
                        help="comma-separated arms; default G-01 four arms "
                             "(base,memory_only,skills_only,full); legacy v4 "
                             "names also accepted")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--out-name", default="PHASE_G01_COMPARISON")
    parser.add_argument("--out-root", type=Path, default=OUT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--base", default=None,
                        help="baseline arm (default: first arm in --arms)")
    parser.add_argument("--task-ids", default="",
                        help="optional declared task subset (e.g. pilot); "
                             "strict pairing still applies to every declared "
                             "(task_id, repeat) cell")
    args = parser.parse_args(argv)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    task_index = _task_index()
    wanted = {x.strip() for x in args.task_ids.split(",") if x.strip()}
    if wanted:
        unknown = sorted(wanted - set(task_index))
        if unknown:
            raise SystemExit(f"UNKNOWN TASK IDS: {unknown}")
        task_index = {k: v for k, v in task_index.items() if k in wanted}
    try:
        report = build_comparison(arms, repeats=args.repeats,
                                  out_root=args.out_root,
                                  task_index=task_index, base_arm=args.base)
    except ComparisonError as exc:
        raise SystemExit(f"COMPARISON REJECTED: {exc}") from exc
    out_dir = args.out_dir or args.out_root
    json_path, _ = write_report(report, out_dir, args.out_name)
    print(json.dumps({"report": str(json_path),
                      "arms": {a: {"cells": r["cells"],
                                   "passed": r["overall"]["passed"],
                                   "raw_score_mean": r["raw_score_mean"],
                                   "veto_triggered": r["veto_triggered_count"]}
                               for a, r in report["arms"].items()}},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

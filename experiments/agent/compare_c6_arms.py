"""Compare Phase G-01 / C-6 arms from real per-task evaluation.json artifacts.

ALL official metrics are recomputed from per-run ``evaluation.json`` rows via
``experiments.agent.phase_g_stats``. ``ARM_RESULTS.json`` is a derived report
and is NEVER used as a source of official aggregates; per-repeat
``repeat_summary.json`` files are retained independently.

Strict pairing by (task_id, repeat); never overwrite different repeats of the
same task. Rejects duplicates, missing cells, extra cells, bad records,
path<->task_id/repeat/arm mismatches, cross-version contamination, and mixed
git_commit. In formal mode (``--formal`` or ``--manifest``), requires non-null
campaign_version and arm_config_sha256 and valid experiment_audit; legacy runs
are classified ``legacy version fields missing`` and excluded from formal
comparison unless ``--allow-legacy`` is passed. ``INVALID_EXPERIMENT`` runs are
quarantined into ``invalid_experiment_runs``.

No hardcoded outcomes; no significance claim without paired evidence.
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluation.experiment_metrics import CATEGORIES, compute_category_metrics  # noqa: E402
from experiments.agent import phase_g_stats as stats  # noqa: E402

OUT = stats.OUT
G01_ARMS = stats.G01_ARMS
LEGACY_ARMS = stats.LEGACY_ARMS
ARM_CANDIDATES = stats.ARM_CANDIDATES
COST_KEYS = stats.COST_FIELDS
SPLIT_NOTE = stats.SPLIT_NOTE
SMALL_SAMPLE_NOTE = stats.SMALL_SAMPLE_NOTE


class ComparisonError(stats.StatsValidationError):
    """Raised when strict pairing, path identity or version checks fail."""


_task_index = stats._task_index
_field = stats._field
_repeat_from = stats._repeat_from
_raw_score = stats._raw_score
_veto_triggered = stats._veto_triggered
_dataset_of = lambda entry, task_index: (entry.get("dataset")  # noqa: E731
                                         or (task_index.get(entry.get("task_id"))
                                             or {}).get("dataset"))
_search_roots = stats._search_roots
resolve_arm_dir = stats.resolve_arm_dir


def load_arm(arm, repeats=1, out_root=OUT, task_index=None, *, formal=False):
    """Load one arm's official per-run rows plus strict validation diagnostics."""
    data = stats.load_arm_data(arm, repeats=repeats, out_root=out_root,
                               task_index=task_index, formal=formal)
    data["cells"] = {(r["task_id"], r["repeat"]): r for r in data["rows"]}
    return data


def validate_arms(arms_data, *, formal=False, allow_legacy=False, manifest=None):
    """Strict pairing, path identity, version identity and manifest checks."""
    return stats.validate_arms(arms_data, formal=formal,
                               allow_legacy=allow_legacy, manifest=manifest)


def boot_ci(values, n=4000, seed=42):
    """Legacy flat-value median bootstrap (kept for API compatibility)."""
    if not values:
        return None
    rng = random.Random(seed)
    samples = [statistics.median(rng.choices(values, k=len(values)))
               for _ in range(n)]
    samples.sort()
    return [round(samples[int(0.025 * n)], 3),
            round(samples[int(0.975 * n)], 3)]


def category_metrics_for_rows(rows):
    """Seven-category metrics derived from real trace/report/evaluation."""
    categories = {cat: {"true": 0, "false": 0, "null": 0}
                  for cat in CATEGORIES}
    diagnostic_hits = 0
    for row in rows:
        evaluation = row["evaluation"]
        result = compute_category_metrics(Path(row["path"]).parent, evaluation)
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
    return categories, diagnostic_hits


def summarize_cells(cells, task_index=None):
    """Official summary for a set of cells/rows, recomputed from raw rows."""
    rows = []
    for cell in cells:
        if isinstance(cell, dict) and "cost" in cell and "task_id" in cell:
            rows.append(cell)
        elif isinstance(cell, dict) and isinstance(cell.get("entry"), dict):
            rows.append(stats.make_row(
                cell["entry"], cell["path"], cell["entry"].get("arm"),
                Path(cell["path"]).parent.parent.parent, cell["task_id"],
                cell["repeat"], task_index))
    summary = stats.summarize_rows(rows)
    categories, diagnostic_hits = category_metrics_for_rows(rows)
    summary["category_metrics"] = categories
    summary["diagnostic_retrieved_history_cells"] = diagnostic_hits
    summary["dataset_split_note"] = SPLIT_NOTE
    return summary


def build_comparison(arms, repeats=1, out_root=OUT, task_index=None,
                     base_arm=None, *, formal=False, allow_legacy=False,
                     manifest=None):
    """Validate strict pairing and build the full comparison report.

    Raises ComparisonError on any duplicate, missing cell, extra cell, bad
    record, path mismatch, audit failure or cross-version contamination.
    """
    task_index = task_index or _task_index()
    arms = tuple(arms)
    if len(arms) < 2:
        raise ComparisonError("at least two arms are required")
    is_formal = bool(formal or (manifest is not None))
    arms_data = {
        arm: load_arm(arm, repeats=repeats, out_root=out_root,
                      task_index=task_index, formal=is_formal)
        for arm in arms
    }
    issues = validate_arms(arms_data, formal=is_formal,
                           allow_legacy=allow_legacy, manifest=manifest)
    if issues:
        summary = "; ".join(
            f"{arm}: " + ", ".join(f"{k}={len(v) if isinstance(v, list) else v}"
                                   for k, v in a.items())
            for arm, a in issues.items())
        raise ComparisonError(f"strict pairing validation failed: {summary}",
                              issues)
    base = base_arm or arms[0]
    all_rows = [row for arm in arms for row in arms_data[arm]["rows"]]
    versions = sorted({(arms_data[a]["campaign_version"],
                        arms_data[a]["arm_config_sha256"],
                        arms_data[a]["git_commit"],
                        arms_data[a].get("execution_mode")) for a in arms},
                      key=lambda v: tuple(str(x) for x in v))
    version_checks = {a: arms_data[a]["version_check"] for a in arms}
    legacy_only = all(v == stats.LEGACY_VERSION_STATUS
                      for v in version_checks.values())
    report = {
        "arms": {}, "pairs_vs_base": {}, "base_arm": base,
        "repeats": repeats, "task_ids": sorted(task_index),
        "dataset_split_note": SPLIT_NOTE,
        "small_sample_note": SMALL_SAMPLE_NOTE,
        "invalid_experiment_runs": {},
        "unaudited_legacy_runs": {},
        "official_cells": len(all_rows),
        "invalid_count": sum(len(arms_data[a]["invalid_rows"]) for a in arms),
        "missing_cost_fields": sorted({f for r in all_rows
                                       for f in r["missing_cost_fields"]}),
        "cost_unknown": any(r["cost_unknown"] for r in all_rows),
        "formal": is_formal,
        "allow_legacy": allow_legacy,
        "formal_comparison": bool(is_formal and not legacy_only),
        "legacy_note": (stats.LEGACY_VERSION_STATUS
                        if legacy_only else None),
        "campaign_identity": {
            "version_checks": version_checks,
            "campaign_versions": sorted({v[0] for v in versions}, key=str),
            "arm_config_sha256s": sorted({v[1] for v in versions}, key=str),
            "git_commits": sorted({v[2] for v in versions}, key=str),
            "execution_modes": sorted({v[3] for v in versions}, key=str),
            "manifest": str(manifest) if isinstance(manifest, (str, Path))
                         else ("inline" if isinstance(manifest, dict) else None),
        },
        "validation": {
            "strict_pairing": "passed",
            "duplicates": 0,
            "missing_cells": 0,
            "extra_cells": 0,
            "bad_records": 0,
            "path_mismatches": 0,
            "contamination": 0,
            "execution_mode_check": ("passed" if is_formal and not issues
                                     else ("not_formal" if not is_formal
                                           else "rejected")),
            "version_check": ("contaminated" if any(
                v == "contaminated" for v in version_checks.values())
                else (stats.LEGACY_VERSION_STATUS if legacy_only else "clean")),
        },
    }
    rows_by_arm = {}
    for arm in arms:
        data = arms_data[arm]
        rows = data["rows"]
        rows_by_arm[arm] = rows
        overall = stats.summarize_rows(rows, repeats=repeats)
        categories, diagnostic_hits = category_metrics_for_rows(rows)
        overall["category_metrics"] = categories
        overall["diagnostic_retrieved_history_cells"] = diagnostic_hits
        overall["dataset_split_note"] = SPLIT_NOTE
        by_dataset = {}
        for split in ("dev", "held_out"):
            subset = [r for r in rows if r["dataset"] == split]
            split_summary = stats.summarize_rows(subset, repeats=repeats)
            split_summary["category_metrics"], _ = category_metrics_for_rows(subset)
            by_dataset[split] = split_summary
        report["arms"][arm] = {
            "arm_dir": str(data["arm_dir"]),
            "cells": len(rows),
            "official_cells": len(rows),
            "invalid_count": len(data["invalid_rows"]),
            "unaudited_count": len(data["unaudited_rows"]),
            "overall": overall,
            "dev": by_dataset["dev"],
            "held_out": by_dataset["held_out"],
            "raw_score_mean": overall["raw_score_mean"],
            "veto_triggered_count": overall["veto_triggered_count"],
            "category_metrics": categories,
            "cost": overall["cost"],
            "pass_at_3": overall["pass_at_3"],
            "pass_3": overall["pass_3"],
            "cost_per_successful_task": overall["cost_per_successful_task"],
            "missing_cost_fields": overall["cost"]["missing_cost_fields"],
            "cost_unknown": overall["cost"]["cost_unknown"],
            "reported_summary": data["summary"],
            "derived_report_note": (
                "ARM_RESULTS.json is a derived report; NEVER used for "
                "official aggregates, which are recomputed from "
                "per-run evaluation.json rows"),
            "repeat_summaries": data["repeat_summaries"],
            "version_check": data["version_check"],
            "campaign_version": data["campaign_version"],
            "arm_config_sha256": data["arm_config_sha256"],
            "git_commit": data["git_commit"],
            "execution_mode": data.get("execution_mode"),
            "execution_modes": data.get("execution_modes"),
            "mock_contamination": data.get("mock_contamination"),
        }
        report["invalid_experiment_runs"][arm] = data["invalid_rows"]
        report["unaudited_legacy_runs"][arm] = data["unaudited_rows"]
        if arm == base:
            continue
        base_rows = rows_by_arm[base]
        base_cells = {(r["task_id"], r["repeat"]): r for r in base_rows}
        arm_cells = {(r["task_id"], r["repeat"]): r for r in rows}
        paired = sorted(set(base_cells) & set(arm_cells),
                        key=lambda key: (key[0], key[1]))
        score_deltas = [arm_cells[k]["raw_score"] - base_cells[k]["raw_score"]
                        for k in paired
                        if arm_cells[k]["raw_score"] is not None
                        and base_cells[k]["raw_score"] is not None]
        gains = [f"{t}@r{r:02d}" for t, r in paired
                 if arm_cells[(t, r)]["evaluation_status"] == "passed"
                 and base_cells[(t, r)]["evaluation_status"] != "passed"]
        losses = [f"{t}@r{r:02d}" for t, r in paired
                  if arm_cells[(t, r)]["evaluation_status"] != "passed"
                  and base_cells[(t, r)]["evaluation_status"] == "passed"]
        deltas_by_task = stats.paired_deltas_by_task(
            rows_by_arm, base, (base, arm))
        clustered = stats.clustered_bootstrap_ci(deltas_by_task)
        cost_deltas = stats.paired_cost_deltas(rows_by_arm, arm, base)
        report["pairs_vs_base"][arm] = {
            "paired_cells": len(paired),
            "base_passed": sum(1 for k in paired
                               if base_cells[k]["evaluation_status"] == "passed"),
            "arm_passed": sum(1 for k in paired
                              if arm_cells[k]["evaluation_status"] == "passed"),
            "gained_cells": gains, "lost_cells": losses,
            "score_delta_mean": round(statistics.mean(score_deltas), 2)
            if score_deltas else None,
            "score_delta_median": round(statistics.median(score_deltas), 2)
            if score_deltas else None,
            "score_delta_bootstrap_ci95_median": (
                clustered["median_ci95"] if clustered else None),
            "score_delta_clustered_bootstrap_ci": clustered,
            "cost_deltas": cost_deltas,
        }
    # Pooled cluster bootstrap: all repeats of a task and ALL four arms stay
    # together as one resampled cluster (base arm contributes zero deltas).
    pooled_by_task = stats.paired_deltas_by_task(rows_by_arm, base, arms)
    base_by_task = {}
    for row in rows_by_arm[base]:
        base_by_task.setdefault(row["task_id"], []).append(0.0)
    for tid, zeros in base_by_task.items():
        pooled_by_task.setdefault(tid, {})[base] = zeros
    report["clustered_bootstrap_ci"] = stats.clustered_bootstrap_ci(
        pooled_by_task)
    arm_means = {a: report["arms"][a]["raw_score_mean"] for a in G01_ARMS
                 if a in report["arms"]}
    report["factorial_2x2"] = stats.factorial_2x2(arm_means)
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
             f"- 严格配对键：(task_id, repeat)，repeats={report['repeats']}",
             "- 官方指标全部从每轮 `evaluation.json` 重算；"
             "`ARM_RESULTS.json` 仅为派生报告，不作为聚合来源；"
             "每轮 `repeat_summary.json` 独立保留。",
             f"- 版本身份：{report['campaign_identity']['version_checks']}；"
             f"formal={report['formal']}，"
             f"formal_comparison={report['formal_comparison']}",
             f"- official_cells={report['official_cells']}，"
             f"invalid_count={report['invalid_count']}，"
             f"cost_unknown={report['cost_unknown']}，"
             f"missing_cost_fields={report['missing_cost_fields']}", ""]
    lines += ["| arm | cells | passed | pass% | raw_score mean | "
              "veto_triggered | Pass@3 | Pass³ | Cost/Success | "
              "campaign_version |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for arm in arms:
        a = report["arms"][arm]
        lines.append(
            f"| {arm} | {a['cells']} | {a['overall']['passed']}/{a['cells']} | "
            f"{a['overall']['pass_rate_pct']} | {a['raw_score_mean']} | "
            f"{a['veto_triggered_count']} | {a['pass_at_3']} | "
            f"{a['pass_3']} | {a['cost_per_successful_task']} | "
            f"{a['campaign_version']} |")
    lines += ["", "## dev / 原 held_out 分开统计（15 任务均经多轮开发调试，"
              "非真正留出集）", "",
              "| arm | split | cells | passed | pass% | raw_score mean | "
              "veto_triggered | Pass@3 | Pass³ |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in arms:
        for split in ("dev", "held_out"):
            s = report["arms"][arm][split]
            lines.append(
                f"| {arm} | {split} | {s['official_cells']} | "
                f"{s['passed']}/{s['official_cells']} | "
                f"{s['pass_rate_pct']} | {s['raw_score_mean']} | "
                f"{s['veto_triggered_count']} | "
                f"{s['pass_at_3']} | {s['pass_3']} |")
    lines += ["", "## 成本聚合（按每轮 evaluation.json 重算，缺失字段为 None）", "",
              "| arm | " + " | ".join(COST_KEYS) + " |",
              "|---|" + "---|" * len(COST_KEYS)]
    for arm in arms:
        cost = report["arms"][arm]["cost"]
        lines.append("| " + arm + " | " + " | ".join(
            str(cost["fields"][k]["sum"]) for k in COST_KEYS) + " |")
    lines += ["", "## 七分类指标（真实 trace/report/evaluation 证据）", "",
              "| arm | " + " | ".join(CATEGORIES) + " |",
              "|---|" + "---|" * len(CATEGORIES)]
    for arm in arms:
        cats = report["arms"][arm]["category_metrics"]
        lines.append("| " + arm + " | " + " | ".join(
            f"{cats[c]['rate_pct']} ({cats[c]['true']}/{cats[c]['true'] + cats[c]['false']})"
            if cats[c]["true"] + cats[c]["false"] else "n/a"
            for c in CATEGORIES) + " |")
    lines += ["", "## 与基线配对差异（按 task 聚类的 bootstrap CI95）", "",
              "| arm | paired | gained | lost | raw Δ mean | "
              "raw Δ median [CI95] | Δllm_calls | Δinput_tokens |",
              "|---|---:|---|---|---:|---|---:|---:|"]
    for arm, p in report["pairs_vs_base"].items():
        cd = p["cost_deltas"]["fields"]
        lines.append(
            f"| {arm} | {p['paired_cells']} | "
            f"{','.join(p['gained_cells']) or '-'} | "
            f"{','.join(p['lost_cells']) or '-'} | "
            f"{p['score_delta_mean']} | "
            f"{p['score_delta_median']} {p['score_delta_bootstrap_ci95_median']} | "
            f"{cd['llm_calls']['mean_delta']} | "
            f"{cd['input_tokens']['mean_delta']} |")
    lines += ["", "## 按 task 聚类的 bootstrap CI 与 2x2 描述性效应", "",
              "- clustered_bootstrap_ci: " +
              json.dumps(report["clustered_bootstrap_ci"], ensure_ascii=False),
              "- factorial_2x2: " +
              json.dumps(report["factorial_2x2"], ensure_ascii=False)]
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
    parser.add_argument("--formal", action="store_true",
                        help="require frozen campaign_version, "
                             "arm_config_sha256 and valid experiment_audit; "
                             "also enabled when --manifest is given")
    parser.add_argument("--allow-legacy", action="store_true",
                        help="allow formally ineligible legacy runs with "
                             "campaign_version/arm_config_sha256 missing "
                             "('legacy version fields missing')")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="frozen campaign_manifest.json for version / "
                             "arm config hash validation")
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
                                  task_index=task_index, base_arm=args.base,
                                  formal=args.formal,
                                  allow_legacy=args.allow_legacy,
                                  manifest=args.manifest)
    except ComparisonError as exc:
        raise SystemExit(f"COMPARISON REJECTED: {exc}") from exc
    out_dir = args.out_dir or args.out_root
    json_path, _ = write_report(report, out_dir, args.out_name)
    print(json.dumps({
        "report": str(json_path),
        "official_cells": report["official_cells"],
        "invalid_count": report["invalid_count"],
        "version_check": report["validation"]["version_check"],
        "arms": {a: {"cells": r["cells"],
                     "passed": r["overall"]["passed"],
                     "raw_score_mean": r["raw_score_mean"],
                     "veto_triggered": r["veto_triggered_count"],
                     "cost_unknown": r["cost_unknown"]}
                 for a, r in report["arms"].items()}},
        ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

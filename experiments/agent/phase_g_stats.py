"""Official statistics for Phase G-01 / G-02 multi-repeat factorial runs.

Every official aggregate is recomputed from per-run ``evaluation.json`` files.
``ARM_RESULTS.json`` is a *derived report* and is never used as a data source;
``repeat_summary.json`` is retained independently per repeat and is never
substituted for the per-run evaluation rows.

Cost fields that are absent in a run are recorded as ``None`` and reported in
``missing_cost_fields`` -- never coerced to 0. When ``actual_cost_usd`` is
unknown, ``cost_unknown`` is True and ``cost_per_successful_task`` / USD totals
are ``None`` while token and call counts are still reported.

Stdlib only.
"""
import json
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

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
COST_FIELDS = ("input_tokens", "output_tokens", "llm_calls", "tool_calls",
               "benchmark_calls", "gpu_benchmark_calls", "wall_seconds",
               "actual_cost_usd")
EXTRA_COST_FIELDS = ("elapsed_seconds", "invalid_decisions")
NESTED_SEARCH_KEYS = ("evaluation", "metadata", "config", "campaign",
                      "campaign_identity", "identity", "environment",
                      "provenance", "budget_usage", "llm_usage")
LEGACY_VERSION_STATUS = "legacy version fields missing"
SPLIT_NOTE = (
    "All 15 frozen tasks underwent multiple development/debug rounds; "
    "'held_out' is a declared subset of the development set, NOT a true "
    "untouched retention set. dev, original held_out and overall are "
    "reported separately. A true untouched retention set is future work.")
SMALL_SAMPLE_NOTE = (
    "Small-sample caveat: paired descriptive deltas and clustered bootstrap "
    "CIs are descriptive only on n=15 frozen tasks (10 dev + 5 declared "
    "held_out); multi-repeat runs are correlated within task and are NOT "
    "independent samples. No significance or causal claim is made.")
FACTORIAL_CAVEAT = (
    "Descriptive-only 2x2 factorial decomposition from arm means; no "
    "causal or statistical-significance claim. All 15 tasks are "
    "development-validated (not a true held-out set) and repeats are "
    "clustered within task.")


class StatsValidationError(ValueError):
    """Raised when strict pairing, path identity or version checks fail."""

    def __init__(self, message, issues=None):
        super().__init__(message)
        self.issues = issues or {}


class ValidatedRows(list):
    """List of official per-run rows plus diagnostics and quarantined rows."""

    def __init__(self, rows=(), *, arm_data=None, invalid_rows=None,
                 issues=None, missing_cost_fields=None, cost_unknown=False):
        super().__init__(rows)
        self.arm_data = arm_data or {}
        self.invalid_rows = invalid_rows or []
        self.issues = issues or {}
        self.missing_cost_fields = missing_cost_fields or []
        self.cost_unknown = cost_unknown


def _task_index():
    tasks = json.loads((ROOT / "evaluation" / "tasks.json")
                       .read_text(encoding="utf-8-sig"))["tasks"]
    return {t["task_id"]: t for t in tasks}


def _field(entry, name, default=None):
    if not isinstance(entry, dict):
        return default
    if entry.get(name) is not None:
        return entry[name]
    for key in NESTED_SEARCH_KEYS:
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


def _norm_arm(name):
    return str(name).strip().lower().replace("-", "_") if name is not None else None


def _as_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def _raw_score(entry):
    evaluation = entry.get("evaluation") or {}
    value = evaluation.get("raw_score")
    if value is None:
        value = evaluation.get("score")
    return _as_number(value)


def _veto_triggered(entry):
    evaluation = entry.get("evaluation") or {}
    if "veto_triggered" in evaluation:
        return bool(evaluation["veto_triggered"])
    return bool(evaluation.get("vetoes") or evaluation.get("veto_reasons"))


def _is_success(row):
    return row.get("evaluation_status") == "passed"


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
    """Resolve canonical G-01 short names, aliases or exact legacy folders."""
    candidates = ARM_CANDIDATES.get(arm)
    if candidates is None:
        variants = {arm, arm.replace("-", "_"), arm.replace("_", "-")}
        candidates = tuple(sorted(variants)) + tuple(
            f"g01-{v}" for v in variants)
    for root in _search_roots(out_root):
        for name in candidates:
            path = root / name
            if path.is_dir():
                return path
    return None


def extract_cost(entry):
    """Return (cost_fields, missing_cost_fields) from a per-run evaluation.json.

    A missing field is always ``None`` and listed in ``missing_cost_fields``;
    nothing is ever coerced to 0 or inferred from another field.
    """
    cost = entry.get("cost") if isinstance(entry.get("cost"), dict) else {}
    budget = entry.get("budget_usage") if isinstance(entry.get("budget_usage"), dict) else {}
    usage = entry.get("llm_usage") if isinstance(entry.get("llm_usage"), dict) else {}
    sources = (cost, entry, budget, usage)
    fields, missing = {}, []
    for name in COST_FIELDS:
        value = None
        for src in sources:
            if isinstance(src, dict) and src.get(name) is not None:
                value = _as_number(src[name])
                if value is not None:
                    break
                # A present but non-numeric value is still a missing cost field.
                value = None
        fields[name] = value
        if value is None:
            missing.append(name)
    extras = {}
    for name in EXTRA_COST_FIELDS:
        for src in sources:
            if isinstance(src, dict) and _as_number(src.get(name)) is not None:
                extras[name] = _as_number(src[name])
                break
    return fields, missing, extras


def _path_mismatches(arm_dir, path, entry, task_id, repeat, arm):
    """Verify path <-> task_id / repeat / arm / run_id consistency."""
    issues = []
    rel = path.relative_to(arm_dir)
    parts = rel.parts
    if len(parts) != 3 or parts[2] != "evaluation.json":
        issues.append(f"unexpected evaluation.json path layout: {rel}")
        return issues
    dir_task, dir_repeat = parts[0], parts[1]
    if dir_task != task_id:
        issues.append(f"path task_id {dir_task!r} != entry task_id {task_id!r}")
    match = re.fullmatch(r"r0*(\d+)", dir_repeat)
    if not match or int(match.group(1)) != repeat:
        issues.append(f"path repeat {dir_repeat!r} != entry repeat {repeat!r}")
    entry_arm = entry.get("arm")
    if entry_arm is not None and _norm_arm(entry_arm) != _norm_arm(arm_dir.name):
        issues.append(f"entry arm {entry_arm!r} != arm dir {arm_dir.name!r}")
    elif entry_arm is None and _norm_arm(arm) != _norm_arm(arm_dir.name):
        issues.append(f"requested arm {arm!r} != arm dir {arm_dir.name!r}")
    return issues


def make_row(entry, path, arm, arm_dir, task_id, repeat, task_index=None):
    """Create one validated-style official row from a per-run evaluation.json."""
    cost, missing, extras = extract_cost(entry)
    audit = entry.get("experiment_audit")
    audit_valid = isinstance(audit, dict) and audit.get("valid") is True
    condition = _field(entry, "condition")
    if isinstance(audit, dict) and audit.get("condition") == "INVALID_EXPERIMENT":
        condition = "INVALID_EXPERIMENT"
    elif condition is None and isinstance(audit, dict):
        condition = audit.get("condition")
    evaluation = entry.get("evaluation") if isinstance(entry.get("evaluation"), dict) else {}
    task_meta = (task_index or {}).get(task_id) or {}
    row = {
        "arm": arm,
        "arm_dir": str(arm_dir),
        "run_id": entry.get("run_id"),
        "task_id": task_id,
        "repeat": repeat,
        "path": str(path),
        "dataset": entry.get("dataset") or task_meta.get("dataset"),
        "kind": entry.get("kind") or task_meta.get("kind"),
        "condition": condition,
        "experiment_audit": audit,
        "audit_valid": audit_valid,
        "campaign_version": _field(entry, "campaign_version"),
        "arm_config_sha256": _field(entry, "arm_config_sha256"),
        "git_commit": _field(entry, "git_commit"),
        "execution_mode": _field(entry, "execution_mode"),
        "source_manifest_sha256": _field(entry, "source_manifest_sha256"),
        "mock_mode": _field(entry, "mock_mode"),
        "mock_script": _field(entry, "mock_script"),
        "memory_snapshot_sha256": _field(entry, "memory_snapshot_sha256"),
        "skills_context_sha256": _field(entry, "skills_context_sha256"),
        "evaluation": evaluation,
        "evaluation_status": evaluation.get("evaluation_status"),
        "score": _raw_score(entry),
        "raw_score": _raw_score(entry),
        "veto_triggered": _veto_triggered(entry),
        "cost": cost,
        "cost_extras": extras,
        "missing_cost_fields": missing,
        "cost_unknown": cost["actual_cost_usd"] is None,
    }
    # Flat cost fields for direct row-level inspection / recomputation.
    for name in COST_FIELDS:
        row[name] = cost[name]
    return row


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_arm_data(arm, repeats=1, out_root=OUT, task_index=None, *,
                  formal=False):
    """Load one arm's per-run evaluation.json rows plus strict validation data.

    ``ARM_RESULTS.json`` is loaded only as ``summary`` (derived report) and is
    never used for official aggregates. ``repeat_summary.json`` files are
    retained independently per repeat in ``repeat_summaries``.

    In formal mode, runs without ``experiment_audit.valid is True`` are
    quarantined; in non-formal (legacy) mode unaudited rows are marked
    ``audit_valid=False`` / ``unaudited`` and never claimed VALID.
    """
    task_index = task_index if task_index is not None else _task_index()
    arm_dir = resolve_arm_dir(arm, out_root)
    if arm_dir is None:
        raise StatsValidationError(
            f"arm directory not found for {arm!r}; searched "
            + ", ".join(str(r) for r in _search_roots(out_root)))
    rows, invalid_rows, duplicates, missing_cells, extra_cells = [], [], [], [], []
    bad_records, path_mismatches, repeat_summaries, unaudited_rows = [], [], {}, []
    versions = defaultdict(int)
    for path in sorted(arm_dir.glob("*/*/evaluation.json")):
        entry = _read_json(path)
        if not isinstance(entry, dict):
            bad_records.append({"path": str(path), "reason": "unreadable evaluation.json"})
            continue
        task_id, repeat = entry.get("task_id"), _repeat_from(entry, path.parent.name)
        if task_id is None or repeat is None:
            bad_records.append({"path": str(path), "task_id": task_id,
                                "repeat": repeat, "reason": "invalid task_id or repeat"})
            continue
        if task_id not in task_index:
            # An INVALID_EXPERIMENT run is quarantined even when its task is
            # outside a declared --task-ids subset; never silently dropped.
            cond = _field(entry, "condition")
            audit = entry.get("experiment_audit")
            if cond == "INVALID_EXPERIMENT" or (isinstance(audit, dict)
                                                and audit.get("valid") is False):
                invalid_rows.append({
                    "task_id": task_id, "repeat": repeat,
                    "run_id": entry.get("run_id"),
                    "condition": cond,
                    "reason": ("INVALID_EXPERIMENT" if cond == "INVALID_EXPERIMENT"
                               else "experiment_audit_valid_false"),
                    "violations": (audit or {}).get("violations", []),
                    "path": str(path)})
            # Valid runs outside a declared --task-ids subset are out of scope.
            continue
        mismatches = _path_mismatches(arm_dir, path, entry, task_id, repeat, arm)
        if mismatches:
            path_mismatches.append({"path": str(path), "task_id": task_id,
                                    "repeat": repeat, "issues": mismatches})
        row = make_row(entry, path, arm, arm_dir, task_id, repeat, task_index)
        summary_path = path.parent / "repeat_summary.json"
        if summary_path.is_file():
            repeat_summaries[f"{task_id}/r{repeat:02d}"] = _read_json(summary_path)
        audit = row["experiment_audit"]
        invalid_reason = None
        if row["condition"] == "INVALID_EXPERIMENT":
            invalid_reason = "INVALID_EXPERIMENT"
        elif isinstance(audit, dict) and audit.get("valid") is False:
            invalid_reason = "experiment_audit_valid_false"
        elif formal and not row["audit_valid"]:
            invalid_reason = ("missing_experiment_audit"
                              if not isinstance(audit, dict)
                              else "experiment_audit_valid_not_true")
        if invalid_reason:
            invalid_rows.append({
                "task_id": task_id, "repeat": repeat, "run_id": row["run_id"],
                "condition": row["condition"], "reason": invalid_reason,
                "violations": (audit or {}).get("violations", []),
                "path": str(path),
            })
            continue
        if not row["audit_valid"]:
            row["audit_status"] = ("missing_experiment_audit"
                                   if not isinstance(audit, dict)
                                   else "experiment_audit_valid_not_true")
            unaudited_rows.append({
                "task_id": task_id, "repeat": repeat, "run_id": row["run_id"],
                "reason": row["audit_status"], "path": str(path),
            })
        else:
            row["audit_status"] = "valid"
        version = (row["campaign_version"], row["arm_config_sha256"],
                   row["git_commit"])
        versions[version] += 1
        key = (task_id, repeat)
        if any(c["task_id"] == task_id and c["repeat"] == repeat for c in rows):
            # NEVER overwrite another repeat or a duplicate of the same cell.
            duplicates.append({"task_id": task_id, "repeat": repeat,
                               "paths": [next(c["path"] for c in rows
                                              if c["task_id"] == task_id
                                              and c["repeat"] == repeat),
                                         str(path)]})
            continue
        rows.append(row)

    rows.sort(key=lambda r: (r["task_id"], r["repeat"]))
    invalid_keys = {(r["task_id"], r["repeat"]) for r in invalid_rows}
    expected = {(tid, rep) for tid in task_index for rep in range(1, repeats + 1)}
    present = {(r["task_id"], r["repeat"]) for r in rows}
    missing_cells = [
        {"task_id": tid, "repeat": rep,
         "reason": ("quarantined INVALID_EXPERIMENT / audit invalid"
                    if (tid, rep) in invalid_keys else "no valid evaluation.json")}
        for tid, rep in sorted(expected - present)
    ]
    extra_cells = [{"task_id": tid, "repeat": rep}
                   for tid, rep in sorted(present - expected)]
    version_keys = sorted(versions, key=lambda v: tuple(str(x) for x in v))
    contamination = [
        {"campaign_version": v[0], "arm_config_sha256": v[1], "git_commit": v[2],
         "count": versions[v]}
        for v in version_keys
    ] if len(version_keys) > 1 else []
    single_version = version_keys[0] if len(version_keys) == 1 else (None, None, None)
    execution_modes = defaultdict(int)
    source_manifests = defaultdict(int)
    mock_contamination = []
    for row in rows:
        execution_modes[row.get("execution_mode")] += 1
        source_manifests[row.get("source_manifest_sha256")] += 1
        if row.get("mock_mode") is not None or row.get("mock_script") is not None:
            mock_contamination.append({"task_id": row["task_id"],
                                       "repeat": row["repeat"],
                                       "reason": "mock_evidence_in_row"})
        text = json.dumps(row, ensure_ascii=False, default=str)
        if "mock-model" in text or "DRY_RUN_MOCK_NOT_REAL_API_RESULTS" in text:
            mock_contamination.append({"task_id": row["task_id"],
                                       "repeat": row["repeat"],
                                       "reason": "mock_marker_in_row"})
    single_mode = next(iter(execution_modes)) if len(execution_modes) == 1 else None
    single_source = (next(iter(source_manifests))
                     if len(source_manifests) == 1 else None)
    summary_path = arm_dir / "ARM_RESULTS.json"
    summary = _read_json(summary_path) or {}
    return {
        "arm": arm, "arm_dir": arm_dir, "rows": rows,
        "invalid_rows": invalid_rows, "unaudited_rows": unaudited_rows,
        "duplicates": duplicates,
        "missing_cells": missing_cells, "extra_cells": extra_cells,
        "bad_records": bad_records, "path_mismatches": path_mismatches,
        "execution_modes": dict(execution_modes),
        "mock_contamination": mock_contamination,
        "version_counts": contamination, "contamination": contamination,
        "campaign_version": single_version[0],
        "arm_config_sha256": single_version[1],
        "git_commit": single_version[2],
        "execution_mode": single_mode,
        "source_manifest_sha256": single_source,
        "version_keys": version_keys,
        "version_check": ("contaminated" if contamination
                          else ("legacy version fields missing"
                                if single_version[:2] == (None, None)
                                else "clean")),
        "repeat_summaries": repeat_summaries,
        "summary": summary,
    }


def load_run_rows(arms, repeats, out_root=OUT, task_index=None, *,
                  strict=True, formal=False, allow_legacy=False, manifest=None):
    """Return validated official rows across all requested arms.

    Raises ``StatsValidationError`` on strict pairing, path identity, audit or
    version identity violations. When ``strict=False``, diagnostics are
    attached to the returned ``ValidatedRows`` instead of raising.
    """
    task_index = task_index if task_index is not None else _task_index()
    arms = tuple(arms)
    arm_data = {arm: load_arm_data(arm, repeats=repeats, out_root=out_root,
                                   task_index=task_index, formal=formal)
                for arm in arms}
    issues = validate_arms(arm_data, formal=formal, allow_legacy=allow_legacy,
                           manifest=manifest)
    rows = [row for arm in arms for row in arm_data[arm]["rows"]]
    invalid = [item for arm in arms for item in arm_data[arm]["invalid_rows"]]
    missing_cost_fields = sorted({f for r in rows for f in r["missing_cost_fields"]})
    cost_unknown = any(r["cost_unknown"] for r in rows)
    result = ValidatedRows(
        rows, arm_data=arm_data, invalid_rows=invalid, issues=issues,
        missing_cost_fields=missing_cost_fields, cost_unknown=cost_unknown)
    if strict and issues:
        detail = "; ".join(
            f"{arm}: " + ", ".join(f"{k}={len(v) if isinstance(v, list) else v}"
                                   for k, v in arm_issues.items())
            for arm, arm_issues in issues.items())
        raise StatsValidationError(f"strict validation failed: {detail}", issues)
    return result


def load_manifest(path):
    return _read_json(path)


def _manifest_arm_hash(manifest, arm):
    if not isinstance(manifest, dict):
        return None
    aliases = ARM_CANDIDATES.get(arm, (arm,))
    for key in ("arms", "arm_configs", "arm_hashes", "config_hashes"):
        section = manifest.get(key)
        if not isinstance(section, dict):
            continue
        for alias in aliases:
            entry = section.get(alias)
            if isinstance(entry, dict):
                for hkey in ("arm_config_sha256", "config_sha256", "sha256"):
                    if entry.get(hkey):
                        return entry[hkey]
            elif isinstance(entry, str) and entry:
                return entry
    for key in ("arm_config_sha256", "arm_hashes", "config_hashes"):
        mapping = manifest.get(key)
        if isinstance(mapping, dict):
            for alias in aliases:
                if mapping.get(alias):
                    return mapping[alias]
    return None


def validate_arms(arms_data, *, formal=False, allow_legacy=False, manifest=None):
    """Validate strict pairing, path identity and version identity.

    ``extra_cells`` is rejected in addition to missing/duplicates/contamination.
    ``--formal`` or manifest fields present require non-null ``campaign_version``
    and ``arm_config_sha256`` and reject mixed ``git_commit``.
    """
    if isinstance(manifest, (str, Path)):
        manifest = load_manifest(manifest)
    formal = bool(formal or isinstance(manifest, dict) and manifest)
    issues = {}
    per_arm_checks = ("duplicates", "missing_cells", "extra_cells",
                      "bad_records", "path_mismatches", "contamination")
    for arm, data in arms_data.items():
        arm_issues = {k: data[k] for k in per_arm_checks if data.get(k)}
        if formal and not allow_legacy:
            version = (data.get("campaign_version"), data.get("arm_config_sha256"))
            if version[0] is None or version[1] is None:
                arm_issues["version_identity"] = [
                    {"reason": LEGACY_VERSION_STATUS,
                     "campaign_version": version[0],
                     "arm_config_sha256": version[1],
                     "hint": "pass --allow-legacy to analyse legacy runs "
                             "outside the formal comparison"}]
        if formal and isinstance(manifest, dict):
            expected_hash = _manifest_arm_hash(manifest, arm)
            actual_hash = data.get("arm_config_sha256")
            if expected_hash and actual_hash != expected_hash:
                arm_issues.setdefault("manifest_mismatch", []).append({
                    "arm": arm, "field": "arm_config_sha256",
                    "expected": expected_hash, "actual": actual_hash})
            for field in ("campaign_version", "git_commit", "execution_mode",
                          "source_manifest_sha256"):
                expected = manifest.get(field)
                if expected is not None and data.get(field) != expected:
                    arm_issues.setdefault("manifest_mismatch", []).append({
                        "arm": arm, "field": field,
                        "expected": expected, "actual": data.get(field)})
            expected_mode = manifest.get("execution_mode")
            if expected_mode is not None:
                modes = data.get("execution_modes") or {}
                if set(modes) != {expected_mode}:
                    arm_issues["execution_mode_mismatch"] = modes
                if (expected_mode == "real" and data.get("mock_contamination")):
                    arm_issues["mock_contamination"] = data["mock_contamination"]
                if expected_mode == "mock":
                    missing_mock = [{"task_id": r["task_id"],
                                     "repeat": r["repeat"],
                                     "reason": "mock_evidence_missing"}
                                    for r in data.get("rows", [])
                                    if r.get("mock_mode") is None]
                    if missing_mock:
                        arm_issues["mock_evidence_missing"] = missing_mock
            expected_snapshot = (manifest.get("memory_snapshot_sha256")
                                 or manifest.get("snapshot_sha256")
                                 or (manifest.get("snapshot_policy") or {})
                                 .get("snapshot_sha256"))
            expected_skills = (manifest.get("skills_context_sha256")
                               or (manifest.get("skills_policy") or {})
                               .get("skills_context_sha256"))
            for row in data.get("rows", []):
                for field, expected in (("memory_snapshot_sha256", expected_snapshot),
                                        ("skills_context_sha256", expected_skills),
                                        ("execution_mode", expected_mode),
                                        ("source_manifest_sha256",
                                         manifest.get("source_manifest_sha256"))):
                    if expected is None or not row.get(field):
                        continue
                    if row[field] != expected:
                        arm_issues.setdefault("manifest_mismatch", []).append({
                            "arm": arm, "task_id": row["task_id"],
                            "repeat": row["repeat"], "field": field,
                            "expected": expected, "actual": row[field]})
        if arm_issues:
            issues[arm] = arm_issues

    if formal:
        versions = {a: d.get("campaign_version") for a, d in arms_data.items()}
        commits = {a: d.get("git_commit") for a, d in arms_data.items()}
        modes = {a: d.get("execution_mode") for a, d in arms_data.items()}
        non_null_versions = {v for v in versions.values() if v is not None}
        if len(non_null_versions) > 1:
            issues.setdefault("_campaign", {})["campaign_version_mismatch"] = versions
        if len(set(commits.values())) > 1:
            issues.setdefault("_campaign", {})["git_commit_mismatch"] = commits
        if len(set(modes.values())) > 1:
            issues.setdefault("_campaign", {})["execution_mode_mismatch"] = modes
    return issues


def aggregate_cost(rows):
    """Sum/mean/median for every cost field, never coercing missing values."""
    fields = {}
    for name in COST_FIELDS:
        known = [r["cost"].get(name) for r in rows
                 if r["cost"].get(name) is not None]
        fields[name] = {
            "sum": round(sum(known), 6) if known else None,
            "mean": round(statistics.mean(known), 6) if known else None,
            "median": round(statistics.median(known), 6) if known else None,
            "known": len(known),
            "missing": len(rows) - len(known),
        }
    missing_cost_fields = sorted({f for r in rows for f in r["missing_cost_fields"]})
    unknown_count = sum(1 for r in rows if r["cost_unknown"])
    return {
        "runs": len(rows),
        "fields": fields,
        "missing_cost_fields": missing_cost_fields,
        "cost_unknown": unknown_count > 0,
        "cost_unknown_count": unknown_count,
        "total_cost_usd": (fields["actual_cost_usd"]["sum"]
                           if unknown_count == 0 and rows else None),
        "note": ("Missing cost fields are None and reported in "
                 "missing_cost_fields; never coerced to 0. When "
                 "actual_cost_usd is unknown, cost_unknown=true and USD "
                 "totals are None while token/call counts are still reported."),
    }


def pass_at_3(rows, repeats=3):
    """Fraction of tasks with >=1 successful run across all repeats."""
    groups = _complete_task_groups(rows, repeats)
    if not groups:
        return None
    return round(sum(any(_is_success(r) for r in rs) for rs in groups.values())
                 / len(groups), 6)


def pass_3(rows, repeats=3):
    """Fraction of tasks where all repeats succeed."""
    groups = _complete_task_groups(rows, repeats)
    if not groups:
        return None
    return round(sum(all(_is_success(r) for r in rs) for rs in groups.values())
                 / len(groups), 6)


def _complete_task_groups(rows, repeats):
    groups = defaultdict(list)
    for row in rows:
        groups[row["task_id"]].append(row)
    return {tid: rs for tid, rs in groups.items() if len(rs) == repeats}


def cost_per_successful_task(rows):
    """Total actual_cost_usd / successful runs; None when cost is unknown."""
    if not rows or any(r["cost_unknown"] for r in rows):
        return None
    total = sum(r["cost"]["actual_cost_usd"] for r in rows)
    successes = sum(1 for r in rows if _is_success(r))
    return round(total / successes, 6) if successes else None


def _percentile_ci(samples, n):
    samples.sort()
    return [round(samples[int(0.025 * n)], 6),
            round(samples[int(0.975 * n)], 6)]


def clustered_bootstrap_ci(values_by_task, n=4000, seed=42):
    """Cluster bootstrap by ``task_id`` (all repeats and all four arms together).

    ``values_by_task`` maps ``task_id`` -> ``{arm: [values...]}`` (or
    ``[values...]`` or a single number). Task ids are resampled with
    replacement; every value attached to a drawn task moves as one cluster so
    correlated repeats and paired arms never split.
    """
    if not values_by_task:
        return None
    clusters = {}
    for task_id, payload in values_by_task.items():
        if isinstance(payload, dict):
            vals = []
            for arm_values in payload.values():
                if isinstance(arm_values, (list, tuple)):
                    vals.extend(_as_number(v) for v in arm_values)
                else:
                    vals.append(_as_number(arm_values))
        elif isinstance(payload, (list, tuple)):
            vals = [_as_number(v) for v in payload]
        else:
            vals = [_as_number(payload)]
        vals = [v for v in vals if v is not None]
        if vals:
            clusters[task_id] = tuple(vals)
    if not clusters:
        return None
    keys = list(clusters)
    rng = random.Random(seed)
    mean_samples, median_samples = [], []
    for _ in range(n):
        drawn = rng.choices(keys, k=len(keys))
        pool = [v for key in drawn for v in clusters[key]]
        mean_samples.append(statistics.mean(pool))
        median_samples.append(statistics.median(pool))
    return {
        "clusters": len(keys),
        "n": n,
        "seed": seed,
        "mean_ci95": _percentile_ci(mean_samples, n),
        "median_ci95": _percentile_ci(median_samples, n),
        "ci95_mean": _percentile_ci(mean_samples, n),
        "ci95_median": _percentile_ci(median_samples, n),
        "note": ("Resamples task_id clusters with replacement; all repeats "
                 "of a task and all paired arms stay together. Descriptive "
                 "uncertainty only, not a significance test."),
    }


def paired_deltas_by_task(rows_by_arm, base_arm, arms, field="raw_score"):
    """Build {task_id: {arm: [delta...]}} of paired arm-minus-base deltas."""
    by_task = defaultdict(lambda: defaultdict(list))
    for arm in arms:
        if arm == base_arm:
            continue
        base = {(r["task_id"], r["repeat"]): r
                for r in rows_by_arm.get(base_arm, [])}
        for row in rows_by_arm.get(arm, []):
            key = (row["task_id"], row["repeat"])
            if key not in base:
                continue
            delta = _as_number(row.get(field))
            ref = _as_number(base[key].get(field))
            if delta is not None and ref is not None:
                by_task[row["task_id"]][arm].append(delta - ref)
    return {tid: dict(arms_map) for tid, arms_map in by_task.items()}


def paired_cost_deltas(rows_by_arm, arm, base_arm, cost_fields=COST_FIELDS):
    """Paired (arm - base) cost deltas aligned by (task_id, repeat)."""
    base = {(r["task_id"], r["repeat"]): r
            for r in rows_by_arm.get(base_arm, [])}
    pairs = [r for r in rows_by_arm.get(arm, [])
             if (r["task_id"], r["repeat"]) in base]
    fields = {}
    for name in cost_fields:
        deltas, missing = [], 0
        for row in pairs:
            other = base[(row["task_id"], row["repeat"])]
            a, b = row["cost"].get(name), other["cost"].get(name)
            if a is None or b is None:
                missing += 1
                continue
            deltas.append(a - b)
        by_task = defaultdict(list)
        for row in pairs:
            other = base[(row["task_id"], row["repeat"])]
            a, b = row["cost"].get(name), other["cost"].get(name)
            if a is not None and b is not None:
                by_task[row["task_id"]].append(a - b)
        ci = clustered_bootstrap_ci(dict(by_task))
        fields[name] = {
            "total_delta": round(sum(deltas), 6) if deltas else None,
            "mean_delta": round(statistics.mean(deltas), 6) if deltas else None,
            "median_delta": round(statistics.median(deltas), 6) if deltas else None,
            "paired_known": len(deltas),
            "paired_missing": missing,
            "bootstrap_ci95_median": ci["median_ci95"] if ci else None,
            "bootstrap_ci95_mean": ci["mean_ci95"] if ci else None,
        }
    return {"paired_cells": len(pairs), "fields": fields}


def factorial_2x2(arm_means):
    """Main effects and Memory x Skills interaction from the four arm means."""
    required = ("base", "memory_only", "skills_only", "full")
    if not all(_as_number(arm_means.get(k)) is not None for k in required):
        return {"arm_means": {k: arm_means.get(k) for k in required},
                "main_effect_memory": None, "main_effect_skills": None,
                "interaction_memory_x_skills": None,
                "caveat": FACTORIAL_CAVEAT,
                "reason": "all four arm means must be numeric"}
    b = _as_number(arm_means["base"])
    m = _as_number(arm_means["memory_only"])
    s = _as_number(arm_means["skills_only"])
    f = _as_number(arm_means["full"])
    return {
        "arm_means": {k: _as_number(arm_means[k]) for k in required},
        "main_effect_memory": round(((m + f) - (b + s)) / 2.0, 6),
        "main_effect_skills": round(((s + f) - (b + m)) / 2.0, 6),
        "interaction_memory_x_skills": round((f - m) - (s - b), 6),
        "caveat": FACTORIAL_CAVEAT,
    }


def summarize_rows(rows, repeats=3, cost_fields=COST_FIELDS):
    """Official aggregate for one arm / split, recomputed from raw rows."""
    status_counts = defaultdict(int)
    for row in rows:
        status_counts[row.get("evaluation_status")] += 1
    scores = [r["raw_score"] for r in rows if r["raw_score"] is not None]
    passed = status_counts.get("passed", 0)
    return {
        "official_cells": len(rows),
        "cells": len(rows),
        "tasks": len({r["task_id"] for r in rows}),
        "passed": passed,
        "pass_rate_pct": round(100.0 * passed / len(rows), 2) if rows else None,
        "raw_score_mean": round(statistics.mean(scores), 2) if scores else None,
        "veto_triggered_count": sum(bool(r["veto_triggered"]) for r in rows),
        "evaluation_status_counts": dict(status_counts),
        "pass_at_3": pass_at_3(rows, repeats=repeats),
        "pass_3": pass_3(rows, repeats=repeats),
        "cost_per_successful_task": cost_per_successful_task(rows),
        "cost": aggregate_cost(rows),
    }
